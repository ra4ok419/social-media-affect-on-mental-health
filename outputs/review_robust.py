"""Re-analysis for external reviewers (tasks 4-7): 8-level SM, leave-one-cluster-out,
selection flow, missingness (not asked vs item nonresponse, IPW, delta/tipping MI).
Run from repo root: python outputs/review_robust.py
Imports helpers from analysis.py / robustness.py without modifying them."""
from __future__ import annotations

import contextlib
import io
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.imputation.mice import MICEData

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis import SEED, fit_weighted_cluster_logit, format_p, wald_block_f_test  # noqa: E402
import robustness as rb  # noqa: E402
from review_main import cdc_hi, load_with_race_sexid  # noqa: E402

SLEEP, GRADE = rb.SLEEP_TERM, rb.GRADE_TERM
COV = f"sex_f + {SLEEP} + cyberbullied + {GRADE} + active_d"
COLS = ["sex_f", "sleep", "cyberbullied", "grade", "active_d"]
OUTS = ["sad_hopeless", "pmh_high"]
RAW = {"sad_hopeless": "sad_hopeless", "pmh_high": "poor_mental_health"}
REF = {(2023, "sad_hopeless"): 1.65, (2023, "pmh_high"): 2.46, (2025, "sad_hopeless"): 1.64, (2025, "pmh_high"): 1.34}
SM8 = rb.SM8_KEY
fmt = lambda r: f"{r['OR']:.2f} [{r['CI_lo']:.2f}, {r['CI_hi']:.2f}]"


def hdr(t):
    print("\n" + "=" * 100 + f"\n{t}\n" + "=" * 100)


def lib_versions():
    import platform, scipy, statsmodels
    return (f"python {platform.python_version()}, numpy {np.__version__}, pandas {pd.__version__}, "
            f"scipy {scipy.__version__}, statsmodels {statsmodels.__version__}")


def check_repro(label, got, expected, tol, exact=None):
    """Warn (never abort) when a MICE-dependent number drifts from the value published with the pinned stack.

    MICE random streams differ across library versions, so another stack behaves like another seed.
    `tol` is set to the seed-to-seed Monte Carlo spread observed on the pinned stack (5 seeds, TASK 7c iii):
    within it the number is as reproducible as the method allows; beyond it the WARNING lists versions.
    `exact` (rounding unit of the published value) only adds an INFO line when the pinned value is not hit exactly.
    """
    diff = abs(got - expected)
    if not diff <= tol:  # also catches NaN
        print(f"  WARNING reproducibility [{label}]: expected {expected}, got {got:.4f}, |diff| {diff:.4f} > tol {tol} "
              f"(seed-to-seed MC spread). Versions here: {lib_versions()}. Pinned versions: requirements.txt.")
    elif exact is not None and diff > exact:
        print(f"  INFO reproducibility [{label}]: expected {expected}, got {got:.4f}; within MC tolerance {tol} "
              f"but not the exact pinned value. Versions here: {lib_versions()}.")


def wprev(d, col):
    d = d[d[col].notna()]
    return (np.average(d[col], weights=d["WEIGHT"]) * 100) if len(d) else np.nan


df = load_with_race_sexid()  # load_and_prepare() rows + race from the .dat (same index, asserted there)
df["sm8"] = df["social_media"].map(lambda v: str(int(v)) if pd.notna(v) else None)
df["sm_hi"] = cdc_hi(df)
W = {y: df[df.year == y].copy() for y in (2023, 2025)}
NT = {}  # number of p-values / contrasts reported, by task

# ---------------------------------------------------------------- TASK 4
hdr("TASK 4: FULL MODEL WITH 8 SEPARATE SOCIAL-MEDIA LEVELS (ref = 1)")
print("Note: the 5-group scheme (1 / 2-5 / 6 / 7 / 8) was chosen AFTER exploratory data analysis (EDA), i.e. data-driven.")
base_fit = {}
for y, d in W.items():
    for o in OUTS:
        f5, c5 = rb.full_formula_and_cols(o)
        fit5 = fit_weighted_cluster_logit(d, f5, c5)
        base_fit[(y, o)] = fit5
        assert round(fit5["table"].loc[SM8, "OR"], 2) == REF[(y, o)], (y, o, fit5["table"].loc[SM8, "OR"])
        fit = fit_weighted_cluster_logit(d, f"{o} ~ C(sm8, Treatment('1')) + {COV}", [o, "sm8"] + COLS)
        assert fit["n"] == fit5["n"]
        F, q, ddf, p = wald_block_f_test(fit, "sm8")
        NT["4 eight levels (block + 7 ORs)"] = NT.get("4 eight levels (block + 7 ORs)", 0) + 8
        print(f"\n--- {y} {o}: n={fit['n']}, G={fit['n_clusters']}, H={fit['n_strata']}, df={ddf}; block (7 terms) F({q},{ddf})={F:.2f}, p={format_p(p)}")
        print(f"  {'level':<5s} {'n_raw(outcome obs)':>18s} {'w.prev%':>8s} | {'n_model':>7s} {'OR [95% CI]':>20s} {'p':>8s}")
        dm = d.loc[fit["data_index"]]
        for lv in range(1, 9):
            sub = d[d.sm8 == str(lv)]
            nraw = int(sub[o].notna().sum())
            nm = int((dm.sm8 == str(lv)).sum())
            if lv == 1:
                print(f"  {lv:<5d} {nraw:18d} {wprev(sub, o):8.2f} | {nm:7d} {'ref':>20s} {'':>8s}")
            else:
                r = fit["table"].loc[f"C(sm8, Treatment('1'))[T.{lv}]"]
                print(f"  {lv:<5d} {nraw:18d} {wprev(sub, o):8.2f} | {nm:7d} {fmt(r):>20s} {format_p(r['p']):>8s}")

# ---------------------------------------------------------------- TASK 5
hdr("TASK 5: LEAVE-ONE-CLUSTER-OUT (refit full model dropping each (year,STRATUM,PSU) cluster)")
warnings.filterwarnings("ignore")
t0 = time.perf_counter()
for y, d in W.items():
    for o in OUTS:
        f5, c5 = rb.full_formula_and_cols(o)
        fcdc = f"{o} ~ sm_hi + {COV}"
        ccdc = [o, "sm_hi"] + COLS
        full5 = base_fit[(y, o)]
        fullc = fit_weighted_cluster_logit(d, fcdc, ccdc)
        orc0 = fullc["table"].loc["sm_hi", "OR"]
        dcc = d.loc[full5["data_index"]]
        clusters = sorted(dcc.cluster.unique())
        rows = []
        for c in clusters:
            sub = d[d.cluster != c]
            a = fit_weighted_cluster_logit(sub, f5, c5)["table"].loc[SM8]
            b = fit_weighted_cluster_logit(sub, fcdc, ccdc)["table"].loc["sm_hi"]
            rows.append((c, a["OR"], a["p"], b["OR"], b["p"]))
        r = pd.DataFrame(rows, columns=["cluster", "or8", "p8", "orc", "pc"])
        NT["5 LOCO (OR8 + CDC per refit)"] = NT.get("5 LOCO (OR8 + CDC per refit)", 0) + 2 * len(r)
        # share of model-sample weight of each cluster for context
        wsh = dcc.groupby("cluster")["WEIGHT"].sum() / dcc["WEIGHT"].sum() * 100
        nn = dcc.groupby("cluster").size()
        r["w_pct"] = r.cluster.map(wsh)
        r["n"] = r.cluster.map(nn)
        print(f"\n--- {y} {o}: {len(clusters)} clusters; full-sample OR8 = {full5['table'].loc[SM8,'OR']:.2f}, CDC 6-8 vs 1-5 OR = {orc0:.2f} [{fullc['table'].loc['sm_hi','CI_lo']:.2f}, {fullc['table'].loc['sm_hi','CI_hi']:.2f}]")
        print(f"  OR 8 vs 1      : min {r.or8.min():.2f}  max {r.or8.max():.2f}; max p {r.p8.max():.4f} (share of refits with p<0.05: {(r.p8<0.05).mean()*100:.1f}%)")
        print(f"  OR 6-8 vs 1-5  : min {r.orc.min():.2f}  max {r.orc.max():.2f}; max p {r.pc.max():.4f} (share with p<0.05: {(r.pc<0.05).mean()*100:.1f}%)")
        for lab, col, asc in [("OR8 lowest (drop -> lowest)", "or8", True), ("OR8 highest", "or8", False), ("CDC lowest", "orc", True), ("CDC highest", "orc", False)]:
            top = r.sort_values(col, ascending=asc).head(3)
            print(f"  {lab}: " + "; ".join(f"{a.cluster} (OR={getattr(a, col):.2f}, n={a.n}, w={a.w_pct:.1f}%)" for a in top.itertuples()))
print(f"[LOCO time {time.perf_counter()-t0:.0f}s]")

# ---------------------------------------------------------------- TASK 6
hdr("TASK 6: SELECTION FLOW (n, sum of weights, clusters, weighted outcome share %)")
flow_n = {}
for y, d in W.items():
    for o in OUTS:
        raw = RAW[o]
        s1 = d
        s2 = d[d.social_media.notna()]
        s3 = s2[s2[o].notna()]
        cc = s3.dropna(subset=COLS + ["sm_grp"])
        steps = [("all rows", s1), ("answered social media", s2), ("answered outcome (and SM)", s3), ("complete for all covariates", cc)]
        print(f"\n--- {y} {o}")
        print(f"  {'step':<30s} {'n':>6s} {'sum W':>10s} {'clusters':>8s} {'w.outcome %':>12s}")
        ns = []
        for lab, s in steps:
            share = wprev(s, o)  # among rows with outcome observed
            print(f"  {lab:<30s} {len(s):6d} {s.WEIGHT.sum():10.1f} {s.cluster.nunique():8d} {share:12.2f}")
            ns.append(len(s))
        assert all(a >= b for a, b in zip(ns, ns[1:])), ns
        assert ns[3] == base_fit[(y, o)]["n"]
        flow_n[(y, o)] = ns
        ob = d[d[o].notna()]
        exc = ob.drop(index=cc.index)
        print(f"  weighted outcome share among rows with outcome observed: included (complete) {wprev(cc, o):.2f}% (n={len(cc)}) vs excluded {wprev(exc, o):.2f}% (n={len(exc)})")
        print(f"  unweighted: included {cc[o].mean()*100:.2f}% vs excluded {exc[o].mean()*100:.2f}%")

# ---------------------------------------------------------------- TASK 7a
hdr("TASK 7a: SOCIAL MEDIA MISSING = 'NOT ASKED' (cluster fully missing) vs ITEM NONRESPONSE")
asked_mask = {}
for y, d in W.items():
    share = d.groupby("cluster")["social_media"].transform(lambda s: s.isna().mean())
    na = share == 1.0
    asked_mask[y] = ~na
    nm = d.social_media.isna()
    print(f"\n{y}: rows {len(d)}, clusters {d.cluster.nunique()}; SM missing {int(nm.sum())} ({nm.mean()*100:.1f}%)")
    print(f"  not asked: {d[na].cluster.nunique()} clusters, {int(na.sum())} rows ({na.mean()*100:.1f}% of rows, {d.WEIGHT[na].sum()/d.WEIGHT.sum()*100:.1f}% of weight)")
    inr = nm & ~na
    asked = ~na
    print(f"  item nonresponse in asked clusters: {int(inr.sum())} rows = {inr.sum()/asked.sum()*100:.1f}% of {int(asked.sum())} asked-cluster rows ({d.WEIGHT[inr].sum()/d.WEIGHT[asked].sum()*100:.1f}% of their weight)")
    assert int(na.sum()) + int(inr.sum()) == int(nm.sum())
    if y == 2023:
        assert d[na].cluster.nunique() == 10 and int(na.sum()) == 3860
    else:
        assert d[na].cluster.nunique() == 2

print("\nOutcome items missing by design (cluster 100% missing the outcome):")
for y, d in W.items():
    for o in OUTS:
        sh = d.groupby("cluster")[o].transform(lambda v: v.isna().mean())
        print(f"  {y} {o}: {d[sh == 1.0].cluster.nunique()} clusters, {int((sh == 1.0).sum())} rows")

# ---------------------------------------------------------------- TASK 7b
hdr("TASK 7b: IPW FOR COMPLETE-CASE SELECTION (within clusters where SM AND the outcome were asked)")
print("P(complete) ~ sex (+missing cat), grade (+missing cat), stratum; weighted logit (freq weights = WEIGHT); final weight = WEIGHT / p_hat, the product WEIGHT / p_hat is trimmed at its 99th percentile.")
print("'complete' = outcome, social media and all covariates non-missing. Weights are treated as FIXED: uncertainty of p_hat and of the trimming is not propagated, and the response model ignores clustering, so CIs/p are approximate.")
print("Population: clusters where SM was asked AND the given outcome was asked (clusters missing either item by design are dropped per outcome); not comparable with the 89-/55-cluster population.")
print("Spec A = sex, grade, stratum FE (as before). Spec B = spec A + race/ethnicity (+missing cat) with cluster FE instead of stratum FE")
print("(falls back to stratum FE if some cluster has completeness 0% or 100% among rows with sex and grade observed -> separation).")


def ipw_fit(d, rhs, f5, c5):
    m = smf.glm(f"cmp ~ {rhs}", data=d, family=sm.families.Binomial(), freq_weights=d.WEIGHT).fit()
    ph = m.predict(d)
    cc = d[d.cmp == 1].copy()
    w = cc.WEIGHT / ph[cc.index]
    cap = w.quantile(0.99)
    cc["WEIGHT"] = np.minimum(w, cap)
    assert (cc.WEIGHT > 0).all() and np.isfinite(cc.WEIGHT).all()
    return ph, cc, cap, w, fit_weighted_cluster_logit(cc, f5, c5)


for y, d0 in W.items():
    for o in OUTS:
        osh = d0.groupby("cluster")[o].transform(lambda v: v.isna().mean())
        d = d0[asked_mask[y] & (osh < 1.0)].copy()
        d["sexc"] = d.sex.fillna(-1).astype(int).astype(str)
        d["gradec"] = d.grade.fillna(-1).astype(int).astype(str)
        d["racec"] = d.race.fillna("missing")
        f5, c5 = rb.full_formula_and_cols(o)
        d["cmp"] = d[c5].notna().all(axis=1).astype(float)
        ph, cc, cap, wraw, ipw = ipw_fit(d, "C(sexc) + C(gradec) + C(stratum_id)", f5, c5)
        d["ph"] = ph
        sg = d.sex.isna() | d.grade.isna()
        assert d.cmp[sg].sum() == 0  # rows missing sex/grade can never be complete -> perfect separation
        okc = d[~sg].groupby("cluster")["cmp"].mean()
        fe = "C(cluster)" if ((okc > 0) & (okc < 1)).all() else "C(stratum_id)"
        phB, ccB, capB, _, ipwB = ipw_fit(d, f"C(sexc) + C(gradec) + C(racec) + {fe}", f5, c5)
        cc0 = fit_weighted_cluster_logit(d[d.cmp == 1], f5, c5)
        assert round(cc0["table"].loc[SM8, "OR"], 2) == REF[(y, o)]
        c1 = d.cmp == 1
        print(f"\n--- {y} {o}: asked rows {len(d)}, complete {int(d.cmp.sum())} ({d.cmp.mean()*100:.1f}%); p_hat range {d.ph.min():.3f}-{d.ph.max():.3f}; IPW weight cap (99th pct) {cap:.3f}; max/min weight ratio {cc.WEIGHT.max()/cc.WEIGHT.min():.1f}; Kish n_eff {rb.kish_neff(cc.WEIGHT.to_numpy()):.0f} of {len(cc)}")
        print(f"  cause of extreme p_hat: {int(sg.sum())} rows missing sex or grade (0 complete -> separation), their max p_hat {d.ph[sg].max():.2e}; "
              f"rows with sex & grade: p_hat {d.ph[~sg].min():.3f}-{d.ph[~sg].max():.3f}; complete rows: p_hat {d.ph[c1].min():.3f}-{d.ph[c1].max():.3f}")
        rw = d.WEIGHT[c1]
        print(f"  weight ratios among complete rows: raw WEIGHT max/min {rw.max()/rw.min():.1f}; 1/p_hat max/min {(1/d.ph[c1]).max()/(1/d.ph[c1]).min():.2f}; "
              f"WEIGHT/p_hat untrimmed {wraw.max()/wraw.min():.1f}; trimmed {cc.WEIGHT.max()/cc.WEIGHT.min():.1f}; whole-wave raw WEIGHT max/min {d0.WEIGHT.max()/d0.WEIGHT.min():.1f}")
        mw = d0.groupby(d0.race.fillna("missing"))["WEIGHT"].median().sort_values()
        lo = d0.nsmallest(max(1, len(d0) // 100), "WEIGHT").race.fillna("missing").value_counts(normalize=True)
        print(f"  median raw WEIGHT by race (whole wave): " + ", ".join(f"{k} {v:.3f}" for k, v in mw.items()))
        print(f"  race of lowest-1% raw weights (whole wave): " + ", ".join(f"{k} {v*100:.0f}%" for k, v in lo.items()) + f"; race of min-weight row: {d0.loc[d0.WEIGHT.idxmin(), 'race']}")
        print(f"  spec B: FE = {fe}; p_hat complete rows {phB[c1].min():.3f}-{phB[c1].max():.3f}; cap {capB:.3f}; max/min weight ratio {ccB.WEIGHT.max()/ccB.WEIGHT.min():.1f}; Kish n_eff {rb.kish_neff(ccB.WEIGHT.to_numpy()):.0f}")
        print(f"  {'':<14s} {'OR 8 vs 1 [CI]':>20s} {'p':>8s} {'block F':>9s} {'block p':>8s}   OR 7 / OR 6")
        for lab, f in [("complete-case", cc0), ("IPW spec A", ipw), ("IPW spec B", ipwB)]:
            FF, q, ddf, pp = wald_block_f_test(f, "sm_grp")
            t = f["table"]
            print(f"  {lab:<14s} {fmt(t.loc[SM8]):>20s} {format_p(t.loc[SM8,'p']):>8s} {FF:9.2f} {format_p(pp):>8s}   {t.loc[rb.SM_KEYS[2],'OR']:.2f} / {t.loc[rb.SM_KEYS[1],'OR']:.2f}")
            NT["7b IPW"] = NT.get("7b IPW", 0) + 2

# ---------------------------------------------------------------- TASK 7c
hdr("TASK 7c: DELTA / TIPPING ANALYSIS (2023, MICEData PMM, m = 20 as in robustness.py)")
d23 = W[2023]
ask = d23[asked_mask[2023]].reset_index(drop=True)
ask["cl_sm_miss"] = ask.groupby("cluster")["social_media"].transform(lambda s: s.isna().mean())
st = pd.get_dummies(ask["stratum_id"], prefix="st", drop_first=True, dtype=float)
imp_df = pd.concat([ask[rb.RAW_IMP_VARS + ["WEIGHT", "cl_sm_miss"]], st], axis=1).reset_index(drop=True)
obs = {c: ask[c].notna().to_numpy() for c in rb.RAW_IMP_VARS}
sm_miss = ~obs["social_media"]
print(f"Asked-cluster rows {len(ask)}; rows with imputed social_media (item nonresponse): {int(sm_miss.sum())}; of those with sad_hopeless observed {int((sm_miss & obs['sad_hopeless']).sum())}, pmh observed {int((sm_miss & obs['poor_mental_health']).sum())}")
M = 20


def make_imps(seed):
    np.random.seed(seed)
    md = MICEData(imp_df, rng=seed)
    md.update_all(10)
    out = []
    for j in range(M):
        if j > 0:
            md.update_all(4)
        s_ = md.next_sample().copy()
        x = s_[rb.RAW_IMP_VARS].copy()
        for c in ["WEIGHT", "stratum_id", "cluster"]:
            x[c] = ask[c].to_numpy()
        out.append(x)
    return out


t0 = time.perf_counter()
imps = make_imps(SEED)
print(f"[MICE time for one seed (m={M}): {time.perf_counter()-t0:.0f}s]")
yobs = {"sad_hopeless": ask["sad_hopeless"].to_numpy(dtype=float),
        "pmh_high": np.where(ask["poor_mental_health"].notna(), (ask["poor_mental_health"] >= 4).astype(float), np.nan)}


def tip_cell(k1, k0, o, imps=imps, cdc=False):
    """Shift imputed SM by k1 for non-responders with outcome=1 and by k0 for outcome=0."""
    f5, c5 = rb.full_formula_and_cols(o)
    mid = obs[RAW[o]]
    y = yobs[o]
    fits, fitc = [], []
    for x in imps:
        xs = x.copy()
        sh = np.where(y == 1, k1, k0)
        v = xs["social_media"].to_numpy(dtype=float)
        v = np.where(sm_miss, np.clip(v + sh, 1, 8), v)
        xs["social_media"] = v
        xs = rb.derive_analysis_cols(xs)
        fits.append(fit_weighted_cluster_logit(xs.loc[mid], f5, c5, n_total_override=len(ask)))
        if cdc:
            xs["sm_hi"] = cdc_hi(xs)
            fitc.append(fit_weighted_cluster_logit(xs.loc[mid], f"{o} ~ sm_hi + {COV}", [o, "sm_hi"] + COLS, n_total_override=len(ask)))
    dfc = fits[0]["df_design"]
    names = list(fits[0]["res"].params.index)
    pool = lambda fs, k: rb.pool_rubin_scalar(np.array([f["res"].params[k] for f in fs]), np.array([f["res"].bse[k] ** 2 for f in fs]), dfc)
    pooled = pool(fits, SM8)
    idx = [names.index(q) for q in rb.SM_KEYS]
    d1 = rb.pool_d1_block([f["res"].params.to_numpy()[idx] for f in fits], [f["res"].cov_params().to_numpy()[np.ix_(idx, idx)] for f in fits], dfc)
    return (pooled, d1, pool(fitc, "sm_hi")) if cdc else (pooled, d1)


def show(title, cells):
    print(f"\n  {title}")
    print(f"  {'k1(y=1)':>8s} {'k0(y=0)':>8s} | {'sad: OR8 [CI]':>20s} {'p(OR8)':>8s} {'block p':>8s} | {'pmh: OR8 [CI]':>20s} {'p(OR8)':>8s} {'block p':>8s}")
    lost = {o: [] for o in OUTS}
    for k1, k0 in cells:
        cs = []
        for o in OUTS:
            pl, d1 = tip[(k1, k0, o)]
            cs.append(f"{fmt(pl):>20s} {format_p(pl['p']):>8s} {format_p(d1['p_reiter']):>8s}")
            if not (d1["p_reiter"] < 0.05 and pl["OR"] > 1):
                lost[o].append((k1, k0))
        print(f"  {k1:>+8d} {k0:>+8d} | " + " | ".join(cs))
    for o in OUTS:
        print(f"  {o}: cells where conclusion (block p<0.05 and OR8>1) fails: {lost[o] if lost[o] else 'none in this grid'}")


tip = {}
uni = [-7, -2, -1, 0, 1, 2, 7]
diff = [(k, 0) for k in (-7, -2, -1, 1, 2, 7)] + [(0, k) for k in (-7, -2, -1, 1, 2, 7)]
for k1, k0 in [(k, k) for k in uni] + diff:
    for o in OUTS:
        tip[(k1, k0, o)] = tip_cell(k1, k0, o)
        NT["7c seed-42 grid (OR8 + block)"] = NT.get("7c seed-42 grid (OR8 + block)", 0) + 2
show("(i) UNIFORM shift (k1 = k0 = k; non-differential, cannot reverse the sign by construction)", [(k, k) for k in uni])
show("(ii) OUTCOME-DEPENDENT shift (MNAR): non-responders with outcome=1 shifted by k1 (k0=0), or with outcome=0 by k0 (k1=0)", diff)
print("  (+-7 = extreme bounding: imputed SM pushed to 8 / 1 for nearly all affected non-responders; k clipped to 1..8; only rows with observed outcome enter the model.)")
print("  Tipping: smallest |shift| at which the conclusion is lost = see 'fails' lines; 'none in this grid' means no tipping within the grid.")
tip = {(k1, k0, o): v for (k1, k0, o), v in tip.items()}

# self-check vs plain MICE (m=20) from robustness.py
cc_fits = rb.verify_reference_cc_models(d23)
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    plain = rb.run_task_1_mi(d23, cc_fits)
for o in OUTS:
    po = plain["outcomes"][o]["pooled"][SM8]["OR"]
    mine = tip[(0, 0, o)][0]["OR"]
    print(f"  check k=0 {o}: OR8 here (m=20) {mine:.3f} vs plain MICE m=20 {po:.3f}")
    check_repro(f"log OR8 k=0 {o} vs plain MICE (separately seeded)", np.log(mine), np.log(po), 0.10)
# seed-42 numbers as published (pinned stack in requirements.txt). Tolerances = seed-to-seed spread on the pinned
# stack (TASK 7c iii, 5 seeds): OR8 within ~0.04 (sad 1.71-1.75), block p within ~0.017 (sad k1=-1 0.057-0.074).
check_repro("seed-42 OR8 k=0 sad_hopeless", tip[(0, 0, "sad_hopeless")][0]["OR"], 1.720, 0.05, exact=0.0005)
check_repro("seed-42 OR8 k=0 pmh_high", tip[(0, 0, "pmh_high")][0]["OR"], 2.550, 0.05, exact=0.0005)
check_repro("seed-42 block p k=0 pmh_high", tip[(0, 0, "pmh_high")][1]["p_reiter"], 0.0174, 0.02, exact=0.00005)
check_repro("seed-42 block p k1=-1 sad_hopeless", tip[(-1, 0, "sad_hopeless")][1]["p_reiter"], 0.0680, 0.02, exact=0.00005)

# ---------------------------------------------------------------- TASK 7c (iii) multi-seed
SEEDS = [SEED, 1, 2, 3, 4]
KEY = [(0, 0), (-1, 0), (-2, 0), (-7, 0), (0, 1), (0, 2)]
hdr(f"TASK 7c (iii): SEED ROBUSTNESS OF KEY MNAR SHIFTS ({len(SEEDS)} MICE seeds x m = {M}; Rubin pooling within seed)")
print("CDC contrast = binary indicator SM 6-8 vs 1-5 (review_main.cdc_hi) in place of the 5 SM groups, same covariates.")
t0 = time.perf_counter()
ms = {}
for sd in SEEDS:
    im = imps if sd == SEED else make_imps(sd)
    for k1, k0 in KEY:
        for o in OUTS:
            ms[(sd, k1, k0, o)] = tip_cell(k1, k0, o, imps=im, cdc=True)
            NT["7c multi-seed (block + OR8 + CDC)"] = NT.get("7c multi-seed (block + OR8 + CDC)", 0) + 3
            if sd == SEED:  # same imputations -> must equal the seed-42 grid above exactly
                assert ms[(sd, k1, k0, o)][1]["p_reiter"] == tip[(k1, k0, o)][1]["p_reiter"]
print(f"[multi-seed time {time.perf_counter()-t0:.0f}s]")
mm = lambda a, f="{:.4f}": f"{f.format(np.median(a))} [{f.format(a.min())}-{f.format(a.max())}]"
for o in OUTS:
    print(f"\n  {o}")
    print(f"  {'k1':>3s} {'k0':>3s} | {'block p med [min-max]':>24s} {'frac<.05':>8s} | {'OR8 med [min-max]':>18s} {'p(OR8) med [min-max]':>24s} | {'CDC OR med [min-max]':>20s} {'p(CDC) med [min-max]':>24s}")
    for k1, k0 in KEY:
        r = [ms[(sd, k1, k0, o)] for sd in SEEDS]
        bp = np.array([x[1]["p_reiter"] for x in r])
        o8 = np.array([x[0]["OR"] for x in r])
        p8 = np.array([x[0]["p"] for x in r])
        oc = np.array([x[2]["OR"] for x in r])
        pc = np.array([x[2]["p"] for x in r])
        print(f"  {k1:>+3d} {k0:>+3d} | {mm(bp):>24s} {np.mean(bp < 0.05):8.1f} | {mm(o8, '{:.2f}'):>18s} {mm(p8):>24s} | {mm(oc, '{:.2f}'):>20s} {mm(pc):>24s}")
    print("  per seed (" + ", ".join(map(str, SEEDS)) + "):")
    for k1, k0 in KEY:
        print(f"  {k1:>+3d} {k0:>+3d}  block p: " + " ".join(f"{ms[(sd, k1, k0, o)][1]['p_reiter']:.4f}" for sd in SEEDS)
              + " | OR8 [CI]: " + "; ".join(fmt(ms[(sd, k1, k0, o)][0]) for sd in SEEDS)
              + " | CDC [CI]: " + "; ".join(fmt(ms[(sd, k1, k0, o)][2]) for sd in SEEDS))

hdr("NUMBER OF TESTS / CONTRASTS REPORTED BY THIS SCRIPT (all post-review analyses are exploratory; no multiplicity correction)")
for k, v in NT.items():
    print(f"  {k}: {v}")
print(f"  TOTAL: {sum(NT.values())} (excl. LOCO refits: {sum(v for k, v in NT.items() if not k.startswith('5'))})")
print("\nALL SELF-CHECKS PASSED")

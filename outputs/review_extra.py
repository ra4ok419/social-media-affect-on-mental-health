"""Optional reviewer-requested analyses (C1-C4). Run from repo root: python outputs/review_extra.py

C1 TOST equivalence of year ratio of ORs (pooled model, as temporal.py B4)
C2 cluster-bootstrap CI for dAUC (LightGBM - LR), trained 2023, tested 2025
C3 E-values from standardized prevalence ratios (delta method, cluster covariance)
C4 threshold-wise binary logits for poor_mental_health (>=2..>=5)
Existing scripts are only imported, never modified.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from patsy import build_design_matrices
from scipy import stats
from sklearn.metrics import roc_auc_score

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
warnings.filterwarnings("ignore")

from analysis import fit_weighted_cluster_logit, load_and_prepare  # noqa: E402
from model_compare import BASE_FEATURES, prepare_outcome_data  # noqa: E402
from model_compare_extra import build_model_and_grid  # noqa: E402
from temporal import (  # noqa: E402
    GRADE_TERM, SLEEP_TERM, SM_TERM, SM8_KEY, complete_cases, normalize_weights_subset,
)

OUT = ["sad_hopeless", "pmh_high"]
COV = f"sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d"
REQ = ["sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]
M_MAIN, M_LEN = (0.8, 1.25), (1 / 1.5, 1.5)  # pre-specified before looking at results


def tci(b, se, df, lvl=0.95):
    t = stats.t.ppf(1 - (1 - lvl) / 2, df)
    return np.exp(b - t * se), np.exp(b + t * se)


# ---------------------------------------------------------------- C1
def c1(df):
    print("=" * 90, "\nC1. TOST equivalence of ratio of ORs (2025/2023), pooled model\n" + "=" * 90)
    print(f"Margins pre-specified: main ROR in [{M_MAIN[0]}, {M_MAIN[1]}], lenient [{M_LEN[0]:.3f}, {M_LEN[1]}]")
    d0 = df.copy()
    d0["is_2025"] = (d0["year"] == 2025).astype(float)
    d0["sm_hi"] = np.where(d0["sm_grp"].isin(["6", "7", "8"]), 1.0, 0.0)
    d0.loc[d0["sm_grp"].isna(), "sm_hi"] = np.nan
    specs = [("8 vs 1", SM_TERM, SM8_KEY, "sm_grp"),
             ("6-8 vs 1-5 (CDC)", "sm_hi", "sm_hi", "sm_hi")]
    res_out = {}
    for o in OUT:
        for lbl, term, key, col in specs:
            f = f"{o} ~ is_2025 * {term} + is_2025 * {SLEEP_TERM} + is_2025 * cyberbullied + sex_f + {GRADE_TERM} + active_d"
            req = [o, col, "sex_f", "sleep", "cyberbullied", "grade", "active_d", "is_2025"]
            if col == "sm_hi":
                req.append("sm_grp")
            d = normalize_weights_subset(complete_cases(d0, req), by_wave=True)
            fi = fit_weighted_cluster_logit(d, f, req, n_total_override=len(d0))
            r, dfd = fi["res"], fi["df_design"]
            ik = f"is_2025:{key}"
            b23, bi = r.params[key], r.params[ik]
            se_i = r.bse[ik]
            or23 = np.exp(b23)
            if o == "sad_hopeless" and col == "sm_grp":
                # pooled model shares sex/grade/active_d across waves (as temporal.py B4), so 2023 OR differs slightly
                s23 = d0[d0["year"] == 2023]
                f23 = fit_weighted_cluster_logit(s23, f"{o} ~ {SM_TERM} + {COV}", [o] + REQ)
                assert round(f23["table"].loc[SM8_KEY, "OR"], 2) == 1.65
                print(f"   (check: 2023-only full model OR 8 vs 1 = 1.65; pooled-model 2023 OR = {or23:.2f})")
            lo95, hi95 = tci(bi, se_i, dfd, .95)
            lo90, hi90 = tci(bi, se_i, dfd, .90)
            ror = np.exp(bi)
            print(f"\n[{o}] {lbl}: n={fi['n']}, G-H={dfd}; OR2023={or23:.2f}; ROR={ror:.3f} "
                  f"95% CI [{lo95:.2f}, {hi95:.2f}], 90% CI [{lo90:.2f}, {hi90:.2f}]")
            for nm, (a, b) in [("main", M_MAIN), ("lenient", M_LEN)]:
                p1 = stats.t.sf((bi - np.log(a)) / se_i, dfd)    # H0: log ROR <= log a
                p2 = stats.t.cdf((bi - np.log(b)) / se_i, dfd)   # H0: log ROR >= log b
                ok = lo90 > a and hi90 < b
                print(f"   TOST {nm:7s} [{a:.3f}, {b:.3f}]: p_TOST={max(p1, p2):.4f}; 90% CI inside margin: {'YES' if ok else 'NO'}")
                res_out[(o, lbl, nm)] = ok
    return res_out


# ---------------------------------------------------------------- C2
def wauc(y, p, w):
    return roc_auc_score(y, p, sample_weight=w)


LGB_PARAMS = {  # full-2023 selection, model_compare_extra_report.md sec. 4
    "sad_hopeless": {"clf__learning_rate": 0.03, "clf__n_estimators": 300, "clf__num_leaves": 3},
    "pmh_high": {"clf__learning_rate": 0.1, "clf__n_estimators": 300, "clf__num_leaves": 3},
}
REF25 = {"sad_hopeless": (0.7201, 0.7201), "pmh_high": (0.7002, 0.6957)}  # (LR, LGBM) from report
N_EXP = {"sad_hopeless": (13351, 8071), "pmh_high": (10958, 7235)}


def c2(df, B=1000):
    print("\n" + "=" * 90, "\nC2. Rao-Wu rescaling bootstrap CI for dAUC_w = AUC(LightGBM) - AUC(LR), train 2023 -> test 2025\n" + "=" * 90)
    print("Rao-Wu: per stratum draw n_h-1 PSUs with replacement, weights x n_h/(n_h-1) x count; single-PSU strata kept fixed.")
    print(f"LightGBM params = full-2023 selection from model_compare_extra_report.md sec.4 (no nested search re-run). B={B}, seed=42.")
    print("Per-fold CV AUCs are not saved by model_compare*.py (only printed), so paired fold differences are skipped.")
    rng = np.random.default_rng(42)
    for o in OUT:
        n23, n25 = N_EXP[o]
        X23, y23, w23, _ = prepare_outcome_data(df, o, 2023, n23)
        X25, y25, w25, g25 = prepare_outcome_data(df, o, 2025, n25)
        pl, _ = build_model_and_grid("R_LR_unpen")
        pl.fit(X23, y23, clf__sample_weight=w23)
        pg, _ = build_model_and_grid("G_LightGBM")
        pg.set_params(**LGB_PARAMS[o])
        pg.fit(X23, y23, clf__sample_weight=w23)
        p_l, p_g = pl.predict_proba(X25)[:, 1], pg.predict_proba(X25)[:, 1]
        a_l, a_g = wauc(y25, p_l, w25), wauc(y25, p_g, w25)
        assert abs(a_l - REF25[o][0]) < 6e-5 and abs(a_g - REF25[o][1]) < 6e-5, (a_l, a_g)
        # strata of 2025 clusters: cluster id string is "2025_<STRATUM>_<PSU>"
        st = pd.Series(g25).str.rsplit("_", n=1).str[0].to_numpy()
        strata = []  # (list of per-cluster row-index arrays) per stratum
        for s_ in np.unique(st):
            strata.append([np.flatnonzero(g25 == c) for c in np.unique(g25[st == s_])])
        n_single = sum(len(l) == 1 for l in strata)
        print(f"\n[{o}] n2025={n25}, clusters={len(np.unique(g25))}, strata={len(strata)} "
              f"(PSU per stratum: {sorted(len(l) for l in strata)}); single-PSU strata kept fixed (weights unchanged): {n_single}")

        def delta(wt):
            return wauc(y25, p_g, wt) - wauc(y25, p_l, wt)

        full = a_g - a_l
        assert abs(delta(w25) - full) < 1e-12
        ds = []
        for _ in range(B):
            wt = w25.copy()
            for lst in strata:
                nh = len(lst)
                if nh < 2:
                    continue
                cnt = np.bincount(rng.integers(0, nh, nh - 1), minlength=nh)  # Rao-Wu: n_h-1 draws
                mult = nh / (nh - 1) * cnt
                assert abs(mult.sum() - nh) < 1e-9  # replicate multipliers sum to n_h per stratum
                for ix, m in zip(lst, mult):
                    wt[ix] = w25[ix] * m
            ds.append(delta(wt))
        ds = np.array(ds)
        lo, hi = np.percentile(ds, [2.5, 97.5])
        print(f"   AUC_w LR={a_l:.4f}, LightGBM={a_g:.4f}; dAUC full-sample={full:+.4f}; "
              f"bootstrap mean={ds.mean():+.4f}, SE={ds.std(ddof=1):.4f}; 95% percentile CI [{lo:+.4f}, {hi:+.4f}] (B={len(ds)})")


# ---------------------------------------------------------------- C3
def std_pr(fi, d, var, a, b):
    """Standardized PR (set exposure to a vs b for everyone, weighted mean of predictions) + delta-method log-SE."""
    res, w = fi["res"], d["WEIGHT"].to_numpy()
    spec = res.model.data.model_spec
    out = []
    for val in (a, b):
        dd = d.copy()
        dd[var] = val
        X = np.asarray(build_design_matrices([spec], dd)[0])
        assert X.shape[1] == len(res.params)
        p = 1 / (1 + np.exp(-X @ res.params.to_numpy()))
        r = np.sum(w * p) / w.sum()
        g = (X * (w * p * (1 - p))[:, None]).sum(0) / np.sum(w * p)  # d log r / d beta
        out.append((r, g))
    (ra, ga), (rb, gb) = out
    gl = ga - gb
    se = float(np.sqrt(gl @ res.cov_params().to_numpy() @ gl))
    return ra, rb, ra / rb, se


def evalue(rr):
    rr = max(rr, 1 / rr)
    return rr + np.sqrt(rr * (rr - 1))


def c3(df):
    print("\n" + "=" * 90, "\nC3. E-values (VanderWeele & Ding 2017) from standardized prevalence ratios\n" + "=" * 90)
    print("PR = ratio of weighted mean predicted risks with exposure set to the high vs the low level for everyone;")
    print("log-PR SE by delta method with the cluster-robust covariance; t(G-H) 95% CI. E = RR + sqrt(RR(RR-1)).")
    print("Comparison column: sqrt(OR) approximation of RR (VanderWeele & Ding), E-value of the point estimate.")
    d0 = df.copy()
    d0["sm_hi"] = np.where(d0["sm_grp"].isin(["6", "7", "8"]), 1.0, 0.0)
    d0.loc[d0["sm_grp"].isna(), "sm_hi"] = np.nan
    for o in OUT:
        for yr in (2023, 2025):
            sub = d0[d0["year"] == yr]
            for lbl, term, var, hi, lo, key, extra in [
                ("8 vs 1", SM_TERM, "sm_grp", "8", "1", SM8_KEY, []),
                ("6-8 vs 1-5", "sm_hi", "sm_hi", 1.0, 0.0, "sm_hi", ["sm_grp"]),
            ]:
                col = "sm_grp" if var == "sm_grp" else "sm_hi"
                req = [o, col] + REQ[1:] + extra
                req = list(dict.fromkeys(req))
                fi = fit_weighted_cluster_logit(sub, f"{o} ~ {term} + {COV}", req)
                if var == "sm_grp" and yr == 2023 and o == "sad_hopeless":
                    assert round(fi["table"].loc[key, "OR"], 2) == 1.65
                d = sub.loc[fi["data_index"]]
                ra, rb, pr, se = std_pr(fi, d, var, hi, lo)
                tc = stats.t.ppf(.975, fi["df_design"])
                clo, chi = pr * np.exp(-tc * se), pr * np.exp(tc * se)
                e_pt = evalue(pr)
                e_ci = 1.0 if clo <= 1 else evalue(clo)
                orv = fi["table"].loc[key]
                e_or = evalue(np.sqrt(orv["OR"]))
                e_or_ci = 1.0 if orv["CI_lo"] <= 1 else evalue(np.sqrt(orv["CI_lo"]))
                print(f"[{o} {yr}] {lbl:10s}: OR={orv['OR']:.2f} [{orv['CI_lo']:.2f}, {orv['CI_hi']:.2f}]; risks {ra*100:.1f}% vs {rb*100:.1f}%; "
                      f"PR={pr:.3f} [{clo:.3f}, {chi:.3f}]; E(point)={e_pt:.2f}, E(CI)={e_ci:.2f} | sqrt(OR): E(point)={e_or:.2f}, E(CI)={e_or_ci:.2f}")


# ---------------------------------------------------------------- C4
def c4(df):
    print("\n" + "=" * 90, "\nC4. poor_mental_health (1-5): threshold-wise weighted binary logits, SM 8 vs 1\n" + "=" * 90)
    print("OrderedModel (statsmodels) has no survey-weight argument, so a weighted cumulative logit is not available;")
    print("the proportional-odds check is done with separate weighted logits Y>=k (k=2..5), same covariates, cluster-robust t(G-H) CIs.")
    for yr in (2023, 2025):
        sub = df[df["year"] == yr].copy()
        need = ["poor_mental_health"] + REQ
        sub = sub[need + ["WEIGHT", "stratum_id", "cluster"]].dropna().copy()
        print(f"\nYear {yr}: n={len(sub)}; distribution of poor_mental_health (weighted %): " +
              ", ".join(f"{k}:{100*sub.loc[sub.poor_mental_health==k,'WEIGHT'].sum()/sub.WEIGHT.sum():.1f}" for k in range(1, 6)))
        stack, coefs = [], {}
        for k in (2, 3, 4, 5):
            s = sub.copy()
            s["y"] = (s["poor_mental_health"] >= k).astype(float)
            s["thr"] = k
            fi = fit_weighted_cluster_logit(s, f"y ~ {SM_TERM} + {COV}", ["y"] + REQ)
            t = fi["table"].loc[SM8_KEY]
            coefs[k] = t
            print(f"   Y>={k}: weighted prev={100*np.average(s.y, weights=s.WEIGHT):.1f}%  OR 8 vs 1 = {t['OR']:.2f} [{t['CI_lo']:.2f}, {t['CI_hi']:.2f}], p={t['p']:.4g}")
            stack.append(s)
        if yr == 2023:
            assert round(coefs[4]["OR"], 2) == 2.46, coefs[4]["OR"]
        st = pd.concat(stack)
        fi = fit_weighted_cluster_logit(st, f"y ~ C(thr, Treatment(2)) * ({SM_TERM} + {COV})", ["y", "thr"] + REQ)
        names = list(fi["res"].params.index)
        sm8 = [n for n in names if "[T.8]" in n and "sm_grp" in n]
        base = [n for n in sm8 if "thr" not in n][0]
        L = np.zeros((3, len(names)))
        for i, k in enumerate((3, 4, 5)):
            nk = [n for n in sm8 if f"[T.{k}]" in n and "thr" in n][0]
            L[i, names.index(nk)] = 1.0
        assert base == SM8_KEY
        beta = fi["res"].params.to_numpy()
        cov = fi["res"].cov_params().to_numpy()
        lb = L @ beta
        F = float(lb @ np.linalg.solve(L @ cov @ L.T, lb)) / 3
        print(f"   Equality of the 8-vs-1 log-OR across thresholds (stacked model, cluster covariance): F(3, {fi['df_design']})={F:.3f}, "
              f"p={stats.f.sf(F, 3, fi['df_design']):.4f}; log-OR differences vs >=2: " + ", ".join(f"{x:+.3f}" for x in lb))


def main():
    df = load_and_prepare()
    c1(df)
    c3(df)
    c4(df)
    c2(df)


if __name__ == "__main__":
    main()

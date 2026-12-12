"""Main Statistical Analysis for CDC YRBS 2023 (primary) and 2025 (replication).

Answers Q1-Q5 on top of the reviewed EDA dataset (outputs/data/yrbs_2023_2025.csv):
  - Descriptive WEIGHT-weighted prevalence tables for 2023 by social_media levels
    (full 8 codes matching EDA + 5-level EDA grouping 1 / 2-5 / 6 / 7 / 8) and by sex.
  - Weighted logistic regression via statsmodels GLM(Binomial, var_weights=WEIGHT)
    with cluster-robust standard errors by cluster = (year, STRATUM, PSU).
    Inference uses Student's t with df = G - H (clusters - strata) per model for
    individual CIs/p-values and F(q, G - H) for joint/block Wald tests.
    Note: approximates (without within-stratum centering or FPC) full design-based
    Taylor linearisation.
  - Per-model complete-case analysis (no imputation), reporting exact n and dropped rows,
    plus a like-for-like unadjusted refit on the Full-model complete-case sample.
  - Q1: Unadjusted association & shape across social_media groups (ref=1) in 2023,
        with formal t-based Wald contrasts for 7 vs 6 and 8 vs 6.
  - Q2: Adjusted association controlling for sex, sleep (ref=8h), cyberbullied (Core)
        and additionally grade (ref=9th), active_days (Full) in 2023.
  - Q3: Sex moderation (social_media x sex interaction on OR scale + sex-stratified
        adjusted models) in 2023 (and replication check in 2025).
  - Q4: Contrast comparison of social_media (8 vs 1), sleep (<=4h vs 8h), and
        cyberbullied (Yes vs No) in 2023, including formal Wald contrasts
        (beta_cyberbullied - beta_SM8 and beta_sleep<=4h - beta_SM8) with t-based CIs.
  - Q5: Replication of the 2023 Full adjusted model on 2025.
  - Secondary predictive baseline: sklearn LogisticRegression on 2023 sad_hopeless
    with GroupShuffleSplit (80/20 by (year, STRATUM, PSU) cluster, random_state=42),
    preprocessing fitted on train only.
  - Figures:
      outputs/figures/07_2023_adjusted_ors_forest.png
      outputs/figures/08_2023_vs_2025_or_comparison.png
"""

from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

import r_primary_io as rio

# Reproducibility seed
SEED = 42
np.random.seed(SEED)

# Paths relative to this script
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"

from data_loader import DATA_PATH, SM_GRP_ORDER, load_and_prepare  # noqa: E402,F401  (moved; re-exported)

SM_RAW_LABELS = {
    1: "Do not use",
    2: "Few times/mo",
    3: "~Once/wk",
    4: "Few times/wk",
    5: "~Once/day",
    6: "Several/day",
    7: "~Once/hr",
    8: ">Once/hr",
}

SM_GRP_LABELS = {
    "1": "1: Do not use",
    "2-5": "2-5: Monthly to ~1/day",
    "6": "6: Several/day",
    "7": "7: ~Once/hr",
    "8": "8: >Once/hr",
}


def weighted_prev(sub: pd.DataFrame, outcome_col: str) -> tuple[int, float, float]:
    """Return (n_valid, unweighted_pct, weight_weighted_pct) for a 0/1 outcome."""
    valid = sub[outcome_col].notna()
    n_valid = int(valid.sum())
    if n_valid == 0:
        return 0, np.nan, np.nan
    unw = float(sub.loc[valid, outcome_col].mean() * 100.0)
    valid_w = valid & sub["WEIGHT"].notna() & (sub["WEIGHT"] > 0)
    w = sub.loc[valid_w, "WEIGHT"].to_numpy(dtype=float)
    y = sub.loc[valid_w, outcome_col].to_numpy(dtype=float)
    wgt = float(np.sum(w * y) / np.sum(w) * 100.0)
    return n_valid, unw, wgt


def print_descriptive_2023(df23: pd.DataFrame) -> None:
    """Print 2023 descriptive WEIGHT-weighted prevalence tables matching EDA."""
    print("=" * 88)
    print("SECTION 1: 2023 DESCRIPTIVE WEIGHTED PREVALENCE BY SOCIAL MEDIA")
    print("=" * 88)
    print("Note: Weighted % are WEIGHT-weighted point estimates (matching src/eda.py).")

    # 1A. Full 8 raw levels (exact match check against EDA)
    print("\n--- 1A. 2023 by raw social_media code (1-8) ---")
    print(
        f"  {'Code':>4s} {'Label':<14s} | {'n_sad':>6s} {'Sad_Unw%':>8s} {'Sad_Wgt%':>8s} | "
        f"{'n_pmh':>6s} {'PMH_Unw%':>8s} {'PMH_Wgt%':>8s}"
    )
    for code in range(1, 9):
        g = df23[df23["social_media"] == code]
        ns, us, ws = weighted_prev(g, "sad_hopeless")
        np_, up, wp = weighted_prev(g, "pmh_high")
        print(
            f"  {code:4d} {SM_RAW_LABELS[code]:<14s} | {ns:6d} {us:8.2f} {ws:8.2f} | "
            f"{np_:6d} {up:8.2f} {wp:8.2f}"
        )

    # 1B. Grouped 5 levels (EDA grouping: 1 / 2-5 / 6 / 7 / 8)
    print("\n--- 1B. 2023 by EDA social_media group (1 / 2-5 / 6 / 7 / 8) ---")
    print(
        f"  {'Group':<5s} {'Label':<24s} | {'n_sad':>6s} {'Sad_Unw%':>8s} {'Sad_Wgt%':>8s} | "
        f"{'n_pmh':>6s} {'PMH_Unw%':>8s} {'PMH_Wgt%':>8s}"
    )
    for grp in SM_GRP_ORDER:
        g = df23[df23["sm_grp"] == grp]
        ns, us, ws = weighted_prev(g, "sad_hopeless")
        np_, up, wp = weighted_prev(g, "pmh_high")
        print(
            f"  {grp:<5s} {SM_GRP_LABELS[grp]:<24s} | {ns:6d} {us:8.2f} {ws:8.2f} | "
            f"{np_:6d} {up:8.2f} {wp:8.2f}"
        )

    # 1C. 2023 by EDA social_media group x sex (context for Q3 absolute vs OR scale)
    print("\n--- 1C. 2023 by EDA social_media group x sex (Weighted %) ---")
    print(
        f"  {'Sex':<7s} {'Group':<5s} | {'n_sad':>6s} {'Sad_Wgt%':>8s} | {'n_pmh':>6s} {'PMH_Wgt%':>8s}"
    )
    for sex_code, sex_lbl in [(1.0, "Female"), (2.0, "Male")]:
        w_sad_1 = w_sad_8 = w_pmh_1 = w_pmh_8 = np.nan
        for grp in SM_GRP_ORDER:
            g = df23[(df23["sex"] == sex_code) & (df23["sm_grp"] == grp)]
            ns, _, ws = weighted_prev(g, "sad_hopeless")
            np_, _, wp = weighted_prev(g, "pmh_high")
            if grp == "1":
                w_sad_1, w_pmh_1 = ws, wp
            elif grp == "8":
                w_sad_8, w_pmh_8 = ws, wp
            print(f"  {sex_lbl:<7s} {grp:<5s} | {ns:6d} {ws:8.2f} | {np_:6d} {wp:8.2f}")
        print(
            f"    -> {sex_lbl} (8 vs 1): sad_hopeless diff={w_sad_8 - w_sad_1:+.2f} pp "
            f"(ratio={w_sad_8 / w_sad_1:.2f}); pmh_high diff={w_pmh_8 - w_pmh_1:+.2f} pp "
            f"(ratio={w_pmh_8 / w_pmh_1:.2f})"
        )


def fit_weighted_cluster_logit(
    sub: pd.DataFrame,
    formula: str,
    required_cols: list[str],
    verify_sandwich: bool = False,
    n_total_override: int | None = None,
) -> dict:
    """Fit weighted GLM Binomial with cluster-robust SE by (year, STRATUM, PSU).

    Uses var_weights=WEIGHT so nobs and df_resid reflect row counts, while the score
    equations and cluster-robust sandwich covariance match weighted logistic regression.
    Per-parameter CIs and p-values are computed using Student's t with df = G - H
    (clusters minus strata) for the model's complete-case sample.
    """
    n_total = n_total_override if n_total_override is not None else len(sub)
    d = sub[required_cols + ["WEIGHT", "stratum_id", "cluster"]].dropna().copy()
    n_used = len(d)
    n_dropped = n_total - n_used
    pct_dropped = n_dropped / n_total * 100.0
    n_clusters = int(d["cluster"].nunique())
    n_strata = int(d["stratum_id"].nunique())
    df_design = n_clusters - n_strata
    assert df_design > 0, f"Invalid design df={df_design} (G={n_clusters}, H={n_strata})"

    with warnings.catch_warnings():
        # statsmodels emits SpecificationWarning for cov_type='cluster' with var_weights;
        # verify_sandwich confirms it matches the exact weighted cluster sandwich estimator.
        warnings.filterwarnings("ignore", message="cov_type not fully supported")
        res = smf.glm(
            formula,
            data=d,
            family=sm.families.Binomial(),
            var_weights=d["WEIGHT"],
        ).fit(cov_type="cluster", cov_kwds={"groups": d["cluster"]})

    max_se_diff = None
    if verify_sandwich:
        X = res.model.exog
        y = res.model.endog
        w = d["WEIGHT"].to_numpy(dtype=float)
        mu = res.mu
        score = (w * (y - mu))[:, None] * X
        hess_w = w * mu * (1.0 - mu)
        bread = np.linalg.inv(X.T @ (hess_w[:, None] * X))
        cl = d["cluster"].to_numpy()
        u_cl = np.unique(cl)
        G = len(u_cl)
        N, k = X.shape
        meat = np.zeros((k, k))
        for g in u_cl:
            sg = score[cl == g].sum(axis=0)
            meat += np.outer(sg, sg)
        cov_manual = (G / (G - 1)) * ((N - 1) / (N - k)) * (bread @ meat @ bread)
        se_manual = np.sqrt(np.diag(cov_manual))
        max_se_diff = float(np.max(np.abs(res.bse.to_numpy() - se_manual)))
        assert max_se_diff < 1e-10, f"Sandwich SE mismatch: {max_se_diff}"

    # Design-df Student's t inference: df = G - H
    t_crit = float(stats.t.ppf(0.975, df=df_design))
    beta = res.params
    se = res.bse
    t_stat = beta / se
    p_t = pd.Series(2.0 * stats.t.sf(np.abs(t_stat), df=df_design), index=beta.index)
    ci_lo_log = beta - t_crit * se
    ci_hi_log = beta + t_crit * se

    tbl = pd.DataFrame(
        {
            "coef": beta,
            "se": se,
            "t": t_stat,
            "OR": np.exp(beta),
            "CI_lo": np.exp(ci_lo_log),
            "CI_hi": np.exp(ci_hi_log),
            "p": p_t,
        }
    )
    return {
        "res": res,
        "table": tbl,
        "data_index": d.index,
        "n_total": n_total,
        "n": n_used,
        "n_dropped": n_dropped,
        "pct_dropped": pct_dropped,
        "n_clusters": n_clusters,
        "n_strata": n_strata,
        "df_design": df_design,
        "max_se_diff": max_se_diff,
    }


def wald_block_f_test(fit_info: dict, substr: str) -> tuple[float, int, int, float]:
    """Cluster-robust joint Wald F-test: F = (chi2 / q) ~ F(q, G - H)."""
    res = fit_info["res"]
    df_denom = fit_info["df_design"]
    names = list(res.params.index)
    idxs = [i for i, name in enumerate(names) if substr in name]
    q = len(idxs)
    beta = res.params.to_numpy()[idxs]
    cov = res.cov_params().to_numpy()[np.ix_(idxs, idxs)]
    w_stat = float(beta @ np.linalg.solve(cov, beta))
    f_stat = w_stat / q
    p_val = float(stats.f.sf(f_stat, dfn=q, dfd=df_denom))
    return f_stat, q, df_denom, p_val


def linear_contrast_t_test(fit_info: dict, term_a: str, term_b: str) -> dict:
    """t-based Wald contrast for beta_a - beta_b -> OR_a / OR_b with df = G - H."""
    res = fit_info["res"]
    df_design = fit_info["df_design"]
    cov = res.cov_params()
    diff = float(res.params[term_a] - res.params[term_b])
    var_diff = float(cov.loc[term_a, term_a] + cov.loc[term_b, term_b] - 2.0 * cov.loc[term_a, term_b])
    se_diff = float(np.sqrt(var_diff))
    t_val = diff / se_diff
    t_crit = float(stats.t.ppf(0.975, df=df_design))
    p_val = float(2.0 * stats.t.sf(np.abs(t_val), df=df_design))
    return {
        "diff": diff,
        "se": se_diff,
        "t": t_val,
        "df": df_design,
        "ratio": float(np.exp(diff)),
        "CI_lo": float(np.exp(diff - t_crit * se_diff)),
        "CI_hi": float(np.exp(diff + t_crit * se_diff)),
        "p": p_val,
    }


def clean_term_name(raw: str) -> str:
    """Human-readable label for statsmodels formula terms."""
    mapping = {
        "Intercept": "Intercept",
        "C(sm_grp, Treatment('1'))[T.2-5]": "SM: 2-5 vs 1 (Do not use)",
        "C(sm_grp, Treatment('1'))[T.6]": "SM: 6 (Several/day) vs 1",
        "C(sm_grp, Treatment('1'))[T.7]": "SM: 7 (~Once/hr) vs 1",
        "C(sm_grp, Treatment('1'))[T.8]": "SM: 8 (>Once/hr) vs 1",
        "C(sm_grp, Treatment('1'))[T.2-5]:sex_f": "SM(2-5) x Female [ROR]",
        "C(sm_grp, Treatment('1'))[T.6]:sex_f": "SM(6) x Female [ROR]",
        "C(sm_grp, Treatment('1'))[T.7]:sex_f": "SM(7) x Female [ROR]",
        "C(sm_grp, Treatment('1'))[T.8]:sex_f": "SM(8) x Female [ROR]",
        "C(sleep, Treatment(5.0))[T.1.0]": "Sleep: <=4h vs 8h",
        "C(sleep, Treatment(5.0))[T.2.0]": "Sleep: 5h vs 8h",
        "C(sleep, Treatment(5.0))[T.3.0]": "Sleep: 6h vs 8h",
        "C(sleep, Treatment(5.0))[T.4.0]": "Sleep: 7h vs 8h",
        "C(sleep, Treatment(5.0))[T.6.0]": "Sleep: 9h vs 8h",
        "C(sleep, Treatment(5.0))[T.7.0]": "Sleep: >=10h vs 8h",
        "C(grade, Treatment(1.0))[T.2.0]": "Grade: 10th vs 9th",
        "C(grade, Treatment(1.0))[T.3.0]": "Grade: 11th vs 9th",
        "C(grade, Treatment(1.0))[T.4.0]": "Grade: 12th vs 9th",
        "C(grade, Treatment(1.0))[T.5.0]": "Grade: Other/Ungraded vs 9th",
        "sex_f": "Sex: Female vs Male",
        "cyberbullied": "Cyberbullied: Yes vs No",
        "active_d": "Active days: per +1 day/wk",
    }
    return mapping.get(raw, raw)


def format_p(p: float) -> str:
    if p < 0.0001:
        return "<0.0001"
    return f"{p:.4f}"


def print_or_table(fit_info: dict, title: str, terms: list[str] | None = None, ratio_label: str = "OR") -> None:
    """Print compact formatted odds-ratio table with n, dropped rows, clusters, strata, df."""
    print(
        f"\n{title}\n"
        f"  n={fit_info['n']}/{fit_info['n_total']} "
        f"(dropped={fit_info['n_dropped']}, {fit_info['pct_dropped']:.2f}%), "
        f"clusters={fit_info['n_clusters']}, strata={fit_info['n_strata']}, df={fit_info['df_design']}"
    )
    tbl = fit_info["table"]
    if terms is not None:
        tbl = tbl.loc[terms]
    chk = "CI_lo_sm" in tbl.columns  # R intervals with a statsmodels check column
    src = "R survey" if chk else "statsmodels"
    print(f"  {'Term':<30s} | {ratio_label:>7s} {'95% t-CI':>17s} | {'p (t)':>8s}"
          + (f" | {'statsmodels CI (check)':>22s} {'p_sm':>8s} {'SE R/sm':>7s}" if chk else "") + f"   [{src}]")
    print("  " + "-" * (69 + (42 if chk else 0)))
    for raw_name, row in tbl.iterrows():
        if raw_name == "Intercept":
            continue
        lbl = clean_term_name(raw_name)
        ci_str = f"[{row['CI_lo']:.2f}, {row['CI_hi']:.2f}]"
        extra = (f" | {'[%.2f, %.2f]' % (row['CI_lo_sm'], row['CI_hi_sm']):>22s} {format_p(row['p_sm']):>8s} {row['se_ratio']:7.3f}"
                 if chk else "")
        print(f"  {lbl:<30s} | {row['OR']:7.2f} {ci_str:>17s} | {format_p(row['p']):>8s}{extra}")


def r_block_line(fit_info: dict, substr: str, wave: int, outcome: str, model: str, name: str) -> tuple[float, int, int, float]:
    """R block Wald F (primary df = G - H) plus the statsmodels value as a check."""
    f_r, q_r, df_r, p_r, p_res = rio.block(wave, outcome, model, name)
    f_s, q_s, _, p_s = wald_block_f_test(fit_info, substr)
    assert q_r == q_s, (q_r, q_s)
    return f_r, q_r, df_r, p_r, f"[R survey; p at df.residual={format_p(p_res)}; statsmodels check F={f_s:.2f}, p={format_p(p_s)}]"


def print_contrast_line(label: str, c: dict) -> None:
    print(
        f"  {label:<36s}: ratio={c['ratio']:.2f} "
        f"[{c['CI_lo']:.2f}, {c['CI_hi']:.2f}], t({c['df']})={c['t']:.2f}, p={format_p(c['p'])}"
    )


def run_predictive_baseline_2023(df23: pd.DataFrame) -> None:
    """Secondary predictive baseline: sklearn LogisticRegression on 2023 sad_hopeless.

    Uses GroupShuffleSplit by cluster=(year, STRATUM, PSU) so students from the same
    school/PSU never appear in both train and test.
    """
    print("\n" + "=" * 88)
    print("SECTION 6 (SECONDARY): PREDICTIVE BASELINE (2023 sad_hopeless, GroupShuffleSplit)")
    print("=" * 88)
    cols = ["sad_hopeless", "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d", "WEIGHT", "cluster"]
    d = df23[cols].dropna().copy()
    X = d[["sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]]
    y = d["sad_hopeless"].astype(int).to_numpy()
    w = d["WEIGHT"].to_numpy(dtype=float)
    groups = d["cluster"].to_numpy()

    gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=SEED)
    tr_idx, te_idx = next(gss.split(X, y, groups))
    X_tr, X_te = X.iloc[tr_idx], X.iloc[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]
    w_tr, w_te = w[tr_idx], w[te_idx]
    cl_tr = len(np.unique(groups[tr_idx]))
    cl_te = len(np.unique(groups[te_idx]))
    assert len(set(groups[tr_idx]).intersection(set(groups[te_idx]))) == 0

    pre = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), ["sm_grp", "sleep", "grade"]),
            ("num", "passthrough", ["sex_f", "cyberbullied", "active_d"]),
        ]
    )
    pipe = Pipeline(
        steps=[
            ("pre", pre),
            ("clf", LogisticRegression(max_iter=1000, random_state=SEED)),
        ]
    )
    # Preprocessing fitted strictly on train; weighted fit using train survey WEIGHT
    pipe.fit(X_tr, y_tr, clf__sample_weight=w_tr)
    prob_te = pipe.predict_proba(X_te)[:, 1]

    unw_base = float(y_te.mean())
    unw_roc = float(roc_auc_score(y_te, prob_te))
    unw_pr = float(average_precision_score(y_te, prob_te))

    wgt_base = float(np.average(y_te, weights=w_te))
    wgt_roc = float(roc_auc_score(y_te, prob_te, sample_weight=w_te))
    wgt_pr = float(average_precision_score(y_te, prob_te, sample_weight=w_te))

    print(
        f"  Complete cases: n={len(d)}/{len(df23)} (dropped={len(df23)-len(d)}, "
        f"{(len(df23)-len(d))/len(df23)*100:.2f}%), clusters={len(np.unique(groups))}"
    )
    print(
        f"  GroupShuffleSplit 80/20 by (year, STRATUM, PSU) (random_state={SEED}): "
        f"train n={len(X_tr)} ({cl_tr} clusters), test n={len(X_te)} ({cl_te} clusters)"
    )
    print(f"  Test metrics (unweighted): base_rate={unw_base:.4f}, ROC-AUC={unw_roc:.4f}, PR-AUC={unw_pr:.4f}")
    print(f"  Test metrics (weighted)  : base_rate={wgt_base:.4f}, ROC-AUC={wgt_roc:.4f}, PR-AUC={wgt_pr:.4f}")


def make_figure_07_forest_2023(fit_sad_23: dict, fit_pmh_23: dict) -> Path:
    """Figure 07: 2023 Full adjusted OR forest plot with t(G-H) 95% CIs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    ordered_specs = [
        ("C(sm_grp, Treatment('1'))[T.2-5]", "Social media: 2-5 vs 1 (None)", "#1f77b4"),
        ("C(sm_grp, Treatment('1'))[T.6]", "Social media: 6 (Several/day) vs 1", "#1f77b4"),
        ("C(sm_grp, Treatment('1'))[T.7]", "Social media: 7 (~Once/hr) vs 1", "#1f77b4"),
        ("C(sm_grp, Treatment('1'))[T.8]", "Social media: 8 (>Once/hr) vs 1", "#1f77b4"),
        ("C(sleep, Treatment(5.0))[T.1.0]", "Sleep: <=4h vs 8h", "#d62728"),
        ("C(sleep, Treatment(5.0))[T.2.0]", "Sleep: 5h vs 8h", "#d62728"),
        ("C(sleep, Treatment(5.0))[T.3.0]", "Sleep: 6h vs 8h", "#d62728"),
        ("C(sleep, Treatment(5.0))[T.4.0]", "Sleep: 7h vs 8h", "#d62728"),
        ("C(sleep, Treatment(5.0))[T.6.0]", "Sleep: 9h vs 8h", "#d62728"),
        ("C(sleep, Treatment(5.0))[T.7.0]", "Sleep: >=10h vs 8h", "#d62728"),
        ("cyberbullied", "Cyberbullied: Yes vs No", "#ff7f0e"),
        ("sex_f", "Sex: Female vs Male", "#9467bd"),
        ("active_d", "Active days: per +1 day/wk", "#2ca02c"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 7.2), sharey=True)
    y_pos = np.arange(len(ordered_specs))

    panels = [
        (
            axes[0],
            fit_sad_23,
            f"Sad / Hopeless (>=2 wks, 2023)\nn={fit_sad_23['n']}, {fit_sad_23['n_clusters']} cl., df={fit_sad_23['df_design']}",
        ),
        (
            axes[1],
            fit_pmh_23,
            f"Poor Mental Health: Most/Always (2023)\nn={fit_pmh_23['n']}, {fit_pmh_23['n_clusters']} cl., df={fit_pmh_23['df_design']}",
        ),
    ]

    for ax, fit_info, title in panels:
        tbl = fit_info["table"]
        ax.axvline(1.0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
        for sep_y in [3.5, 9.5, 10.5, 11.5]:
            ax.axhline(sep_y, color="#dddddd", linestyle="-", linewidth=0.8, zorder=0)

        for idx, (term, _, color) in enumerate(ordered_specs):
            or_val = tbl.loc[term, "OR"]
            lo = tbl.loc[term, "CI_lo"]
            hi = tbl.loc[term, "CI_hi"]
            ax.errorbar(
                or_val,
                idx,
                xerr=[[or_val - lo], [hi - or_val]],
                fmt="o",
                color=color,
                ecolor=color,
                elinewidth=1.8,
                capsize=3.5,
                markersize=6,
                zorder=3,
            )
            ax.text(
                hi * 1.07,
                idx,
                f"{or_val:.2f} ({lo:.2f}-{hi:.2f})",
                va="center",
                ha="left",
                fontsize=8.2,
                color="#222222",
            )

        ax.set_xscale("log")
        ax.set_xlim(0.45, 15.0)
        ax.set_xticks([0.5, 1.0, 2.0, 4.0, 6.0])
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Adjusted Odds Ratio (log scale, 95% t(G-H) cluster-robust CI)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl, _ in ordered_specs], fontsize=9.2)
    axes[0].invert_yaxis()

    fig.suptitle(
        "YRBS 2023: Adjusted Odds Ratios for Mental Health Outcomes (Full Weighted Logistic Model; Grade Adjusted)",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out_path = FIG_DIR / "07_2023_adjusted_ors_forest.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def make_figure_08_replication_2023_vs_2025(
    fit_sad_23: dict,
    fit_sad_25: dict,
    fit_pmh_23: dict,
    fit_pmh_25: dict,
) -> Path:
    """Figure 08: 2023 (main) vs 2025 (replication) adjusted OR comparison with t(G-H) 95% CIs."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    ordered_specs = [
        ("C(sm_grp, Treatment('1'))[T.2-5]", "SM: 2-5 vs 1 (None)"),
        ("C(sm_grp, Treatment('1'))[T.6]", "SM: 6 (Several/day) vs 1"),
        ("C(sm_grp, Treatment('1'))[T.7]", "SM: 7 (~Once/hr) vs 1"),
        ("C(sm_grp, Treatment('1'))[T.8]", "SM: 8 (>Once/hr) vs 1"),
        ("C(sleep, Treatment(5.0))[T.1.0]", "Sleep: <=4h vs 8h"),
        ("C(sleep, Treatment(5.0))[T.2.0]", "Sleep: 5h vs 8h"),
        ("C(sleep, Treatment(5.0))[T.3.0]", "Sleep: 6h vs 8h"),
        ("C(sleep, Treatment(5.0))[T.4.0]", "Sleep: 7h vs 8h"),
        ("C(sleep, Treatment(5.0))[T.6.0]", "Sleep: 9h vs 8h"),
        ("C(sleep, Treatment(5.0))[T.7.0]", "Sleep: >=10h vs 8h"),
        ("cyberbullied", "Cyberbullied: Yes vs No"),
        ("sex_f", "Sex: Female vs Male"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13.8, 6.8), sharey=True)
    y_pos = np.arange(len(ordered_specs))
    offset = 0.16

    c23 = "#1f77b4"
    c25 = "#d62728"

    panels = [
        (
            axes[0],
            fit_sad_23,
            fit_sad_25,
            f"Sad / Hopeless (>=2 wks)\n2023: n={fit_sad_23['n']} (df={fit_sad_23['df_design']}) | "
            f"2025: n={fit_sad_25['n']} (df={fit_sad_25['df_design']})",
        ),
        (
            axes[1],
            fit_pmh_23,
            fit_pmh_25,
            f"Poor Mental Health (Most/Always)\n2023: n={fit_pmh_23['n']} (df={fit_pmh_23['df_design']}) | "
            f"2025: n={fit_pmh_25['n']} (df={fit_pmh_25['df_design']})",
        ),
    ]

    for ax, f23, f25, title in panels:
        t23 = f23["table"]
        t25 = f25["table"]
        ax.axvline(1.0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
        for sep_y in [3.5, 9.5, 10.5]:
            ax.axhline(sep_y, color="#dddddd", linestyle="-", linewidth=0.8, zorder=0)

        for idx, (term, _) in enumerate(ordered_specs):
            or23, lo23, hi23 = t23.loc[term, "OR"], t23.loc[term, "CI_lo"], t23.loc[term, "CI_hi"]
            ax.errorbar(
                or23,
                idx - offset,
                xerr=[[or23 - lo23], [hi23 - or23]],
                fmt="o",
                color=c23,
                ecolor=c23,
                elinewidth=1.7,
                capsize=3,
                markersize=5.8,
                label="2023 (Main)" if idx == 0 else None,
                zorder=3,
            )
            or25, lo25, hi25 = t25.loc[term, "OR"], t25.loc[term, "CI_lo"], t25.loc[term, "CI_hi"]
            ax.errorbar(
                or25,
                idx + offset,
                xerr=[[or25 - lo25], [hi25 - or25]],
                fmt="s",
                color=c25,
                ecolor=c25,
                elinewidth=1.7,
                capsize=3,
                markersize=5.5,
                label="2025 (Replication)" if idx == 0 else None,
                zorder=3,
            )

        ax.set_xscale("log")
        ax.set_xlim(0.26, 8.2)
        ax.set_xticks([0.5, 1.0, 2.0, 4.0, 6.0])
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Adjusted Odds Ratio (log scale, 95% t(G-H) cluster-robust CI)")
        ax.set_title(title, fontweight="bold")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([lbl for _, lbl in ordered_specs], fontsize=9.3)
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.945), ncol=2, frameon=False, fontsize=10)

    fig.suptitle(
        "Replication Check (Q5): Adjusted Odds Ratios in YRBS 2023 (Main) vs 2025 (Replication)",
        fontsize=12,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    out_path = FIG_DIR / "08_2023_vs_2025_or_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    df = load_and_prepare()
    df23 = df[df["year"] == 2023].copy()
    df25 = df[df["year"] == 2025].copy()

    print("CDC YRBS 2023 (MAIN) & 2025 (REPLICATION) STATISTICAL ANALYSIS")
    print(f"Dataset: {DATA_PATH.relative_to(ROOT)} | total={len(df)} (2023={len(df23)}, 2025={len(df25)})")
    print(
        "Model specification: Weighted logistic regression via statsmodels GLM(Binomial, var_weights=WEIGHT)\n"
        "with cluster-robust SE by cluster=(year, STRATUM, PSU). Per-parameter CIs and p-values use\n"
        "Student's t with df = G - H (clusters - strata); joint/block Wald tests use F(q, G - H).\n"
        "Approximates (without within-stratum score centering or FPC) full design-based Taylor linearisation.\n"
        "Sleep reference = 8h (code 5, CDC teen minimum & 2023 trough). Per-model complete cases (no imputation).\n"
        "PRIMARY INTERVALS for the Full and interaction models (ORs, CIs, p, block F-tests, Q4 contrasts) come from\n"
        "R survey::svyglm (outputs/r_primary/*.csv, src/r_primary/primary_intervals.R; Taylor linearisation, t with\n"
        "df = degf(domain) = G - H); statsmodels values are printed only as a check. Unadjusted, Core and\n"
        "sex-stratified models below remain statsmodels.\n"
    )

    # -------------------------------------------------------------------------
    # Section 1: 2023 Descriptive weighted prevalence
    # -------------------------------------------------------------------------
    print_descriptive_2023(df23)

    # Formulas
    sm_term = "C(sm_grp, Treatment('1'))"
    sleep_term = "C(sleep, Treatment(5.0))"
    grade_term = "C(grade, Treatment(1.0))"
    sm6_key = "C(sm_grp, Treatment('1'))[T.6]"
    sm7_key = "C(sm_grp, Treatment('1'))[T.7]"
    sm8_key = "C(sm_grp, Treatment('1'))[T.8]"
    sleep4_key = "C(sleep, Treatment(5.0))[T.1.0]"

    def formulas_for(outcome: str) -> dict[str, tuple[str, list[str]]]:
        return {
            "unadj": (f"{outcome} ~ {sm_term}", [outcome, "sm_grp"]),
            "core": (
                f"{outcome} ~ {sm_term} + sex_f + {sleep_term} + cyberbullied",
                [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied"],
            ),
            "full": (
                f"{outcome} ~ {sm_term} + sex_f + {sleep_term} + cyberbullied + {grade_term} + active_d",
                [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"],
            ),
            "interact": (
                f"{outcome} ~ {sm_term} * sex_f + {sleep_term} + cyberbullied + {grade_term} + active_d",
                [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"],
            ),
            "strat": (
                f"{outcome} ~ {sm_term} + {sleep_term} + cyberbullied + {grade_term} + active_d",
                [outcome, "sm_grp", "sleep", "cyberbullied", "grade", "active_d"],
            ),
        }

    # -------------------------------------------------------------------------
    # Section 2: Q1 & Q2 (2023 MAIN)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("SECTION 2: Q1 (UNADJUSTED + SHAPE CONTRASTS) & Q2 (ADJUSTED: CORE AND FULL) — 2023 MAIN")
    print("=" * 88)

    fits_2023: dict[str, dict[str, dict]] = {}
    for outcome, out_label in [
        ("sad_hopeless", "sad_hopeless (MAIN outcome)"),
        ("pmh_high", "poor_mental_health 4-5 vs 1-3 (SECOND outcome)"),
    ]:
        fmap = formulas_for(outcome)
        fits_2023[outcome] = {}
        print(f"\n>>> OUTCOME (2023): {out_label}")

        # Unadjusted (Q1, full available sample)
        verify = outcome == "sad_hopeless"
        fit_u = fit_weighted_cluster_logit(df23, *fmap["unadj"], verify_sandwich=verify)
        if verify:
            print(f"  [Check] Manual weighted cluster sandwich SE max abs diff = {fit_u['max_se_diff']:.2e}")
        fits_2023[outcome]["unadj"] = fit_u
        f_u, q_u, df_u, p_u = wald_block_f_test(fit_u, "sm_grp")
        print_or_table(fit_u, f"[2023 Q1 Unadjusted (all available) — {outcome}]")
        print(f"  Joint Wald F-test (sm_grp): F({q_u}, {df_u})={f_u:.2f}, p={format_p(p_u)}")
        print_contrast_line("Shape contrast: SM 7 vs 6 (OR_7/OR_6)", linear_contrast_t_test(fit_u, sm7_key, sm6_key))
        print_contrast_line("Shape contrast: SM 8 vs 6 (OR_8/OR_6)", linear_contrast_t_test(fit_u, sm8_key, sm6_key))

        # Core adjusted (Q2a: sex, sleep, cyberbullied)
        fit_c = fit_weighted_cluster_logit(df23, *fmap["core"])
        fits_2023[outcome]["core"] = fit_c
        f_c, q_c, df_c, p_c = wald_block_f_test(fit_c, "sm_grp")
        print_or_table(fit_c, f"[2023 Q2 Core Adjusted (sex + sleep + cyberbullied) — {outcome}]")
        print(f"  Joint Wald F-test (sm_grp): F({q_c}, {df_c})={f_c:.2f}, p={format_p(p_c)}")

        # Full adjusted (Q2b: + grade + active_days) — MAIN ADJUSTED MODEL
        fit_f = rio.apply_r(fit_weighted_cluster_logit(df23, *fmap["full"]), 2023, outcome, "full")
        fits_2023[outcome]["full"] = fit_f

        # Like-for-like Unadjusted refit on the exact Full-model complete-case sample
        df23_full_cc = df23.loc[fit_f["data_index"]]
        fit_u_cc = fit_weighted_cluster_logit(
            df23_full_cc, *fmap["unadj"], n_total_override=len(df23)
        )
        fits_2023[outcome]["unadj_full_cc"] = fit_u_cc
        f_ucc, q_ucc, df_ucc, p_ucc = wald_block_f_test(fit_u_cc, "sm_grp")
        print_or_table(fit_u_cc, f"[2023 Q2 Unadjusted on Full-model sample (like-for-like) — {outcome}]")
        print(f"  Joint Wald F-test (sm_grp): F({q_ucc}, {df_ucc})={f_ucc:.2f}, p={format_p(p_ucc)}")

        f_f, q_f, df_f, p_f, chk_f = r_block_line(fit_f, "sm_grp", 2023, outcome, "full", "sm_grp")
        print_or_table(fit_f, f"[2023 Q2 Full Adjusted (+ grade + active_days) — {outcome}]")
        print(f"  Joint Wald F-test (sm_grp): F({q_f}, {df_f})={f_f:.2f}, p={format_p(p_f)} {chk_f}")
        print_contrast_line("Full shape contrast: SM 7 vs 6", linear_contrast_t_test(fit_f, sm7_key, sm6_key))
        print_contrast_line("Full shape contrast: SM 8 vs 6", linear_contrast_t_test(fit_f, sm8_key, sm6_key))

    # -------------------------------------------------------------------------
    # Section 3: Q3 (Sex Interaction & Stratified Models — 2023 MAIN)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("SECTION 3: Q3 — SEX MODERATION (social_media x sex, 2023 MAIN)")
    print("=" * 88)
    print("Note: Interaction terms on OR scale are Ratios of Odds Ratios (ROR = OR_Female / OR_Male).")

    for outcome, out_label in [
        ("sad_hopeless", "sad_hopeless"),
        ("pmh_high", "poor_mental_health 4-5"),
    ]:
        fmap = formulas_for(outcome)
        fit_int = rio.apply_r(fit_weighted_cluster_logit(df23, *fmap["interact"]), 2023, outcome, "interact")
        int_terms = [t for t in fit_int["table"].index if ":sex_f" in t]
        f_i, q_i, df_i, p_i, chk_i = r_block_line(fit_int, ":sex_f", 2023, outcome, "interact", "sm_grp:sex")
        print_or_table(
            fit_int,
            f"[2023 Q3 Interaction (Full + sm_grp*sex_f) — {out_label}]",
            terms=int_terms,
            ratio_label="ROR",
        )
        print(f"  Joint Wald F-test (sm_grp x sex): F({q_i}, {df_i})={f_i:.2f}, p={format_p(p_i)} {chk_i}")

        # Sex-stratified Full adjusted models (2023)
        for sex_val, sex_lbl in [(1.0, "Female"), (0.0, "Male")]:
            sub_sex = df23[df23["sex_f"] == sex_val]
            fit_s = fit_weighted_cluster_logit(sub_sex, *fmap["strat"])
            sm_terms = [t for t in fit_s["table"].index if "sm_grp" in t]
            f_s, q_s, df_s, p_s = wald_block_f_test(fit_s, "sm_grp")
            print_or_table(
                fit_s,
                f"[2023 Q3 Stratified Full ({sex_lbl}) — {out_label}]",
                terms=sm_terms,
            )
            print(f"  Joint Wald F-test (sm_grp, {sex_lbl}): F({q_s}, {df_s})={f_s:.2f}, p={format_p(p_s)}")

    # -------------------------------------------------------------------------
    # Section 4: Q4 (Contrast Comparison: social_media vs sleep vs cyberbullied — 2023)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("SECTION 4: Q4 — CONTRAST COMPARISON OF PREDICTORS (2023 FULL ADJUSTED MODELS)")
    print("=" * 88)
    print(
        "Note: ORs of differently coded predictors compare specific category contrasts, not raw variable 'strength'."
    )
    for outcome, out_label in [
        ("sad_hopeless", "sad_hopeless"),
        ("pmh_high", "poor_mental_health 4-5"),
    ]:
        fit_f = fits_2023[outcome]["full"]
        tbl = fit_f["table"]
        print(
            f"\n--- 2023 Full Adjusted Contrasts: {out_label} "
            f"(n={fit_f['n']}, clusters={fit_f['n_clusters']}, strata={fit_f['n_strata']}, df={fit_f['df_design']}) ---"
        )
        print(f"  {'Factor / Contrast':<34s} | {'OR':>6s} {'95% t-CI':>16s} | {'p (t)':>8s}")
        print("  " + "-" * 72)
        key_contrasts = [
            ("cyberbullied", "Cyberbullied: Yes vs No"),
            (sleep4_key, "Sleep: <=4h vs 8h"),
            ("C(sleep, Treatment(5.0))[T.2.0]", "Sleep: 5h vs 8h"),
            ("C(sleep, Treatment(5.0))[T.3.0]", "Sleep: 6h vs 8h"),
            (sm8_key, "Social media: 8 (>Once/hr) vs 1"),
            (sm7_key, "Social media: 7 (~Once/hr) vs 1"),
            (sm6_key, "Social media: 6 (Several/day) vs 1"),
            ("sex_f", "Sex: Female vs Male (context)"),
        ]
        for term, lbl in key_contrasts:
            r = tbl.loc[term]
            print(f"  {lbl:<34s} | {r['OR']:6.2f} [{r['CI_lo']:.2f}, {r['CI_hi']:.2f}] | {format_p(r['p']):>8s}")

        print("\n  Formal linear Wald contrasts (ratio of ORs, t-based with df=G-H; R survey, statsmodels check):")
        for lbl, a, r_lbl in [("beta_cyberbullied - beta_SM8", "cyberbullied", "cyber_minus_sm8"),
                              ("beta_sleep<=4h   - beta_SM8", sleep4_key, "sleep4_minus_sm8")]:
            c_r, c_s = rio.contrast(2023, outcome, r_lbl), linear_contrast_t_test(fit_f, a, sm8_key)
            assert abs(np.log(c_r["ratio"]) - np.log(c_s["ratio"])) < rio.TOL_LOGOR
            print_contrast_line(lbl, c_r)
            print(f"  {'':<36s}  statsmodels check: [{c_s['CI_lo']:.2f}, {c_s['CI_hi']:.2f}], p={format_p(c_s['p'])}")

        print("\n  Block Wald F-tests (Full model, F(q, G-H)):")
        for blk_lbl, substr, r_name in [
            ("sleep (6 levels vs 8h)", "sleep", "sleep"),
            ("cyberbullied (Yes vs No)", "cyberbullied", "cyberbullied"),
            ("sex (Female vs Male)", "sex_f", "sex"),
            ("active_days (per +1 day)", "active_d", "active_d"),
            ("sm_grp (4 levels vs 1)", "sm_grp", "sm_grp"),
            ("grade (4 levels vs 9th)", "grade", "grade"),
        ]:
            f_v, q_v, df_v, pv, chk_v = r_block_line(fit_f, substr, 2023, outcome, "full", r_name)
            print(f"    {blk_lbl:<26s}: F({q_v}, {df_v})={f_v:7.2f}, p={format_p(pv)} {chk_v}")

    # -------------------------------------------------------------------------
    # Section 5: Q5 (2025 Replication Check)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 88)
    print("SECTION 5: Q5 — 2025 REPLICATION CHECK (SAME FULL ADJUSTED MODEL)")
    print("=" * 88)

    fits_2025: dict[str, dict] = {}
    for outcome, out_label in [
        ("sad_hopeless", "sad_hopeless (MAIN outcome)"),
        ("pmh_high", "poor_mental_health 4-5 (SECOND outcome)"),
    ]:
        fmap = formulas_for(outcome)
        fit_25 = rio.apply_r(fit_weighted_cluster_logit(df25, *fmap["full"]), 2025, outcome, "full")
        fits_2025[outcome] = fit_25
        f_25, q_25, df_25, p_25, chk_25 = r_block_line(fit_25, "sm_grp", 2025, outcome, "full", "sm_grp")
        print_or_table(fit_25, f"[2025 Q5 Full Adjusted — {out_label}]")
        print(f"  Joint Wald F-test (sm_grp, 2025): F({q_25}, {df_25})={f_25:.2f}, p={format_p(p_25)} {chk_25}")

        # Side-by-side 2023 vs 2025 comparison table
        t23 = fits_2023[outcome]["full"]["table"]
        t25 = fit_25["table"]
        print(f"\n  Side-by-side 2023 vs 2025 Adjusted ORs ({outcome}, 95% t-CI):")
        print(f"  {'Term':<30s} | {'2023 OR (95% t-CI)':>21s} | {'2025 OR (95% t-CI)':>21s}")
        print("  " + "-" * 79)
        for term in [
            "C(sm_grp, Treatment('1'))[T.2-5]",
            sm6_key,
            sm7_key,
            sm8_key,
            sleep4_key,
            "C(sleep, Treatment(5.0))[T.2.0]",
            "C(sleep, Treatment(5.0))[T.3.0]",
            "C(sleep, Treatment(5.0))[T.4.0]",
            "C(sleep, Treatment(5.0))[T.6.0]",
            "C(sleep, Treatment(5.0))[T.7.0]",
            "cyberbullied",
            "sex_f",
            "active_d",
        ]:
            r23 = t23.loc[term]
            r25 = t25.loc[term]
            s23 = f"{r23['OR']:.2f} [{r23['CI_lo']:.2f}, {r23['CI_hi']:.2f}]"
            s25 = f"{r25['OR']:.2f} [{r25['CI_lo']:.2f}, {r25['CI_hi']:.2f}]"
            print(f"  {clean_term_name(term):<30s} | {s23:>21s} | {s25:>21s}")

        # Quick Q3 interaction replication check in 2025
        fit_int_25 = rio.apply_r(fit_weighted_cluster_logit(df25, *fmap["interact"]), 2025, outcome, "interact")
        f_i25, q_i25, df_i25, p_i25, chk_i25 = r_block_line(fit_int_25, ":sex_f", 2025, outcome, "interact", "sm_grp:sex")
        r8 = fit_int_25["table"].loc["C(sm_grp, Treatment('1'))[T.8]:sex_f"]
        print(
            f"  2025 Q3 interaction check (sm_grp x sex): joint Wald F({q_i25}, {df_i25})={f_i25:.2f}, "
            f"p={format_p(p_i25)}; SM(8)xFemale ROR={r8['OR']:.2f} "
            f"[{r8['CI_lo']:.2f}, {r8['CI_hi']:.2f}], p={format_p(r8['p'])} {chk_i25}"
        )

    # -------------------------------------------------------------------------
    # Section 6: Secondary predictive baseline (2023)
    # -------------------------------------------------------------------------
    run_predictive_baseline_2023(df23)

    # -------------------------------------------------------------------------
    # Section 7: Generate figures 07 and 08
    # -------------------------------------------------------------------------
    p7 = make_figure_07_forest_2023(fits_2023["sad_hopeless"]["full"], fits_2023["pmh_high"]["full"])
    p8 = make_figure_08_replication_2023_vs_2025(
        fits_2023["sad_hopeless"]["full"],
        fits_2025["sad_hopeless"],
        fits_2023["pmh_high"]["full"],
        fits_2025["pmh_high"],
    )
    print("\n" + "=" * 88)
    print("FIGURES SAVED")
    print("=" * 88)
    print(f"  {p7.relative_to(ROOT)}")
    print(f"  {p8.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

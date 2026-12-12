"""Temporal Transfer & Updating Analysis: CDC YRBS 2023 -> 2025.

Extends the reviewed main analysis (outputs/analysis.py) without modifying it:
  B1. Harmonization & distribution drift (2023 vs 2025):
      - Asserts identical observed code sets across 2023 and 2025 for every model
        variable and both outcomes.
      - Prints weighted distributions (%) per category/outcome per year, pp diffs
        (flagging |diff| >= 3 pp), and % missing per variable per year.
  B2. Temporal transfer without updating (2023 -> 2025):
      - Fits Full weighted GLM Binomial on 2023 complete cases, evaluates on 2025
        complete cases (and 2023 in-sample reference).
      - Metrics: ROC-AUC (unweighted & weighted), PR-AUC (unweighted & weighted),
        weighted Brier score, weighted O/E ratio, calibration-in-the-large (CITL),
        calibration slope (with cluster-robust t(G-H) tests of H0: CITL=0 and
        H0: slope=1).
  B3. Updating with a small share of 2025 PSU clusters (nested cluster pools):
      - 50 repeats (seeds 42..91): random order of 2025 clusters (year, STRATUM, PSU);
        first 30% (rounded, >=3) = update pool, rest = fixed TEST set; 10% and 20%
        nested prefixes of the update pool. Descriptive (split-to-split variability).
      - Methods: (0) no update, (a) intercept recalibration, (b) logistic
        recalibration, (c) full refit (2023 + update + year indicator, weights
        normalized within each wave), (d) 2025-only full model (catches failures
        under pre-specified rule max|beta|>20 / missing level / non-convergence).
      - Reports mean ± SD, 2.5-97.5 percentiles, within-repeat paired differences,
        and matched-repeat comparisons for (d) vs (a)-(c).
      - Saves outputs/figures/09_temporal_update_curve.png (2x2 panels).
  B4. Formal Q5 interaction test in pooled 2023 + 2025 Full model:
      - Weights normalized within each wave; cluster-robust SE by (year, STRATUM, PSU),
        df = G - H of pooled sample.
      - Wald F tests (denominator df = G - H) for year x sm_grp, year x C(sleep),
        year x cyberbullied (and omnibus), plus year-specific ORs with 95% t-CIs.

Run from workspace root:
    python outputs/temporal.py
"""

from __future__ import annotations

import sys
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
from scipy.special import expit
from sklearn.metrics import average_precision_score, roc_auc_score
from statsmodels.tools.sm_exceptions import (
    ConvergenceWarning,
    DomainWarning,
    PerfectSeparationError,
    PerfectSeparationWarning,
)

# Import reviewed helpers from outputs/analysis.py without editing it
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import (  # noqa: E402
    FIG_DIR,
    SEED,
    SM_GRP_LABELS,
    SM_GRP_ORDER,
    fit_weighted_cluster_logit,
    format_p,
    load_and_prepare,
    wald_block_f_test,
)

np.random.seed(SEED)

SM_TERM = "C(sm_grp, Treatment('1'))"
SLEEP_TERM = "C(sleep, Treatment(5.0))"
GRADE_TERM = "C(grade, Treatment(1.0))"

SM8_KEY = "C(sm_grp, Treatment('1'))[T.8]"
SLEEP4_KEY = "C(sleep, Treatment(5.0))[T.1.0]"

OUTCOMES = [
    ("sad_hopeless", "sad_hopeless (Sad/Hopeless >=2 wks)"),
    ("pmh_high", "pmh_high (Poor Mental Health 4-5)"),
]

SLEEP_LABELS = {
    1.0: "<=4h",
    2.0: "5h",
    3.0: "6h",
    4.0: "7h",
    5.0: "8h (ref)",
    6.0: "9h",
    7.0: ">=10h",
}

GRADE_LABELS = {
    1.0: "9th (ref)",
    2.0: "10th",
    3.0: "11th",
    4.0: "12th",
    5.0: "Other/Ungraded",
}


def full_formula_and_cols(outcome: str) -> tuple[str, list[str]]:
    return (
        f"{outcome} ~ {SM_TERM} + sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d",
        [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"],
    )


def normalize_weights_subset(df_in: pd.DataFrame, by_wave: bool = False) -> pd.DataFrame:
    """Normalize WEIGHT so mean(WEIGHT) == 1 within each wave (if by_wave) or subset."""
    d = df_in.copy()
    w = d["WEIGHT"].to_numpy(dtype=float)
    assert len(w) > 0, "Empty dataframe passed to normalize_weights_subset"
    assert np.all(np.isfinite(w)) and np.all(w > 0), "Non-positive or non-finite WEIGHT found"
    if by_wave:
        w_norm = np.empty_like(w)
        for yr in sorted(d["year"].unique()):
            mask = (d["year"] == yr).to_numpy()
            assert mask.sum() > 0
            w_norm[mask] = w[mask] / float(np.mean(w[mask]))
            assert abs(float(np.mean(w_norm[mask])) - 1.0) < 1e-9, (
                f"Normalized mean weight for year={yr} != 1: {np.mean(w_norm[mask])}"
            )
        d["WEIGHT"] = w_norm
    else:
        w_norm = w / float(np.mean(w))
        assert abs(float(np.mean(w_norm)) - 1.0) < 1e-9, (
            f"Normalized mean weight != 1: {np.mean(w_norm)}"
        )
        d["WEIGHT"] = w_norm
    return d


def safe_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(p_clip / (1.0 - p_clip))


def complete_cases(df_in: pd.DataFrame, required_cols: list[str]) -> pd.DataFrame:
    keep = list(dict.fromkeys(required_cols + ["year", "WEIGHT", "stratum_id", "cluster"]))
    return df_in[keep].dropna().copy()


def compute_eval_metrics(
    d_eval: pd.DataFrame,
    outcome: str,
    p_pred: np.ndarray,
    with_cal_inference: bool = False,
) -> dict:
    """Compute discrimination and weighted calibration metrics on d_eval."""
    y = d_eval[outcome].to_numpy(dtype=float)
    w = d_eval["WEIGHT"].to_numpy(dtype=float)
    p = np.asarray(p_pred, dtype=float)
    assert len(y) == len(p) == len(w)
    assert np.all(np.isfinite(p)) and np.all((p >= 0.0) & (p <= 1.0))

    lp = safe_logit(p)
    roc_unw = float(roc_auc_score(y, p))
    roc_wgt = float(roc_auc_score(y, p, sample_weight=w))
    pr_unw = float(average_precision_score(y, p))
    pr_wgt = float(average_precision_score(y, p, sample_weight=w))
    brier_wgt = float(np.sum(w * (y - p) ** 2) / np.sum(w))
    obs_wgt = float(np.sum(w * y) / np.sum(w))
    exp_wgt = float(np.sum(w * p) / np.sum(w))
    oe_wgt = float(np.sum(w * y) / np.sum(w * p))

    # Calibration-in-the-large: y ~ 1 with offset = logit(p)
    X_int = np.ones((len(y), 1), dtype=float)
    X_slp = np.column_stack([np.ones(len(y), dtype=float), lp])

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="cov_type not fully supported")
        if with_cal_inference:
            cl = d_eval["cluster"].to_numpy()
            G = int(d_eval["cluster"].nunique())
            H = int(d_eval["stratum_id"].nunique())
            df_d = G - H
            assert df_d > 0
            res_citl = sm.GLM(
                y, X_int, family=sm.families.Binomial(), var_weights=w, offset=lp
            ).fit(cov_type="cluster", cov_kwds={"groups": cl})
            res_slope = sm.GLM(
                y, X_slp, family=sm.families.Binomial(), var_weights=w
            ).fit(cov_type="cluster", cov_kwds={"groups": cl})

            citl = float(res_citl.params[0])
            citl_se = float(res_citl.bse[0])
            t_crit = float(stats.t.ppf(0.975, df=df_d))
            citl_t = citl / citl_se
            citl_p = float(2.0 * stats.t.sf(abs(citl_t), df=df_d))
            citl_ci = (citl - t_crit * citl_se, citl + t_crit * citl_se)

            slope = float(res_slope.params[1])
            slope_se = float(res_slope.bse[1])
            slope_t = (slope - 1.0) / slope_se
            slope_p = float(2.0 * stats.t.sf(abs(slope_t), df=df_d))
            slope_ci = (slope - t_crit * slope_se, slope + t_crit * slope_se)
        else:
            res_citl = sm.GLM(
                y, X_int, family=sm.families.Binomial(), var_weights=w, offset=lp
            ).fit()
            res_slope = sm.GLM(
                y, X_slp, family=sm.families.Binomial(), var_weights=w
            ).fit()
            citl = float(res_citl.params[0])
            slope = float(res_slope.params[1])
            df_d = None
            citl_se = citl_t = citl_p = slope_se = slope_t = slope_p = None
            citl_ci = slope_ci = None

    return {
        "n": len(y),
        "obs_wgt": obs_wgt,
        "exp_wgt": exp_wgt,
        "roc_unw": roc_unw,
        "roc_wgt": roc_wgt,
        "pr_unw": pr_unw,
        "pr_wgt": pr_wgt,
        "brier_wgt": brier_wgt,
        "oe_wgt": oe_wgt,
        "citl": citl,
        "slope": slope,
        "df_design": df_d,
        "citl_se": citl_se,
        "citl_ci": citl_ci,
        "citl_t": citl_t,
        "citl_p": citl_p,
        "slope_se": slope_se,
        "slope_ci": slope_ci,
        "slope_t": slope_t,
        "slope_p": slope_p,
    }


# =============================================================================
# B1: Harmonization & Distribution Drift (2023 vs 2025)
# =============================================================================
def run_b1_harmonization_and_drift(df: pd.DataFrame) -> None:
    print("=" * 96)
    print("SECTION B1: HARMONIZATION CHECK & DISTRIBUTION DRIFT (2023 vs 2025)")
    print("=" * 96)

    df23 = df[df["year"] == 2023].copy()
    df25 = df[df["year"] == 2025].copy()

    # Assert identical observed code sets across 2023 and 2025 for every model variable and both outcomes
    check_cols = [
        "sad_hopeless",
        "poor_mental_health",
        "pmh_high",
        "social_media",
        "sm_grp",
        "sex",
        "sex_f",
        "sleep",
        "cyberbullied",
        "grade",
        "active_days",
        "active_d",
    ]
    for col in check_cols:
        s23 = set(df23[col].dropna().unique())
        s25 = set(df25[col].dropna().unique())
        assert s23 == s25, f"Code set mismatch for {col}: 2023={sorted(s23)} vs 2025={sorted(s25)}"
    print(
        f"[Assert PASS] Identical observed code sets in 2023 and 2025 for all {len(check_cols)} "
        f"model/outcome variables: {', '.join(check_cols)}."
    )
    print(
        "  Note: The assert verifies identical observed codes only, not item wording/semantics; "
        "sm_grp distribution shifts are confounded by the sharp drop in social_media missingness (24.37% -> 7.94%)."
    )

    def wgt_cat_pct(sub: pd.DataFrame, col: str, val) -> float:
        valid = sub[col].notna() & sub["WEIGHT"].notna() & (sub["WEIGHT"] > 0)
        w = sub.loc[valid, "WEIGHT"].to_numpy(dtype=float)
        x = sub.loc[valid, col].to_numpy()
        return float(np.sum(w[x == val]) / np.sum(w) * 100.0)

    def wgt_mean(sub: pd.DataFrame, col: str) -> float:
        valid = sub[col].notna() & sub["WEIGHT"].notna() & (sub["WEIGHT"] > 0)
        w = sub.loc[valid, "WEIGHT"].to_numpy(dtype=float)
        x = sub.loc[valid, col].to_numpy(dtype=float)
        return float(np.sum(w * x) / np.sum(w))

    print("\n--- B1.1 Weighted Distribution (%) of Outcomes & Predictor Categories (2023 vs 2025) ---")
    print("Note: Weighted % computed over valid rows per variable using WEIGHT; flag [*] if |diff| >= 3.0 pp.")
    print(f"  {'Variable / Category':<42s} | {'2023 Wgt%':>9s} | {'2025 Wgt%':>9s} | {'Diff(pp)':>9s} | {'Flag':>4s}")
    print("  " + "-" * 84)

    drift_specs: list[tuple[str, str, list[tuple[object, str]]]] = [
        ("Outcome: sad_hopeless", "sad_hopeless", [(1.0, "Yes (1)")]),
        ("Outcome: pmh_high (4-5)", "pmh_high", [(1.0, "Most/Always (1)")]),
        ("sm_grp", "sm_grp", [(g, SM_GRP_LABELS[g]) for g in SM_GRP_ORDER]),
        ("sex_f", "sex_f", [(1.0, "Female (1)"), (0.0, "Male (0)")]),
        ("sleep", "sleep", [(float(k), SLEEP_LABELS[float(k)]) for k in range(1, 8)]),
        ("cyberbullied", "cyberbullied", [(1.0, "Yes (1)"), (0.0, "No (0)")]),
        ("grade", "grade", [(float(k), GRADE_LABELS[float(k)]) for k in range(1, 6)]),
        ("active_d (days/wk)", "active_d", [(float(k), f"{k} days/wk") for k in range(0, 8)]),
    ]

    flagged: list[tuple[str, float]] = []
    for var_lbl, col, cats in drift_specs:
        for val, cat_lbl in cats:
            p23 = wgt_cat_pct(df23, col, val)
            p25 = wgt_cat_pct(df25, col, val)
            diff = p25 - p23
            flag = "*" if abs(diff) >= 3.0 else ""
            row_lbl = f"{var_lbl}: {cat_lbl}"
            if flag:
                flagged.append((row_lbl, diff))
            print(f"  {row_lbl:<42s} | {p23:8.2f}% | {p25:8.2f}% | {diff:+8.2f} | {flag:>4s}")

    m23_act = wgt_mean(df23, "active_d")
    m25_act = wgt_mean(df25, "active_d")
    print(f"  {'active_d: weighted mean (days/wk)':<42s} | {m23_act:9.3f} | {m25_act:9.3f} | {m25_act - m23_act:+8.3f} | {'':>4s}")

    if flagged:
        flag_str = "; ".join(f"{lbl} ({d:+.2f} pp)" for lbl, d in flagged)
        print(f"\n  Drift summary (|diff| >= 3.0 pp, {len(flagged)} categories): {flag_str}.")
    else:
        print("\n  Drift summary: No outcome or predictor category shifted by >= 3.0 pp between 2023 and 2025.")

    print("\n--- B1.2 Missingness (%) per Variable per Year (2023 vs 2025) ---")
    print(f"  {'Variable':<30s} | {'2023 Miss%':>10s} | {'2025 Miss%':>10s} | {'Diff(pp)':>9s}")
    print("  " + "-" * 68)
    miss_cols = [
        ("sad_hopeless", "sad_hopeless"),
        ("poor_mental_health (pmh_high)", "pmh_high"),
        ("social_media (sm_grp)", "sm_grp"),
        ("sex (sex_f)", "sex_f"),
        ("sleep", "sleep"),
        ("cyberbullied", "cyberbullied"),
        ("grade", "grade"),
        ("active_days (active_d)", "active_d"),
    ]
    for lbl, col in miss_cols:
        m23 = float(df23[col].isna().mean() * 100.0)
        m25 = float(df25[col].isna().mean() * 100.0)
        print(f"  {lbl:<30s} | {m23:9.2f}% | {m25:9.2f}% | {m25 - m23:+8.2f}")

    # Full-model complete-case drop rates
    for outcome, _ in OUTCOMES:
        _, req = full_formula_and_cols(outcome)
        cc23 = complete_cases(df23, req)
        cc25 = complete_cases(df25, req)
        d23 = (1.0 - len(cc23) / len(df23)) * 100.0
        d25 = (1.0 - len(cc25) / len(df25)) * 100.0
        print(
            f"  {'Full CC dropped (' + outcome + ')':<30s} | {d23:9.2f}% | {d25:9.2f}% | {d25 - d23:+8.2f} "
            f"(n23={len(cc23)}, n25={len(cc25)})"
        )


# =============================================================================
# B2: Temporal Transfer Without Updating (2023 -> 2025)
# =============================================================================
def run_b2_transfer_no_update(df: pd.DataFrame) -> dict[str, dict]:
    print("\n" + "=" * 96)
    print("SECTION B2: TEMPORAL TRANSFER WITHOUT UPDATING (TRAIN 2023 -> EVAL 2025)")
    print("=" * 96)
    print("Hypotheses for 2025 transfer calibration (cluster-robust Student's t, df = G - H of 2025 CC):")
    print("  CITL : H0: calibration-in-the-large (alpha) = 0  vs  H1: alpha != 0 (systematic prevalence shift).")
    print("  Slope: H0: calibration slope (beta) = 1          vs  H1: beta != 1 (over/under-dispersion of log-odds).")

    df23 = df[df["year"] == 2023].copy()
    df25 = df[df["year"] == 2025].copy()

    out: dict[str, dict] = {}
    for outcome, out_lbl in OUTCOMES:
        formula, req = full_formula_and_cols(outcome)
        d23 = normalize_weights_subset(complete_cases(df23, req), by_wave=False)
        d25 = normalize_weights_subset(complete_cases(df25, req), by_wave=False)

        fit23 = fit_weighted_cluster_logit(d23, formula, req, n_total_override=len(df23))
        res23 = fit23["res"]

        p23_in = res23.predict(d23).to_numpy(dtype=float)
        p25_tr = res23.predict(d25).to_numpy(dtype=float)

        m23 = compute_eval_metrics(d23, outcome, p23_in, with_cal_inference=True)
        m25 = compute_eval_metrics(d25, outcome, p25_tr, with_cal_inference=True)

        # Sanity asserts on 2023 in-sample weighted logistic GLM
        assert abs(m23["oe_wgt"] - 1.0) < 1e-6, f"2023 in-sample O/E != 1: {m23['oe_wgt']}"
        assert abs(m23["citl"]) < 1e-6, f"2023 in-sample CITL != 0: {m23['citl']}"
        assert abs(m23["slope"] - 1.0) < 1e-6, f"2023 in-sample slope != 1: {m23['slope']}"

        out[outcome] = {
            "fit23": fit23,
            "d23": d23,
            "d25": d25,
            "m23": m23,
            "m25": m25,
        }

        print(f"\n>>> OUTCOME: {out_lbl}")
        print(
            f"  2023 train CC: n={len(d23)}/{len(df23)}, G={fit23['n_clusters']}, H={fit23['n_strata']}, df={fit23['df_design']} | "
            f"2025 eval CC: n={len(d25)}/{len(df25)}, G={d25['cluster'].nunique()}, H={d25['stratum_id'].nunique()}, df={m25['df_design']}"
        )
        print(
            f"  {'Eval Set':<20s} | {'Obs%':>6s} {'Exp%':>6s} | {'AUC_unw':>7s} {'AUC_wgt':>7s} | "
            f"{'PR_unw':>7s} {'PR_wgt':>7s} | {'Brier_w':>7s} | {'O/E_w':>7s} | {'CITL':>8s} | {'Slope':>7s}"
        )
        print("  " + "-" * 106)
        for tag, m in [("2023 (in-sample)", m23), ("2025 (transfer)", m25)]:
            print(
                f"  {tag:<20s} | {m['obs_wgt']*100:5.2f}% {m['exp_wgt']*100:5.2f}% | "
                f"{m['roc_unw']:7.4f} {m['roc_wgt']:7.4f} | "
                f"{m['pr_unw']:7.4f} {m['pr_wgt']:7.4f} | "
                f"{m['brier_wgt']:7.4f} | {m['oe_wgt']:7.4f} | {m['citl']:+8.4f} | {m['slope']:7.4f}"
            )
        print(
            f"  2025 CITL test  : alpha={m25['citl']:+.4f} (SE={m25['citl_se']:.4f}), "
            f"95% t-CI [{m25['citl_ci'][0]:+.4f}, {m25['citl_ci'][1]:+.4f}], "
            f"t({m25['df_design']})={m25['citl_t']:+.2f}, p={format_p(m25['citl_p'])}"
        )
        print(
            f"  2025 Slope test : beta={m25['slope']:.4f} (SE={m25['slope_se']:.4f}), "
            f"95% t-CI [{m25['slope_ci'][0]:.4f}, {m25['slope_ci'][1]:.4f}], "
            f"t({m25['df_design']})={m25['slope_t']:+.2f}, p={format_p(m25['slope_p'])}"
        )
        citl_dir = "over-predicts" if m25["citl"] < 0 else "under-predicts"
        citl_msg = (
            f"reject H0 (p={format_p(m25['citl_p'])}): model {citl_dir} 2025 prevalence (O/E={m25['oe_wgt']:.4f})"
            if m25["citl_p"] < 0.05
            else f"do not reject H0 (p={format_p(m25['citl_p'])}): no statistically significant mean calibration shift (O/E={m25['oe_wgt']:.4f})"
        )
        slope_msg = (
            f"reject H0 (p={format_p(m25['slope_p'])}): slope={m25['slope']:.4f} deviates from 1"
            if m25["slope_p"] < 0.05
            else f"do not reject H0 (p={format_p(m25['slope_p'])}): slope={m25['slope']:.4f} consistent with 1"
        )
        print(f"  Interpretation: CITL -> {citl_msg}; Slope -> {slope_msg}.")
    return out


# =============================================================================
# B3: Updating with a Small Share of 2025 PSU Clusters (Descriptive, 50 Repeats)
# =============================================================================
B3_N_REPEATS = 50
B3_SEEDS = list(range(42, 42 + B3_N_REPEATS))


def run_b3_updating(b2_out: dict[str, dict]) -> dict[str, pd.DataFrame]:
    print("\n" + "=" * 96)
    print(f"SECTION B3: UPDATING WITH A SMALL SHARE OF 2025 PSU CLUSTERS ({B3_N_REPEATS} REPEATS, SEEDS {B3_SEEDS[0]}..{B3_SEEDS[-1]})")
    print("=" * 96)
    print(f"Design: Within each repeat (seeds {B3_SEEDS[0]}..{B3_SEEDS[-1]}), randomly permute 2025 clusters (year, STRATUM, PSU).")
    print("        Update pool = first 30% of clusters (rounded, >=3); TEST = remaining clusters (fixed across fractions).")
    print("        10% and 20% update sets are nested prefixes of the 30% update pool.")
    print("Status: DESCRIPTIVE ONLY (no formal hypothesis test). SD and 2.5-97.5 percentiles across the 50")
    print("        random cluster splits measure split-to-split variability on overlapping ~70% test sets,")
    print("        not a 2025 population standard error.")
    print("Method (d) failure rule (fixed in advance): missing categorical level in update set, non-convergence,")
    print("        non-finite parameters/predictions, separation warning, or max|beta| > 20.0.")

    seeds = B3_SEEDS
    n_rep = len(seeds)
    fracs = [0.10, 0.20, 0.30]
    method_order = [
        ("0_no_update", "0) No update (2023)"),
        ("a_intercept", "a) Intercept recalib"),
        ("b_logistic", "b) Logistic recalib"),
        ("c_full_refit", "c) Full refit (23+25+yr)"),
        ("d_2025_only", "d) 2025-only full"),
    ]
    metric_keys = ["roc_unw", "roc_wgt", "pr_unw", "pr_wgt", "brier_wgt", "oe_wgt", "citl", "slope"]

    all_summaries: dict[str, pd.DataFrame] = {}

    for outcome, out_lbl in OUTCOMES:
        formula, _ = full_formula_and_cols(outcome)
        res23 = b2_out[outcome]["fit23"]["res"]
        d23_cc = b2_out[outcome]["d23"].copy()
        d25_cc = b2_out[outcome]["d25"].copy()

        clusters_sorted = np.array(sorted(d25_cc["cluster"].unique()))
        G25 = len(clusters_sorted)
        k10 = max(3, int(round(0.10 * G25)))
        k20 = max(3, int(round(0.20 * G25)))
        k30 = max(3, int(round(0.30 * G25)))
        assert 3 <= k10 < k20 < k30 < G25, f"Invalid nested cluster counts: {k10}, {k20}, {k30} / {G25}"
        k_map = {0.10: k10, 0.20: k20, 0.30: k30}

        print(f"\n>>> OUTCOME: {out_lbl} (2025 CC: n={len(d25_cc)}, G={G25} clusters)")
        print(
            f"  Nested cluster counts per repeat: 10%={k10}, 20%={k20}, 30%={k30} update clusters; "
            f"TEST={G25 - k30} clusters (fixed across fractions within each repeat)."
        )

        records: list[dict] = []
        d_fail_cats: dict[float, dict[str, int]] = {
            f: {"missing_level": 0, "quasi_separation": 0, "other": 0} for f in fracs
        }
        upd_rows_by_frac: dict[float, list[int]] = {f: [] for f in fracs}
        test_rows_list: list[int] = []

        for seed in seeds:
            rng = np.random.default_rng(seed)
            perm = rng.permutation(clusters_sorted)
            pool_cl = perm[:k30]
            test_cl = perm[k30:]
            assert len(set(pool_cl).intersection(set(test_cl))) == 0, "Pool and test clusters overlap!"

            d_test = normalize_weights_subset(
                d25_cc[d25_cc["cluster"].isin(test_cl)].copy(), by_wave=False
            )
            d_test["is_2025"] = 1.0
            test_rows_list.append(len(d_test))
            p23_test = res23.predict(d_test).to_numpy(dtype=float)
            lp23_test = safe_logit(p23_test)

            # Method 0: no update
            m0 = compute_eval_metrics(d_test, outcome, p23_test, with_cal_inference=False)
            records.append(
                {
                    "seed": seed,
                    "frac": 0.0,
                    "method": "0_no_update",
                    "failed": False,
                    "n_upd": 0,
                    "k_upd": 0,
                    "n_test": len(d_test),
                    "k_test": len(test_cl),
                    **{k: m0[k] for k in metric_keys},
                }
            )

            for frac in fracs:
                k_f = k_map[frac]
                upd_cl = pool_cl[:k_f]
                assert len(set(upd_cl).intersection(set(test_cl))) == 0, "Update and test clusters overlap!"
                d_upd = normalize_weights_subset(
                    d25_cc[d25_cc["cluster"].isin(upd_cl)].copy(), by_wave=False
                )
                upd_rows_by_frac[frac].append(len(d_upd))

                y_upd = d_upd[outcome].to_numpy(dtype=float)
                w_upd = d_upd["WEIGHT"].to_numpy(dtype=float)
                p23_upd = res23.predict(d_upd).to_numpy(dtype=float)
                lp23_upd = safe_logit(p23_upd)

                # Method (a): Intercept recalibration y ~ 1 + offset(logit(p_2023))
                res_a = sm.GLM(
                    y_upd,
                    np.ones((len(y_upd), 1), dtype=float),
                    family=sm.families.Binomial(),
                    var_weights=w_upd,
                    offset=lp23_upd,
                ).fit()
                assert res_a.converged
                alpha_a = float(res_a.params[0])
                p_upd_a = expit(alpha_a + lp23_upd)
                w_mean_p_upd = float(np.sum(w_upd * p_upd_a) / np.sum(w_upd))
                w_prev_upd = float(np.sum(w_upd * y_upd) / np.sum(w_upd))
                assert abs(w_mean_p_upd - w_prev_upd) < 1e-6, (
                    f"Intercept recalibration identity failed (seed={seed}, frac={frac}): "
                    f"mean_p={w_mean_p_upd} vs prev={w_prev_upd}"
                )
                p_test_a = expit(alpha_a + lp23_test)
                ma = compute_eval_metrics(d_test, outcome, p_test_a, with_cal_inference=False)
                # Monotonic transform preserves ROC-AUC (up to IEEE-754 tie rounding)
                assert abs(ma["roc_wgt"] - m0["roc_wgt"]) < 1e-5
                records.append(
                    {
                        "seed": seed,
                        "frac": frac,
                        "method": "a_intercept",
                        "failed": False,
                        "n_upd": len(d_upd),
                        "k_upd": k_f,
                        "n_test": len(d_test),
                        "k_test": len(test_cl),
                        **{k: ma[k] for k in metric_keys},
                    }
                )

                # Method (b): Logistic recalibration y ~ 1 + logit(p_2023)
                X_b = np.column_stack([np.ones(len(y_upd), dtype=float), lp23_upd])
                res_b = sm.GLM(
                    y_upd, X_b, family=sm.families.Binomial(), var_weights=w_upd
                ).fit()
                assert res_b.converged
                a_b, b_b = float(res_b.params[0]), float(res_b.params[1])
                p_upd_b = expit(a_b + b_b * lp23_upd)
                assert abs(float(np.sum(w_upd * p_upd_b) / np.sum(w_upd)) - w_prev_upd) < 1e-6
                p_test_b = expit(a_b + b_b * lp23_test)
                mb = compute_eval_metrics(d_test, outcome, p_test_b, with_cal_inference=False)
                if b_b > 0:
                    assert abs(mb["roc_wgt"] - m0["roc_wgt"]) < 1e-5
                records.append(
                    {
                        "seed": seed,
                        "frac": frac,
                        "method": "b_logistic",
                        "failed": False,
                        "n_upd": len(d_upd),
                        "k_upd": k_f,
                        "n_test": len(d_test),
                        "k_test": len(test_cl),
                        **{k: mb[k] for k in metric_keys},
                    }
                )

                # Method (c): Full refit on all 2023 + update set, weights normalized within each wave, + is_2025
                d23_part = d23_cc.copy()
                d23_part["is_2025"] = 0.0
                d25_part = d_upd.copy()
                d25_part["is_2025"] = 1.0
                d_pool_c = normalize_weights_subset(
                    pd.concat([d23_part, d25_part], ignore_index=True), by_wave=True
                )
                formula_c = f"{formula} + is_2025"
                res_c = smf.glm(
                    formula_c,
                    data=d_pool_c,
                    family=sm.families.Binomial(),
                    var_weights=d_pool_c["WEIGHT"],
                ).fit()
                assert res_c.converged
                p_test_c = res_c.predict(d_test).to_numpy(dtype=float)
                mc = compute_eval_metrics(d_test, outcome, p_test_c, with_cal_inference=False)
                records.append(
                    {
                        "seed": seed,
                        "frac": frac,
                        "method": "c_full_refit",
                        "failed": False,
                        "n_upd": len(d_upd),
                        "k_upd": k_f,
                        "n_test": len(d_test),
                        "k_test": len(test_cl),
                        **{k: mc[k] for k in metric_keys},
                    }
                )

                # Method (d): Full model fitted on 2025 update set only (pre-specified failure rule)
                fail_cat = None
                md = None
                try:
                    for cat_col in ["sm_grp", "sleep", "grade"]:
                        miss_lvls = set(d_test[cat_col].unique()) - set(d_upd[cat_col].unique())
                        if miss_lvls:
                            fail_cat = "missing_level"
                            raise ValueError(f"missing {cat_col} level(s) in update set: {sorted(miss_lvls)}")
                    with warnings.catch_warnings():
                        warnings.simplefilter("error", PerfectSeparationWarning)
                        warnings.simplefilter("error", ConvergenceWarning)
                        warnings.simplefilter("error", DomainWarning)
                        res_d = smf.glm(
                            formula,
                            data=d_upd,
                            family=sm.families.Binomial(),
                            var_weights=d_upd["WEIGHT"],
                        ).fit()
                    if not res_d.converged:
                        fail_cat = "other"
                        raise RuntimeError("GLM did not converge")
                    if not np.all(np.isfinite(res_d.params.to_numpy())):
                        fail_cat = "other"
                        raise RuntimeError("non-finite parameters")
                    if float(np.max(np.abs(res_d.params.to_numpy()))) > 20.0:
                        fail_cat = "quasi_separation"
                        raise RuntimeError(
                            f"quasi-separation (max|beta|={np.max(np.abs(res_d.params.to_numpy())):.1f})"
                        )
                    p_test_d = res_d.predict(d_test).to_numpy(dtype=float)
                    if not np.all(np.isfinite(p_test_d)):
                        fail_cat = "other"
                        raise RuntimeError("non-finite test predictions")
                    md = compute_eval_metrics(d_test, outcome, p_test_d, with_cal_inference=False)
                except (
                    PerfectSeparationError,
                    PerfectSeparationWarning,
                    ConvergenceWarning,
                    DomainWarning,
                    np.linalg.LinAlgError,  # singular Hessian under (quasi-)separation
                ):
                    fail_cat = "quasi_separation"
                    d_fail_cats[frac][fail_cat] += 1
                except (ValueError, RuntimeError):
                    if fail_cat is None:  # not one of the pre-specified failure rules above: a real bug
                        raise
                    d_fail_cats[frac][fail_cat] += 1

                if fail_cat is None and md is not None:
                    records.append(
                        {
                            "seed": seed,
                            "frac": frac,
                            "method": "d_2025_only",
                            "failed": False,
                            "n_upd": len(d_upd),
                            "k_upd": k_f,
                            "n_test": len(d_test),
                            "k_test": len(test_cl),
                            **{k: md[k] for k in metric_keys},
                        }
                    )
                else:
                    records.append(
                        {
                            "seed": seed,
                            "frac": frac,
                            "method": "d_2025_only",
                            "failed": True,
                            "n_upd": len(d_upd),
                            "k_upd": k_f,
                            "n_test": len(d_test),
                            "k_test": len(test_cl),
                            **{k: np.nan for k in metric_keys},
                        }
                    )

        print(
            f"  Row counts across {n_rep} repeats (min..max, median): "
            f"10%={min(upd_rows_by_frac[0.10])}..{max(upd_rows_by_frac[0.10])} (med {int(np.median(upd_rows_by_frac[0.10]))}), "
            f"20%={min(upd_rows_by_frac[0.20])}..{max(upd_rows_by_frac[0.20])} (med {int(np.median(upd_rows_by_frac[0.20]))}), "
            f"30%={min(upd_rows_by_frac[0.30])}..{max(upd_rows_by_frac[0.30])} (med {int(np.median(upd_rows_by_frac[0.30]))}) | "
            f"TEST={min(test_rows_list)}..{max(test_rows_list)} (med {int(np.median(test_rows_list))})"
        )
        print(f"  [Assert PASS] Zero cluster overlap between update and TEST in all {n_rep} repeats x 3 fractions;")
        print("                intercept recalibration weighted mean prediction == update prevalence (<1e-6);")
        print("                all subset and within-wave normalized weight means == 1 (<1e-9).")

        # Report method (d) failures explicitly
        for frac in fracs:
            fc = d_fail_cats[frac]
            n_fail = fc["missing_level"] + fc["quasi_separation"] + fc["other"]
            print(
                f"  Method (d) 2025-only at {int(frac*100)}%: FAILED in {n_fail}/{n_rep} repeats "
                f"(missing_level={fc['missing_level']}, quasi_separation_max|beta|>20={fc['quasi_separation']}, other={fc['other']})."
            )

        rec_df = pd.DataFrame(records)
        summary_rows = []
        print(
            f"\n  {'Frac':>4s} | {'Method':<24s} | {'OK':>5s} | "
            f"{'AUC_unw (mean±SD)':>17s} | {'AUC_wgt (mean±SD)':>17s} | "
            f"{'PR_unw (mean±SD)':>16s} | {'PR_wgt (mean±SD)':>16s} | "
            f"{'Brier_w (mean±SD)':>17s} | {'O/E_w (mean±SD)':>15s} | {'O/E [p2.5, p97.5]':>17s} | "
            f"{'CITL (mean±SD)':>16s} | {'Slope (mean±SD)':>15s}"
        )
        print("  " + "-" * 206)

        def fmt_ms(vals: pd.Series, signed: bool = False) -> str:
            v = vals.dropna().to_numpy(dtype=float)
            if len(v) == 0:
                return "FAILED"
            m = float(np.mean(v))
            s = float(np.std(v, ddof=1)) if len(v) >= 2 else np.nan
            if np.isnan(s):
                return f"{m:+.4f}±NA" if signed else f"{m:.4f}±NA"
            return f"{m:+.4f}±{s:.4f}" if signed else f"{m:.4f}±{s:.4f}"

        def fmt_pctl(vals: pd.Series, signed: bool = False) -> str:
            v = vals.dropna().to_numpy(dtype=float)
            if len(v) == 0:
                return "FAILED"
            lo, hi = np.percentile(v, [2.5, 97.5])
            if signed:
                return f"[{lo:+.4f}, {hi:+.4f}]"
            return f"[{lo:.4f}, {hi:.4f}]"

        for frac in [0.0, 0.10, 0.20, 0.30]:
            m_list = [("0_no_update", "0) No update (2023)")] if frac == 0.0 else method_order[1:]
            for m_code, m_lbl in m_list:
                sub = rec_df[(rec_df["frac"] == frac) & (rec_df["method"] == m_code)]
                n_ok = int((~sub["failed"]).sum())
                ok_sub = sub[~sub["failed"]]
                row = {
                    "outcome": outcome,
                    "frac": frac,
                    "method": m_code,
                    "method_label": m_lbl,
                    "n_ok": n_ok,
                    "n_fail": int(sub["failed"].sum()),
                    "n_rep": n_rep,
                }
                for mk in metric_keys:
                    vals = ok_sub[mk].to_numpy(dtype=float)
                    row[f"{mk}_mean"] = float(np.mean(vals)) if len(vals) > 0 else np.nan
                    row[f"{mk}_sd"] = float(np.std(vals, ddof=1)) if len(vals) >= 2 else np.nan
                    if len(vals) > 0:
                        lo, hi = np.percentile(vals, [2.5, 97.5])
                        row[f"{mk}_p025"] = float(lo)
                        row[f"{mk}_p975"] = float(hi)
                    else:
                        row[f"{mk}_p025"] = np.nan
                        row[f"{mk}_p975"] = np.nan
                summary_rows.append(row)
                print(
                    f"  {int(frac*100):3d}% | {m_lbl:<24s} | {n_ok:2d}/{n_rep} | "
                    f"{fmt_ms(ok_sub['roc_unw']):>17s} | {fmt_ms(ok_sub['roc_wgt']):>17s} | "
                    f"{fmt_ms(ok_sub['pr_unw']):>16s} | {fmt_ms(ok_sub['pr_wgt']):>16s} | "
                    f"{fmt_ms(ok_sub['brier_wgt']):>17s} | {fmt_ms(ok_sub['oe_wgt']):>15s} | "
                    f"{fmt_pctl(ok_sub['oe_wgt']):>17s} | "
                    f"{fmt_ms(ok_sub['citl'], signed=True):>16s} | {fmt_ms(ok_sub['slope']):>15s}"
                )

        # Within-repeat paired differences (descriptive, mean ± SD and [p2.5, p97.5])
        print(f"\n  Paired within-repeat differences ({n_rep} repeats, descriptive; mean, SD, [p2.5, p97.5]):")
        print(f"  {'Comparison':<46s} | {'Mean':>9s} | {'SD':>8s} | {'[p2.5, p97.5]':>20s}")
        print("  " + "-" * 92)

        def get_series(m_code: str, frac_val: float, col: str) -> pd.Series:
            s = rec_df[(rec_df["method"] == m_code) & (rec_df["frac"] == frac_val)].set_index("seed")[col]
            return s.reindex(seeds)

        def print_paired(lbl: str, diff_s: pd.Series) -> tuple[float, float, float, float]:
            v = diff_s.dropna().to_numpy(dtype=float)
            m = float(np.mean(v))
            sd = float(np.std(v, ddof=1))
            lo, hi = np.percentile(v, [2.5, 97.5])
            print(f"  {lbl:<46s} | {m:+9.4f} | {sd:8.4f} | [{lo:+8.4f}, {hi:+8.4f}]")
            return m, sd, float(lo), float(hi)

        oe0 = get_series("0_no_update", 0.0, "oe_wgt")
        br0 = get_series("0_no_update", 0.0, "brier_wgt")

        paired_stats = {}
        for frac in fracs:
            pct = int(frac * 100)
            oea = get_series("a_intercept", frac, "oe_wgt")
            oeb = get_series("b_logistic", frac, "oe_wgt")
            oec = get_series("c_full_refit", frac, "oe_wgt")
            bra = get_series("a_intercept", frac, "brier_wgt")
            brb = get_series("b_logistic", frac, "brier_wgt")
            auca = get_series("a_intercept", frac, "roc_wgt")
            aucc = get_series("c_full_refit", frac, "roc_wgt")

            paired_stats[("a-0_oe", frac)] = print_paired(f"O/E: (a) - (0) at {pct}%", oea - oe0)
            paired_stats[("a-0_absoe", frac)] = print_paired(
                f"|O/E-1|: (a) - (0) at {pct}% (neg=better)", (oea - 1.0).abs() - (oe0 - 1.0).abs()
            )
            paired_stats[("a-0_brier", frac)] = print_paired(f"Brier: (a) - (0) at {pct}%", bra - br0)
            paired_stats[("b-a_brier", frac)] = print_paired(f"Brier: (b) - (a) at {pct}%", brb - bra)
            paired_stats[("c-a_oe", frac)] = print_paired(f"O/E: (c) - (a) at {pct}%", oec - oea)
            paired_stats[("c-a_auc", frac)] = print_paired(f"AUC_wgt: (c) - (a) at {pct}%", aucc - auca)

        oea10 = get_series("a_intercept", 0.10, "oe_wgt")
        oea20 = get_series("a_intercept", 0.20, "oe_wgt")
        oea30 = get_series("a_intercept", 0.30, "oe_wgt")
        paired_stats[("a30-a10_oe", 0.0)] = print_paired("O/E: (a at 30%) - (a at 10%)", oea30 - oea10)
        paired_stats[("a20-a10_oe", 0.0)] = print_paired("O/E: (a at 20%) - (a at 10%)", oea20 - oea10)
        paired_stats[("a30-a20_oe", 0.0)] = print_paired("O/E: (a at 30%) - (a at 20%)", oea30 - oea20)
        paired_stats[("a30-a10_absoe", 0.0)] = print_paired(
            "|O/E-1|: (a at 30%) - (a at 10%) (neg=better)",
            (oea30 - 1.0).abs() - (oea10 - 1.0).abs(),
        )

        # Matched-repeat comparison of (d) vs (a)-(c) on exact repeats where (d) converged (MINOR 5)
        print(f"\n  Matched-repeat comparison for (d) vs (a)/(b)/(c) (restricted to repeats where (d) converged):")
        print(
            f"  {'Frac':>4s} | {'n_ok':>5s} | {'AUC_w (d) vs (a)':>21s} | {'d-a AUC [p2.5,p97.5]':>28s} | "
            f"{'Brier (d) vs (a)':>21s} | {'d-a Brier [p2.5,p97.5]':>28s} | {'O/E (d) vs (a)':>19s}"
        )
        print("  " + "-" * 142)
        for frac in fracs:
            pct = int(frac * 100)
            d_sub = rec_df[(rec_df["frac"] == frac) & (rec_df["method"] == "d_2025_only") & (~rec_df["failed"])]
            ok_seeds = list(d_sub["seed"])
            n_ok = len(ok_seeds)
            if n_ok == 0:
                print(f"  {pct:3d}% |  0/{n_rep} | (no converged repeats)")
                continue
            d_idx = d_sub.set_index("seed").reindex(ok_seeds)
            a_idx = (
                rec_df[(rec_df["frac"] == frac) & (rec_df["method"] == "a_intercept")]
                .set_index("seed")
                .reindex(ok_seeds)
            )
            diff_auc = (d_idx["roc_wgt"] - a_idx["roc_wgt"]).to_numpy(dtype=float)
            diff_br = (d_idx["brier_wgt"] - a_idx["brier_wgt"]).to_numpy(dtype=float)
            lo_a, hi_a = np.percentile(diff_auc, [2.5, 97.5])
            lo_b, hi_b = np.percentile(diff_br, [2.5, 97.5])
            print(
                f"  {pct:3d}% | {n_ok:2d}/{n_rep} | "
                f"{d_idx['roc_wgt'].mean():.4f} vs {a_idx['roc_wgt'].mean():.4f}     | "
                f"{diff_auc.mean():+.4f} [{lo_a:+.4f},{hi_a:+.4f}]  | "
                f"{d_idx['brier_wgt'].mean():.4f} vs {a_idx['brier_wgt'].mean():.4f}     | "
                f"{diff_br.mean():+.4f} [{lo_b:+.4f},{hi_b:+.4f}]  | "
                f"{d_idx['oe_wgt'].mean():.4f} vs {a_idx['oe_wgt'].mean():.4f}"
            )

        sum_df = pd.DataFrame(summary_rows)
        all_summaries[outcome] = sum_df

        # Descriptive one-line summary (conditional on actual numbers)
        base = sum_df[(sum_df["frac"] == 0.0) & (sum_df["method"] == "0_no_update")].iloc[0]
        r10_a = sum_df[(sum_df["frac"] == 0.10) & (sum_df["method"] == "a_intercept")].iloc[0]
        r30_a = sum_df[(sum_df["frac"] == 0.30) & (sum_df["method"] == "a_intercept")].iloc[0]
        m_a0_10, _, lo_a0_10, hi_a0_10 = paired_stats[("a-0_oe", 0.10)]
        m_30_10, _, lo_30_10, hi_30_10 = paired_stats[("a30-a10_oe", 0.0)]
        spans_zero = (lo_30_10 <= 0.0 <= hi_30_10)
        frac_phrase = (
            f"30% vs 10% paired O/E diff spans 0 ({m_30_10:+.4f}, [{lo_30_10:+.4f}, {hi_30_10:+.4f}])"
            if spans_zero
            else f"30% vs 10% paired O/E diff excludes 0 ({m_30_10:+.4f}, [{lo_30_10:+.4f}, {hi_30_10:+.4f}])"
        )
        print(
            f"  Descriptive summary ({outcome}): 10% intercept recalib shifts O/E from {base['oe_wgt_mean']:.4f} "
            f"to {r10_a['oe_wgt_mean']:.4f} (paired diff {m_a0_10:+.4f} [{lo_a0_10:+.4f}, {hi_a0_10:+.4f}]); "
            f"at 30% O/E={r30_a['oe_wgt_mean']:.4f} (SD={r30_a['oe_wgt_sd']:.4f} vs {r10_a['oe_wgt_sd']:.4f} at 10%); {frac_phrase}."
        )

    return all_summaries


def make_figure_09_temporal_update_curve(b3_summaries: dict[str, pd.DataFrame]) -> Path:
    """Figure 09: 2x2 temporal updating curves (rows=outcome, cols=Weighted ROC-AUC & O/E)."""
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

    fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.8), sharex=True)

    method_styles = [
        ("0_no_update", "0) No update (2023)", "#7f7f7f", (0, (4, 2, 1, 2)), "o", -0.9),
        ("a_intercept", "a) Intercept recalibration", "#1f77b4", "-", "s", -0.45),
        ("b_logistic", "b) Logistic recalibration", "#ff7f0e", "-.", "^", 0.0),
        ("c_full_refit", "c) Full refit (2023+2025+yr)", "#2ca02c", "-", "D", 0.45),
        ("d_2025_only", "d) 2025-only full model", "#d62728", ":", "v", 0.9),
    ]

    x_ticks = [0, 10, 20, 30]

    for row_idx, (outcome, out_lbl) in enumerate(OUTCOMES):
        sdf = b3_summaries[outcome]
        base_row = sdf[(sdf["frac"] == 0.0) & (sdf["method"] == "0_no_update")].iloc[0]

        for col_idx, (metric_key, ylabel, col_title) in enumerate(
            [
                ("roc_wgt", "Weighted ROC-AUC (mean ± SD)", "Discrimination (Weighted ROC-AUC)"),
                ("oe_wgt", "Weighted O/E Ratio (mean ± SD)", "Calibration (Weighted O/E Ratio)"),
            ]
        ):
            ax = axes[row_idx, col_idx]
            if metric_key == "oe_wgt":
                ax.axhline(
                    1.0,
                    color="#111111",
                    linestyle="--",
                    linewidth=1.3,
                    alpha=0.85,
                    zorder=1,
                    label="Ideal O/E = 1.0" if row_idx == 0 else None,
                )

            for m_code, m_lbl, color, ls, marker, x_off in method_styles:
                if m_code == "0_no_update":
                    xs = np.array([0, 10, 20, 30], dtype=float)
                    ys = np.full(4, base_row[f"{metric_key}_mean"], dtype=float)
                    sds = np.full(4, base_row[f"{metric_key}_sd"], dtype=float)
                    ax.plot(xs, ys, linestyle=ls, color=color, linewidth=1.6, zorder=2, label=m_lbl if (row_idx == 0 and col_idx == 0) else None)
                    ax.errorbar(
                        [0.0 + x_off],
                        [ys[0]],
                        yerr=[sds[0]],
                        fmt=marker,
                        color=color,
                        ecolor=color,
                        capsize=3.5,
                        markersize=5.5,
                        elinewidth=1.4,
                        zorder=3,
                    )
                elif m_code in ("a_intercept", "b_logistic", "c_full_refit"):
                    sub = sdf[sdf["method"] == m_code].sort_values("frac")
                    xs = np.array([0.0] + [f * 100.0 for f in sub["frac"]], dtype=float) + x_off
                    ys = np.array(
                        [base_row[f"{metric_key}_mean"]] + list(sub[f"{metric_key}_mean"]),
                        dtype=float,
                    )
                    sds = np.array(
                        [base_row[f"{metric_key}_sd"]] + list(sub[f"{metric_key}_sd"]),
                        dtype=float,
                    )
                    ax.errorbar(
                        xs,
                        ys,
                        yerr=sds,
                        fmt=marker,
                        linestyle=ls,
                        color=color,
                        ecolor=color,
                        capsize=3.2,
                        markersize=5.5,
                        linewidth=1.7,
                        elinewidth=1.3,
                        zorder=4,
                        label=m_lbl if (row_idx == 0 and col_idx == 0) else None,
                    )
                else:
                    # Method d: plot only fractions where >= 1 repeat succeeded
                    sub = sdf[(sdf["method"] == m_code) & (sdf["n_ok"] > 0)].sort_values("frac")
                    if len(sub) > 0:
                        xs = np.array([f * 100.0 for f in sub["frac"]], dtype=float) + x_off
                        ys = sub[f"{metric_key}_mean"].to_numpy(dtype=float)
                        sds = np.nan_to_num(sub[f"{metric_key}_sd"].to_numpy(dtype=float), nan=0.0)
                        ax.errorbar(
                            xs,
                            ys,
                            yerr=sds,
                            fmt=marker,
                            linestyle=ls,
                            color=color,
                            ecolor=color,
                            capsize=3.2,
                            markersize=5.8,
                            linewidth=1.7,
                            elinewidth=1.3,
                            zorder=5,
                            label=m_lbl if (row_idx == 0 and col_idx == 0) else None,
                        )
                        # Annotate partial success counts if < B3_N_REPEATS
                        for xi, yi, nok in zip(xs, ys, sub["n_ok"].to_numpy()):
                            if nok < B3_N_REPEATS:
                                ax.annotate(
                                    f"({int(nok)}/{B3_N_REPEATS})",
                                    (xi, yi),
                                    textcoords="offset points",
                                    xytext=(8, -11),
                                    ha="left",
                                    fontsize=7.8,
                                    color=color,
                                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.75),
                                )

            ax.set_xticks(x_ticks)
            ax.set_xticklabels(["0%", "10%", "20%", "30%"])
            ax.set_xlim(-3.0, 33.0)
            ax.set_ylabel(ylabel)
            ax.grid(True, linestyle=":", alpha=0.5)
            if row_idx == 0:
                ax.set_title(f"{col_title}\n{out_lbl}", fontweight="bold")
            else:
                ax.set_title(f"{out_lbl}", fontweight="bold")
                ax.set_xlabel("Share of 2025 clusters used for updating")

    h0, l0 = axes[0, 0].get_legend_handles_labels()
    h1, l1 = axes[0, 1].get_legend_handles_labels()
    handles = h0 + [h for h, l in zip(h1, l1) if l not in l0]
    labels = l0 + [l for l in l1 if l not in l0]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.945),
        ncol=3,
        frameon=False,
        fontsize=9.3,
    )
    fig.suptitle(
        f"Temporal Transfer Updating Curves (YRBS 2023 -> 2025, {B3_N_REPEATS} Cluster-Split Repeats, Mean ± SD)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.895])
    out_path = FIG_DIR / "09_temporal_update_curve.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# =============================================================================
# B4: Formal Q5 Interaction Test in Pooled 2023 + 2025 Model
# =============================================================================
def year_specific_or(
    fit_info: dict, main_term: str, inter_term: str
) -> dict:
    """Compute 2023 OR, 2025 OR (main + inter), and ROR (2025/2023) with 95% t(G-H) CIs."""
    res = fit_info["res"]
    df_d = fit_info["df_design"]
    t_crit = float(stats.t.ppf(0.975, df=df_d))
    cov = res.cov_params()

    b23 = float(res.params[main_term])
    se23 = float(res.bse[main_term])
    p23 = float(2.0 * stats.t.sf(abs(b23 / se23), df=df_d))

    bi = float(res.params[inter_term])
    sei = float(res.bse[inter_term])
    pi = float(2.0 * stats.t.sf(abs(bi / sei), df=df_d))

    b25 = b23 + bi
    var25 = float(
        cov.loc[main_term, main_term]
        + cov.loc[inter_term, inter_term]
        + 2.0 * cov.loc[main_term, inter_term]
    )
    se25 = float(np.sqrt(var25))
    p25 = float(2.0 * stats.t.sf(abs(b25 / se25), df=df_d))

    return {
        "or23": float(np.exp(b23)),
        "ci23": (float(np.exp(b23 - t_crit * se23)), float(np.exp(b23 + t_crit * se23))),
        "p23": p23,
        "or25": float(np.exp(b25)),
        "ci25": (float(np.exp(b25 - t_crit * se25)), float(np.exp(b25 + t_crit * se25))),
        "p25": p25,
        "ror": float(np.exp(bi)),
        "ci_ror": (float(np.exp(bi - t_crit * sei)), float(np.exp(bi + t_crit * sei))),
        "p_ror": pi,
    }


def run_b4_pooled_interactions(df: pd.DataFrame) -> None:
    print("\n" + "=" * 96)
    print("SECTION B4: FORMAL Q5 INTERACTION TESTS IN POOLED 2023 + 2025 FULL MODEL")
    print("=" * 96)
    print("Model: Pooled 2023 + 2025 Full model (weights normalized within wave, mean=1 per wave)")
    print("       + is_2025 + is_2025:sm_grp + is_2025:C(sleep) + is_2025:cyberbullied.")
    print("Inference: Cluster-robust SE by (year, STRATUM, PSU); Wald F(q, G - H) with pooled df = G - H.")
    print("Note: Wald F (not likelihood-ratio test, since weighted GLM is a pseudo-likelihood).")
    print("      Wald F = chi2/q with denominator df = G - H is slightly anti-conservative vs Korn-Graubard")
    print("      (denominator G - H - q + 1) and is retained for consistency with outputs/analysis.py.")
    print("Hypotheses for each interaction block:")
    print("  H0: All year x predictor interaction coefficients in the block = 0 (association unchanged 2023 -> 2025).")
    print("  H1: At least one year x predictor interaction coefficient != 0 (association changed between 2023 and 2025).")

    df_w = df.copy()
    df_w["is_2025"] = (df_w["year"] == 2025).astype(float)

    for outcome, out_lbl in OUTCOMES:
        formula_b4 = (
            f"{outcome} ~ is_2025 * {SM_TERM} + is_2025 * {SLEEP_TERM} + is_2025 * cyberbullied "
            f"+ sex_f + {GRADE_TERM} + active_d"
        )
        req_b4 = [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d", "is_2025"]
        d_pool = normalize_weights_subset(complete_cases(df_w, req_b4), by_wave=True)

        fit_b4 = fit_weighted_cluster_logit(
            d_pool, formula_b4, req_b4, verify_sandwich=True, n_total_override=len(df_w)
        )
        X_b4 = fit_b4["res"].model.exog
        assert np.linalg.matrix_rank(X_b4) == X_b4.shape[1], "Pooled interaction design matrix rank-deficient!"

        names = list(fit_b4["res"].params.index)
        # Verify Patsy interaction naming convention
        sm_inter_terms = [n for n in names if "is_2025:" in n and "sm_grp" in n]
        slp_inter_terms = [n for n in names if "is_2025:" in n and "sleep" in n]
        cyb_inter_terms = [n for n in names if n == "is_2025:cyberbullied"]
        all_inter_terms = [n for n in names if "is_2025:" in n]
        assert len(sm_inter_terms) == 4, f"Expected 4 year x sm_grp terms, got {sm_inter_terms}"
        assert len(slp_inter_terms) == 6, f"Expected 6 year x sleep terms, got {slp_inter_terms}"
        assert len(cyb_inter_terms) == 1, f"Expected 1 year x cyberbullied term, got {cyb_inter_terms}"
        assert len(all_inter_terms) == 11, f"Expected 11 total interaction terms, got {all_inter_terms}"

        # Run Wald F-tests via wald_block_f_test from analysis.py (denominator df = G - H)
        blocks = [
            ("year x sm_grp", "is_2025:C(sm_grp", 4),
            ("year x C(sleep)", "is_2025:C(sleep", 6),
            ("year x cyberbullied", "is_2025:cyberbullied", 1),
            ("All 3 interaction blocks (omnibus)", "is_2025:", 11),
        ]

        print(f"\n>>> OUTCOME: {out_lbl}")
        n23 = int((d_pool["year"] == 2023).sum())
        n25 = int((d_pool["year"] == 2025).sum())
        print(
            f"  Pooled CC: n={fit_b4['n']} (2023={n23}, 2025={n25}), "
            f"G={fit_b4['n_clusters']}, H={fit_b4['n_strata']}, df={fit_b4['df_design']} "
            f"[Check: sandwich max SE diff={fit_b4['max_se_diff']:.2e}]"
        )
        print(f"  {'Interaction Block':<36s} | {'F(q, G-H)':>16s} | {'F stat':>8s} | {'p (F)':>8s}")
        print("  " + "-" * 78)

        block_results = {}
        for blk_lbl, substr, exp_q in blocks:
            f_val, q_val, df_d, p_val = wald_block_f_test(fit_b4, substr)
            assert q_val == exp_q, f"Expected q={exp_q} for {blk_lbl}, got {q_val}"
            # Cross-check against statsmodels wald_test with explicit df_denom = G - H
            idxs = [i for i, nm in enumerate(names) if substr in nm]
            R = np.zeros((q_val, len(names)), dtype=float)
            for r_i, c_i in enumerate(idxs):
                R[r_i, c_i] = 1.0
            wt = fit_b4["res"].wald_test(R, use_f=True, scalar=True)
            assert abs(float(wt.fvalue) - f_val) < 1e-11
            p_check = float(stats.f.sf(float(wt.fvalue), dfn=q_val, dfd=df_d))
            assert abs(p_check - p_val) < 1e-12
            block_results[blk_lbl] = (f_val, q_val, df_d, p_val)
            print(f"  {blk_lbl:<36s} | F({q_val:2d}, {df_d:3d}){'':>6s} | {f_val:8.4f} | {format_p(p_val):>8s}")

        # Print year-specific ORs from the pooled model
        print("\n  Year-specific ORs from pooled interaction model (95% t(G-H) CI):")
        print(
            f"  {'Predictor Contrast':<26s} | {'2023 OR [95% CI]':<22s} | "
            f"{'2025 OR [95% CI]':<22s} | {'ROR 25/23 [95% CI]':<22s} | {'p(ROR)':>8s}"
        )
        print("  " + "-" * 112)
        or_specs = [
            ("SM: 8 (>Once/hr) vs 1", SM8_KEY, f"is_2025:{SM8_KEY}"),
            ("Cyberbullied: Yes vs No", "cyberbullied", "is_2025:cyberbullied"),
            ("Sleep: <=4h vs 8h", SLEEP4_KEY, f"is_2025:{SLEEP4_KEY}"),
        ]
        for lbl, main_k, inter_k in or_specs:
            r = year_specific_or(fit_b4, main_k, inter_k)
            s23 = f"{r['or23']:.2f} [{r['ci23'][0]:.2f}, {r['ci23'][1]:.2f}]"
            s25 = f"{r['or25']:.2f} [{r['ci25'][0]:.2f}, {r['ci25'][1]:.2f}]"
            sror = f"{r['ror']:.2f} [{r['ci_ror'][0]:.2f}, {r['ci_ror'][1]:.2f}]"
            print(f"  {lbl:<26s} | {s23:<22s} | {s25:<22s} | {sror:<22s} | {format_p(r['p_ror']):>8s}")

        # Also inspect individual sleep interaction terms if sleep block p < 0.10
        f_slp, q_slp, df_slp, p_slp = block_results["year x C(sleep)"]
        if p_slp < 0.10:
            print("  Sleep interaction details (year x sleep levels, ROR 2025/2023):")
            tbl_b4 = fit_b4["table"]
            for term in slp_inter_terms:
                row = tbl_b4.loc[term]
                print(
                    f"    {term:<42s}: ROR={row['OR']:.2f} [{row['CI_lo']:.2f}, {row['CI_hi']:.2f}], "
                    f"t({df_slp})={row['t']:+.2f}, p={format_p(row['p'])}"
                )

        # Conditional one-line interpretation for B4
        sig_blocks = [
            f"{k} (p={format_p(v[3])})"
            for k, v in block_results.items()
            if k != "All 3 interaction blocks (omnibus)" and v[3] < 0.05
        ]
        if sig_blocks:
            print(
                f"  Interpretation ({outcome}): Reject H0 for {', '.join(sig_blocks)} — "
                f"statistically significant shift in association(s) between 2023 and 2025 "
                f"(omnibus p={format_p(block_results['All 3 interaction blocks (omnibus)'][3])})."
            )
        else:
            print(
                f"  Interpretation ({outcome}): Do not reject H0 at 0.05 for any individual interaction block "
                f"(omnibus p={format_p(block_results['All 3 interaction blocks (omnibus)'][3])}): "
                f"no statistically significant change in tested associations between 2023 and 2025."
            )


def main() -> None:
    df = load_and_prepare()
    print("CDC YRBS 2023 -> 2025 TEMPORAL TRANSFER, UPDATING & INTERACTION ANALYSIS")
    print(f"Dataset loaded via analysis.load_and_prepare(): N={len(df)} (2023={(df['year']==2023).sum()}, 2025={(df['year']==2025).sum()}), SEED={SEED}")
    print("Model: Unpenalized statsmodels weighted GLM(Binomial, var_weights=WEIGHT) with Full predictors.")
    print("Weights: Normalized to mean=1 within each wave/subset before every pooled or subset fit.\n")

    run_b1_harmonization_and_drift(df)
    b2_out = run_b2_transfer_no_update(df)
    b3_summaries = run_b3_updating(b2_out)
    fig_path = make_figure_09_temporal_update_curve(b3_summaries)
    print(f"\n[Saved figure] {fig_path}")
    run_b4_pooled_interactions(df)

    print("\n" + "=" * 96)
    print("ALL TEMPORAL ANALYSIS SECTIONS (B1-B4) & ASSERTS PASSED SUCCESSFULLY.")
    print("=" * 96)


if __name__ == "__main__":
    main()

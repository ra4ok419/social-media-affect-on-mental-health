"""Robustness Checks for the Reviewed 2023 Full Model (CDC YRBS 2023 & 2025).

Reuses reviewed helpers from outputs/analysis.py without modifying it:
  1. Multiple imputation (m = 20, 10 burn-in cycles, 5-cycle thinning between
     draws, seed 42) via statsmodels.imputation.mice.MICEData (predictive mean
     matching) on 2023 clusters where social_media was asked (excluding 10
     clusters / 3,860 rows where social_media is 100% missing), MID (von Hippel
     2007), Rubin's rules with Barnard-Rubin df (complete-data df = G - H),
     FMI, and D1 block test for sm_grp with Reiter (2007) small-sample df as
     headline p (LRR 1991 infinite-df p reported as secondary).
  2. Weight trimming at the 99th percentile in 2023 with rescaling to preserve
     the exact total weight sum; CC Full-model refit, SM ORs, block F, and Kish
     effective sample size before vs after trimming.
  3. Sleep as a possible mediator: refit the Full model without sleep on the
     exact same complete-case rows (with sleep observed) for 2023 and 2025,
     both outcomes (sad_hopeless and pmh_high), with an explicit sensitivity
     flag when |dOR| >= 10% or the SM 8 vs 1 contrast flips significance at 0.05.

Run from workspace root:
    python outputs/robustness.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.imputation.mice import MICEData

# Import reviewed helpers from outputs/analysis.py without editing it
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import (  # noqa: E402
    SEED,
    SM_GRP_ORDER,
    clean_term_name,
    fit_weighted_cluster_logit,
    format_p,
    load_and_prepare,
    wald_block_f_test,
)

np.random.seed(SEED)

SM_TERM = "C(sm_grp, Treatment('1'))"
SLEEP_TERM = "C(sleep, Treatment(5.0))"
GRADE_TERM = "C(grade, Treatment(1.0))"

SM_KEYS = [
    "C(sm_grp, Treatment('1'))[T.2-5]",
    "C(sm_grp, Treatment('1'))[T.6]",
    "C(sm_grp, Treatment('1'))[T.7]",
    "C(sm_grp, Treatment('1'))[T.8]",
]
SM8_KEY = "C(sm_grp, Treatment('1'))[T.8]"
CYBER_KEY = "cyberbullied"
SLEEP4_KEY = "C(sleep, Treatment(5.0))[T.1.0]"

REPORT_KEYS_MI = SM_KEYS + [CYBER_KEY, SLEEP4_KEY]

RAW_IMP_VARS = [
    "sad_hopeless",
    "poor_mental_health",
    "social_media",
    "sex",
    "sleep",
    "cyberbullied",
    "grade",
    "active_days",
]

ALLOWED_CODES: dict[str, set[int]] = {
    "sad_hopeless": {0, 1},
    "poor_mental_health": {1, 2, 3, 4, 5},
    "social_media": {1, 2, 3, 4, 5, 6, 7, 8},
    "sex": {1, 2},
    "sleep": {1, 2, 3, 4, 5, 6, 7},
    "cyberbullied": {0, 1},
    "grade": {1, 2, 3, 4, 5},
    "active_days": {1, 2, 3, 4, 5, 6, 7, 8},
}


def full_formula_and_cols(outcome: str) -> tuple[str, list[str]]:
    return (
        f"{outcome} ~ {SM_TERM} + sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d",
        [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"],
    )


def no_sleep_formula_and_cols(outcome: str) -> tuple[str, list[str]]:
    return (
        f"{outcome} ~ {SM_TERM} + sex_f + cyberbullied + {GRADE_TERM} + active_d",
        [outcome, "sm_grp", "sex_f", "cyberbullied", "grade", "active_d"],
    )


def derive_analysis_cols(df: pd.DataFrame) -> pd.DataFrame:
    """Derive pmh_high, sm_grp, sex_f, active_d from raw codes (matching analysis.py)."""
    out = df.copy()
    out["pmh_high"] = np.where(
        out["poor_mental_health"].notna(),
        (out["poor_mental_health"] >= 4).astype(float),
        np.nan,
    )
    out["sm_grp"] = pd.Series(
        np.select(
            [
                out["social_media"] == 1,
                out["social_media"].between(2, 5),
                out["social_media"] == 6,
                out["social_media"] == 7,
                out["social_media"] == 8,
            ],
            SM_GRP_ORDER,
            default=None,
        ),
        index=out.index,
    )
    out["sex_f"] = np.where(out["sex"].notna(), (out["sex"] == 1).astype(float), np.nan)
    out["active_d"] = out["active_days"] - 1.0
    return out


def kish_neff(weights: np.ndarray) -> float:
    """Kish effective sample size: (sum w)^2 / sum(w^2)."""
    w = np.asarray(weights, dtype=float)
    return float((np.sum(w) ** 2) / np.sum(w**2))


def evaluate_stability(or_base: float, or_new: float, p_block_new: float) -> dict:
    """Stability rule: robust if SM 8 vs 1 OR stays on same side of 1, moves < 15%, and block p < 0.05."""
    same_side = (or_base > 1.0 and or_new > 1.0) or (or_base < 1.0 and or_new < 1.0)
    rel_change = (or_new - or_base) / or_base
    abs_rel_change = abs(rel_change)
    within_15 = abs_rel_change < 0.15
    block_sig = p_block_new < 0.05
    is_robust = bool(same_side and within_15 and block_sig)
    reasons = []
    if not same_side:
        reasons.append("SM 8 vs 1 OR crossed 1")
    if not within_15:
        reasons.append(f"SM 8 vs 1 OR moved by {rel_change * 100:+.2f}% (>= 15%)")
    if not block_sig:
        reasons.append(f"block p={format_p(p_block_new)} >= 0.05")
    return {
        "same_side": same_side,
        "rel_change": rel_change,
        "rel_change_pct": rel_change * 100.0,
        "within_15": within_15,
        "block_sig": block_sig,
        "is_robust": is_robust,
        "verdict": "robust" if is_robust else "not robust",
        "reasons": reasons,
    }


def pool_rubin_scalar(
    q_vals: np.ndarray,
    u_vals: np.ndarray,
    df_com: int,
) -> dict:
    """Pool scalar parameter across m imputations using Rubin's rules + Barnard-Rubin df."""
    m = len(q_vals)
    assert m >= 2 and len(u_vals) == m
    q_bar = float(np.mean(q_vals))
    w_var = float(np.mean(u_vals))
    b_var = float(np.var(q_vals, ddof=1))
    t_var = w_var + (1.0 + 1.0 / m) * b_var
    se = float(np.sqrt(t_var))

    if b_var > 0.0:
        r = ((1.0 + 1.0 / m) * b_var) / w_var
        lam = ((1.0 + 1.0 / m) * b_var) / t_var
        df_old = (m - 1.0) / (lam**2)
        df_obs = ((df_com + 1.0) / (df_com + 3.0)) * df_com * (1.0 - lam)
        df_br = 1.0 / (1.0 / df_old + 1.0 / df_obs)
    else:
        r = 0.0
        lam = 0.0
        df_old = float(np.inf)
        df_obs = ((df_com + 1.0) / (df_com + 3.0)) * df_com
        df_br = df_obs

    fmi = (r + 2.0 / (df_br + 3.0)) / (r + 1.0)
    t_stat = q_bar / se
    p_val = float(2.0 * stats.t.sf(abs(t_stat), df=df_br))
    t_crit = float(stats.t.ppf(0.975, df=df_br))

    return {
        "Q_bar": q_bar,
        "W": w_var,
        "B": b_var,
        "T": t_var,
        "se": se,
        "r": r,
        "lambda": lam,
        "df_old": df_old,
        "df_obs": df_obs,
        "df_br": df_br,
        "fmi": fmi,
        "t": t_stat,
        "p": p_val,
        "OR": float(np.exp(q_bar)),
        "CI_lo": float(np.exp(q_bar - t_crit * se)),
        "CI_hi": float(np.exp(q_bar + t_crit * se)),
    }


def reiter_2007_df(k: int, m: int, r1: float, df_com: int) -> float:
    """Reiter (2007, Biometrika 94:502-508, Eq. 1-2) small-sample denominator df for D1."""
    t = k * (m - 1)
    vstar = ((df_com + 1.0) / (df_com + 3.0)) * df_com
    if r1 <= 0.0:
        return vstar
    assert t > 4, f"Reiter (2007) Eq. 1-2 requires k*(m-1) > 4, got {t}"
    a = r1 * t / (t - 2.0)
    c0 = 1.0 / (t - 4.0)
    c1 = vstar - 2.0 * (1.0 + a)
    c2 = vstar - 4.0 * (1.0 + a)
    assert c1 > 0.0 and c2 > 0.0, f"Invalid Reiter df constants: c1={c1}, c2={c2}"
    z = (
        1.0 / c2
        + c0 * (a**2 * c1 / ((1.0 + a) ** 2 * c2))
        + c0 * (8.0 * a**2 * c1 / ((1.0 + a) * c2**2) + 4.0 * a**2 / ((1.0 + a) * c2))
        + c0 * (4.0 * a**2 / (c2 * c1) + 16.0 * a**2 * c1 / c2**3)
        + c0 * (8.0 * a**2 / c2**2)
    )
    return 4.0 + 1.0 / z


def pool_d1_block(
    betas_list: list[np.ndarray],
    covs_list: list[np.ndarray],
    df_com: int,
) -> dict:
    """D1 multivariate Wald F-test (Li, Raghunathan & Rubin 1991) with Reiter (2007) small-sample df."""
    m = len(betas_list)
    k = len(betas_list[0])
    Q_mat = np.vstack(betas_list)  # (m, k)
    Q_bar = Q_mat.mean(axis=0)
    U_bar = np.mean(np.stack(covs_list, axis=0), axis=0)
    diffs = Q_mat - Q_bar[None, :]
    B = (diffs.T @ diffs) / (m - 1.0)

    U_inv_B = np.linalg.solve(U_bar, B)
    r1 = float((1.0 + 1.0 / m) * np.trace(U_inv_B) / k)
    quad = float(Q_bar @ np.linalg.solve(U_bar, Q_bar))
    D1 = quad / (k * (1.0 + r1))

    t_lrr = k * (m - 1)
    if r1 > 0.0:
        if t_lrr > 4:
            df2_lrr = 4.0 + (t_lrr - 4.0) * (1.0 + (1.0 - 2.0 / t_lrr) / r1) ** 2
        else:
            df2_lrr = 0.5 * t_lrr * (1.0 + 1.0 / k) * (1.0 + 1.0 / r1) ** 2
    else:
        df2_lrr = float(np.inf)

    p_lrr = float(stats.f.sf(D1, dfn=k, dfd=df2_lrr))

    # Headline small-sample denominator df (Reiter 2007, Eq. 1-2)
    df2_reiter = reiter_2007_df(k=k, m=m, r1=r1, df_com=df_com)
    assert 0.0 < df2_reiter < df_com, f"Unexpected Reiter df={df2_reiter} vs df_com={df_com}"
    p_reiter = float(stats.f.sf(D1, dfn=k, dfd=df2_reiter))

    return {
        "D1": D1,
        "k": k,
        "r1": r1,
        "df2_reiter": df2_reiter,
        "p_reiter": p_reiter,
        "df2_lrr": df2_lrr,
        "p_lrr": p_lrr,
    }


def verify_reference_cc_models(df23: pd.DataFrame) -> dict[str, dict]:
    """Fit and verify complete-case 2023 Full models against reviewed analysis.py reference."""
    cc_fits: dict[str, dict] = {}
    for outcome in ["sad_hopeless", "pmh_high"]:
        formula, req = full_formula_and_cols(outcome)
        fit = fit_weighted_cluster_logit(df23, formula, req)
        F_blk, q_blk, df_blk, p_blk = wald_block_f_test(fit, "sm_grp")
        fit["block_F"] = (F_blk, q_blk, df_blk, p_blk)
        cc_fits[outcome] = fit

    # Exact reference assertions against reviewed analysis.py
    sad = cc_fits["sad_hopeless"]
    assert sad["n"] == 13351, f"Expected sad_hopeless CC n=13351, got {sad['n']}"
    assert sad["df_design"] == 60, f"Expected sad_hopeless CC df=60, got {sad['df_design']}"
    sad_sm8 = sad["table"].loc[SM8_KEY]
    assert round(sad_sm8["OR"], 2) == 1.65, f"Expected sad SM8 OR=1.65, got {sad_sm8['OR']:.4f}"
    assert round(sad_sm8["CI_lo"], 2) == 1.11
    assert round(sad_sm8["CI_hi"], 2) == 2.44
    assert format_p(sad_sm8["p"]) == "0.0132", f"Expected p=0.0132, got {format_p(sad_sm8['p'])}"
    assert round(sad["block_F"][0], 2) == 4.47
    assert format_p(sad["block_F"][3]) == "0.0032"

    pmh = cc_fits["pmh_high"]
    assert pmh["n"] == 10958, f"Expected pmh_high CC n=10958, got {pmh['n']}"
    assert pmh["df_design"] == 59, f"Expected pmh_high CC df=59, got {pmh['df_design']}"
    pmh_sm8 = pmh["table"].loc[SM8_KEY]
    assert round(pmh_sm8["OR"], 2) == 2.46, f"Expected pmh SM8 OR=2.46, got {pmh_sm8['OR']:.4f}"

    return cc_fits


# =============================================================================
# TASK 1: Multiple Imputation (m = 20, MICEData PMM, 10 burn-in, 5-cycle thin, seed 42)
# =============================================================================
def run_task_1_mi(df23: pd.DataFrame, cc_fits: dict[str, dict]) -> dict:
    print("=" * 94)
    print("TASK 1: MULTIPLE IMPUTATION (m = 20, MICEData PMM, 10 burn-in, 5-cycle thin, seed = 42)")
    print("=" * 94)

    # Identify clusters where social_media was 100% missing (item not asked)
    cl_sm_miss_map = df23.groupby("cluster")["social_media"].apply(lambda s: s.isna().mean())
    n_total_clusters = int(len(cl_sm_miss_map))
    excl_clusters = cl_sm_miss_map[cl_sm_miss_map == 1.0].index
    n_excl_clusters = int(len(excl_clusters))

    excl_mask = df23["cluster"].isin(excl_clusters)
    n_excl_rows = int(excl_mask.sum())
    df23_ask = df23.loc[~excl_mask].copy().reset_index(drop=True)
    n_ret_clusters = int(df23_ask["cluster"].nunique())
    n_ret_strata = int(df23_ask["stratum_id"].nunique())

    assert n_total_clusters == 89, f"Expected 89 total 2023 clusters, got {n_total_clusters}"
    assert n_excl_clusters == 10, f"Expected 10 excluded clusters, got {n_excl_clusters}"
    assert n_excl_rows == 3860, f"Expected 3860 excluded rows, got {n_excl_rows}"
    assert len(df23_ask) == len(df23) - n_excl_rows == 16243
    assert n_ret_clusters == 79 and n_ret_strata == 16

    print(
        f"Excluded clusters where social_media was 100% missing (not asked): "
        f"{n_excl_clusters} of {n_total_clusters} clusters ({n_excl_rows} of {len(df23)} rows, "
        f"{n_excl_rows / len(df23) * 100:.2f}%)."
    )
    print(
        f"Retained for imputation (asked-cluster subpopulation): {len(df23_ask)} rows, "
        f"{n_ret_clusters} clusters, {n_ret_strata} strata."
    )
    print(
        "Note: CC Full (and analysis.py) already exclude the 10 never-asked clusters implicitly because "
        "social_media is required; MI vs CC is therefore like-for-like on the 79 asked-cluster subpopulation "
        "with original un-recalibrated survey weights."
    )
    for out_key, raw_col in [("sad_hopeless", "sad_hopeless"), ("pmh_high", "poor_mental_health")]:
        n_obs_out = int(df23_ask[raw_col].notna().sum())
        n_miss_out = len(df23_ask) - n_obs_out
        n_cc = cc_fits[out_key]["n"]
        n_drop_within = len(df23_ask) - n_cc
        n_cov_loss = n_obs_out - n_cc
        print(
            f"  Individual loss within 79 asked clusters ({out_key}): "
            f"missing outcome={n_miss_out}/{len(df23_ask)} ({n_miss_out / len(df23_ask) * 100:.2f}%), "
            f"observed outcome={n_obs_out}; CC Full retains {n_cc} "
            f"(within-asked total loss={n_drop_within}/{len(df23_ask)} [{n_drop_within / len(df23_ask) * 100:.2f}%]; "
            f"covariate-only loss recovered by MI={n_cov_loss}/{n_obs_out} [{n_cov_loss / n_obs_out * 100:.2f}%])."
        )

    # Design predictors: WEIGHT, dummies of stratum_id (drop_first=True), cluster-level SM missing share
    df23_ask["cl_sm_miss"] = df23_ask.groupby("cluster")["social_media"].transform(
        lambda s: s.isna().mean()
    )
    st_dummies = pd.get_dummies(
        df23_ask["stratum_id"], prefix="st", drop_first=True, dtype=float
    )
    imp_df = pd.concat(
        [df23_ask[RAW_IMP_VARS + ["WEIGHT", "cl_sm_miss"]], st_dummies], axis=1
    ).reset_index(drop=True)

    # Verify design predictors have zero missing values and full column rank
    design_cols = ["WEIGHT", "cl_sm_miss"] + list(st_dummies.columns)
    assert imp_df[design_cols].isna().sum().sum() == 0
    X_des = np.column_stack([np.ones(len(imp_df)), imp_df[design_cols].to_numpy(dtype=float)])
    assert np.linalg.matrix_rank(X_des) == X_des.shape[1], "Design predictor matrix is rank-deficient!"

    print(
        f"Imputation model: 8 raw model variables + {len(design_cols)} complete design predictors "
        f"(WEIGHT, cl_sm_miss, {st_dummies.shape[1]} stratum dummies)."
    )

    # Record original missingness masks to verify observed entries stay untouched & for MID filtering
    obs_masks = {col: df23_ask[col].notna().to_numpy() for col in RAW_IMP_VARS}
    orig_vals = {col: df23_ask[col].to_numpy(dtype=float) for col in RAW_IMP_VARS}

    m = 20
    n_burnin = 10
    thin_cycles = 5
    t_imp0 = time.perf_counter()
    np.random.seed(SEED)
    mice_data = MICEData(imp_df, rng=SEED)
    mice_data.update_all(n_burnin)

    imputed_datasets: list[pd.DataFrame] = []
    for j in range(m):
        if j > 0 and thin_cycles > 1:
            mice_data.update_all(thin_cycles - 1)
        sample_df = mice_data.next_sample().copy()

        # Self-check: all imputed values are valid integer codes in each variable's allowed range,
        # no NaNs remain, and observed entries are unchanged.
        for col in RAW_IMP_VARS:
            vals = sample_df[col].to_numpy(dtype=float)
            assert not np.isnan(vals).any(), f"Imputation {j+1}: NaN found in {col}"
            assert np.all(np.equal(np.mod(vals, 1.0), 0.0)), f"Imputation {j+1}: non-integer code in {col}"
            unique_ints = set(vals.astype(int).tolist())
            allowed = ALLOWED_CODES[col]
            assert unique_ints.issubset(allowed), (
                f"Imputation {j+1}: invalid codes in {col}: {unique_ints - allowed}"
            )
            obs_m = obs_masks[col]
            assert np.array_equal(vals[obs_m], orig_vals[col][obs_m]), (
                f"Imputation {j+1}: observed values altered in {col}"
            )

        # Reattach design columns and derive analysis variables AFTER imputation
        imp_full = sample_df[RAW_IMP_VARS].copy()
        imp_full["WEIGHT"] = df23_ask["WEIGHT"].to_numpy(dtype=float)
        imp_full["stratum_id"] = df23_ask["stratum_id"].to_numpy()
        imp_full["cluster"] = df23_ask["cluster"].to_numpy()
        imp_full = derive_analysis_cols(imp_full)
        imputed_datasets.append(imp_full)

    t_imp1 = time.perf_counter()
    print(
        f"[Self-check PASS] All {m} imputed datasets (after {n_burnin} burn-in cycles, {thin_cycles} cycles "
        f"between draws, {t_imp1 - t_imp0:.2f}s) have valid integer codes in allowed ranges and preserve all observed values."
    )

    # Sanity checks: Rubin zero-B edge case + Reiter (2007) limiting behavior
    zero_b_chk = pool_rubin_scalar(np.array([0.5, 0.5, 0.5]), np.array([0.04, 0.04, 0.04]), df_com=60)
    assert abs(zero_b_chk["T"] - 0.04) < 1e-12 and abs(zero_b_chk["B"]) < 1e-12
    # Reiter (2007) limit 1: r1 -> 0 recovers v* = ((df_com+1)/(df_com+3))*df_com
    vstar_60 = ((60.0 + 1.0) / (60.0 + 3.0)) * 60.0
    assert abs(reiter_2007_df(4, 20, 1e-9, 60) - vstar_60) < 1e-5
    # Reiter (2007) limit 2: df_com -> inf recovers LRR (1991) df
    t_chk = 4 * 19
    r_chk = 0.25
    lrr_chk = 4.0 + (t_chk - 4.0) * (1.0 + (1.0 - 2.0 / t_chk) / r_chk) ** 2
    assert abs(reiter_2007_df(4, 20, r_chk, 10**9) - lrr_chk) / lrr_chk < 1e-4

    results: dict[str, dict] = {}
    outcome_specs = [
        ("sad_hopeless", "sad_hopeless", "sad_hopeless (2023)"),
        ("pmh_high", "poor_mental_health", "poor_mental_health 4-5 (2023)"),
    ]

    for outcome, raw_outcome_col, out_label in outcome_specs:
        formula, req = full_formula_and_cols(outcome)
        mid_mask = obs_masks[raw_outcome_col]
        n_mid_expected = int(mid_mask.sum())

        fits_m: list[dict] = []
        for j, imp_df_j in enumerate(imputed_datasets):
            sub_mid = imp_df_j.loc[mid_mask].copy()
            fit_j = fit_weighted_cluster_logit(
                sub_mid, formula, req, n_total_override=len(df23_ask)
            )
            assert fit_j["n"] == n_mid_expected, (
                f"{outcome} imp {j+1}: expected MID n={n_mid_expected}, got {fit_j['n']}"
            )
            fits_m.append(fit_j)

        # Verify constant sample structure across all m imputations
        df_com = fits_m[0]["df_design"]
        n_cl = fits_m[0]["n_clusters"]
        n_st = fits_m[0]["n_strata"]
        param_names = list(fits_m[0]["res"].params.index)
        for fit_j in fits_m[1:]:
            assert fit_j["df_design"] == df_com
            assert fit_j["n_clusters"] == n_cl
            assert fit_j["n_strata"] == n_st
            assert list(fit_j["res"].params.index) == param_names

        # Pool every parameter with Rubin's rules + Barnard-Rubin df
        pooled_rows: dict[str, dict] = {}
        for pname in param_names:
            q_arr = np.array([f["res"].params[pname] for f in fits_m], dtype=float)
            u_arr = np.array([f["res"].bse[pname] ** 2 for f in fits_m], dtype=float)
            pooled_rows[pname] = pool_rubin_scalar(q_arr, u_arr, df_com=df_com)

        # Verify between-imputation variance is strictly positive for SM terms (imputations vary)
        assert pooled_rows[SM8_KEY]["B"] > 0.0, f"{outcome}: zero between-imputation variance on SM8!"

        # Pool 4-parameter sm_grp block with Li, Raghunathan & Rubin (1991) D1
        sm_idxs = [param_names.index(k) for k in SM_KEYS]
        betas_blk = [f["res"].params.to_numpy()[sm_idxs] for f in fits_m]
        covs_blk = [f["res"].cov_params().to_numpy()[np.ix_(sm_idxs, sm_idxs)] for f in fits_m]
        d1_res = pool_d1_block(betas_blk, covs_blk, df_com=df_com)

        # Stability rule vs CC Full (uses headline Reiter 2007 small-sample D1 p-value)
        cc = cc_fits[outcome]
        or_cc_sm8 = float(cc["table"].loc[SM8_KEY, "OR"])
        or_mi_sm8 = float(pooled_rows[SM8_KEY]["OR"])
        stab = evaluate_stability(or_cc_sm8, or_mi_sm8, d1_res["p_reiter"])

        results[outcome] = {
            "n_mid": n_mid_expected,
            "n_clusters": n_cl,
            "n_strata": n_st,
            "df_com": df_com,
            "pooled": pooled_rows,
            "d1": d1_res,
            "stability": stab,
        }

        print(f"\n--- Task 1 (CC vs MI, m={m}, MID): {out_label} ---")
        print(
            f"  CC Full: n={cc['n']} (G={cc['n_clusters']}, H={cc['n_strata']}, df={cc['df_design']})"
            f" | MI (MID): n={n_mid_expected} (G={n_cl}, H={n_st}, df_com={df_com})"
        )
        print(
            f"  {'Term':<27s} | {'CC OR [95% CI]':>19s} {'CC p':>7s} | "
            f"{'MI OR [95% CI]':>19s} {'MI p':>7s} {'df_BR':>6s} {'FMI':>6s} {'dOR%':>7s}"
        )
        print("  " + "-" * 107)
        for key in REPORT_KEYS_MI:
            cc_r = cc["table"].loc[key]
            mi_r = pooled_rows[key]
            cc_ci = f"{cc_r['OR']:.2f} [{cc_r['CI_lo']:.2f}, {cc_r['CI_hi']:.2f}]"
            mi_ci = f"{mi_r['OR']:.2f} [{mi_r['CI_lo']:.2f}, {mi_r['CI_hi']:.2f}]"
            dor_pct = (mi_r["OR"] - cc_r["OR"]) / cc_r["OR"] * 100.0
            print(
                f"  {clean_term_name(key):<27s} | {cc_ci:>19s} {format_p(cc_r['p']):>7s} | "
                f"{mi_ci:>19s} {format_p(mi_r['p']):>7s} {mi_r['df_br']:6.1f} "
                f"{mi_r['fmi']:6.3f} {dor_pct:+6.2f}%"
            )

        F_cc, q_cc, df_cc, p_cc = cc["block_F"]
        print(
            f"  SM block test: CC Wald F({q_cc}, {df_cc})={F_cc:.2f}, p={format_p(p_cc)} | "
            f"MI D1 (Reiter 2007) F({d1_res['k']}, {d1_res['df2_reiter']:.1f})={d1_res['D1']:.2f}, "
            f"p={format_p(d1_res['p_reiter'])} (r1={d1_res['r1']:.4f}; "
            f"secondary LRR 1991 infinite-df2={d1_res['df2_lrr']:.1f}, p={format_p(d1_res['p_lrr'])})"
        )
        if stab["is_robust"]:
            interp = (
                f"Verdict: ROBUST — SM 8 vs 1 OR stays >1 and moves {stab['rel_change_pct']:+.2f}% "
                f"({or_cc_sm8:.2f} -> {or_mi_sm8:.2f}, <15%) with MI D1 Reiter block p={format_p(d1_res['p_reiter'])} < 0.05."
            )
        else:
            interp = (
                f"Verdict: NOT ROBUST ({'; '.join(stab['reasons'])}) — SM 8 vs 1 OR shifts "
                f"{or_cc_sm8:.2f} -> {or_mi_sm8:.2f} ({stab['rel_change_pct']:+.2f}%), "
                f"MI D1 Reiter block p={format_p(d1_res['p_reiter'])}."
            )
        print(f"  Interpretation: {interp}")

    return {
        "n_excl_clusters": n_excl_clusters,
        "n_total_clusters": n_total_clusters,
        "n_excl_rows": n_excl_rows,
        "n_ret_rows": len(df23_ask),
        "n_ret_clusters": n_ret_clusters,
        "n_ret_strata": n_ret_strata,
        "outcomes": results,
    }


# =============================================================================
# TASK 2: Weight Trimming (99th percentile + rescaling, 2023 CC Full)
# =============================================================================
def run_task_2_trimming(df23: pd.DataFrame, cc_fits: dict[str, dict]) -> dict:
    print("\n" + "=" * 94)
    print("TASK 2: WEIGHT TRIMMING AT 99TH PERCENTILE + RESCALING (2023 CC FULL MODELS)")
    print("=" * 94)

    w_raw = df23["WEIGHT"].to_numpy(dtype=float)
    p99 = float(np.percentile(w_raw, 99))
    trimmed_mask = w_raw > p99
    n_trimmed_all = int(trimmed_mask.sum())
    w_cap = np.minimum(w_raw, p99)
    scale_factor = float(w_raw.sum() / w_cap.sum())
    w_trim = w_cap * scale_factor

    # Assert exact total weight sum preservation
    assert abs(float(w_trim.sum()) - float(w_raw.sum())) < 1e-9, (
        f"Weight sum mismatch after trimming: {w_trim.sum()} vs {w_raw.sum()}"
    )
    assert np.all(w_trim > 0.0)

    neff_all_before = kish_neff(w_raw)
    neff_all_after = kish_neff(w_trim)

    df23_trim = df23.copy()
    df23_trim["WEIGHT"] = w_trim
    df23_trim["_was_trimmed"] = trimmed_mask

    print(
        f"2023 full sample (N={len(df23)}): WEIGHT p99={p99:.4f}, max before={w_raw.max():.4f}, "
        f"rescale factor={scale_factor:.6f}, max after={w_trim.max():.4f}."
    )
    print(
        f"[Self-check PASS] Total weight sum preserved: before={w_raw.sum():.6f}, after={w_trim.sum():.6f} "
        f"(diff={abs(w_trim.sum() - w_raw.sum()):.2e})."
    )
    print(
        f"Rows trimmed (WEIGHT > p99) in all 2023: {n_trimmed_all}/{len(df23)} "
        f"({n_trimmed_all / len(df23) * 100:.2f}%)."
    )
    print(
        f"Kish n_eff (all 2023): before={neff_all_before:.1f} ({neff_all_before / len(df23) * 100:.1f}% of N) "
        f"-> after={neff_all_after:.1f} ({neff_all_after / len(df23) * 100:.1f}% of N, "
        f"{(neff_all_after - neff_all_before) / neff_all_before * 100:+.2f}%)."
    )

    results: dict[str, dict] = {}
    for outcome, out_label in [
        ("sad_hopeless", "sad_hopeless (2023 CC Full)"),
        ("pmh_high", "poor_mental_health 4-5 (2023 CC Full)"),
    ]:
        formula, req = full_formula_and_cols(outcome)
        cc = cc_fits[outcome]
        fit_t = fit_weighted_cluster_logit(df23_trim, formula, req)
        assert (fit_t["data_index"] == cc["data_index"]).all(), "Sample index changed after weight trimming!"

        F_t, q_t, df_t, p_t = wald_block_f_test(fit_t, "sm_grp")
        fit_t["block_F"] = (F_t, q_t, df_t, p_t)

        idx = cc["data_index"]
        n_trim_cc = int(df23_trim.loc[idx, "_was_trimmed"].sum())
        neff_cc_before = kish_neff(df23.loc[idx, "WEIGHT"].to_numpy(dtype=float))
        neff_cc_after = kish_neff(df23_trim.loc[idx, "WEIGHT"].to_numpy(dtype=float))

        or_base = float(cc["table"].loc[SM8_KEY, "OR"])
        or_trim = float(fit_t["table"].loc[SM8_KEY, "OR"])
        stab = evaluate_stability(or_base, or_trim, p_t)

        results[outcome] = {
            "fit_trim": fit_t,
            "n_trim_cc": n_trim_cc,
            "neff_before": neff_cc_before,
            "neff_after": neff_cc_after,
            "stability": stab,
        }

        print(f"\n--- Task 2 (Untrimmed vs 99th-pct Trimmed): {out_label} ---")
        print(
            f"  n={cc['n']} (df={cc['df_design']}), trimmed rows in CC sample={n_trim_cc} "
            f"({n_trim_cc / cc['n'] * 100:.2f}%), "
            f"Kish n_eff: {neff_cc_before:.1f} -> {neff_cc_after:.1f} "
            f"({(neff_cc_after - neff_cc_before) / neff_cc_before * 100:+.2f}%)"
        )
        print(
            f"  {'Term':<27s} | {'Untrimmed OR [95% CI]':>21s} {'p':>7s} | "
            f"{'Trimmed OR [95% CI]':>21s} {'p':>7s} {'dOR%':>7s}"
        )
        print("  " + "-" * 97)
        for key in SM_KEYS:
            r0 = cc["table"].loc[key]
            r1 = fit_t["table"].loc[key]
            s0 = f"{r0['OR']:.2f} [{r0['CI_lo']:.2f}, {r0['CI_hi']:.2f}]"
            s1 = f"{r1['OR']:.2f} [{r1['CI_lo']:.2f}, {r1['CI_hi']:.2f}]"
            dor = (r1["OR"] - r0["OR"]) / r0["OR"] * 100.0
            print(
                f"  {clean_term_name(key):<27s} | {s0:>21s} {format_p(r0['p']):>7s} | "
                f"{s1:>21s} {format_p(r1['p']):>7s} {dor:+6.2f}%"
            )

        F0, q0, df0, p0 = cc["block_F"]
        print(
            f"  SM block F: before F({q0}, {df0})={F0:.2f} (p={format_p(p0)}) -> "
            f"after F({q_t}, {df_t})={F_t:.2f} (p={format_p(p_t)})"
        )
        if stab["is_robust"]:
            interp = (
                f"Verdict: ROBUST — SM 8 vs 1 OR moves {stab['rel_change_pct']:+.2f}% "
                f"({or_base:.2f} -> {or_trim:.2f}, <15%, same side of 1) and block p={format_p(p_t)} < 0.05."
            )
        else:
            interp = (
                f"Verdict: NOT ROBUST ({'; '.join(stab['reasons'])}) — SM 8 vs 1 OR moves "
                f"{or_base:.2f} -> {or_trim:.2f} ({stab['rel_change_pct']:+.2f}%), block p={format_p(p_t)}."
            )
        print(f"  Interpretation: {interp}")

    return {
        "p99": p99,
        "scale_factor": scale_factor,
        "n_trimmed_all": n_trimmed_all,
        "neff_all_before": neff_all_before,
        "neff_all_after": neff_all_after,
        "outcomes": results,
    }


# =============================================================================
# TASK 3: Sleep as a Possible Mediator (2023 & 2025, same CC rows)
# =============================================================================
def run_task_3_sleep_mediator(df23: pd.DataFrame, df25: pd.DataFrame, cc_fits_23: dict[str, dict]) -> dict:
    print("\n" + "=" * 94)
    print("TASK 3: SLEEP AS A POSSIBLE MEDIATOR (WITH vs WITHOUT SLEEP ON IDENTICAL ROWS, 2023 & 2025)")
    print("=" * 94)

    results: dict[tuple[int, str], dict] = {}
    for year, df_yr in [(2023, df23), (2025, df25)]:
        for outcome, out_label in [
            ("sad_hopeless", "sad_hopeless"),
            ("pmh_high", "poor_mental_health 4-5"),
        ]:
            f_with, req_with = full_formula_and_cols(outcome)
            f_no, req_no = no_sleep_formula_and_cols(outcome)

            if year == 2023:
                fit_with = cc_fits_23[outcome]
            else:
                fit_with = fit_weighted_cluster_logit(df_yr, f_with, req_with)
                fit_with["block_F"] = wald_block_f_test(fit_with, "sm_grp")

            df_same = df_yr.loc[fit_with["data_index"]].copy()
            fit_no = fit_weighted_cluster_logit(
                df_same, f_no, req_no, n_total_override=len(df_yr)
            )
            assert len(fit_no["data_index"]) == len(fit_with["data_index"])
            assert (fit_no["data_index"] == fit_with["data_index"]).all(), (
                f"{year} {outcome}: without-sleep rows differ from with-sleep rows!"
            )
            fit_no["block_F"] = wald_block_f_test(fit_no, "sm_grp")

            or_with = float(fit_with["table"].loc[SM8_KEY, "OR"])
            or_no = float(fit_no["table"].loc[SM8_KEY, "OR"])
            p_sm8_with = float(fit_with["table"].loc[SM8_KEY, "p"])
            p_sm8_no = float(fit_no["table"].loc[SM8_KEY, "p"])
            F_w, q_w, df_w, p_w = fit_with["block_F"]
            F_n, q_n, df_n, p_n = fit_no["block_F"]
            stab = evaluate_stability(or_with, or_no, p_n)

            # Task 3 sensitivity flag (removing sleep is a different model, not a data perturbation):
            # flagged when |dOR| >= 10% OR SM 8 vs 1 contrast significance flips across 0.05
            sig_flip = (p_sm8_with < 0.05) != (p_sm8_no < 0.05)
            dor_ge_10 = abs(stab["rel_change"]) >= 0.10
            sensitive_to_sleep = bool(dor_ge_10 or sig_flip)
            sens_reasons = []
            if dor_ge_10:
                sens_reasons.append(f"|dOR|={abs(stab['rel_change_pct']):.2f}% >= 10%")
            if sig_flip:
                sens_reasons.append(
                    f"SM8 contrast p crosses 0.05 ({format_p(p_sm8_with)} -> {format_p(p_sm8_no)})"
                )
            sens_flag = "sensitive to sleep adjustment" if sensitive_to_sleep else "not sensitive (<10%, no sig flip)"

            # Attenuation on log-OR scale when sleep is added: 1 - beta_with / beta_no
            b_with = float(fit_with["table"].loc[SM8_KEY, "coef"])
            b_no = float(fit_no["table"].loc[SM8_KEY, "coef"])
            atten_pct = (1.0 - b_with / b_no) * 100.0 if b_no != 0 else np.nan

            results[(year, outcome)] = {
                "fit_with": fit_with,
                "fit_no": fit_no,
                "stability": stab,
                "sensitive_to_sleep": sensitive_to_sleep,
                "sens_flag": sens_flag,
                "sens_reasons": sens_reasons,
                "atten_logor_pct": atten_pct,
            }

            print(
                f"\n--- Task 3 ({year} {out_label}): same rows n={fit_with['n']}, "
                f"clusters={fit_with['n_clusters']}, strata={fit_with['n_strata']}, df={fit_with['df_design']} ---"
            )
            print(
                f"  {'Term':<27s} | {'With sleep OR [95% CI]':>22s} {'p':>7s} | "
                f"{'No sleep OR [95% CI]':>22s} {'p':>7s} {'dOR%':>7s}"
            )
            print("  " + "-" * 99)
            for key in SM_KEYS:
                rw = fit_with["table"].loc[key]
                rn = fit_no["table"].loc[key]
                sw = f"{rw['OR']:.2f} [{rw['CI_lo']:.2f}, {rw['CI_hi']:.2f}]"
                sn = f"{rn['OR']:.2f} [{rn['CI_lo']:.2f}, {rn['CI_hi']:.2f}]"
                dor = (rn["OR"] - rw["OR"]) / rw["OR"] * 100.0
                print(
                    f"  {clean_term_name(key):<27s} | {sw:>22s} {format_p(rw['p']):>7s} | "
                    f"{sn:>22s} {format_p(rn['p']):>7s} {dor:+6.2f}%"
                )

            print(
                f"  SM block F: with sleep F({q_w}, {df_w})={F_w:.2f} (p={format_p(p_w)}) | "
                f"without sleep F({q_n}, {df_n})={F_n:.2f} (p={format_p(p_n)}) | "
                f"log-OR attenuation when adding sleep (SM 8 vs 1)={atten_pct:+.1f}%"
            )
            flag_str = (
                f" [FLAG: sensitive to sleep adjustment: {'; '.join(sens_reasons)}]"
                if sensitive_to_sleep
                else ""
            )
            if stab["is_robust"]:
                interp = (
                    f"Verdict: ROBUST{flag_str} — omitting sleep changes SM 8 vs 1 OR by {stab['rel_change_pct']:+.2f}% "
                    f"({or_with:.2f} -> {or_no:.2f}, <15%, same side of 1), block p={format_p(p_n)} < 0.05 "
                    f"(log-OR attenuation from adding sleep={atten_pct:+.1f}%)."
                )
            else:
                interp = (
                    f"Verdict: NOT ROBUST{flag_str} ({'; '.join(stab['reasons'])}) — omitting sleep moves SM 8 vs 1 OR "
                    f"from {or_with:.2f} to {or_no:.2f} ({stab['rel_change_pct']:+.2f}%), block p={format_p(p_n)} "
                    f"(log-OR attenuation from adding sleep={atten_pct:+.1f}%)."
                )
            print(f"  Interpretation: {interp}")

    return results


def main() -> None:
    t0 = time.perf_counter()
    df = load_and_prepare()
    df23 = df[df["year"] == 2023].copy()
    df25 = df[df["year"] == 2025].copy()

    print("CDC YRBS 2023 (MAIN) & 2025 (SLEEP CHECK) — ROBUSTNESS CHECKS")
    print(
        "Stability rule: robust if SM 8 vs 1 OR stays on the same side of 1, moves by < 15% "
        "relative to the CC Full baseline, and SM block p stays < 0.05.\n"
    )

    cc_fits_23 = verify_reference_cc_models(df23)
    print(
        "[Reference check PASS] 2023 CC Full matches analysis.py: "
        f"sad_hopeless n={cc_fits_23['sad_hopeless']['n']} SM8 OR={cc_fits_23['sad_hopeless']['table'].loc[SM8_KEY, 'OR']:.2f}, "
        f"pmh_high n={cc_fits_23['pmh_high']['n']} SM8 OR={cc_fits_23['pmh_high']['table'].loc[SM8_KEY, 'OR']:.2f}.\n"
    )

    t1_res = run_task_1_mi(df23, cc_fits_23)
    t2_res = run_task_2_trimming(df23, cc_fits_23)
    t3_res = run_task_3_sleep_mediator(df23, df25, cc_fits_23)

    # Compact summary
    print("\n" + "=" * 94)
    print("SUMMARY OF VERDICTS (STABILITY RULE: SAME SIDE OF 1, |dOR| < 15%, BLOCK p < 0.05)")
    print("=" * 94)
    for outcome in ["sad_hopeless", "pmh_high"]:
        s1 = t1_res["outcomes"][outcome]["stability"]
        d1 = t1_res["outcomes"][outcome]["d1"]
        s2 = t2_res["outcomes"][outcome]["stability"]
        print(
            f"  Task 1 MI (2023 {outcome:<12s}): {s1['verdict'].upper():<10s} "
            f"(dOR={s1['rel_change_pct']:+.2f}%, D1 Reiter df={d1['df2_reiter']:.1f} p={format_p(d1['p_reiter'])}; "
            f"LRR p={format_p(d1['p_lrr'])})"
        )
        print(
            f"  Task 2 Trim (2023 {outcome:<10s}): {s2['verdict'].upper():<10s} "
            f"(dOR={s2['rel_change_pct']:+.2f}%, F p={format_p(t2_res['outcomes'][outcome]['fit_trim']['block_F'][3])})"
        )
    for year in [2023, 2025]:
        for outcome in ["sad_hopeless", "pmh_high"]:
            r3 = t3_res[(year, outcome)]
            s3 = r3["stability"]
            p3 = r3["fit_no"]["block_F"][3]
            flag_note = (
                f" | FLAG: sensitive to sleep adjustment ({'; '.join(r3['sens_reasons'])})"
                if r3["sensitive_to_sleep"]
                else ""
            )
            print(
                f"  Task 3 No-Sleep ({year} {outcome:<12s}): {s3['verdict'].upper():<10s} "
                f"(dOR={s3['rel_change_pct']:+.2f}%, F p={format_p(p3)}){flag_note}"
            )

    elapsed = time.perf_counter() - t0
    print(f"\nAll assertions passed. Total runtime: {elapsed:.2f}s")


if __name__ == "__main__":
    main()

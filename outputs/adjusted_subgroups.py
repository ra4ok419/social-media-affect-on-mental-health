"""Extended Confounder Adjustment & Subgroup Effect Modification (CDC YRBS 2023 & 2025).

Inference study (not prediction) answering two questions:
  Part A. Does the association between social media use and adolescent mental health
          remain after adjusting for strong risk factors that plausibly PRECEDE the
          outcome (sexual identity, lifetime parental emotional/physical abuse ACEs,
          unstable housing), and in a sensitivity model adding school bullying?
  Part B. Does the association differ in vulnerable subgroups (sexual identity:
          heterosexual vs LGB+/questioning; lifetime parental emotional abuse:
          never vs ever) on the odds-ratio scale?

Reuses reviewed helpers without modifying existing scripts:
  - outputs/analysis.py: load_and_prepare, fit_weighted_cluster_logit,
    wald_block_f_test, linear_contrast_t_test, print_or_table
  - outputs/feature_expansion.py: load_aligned_expanded_dataset

Deliverables produced by this script:
  - Console output (all numbers for outputs/adjusted_subgroups_report.md)
  - outputs/figures/14_adjusted_subgroups.png

Run from workspace root:
    python outputs/adjusted_subgroups.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Import reviewed helpers without modifying existing scripts
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import (  # noqa: E402
    FIG_DIR,
    SEED,
    SM_GRP_ORDER,
    fit_weighted_cluster_logit,
    format_p,
    linear_contrast_t_test,
    load_and_prepare,
    print_or_table,
    wald_block_f_test,
    weighted_prev,
)
from feature_expansion import load_aligned_expanded_dataset  # noqa: E402

np.random.seed(SEED)

# =============================================================================
# Constants, Formulas, and Design Guards
# =============================================================================

SM_TERM = "C(sm_grp, Treatment('1'))"
SLEEP_TERM = "C(sleep, Treatment(5.0))"
GRADE_TERM = "C(grade, Treatment(1.0))"

SM_KEYS = [
    ("2-5", "C(sm_grp, Treatment('1'))[T.2-5]"),
    ("6", "C(sm_grp, Treatment('1'))[T.6]"),
    ("7", "C(sm_grp, Treatment('1'))[T.7]"),
    ("8", "C(sm_grp, Treatment('1'))[T.8]"),
]
SM6_KEY = "C(sm_grp, Treatment('1'))[T.6]"
SM8_KEY = "C(sm_grp, Treatment('1'))[T.8]"

# Covariates explicitly forbidden by causal-inference design (possible mediators/consequences or leakage)
FORBIDDEN_COVARIATES = {
    "curr_vape",
    "curr_alcohol",
    "school_close",
    "parent_monitor",
    "raceeth",
    "considered_suicide",
    "poor_mental_health",
}

# Reference M0 values from reviewed outputs/analysis.py (must reproduce exactly)
REF_M0_N = {
    (2023, "sad_hopeless"): 13351,
    (2023, "pmh_high"): 10958,
    (2025, "sad_hopeless"): 8071,
    (2025, "pmh_high"): 7235,
}
REF_M0_SM8_OR = {
    (2023, "sad_hopeless"): 1.65,
    (2023, "pmh_high"): 2.46,
    (2025, "sad_hopeless"): 1.64,
    (2025, "pmh_high"): 1.34,
}

BASE_RHS_CAT = f"{SM_TERM} + sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d"
BASE_RHS_TREND = f"social_media + sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d"
BASE_COLS_CAT = ["sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]
BASE_COLS_TREND = ["social_media", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]

PRIOR_RHS_CC = (
    "C(sex_identity_cc, Treatment('1')) + "
    "C(ace_emot_abuse_cc, Treatment('1')) + "
    "C(ace_phys_abuse_cc, Treatment('1')) + "
    "C(unstable_housing_cc, Treatment('1'))"
)
PRIOR_COLS_CC = [
    "sex_identity_cc",
    "ace_emot_abuse_cc",
    "ace_phys_abuse_cc",
    "unstable_housing_cc",
]

PRIOR_RHS_MISS = (
    "C(sex_identity, Treatment('1')) + "
    "C(ace_emot_abuse, Treatment('1')) + "
    "C(ace_phys_abuse, Treatment('1')) + "
    "C(unstable_housing, Treatment('1'))"
)
PRIOR_COLS_MISS = [
    "sex_identity",
    "ace_emot_abuse",
    "ace_phys_abuse",
    "unstable_housing",
]

INT_LGBQ_COLS = ["int_lgbq_25", "int_lgbq_6", "int_lgbq_7", "int_lgbq_8"]
INT_ACE_COLS = ["int_ace_25", "int_ace_6", "int_ace_7", "int_ace_8"]


# =============================================================================
# Helper Functions
# =============================================================================


def assert_no_forbidden(formula: str, req_cols: list[str], outcome: str) -> None:
    """Assert that no forbidden mediator/consequence/leakage variable enters a model."""
    other_outcome = "pmh_high" if outcome == "sad_hopeless" else "sad_hopeless"
    banned = FORBIDDEN_COVARIATES | {other_outcome}
    for col in req_cols:
        assert col not in banned, f"Forbidden variable '{col}' in required_cols!"
        for b in banned:
            assert not col.startswith(b), f"Forbidden derived variable '{col}' in required_cols!"
    rhs = formula.split("~", 1)[1]
    for b in banned:
        assert b not in rhs, f"Forbidden variable '{b}' found in formula RHS: {rhs}"


def assert_full_rank(fit_info: dict, label: str) -> None:
    """Verify full column rank of the GLM design matrix."""
    X = fit_info["res"].model.exog
    rk = int(np.linalg.matrix_rank(X))
    assert rk == X.shape[1], f"Rank-deficient design matrix in {label}: rank={rk} < {X.shape[1]}"


def linear_sum_t_test(fit_info: dict, term_a: str, term_b: str) -> dict:
    """t-based inference for beta_a + beta_b -> exp(beta_a + beta_b) with df = G - H."""
    res = fit_info["res"]
    df_design = fit_info["df_design"]
    cov = res.cov_params()
    b_sum = float(res.params[term_a] + res.params[term_b])
    var_sum = float(
        cov.loc[term_a, term_a]
        + cov.loc[term_b, term_b]
        + 2.0 * cov.loc[term_a, term_b]
    )
    se_sum = float(np.sqrt(var_sum))
    t_val = b_sum / se_sum
    t_crit = float(stats.t.ppf(0.975, df=df_design))
    p_val = float(2.0 * stats.t.sf(np.abs(t_val), df=df_design))
    return {
        "coef": b_sum,
        "se": se_sum,
        "t": t_val,
        "df": df_design,
        "OR": float(np.exp(b_sum)),
        "CI_lo": float(np.exp(b_sum - t_crit * se_sum)),
        "CI_hi": float(np.exp(b_sum + t_crit * se_sum)),
        "p": p_val,
    }


def extract_term_stats(fit_info: dict, term: str) -> dict:
    """Return standardized dict for a single parameter from fit_info['table']."""
    r = fit_info["table"].loc[term]
    return {
        "coef": float(r["coef"]),
        "se": float(r["se"]),
        "t": float(r["t"]),
        "df": int(fit_info["df_design"]),
        "OR": float(r["OR"]),
        "CI_lo": float(r["CI_lo"]),
        "CI_hi": float(r["CI_hi"]),
        "p": float(r["p"]),
    }


def pct_log_or_change(beta_new: float, beta_ref: float) -> float:
    """Percentage change in log-OR: (beta_new - beta_ref) / beta_ref * 100."""
    return float((beta_new - beta_ref) / beta_ref * 100.0)


def prepare_analysis_dataframe() -> tuple[pd.DataFrame, dict[str, dict]]:
    """Load harmonised expanded dataset, verify against analysis.load_and_prepare, derive CC & subgroup vars."""
    df_base = load_and_prepare()
    df, kept_specs, _ = load_aligned_expanded_dataset()

    # Prove exact match between load_and_prepare() and load_aligned_expanded_dataset()
    assert len(df) == len(df_base) == 30813
    for col in ["year", "sad_hopeless", "pmh_high", "social_media", "sex_f", "sleep", "cyberbullied", "grade", "active_d", "WEIGHT"]:
        assert np.array_equal(df[col].to_numpy(), df_base[col].to_numpy(), equal_nan=True), (
            f"Base column mismatch on '{col}' between analysis.py and feature_expansion.py"
        )
    assert df["sm_grp"].equals(df_base["sm_grp"]), "sm_grp mismatch"
    assert df["cluster"].equals(df_base["cluster"]), "cluster mismatch"

    spec_map = {s["name"]: s for s in kept_specs}

    # Complete-case versions of added covariates ('missing' -> NaN)
    added_vars = [
        "sex_identity",
        "ace_emot_abuse",
        "ace_phys_abuse",
        "unstable_housing",
        "bullied_school",
    ]
    for col in added_vars:
        assert col in df.columns, f"Missing expected harmonised column '{col}'"
        df[f"{col}_cc"] = df[col].replace("missing", np.nan)

    # Binary school bullying indicator matching cyberbullied coding (1=Yes, 0=No)
    df["bullied_school_yes"] = np.where(
        df["bullied_school_cc"].notna(),
        (df["bullied_school_cc"] == "1").astype(float),
        np.nan,
    )

    # Part B subgroup 1: Sexual identity binary contrast
    # Format ($H64S / $H62S):
    #   '1' = Heterosexual (straight) -> 0 (reference)
    #   '2' = Gay or lesbian          -> 1 (LGB+/questioning)
    #   '3' = Bisexual                -> 1 (LGB+/questioning)
    #   '4' = Some other way          -> 1 (LGB+/questioning)
    #   '5' = Not sure                -> 1 (LGB+/questioning)
    #   '6' = Don't know what this means -> NaN (excluded from binary identity contrast)
    df["lgbq"] = np.where(
        df["sex_identity_cc"].isin(["1", "2", "3", "4", "5"]),
        (df["sex_identity_cc"] != "1").astype(float),
        np.nan,
    )

    # Part B subgroup 2: Ever parental emotional abuse ACEs (yes/no)
    # Format ($H89XX / $H88XX):
    #   '1' = Never                                    -> 0 (reference)
    #   '2','3','4','5' = Rarely/Sometimes/Most/Always -> 1 (Ever)
    df["ace_emot_yes"] = np.where(
        df["ace_emot_abuse_cc"].notna(),
        (df["ace_emot_abuse_cc"] != "1").astype(float),
        np.nan,
    )

    # Explicit 4-df interaction dummies so M1 full main effects remain strictly nested & full rank
    for grp, tag in [("2-5", "25"), ("6", "6"), ("7", "7"), ("8", "8")]:
        is_g = (df["sm_grp"] == grp).astype(float)
        df[f"int_lgbq_{tag}"] = is_g * df["lgbq"]
        df[f"int_ace_{tag}"] = is_g * df["ace_emot_yes"]

    return df, spec_map


# =============================================================================
# Part A: Extended Confounder Adjustment
# =============================================================================


def run_part_a(df: pd.DataFrame, spec_map: dict[str, dict]) -> dict:
    """Fit M0, M0_on_M1, M1, M1_miss, and M2 (categorical + linear trend) across 2023 & 2025."""
    print("\n" + "=" * 96)
    print("PART A: EXTENDED ADJUSTMENT FOR PLAUSIBLY PRIOR CONFOUNDERS (2023 MAIN & 2025 REPLICATION)")
    print("=" * 96)

    print("\n--- Added Covariate Format Codes & Reference Levels (Verified Identical 2023 == 2025) ---")
    for name in ["sex_identity", "ace_emot_abuse", "ace_phys_abuse", "unstable_housing", "bullied_school"]:
        s = spec_map[name]
        ref_code = "2" if name == "bullied_school" else "1"
        print(f"  {name:<17s} (2023={s['sas23']}, 2025={s['sas25']}, ref='{ref_code}'='{s['fmt23'][ref_code]}'):")
        codes_str = ", ".join(f"'{k}'={v}" for k, v in s["fmt23"].items() if k != "")
        print(f"    Codes: {codes_str}")
    print(
        "  Explicitly excluded (possible mediators/consequences): "
        "curr_vape, curr_alcohol, school_close, parent_monitor."
    )

    results_a: dict[tuple[int, str], dict] = {}

    for year in [2023, 2025]:
        sub = df[df["year"] == year].copy()
        n_wave = len(sub)
        print("\n" + "#" * 96)
        print(f"PART A — WAVE {year} (N_wave = {n_wave})")
        print("#" * 96)

        for outcome, out_lbl in [
            ("sad_hopeless", "sad_hopeless (MAIN outcome)"),
            ("pmh_high", "pmh_high (poor_mental_health 4-5)"),
        ]:
            print(f"\n>>> [{year}] OUTCOME: {out_lbl}")

            # Model specifications: (key, label, cat_rhs, cat_cols, trend_rhs, trend_cols)
            m0_cat_f = f"{outcome} ~ {BASE_RHS_CAT}"
            m0_tr_f = f"{outcome} ~ {BASE_RHS_TREND}"
            m0_cat_c = [outcome] + BASE_COLS_CAT
            m0_tr_c = [outcome] + BASE_COLS_TREND

            m1_cat_f = f"{outcome} ~ {BASE_RHS_CAT} + {PRIOR_RHS_CC}"
            m1_tr_f = f"{outcome} ~ {BASE_RHS_TREND} + {PRIOR_RHS_CC}"
            m1_cat_c = [outcome] + BASE_COLS_CAT + PRIOR_COLS_CC
            m1_tr_c = [outcome] + BASE_COLS_TREND + PRIOR_COLS_CC

            m1m_cat_f = f"{outcome} ~ {BASE_RHS_CAT} + {PRIOR_RHS_MISS}"
            m1m_tr_f = f"{outcome} ~ {BASE_RHS_TREND} + {PRIOR_RHS_MISS}"
            m1m_cat_c = [outcome] + BASE_COLS_CAT + PRIOR_COLS_MISS
            m1m_tr_c = [outcome] + BASE_COLS_TREND + PRIOR_COLS_MISS

            m2_cat_f = f"{outcome} ~ {BASE_RHS_CAT} + {PRIOR_RHS_CC} + bullied_school_yes"
            m2_tr_f = f"{outcome} ~ {BASE_RHS_TREND} + {PRIOR_RHS_CC} + bullied_school_yes"
            m2_cat_c = [outcome] + BASE_COLS_CAT + PRIOR_COLS_CC + ["bullied_school_yes"]
            m2_tr_c = [outcome] + BASE_COLS_TREND + PRIOR_COLS_CC + ["bullied_school_yes"]

            # Enforce forbidden-covariate asserts on all formulas
            for f_str, cols in [
                (m0_cat_f, m0_cat_c),
                (m0_tr_f, m0_tr_c),
                (m1_cat_f, m1_cat_c),
                (m1_tr_f, m1_tr_c),
                (m1m_cat_f, m1m_cat_c),
                (m1m_tr_f, m1m_tr_c),
                (m2_cat_f, m2_cat_c),
                (m2_tr_f, m2_tr_c),
            ]:
                assert_no_forbidden(f_str, cols, outcome)

            # 1. Fit M0 (full model from analysis.py)
            fit_m0 = fit_weighted_cluster_logit(sub, m0_cat_f, m0_cat_c)
            tr_m0 = fit_weighted_cluster_logit(sub, m0_tr_f, m0_tr_c)
            assert_full_rank(fit_m0, f"{year} {outcome} M0")
            assert fit_m0["n"] == REF_M0_N[(year, outcome)], (
                f"M0 n mismatch for {year} {outcome}: {fit_m0['n']} vs {REF_M0_N[(year, outcome)]}"
            )
            assert tr_m0["n"] == fit_m0["n"]
            sm8_m0_or = float(fit_m0["table"].loc[SM8_KEY, "OR"])
            assert abs(round(sm8_m0_or, 2) - REF_M0_SM8_OR[(year, outcome)]) < 1e-9, (
                f"M0 SM8 OR mismatch for {year} {outcome}: {sm8_m0_or:.4f} vs {REF_M0_SM8_OR[(year, outcome)]:.2f}"
            )

            # 2. Fit M1 (complete cases on added prior confounders)
            verify_sw = (year == 2023) and (outcome == "sad_hopeless")
            fit_m1 = fit_weighted_cluster_logit(sub, m1_cat_f, m1_cat_c, verify_sandwich=verify_sw)
            tr_m1 = fit_weighted_cluster_logit(sub, m1_tr_f, m1_tr_c)
            assert_full_rank(fit_m1, f"{year} {outcome} M1")
            assert tr_m1["n"] == fit_m1["n"]
            if verify_sw:
                print(
                    f"  [ASSERT PASSED] M1 manual weighted cluster sandwich SE check: "
                    f"max abs diff = {fit_m1['max_se_diff']:.2e}"
                )

            # 3. Fit M0 on exact M1 sample (like-for-like sample control)
            sub_m1 = sub.loc[fit_m1["data_index"]]
            fit_m0_m1 = fit_weighted_cluster_logit(sub_m1, m0_cat_f, m0_cat_c, n_total_override=n_wave)
            tr_m0_m1 = fit_weighted_cluster_logit(sub_m1, m0_tr_f, m0_tr_c, n_total_override=n_wave)
            assert_full_rank(fit_m0_m1, f"{year} {outcome} M0_on_M1")
            assert fit_m0_m1["n"] == fit_m1["n"] == tr_m0_m1["n"]
            assert np.array_equal(fit_m0_m1["data_index"].to_numpy(), fit_m1["data_index"].to_numpy())

            # 4. Fit M1 missing-category sensitivity (exact M0 sample)
            fit_m1_miss = fit_weighted_cluster_logit(sub, m1m_cat_f, m1m_cat_c)
            tr_m1_miss = fit_weighted_cluster_logit(sub, m1m_tr_f, m1m_tr_c)
            assert_full_rank(fit_m1_miss, f"{year} {outcome} M1_miss")
            assert fit_m1_miss["n"] == fit_m0["n"] == tr_m1_miss["n"]
            assert np.array_equal(fit_m1_miss["data_index"].to_numpy(), fit_m0["data_index"].to_numpy())

            # 5. Fit M2 sensitivity (+ bullied_school_yes) and M0 on exact M2 sample (cross-check)
            fit_m2 = fit_weighted_cluster_logit(sub, m2_cat_f, m2_cat_c)
            tr_m2 = fit_weighted_cluster_logit(sub, m2_tr_f, m2_tr_c)
            assert_full_rank(fit_m2, f"{year} {outcome} M2")
            assert tr_m2["n"] == fit_m2["n"]
            sub_m2 = sub.loc[fit_m2["data_index"]]
            fit_m0_m2 = fit_weighted_cluster_logit(sub_m2, m0_cat_f, m0_cat_c, n_total_override=n_wave)
            assert fit_m0_m2["n"] == fit_m2["n"]

            # Store and print full summary
            models = [
                ("M0", "M0: Full (analysis.py)", fit_m0, tr_m0),
                ("M0_M1", "M0 on M1 sample", fit_m0_m1, tr_m0_m1),
                ("M1", "M1: +4 prior confounders (CC)", fit_m1, tr_m1),
                ("M1_miss", "M1 (missing-category, M0 samp)", fit_m1_miss, tr_m1_miss),
                ("M2", "M2: M1 + bullied at school", fit_m2, tr_m2),
            ]

            beta_m0_full = float(fit_m0["table"].loc[SM8_KEY, "coef"])
            beta_m0_m1 = float(fit_m0_m1["table"].loc[SM8_KEY, "coef"])
            beta_m0_m2 = float(fit_m0_m2["table"].loc[SM8_KEY, "coef"])

            # Print sample drop diagnostic
            drop_m0_to_m1 = fit_m0["n"] - fit_m1["n"]
            pct_drop_m1 = drop_m0_to_m1 / fit_m0["n"] * 100.0
            drop_m1_to_m2 = fit_m1["n"] - fit_m2["n"]
            drop_m0_to_m2 = fit_m0["n"] - fit_m2["n"]
            pct_drop_m2 = drop_m0_to_m2 / fit_m0["n"] * 100.0
            print(
                f"  [ASSERT PASSED] M0 reproduces analysis.py: n={fit_m0['n']}, SM8 OR={sm8_m0_or:.2f}"
            )
            print(
                f"  Sample retention vs M0 (n={fit_m0['n']}): "
                f"M1 CC n={fit_m1['n']} (dropped {drop_m0_to_m1} / {pct_drop_m1:.2f}% from M0); "
                f"M2 CC n={fit_m2['n']} (dropped {drop_m1_to_m2} from M1; {drop_m0_to_m2} / {pct_drop_m2:.2f}% from M0); "
                f"M1 miss-cat n={fit_m1_miss['n']} (dropped 0 from M0)."
            )

            # Check missingness contribution per added covariate inside M0 sample
            sub_m0 = sub.loc[fit_m0["data_index"]]
            miss_parts = []
            for c in ["sex_identity", "ace_emot_abuse", "ace_phys_abuse", "unstable_housing", "bullied_school"]:
                nm = int((sub_m0[c] == "missing").sum())
                miss_parts.append(f"{c}={nm} ({nm/len(sub_m0)*100:.2f}%)")
            print("  Missing inside M0 sample: " + ", ".join(miss_parts))

            # Cluster-level concentration of missingness (ACE emotional abuse & unstable housing)
            conc_parts = []
            for c in ["ace_emot_abuse", "unstable_housing"]:
                m_col = sub_m0[c] == "missing"
                tot_m = int(m_col.sum())
                if tot_m > 0:
                    by_cl = m_col.groupby(sub_m0["cluster"]).agg(["sum", "count"])
                    n_full_miss_cl = int((by_cl["sum"] == by_cl["count"]).sum())
                    top2_pct = float(by_cl["sum"].nlargest(2).sum() / tot_m * 100.0)
                    conc_parts.append(
                        f"{c}: {n_full_miss_cl} wholly-missing PSUs, top-2 PSUs={top2_pct:.1f}% of missing"
                    )
            if conc_parts:
                print("  PSU missingness concentration (M0 sample): " + "; ".join(conc_parts))

            # Print compact OR table for all 5 models (all 4 SM levels + block F + linear trend + dlogOR)
            out_store: dict[str, dict] = {}
            for mkey, mlbl, f_cat, f_tr in models:
                F_sm, q_sm, df_sm, p_sm = wald_block_f_test(f_cat, "sm_grp")
                tr_row = extract_term_stats(f_tr, "social_media")
                sm8_row = extract_term_stats(f_cat, SM8_KEY)
                c86 = linear_contrast_t_test(f_cat, SM8_KEY, SM6_KEY)

                # % change in SM8 log-OR vs same-sample M0
                if mkey == "M1":
                    dlog_same = pct_log_or_change(sm8_row["coef"], beta_m0_m1)
                    ref_lbl = "vs M0(M1)"
                elif mkey == "M2":
                    dlog_same = pct_log_or_change(sm8_row["coef"], beta_m0_m1)
                    dlog_m2samp = pct_log_or_change(sm8_row["coef"], beta_m0_m2)
                    ref_lbl = f"vs M0(M1); {dlog_m2samp:+.1f}% vs M0(M2)"
                elif mkey == "M1_miss":
                    dlog_same = pct_log_or_change(sm8_row["coef"], beta_m0_full)
                    ref_lbl = "vs M0(full)"
                else:
                    dlog_same = np.nan
                    ref_lbl = "ref"

                sm_terms = [k for _, k in SM_KEYS]
                print_or_table(
                    f_cat,
                    f"[{year} {outcome} | {mlbl}]",
                    terms=sm_terms,
                )
                print(
                    f"  Block Wald F (sm_grp): F({q_sm}, {df_sm})={F_sm:.2f}, p={format_p(p_sm)}"
                )
                print(
                    f"  Linear trend (social_media 1-8): beta={tr_row['coef']:.4f} (SE={tr_row['se']:.4f}), "
                    f"OR/level={tr_row['OR']:.4f} [{tr_row['CI_lo']:.4f}, {tr_row['CI_hi']:.4f}], "
                    f"t({tr_row['df']})={tr_row['t']:.2f}, p={format_p(tr_row['p'])}"
                )
                print(
                    f"  Shape contrast SM 8 vs 6: ratio={c86['ratio']:.2f} "
                    f"[{c86['CI_lo']:.2f}, {c86['CI_hi']:.2f}], t({c86['df']})={c86['t']:.2f}, p={format_p(c86['p'])}"
                )
                if not np.isnan(dlog_same):
                    print(f"  SM8 log-OR change: {dlog_same:+.1f}% ({ref_lbl})")

                out_store[mkey] = {
                    "label": mlbl,
                    "fit": f_cat,
                    "trend_fit": f_tr,
                    "n": f_cat["n"],
                    "n_clusters": f_cat["n_clusters"],
                    "n_strata": f_cat["n_strata"],
                    "df": df_sm,
                    "F_sm": F_sm,
                    "q_sm": q_sm,
                    "p_sm": p_sm,
                    "trend": tr_row,
                    "sm_levels": {lvl: extract_term_stats(f_cat, key) for lvl, key in SM_KEYS},
                    "dlog_same": dlog_same,
                }

            # Print M1 added-confounder block Wald F-tests & key ORs for context
            print(f"\n  [Context: Added Confounders in M1 ({year} {outcome}, n={fit_m1['n']}, df={fit_m1['df_design']})]")
            for blk_lbl, substr in [
                ("sex_identity (5 levels vs Het)", "sex_identity_cc"),
                ("ace_emot_abuse (4 levels vs Never)", "ace_emot_abuse_cc"),
                ("ace_phys_abuse (4 levels vs Never)", "ace_phys_abuse_cc"),
                ("unstable_housing (6 levels vs Parent home)", "unstable_housing_cc"),
            ]:
                fb, qb, dfb, pb = wald_block_f_test(fit_m1, substr)
                print(f"    Block {blk_lbl:<42s}: F({qb}, {dfb})={fb:6.2f}, p={format_p(pb)}")
            r_bull = extract_term_stats(fit_m2, "bullied_school_yes")
            print(
                f"    In M2 — bullied_school (Yes vs No): OR={r_bull['OR']:.2f} "
                f"[{r_bull['CI_lo']:.2f}, {r_bull['CI_hi']:.2f}], t({r_bull['df']})={r_bull['t']:.2f}, "
                f"p={format_p(r_bull['p'])}"
            )

            # Special diagnostic for the 2023 pmh_high M0 -> M0(M1) sample shift
            if year == 2023 and outcome == "pmh_high":
                d0_p = sub.loc[fit_m0["data_index"]]
                d1_p = sub.loc[fit_m1["data_index"]]
                d_drop = d0_p.loc[d0_p.index.difference(d1_p.index)]
                print("\n  [Sample-Shift Diagnostic: 2023 pmh_high M0 (n=10958) -> M0 on M1 sample (n=10371)]")
                for grp in SM_GRP_ORDER:
                    n0g, _, w0g = weighted_prev(d0_p[d0_p["sm_grp"] == grp], "pmh_high")
                    n1g, _, w1g = weighted_prev(d1_p[d1_p["sm_grp"] == grp], "pmh_high")
                    ndg, _, wdg = weighted_prev(d_drop[d_drop["sm_grp"] == grp], "pmh_high")
                    sw0 = float(d0_p.loc[d0_p["sm_grp"] == grp, "WEIGHT"].sum())
                    swd = float(d_drop.loc[d_drop["sm_grp"] == grp, "WEIGHT"].sum())
                    print(
                        f"    sm_grp={grp:<3s}: M0 n={n0g:4d} (wgt={w0g:5.2f}%) | "
                        f"M1 n={n1g:4d} (wgt={w1g:5.2f}%) | "
                        f"dropped n={ndg:3d} (wgt={wdg:5.2f}%, {swd/sw0*100:5.2f}% of cell weight)"
                    )
                sm1_m0 = d0_p[d0_p["sm_grp"] == "1"]
                sm1_m1 = d1_p[d1_p["sm_grp"] == "1"]
                sm1_drop = d_drop[d_drop["sm_grp"] == "1"]
                ev_m0 = int((sm1_m0["pmh_high"] == 1.0).sum())
                ev_m1 = int((sm1_m1["pmh_high"] == 1.0).sum())
                ev_drop = int((sm1_drop["pmh_high"] == 1.0).sum())
                drop_miss_sid = int((sm1_drop["sex_identity"] == "missing").sum())
                assert ev_m1 + ev_drop == ev_m0
                print(
                    f"    sm_grp=1 event detail: M0 events={ev_m0}/{len(sm1_m0)}, "
                    f"kept in M1={ev_m1}/{len(sm1_m1)}, dropped={ev_drop}/{len(sm1_drop)}; "
                    f"dropped missing sex_identity={drop_miss_sid}/{len(sm1_drop)}"
                )

            # Check M0_on_M2 vs M0_on_M1 SM8 OR explicitly
            sm8_m0m2 = extract_term_stats(fit_m0_m2, SM8_KEY)
            print(
                f"  [Cross-check] M0 on exact M2 sample (n={fit_m0_m2['n']}): "
                f"SM8 OR={sm8_m0m2['OR']:.2f} [{sm8_m0m2['CI_lo']:.2f}, {sm8_m0m2['CI_hi']:.2f}], "
                f"p={format_p(sm8_m0m2['p'])}"
            )
            results_a[(year, outcome)] = out_store

    return results_a


# =============================================================================
# Part B: Subgroup Effect Modification (Based on M1)
# =============================================================================


def run_part_b(df: pd.DataFrame, results_a: dict) -> dict:
    """Fit M1 + sm_grp x subgroup interactions (sexual identity & parental emotional abuse)."""
    print("\n" + "=" * 96)
    print("PART B: SUBGROUP EFFECT MODIFICATION ON THE ODDS-RATIO SCALE (BASED ON M1)")
    print("=" * 96)
    print(
        "Specification: Strictly nested on top of M1 (full M1 main effects retained so baseline\n"
        "severity/subgroup confounding remains fully adjusted; 4 explicit interaction terms for\n"
        "sm_grp levels 2-5, 6, 7, 8 vs 1). Trend interactions replace sm_grp with linear social_media (1-8).\n"
        "Groupings:\n"
        "  1) Sexual identity ($H64S/$H62S): Heterosexual ('1') vs LGB+/questioning ('2'=Gay/lesbian,\n"
        "     '3'=Bisexual, '4'=Some other way, '5'=Not sure); code '6' ('Don't know what this means')\n"
        "     excluded from the binary contrast (documented below).\n"
        "  2) Ever parental emotional abuse ($H89XX/$H88XX): Never ('1') vs Ever ('2'=Rarely,\n"
        "     '3'=Sometimes, '4'=Most of the time, '5'=Always)."
    )

    results_b: dict[tuple[int, str, str], dict] = {}

    subgroup_specs = [
        (
            "sex_id",
            "Sexual identity (LGB+/questioning vs Heterosexual)",
            "lgbq",
            "Heterosexual",
            "LGB+/questioning",
            INT_LGBQ_COLS,
            "int_lgbq_",
            "int_lgbq_8",
        ),
        (
            "ace_emot",
            "Parental emotional abuse (Ever vs Never)",
            "ace_emot_yes",
            "Never",
            "Ever (Rarely-Always)",
            INT_ACE_COLS,
            "int_ace_",
            "int_ace_8",
        ),
    ]

    for year in [2023, 2025]:
        sub = df[df["year"] == year].copy()
        print("\n" + "#" * 96)
        print(f"PART B — WAVE {year}")
        print("#" * 96)

        for outcome, out_lbl in [
            ("sad_hopeless", "sad_hopeless"),
            ("pmh_high", "pmh_high (poor_mental_health 4-5)"),
        ]:
            m1_n = results_a[(year, outcome)]["M1"]["n"]
            m1_idx = results_a[(year, outcome)]["M1"]["fit"]["data_index"]
            d_m1 = sub.loc[m1_idx]
            n_dk = int((d_m1["sex_identity_cc"] == "6").sum())

            print(f"\n>>> [{year}] OUTCOME: {out_lbl} (M1 CC n={m1_n}; sex_identity code '6' DK n={n_dk})")

            for s_key, s_title, bin_col, lbl0, lbl1, int_cols, int_prefix, int8_col in subgroup_specs:
                cat_f = (
                    f"{outcome} ~ {BASE_RHS_CAT} + {PRIOR_RHS_CC} + "
                    + " + ".join(int_cols)
                )
                cat_c = [outcome] + BASE_COLS_CAT + PRIOR_COLS_CC + [bin_col] + int_cols

                tr_f = (
                    f"{outcome} ~ {BASE_RHS_TREND} + {PRIOR_RHS_CC} + social_media:{bin_col}"
                )
                tr_c = [outcome] + BASE_COLS_TREND + PRIOR_COLS_CC + [bin_col]

                assert_no_forbidden(cat_f, cat_c, outcome)
                assert_no_forbidden(tr_f, tr_c, outcome)

                fit_cat = fit_weighted_cluster_logit(sub, cat_f, cat_c)
                fit_tr = fit_weighted_cluster_logit(sub, tr_f, tr_c)
                assert_full_rank(fit_cat, f"{year} {outcome} {s_key} cat")
                assert_full_rank(fit_tr, f"{year} {outcome} {s_key} trend")
                assert fit_cat["n"] == fit_tr["n"]

                # Exact sample-size asserts
                if s_key == "sex_id":
                    assert fit_cat["n"] + n_dk == m1_n, (
                        f"Expected LGBQ+Het ({fit_cat['n']}) + DK ({n_dk}) == M1 n ({m1_n})"
                    )
                else:
                    assert fit_cat["n"] == m1_n, (
                        f"Expected ACE interaction n ({fit_cat['n']}) == M1 n ({m1_n})"
                    )

                d_used = sub.loc[fit_cat["data_index"]]
                n0 = int((d_used[bin_col] == 0.0).sum())
                n1 = int((d_used[bin_col] == 1.0).sum())
                assert n0 + n1 == fit_cat["n"]

                # Cell counts across SM levels & weighted prevalence at SM=1 and SM=8
                c0_by_sm = {g: int(((d_used[bin_col] == 0.0) & (d_used["sm_grp"] == g)).sum()) for g in SM_GRP_ORDER}
                c1_by_sm = {g: int(((d_used[bin_col] == 1.0) & (d_used["sm_grp"] == g)).sum()) for g in SM_GRP_ORDER}
                _, _, w0_1 = weighted_prev(d_used[(d_used[bin_col] == 0.0) & (d_used["sm_grp"] == "1")], outcome)
                _, _, w0_8 = weighted_prev(d_used[(d_used[bin_col] == 0.0) & (d_used["sm_grp"] == "8")], outcome)
                _, _, w1_1 = weighted_prev(d_used[(d_used[bin_col] == 1.0) & (d_used["sm_grp"] == "1")], outcome)
                _, _, w1_8 = weighted_prev(d_used[(d_used[bin_col] == 1.0) & (d_used["sm_grp"] == "8")], outcome)

                # Block Wald F for 4-df interaction
                F_int, q_int, df_int, p_int = wald_block_f_test(fit_cat, int_prefix)
                assert q_int == 4

                # Stratum-specific SM8 vs 1 ORs & ROR
                or0_sm8 = extract_term_stats(fit_cat, SM8_KEY)
                or1_sm8 = linear_sum_t_test(fit_cat, SM8_KEY, int8_col)
                ror_sm8 = extract_term_stats(fit_cat, int8_col)
                # Mathematical identity self-check: OR1 / OR0 == ROR
                assert abs((or1_sm8["OR"] / or0_sm8["OR"]) - ror_sm8["OR"]) < 1e-12

                # Stratum-specific linear trend ORs (social_media 1-8) & trend ROR
                tr_int_key = f"social_media:{bin_col}"
                or0_tr = extract_term_stats(fit_tr, "social_media")
                or1_tr = linear_sum_t_test(fit_tr, "social_media", tr_int_key)
                ror_tr = extract_term_stats(fit_tr, tr_int_key)
                assert abs((or1_tr["OR"] / or0_tr["OR"]) - ror_tr["OR"]) < 1e-12

                print(f"\n  --- [{year} {outcome}] {s_title} ---")
                print(
                    f"  Sample: n={fit_cat['n']} (clusters={fit_cat['n_clusters']}, "
                    f"strata={fit_cat['n_strata']}, df={df_int})"
                    + (f" [excluded code '6' DK: n={n_dk}]" if s_key == "sex_id" else "")
                )
                print(
                    f"    {lbl0:<21s}: n={n0:5d} | by sm_grp={c0_by_sm} | "
                    f"wgt prev SM1={w0_1:5.2f}%, SM8={w0_8:5.2f}% (diff={w0_8 - w0_1:+5.2f} pp)"
                )
                print(
                    f"    {lbl1:<21s}: n={n1:5d} | by sm_grp={c1_by_sm} | "
                    f"wgt prev SM1={w1_1:5.2f}%, SM8={w1_8:5.2f}% (diff={w1_8 - w1_1:+5.2f} pp)"
                )
                print(
                    f"  Interaction block Wald F (sm_grp x {bin_col}): "
                    f"F({q_int}, {df_int})={F_int:.2f}, p={format_p(p_int)}"
                )
                all_ror_parts = []
                for lvl_lbl, icol in zip(["2-5", "6", "7", "8"], int_cols):
                    ri = extract_term_stats(fit_cat, icol)
                    all_ror_parts.append(
                        f"SM({lvl_lbl}) ROR={ri['OR']:.2f} [{ri['CI_lo']:.2f}, {ri['CI_hi']:.2f}] (p={format_p(ri['p'])})"
                    )
                print("  Interaction terms by SM level: " + "; ".join(all_ror_parts))
                print(
                    f"  SM 8 vs 1 OR ({lbl0:<20s}): OR={or0_sm8['OR']:.2f} "
                    f"[{or0_sm8['CI_lo']:.2f}, {or0_sm8['CI_hi']:.2f}], p={format_p(or0_sm8['p'])}"
                )
                print(
                    f"  SM 8 vs 1 OR ({lbl1:<20s}): OR={or1_sm8['OR']:.2f} "
                    f"[{or1_sm8['CI_lo']:.2f}, {or1_sm8['CI_hi']:.2f}], p={format_p(or1_sm8['p'])}"
                )
                print(
                    f"  SM 8 vs 1 ROR ({lbl1} / {lbl0}): "
                    f"ROR={ror_sm8['OR']:.2f} [{ror_sm8['CI_lo']:.2f}, {ror_sm8['CI_hi']:.2f}], "
                    f"t({ror_sm8['df']})={ror_sm8['t']:.2f}, p={format_p(ror_sm8['p'])}"
                )
                print(
                    f"  Trend OR/lvl ({lbl0:<20s}): OR={or0_tr['OR']:.4f} "
                    f"[{or0_tr['CI_lo']:.4f}, {or0_tr['CI_hi']:.4f}], p={format_p(or0_tr['p'])}"
                )
                print(
                    f"  Trend OR/lvl ({lbl1:<20s}): OR={or1_tr['OR']:.4f} "
                    f"[{or1_tr['CI_lo']:.4f}, {or1_tr['CI_hi']:.4f}], p={format_p(or1_tr['p'])}"
                )
                print(
                    f"  Trend ROR ({lbl1} / {lbl0}): "
                    f"ROR={ror_tr['OR']:.4f} [{ror_tr['CI_lo']:.4f}, {ror_tr['CI_hi']:.4f}], "
                    f"t({ror_tr['df']})={ror_tr['t']:.2f}, p={format_p(ror_tr['p'])}"
                )

                results_b[(year, outcome, s_key)] = {
                    "n": fit_cat["n"],
                    "n_dk": n_dk if s_key == "sex_id" else 0,
                    "n0": n0,
                    "n1": n1,
                    "c0_by_sm": c0_by_sm,
                    "c1_by_sm": c1_by_sm,
                    "w0_1": w0_1,
                    "w0_8": w0_8,
                    "w1_1": w1_1,
                    "w1_8": w1_8,
                    "df": df_int,
                    "F_int": F_int,
                    "q_int": q_int,
                    "p_int": p_int,
                    "or0_sm8": or0_sm8,
                    "or1_sm8": or1_sm8,
                    "ror_sm8": ror_sm8,
                    "or0_tr": or0_tr,
                    "or1_tr": or1_tr,
                    "ror_tr": ror_tr,
                    "lbl0": lbl0,
                    "lbl1": lbl1,
                }

    return results_b


# =============================================================================
# Figure 14: Forest Plot of SM8 vs 1 OR (Extended Adjustment & Subgroups)
# =============================================================================


def make_figure_14_adjusted_subgroups(results_a: dict, results_b: dict) -> Path:
    """Figure 14: Forest plot of SM 8 (>Once/hr) vs 1 (Do not use) OR across Part A & Part B."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.3,
            "axes.titlesize": 10.8,
            "axes.labelsize": 9.8,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    # Row specs: (kind, key, label, is_section_header)
    rows = [
        ("A", "M0", "M0: Full model (analysis.py)"),
        ("A", "M0_M1", "M0 refit on M1 sample"),
        ("A", "M1", "M1: +4 prior confounders (CC)"),
        ("A", "M1_miss", "M1: missing-category (sens.)"),
        ("A", "M2", "M2: M1 + bullied at school (sens.)"),
        ("B", ("sex_id", "or0_sm8"), "Sex. identity: Heterosexual"),
        ("B", ("sex_id", "or1_sm8"), "Sex. identity: LGB+/questioning"),
        ("B", ("ace_emot", "or0_sm8"), "Parental emot. abuse: Never"),
        ("B", ("ace_emot", "or1_sm8"), "Parental emot. abuse: Ever"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(15.4, 8.1), sharey=True)
    y_pos = np.arange(len(rows), dtype=float)
    # Add visual breathing space between Part A (0..4), Part B header, and subgroup pairs
    y_pos[5:] += 1.05
    y_pos[7:] += 0.30

    offset = 0.17
    c23 = "#1f77b4"
    c25 = "#d62728"

    panels = [
        (axes[0], "sad_hopeless", "Sad / Hopeless (>=2 weeks)"),
        (axes[1], "pmh_high", "Poor Mental Health (Most / Always)"),
    ]

    for ax, outcome, panel_title in panels:
        ax.axvline(1.0, color="#444444", linestyle="--", linewidth=1.1, zorder=1)
        # Subtle divider between Part A and Part B, and between the two subgroup dimensions
        ax.axhline(4.65, color="#888888", linestyle="-", linewidth=1.0, zorder=0)
        ax.axhline(7.70, color="#dddddd", linestyle="-", linewidth=0.8, zorder=0)

        # Light shading for Part A vs Part B readability
        ax.axhspan(-1.10, 4.65, color="#f7f9fc", alpha=0.55, zorder=-2)

        for idx, (kind, spec_key, _) in enumerate(rows):
            y = y_pos[idx]
            for yr, dy, col, marker, lbl_yr in [
                (2023, -offset, c23, "o", "2023 (Main)"),
                (2025, +offset, c25, "s", "2025 (Replication)"),
            ]:
                if kind == "A":
                    st = results_a[(yr, outcome)][spec_key]["sm_levels"]["8"]
                else:
                    s_key, stat_field = spec_key
                    st = results_b[(yr, outcome, s_key)][stat_field]

                or_v, lo, hi = st["OR"], st["CI_lo"], st["CI_hi"]
                ax.errorbar(
                    or_v,
                    y + dy,
                    xerr=[[or_v - lo], [hi - or_v]],
                    fmt=marker,
                    color=col,
                    ecolor=col,
                    elinewidth=1.65,
                    capsize=3.0,
                    markersize=5.6 if yr == 2023 else 5.2,
                    label=lbl_yr if idx == 0 else None,
                    zorder=3,
                )
                # Right-aligned numeric summary column on log scale
                txt_x = 5.95
                ax.text(
                    txt_x,
                    y + dy,
                    f"{or_v:.2f} [{lo:.2f}, {hi:.2f}]",
                    va="center",
                    ha="left",
                    fontsize=7.9,
                    color=col,
                    fontweight="bold" if spec_key == "M1" else "normal",
                )

        # Section labels inside panel (clearly separated above first row of each block)
        ax.text(
            0.30,
            -0.78,
            "Part A. Extended adjustment",
            fontsize=8.8,
            fontweight="bold",
            color="#333333",
            va="center",
        )
        ax.text(
            0.30,
            5.15,
            "Part B. Subgroups (based on M1)",
            fontsize=8.8,
            fontweight="bold",
            color="#333333",
            va="center",
        )

        # Header above the right-side OR [CI] annotation column
        ax.text(
            5.95,
            -0.78,
            "OR [95% t-CI]",
            fontsize=8.5,
            fontweight="bold",
            color="#333333",
            va="center",
            ha="left",
        )

        # Subtitle with exact sample sizes
        n23_m0 = results_a[(2023, outcome)]["M0"]["n"]
        n23_m1 = results_a[(2023, outcome)]["M1"]["n"]
        n25_m0 = results_a[(2025, outcome)]["M0"]["n"]
        n25_m1 = results_a[(2025, outcome)]["M1"]["n"]
        ax.set_title(
            f"{panel_title}\n"
            f"2023: M0 n={n23_m0}, M1 n={n23_m1} | 2025: M0 n={n25_m0}, M1 n={n25_m1}",
            fontweight="bold",
            pad=10,
        )

        ax.set_xscale("log")
        ax.set_xlim(0.28, 17.5)
        ax.set_xticks([0.5, 1.0, 2.0, 4.0])
        ax.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_xlabel("Social Media >Once/hr (8) vs Do Not Use (1): Adjusted OR (log scale, 95% t(G-H) CI)")
        ax.grid(axis="x", linestyle=":", alpha=0.5)

    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels([r[2] for r in rows], fontsize=9.2)
    axes[0].set_ylim(-1.15, y_pos[-1] + 0.65)
    axes[0].invert_yaxis()

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.945),
        ncol=2,
        frameon=False,
        fontsize=10.0,
    )

    fig.suptitle(
        "Social Media (>Once/hr vs None) Adjusted Odds Ratios: Extended Prior-Confounder Adjustment & Subgroups (YRBS 2023 & 2025)",
        fontsize=11.8,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.905])
    out_path = FIG_DIR / "14_adjusted_subgroups.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


# =============================================================================
# Compact Summary Printer & Main
# =============================================================================


def print_compact_summary(results_a: dict, results_b: dict) -> None:
    """Print compact summary tables of all key numbers for verification."""
    print("\n" + "=" * 96)
    print("COMPACT SUMMARY: PART A (SM 8 vs 1 OR, BLOCK F p, LINEAR TREND, % CHANGE IN SM8 LOG-OR)")
    print("=" * 96)
    print(
        f"  {'Year':>4s} {'Outcome':<12s} {'Model':<8s} | {'n':>5s} {'df':>2s} | "
        f"{'SM8 OR [95% CI]':<19s} {'p(SM8)':>7s} | {'F(4,df)':>7s} {'p(F)':>7s} | "
        f"{'Trend OR [95% CI]':<21s} {'p(Tr)':>7s} | {'dLogOR':>7s}"
    )
    print("  " + "-" * 116)
    for year in [2023, 2025]:
        for outcome in ["sad_hopeless", "pmh_high"]:
            for mkey in ["M0", "M0_M1", "M1", "M1_miss", "M2"]:
                rec = results_a[(year, outcome)][mkey]
                s8 = rec["sm_levels"]["8"]
                tr = rec["trend"]
                s8_str = f"{s8['OR']:.2f} [{s8['CI_lo']:.2f}, {s8['CI_hi']:.2f}]"
                tr_str = f"{tr['OR']:.3f} [{tr['CI_lo']:.3f}, {tr['CI_hi']:.3f}]"
                d_str = f"{rec['dlog_same']:+6.1f}%" if not np.isnan(rec["dlog_same"]) else "    ref"
                print(
                    f"  {year:4d} {outcome:<12s} {mkey:<8s} | {rec['n']:5d} {rec['df']:2d} | "
                    f"{s8_str:<19s} {format_p(s8['p']):>7s} | {rec['F_sm']:7.2f} {format_p(rec['p_sm']):>7s} | "
                    f"{tr_str:<21s} {format_p(tr['p']):>7s} | {d_str:>7s}"
                )

    print("\n" + "=" * 96)
    print("COMPACT SUMMARY: PART B (INTERACTIONS ON OR SCALE BASED ON M1)")
    print("=" * 96)
    print(
        f"  {'Year':>4s} {'Outcome':<12s} {'Subgrp':<8s} | {'n0/n1':<11s} | "
        f"{'F_int':>5s} {'p_int':>7s} | {'OR0 [CI]':<18s} | {'OR1 [CI]':<18s} | "
        f"{'ROR [CI]':<18s} {'p(ROR)':>7s}"
    )
    print("  " + "-" * 124)
    for year in [2023, 2025]:
        for outcome in ["sad_hopeless", "pmh_high"]:
            for s_key in ["sex_id", "ace_emot"]:
                b = results_b[(year, outcome, s_key)]
                o0 = b["or0_sm8"]
                o1 = b["or1_sm8"]
                rr = b["ror_sm8"]
                s0 = f"{o0['OR']:.2f} [{o0['CI_lo']:.2f},{o0['CI_hi']:.2f}]"
                s1 = f"{o1['OR']:.2f} [{o1['CI_lo']:.2f},{o1['CI_hi']:.2f}]"
                sr = f"{rr['OR']:.2f} [{rr['CI_lo']:.2f},{rr['CI_hi']:.2f}]"
                print(
                    f"  {year:4d} {outcome:<12s} {s_key:<8s} | {b['n0']:4d}/{b['n1']:<5d} | "
                    f"{b['F_int']:5.2f} {format_p(b['p_int']):>7s} | {s0:<18s} | {s1:<18s} | "
                    f"{sr:<18s} {format_p(rr['p']):>7s}"
                )


    bonf_8 = 0.05 / 8.0
    n_surv_8 = sum(1 for b in results_b.values() if b["p_int"] < bonf_8)
    print(
        f"\n  Multiplicity check across 8 block interaction tests (Bonferroni alpha=0.05/8={bonf_8:.5f}; "
        f"plus 8 trend ROR tests = 16 interaction looks): {n_surv_8}/8 block tests < {bonf_8:.5f}."
    )


def main() -> None:
    t0 = time.perf_counter()
    print("CDC YRBS 2023 (MAIN) & 2025 (REPLICATION): EXTENDED ADJUSTMENT & SUBGROUP INTERACTIONS")
    print(
        f"Config: SEED={SEED} | Base coding (analysis.py): sm_grp ref='1', "
        "sleep ref=5.0 (8h), grade ref=1.0 (9th), sex_f (Female vs Male), "
        "cyberbullied (Yes vs No), active_d (0-7 days/wk)."
    )
    df, spec_map = prepare_analysis_dataframe()
    results_a = run_part_a(df, spec_map)
    results_b = run_part_b(df, results_a)
    print_compact_summary(results_a, results_b)

    fig_path = make_figure_14_adjusted_subgroups(results_a, results_b)
    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 96)
    print("DONE — ALL ASSERTS PASSED")
    print("=" * 96)
    print(f"  Figure saved: {fig_path.relative_to(ROOT)}")
    print(f"  Total runtime: {elapsed:.2f} s")


if __name__ == "__main__":
    main()

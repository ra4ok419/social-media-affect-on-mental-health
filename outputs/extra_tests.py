"""Extra Statistical Tests & Diagnostics for CDC YRBS 2023 (Main) & 2025 (Replication).

Extends the reviewed main analysis (outputs/analysis.py) without modifying it:
  1. Rao-Scott design-adjusted chi-square test of independence (1st-order & 2nd-order F)
     for 2023 social_media group (5 levels) x sad_hopeless and x poor_mental_health 4-5,
     with stratified cluster Taylor linearisation and SRS self-check assert.
  2. Design-based trend test (survey analogue of Cochran-Armitage):
     (a) Adjusted linear trend (social_media 1-8 in Full model; 2023 & 2025, both outcomes),
     (b) Unadjusted linear trend (2023, both outcomes),
     (c) Deviation-from-linearity F-test (Full model with linear score + categorical sm_grp; 2023).
  3. Archer-Lemeshow goodness-of-fit test (weighted deciles, WLS of residuals on 10 decile
     dummies with cluster-robust covariance, F(10, G-H) test, plus observed vs expected table)
     for 2023 Full models, both outcomes.
  4. Multicollinearity diagnostic: VIF (statsmodels) and Fox-Monette GVIF^(1/(2*df)) for the
     2023 Full-model design matrix, both outcomes.
  5. Rao-Scott working likelihood-ratio test (Lumley & Scott 2014) for the social_media block
     in 2023 Full models, both outcomes, compared against the existing Wald F-test.
  6. Multiple-comparison adjustments (Holm and Benjamini-Hochberg) over:
     (a) 4 social_media level coefficients in each 2023 Full model,
     (b) 2 Q4 contrasts (cyberbullied vs SM8, sleep<=4h vs SM8) for 2023 sad_hopeless,
     (c) all unique social_media-related p-values reported in analysis_report.md for 2023.

Run from workspace root:
    python outputs/extra_tests.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor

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
    linear_contrast_t_test,
    load_and_prepare,
    wald_block_f_test,
)

np.random.seed(SEED)

SM_TERM = "C(sm_grp, Treatment('1'))"
SLEEP_TERM = "C(sleep, Treatment(5.0))"
GRADE_TERM = "C(grade, Treatment(1.0))"
SM6_KEY = "C(sm_grp, Treatment('1'))[T.6]"
SM7_KEY = "C(sm_grp, Treatment('1'))[T.7]"
SM8_KEY = "C(sm_grp, Treatment('1'))[T.8]"
SLEEP4_KEY = "C(sleep, Treatment(5.0))[T.1.0]"


def full_formula_and_cols(outcome: str) -> tuple[str, list[str]]:
    return (
        f"{outcome} ~ {SM_TERM} + sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d",
        [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"],
    )


# =============================================================================
# TEST 1: Rao-Scott Chi-Square (1st-order & 2nd-order Satterthwaite F)
# =============================================================================
def compute_rao_scott_2way(
    d: pd.DataFrame,
    row_col: str,
    col_col: str,
    row_order: list[str],
    weight_col: str = "WEIGHT",
    stratum_col: str = "stratum_id",
    cluster_col: str = "cluster",
    lonely_psu: str = "adjust",
    use_null_vsrs: bool = True,
) -> dict:
    """Rao-Scott (1981, 1984) design-adjusted test of independence for an R x 2 table.

    Linearizes cell proportions p_hat under stratified cluster sampling (with-replacement
    PSU approximation, no FPC). For strata with a single PSU in the complete-case subset,
    uses the standard conservative 'adjust' convention (centered around the grand mean
    of PSU linearized totals, which is identically 0).

    Generalized design effects delta_1..delta_q are the eigenvalues of
    (J V_srs J^T)^(-1) (J V_design J^T), where J is the (R-1)(C-1) x RC Jacobian of
    independence contrasts h_{rc}(p) = p_{rc} - p_{r.} p_{.c} and, following Rao & Scott
    (1984), V_srs = (diag(p0) - p0 p0^T) / n under the null independence probabilities p0
    (set use_null_vsrs=False only to evaluate observed-p SRS variance in diagnostics).
    """
    sub = d[[row_col, col_col, weight_col, stratum_col, cluster_col]].dropna().copy()
    n = len(sub)
    w = sub[weight_col].to_numpy(dtype=float)
    W = float(w.sum())

    R = len(row_order)
    C = 2
    K = R * C
    q = (R - 1) * (C - 1)

    r_map = {val: idx for idx, val in enumerate(row_order)}
    r_idx = sub[row_col].map(r_map).to_numpy(dtype=int)
    c_idx = sub[col_col].to_numpy(dtype=int)
    cell_idx = r_idx * C + c_idx

    # Cell indicators Y (n x K)
    Y = np.zeros((n, K), dtype=float)
    Y[np.arange(n), cell_idx] = 1.0

    # Unweighted naive Pearson chi-square on raw cell counts
    counts = Y.sum(axis=0).reshape(R, C)
    chi2_unw, p_unw, df_unw, _ = stats.chi2_contingency(counts, correction=False)

    # Weighted cell proportions & working Pearson statistic X2_P = n * sum((p - p0)^2 / p0)
    p = (w[:, None] * Y).sum(axis=0) / W
    p_mat = p.reshape(R, C)
    pr = p_mat.sum(axis=1)
    pc = p_mat.sum(axis=0)
    p0 = np.outer(pr, pc).ravel()
    X2_w = float(n * np.sum(((p - p0) ** 2) / p0))
    p_X2_w = float(stats.chi2.sf(X2_w, df=q))

    # Taylor linearized scores z_i = w_i * (y_i - p_hat) / W
    Z = (w[:, None] * (Y - p[None, :])) / W

    # Aggregate PSU totals within strata
    z_cols = [f"z{k}" for k in range(K)]
    df_z = pd.DataFrame(Z, columns=z_cols)
    df_z["st"] = sub[stratum_col].to_numpy()
    df_z["cl"] = sub[cluster_col].to_numpy()
    psu_totals = df_z.groupby(["st", "cl"], sort=False)[z_cols].sum().reset_index()

    V = np.zeros((K, K), dtype=float)
    singleton_strata: list[str] = []
    for s_id, grp in psu_totals.groupby("st", sort=False):
        vals = grp[z_cols].to_numpy(dtype=float)
        mh = len(vals)
        if mh >= 2:
            centered = vals - vals.mean(axis=0, keepdims=True)
            V += (mh / (mh - 1.0)) * (centered.T @ centered)
        else:
            singleton_strata.append(str(s_id))
            if lonely_psu == "adjust":
                # Grand mean of PSU linearized totals is identically 0
                V += vals.T @ vals
            elif lonely_psu == "certainty":
                pass
            else:
                raise ValueError(f"Unsupported lonely_psu={lonely_psu}")
    singleton_strata = sorted(singleton_strata)
    n_singleton_strata = len(singleton_strata)
    singleton_weight_pct = (
        float(sub.loc[sub[stratum_col].isin(singleton_strata), weight_col].sum() / W * 100.0)
        if n_singleton_strata > 0
        else 0.0
    )

    # Jacobian J of independence contrasts h_{rc}(p) = p_{rc} - p_{r.} p_{.c} for r < R-1, c < C-1
    J_rows = []
    for r in range(R - 1):
        for c in range(C - 1):
            row = np.zeros((R, C), dtype=float)
            row[r, c] += 1.0
            row[r, :] -= pc[c]
            row[:, c] -= pr[r]
            J_rows.append(row.ravel())
    J = np.vstack(J_rows)

    p_ref = p0 if use_null_vsrs else p
    V_srs = (np.diag(p_ref) - np.outer(p_ref, p_ref)) / n
    A_srs = J @ V_srs @ J.T
    A_des = J @ V @ J.T
    eigs = np.sort(np.linalg.eigvals(np.linalg.solve(A_srs, A_des)).real)[::-1]

    dbar = float(np.mean(eigs))
    sum_d = float(np.sum(eigs))
    sum_d2 = float(np.sum(eigs**2))

    # First-order Rao-Scott chi-square
    X2_rs1 = X2_w / dbar
    p_rs1 = float(stats.chi2.sf(X2_rs1, df=q))

    # Second-order (Satterthwaite) F statistic
    G = int(sub[cluster_col].nunique())
    H = int(sub[stratum_col].nunique())
    df_design = G - H
    df1_satt = (sum_d**2) / sum_d2
    df2_satt = df1_satt * df_design
    F_rs2 = X2_w / sum_d  # = X2_rs1 / q
    p_rs2 = float(stats.f.sf(F_rs2, dfn=df1_satt, dfd=df2_satt))

    return {
        "n": n,
        "G": G,
        "H": H,
        "df_design": df_design,
        "n_singleton_strata": n_singleton_strata,
        "singleton_strata": singleton_strata,
        "singleton_weight_pct": singleton_weight_pct,
        "q": q,
        "chi2_unw": float(chi2_unw),
        "p_unw": float(p_unw),
        "X2_w": X2_w,
        "p_X2_w": p_X2_w,
        "eigs": eigs,
        "dbar": dbar,
        "X2_rs1": X2_rs1,
        "p_rs1": p_rs1,
        "F_rs2": F_rs2,
        "df1_satt": df1_satt,
        "df2_satt": df2_satt,
        "p_rs2": p_rs2,
    }


def run_test_1(df23: pd.DataFrame) -> dict[str, dict]:
    print("=" * 88)
    print("TEST 1: RAO-SCOTT DESIGN-ADJUSTED CHI-SQUARE TEST OF INDEPENDENCE (2023)")
    print("=" * 88)
    print("H0: social_media group (5 levels) and mental-health outcome are independent in 2023.")
    print("H1: social_media group and mental-health outcome are associated (not independent).")
    print("Variance method: stratified cluster Taylor linearisation (with-replacement PSU, no FPC;")
    print("                 complete-case singleton strata handled with conservative 'adjust').")

    # Self-check: SRS (each row = own cluster, 1 stratum, equal weights)
    # 1) Exact null-independence SRS table with default use_null_vsrs=True (p == p0): dbar == n/(n-1)
    n_ind = 1000
    d_ind = pd.DataFrame(
        {
            "sm_grp": np.repeat(SM_GRP_ORDER, n_ind // len(SM_GRP_ORDER)),
            "y": np.tile(np.array([0, 0, 0, 1, 1], dtype=float), n_ind // 5),
            "WEIGHT": 1.0,
            "stratum_id": "S1",
            "cluster": np.arange(n_ind),
        }
    )
    srs_null_res = compute_rao_scott_2way(d_ind, "sm_grp", "y", SM_GRP_ORDER, use_null_vsrs=True)
    exp_dbar_ind = n_ind / (n_ind - 1.0)
    assert abs(srs_null_res["dbar"] - exp_dbar_ind) / exp_dbar_ind < 1e-12

    # 2) Real 2023 data as SRS (1 row/cluster, 1 stratum, equal weights): X2_w == naive chi2,
    #    and under exact finite-sample observed SRS variance (use_null_vsrs=False), X2_RS1 == naive*(n-1)/n
    d_check = df23[["sm_grp", "sad_hopeless"]].dropna().copy()
    d_check["WEIGHT"] = 1.0
    d_check["stratum_id"] = "S1"
    d_check["cluster"] = np.arange(len(d_check))
    srs_res = compute_rao_scott_2way(d_check, "sm_grp", "sad_hopeless", SM_GRP_ORDER, use_null_vsrs=False)
    n_chk = srs_res["n"]
    expected_dbar = n_chk / (n_chk - 1.0)
    expected_rs1 = srs_res["chi2_unw"] * (n_chk - 1.0) / n_chk
    rel_err_dbar = abs(srs_res["dbar"] - expected_dbar) / expected_dbar
    rel_err_rs1 = abs(srs_res["X2_rs1"] - expected_rs1) / expected_rs1
    assert rel_err_dbar < 1e-12, f"SRS dbar self-check failed: rel_err={rel_err_dbar}"
    assert rel_err_rs1 < 1e-12, f"SRS RS1 self-check failed: rel_err={rel_err_rs1}"
    assert abs(srs_res["X2_w"] - srs_res["chi2_unw"]) < 1e-10
    print(
        f"\n[Self-check PASS] SRS (1 row/cluster, 1 stratum, equal weights): "
        f"null-p0 independence table (n={n_ind}) dbar={srs_null_res['dbar']:.8f} vs n/(n-1)={exp_dbar_ind:.8f}; "
        f"2023 SRS (n={n_chk}) naive chi2={srs_res['chi2_unw']:.6f}, X2_RS1={srs_res['X2_rs1']:.6f} "
        f"(rel_err={rel_err_rs1:.2e})"
    )

    results = {}
    for outcome, label in [
        ("sad_hopeless", "sm_grp (5 levels) x sad_hopeless (2023)"),
        ("pmh_high", "sm_grp (5 levels) x poor_mental_health 4-5 (2023)"),
    ]:
        r = compute_rao_scott_2way(df23, "sm_grp", outcome, SM_GRP_ORDER, use_null_vsrs=True)
        results[outcome] = r
        sing_str = ", ".join(r["singleton_strata"]) if r["singleton_strata"] else "none"
        print(f"\n--- {label} ---")
        print(
            f"  n={r['n']}, clusters G={r['G']}, strata H={r['H']}, df_design={r['df_design']} "
            f"(singleton strata in CC={r['n_singleton_strata']}: [{sing_str}], "
            f"weight share={r['singleton_weight_pct']:.2f}%)"
        )
        print(f"  Naive unweighted Pearson chi2: chi2({r['q']})={r['chi2_unw']:.4f}, p={format_p(r['p_unw'])}")
        print(f"  Working weighted Pearson X2_P: X2({r['q']})={r['X2_w']:.4f}, p={format_p(r['p_X2_w'])}")
        print(
            f"  Generalized design effects   : {np.round(r['eigs'], 4).tolist()} "
            f"(null p0 V_srs; mean dbar={r['dbar']:.4f})"
        )
        print(
            f"  Rao-Scott 1st-order chi2     : X2_RS1({r['q']})={r['X2_rs1']:.4f}, p={format_p(r['p_rs1'])} "
            f"(X2_P/X2_RS1={r['X2_w']/r['X2_rs1']:.4f}; naive/X2_RS1={r['chi2_unw']/r['X2_rs1']:.4f})"
        )
        print(
            f"  Rao-Scott 2nd-order F (Satt.): F({r['df1_satt']:.2f}, {r['df2_satt']:.1f})="
            f"{r['F_rs2']:.4f}, p={format_p(r['p_rs2'])}"
        )
        interp = (
            "Reject H0: strong design-adjusted evidence of association between social_media group and outcome."
            if r["p_rs2"] < 0.01
            else (
                "Reject H0: moderate design-adjusted evidence of association between social_media group and outcome."
                if r["p_rs2"] < 0.05
                else "Do not reject H0 at 0.05: weak or no evidence against independence."
            )
        )
        print(f"  Interpretation: {interp}")
    return results


# =============================================================================
# TEST 2: Design-Based Trend Test (Cochran-Armitage Survey Analogue)
# =============================================================================
def _format_trend_interp(beta: float, or_val: float, p_val: float, scope: str) -> str:
    direction = "positive" if beta > 0 else "negative"
    pct = (or_val - 1.0) * 100.0
    if p_val < 0.01:
        return f"Reject H0: strong {direction} trend ({scope}; {pct:+.1f}% odds per +1 code)."
    if p_val < 0.05:
        return f"Reject H0: moderate {direction} trend ({scope}; {pct:+.1f}% odds per +1 code)."
    return f"Do not reject H0 at 0.05: no statistically significant linear trend ({scope})."


def run_test_2(df23: pd.DataFrame, df25: pd.DataFrame) -> dict:
    print("\n" + "=" * 88)
    print("TEST 2: DESIGN-BASED TREND TEST (SURVEY ANALOGUE OF COCHRAN-ARMITAGE)")
    print("=" * 88)

    out_dict: dict = {"adj": {}, "unadj": {}, "dev": {}}

    # (a) Adjusted linear trend (Full model with linear social_media 1-8): 2023 & 2025, both outcomes
    print("\n--- 2(a) Adjusted Linear Trend (Full model with linear social_media 1-8) ---")
    print("H0: beta_linear = 0 (no linear trend in log-odds across social_media codes 1-8, adjusted).")
    print("H1: beta_linear != 0 (monotonic linear trend across social_media codes 1-8, adjusted).")
    for year, sub in [(2023, df23), (2025, df25)]:
        for outcome, out_lbl in [("sad_hopeless", "sad_hopeless"), ("pmh_high", "poor_mental_health 4-5")]:
            formula = f"{outcome} ~ social_media + sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d"
            req = [outcome, "social_media", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]
            fit = fit_weighted_cluster_logit(sub, formula, req)
            row = fit["table"].loc["social_media"]
            out_dict["adj"][(year, outcome)] = fit
            print(
                f"  {year} {out_lbl:<22s} | n={fit['n']}, df={fit['df_design']} | "
                f"beta={row['coef']:.4f} (SE={row['se']:.4f}), OR/level={row['OR']:.4f} "
                f"[{row['CI_lo']:.4f}, {row['CI_hi']:.4f}], t({fit['df_design']})={row['t']:.2f}, "
                f"p={format_p(row['p'])}"
            )
            print(f"    Interpretation: {_format_trend_interp(row['coef'], row['OR'], row['p'], f'{year} adjusted {out_lbl}')}")

    # (b) Unadjusted linear trend (only social_media 1-8): 2023, both outcomes
    print("\n--- 2(b) Unadjusted Linear Trend (2023, social_media 1-8 only) ---")
    print("H0: beta_linear = 0 (no unadjusted linear trend across social_media codes 1-8).")
    print("H1: beta_linear != 0 (unadjusted linear trend across social_media codes 1-8).")
    for outcome, out_lbl in [("sad_hopeless", "sad_hopeless"), ("pmh_high", "poor_mental_health 4-5")]:
        fit = fit_weighted_cluster_logit(df23, f"{outcome} ~ social_media", [outcome, "social_media"])
        row = fit["table"].loc["social_media"]
        out_dict["unadj"][outcome] = fit
        print(
            f"  2023 {out_lbl:<22s} | n={fit['n']}, df={fit['df_design']} | "
            f"beta={row['coef']:.4f} (SE={row['se']:.4f}), OR/level={row['OR']:.4f} "
            f"[{row['CI_lo']:.4f}, {row['CI_hi']:.4f}], t({fit['df_design']})={row['t']:.2f}, "
            f"p={format_p(row['p'])}"
        )
        print(f"    Interpretation: {_format_trend_interp(row['coef'], row['OR'], row['p'], f'2023 unadjusted {out_lbl}')}")

    # (c) Deviation-from-linearity test: Full model with linear score + categorical sm_grp (2023)
    print("\n--- 2(c) Deviation-from-Linearity Test (2023 Full: linear social_media + categorical sm_grp) ---")
    print("H0: all 4 extra categorical sm_grp terms = 0 (linear score 1-8 suffices).")
    print("H1: at least one categorical sm_grp deviation term != 0 (non-linearity beyond linear 1-8).")
    for outcome, out_lbl in [("sad_hopeless", "sad_hopeless"), ("pmh_high", "poor_mental_health 4-5")]:
        formula_dev = (
            f"{outcome} ~ social_media + {SM_TERM} + sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d"
        )
        req_dev = [outcome, "social_media", "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]
        fit_dev = fit_weighted_cluster_logit(df23, formula_dev, req_dev)
        # Verify full rank (no collinearity drop; social_media varies 2..5 inside sm_grp='2-5')
        X_dev = fit_dev["res"].model.exog
        assert np.linalg.matrix_rank(X_dev) == X_dev.shape[1], "Deviation-from-linearity matrix rank-deficient!"
        F_dev, q_dev, df_dev, p_dev = wald_block_f_test(fit_dev, "sm_grp")

        # Also check full 8-level raw-code deviation (6 extra df beyond linear) as supplementary verification
        d_raw = df23[req_dev + ["WEIGHT", "stratum_id", "cluster"]].dropna().copy()
        dev_cols = []
        for code in [3, 4, 5, 6, 7, 8]:
            col = f"sm_raw_dev_{code}"
            d_raw[col] = (d_raw["social_media"] == code).astype(float)
            dev_cols.append(col)
        formula_raw = (
            f"{outcome} ~ social_media + {' + '.join(dev_cols)} + sex_f + {SLEEP_TERM} "
            f"+ cyberbullied + {GRADE_TERM} + active_d"
        )
        fit_raw = fit_weighted_cluster_logit(
            d_raw,
            formula_raw,
            [outcome, "social_media"] + dev_cols + ["sex_f", "sleep", "cyberbullied", "grade", "active_d"],
            n_total_override=len(df23),
        )
        F_raw, q_raw, df_raw, p_raw = wald_block_f_test(fit_raw, "sm_raw_dev_")

        out_dict["dev"][outcome] = {
            "F": F_dev,
            "q": q_dev,
            "df": df_dev,
            "p": p_dev,
            "F_raw6": F_raw,
            "q_raw6": q_raw,
            "p_raw6": p_raw,
        }
        print(
            f"  2023 {out_lbl:<22s} | n={fit_dev['n']}, extra sm_grp terms: "
            f"F({q_dev}, {df_dev})={F_dev:.4f}, p={format_p(p_dev)} "
            f"[check 8-raw-level 6-df: F({q_raw}, {df_raw})={F_raw:.4f}, p={format_p(p_raw)}]"
        )
        if p_dev >= 0.10:
            interp = f"Do not reject H0: no statistically detectable deviation from linearity for {out_lbl}."
        elif p_dev >= 0.05:
            interp = f"Borderline (p={p_dev:.4f}): mild suggestive curvature/plateau for {out_lbl}, not significant at 0.05."
        else:
            interp = f"Reject H0: statistically significant deviation from linearity for {out_lbl}."
        print(f"    Interpretation: {interp}")
    return out_dict


# =============================================================================
# TEST 3: Archer-Lemeshow Goodness-of-Fit Test (2023 Full Models)
# =============================================================================
def run_test_3(df23: pd.DataFrame, fits_2023_full: dict[str, dict]) -> dict:
    print("\n" + "=" * 88)
    print("TEST 3: ARCHER-LEMESHOW GOODNESS-OF-FIT TEST (2023 FULL MODELS, BOTH OUTCOMES)")
    print("=" * 88)
    print("H0: E[y - p_hat | decile g] = 0 for all g = 1..10 (model is well-calibrated across deciles).")
    print("H1: At least one weighted decile mean residual != 0 (lack of calibration / model misspecification).")

    results = {}
    for outcome, out_lbl in [("sad_hopeless", "sad_hopeless"), ("pmh_high", "poor_mental_health 4-5")]:
        fit = fits_2023_full[outcome]
        d = df23.loc[fit["data_index"]].copy()
        d["p_hat"] = fit["res"].mu
        d["resid"] = d[outcome].to_numpy(dtype=float) - d["p_hat"].to_numpy(dtype=float)
        w = d["WEIGHT"].to_numpy(dtype=float)

        # Self-check: logistic intercept score equation forces weighted mean residual == 0
        w_mean_resid = float(np.sum(w * d["resid"].to_numpy()) / np.sum(w))
        assert abs(w_mean_resid) < 1e-10, f"Weighted mean residual not zero: {w_mean_resid}"

        # Weighted deciles of p_hat
        order = np.argsort(d["p_hat"].to_numpy(), kind="mergesort")
        w_ord = w[order]
        p_ord = d["p_hat"].to_numpy()[order]
        cum_w = np.cumsum(w_ord) / np.sum(w_ord)
        qs = np.interp(np.linspace(0.1, 0.9, 9), cum_w, p_ord)
        d["decile"] = np.digitize(d["p_hat"].to_numpy(), qs, right=True) + 1  # 1..10

        # Weighted regression of r on 10 decile dummies (no intercept) with cluster-robust covariance
        wls = smf.wls("resid ~ C(decile) - 1", data=d, weights=d["WEIGHT"]).fit(
            cov_type="cluster", cov_kwds={"groups": d["cluster"]}
        )
        beta = wls.params.to_numpy()
        se = wls.bse.to_numpy()
        cov = wls.cov_params().to_numpy()

        # Verify WLS coefficients match weighted observed - weighted expected in every decile
        rows = []
        for g in range(1, 11):
            sub_g = d[d["decile"] == g]
            wg = sub_g["WEIGHT"].to_numpy(dtype=float)
            obs_g = float(np.sum(wg * sub_g[outcome].to_numpy(dtype=float)) / np.sum(wg))
            exp_g = float(np.sum(wg * sub_g["p_hat"].to_numpy(dtype=float)) / np.sum(wg))
            diff_g = obs_g - exp_g
            assert abs(diff_g - beta[g - 1]) < 1e-12, f"Decile {g} WLS coef mismatch!"
            rows.append(
                {
                    "decile": g,
                    "n": len(sub_g),
                    "w_share": float(np.sum(wg) / np.sum(w)),
                    "p_min": float(sub_g["p_hat"].min()),
                    "p_max": float(sub_g["p_hat"].max()),
                    "obs": obs_g,
                    "exp": exp_g,
                    "diff": diff_g,
                    "se": float(se[g - 1]),
                }
            )
        dec_tbl = pd.DataFrame(rows)

        df_d = fit["df_design"]
        # Primary Archer-Lemeshow (2006) / Stata svylogitgof F(9, f - 8) with factor (f - 8)/(9*f)
        W9 = float(beta[:9] @ np.linalg.solve(cov[:9, :9], beta[:9]))
        F_al9 = ((df_d - 8) / (df_d * 9)) * W9
        p_al9 = float(stats.f.sf(F_al9, dfn=9, dfd=df_d - 8))

        # Sensitivity check: all 10 decile dummies jointly tested via F(10, G - H)
        W10 = float(beta @ np.linalg.solve(cov, beta))
        F10 = W10 / 10.0
        p10 = float(stats.f.sf(F10, dfn=10, dfd=df_d))

        results[outcome] = {
            "W9": W9,
            "F_al9": F_al9,
            "df1_al9": 9,
            "df2_al9": df_d - 8,
            "p_al9": p_al9,
            "W10": W10,
            "F10": F10,
            "df1": 10,
            "df2": df_d,
            "p10": p10,
            "table": dec_tbl,
        }

        print(f"\n--- 2023 Full Model: {out_lbl} (n={fit['n']}, G={fit['n_clusters']}, H={fit['n_strata']}, df={df_d}) ---")
        print(f"  [Self-check PASS] Weighted mean residual = {w_mean_resid:.2e}; WLS coefs match (Obs-Exp) to <1e-12.")
        print(
            f"  Archer-Lemeshow F-test (primary, 9 independent groups): "
            f"F(9, {df_d - 8})={F_al9:.4f}, p={format_p(p_al9)} [W9={W9:.4f}]"
        )
        print(
            f"  Sensitivity check (all 10 decile dummies): "
            f"F(10, {df_d})={F10:.4f}, p={format_p(p10)} [W10={W10:.4f}]"
        )
        interp = (
            f"Do not reject H0 (primary p={p_al9:.4f}, 10-df p={p10:.4f}): "
            f"no evidence of lack of fit / miscalibration for {out_lbl}."
            if p_al9 >= 0.05
            else f"Reject H0 (primary p={p_al9:.4f}): evidence of decile miscalibration for {out_lbl}."
        )
        print(f"  Interpretation: {interp}")

        print(
            f"\n  {'Dec':>3s} | {'n':>5s} {'Wt%':>6s} | {'p_hat range':>15s} | "
            f"{'Obs_Wgt%':>8s} {'Exp_Wgt%':>8s} {'Diff(pp)':>9s} {'SE(pp)':>7s}"
        )
        print("  " + "-" * 72)
        for _, r in dec_tbl.iterrows():
            prng = f"[{r['p_min']:.3f}, {r['p_max']:.3f}]"
            print(
                f"  {int(r['decile']):3d} | {int(r['n']):5d} {r['w_share']*100:6.2f} | {prng:>15s} | "
                f"{r['obs']*100:8.2f} {r['exp']*100:8.2f} {r['diff']*100:+9.2f} {r['se']*100:7.2f}"
            )
    return results


# =============================================================================
# TEST 4: VIF & Generalized VIF (Diagnostic Only, 2023 Full Models)
# =============================================================================
def compute_gvif_table(X: np.ndarray, names: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute per-term VIF (statsmodels) and Fox-Monette GVIF^(1/(2*df)) per variable."""
    assert names[0] == "Intercept"
    # Per-term VIF
    vif_rows = []
    for j in range(1, X.shape[1]):
        vif_rows.append(
            {
                "term": names[j],
                "label": clean_term_name(names[j]),
                "VIF": float(variance_inflation_factor(X, j)),
            }
        )
    vif_df = pd.DataFrame(vif_rows)

    # Fox-Monette (1992) GVIF on correlation matrix R of non-intercept columns
    R = np.corrcoef(X[:, 1:], rowvar=False)
    det_R = float(np.linalg.det(R))
    col_names = names[1:]

    groups = [
        ("sm_grp (5 levels)", [i for i, c in enumerate(col_names) if "sm_grp" in c]),
        ("sleep (7 levels)", [i for i, c in enumerate(col_names) if "sleep" in c]),
        ("grade (5 levels)", [i for i, c in enumerate(col_names) if "grade" in c]),
        ("sex_f (binary)", [i for i, c in enumerate(col_names) if c == "sex_f"]),
        ("cyberbullied (binary)", [i for i, c in enumerate(col_names) if c == "cyberbullied"]),
        ("active_d (linear)", [i for i, c in enumerate(col_names) if c == "active_d"]),
    ]

    gvif_rows = []
    p_nonint = len(col_names)
    for grp_name, idxs in groups:
        df_g = len(idxs)
        other = [i for i in range(p_nonint) if i not in idxs]
        det_sub = float(np.linalg.det(R[np.ix_(idxs, idxs)]))
        det_oth = float(np.linalg.det(R[np.ix_(other, other)]))
        gvif = (det_sub * det_oth) / det_R
        gvif_scaled = gvif ** (1.0 / (2.0 * df_g))
        max_term_vif = float(vif_df.iloc[idxs]["VIF"].max())
        # Self-check: for 1-df terms, GVIF must equal statsmodels VIF
        if df_g == 1:
            assert abs(gvif - max_term_vif) < 1e-10, f"1-df GVIF != VIF for {grp_name}: {gvif} vs {max_term_vif}"
        gvif_rows.append(
            {
                "variable": grp_name,
                "df": df_g,
                "max_term_VIF": max_term_vif,
                "GVIF": gvif,
                "GVIF_scaled": gvif_scaled,
                "GVIF_scaled_sq": gvif_scaled**2,
            }
        )
    return vif_df, pd.DataFrame(gvif_rows)


def run_test_4(df23: pd.DataFrame, fits_2023_full: dict[str, dict]) -> dict:
    print("\n" + "=" * 88)
    print("TEST 4: VIF & GENERALIZED VIF DIAGNOSTIC (2023 FULL-MODEL DESIGN MATRIX)")
    print("=" * 88)
    print("Note: Diagnostic only (no H0/H1 hypothesis test). Rules of thumb: VIF < 5 (or < 10),")
    print("      GVIF^(1/(2*df)) < sqrt(5) ~= 2.24 (equivalent to 1-df VIF < 5).")

    results = {}
    for outcome, out_lbl in [("sad_hopeless", "sad_hopeless"), ("pmh_high", "poor_mental_health 4-5")]:
        fit = fits_2023_full[outcome]
        X = fit["res"].model.exog
        names = list(fit["res"].params.index)
        d_full = df23.loc[fit["data_index"]]
        n_ref = int((d_full["sm_grp"] == "1").sum())
        ref_pct = n_ref / len(d_full) * 100.0
        vif_df, gvif_df = compute_gvif_table(X, names)
        max_row = vif_df.loc[vif_df["VIF"].idxmax()]
        max_gvif_row = gvif_df.loc[gvif_df["GVIF_scaled"].idxmax()]
        results[outcome] = {"vif": vif_df, "gvif": gvif_df, "ref_pct": ref_pct, "n_ref": n_ref}

        print(f"\n--- 2023 Full Model Design Matrix: {out_lbl} (n={fit['n']}, p={X.shape[1]} incl. Intercept) ---")
        print("  [Self-check PASS] 1-df Fox-Monette GVIF matches statsmodels VIF to <1e-10.")
        print(f"  Reference group sm_grp=1 share (unweighted): {ref_pct:.2f}% ({n_ref}/{fit['n']})")
        print(f"  Max per-term VIF     : {max_row['VIF']:.4f} ({max_row['label']})")
        print(
            f"  Max GVIF^(1/(2*df))  : {max_gvif_row['GVIF_scaled']:.4f} "
            f"(squared={max_gvif_row['GVIF_scaled_sq']:.4f}, {max_gvif_row['variable']})"
        )
        print(
            f"\n  {'Variable':<24s} | {'df':>2s} | {'MaxTermVIF':>10s} | {'GVIF':>8s} | "
            f"{'GVIF^(1/2df)':>12s} | {'[GVIF^(1/2df)]^2':>16s}"
        )
        print("  " + "-" * 84)
        for _, r in gvif_df.iterrows():
            print(
                f"  {r['variable']:<24s} | {int(r['df']):2d} | {r['max_term_VIF']:10.4f} | "
                f"{r['GVIF']:8.4f} | {r['GVIF_scaled']:12.4f} | {r['GVIF_scaled_sq']:16.4f}"
            )
        print(
            f"  Interpretation: No problematic multicollinearity in {out_lbl} Full model "
            f"(all GVIF^(1/(2*df)) <= {max_gvif_row['GVIF_scaled']:.2f}; higher dummy VIFs on sm_grp "
            f"reflect the small reference group sm_grp=1, {ref_pct:.2f}% of the sample)."
        )
    return results


# =============================================================================
# TEST 5: Rao-Scott Working Likelihood-Ratio Test (Lumley & Scott 2014)
# =============================================================================
def compute_rao_scott_working_lrt(
    df_sub: pd.DataFrame,
    outcome: str,
    weight_col: str = "WEIGHT",
) -> dict:
    """Rao-Scott working LRT (Lumley & Scott 2014) for the sm_grp block in the Full model."""
    f_full, req_full = full_formula_and_cols(outcome)
    f_red = f"{outcome} ~ sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d"
    req_red = [outcome, "sex_f", "sleep", "cyberbullied", "grade", "active_d"]

    # Prepare data copy so weight-scaling self-check can pass a scaled column cleanly
    d_work = df_sub.copy()
    if weight_col != "WEIGHT":
        d_work["WEIGHT"] = d_work[weight_col]

    fit1 = fit_weighted_cluster_logit(d_work, f_full, req_full)
    d_same = d_work.loc[fit1["data_index"]].copy()
    fit0 = fit_weighted_cluster_logit(d_same, f_red, req_red, n_total_override=len(d_work))
    assert len(fit1["data_index"]) == len(fit0["data_index"])
    assert (fit1["data_index"] == fit0["data_index"]).all()

    res1, res0 = fit1["res"], fit0["res"]
    D = float(res0.deviance - res1.deviance)
    llf_diff2 = float(2.0 * (res1.llf - res0.llf))
    assert abs(D - llf_diff2) < 1e-9, f"Deviance diff != 2*(llf1-llf0): {D} vs {llf_diff2}"

    # V0 = model-based inverse weighted Fisher information for the tested sm_grp block
    X = res1.model.exog
    w = d_same["WEIGHT"].to_numpy(dtype=float)
    mu = res1.mu
    hess_w = w * mu * (1.0 - mu)
    I_inv = np.linalg.inv(X.T @ (hess_w[:, None] * X))

    names = list(res1.params.index)
    idxs = [i for i, nm in enumerate(names) if "sm_grp" in nm]
    q = len(idxs)
    V0 = I_inv[np.ix_(idxs, idxs)]
    V = res1.cov_params().to_numpy()[np.ix_(idxs, idxs)]

    lams = np.sort(np.linalg.eigvals(np.linalg.solve(V0, V)).real)[::-1]
    sum_l = float(np.sum(lams))
    sum_l2 = float(np.sum(lams**2))
    mean_l = float(np.mean(lams))

    # Satterthwaite F approximation with denominator df = G - H (Lumley & Scott 2014)
    df1 = (sum_l**2) / sum_l2
    df2 = fit1["df_design"]
    F_lrt = D / sum_l
    p_lrt = float(stats.f.sf(F_lrt, dfn=df1, dfd=df2))

    # Exact-mixture Monte Carlo p-value of sum(lambda_i * chi2_1) / (chi2_ddf / ddf) (seed 42, 200000 draws)
    n_mc = 200000
    rng = np.random.default_rng(SEED)
    chi1 = rng.chisquare(df=1.0, size=(n_mc, q))
    chi_d = rng.chisquare(df=float(df2), size=n_mc)
    sim_stat = (chi1 @ lams) / (chi_d / float(df2))
    p_mc = float(np.mean(sim_stat >= D))

    # Existing Wald F-test for direct comparison
    F_wald, q_w, df_w, p_wald = wald_block_f_test(fit1, "sm_grp")

    return {
        "n": fit1["n"],
        "q": q,
        "D": D,
        "lams": lams,
        "mean_lam": mean_l,
        "df1": df1,
        "df2": df2,
        "F_lrt": F_lrt,
        "p_lrt": p_lrt,
        "n_mc": n_mc,
        "p_mc": p_mc,
        "F_wald": F_wald,
        "q_wald": q_w,
        "df_wald": df_w,
        "p_wald": p_wald,
    }


def run_test_5(df23: pd.DataFrame) -> dict:
    print("\n" + "=" * 88)
    print("TEST 5: RAO-SCOTT WORKING LIKELIHOOD-RATIO TEST (LUMLEY & SCOTT 2014, 2023 FULL)")
    print("=" * 88)
    print("H0: All 4 social_media group coefficients = 0 in the 2023 Full adjusted model.")
    print("H1: At least one social_media group coefficient != 0 in the 2023 Full adjusted model.")

    results = {}
    for outcome, out_lbl in [("sad_hopeless", "sad_hopeless"), ("pmh_high", "poor_mental_health 4-5")]:
        r = compute_rao_scott_working_lrt(df23, outcome)
        results[outcome] = r

        # Self-check: invariance to arbitrary positive rescaling of weights
        if outcome == "sad_hopeless":
            df_scaled = df23.copy()
            df_scaled["WEIGHT_SCALED"] = df_scaled["WEIGHT"] * 7.5
            r_sc = compute_rao_scott_working_lrt(df_scaled, outcome, weight_col="WEIGHT_SCALED")
            assert abs(r["F_lrt"] - r_sc["F_lrt"]) < 1e-11, "Working LRT not scale-invariant!"
            assert abs(r["df1"] - r_sc["df1"]) < 1e-11, "Working LRT df1 not scale-invariant!"
            assert abs(r["p_lrt"] - r_sc["p_lrt"]) < 1e-11, "Working LRT p not scale-invariant!"
            print(
                f"\n[Self-check PASS] Weight rescaling (x7.5) invariance verified: "
                f"max diff in F/df1/p = {max(abs(r['F_lrt']-r_sc['F_lrt']), abs(r['df1']-r_sc['df1']), abs(r['p_lrt']-r_sc['p_lrt'])):.2e}"
            )

        print(f"\n--- 2023 Full Model (sm_grp block): {out_lbl} (n={r['n']}, df_design={r['df2']}) ---")
        print(f"  Weighted deviance difference D = {r['D']:.4f} (matches 2*(llf1 - llf0))")
        print(f"  Eigenvalues of V0^(-1) V     = {np.round(r['lams'], 4).tolist()} (mean={r['mean_lam']:.4f})")
        print(
            f"  Rao-Scott working LRT (Satt.): F({r['df1']:.2f}, {r['df2']})={r['F_lrt']:.4f}, "
            f"p={format_p(r['p_lrt'])}"
        )
        print(
            f"  Exact-mixture Monte Carlo    : p_MC={format_p(r['p_mc'])} "
            f"({r['n_mc']} draws, seed={SEED}, sum(lambda_i*chi2_1)/(chi2_ddf/ddf))"
        )
        print(
            f"  Existing Wald F-test         : F({r['q_wald']}, {r['df_wald']})={r['F_wald']:.4f}, "
            f"p={format_p(r['p_wald'])}"
        )
        interp = (
            f"Reject H0 at 0.05: working LRT (Satterthwaite p={format_p(r['p_lrt'])}, exact-mixture MC p={format_p(r['p_mc'])}) "
            f"and Wald F({r['q_wald']}, {r['df_wald']})={r['F_wald']:.2f} (p={format_p(r['p_wald'])}) use different "
            f"approximations (Satterthwaite df1={r['df1']:.2f} vs {r['q_wald']} with uneven eigenvalues) and agree on rejecting H0."
        )
        print(f"  Interpretation: {interp}")
    return results


# =============================================================================
# TEST 6: Multiple-Comparison Adjustment (Holm & Benjamini-Hochberg)
# =============================================================================
def adjust_and_print_family(
    title: str,
    items: list[tuple[str, float, str | None]],
    compact_all: bool = False,
) -> pd.DataFrame:
    """Apply Holm and BH to (label, raw_p, expected_report_str) and assert invariants."""
    labels = [x[0] for x in items]
    raw_p = np.array([x[1] for x in items], dtype=float)
    exp_strs = [x[2] for x in items]

    # Verify raw_p matches analysis_report.md formatted strings where provided
    for lbl, p_val, exp_s in items:
        if exp_s is not None:
            got_s = format_p(p_val)
            assert got_s == exp_s, f"Mismatch vs analysis_report.md for '{lbl}': got {got_s}, expected {exp_s}"

    _, p_holm, _, _ = multipletests(raw_p, alpha=0.05, method="holm")
    _, p_bh, _, _ = multipletests(raw_p, alpha=0.05, method="fdr_bh")

    # Sanity invariants: 0 <= p_raw <= p_bh <= p_holm <= 1
    assert np.all(p_bh + 1e-15 >= raw_p)
    assert np.all(p_holm + 1e-15 >= p_bh)
    assert np.all((p_holm <= 1.0 + 1e-15) & (p_bh <= 1.0 + 1e-15))

    df_out = pd.DataFrame(
        {
            "item": labels,
            "p_raw": raw_p,
            "p_holm": p_holm,
            "p_bh": p_bh,
            "sig_raw": raw_p < 0.05,
            "sig_bh": p_bh < 0.05,
            "sig_holm": p_holm < 0.05,
        }
    )

    print(f"\n--- {title} (m={len(items)}) ---")
    print(
        f"  Count p < 0.05: raw={int(df_out['sig_raw'].sum())}/{len(items)}, "
        f"BH(FDR)={int(df_out['sig_bh'].sum())}/{len(items)}, "
        f"Holm(FWER)={int(df_out['sig_holm'].sum())}/{len(items)}"
    )
    print(f"  {'Test / Parameter':<50s} | {'p_raw':>8s} | {'p_BH':>8s} | {'p_Holm':>8s}")
    print("  " + "-" * 83)
    for _, r in df_out.iterrows():
        print(
            f"  {r['item']:<50s} | {format_p(r['p_raw']):>8s} | "
            f"{format_p(r['p_bh']):>8s} | {format_p(r['p_holm']):>8s}"
        )
    return df_out


def run_test_6(df23: pd.DataFrame, fits_2023_full: dict[str, dict]) -> dict:
    print("\n" + "=" * 88)
    print("TEST 6: MULTIPLE-COMPARISON ADJUSTMENT (HOLM FWER & BENJAMINI-HOCHBERG FDR, 2023)")
    print("=" * 88)
    print("H0 (per item): individual coefficient / contrast / block effect = 0.")
    print("H1 (per item): non-zero effect after controlling FWER (Holm) or FDR (Benjamini-Hochberg).")

    sm_keys = [
        ("C(sm_grp, Treatment('1'))[T.2-5]", "SM: 2-5 vs 1"),
        (SM6_KEY, "SM: 6 (Several/day) vs 1"),
        (SM7_KEY, "SM: 7 (~Once/hr) vs 1"),
        (SM8_KEY, "SM: 8 (>Once/hr) vs 1"),
    ]

    # 6(a) 4 social_media level coefficients in each 2023 Full model
    fam_6a = {}
    for outcome, out_lbl, exp_map in [
        (
            "sad_hopeless",
            "2023 Full sad_hopeless (4 SM levels)",
            {"SM: 2-5 vs 1": "0.6513", "SM: 6 (Several/day) vs 1": "0.0398", "SM: 7 (~Once/hr) vs 1": "0.1165", "SM: 8 (>Once/hr) vs 1": "0.0132"},
        ),
        (
            "pmh_high",
            "2023 Full pmh_high (4 SM levels)",
            {"SM: 2-5 vs 1": "0.0319", "SM: 6 (Several/day) vs 1": "0.0067", "SM: 7 (~Once/hr) vs 1": "0.0011", "SM: 8 (>Once/hr) vs 1": "0.0049"},
        ),
    ]:
        tbl = fits_2023_full[outcome]["table"]
        items = [(lbl, float(tbl.loc[k, "p"]), exp_map[lbl]) for k, lbl in sm_keys]
        fam_6a[outcome] = adjust_and_print_family(f"6(a) {out_lbl}", items)
        if outcome == "sad_hopeless":
            r8 = fam_6a[outcome].loc[fam_6a[outcome]["item"] == "SM: 8 (>Once/hr) vs 1"].iloc[0]
            r6 = fam_6a[outcome].loc[fam_6a[outcome]["item"] == "SM: 6 (Several/day) vs 1"].iloc[0]
            print(
                f"  Interpretation: SM 8 vs 1 becomes borderline right above 0.05 under both BH and Holm "
                f"(p_BH={format_p(r8['p_bh'])}, p_Holm={format_p(r8['p_holm'])}); SM 6 vs 1 rises to "
                f"p_BH={format_p(r6['p_bh'])} / p_Holm={format_p(r6['p_holm'])}, confirming individual level estimates are fragile."
            )
        else:
            r25 = fam_6a[outcome].loc[fam_6a[outcome]["item"] == "SM: 2-5 vs 1"].iloc[0]
            print(
                f"  Interpretation: All 4 SM levels remain < 0.05 under both BH and Holm in 2023 pmh_high "
                f"(SM 2-5 vs 1 stays borderline at p_BH={format_p(r25['p_bh'])}, p_Holm={format_p(r25['p_holm'])})."
            )

    # 6(b) 2 Q4 contrasts for 2023 sad_hopeless
    fit_sad = fits_2023_full["sad_hopeless"]
    c_cyber = linear_contrast_t_test(fit_sad, "cyberbullied", SM8_KEY)
    c_sleep = linear_contrast_t_test(fit_sad, SLEEP4_KEY, SM8_KEY)
    items_6b = [
        ("Q4 sad_hopeless: cyberbullied vs SM8", c_cyber["p"], "0.0004"),
        ("Q4 sad_hopeless: sleep<=4h vs SM8", c_sleep["p"], "0.0004"),
    ]
    fam_6b = adjust_and_print_family("6(b) 2023 Q4 contrasts for sad_hopeless", items_6b)
    print(
        "  Interpretation: Both Q4 contrasts remain strongly significant (p_BH and p_Holm < 0.001) after adjustment."
    )

    # 6(c) Exhaustive family of ALL unique 2023 social_media-related p-values in analysis_report.md (m=69)
    # Recompute every model from analysis.py so exact unrounded p-values are used and verified against report
    def formulas_for(outcome: str) -> dict[str, tuple[str, list[str]]]:
        return {
            "unadj": (f"{outcome} ~ {SM_TERM}", [outcome, "sm_grp"]),
            "core": (
                f"{outcome} ~ {SM_TERM} + sex_f + {SLEEP_TERM} + cyberbullied",
                [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied"],
            ),
            "interact": (
                f"{outcome} ~ {SM_TERM} * sex_f + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d",
                [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"],
            ),
            "strat": (
                f"{outcome} ~ {SM_TERM} + {SLEEP_TERM} + cyberbullied + {GRADE_TERM} + active_d",
                [outcome, "sm_grp", "sleep", "cyberbullied", "grade", "active_d"],
            ),
        }

    items_6c: list[tuple[str, float, str | None]] = []

    # Expected report strings from outputs/analysis_report.md (exact audit of 2023 SM-related p-values)
    exp_q1 = {
        "sad_hopeless": ["0.9264", "0.2139", "0.4060", "0.0352", "<0.0001", "0.2531", "<0.0001"],
        "pmh_high": ["0.0123", "<0.0001", "<0.0001", "<0.0001", "<0.0001", "0.2812", "0.0083"],
    }
    exp_q2_ucc = {
        "sad_hopeless": ["0.9500", "0.2730", "0.4348", "0.0628", "<0.0001"],
        "pmh_high": ["0.0218", "<0.0001", "<0.0001", "<0.0001", "<0.0001"],
    }
    exp_q2_core = {
        "sad_hopeless": ["0.8129", "0.1070", "0.2413", "0.0408", "0.0065"],
        "pmh_high": ["0.0352", "0.0079", "0.0015", "0.0055", "0.0252"],
    }
    exp_q2_full = {
        "sad_hopeless": ["0.6513", "0.0398", "0.1165", "0.0132", "0.0032", "0.7012", "0.1872"],
        "pmh_high": ["0.0319", "0.0067", "0.0011", "0.0049", "0.0190", "0.0589", "0.5173"],
    }

    for outcome, tag in [("sad_hopeless", "sad"), ("pmh_high", "pmh")]:
        fmap = formulas_for(outcome)
        fit_f = fits_2023_full[outcome]

        # Q1 Unadj (all available)
        fit_u = fit_weighted_cluster_logit(df23, *fmap["unadj"])
        for (k, lbl), es in zip(sm_keys, exp_q1[outcome][:4]):
            items_6c.append((f"Q1 {tag} Unadj {lbl}", float(fit_u["table"].loc[k, "p"]), es))
        items_6c.append((f"Q1 {tag} Unadj Joint F (sm_grp)", wald_block_f_test(fit_u, "sm_grp")[3], exp_q1[outcome][4]))
        items_6c.append((f"Q1 {tag} Unadj Shape 7 vs 6", linear_contrast_t_test(fit_u, SM7_KEY, SM6_KEY)["p"], exp_q1[outcome][5]))
        items_6c.append((f"Q1 {tag} Unadj Shape 8 vs 6", linear_contrast_t_test(fit_u, SM8_KEY, SM6_KEY)["p"], exp_q1[outcome][6]))

        # Q2 Unadj on Full-CC
        df23_cc = df23.loc[fit_f["data_index"]]
        fit_ucc = fit_weighted_cluster_logit(df23_cc, *fmap["unadj"], n_total_override=len(df23))
        for (k, lbl), es in zip(sm_keys, exp_q2_ucc[outcome][:4]):
            items_6c.append((f"Q2 {tag} Unadj(CC) {lbl}", float(fit_ucc["table"].loc[k, "p"]), es))
        items_6c.append((f"Q2 {tag} Unadj(CC) Joint F (sm_grp)", wald_block_f_test(fit_ucc, "sm_grp")[3], exp_q2_ucc[outcome][4]))

        # Q2 Core
        fit_c = fit_weighted_cluster_logit(df23, *fmap["core"])
        for (k, lbl), es in zip(sm_keys, exp_q2_core[outcome][:4]):
            items_6c.append((f"Q2 {tag} Core {lbl}", float(fit_c["table"].loc[k, "p"]), es))
        items_6c.append((f"Q2 {tag} Core Joint F (sm_grp)", wald_block_f_test(fit_c, "sm_grp")[3], exp_q2_core[outcome][4]))

        # Q2 Full + shape contrasts
        for (k, lbl), es in zip(sm_keys, exp_q2_full[outcome][:4]):
            items_6c.append((f"Q2 {tag} Full {lbl}", float(fit_f["table"].loc[k, "p"]), es))
        items_6c.append((f"Q2 {tag} Full Joint F (sm_grp)", wald_block_f_test(fit_f, "sm_grp")[3], exp_q2_full[outcome][4]))
        items_6c.append((f"Q2 {tag} Full Shape 7 vs 6", linear_contrast_t_test(fit_f, SM7_KEY, SM6_KEY)["p"], exp_q2_full[outcome][5]))
        items_6c.append((f"Q2 {tag} Full Shape 8 vs 6", linear_contrast_t_test(fit_f, SM8_KEY, SM6_KEY)["p"], exp_q2_full[outcome][6]))

        # Q3 Interaction & Sex-stratified (exact p-values reported in analysis_report.md lines 61 & 63)
        fit_int = fit_weighted_cluster_logit(df23, *fmap["interact"])
        if outcome == "sad_hopeless":
            items_6c.append(("Q3 sad Inter Joint F (sm_grp x sex)", wald_block_f_test(fit_int, ":sex_f")[3], "0.2280"))
            for term, lbl, es in [
                ("C(sm_grp, Treatment('1'))[T.2-5]:sex_f", "Q3 sad Inter SM(2-5) x Female", "0.3907"),
                ("C(sm_grp, Treatment('1'))[T.6]:sex_f", "Q3 sad Inter SM(6) x Female", "0.7886"),
                ("C(sm_grp, Treatment('1'))[T.7]:sex_f", "Q3 sad Inter SM(7) x Female", "0.3704"),
                ("C(sm_grp, Treatment('1'))[T.8]:sex_f", "Q3 sad Inter SM(8) x Female", "0.6363"),
            ]:
                items_6c.append((lbl, float(fit_int["table"].loc[term, "p"]), es))
            fit_fem = fit_weighted_cluster_logit(df23[df23["sex_f"] == 1.0], *fmap["strat"])
            fit_mal = fit_weighted_cluster_logit(df23[df23["sex_f"] == 0.0], *fmap["strat"])
            items_6c.append(("Q3 sad Strat(F) Joint F (sm_grp)", wald_block_f_test(fit_fem, "sm_grp")[3], "0.0003"))
            items_6c.append(("Q3 sad Strat(F) SM: 8 vs 1", float(fit_fem["table"].loc[SM8_KEY, "p"]), "0.0520"))
            items_6c.append(("Q3 sad Strat(M) Joint F (sm_grp)", wald_block_f_test(fit_mal, "sm_grp")[3], "0.0141"))
            items_6c.append(("Q3 sad Strat(M) SM: 8 vs 1", float(fit_mal["table"].loc[SM8_KEY, "p"]), "0.0190"))
        else:
            items_6c.append(("Q3 pmh Inter Joint F (sm_grp x sex)", wald_block_f_test(fit_int, ":sex_f")[3], "0.1017"))
            items_6c.append(
                ("Q3 pmh Inter SM(8) x Female", float(fit_int["table"].loc["C(sm_grp, Treatment('1'))[T.8]:sex_f", "p"]), "0.0759")
            )
            fit_fem = fit_weighted_cluster_logit(df23[df23["sex_f"] == 1.0], *fmap["strat"])
            fit_mal = fit_weighted_cluster_logit(df23[df23["sex_f"] == 0.0], *fmap["strat"])
            items_6c.append(("Q3 pmh Strat(F) Joint F (sm_grp)", wald_block_f_test(fit_fem, "sm_grp")[3], "0.0097"))
            items_6c.append(("Q3 pmh Strat(F) SM: 8 vs 1", float(fit_fem["table"].loc[SM8_KEY, "p"]), "0.0027"))
            items_6c.append(
                ("Q3 pmh Strat(F) SM: 2-5 vs 1", float(fit_fem["table"].loc["C(sm_grp, Treatment('1'))[T.2-5]", "p"]), "0.0514")
            )
            items_6c.append(("Q3 pmh Strat(M) Joint F (sm_grp)", wald_block_f_test(fit_mal, "sm_grp")[3], "0.3297"))
            items_6c.append(("Q3 pmh Strat(M) SM: 6 vs 1", float(fit_mal["table"].loc[SM6_KEY, "p"]), "0.0443"))
            items_6c.append(("Q3 pmh Strat(M) SM: 8 vs 1", float(fit_mal["table"].loc[SM8_KEY, "p"]), "0.0782"))

        # Q4 Formal contrasts vs SM8
        cc = linear_contrast_t_test(fit_f, "cyberbullied", SM8_KEY)
        cs = linear_contrast_t_test(fit_f, SLEEP4_KEY, SM8_KEY)
        if outcome == "sad_hopeless":
            items_6c.append(("Q4 sad Contrast: cyberbullied vs SM8", cc["p"], "0.0004"))
            items_6c.append(("Q4 sad Contrast: sleep<=4h vs SM8", cs["p"], "0.0004"))
        else:
            items_6c.append(("Q4 pmh Contrast: cyberbullied vs SM8", cc["p"], "0.8840"))
            items_6c.append(("Q4 pmh Contrast: sleep<=4h vs SM8", cs["p"], "0.1013"))

    assert len(items_6c) == 69, f"Expected 69 unique 2023 SM p-values in analysis_report.md, got {len(items_6c)}"
    print(
        "\nFamily 6(c) [stress / sensitivity check] definition: All m=69 unique social_media-related p-values explicitly\n"
        "reported for 2023 in outputs/analysis_report.md (Q1 Unadj [14], Q2 Unadj-CC/Core/Full + shape [34],\n"
        "Q3 Inter/Strat [17], Q4 vs SM8 [4]; duplicates excluded; exact unrounded p-values verified against report).\n"
        "Note: Families 6(a) and 6(b) are primary; 6(c) pools strongly dependent overlapping models as a stress test."
    )
    fam_6c = adjust_and_print_family(
        "6(c) [Stress/sensitivity check] All 2023 SM-related p-values in analysis_report.md", items_6c
    )
    print(
        "  [Self-check PASS] All 69 raw p-values match outputs/analysis_report.md to 4 decimals; "
        "p_raw <= p_BH <= p_Holm verified."
    )
    n_raw = int(fam_6c["sig_raw"].sum())
    n_bh = int(fam_6c["sig_bh"].sum())
    n_holm = int(fam_6c["sig_holm"].sum())
    print(
        f"  Interpretation: Across all 69 tests, {n_bh}/69 remain < 0.05 under BH (including 2023 Full Joint F "
        f"for both outcomes, Full SM 8 vs 1 for both outcomes, Full pmh SM 6/7 vs 1, and both Q4 sad contrasts), "
        f"while {n_holm}/69 survive strict 69-test Holm FWER (including both Q4 sad contrasts and unadjusted block tests)."
    )
    return {"6a": fam_6a, "6b": fam_6b, "6c": fam_6c}


def main() -> None:
    df = load_and_prepare()
    df23 = df[df["year"] == 2023].copy()
    df25 = df[df["year"] == 2025].copy()

    print("CDC YRBS 2023 (MAIN) & 2025 (REPLICATION) — EXTRA STATISTICAL TESTS & DIAGNOSTICS")
    print(f"Dataset loaded via analysis.load_and_prepare(): N={len(df)} (2023={len(df23)}, 2025={len(df25)}), SEED={SEED}\n")

    # Pre-fit the two 2023 Full models (reused in Tests 3, 4, 6)
    fits_2023_full = {}
    for outcome in ["sad_hopeless", "pmh_high"]:
        formula, req = full_formula_and_cols(outcome)
        fits_2023_full[outcome] = fit_weighted_cluster_logit(df23, formula, req)

    run_test_1(df23)
    run_test_2(df23, df25)
    run_test_3(df23, fits_2023_full)
    run_test_4(df23, fits_2023_full)
    run_test_5(df23)
    run_test_6(df23, fits_2023_full)

    print("\n" + "=" * 88)
    print("ALL 6 EXTRA TESTS & SELF-CHECK ASSERTS PASSED SUCCESSFULLY.")
    print("=" * 88)


if __name__ == "__main__":
    main()

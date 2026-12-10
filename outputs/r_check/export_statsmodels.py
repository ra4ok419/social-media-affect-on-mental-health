"""Export 2023 Full model results from statsmodels (outputs/analysis.py) for R survey cross-check.

Imports load_and_prepare, fit_weighted_cluster_logit, and wald_block_f_test directly
from outputs/analysis.py without modifying any existing analysis files.
Writes outputs/r_check/statsmodels_full_2023.csv with full floating-point precision.

Run from workspace root:
    python outputs/r_check/export_statsmodels.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent.parent
OUTPUTS_DIR = ROOT / "outputs"
OUT_DIR = Path(__file__).resolve().parent
CSV_PATH = OUT_DIR / "statsmodels_full_2023.csv"

if str(OUTPUTS_DIR) not in sys.path:
    sys.path.insert(0, str(OUTPUTS_DIR))

from analysis import (  # noqa: E402
    fit_weighted_cluster_logit,
    load_and_prepare,
    wald_block_f_test,
)


def main() -> None:
    df = load_and_prepare()
    df23 = df[df["year"] == 2023].copy()
    assert len(df23) == 20103, f"Expected 20103 rows for 2023, got {len(df23)}"

    specs = [
        ("sad_hopeless", 13351, 60),
        ("pmh_high", 10958, 59),
    ]

    sm_term = "C(sm_grp, Treatment('1'))"
    sleep_term = "C(sleep, Treatment(5.0))"
    grade_term = "C(grade, Treatment(1.0))"

    rows: list[pd.DataFrame] = []
    print("=" * 88)
    print("EXPORT STATSMODELS 2023 FULL MODELS (analysis.py)")
    print("=" * 88)

    for outcome, exp_n, exp_df in specs:
        formula = (
            f"{outcome} ~ {sm_term} + sex_f + {sleep_term} + cyberbullied "
            f"+ {grade_term} + active_d"
        )
        req_cols = [outcome, "sm_grp", "sex_f", "sleep", "cyberbullied", "grade", "active_d"]

        fit = fit_weighted_cluster_logit(df23, formula, req_cols, verify_sandwich=True)
        assert fit["n"] == exp_n, f"{outcome}: expected n={exp_n}, got {fit['n']}"
        assert fit["df_design"] == exp_df, f"{outcome}: expected df={exp_df}, got {fit['df_design']}"

        f_stat, q_df, ddf, p_wald = wald_block_f_test(fit, "sm_grp")

        print(
            f"\nOutcome: {outcome} | n={fit['n']}, clusters G={fit['n_clusters']}, "
            f"strata H={fit['n_strata']}, df={fit['df_design']} "
            f"(sandwich check max_diff={fit['max_se_diff']:.2e})"
        )
        print(f"  Block Wald F (sm_grp): F({q_df}, {ddf}) = {f_stat:.6f}, p = {p_wald:.6f}")

        tbl = fit["table"].copy()
        tbl.insert(0, "term", tbl.index)
        tbl.insert(0, "outcome", outcome)
        tbl["n"] = fit["n"]
        tbl["df"] = fit["df_design"]
        out_tbl = tbl[["outcome", "term", "coef", "se", "OR", "CI_lo", "CI_hi", "p", "n", "df"]]
        rows.append(out_tbl)

        print(f"  {'term':<36s} {'coef':>10s} {'se':>10s} {'OR':>9s} {'CI_lo':>9s} {'CI_hi':>9s} {'p':>10s}")
        for _, r in out_tbl.iterrows():
            print(
                f"  {r['term']:<36s} {r['coef']:10.6f} {r['se']:10.6f} "
                f"{r['OR']:9.5f} {r['CI_lo']:9.5f} {r['CI_hi']:9.5f} {r['p']:10.6f}"
            )

    full_df = pd.concat(rows, ignore_index=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    full_df.to_csv(CSV_PATH, index=False)
    print(f"\nWrote {len(full_df)} rows to {CSV_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

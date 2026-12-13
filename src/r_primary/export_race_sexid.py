"""Export harmonised race/ethnicity and sexual identity for the R primary script.

Labels are read from the raw .dat with review_main.load_with_race_sexid (asserted row alignment with
outputs/data/yrbs_2023_2025.csv). Writes outputs/r_primary/race_sexid.csv: one row per CSV row, same order.
Run from any directory: python src/r_primary/export_race_sexid.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_main import ROOT, load_with_race_sexid  # noqa: E402

df = load_with_race_sexid()
out = ROOT / "outputs" / "r_primary" / "race_sexid.csv"
out.parent.mkdir(parents=True, exist_ok=True)
df[["year", "race", "sexid"]].to_csv(out, index=False)
print(f"wrote {out.relative_to(ROOT)}: {len(df)} rows")

"""Data loading for the YRBS 2023/2025 analysis, free of ML libraries.

Holds load_and_prepare (analysis CSV) and load_aligned_expanded_dataset (CSV + 9 harmonised
extra features read from the raw .dat files), so statistical scripts such as
adjusted_subgroups.py do not need torch / lightgbm / xgboost / sklearn.
Imports only stdlib, numpy, pandas and eda.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from eda import load_wave, parse_sas_input  # noqa: E402


DATA_PATH = ROOT / "outputs" / "data" / "yrbs_2023_2025.csv"

SM_GRP_ORDER = ["1", "2-5", "6", "7", "8"]

BASE_FEATURES = [
    "social_media",
    "sex_f",
    "sleep",
    "cyberbullied",
    "grade",
    "active_days",
]

# Fixed pre-specified list of 10 candidate new features: (col_name, label_ru_short, sas23, sas25, kind)
CANDIDATE_NEW_FEATURES: list[tuple[str, str, str, str, str]] = [
    ("raceeth", "Race/ethnicity", "RACEETH", "RACEETH", "nominal"),
    ("sex_identity", "Sexual identity", "Q64", "Q62", "nominal"),
    ("bullied_school", "Bullied at school", "Q24", "Q23", "binary"),
    ("ace_emot_abuse", "Parental emot. abuse", "Q89", "Q88", "ordinal"),
    ("ace_phys_abuse", "Parental phys. abuse", "Q90", "Q89", "ordinal"),
    ("school_close", "School connectedness", "Q103", "Q102", "ordinal"),
    ("parent_monitor", "Parental monitoring", "Q104", "Q104", "ordinal"),
    ("unstable_housing", "Unstable housing", "Q86", "Q84", "nominal"),
    ("curr_vape", "Current vaping", "Q36", "Q36", "ordinal"),
    ("curr_alcohol", "Current alcohol", "Q42", "Q41", "ordinal"),
]

# Forbidden mental-health / suicide variables (leakage guard)
FORBIDDEN_SAS_2023 = {"Q26", "Q27", "Q28", "Q29", "Q30", "Q84"}
FORBIDDEN_SAS_2025 = {"Q26", "Q27", "Q28", "Q29", "Q30", "Q81", "Q82"}
FORBIDDEN_COL_NAMES = {
    "sad_hopeless",
    "poor_mental_health",
    "pmh_high",
    "considered_suicide",
    "get_help_emotions",
}
FORBIDDEN_LABEL_SUBSTRINGS = [
    "sad or hopeless",
    "suicide",
    "mental health",
    "help with emotions",
]


def load_and_prepare() -> pd.DataFrame:
    """Load EDA CSV and derive analysis columns without altering raw codes."""
    df = pd.read_csv(DATA_PATH)
    n23, n25 = int((df["year"] == 2023).sum()), int((df["year"] == 2025).sum())
    if (len(df), n23, n25) != (30813, 20103, 10710):
        raise ValueError(f"Expected 30813/20103/10710 rows (total/2023/2025), got {len(df)}/{n23}/{n25}")

    # Dichotomised second outcome: poor_mental_health codes 4-5 vs 1-3 (NaN preserved)
    df["pmh_high"] = np.where(
        df["poor_mental_health"].notna(),
        (df["poor_mental_health"] >= 4).astype(float),
        np.nan,
    )

    # EDA 5-level grouping of social_media: 1 / 2-5 / 6 / 7 / 8
    df["sm_grp"] = pd.Series(
        np.select(
            [
                df["social_media"] == 1,
                df["social_media"].between(2, 5),
                df["social_media"] == 6,
                df["social_media"] == 7,
                df["social_media"] == 8,
            ],
            SM_GRP_ORDER,
            default=None,
        ),
        index=df.index,
    )

    # Binary sex indicator: 1=Female, 0=Male (ref=Male so Female OR > 1)
    df["sex_f"] = np.where(df["sex"].notna(), (df["sex"] == 1).astype(float), np.nan)

    # Active days shifted to 0..7 days/week (linear 1-day spacing)
    df["active_d"] = df["active_days"] - 1.0

    # Unique stratum (year, STRATUM) and unique PSU cluster (year, STRATUM, PSU)
    df["stratum_id"] = (
        df["year"].astype(int).astype(str) + "_" + df["STRATUM"].astype(int).astype(str)
    )
    df["cluster"] = (
        df["stratum_id"] + "_" + df["PSU"].astype(int).astype(str)
    )
    return df


def parse_sas_formats_full(
    formats_path: Path, input_path: Path
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """Parse SAS VALUE format blocks (preserving apostrophes in double-quoted labels) and FORMAT map."""
    fmt_text = formats_path.read_text(encoding="utf-8", errors="replace")
    inp_text = input_path.read_text(encoding="utf-8", errors="replace")

    fmts: dict[str, dict[str, str]] = {}
    for m in re.finditer(r"(?ims)^\s*value\s+(\$?[A-Za-z0-9_]+)\b(.*?);", fmt_text):
        fname = m.group(1).upper()
        body = m.group(2)
        entries: dict[str, str] = {}
        # SAS Formats programs use double-quoted keys and values ("6"="Don't know what this means")
        for em in re.finditer(r'"([^"]*)"\s*=\s*"([^"]*)"', body):
            k = em.group(1).strip()
            v = em.group(2).strip()
            entries[k] = v
        fmts[fname] = entries

    var_to_fmt: dict[str, str] = {}
    for text in (fmt_text, inp_text):
        for m in re.finditer(r"(?ims)^\s*format\b(.*?);", text):
            block = m.group(1)
            for vm in re.finditer(r"([A-Za-z0-9_]+)\s+(\$?[A-Za-z0-9_]+)\.", block):
                var_to_fmt[vm.group(1).upper()] = vm.group(2).upper()

    return fmts, var_to_fmt


def load_aligned_expanded_dataset() -> tuple[pd.DataFrame, list[dict], list[dict]]:
    """Load base CSV, assert exact row alignment with raw .dat files, harmonise & attach new features."""
    print("=" * 96)
    print("SECTION 1: DATA ALIGNMENT & HARMONISATION AUDIT (2023 vs 2025)")
    print("=" * 96)

    df_csv = load_and_prepare()
    # Rebuild raw waves via reviewed eda.load_wave and prove 100% row-by-row identity
    w23, _ = load_wave(2023)
    w25, _ = load_wave(2025)
    df_rebuilt = pd.concat([w23, w25], ignore_index=True)
    if not len(df_csv) == len(df_rebuilt) == 30813:
        raise ValueError(f"Row count mismatch: CSV {len(df_csv)}, rebuilt {len(df_rebuilt)}, expected 30813")
    for col in w23.columns:
        if not np.array_equal(df_csv[col].to_numpy(), df_rebuilt[col].to_numpy(), equal_nan=True):
            raise ValueError(f"Row-by-row alignment mismatch on base column '{col}'!")
    print(
        "\n[ASSERT PASSED] Exact row-by-row alignment verified across all 30813 rows "
        "(20103 in 2023 + 10710 in 2025) and all 14 base columns."
    )

    pos23, lbl23 = parse_sas_input(ROOT / "2023XXH-SAS-Input-Program.sas")
    pos25, lbl25 = parse_sas_input(ROOT / "2025XXH-SAS-Input-Program.sas")
    fmts23, v2f23 = parse_sas_formats_full(
        ROOT / "2023XXH-Formats-Program.sas", ROOT / "2023XXH-SAS-Input-Program.sas"
    )
    fmts25, v2f25 = parse_sas_formats_full(
        ROOT / "2025XXH-Formats-Program.sas", ROOT / "2025XXH-SAS-Input-Program.sas"
    )

    lines23 = (ROOT / "XXH2023_YRBS_Data.dat").read_text(encoding="ascii").splitlines()
    lines25 = (ROOT / "XXH2025_YRBS_Data.dat").read_text(encoding="ascii").splitlines()
    if not (len(lines23) == 20103 and len(lines25) == 10710):
        raise ValueError(f"Raw .dat row counts {len(lines23)}/{len(lines25)}, expected 20103/10710")

    m23 = (df_csv["year"] == 2023).to_numpy()
    m25 = (df_csv["year"] == 2025).to_numpy()

    kept_specs: list[dict] = []
    dropped_specs: list[dict] = []

    print("\n--- Candidate New Features Harmonisation Check (10 pre-specified items) ---")
    for name, disp_lbl, sas23, sas25, kind in CANDIDATE_NEW_FEATURES:
        # Target-leakage guard on SAS IDs & labels
        if sas23.upper() in FORBIDDEN_SAS_2023:
            raise ValueError(f"Leakage SAS var 2023: {sas23}")
        if sas25.upper() in FORBIDDEN_SAS_2025:
            raise ValueError(f"Leakage SAS var 2025: {sas25}")
        if name in FORBIDDEN_COL_NAMES:
            raise ValueError(f"Leakage column name: {name}")

        s23, w23_len = pos23[sas23.upper()]
        s25, w25_len = pos25[sas25.upper()]
        l23 = lbl23.get(sas23.upper(), "")
        l25 = lbl25.get(sas25.upper(), "")
        for bad_kw in FORBIDDEN_LABEL_SUBSTRINGS:
            if bad_kw in l23.lower():
                raise ValueError(f"Leakage keyword '{bad_kw}' in 2023 label '{l23}'")
            if bad_kw in l25.lower():
                raise ValueError(f"Leakage keyword '{bad_kw}' in 2025 label '{l25}'")

        f23_name = v2f23[sas23.upper()]
        f25_name = v2f25[sas25.upper()]
        f23_dict = fmts23[f23_name]
        f25_dict = fmts25[f25_name]

        raw23 = [ln[s23 - 1 : s23 - 1 + w23_len].strip() for ln in lines23]
        raw25 = [ln[s25 - 1 : s25 - 1 + w25_len].strip() for ln in lines25]
        obs23 = sorted(set(raw23) - {""})
        obs25 = sorted(set(raw25) - {""})
        miss23_all = float(np.mean([v == "" for v in raw23]) * 100.0)
        miss25_all = float(np.mean([v == "" for v in raw25]) * 100.0)

        fmt_match = f23_dict == f25_dict
        obs_match = obs23 == obs25
        valid_keys = set(f23_dict.keys()) - {""}
        obs_in_fmt = set(obs23).issubset(valid_keys) and set(obs25).issubset(
            set(f25_dict.keys()) - {""}
        )

        rec = {
            "name": name,
            "label": disp_lbl,
            "sas23": sas23,
            "sas25": sas25,
            "pos23": (s23, w23_len),
            "pos25": (s25, w25_len),
            "lbl23": l23,
            "lbl25": l25,
            "fmt23_name": f23_name,
            "fmt25_name": f25_name,
            "fmt23": f23_dict,
            "fmt25": f25_dict,
            "obs23": obs23,
            "obs25": obs25,
            "kind": kind,
            "miss23_all": miss23_all,
            "miss25_all": miss25_all,
        }

        if fmt_match and obs_match and obs_in_fmt:
            rec["status"] = "KEEP"
            kept_specs.append(rec)
            # Attach to df_csv with explicit "missing" category for blank values
            col_vals = np.empty(len(df_csv), dtype=object)
            col_vals[m23] = [v if v != "" else "missing" for v in raw23]
            col_vals[m25] = [v if v != "" else "missing" for v in raw25]
            df_csv[name] = col_vals
            print(
                f"  [KEEP] {name:<17s} | 2023={sas23:<7s} @{s23:<3d} / 2025={sas25:<7s} @{s25:<3d} | "
                f"codes={obs23} | miss(all): 2023={miss23_all:5.2f}%, 2025={miss25_all:5.2f}%"
            )
            print(f"         Labels: 2023='{l23}' | 2025='{l25}' | Format identical ({f23_name} == {f25_name})")
        else:
            reason_parts = []
            if not fmt_match:
                reason_parts.append(
                    f"format differs (2023 {f23_name} has {len(f23_dict)-1} codes {obs23}; "
                    f"2025 {f25_name} has {len(f25_dict)-1} codes {obs25})"
                )
            if not obs_match:
                reason_parts.append(f"observed code sets differ ({obs23} vs {obs25})")
            rec["status"] = "DROP"
            rec["reason"] = "; ".join(reason_parts)
            dropped_specs.append(rec)
            print(
                f"  [DROP] {name:<17s} | 2023={sas23:<7s} @{s23:<3d} / 2025={sas25:<7s} @{s25:<3d} | "
                f"miss(all): 2023={miss23_all:5.2f}%, 2025={miss25_all:5.2f}%"
            )
            print(f"         Reason: {rec['reason']}")
            print(f"         2023 {f23_name}: {f23_dict}")
            print(f"         2025 {f25_name}: {f25_dict}")

    # Strict checks on harmonisation outcome (raise, not assert: must survive python -O)
    if [d["name"] for d in dropped_specs] != ["raceeth"]:
        raise ValueError(f"Unexpected dropped features: {[d['name'] for d in dropped_specs]}")
    if len(kept_specs) != 9:
        raise ValueError(f"Expected 9 kept new features, got {len(kept_specs)}")
    for spec in kept_specs:
        if spec["fmt23"] != spec["fmt25"] or spec["obs23"] != spec["obs25"]:
            raise ValueError(f"Kept feature {spec['name']} differs between waves")

    print(
        f"\n[ASSERT PASSED] Kept {len(kept_specs)}/10 new features "
        f"(total active features = {len(BASE_FEATURES) + len(kept_specs)}); dropped: {[d['name'] for d in dropped_specs]}."
    )
    return df_csv, kept_specs, dropped_specs

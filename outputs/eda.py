"""Exploratory Data Analysis for CDC YRBS 2023 and 2025 waves.

Loads fixed-width ASCII YRBS files using column positions verified against
the official SAS input programs, performs non-destructive numeric extraction,
saves the combined dataset to outputs/data/yrbs_2023_2025.csv, prints
comprehensive EDA diagnostics, and generates 6 figures in outputs/figures/.
"""

from __future__ import annotations

import hashlib
import re
from functools import cache
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

# Reproducibility seed (in case anything random is ever introduced)
np.random.seed(42)

# Paths relative to this script
ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = ROOT / "outputs"
DATA_OUT_DIR = OUT_DIR / "data"
FIG_OUT_DIR = OUT_DIR / "figures"

# Expected row counts per wave
EXPECTED_ROWS = {
    2023: 20103,
    2025: 10710,
}

# Wave file definitions and expected variable mapping.
# Note: in 2023, Electronic bullying is Q25 @56 (Q24 @55 is Bullied at school).
# In 2025, Electronic bullying is Q24 @55 (Q23 @54 is Bullying at school).
WAVE_SPECS = {
    2023: {
        "dat": ROOT / "XXH2023_YRBS_Data.dat",
        "sas_input": ROOT / "2023XXH-SAS-Input-Program.sas",
        "sas_formats": ROOT / "2023XXH-Formats-Program.sas",
        "vars": {
            "age": ("Q1", 17, 1),
            "sex": ("Q2", 18, 1),
            "grade": ("Q3", 19, 1),
            "cyberbullied": ("Q25", 56, 1),
            "sad_hopeless": ("Q26", 57, 1),
            "considered_suicide": ("Q27", 58, 1),
            "active_days": ("Q76", 107, 1),
            "social_media": ("Q80", 111, 1),
            "poor_mental_health": ("Q84", 115, 1),
            "sleep": ("Q85", 116, 1),
            "WEIGHT": ("WEIGHT", 388, 10),
            "STRATUM": ("STRATUM", 398, 3),
            "PSU": ("PSU", 401, 6),
        },
    },
    2025: {
        "dat": ROOT / "XXH2025_YRBS_Data.dat",
        "sas_input": ROOT / "2025XXH-SAS-Input-Program.sas",
        "sas_formats": ROOT / "2025XXH-Formats-Program.sas",
        "vars": {
            "age": ("Q1", 17, 1),
            "sex": ("Q2", 18, 1),
            "grade": ("Q3", 19, 1),
            "cyberbullied": ("Q24", 55, 1),
            "sad_hopeless": ("Q26", 57, 1),
            "considered_suicide": ("Q27", 58, 1),
            "active_days": ("Q73", 104, 1),
            "social_media": ("Q77", 108, 1),
            "poor_mental_health": ("Q81", 112, 1),
            "sleep": ("Q83", 114, 1),
            "WEIGHT": ("WEIGHT", 389, 10),
            "STRATUM": ("STRATUM", 399, 3),
            "PSU": ("PSU", 402, 6),
        },
    },
}

# Expected SAS label substrings to double-check construct equivalence across waves
EXPECTED_LABEL_KEYWORDS = {
    "age": "old",
    "sex": "sex",
    "grade": "grade",
    "cyberbullied": "electronic bullying",
    "sad_hopeless": "sad or hopeless",
    "considered_suicide": "considered suicide",
    "active_days": "physical activity",
    "social_media": "social media",
    "poor_mental_health": "current mental health",
    "sleep": "sleep",
    "WEIGHT": "weight",
    "STRATUM": "strata",
    "PSU": "primary sampling unit",
}

BINARY_YES_NO_VARS = ["cyberbullied", "sad_hopeless", "considered_suicide"]

VALID_RAW_CODES = {
    "age": set(range(1, 8)),
    "sex": {1, 2},
    "grade": set(range(1, 6)),
    "cyberbullied": {1, 2},
    "sad_hopeless": {1, 2},
    "considered_suicide": {1, 2},
    "active_days": set(range(1, 9)),
    "social_media": set(range(1, 9)),
    "poor_mental_health": set(range(1, 6)),
    "sleep": set(range(1, 8)),
}

VALID_FINAL_CODES = {
    **VALID_RAW_CODES,
    "cyberbullied": {0, 1},
    "sad_hopeless": {0, 1},
    "considered_suicide": {0, 1},
}

# Readable labels for tables and figures only (dataset remains numeric codes)
LABELS = {
    "age": {
        1: "<=12",
        2: "13",
        3: "14",
        4: "15",
        5: "16",
        6: "17",
        7: "18+",
    },
    "sex": {1: "Female", 2: "Male"},
    "grade": {1: "9th", 2: "10th", 3: "11th", 4: "12th", 5: "Other/Ungraded"},
    "cyberbullied": {0: "No", 1: "Yes"},
    "sad_hopeless": {0: "No", 1: "Yes"},
    "considered_suicide": {0: "No", 1: "Yes"},
    "active_days": {
        1: "0 days",
        2: "1 day",
        3: "2 days",
        4: "3 days",
        5: "4 days",
        6: "5 days",
        7: "6 days",
        8: "7 days",
    },
    "social_media": {
        1: "Do not use",
        2: "Few times/mo",
        3: "~Once/wk",
        4: "Few times/wk",
        5: "~Once/day",
        6: "Several/day",
        7: "~Once/hr",
        8: ">Once/hr",
    },
    "poor_mental_health": {
        1: "Never",
        2: "Rarely",
        3: "Sometimes",
        4: "Most of the time",
        5: "Always",
    },
    "sleep": {
        1: "<=4h",
        2: "5h",
        3: "6h",
        4: "7h",
        5: "8h",
        6: "9h",
        7: ">=10h",
    },
}

ORDERED_COLS = [
    "year",
    "age",
    "sex",
    "grade",
    "cyberbullied",
    "sad_hopeless",
    "considered_suicide",
    "active_days",
    "social_media",
    "poor_mental_health",
    "sleep",
    "WEIGHT",
    "STRATUM",
    "PSU",
]

CATEGORICAL_ORDINAL_VARS = [
    "age",
    "sex",
    "grade",
    "cyberbullied",
    "sad_hopeless",
    "considered_suicide",
    "active_days",
    "social_media",
    "poor_mental_health",
    "sleep",
]


def parse_sas_input(sas_path: Path) -> tuple[dict[str, tuple[int, int]], dict[str, str]]:
    """Parse Input column specs (@start var [$]width[.dec]) and variable labels."""
    text = sas_path.read_text(encoding="utf-8", errors="replace")
    # Strip /* ... */ SAS block comments so words like 'Input' in headers do not match
    text_no_comments = re.sub(r"/\*.*?\*/", "", text, flags=re.S)

    input_match = re.search(r"(?ims)^\s*Input\b(.*?)^\s*;\s*$", text_no_comments)
    if not input_match:
        raise ValueError(f"Could not find Input block in {sas_path}")
    input_block = input_match.group(1)

    positions: dict[str, tuple[int, int]] = {}
    for m in re.finditer(
        r"@(\d+)\s+([A-Za-z0-9_]+)\s+\$?(\d+)\.(?:\d+)?", input_block
    ):
        start_1based = int(m.group(1))
        var_name = m.group(2).upper()
        width = int(m.group(3))
        positions[var_name] = (start_1based, width)

    label_match = re.search(r"(?ims)^\s*label\b(.*?)^\s*;\s*$", text_no_comments)
    labels: dict[str, str] = {}
    if label_match:
        label_block = label_match.group(1)
        for m in re.finditer(r'([A-Za-z0-9_]+)\s*=\s*"([^"]*)"', label_block):
            labels[m.group(1).upper()] = m.group(2).strip()

    return positions, labels


@cache
def verify_checksum(path: Path) -> None:
    """Check a raw input against SHA256SUMS in the repo root (hashed once per process)."""
    sums_path = ROOT / "SHA256SUMS"
    if not sums_path.exists():
        print(f"WARNING: {sums_path.name} not found; skipping checksum of {path.name}")
        return
    sums = {name.strip(): h for h, name in (ln.split(None, 1) for ln in sums_path.read_text().splitlines() if ln.strip())}
    if path.name not in sums:
        raise RuntimeError(f"{path.name} is not listed in {sums_path.name}; add its hash or check the file name.")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if sums[path.name] != actual:
        raise RuntimeError(
            f"SHA256 mismatch for {path.name}: expected {sums[path.name]}, got {actual}. "
            "The raw input differs from the version this analysis was run on."
        )


def load_wave(year: int) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Verify SAS layout and load one YRBS wave without dropping blank rows."""
    spec = WAVE_SPECS[year]
    positions, sas_labels = parse_sas_input(spec["sas_input"])

    print(f"\n--- SAS Layout Verification: {year} ({spec['sas_input'].name}) ---")
    col_slices: dict[str, tuple[int, int]] = {}
    for out_name, (sas_var, exp_start, exp_width) in spec["vars"].items():
        key = sas_var.upper()
        if key not in positions:
            raise ValueError(f"{sas_var} not found in {spec['sas_input'].name}")
        parsed_start, parsed_width = positions[key]
        if not (parsed_start == exp_start and parsed_width == exp_width):
            raise ValueError(
                f"Mismatch for {year} {out_name} ({sas_var}): "
                f"expected @{exp_start} w={exp_width}, parsed @{parsed_start} w={parsed_width}"
            )
        sas_lbl = sas_labels.get(key, "")
        expected_kw = EXPECTED_LABEL_KEYWORDS[out_name]
        if expected_kw not in sas_lbl.lower():
            raise ValueError(
                f"Label check failed for {year} {out_name} ({sas_var}): "
                f"label='{sas_lbl}' does not contain '{expected_kw}'"
            )
        col_slices[out_name] = (parsed_start - 1, parsed_start - 1 + parsed_width)
        print(
            f"  {out_name:20s} <- {sas_var:7s} @{parsed_start:<3d} w={parsed_width:<2d} | SAS label: {sas_lbl}"
        )

    verify_checksum(spec["dat"])
    # Read raw lines directly so no row with blank selected columns is ever dropped.
    with spec["dat"].open("r", encoding="ascii") as f:
        lines = [line.rstrip("\r\n") for line in f]

    if len(lines) != EXPECTED_ROWS[year]:
        raise ValueError(
            f"Row count mismatch for {year}: got {len(lines)}, expected {EXPECTED_ROWS[year]}"
        )

    raw_columns: dict[str, list[float]] = {name: [] for name in spec["vars"]}
    out_of_range_raw: dict[str, list[str]] = {name: [] for name in spec["vars"]}

    for line in lines:
        for name, (lo, hi) in col_slices.items():
            token = line[lo:hi].strip()
            if token == "":
                raw_columns[name].append(np.nan)
            else:
                try:
                    val = float(token)
                except ValueError:
                    out_of_range_raw[name].append(token)
                    raw_columns[name].append(np.nan)
                    continue
                if name in VALID_RAW_CODES:
                    if not val.is_integer() or int(val) not in VALID_RAW_CODES[name]:
                        out_of_range_raw[name].append(token)
                raw_columns[name].append(val)

    df = pd.DataFrame(raw_columns)
    df.insert(0, "year", year)

    # Recode Yes/No binaries: 1=Yes -> 1.0, 2=No -> 0.0, NaN -> NaN
    for bvar in BINARY_YES_NO_VARS:
        df[bvar] = df[bvar].map({1.0: 1.0, 2.0: 0.0})

    # Verify final code ranges
    for col, valid_set in VALID_FINAL_CODES.items():
        non_null = df[col].dropna()
        bad = non_null[~non_null.isin(valid_set)]
        if len(bad) != 0:
            raise ValueError(f"Unexpected recoded values in {year} {col}: {bad.unique()}")

    if len(df) != EXPECTED_ROWS[year]:
        raise ValueError(f"Post-load row count mismatch for {year}")
    return df[ORDERED_COLS], out_of_range_raw


def weighted_prevalence(
    df: pd.DataFrame, indicator: pd.Series
) -> tuple[int, float, float]:
    """Return (n_valid, unweighted_pct, weight_weighted_pct) for a 0/1 indicator."""
    valid = indicator.notna()
    n_unw = int(valid.sum())
    unw_pct = float(indicator[valid].mean() * 100.0) if n_unw > 0 else np.nan

    valid_w = valid & df["WEIGHT"].notna() & (df["WEIGHT"] > 0)
    if int(valid_w.sum()) > 0:
        w = df.loc[valid_w, "WEIGHT"].to_numpy(dtype=float)
        y = indicator.loc[valid_w].to_numpy(dtype=float)
        w_pct = float(np.sum(w * y) / np.sum(w) * 100.0)
    else:
        w_pct = np.nan
    return n_unw, unw_pct, w_pct


def design_ci_pct(
    wave_df: pd.DataFrame, domain: pd.Series, indicator: pd.Series
) -> tuple[float, float, float, float]:
    """Weighted domain % with stratified-cluster Taylor SE and 95% t-CI, clipped to [0, 100].

    Ratio-estimator linearisation over the whole wave (out-of-domain rows score 0):
    z_i = w_i*d_i*(y_i - p)/W_d summed within (STRATUM, PSU), centred within stratum,
    V = sum_h n_h/(n_h-1) sum (z_hi - zbar_h)^2; single-PSU strata contribute 0; df = #PSU - #strata.
    Returns (pct, se_pct, lo_pct, hi_pct).
    """
    ok = wave_df["WEIGHT"].notna() & (wave_df["WEIGHT"] > 0)
    wd = wave_df.loc[ok]
    d = (domain.loc[wd.index] & indicator.loc[wd.index].notna()).to_numpy()
    w = wd["WEIGHT"].to_numpy(dtype=float) * d
    y = indicator.loc[wd.index].fillna(0).to_numpy(dtype=float)
    W = w.sum()
    p = float(np.sum(w * y) / W)
    z = pd.Series(w * (y - p) / W, index=wd.index)
    tot = z.groupby([wd["STRATUM"], wd["PSU"]]).sum()
    by_h = tot.groupby(level=0)
    n_h = by_h.transform("size")
    dev2 = (tot - by_h.transform("mean")) ** 2
    var = float((n_h / (n_h - 1)).where(n_h > 1, 0.0).mul(dev2).sum())
    se = np.sqrt(var)
    t = stats.t.ppf(0.975, len(tot) - tot.index.get_level_values(0).nunique())
    return p * 100, se * 100, max(0.0, p - t * se) * 100, min(1.0, p + t * se) * 100


def print_prevalence_table(
    df: pd.DataFrame,
    group_col: str,
    title: str,
) -> pd.DataFrame:
    """Compute and print unweighted & WEIGHT-weighted prevalence by group_col."""
    print(f"\n=== {title} ===")
    print(
        "Note: WEIGHT-weighted % are weighted means of the 0/1 indicator "
        "(point estimates only; no design-based SE accounting for STRATUM/PSU)."
    )
    pmh_high = (df["poor_mental_health"] >= 4).where(df["poor_mental_health"].notna())
    rows = []
    codes = sorted(df[group_col].dropna().unique())
    for wave_label, sub in [("Pooled", df), ("2023", df[df["year"] == 2023]), ("2025", df[df["year"] == 2025])]:
        print(f"\n  [{wave_label}]")
        print(
            f"  {'Code':>4s}  {'Label':<16s} | {'n_sad':>6s} {'Sad_Unw%':>8s} {'Sad_Wgt%':>8s} | "
            f"{'n_pmh':>6s} {'PMH_Unw%':>8s} {'PMH_Wgt%':>8s}"
        )
        sub_pmh = pmh_high.loc[sub.index]
        for code in codes:
            mask = sub[group_col] == code
            g = sub.loc[mask]
            n_s, u_s, w_s = weighted_prevalence(g, g["sad_hopeless"])
            n_p, u_p, w_p = weighted_prevalence(g, sub_pmh.loc[mask])
            lbl = LABELS[group_col][int(code)]
            print(
                f"  {int(code):4d}  {lbl:<16s} | {n_s:6d} {u_s:8.2f} {w_s:8.2f} | "
                f"{n_p:6d} {u_p:8.2f} {w_p:8.2f}"
            )
            rows.append(
                {
                    "wave": wave_label,
                    "code": int(code),
                    "label": lbl,
                    "n_sad": n_s,
                    "sad_unw": u_s,
                    "sad_wgt": w_s,
                    "n_pmh": n_p,
                    "pmh_unw": u_p,
                    "pmh_wgt": w_p,
                }
            )
    return pd.DataFrame(rows)


def print_social_media_by_sex(df: pd.DataFrame) -> pd.DataFrame:
    """Compute and print prevalence by social_media x sex (Q3 & Q5)."""
    print("\n=== Prevalence by social_media x sex (Q3 & Q5) ===")
    print(
        "Note: WEIGHT-weighted % are point estimates only (no design-based SE)."
    )
    pmh_high = (df["poor_mental_health"] >= 4).where(df["poor_mental_health"].notna())
    rows = []
    for wave_label, sub in [("Pooled", df), ("2023", df[df["year"] == 2023]), ("2025", df[df["year"] == 2025])]:
        print(f"\n  [{wave_label}]")
        print(
            f"  {'Sex':<7s} {'SM':>2s} {'SM_Label':<13s} | {'n_sad':>5s} {'Sad_Unw%':>8s} {'Sad_Wgt%':>8s} | "
            f"{'n_pmh':>5s} {'PMH_Unw%':>8s} {'PMH_Wgt%':>8s}"
        )
        for sex_code in [1, 2]:
            sex_lbl = LABELS["sex"][sex_code]
            for sm_code in range(1, 9):
                mask = (sub["sex"] == sex_code) & (sub["social_media"] == sm_code)
                g = sub.loc[mask]
                n_s, u_s, w_s = weighted_prevalence(g, g["sad_hopeless"])
                n_p, u_p, w_p = weighted_prevalence(g, pmh_high.loc[g.index])
                sm_lbl = LABELS["social_media"][sm_code]
                print(
                    f"  {sex_lbl:<7s} {sm_code:2d} {sm_lbl:<13s} | {n_s:5d} {u_s:8.2f} {w_s:8.2f} | "
                    f"{n_p:5d} {u_p:8.2f} {w_p:8.2f}"
                )
                rows.append(
                    {
                        "wave": wave_label,
                        "sex_code": sex_code,
                        "sex": sex_lbl,
                        "sm_code": sm_code,
                        "sm_label": sm_lbl,
                        "n_sad": n_s,
                        "sad_unw": u_s,
                        "sad_wgt": w_s,
                        "n_pmh": n_p,
                        "pmh_unw": u_p,
                        "pmh_wgt": w_p,
                    }
                )
    res_df = pd.DataFrame(rows)
    print("\n  --- Social media code 8 (>Once/hr) vs code 1 (Do not use) by sex (Weighted Point Estimates) ---")
    for wave_label in ["Pooled", "2023", "2025"]:
        for sex_lbl in ["Female", "Male"]:
            r1 = res_df[(res_df["wave"] == wave_label) & (res_df["sex"] == sex_lbl) & (res_df["sm_code"] == 1)].iloc[0]
            r8 = res_df[(res_df["wave"] == wave_label) & (res_df["sex"] == sex_lbl) & (res_df["sm_code"] == 8)].iloc[0]
            sad_diff = r8["sad_wgt"] - r1["sad_wgt"]
            sad_ratio = r8["sad_wgt"] / r1["sad_wgt"]
            pmh_diff = r8["pmh_wgt"] - r1["pmh_wgt"]
            pmh_ratio = r8["pmh_wgt"] / r1["pmh_wgt"]
            print(
                f"    [{wave_label:6s}] {sex_lbl:<6s} | "
                f"sad_hopeless: diff={sad_diff:+5.2f} pp, ratio(8/1)={sad_ratio:.2f} | "
                f"pmh(4-5): diff={pmh_diff:+5.2f} pp, ratio(8/1)={pmh_ratio:.2f}"
            )
    return res_df


def compute_spearman_matrix(
    df: pd.DataFrame, cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compute pairwise-complete Spearman rho, p-value, and sample size matrices."""
    rho_df = pd.DataFrame(index=cols, columns=cols, dtype=float)
    p_df = pd.DataFrame(index=cols, columns=cols, dtype=float)
    n_df = pd.DataFrame(index=cols, columns=cols, dtype=int)
    for i, c1 in enumerate(cols):
        for j, c2 in enumerate(cols):
            if i == j:
                valid = df[c1].notna()
                rho_df.loc[c1, c2] = 1.0
                p_df.loc[c1, c2] = 0.0
                n_df.loc[c1, c2] = int(valid.sum())
            elif j > i:
                pair = df[[c1, c2]].dropna()
                n_pair = len(pair)
                res = stats.spearmanr(pair[c1], pair[c2])
                rho_val = float(res.statistic)
                p_val = float(res.pvalue)
                rho_df.loc[c1, c2] = rho_df.loc[c2, c1] = rho_val
                p_df.loc[c1, c2] = p_df.loc[c2, c1] = p_val
                n_df.loc[c1, c2] = n_df.loc[c2, c1] = n_pair
    return rho_df, p_df, n_df


def analyze_missingness_patterns(df: pd.DataFrame) -> None:
    """Check whether missingness in social_media, poor_mental_health, and sleep relates to other vars."""
    print("\n=== Missingness Pattern Diagnostics (MAR/MNAR & Cluster Checks, UNWEIGHTED) ===")
    print(
        "Note: All missing-vs-observed prevalence comparisons and missingness rates below are UNWEIGHTED "
        "(ignore WEIGHT, STRATUM, and PSU)."
    )
    pmh_high = (df["poor_mental_health"] >= 4).where(df["poor_mental_health"].notna())

    for target in ["social_media", "poor_mental_health", "sleep"]:
        print(f"\n  --- Missingness in `{target}` ---")
        for wave_label, sub in [("2023", df[df["year"] == 2023]), ("2025", df[df["year"] == 2025]), ("Pooled", df)]:
            is_miss = sub[target].isna()
            n_miss = int(is_miss.sum())
            pct_miss = n_miss / len(sub) * 100.0
            print(f"    [{wave_label}] total missing: {n_miss}/{len(sub)} ({pct_miss:.2f}%)")

            # Missingness rate by sex
            sex_parts = []
            for s_code, s_lbl in LABELS["sex"].items():
                m = sub["sex"] == s_code
                sex_parts.append(f"{s_lbl}={is_miss[m].mean()*100:.2f}% (n={int(m.sum())})")
            m_sex_na = sub["sex"].isna()
            sex_parts.append(f"Sex_NA={is_miss[m_sex_na].mean()*100:.2f}% (n={int(m_sex_na.sum())})")
            print("      By sex: " + ", ".join(sex_parts))

            # Missingness rate by grade
            grade_parts = []
            for g_code in range(1, 6):
                m = sub["grade"] == g_code
                if int(m.sum()) > 0:
                    grade_parts.append(f"{LABELS['grade'][g_code]}={is_miss[m].mean()*100:.2f}%")
            print("      By grade: " + ", ".join(grade_parts))

            # Compare sad_hopeless, cyberbullied, considered_suicide between observed vs missing
            for cmp_var in ["sad_hopeless", "cyberbullied", "considered_suicide"]:
                obs_grp = sub.loc[~is_miss, cmp_var].dropna()
                mis_grp = sub.loc[is_miss, cmp_var].dropna()
                obs_pct = obs_grp.mean() * 100.0 if len(obs_grp) > 0 else np.nan
                mis_pct = mis_grp.mean() * 100.0 if len(mis_grp) > 0 else np.nan
                print(
                    f"      {cmp_var:18s}: when {target} observed={obs_pct:.2f}% (n={len(obs_grp)}), "
                    f"when missing={mis_pct:.2f}% (n={len(mis_grp)})"
                )

            if target == "social_media":
                obs_p = pmh_high.loc[sub.index[~is_miss]].dropna()
                mis_p = pmh_high.loc[sub.index[is_miss]].dropna()
                print(
                    f"      {'pmh_high (4-5)':18s}: when {target} observed={obs_p.mean()*100:.2f}% (n={len(obs_p)}), "
                    f"when missing={mis_p.mean()*100:.2f}% (n={len(mis_p)})"
                )

            # Cluster-level missingness check by (STRATUM, PSU) within wave
            if wave_label != "Pooled":
                cluster_grp = sub.groupby(["STRATUM", "PSU"])[target]
                cluster_miss = cluster_grp.apply(lambda s: s.isna().mean())
                cluster_size = cluster_grp.size()
                n_clusters = len(cluster_miss)
                n_all_miss = int((cluster_miss == 1.0).sum())
                n_ge50_miss = int((cluster_miss >= 0.5).sum())
                n_rows_in_all_miss = int(cluster_size[cluster_miss == 1.0].sum())
                print(
                    f"      (STRATUM, PSU) cluster check ({n_clusters} clusters): "
                    f"clusters with 100% missing={n_all_miss} ({n_rows_in_all_miss} students), "
                    f"clusters with >=50% missing={n_ge50_miss}"
                )

    # Co-missingness among late-questionnaire items
    print("\n  --- Co-missingness among late-questionnaire items (active_days, social_media, poor_mental_health, sleep) ---")
    late_cols = ["active_days", "social_media", "poor_mental_health", "sleep"]
    for wave_label, sub in [("2023", df[df["year"] == 2023]), ("2025", df[df["year"] == 2025]), ("Pooled", df)]:
        miss_mat = sub[late_cols].isna()
        both_sm_pmh = int((miss_mat["social_media"] & miss_mat["poor_mental_health"]).sum())
        sm_only = int((miss_mat["social_media"] & ~miss_mat["poor_mental_health"]).sum())
        pmh_only = int((~miss_mat["social_media"] & miss_mat["poor_mental_health"]).sum())
        all4_miss = int(miss_mat.all(axis=1).sum())
        print(
            f"    [{wave_label}] both SM & PMH missing={both_sm_pmh} ({both_sm_pmh/len(sub)*100:.2f}%), "
            f"SM-only missing={sm_only}, PMH-only missing={pmh_only}, all 4 late items missing={all4_miss} ({all4_miss/len(sub)*100:.2f}%)"
        )

    # Complete-case counts across core variables (both outcomes together and separately)
    core_both = ["sad_hopeless", "poor_mental_health", "social_media", "sex", "sleep", "cyberbullied", "WEIGHT"]
    core_sad = ["sad_hopeless", "social_media", "sex", "sleep", "cyberbullied", "WEIGHT"]
    core_pmh = ["poor_mental_health", "social_media", "sex", "sleep", "cyberbullied", "WEIGHT"]
    print("\n  --- Complete-case counts across core analysis variables ---")
    for name, cols in [
        ("Both outcomes + predictors (sad_hopeless, poor_mental_health, social_media, sex, sleep, cyberbullied, WEIGHT)", core_both),
        ("sad_hopeless model only (sad_hopeless, social_media, sex, sleep, cyberbullied, WEIGHT)", core_sad),
        ("poor_mental_health model only (poor_mental_health, social_media, sex, sleep, cyberbullied, WEIGHT)", core_pmh),
    ]:
        print(f"    {name}:")
        for wave_label, sub in [("2023", df[df["year"] == 2023]), ("2025", df[df["year"] == 2025]), ("Pooled", df)]:
            cc = int(sub[cols].notna().all(axis=1).sum())
            print(f"      [{wave_label:6s}] complete={cc}/{len(sub)} ({cc/len(sub)*100:.2f}%), dropped={len(sub)-cc} ({(len(sub)-cc)/len(sub)*100:.2f}%)")


def make_figures(
    df: pd.DataFrame,
    sm_prev: pd.DataFrame,
    sm_sex_prev: pd.DataFrame,
    sleep_prev: pd.DataFrame,
    cyber_prev: pd.DataFrame,
    rho_2023: pd.DataFrame,
    rho_2025: pd.DataFrame,
) -> list[Path]:
    """Create 6 publication-quality figures in outputs/figures/."""
    FIG_OUT_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.labelsize": 10,
            "legend.fontsize": 9,
            "figure.dpi": 150,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    saved: list[Path] = []

    from matplotlib.lines import Line2D

    c_2023 = "#1f77b4"
    c_2025 = "#d62728"
    c_female = "#c51b7d"
    c_male = "#2b83ba"

    sm_x = np.arange(1, 9)
    sm_tick_labels_compact = [
        "1\nDo not\nuse",
        "2\nFew\ntimes/mo",
        "3\n~Once\n/wk",
        "4\nFew\ntimes/wk",
        "5\n~Once\n/day",
        "6\nSeveral\n/day",
        "7\n~Once\n/hr",
        "8\n>Once\n/hr",
    ]

    # -------------------------------------------------------------------------
    # Figure 1: Sad/hopeless and Poor mental health by social media (2023 vs 2025)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 6.2), sharey=False)
    fig1_ci_ranges: list[tuple[str, str, float, float]] = []

    for ax, metric_w, metric_u, n_col, ylabel, title in [
        (
            axes[0],
            "sad_wgt",
            "sad_unw",
            "n_sad",
            "Prevalence (%)",
            "Persistent Sadness/Hopelessness (Past 12 Months)",
        ),
        (
            axes[1],
            "pmh_wgt",
            "pmh_unw",
            "n_pmh",
            "Prevalence (%)",
            "Poor Mental Health: Most of the Time / Always (Past 30 Days)",
        ),
    ]:
        n_rows: list[tuple[str, str, list[int]]] = []
        for yr, col, mk in [("2023", c_2023, "o"), ("2025", c_2025, "s")]:
            sub = sm_prev[sm_prev["wave"] == yr].sort_values("code")
            x_vals = sub["code"].to_numpy()
            y_vals = sub[metric_w].to_numpy()
            n_vals = sub[n_col].to_numpy(dtype=int)
            big_idx = np.where(n_vals >= 100)[0].tolist()
            small_idx = np.where(n_vals < 100)[0].tolist()
            ax.plot(
                x_vals,
                y_vals,
                color=col,
                marker=mk,
                markevery=big_idx,
                linewidth=2.2,
                markersize=6,
                markerfacecolor=col,
                markeredgecolor=col,
                label=f"{yr} (weighted)",
                zorder=3,
            )
            if small_idx:
                ax.plot(
                    x_vals[small_idx],
                    y_vals[small_idx],
                    linestyle="None",
                    marker=mk,
                    markersize=6.6,
                    markerfacecolor="white",
                    markeredgecolor=col,
                    markeredgewidth=1.8,
                    zorder=5,
                )
            ax.plot(
                x_vals,
                sub[metric_u].to_numpy(),
                color=col,
                linestyle="--",
                linewidth=1.1,
                alpha=0.65,
                label=f"{yr} (unweighted)",
                zorder=2,
            )
            # 95% design-based CIs (R1-15); x offset keeps the two waves' bars apart
            wave_df = df[df["year"] == int(yr)]
            ind = (
                wave_df["sad_hopeless"]
                if metric_w == "sad_wgt"
                else (wave_df["poor_mental_health"] >= 4).where(wave_df["poor_mental_health"].notna())
            )
            ci = np.array([design_ci_pct(wave_df, wave_df["social_media"] == c, ind) for c in x_vals])
            assert np.all(ci[:, 1] >= 0) and np.allclose(ci[:, 0], y_vals), "CI point != plotted share"
            half = (ci[:, 3] - ci[:, 2]) / 2
            fig1_ci_ranges.append((yr, metric_w, half.min(), half.max()))
            ax.errorbar(
                x_vals + (-0.06 if yr == "2023" else 0.06),
                y_vals,
                yerr=[y_vals - ci[:, 2], ci[:, 3] - y_vals],
                fmt="none",
                ecolor=col,
                elinewidth=1.1,
                capsize=2.5,
                alpha=0.75,
                zorder=4,
            )
            n_rows.append((f"{yr} n", col, n_vals.tolist()))
        ax.set_title(title)
        ax.set_xlabel("Social Media Frequency", labelpad=50)
        ax.set_ylabel(ylabel)
        ax.set_xticks(sm_x)
        ax.set_xticklabels(sm_tick_labels_compact, fontsize=8.2)
        ax.set_xlim(0.45, 8.45)
        ax.set_ylim(0, 62)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(frameon=False, ncol=2)

        trans = ax.get_xaxis_transform()
        for row_idx, (row_lbl, row_col, row_ns) in enumerate(n_rows):
            y_pos_txt = -0.195 - row_idx * 0.055
            ax.text(
                0.42,
                y_pos_txt,
                row_lbl,
                transform=trans,
                ha="right",
                va="top",
                fontsize=7.6,
                color=row_col,
                fontweight="bold",
                clip_on=False,
            )
            for x_v, n_v in zip(sm_x, row_ns):
                ax.text(
                    x_v,
                    y_pos_txt,
                    f"{n_v}",
                    transform=trans,
                    ha="center",
                    va="top",
                    fontsize=7.6,
                    color=row_col,
                    fontweight="bold" if n_v < 100 else "normal",
                    clip_on=False,
                )

    fig.suptitle(
        "Mental Health Outcomes Across Social Media Frequency Levels (YRBS 2023 vs 2025; Weighted, 95% CI)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        "Error bars: 95% CI for weighted shares accounting for PSU clustering "
        "(stratified Taylor linearisation, t with df = #PSU - #strata per wave). "
        "Unweighted cell n shown below x-axis; hollow marker: n < 100.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#333333",
        style="italic",
    )
    fig.tight_layout(rect=[0.03, 0.05, 1, 0.94])
    print("\n=== Figure 1: 95% design-based CI half-widths (percentage points) ===")
    for yr, m, lo_hw, hi_hw in fig1_ci_ranges:
        print(f"  {yr} {m}: {lo_hw:.2f} - {hi_hw:.2f}")
    p1 = FIG_OUT_DIR / "01_mental_health_by_social_media_wave.png"
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # -------------------------------------------------------------------------
    # Figure 2: Mental health by social media split by sex (2023 vs 2025)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.6, 7.2), sharey=False)
    hollow_handle = Line2D(
        [],
        [],
        color="#444444",
        marker="o",
        linestyle="None",
        markersize=6.0,
        markerfacecolor="white",
        markeredgewidth=1.6,
        label="hollow marker: n < 100",
    )
    for ax, metric, n_col, title in [
        (
            axes[0],
            "sad_wgt",
            "n_sad",
            "Persistent Sadness/Hopelessness (Weighted %)",
        ),
        (
            axes[1],
            "pmh_wgt",
            "n_pmh",
            "Poor Mental Health: Most of the Time / Always (Weighted %)",
        ),
    ]:
        n_rows_sex: list[tuple[str, str, list[int]]] = []
        for sex_lbl, short_sex, col in [("Female", "F", c_female), ("Male", "M", c_male)]:
            for yr, ls, mk in [("2023", "--", "o"), ("2025", "-", "s")]:
                sub = sm_sex_prev[
                    (sm_sex_prev["wave"] == yr) & (sm_sex_prev["sex"] == sex_lbl)
                ].sort_values("sm_code")
                x_vals = sub["sm_code"].to_numpy()
                y_vals = sub[metric].to_numpy()
                n_vals = sub[n_col].to_numpy(dtype=int)
                big_idx = np.where(n_vals >= 100)[0].tolist()
                small_idx = np.where(n_vals < 100)[0].tolist()
                ax.plot(
                    x_vals,
                    y_vals,
                    color=col,
                    linestyle=ls,
                    marker=mk,
                    markevery=big_idx,
                    linewidth=2.0,
                    markersize=5.6,
                    markerfacecolor=col,
                    markeredgecolor=col,
                    label=f"{sex_lbl} {yr}",
                    zorder=3,
                )
                if small_idx:
                    ax.plot(
                        x_vals[small_idx],
                        y_vals[small_idx],
                        linestyle="None",
                        marker=mk,
                        markersize=6.4,
                        markerfacecolor="white",
                        markeredgecolor=col,
                        markeredgewidth=1.8,
                        zorder=5,
                    )
                n_rows_sex.append((f"{short_sex} {yr[2:]} n", col, n_vals.tolist()))
        ax.set_title(title)
        ax.set_xlabel("Social Media Frequency", labelpad=76)
        ax.set_ylabel("Weighted Prevalence (%)")
        ax.set_xticks(sm_x)
        ax.set_xticklabels(sm_tick_labels_compact, fontsize=8.2)
        ax.set_xlim(0.45, 8.45)
        ax.set_ylim(0, 76)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        handles, labels_leg = ax.get_legend_handles_labels()
        handles.append(hollow_handle)
        labels_leg.append("hollow marker: n < 100")
        ax.legend(handles, labels_leg, frameon=False, ncol=2, loc="upper right")

        trans = ax.get_xaxis_transform()
        for row_idx, (row_lbl, row_col, row_ns) in enumerate(n_rows_sex):
            y_pos_txt = -0.185 - row_idx * 0.045
            ax.text(
                0.42,
                y_pos_txt,
                row_lbl,
                transform=trans,
                ha="right",
                va="top",
                fontsize=7.5,
                color=row_col,
                fontweight="bold",
                clip_on=False,
            )
            for x_v, n_v in zip(sm_x, row_ns):
                ax.text(
                    x_v,
                    y_pos_txt,
                    f"{n_v}",
                    transform=trans,
                    ha="center",
                    va="top",
                    fontsize=7.5,
                    color=row_col,
                    fontweight="bold" if n_v < 100 else "normal",
                    clip_on=False,
                )

    fig.suptitle(
        "Mental Health by Social Media Frequency Split by Sex (YRBS 2023 vs 2025; Weighted Point Estimates)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.010,
        "Unweighted cell n shown below x-axis (bold: n < 100); hollow marker: n < 100.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#333333",
        style="italic",
    )
    fig.tight_layout(rect=[0.03, 0.045, 1, 0.945])
    p2 = FIG_OUT_DIR / "02_mental_health_by_social_media_sex.png"
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # -------------------------------------------------------------------------
    # Figure 3: Mental health by school-night sleep hours (2023 vs 2025)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.4), sharey=False)
    sl_x = np.arange(1, 8)
    sl_tick_labels = [LABELS["sleep"][k] for k in sl_x]

    for ax, metric, n_col, title in [
        (axes[0], "sad_wgt", "n_sad", "Persistent Sadness/Hopelessness (Weighted %)"),
        (axes[1], "pmh_wgt", "n_pmh", "Poor Mental Health: Most/Always (Weighted %)"),
    ]:
        for yr, col, mk in [("2023", c_2023, "o"), ("2025", c_2025, "s")]:
            sub = sleep_prev[sleep_prev["wave"] == yr].sort_values("code")
            x_vals = sub["code"].to_numpy()
            y_vals = sub[metric].to_numpy()
            n_vals = sub[n_col].to_numpy(dtype=int)
            big_idx = np.where(n_vals >= 100)[0].tolist()
            small_idx = np.where(n_vals < 100)[0].tolist()
            ax.plot(
                x_vals,
                y_vals,
                color=col,
                marker=mk,
                markevery=big_idx,
                linewidth=2.2,
                markersize=6.5,
                markerfacecolor=col,
                markeredgecolor=col,
                label=f"{yr}",
                zorder=3,
            )
            if small_idx:
                ax.plot(
                    x_vals[small_idx],
                    y_vals[small_idx],
                    linestyle="None",
                    marker=mk,
                    markersize=7.0,
                    markerfacecolor="white",
                    markeredgecolor=col,
                    markeredgewidth=1.8,
                    zorder=5,
                )
            for x_val, y_val, n_val in zip(x_vals, y_vals, n_vals):
                if yr == "2023":
                    y_off, va = 9, "bottom"
                else:
                    y_off, va = -9, "top"
                ax.annotate(
                    f"{y_val:.1f}%\n(n={n_val})",
                    (x_val, y_val),
                    textcoords="offset points",
                    xytext=(0, y_off),
                    ha="center",
                    va=va,
                    fontsize=7.5,
                    color=col,
                    linespacing=1.05,
                    bbox=dict(
                        boxstyle="round,pad=0.12",
                        facecolor="white",
                        edgecolor="none",
                        alpha=0.82,
                    ),
                    zorder=4,
                )
        ax.set_title(title)
        ax.set_xlabel("School-Night Sleep Duration")
        ax.set_ylabel("Weighted Prevalence (%)")
        ax.set_xticks(sl_x)
        ax.set_xticklabels(sl_tick_labels)
        ax.set_xlim(0.55, 7.45)
        ax.set_ylim(0, 78)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(frameon=False)

    fig.suptitle(
        "Mental Health Outcomes by School-Night Sleep Duration (YRBS 2023 vs 2025; Weighted Point Estimates)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.text(
        0.5,
        0.012,
        "Unweighted cell n shown next to each point; hollow marker: n < 100.",
        ha="center",
        va="bottom",
        fontsize=8.8,
        color="#333333",
        style="italic",
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.935])
    p3 = FIG_OUT_DIR / "03_mental_health_by_sleep.png"
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # -------------------------------------------------------------------------
    # Figure 4: Mental health outcomes by cyberbullying status (2023 vs 2025)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8), sharey=True)
    x_pos = np.arange(2)
    bar_w = 0.34
    for ax, yr in zip(axes, ["2023", "2025"]):
        sub = cyber_prev[cyber_prev["wave"] == yr].sort_values("code")
        sad_vals = sub["sad_wgt"].to_numpy()
        pmh_vals = sub["pmh_wgt"].to_numpy()

        b1 = ax.bar(x_pos - bar_w / 2, sad_vals, width=bar_w, color="#e66101", label="Sad/Hopeless (>=2 wks)")
        b2 = ax.bar(x_pos + bar_w / 2, pmh_vals, width=bar_w, color="#5e3c99", label="Poor Mental Health (Most/Always)")

        for bars in (b1, b2):
            for bar in bars:
                h = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    h + 1.2,
                    f"{h:.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
        ax.set_title(f"YRBS {yr}")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(["Not Cyberbullied (0)", "Cyberbullied (1)"])
        ax.set_ylabel("Weighted Prevalence (%)")
        ax.set_ylim(0, 82)
        ax.grid(axis="y", linestyle=":", alpha=0.6)
        ax.legend(frameon=False, loc="upper left")

    fig.suptitle(
        "Mental Health Outcomes by Electronic Bullying Status (YRBS 2023 vs 2025; Weighted Point Estimates)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    p4 = FIG_OUT_DIR / "04_mental_health_by_cyberbullying.png"
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # -------------------------------------------------------------------------
    # Figure 5: Missingness (%) per variable by wave
    # -------------------------------------------------------------------------
    check_cols = [c for c in ORDERED_COLS if c != "year"]
    miss_2023 = df[df["year"] == 2023][check_cols].isna().mean() * 100.0
    miss_2025 = df[df["year"] == 2025][check_cols].isna().mean() * 100.0

    fig, ax = plt.subplots(figsize=(10.5, 5.5))
    y_pos = np.arange(len(check_cols))
    h = 0.38
    b_23 = ax.barh(y_pos + h / 2, miss_2023.values, height=h, color=c_2023, label="2023 (n=20,103)")
    b_25 = ax.barh(y_pos - h / 2, miss_2025.values, height=h, color=c_2025, label="2025 (n=10,710)")

    for bars in (b_23, b_25):
        for bar in bars:
            w = bar.get_width()
            ax.text(
                w + 0.35,
                bar.get_y() + bar.get_height() / 2,
                f"{w:.1f}%",
                va="center",
                ha="left",
                fontsize=8.2,
            )

    ax.set_yticks(y_pos)
    ax.set_yticklabels(check_cols)
    ax.invert_yaxis()
    ax.set_xlabel("Missing Values (%)")
    ax.set_title("Missingness Percentage by Variable and Survey Wave (YRBS 2023 vs 2025)")
    max_m = max(float(miss_2023.max()), float(miss_2025.max()))
    ax.set_xlim(0, max_m + 5.5)
    ax.grid(axis="x", linestyle=":", alpha=0.6)
    ax.legend(frameon=False, loc="lower right")
    fig.tight_layout()
    p5 = FIG_OUT_DIR / "05_missingness_by_wave.png"
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # -------------------------------------------------------------------------
    # Figure 6: Spearman correlation heatmap (2023 vs 2025 side-by-side)
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.8))
    short_names = [
        "social_media",
        "poor_mh",
        "sleep",
        "active_days",
        "age",
        "cyberbullied",
        "sad_hopeless",
        "suicide_idea",
        "sex (1F/2M)",
    ]
    im = None
    for ax, mat, yr_lbl in [(axes[0], rho_2023, "YRBS 2023"), (axes[1], rho_2025, "YRBS 2025")]:
        vals = mat.to_numpy(dtype=float)
        im = ax.imshow(vals, cmap="RdBu_r", vmin=-0.55, vmax=0.55, aspect="equal")
        ax.set_title(f"Spearman Correlations — {yr_lbl}")
        ax.set_xticks(np.arange(len(short_names)))
        ax.set_yticks(np.arange(len(short_names)))
        ax.set_xticklabels(short_names, rotation=38, ha="right", fontsize=8.8)
        ax.set_yticklabels(short_names, fontsize=8.8)
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                v = vals[i, j]
                txt_color = "white" if abs(v) >= 0.35 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", color=txt_color, fontsize=8)

    fig.subplots_adjust(right=0.90, wspace=0.35, top=0.88, bottom=0.20)
    cbar_ax = fig.add_axes([0.92, 0.22, 0.018, 0.64])
    cbar = fig.colorbar(im, cax=cbar_ax)
    cbar.set_label("Spearman rho")
    fig.suptitle(
        "Pairwise-Complete Spearman Rank Correlations (unweighted) Across Waves (YRBS 2023 vs 2025)",
        fontsize=12.5,
        fontweight="bold",
        y=0.96,
    )
    p6 = FIG_OUT_DIR / "06_spearman_heatmap.png"
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved


def main() -> None:
    print("====================================================================")
    print("CDC YRBS 2023 & 2025 EXPLORATORY DATA ANALYSIS")
    print("====================================================================")

    # 1. Load waves with SAS verification
    df_2023, oor_2023 = load_wave(2023)
    df_2025, oor_2025 = load_wave(2025)
    df = pd.concat([df_2023, df_2025], ignore_index=True)

    if (len(df_2023), len(df_2025), len(df)) != (20103, 10710, 30813):
        raise ValueError(f"Unexpected row counts 2023/2025/total: {len(df_2023)}/{len(df_2025)}/{len(df)}")

    # Save combined CSV for downstream analyst
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = DATA_OUT_DIR / "yrbs_2023_2025.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved combined dataset to: {csv_path.relative_to(ROOT)} (rows={len(df)}, cols={df.shape[1]})")

    # 2. Shapes, dtypes, head
    print("\n=== Dataset Shapes ===")
    print(f"  2023 shape:     {df_2023.shape}")
    print(f"  2025 shape:     {df_2025.shape}")
    print(f"  Combined shape: {df.shape}")

    print("\n=== Dtypes (Combined) ===")
    for col, dt in df.dtypes.items():
        print(f"  {col:20s}: {dt}")

    print("\n=== Head (first 5 rows of combined dataset) ===")
    print(df.head(5).to_string())

    # 3. Missing counts and percentages per variable per wave and pooled
    print("\n=== Missing Counts and Percentages ===")
    print(
        f"  {'Variable':<20s} | {'2023_n':>6s} {'2023_%':>7s} | "
        f"{'2025_n':>6s} {'2025_%':>7s} | {'Pool_n':>6s} {'Pool_%':>7s}"
    )
    for col in ORDERED_COLS:
        m23 = int(df_2023[col].isna().sum())
        p23 = m23 / len(df_2023) * 100.0
        m25 = int(df_2025[col].isna().sum())
        p25 = m25 / len(df_2025) * 100.0
        mp = int(df[col].isna().sum())
        pp = mp / len(df) * 100.0
        print(
            f"  {col:<20s} | {m23:6d} {p23:6.2f}% | "
            f"{m25:6d} {p25:6.2f}% | {mp:6d} {pp:6.2f}%"
        )

    # Check rows where all 10 questionnaire items are missing
    for lbl, sub in [("2023", df_2023), ("2025", df_2025), ("Pooled", df)]:
        all_q_na = int(sub[CATEGORICAL_ORDINAL_VARS].isna().all(axis=1).sum())
        print(f"  Rows with all 10 questionnaire items missing [{lbl}]: {all_q_na}")

    # 4. Duplicates
    print("\n=== Duplicate Row Checks ===")
    for lbl, sub in [("2023", df_2023), ("2025", df_2025), ("Pooled", df)]:
        dup_all = int(sub.duplicated().sum())
        dup_q = int(sub.duplicated(subset=CATEGORICAL_ORDINAL_VARS).sum())
        print(
            f"  [{lbl:6s}] Exact duplicates (all 14 cols): {dup_all} ({dup_all/len(sub)*100:.2f}%) | "
            f"Same 10-item response profile: {dup_q} ({dup_q/len(sub)*100:.2f}%)"
        )

    # 5. Out-of-range code checks (IQR not meaningful for categorical/ordinal codes)
    print("\n=== Out-of-Range Code & Design Field Checks ===")
    print("  Note: All questionnaire items are categorical/ordinal codes; IQR outlier rules are not meaningful.")
    for yr, oor, sub in [(2023, oor_2023, df_2023), (2025, oor_2025, df_2025)]:
        total_oor = sum(len(v) for v in oor.values())
        w_nonpos = int((sub["WEIGHT"] <= 0).sum())
        s_nonpos = int((sub["STRATUM"] <= 0).sum())
        p_nonpos = int((sub["PSU"] <= 0).sum())
        print(
            f"  [{yr}] Out-of-range raw tokens across all variables: {total_oor} | "
            f"WEIGHT<=0: {w_nonpos}, STRATUM<=0: {s_nonpos}, PSU<=0: {p_nonpos}"
        )
        if total_oor > 0:
            for k, v in oor.items():
                if v:
                    print(f"    {k}: {len(v)} tokens, sample={v[:5]}")

    # 6. WEIGHT & complex survey design summary
    print("\n=== WEIGHT & Survey Design Summary ===")
    for lbl, sub in [("2023", df_2023), ("2025", df_2025), ("Pooled", df)]:
        w = sub["WEIGHT"].dropna()
        w_sum = float(w.sum())
        n_eff = float((w_sum ** 2) / np.sum(w.to_numpy() ** 2))
        q = np.percentile(w, [0, 5, 25, 50, 75, 95, 99, 100])
        n_strata = int(sub["STRATUM"].nunique(dropna=True))
        n_psu = int(sub["PSU"].nunique(dropna=True))
        # Unique (year, STRATUM, PSU) for pooled
        n_yr_psu = int(sub[["year", "STRATUM", "PSU"]].drop_duplicates().shape[0])
        print(
            f"  [{lbl:6s}] n={len(w)}, missing={int(sub['WEIGHT'].isna().sum())}, sum={w_sum:.2f}, "
            f"mean={w.mean():.4f}, std={w.std(ddof=1):.4f}, "
            f"min={q[0]:.4f}, p5={q[1]:.4f}, p25={q[2]:.4f}, median={q[3]:.4f}, "
            f"p75={q[4]:.4f}, p95={q[5]:.4f}, p99={q[6]:.4f}, max={q[7]:.4f}, "
            f"max/min={q[7]/q[0]:.2f}x"
        )
        print(
            f"           Kish n_eff={n_eff:.1f} ({n_eff/len(w)*100:.1f}% of n), "
            f"unique STRATUM={n_strata}, unique PSU={n_psu}, unique (year,STRATUM,PSU)={n_yr_psu}"
        )

    # 7. Value counts with % for every variable
    print("\n=== Value Counts (Valid % and Total %) for Every Variable ===")
    for col in CATEGORICAL_ORDINAL_VARS:
        print(f"\n  --- {col} ---")
        print(
            f"  {'Code':>4s}  {'Label':<16s} | {'2023_n':>6s} {'2023_v%':>7s} | "
            f"{'2025_n':>6s} {'2025_v%':>7s} | {'Pool_n':>6s} {'Pool_v%':>7s} {'Pool_t%':>7s}"
        )
        codes = sorted(LABELS[col].keys())
        n23_v = int(df_2023[col].notna().sum())
        n25_v = int(df_2025[col].notna().sum())
        np_v = int(df[col].notna().sum())
        vc23 = df_2023[col].value_counts()
        vc25 = df_2025[col].value_counts()
        vcp = df[col].value_counts()
        for code in codes:
            c23 = int(vc23.get(float(code), 0))
            c25 = int(vc25.get(float(code), 0))
            cp = int(vcp.get(float(code), 0))
            print(
                f"  {code:4d}  {LABELS[col][code]:<16s} | {c23:6d} {c23/n23_v*100:6.2f}% | "
                f"{c25:6d} {c25/n25_v*100:6.2f}% | {cp:6d} {cp/np_v*100:6.2f}% {cp/len(df)*100:6.2f}%"
            )
        m23 = int(df_2023[col].isna().sum())
        m25 = int(df_2025[col].isna().sum())
        mp = int(df[col].isna().sum())
        print(
            f"  {'NaN':>4s}  {'Missing':<16s} | {m23:6d} {m23/len(df_2023)*100:6.2f}%t| "
            f"{m25:6d} {m25/len(df_2025)*100:6.2f}%t| {mp:6d} {'':>7s} {mp/len(df)*100:6.2f}%"
        )

    # 8. Overall outcome prevalences
    print("\n=== Overall Outcome Prevalences (Unweighted vs WEIGHT-weighted) ===")
    print("Note: WEIGHT-weighted % are point estimates only (no design-based SE).")
    for lbl, sub in [("2023", df_2023), ("2025", df_2025), ("Pooled", df)]:
        pmh_h = (sub["poor_mental_health"] >= 4).where(sub["poor_mental_health"].notna())
        n_s, u_s, w_s = weighted_prevalence(sub, sub["sad_hopeless"])
        n_p, u_p, w_p = weighted_prevalence(sub, pmh_h)
        n_su, u_su, w_su = weighted_prevalence(sub, sub["considered_suicide"])
        n_cb, u_cb, w_cb = weighted_prevalence(sub, sub["cyberbullied"])
        print(
            f"  [{lbl:6s}] sad_hopeless:       n={n_s:5d}, unw={u_s:5.2f}%, wgt={w_s:5.2f}% | "
            f"pmh(4-5): n={n_p:5d}, unw={u_p:5.2f}%, wgt={w_p:5.2f}%"
        )
        print(
            f"           considered_suicide: n={n_su:5d}, unw={u_su:5.2f}%, wgt={w_su:5.2f}% | "
            f"cyberbullied: n={n_cb:5d}, unw={u_cb:5.2f}%, wgt={w_cb:5.2f}%"
        )

    # 9. Prevalence breakdowns
    sm_prev = print_prevalence_table(df, "social_media", "Prevalence by social_media (Q1 & Q5)")
    _ = print_prevalence_table(df, "sex", "Prevalence by sex (Q3 & Q5)")
    sm_sex_prev = print_social_media_by_sex(df)
    sleep_prev = print_prevalence_table(df, "sleep", "Prevalence by sleep (Q4 & Q5)")
    cyber_prev = print_prevalence_table(df, "cyberbullied", "Prevalence by cyberbullied (Q4 & Q5)")

    # 10. Spearman correlations
    corr_cols = [
        "social_media",
        "poor_mental_health",
        "sleep",
        "active_days",
        "age",
        "cyberbullied",
        "sad_hopeless",
        "considered_suicide",
        "sex",
    ]
    print("\n=== Spearman Rank Correlations (Pairwise-Complete, UNWEIGHTED) ===")
    print(
        "Note: All Spearman rho values are UNWEIGHTED; printed p-values are naive "
        "(ignore WEIGHT, STRATUM, and PSU) and are NOT for formal inference."
    )
    print("Note: sex is coded 1=Female, 2=Male (negative rho with MH means higher MH burden in females).")
    rho_mats = {}
    for lbl, sub in [("Pooled", df), ("2023", df_2023), ("2025", df_2025)]:
        rho_m, p_m, n_m = compute_spearman_matrix(sub, corr_cols)
        rho_mats[lbl] = (rho_m, p_m, n_m)
        print(f"\n  [{lbl}] Spearman rho matrix:")
        print(rho_m.round(4).to_string())
        print(f"\n  [{lbl}] Key correlations with mental health outcomes (rho, p, n):")
        for outcome in ["sad_hopeless", "poor_mental_health", "considered_suicide"]:
            parts = []
            for pred in ["social_media", "sleep", "cyberbullied", "active_days", "age", "sex"]:
                r_val = rho_m.loc[pred, outcome]
                p_val = p_m.loc[pred, outcome]
                n_val = int(n_m.loc[pred, outcome])
                parts.append(f"{pred}={r_val:+.4f} (p={p_val:.2e}, n={n_val})")
            print(f"    {outcome:18s}: " + " | ".join(parts))

    # Spearman correlations between social_media and mental health stratified by sex (Q3)
    print("\n  --- Spearman rho(social_media, outcome) stratified by sex (Q3; UNWEIGHTED, naive p-values) ---")
    for lbl, sub in [("Pooled", df), ("2023", df_2023), ("2025", df_2025)]:
        for sex_code, sex_lbl in [(1, "Female"), (2, "Male")]:
            g = sub[sub["sex"] == sex_code]
            parts = []
            for outcome in ["sad_hopeless", "poor_mental_health", "considered_suicide"]:
                pair = g[["social_media", outcome]].dropna()
                res = stats.spearmanr(pair["social_media"], pair[outcome])
                parts.append(f"{outcome}={res.statistic:+.4f} (p={res.pvalue:.2e}, n={len(pair)})")
            print(f"    [{lbl:6s}] {sex_lbl:<6s}: " + " | ".join(parts))

    # 11. Missingness pattern diagnostics
    analyze_missingness_patterns(df)

    # 12. Generate figures
    fig_paths = make_figures(
        df=df,
        sm_prev=sm_prev,
        sm_sex_prev=sm_sex_prev,
        sleep_prev=sleep_prev,
        cyber_prev=cyber_prev,
        rho_2023=rho_mats["2023"][0],
        rho_2025=rho_mats["2025"][0],
    )
    print("\n=== Figures Saved ===")
    for fp in fig_paths:
        print(f"  {fp.relative_to(ROOT)}")

    print("\nEDA completed successfully.")


if __name__ == "__main__":
    main()

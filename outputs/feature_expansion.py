"""Feature-Expansion Experiment for CDC YRBS 2023 (Nested Grouped CV) & 2025 (Temporal Transfer).

Tests whether predictive ROC-AUC rises substantially when adding harmonised survey features
(information) rather than increasing model flexibility on the 6 base features.

Architecture & guarantees:
  - Reuses eda.parse_sas_input / eda.load_wave, analysis.load_and_prepare,
    model_compare helpers, and model_compare_extra.TorchMLPClassifier without editing them.
  - Proves exact row-by-row alignment (assert) between the raw .dat files and
    outputs/data/yrbs_2023_2025.csv across all 30813 rows and 14 base columns.
  - Programmatically verifies SAS labels, Formats-Program response-code dicts, and observed
    .dat code sets across 2023 and 2025 for all 10 candidate new features; drops any item
    whose codes or wording differ across waves (RACEETH: 8 codes in 2023 vs 9 renumbered
    codes in 2025 -> dropped; 9 harmonised new features kept -> 6 + 9 = 15 total features).
  - Encodes missing values in new features as an explicit "missing" category so the exact
    base complete-case rows are preserved (n=13351 / 10958 in 2023; n=8071 / 7235 in 2025).
  - Enforces target-leakage guards (asserts no mental-health/suicide items in X) and runs
    a univariate 2023 weighted ROC-AUC tripwire (flag > 0.80) per kept new feature.
  - Runs the exact same nested grouped CV as model_compare.py (outer 5x3 StratifiedGroupKFold
    with seeds 42-44, inner 3-fold StratifiedGroupKFold with seed=rep_seed*100+split,
    scoring=weighted ROC-AUC, WEIGHT as sample_weight, all preprocessing inside Pipelines):
      B6  : Unpenalized LR on the 6 base features (asserts exact reproduction of 0.7458 / 0.7053)
      B16 : Unpenalized LR on 6 base + 9 kept new features (15 features, one-hot incl. missing)
      L16 : L2 LR on 15 features (StandardScaler; C in {0.001, 0.01, 0.1, 1, 10})
      G16 : LightGBM on 15 features (ordinal + nominal categoricals, missing as code 0;
            num_leaves {2,3,7,15} x lr {0.01,0.03,0.1} x n_estimators {100,300}; n_jobs=1)
      N16 : Torch MLP on 15 features (epochs {10,15,25} x wd {1e-3,1e-2} x sizes {(32,16),(64,32)})
  - Computes train-fold vs test-fold weighted ROC-AUC (overfitting gap), 2025 out-of-time
    transfer (asserting B6 reproduces 0.7201 / 0.7002), 2025 permutation importance for B16
    and G16 (30 repeats), and saves outputs/figures/13_feature_expansion.png.

Run from workspace root:
    python outputs/feature_expansion.py
"""

from __future__ import annotations

import itertools
import re
import sys
import time
import warnings
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Import reviewed helpers without modifying existing scripts
SCRIPT_DIR = Path(__file__).resolve().parent
ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import FIG_DIR, SEED, SM_GRP_ORDER, load_and_prepare  # noqa: E402
from eda import load_wave, parse_sas_input  # noqa: E402
from model_compare import (  # noqa: E402
    BASE_FEATURES,
    N_INNER_SPLITS,
    N_OUTER_SPLITS,
    OUTCOMES,
    OUTER_SEEDS,
    PERM_REPEATS,
    LinearFeatureDeriver,
    compute_metrics,
    make_ohe_transformer,
    params_to_str,
    prepare_outcome_data,
)
from model_compare_extra import TorchMLPClassifier  # noqa: E402

# Reproducibility & thread setup
np.random.seed(SEED)
torch.set_num_threads(4)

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

BASE_FEATURE_LABELS = {
    "social_media": "Social media",
    "sex_f": "Sex (Female)",
    "sleep": "Sleep duration",
    "cyberbullied": "Cyberbullied",
    "grade": "Grade",
    "active_days": "Active days",
}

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

# Reference values for B6 (must reproduce model_compare.py exactly)
REF_CV_AUC_W = {"sad_hopeless": 0.7458, "pmh_high": 0.7053}
REF_2025_AUC_W = {"sad_hopeless": 0.7201, "pmh_high": 0.7002}
REF_2025_OE_W = {"sad_hopeless": 0.8431, "pmh_high": 0.8151}

MODEL_SPECS = [
    ("B6", "B6. LR (6 base)", "linear6"),
    ("B16", "B16. LR (6+9 unpen.)", "linear15"),
    ("L16", "L16. LR L2 (6+9)", "linear15"),
    ("G16", "G16. LightGBM (6+9)", "tree15"),
    ("N16", "N16. MLP (6+9)", "neural15"),
]

PARAM_GRIDS: dict[str, dict[str, list]] = {
    "L16": {
        "clf__C": [0.001, 0.01, 0.1, 1.0, 10.0],
    },
    "G16": {
        "clf__num_leaves": [2, 3, 7, 15],
        "clf__learning_rate": [0.01, 0.03, 0.1],
        "clf__n_estimators": [100, 300],
    },
    "N16": {
        "clf__epochs": [10, 15, 25],
        "clf__weight_decay": [1e-3, 1e-2],
        "clf__hidden_sizes": [(32, 16), (64, 32)],
    },
}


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
    assert len(df_csv) == len(df_rebuilt) == 30813
    for col in w23.columns:
        assert np.array_equal(
            df_csv[col].to_numpy(), df_rebuilt[col].to_numpy(), equal_nan=True
        ), f"Row-by-row alignment mismatch on base column '{col}'!"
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
    assert len(lines23) == 20103 and len(lines25) == 10710

    m23 = (df_csv["year"] == 2023).to_numpy()
    m25 = (df_csv["year"] == 2025).to_numpy()

    kept_specs: list[dict] = []
    dropped_specs: list[dict] = []

    print("\n--- Candidate New Features Harmonisation Check (10 pre-specified items) ---")
    for name, disp_lbl, sas23, sas25, kind in CANDIDATE_NEW_FEATURES:
        # Target-leakage guard on SAS IDs & labels
        assert sas23.upper() not in FORBIDDEN_SAS_2023, f"Leakage SAS var 2023: {sas23}"
        assert sas25.upper() not in FORBIDDEN_SAS_2025, f"Leakage SAS var 2025: {sas25}"
        assert name not in FORBIDDEN_COL_NAMES, f"Leakage column name: {name}"

        s23, w23_len = pos23[sas23.upper()]
        s25, w25_len = pos25[sas25.upper()]
        l23 = lbl23.get(sas23.upper(), "")
        l25 = lbl25.get(sas25.upper(), "")
        for bad_kw in FORBIDDEN_LABEL_SUBSTRINGS:
            assert bad_kw not in l23.lower(), f"Leakage keyword '{bad_kw}' in 2023 label '{l23}'"
            assert bad_kw not in l25.lower(), f"Leakage keyword '{bad_kw}' in 2025 label '{l25}'"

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

    # Strict asserts on harmonisation outcome
    assert [d["name"] for d in dropped_specs] == ["raceeth"], (
        f"Unexpected dropped features: {[d['name'] for d in dropped_specs]}"
    )
    assert len(kept_specs) == 9, f"Expected 9 kept new features, got {len(kept_specs)}"
    for spec in kept_specs:
        assert spec["fmt23"] == spec["fmt25"]
        assert spec["obs23"] == spec["obs25"]

    print(
        f"\n[ASSERT PASSED] Kept {len(kept_specs)}/10 new features "
        f"(total active features = {len(BASE_FEATURES) + len(kept_specs)}); dropped: {[d['name'] for d in dropped_specs]}."
    )
    return df_csv, kept_specs, dropped_specs


def prepare_expanded_outcome_data(
    df: pd.DataFrame,
    outcome: str,
    year: int,
    expected_n: int,
    kept_names: list[str],
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return expanded (X, y, w, groups) on exact same complete-case rows as model_compare."""
    X_base, y_base, w_base, g_base = prepare_outcome_data(df, outcome, year, expected_n)

    sub = df[df["year"] == year].copy()
    base_req = [outcome] + BASE_FEATURES + ["sm_grp", "active_d", "WEIGHT", "cluster"]
    d = sub[base_req + kept_names].dropna(subset=base_req).reset_index(drop=True)
    assert len(d) == expected_n, f"Row count mismatch: {len(d)} vs {expected_n}"

    # Prove 100% identical rows and values to model_compare.prepare_outcome_data
    for col in BASE_FEATURES:
        assert np.array_equal(d[col].to_numpy(dtype=float), X_base[col].to_numpy(dtype=float))
    assert np.array_equal(d[outcome].astype(int).to_numpy(), y_base)
    assert np.array_equal(d["WEIGHT"].to_numpy(dtype=float), w_base)
    assert np.array_equal(d["cluster"].to_numpy(), g_base)

    # Leakage guard on feature matrix columns
    all_feat_cols = BASE_FEATURES + kept_names
    assert set(all_feat_cols).isdisjoint(FORBIDDEN_COL_NAMES), (
        f"Forbidden target/leakage column found in feature matrix: {set(all_feat_cols) & FORBIDDEN_COL_NAMES}"
    )

    X = d[all_feat_cols].copy()
    for col in kept_names:
        assert X[col].isna().sum() == 0, f"Unexpected NaN in new feature '{col}' (should be 'missing')"

    return X, y_base, w_base, g_base


class ExpandedLinearDeriver(BaseEstimator, TransformerMixin):
    """Stateless transformer deriving linear features for 6 base + 9 kept new features."""

    def __init__(self, new_cols: tuple[str, ...]):
        self.new_cols = new_cols

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        base_df = LinearFeatureDeriver().transform(X[BASE_FEATURES])
        for col in self.new_cols:
            base_df[col] = X[col].astype(str).to_numpy()
        return base_df


class ExpandedTreePreprocessor(BaseEstimator, TransformerMixin):
    """Pipeline preprocessor for LightGBM on 6 base + 9 kept new features.

    - Base 6 features: exact same float64 ordinal/binary coding as model_compare.py.
    - New ordinal/binary features: integer codes (0 = 'missing', 1..K = raw code).
    - New nominal features (sex_identity, unstable_housing): pandas CategoricalDtype
      learned strictly on training data during fit() (code 0 = 'missing', 1..K = raw code),
      so LightGBM uses optimal unordered categorical splits without test-fold leakage.
    """

    def __init__(self, new_cols: tuple[str, ...], nominal_cols: tuple[str, ...]):
        self.new_cols = new_cols
        self.nominal_cols = nominal_cols

    def _to_int_array(self, s: pd.Series) -> np.ndarray:
        vals = s.astype(str).to_numpy()
        out = np.empty(len(vals), dtype=np.int32)
        for i, v in enumerate(vals):
            out[i] = 0 if v == "missing" else int(v)
        return out

    def fit(self, X: pd.DataFrame, y=None):
        self.cat_dtypes_: dict[str, pd.CategoricalDtype] = {}
        for col in self.nominal_cols:
            codes = self._to_int_array(X[col])
            cats = sorted(np.unique(codes).tolist())
            self.cat_dtypes_[col] = pd.CategoricalDtype(categories=cats, ordered=False)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        data: dict[str, object] = {}
        for col in BASE_FEATURES:
            data[col] = X[col].to_numpy(dtype=np.float64)
        for col in self.new_cols:
            codes = self._to_int_array(X[col])
            if col in self.cat_dtypes_:
                data[col] = pd.Categorical(codes, dtype=self.cat_dtypes_[col])
            else:
                data[col] = codes.astype(np.float64)
        return pd.DataFrame(data, index=X.index)


def make_expanded_ohe_transformer(new_cols: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["sm_grp", "sleep", "grade"] + list(new_cols),
            ),
            ("num", "passthrough", ["sex_f", "cyberbullied", "active_d"]),
        ],
        verbose_feature_names_out=False,
    )


class Base6Selector(BaseEstimator, TransformerMixin):
    """Select only the 6 base features for B6 so all models share the same 15-col input X."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        return X[BASE_FEATURES]


def build_model_and_grid(
    model_key: str, kept_names: list[str], nominal_names: list[str]
) -> tuple[Pipeline, list[dict]]:
    """Build unfitted Pipeline and ordered hyperparameter grid for B6, B16, L16, G16, N16."""
    if model_key == "B6":
        pipe = Pipeline(
            [
                ("sel6", Base6Selector()),
                ("derive", LinearFeatureDeriver()),
                ("pre", make_ohe_transformer()),
                (
                    "clf",
                    LogisticRegression(
                        C=np.inf,
                        solver="lbfgs",
                        tol=1e-8,
                        max_iter=2000,
                    ),
                ),
            ]
        )
        return pipe, [{}]

    if model_key == "B16":
        pipe = Pipeline(
            [
                ("derive", ExpandedLinearDeriver(tuple(kept_names))),
                ("pre", make_expanded_ohe_transformer(kept_names)),
                (
                    "clf",
                    LogisticRegression(
                        C=np.inf,
                        solver="lbfgs",
                        tol=1e-8,
                        max_iter=3000,
                    ),
                ),
            ]
        )
        return pipe, [{}]

    if model_key == "L16":
        pipe = Pipeline(
            [
                ("derive", ExpandedLinearDeriver(tuple(kept_names))),
                ("pre", make_expanded_ohe_transformer(kept_names)),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        l1_ratio=0.0,
                        solver="lbfgs",
                        tol=1e-6,
                        max_iter=2000,
                    ),
                ),
            ]
        )
        grid = [{"clf__C": c} for c in PARAM_GRIDS["L16"]["clf__C"]]
        return pipe, grid

    if model_key == "G16":
        pipe = Pipeline(
            [
                ("pre", ExpandedTreePreprocessor(tuple(kept_names), tuple(nominal_names))),
                (
                    "clf",
                    LGBMClassifier(
                        min_child_samples=50,
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        n_jobs=1,
                        random_state=SEED,
                        verbose=-1,
                    ),
                ),
            ]
        )
        pg = PARAM_GRIDS["G16"]
        grid = [
            {
                "clf__num_leaves": nl,
                "clf__learning_rate": lr,
                "clf__n_estimators": ne,
            }
            for nl, lr, ne in itertools.product(
                pg["clf__num_leaves"],
                pg["clf__learning_rate"],
                pg["clf__n_estimators"],
            )
        ]
        return pipe, grid

    if model_key == "N16":
        pipe = Pipeline(
            [
                ("derive", ExpandedLinearDeriver(tuple(kept_names))),
                ("pre", make_expanded_ohe_transformer(kept_names)),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    TorchMLPClassifier(
                        hidden_sizes=(32, 16),
                        weight_decay=1e-3,
                        epochs=15,
                        lr=1e-3,
                        batch_size=256,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        pg = PARAM_GRIDS["N16"]
        grid = [
            {
                "clf__epochs": ep,
                "clf__weight_decay": wd,
                "clf__hidden_sizes": hs,
            }
            for ep, wd, hs in itertools.product(
                pg["clf__epochs"],
                pg["clf__weight_decay"],
                pg["clf__hidden_sizes"],
            )
        ]
        return pipe, grid

    raise ValueError(f"Unknown model key: {model_key}")


def tune_and_fit(
    model_key: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    groups_tr: np.ndarray,
    inner_seed: int,
    kept_names: list[str],
    nominal_names: list[str],
) -> tuple[Pipeline, dict, float]:
    """Select hyperparameters strictly on training data via inner 3-fold grouped CV, then refit."""
    base_pipe, grid = build_model_and_grid(model_key, kept_names, nominal_names)

    if len(grid) == 1:
        best_params = dict(grid[0])
        best_inner_auc = np.nan
    else:
        inner_cv = StratifiedGroupKFold(
            n_splits=N_INNER_SPLITS, shuffle=True, random_state=inner_seed
        )
        inner_splits = list(inner_cv.split(X_tr, y_tr, groups_tr))
        for itr, iva in inner_splits:
            assert set(groups_tr[itr]).isdisjoint(set(groups_tr[iva])), (
                "Inner CV cluster overlap detected!"
            )

        best_score = -np.inf
        best_params = dict(grid[0])
        for params in grid:
            fold_scores = []
            for itr, iva in inner_splits:
                est = clone(base_pipe)
                est.set_params(**params)
                est.fit(X_tr.iloc[itr], y_tr[itr], clf__sample_weight=w_tr[itr])
                p_va = est.predict_proba(X_tr.iloc[iva])[:, 1]
                fold_scores.append(
                    float(roc_auc_score(y_tr[iva], p_va, sample_weight=w_tr[iva]))
                )
            mean_score = float(np.mean(fold_scores))
            if mean_score > best_score:
                best_score = mean_score
                best_params = dict(params)
        best_inner_auc = best_score

    final_pipe = clone(base_pipe)
    if best_params:
        final_pipe.set_params(**best_params)
    final_pipe.fit(X_tr, y_tr, clf__sample_weight=w_tr)
    return final_pipe, best_params, best_inner_auc


def summarize_grid_edges(model_key: str, chosen_dicts: list[dict]) -> list[str]:
    """Audit how often chosen hyperparameters hit low/high grid edges across outer folds."""
    if model_key not in PARAM_GRIDS:
        return []
    n_folds = len(chosen_dicts)
    lines = []
    for param, values in PARAM_GRIDS[model_key].items():
        short_k = param.replace("clf__", "")
        vals_chosen = [d[param] for d in chosen_dicts]
        lo_val, hi_val = values[0], values[-1]
        n_lo = sum(v == lo_val for v in vals_chosen)
        n_hi = sum(v == hi_val for v in vals_chosen)
        if len(values) == 2:
            lines.append(
                f"{short_k}: low={lo_val} ({n_lo}/{n_folds}), high={hi_val} ({n_hi}/{n_folds}) [2-level]"
            )
        else:
            per_val = ", ".join(
                f"{v}: {sum(x == v for x in vals_chosen)}/{n_folds}" for v in values
            )
            n_mid = n_folds - n_lo - n_hi
            lines.append(
                f"{short_k}: [{per_val}] -> low={lo_val} ({n_lo}/{n_folds}), "
                f"mid ({n_mid}/{n_folds}), high={hi_val} ({n_hi}/{n_folds}) -> edge={n_lo + n_hi}/{n_folds}"
            )
    return lines


def run_leakage_tripwire(
    X23: pd.DataFrame,
    y23: np.ndarray,
    w23: np.ndarray,
    g23: np.ndarray,
    kept_specs: list[dict],
) -> tuple[pd.DataFrame, float]:
    """Univariate weighted 2023 ROC-AUC of each new feature alone (full-sample & 5-fold grouped CV)."""
    cv5 = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    splits5 = list(cv5.split(X23, y23, g23))

    rows = []
    for spec in kept_specs:
        col = spec["name"]
        ohe = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
        X_col = X23[[col]].astype(str)
        X_enc = ohe.fit_transform(X_col)
        clf = LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-8, max_iter=2000)
        clf.fit(X_enc, y23, sample_weight=w23)
        auc_full = float(roc_auc_score(y23, clf.predict_proba(X_enc)[:, 1], sample_weight=w23))

        # 5-fold grouped OOF weighted AUC
        fold_aucs = []
        for tr, te in splits5:
            ohe_f = OneHotEncoder(drop="first", handle_unknown="ignore", sparse_output=False)
            X_tr_e = ohe_f.fit_transform(X_col.iloc[tr])
            X_te_e = ohe_f.transform(X_col.iloc[te])
            clf_f = LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-8, max_iter=2000)
            clf_f.fit(X_tr_e, y23[tr], sample_weight=w23[tr])
            fold_aucs.append(
                float(roc_auc_score(y23[te], clf_f.predict_proba(X_te_e)[:, 1], sample_weight=w23[te]))
            )
        auc_cv5 = float(np.mean(fold_aucs))
        flagged = (auc_full > 0.80) or (auc_cv5 > 0.80)
        rows.append(
            {
                "feature": col,
                "label": spec["label"],
                "miss_pct": float((X23[col] == "missing").mean() * 100.0),
                "auc_w_full": auc_full,
                "auc_w_cv5": auc_cv5,
                "flag_gt_080": flagged,
            }
        )
    res_df = pd.DataFrame(rows).sort_values("auc_w_full", ascending=False).reset_index(drop=True)
    max_auc = float(res_df["auc_w_full"].max())
    return res_df, max_auc


def permutation_importance_expanded(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    all_features: list[str],
    feat_labels: dict[str, str],
    n_repeats: int = PERM_REPEATS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute 2025 permutation importance (drop in weighted ROC-AUC) for all 15 features."""
    rng = np.random.default_rng(seed)
    base_auc = float(roc_auc_score(y, pipe.predict_proba(X)[:, 1], sample_weight=w))
    rows = []
    for col in all_features:
        drops = np.empty(n_repeats, dtype=float)
        orig_vals = X[col].to_numpy(copy=True)
        X_perm = X.copy()
        for r in range(n_repeats):
            X_perm[col] = rng.permutation(orig_vals)
            p_perm = pipe.predict_proba(X_perm)[:, 1]
            drops[r] = base_auc - float(roc_auc_score(y, p_perm, sample_weight=w))
        rows.append(
            {
                "feature": col,
                "label": feat_labels[col],
                "is_new": col not in BASE_FEATURES,
                "mean_drop": float(np.mean(drops)),
                "sd_drop": float(np.std(drops, ddof=1)),
                "base_auc": base_auc,
            }
        )
    res = pd.DataFrame(rows).sort_values("mean_drop", ascending=False).reset_index(drop=True)
    res["rank"] = np.arange(1, len(res) + 1)
    return res


def make_figure_13_feature_expansion(
    cv_results: dict, perm_results: dict, n_total_folds: int
) -> Path:
    """Figure 13 (2x2): Top row = CV weighted ROC-AUC (Fig 12 style); Bottom = 2025 permutation importance."""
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

    fig = plt.figure(figsize=(14.6, 11.4))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 1.15], hspace=0.34, wspace=0.31)

    short_labels = {
        "B6": "B6. LR\n(6 base)",
        "B16": "B16. LR\n(6+9)",
        "L16": "L16. LR L2\n(6+9)",
        "G16": "G16. LGBM\n(6+9)",
        "N16": "N16. MLP\n(6+9)",
    }
    colors = {
        "B6": "#1f77b4",
        "B16": "#ff7f0e",
        "L16": "#17becf",
        "G16": "#2ca02c",
        "N16": "#9467bd",
    }

    rng = np.random.default_rng(SEED)
    jitter_offsets = rng.uniform(-0.15, 0.15, size=n_total_folds)
    model_keys = [m[0] for m in MODEL_SPECS]
    x_pos = np.arange(len(model_keys))

    top_axes = []
    for col_idx, (outcome, out_lbl, n23, _) in enumerate(OUTCOMES):
        ax = fig.add_subplot(gs[0, col_idx])
        top_axes.append(ax)
        fold_df = cv_results[outcome]["fold_df"]

        b6_vals = fold_df[fold_df["model"] == "B6"]["roc_w"].to_numpy()
        b6_mean = float(np.mean(b6_vals))

        all_vals = fold_df["roc_w"].to_numpy()
        y_lo = max(0.55, float(np.min(all_vals)) - 0.010)
        y_hi = float(np.max(all_vals)) + 0.024

        for xi, mkey in enumerate(model_keys):
            vals = fold_df[fold_df["model"] == mkey]["roc_w"].to_numpy()
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1))
            c = colors[mkey]

            ax.scatter(
                xi + jitter_offsets,
                vals,
                color=c,
                alpha=0.45,
                s=28,
                edgecolors="none",
                zorder=3,
                label=f"Fold score ({n_total_folds} folds)" if (col_idx == 0 and xi == 0) else None,
            )
            ax.errorbar(
                xi,
                mean_v,
                yerr=sd_v,
                fmt="D",
                color="black",
                mfc=c,
                mec="black",
                markersize=6.8,
                elinewidth=1.4,
                capsize=3.6,
                zorder=5,
                label="Mean ± SD" if (col_idx == 0 and xi == 0) else None,
            )
            ax.text(
                xi,
                max(mean_v + sd_v, float(np.max(vals))) + 0.0035,
                f"{mean_v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#222222",
                zorder=6,
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.90,
                ),
            )

        ax.axhline(
            b6_mean,
            color="#1f77b4",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label="B6 (6 base) mean" if col_idx == 0 else None,
            zorder=2,
        )
        ax.axhline(
            b6_mean + 0.01,
            color="#d62728",
            linestyle=":",
            linewidth=1.3,
            alpha=0.90,
            label="B6 mean + 0.01 (practical rule)" if col_idx == 0 else None,
            zorder=2,
        )

        ax.set_xlim(-0.55, len(model_keys) - 0.45)
        ax.set_ylim(y_lo, y_hi)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([short_labels[k] for k in model_keys], fontsize=8.8)
        ax.set_xlabel("Model")
        if col_idx == 0:
            ax.set_ylabel(
                f"Weighted ROC-AUC (nested {len(OUTER_SEEDS)}×{N_OUTER_SPLITS} grouped CV)"
            )
        ax.set_title(f"{out_lbl}\n2023 complete cases (n={n23}, {n_total_folds} outer folds)")

    # Bottom row: 2025 permutation importance (B16 vs G16) for all 15 features
    for col_idx, (outcome, out_lbl, _, n25) in enumerate(OUTCOMES):
        ax = fig.add_subplot(gs[1, col_idx])
        merged = perm_results[outcome]["merged"].sort_values("mean_drop_b16", ascending=True)
        y_idx = np.arange(len(merged))
        h = 0.37

        ax.barh(
            y_idx + h / 2,
            merged["mean_drop_b16"].to_numpy(),
            height=h,
            xerr=merged["sd_drop_b16"].to_numpy(),
            color="#ff7f0e",
            alpha=0.88,
            capsize=2.0,
            error_kw={"elinewidth": 0.9, "ecolor": "#444444"},
            label="B16: LR (6+9)",
        )
        ax.barh(
            y_idx - h / 2,
            merged["mean_drop_g16"].to_numpy(),
            height=h,
            xerr=merged["sd_drop_g16"].to_numpy(),
            color="#2ca02c",
            alpha=0.88,
            capsize=2.0,
            error_kw={"elinewidth": 0.9, "ecolor": "#444444"},
            label="G16: LightGBM (6+9)",
        )

        tick_labels = [
            f"{lbl} [new]" if is_n else f"{lbl} [base]"
            for lbl, is_n in zip(merged["label"], merged["is_new"])
        ]
        ax.set_yticks(y_idx)
        ax.set_yticklabels(tick_labels, fontsize=8.3)
        ax.axvline(0.0, color="#444444", linewidth=0.8)
        ax.grid(axis="x", linestyle=":", alpha=0.45)
        ax.set_xlabel(
            "2025 permutation drop in weighted ROC-AUC\n(model reliance, not effect size; mean ± perm. SD)"
        )
        rho = perm_results[outcome]["spearman_rho"]
        ax.set_title(
            f"{outcome}: 2025 Feature Reliance (B16 vs G16, n={n25}, Spearman ρ={rho:.3f})"
        )
        ax.legend(loc="lower right", frameon=True, fontsize=8.3, framealpha=0.94)

    # Shared figure-level legend for top row (placed cleanly above top panels)
    handles, labels = top_axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.945),
        ncol=4,
        frameon=True,
        fontsize=8.8,
        framealpha=0.96,
    )
    fig.suptitle(
        "Feature-Expansion Experiment (6 Base vs 6+9 Harmonised Features): 2023 CV AUC & 2025 Reliance",
        fontsize=12.4,
        fontweight="bold",
        y=0.982,
    )
    fig.subplots_adjust(top=0.865, bottom=0.06, left=0.14, right=0.98)

    out_path = FIG_DIR / "13_feature_expansion.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    t_start = time.perf_counter()
    n_total_folds = len(OUTER_SEEDS) * N_OUTER_SPLITS
    win_threshold = 12 if n_total_folds == 15 else 4

    print("=" * 96)
    print("FEATURE-EXPANSION EXPERIMENT: 6 BASE FEATURES vs 6+9 HARMONISED FEATURES (YRBS 2023 & 2025)")
    print("=" * 96)
    print(
        f"Config: SEED={SEED}, torch_threads={torch.get_num_threads()}, lgb_n_jobs=1, "
        f"outer={len(OUTER_SEEDS)}x{N_OUTER_SPLITS} StratifiedGroupKFold (seeds={OUTER_SEEDS}), "
        f"inner={N_INNER_SPLITS}-fold StratifiedGroupKFold (scoring=weighted ROC-AUC), "
        f"perm_repeats={PERM_REPEATS}",
        flush=True,
    )

    df, kept_specs, dropped_specs = load_aligned_expanded_dataset()
    kept_names = [s["name"] for s in kept_specs]
    nominal_names = [s["name"] for s in kept_specs if s["kind"] == "nominal"]
    all_features = BASE_FEATURES + kept_names
    all_feat_labels = {**BASE_FEATURE_LABELS, **{s["name"]: s["label"] for s in kept_specs}}

    cv_results: dict = {}
    temporal_results: dict = {}
    perm_results: dict = {}
    tripwire_max_overall = 0.0

    for outcome, out_lbl, exp_n23, exp_n25 in OUTCOMES:
        t_out = time.perf_counter()
        print("\n" + "#" * 96)
        print(f"OUTCOME: {out_lbl}")
        print("#" * 96, flush=True)

        X23, y23, w23, g23 = prepare_expanded_outcome_data(df, outcome, 2023, exp_n23, kept_names)
        X25, y25, w25, g25 = prepare_expanded_outcome_data(df, outcome, 2025, exp_n25, kept_names)

        # Print missing shares within complete-case samples for 2023 and 2025
        print(
            f"  Base complete cases: 2023 n={len(X23)} (G={len(np.unique(g23))}), "
            f"2025 n={len(X25)} (G={len(np.unique(g25))})"
        )
        print("\n--- MISSING SHARES IN KEPT NEW FEATURES (WITHIN COMPLETE-CASE SAMPLES) ---")
        print(f"  {'Feature':<18s} | {'2023 CC miss%':>13s} | {'2025 CC miss%':>13s}")
        print("  " + "-" * 52)
        for col in kept_names:
            m23_p = float((X23[col] == "missing").mean() * 100.0)
            m25_p = float((X25[col] == "missing").mean() * 100.0)
            print(f"  {col:<18s} | {m23_p:12.2f}% | {m25_p:12.2f}%")

        # Target-leakage univariate tripwire on 2023
        print("\n--- TARGET-LEAKAGE TRIPWIRE (UNIVARIATE 2023 WEIGHTED ROC-AUC, FLAG > 0.80) ---")
        tw_df, tw_max = run_leakage_tripwire(X23, y23, w23, g23, kept_specs)
        tripwire_max_overall = max(tripwire_max_overall, tw_max)
        print(
            f"  {'Feature':<18s} | {'Label':<22s} | {'Miss%':>6s} | "
            f"{'AUC_w (full)':>12s} | {'AUC_w (5f CV)':>13s} | {'Flag >0.80':>10s}"
        )
        print("  " + "-" * 94)
        for _, r in tw_df.iterrows():
            flag_str = "FLAG!" if r["flag_gt_080"] else "OK"
            print(
                f"  {r['feature']:<18s} | {r['label']:<22s} | {r['miss_pct']:5.2f}% | "
                f"{r['auc_w_full']:12.4f} | {r['auc_w_cv5']:13.4f} | {flag_str:>10s}"
            )
        print(
            f"  Tripwire max ({outcome}): full={tw_max:.4f}, "
            f"5-fold CV={float(tw_df['auc_w_cv5'].max()):.4f} "
            f"({'FLAGGED >0.80' if tw_max > 0.80 else 'ALL <= 0.80 (PASS)'})",
            flush=True,
        )

        # ---------------------------------------------------------------------
        # PART A: Nested Grouped CV on 2023 (3 repeats x 5 folds = 15 folds)
        # ---------------------------------------------------------------------
        fold_records: list[dict] = []
        chosen_param_dicts: dict[str, list[dict]] = {m[0]: [] for m in MODEL_SPECS}
        chosen_param_strs: dict[str, list[str]] = {m[0]: [] for m in MODEL_SPECS}

        fold_id = 0
        for rep_idx, rep_seed in enumerate(OUTER_SEEDS):
            outer_cv = StratifiedGroupKFold(
                n_splits=N_OUTER_SPLITS, shuffle=True, random_state=rep_seed
            )
            for sp_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X23, y23, g23)):
                assert set(g23[tr_idx]).isdisjoint(set(g23[te_idx])), (
                    f"Outer CV cluster overlap at repeat={rep_idx}, split={sp_idx}"
                )
                assert len(tr_idx) + len(te_idx) == len(X23)

                X_tr, X_te = X23.iloc[tr_idx], X23.iloc[te_idx]
                y_tr, y_te = y23[tr_idx], y23[te_idx]
                w_tr, w_te = w23[tr_idx], w23[te_idx]
                g_tr = g23[tr_idx]

                inner_seed = rep_seed * 100 + sp_idx
                for mkey, mlbl, _ in MODEL_SPECS:
                    with warnings.catch_warnings():
                        warnings.filterwarnings("ignore", message="X does not have valid feature names")
                        pipe, best_params, best_in_auc = tune_and_fit(
                            mkey,
                            X_tr,
                            y_tr,
                            w_tr,
                            g_tr,
                            inner_seed=inner_seed,
                            kept_names=kept_names,
                            nominal_names=nominal_names,
                        )
                        p_tr = pipe.predict_proba(X_tr)[:, 1]
                        p_te = pipe.predict_proba(X_te)[:, 1]

                    train_auc_w = float(roc_auc_score(y_tr, p_tr, sample_weight=w_tr))
                    metrics = compute_metrics(y_te, p_te, w_te)
                    chosen_param_dicts[mkey].append(best_params)
                    chosen_param_strs[mkey].append(params_to_str(best_params))

                    fold_records.append(
                        {
                            "fold_id": fold_id,
                            "repeat": rep_idx,
                            "seed": rep_seed,
                            "split": sp_idx,
                            "model": mkey,
                            "label": mlbl,
                            "params": params_to_str(best_params),
                            "inner_auc_w": best_in_auc,
                            "train_auc_w": train_auc_w,
                            "overfit_gap": train_auc_w - metrics["roc_w"],
                            **metrics,
                        }
                    )
                fold_id += 1

        fold_df = pd.DataFrame(fold_records)
        assert len(fold_df) == n_total_folds * len(MODEL_SPECS)

        # Assert exact reproduction of B6 vs model_compare.py
        b6_cv_mean = float(fold_df[fold_df["model"] == "B6"]["roc_w"].mean())
        assert abs(b6_cv_mean - REF_CV_AUC_W[outcome]) < 5e-5, (
            f"B6 CV weighted ROC-AUC mismatch for {outcome}: got {b6_cv_mean:.6f}, "
            f"expected {REF_CV_AUC_W[outcome]:.4f}"
        )
        print(
            f"\n[ASSERT PASSED] B6 2023 CV weighted ROC-AUC = {b6_cv_mean:.4f} "
            f"(matches model_compare.py ref {REF_CV_AUC_W[outcome]:.4f}; folds identical)."
        )

        cv_results[outcome] = {
            "fold_df": fold_df,
            "chosen_param_dicts": chosen_param_dicts,
            "chosen_param_strs": chosen_param_strs,
        }

        # Print Part A summary table
        print(f"\n--- PART A: 2023 NESTED GROUPED CV ({len(OUTER_SEEDS)}x{N_OUTER_SPLITS} = {n_total_folds} outer folds) ---")
        print(
            f"  {'Model':<22s} | {'AUC_w (mean±SD)':>16s} | {'AUC_u (mean±SD)':>16s} | "
            f"{'PR_w (mean±SD)':>16s} | {'Brier_w':>14s} | {'LogLoss_w':>14s} | "
            f"{'O/E_w':>14s} | {'Slope':>14s}"
        )
        print("  " + "-" * 145)
        for mkey, mlbl, _ in MODEL_SPECS:
            sub_m = fold_df[fold_df["model"] == mkey]

            def fmt_ms(col: str) -> str:
                vals = sub_m[col].dropna().to_numpy()
                return f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}"

            print(
                f"  {mlbl:<22s} | {fmt_ms('roc_w'):>16s} | {fmt_ms('roc_u'):>16s} | "
                f"{fmt_ms('pr_w'):>16s} | {fmt_ms('brier_w'):>14s} | {fmt_ms('logloss_w'):>14s} | "
                f"{fmt_ms('oe_w'):>14s} | {fmt_ms('cal_slope'):>14s}"
            )

        # Paired differences vs B6 (effect of adding features)
        print(f"\n--- PART A (PAIRED DIFFS vs B6 [6 base], {n_total_folds} folds) ---")
        b6_fold = fold_df[fold_df["model"] == "B6"].sort_values("fold_id").reset_index(drop=True)
        print(
            f"  {'Model':<22s} | {'dAUC_w mean±SD':>16s} | {'Fold range [p2.5, p97.5]':>24s} | "
            f"{'Wins/15':>7s} | {'Rule(>0.01&>=12)':>16s} | {'dPR_w':>8s} | {'dBrier_w':>9s}"
        )
        print("  " + "-" * 118)
        for mkey, mlbl, _ in MODEL_SPECS:
            if mkey == "B6":
                continue
            sub_m = fold_df[fold_df["model"] == mkey].sort_values("fold_id").reset_index(drop=True)
            assert (sub_m["fold_id"].to_numpy() == b6_fold["fold_id"].to_numpy()).all()
            d_auc = sub_m["roc_w"].to_numpy() - b6_fold["roc_w"].to_numpy()
            d_pr = sub_m["pr_w"].to_numpy() - b6_fold["pr_w"].to_numpy()
            d_brier = sub_m["brier_w"].to_numpy() - b6_fold["brier_w"].to_numpy()
            m_da, s_da = float(np.mean(d_auc)), float(np.std(d_auc, ddof=1))
            p25, p975 = np.percentile(d_auc, [2.5, 97.5])
            wins = int(np.sum(d_auc > 0.0))
            beats = (m_da > 0.01) and (wins >= win_threshold)
            print(
                f"  {mlbl:<22s} | {m_da:+7.4f}±{s_da:.4f}  | "
                f"    [{p25:+7.4f}, {p975:+7.4f}] | {wins:2d}/{n_total_folds:<2d}   | "
                f"{('YES' if beats else 'NO'):>16s} | {float(np.mean(d_pr)):+8.4f} | {float(np.mean(d_brier)):+9.5f}"
            )

        # Paired differences vs B16 (effect of model flexibility on the 15-feature set)
        print(f"\n--- PART A (PAIRED DIFFS vs B16 [6+9 LR], {n_total_folds} folds: flexibility on richer features) ---")
        b16_fold = fold_df[fold_df["model"] == "B16"].sort_values("fold_id").reset_index(drop=True)
        print(
            f"  {'Model':<22s} | {'dAUC_w mean±SD':>16s} | {'Fold range [p2.5, p97.5]':>24s} | "
            f"{'Wins/15':>7s} | {'Rule(>0.01&>=12)':>16s} | {'dPR_w':>8s} | {'dBrier_w':>9s}"
        )
        print("  " + "-" * 118)
        for mkey, mlbl, _ in MODEL_SPECS:
            if mkey in ("B6", "B16"):
                continue
            sub_m = fold_df[fold_df["model"] == mkey].sort_values("fold_id").reset_index(drop=True)
            assert (sub_m["fold_id"].to_numpy() == b16_fold["fold_id"].to_numpy()).all()
            d_auc = sub_m["roc_w"].to_numpy() - b16_fold["roc_w"].to_numpy()
            d_pr = sub_m["pr_w"].to_numpy() - b16_fold["pr_w"].to_numpy()
            d_brier = sub_m["brier_w"].to_numpy() - b16_fold["brier_w"].to_numpy()
            m_da, s_da = float(np.mean(d_auc)), float(np.std(d_auc, ddof=1))
            p25, p975 = np.percentile(d_auc, [2.5, 97.5])
            wins = int(np.sum(d_auc > 0.0))
            beats = (m_da > 0.01) and (wins >= win_threshold)
            print(
                f"  {mlbl:<22s} | {m_da:+7.4f}±{s_da:.4f}  | "
                f"    [{p25:+7.4f}, {p975:+7.4f}] | {wins:2d}/{n_total_folds:<2d}   | "
                f"{('YES' if beats else 'NO'):>16s} | {float(np.mean(d_pr)):+8.4f} | {float(np.mean(d_brier)):+9.5f}"
            )

        # Overfitting check (train-fold vs test-fold weighted ROC-AUC)
        print(f"\n--- PART A (OVERFITTING CHECK: TRAIN vs TEST WEIGHTED ROC-AUC, {n_total_folds} folds) ---")
        print(f"  {'Model':<22s} | {'Train AUC_w':>16s} | {'Test AUC_w':>16s} | {'Gap (Train-Test)':>18s}")
        print("  " + "-" * 82)
        for mkey, mlbl, _ in MODEL_SPECS:
            sub_m = fold_df[fold_df["model"] == mkey]
            tr_a = sub_m["train_auc_w"].to_numpy()
            te_a = sub_m["roc_w"].to_numpy()
            gap_a = sub_m["overfit_gap"].to_numpy()
            print(
                f"  {mlbl:<22s} | {np.mean(tr_a):.4f}±{np.std(tr_a, ddof=1):.4f}   | "
                f"{np.mean(te_a):.4f}±{np.std(te_a, ddof=1):.4f}   | "
                f"{np.mean(gap_a):+7.4f}±{np.std(gap_a, ddof=1):.4f}"
            )

        # Hyperparameters & grid-edge audit
        print(f"\n--- PART A (CHOSEN HYPERPARAMETERS & GRID-EDGE AUDIT, {n_total_folds} folds) ---")
        for mkey, mlbl, _ in MODEL_SPECS:
            if mkey in ("B6", "B16"):
                continue
            counts = Counter(chosen_param_strs[mkey]).most_common()
            mode_str, mode_cnt = counts[0]
            dist_str = "; ".join(f"{k} ({v}/{n_total_folds})" for k, v in counts)
            print(f"  {mlbl:<22s} | mode: {mode_str} ({mode_cnt}/{n_total_folds})")
            print(f"    all : {dist_str}")
            for edge_line in summarize_grid_edges(mkey, chosen_param_dicts[mkey]):
                print(f"    edge: {edge_line}")

        # ---------------------------------------------------------------------
        # PART B: 2025 Out-of-Time Temporal Check
        # ---------------------------------------------------------------------
        print("\n--- PART B: 2025 OUT-OF-TIME CHECK (TUNED & FIT ON ALL 2023 -> EVAL ON 2025) ---")
        fitted_2023: dict[str, Pipeline] = {}
        temp_rows: list[dict] = []
        b6_25_auc = np.nan
        b16_25_auc = np.nan

        for mkey, mlbl, _ in MODEL_SPECS:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="X does not have valid feature names")
                pipe23, best_p23, inner_auc23 = tune_and_fit(
                    mkey,
                    X23,
                    y23,
                    w23,
                    g23,
                    inner_seed=SEED,
                    kept_names=kept_names,
                    nominal_names=nominal_names,
                )
                p25 = pipe23.predict_proba(X25)[:, 1]
            fitted_2023[mkey] = pipe23
            m25 = compute_metrics(y25, p25, w25)
            if mkey == "B6":
                b6_25_auc = m25["roc_w"]
                assert abs(m25["roc_w"] - REF_2025_AUC_W[outcome]) < 5e-5, (
                    f"B6 2025 AUC mismatch: {m25['roc_w']:.6f} vs {REF_2025_AUC_W[outcome]}"
                )
                assert abs(m25["oe_w"] - REF_2025_OE_W[outcome]) < 5e-5, (
                    f"B6 2025 O/E mismatch: {m25['oe_w']:.6f} vs {REF_2025_OE_W[outcome]}"
                )
            if mkey == "B16":
                b16_25_auc = m25["roc_w"]
            temp_rows.append(
                {
                    "model": mkey,
                    "label": mlbl,
                    "params_2023": params_to_str(best_p23),
                    "inner_auc_w": inner_auc23,
                    **m25,
                }
            )

        temp_df = pd.DataFrame(temp_rows)
        temporal_results[outcome] = {"temp_df": temp_df, "models": fitted_2023}

        print(
            f"  {'Model':<22s} | {'AUC_w':>7s} {'dB6':>8s} {'dB16':>8s} {'AUC_u':>7s} | "
            f"{'PR_w':>7s} {'Brier_w':>7s} {'LogL_w':>7s} | {'O/E_w':>7s} {'Slope':>7s} | Chosen params (2023)"
        )
        print("  " + "-" * 145)
        for _, r in temp_df.iterrows():
            db6 = "   ref  " if r["model"] == "B6" else f"{r['roc_w'] - b6_25_auc:+8.4f}"
            db16 = (
                "    -   "
                if r["model"] == "B6"
                else ("   ref  " if r["model"] == "B16" else f"{r['roc_w'] - b16_25_auc:+8.4f}")
            )
            print(
                f"  {r['label']:<22s} | {r['roc_w']:7.4f} {db6} {db16} {r['roc_u']:7.4f} | "
                f"{r['pr_w']:7.4f} {r['brier_w']:7.4f} {r['logloss_w']:7.4f} | "
                f"{r['oe_w']:7.4f} {r['cal_slope']:7.4f} | {r['params_2023']}"
            )
        print(
            f"  [ASSERT PASSED] B6 2025 weighted ROC-AUC = {b6_25_auc:.4f} (ref {REF_2025_AUC_W[outcome]:.4f}), "
            f"O/E = {temp_df.loc[temp_df['model']=='B6', 'oe_w'].iloc[0]:.4f} (ref {REF_2025_OE_W[outcome]:.4f})."
        )

        # ---------------------------------------------------------------------
        # PART C: 2025 Permutation Importance for B16 and G16 (30 repeats)
        # ---------------------------------------------------------------------
        print(
            f"\n--- PART C: 2025 PERMUTATION IMPORTANCE (B16 vs G16, {PERM_REPEATS} repeats, drop in weighted ROC-AUC) ---"
        )
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="X does not have valid feature names")
            imp_b16 = permutation_importance_expanded(
                fitted_2023["B16"], X25, y25, w25, all_features, all_feat_labels, PERM_REPEATS, SEED
            )
            imp_g16 = permutation_importance_expanded(
                fitted_2023["G16"], X25, y25, w25, all_features, all_feat_labels, PERM_REPEATS, SEED
            )

        merged_imp = imp_b16.merge(
            imp_g16[["feature", "mean_drop", "sd_drop", "rank"]],
            on="feature",
            suffixes=("_b16", "_g16"),
        ).sort_values("rank_b16")
        rho, _ = stats.spearmanr(merged_imp["rank_b16"], merged_imp["rank_g16"])

        print(
            f"  {'Feature':<22s} {'Grp':<4s} | {'B16 dAUC (mean±SD)':>19s} {'Rk':>3s} | "
            f"{'G16 dAUC (mean±SD)':>19s} {'Rk':>3s}"
        )
        print("  " + "-" * 80)
        for _, r in merged_imp.iterrows():
            grp_tag = "new" if r["is_new"] else "base"
            print(
                f"  {r['label']:<22s} {grp_tag:<4s} | {r['mean_drop_b16']:+8.4f}±{r['sd_drop_b16']:.4f}     {int(r['rank_b16']):2d} | "
                f"{r['mean_drop_g16']:+8.4f}±{r['sd_drop_g16']:.4f}     {int(r['rank_g16']):2d}"
            )
        print(f"  Rank agreement (n=15 features): Spearman rho = {rho:.4f}")

        perm_results[outcome] = {
            "merged": merged_imp,
            "spearman_rho": float(rho),
        }

        print(f"\n  [Outcome {outcome} completed in {time.perf_counter() - t_out:.1f}s]", flush=True)

    fig13_path = make_figure_13_feature_expansion(cv_results, perm_results, n_total_folds)
    total_sec = time.perf_counter() - t_start
    print("\n" + "=" * 96)
    print(f"TRIPWIRE MAX ACROSS BOTH OUTCOMES (2023 full-sample): {tripwire_max_overall:.4f}")
    print(f"Saved figure 13: {fig13_path}")
    print(f"TOTAL RUNTIME: {total_sec:.2f} seconds ({total_sec / 60.0:.2f} minutes)")
    print("=" * 96)


if __name__ == "__main__":
    main()

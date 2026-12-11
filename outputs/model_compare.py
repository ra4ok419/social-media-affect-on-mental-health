"""Predictive Model Comparison for CDC YRBS 2023 (Nested Grouped CV) & 2025 (Temporal Transfer).

Compares seven predictive models on the exact same 6 baseline features and per-outcome
complete-case samples as outputs/analysis.py (without modifying any existing files):
  0. Dummy (weighted prevalence baseline)
  1. LR, unpenalized (C=inf; equivalent to penalty=None in scikit-learn 1.9)
  2. LR with L2 (ridge) + StandardScaler; tuned C in {0.001, 0.01, 0.1, 1, 10}
  3. LR with L1 (lasso, solver='liblinear') + StandardScaler; same C grid
  4. LR with all pairwise interactions (PolynomialFeatures degree=2, interaction_only=True)
     + StandardScaler + L2; same C grid
  5. Random Forest (300 trees, ordinal numeric coding); tuned min_samples_leaf in {20, 50, 100}
     and max_features in {"sqrt", 0.5}
  6. HistGradientBoosting (max_iter=300, early_stopping=False, ordinal numeric coding);
     tuned learning_rate in {0.03, 0.1}, max_leaf_nodes in {7, 15, 31},
     l2_regularization in {0.0, 1.0}

Evaluation:
  A. Nested grouped CV on 2023: outer StratifiedGroupKFold (5 folds by cluster,
     3 repeats with seeds 42, 43, 44 -> 15 outer folds), inner 3-fold StratifiedGroupKFold
     on outer training data only (scoring = weighted ROC-AUC).
  B. Temporal check: tune each model on all 2023 data via inner 3-fold grouped CV,
     refit on all 2023 data, and evaluate on 2025 complete cases.
  C. Permutation feature importance (drop in weighted ROC-AUC on 2025, 30 repeats)
     for the 6 original features comparing LR (Model 1) vs the best tree model
     (selected by 2023 CV weighted ROC-AUC).

Figures:
  - outputs/figures/10_model_comparison.png
  - outputs/figures/11_calibration_curves.png

Run from workspace root:
    python outputs/model_compare.py
"""

from __future__ import annotations

import itertools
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
import statsmodels.api as sm
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
import sklearn

# l1_ratio=1.0 without explicit penalty is Lasso only on scikit-learn >= 1.8 (older versions silently fit L2)
assert tuple(int(x) for x in sklearn.__version__.split(".")[:2]) >= (1, 8), (
    f"scikit-learn >= 1.8 required (found {sklearn.__version__}): Lasso via l1_ratio=1.0 would silently be L2"
)

# Import reviewed helper from outputs/analysis.py without modifying it
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import FIG_DIR, SEED, SM_GRP_ORDER, load_and_prepare  # noqa: E402

# Reproducibility & compute configuration
np.random.seed(SEED)
N_JOBS = 20
OUTER_SEEDS = [42, 43, 44]
N_OUTER_SPLITS = 5
N_INNER_SPLITS = 3
PERM_REPEATS = 30

# Six original features (shared entry point across all linear and tree pipelines)
BASE_FEATURES = [
    "social_media",
    "sex_f",
    "sleep",
    "cyberbullied",
    "grade",
    "active_days",
]

FEATURE_LABELS = {
    "social_media": "Social media",
    "sex_f": "Sex (Female)",
    "sleep": "Sleep duration",
    "cyberbullied": "Cyberbullied",
    "grade": "Grade",
    "active_days": "Active days",
}

OUTCOMES = [
    ("sad_hopeless", "sad_hopeless (Sad / Hopeless >=2 wks)", 13351, 8071),
    ("pmh_high", "pmh_high (Poor Mental Health 4-5)", 10958, 7235),
]

MODEL_SPECS = [
    ("M0_Dummy", "0. Dummy (prior)", "dummy"),
    ("M1_LR_unpen", "1. LR (unpenalized)", "linear"),
    ("M2_LR_L2", "2. LR (L2 ridge)", "linear"),
    ("M3_LR_L1", "3. LR (L1 lasso)", "linear"),
    ("M4_LR_inter", "4. LR (interactions+L2)", "linear"),
    ("M5_RF", "5. Random Forest", "tree"),
    ("M6_HGB", "6. HistGradientBoosting", "tree"),
]

C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0]


class LinearFeatureDeriver(BaseEstimator, TransformerMixin):
    """Stateless transformer deriving linear-model features from the 6 base features.

    Maps social_media (1..8) -> sm_grp ('1', '2-5', '6', '7', '8') and
    active_days (1..8) -> active_d (0..7) identically to outputs/analysis.py.
    Keeping this inside every linear Pipeline ensures identical 6-column inputs
    for all models and consistent permutation importance on the 6 original variables.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        sm_raw = X["social_media"].to_numpy(dtype=float)
        sm_grp = np.select(
            [
                sm_raw == 1.0,
                (sm_raw >= 2.0) & (sm_raw <= 5.0),
                sm_raw == 6.0,
                sm_raw == 7.0,
                sm_raw == 8.0,
            ],
            SM_GRP_ORDER,
            default=None,
        )
        return pd.DataFrame(
            {
                "sm_grp": sm_grp,
                "sleep": X["sleep"].to_numpy(dtype=float),
                "grade": X["grade"].to_numpy(dtype=float),
                "sex_f": X["sex_f"].to_numpy(dtype=float),
                "cyberbullied": X["cyberbullied"].to_numpy(dtype=float),
                "active_d": X["active_days"].to_numpy(dtype=float) - 1.0,
            },
            index=X.index,
        )


class TreeFeatureSelector(BaseEstimator, TransformerMixin):
    """Stateless selector returning the 6 ordinal/binary numeric columns as float64."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        return X[BASE_FEATURES].to_numpy(dtype=float)


def make_ohe_transformer() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "cat",
                OneHotEncoder(
                    drop="first",
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                ["sm_grp", "sleep", "grade"],
            ),
            ("num", "passthrough", ["sex_f", "cyberbullied", "active_d"]),
        ],
        verbose_feature_names_out=False,
    )


def build_model_and_grid(model_key: str) -> tuple[Pipeline, list[dict]]:
    """Return an unfitted sklearn Pipeline and its hyperparameter grid."""
    if model_key == "M0_Dummy":
        pipe = Pipeline(
            [
                ("pre", TreeFeatureSelector()),
                ("clf", DummyClassifier(strategy="prior")),
            ]
        )
        return pipe, [{}]

    if model_key == "M1_LR_unpen":
        # In sklearn 1.9, penalty=None is deprecated in favor of C=np.inf
        pipe = Pipeline(
            [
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

    if model_key == "M2_LR_L2":
        pipe = Pipeline(
            [
                ("derive", LinearFeatureDeriver()),
                ("pre", make_ohe_transformer()),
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
        grid = [{"clf__C": c} for c in C_GRID]
        return pipe, grid

    if model_key == "M3_LR_L1":
        pipe = Pipeline(
            [
                ("derive", LinearFeatureDeriver()),
                ("pre", make_ohe_transformer()),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        l1_ratio=1.0,
                        solver="liblinear",
                        tol=1e-6,
                        max_iter=2000,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        grid = [{"clf__C": c} for c in C_GRID]
        return pipe, grid

    if model_key == "M4_LR_inter":
        pipe = Pipeline(
            [
                ("derive", LinearFeatureDeriver()),
                ("pre", make_ohe_transformer()),
                (
                    "poly",
                    PolynomialFeatures(
                        degree=2,
                        interaction_only=True,
                        include_bias=False,
                    ),
                ),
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
        grid = [{"clf__C": c} for c in C_GRID]
        return pipe, grid

    if model_key == "M5_RF":
        pipe = Pipeline(
            [
                ("pre", TreeFeatureSelector()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        min_samples_leaf=20,
                        max_features="sqrt",
                        random_state=SEED,
                        n_jobs=N_JOBS,
                    ),
                ),
            ]
        )
        grid = [
            {"clf__min_samples_leaf": msl, "clf__max_features": mf}
            for msl, mf in itertools.product([20, 50, 100], ["sqrt", 0.5])
        ]
        return pipe, grid

    if model_key == "M6_HGB":
        # All 6 input columns are numeric floats; categorical_features=None keeps
        # sex_f & cyberbullied as plain numeric and social_media/sleep/grade/active_days
        # as ordinal numeric.
        pipe = Pipeline(
            [
                ("pre", TreeFeatureSelector()),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        learning_rate=0.03,
                        max_leaf_nodes=15,
                        l2_regularization=0.0,
                        max_iter=300,
                        early_stopping=False,
                        categorical_features=None,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        grid = [
            {
                "clf__learning_rate": lr,
                "clf__max_leaf_nodes": mln,
                "clf__l2_regularization": l2,
            }
            for lr, mln, l2 in itertools.product([0.03, 0.1], [7, 15, 31], [0.0, 1.0])
        ]
        return pipe, grid

    raise ValueError(f"Unknown model key: {model_key}")


def params_to_str(params: dict) -> str:
    if not params:
        return "-"
    parts = []
    for k, v in sorted(params.items()):
        short_k = k.replace("clf__", "")
        parts.append(f"{short_k}={v}")
    return ", ".join(parts)


def safe_logit(p: np.ndarray) -> np.ndarray:
    p_clip = np.clip(np.asarray(p, dtype=float), 1e-12, 1.0 - 1e-12)
    return np.log(p_clip / (1.0 - p_clip))


def compute_metrics(y: np.ndarray, p: np.ndarray, w: np.ndarray) -> dict[str, float]:
    """Compute weighted and unweighted discrimination plus weighted calibration metrics."""
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    w = np.asarray(w, dtype=float)
    assert len(y) == len(p) == len(w)
    assert np.all(np.isfinite(p)) and np.all((p >= 0.0) & (p <= 1.0))

    p_clip = np.clip(p, 1e-12, 1.0 - 1e-12)
    roc_w = float(roc_auc_score(y, p, sample_weight=w))
    roc_u = float(roc_auc_score(y, p))
    pr_w = float(average_precision_score(y, p, sample_weight=w))
    pr_u = float(average_precision_score(y, p))
    brier_w = float(np.sum(w * (y - p) ** 2) / np.sum(w))
    logloss_w = float(log_loss(y, p_clip, sample_weight=w))
    obs_w = float(np.sum(w * y) / np.sum(w))
    exp_w = float(np.sum(w * p) / np.sum(w))
    oe_w = float(obs_w / exp_w)

    lp = safe_logit(p)
    if float(np.std(lp)) < 1e-12:
        cal_slope = np.nan
    else:
        X_cal = np.column_stack([np.ones(len(y), dtype=float), lp])
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = sm.GLM(y, X_cal, family=sm.families.Binomial(), var_weights=w).fit()
        cal_slope = float(res.params[1]) if res.converged else np.nan

    return {
        "roc_w": roc_w,
        "roc_u": roc_u,
        "pr_w": pr_w,
        "pr_u": pr_u,
        "brier_w": brier_w,
        "logloss_w": logloss_w,
        "oe_w": oe_w,
        "cal_slope": cal_slope,
    }


def tune_and_fit(
    model_key: str,
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    w_tr: np.ndarray,
    groups_tr: np.ndarray,
    inner_seed: int,
) -> tuple[Pipeline, dict, float]:
    """Select hyperparameters on training data only via inner 3-fold grouped CV, then refit."""
    base_pipe, grid = build_model_and_grid(model_key)

    if len(grid) == 1:
        best_params = dict(grid[0])
        best_inner_auc = np.nan
    else:
        inner_cv = StratifiedGroupKFold(
            n_splits=N_INNER_SPLITS, shuffle=True, random_state=inner_seed
        )
        inner_splits = list(inner_cv.split(X_tr, y_tr, groups_tr))
        # Assert strict cluster separation in every inner fold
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
                est.fit(
                    X_tr.iloc[itr],
                    y_tr[itr],
                    clf__sample_weight=w_tr[itr],
                )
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


def inspect_l1_sparsity(pipe: Pipeline) -> tuple[int, int, list[str]]:
    """Return (n_zero, n_total, zero_feature_names) for a fitted M3_LR_L1 Pipeline."""
    coef = pipe.named_steps["clf"].coef_[0]
    feat_names = list(pipe.named_steps["pre"].get_feature_names_out())
    assert len(coef) == len(feat_names)
    zero_mask = np.abs(coef) == 0.0
    zero_names = [name for name, is_z in zip(feat_names, zero_mask) if is_z]
    return int(np.sum(zero_mask)), int(len(coef)), zero_names


def prepare_outcome_data(
    df: pd.DataFrame, outcome: str, year: int, expected_n: int
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    """Return complete-case (X, y, w, groups) for outcome and year with strict asserts."""
    sub = df[df["year"] == year].copy()
    req_cols = [outcome] + BASE_FEATURES + ["sm_grp", "active_d", "WEIGHT", "cluster"]
    d = sub[req_cols].dropna().reset_index(drop=True)
    assert len(d) == expected_n, (
        f"Expected n={expected_n} for {year} {outcome}, got {len(d)}"
    )
    # Verify LinearFeatureDeriver reproduces analysis.py's sm_grp and active_d identically
    derived = LinearFeatureDeriver().transform(d[BASE_FEATURES])
    assert (derived["sm_grp"].to_numpy() == d["sm_grp"].to_numpy()).all()
    assert np.allclose(derived["active_d"].to_numpy(), d["active_d"].to_numpy())

    X = d[BASE_FEATURES].copy()
    y = d[outcome].astype(int).to_numpy()
    w = d["WEIGHT"].to_numpy(dtype=float)
    groups = d["cluster"].to_numpy()
    assert np.all(np.isfinite(w)) and np.all(w > 0)
    return X, y, w, groups


def weighted_calibration_bins(
    y: np.ndarray, p: np.ndarray, w: np.ndarray, n_bins: int = 10
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute weighted decile reliability curve points (mean_pred, mean_obs, bin_w_share)."""
    order = np.argsort(p, kind="mergesort")
    y_s = y[order]
    p_s = p[order]
    w_s = w[order]
    cum_w = np.cumsum(w_s) / np.sum(w_s)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bin_idx = np.searchsorted(edges[1:-1], cum_w, side="right")

    xs, ys, shares = [], [], []
    tot_w = float(np.sum(w_s))
    for b in range(n_bins):
        mask = bin_idx == b
        if not np.any(mask):
            continue
        wb = w_s[mask]
        xs.append(float(np.sum(wb * p_s[mask]) / np.sum(wb)))
        ys.append(float(np.sum(wb * y_s[mask]) / np.sum(wb)))
        shares.append(float(np.sum(wb) / tot_w))
    return np.array(xs), np.array(ys), np.array(shares)


def permutation_importance_weighted_auc(
    pipe: Pipeline,
    X: pd.DataFrame,
    y: np.ndarray,
    w: np.ndarray,
    n_repeats: int = PERM_REPEATS,
    seed: int = SEED,
) -> pd.DataFrame:
    """Compute permutation importance (drop in weighted ROC-AUC) on the 6 base features."""
    rng = np.random.default_rng(seed)
    base_p = pipe.predict_proba(X)[:, 1]
    base_auc = float(roc_auc_score(y, base_p, sample_weight=w))

    rows = []
    for col in BASE_FEATURES:
        drops = np.empty(n_repeats, dtype=float)
        orig_vals = X[col].to_numpy(copy=True)
        X_perm = X.copy()
        for r in range(n_repeats):
            X_perm[col] = rng.permutation(orig_vals)
            p_perm = pipe.predict_proba(X_perm)[:, 1]
            auc_perm = float(roc_auc_score(y, p_perm, sample_weight=w))
            drops[r] = base_auc - auc_perm
        rows.append(
            {
                "feature": col,
                "label": FEATURE_LABELS[col],
                "mean_drop": float(np.mean(drops)),
                "sd_drop": float(np.std(drops, ddof=1)),
                "base_auc": base_auc,
            }
        )
    res_df = pd.DataFrame(rows).sort_values("mean_drop", ascending=False).reset_index(drop=True)
    res_df["rank"] = np.arange(1, len(res_df) + 1)
    return res_df


def make_figure_10_model_comparison(cv_results: dict) -> Path:
    """Figure 10: Weighted ROC-AUC per model (15 fold points + mean) for both outcomes."""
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

    fig = plt.figure(figsize=(14.5, 6.4))
    outer_gs = fig.add_gridspec(1, 2, wspace=0.22)

    short_labels = {
        "M0_Dummy": "0. Dummy",
        "M1_LR_unpen": "1. LR\n(unpen.)",
        "M2_LR_L2": "2. LR\n(L2)",
        "M3_LR_L1": "3. LR\n(L1)",
        "M4_LR_inter": "4. LR\n(inter.+L2)",
        "M5_RF": "5. Random\nForest",
        "M6_HGB": "6. HistGB",
    }
    colors = {
        "M0_Dummy": "#7f7f7f",
        "M1_LR_unpen": "#1f77b4",
        "M2_LR_L2": "#17becf",
        "M3_LR_L1": "#9467bd",
        "M4_LR_inter": "#8c564b",
        "M5_RF": "#2ca02c",
        "M6_HGB": "#d62728",
    }

    rng = np.random.default_rng(SEED)
    jitter_offsets = rng.uniform(-0.16, 0.16, size=len(OUTER_SEEDS) * N_OUTER_SPLITS)

    for col_idx, (outcome, out_lbl, n23, _) in enumerate(OUTCOMES):
        inner_gs = outer_gs[col_idx].subgridspec(2, 1, height_ratios=[4.3, 1.0], hspace=0.08)
        ax_top = fig.add_subplot(inner_gs[0])
        ax_bot = fig.add_subplot(inner_gs[1], sharex=ax_top)

        fold_df = cv_results[outcome]["fold_df"]
        model_keys = [m[0] for m in MODEL_SPECS]
        x_pos = np.arange(len(model_keys))

        lr_vals = fold_df[fold_df["model"] == "M1_LR_unpen"]["roc_w"].to_numpy()
        lr_mean = float(np.mean(lr_vals))

        non_dummy = fold_df[fold_df["model"] != "M0_Dummy"]["roc_w"].to_numpy()
        y_lo = max(0.55, float(np.min(non_dummy)) - 0.010)
        y_hi = max(float(np.max(non_dummy)) + 0.018, lr_mean + 0.020)

        for xi, mkey in enumerate(model_keys):
            vals = fold_df[fold_df["model"] == mkey]["roc_w"].to_numpy()
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1))
            c = colors[mkey]
            target_ax = ax_bot if mkey == "M0_Dummy" else ax_top

            target_ax.scatter(
                xi + jitter_offsets,
                vals,
                color=c,
                alpha=0.45,
                s=28,
                edgecolors="none",
                zorder=3,
                label="Fold score (15 folds)" if (col_idx == 0 and xi == 1) else None,
            )
            target_ax.errorbar(
                xi,
                mean_v,
                yerr=sd_v,
                fmt="D",
                color="black",
                mfc=c,
                mec="black",
                markersize=6.8,
                elinewidth=1.4,
                capsize=3.5,
                zorder=5,
                label="Mean ± SD" if (col_idx == 0 and xi == 1) else None,
            )
            target_ax.text(
                xi,
                mean_v + (0.0055 if mkey == "M0_Dummy" else sd_v + 0.0032),
                f"{mean_v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.2,
                fontweight="bold",
                color="#222222",
                bbox=dict(
                    boxstyle="round,pad=0.16",
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.88,
                ),
                zorder=6,
            )

        # Reference lines on top axis
        ax_top.axhline(
            lr_mean,
            color="#1f77b4",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label="LR (unpen.) mean" if col_idx == 0 else None,
            zorder=2,
        )
        ax_top.axhline(
            lr_mean + 0.01,
            color="#d62728",
            linestyle=":",
            linewidth=1.2,
            alpha=0.85,
            label="LR mean + 0.01 (practical rule)" if col_idx == 0 else None,
            zorder=2,
        )
        ax_bot.axhline(0.5, color="#7f7f7f", linestyle="--", linewidth=0.9, alpha=0.7)

        ax_top.set_ylim(y_lo, y_hi)
        ax_bot.set_ylim(0.485, 0.525)
        ax_bot.set_yticks([0.50])

        ax_top.spines["bottom"].set_visible(False)
        ax_bot.spines["top"].set_visible(False)
        ax_top.tick_params(labelbottom=False, bottom=False)

        # Diagonal axis-break marks
        d = 0.012
        kwargs = dict(transform=ax_top.transAxes, color="k", clip_on=False, linewidth=1.0)
        ax_top.plot((-d, +d), (-d, +d), **kwargs)
        kwargs.update(transform=ax_bot.transAxes)
        ax_bot.plot((-d, +d), (1 - d * 4.0, 1 + d * 4.0), **kwargs)

        ax_top.grid(axis="y", linestyle=":", alpha=0.45)
        ax_bot.grid(axis="y", linestyle=":", alpha=0.45)
        ax_bot.set_xticks(x_pos)
        ax_bot.set_xticklabels([short_labels[k] for k in model_keys], fontsize=8.8)
        ax_bot.set_xlabel("Model")
        if col_idx == 0:
            ax_top.set_ylabel("Weighted ROC-AUC (nested 3×5 grouped CV)")
        ax_top.set_title(f"{out_lbl}\n2023 complete cases (n={n23}, 15 outer folds)")

    # Shared figure-level legend placed cleanly above the two panels (no data overlap)
    handles, labels = fig.axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.925),
        ncol=4,
        frameon=True,
        fontsize=8.8,
        framealpha=0.95,
    )
    fig.suptitle(
        "Model Comparison on 2023 YRBS: Weighted ROC-AUC Across 15 Grouped CV Folds",
        fontsize=12.5,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(top=0.80, bottom=0.13, left=0.07, right=0.98)
    out_path = FIG_DIR / "10_model_comparison.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def make_figure_11_calibration_curves(cv_results: dict) -> Path:
    """Figure 11: Weighted OOF reliability curves for LR, RF, and HGB (both outcomes)."""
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

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 7.0), sharey=True)
    plot_models = [
        ("M1_LR_unpen", "LR (unpenalized)", "#1f77b4", "o", "-"),
        ("M5_RF", "Random Forest", "#2ca02c", "s", "--"),
        ("M6_HGB", "HistGradientBoosting", "#d62728", "^", "-."),
    ]

    for ax, (outcome, out_lbl, n23, _) in zip(axes, OUTCOMES):
        oof = cv_results[outcome]["oof"]
        y_all = oof["y"]
        w_all = oof["w"]

        max_p = 0.0
        for mkey, mlbl, color, marker, ls in plot_models:
            p_all = oof["preds"][mkey]
            xs, ys, _ = weighted_calibration_bins(y_all, p_all, w_all, n_bins=10)
            m_oof = compute_metrics(y_all, p_all, w_all)
            max_p = max(max_p, float(np.max(xs)), float(np.max(ys)))
            ax.plot(
                xs,
                ys,
                marker=marker,
                linestyle=ls,
                color=color,
                linewidth=1.8,
                markersize=6.0,
                label=(
                    f"{mlbl} (O/E={m_oof['oe_w']:.3f}, "
                    f"slope={m_oof['cal_slope']:.3f}, Brier={m_oof['brier_w']:.4f})"
                ),
            )

        lim = min(1.0, max(0.85, max_p + 0.06))
        ax.plot(
            [0.0, lim],
            [0.0, lim],
            color="#444444",
            linestyle=":",
            linewidth=1.3,
            label="Perfect calibration (y = x)",
        )
        ax.set_xlim(0.0, lim)
        ax.set_ylim(0.0, lim)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, linestyle=":", alpha=0.45)
        ax.set_xlabel("Mean predicted probability (weighted deciles)")
        ax.legend(
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=1,
            frameon=True,
            fontsize=8.0,
            framealpha=0.95,
        )
        ax.set_title(
            f"{out_lbl}\n2023 OOF predictions (n={n23}, 3×5 grouped folds)",
            pad=68,
        )

    axes[0].set_ylabel("Observed event rate (weighted)")
    fig.suptitle(
        "Weighted Out-of-Fold Calibration (Reliability Curves): LR vs RF vs HistGradientBoosting",
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )
    fig.subplots_adjust(top=0.73, bottom=0.09, left=0.07, right=0.98, wspace=0.12)
    out_path = FIG_DIR / "11_calibration_curves.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    t_start = time.perf_counter()
    print("=" * 96)
    print("PREDICTIVE MODEL COMPARISON: CDC YRBS 2023 (NESTED GROUPED CV) & 2025 (TEMPORAL TRANSFER)")
    print("=" * 96)
    print(
        f"Config: SEED={SEED}, N_JOBS={N_JOBS}, outer={len(OUTER_SEEDS)}x{N_OUTER_SPLITS} "
        f"StratifiedGroupKFold (seeds={OUTER_SEEDS}), inner={N_INNER_SPLITS}-fold StratifiedGroupKFold "
        f"(scoring=weighted ROC-AUC), perm_repeats={PERM_REPEATS}"
    )

    df = load_and_prepare()

    cv_results: dict = {}
    temporal_results: dict = {}
    perm_results: dict = {}

    for outcome, out_lbl, exp_n23, exp_n25 in OUTCOMES:
        t_out = time.perf_counter()
        print("\n" + "#" * 96)
        print(f"OUTCOME: {out_lbl}")
        print("#" * 96)

        X23, y23, w23, g23 = prepare_outcome_data(df, outcome, 2023, exp_n23)
        X25, y25, w25, g25 = prepare_outcome_data(df, outcome, 2025, exp_n25)

        prev23_u = float(np.mean(y23))
        prev23_w = float(np.sum(w23 * y23) / np.sum(w23))
        prev25_u = float(np.mean(y25))
        prev25_w = float(np.sum(w25 * y25) / np.sum(w25))
        print(
            f"  2023 complete cases: n={len(X23)}, clusters={len(np.unique(g23))}, "
            f"prev_unw={prev23_u*100:.2f}%, prev_wgt={prev23_w*100:.2f}%"
        )
        print(
            f"  2025 complete cases: n={len(X25)}, clusters={len(np.unique(g25))}, "
            f"prev_unw={prev25_u*100:.2f}%, prev_wgt={prev25_w*100:.2f}%"
        )

        # ---------------------------------------------------------------------
        # PART A: Nested Grouped CV on 2023 (3 repeats x 5 folds = 15 folds)
        # ---------------------------------------------------------------------
        fold_records: list[dict] = []
        chosen_params_by_model: dict[str, list[str]] = {m[0]: [] for m in MODEL_SPECS}
        l1_zero_records: list[dict] = []

        oof_y_list: list[np.ndarray] = []
        oof_w_list: list[np.ndarray] = []
        oof_preds_lists: dict[str, list[np.ndarray]] = {m[0]: [] for m in MODEL_SPECS}

        fold_id = 0
        for rep_idx, rep_seed in enumerate(OUTER_SEEDS):
            outer_cv = StratifiedGroupKFold(
                n_splits=N_OUTER_SPLITS, shuffle=True, random_state=rep_seed
            )
            for sp_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X23, y23, g23)):
                # Assert strict cluster separation between outer train and outer test
                assert set(g23[tr_idx]).isdisjoint(set(g23[te_idx])), (
                    f"Outer CV cluster overlap at repeat={rep_idx}, split={sp_idx}"
                )
                assert len(tr_idx) + len(te_idx) == len(X23)

                X_tr, X_te = X23.iloc[tr_idx], X23.iloc[te_idx]
                y_tr, y_te = y23[tr_idx], y23[te_idx]
                w_tr, w_te = w23[tr_idx], w23[te_idx]
                g_tr = g23[tr_idx]

                oof_y_list.append(y_te)
                oof_w_list.append(w_te)

                inner_seed = rep_seed * 100 + sp_idx
                for mkey, mlbl, _ in MODEL_SPECS:
                    pipe, best_params, best_in_auc = tune_and_fit(
                        mkey, X_tr, y_tr, w_tr, g_tr, inner_seed=inner_seed
                    )
                    p_te = pipe.predict_proba(X_te)[:, 1]
                    metrics = compute_metrics(y_te, p_te, w_te)

                    oof_preds_lists[mkey].append(p_te)
                    chosen_params_by_model[mkey].append(params_to_str(best_params))

                    rec = {
                        "fold_id": fold_id,
                        "repeat": rep_idx,
                        "seed": rep_seed,
                        "split": sp_idx,
                        "n_tr": len(tr_idx),
                        "n_te": len(te_idx),
                        "model": mkey,
                        "label": mlbl,
                        "params": params_to_str(best_params),
                        "inner_auc_w": best_in_auc,
                        **metrics,
                    }
                    if mkey == "M3_LR_L1":
                        nz, nt, znames = inspect_l1_sparsity(pipe)
                        l1_zero_records.append(
                            {
                                "fold_id": fold_id,
                                "C": best_params["clf__C"],
                                "n_zero": nz,
                                "n_total": nt,
                                "zero_names": znames,
                            }
                        )
                    fold_records.append(rec)
                fold_id += 1

        fold_df = pd.DataFrame(fold_records)
        assert len(fold_df) == len(OUTER_SEEDS) * N_OUTER_SPLITS * len(MODEL_SPECS)

        oof_bundle = {
            "y": np.concatenate(oof_y_list),
            "w": np.concatenate(oof_w_list),
            "preds": {k: np.concatenate(v) for k, v in oof_preds_lists.items()},
        }
        cv_results[outcome] = {
            "fold_df": fold_df,
            "oof": oof_bundle,
            "chosen_params": chosen_params_by_model,
            "l1_zeros": l1_zero_records,
        }

        # Print Part A summary table
        print("\n--- PART A: 2023 NESTED GROUPED CV (3 repeats x 5 folds = 15 outer folds) ---")
        print(
            f"  {'Model':<24s} | {'AUC_w (mean±SD)':>16s} | {'AUC_u (mean±SD)':>16s} | "
            f"{'PR_w (mean±SD)':>16s} | {'PR_u (mean±SD)':>16s} | "
            f"{'Brier_w':>14s} | {'LogLoss_w':>14s} | {'O/E_w':>14s} | {'Slope':>14s}"
        )
        print("  " + "-" * 165)

        mean_roc_w_by_model: dict[str, float] = {}
        for mkey, mlbl, _ in MODEL_SPECS:
            sub_m = fold_df[fold_df["model"] == mkey]
            mean_roc_w_by_model[mkey] = float(sub_m["roc_w"].mean())

            def fmt_ms(col: str) -> str:
                vals = sub_m[col].dropna().to_numpy()
                if len(vals) == 0:
                    return f"{'N/A':>14s}"
                return f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}"

            print(
                f"  {mlbl:<24s} | {fmt_ms('roc_w'):>16s} | {fmt_ms('roc_u'):>16s} | "
                f"{fmt_ms('pr_w'):>16s} | {fmt_ms('pr_u'):>16s} | "
                f"{fmt_ms('brier_w'):>14s} | {fmt_ms('logloss_w'):>14s} | "
                f"{fmt_ms('oe_w'):>14s} | {fmt_ms('cal_slope'):>14s}"
            )

        # Print paired differences against Model 1 (LR unpenalized)
        print("\n--- PART A (PAIRED DIFFS vs Model 1 LR unpenalized, 15 folds) ---")
        lr_fold = (
            fold_df[fold_df["model"] == "M1_LR_unpen"]
            .sort_values("fold_id")
            .reset_index(drop=True)
        )
        print(
            f"  {'Model':<24s} | {'dAUC_w mean±SD':>16s} | {'[p2.5, p97.5]':>19s} | "
            f"{'Wins/15':>7s} | {'Rule(>0.01&>=12)':>16s} | "
            f"{'dPR_w mean':>10s} | {'dBrier_w':>10s} | {'dLogLoss_w':>10s}"
        )
        print("  " + "-" * 130)
        for mkey, mlbl, _ in MODEL_SPECS:
            if mkey == "M1_LR_unpen":
                continue
            sub_m = (
                fold_df[fold_df["model"] == mkey]
                .sort_values("fold_id")
                .reset_index(drop=True)
            )
            assert (sub_m["fold_id"].to_numpy() == lr_fold["fold_id"].to_numpy()).all()
            d_auc = sub_m["roc_w"].to_numpy() - lr_fold["roc_w"].to_numpy()
            d_pr = sub_m["pr_w"].to_numpy() - lr_fold["pr_w"].to_numpy()
            d_brier = sub_m["brier_w"].to_numpy() - lr_fold["brier_w"].to_numpy()
            d_ll = sub_m["logloss_w"].to_numpy() - lr_fold["logloss_w"].to_numpy()

            m_da = float(np.mean(d_auc))
            s_da = float(np.std(d_auc, ddof=1))
            p25, p975 = np.percentile(d_auc, [2.5, 97.5])
            wins = int(np.sum(d_auc > 0.0))
            ties = int(np.sum(d_auc == 0.0))
            beats_rule = (m_da > 0.01) and (wins >= 12)
            win_str = f"{wins}/15" if ties == 0 else f"{wins}/15({ties}t)"
            print(
                f"  {mlbl:<24s} | {m_da:+7.4f}±{s_da:.4f}  | "
                f"[{p25:+7.4f}, {p975:+7.4f}] | {win_str:>7s} | "
                f"{('YES' if beats_rule else 'NO'):>16s} | "
                f"{float(np.mean(d_pr)):+10.4f} | {float(np.mean(d_brier)):+10.5f} | "
                f"{float(np.mean(d_ll)):+10.5f}"
            )

        # Print most frequently chosen hyperparameters across the 15 outer folds
        print("\n--- PART A (CHOSEN HYPERPARAMETERS ACROSS 15 OUTER FOLDS) ---")
        for mkey, mlbl, _ in MODEL_SPECS:
            if mkey in ("M0_Dummy", "M1_LR_unpen"):
                continue
            counts = Counter(chosen_params_by_model[mkey]).most_common()
            mode_str, mode_cnt = counts[0]
            dist_str = "; ".join(f"{k} ({v}/15)" for k, v in counts)
            print(f"  {mlbl:<24s} | mode: {mode_str} ({mode_cnt}/15) | all: {dist_str}")

        # Print L1 sparsity across CV folds
        nz_arr = np.array([r["n_zero"] for r in l1_zero_records], dtype=float)
        nt_val = l1_zero_records[0]["n_total"]
        by_c_zero: dict[float, list[int]] = {}
        for r in l1_zero_records:
            by_c_zero.setdefault(r["C"], []).append(r["n_zero"])
        by_c_str = "; ".join(
            f"C={c}: mean={np.mean(v):.2f} (range {min(v)}-{max(v)}, n={len(v)})"
            for c, v in sorted(by_c_zero.items())
        )
        print(
            f"  M3_LR_L1 sparsity (CV)   | zero coefs out of {nt_val}: "
            f"mean={np.mean(nz_arr):.2f}, min={int(np.min(nz_arr))}, max={int(np.max(nz_arr))} | {by_c_str}"
        )

        # Print OOF pooled calibration summary for Figure 11 verification
        print("\n--- PART A (OOF POOLED CALIBRATION SUMMARY, ALL 15 FOLDS) ---")
        for mkey in ("M1_LR_unpen", "M5_RF", "M6_HGB"):
            m_oof = compute_metrics(
                oof_bundle["y"], oof_bundle["preds"][mkey], oof_bundle["w"]
            )
            print(
                f"  {mkey:<14s} | AUC_w={m_oof['roc_w']:.4f}, Brier_w={m_oof['brier_w']:.4f}, "
                f"LogLoss_w={m_oof['logloss_w']:.4f}, O/E_w={m_oof['oe_w']:.4f}, "
                f"Slope={m_oof['cal_slope']:.4f}"
            )

        # ---------------------------------------------------------------------
        # PART B: Temporal Check (tune & fit on all 2023, evaluate on 2025)
        # ---------------------------------------------------------------------
        print("\n--- PART B: TEMPORAL TRANSFER (TUNED & FIT ON ALL 2023 -> EVAL ON 2025) ---")
        fitted_2023_models: dict[str, Pipeline] = {}
        temp_rows: list[dict] = []
        lr_2025_auc_w = np.nan

        for mkey, mlbl, _ in MODEL_SPECS:
            pipe23, best_p23, inner_auc23 = tune_and_fit(
                mkey, X23, y23, w23, g23, inner_seed=SEED
            )
            fitted_2023_models[mkey] = pipe23
            p25 = pipe23.predict_proba(X25)[:, 1]
            m25 = compute_metrics(y25, p25, w25)
            if mkey == "M1_LR_unpen":
                lr_2025_auc_w = m25["roc_w"]
            row = {
                "model": mkey,
                "label": mlbl,
                "params_2023": params_to_str(best_p23),
                "inner_auc_w": inner_auc23,
                **m25,
            }
            if mkey == "M3_LR_L1":
                nz23, nt23, znames23 = inspect_l1_sparsity(pipe23)
                row["l1_zero"] = f"{nz23}/{nt23}"
                row["l1_zero_names"] = znames23
            temp_rows.append(row)

        temp_df = pd.DataFrame(temp_rows)
        temporal_results[outcome] = {
            "temp_df": temp_df,
            "models": fitted_2023_models,
        }

        print(
            f"  {'Model':<24s} | {'AUC_w':>7s} {'dAUC_w':>8s} {'AUC_u':>7s} | "
            f"{'PR_w':>7s} {'PR_u':>7s} | {'Brier_w':>7s} {'LogL_w':>7s} | "
            f"{'O/E_w':>7s} {'Slope':>7s} | Chosen params (2023 full)"
        )
        print("  " + "-" * 145)
        for _, r in temp_df.iterrows():
            d_auc25 = r["roc_w"] - lr_2025_auc_w
            d_str = "   ref  " if r["model"] == "M1_LR_unpen" else f"{d_auc25:+8.4f}"
            slp_str = "    N/A" if np.isnan(r["cal_slope"]) else f"{r['cal_slope']:7.4f}"
            print(
                f"  {r['label']:<24s} | {r['roc_w']:7.4f} {d_str} {r['roc_u']:7.4f} | "
                f"{r['pr_w']:7.4f} {r['pr_u']:7.4f} | {r['brier_w']:7.4f} {r['logloss_w']:7.4f} | "
                f"{r['oe_w']:7.4f} {slp_str} | {r['params_2023']}"
            )

        l1_row = temp_df[temp_df["model"] == "M3_LR_L1"].iloc[0]
        print(
            f"  M3_LR_L1 sparsity (2023 full, {l1_row['params_2023']}): "
            f"zero coefs = {l1_row['l1_zero']}; zeroed features = {l1_row['l1_zero_names']}"
        )

        # Reference check against outputs/temporal_report.md
        lr_row = temp_df[temp_df["model"] == "M1_LR_unpen"].iloc[0]
        if outcome == "sad_hopeless":
            assert abs(lr_row["roc_w"] - 0.7201) < 0.0005, (
                f"LR 2025 sad AUC mismatch vs temporal_report.md: {lr_row['roc_w']}"
            )
            assert abs(lr_row["oe_w"] - 0.8431) < 0.0005, (
                f"LR 2025 sad O/E mismatch vs temporal_report.md: {lr_row['oe_w']}"
            )
            print(
                f"  [Check vs temporal_report.md] sad_hopeless LR 2025: "
                f"AUC_w={lr_row['roc_w']:.4f} (ref 0.7201), O/E_w={lr_row['oe_w']:.4f} (ref 0.8431) -> MATCH"
            )
        else:
            assert abs(lr_row["roc_w"] - 0.7002) < 0.0005, (
                f"LR 2025 pmh AUC mismatch vs temporal_report.md: {lr_row['roc_w']}"
            )
            assert abs(lr_row["oe_w"] - 0.8151) < 0.0005, (
                f"LR 2025 pmh O/E mismatch vs temporal_report.md: {lr_row['oe_w']}"
            )
            print(
                f"  [Check vs temporal_report.md] pmh_high LR 2025: "
                f"AUC_w={lr_row['roc_w']:.4f} (ref 0.7002), O/E_w={lr_row['oe_w']:.4f} (ref 0.8151) -> MATCH"
            )

        # ---------------------------------------------------------------------
        # PART C: Permutation Importance on 2025 (LR vs Best Tree Model)
        # ---------------------------------------------------------------------
        best_tree_key = (
            "M6_HGB"
            if mean_roc_w_by_model["M6_HGB"] >= mean_roc_w_by_model["M5_RF"]
            else "M5_RF"
        )
        best_tree_lbl = dict((k, l) for k, l, _ in MODEL_SPECS)[best_tree_key]
        print(
            f"\n--- PART C: PERMUTATION IMPORTANCE ON 2025 ({PERM_REPEATS} repeats, drop in weighted ROC-AUC) ---"
        )
        print(
            f"  Best tree model selected by 2023 CV weighted ROC-AUC: {best_tree_lbl} "
            f"(HGB={mean_roc_w_by_model['M6_HGB']:.4f} vs RF={mean_roc_w_by_model['M5_RF']:.4f})"
        )

        imp_lr = permutation_importance_weighted_auc(
            fitted_2023_models["M1_LR_unpen"], X25, y25, w25, n_repeats=PERM_REPEATS, seed=SEED
        )
        imp_tree = permutation_importance_weighted_auc(
            fitted_2023_models[best_tree_key], X25, y25, w25, n_repeats=PERM_REPEATS, seed=SEED
        )

        merged_imp = imp_lr.merge(
            imp_tree[["feature", "mean_drop", "sd_drop", "rank"]],
            on="feature",
            suffixes=("_lr", "_tree"),
        ).sort_values("rank_lr")

        rho, rho_p = stats.spearmanr(merged_imp["rank_lr"], merged_imp["rank_tree"])
        exact_match = bool((merged_imp["rank_lr"] == merged_imp["rank_tree"]).all())
        top3_lr = list(merged_imp.sort_values("rank_lr")["feature"].head(3))
        top3_tree = list(merged_imp.sort_values("rank_tree")["feature"].head(3))

        print(
            f"  {'Feature':<16s} | {'LR dAUC (mean±SD)':>18s} {'Rk':>3s} | "
            f"{best_tree_key + ' dAUC (mean±SD)':>22s} {'Rk':>3s}"
        )
        print("  " + "-" * 74)
        for _, r in merged_imp.iterrows():
            print(
                f"  {r['label']:<16s} | {r['mean_drop_lr']:+8.4f}±{r['sd_drop_lr']:.4f}    {int(r['rank_lr']):2d} | "
                f"{r['mean_drop_tree']:+12.4f}±{r['sd_drop_tree']:.4f}    {int(r['rank_tree']):2d}"
            )
        print(
            f"  Ranking agreement: Spearman rho={rho:.4f} (p={rho_p:.4f}), "
            f"exact_all6_match={exact_match}, top3_LR={top3_lr}, top3_tree={top3_tree}"
        )

        perm_results[outcome] = {
            "best_tree_key": best_tree_key,
            "best_tree_lbl": best_tree_lbl,
            "merged": merged_imp,
            "spearman_rho": float(rho),
            "spearman_p": float(rho_p),
            "exact_match": exact_match,
        }

        print(f"\n  [Outcome {outcome} completed in {time.perf_counter() - t_out:.1f}s]")

    # -------------------------------------------------------------------------
    # Figures
    # -------------------------------------------------------------------------
    fig10_path = make_figure_10_model_comparison(cv_results)
    fig11_path = make_figure_11_calibration_curves(cv_results)
    print("\n" + "=" * 96)
    print(f"Saved figure 10: {fig10_path}")
    print(f"Saved figure 11: {fig11_path}")

    total_sec = time.perf_counter() - t_start
    print(f"TOTAL RUNTIME: {total_sec:.2f} seconds ({total_sec / 60.0:.2f} minutes)")
    print("=" * 96)


if __name__ == "__main__":
    main()

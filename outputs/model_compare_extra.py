"""Additional Predictive Model Comparison for CDC YRBS 2023 & 2025.

Compares three additional model families against the unpenalized logistic regression
reference (R) using the exact same protocol, folds, sample weights, and metrics as
outputs/model_compare.py:
  R. LR (unpenalized)        — reference (reproduces M1 from model_compare.py)
  X. XGBoost                 — histogram GBDT on 6 ordinal/binary features
  G. LightGBM                — leaf-wise GBDT on 6 ordinal/binary features
  N. Neural Net (Torch MLP)  — 2-hidden-layer LeakyReLU MLP on OHE + StandardScaler

Evaluation:
  A. Nested grouped CV on 2023: outer StratifiedGroupKFold (5 folds by cluster,
     3 repeats with seeds 42, 43, 44 -> 15 outer folds), inner 3-fold
     StratifiedGroupKFold on outer training data only (seed = rep_seed*100 + split,
     scoring = weighted ROC-AUC).
  B. Temporal check: tune each model on all 2023 data via inner 3-fold grouped CV
     (seed=SEED), refit on all 2023 data, and evaluate on 2025 complete cases.

Figure:
  - outputs/figures/12_extra_models.png

Run from workspace root:
    python outputs/model_compare_extra.py
"""

from __future__ import annotations

import itertools
import sys
import time
from collections import Counter
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from lightgbm import LGBMClassifier
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

# Import reviewed helpers without modifying existing scripts
SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from analysis import FIG_DIR, SEED, load_and_prepare  # noqa: E402
from model_compare import (  # noqa: E402
    N_INNER_SPLITS,
    N_OUTER_SPLITS,
    OUTCOMES,
    OUTER_SEEDS,
    LinearFeatureDeriver,
    TreeFeatureSelector,
    compute_metrics,
    make_ohe_transformer,
    params_to_str,
    prepare_outcome_data,
)

# Threading and RNG configuration
torch.set_num_threads(4)
np.random.seed(SEED)
TREE_N_JOBS = 8

MODEL_SPECS = [
    ("R_LR_unpen", "R. LR (unpenalized)", "linear"),
    ("X_XGBoost", "X. XGBoost", "tree"),
    ("G_LightGBM", "G. LightGBM", "tree"),
    ("N_MLP", "N. Neural Net (MLP)", "neural"),
]

# Reference values from model_compare_report.md for R (LR unpenalized)
REF_CV_AUC_W = {
    "sad_hopeless": 0.7458,
    "pmh_high": 0.7053,
}
REF_2025_AUC_W = {
    "sad_hopeless": 0.7201,
    "pmh_high": 0.7002,
}
REF_2025_OE_W = {
    "sad_hopeless": 0.8431,
    "pmh_high": 0.8151,
}

# Ordered grids per parameter (low -> high) for edge-of-grid auditing
PARAM_GRIDS: dict[str, dict[str, list]] = {
    "X_XGBoost": {
        "clf__max_depth": [1, 2, 3],
        "clf__learning_rate": [0.01, 0.03, 0.1],
        "clf__n_estimators": [100, 300],
    },
    "G_LightGBM": {
        "clf__num_leaves": [2, 3, 7],
        "clf__learning_rate": [0.01, 0.03, 0.1],
        "clf__n_estimators": [100, 300],
    },
    "N_MLP": {
        "clf__hidden_sizes": [(32, 16), (64, 32)],
        "clf__weight_decay": [1e-3, 1e-2],
        "clf__epochs": [3, 5, 10, 15],
    },
}


class TorchMLPClassifier(BaseEstimator, ClassifierMixin):
    """Sklearn-compatible 2-hidden-layer PyTorch MLP for weighted binary classification.

    Architecture:
        Linear(d, h1) -> LeakyReLU(0.01) -> Linear(h1, h2) -> LeakyReLU(0.01) -> Linear(h2, 1)
    Loss:
        BCEWithLogitsLoss(reduction="none") * normalized sample_weight (mean 1 within fit),
        averaged over each mini-batch.
    Optimizer:
        Adam(lr=1e-3, weight_decay=weight_decay), fixed epochs, no early stopping.
    """

    def __init__(
        self,
        hidden_sizes: tuple[int, int] = (32, 16),
        weight_decay: float = 1e-4,
        epochs: int = 15,
        lr: float = 1e-3,
        batch_size: int = 256,
        random_state: int = SEED,
    ) -> None:
        self.hidden_sizes = hidden_sizes
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.lr = lr
        self.batch_size = batch_size
        self.random_state = random_state

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        sample_weight: np.ndarray | None = None,
    ) -> "TorchMLPClassifier":
        if torch.get_num_threads() != 4:
            torch.set_num_threads(4)

        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        n_samples, n_features = X_arr.shape
        assert len(y_arr) == n_samples

        uniq = np.unique(y_arr.astype(int))
        assert set(uniq.tolist()).issubset({0, 1}), f"Expected binary y, got {uniq}"
        self.classes_ = np.array([0, 1], dtype=int)
        self.n_features_in_ = n_features

        if sample_weight is None:
            w_norm = np.ones(n_samples, dtype=np.float32)
        else:
            w_arr = np.asarray(sample_weight, dtype=np.float64)
            assert len(w_arr) == n_samples and np.all(np.isfinite(w_arr)) and np.all(w_arr > 0)
            w_norm = (w_arr / float(np.mean(w_arr))).astype(np.float32)

        torch.manual_seed(int(self.random_state))
        rng = np.random.default_rng(int(self.random_state))

        h1, h2 = int(self.hidden_sizes[0]), int(self.hidden_sizes[1])
        self.net_ = nn.Sequential(
            nn.Linear(n_features, h1),
            nn.LeakyReLU(0.01),
            nn.Linear(h1, h2),
            nn.LeakyReLU(0.01),
            nn.Linear(h2, 1),
        )

        optimizer = torch.optim.Adam(
            self.net_.parameters(),
            lr=float(self.lr),
            weight_decay=float(self.weight_decay),
        )
        criterion = nn.BCEWithLogitsLoss(reduction="none")

        Xt = torch.from_numpy(X_arr)
        yt = torch.from_numpy(y_arr)
        wt = torch.from_numpy(w_norm)

        self.net_.train()
        bs = int(self.batch_size)
        for _ in range(int(self.epochs)):
            perm = torch.from_numpy(rng.permutation(n_samples))
            Xp = Xt[perm]
            yp = yt[perm]
            wp = wt[perm]
            for start in range(0, n_samples, bs):
                end = start + bs
                optimizer.zero_grad(set_to_none=True)
                logits = self.net_(Xp[start:end]).squeeze(-1)
                loss = (criterion(logits, yp[start:end]) * wp[start:end]).mean()
                loss.backward()
                optimizer.step()

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_arr = np.asarray(X, dtype=np.float32)
        self.net_.eval()
        with torch.no_grad():
            logits = self.net_(torch.from_numpy(X_arr)).squeeze(-1)
            p1 = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
        p1 = np.clip(p1, 0.0, 1.0)
        return np.column_stack([1.0 - p1, p1])

    def predict(self, X: np.ndarray) -> np.ndarray:
        p1 = self.predict_proba(X)[:, 1]
        return self.classes_[(p1 >= 0.5).astype(int)]


def build_model_and_grid(model_key: str) -> tuple[Pipeline, list[dict]]:
    """Return an unfitted sklearn Pipeline and its hyperparameter grid."""
    if model_key == "R_LR_unpen":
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

    if model_key == "X_XGBoost":
        pipe = Pipeline(
            [
                ("pre", TreeFeatureSelector()),
                (
                    "clf",
                    XGBClassifier(
                        tree_method="hist",
                        subsample=0.8,
                        colsample_bytree=0.8,
                        min_child_weight=5,
                        eval_metric="logloss",
                        random_state=SEED,
                        n_jobs=TREE_N_JOBS,
                    ),
                ),
            ]
        )
        pg = PARAM_GRIDS["X_XGBoost"]
        grid = [
            {
                "clf__max_depth": md,
                "clf__learning_rate": lr,
                "clf__n_estimators": ne,
            }
            for md, lr, ne in itertools.product(
                pg["clf__max_depth"],
                pg["clf__learning_rate"],
                pg["clf__n_estimators"],
            )
        ]
        return pipe, grid

    if model_key == "G_LightGBM":
        pipe = Pipeline(
            [
                ("pre", TreeFeatureSelector()),
                (
                    "clf",
                    LGBMClassifier(
                        subsample=0.8,
                        subsample_freq=1,
                        colsample_bytree=0.8,
                        min_child_samples=50,
                        verbose=-1,
                        random_state=SEED,
                        n_jobs=TREE_N_JOBS,
                    ),
                ),
            ]
        )
        pg = PARAM_GRIDS["G_LightGBM"]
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

    if model_key == "N_MLP":
        pipe = Pipeline(
            [
                ("derive", LinearFeatureDeriver()),
                ("pre", make_ohe_transformer()),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    TorchMLPClassifier(
                        hidden_sizes=(32, 16),
                        weight_decay=1e-4,
                        epochs=15,
                        lr=1e-3,
                        batch_size=256,
                        random_state=SEED,
                    ),
                ),
            ]
        )
        pg = PARAM_GRIDS["N_MLP"]
        grid = [
            {
                "clf__hidden_sizes": hs,
                "clf__weight_decay": wd,
                "clf__epochs": ep,
            }
            for hs, wd, ep in itertools.product(
                pg["clf__hidden_sizes"],
                pg["clf__weight_decay"],
                pg["clf__epochs"],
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
) -> tuple[Pipeline, dict, float]:
    """Select hyperparameters on training data only via inner 3-fold grouped CV, then refit.

    Mirrors model_compare.tune_and_fit identically: same StratifiedGroupKFold inner splits,
    same seed formula, same weighted ROC-AUC scoring, same cluster-separation asserts.
    """
    base_pipe, grid = build_model_and_grid(model_key)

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


def check_mlp_determinism(X: pd.DataFrame, y: np.ndarray, w: np.ndarray) -> None:
    """Self-check: fitting the MLP pipeline twice with the same seed gives identical predictions."""
    base_pipe, _ = build_model_and_grid("N_MLP")
    p_a = clone(base_pipe)
    p_b = clone(base_pipe)
    params = {
        "clf__hidden_sizes": (64, 32),
        "clf__weight_decay": 1e-4,
        "clf__epochs": 15,
        "clf__random_state": SEED,
    }
    p_a.set_params(**params)
    p_b.set_params(**params)

    X_sub = X.iloc[:2000]
    y_sub = y[:2000]
    w_sub = w[:2000]

    p_a.fit(X_sub, y_sub, clf__sample_weight=w_sub)
    p_b.fit(X_sub, y_sub, clf__sample_weight=w_sub)

    pred_a = p_a.predict_proba(X_sub)[:, 1]
    pred_b = p_b.predict_proba(X_sub)[:, 1]
    max_diff = float(np.max(np.abs(pred_a - pred_b)))
    assert np.array_equal(pred_a, pred_b), (
        f"MLP determinism check failed: max abs diff = {max_diff}"
    )
    print(
        f"[Self-check] TorchMLPClassifier determinism (same seed={SEED}, n=2000): "
        f"PASS (exact bit-for-bit match, max_abs_diff={max_diff:.1e})"
    )


def summarize_grid_edges(
    model_key: str,
    chosen_param_dicts: list[dict],
    n_folds: int,
) -> list[str]:
    """Summarize how often each hyperparameter lands at the low/high edges of its grid."""
    lines: list[str] = []
    pg = PARAM_GRIDS[model_key]
    for param_key, values in pg.items():
        short_k = param_key.replace("clf__", "")
        vals_chosen = [d[param_key] for d in chosen_param_dicts]
        lo_val = values[0]
        hi_val = values[-1]
        n_lo = sum(v == lo_val for v in vals_chosen)
        n_hi = sum(v == hi_val for v in vals_chosen)
        if len(values) == 2:
            lines.append(
                f"{short_k}: low={lo_val} ({n_lo}/{n_folds}), high={hi_val} ({n_hi}/{n_folds}) [2-level grid]"
            )
        else:
            per_val = ", ".join(
                f"{v}: {sum(x == v for x in vals_chosen)}/{n_folds}" for v in values
            )
            n_mid = n_folds - n_lo - n_hi
            n_edge = n_lo + n_hi
            lines.append(
                f"{short_k}: [{per_val}] -> low={lo_val} ({n_lo}/{n_folds}), "
                f"mid ({n_mid}/{n_folds}), high={hi_val} ({n_hi}/{n_folds}) -> edge={n_edge}/{n_folds}"
            )
    return lines


def make_figure_12_extra_models(cv_results: dict, n_total_folds: int) -> Path:
    """Figure 12: Per-fold weighted ROC-AUC for R/X/G/N (means ± SD, LR mean + 0.01)."""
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

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.8))

    short_labels = {
        "R_LR_unpen": "R. LR\n(unpen.)",
        "X_XGBoost": "X. XGBoost",
        "G_LightGBM": "G. LightGBM",
        "N_MLP": "N. Neural Net\n(MLP)",
    }
    colors = {
        "R_LR_unpen": "#1f77b4",
        "X_XGBoost": "#ff7f0e",
        "G_LightGBM": "#2ca02c",
        "N_MLP": "#9467bd",
    }

    rng = np.random.default_rng(SEED)
    jitter_offsets = rng.uniform(-0.15, 0.15, size=n_total_folds)
    model_keys = [m[0] for m in MODEL_SPECS]
    x_pos = np.arange(len(model_keys))

    for col_idx, (outcome, out_lbl, n23, _) in enumerate(OUTCOMES):
        ax = axes[col_idx]
        fold_df = cv_results[outcome]["fold_df"]

        lr_vals = fold_df[fold_df["model"] == "R_LR_unpen"]["roc_w"].to_numpy()
        lr_mean = float(np.mean(lr_vals))

        all_vals = fold_df["roc_w"].to_numpy()
        y_lo = max(0.55, float(np.min(all_vals)) - 0.010)
        y_hi = max(float(np.max(all_vals)) + 0.018, lr_mean + 0.022)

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
                s=30,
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
                markersize=7.0,
                elinewidth=1.4,
                capsize=3.8,
                zorder=5,
                label="Mean ± SD" if (col_idx == 0 and xi == 0) else None,
            )
            ax.text(
                xi,
                mean_v + sd_v + 0.0032,
                f"{mean_v:.4f}",
                ha="center",
                va="bottom",
                fontsize=8.4,
                fontweight="bold",
                color="#222222",
                zorder=6,
                bbox=dict(
                    facecolor="white",
                    edgecolor="none",
                    alpha=0.90,
                    pad=1.5,
                ),
            )

        ax.axhline(
            lr_mean,
            color="#1f77b4",
            linestyle="--",
            linewidth=1.1,
            alpha=0.85,
            label="LR (unpen.) mean" if col_idx == 0 else None,
            zorder=2,
        )
        ax.axhline(
            lr_mean + 0.01,
            color="#d62728",
            linestyle=":",
            linewidth=1.3,
            alpha=0.90,
            label="LR mean + 0.01 (practical rule)" if col_idx == 0 else None,
            zorder=2,
        )

        ax.set_xlim(-0.55, len(model_keys) - 0.45)
        ax.set_ylim(y_lo, y_hi)
        ax.grid(axis="y", linestyle=":", alpha=0.45)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([short_labels[k] for k in model_keys], fontsize=9.2)
        ax.set_xlabel("Model")
        if col_idx == 0:
            ax.set_ylabel(
                f"Weighted ROC-AUC (nested {len(OUTER_SEEDS)}×{N_OUTER_SPLITS} grouped CV)"
            )
        ax.set_title(f"{out_lbl}\n2023 complete cases (n={n23}, {n_total_folds} outer folds)")

    # Shared figure-level legend placed cleanly above the two panels (covers no data)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.51, 0.925),
        ncol=4,
        frameon=True,
        fontsize=8.8,
        framealpha=0.96,
    )
    fig.suptitle(
        "Extra Models vs Logistic Regression on 2023 YRBS: Weighted ROC-AUC Across Grouped CV Folds",
        fontsize=12.2,
        fontweight="bold",
        y=0.975,
    )
    fig.subplots_adjust(top=0.79, bottom=0.14, left=0.075, right=0.98, wspace=0.20)
    out_path = FIG_DIR / "12_extra_models.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    return out_path


def main() -> None:
    t_start = time.perf_counter()
    n_total_folds = len(OUTER_SEEDS) * N_OUTER_SPLITS
    win_threshold = 12 if n_total_folds == 15 else 4

    print("=" * 96)
    print("EXTRA MODEL COMPARISON: LR vs XGBoost, LightGBM & Torch MLP (CDC YRBS 2023 CV & 2025)")
    print("=" * 96)
    print(
        f"Config: SEED={SEED}, TREE_N_JOBS={TREE_N_JOBS}, torch_threads={torch.get_num_threads()}, "
        f"outer={len(OUTER_SEEDS)}x{N_OUTER_SPLITS} StratifiedGroupKFold (seeds={OUTER_SEEDS}), "
        f"inner={N_INNER_SPLITS}-fold StratifiedGroupKFold (scoring=weighted ROC-AUC)"
    )

    df = load_and_prepare()

    # Run MLP determinism self-check once on real 2023 sad_hopeless data
    X_chk, y_chk, w_chk, _ = prepare_outcome_data(df, OUTCOMES[0][0], 2023, OUTCOMES[0][2])
    check_mlp_determinism(X_chk, y_chk, w_chk)

    cv_results: dict = {}
    temporal_results: dict = {}

    for outcome, out_lbl, exp_n23, exp_n25 in OUTCOMES:
        t_out = time.perf_counter()
        print("\n" + "#" * 96)
        print(f"OUTCOME: {out_lbl}")
        print("#" * 96, flush=True)

        X23, y23, w23, g23 = prepare_outcome_data(df, outcome, 2023, exp_n23)
        X25, y25, w25, g25 = prepare_outcome_data(df, outcome, 2025, exp_n25)
        assert len(X23) == exp_n23 and len(X25) == exp_n25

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
            f"prev_unw={prev25_u*100:.2f}%, prev_wgt={prev25_w*100:.2f}%",
            flush=True,
        )

        # ---------------------------------------------------------------------
        # PART A: Nested Grouped CV on 2023 (3 repeats x 5 folds = 15 folds)
        # ---------------------------------------------------------------------
        fold_records: list[dict] = []
        chosen_params_str: dict[str, list[str]] = {m[0]: [] for m in MODEL_SPECS}
        chosen_params_dicts: dict[str, list[dict]] = {m[0]: [] for m in MODEL_SPECS}

        oof_y_list: list[np.ndarray] = []
        oof_w_list: list[np.ndarray] = []
        oof_preds_lists: dict[str, list[np.ndarray]] = {m[0]: [] for m in MODEL_SPECS}

        fold_id = 0
        for rep_idx, rep_seed in enumerate(OUTER_SEEDS):
            t_rep = time.perf_counter()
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
                    chosen_params_str[mkey].append(params_to_str(best_params))
                    chosen_params_dicts[mkey].append(dict(best_params))

                    fold_records.append(
                        {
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
                    )
                fold_id += 1
            print(
                f"  [Progress] {outcome} repeat {rep_idx + 1}/{len(OUTER_SEEDS)} "
                f"(seed={rep_seed}) finished in {time.perf_counter() - t_rep:.1f}s",
                flush=True,
            )

        fold_df = pd.DataFrame(fold_records)
        assert len(fold_df) == n_total_folds * len(MODEL_SPECS)

        # Assert R (LR unpenalized) reproduces model_compare_report.md to 4 decimals
        r_mean_auc_w = float(fold_df[fold_df["model"] == "R_LR_unpen"]["roc_w"].mean())
        expected_r_cv = REF_CV_AUC_W[outcome]
        assert f"{r_mean_auc_w:.4f}" == f"{expected_r_cv:.4f}", (
            f"Reference R CV weighted AUC mismatch for {outcome}: "
            f"got {r_mean_auc_w:.6f}, expected {expected_r_cv:.4f}"
        )
        print(
            f"\n  [Check vs model_compare_report.md] {outcome} R (LR unpenalized) CV AUC_w: "
            f"{r_mean_auc_w:.4f} (ref {expected_r_cv:.4f}) -> EXACT MATCH"
        )

        oof_bundle = {
            "y": np.concatenate(oof_y_list),
            "w": np.concatenate(oof_w_list),
            "preds": {k: np.concatenate(v) for k, v in oof_preds_lists.items()},
        }
        cv_results[outcome] = {
            "fold_df": fold_df,
            "oof": oof_bundle,
            "chosen_params_str": chosen_params_str,
            "chosen_params_dicts": chosen_params_dicts,
        }

        # Print Part A summary table
        print(
            f"\n--- PART A: 2023 NESTED GROUPED CV ({len(OUTER_SEEDS)} repeats x {N_OUTER_SPLITS} folds = {n_total_folds} outer folds) ---"
        )
        print(
            f"  {'Model':<22s} | {'AUC_w (mean±SD)':>16s} | {'AUC_u (mean±SD)':>16s} | "
            f"{'PR_w (mean±SD)':>16s} | {'PR_u (mean±SD)':>16s} | "
            f"{'Brier_w':>14s} | {'LogLoss_w':>14s} | {'O/E_w':>14s} | {'Slope':>14s}"
        )
        print("  " + "-" * 163)

        for mkey, mlbl, _ in MODEL_SPECS:
            sub_m = fold_df[fold_df["model"] == mkey]

            def fmt_ms(col: str) -> str:
                vals = sub_m[col].dropna().to_numpy()
                if len(vals) == 0:
                    return f"{'N/A':>14s}"
                return f"{np.mean(vals):.4f}±{np.std(vals, ddof=1):.4f}"

            print(
                f"  {mlbl:<22s} | {fmt_ms('roc_w'):>16s} | {fmt_ms('roc_u'):>16s} | "
                f"{fmt_ms('pr_w'):>16s} | {fmt_ms('pr_u'):>16s} | "
                f"{fmt_ms('brier_w'):>14s} | {fmt_ms('logloss_w'):>14s} | "
                f"{fmt_ms('oe_w'):>14s} | {fmt_ms('cal_slope'):>14s}"
            )

        # Print paired differences against R (LR unpenalized) using range [min, max] (NOT a CI)
        print(
            f"\n--- PART A (PAIRED DIFFS vs R: LR unpenalized, {n_total_folds} non-independent folds; spread = range [min, max]) ---"
        )
        lr_fold = (
            fold_df[fold_df["model"] == "R_LR_unpen"]
            .sort_values("fold_id")
            .reset_index(drop=True)
        )
        print(
            f"  {'Model':<22s} | {'dAUC_w mean±SD':>16s} | {'Range [min, max]':>19s} | "
            f"{f'Wins/{n_total_folds}':>8s} | {f'Rule(>0.01&>={win_threshold})':>16s} | "
            f"{'dPR_w mean':>10s} | {'dBrier_w':>10s} | {'dLogLoss_w':>10s}"
        )
        print("  " + "-" * 130)
        for mkey, mlbl, _ in MODEL_SPECS:
            if mkey == "R_LR_unpen":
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
            d_min = float(np.min(d_auc))
            d_max = float(np.max(d_auc))
            wins = int(np.sum(d_auc > 0.0))
            ties = int(np.sum(d_auc == 0.0))
            beats_rule = (m_da > 0.01) and (wins >= win_threshold)
            win_str = (
                f"{wins}/{n_total_folds}"
                if ties == 0
                else f"{wins}/{n_total_folds}({ties}t)"
            )
            print(
                f"  {mlbl:<22s} | {m_da:+7.4f}±{s_da:.4f}  | "
                f"[{d_min:+7.4f}, {d_max:+7.4f}] | {win_str:>8s} | "
                f"{('YES' if beats_rule else 'NO'):>16s} | "
                f"{float(np.mean(d_pr)):+10.4f} | {float(np.mean(d_brier)):+10.5f} | "
                f"{float(np.mean(d_ll)):+10.5f}"
            )

        # Print chosen hyperparameters (mode + full distribution + grid-edge counts)
        print(f"\n--- PART A (CHOSEN HYPERPARAMETERS & GRID-EDGE CHECK, {n_total_folds} OUTER FOLDS) ---")
        for mkey, mlbl, _ in MODEL_SPECS:
            if mkey == "R_LR_unpen":
                continue
            counts = Counter(chosen_params_str[mkey]).most_common()
            mode_str, mode_cnt = counts[0]
            dist_str = "; ".join(f"{k} ({v}/{n_total_folds})" for k, v in counts)
            print(f"  {mlbl:<22s} | mode: {mode_str} ({mode_cnt}/{n_total_folds})")
            print(f"    all combos: {dist_str}")
            for edge_line in summarize_grid_edges(
                mkey, chosen_params_dicts[mkey], n_total_folds
            ):
                print(f"    edge check: {edge_line}")

        # Print OOF pooled calibration summary across all folds
        print(f"\n--- PART A (OOF POOLED CALIBRATION SUMMARY, ALL {n_total_folds} FOLDS) ---")
        for mkey, mlbl, _ in MODEL_SPECS:
            m_oof = compute_metrics(
                oof_bundle["y"], oof_bundle["preds"][mkey], oof_bundle["w"]
            )
            print(
                f"  {mlbl:<22s} | AUC_w={m_oof['roc_w']:.4f}, Brier_w={m_oof['brier_w']:.4f}, "
                f"LogLoss_w={m_oof['logloss_w']:.4f}, O/E_w={m_oof['oe_w']:.4f}, "
                f"Slope={m_oof['cal_slope']:.4f}"
            )

        # ---------------------------------------------------------------------
        # PART B: Temporal Check (tune & fit on all 2023, evaluate on 2025)
        # ---------------------------------------------------------------------
        print("\n--- PART B: TEMPORAL TRANSFER (TUNED & FIT ON ALL 2023 -> EVAL ON 2025) ---")
        temp_rows: list[dict] = []
        lr_2025_auc_w = np.nan

        for mkey, mlbl, _ in MODEL_SPECS:
            pipe23, best_p23, inner_auc23 = tune_and_fit(
                mkey, X23, y23, w23, g23, inner_seed=SEED
            )
            p25 = pipe23.predict_proba(X25)[:, 1]
            m25 = compute_metrics(y25, p25, w25)
            if mkey == "R_LR_unpen":
                lr_2025_auc_w = m25["roc_w"]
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
        temporal_results[outcome] = temp_df

        print(
            f"  {'Model':<22s} | {'AUC_w':>7s} {'dAUC_w':>8s} {'AUC_u':>7s} | "
            f"{'PR_w':>7s} {'PR_u':>7s} | {'Brier_w':>7s} {'LogL_w':>7s} | "
            f"{'O/E_w':>7s} {'Slope':>7s} | Chosen params (2023 full)"
        )
        print("  " + "-" * 145)
        for _, r in temp_df.iterrows():
            d_auc25 = r["roc_w"] - lr_2025_auc_w
            d_str = "   ref  " if r["model"] == "R_LR_unpen" else f"{d_auc25:+8.4f}"
            slp_str = "    N/A" if np.isnan(r["cal_slope"]) else f"{r['cal_slope']:7.4f}"
            print(
                f"  {r['label']:<22s} | {r['roc_w']:7.4f} {d_str} {r['roc_u']:7.4f} | "
                f"{r['pr_w']:7.4f} {r['pr_u']:7.4f} | {r['brier_w']:7.4f} {r['logloss_w']:7.4f} | "
                f"{r['oe_w']:7.4f} {slp_str} | {r['params_2023']}"
            )

        # Assert R reproduces 2025 reference values (0.7201 / 0.7002 and O/E 0.8431 / 0.8151)
        lr_row = temp_df[temp_df["model"] == "R_LR_unpen"].iloc[0]
        exp_auc25 = REF_2025_AUC_W[outcome]
        exp_oe25 = REF_2025_OE_W[outcome]
        assert f"{lr_row['roc_w']:.4f}" == f"{exp_auc25:.4f}", (
            f"R 2025 {outcome} AUC_w mismatch: got {lr_row['roc_w']:.6f}, expected {exp_auc25:.4f}"
        )
        assert f"{lr_row['oe_w']:.4f}" == f"{exp_oe25:.4f}", (
            f"R 2025 {outcome} O/E_w mismatch: got {lr_row['oe_w']:.6f}, expected {exp_oe25:.4f}"
        )
        print(
            f"  [Check vs model_compare.py] {outcome} R 2025: "
            f"AUC_w={lr_row['roc_w']:.4f} (ref {exp_auc25:.4f}), "
            f"O/E_w={lr_row['oe_w']:.4f} (ref {exp_oe25:.4f}) -> EXACT MATCH"
        )
        print(f"\n  [Outcome {outcome} completed in {time.perf_counter() - t_out:.1f}s]", flush=True)

    # -------------------------------------------------------------------------
    # Figure 12
    # -------------------------------------------------------------------------
    fig12_path = make_figure_12_extra_models(cv_results, n_total_folds)
    print("\n" + "=" * 96)
    print(f"Saved figure 12: {fig12_path}")

    total_sec = time.perf_counter() - t_start
    print(f"TOTAL RUNTIME: {total_sec:.2f} seconds ({total_sec / 60.0:.2f} minutes)")
    print("=" * 96)


if __name__ == "__main__":
    main()

"""Model benchmarking, group-aware cross-validation, and training pipeline.

Trains and compares four tabular classifiers (Logistic Regression, Random Forest,
LightGBM, and XGBoost) using customer-grouped StratifiedGroupKFold to prevent
repeat-borrower leakage. Selects the best model by Precision-Recall AUC (PR-AUC),
computes the profit-optimal decision threshold, and persists artifacts.
"""

import json

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import (
    AVG_NET_YIELD_RATE,
    LOSS_GIVEN_DEFAULT,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    N_SPLITS,
    REVIEW_BAND_MARGIN,
    SEED,
)
from src.preprocess import build_preprocessor, load_and_prepare_data


def _get_candidate_models(pos_weight: float) -> dict[str, tuple[object, bool]]:
    """Return dictionary of {model_name: (estimator, requires_scaling)}."""
    return {
        "Logistic Regression": (
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced",
                random_state=SEED,
            ),
            True,
        ),
        "Random Forest": (
            RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_leaf=10,
                class_weight="balanced_subsample",
                n_jobs=-1,
                random_state=SEED,
            ),
            False,
        ),
        "LightGBM": (
            LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                num_leaves=31,
                subsample_for_bin=50000,
                scale_pos_weight=pos_weight,
                random_state=SEED,
                verbose=-1,
            ),
            False,
        ),
        "XGBoost": (
            XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_weight,
                eval_metric="logloss",
                n_jobs=-1,
                random_state=SEED,
            ),
            False,
        ),
    }


def find_optimal_business_threshold(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    loan_amounts: np.ndarray,
) -> tuple[float, float]:
    """Find the probability cutoff maximizing expected net portfolio profit (KES).

    Approving a loan with P(default) < threshold yields:
      - +AVG_NET_YIELD_RATE * principal if repaid (y == 0)
      - -LOSS_GIVEN_DEFAULT * principal if defaulted (y == 1)
    """
    thresholds = np.linspace(0.05, 0.90, 171)
    best_thresh = 0.50
    best_profit = -np.inf

    for t in thresholds:
        approved = y_probs < t
        if not np.any(approved):
            continue
        repaid_mask = approved & (y_true == 0)
        default_mask = approved & (y_true == 1)

        profit = (
            np.sum(loan_amounts[repaid_mask]) * AVG_NET_YIELD_RATE
            - np.sum(loan_amounts[default_mask]) * LOSS_GIVEN_DEFAULT
        )
        if profit > best_profit:
            best_profit = float(profit)
            best_thresh = float(t)

    return round(best_thresh, 4), round(best_profit, 2)


def train_and_benchmark() -> None:
    """Execute 5-fold StratifiedGroupKFold benchmarking and save the winning model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    X, y, groups = load_and_prepare_data()

    neg_count = int((y == 0).sum())
    pos_count = int((y == 1).sum())
    pos_weight = neg_count / max(pos_count, 1)
    print(f"Loaded {len(X):,} loans | Default rate: {y.mean() * 100:.2f}% | scale_pos_weight: {pos_weight:.1f}")

    cv = StratifiedGroupKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    candidates = _get_candidate_models(pos_weight)

    oof_predictions: dict[str, np.ndarray] = {}
    benchmark_rows: list[dict] = []

    for name, (estimator, scale_num) in candidates.items():
        oof_probs = np.zeros(len(X), dtype=np.float64)

        for train_idx, val_idx in cv.split(X, y, groups):
            X_train, y_train = X.iloc[train_idx], y.iloc[train_idx]
            X_val = X.iloc[val_idx]

            pipe = Pipeline(
                steps=[
                    ("preprocessor", build_preprocessor(scale_numeric=scale_num)),
                    ("model", estimator),
                ]
            )
            pipe.fit(X_train, y_train)
            oof_probs[val_idx] = pipe.predict_proba(X_val)[:, 1]

        roc_auc = roc_auc_score(y, oof_probs)
        pr_auc = average_precision_score(y, oof_probs)
        oof_predictions[name] = oof_probs

        benchmark_rows.append({
            "Model": name,
            "OOF_ROC_AUC": round(float(roc_auc), 4),
            "OOF_PR_AUC": round(float(pr_auc), 4),
        })
        print(f"  {name:<20} | ROC-AUC: {roc_auc:.4f} | PR-AUC: {pr_auc:.4f}")

    results_df = pd.DataFrame(benchmark_rows).sort_values("OOF_PR_AUC", ascending=False)
    best_model_name = results_df.iloc[0]["Model"]
    best_oof_probs = oof_predictions[best_model_name]

    opt_threshold, max_profit = find_optimal_business_threshold(
        y_true=y.values,
        y_probs=best_oof_probs,
        loan_amounts=X["Total_Amount"].values,
    )

    print(f"\nBest Performing Model (by PR-AUC): {best_model_name}")
    print(f"Optimal Business Approval Threshold: {opt_threshold:.4f} (Est. Portfolio Net Profit: KES {max_profit:,.2f})")

    # Fit final winning pipeline on 100% of training data
    best_estimator, best_scale = candidates[best_model_name]
    final_pipeline = Pipeline(
        steps=[
            ("preprocessor", build_preprocessor(scale_numeric=best_scale)),
            ("model", best_estimator),
        ]
    )
    final_pipeline.fit(X, y)
    joblib.dump(final_pipeline, MODEL_PATH)

    # Save out-of-fold predictions & benchmark metadata for evaluation and Streamlit app
    oof_df = pd.DataFrame(oof_predictions)
    oof_df["target"] = y.values
    oof_df["Total_Amount"] = X["Total_Amount"].values
    oof_df.to_csv(MODELS_DIR / "oof_predictions.csv", index=False)

    metadata = {
        "best_model": best_model_name,
        "optimal_threshold": opt_threshold,
        "review_band_margin": REVIEW_BAND_MARGIN,
        "estimated_oof_profit_kes": max_profit,
        "baseline_default_rate": round(float(y.mean()), 5),
        "benchmark_results": results_df.to_dict(orient="records"),
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"Saved model to {MODEL_PATH} and metadata to {METADATA_PATH}")


if __name__ == "__main__":
    train_and_benchmark()

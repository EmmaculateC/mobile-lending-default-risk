"""Model evaluation, cost-sensitive threshold analysis, and SHAP explainability.

Generates three publication-grade evaluation visuals in `assets/`:
1. Side-by-side ROC and Precision-Recall curves across all benchmarked models.
2. Expected Net Portfolio Profit (KES) vs. approval probability threshold curve.
3. Global SHAP summary beeswarm plot highlighting key behavioral risk drivers.
"""

import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src.config import (
    ASSETS_DIR,
    AVG_NET_YIELD_RATE,
    LOSS_GIVEN_DEFAULT,
    METADATA_PATH,
    MODEL_PATH,
    MODELS_DIR,
    SEED,
)
from src.preprocess import load_and_prepare_data

MODEL_COLORS = {
    "Logistic Regression": "#7F8C8D",
    "Random Forest": "#2980B9",
    "LightGBM": "#1B6B63",
    "XGBoost": "#E04F5F",
}


def plot_roc_and_pr_curves(oof_df: pd.DataFrame, model_names: list[str]) -> None:
    """Plot side-by-side ROC and Precision-Recall comparison curves."""
    y_true = oof_df["target"].values
    baseline_rate = y_true.mean()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))

    for name in model_names:
        probs = oof_df[name].values
        color = MODEL_COLORS.get(name, "#333333")

        fpr, tpr, _ = roc_curve(y_true, probs)
        roc_val = roc_auc_score(y_true, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_val:.4f})", color=color, linewidth=2.2)

        prec, rec, _ = precision_recall_curve(y_true, probs)
        pr_val = average_precision_score(y_true, probs)
        axes[1].plot(rec, prec, label=f"{name} (PR-AUC = {pr_val:.4f})", color=color, linewidth=2.2)

    axes[0].plot([0, 1], [0, 1], linestyle="--", color="#AAAAAA", label="Random Guess")
    axes[0].set_title("Out-of-Fold ROC Curve Comparison", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(loc="lower right")

    axes[1].axhline(baseline_rate, linestyle="--", color="#AAAAAA", label=f"Baseline ({baseline_rate:.2%})")
    axes[1].set_title("Out-of-Fold Precision-Recall Curve (Imbalanced Focus)", fontweight="bold")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")

    plt.tight_layout()
    out_path = ASSETS_DIR / "eval_1_roc_pr_curves.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_business_profit_curve(oof_df: pd.DataFrame, best_model: str, opt_thresh: float) -> None:
    """Plot net portfolio profit (KES) and approval rate across probability cutoffs."""
    y_true = oof_df["target"].values
    probs = oof_df[best_model].values
    amounts = oof_df["Total_Amount"].values

    thresholds = np.linspace(0.05, 0.90, 171)
    profits = []
    approval_rates = []

    for t in thresholds:
        approved = probs < t
        approval_rates.append(approved.mean() * 100)
        repaid = approved & (y_true == 0)
        defaulted = approved & (y_true == 1)
        net_kes = (
            np.sum(amounts[repaid]) * AVG_NET_YIELD_RATE
            - np.sum(amounts[defaulted]) * LOSS_GIVEN_DEFAULT
        ) / 1e6  # Convert to Millions KES
        profits.append(net_kes)

    fig, ax1 = plt.subplots(figsize=(12, 5))
    ax2 = ax1.twinx()

    ax1.plot(thresholds, profits, color="#1B6B63", linewidth=2.8, label="Net Portfolio Profit (Million KES)")
    ax2.plot(thresholds, approval_rates, color="#F29F05", linestyle="--", linewidth=2.2, label="Loan Approval Rate (%)")

    opt_idx = int(np.argmin(np.abs(thresholds - opt_thresh)))
    ax1.axvline(opt_thresh, color="#E04F5F", linestyle=":", linewidth=2.2)
    ax1.scatter([opt_thresh], [profits[opt_idx]], color="#E04F5F", s=90, zorder=5)
    ax1.annotate(
        f"Optimal Cutoff: {opt_thresh:.2f}\nProfit: KES {profits[opt_idx]:.2f}M\nApproval: {approval_rates[opt_idx]:.1f}%",
        xy=(opt_thresh, profits[opt_idx]),
        xytext=(opt_thresh + 0.08, profits[opt_idx] * 0.88),
        arrowprops={"arrowstyle": "->", "color": "#E04F5F"},
        fontweight="bold",
        fontsize=9.5,
    )

    ax1.set_title(f"Cost-Sensitive Threshold Optimization ({best_model})", fontweight="bold")
    ax1.set_xlabel("Default Probability Rejection Cutoff")
    ax1.set_ylabel("Estimated Net Portfolio Profit (Million KES)", color="#1B6B63", fontweight="bold")
    ax2.set_ylabel("Application Approval Rate (%)", color="#F29F05", fontweight="bold")
    ax2.grid(False)

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower left")

    plt.tight_layout()
    out_path = ASSETS_DIR / "eval_2_profit_threshold_curve.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_global_shap_summary(pipeline, X: pd.DataFrame) -> None:
    """Compute and export global SHAP feature importance summary plot."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]

    sample_X = X.sample(n=min(2500, len(X)), random_state=SEED)
    X_trans = preprocessor.transform(sample_X)
    feature_names = [name.split("__")[-1] for name in preprocessor.get_feature_names_out()]

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_trans)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    plt.figure(figsize=(11, 7))
    shap.summary_plot(shap_values, X_trans, feature_names=feature_names, max_display=15, show=False)
    plt.title("Global SHAP Feature Impact on Default Risk", fontweight="bold", pad=14)
    plt.tight_layout()
    out_path = ASSETS_DIR / "eval_3_shap_summary.png"
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close()
    print(f"Saved {out_path}")


def evaluate() -> None:
    """Run full evaluation report and generate all diagnostic visuals."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    best_model = metadata["best_model"]
    opt_thresh = metadata["optimal_threshold"]
    model_names = [row["Model"] for row in metadata["benchmark_results"]]

    oof_df = pd.read_csv(MODELS_DIR / "oof_predictions.csv")
    y_true = oof_df["target"].values
    y_pred = (oof_df[best_model].values >= opt_thresh).astype(int)

    print(f"\n=== Classification Report ({best_model} @ Threshold = {opt_thresh:.4f}) ===")
    print(classification_report(y_true, y_pred, target_names=["Repaid (0)", "Defaulted (1)"], digits=4))

    plot_roc_and_pr_curves(oof_df, model_names)
    plot_business_profit_curve(oof_df, best_model, opt_thresh)

    X, _, _ = load_and_prepare_data()
    pipeline = joblib.load(MODEL_PATH)
    plot_global_shap_summary(pipeline, X)


if __name__ == "__main__":
    evaluate()

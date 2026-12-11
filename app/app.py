"""Interactive Streamlit Underwriting Simulator & SHAP Explainability App.

Provides a reactive, above-the-fold underwriting simulator that updates default
probabilities, underwriting decisions, and local SHAP risk drivers immediately
as inputs change, plus a batch CSV predictor exporting clean (ID, target) files.
"""

import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import (
    ASSETS_DIR,
    CATEGORICAL_FEATURES,
    METADATA_PATH,
    MODEL_PATH,
    NUMERIC_FEATURES,
)
from src.preprocess import engineer_behavioral_features

st.set_page_config(
    page_title="Mobile Micro-Lending Default Prediction & Underwriting",
    page_icon="💳",
    layout="wide",
)

@st.cache_resource
def load_artifacts():
    """Load trained XGBoost pipeline, metadata, and TreeSHAP explainer."""
    pipeline = joblib.load(MODEL_PATH)
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    explainer = shap.TreeExplainer(model)
    feature_names = [name.split("__")[-1] for name in preprocessor.get_feature_names_out()]

    return pipeline, metadata, explainer, feature_names


def render_local_shap_bar(shap_vals: np.ndarray, feature_names: list[str]) -> plt.Figure:
    """Render a compact horizontal SHAP contribution bar chart for a single borrower."""
    top_idx = np.argsort(np.abs(shap_vals))[::-1][:8][::-1]
    vals = shap_vals[top_idx]
    names = [feature_names[i] for i in top_idx]
    colors = ["#E04F5F" if v > 0 else "#1B6B63" for v in vals]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    ax.barh(names, vals, color=colors, height=0.58)
    ax.axvline(0, color="#444444", linewidth=1)
    ax.set_title("Top 8 Borrower Risk Drivers (SHAP Impact)", fontweight="bold", fontsize=11)
    ax.set_xlabel("← Lowers Default Risk   |   Increases Default Risk →", fontsize=9.5)
    plt.tight_layout()
    return fig


def evaluate_underwriting_policy(
    prob: float,
    row: pd.DataFrame,
    opt_thresh: float,
    review_margin: float,
) -> tuple[str, str]:
    """Combine behavioral ML score with debt-aware anti-loan-hopping guardrails."""
    active_loans = int(row["active_concurrent_loans"].iloc[0])
    is_new_lender = int(row["is_new_lender_for_customer"].iloc[0])
    days_since = int(row["days_since_prev_loan"].iloc[0])

    # 1. Hard Knock-Out: Loan-Hopping While Indebted
    if active_loans >= 1 and is_new_lender == 1:
        return (
            "DECLINE",
            f"Policy Knock-Out: Loan-hopping while indebted ({active_loans} active unpaid loan(s) while applying to a new lender).",
        )

    # 2. Hard Knock-Out: Rapid Re-Borrowing While Indebted
    if active_loans >= 1 and 0 <= days_since <= 7:
        return (
            "DECLINE",
            f"Policy Knock-Out: Rapid loan stacking ({days_since} day(s) since last disbursement with {active_loans} unpaid loan(s)).",
        )

    # 3. Hard Knock-Out: Multiple Concurrent Unpaid Loans
    if active_loans >= 2:
        return (
            "DECLINE",
            f"Policy Knock-Out: Excessive concurrent debt ({active_loans} active unpaid loans).",
        )

    # 4. Behavioral ML Risk Tiers (Evaluates debt-free app switchers & rapid repayers smoothly)
    if prob < opt_thresh:
        return "AUTO-APPROVE", "Debt-free behavioral profile within profitable underwriting threshold."
    if prob < opt_thresh + review_margin:
        return "MANUAL REVIEW", "Elevated borrowing velocity / app-switching risk — route for limit reduction."
    return "DECLINE", "Predicted behavioral default risk exceeds portfolio loss-given-default cutoff."


# --- Compact Header ---
st.title("💳 Mobile Micro-Lending Default Prediction & Underwriting")
st.caption(
    "Real-time behavioral credit underwriting for Kenyan digital lending "
    "(XGBoost · Customer-Grouped CV · Cost-Sensitive Thresholding · SHAP)"
)

pipeline, metadata, explainer, feature_names = load_artifacts()
opt_thresh = metadata["optimal_threshold"]
review_margin = metadata.get("review_band_margin", 0.08)

tab_sim, tab_insights = st.tabs(["🔍 Underwriting Simulator", "📊 Portfolio EDA & Benchmarks"])


# TAB 1: REACTIVE ABOVE-THE-FOLD SIMULATOR & BATCH CSV PREDICTION
with tab_sim:
    mode = st.radio(
        "Input Mode:",
        ["Single Borrower Simulation", "Batch CSV File Upload"],
        horizontal=True,
    )

    if mode == "Single Borrower Simulation":
        left_pane, right_pane = st.columns([1.15, 1], gap="large")

        with left_pane:
            in_col1, in_col2 = st.columns(2, gap="medium")

            with in_col1:
                total_amount = st.number_input(
                    "Loan Amount (KES)", min_value=500, max_value=500000, value=15000, step=500
                )
                duration = st.selectbox("Term (Days)", [7, 14, 21, 30, 60, 90], index=1)
                distinct_lenders = st.slider("Prior Lending Apps Used", 0, 5, 1)
                prior_loans = st.number_input("Prior Loans Count", min_value=0, max_value=200, value=5)
                lender_id = st.selectbox("Lender ID", ["267278", "251805", "245684", "267277"])

            with in_col2:
                interest_pct = st.slider("Interest / Fee (%)", 0.0, 40.0, 12.0, 0.5)
                loan_type = st.selectbox(
                    "Loan Product", ["Type_1", "Type_7", "Type_5", "Type_4", "Type_10"]
                )
                active_concurrent = st.slider("Active Unpaid Loans", 0, 15, 1)
                days_since_prev = st.number_input(
                    "Days Since Last Loan (-1 = 1st)", min_value=-1, max_value=365, value=3
                )
                new_lender_choice = st.selectbox("New to This Lender?", ["Yes (1)", "No (0)"])
                is_new_lender = 1 if new_lender_choice == "Yes (1)" else 0

        repay_total = total_amount * (1 + interest_pct / 100.0)
        row = pd.DataFrame([{
            "Total_Amount": total_amount,
            "Total_Amount_to_Repay": repay_total,
            "duration": duration,
            "Amount_Funded_By_Lender": total_amount,
            "Lender_portion_Funded": 100.0,
            "Lender_portion_to_be_repaid": repay_total,
            "prior_loans_count": prior_loans,
            "distinct_lenders_used_prior": distinct_lenders,
            "is_new_lender_for_customer": is_new_lender,
            "days_since_prev_loan": days_since_prev,
            "active_concurrent_loans": active_concurrent,
            "loan_amount_vs_prev_ratio": 1.15,
            "cumulative_borrowed_prior": total_amount * prior_loans,
            "effective_interest_rate": interest_pct / 100.0,
            "daily_repayment_burden": repay_total / max(duration, 1),
            "lender_repayment_margin": (repay_total - total_amount) / max(total_amount, 1.0),
            "disbursement_dayofweek": 2,
            "disbursement_day": 15,
            "disbursement_month": 9,
            "loan_type": loan_type,
            "lender_id": lender_id,
            "New_versus_Repeat": "New Loan" if prior_loans == 0 else "Repeat Loan",
        }])

        # Automatically recompute probability, decision, and SHAP chart on every input change
        with right_pane:
            prob_default = float(pipeline.predict_proba(row)[0, 1])
            decision, reason = evaluate_underwriting_policy(prob_default, row, opt_thresh, review_margin)

            m1, m2 = st.columns(2)
            m1.metric("Default Probability", f"{prob_default:.2%}")
            m2.metric("Profit-Optimal Cutoff", f"{opt_thresh:.2%}")

            if decision == "AUTO-APPROVE":
                st.success(f"✅ **AUTO-APPROVE** — {reason}")
            elif decision == "MANUAL REVIEW":
                st.warning(f"⚠️ **MANUAL REVIEW** — {reason}")
            else:
                st.error(f"❌ **DECLINE** — {reason}")


            X_trans = pipeline.named_steps["preprocessor"].transform(row)
            shap_vals = explainer.shap_values(X_trans)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
            fig = render_local_shap_bar(shap_vals[0], feature_names)
            st.pyplot(fig)
            plt.close(fig)

    else:
        uploaded_csv = st.file_uploader(
            "Upload Loan Applications CSV (Zindi Train/Test schema)",
            type=["csv"],
        )
        if uploaded_csv is not None:
            raw_batch = pd.read_csv(uploaded_csv)
            enriched_batch = engineer_behavioral_features(raw_batch)
            X_batch = enriched_batch[NUMERIC_FEATURES + CATEGORICAL_FEATURES]

            probs = pipeline.predict_proba(X_batch)[:, 1]
            knockout_mask = (
                ((X_batch["active_concurrent_loans"] >= 1) & (X_batch["is_new_lender_for_customer"] == 1))
                | ((X_batch["active_concurrent_loans"] >= 1) & (X_batch["days_since_prev_loan"].between(0, 7)))
                | (X_batch["active_concurrent_loans"] >= 2)
            )
            pred_targets = np.where((probs >= opt_thresh) | knockout_mask, 1, 0)

            id_col = raw_batch["ID"] if "ID" in raw_batch.columns else np.arange(len(raw_batch))
            submission_df = pd.DataFrame({
                "ID": id_col,
                "target": pred_targets,
            })

            c1, c2, c3 = st.columns(3)
            c1.metric("Total Applications", f"{len(submission_df):,}")
            c2.metric("Predicted Repaid (0)", f"{(submission_df['target'] == 0).sum():,}")
            c3.metric("Predicted Default (1)", f"{(submission_df['target'] == 1).sum():,}")

            st.dataframe(submission_df.head(50), use_container_width=True, hide_index=True)
            st.download_button(
                "Download Predictions CSV",
                data=submission_df.to_csv(index=False).encode("utf-8"),
                file_name="loan_default_predictions.csv",
                mime="text/csv",
            )


# TAB 2: CLEAN 2-COLUMN EDA & MODEL BENCHMARK GALLERY
with tab_insights:
    st.subheader("5-Fold Customer-Grouped Cross-Validation Benchmarks")
    bench_df = pd.DataFrame(metadata["benchmark_results"])
    st.dataframe(bench_df, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Model Evaluation & Explainability")
    col1, col2 = st.columns(2, gap="large")
    with col1:
        if (ASSETS_DIR / "eval_1_roc_pr_curves.png").exists():
            st.image(str(ASSETS_DIR / "eval_1_roc_pr_curves.png"), use_container_width=True)
        if (ASSETS_DIR / "eval_3_shap_summary.png").exists():
            st.image(str(ASSETS_DIR / "eval_3_shap_summary.png"), use_container_width=True)
    with col2:
        if (ASSETS_DIR / "eval_2_profit_threshold_curve.png").exists():
            st.image(str(ASSETS_DIR / "eval_2_profit_threshold_curve.png"), use_container_width=True)

    st.divider()
    st.subheader("Exploratory Data Analysis")
    eda_col1, eda_col2 = st.columns(2, gap="large")
    with eda_col1:
        if (ASSETS_DIR / "eda_1_target_and_amounts.png").exists():
            st.image(str(ASSETS_DIR / "eda_1_target_and_amounts.png"), use_container_width=True)
        if (ASSETS_DIR / "eda_3_product_and_lender_risk.png").exists():
            st.image(str(ASSETS_DIR / "eda_3_product_and_lender_risk.png"), use_container_width=True)
    with eda_col2:
        if (ASSETS_DIR / "eda_2_loanhopping_escalation.png").exists():
            st.image(str(ASSETS_DIR / "eda_2_loanhopping_escalation.png"), use_container_width=True)
        if (ASSETS_DIR / "eda_4_temporal_trends.png").exists():
            st.image(str(ASSETS_DIR / "eda_4_temporal_trends.png"), use_container_width=True)

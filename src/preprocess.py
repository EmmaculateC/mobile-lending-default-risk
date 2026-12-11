"""Causal behavioral feature engineering and preprocessing pipeline.

Transforms raw Kenyan digital loan records into point-of-application behavioral
risk features without temporal data leakage. Specifically models multi-app
"loan-hopping" velocity, concurrent unpaid obligations, and borrowing escalation.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    TARGET_COL,
    TRAIN_DATA_PATH,
)

def engineer_behavioral_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute point-of-application loan-hopping and financial burden features.

    Sorts records chronologically per customer so every historical feature relies
    exclusively on loans disbursed prior to the current application.

    Args:
        df: Raw DataFrame matching the Zindi African Credit Scoring schema.

    Returns:
        pd.DataFrame: Enriched DataFrame sorted in original index order.
    """
    data = df.copy()
    data["_orig_order"] = np.arange(len(data))

    data["disbursement_date"] = pd.to_datetime(data["disbursement_date"], errors="coerce")
    data["due_date"] = pd.to_datetime(data["due_date"], errors="coerce")

    # Sort chronologically within each customer to prevent temporal leakage
    data = data.sort_values(["customer_id", "disbursement_date", "_orig_order"]).reset_index(drop=True)

    # --- 1. Financial Burden & Lender Exposure Ratios ---
    safe_amount = data["Total_Amount"].replace(0, np.nan)
    safe_duration = data["duration"].clip(lower=1)

    data["effective_interest_rate"] = (
        (data["Total_Amount_to_Repay"] - data["Total_Amount"]) / safe_amount
    ).fillna(0.0)
    data["daily_repayment_burden"] = (data["Total_Amount_to_Repay"] / safe_duration).fillna(0.0)
    data["lender_repayment_margin"] = (
        (data["Lender_portion_to_be_repaid"] - data["Amount_Funded_By_Lender"])
        / data["Amount_Funded_By_Lender"].replace(0, np.nan)
    ).fillna(0.0)

    # --- 2. Calendar Origination Signals ---
    data["disbursement_dayofweek"] = data["disbursement_date"].dt.dayofweek.fillna(0).astype(int)
    data["disbursement_day"] = data["disbursement_date"].dt.day.fillna(15).astype(int)
    data["disbursement_month"] = data["disbursement_date"].dt.month.fillna(1).astype(int)

    # --- 3. Vectorized Prior-Loan Velocity & Escalation Signals ---
    grp = data.groupby("customer_id", sort=False)
    data["prior_loans_count"] = grp.cumcount()

    prev_disb = grp["disbursement_date"].shift(1)
    data["days_since_prev_loan"] = (data["disbursement_date"] - prev_disb).dt.days.fillna(-1)

    cum_amount = grp["Total_Amount"].cumsum() - data["Total_Amount"]
    data["cumulative_borrowed_prior"] = cum_amount
    prior_avg_amount = cum_amount / data["prior_loans_count"].replace(0, np.nan)
    data["loan_amount_vs_prev_ratio"] = (data["Total_Amount"] / prior_avg_amount).fillna(1.0)

    # --- 4. Multi-App Loan-Hopping & Concurrent Active Loan Tracking ---
    distinct_lenders_prior = np.zeros(len(data), dtype=np.int32)
    is_new_lender = np.ones(len(data), dtype=np.int32)
    active_concurrent = np.zeros(len(data), dtype=np.int32)

    cust_ids = data["customer_id"].values
    lender_ids = data["lender_id"].values
    disb_ns = data["disbursement_date"].values.astype("datetime64[ns]").astype(np.int64)
    due_ns = data["due_date"].values.astype("datetime64[ns]").astype(np.int64)

    curr_cust = None
    seen_lenders: set = set()
    active_due_dates: list[int] = []

    for i in range(len(data)):
        c = cust_ids[i]
        if c != curr_cust:
            curr_cust = c
            seen_lenders = set()
            active_due_dates = []

        d_time = disb_ns[i]
        # Retain only prior loans whose scheduled due_date is still in the future
        active_due_dates = [due for due in active_due_dates if due > d_time]

        distinct_lenders_prior[i] = len(seen_lenders)
        is_new_lender[i] = 0 if lender_ids[i] in seen_lenders else 1
        active_concurrent[i] = len(active_due_dates)

        seen_lenders.add(lender_ids[i])
        active_due_dates.append(due_ns[i])

    data["distinct_lenders_used_prior"] = distinct_lenders_prior
    data["is_new_lender_for_customer"] = is_new_lender
    data["active_concurrent_loans"] = active_concurrent

    # Cast lender_id to string so OneHotEncoder treats lender codes as nominal categories
    data["lender_id"] = data["lender_id"].astype(str)

    # Restore original row ordering
    data = data.sort_values("_orig_order").drop(columns=["_orig_order"]).reset_index(drop=True)
    return data

def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Construct a leak-free scikit-learn ColumnTransformer for tabular features.

    Args:
        scale_numeric: Whether to apply StandardScaler (enabled for Logistic Regression,
            optional for tree ensembles).

    Returns:
        ColumnTransformer: Preprocessing transformer ready to wrap inside a Pipeline.
    """
    num_steps: list[tuple[str, object]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))

    numeric_transformer = Pipeline(steps=num_steps)
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

def load_and_prepare_data(
    csv_path: Path = TRAIN_DATA_PATH,
) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load training CSV, engineer causal features, and return (X, y, groups).

    Args:
        csv_path: Path to the labelled Zindi Train.csv file.

    Returns:
        tuple: (Feature matrix X, binary target Series y, customer_id Series for GroupKFold)
    """
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Training dataset not found at {csv_path}. Place 'Train.csv' inside data/."
        )

    raw_df = pd.read_csv(csv_path)
    enriched_df = engineer_behavioral_features(raw_df)

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = enriched_df[feature_cols]
    y = enriched_df[TARGET_COL].astype(int)
    groups = enriched_df["customer_id"]

    return X, y, groups

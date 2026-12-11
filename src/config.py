"""Central configuration for the Mobile Lending Default Risk & Churn Scoring Engine.

Defines directory paths, cross-validation settings, domain feature schemas,
and micro-lending unit economics used for cost-sensitive decision thresholding.
"""

from pathlib import Path

# --- Directory & Artifact Paths ---
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
ASSETS_DIR = ROOT_DIR / "assets"

TRAIN_DATA_PATH = DATA_DIR / "Train.csv"
MODEL_PATH = MODELS_DIR / "credit_risk_model.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"

# --- Reproducibility & Validation ---
SEED = 42
N_SPLITS = 5
TARGET_COL = "target"
GROUP_COL = "customer_id"

# --- Raw Schema Identifiers (Excluded from direct model input to prevent ID overfitting) ---
ID_COLS = ["ID", "customer_id", "tbl_loan_id", "country_id"]
DATE_COLS = ["disbursement_date", "due_date"]

# --- Categorical & Numeric Feature Definitions ---
CATEGORICAL_FEATURES = [
    "loan_type",
    "lender_id",
    "New_versus_Repeat",
]

NUMERIC_FEATURES = [
    # Raw origination & lender-exposure fields
    "Total_Amount",
    "Total_Amount_to_Repay",
    "duration",
    "Amount_Funded_By_Lender",
    "Lender_portion_Funded",
    "Lender_portion_to_be_repaid",
    # Engineered loan-hopping & behavioral velocity signals
    "prior_loans_count",
    "distinct_lenders_used_prior",
    "is_new_lender_for_customer",
    "days_since_prev_loan",
    "active_concurrent_loans",
    "loan_amount_vs_prev_ratio",
    "cumulative_borrowed_prior",
    # Engineered repayment burden & unit-economics ratios
    "effective_interest_rate",
    "daily_repayment_burden",
    "lender_repayment_margin",
    # Calendar origination features
    "disbursement_dayofweek",
    "disbursement_day",
    "disbursement_month",
]

# --- Micro-Lending Unit Economics (for Cost-Sensitive Threshold Optimization) ---
# Typical short-term digital loan yield (~15% net interest/fee) vs. ~85% Loss Given Default (LGD)
AVG_NET_YIELD_RATE = 0.15
LOSS_GIVEN_DEFAULT = 0.85

# Risk tier cutoffs around the optimal business threshold
REVIEW_BAND_MARGIN = 0.08

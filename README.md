# Mobile Micro-Lending Default Prediction & Underwriting

A real-time behavioral credit scoring system that intercepts high-risk "loan-hopping" borrowers across Kenyan digital micro-lending platforms.

![App Preview](assets/app_preview.png)

## 1. Problem Statement
Digital micro-lenders in Kenya experience high Non-Performing Loan (NPL) rates. This default risk stems largely from loan-hopping, a behavior where borrowers cycle through multiple independent mobile lending apps, default on one platform, and immediately apply to the next.
Traditional Credit Reference Bureau (CRB) reporting suffers from synchronization delays that prevent lenders from seeing recent debt across competing apps. To stop high-risk borrowers before disbursing funds, digital lenders need automated, real-time risk models that evaluate application velocity, repayment history, and borrowing intensity at the point of application.

---

## 2. Exploratory Data Analysis (Kenyan Loan Portfolio)
An analysis of **68,654 Kenyan micro-loans across** 6,540 unique borrowers reveals a **1.83% NPL default rate**. Default risk escalates sharply when borrowers stack concurrent unpaid loans or cycle across multiple lending platforms.

| Class Imbalance & Principal Distribution | Loan-Hopping & Concurrent Stacking |
| :---: | :---: |
| ![Target and Amounts](assets/eda_1_target_and_amounts.png) | ![Loan Hopping Escalation](assets/eda_2_loanhopping_escalation.png) |

| Product & Lender Default Comparison | Monthly Origination Volume vs. NPL Rate |
| :---: | :---: |
| ![Product and Lender Risk](assets/eda_3_product_and_lender_risk.png) | ![Temporal Trends](assets/eda_4_temporal_trends.png) |

---

## 3. Model Benchmarking & Evaluation Visuals
I benchmarked four classifiers using **5-fold customer-grouped cross-validation (StratifiedGroupKFold)** to prevent repeat-borrower data leakage. **XGBoost** achieved the highest Precision-Recall Area Under the Curve (PR-AUC) at (`0.9084`) and the highest Receiver Operating Characteristic Area Under the Curve (ROC-AUC) at (`0.9946`). At the profit-optimal rejection cutoff (0.0650), XGBoost captures **95.31%** of defaulters.

| ROC & Precision-Recall Curves | Cost-Sensitive Profit & Approval Curve |
| :---: | :---: |
| ![ROC and PR Curves](assets/eval_1_roc_pr_curves.png) | ![Profit Threshold Curve](assets/eval_2_profit_threshold_curve.png) |

### Global SHAP Behavioral Risk Drivers
![Global SHAP Summary](assets/eval_3_shap_summary.png)

---

## 4. Directory Setup & File Placement
Create the root directory `mobile-lending-default-risk/` and organize source modules, data inputs, model artifacts, and visual outputs as follows:

```text
mobile-lending-default-risk/
├── app/
│   └── app.py                          # Reactive Streamlit underwriting simulator & batch predictor
├── assets/
│   ├── app_preview.png                 # Live Streamlit underwriting interface screenshot
│   ├── eda_1_target_and_amounts.png    # Class imbalance donut & log-scale loan distribution
│   ├── eda_2_loanhopping_escalation.png# Multi-lender hopping & concurrent loan stacking curves
│   ├── eda_3_product_and_lender_risk.png# Product type & lender default comparison
│   ├── eda_4_temporal_trends.png       # Monthly origination volume vs. default rate trend
│   ├── eval_1_roc_pr_curves.png        # 5-fold out-of-fold ROC & Precision-Recall curves
│   ├── eval_2_profit_threshold_curve.png# Cost-sensitive net portfolio profit optimization curve
│   └── eval_3_shap_summary.png         # Global TreeSHAP feature importance summary
├── data/
│   └── Train.csv                       # Labelled Zindi Kenyan loan dataset (68,654 records; git-ignored)
├── models/
│   ├── credit_risk_model.joblib        # Serialized winning scikit-learn + XGBoost Pipeline
│   ├── model_metadata.json             # Benchmark metrics, optimal cutoff, and policy parameters
│   └── oof_predictions.csv             # Out-of-fold validation probabilities (git-ignored)
├── src/
│   ├── __init__.py
│   ├── config.py                       # File paths, feature schemas, CV settings & unit economics
│   ├── preprocess.py                   # Causal chronological feature engineering & ColumnTransformer
│   ├── eda.py                          # Exploratory data analysis & visual chart generator
│   ├── train.py                        # StratifiedGroupKFold benchmarking & threshold optimizer
│   └── evaluate.py                     # Classification report, diagnostic plots & SHAP explainer
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 5. Environment Setup
This project requires Python **3.11** and runs inside a standard virtual environment. The dependencies in `requirements.txt` support both local execution and deployment on Streamlit Community Cloud.

1. **Create and activate the virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```
2. **Install pinned dependencies:**
   ```bash
   pip install --upgrade pip
   pip install -r requirements.txt
   ```
3. **Place raw dataset:** Save the 16-column Zindi `Train.csv` file inside `data/Train.csv`.

---

## 6. Execution Order
Run all modules from the project root directory in the following sequence:

1. **Exploratory Data Analysis (`python -m src.eda`):** Parses raw dates, computes causal borrower history, and saves four EDA charts to `assets/`.
2. **Model Training & Threshold Optimization (`python -m src.train`):** Runs 5-fold customer-grouped cross-validation (`StratifiedGroupKFold`) across Logistic Regression, Random Forest, LightGBM, and XGBoost, selects the top model by PR-AUC, computes the profit-optimal probability cutoff, and saves `models/credit_risk_model.joblib` and `models/model_metadata.json`.
3. **Evaluation & SHAP Explainability (`python -m src.evaluate`):** Prints the classification report at the optimal cutoff and generates ROC/PR curves, the profit-threshold optimization curve, and the global SHAP summary plot in `assets/`.
4. **Interactive Web Application (`streamlit run app/app.py`):** Launches the live underwriting simulator combining monotonic XGBoost risk scores with debt-aware anti-loan-hopping knock-out rules and batch CSV prediction.

---

## 7. Feature Definitions
To prevent data leakage, the pipeline computes all temporal features chronologically per `customer_id`, using only loans disbursed before the current application.

* **Origination & Product Features:**
  * `Total_Amount`: Principal amount requested and disbursed in Kenya Shillings (KES).
  * `duration`: Scheduled repayment window in days.
  * `loan_type`: Categorical micro-loan product tier (`Type_1` through `Type_10`).
  * `New_versus_Repeat`: Borrower status indicator (`New Loan` vs. `Repeat Loan`).
* **Engineered Loan-Hopping & Velocity Signals:**
  * `prior_loans_count`: Cumulative count of earlier loans taken by the borrower prior to the current disbursement date.
  * `distinct_lenders_used_prior`: Count of unique lending platforms (`lender_id`) used by the borrower prior to the current application.
  * `is_new_lender_for_customer`: Binary flag (`1` if applying to a lending platform not previously used by the borrower, else `0`).
  * `active_concurrent_loans`: Count of prior loans whose scheduled `due_date` extends past the current `disbursement_date` (unpaid concurrent debt).
  * `days_since_prev_loan`: Elapsed days between the previous loan disbursement and the current application (`-1` for first-time borrowers).
  * `loan_amount_vs_prev_ratio`: Ratio of current `Total_Amount` to the borrower's historical mean principal (`1.0` for first-time borrowers).
  * `cumulative_borrowed_prior`: Total historical principal disbursed to the borrower prior to the current application.
* **Repayment Burden & Calendar Features:**
  * `daily_repayment_burden`: Total repayment obligation divided by loan duration (`KES/day`).
  * `disbursement_dayofweek`, `disbursement_day`, `disbursement_month`: Calendar features extracted from `disbursement_date`.

---

## 8. Hardware Specifications & Expected Runtime
All training, cross-validation, and SHAP computations execute efficiently on standard CPU hardware without requiring a dedicated GPU.

* **Reference Local Hardware:** Windows 11 laptop with Intel Core i7 CPU, 16 GB RAM, and NVIDIA Quadro T1000 GPU (CPU execution used for tabular ensembles).
* **Expected Module Runtimes (68,654 records):**
  * `src/eda.py`: **~10–15 seconds** (feature engineering + rendering 4 high-DPI PNG charts).
  * `src/train.py`: **~35–50 seconds** (5-fold `StratifiedGroupKFold` across 4 models + threshold grid search + final fit).
  * `src/evaluate.py`: **~15–20 seconds** (ROC/PR curves, profit curve, and TreeSHAP summary on 2,500 samples).
  * `app/app.py`: **< 2 seconds** startup; **< 50 ms** per single-applicant inference and local SHAP explanation.

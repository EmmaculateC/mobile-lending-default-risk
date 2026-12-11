"""Exploratory Data Analysis (EDA) and visualization suite for Kenyan micro-lending data.

Generates publication-grade, varied visual charts saved to `assets/` uncovering
class imbalance, multi-lender loan-hopping risk escalation, lender/product
default disparities, and temporal borrowing dynamics.
"""

from os import name

import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import ASSETS_DIR, TARGET_COL, TRAIN_DATA_PATH
from src.preprocess import engineer_behavioral_features

# Cohesive executive color palette (Teal/Emerald for healthy, Coral/Crimson for default)
PALETTE = {
    "repaid": "#1B6B4E",
    "default": "#E04F5F",
    "amber": "#F29F05",
    "slate": "#2C3E50",
    "teal_light": "#4DB6AC",
    "bg": "#FAFAFA",
}

def _apply_clean_style() -> None:
    """Configure consistent typography, gridlines, and spine styling across figures."""
    sns.set_theme(style="whitegrid", font_scale=1.05)
    plt.rcParams.update({
        "axes.facecolor": PALETTE["bg"],
        "figure.facecolor": "white",
        "axes.edgecolor": "#CCCCCC",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "grid.alpha": 0.4,
    })

def plot_target_imbalance_and_amounts(df: pd.DataFrame) -> None:
    """1. Donut Chart + Violin/Box Distribution: Class Imbalance & Loan Size by Outcome."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left: Donut chart of Repaid vs Defaulted
    counts = df[TARGET_COL].value_counts().sort_index()
    labels = [f"Repaid (0)\n{counts[0]:,} loans", f"Defaulted (1)\n{counts[1]:,} loans"]
    colors = [PALETTE["repaid"], PALETTE["default"]]

    wedges, texts, autotexts = axes[0].pie(
        counts,
        labels=labels,
        autopct="%1.2f%%",
        startangle=140,
        colors=colors,
        pctdistance=0.78,
        explode=(0, 0.08),
        wedgeprops={"width": 0.42, "edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10.5, "fontweight": "bold"},
    )
    for autotext in autotexts:
        autotext.set_color("white")
        autotext.set_fontsize(10)
    axes[0].set_title("Portfolio Class Imbalance (1.83% NPL Rate)", pad=12)

    # Right: Log-scale Boxen/Box comparison of Loan Principal by Repayment Status
    plot_df = df.copy()
    plot_df["Outcome"] = plot_df[TARGET_COL].map({0: "Repaid (0)", 1: "Defaulted (1)"})
    sns.boxenplot(
        data=plot_df,
        x="Outcome",
        y="Total_Amount",
        hue="Outcome",
        palette={"Repaid (0)": PALETTE["repaid"], "Defaulted (1)": PALETTE["default"]},
        legend=False,
        ax=axes[1],
    )
    axes[1].set_yscale("log")
    axes[1].yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    axes[1].set_title("Disbursed Loan Amount Distribution (Log Scale)", pad=12)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("Total Amount Disbursed (KES, Log Scale)")

    plt.tight_layout()
    out_path = ASSETS_DIR / "eda_1_target_and_amounts.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")

def plot_loanhopping_escalation(df: pd.DataFrame) -> None:
    """2. Grouped Bar + Line Escalation: Multi-Lender Hopping & Concurrent Loan Stacking."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Default rate by number of distinct lenders used prior (Loan-Hopping)
    hop_stats = (
        df.groupby("distinct_lenders_used_prior", as_index=False)
        .agg(default_rate=(TARGET_COL, "mean"), count=(TARGET_COL, "size"))
    )
    hop_stats["default_pct"] = hop_stats["default_rate"] * 100

    bars = sns.barplot(
        data=hop_stats,
        x="distinct_lenders_used_prior",
        y="default_pct",
        hue="distinct_lenders_used_prior",
        palette=["#2A9D8F", "#E9C46A", "#F4A261", "#E76F51"][: len(hop_stats)],
        legend=False,
        ax=axes[0],
    )
    for bar, (_, row) in zip(bars.patches, hop_stats.iterrows()):
        axes[0].annotate(
            f"{row['default_pct']:.2f}%\n(n={row['count']:,})",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    axes[0].set_ylim(0, hop_stats["default_pct"].max() * 1.28)
    axes[0].set_title("Loan-Hopping Effect: Default Rate by Prior Lenders Used", pad=12)
    axes[0].set_xlabel("Distinct Lending Apps Used Prior to Current Loan")
    axes[0].set_ylabel("Default Rate (%)")

    # Right: Default rate escalation by active concurrent unpaid loans (0, 1, 2, 3, 4+)
    stack_df = df.copy()
    stack_df["concurrent_bucket"] = stack_df["active_concurrent_loans"].clip(upper=4).map({
        0: "0 Active",
        1: "1 Active",
        2: "2 Active",
        3: "3 Active",
        4: "4+ Active",
    })
    order = ["0 Active", "1 Active", "2 Active", "3 Active", "4+ Active"]
    stack_stats = (
        stack_df.groupby("concurrent_bucket", as_index=False)
        .agg(default_rate=(TARGET_COL, "mean"), count=(TARGET_COL, "size"))
    )
    stack_stats["concurrent_bucket"] = pd.Categorical(
        stack_stats["concurrent_bucket"], categories=order, ordered=True
    )
    stack_stats = stack_stats.sort_values("concurrent_bucket")
    stack_stats["default_pct"] = stack_stats["default_rate"] * 100

    axes[1].plot(
        stack_stats["concurrent_bucket"],
        stack_stats["default_pct"],
        marker="o",
        markersize=9,
        linewidth=2.8,
        color=PALETTE["default"],
    )
    axes[1].fill_between(
        range(len(stack_stats)),
        stack_stats["default_pct"],
        color=PALETTE["default"],
        alpha=0.14,
    )
    for idx, (_, row) in enumerate(stack_stats.iterrows()):
        axes[1].annotate(
            f"{row['default_pct']:.2f}%\n(n={row['count']:,})",
            (idx, row["default_pct"]),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            fontweight="bold",
        )
    axes[1].set_ylim(0, stack_stats["default_pct"].max() * 1.32)
    axes[1].set_title("Loan Stacking Effect: Default Rate by Concurrent Active Loans", pad=12)
    axes[1].set_xlabel("Concurrent Unpaid Loans at Time of Application")
    axes[1].set_ylabel("Default Rate (%)")

    plt.tight_layout()
    out_path = ASSETS_DIR / "eda_2_loanhopping_escalation.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")

def plot_product_and_lender_risk(df: pd.DataFrame) -> None:
    """3. Horizontal Lollipop & Grouped Risk Charts: Loan Types & Lenders."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))

    # Left: Top Loan Types by Volume & Default Rate (Horizontal Lollipop Chart)
    lt_stats = (
        df.groupby("loan_type", as_index=False)
        .agg(default_rate=(TARGET_COL, "mean"), count=(TARGET_COL, "size"))
        .sort_values("default_rate", ascending=True)
    )
    lt_stats["default_pct"] = lt_stats["default_rate"] * 100

    axes[0].hlines(
        y=lt_stats["loan_type"],
        xmin=0,
        xmax=lt_stats["default_pct"],
        color=PALETTE["slate"],
        linewidth=2.2,
    )
    axes[0].scatter(
        lt_stats["default_pct"],
        lt_stats["loan_type"],
        color=PALETTE["default"],
        s=95,
        zorder=3,
    )
    for _, row in lt_stats.iterrows():
        axes[0].annotate(
            f" {row['default_pct']:.2f}% (n={row['count']:,})",
            (row["default_pct"], row["loan_type"]),
            va="center",
            fontsize=9,
            fontweight="bold",
        )
    axes[0].set_xlim(0, lt_stats["default_pct"].max() * 1.38)
    axes[0].set_title("Default Rate by Loan Product Type", pad=12)
    axes[0].set_xlabel("Default Rate (%)")
    axes[0].set_ylabel("")

    # Right: New vs. Repeat Borrowers Across Lenders (Grouped Bar)
    nr_stats = (
        df.groupby(["lender_id", "New_versus_Repeat"], as_index=False)
        .agg(default_rate=(TARGET_COL, "mean"), count=(TARGET_COL, "size"))
    )
    nr_stats["default_pct"] = nr_stats["default_rate"] * 100

    sns.barplot(
        data=nr_stats,
        x="lender_id",
        y="default_pct",
        hue="New_versus_Repeat",
        palette={"New Loan": PALETTE["amber"], "Repeat Loan": PALETTE["repaid"]},
        ax=axes[1],
    )
    axes[1].set_title("Default Rate Across Lenders: New vs. Repeat Borrowers", pad=12)
    axes[1].set_xlabel("Lender ID")
    axes[1].set_ylabel("Default Rate (%)")
    axes[1].legend(title="Borrower Status")

    plt.tight_layout()
    out_path = ASSETS_DIR / "eda_3_product_and_lender_risk.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")

def plot_temporal_trends(df: pd.DataFrame) -> None:
    """4. Dual-Axis Time Series: Monthly Disbursement Volume vs. NPL Default Rate."""
    temp = df.copy()
    temp["disbursement_date"] = pd.to_datetime(temp["disbursement_date"], errors="coerce")
    temp["year_month"] = temp["disbursement_date"].dt.to_period("M").astype(str)

    monthly = (
        temp.groupby("year_month", as_index=False)
        .agg(loan_count=(TARGET_COL, "size"), default_rate=(TARGET_COL, "mean"))
        .sort_values("year_month")
    )
    monthly["default_pct"] = monthly["default_rate"] * 100

    fig, ax1 = plt.subplots(figsize=(13, 4.8))
    ax2 = ax1.twinx()

    ax1.bar(
        monthly["year_month"],
        monthly["loan_count"],
        color=PALETTE["teal_light"],
        alpha=0.55,
        label="Monthly Loan Volume",
    )
    ax2.plot(
        monthly["year_month"],
        monthly["default_pct"],
        color=PALETTE["default"],
        marker="s",
        linewidth=2.5,
        label="Monthly Default Rate (%)",
    )

    ax1.set_title("Monthly Loan Origination Volume vs. Default Rate Over Time", pad=12)
    ax1.set_xlabel("Disbursement Month")
    ax1.set_ylabel("Number of Loans Disbursed", color=PALETTE["repaid"], fontweight="bold")
    ax2.set_ylabel("Default Rate (%)", color=PALETTE["default"], fontweight="bold")
    ax1.tick_params(axis="x", rotation=45)
    ax2.grid(False)
    # Combine legends from both axes
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)
    plt.tight_layout()
    out_path = ASSETS_DIR / "eda_4_temporal_trends.png"
    plt.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"Saved {out_path}")

def run_eda() -> None:
    """Execute full EDA pipeline and export all 4 visual reports to assets/."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    _apply_clean_style()
    raw_df = pd.read_csv(TRAIN_DATA_PATH)
    df = engineer_behavioral_features(raw_df)
    plot_target_imbalance_and_amounts(df)
    plot_loanhopping_escalation(df)
    plot_product_and_lender_risk(df)
    plot_temporal_trends(df)
    print("\nAll 4 EDA visual charts generated successfully in assets/.")

if __name__ == "__main__":
    run_eda()


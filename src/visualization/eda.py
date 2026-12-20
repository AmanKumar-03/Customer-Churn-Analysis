import logging
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from src.config import PROCESSED_DATA_DIR, EDA_REPORT_DIR, TARGET_COLUMN, ID_COLUMN

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

DATA_PATH = PROCESSED_DATA_DIR / "cleaned_data.csv"


def save_plot(name):
    """Tidy, save, and close the current figure."""
    plt.tight_layout()
    plt.savefig(EDA_REPORT_DIR / name, dpi=300)
    plt.close()


def load_data():
    """Load the cleaned customer churn dataset."""
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Cleaned dataset not found: {DATA_PATH}. Run preprocessing first.")
    df = pd.read_csv(DATA_PATH)
    logger.info("Dataset loaded: %s", df.shape)
    return df


def analyze_churn_distribution(df):
    """Analyze and visualize the target distribution."""
    counts = df[TARGET_COLUMN].value_counts()
    churn_rate = (df[TARGET_COLUMN] == "Yes").mean() * 100

    plt.figure(figsize=(8, 5))
    sns.countplot(data=df, x=TARGET_COLUMN, hue=TARGET_COLUMN, legend=False)
    plt.title("Customer Churn Distribution")
    plt.xlabel("Churn")
    plt.ylabel("Number of Customers")
    save_plot("churn_distribution.png")

    logger.info("Churn rate: %.2f%%", churn_rate)
    return counts, churn_rate


def analyze_numerical_features(df):
    """Analyze numerical customer features."""
    cols = df.select_dtypes(include=["number"]).columns
    if cols.empty:
        logger.warning("No numerical columns found.")
        return
    for col in cols:
        plt.figure(figsize=(8, 5))
        sns.histplot(data=df, x=col, hue=TARGET_COLUMN, kde=True,
                     element="step", stat="density", common_norm=False)
        plt.title(f"{col} Distribution by Churn")
        save_plot(f"{col}_distribution.png")


def analyze_categorical_features(df):
    """Compare churn rates across categorical features."""
    cols = [c for c in df.select_dtypes(include=["object"]).columns
            if c not in (ID_COLUMN, TARGET_COLUMN)]
    insights = []
    for col in cols:
        rates = (df.groupby(col, observed=True)[TARGET_COLUMN]
                 .apply(lambda v: (v == "Yes").mean() * 100)
                 .sort_values(ascending=False))
        insights += [{"Feature": col, "Category": cat, "Churn_Rate_Percent": round(r, 2)}
                     for cat, r in rates.items()]

        plt.figure(figsize=(10, 5))
        sns.barplot(x=rates.values, y=rates.index)
        plt.title(f"Churn Rate by {col}")
        plt.xlabel("Churn Rate (%)")
        plt.ylabel(col)
        save_plot(f"{col}_churn_rate.png")

    insights_df = pd.DataFrame(insights)
    insights_df.to_csv(EDA_REPORT_DIR / "categorical_churn_insights.csv", index=False)
    return insights_df


def analyze_correlations(df):
    """Generate a numerical correlation heatmap."""
    corr = df.select_dtypes(include=["number"]).corr()
    plt.figure(figsize=(10, 7))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", linewidths=0.5)
    plt.title("Numerical Feature Correlation")
    save_plot("correlation_heatmap.png")
    return corr


def run_eda():
    """Execute the complete exploratory data analysis."""
    EDA_REPORT_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Starting exploratory data analysis...")

    df = load_data()
    counts, churn_rate = analyze_churn_distribution(df)
    analyze_numerical_features(df)
    insights = analyze_categorical_features(df)
    correlation = analyze_correlations(df)

    summary = {
        "Total_Customers": len(df),
        "Total_Features": len(df.columns),
        "Churned_Customers": int(counts.get("Yes", 0)),
        "Retained_Customers": int(counts.get("No", 0)),
        "Churn_Rate_Percent": round(churn_rate, 2),
        "Missing_Values": int(df.isna().sum().sum()),
        "Duplicate_Customer_IDs": int(df[ID_COLUMN].duplicated().sum()),
    }
    pd.DataFrame([summary]).to_csv(EDA_REPORT_DIR / "dataset_summary.csv", index=False)

    logger.info("EDA completed successfully.")
    logger.info("Reports saved in: %s", EDA_REPORT_DIR)

    print("\n===== DATASET SUMMARY =====")
    for k, v in summary.items():
        print(f"{k}: {v}")

    print("\n===== HIGHEST CORRELATIONS WITH CHURN-RELATED NUMERIC FEATURES =====")
    print(correlation.round(3))

    print("\n===== CATEGORICAL CHURN INSIGHTS =====")
    print(insights.sort_values("Churn_Rate_Percent", ascending=False).head(15).to_string(index=False))


if __name__ == "__main__":
    run_eda()
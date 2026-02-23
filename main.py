# main.py

from src.train import train_and_evaluate_all
from src.data_preprocessing import load_data
from src.visualization import (
    plot_target_distribution,
    plot_numeric_distributions,
    plot_salary_vs_enrollment,
    plot_correlation_heatmap,
)

from mlflow.tracking import MlflowClient

client = MlflowClient()
experiments = client.search_experiments()

print("\nAvailable MLflow Experiments:")
for exp in experiments:
    print("-", exp.name)

if __name__ == "__main__":

    DATA_PATH = "data/employee_data.csv"

    # Load data for EDA
    df = load_data(DATA_PATH)

    # ===== EDA =====
    plot_target_distribution(df)
    plot_numeric_distributions(df, ["age", "salary", "tenure_years"])
    plot_salary_vs_enrollment(df)
    plot_correlation_heatmap(df)

    # ===== Model Training & Comparison =====
    results = train_and_evaluate_all(DATA_PATH)

    print("\nModel Comparison Results:")
    print(results)

import os
import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
from pathlib import Path

from sklearn.pipeline import Pipeline
from sklearn.model_selection import RandomizedSearchCV

from src.data_preprocessing import (
    load_data,
    split_features_target,
    build_preprocessor,
    train_test_data,
)

from src.models import get_models
from src.evaluate import evaluate_model
from src.visualization import (
    plot_confusion_matrix,
    plot_roc_curve,
    plot_model_comparison,
    plot_combined_roc,
)

# Absolute path to project root
PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Absolute path to mlflow.db
DB_PATH = PROJECT_ROOT / "mlflow.db"

# Force MLflow to use this exact DB
mlflow.set_tracking_uri(f"sqlite:///{DB_PATH.as_posix()}")

print("Tracking URI:", mlflow.get_tracking_uri())
def train_and_evaluate_all(data_path: str):

    # ==============================
    # Load Data
    # ==============================
    df = load_data(data_path)
    X, y = split_features_target(df)

    numerical_features = ["age", "salary", "tenure_years"]
    categorical_features = [
        "gender",
        "marital_status",
        "employment_type",
        "region",
        "has_dependents",
    ]

    preprocessor = build_preprocessor(
        numerical_features,
        categorical_features,
    )

    X_train, X_test, y_train, y_test = train_test_data(X, y)

    models = get_models()

    results = []
    trained_models = {}

    # Set MLflow experiment
    mlflow.set_experiment("Insurance Enrollment Model Comparison")

    # ==============================
    # Model Loop
    # ==============================
    for model_name, model in models.items():

        with mlflow.start_run(run_name=model_name):

            print(f"\nTraining {model_name}...")

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("classifier", model),
                ]
            )

            # --------------------------------------
            # Hyperparameter Tuning for XGBoost
            # --------------------------------------
            if model_name == "XGBoost":

                param_grid = {
                    "classifier__n_estimators": [100, 200, 300],
                    "classifier__max_depth": [3, 5, 7],
                    "classifier__learning_rate": [0.01, 0.05, 0.1],
                }

                search = RandomizedSearchCV(
                    pipeline,
                    param_distributions=param_grid,
                    n_iter=5,
                    cv=3,
                    scoring="roc_auc",
                    random_state=42,
                    n_jobs=-1,
                )

                search.fit(X_train, y_train)

                # Log best hyperparameters
                mlflow.log_params(search.best_params_)

                # Log cross-validation performance
                mlflow.log_metric("best_cv_auc", search.best_score_)

                pipeline = search.best_estimator_

            else:
                pipeline.fit(X_train, y_train)

                # Log base model parameters
                mlflow.log_params(model.get_params())

            # --------------------------------------
            # Final Test Evaluation
            # --------------------------------------
            metrics = evaluate_model(pipeline, X_test, y_test)

            # Log test metrics
            mlflow.log_metrics(metrics)

            # Log model artifact
            mlflow.sklearn.log_model(pipeline, artifact_path="model")

            # Save locally
            os.makedirs("models", exist_ok=True)
            joblib.dump(pipeline, f"models/{model_name}.pkl")

            # Store for combined visualizations
            trained_models[model_name] = pipeline

            metrics["model"] = model_name
            results.append(metrics)

            # Generate individual plots
            plot_confusion_matrix(pipeline, X_test, y_test, model_name)
            plot_roc_curve(pipeline, X_test, y_test, model_name)

    # ==============================
    # Save Comparison Results
    # ==============================
    results_df = pd.DataFrame(results)

    os.makedirs("outputs", exist_ok=True)
    results_df.to_csv("outputs/model_comparison.csv", index=False)

    # Combined visualizations
    plot_model_comparison(results_df)
    plot_combined_roc(trained_models, X_test, y_test)

    return results_df
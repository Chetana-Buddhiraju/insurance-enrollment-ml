import os
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_curve, auc


def ensure_output_dir():
    os.makedirs("outputs/figures", exist_ok=True)


# ==========================
# --------- EDA ------------
# ==========================

def plot_target_distribution(df):
    ensure_output_dir()
    plt.figure()
    sns.countplot(x="enrolled", data=df)
    plt.title("Target Distribution")
    plt.savefig("outputs/figures/target_distribution.png")
    plt.close()


def plot_numeric_distributions(df, numeric_cols):
    ensure_output_dir()
    for col in numeric_cols:
        plt.figure()
        sns.histplot(df[col], kde=True)
        plt.title(f"Distribution of {col}")
        plt.savefig(f"outputs/figures/{col}_distribution.png")
        plt.close()


def plot_salary_vs_enrollment(df):
    ensure_output_dir()
    plt.figure()
    sns.boxplot(x="enrolled", y="salary", data=df)
    plt.title("Salary vs Enrollment")
    plt.savefig("outputs/figures/salary_vs_enrollment.png")
    plt.close()


def plot_correlation_heatmap(df):
    ensure_output_dir()
    plt.figure()
    corr = df.select_dtypes(include=["int64", "float64"]).corr()
    sns.heatmap(corr, annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.savefig("outputs/figures/correlation_heatmap.png")
    plt.close()


# ==========================
# ------ EVALUATION --------
# ==========================

def plot_confusion_matrix(model, X_test, y_test, model_name):
    ensure_output_dir()
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)

    plt.figure()
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(f"outputs/figures/{model_name}_confusion_matrix.png")
    plt.close()


def plot_roc_curve(model, X_test, y_test, model_name):
    ensure_output_dir()
    y_prob = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure()
    plt.plot(fpr, tpr, label=f"{model_name} (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title(f"{model_name} - ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.savefig(f"outputs/figures/{model_name}_roc_curve.png")
    plt.close()

def plot_model_comparison(results_df):
    ensure_output_dir()

    metrics = ["accuracy", "f1_score", "roc_auc"]

    plt.figure(figsize=(8, 6))

    for metric in metrics:
        plt.plot(results_df["model"], results_df[metric], marker="o", label=metric)

    plt.title("Model Performance Comparison")
    plt.ylabel("Score")
    plt.ylim(0.85, 1.01)
    plt.legend()
    plt.xticks(rotation=20)
    plt.tight_layout()
    plt.savefig("outputs/figures/model_comparison.png")
    plt.close()

def plot_combined_roc(models_dict, X_test, y_test):
    ensure_output_dir()

    plt.figure()

    for model_name, model in models_dict.items():
        y_prob = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, label=f"{model_name} (AUC={roc_auc:.3f})")

    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.title("Combined ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/figures/combined_roc_curve.png")
    plt.close()
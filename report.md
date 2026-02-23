# Insurance Enrollment Prediction – Technical Report

## 1. Problem Overview

The objective of this project was to build a machine learning pipeline to predict whether an employee will enroll in a voluntary insurance product based on demographic and employment-related features.

The dataset consists of ~10,000 synthetic employee records containing structured census-style attributes such as:

- Age
- Gender
- Marital status
- Salary
- Employment type
- Region
- Dependents
- Tenure
- Target variable: `enrolled` (1 = enrolled, 0 = not enrolled)

The goal was to design a clean, modular, and production-ready ML workflow covering:

- Data preprocessing
- Model training and comparison
- Evaluation and visualization
- Experiment tracking
- Deployment via REST API

---

## 2. Project Architecture

The repository was structured in a modular way to separate concerns:
```
insurance-enrollment-ml/
│
├── data/
│   └── employee_data.csv
│
├── models/
│
├── outputs/
│   ├── figures/
│   └── model_comparison.csv
│
├── src/
│   ├── data_preprocessing.py
│   ├── models.py
│   ├── train.py
│   ├── evaluate.py
│   ├── visualization.py
│   └── app.py
│
├── main.py
├── requirements.txt
├── report.md
├── README.md
└── .gitignore
```

Key design decisions:
- Keep preprocessing separate from training
- Use `Pipeline` and `ColumnTransformer` for reproducibility
- Isolate evaluation logic
- Maintain experiment tracking independently (MLflow)
- Separate API layer from training logic

---

## 3. Data Processing

### 3.1 Feature Handling

The dataset contains both numerical and categorical features.

Numerical:
- age
- salary
- tenure_years

Categorical:
- gender
- marital_status
- employment_type
- region
- has_dependents

Processing steps:
- Numerical features → StandardScaler
- Categorical features → OneHotEncoder
- Combined using ColumnTransformer
- Integrated into sklearn Pipeline

This ensures:
- No data leakage
- Consistent preprocessing at training and inference
- Reproducibility

---

## 4. Model Development

Three models were compared:

1. Logistic Regression (baseline linear model)
2. Random Forest (bagging-based ensemble)
3. XGBoost (boosting-based ensemble)

### 4.1 Rationale

- Logistic Regression → baseline interpretability
- Random Forest → handles nonlinear interactions
- XGBoost → high-performance gradient boosting

XGBoost was additionally tuned using RandomizedSearchCV with 3-fold cross-validation.

---

## 5. Model Evaluation

Metrics used:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

Results:

| Model | Accuracy | F1 | ROC-AUC |
|--------|----------|------|----------|
| Logistic Regression | ~0.89 | ~0.91 | ~0.97 |
| Random Forest | 1.00 | 1.00 | 1.00 |
| XGBoost | ~0.999 | ~0.999 | ~1.00 |

### 5.1 Interpretation

Tree-based models achieved near-perfect performance.

After investigating:
- No data leakage was detected.
- Cross-validation AUC closely matched test AUC.
- The dataset appears highly separable (synthetic dataset with strong signal).

Logistic regression performed slightly worse due to linear decision boundary limitations.

---

## 6. Visualizations

Generated visualizations include:
- Confusion matrices
- ROC curves (individual and combined)
- Model comparison charts
- EDA plots

These were saved in the `outputs/` directory to support interpretability and transparency.

---

## 7. Experiment Tracking (MLflow)

MLflow was integrated to:

- Log hyperparameters
- Log cross-validation scores
- Log final evaluation metrics
- Store trained model artifacts
- Compare experiment runs

Each model training session was wrapped in:

```python
with mlflow.start_run():
```

## 8. Deployment (FastAPI)

A REST API was implemented using **FastAPI** to serve real-time predictions.

### Endpoints

- `/health` → API status check  
- `/predict` → Accepts employee features and returns enrollment probability  

The API loads the trained XGBoost model and performs real-time inference using the same preprocessing pipeline defined during training.

This demonstrates full ML lifecycle capability:

**Training → Evaluation → Tracking → Deployment**

---

## 9. Roadblocks & Debugging Process

### 9.1 Python Version Compatibility

Initial issues occurred due to using Python 3.13/3.14, which caused matplotlib build failures during dependency installation.

**Resolution:**
- Switched to Python 3.11
- Recreated virtual environment
- Reinstalled dependencies

---

### 9.2 Virtual Environment Path Issues

Windows path resolution caused:
- `venv` creation failures
- Python executable not found errors

**Resolution:**
- Switched to using a conda environment
- Verified interpreter paths using `py -0p`
- Confirmed active environment before installing dependencies

---

### 9.3 MLflow Experiment Not Appearing

A major debugging challenge occurred when the MLflow UI showed no experiments despite successful logging during training.

Observed issues:
- MLflow UI showed no experiments
- Backend mismatch between training process and UI

**Root cause:**
- Windows path spaces 
- Relative vs absolute tracking URI mismatch

**Resolution:**
- Explicitly set tracking URI using `pathlib`
- Launched MLflow UI with explicit `--backend-store-uri`
- Ensured both training and UI used the identical database path

After this fix, experiments became visible and properly logged.

---

## 10. Final System Status

The system is now fully functional with:

- Clean modular architecture
- Reproducible preprocessing pipelines
- Cross-validated hyperparameter tuning
- MLflow experiment tracking
- REST API serving predictions
- Version-controlled repository
- Proper `.gitignore` configuration

The project successfully demonstrates an end-to-end machine learning system design.

---

## 11. Future Improvements

With additional time, the following enhancements could be implemented:

- SHAP-based explainability
- Feature importance visualization logging
- Model registry integration (MLflow Model Registry)
- Docker containerization
- CI/CD pipeline integration
- Automated testing

---

## 12. Key Takeaways

- Proper project structure is critical for scalability.
- Experiment tracking prevents reproducibility issues.
- Windows path handling can introduce subtle backend mismatches.
- Synthetic datasets can produce near-perfect separability.
- Integrating deployment significantly strengthens an ML project.

This project now reflects a complete machine learning lifecycle, from raw data to deployable model.

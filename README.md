# Insurance Enrollment Prediction

## Overview

This project builds a machine learning pipeline to predict whether an employee will enroll in a voluntary insurance product based on demographic and employment-related features.

The project includes:

- Data preprocessing pipeline
- Exploratory data analysis (EDA)
- Multiple model comparison
- Hyperparameter tuning (XGBoost)
- Experiment tracking using MLflow
- REST API deployment using FastAPI

---

## Dataset

Synthetic census-style employee dataset (~10,000 rows)

Features include:
- age
- gender
- marital_status
- salary
- employment_type
- region
- has_dependents
- tenure_years

Target:
- enrolled (1 = enrolled, 0 = not enrolled)

---

## Models Compared

- Logistic Regression
- Random Forest
- XGBoost (with hyperparameter tuning)

Evaluation Metrics:
- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC

---

## Project Structure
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

## How to Run

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Train Models
```bash
python main.py
```

### 3. Launch MLflow UI
```bash
mlflow ui 
```
Visit: http://127.0.0.1:5000

### 4. Run API
```bash
uvicorn app:app --reload
```
Visit: http://127.0.0.1:8000/docs


Note: If running on Windows with spaces in your project path, you may need to specify the backend store URI explicitly.

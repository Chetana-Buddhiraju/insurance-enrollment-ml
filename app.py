# app.py

from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
from pathlib import Path

# =============================
# Load Model
# =============================

MODEL_PATH = Path("models/XGBoost.pkl")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained model not found. Train model first.")

model = joblib.load(MODEL_PATH)

# =============================
# FastAPI App
# =============================

app = FastAPI(title="Insurance Enrollment Prediction API")


# -----------------------------
# Health Check
# -----------------------------
@app.get("/health")
def health_check():
    return {"status": "API is running"}


# -----------------------------
# Input Schema
# -----------------------------
class EmployeeInput(BaseModel):
    age: int
    gender: str
    marital_status: str
    salary: float
    employment_type: str
    region: str
    has_dependents: str
    tenure_years: float


# -----------------------------
# Prediction Endpoint
# -----------------------------
@app.post("/predict")
def predict(input_data: EmployeeInput):

    # Convert to DataFrame
    df = pd.DataFrame([input_data.dict()])

    # Predict probability
    probability = model.predict_proba(df)[0][1]

    return {
        "enrollment_probability": round(float(probability), 4)
    }
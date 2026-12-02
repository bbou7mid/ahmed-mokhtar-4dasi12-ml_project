from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from model_pipeline import load_model

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"

app = FastAPI(title="Churn Prediction API", version="0.1.0")

MODEL = None
SCALER = None


class ChurnFeatures(BaseModel):
    CreditScore: int
    Gender: Literal["Female", "Male"]
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float


@app.on_event("startup")
def startup_event():
    global MODEL, SCALER
    if not Path(MODEL_PATH).exists():
        raise RuntimeError(f"Model file not found: {MODEL_PATH}")
    MODEL = load_model(MODEL_PATH)
    if Path(SCALER_PATH).exists():
        SCALER = joblib.load(SCALER_PATH)


@app.post("/predict")
def predict_churn(payload: ChurnFeatures):
    if MODEL is None:
        raise HTTPException(status_code=500, detail="Model is not loaded")

    try:
        gender_encoded = 0 if payload.Gender == "Female" else 1
        row = pd.DataFrame(
            [
                {
                    "CreditScore": payload.CreditScore,
                    "Gender": gender_encoded,
                    "Age": payload.Age,
                    "Tenure": payload.Tenure,
                    "Balance": payload.Balance,
                    "NumOfProducts": payload.NumOfProducts,
                    "HasCrCard": payload.HasCrCard,
                    "IsActiveMember": payload.IsActiveMember,
                    "EstimatedSalary": payload.EstimatedSalary,
                }
            ]
        )
        features = SCALER.transform(row) if SCALER is not None else row.values
        pred = MODEL.predict(features)[0]
        return {"prediction": int(pred)}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

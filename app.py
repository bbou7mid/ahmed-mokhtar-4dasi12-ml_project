import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
import requests
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel

from model_pipeline import load_model

MODEL_PATH = "model.joblib"
SCALER_PATH = "scaler.joblib"
PREFECT_API_URL = os.getenv("PREFECT_API_URL", "http://127.0.0.1:4200/api")
DEFAULT_DEPLOYMENT_ID = os.getenv(
    "PREFECT_DEPLOYMENT_ID",
    "1f8f1802-0fb8-4bbd-abbf-428580434a14",
)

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


@app.post("/webhook/github")
async def github_webhook(
    request: Request,
    x_github_event: str | None = Header(default=None),
):
    raw_body = await request.body()
    payload = await request.json() if raw_body else {}

    if x_github_event == "ping":
        return {"status": "ok", "message": "pong"}

    if x_github_event != "push":
        return {"status": "ignored", "reason": f"Unsupported event: {x_github_event}"}

    ref = payload.get("ref")
    if ref and ref != "refs/heads/main":
        return {"status": "ignored", "reason": f"Ignored branch ref: {ref}"}

    url = f"{PREFECT_API_URL}/deployments/{DEFAULT_DEPLOYMENT_ID}/create_flow_run"
    try:
        resp = requests.post(url, json={}, timeout=10)
        resp.raise_for_status()
        return {"status": "triggered", "prefect_response": resp.json()}
    except requests.RequestException as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc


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

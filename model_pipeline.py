import os
import subprocess

import joblib
import matplotlib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

matplotlib.use("Agg")

MLFLOW_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = "churn-prediction"
RUN_ID_FILE = "last_run_id.txt"
TEST_SIZE = 0.2
RANDOM_STATE = 1

mlflow.set_tracking_uri(MLFLOW_URI)


def get_git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def prepare_data(data_path="Churn_Modelling.csv"):
    data = pd.read_csv(data_path)
    data = data.drop(["Surname", "Geography"], axis=1)

    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])
    data = data.dropna()

    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, "scaler.joblib")
    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train, n_estimators=100, max_depth=None, run_name=None):
    mlflow.set_experiment(EXPERIMENT_NAME)
    run_name = run_name or f"rf-{n_estimators}-arbres"

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=RANDOM_STATE,
    )

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(
            {
                "model_type": "RandomForestClassifier",
                "n_estimators": n_estimators,
                "max_depth": max_depth,
                "test_size": TEST_SIZE,
                "random_state": RANDOM_STATE,
                "n_train_samples": len(x_train),
            }
        )
        mlflow.set_tags(
            {
                "author": "Ahmed",
                "model_name": "RandomForestClassifier",
                "git_commit": get_git_commit(),
            }
        )
        model.fit(x_train, y_train)
        mlflow.sklearn.log_model(
            model,
            name="model",
            input_example=x_train[:5],
            skops_trusted_types=["sklearn.tree._tree.Tree"],
        )
        mlflow.log_artifact("scaler.joblib")

        with open(RUN_ID_FILE, "w") as f:
            f.write(run.info.run_id)
    return model


def evaluate_model(model, x_test, y_test, run_id=None):
    y_pred = model.predict(x_test)
    y_proba = model.predict_proba(x_test)[:, 1]
    accuracy = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {accuracy}")

    if run_id is None and os.path.exists(RUN_ID_FILE):
        with open(RUN_ID_FILE) as f:
            run_id = f.read().strip()

    if run_id:
        metrics = {
            "accuracy": accuracy,
            "precision": precision_score(y_test, y_pred, zero_division=0),
            "recall": recall_score(y_test, y_pred, zero_division=0),
            "f1": f1_score(y_test, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_test, y_proba),
        }
        disp = ConfusionMatrixDisplay.from_predictions(y_test, y_pred)
        disp.figure_.savefig("confusion_matrix.png")

        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(metrics)
            mlflow.log_artifact("confusion_matrix.png")
    return accuracy


def save_model(model, model_path="model.joblib"):
    joblib.dump(model, model_path)
    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):
    model = joblib.load(model_path)
    print(f"Model loaded from {model_path}")
    return model


def predict(features):
    model = load_model()
    return model.predict(features)

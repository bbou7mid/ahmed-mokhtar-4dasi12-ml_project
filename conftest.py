import mlflow
import pytest


@pytest.fixture(autouse=True)
def mlflow_isolated(tmp_path):
    mlflow.set_tracking_uri(f"sqlite:///{tmp_path}/mlflow_test.db")

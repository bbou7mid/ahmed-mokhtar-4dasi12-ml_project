import argparse
import shutil
import subprocess
import sys
from prefect import flow, task
from main import (
    evaluate_model as main_evaluate,
    load_model as main_load,
    prepare_data as main_prepare,
    save_model as main_save,
)
from model_pipeline import train_model as main_train

TARGET_FILES = ["model_pipeline.py", "main.py", "pipeline_prefect.py"]


@task
def pull_repository():
    git_bin = shutil.which("git") or "git"
    remotes = subprocess.run(
        [git_bin, "remote"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    if remotes:
        subprocess.run([git_bin, "pull", "--ff-only", "origin", "main"], check=True)


@task
def install_dependencies():
    subprocess.run(
        [sys.executable, "-m", "pip", "install", "-q", "-r", "requirements.txt"],
        check=True,
    )


@task
def format_code():
    subprocess.run(["black", *TARGET_FILES], check=True)


@task
def check_code_quality():
    subprocess.run(["flake8", *TARGET_FILES], check=True)


@task
def check_code_security():
    bandit_bin = shutil.which("bandit") or "bandit"
    subprocess.run([bandit_bin, "-ll", "-r", *TARGET_FILES], check=True)


@task
def run_unit_tests():
    subprocess.run(["pytest", "-q"], check=True)


@task
def prepare_data_task():
    return main_prepare()


@task
def train_model_task(x_train, y_train, n_estimators=100, max_depth=None, run_name=None):
    return main_train(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        run_name=run_name,
    )


@task
def save_model_task(model):
    main_save(model)


@task
def load_model_task():
    return main_load()


@task
def evaluate_model_task(model, x_test, y_test):
    return main_evaluate(model, x_test, y_test)


@task
def start_api_task():
    subprocess.run(
        [
            "uvicorn",
            "app:app",
            "--reload",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        check=True,
    )


@task
def start_mlflow_task():
    make_bin = shutil.which("make") or "make"
    subprocess.run([make_bin, "mlflow"], check=True)


@flow(name="api")
def api_flow():
    start_api_task()


@flow(name="mlflow")
def mlflow_flow():
    start_mlflow_task()


@flow(name="code")
def code_flow():
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()


@flow(name="train")
def train_flow(n_estimators=100, max_depth=None, run_name=None):
    x_train, _, y_train, _ = prepare_data_task()
    model = train_model_task(x_train, y_train, n_estimators, max_depth, run_name)
    save_model_task(model)


@flow(name="evaluate")
def evaluate_flow():
    _, x_test, _, y_test = prepare_data_task()
    model = load_model_task()
    evaluate_model_task(model, x_test, y_test)


@flow(name="all")
def all_flow():
    pull_repository()
    install_dependencies()
    format_code()
    check_code_quality()
    check_code_security()
    run_unit_tests()
    x_train, x_test, y_train, y_test = prepare_data_task()
    model = train_model_task(x_train, y_train)
    save_model_task(model)
    evaluate_model_task(model, x_test, y_test)


def main():
    parser = argparse.ArgumentParser(description="Run Prefect ML flows")
    parser.add_argument(
        "--flow",
        required=True,
        choices=["all", "train", "entrainement", "evaluate", "code", "api", "mlflow"],
        help="Flow name to execute",
    )
    parser.add_argument("--n-estimators", type=int, default=100)
    parser.add_argument("--max-depth", type=int, default=None)
    parser.add_argument("--run-name", default=None)
    args = parser.parse_args()

    if args.flow == "all":
        all_flow()
    elif args.flow in ("train", "entrainement"):
        train_flow(args.n_estimators, args.max_depth, args.run_name)
    elif args.flow == "evaluate":
        evaluate_flow()
    elif args.flow == "code":
        code_flow()
    elif args.flow == "api":
        api_flow()
    elif args.flow == "mlflow":
        mlflow_flow()


if __name__ == "__main__":
    main()

import os

from model_pipeline import (
    evaluate_model,
    load_model,
    predict,
    prepare_data,
    save_model,
    train_model,
)


def test_prepare_data():
    assert os.path.exists("Churn_Modelling.csv")
    x_train, x_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    assert len(x_train) > 0 and len(x_test) > 0
    assert len(x_train) == len(y_train)
    assert len(x_test) == len(y_test)
    assert x_train.ndim == 2 and x_test.ndim == 2
    assert x_train.shape[1] == x_test.shape[1]


def test_train_model():
    x_train, _, y_train, _ = prepare_data("Churn_Modelling.csv")
    model = train_model(x_train, y_train)
    assert model is not None
    assert hasattr(model, "predict")


def test_evaluate_model():
    x_train, x_test, y_train, y_test = prepare_data("Churn_Modelling.csv")
    model = train_model(x_train, y_train)
    acc = evaluate_model(model, x_test, y_test)
    assert isinstance(acc, float)
    assert 0.0 <= acc <= 1.0


def test_save_and_load_model(tmp_path):
    x_train, _, y_train, _ = prepare_data("Churn_Modelling.csv")
    model = train_model(x_train, y_train)
    model_file = tmp_path / "test_model.joblib"

    save_model(model, str(model_file))
    assert model_file.exists()

    loaded = load_model(str(model_file))
    assert loaded is not None
    assert hasattr(loaded, "predict")


def test_predict():
    x_train, x_test, y_train, _ = prepare_data("Churn_Modelling.csv")
    model = train_model(x_train, y_train)
    save_model(model, "model.joblib")

    sample = x_test[:3]
    preds = predict(sample)
    assert preds is not None
    assert len(preds) == len(sample)

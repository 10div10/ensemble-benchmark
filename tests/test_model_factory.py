from src.model_factory import build_model


def test_build_random_forest():
    cfg = {
        "module": "sklearn.ensemble",
        "class": "RandomForestClassifier",
        "params": {"n_estimators": 10},
    }
    model = build_model(cfg)
    assert model.n_estimators == 10


def test_build_logistic_regression():
    cfg = {
        "module": "sklearn.linear_model",
        "class": "LogisticRegression",
        "params": {"max_iter": 500},
    }
    model = build_model(cfg)
    assert model.max_iter == 500

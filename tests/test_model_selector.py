import pandas as pd
import pytest
from pathlib import Path
from src.model_selector import recommend

SAMPLE_RESULTS = Path(__file__).parent / "sample_results.csv"


@pytest.fixture(autouse=True)
def make_sample_results():
    df = pd.DataFrame([
        {"dataset": "toy", "algorithm": "xgboost", "f1": 0.90, "inference_ms_per_sample": 0.5, "train_time_sec": 2.0},
        {"dataset": "toy", "algorithm": "random_forest", "f1": 0.85, "inference_ms_per_sample": 0.2, "train_time_sec": 1.0},
        {"dataset": "toy", "algorithm": "logistic_regression", "f1": 0.70, "inference_ms_per_sample": 0.05, "train_time_sec": 0.1},
    ])
    df.to_csv(SAMPLE_RESULTS, index=False)
    yield
    SAMPLE_RESULTS.unlink(missing_ok=True)


def test_recommend_accuracy_priority():
    result = recommend("toy", priority="accuracy", results_path=SAMPLE_RESULTS)
    assert result["recommended_algorithm"] == "xgboost"


def test_recommend_speed_priority():
    result = recommend("toy", priority="speed", results_path=SAMPLE_RESULTS)
    assert result["recommended_algorithm"] == "logistic_regression"


def test_recommend_unknown_dataset_raises():
    with pytest.raises(ValueError):
        recommend("nonexistent", results_path=SAMPLE_RESULTS)

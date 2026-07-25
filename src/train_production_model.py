"""Train and serialize the recommended model for a dataset, ready to be
loaded by the FastAPI serving layer. This is the bridge from
'benchmark winner' to 'deployable artifact'.
"""
import yaml
import joblib
from pathlib import Path

from src.data_loader import load_dataset, split_data
from src.model_factory import build_model
from src.model_selector import recommend

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
MODEL_DIR = Path(__file__).parent.parent / "models"


def train_and_save(dataset_name: str, priority: str = "balanced"):
    with open(CONFIG_PATH) as f:
        config = yaml.safe_load(f)

    rec = recommend(dataset_name, priority)
    algo_name = rec["recommended_algorithm"]

    dataset_cfg = next(d for d in config["datasets"] if d["name"] == dataset_name)
    algo_cfg = next(a for a in config["algorithms"] if a["name"] == algo_name)

    X, y = load_dataset(dataset_cfg)
    X_train, X_test, y_train, y_test = split_data(X, y)

    model = build_model(algo_cfg)
    model.fit(X_train, y_train)

    MODEL_DIR.mkdir(exist_ok=True)
    model_path = MODEL_DIR / f"{dataset_name}_{algo_name}.joblib"
    joblib.dump({"model": model, "feature_names": list(X.columns), "algorithm": algo_name}, model_path)

    print(f"Saved production model: {model_path}")
    print(f"Reasoning: {rec['reasoning']}")
    return model_path


if __name__ == "__main__":
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else "wine_quality"
    train_and_save(dataset)

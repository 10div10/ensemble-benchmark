"""Benchmark harness: trains every configured algorithm on every configured
dataset, tracks metrics + timing in MLflow, and writes a results CSV.
"""
import time
import yaml
import mlflow
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score, precision_score, recall_score, average_precision_score

from src.data_loader import load_dataset, split_data
from src.model_factory import build_model

CONFIG_PATH = Path(__file__).parent.parent / "configs" / "config.yaml"
RESULTS_PATH = Path(__file__).parent.parent / "results" / "benchmark_results.csv"


def compute_metrics(y_true, y_pred, y_proba=None):
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred, average="weighted"),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted"),
    }
    if y_proba is not None:
        try:
            metrics["roc_auc"] = roc_auc_score(y_true, y_proba)
        except ValueError:
            metrics["roc_auc"] = None
        try:
            metrics["auprc"] = average_precision_score(y_true, y_proba)
        except ValueError:
            metrics["auprc"] = None
    return metrics


def run_single(dataset_cfg: dict, algo_cfg: dict, eval_cfg: dict):
    X, y = load_dataset(dataset_cfg)
    X_train, X_test, y_train, y_test = split_data(
        X, y, test_size=eval_cfg["test_size"], random_state=eval_cfg["random_state"]
    )

    model = build_model(algo_cfg)

    start = time.time()
    model.fit(X_train, y_train)
    train_time = time.time() - start

    start = time.time()
    y_pred = model.predict(X_test)
    inference_time = (time.time() - start) / len(X_test) * 1000  # ms per sample

    y_proba = None
    if hasattr(model, "predict_proba"):
        try:
            y_proba = model.predict_proba(X_test)[:, 1]
        except Exception:
            y_proba = None

    metrics = compute_metrics(y_test, y_pred, y_proba)

    result = {
        "dataset": dataset_cfg["name"],
        "algorithm": algo_cfg["name"],
        "type": algo_cfg["type"],
        "train_time_sec": round(train_time, 4),
        "inference_ms_per_sample": round(inference_time, 6),
        "n_train": len(X_train),
        "n_test": len(X_test),
        **{k: round(v, 4) if v is not None else None for k, v in metrics.items()},
    }
    return result


def run_all(config_path=CONFIG_PATH, use_mlflow=True):
    with open(config_path) as f:
        config = yaml.safe_load(f)

    results = []
    if use_mlflow:
        mlflow.set_experiment("ensemble-tabular-benchmark")

    for dataset_cfg in config["datasets"]:
        for algo_cfg in config["algorithms"]:
            run_name = f"{dataset_cfg['name']}__{algo_cfg['name']}"
            try:
                if use_mlflow:
                    with mlflow.start_run(run_name=run_name):
                        result = run_single(dataset_cfg, algo_cfg, config["evaluation"])
                        mlflow.log_params({"algorithm": algo_cfg["name"], "dataset": dataset_cfg["name"]})
                        mlflow.log_metrics({
                            k: v for k, v in result.items()
                            if isinstance(v, (int, float)) and v is not None
                        })
                else:
                    result = run_single(dataset_cfg, algo_cfg, config["evaluation"])

                results.append(result)
                print(f"[OK] {run_name}: acc={result.get('accuracy')} f1={result.get('f1')}")
            except Exception as e:
                print(f"[FAIL] {run_name}: {e}")

    df = pd.DataFrame(results)
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    df.to_csv(RESULTS_PATH, index=False)
    print(f"\nSaved results to {RESULTS_PATH}")
    return df


if __name__ == "__main__":
    run_all()

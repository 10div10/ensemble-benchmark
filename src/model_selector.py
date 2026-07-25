"""Given benchmark results, recommend the best algorithm per dataset
under a chosen optimization priority (accuracy, speed, or balanced).
This is the piece that turns 'ran a benchmark' into 'made a production decision'.
"""
import pandas as pd
from pathlib import Path

RESULTS_PATH = Path(__file__).parent.parent / "results" / "benchmark_results.csv"


def recommend(dataset_name: str, priority: str = "balanced", results_path=RESULTS_PATH):
    df = pd.read_csv(results_path)
    subset = df[df["dataset"] == dataset_name].dropna(subset=["f1"])

    if subset.empty:
        raise ValueError(f"No results found for dataset '{dataset_name}'")

    if priority == "accuracy":
        subset = subset.sort_values("f1", ascending=False)
    elif priority == "speed":
        subset = subset.sort_values("inference_ms_per_sample", ascending=True)
    else:  # balanced: normalize and combine
        subset = subset.copy()
        subset["f1_norm"] = (subset["f1"] - subset["f1"].min()) / (subset["f1"].max() - subset["f1"].min() + 1e-9)
        subset["speed_norm"] = 1 - (
            (subset["inference_ms_per_sample"] - subset["inference_ms_per_sample"].min())
            / (subset["inference_ms_per_sample"].max() - subset["inference_ms_per_sample"].min() + 1e-9)
        )
        subset["score"] = 0.7 * subset["f1_norm"] + 0.3 * subset["speed_norm"]
        subset = subset.sort_values("score", ascending=False)

    best = subset.iloc[0]
    return {
        "dataset": dataset_name,
        "priority": priority,
        "recommended_algorithm": best["algorithm"],
        "f1": best["f1"],
        "train_time_sec": best["train_time_sec"],
        "inference_ms_per_sample": best["inference_ms_per_sample"],
        "reasoning": _explain(best, priority),
    }


def _explain(row, priority):
    if priority == "accuracy":
        return f"{row['algorithm']} achieved the highest F1 ({row['f1']}) on this dataset."
    if priority == "speed":
        return f"{row['algorithm']} had the lowest inference latency ({row['inference_ms_per_sample']} ms/sample)."
    return (
        f"{row['algorithm']} offers the best accuracy/latency tradeoff "
        f"(F1={row['f1']}, {row['inference_ms_per_sample']} ms/sample)."
    )


if __name__ == "__main__":
    import sys
    dataset = sys.argv[1] if len(sys.argv) > 1 else "wine_quality"
    priority = sys.argv[2] if len(sys.argv) > 2 else "balanced"
    print(recommend(dataset, priority))

"""Generate comparison charts from benchmark_results.csv."""
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

RESULTS_PATH = Path(__file__).parent.parent / "results" / "benchmark_results.csv"
OUT_DIR = Path(__file__).parent.parent / "results"

sns.set_theme(style="whitegrid")


def plot_f1_by_dataset(df):
    plt.figure(figsize=(10, 6))
    sns.barplot(data=df, x="algorithm", y="f1", hue="dataset")
    plt.title("F1 Score by Algorithm and Dataset")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("F1 Score")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "f1_by_dataset.png", dpi=150)
    plt.close()


def plot_accuracy_vs_latency(df):
    plt.figure(figsize=(9, 6))
    sns.scatterplot(
        data=df, x="inference_ms_per_sample", y="f1",
        hue="dataset", style="type", s=120,
    )
    plt.xscale("log")
    plt.xlabel("Inference latency (ms/sample, log scale)")
    plt.ylabel("F1 Score")
    plt.title("Accuracy vs. Inference Latency Tradeoff")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "accuracy_vs_latency.png", dpi=150)
    plt.close()


def plot_auprc_imbalanced(df):
    subset = df[df["dataset"] == "credit_fraud"].dropna(subset=["auprc"])
    if subset.empty:
        return
    plt.figure(figsize=(8, 5))
    sns.barplot(data=subset.sort_values("auprc", ascending=False), x="algorithm", y="auprc")
    plt.title("AUPRC on Imbalanced Dataset (credit_fraud)")
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("AUPRC")
    plt.tight_layout()
    plt.savefig(OUT_DIR / "auprc_credit_fraud.png", dpi=150)
    plt.close()


def main():
    df = pd.read_csv(RESULTS_PATH)
    plot_f1_by_dataset(df)
    plot_accuracy_vs_latency(df)
    plot_auprc_imbalanced(df)
    print(f"Saved charts to {OUT_DIR}/")


if __name__ == "__main__":
    main()

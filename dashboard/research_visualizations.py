"""
PHYSIOVISION AI - Research Visualisation Module
Reads the existing evaluation CSV files and saves publication-ready figures.

Expected files:
  results/multi_recording_evaluation/overall_performance_summary.csv
  results/multi_recording_evaluation/all_recordings_performance_summary.csv

Run from the project root:
  python dashboard/research_visualizations.py
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_ROOT / "results" / "multi_recording_evaluation"
OVERALL_CSV = RESULTS_DIR / "overall_performance_summary.csv"
RECORDINGS_CSV = RESULTS_DIR / "all_recordings_performance_summary.csv"
OUTPUT_DIR = RESULTS_DIR / "research_figures"

REGION_ORDER = ["forehead", "left_cheek", "right_cheek"]
METHOD_ORDER = ["GREEN", "CHROM", "POS"]


def load_data():
    if not OVERALL_CSV.exists():
        raise FileNotFoundError(f"Missing file: {OVERALL_CSV}")
    if not RECORDINGS_CSV.exists():
        raise FileNotFoundError(f"Missing file: {RECORDINGS_CSV}")

    overall = pd.read_csv(OVERALL_CSV)
    recordings = pd.read_csv(RECORDINGS_CSV)

    overall_required = {
        "region", "method", "valid_windows", "MAE", "RMSE",
        "Pearson_correlation"
    }
    recording_required = {
        "recording", "region", "method", "valid_windows", "MAE", "RMSE",
        "Pearson_correlation"
    }

    missing_overall = overall_required - set(overall.columns)
    missing_recordings = recording_required - set(recordings.columns)
    if missing_overall:
        raise ValueError(f"Overall CSV is missing columns: {sorted(missing_overall)}")
    if missing_recordings:
        raise ValueError(
            f"Recording-level CSV is missing columns: {sorted(missing_recordings)}"
        )

    return overall, recordings


def save_bar_chart(overall, metric, ylabel, title, filename):
    pivot = overall.pivot(index="region", columns="method", values=metric)
    pivot = pivot.reindex(index=REGION_ORDER, columns=METHOD_ORDER)

    ax = pivot.plot(kind="bar", figsize=(9, 5), width=0.78)
    ax.set_title(title)
    ax.set_xlabel("Facial region")
    ax.set_ylabel(ylabel)
    ax.set_xticklabels(
        ["Forehead", "Left cheek", "Right cheek"], rotation=0
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Method")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def save_correlation_chart(overall):
    pivot = overall.pivot(
        index="region", columns="method", values="Pearson_correlation"
    )
    pivot = pivot.reindex(index=REGION_ORDER, columns=METHOD_ORDER)

    ax = pivot.plot(kind="bar", figsize=(9, 5), width=0.78)
    ax.set_title("Pearson Correlation by Method and Facial Region")
    ax.set_xlabel("Facial region")
    ax.set_ylabel("Pearson correlation coefficient")
    ax.set_ylim(-1.0, 1.0)
    ax.set_xticklabels(
        ["Forehead", "Left cheek", "Right cheek"], rotation=0
    )
    ax.axhline(0, linewidth=0.8)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(title="Method")
    plt.tight_layout()
    plt.savefig(
        OUTPUT_DIR / "pearson_correlation_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )
    plt.close()


def save_recording_heatmap(recordings, metric, title, filename):
    data = recordings.copy()
    data["recording_region"] = data["recording"].astype(str) + " | " + data["region"]
    table = data.pivot_table(
        index="recording_region",
        columns="method",
        values=metric,
        aggfunc="mean"
    )
    table = table.reindex(columns=METHOD_ORDER)

    fig, ax = plt.subplots(figsize=(8, max(5, 0.34 * len(table))))
    image = ax.imshow(table.values, aspect="auto")
    ax.set_title(title)
    ax.set_xlabel("Method")
    ax.set_ylabel("Recording | facial region")
    ax.set_xticks(range(len(table.columns)))
    ax.set_xticklabels(table.columns)
    ax.set_yticks(range(len(table.index)))
    ax.set_yticklabels(table.index, fontsize=8)
    fig.colorbar(image, ax=ax, label=metric)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=300, bbox_inches="tight")
    plt.close()


def print_consistency_check(overall, recordings):
    print("\nAGGREGATE CONSISTENCY CHECK")
    print("---------------------------")
    print("Recording-level valid-window total by region and method:")
    totals = recordings.groupby(["region", "method"])["valid_windows"].sum()
    print(totals.to_string())

    # MAE/RMSE can be pooled from window-level errors only if the aggregation
    # method and weighting are known. The CSV summary alone does not establish
    # whether the overall metrics are pooled or averaged across recordings.
    print(
        "\nNote: Do not expect a simple average of recording-level MAE/RMSE "
        "to equal the overall metrics unless the aggregation and weighting "
        "procedure is explicitly defined. Pearson correlations must not be "
        "combined by a simple arithmetic mean."
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    overall, recordings = load_data()

    save_bar_chart(
        overall, "MAE", "Mean absolute error (BPM)",
        "MAE by Method and Facial Region",
        "mae_comparison.png"
    )
    save_bar_chart(
        overall, "RMSE", "Root mean squared error (BPM)",
        "RMSE by Method and Facial Region",
        "rmse_comparison.png"
    )
    save_correlation_chart(overall)
    save_recording_heatmap(
        recordings, "MAE",
        "Recording-wise MAE Heatmap",
        "recording_mae_heatmap.png"
    )
    save_recording_heatmap(
        recordings, "Pearson_correlation",
        "Recording-wise Pearson Correlation Heatmap",
        "recording_correlation_heatmap.png"
    )

    print_consistency_check(overall, recordings)
    print(f"\nSaved five figures in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()

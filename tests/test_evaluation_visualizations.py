
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PHYSIOVISION AI
# RESEARCH EVALUATION VISUALIZATION MODULE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "multi_recording_evaluation"
)

OUTPUT_DIR = RESULTS_DIR / "visualizations"

OVERALL_FILE = RESULTS_DIR / "overall_performance_summary.csv"

RECORDING_FILE = (
    RESULTS_DIR / "all_recordings_performance_summary.csv"
)

REGIONS = [
    "forehead",
    "left_cheek",
    "right_cheek",
]

REGION_LABELS = {
    "forehead": "Forehead",
    "left_cheek": "Left Cheek",
    "right_cheek": "Right Cheek",
}

METHODS = ["GREEN", "CHROM", "POS"]

METRICS = [
    "MAE",
    "RMSE",
    "Pearson_correlation",
]

# Consistent chart presentation
plt.rcParams.update({
    "figure.dpi": 120,
    "savefig.dpi": 300,
    "font.size": 10,
    "axes.titlesize": 14,
    "axes.labelsize": 11,
    "legend.fontsize": 9,
})


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_data():

    if not OVERALL_FILE.exists():
        raise FileNotFoundError(
            f"Overall summary not found:\n{OVERALL_FILE}"
        )

    if not RECORDING_FILE.exists():
        raise FileNotFoundError(
            f"Recording summary not found:\n{RECORDING_FILE}"
        )

    overall = pd.read_csv(OVERALL_FILE)
    recording = pd.read_csv(RECORDING_FILE)

    required_overall = {
        "region",
        "method",
        "valid_windows",
        "MAE",
        "RMSE",
        "Pearson_correlation",
    }

    required_recording = {
        "recording",
        "region",
        "method",
        "valid_windows",
        "MAE",
        "RMSE",
        "Pearson_correlation",
    }

    missing_overall = required_overall - set(overall.columns)
    missing_recording = required_recording - set(recording.columns)

    if missing_overall:
        raise ValueError(
            f"Missing overall columns: {missing_overall}"
        )

    if missing_recording:
        raise ValueError(
            f"Missing recording columns: {missing_recording}"
        )

    for df in (overall, recording):

        df["region"] = df["region"].astype(str).str.lower()
        df["method"] = df["method"].astype(str).str.upper()

        for metric in METRICS + ["valid_windows"]:
            df[metric] = pd.to_numeric(
                df[metric],
                errors="coerce"
            )

    if overall.duplicated(["region", "method"]).any():
        raise ValueError(
            "Duplicate region/method combinations in overall summary."
        )

    if recording.duplicated(
        ["recording", "region", "method"]
    ).any():
        raise ValueError(
            "Duplicate recording/region/method combinations."
        )

    if not set(overall["region"]).issubset(REGIONS):
        raise ValueError("Unexpected facial region in overall summary.")

    if not set(overall["method"]).issubset(METHODS):
        raise ValueError("Unexpected method in overall summary.")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nEvaluation data loaded successfully.")
    print(f"Overall records: {len(overall)}")
    print(f"Recording-level records: {len(recording)}")
    print(f"Output directory: {OUTPUT_DIR}")

    return overall, recording


# ============================================================
# COMMON CHART UTILITIES
# ============================================================

def format_region_labels(ax):

    ax.set_xticklabels(
        [
            REGION_LABELS.get(str(label).lower(), str(label))
            for label in ax.get_xticklabels()
        ],
        rotation=0
    )


def save_figure(fig, filename):

    output = OUTPUT_DIR / filename

    fig.savefig(
        output,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {output}")


def create_grouped_bar_chart(
    data,
    metric,
    title,
    ylabel,
    filename,
    ylim=None
):

    pivot = data.pivot(
        index="region",
        columns="method",
        values=metric
    )

    pivot = pivot.reindex(
        index=REGIONS,
        columns=METHODS
    )

    fig, ax = plt.subplots(figsize=(10, 6))

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.75
    )

    ax.set_title(title, pad=15)
    ax.set_xlabel("Facial Region")
    ax.set_ylabel(ylabel)

    ax.set_xticklabels(
        [
            REGION_LABELS[region]
            for region in pivot.index
        ],
        rotation=0
    )

    ax.legend(title="rPPG Method")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    if ylim is not None:
        ax.set_ylim(*ylim)

    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3,
            fontsize=8
        )

    fig.tight_layout()

    save_figure(fig, filename)


# ============================================================
# GRAPH 1: MAE COMPARISON
# ============================================================

def plot_mae_comparison(overall):

    create_grouped_bar_chart(
        data=overall,
        metric="MAE",
        title="MAE Comparison Across Facial Regions",
        ylabel="Mean Absolute Error (BPM)",
        filename="01_mae_comparison.png"
    )


# ============================================================
# GRAPH 2: RMSE COMPARISON
# ============================================================

def plot_rmse_comparison(overall):

    create_grouped_bar_chart(
        data=overall,
        metric="RMSE",
        title="RMSE Comparison Across Facial Regions",
        ylabel="Root Mean Square Error (BPM)",
        filename="02_rmse_comparison.png"
    )


# ============================================================
# GRAPH 3: RECORDING-WISE MAE HEATMAP
# ============================================================

def plot_recording_heatmap(recording):

    recording = recording.copy()

    recording["region_method"] = (
        recording["region"] + "\n" + recording["method"]
    )

    pivot = recording.pivot(
        index="recording",
        columns="region_method",
        values="MAE"
    )

    column_order = [
        f"{region}\n{method}"
        for region in REGIONS
        for method in METHODS
    ]

    pivot = pivot.reindex(
        columns=column_order
    )

    values = pivot.to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(16, 8))

    image = ax.imshow(
        values,
        aspect="auto",
        interpolation="nearest"
    )

    ax.set_title(
        "Recording-Wise MAE Heatmap",
        pad=15
    )

    ax.set_xlabel("Facial Region and rPPG Method")
    ax.set_ylabel("Recording")

    ax.set_xticks(np.arange(len(pivot.columns)))

    ax.set_xticklabels(
        pivot.columns,
        rotation=35,
        ha="right"
    )

    ax.set_yticks(np.arange(len(pivot.index)))
    ax.set_yticklabels(pivot.index)

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("MAE (BPM)")

    for row in range(values.shape[0]):

        for col in range(values.shape[1]):

            value = values[row, col]

            if np.isfinite(value):
                ax.text(
                    col,
                    row,
                    f"{value:.1f}",
                    ha="center",
                    va="center",
                    fontsize=8
                )

    fig.tight_layout()

    save_figure(
        fig,
        "03_recording_mae_heatmap.png"
    )


# ============================================================
# GRAPH 4: PEARSON CORRELATION
# ============================================================

def plot_correlation_comparison(overall):

    create_grouped_bar_chart(
        data=overall,
        metric="Pearson_correlation",
        title="Pearson Correlation Across Facial Regions",
        ylabel="Pearson Correlation Coefficient",
        filename="04_pearson_correlation_comparison.png",
        ylim=(-1.1, 1.1)
    )


# ============================================================
# GRAPH 5: RECORDING-WISE METHOD COMPARISON
# ============================================================

def plot_recording_method_comparison(recording):

    pivot = recording.pivot_table(
        index="recording",
        columns="method",
        values="MAE",
        aggfunc="mean"
    )

    pivot = pivot.reindex(
        columns=METHODS
    )

    fig, ax = plt.subplots(figsize=(12, 7))

    pivot.plot(
        kind="bar",
        ax=ax,
        width=0.75
    )

    ax.set_title(
        "Recording-Wise Mean MAE by Method",
        pad=15
    )

    ax.set_xlabel("Recording")
    ax.set_ylabel("Mean Absolute Error (BPM)")

    ax.legend(title="rPPG Method")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax.tick_params(
        axis="x",
        rotation=30
    )

    fig.tight_layout()

    save_figure(
        fig,
        "05_recording_method_comparison.png"
    )


# ============================================================
# RESEARCH SUMMARY
# ============================================================

def print_research_summary(overall):

    print("\n==========================================")
    print("           RESEARCH SUMMARY")
    print("==========================================")

    for region in REGIONS:

        region_data = overall[
            overall["region"] == region
        ]

        if region_data.empty:
            continue

        best = region_data.loc[
            region_data["MAE"].idxmin()
        ]

        print(
            f"\n{REGION_LABELS[region]}:"
        )

        print(
            f"  Best method: {best['method']}"
        )

        print(
            f"  MAE: {best['MAE']:.3f} BPM"
        )

        print(
            f"  RMSE: {best['RMSE']:.3f} BPM"
        )

        print(
            f"  Pearson correlation: "
            f"{best['Pearson_correlation']:.4f}"
        )


# ============================================================
# MAIN EXECUTION
# ============================================================

def main():

    print("\n" + "=" * 55)
    print("              PHYSIOVISION AI")
    print("       RESEARCH VISUALIZATION MODULE")
    print("=" * 55)

    overall, recording = load_data()

    print("\nGenerating research visualizations...\n")

    plot_mae_comparison(overall)

    plot_rmse_comparison(overall)

    plot_recording_heatmap(recording)

    plot_correlation_comparison(overall)

    plot_recording_method_comparison(recording)

    print_research_summary(overall)

    print("\n" + "=" * 55)
    print("       VISUALIZATION COMPLETED")
    print("=" * 55)

    print(f"\nAll graphs saved in:\n{OUTPUT_DIR}")

    print("\nGenerated files:")

    for file in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  - {file.name}")


if __name__ == "__main__":
    main()

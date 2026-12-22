
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# PHYSIOVISION AI
# REFERENCE VS ESTIMATED HEART RATE ANALYSIS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIR = (
    PROJECT_ROOT
    / "results"
    / "multi_recording_evaluation"
)

INPUT_FILE = (
    RESULTS_DIR
    / "all_recordings_evaluation_results.csv"
)

OUTPUT_DIR = (
    RESULTS_DIR
    / "visualizations"
    / "reference_comparison"
)

REGIONS = [
    "forehead",
    "left_cheek",
    "right_cheek",
]

METHODS = ["GREEN", "CHROM", "POS"]

REGION_LABELS = {
    "forehead": "Forehead",
    "left_cheek": "Left Cheek",
    "right_cheek": "Right Cheek",
}

METHOD_COLORS = {
    "GREEN": "green",
    "CHROM": "royalblue",
    "POS": "darkorange",
}


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_data():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Evaluation file not found: {INPUT_FILE}"
        )

    df = pd.read_csv(INPUT_FILE)

    required_columns = {
        "recording",
        "window_number",
        "start_seconds",
        "end_seconds",
        "region",
        "method",
        "reference_bpm",
        "estimated_bpm",
        "absolute_error_bpm",
        "status",
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    df["region"] = df["region"].astype(str).str.lower()
    df["method"] = df["method"].astype(str).str.upper()
    df["status"] = df["status"].astype(str).str.lower()

    numeric_columns = [
        "window_number",
        "start_seconds",
        "end_seconds",
        "reference_bpm",
        "estimated_bpm",
        "absolute_error_bpm",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df[
        df["status"] == "success"
    ].copy()

    df = df.replace(
        [np.inf, -np.inf],
        np.nan
    )

    df = df.dropna(
        subset=[
            "recording",
            "window_number",
            "start_seconds",
            "end_seconds",
            "region",
            "method",
            "reference_bpm",
            "estimated_bpm",
        ]
    )

    df = df[
        df["region"].isin(REGIONS)
        & df["method"].isin(METHODS)
    ].copy()

    df["midpoint_seconds"] = (
        df["start_seconds"] + df["end_seconds"]
    ) / 2

    if df.empty:
        raise ValueError(
            "No valid successful evaluation rows were found."
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nEvaluation data loaded successfully.")
    print(f"Valid rows: {len(df)}")
    print(f"Recordings: {df['recording'].nunique()}")
    print(f"Output directory: {OUTPUT_DIR}")

    return df


# ============================================================
# REFERENCE SIGNAL PREPARATION
# ============================================================

def get_reference_data(group):

    reference = group[
        [
            "window_number",
            "midpoint_seconds",
            "reference_bpm",
        ]
    ].drop_duplicates(
        subset=["window_number"]
    ).sort_values(
        "midpoint_seconds"
    )

    return reference


# ============================================================
# GRAPH 1:
# REFERENCE VS ESTIMATED BPM
# ============================================================

def plot_reference_comparison(df, recording, region):

    group = df[
        (df["recording"] == recording)
        & (df["region"] == region)
    ].copy()

    if group.empty:
        return False

    reference = get_reference_data(group)

    fig, ax = plt.subplots(figsize=(12, 6))

    # Reference heart rate
    ax.plot(
        reference["midpoint_seconds"],
        reference["reference_bpm"],
        color="black",
        linewidth=2.5,
        marker="o",
        markersize=4,
        label="Reference BPM",
        zorder=5,
    )

    # Estimated heart rate for each method
    for method in METHODS:

        method_data = group[
            group["method"] == method
        ].sort_values(
            "midpoint_seconds"
        )

        if method_data.empty:
            continue

        ax.plot(
            method_data["midpoint_seconds"],
            method_data["estimated_bpm"],
            color=METHOD_COLORS[method],
            linewidth=1.5,
            marker=".",
            markersize=5,
            label=f"{method} Estimated BPM",
        )

    ax.set_title(
        f"Reference vs Estimated Heart Rate\n"
        f"Recording: {recording} | "
        f"Region: {REGION_LABELS[region]}",
        pad=15,
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Heart Rate (BPM)")

    ax.legend()
    ax.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    fig.tight_layout()

    filename = (
        f"{recording}_{region}_reference_comparison.png"
    )

    save_path = OUTPUT_DIR / filename

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {save_path}")

    return True


# ============================================================
# GRAPH 2:
# ABSOLUTE ERROR OVER TIME
# ============================================================

def plot_error_over_time(df, recording, region):

    group = df[
        (df["recording"] == recording)
        & (df["region"] == region)
    ].copy()

    if group.empty:
        return False

    fig, ax = plt.subplots(figsize=(12, 6))

    for method in METHODS:

        method_data = group[
            group["method"] == method
        ].sort_values(
            "midpoint_seconds"
        )

        if method_data.empty:
            continue

        ax.plot(
            method_data["midpoint_seconds"],
            method_data["absolute_error_bpm"],
            color=METHOD_COLORS[method],
            linewidth=1.5,
            marker=".",
            markersize=5,
            label=method,
        )

    ax.set_title(
        f"Absolute Heart Rate Estimation Error\n"
        f"Recording: {recording} | "
        f"Region: {REGION_LABELS[region]}",
        pad=15,
    )

    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Absolute Error (BPM)")

    ax.legend(title="Method")
    ax.grid(
        True,
        linestyle="--",
        alpha=0.35
    )

    fig.tight_layout()

    filename = (
        f"{recording}_{region}_absolute_error.png"
    )

    save_path = OUTPUT_DIR / filename

    fig.savefig(
        save_path,
        dpi=300,
        bbox_inches="tight"
    )

    plt.close(fig)

    print(f"Saved: {save_path}")

    return True


# ============================================================
# GENERATE ALL RECORDING AND REGION COMPARISONS
# ============================================================

def generate_all_plots(df):

    recordings = sorted(
        df["recording"].unique()
    )

    comparison_count = 0
    error_count = 0

    for recording in recordings:

        for region in REGIONS:

            comparison_created = plot_reference_comparison(
                df,
                recording,
                region
            )

            error_created = plot_error_over_time(
                df,
                recording,
                region
            )

            if comparison_created:
                comparison_count += 1

            if error_created:
                error_count += 1

    return comparison_count, error_count


# ============================================================
# MAIN
# ============================================================

def main():

    print("\n" + "=" * 60)
    print("                PHYSIOVISION AI")
    print("       REFERENCE VS ESTIMATED BPM ANALYSIS")
    print("=" * 60)

    df = load_data()

    comparison_count, error_count = generate_all_plots(df)

    print("\n" + "=" * 60)
    print("              ANALYSIS COMPLETED")
    print("=" * 60)

    print(
        f"\nReference comparison plots: {comparison_count}"
    )

    print(
        f"Absolute error plots: {error_count}"
    )

    print(
        f"\nAll outputs saved in:\n{OUTPUT_DIR}"
    )


if __name__ == "__main__":
    main()

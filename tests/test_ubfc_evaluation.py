
import numpy as np
import pandas as pd
from pathlib import Path

from src.dataset.ubfc_loader import UBFCDataLoader
from src.dataset.ppg_reference import PPGReferenceAnalyzer

from src.signal_processing.green_method import GreenMethod
from src.signal_processing.chrom_method import CHROMMethod
from src.signal_processing.pos_method import POSMethod
from src.signal_processing.signal_preprocessor import SignalPreprocessor
from src.signal_processing.fft_analyzer import FFTAnalyzer


# ==========================================
# CONFIGURATION
# ==========================================

DATASET_PATH = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
)

RGB_DIR = Path("results") / "all_recordings"

OUTPUT_DIR = Path("results") / "multi_recording_evaluation"

RECORDINGS = [
    "5-gt",
    "6-gt",
    "7-gt",
    "8-gt",
    "10-gt",
    "11-gt",
    "12-gt",
    "after-exercise",
]

REGIONS = [
    "forehead",
    "left_cheek",
    "right_cheek",
]

CHANNELS = ["R", "G", "B"]

METHOD_NAMES = ["GREEN", "CHROM", "POS"]


# ==========================================
# METRICS
# ==========================================

def calculate_metrics(reference, estimated):

    reference = np.asarray(reference, dtype=float)
    estimated = np.asarray(estimated, dtype=float)

    valid = (
        np.isfinite(reference)
        & np.isfinite(estimated)
    )

    reference = reference[valid]
    estimated = estimated[valid]

    if len(reference) == 0:
        return {
            "valid_windows": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "Pearson_correlation": np.nan,
        }

    errors = estimated - reference

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    if (
        len(reference) >= 2
        and np.std(reference) > 1e-10
        and np.std(estimated) > 1e-10
    ):
        correlation = np.corrcoef(
            reference,
            estimated
        )[0, 1]
    else:
        correlation = np.nan

    return {
        "valid_windows": len(reference),
        "MAE": float(mae),
        "RMSE": float(rmse),
        "Pearson_correlation": (
            float(correlation)
            if np.isfinite(correlation)
            else np.nan
        ),
    }


# ==========================================
# VALIDATE RGB DATA
# ==========================================

def load_rgb_data(recording_name):

    rgb_file = (
        RGB_DIR /
        f"{recording_name}_rgb_signals.csv"
    )

    if not rgb_file.exists():
        raise FileNotFoundError(
            f"RGB file not found: {rgb_file}"
        )

    rgb_data = pd.read_csv(rgb_file)

    required_columns = ["timestamp_seconds"]

    for region in REGIONS:
        for channel in CHANNELS:
            required_columns.append(
                f"{region}_{channel}"
            )

    missing = [
        column for column in required_columns
        if column not in rgb_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing RGB columns: {missing}"
        )

    timestamps = rgb_data[
        "timestamp_seconds"
    ].to_numpy(dtype=float)

    if (
        len(timestamps) < 2
        or not np.all(np.isfinite(timestamps))
        or np.any(np.diff(timestamps) <= 0)
    ):
        raise ValueError(
            "RGB timestamps must be finite and increasing."
        )

    numeric_data = rgb_data[
        required_columns
    ].to_numpy(dtype=float)

    if not np.isfinite(numeric_data).all():
        raise ValueError(
            "RGB data contains non-finite values."
        )

    sampling_rate = 1.0 / np.median(
        np.diff(timestamps)
    )

    return rgb_data, timestamps, sampling_rate


# ==========================================
# EVALUATE ONE RECORDING
# ==========================================

def evaluate_recording(recording_name, loader):

    print("\n" + "=" * 65)
    print(f"EVALUATING: {recording_name}")
    print("=" * 65)

    # --------------------------------------
    # 1. Load RGB signals
    # --------------------------------------

    rgb_data, timestamps, sampling_rate = (
        load_rgb_data(recording_name)
    )

    print(f"RGB samples: {len(rgb_data)}")
    print(f"Video sampling rate: {sampling_rate:.4f} FPS")
    print(f"Video duration: {timestamps[-1]:.2f} seconds")

    # --------------------------------------
    # 2. Load contact PPG reference
    # --------------------------------------

    recording_folder = (
        loader.dataset_root / recording_name
    )

    ground_truth = loader.load_ground_truth(
        recording_folder
    )

    reference_analyzer = PPGReferenceAnalyzer(
        min_bpm=42,
        max_bpm=180,
        window_seconds=10.0,
        step_seconds=5.0,
    )

    reference_results = reference_analyzer.analyze(
        ground_truth["timestamps"],
        ground_truth["ppg_signal"],
    )

    reference_windows = reference_results["windows"]

    print(
        f"PPG sampling rate: "
        f"{reference_results['sampling_rate']:.2f} Hz"
    )

    print(
        f"Reference windows: {len(reference_windows)}"
    )

    # --------------------------------------
    # 3. Initialize methods for this video
    # --------------------------------------

    methods = {
        "GREEN": GreenMethod(),

        "CHROM": CHROMMethod(
            sampling_rate=sampling_rate,
            window_seconds=1.6,
        ),

        "POS": POSMethod(
            sampling_rate=sampling_rate,
            window_seconds=1.6,
        ),
    }

    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate,
        low_cutoff=0.7,
        high_cutoff=3.0,
        filter_order=4,
    )

    analyzer = FFTAnalyzer(
        sampling_rate=sampling_rate,
        min_bpm=42,
        max_bpm=180,
    )

    # --------------------------------------
    # 4. Evaluate matching windows
    # --------------------------------------

    evaluation_rows = []

    for window_number, window in enumerate(
        reference_windows,
        start=1,
    ):

        start_time = window["start_seconds"]
        end_time = window["end_seconds"]
        reference_bpm = window["reference_bpm"]

        selected = (
            (timestamps >= start_time)
            & (timestamps < end_time)
        )

        window_data = rgb_data.loc[selected]

        print(
            f"\nWindow {window_number}: "
            f"{start_time:.1f}-{end_time:.1f}s"
        )

        if reference_bpm is None:
            print("Reference unavailable. Skipping.")
            continue

        if len(window_data) < sampling_rate * 5:
            print("Insufficient video samples. Skipping.")
            continue

        print(
            f"Contact PPG reference: {reference_bpm:.2f} BPM"
        )

        for region in REGIONS:

            rgb_signals = {}

            for channel in CHANNELS:

                column = f"{region}_{channel}"

                rgb_signals[channel] = (
                    window_data[column].to_numpy(
                        dtype=float
                    )
                )

            for method_name in METHOD_NAMES:

                result_row = {
                    "recording": recording_name,
                    "window_number": window_number,
                    "start_seconds": start_time,
                    "end_seconds": end_time,
                    "region": region,
                    "method": method_name,
                    "reference_bpm": reference_bpm,
                    "estimated_bpm": np.nan,
                    "absolute_error_bpm": np.nan,
                    "status": "failed",
                    "error": None,
                }

                try:

                    raw_signal = methods[
                        method_name
                    ].extract(rgb_signals)

                    processed = preprocessor.preprocess(
                        raw_signal
                    )

                    estimate = analyzer.estimate_heart_rate(
                        processed["filtered"]
                    )

                    estimated_bpm = float(
                        estimate["bpm"]
                    )

                    absolute_error = abs(
                        estimated_bpm - reference_bpm
                    )

                    result_row["estimated_bpm"] = estimated_bpm

                    result_row[
                        "absolute_error_bpm"
                    ] = absolute_error

                    result_row["status"] = "success"

                    print(
                        f"  {region:12s} | "
                        f"{method_name:6s} | "
                        f"{estimated_bpm:7.2f} BPM | "
                        f"Error: {absolute_error:6.2f}"
                    )

                except Exception as error:

                    result_row["error"] = str(error)

                    print(
                        f"  {region:12s} | "
                        f"{method_name:6s} | "
                        f"FAILED: {error}"
                    )

                evaluation_rows.append(result_row)

    if not evaluation_rows:
        raise RuntimeError(
            f"No evaluation results generated for {recording_name}"
        )

    results_df = pd.DataFrame(evaluation_rows)

    return results_df


# ==========================================
# CREATE PERFORMANCE SUMMARY
# ==========================================

def create_summary(results_df):

    summary_rows = []

    for recording in RECORDINGS:

        recording_data = results_df[
            results_df["recording"] == recording
        ]

        for region in REGIONS:

            for method in METHOD_NAMES:

                subset = recording_data[
                    (recording_data["region"] == region)
                    & (recording_data["method"] == method)
                    & (recording_data["status"] == "success")
                ]

                metrics = calculate_metrics(
                    subset["reference_bpm"],
                    subset["estimated_bpm"],
                )

                summary_rows.append({
                    "recording": recording,
                    "region": region,
                    "method": method,
                    **metrics,
                })

    return pd.DataFrame(summary_rows)


def create_overall_summary(results_df):

    rows = []

    for region in REGIONS:

        for method in METHOD_NAMES:

            subset = results_df[
                (results_df["region"] == region)
                & (results_df["method"] == method)
                & (results_df["status"] == "success")
            ]

            metrics = calculate_metrics(
                subset["reference_bpm"],
                subset["estimated_bpm"],
            )

            rows.append({
                "region": region,
                "method": method,
                **metrics,
            })

    return pd.DataFrame(rows)


# ==========================================
# MAIN
# ==========================================

def main():

    print("\n==============================================")
    print("             PHYSIOVISION AI")
    print("       MULTI-RECORDING EVALUATION")
    print("==============================================")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    loader = UBFCDataLoader(
        str(DATASET_PATH)
    )

    all_results = []
    failed_recordings = []

    # --------------------------------------
    # Process all eight recordings
    # --------------------------------------

    for recording_name in RECORDINGS:

        try:

            recording_results = evaluate_recording(
                recording_name,
                loader,
            )

            # Save individual recording results
            individual_path = (
                OUTPUT_DIR /
                f"{recording_name}_evaluation.csv"
            )

            recording_results.to_csv(
                individual_path,
                index=False,
            )

            all_results.append(recording_results)

            print(
                f"\nSaved individual results: {individual_path}"
            )

        except Exception as error:

            failed_recordings.append(
                (recording_name, str(error))
            )

            print(
                f"\nRECORDING FAILED: {recording_name}"
            )

            print(f"Reason: {error}")

    # --------------------------------------
    # Combine all results
    # --------------------------------------

    if not all_results:
        raise RuntimeError(
            "No recordings were successfully evaluated."
        )

    combined_results = pd.concat(
        all_results,
        ignore_index=True,
    )

    combined_path = (
        OUTPUT_DIR /
        "all_recordings_evaluation_results.csv"
    )

    combined_results.to_csv(
        combined_path,
        index=False,
    )

    # --------------------------------------
    # Per-recording summary
    # --------------------------------------

    summary_df = create_summary(
        combined_results
    )

    summary_path = (
        OUTPUT_DIR /
        "all_recordings_performance_summary.csv"
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------
    # Overall summary
    # --------------------------------------

    overall_df = create_overall_summary(
        combined_results
    )

    overall_path = (
        OUTPUT_DIR /
        "overall_performance_summary.csv"
    )

    overall_df.to_csv(
        overall_path,
        index=False,
    )

    # --------------------------------------
    # Final report
    # --------------------------------------

    print("\n\n==============================================")
    print("           FINAL EVALUATION SUMMARY")
    print("==============================================")

    successful_recordings = len(all_results)

    print(
        f"Successfully evaluated: "
        f"{successful_recordings}/{len(RECORDINGS)}"
    )

    print(
        f"Failed recordings: {len(failed_recordings)}"
    )

    print("\nOVERALL PERFORMANCE")

    print(
        overall_df.to_string(index=False)
    )

    print("\nOUTPUT FILES")
    print(combined_path)
    print(summary_path)
    print(overall_path)

    if failed_recordings:

        print("\nFAILED RECORDINGS")

        for name, reason in failed_recordings:
            print(f"{name}: {reason}")

    print("\n==============================================")
    print("       MULTI-RECORDING EVALUATION DONE")
    print("==============================================")


if __name__ == "__main__":
    main()

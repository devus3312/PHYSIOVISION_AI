
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from src.dataset.ubfc_loader import UBFCDataLoader
from src.dataset.ppg_reference import PPGReferenceAnalyzer

from src.signal_processing.green_method import GreenMethod
from src.signal_processing.chrom_method import CHROMMethod
from src.signal_processing.pos_method import POSMethod
from src.signal_processing.signal_preprocessor import SignalPreprocessor
from src.signal_processing.fft_analyzer import FFTAnalyzer


DATASET_PATH = (
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
)

RGB_FILE = Path("results/5-gt_rgb_signals.csv")
OUTPUT_DIR = Path("results")

START_TIME = 10.0
END_TIME = 20.0


def normalize_for_plot(values):

    values = np.asarray(values, dtype=float)

    std = np.std(values)

    if std < 1e-10:
        return np.zeros_like(values)

    return (values - np.mean(values)) / std


def main():

    print("\n========== ROI SIGNAL DIAGNOSTIC ==========\n")

    # --------------------------------------------------
    # 1. Load RGB data
    # --------------------------------------------------

    if not RGB_FILE.exists():
        raise FileNotFoundError(
            f"RGB file not found: {RGB_FILE}"
        )

    data = pd.read_csv(RGB_FILE)

    timestamps = data[
        "timestamp_seconds"
    ].to_numpy(dtype=float)

    if len(timestamps) < 2:
        raise ValueError("Insufficient RGB timestamps.")

    if not np.all(np.isfinite(timestamps)):
        raise ValueError("Invalid RGB timestamps.")

    if np.any(np.diff(timestamps) <= 0):
        raise ValueError("RGB timestamps must increase.")

    sampling_rate = 1.0 / np.median(
        np.diff(timestamps)
    )

    selected = (
        (timestamps >= START_TIME)
        & (timestamps <= END_TIME)
    )

    window_data = data.loc[selected]

    window_times = timestamps[selected]

    if len(window_data) < sampling_rate * 5:
        raise ValueError(
            "Insufficient RGB samples in selected window."
        )

    print(f"Window: {START_TIME}-{END_TIME} seconds")
    print(f"Samples: {len(window_data)}")
    print(f"Sampling rate: {sampling_rate:.4f} FPS")

    # --------------------------------------------------
    # 2. Load contact PPG reference
    # --------------------------------------------------

    loader = UBFCDataLoader(DATASET_PATH)

    recording_folder = loader.dataset_root / "5-gt"

    ground_truth = loader.load_ground_truth(
        recording_folder
    )

    reference_analyzer = PPGReferenceAnalyzer(
        min_bpm=42,
        max_bpm=180,
        window_seconds=10.0,
        step_seconds=5.0
    )

    reference_results = reference_analyzer.analyze(
        ground_truth["timestamps"],
        ground_truth["ppg_signal"]
    )

    print("\nAvailable PPG reference windows:")
    print("--------------------------------")

    for item in reference_results["windows"]:

        print(
            f"{item['start_seconds']:.4f}-"
            f"{item['end_seconds']:.4f} sec | "
            f"BPM: {item['reference_bpm']}"
        )

    # Select the closest reference window.
    reference_window = min(
        reference_results["windows"],
        key=lambda item: abs(
            item["start_seconds"] - START_TIME
        ),
        default=None
    )

    if reference_window is None:
        raise ValueError(
            "No PPG reference windows were generated."
        )

    if reference_window["reference_bpm"] is None:
        raise ValueError(
            "The selected PPG reference window has no valid BPM."
        )

    reference_bpm = reference_window["reference_bpm"]

    reference_start = reference_window["start_seconds"]
    reference_end = reference_window["end_seconds"]

    print("\nSelected reference window:")
    print(
        f"{reference_start:.2f}-"
        f"{reference_end:.2f} seconds"
    )

    print(
        f"Reference BPM: {reference_bpm:.2f}"
    )

    # --------------------------------------------------
    # 3. Prepare filtered PPG waveform
    # --------------------------------------------------

    ppg_timestamps = np.asarray(
        ground_truth["timestamps"],
        dtype=float
    )

    ppg_filtered = np.asarray(
        reference_results["filtered_signal"],
        dtype=float
    )

    ppg_selected = (
        (ppg_timestamps >= reference_start)
        & (ppg_timestamps <= reference_end)
    )

    ppg_times = ppg_timestamps[ppg_selected]
    ppg_values = ppg_filtered[ppg_selected]

    # --------------------------------------------------
    # 4. Initialize signal-processing methods
    # --------------------------------------------------

    regions = [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]

    channels = ["R", "G", "B"]

    methods = {
        "GREEN": GreenMethod(),

        "CHROM": CHROMMethod(
            sampling_rate=sampling_rate,
            window_seconds=1.6
        ),

        "POS": POSMethod(
            sampling_rate=sampling_rate,
            window_seconds=1.6
        )
    }

    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate,
        low_cutoff=0.7,
        high_cutoff=3.0,
        filter_order=4
    )

    fft_analyzer = FFTAnalyzer(
        sampling_rate=sampling_rate,
        min_bpm=42,
        max_bpm=180
    )

    # --------------------------------------------------
    # 5. Create diagnostic figure
    # --------------------------------------------------

    fig, axes = plt.subplots(
        nrows=3,
        ncols=3,
        figsize=(19, 13)
    )

    fig.suptitle(
        f"PHYSIOVISION AI - ROI Signal Diagnostic "
        f"({reference_start:.0f}-"
        f"{reference_end:.0f} seconds)",
        fontsize=16
    )

    # --------------------------------------------------
    # 6. Analyze each facial region
    # --------------------------------------------------

    for row, region in enumerate(regions):

        print(f"\nAnalyzing {region.upper()}...")

        rgb_signals = {}

        for channel in channels:

            column = f"{region}_{channel}"

            if column not in window_data.columns:
                raise ValueError(
                    f"Missing RGB column: {column}"
                )

            rgb_signals[channel] = (
                window_data[column].to_numpy(dtype=float)
            )

        # ----------------------------------------------
        # A. RGB channel visualization
        # ----------------------------------------------

        ax_rgb = axes[row, 0]

        for channel in channels:

            normalized = normalize_for_plot(
                rgb_signals[channel]
            )

            ax_rgb.plot(
                window_times,
                normalized,
                label=channel,
                linewidth=1
            )

        ax_rgb.set_title(
            f"{region.upper()} - RGB Signals"
        )

        ax_rgb.set_xlabel("Time (seconds)")
        ax_rgb.set_ylabel("Normalized intensity")
        ax_rgb.legend()
        ax_rgb.grid(alpha=0.3)

        # ----------------------------------------------
        # B. Extracted pulse signals
        # ----------------------------------------------

        ax_signal = axes[row, 1]

        method_signals = {}

        for method_name, method in methods.items():

            try:

                raw_signal = method.extract(
                    rgb_signals
                )

                processed = preprocessor.preprocess(
                    raw_signal
                )

                filtered = processed["filtered"]

                estimate = fft_analyzer.estimate_heart_rate(
                    filtered
                )

                method_signals[method_name] = filtered

                ax_signal.plot(
                    window_times,
                    normalize_for_plot(filtered),
                    label=(
                        f"{method_name}: "
                        f"{estimate['bpm']:.2f} BPM"
                    ),
                    linewidth=1
                )

                print(
                    f"{method_name}: "
                    f"{estimate['bpm']:.2f} BPM"
                )

            except Exception as error:

                print(
                    f"{method_name} FAILED: {error}"
                )

        ax_signal.set_title(
            f"{region.upper()} - Extracted Pulse Signals"
        )

        ax_signal.set_xlabel("Time (seconds)")
        ax_signal.set_ylabel("Normalized amplitude")
        ax_signal.legend(fontsize=8)
        ax_signal.grid(alpha=0.3)

        # ----------------------------------------------
        # C. Frequency spectrum
        # ----------------------------------------------

        ax_fft = axes[row, 2]

        for method_name, filtered in method_signals.items():

            normalized = normalize_for_plot(filtered)

            window = np.hanning(len(normalized))

            spectrum = np.abs(
                np.fft.rfft(
                    normalized * window
                )
            )

            frequencies = np.fft.rfftfreq(
                len(normalized),
                d=1.0 / sampling_rate
            )

            bpm_axis = frequencies * 60.0

            valid = (
                (bpm_axis >= 42)
                & (bpm_axis <= 180)
            )

            ax_fft.plot(
                bpm_axis[valid],
                spectrum[valid],
                label=method_name
            )

        ax_fft.axvline(
            reference_bpm,
            linestyle="--",
            linewidth=1.5,
            label=f"PPG: {reference_bpm:.2f} BPM"
        )

        ax_fft.set_title(
            f"{region.upper()} - Frequency Spectrum"
        )

        ax_fft.set_xlabel("Frequency (BPM)")
        ax_fft.set_ylabel("FFT amplitude")
        ax_fft.legend(fontsize=8)
        ax_fft.grid(alpha=0.3)

    # --------------------------------------------------
    # 7. Save ROI diagnostic figure
    # --------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "5-gt_roi_signal_diagnostic.png"
    )

    plt.tight_layout(
        rect=[0, 0, 1, 0.96]
    )

    plt.savefig(
        output_path,
        dpi=200,
        bbox_inches="tight"
    )

    print("\nROI diagnostic figure saved:")
    print(output_path)

    # --------------------------------------------------
    # 8. Save PPG diagnostic figure
    # --------------------------------------------------

    plt.figure(figsize=(13, 4))

    plt.plot(
        ppg_times,
        ppg_values,
        linewidth=1
    )

    plt.title(
        f"Contact PPG Reference - "
        f"{reference_start:.0f}-"
        f"{reference_end:.0f} seconds"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Filtered PPG amplitude")
    plt.grid(alpha=0.3)

    ppg_output = (
        OUTPUT_DIR / "5-gt_reference_ppg_diagnostic.png"
    )

    plt.savefig(
        ppg_output,
        dpi=200,
        bbox_inches="tight"
    )

    print("\nPPG diagnostic figure saved:")
    print(ppg_output)

    plt.close("all")

    print(
        "\n========== DIAGNOSTIC COMPLETED ==========\n"
    )


if __name__ == "__main__":
    main()

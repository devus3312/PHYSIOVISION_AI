
import matplotlib.pyplot as plt
import numpy as np

from src.dataset.ubfc_loader import UBFCDataLoader
from src.dataset.ppg_reference import PPGReferenceAnalyzer


DATASET_PATH = (
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
)


def main():
    loader = UBFCDataLoader(DATASET_PATH)

    folder = loader.dataset_root / "5-gt"
    ground_truth = loader.load_ground_truth(folder)

    analyzer = PPGReferenceAnalyzer(
        min_bpm=42,
        max_bpm=180,
        window_seconds=10,
        step_seconds=5
    )

    result = analyzer.analyze(
        ground_truth["timestamps"],
        ground_truth["ppg_signal"]
    )

    timestamps = ground_truth["timestamps"]
    filtered = result["filtered_signal"]
    peak_times = result["peak_times"]

    # Display the first 20 seconds for detailed inspection.
    mask = timestamps <= 20

    plot_times = timestamps[mask]
    plot_signal = filtered[mask]

    peak_mask = peak_times <= 20
    visible_peaks = peak_times[peak_mask]

    peak_indices = np.searchsorted(
        timestamps,
        visible_peaks
    )

    peak_indices = np.clip(
        peak_indices, 0, len(timestamps) - 1
    )

    print("PPG diagnostic plot")
    print(f"Visible peaks: {len(visible_peaks)}")

    plt.figure(figsize=(14, 5))

    plt.plot(
        plot_times,
        plot_signal,
        label="Filtered contact PPG"
    )

    plt.scatter(
        timestamps[peak_indices],
        filtered[peak_indices],
        marker="x",
        s=50,
        label="Detected pulse peaks"
    )

    plt.xlabel("Time (seconds)")
    plt.ylabel("Filtered PPG amplitude")
    plt.title("UBFC-rPPG 5-gt: Contact PPG Peak Detection")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()

    output_dir = "results"
    import os
    os.makedirs(output_dir, exist_ok=True)

    plt.savefig(
        os.path.join(
            output_dir,
            "5-gt_ppg_peak_diagnostic.png"
        ),
        dpi=150
    )

    print("Plot saved to results/5-gt_ppg_peak_diagnostic.png")

    plt.show()


if __name__ == "__main__":
    main()


from src.dataset.ubfc_loader import UBFCDataLoader
from src.dataset.ppg_reference import PPGReferenceAnalyzer


DATASET_PATH = (
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
)


def main():

    print("\n========== PPG REFERENCE TEST ==========\n")

    loader = UBFCDataLoader(DATASET_PATH)

    recording_folder = (
        loader.dataset_root / "5-gt"
    )

    ground_truth = loader.load_ground_truth(
        recording_folder
    )

    analyzer = PPGReferenceAnalyzer(
        min_bpm=42,
        max_bpm=180,
        window_seconds=10,
        step_seconds=5
    )

    results = analyzer.analyze(
        ground_truth["timestamps"],
        ground_truth["ppg_signal"]
    )

    print(
        f"PPG sampling rate: "
        f"{results['sampling_rate']:.2f} Hz"
    )

    print(
        f"Detected pulse peaks: "
        f"{len(results['peak_times'])}"
    )

    print("\nREFERENCE HEART RATE WINDOWS")
    print("--------------------------------")

    valid_values = []

    for window in results["windows"]:

        bpm = window["reference_bpm"]

        if bpm is not None:
            valid_values.append(bpm)

            print(
                f"{window['start_seconds']:.1f}–"
                f"{window['end_seconds']:.1f} sec | "
                f"Reference BPM: {bpm:.2f} | "
                f"Peaks: {window['peak_count']}"
            )
        else:
            print(
                f"{window['start_seconds']:.1f}–"
                f"{window['end_seconds']:.1f} sec | "
                f"Reference BPM: unavailable"
            )

    print("\n========== SUMMARY ==========")

    print(
        f"Total windows: {len(results['windows'])}"
    )

    print(
        f"Valid windows: {len(valid_values)}"
    )

    if valid_values:
        print(
            f"Mean reference BPM: "
            f"{sum(valid_values) / len(valid_values):.2f}"
        )

    print("\n========== TEST COMPLETED ==========\n")


if __name__ == "__main__":
    main()

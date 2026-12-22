
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1")

RECORDINGS = [
    "5-gt", "6-gt", "7-gt", "8-gt",
    "10-gt", "11-gt", "12-gt", "after-exercise"
]

WINDOW_SECONDS = 10
STEP_SECONDS = 5
MIN_RGB_COVERAGE = 0.90

all_windows = []
summaries = []

print("\nPHYSIOVISION AI - PPG/RGB WINDOW COVERAGE")
print("=" * 90)

for recording in RECORDINGS:
    print(f"\nChecking: {recording}")

    try:
        # Load PPG timestamps
        ppg_file = DATASET_ROOT / recording / "gtdump.xmp"
        ppg_data = pd.read_csv(ppg_file, header=None).to_numpy()
        ppg_times = ppg_data[:, 0] / 1000.0

        # Load RGB timestamps
        rgb_file = (
            PROJECT_ROOT / "results" / "all_recordings"
            / f"{recording}_rgb_signals.csv"
        )
        rgb_data = pd.read_csv(rgb_file)
        rgb_times = rgb_data["timestamp_seconds"].to_numpy()

        # Generate PPG reference windows
        first_time = ppg_times[0]
        last_time = ppg_times[-1]

        starts = np.arange(
            first_time,
            last_time - WINDOW_SECONDS + 1e-9,
            STEP_SECONDS
        )

        recording_windows = []

        for window_number, start in enumerate(starts, start=1):
            end = start + WINDOW_SECONDS

            # Use the same half-open interval convention:
            # timestamp >= start and timestamp < end
            ppg_count = int(np.sum(
                (ppg_times >= start) & (ppg_times < end)
            ))

            rgb_count = int(np.sum(
                (rgb_times >= start) & (rgb_times < end)
            ))

            expected_rgb = WINDOW_SECONDS / np.median(
                np.diff(rgb_times)
            )

            coverage = rgb_count / expected_rgb
            sufficient = coverage >= MIN_RGB_COVERAGE

            row = {
                "recording": recording,
                "window_number": window_number,
                "start_sec": start,
                "end_sec": end,
                "ppg_samples": ppg_count,
                "rgb_samples": rgb_count,
                "expected_rgb_samples": expected_rgb,
                "rgb_coverage_percent": coverage * 100,
                "sufficient_rgb_coverage": sufficient
            }

            all_windows.append(row)
            recording_windows.append(row)

        window_df = pd.DataFrame(recording_windows)

        total = len(window_df)
        sufficient_count = int(
            window_df["sufficient_rgb_coverage"].sum()
        )
        insufficient_count = total - sufficient_count

        summary = {
            "recording": recording,
            "total_windows": total,
            "sufficient_windows": sufficient_count,
            "insufficient_windows": insufficient_count,
            "mean_rgb_samples": window_df["rgb_samples"].mean(),
            "minimum_rgb_samples": window_df["rgb_samples"].min(),
            "maximum_rgb_samples": window_df["rgb_samples"].max(),
            "mean_rgb_coverage_percent":
                window_df["rgb_coverage_percent"].mean()
        }

        summaries.append(summary)

        print(f"Total windows:             {total}")
        print(f"Sufficient RGB windows:   {sufficient_count}")
        print(f"Insufficient RGB windows: {insufficient_count}")
        print(
            f"Mean RGB samples/window:  "
            f"{summary['mean_rgb_samples']:.2f}"
        )
        print(
            f"Minimum RGB samples:      "
            f"{summary['minimum_rgb_samples']}"
        )
        print(
            f"Mean RGB coverage:        "
            f"{summary['mean_rgb_coverage_percent']:.2f}%"
        )

    except Exception as error:
        print(f"ERROR for {recording}: {error}")

# Save detailed and summary reports
output_dir = PROJECT_ROOT / "results" / "window_coverage"
output_dir.mkdir(parents=True, exist_ok=True)

if all_windows:
    details = pd.DataFrame(all_windows)
    summary_df = pd.DataFrame(summaries)

    details_path = output_dir / "all_window_coverage_details.csv"
    summary_path = output_dir / "window_coverage_summary.csv"

    details.to_csv(details_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 90)
    print("WINDOW COVERAGE CHECK COMPLETED")
    print("\nSUMMARY:")
    print(summary_df.to_string(index=False))

    print(f"\nDetailed report: {details_path}")
    print(f"Summary report:  {summary_path}")

    print("\nWINDOWS WITH INSUFFICIENT RGB COVERAGE:")
    insufficient = details[
        ~details["sufficient_rgb_coverage"]
    ]

    if insufficient.empty:
        print("None")
    else:
        print(insufficient.to_string(index=False))

else:
    print("\nNo windows were successfully evaluated.")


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

all_results = []

print("\nPHYSIOVISION AI - FINAL WINDOW COVERAGE TEST")
print("=" * 90)

for recording in RECORDINGS:
    print(f"\nRecording: {recording}")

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

        ppg_start = float(ppg_times[0])
        ppg_end = float(ppg_times[-1])
        rgb_start = float(rgb_times[0])
        rgb_end = float(rgb_times[-1])

        # Anchor the final PPG window at the PPG endpoint
        window_start = ppg_end - WINDOW_SECONDS
        window_end = ppg_end

        # Count PPG and RGB samples in this exact interval
        ppg_count = int(np.sum(
            (ppg_times >= window_start) &
            (ppg_times < window_end)
        ))

        rgb_count = int(np.sum(
            (rgb_times >= window_start) &
            (rgb_times < window_end)
        ))

        rgb_interval = float(np.median(np.diff(rgb_times)))
        expected_rgb = WINDOW_SECONDS / rgb_interval

        missing_samples = max(0, int(round(expected_rgb)) - rgb_count)
        coverage = rgb_count / expected_rgb * 100

        # How much of the final PPG window extends beyond RGB?
        uncovered_start = max(window_start, rgb_end)
        uncovered_duration = max(0.0, window_end - uncovered_start)

        result = {
            "recording": recording,
            "ppg_end_sec": ppg_end,
            "rgb_end_sec": rgb_end,
            "final_window_start_sec": window_start,
            "final_window_end_sec": window_end,
            "ppg_samples": ppg_count,
            "rgb_samples": rgb_count,
            "expected_rgb_samples": expected_rgb,
            "missing_rgb_samples": missing_samples,
            "rgb_coverage_percent": coverage,
            "uncovered_duration_sec": uncovered_duration
        }

        all_results.append(result)

        print(f"PPG endpoint:             {ppg_end:.4f} sec")
        print(f"RGB endpoint:             {rgb_end:.4f} sec")
        print(f"Final window:             {window_start:.4f} - {window_end:.4f}")
        print(f"PPG samples:              {ppg_count}")
        print(f"RGB samples:              {rgb_count}")
        print(f"Expected RGB samples:     {expected_rgb:.2f}")
        print(f"Missing RGB samples:      {missing_samples}")
        print(f"RGB coverage:             {coverage:.2f}%")
        print(f"Uncovered duration:       {uncovered_duration:.4f} sec")

    except Exception as error:
        print(f"ERROR: {error}")

# Save report
output_dir = PROJECT_ROOT / "results" / "window_coverage"
output_dir.mkdir(parents=True, exist_ok=True)

if all_results:
    report = pd.DataFrame(all_results)
    output_file = output_dir / "final_window_coverage.csv"
    report.to_csv(output_file, index=False)

    print("\n" + "=" * 90)
    print("FINAL WINDOW TEST COMPLETED")
    print(report.to_string(index=False))
    print(f"\nReport saved to: {output_file}")
else:
    print("\nNo recordings were successfully checked.")

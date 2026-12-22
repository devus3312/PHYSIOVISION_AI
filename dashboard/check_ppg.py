
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# =========================================================
# 1. PROJECT PATH
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.dataset.ppg_reference import PPGReferenceAnalyzer


# =========================================================
# 2. CONFIGURATION
# =========================================================

RECORDING = "8-gt"

DATASET_ROOT = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
)

GT_PATH = DATASET_ROOT / RECORDING / "gtdump.xmp"

OUTPUT_DIR = PROJECT_ROOT / "results" / "ppg_quality"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

PLOT_DURATION = 20


# =========================================================
# 3. LOAD CONTACT PPG DATA
# =========================================================

print("\n" + "=" * 65)
print("PHYSIOVISION AI - PPG PEAK QUALITY INSPECTION")
print("=" * 65)

if not GT_PATH.exists():
    raise FileNotFoundError(
        f"Ground truth file not found: {GT_PATH}"
    )

data = pd.read_csv(
    GT_PATH,
    header=None
).to_numpy(dtype=float)

timestamps = data[:, 0] / 1000.0
ppg_signal = data[:, 3]

if len(timestamps) != len(ppg_signal):
    raise ValueError("Timestamp and PPG lengths differ.")

if not np.all(np.isfinite(timestamps)):
    raise ValueError("Invalid timestamps.")

if not np.all(np.isfinite(ppg_signal)):
    raise ValueError("Invalid PPG values.")

if np.any(np.diff(timestamps) <= 0):
    raise ValueError("PPG timestamps must increase.")


# =========================================================
# 4. RUN REFERENCE ANALYZER
# =========================================================

analyzer = PPGReferenceAnalyzer(
    min_bpm=42,
    max_bpm=180,
    window_seconds=10.0,
    step_seconds=5.0
)

result = analyzer.analyze(
    timestamps,
    ppg_signal
)

fs = result["sampling_rate"]
filtered_signal = result["filtered_signal"]
peak_times = result["peak_times"]
windows = result["windows"]

print("\nRECORDING INFORMATION")
print("-" * 55)

print("Recording:", RECORDING)
print("Analyzer: PPGReferenceAnalyzer")
print("Sampling rate:", fs)
print("Total samples:", len(ppg_signal))
print("Recording duration:",
      round(timestamps[-1] - timestamps[0], 3), "seconds")

print("Total detected peaks:", len(peak_times))


# =========================================================
# 5. PEAK INTERVAL INSPECTION
# =========================================================

intervals = np.diff(peak_times)

interval_bpm = (
    60.0 / intervals
    if len(intervals) > 0
    else np.array([])
)

valid_mask = (
    (intervals >= 60.0 / 180.0)
    & (intervals <= 60.0 / 42.0)
)

valid_intervals = intervals[valid_mask]
valid_bpm = interval_bpm[valid_mask]

print("\n" + "=" * 65)
print("PEAK INTERVAL INSPECTION")
print("=" * 65)

print("Total intervals:", len(intervals))
print("Valid intervals:", len(valid_intervals))
print("Rejected intervals:", len(intervals) - len(valid_intervals))

if len(valid_bpm) > 0:
    print("Median BPM:", round(float(np.median(valid_bpm)), 2))
    print("Minimum BPM:", round(float(np.min(valid_bpm)), 2))
    print("Maximum BPM:", round(float(np.max(valid_bpm)), 2))

print("\nINDIVIDUAL PEAK INTERVALS")
print("-" * 65)

interval_rows = []

for i, interval in enumerate(intervals):

    bpm = 60.0 / interval

    is_valid = bool(valid_mask[i])

    status = "VALID" if is_valid else "REJECTED"

    print(
        f"Interval {i + 1:03d} | "
        f"{interval:.4f} seconds | "
        f"{bpm:.2f} BPM | "
        f"{status}"
    )

    interval_rows.append({
        "interval_number": i + 1,
        "start_peak_seconds": float(peak_times[i]),
        "end_peak_seconds": float(peak_times[i + 1]),
        "interval_seconds": float(interval),
        "bpm": float(bpm),
        "status": status
    })


# =========================================================
# 6. WINDOW-BY-WINDOW REFERENCE ANALYSIS
# =========================================================

print("\n" + "=" * 80)
print("WINDOW-BY-WINDOW PPG ANALYSIS")
print("=" * 80)

print(
    f"{'Window':<10}"
    f"{'Time Range':<20}"
    f"{'Peaks':<10}"
    f"{'Reference BPM':<18}"
)

window_rows = []

for i, window in enumerate(windows):

    start = window["start_seconds"]
    end = window["end_seconds"]
    bpm = window["reference_bpm"]
    peak_count = window["peak_count"]

    bpm_text = (
        f"{bpm:.2f}"
        if bpm is not None
        else "Unavailable"
    )

    print(
        f"{i + 1:<10}"
        f"{start:.1f}-{end:.1f}s"
        f"{'':<8}"
        f"{peak_count:<10}"
        f"{bpm_text:<18}"
    )

    window_rows.append({
        "window_number": i + 1,
        "start_seconds": start,
        "end_seconds": end,
        "center_seconds": window["center_seconds"],
        "peak_count": peak_count,
        "reference_bpm": bpm
    })


# =========================================================
# 7. WINDOW QUALITY SUMMARY
# =========================================================

window_df = pd.DataFrame(window_rows)

valid_windows = window_df[
    window_df["reference_bpm"].notna()
]

print("\n" + "=" * 65)
print("WINDOW QUALITY SUMMARY")
print("=" * 65)

print("Total windows:", len(window_df))
print("Valid windows:", len(valid_windows))
print("Unavailable windows:",
      len(window_df) - len(valid_windows))

if not valid_windows.empty:

    values = valid_windows["reference_bpm"].to_numpy()

    print(
        "Median window BPM:",
        round(float(np.median(values)), 2)
    )

    print(
        "Minimum window BPM:",
        round(float(np.min(values)), 2)
    )

    print(
        "Maximum window BPM:",
        round(float(np.max(values)), 2)
    )


# =========================================================
# 8. SAVE CSV RESULTS
# =========================================================

window_path = (
    OUTPUT_DIR / f"{RECORDING}_ppg_windows.csv"
)

interval_path = (
    OUTPUT_DIR / f"{RECORDING}_peak_intervals.csv"
)

window_df.to_csv(
    window_path,
    index=False
)

pd.DataFrame(interval_rows).to_csv(
    interval_path,
    index=False
)

print("\nSAVED FILES")
print("-" * 55)
print("Window results:", window_path)
print("Peak intervals:", interval_path)


# =========================================================
# 9. VISUALIZE FIRST 20 SECONDS
# =========================================================

relative_time = timestamps - timestamps[0]

mask = relative_time <= PLOT_DURATION

visible_peaks = peak_times[
    (peak_times >= timestamps[0])
    & (peak_times <= timestamps[0] + PLOT_DURATION)
]

peak_indices = np.searchsorted(
    timestamps,
    visible_peaks
)

plt.figure(figsize=(15, 6))

plt.plot(
    relative_time[mask],
    filtered_signal[mask],
    label="Filtered PPG",
    linewidth=1.3
)

plt.scatter(
    relative_time[peak_indices],
    filtered_signal[peak_indices],
    color="red",
    label="Detected peaks",
    zorder=3
)

plt.xlabel("Time (seconds)")
plt.ylabel("Filtered PPG amplitude")

plt.title(
    f"PHYSIOVISION AI - PPG Peak Detection ({RECORDING})"
)

plt.legend()
plt.grid(True)
plt.tight_layout()

plot_path = OUTPUT_DIR / f"{RECORDING}_ppg_plot.png"

plt.savefig(
    plot_path,
    dpi=200,
    bbox_inches="tight"
)

plt.show()

print("\nPlot saved:", plot_path)

print("\n" + "=" * 65)
print("PPG INSPECTION COMPLETED")
print("=" * 65)

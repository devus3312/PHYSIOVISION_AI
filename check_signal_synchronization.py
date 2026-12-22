
from pathlib import Path
import numpy as np
import pandas as pd

from scipy.signal import butter, sosfiltfilt, detrend

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1")

RECORDINGS = [
    "5-gt", "6-gt", "7-gt", "8-gt",
    "10-gt", "11-gt", "12-gt", "after-exercise"
]

REGIONS = {
    "forehead": "forehead_G",
    "left_cheek": "left_cheek_G",
    "right_cheek": "right_cheek_G"
}

COMMON_FS = 25.0
WINDOW_SECONDS = 20
STEP_SECONDS = 10
MAX_LAG_SECONDS = 2.0

LOW_HZ = 0.7
HIGH_HZ = 3.0


def bandpass_filter(signal, fs):
    sos = butter(
        4,
        [LOW_HZ, HIGH_HZ],
        btype="bandpass",
        fs=fs,
        output="sos"
    )
    return sosfiltfilt(sos, signal)


def estimate_lag(ppg, rgb, fs):
    """
    Positive lag means RGB signal lags behind PPG.
    Negative lag means RGB signal leads PPG.
    Uses absolute correlation to allow for inverted pulse polarity.
    """

    max_lag = int(MAX_LAG_SECONDS * fs)
    best_lag = None
    best_corr = None

    for lag in range(-max_lag, max_lag + 1):

        if lag > 0:
            x = ppg[:-lag]
            y = rgb[lag:]
        elif lag < 0:
            x = ppg[-lag:]
            y = rgb[:lag]
        else:
            x = ppg
            y = rgb

        if len(x) < int(5 * fs):
            continue

        if np.std(x) < 1e-10 or np.std(y) < 1e-10:
            continue

        corr = np.corrcoef(x, y)[0, 1]

        if not np.isfinite(corr):
            continue

        if best_corr is None or abs(corr) > abs(best_corr):
            best_corr = corr
            best_lag = lag

    if best_lag is None:
        return np.nan, np.nan

    return best_lag / fs, best_corr


all_results = []

print("\nPHYSIOVISION AI - SIGNAL SYNCHRONIZATION ANALYSIS")
print("=" * 95)
print(f"Common sampling rate: {COMMON_FS} Hz")
print(f"Analysis window: {WINDOW_SECONDS} seconds")
print(f"Window step: {STEP_SECONDS} seconds")
print(f"Maximum lag searched: +/- {MAX_LAG_SECONDS} seconds")
print("Positive lag = RGB signal lags behind PPG.")

for recording in RECORDINGS:
    print(f"\n{'=' * 95}")
    print(f"RECORDING: {recording}")

    try:
        # Load contact PPG reference
        ppg_file = DATASET_ROOT / recording / "gtdump.xmp"
        ppg_data = pd.read_csv(ppg_file, header=None).to_numpy()

        ppg_times = ppg_data[:, 0].astype(float) / 1000.0
        ppg_signal = ppg_data[:, 3].astype(float)

        # Load facial RGB signals
        rgb_file = (
            PROJECT_ROOT / "results" / "all_recordings"
            / f"{recording}_rgb_signals.csv"
        )
        rgb_data = pd.read_csv(rgb_file)

        rgb_times = rgb_data["timestamp_seconds"].to_numpy(dtype=float)

        # Determine common time interval
        overlap_start = max(ppg_times[0], rgb_times[0])
        overlap_end = min(ppg_times[-1], rgb_times[-1])

        if overlap_end - overlap_start < WINDOW_SECONDS:
            raise ValueError("Insufficient common recording duration")

        # Construct common uniform time grid
        common_times = np.arange(
            overlap_start,
            overlap_end,
            1.0 / COMMON_FS
        )

        # Resample PPG using interpolation
        ppg_resampled = np.interp(
            common_times,
            ppg_times,
            ppg_signal
        )

        # Filter and detrend reference
        ppg_processed = bandpass_filter(
            detrend(ppg_resampled),
            COMMON_FS
        )

        # Generate analysis windows
        window_starts = np.arange(
            overlap_start,
            overlap_end - WINDOW_SECONDS + 1e-9,
            STEP_SECONDS
        )

        for region, green_column in REGIONS.items():

            # Resample facial green channel
            rgb_signal = rgb_data[green_column].to_numpy(dtype=float)

            rgb_resampled = np.interp(
                common_times,
                rgb_times,
                rgb_signal
            )

            rgb_processed = bandpass_filter(
                detrend(rgb_resampled),
                COMMON_FS
            )

            for window_number, start in enumerate(
                window_starts, start=1
            ):
                end = start + WINDOW_SECONDS

                mask = (
                    (common_times >= start) &
                    (common_times < end)
                )

                ppg_window = ppg_processed[mask]
                rgb_window = rgb_processed[mask]

                if len(ppg_window) < WINDOW_SECONDS * COMMON_FS * 0.95:
                    continue

                if np.std(ppg_window) < 1e-10:
                    continue

                if np.std(rgb_window) < 1e-10:
                    continue

                lag, correlation = estimate_lag(
                    ppg_window,
                    rgb_window,
                    COMMON_FS
                )

                result = {
                    "recording": recording,
                    "region": region,
                    "window_number": window_number,
                    "window_start_sec": start,
                    "window_end_sec": end,
                    "estimated_lag_sec": lag,
                    "correlation": correlation,
                    "absolute_correlation": (
                        abs(correlation)
                        if np.isfinite(correlation)
                        else np.nan
                    )
                }

                all_results.append(result)

        print(f"Common overlap: {overlap_start:.3f} - {overlap_end:.3f} sec")
        print(f"Windows analysed: {len(window_starts)}")
        print("Completed all three facial regions.")

    except Exception as error:
        print(f"ERROR: {error}")

# Save detailed results
output_dir = PROJECT_ROOT / "results" / "synchronization"
output_dir.mkdir(parents=True, exist_ok=True)

if all_results:
    details = pd.DataFrame(all_results)

    details_path = output_dir / "signal_synchronization_details.csv"
    details.to_csv(details_path, index=False)

    # Summarize lag estimates for each recording and region
    summary = (
        details.groupby(["recording", "region"])
        .agg(
            windows_analysed=("estimated_lag_sec", "count"),
            median_lag_sec=("estimated_lag_sec", "median"),
            mean_lag_sec=("estimated_lag_sec", "mean"),
            lag_std_sec=("estimated_lag_sec", "std"),
            median_absolute_correlation=(
                "absolute_correlation", "median"
            )
        )
        .reset_index()
    )

    summary_path = output_dir / "signal_synchronization_summary.csv"
    summary.to_csv(summary_path, index=False)

    print("\n" + "=" * 95)
    print("SIGNAL SYNCHRONIZATION ANALYSIS COMPLETED")

    print("\nSUMMARY:")
    print(summary.to_string(index=False))

    print(f"\nDetailed results: {details_path}")
    print(f"Summary results:  {summary_path}")

else:
    print("\nNo valid synchronization results were generated.")


import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks


class PPGReferenceAnalyzer:
    """
    Derives reference heart rate from the contact PPG waveform.

    Uses adaptive peak-height and prominence thresholds to
    reduce detection of small secondary waveform peaks.

    The sensor HR column is deliberately not used as the
    evaluation reference.
    """

    def __init__(
        self,
        min_bpm=42,
        max_bpm=180,
        window_seconds=10.0,
        step_seconds=5.0,
        prominence_factor=0.50,
        height_factor=0.25
    ):
        self.min_bpm = min_bpm
        self.max_bpm = max_bpm
        self.window_seconds = window_seconds
        self.step_seconds = step_seconds

        self.prominence_factor = prominence_factor
        self.height_factor = height_factor

    def analyze(self, timestamps, ppg_signal):

        timestamps = np.asarray(
            timestamps, dtype=np.float64
        )

        ppg_signal = np.asarray(
            ppg_signal, dtype=np.float64
        )

        # -------------------------------
        # 1. Input validation
        # -------------------------------

        if len(timestamps) != len(ppg_signal):
            raise ValueError(
                "Timestamps and PPG signal lengths differ."
            )

        if len(timestamps) < 10:
            raise ValueError(
                "Insufficient PPG samples."
            )

        if not np.all(np.isfinite(timestamps)):
            raise ValueError("Invalid timestamps.")

        if not np.all(np.isfinite(ppg_signal)):
            raise ValueError("Invalid PPG values.")

        time_differences = np.diff(timestamps)

        if np.any(time_differences <= 0):
            raise ValueError(
                "Timestamps must increase."
            )

        if self.min_bpm <= 0 or self.max_bpm <= self.min_bpm:
            raise ValueError("Invalid BPM limits.")

        if self.window_seconds <= 0 or self.step_seconds <= 0:
            raise ValueError("Invalid window settings.")

        # -------------------------------
        # 2. Sampling-rate calculation
        # -------------------------------

        sampling_rate = 1.0 / np.median(
            time_differences
        )

        if sampling_rate <= 2 * 3.0:
            raise ValueError(
                "Sampling rate is too low for the selected filter."
            )

        # -------------------------------
        # 3. Remove DC component
        # -------------------------------

        signal = ppg_signal - np.mean(ppg_signal)

        # -------------------------------
        # 4. Band-pass filtering
        # -------------------------------

        sos = butter(
            4,
            [0.7, 3.0],
            btype="bandpass",
            fs=sampling_rate,
            output="sos"
        )

        filtered_signal = sosfiltfilt(
            sos,
            signal
        )

        # -------------------------------
        # 5. Adaptive peak detection
        # -------------------------------

        signal_std = float(
            np.std(filtered_signal)
        )

        if signal_std <= 1e-10:
            raise ValueError(
                "PPG signal has insufficient variation."
            )

        # Minimum time between candidate peaks.
        minimum_distance = int(
            sampling_rate * 60.0 / self.max_bpm
        )

        # Adaptive thresholds based on signal variation.
        minimum_height = (
            self.height_factor * signal_std
        )

        minimum_prominence = (
            self.prominence_factor * signal_std
        )

        peaks, peak_properties = find_peaks(
            filtered_signal,
            distance=max(1, minimum_distance),
            height=minimum_height,
            prominence=minimum_prominence
        )

        peak_times = timestamps[peaks]

        peak_heights = peak_properties.get(
            "peak_heights",
            np.array([])
        )

        peak_prominences = peak_properties.get(
            "prominences",
            np.array([])
        )

        # -------------------------------
        # 6. Calculate window-wise BPM
        # -------------------------------

        results = []

        recording_start = timestamps[0]
        recording_end = timestamps[-1]

        window_start = recording_start

        while (
            window_start + self.window_seconds
            <= recording_end
        ):

            window_end = (
                window_start + self.window_seconds
            )

            selected_mask = (
                (peak_times >= window_start)
                & (peak_times <= window_end)
            )

            selected_peaks = peak_times[
                selected_mask
            ]

            bpm = None
            valid_interval_count = 0

            if len(selected_peaks) >= 3:

                intervals = np.diff(
                    selected_peaks
                )

                valid_intervals = intervals[
                    (intervals >= 60.0 / self.max_bpm)
                    & (intervals <= 60.0 / self.min_bpm)
                ]

                valid_interval_count = len(
                    valid_intervals
                )

                if len(valid_intervals) >= 2:

                    bpm = float(
                        60.0 / np.median(valid_intervals)
                    )

            results.append({
                "start_seconds": float(window_start),
                "end_seconds": float(window_end),
                "center_seconds": float(
                    (window_start + window_end) / 2.0
                ),
                "reference_bpm": bpm,
                "peak_count": int(len(selected_peaks)),
                "valid_interval_count": int(
                    valid_interval_count
                )
            })

            window_start += self.step_seconds

        # -------------------------------
        # 7. Return results
        # -------------------------------

        return {
            "sampling_rate": float(sampling_rate),
            "filtered_signal": filtered_signal,
            "peak_times": peak_times,
            "peak_heights": peak_heights,
            "peak_prominences": peak_prominences,
            "windows": results
        }

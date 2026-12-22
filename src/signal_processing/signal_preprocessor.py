
import numpy as np
from scipy import signal


class SignalPreprocessor:
    def __init__(
        self,
        sampling_rate=30.0,
        low_cutoff=0.7,
        high_cutoff=3.0,
        filter_order=4
    ):
        self.sampling_rate = sampling_rate
        self.low_cutoff = low_cutoff
        self.high_cutoff = high_cutoff
        self.filter_order = filter_order

        if not (0 < low_cutoff < high_cutoff):
            raise ValueError("Invalid filter cutoff frequencies.")

        if high_cutoff >= sampling_rate / 2:
            raise ValueError(
                "High cutoff must be below the Nyquist frequency."
            )

        self.sos = signal.butter(
            filter_order,
            [low_cutoff, high_cutoff],
            btype="bandpass",
            fs=sampling_rate,
            output="sos"
        )

    def validate_signal(self, raw_signal):
        raw_signal = np.asarray(raw_signal, dtype=np.float64)

        if raw_signal.ndim != 1:
            raise ValueError("Input signal must be one-dimensional.")

        if len(raw_signal) == 0:
            raise ValueError("Input signal is empty.")

        if not np.all(np.isfinite(raw_signal)):
            raise ValueError("Signal contains NaN or infinite values.")

        return raw_signal

    def detrend_signal(self, raw_signal):
        raw_signal = self.validate_signal(raw_signal)

        detrended = signal.detrend(
            raw_signal,
            type="linear"
        )

        return detrended

    def normalize_signal(self, raw_signal):
        raw_signal = self.validate_signal(raw_signal)

        mean_value = np.mean(raw_signal)
        std_value = np.std(raw_signal)

        if std_value < 1e-10:
            return np.zeros_like(raw_signal)

        normalized = (raw_signal - mean_value) / std_value

        return normalized

    def bandpass_filter(self, raw_signal):
        raw_signal = self.validate_signal(raw_signal)

        # Estimate a safe minimum length for zero-phase filtering.
        pad_length = 3 * (
            2 * len(self.sos) + 1
        )

        if len(raw_signal) <= pad_length:
            raise ValueError(
                f"Signal is too short for filtering. "
                f"Need more than {pad_length} samples; "
                f"received {len(raw_signal)}."
            )

        filtered = signal.sosfiltfilt(
            self.sos,
            raw_signal
        )

        return filtered

    def preprocess(self, raw_signal):
        raw_signal = self.validate_signal(raw_signal)

        detrended = self.detrend_signal(raw_signal)

        normalized = self.normalize_signal(detrended)

        filtered = self.bandpass_filter(normalized)

        return {
            "raw": raw_signal,
            "detrended": detrended,
            "normalized": normalized,
            "filtered": filtered
        }

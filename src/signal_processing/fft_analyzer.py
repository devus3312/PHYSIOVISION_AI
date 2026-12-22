
import numpy as np


class FFTAnalyzer:
    def __init__(
        self,
        sampling_rate=30.0,
        min_bpm=42,
        max_bpm=180
    ):
        self.sampling_rate = sampling_rate
        self.min_bpm = min_bpm
        self.max_bpm = max_bpm

        if sampling_rate <= 0:
            raise ValueError("Sampling rate must be positive.")

        if not (0 < min_bpm < max_bpm):
            raise ValueError("Invalid BPM range.")

        nyquist_bpm = (sampling_rate / 2) * 60

        if max_bpm >= nyquist_bpm:
            raise ValueError(
                "Maximum BPM must be below the Nyquist limit."
            )

    def estimate_heart_rate(self, filtered_signal):
        """
        Estimate the dominant pulse frequency using FFT.

        Input:
            Filtered one-dimensional signal.

        Output:
            Dictionary containing estimated BPM and spectrum.
        """

        values = np.asarray(
            filtered_signal,
            dtype=np.float64
        )

        if values.ndim != 1:
            raise ValueError("Signal must be one-dimensional.")

        if not np.all(np.isfinite(values)):
            raise ValueError("Signal contains invalid values.")

        if len(values) < self.sampling_rate * 5:
            raise ValueError(
                "At least 5 seconds of signal are required."
            )

        if np.std(values) < 1e-10:
            raise ValueError("Signal has insufficient variation.")

        # Remove any remaining DC component.
        values = values - np.mean(values)

        # Apply Hann window to reduce spectral leakage.
        window = np.hanning(len(values))
        windowed_signal = values * window

        # Calculate real-valued FFT.
        fft_values = np.fft.rfft(windowed_signal)

        frequencies = np.fft.rfftfreq(
            len(windowed_signal),
            d=1.0 / self.sampling_rate
        )

        amplitudes = np.abs(fft_values)

        # Restrict analysis to the expected heart-rate range.
        min_frequency = self.min_bpm / 60.0
        max_frequency = self.max_bpm / 60.0

        valid_indices = np.where(
            (frequencies >= min_frequency)
            & (frequencies <= max_frequency)
        )[0]

        if len(valid_indices) == 0:
            raise ValueError(
                "No FFT frequencies found in the selected BPM range."
            )

        peak_index = valid_indices[
            np.argmax(amplitudes[valid_indices])
        ]

        peak_frequency = frequencies[peak_index]

        # Refine the peak using parabolic interpolation.
        if 0 < peak_index < len(amplitudes) - 1:

            left = np.log(amplitudes[peak_index - 1] + 1e-12)
            center = np.log(amplitudes[peak_index] + 1e-12)
            right = np.log(amplitudes[peak_index + 1] + 1e-12)

            denominator = left - 2 * center + right

            if abs(denominator) > 1e-12:
                offset = 0.5 * (left - right) / denominator
                offset = np.clip(offset, -1, 1)

                frequency_resolution = (
                    self.sampling_rate / len(values)
                )

                peak_frequency += (
                    offset * frequency_resolution
                )

        estimated_bpm = peak_frequency * 60.0

        return {
            "bpm": float(estimated_bpm),
            "frequency_hz": float(peak_frequency),
            "frequencies": frequencies,
            "amplitudes": amplitudes
        }


import numpy as np


class CHROMMethod:
    """
    CHROM (Chrominance-based) method for rPPG signal extraction.

    Uses normalized RGB signals and chrominance projections
    to extract a pulse-related signal.
    """

    def __init__(
        self,
        sampling_rate=30.0,
        window_seconds=1.6
    ):
        self.sampling_rate = float(sampling_rate)
        self.window_seconds = float(window_seconds)

        if self.sampling_rate <= 0:
            raise ValueError(
                "Sampling rate must be positive."
            )

        if self.window_seconds <= 0:
            raise ValueError(
                "Window duration must be positive."
            )

        self.window_size = max(
            2,
            int(self.sampling_rate * self.window_seconds)
        )

    def extract(self, rgb_signals):
        """
        Extract a pulse-related signal using CHROM.

        Parameters:
            rgb_signals: Dictionary containing R, G and B arrays.

        Returns:
            One-dimensional CHROM pulse signal.
        """

        if not isinstance(rgb_signals, dict):
            raise TypeError(
                "RGB signals must be a dictionary."
            )

        for channel in ["R", "G", "B"]:
            if channel not in rgb_signals:
                raise ValueError(
                    f"{channel} channel is missing."
                )

        R = np.asarray(
            rgb_signals["R"], dtype=np.float64
        )

        G = np.asarray(
            rgb_signals["G"], dtype=np.float64
        )

        B = np.asarray(
            rgb_signals["B"], dtype=np.float64
        )

        if R.ndim != 1 or G.ndim != 1 or B.ndim != 1:
            raise ValueError(
                "RGB channels must be one-dimensional."
            )

        if not (len(R) == len(G) == len(B)):
            raise ValueError(
                "RGB channels must have equal lengths."
            )

        if len(R) < 2:
            raise ValueError(
                "Insufficient RGB samples."
            )

        if not all(
            np.all(np.isfinite(channel))
            for channel in [R, G, B]
        ):
            raise ValueError(
                "RGB signals contain invalid values."
            )

        rgb = np.column_stack((R, G, B))

        window_size = min(
            self.window_size,
            len(rgb)
        )

        step_size = max(
            1,
            window_size // 2
        )

        output = np.zeros(len(rgb), dtype=np.float64)
        weights = np.zeros(len(rgb), dtype=np.float64)

        for start in range(
            0,
            len(rgb) - window_size + 1,
            step_size
        ):

            end = start + window_size
            window = rgb[start:end].copy()

            # Normalize each colour channel.
            channel_means = np.mean(
                window, axis=0
            )

            if np.any(np.abs(channel_means) < 1e-8):
                continue

            normalized = (
                window / channel_means
            ) - 1.0

            r = normalized[:, 0]
            g = normalized[:, 1]
            b = normalized[:, 2]

            # CHROM chrominance projections.
            X = 3.0 * r - 2.0 * g
            Y = 1.5 * r + g - 1.5 * b

            std_y = np.std(Y)

            if std_y < 1e-8:
                continue

            alpha = np.std(X) / std_y

            pulse = X - alpha * Y

            # Remove window DC component.
            pulse -= np.mean(pulse)

            # Overlap-add with a Hann window.
            taper = np.hanning(window_size)

            if np.max(taper) > 0:
                output[start:end] += pulse * taper
                weights[start:end] += taper

        valid = weights > 1e-8

        if not np.any(valid):
            raise ValueError(
                "CHROM could not produce a valid signal."
            )

        result = np.zeros_like(output)
        result[valid] = (
            output[valid] / weights[valid]
        )

        # Interpolate any uncovered edge samples.
        valid_indices = np.flatnonzero(valid)

        if len(valid_indices) < 2:
            raise ValueError(
                "Insufficient valid CHROM windows."
            )

        result[~valid] = np.interp(
            np.flatnonzero(~valid),
            valid_indices,
            result[valid]
        )

        return result

    def extract_all_regions(self, rgb_data):
        """
        Extract CHROM signals from all available facial regions.
        """

        results = {}

        for region_name, channels in rgb_data.items():

            if channels is None:
                results[region_name] = None
                continue

            results[region_name] = self.extract(
                channels
            )

        return results


       
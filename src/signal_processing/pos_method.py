
import numpy as np


class POSMethod:
    def __init__(self, sampling_rate=30.0, window_seconds=1.6):
        self.sampling_rate = sampling_rate
        self.window_seconds = window_seconds

        if sampling_rate <= 0:
            raise ValueError("Sampling rate must be positive.")

        if window_seconds <= 0:
            raise ValueError("Window duration must be positive.")

        self.window_size = int(
            sampling_rate * window_seconds
        )

        if self.window_size < 2:
            raise ValueError("Window size is too small.")

    def extract(self, rgb_signals):
        """
        Extract a pulse-related signal using the POS method.

        Parameters:
            rgb_signals: Dictionary containing R, G and B arrays.

        Returns:
            One-dimensional POS signal.
        """

        for channel in ["R", "G", "B"]:
            if channel not in rgb_signals:
                raise ValueError(
                    f"{channel} channel is missing."
                )

        red = np.asarray(rgb_signals["R"], dtype=np.float64)
        green = np.asarray(rgb_signals["G"], dtype=np.float64)
        blue = np.asarray(rgb_signals["B"], dtype=np.float64)

        if not (
            red.ndim == 1
            and green.ndim == 1
            and blue.ndim == 1
        ):
            raise ValueError("RGB signals must be one-dimensional.")

        if not (len(red) == len(green) == len(blue)):
            raise ValueError("RGB signals must have equal lengths.")

        if not all(
            np.all(np.isfinite(channel))
            for channel in [red, green, blue]
        ):
            raise ValueError("RGB signals contain invalid values.")

        sample_count = len(red)

        if sample_count < self.window_size:
            raise ValueError(
                f"At least {self.window_size} samples are required "
                "for POS extraction."
            )

        rgb = np.column_stack((red, green, blue))

        step = max(1, self.window_size // 2)

        starts = list(
            range(0, sample_count - self.window_size + 1, step)
        )

        final_start = sample_count - self.window_size

        if starts[-1] != final_start:
            starts.append(final_start)

        output = np.zeros(sample_count, dtype=np.float64)
        counts = np.zeros(sample_count, dtype=np.float64)

        for start in starts:

            end = start + self.window_size
            window = rgb[start:end].copy()

            # Normalize RGB channels by their temporal means.
            channel_means = np.mean(window, axis=0)

            if np.any(np.abs(channel_means) < 1e-10):
                continue

            normalized_rgb = (
                window / channel_means
            ) - 1.0

            r = normalized_rgb[:, 0]
            g = normalized_rgb[:, 1]
            b = normalized_rgb[:, 2]

            # POS projection onto the plane orthogonal to skin tone.
            s1 = g - b
            s2 = -2.0 * r + g + b

            std_s2 = np.std(s2)

            if std_s2 < 1e-10:
                continue

            alpha = np.std(s1) / std_s2

            pos_signal = s1 + alpha * s2

            # Remove the window mean.
            pos_signal -= np.mean(pos_signal)

            output[start:end] += pos_signal
            counts[start:end] += 1.0

        valid = counts > 0

        if not np.any(valid):
            raise ValueError(
                "POS could not produce a valid signal."
            )

        output[valid] /= counts[valid]

        if not np.all(valid):
            output[~valid] = np.interp(
                np.flatnonzero(~valid),
                np.flatnonzero(valid),
                output[valid]
            )

        if np.std(output) < 1e-10:
            raise ValueError(
                "POS produced a near-constant signal."
            )

        return output

    def extract_all_regions(self, rgb_data):
        """
        Extract POS signals from all available facial regions.
        """

        results = {}

        for region_name, channels in rgb_data.items():

            if channels is None:
                results[region_name] = None
                continue

            results[region_name] = self.extract(channels)

        return results

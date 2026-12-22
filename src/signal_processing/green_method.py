
import numpy as np


class GreenMethod:
    def __init__(self):
        pass

    def extract(self, rgb_signals):
        """
        Extract the green-channel signal from facial RGB data.

        Parameters:
            rgb_signals: Dictionary containing R, G and B arrays.

        Returns:
            One-dimensional green-channel signal.
        """

        if "G" not in rgb_signals:
            raise ValueError("Green channel is missing.")

        green_signal = np.asarray(
            rgb_signals["G"],
            dtype=np.float64
        )

        if green_signal.ndim != 1:
            raise ValueError(
                "Green signal must be one-dimensional."
            )

        if len(green_signal) == 0:
            raise ValueError("Green signal is empty.")

        if not np.all(np.isfinite(green_signal)):
            raise ValueError(
                "Green signal contains invalid values."
            )

        return green_signal.copy()

    def extract_all_regions(self, rgb_data):
        """
        Extract green signals from all available facial regions.
        """

        results = {}

        for region_name, channels in rgb_data.items():

            if channels is None:
                results[region_name] = None
                continue

            results[region_name] = self.extract(channels)

        return results

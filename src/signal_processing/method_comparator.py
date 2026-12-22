
import numpy as np

from src.signal_processing.green_method import GreenMethod
from src.signal_processing.chrom_method import CHROMMethod
from src.signal_processing.pos_method import POSMethod
from src.signal_processing.signal_preprocessor import SignalPreprocessor
from src.signal_processing.fft_analyzer import FFTAnalyzer


class MethodComparator:
    """
    Compares GREEN, CHROM and POS rPPG methods
    across multiple facial regions.

    Each method is independently extracted,
    preprocessed and evaluated using FFT-based
    heart-rate estimation.
    """

    def __init__(
        self,
        sampling_rate=30.0,
        min_bpm=42,
        max_bpm=180,
        low_cutoff=0.7,
        high_cutoff=3.0,
        filter_order=4,
        window_seconds=1.6
    ):

        if sampling_rate <= 0:
            raise ValueError("Sampling rate must be positive.")

        if min_bpm >= max_bpm:
            raise ValueError("min_bpm must be lower than max_bpm.")

        self.sampling_rate = float(sampling_rate)

        # Initialize extraction methods.
        self.methods = {
            "GREEN": GreenMethod(),

            "CHROM": CHROMMethod(
                sampling_rate=self.sampling_rate,
                window_seconds=window_seconds
            ),

            "POS": POSMethod(
                sampling_rate=self.sampling_rate,
                window_seconds=window_seconds
            )
        }

        # Common preprocessing.
        self.preprocessor = SignalPreprocessor(
            sampling_rate=self.sampling_rate,
            low_cutoff=low_cutoff,
            high_cutoff=high_cutoff,
            filter_order=filter_order
        )

        # Common FFT analyzer.
        self.analyzer = FFTAnalyzer(
            sampling_rate=self.sampling_rate,
            min_bpm=min_bpm,
            max_bpm=max_bpm
        )

    # --------------------------------------------------
    # SIGNAL VALIDATION
    # --------------------------------------------------

    def _validate_rgb_signals(self, rgb_signals):

        if not isinstance(rgb_signals, dict):
            raise TypeError("RGB signals must be a dictionary.")

        required_channels = ("R", "G", "B")

        arrays = {}

        for channel in required_channels:

            if channel not in rgb_signals:
                raise ValueError(
                    f"Missing RGB channel: {channel}"
                )

            values = np.asarray(
                rgb_signals[channel],
                dtype=np.float64
            )

            if values.ndim != 1:
                raise ValueError(
                    f"{channel} channel must be one-dimensional."
                )

            if len(values) == 0:
                raise ValueError(
                    f"{channel} channel is empty."
                )

            if not np.all(np.isfinite(values)):
                raise ValueError(
                    f"{channel} channel contains invalid values."
                )

            arrays[channel] = values

        lengths = [
            len(arrays[channel])
            for channel in required_channels
        ]

        if len(set(lengths)) != 1:
            raise ValueError(
                "RGB channels must have equal sample counts."
            )

        minimum_samples = int(
            self.sampling_rate * 5
        )

        if lengths[0] < minimum_samples:
            raise ValueError(
                f"Insufficient samples: {lengths[0]}. "
                f"At least {minimum_samples} are required."
            )

        return arrays

    # --------------------------------------------------
    # METHOD EVALUATION
    # --------------------------------------------------

    def _evaluate_method(
        self,
        method_name,
        method,
        rgb_signals
    ):

        try:

            # 1. Extract rPPG signal.
            raw_signal = method.extract(rgb_signals)

            raw_signal = np.asarray(
                raw_signal,
                dtype=np.float64
            )

            if raw_signal.ndim != 1:
                raise ValueError(
                    "Extracted signal must be one-dimensional."
                )

            if len(raw_signal) == 0:
                raise ValueError(
                    "Extracted signal is empty."
                )

            if not np.all(np.isfinite(raw_signal)):
                raise ValueError(
                    "Extracted signal contains invalid values."
                )

            # 2. Preprocess signal.
            processed = self.preprocessor.preprocess(
                raw_signal
            )

            filtered_signal = np.asarray(
                processed["filtered"],
                dtype=np.float64
            )

            if not np.all(np.isfinite(filtered_signal)):
                raise ValueError(
                    "Filtered signal contains invalid values."
                )

            # 3. FFT heart-rate estimation.
            analysis = self.analyzer.estimate_heart_rate(
                filtered_signal
            )

            bpm = analysis["bpm"]

            if bpm is None or not np.isfinite(bpm):
                raise ValueError(
                    "Invalid heart-rate estimate."
                )

            return {
                "status": "success",
                "method": method_name,

                "bpm": float(bpm),

                "frequency_hz": analysis["frequency_hz"],

                "raw_signal": raw_signal,

                "detrended_signal": processed["detrended"],

                "normalized_signal": processed["normalized"],

                "filtered_signal": filtered_signal,

                "frequencies": analysis["frequencies"],

                "amplitudes": analysis["amplitudes"],

                "error": None
            }

        except Exception as error:

            return {
                "status": "failed",
                "method": method_name,

                "bpm": None,
                "frequency_hz": None,

                "raw_signal": None,
                "detrended_signal": None,
                "normalized_signal": None,
                "filtered_signal": None,

                "frequencies": None,
                "amplitudes": None,

                "error": str(error)
            }

    # --------------------------------------------------
    # COMPARE METHODS FOR ONE REGION
    # --------------------------------------------------

    def compare_region(self, rgb_signals):

        results = {}

        try:
            validated_signals = self._validate_rgb_signals(
                rgb_signals
            )

        except Exception as error:

            for method_name in self.methods:

                results[method_name] = {
                    "status": "failed",
                    "method": method_name,
                    "bpm": None,
                    "frequency_hz": None,
                    "raw_signal": None,
                    "detrended_signal": None,
                    "normalized_signal": None,
                    "filtered_signal": None,
                    "frequencies": None,
                    "amplitudes": None,
                    "error": str(error)
                }

            return results

        for method_name, method in self.methods.items():

            results[method_name] = self._evaluate_method(
                method_name,
                method,
                validated_signals
            )

        return results

    # --------------------------------------------------
    # COMPARE ALL FACIAL REGIONS
    # --------------------------------------------------

    def compare(self, rgb_data):

        if not isinstance(rgb_data, dict):
            raise TypeError(
                "RGB data must be a dictionary."
            )

        results = {
            "sampling_rate": self.sampling_rate,
            "regions": {}
        }

        for region_name, rgb_signals in rgb_data.items():

            if rgb_signals is None:

                results["regions"][region_name] = {
                    "status": "unavailable",
                    "methods": {}
                }

                continue

            region_results = self.compare_region(
                rgb_signals
            )

            successful_methods = sum(
                1
                for result in region_results.values()
                if result["status"] == "success"
            )

            results["regions"][region_name] = {
                "status": (
                    "success"
                    if successful_methods > 0
                    else "failed"
                ),

                "methods": region_results
            }

        return results

    # --------------------------------------------------
    # BPM SUMMARY
    # --------------------------------------------------

    @staticmethod
    def get_bpm_summary(results):

        summary = {}

        for region_name, region_data in (
            results.get("regions", {}).items()
        ):

            summary[region_name] = {}

            for method_name, method_data in (
                region_data.get("methods", {}).items()
            ):

                summary[region_name][method_name] = (
                    method_data.get("bpm")
                    if method_data.get("status") == "success"
                    else None
                )

        return summary

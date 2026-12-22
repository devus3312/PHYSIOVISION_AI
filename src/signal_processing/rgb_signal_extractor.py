
import numpy as np
from collections import deque


class RGBSignalExtractor:

    def __init__(self, max_samples=900):

        self.max_samples = max_samples

        self.regions = [
            "forehead",
            "left_cheek",
            "right_cheek"
        ]

        self.channels = ["R", "G", "B"]

        self.signal_history = {
            region: {
                channel: deque(maxlen=max_samples)
                for channel in self.channels
            }
            for region in self.regions
        }

        self.timestamp_history = {
            region: deque(maxlen=max_samples)
            for region in self.regions
        }

        # Diagnostics: count valid and rejected ROI samples without
        # changing the signal values or accepting invalid samples.
        self.sample_diagnostics = {
            region: {
                "valid": 0,
                "rejected": 0,
                "last_rejection": "none",
                "max_gap_seconds": 0.0,
            }
            for region in self.regions
        }

    def extract_signals(
        self,
        extracted_regions,
        timestamp_seconds=None
    ):

        results = {}

        for region_name in self.regions:

            region_data = extracted_regions.get(region_name)

            if region_data is None:
                self._record_rejection(region_name, "ROI missing")
                results[region_name] = None
                continue

            # New ROI format: image + exact binary mask.
            if isinstance(region_data, dict):

                roi = region_data.get("image")
                mask = region_data.get("mask")

            else:
                # Backward compatibility with the old image format.
                roi = region_data
                mask = None

            if (
                roi is None
                or not isinstance(roi, np.ndarray)
                or roi.size == 0
                or roi.ndim != 3
                or roi.shape[2] != 3
            ):
                self._record_rejection(region_name, "invalid ROI image")
                results[region_name] = None
                continue

            if mask is not None:

                if (
                    not isinstance(mask, np.ndarray)
                    or mask.shape != roi.shape[:2]
                ):
                    self._record_rejection(region_name, "invalid ROI mask")
                    results[region_name] = None
                    continue

                valid_mask = mask > 0

            else:
                # Legacy fallback only.
                valid_mask = np.any(roi > 0, axis=2)

            pixels = roi[valid_mask]

            if len(pixels) == 0:
                self._record_rejection(region_name, "empty ROI mask")
                results[region_name] = None
                continue

            # OpenCV image order: BGR.
            mean_bgr = np.mean(
                pixels.astype(np.float64),
                axis=0
            )

            mean_rgb = mean_bgr[::-1]

            signal_values = {
                "R": float(mean_rgb[0]),
                "G": float(mean_rgb[1]),
                "B": float(mean_rgb[2])
            }

            # Keep signal and timestamp histories synchronized.
            if timestamp_seconds is not None:

                timestamp = float(timestamp_seconds)

                if not np.isfinite(timestamp):
                    self._record_rejection(region_name, "invalid timestamp")
                    results[region_name] = None
                    continue

                timestamps = self.timestamp_history[region_name]
                if timestamps:
                    gap = timestamp - timestamps[-1]
                    if np.isfinite(gap) and gap > self.sample_diagnostics[region_name]["max_gap_seconds"]:
                        self.sample_diagnostics[region_name]["max_gap_seconds"] = float(gap)

                for channel in self.channels:
                    self.signal_history[region_name][channel].append(
                        signal_values[channel]
                    )

                self.timestamp_history[region_name].append(timestamp)

            else:

                for channel in self.channels:
                    self.signal_history[region_name][channel].append(
                        signal_values[channel]
                    )

            self.sample_diagnostics[region_name]["valid"] += 1
            results[region_name] = signal_values

        return results

    def _record_rejection(self, region_name, reason):
        diagnostic = self.sample_diagnostics[region_name]
        diagnostic["rejected"] += 1
        diagnostic["last_rejection"] = reason

    def get_diagnostics(self):
        return {
            region: values.copy()
            for region, values in self.sample_diagnostics.items()
        }

    def get_signals(self):

        signals = {}

        for region_name in self.regions:

            signals[region_name] = {}

            for channel in self.channels:

                signals[region_name][channel] = np.array(
                    self.signal_history[region_name][channel],
                    dtype=np.float64
                )

        return signals

    def get_timestamps(self, region_name=None):

        if region_name is not None:

            return np.array(
                self.timestamp_history[region_name],
                dtype=np.float64
            )

        return {
            region: np.array(
                self.timestamp_history[region],
                dtype=np.float64
            )
            for region in self.regions
        }

    def get_sampling_rate(self, region_name):

        timestamps = self.get_timestamps(region_name)

        if len(timestamps) < 2:
            return None

        intervals = np.diff(timestamps)

        intervals = intervals[
            np.isfinite(intervals) & (intervals > 0)
        ]

        if len(intervals) == 0:
            return None

        return float(1.0 / np.median(intervals))

    def get_sample_count(self):

        return {
            region: len(
                self.signal_history[region]["G"]
            )
            for region in self.regions
        }

    def reset(self):

        for region in self.regions:

            for channel in self.channels:
                self.signal_history[region][channel].clear()

            self.timestamp_history[region].clear()
            self.sample_diagnostics[region] = {
                "valid": 0,
                "rejected": 0,
                "last_rejection": "none",
                "max_gap_seconds": 0.0,
            }

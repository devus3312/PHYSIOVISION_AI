
import cv2
import numpy as np

from collections import deque
from scipy.signal import butter, sosfiltfilt


class QualityAssessor:

    REGIONS = [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]

    def __init__(
        self,
        history_size=30,
        sampling_rate=30.0,
        min_bpm=42,
        max_bpm=180
    ):

        self.previous_gray = None
        self.history_size = history_size
        self.sampling_rate = sampling_rate

        self.min_bpm = min_bpm
        self.max_bpm = max_bpm

        self.illumination_history = {
            region: deque(maxlen=history_size)
            for region in self.REGIONS
        }

        self.motion_history = {
            region: deque(maxlen=history_size)
            for region in self.REGIONS
        }

        self.signal_quality_history = {
            region: deque(maxlen=history_size)
            for region in self.REGIONS
        }

        self.weights = {
            "illumination": 0.20,
            "motion": 0.20,
            "visibility": 0.10,
            "stability": 0.10,
            "snr": 0.20,
            "pulse_strength": 0.10,
            "channel_consistency": 0.10
        }

    # ------------------------------------------
    # COMMON UTILITIES
    # ------------------------------------------

    @staticmethod
    def normalize_score(value):
        return float(np.clip(value, 0.0, 100.0))

    # ------------------------------------------
    # ILLUMINATION
    # ------------------------------------------

    def calculate_illumination(self, gray, mask):

        pixels = gray[mask > 0]

        if len(pixels) == 0:
            return 0.0

        mean_brightness = float(np.mean(pixels))

        clipped_pixels = np.sum(
            (pixels < 10) | (pixels > 245)
        )

        clipping_ratio = clipped_pixels / len(pixels)

        brightness_score = max(
            0.0,
            100.0 - abs(mean_brightness - 125.0) * 1.2
        )

        clipping_score = 100.0 * (1.0 - clipping_ratio)

        score = (
            0.7 * brightness_score
            + 0.3 * clipping_score
        )

        return self.normalize_score(score)

    # ------------------------------------------
    # MOTION
    # ------------------------------------------

    def calculate_motion(self, gray, mask):

        if self.previous_gray is None:
            return 100.0

        if self.previous_gray.shape != gray.shape:

            previous = cv2.resize(
                self.previous_gray,
                (gray.shape[1], gray.shape[0]),
                interpolation=cv2.INTER_AREA
            )

        else:
            previous = self.previous_gray

        difference = cv2.absdiff(gray, previous)

        pixels = difference[mask > 0]

        if len(pixels) == 0:
            return 0.0

        average_change = float(np.mean(pixels))

        score = 100.0 - average_change * 3.0

        return self.normalize_score(score)

    # ------------------------------------------
    # VISIBILITY
    # ------------------------------------------

    def calculate_visibility(self, landmarks, indices):

        if len(indices) == 0:
            return 0.0

        visible_count = 0

        for index in indices:

            if index >= len(landmarks):
                continue

            landmark = landmarks[index]

            x = landmark.x
            y = landmark.y

            if (
                x is not None
                and y is not None
                and np.isfinite(x)
                and np.isfinite(y)
                and 0.0 <= x <= 1.0
                and 0.0 <= y <= 1.0
            ):
                visible_count += 1

        return self.normalize_score(
            visible_count / len(indices) * 100.0
        )

    # ------------------------------------------
    # ILLUMINATION STABILITY
    # ------------------------------------------

    def calculate_stability(
        self,
        region_name,
        illumination_score
    ):

        history = self.illumination_history[region_name]

        history.append(illumination_score)

        if len(history) < 5:
            return 50.0

        variation = float(
            np.std(np.asarray(history, dtype=np.float64))
        )

        return self.normalize_score(
            100.0 - variation * 2.0
        )

    # ------------------------------------------
    # SIGNAL PREPARATION
    # ------------------------------------------

    def prepare_green_signal(self, rgb_data):

        if not isinstance(rgb_data, dict):
            return None

        green = rgb_data.get("G")

        if green is None:
            return None

        signal = np.asarray(
            green,
            dtype=np.float64
        )

        if signal.ndim != 1 or len(signal) < 90:
            return None

        if not np.all(np.isfinite(signal)):
            return None

        if np.std(signal) < 1e-8:
            return None

        # Remove slow baseline and DC component.
        signal = signal - np.mean(signal)

        return signal

    # ------------------------------------------
    # PULSE-BAND FILTERING
    # ------------------------------------------

    def filter_pulse_signal(self, signal):

        nyquist = self.sampling_rate / 2.0

        low_frequency = self.min_bpm / 60.0
        high_frequency = self.max_bpm / 60.0

        if high_frequency >= nyquist:
            return None

        try:

            sos = butter(
                4,
                [
                    low_frequency / nyquist,
                    high_frequency / nyquist
                ],
                btype="bandpass",
                output="sos"
            )

            filtered = sosfiltfilt(
                sos,
                signal
            )

            if not np.all(np.isfinite(filtered)):
                return None

            return filtered

        except (ValueError, FloatingPointError):
            return None

    # ------------------------------------------
    # SIGNAL TO NOISE RATIO
    # ------------------------------------------

    def calculate_snr(self, signal):

        if signal is None:
            return 0.0

        total_power = float(
            np.mean(signal ** 2)
        )

        if total_power <= 1e-12:
            return 0.0

        pulse_signal = self.filter_pulse_signal(signal)

        if pulse_signal is None:
            return 0.0

        pulse_power = float(
            np.mean(pulse_signal ** 2)
        )

        noise_power = max(
            total_power - pulse_power,
            1e-12
        )

        snr_db = 10.0 * np.log10(
            max(pulse_power, 1e-12) / noise_power
        )

        # Heuristic mapping from -10 dB to +10 dB.
        score = (
            (snr_db + 10.0) / 20.0
        ) * 100.0

        return self.normalize_score(score)

    # ------------------------------------------
    # PULSE BAND STRENGTH
    # ------------------------------------------

    def calculate_pulse_strength(self, signal):

        if signal is None:
            return 0.0

        filtered = self.filter_pulse_signal(signal)

        if filtered is None:
            return 0.0

        total_power = float(
            np.mean(signal ** 2)
        )

        pulse_power = float(
            np.mean(filtered ** 2)
        )

        if total_power <= 1e-12:
            return 0.0

        ratio = pulse_power / total_power

        return self.normalize_score(ratio * 100.0)

    # ------------------------------------------
    # RGB CHANNEL CONSISTENCY
    # ------------------------------------------

    def calculate_channel_consistency(self, rgb_data):

        if not isinstance(rgb_data, dict):
            return 0.0

        channels = []

        for channel in ["R", "G", "B"]:

            values = rgb_data.get(channel)

            if values is None:
                return 0.0

            values = np.asarray(
                values,
                dtype=np.float64
            )

            if (
                values.ndim != 1
                or len(values) < 90
                or not np.all(np.isfinite(values))
            ):
                return 0.0

            channels.append(values)

        lengths = [len(channel) for channel in channels]

        if len(set(lengths)) != 1:
            return 0.0

        normalized_channels = []

        for channel in channels:

            centered = channel - np.mean(channel)

            std = np.std(centered)

            if std < 1e-8:
                return 0.0

            normalized_channels.append(
                centered / std
            )

        correlations = []

        for first in range(3):

            for second in range(first + 1, 3):

                correlation = np.corrcoef(
                    normalized_channels[first],
                    normalized_channels[second]
                )[0, 1]

                if np.isfinite(correlation):
                    correlations.append(abs(float(correlation)))

        if not correlations:
            return 0.0

        return self.normalize_score(
            np.mean(correlations) * 100.0
        )

    # ------------------------------------------
    # SIGNAL QUALITY ASSESSMENT
    # ------------------------------------------

    def assess_signal_quality(self, rgb_data):

        signal = self.prepare_green_signal(rgb_data)

        if signal is None:

            return {
                "snr": 0.0,
                "pulse_strength": 0.0,
                "channel_consistency": 0.0,
                "signal_available": False
            }

        snr = self.calculate_snr(signal)

        pulse_strength = self.calculate_pulse_strength(
            signal
        )

        channel_consistency = (
            self.calculate_channel_consistency(rgb_data)
        )

        return {
            "snr": round(snr, 2),
            "pulse_strength": round(pulse_strength, 2),
            "channel_consistency": round(
                channel_consistency,
                2
            ),
            "signal_available": True
        }

    # ------------------------------------------
    # MAIN IMAGE QUALITY ASSESSMENT
    # ------------------------------------------

    def assess(self, frame, landmarks, roi_extractor):

        if frame is None or frame.size == 0:
            return {}

        gray = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2GRAY
        )

        height, width = gray.shape

        results = {}

        for region_name, indices in roi_extractor.regions.items():

            points = []

            for index in indices:

                if index >= len(landmarks):
                    continue

                landmark = landmarks[index]

                if not (
                    np.isfinite(landmark.x)
                    and np.isfinite(landmark.y)
                ):
                    continue

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                x = np.clip(x, 0, width - 1)
                y = np.clip(y, 0, height - 1)

                points.append([x, y])

            if len(points) < 3:

                results[region_name] = {
                    "illumination": 0.0,
                    "motion": 0.0,
                    "visibility": 0.0,
                    "stability": 0.0,
                    "snr": 0.0,
                    "pulse_strength": 0.0,
                    "channel_consistency": 0.0,
                    "signal_available": False,
                    "score": 0.0
                }

                continue

            points = np.array(
                points,
                dtype=np.int32
            )

            hull = cv2.convexHull(points)

            mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            cv2.fillConvexPoly(
                mask,
                hull,
                255
            )

            illumination = self.calculate_illumination(
                gray,
                mask
            )

            motion = self.calculate_motion(
                gray,
                mask
            )

            visibility = self.calculate_visibility(
                landmarks,
                indices
            )

            stability = self.calculate_stability(
                region_name,
                illumination
            )

            # Signal metrics are attached by the live processor
            # in the next integration step.
            signal_metrics = {
                "snr": 0.0,
                "pulse_strength": 0.0,
                "channel_consistency": 0.0,
                "signal_available": False
            }

            score = (
                illumination * self.weights["illumination"]
                + motion * self.weights["motion"]
                + visibility * self.weights["visibility"]
                + stability * self.weights["stability"]
            )

            results[region_name] = {
                "illumination": round(illumination, 2),
                "motion": round(motion, 2),
                "visibility": round(visibility, 2),
                "stability": round(stability, 2),
                **signal_metrics,
                "score": round(score, 2)
            }

        self.previous_gray = gray.copy()

        return results

    # ------------------------------------------
    # RESET
    # ------------------------------------------

    def reset(self):

        self.previous_gray = None

        for history in self.illumination_history.values():
            history.clear()

        for history in self.motion_history.values():
            history.clear()

        for history in self.signal_quality_history.values():
            history.clear()

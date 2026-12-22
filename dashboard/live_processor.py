import cv2
import time
import threading
import numpy as np

from types import SimpleNamespace
from streamlit_webrtc import VideoProcessorBase

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor
from src.signal_processing.rgb_signal_extractor import RGBSignalExtractor
from src.signal_processing.method_comparator import MethodComparator
from src.quality_assessment.quality_assessor import QualityAssessor


class LiveVideoProcessor(VideoProcessorBase):

    TARGET_FS = 30.0
    WINDOW_SECONDS = 10.0
    UPDATE_INTERVAL = 1.0
    QUALITY_UPDATE_INTERVAL = 1.0
    DETECTION_WIDTH = 640

    # Display settings
    DOT_STRIDE = 3
    DOT_RADIUS = 2
    DOT_COLOR = (0, 255, 90)

    # Landmark smoothing: higher = faster response, lower = smoother
    SMOOTHING_ALPHA = 0.45

    REGIONS = [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]

    REGION_COLORS = {
        "forehead": (0, 220, 255),
        "left_cheek": (0, 255, 100),
        "right_cheek": (255, 100, 0)
    }

    REGION_LABELS = {
        "forehead": "FOREHEAD",
        "left_cheek": "LEFT CHEEK",
        "right_cheek": "RIGHT CHEEK"
    }

    def __init__(self):

        self.lock = threading.Lock()

        self.detector = FaceDetector()
        self.roi_extractor = ROIExtractor()

        self.signal_extractor = RGBSignalExtractor(
            max_samples=900
        )

        self.quality_assessor = QualityAssessor(
            history_size=30
        )

        self.comparator = MethodComparator(
            sampling_rate=self.TARGET_FS,
            min_bpm=42,
            max_bpm=180
        )

        self.start_time = time.perf_counter()
        self.previous_update = self.start_time
        self.previous_quality_update = self.start_time
        self.last_timestamp_ms = -1

        self.frame_count = 0
        self.previous_fps_time = self.start_time
        self.latest_fps = 0.0

        self.latest_results = {}
        self.latest_quality = {}

        # Stores the actual signal inputs and method outputs used
        # for the most recent successful live BPM comparison.
        self.latest_signal_visualization = {
            "sampling_rate": self.TARGET_FS,
            "raw_rgb": {},
            "methods": {}
        }

        self.latest_status = "WARMING UP - 10 SECONDS"

        self.face_detected = False
        self.sample_count = 0

        self.frame_number = 0
        self.last_error = None

        self.smoothed_landmarks = None

        self._snapshot = {
            "face_detected": False,
            "status": self.latest_status,
            "bpm": {},
            "quality": {},
            "fps": 0.0,
            "samples": 0,
            "error": None,
            "signal_visualization": self.latest_signal_visualization.copy()
        }

    # --------------------------------------------------
    # LANDMARK SMOOTHING FOR DISPLAY ONLY
    # --------------------------------------------------

    def smooth_landmarks(self, landmarks):

        current = np.asarray(
            [[lm.x, lm.y, lm.z] for lm in landmarks],
            dtype=np.float32
        )

        if (
            self.smoothed_landmarks is None
            or self.smoothed_landmarks.shape != current.shape
        ):
            self.smoothed_landmarks = current.copy()

        else:
            alpha = self.SMOOTHING_ALPHA

            self.smoothed_landmarks = (
                alpha * current
                + (1.0 - alpha) * self.smoothed_landmarks
            )

        smoothed = []

        for x, y, z in self.smoothed_landmarks:

            smoothed.append(
                SimpleNamespace(
                    x=float(x),
                    y=float(y),
                    z=float(z)
                )
            )

        return smoothed

    # --------------------------------------------------
    # LANDMARK PIXEL COORDINATES
    # --------------------------------------------------

    def get_landmark_points(self, landmarks, width, height):

        points = []

        for landmark in landmarks:

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            x = int(np.clip(x, 0, width - 1))
            y = int(np.clip(y, 0, height - 1))

            points.append((x, y))

        return points

    # --------------------------------------------------
    # ROI OUTLINES
    # --------------------------------------------------

    def draw_regions(self, frame, landmarks):

        height, width = frame.shape[:2]

        for region_name, indices in self.roi_extractor.regions.items():

            points = []

            for index in indices:

                if index >= len(landmarks):
                    continue

                landmark = landmarks[index]

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                x = int(np.clip(x, 0, width - 1))
                y = int(np.clip(y, 0, height - 1))

                points.append([x, y])

            if len(points) < 3:
                continue

            hull = cv2.convexHull(
                np.asarray(points, dtype=np.int32)
            )

            color = self.REGION_COLORS[region_name]

            cv2.polylines(
                frame,
                [hull],
                True,
                color,
                2,
                cv2.LINE_AA
            )

            x, y, w, h = cv2.boundingRect(hull)

            cv2.putText(
                frame,
                self.REGION_LABELS[region_name],
                (x, max(20, y - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA
            )

        return frame

    # --------------------------------------------------
    # GREEN LANDMARK DOTS ONLY
    # No mesh. No connecting lines.
    # --------------------------------------------------

    def draw_landmark_dots(self, frame, landmarks):

        height, width = frame.shape[:2]

        for index in range(
            0,
            len(landmarks),
            self.DOT_STRIDE
        ):

            landmark = landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            if not (
                0 <= x < width
                and 0 <= y < height
            ):
                continue

            cv2.circle(
                frame,
                (x, y),
                self.DOT_RADIUS,
                self.DOT_COLOR,
                -1,
                cv2.LINE_AA
            )

        return frame

    # --------------------------------------------------
    # SIGNAL PREPARATION
    # --------------------------------------------------

    def prepare_uniform_signals(self):

        signals = self.signal_extractor.get_signals()

        timestamps_by_region = (
            self.signal_extractor.get_timestamps()
        )

        uniform_data = {}

        for region in self.REGIONS:

            timestamps = np.asarray(
                timestamps_by_region[region],
                dtype=float
            )

            channels = signals[region]

            if len(timestamps) < 2:
                return None, "Collecting signal samples..."

            if not np.all(np.isfinite(timestamps)):
                return None, "Invalid timestamps"

            if np.any(np.diff(timestamps) <= 0):
                return None, "Invalid timestamp order"

            latest_time = timestamps[-1]
            start_time = latest_time - self.WINDOW_SECONDS

            if timestamps[0] > start_time:
                return None, "WARMING UP - 10 SECONDS"

            mask = (
                (timestamps >= start_time)
                & (timestamps <= latest_time)
            )

            window_times = timestamps[mask]

            if len(window_times) < 2:
                return None, "Insufficient samples"

            intervals = np.diff(window_times)
            max_gap = float(np.max(intervals))

            # Provisional diagnostic threshold for a controlled live test.
            # Gaps remain reported; this does not establish signal validity.
            if max_gap > 0.45:
                return None, (
                    f"Signal gap - {region}: {max_gap:.3f}s "
                    f"between samples ({len(window_times)} samples)"
                )

            uniform_times = np.arange(
                start_time,
                latest_time,
                1.0 / self.TARGET_FS
            )

            if len(uniform_times) < 285:
                return None, "Incomplete signal window"

            uniform_channels = {}

            for channel in ["R", "G", "B"]:

                values = np.asarray(
                    channels[channel],
                    dtype=float
                )[mask]

                if not np.all(np.isfinite(values)):
                    return None, "Invalid RGB values"

                uniform_channels[channel] = np.interp(
                    uniform_times,
                    window_times,
                    values
                )

            uniform_data[region] = uniform_channels

        return uniform_data, None

    # --------------------------------------------------
    # HEART RATE ESTIMATION + SIGNAL VISUALIZATION DATA
    # --------------------------------------------------

    def estimate_heart_rates(self):

        uniform_data, error = self.prepare_uniform_signals()

        if error is not None:
            return None, error

        results = self.comparator.compare(uniform_data)

        summary = self.comparator.get_bpm_summary(results)

        # Preserve the exact uniform RGB inputs and the actual intermediate
        # outputs returned by GREEN, CHROM and POS for dashboard plotting.
        # Arrays are copied so later processing cannot mutate this snapshot.
        self.latest_signal_visualization = {
            "sampling_rate": self.TARGET_FS,
            "raw_rgb": {
                region: {
                    channel: np.asarray(values, dtype=float).copy()
                    for channel, values in channels.items()
                }
                for region, channels in uniform_data.items()
            },
            "methods": {
                region: {
                    method: {
                        key: (
                            np.asarray(value).copy()
                            if isinstance(value, (list, tuple, np.ndarray))
                            else value
                        )
                        for key, value in method_result.items()
                    }
                    for method, method_result
                    in region_result.get("methods", {}).items()
                }
                for region, region_result
                in results.get("regions", {}).items()
            }
        }

        return summary, None

    # --------------------------------------------------
    # FPS CALCULATION
    # --------------------------------------------------

    def update_fps(self):

        self.frame_count += 1

        now = time.perf_counter()

        elapsed = now - self.previous_fps_time

        if elapsed >= 1.0:

            self.latest_fps = self.frame_count / elapsed

            self.frame_count = 0
            self.previous_fps_time = now

    # --------------------------------------------------
    # STREAMLIT SNAPSHOT
    # --------------------------------------------------

    def update_snapshot(self):

        snapshot = {
            "face_detected": self.face_detected,
            "status": self.latest_status,
            "bpm": self.latest_results.copy(),
            "quality": {
                region: data.copy()
                for region, data in self.latest_quality.items()
            },
            "fps": self.latest_fps,
            "samples": self.sample_count,
            "error": self.last_error,
            "signal_visualization": self.latest_signal_visualization.copy()
        }

        with self.lock:
            self._snapshot = snapshot

    def get_snapshot(self):

        with self.lock:
            return self._snapshot.copy()

    # --------------------------------------------------
    # MAIN VIDEO PROCESSING
    # --------------------------------------------------

    def process_frame(self, video_frame):

        original_frame = video_frame.to_ndarray(
            format="bgr24"
        )

        original_frame = cv2.flip(
            original_frame,
            1
        )

        display_frame = original_frame.copy()

        current_time = time.perf_counter()

        elapsed_time = current_time - self.start_time

        timestamp_ms = max(
            0,
            int(elapsed_time * 1000)
        )

        self.frame_number += 1
        self.last_error = None

        try:

            # Detect on a smaller copy to reduce CPU load.
            # MediaPipe landmarks are normalized (0..1), so they remain
            # valid when applied to the original full-resolution frame.
            detection_frame = original_frame
            frame_height, frame_width = original_frame.shape[:2]

            if frame_width > self.DETECTION_WIDTH:

                detection_height = max(
                    1,
                    int(frame_height * self.DETECTION_WIDTH / frame_width)
                )

                detection_frame = cv2.resize(
                    original_frame,
                    (self.DETECTION_WIDTH, detection_height),
                    interpolation=cv2.INTER_AREA
                )

            timestamp_ms = max(
                self.last_timestamp_ms + 1,
                int(elapsed_time * 1000)
            )

            self.last_timestamp_ms = timestamp_ms

            landmarks = self.detector.detect_face(
                detection_frame,
                timestamp_ms
            )

            if landmarks is None:

                self.face_detected = False
                self.latest_status = "NO FACE DETECTED"
                self.latest_quality = {}
                self.latest_results = {}

                # Clear stale signal plots when face tracking is lost.
                self.latest_signal_visualization = {
                    "sampling_rate": self.TARGET_FS,
                    "raw_rgb": {},
                    "methods": {}
                }

                self.signal_extractor.reset()
                self.quality_assessor.reset()
                self.sample_count = 0
                self.previous_quality_update = current_time

                self.smoothed_landmarks = None

                cv2.putText(
                    display_frame,
                    "NO FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            else:

                self.face_detected = True

                # Use original frame and original landmarks
                # for physiological signal extraction.
                extracted_regions = (
                    self.roi_extractor.extract_regions(
                        original_frame,
                        landmarks
                    )
                )

                self.signal_extractor.extract_signals(
                    extracted_regions,
                    timestamp_seconds=elapsed_time
                )

                self.sample_count = (
                    self.signal_extractor.get_sample_count()[
                        "forehead"
                    ]
                )

                # Quality assessment is expensive. Run it once per second,
                # not on every camera frame. Keep the last result visible.
                if (
                    current_time - self.previous_quality_update
                    >= self.QUALITY_UPDATE_INTERVAL
                ):

                    self.previous_quality_update = current_time

                    try:

                        self.latest_quality = self.quality_assessor.assess(
                            original_frame,
                            landmarks,
                            self.roi_extractor
                        )

                    except Exception as error:

                        self.last_error = f"Quality assessment: {error}"

                # Smooth landmarks only for visualisation.
                display_landmarks = self.smooth_landmarks(
                    landmarks
                )

                # Draw ROI outlines.
                display_frame = self.draw_regions(
                    display_frame,
                    display_landmarks
                )

                # Draw green dots only.
                display_frame = self.draw_landmark_dots(
                    display_frame,
                    display_landmarks
                )

                cv2.putText(
                    display_frame,
                    "FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 90),
                    2
                )

                # Update heart rate estimates once per second.
                if (
                    current_time - self.previous_update
                    >= self.UPDATE_INTERVAL
                ):

                    try:

                        results, error = (
                            self.estimate_heart_rates()
                        )

                        if error is None:

                            self.latest_results = results

                            self.latest_status = (
                                "PROVISIONAL ESTIMATES"
                            )

                        else:

                            self.latest_status = error

                    except Exception as error:

                        self.latest_status = (
                            f"Signal processing error: {error}"
                        )

                    self.previous_update = current_time

        except Exception as error:

            self.latest_status = (
                f"Video processing error: {error}"
            )

            self.last_error = str(error)

        # FPS and frame information.
        self.update_fps()

        cv2.putText(
            display_frame,
            f"FPS: {self.latest_fps:.1f}",
            (display_frame.shape[1] - 130, 35),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1
        )

        cv2.putText(
            display_frame,
            f"RGB SAMPLES: {self.sample_count}",
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (255, 255, 255),
            1
        )

        self.update_snapshot()

        return video_frame.from_ndarray(
            display_frame,
            format="bgr24"
        )

    # --------------------------------------------------
    # REQUIRED WEBRTC CALLBACK
    # --------------------------------------------------

    def recv(self, video_frame):

        return self.process_frame(video_frame)

    # --------------------------------------------------
    # CLEANUP
    # --------------------------------------------------

    def stop(self):

        if self.detector is not None:

            self.detector.close()
            self.detector = None
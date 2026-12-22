
import cv2
import time
import numpy as np

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor
from src.signal_processing.rgb_signal_extractor import RGBSignalExtractor
from src.signal_processing.method_comparator import MethodComparator
from src.quality_assessment.quality_assessor import QualityAssessor


# ==========================================
# CONFIGURATION
# ==========================================

TARGET_FS = 30.0
WINDOW_SECONDS = 10.0
UPDATE_INTERVAL = 1.0

REGIONS = [
    "forehead",
    "left_cheek",
    "right_cheek"
]

METHODS = ["GREEN", "CHROM", "POS"]

REGION_COLORS = {
    "forehead": (0, 220, 255),
    "left_cheek": (0, 255, 100),
    "right_cheek": (255, 0, 0)
}

REGION_LABELS = {
    "forehead": "FOREHEAD",
    "left_cheek": "LEFT CHEEK",
    "right_cheek": "RIGHT CHEEK"
}


# ==========================================
# QUALITY CLASSIFICATION
# ==========================================

def classify_quality(score):

    if score >= 80:
        return "GOOD", (0, 255, 0)

    elif score >= 50:
        return "MODERATE", (0, 220, 255)

    return "POOR", (0, 0, 255)


# ==========================================
# DRAW FULL FACIAL MESH
# ==========================================

def draw_face_mesh(frame, landmarks):

    height, width = frame.shape[:2]

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)

        points.append((x, y))

    if len(points) < 3:
        return frame

    x_values = [p[0] for p in points]
    y_values = [p[1] for p in points]

    left = max(0, min(x_values) - 2)
    top = max(0, min(y_values) - 2)
    right = min(width - 1, max(x_values) + 2)
    bottom = min(height - 1, max(y_values) + 2)

    if right <= left or bottom <= top:
        return frame

    subdiv = cv2.Subdiv2D(
        (left, top, right - left + 1, bottom - top + 1)
    )

    inserted_points = set()

    for point in points:

        if point in inserted_points:
            continue

        try:
            subdiv.insert(point)
            inserted_points.add(point)
        except cv2.error:
            continue

    triangles = subdiv.getTriangleList()

    for triangle in triangles:

        vertices = np.array(
            triangle,
            dtype=np.float32
        ).reshape(3, 2)

        triangle_points = [
            (int(round(x)), int(round(y)))
            for x, y in vertices
        ]

        if not all(
            left <= x <= right and top <= y <= bottom
            for x, y in triangle_points
        ):
            continue

        cv2.polylines(
            frame,
            [np.array(triangle_points, dtype=np.int32)],
            True,
            (0, 255, 0),
            1,
            cv2.LINE_AA
        )

    for x, y in points:

        cv2.circle(
            frame,
            (x, y),
            1,
            (0, 255, 0),
            -1,
            cv2.LINE_AA
        )

    return frame


# ==========================================
# DRAW FACIAL ROIs
# ==========================================

def draw_regions(frame, landmarks, roi_extractor):

    height, width = frame.shape[:2]

    overlay = frame.copy()

    for region_name, indices in roi_extractor.regions.items():

        points = []

        for index in indices:

            landmark = landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            x = np.clip(x, 0, width - 1)
            y = np.clip(y, 0, height - 1)

            points.append([x, y])

        points = np.array(points, dtype=np.int32)

        hull = cv2.convexHull(points)

        cv2.fillConvexPoly(
            overlay,
            hull,
            REGION_COLORS[region_name]
        )

    frame = cv2.addWeighted(
        overlay,
        0.20,
        frame,
        0.80,
        0
    )

    frame = draw_face_mesh(frame, landmarks)

    for region_name, indices in roi_extractor.regions.items():

        points = []

        for index in indices:

            landmark = landmarks[index]

            x = int(landmark.x * width)
            y = int(landmark.y * height)

            x = np.clip(x, 0, width - 1)
            y = np.clip(y, 0, height - 1)

            points.append([x, y])

        hull = cv2.convexHull(
            np.array(points, dtype=np.int32)
        )

        color = REGION_COLORS[region_name]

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
            REGION_LABELS[region_name],
            (x, max(20, y - 8)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2
        )

    return frame


# ==========================================
# DRAW QUALITY PANEL
# ==========================================

def draw_quality_panel(frame, quality_results):

    height, width = frame.shape[:2]

    panel_x = max(10, width - 265)
    panel_y = 115

    panel_width = min(250, width - panel_x - 10)
    panel_height = 390

    overlay = frame.copy()

    cv2.rectangle(
        overlay,
        (panel_x, panel_y),
        (panel_x + panel_width, panel_y + panel_height),
        (20, 20, 20),
        -1
    )

    frame = cv2.addWeighted(
        overlay,
        0.78,
        frame,
        0.22,
        0
    )

    cv2.putText(
        frame,
        "SIGNAL QUALITY",
        (panel_x + 10, panel_y + 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2
    )

    if not quality_results:

        cv2.putText(
            frame,
            "Waiting for data...",
            (panel_x + 10, panel_y + 55),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (180, 180, 180),
            1
        )

        return frame

    y = panel_y + 55

    for region in REGIONS:

        data = quality_results.get(region)

        if data is None:
            continue

        score = data["score"]

        label, color = classify_quality(score)

        cv2.putText(
            frame,
            REGION_LABELS[region],
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            REGION_COLORS[region],
            1
        )

        y += 23

        cv2.putText(
            frame,
            f"Score: {score:.1f}/100  {label}",
            (panel_x + 10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.39,
            color,
            1
        )

        y += 20

        components = [
            ("Illumination", data["illumination"]),
            ("Motion", data["motion"]),
            ("Visibility", data["visibility"]),
            ("Stability", data["stability"])
        ]

        for name, value in components:

            cv2.putText(
                frame,
                f"{name}: {value:.1f}",
                (panel_x + 16, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.34,
                (220, 220, 220),
                1
            )

            y += 17

        y += 9

    return frame


# ==========================================
# RESAMPLE RGB SIGNALS
# ==========================================

def prepare_uniform_signals(signal_extractor):

    signals = signal_extractor.get_signals()

    timestamps_by_region = (
        signal_extractor.get_timestamps()
    )

    uniform_data = {}

    for region in REGIONS:

        timestamps = timestamps_by_region[region]

        channels = signals[region]

        if len(timestamps) < 2:
            return None, f"{region}: insufficient timestamps"

        if any(
            len(channels[channel]) != len(timestamps)
            for channel in ["R", "G", "B"]
        ):
            return None, f"{region}: RGB/timestamp mismatch"

        if not np.all(np.isfinite(timestamps)):
            return None, f"{region}: invalid timestamps"

        if np.any(np.diff(timestamps) <= 0):
            return None, f"{region}: invalid timestamp order"

        latest_time = timestamps[-1]
        start_time = latest_time - WINDOW_SECONDS

        if timestamps[0] > start_time:
            return None, "WARMING UP - 10 SECONDS"

        mask = (
            (timestamps >= start_time)
            & (timestamps <= latest_time)
        )

        window_times = timestamps[mask]

        if len(window_times) < 2:
            return None, f"{region}: insufficient samples"

        if np.max(np.diff(window_times)) > 0.25:
            return None, f"{region}: signal gap detected"

        uniform_times = np.arange(
            start_time,
            latest_time,
            1.0 / TARGET_FS
        )

        if len(uniform_times) < 285:
            return None, f"{region}: incomplete window"

        uniform_channels = {}

        for channel in ["R", "G", "B"]:

            values = channels[channel][mask]

            if not np.all(np.isfinite(values)):
                return None, f"{region}: invalid {channel} values"

            uniform_channels[channel] = np.interp(
                uniform_times,
                window_times,
                values
            )

        uniform_data[region] = uniform_channels

    return uniform_data, None


# ==========================================
# HEART RATE ESTIMATION
# ==========================================

def estimate_heart_rates(comparator, signal_extractor):

    uniform_data, error = prepare_uniform_signals(
        signal_extractor
    )

    if error is not None:
        return None, error

    results = comparator.compare(uniform_data)

    summary = comparator.get_bpm_summary(results)

    return summary, None


# ==========================================
# DRAW BPM PANEL
# ==========================================

def draw_results(frame, bpm_results, status):

    x = 15
    y = 140

    cv2.putText(
        frame,
        "LIVE HEART RATE",
        (x, y),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (255, 255, 255),
        2
    )

    y += 28

    if status != "PROVISIONAL ESTIMATES":

        cv2.putText(
            frame,
            status[:35],
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 220, 255),
            1
        )

        return frame

    for region in REGIONS:

        y += 20

        cv2.putText(
            frame,
            REGION_LABELS[region],
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            REGION_COLORS[region],
            1
        )

        y += 20

        for method in METHODS:

            bpm = bpm_results.get(
                region, {}
            ).get(method)

            label = (
                f"{method}: {bpm:.1f} BPM"
                if bpm is not None and np.isfinite(bpm)
                else f"{method}: --"
            )

            cv2.putText(
                frame,
                label,
                (x + 10, y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.38,
                (0, 255, 0) if bpm is not None else (180, 180, 180),
                1
            )

            y += 18

    return frame


# ==========================================
# MAIN
# ==========================================

def main():

    camera = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    detector = None

    roi_extractor = ROIExtractor()

    signal_extractor = RGBSignalExtractor(
        max_samples=900
    )

    quality_assessor = QualityAssessor(
        history_size=30
    )

    comparator = MethodComparator(
        sampling_rate=TARGET_FS,
        min_bpm=42,
        max_bpm=180
    )

    start_time = time.perf_counter()

    previous_update = start_time
    previous_fps_time = start_time

    frame_count = 0
    fps = 0.0

    latest_results = None
    latest_quality = None

    display_status = "WARMING UP - 10 SECONDS"

    print("\n======================================")
    print("       PHYSIOVISION AI")
    print("       LIVE MONITORING")
    print("======================================")
    print("Facial mesh: ACTIVE")
    print("ROI extraction: ACTIVE")
    print("RGB collection: ACTIVE")
    print("Quality assessment: ACTIVE")
    print("Methods: GREEN | CHROM | POS")
    print("Press Q to stop.\n")

    try:

        detector = FaceDetector()

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            current_time = time.perf_counter()

            elapsed_time = current_time - start_time

            timestamp_ms = int(elapsed_time * 1000)

            landmarks = detector.detect_face(
                frame,
                timestamp_ms
            )

            if landmarks is not None:

                extracted_regions = roi_extractor.extract_regions(
                    frame,
                    landmarks
                )

                signal_extractor.extract_signals(
                    extracted_regions,
                    timestamp_seconds=elapsed_time
                )

                # Assess all three facial regions.
                latest_quality = quality_assessor.assess(
                    frame,
                    landmarks,
                    roi_extractor
                )

                frame = draw_regions(
                    frame,
                    landmarks,
                    roi_extractor
                )

                cv2.putText(
                    frame,
                    "FACE DETECTED",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 255, 0),
                    2
                )

                counts = signal_extractor.get_sample_count()

                cv2.putText(
                    frame,
                    f"RGB SAMPLES: {counts['forehead']}",
                    (15, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (255, 255, 255),
                    1
                )

                if current_time - previous_update >= UPDATE_INTERVAL:

                    latest_results, error = estimate_heart_rates(
                        comparator,
                        signal_extractor
                    )

                    display_status = (
                        "PROVISIONAL ESTIMATES"
                        if error is None
                        else error
                    )

                    previous_update = current_time

            else:

                display_status = "NO FACE DETECTED"

                latest_quality = None

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.62,
                    (0, 0, 255),
                    2
                )

            # Draw BPM and quality panels.
            frame = draw_results(
                frame,
                latest_results or {},
                display_status
            )

            frame = draw_quality_panel(
                frame,
                latest_quality
            )

            # FPS calculation.
            frame_count += 1

            fps_elapsed = current_time - previous_fps_time

            if fps_elapsed >= 1.0:

                fps = frame_count / fps_elapsed

                frame_count = 0

                previous_fps_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (frame.shape[1] - 120, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 255, 255),
                1
            )

            cv2.putText(
                frame,
                "PHYSIOVISION AI | RESEARCH PROTOTYPE",
                (15, frame.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.40,
                (255, 255, 255),
                1
            )

            cv2.imshow(
                "PHYSIOVISION AI - Live Quality Monitoring",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        if detector is not None:
            detector.close()

        camera.release()

        cv2.destroyAllWindows()

    # ======================================
    # FINAL SUMMARY
    # ======================================

    print("\n======================================")
    print("       LIVE MONITORING SUMMARY")
    print("======================================")

    if latest_results is not None:

        for region in REGIONS:

            print(f"\n{region.upper()}")

            for method in METHODS:

                bpm = latest_results.get(
                    region, {}
                ).get(method)

                print(
                    f"{method}: {bpm:.2f} BPM"
                    if bpm is not None
                    else f"{method}: unavailable"
                )

    else:

        print("No complete BPM estimates available.")

    if latest_quality:

        print("\nQUALITY ASSESSMENT:")

        for region, data in latest_quality.items():

            label, _ = classify_quality(data["score"])

            print(
                f"{region}: {data['score']:.2f}/100 ({label})"
            )

            print(
                f"  Illumination: {data['illumination']}"
            )

            print(
                f"  Motion: {data['motion']}"
            )

            print(
                f"  Visibility: {data['visibility']}"
            )

            print(
                f"  Stability: {data['stability']}"
            )

    print("\nLive monitoring stopped.")
    print("Quality scores are heuristic diagnostics.")
    print("BPM estimates are provisional, not clinically validated.")


if __name__ == "__main__":
    main()


import cv2
import time
import numpy as np

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor


# ==========================================
# VISUALIZATION SETTINGS
# ==========================================

REGION_COLORS = {
    "forehead": (0, 220, 255),       # Yellow
    "left_cheek": (0, 255, 100),     # Green
    "right_cheek": (255, 120, 0),    # Blue/orange in BGR
}

REGION_LABELS = {
    "forehead": "FOREHEAD",
    "left_cheek": "LEFT CHEEK",
    "right_cheek": "RIGHT CHEEK",
}


# ==========================================
# DRAW FACIAL REGIONS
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

        points = np.array(
            points,
            dtype=np.int32
        )

        hull = cv2.convexHull(points)

        color = REGION_COLORS[region_name]

        # Fill ROI with transparent color
        cv2.fillConvexPoly(
            overlay,
            hull,
            color
        )

        # Draw ROI boundary
        cv2.polylines(
            frame,
            [hull],
            True,
            color,
            2
        )

        # Draw landmark points
        for point in points:

            cv2.circle(
                frame,
                tuple(point),
                3,
                color,
                -1
            )

        # Place region label
        x, y, w, h = cv2.boundingRect(hull)

        label_y = max(20, y - 8)

        cv2.putText(
            frame,
            REGION_LABELS[region_name],
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            color,
            2
        )

    # Blend transparent ROI overlays
    frame = cv2.addWeighted(
        overlay,
        0.25,
        frame,
        0.75,
        0
    )

    return frame


# ==========================================
# LIVE WEBCAM APPLICATION
# ==========================================

def main():

    print("\n========================================")
    print("          PHYSIOVISION AI")
    print("       LIVE ROI VISUALIZATION")
    print("========================================")

    camera = cv2.VideoCapture(
        0,
        cv2.CAP_DSHOW
    )

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = None
    roi_extractor = ROIExtractor()

    start_time = time.perf_counter()
    previous_time = start_time

    fps = 0.0
    frame_count = 0

    try:

        detector = FaceDetector()

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            landmarks = detector.detect_face(
                frame,
                timestamp_ms
            )

            if landmarks is not None:

                # Extract actual ROI images
                extracted_regions = (
                    roi_extractor.extract_regions(
                        frame,
                        landmarks
                    )
                )

                # Draw visual ROI boundaries
                frame = draw_regions(
                    frame,
                    landmarks,
                    roi_extractor
                )

                cv2.putText(
                    frame,
                    "FACE DETECTED",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    "3 FACIAL ROIs TRACKED",
                    (20, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 255),
                    1
                )

            else:

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            # FPS calculation
            frame_count += 1

            current_time = time.perf_counter()
            elapsed = current_time - previous_time

            if elapsed >= 1.0:

                fps = frame_count / elapsed
                frame_count = 0
                previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (frame.shape[1] - 120, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "PHYSIOVISION AI",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "PHYSIOVISION AI - Live ROI Tracking",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    finally:

        if detector is not None:
            detector.close()

        camera.release()
        cv2.destroyAllWindows()

    print("\nLive ROI visualization stopped.")


if __name__ == "__main__":
    main()

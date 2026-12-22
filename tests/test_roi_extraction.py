
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import mediapipe as mp

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor
from src.quality_assessment.quality_assessor import QualityAssessor


# ROI colours in BGR
ROI_COLORS = {
    "forehead": (0, 255, 255),
    "left_cheek": (0, 220, 80),
    "right_cheek": (255, 130, 30)
}

# Selected landmarks for visible dots
KEY_LANDMARKS = [
    10, 151, 9, 8, 168, 6, 197, 195,
    33, 133, 159, 145, 362, 263, 386, 374,
    1, 2, 4, 5, 98, 327,
    61, 291, 0, 17,
    127, 234, 93, 132, 58, 172,
    356, 454, 323, 361, 288, 397,
    152, 176, 148, 377, 400
]

FACE_OVAL = [
    10, 338, 297, 332, 284, 251, 389, 356,
    454, 323, 361, 288, 397, 365, 379, 378,
    400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21,
    54, 103, 67, 109
]

FACE_CONNECTIONS = (
    mp.tasks.vision.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION
)


def landmark_points(landmarks, width, height):

    points = []

    for landmark in landmarks:

        x = int(landmark.x * width)
        y = int(landmark.y * height)

        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)

        points.append([x, y])

    return np.array(points, dtype=np.int32)


def draw_facial_mesh(image, landmarks):

    height, width = image.shape[:2]
    points = landmark_points(landmarks, width, height)

    # Draw connected facial mesh
    for connection in FACE_CONNECTIONS:

        start = points[connection.start]
        end = points[connection.end]

        cv2.line(
            image,
            tuple(start),
            tuple(end),
            (255, 190, 0),
            1,
            cv2.LINE_AA
        )

    # Draw selected landmark dots
    for index in KEY_LANDMARKS:

        if index < len(points):

            x, y = points[index]

            cv2.circle(
                image,
                (int(x), int(y)),
                2,
                (255, 255, 255),
                -1,
                cv2.LINE_AA
            )

    return points


def get_quality_color(score):

    if score >= 75:
        return (0, 200, 0)       # Green

    elif score >= 45:
        return (0, 220, 255)     # Yellow

    else:
        return (0, 0, 255)       # Red


def draw_roi_regions(image, points, roi_extractor):

    overlay = image.copy()

    for region_name, indices in roi_extractor.regions.items():

        region_points = points[indices]
        hull = cv2.convexHull(region_points)

        color = ROI_COLORS[region_name]

        cv2.fillConvexPoly(
            overlay,
            hull,
            color
        )

        cv2.polylines(
            image,
            [hull],
            True,
            color,
            2,
            cv2.LINE_AA
        )

        x, y, w, h = cv2.boundingRect(hull)

        cv2.putText(
            image,
            region_name.replace("_", " ").upper(),
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA
        )

    image[:] = cv2.addWeighted(
        overlay, 0.22,
        image, 0.78,
        0
    )


def create_quality_map(frame, landmarks, roi_extractor, scores):

    height, width = frame.shape[:2]

    points = landmark_points(
        landmarks,
        width,
        height
    )

    # Create face-only mask
    face_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    face_outline = points[FACE_OVAL]

    cv2.fillPoly(
        face_mask,
        [face_outline],
        255
    )

    # Keep original face appearance
    quality_view = cv2.bitwise_and(
        frame,
        frame,
        mask=face_mask
    )

    overlay = quality_view.copy()

    # Colour each ROI according to its calculated score
    for region_name, indices in roi_extractor.regions.items():

        region_points = points[indices]
        hull = cv2.convexHull(region_points)

        score = scores[region_name]["score"]
        color = get_quality_color(score)

        cv2.fillConvexPoly(
            overlay,
            hull,
            color
        )

        cv2.polylines(
            quality_view,
            [hull],
            True,
            color,
            2,
            cv2.LINE_AA
        )

        x, y, w, h = cv2.boundingRect(hull)

        label = f"{region_name.replace('_', ' ').upper()}: {score:.0f}"

        cv2.putText(
            quality_view,
            label,
            (x, max(y - 8, 20)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            color,
            1,
            cv2.LINE_AA
        )

    quality_view = cv2.addWeighted(
        overlay, 0.38,
        quality_view, 0.62,
        0
    )

    # Restore the black background outside the face
    quality_view = cv2.bitwise_and(
        quality_view,
        quality_view,
        mask=face_mask
    )

    cv2.putText(
        quality_view,
        "FACIAL VIDEO QUALITY MAP",
        (12, height - 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    cv2.putText(
        quality_view,
        "GREEN: GOOD  YELLOW: MODERATE  RED: POOR",
        (12, height - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.38,
        (255, 255, 255),
        1,
        cv2.LINE_AA
    )

    return quality_view


def main():

    model_path = PROJECT_ROOT / "models" / "face_landmarker.task"

    if not model_path.exists():
        print("ERROR: Face Landmarker model not found.")
        return

    detector = FaceDetector(str(model_path))
    roi_extractor = ROIExtractor()
    quality_assessor = QualityAssessor()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        detector.close()
        return

    cv2.namedWindow(
        "PHYSIOVISION AI - Facial Mesh",
        cv2.WINDOW_NORMAL
    )

    cv2.namedWindow(
        "PHYSIOVISION AI - Quality Map",
        cv2.WINDOW_NORMAL
    )

    start_time = time.monotonic()
    last_timestamp = -1

    print("PHYSIOVISION AI quality visualization started.")
    print("Press Q to exit.")

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            timestamp_ms = int(
                (time.monotonic() - start_time) * 1000
            )

            timestamp_ms = max(
                timestamp_ms,
                last_timestamp + 1
            )

            last_timestamp = timestamp_ms

            landmarks = detector.detect_face(
                frame,
                timestamp_ms
            )

            mesh_view = frame.copy()
            quality_view = np.zeros_like(frame)

            if landmarks is not None:

                # Facial mesh
                points = draw_facial_mesh(
                    mesh_view,
                    landmarks
                )

                # ROI outlines
                draw_roi_regions(
                    mesh_view,
                    points,
                    roi_extractor
                )

                # Calculate video quality scores
                scores = quality_assessor.assess(
                    frame,
                    landmarks,
                    roi_extractor
                )

                # Generate quality visualization
                quality_view = create_quality_map(
                    frame,
                    landmarks,
                    roi_extractor,
                    scores
                )

                cv2.putText(
                    mesh_view,
                    "FACE DETECTED",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                # Display numerical quality indicators
                y_position = 60

                for region_name, values in scores.items():

                    text = (
                        f"{region_name}: "
                        f"{values['score']:.1f}/100"
                    )

                    cv2.putText(
                        mesh_view,
                        text,
                        (15, y_position),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.48,
                        get_quality_color(values["score"]),
                        1,
                        cv2.LINE_AA
                    )

                    y_position += 23

            else:

                # Reset temporal history when face is lost
                quality_assessor.reset()

                cv2.putText(
                    mesh_view,
                    "NO FACE DETECTED",
                    (15, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

                cv2.putText(
                    quality_view,
                    "WAITING FOR FACE",
                    (15, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2
                )

            cv2.imshow(
                "PHYSIOVISION AI - Facial Mesh",
                mesh_view
            )

            cv2.imshow(
                "PHYSIOVISION AI - Quality Map",
                quality_view
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        camera.release()
        detector.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

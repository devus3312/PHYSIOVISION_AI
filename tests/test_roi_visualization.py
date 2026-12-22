
import cv2
import numpy as np
import subprocess
import imageio_ffmpeg

from pathlib import Path

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_VIDEO = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1\5-gt\vid.avi"
)

MODEL_PATH = Path("models/face_landmarker.task")

OUTPUT_PATH = Path(
    "results/5-gt_roi_visualization.png"
)

FRAME_TIME_SECONDS = 6.0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

FPS = 28.671786


# --------------------------------------------------
# Extract one frame using FFmpeg
# --------------------------------------------------

def extract_frame(video_path, timestamp):

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg_path,
        "-v", "error",
        "-ss", str(timestamp),
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "pipe:1"
    ]

    result = subprocess.run(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False
    )

    expected_size = (
        FRAME_WIDTH * FRAME_HEIGHT * 3
    )

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.decode(
                errors="replace"
            )
        )

    if len(result.stdout) != expected_size:
        raise RuntimeError(
            "Unexpected frame size. "
            f"Expected {expected_size} bytes, "
            f"received {len(result.stdout)}."
        )

    frame = np.frombuffer(
        result.stdout,
        dtype=np.uint8
    ).reshape(
        FRAME_HEIGHT,
        FRAME_WIDTH,
        3
    ).copy()

    return frame


# --------------------------------------------------
# Convert facial landmarks into pixel coordinates
# --------------------------------------------------

def get_polygon_points(
    landmarks,
    indices,
    width,
    height
):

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

    return cv2.convexHull(points)


# --------------------------------------------------
# Draw facial ROI regions
# --------------------------------------------------

def draw_rois(frame, landmarks, roi_extractor):

    height, width = frame.shape[:2]

    colors = {
        "forehead": (0, 255, 255),
        "left_cheek": (0, 255, 0),
        "right_cheek": (255, 100, 0)
    }

    overlay = frame.copy()

    for region_name, indices in roi_extractor.regions.items():

        hull = get_polygon_points(
            landmarks,
            indices,
            width,
            height
        )

        color = colors[region_name]

        # Draw translucent filled polygon.
        cv2.fillConvexPoly(
            overlay,
            hull,
            color
        )

        # Draw ROI boundary.
        cv2.polylines(
            frame,
            [hull],
            True,
            color,
            2
        )

        # Label each ROI.
        x, y, w, h = cv2.boundingRect(hull)

        label_y = max(25, y - 10)

        cv2.putText(
            frame,
            region_name.upper(),
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            2
        )

    # Blend the filled overlay with the original frame.
    frame = cv2.addWeighted(
        overlay,
        0.20,
        frame,
        0.80,
        0
    )

    return frame


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("\n========== ROI VISUALIZATION ==========\n")

    if not DATASET_VIDEO.exists():
        raise FileNotFoundError(
            f"Video not found: {DATASET_VIDEO}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Face landmark model not found: {MODEL_PATH}"
        )

    # Extract frame.
    print("Extracting video frame...")

    frame = extract_frame(
        DATASET_VIDEO,
        FRAME_TIME_SECONDS
    )

    print("Frame extracted successfully.")

    # Initialize MediaPipe face detector.
    detector = FaceDetector(
        model_path=str(MODEL_PATH)
    )

    roi_extractor = ROIExtractor()

    try:

        timestamp_ms = int(
            FRAME_TIME_SECONDS * 1000
        )

        landmarks = detector.detect_face(
            frame,
            timestamp_ms
        )

        if landmarks is None:
            raise RuntimeError(
                "No face detected in the selected frame."
            )

        print("Face detected successfully.")

        # Draw the ROI boundaries.
        annotated_frame = draw_rois(
            frame.copy(),
            landmarks,
            roi_extractor
        )

        # Add title.
        cv2.putText(
            annotated_frame,
            "PHYSIOVISION AI - ROI INSPECTION",
            (15, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2
        )

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        success = cv2.imwrite(
            str(OUTPUT_PATH),
            annotated_frame
        )

        if not success:
            raise RuntimeError(
                "Could not save annotated image."
            )

        print("\nROI visualization saved:")
        print(OUTPUT_PATH)

        print("\nROI colours:")
        print("YELLOW = Forehead")
        print("GREEN = Left cheek")
        print("BLUE = Right cheek")

    finally:

        detector.close()

    print("\n========== VISUALIZATION COMPLETED ==========\n")


if __name__ == "__main__":
    main()

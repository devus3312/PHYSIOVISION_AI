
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

VIDEO_PATH = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1\5-gt\vid.avi"
)

MODEL_PATH = Path("models/face_landmarker.task")

OUTPUT_DIR = Path("results")

FRAME_TIMES = [6, 20, 40, 60]

FRAME_WIDTH = 640
FRAME_HEIGHT = 480


# --------------------------------------------------
# Extract a frame using FFmpeg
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

    if result.returncode != 0:
        raise RuntimeError(
            result.stderr.decode(errors="replace")
        )

    expected_size = FRAME_WIDTH * FRAME_HEIGHT * 3

    if len(result.stdout) != expected_size:
        raise RuntimeError(
            f"Could not extract frame at {timestamp}s. "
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
# Draw facial ROI boundaries
# --------------------------------------------------

def draw_roi_boundaries(frame, landmarks, roi_extractor):

    height, width = frame.shape[:2]

    colors = {
        "forehead": (0, 255, 255),
        "left_cheek": (0, 255, 0),
        "right_cheek": (255, 100, 0)
    }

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

        color = colors[region_name]

        # Draw translucent ROI fill.
        cv2.fillConvexPoly(
            overlay,
            hull,
            color
        )

        # Draw ROI outline.
        cv2.polylines(
            frame,
            [hull],
            True,
            color,
            2
        )

        x, y, w, h = cv2.boundingRect(hull)

        label_y = max(20, y - 8)

        cv2.putText(
            frame,
            region_name.upper(),
            (x, label_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            2
        )

    frame = cv2.addWeighted(
        overlay,
        0.18,
        frame,
        0.82,
        0
    )

    return frame


# --------------------------------------------------
# Main diagnostic
# --------------------------------------------------

def main():

    print("\n========== MULTI-FRAME ROI INSPECTION ==========\n")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(
            f"Video not found: {VIDEO_PATH}"
        )

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found: {MODEL_PATH}"
        )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    detector = FaceDetector(
        model_path=str(MODEL_PATH)
    )

    roi_extractor = ROIExtractor()

    annotated_frames = []

    try:

        for timestamp in FRAME_TIMES:

            print(f"\nProcessing frame at {timestamp} seconds...")

            frame = extract_frame(
                VIDEO_PATH,
                timestamp
            )

            timestamp_ms = int(timestamp * 1000)

            landmarks = detector.detect_face(
                frame,
                timestamp_ms
            )

            if landmarks is None:

                print(
                    f"No face detected at {timestamp} seconds."
                )

                continue

            annotated = draw_roi_boundaries(
                frame.copy(),
                landmarks,
                roi_extractor
            )

            cv2.putText(
                annotated,
                f"TIME: {timestamp} SECONDS",
                (15, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2
            )

            individual_path = (
                OUTPUT_DIR
                / f"5-gt_roi_frame_{timestamp}s.png"
            )

            success = cv2.imwrite(
                str(individual_path),
                annotated
            )

            if not success:
                raise RuntimeError(
                    f"Could not save {individual_path}"
                )

            annotated_frames.append(
                (timestamp, annotated)
            )

            print("Face detected.")
            print(f"Saved: {individual_path}")

    finally:

        detector.close()

    # --------------------------------------------------
    # Create a combined comparison image
    # --------------------------------------------------

    if not annotated_frames:
        raise RuntimeError(
            "No faces were detected in the selected frames."
        )

    panels = []

    for timestamp, frame in annotated_frames:

        panel = cv2.resize(
            frame,
            (640, 480)
        )

        panels.append(panel)

    blank = np.zeros(
        (480, 640, 3),
        dtype=np.uint8
    )

    while len(panels) < 4:
        panels.append(blank.copy())

    top_row = np.hstack(
        (panels[0], panels[1])
    )

    bottom_row = np.hstack(
        (panels[2], panels[3])
    )

    combined = np.vstack(
        (top_row, bottom_row)
    )

    combined_path = (
        OUTPUT_DIR / "5-gt_roi_multiframe_comparison.png"
    )

    success = cv2.imwrite(
        str(combined_path),
        combined
    )

    if not success:
        raise RuntimeError(
            "Could not save combined comparison image."
        )

    print("\nCombined comparison saved:")
    print(combined_path)

    print("\n========== INSPECTION COMPLETED ==========\n")


if __name__ == "__main__":
    main()

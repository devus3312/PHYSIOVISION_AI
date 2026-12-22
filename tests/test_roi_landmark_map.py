
import cv2
import numpy as np
import subprocess
import imageio_ffmpeg

from pathlib import Path

from src.face_detection.face_detector import FaceDetector


VIDEO_PATH = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1\5-gt\vid.avi"
)

MODEL_PATH = Path("models/face_landmarker.task")

OUTPUT_PATH = Path(
    "results/5-gt_landmark_map.png"
)

FRAME_TIME = 6.0

WIDTH = 640
HEIGHT = 480


# --------------------------------------------------
# Extract video frame
# --------------------------------------------------

def extract_frame():

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-v", "error",
        "-ss", str(FRAME_TIME),
        "-i", str(VIDEO_PATH),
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

    expected = WIDTH * HEIGHT * 3

    if len(result.stdout) != expected:
        raise RuntimeError(
            "Could not extract the selected video frame."
        )

    return np.frombuffer(
        result.stdout,
        dtype=np.uint8
    ).reshape(HEIGHT, WIDTH, 3).copy()


# --------------------------------------------------
# Main
# --------------------------------------------------

def main():

    print("\n========== FACIAL LANDMARK MAP ==========\n")

    if not VIDEO_PATH.exists():
        raise FileNotFoundError(VIDEO_PATH)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    frame = extract_frame()

    detector = FaceDetector(
        model_path=str(MODEL_PATH)
    )

    try:

        landmarks = detector.detect_face(
            frame,
            int(FRAME_TIME * 1000)
        )

        if landmarks is None:
            raise RuntimeError("No face detected.")

        height, width = frame.shape[:2]

        # Landmark indices used by the current extractor.
        region_indices = {
            "FOREHEAD": [
                10, 338, 297, 332, 284, 251, 389,
                356, 127, 162, 21, 54, 103, 67, 109
            ],
            "LEFT CHEEK": [
                116, 117, 118, 119, 100, 126, 142, 36,
                205, 206, 207, 187, 147, 123
            ],
            "RIGHT CHEEK": [
                345, 346, 347, 348, 329, 355, 371, 266,
                425, 426, 427, 411, 376, 352
            ]
        }

        colors = {
            "FOREHEAD": (0, 255, 255),
            "LEFT CHEEK": (0, 255, 0),
            "RIGHT CHEEK": (255, 120, 0)
        }

        # Draw the selected landmarks and their indices.
        for region, indices in region_indices.items():

            color = colors[region]

            for index in indices:

                landmark = landmarks[index]

                x = int(landmark.x * width)
                y = int(landmark.y * height)

                x = np.clip(x, 0, width - 1)
                y = np.clip(y, 0, height - 1)

                cv2.circle(
                    frame,
                    (x, y),
                    4,
                    color,
                    -1
                )

                cv2.putText(
                    frame,
                    str(index),
                    (x + 4, y - 4),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.35,
                    color,
                    1
                )

        cv2.putText(
            frame,
            "CURRENT ROI LANDMARK INDICES",
            (10, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        OUTPUT_PATH.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        if not cv2.imwrite(
            str(OUTPUT_PATH),
            frame
        ):
            raise RuntimeError("Could not save landmark map.")

        print("Face detected successfully.")
        print("Landmark indices drawn successfully.")
        print(f"Saved: {OUTPUT_PATH}")

    finally:
        detector.close()

    print("\n========== INSPECTION COMPLETED ==========\n")


if __name__ == "__main__":
    main()

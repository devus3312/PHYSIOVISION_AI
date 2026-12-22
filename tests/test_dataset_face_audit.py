
import subprocess
import imageio_ffmpeg
import cv2
import numpy as np

from pathlib import Path

from src.face_detection.face_detector import FaceDetector


DATASET_ROOT = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
)

MODEL_PATH = Path("models/face_landmarker.task")

RECORDINGS = [
    "5-gt",
    "6-gt",
    "7-gt",
    "8-gt",
    "10-gt",
    "11-gt",
    "12-gt",
    "after-exercise"
]

SAMPLE_TIMES = [5, 20, 40]


def extract_frame(video_path, timestamp):

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-v", "error",
        "-ss", str(timestamp),
        "-i", str(video_path),
        "-frames:v", "1",
        "-f", "image2pipe",
        "-vcodec", "png",
        "pipe:1"
    ]

    result = subprocess.run(
        command,
        capture_output=True,
        check=False
    )

    if result.returncode != 0 or not result.stdout:
        return None

    image_array = np.frombuffer(
        result.stdout,
        dtype=np.uint8
    )

    return cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )


def main():

    print("\n========== DATASET FACE DETECTION AUDIT ==========\n")

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(DATASET_ROOT)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(MODEL_PATH)

    audit_results = []

    for recording in RECORDINGS:

        print(f"\nRecording: {recording}")

        video_path = DATASET_ROOT / recording / "vid.avi"

        if not video_path.exists():

            print("VIDEO MISSING")

            audit_results.append({
                "recording": recording,
                "tested": 0,
                "detected": 0,
                "status": "VIDEO MISSING"
            })

            continue

        # A new detector resets MediaPipe's video timestamps.
        detector = FaceDetector(
            model_path=str(MODEL_PATH)
        )

        detected = 0
        tested = 0

        try:

            for seconds in SAMPLE_TIMES:

                frame = extract_frame(
                    video_path,
                    seconds
                )

                if frame is None:

                    print(
                        f"{seconds}s: Frame unavailable"
                    )

                    continue

                timestamp_ms = seconds * 1000

                try:

                    landmarks = detector.detect_face(
                        frame,
                        timestamp_ms
                    )

                    tested += 1

                    if landmarks is not None:

                        detected += 1

                        print(
                            f"{seconds}s: FACE DETECTED "
                            f"({len(landmarks)} landmarks)"
                        )

                    else:

                        print(
                            f"{seconds}s: NO FACE DETECTED"
                        )

                except Exception as error:

                    tested += 1

                    print(
                        f"{seconds}s: ERROR - {error}"
                    )

        finally:

            detector.close()

        if tested == 0:
            status = "NO FRAMES TESTED"

        elif detected == tested:
            status = "ALL SAMPLES DETECTED"

        elif detected > 0:
            status = "PARTIAL DETECTION"

        else:
            status = "NO FACES DETECTED"

        audit_results.append({
            "recording": recording,
            "tested": tested,
            "detected": detected,
            "status": status
        })

        print(f"Result: {status}")

    print("\n========== FINAL AUDIT SUMMARY ==========\n")

    for result in audit_results:

        print(
            f"{result['recording']:15s} | "
            f"{result['detected']}/"
            f"{result['tested']} | "
            f"{result['status']}"
        )

    print("\n========== AUDIT COMPLETED ==========\n")


if __name__ == "__main__":
    main()

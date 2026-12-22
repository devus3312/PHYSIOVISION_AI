
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import imageio_ffmpeg

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor
from src.signal_processing.rgb_signal_extractor import RGBSignalExtractor


# ==========================================
# DATASET CONFIGURATION
# ==========================================

DATASET_ROOT = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
)

RECORDINGS = [
    "5-gt",
    "6-gt",
    "7-gt",
    "8-gt",
    "10-gt",
    "11-gt",
    "12-gt",
    "after-exercise",
]

OUTPUT_DIR = Path("results") / "all_recordings"

MAX_SAMPLES = 10000

REGIONS = [
    "forehead",
    "left_cheek",
    "right_cheek",
]

CHANNELS = ["R", "G", "B"]


# ==========================================
# VIDEO METADATA
# ==========================================

def get_video_metadata(video_path):

    capture = cv2.VideoCapture(str(video_path))

    if not capture.isOpened():
        raise RuntimeError(
            f"Could not inspect video: {video_path}"
        )

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    fps = capture.get(cv2.CAP_PROP_FPS)

    frame_count = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    capture.release()

    if width <= 0 or height <= 0:
        raise ValueError("Invalid video dimensions.")

    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Invalid video FPS.")

    return width, height, fps, frame_count


# ==========================================
# PROCESS ONE RECORDING
# ==========================================

def process_recording(recording_name, ffmpeg_path):

    print("\n" + "=" * 55)
    print(f"PROCESSING RECORDING: {recording_name}")
    print("=" * 55)

    video_path = (
        DATASET_ROOT /
        recording_name /
        "vid.avi"
    )

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    width, height, fps, expected_frames = (
        get_video_metadata(video_path)
    )

    print(f"Resolution: {width} x {height}")
    print(f"FPS: {fps:.6f}")
    print(f"Expected frames: {expected_frames}")

    frame_size = width * height * 3

    command = [
        ffmpeg_path,
        "-v", "error",
        "-i", str(video_path),
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-"
    ]

    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=10**7
    )

    face_detector = None

    roi_extractor = ROIExtractor()

    rgb_extractor = RGBSignalExtractor(
        max_samples=MAX_SAMPLES
    )

    detected_timestamps = []

    frame_index = 0
    detected_faces = 0

    try:

        # A fresh detector is essential because each
        # recording starts its own video timestamps.
        face_detector = FaceDetector()

        while True:

            raw_frame = process.stdout.read(
                frame_size
            )

            if len(raw_frame) == 0:
                break

            if len(raw_frame) != frame_size:
                raise RuntimeError(
                    f"Incomplete frame at index {frame_index}"
                )

            frame = np.frombuffer(
                raw_frame,
                dtype=np.uint8
            ).reshape(
                (height, width, 3)
            )

            timestamp_seconds = frame_index / fps

            timestamp_ms = int(
                timestamp_seconds * 1000
            )

            landmarks = face_detector.detect_face(
                frame,
                timestamp_ms
            )

            if landmarks is not None:

                regions = roi_extractor.extract_regions(
                    frame,
                    landmarks
                )

                rgb_extractor.extract_signals(
                    regions
                )

                detected_faces += 1

                detected_timestamps.append(
                    timestamp_seconds
                )

            frame_index += 1

            if frame_index % 300 == 0:
                print(
                    f"Processed {frame_index} frames | "
                    f"Faces detected: {detected_faces}"
                )

        return_code = process.wait()

        if return_code != 0:

            error_output = process.stderr.read().decode(
                "utf-8",
                errors="replace"
            )

            raise RuntimeError(
                f"FFmpeg failed:\n{error_output}"
            )

    finally:

        if process.poll() is None:
            process.kill()

        process.wait()

        if face_detector is not None:
            face_detector.close()

        if process.stdout:
            process.stdout.close()

        if process.stderr:
            process.stderr.close()

    # ======================================
    # COLLECT RGB SIGNALS
    # ======================================

    signals = rgb_extractor.get_signals()

    sample_counts = rgb_extractor.get_sample_count()

    lengths = [
        len(signals[region][channel])
        for region in REGIONS
        for channel in CHANNELS
    ]

    if not lengths or len(set(lengths)) != 1:
        raise ValueError(
            f"Inconsistent RGB signal lengths: {lengths}"
        )

    sample_count = lengths[0]

    if sample_count == 0:
        raise RuntimeError(
            f"No RGB samples extracted from {recording_name}"
        )

    if len(detected_timestamps) != sample_count:
        raise ValueError(
            "Timestamp and RGB sample counts do not match."
        )

    # ======================================
    # CREATE DATAFRAME
    # ======================================

    rgb_data = {
        "timestamp_seconds": np.asarray(
            detected_timestamps,
            dtype=float
        )
    }

    for region in REGIONS:

        for channel in CHANNELS:

            column_name = f"{region}_{channel}"

            rgb_data[column_name] = np.asarray(
                signals[region][channel],
                dtype=float
            )

    df = pd.DataFrame(rgb_data)

    if not np.isfinite(
        df.select_dtypes(include=[np.number]).to_numpy()
    ).all():
        raise ValueError(
            f"Non-finite values found in {recording_name}"
        )

    # ======================================
    # SAVE CSV
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR /
        f"{recording_name}_rgb_signals.csv"
    )

    df.to_csv(
        output_path,
        index=False
    )

    # ======================================
    # RECORDING SUMMARY
    # ======================================

    print("\nRECORDING SUMMARY")
    print(f"Recording: {recording_name}")
    print(f"Frames processed: {frame_index}")
    print(f"Faces detected: {detected_faces}")

    detection_rate = (
        detected_faces / frame_index * 100
        if frame_index else 0
    )

    print(f"Face detection rate: {detection_rate:.2f}%")

    print("\nRGB samples:")

    for region, count in sample_counts.items():
        print(f"{region}: {count}")

    print(f"\nSaved: {output_path}")
    print(f"CSV rows: {len(df)}")
    print(f"CSV columns: {len(df.columns)}")

    return {
        "recording": recording_name,
        "frames": frame_index,
        "faces": detected_faces,
        "detection_rate": detection_rate,
        "rgb_samples": sample_count,
        "status": "SUCCESS",
        "output": str(output_path),
    }


# ==========================================
# MAIN PIPELINE
# ==========================================

def main():

    print("\n==========================================")
    print("          PHYSIOVISION AI")
    print("    FULL UBFC-RPPG RGB EXTRACTION")
    print("==========================================")

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_ROOT}"
        )

    ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

    results = []

    for recording_name in RECORDINGS:

        try:

            result = process_recording(
                recording_name,
                ffmpeg_path
            )

            results.append(result)

        except Exception as error:

            print(
                f"\nERROR processing {recording_name}: {error}"
            )

            results.append({
                "recording": recording_name,
                "frames": 0,
                "faces": 0,
                "detection_rate": 0,
                "rgb_samples": 0,
                "status": "FAILED",
                "output": "",
            })

    # ======================================
    # SAVE MASTER SUMMARY
    # ======================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    summary = pd.DataFrame(results)

    summary_path = (
        OUTPUT_DIR /
        "all_recordings_extraction_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False
    )

    print("\n\n==========================================")
    print("          FINAL EXTRACTION SUMMARY")
    print("==========================================")

    print(
        summary[
            [
                "recording",
                "frames",
                "faces",
                "detection_rate",
                "rgb_samples",
                "status",
            ]
        ].to_string(index=False)
    )

    successful = sum(
        item["status"] == "SUCCESS"
        for item in results
    )

    print("\n==========================================")
    print(f"Successful recordings: {successful}/{len(RECORDINGS)}")
    print(f"Failed recordings: {len(RECORDINGS) - successful}")
    print(f"Summary saved: {summary_path}")
    print("==========================================")

    if successful != len(RECORDINGS):
        print(
            "\nSome recordings failed. Check their error messages "
            "before continuing."
        )


if __name__ == "__main__":
    main()

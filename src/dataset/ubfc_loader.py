
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


class UBFCDataLoader:
    """
    Loader for UBFC-rPPG Dataset 1.

    Expected recording structure:

        recording_folder/
            vid.avi
            gtdump.xmp

    Dataset 1 reference columns:
        0 - Timestamp (milliseconds)
        1 - Sensor heart rate
        2 - SpO2
        3 - Contact PPG signal
    """

    def __init__(self, dataset_root):
        self.dataset_root = Path(dataset_root)

        if not self.dataset_root.exists():
            raise FileNotFoundError(
                f"Dataset folder not found: {self.dataset_root}"
            )

        if not self.dataset_root.is_dir():
            raise NotADirectoryError(
                f"Expected a directory: {self.dataset_root}"
            )

    def get_recording_folders(self):
        """Return all recording folders in sorted order."""

        folders = [
            folder
            for folder in self.dataset_root.iterdir()
            if folder.is_dir()
        ]

        return sorted(folders, key=lambda folder: folder.name)

    def load_ground_truth(self, recording_folder):
        """Load Dataset 1 reference measurements."""

        gt_path = Path(recording_folder) / "gtdump.xmp"

        if not gt_path.exists():
            raise FileNotFoundError(
                f"Ground truth file not found: {gt_path}"
            )

        data = pd.read_csv(gt_path, header=None).to_numpy(
            dtype=np.float64
        )

        if data.ndim != 2 or data.shape[1] < 4:
            raise ValueError(
                "Expected at least four columns in gtdump.xmp."
            )

        timestamps = data[:, 0] / 1000.0
        sensor_hr = data[:, 1]
        spo2 = data[:, 2]
        ppg_signal = data[:, 3]

        if not np.all(np.isfinite(data[:, :4])):
            raise ValueError(
                "Ground truth contains non-finite values."
            )

        if len(timestamps) < 2:
            raise ValueError(
                "Not enough reference samples."
            )

        if np.any(np.diff(timestamps) <= 0):
            raise ValueError(
                "Reference timestamps must increase."
            )

        return {
            "timestamps": timestamps,
            "sensor_hr": sensor_hr,
            "spo2": spo2,
            "ppg_signal": ppg_signal
        }

    def inspect_video(self, recording_folder):
        """Read video metadata without loading the entire video."""

        video_path = Path(recording_folder) / "vid.avi"

        if not video_path.exists():
            raise FileNotFoundError(
                f"Video file not found: {video_path}"
            )

        capture = cv2.VideoCapture(str(video_path))

        if not capture.isOpened():
            raise RuntimeError(
                f"Could not open video: {video_path}"
            )

        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(
            capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        capture.release()

        if fps <= 0 or frame_count <= 0:
            raise ValueError(
                "Invalid video FPS or frame count."
            )

        return {
            "video_path": video_path,
            "fps": float(fps),
            "frame_count": frame_count,
            "duration_seconds": frame_count / fps
        }

    def load_recording(self, recording_folder):
        """Load reference data and inspect its matching video."""

        recording_folder = Path(recording_folder)

        ground_truth = self.load_ground_truth(
            recording_folder
        )

        video_info = self.inspect_video(
            recording_folder
        )

        return {
            "recording_name": recording_folder.name,
            "ground_truth": ground_truth,
            "video": video_info
        }

    def load_all(self):
        """Load metadata and reference data for all recordings."""

        recordings = []

        for folder in self.get_recording_folders():
            try:
                recording = self.load_recording(folder)
                recordings.append(recording)

            except (OSError, ValueError, RuntimeError) as error:
                print(
                    f"Skipping {folder.name}: {error}"
                )

        return recordings

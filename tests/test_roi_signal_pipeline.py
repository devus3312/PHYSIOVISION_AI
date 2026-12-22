
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np


# --------------------------------------------------
# PROJECT IMPORT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.roi_extraction.roi_extractor import ROIExtractor
from src.signal_processing.rgb_signal_extractor import RGBSignalExtractor


# --------------------------------------------------
# TEST PIPELINE
# --------------------------------------------------

def main():

    print("\nPHYSIOVISION AI")
    print("ROI AND RGB SIGNAL PIPELINE TEST")
    print("=" * 60)

    # --------------------------------------------------
    # 1. CREATE SYNTHETIC FRAME
    # --------------------------------------------------

    print("\n[1] Creating synthetic webcam frame...")

    frame = np.full(
        (480, 640, 3),
        (100, 130, 160),
        dtype=np.uint8
    )

    print("Frame shape:", frame.shape)

    # --------------------------------------------------
    # 2. CREATE SYNTHETIC FACIAL LANDMARKS
    # --------------------------------------------------

    print("\n[2] Creating synthetic facial landmarks...")

    rng = np.random.default_rng(42)

    landmarks = [
        SimpleNamespace(
            x=float(rng.uniform(0.2, 0.8)),
            y=float(rng.uniform(0.2, 0.8))
        )
        for _ in range(478)
    ]

    print("Landmarks created:", len(landmarks))

    # --------------------------------------------------
    # 3. INITIALIZE EXTRACTORS
    # --------------------------------------------------

    print("\n[3] Initializing extractors...")

    roi_extractor = ROIExtractor()

    signal_extractor = RGBSignalExtractor(
        max_samples=900
    )

    print("ROIExtractor initialized.")
    print("RGBSignalExtractor initialized.")

    # --------------------------------------------------
    # 4. TEST ROI EXTRACTION
    # --------------------------------------------------

    print("\n[4] Testing ROI extraction...")

    extracted_regions = roi_extractor.extract_regions(
        frame,
        landmarks
    )

    expected_regions = [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]

    for region in expected_regions:

        data = extracted_regions.get(region)

        if data is None:
            raise RuntimeError(
                f"ROI extraction failed for {region}"
            )

        image = data["image"]
        mask = data["mask"]

        assert image.size > 0
        assert mask.size > 0
        assert image.shape[:2] == mask.shape
        assert np.count_nonzero(mask) > 0

        print(f"\n{region}")
        print("  Image shape:", image.shape)
        print("  Mask shape:", mask.shape)
        print(
            "  Valid pixels:",
            np.count_nonzero(mask)
        )

    # --------------------------------------------------
    # 5. TEST RGB SIGNAL COLLECTION
    # --------------------------------------------------

    print("\n[5] Collecting RGB signals...")

    total_frames = 60
    sampling_frequency = 30.0

    for frame_index in range(total_frames):

        timestamp = frame_index / sampling_frequency

        results = signal_extractor.extract_signals(
            extracted_regions,
            timestamp_seconds=timestamp
        )

        for region in expected_regions:

            if results[region] is None:
                raise RuntimeError(
                    f"RGB extraction failed for {region}"
                )

    print("Frames processed:", total_frames)

    # --------------------------------------------------
    # 6. VERIFY SIGNAL LENGTHS
    # --------------------------------------------------

    print("\n[6] Checking RGB signal histories...")

    signals = signal_extractor.get_signals()
    timestamps = signal_extractor.get_timestamps()

    for region in expected_regions:

        print(f"\n{region}")

        for channel in ["R", "G", "B"]:

            channel_data = signals[region][channel]

            print(
                f"  {channel} samples:",
                len(channel_data)
            )

            assert len(channel_data) == total_frames
            assert np.all(np.isfinite(channel_data))

        region_timestamps = timestamps[region]

        print(
            "  Timestamp samples:",
            len(region_timestamps)
        )

        assert len(region_timestamps) == total_frames

        # Check chronological timestamp order.
        assert np.all(np.diff(region_timestamps) > 0)

        # Check estimated sampling rate.
        sampling_rate = signal_extractor.get_sampling_rate(
            region
        )

        print(
            "  Sampling rate:",
            round(sampling_rate, 2),
            "Hz"
        )

        assert abs(sampling_rate - 30.0) < 0.01

    # --------------------------------------------------
    # 7. VERIFY SAMPLE COUNTS
    # --------------------------------------------------

    print("\n[7] Checking sample counts...")

    sample_counts = signal_extractor.get_sample_count()

    print(sample_counts)

    for region in expected_regions:
        assert sample_counts[region] == total_frames

    # --------------------------------------------------
    # 8. TEST RESET
    # --------------------------------------------------

    print("\n[8] Testing signal reset...")

    signal_extractor.reset()

    reset_counts = signal_extractor.get_sample_count()
    reset_timestamps = signal_extractor.get_timestamps()

    for region in expected_regions:

        assert reset_counts[region] == 0
        assert len(reset_timestamps[region]) == 0

    print("Signal histories successfully reset.")

    # --------------------------------------------------
    # FINAL RESULT
    # --------------------------------------------------

    print("\n" + "=" * 60)
    print("ALL TESTS PASSED")
    print("ROI extraction: SUCCESS")
    print("RGB extraction: SUCCESS")
    print("Timestamp synchronization: SUCCESS")
    print("Sampling rate validation: SUCCESS")
    print("Reset functionality: SUCCESS")
    print("=" * 60)


if __name__ == "__main__":
    main()

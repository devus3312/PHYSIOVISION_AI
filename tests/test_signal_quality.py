
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.quality_assessment.quality_assessor import QualityAssessor
from src.roi_extraction.roi_extractor import ROIExtractor


def main():

    print("\nPHYSIOVISION AI")
    print("SIGNAL QUALITY ASSESSMENT TEST")
    print("=" * 60)

    # ------------------------------------------
    # 1. INITIALIZE
    # ------------------------------------------

    assessor = QualityAssessor(
        sampling_rate=30.0,
        min_bpm=42,
        max_bpm=180
    )

    print("\n[1] QualityAssessor initialized.")

    # ------------------------------------------
    # 2. GENERATE SYNTHETIC RGB SIGNALS
    # ------------------------------------------

    print("\n[2] Generating synthetic RGB signals...")

    fs = 30.0
    duration = 10.0

    t = np.arange(
        0,
        duration,
        1.0 / fs
    )

    heart_frequency = 1.2

    rng = np.random.default_rng(42)

    pulse = np.sin(
        2 * np.pi * heart_frequency * t
    )

    rgb_data = {}

    for region in [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]:

        rgb_data[region] = {
            "R": 120 + 2.0 * pulse + rng.normal(0, 0.5, len(t)),
            "G": 130 + 3.0 * pulse + rng.normal(0, 0.5, len(t)),
            "B": 110 + 1.5 * pulse + rng.normal(0, 0.5, len(t))
        }

    print("Sampling rate:", fs, "Hz")
    print("Signal duration:", duration, "seconds")
    print("Expected pulse frequency:", heart_frequency, "Hz")
    print("Expected heart rate:", heart_frequency * 60, "BPM")

    # ------------------------------------------
    # 3. TEST SIGNAL QUALITY
    # ------------------------------------------

    print("\n[3] Calculating signal-quality metrics...")

    for region, signals in rgb_data.items():

        metrics = assessor.assess_signal_quality(
            signals
        )

        print(f"\n{region}")

        for name, value in metrics.items():
            print(f"  {name}: {value}")

        assert metrics["signal_available"] is True

        assert 0 <= metrics["snr"] <= 100
        assert 0 <= metrics["pulse_strength"] <= 100
        assert 0 <= metrics["channel_consistency"] <= 100

    # ------------------------------------------
    # 4. TEST INVALID SIGNAL
    # ------------------------------------------

    print("\n[4] Testing invalid signal handling...")

    invalid_data = {
        "R": np.zeros(20),
        "G": np.zeros(20),
        "B": np.zeros(20)
    }

    invalid_metrics = assessor.assess_signal_quality(
        invalid_data
    )

    print(invalid_metrics)

    assert invalid_metrics["signal_available"] is False

    # ------------------------------------------
    # 5. TEST IMAGE QUALITY INTERFACE
    # ------------------------------------------

    print("\n[5] Testing image-quality interface...")

    frame = np.full(
        (480, 640, 3),
        (100, 130, 160),
        dtype=np.uint8
    )

    rng = np.random.default_rng(42)

    landmarks = [
        SimpleNamespace(
            x=float(rng.uniform(0.2, 0.8)),
            y=float(rng.uniform(0.2, 0.8))
        )
        for _ in range(478)
    ]

    roi_extractor = ROIExtractor()

    image_metrics = assessor.assess(
        frame,
        landmarks,
        roi_extractor
    )

    for region in [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]:

        print(f"\n{region}:")

        for key, value in image_metrics[region].items():
            print(f"  {key}: {value}")

        assert "score" in image_metrics[region]
        assert "illumination" in image_metrics[region]
        assert "motion" in image_metrics[region]
        assert "visibility" in image_metrics[region]
        assert "stability" in image_metrics[region]

    # ------------------------------------------
    # 6. TEST RESET
    # ------------------------------------------

    print("\n[6] Testing reset...")

    assessor.reset()

    assert assessor.previous_gray is None

    for history in assessor.illumination_history.values():
        assert len(history) == 0

    print("Reset successful.")

    # ------------------------------------------
    # FINAL RESULT
    # ------------------------------------------

    print("\n" + "=" * 60)
    print("ALL QUALITY ASSESSMENT TESTS PASSED")
    print("=" * 60)


if __name__ == "__main__":
    main()

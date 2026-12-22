
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.live_processor_slow import LiveVideoProcessor


def main():

    print("\nPHYSIOVISION AI - LIVE QUALITY INTEGRATION TEST")
    print("=" * 55)

    # Avoid creating a webcam processor or loading the face model.
    processor = LiveVideoProcessor.__new__(LiveVideoProcessor)

    processor.QUALITY_WEIGHTS = {
        "illumination": 0.20,
        "motion": 0.20,
        "visibility": 0.10,
        "stability": 0.10,
        "snr": 0.20,
        "pulse_strength": 0.10,
        "channel_consistency": 0.10
    }

    # --------------------------------------------------
    # TEST 1: Image-only score normalization
    # --------------------------------------------------

    image_only = {
        "illumination": 80.0,
        "motion": 80.0,
        "visibility": 80.0,
        "stability": 80.0,
        "signal_available": False
    }

    score = processor.calculate_combined_quality_score(
        image_only
    )

    assert np.isclose(score, 80.0), (
        f"Expected image-only score 80, got {score}"
    )

    print("[PASS] Image-only quality normalization")

    # --------------------------------------------------
    # TEST 2: Combined image + signal score
    # --------------------------------------------------

    combined = {
        "illumination": 80.0,
        "motion": 70.0,
        "visibility": 90.0,
        "stability": 80.0,
        "snr": 75.0,
        "pulse_strength": 65.0,
        "channel_consistency": 85.0,
        "signal_available": True
    }

    score = processor.calculate_combined_quality_score(
        combined
    )

    assert np.isfinite(score)
    assert 0.0 <= score <= 100.0

    print(
        f"[PASS] Combined image and signal score: {score:.2f}"
    )

    # --------------------------------------------------
    # TEST 3: Missing signal must not count as zero
    # --------------------------------------------------

    missing_signal = {
        "illumination": 90.0,
        "motion": 90.0,
        "visibility": 90.0,
        "stability": 90.0,
        "snr": 0.0,
        "pulse_strength": 0.0,
        "channel_consistency": 0.0,
        "signal_available": False
    }

    score = processor.calculate_combined_quality_score(
        missing_signal
    )

    assert np.isclose(score, 90.0), (
        f"Missing signal affected score: {score}"
    )

    print("[PASS] Missing signal handling")

    # --------------------------------------------------
    # TEST 4: Invalid values
    # --------------------------------------------------

    invalid_metrics = {
        "illumination": np.nan,
        "motion": 75.0,
        "visibility": np.inf,
        "stability": 75.0,
        "signal_available": False
    }

    score = processor.calculate_combined_quality_score(
        invalid_metrics
    )

    assert np.isfinite(score)
    assert np.isclose(score, 75.0)

    print("[PASS] Invalid metric handling")

    # --------------------------------------------------
    # TEST 5: Score boundaries
    # --------------------------------------------------

    low_quality = {
        "illumination": -20.0,
        "motion": -10.0,
        "visibility": -5.0,
        "stability": -30.0,
        "signal_available": False
    }

    score = processor.calculate_combined_quality_score(
        low_quality
    )

    assert score == 0.0

    print("[PASS] Lower score boundary")

    high_quality = {
        "illumination": 150.0,
        "motion": 120.0,
        "visibility": 110.0,
        "stability": 140.0,
        "signal_available": False
    }

    score = processor.calculate_combined_quality_score(
        high_quality
    )

    assert score == 100.0

    print("[PASS] Upper score boundary")

    print("\n" + "=" * 55)
    print("ALL LIVE QUALITY INTEGRATION TESTS PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()

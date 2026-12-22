
import numpy as np

from src.signal_processing.green_method import GreenMethod
from src.signal_processing.chrom_method import CHROMMethod
from src.signal_processing.pos_method import POSMethod
from src.signal_processing.signal_preprocessor import SignalPreprocessor
from src.signal_processing.fft_analyzer import FFTAnalyzer


def main():

    print("\n========== METHOD INTEGRATION TEST ==========\n")

    # --------------------------------------------------
    # 1. Configuration
    # --------------------------------------------------

    sampling_rate = 28.671786
    duration = 15.0

    time = np.arange(
        int(sampling_rate * duration)
    ) / sampling_rate

    pulse_frequency = 1.25
    expected_bpm = pulse_frequency * 60.0

    # --------------------------------------------------
    # 2. Generate synthetic pulse signal
    # --------------------------------------------------

    pulse = np.sin(
        2 * np.pi * pulse_frequency * time
    )

    rng = np.random.default_rng(42)

    # Each colour channel has a slightly different
    # phase and measurement noise.

    rgb_signals = {
        "R": 100 + 1.2 * np.sin(
            2 * np.pi * pulse_frequency * time + 0.20
        ) + rng.normal(0, 0.08, len(time)),

        "G": 120 + 2.0 * np.sin(
            2 * np.pi * pulse_frequency * time
        ) + rng.normal(0, 0.08, len(time)),

        "B": 90 + 0.8 * np.sin(
            2 * np.pi * pulse_frequency * time - 0.20
        ) + rng.normal(0, 0.08, len(time))
    }

    print(f"Sampling rate: {sampling_rate:.2f} FPS")
    print(f"Duration: {duration:.1f} seconds")
    print(f"Samples: {len(time)}")
    print(f"Expected heart rate: {expected_bpm:.2f} BPM")

    # --------------------------------------------------
    # 3. Initialize methods
    # --------------------------------------------------

    methods = {
        "GREEN": GreenMethod(),

        "CHROM": CHROMMethod(
            sampling_rate=sampling_rate,
            window_seconds=1.6
        ),

        "POS": POSMethod(
            sampling_rate=sampling_rate,
            window_seconds=1.6
        )
    }

    # --------------------------------------------------
    # 4. Initialize preprocessing and FFT
    # --------------------------------------------------

    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate,
        low_cutoff=0.7,
        high_cutoff=3.0,
        filter_order=4
    )

    analyzer = FFTAnalyzer(
        sampling_rate=sampling_rate,
        min_bpm=42,
        max_bpm=180
    )

    # --------------------------------------------------
    # 5. Test all three methods
    # --------------------------------------------------

    successful = 0
    failed = 0

    for name, method in methods.items():

        print(f"\nTesting {name} method...")

        try:

            # Extract pulse-related signal
            raw_signal = method.extract(rgb_signals)

            print(
                f"Raw signal samples: {len(raw_signal)}"
            )

            print(
                f"Raw signal variation: {np.std(raw_signal):.8f}"
            )

            # Preprocess signal
            processed = preprocessor.preprocess(
                raw_signal
            )

            # Estimate heart rate
            result = analyzer.estimate_heart_rate(
                processed["filtered"]
            )

            estimated_bpm = result["bpm"]
            error = abs(estimated_bpm - expected_bpm)

            print(
                f"{name}: SUCCESS | "
                f"Estimated BPM: {estimated_bpm:.2f} | "
                f"Absolute error: {error:.2f} BPM"
            )

            successful += 1

        except Exception as error:

            print(
                f"{name}: FAILED | {str(error)}"
            )

            failed += 1

    # --------------------------------------------------
    # 6. Final summary
    # --------------------------------------------------

    print("\n========== TEST SUMMARY ==========")

    print(f"Successful methods: {successful}/3")
    print(f"Failed methods: {failed}/3")

    print(
        f"Expected synthetic heart rate: "
        f"{expected_bpm:.2f} BPM"
    )

    print("\n========== TEST COMPLETED ==========\n")


if __name__ == "__main__":
    main()

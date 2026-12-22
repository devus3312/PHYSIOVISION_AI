
import numpy as np
import matplotlib.pyplot as plt

from src.signal_processing.chrom_method import CHROMMethod
from src.signal_processing.signal_preprocessor import SignalPreprocessor
from src.signal_processing.fft_analyzer import FFTAnalyzer


def main():

    sampling_rate = 30
    duration = 30
    expected_bpm = 75

    time_values = np.arange(
        0,
        duration,
        1 / sampling_rate
    )

    frequency = expected_bpm / 60.0

    np.random.seed(42)

    rgb_data = {}

    regions = [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]

    # Generate controlled synthetic RGB signals.
    for region in regions:

        pulse = np.sin(
            2 * np.pi * frequency * time_values
        )

        # Simulated pulse variation in all three channels.
        red = (
            120
            + 1.2 * pulse
            + np.random.normal(0, 0.3, len(time_values))
        )

        green = (
            100
            + 2.0 * pulse
            + np.random.normal(0, 0.3, len(time_values))
        )

        blue = (
            80
            + 0.8 * pulse
            + np.random.normal(0, 0.3, len(time_values))
        )

        rgb_data[region] = {
            "R": red,
            "G": green,
            "B": blue
        }

    # Initialize CHROM method.
    chrom_method = CHROMMethod(
        sampling_rate=sampling_rate,
        window_seconds=1.6
    )

    # Extract CHROM signals.
    chrom_signals = chrom_method.extract_all_regions(
        rgb_data
    )

    # Initialize preprocessing and FFT.
    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate
    )

    analyzer = FFTAnalyzer(
        sampling_rate=sampling_rate,
        min_bpm=42,
        max_bpm=180
    )

    print("\nPHYSIOVISION AI - CHROM METHOD TEST")
    print("-----------------------------------")

    plt.figure(figsize=(12, 8))

    for index, (region, chrom_signal) in enumerate(
        chrom_signals.items(), 1
    ):

        if chrom_signal is None:
            print(f"{region}: No valid signal")
            continue

        processed = preprocessor.preprocess(
            chrom_signal
        )

        result = analyzer.estimate_heart_rate(
            processed["filtered"]
        )

        estimated_bpm = result["bpm"]

        print(
            f"{region}: {estimated_bpm:.2f} BPM"
        )

        plt.subplot(3, 1, index)

        plt.plot(
            time_values,
            processed["filtered"]
        )

        plt.title(
            f"{region} - CHROM Method "
            f"({estimated_bpm:.2f} BPM)"
        )

        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.grid(True)

    print("-----------------------------------")
    print(f"Expected heart rate: {expected_bpm} BPM")
    print("CHROM method test completed!")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

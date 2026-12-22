
import numpy as np
import matplotlib.pyplot as plt

from src.signal_processing.green_method import GreenMethod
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

    frequency = expected_bpm / 60

    np.random.seed(42)

    # Simulated RGB signals for three facial regions.
    rgb_data = {}

    for region in [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]:

        pulse = np.sin(
            2 * np.pi * frequency * time_values
        )

        green = (
            120
            + 2.0 * pulse
            + np.random.normal(0, 0.3, len(time_values))
        )

        red = 100 + np.random.normal(
            0, 1, len(time_values)
        )

        blue = 80 + np.random.normal(
            0, 1, len(time_values)
        )

        rgb_data[region] = {
            "R": red,
            "G": green,
            "B": blue
        }

    # Extract green-channel signals.
    green_method = GreenMethod()

    green_signals = green_method.extract_all_regions(
        rgb_data
    )

    # Preprocessing and FFT analysis.
    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate
    )

    analyzer = FFTAnalyzer(
        sampling_rate=sampling_rate
    )

    print("\nPHYSIOVISION AI - GREEN METHOD TEST")
    print("-----------------------------------")

    plt.figure(figsize=(12, 8))

    for index, (region, green_signal) in enumerate(
        green_signals.items(), 1
    ):

        processed = preprocessor.preprocess(
            green_signal
        )

        result = analyzer.estimate_heart_rate(
            processed["filtered"]
        )

        print(
            f"{region}: "
            f"{result['bpm']:.2f} BPM"
        )

        plt.subplot(3, 1, index)

        plt.plot(
            time_values,
            processed["filtered"]
        )

        plt.title(
            f"{region} - GREEN Method "
            f"({result['bpm']:.2f} BPM)"
        )

        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.grid(True)

    print("-----------------------------------")
    print(f"Expected heart rate: {expected_bpm} BPM")
    print("GREEN method test completed!")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

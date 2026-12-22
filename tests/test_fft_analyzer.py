
import numpy as np

from src.signal_processing.signal_preprocessor import SignalPreprocessor
from src.signal_processing.fft_analyzer import FFTAnalyzer


def main():

    # Simulation settings
    sampling_rate = 30
    duration = 30
    expected_bpm = 75

    time_values = np.arange(
        0,
        duration,
        1 / sampling_rate
    )

    # Convert BPM into frequency.
    frequency = expected_bpm / 60.0

    # Generate simulated pulse.
    pulse_signal = np.sin(
        2 * np.pi * frequency * time_values
    )

    # Add slow illumination variation.
    illumination_drift = 0.4 * np.sin(
        2 * np.pi * 0.1 * time_values
    )

    # Add random noise.
    np.random.seed(42)

    noise = np.random.normal(
        0,
        0.15,
        len(time_values)
    )

    raw_signal = (
        pulse_signal
        + illumination_drift
        + noise
    )

    # Preprocess the signal.
    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate
    )

    processed = preprocessor.preprocess(raw_signal)

    filtered_signal = processed["filtered"]

    # Perform FFT analysis.
    analyzer = FFTAnalyzer(
        sampling_rate=sampling_rate,
        min_bpm=42,
        max_bpm=180
    )

    result = analyzer.estimate_heart_rate(
        filtered_signal
    )

    estimated_bpm = result["bpm"]

    error = abs(expected_bpm - estimated_bpm)

    print("\nPHYSIOVISION AI - FFT TEST")
    print("--------------------------------")
    print(f"Expected heart rate : {expected_bpm:.2f} BPM")
    print(f"Estimated heart rate: {estimated_bpm:.2f} BPM")
    print(f"Detected frequency : {result['frequency_hz']:.4f} Hz")
    print(f"Absolute error      : {error:.2f} BPM")

    if error <= 2:
        print("\nFFT TEST PASSED!")
    else:
        print("\nFFT TEST NEEDS INVESTIGATION.")

    # Plot the frequency spectrum.
    import matplotlib.pyplot as plt

    frequencies_bpm = result["frequencies"] * 60

    plt.figure(figsize=(10, 5))

    plt.plot(
        frequencies_bpm,
        result["amplitudes"]
    )

    plt.axvline(
        expected_bpm,
        linestyle="--",
        label="Expected: 75 BPM"
    )

    plt.axvline(
        estimated_bpm,
        linestyle=":",
        label=f"Estimated: {estimated_bpm:.2f} BPM"
    )

    plt.xlabel("Heart Rate (BPM)")
    plt.ylabel("FFT Amplitude")
    plt.title("PHYSIOVISION AI - Frequency Spectrum")
    plt.legend()
    plt.grid(True)
    plt.show()


if __name__ == "__main__":
    main()

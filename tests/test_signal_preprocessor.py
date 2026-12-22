
import numpy as np
import matplotlib.pyplot as plt

from src.signal_processing.signal_preprocessor import SignalPreprocessor


def main():

    # Simulate a pulse signal at 75 BPM.
    sampling_rate = 30
    duration = 30

    time_values = np.arange(
        0,
        duration,
        1 / sampling_rate
    )

    heart_rate = 75
    frequency = heart_rate / 60

    pulse_signal = np.sin(
        2 * np.pi * frequency * time_values
    )

    # Add slow illumination drift and random noise.
    drift = 0.4 * np.sin(
        2 * np.pi * 0.1 * time_values
    )

    noise = np.random.normal(
        0,
        0.15,
        len(time_values)
    )

    raw_signal = pulse_signal + drift + noise

    # Initialize preprocessor.
    preprocessor = SignalPreprocessor(
        sampling_rate=sampling_rate
    )

    # Process signal.
    results = preprocessor.preprocess(raw_signal)

    print("Signal preprocessing completed!")

    for stage, values in results.items():
        print(
            f"{stage}: {len(values)} samples | "
            f"Mean: {np.mean(values):.4f} | "
            f"Std: {np.std(values):.4f}"
        )

    # Visualize processing stages.
    plt.figure(figsize=(12, 8))

    stages = [
        "raw",
        "detrended",
        "normalized",
        "filtered"
    ]

    for index, stage in enumerate(stages, 1):

        plt.subplot(4, 1, index)

        plt.plot(
            time_values,
            results[stage]
        )

        plt.title(stage.capitalize())
        plt.xlabel("Time (seconds)")
        plt.ylabel("Amplitude")
        plt.grid(True)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()

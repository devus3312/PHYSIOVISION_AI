
import numpy as np

from src.signal_processing.method_comparator import MethodComparator


def generate_synthetic_rgb_data(
    sampling_rate=30.0,
    duration_seconds=30.0,
    heart_rate_bpm=75.0,
    noise_level=0.08,
    illumination_strength=0.025,
    seed=42
):
    """
    Generate controlled RGB signals with channel-dependent
    pulse morphology, illumination variation and noise.

    This is a synthetic stress-test model, not a validated
    physiological skin-reflectance model.
    """

    rng = np.random.default_rng(seed)

    sample_count = int(sampling_rate * duration_seconds)
    time = np.arange(sample_count) / sampling_rate

    frequency = heart_rate_bpm / 60.0

    # Fundamental pulse and harmonics.
    fundamental = np.sin(2 * np.pi * frequency * time)

    second_harmonic = np.sin(
        2 * np.pi * 2 * frequency * time + 0.25
    )

    third_harmonic = np.sin(
        2 * np.pi * 3 * frequency * time + 0.5
    )

    # Different channel-dependent pulse waveforms.
    pulse_red = (
        fundamental
        + 0.30 * second_harmonic
        + 0.08 * third_harmonic
    )

    pulse_green = (
        fundamental
        + 0.12 * second_harmonic
        + 0.04 * third_harmonic
    )

    pulse_blue = (
        fundamental
        - 0.18 * second_harmonic
        + 0.10 * third_harmonic
    )

    # Common multiplicative illumination variation.
    illumination = (
        illumination_strength
        * np.sin(2 * np.pi * 0.12 * time)
    )

    # A slower illumination drift.
    illumination += (
        0.012
        * np.sin(2 * np.pi * 0.04 * time)
    )

    # Different pulse amplitudes for each facial region.
    regions = {
        "forehead": {
            "baseline": (120.0, 100.0, 80.0),
            "amplitude": (0.55, 0.85, 0.35)
        },
        "left_cheek": {
            "baseline": (115.0, 105.0, 85.0),
            "amplitude": (0.45, 0.75, 0.30)
        },
        "right_cheek": {
            "baseline": (110.0, 95.0, 82.0),
            "amplitude": (0.40, 0.65, 0.28)
        }
    }

    rgb_data = {}

    for region_name, configuration in regions.items():

        red_base, green_base, blue_base = (
            configuration["baseline"]
        )

        red_amp, green_amp, blue_amp = (
            configuration["amplitude"]
        )

        red = (
            red_base * (1.0 + illumination)
            + red_amp * pulse_red
            + rng.normal(0, noise_level, sample_count)
        )

        green = (
            green_base * (1.0 + illumination)
            + green_amp * pulse_green
            + rng.normal(0, noise_level, sample_count)
        )

        blue = (
            blue_base * (1.0 + illumination)
            + blue_amp * pulse_blue
            + rng.normal(0, noise_level, sample_count)
        )

        rgb_data[region_name] = {
            "R": red,
            "G": green,
            "B": blue
        }

    return rgb_data


def print_results(results, expected_bpm):

    successful = 0
    failed = 0

    print("\nMETHOD COMPARISON RESULTS")
    print("=" * 65)

    for region_name, region_data in results["regions"].items():

        print(f"\nRegion: {region_name}")
        print("-" * 50)

        for method_name, method_data in (
            region_data.get("methods", {}).items()
        ):

            if method_data["status"] == "success":

                bpm = method_data["bpm"]
                error = abs(bpm - expected_bpm)

                print(
                    f"{method_name:8s}: "
                    f"{bpm:7.2f} BPM | "
                    f"Absolute difference: {error:6.2f} BPM"
                )

                successful += 1

            else:

                print(
                    f"{method_name:8s}: FAILED | "
                    f"{method_data['error']}"
                )

                failed += 1

    print("\n" + "=" * 65)
    print(f"Successful estimates: {successful}/9")
    print(f"Failed estimates: {failed}/9")

    return successful, failed


def print_chrom_diagnostics(results):

    print("\nCHROM FREQUENCY DIAGNOSTICS")
    print("=" * 65)

    for region_name, region_data in results["regions"].items():

        chrom = region_data["methods"]["CHROM"]

        print(f"\nRegion: {region_name}")

        if chrom["status"] != "success":
            print("CHROM extraction failed.")
            continue

        frequencies = chrom["frequencies"]
        amplitudes = chrom["amplitudes"]

        valid_indices = np.flatnonzero(
            (frequencies >= 0.7)
            & (frequencies <= 3.0)
        )

        if len(valid_indices) == 0:
            print("No valid frequencies found.")
            continue

        strongest = valid_indices[
            np.argsort(amplitudes[valid_indices])[-5:][::-1]
        ]

        for index in strongest:

            frequency = frequencies[index]

            print(
                f"{frequency:.3f} Hz | "
                f"{frequency * 60:.2f} BPM | "
                f"Amplitude: {amplitudes[index]:.6f}"
            )


def run_experiment(
    heart_rate_bpm,
    noise_level,
    illumination_strength,
    seed
):

    print("\n" + "#" * 65)
    print(f"SYNTHETIC EXPERIMENT: {heart_rate_bpm} BPM")
    print("#" * 65)

    sampling_rate = 30.0

    rgb_data = generate_synthetic_rgb_data(
        sampling_rate=sampling_rate,
        duration_seconds=30.0,
        heart_rate_bpm=heart_rate_bpm,
        noise_level=noise_level,
        illumination_strength=illumination_strength,
        seed=seed
    )

    comparator = MethodComparator(
        sampling_rate=sampling_rate
    )

    results = comparator.compare(rgb_data)

    successful, failed = print_results(
        results,
        heart_rate_bpm
    )

    print_chrom_diagnostics(results)

    return {
        "heart_rate_bpm": heart_rate_bpm,
        "successful": successful,
        "failed": failed,
        "results": results
    }


def main():

    print("\nPHYSIOVISION AI")
    print("MULTI-SCENARIO SYNTHETIC EXPERIMENT")
    print("=" * 65)

    scenarios = [
        {
            "heart_rate_bpm": 60,
            "noise_level": 0.05,
            "illumination_strength": 0.015,
            "seed": 42
        },
        {
            "heart_rate_bpm": 75,
            "noise_level": 0.08,
            "illumination_strength": 0.025,
            "seed": 123
        },
        {
            "heart_rate_bpm": 100,
            "noise_level": 0.15,
            "illumination_strength": 0.04,
            "seed": 456
        }
    ]

    experiment_results = []

    for scenario in scenarios:

        result = run_experiment(**scenario)

        experiment_results.append(result)

    print("\n\nFINAL EXPERIMENT SUMMARY")
    print("=" * 65)

    for result in experiment_results:

        print(
            f"Input: {result['heart_rate_bpm']:3d} BPM | "
            f"Successful: {result['successful']}/9 | "
            f"Failed: {result['failed']}/9"
        )

    print("\nIMPORTANT:")
    print(
        "These are controlled synthetic experiments. "
        "They do not establish real-world accuracy."
    )

    print(
        "The synthetic signal model itself requires "
        "validation against physiological measurements."
    )


if __name__ == "__main__":
    main()

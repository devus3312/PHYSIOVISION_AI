
import pandas as pd
import numpy as np
from pathlib import Path


def main():

    print("\n========== RGB DATA INSPECTION ==========\n")

    file_path = Path("results/5-gt_rgb_signals.csv")

    if not file_path.exists():
        print("ERROR: RGB CSV file not found.")
        return

    data = pd.read_csv(file_path)

    print("File loaded successfully.")
    print(f"Rows: {len(data)}")
    print(f"Columns: {len(data.columns)}")

    print("\nColumn names:")
    for column in data.columns:
        print(f"- {column}")

    print("\nFirst five rows:")
    print(data.head())

    print("\nTimestamp information:")

    if "timestamp_seconds" in data.columns:
        timestamps = data["timestamp_seconds"].to_numpy()

        print(f"Start: {timestamps[0]:.3f} seconds")
        print(f"End: {timestamps[-1]:.3f} seconds")

        differences = np.diff(timestamps)

        if len(differences) > 0:
            print(
                f"Average sampling rate: "
                f"{1 / np.mean(differences):.4f} FPS"
            )

    print("\nRGB signal quality checks:")

    regions = [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]

    channels = ["R", "G", "B"]

    for region in regions:

        print(f"\n{region.upper()}")

        for channel in channels:

            column = f"{region}_{channel}"

            if column not in data.columns:
                print(f"{column}: MISSING")
                continue

            values = data[column].to_numpy(dtype=float)

            print(
                f"{channel}: "
                f"Mean={np.mean(values):.3f}, "
                f"Std={np.std(values):.5f}, "
                f"Valid={np.isfinite(values).sum()}/{len(values)}"
            )

    print("\n========== INSPECTION COMPLETED ==========\n")


if __name__ == "__main__":
    main()

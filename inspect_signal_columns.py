
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent

rgb_file = root / "results" / "all_recordings" / "5-gt_rgb_signals.csv"
ppg_file = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1\5-gt\gtdump.xmp"
)

rgb = pd.read_csv(rgb_file)
ppg = pd.read_csv(ppg_file, header=None)

print("\nRGB CSV COLUMNS")
print(rgb.columns.tolist())

print("\nRGB FIRST FIVE ROWS")
print(rgb.head().to_string())

print("\nPPG FIRST FIVE ROWS")
print(ppg.head().to_string())

print("\nPPG COLUMN COUNT:", len(ppg.columns))

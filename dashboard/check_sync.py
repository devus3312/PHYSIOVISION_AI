
from pathlib import Path
import pandas as pd
import numpy as np

recording = "after-exercise"

rgb_path = Path("results/all_recordings") / f"{recording}_rgb_signals.csv"

gt_path = Path(
    r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1"
) / recording / "gtdump.xmp"

rgb = pd.read_csv(rgb_path)
gt = pd.read_csv(gt_path, header=None)

video_t = rgb["timestamp_seconds"].to_numpy()
ppg_t = gt.iloc[:, 0].to_numpy(dtype=float) / 1000.0

print("\nVIDEO")
print("Start:", video_t[0])
print("End:", video_t[-1])
print("Duration:", video_t[-1] - video_t[0])
print("FPS:", 1 / np.median(np.diff(video_t)))

print("\nPPG")
print("Start:", ppg_t[0])
print("End:", ppg_t[-1])
print("Duration:", ppg_t[-1] - ppg_t[0])
print("Sampling rate:", 1 / np.median(np.diff(ppg_t)))

print("\nCOMPARISON")
print("Start offset:", ppg_t[0] - video_t[0])
print(
    "Duration difference:",
    (ppg_t[-1] - ppg_t[0]) -
    (video_t[-1] - video_t[0])
)

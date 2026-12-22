
from pathlib import Path
import pandas as pd
import cv2

PROJECT_ROOT = Path(__file__).resolve().parent
DATASET_ROOT = Path(r"C:\Users\DELL\Downloads\DATASET_1\DATASET_1")

RECORDINGS = [
    "5-gt", "6-gt", "7-gt", "8-gt",
    "10-gt", "11-gt", "12-gt", "after-exercise"
]

results = []

print("\nPHYSIOVISION AI - ALL RECORDINGS TIME ALIGNMENT")
print("=" * 85)

for recording in RECORDINGS:
    print(f"\nChecking: {recording}")

    try:
        ppg_file = DATASET_ROOT / recording / "gtdump.xmp"
        video_file = DATASET_ROOT / recording / "vid.avi"
        rgb_file = (
            PROJECT_ROOT / "results" / "all_recordings"
            / f"{recording}_rgb_signals.csv"
        )

        # Read contact PPG timestamps (milliseconds -> seconds)
        ppg_data = pd.read_csv(ppg_file, header=None).to_numpy()
        ppg_timestamps = ppg_data[:, 0] / 1000.0

        # Read extracted RGB timestamps
        rgb_data = pd.read_csv(rgb_file)
        rgb_timestamps = rgb_data["timestamp_seconds"].to_numpy()

        # Read video metadata
        cap = cv2.VideoCapture(str(video_file))
        fps = cap.get(cv2.CAP_PROP_FPS)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        if fps <= 0 or frame_count <= 0:
            raise ValueError("Invalid video FPS or frame count")

        # Last frame timestamp: frame_count - 1, not frame_count
        expected_video_last = (frame_count - 1) / fps

        ppg_start = float(ppg_timestamps[0])
        ppg_end = float(ppg_timestamps[-1])
        rgb_start = float(rgb_timestamps[0])
        rgb_end = float(rgb_timestamps[-1])

        ppg_duration = ppg_end - ppg_start
        rgb_duration = rgb_end - rgb_start

        rgb_vs_video = rgb_end - expected_video_last
        start_offset = ppg_start - rgb_start
        endpoint_difference = ppg_end - rgb_end

        results.append({
            "recording": recording,
            "ppg_samples": len(ppg_timestamps),
            "rgb_samples": len(rgb_timestamps),
            "video_fps": fps,
            "video_frames": frame_count,
            "ppg_start_sec": ppg_start,
            "rgb_start_sec": rgb_start,
            "start_offset_sec": start_offset,
            "ppg_end_sec": ppg_end,
            "rgb_end_sec": rgb_end,
            "ppg_duration_sec": ppg_duration,
            "rgb_duration_sec": rgb_duration,
            "expected_video_last_sec": expected_video_last,
            "rgb_vs_video_last_sec": rgb_vs_video,
            "ppg_vs_rgb_endpoint_sec": endpoint_difference
        })

        print(f"PPG duration:             {ppg_duration:.4f} sec")
        print(f"RGB duration:             {rgb_duration:.4f} sec")
        print(f"Video FPS:                {fps:.4f}")
        print(f"Video frames:             {frame_count}")
        print(f"Expected video last time: {expected_video_last:.4f} sec")
        print(f"RGB vs video last frame:  {rgb_vs_video:.4f} sec")
        print(f"PPG - RGB start:          {start_offset:.4f} sec")
        print(f"PPG - RGB endpoint:       {endpoint_difference:.4f} sec")

    except Exception as error:
        print(f"ERROR: {error}")

# Save report
output_dir = PROJECT_ROOT / "results" / "time_alignment"
output_dir.mkdir(parents=True, exist_ok=True)

if results:
    report = pd.DataFrame(results)
    output_file = output_dir / "all_recordings_time_alignment.csv"
    report.to_csv(output_file, index=False)

    print("\n" + "=" * 85)
    print("ALL RECORDINGS CHECK COMPLETED")
    print(f"Report saved to:\n{output_file}")
    print("\nSUMMARY:")
    print(report.to_string(index=False))
else:
    print("\nNo recordings were successfully checked.")

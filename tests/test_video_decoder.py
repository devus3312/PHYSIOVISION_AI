
import subprocess
import numpy as np
import imageio_ffmpeg

VIDEO_PATH = (
    r"C:\Users\DELL\Downloads\DATASET_1"
    r"\DATASET_1\5-gt\vid.avi"
)

ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()

command = [
    ffmpeg_path,
    "-i", VIDEO_PATH,
    "-frames:v", "3",
    "-f", "rawvideo",
    "-pix_fmt", "bgr24",
    "-"
]

print("Starting FFmpeg decoder test...")

process = subprocess.Popen(
    command,
    stdout=subprocess.PIPE,
    stderr=subprocess.PIPE
)

frame_size = 640 * 480 * 3

try:
    for index in range(3):
        raw_frame = process.stdout.read(frame_size)

        if len(raw_frame) != frame_size:
            print(f"Frame {index}: decoding incomplete.")
            break

        frame = np.frombuffer(
            raw_frame, dtype=np.uint8
        ).reshape((480, 640, 3))

        print(
            f"Frame {index}: SUCCESS | "
            f"Shape: {frame.shape}"
        )

finally:
    process.kill()
    process.wait()

print("Decoder test completed.")

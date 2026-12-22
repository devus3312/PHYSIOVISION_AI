
import cv2
import time

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor
from src.signal_processing.rgb_signal_extractor import RGBSignalExtractor


def main():

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = None

    roi_extractor = ROIExtractor()

    signal_extractor = RGBSignalExtractor(
        max_samples=900
    )

    start_time = time.perf_counter()

    frame_count = 0
    fps = 0.0
    previous_time = start_time

    print("\n======================================")
    print("       PHYSIOVISION AI")
    print("       LIVE RGB COLLECTION")
    print("======================================")
    print("Press Q to stop collection.\n")

    try:

        detector = FaceDetector()

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            current_time = time.perf_counter()

            timestamp_seconds = current_time - start_time

            timestamp_ms = int(timestamp_seconds * 1000)

            landmarks = detector.detect_face(
                frame,
                timestamp_ms
            )

            if landmarks is not None:

                extracted_regions = roi_extractor.extract_regions(
                    frame,
                    landmarks
                )

                signal_extractor.extract_signals(
                    extracted_regions,
                    timestamp_seconds=timestamp_seconds
                )

                sample_counts = signal_extractor.get_sample_count()

                total_samples = sample_counts["forehead"]

                cv2.putText(
                    frame,
                    "FACE DETECTED",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    frame,
                    f"RGB SAMPLES: {total_samples}",
                    (20, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2
                )

                cv2.putText(
                    frame,
                    "FOREHEAD + BOTH CHEEKS",
                    (20, 105),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 255),
                    1
                )

            else:

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 35),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 0, 255),
                    2
                )

            frame_count += 1

            elapsed = current_time - previous_time

            if elapsed >= 1.0:

                fps = frame_count / elapsed

                frame_count = 0

                previous_time = current_time

            cv2.putText(
                frame,
                f"FPS: {fps:.1f}",
                (frame.shape[1] - 130, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 255, 255),
                2
            )

            cv2.putText(
                frame,
                "PHYSIOVISION AI",
                (20, frame.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2
            )

            cv2.imshow(
                "PHYSIOVISION AI - Timestamped RGB Collection",
                frame
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        if detector is not None:
            detector.close()

        camera.release()

        cv2.destroyAllWindows()

    # ======================================
    # COLLECTION SUMMARY
    # ======================================

    print("\n======================================")
    print("         COLLECTION SUMMARY")
    print("======================================")

    sample_counts = signal_extractor.get_sample_count()

    print("\nSAMPLE COUNTS:")

    for region, count in sample_counts.items():
        print(f"{region}: {count} samples")

    signals = signal_extractor.get_signals()

    print("\nRGB CHANNEL COUNTS:")

    for region, channels in signals.items():

        print(f"\n{region}:")

        for channel, values in channels.items():

            print(
                f"  {channel}: {len(values)} samples"
            )

    print("\nTIMESTAMP COUNTS:")

    timestamps = signal_extractor.get_timestamps()

    for region, values in timestamps.items():

        print(
            f"{region}: {len(values)} timestamps"
        )

    print("\nESTIMATED SAMPLING FREQUENCIES:")

    for region in [
        "forehead",
        "left_cheek",
        "right_cheek"
    ]:

        rate = signal_extractor.get_sampling_rate(region)

        if rate is not None:

            print(
                f"{region}: {rate:.2f} Hz"
            )

        else:

            print(
                f"{region}: Insufficient timestamp data"
            )

    print("\n======================================")
    print("RGB COLLECTION TEST COMPLETED")
    print("======================================")


if __name__ == "__main__":
    main()

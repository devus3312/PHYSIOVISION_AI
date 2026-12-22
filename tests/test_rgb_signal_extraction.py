
import cv2
import time

from src.face_detection.face_detector import FaceDetector
from src.roi_extraction.roi_extractor import ROIExtractor
from src.signal_processing.rgb_signal_extractor import RGBSignalExtractor


def main():

    detector = FaceDetector()
    roi_extractor = ROIExtractor()
    signal_extractor = RGBSignalExtractor(max_samples=900)

    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("Error: Could not open webcam.")
        detector.close()
        return

    start_time = time.perf_counter()
    frame_count = 0

    print("RGB Signal Extraction Started")
    print("Press Q to stop.")

    try:
        while True:

            ret, frame = cap.read()

            if not ret:
                print("Error: Could not read webcam frame.")
                break

            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            landmarks = detector.detect_face(
                frame,
                timestamp_ms
            )

            display = frame.copy()

            if landmarks is not None:

                extracted_regions = roi_extractor.extract_regions(
                    frame,
                    landmarks
                )

                rgb_results = signal_extractor.extract_signals(
                    extracted_regions
                )

                frame_count += 1

                y_position = 30

                for region_name, values in rgb_results.items():

                    if values is not None:

                        text = (
                            f"{region_name}: "
                            f"R={values['R']:.1f} "
                            f"G={values['G']:.1f} "
                            f"B={values['B']:.1f}"
                        )

                        cv2.putText(
                            display,
                            text,
                            (10, y_position),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.48,
                            (0, 255, 0),
                            1
                        )

                    y_position += 25

                counts = signal_extractor.get_sample_count()

                cv2.putText(
                    display,
                    f"Frames collected: {frame_count}",
                    (10, y_position + 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    display,
                    "No face detected",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            cv2.imshow(
                "PHYSIOVISION AI - RGB Signal Extraction",
                display
            )

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:

        cap.release()
        detector.close()
        cv2.destroyAllWindows()

    signals = signal_extractor.get_signals()

    print("\nRGB Signal Extraction Results")
    print("--------------------------------")

    for region_name, channels in signals.items():

        print(f"\n{region_name}:")

        for channel, values in channels.items():

            print(
                f"{channel} channel: "
                f"{len(values)} samples"
            )

    print("\nRGB Signal Extraction Completed!")


if __name__ == "__main__":
    main()

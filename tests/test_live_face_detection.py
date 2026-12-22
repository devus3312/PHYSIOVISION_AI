
import cv2
import time
import numpy as np

from src.face_detection.face_detector import FaceDetector


def main():

    print("\n===================================")
    print("       PHYSIOVISION AI")
    print("     LIVE FACE DETECTION")
    print("===================================\n")

    camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

    if not camera.isOpened():
        raise RuntimeError(
            "Could not open webcam. Check camera permissions."
        )

    camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    detector = None

    start_time = time.perf_counter()
    previous_time = start_time
    frame_count = 0

    try:

        detector = FaceDetector()

        while True:

            success, frame = camera.read()

            if not success:
                print("Unable to read webcam frame.")
                break

            frame = cv2.flip(frame, 1)

            # Monotonically increasing MediaPipe timestamps
            timestamp_ms = int(
                (time.perf_counter() - start_time) * 1000
            )

            landmarks = detector.detect_face(
                frame,
                timestamp_ms
            )

            if landmarks is not None:

                height, width = frame.shape[:2]

                points = []

                for landmark in landmarks:

                    x = int(landmark.x * width)
                    y = int(landmark.y * height)

                    points.append((x, y))

                # Draw facial landmarks
                for x, y in points:

                    if 0 <= x < width and 0 <= y < height:

                        cv2.circle(
                            frame,
                            (x, y),
                            1,
                            (0, 255, 0),
                            -1
                        )

                cv2.putText(
                    frame,
                    "FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )

            else:

                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 0, 255),
                    2
                )

            # Calculate FPS
            frame_count += 1

            current_time = time.perf_counter()
            elapsed = current_time - previous_time

            if elapsed >= 1.0:

                fps = frame_count / elapsed
                frame_count = 0
                previous_time = current_time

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
                "PHYSIOVISION AI - Live Face Detection",
                frame
            )

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

    finally:

        if detector is not None:
            detector.close()

        camera.release()
        cv2.destroyAllWindows()

    print("\nLive detection stopped.")


if __name__ == "__main__":
    main()

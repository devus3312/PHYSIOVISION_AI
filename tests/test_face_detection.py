import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
from src.face_detection.face_detector import FaceDetector

def main():
    detector = FaceDetector()
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        detector.close()
        return

    print("Webcam started! Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("ERROR: Could not read camera frame.")
                break

            timestamp_ms = int(
                cv2.getTickCount() / cv2.getTickFrequency() * 1000
            )

            landmarks = detector.detect_face(frame, timestamp_ms)

            if landmarks:
                cv2.putText(
                    frame,
                    "FACE DETECTED",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 255, 0),
                    2
                )
            else:
                cv2.putText(
                    frame,
                    "NO FACE DETECTED",
                    (30, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1,
                    (0, 0, 255),
                    2
                )

            cv2.imshow("PHYSIOVISION AI - Face Detection", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        cv2.destroyAllWindows()
        detector.close()
        print("Webcam test completed.")


if __name__ == "__main__":
    main()
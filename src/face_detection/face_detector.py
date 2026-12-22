import cv2
import mediapipe as mp


class FaceDetector:
    def __init__(self, model_path="models/face_landmarker.task"):
        self.model_path = model_path

        BaseOptions = mp.tasks.BaseOptions
        FaceLandmarker = mp.tasks.vision.FaceLandmarker
        FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = FaceLandmarkerOptions(
            base_options=BaseOptions(
                model_asset_path=self.model_path
            ),
            running_mode=RunningMode.VIDEO,
            num_faces=1
        )

        self.landmarker = FaceLandmarker.create_from_options(options)

    def detect_face(self, frame, timestamp_ms):
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        results = self.landmarker.detect_for_video(
            mp_image,
            timestamp_ms
        )

        if results.face_landmarks:
            return results.face_landmarks[0]

        return None

    def close(self):
        self.landmarker.close()
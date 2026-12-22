
import cv2
import numpy as np


class ROIExtractor:

    def __init__(self):

        self.regions = {
            "forehead": [
                10, 338, 297, 332, 284, 251, 389,
                356, 127, 162, 21, 54, 103, 67, 109
            ],

            "left_cheek": [
                116, 117, 118, 119, 100, 126, 142, 36,
                205, 206, 207, 187, 147, 123
            ],

            "right_cheek": [
                345, 346, 347, 348, 329, 355, 371, 266,
                425, 426, 427, 411, 376, 352
            ]
        }

    def extract_regions(self, frame, landmarks):

        if frame is None or frame.size == 0:
            return {}

        height, width = frame.shape[:2]

        extracted_regions = {}

        for region_name, indices in self.regions.items():

            points = []

            for index in indices:

                if index >= len(landmarks):
                    continue

                landmark = landmarks[index]

                x_normalized = landmark.x
                y_normalized = landmark.y

                if not (
                    np.isfinite(x_normalized)
                    and np.isfinite(y_normalized)
                ):
                    continue

                x = int(x_normalized * width)
                y = int(y_normalized * height)

                x = np.clip(x, 0, width - 1)
                y = np.clip(y, 0, height - 1)

                points.append([x, y])

            if len(points) < 3:

                extracted_regions[region_name] = None
                continue

            points = np.array(
                points,
                dtype=np.int32
            )

            hull = cv2.convexHull(points)

            full_mask = np.zeros(
                (height, width),
                dtype=np.uint8
            )

            cv2.fillConvexPoly(
                full_mask,
                hull,
                255
            )

            x, y, w, h = cv2.boundingRect(hull)

            if w <= 0 or h <= 0:

                extracted_regions[region_name] = None
                continue

            # Crop original frame.
            roi = frame[y:y + h, x:x + w].copy()

            # Crop corresponding binary mask.
            roi_mask = full_mask[y:y + h, x:x + w].copy()

            # Apply mask to image.
            masked_roi = cv2.bitwise_and(
                roi,
                roi,
                mask=roi_mask
            )

            # Store image and mask together.
            extracted_regions[region_name] = {
                "image": masked_roi,
                "mask": roi_mask,
                "bounds": (x, y, w, h),
                "landmarks": points
            }

        return extracted_regions

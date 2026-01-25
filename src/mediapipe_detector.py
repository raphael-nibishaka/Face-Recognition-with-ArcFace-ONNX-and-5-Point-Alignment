"""
mediapipe_detector.py - Pure MediaPipe detection (alternative to Haar)
Responsibility: Detect faces and extract landmarks using only MediaPipe
"""
import cv2
import numpy as np
import mediapipe as mp
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class MediaPipeDetector:
    """
    All-in-one MediaPipe detector for faces and landmarks.
    More reliable than Haar but slightly slower.
    """
    def __init__(self, model_path="models/face_landmarker.task"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Face Landmarker model not found at {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=5,  # Detect up to 5 faces
            min_face_detection_confidence=0.3  # Lower threshold for better detection
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        # Indices for 5-point alignment
        self.landmark_indices = [33, 263, 1, 61, 291]

    def detect(self, image):
        """
        Detect faces and extract landmarks.

        Args:
            image: RGB image (H, W, 3)

        Returns:
            list of dicts with 'bbox' and 'landmarks'
        """
        h, w, _ = image.shape

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)

        # Detect
        result = self.detector.detect(mp_image)

        detections = []

        if result.face_landmarks:
            for face_landmarks in result.face_landmarks:
                # Extract 5 key landmarks
                landmarks_5 = []
                for idx in self.landmark_indices:
                    lm = face_landmarks[idx]
                    px, py = lm.x * w, lm.y * h
                    landmarks_5.append([px, py])

                landmarks_np = np.array(landmarks_5, dtype=np.float32)

                # Compute bounding box from all landmarks
                x_coords = [lm.x * w for lm in face_landmarks]
                y_coords = [lm.y * h for lm in face_landmarks]

                x1 = int(min(x_coords))
                y1 = int(min(y_coords))
                x2 = int(max(x_coords))
                y2 = int(max(y_coords))

                bbox = [x1, y1, x2, y2]

                detections.append({
                    'bbox': bbox,
                    'landmarks': landmarks_np,
                    'score': 1.0
                })

        return detections


def test_mediapipe_detector():
    """Test MediaPipe-only detection"""
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.camera import Camera

    print("=== MediaPipe Detection Test ===")
    print("Press 'q' to quit")

    camera = Camera()
    detector = MediaPipeDetector()

    cv2.namedWindow("MediaPipe Detection", cv2.WINDOW_AUTOSIZE)

    landmark_names = ["L_Eye", "R_Eye", "Nose", "L_Mouth", "R_Mouth"]

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        # Detect faces
        detections = detector.detect(frame_rgb)

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        for det in detections:
            bbox = det['bbox']
            landmarks = det['landmarks']

            # Draw bbox
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Draw landmarks
            for i, (x, y) in enumerate(landmarks):
                cv2.circle(frame_bgr, (int(x), int(y)), 3, (0, 0, 255), -1)
                cv2.putText(frame_bgr, landmark_names[i],
                           (int(x) + 5, int(y) - 5),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)

        cv2.putText(frame_bgr, f"Faces: {len(detections)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("MediaPipe Detection", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_mediapipe_detector()

"""
landmarks.py - 5-point facial landmark extraction using MediaPipe
Responsibility: Test landmark detection and visualization
"""
import cv2
import numpy as np
import mediapipe as mp
import os

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class LandmarkExtractor:
    """
    Extract exactly 5 facial landmarks using MediaPipe Face Mesh.
    Landmarks: Left Eye, Right Eye, Nose, Left Mouth, Right Mouth
    """
    def __init__(self, model_path="models/face_landmarker.task"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Face Landmarker model not found at {model_path}")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        # Indices for 5-point alignment
        # Left Eye: 33, Right Eye: 263, Nose: 1, Left Mouth: 61, Right Mouth: 291
        self.landmark_indices = [33, 263, 1, 61, 291]

    def extract(self, image, bbox=None):
        """
        Extract 5 landmarks from face region.

        Args:
            image: RGB image (H, W, 3)
            bbox: Optional [x1, y1, x2, y2] to crop face region

        Returns:
            5x2 numpy array of landmarks [[x, y], ...] or None if no face
        """
        h, w, _ = image.shape

        # Optionally crop to bbox for efficiency
        if bbox is not None:
            x1, y1, x2, y2 = bbox
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            face_img = image[y1:y2, x1:x2]
            offset_x, offset_y = x1, y1
        else:
            face_img = image
            offset_x, offset_y = 0, 0

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=face_img)

        # Detect
        result = self.detector.detect(mp_image)

        if not result.face_landmarks:
            return None

        # Extract 5 key points
        face_landmarks = result.face_landmarks[0]
        landmarks_5 = []

        fh, fw = face_img.shape[:2]
        for idx in self.landmark_indices:
            lm = face_landmarks[idx]
            px = lm.x * fw + offset_x
            py = lm.y * fh + offset_y
            landmarks_5.append([px, py])

        return np.array(landmarks_5, dtype=np.float32)


def test_landmarks():
    """Test landmark extraction and visualization"""
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.camera import Camera
    from src.detect import HaarFaceDetector

    print("=== Landmark Extraction Test ===")
    print("Press 'q' to quit")

    camera = Camera()
    detector = HaarFaceDetector()
    extractor = LandmarkExtractor()

    cv2.namedWindow("Landmarks Test", cv2.WINDOW_AUTOSIZE)

    landmark_names = ["L_Eye", "R_Eye", "Nose", "L_Mouth", "R_Mouth"]

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        # Detect face
        bboxes = detector.detect(frame_rgb)

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        for bbox in bboxes:
            # Draw bbox
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Extract landmarks
            landmarks = extractor.extract(frame_rgb, bbox)

            if landmarks is not None:
                # Draw landmarks
                for i, (x, y) in enumerate(landmarks):
                    cv2.circle(frame_bgr, (int(x), int(y)), 3, (0, 0, 255), -1)
                    cv2.putText(frame_bgr, landmark_names[i],
                               (int(x) + 5, int(y) - 5),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.3, (255, 255, 0), 1)

        cv2.imshow("Landmarks Test", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_landmarks()

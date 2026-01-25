import cv2
import numpy as np
import mediapipe as mp
import os

# Import Tasks API
from mediapipe.tasks import python
from mediapipe.tasks.python import vision

class FaceDetector:
    """
    Face detector using MediaPipe Tasks API (FaceLandmarker).
    Extracts exactly 5 facial landmarks for alignment:
    - Left Eye: 33
    - Right Eye: 263
    - Nose: 1
    - Left Mouth: 61
    - Right Mouth: 291
    """
    def __init__(self, model_path="models/face_landmarker.task", min_detection_confidence=0.5):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Face Landmarker model not found at {model_path}. "
                                    "Please download it from Google (see README).")

        base_options = python.BaseOptions(model_asset_path=model_path)
        options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
            num_faces=1,
            min_face_detection_confidence=min_detection_confidence
        )
        self.detector = vision.FaceLandmarker.create_from_options(options)

        # Indices for 5-point alignment
        self.landmark_indices = [33, 263, 1, 61, 291]

    def detect(self, image):
        """
        Detect faces in the image.

        Args:
            image: RGB image (H, W, 3) (numpy array)

        Returns:
            list of dicts, where each dict contains:
                'bbox': [x1, y1, x2, y2] (int)
                'landmarks': 5x2 numpy array [[x,y], ...]
                'score': float confidence
        """
        h, w, _ = image.shape

        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)

        # Detect
        result = self.detector.detect(mp_image)

        detections = []

        if result.face_landmarks:
            for face_landmarks in result.face_landmarks:
                # face_landmarks is a list of NormalizedLandmark

                # 1. Extract 5 Key Landmarks
                landmarks_5 = []
                for idx in self.landmark_indices:
                    lm = face_landmarks[idx]
                    px, py = lm.x * w, lm.y * h
                    landmarks_5.append([px, py])

                landmarks_np = np.array(landmarks_5, dtype=np.float32)

                # 2. Compute Bounding Box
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
                    'score': 1.0 # Tasks API doesn't expose confidence in standard result easily?
                    # Actually result.face_blendshapes or result.facial_transformation_matrixs might not help.
                    # We assume 1.0 if returned.
                })

        return detections

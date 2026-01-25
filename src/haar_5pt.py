"""
haar_5pt.py - Hybrid detection: Haar for bounding box + MediaPipe for landmarks
Responsibility: Combine Haar Cascade and MediaPipe for efficient pipeline
"""
import cv2
import numpy as np
import os

from src.detect import HaarFaceDetector
from src.landmarks import LandmarkExtractor

class HybridDetector:
    """
    Hybrid face detection pipeline:
    1. Haar Cascade for fast bounding box detection
    2. MediaPipe Face Mesh for accurate 5-point landmarks
    """
    def __init__(self, landmark_model_path="models/face_landmarker.task"):
        self.haar_detector = HaarFaceDetector()
        self.landmark_extractor = LandmarkExtractor(landmark_model_path)

    def detect(self, image):
        """
        Detect faces and extract 5-point landmarks.

        Args:
            image: RGB image (H, W, 3)

        Returns:
            list of dicts with 'bbox' and 'landmarks'
        """
        # Step 1: Fast Haar detection for bounding boxes
        bboxes = self.haar_detector.detect(image)

        results = []

        # Step 2: Extract landmarks for each detected face
        for bbox in bboxes:
            landmarks = self.landmark_extractor.extract(image, bbox)

            if landmarks is not None:
                results.append({
                    'bbox': bbox,
                    'landmarks': landmarks,
                    'score': 1.0
                })

        return results


def test_hybrid():
    """Test hybrid detection pipeline"""
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.camera import Camera

    print("=== Hybrid Detection Test (Haar + MediaPipe) ===")
    print("Press 'q' to quit")

    camera = Camera()
    detector = HybridDetector()

    cv2.namedWindow("Hybrid Detection", cv2.WINDOW_AUTOSIZE)

    landmark_names = ["L_Eye", "R_Eye", "Nose", "L_Mouth", "R_Mouth"]

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        # Detect faces with landmarks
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

        cv2.imshow("Hybrid Detection", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_hybrid()

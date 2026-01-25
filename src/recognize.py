"""
recognize.py - Real-time face recognition integration
Responsibility: Complete pipeline for live recognition
"""
import cv2
import os
import argparse
import numpy as np
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.camera import Camera
from src.mediapipe_detector import MediaPipeDetector
from src.align import FaceAligner
from src.embed import ArcFaceEmbedder
from src.database import FaceDatabase
from src.utils import draw_bbox_and_label

DEFAULT_THRESHOLD = 0.45

def main():
    parser = argparse.ArgumentParser(description="Real-time face recognition")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                       help="Cosine similarity threshold")
    args = parser.parse_args()

    threshold = args.threshold

    # Initialize pipeline
    try:
        print("Loading recognition system...")
        camera = Camera()
        detector = MediaPipeDetector()
        aligner = FaceAligner()
        embedder = ArcFaceEmbedder()
        db = FaceDatabase()

        identities = list(db.get_identities())
        print(f"✓ Database loaded with {len(identities)} identities: {identities}")
    except Exception as e:
        print(f"✗ Initialization error: {e}")
        return

    print(f"\n=== Face Recognition Started ===")
    print(f"Threshold: {threshold}")
    print("Press 'q' to quit\n")

    cv2.namedWindow("Face Recognition", cv2.WINDOW_AUTOSIZE)

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        # Detect faces
        detections = detector.detect(frame_rgb)

        for det in detections:
            bbox = det['bbox']
            landmarks = det['landmarks']

            # Align face
            aligned_face = aligner.align(frame_rgb, landmarks)

            # Extract embedding
            embedding = embedder.get_embedding(aligned_face)

            # Identify
            name, score = db.find_nearest(embedding)

            # Threshold decision
            if score >= threshold:
                label = f"{name} ({score:.2f})"
                color = (0, 255, 0)  # Green
            else:
                label = f"Unknown ({score:.2f})"
                color = (0, 0, 255)  # Red

            draw_bbox_and_label(frame_bgr, bbox, label, color)

            # Draw landmarks
            for (x, y) in landmarks:
                cv2.circle(frame_bgr, (int(x), int(y)), 2, (255, 0, 0), -1)

        cv2.imshow("Face Recognition", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()
    print("\n✓ Recognition stopped")

if __name__ == "__main__":
    main()

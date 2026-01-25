"""
enroll.py - Database construction through face enrollment
Responsibility: Capture multiple samples per identity and build embedding database
"""
import cv2
import os
import sys
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.camera import Camera
from src.mediapipe_detector import MediaPipeDetector
from src.align import FaceAligner
from src.embed import ArcFaceEmbedder
from src.database import FaceDatabase
from src.utils import draw_bbox_and_label

ENROLL_DATA_DIR = "data/enroll"

def main():
    print("\n" + "="*50)
    print("FACE ENROLLMENT SYSTEM")
    print("="*50)

    if len(sys.argv) < 2:
        print("\nEnter the name of the person to enroll:")
        person_name = input("Name: ").strip()
    else:
        person_name = sys.argv[1]

    if not person_name:
        print("✗ Error: Name cannot be empty.")
        return

    print(f"\n→ Enrolling: {person_name}")
    print("="*50 + "\n")

    # Initialize components
    print("Initializing enrollment system...")
    try:
        camera = Camera()
        detector = MediaPipeDetector()
        aligner = FaceAligner()
        embedder = ArcFaceEmbedder()
        db = FaceDatabase()
    except Exception as e:
        print(f"Initialization failed: {e}")
        return

    # Prepare save directory
    save_dir = os.path.join(ENROLL_DATA_DIR, person_name)
    os.makedirs(save_dir, exist_ok=True)

    embeddings = []

    print(f"\n=== Enrolling: {person_name} ===")
    print("Press 's' to save a face sample (capture 5-10 samples)")
    print("Press 'q' to finish enrollment\n")

    sample_count = 0

    cv2.namedWindow("Enrollment", cv2.WINDOW_AUTOSIZE)

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        # Detect faces
        detections = detector.detect(frame_rgb)

        target_face = None
        max_area = 0

        for det in detections:
            bbox = det['bbox']
            draw_bbox_and_label(frame_bgr, bbox, "Target", (0, 255, 0))

            # Draw landmarks
            for (x, y) in det['landmarks']:
                cv2.circle(frame_bgr, (int(x), int(y)), 2, (0, 0, 255), -1)

            # Pick largest face
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            if w * h > max_area:
                max_area = w * h
                target_face = det

        cv2.putText(frame_bgr, f"Samples: {sample_count}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)
        cv2.imshow("Enrollment", frame_bgr)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s'):
            if target_face is not None:
                # Align face
                aligned_img = aligner.align(frame_rgb, target_face['landmarks'])

                # Get embedding
                emb = embedder.get_embedding(aligned_img)
                embeddings.append(emb)

                # Save aligned face image
                sample_filename = f"{sample_count:03d}.jpg"
                cv2.imwrite(
                    os.path.join(save_dir, sample_filename),
                    cv2.cvtColor(aligned_img, cv2.COLOR_RGB2BGR)
                )

                sample_count += 1
                print(f"✓ Captured sample {sample_count}")
            else:
                print("✗ No face detected!")

        elif key == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()

    if len(embeddings) > 0:
        print(f"\nEnrolling {person_name} with {len(embeddings)} samples...")
        db.add_identity(person_name, embeddings)
        print("✓ Enrollment complete!")
    else:
        print("✗ No samples captured. Aborting.")

if __name__ == "__main__":
    main()

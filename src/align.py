"""
align.py - Geometric face alignment using 5-point affine transformation
Responsibility: Test alignment transformation and visualization
"""
import utils.session
import numpy as np
import cv2
import os

class FaceAligner:
    """
    Performs 5-point affine alignment (similarity transformation) to align
    faces to a canonical template for ArcFace (112x112).
    """
    def __init__(self):
        # Canonical 5-point facial landmarks for 112x112 input
        # Coordinates: [Left Eye, Right Eye, Nose, Left Mouth, Right Mouth]
        # These are standard reference points used in InsightFace/ArcFace
        self.reference_pts = np.array([
            [38.2946, 51.6963],
            [73.5318, 51.5014],
            [56.0252, 71.7366],
            [41.5493, 92.3655],
            [70.7299, 92.2041]
        ], dtype=np.float32)

    def align(self, image, landmarks):
        """
        Align the face image using 5 landmarks.

        Args:
            image: RGB image (H, W, 3)
            landmarks: 5x2 array of points [[x1, y1], [x2, y2], ...]
                       Order: Left Eye, Right Eye, Nose, Left Mouth, Right Mouth

        Returns:
            aligned_face: 112x112 RGB image
        """
        assert landmarks.shape == (5, 2), "Landmarks must be 5x2 array"

        # Estimate the affine matrix (similarity transform)
        M, _ = cv2.estimateAffinePartial2D(landmarks, self.reference_pts, method=cv2.LMEDS)

        if M is None:
            # Fallback
            M = cv2.getAffineTransform(landmarks[:3], self.reference_pts[:3])

        # Warp the image
        aligned_face = cv2.warpAffine(image, M, (112, 112), borderValue=0.0)

        return aligned_face


def test_alignment():
    """Test face alignment and show before/after"""
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.camera import Camera
    from src.detect import HaarFaceDetector
    from src.landmarks import LandmarkExtractor

    print("=== Face Alignment Test ===")
    print("Press 'q' to quit")

    camera = Camera()
    detector = HaarFaceDetector()
    extractor = LandmarkExtractor()
    aligner = FaceAligner()

    cv2.namedWindow("Original", cv2.WINDOW_AUTOSIZE)
    cv2.namedWindow("Aligned 112x112", cv2.WINDOW_AUTOSIZE)

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        # Detect face
        bboxes = detector.detect(frame_rgb)

        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if bboxes:
            bbox = bboxes[0]  # Take first face
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

            # Extract landmarks
            landmarks = extractor.extract(frame_rgb, bbox)

            if landmarks is not None:
                # Draw landmarks
                for (x, y) in landmarks:
                    cv2.circle(frame_bgr, (int(x), int(y)), 3, (0, 0, 255), -1)

                # Align face
                aligned_rgb = aligner.align(frame_rgb, landmarks)
                aligned_bgr = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2BGR)

                # Show aligned face (upscale for visibility)
                aligned_display = cv2.resize(aligned_bgr, (224, 224), interpolation=cv2.INTER_NEAREST)
                cv2.imshow("Aligned 112x112", aligned_display)

        cv2.imshow("Original", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_alignment()

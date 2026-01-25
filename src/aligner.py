import numpy as np
import cv2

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

        # Estimate the affine matrix (similarity transform: scale + rotation + translation)
        # cv2.estimateAffinePartial2D provides the best fit for mapping landmarks to reference
        # method=cv2.LMEDS or RANSAC can be used for robustness, but 5 points is exact enough usually.
        # We just want standard least squares if points are reliable.
        # However, estimateAffinePartial2D handles the similarity constraint (no shear).

        M, _ = cv2.estimateAffinePartial2D(landmarks, self.reference_pts, method=cv2.LMEDS)

        if M is None:
            # Fallback (rarely happens with 5 points unless collinear)
            # Try plain affine if partial fails, though partial is preferred for face recognition
            M = cv2.getAffineTransform(landmarks[:3], self.reference_pts[:3])

        # Warp the image
        # borderValue=0.0 means black padding
        aligned_face = cv2.warpAffine(image, M, (112, 112), borderValue=0.0)

        return aligned_face

# Usage example:
# aligner = FaceAligner()
# face = aligner.align(img, points)

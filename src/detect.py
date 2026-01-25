"""
detect.py - Face bounding box detection using Haar Cascade
Responsibility: Test face detection and bounding box visualization
"""
import cv2
import os

class HaarFaceDetector:
    """
    Fast face detection using Haar Cascade.
    Used for initial bounding box detection before landmark extraction.
    """
    def __init__(self):
        # Load Haar Cascade (comes with OpenCV)
        cascade_path = cv2.data.haarcascades + 'haarcascade_frontalface_default.xml'
        self.face_cascade = cv2.CascadeClassifier(cascade_path)

        if self.face_cascade.empty():
            raise RuntimeError("Failed to load Haar Cascade")

    def detect(self, image):
        """
        Detect faces and return bounding boxes.

        Args:
            image: RGB image (H, W, 3)

        Returns:
            list of bounding boxes [[x, y, w, h], ...]
        """
        # Haar works on grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)

        # Detect faces
        faces = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )

        # Convert to [x1, y1, x2, y2] format
        bboxes = []
        for (x, y, w, h) in faces:
            bboxes.append([x, y, x + w, y + h])

        return bboxes


def test_detection():
    """Test face detection with bounding boxes"""
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.camera import Camera

    print("=== Face Detection Test ===")
    print("Press 'q' to quit")

    camera = Camera()
    detector = HaarFaceDetector()

    cv2.namedWindow("Face Detection", cv2.WINDOW_AUTOSIZE)

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        # Detect faces
        bboxes = detector.detect(frame_rgb)

        # Draw bounding boxes
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        for bbox in bboxes:
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame_bgr, "Face", (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Show count
        cv2.putText(frame_bgr, f"Faces: {len(bboxes)}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        cv2.imshow("Face Detection", frame_bgr)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_detection()

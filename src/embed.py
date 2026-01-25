"""
embed.py - ArcFace embedding extraction
Responsibility: Test embedding extraction from aligned faces
"""
import onnxruntime as ort
import numpy as np
import cv2
import os

class ArcFaceEmbedder:
    """
    Wrapper for ArcFace ONNX model.
    Extracts 512-D L2-normalized embeddings.
    """
    def __init__(self, model_path="models/arcface.onnx"):
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"ArcFace model not found at {model_path}")

        # Initialize ONNX Runtime session (CPU only)
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Expected input shape
        self.input_shape = self.session.get_inputs()[0].shape
        print(f"[ArcFace] Model input shape: {self.input_shape}")

    def get_embedding(self, aligned_face):
        """
        Get the 512-D embedding for an aligned face.

        Args:
            aligned_face: 112x112 RGB image (numpy array), uint8

        Returns:
            embedding: 512-D float32 numpy array, L2 normalized
        """
        # Preprocessing
        # 1. Convert to float32
        img = aligned_face.astype(np.float32)

        # 2. Normalize to [-1, 1]
        img = (img - 127.5) / 127.5

        # 3. Handle Input Layout (NCHW vs NHWC)
        input_shape = self.input_shape

        if len(input_shape) == 4:
            if input_shape[1] == 3:
                # Expects NCHW
                img = np.transpose(img, (2, 0, 1))  # HWC -> CHW
            # else: Assume NHWC, leave as HWC

        # 4. Add batch dimension
        img = np.expand_dims(img, axis=0)

        # Inference
        outputs = self.session.run([self.output_name], {self.input_name: img})
        embedding = outputs[0][0]  # First batch element

        # 5. L2 Normalize (Critical step for ArcFace)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding
        embedding = embedding / norm

        return embedding


def test_embedding():
    """Test embedding extraction"""
    import sys
    sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
    from src.camera import Camera
    from src.detect import HaarFaceDetector
    from src.landmarks import LandmarkExtractor
    from src.align import FaceAligner

    print("=== Embedding Extraction Test ===")
    print("Press 's' to capture and show embedding")
    print("Press 'q' to quit")

    camera = Camera()
    detector = HaarFaceDetector()
    extractor = LandmarkExtractor()
    aligner = FaceAligner()
    embedder = ArcFaceEmbedder()

    cv2.namedWindow("Embedding Test", cv2.WINDOW_AUTOSIZE)

    while True:
        frame_rgb = camera.get_frame()
        if frame_rgb is None:
            break

        bboxes = detector.detect(frame_rgb)
        frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)

        if bboxes:
            bbox = bboxes[0]
            x1, y1, x2, y2 = bbox
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)

            landmarks = extractor.extract(frame_rgb, bbox)

            if landmarks is not None:
                for (x, y) in landmarks:
                    cv2.circle(frame_bgr, (int(x), int(y)), 3, (0, 0, 255), -1)

        cv2.putText(frame_bgr, "Press 's' to extract embedding", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        cv2.imshow("Embedding Test", frame_bgr)

        key = cv2.waitKey(1) & 0xFF

        if key == ord('s') and bboxes and landmarks is not None:
            # Extract embedding
            aligned = aligner.align(frame_rgb, landmarks)
            embedding = embedder.get_embedding(aligned)

            print(f"\nEmbedding shape: {embedding.shape}")
            print(f"Embedding norm: {np.linalg.norm(embedding):.6f}")
            print(f"First 10 values: {embedding[:10]}")
            print(f"Min: {embedding.min():.4f}, Max: {embedding.max():.4f}")

        elif key == ord('q'):
            break

    camera.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    test_embedding()

import onnxruntime as ort
import numpy as np

class ArcFaceModel:
    """
    Wrapper for ArcFace ONNX model.
    """
    def __init__(self, model_path):
        if not ort:
            raise ImportError("onnxruntime is required.")

        # Initialize ONNX Runtime session
        # We explicitly set providers to CPU to match constraints, though 'CPUExecutionProvider' is default.
        self.session = ort.InferenceSession(model_path, providers=['CPUExecutionProvider'])

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        # Expected input shape
        self.input_shape = self.session.get_inputs()[0].shape
        # usually [1, 3, 112, 112]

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
        # (img - 127.5) / 127.5
        img = (img - 127.5) / 127.5

        # 3. Handle Input Layout (NCHW vs NHWC)
        # Check expected shape from ONNX model
        input_shape = self.input_shape

        # Heuristic: Check where the channel dimension (3) is likely to be
        # Standard: NCHW -> (1, 3, 112, 112)
        # TF/Keras: NHWC -> (1, 112, 112, 3)

        if len(input_shape) == 4:
            if input_shape[1] == 3:
                # Expects NCHW
                img = np.transpose(img, (2, 0, 1)) # HWC -> CHW
            # else: Assume NHWC, leave as HWC

        # 4. Add batch dimension
        img = np.expand_dims(img, axis=0)

        # Double check against expected input
        # Note: input_shape might have dynamic dims (None or string), so simple equality might fail
        # but the transpose logic above is the main fix.

        # Inference
        outputs = self.session.run([self.output_name], {self.input_name: img})
        embedding = outputs[0][0] # First batch element

        # 5. L2 Normalize (Critical step for ArcFace)
        norm = np.linalg.norm(embedding)
        if norm == 0:
            return embedding # Should not happen usually
        embedding = embedding / norm

        return embedding

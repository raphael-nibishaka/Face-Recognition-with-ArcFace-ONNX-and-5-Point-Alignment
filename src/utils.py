import numpy as np
import cv2

def cosine_similarity(embedding1, embedding2):
    """
    Compute cosine similarity between two embeddings.
    Embeddings are assumed to be L2 normalized (unit vectors).
    In that case, cosine similarity is just the dot product.

    Args:
        embedding1: (D,) numpy array
        embedding2: (D,) numpy array

    Returns:
        float: similarity score [-1.0, 1.0]
    """
    # Ensure they are 1D arrays
    e1 = embedding1.flatten()
    e2 = embedding2.flatten()

    # If not normalized, normalize them (though model should do it)
    # We'll assume strict L2 normalization from the model as per requirements.
    # But for safety in utilities:
    norm1 = np.linalg.norm(e1)
    norm2 = np.linalg.norm(e2)

    if norm1 == 0 or norm2 == 0:
        return 0.0

    return np.dot(e1, e2) / (norm1 * norm2)

def read_image(path):
    """
    Read an image from path and convert to RGB.
    Returns None if failed.
    """
    image = cv2.imread(path)
    if image is None:
        return None
    # Convert BGR (OpenCV default) to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image

def draw_bbox_and_label(image, bbox, label, color=(0, 255, 0)):
    """
    Draw bounding box and label on the image.
    bbox: [x, y, w, h] or [x1, y1, x2, y2] depends on detector.
    We will standardize on [x1, y1, x2, y2] int.
    """
    x1, y1, x2, y2 = map(int, bbox[:4])
    cv2.rectangle(image, (x1, y1), (x2, y2), color, 2)

    if label:
        y_pos = y1 - 10 if y1 - 10 > 10 else y1 + 10
        cv2.putText(image, label, (x1, y_pos),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return image

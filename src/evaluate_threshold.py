import os
import cv2
import numpy as np
import itertools
import sys

# Add project root to sys.path to allow running as "python src/evaluate_threshold.py"
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.arcface_model import ArcFaceModel
from src.detector import FaceDetector
from src.aligner import FaceAligner
from src.utils import cosine_similarity, read_image

ARCFACE_PATH = "models/arcface.onnx"
DATA_DIR = "data/enroll"

def get_embeddings_from_dir(root_dir):
    """
    Walk directory, extract embeddings.
    Returns: dict { 'name': [embedding, ...] }
    """
    if not os.path.exists(ARCFACE_PATH):
        print("Model not found.")
        return {}

    model = ArcFaceModel(ARCFACE_PATH)
    # Start detector only if needed
    detector = None
    aligner = None

    data = {}

    print("Processing enrollment data for evaluation...")

    for person_name in os.listdir(root_dir):
        person_dir = os.path.join(root_dir, person_name)
        if not os.path.isdir(person_dir):
            continue

        data[person_name] = []

        for filename in os.listdir(person_dir):
            if not filename.lower().endswith(('.jpg', '.jpeg', '.png')):
                continue

            path = os.path.join(person_dir, filename)
            img = read_image(path)
            if img is None:
                continue

            # Check if aligned (112x112)
            if img.shape[0] == 112 and img.shape[1] == 112:
                # Assume already aligned
                emb = model.get_embedding(img)
                data[person_name].append(emb)
            else:
                # Pipeline needed
                if detector is None:
                    detector = FaceDetector()
                    aligner = FaceAligner()

                dets = detector.detect(img)
                if dets:
                    # Take first
                    aligned = aligner.align(img, dets[0]['landmarks'])
                    emb = model.get_embedding(aligned)
                    data[person_name].append(emb)

    return data

def evaluate(data):
    """
    Generate genuine and impostor pairs and evaluate thresholds.
    """
    identities = list(data.keys())
    if len(identities) < 2:
        print("Need at least 2 identities to evaluate impostor scores.")
        return

    genuine_scores = []
    impostor_scores = []

    # Genuine pairs: (A, A)
    for name in identities:
        embs = data[name]
        if len(embs) < 2:
            continue
        # All pairs within same identity
        for e1, e2 in itertools.combinations(embs, 2):
            score = cosine_similarity(e1, e2)
            genuine_scores.append(score)

    # Impostor pairs: (A, B)
    for i in range(len(identities)):
        for j in range(i+1, len(identities)):
            name1 = identities[i]
            name2 = identities[j]

            for e1 in data[name1]:
                for e2 in data[name2]:
                    score = cosine_similarity(e1, e2)
                    impostor_scores.append(score)

    if not genuine_scores:
        print("Not enough samples per identity for genuine pairs.")
        return
    if not impostor_scores:
        print("No impostor pairs found.")
        return

    gen_mean = np.mean(genuine_scores)
    imp_mean = np.mean(impostor_scores)
    gen_std = np.std(genuine_scores)
    imp_std = np.std(impostor_scores)

    print("\n--- Evaluation Results ---")
    print(f"Genuine Pairs: {len(genuine_scores)}")
    print(f"Impostor Pairs: {len(impostor_scores)}")
    print(f"Genuine Mean: {gen_mean:.4f} +/- {gen_std:.4f}")
    print(f"Impostor Mean: {imp_mean:.4f} +/- {imp_std:.4f}")

    # Suggest Threshold
    # Simple strategy: midpoint
    # Better strategy: Find threshold that maximizes accuracy (ACC = (TP+TN)/N)

    thresholds = np.arange(0.0, 1.0, 0.01)
    best_acc = 0.0
    best_thresh = 0.0

    for t in thresholds:
        tp = np.sum(np.array(genuine_scores) >= t)
        tn = np.sum(np.array(impostor_scores) < t)
        acc = (tp + tn) / (len(genuine_scores) + len(impostor_scores))

        if acc > best_acc:
            best_acc = acc
            best_thresh = t

    print(f"Suggested Threshold (Max Accuracy): {best_thresh:.2f} (Acc: {best_acc:.2%})")

    # Alternative: Intersection of Gaussians

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print(f"Data directory {DATA_DIR} does not exist.")
    else:
        db = get_embeddings_from_dir(DATA_DIR)
        evaluate(db)

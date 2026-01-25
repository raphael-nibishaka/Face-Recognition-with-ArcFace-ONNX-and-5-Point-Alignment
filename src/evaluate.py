"""
evaluate.py - Threshold tuning through genuine/impostor analysis
Responsibility: Compute optimal recognition threshold from enrollment data
"""
import os
import cv2
import numpy as np
import itertools
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.embed import ArcFaceEmbedder
from src.haar_5pt import HybridDetector
from src.align import FaceAligner
from src.utils import cosine_similarity, read_image

DATA_DIR = "data/enroll"

def get_embeddings_from_dir(root_dir):
    """
    Walk directory, extract embeddings from saved samples.
    Returns: dict { 'name': [embedding, ...] }
    """
    embedder = ArcFaceEmbedder()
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

            # Check if already aligned (112x112)
            if img.shape[0] == 112 and img.shape[1] == 112:
                emb = embedder.get_embedding(img)
                data[person_name].append(emb)
            else:
                # Need full pipeline
                if detector is None:
                    detector = HybridDetector()
                    aligner = FaceAligner()

                dets = detector.detect(img)
                if dets:
                    aligned = aligner.align(img, dets[0]['landmarks'])
                    emb = embedder.get_embedding(aligned)
                    data[person_name].append(emb)

    return data

def evaluate(data):
    """
    Generate genuine and impostor pairs and evaluate thresholds.
    """
    identities = list(data.keys())

    if len(identities) < 2:
        print("⚠ Need at least 2 identities to evaluate impostor scores.")
        print("  Showing genuine scores only.")
        genuine_only = True
    else:
        genuine_only = False

    genuine_scores = []
    impostor_scores = []

    # Genuine pairs: same identity
    for name in identities:
        embs = data[name]
        if len(embs) < 2:
            continue
        for e1, e2 in itertools.combinations(embs, 2):
            score = cosine_similarity(e1, e2)
            genuine_scores.append(score)

    # Impostor pairs: different identities
    if not genuine_only:
        for i in range(len(identities)):
            for j in range(i+1, len(identities)):
                name1 = identities[i]
                name2 = identities[j]

                for e1 in data[name1]:
                    for e2 in data[name2]:
                        score = cosine_similarity(e1, e2)
                        impostor_scores.append(score)

    if not genuine_scores:
        print("✗ Not enough samples per identity for genuine pairs.")
        return

    gen_mean = np.mean(genuine_scores)
    gen_std = np.std(genuine_scores)
    gen_min = np.min(genuine_scores)
    gen_max = np.max(genuine_scores)

    print("\n" + "="*50)
    print("THRESHOLD EVALUATION RESULTS")
    print("="*50)
    print(f"Genuine Pairs: {len(genuine_scores)}")
    print(f"  Mean:  {gen_mean:.4f}")
    print(f"  Std:   {gen_std:.4f}")
    print(f"  Range: [{gen_min:.4f}, {gen_max:.4f}]")

    if not genuine_only:
        imp_mean = np.mean(impostor_scores)
        imp_std = np.std(impostor_scores)
        imp_min = np.min(impostor_scores)
        imp_max = np.max(impostor_scores)

        print(f"\nImpostor Pairs: {len(impostor_scores)}")
        print(f"  Mean:  {imp_mean:.4f}")
        print(f"  Std:   {imp_std:.4f}")
        print(f"  Range: [{imp_min:.4f}, {imp_max:.4f}]")

        # Find optimal threshold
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

        print(f"\n{'='*50}")
        print(f"RECOMMENDED THRESHOLD: {best_thresh:.2f}")
        print(f"Expected Accuracy: {best_acc:.2%}")
        print(f"{'='*50}")
    else:
        # Conservative suggestion
        suggested = gen_mean - 2 * gen_std
        print(f"\n{'='*50}")
        print(f"SUGGESTED THRESHOLD: {max(0.3, suggested):.2f}")
        print("(Conservative: mean - 2*std)")
        print(f"{'='*50}")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print(f"✗ Data directory {DATA_DIR} does not exist.")
        print("  Run enrollment first: python src/enroll.py <name>")
    else:
        db = get_embeddings_from_dir(DATA_DIR)
        if db:
            evaluate(db)
        else:
            print("✗ No enrollment data found.")

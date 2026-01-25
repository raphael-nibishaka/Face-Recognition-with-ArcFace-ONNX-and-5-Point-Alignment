"""
database.py - Face embedding database with JSON + NPZ format
Responsibility: Store and retrieve face embeddings with metadata
"""
import pickle
import os
import numpy as np
import json
from datetime import datetime

class FaceDatabase:
    """
    Manages face embeddings database.
    Format:
    - face_db.json: metadata (names, dimensions, timestamps)
    - face_db.npz: L2-normalized embeddings
    """
    def __init__(self, db_dir="data/db"):
        self.db_dir = db_dir
        self.json_path = os.path.join(db_dir, "face_db.json")
        self.npz_path = os.path.join(db_dir, "face_db.npz")

        self.metadata = {}
        self.embeddings = {}
        self.load()

    def load(self):
        """Load database from JSON and NPZ files"""
        # Load metadata
        if os.path.exists(self.json_path):
            with open(self.json_path, 'r') as f:
                self.metadata = json.load(f)
        else:
            self.metadata = {
                "version": "1.0",
                "created": datetime.now().isoformat(),
                "identities": {}
            }

        # Load embeddings
        if os.path.exists(self.npz_path):
            data = np.load(self.npz_path)
            self.embeddings = {key: data[key] for key in data.files}
        else:
            self.embeddings = {}

    def save(self):
        """Save database to JSON and NPZ files"""
        # Ensure directory exists
        os.makedirs(self.db_dir, exist_ok=True)

        # Save metadata
        self.metadata["last_updated"] = datetime.now().isoformat()
        with open(self.json_path, 'w') as f:
            json.dump(self.metadata, f, indent=2)

        # Save embeddings
        if self.embeddings:
            np.savez(self.npz_path, **self.embeddings)

    def add_identity(self, name, param_embeddings):
        """
        Add a new identity or update existing one by averaging embeddings.

        Args:
            name: Identity name
            param_embeddings: List of embeddings (vectors) from enrollment
        """
        if not param_embeddings:
            return

        # Stack and average embeddings
        emb_matrix = np.array(param_embeddings)
        mean_emb = np.mean(emb_matrix, axis=0)

        # Re-normalize (mean of unit vectors is not unit vector)
        mean_emb = mean_emb / np.linalg.norm(mean_emb)

        # Store embedding
        self.embeddings[name] = mean_emb

        # Update metadata
        self.metadata["identities"][name] = {
            "num_samples": len(param_embeddings),
            "embedding_dim": len(mean_emb),
            "enrolled_at": datetime.now().isoformat()
        }

        self.save()
        print(f"✓ Saved {name} with {len(param_embeddings)} samples.")

    def get_identities(self):
        """Get list of enrolled identities"""
        return self.embeddings.keys()

    def find_nearest(self, embedding):
        """
        Find the nearest identity using cosine similarity.

        Args:
            embedding: Query embedding (512,)

        Returns:
            (name, score) or (None, 0.0) if empty
        """
        if not self.embeddings:
            return None, 0.0

        best_name = None
        best_score = -1.0

        for name, db_emb in self.embeddings.items():
            # Cosine similarity (embeddings are already normalized)
            score = np.dot(embedding, db_emb)

            if score > best_score:
                best_score = score
                best_name = name

        return best_name, best_score

    def get_info(self):
        """Get database information"""
        return {
            "num_identities": len(self.embeddings),
            "identities": list(self.embeddings.keys()),
            "metadata": self.metadata
        }

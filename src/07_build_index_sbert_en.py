"""Construction d'un index FAISS avec embeddings SBERT (anglais)."""
import os
import pickle
import time

import numpy as np
import pandas as pd

try:
    import faiss
except ImportError as exc:
    raise ImportError(
        "faiss is required. Install faiss-cpu (pip) before running this script."
    ) from exc

try:
    from sentence_transformers import SentenceTransformer
except ImportError as exc:
    raise ImportError(
        "sentence-transformers is required. Install it before running this script."
    ) from exc


INPUT_PATH = "data/processed.csv"
MODEL_DIR = "models"

SBERT_MODEL_NAME = "paraphrase-MiniLM-L6-v2"
SBERT_EN_VECTORS_PATH = os.path.join(MODEL_DIR, "sbert_en_vectors.npy")
SBERT_EN_ID_MAP_PATH = os.path.join(MODEL_DIR, "sbert_en_id_map.pkl")
SBERT_EN_FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "sbert_en_faiss.index")


def _ensure_float32(array: np.ndarray) -> np.ndarray:
    """Force le type float32 (requis pour FAISS)."""
    if array.dtype != np.float32:
        return array.astype(np.float32)
    return array


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalise L2 pour utiliser la similarite cosinus via produit scalaire."""
    vectors = _ensure_float32(vectors)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    vectors = vectors / norms
    return _ensure_float32(vectors)


def _build_faiss_index(vectors: np.ndarray) -> "faiss.Index":
    """Construit un index FAISS en produit scalaire (cosinus)."""
    vectors = _ensure_float32(vectors)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


def main() -> int:
    """Construit les embeddings SBERT (anglais) et l'index FAISS associe."""
    start = time.time()
    os.makedirs(MODEL_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_PATH)
    texts = df["text"].fillna("").astype(str).tolist()
    doc_ids = df["doc_id"].tolist()

    print(f"Loading SBERT model: {SBERT_MODEL_NAME}")
    model = SentenceTransformer(SBERT_MODEL_NAME)

    print("Encoding texts (SBERT EN)...")
    vectors = model.encode(texts, batch_size=64, show_progress_bar=True)
    vectors = _normalize_vectors(np.asarray(vectors))

    print("Saving SBERT EN vectors...")
    np.save(SBERT_EN_VECTORS_PATH, vectors)

    with open(SBERT_EN_ID_MAP_PATH, "wb") as f:
        pickle.dump(doc_ids, f)

    print("Building FAISS index (SBERT EN)...")
    index = _build_faiss_index(vectors)
    faiss.write_index(index, SBERT_EN_FAISS_INDEX_PATH)

    elapsed = time.time() - start
    print("SBERT EN build completed")
    print(f"Docs: {len(doc_ids)}")
    print(f"Vectors shape: {vectors.shape}")
    print(f"Build time (s): {elapsed:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

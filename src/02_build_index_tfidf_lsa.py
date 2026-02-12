"""Construction des embeddings LSA et de l'index FAISS."""
﻿import os
import sys
import time
import pickle
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

try:
    import faiss
except ImportError as exc:
    raise ImportError(
        "faiss is required. Install faiss-cpu (pip) before running this script."
    ) from exc

INPUT_PATH = "data/processed.csv"
MODEL_DIR = "models"

TFIDF_VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
TFIDF_MATRIX_PATH = os.path.join(MODEL_DIR, "tfidf_matrix.joblib")
SVD_PATH = os.path.join(MODEL_DIR, "svd.joblib")
DOC_VECTORS_PATH = os.path.join(MODEL_DIR, "doc_vectors.npy")
ID_MAP_PATH = os.path.join(MODEL_DIR, "id_map.pkl")
FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "faiss.index")

TFIDF_PARAMS = {
    "max_features": 20000,
    "stop_words": "english",
    "ngram_range": (1, 2),
    "min_df": 2,
}

SVD_PARAMS = {
    "n_components": 256,
    "random_state": 42,
}


def _ensure_float32(array: np.ndarray) -> np.ndarray:
    """Force le type float32 (requis pour FAISS)."""
    if array.dtype != np.float32:
        return array.astype(np.float32)
    return array


def _load_data(path: str) -> pd.DataFrame:
    """Charge le dataset nettoye et verifie les colonnes attendues."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Input dataset not found: {path}")

    df = pd.read_csv(path)
    required = {"doc_id", "text", "tags"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    df = df[["doc_id", "text", "tags"]].copy()
    df["text"] = df["text"].fillna("").astype(str)
    return df


def _build_tfidf(texts: pd.Series) -> Tuple[TfidfVectorizer, np.ndarray]:
    """Apprend un TF-IDF sur les textes et retourne la matrice sparse."""
    vectorizer = TfidfVectorizer(**TFIDF_PARAMS)
    tfidf_matrix = vectorizer.fit_transform(texts)
    return vectorizer, tfidf_matrix


def _build_lsa(tfidf_matrix) -> Tuple[TruncatedSVD, np.ndarray]:
    """Applique LSA (SVD tronquee) pour obtenir des vecteurs denses."""
    if tfidf_matrix.shape[1] < SVD_PARAMS["n_components"]:
        raise ValueError(
            f"TF-IDF has only {tfidf_matrix.shape[1]} features; "
            f"cannot build SVD with n_components={SVD_PARAMS['n_components']}."
        )
    svd = TruncatedSVD(**SVD_PARAMS)
    doc_vectors = svd.fit_transform(tfidf_matrix)
    return svd, doc_vectors


def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
    """Normalise L2 pour utiliser la similarite cosinus via produit scalaire."""
    vectors = _ensure_float32(vectors)
    vectors = normalize(vectors, norm="l2", axis=1, copy=False)
    return _ensure_float32(vectors)


def _build_faiss_index(vectors: np.ndarray) -> "faiss.Index":
    """Construit un index FAISS en produit scalaire (cosinus apres normalisation)."""
    vectors = _ensure_float32(vectors)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


def main() -> int:
    """Construit tous les artefacts (TF-IDF, LSA, FAISS) et les sauvegarde."""
    start = time.time()

    try:
        os.makedirs(MODEL_DIR, exist_ok=True)

        df = _load_data(INPUT_PATH)
        texts = df["text"].tolist()
        doc_ids = df["doc_id"].tolist()

        print("Building TF-IDF...")
        vectorizer, tfidf_matrix = _build_tfidf(texts)
        print("Building LSA (TruncatedSVD)...")
        svd, doc_vectors = _build_lsa(tfidf_matrix)
        print("Normalizing vectors...")
        doc_vectors = _normalize_vectors(doc_vectors)

        print("Saving artifacts...")
        joblib.dump(vectorizer, TFIDF_VECTORIZER_PATH)
        joblib.dump(tfidf_matrix, TFIDF_MATRIX_PATH)
        joblib.dump(svd, SVD_PATH)

        np.save(DOC_VECTORS_PATH, _ensure_float32(doc_vectors))

        with open(ID_MAP_PATH, "wb") as f:
            pickle.dump(doc_ids, f)

        print("Building FAISS index...")
        index = _build_faiss_index(doc_vectors)
        faiss.write_index(index, FAISS_INDEX_PATH)

        elapsed = time.time() - start
        index_size = os.path.getsize(FAISS_INDEX_PATH) if os.path.exists(FAISS_INDEX_PATH) else 0

        print("Build completed")
        print(f"Docs: {len(doc_ids)}")
        print(f"TF-IDF shape: {tfidf_matrix.shape}")
        print(f"Vectors shape: {doc_vectors.shape}")
        print(f"Build time (s): {elapsed:.2f}")
        print(f"FAISS index size (bytes): {index_size}")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

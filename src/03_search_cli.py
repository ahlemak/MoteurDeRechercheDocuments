"""Interface CLI pour comparer recherche lexicale et semantique."""
import os
import sys
import pickle
from typing import Dict, Tuple, List

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

try:
    import faiss
except ImportError as exc:
    raise ImportError(
        "faiss is required. Install faiss-cpu (pip) before running this script."
    ) from exc

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

MODEL_DIR = "models"
DATA_PATH = "data/processed.csv"

TFIDF_VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
TFIDF_MATRIX_PATH = os.path.join(MODEL_DIR, "tfidf_matrix.joblib")
SVD_PATH = os.path.join(MODEL_DIR, "svd.joblib")
DOC_VECTORS_PATH = os.path.join(MODEL_DIR, "doc_vectors.npy")
ID_MAP_PATH = os.path.join(MODEL_DIR, "id_map.pkl")
FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "faiss.index")

REQUIRED_ARTIFACTS = [
    TFIDF_VECTORIZER_PATH,
    TFIDF_MATRIX_PATH,
    SVD_PATH,
    DOC_VECTORS_PATH,
    ID_MAP_PATH,
    FAISS_INDEX_PATH,
]


def preprocess_text(text: str) -> str:
    """Nettoyage minimal de la requete utilisateur."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = " ".join(text.split())
    return text


def preview_text(text: str, limit: int = 200) -> str:
    """Retourne un extrait de texte court pour l'affichage."""
    text = text or ""
    text = text.replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def format_result(rank: int, score: float, doc_id: int, tags: str, text: str) -> str:
    """Formate une ligne de resultat pour la console."""
    return (
        f"{rank:>2}. score={score:.4f} | doc_id={doc_id} | tags={tags} | "
        f"{preview_text(text)}"
    )


def load_metadata(path: str) -> Tuple[pd.DataFrame, Dict[int, Tuple[str, str]]]:
    """Charge les metadonnees (tags + texte) et construit un dictionnaire doc_id."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed dataset not found: {path}")
    df = pd.read_csv(path)
    required = {"doc_id", "text", "tags"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in dataset: {sorted(missing)}")

    df["text"] = df["text"].fillna("").astype(str)
    df["tags"] = df["tags"].fillna("").astype(str)

    meta = {
        int(row.doc_id): (row.tags, row.text)
        for row in df.itertuples(index=False)
    }
    return df, meta


def validate_artifacts() -> None:
    """Verifie que tous les artefacts necessaires existent."""
    missing = [path for path in REQUIRED_ARTIFACTS if not os.path.exists(path)]
    if missing:
        missing_list = "\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required model artifacts. Build the index first.\n" + missing_list
        )


def load_artifacts():
    """Charge les artefacts (vectorizer, matrice TF-IDF, SVD, FAISS, etc.)."""
    validate_artifacts()
    vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
    tfidf_matrix = joblib.load(TFIDF_MATRIX_PATH)
    svd = joblib.load(SVD_PATH)
    doc_vectors = np.load(DOC_VECTORS_PATH)
    with open(ID_MAP_PATH, "rb") as f:
        id_map = pickle.load(f)
    index = faiss.read_index(FAISS_INDEX_PATH)
    return vectorizer, tfidf_matrix, svd, doc_vectors, id_map, index


def top_k_from_scores(scores: np.ndarray, k: int) -> List[int]:
    """Retourne les indices des k meilleurs scores (ordre decroissant)."""
    k = min(k, len(scores))
    if k == 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist()


def run_tfidf_search(query: str, vectorizer, tfidf_matrix, df, meta, top_k: int):
    """Recherche lexicale TF-IDF avec similarite cosinus."""
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).ravel()
    idxs = top_k_from_scores(scores, top_k)

    results = []
    for rank, row_idx in enumerate(idxs, start=1):
        doc_id = int(df.iloc[row_idx]["doc_id"])
        tags, text = meta.get(doc_id, ("", ""))
        results.append(format_result(rank, float(scores[row_idx]), doc_id, tags, text))
    return results


def run_faiss_search(query: str, vectorizer, svd, index, id_map, meta, top_k: int):
    """Recherche semantique via LSA + FAISS (cosinus)."""
    query_vec = vectorizer.transform([query])
    query_vec = svd.transform(query_vec)
    query_vec = normalize(query_vec, norm="l2", axis=1)
    query_vec = query_vec.astype(np.float32, copy=False)

    scores, idxs = index.search(query_vec, min(top_k, len(id_map)))
    results = []
    for rank, (score, faiss_idx) in enumerate(zip(scores[0], idxs[0]), start=1):
        if faiss_idx < 0:
            continue
        doc_id = int(id_map[faiss_idx])
        tags, text = meta.get(doc_id, ("", ""))
        results.append(format_result(rank, float(score), doc_id, tags, text))
    return results


def ask_top_k(default: int = 5) -> int:
    """Demande a l'utilisateur le top-k a afficher."""
    raw = input(f"Top K? [default {default}]: ").strip()
    if not raw:
        return default
    try:
        value = int(raw)
        return max(1, value)
    except ValueError:
        print("Invalid number, using default.")
        return default


def main() -> int:
    """Boucle interactive CLI pour comparer TF-IDF et FAISS."""
    try:
        df, meta = load_metadata(DATA_PATH)
        vectorizer, tfidf_matrix, svd, doc_vectors, id_map, index = load_artifacts()

        if tfidf_matrix.shape[0] != len(df):
            print(
                "Warning: TF-IDF matrix row count does not match dataset rows."
            )
        if len(id_map) != len(df):
            print("Warning: id_map size does not match dataset rows.")

        print("Search ready. Type 'exit' to quit.")
        while True:
            query = input("Query: ").strip()
            if query.lower() == "exit":
                break
            query = preprocess_text(query)
            if not query:
                print("Empty query, try again.")
                continue

            top_k = ask_top_k()

            print("\nTF-IDF (lexical) results")
            for line in run_tfidf_search(
                query, vectorizer, tfidf_matrix, df, meta, top_k
            ):
                print(line)

            print("\nFAISS+LSA (semantic) results")
            for line in run_faiss_search(
                query, vectorizer, svd, index, id_map, meta, top_k
            ):
                print(line)
            print("")

        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

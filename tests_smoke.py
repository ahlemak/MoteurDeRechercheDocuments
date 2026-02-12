"""Tests fonctionnels minimaux (smoke tests) pour le pipeline."""
import os
import sys

import pandas as pd

try:
    import faiss
except ImportError as exc:
    raise ImportError("faiss is required for the smoke tests.") from exc

try:
    import joblib
except ImportError as exc:
    raise ImportError("joblib is required for the smoke tests.") from exc


DATA_PATH = "data/processed.csv"
MODEL_DIR = "models"

REQUIRED_ARTIFACTS = [
    os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"),
    os.path.join(MODEL_DIR, "tfidf_matrix.joblib"),
    os.path.join(MODEL_DIR, "svd.joblib"),
    os.path.join(MODEL_DIR, "doc_vectors.npy"),
    os.path.join(MODEL_DIR, "id_map.pkl"),
    os.path.join(MODEL_DIR, "faiss.index"),
]


def check_processed_csv() -> None:
    """Verifie l'existence et la structure du CSV nettoye."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Missing {DATA_PATH}. Run 01_prepare_data.py first.")
    df = pd.read_csv(DATA_PATH)
    required = {"doc_id", "text", "tags"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in processed CSV: {sorted(missing)}")
    if len(df) < 1000:
        raise ValueError(f"Dataset too small: {len(df)} rows (expected >= 1000).")


def check_artifacts() -> None:
    """Verifie la presence des artefacts et la validite de l'index FAISS."""
    missing = [p for p in REQUIRED_ARTIFACTS if not os.path.exists(p)]
    if missing:
        msg = "Missing model artifacts. Run 02_build_index_tfidf_lsa.py first:\\n"
        msg += "\\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(msg)

    # sanity load the FAISS index
    index = faiss.read_index(os.path.join(MODEL_DIR, "faiss.index"))
    if index.ntotal == 0:
        raise ValueError("FAISS index is empty.")

    # quick load of vectorizer to ensure artifact is readable
    joblib.load(os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib"))


def main() -> int:
    """Lance les smoke tests et retourne un code de sortie."""
    try:
        check_processed_csv()
        check_artifacts()
        print("Smoke tests OK.")
        return 0
    except Exception as exc:
        print(f"Smoke tests FAILED: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

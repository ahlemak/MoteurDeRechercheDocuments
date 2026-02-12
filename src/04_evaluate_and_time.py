"""Evaluation qualitative + mesures de performance (latence)."""
import json
import os
import pickle
import time
from typing import Dict, List, Tuple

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

DATA_PATH = "data/processed.csv"
MODEL_DIR = "models"
RESULTS_DIR = "results"
ENABLE_SBERT_PERF = os.getenv("ENABLE_SBERT_PERF", "0") == "1"

TFIDF_VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
TFIDF_MATRIX_PATH = os.path.join(MODEL_DIR, "tfidf_matrix.joblib")
SVD_PATH = os.path.join(MODEL_DIR, "svd.joblib")
DOC_VECTORS_PATH = os.path.join(MODEL_DIR, "doc_vectors.npy")
ID_MAP_PATH = os.path.join(MODEL_DIR, "id_map.pkl")
FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "faiss.index")
SBERT_ID_MAP_PATH = os.path.join(MODEL_DIR, "sbert_id_map.pkl")
SBERT_FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "sbert_faiss.index")

REQUIRED_ARTIFACTS = [
    TFIDF_VECTORIZER_PATH,
    TFIDF_MATRIX_PATH,
    SVD_PATH,
    DOC_VECTORS_PATH,
    ID_MAP_PATH,
    FAISS_INDEX_PATH,
]

QUERIES = [
    "premier league football match",
    "chelsea transfer news",
    "uk election campaign",
    "prime minister speech",
    "stock market rally",
    "oil prices rise",
    "healthcare policy reform",
    "medical research breakthrough",
    "new smartphone launch",
    "artificial intelligence ethics",
    "banking regulation update",
    "climate change summit",
]


def preprocess_text(text: str) -> str:
    """Nettoyage minimal de requete."""
    if not isinstance(text, str):
        return ""
    text = text.strip()
    text = " ".join(text.split())
    return text


def preview_text(text: str, limit: int = 200) -> str:
    """Retourne un extrait court pour affichage."""
    text = text or ""
    text = text.replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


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
    """Verifie la presence des artefacts d'indexation."""
    missing = [path for path in REQUIRED_ARTIFACTS if not os.path.exists(path)]
    if missing:
        missing_list = "\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required model artifacts. Build the index first.\n" + missing_list
        )


def load_artifacts():
    """Charge les artefacts (vectorizer, matrice, SVD, FAISS)."""
    validate_artifacts()
    vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
    tfidf_matrix = joblib.load(TFIDF_MATRIX_PATH)
    svd = joblib.load(SVD_PATH)
    doc_vectors = np.load(DOC_VECTORS_PATH)
    with open(ID_MAP_PATH, "rb") as f:
        id_map = pickle.load(f)
    index = faiss.read_index(FAISS_INDEX_PATH)
    return vectorizer, tfidf_matrix, svd, doc_vectors, id_map, index


def load_sbert_artifacts():
    """Charge les artefacts SBERT s'ils existent."""
    if not ENABLE_SBERT_PERF:
        return None, None, None
    if not os.path.exists(SBERT_ID_MAP_PATH) or not os.path.exists(SBERT_FAISS_INDEX_PATH):
        return None, None, None
    with open(SBERT_ID_MAP_PATH, "rb") as f:
        sbert_id_map = pickle.load(f)
    sbert_index = faiss.read_index(SBERT_FAISS_INDEX_PATH)
    try:
        from sentence_transformers import SentenceTransformer

        sbert_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
    except Exception:
        sbert_model = None
    return sbert_model, sbert_index, sbert_id_map


def top_k_from_scores(scores: np.ndarray, k: int) -> List[int]:
    """Retourne les indices des k meilleurs scores (ordre decroissant)."""
    k = min(k, len(scores))
    if k == 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist()


def run_tfidf_search(query: str, vectorizer, tfidf_matrix, df, meta, top_k: int):
    """Recherche TF-IDF avec similarite cosinus."""
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).ravel()
    idxs = top_k_from_scores(scores, top_k)
    results = []
    for rank, row_idx in enumerate(idxs, start=1):
        doc_id = int(df.iloc[row_idx]["doc_id"])
        tags, text = meta.get(doc_id, ("", ""))
        results.append(
            {
                "rank": rank,
                "score": float(scores[row_idx]),
                "doc_id": doc_id,
                "tags": tags,
                "preview": preview_text(text),
            }
        )
    return results


def run_faiss_search(query: str, vectorizer, svd, index, id_map, meta, top_k: int):
    """Recherche semantique via LSA + FAISS."""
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
        results.append(
            {
                "rank": rank,
                "score": float(score),
                "doc_id": doc_id,
                "tags": tags,
                "preview": preview_text(text),
            }
        )
    return results


def save_queries_results(results: List[Dict]) -> None:
    """Sauvegarde les resultats de requetes en JSON et TXT."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "queries_results.json")
    txt_path = os.path.join(RESULTS_DIR, "queries_results.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    lines = []
    for item in results:
        lines.append(f"Query: {item['query']}")
        lines.append("TF-IDF (lexical) results")
        for r in item["tfidf_results"]:
            lines.append(
                f"  {r['rank']:>2}. score={r['score']:.4f} | "
                f"doc_id={r['doc_id']} | tags={r['tags']} | {r['preview']}"
            )
        lines.append("FAISS+LSA (semantic) results")
        for r in item["semantic_results"]:
            lines.append(
                f"  {r['rank']:>2}. score={r['score']:.4f} | "
                f"doc_id={r['doc_id']} | tags={r['tags']} | {r['preview']}"
            )
        lines.append("")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def measure_avg_time(fn, runs: int = 100) -> float:
    """Mesure un temps moyen d'execution (en secondes)."""
    start = time.perf_counter()
    for _ in range(runs):
        fn()
    elapsed = time.perf_counter() - start
    return elapsed / runs


def build_perf_report(
    vectorizer,
    tfidf_matrix,
    svd,
    index,
    id_map,
    df,
    meta,
    sbert_model=None,
    sbert_index=None,
    sbert_id_map=None,
) -> Dict:
    """Construit un rapport de performance (latence + tailles d'artefacts)."""
    query = "sports news"  # fixed query for timing
    top_k = 5

    def tfidf_once():
        run_tfidf_search(query, vectorizer, tfidf_matrix, df, meta, top_k)

    def faiss_once():
        run_faiss_search(query, vectorizer, svd, index, id_map, meta, top_k)

    avg_tfidf = measure_avg_time(tfidf_once, runs=100)
    avg_faiss = measure_avg_time(faiss_once, runs=100)
    avg_sbert = None
    if sbert_model and sbert_index is not None and sbert_id_map is not None:
        def sbert_once():
            q = sbert_model.encode([query])
            q = q.astype(np.float32, copy=False)
            norms = np.linalg.norm(q, axis=1, keepdims=True)
            norms = np.maximum(norms, 1e-12)
            q = q / norms
            sbert_index.search(q, min(top_k, len(sbert_id_map)))

        avg_sbert = measure_avg_time(sbert_once, runs=50)

    sizes = {
        "faiss_index_bytes": os.path.getsize(FAISS_INDEX_PATH)
        if os.path.exists(FAISS_INDEX_PATH)
        else 0,
        "doc_vectors_npy_bytes": os.path.getsize(DOC_VECTORS_PATH)
        if os.path.exists(DOC_VECTORS_PATH)
        else 0,
        "tfidf_vectorizer_joblib_bytes": os.path.getsize(TFIDF_VECTORIZER_PATH)
        if os.path.exists(TFIDF_VECTORIZER_PATH)
        else 0,
        "tfidf_matrix_joblib_bytes": os.path.getsize(TFIDF_MATRIX_PATH)
        if os.path.exists(TFIDF_MATRIX_PATH)
        else 0,
        "svd_joblib_bytes": os.path.getsize(SVD_PATH)
        if os.path.exists(SVD_PATH)
        else 0,
        "id_map_pkl_bytes": os.path.getsize(ID_MAP_PATH)
        if os.path.exists(ID_MAP_PATH)
        else 0,
    }

    return {
        "avg_tfidf_search_sec": avg_tfidf,
        "avg_faiss_search_sec": avg_faiss,
        "avg_sbert_search_sec": avg_sbert,
        "artifact_sizes_bytes": sizes,
    }


def save_perf_report(report: Dict) -> None:
    """Sauvegarde le rapport de performance en JSON et TXT."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "perf_report.json")
    txt_path = os.path.join(RESULTS_DIR, "perf_report.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = ["Performance Report"]
    lines.append(f"Average TF-IDF search (sec): {report['avg_tfidf_search_sec']:.6f}")
    lines.append(
        f"Average FAISS+LSA search (sec): {report['avg_faiss_search_sec']:.6f}"
    )
    lines.append("Artifact sizes (bytes):")
    for key, value in report["artifact_sizes_bytes"].items():
        lines.append(f"  {key}: {value}")

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    """Evalue qualitativement et mesure les performances."""
    try:
        df, meta = load_metadata(DATA_PATH)
        vectorizer, tfidf_matrix, svd, doc_vectors, id_map, index = load_artifacts()
        sbert_model, sbert_index, sbert_id_map = load_sbert_artifacts()

        results = []
        for query in QUERIES:
            query_clean = preprocess_text(query)
            results.append(
                {
                    "query": query_clean,
                    "tfidf_results": run_tfidf_search(
                        query_clean, vectorizer, tfidf_matrix, df, meta, 5
                    ),
                    "semantic_results": run_faiss_search(
                        query_clean, vectorizer, svd, index, id_map, meta, 5
                    ),
                }
            )

        save_queries_results(results)

        perf_report = build_perf_report(
            vectorizer,
            tfidf_matrix,
            svd,
            index,
            id_map,
            df,
            meta,
            sbert_model=sbert_model,
            sbert_index=sbert_index,
            sbert_id_map=sbert_id_map,
        )
        save_perf_report(perf_report)

        print("Saved:")
        print(f"- {os.path.join(RESULTS_DIR, 'queries_results.json')}")
        print(f"- {os.path.join(RESULTS_DIR, 'queries_results.txt')}")
        print(f"- {os.path.join(RESULTS_DIR, 'perf_report.json')}")
        print(f"- {os.path.join(RESULTS_DIR, 'perf_report.txt')}")
        return 0

    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

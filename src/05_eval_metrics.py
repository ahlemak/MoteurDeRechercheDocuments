"""Evaluation avec metriques (P@K, R@K, MRR) via tags proxy."""
import json
import os
import pickle
from typing import Dict, List, Set, Tuple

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

TFIDF_VECTORIZER_PATH = os.path.join(MODEL_DIR, "tfidf_vectorizer.joblib")
TFIDF_MATRIX_PATH = os.path.join(MODEL_DIR, "tfidf_matrix.joblib")
SVD_PATH = os.path.join(MODEL_DIR, "svd.joblib")
DOC_VECTORS_PATH = os.path.join(MODEL_DIR, "doc_vectors.npy")
ID_MAP_PATH = os.path.join(MODEL_DIR, "id_map.pkl")
FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "faiss.index")
SBERT_ID_MAP_PATH = os.path.join(MODEL_DIR, "sbert_id_map.pkl")
SBERT_FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "sbert_faiss.index")
SBERT_EN_ID_MAP_PATH = os.path.join(MODEL_DIR, "sbert_en_id_map.pkl")
SBERT_EN_FAISS_INDEX_PATH = os.path.join(MODEL_DIR, "sbert_en_faiss.index")

REQUIRED_ARTIFACTS = [
    TFIDF_VECTORIZER_PATH,
    TFIDF_MATRIX_PATH,
    SVD_PATH,
    DOC_VECTORS_PATH,
    ID_MAP_PATH,
    FAISS_INDEX_PATH,
]


def load_metadata(path: str) -> pd.DataFrame:
    """Charge le dataset nettoye avec colonnes attendues."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Processed dataset not found: {path}")
    df = pd.read_csv(path)
    required = {"doc_id", "text", "tags"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in dataset: {sorted(missing)}")
    df["text"] = df["text"].fillna("").astype(str)
    df["tags"] = df["tags"].fillna("").astype(str)
    return df


def validate_artifacts() -> None:
    """Verifie la presence des artefacts necessaires."""
    missing = [path for path in REQUIRED_ARTIFACTS if not os.path.exists(path)]
    if missing:
        missing_list = "\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required model artifacts. Build the index first.\n" + missing_list
        )


def load_artifacts():
    """Charge tous les artefacts (vectorizer, matrice, SVD, FAISS)."""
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
    if not os.path.exists(SBERT_ID_MAP_PATH) or not os.path.exists(SBERT_FAISS_INDEX_PATH):
        return None, None
    with open(SBERT_ID_MAP_PATH, "rb") as f:
        sbert_id_map = pickle.load(f)
    sbert_index = faiss.read_index(SBERT_FAISS_INDEX_PATH)
    return sbert_id_map, sbert_index


def load_sbert_en_artifacts():
    """Charge les artefacts SBERT anglais s'ils existent."""
    if not os.path.exists(SBERT_EN_ID_MAP_PATH) or not os.path.exists(SBERT_EN_FAISS_INDEX_PATH):
        return None, None
    with open(SBERT_EN_ID_MAP_PATH, "rb") as f:
        sbert_en_id_map = pickle.load(f)
    sbert_en_index = faiss.read_index(SBERT_EN_FAISS_INDEX_PATH)
    return sbert_en_id_map, sbert_en_index


def normalize_text(text: str) -> str:
    """Normalise un texte pour l'analyse de tags."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.strip().lower().split())


def parse_tags(tags: str) -> List[str]:
    """Decode une chaine de tags separes par virgules/points-virgules."""
    tags = normalize_text(tags)
    if not tags:
        return []
    # common separators: comma or semicolon
    parts = [t.strip() for t in tags.replace(";", ",").split(",")]
    return [t for t in parts if t]


def build_tag_index(df: pd.DataFrame) -> Dict[str, Set[int]]:
    """Construit un index tag -> ensemble de doc_id."""
    tag_index: Dict[str, Set[int]] = {}
    for row in df.itertuples(index=False):
        doc_id = int(row.doc_id)
        for tag in parse_tags(row.tags):
            tag_index.setdefault(tag, set()).add(doc_id)
    return tag_index


def top_k_from_scores(scores: np.ndarray, k: int) -> List[int]:
    """Retourne les indices des k meilleurs scores."""
    k = min(k, len(scores))
    if k == 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist()


def run_tfidf_search(query: str, vectorizer, tfidf_matrix, df, top_k: int) -> List[int]:
    """Recherche TF-IDF et retourne la liste des doc_id."""
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).ravel()
    idxs = top_k_from_scores(scores, top_k)
    return [int(df.iloc[row_idx]["doc_id"]) for row_idx in idxs]


def run_faiss_search(query: str, vectorizer, svd, index, id_map, top_k: int) -> List[int]:
    """Recherche FAISS et retourne la liste des doc_id."""
    query_vec = vectorizer.transform([query])
    query_vec = svd.transform(query_vec)
    query_vec = normalize(query_vec, norm="l2", axis=1)
    query_vec = query_vec.astype(np.float32, copy=False)

    scores, idxs = index.search(query_vec, min(top_k, len(id_map)))
    results = []
    for faiss_idx in idxs[0]:
        if faiss_idx < 0:
            continue
        results.append(int(id_map[faiss_idx]))
    return results


def run_sbert_search(query: str, sbert_model, sbert_index, sbert_id_map, top_k: int) -> List[int]:
    """Recherche SBERT et retourne la liste des doc_id."""
    query_vec = sbert_model.encode([query])
    query_vec = query_vec.astype(np.float32, copy=False)
    # normalisation L2 pour cosinus
    norms = np.linalg.norm(query_vec, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    query_vec = query_vec / norms
    scores, idxs = sbert_index.search(query_vec, min(top_k, len(sbert_id_map)))
    results = []
    for faiss_idx in idxs[0]:
        if faiss_idx < 0:
            continue
        results.append(int(sbert_id_map[faiss_idx]))
    return results


def precision_at_k(ranked: List[int], relevant: Set[int], k: int) -> float:
    """Precision@K."""
    if k == 0:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / k


def recall_at_k(ranked: List[int], relevant: Set[int], k: int) -> float:
    """Recall@K."""
    if not relevant:
        return 0.0
    hits = sum(1 for doc_id in ranked[:k] if doc_id in relevant)
    return hits / len(relevant)


def mrr(ranked: List[int], relevant: Set[int]) -> float:
    """Mean Reciprocal Rank."""
    for idx, doc_id in enumerate(ranked, start=1):
        if doc_id in relevant:
            return 1.0 / idx
    return 0.0


def evaluate(
    queries: List[str],
    tag_index: Dict[str, Set[int]],
    vectorizer,
    tfidf_matrix,
    svd,
    index,
    id_map,
    df,
    top_k: int = 5,
    sbert_model=None,
    sbert_index=None,
    sbert_id_map=None,
    sbert_en_model=None,
    sbert_en_index=None,
    sbert_en_id_map=None,
) -> Dict:
    """Calcule P@K, R@K, MRR pour TF-IDF et FAISS."""
    results = []
    for query in queries:
        relevant = tag_index.get(query, set())
        tfidf_ranked = run_tfidf_search(query, vectorizer, tfidf_matrix, df, top_k)
        faiss_ranked = run_faiss_search(query, vectorizer, svd, index, id_map, top_k)
        sbert_ranked = []
        if sbert_model and sbert_index is not None and sbert_id_map is not None:
            sbert_ranked = run_sbert_search(
                query, sbert_model, sbert_index, sbert_id_map, top_k
            )

        item = {
            "query": query,
            "relevant_count": len(relevant),
            "tfidf": {
                "precision_at_k": precision_at_k(tfidf_ranked, relevant, top_k),
                "recall_at_k": recall_at_k(tfidf_ranked, relevant, top_k),
                "mrr": mrr(tfidf_ranked, relevant),
            },
            "semantic": {
                "precision_at_k": precision_at_k(faiss_ranked, relevant, top_k),
                "recall_at_k": recall_at_k(faiss_ranked, relevant, top_k),
                "mrr": mrr(faiss_ranked, relevant),
            },
        }
        if sbert_ranked:
            item["sbert"] = {
                "precision_at_k": precision_at_k(sbert_ranked, relevant, top_k),
                "recall_at_k": recall_at_k(sbert_ranked, relevant, top_k),
                "mrr": mrr(sbert_ranked, relevant),
            }

        if sbert_en_model and sbert_en_index is not None and sbert_en_id_map is not None:
            sbert_en_ranked = run_sbert_search(
                query, sbert_en_model, sbert_en_index, sbert_en_id_map, top_k
            )
            item["sbert_en"] = {
                "precision_at_k": precision_at_k(sbert_en_ranked, relevant, top_k),
                "recall_at_k": recall_at_k(sbert_en_ranked, relevant, top_k),
                "mrr": mrr(sbert_en_ranked, relevant),
            }

        results.append(
            {
                **item
            }
        )

    def avg(metric_key: str, system: str) -> float:
        values = [r[system][metric_key] for r in results if r["relevant_count"] > 0]
        return float(np.mean(values)) if values else 0.0

    summary = {
        "queries": len(results),
        "top_k": top_k,
        "tfidf_avg": {
            "precision_at_k": avg("precision_at_k", "tfidf"),
            "recall_at_k": avg("recall_at_k", "tfidf"),
            "mrr": avg("mrr", "tfidf"),
        },
        "semantic_avg": {
            "precision_at_k": avg("precision_at_k", "semantic"),
            "recall_at_k": avg("recall_at_k", "semantic"),
            "mrr": avg("mrr", "semantic"),
        },
    }
    if any("sbert" in r for r in results):
        summary["sbert_avg"] = {
            "precision_at_k": avg("precision_at_k", "sbert"),
            "recall_at_k": avg("recall_at_k", "sbert"),
            "mrr": avg("mrr", "sbert"),
        }
    if any("sbert_en" in r for r in results):
        summary["sbert_en_avg"] = {
            "precision_at_k": avg("precision_at_k", "sbert_en"),
            "recall_at_k": avg("recall_at_k", "sbert_en"),
            "mrr": avg("mrr", "sbert_en"),
        }
    return {"summary": summary, "per_query": results}


def save_report(report: Dict) -> None:
    """Sauvegarde le rapport de metriques en JSON et TXT."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    json_path = os.path.join(RESULTS_DIR, "metrics_report.json")
    txt_path = os.path.join(RESULTS_DIR, "metrics_report.txt")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = ["Metrics Report (proxy labels via tags)"]
    lines.append(f"Queries: {report['summary']['queries']}")
    lines.append(f"Top K: {report['summary']['top_k']}")
    lines.append("TF-IDF averages:")
    lines.append(
        f"  P@K={report['summary']['tfidf_avg']['precision_at_k']:.4f} | "
        f"R@K={report['summary']['tfidf_avg']['recall_at_k']:.4f} | "
        f"MRR={report['summary']['tfidf_avg']['mrr']:.4f}"
    )
    lines.append("Semantic averages:")
    lines.append(
        f"  P@K={report['summary']['semantic_avg']['precision_at_k']:.4f} | "
        f"R@K={report['summary']['semantic_avg']['recall_at_k']:.4f} | "
        f"MRR={report['summary']['semantic_avg']['mrr']:.4f}"
    )
    if "sbert_avg" in report["summary"]:
        lines.append("SBERT averages:")
        lines.append(
            f"  P@K={report['summary']['sbert_avg']['precision_at_k']:.4f} | "
            f"R@K={report['summary']['sbert_avg']['recall_at_k']:.4f} | "
            f"MRR={report['summary']['sbert_avg']['mrr']:.4f}"
        )
    if "sbert_en_avg" in report["summary"]:
        lines.append("SBERT EN averages:")
        lines.append(
            f"  P@K={report['summary']['sbert_en_avg']['precision_at_k']:.4f} | "
            f"R@K={report['summary']['sbert_en_avg']['recall_at_k']:.4f} | "
            f"MRR={report['summary']['sbert_en_avg']['mrr']:.4f}"
        )
    lines.append("")
    lines.append("Per-query:")
    for item in report["per_query"]:
        lines.append(f"- {item['query']} (relevant={item['relevant_count']})")
        lines.append(
            f"  TF-IDF: P@K={item['tfidf']['precision_at_k']:.4f} | "
            f"R@K={item['tfidf']['recall_at_k']:.4f} | "
            f"MRR={item['tfidf']['mrr']:.4f}"
        )
        lines.append(
            f"  Semantic: P@K={item['semantic']['precision_at_k']:.4f} | "
            f"R@K={item['semantic']['recall_at_k']:.4f} | "
            f"MRR={item['semantic']['mrr']:.4f}"
        )
        if "sbert" in item:
            lines.append(
                f"  SBERT: P@K={item['sbert']['precision_at_k']:.4f} | "
                f"R@K={item['sbert']['recall_at_k']:.4f} | "
                f"MRR={item['sbert']['mrr']:.4f}"
            )
        if "sbert_en" in item:
            lines.append(
                f"  SBERT EN: P@K={item['sbert_en']['precision_at_k']:.4f} | "
                f"R@K={item['sbert_en']['recall_at_k']:.4f} | "
                f"MRR={item['sbert_en']['mrr']:.4f}"
            )

    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))


def main() -> int:
    """Lance l'evaluation des metriques basee sur les tags."""
    df = load_metadata(DATA_PATH)
    vectorizer, tfidf_matrix, svd, doc_vectors, id_map, index = load_artifacts()
    sbert_id_map, sbert_index = load_sbert_artifacts()
    sbert_en_id_map, sbert_en_index = load_sbert_en_artifacts()
    sbert_model = None
    sbert_en_model = None
    if sbert_id_map is not None and sbert_index is not None:
        try:
            from sentence_transformers import SentenceTransformer

            sbert_model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        except Exception:
            sbert_model = None
    if sbert_en_id_map is not None and sbert_en_index is not None:
        try:
            from sentence_transformers import SentenceTransformer

            sbert_en_model = SentenceTransformer("paraphrase-MiniLM-L6-v2")
        except Exception:
            sbert_en_model = None

    tag_index = build_tag_index(df)
    tag_counts = sorted(
        [(tag, len(doc_ids)) for tag, doc_ids in tag_index.items()],
        key=lambda x: x[1],
        reverse=True,
    )

    # use top tags as queries (proxy relevance)
    top_tags = [tag for tag, _ in tag_counts[:20]]
    if not top_tags:
        raise ValueError("No tags found to build proxy evaluation queries.")

    report = evaluate(
        queries=top_tags,
        tag_index=tag_index,
        vectorizer=vectorizer,
        tfidf_matrix=tfidf_matrix,
        svd=svd,
        index=index,
        id_map=id_map,
        df=df,
        top_k=5,
        sbert_model=sbert_model,
        sbert_index=sbert_index,
        sbert_id_map=sbert_id_map,
        sbert_en_model=sbert_en_model,
        sbert_en_index=sbert_en_index,
        sbert_en_id_map=sbert_en_id_map,
    )
    save_report(report)

    print("Saved:")
    print(f"- {os.path.join(RESULTS_DIR, 'metrics_report.json')}")
    print(f"- {os.path.join(RESULTS_DIR, 'metrics_report.txt')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Interface Streamlit pour la recherche lexicale vs semantique."""
import os
import pickle
import re
import html

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

try:
    import faiss
except ImportError as exc:
    raise ImportError(
        "faiss is required. Install faiss-cpu (pip) before running this app."
    ) from exc

try:
    from sentence_transformers import SentenceTransformer
except Exception:
    SentenceTransformer = None


MODEL_DIR = "models"
DATA_PATH = "data/processed.csv"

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

SBERT_MODEL_NAME = "paraphrase-multilingual-MiniLM-L12-v2"
SBERT_EN_MODEL_NAME = "paraphrase-MiniLM-L6-v2"

REQUIRED_ARTIFACTS = [
    TFIDF_VECTORIZER_PATH,
    TFIDF_MATRIX_PATH,
    SVD_PATH,
    DOC_VECTORS_PATH,
    ID_MAP_PATH,
    FAISS_INDEX_PATH,
]


def validate_artifacts() -> None:
    """Verifie la presence des artefacts requis pour la recherche."""
    missing = [path for path in REQUIRED_ARTIFACTS if not os.path.exists(path)]
    if missing:
        missing_list = "\n".join(f"- {p}" for p in missing)
        raise FileNotFoundError(
            "Missing required model artifacts. Build the index first.\n" + missing_list
        )


@st.cache_data(show_spinner=False)
def load_metadata(path: str) -> pd.DataFrame:
    """Charge le dataset nettoye pour l'affichage dans l'UI."""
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


@st.cache_resource(show_spinner=False)
def load_artifacts():
    """Charge les artefacts (vectorizer, SVD, index FAISS)."""
    validate_artifacts()
    vectorizer = joblib.load(TFIDF_VECTORIZER_PATH)
    tfidf_matrix = joblib.load(TFIDF_MATRIX_PATH)
    svd = joblib.load(SVD_PATH)
    doc_vectors = np.load(DOC_VECTORS_PATH)
    with open(ID_MAP_PATH, "rb") as f:
        id_map = pickle.load(f)
    index = faiss.read_index(FAISS_INDEX_PATH)
    return vectorizer, tfidf_matrix, svd, doc_vectors, id_map, index


@st.cache_resource(show_spinner=False)
def load_sbert():
    """Charge le modele SBERT et son index FAISS si disponibles."""
    if SentenceTransformer is None:
        return None, None, None
    if not os.path.exists(SBERT_ID_MAP_PATH) or not os.path.exists(SBERT_FAISS_INDEX_PATH):
        return None, None, None
    with open(SBERT_ID_MAP_PATH, "rb") as f:
        sbert_id_map = pickle.load(f)
    sbert_index = faiss.read_index(SBERT_FAISS_INDEX_PATH)
    sbert_model = SentenceTransformer(SBERT_MODEL_NAME)
    return sbert_model, sbert_index, sbert_id_map


@st.cache_resource(show_spinner=False)
def load_sbert_en():
    """Charge le modele SBERT anglais et son index FAISS si disponibles."""
    if SentenceTransformer is None:
        return None, None, None
    if not os.path.exists(SBERT_EN_ID_MAP_PATH) or not os.path.exists(SBERT_EN_FAISS_INDEX_PATH):
        return None, None, None
    with open(SBERT_EN_ID_MAP_PATH, "rb") as f:
        sbert_en_id_map = pickle.load(f)
    sbert_en_index = faiss.read_index(SBERT_EN_FAISS_INDEX_PATH)
    sbert_en_model = SentenceTransformer(SBERT_EN_MODEL_NAME)
    return sbert_en_model, sbert_en_index, sbert_en_id_map


@st.cache_data(show_spinner=False)
def load_perf_report(path: str) -> dict:
    """Charge le rapport de performance pour affichage."""
    if not os.path.exists(path):
        return {}
    return pd.read_json(path, typ="series").to_dict()


def preprocess_text(text: str) -> str:
    """Nettoyage minimal de la requete."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.strip().split())


def preview_text(text: str, limit: int = 220) -> str:
    """Retourne un extrait court pour l'affichage."""
    text = text or ""
    text = text.replace("\n", " ")
    if len(text) <= limit:
        return text
    return text[:limit].rstrip() + "..."


def top_k_from_scores(scores: np.ndarray, k: int):
    """Retourne les indices des k meilleurs scores."""
    k = min(k, len(scores))
    if k == 0:
        return []
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx.tolist()


def _tag_mask(df: pd.DataFrame, tag: str):
    if not tag:
        return None
    return df["tags"].str.contains(tag, case=False, na=False)


def run_tfidf_search(query: str, vectorizer, tfidf_matrix, df, top_k: int, tag: str = ""):
    """Recherche TF-IDF avec filtre optionnel par tag."""
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, tfidf_matrix).ravel()
    mask = _tag_mask(df, tag)
    if mask is not None:
        scores = np.where(mask.to_numpy(), scores, -np.inf)
    idxs = top_k_from_scores(scores, top_k)
    results = []
    for rank, row_idx in enumerate(idxs, start=1):
        row = df.iloc[row_idx]
        results.append(
            {
                "rank": rank,
                "score": float(scores[row_idx]),
                "doc_id": int(row["doc_id"]),
                "tags": row["tags"],
                "preview": preview_text(row["text"]),
                "full_text": row["text"],
            }
        )
    return results


def run_faiss_search(
    query: str,
    vectorizer,
    svd,
    index,
    id_map,
    df,
    top_k: int,
    tag: str = "",
):
    """Recherche FAISS avec filtre optionnel par tag."""
    query_vec = vectorizer.transform([query])
    query_vec = svd.transform(query_vec)
    query_vec = normalize(query_vec, norm="l2", axis=1)
    query_vec = query_vec.astype(np.float32, copy=False)

    candidate_k = min(len(id_map), max(top_k * 5, top_k))
    scores, idxs = index.search(query_vec, candidate_k)
    results = []
    for rank, (score, faiss_idx) in enumerate(zip(scores[0], idxs[0]), start=1):
        if faiss_idx < 0:
            continue
        doc_id = int(id_map[faiss_idx])
        row = df.loc[df["doc_id"] == doc_id].iloc[0]
        if tag and not str(row["tags"]).lower().find(tag.lower()) >= 0:
            continue
        results.append(
            {
                "rank": len(results) + 1,
                "score": float(score),
                "doc_id": doc_id,
                "tags": row["tags"],
                "preview": preview_text(row["text"]),
                "full_text": row["text"],
            }
        )
        if len(results) >= top_k:
            break
    return results


def run_sbert_search(
    query: str,
    sbert_model,
    sbert_index,
    sbert_id_map,
    df,
    top_k: int,
    tag: str = "",
):
    """Recherche SBERT avec filtre optionnel par tag."""
    query_vec = sbert_model.encode([query])
    query_vec = query_vec.astype(np.float32, copy=False)
    norms = np.linalg.norm(query_vec, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    query_vec = query_vec / norms

    scores, idxs = sbert_index.search(query_vec, min(top_k * 5, len(sbert_id_map)))
    results = []
    for faiss_idx, score in zip(idxs[0], scores[0]):
        if faiss_idx < 0:
            continue
        doc_id = int(sbert_id_map[faiss_idx])
        row = df.loc[df["doc_id"] == doc_id].iloc[0]
        if tag and not str(row["tags"]).lower().find(tag.lower()) >= 0:
            continue
        results.append(
            {
                "rank": len(results) + 1,
                "score": float(score),
                "doc_id": doc_id,
                "tags": row["tags"],
                "preview": preview_text(row["text"]),
                "full_text": row["text"],
            }
        )
        if len(results) >= top_k:
            break
    return results


def _highlight(text: str, query: str) -> str:
    """Surligne les mots de la requete dans un extrait HTML."""
    safe = html.escape(text)
    tokens = [t for t in re.split(r"\W+", query.lower()) if t]
    if not tokens:
        return safe
    pattern = r"(" + "|".join(re.escape(t) for t in tokens) + r")"
    return re.sub(
        pattern,
        r"<mark>\1</mark>",
        safe,
        flags=re.IGNORECASE,
    )


def render_results(title: str, results, query: str):
    """Affiche une liste de resultats sous forme de cartes."""
    st.subheader(title)
    for r in results:
        preview = _highlight(r["preview"], query)
        full_text = html.escape(r.get("full_text", "")).replace("\n", "<br>")
        with st.container():
            st.markdown(
                f"""
                <div class="result-card">
                    <div><strong>{r['rank']}.</strong>
                        <span class="score">score={r['score']:.4f}</span>
                        <span> | doc_id={r['doc_id']}</span>
                    </div>
                    <div class="tags">Tags: {html.escape(str(r['tags']))}</div>
                    <div>{preview}</div>
                    <details class="details">
                        <summary>Voir document complet</summary>
                        <div>{full_text}</div>
                    </details>
                </div>
                """,
                unsafe_allow_html=True,
            )


def main():
    """Point d'entree Streamlit."""
    st.set_page_config(page_title="Moteur de recherche semantique", layout="wide")

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600&family=DM+Serif+Display&display=swap');

        :root {
            --bg: #0b1220;
            --panel: #121a2b;
            --panel-2: #0f172a;
            --text: #e7edf8;
            --muted: #9fb0c6;
            --accent: #2dd4bf;
            --accent-2: #60a5fa;
            --border: #22304a;
        }

        .stApp {
            background: radial-gradient(1200px 600px at 10% 0%, #15223a 0%, var(--bg) 55%) fixed;
            color: var(--text);
            font-family: "Space Grotesk", sans-serif;
        }

        h1, h2, h3 {
            font-family: "DM Serif Display", serif;
            letter-spacing: 0.2px;
        }

        .hero {
            background: linear-gradient(135deg, rgba(45,212,191,0.18), rgba(96,165,250,0.12));
            border: 1px solid var(--border);
            border-radius: 16px;
            padding: 18px 22px;
            margin-bottom: 18px;
        }

        .pill {
            display: inline-block;
            padding: 4px 10px;
            border-radius: 999px;
            background: rgba(45,212,191,0.2);
            color: var(--text);
            font-size: 12px;
            border: 1px solid var(--border);
        }

        .panel {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 14px;
            padding: 16px;
            margin-bottom: 12px;
            box-shadow: 0 6px 18px rgba(0,0,0,0.25);
        }

        .result-card {
            background: var(--panel-2);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 12px 14px;
            margin-bottom: 10px;
        }
        .details {
            margin-top: 8px;
            padding: 8px 10px;
            border: 1px dashed var(--border);
            border-radius: 10px;
            background: rgba(255,255,255,0.02);
        }
        .details summary {
            cursor: pointer;
            font-weight: 600;
            color: var(--accent-2);
        }

        .score {
            color: var(--accent);
            font-weight: 600;
        }

        .tags {
            color: var(--muted);
            font-size: 12px;
        }

        .query-box input {
            border-radius: 10px !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(
        """
        <div class="hero">
            <div class="pill">Comparaison Lexicale vs Semantique</div>
            <h1>Moteur de recherche semantique</h1>
            <p>TF‑IDF pour la recherche lexicale et LSA + FAISS pour la recherche semantique.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Parametres")
        top_k = st.slider("Top K", min_value=1, max_value=20, value=5, step=1)
        st.caption("Ajustez le nombre de documents retournes.")

        perf = load_perf_report(os.path.join("results", "perf_report.json"))
        if perf:
            st.divider()
            st.subheader("Performance")
            methods = ["TF‑IDF", "FAISS+LSA"]
            latencies = [
                perf.get("avg_tfidf_search_sec", 0.0),
                perf.get("avg_faiss_search_sec", 0.0),
            ]
            if perf.get("avg_sbert_search_sec") is not None:
                methods.append("SBERT")
                latencies.append(perf.get("avg_sbert_search_sec", 0.0))
            perf_df = pd.DataFrame(
                {
                    "methode": methods,
                    "latence_sec": latencies,
                }
            )
            st.bar_chart(perf_df, x="methode", y="latence_sec", height=220)

        st.divider()
        st.subheader("Langue")
        lang = st.selectbox(
            "Exemples multilingues",
            ["Francais", "Anglais", "Espagnol"],
            index=0,
        )
        st.caption(
            "Le corpus est en anglais. Les requetes FR/ES sont possibles avec SBERT multilingue."
        )
        example_map = {
            "Francais": ["changement climatique", "marché boursier", "élection au Royaume-Uni"],
            "Anglais": ["climate change summit", "stock market rally", "uk election campaign"],
            "Espagnol": ["cambio climático", "mercado bursátil", "elecciones en el Reino Unido"],
        }
        for ex in example_map.get(lang, []):
            if st.button(f"Exemple: {ex}"):
                st.session_state["query_input"] = ex

        use_tag_filter = st.checkbox("Filtrer par tag", value=False)
        selected_tag = ""
        if use_tag_filter:
            try:
                df_tags = load_metadata(DATA_PATH)
                tags = (
                    df_tags["tags"]
                    .fillna("")
                    .str.lower()
                    .str.replace(";", ",")
                    .str.split(",")
                    .explode()
                    .str.strip()
                )
                tags = sorted({t for t in tags.tolist() if t})
                selected_tag = st.selectbox("Tag", tags)
            except Exception:
                selected_tag = ""

    st.markdown('<div class="panel">', unsafe_allow_html=True)
    query = st.text_input("Requete en langage naturel", value="", key="query_input")
    run = st.button("Rechercher")
    st.markdown("</div>", unsafe_allow_html=True)

    if run:
        query = preprocess_text(query)
        if not query:
            st.warning("Veuillez saisir une requete.")
            return

        try:
            df = load_metadata(DATA_PATH)
            vectorizer, tfidf_matrix, svd, doc_vectors, id_map, index = load_artifacts()
        except Exception as exc:
            st.error(f"Erreur: {exc}")
            return

        sbert_model, sbert_index, sbert_id_map = load_sbert()
        sbert_en_model, sbert_en_index, sbert_en_id_map = load_sbert_en()
        cols = 2 + int(sbert_model is not None) + int(sbert_en_model is not None)
        col_list = st.columns(cols)
        with col_list[0]:
            tfidf_results = run_tfidf_search(
                query, vectorizer, tfidf_matrix, df, top_k, tag=selected_tag
            )
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            render_results("TF‑IDF (lexical)", tfidf_results, query)
            st.markdown("</div>", unsafe_allow_html=True)
        with col_list[1]:
            semantic_results = run_faiss_search(
                query, vectorizer, svd, index, id_map, df, top_k, tag=selected_tag
            )
            st.markdown('<div class="panel">', unsafe_allow_html=True)
            render_results("FAISS + LSA (semantique)", semantic_results, query)
            st.markdown("</div>", unsafe_allow_html=True)
        col_idx = 2
        if sbert_model:
            with col_list[col_idx]:
                sbert_results = run_sbert_search(
                    query, sbert_model, sbert_index, sbert_id_map, df, top_k, tag=selected_tag
                )
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                render_results("SBERT multilingue", sbert_results, query)
                st.markdown("</div>", unsafe_allow_html=True)
            col_idx += 1
        if sbert_en_model:
            with col_list[col_idx]:
                sbert_en_results = run_sbert_search(
                    query, sbert_en_model, sbert_en_index, sbert_en_id_map, df, top_k, tag=selected_tag
                )
                st.markdown('<div class="panel">', unsafe_allow_html=True)
                render_results("SBERT anglais (MiniLM)", sbert_en_results, query)
                st.markdown("</div>", unsafe_allow_html=True)


if __name__ == "__main__":
    main()

# MoteurDeRechercheDocuments

Semantic search pipeline for BBC news articles using TF-IDF + LSA embeddings and a FAISS index.

## Dataset

- Source: BBC news dataset
- Lien Kaggle: https://www.kaggle.com/datasets/shineucc/bbc-news-dataset
- Processed file: `data/processed.csv`
- Rows: N=2126 (after cleaning)
- Columns: `doc_id`, `text`, `tags`

## Install

```powershell
pip install -r requirements.txt
```

## Run

```powershell
python src\00_check_data.py
python src\01_prepare_data.py
python src\02_build_index_tfidf_lsa.py
python src\03_search_cli.py
python src\04_evaluate_and_time.py
python src\05_eval_metrics.py
python tests_smoke.py
python src\06_build_index_sbert.py
```

## Demo (Streamlit)

```powershell
streamlit run app.py
```

## Bonus (SBERT multilingue)

- Modele: paraphrase-multilingual-MiniLM-L12-v2
- Script: `src/06_build_index_sbert.py` (embeddings + index FAISS)

## TF-IDF vs Semantic Search

- TF-IDF: lexical matching using sparse term weights (exact word overlap).
- Semantic (LSA + FAISS): projects documents into dense latent space and searches by cosine similarity via FAISS.

## Generated Artifacts (models/)

- `models/tfidf_vectorizer.joblib`
- `models/tfidf_matrix.joblib`
- `models/svd.joblib`
- `models/doc_vectors.npy`
- `models/id_map.pkl`
- `models/faiss.index`

## Report Outputs (results/)

- `results/queries_results.json`
- `results/queries_results.txt`
- `results/perf_report.json`
- `results/perf_report.txt`

## Docs

- `docs/REPORT_TEMPLATE.md`
- `docs/faiss_config.md`
- `docs/architecture.txt`

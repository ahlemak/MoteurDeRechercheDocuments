# Rapport - Moteur de Recherche Semantique (FAISS + LSA)

## 1. Introduction
- Contexte et motivation
- Objectifs du projet

## 2. Etat de l'art (bases de donnees vectorielles)
- Principe des embeddings
- Recherche par similarite (cosinus / L2)
- FAISS: avantages et limites

## 3. Methodologie
### 3.1 Choix du dataset
- Nom: BBC news dataset
- Source: (ajouter le lien Kaggle ou Hugging Face)
- Description des colonnes
- Taille: N = (indiquer 2410 brut / 2126 nettoye)

### 3.2 Pipeline de traitement
- Nettoyage texte
- Creation doc_id
- Suppression doublons

### 3.3 Vectorisation
- TF-IDF (parametres)
- LSA / TruncatedSVD (256 dimensions, random_state=42)

### 3.4 Base vectorielle
- FAISS IndexFlatIP
- Normalisation L2 pour cosinus

## 4. Implementation
- Scripts principaux:
  - 01_prepare_data.py
  - 02_build_index_tfidf_lsa.py
  - 03_search_cli.py
  - 04_evaluate_and_time.py

## 5. Resultats
- Requetes tests (12 requetes)
- Comparaison TF-IDF vs LSA
- Resultats qualitatifs

## 6. Analyse des performances
- Temps moyen par requete
- Taille des artefacts
- Discussion

## 7. Discussion critique
- Limites
- Ameliorations possibles

## 8. Conclusion
- Resume des apports
- Perspectives

## 9. Annexes
- Configuration FAISS
- Parametres TF-IDF / LSA

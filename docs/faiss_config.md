# Configuration FAISS

- Type d'index: IndexFlatIP
- Dimension: 256 (LSA)
- Normalisation: L2 sur les vecteurs pour utiliser la similarite cosinus via produit scalaire
- Donnees indexees: doc_vectors.npy (float32)
- Mapping des IDs: id_map.pkl (faiss row -> doc_id)

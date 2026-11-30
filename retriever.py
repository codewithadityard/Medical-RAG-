import os
import json
import pickle
import faiss
from sentence_transformers import SentenceTransformer, CrossEncoder


class MedicalHybridRetriever:
    def __init__(self, index_dir="data/processed/retriever"):
        # Load artifacts
        self.faiss_index = faiss.read_index(f"{index_dir}/dense.faiss")

        with open(f"{index_dir}/sparse.bm25", "rb") as f:
            self.bm25_index = pickle.load(f)

        with open(f"{index_dir}/documents.pkl", "rb") as f:
            self.documents = pickle.load(f)

        # Load document metadata if available (maps doc index -> pmid & disease_ids)
        meta_path = f"{index_dir}/doc_metadata.json"
        if os.path.exists(meta_path):
            with open(meta_path, "r", encoding="utf-8") as f:
                self.metadata = json.load(f)
        else:
            self.metadata = []

        # Fast O(1) lookup: disease_id -> list of document indices
        self.disease_to_doc_indices = {}
        for idx, meta in enumerate(self.metadata):
            for d_id in meta.get("disease_ids", []):
                self.disease_to_doc_indices.setdefault(d_id, []).append(idx)

        # Load Models
        self.bi_encoder = SentenceTransformer("pritamdeka/S-PubMedBert-MS-MARCO")
        # Cross-encoder for final reranking
        self.cross_encoder = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

    def _rrf(self, dense_ranks, sparse_ranks, k=60):
        """Reciprocal Rank Fusion"""
        rrf_scores = {}

        for rank, doc_idx in enumerate(dense_ranks):
            if doc_idx >= 0:
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)

        for rank, doc_idx in enumerate(sparse_ranks):
            if doc_idx >= 0:
                rrf_scores[doc_idx] = rrf_scores.get(doc_idx, 0.0) + 1.0 / (k + rank + 1)

        # Sort by highest RRF score
        sorted_docs = sorted(rrf_scores.items(), key=lambda x: x[1], reverse=True)
        return [doc_idx for doc_idx, score in sorted_docs]

    def search(self, query, top_k=5, disease_id=None, return_metadata=False):
        if not self.documents:
            return []

        # 1. Dense Search
        query_emb = self.bi_encoder.encode([query]).astype("float32")
        faiss.normalize_L2(query_emb)
        search_k = min(20, len(self.documents))
        _, dense_indices = self.faiss_index.search(query_emb, search_k)
        dense_ranks = dense_indices[0].tolist()

        # 2. Sparse Search
        tokenized_query = query.lower().split()
        sparse_scores = self.bm25_index.get_scores(tokenized_query)
        sparse_ranks = sparse_scores.argsort()[::-1][:search_k].tolist()

        # 3. Fuse Ranks (RRF)
        fused_indices = self._rrf(dense_ranks, sparse_ranks)[:10]

        # 3.5 Disease-ID Candidate Boosting (prevents cross-disease pollution)
        if disease_id and disease_id in self.disease_to_doc_indices:
            disease_docs = self.disease_to_doc_indices[disease_id][:5]
            for d_idx in reversed(disease_docs):
                if d_idx not in fused_indices:
                    fused_indices.insert(0, d_idx)
            fused_indices = fused_indices[:12]

        if not fused_indices:
            return []

        candidate_docs = [self.documents[i] for i in fused_indices]

        # 4. Cross-Encoder Reranking
        # Bi-encoders compress to a single vector. Cross-encoders look at the query
        # and document together for deeper contextual attention.
        cross_inp = [[query, doc] for doc in candidate_docs]
        cross_scores = self.cross_encoder.predict(cross_inp)

        # Sort final results by cross-encoder score
        reranked = sorted(
            zip(cross_scores, fused_indices, candidate_docs),
            key=lambda x: x[0],
            reverse=True,
        )[:top_k]

        if return_metadata:
            return [
                {
                    "text": doc,
                    "score": float(score),
                    "metadata": self.metadata[idx] if idx < len(self.metadata) else {},
                }
                for score, idx, doc in reranked
            ]

        return [doc for _, _, doc in reranked]


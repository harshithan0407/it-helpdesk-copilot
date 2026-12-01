"""Day 5: the search engines.

Two retrievers with the same interface, so we can compare them fairly:
  - TfidfRetriever:     classic keyword search (the "old-school" baseline)
  - EmbeddingRetriever: semantic search with a sentence-embedding model (the "AI" baseline)

Both have:
  .fit(texts)            build the index from knowledge-base tickets
  .search(query, k)      return [(row_index, score), ...] best first
"""
import os

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

import config


class TfidfRetriever:
    name = "tfidf"

    def __init__(self):
        self.vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=1, sublinear_tf=True, stop_words="english")
        self.matrix = None

    def fit(self, texts):
        self.matrix = self.vectorizer.fit_transform(texts)  # rows are L2-normalised already
        return self

    def search_many(self, queries, k=5):
        q = self.vectorizer.transform(queries)
        scores = (q @ self.matrix.T).toarray()
        return _top_k(scores, k)

    def search(self, query, k=5):
        return self.search_many([query], k)[0]


class EmbeddingRetriever:
    name = "embedding"

    def __init__(self, model_name=config.EMBEDDING_MODEL, encoder=None):
        if encoder is None:
            from sentence_transformers import SentenceTransformer
            encoder = SentenceTransformer(model_name)
        self.encoder = encoder
        self.model_name = model_name
        self.embeddings = None
        self.index = None

    def encode(self, texts, batch_size=64):
        emb = self.encoder.encode(list(texts), batch_size=batch_size, show_progress_bar=len(texts) > 200)
        return normalize(np.asarray(emb, dtype="float32"))  # cosine similarity = dot product

    def fit(self, texts=None, embeddings=None):
        self.embeddings = embeddings if embeddings is not None else self.encode(texts)
        self.index = None
        # Plain numpy is fast enough for < ~100k tickets. FAISS is opt-in (USE_FAISS=1) because
        # on macOS faiss-cpu and PyTorch load two different OpenMP libraries and crash (segfault).
        if os.getenv("USE_FAISS") == "1":
            import faiss
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings)
        return self

    def search_many(self, queries, k=5):
        q = self.encode(queries)
        if self.index is not None:
            scores, idx = self.index.search(q, k)
            return [list(zip(i.tolist(), s.tolist())) for i, s in zip(idx, scores)]
        return _top_k(q @ self.embeddings.T, k)

    def search(self, query, k=5):
        return self.search_many([query], k)[0]


def _top_k(scores: np.ndarray, k: int):
    k = min(k, scores.shape[1])
    idx = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    results = []
    for row, cand in enumerate(idx):
        order = cand[np.argsort(-scores[row, cand])]
        results.append([(int(i), float(scores[row, i])) for i in order])
    return results

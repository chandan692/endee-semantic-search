"""Semantic search over notes using Endee as the vector database.

Embeddings are built locally with TF-IDF + truncated SVD (32 dimensions),
L2-normalised, and searched by cosine similarity. Use --dry-run to check
the embedding pipeline without a running Endee server.
"""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

DIMENSION = 32
COLLECTION = "notes"
DATA_PATH = Path(__file__).parent / "data" / "documents.json"


def load_docs(path=DATA_PATH):
    """Load documents from a JSON list of {id, title, text} objects."""
    with open(path, encoding="utf-8") as f:
        return json.load(f)


class Embedder:
    """TF-IDF + SVD embedder producing fixed-size normalised vectors."""

    def __init__(self, dimension=DIMENSION):
        self.dimension = dimension
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.svd = None

    def fit_transform(self, texts):
        tfidf = self.vectorizer.fit_transform(texts)
        n_components = min(self.dimension, min(tfidf.shape) - 1)
        self.svd = TruncatedSVD(n_components=n_components, random_state=42)
        vectors = self.svd.fit_transform(tfidf)
        return self._pad(normalize(vectors))

    def transform(self, texts):
        if self.svd is None:
            raise RuntimeError("Embedder must be fitted before transform()")
        tfidf = self.vectorizer.transform(texts)
        vectors = self.svd.transform(tfidf)
        return self._pad(normalize(vectors))

    def _pad(self, vectors):
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape[1] < self.dimension:
            pad = np.zeros((vectors.shape[0], self.dimension - vectors.shape[1]), dtype=np.float32)
            vectors = np.hstack([vectors, pad])
        return vectors


def local_search(docs, vectors, query_vector, top_k=3):
    scores = vectors @ query_vector[0]
    order = np.argsort(scores)[::-1][:top_k]
    return [(docs[i], float(scores[i])) for i in order]


def endee_search(docs, vectors, query_vector, top_k=3):
    """Create the notes collection in Endee, upsert vectors, and search."""
    from endee import Endee

    client = Endee(os.environ.get("ENDEE_URL", "http://localhost:8080"))
    try:
        client.create_index(name=COLLECTION, dimension=DIMENSION, space_type="cosine")
    except Exception:
        pass  # collection may already exist
    index = client.get_index(name=COLLECTION)
    index.upsert([
        {"id": doc["id"], "vector": vector.tolist(),
         "meta": {"title": doc["title"], "text": doc["text"]}}
        for doc, vector in zip(docs, vectors)
    ])
    results = index.query(vector=query_vector[0].tolist(), top_k=top_k)
    by_id = {doc["id"]: doc for doc in docs}
    return [(by_id.get(r["id"], {"title": r["id"], "text": ""}),
             float(r.get("similarity", r.get("score", 0.0)))) for r in results]


def main():
    parser = argparse.ArgumentParser(description="Endee semantic search")
    parser.add_argument("query", nargs="?", default="customer churn")
    parser.add_argument("--dry-run", action="store_true",
                        help="search locally without contacting Endee")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    docs = load_docs()
    embedder = Embedder()
    vectors = embedder.fit_transform([d["title"] + ". " + d["text"] for d in docs])
    query_vector = embedder.transform([args.query])

    if args.dry_run:
        results = local_search(docs, vectors, query_vector, args.top_k)
    else:
        results = endee_search(docs, vectors, query_vector, args.top_k)

    for doc, score in results:
        print(f"{score:.3f}  {doc['title']}: {doc['text']}")


if __name__ == "__main__":
    main()

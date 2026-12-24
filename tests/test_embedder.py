import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app import Embedder, load_docs, local_search


def test_churn_query_ranks_churn_note_first():
    docs = load_docs()
    embedder = Embedder()
    vectors = embedder.fit_transform([d["title"] + ". " + d["text"] for d in docs])
    assert vectors.shape == (len(docs), 32)
    query = embedder.transform(["how do I reduce customer churn and stop cancellations?"])
    results = local_search(docs, vectors, query, top_k=3)
    assert results[0][0]["id"] == "note-1"

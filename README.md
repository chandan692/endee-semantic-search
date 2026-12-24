# Endee Semantic Search

Semantic search over a small set of notes, powered by [Endee](https://github.com/endee-io/endee), a high-performance vector database.

## Design

- Documents in data/documents.json (10 notes) are embedded locally.
- Embedding: TF-IDF followed by truncated SVD, producing 32-dimensional vectors. This keeps the project self-contained, with no external embedding API or model download.
- Vectors are L2-normalised, stored in an Endee collection named notes, and searched with cosine similarity.
- A --dry-run mode builds embeddings and prints top local matches without a running Endee server.

## Setup

Start Endee:

    docker compose up -d

Install Python dependencies:

    pip install -r requirements.txt

## Usage

Index the notes and run a query:

    python app.py "how do I stop customers cancelling?"

Try it without Endee running:

    python app.py --dry-run "customer churn"

## Tests

    python -m pytest tests/

The test checks that a churn-related query ranks the churn note first.

## Files

- app.py - embedder, document loading, Endee indexing and search
- data/documents.json - sample notes
- docker-compose.yml - local Endee server
- requirements.txt - Python dependencies
- tests/test_embedder.py - embedder test

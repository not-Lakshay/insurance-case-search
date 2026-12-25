"""Find past cases similar to a description: keyword and meaning search pick 10, a reranker picks the best."""
import base64
import os
import re
import sqlite3
import time
from functools import cache, lru_cache
from pathlib import Path

import numpy as np

DATA = Path(__file__).parent / "data"
DB = DATA / "cases.db"
VECTORS = DATA / "vectors.npy"
MODEL = "BAAI/bge-small-en-v1.5"
RERANKER = "Xenova/ms-marco-MiniLM-L-6-v2"
# Reranker scores run from about -11 (unrelated) to +6. In everyday_questions.csv the worst real question scored -9.2.
# Set low on purpose: hiding a real person's cases is worse than showing a silly match.
MIN_SCORE = -10
# None uses every core. A free host with a fraction of one core needs 1.
THREADS = int(os.environ.get("MODEL_THREADS", 0)) or None


@cache
def model():
    from fastembed import TextEmbedding

    return TextEmbedding(MODEL, cache_dir=str(DATA / "models"), threads=THREADS)


@cache
def reranker():
    from fastembed.rerank.cross_encoder import TextCrossEncoder

    return TextCrossEncoder(RERANKER, cache_dir=str(DATA / "models"), threads=THREADS)


@cache
def vectors():
    return np.load(VECTORS)


def embed(texts, progress=False):
    """One unit-length vector per text, so a dot product is the cosine similarity."""
    out, start = [], time.time()
    # Similar lengths together: every text in a batch is padded to the longest one.
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    for v in model().embed([texts[i] for i in order], batch_size=64):
        out.append(v)
        if progress and len(out) % 4096 == 0:
            print(f"{len(out)}/{len(texts)} embedded, {time.time() - start:.0f}s", flush=True)
    result = np.empty((len(texts), len(out[0])), dtype=np.float32)
    result[order] = out
    return result


def by_keyword(db, query, n, before_id):
    words = set(re.findall(r"\w+", query.lower()))
    match = " OR ".join(f'"{w}"' for w in words)
    return [i for (i,) in db.execute(
        "SELECT rowid FROM cases_fts WHERE cases_fts MATCH ? AND rowid < ? ORDER BY rank LIMIT ?",
        (match, before_id, n),
    )]


def by_meaning(query_vector, n, before_id):
    scores = vectors()[:before_id] @ query_vector
    return np.argsort(-scores)[:n].tolist()


def fuse(*rankings):
    """Reciprocal rank fusion: a case scores 1/(60+rank) in each list, so agreement wins."""
    scores = {}
    for ranking in rankings:
        for rank, i in enumerate(ranking):
            scores[i] = scores.get(i, 0) + 1 / (60 + rank)
    return sorted(scores, key=scores.get, reverse=True)


def candidates(db, query, query_vector, before_id):
    # Reranking 10 instead of 50 is five times less work and found relevant cases about as often.
    return fuse(by_keyword(db, query, 50, before_id), by_meaning(query_vector, 50, before_id))[:10]


def rerank(db, query, ids):
    """Read the question and each case together, which is slower but sharper. Returns (score, id), best first."""
    marks = ",".join("?" * len(ids))
    texts = db.execute(f"SELECT id, substr(reasoning, 1, 300) FROM cases WHERE id IN ({marks})", ids).fetchall()
    scores = reranker().rerank(query, [text for _, text in texts], batch_size=16)
    return sorted(((float(score), i) for score, (i, _) in zip(scores, texts)), reverse=True)


@cache
def wall():
    """Who won every case, oldest first, as one bit per case, and where each year starts."""
    db = sqlite3.connect(DB)
    try:
        won = [w for (w,) in db.execute("SELECT won FROM cases ORDER BY id")]
        years = db.execute("SELECT year, MIN(id) FROM cases GROUP BY year ORDER BY year").fetchall()
    finally:
        db.close()
    return {"count": len(won), "won": base64.b64encode(np.packbits(won)).decode(), "years": years}


@lru_cache(maxsize=16)  # The AI summary asks for the same search again a moment later.
def search(query, k=5):
    db = sqlite3.connect(DB)
    try:
        ids = candidates(db, query, embed([query])[0], len(vectors()))
        best = [i for score, i in rerank(db, query, ids) if score >= MIN_SCORE][:k]
        db.row_factory = sqlite3.Row
        return [dict(db.execute("SELECT * FROM cases WHERE id = ?", (i,)).fetchone()) for i in best]
    finally:
        db.close()

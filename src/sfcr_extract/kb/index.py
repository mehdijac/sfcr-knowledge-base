"""Hybrid retrieval index: BM25 (lexical) + dense embeddings, fused with RRF.

BM25 is what finds exact terms and figures ("S.25.01", "22 961"); dense
vectors find paraphrases ("exigence de capital" ~ "SCR"). Reciprocal Rank
Fusion combines both rankings without having to calibrate their scores.

Embeddings come from a local Ollama model (bge-m3 by default: multilingual,
strong on French). If Ollama is unreachable, search degrades to BM25 only
instead of failing.
"""

from __future__ import annotations

import logging
import os
import re
import time
import unicodedata
from dataclasses import dataclass

import httpx
import numpy as np

from sfcr_extract.kb import store

logger = logging.getLogger(__name__)

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
EMBED_MODEL = os.environ.get("SFCR_EMBED_MODEL", "bge-m3")
RRF_K = 60

_STOP = {
    "le",
    "la",
    "les",
    "de",
    "des",
    "du",
    "un",
    "une",
    "et",
    "en",
    "à",
    "au",
    "aux",
    "sur",
    "pour",
    "par",
    "dans",
    "est",
    "sont",
    "que",
    "qui",
    "quel",
    "quelle",
    "quels",
    "quelles",
    "ce",
    "cette",
    "ces",
    "son",
    "sa",
    "ses",
    "leur",
    "leurs",
    "avec",
    "plus",
    "ou",
    "il",
    "elle",
    "a",
    "été",
    "être",
    "the",
    "of",
    "and",
    "to",
    "in",
}


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.lower())
    return "".join(c for c in text if not unicodedata.combining(c))


def tokenize(text: str) -> list[str]:
    # Keep numbers with inner spaces together ("22 961" -> "22961") so figures match.
    text = re.sub(r"(?<=\d)[   ](?=\d{3}\b)", "", normalize(text))
    return [t for t in re.findall(r"[a-z0-9][a-z0-9.]*", text) if t not in _STOP and len(t) > 1]


def embed_texts(texts: list[str], model: str = EMBED_MODEL, batch: int = 32) -> np.ndarray:
    vecs = []
    with httpx.Client(timeout=300) as client:
        for i in range(0, len(texts), batch):
            r = client.post(f"{OLLAMA_URL}/api/embed", json={"model": model, "input": texts[i : i + batch]})
            r.raise_for_status()
            vecs.extend(r.json()["embeddings"])
    arr = np.asarray(vecs, dtype=np.float32)
    return arr / np.maximum(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9)


def embedding_text(row) -> str:
    """What gets embedded: the chunk plus its context, so "SCR AXA 2022" can match a bare table."""
    header = f"{row['entity']} - SFCR {row['fiscal_year']}"
    if row["section"]:
        header += f" - {row['section']} {row['section_title'] or ''}"
    return f"{header}\n{row['text']}"


def embed_missing(conn, model: str = EMBED_MODEL) -> int:
    rows = conn.execute(
        "SELECT c.id, c.text, c.section, c.section_title, d.entity, d.fiscal_year "
        "FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE c.embedding IS NULL"
    ).fetchall()
    if not rows:
        return 0
    t0 = time.perf_counter()
    vecs = embed_texts([embedding_text(r) for r in rows], model)
    with store.transaction(conn):
        conn.executemany(
            "UPDATE chunks SET embedding = ? WHERE id = ?", [(v.tobytes(), r["id"]) for v, r in zip(vecs, rows)]
        )
        store.log_run(conn, "embed", None, time.perf_counter() - t0, chunks=len(rows), model=model)
    return len(rows)


@dataclass
class Hit:
    chunk_id: str
    score: float
    bm25_rank: int | None
    dense_rank: int | None


class HybridIndex:
    """In-memory index over all chunks; rebuilt from SQLite on load (a few thousand chunks: instant)."""

    def __init__(self, conn):
        from rank_bm25 import BM25Okapi

        rows = conn.execute(
            "SELECT c.id, c.doc_id, c.text, c.section, c.section_title, c.embedding, d.entity, d.fiscal_year "
            "FROM chunks c JOIN documents d ON d.id = c.doc_id ORDER BY c.rowid"
        ).fetchall()
        self.ids = [r["id"] for r in rows]
        self.doc_ids = np.array([r["doc_id"] for r in rows])
        self.bm25 = BM25Okapi([tokenize(embedding_text(r)) for r in rows]) if rows else None
        dims = {len(r["embedding"]) for r in rows if r["embedding"]}
        self.has_dense = bool(rows) and all(r["embedding"] for r in rows) and len(dims) == 1
        self.matrix = (
            np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]) if self.has_dense else None
        )

    def search(self, query: str, k: int = 8, doc_ids: list[str] | None = None, pool: int = 50) -> list[Hit]:
        if not self.ids:
            return []
        mask = np.isin(self.doc_ids, doc_ids) if doc_ids else np.ones(len(self.ids), dtype=bool)

        bm = np.asarray(self.bm25.get_scores(tokenize(query)))
        bm[~mask] = -np.inf
        bm_order = [i for i in np.argsort(-bm)[:pool] if np.isfinite(bm[i]) and bm[i] > 0]

        dense_order: list[int] = []
        if self.has_dense:
            try:
                q = embed_texts([query])[0]
                sims = self.matrix @ q
                sims[~mask] = -np.inf
                dense_order = [i for i in np.argsort(-sims)[:pool] if np.isfinite(sims[i])]
            except httpx.HTTPError:
                logger.warning("Embedding service unavailable, falling back to BM25 only")

        scores: dict[int, float] = {}
        for rank, i in enumerate(bm_order):
            scores[i] = scores.get(i, 0) + 1 / (RRF_K + rank + 1)
        for rank, i in enumerate(dense_order):
            scores[i] = scores.get(i, 0) + 1 / (RRF_K + rank + 1)

        bm_rank = {i: r for r, i in enumerate(bm_order)}
        dn_rank = {i: r for r, i in enumerate(dense_order)}
        best = sorted(scores, key=scores.get, reverse=True)[:k]
        return [Hit(self.ids[i], scores[i], bm_rank.get(i), dn_rank.get(i)) for i in best]

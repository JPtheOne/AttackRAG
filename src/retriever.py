"""Retrieve citation-ready chunks using dense and lexical search, then rerank."""

import json
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import CrossEncoder
from torch import nn

from .indexer import (
    DATABASE, EMBEDDER, _encode, _identifiers, _id_token, _indexed_ids, _passage, _terms,
)
from .models import INDEX_DIR, Chunk, RetrievedChunk


@lru_cache(maxsize=1)
def _reranker():
    return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


# The snapshot version changes on every committed build.
_dense_cache = (None, None)


def _dense_index(db, version):
    global _dense_cache
    cached_version, dense = _dense_cache
    if version != cached_version:
        blob, = db.execute("SELECT dense FROM snapshot").fetchone()
        dense = faiss.deserialize_index(np.frombuffer(blob, dtype=np.uint8)) if blob else None
        if dense is not None:
            dense.hnsw.efSearch = 96
        _dense_cache = (version, dense)
    return dense


def _shortlist(db, query, terms, identifiers, dense, limit):
    """Fuse the two rank lists, requiring an ID match for ID-specific questions."""
    keywords = " OR ".join(f'"{term}"' for term in terms)
    expression = keywords
    if identifiers:
        required = " OR ".join(_id_token(value) for value in sorted(identifiers))
        expression = f"({required}) AND ({keywords})"

    lexical_ids = [row for row, in db.execute(
        "SELECT rowid FROM lexical WHERE lexical MATCH ? ORDER BY rank, rowid LIMIT ?",
        (expression, limit),
    )]
    if identifiers and not lexical_ids:
        return []

    vector = _encode(["Represent this sentence for searching relevant passages: " + query])
    _, neighbors = dense.search(vector, limit)
    dense_ids = [int(row) for row in neighbors[0] if row >= 0]
    if identifiers:
        # Keep semantic matches outside the BM25 cutoff if they also cite a requested ID.
        allowed = {row for row, in db.execute(
            "SELECT rowid FROM lexical WHERE lexical MATCH ? AND rowid IN "
            "(SELECT value FROM json_each(?))", (required, json.dumps(dense_ids))
        )}
        dense_ids = [row for row in dense_ids if row in allowed]

    fusion = {}
    for ranking in (dense_ids, lexical_ids):
        for rank, row in enumerate(ranking, 1):
            fusion[row] = fusion.get(row, 0.0) + 1 / (60 + rank)
    shortlist = sorted(fusion, key=lambda row: (-fusion[row], row))[:limit]
    # A frequently mentioned ID can occupy the entire fused shortlist.
    if len(identifiers) > 1:
        for value in sorted(identifiers):
            match = db.execute(
                "SELECT rowid FROM lexical WHERE lexical MATCH ? ORDER BY rank, rowid LIMIT 1",
                (f"{_id_token(value)} AND ({keywords})",),
            ).fetchone()
            if match and match[0] not in shortlist:
                shortlist.append(match[0])
    return shortlist


def _top_hits(hits, identifiers, k):
    """Reserve evidence for distinct requested IDs, then fill by relevance."""
    ranked = sorted(hits, key=lambda hit: -hit.score)
    if len(identifiers) < 2 or k == 1 or len(ranked) <= k:
        return ranked[:k]

    missing = identifiers.copy()
    selected = set()
    for hit in ranked:
        covered = missing.intersection(_indexed_ids(_passage(hit.chunk)))
        if covered:
            selected.add(hit.chunk.chunk_id)
            missing.difference_update(covered)
        if not missing or len(selected) == k:
            break
    for hit in ranked:
        if len(selected) == k:
            break
        selected.add(hit.chunk.chunk_id)
    return [hit for hit in ranked if hit.chunk.chunk_id in selected]


def retrieve(query: str, k: int = 5, index_dir: Path = INDEX_DIR) -> list[RetrievedChunk]:
    """Return up to k hits by descending sigmoid cross-encoder relevance (0-1).

    Scores are ranking signals. Calibrate refusal thresholds on held-out queries.
    """
    query = query.strip()
    identifiers = _identifiers(query)
    terms = list(dict.fromkeys(_terms(query)))
    if k <= 0 or not terms:
        return []
    path = (Path(index_dir) / DATABASE).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Build the retrieval index first: {path}")
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.execute("BEGIN")
        if db.execute("PRAGMA user_version").fetchone()[0] != 1:
            raise ValueError("Index format changed. Run build_index again.")
        version, model = db.execute("SELECT version, model FROM snapshot").fetchone()
        if model != EMBEDDER:
            raise ValueError("Embedding model changed. Rebuild the retrieval index.")
        dense = _dense_index(db, version)
        if dense is None:
            return []
        limit = min(dense.ntotal, max(20, 4 * k))
        shortlist = _shortlist(db, query, terms, identifiers, dense, limit)
        if not shortlist:
            return []
        chunks = []
        for row in shortlist:
            payload, = db.execute("SELECT payload FROM chunks WHERE id = ?", (row,)).fetchone()
            chunks.append(Chunk.from_dict(json.loads(payload)))

    pairs = [(query, _passage(chunk)) for chunk in chunks]
    scores = _reranker().predict(pairs, activation_fn=nn.Sigmoid(), show_progress_bar=False)
    hits = [RetrievedChunk(chunk, float(score)) for chunk, score in zip(chunks, scores, strict=True)]
    return _top_hits(hits, identifiers, k)

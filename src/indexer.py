"""Build one transactional SQLite snapshot containing FAISS HNSW, BM25 and citations."""

import json
import re
import sqlite3
from contextlib import closing
from functools import lru_cache
from pathlib import Path
from uuid import uuid4

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from .models import INDEX_DIR, Chunk

EMBEDDER = "BAAI/bge-small-en-v1.5"
DATABASE = "retrieval.sqlite3"
IDENTIFIER = re.compile(r"\b(?:CVE-\d{4}-\d{4,}|T\d{4}(?:\.\d{3})?)\b", re.I)


@lru_cache(maxsize=1)
def _encoder():
    return SentenceTransformer(EMBEDDER)


def _encode(texts):
    vectors = _encoder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.ascontiguousarray(vectors, dtype=np.float32)


def _identifiers(text):
    return {match.group().lower() for match in IDENTIFIER.finditer(text)}


def _id_token(identifier):
    return "id" + identifier.encode().hex()


def _indexed_ids(text):
    """A parent technique query may also retrieve its sub-techniques."""
    identifiers = _identifiers(text)
    return identifiers | {value.split(".")[0] for value in identifiers if "." in value}


def _terms(text):
    """Keep whole identifiers alongside components for ordinary phrase searches."""
    words = re.findall(r"[^\W_]+(?:[-.][^\W_]+)*", text.casefold())
    tokens = []
    for word in words:
        parts = re.split(r"[-.]", word)
        tokens.extend(parts)
        if len(parts) > 1:
            # Encode punctuation so FTS5 treats the complete identifier as one token.
            tokens.append("compound" + word.encode().hex())
    tokens.extend(_id_token(value) for value in sorted(_indexed_ids(text)))
    return tokens


def _passage(chunk):
    labels = [chunk.section]
    if "rule_id" in chunk.metadata:
        labels.append(chunk.metadata["rule_id"])
    for key in ("cve_ids", "technique_ids", "tactics"):
        labels.extend(chunk.metadata.get(key, []))
    return " ".join(labels) + "\n" + chunk.text


def build_index(chunks: list[Chunk], index_dir: Path = INDEX_DIR) -> None:
    """Replace the searchable corpus atomically. An empty build clears old hits."""
    if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
        raise ValueError("Duplicate chunk_id in retrieval corpus")
    dense = None
    for start in range(0, len(chunks), 128):
        vectors = _encode([_passage(c) for c in chunks[start:start + 128]])
        if dense is None:
            dense = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
            dense.hnsw.efConstruction = 128
        dense.add(vectors)

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(index_dir / DATABASE, timeout=60)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        db.execute("CREATE TABLE IF NOT EXISTS snapshot (version TEXT, model TEXT, dense BLOB)")
        db.execute("CREATE TABLE IF NOT EXISTS chunks (id INTEGER PRIMARY KEY, payload TEXT)")
        db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS lexical USING fts5(terms)")
        for table in ("snapshot", "chunks", "lexical"):
            db.execute(f"DELETE FROM {table}")
        blob = faiss.serialize_index(dense).tobytes() if dense is not None else None
        db.execute("INSERT INTO snapshot VALUES (?, ?, ?)", (uuid4().hex, EMBEDDER, blob))
        db.execute("PRAGMA user_version = 1")
        for row, chunk in enumerate(chunks):
            db.execute("INSERT INTO chunks VALUES (?, ?)", (row, json.dumps(chunk.to_dict())))
            terms = " ".join(_terms(_passage(chunk)))
            db.execute("INSERT INTO lexical(rowid, terms) VALUES (?, ?)", (row, terms))

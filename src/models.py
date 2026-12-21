"""Shared data contract between AttackRAG modules.

Every module codes against these types. Any change here must be agreed by the
whole team and reflected in docs/contract.md.

Flow:
    ingest.py  -> list[Chunk] -> chunks.jsonl -> indexer.py
    retriever.py -> list[RetrievedChunk] -> guardrails.py -> Answer -> main.py / evaluate.py
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# Default paths (relative to the repository root)
# ---------------------------------------------------------------------------

RAW_DIR = Path("data/raw")
MANIFEST_PATH = Path("data/manifest.csv")
INDEX_DIR = Path("index")
CHUNKS_PATH = INDEX_DIR / "chunks.jsonl"
BENCHMARK_PATH = Path("benchmark/standard_40.csv")
RESULTS_PATH = Path("benchmark/benchmark_results.csv")

# ---------------------------------------------------------------------------
# Allowed values
# ---------------------------------------------------------------------------

SUPPORTED_FORMATS = ("pdf", "json", "yaml", "md", "html")

# Closed list of optional metadata keys and their types.
# A key is omitted when the value is unknown: never store "" or invent a value.
#   category       attack category from manifest.csv, e.g. "ransomware"
#   year           publication year from manifest.csv, e.g. 2026
#   url            source URL from manifest.csv
#   license        license from manifest.csv, e.g. "CC BY 4.0"
#   page           1-based PDF page number
#   cve_ids        uppercase, e.g. ["CVE-2026-0001"]
#   cvss           CVSS base score 0.0-10.0, only when the chunk is about one CVE
#   tactics        ATT&CK tactic short names, lowercase with hyphens, e.g. ["initial-access"]
#   technique_ids  ATT&CK technique IDs, uppercase, e.g. ["T1059.001"]
#   rule_id        Sigma rule id
METADATA_KEYS: dict[str, type | tuple[type, ...]] = {
    "category": str,
    "year": int,
    "url": str,
    "license": str,
    "page": int,
    "cve_ids": list,
    "cvss": (int, float),
    "tactics": list,
    "technique_ids": list,
    "rule_id": str,
}

_CORE_FIELDS = ("chunk_id", "text", "source", "section", "format")


# ---------------------------------------------------------------------------
# Types
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Chunk:
    """A piece of a source document. Produced by ingest.py, consumed by indexer.py.

    source, section and format are required fields so that every citation can
    always point to a file and a location inside it.
    """

    chunk_id: str        # unique across the corpus and stable between builds, e.g. "cisa_kev_json_0007"
    text: str            # the text that is embedded and indexed
    source: str          # file name exactly as listed in data/manifest.csv
    section: str         # location inside the file: heading path, "page 3", rule title, CVE id...
    format: str          # one of SUPPORTED_FORMATS
    metadata: dict[str, Any] = field(default_factory=dict, hash=False)

    def __post_init__(self) -> None:
        for name in ("chunk_id", "text", "source", "section"):
            if not getattr(self, name).strip():
                raise ValueError(f"Chunk.{name} must not be empty")
        if self.format not in SUPPORTED_FORMATS:
            raise ValueError(f"Unsupported format {self.format!r} in {self.chunk_id}")
        for key, value in self.metadata.items():
            expected = METADATA_KEYS.get(key)
            if expected is None:
                raise ValueError(f"Unknown metadata key {key!r} in {self.chunk_id}")
            if not isinstance(value, expected) or isinstance(value, bool):
                raise TypeError(f"metadata[{key!r}] has wrong type in {self.chunk_id}")

    def to_dict(self) -> dict[str, Any]:
        """Flat dict: core fields plus metadata keys at the same level."""
        return {**{name: getattr(self, name) for name in _CORE_FIELDS}, **self.metadata}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Chunk:
        """Inverse of to_dict()."""
        core = {name: data[name] for name in _CORE_FIELDS}
        metadata = {k: v for k, v in data.items() if k not in _CORE_FIELDS}
        return cls(**core, metadata=metadata)


@dataclass(frozen=True)
class RetrievedChunk:
    """A chunk returned by retriever.retrieve(), with its relevance score."""

    chunk: Chunk
    score: float         # higher is more relevant; scale defined in docs/contract.md (TBD Member 2)


@dataclass(frozen=True)
class Answer:
    """Final answer produced by guardrails.answer(), shown by main.py and scored by evaluate.py."""

    text: str                                   # answer text with inline citations, or the refusal message
    refused: bool                               # True when the evidence was not enough to answer
    chunk_ids: list[str] = field(default_factory=list, hash=False)  # chunks cited in the answer


# ---------------------------------------------------------------------------
# chunks.jsonl: the hand-off file between ingest.py and indexer.py
# ---------------------------------------------------------------------------

def save_chunks(chunks: Iterable[Chunk], path: Path = CHUNKS_PATH) -> None:
    """Write one JSON object per line, as given by Chunk.to_dict()."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk.to_dict(), ensure_ascii=False) + "\n")


def load_chunks(path: Path = CHUNKS_PATH) -> list[Chunk]:
    """Read a file written by save_chunks()."""
    with path.open(encoding="utf-8") as handle:
        return [Chunk.from_dict(json.loads(line)) for line in handle if line.strip()]

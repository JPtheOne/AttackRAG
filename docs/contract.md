# Data contract between modules

Version: 0.1 (proposal by Member 1). Any change needs the agreement of the whole team and must be applied to both this file and `src/models.py`.

Items marked **TBD** are open and owned by the member named next to them.

## Pipeline

```
data/raw + data/manifest.csv
        │  ingest.ingest_corpus()                         Member 1
        ▼
list[Chunk] ──► models.save_chunks() ──► index/chunks.jsonl
                                               │  models.load_chunks()
                                               ▼
                                   indexer.build_index()  Member 2 ──► index/
query ──► retriever.retrieve()                            Member 2
        ▼
list[RetrievedChunk] ──► guardrails.answer()              Member 3
        ▼
Answer ──► main.py (ask)  /  evaluate.run_benchmark()     Member 4
```

## Types (`src/models.py`)

### `Chunk` (produced by ingest, consumed by indexer and retriever)

| Field | Type | Required | Description |
|---|---|---|---|
| `chunk_id` | `str` | yes | Unique across the corpus and stable between builds (the benchmark reports `retrieved_chunk_ids`). |
| `text` | `str` | yes | Text that is embedded and indexed. |
| `source` | `str` | yes | File name exactly as listed in `data/manifest.csv`. |
| `section` | `str` | yes | Location inside the file: heading path (`"Ransomware > Initial access"`), `"page 3"`, Sigma rule title, CVE ID. |
| `format` | `str` | yes | One of `pdf`, `json`, `yaml`, `md`, `html`. |
| `metadata` | `dict[str, Any]` | no | Optional keys from the closed list below. |

`source` and `section` are required fields so that every citation can point to a file and a location inside it.

### Metadata keys (closed list)

A key is **omitted** when its value is unknown. Never store `""` or invent a value. `Chunk` raises an error on unknown keys or wrong types.

| Key | Type | Origin | Example |
|---|---|---|---|
| `category` | `str` | manifest | `"ransomware"` |
| `year` | `int` | manifest | `2026` |
| `url` | `str` | manifest | `"https://www.cisa.gov/..."` |
| `license` | `str` | manifest | `"CC BY 4.0"` |
| `page` | `int` | PDF | `3` (1-based) |
| `cve_ids` | `list[str]` | text, KEV, NVD | `["CVE-2026-0001"]` (uppercase) |
| `cvss` | `float` | NVD | `9.8` (only when the chunk is about one CVE) |
| `tactics` | `list[str]` | STIX, Sigma | `["initial-access"]` (ATT&CK short name, lowercase, hyphens) |
| `technique_ids` | `list[str]` | STIX, Sigma, text | `["T1059.001"]` (uppercase) |
| `rule_id` | `str` | Sigma | `"5b4f6a2e-..."` |

### `RetrievedChunk` (produced by retriever, consumed by guardrails and evaluate)

| Field | Type | Description |
|---|---|---|
| `chunk` | `Chunk` | The retrieved chunk. |
| `score` | `float` | Higher is more relevant. **TBD Member 2:** which score is returned (RRF, reranker, normalized 0–1)? Member 3 needs it for the refusal threshold. |

### `Answer` (produced by guardrails, consumed by main and evaluate)

| Field | Type | Description |
|---|---|---|
| `text` | `str` | Answer with inline citations, or the refusal message. |
| `refused` | `bool` | `True` when the evidence was not enough to answer. |
| `chunk_ids` | `list[str]` | Chunks cited in the answer. |

## Public functions

| Module | Function | Input | Output | Owner |
|---|---|---|---|---|
| `models.py` | `save_chunks(chunks, path=CHUNKS_PATH)` | `Iterable[Chunk]`, `Path` | `None` (writes JSONL) | Member 1 |
| `models.py` | `load_chunks(path=CHUNKS_PATH)` | `Path` | `list[Chunk]` | Member 1 |
| `ingest.py` | `ingest_corpus(raw_dir=RAW_DIR, manifest_path=MANIFEST_PATH)` | `Path`, `Path` | `list[Chunk]` | Member 1 |
| `indexer.py` | `build_index(chunks, index_dir=INDEX_DIR)` | `list[Chunk]`, `Path` | `None` (writes indexes) | Member 2 |
| `retriever.py` | `retrieve(query, k=5, index_dir=INDEX_DIR)` | `str`, `int`, `Path` | `list[RetrievedChunk]` | Member 2 |
| `guardrails.py` | `is_refusal_needed(hits)` | `list[RetrievedChunk]` | `bool` | Member 3 |
| `guardrails.py` | `build_prompt(query, hits)` | `str`, `list[RetrievedChunk]` | `str` | Member 3 |
| `guardrails.py` | `answer(query, hits)` | `str`, `list[RetrievedChunk]` | `Answer` | Member 3 |
| `evaluate.py` | `run_benchmark(questions_csv=BENCHMARK_PATH, out_csv=RESULTS_PATH)` | `Path`, `Path` | `None` (writes results) | Member 4 |
| `main.py` | `build`, `ask "<question>" [-k K]`, `evaluate` | CLI | exit code `0` / `1` | Member 4 |

The default paths (`RAW_DIR`, `MANIFEST_PATH`, `INDEX_DIR`, `CHUNKS_PATH`, `BENCHMARK_PATH`, `RESULTS_PATH`) are defined once in `src/models.py`.

## Rules

- `chunk_id` is unique across the corpus and does not change if the corpus is rebuilt without changes.
- Use `chunk_id` as the key in dicts and sets, not the `Chunk` object.
- `retrieve` returns at most `k` results, sorted from highest to lowest `score`.
- No module shows an LLM answer without going through `guardrails.py`.
- Optional metadata is omitted rather than invented.
- Until the real corpus is ready, use `tests/fixtures/sample_chunks.jsonl` (`load_chunks(Path("tests/fixtures/sample_chunks.jsonl"))`). It is synthetic data for development only.

## Open questions

- **TBD Member 2:** scale of `RetrievedChunk.score`.
- **TBD Member 3:** citation format in `Answer.text` (proposal: `[source, section]`).
- **TBD Members 3 and 4:** where the LLM client lives (proposal: `call_llm(prompt) -> str` in `guardrails.py`, also used by `evaluate.py` for the Base LLM answers) and which local model is the demo fallback.

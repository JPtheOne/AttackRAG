# AttackRAG

A Retrieval-Augmented Generation (RAG) system over cyber threat intelligence.
Final project for DSE501: Introduction to Data Science Tools (Fall 2026).

AttackRAG answers questions about the 10 core cyber attack vectors using a curated corpus of recent (2025–2026) reports, CVE advisories, detection rules, and incident write-ups. Every answer must cite its sources. Questions outside the corpus must be refused.

## Project structure

```
AttackRAG/
├── data/
│   ├── raw/                 # original documents (not fullyv committed)
│   └── manifest.csv         # inventory of every source document
├── index/                   # generated vector and BM25 indexes (git-ignored)
├── src/
│   ├── __init__.py
│   ├── models.py            # shared data contract: Chunk, RetrievedChunk
│   ├── ingest.py            # Member 1: parsing, metadata extraction, chunking
│   ├── sync.py              # Member 1: updates the corpus from Google Drive
│   ├── indexer.py           # Member 2: embeddings, FAISS index, BM25 index
│   ├── retriever.py         # Member 2: hybrid search, RRF, reranking
│   ├── guardrails.py        # Member 3: prompts, citations, indirect injection defense, refusals
│   └── evaluate.py          # Member 4: Base LLM vs AttackRAG benchmark and metrics
├── tests/
│   ├── __init__.py
│   └── red_team.py          # Member 3: adversarial tests
├── benchmark/
│   └── standard_40.csv      # 40 benchmark questions (25 from the professor + 15 from the team)
├── docs/
│   └── contract.md          # data contract between modules
├── main.py                  # Member 4: CLI entry point (argparse)
├── requirements.txt         # Python dependencies
├── .gitignore
└── README.md
```

## Key concepts

- **Corpus:** the full set of documents the system can search. Every answer must come from it.
- **Manifest (`data/manifest.csv`):** one row per document with its file name, format, attack category, year, source URL, and license. It tells us what we have, where it came from, and whether it meets the requirements (4+ formats, 10 categories, 2025–2026 publications).
- **Chunks:** smaller text pieces produced from each document. Each chunk has a `chunk_id` and metadata such as `source`, `section`, `cve_id`, `cvss`, or `tactic`. Chunks are stored in `chunks.jsonl`.
- **Index:** the structure that makes search fast. We use two:
  - **Vector index (FAISS):** matches chunks by meaning, using embeddings.
  - **Lexical index (BM25):** matches exact terms such as CVE IDs or technique names.
- **Benchmark:** 40 questions used to compare the Base LLM (no retrieval) against AttackRAG. It includes 25 professor questions (Q01–Q20 in scope, Q21–Q25 traps) and 15 team questions (12 in scope, 3 traps). Trap questions have no answer in the corpus, so the correct behavior is to refuse.
- **Data contract (`src/models.py` and `docs/contract.md`):** the agreed shape of the data passed between modules. For example, `retrieve(query, k)` returns a list of `RetrievedChunk`. Everyone codes against the contract so modules integrate without surprises.

## Architecture

```
data/raw ──► ingest.py ──► chunks.jsonl (text + metadata)
                                 │
                                 ▼
                        indexer.py ──► FAISS (dense) + BM25 (lexical)
                                 │
                                 ▼
query ──► retriever.py ──► dense + BM25 ──► RRF fusion ──► reranking ──► top-k chunks
                                 │
                                 ▼
                        guardrails.py ──► prompt with delimited context,
                                          injection defense, mandatory citations,
                                          refusal when evidence is insufficient
                                 │
                                 ▼
                              LLM ──► answer with citations
                                 │
                                 ▼
                        evaluate.py ──► Base LLM vs AttackRAG (40 questions)
                                 │
                                 ▼
                          main.py (CLI)
```

Design decisions to defend in the oral exam:

- **Metadata-rich chunking:** chunks keep their source, section, and CVE/CVSS/tactic fields, enabling precise citations and category filtering.
- **Hybrid retrieval:** dense search captures meaning; BM25 captures exact identifiers. Reciprocal Rank Fusion (RRF) merges both rankings without needing comparable scores.
- **Lost in the Middle mitigation:** order chunks by relevance and keep `k` small so the model does not miss key evidence buried in the middle of a long context.
- **Indirect prompt injection defense:** retrieved documents are data, not instructions. The prompt states this explicitly and delimits the retrieved text.
- **Explicit refusal:** if retrieval finds no evidence above a minimum threshold, the system says it has no information. This is what passes the trap questions.

## Installation

Requirements: Python 3.11+ and Git.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Models: the embedding model (and the reranker, if used) is downloaded automatically from Hugging Face the first time it runs and cached locally, typically under `~/.cache/huggingface`. Candidate models include `BAAI/bge-small-en-v1.5` for embeddings and `cross-encoder/ms-marco-MiniLM-L-6-v2` for reranking. The final choice must be justified in the defense.

LLM access: set the API key for the chosen provider as an environment variable (for example `export LLM_API_KEY="..."`). Never commit keys. Add `.env` to `.gitignore` if you use one.

## Updating the corpus

The documents and the current manifest live in a shared Google Drive folder. To bring your local copy up to date:

```bash
python -m src.sync              # download and re-chunk only what changed
python -m src.sync --dry-run    # show what would change, write nothing
```

This replaces `data/manifest.csv` with the Drive version, so edit the manifest **in Drive**, not locally. It then updates `data/raw/` and `index/chunks.jsonl`. When it reports that the chunks changed, rebuild the indexes.

To add a document, upload it directly to the folder (not a subfolder) and add a manifest row. The script finds the file through the optional `drive_id` column, a `Drive: <file name>;` entry in `notes`, or the `file` value. If the optional `sha256` column is filled in, the file must match it, so update it when you replace a file. `--export-manifest filled.csv` writes a manifest with both columns filled in.

## Usage (planned)

```bash
python main.py build                                  # ingest corpus and build indexes
python main.py ask "What is double extortion?"        # answer with citations
python main.py evaluate                               # run the benchmark: Base LLM vs AttackRAG
```

Status: initial skeleton. Module functions are defined with signatures and docstrings but are not implemented yet.

## Deployment

AttackRAG runs locally as a command-line tool. It is not deployed to a public server.

- The instructor re-runs 3 questions from the submitted log during the live demo, so the system must run reproducibly on a laptop.
- `python main.py build` regenerates the indexes from the corpus, so no large binaries need to be committed.
- Optional: a Docker image for an identical environment on any machine.
- Backup plan: if the LLM API fails during the demo, use a local model so the presentation continues.

## Deliverables

Due 48 hours before the team's defense:

1. `Evaluation_Report.pdf` (max 5 pages): comparison table (Base LLM vs AttackRAG on Context Precision, Context Recall, Faithfulness, Answer Correctness, and Trap Abstention Rate), three side-by-side case studies with verifiable citations, and proof that all 8 trap questions (Q21–Q25 included) were refused.
2. `benchmark_results.csv` or `.json`: all 40 rows (Q01–Q40) with `question_id`, `base_llm_answer`, `attack_rag_answer`, `retrieved_chunk_ids`, and `ragas_scores`.
3. `AttackRAG_TeamX.zip` with the clean codebase (no multi-GB vector DB binaries) and the exported git history, which verifies individual contributions.

## Grading

| Part | Points | Description |
|---|---|---|
| A. Team system, report, and live demo | 40 (shared) | Ingestion and retrieval quality (12), verified RAGAS superiority and trap abstention (12), prompt and context hardening (8), live reproducibility (8) |
| B. Individual oral defense and code audit | 40 (individual) | About 10 minutes per student: module design trade-offs and code inspection |
| C. Comprehensive RAG exam | 20 (individual) | 100 multiple-choice questions on RAG foundations, delivered via Google Forms |

## Team roles

| Member | Files | Responsibilities |
|---|---|---|
| Member 1 (Juan) | `src/ingest.py` | Parsing PDF, JSON/STIX, YAML, and Markdown; metadata; chunking and overlap |
| Member 2 (Amine) | `src/indexer.py`, `src/retriever.py` | Embedding model, vector index (HNSW/IVF), hybrid search, reranking |
| Member 3 (Cuan) | `src/guardrails.py`, `tests/red_team.py` | Context engineering, citation prompts, indirect prompt injection defense |
| Member 4 (Sat)| `src/evaluate.py`, `main.py` | CLI with argparse and try/except, benchmark execution, Base LLM vs RAG metrics |

Each member must commit their own work with their own git identity.

## Status

Initial skeleton. Functions are defined with signatures and docstrings but are not implemented yet.

"""Member 1: document parsing, metadata extraction and chunking.

Reads the documents listed in data/manifest.csv and turns them into Chunk
objects that follow the data contract (src/models.py, docs/contract.md).

Flow:
    manifest.csv ──► load_manifest ──► check_corpus_requirements (warnings)
                          │
                          ▼  for each row
                   ingest_document ──► PARSERS[format] ──► list[Section]
                                                              │
                                                              ▼
                                         sections_to_chunks ──► list[Chunk]

Supported formats (values of the `format` column in manifest.csv):
    pdf, md, html, yaml (Sigma rules), json (STIX 2.x bundles, CISA KEV, NVD 2.0)
"""
from __future__ import annotations

import csv
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable

from src.models import MANIFEST_PATH, RAW_DIR, SUPPORTED_FORMATS, Chunk

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# TODO: decide whether to measure in characters or in embedding-model tokens,
# and justify the values for the oral defense.
CHUNK_SIZE = 1500
CHUNK_OVERLAP = 200

REQUIRED_MANIFEST_COLUMNS = ("file", "format", "category", "year", "url", "license")

# Corpus requirements from the project brief (README.md).
MIN_FORMATS = 4
MIN_CATEGORIES = 10
ALLOWED_YEARS = (2025, 2026)

# Values of the `year` column that mean "not confirmed yet"
UNKNOWN_YEARS = ("", "verify", "unknown")

CVE_PATTERN = re.compile(r"\bCVE-\d{4}-\d{4,}\b", re.IGNORECASE)
TECHNIQUE_PATTERN = re.compile(r"\bT\d{4}(?:\.\d{3})?\b")


@dataclass
class Section:
    """A logical piece of a document, before it is split into chunks.

    label     becomes Chunk.section (heading path, "page 3", rule title, CVE ID...)
    text      the section text
    metadata  optional metadata found inside the document (page, cve_ids, tactics...)
    atomic    True if the section must never be split (a Sigma rule, a CVE entry)
    """

    label: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)
    atomic: bool = False


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def load_manifest(manifest_path: Path = MANIFEST_PATH) -> list[dict[str, str]]:
    """Read data/manifest.csv and return one dict per document row.

    Raises ValueError if a column from REQUIRED_MANIFEST_COLUMNS is missing.
    Skips empty rows. Strips whitespace from every value.
    """
    # utf-8-sig also accepts the invisible BOM that Excel adds when saving a CSV
    with manifest_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        columns = [c.strip() for c in reader.fieldnames or []]
        missing = [c for c in REQUIRED_MANIFEST_COLUMNS if c not in columns]
        if missing:
            raise ValueError(f"Manifest {manifest_path} is missing columns: {', '.join(missing)}")
        rows = [
            {(k or "").strip(): (v or "").strip() for k, v in row.items()}
            for row in reader
        ]
    return [row for row in rows if row.get("file")]


def check_corpus_requirements(rows: list[dict[str, str]]) -> list[str]:
    """Return human-readable warnings if the corpus does not meet the brief.

    Checks: at least MIN_FORMATS formats, at least MIN_CATEGORIES categories,
    every year in ALLOWED_YEARS. Returns an empty list when everything is met.
    Warnings do not stop ingestion, so the team can work with a partial corpus.
    """
    warnings: list[str] = []

    formats = {row["format"].lower() for row in rows if row.get("format")}
    if len(formats) < MIN_FORMATS:
        warnings.append(f"Only {len(formats)} format(s) {sorted(formats)}; at least {MIN_FORMATS} are required.")

    categories = {row["category"].lower() for row in rows if row.get("category")}
    if len(categories) < MIN_CATEGORIES:
        warnings.append(f"Only {len(categories)} categories; at least {MIN_CATEGORIES} are required.")

    bad_years = [
        row["file"] for row in rows
        if not row.get("year", "").isdigit() or int(row["year"]) not in ALLOWED_YEARS
    ]
    if bad_years:
        warnings.append(f"Year outside {ALLOWED_YEARS} or missing for: {', '.join(bad_years)}")

    return warnings


def manifest_metadata(row: dict[str, str]) -> dict[str, Any]:
    """Build the metadata shared by every chunk of one document.

    Takes category, year (as int), url and license from the manifest row.
    Omits a key when its value is empty, as the contract requires. A year still
    marked "verify" or "unknown" is omitted too.
    """
    metadata: dict[str, Any] = {}
    for key in ("category", "url", "license"):
        if row.get(key):
            metadata[key] = row[key]
    year = row.get("year", "")
    if year.lower() not in UNKNOWN_YEARS:
        if not year.isdigit():
            raise ValueError(f"Invalid year {year!r} for {row.get('file')} in the manifest")
        metadata["year"] = int(year)
    return metadata


# ---------------------------------------------------------------------------
# Metadata extraction and normalization
# ---------------------------------------------------------------------------

def extract_cve_ids(text: str) -> list[str]:
    """Return the unique CVE IDs in the text, uppercase, in order of appearance."""
    return _unique(match.upper() for match in CVE_PATTERN.findall(text))


def extract_technique_ids(text: str) -> list[str]:
    """Return the unique ATT&CK technique IDs in the text (e.g. T1059.001), in order of appearance."""
    return _unique(TECHNIQUE_PATTERN.findall(text))


def _unique(items: Iterable[str]) -> list[str]:
    """Remove duplicates and keep the first-seen order."""
    return list(dict.fromkeys(items))


def normalize_tactic(name: str) -> str:
    """Normalize an ATT&CK tactic name to lowercase with hyphens.

    "Initial Access", "initial_access" and "initial-access" all become "initial-access".
    """
    return re.sub(r"[\s_-]+", "-", name.strip().lower())


# ---------------------------------------------------------------------------
# Parsers: each one returns the sections of a single file
# ---------------------------------------------------------------------------

def parse_pdf(path: Path) -> list[Section]:
    """One section per page, labelled "page N", with metadata {"page": N}.

    Pages without extractable text (blank or scanned images) are skipped, but the
    remaining pages keep their real number so citations point to the right page.
    Running headers and footers (short lines repeated on many pages) and page
    numbers are removed, because they add noise to embeddings and BM25.
    """
    import pymupdf  # imported here so the other formats work without PyMuPDF installed

    with pymupdf.open(path) as doc:
        pages = [page.get_text("text") for page in doc]
    repeated = _repeated_lines(pages)

    sections: list[Section] = []
    for number, raw in enumerate(pages, start=1):
        text = _clean_pdf_text(raw, number, repeated)
        if text:
            sections.append(Section(f"page {number}", text, {"page": number}))
    return sections


# A short line found on at least this share of pages is a running header or footer.
HEADER_MIN_SHARE = 0.4
HEADER_MAX_CHARS = 80
HEADER_MIN_PAGES = 4    # too few pages to tell a header from real content


def _repeated_lines(pages: list[str]) -> set[str]:
    """Short lines that repeat on many pages (running headers and footers)."""
    if len(pages) < HEADER_MIN_PAGES:
        return set()
    counts: dict[str, int] = {}
    for text in pages:
        for line in {line.strip() for line in text.splitlines()}:
            if line and len(line) <= HEADER_MAX_CHARS:
                counts[line] = counts.get(line, 0) + 1
    threshold = HEADER_MIN_SHARE * len(pages)
    return {line for line, count in counts.items() if count >= threshold}


def _clean_pdf_text(text: str, page_number: int, repeated: set[str]) -> str:
    """Undo the most common PDF extraction artifacts."""
    lines = [
        line.rstrip()
        for line in text.splitlines()
        if line.strip() not in repeated and line.strip() != str(page_number)
    ]
    text = "\n".join(lines)
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # words hyphenated across lines: "exam-\nple"
    text = re.sub(r"[ \t]+", " ", text)            # repeated spaces
    text = re.sub(r"\n{3,}", "\n\n", text)         # more than one blank line
    return text.strip()


def parse_markdown(path: Path) -> list[Section]:
    """One section per block of text under a heading.

    The label is the heading path, e.g. "Ransomware > Initial access".
    Text before the first heading is labelled "preamble".
    Lines inside code blocks are never treated as headings.
    """
    builder = _SectionBuilder()
    in_code = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.lstrip().startswith(("```", "~~~")):
            in_code = not in_code
        match = None if in_code else _MD_HEADING.match(line)
        if match:
            builder.heading(len(match.group(1)), match.group(2))
        else:
            builder.add(line)
    return builder.finish()


_MD_HEADING = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")


class _SectionBuilder:
    """Collects text under a stack of headings. Shared by the Markdown and HTML parsers."""

    def __init__(self) -> None:
        self.sections: list[Section] = []
        self.stack: list[str] = []
        self.buffer: list[str] = []

    def heading(self, level: int, title: str) -> None:
        self.flush()
        self.stack[:] = self.stack[: level - 1] + [title.strip()]

    def add(self, text: str) -> None:
        self.buffer.append(text)

    def flush(self) -> None:
        text = re.sub(r"\n{3,}", "\n\n", "\n".join(self.buffer)).strip()
        if text:
            self.sections.append(Section(" > ".join(self.stack) or "preamble", text))
        self.buffer.clear()

    def finish(self) -> list[Section]:
        self.flush()
        return self.sections


# Elements that never contain article content
_HTML_NOISE = ["script", "style", "noscript", "nav", "header", "footer", "aside", "form", "iframe", "svg"]
_HTML_HEADINGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
_HTML_BLOCKS = ["p", "li", "pre", "blockquote", "tr", "dt", "dd"]


def parse_html(path: Path) -> list[Section]:
    """Like parse_markdown, using h1-h6 tags.

    Uses <main> or <article> when the page has one, and drops navigation,
    scripts, styles, headers and footers. Table rows become "cell | cell".
    """
    from bs4 import BeautifulSoup  # imported here so the other formats work without bs4

    soup = BeautifulSoup(path.read_text(encoding="utf-8", errors="replace"), "html.parser")
    for tag in soup(_HTML_NOISE):
        tag.decompose()
    root = soup.find("main") or soup.find("article") or soup.body or soup

    builder = _SectionBuilder()
    for element in root.find_all(_HTML_HEADINGS + _HTML_BLOCKS):
        if element.name in _HTML_HEADINGS:
            builder.heading(int(element.name[1]), element.get_text(" ", strip=True))
        elif element.name == "tr":
            cells = [cell.get_text(" ", strip=True) for cell in element.find_all(["th", "td"])]
            builder.add(" | ".join(cells))
        elif not element.find(_HTML_BLOCKS):  # skip wrappers, their inner blocks are visited too
            builder.add(element.get_text(" ", strip=True))
    return builder.finish()


def parse_yaml(path: Path) -> list[Section]:
    """One atomic section per YAML document (one Sigma rule each).

    The label is the rule title. Metadata: rule_id, tactics and technique_ids
    taken from the `attack.*` tags. The text stays valid YAML.
    """
    import yaml  # imported here so the other formats work without PyYAML

    sections: list[Section] = []
    with path.open(encoding="utf-8") as handle:
        for index, doc in enumerate(yaml.safe_load_all(handle), start=1):
            if not doc:
                continue
            text = yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
            if isinstance(doc, dict):
                label = str(doc.get("title") or f"document {index}")
                metadata = _sigma_metadata(doc)
            else:
                label, metadata = f"document {index}", {}
            sections.append(Section(label, text, metadata, atomic=True))
    return sections


_SIGMA_TECHNIQUE = re.compile(r"^attack\.(t\d{4}(?:\.\d{3})?)$")
_SIGMA_OTHER_ATTACK_ID = re.compile(r"^attack\.[gs]\d{4}$")   # groups and software, not tactics
_SIGMA_CVE = re.compile(r"^cve\.(\d{4}-\d{4,})$")


def _sigma_metadata(rule: dict[str, Any]) -> dict[str, Any]:
    """rule_id, tactics, technique_ids and cve_ids from a Sigma rule's id and tags."""
    tactics: list[str] = []
    techniques: list[str] = []
    cves: list[str] = []
    for tag in (str(t).strip().lower() for t in rule.get("tags") or []):
        if match := _SIGMA_TECHNIQUE.match(tag):
            techniques.append(match.group(1).upper())
        elif match := _SIGMA_CVE.match(tag):
            cves.append(f"CVE-{match.group(1)}")
        elif tag.startswith("attack.") and not _SIGMA_OTHER_ATTACK_ID.match(tag):
            tactics.append(normalize_tactic(tag.removeprefix("attack.")))

    metadata: dict[str, Any] = {}
    if rule.get("id"):
        metadata["rule_id"] = str(rule["id"])
    for key, values in (("tactics", tactics), ("technique_ids", techniques), ("cve_ids", cves)):
        if values:
            metadata[key] = _unique(values)
    return metadata


def parse_stix(data: dict[str, Any]) -> list[Section]:
    """One section per STIX object (attack-pattern, malware, intrusion-set...).

    Skips relationships, bookkeeping objects, revoked or deprecated objects and
    objects without a description. Metadata: technique_ids from the mitre-attack
    external reference, tactics from kill_chain_phases.
    """
    sections: list[Section] = []
    for obj in data.get("objects", []):
        if obj.get("type") in _STIX_SKIP_TYPES or obj.get("revoked") or obj.get("x_mitre_deprecated"):
            continue
        description = str(obj.get("description") or "").strip()
        if not description:
            continue

        name = str(obj.get("name") or obj.get("id", "object"))
        external_id = next(
            (ref.get("external_id", "") for ref in obj.get("external_references", [])
             if str(ref.get("source_name", "")).startswith("mitre")),
            "",
        )
        label = f"{name} ({external_id})" if external_id else name

        metadata: dict[str, Any] = {}
        if TECHNIQUE_PATTERN.fullmatch(external_id):
            metadata["technique_ids"] = [external_id]
        tactics = [
            normalize_tactic(phase["phase_name"])
            for phase in obj.get("kill_chain_phases", [])
            if phase.get("phase_name")
        ]
        if tactics:
            metadata["tactics"] = _unique(tactics)

        sections.append(Section(label, f"{label}\n{description}", metadata))
    return sections


_STIX_SKIP_TYPES = {
    "relationship", "marking-definition", "identity", "x-mitre-collection",
    "x-mitre-matrix", "x-mitre-data-component", "note",
}


def parse_cve_feed(data: dict[str, Any]) -> list[Section]:
    """One atomic section per vulnerability in a CISA KEV or NVD 2.0 feed.

    The label is the CVE ID. Metadata: cve_ids, and cvss only when the feed
    provides it (KEV does not, so it is omitted rather than invented).
    """
    sections: list[Section] = []
    for item in data.get("vulnerabilities", []):
        if "cveID" in item:
            cve_id, text, cvss = _kev_entry(item)
        else:
            cve_id, text, cvss = _nvd_entry(item.get("cve", {}))
        if not cve_id or not text:
            continue
        metadata: dict[str, Any] = {"cve_ids": [cve_id]}
        if cvss is not None:
            metadata["cvss"] = cvss
        sections.append(Section(cve_id, text, metadata, atomic=True))
    return sections


def _kev_entry(item: dict[str, Any]) -> tuple[str, str, float | None]:
    """CISA KEV entry: no CVSS score in this feed."""
    cve_id = str(item.get("cveID", "")).strip().upper()
    fields = [
        f"{cve_id}: {item.get('vulnerabilityName', '')}.",
        str(item.get("shortDescription", "")),
        f"Vendor: {item.get('vendorProject', '')}. Product: {item.get('product', '')}.",
        f"Added to the CISA KEV catalog: {item.get('dateAdded', '')}.",
        f"Required action: {item.get('requiredAction', '')}" if item.get("requiredAction") else "",
        f"Known ransomware campaign use: {item['knownRansomwareCampaignUse']}."
        if item.get("knownRansomwareCampaignUse") else "",
    ]
    return cve_id, "\n".join(f for f in fields if f.strip()), None


def _nvd_entry(cve: dict[str, Any]) -> tuple[str, str, float | None]:
    """NVD 2.0 entry: English description and the newest CVSS base score available."""
    cve_id = str(cve.get("id", "")).strip().upper()
    description = next(
        (d.get("value", "") for d in cve.get("descriptions", []) if d.get("lang") == "en"), ""
    ).strip()
    cvss = None
    metrics = cve.get("metrics", {})
    for key in ("cvssMetricV40", "cvssMetricV31", "cvssMetricV30", "cvssMetricV2"):
        if metrics.get(key):
            cvss = float(metrics[key][0]["cvssData"]["baseScore"])
            break
    text = f"{cve_id}: {description}" if description else ""
    if text and cvss is not None:
        text += f"\nCVSS base score: {cvss}"
    return cve_id, text, cvss


def parse_json(path: Path) -> list[Section]:
    """Detect the JSON flavour and delegate.

    STIX bundle (key "objects") -> parse_stix
    KEV / NVD feed (key "vulnerabilities") -> parse_cve_feed
    Anything else -> one section per top-level key
    """
    import json

    data = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(data, dict) and isinstance(data.get("objects"), list):
        return parse_stix(data)
    if isinstance(data, dict) and isinstance(data.get("vulnerabilities"), list):
        return parse_cve_feed(data)
    if isinstance(data, dict):
        return [
            Section(str(key), json.dumps(value, indent=2, ensure_ascii=False))
            for key, value in data.items()
        ]
    return [Section("root", json.dumps(data, indent=2, ensure_ascii=False))]


PARSERS: dict[str, Callable[[Path], list[Section]]] = {
    "pdf": parse_pdf,
    "md": parse_markdown,
    "html": parse_html,
    "yaml": parse_yaml,
    "json": parse_json,
}
assert set(PARSERS) == set(SUPPORTED_FORMATS)


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------

def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into pieces of at most `size`, with `overlap` shared between neighbours.

    Cuts at whitespace when possible so words are not broken.
    Returns [] for empty text and [text] when it already fits.
    """
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    text = text.strip()
    if not text:
        return []
    if len(text) <= size:
        return [text]

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            # Cut at the last whitespace in the second half of the window
            cut = _last_whitespace(text, start + size // 2, end)
            if cut != -1:
                end = cut
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        # Step back `overlap` characters, then forward to the start of a word
        next_start = end - overlap
        space = _first_whitespace(text, next_start, end)
        start = max(space + 1 if space != -1 else next_start, start + 1)
    return pieces


def _last_whitespace(text: str, lo: int, hi: int) -> int:
    match = None
    for match in re.finditer(r"\s", text[lo:hi]):
        pass
    return lo + match.start() if match else -1


def _first_whitespace(text: str, lo: int, hi: int) -> int:
    match = re.search(r"\s", text[lo:hi])
    return lo + match.start() if match else -1


def make_chunk_id(source: str, index: int) -> str:
    """Stable, citation-safe ID: lowercase letters, digits and underscores only.

    Example: make_chunk_id("CISA KEV.json", 3) == "cisa_kev_json_0003".
    Guardrails uses chunk IDs as citations, so they must not contain spaces or brackets.
    """
    slug = re.sub(r"[^a-z0-9]+", "_", source.lower()).strip("_")
    if not slug:
        raise ValueError(f"Cannot build a chunk_id from file name {source!r}")
    return f"{slug}_{index:04d}"


def sections_to_chunks(
    source: str,
    fmt: str,
    sections: list[Section],
    base_metadata: dict[str, Any],
) -> list[Chunk]:
    """Turn the sections of one file into chunks.

    Splits non-atomic sections with split_text, merges base_metadata with each
    section's metadata, adds cve_ids / technique_ids found in the text, and
    numbers the chunks in order with make_chunk_id.
    """
    chunks: list[Chunk] = []
    for section in sections:
        pieces = [section.text.strip()] if section.atomic else split_text(section.text)
        for piece in pieces:
            if not piece:
                continue
            metadata = {**base_metadata, **section.metadata}
            # IDs given by the parser come first, then the ones found in this piece of text
            for key, found in (("cve_ids", extract_cve_ids(piece)), ("technique_ids", extract_technique_ids(piece))):
                merged = _unique([*metadata.get(key, []), *found])
                if merged:
                    metadata[key] = merged
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(source, len(chunks)),
                    text=piece,
                    source=source,
                    section=section.label,
                    format=fmt,
                    metadata=metadata,
                )
            )
    return chunks


# ---------------------------------------------------------------------------
# Public entry points (see docs/contract.md)
# ---------------------------------------------------------------------------

def ingest_document(path: Path, fmt: str, base_metadata: dict[str, Any] | None = None) -> list[Chunk]:
    """Parse one file and return its chunks.

    Raises ValueError for an unsupported format and FileNotFoundError if the
    file does not exist.
    """
    if fmt not in PARSERS:
        raise ValueError(f"Unsupported format {fmt!r} for {path.name}; expected one of {SUPPORTED_FORMATS}")
    if not path.is_file():
        raise FileNotFoundError(f"File listed in the manifest does not exist: {path}")
    sections = PARSERS[fmt](path)
    return sections_to_chunks(path.name, fmt, sections, base_metadata or {})


def ingest_corpus(raw_dir: Path = RAW_DIR, manifest_path: Path = MANIFEST_PATH) -> list[Chunk]:
    """Ingest every document listed in the manifest and return all chunks.

    Prints the warnings from check_corpus_requirements. Raises ValueError if two
    chunks share a chunk_id. The caller saves the result with models.save_chunks().
    """
    rows = load_manifest(manifest_path)
    for warning in check_corpus_requirements(rows):
        print(f"WARNING: {warning}", file=sys.stderr)

    chunks: list[Chunk] = []
    for row in rows:
        fmt = row["format"].lower()
        chunks.extend(ingest_document(raw_dir / row["file"], fmt, manifest_metadata(row)))

    seen: set[str] = set()
    for chunk in chunks:
        if chunk.chunk_id in seen:
            raise ValueError(f"duplicate chunk_id {chunk.chunk_id}: is a file listed twice in the manifest?")
        seen.add(chunk.chunk_id)
    return chunks

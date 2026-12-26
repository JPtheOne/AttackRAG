"""Tests for src/ingest.py (Member 1).

Every test builds its own small input files in a temporary folder (tmp_path),
so the tests do not depend on the real corpus.

Run:  python -m pytest tests/test_ingest.py -v
"""
from __future__ import annotations

import re
from pathlib import Path

import pymupdf
import pytest

from src.ingest import (
    Section,
    check_corpus_requirements,
    extract_cve_ids,
    extract_technique_ids,
    ingest_corpus,
    ingest_document,
    load_manifest,
    make_chunk_id,
    manifest_metadata,
    normalize_tactic,
    parse_html,
    parse_json,
    parse_markdown,
    parse_pdf,
    parse_yaml,
    sections_to_chunks,
    split_text,
)
from src.models import load_chunks, save_chunks

MANIFEST_HEADER = "file,format,category,year,url,license,notes\n"
FIXTURES = Path(__file__).parent / "fixtures"
RAW_FIXTURES = FIXTURES / "raw"


def make_pdf(path: Path, pages: list[str]) -> Path:
    """Create a PDF with one page per string (an empty string gives a blank page)."""
    with pymupdf.open() as doc:
        for text in pages:
            page = doc.new_page()
            if text:
                page.insert_textbox(pymupdf.Rect(72, 72, 540, 770), text)
        doc.save(path)
    return path


# ---------------------------------------------------------------------------
# Chunk IDs
# ---------------------------------------------------------------------------

def test_make_chunk_id_example_from_contract() -> None:
    assert make_chunk_id("CISA KEV.json", 3) == "cisa_kev_json_0003"


def test_make_chunk_id_is_citation_safe() -> None:
    chunk_id = make_chunk_id("Ransomware Report (2026) - Final.pdf", 12)
    assert re.fullmatch(r"[a-z0-9_]+", chunk_id)
    assert chunk_id == "ransomware_report_2026_final_pdf_0012"


def test_make_chunk_id_is_stable() -> None:
    assert make_chunk_id("report.pdf", 7) == make_chunk_id("report.pdf", 7)
    assert len({make_chunk_id("report.pdf", i) for i in range(100)}) == 100


# ---------------------------------------------------------------------------
# split_text
# ---------------------------------------------------------------------------

def test_split_text_empty_and_short() -> None:
    assert split_text("   ") == []
    assert split_text("  short text ") == ["short text"]


def test_split_text_respects_size_and_does_not_break_words() -> None:
    words = [f"word{i}" for i in range(600)]
    pieces = split_text(" ".join(words), size=200, overlap=40)
    assert len(pieces) > 1
    assert all(len(p) <= 200 for p in pieces)
    valid = set(words)
    assert all(w in valid for p in pieces for w in p.split())


def test_split_text_overlaps_and_covers_everything() -> None:
    words = [f"word{i}" for i in range(600)]
    pieces = split_text(" ".join(words), size=200, overlap=40)
    # The end of each piece appears again at the start of the next one
    for current, nxt in zip(pieces, pieces[1:]):
        assert current.split()[-1] in nxt.split()
    # No word is lost
    assert set(words) == {w for p in pieces for w in p.split()}


def test_split_text_rejects_overlap_bigger_than_size() -> None:
    with pytest.raises(ValueError):
        split_text("some text", size=100, overlap=100)


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------

def test_extract_cve_ids_uppercase_unique_in_order() -> None:
    text = "Exploited cve-2026-0001, then CVE-2025-12345 and again CVE-2026-0001."
    assert extract_cve_ids(text) == ["CVE-2026-0001", "CVE-2025-12345"]


def test_extract_technique_ids() -> None:
    text = "Used T1059.001 and T1566; T1059.001 again. Not T12345 nor XT1000."
    assert extract_technique_ids(text) == ["T1059.001", "T1566"]


@pytest.mark.parametrize("name", ["Initial Access", "initial_access", "initial-access", " INITIAL ACCESS "])
def test_normalize_tactic(name: str) -> None:
    assert normalize_tactic(name) == "initial-access"


# ---------------------------------------------------------------------------
# Manifest
# ---------------------------------------------------------------------------

def test_load_manifest_strips_and_skips_empty_rows(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        MANIFEST_HEADER
        + " report.pdf , PDF ,ransomware,2026,https://example.org,CC BY 4.0,\n"
        + ",,,,,,\n",
        encoding="utf-8",
    )
    rows = load_manifest(manifest)
    assert len(rows) == 1
    assert rows[0]["file"] == "report.pdf"
    assert rows[0]["format"] == "PDF"


def test_load_manifest_accepts_excel_bom(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(MANIFEST_HEADER + "a.pdf,pdf,x,2026,u,l,\n", encoding="utf-8-sig")
    assert load_manifest(manifest)[0]["file"] == "a.pdf"


def test_load_manifest_missing_columns(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.csv"
    manifest.write_text("file,format\nreport.pdf,pdf\n", encoding="utf-8")
    with pytest.raises(ValueError, match="category"):
        load_manifest(manifest)


def test_manifest_metadata_types_and_omits_empty() -> None:
    row = {"file": "a.pdf", "format": "pdf", "category": "ransomware", "year": "2026",
           "url": "", "license": "CC BY 4.0", "notes": "ignored"}
    assert manifest_metadata(row) == {"category": "ransomware", "year": 2026, "license": "CC BY 4.0"}


def test_manifest_metadata_invalid_year() -> None:
    row = {"file": "a.pdf", "format": "pdf", "category": "x", "year": "late 2025", "url": "", "license": ""}
    with pytest.raises(ValueError, match="a.pdf"):
        manifest_metadata(row)


def test_check_corpus_requirements_reports_problems() -> None:
    rows = [{"file": "a.pdf", "format": "pdf", "category": "ransomware", "year": "2024"}]
    warnings = check_corpus_requirements(rows)
    assert len(warnings) == 3
    assert any("format" in w for w in warnings)
    assert any("categor" in w for w in warnings)
    assert any("a.pdf" in w for w in warnings)


def test_check_corpus_requirements_ok() -> None:
    formats = ["pdf", "md", "json", "yaml"]
    rows = [
        {"file": f"f{i}", "format": formats[i % 4], "category": f"cat{i}", "year": "2026"}
        for i in range(10)
    ]
    assert check_corpus_requirements(rows) == []


# ---------------------------------------------------------------------------
# PDF parser
# ---------------------------------------------------------------------------

def test_parse_pdf_one_section_per_page(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "report.pdf", ["First page about ransomware.", "Second page about phishing."])
    sections = parse_pdf(pdf)
    assert [s.label for s in sections] == ["page 1", "page 2"]
    assert [s.metadata for s in sections] == [{"page": 1}, {"page": 2}]
    assert "ransomware" in sections[0].text


def test_parse_pdf_skips_blank_pages_but_keeps_numbers(tmp_path: Path) -> None:
    pdf = make_pdf(tmp_path / "report.pdf", ["Intro.", "", "Conclusion."])
    assert [s.label for s in parse_pdf(pdf)] == ["page 1", "page 3"]


def test_parse_pdf_removes_running_headers_and_page_numbers(tmp_path: Path) -> None:
    pages = [f"ACME THREAT REPORT\n{n}\nUnique finding number {n} about ransomware." for n in range(1, 6)]
    pages.append("ACME THREAT REPORT\n6")  # a divider page with nothing but header and number
    sections = parse_pdf(make_pdf(tmp_path / "report.pdf", pages))
    assert [s.label for s in sections] == [f"page {n}" for n in range(1, 6)]
    for n, section in enumerate(sections, start=1):
        assert section.text == f"Unique finding number {n} about ransomware."


# ---------------------------------------------------------------------------
# Markdown and HTML parsers
# ---------------------------------------------------------------------------

def test_parse_markdown_heading_paths() -> None:
    sections = parse_markdown(RAW_FIXTURES / "example_incident.md")
    assert [s.label for s in sections] == [
        "preamble",
        "Incident report: ExampleCorp > Initial access",
        "Incident report: ExampleCorp > Execution",
        "Incident report: ExampleCorp > Execution > Persistence",
    ]


def test_parse_markdown_ignores_headings_inside_code_blocks() -> None:
    sections = {s.label: s.text for s in parse_markdown(RAW_FIXTURES / "example_incident.md")}
    execution = sections["Incident report: ExampleCorp > Execution"]
    assert "# This comment is not a heading" in execution
    assert not any("This comment" in label for label in sections)


def test_parse_html_keeps_content_and_drops_noise() -> None:
    sections = {s.label: s.text for s in parse_html(RAW_FIXTURES / "example_advisory.html")}
    title = "Advisory: ExampleVPN authentication bypass"
    assert list(sections) == [
        title,
        f"{title} > Summary",
        f"{title} > Mitigations",
        f"{title} > Mitigations > Affected versions",
    ]
    all_text = "\n".join(sections.values())
    for noise in ("tracking code", "Home", "cookies", "Copyright", "font-family"):
        assert noise not in all_text
    # A <li> that wraps a <p> appears once, not twice
    assert sections[f"{title} > Mitigations"].count("Apply the vendor patch") == 1
    assert sections[f"{title} > Mitigations > Affected versions"] == "Product | Version\nExampleVPN | 1.0 to 1.4"


# ---------------------------------------------------------------------------
# YAML (Sigma) parser
# ---------------------------------------------------------------------------

def test_parse_yaml_sigma_rules_are_atomic_with_attack_metadata() -> None:
    first, second = parse_yaml(RAW_FIXTURES / "example_sigma_rules.yml")
    assert first.label == "Suspicious Encoded PowerShell"
    assert first.atomic and second.atomic
    assert first.metadata == {
        "rule_id": "00000000-0000-0000-0000-000000000001",
        "tactics": ["execution"],               # attack.g0016 is a group, not a tactic
        "technique_ids": ["T1059.001"],
        "cve_ids": ["CVE-2026-0001"],
    }
    assert second.metadata["tactics"] == ["persistence", "privilege-escalation"]


def test_parse_yaml_text_is_still_valid_yaml() -> None:
    import yaml

    first = parse_yaml(RAW_FIXTURES / "example_sigma_rules.yml")[0]
    assert yaml.safe_load(first.text)["detection"]["condition"] == "selection"


# ---------------------------------------------------------------------------
# JSON parsers (STIX, KEV, NVD)
# ---------------------------------------------------------------------------

def test_parse_json_stix_keeps_useful_objects_only() -> None:
    sections = parse_json(RAW_FIXTURES / "example_attack_stix.json")
    # Skipped: the revoked technique, the object without description and the relationship
    assert [s.label for s in sections] == ["Phishing (T1566)", "Example Group (G9001)"]
    phishing, group = sections
    assert phishing.metadata == {"technique_ids": ["T1566"], "tactics": ["initial-access"]}
    assert phishing.text.startswith("Phishing (T1566)\n")
    assert group.metadata == {}  # G9001 is a group ID, not a technique ID


def test_parse_json_kev_has_no_invented_cvss() -> None:
    sections = parse_json(RAW_FIXTURES / "example_kev.json")
    assert [s.label for s in sections] == ["CVE-2026-0001", "CVE-2025-12345"]  # IDs uppercased
    assert all(s.atomic for s in sections)
    assert sections[0].metadata == {"cve_ids": ["CVE-2026-0001"]}
    assert "Known ransomware campaign use: Known." in sections[0].text


def test_parse_json_nvd_english_description_and_cvss() -> None:
    scored, unscored = parse_json(RAW_FIXTURES / "example_nvd.json")
    assert scored.metadata == {"cve_ids": ["CVE-2026-0001"], "cvss": 9.8}
    assert "Authentication bypass" in scored.text and "español" not in scored.text
    assert "cvss" not in unscored.metadata


def test_parse_json_generic_file_splits_by_top_level_key(tmp_path: Path) -> None:
    doc = tmp_path / "other.json"
    doc.write_text('{"summary": "text", "iocs": ["1.2.3.4"]}', encoding="utf-8")
    assert [s.label for s in parse_json(doc)] == ["summary", "iocs"]


# ---------------------------------------------------------------------------
# sections_to_chunks
# ---------------------------------------------------------------------------

def test_sections_to_chunks_ids_metadata_and_extraction() -> None:
    sections = [
        Section("page 1", "The actor exploited CVE-2026-0001 (T1190).", {"page": 1}),
        Section("page 2", "Then used valid accounts.", {"page": 2}),
    ]
    chunks = sections_to_chunks("report.pdf", "pdf", sections, {"category": "ransomware", "year": 2026})
    assert [c.chunk_id for c in chunks] == ["report_pdf_0000", "report_pdf_0001"]
    first, second = chunks
    assert first.source == "report.pdf" and first.format == "pdf" and first.section == "page 1"
    assert first.metadata == {
        "category": "ransomware", "year": 2026, "page": 1,
        "cve_ids": ["CVE-2026-0001"], "technique_ids": ["T1190"],
    }
    assert "cve_ids" not in second.metadata  # nothing found, so the key is omitted


def test_sections_to_chunks_splits_long_sections_but_not_atomic_ones() -> None:
    long_text = " ".join(f"word{i}" for i in range(1000))
    sections = [Section("page 1", long_text, {"page": 1}), Section("rule", long_text, atomic=True)]
    chunks = sections_to_chunks("a.pdf", "pdf", sections, {})
    split = [c for c in chunks if c.section == "page 1"]
    atomic = [c for c in chunks if c.section == "rule"]
    assert len(split) > 1 and all(c.metadata["page"] == 1 for c in split)
    assert len(atomic) == 1


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------

def test_ingest_document_errors(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        ingest_document(tmp_path / "x.txt", "txt")
    with pytest.raises(FileNotFoundError):
        ingest_document(tmp_path / "missing.pdf", "pdf")


def test_ingest_corpus_pdf_end_to_end(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "Ransomware Report.pdf", ["Initial access via CVE-2026-0001.", "Double extortion (T1486)."])
    manifest = tmp_path / "manifest.csv"
    manifest.write_text(
        MANIFEST_HEADER + "Ransomware Report.pdf,pdf,ransomware,2026,https://example.org/r,CC BY 4.0,\n",
        encoding="utf-8",
    )

    chunks = ingest_corpus(raw, manifest)

    assert [c.chunk_id for c in chunks] == ["ransomware_report_pdf_0000", "ransomware_report_pdf_0001"]
    assert chunks[0].source == "Ransomware Report.pdf"
    assert chunks[0].metadata["cve_ids"] == ["CVE-2026-0001"]
    assert chunks[1].metadata["technique_ids"] == ["T1486"]
    assert chunks[1].metadata["year"] == 2026 and chunks[1].metadata["page"] == 2

    # The output can be handed to Member 2 through chunks.jsonl
    out = tmp_path / "chunks.jsonl"
    save_chunks(chunks, out)
    assert load_chunks(out) == chunks


def test_ingest_corpus_all_example_formats() -> None:
    chunks = ingest_corpus(RAW_FIXTURES, FIXTURES / "manifest.csv")
    assert {c.format for c in chunks} == {"md", "html", "yaml", "json"}
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    assert all(re.fullmatch(r"[a-z0-9_]+", c.chunk_id) for c in chunks)
    by_id = {c.chunk_id: c for c in chunks}
    # Manifest metadata + IDs found in the text are merged
    initial_access = by_id["example_incident_md_0001"]
    assert initial_access.metadata["category"] == "phishing"
    assert initial_access.metadata["cve_ids"] == ["CVE-2026-0001"]
    assert initial_access.metadata["technique_ids"] == ["T1566"]
    assert by_id["example_nvd_json_0000"].metadata["cvss"] == 9.8


def test_ingest_corpus_rejects_duplicate_ids(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    make_pdf(raw / "a.pdf", ["Some text."])
    manifest = tmp_path / "manifest.csv"
    row = "a.pdf,pdf,ransomware,2026,u,l,\n"
    manifest.write_text(MANIFEST_HEADER + row + row, encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        ingest_corpus(raw, manifest)

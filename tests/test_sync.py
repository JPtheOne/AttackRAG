"""Tests for src/sync.py. They use a fake Drive folder and never touch the network."""
from __future__ import annotations

import hashlib
import io
import re
from pathlib import Path

import pytest

from src import sync as sync_module
from src.ingest import load_manifest, manifest_metadata
from src.models import load_chunks
from src.sync import RemoteFile, SyncError, export_manifest, parse_folder_page, resolve_drive_id, sync

HEADER = "file,format,category,year,url,license,notes\n"
ROW_A = "a.md,md,phishing,2026,u,l,Drive: Report A.md; first\n"
ROW_B = "b.md,md,ddos,2026,u,l,\n"


def fake_id(name: str) -> str:
    return "id-of-" + re.sub(r"\W", "-", name)


class FakeDrive:
    def __init__(self) -> None:
        self.files: dict[str, tuple[str, bytes, str]] = {}   # drive_id -> name, content, modified
        self.downloads: list[str] = []
        self.broken: set[str] = set()

    def put(self, name: str, content: str, modified: str = "day 1") -> None:
        self.files[fake_id(name)] = (name, content.encode(), modified)

    def list_files(self) -> list[tuple[str, str]]:
        return [(name, drive_id) for drive_id, (name, _, _) in self.files.items()]

    def stat(self, drive_id: str) -> RemoteFile:
        _, content, modified = self.files[drive_id]
        return RemoteFile(drive_id, len(content), modified)

    def download(self, remote: RemoteFile, target: Path) -> None:
        name, content, _ = self.files[remote.drive_id]
        if name in self.broken:
            target.write_bytes(content[:3])
            raise SyncError("connection lost")
        target.write_bytes(content)
        if name != "manifest.csv":
            self.downloads.append(name)


class Project:
    def __init__(self, root: Path) -> None:
        self.drive = FakeDrive()
        self.raw = root / "raw"
        self.manifest = root / "manifest.csv"
        self.chunks = root / "index" / "chunks.jsonl"
        self.state = root / "index" / "sync_state.json"

    def sync(self, **options):
        self.drive.downloads.clear()
        return sync(self.drive, self.raw, self.manifest, self.chunks, self.state, **options)

    def texts(self) -> dict[str, str]:
        return {chunk.source: chunk.text for chunk in load_chunks(self.chunks)}


@pytest.fixture
def project(tmp_path: Path) -> Project:
    project = Project(tmp_path)
    project.drive.put("manifest.csv", HEADER + ROW_A + ROW_B)
    project.drive.put("Report A.md", "# A\nalpha")
    project.drive.put("b.md", "# B\nbeta")
    return project


def test_first_sync_then_nothing_to_do(project: Project) -> None:
    report = project.sync()
    assert report.downloaded == report.chunked == ["a.md", "b.md"]
    assert project.texts() == {"a.md": "alpha", "b.md": "beta"}
    before = project.chunks.stat().st_mtime_ns

    report = project.sync()
    assert report.unchanged == ["a.md", "b.md"]
    assert not (report.downloaded or report.chunked or report.removed or report.failed)
    assert project.drive.downloads == []
    assert project.chunks.stat().st_mtime_ns == before


def test_only_new_document_is_processed(project: Project) -> None:
    project.sync()
    project.drive.put("c.md", "# C\ngamma")
    project.drive.put("manifest.csv", HEADER + ROW_A + ROW_B + "c.md,md,cloud_iam,2026,u,l,\n")
    report = project.sync()
    assert report.downloaded == report.chunked == ["c.md"]
    assert set(project.texts()) == {"a.md", "b.md", "c.md"}


def test_file_replaced_in_drive_with_same_name_and_size(project: Project) -> None:
    project.sync()
    project.drive.put("b.md", "# B\nBETA", modified="day 2")
    assert project.sync().chunked == ["b.md"]
    assert project.texts()["b.md"] == "BETA"


def test_metadata_change_rechunks_without_downloading(project: Project) -> None:
    project.sync()
    project.drive.put("manifest.csv", HEADER + ROW_A + ROW_B.replace("ddos", "botnets"))
    report = project.sync()
    assert (report.downloaded, report.chunked) == ([], ["b.md"])
    assert load_chunks(project.chunks)[1].metadata["category"] == "botnets"


def test_parser_change_rechunks_everything(project: Project, monkeypatch: pytest.MonkeyPatch) -> None:
    project.sync()
    monkeypatch.setattr(sync_module, "pipeline_version", lambda: "new")
    report = project.sync()
    assert (report.downloaded, report.chunked) == ([], ["a.md", "b.md"])


def test_force_and_lost_chunks(project: Project) -> None:
    project.sync()
    assert project.sync(force=True).chunked == ["a.md", "b.md"]
    project.chunks.unlink()
    assert project.sync().chunked == ["a.md", "b.md"]
    assert set(project.texts()) == {"a.md", "b.md"}


def test_removed_document_loses_chunks_but_file_stays(project: Project) -> None:
    project.sync()
    project.drive.put("manifest.csv", HEADER + ROW_A)
    report = project.sync()
    assert report.removed == ["b.md"]
    assert set(project.texts()) == {"a.md"}
    assert (project.raw / "b.md").exists()
    assert any("not deleted" in w and "b.md" in w for w in report.warnings)
    assert project.sync().removed == []


def test_damaged_local_file_is_downloaded_again(project: Project) -> None:
    project.sync()
    (project.raw / "a.md").write_text("broken", encoding="utf-8")
    assert project.sync().downloaded == ["a.md"]


def test_existing_file_is_adopted_without_downloading(project: Project) -> None:
    project.raw.mkdir()
    (project.raw / "b.md").write_bytes(b"# B\nbeta")
    report = project.sync()
    assert report.downloaded == ["a.md"]
    assert report.chunked == ["a.md", "b.md"]


def test_failed_download_keeps_previous_version(project: Project) -> None:
    project.sync()
    project.drive.put("b.md", "# B\nnew text", modified="day 2")
    project.drive.broken.add("b.md")
    report = project.sync()
    assert list(report.failed) == ["b.md"]
    assert project.texts() == {"a.md": "alpha", "b.md": "beta"}
    assert not list(project.raw.glob("*.part"))

    project.drive.broken.clear()
    assert project.sync().chunked == ["b.md"]
    assert project.texts()["b.md"] == "new text"


def test_parser_failure_does_not_stop_others_and_is_retried(project: Project) -> None:
    project.drive.put("bad.json", "{not json")
    project.drive.put("manifest.csv", HEADER + "bad.json,json,x,2026,u,l,\n" + ROW_A)
    for _ in range(2):
        report = project.sync()
        assert list(report.failed) == ["bad.json"]
        assert set(project.texts()) == {"a.md"}


def test_dry_run_writes_nothing(project: Project) -> None:
    report = project.sync(dry_run=True)
    assert report.downloaded == ["a.md", "b.md"]
    assert not project.manifest.exists() and not project.chunks.exists() and not project.state.exists()
    assert list(project.raw.iterdir()) == []


def test_sha256_column(project: Project) -> None:
    good = hashlib.sha256(b"# B\nbeta").hexdigest()
    header = HEADER.strip() + ",drive_id,sha256\n"
    project.drive.put("manifest.csv", header + ROW_B.strip() + f",id-of-b-md,{good}\n")
    assert not project.sync().failed
    project.drive.put("manifest.csv", header + ROW_B.strip() + f",id-of-b-md,{'0' * 64}\n")
    assert "sha256" in project.sync().failed["b.md"]
    assert project.texts() == {"b.md": "beta"}


def test_export_manifest_fills_columns_and_can_be_synced(project: Project, tmp_path: Path) -> None:
    project.sync()
    filled = tmp_path / "filled.csv"
    export_manifest(filled, project.manifest, project.state)
    row = load_manifest(filled)[0]
    assert row["drive_id"] == fake_id("Report A.md")
    assert row["sha256"] == hashlib.sha256(b"# A\nalpha").hexdigest()
    assert row["notes"] == "Drive: Report A.md; first"


@pytest.mark.parametrize("manifest", [
    HEADER,                                         # would empty the corpus
    "<html>not a csv</html>",
    HEADER + "../evil.md,md,x,2026,u,l,\n",
    HEADER + ROW_B + ROW_B,
])
def test_unusable_manifest_changes_nothing(project: Project, manifest: str) -> None:
    project.sync()
    before = project.manifest.read_bytes()
    project.drive.put("manifest.csv", manifest)
    with pytest.raises((SyncError, ValueError)):
        project.sync()
    assert project.manifest.read_bytes() == before
    assert set(project.texts()) == {"a.md", "b.md"}


def test_previous_manifest_is_backed_up(project: Project) -> None:
    project.manifest.write_text("my local edits", encoding="utf-8")
    project.sync()
    assert (project.state.parent / "manifest.previous.csv").read_text(encoding="utf-8") == "my local edits"


def test_missing_and_unlisted_files_are_reported(project: Project) -> None:
    project.drive.put("extra.pdf", "x")
    assert any("extra.pdf" in w for w in project.sync().warnings)
    del project.drive.files[fake_id("b.md")]
    assert "not found in Drive" in project.sync().failed["b.md"]


def test_resolve_drive_id_rejects_ambiguous_names() -> None:
    with pytest.raises(SyncError, match="drive_id"):
        resolve_drive_id({"file": "a.md"}, [("a.md", "1"), ("a.md", "2")])


def test_parse_folder_page() -> None:
    entry = ('<div id="entry-{0}"><a href="https://drive.google.com/{1}/{0}/view?usp=drive_web">'
             '<div class="flip-entry-title">{2}</div></a></div>')
    page = (entry.format("folderfolder", "drive/folders", "sub")
            + entry.format("abc_-123456", "file/d", "Q&amp;A report.pdf"))
    assert parse_folder_page(page) == [("Q&A report.pdf", "abc_-123456")]


@pytest.mark.parametrize("year", ["verify", "Unknown", ""])
def test_unconfirmed_year_is_omitted(year: str) -> None:
    assert "year" not in manifest_metadata({"file": "a.md", "year": year})


def test_folder_listing_survives_a_short_network_drop(monkeypatch: pytest.MonkeyPatch) -> None:
    page = ('<a href="https://drive.google.com/file/d/abc1234567/view">'
            '<div class="flip-entry-title">a.md</div></a>')
    answers = [OSError("getaddrinfo failed"), io.BytesIO(page.encode())]

    def urlopen(*args, **kwargs):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(sync_module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sync_module.time, "sleep", lambda seconds: None)
    assert sync_module.DriveFolder().list_files() == [("a.md", "abc1234567")]


def test_no_network_gives_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def urlopen(*args, **kwargs):
        raise OSError("getaddrinfo failed")

    monkeypatch.setattr(sync_module.urllib.request, "urlopen", urlopen)
    monkeypatch.setattr(sync_module.time, "sleep", lambda seconds: None)
    with pytest.raises(SyncError, match="could not reach Google Drive"):
        sync_module.DriveFolder().list_files()

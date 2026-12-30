"""Member 1: keep the local corpus in step with the team's Google Drive folder.

    python -m src.sync                  # download and re-chunk only what changed
    python -m src.sync --dry-run        # show what would change, write nothing
    python -m src.sync --force          # re-chunk every document
    python -m src.sync --export-manifest filled.csv
                                        # also write a manifest with drive_id and
                                        # sha256 filled in, ready to upload to Drive

Flow:
    Drive folder ──► manifest.csv ──► compare with index/sync_state.json
                                            │
                      new or replaced files ▼
                                       data/raw ──► ingest_document ──► chunks.jsonl

The manifest in Drive is the source of truth: data/manifest.csv is replaced by it
(the previous copy is kept in index/manifest.previous.csv). The folder must be
shared as "anyone with the link", so no Google account or API key is needed.

A document is matched to its Drive file by, in this order: the optional `drive_id`
column, a "Drive: <file name>;" entry in `notes`, or the value of `file`.
If the optional `sha256` column has a value, the downloaded file must match it.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import os
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from src import ingest, models
from src.models import CHUNKS_PATH, INDEX_DIR, MANIFEST_PATH, RAW_DIR, Chunk, load_chunks, save_chunks

DRIVE_FOLDER_ID = "1DunFFRVI_3Y_r-ovjHu7KvOSlSLOBrHq"
STATE_PATH = INDEX_DIR / "sync_state.json"

FOLDER_URL = "https://drive.google.com/embeddedfolderview?id={id}"
DOWNLOAD_URL = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
TIMEOUT = 60        # seconds without receiving data
ATTEMPTS = 4        # an interrupted download resumes where it stopped
WORKERS = 6

_DRIVE_ID = re.compile(r"[\w-]{10,}")
_NOTES_NAME = re.compile(r"\bDrive:\s*(.+?)\s*(?:;|$)")
_FOLDER_ENTRY = re.compile(
    r'href="https://drive\.google\.com/file/d/([\w-]+)/.*?flip-entry-title">([^<]*)<', re.DOTALL
)


class SyncError(Exception):
    """A problem the user can act on."""


# ---------------------------------------------------------------------------
# Google Drive (public folder)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RemoteFile:
    drive_id: str
    size: int
    modified: str


class DriveFolder:
    """Read-only access to a folder shared as "anyone with the link"."""

    def __init__(self, folder_id: str = DRIVE_FOLDER_ID) -> None:
        self.folder_id = folder_id

    def list_files(self) -> list[tuple[str, str]]:
        """(name, drive_id) of every file directly inside the folder."""
        def read_page() -> str:
            with urllib.request.urlopen(FOLDER_URL.format(id=self.folder_id), timeout=TIMEOUT) as response:
                return response.read().decode("utf-8")

        files = parse_folder_page(_retry(read_page))
        if not files:
            raise SyncError("The Drive folder looks empty. Is it still shared as 'anyone with the link'?")
        return files

    def stat(self, drive_id: str) -> RemoteFile:
        """Size and modification date, without downloading the file."""
        with _retry(lambda: self._open(drive_id, "bytes=0-0")) as response:
            if response.status == 206:
                size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
            else:
                size = int(response.headers.get("Content-Length") or 0)
            return RemoteFile(drive_id, size, response.headers.get("Last-Modified", ""))

    def download(self, remote: RemoteFile, target: Path) -> None:
        """Download to target, resuming after a dropped connection."""
        target.write_bytes(b"")
        for attempt in range(1, ATTEMPTS + 1):
            done = target.stat().st_size
            try:
                with self._open(remote.drive_id, f"bytes={done}-") as response:
                    with target.open("ab" if response.status == 206 else "wb") as handle:
                        while block := response.read(1 << 16):
                            handle.write(block)
                if target.stat().st_size == remote.size:
                    return
                error: Exception = SyncError(f"got {target.stat().st_size} of {remote.size} bytes")
            except OSError as exc:  # includes URLError, HTTPError and timeouts
                error = exc
            if target.stat().st_size >= remote.size:
                target.write_bytes(b"")
            if attempt < ATTEMPTS:
                time.sleep(attempt)
        raise SyncError(f"download failed after {ATTEMPTS} attempts: {error}")

    @staticmethod
    def _open(drive_id: str, byte_range: str) -> Any:
        request = urllib.request.Request(DOWNLOAD_URL.format(id=drive_id), headers={"Range": byte_range})
        response = urllib.request.urlopen(request, timeout=TIMEOUT)
        # Drive answers with an HTML page instead of the file when it is private or over quota
        if "attachment" not in response.headers.get("Content-Disposition", ""):
            response.close()
            raise SyncError("Drive did not return the file (private, or download quota exceeded)")
        return response


def _retry(action: Callable[[], Any]) -> Any:
    """Run a network request again after a connection problem (DNS, timeout, dropped connection)."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return action()
        except OSError as exc:
            if attempt == ATTEMPTS:
                raise SyncError(f"could not reach Google Drive after {ATTEMPTS} attempts: {exc}") from exc
            time.sleep(2 * attempt)


def parse_folder_page(page: str) -> list[tuple[str, str]]:
    """(name, drive_id) pairs from Drive's public folder page. Subfolders are ignored."""
    return [(html.unescape(name).strip(), drive_id) for drive_id, name in _FOLDER_ENTRY.findall(page)]


def resolve_drive_id(row: dict[str, str], files: list[tuple[str, str]]) -> str:
    """Find the Drive file of a manifest row (see the module docstring for the order)."""
    if drive_id := row.get("drive_id"):
        if not _DRIVE_ID.fullmatch(drive_id):
            raise SyncError(f"invalid drive_id {drive_id!r}")
        return drive_id
    match = _NOTES_NAME.search(row.get("notes", ""))
    names = [match.group(1)] if match else []
    names.append(row["file"])
    for name in names:
        ids = [drive_id for file_name, drive_id in files if file_name == name]
        if len(ids) > 1:
            raise SyncError(f"{len(ids)} files are called {name!r} in Drive; set drive_id in the manifest")
        if ids:
            return ids[0]
    raise SyncError(f"not found in Drive (looked for {' and '.join(map(repr, names))})")


# ---------------------------------------------------------------------------
# Local files
# ---------------------------------------------------------------------------

def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def pipeline_version() -> str:
    """Changes when the parsing or chunking code changes, so old chunks are rebuilt."""
    digest = hashlib.sha256()
    for module in (ingest, models):
        digest.update(Path(module.__file__).read_text(encoding="utf-8").encode())
    return digest.hexdigest()


def chunk_key(sha256: str, row: dict[str, str], pipeline: str) -> str:
    """Identifies everything that determines the chunks of one document."""
    parts = [sha256, row["format"].lower(), ingest.manifest_metadata(row), pipeline]
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def read_state(path: Path) -> dict[str, dict[str, Any]]:
    """What the last sync did, per file. A missing or damaged state only costs extra work."""
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return state if isinstance(state, dict) else {}


def validate_manifest(rows: list[dict[str, str]]) -> None:
    """Refuse a manifest that would empty the corpus or write outside data/raw."""
    if not rows:
        raise SyncError("The manifest in Drive has no documents; nothing was changed.")
    seen: set[str] = set()
    for row in rows:
        name = row["file"]
        if re.search(r'[\\/:*?"<>|]', name) or name.startswith("."):
            raise SyncError(f"Unsafe file name in the manifest: {name!r}")
        if name.lower() in seen:
            raise SyncError(f"{name} is listed twice in the manifest.")
        seen.add(name.lower())


# ---------------------------------------------------------------------------
# Sync
# ---------------------------------------------------------------------------

@dataclass
class Report:
    downloaded: list[str] = field(default_factory=list)
    chunked: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    total_chunks: int = 0


def sync(
    drive: Any = None,
    raw_dir: Path = RAW_DIR,
    manifest_path: Path = MANIFEST_PATH,
    chunks_path: Path = CHUNKS_PATH,
    state_path: Path = STATE_PATH,
    *,
    dry_run: bool = False,
    force: bool = False,
    log: Callable[[str], None] = lambda message: None,
) -> Report:
    """Bring data/raw, manifest.csv and chunks.jsonl up to date with Drive.

    A document that fails keeps its previous file and chunks, and does not stop
    the others. Raises SyncError when the manifest itself cannot be used.
    """
    drive = drive or DriveFolder()
    report = Report()
    raw_dir.mkdir(parents=True, exist_ok=True)
    state_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Manifest
    files = drive.list_files()
    new_manifest = state_path.with_name("manifest.download.csv")
    try:
        manifest_id = resolve_drive_id({"file": "manifest.csv"}, files)
        drive.download(drive.stat(manifest_id), new_manifest)
        rows = ingest.load_manifest(new_manifest)
        validate_manifest(rows)
        if not dry_run:
            _install_manifest(new_manifest, manifest_path, state_path.with_name("manifest.previous.csv"))
    finally:
        new_manifest.unlink(missing_ok=True)
    report.warnings += ingest.check_corpus_requirements(rows)

    # 2. Compare each document with Drive, and download what is new or replaced
    state = read_state(state_path)
    used_ids = {manifest_id}

    def fetch(row: dict[str, str]) -> tuple[RemoteFile, str | None, bool]:
        """Returns (remote file, local sha256, True if downloaded or, in a dry run, needed)."""
        name, path = row["file"], raw_dir / row["file"]
        remote = drive.stat(resolve_drive_id(row, files))
        expected = row.get("sha256", "").lower()
        local = sha256_file(path) if path.is_file() else None
        if local and _is_current(path, local, expected, remote, state.get(name)):
            return remote, local, False
        if dry_run:
            return remote, None, True
        log(f"downloading {name} ({remote.size / 1e6:.1f} MB)")
        part = path.with_name(path.name + ".part")
        try:
            drive.download(remote, part)
            actual = sha256_file(part)
            if expected and actual != expected:
                raise SyncError("sha256 does not match the manifest; was the file replaced in Drive?")
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)
        return remote, actual, True

    results: dict[str, tuple[RemoteFile, str | None, bool]] = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        futures = [(row["file"], pool.submit(fetch, row)) for row in rows]
        for name, future in futures:
            try:
                results[name] = future.result()
                used_ids.add(results[name][0].drive_id)
                if results[name][2]:
                    report.downloaded.append(name)
            except (SyncError, OSError) as exc:
                report.failed[name] = str(exc)

    # 3. Re-chunk only the documents whose file, metadata or parser changed
    old_chunks: dict[str, list[Chunk]] = {}
    if chunks_path.is_file():
        for chunk in load_chunks(chunks_path):
            old_chunks.setdefault(chunk.source, []).append(chunk)

    pipeline = pipeline_version()
    chunks: list[Chunk] = []
    new_state: dict[str, dict[str, Any]] = {}
    for row in rows:
        name = row["file"]
        previous, previous_state = old_chunks.get(name, []), state.get(name)
        if name in report.failed:
            chunks += previous
            if previous_state:
                new_state[name] = previous_state
            continue
        remote, sha256, _ = results[name]
        try:
            key = chunk_key(sha256, row, pipeline) if sha256 else None
            fresh = (
                key is not None and not force and previous_state is not None
                and previous_state.get("chunk_key") == key
                and previous_state.get("chunks") == len(previous)
            )
            if fresh:
                current = previous
                report.unchanged.append(name)
            else:
                current = previous
                if not dry_run:
                    log(f"chunking {name}")
                    current = ingest.ingest_document(
                        raw_dir / name, row["format"].lower(), ingest.manifest_metadata(row)
                    )
                    if not current:
                        report.warnings.append(f"No text found in {name}; is it a scanned document?")
                report.chunked.append(name)
        except Exception as exc:  # a parser can fail in many ways on a damaged file
            report.failed[name] = f"could not be chunked: {exc}"
            chunks += previous
            # Remember the download but not the chunks, so the next run tries again
            new_state[name] = _state_entry(remote, sha256, None, len(previous))
            continue
        chunks += current
        new_state[name] = _state_entry(remote, sha256, key, len(current))

    # 4. Documents that left the manifest
    listed = {row["file"] for row in rows}
    report.removed = sorted((set(old_chunks) | set(state)) - listed)
    leftovers = sorted(p.name for p in raw_dir.iterdir()
                       if p.is_file() and not p.name.startswith(".") and p.name not in listed)
    if leftovers:
        report.warnings.append(f"In {raw_dir} but not in the manifest (not deleted): {', '.join(leftovers)}")
    # A failed row may be the owner of an unmatched file, so only report when all were matched
    unlisted = [name for name, drive_id in files if drive_id not in used_ids]
    if unlisted and not report.failed:
        report.warnings.append(f"In Drive but not in the manifest: {', '.join(unlisted)}")

    # 5. Save
    ids = [chunk.chunk_id for chunk in chunks]
    if len(ids) != len(set(ids)):
        raise SyncError("Two documents produce the same chunk_id; rename one of them in the manifest.")
    report.total_chunks = len(chunks)
    if not dry_run:
        if report.chunked or report.removed or not chunks_path.is_file():
            temporary = chunks_path.with_name(chunks_path.name + ".part")
            save_chunks(chunks, temporary)
            os.replace(temporary, chunks_path)
        temporary = state_path.with_name(state_path.name + ".part")
        temporary.write_text(json.dumps(new_state, indent=2), encoding="utf-8")
        os.replace(temporary, state_path)
    return report


def _is_current(path: Path, local: str, expected: str, remote: RemoteFile, entry: dict[str, Any] | None) -> bool:
    """True if the local file is the one in Drive."""
    if expected:
        return local == expected
    if entry is None:   # placed by hand before the first sync
        return path.stat().st_size == remote.size
    return (
        entry.get("sha256") == local
        and (entry.get("drive_id"), entry.get("size"), entry.get("modified"))
        == (remote.drive_id, remote.size, remote.modified)
    )


def _state_entry(remote: RemoteFile, sha256: str | None, key: str | None, count: int) -> dict[str, Any]:
    return {
        "drive_id": remote.drive_id, "size": remote.size, "modified": remote.modified,
        "sha256": sha256, "chunk_key": key, "chunks": count,
    }


def _install_manifest(new: Path, target: Path, backup: Path) -> None:
    """Replace the local manifest, keeping a copy of the previous one if it was different."""
    if target.is_file():
        old = target.read_bytes()
        if old.replace(b"\r\n", b"\n").strip() == new.read_bytes().replace(b"\r\n", b"\n").strip():
            return
        backup.write_bytes(old)
    target.write_bytes(new.read_bytes())


def export_manifest(target: Path, manifest_path: Path = MANIFEST_PATH, state_path: Path = STATE_PATH) -> None:
    """Write the manifest with drive_id and sha256 filled in from the last sync."""
    state = read_state(state_path)
    rows = ingest.load_manifest(manifest_path)
    columns = list(rows[0])
    columns += [c for c in ("drive_id", "sha256") if c not in columns]
    with target.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, columns, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for row in rows:
            known = {k: v for k, v in state.get(row["file"], {}).items() if k in ("drive_id", "sha256") and v}
            writer.writerow({**row, **known})


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m src.sync", description="Update the corpus from Google Drive.")
    parser.add_argument("--dry-run", action="store_true", help="show what would change without writing anything")
    parser.add_argument("--force", action="store_true", help="re-chunk every document")
    parser.add_argument("--export-manifest", type=Path, metavar="CSV",
                        help="also write a manifest with drive_id and sha256 filled in")
    args = parser.parse_args(argv)
    if args.dry_run and args.export_manifest:
        parser.error("--export-manifest cannot be used with --dry-run")

    try:
        report = sync(dry_run=args.dry_run, force=args.force, log=lambda m: print(m, flush=True))
        if args.export_manifest:
            export_manifest(args.export_manifest)
    except (SyncError, OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    for warning in report.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)
    for name, reason in report.failed.items():
        print(f"FAILED: {name}: {reason}", file=sys.stderr)
    would = "to " if args.dry_run else ""
    print(f"{would}download: {len(report.downloaded)} | {would}chunk: {len(report.chunked)} | "
          f"unchanged: {len(report.unchanged)} | {would}remove: {len(report.removed)} | "
          f"failed: {len(report.failed)}")
    for label, names in (("download", report.downloaded), ("chunk", report.chunked), ("remove", report.removed)):
        if args.dry_run and names:
            print(f"  {label}: {', '.join(names)}")
    if not args.dry_run:
        print(f"{report.total_chunks} chunks in {CHUNKS_PATH}")
        if report.chunked or report.removed:
            print("The chunks changed: rebuild the indexes.")
    return 1 if report.failed else 0


if __name__ == "__main__":
    sys.exit(main())

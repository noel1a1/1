"""Downloads the datasets in data/sources.yaml and checks every file.

Run: uv run --env-file .env python -m adrian.datasets.sources
"""

import hashlib
import os
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml
from pydantic import Field

from adrian.settings import ROOT, Strict

_CHUNK = 1 << 20
_TRIES = 6
_PIECE = 32 << 20


class SourceFile(Strict):
    name: str = Field(pattern=r"^[\w.-]+$")  # a plain name, so it cannot leave the folder
    url: str = Field(pattern=r"^https://")
    bytes: int = Field(gt=0)
    sha256: str | None = None
    md5: str | None = None
    checksum_from: str | None = None
    connections: int = Field(default=1, ge=1, le=16)  # for servers that are slow per connection


class Source(Strict):
    use: str
    licence: str
    page: str
    synthetic: bool
    blocked: str | None = None
    files: tuple[SourceFile, ...]


class BadFile(Exception):
    """The file is not the one we registered."""


def load_sources(path: Path | None = None) -> dict[str, Source]:
    path = path or ROOT / "data" / "sources.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {name: Source.model_validate(item) for name, item in raw.items()}


def datasets_dir() -> Path:
    return Path(os.environ.get("ADRIAN_DATASETS_DIR", ROOT / "var" / "datasets"))


def digest(path: Path, kind: str) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, kind).hexdigest()


def verify(path: Path, item: SourceFile) -> str:
    """Returns the SHA-256, or raises if anything registered does not match."""
    if path.stat().st_size != item.bytes:
        raise BadFile(f"{item.name}: expected {item.bytes} bytes, got {path.stat().st_size}")
    sha256 = digest(path, "sha256")
    if item.sha256 and sha256 != item.sha256:
        raise BadFile(f"{item.name}: SHA-256 does not match")
    if item.md5 and digest(path, "md5") != item.md5:
        raise BadFile(f"{item.name}: MD5 does not match")
    return sha256


def _fetch(url: str, partial: Path, start: int, size: int) -> None:
    """Gets `size` bytes from `start`, continuing a part-finished file."""
    have = partial.stat().st_size if partial.exists() else 0
    headers = {
        "User-Agent": "dataset-download",
        "Range": f"bytes={start + have}-{start + size - 1}",
    }
    request = urllib.request.Request(url, headers=headers)  # noqa: S310 - https only, see SourceFile
    with urllib.request.urlopen(request, timeout=60) as reply:  # noqa: S310
        if reply.status != 206:  # the server ignored the range and sent the whole file
            if start:
                raise OSError("server does not support part downloads")
            partial.unlink(missing_ok=True)
        with partial.open("ab") as out:
            while chunk := reply.read(_CHUNK):
                out.write(chunk)


def _piece(item: SourceFile, partial: Path, start: int, size: int, fetch) -> None:
    for attempt in range(_TRIES):
        try:
            if not partial.exists() or partial.stat().st_size < size:
                fetch(item.url, partial, start, size)
        except OSError:
            if attempt == _TRIES - 1:
                raise
            time.sleep(2**attempt)
        have = partial.stat().st_size if partial.exists() else 0
        if have == size:
            return
        if have > size:
            partial.unlink()
    raise BadFile(f"{item.name}: could not get the whole file")


def download(folder: Path, item: SourceFile, fetch=_fetch) -> str:
    """Fetches in pieces, joins them, and keeps the file only if it verifies."""
    folder.mkdir(parents=True, exist_ok=True)
    final, joined = folder / item.name, folder / f"{item.name}.part"
    if final.exists():
        return verify(final, item)
    piece = _PIECE if item.connections > 1 else item.bytes
    starts = range(0, item.bytes, piece)
    parts = [folder / f"{item.name}.part{n:04}" for n in range(len(starts))]
    with ThreadPoolExecutor(max_workers=item.connections) as pool:
        jobs = [
            pool.submit(_piece, item, part, start, min(piece, item.bytes - start), fetch)
            for part, start in zip(parts, starts, strict=True)
        ]
        for job in jobs:
            job.result()
    with joined.open("wb") as out:
        for part in parts:
            with part.open("rb") as handle:
                shutil.copyfileobj(handle, out, _CHUNK)
    for part in parts:
        part.unlink()
    try:
        sha256 = verify(joined, item)
    except BadFile:
        joined.unlink()
        raise
    joined.replace(final)
    return sha256


def main() -> int:
    root, failed, jobs = datasets_dir(), 0, []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for name, source in load_sources().items():
            if source.blocked:
                print(f"SKIP  {name}: {source.blocked}")
                continue
            for item in source.files:
                jobs.append((name, item, pool.submit(download, root / name, item)))
        for name, item, job in jobs:
            try:
                sha256 = job.result()
                note = "checked" if item.checksum_from else "NEW, record in sources.yaml"
                print(f"OK    {name}/{item.name} {sha256} ({note})", flush=True)
            except (OSError, BadFile) as error:
                failed += 1
                print(f"FAIL  {name}/{item.name}: {error}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

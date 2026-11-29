"""Recover pinned modeling inputs without writing to the accepted EDA report."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from moex_portfolio.data import collect, write_json
from moex_portfolio.model_data import verified_market


@contextmanager
def file_lock(path: Path):
    """Keep a process lock on a stable local file, released by the OS on exit."""
    with path.open("a+b") as stream:
        if os.name == "nt":
            import msvcrt

            if stream.seek(0, os.SEEK_END) == 0:
                stream.write(b"0")
                stream.flush()
            while True:
                stream.seek(0)
                try:
                    msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as error:
                    if error.errno not in {errno.EACCES, errno.EAGAIN, errno.EDEADLK}:
                        raise
                    time.sleep(0.2)
            try:
                yield
            finally:
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def _json_sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _accepted_sources(root: Path, config: dict, pins: dict) -> list[dict]:
    manifest = json.loads((root / "reports/eda/sources_manifest.json").read_bytes())
    sources = sorted(manifest["sources"], key=lambda item: item["url"])
    identity = [
        {key: item[key] for key in ("url", "sha256", "revision")} for item in sources
    ]
    if (
        manifest["config"] != config
        or _json_sha(config) != manifest["config_sha256"]
        or manifest["config_sha256"] != pins["config_sha256"]
        or _json_sha(identity) != manifest["source_fingerprint"]
        or manifest["source_fingerprint"] != pins["source_fingerprint"]
    ):
        raise ValueError(
            "Accepted EDA manifest or configuration differs from pinned HW3 provenance"
        )
    return sources


def _stage_cache(raw: Path, staged: Path, sources: list[dict]):
    # Only these immutable cache keys belong to the approved snapshot. Extra local
    # files and half-written temp files are never taken into the candidate.
    staged.mkdir(parents=True)
    for source in sources:
        key = hashlib.sha256(source["url"].encode()).hexdigest()
        payload = staged / f"{key}.bin"
        metadata = staged / f"{key}.json"
        for destination in (payload, metadata):
            existing = raw / destination.name
            if existing.is_file():
                shutil.copyfile(existing, destination)
        if payload.is_file() and not metadata.is_file():
            # Promotion moves .bin first. After an interruption the accepted record
            # can restore its metadata only when the actual staged bytes match.
            with payload.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            if payload.stat().st_size != source["bytes"] or digest != source["sha256"]:
                raise ValueError(
                    f"Orphan raw payload differs from pinned source: {key}"
                )
            write_json(metadata, source)
        elif metadata.is_file() and not payload.is_file():
            raise ValueError(f"Local raw metadata has no payload: {key}")


def _promotion_plan(staged: Path, destination: Path):
    """Validate every collision before writing. Publish a processed marker last."""
    if not destination.exists():
        return [(staged, destination)]
    transfers = []
    for source in sorted(
        staged.iterdir(), key=lambda p: (p.name == "collection.json", p.name)
    ):
        target = destination / source.name
        if not target.exists():
            transfers.append((source, target))
        elif not target.is_file() or source.read_bytes() != target.read_bytes():
            raise ValueError(
                f"Existing local input conflicts with pinned candidate: {target.name}"
            )
    return transfers


def prepare_market(root: Path, pins: dict, *, offline: bool = True):
    """Load a verified collection, or stage, verify and promote a missing collection."""
    data = root / "data"
    complete = data / "processed/collection.json"
    if complete.is_file():
        return verified_market(root, pins)

    data.mkdir(parents=True, exist_ok=True)
    with file_lock(data / ".model-bootstrap.lock"):
        if complete.is_file():
            return verified_market(root, pins)
        config_path = root / "configs/eda.json"
        config = json.loads(config_path.read_bytes())
        sources = _accepted_sources(root, config, pins)
        with tempfile.TemporaryDirectory(prefix=".model-bootstrap-", dir=data) as temp:
            candidate = Path(temp)
            (candidate / "configs").mkdir()
            shutil.copyfile(config_path, candidate / "configs/eda.json")
            _stage_cache(data / "raw", candidate / "data/raw", sources)
            # HW2 writes its own provenance here. It never receives the checkout as its root.
            collect(candidate, config, offline=offline)
            market = verified_market(candidate, pins)
            # Validate ALL collisions before any promotion, including remnants of an
            # interrupted preparation. Existing inputs are never overwritten.
            transfers = _promotion_plan(candidate / "data/raw", data / "raw")
            transfers += _promotion_plan(
                candidate / "data/processed", data / "processed"
            )
            for source, destination in transfers:
                source.rename(destination)
            return market

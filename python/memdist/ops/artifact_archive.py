"""Low-impact, append-safe archiving for experiments which are already running.

The archiver is deliberately a sidecar: it never signals, edits, or otherwise
coordinates with the training process.  New formal runs use the ``records`` and
``source`` source kinds: they retain compact evidence and exact source/configs,
but leave checkpoints, optimizer state, raw provider/rollout payloads and other
large artifacts on node-local storage.  The historical ``memdist`` and
``baseline`` kinds retain their existing behavior for old explicit manifests.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import suppress
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

SCHEMA = "memdist_artifact_archive/v1"
_EXCLUDED_PARTS = {
    ".cache",
    ".git",
    "cache",
    "env",
    "envs",
    "model",
    "models",
    "site-packages",
    "source",
    "__pycache__",
}
_INTERESTING_DIRS = {
    "batches",
    "logs",
    "memory",
    "memories",
    "results",
    "sft",
    "traces",
    "trajectories",
}
_INTERESTING_WORDS = {
    "config",
    "decision",
    "event",
    "manifest",
    "memory",
    "metric",
    "plan",
    "probe",
    "progress",
    "provenance",
    "receipt",
    "report",
    "result",
    "revision",
    "score",
    "selection",
    "split",
    "state",
    "status",
    "summary",
    "timing",
    "trace",
    "trajectory",
    "version",
}
_INTERESTING_SUFFIXES = {".json", ".jsonl", ".log", ".out", ".err", ".txt", ".yaml", ".yml"}
_SQLITE_SUFFIXES = {".db", ".sqlite", ".sqlite3"}
_MODEL_SUFFIXES = {".bin", ".pt", ".pth", ".safetensors"}
_SOURCE_EXCLUDED_PARTS = {".cache", ".git", "__pycache__", "cache", "site-packages"}
_RAW_RECORD_PARTS = {
    "artifact",
    "artifacts",
    "blob",
    "blobs",
    "provider",
    "providers",
    "rollout",
    "rollouts",
    "trajectory",
    "trajectories",
}
_RAW_RECORD_WORDS = {"provider", "rollout", "trajectory"}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()  # noqa: UP017 - deployed with Python 3.10


def _load_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object: {path}")
    return value


def _atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("._")
    if not cleaned:
        raise ValueError("job_id must contain at least one safe character")
    return cleaned


@dataclass(frozen=True)
class Source:
    path: Path
    kind: str
    checkpoint_mode: str
    label: str


class ArtifactArchiver:
    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path.resolve()
        manifest = _load_json(self.manifest_path)
        for key in ("archive_dir", "job_id", "node", "started_at", "sources"):
            if key not in manifest:
                raise ValueError(f"manifest is missing {key!r}")
        if not isinstance(manifest["sources"], list) or not manifest["sources"]:
            raise ValueError("manifest sources must be a non-empty list")
        self.job_id = str(manifest["job_id"])
        self.node = str(manifest["node"])
        self.started_at = str(manifest["started_at"])
        self.root = Path(str(manifest["archive_dir"])).resolve()
        self.bandwidth_mib = max(1, int(manifest.get("bandwidth_mib", 32)))
        self.stable_seconds = max(0.0, float(manifest.get("stable_seconds", 30)))
        self.sqlite_backup_timeout_seconds = max(
            0.01, float(manifest.get("sqlite_backup_timeout_seconds", 15))
        )
        self.max_record_file_bytes = max(
            1, int(manifest.get("max_record_file_bytes", 32 * 1024 * 1024))
        )
        self.sources: list[Source] = []
        for index, raw in enumerate(manifest["sources"]):
            if not isinstance(raw, dict) or "path" not in raw or "kind" not in raw:
                raise ValueError(f"source {index} must contain path and kind")
            kind = str(raw["kind"])
            if kind not in {"memdist", "baseline", "file", "records", "source"}:
                raise ValueError(f"source {index} has unsupported kind {kind!r}")
            mode = str(raw.get("checkpoint_mode", "copy"))
            if raw.get("skip_checkpoint_copy") is True:
                mode = "metadata_only"
            if mode not in {"copy", "metadata_only"}:
                raise ValueError(f"source {index} has unsupported checkpoint_mode {mode!r}")
            source_path = Path(str(raw["path"])).resolve()
            if self.root == source_path or self.root.is_relative_to(source_path):
                raise ValueError(
                    f"archive_dir must not equal or be inside source path: {source_path}"
                )
            label = str(raw.get("label", f"{index:02d}-{source_path.name or kind}"))
            self.sources.append(Source(source_path, kind, mode, _safe_name(label)))
        self.status_path = self.root / "status.json"
        self.events_path = self.root / "events.jsonl"
        self.lock_path = self.root / ".artifact-archive.lock"
        self._status_lock = threading.Lock()
        self._stop = threading.Event()
        self._lock_file: Any = None
        self._sqlite_fingerprints: dict[str, tuple[tuple[int, int], ...]] = {}
        self._growing_snapshots: list[dict[str, object]] = []
        self._skipped_large_records: list[dict[str, object]] = []
        self._status: dict[str, Any] = {
            "schema": SCHEMA,
            "job_id": self.job_id,
            "node": self.node,
            "started_at": self.started_at,
            "archiver_started_at": _now(),
            "manifest": str(self.manifest_path),
            "metadata": {
                "last_success_at": None,
                "files_copied": 0,
                "sqlite_note": (
                    "SQLite files are page-consistent snapshots at their recorded copy time; "
                    "their presence does not prove that all external evidence blobs were archived."
                ),
            },
            "checkpoints": {"completed": [], "pending": [], "metadata_only": []},
            "packed_batches": {
                "completed": [],
                "pending": [],
                "parts": [],
                "restore_note": (
                    "Extract tar parts in numeric order, then overlay SQLite snapshots from "
                    "sources/<label>/. Tar parts intentionally exclude SQLite and WAL/SHM files."
                ),
            },
            "pending_sources": [],
            "errors": [],
        }
        if self.status_path.is_file():
            try:
                previous = _load_json(self.status_path)
                if previous.get("schema") == SCHEMA and previous.get("job_id") == self.job_id:
                    self._status = previous
                    self._status["archiver_restarted_at"] = _now()
                    self._status.setdefault("pending_sources", [])
                    packed = self._status.setdefault(
                        "packed_batches", {"completed": [], "pending": [], "parts": []}
                    )
                    packed.setdefault("parts", [])
                    packed.setdefault(
                        "restore_note",
                        "Extract tar parts in numeric order, then overlay SQLite snapshots from "
                        "sources/<label>/. Tar parts intentionally exclude SQLite and "
                        "WAL/SHM files.",
                    )
            except (OSError, ValueError, json.JSONDecodeError):
                pass
        self.batch_index_path = self.root / "batch-file-index.json"
        self._batch_index: dict[str, Any] = {"schema": SCHEMA, "batches": {}}
        if self.batch_index_path.is_file():
            try:
                previous_index = _load_json(self.batch_index_path)
                if previous_index.get("schema") == SCHEMA:
                    self._batch_index = previous_index
            except (OSError, ValueError, json.JSONDecodeError):
                pass

    def acquire_lock(self) -> None:
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock_file = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"another archiver owns {self.lock_path}") from exc
        self._lock_file.seek(0)
        self._lock_file.truncate()
        self._lock_file.write(f"{os.getpid()}\n")
        self._lock_file.flush()

    def close(self) -> None:
        if self._lock_file is not None and not self._lock_file.closed:
            fcntl.flock(self._lock_file.fileno(), fcntl.LOCK_UN)
            self._lock_file.close()

    def _event(self, event: str, **fields: object) -> None:
        record = {"at": _now(), "event": event, "job_id": self.job_id, **fields}
        self.events_path.parent.mkdir(parents=True, exist_ok=True)
        with self.events_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, sort_keys=True) + "\n")
            stream.flush()
            os.fsync(stream.fileno())

    def _write_status(self) -> None:
        self._status["observed_at"] = _now()
        _atomic_json(self.status_path, self._status)

    def _error(self, operation: str, error: BaseException, path: Path | None = None) -> None:
        record = {
            "at": _now(),
            "operation": operation,
            "path": str(path) if path is not None else None,
            "error": f"{type(error).__name__}: {error}",
        }
        try:
            with self._status_lock:
                self._status["errors"] = [*self._status["errors"][-99:], record]
                self._write_status()
        except Exception as status_error:
            print(
                f"artifact archive could not persist error status: {status_error}; {record}",
                file=sys.stderr,
                flush=True,
            )
        try:
            self._event("error", **record)
        except Exception as event_error:
            print(
                f"artifact archive could not persist error event: {event_error}; {record}",
                file=sys.stderr,
                flush=True,
            )

    @staticmethod
    def _is_checkpoint_path(relative: Path) -> bool:
        return any(
            part.startswith("checkpoint-") or part.startswith("global_step")
            for part in relative.parts
        )

    @classmethod
    def _is_metadata(cls, relative: Path) -> bool:
        if cls._is_checkpoint_path(relative):
            return False
        lowered_parts = {part.lower() for part in relative.parts}
        if lowered_parts & _EXCLUDED_PARTS:
            return False
        name = relative.name.lower()
        if name in {"latest_checkpointed_iteration.txt", "trainer_state.json"}:
            return True
        if lowered_parts & _INTERESTING_DIRS:
            return not (
                relative.suffix.lower() in _MODEL_SUFFIXES or name.startswith("optimizer")
            )
        if relative.suffix.lower() in _SQLITE_SUFFIXES:
            return True
        if relative.suffix.lower() not in _INTERESTING_SUFFIXES:
            return False
        return any(word in name for word in _INTERESTING_WORDS)

    @classmethod
    def _is_essential_record(cls, relative: Path) -> bool:
        if cls._is_checkpoint_path(relative):
            return False
        parts = {part.lower() for part in relative.parts}
        if parts & (_EXCLUDED_PARTS | _RAW_RECORD_PARTS):
            return False
        name = relative.name.lower()
        if relative.suffix.lower() in _MODEL_SUFFIXES or name.startswith("optimizer"):
            return False
        if parts & {"training-state", "training_state", "trainingstate"} and "receipt" not in name:
            return False
        if any(word in name for word in _RAW_RECORD_WORDS):
            return False
        suffix = relative.suffix.lower()
        if suffix in _SQLITE_SUFFIXES:
            return False
        if suffix not in _INTERESTING_SUFFIXES:
            return False
        if "logs" in parts and suffix in {".err", ".json", ".jsonl", ".log", ".out", ".txt"}:
            return True
        return any(word in name for word in _INTERESTING_WORDS)

    def _metadata_files(self, source: Source) -> Iterator[tuple[Path, Path]]:
        if source.path.is_file():
            if source.kind == "source" and (
                source.path.suffix.lower() in {".pyc", ".pyo"} | _MODEL_SUFFIXES
                or source.path.name.lower().startswith("optimizer")
            ):
                return
            if source.kind == "records":
                relative = Path(source.path.name)
                if not self._is_essential_record(relative):
                    return
                size = source.path.stat().st_size
                if size > self.max_record_file_bytes:
                    self._skipped_large_records.append(
                        {"path": str(source.path), "bytes": size}
                    )
                    return
            yield source.path, Path(source.path.name)
            return
        if not source.path.is_dir():
            raise FileNotFoundError(source.path)
        for directory, dirs, files in os.walk(source.path):
            here = Path(directory)
            relative_dir = here.relative_to(source.path)
            if source.kind == "source":
                dirs[:] = [
                    name for name in dirs if name.lower() not in _SOURCE_EXCLUDED_PARTS
                ]
            else:
                dirs[:] = [
                    name
                    for name in dirs
                    if name.lower() not in _EXCLUDED_PARTS
                    and not self._is_checkpoint_path(relative_dir / name)
                    and not (name == "artifacts" and "evidence" in relative_dir.parts)
                    and not (source.kind == "records" and name.lower() in _RAW_RECORD_PARTS)
                ]
            for name in files:
                path = here / name
                relative = path.relative_to(source.path)
                if name.endswith((".sqlite-wal", ".sqlite-shm", ".db-wal", ".db-shm")):
                    continue
                include = self._is_metadata(relative)
                if source.kind == "file":
                    include = path.suffix.lower() not in {".pyc", ".pyo"}
                elif source.kind == "source":
                    include = (
                        path.suffix.lower() not in {".pyc", ".pyo"} | _MODEL_SUFFIXES
                        and not name.lower().startswith("optimizer")
                    )
                elif source.kind == "records":
                    include = self._is_essential_record(relative)
                    if include and path.stat().st_size > self.max_record_file_bytes:
                        self._skipped_large_records.append(
                            {"path": str(path), "bytes": path.stat().st_size}
                        )
                        include = False
                elif source.kind == "baseline":
                    include = path.suffix.lower() not in _MODEL_SUFFIXES
                if not path.is_symlink() and include:
                    yield path, relative

    def _copy_file_snapshot(self, source: Path, destination: Path) -> bool:
        before = source.stat()
        is_sqlite = source.suffix.lower() in _SQLITE_SUFFIXES
        is_growing_log = source.suffix.lower() in {".jsonl", ".log"}
        if is_sqlite:
            fingerprint_parts = [(before.st_size, before.st_mtime_ns)]
            for suffix in ("-wal", "-shm"):
                companion = Path(f"{source}{suffix}")
                if companion.is_file():
                    stat = companion.stat()
                    fingerprint_parts.append((stat.st_size, stat.st_mtime_ns))
            fingerprint = tuple(fingerprint_parts)
            if destination.exists() and self._sqlite_fingerprints.get(str(source)) == fingerprint:
                return False
        if destination.exists() and not is_sqlite:
            current = destination.stat()
            if current.st_size == before.st_size and current.st_mtime_ns == before.st_mtime_ns:
                return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
        try:
            if is_sqlite:
                started = time.monotonic()

                def check_backup_timeout(
                    status: int, remaining: int, total: int
                ) -> None:
                    del status, remaining, total
                    if time.monotonic() - started > self.sqlite_backup_timeout_seconds:
                        raise TimeoutError(
                            "SQLite backup exceeded "
                            f"{self.sqlite_backup_timeout_seconds:g} seconds: {source}"
                        )

                source_db = sqlite3.connect(f"file:{source}?mode=ro", uri=True, timeout=1)
                try:
                    # Pin one WAL read snapshot so concurrent event commits do
                    # not repeatedly restart the paged backup. WAL readers do
                    # not block the training writer. Avoid pinning rollback-mode
                    # databases, where readers could hold up writer commits.
                    if source_db.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                        source_db.execute("BEGIN")
                        source_db.execute("SELECT count(*) FROM sqlite_master").fetchone()
                    # Keep SQLite page writes off Ceph; upload the closed local
                    # snapshot afterwards and retain atomic destination publish.
                    with tempfile.TemporaryDirectory(prefix="memdist-sqlite-backup-") as local:
                        snapshot = Path(local) / "snapshot.sqlite"
                        destination_db = sqlite3.connect(snapshot, timeout=1)
                        try:
                            source_db.backup(
                                destination_db,
                                pages=128,
                                progress=check_backup_timeout,
                                sleep=0.05,
                            )
                        finally:
                            destination_db.close()
                        source_db.close()
                        shutil.copy2(snapshot, temporary)
                finally:
                    source_db.close()
                os.utime(temporary, ns=(before.st_atime_ns, before.st_mtime_ns))
            elif is_growing_log:
                remaining = before.st_size
                with source.open("rb") as input_stream, temporary.open("wb") as output_stream:
                    while remaining:
                        chunk = input_stream.read(min(1024 * 1024, remaining))
                        if not chunk:
                            raise RuntimeError("growing log was truncated during snapshot")
                        output_stream.write(chunk)
                        remaining -= len(chunk)
                os.utime(temporary, ns=(before.st_atime_ns, before.st_mtime_ns))
            else:
                shutil.copy2(source, temporary)
            after = source.stat()
            if is_growing_log:
                if before.st_ino != after.st_ino or after.st_size < before.st_size:
                    raise RuntimeError("growing log was replaced or truncated during snapshot")
            elif not is_sqlite and (before.st_size, before.st_mtime_ns) != (
                after.st_size,
                after.st_mtime_ns,
            ):
                raise RuntimeError("source changed while it was being snapshotted")
            os.replace(temporary, destination)
            if is_sqlite:
                self._sqlite_fingerprints[str(source)] = fingerprint
            if is_growing_log:
                self._growing_snapshots.append(
                    {
                        "path": str(source),
                        "captured_bytes": before.st_size,
                        "source_bytes_after": after.st_size,
                        "source_mtime_ns": before.st_mtime_ns,
                        "captured_at": _now(),
                    }
                )
            return True
        finally:
            temporary.unlink(missing_ok=True)

    def sync_metadata(self) -> None:
        copied = 0
        failed = 0
        self._growing_snapshots = []
        self._skipped_large_records = []
        pending_sources: list[dict[str, str]] = []
        self._event("metadata_sync_started")
        for source in self.sources:
            destination_root = self.root / "sources" / source.label
            if not source.path.exists():
                pending_sources.append(
                    {"path": str(source.path), "kind": source.kind, "observed_at": _now()}
                )
                continue
            try:
                for path, relative in self._metadata_files(source):
                    try:
                        copied += int(self._copy_file_snapshot(path, destination_root / relative))
                    except Exception as exc:
                        failed += 1
                        self._error("metadata_file_sync", exc, path)
            except Exception as exc:
                failed += 1
                self._error("metadata_sync", exc, source.path)
        with self._status_lock:
            metadata = self._status["metadata"]
            metadata["last_attempt_at"] = _now()
            if failed == 0 and not pending_sources:
                metadata["last_success_at"] = metadata["last_attempt_at"]
            is_partial = failed > 0 or bool(pending_sources)
            metadata["last_result"] = "partial" if is_partial else "success"
            metadata["files_copied"] = int(metadata["files_copied"]) + copied
            metadata["last_cycle_files_copied"] = copied
            metadata["last_cycle_files_failed"] = failed
            metadata["growing_file_snapshots"] = self._growing_snapshots[-200:]
            metadata["growing_file_snapshot_semantics"] = (
                "Each .log/.jsonl snapshot is a fixed-size prefix captured from one inode; "
                "later appended bytes remain pending for the next cycle."
            )
            metadata["sqlite_backups_cached"] = len(self._sqlite_fingerprints)
            metadata["max_record_file_bytes"] = self.max_record_file_bytes
            metadata["skipped_large_records"] = self._skipped_large_records[-200:]
            self._status["pending_sources"] = pending_sources
            self._write_status()
        self._event(
            "metadata_sync_succeeded"
            if failed == 0 and not pending_sources
            else "metadata_sync_partial",
            files_copied=copied,
            files_failed=failed,
            pending_sources=[item["path"] for item in pending_sources],
        )

    @staticmethod
    def _verified_memdist_checkpoints(root: Path) -> Iterator[tuple[Path, Path, Path]]:
        for probe in root.rglob("probe-result.json"):
            try:
                result = _load_json(probe)
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            checkpoint = result.get("checkpoint")
            if result.get("status") != "passed" or not isinstance(checkpoint, dict):
                continue
            if checkpoint.get("reload_verified") is not True:
                continue
            candidate_value = checkpoint.get("path")
            candidate = (
                Path(candidate_value)
                if isinstance(candidate_value, str)
                else probe.parent / "checkpoint-final"
            )
            if not candidate.is_absolute():
                candidate = probe.parent / candidate
            if candidate.is_dir() and candidate.is_relative_to(root):
                yield candidate, candidate.relative_to(root), probe
            state = result.get("training_state")
            if isinstance(state, dict) and isinstance(state.get("path"), str):
                state_path = Path(state["path"])
                if not state_path.is_absolute():
                    state_path = probe.parent / state_path
                if state_path.is_dir() and state_path.is_relative_to(root):
                    yield state_path, state_path.relative_to(root), probe

    @staticmethod
    def _completed_baseline_checkpoints(root: Path) -> Iterator[tuple[Path, Path, Path]]:
        for marker in root.rglob("latest_checkpointed_iteration.txt"):
            try:
                latest = int(marker.read_text(encoding="utf-8").strip())
            except (OSError, ValueError):
                continue
            for candidate in marker.parent.glob("global_step*"):
                match = re.fullmatch(r"global_step_?(\d+)", candidate.name)
                if match and candidate.is_dir() and int(match.group(1)) <= latest:
                    yield candidate, candidate.relative_to(root), marker

    def _checkpoint_candidates(self, source: Source) -> Iterator[tuple[Path, Path, Path]]:
        if not source.path.is_dir():
            return
        if source.kind == "memdist":
            yield from self._verified_memdist_checkpoints(source.path)
        elif source.kind == "baseline":
            yield from self._completed_baseline_checkpoints(source.path)

    @staticmethod
    def _tree_observation(path: Path) -> dict[str, int]:
        files = 0
        size = 0
        newest_mtime_ns = path.stat().st_mtime_ns
        for directory, dirs, names in os.walk(path):
            dirs[:] = [name for name in dirs if not (Path(directory) / name).is_symlink()]
            for name in names:
                item = Path(directory) / name
                if item.is_symlink():
                    continue
                stat = item.stat()
                files += 1
                size += stat.st_size
                newest_mtime_ns = max(newest_mtime_ns, stat.st_mtime_ns)
        return {"files": files, "bytes": size, "newest_mtime_ns": newest_mtime_ns}

    def _copy_checkpoint(self, source: Path, destination: Path) -> dict[str, int]:
        before = self._tree_observation(source)
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.partial"
        try:
            rsync = shutil.which("rsync")
            if rsync:
                subprocess.run(
                    [
                        rsync,
                        "--archive",
                        "--safe-links",
                        f"--bwlimit={self.bandwidth_mib * 1024}",
                        f"{source}/",
                        f"{staging}/",
                    ],
                    check=True,
                )
            else:
                shutil.copytree(source, staging, symlinks=False)
            after = self._tree_observation(source)
            if before != after:
                raise RuntimeError("checkpoint changed during copy; staging copy was not published")
            with suppress(FileExistsError):
                os.rename(staging, destination)
            return after
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    def sync_checkpoints(self) -> None:
        for source in self.sources:
            try:
                candidates = list(self._checkpoint_candidates(source))
            except Exception as exc:
                self._error("checkpoint_scan", exc, source.path)
                continue
            for checkpoint, relative, evidence in candidates:
                destination = self.root / "sources" / source.label / relative
                key = f"{source.label}/{relative}"
                try:
                    observation = self._tree_observation(checkpoint)
                except Exception as exc:
                    self._error("checkpoint_observe", exc, checkpoint)
                    continue
                record = {
                    "path": key,
                    "source_path": str(checkpoint),
                    "completion_evidence": str(evidence),
                    "source_observed_at": _now(),
                    **observation,
                }
                archived_observation: dict[str, int] | None = None
                if source.checkpoint_mode != "metadata_only" and destination.exists():
                    try:
                        archived_observation = self._tree_observation(destination)
                    except Exception as exc:
                        self._error("checkpoint_recovery_observe", exc, destination)
                        continue
                with self._status_lock:
                    if source.checkpoint_mode == "metadata_only":
                        entries = self._status["checkpoints"]["metadata_only"]
                        entries[:] = [item for item in entries if item["path"] != key]
                        entries.append(record)
                        self._write_status()
                        continue
                    if destination.exists():
                        completed_entries = self._status["checkpoints"]["completed"]
                        if not any(item["path"] == key for item in completed_entries):
                            pending = self._status["checkpoints"]["pending"]
                            pending[:] = [item for item in pending if item["path"] != key]
                            completed_entries.append(
                                {
                                    **record,
                                    **(archived_observation or {}),
                                    "archived_at": None,
                                    "status_recovered_at": _now(),
                                }
                            )
                            self._write_status()
                        continue
                    pending = self._status["checkpoints"]["pending"]
                    pending[:] = [item for item in pending if item["path"] != key]
                    pending.append(record)
                    self._write_status()
                self._event("checkpoint_copy_started", **record)
                try:
                    final_observation = self._copy_checkpoint(checkpoint, destination)
                except Exception as exc:
                    self._error("checkpoint_copy", exc, checkpoint)
                    continue
                completed = {**record, **final_observation, "archived_at": _now()}
                with self._status_lock:
                    pending = self._status["checkpoints"]["pending"]
                    pending[:] = [item for item in pending if item["path"] != key]
                    self._status["checkpoints"]["completed"].append(completed)
                    self._write_status()
                self._event("checkpoint_copy_succeeded", **completed)

    def sync_packed_batches(self) -> None:
        """Append stable batch files to tar parts without exploding Ceph inode use."""
        for source in self.sources:
            if not source.path.is_dir() or source.kind != "memdist":
                continue
            batches_root = source.path / "batches"
            if not batches_root.is_dir():
                continue
            for batch in sorted(item for item in batches_root.iterdir() if item.is_dir()):
                relative = batch.relative_to(source.path)
                key = f"{source.label}/{relative}"
                try:
                    current: dict[str, dict[str, int]] = {}
                    for directory, dirs, names in os.walk(batch):
                        here = Path(directory)
                        dirs[:] = [name for name in dirs if not (here / name).is_symlink()]
                        for name in names:
                            path = here / name
                            if not path.is_file() or path.is_symlink():
                                continue
                            if path.suffix.lower() in _SQLITE_SUFFIXES or name.endswith(
                                (".sqlite-wal", ".sqlite-shm", ".db-wal", ".db-shm")
                            ):
                                continue
                            stat = path.stat()
                            current[path.relative_to(batch).as_posix()] = {
                                "size": stat.st_size,
                                "mtime_ns": stat.st_mtime_ns,
                            }
                except Exception as exc:
                    self._error("batch_observe", exc, batch)
                    continue
                batches_index = self._batch_index.setdefault("batches", {})
                index = batches_index.setdefault(
                    key, {"observed": {}, "archived": {}, "next_part": 1}
                )
                observed = index.setdefault("observed", {})
                archived = index.setdefault("archived", {})
                now_ns = time.time_ns()
                stable: list[str] = []
                pending_paths: list[str] = []
                for path, details in current.items():
                    if archived.get(path) == details:
                        continue
                    unchanged = observed.get(path) == details
                    old_enough = now_ns - details["mtime_ns"] >= int(
                        self.stable_seconds * 1_000_000_000
                    )
                    (stable if unchanged or old_enough else pending_paths).append(path)
                record: dict[str, Any] = {
                    "path": key,
                    "source_path": str(batch),
                    "source_observed_at": _now(),
                    "files_observed": len(current),
                    "pending_files": len(stable) + len(pending_paths),
                    "pending_bytes": sum(
                        current[path]["size"] for path in stable + pending_paths
                    ),
                    "unstable_files": len(pending_paths),
                    "pending_path_sample": (stable + pending_paths)[:100],
                }
                with self._status_lock:
                    pending = self._status["packed_batches"]["pending"]
                    pending[:] = [item for item in pending if item["path"] != key]
                    pending.append(record)
                    self._write_status()
                if stable:
                    part_number = int(index.get("next_part", 1))
                    part_root = self.root / "packed-batches" / source.label / relative
                    destination = part_root / f"part-{part_number:06d}.tar"
                    while destination.exists():
                        part_number += 1
                        destination = part_root / f"part-{part_number:06d}.tar"
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    staging = destination.parent / f".{destination.name}.{uuid.uuid4().hex}.partial"
                    self._event("batch_pack_started", **record, part=part_number)
                    try:
                        before = {path: current[path] for path in stable}
                        with tarfile.open(staging, mode="w") as archive:
                            for path in stable:
                                archive.add(batch / path, arcname=path, recursive=False)
                        after: dict[str, dict[str, int]] = {}
                        for path in stable:
                            stat = (batch / path).stat()
                            after[path] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
                        if before != after:
                            raise RuntimeError("batch files changed during incremental packing")
                        os.rename(staging, destination)
                    except Exception as exc:
                        self._error("batch_pack", exc, batch)
                        index["observed"] = current
                        _atomic_json(self.batch_index_path, self._batch_index)
                        continue
                    finally:
                        staging.unlink(missing_ok=True)
                    for path in stable:
                        archived[path] = current[path]
                    index["next_part"] = part_number + 1
                    part_record = {
                        "path": key,
                        "part": part_number,
                        "archive_path": str(destination),
                        "files": len(stable),
                        "bytes": sum(current[path]["size"] for path in stable),
                        "archived_at": _now(),
                    }
                    with self._status_lock:
                        self._status["packed_batches"]["parts"].append(part_record)
                        self._write_status()
                    self._event("batch_pack_succeeded", **part_record)
                index["observed"] = current
                _atomic_json(self.batch_index_path, self._batch_index)

                report = batch / "evidence" / "report.json"
                report_valid = False
                if report.is_file():
                    try:
                        json.loads(report.read_text(encoding="utf-8"))
                        report_valid = True
                    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
                        pass
                fully_archived = all(
                    archived.get(path) == details for path, details in current.items()
                )
                completed_record = {
                    "path": key,
                    "source_path": str(batch),
                    "completion_evidence": str(report) if report_valid else None,
                    "source_observed_at": _now(),
                    "files": len(current),
                    "bytes": sum(details["size"] for details in current.values()),
                    "latest_part": int(index.get("next_part", 1)) - 1,
                }
                with self._status_lock:
                    packed_status = self._status["packed_batches"]
                    completed = packed_status["completed"]
                    completed[:] = [item for item in completed if item["path"] != key]
                    pending = packed_status["pending"]
                    pending[:] = [item for item in pending if item["path"] != key]
                    if report_valid and fully_archived:
                        completed.append({**completed_record, "completed_at": _now()})
                    else:
                        remaining = [
                            path
                            for path, details in current.items()
                            if archived.get(path) != details
                        ]
                        pending.append(
                            {
                                **completed_record,
                                "reason": (
                                    "files_pending"
                                    if remaining
                                    else "completion_report_missing_or_invalid"
                                ),
                                "pending_files": len(remaining),
                                "pending_bytes": sum(current[path]["size"] for path in remaining),
                                "pending_path_sample": remaining[:100],
                            }
                        )
                    self._write_status()

    def sync_once(self) -> None:
        self.sync_metadata()
        self.sync_packed_batches()
        self.sync_checkpoints()

    def run_forever(self, interval_seconds: float) -> None:
        def checkpoint_worker() -> None:
            while not self._stop.is_set():
                try:
                    self.sync_checkpoints()
                except Exception as exc:
                    self._error("checkpoint_cycle", exc)
                self._stop.wait(interval_seconds)

        def batch_worker() -> None:
            while not self._stop.is_set():
                try:
                    self.sync_packed_batches()
                except Exception as exc:
                    self._error("batch_cycle", exc)
                self._stop.wait(interval_seconds)

        workers = (
            threading.Thread(
                target=checkpoint_worker, name="artifact-checkpoint-copy", daemon=True
            ),
            threading.Thread(target=batch_worker, name="artifact-batch-pack", daemon=True),
        )
        for worker in workers:
            worker.start()
        try:
            while not self._stop.is_set():
                try:
                    self.sync_metadata()
                except Exception as exc:
                    self._error("metadata_cycle", exc)
                self._stop.wait(interval_seconds)
        finally:
            self._stop.set()
            for worker in workers:
                worker.join(timeout=2)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--interval-seconds", type=float)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.interval_seconds is not None and args.interval_seconds <= 0:
        raise SystemExit("--interval-seconds must be positive")
    archiver = ArtifactArchiver(args.manifest)
    archiver.acquire_lock()
    archiver._write_status()
    archiver._event("archiver_started", pid=os.getpid())
    try:
        try:
            if args.once:
                archiver.sync_once()
            else:
                archiver.run_forever(args.interval_seconds)
        except KeyboardInterrupt:
            archiver._event("archiver_stopped", reason="keyboard_interrupt")
            return 130
        except Exception as exc:
            archiver._error("archiver", exc)
            return 1
        archiver._event("archiver_stopped", reason="once_complete")
        return 0
    finally:
        archiver.close()


if __name__ == "__main__":
    sys.exit(main())

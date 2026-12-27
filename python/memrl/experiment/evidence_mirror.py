"""Batch-boundary snapshots from node-local evidence storage to durable storage."""

from __future__ import annotations

import os
import shutil
import sqlite3
from pathlib import Path


class EvidenceMirrorError(RuntimeError):
    """A local evidence restore or durable mirror operation failed."""


def restore_evidence_mirror(source: Path, destination: Path) -> None:
    """Restore a durable snapshot into a missing node-local evidence directory."""
    if destination.exists():
        return
    if not source.is_dir():
        raise EvidenceMirrorError(f"durable evidence mirror does not exist: {source}")
    try:
        shutil.copytree(source, destination, copy_function=shutil.copy2)
    except OSError as exc:
        raise EvidenceMirrorError(
            f"failed to restore evidence mirror {source} to {destination}: {exc}"
        ) from exc


class BatchEvidenceMirror:
    """Create a consistent durable snapshot at a quiescent runner boundary.

    Immutable CAS files and atomic journals are copied first. SQLite databases
    are copied with the online backup API and atomically published last, so a
    failed sync leaves the preceding database snapshot usable for resume.
    """

    def __init__(self, source: Path, destination: Path, *, resume: bool) -> None:
        self.source = source
        self.destination = destination
        if source.absolute() == destination.absolute():
            raise EvidenceMirrorError("local evidence and durable mirror must differ")
        if resume:
            if not destination.is_dir():
                raise EvidenceMirrorError(f"resume mirror directory does not exist: {destination}")
        else:
            try:
                destination.mkdir(parents=True, exist_ok=False)
            except FileExistsError as exc:
                raise EvidenceMirrorError(f"new run mirror already exists: {destination}") from exc
        self.sync_count = 0
        self._copied_signatures: dict[Path, tuple[int, int]] = {}
        self._copied_database_signatures: dict[Path, tuple[tuple[int, int] | None, ...]] = {}

    @staticmethod
    def _fsync_directory(path: Path) -> None:
        descriptor = os.open(path, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    @staticmethod
    def _is_sqlite_sidecar(path: Path) -> bool:
        return path.name.endswith((".sqlite", ".sqlite-wal", ".sqlite-shm"))

    @staticmethod
    def _database_signature(path: Path) -> tuple[tuple[int, int] | None, ...]:
        signatures: list[tuple[int, int] | None] = []
        for candidate in (path, Path(f"{path}-wal"), Path(f"{path}-shm")):
            try:
                stat = candidate.stat()
            except FileNotFoundError:
                signatures.append(None)
            else:
                signatures.append((stat.st_size, stat.st_mtime_ns))
        return tuple(signatures)

    def _copy_regular_files(self) -> None:
        files = [
            path
            for path in self.source.rglob("*")
            if path.is_file() and not self._is_sqlite_sidecar(path)
        ]
        # Publish content-addressed evidence before mutable manifests/journals.
        files.sort(key=lambda path: ("artifacts" not in path.parts, str(path)))
        for source_path in files:
            relative = source_path.relative_to(self.source)
            destination_path = self.destination / relative
            destination_path.parent.mkdir(parents=True, exist_ok=True)
            source_stat = source_path.stat()
            signature = (source_stat.st_size, source_stat.st_mtime_ns)
            if self._copied_signatures.get(relative) == signature:
                continue
            try:
                destination_stat = destination_path.stat()
                unchanged = (
                    source_stat.st_size == destination_stat.st_size
                    and source_stat.st_mtime_ns == destination_stat.st_mtime_ns
                )
            except FileNotFoundError:
                unchanged = False
            if unchanged:
                self._copied_signatures[relative] = signature
                continue
            temporary = destination_path.with_name(
                f".{destination_path.name}.mirror-{os.getpid()}.tmp"
            )
            shutil.copy2(source_path, temporary)
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, destination_path)
            self._copied_signatures[relative] = signature

    def _backup_database(self, source_path: Path) -> None:
        relative = source_path.relative_to(self.source)
        destination_path = self.destination / relative
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        temporary = destination_path.with_name(f".{destination_path.name}.mirror-{os.getpid()}.tmp")
        temporary.unlink(missing_ok=True)
        source_uri = f"file:{source_path}?mode=ro"
        source_connection = sqlite3.connect(source_uri, uri=True, timeout=30.0)
        destination_connection = sqlite3.connect(temporary)
        try:
            source_connection.backup(destination_connection)
            row = destination_connection.execute("PRAGMA quick_check").fetchone()
            if row != ("ok",):
                raise EvidenceMirrorError(
                    f"SQLite mirror quick_check failed for {relative}: {row!r}"
                )
        finally:
            destination_connection.close()
            source_connection.close()
        with temporary.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(temporary, destination_path)
        self._fsync_directory(destination_path.parent)

    def sync(self) -> None:
        """Synchronously publish one quiescent-boundary snapshot."""
        if not self.source.is_dir():
            raise EvidenceMirrorError(f"local evidence directory does not exist: {self.source}")
        self._copy_regular_files()
        for database in sorted(self.source.rglob("*.sqlite")):
            relative = database.relative_to(self.source)
            signature = self._database_signature(database)
            if self._copied_database_signatures.get(relative) == signature:
                continue
            self._backup_database(database)
            # Opening a WAL database for backup may update its shared-memory
            # sidecar, so cache the stable post-backup signature.
            self._copied_database_signatures[relative] = self._database_signature(database)
        self._fsync_directory(self.destination)
        self.sync_count += 1

"""Portable ScienceWorld Java/Py4J dependency resolution.

Py4J's own ``find_jar_path`` predates wheels that are used by adding an
expanded wheel directory to ``PYTHONPATH``.  In that layout the JAR remains
under ``py4j-*.data/data/share/py4j`` and is invisible to Py4J.  This module
resolves that JAR without modifying an environment or installing anything;
call :func:`configure_py4j` once in the worker process before constructing a
ScienceWorld environment.
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Iterable
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path


class ScienceWorldDependencyError(RuntimeError):
    """A required local ScienceWorld runtime dependency is unavailable."""


@dataclass(frozen=True)
class ScienceWorldRuntime:
    py4j_jar: Path
    java: Path


def _version() -> str:
    try:
        from py4j.version import __version__  # type: ignore[import-not-found]

        return str(__version__)
    except ImportError:
        try:
            return metadata.version("py4j")
        except metadata.PackageNotFoundError as exc:
            raise ScienceWorldDependencyError(
                "Py4J is missing. Install the ScienceWorld extra in the rollout environment."
            ) from exc


def resolve_py4j_jar(search_paths: Iterable[Path] = ()) -> Path:
    """Locate a matching Java archive without writing into a shared environment."""
    version = _version()
    jar = f"py4j{version}.jar"
    roots = [*search_paths, Path(sys.prefix), *(Path(p) for p in sys.path if p)]
    for root in dict.fromkeys(roots):
        for prefix in (root, root / f"py4j-{version}.data/data"):
            path = prefix / "share/py4j" / jar
            if path.is_file():
                return path.resolve()
    raise ScienceWorldDependencyError(
        f"Cannot find {jar}. Install Py4J normally or add the unpacked wheel to PYTHONPATH."
    )


def _java_path(java_home: Path | None) -> Path:
    if java_home is None and os.environ.get("JAVA_HOME"):
        java_home = Path(os.environ["JAVA_HOME"])
    path = java_home.expanduser().resolve() / "bin/java" if java_home else Path("java")
    if path.is_absolute() and not path.is_file():
        raise ScienceWorldDependencyError(f"Java executable not found at {path}")
    return path


def require_java17(java_home: Path | None = None) -> Path:
    """Return Java 17 executable, with an actionable error for missing/wrong Java."""
    java = _java_path(java_home)
    try:
        result = subprocess.run(
            [str(java), "-version"], capture_output=True, text=True, check=False
        )
    except OSError as exc:
        raise ScienceWorldDependencyError(
            "Java 17 is required. Set JAVA_HOME or add its bin directory to PATH."
        ) from exc
    text = (result.stdout + result.stderr).lower()
    if result.returncode != 0 or 'version "17' not in text:
        raise ScienceWorldDependencyError(
            f"Java 17 is required, but {java} reported: {text.strip() or 'no version output'}"
        )
    return java


def configure_py4j(search_paths: Iterable[Path] = ()) -> Path:
    """Bind Py4J's launcher to the resolved JAR for this Python process only."""
    try:
        from py4j import java_gateway  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ScienceWorldDependencyError("Py4J is not importable") from exc
    # Keep the standard installation behavior untouched when it already works.
    existing = java_gateway.find_jar_path()
    if existing and Path(existing).is_file():
        return Path(existing).resolve()
    jar = resolve_py4j_jar(search_paths)
    java_gateway.find_jar_path = lambda: str(jar)
    return jar


def prepare_runtime(
    *, search_paths: Iterable[Path] = (), java_home: Path | None = None
) -> ScienceWorldRuntime:
    """Resolve both dependencies and configure Py4J for the current process."""
    return ScienceWorldRuntime(
        py4j_jar=configure_py4j(search_paths), java=require_java17(java_home)
    )

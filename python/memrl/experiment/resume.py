"""Immutable experiment-plan binding and non-overwriting report seals."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from memrl.domain.base import canonical_json


def prepare_evidence_dir(
    evidence_dir: Path,
    *,
    plan: Mapping[str, Any],
    resume: bool,
) -> None:
    """Create a new evidence root or verify its exact immutable run plan."""
    plan_path = evidence_dir / "run-plan.json"
    encoded = canonical_json(dict(plan)) + "\n"
    if resume:
        if not evidence_dir.is_dir():
            raise ValueError(f"resume evidence directory does not exist: {evidence_dir}")
        if not plan_path.is_file():
            raise ValueError(f"resume plan is missing: {plan_path}")
        if plan_path.read_text(encoding="utf-8") != encoded:
            raise ValueError(
                "resume plan does not match run-plan.json; experiment settings, "
                "including the predeclared Epoch count, must remain identical"
            )
        return

    try:
        evidence_dir.mkdir(parents=True, exist_ok=False)
    except FileExistsError as exc:
        raise ValueError(
            f"evidence directory already exists; pass --resume only for an exact plan: "
            f"{evidence_dir}"
        ) from exc
    plan_path.write_text(encoded, encoding="utf-8")


def seal_report(evidence_dir: Path, report: Mapping[str, Any], *, resume: bool) -> str:
    """Write a new report or verify an existing resumed report byte-for-byte."""
    report_path = evidence_dir / "report.json"
    encoded = canonical_json(dict(report)) + "\n"
    digest = hashlib.sha256(encoded.encode("utf-8")).hexdigest()
    digest_text = f"{digest}  report.json\n"
    digest_path = evidence_dir / "report.sha256"
    if resume and report_path.exists():
        if report_path.read_text(encoding="utf-8") != encoded:
            raise ValueError("resumed terminal report differs from the existing report.json")
        if not digest_path.is_file() or digest_path.read_text(encoding="utf-8") != digest_text:
            raise ValueError("existing report.sha256 is missing or inconsistent")
        return digest
    if report_path.exists() or digest_path.exists():
        raise ValueError("refusing to overwrite an existing report seal")
    report_path.write_text(encoded, encoding="utf-8")
    digest_path.write_text(digest_text, encoding="utf-8")
    return digest

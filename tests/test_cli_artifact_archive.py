from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import memdist
from memdist.cli import _campaign_archive_root, _start_artifact_archive


def test_campaign_archive_root_uses_writable_environment_override(tmp_path: Path) -> None:
    root = tmp_path / "shared" / "campaign-archives"
    assert _campaign_archive_root({"MEMDIST_ARCHIVE_ROOT": str(root)}) == root
    assert root.is_dir()
    assert not list(root.iterdir())


def test_campaign_archive_root_requires_explicit_shared_root() -> None:
    with pytest.raises(RuntimeError, match="explicit shared artifact archive root"):
        _campaign_archive_root({})


def test_formal_archive_launch_writes_manifest_and_started_only_receipt(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    archive_root = tmp_path / "shared" / "campaign-archives"
    monkeypatch.setenv("MEMDIST_ARCHIVE_ROOT", str(archive_root))
    monkeypatch.setenv("MEMDIST_ARCHIVE_JOB_ID", "formal/job 1")
    monkeypatch.setattr("memdist.cli.socket.gethostname", lambda: "node-7")
    calls: list[tuple[list[str], dict[str, object]]] = []

    class Process:
        pid = 4321

        @staticmethod
        def wait(*, timeout: int) -> None:
            raise subprocess.TimeoutExpired("sidecar", timeout)

    def fake_popen(command: list[str], **kwargs: object) -> Process:
        calls.append((command, kwargs))
        return Process()

    monkeypatch.setattr("memdist.cli.subprocess.Popen", fake_popen)
    runtime_dir = tmp_path / "run-runtime"
    runtime_dir.mkdir()
    config_path = tmp_path / "formal.yaml"
    config_path.write_text("benchmark: alfworld\n", encoding="utf-8")
    config = SimpleNamespace(output_dir=tmp_path / "run", runtime_dir=runtime_dir)
    receipt = _start_artifact_archive(
        config,
        campaign_started_at="2026-09-20T06:00:00+00:00",
        config_path=config_path,
    )

    manifest_path = runtime_dir / "artifact-archive-manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    # A wheel must never capture the rest of site-packages in the archive.
    package_root = Path(memdist.__file__).resolve().parent.parent
    checkout = Path(__file__).resolve().parents[1]
    if package_root == checkout / "python":
        sources = [{"path": str(package_root), "kind": "source", "label": "source-python"}]
        configs = checkout / "configs"
    else:
        sources = [
            {"path": str(package_root / name), "kind": "source", "label": f"source-{name}"}
            for name in ("memdist", "memrl")
        ]
        configs = Path(sys.prefix) / "share/memdist/configs"
    for benchmark in ("alfworld", "webshop", "scienceworld", "automationbench"):
        assert (configs / benchmark / "qwen35-9b.yaml").is_file()
    assert manifest == {
        "archive_dir": str(archive_root / "node-7" / "formal_job_1"),
        "job_id": "formal_job_1",
        "node": "node-7",
        "started_at": "2026-09-20T06:00:00+00:00",
        "sqlite_backup_timeout_seconds": 120,
        "max_record_file_bytes": 32 * 1024 * 1024,
        "sources": [
            {"path": str(tmp_path / "run"), "kind": "records", "label": "campaign"},
            {
                "path": str(runtime_dir / "logs"),
                "kind": "records",
                "label": "runtime-logs",
            },
            *sources,
            {
                "path": str(configs),
                "kind": "source",
                "label": "configs",
            },
            {"path": str(config_path), "kind": "file", "label": "launch-config"},
            {
                "path": str(manifest_path),
                "kind": "file",
                "label": "archive-manifest",
            },
            {
                "path": str(runtime_dir / "artifact-archive-launch.json"),
                "kind": "file",
                "label": "archive-launch",
            },
            {
                "path": str(runtime_dir / "artifact-archive-sidecar.log"),
                "kind": "file",
                "label": "archive-log",
            },
        ],
    }
    assert calls[0][0][-4:] == [
        "--manifest",
        str(manifest_path),
        "--interval-seconds",
        "300",
    ]
    assert calls[0][1]["start_new_session"] is True
    assert receipt["status"] == "sidecar_started_only"
    assert receipt["startup_check"] == "process_alive_after_1_second"
    assert receipt["archive_success"] is False
    assert receipt["storage_scope"] == (
        "essential_records_source_configs_logs_no_large_artifacts"
    )
    assert json.loads(
        (runtime_dir / "artifact-archive-launch.json").read_text(encoding="utf-8")
    ) == receipt


def test_formal_archive_launch_rejects_immediate_sidecar_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MEMDIST_ARCHIVE_ROOT", str(tmp_path / "archive"))

    class Process:
        pid = 9

        @staticmethod
        def wait(*, timeout: int) -> int:
            return 2

    monkeypatch.setattr("memdist.cli.subprocess.Popen", lambda *args, **kwargs: Process())
    runtime_dir = tmp_path / "runtime"
    runtime_dir.mkdir()
    config = SimpleNamespace(output_dir=tmp_path / "run", runtime_dir=runtime_dir)
    with pytest.raises(RuntimeError, match="exited during launch"):
        _start_artifact_archive(
            config,
            campaign_started_at="2026-09-20T06:00:00+00:00",
            config_path=tmp_path / "formal.yaml",
        )

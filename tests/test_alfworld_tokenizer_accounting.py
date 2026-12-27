"""Exact served-tokenizer accounting for ALFWorld Memory injection."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path

import pytest

from memrl.experiment.resources import DeploymentSpec, ResolvedDeployment
from memrl.runners.alfworld import _load_memory_tokenizer
from memrl.runtimes.openai_profile import CredentialBroker


def _deployment(index: int) -> ResolvedDeployment:
    return ResolvedDeployment(
        deployment_id=f"policy_gpu{index}_v1",
        spec=DeploymentSpec(
            endpoint=f"http://127.0.0.1:{18200 + index}/v1",
            model_id="Qwen2.5-3B-Instruct",
            credential_id="local-key",
            tensor_parallel_size=1,
            context_length=32768,
            default_max_tokens=512,
            reasoning_parser="none",
            tool_call_parser="none",
        ),
        entry_sha256=f"{index + 1:064x}",
        registry_sha256="f" * 64,
    )


class _Response(BytesIO):
    def __enter__(self):  # type: ignore[no-untyped-def]
        return self

    def __exit__(self, *args):  # type: ignore[no-untyped-def]
        self.close()


def _broker(tmp_path: Path) -> CredentialBroker:
    secrets = tmp_path / "credentials"
    secrets.mkdir()
    (secrets / "local-key").write_text("test-policy-secret")
    return CredentialBroker(secrets)


def test_served_tokenizer_is_exact_round_robin_and_bound_to_deployments(
    monkeypatch, tmp_path: Path
) -> None:
    requested: list[tuple[str, dict[str, object]]] = []

    def urlopen(request, timeout):  # type: ignore[no-untyped-def]
        assert timeout == 30
        assert request.get_header("Authorization") == "Bearer test-policy-secret"
        body = json.loads(request.data)
        requested.append((request.full_url, body))
        if "messages" in body:
            assert body["chat_template_kwargs"] == {"enable_thinking": False}
            text = body["messages"][0]["content"]
            tokens = [999, *range(len(text))]
        else:
            text = body["prompt"]
            tokens = list(range(len(text)))
        return _Response(json.dumps({"tokens": tokens, "count": len(tokens)}).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    counter, binding = _load_memory_tokenizer(
        [_deployment(0), _deployment(1)], credential_broker=_broker(tmp_path)
    )

    assert binding["accounting_schema"] == (
        "sglang_served_tokenizer_and_single_user_chat_exact/v2"
    )
    identity = binding["identity"]
    assert identity["replicas_verified"] == 2  # type: ignore[index]
    assert len(identity["probes"]) == 4  # type: ignore[index]
    assert len(identity["token_ids_sha256"]) == 64  # type: ignore[index]
    assert counter.count_tokens("abc") == 3
    assert counter.count_user_message_tokens("xy") == 3
    assert [url for url, _ in requested[-2:]] == [
        "http://127.0.0.1:18200/v1/tokenize",
        "http://127.0.0.1:18201/v1/tokenize",
    ]
    assert requested[-2][1] == {"model": "Qwen2.5-3B-Instruct", "prompt": "abc"}
    assert requested[-1][1]["messages"] == [{"role": "user", "content": "xy"}]


def test_served_tokenizer_rejects_malformed_count(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        "urllib.request.urlopen",
        lambda request, timeout: _Response(b'{"tokens":[1,2],"count":1}'),
    )
    with pytest.raises(ValueError, match="tokenizer identity probe failed"):
        _load_memory_tokenizer([_deployment(0)], credential_broker=_broker(tmp_path))


def test_served_tokenizer_rejects_equal_counts_with_different_token_ids(
    monkeypatch, tmp_path: Path
) -> None:
    def urlopen(request, timeout):  # type: ignore[no-untyped-def]
        del timeout
        body = json.loads(request.data)
        offset = 10 if ":18201/" in request.full_url else 0
        text = (
            body["messages"][0]["content"] if "messages" in body else body["prompt"]
        )
        tokens = [offset + index for index, _ in enumerate(text)]
        return _Response(json.dumps({"tokens": tokens, "count": len(tokens)}).encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(ValueError, match="different tokenizer identities"):
        _load_memory_tokenizer(
            [_deployment(0), _deployment(1)], credential_broker=_broker(tmp_path)
        )

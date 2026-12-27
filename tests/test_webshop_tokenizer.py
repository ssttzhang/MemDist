from __future__ import annotations

import io
from types import SimpleNamespace

from memrl.runners.webshop import _SGLangTokenizer
from memrl.runtimes.openai_profile import CredentialBroker


def test_webshop_tokenizer_authenticates_with_deployment_credential(
    tmp_path, monkeypatch  # type: ignore[no-untyped-def]
) -> None:
    credentials = tmp_path / "credentials"
    credentials.mkdir(mode=0o700)
    secret_file = credentials / "policy.key"
    secret_file.write_text("fixture-secret", encoding="utf-8")
    secret_file.chmod(0o600)
    deployment = SimpleNamespace(
        spec=SimpleNamespace(
            endpoint="http://127.0.0.1:18035/v1",
            model_id="policy-model",
            credential_id="policy.key",
        )
    )
    observed: dict[str, str | None] = {}

    def urlopen(request, timeout):  # type: ignore[no-untyped-def]
        observed["authorization"] = request.get_header("Authorization")
        observed["url"] = request.full_url
        assert timeout == 30
        return io.BytesIO(b'{"count":2,"tokens":[1,2]}')

    monkeypatch.setattr("memrl.runners.webshop.urllib.request.urlopen", urlopen)
    tokenizer = _SGLangTokenizer(
        [deployment],  # type: ignore[list-item]
        credential_broker=CredentialBroker(credentials),
    )

    assert tokenizer.count_tokens("two tokens") == 2
    assert observed == {
        "authorization": "Bearer fixture-secret",
        "url": "http://127.0.0.1:18035/v1/tokenize",
    }

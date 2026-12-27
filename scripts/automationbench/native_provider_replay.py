"""Explicit, exact provider-prefix replay; no provider call is made by this module.

Construct only when a replay path was explicitly supplied. At capture_send, call
response_for(index, injected_body, transported_request) before original_send;
None means the prefix is consumed and the normal live tail is permitted. Always
call assert_consumed() before accepting the episode result. ReplayOnlyComplete
is a diagnostic stop, never a completed/scored episode. Metadata belongs in local
capture records only, never in the model request body.
"""
from __future__ import annotations

import json
from pathlib import Path


class ProviderReplayError(RuntimeError):
    """Invalid source, mismatched request, or incomplete replay (never fallback)."""


class ReplayOnlyComplete(ProviderReplayError):
    """All saved responses consumed; diagnostic mode forbids a new live request."""


def _difference(expected, actual, path="$"):
    if type(expected) is not type(actual):
        return f"{path}: type {type(expected).__name__} != {type(actual).__name__}"
    if isinstance(expected, dict):
        if expected.keys() != actual.keys():
            missing = sorted(expected.keys() - actual.keys())
            extra = sorted(actual.keys() - expected.keys())
            return f"{path}: missing keys {missing!r}, extra keys {extra!r}"
        for key in expected:
            difference = _difference(expected[key], actual[key], f"{path}[{key!r}]")
            if difference:
                return difference
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}: list length {len(expected)} != {len(actual)}"
        for index, (left, right) in enumerate(zip(expected, actual)):
            difference = _difference(left, right, f"{path}[{index}]")
            if difference:
                return difference
    elif expected != actual:
        # Do not print full model bodies or tool payloads into exception logs.
        return f"{path}: unequal values"
    return None


def _reject_constant(value):
    raise ValueError(f"Non-JSON numeric constant: {value}")


class ProviderPrefixReplay:
    def __init__(self, path, *, no_live=False):
        self.source = str(Path(path).resolve())
        self.no_live = bool(no_live)
        self.consumed = 0
        self._failure = None
        self._stop = None
        self._rows = []
        try:
            with open(self.source, encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, 1):
                    if not line.strip():
                        raise ValueError(f"blank exchange at line {line_number}")
                    row = json.loads(line, parse_constant=_reject_constant)
                    expected_index = len(self._rows) + 1
                    if not isinstance(row, dict):
                        raise ValueError(f"line {line_number} is not an object")
                    if type(row.get("index")) is not int or row["index"] != expected_index:
                        raise ValueError(f"noncontiguous index at line {line_number}; expected {expected_index}")
                    if type(row.get("http_status")) is not int or row["http_status"] != 200:
                        raise ValueError(f"exchange {expected_index} is not successful HTTP 200")
                    if "error" in row or "error_kind" in row:
                        raise ValueError(f"exchange {expected_index} contains an error")
                    if not isinstance(row.get("request"), dict) or not isinstance(row.get("response"), dict):
                        raise ValueError(f"exchange {expected_index} lacks original request/response objects")
                    self._rows.append(row)
            if not self._rows:
                raise ValueError("empty replay prefix")
        except (OSError, ValueError, TypeError) as error:
            raise ProviderReplayError(f"Invalid replay source {self.source}: {error}") from error

    @property
    def terminal_error(self):
        """Original fatal mismatch or replay-only stop, even if SDK wraps it."""
        return self._failure or self._stop

    @property
    def total(self):
        return len(self._rows)

    def _fail(self, message):
        self._failure = ProviderReplayError(message)
        raise self._failure

    def response_for(self, index, body, transported_request):
        """Return saved HTTP response, or None for an authorized live tail.

        Index is the actual capture exchange counter, including live requests.
        A failed comparison permanently invalidates this replay object so retry
        logic cannot accidentally exhaust the saved prefix and sample again.
        """
        if self._failure is not None:
            raise self._failure
        if self._stop is not None:
            raise self._stop
        if type(index) is not int or index < 1:
            self._fail(f"Invalid replay exchange index {index!r}")
        if self.consumed < self.total:
            expected_index = self.consumed + 1
            if index != expected_index:
                self._fail(f"Replay index {index} != next saved index {expected_index}")
            row = self._rows[self.consumed]
            difference = _difference(row["request"], body)
            if difference:
                self._fail(f"Replay request mismatch at exchange {index}: {difference}")
            response = self.create_response(row["response"], transported_request)
            self.consumed += 1
            return response
        if index <= self.total:
            self._fail(f"Replay index {index} repeated after prefix was consumed")
        if self.no_live:
            self._stop = ReplayOnlyComplete(
                f"Replay-only prefix consumed ({self.total}); live exchange {index} forbidden")
            raise self._stop
        return None

    @staticmethod
    def create_response(response_json, transported_request):
        # Import only when constructing a response; source inspection needs stdlib only.
        import httpx
        return httpx.Response(
            status_code=200,
            content=json.dumps(response_json, ensure_ascii=False, allow_nan=False).encode("utf-8"),
            headers={"content-type": "application/json"},
            request=transported_request,
        )

    def metadata(self, index):
        """Local-only provenance for a successfully replayed exchange."""
        if type(index) is not int or not 1 <= index <= self.consumed:
            raise ProviderReplayError(f"Exchange {index!r} has not been replayed")
        return {"replay_source": self.source, "replay_index": index}

    def assert_consumed(self):
        if self._failure is not None:
            raise self._failure
        if self.consumed != self.total:
            self._fail(f"Replay prefix not consumed: {self.consumed}/{self.total}")

from __future__ import annotations

from datetime import timedelta

import pytest

from memdist.sft.probe import (
    _PROCESS_GROUP_TIMEOUT_SECONDS_ENV,
    _checkpoint_process_group,
    _process_group_timeout,
)
from memdist.sft.qwen35_moe_dcp_resume import (
    MOE_DCP_PROCESS_GROUP_TIMEOUT,
    _moe_dcp_process_group_timeout,
)


def test_moe_resume_scopes_the_two_hour_timeout_to_its_entry_point(monkeypatch):
    monkeypatch.delenv(_PROCESS_GROUP_TIMEOUT_SECONDS_ENV, raising=False)
    with _moe_dcp_process_group_timeout():
        assert _process_group_timeout() == MOE_DCP_PROCESS_GROUP_TIMEOUT
        assert int(MOE_DCP_PROCESS_GROUP_TIMEOUT.total_seconds()) == 2 * 60 * 60
    assert _process_group_timeout() is None


def test_checkpoint_gloo_group_receives_the_moe_timeout(monkeypatch):
    calls: list[dict[str, object]] = []

    class Distributed:
        def new_group(self, **kwargs):
            calls.append(kwargs)
            return "gloo-group"

        def destroy_process_group(self, group):
            assert group == "gloo-group"

    class Torch:
        distributed = Distributed()

    monkeypatch.setenv(_PROCESS_GROUP_TIMEOUT_SECONDS_ENV, "7200")
    with _checkpoint_process_group(Torch(), distributed=True) as group:
        assert group == "gloo-group"
    assert calls == [{"backend": "gloo", "timeout": timedelta(hours=2)}]


def test_process_group_timeout_rejects_invalid_values():
    with pytest.raises(ValueError, match="positive number"):
        _process_group_timeout({"MEMDIST_SFT_PROCESS_GROUP_TIMEOUT_SECONDS": "nope"})
    with pytest.raises(ValueError, match="positive number"):
        _process_group_timeout({"MEMDIST_SFT_PROCESS_GROUP_TIMEOUT_SECONDS": "0"})

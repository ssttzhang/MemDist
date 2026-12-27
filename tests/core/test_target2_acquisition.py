from __future__ import annotations

import hashlib
from argparse import Namespace

from memdist.benchmarks.memrl import MemRLBatchResult
from memdist.benchmarks.memrl_campaign import _acquisition_strategy
from memdist.contracts import SFTExample, SFTMessage
from memdist.core.acquisition import (
    PassKCheckpoint,
    PassKPhase,
    normalized_action_sequence,
)
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _trajectory(case_id: str, attempt: int) -> FullTrajectorySFTRecord:
    action = "search[apple]" if attempt == 0 else "click[item-1]"
    return FullTrajectorySFTRecord(
        record_id=_digest(f"record:{case_id}:{attempt}"),
        suite_id="webshop",
        task_family="webshop",
        case_id=case_id,
        source_run_id=_digest(f"run:{attempt}"),
        source_episode_id=_digest(f"episode:{case_id}:{attempt}"),
        source_epoch_index=attempt,
        outcome="pass",
        source_memory_context_removed=True,
        source_raw_response_sha256=(_digest(f"raw:{case_id}:{attempt}"),),
        messages=(
            ChatMessage(role="user", content="shop for an apple"),
            ChatMessage(
                role="assistant",
                content=f"<think>attempt {attempt}</think><action>{action}</action>",
            ),
        ),
    )


class _Session:
    def __init__(self) -> None:
        self.calls: list[tuple[tuple[str, ...], int]] = []

    def execute_attempts(
        self,
        backend,
        model_id,
        case_ids,
        memory_access,
        purpose,
        *,
        attempts,
        attempt_offset,
        successful_only,
    ) -> MemRLBatchResult:
        del backend, model_id
        assert memory_access == "read_only"
        assert purpose == "acquisition"
        assert attempts == 1
        assert successful_only is True
        self.calls.append((case_ids, attempt_offset))
        return MemRLBatchResult(
            run={},
            trajectories=tuple(_trajectory(case_id, attempt_offset) for case_id in case_ids),
        )


class _Adapter:
    def discovery_cases(self, data_index: int) -> tuple[str, ...]:
        assert data_index == 0
        return ("webshop:train:000001", "webshop:train:000002")

    def to_sft_examples(self, trajectories) -> tuple[SFTExample, ...]:
        return tuple(
            SFTExample(
                context=(SFTMessage(role="user", content=record.messages[0].content),),
                target=record.messages[1].content,
                trajectory_id=record.record_id,
                decision_index=0,
            )
            for record in trajectories
        )


def test_target2_strategy_is_success_only_adaptive_and_writes_a_plain_receipt() -> None:
    session = _Session()
    strategy = _acquisition_strategy(Namespace(sft_acquisition="target2"), session)

    acquisition = strategy(_Adapter(), model_id="model", data_index=0)

    assert session.calls == [
        (("webshop:train:000001", "webshop:train:000002"), 0),
        (("webshop:train:000001", "webshop:train:000002"), 1),
    ]
    assert len(acquisition.examples) == 4
    assert acquisition.rollout is None
    assert acquisition.receipt == {
        "strategy": "target2",
        "success_only": True,
        "initial_attempts": 5,
        "max_attempts": 10,
        "attempts_executed": 2,
        "target_diverse_per_case": 2,
        "min_action_distance": 0.1,
        "requested_cases": 2,
        "rollout_episodes": 4,
        "coverage_at_initial_k": 2,
        "coverage_at_max_k": 2,
        "failed_at_max_k": 0,
        "observed_successful_trajectories": 4,
        "selected_trajectories": 4,
        "selected_cases": 2,
        "selected_policy_decisions": 4,
        "selected_trajectories_per_case": {"2": 2},
        "phases": (
            {
                "attempt_offset": 0,
                "attempts": 1,
                "requested_cases": 2,
                "successful_trajectories": 2,
            },
            {
                "attempt_offset": 1,
                "attempts": 1,
                "requested_cases": 2,
                "successful_trajectories": 2,
            },
        ),
    }


def test_target2_case_chunk_does_not_follow_runtime_episode_batch_size(monkeypatch) -> None:
    """The runner can use eight concurrent episodes without 8-case restarts."""
    captured: dict[str, object] = {}

    def fake_acquire(session, **kwargs):
        del session
        captured.update(kwargs)
        phase = PassKPhase(
            attempt_offset=0,
            attempts=1,
            requested_case_ids=(),
            successful_trajectories=(),
        )
        checkpoint = PassKCheckpoint(
            attempt_milestone=5,
            attempts_executed=1,
            rollout_episodes=0,
            successful_case_ids=(),
            failed_case_ids=(),
            selected_trajectories=(),
            needs_more_case_ids=(),
        )
        return type(
            "Result",
            (),
            {
                "selected_trajectories": (),
                "phases": (phase,),
                "successful_case_ids": (),
                "failed_case_ids": (),
                "successful_trajectories": (),
                "initial_k_checkpoint": checkpoint,
                "observed_successful_trajectories": 0,
            },
        )()

    class _DiversitySpec:
        receipt_label = "benchmark_canonical_distance"
        threshold_receipt_key = "min_benchmark_distance"

        def trajectory_distance(self, left, right):
            del left, right
            return 0.25

    class _SpecAdapter(_Adapter):
        acquisition_diversity = _DiversitySpec()

    monkeypatch.setattr("memdist.benchmarks.memrl_campaign.acquire_successful_passk", fake_acquire)
    args = Namespace(sft_acquisition="target2", episode_batch_size=8)
    acquisition = _acquisition_strategy(args, _Session())(
        _SpecAdapter(), model_id="model", data_index=0
    )

    assert captured["case_batch_size"] == 64
    assert captured["trajectory_distance"](None, None) == 0.25
    assert acquisition.receipt["diversity"] == "benchmark_canonical_distance"
    assert acquisition.receipt["min_benchmark_distance"] == 0.1
    assert "min_action_distance" not in acquisition.receipt


def test_webshop_diversity_uses_action_xml_not_free_form_thought() -> None:
    first = _trajectory("webshop:train:000001", 0)
    same_action = _trajectory("webshop:train:000001", 9).model_copy(
        update={
            "messages": (
                first.messages[0],
                ChatMessage(
                    role="assistant",
                    content=(
                        "<think>a completely different explanation</think>"
                        "<action>search[apple]</action>"
                    ),
                ),
            )
        }
    )

    assert normalized_action_sequence(first) == ("search[apple]",)
    assert normalized_action_sequence(same_action) == normalized_action_sequence(first)

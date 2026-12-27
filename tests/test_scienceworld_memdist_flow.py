"""ScienceWorld must reuse one 512-case batch inside the REAL MemDist core."""

from dataclasses import dataclass, field

from memdist.benchmarks.scienceworld.adapter import ScienceWorldAdapter
from memdist.benchmarks.scienceworld.sft_data import scienceworld_to_sft_examples
from memdist.benchmarks.webshop.score_acceptance import paired_task_score_acceptance
from memdist.contracts import CaseOutcomes, RolloutBatch, TrainingCheckpoint
from memdist.core.campaign import run_outer
from memdist.core.outer_loop import initial_state
from memdist.core.paired_advantage import acquire_paired_advantage
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord


@dataclass
class Fixture:
    teacher_ready_at: int = 5
    discovery: list = field(default_factory=list)
    teacher_checks: list = field(default_factory=list)
    acquisition: list = field(default_factory=list)
    training_examples: list = field(default_factory=list)

    def batch(self, cases, score, *, records=()):
        return RolloutBatch(
            outcomes=CaseOutcomes(case_ids=cases, passed=tuple(score >= 100 for _ in cases)),
            trajectories=tuple(records),
            metrics={
                "task_scores": tuple((score + 100) / 200 for _ in cases),
                "native_task_scores": tuple(score for _ in cases),
                "normalized_task_scores": tuple(score / 100 for _ in cases),
            },
            memory_entries=len(self.discovery) * 512,
        )

    def execute(self, model, cases, access, purpose):
        if purpose == "discovery":
            assert access == "read_write"
            self.discovery.append(cases)
            return self.batch(cases, 0)
        if purpose == "teacher":
            self.teacher_checks.append((len(self.discovery), access))
            return self.batch(
                cases,
                20 if access == "read_only" and len(self.discovery) >= self.teacher_ready_at else 0,
            )
        assert purpose == "student" and access == "none" and model == "student"
        return self.batch(cases, 30)

    def acquire(self, model, cases, access, attempt):
        self.acquisition.append((cases, access, attempt))
        if access == "none":
            return self.batch(cases, 0)
        records = [
            FullTrajectorySFTRecord(
                record_id=f"{index:064x}",
                suite_id="scienceworld-text",
                task_family="fixture",
                case_id=case,
                source_run_id="1" * 64,
                source_episode_id=f"{index:064x}",
                source_epoch_index=0,
                outcome="pass",
                source_memory_context_removed=True,
                source_raw_response_sha256=("a" * 64,),
                native_messages=True,
                decision_contexts=(
                    (
                        ChatMessage(role="user", content="Current observation"),
                        ChatMessage(role="assistant", content="Action: look around"),
                    ),
                ),
                decision_tools=((),),
            )
            for index, case in enumerate(cases)
        ]
        return self.batch(cases, 100, records=records)

    def train(self, *, base_model_id, examples, checkpoint_epochs):
        assert base_model_id == "base"
        assert tuple(checkpoint_epochs) == (5, 7, 9, 11)
        self.training_examples.extend(examples)
        yield TrainingCheckpoint(epoch=5, model_id="student")


def execute_fixture(teacher_ready_at):
    fixture = Fixture(teacher_ready_at)
    cases = tuple(f"sciworld_{i}" for i in range(512))
    adapter = ScienceWorldAdapter(
        discovery_batches=(cases, tuple(f"sciworld_{i}" for i in range(512, 1024))),
        control_panel=("sciworld_2000",),
        test_panel=("sciworld_2100",),
        execute=fixture.execute,
        execute_acquisition=fixture.acquire,
        convert_to_sft=scienceworld_to_sft_examples,
        apply_memory_carry=lambda carry: None,
    )
    result = run_outer(
        initial_state(base_model_id="base"),
        adapter=adapter,
        trainer=fixture,
        acquisition_strategy=acquire_paired_advantage,
        acceptance_evaluator=paired_task_score_acceptance,
        reuse_teacher_baseline=False,
    )
    return fixture, cases, result


def test_same_512_repeated_five_times_before_teacher_awt_and_student():
    fixture, cases, result = execute_fixture(5)
    assert fixture.discovery == [cases] * 5
    assert fixture.teacher_checks == [(5, "none"), (5, "read_only")]
    assert fixture.acquisition == [(cases, "none", 0), (cases, "read_only", 0)]
    assert len(fixture.training_examples) == 512
    assert result.result.outcome == "STUDENT_ACCEPTED"


def test_teacher_rechecks_at_five_six_seven_without_resampling_train():
    fixture, cases, result = execute_fixture(7)
    assert fixture.discovery == [cases] * 7
    assert fixture.teacher_checks == [
        (5, "none"),
        (5, "read_only"),
        (6, "read_only"),
        (7, "read_only"),
    ]
    assert result.result.outcome == "STUDENT_ACCEPTED"

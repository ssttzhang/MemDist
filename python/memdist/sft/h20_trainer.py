"""Full-parameter FSDP SFT block used by the campaign runner."""

from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from memdist.contracts import SFTExample
from memdist.contracts.base import RECORD_NAMESPACE
from memdist.contracts.sft import NativeSFTExample
from memdist.sft.native import NativeTrajectory
from memdist.sft.records import ChatMessage, FullTrajectorySFTRecord


def _digest(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def write_training_examples(path: Path, examples: Sequence[SFTExample]) -> int:
    """Write policy decisions grouped by their source rollout trajectory."""

    if any(isinstance(native_example, NativeSFTExample) for native_example in examples):
        native = [
            native_example
            for native_example in examples
            if isinstance(native_example, NativeSFTExample)
        ]
        if len(native) != len(examples):
            raise ValueError("native and legacy examples need separate training datasets")
        groups_native: dict[tuple[str, str], list[NativeSFTExample]] = {}
        for native_example in native:
            assert native_example.decision is not None
            native_decision = native_example.decision
            groups_native.setdefault(
                (native_decision.source_run_id, native_decision.source_episode_id), []
            ).append(native_example)
        lines: list[str] = []
        for native_group in groups_native.values():
            native_decisions = tuple(
                native_example.decision
                for native_example in sorted(
                    native_group, key=lambda native_example: native_example.decision_index
                )
                if native_example.decision is not None
            )
            NativeTrajectory(decisions=native_decisions)
            lines.extend(
                native_decision.model_dump_json() + "\n" for native_decision in native_decisions
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(lines), encoding="utf-8")
        return len(groups_native)

    records: list[FullTrajectorySFTRecord] = []
    groups: dict[str, list[SFTExample]] = {}
    for example_index, example in enumerate(examples):
        group = example.trajectory_id or f"ungrouped:{example_index}"
        groups.setdefault(group, []).append(example)

    for index, (trajectory_id, decisions) in enumerate(groups.items()):
        decisions.sort(key=lambda example: example.decision_index)
        memory_removed_values = {
            example.source_memory_context_removed for example in decisions
        }
        if len(memory_removed_values) != 1:
            raise ValueError(
                "one trajectory cannot mix source_memory_context_removed evidence"
            )
        source_memory_context_removed = memory_removed_values.pop()
        if any(example.native_messages for example in decisions):
            if not all(example.native_messages for example in decisions):
                raise ValueError("one trajectory cannot mix native and serialized decisions")
            source = _digest(
                {
                    "trajectory_id": trajectory_id,
                    "decisions": [asdict(x) for x in decisions],
                }
            )
            contexts = tuple(
                (
                    *(ChatMessage(**asdict(message)) for message in example.context),
                    ChatMessage(
                        role="assistant",
                        content=example.target,
                        tool_calls=example.target_tool_calls,
                    ),
                )
                for example in decisions
            )
            records.append(
                FullTrajectorySFTRecord(
                    record_id=source,
                    suite_id=RECORD_NAMESPACE,
                    task_family="policy_trajectory",
                    case_id=f"trajectory:{index}",
                    source_run_id=source,
                    source_episode_id=source,
                    source_epoch_index=0,
                    outcome="pass",
                    source_memory_context_removed=source_memory_context_removed,
                    source_raw_response_sha256=tuple(
                        _digest(
                            {
                                "content": example.target,
                                "tool_calls": example.target_tool_calls,
                            }
                        )
                        for example in decisions
                    ),
                    native_messages=True,
                    decision_contexts=contexts,
                    decision_tools=tuple(example.tools for example in decisions),
                )
            )
            continue
        if any(example.target_tool_calls or example.tools for example in decisions):
            raise ValueError("tool supervision requires native_messages=True")
        if any(
            len(example.context) != 1
            or example.context[0].role != "user"
            or any(
                message.tool_calls or message.tool_call_id or message.name
                for message in example.context
            )
            for example in decisions
        ):
            raise ValueError("Qwen SFT currently expects one serialized user context")
        identity = {
            "index": index,
            "trajectory_id": trajectory_id,
            "source_memory_context_removed": source_memory_context_removed,
            "decisions": [
                {
                    "context": example.context[0].content,
                    "target": example.target,
                }
                for example in decisions
            ],
        }
        source = _digest(identity)
        messages = tuple(
            message
            for example in decisions
            for message in (
                ChatMessage(role="user", content=example.context[0].content),
                ChatMessage(role="assistant", content=example.target),
            )
        )
        records.append(
            FullTrajectorySFTRecord(
                record_id=source,
                suite_id=RECORD_NAMESPACE,
                task_family="policy_trajectory",
                case_id=f"trajectory:{index}",
                source_run_id=source,
                source_episode_id=source,
                source_epoch_index=0,
                outcome="pass",
                source_memory_context_removed=source_memory_context_removed,
                source_raw_response_sha256=tuple(_digest(example.target) for example in decisions),
                messages=messages,
            )
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(record.model_dump_json() + "\n" for record in records),
        encoding="utf-8",
    )
    return len(records)


@dataclass
class H20TrainingBlock:
    """Continue one optimizer trajectory between requested student epochs."""

    script: Path
    root: Path
    python: Path
    stop_inference: Callable[[], None]
    gpus: str = "0,1,2,3,4,5,6,7"
    max_length: int = 2048
    learning_rate: float = 4e-6
    master_port: int = 29823
    dry_run: bool = False
    parameter_storage_dtype: str = "bf16"
    causal_conv_backend: str = "auto"
    seed: int | None = None
    _training_state: Path | None = field(default=None, init=False)
    _block_index: int = field(default=0, init=False)

    def __call__(
        self,
        model_id: str,
        examples: Sequence[SFTExample],
        completed_epoch: int,
        target_epoch: int,
    ) -> str:
        if completed_epoch == 0:
            self._training_state = None
        self._block_index += 1
        block = self.root / f"block-{self._block_index:02d}-epoch-{target_epoch:02d}"
        dataset = block / "policy-decisions.jsonl"
        output = block / "training"
        next_state = block / "training-state"
        trajectory_count = write_training_examples(dataset, examples)
        self.stop_inference()
        epochs = target_epoch - completed_epoch
        world_size = len(self.gpus.split(","))
        steps_per_epoch = math.ceil(trajectory_count / world_size)
        environment = os.environ.copy()
        environment.update(
            {
                "PYBIN": str(self.python),
                "MODEL_PATH": model_id,
                "TRAIN_DATA": str(dataset),
                "OUTPUT_DIR": str(output),
                "SFT_GPUS": self.gpus,
                "TRAINING_EPOCHS": str(epochs),
                "START_EPOCH": str(completed_epoch),
                "GLOBAL_TOTAL_EPOCHS": "11",
                "MAX_STEPS": str(steps_per_epoch * epochs),
                "MAX_LENGTH": str(self.max_length),
                "LEARNING_RATE": str(self.learning_rate),
                "MASTER_PORT": str(self.master_port),
                "TRAINING_STATE_OUTPUT": str(next_state),
                "DECISION_MICROBATCH_SIZE": "1",
                "PARAMETER_STORAGE_DTYPE": self.parameter_storage_dtype,
                "SFT_CAUSAL_CONV_BACKEND": self.causal_conv_backend,
            }
        )
        if self.seed is not None:
            environment["SEED"] = str(self.seed)
        if self._training_state is not None:
            environment["RESUME_TRAINING_STATE"] = str(self._training_state)
        subprocess.run(
            ["bash", str(self.script), "dry-run" if self.dry_run else "run"],
            check=True,
            env=environment,
        )
        if not self.dry_run:
            self._training_state = next_state
        return str(output / "checkpoint-final")

"""Qwen3.5 MoE-only entry point repairing PyTorch 2.9 DCP load templates.

This entry point is only for an exact optimizer-state continuation and is
selected by the generic ``memdist.runtime.train`` launcher in place of
``memdist.sft.trainer``.  It also scopes the MoE continuation's distributed
process-group timeout to the trainer invocation.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any


_MOE_DCP_PROCESS_GROUP_TIMEOUT_SECONDS_ENV = "MEMDIST_SFT_PROCESS_GROUP_TIMEOUT_SECONDS"
MOE_DCP_PROCESS_GROUP_TIMEOUT = timedelta(hours=2)


@contextmanager
def _moe_dcp_process_group_timeout() -> Iterator[None]:
    """Enable the campaign's NCCL/Gloo timeout only for this MoE resume entry point."""

    name = _MOE_DCP_PROCESS_GROUP_TIMEOUT_SECONDS_ENV
    previous = os.environ.get(name)
    os.environ[name] = str(int(MOE_DCP_PROCESS_GROUP_TIMEOUT.total_seconds()))
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


def _optimizer_parameters(optimizer: Any) -> list[Any]:
    return [parameter for group in optimizer.param_groups for parameter in group["params"]]


def _complete_adamw_state(optimizer: Any, *, torch: Any, original_init: Any) -> int:
    """Initialize only missing AdamW parameter states without advancing existing state."""

    if type(optimizer) is not torch.optim.AdamW:
        return 0
    parameters = [
        parameter
        for parameter in _optimizer_parameters(optimizer)
        if parameter.requires_grad
    ]
    missing = [parameter for parameter in parameters if not optimizer.state.get(parameter)]
    if not missing:
        return 0
    if len(missing) == len(parameters) and not optimizer.state:
        original_init(optimizer)
        return len(missing)
    if any(parameter.grad is not None for parameter in missing):
        raise RuntimeError("MoE DCP resume found a missing AdamW state after gradients existed")

    temporary_groups: list[dict[str, Any]] = []
    missing_ids = {id(parameter) for parameter in missing}
    for group in optimizer.param_groups:
        group_missing = [parameter for parameter in group["params"] if id(parameter) in missing_ids]
        if group_missing:
            temporary_group = {
                key: value for key, value in group.items() if key not in {"params", "initial_lr"}
            }
            temporary_group["params"] = group_missing
            temporary_groups.append(temporary_group)

    temporary = torch.optim.AdamW(temporary_groups)
    original_init(temporary)
    absent = [parameter for parameter in missing if not temporary.state.get(parameter)]
    if absent:
        raise RuntimeError(
            f"PyTorch did not initialize {len(absent)} missing AdamW parameter states"
        )
    for parameter in missing:
        optimizer.state[parameter] = temporary.state[parameter]
    return len(missing)


def _loaded_adamw_step_summary(
    model: Any, optimizer: Any, *, torch: Any
) -> dict[str, Any]:
    """Validate resharded FSDP1 AdamW state without requiring it on empty shards.

    Under Torch 2.9.1 FSDP1 ``use_orig_params=True``, an original parameter that
    is not owned by the current rank is exposed as a size-zero tensor. Optimizer
    state is therefore required only for non-empty local shards. Canonical model
    name/order signatures and ownership masks are reduced across ranks to prove
    that those local shards cover every logical trainable parameter globally.
    """

    if type(optimizer) is not torch.optim.AdamW:
        raise RuntimeError("Qwen3.5 MoE recovery expected exactly torch.optim.AdamW")
    model_names = {
        id(parameter): name
        for name, parameter in model.named_parameters(remove_duplicate=True)
    }
    parameters: list[Any] = []
    parameter_names: list[str] = []
    required_by_parameter_id: dict[int, set[str]] = {}
    seen_parameter_ids: set[int] = set()
    local_errors: list[str] = []
    for group in optimizer.param_groups:
        required = {"step", "exp_avg", "exp_avg_sq"}
        if group.get("amsgrad", False):
            required.add("max_exp_avg_sq")
        for parameter in group["params"]:
            if not parameter.requires_grad:
                continue
            parameter_id = id(parameter)
            if parameter_id in seen_parameter_ids:
                local_errors.append("optimizer contains a duplicate trainable parameter")
                continue
            seen_parameter_ids.add(parameter_id)
            parameters.append(parameter)
            parameter_names.append(
                model_names.get(
                    parameter_id,
                    f"__unmapped_optimizer_parameter_{len(parameters) - 1}",
                )
            )
            if parameter_id not in model_names:
                local_errors.append(
                    f"optimizer parameter {len(parameters) - 1} is absent from model names"
                )
            required_by_parameter_id[parameter_id] = required
    if not parameters:
        raise RuntimeError("MoE DCP load found no trainable AdamW parameters")
    if len(set(parameter_names)) != len(parameter_names):
        local_errors.append("optimizer trainable parameter names are not unique")

    locally_owned = [parameter.numel() > 0 for parameter in parameters]
    locally_valid = [False] * len(parameters)
    steps: list[float] = []
    for index, parameter in enumerate(parameters):
        # _complete_adamw_state may have produced dummy state for a size-zero
        # parameter. It is deliberately ignored: it is neither evidence of
        # ownership nor evidence that checkpoint state was restored.
        if not locally_owned[index]:
            continue
        state = optimizer.state.get(parameter)
        if not state:
            local_errors.append(
                f"owned parameter {parameter_names[index]} has no optimizer state"
            )
            continue
        required = required_by_parameter_id[id(parameter)]
        missing_keys = required - set(state)
        if missing_keys:
            local_errors.append(
                f"owned parameter {parameter_names[index]} has incomplete state: "
                f"missing={sorted(missing_keys)}"
            )
            continue
        state_valid = True
        for name in required - {"step"}:
            moment = state[name]
            if not torch.is_tensor(moment) or moment.shape != parameter.shape:
                local_errors.append(
                    f"owned parameter {parameter_names[index]} has invalid {name} shape"
                )
                state_valid = False
        step = state["step"]
        try:
            value = float(step.item()) if torch.is_tensor(step) else float(step)
        except (TypeError, ValueError, RuntimeError):
            local_errors.append(
                f"owned parameter {parameter_names[index]} has a non-scalar AdamW step"
            )
            state_valid = False
        else:
            if not math.isfinite(value) or value <= 0:
                local_errors.append(
                    f"owned parameter {parameter_names[index]} has invalid step {value}"
                )
                state_valid = False
            else:
                steps.append(value)
        locally_valid[index] = state_valid

    distributed = torch.distributed.is_available() and torch.distributed.is_initialized()
    world_size = torch.distributed.get_world_size() if distributed else 1
    rank = torch.distributed.get_rank() if distributed else 0
    device = parameters[0].device
    parameter_count = torch.tensor(len(parameters), dtype=torch.int64, device=device)
    minimum_count = parameter_count.clone()
    maximum_count = parameter_count.clone()
    if distributed:
        torch.distributed.all_reduce(minimum_count, op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(maximum_count, op=torch.distributed.ReduceOp.MAX)
    if int(minimum_count.item()) != int(maximum_count.item()):
        raise RuntimeError(
            "MoE DCP optimizer parameter counts differ across ranks: "
            f"min={int(minimum_count.item())} max={int(maximum_count.item())}"
        )

    signature_bytes = hashlib.sha256(
        json.dumps(parameter_names, separators=(",", ":")).encode()
    ).digest()
    signature_min = torch.tensor(list(signature_bytes), dtype=torch.uint8, device=device)
    signature_max = signature_min.clone()
    owner_counts = torch.tensor(locally_owned, dtype=torch.int64, device=device)
    valid_counts = torch.tensor(locally_valid, dtype=torch.int64, device=device)
    invalid_counts = torch.tensor(
        [owned and not valid for owned, valid in zip(locally_owned, locally_valid, strict=True)],
        dtype=torch.int64,
        device=device,
    )
    if distributed:
        torch.distributed.all_reduce(signature_min, op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(signature_max, op=torch.distributed.ReduceOp.MAX)
        torch.distributed.all_reduce(owner_counts, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(valid_counts, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(invalid_counts, op=torch.distributed.ReduceOp.SUM)
    if not torch.equal(signature_min, signature_max):
        local_errors.append("optimizer parameter name/order differs across ranks")
    uncovered = [
        parameter_names[index]
        for index in (owner_counts == 0).nonzero().flatten().tolist()
    ]
    globally_invalid = [
        parameter_names[index]
        for index in (invalid_counts > 0).nonzero().flatten().tolist()
    ]
    if uncovered:
        local_errors.append(f"globally unowned parameters: {uncovered[:16]}")
    if globally_invalid:
        local_errors.append(
            f"owned shards with invalid optimizer state: {globally_invalid[:16]}"
        )
    if not any(locally_owned):
        local_errors.append("rank owns no trainable parameter shard")

    local_step_min = min(steps) if steps else math.inf
    local_step_max = max(steps) if steps else -math.inf
    global_step_min = torch.tensor(local_step_min, dtype=torch.float64, device=device)
    global_step_max = torch.tensor(local_step_max, dtype=torch.float64, device=device)
    valid = torch.tensor(int(not local_errors), dtype=torch.int64, device=device)
    if distributed:
        torch.distributed.all_reduce(global_step_min, op=torch.distributed.ReduceOp.MIN)
        torch.distributed.all_reduce(global_step_max, op=torch.distributed.ReduceOp.MAX)
        torch.distributed.all_reduce(valid, op=torch.distributed.ReduceOp.MIN)
    state_complete = bool(int(valid.item()))
    summary = {
        "schema": "qwen35_moe_dcp_optimizer_load/v2",
        "rank": rank,
        "world_size": world_size,
        "trainable_parameters": len(parameters),
        "locally_owned_parameters": sum(locally_owned),
        "local_valid_state_parameters": sum(locally_valid),
        "globally_owned_parameters": int((owner_counts > 0).sum().item()),
        "globally_valid_state_parameters": int((valid_counts > 0).sum().item()),
        "min_owner_ranks_per_parameter": int(owner_counts.min().item()),
        "max_owner_ranks_per_parameter": int(owner_counts.max().item()),
        "local_unique_steps": len(set(steps)),
        "local_min_step": min(steps) if steps else None,
        "local_max_step": max(steps) if steps else None,
        "global_min_step": float(global_step_min.item()),
        "global_max_step": float(global_step_max.item()),
        "global_step_uniform": bool(global_step_min.item() == global_step_max.item()),
        "state_complete": state_complete,
        "error_sample": local_errors[:16],
    }
    if not state_complete:
        raise RuntimeError(
            "MoE DCP rank-local/global optimizer validation failed: "
            + json.dumps(summary, sort_keys=True)
        )
    return summary


def _resume_dcp_path() -> Path | None:
    try:
        index = sys.argv.index("--resume-training-state")
        return Path(sys.argv[index + 1]) / "dcp"
    except (ValueError, IndexError):
        return None


def _checkpoint_schema_diff(
    state: dict[str, Any], *, checkpoint: Path, dcp: Any
) -> tuple[list[str], list[str], int, int]:
    from torch.distributed.checkpoint._nested_dict import flatten_state_dict

    current, _ = flatten_state_dict(state)
    saved = dcp.FileSystemReader(str(checkpoint)).read_metadata().state_dict_metadata
    current_keys = set(current)
    saved_keys = set(saved)
    return (
        sorted(current_keys - saved_keys),
        sorted(saved_keys - current_keys),
        len(current_keys),
        len(saved_keys),
    )


def _new_current_format_load_planner() -> Any:
    """Use the checkpoint's known PyTorch 2.9 nested-key format without legacy fallback."""

    from torch.distributed.checkpoint.default_planner import (
        DefaultLoadPlanner,
        create_default_local_load_plan,
    )

    class CurrentFormatLoadPlanner(DefaultLoadPlanner):
        def create_local_plan(self) -> Any:
            if self.metadata is None:
                raise RuntimeError("MoE DCP planner has no checkpoint metadata")
            return create_default_local_load_plan(
                self.state_dict,
                self.metadata,
                strict=True,
            )

    return CurrentFormatLoadPlanner()


@contextmanager
def _patched_dcp_load(torch: Any) -> Iterator[None]:
    """Patch optimizer template creation only while DCP performs a load."""

    import torch.distributed.checkpoint as dcp
    import torch.distributed.checkpoint.state_dict_loader as state_dict_loader
    from torch.distributed.checkpoint import state_dict as state_dict_module

    original_dcp_load = dcp.load
    original_loader_load = state_dict_loader.load
    original_get_state_dict = state_dict_module.get_state_dict
    original_init = state_dict_module._init_optim_state
    original_set_state_dict = state_dict_module.set_state_dict

    def repaired_init(optimizer: Any) -> None:
        completed = _complete_adamw_state(
            optimizer,
            torch=torch,
            original_init=original_init,
        )
        if completed:
            print(
                f"[qwen35-moe-dcp-resume] initialized_missing_adamw_states={completed}",
                file=sys.stderr,
                flush=True,
            )
        original_init(optimizer)

    def checked_get_state_dict(model: Any, optimizers: Any, **kwargs: Any) -> Any:
        model_state, optimizer_state = original_get_state_dict(model, optimizers, **kwargs)
        if set(optimizer_state) != {"state", "param_groups"}:
            raise RuntimeError("MoE DCP optimizer template has an unexpected top-level schema")
        optimizer = (
            optimizers
            if isinstance(optimizers, torch.optim.Optimizer)
            else next(iter(optimizers))
        )
        if not optimizer_state["param_groups"]:
            # DCP only needs an isomorphic list/dict template here.  The saved
            # canonical FQNs and hyperparameters replace these numeric IDs.
            optimizer_state["param_groups"] = copy.deepcopy(
                optimizer.state_dict()["param_groups"]
            )
        if not optimizer_state["state"] or not optimizer_state["param_groups"]:
            raise RuntimeError("MoE DCP optimizer template remained structurally empty")
        checkpoint = _resume_dcp_path()
        if checkpoint is not None:
            missing, extra, current_count, saved_count = _checkpoint_schema_diff(
                {"app": {"model": model_state, "optimizer": optimizer_state}},
                checkpoint=checkpoint,
                dcp=dcp,
            )
            rank = (
                torch.distributed.get_rank()
                if torch.distributed.is_available() and torch.distributed.is_initialized()
                else 0
            )
            if rank == 0:
                print(
                    json.dumps(
                        {
                            "schema": "qwen35_moe_dcp_schema_diff/v1",
                            "current_key_count": current_count,
                            "saved_key_count": saved_count,
                            "current_missing_from_checkpoint_count": len(missing),
                            "current_missing_from_checkpoint_sample": missing[:16],
                            "checkpoint_extra_count": len(extra),
                            "checkpoint_extra_sample": extra[:16],
                        },
                        sort_keys=True,
                    ),
                    file=sys.stderr,
                    flush=True,
                )
            if missing:
                raise RuntimeError(
                    "MoE DCP load template has keys absent from checkpoint: "
                    f"count={len(missing)} sample={missing[:16]}"
                )
        print(
            "[qwen35-moe-dcp-resume] optimizer_template "
            f"states={len(optimizer_state['state'])} "
            f"param_groups={len(optimizer_state['param_groups'])}",
            file=sys.stderr,
            flush=True,
        )
        return model_state, optimizer_state

    def checked_set_state_dict(model: Any, optimizers: Any, **kwargs: Any) -> Any:
        result = original_set_state_dict(model, optimizers, **kwargs)
        optimizer_list = (
            (optimizers,)
            if isinstance(optimizers, torch.optim.Optimizer)
            else tuple(optimizers)
        )
        if len(optimizer_list) != 1:
            raise RuntimeError("Qwen3.5 MoE recovery expected exactly one optimizer")
        summary = _loaded_adamw_step_summary(model, optimizer_list[0], torch=torch)
        print(
            json.dumps(summary, sort_keys=True),
            file=sys.stderr,
            flush=True,
        )
        return result

    def repaired_load(*args: Any, **kwargs: Any) -> Any:
        if kwargs.get("planner") is not None:
            raise RuntimeError("Qwen3.5 MoE recovery does not accept an external DCP planner")
        kwargs["planner"] = _new_current_format_load_planner()
        return original_loader_load(*args, **kwargs)

    # Patch both one-time load exports plus the state-dict attributes resolved
    # by probe.AppState. The custom planner disables only the false v2.3
    # whole-tree reflatten; strict current-format key matching remains enabled.
    state_dict_module._init_optim_state = repaired_init
    state_dict_module.get_state_dict = checked_get_state_dict
    state_dict_module.set_state_dict = checked_set_state_dict
    dcp.load = repaired_load
    state_dict_loader.load = repaired_load
    try:
        yield
    finally:
        state_dict_loader.load = original_loader_load
        dcp.load = original_dcp_load
        state_dict_module.set_state_dict = original_set_state_dict
        state_dict_module.get_state_dict = original_get_state_dict
        state_dict_module._init_optim_state = original_init


def main() -> int:
    if "--resume-training-state" not in sys.argv:
        raise RuntimeError("Qwen3.5 MoE recovery wrapper requires --resume-training-state")
    import torch

    from memdist.sft.probe import main as trainer_main

    with _moe_dcp_process_group_timeout(), _patched_dcp_load(torch):
        result = trainer_main()
    return 0 if result is None else int(result)


if __name__ == "__main__":
    raise SystemExit(main())

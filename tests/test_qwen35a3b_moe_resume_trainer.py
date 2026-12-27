from __future__ import annotations

import copy
import os
import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - development venv intentionally omits torch
    torch = None

from memdist.sft.qwen35_moe_dcp_resume import (
    _complete_adamw_state,
    _loaded_adamw_step_summary,
    _new_current_format_load_planner,
    _patched_dcp_load,
)

pytestmark = [
    pytest.mark.filterwarnings("ignore:torch.distributed is disabled.*:UserWarning"),
    pytest.mark.filterwarnings("ignore:TypedStorage is deprecated.*:UserWarning"),
]


def _distributed_shard_validation_worker(
    rank: int,
    world_size: int,
    init_file: str,
    result_directory: str,
    omit_state_rank: int | None,
) -> None:
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo")
    torch.distributed.init_process_group(
        "gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        class RankLocalModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.first = torch.nn.Parameter(torch.zeros(2 if rank == 0 else 0))
                self.second = torch.nn.Parameter(torch.zeros(0 if rank == 0 else 3))

        model = RankLocalModel()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        for parameter in model.parameters():
            if parameter.numel() and rank != omit_state_rank:
                optimizer.state[parameter] = {
                    "step": torch.tensor(7.0),
                    "exp_avg": torch.zeros_like(parameter),
                    "exp_avg_sq": torch.zeros_like(parameter),
                }
        try:
            result = _loaded_adamw_step_summary(model, optimizer, torch=torch)
        except RuntimeError as error:
            result = {"error": str(error)}
        torch.save(result, Path(result_directory) / f"rank-{rank}.pt")
    finally:
        torch.distributed.destroy_process_group()


@unittest.skipIf(torch is None, "torch is not installed")
class CompleteAdamWStateTests(unittest.TestCase):
    def assert_nested_equal(self, left, right) -> None:
        if torch.is_tensor(left):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for left_item, right_item in zip(left, right, strict=True):
                self.assert_nested_equal(left_item, right_item)
        else:
            self.assertEqual(left, right)

    def test_partial_state_is_completed_without_advancing_existing_state(self) -> None:
        from torch.distributed.checkpoint import state_dict as state_dict_module

        model = torch.nn.Sequential(torch.nn.Linear(3, 4), torch.nn.Linear(4, 2))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        first = next(model.parameters())
        first.grad = torch.ones_like(first)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        before = copy.deepcopy(optimizer.state[first])
        missing_before = sum(not optimizer.state.get(p) for p in model.parameters())

        completed = _complete_adamw_state(
            optimizer,
            torch=torch,
            original_init=state_dict_module._init_optim_state,
        )

        self.assertEqual(completed, missing_before)
        self.assertTrue(all(optimizer.state.get(p) for p in model.parameters()))
        self.assertTrue(torch.equal(optimizer.state[first]["step"], before["step"]))
        self.assertTrue(torch.equal(optimizer.state[first]["exp_avg"], before["exp_avg"]))
        self.assertTrue(torch.equal(optimizer.state[first]["exp_avg_sq"], before["exp_avg_sq"]))

    def test_dcp_empty_param_group_template_fails_then_placeholder_repairs_it(self) -> None:
        import torch.distributed.checkpoint as dcp
        import torch.distributed.checkpoint.state_dict_loader as state_dict_loader
        from torch.distributed.checkpoint import state_dict as state_dict_module

        class App:
            def __init__(self, model, optimizer, empty_groups=False):
                self.model = model
                self.optimizer = optimizer
                self.empty_groups = empty_groups

            def state_dict(self):
                model_state, optimizer_state = state_dict_module.get_state_dict(
                    self.model, self.optimizer
                )
                if self.empty_groups:
                    optimizer_state["param_groups"] = []
                return {"model": model_state, "optimizer": optimizer_state}

            def load_state_dict(self, state):
                state_dict_module.set_state_dict(
                    self.model,
                    self.optimizer,
                    model_state_dict=state["model"],
                    optim_state_dict=state["optimizer"],
                )

        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "dcp"
            source = torch.nn.Linear(3, 2)
            source_optimizer = torch.optim.AdamW(source.parameters(), lr=0.01)
            source(torch.randn(2, 3)).sum().backward()
            source_optimizer.step()
            dcp.save(
                {"app": App(source, source_optimizer)},
                checkpoint_id=checkpoint,
                no_dist=True,
            )

            target = torch.nn.Linear(3, 2)
            target_optimizer = torch.optim.AdamW(target.parameters(), lr=0.5)
            with self.assertRaises(dcp.CheckpointException) as raised:
                dcp.load(
                    {"app": App(target, target_optimizer, empty_groups=True)},
                    checkpoint_id=checkpoint,
                    no_dist=True,
                )
            self.assertIn("app.optimizer.param_groups", str(raised.exception))

            raw_get = state_dict_module.get_state_dict
            raw_set = state_dict_module.set_state_dict
            raw_dcp_load = dcp.load
            raw_loader_load = state_dict_loader.load

            def empty_group_get(model, optimizers, **kwargs):
                model_state, optimizer_state = raw_get(model, optimizers, **kwargs)
                optimizer_state["param_groups"] = []
                return model_state, optimizer_state

            state_dict_module.get_state_dict = empty_group_get
            try:
                with patch(
                    "sys.argv",
                    ["trainer", "--resume-training-state", str(Path(directory))],
                ), _patched_dcp_load(torch):
                    self.assertIs(dcp.load, state_dict_loader.load)
                    dcp.load(
                        {"app": App(target, target_optimizer)},
                        checkpoint_id=checkpoint,
                        no_dist=True,
                    )
                self.assertIs(state_dict_module.get_state_dict, empty_group_get)
                self.assertIs(state_dict_module.set_state_dict, raw_set)
                self.assertIs(dcp.load, raw_dcp_load)
                self.assertIs(state_dict_loader.load, raw_loader_load)
            finally:
                state_dict_module.get_state_dict = raw_get
            self.assertEqual(target_optimizer.param_groups[0]["lr"], 0.01)
            self.assertEqual(len(target_optimizer.state), len(source_optimizer.state))

            next_input = torch.randn(2, 3)
            source_optimizer.zero_grad(set_to_none=True)
            target_optimizer.zero_grad(set_to_none=True)
            source(next_input).sum().backward()
            target(next_input).sum().backward()
            source_optimizer.step()
            target_optimizer.step()
            self.assert_nested_equal(source.state_dict(), target.state_dict())
            self.assert_nested_equal(
                source_optimizer.state_dict(), target_optimizer.state_dict()
            )

    def test_loaded_state_summary_fails_closed_on_missing_parameter_state(self) -> None:
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        first = next(model.parameters())
        first.grad = torch.ones_like(first)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        with self.assertRaisesRegex(RuntimeError, "has no optimizer state"):
            _loaded_adamw_step_summary(model, optimizer, torch=torch)

    def test_loaded_state_summary_rejects_missing_adamw_moment(self) -> None:
        model = torch.nn.Linear(3, 2)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        model(torch.randn(2, 3)).sum().backward()
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        del optimizer.state[next(model.parameters())]["exp_avg"]

        with self.assertRaisesRegex(RuntimeError, "incomplete state"):
            _loaded_adamw_step_summary(model, optimizer, torch=torch)

    def test_rank_local_zero_sized_shards_are_validated_globally(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _distributed_shard_validation_worker,
                args=(2, str(Path(directory) / "init"), directory, None),
                nprocs=2,
                join=True,
            )
            summaries = [
                torch.load(Path(directory) / f"rank-{rank}.pt", weights_only=True)
                for rank in range(2)
            ]
        for summary in summaries:
            self.assertTrue(summary["state_complete"])
            self.assertEqual(summary["trainable_parameters"], 2)
            self.assertEqual(summary["locally_owned_parameters"], 1)
            self.assertEqual(summary["local_valid_state_parameters"], 1)
            self.assertEqual(summary["globally_owned_parameters"], 2)
            self.assertEqual(summary["globally_valid_state_parameters"], 2)
            self.assertEqual(summary["global_min_step"], 7.0)
            self.assertEqual(summary["global_max_step"], 7.0)
            self.assertTrue(summary["global_step_uniform"])

    def test_missing_state_for_owned_shard_fails_on_every_rank(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _distributed_shard_validation_worker,
                args=(2, str(Path(directory) / "init"), directory, 1),
                nprocs=2,
                join=True,
            )
            results = [
                torch.load(Path(directory) / f"rank-{rank}.pt", weights_only=True)
                for rank in range(2)
            ]
        for result in results:
            self.assertIn("error", result)
            self.assertIn("owned shards with invalid optimizer state", result["error"])
            self.assertIn("second", result["error"])
            self.assertIn('"state_complete": false', result["error"])

    def test_current_format_planner_skips_false_v23_param_group_fallback(self) -> None:
        import torch.distributed.checkpoint as dcp

        saved = {
            "app": {
                "model": {"weight": torch.ones(1)},
                "optimizer": {
                    "state": {"weight": {"exp_avg": torch.ones(1)}},
                    "param_groups": [{"lr": 0.01, "params": ["weight"]}],
                },
                # A global key absent from this rank's target triggers the
                # buggy all-tree v2.3 autodetection in DefaultLoadPlanner.
                "global_only": [1, 2],
            }
        }
        target = {
            "app": {
                "model": {"weight": torch.zeros(1)},
                "optimizer": {
                    "state": {"weight": {"exp_avg": torch.zeros(1)}},
                    "param_groups": [{"lr": 0.5, "params": ["placeholder"]}],
                },
                "global_only": {},
            }
        }
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = Path(directory) / "dcp"
            dcp.save(saved, checkpoint_id=checkpoint, no_dist=True)
            with self.assertRaises(dcp.CheckpointException) as raised:
                dcp.load(
                    copy.deepcopy(target), checkpoint_id=checkpoint, no_dist=True
                )
            self.assertIn("app.optimizer.param_groups", str(raised.exception))

            repaired = copy.deepcopy(target)
            dcp.load(
                repaired,
                checkpoint_id=checkpoint,
                planner=_new_current_format_load_planner(),
                no_dist=True,
            )
            self.assertEqual(
                repaired["app"]["optimizer"]["param_groups"],
                saved["app"]["optimizer"]["param_groups"],
            )
            self.assert_nested_equal(repaired["app"]["model"], saved["app"]["model"])


if __name__ == "__main__":
    unittest.main()

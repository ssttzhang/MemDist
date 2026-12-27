"""Optional lossless Adam-moment round trips around long-sequence backward."""
from __future__ import annotations

import time


class AdamMomentOffloadRoundTrip:
    """Move only Adam moments; the caller supplies the all-rank MAX token count.

    Call ``start(max_input_tokens=...)`` before forward/backward, then ``restore``
    after successful clipping and before optimizer.step. A failed backward must
    abort without stepping or restoring into its still-live exception graph.
    Defaults disable migration. Cache entries contain only pinned CPU tensors; current
    optimizer state is inspected anew at every start. No optimizer step scalar,
    parameter, gradient, or dtype is changed.
    """

    moment_keys = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq")

    def __init__(self, optimizer, *, enabled=False, min_input_tokens=None, torch_module=None):
        if min_input_tokens is not None and min_input_tokens < 1:
            raise ValueError("Adam moment offload threshold must be positive")
        self.optimizer = optimizer
        self.enabled = enabled
        self.min_input_tokens = min_input_tokens
        self._torch = torch_module
        self._cpu_buffers = {}
        self._active = []
        self.metrics = {}

    def _torch_module(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _memory(self, devices):
        cuda = self._torch_module().cuda
        return {
            str(device): {
                "allocated_bytes": int(cuda.memory_allocated(device)),
                "reserved_bytes": int(cuda.memory_reserved(device)),
            }
            for device in devices
        }

    def start(self, *, max_input_tokens):
        """Offload initialized GPU moments if the supplied global MAX is long."""
        if self._active:
            raise RuntimeError("Restore Adam moments before starting another round trip")
        triggered = bool(
            self.enabled and self.min_input_tokens is not None
            and max_input_tokens >= self.min_input_tokens
        )
        self.metrics = {
            "triggered": triggered, "max_input_tokens": int(max_input_tokens),
            "offload_bytes": 0, "restored_bytes": 0,
            "out_wall_seconds": 0.0, "in_wall_seconds": 0.0,
        }
        if not triggered:
            return self.metrics
        torch = self._torch_module()
        started = time.monotonic()
        pending, buffers, devices = [], {}, []
        try:
            for parameter, state in self.optimizer.state.items():
                for key in self.moment_keys:
                    tensor = state.get(key)
                    if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cuda":
                        continue
                    device = tensor.device
                    if device not in devices:
                        devices.append(device)
                    cache_key = (id(parameter), key)
                    cpu = self._cpu_buffers.get(cache_key)
                    if cpu is None or cpu.shape != tensor.shape or cpu.dtype != tensor.dtype:
                        cpu = torch.empty_like(tensor, device="cpu", pin_memory=True)
                    buffers[cache_key] = cpu
                    pending.append((parameter, key, device, cpu))
            self.metrics["out_memory_before"] = self._memory(devices)
            # The optimizer keeps GPU storage alive until all D2H copies finish.
            for parameter, key, _, cpu in pending:
                cpu.copy_(self.optimizer.state[parameter][key], non_blocking=True)
            for device in devices:
                torch.cuda.synchronize(device)
        except BaseException:
            # No state replacement has happened; complete any outstanding copies.
            for device in devices:
                torch.cuda.synchronize(device)
            raise
        # Drop the loop's final GPU-tensor reference before releasing state slots.
        tensor = None
        for parameter, key, _, cpu in pending:
            self.optimizer.state[parameter][key] = cpu
        self._active = pending
        self._cpu_buffers = buffers
        self.metrics["offload_bytes"] = sum(
            cpu.numel() * cpu.element_size() for _, _, _, cpu in pending
        )
        for device in devices:
            with torch.cuda.device(device):
                torch.cuda.empty_cache()
        self.metrics["out_memory_after"] = self._memory(devices)
        self.metrics["out_wall_seconds"] = time.monotonic() - started
        return self.metrics

    def restore(self):
        """Restore original devices exactly, synchronizing before optimizer.step.

        On allocation failure, completed replacements stay valid and remaining
        CPU entries remain tracked for a subsequent restore attempt. The caller
        must not step an optimizer while this method raises.
        """
        if not self._active:
            return self.metrics
        torch = self._torch_module()
        started = time.monotonic()
        devices = list(dict.fromkeys(device for _, _, device, _ in self._active))
        self.metrics["in_memory_before"] = self._memory(devices)
        try:
            while self._active:
                parameter, key, device, cpu = self._active[0]
                state = self.optimizer.state.get(parameter)
                if state is None or state.get(key) is not cpu:
                    raise RuntimeError("Optimizer state changed during Adam moment offload")
                state[key] = cpu.to(device=device, non_blocking=True)
                self.metrics["restored_bytes"] += cpu.numel() * cpu.element_size()
                self._active.pop(0)
        finally:
            for device in devices:
                torch.cuda.synchronize(device)
            self.metrics["in_memory_after"] = self._memory(devices)
            self.metrics["in_wall_seconds"] += time.monotonic() - started
        return self.metrics

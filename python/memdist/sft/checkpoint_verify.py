"""Real, training-free verification of an exported SFT checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path


def release_training_cuda_memory(torch_module=None):
    """Collect dropped owners before returning their CUDA allocations to the driver.

    Callers must first delete model, parameter lists, optimizer and offload helper.
    This function cannot release objects still reachable in the caller's frame.
    """
    if torch_module is None:
        import torch as torch_module
    torch_module.cuda.synchronize()
    collected = gc.collect()
    torch_module.cuda.empty_cache()
    return {
        "gc_collected": collected,
        "allocated_bytes": int(torch_module.cuda.memory_allocated()),
        "reserved_bytes": int(torch_module.cuda.memory_reserved()),
    }


def verify_checkpoint(
    checkpoint,
    *,
    training_parameters,
    input_ids,
    causal_conv_backend="auto",
    runtime_binding=None,
    device="cuda",
    torch_module=None,
    transformers_module=None,
):
    """Load saved weights and tokenizer and execute a finite real forward.

    Never trains, writes weights or fabricates a training completion receipt.
    ``input_ids`` must come from the original tokenized training decision.
    """
    if torch_module is None:
        import torch as torch_module
    if transformers_module is None:
        import transformers as transformers_module
    from memdist.sft.probe import _allowed_reload_parameter_counts
    from memdist.sft.runtime_identity import (
        configure_qwen35_causal_conv_backend,
        verify_sft_runtime_binding,
    )

    checkpoint = Path(checkpoint)
    ids = list(input_ids)[:64]
    if not ids or any(type(value) is not int or value < 0 for value in ids):
        raise ValueError("verification requires nonempty original integer token IDs")
    index_path = checkpoint / "model.safetensors.index.json"
    index = json.loads(index_path.read_text(encoding="utf-8"))
    shards = sorted(set(index.get("weight_map", {}).values()))
    if not shards or any(not (checkpoint / shard).is_file() for shard in shards):
        raise RuntimeError("saved checkpoint is missing one or more tensor shards")
    config = transformers_module.AutoConfig.from_pretrained(checkpoint, trust_remote_code=True)
    tokenizer = transformers_module.AutoTokenizer.from_pretrained(
        checkpoint, trust_remote_code=True
    )
    model = transformers_module.AutoModelForCausalLM.from_pretrained(
        checkpoint,
        trust_remote_code=True,
        torch_dtype=torch_module.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True,
    ).to(device)
    logits = smoke_ids = None
    try:
        configure_qwen35_causal_conv_backend(model, causal_conv_backend)
        binding_hash = None
        if runtime_binding is not None:
            binding_hash = verify_sft_runtime_binding(model, runtime_binding, causal_conv_backend)
        parameters = sum(parameter.numel() for parameter in model.parameters())
        allowed = _allowed_reload_parameter_counts(
            training_parameters=training_parameters, config=config
        )
        if parameters not in allowed:
            raise RuntimeError(
                f"checkpoint reload parameter mismatch: {parameters} not in {sorted(allowed)}"
            )
        model.eval()
        smoke_ids = torch_module.tensor([ids], dtype=torch_module.long, device=device)
        with (
            torch_module.no_grad(),
            torch_module.autocast(device_type=device, dtype=torch_module.bfloat16),
        ):
            logits = model(input_ids=smoke_ids).logits
        if not torch_module.isfinite(logits).all():
            raise RuntimeError("checkpoint reload produced non-finite logits")
        return {
            "reload_verified": True,
            "reload_parameters": parameters,
            "reload_forward_tokens": len(ids),
            "reload_time_runtime_hash": binding_hash,
            "architectures": config.architectures,
            "tensor_shards": len(shards),
            "tokenizer_class": type(tokenizer).__name__,
        }
    finally:
        del model, logits, smoke_ids, tokenizer
        if device == "cuda":
            release_training_cuda_memory(torch_module)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--training-parameters", type=int, required=True)
    parser.add_argument(
        "--input-ids-json",
        type=Path,
        required=True,
        help="JSON array of original first training decision token IDs",
    )
    parser.add_argument("--runtime-binding", type=Path)
    parser.add_argument("--causal-conv-backend", choices=("auto", "torch"), default="auto")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    binding = None
    if args.runtime_binding:
        from memdist.sft.runtime_identity import SFTRuntimeBinding

        binding = SFTRuntimeBinding.model_validate_json(args.runtime_binding.read_text())
    result = verify_checkpoint(
        args.checkpoint,
        training_parameters=args.training_parameters,
        input_ids=json.loads(args.input_ids_json.read_text()),
        causal_conv_backend=args.causal_conv_backend,
        runtime_binding=binding,
    )
    from memdist.contracts.base import atomic_write_json

    atomic_write_json(
        args.output,
        {
            "verification_only": True,
            "training_performed": False,
            "checkpoint": str(args.checkpoint),
            **result,
        },
    )


if __name__ == "__main__":
    main()

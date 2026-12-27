"""Resolve the recorded runtime options for the public AutomationBench profiles."""

from collections.abc import Mapping

SFT_DEFAULTS = {
    "MEMDIST_SFT_DECISION_LENGTH_ORDER": "1",
    "MEMDIST_SFT_PREFIX_REUSE": "1",
    "MEMDIST_SFT_PREFIX_REUSE_MAX_TARGET_TOKENS": "2048",
}
_PAPER_SFT_DEFAULTS = {"MEMDIST_SFT_DISABLE_CUDNN_SDPA": "1"}
_LARGE_MODEL_SFT_DEFAULTS = {
    "MEMDIST_SFT_FSDP_BACKWARD_PREFETCH": "none",
    "MEMDIST_SFT_EMPTY_CACHE_AFTER_DECISION": "1",
    "PYTORCH_ALLOC_CONF": "expandable_segments:True",
}
_SIZE_SFT_DEFAULTS = {
    "27b": {
        **_LARGE_MODEL_SFT_DEFAULTS,
        "MEMDIST_SFT_ADAM_OFFLOAD_MIN_INPUT_TOKENS": "1",
        "MEMDIST_SFT_EMPTY_CACHE_BEFORE_BACKWARD": "1",
    },
    "35b-a3b": {
        **_LARGE_MODEL_SFT_DEFAULTS,
        "MEMDIST_SFT_ADAM_OFFLOAD_MIN_INPUT_TOKENS": "100000",
        "MEMDIST_SFT_PREFIX_REUSE_MAX_TARGET_TOKENS": "512",
    },
}
_27B_SERVICE_DEFAULTS = {
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM": "0",
    "SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT": "0",
}
SFT_OPTION_NAMES = tuple(dict.fromkeys(
    name
    for options in (SFT_DEFAULTS, _PAPER_SFT_DEFAULTS, *_SIZE_SFT_DEFAULTS.values())
    for name in options
))


def sft_options(paper_runtime: str | None, environment: Mapping[str, str]) -> dict[str, str]:
    defaults = dict(SFT_DEFAULTS)
    if paper_runtime is not None:
        defaults.update(_PAPER_SFT_DEFAULTS)
        defaults.update(_SIZE_SFT_DEFAULTS.get(paper_runtime, {}))
    overrides = {name: environment[name] for name in SFT_OPTION_NAMES if name in environment}
    return {**defaults, **overrides}


def service_options(paper_runtime: str | None, environment: Mapping[str, str]) -> dict[str, str]:
    defaults = _27B_SERVICE_DEFAULTS if paper_runtime == "27b" else {}
    return {
        **defaults,
        **{name: environment[name] for name in _27B_SERVICE_DEFAULTS if name in environment},
    }

"""Canonical runtime identity and live Qwen3.5 fast-path inspection.

This module deliberately has no import-time dependency on Torch, Transformers,
FLA, or causal-conv1d.  A launcher may therefore validate a sealed identity in
a CPU-only preflight, while the trainer can inspect a live model before loading
any continuation state.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import inspect
import platform
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path, PurePosixPath
from types import ModuleType
from typing import Any, Literal, cast

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel, canonical_json, sha256_json

_SHA256_PATTERN = r"^[0-9a-f]{64}$"
FORMAL_PACKAGE_IMPORTS: Mapping[str, tuple[str, ...]] = {
    "causal-conv1d": (
        "causal_conv1d.causal_conv1d_interface",
        "causal_conv1d_cuda",
    ),
    "fla-core": (
        "fla.modules.fused_norm_gate",
        "fla.ops.gated_delta_rule.chunk",
        "fla.ops.gated_delta_rule.fused_recurrent",
    ),
    "flash-linear-attention": ("fla.layers.gated_deltanet",),
    "torch": ("torch",),
    "transformers": ("transformers.models.qwen3_5.modeling_qwen3_5",),
    "triton": ("triton",),
}
MOE_FORMAL_PACKAGE_IMPORTS: Mapping[str, tuple[str, ...]] = {
    **FORMAL_PACKAGE_IMPORTS,
    "transformers": (
        "transformers.models.qwen3_5.modeling_qwen3_5",
        "transformers.models.qwen3_5_moe.modeling_qwen3_5_moe",
    ),
}
_REQUIRED_DISTRIBUTIONS = frozenset(FORMAL_PACKAGE_IMPORTS)
_QWEN35_ARCHITECTURES = frozenset(
    {
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    }
)
_CALLABLE_IDENTITY_CACHE: dict[int, tuple[Any, CallableIdentity]] = {}

RuntimeMode = Literal["fallback", "fla_only", "causal_only", "fastpath", "mixed"]
CausalConvBackend = Literal["auto", "torch"]
LayerMode = Literal[
    "full_attention", "fallback", "fla_only", "causal_only", "fastpath", "mixed"
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _normalized_distribution_name(name: str) -> str:
    return name.strip().lower().replace("_", "-")


class ImportIdentity(StrictModel):
    """One imported Python or extension module, without machine-local paths."""

    module: str = Field(min_length=1)
    origin_name: str = Field(min_length=1)
    origin_sha256: str = Field(pattern=_SHA256_PATTERN)

    @model_validator(mode="after")
    def _portable_origin(self) -> ImportIdentity:
        origin = PurePosixPath(self.origin_name)
        if origin.is_absolute() or ".." in origin.parts or origin.as_posix() != self.origin_name:
            raise ValueError("import origin must be a normalized relative POSIX name")
        return self


class PackageImportIdentity(StrictModel):
    """Installed distribution metadata plus the imports used by the runtime."""

    distribution: str = Field(min_length=1)
    version: str = Field(min_length=1)
    installation_record_sha256: str = Field(pattern=_SHA256_PATTERN)
    imports: tuple[ImportIdentity, ...] = ()

    @model_validator(mode="after")
    def _normalized_and_sorted(self) -> PackageImportIdentity:
        if self.distribution != _normalized_distribution_name(self.distribution):
            raise ValueError("distribution name must be lowercase and hyphen-normalized")
        module_names = tuple(item.module for item in self.imports)
        if module_names != tuple(sorted(module_names)) or len(module_names) != len(
            set(module_names)
        ):
            raise ValueError("package imports must be unique and sorted by module name")
        return self


class PythonRuntimeIdentity(StrictModel):
    implementation: Literal["CPython"] = "CPython"
    version: str = Field(min_length=1)
    machine: Literal["x86_64"] = "x86_64"


class CallableIdentity(StrictModel):
    """Stable identity for a callable selected onto a live Qwen layer."""

    module: str = Field(min_length=1)
    qualname: str = Field(min_length=1)
    implementation_name: str = Field(min_length=1)
    implementation_sha256: str = Field(pattern=_SHA256_PATTERN)


class Qwen35LayerBackendBinding(StrictModel):
    layer_index: int = Field(ge=0)
    layer_type: Literal["linear_attention", "full_attention"]
    mode: LayerMode
    attention_backend: Literal["sdpa"] | None = None
    gated_delta_backend: Literal["torch", "fla", "mixed"] | None = None
    causal_conv_backend: Literal["torch", "causal_conv1d", "mixed"] | None = None
    causal_conv1d_fn: CallableIdentity | None = None
    causal_conv1d_update: CallableIdentity | None = None
    chunk_gated_delta_rule: CallableIdentity | None = None
    recurrent_gated_delta_rule: CallableIdentity | None = None
    gated_delta_norm: CallableIdentity | None = None

    @model_validator(mode="after")
    def _backend_fields_match_layer(self) -> Qwen35LayerBackendBinding:
        callables = (
            self.causal_conv1d_fn,
            self.causal_conv1d_update,
            self.chunk_gated_delta_rule,
            self.recurrent_gated_delta_rule,
            self.gated_delta_norm,
        )
        if self.layer_type == "full_attention":
            if (
                self.mode != "full_attention"
                or self.attention_backend != "sdpa"
                or self.gated_delta_backend is not None
                or self.causal_conv_backend is not None
                or any(value is not None for value in callables)
            ):
                raise ValueError("full-attention layer has linear-attention backend evidence")
            return self

        if self.attention_backend is not None:
            raise ValueError("linear-attention layer cannot declare an attention backend")
        if self.gated_delta_backend is None or self.causal_conv_backend is None:
            raise ValueError("linear-attention layer has incomplete backend classification")
        expected_mode = _runtime_mode(
            gated_delta_backend=self.gated_delta_backend,
            causal_conv_backend=self.causal_conv_backend,
        )
        if self.mode != expected_mode:
            raise ValueError("linear-attention layer mode differs from its callable bindings")
        if self.causal_conv1d_update is None:
            raise ValueError("linear-attention layer has no causal-conv update callable")
        if (
            self.chunk_gated_delta_rule is None
            or self.recurrent_gated_delta_rule is None
            or self.gated_delta_norm is None
        ):
            raise ValueError("linear-attention layer has no complete gated-delta binding")
        if self.causal_conv_backend == "causal_conv1d" and self.causal_conv1d_fn is None:
            raise ValueError("causal-conv backend has no full-sequence callable")
        if self.causal_conv_backend == "torch" and self.causal_conv1d_fn is not None:
            raise ValueError("Torch causal-conv fallback unexpectedly has an external callable")
        return self


class Qwen35LiveBackendBinding(StrictModel):
    binding_schema: Literal["memdist_qwen35_live_backends/v1"] = (
        "memdist_qwen35_live_backends/v1"
    )
    architecture: Literal[
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5MoeForCausalLM",
    ]
    layer_types_sha256: str = Field(pattern=_SHA256_PATTERN)
    attention_implementation: Literal["sdpa"] = "sdpa"
    mode: RuntimeMode
    layers: tuple[Qwen35LayerBackendBinding, ...] = Field(min_length=1)
    linear_attention_layers: int = Field(ge=1)
    full_attention_layers: int = Field(ge=1)
    fastpath_layers: int = Field(ge=0)
    fla_only_layers: int = Field(ge=0)
    causal_only_layers: int = Field(ge=0)
    fallback_layers: int = Field(ge=0)
    mixed_layers: int = Field(ge=0)

    @model_validator(mode="after")
    def _summary_is_derived_from_exact_layers(self) -> Qwen35LiveBackendBinding:
        indices = tuple(layer.layer_index for layer in self.layers)
        if indices != tuple(range(len(self.layers))):
            raise ValueError("Qwen3.5 layer bindings must be contiguous and ordered")
        layer_types = tuple(layer.layer_type for layer in self.layers)
        if self.layer_types_sha256 != sha256_json(layer_types):
            raise ValueError("Qwen3.5 layer-type hash differs from the ordered live layers")
        linear = tuple(layer for layer in self.layers if layer.layer_type == "linear_attention")
        full = tuple(layer for layer in self.layers if layer.layer_type == "full_attention")
        counts = {
            "fastpath": sum(layer.mode == "fastpath" for layer in linear),
            "fla_only": sum(layer.mode == "fla_only" for layer in linear),
            "causal_only": sum(layer.mode == "causal_only" for layer in linear),
            "fallback": sum(layer.mode == "fallback" for layer in linear),
            "mixed": sum(layer.mode == "mixed" for layer in linear),
        }
        if (
            self.linear_attention_layers != len(linear)
            or self.full_attention_layers != len(full)
            or self.fastpath_layers != counts["fastpath"]
            or self.fla_only_layers != counts["fla_only"]
            or self.causal_only_layers != counts["causal_only"]
            or self.fallback_layers != counts["fallback"]
            or self.mixed_layers != counts["mixed"]
        ):
            raise ValueError("Qwen3.5 backend summary differs from exact per-layer bindings")
        live_modes = cast(set[RuntimeMode], {layer.mode for layer in linear})
        expected_mode: RuntimeMode = (
            next(iter(live_modes))
            if len(live_modes) == 1 and "mixed" not in live_modes
            else "mixed"
        )
        if self.mode != expected_mode:
            raise ValueError("Qwen3.5 aggregate mode differs from exact per-layer bindings")
        return self


class SFTRuntimeBinding(StrictModel):
    """The sealed, full-fast-path Qwen3.5 SFT runtime contract."""

    runtime_schema: Literal["memdist_qwen35_sft_runtime/v1"] = (
        "memdist_qwen35_sft_runtime/v1"
    )
    deployment_id: Literal["qwen35_h20_fla051_causalconv162_mb4/v1"] = (
        "qwen35_h20_fla051_causalconv162_mb4/v1"
    )
    python: PythonRuntimeIdentity
    packages: tuple[PackageImportIdentity, ...] = Field(min_length=1)
    qwen35: Qwen35LiveBackendBinding
    device_model: Literal["H20"] = "H20"
    compute_capability: Literal["sm90"] = "sm90"
    world_size: Literal[8] = 8
    training_dtype: Literal["bfloat16"] = "bfloat16"
    attention_implementation: Literal["sdpa"] = "sdpa"
    distributed_strategy: Literal["fsdp_full_shard"] = "fsdp_full_shard"
    fsdp_use_orig_params: Literal[True] = True
    activation_checkpointing: Literal["nonreentrant"] = "nonreentrant"
    optimizer_implementation: Literal["fused_adamw"] = "fused_adamw"
    decision_microbatch_size: Literal[4] = 4
    decision_packing: Literal["none"] = "none"
    optimizer_step_contract: Literal["one_trajectory_per_rank"] = (
        "one_trajectory_per_rank"
    )
    loss_normalization: Literal["global_supervised_token_mean"] = (
        "global_supervised_token_mean"
    )

    @model_validator(mode="after")
    def _complete_fastpath_contract(self) -> SFTRuntimeBinding:
        names = tuple(package.distribution for package in self.packages)
        if names != tuple(sorted(names)) or len(names) != len(set(names)):
            raise ValueError("runtime packages must be unique and sorted by distribution")
        missing = sorted(_REQUIRED_DISTRIBUTIONS.difference(names))
        if missing:
            raise ValueError(f"runtime binding is missing required distributions: {missing}")
        observed_imports = {
            package.distribution: tuple(item.module for item in package.imports)
            for package in self.packages
        }
        if observed_imports not in (
            dict(FORMAL_PACKAGE_IMPORTS),
            dict(MOE_FORMAL_PACKAGE_IMPORTS),
        ):
            raise ValueError("runtime binding has an incomplete formal package import set")
        if (
            self.qwen35.mode != "fastpath"
            or self.qwen35.fastpath_layers != self.qwen35.linear_attention_layers
            or any(
                count != 0
                for count in (
                    self.qwen35.fla_only_layers,
                    self.qwen35.causal_only_layers,
                    self.qwen35.fallback_layers,
                    self.qwen35.mixed_layers,
                )
            )
        ):
            raise ValueError("formal SFT runtime requires every linear layer on the full fast path")
        return self


def runtime_binding_sha256(binding: SFTRuntimeBinding) -> str:
    """Hash one validated runtime binding using the protocol canonical JSON."""

    return sha256_json(binding)


def qwen35_live_binding_sha256(binding: Qwen35LiveBackendBinding) -> str:
    return sha256_json(binding)


def inspect_python_runtime() -> PythonRuntimeIdentity:
    implementation = platform.python_implementation()
    machine = platform.machine()
    if implementation != "CPython" or machine != "x86_64":
        raise ValueError(
            f"formal SFT requires CPython/x86_64, found {implementation}/{machine}"
        )
    return PythonRuntimeIdentity(
        implementation=implementation,
        version=platform.python_version(),
        machine=machine,
    )


def inspect_package_import_identity(
    distribution_name: str,
    module_names: Sequence[str],
    *,
    distribution_loader: Callable[[str], importlib.metadata.Distribution] | None = None,
    module_loader: Callable[[str], ModuleType] | None = None,
) -> PackageImportIdentity:
    """Read installed metadata and imported module bytes without importing GPU code here."""

    normalized = _normalized_distribution_name(distribution_name)
    load_distribution = distribution_loader or importlib.metadata.distribution
    load_module = module_loader or importlib.import_module
    distribution = load_distribution(distribution_name)
    record_candidates = tuple(
        item
        for item in (distribution.files or ())
        if item.name == "RECORD" and item.parent.name.endswith(".dist-info")
    )
    if len(record_candidates) != 1:
        raise ValueError(
            f"installed distribution has no unique RECORD: {distribution_name}"
        )
    record_path = Path(str(distribution.locate_file(record_candidates[0])))
    if not record_path.is_file() or record_path.is_symlink():
        raise ValueError(f"installed distribution has no safe RECORD: {distribution_name}")
    imports = tuple(
        sorted(
            (
                _inspect_import_identity(load_module(name), requested_name=name)
                for name in module_names
            ),
            key=lambda item: item.module,
        )
    )
    return PackageImportIdentity(
        distribution=normalized,
        version=distribution.version,
        installation_record_sha256=_sha256_file(record_path),
        imports=imports,
    )


def inspect_static_package_identities(
    requirements: Mapping[str, Sequence[str]],
) -> tuple[PackageImportIdentity, ...]:
    """Inspect a deterministic distribution->imports mapping in sorted order."""

    return tuple(
        inspect_package_import_identity(name, requirements[name])
        for name in sorted(requirements, key=_normalized_distribution_name)
    )


def verify_static_package_identities(
    expected: Sequence[PackageImportIdentity],
) -> tuple[PackageImportIdentity, ...]:
    """Reinspect the imports named by a seal and reject any static-runtime drift."""

    expected_tuple = tuple(expected)
    requirements = {
        package.distribution: tuple(item.module for item in package.imports)
        for package in expected_tuple
    }
    observed = inspect_static_package_identities(requirements)
    expected_payload = [package.model_dump(mode="json") for package in expected_tuple]
    observed_payload = [package.model_dump(mode="json") for package in observed]
    if canonical_json(observed_payload) != canonical_json(expected_payload):
        raise ValueError(
            "installed SFT package/import identity differs from the sealed runtime: "
            f"expected={sha256_json(expected_payload)} observed={sha256_json(observed_payload)}"
        )
    return observed


def inspect_qwen35_live_binding(model: Any) -> Qwen35LiveBackendBinding:
    """Recompute exact live per-layer bindings from an instantiated Qwen3.5 model."""

    config = _text_config(model)
    architectures = tuple(getattr(config, "architectures", ()) or ())
    if not architectures:
        architectures = tuple(getattr(getattr(model, "config", None), "architectures", ()) or ())
    if not architectures and type(model).__name__ in _QWEN35_ARCHITECTURES:
        # AutoModelForCausalLM constructs Qwen3_5ForCausalLM from the nested
        # qwen3_5_text config.  That runtime config intentionally has no
        # ``architectures`` field even though the source multimodal config does.
        # The concrete Transformers model class is the remaining live identity.
        architectures = (type(model).__name__,)
    if len(architectures) != 1 or architectures[0] not in _QWEN35_ARCHITECTURES:
        raise ValueError(f"unexpected Qwen3.5 architecture: {architectures}")
    layer_types = tuple(getattr(config, "layer_types", ()) or ())
    layers = tuple(_model_layers(model))
    if not layer_types or len(layer_types) != len(layers):
        raise ValueError("Qwen3.5 config/live layer counts differ")
    attention_implementation = getattr(config, "_attn_implementation", None)
    if attention_implementation is None:
        attention_implementation = getattr(
            getattr(model, "config", None), "_attn_implementation", None
        )
    if attention_implementation != "sdpa":
        raise ValueError(
            f"Qwen3.5 attention implementation is not sdpa: {attention_implementation!r}"
        )

    bindings: list[Qwen35LayerBackendBinding] = []
    for index, (expected_type, layer) in enumerate(zip(layer_types, layers, strict=True)):
        observed_type = getattr(layer, "layer_type", None)
        if expected_type not in {"linear_attention", "full_attention"}:
            raise ValueError(f"unsupported Qwen3.5 config layer type at {index}: {expected_type!r}")
        if observed_type != expected_type:
            raise ValueError(
                f"Qwen3.5 live layer {index} type {observed_type!r} "
                f"differs from config {expected_type!r}"
            )
        if expected_type == "full_attention":
            if not hasattr(layer, "self_attn") or hasattr(layer, "linear_attn"):
                raise ValueError(f"Qwen3.5 full-attention layer {index} has the wrong module shape")
            bindings.append(
                Qwen35LayerBackendBinding(
                    layer_index=index,
                    layer_type="full_attention",
                    mode="full_attention",
                    attention_backend="sdpa",
                )
            )
            continue
        if not hasattr(layer, "linear_attn") or hasattr(layer, "self_attn"):
            raise ValueError(f"Qwen3.5 linear-attention layer {index} has the wrong module shape")
        linear_attn = layer.linear_attn
        conv_fn = getattr(linear_attn, "causal_conv1d_fn", None)
        conv_update = getattr(linear_attn, "causal_conv1d_update", None)
        chunk = getattr(linear_attn, "chunk_gated_delta_rule", None)
        recurrent = getattr(linear_attn, "recurrent_gated_delta_rule", None)
        norm = getattr(linear_attn, "norm", None)
        if norm is None:
            raise ValueError(f"Qwen3.5 linear-attention layer {index} has no gated norm")
        conv_backend = cast(
            Literal["torch", "causal_conv1d", "mixed"],
            _component_backend(
                (conv_fn, conv_update),
                external_prefix="causal_conv1d",
                none_is_torch=True,
            ),
        )
        gated_backend = cast(
            Literal["torch", "fla", "mixed"],
            _component_backend(
                (chunk, recurrent, type(norm)),
                external_prefix="fla",
                none_is_torch=False,
            ),
        )
        bindings.append(
            Qwen35LayerBackendBinding(
                layer_index=index,
                layer_type="linear_attention",
                mode=_runtime_mode(
                    gated_delta_backend=gated_backend,
                    causal_conv_backend=conv_backend,
                ),
                gated_delta_backend=gated_backend,
                causal_conv_backend=conv_backend,
                causal_conv1d_fn=(
                    _inspect_callable_identity(conv_fn) if conv_fn is not None else None
                ),
                causal_conv1d_update=_inspect_callable_identity(conv_update),
                chunk_gated_delta_rule=_inspect_callable_identity(chunk),
                recurrent_gated_delta_rule=_inspect_callable_identity(recurrent),
                gated_delta_norm=_inspect_callable_identity(type(norm)),
            )
        )
    return _build_live_summary(architecture=architectures[0], layers=tuple(bindings))


def configure_qwen35_causal_conv_backend(
    model: Any,
    backend: CausalConvBackend,
    *,
    module_loader: Callable[[str], ModuleType] | None = None,
) -> None:
    """Select the live Qwen3.5 causal-conv implementation without changing FLA.

    ``auto`` preserves the Transformers-selected implementation. ``torch``
    restores the historical ALFWorld-9B arrangement by replacing only the two
    causal-conv callables on linear-attention layers.
    """

    if backend == "auto":
        return
    if backend != "torch":
        raise ValueError(f"unsupported Qwen3.5 causal-conv backend: {backend!r}")
    load_module = module_loader or importlib.import_module
    changed = 0
    for layer in _model_layers(model):
        linear_attn = getattr(layer, "linear_attn", None)
        if linear_attn is None:
            continue
        module = load_module(type(linear_attn).__module__)
        torch_update = getattr(module, "torch_causal_conv1d_update", None)
        if not callable(torch_update):
            raise ValueError(
                "Qwen3.5 implementation has no torch_causal_conv1d_update fallback"
            )
        linear_attn.causal_conv1d_fn = None
        linear_attn.causal_conv1d_update = torch_update
        changed += 1
    if changed == 0:
        raise ValueError("Qwen3.5 model has no linear-attention layers")


def verify_qwen35_live_binding(
    model: Any,
    expected: Qwen35LiveBackendBinding,
) -> Qwen35LiveBackendBinding:
    """Fail closed unless a live model exactly matches the sealed per-layer identity."""

    observed = inspect_qwen35_live_binding(model)
    if canonical_json(observed) != canonical_json(expected):
        raise ValueError(
            "live Qwen3.5 backend binding differs from the sealed runtime: "
            f"expected={qwen35_live_binding_sha256(expected)} "
            f"observed={qwen35_live_binding_sha256(observed)}"
        )
    return observed


def verify_sft_runtime_binding(
    model: Any,
    expected: SFTRuntimeBinding,
    requested_causal_conv_backend: CausalConvBackend = "auto",
) -> str:
    """Verify live Qwen bindings and return the already-validated runtime hash."""

    if inspect_python_runtime() != expected.python:
        raise ValueError("Python runtime differs from the sealed SFT runtime")
    verify_static_package_identities(expected.packages)
    if requested_causal_conv_backend == "auto":
        verify_qwen35_live_binding(model, expected.qwen35)
    else:
        observed = inspect_qwen35_live_binding(model)
        if observed.architecture != expected.qwen35.architecture:
            raise ValueError("live Qwen3.5 architecture differs from the sealed runtime")
        if len(observed.layers) != len(expected.qwen35.layers):
            raise ValueError("live Qwen3.5 layer count differs from the sealed runtime")
        for live, sealed in zip(observed.layers, expected.qwen35.layers, strict=True):
            if live.layer_type == "full_attention":
                if live != sealed:
                    raise ValueError("full-attention binding differs from the sealed runtime")
                continue
            if (
                live.causal_conv_backend != "torch"
                or live.causal_conv1d_fn is not None
                or live.causal_conv1d_update
                != _inspect_callable_identity(
                    getattr(
                        importlib.import_module(live.causal_conv1d_update.module),
                        "torch_causal_conv1d_update",
                    )
                )
                or live.gated_delta_backend != "fla"
                or live.chunk_gated_delta_rule != sealed.chunk_gated_delta_rule
                or live.recurrent_gated_delta_rule != sealed.recurrent_gated_delta_rule
                or live.gated_delta_norm != sealed.gated_delta_norm
            ):
                raise ValueError(
                    "live Qwen3.5 binding differs from the sealed runtime plus requested "
                    "Torch causal-conv adapter"
                )
    return runtime_binding_sha256(expected)


def _inspect_import_identity(module: ModuleType, *, requested_name: str) -> ImportIdentity:
    origin_value = getattr(module, "__file__", None)
    if not isinstance(origin_value, str):
        raise ValueError(f"import has no file identity: {requested_name}")
    origin = Path(origin_value).resolve(strict=True)
    if not origin.is_file() or origin.is_symlink():
        raise ValueError(f"import origin is missing or unsafe: {requested_name}")
    return ImportIdentity(
        module=requested_name,
        origin_name=origin.name,
        origin_sha256=_sha256_file(origin),
    )


def _inspect_callable_identity(value: Any) -> CallableIdentity:
    if not callable(value):
        raise ValueError("Qwen3.5 backend binding is missing a callable")
    cached = _CALLABLE_IDENTITY_CACHE.get(id(value))
    if cached is not None and cached[0] is value:
        return cached[1]
    module_name = getattr(value, "__module__", None)
    qualname = getattr(value, "__qualname__", None) or getattr(value, "__name__", None)
    name = getattr(value, "__name__", None)
    if (
        not isinstance(module_name, str)
        or not module_name
        or not isinstance(qualname, str)
        or not qualname
        or not isinstance(name, str)
        or not name
    ):
        raise ValueError("Qwen3.5 backend callable has no stable Python identity")
    source_path_value = inspect.getsourcefile(value)
    if source_path_value is None:
        try:
            source_path_value = inspect.getfile(value)
        except TypeError:
            module = importlib.import_module(module_name)
            source_path_value = getattr(module, "__file__", None)
    if not isinstance(source_path_value, str):
        raise ValueError(f"Qwen3.5 backend callable has no file identity: {module_name}")
    source_path = Path(source_path_value).resolve(strict=True)
    if not source_path.is_file() or source_path.is_symlink():
        raise ValueError(f"Qwen3.5 backend callable origin is missing or unsafe: {module_name}")
    identity = CallableIdentity(
        module=module_name,
        qualname=qualname,
        implementation_name=source_path.name,
        implementation_sha256=_sha256_file(source_path),
    )
    # Qwen assigns the same four module-level functions to every linear layer.
    # Holding the callable prevents id reuse and avoids re-hashing one module
    # dozens of times during every live-model verification.
    _CALLABLE_IDENTITY_CACHE[id(value)] = (value, identity)
    return identity


def _callable_provider(value: Any, *, external_prefix: str, none_is_torch: bool) -> str:
    if value is None:
        return "torch" if none_is_torch else "missing"
    if not callable(value):
        return "unknown"
    module_name = str(getattr(value, "__module__", ""))
    function_name = str(getattr(value, "__name__", ""))
    if module_name == external_prefix or module_name.startswith(f"{external_prefix}."):
        return "external"
    if (
        module_name.startswith("transformers.models.qwen3_5")
        and (
            function_name.startswith("torch_")
            or function_name == "Qwen3_5RMSNormGated"
        )
    ):
        return "torch"
    return "unknown"


def _component_backend(
    values: Sequence[Any], *, external_prefix: str, none_is_torch: bool
) -> Literal["torch", "fla", "causal_conv1d", "mixed"]:
    providers = {
        _callable_provider(value, external_prefix=external_prefix, none_is_torch=none_is_torch)
        for value in values
    }
    external_name: Literal["fla", "causal_conv1d"] = (
        "fla" if external_prefix == "fla" else "causal_conv1d"
    )
    if providers == {"external"}:
        return external_name
    if providers == {"torch"}:
        return "torch"
    return "mixed"


def _runtime_mode(
    *,
    gated_delta_backend: Literal["torch", "fla", "mixed"],
    causal_conv_backend: Literal["torch", "causal_conv1d", "mixed"],
) -> RuntimeMode:
    if "mixed" in {gated_delta_backend, causal_conv_backend}:
        return "mixed"
    modes: dict[tuple[str, str], RuntimeMode] = {
        ("torch", "torch"): "fallback",
        ("fla", "torch"): "fla_only",
        ("torch", "causal_conv1d"): "causal_only",
        ("fla", "causal_conv1d"): "fastpath",
    }
    return modes[(gated_delta_backend, causal_conv_backend)]


def _text_config(model: Any) -> Any:
    config = getattr(model, "config", None)
    if config is None:
        raise ValueError("Qwen3.5 model has no config")
    return getattr(config, "text_config", None) or config


def _resolve_attribute(root: Any, dotted: str) -> Any:
    current = root
    for name in dotted.split("."):
        if not hasattr(current, name):
            return None
        current = getattr(current, name)
    return current


def _model_layers(model: Any) -> Sequence[Any]:
    candidates = (
        "model.language_model.layers",
        "language_model.layers",
        "model.layers",
        "layers",
    )
    resolved = [(name, _resolve_attribute(model, name)) for name in candidates]
    present = [(name, value) for name, value in resolved if value is not None]
    if not present:
        raise ValueError("could not locate Qwen3.5 decoder layers")
    first_name, first_value = present[0]
    if not isinstance(first_value, Sequence):
        try:
            first_value = tuple(first_value)
        except TypeError as error:
            raise ValueError(f"Qwen3.5 decoder layers at {first_name} are not iterable") from error
    return cast(Sequence[Any], first_value)


def _build_live_summary(
    *, architecture: str, layers: tuple[Qwen35LayerBackendBinding, ...]
) -> Qwen35LiveBackendBinding:
    linear = tuple(layer for layer in layers if layer.layer_type == "linear_attention")
    full = tuple(layer for layer in layers if layer.layer_type == "full_attention")
    if not linear or not full:
        raise ValueError("Qwen3.5 hybrid binding requires linear and full attention layers")
    live_modes = cast(set[RuntimeMode], {layer.mode for layer in linear})
    mode: RuntimeMode = (
        next(iter(live_modes))
        if len(live_modes) == 1 and "mixed" not in live_modes
        else "mixed"
    )
    layer_types = tuple(layer.layer_type for layer in layers)
    return Qwen35LiveBackendBinding(
        architecture=cast(
            Literal[
                "Qwen3_5ForConditionalGeneration",
                "Qwen3_5ForCausalLM",
                "Qwen3_5MoeForConditionalGeneration",
                "Qwen3_5MoeForCausalLM",
            ],
            architecture,
        ),
        layer_types_sha256=sha256_json(layer_types),
        mode=mode,
        layers=layers,
        linear_attention_layers=len(linear),
        full_attention_layers=len(full),
        fastpath_layers=sum(layer.mode == "fastpath" for layer in linear),
        fla_only_layers=sum(layer.mode == "fla_only" for layer in linear),
        causal_only_layers=sum(layer.mode == "causal_only" for layer in linear),
        fallback_layers=sum(layer.mode == "fallback" for layer in linear),
        mixed_layers=sum(layer.mode == "mixed" for layer in linear),
    )

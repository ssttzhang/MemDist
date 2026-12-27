"""Strict, non-executable YAML loading for declarative experiment requests.

YAML is an operator-facing input format, never a plugin/import mechanism.  A
benchmark-specific strict model validates the intent before runtime resources,
dataset snapshots and the canonical :class:`ExperimentPlan` are resolved.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Generic, TypeVar

import yaml
from pydantic import ValidationError
from yaml.nodes import MappingNode
from yaml.resolver import BaseResolver
from yaml.tokens import AliasToken, AnchorToken, TagToken

from memrl.domain.base import StrictModel, canonical_json

_MAX_EXPERIMENT_YAML_BYTES = 1_000_000
ConfigT = TypeVar("ConfigT", bound=StrictModel)


class ExperimentYamlError(ValueError):
    """The experiment YAML is unsafe, malformed, or violates its strict schema."""


class _UniqueSafeLoader(yaml.SafeLoader):
    """SafeLoader variant that rejects duplicate and non-string mapping keys."""


def _construct_unique_mapping(
    loader: yaml.SafeLoader, node: MappingNode, *, deep: bool = False
) -> dict[str, Any]:
    mapping: dict[str, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        if not isinstance(key, str):
            raise ExperimentYamlError("experiment YAML mapping keys must be strings")
        if key == "<<":
            raise ExperimentYamlError("experiment YAML merge keys are forbidden")
        if key in mapping:
            raise ExperimentYamlError(f"duplicate experiment YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_UniqueSafeLoader.add_constructor(
    BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


@dataclass(frozen=True)
class LoadedExperimentYaml(Generic[ConfigT]):
    """Validated semantic config plus source and canonical content identities."""

    path: Path
    config: ConfigT
    source_sha256: str
    semantic_sha256: str


def load_experiment_yaml(path: Path, model_type: type[ConfigT]) -> LoadedExperimentYaml[ConfigT]:
    """Load one strict benchmark config without aliases, tags, merges or substitution."""
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise ExperimentYamlError(f"cannot read experiment YAML: {path}") from exc
    if not raw or len(raw) > _MAX_EXPERIMENT_YAML_BYTES:
        raise ExperimentYamlError(
            f"experiment YAML must contain 1..{_MAX_EXPERIMENT_YAML_BYTES} bytes"
        )
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ExperimentYamlError("experiment YAML must be UTF-8") from exc
    try:
        for token in yaml.scan(text):
            if isinstance(token, (AliasToken, AnchorToken, TagToken)):
                raise ExperimentYamlError(
                    "experiment YAML aliases, anchors and explicit tags are forbidden"
                )
        document = yaml.load(text, Loader=_UniqueSafeLoader)
        if not isinstance(document, dict):
            raise ExperimentYamlError("experiment YAML root must be one mapping")
        config = model_type.model_validate(document)
    except ExperimentYamlError:
        raise
    except (yaml.YAMLError, ValidationError, ValueError, TypeError) as exc:
        raise ExperimentYamlError(f"invalid experiment YAML: {exc}") from exc
    semantic = canonical_json(config.model_dump(mode="json")).encode("utf-8")
    return LoadedExperimentYaml(
        path=path.resolve(),
        config=config,
        source_sha256=hashlib.sha256(raw).hexdigest(),
        semantic_sha256=hashlib.sha256(semantic).hexdigest(),
    )

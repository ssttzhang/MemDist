"""Validate the checkpoint file manifest used by the SFT census."""

from __future__ import annotations

from pathlib import PurePosixPath
from typing import Literal

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel, sha256_json


class CheckpointFile(StrictModel):
    name: str = Field(min_length=1)
    size: int = Field(gt=0)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _name_is_portable(self) -> CheckpointFile:
        path = PurePosixPath(self.name)
        if path.is_absolute() or ".." in path.parts or path.as_posix() != self.name:
            raise ValueError("checkpoint filename must be a normalized relative POSIX path")
        return self


class ModelCheckpointManifest(StrictModel):
    manifest_schema: Literal[
        "memdist_model_checkpoint/v1", "memdist_model_checkpoint/v2"
    ] = "memdist_model_checkpoint/v2"
    model_id: Literal[
        "Qwen3.5-9B", "Qwen3.5-35B-A3B", "Qwen2.5-3B-Instruct"
    ] = "Qwen3.5-9B"
    config_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    index_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    weight_files: tuple[CheckpointFile, ...] = Field(min_length=1)
    support_files: tuple[CheckpointFile, ...] = ()

    @model_validator(mode="after")
    def _files_are_unique_and_sorted(self) -> ModelCheckpointManifest:
        weight_names = tuple(item.name for item in self.weight_files)
        support_names = tuple(item.name for item in self.support_files)
        if weight_names != tuple(sorted(weight_names)) or len(weight_names) != len(
            set(weight_names)
        ):
            raise ValueError("checkpoint weight files must be unique and sorted")
        if support_names != tuple(sorted(support_names)) or len(support_names) != len(
            set(support_names)
        ):
            raise ValueError("checkpoint support files must be unique and sorted")
        if set(weight_names) & set(support_names):
            raise ValueError("checkpoint weight and support files must be disjoint")
        if self.manifest_schema == "memdist_model_checkpoint/v1" and self.support_files:
            raise ValueError("legacy checkpoint manifests cannot contain support files")
        return self

    @property
    def checkpoint_digest(self) -> str:
        if self.manifest_schema == "memdist_model_checkpoint/v1":
            payload = self.model_dump(mode="json", exclude={"support_files"})
            return sha256_json(payload)
        return sha256_json(self)

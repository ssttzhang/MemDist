"""ALFWorld prompt and runtime identifiers recorded with each checkpoint."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from memdist.contracts.base import StrictModel

#: Sentence prepended to Memory injected as a system message.  Reproduced
#: exactly as sealed; it is part of the prompt identity, not documentation.
SYSTEM_MEMORY_PREFIX = (
    "Prior ALFWorld whole-episode experiences follow. Use them only as guidance; "
    "the current goal and observations are authoritative.\n\n"
)

#: Prompt contracts the ALFWorld SFT lane can be built against.
PromptContract = Literal["memrl_react_v1", "seed_alfworld_v1"]

#: Component identities of the two integrated hybrid lanes, keyed by binding
#: schema.  Grouping them makes the coherence rule below a lookup rather than a
#: hand-written branch per field.
HYBRID_COMPONENT_SETS: dict[str, tuple[str, str, str, str, str]] = {
    "memdist_hybrid_execution/v1": (
        "memrl-alfworld-hybrid-seed-system-memory-v1",
        "alfworld_react_agent_runtime_hybrid_v1",
        "alfworld_episode_memory_hybrid_reflection_v1",
        "strip_complete_think_blocks_fail_closed",
        "strict_decoded_action_equals_accepted_action",
    ),
    "memdist_hybrid_execution/v2": (
        "memrl-alfworld-hybrid-react-system-memory-v2",
        "alfworld_react_agent_runtime_hybrid_v2",
        "alfworld_episode_memory_hybrid_reflection_v2",
        "react_thought_action_lines_no_xml_tags",
        "unique_react_action_equals_accepted_action",
    ),
}


class HybridExecutionBinding(StrictModel):
    """Frozen execution identity for the formally integrated hybrid prompt lane.

    Every field is a fixed literal rather than a free value, because the point
    of the binding is to make an execution lane unforgeable: a campaign that
    silently swapped its runtime component would otherwise still validate.
    """

    binding_schema: Literal["memdist_hybrid_execution/v1", "memdist_hybrid_execution/v2"] = (
        "memdist_hybrid_execution/v1"
    )
    execution_bundle_id: Literal[
        "memrl-alfworld-hybrid-seed-system-memory-v1",
        "memrl-alfworld-hybrid-react-system-memory-v2",
    ] = "memrl-alfworld-hybrid-seed-system-memory-v1"
    runtime_component_id: Literal[
        "alfworld_react_agent_runtime_hybrid_v1",
        "alfworld_react_agent_runtime_hybrid_v2",
    ] = "alfworld_react_agent_runtime_hybrid_v1"
    former_component_id: Literal[
        "alfworld_episode_memory_hybrid_reflection_v1",
        "alfworld_episode_memory_hybrid_reflection_v2",
    ] = "alfworld_episode_memory_hybrid_reflection_v1"
    arm_a_messages: Literal["seed_single_user_only"] = "seed_single_user_only"
    arm_c_messages: Literal["system_memory_then_seed_single_user"] = (
        "system_memory_then_seed_single_user"
    )
    system_memory_prefix: Literal[
        "Prior ALFWorld whole-episode experiences follow. Use them only as guidance; "
        "the current goal and observations are authoritative.\n\n"
    ] = (
        "Prior ALFWorld whole-episode experiences follow. Use them only as guidance; "
        "the current goal and observations are authoritative.\n\n"
    )
    app_prompt_max_tokens: None = None
    server_context_length: Literal[32768] = 32768
    memory_injection_max_tokens: Literal[6000] = 6000
    success_memory_contract: Literal["authoritative_success_reflection_strict_grounded_trace"] = (
        "authoritative_success_reflection_strict_grounded_trace"
    )
    failure_memory_contract: Literal[
        "authoritative_failure_unverified_reflection_terminal_observation"
    ] = "authoritative_failure_unverified_reflection_terminal_observation"
    private_reasoning_policy: Literal[
        "strip_complete_think_blocks_fail_closed",
        "react_thought_action_lines_no_xml_tags",
    ] = "strip_complete_think_blocks_fail_closed"
    transition_grounding: Literal[
        "strict_decoded_action_equals_accepted_action",
        "unique_react_action_equals_accepted_action",
    ] = "strict_decoded_action_equals_accepted_action"
    injected_memory_accounting: Literal["actual_rendered_context_ids"] = (
        "actual_rendered_context_ids"
    )
    native_thinking_enabled: Literal[False] = False
    random_tape_contract: Literal["case_paired_v1"] = "case_paired_v1"

    @model_validator(mode="after")
    def _coherent_version(self) -> HybridExecutionBinding:
        observed = (
            self.execution_bundle_id,
            self.runtime_component_id,
            self.former_component_id,
            self.private_reasoning_policy,
            self.transition_grounding,
        )
        if observed != HYBRID_COMPONENT_SETS[self.binding_schema]:
            raise ValueError("hybrid execution components belong to different versions")
        return self


class EmbeddingBinding(StrictModel):
    """Frozen identity of the embedding deployment a campaign retrieves with.

    Retrieval quality is part of the treatment, so an accepted checkpoint is
    only meaningful next to the embedding model that produced its Memory.
    """

    binding_schema: Literal["memdist_embedding_binding/v1"] = "memdist_embedding_binding/v1"
    deployment_id: Literal[
        "qwen3_embedding_8b_h20_local_v1",
        "qwen3_embedding_06b_h20_local_v1",
    ] = "qwen3_embedding_8b_h20_local_v1"
    model_id: Literal["Qwen3-Embedding-8B", "Qwen3-0.6B-Embedding"] = "Qwen3-Embedding-8B"
    dimension: Literal[4096, 1024] = 4096
    dtype: Literal["f4"] = "f4"
    normalized: Literal[True] = True
    registry_entry_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    checkpoint_digest: str = Field(pattern=r"^[0-9a-f]{64}$")

    @model_validator(mode="after")
    def _known_embedding_contract(self) -> EmbeddingBinding:
        if (self.deployment_id, self.model_id, self.dimension) not in {
            ("qwen3_embedding_8b_h20_local_v1", "Qwen3-Embedding-8B", 4096),
            ("qwen3_embedding_06b_h20_local_v1", "Qwen3-0.6B-Embedding", 1024),
        }:
            raise ValueError("embedding deployment/model/dimension identity differs")
        return self

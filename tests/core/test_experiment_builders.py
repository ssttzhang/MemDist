from memdist.benchmarks.alfworld.experiment import (
    AlfworldExperimentBuilder,
    AlfworldInfrastructure,
)
from memdist.benchmarks.webshop.experiment import (
    WebshopDynamicMemory,
    WebshopExperimentBuilder,
    WebshopInfrastructure,
)


def test_alfworld_builder_emits_the_final_hybrid_contract() -> None:
    builder = AlfworldExperimentBuilder(
        AlfworldInfrastructure("policy-0", ("policy-0",), "embedding")
    )
    document = builder(
        "base",
        tuple(f"alfworld:valid_seen:case-{index}" for index in range(140)),
        "read_only",
        "teacher",
        "teacher-1",
    )
    from memrl.tasks.alfworld_experiment import ALFWorldHybridExperimentYaml

    config = ALFWorldHybridExperimentYaml.model_validate(document)
    assert config.experiment.arms == ["C"]
    assert config.runtime.prompt_contract == "hybrid_seed_system_memory_v1"
    assert len(config.dataset.case_ids) == 140
    assert config.experiment.episode_batch_size == 64
    assert config.resources.replica_capacity == 8


def test_webshop_builder_emits_a_fixed_128_case_valid_batch() -> None:
    builder = WebshopExperimentBuilder(
        WebshopInfrastructure("policy-0", ("policy-0",), "embedding", "budget")
    )
    document = builder(
        "base",
        tuple(f"webshop:valid:{index:04d}" for index in range(128)),
        "none",
        "student",
        "student-1",
    )
    from memrl.tasks.webshop_experiment import WebShopExperimentYaml

    config = WebShopExperimentYaml.model_validate(document)
    assert config.experiment.arms == ["A"]
    assert config.runtime.prompt_contract == "plain_thought_action_v1"
    assert config.runtime.history_turns == 2
    assert config.runtime.memory_access == "none"
    assert len(config.dataset.valid_case_indices) == 128
    assert config.experiment.episode_batch_size == 64
    assert config.resources.replica_capacity == 8
    assert document["memory"]["injection_max_tokens"] == 8000


def test_webshop_builder_can_emit_the_matched_fifteen_step_terminal_protocol() -> None:
    builder = WebshopExperimentBuilder(
        WebshopInfrastructure("policy-0", ("policy-0",), "embedding", "budget"),
        max_steps=15,
    )
    document = builder(
        "student",
        ("webshop:valid:000001",),
        "none",
        "test",
        "terminal",
    )

    assert document["runtime"]["prompt_contract"] == "plain_thought_action_v1"
    assert document["runtime"]["max_steps"] == 15


def test_webshop_builder_can_emit_seed_xml_prompt_ablation() -> None:
    builder = WebshopExperimentBuilder(
        WebshopInfrastructure("policy-0", ("policy-0",), "embedding", "budget"),
        max_steps=15,
        prompt_contract="seed_xml_think_action_v1",
        evaluation_replicates=1,
    )
    document = builder(
        "base", ("webshop:valid:000001",), "none", "test", "xml-ablation"
    )
    assert document["runtime"]["prompt_contract"] == "seed_xml_think_action_v1"
    assert document["experiment"]["replicates"] == 1


def test_webshop_builder_can_emit_seed_xml_action_prompt() -> None:
    builder = WebshopExperimentBuilder(
        WebshopInfrastructure("policy-0", ("policy-0",), "embedding", "budget"),
        max_steps=15,
        prompt_contract="seed_xml_action_v1",
        evaluation_replicates=1,
    )
    document = builder(
        "base", ("webshop:valid:000001",), "none", "test", "seed-xml-action"
    )
    assert document["runtime"]["prompt_contract"] == "seed_xml_action_v1"


def test_webshop_builder_can_enable_native_qwen_thinking() -> None:
    builder = WebshopExperimentBuilder(
        WebshopInfrastructure("policy-0", ("policy-0",), "embedding", "budget"),
        max_steps=15,
        thinking_enabled=True,
        action_max_output_tokens=2048,
        prompt_contract="concise_native_thinking_action_v1",
    )
    document = builder(
        "base", ("webshop:valid:000001",), "read_only", "teacher", "thinking"
    )

    assert document["runtime"]["thinking_enabled"] is True
    assert document["runtime"]["action_max_output_tokens"] == 2048
    assert document["runtime"]["prompt_contract"] == "concise_native_thinking_action_v1"


def test_webshop_dynamic_builder_is_explicit_and_keeps_fixed_default() -> None:
    infrastructure = WebshopInfrastructure(
        "policy-0", ("policy-0",), "embedding", "budget"
    )
    fixed = WebshopExperimentBuilder(infrastructure)(
        "base", ("webshop:valid:0001",), "read_only", "teacher", "fixed"
    )
    dynamic = WebshopExperimentBuilder(
        infrastructure,
        dynamic_memory=WebshopDynamicMemory(),
    )("base", ("webshop:valid:0001",), "read_only", "teacher", "dynamic")

    assert fixed["memory"]["top_k2"] == 3
    assert fixed["memory"]["recall_min_similarity"] is None
    assert dynamic["memory"]["top_k2"] == 5
    assert dynamic["memory"]["recall_min_similarity"] == 0.90


def test_webshop_dynamic_builder_supports_nofloor_top_two_min_one() -> None:
    infrastructure = WebshopInfrastructure(
        "policy-0", ("policy-0",), "embedding", "budget"
    )
    dynamic = WebshopExperimentBuilder(
        infrastructure,
        dynamic_memory=WebshopDynamicMemory(
            max_count=2,
            min_similarity=None,
            score_margin=1.0,
            min_selected_count=1,
        ),
    )("base", ("webshop:train:0001",), "read_only", "teacher", "dynamic")

    assert dynamic["memory"]["top_k2"] == 2
    assert dynamic["memory"]["recall_min_similarity"] is None

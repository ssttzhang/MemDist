from memdist.benchmarks.scienceworld.paper_alignment import build_aligned_prompt, training_reward
from memdist.benchmarks.scienceworld.adaptation import action_temperature

def test_full_history_retains_early_failed_and_successful_actions():
    history=[(f"obs{i}",f"Action: do{i}") for i in range(9)]
    prompt=build_aligned_prompt("goal", "current", history, history_turns=None)
    assert "obs0" in prompt and "Action: do0" in prompt
    assert prompt.index("obs0")<prompt.index("obs8")<prompt.index("Authoritative current observation")

def test_training_rewards_and_purpose_sampling_remain_native():
    assert training_reward(75,20)==.75
    assert training_reward(-100,0)==-1
    assert action_temperature("discovery")==action_temperature("acquisition")==1
    assert all(action_temperature(p)==.4 for p in ["teacher","student","test"])

def test_recent_mode_keeps_only_two_turns():
    prompt=build_aligned_prompt("goal","current",[(f"obs{i}",f"Action: do{i}") for i in range(9)])
    assert "obs0" not in prompt and "obs6" not in prompt
    assert "obs7" in prompt and "obs8" in prompt

def test_command_runner_recognizes_scienceworld_memory_access(monkeypatch):
    from types import ModuleType
    from memdist.benchmarks import memrl_batch_runner as runner
    class Suite:
        def create_environment(self, instance, episode):
            return (instance, episode)
    module=ModuleType('scienceworld_test_runner')
    module.ScienceWorldTaskSuite=Suite
    monkeypatch.setattr(runner,'memory_mode_environment',lambda env,mode:(env,mode))
    runner._force_memory_access(module,'read_only')
    assert module.ScienceWorldTaskSuite().create_environment('case','episode') == (('case','episode'),'read_only')

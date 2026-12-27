"""ScienceWorld private alignment; native evaluation and raw evidence stay intact."""
from __future__ import annotations

import math
import re

MAX_STEPS = 20
HISTORY_TURNS = 2
OUTPUT_INSTRUCTION = "Return at most one brief Thought: then exactly one Action: command."


def metric_invalid_count(value):
    # OutcomeDraft.task_metrics coerces integer counters to float.
    if (isinstance(value, bool) or not isinstance(value, (int, float))
            or not math.isfinite(value) or int(value) != value or not 0 <= value <= MAX_STEPS):
        raise ValueError("invalid count metric must be integral and in [0,20]")
    return int(value)


def training_reward(native_score, invalid_count):
    if (isinstance(native_score, bool) or not isinstance(native_score, (int, float))
            or not math.isfinite(native_score) or not -100 <= native_score <= 100):
        raise ValueError("native score must be finite and within [-100,100]")
    if type(invalid_count) is not int or not 0 <= invalid_count <= MAX_STEPS:
        raise ValueError("invalid action count must be an integer in [0,20]")
    return native_score / 100.0


def action_valid(action, observation):
    return bool(action) and "no known action matches" not in str(observation).lower()


def invalid_action_count(transitions):
    values = [row["is_action_valid"] for row in transitions]
    if any(type(value) is not bool for value in values):
        raise ValueError("action validity evidence must contain actual booleans")
    count = sum(not value for value in values)
    if len(values) > MAX_STEPS:
        raise ValueError("trajectory exceeds 20 native actions")
    return count


def split_initial_instruction(instruction):
    goal, marker, remainder = instruction.partition("\nInitial observation:\n")
    suffix = "\n" + OUTPUT_INSTRUCTION
    if not marker or not remainder.endswith(suffix):
        raise ValueError("unexpected native ScienceWorld initial instruction")
    return goal + suffix, remainder[:-len(suffix)]


def build_aligned_prompt(goal_instruction, current_observation, history,
                         memory_text="", action_protocol="", history_turns=HISTORY_TURNS):
    memory = ("Historical experience (not current state):\n" + memory_text + "\n\n"
              if memory_text else "")
    records = history if history_turns is None else history[-history_turns:]
    recent = "\n\n".join(f"Observation: {obs}\nAction: {raw}" for obs, raw in records)
    return (memory + goal_instruction + "\nRecent interaction history:\n" + (recent or "(none)")
            + "\n\nAuthoritative current observation:\n" + str(current_observation)
            + "\n\n" + action_protocol)


def canonicalize_observation(text):
    text = str(text)
    if "\n\t\t" in text:
        return text
    lines, index = text.splitlines(), 0
    while index < len(lines):
        end = index
        while end < len(lines) and re.match(r"^\t(?:a|an) ", lines[end], re.IGNORECASE):
            end += 1
        if end > index:
            lines[index:end] = sorted(lines[index:end])
            index = end
        else:
            index += 1
    return "\n".join(lines) + ("\n" if text.endswith("\n") else "")


def create_aligned_environment(jar_path=None):
    from importlib.metadata import version
    from scienceworld import ScienceWorldEnv
    if version("scienceworld") != "1.2.3":
        raise RuntimeError("ScienceWorld 1.2.3 is required")
    return ScienceWorldEnv("", jar_path, envStepLimit=MAX_STEPS + 1)


def aligned_backend_class():
    from memdist.benchmarks.scienceworld.environment import ScienceWorldTextAdapter, resolve_case

    class AlignedBackend(ScienceWorldTextAdapter):
        def reset(self, case_id):
            self._case = resolve_case(case_id)
            env = self._get_env()
            env.load(self._case.task_name, self._case.variation_id, "")
            observation, _, _, info = env.step("look around")
            self._goal = str(env.get_task_description())
            self._steps, self._history = 0, []
            self._observation = str(observation)
            return self._state(reward=0.0, task_score=self._task_score(info),
                               terminated=False, truncated=False)

        def step(self, action):
            if self._case is None or self._steps >= MAX_STEPS or not isinstance(action, str):
                raise ValueError("inactive ScienceWorld backend or non-text action")
            observation, reward, terminated, info = self._get_env().step(action)
            self._steps += 1
            self._observation = str(observation)
            state = self._state(reward=float(reward), task_score=self._task_score(info),
                                terminated=bool(terminated),
                                truncated=self._steps >= MAX_STEPS and not bool(terminated))
            self._history.append({"action": action, **state})
            return state

        def _state(self, *, reward, task_score, terminated, truncated):
            return {
                "case_id": self._case.case_id, "task": self._case.task_name,
                "task_type": self._case.task_type, "variation": self._case.variation_id,
                "category": self._case.category, "goal": self._goal,
                "observation": canonicalize_observation(self._observation),
                "native_raw_observation": self._observation,
                "public_context": {}, "reward": reward, "task_score": task_score,
                "success": task_score >= 100, "terminated": terminated,
                "truncated": truncated, "done": terminated or truncated,
                "step_count": self._steps, "max_steps": MAX_STEPS,
            }

        def close(self):
            env, self._env = self._env, None
            if env is None:
                return
            from subprocess import TimeoutExpired
            process = getattr(getattr(env, "_gateway", None), "java_process", None)
            try:
                env.close()
            finally:
                if process is not None:
                    try:
                        process.wait(timeout=5)
                    except TimeoutExpired:
                        process.kill()
                        process.wait(timeout=5)
                    if process.stdin is not None:
                        process.stdin.close()
                temporary = getattr(env, "_obj_tree_tempdir", None)
                if temporary is not None:
                    temporary.cleanup()

    return AlignedBackend


def add_report_training_metrics(run, case_ids, batch):
    import dataclasses
    counts = {}
    for episode in run["episode_results"]:
        outcome = episode["outcome"]
        case_id = outcome["per_case_results"][0]["case_id"]
        count = metric_invalid_count(outcome["task_metrics"]["invalid_action_count"])
        training_reward(outcome["task_metrics"]["task_score"], count)
        counts[case_id] = count
    ordered = tuple(counts[case_id] for case_id in case_ids)
    metrics = dict(batch.metrics, invalid_action_counts=ordered)
    metrics["training_rewards"] = tuple(training_reward(score, count) for score, count in
                                       zip(metrics["native_task_scores"], ordered, strict=True))
    return dataclasses.replace(batch, metrics=metrics)

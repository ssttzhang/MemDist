"""Purpose-routed sampling only; preserve all prompts, messages and budgets."""
import argparse
import json
from contextvars import ContextVar
from pathlib import Path

TRAIN_PURPOSES = frozenset({"discovery", "acquisition"})
EVAL_PURPOSES = frozenset({"teacher", "student", "test"})
_ACTION_CALL = ContextVar("scienceworld_action_call", default=False)


def action_temperature(purpose):
    if purpose in TRAIN_PURPOSES:
        return 1.0
    if purpose in EVAL_PURPOSES:
        return 0.4
    raise ValueError(f"unknown native rollout purpose: {purpose!r}")


def purpose_from_args(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--experiment-config", type=Path, required=True)
    args, _ = parser.parse_known_args(argv)
    config = json.loads(args.experiment_config.read_text())
    # Native ScienceWorldExperimentBuilder appends the explicit batch ID/purpose
    # to experiment_id. Never infer train/eval from the Memory arm A/C.
    batch = args.experiment_config.parent.name
    number, purpose = batch.split("-", 1)
    if not number.isdigit() or not config["experiment"]["experiment_id"].endswith("-" + batch):
        raise ValueError("native batch path and experiment identity disagree")
    action_temperature(purpose)
    return purpose


def sampled_request(request, temperature):
    return request.model_copy(update={"temperature": temperature, "top_p": 1.0})


class ActionModel:
    def __init__(self, original):
        self.original = original
    def __getattr__(self, name):
        return getattr(self.original, name)
    def complete(self, request):
        token = _ACTION_CALL.set(True)
        try:
            return self.original.complete(request)
        finally:
            _ACTION_CALL.reset(token)


def install_inference(stock, purpose):
    temperature = action_temperature(purpose)
    if getattr(stock, "_purpose_sampling_installed", False):
        raise RuntimeError("sampling adapter already installed")
    original_model = stock.OpenAiModelRuntime
    original_action = stock._scienceworld_runtime

    class PurposeModel(original_model):
        def complete(self, request):
            # Only an actual action-runtime call enters this ContextVar scope;
            # reflection stays0.4 even if it shares a model instance/thread.
            value = temperature if _ACTION_CALL.get() else 0.4
            return super().complete(sampled_request(request, value))

    def action_runtime(model, *args, **kwargs):
        return original_action(ActionModel(model), *args, **kwargs)

    stock.OpenAiModelRuntime = PurposeModel
    stock._scienceworld_runtime = action_runtime
    stock._purpose_sampling_installed = True

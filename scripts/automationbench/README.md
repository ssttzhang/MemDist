# AutomationBench utilities

Follow the [setup guide](../../docs/automationbench.md) for the Python 3.13
worker environment and the rollout environment. Run `generate_split.py` with
`--check` in the worker environment to verify the [800 task identities](../../configs/automationbench/task_split_seed42.json).
Use `prepare_model_view.py` in the rollout environment before training.
The CLI starts `native_worker.py` for each episode.

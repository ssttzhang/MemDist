# Benchmark configurations

Each benchmark has its own directory with three profiles. The CLI accepts
both `moe` and `35b-a3b` for the same model.

| Benchmark | 9B | 35B-A3B | 27B |
|---|---|---|---|
| ALFWorld | [9B](alfworld/qwen35-9b.yaml) | [MoE](alfworld/qwen35-35b-a3b.yaml) | [27B](alfworld/qwen35-27b.yaml) |
| WebShop | [9B](webshop/qwen35-9b.yaml) | [MoE](webshop/qwen35-35b-a3b.yaml) | [27B](webshop/qwen35-27b.yaml) |
| ScienceWorld | [9B](scienceworld/qwen35-9b.yaml) | [MoE](scienceworld/qwen35-35b-a3b.yaml) | [27B](scienceworld/qwen35-27b.yaml) |
| AutomationBench | [9B](automationbench/qwen35-9b.yaml) | [MoE](automationbench/qwen35-35b-a3b.yaml) | [27B](automationbench/qwen35-27b.yaml) |

Inspect a profile from any installation with `memdist plan --benchmark webshop --size moe`.
The same flags work for `check`, `run` and `stop`. When using a source checkout,
you can also pass a YAML path, e.g. `memdist plan --config configs/webshop/qwen35-35b-a3b.yaml`.
If you use a custom profile, set a separate output directory for each run.

[ScienceWorld](scienceworld/selection.json) and
[AutomationBench](automationbench/task_split_seed42.json) keep their task
manifests alongside the profiles. See the [reproduction guide](../docs/reproduction.md)
for dataset preparation, seeds and evaluation.

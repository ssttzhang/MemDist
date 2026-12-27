# Paper profiles and reference results

Each YAML specifies a fresh training run from the corresponding Qwen3.5
checkpoint. The Test SR column gives the paper's mean and sample standard
deviation in percent across three evaluations of the selected model.
It provides a reference for comparison across runs.

| Benchmark | Size | SFT storage | Max. injected memories | Teacher minimum | Test SR (%) |
|---|---|---|---:|---|---:|
| ALFWorld | [9B](../configs/alfworld/qwen35-9b.yaml) | BF16 | 5 | Success | 87.06 ± 3.37 |
| ALFWorld | [35B-A3B](../configs/alfworld/qwen35-35b-a3b.yaml) | BF16 | 5 | Success | 92.29 ± 2.15 |
| ALFWorld | [27B](../configs/alfworld/qwen35-27b.yaml) | BF16 | 5 | Success | 90.80 ± 0.86 |
| WebShop | [9B](../configs/webshop/qwen35-9b.yaml) | BF16 | 2 | 1.00 | 67.58 ± 1.40 |
| WebShop | [35B-A3B](../configs/webshop/qwen35-35b-a3b.yaml) | BF16 | 1 | 0.75 | 60.24 ± 1.91 |
| WebShop | [27B](../configs/webshop/qwen35-27b.yaml) | BF16 | 2 | 1.00 | 64.53 ± 3.22 |
| ScienceWorld | [9B](../configs/scienceworld/qwen35-9b.yaml) | FP32 | 2 | 75/100 | 45.83 ± 1.26 |
| ScienceWorld | [35B-A3B](../configs/scienceworld/qwen35-35b-a3b.yaml) | FP32 | 2 | 75/100 | 61.00 ± 1.73 |
| ScienceWorld | [27B](../configs/scienceworld/qwen35-27b.yaml) | FP32 | 2 | 75/100 | 68.67 ± 1.76 |
| AutomationBench | [9B](../configs/automationbench/qwen35-9b.yaml) | BF16 | 3 | 0.75 | 11.67 ± 1.15 |
| AutomationBench | [35B-A3B](../configs/automationbench/qwen35-35b-a3b.yaml) | BF16 | 3 | 0.75 | 14.67 ± 1.53 |
| AutomationBench | [27B](../configs/automationbench/qwen35-27b.yaml) | BF16 | 3 | 0.75 | 27.33 ± 2.08 |

## Reading the settings

- **ALFWorld.** The 9B and MoE teachers must recover 10% of the parent's
  remaining failures. The 27B teacher and all students must recover 5%.
  The 27B profile removes duplicate memories after selection without backfilling.
  The 9B profile uses the Torch convolution backend. The current sampler skips
  teacher attempts when the parent already succeeds. Earlier ALFWorld timings
  include work on these tasks, so a rerun can use fewer teacher attempts.
- **WebShop.** The 9B prompt keeps only successful entries among the two
  selected memories, without backfilling. MoE and 27B use the stored entries.
  All three use the fixed 128-task validation panel and the separate 109-task
  product-unseen test set. Teacher attempts stay on the same task.
- **ScienceWorld.** The selector considers four candidates and injects up to
  two. The score floor applies to each retained demonstration. Acceptance
  compares paired mean task scores. Reported success requires 100 native points.
- **AutomationBench.** The simulator scores partial credit. The 0.75 minimum
  applies only to teacher demonstrations. Reported success requires full
  completion. The worker and the policy server run in separate environments.

## Repeating a run

Use the [reproduction guide](reproduction.md) and inspect the resolved plan
before launch. The paper reports the last accepted model. In the original
9B and MoE ALFWorld runs, the highest validation SR among accepted students
also occurred at the last accepted checkpoint. A new run may follow a
different path. Scores from three evaluations of one checkpoint do not
measure variability across independent training runs.

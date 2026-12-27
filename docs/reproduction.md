# Reproducing the unified MemDist experiments

Use one checkout and the pinned GPU environment. Save the Git revision, resolved
configuration, dependency versions, selection record, and timing with each run.
Run from this checkout or an independent source copy. Keep model checkpoints and
full interaction records on GPU-local storage.

## Choose a run

From the [quick start](../README.md#train-and-evaluate), use the same flags
for `plan`, `check` and `run`. The [profile table](paper-recipes.md) links
each reported result to its YAML. The built-in profiles set SFT storage to
FP32 for ScienceWorld and BF16 for the three other benchmarks. All use
BF16 inference. Use a fresh output directory for each training run.

### Campaign settings

| Item | ALFWorld | WebShop | ScienceWorld | AutomationBench |
|---|---|---|---|---|
| Train / Valid / Test | 3553 / 140 / 134 | 6311 / 128 / 109 | 1931 / 128 / 200 | 600 / 100 / 100 |
| Train tasks per outer | 512 | 512 | 512 | 128 |
| Maximum action steps | 30 | 15 | 20 | 50 |
| Action output tokens | 512 | 512 | 512 | 4096 |
| Train / evaluation temperature | 1.0 / 0.4 | 0.4 / 0.4 | 1.0 / 0.4 | 0.8 / 0.4 |
| Teacher attempt limit | 10 | 10 | 10 | 5 |
| SFT length | 4096 | 4096 | 16384 | 131072 |
| SFT learning rate | 4e-6 | 4e-6 | 4e-6 | 1e-5 |

All four profiles disable native thinking, validate the student at cumulative
epochs 5, 7, 9, and 11, and evaluate the last accepted student. AutomationBench
uses a 1,200-second episode budget and a teacher score floor of 0.75.
[AutomationBench setup](automationbench.md)

ALFWorld uses official `valid_seen` for selection and `valid_unseen` for Test.
WebShop uses the legacy-index development split with sealed product-unseen
Test109. Its train/Valid partition can share products. Its fixed Valid128 comes
from the eligible legacy validation pool. ScienceWorld includes a committed
selection file containing train, Control, Test, and all ten outer task orders.
The guides specify asset preparation. [Environment](environment.md), [ScienceWorld](scienceworld.md)

All profiles use the shared AWT campaign. ALFWorld stops teacher attempts at the
first task success, then retains trainable strictly positive pairs in original
case order. WebShop and ScienceWorld stop on the first trainable positive pair
meeting their configured floor. This distinction affects acquisition cost.

AutomationBench uses at most five teacher attempts. The other benchmarks
allow ten. Both the mean score and success rate are useful for interpreting
acceptance on continuous-reward tasks. See the [training loop](algorithm.md).

## Prepare and run

1. Install rollout and SFT environments following the [installation guide](environment.md). Download models and benchmark assets.
2. Select a formal profile. Override paths, executables, available GPU IDs, and a
   fresh output location. Retain scientific parameters and concurrency.
3. Inspect the plan and run the documented environment check. On a new GPU stack,
   verify real inference, a training update, export, and reload in separate
   diagnostic output before spending a full campaign budget.
4. Launch from the base model and empty Memory. Save the resolved configuration
   and source revision. Use the same recipe for every repeat.
5. Read final selection and the unique terminal Test result. Verify all expected
   cases and three replicate results are present. An incomplete or errored
   evaluation remains incomplete.

Set `SEED=42` for ALFWorld and WebShop SFT. ScienceWorld's training, SFT
and evaluation seeds default to 42. For independent ScienceWorld repeats,
the compatibility script `scripts/scienceworld/run_formal.py` accepts
`--seed 43` or `--seed 44`. These change the training and SFT seeds while
holding the evaluation seed, policy-server seed and task order fixed.

### Runtime behavior

- WebShop keeps the catalog fixed during retries and varies the rollout
  sampling seed. Empty or truncated assistant decisions receive no SFT loss.
- ScienceWorld uses the fixed task order, full interaction history, evidence-based
  memory view and teacher floor of 75 native points. The worker uses Java 17
  and locates the Py4J JAR in a normal installation or an unpacked wheel.
- MoE optimizer-state continuation allows two hours for NCCL and Gloo process
  groups between student checkpoints. Fresh training retains its normal timeouts.
- AutomationBench keeps the size-specific prefix reuse, offloading and
  attention settings. Inspect `automationbench_runtime_options` in the plan.
  Use a separate model view with matching inference and training templates.

## Hardware and runtime

Use one eight-GPU node per run. On ALFWorld, WebShop and ScienceWorld, 9B uses TP1 x 8, episode batch 64, and per-replica
capacity 8. 27B uses TP4 x 2, batch 32, and capacity 16. MoE uses TP2 x 4, batch
32, and capacity 8. AutomationBench uses batch 64 for all sizes, with capacities
8, 32, and 16 for 9B, 27B, and MoE respectively. SFT uses eight FSDP ranks
with decision microbatch 1.

Keep the profile's cache, sampling, convolution, and storage-dtype settings.
Fixed seeds do not ensure identical generations across library versions,
hardware, kernels, or concurrent batching schedules. Record environment and
run variation with the results.

Use separate experiment directories. Update environments and source copies only
while they are inactive.

## Results and cost

Use the last gate-accepted student across all four benchmarks. Report the Valid
evaluation of that checkpoint and its held-out Test, with Memory disabled.
The adapter executes three evaluation replicates inside a single call. Calling
it three times would spend nine replicates.

For each main-table SR, compute the mean and sample standard deviation across
three evaluations of the same selected student. WebShop, ScienceWorld and AutomationBench use paired mean task score for
acceptance and task success for reporting SR. A separate
comparison across independent training runs uses one evaluation mean per run.

Time to the selected checkpoint starts at campaign launch and ends at that
checkpoint's native completion record. GPU-hours equal elapsed hours multiplied
by allocated GPU count. Record terminal evaluation time separately. Directory
modification times alone cannot recover missing checkpoint-completion timestamps.

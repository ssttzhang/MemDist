# Reading the source

## Where the code lives

The four directories under [configs/](../configs/README.md) contain the
training profiles. Each has one YAML per model size. The CLI resolves a
profile in [recipes.py](../python/memdist/recipes.py) and reads it with
[load_config](../python/memdist/config.py). To inspect the effective settings,
run `memdist plan --benchmark webshop --size 9b`.

| Directory | Responsibility |
|---|---|
| [memdist/core](../python/memdist/core/) | Discovery, trajectory selection, training and acceptance across rounds |
| [memdist/contracts](../python/memdist/contracts/) | Types shared by the core, adapters and trainer |
| [memdist/benchmarks](../python/memdist/benchmarks/) | Four benchmark adapters, their environments and shared rollout code |
| [memrl](../python/memrl/) | Memory retrieval, updates and task execution |
| [memdist/sft](../python/memdist/sft/) | Supervision, loss, optimizer and training state |
| [memdist/runtime](../python/memdist/runtime/) | Launch model services, switch weights and export checkpoints |
| [memdist/ops](../python/memdist/ops/) | Save and collect run results |

## Benchmark entry points

| Benchmark | Training | Environment |
|---|---|---|
| ALFWorld | [MemRL campaign](../python/memdist/benchmarks/memrl_campaign.py) | [ALFWorld template](../python/memdist/benchmarks/alfworld/environment/config.yaml) for the external text games |
| WebShop | [MemRL campaign](../python/memdist/benchmarks/memrl_campaign.py) | [Bundled simulator](../python/memdist/benchmarks/webshop/environment/runtime.py) and a separately prepared catalog |
| ScienceWorld | [Campaign](../python/memdist/benchmarks/scienceworld/campaign.py) | [Python adapter](../python/memdist/benchmarks/scienceworld/environment.py) for the Java simulator |
| AutomationBench | [Campaign](../python/memdist/benchmarks/automationbench/campaign.py) | [Session](../python/memdist/benchmarks/automationbench/session.py) and [external simulator setup](automationbench.md) |

## Follow one round

Start with [run_outer](../python/memdist/core/campaign.py). It connects
the three stages of a round and returns the state for the next round.

| Question | Read first |
|---|---|
| How are memories retrieved and updated? | [recall.py](../python/memrl/memory/recall.py), [selection.py](../python/memrl/memory/selection.py), [learner.py](../python/memrl/memory/learner.py) |
| Which demonstrations enter SFT? | [paired_advantage.py](../python/memdist/core/paired_advantage.py), [tests](../tests/core/test_paired_advantage.py) |
| Which outputs contribute to the loss? | Each adapter's `sft_data.py`, [records.py](../python/memdist/sft/records.py), [probe.py](../python/memdist/sft/probe.py) |
| When do weights change? | [workflow.py](../python/memdist/core/workflow.py), [acceptance.py](../python/memdist/core/acceptance.py), [score acceptance](../python/memdist/benchmarks/webshop/score_acceptance.py) |
| What carries over to the next round? | [outer_loop.py](../python/memdist/core/outer_loop.py), [memory_carry.py](../python/memdist/core/memory_carry.py) |
| How are services switched and training resumed? | [model_pool.py](../python/memdist/runtime/model_pool.py), [model_trainer.py](../python/memdist/sft/model_trainer.py), [H20 trainer](../python/memdist/sft/h20_trainer.py) |

In the sampler, `student_rollout` denotes the unaided attempt by the
current parent, before SFT. In the adapters, `control` denotes the validation
panel. `last_accepted` is the final checkpoint rule for all paper profiles.

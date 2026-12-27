# MemDist

MemDist trains a language agent on improvements it discovers with memory.
The agent tries a task without help, then uses retrieved experience to find a
better solution. Supervised fine-tuning teaches the same model to act without
retrieval. A student that improves on validation becomes the next parent.

[Algorithm](docs/algorithm.md) · [Paper settings and results](docs/paper-recipes.md) · [GPU installation](docs/environment.md) · [Reproduction](docs/reproduction.md) · [Code map](docs/repository-layout.md)

## Paper and project page

[Project page](https://ssttzhang.github.io/MemDist/) · [中文主页](https://ssttzhang.github.io/MemDist/?lang=zh) · [Paper (PDF)](https://ssttzhang.github.io/MemDist/MemDist.pdf) · [Offline build](website/)

```bash
git clone https://github.com/ssttzhang/MemDist.git
cd MemDist
```

Open `website/index.html` in a browser to explore the paper, results and
handbook in English or Chinese. The page works offline.

## Inspect a run on CPU

From the project root, create a Python 3.12 environment. Planning does not
load model weights, open a simulator or allocate GPUs.

```bash
python3.12 -m venv .venv-dev
source .venv-dev/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
memdist plan --benchmark webshop --size moe
python -m pytest -ra
```

The source tree includes MemRL, all 12 training profiles, the task manifests,
and tests. The [test guide](docs/validation.md) covers optional CPU Torch
and WebShop integration tests. The wheel includes the profiles and worker
scripts. Model weights and external benchmark data are downloaded separately.

## Choose a paper profile

The [configs directory](configs/README.md) contains one folder per benchmark.
The [code map](docs/repository-layout.md) links each profile family to its
training code and simulator.

Use `--size 9b`, `--size moe` (alias `35b-a3b`) or `--size 27b`.
Omit `--precision` and `--webshop-floor` to use the paper settings.
The precision column refers to SFT parameter storage. The policy server
runs in BF16 across all four benchmarks.

| Benchmark | SFT | Teacher attempts per task | Minimum teacher result | Setup |
|---|---|---:|---|---|
| ALFWorld | BF16 | 10 | Success | [Text games](docs/environment.md#alfworld-text-assets) |
| WebShop | BF16 | 10 | 1.0 on 9B and 27B, 0.75 on MoE | [Catalog and index](docs/environment.md#webshop-small-catalog-assets) |
| ScienceWorld | FP32 | 10 | 75 native points | [Simulator and Java 17](docs/scienceworld.md) |
| AutomationBench | BF16 | 5 | 0.75 | [Python 3.13 simulator](docs/automationbench.md) |

```bash
memdist plan --benchmark alfworld --size 9b
memdist plan --benchmark webshop --size moe
memdist plan --benchmark scienceworld --size 27b
memdist plan --benchmark automationbench --size 9b
```

Each plan shows the effective settings. In particular, all ScienceWorld sizes
retrieve at most two memories. For controlled comparisons, use `--precision bf16`
or `--precision fp32` and choose a fresh output directory. To customize a
profile, pass `--config path/to/profile.yaml` in place of the benchmark and size.

## Train and evaluate

Prepare the [rollout and SFT environments](docs/environment.md), policy and
embedding models, and the assets for the selected benchmark. The paper
profiles allocate eight GPUs. This example runs ALFWorld on Qwen3.5-9B
with the downloaded assets in the default directories.

```bash
source .venv-rollout/bin/activate
export SEED=42
export MEMDIST_ARCHIVE_ROOT="$PWD/records"
args=(--benchmark alfworld --size 9b
      --sft-python "$PWD/.venv-sft/bin/python"
      --output-dir "$PWD/runs/alfworld-9b-01")
memdist plan  "${args[@]}"
memdist check "${args[@]}"
memdist run   "${args[@]}"
```

ALFWorld and WebShop require a writable `MEMDIST_ARCHIVE_ROOT` for essential
run records. Set `--model`, `--embedding-model` and `--data-root` to override
local paths. AutomationBench requires a prepared model view and a separate
simulator environment. Its [setup guide](docs/automationbench.md) gives the
exact commands.

- `check` inspects model metadata, dependencies and task assets. It does not run training.
- `smoke` runs a small inference exercise on ALFWorld or WebShop without SFT.
- `run` starts from the base model and empty memory. Use a new output directory.
- `stop` stops only the registered inference services. Stop the corresponding
  controller and trainer first. Use the same profile and output path.

The student is evaluated without memory at cumulative epochs 5, 7, 9 and 11.
The first accepted student in each round replaces its parent. The final model
is the **last accepted student**. Report its own validation result and its
three memory-free Test evaluations. Positive sampling temperatures and
parallel execution can change the sampled trajectories.

Keep checkpoints, optimizer state and full records on local storage. The
adjacent `<output-dir>-runtime` directory contains resolved settings and
private service credentials. Keep both directories out of version control.
The optimizer continues between scheduled checkpoints. Recovery after an
interrupted campaign depends on the saved state of that run.

## License

See [LICENSE](LICENSE) and [third-party notices](THIRD_PARTY_NOTICES.md).

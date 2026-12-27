# AutomationBench

The three MemDist profiles follow the AutomationBench paper campaigns for
Qwen3.5-9B, Qwen3.5-27B, and Qwen3.5-35B-A3B. Each starts from the public
weights and an empty Memory. The included seed-42 manifest assigns 400 complex
and all 200 simple tasks to Train, plus 100 complex tasks each to Valid and
Test. The manifest uses public AutomationBench 1.0.6 task names as keys.
[Split details](../configs/automationbench/README.md)

## Install and prepare

Use the rollout and SFT environments from the [environment guide](environment.md).
Install the MemDist AutomationBench client extra in the rollout environment.
The separate simulator setup and native split check below run on CPU.
The simulator runs in its own Python 3.13 environment with Verifiers 0.2.1 and
Transformers 5.14.1. The source distribution and the wheel both supply the
MemDist worker, profiles, and manifest. The run communicates only with local
model services and uses the simulated SaaS world in the official checkout.
[AutomationBench 1.0.6 source](https://github.com/zapier/AutomationBench/tree/4a8e1061254004d9dac807054eed33fad7d1ff14)
· [Upstream dependency lock](https://raw.githubusercontent.com/zapier/AutomationBench/4a8e1061254004d9dac807054eed33fad7d1ff14/uv.lock)

From the MemDist repository root, with `uv` available, run the following.

```bash
export MEMDIST_ROOT="$PWD"
export MEMDIST_PYTHON="$MEMDIST_ROOT/.venv-rollout/bin/python"
export MEMDIST_SFT_PYTHON="$MEMDIST_ROOT/.venv-sft/bin/python"
"$MEMDIST_PYTHON" -m pip install -e '.[automationbench]'

export AUTOMATIONBENCH_SOURCE="/absolute/path/to/AutomationBench"
git clone https://github.com/zapier/AutomationBench.git "$AUTOMATIONBENCH_SOURCE"
git -C "$AUTOMATIONBENCH_SOURCE" checkout 4a8e1061254004d9dac807054eed33fad7d1ff14
uv sync --project "$AUTOMATIONBENCH_SOURCE" --python 3.13 --locked --no-dev
export AUTOMATIONBENCH_PYTHON="$AUTOMATIONBENCH_SOURCE/.venv/bin/python"

"$AUTOMATIONBENCH_PYTHON" scripts/automationbench/generate_split.py \
  --source "$AUTOMATIONBENCH_SOURCE" --task-source native --check
```

The commands below use 9B. For another size, set `size` to 27b or moe and point `base_model` at the corresponding complete Qwen3.5 model.
Download the model configuration, tokenizer files, weight index, and all
weight shards into that directory.
[Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) ·
[Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) ·
[Qwen3.5-35B-A3B](https://huggingface.co/Qwen/Qwen3.5-35B-A3B) ·
[Qwen3-Embedding-0.6B](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B)

```bash
size=9b
precision=bf16  # or fp32 for SFT parameter storage
base_model=/absolute/path/to/Qwen3.5-9B
export AUTOMATIONBENCH_MODEL_VIEW="/absolute/path/to/new-Qwen3.5-9B-view"
export MEMDIST_EMBEDDING_MODEL="/absolute/path/to/Qwen3-Embedding-0.6B"
export AUTOMATIONBENCH_RUN_ROOT="/absolute/node-local/path/to/new-run"

"$MEMDIST_PYTHON" scripts/automationbench/prepare_model_view.py \
  "$base_model" "$AUTOMATIONBENCH_MODEL_VIEW"

"$MEMDIST_PYTHON" -m memdist.cli plan --benchmark automationbench --size "$size" --precision "$precision"
"$MEMDIST_PYTHON" -m memdist.cli check --benchmark automationbench --size "$size" --precision "$precision"
```

The model view links the weights, copies the small export metadata files, and stores matching templates in
`chat_template.jinja` and `tokenizer_config.json`. It fixes Qwen tool-history
JSON rendering, supports the extra leading Memory system message, and restores
the known legacy 27B thinking controls when needed. Keep the source model
available. Actor, reflection, and auxiliary calls disable native thinking.
Ordinary assistant text accompanying tool calls stays in the observed history
and in eligible SFT targets.

`plan` resolves the configuration on CPU. `check` checks the installed GPU
packages, model metadata, and the saved split. The separate native split
check above loads all 800 task identities in Python 3.13.
The policy uses deterministic inference with the PyTorch sampling backend
and random seed 42. The three evaluation seeds remain distinct.

## Run the campaign

The formal profiles use eight GPUs and batch size 64. Set GPU indices and the
four port fields in a local copy of the YAML if the listed resources are in use.
The campaign evaluates the final accepted student with the same runtime.
The profiles use a Python worker process per episode.

| Profile | Serving topology | Concurrent episodes per replica |
|---|---:|---:|
| [9B](../configs/automationbench/qwen35-9b.yaml) | TP1 × 8 | 8 |
| [27B](../configs/automationbench/qwen35-27b.yaml) | TP4 × 2 | 32 |
| [35B-A3B](../configs/automationbench/qwen35-35b-a3b.yaml) | TP2 × 4 | 16 |

Select a formal YAML above and use that same file with the ordinary
`memdist.cli plan`, `check`, and `run` commands. Each YAML declares a
`paper_runtime` whose recorded settings are applied when starting the model
services and SFT subprocesses. The plan and check reports show the effective
values under `automationbench_runtime_options`.

All three formal profiles disable cuDNN SDPA for SFT and enable decision-length
ordering and prefix reuse. The prefix-reuse target cap is 2,048 tokens for 9B
and 27B and 512 for 35B-A3B. The 27B profile sets both SGLang batch-invariant
matrix-multiply switches to 0. The 27B and 35B-A3B profiles also set their
recorded SFT offload, FSDP, and cache options.

Run from a fresh shell to use these defaults. Explicit environment settings
for the documented options still override the profile defaults. Custom YAML files without `paper_runtime` retain the generic AutomationBench
defaults.

```bash
"$MEMDIST_PYTHON" -m memdist.cli run --benchmark automationbench --size "$size" --precision "$precision"
```

Keep checkpoints, Memory, and full provider and simulator traces on local disk.
`automationbench.records_dir` can mirror small campaign records to a separate
location.

## Training and evaluation protocol

- Each outer samples 128 distinct Train tasks. The frozen parent performs
  discovery with evolving Memory. Teacher evaluations begin after discovery pass
  5 and run through pass 8 as needed. The unassisted parent gets one fresh
  three-seed Valid evaluation per outer for the paired comparisons.
- AWT skips teacher sampling when the unaided parent scores 1.0. On each
  remaining task the teacher has up to five attempts. A retained trajectory
  is the first trainable strict improvement with native score at least 0.75.
  Its weight is 1.
- The BF16 full-parameter student uses learning rate `1e-5`, a 131,072-token
  maximum sequence, and a cumulative 11-epoch schedule inspected at epochs
  5, 7, 9, and 11. SFT supervises eligible assistant decisions with the actual
  tool history and ordinary assistant text. Injected Memory is removed from
  SFT context. Native truncations and malformed or undeclared tools are
  omitted from supervision at the affected decision.
- Teacher and student acceptance each require an increase of at least 5%
  of the unaided parent's remaining mean task-score headroom on matched
  Valid tasks and seeds. The first passing student becomes the next parent.
  The campaign stops after two consecutive outers without an accepted student,
  or at ten outers.
- The actor uses temperature 0.8 on Train and 0.4 on Valid and Test, with
  4,096 generated tokens per turn, a 131,072-token context, up to 50 model
  turns, and a 1,200-second episode budget. Tool actions stop immediately on
  native full success, including partway through a multi-tool response. An
  incomplete run ends on the first no-tool reply and retains its partial
  score. A timeout contributes its recorded partial score when available,
  counts as a failed episode, and is discarded from SFT.
- Native task score is partial credit in `[0,1]`. The paper's success rate
  (SR) counts native full success. Its mean and sample standard deviation
  aggregate seeds 1001, 1002, and 1003 over the same ordered panel.
  Each Valid and Test evaluation already runs all three seeds.

## Report the last accepted student

The formal `memdist run` command evaluates the last student accepted by the
algorithm once on held-out Test, with Memory off. In the completed
`result.json`, `stop.final_model_id` identifies the checkpoint and
`final_test` stores its three-seed evaluation. Local cleanup protects the
accepted parent and the latest complete checkpoint. When
`stop.accepted_updates` is zero, the campaign retained Base. A
no-improvement stop evaluates Base, while a horizon stop at Base leaves
`final_test` empty.

Use the matching accepted student from `progress.jsonl` for its Valid SR.
For both splits, `replicate_successes` gives the three numerators out of
100. Report the mean and sample standard deviation of the three success
rates. Compute GPU-hours from campaign launch through the accepted checkpoint
write, including earlier Valid work. Exclude later training and terminal Test.

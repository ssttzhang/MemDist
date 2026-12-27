# ScienceWorld

Install the [rollout and SFT environments](environment.md) and download the
policy and embedding model. Use Java 17 for ScienceWorld. The included
[task manifest](../configs/scienceworld/selection.json) contains the task
identities and all ten training batches.

```bash
source .venv-rollout/bin/activate
python -m pip install -c requirements/unified-cu129.constraints.txt -e '.[scienceworld]'
export JAVA_HOME=/path/to/jdk-17
export PATH="$JAVA_HOME/bin:$PATH"
java -version
args=(--benchmark scienceworld --size 27b
      --sft-python "$PWD/.venv-sft/bin/python"
      --output-dir "$PWD/runs/scienceworld-27b-01")
memdist plan  "${args[@]}"
memdist check "${args[@]}"
memdist run   "${args[@]}"
```

## What to check in the plan

All three sizes use FP32 SFT parameter storage and full interaction history.
The selector considers four candidates. The YAML setting `memory.max_count=2`
sets `memory_settings.selection.top_k2` to two, including on 27B.
The minimum retrieval similarity is 0.7740756394585467. The environment
allows 20 actions. Each discovery batch has 512 unique training tasks.
Validation uses 128 tasks and Test uses 200. Each evaluation has three replicates.

The agent uses the current observation and earlier turns. Invalid actions
consume an environment step. During SFT, the adapter removes retrieved memory
and the current teacher thought, then supervises the action. The context
limit is 65,536 tokens for policy inference and 16,384 for SFT.

## How scores are used

Let `g` denote the native task score.

- Memory utility uses `g / 100` as the update target with learning rate 0.1.
- Selection keeps the first trainable teacher trajectory with a score of at
  least 75 that strictly improves on the unaided parent. A full-score
  parent skips teacher sampling.
- Validation uses the paired mean of `(g + 100) / 200`. For a parent with
  native mean score `b`, both teacher and student must improve by at least
  `(100 - b) / 20` native points.
- The reported success rate counts tasks completed with 100 points.

Training and evaluation use seed 42 by default. The
[seed override script](../scripts/scienceworld/run_formal.py) also accepts
43 or 44 for independent training runs. It changes discovery, acquisition
and SFT seeds while holding evaluation seeds and task order fixed.
Run it with `--help` for its required model and output paths.

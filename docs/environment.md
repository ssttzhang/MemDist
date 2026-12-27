# GPU installation

Use Linux x86-64, Python 3.12, eight GPUs, a CUDA 12.9 compatible driver,
a matching local toolkit with `nvcc`, and a C++ compiler. The paper profiles
use eight H20 GPUs. Allow space for local weights, optimizer state and
rollout records. Start from the source root and keep model downloads
and run outputs outside version control.

For CPU tests see [validation](validation.md). For training, create separate
environments for rollout and supervised fine-tuning. Install just the
simulator dependencies for the benchmark you intend to run. Different
benchmarks can use separate rollout environments.

## Rollout environment

```bash
python3.12 -m venv .venv-rollout
source .venv-rollout/bin/activate
python -m pip install --upgrade pip setuptools wheel ninja packaging
python -m pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 \
  --index-url https://download.pytorch.org/whl/cu129
python -m pip install -c requirements/unified-cu129.constraints.txt \
  -r requirements/rollout.txt -e .
python -m pip check
deactivate
```

## SFT environment

```bash
python3.12 -m venv .venv-sft
source .venv-sft/bin/activate
python -m pip install --upgrade pip setuptools wheel ninja packaging
python -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -c requirements/unified-cu129.constraints.txt \
  -r requirements/sft.txt -e .
python -m pip install --no-build-isolation causal-conv1d==1.7.0
python -m pip check
python - <<'PY'
import torch
import causal_conv1d
from fla.modules import FusedRMSNormGated
from fla.ops.gated_delta_rule import chunk_gated_delta_rule, fused_recurrent_gated_delta_rule
print(torch.__version__, torch.version.cuda, torch.cuda.device_count())
print(causal_conv1d.__version__)
PY
deactivate
```

Install `causal-conv1d` after Torch. The extension imports Torch during the
build, and a local compile requires CUDA headers and a matching compiler.
Both environments install `fla-core` and `flash-linear-attention` at 0.4.1.
The latter's 0.4.0 release requires an older core. This pairing preserves
the 0.4.1 kernels used by Qwen3.5 and lets the installer check dependencies.

The rollout requirements select public SGLang 0.5.10.post1. The experiments
used a separate build with the same version string. Library versions alone
do not guarantee identical GPU behavior. Validate policy generation,
embedding requests, a training update and checkpoint reload on the target
hardware before comparing speed or success rates.

## Models

Activate the rollout environment and download the desired policy and the
shared embedding model. Use a fresh directory for each model.

```bash
source .venv-rollout/bin/activate
hf download Qwen/Qwen3.5-9B --local-dir ./models/Qwen3.5-9B
# hf download Qwen/Qwen3.5-27B --local-dir ./models/Qwen3.5-27B
# hf download Qwen/Qwen3.5-35B-A3B --local-dir ./models/Qwen3.5-35B-A3B
hf download Qwen/Qwen3-Embedding-0.6B --local-dir ./models/Qwen3-0.6B-Embedding
```

For a 27B checkpoint with an older tokenizer template, create a separate
view referencing the original weights and pass `--model ./models/official-27b`
to the CLI. Use the official model's chat template.

```bash
python scripts/reproduction/prepare_qwen35_27b_model_view.py \
  ./models/Qwen3.5-27B ./models/official-27b \
  --template /path/to/official/chat_template.jinja
```

AutomationBench requires its own [tool-aware view](automationbench.md).

## ALFWorld text assets

```bash
source .venv-rollout/bin/activate
python -m pip install -c requirements/unified-cu129.constraints.txt -e '.[alfworld]'
export ALFWORLD_DATA="$PWD/datasets/alfworld"
mkdir -p "$ALFWORLD_DATA"
alfworld-download
test -d "$ALFWORLD_DATA/json_2.1.1"
python -m pip check
```

The paper profiles use the official train split, `valid_seen` for validation
and `valid_unseen` for Test. For a different dataset location, also pass
`--data-root "$ALFWORLD_DATA"` to the CLI.

## WebShop small-catalog assets

Use Java 11 for the Pyserini 0.17 Lucene index. Install these extra packages
in the WebShop rollout environment before preparing the data.

```bash
source .venv-rollout/bin/activate
export JAVA_HOME=/path/to/jdk-11
export PATH="$JAVA_HOME/bin:$PATH"
python -m pip install -c requirements/unified-cu129.constraints.txt \
  -r requirements/webshop.txt -r requirements/data.txt
python -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.7.1/en_core_web_sm-3.7.1-py3-none-any.whl
python -m pip check
python -m memdist.benchmarks.webshop.environment.prepare --output-root "$PWD/datasets/webshop"
```

The preparation command downloads the public data files and builds the
search index for the 1,000-product catalog. The text simulator is included
under [vendor](../python/memdist/benchmarks/webshop/environment/vendor/README.md).

## ScienceWorld and AutomationBench

- [ScienceWorld](scienceworld.md) uses Java 17, ScienceWorld 1.2.3 and Py4J.
- [AutomationBench](automationbench.md) uses a separate Python 3.13 worker
  installed from the upstream project and a dedicated model view.

After installing the simulator, follow the [run example](../README.md#train-and-evaluate)
with the corresponding benchmark and model size.

# 配置 GPU 训练环境

使用 Linux x86-64、Python 3.12、八张 GPU、兼容 CUDA 12.9 的驱动、
配套且包含 `nvcc` 的本地工具包，以及 C++ 编译器。论文配置使用八张 H20 GPU。
请为本地权重、优化器状态和 rollout 记录预留空间。从源码根目录开始操作，
模型下载和运行输出不要纳入版本控制。

CPU 测试见[验证指南](validation.md)。训练时，为 rollout 和监督微调分别创建环境。
只安装计划运行的基准所需的模拟器依赖。不同基准可以使用独立的 rollout 环境。

## Rollout 环境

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

## SFT 环境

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

先安装 Torch，再安装 `causal-conv1d`。该扩展在构建时会导入 Torch，
本地编译还需要 CUDA 头文件和配套编译器。两个环境中的 `fla-core` 和
`flash-linear-attention` 均安装 0.4.1 版；后者的 0.4.0 版要求较旧的 core。
这一版本配对保留了 Qwen3.5 使用的 0.4.1 内核，也让安装器能够检查依赖关系。

Rollout 依赖选择公开发布的 SGLang 0.5.10.post1。实验使用了版本字符串相同的另一构建版本。
仅凭库版本无法保证 GPU 行为一致。在比较速度或成功率前，请在目标硬件上验证策略生成、
嵌入请求、一次训练更新和检查点重新加载。

## 模型

激活 rollout 环境，下载所需的策略模型和共用的嵌入模型。每个模型使用一个新目录。

```bash
source .venv-rollout/bin/activate
hf download Qwen/Qwen3.5-9B --local-dir ./models/Qwen3.5-9B
# hf download Qwen/Qwen3.5-27B --local-dir ./models/Qwen3.5-27B
# hf download Qwen/Qwen3.5-35B-A3B --local-dir ./models/Qwen3.5-35B-A3B
hf download Qwen/Qwen3-Embedding-0.6B --local-dir ./models/Qwen3-0.6B-Embedding
```

如果 27B 检查点使用较旧的 tokenizer 模板，请创建引用原始权重的独立视图，
并向 CLI 传入 `--model ./models/official-27b`。使用官方模型的对话模板。

```bash
python scripts/reproduction/prepare_qwen35_27b_model_view.py \
  ./models/Qwen3.5-27B ./models/official-27b \
  --template /path/to/official/chat_template.jinja
```

AutomationBench 需要专用的[支持工具调用的模型视图](automationbench.md)。

## ALFWorld 文本资源

```bash
source .venv-rollout/bin/activate
python -m pip install -c requirements/unified-cu129.constraints.txt -e '.[alfworld]'
export ALFWORLD_DATA="$PWD/datasets/alfworld"
mkdir -p "$ALFWORLD_DATA"
alfworld-download
test -d "$ALFWORLD_DATA/json_2.1.1"
python -m pip check
```

论文配置使用官方 train 划分训练、`valid_seen` 验证、`valid_unseen` 测试。
如果数据集位于其他位置，还需向 CLI 传入 `--data-root "$ALFWORLD_DATA"`。

## WebShop 小商品库资源

Pyserini 0.17 的 Lucene 索引使用 Java 11。在准备数据前，
先在 WebShop rollout 环境中安装以下额外依赖包。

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

准备命令会下载公开数据文件，并为包含 1,000 件商品的商品库构建搜索索引。
文本模拟器包含在 [vendor](../python/memdist/benchmarks/webshop/environment/vendor/README.md) 中。

## ScienceWorld 与 AutomationBench

- [ScienceWorld](scienceworld.md) 使用 Java 17、ScienceWorld 1.2.3 和 Py4J。
- [AutomationBench](automationbench.md) 使用从上游项目安装的独立 Python 3.13 worker，
  以及专用的模型视图。

安装模拟器后，按照[运行示例](../README.md#train-and-evaluate)操作，
选择对应的基准和模型规模。

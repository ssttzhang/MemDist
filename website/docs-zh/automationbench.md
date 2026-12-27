# AutomationBench

本项目的三个配置沿用 MemDist 论文中 Qwen3.5-9B、Qwen3.5-27B 和
Qwen3.5-35B-A3B 在 AutomationBench 上的实验流程，均从公开权重和空记忆库开始。
随附的 seed-42 清单将 400 个复杂任务和全部 200 个简单任务分配给 Train，
另将各 100 个复杂任务分配给 Valid 和 Test。清单以公开的 AutomationBench 1.0.6
任务名称为键。[数据划分详情](../configs/automationbench/README.md)

## 安装与准备

使用[环境指南](environment.md)中的 rollout 和 SFT 环境。
在 rollout 环境中安装 MemDist 的 AutomationBench 客户端可选依赖。
下方独立的模拟器安装和原生任务划分检查在 CPU 上运行。
模拟器使用独立的 Python 3.13 环境，其中安装 Verifiers 0.2.1 和 Transformers 5.14.1。
源码发行包和 wheel 均提供 MemDist worker、配置和任务清单。
运行时只与本地模型服务通信，并使用官方检出目录中的模拟 SaaS 世界。
[AutomationBench 1.0.6 源码](https://github.com/zapier/AutomationBench/tree/4a8e1061254004d9dac807054eed33fad7d1ff14)
· [上游依赖锁定文件](https://raw.githubusercontent.com/zapier/AutomationBench/4a8e1061254004d9dac807054eed33fad7d1ff14/uv.lock)

在 MemDist 仓库根目录中执行以下命令，确保 `uv` 可用。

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

以下命令使用 9B。如需其他规模，将 `size` 设为 27b 或 moe，并将 `base_model`
指向对应的完整 Qwen3.5 模型。将模型配置、tokenizer 文件、权重索引和全部权重分片下载到该目录。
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

模型视图通过链接引用权重，复制较小的导出元数据文件，并在 `chat_template.jinja` 和
`tokenizer_config.json` 中保存配套模板。它修正 Qwen 工具调用历史的 JSON 渲染，
支持额外置于开头的 Memory 系统消息，并在需要时恢复已知的旧版 27B thinking 控制。
请保留源模型供视图访问。Actor、反思和辅助调用均禁用原生 thinking。
工具调用附带的普通 assistant 文本会保留在已观察到的历史和符合条件的 SFT 目标中。

`plan` 在 CPU 上解析配置。`check` 检查已安装的 GPU 包、模型元数据和已保存的任务划分。
上方独立的原生划分检查在 Python 3.13 中加载全部 800 个任务标识。
策略使用确定性推理、PyTorch 采样后端和随机种子 42。三个评估种子仍各不相同。

## 运行完整实验

正式配置使用八张 GPU，批大小为 64。如果所列资源已被占用，请在本地 YAML 副本中
设置 GPU 编号和四个端口字段。实验使用相同的运行时评估最终接受的学生模型。
这些配置为每个 episode 启动一个 Python worker 进程。

| 配置 | 服务拓扑 | 每个副本的并发 episode 数 |
|---|---:|---:|
| [9B](../configs/automationbench/qwen35-9b.yaml) | TP1 × 8 | 8 |
| [27B](../configs/automationbench/qwen35-27b.yaml) | TP4 × 2 | 32 |
| [35B-A3B](../configs/automationbench/qwen35-35b-a3b.yaml) | TP2 × 4 | 16 |

选择上方的一个正式 YAML，并在常规的 `memdist.cli plan`、`check` 和 `run` 命令中
使用同一文件。每个 YAML 都声明了 `paper_runtime`，启动模型服务和 SFT 子进程时，
会应用其中记录的设置。plan 和 check 报告在 `automationbench_runtime_options`
下显示实际生效的值。

三个正式配置均为 SFT 禁用 cuDNN SDPA，并启用按决策长度排序和前缀复用。
前缀复用的目标长度上限在 9B 和 27B 中为 2,048 tokens，在 35B-A3B 中为 512。
27B 配置将 SGLang 的两个 batch-invariant 矩阵乘法开关均设为 0。
27B 和 35B-A3B 配置还设置了各自记录的 SFT offload、FSDP 和缓存选项。

请从新 shell 中运行，以使用这些默认设置。对文档所述选项显式设置的环境变量仍会覆盖配置默认值。
不含 `paper_runtime` 的自定义 YAML 文件沿用通用的 AutomationBench 默认设置。

```bash
"$MEMDIST_PYTHON" -m memdist.cli run --benchmark automationbench --size "$size" --precision "$precision"
```

将检查点、Memory 以及完整的 provider 和模拟器轨迹保存在本地磁盘。
`automationbench.records_dir` 可以将小型实验记录镜像到另一位置。

## 训练与评估协议

- 每个外层轮次采样 128 个不同的 Train 任务。冻结的父模型使用不断演化的 Memory
  进行发现。教师评估在第 5 轮发现后开始，按需持续至第 8 轮。
  每个外层轮次中，无辅助的父模型都会进行一次新的三种子 Valid 评估，用于配对比较。
- 当无辅助父模型得分为 1.0 时，AWT 跳过教师采样。其余每个任务最多给教师五次尝试。
  保留的轨迹是首条可训练、严格改进且原生得分至少为 0.75 的轨迹，其权重为 1。
- BF16 全参数学生模型使用学习率 `1e-5`，最大序列长度为 131,072 tokens，
  累计训练计划为 11 个 epoch，在第 5、7、9 和 11 个 epoch 检查。
  SFT 使用实际工具历史和普通 assistant 文本，监督符合条件的 assistant 决策。
  注入的 Memory 从 SFT 上下文中移除。对于原生截断、格式错误或未声明的工具，
  在受影响的决策处不施加监督。
- 教师和学生的接受条件均为：在相同的 Valid 任务和种子上，至少提升无辅助父模型
  剩余平均任务得分提升空间的 5%。首个达标学生成为下一轮父模型。
  连续两个外层轮次未接受学生时停止，最多运行十个外层轮次。
- Actor 在 Train 上使用温度 0.8，在 Valid 和 Test 上使用温度 0.4；每轮最多生成
  4,096 tokens，上下文长度为 131,072 tokens，最多进行 50 轮模型交互，
  每个 episode 的时间预算为 1,200 秒。一旦达到原生满分成功，工具动作立即停止，
  即使此时仍处于多工具响应的执行过程中。未完成的运行在首次无工具回复时结束，
  并保留部分得分。超时 episode 在有记录时计入其部分得分，算作失败 episode，
  且不纳入 SFT。
- 原生任务得分采用 `[0,1]` 范围内的部分计分。论文中的成功率（SR）统计原生满分成功。
  其均值和样本标准差汇总种子 1001、1002 和 1003 在同一有序任务面板上的结果。
  每次 Valid 和 Test 评估均已运行全部三个种子。

## 报告最后接受的学生模型

正式的 `memdist run` 命令会关闭 Memory，在留出的 Test 上评估算法最后接受的学生一次。
完成后的 `result.json` 中，`stop.final_model_id` 标识该检查点，
`final_test` 保存其三种子评估。本地清理会保护已接受的父模型和最新完整检查点。
`stop.accepted_updates` 为零时，实验保留的是 Base。
因无改进而停止时会评估 Base；在 Base 状态下达到轮次上限而停止时，`final_test` 留空。

从 `progress.jsonl` 中取对应已接受学生的 Valid SR。
对于两个划分，`replicate_successes` 给出三次重复各自的成功数，分母均为 100。
报告这三个成功率的均值和样本标准差。
GPU-hours 从实验启动累计到被接受检查点写入完成，包含此前的 Valid 工作。
不计入后续训练和终末 Test。

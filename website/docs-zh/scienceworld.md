# ScienceWorld

安装 [rollout 和 SFT 环境](environment.md)，并下载策略模型和嵌入模型。
ScienceWorld 使用 Java 17。随附的[任务清单](../configs/scienceworld/selection.json)
包含任务标识和全部十个训练批次。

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

## 在 plan 中检查什么

三个模型规模均使用 FP32 存储 SFT 参数，并使用完整交互历史。
选择器考虑四个候选。YAML 设置 `memory.max_count=2` 将
`memory_settings.selection.top_k2` 设为二，27B 也如此。
最低检索相似度为 0.7740756394585467。环境允许 20 次动作。
每个发现批次包含 512 个不重复的训练任务。验证使用 128 个任务，Test 使用 200 个。
每次评估均包含三次重复。

智能体使用当前观测和此前的交互轮次。无效动作也会消耗一个环境步。
SFT 时，适配器先移除检索到的记忆和教师当前的思考，再对动作施加监督。
策略推理的上下文上限为 65,536 tokens，SFT 为 16,384。

## 如何使用分数

用 `g` 表示原生任务得分。

- 记忆效用以 `g / 100` 为更新目标，学习率为 0.1。
- 选择时保留第一条可训练、得分至少为 75 且严格优于无辅助父模型的教师轨迹。
  父模型获得满分时跳过教师采样。
- 验证使用 `(g + 100) / 200` 的配对均值。如果父模型的原生平均得分为 `b`，
  教师和学生均须至少提升 `(100 - b) / 20` 个原生分数点。
- 报告的成功率统计以 100 分完成的任务。

训练和评估默认使用种子 42。[切换随机种子的脚本](../scripts/scienceworld/run_formal.py)
也接受 43 或 44，用于独立训练运行。该脚本改变记忆发现、轨迹采样和 SFT 的种子，
同时保持评估种子和任务顺序不变。运行时加上 `--help`，查看所需的模型和输出路径。

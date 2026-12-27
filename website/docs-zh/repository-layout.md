# 阅读源码

## 代码位置

[configs/](../configs/README.md) 下有四个存放训练配置的目录，每个模型规模对应一个 YAML。CLI 在 [recipes.py](../python/memdist/recipes.py) 中解析配置，并用 [load_config](../python/memdist/config.py) 读取配置文件。运行 `memdist plan --benchmark webshop --size 9b` 可以查看实际生效的设置。

| 目录 | 职责 |
|---|---|
| [memdist/core](../python/memdist/core/) | 各轮的发现、轨迹筛选、训练与接受判定 |
| [memdist/contracts](../python/memdist/contracts/) | 核心代码、适配器和训练器共享的类型 |
| [memdist/benchmarks](../python/memdist/benchmarks/) | 四个基准的适配器、环境和共用的轨迹采样代码 |
| [memrl](../python/memrl/) | 记忆检索、记忆更新和任务执行 |
| [memdist/sft](../python/memdist/sft/) | 监督信号、损失、优化器和训练状态 |
| [memdist/runtime](../python/memdist/runtime/) | 启动模型服务、切换权重和导出检查点 |
| [memdist/ops](../python/memdist/ops/) | 保存和汇集运行结果 |

## 基准入口

| 基准 | 训练 | 环境 |
|---|---|---|
| ALFWorld | [MemRL 训练流程](../python/memdist/benchmarks/memrl_campaign.py) | 外部文本游戏的 [ALFWorld 配置模板](../python/memdist/benchmarks/alfworld/environment/config.yaml) |
| WebShop | [MemRL 训练流程](../python/memdist/benchmarks/memrl_campaign.py) | [内置模拟器](../python/memdist/benchmarks/webshop/environment/runtime.py)及单独准备的商品目录 |
| ScienceWorld | [训练流程](../python/memdist/benchmarks/scienceworld/campaign.py) | Java 模拟器的 [Python 适配器](../python/memdist/benchmarks/scienceworld/environment.py) |
| AutomationBench | [训练流程](../python/memdist/benchmarks/automationbench/campaign.py) | [会话](../python/memdist/benchmarks/automationbench/session.py)与[外部模拟器设置](automationbench.md) |

## 跟踪一轮训练

从 [run_outer](../python/memdist/core/campaign.py) 入手。它串联一轮训练的三个阶段，并返回下一轮所需的状态。

| 问题 | 从哪里读起 |
|---|---|
| 如何检索和更新记忆？ | [recall.py](../python/memrl/memory/recall.py)、[selection.py](../python/memrl/memory/selection.py)、[learner.py](../python/memrl/memory/learner.py) |
| 哪些示范用于 SFT？ | [paired_advantage.py](../python/memdist/core/paired_advantage.py)、[测试](../tests/core/test_paired_advantage.py) |
| 哪些输出计入损失？ | 各适配器的 `sft_data.py`、[records.py](../python/memdist/sft/records.py)、[probe.py](../python/memdist/sft/probe.py) |
| 什么时候更新权重？ | [workflow.py](../python/memdist/core/workflow.py)、[acceptance.py](../python/memdist/core/acceptance.py)、[按分数判定是否接受](../python/memdist/benchmarks/webshop/score_acceptance.py) |
| 哪些状态会保留到下一轮？ | [outer_loop.py](../python/memdist/core/outer_loop.py)、[memory_carry.py](../python/memdist/core/memory_carry.py) |
| 如何切换服务并恢复训练？ | [model_pool.py](../python/memdist/runtime/model_pool.py)、[model_trainer.py](../python/memdist/sft/model_trainer.py)、[H20 训练器](../python/memdist/sft/h20_trainer.py) |

在采样器中，`student_rollout` 指当前父模型在 SFT 之前不使用记忆进行的尝试。在适配器中，`control` 指验证任务集。论文中的所有配置都按 `last_accepted` 选取最终检查点。

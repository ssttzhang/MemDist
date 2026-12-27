# 基准配置

每个基准都有独立目录，内含三个配置。CLI 中的 `moe` 和 `35b-a3b` 指向同一个模型。

| 基准 | 9B | 35B-A3B | 27B |
|---|---|---|---|
| ALFWorld | [9B](alfworld/qwen35-9b.yaml) | [MoE](alfworld/qwen35-35b-a3b.yaml) | [27B](alfworld/qwen35-27b.yaml) |
| WebShop | [9B](webshop/qwen35-9b.yaml) | [MoE](webshop/qwen35-35b-a3b.yaml) | [27B](webshop/qwen35-27b.yaml) |
| ScienceWorld | [9B](scienceworld/qwen35-9b.yaml) | [MoE](scienceworld/qwen35-35b-a3b.yaml) | [27B](scienceworld/qwen35-27b.yaml) |
| AutomationBench | [9B](automationbench/qwen35-9b.yaml) | [MoE](automationbench/qwen35-35b-a3b.yaml) | [27B](automationbench/qwen35-27b.yaml) |

安装后可运行 `memdist plan --benchmark webshop --size moe` 查看配置。同样的参数也适用于 `check`、`run` 和 `stop`。在源码检出目录中也可直接传入 YAML 路径，例如 `memdist plan --config configs/webshop/qwen35-35b-a3b.yaml`。使用自定义配置时，为每次运行指定独立的输出目录。

[ScienceWorld](scienceworld/selection.json) 和 [AutomationBench](automationbench/task_split_seed42.json) 的任务清单与各自的配置放在同一目录中。数据集准备、随机种子和评估方式参见[复现指南](../docs/reproduction.md)。

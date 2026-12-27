# 论文配置与参考结果

每个 YAML 都对应一次从相应 Qwen3.5 检查点开始的新训练。Test SR 一列为论文报告的测试成功率，以百分比表示，给出同一选定模型三次评估的均值和样本标准差，可供比较各次运行结果。

| 基准 | 模型规模 | SFT 存储精度 | 最多注入记忆条数 | 教师示范最低要求 | Test SR (%) |
|---|---|---|---:|---|---:|
| ALFWorld | [9B](../configs/alfworld/qwen35-9b.yaml) | BF16 | 5 | 成功 | 87.06 ± 3.37 |
| ALFWorld | [35B-A3B](../configs/alfworld/qwen35-35b-a3b.yaml) | BF16 | 5 | 成功 | 92.29 ± 2.15 |
| ALFWorld | [27B](../configs/alfworld/qwen35-27b.yaml) | BF16 | 5 | 成功 | 90.80 ± 0.86 |
| WebShop | [9B](../configs/webshop/qwen35-9b.yaml) | BF16 | 2 | 1.00 | 67.58 ± 1.40 |
| WebShop | [35B-A3B](../configs/webshop/qwen35-35b-a3b.yaml) | BF16 | 1 | 0.75 | 60.24 ± 1.91 |
| WebShop | [27B](../configs/webshop/qwen35-27b.yaml) | BF16 | 2 | 1.00 | 64.53 ± 3.22 |
| ScienceWorld | [9B](../configs/scienceworld/qwen35-9b.yaml) | FP32 | 2 | 75/100 | 45.83 ± 1.26 |
| ScienceWorld | [35B-A3B](../configs/scienceworld/qwen35-35b-a3b.yaml) | FP32 | 2 | 75/100 | 61.00 ± 1.73 |
| ScienceWorld | [27B](../configs/scienceworld/qwen35-27b.yaml) | FP32 | 2 | 75/100 | 68.67 ± 1.76 |
| AutomationBench | [9B](../configs/automationbench/qwen35-9b.yaml) | BF16 | 3 | 0.75 | 11.67 ± 1.15 |
| AutomationBench | [35B-A3B](../configs/automationbench/qwen35-35b-a3b.yaml) | BF16 | 3 | 0.75 | 14.67 ± 1.53 |
| AutomationBench | [27B](../configs/automationbench/qwen35-27b.yaml) | BF16 | 3 | 0.75 | 27.33 ± 2.08 |

## 配置说明

- **ALFWorld。** 9B 和 MoE 教师新增的成功次数须达到父模型失败次数的 10%。27B 教师和所有学生的要求为 5%。27B 配置在筛选后删除重复的记忆条目，不补位。9B 配置使用 Torch 卷积后端。当前采样器会跳过父模型已成功的任务。早期 ALFWorld 的计时包含教师在这些任务上的工作，因此重跑时教师的尝试次数可能更少。
- **WebShop。** 对于 9B，只将两条入选记忆中的成功条目放入提示词，不补位。MoE 和 27B 使用已保存的条目。三个模型都使用固定的 128 道验证任务，以及由 109 道任务组成、商品未见的独立测试集。教师的多次尝试都针对同一道任务。
- **ScienceWorld。** 筛选器考察四条候选记忆，最多注入两条。每条保留的示范都须达到最低分数。是否接受候选模型由配对的任务平均分比较决定。报告成功率时，原生得分达到 100 才算成功。
- **AutomationBench。** 模拟器会为部分完成的任务计分。0.75 的最低分只用于教师示范。报告成功率时，完整完成任务才算成功。环境工作进程和策略服务运行在不同的环境中。

## 重跑实验

按[复现指南](reproduction.md)操作，在启动前检查解析后的运行计划。论文报告的是最后一个被接受的模型。在 ALFWorld 原始的 9B 和 MoE 实验中，所有被接受的学生中，验证成功率最高的也恰好是最后一个被接受的检查点。新的训练可能得到不同的结果。对同一检查点做三次评估，无法衡量独立训练运行之间的差异。

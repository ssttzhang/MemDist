# Benchmark utilities

Start training with the [MemDist CLI](../README.md). The scripts below serve
two purposes.

## Tools you can run

| Task | Entry point |
|---|---|
| Prepare the WebShop catalog and index | Follow the [WebShop instructions](../docs/environment.md#webshop-small-catalog-assets). [prepare_webshop_data.py](prepare_webshop_data.py) also calls the same Python module. |
| Prepare a local 27B model directory and chat template | [prepare_qwen35_27b_model_view.py](reproduction/prepare_qwen35_27b_model_view.py) |
| Prepare the AutomationBench model and tool template | [prepare_model_view.py](automationbench/prepare_model_view.py) uses [prepare_qwen_tool_history_template.py](automationbench/prepare_qwen_tool_history_template.py). |
| Verify or regenerate the AutomationBench task split | [generate_split.py](automationbench/generate_split.py) in the [simulator environment](../docs/automationbench.md) |
| Change the ScienceWorld training seed while keeping evaluation fixed | [run_formal.py](scienceworld/run_formal.py) in a source checkout. See [ScienceWorld](../docs/scienceworld.md). |

## Scripts MemDist calls automatically

- ScienceWorld runs batches through [run_memrl_batch.py](scienceworld/run_memrl_batch.py)
  and launches SFT through [train_block.sh](scienceworld/train_block.sh).
- AutomationBench launches [native_worker.py](automationbench/native_worker.py)
  for each episode. Its helpers handle [local services](automationbench/local_auxiliary.py),
  [provider replay](automationbench/native_provider_replay.py) and
  [context management](automationbench/context_management.py).

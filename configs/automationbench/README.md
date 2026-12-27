# AutomationBench configurations

See the [AutomationBench guide](../../docs/automationbench.md) for the three
paper profiles and terminal evaluation.
The [fixed task manifest](task_split_seed42.json) includes all 800 tasks from
AutomationBench 1.0.6.

The project split assigns all 200 simple tasks to Train. Across the six public
complex domains, 400 tasks go to Train, 100 to Valid, and 100 to Test. The seed-42
generator allocates near-equal per-domain quotas and shuffles each domain's
task-name-sorted list. Domains and quotas are saved in the manifest. Saved rows
define the evaluation order. Training samples 128 distinct tasks per outer
using a separate seed-42 schedule.

Native task names are globally unique. Numeric example IDs are metadata and
repeat across domains. [The split generator](../../scripts/automationbench/generate_split.py)
can regenerate or check the manifest against the pinned upstream checkout.

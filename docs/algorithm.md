# How MemDist trains an agent

A round starts with a parent model and a batch of training tasks. The
teacher uses the parent's weights together with memory. The student starts
from those same weights and learns to act without memory.

## Discovery

The parent interacts with the environment, retrieves experience, and updates
memory using feedback. Weights stay fixed. Each discovery pass uses the
same batch. After passes 5 through 8, the algorithm compares the read-only
memory teacher with the unaided parent on matched validation tasks. The
first teacher that passes proceeds to selection. A round with no qualifying
teacher ends without an SFT update.

## Selection

The sampler collects one unaided parent attempt per training task. If the
parent already achieves the maximum reward, the teacher skips that task.
On a remaining task, the teacher retrieves from read-only memory. A
demonstration must beat the parent strictly, reach the benchmark's
[minimum score](paper-recipes.md), and contain a trainable decision after
memory removal. Each task contributes at most one demonstration.

ALFWorld stops at the first teacher success and checks that trajectory for
training eligibility. The other benchmarks retry until the first usable
improvement or the attempt limit. For example, if a WebShop MoE parent
scores 0.60, a teacher score of 0.70 improves on it but misses the 0.75
minimum. A subsequent eligible trajectory scoring 0.80 is retained.

## Distillation

The adapters remove retrieved hints from the inputs. Observations and tool
results supply context. Only eligible assistant output tokens contribute
to negative log likelihood. AWT selects the training set, and the loss
gives each supervised token the same weight. Each adapter handles malformed
or truncated decisions before training.

The student trains for five epochs. If it does not pass validation, training
continues from the same optimizer state for two more epochs at a time,
through epoch 11. The student is compared with the unaided parent.
Passing the check ends the round and promotes the student.

## Validation and stopping

For ALFWorld the required increase in total successes is the ceiling of
the parent's failure count times the profile's required fraction. For the
other benchmarks, a candidate must close at least 5% of the gap between
the parent's mean task score and the maximum. Validation success rate and
the score used for acceptance can therefore move in different directions.

A round without a qualifying teacher, usable examples or an accepted
student keeps the parent. The next round uses the next batch and carries
forward the retained memory. Training stops after two consecutive rounds
without a promotion or after ten rounds. The last accepted model is evaluated
without retrieval. If no student was accepted, the parent remains the base
model. See [evaluation details](reproduction.md#results-and-cost).

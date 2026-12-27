"""Lazy adapter from a concrete SFT block runner to the trainer port."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass

from memdist.contracts import SFTExample, TrainingCheckpoint

TrainBlock = Callable[[str, Sequence[SFTExample], int, int], str]


@dataclass(frozen=True)
class SequentialModelTrainer:
    """Continue one training trajectory only as each checkpoint is requested."""

    train_block: TrainBlock

    def train(
        self,
        *,
        base_model_id: str,
        examples: Sequence[SFTExample],
        checkpoint_epochs: Sequence[int],
    ) -> Iterator[TrainingCheckpoint]:
        model_id = base_model_id
        completed_epoch = 0
        for target_epoch in checkpoint_epochs:
            model_id = self.train_block(model_id, examples, completed_epoch, target_epoch)
            completed_epoch = target_epoch
            yield TrainingCheckpoint(epoch=target_epoch, model_id=model_id)

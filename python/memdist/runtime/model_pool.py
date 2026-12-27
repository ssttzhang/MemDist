"""Small scoped model-pool controller used by the GPU launcher."""

from __future__ import annotations

import os
import subprocess
from dataclasses import dataclass, field


@dataclass
class ShellModelPool:
    start_command: tuple[str, ...]
    stop_command: tuple[str, ...]
    model_environment_variable: str = "MEMDIST_MODEL_PATH"
    prestarted_model_id: str | None = None
    _current_model: str | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self._current_model = self.prestarted_model_id

    def ensure(self, model_id: str) -> None:
        if self._current_model == model_id:
            return
        if self._current_model is not None:
            self.stop()
        environment = os.environ.copy()
        environment[self.model_environment_variable] = model_id
        subprocess.run(self.start_command, check=True, env=environment)
        self._current_model = model_id

    def stop(self) -> None:
        if self._current_model is None:
            return
        environment = os.environ.copy()
        environment[self.model_environment_variable] = self._current_model
        subprocess.run(self.stop_command, check=True, env=environment)
        self._current_model = None

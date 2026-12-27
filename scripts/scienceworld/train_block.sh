#!/usr/bin/env bash
set -euo pipefail
exec "${PYBIN:?SFT Python required}" -m memdist.benchmarks.scienceworld.train_entry "$@"

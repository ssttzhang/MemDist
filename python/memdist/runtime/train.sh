#!/usr/bin/env bash
set -euo pipefail
exec "${PYBIN:-python3}" -m memdist.runtime.train "$@"

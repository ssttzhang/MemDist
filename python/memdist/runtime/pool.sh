#!/usr/bin/env bash
set -euo pipefail
exec "${MEMDIST_RUNTIME_PYTHON:-python3}" -m memdist.runtime.pool "$@"

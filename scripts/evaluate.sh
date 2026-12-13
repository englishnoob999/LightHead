#!/usr/bin/env bash
# All first-party commands use python3, including python3-only CUDA images.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
exec python3 -m lighthead evaluate "$@"

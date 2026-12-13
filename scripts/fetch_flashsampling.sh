#!/usr/bin/env bash
# Clone only; do not install/change the GPU environment.
set -euo pipefail
DEST=${1:-third_party/FlashSampling}
if [[ ! -d "$DEST/.git" ]]; then
  mkdir -p "$(dirname "$DEST")"
  git clone --depth 1 https://github.com/FlashSampling/FlashSampling.git "$DEST"
fi
git -C "$DEST" rev-parse HEAD

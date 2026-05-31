#!/usr/bin/env bash
set -euo pipefail

echo "hello"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-}"
echo "GPU_TOOLS_SELECTED_UUIDS=${GPU_TOOLS_SELECTED_UUIDS:-}"

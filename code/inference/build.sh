#!/bin/bash
# Build the 38 Inference pages from code/inference/part1.md to part8.md. Usage: bash code/inference/build.sh
# The pictures are inside those files. The older scripts that first drew them stay in code/writings/llm-inference, code/sglang,
# code/serving, code/multigpu and code/vllm-colab; their assemblers wrote the long articles and are no longer used.
cd "$(dirname "$0")/../.." && exec python3 -I code/inference/split.py --publish "$@"

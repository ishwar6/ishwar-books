#!/bin/bash
# Rebuild the sketches and the page of the given parts (no argument: all eight). Usage: bash code/inference/build.sh 1 4
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/.venvs/attn/bin/python}
A=(x code/writings/llm-inference/p1_assemble.py code/writings/llm-inference/p2_assemble.py code/writings/llm-inference/p3_assemble.py
   code/inference/p4_assemble.py code/sglang/assemble.py code/serving/assemble.py code/multigpu/assemble.py code/vllm-colab/assemble.py)
for p in "${@:-1 2 3 4 5 6 7 8}"; do for n in $p; do
  [ -f code/inference/p$n.mjs ] && { node code/inference/p$n.mjs || exit 1; }
  $PY "${A[$n]}" || exit 1
done; done

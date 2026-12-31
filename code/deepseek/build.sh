#!/bin/bash
# Rebuild the sketches and the page of the given DeepSeek parts (no argument: all). Usage: bash code/deepseek/build.sh 4 10
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/.venvs/attn/bin/python}
for p in ${@:-1 2 3 4 5 6 7 8 9 11 10}; do
  [ -f code/deepseek/sketches_p$p.mjs ] && { node code/deepseek/sketches_p$p.mjs || exit 1; }
  $PY code/deepseek/assemble.py $p || exit 1
done

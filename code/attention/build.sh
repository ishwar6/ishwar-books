#!/bin/bash
# Rebuild the sketches and the page of the given attention parts (no argument: all four). Usage: bash code/attention/build.sh 1
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/.venvs/attn/bin/python}
for p in ${@:-1 2 3 4}; do
  [ -f code/attention/sketches_p$p.mjs ] && { node code/attention/sketches_p$p.mjs || exit 1; }
  $PY code/attention/assemble.py $p || exit 1
done

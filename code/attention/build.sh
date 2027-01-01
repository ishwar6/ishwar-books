#!/bin/bash
# Rebuild the sketches and the page of the given attention parts (no argument: all). Usage: bash code/attention/build.sh 1
cd "$(dirname "$0")/../.." || exit 1
PY=${PY:-$HOME/.venvs/attn/bin/python}
node code/attention/maps.mjs    # a mistake in one file is printed, and the other maps are still drawn
node code/attention/cards.mjs
for p in ${@:-1 5 2 3 4 6 7 8}; do
  [ -f code/attention/sketches_p$p.mjs ] && { node code/attention/sketches_p$p.mjs || exit 1; }
  [ $p = 7 ] && { $PY code/attention/equations.py || exit 1; }   # the lists of equations come from the other sources
  $PY code/attention/assemble.py $p $STRICT || exit 1
done

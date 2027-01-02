#!/bin/bash
# Build and check one part: bash build.sh <part>   (pictures, figures, sketches, maps, page, maths, tests). Scripts that measure are run by hand.
cd "$(dirname "$0")" || exit 1
P=~/.venvs/attn/bin/python; n=$1
: "${SA_DRAFT:?set SA_DRAFT to a folder outside the repo}"; export SA_DRAFT; mkdir -p "$SA_DRAFT"
$P figs.py
node sketches.mjs
node maps.mjs
for f in results/sa_part${n}_*_stdout.txt; do [ -f "$f" ] && b=$(basename $f _stdout.txt) && $P termshot.py $b | cut -d' ' -f1-2; done
out=$($P assemble.py $n --strict); echo "$out"
for s in $(echo "$out" | sed -n 's/.*wrote \([^ ]*\.md\).*/\1/p'); do (cd ../../.. && node code/papers/deepseek-superagent/check_md.mjs "$SA_DRAFT/$s"); done
[ -f test_part$n.py ] && $P test_part$n.py
$P check_quotes.py $n

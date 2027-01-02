#!/bin/bash
# Build and check one part: bash build.sh <part>   (pictures, figures, sketches, maps, page, maths, tests). Scripts that measure are run by hand.
cd "$(dirname "$0")" || exit 1
P=~/.venvs/attn/bin/python; n=$1
: "${V4_DRAFT:?set V4_DRAFT to a folder outside the repo}"; export V4_DRAFT; mkdir -p "$V4_DRAFT"
[ -z "$NOSHOTS" ] && [ -f shots_part$n.py ] && $P shots_part$n.py
[ -f figs_part$n.py ] && $P figs_part$n.py
[ -f sketches_$n.mjs ] && node sketches_$n.mjs
node maps.mjs
for f in results/v4_part${n}_*_stdout.txt; do [ -f "$f" ] && b=$(basename $f _stdout.txt) && $P termshot.py $b | cut -d' ' -f1-2; done
out=$($P assemble.py $n --strict); echo "$out"
for s in $(echo "$out" | sed -n 's/.*wrote \([^ ]*\.md\).*/\1/p'); do (cd ../../.. && node code/papers/deepseek-v4/check_md.mjs "$V4_DRAFT/$s"); done
[ -f test_part$n.py ] && $P test_part$n.py
$P check_quotes.py $n

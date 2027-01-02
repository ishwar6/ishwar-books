#!/bin/bash
# Every test and every quotation of the series, side by side. Usage: bash check_all.sh
cd "$(dirname "$0")" || exit 1
P=~/.venvs/attn/bin/python
for n in b 1 2 3 4 5 6 7 8 9; do $P test_part$n.py & done; wait
$P check_quotes.py b 1 2 3 4 5 6 7 8 9

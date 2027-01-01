#!/bin/sh
# runs the jobs of source 7 that train or load a model, one after the other
cd "$(dirname "$0")"
for n in letters scaling layer distill clean; do ~/.venvs/attn/bin/python h7_$n.py || echo "FAILED $n"; done

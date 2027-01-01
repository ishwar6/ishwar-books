#!/bin/bash
# Runs the scripts of source 3 that are named on the command line, one after the other.
cd "$(dirname "$0")" && export HF_HUB_OFFLINE=1
for s in "$@"; do echo "== $s"; ~/.venvs/attn/bin/python h3_$s.py 2>${TMPDIR:-/tmp}/h3_err_$s.txt || tail -3 ${TMPDIR:-/tmp}/h3_err_$s.txt; done

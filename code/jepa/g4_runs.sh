#!/bin/bash
# All runs of the page "train your own", one after the other on one GPU.
cd "$(dirname "$0")"; P=~/.venvs/attn/bin/python
run() { [ -f "results/$1.json" ] || $P g4_train.py "${@:2}"; }      # a finished run is not done again
run g4_pixels_e0_s0 --arm pixels --epochs 0
run g4_collapse_e4_s0 --arm collapse --epochs 4 --checks 8
run g4_ijepa_e10_s0 --arm ijepa --epochs 10 --checks 5 --seed 0
run g4_ijepa_e10_s1 --arm ijepa --epochs 10 --checks 5 --seed 1
run g4_ijepa_e10_s2 --arm ijepa --epochs 10 --checks 5 --seed 2
run g4_labels_e10_s0 --arm labels --epochs 10 --checks 5
run g4_sigreg_e10_s0 --arm sigreg --epochs 10 --checks 5
run g4_ijepa_e20_s0 --arm ijepa --epochs 20 --checks 5
# The small tests that the page quotes: two batch sizes, and two ways to start the patch layer
run g4_ijepa_p256_e5_s0 --batch 256 --epochs 5 --tag _p256
run g4_ijepa_p128_e5_s0 --batch 128 --epochs 5 --tag _p128
run g4_ijepa_init_default_e0_s0 --epochs 0 --tag _init_default
run g4_ijepa_init_small_e0_s0 --init small --epochs 0 --tag _init_small

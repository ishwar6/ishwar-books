"""Train two runs interleaved in one process, for an honest time comparison.

Why: on a laptop, speed drifts by tens of percent over minutes (heat, battery,
other apps). Two runs made one after the other see different machines. Here
the two runs take turns every --log-every steps (about 4 seconds), and the
order of the turns flips every round, so any drift hits both almost equally.
Each run's clock only counts its own turns.

Everything after "--a" configures run A, everything after "--b" run B; options
before "--a" are shared. Example:

  .venv/bin/python paired.py --tokens 30e6 --n-evals 30 --seed 1 --data-seed 1 \
      --a --name pair_s1_adamw --optimizer adamw --lr 3e-3 \
      --b --name pair_s1_muon  --optimizer muon  --lr 0.02 --aux-lr 3e-3
"""
import sys

from train import Run, parse_args


def main():
    argv = sys.argv[1:]
    ia, ib = argv.index("--a"), argv.index("--b")
    shared, a_args, b_args = argv[:ia], argv[ia + 1:ib], argv[ib + 1:]
    runs = [Run(parse_args(shared + a_args)), Run(parse_args(shared + b_args))]
    round_no = 0
    while not all(r.done for r in runs):
        order = runs if round_no % 2 == 0 else runs[::-1]
        for r in order:
            if not r.done:
                r.advance()
        round_no += 1
    for r in runs:
        r.finish()


if __name__ == "__main__":
    main()

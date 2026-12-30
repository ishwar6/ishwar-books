"""Per-seed comparison of a candidate against a baseline from interleaved pairs.

  .venv/bin/python compare_pairs.py --target 2.09 --seeds 4,5,6 \
      --base c_s{}_muon --cand c_s{}_combo --decay 0.99

{} is replaced by the seed. Crossing points are interpolated between evals.
The candidate is scored on raw weights, and on its average if --decay is given.
"""
import argparse
import statistics as st

from analyze import summarise

ap = argparse.ArgumentParser()
ap.add_argument("--target", type=float, required=True)
ap.add_argument("--seeds", required=True)
ap.add_argument("--base", required=True)
ap.add_argument("--cand", required=True)
ap.add_argument("--decay")
ap.add_argument("--base-decay", help="score the baseline on its average too (milestone 4)")
a = ap.parse_args()
seeds = a.seeds.split(",")
base = [summarise(a.base.format(s), a.target, a.base_decay) for s in seeds]

for decay in [None] + ([a.decay] if a.decay else []):
    cand = [summarise(a.cand.format(s), a.target, decay) for s in seeds]
    print(f"\ncandidate {'average ' + decay if decay else 'raw weights'} vs baseline {'average ' + a.base_decay if a.base_decay else 'raw weights'}, target {a.target}")
    for label, key in (("seconds to target", "interp_seconds"), ("tokens to target", "interp_tokens"),
                       ("total train seconds", "train_seconds")):
        r = [c[key] / b[key] if c[key] and b[key] else None for c, b in zip(cand, base)]
        ok = [x for x in r if x is not None]
        print(f"  {label:20s} ratio", ["never" if x is None else round(x, 3) for x in r],
              f"mean {st.mean(ok):.3f}" if ok else "", f"{sum(x < 1 for x in ok)}/{len(r)} faster")
    d = [c["final_val"] - b["final_val"] for c, b in zip(cand, base)]
    print("  final val difference      ", [round(x, 4) for x in d], f"mean {st.mean(d):+.4f}")
print("\nbaseline final val:", [round(b["final_val"], 4) for b in base],
      "| seconds to target:", [b["interp_seconds"] and round(b["interp_seconds"], 1) for b in base],
      "| failed:", [b["failed"] for b in base])

"""Summarise runs: final loss, and time/tokens to first reach a target val loss.

  .venv/bin/python analyze.py --target 2.20 runA runB ...
  .venv/bin/python analyze.py --target 2.20 --prefix pair_

"first eval" = the first scheduled evaluation at or below the target (what was
actually observed; resolution is one eval interval, 1M tokens here).
"interp" = linear interpolation between that eval and the one before it.
A run that never reaches the target, or that failed, is listed as such.
"""
import argparse
import json
import os


def load(name):
    d = os.path.join("runs", name)
    recs = [json.loads(l) for l in open(os.path.join(d, "log.jsonl"))]
    cfg = json.load(open(os.path.join(d, "config.json")))
    return cfg, [r for r in recs if r["kind"] == "eval"], [r for r in recs if r["kind"] == "failed"]


def to_target(evals, target):
    for prev, cur in zip(evals[:-1], evals[1:]):
        if cur["val_loss"] <= target:
            f = (prev["val_loss"] - target) / (prev["val_loss"] - cur["val_loss"])
            interp = {k: prev[k] + f * (cur[k] - prev[k]) for k in ("tokens", "train_seconds")}
            return cur, interp
    return None, None


def summarise(name, target, decay=None):
    """decay=None scores the raw weights; otherwise that average of the weights."""
    cfg, evals, failed = load(name)
    if decay:
        evals = [{**e, "val_loss": e["ema_val"][decay]} for e in evals]
    hit, interp = to_target(evals, target) if target else (None, None)
    return {
        "name": name + (f" ema{decay}" if decay else ""), "optimizer": cfg["optimizer"], "lr": cfg["lr"], "seed": cfg["seed"],
        "data_seed": cfg["data_seed"], "failed": bool(failed),
        "final_val": evals[-1]["val_loss"], "final_tokens": evals[-1]["tokens"],
        "train_seconds": evals[-1]["train_seconds"],
        "hit_tokens": hit["tokens"] if hit else None, "hit_seconds": hit["train_seconds"] if hit else None,
        "interp_tokens": interp["tokens"] if interp else None,
        "interp_seconds": interp["train_seconds"] if interp else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--prefix")
    ap.add_argument("--target", type=float)
    ap.add_argument("--json")
    args = ap.parse_args()
    names = list(args.runs)
    if args.prefix:
        names += sorted(n for n in os.listdir("runs") if n.startswith(args.prefix)
                        and os.path.exists(os.path.join("runs", n, "summary.json")))
    rows = []
    for n in names:
        rows.append(summarise(n, args.target))
        rows += [summarise(n, args.target, d) for d in load(n)[1][0].get("ema_val", {})]
    fmt = lambda v, s: "never" if v is None else s.format(v)
    print(f"target val loss: {args.target}")
    print("| run | opt | lr | seed | final val | tok to target (first eval / interp) | s to target (first eval / interp) | total s |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        status = " FAILED" if r["failed"] else ""
        print(f"| {r['name']}{status} | {r['optimizer']} | {r['lr']:g} | {r['seed']} | {r['final_val']:.4f} | "
              f"{fmt(r['hit_tokens'] and r['hit_tokens']/1e6, '{:.1f}M')} / {fmt(r['interp_tokens'] and r['interp_tokens']/1e6, '{:.2f}M')} | "
              f"{fmt(r['hit_seconds'], '{:.0f}')} / {fmt(r['interp_seconds'], '{:.0f}')} | {r['train_seconds']:.0f} |")
    if args.json:
        json.dump(rows, open(args.json, "w"), indent=1)


if __name__ == "__main__":
    main()

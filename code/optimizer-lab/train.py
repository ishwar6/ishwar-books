"""Train the model in model.py with a swappable optimizer and honest timing.

Examples
  .venv/bin/python train.py --overfit                      # sanity check, ~seconds
  .venv/bin/python train.py --name pilot --tokens 2e6      # short run on real data
  .venv/bin/python paired.py ...                           # two runs, interleaved (see paired.py)

What is held fixed across optimizers (so paired runs are comparable):
  --seed       -> initial weights (built on CPU, then moved to the device)
  --data-seed  -> the exact sequence of training batches
  the validation windows, the eval schedule (in tokens), float32 precision.

Timing: `train_seconds` counts only optimisation steps. The MPS queue is
flushed (torch.mps.synchronize) before every clock read, and evaluation time
is excluded.
"""
import argparse
import hashlib
import json
import math
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from model import GPT, GPTConfig
from optimizers import WeightAverage, build_optimizer, classify_params

SOURCE_FILES = ["train.py", "model.py", "optimizers.py", "prepare_data.py"]


def pick_device(requested):
    if requested != "auto":
        return requested
    return "mps" if torch.backends.mps.is_available() else "cpu"


def sync(device):
    """Block until queued GPU work is finished, so wall-clock reads are honest."""
    if device == "mps":
        torch.mps.synchronize()


def load_split(name):
    return np.memmap(os.path.join("data", f"{name}.bin"), dtype=np.uint16, mode="r")


def make_batch(tokens, starts, block_size, device):
    """Rows of block_size+1 consecutive tokens -> inputs x and next-token targets y."""
    idx = starts[:, None] + np.arange(block_size + 1)[None, :]
    chunk = torch.from_numpy(tokens[idx].astype(np.int64)).to(device)
    return chunk[:, :-1], chunk[:, 1:]


EVAL_BATCH = 64  # fixed, so every run is scored on the same 40*64 validation windows whatever its training batch


@torch.no_grad()
def evaluate(model, tokens, block_size, batch_size, n_batches, device):
    """Mean loss over the first n_batches*batch_size non-overlapping windows.
    The same windows every time, for every run."""
    model.eval()
    total = 0.0
    for b in range(n_batches):
        starts = (b * batch_size + np.arange(batch_size)) * (block_size + 1)
        x, y = make_batch(tokens, starts, block_size, device)
        total += model(x, y)[1].item()
    model.train()
    return total / n_batches


def lr_multiplier(step, total_steps, warmup_steps, final_frac, shape="cosine"):
    """Linear warmup to 1.0, then cosine (or straight-line) decay to final_frac."""
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    if shape == "linear":
        return final_frac + (1 - final_frac) * (1 - progress)
    return final_frac + (1 - final_frac) * 0.5 * (1 + math.cos(math.pi * progress))


def environment(device):
    def sh(*cmd):
        try:
            return subprocess.check_output(cmd, text=True).strip()
        except Exception:
            return "unknown"
    h = hashlib.sha256()
    for f in SOURCE_FILES:
        h.update(open(f, "rb").read())
    return {
        "python": sys.version.split()[0], "torch": torch.__version__, "numpy": np.__version__,
        "device": device, "precision": "float32 (no autocast)",
        "chip": sh("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_gb": round(int(sh("sysctl", "-n", "hw.memsize") or 0) / 2**30),
        "macos": platform.mac_ver()[0],
        "power": sh("sh", "-c", "pmset -g batt | head -1"),
        "low_power_mode": sh("sh", "-c", "pmset -g | grep -i lowpowermode"),
        "source_sha256": h.hexdigest()[:16],
        "command": " ".join(sys.argv),
    }


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="run")
    ap.add_argument("--optimizer", default="adamw")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--pair-norm", action="store_true", help="muon only: paired-neuron functional scaling (round 8)")
    ap.add_argument("--pair-shuffle", action="store_true", help="muon only: pair-norm with random pairing (negative control)")
    ap.add_argument("--vocab-rule", default=None, choices=["plain", "freq", "shuffle"],
                    help="muon only: orthogonalized step for the token table at --aux-lr (round 9); freq weights by token frequency")
    ap.add_argument("--input-rule", default=None, choices=["whiten", "newton", "rot", "mean", "meanrot"],
                    help="muon only: data-aware step from each layer's input statistics (round 10)")
    ap.add_argument("--input-every", type=int, default=None, help="steps between input-statistics refreshes (default 20)")
    ap.add_argument("--input-sub", type=int, default=None, help="newton only: sample this many token positions and use the cheap inverse")
    ap.add_argument("--left-pow", type=float, default=0.0, help="round 15: output-side power (0 = off); needs --input-rule")
    ap.add_argument("--left-damp", type=float, default=0.1)
    ap.add_argument("--left-rot", action="store_true", help="control: rotate the output-side matrix randomly")
    ap.add_argument("--input-damp", type=float, default=None, help="damping for --input-rule (default 0.1)")
    ap.add_argument("--beta1", type=float, default=None, help="Adam beta1 (default 0.9)")
    ap.add_argument("--beta2", type=float, default=None, help="Adam beta2 (default 0.95)")
    ap.add_argument("--aux-lr", type=float, default=None,
                    help="muon only: AdamW lr for the parameters Muon does not update")
    ap.add_argument("--other-lr", type=float, default=None,
                    help="muon only: AdamW lr for LayerNorm ('other') alone; default is --aux-lr")
    ap.add_argument("--hidden-wd", type=float, default=None,
                    help="muon only: weight decay for the Muon-updated matrices")
    ap.add_argument("--row-norm", action="store_true", default=None, help="muon only: NorMuon-style row scaling")
    ap.add_argument("--fixed-norm", action="store_true", default=None, help="muon only: Hyperball-style fixed weight norm")
    ap.add_argument("--polar", action="store_true", default=None, help="muon only: Polar Express coefficients")
    ap.add_argument("--cautious-wd", action="store_true", default=None, help="muon only: cautious weight decay")
    ap.add_argument("--decay-shape", default="cosine", choices=["cosine", "linear"])
    ap.add_argument("--ema", default="",
                    help="comma-separated decays; also evaluate these averages of the weights")
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--final-lr-frac", type=float, default=0.1)
    ap.add_argument("--tokens", type=float, default=2e6, help="training token budget")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--n-layer", type=int, default=6)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=256)
    ap.add_argument("--block-size", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0, help="initial weights")
    ap.add_argument("--data-seed", type=int, default=0, help="training batch order")
    ap.add_argument("--n-evals", type=int, default=20, help="evenly spaced evals (plus one at step 0)")
    ap.add_argument("--eval-batches", type=int, default=40)
    ap.add_argument("--eval-split", default="val", choices=["val", "test"],
                    help="'test' is the sealed split: only for the final milestone")
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overfit", action="store_true",
                    help="sanity check: memorise one tiny batch, no real training")
    return ap.parse_args(argv)


class Run:
    """One training run. `advance()` trains up to the next logging point and
    returns, so two runs can be interleaved in one process (see paired.py)."""

    def __init__(self, args):
        self.args = args
        self.device = device = pick_device(args.device)
        meta = json.load(open("data/meta.json"))
        self.train_tokens, self.val_tokens = load_split("train"), load_split(args.eval_split)

        # ---- model: built on CPU from --seed so every optimizer starts identically
        torch.manual_seed(args.seed)
        self.cfg = GPTConfig(vocab_size=meta["vocab_size"], block_size=args.block_size,
                             n_layer=args.n_layer, n_head=args.n_head, n_embd=args.n_embd)
        self.model = GPT(self.cfg).to(device)
        self.n_params = self.model.num_params()
        self.buckets = classify_params(self.model)
        self.named = dict(self.model.named_parameters())

        if args.overfit:
            args.name, self.total_steps, args.n_evals = "overfit", 300, 0
            args.batch_size, args.warmup_steps, args.final_lr_frac = 8, 10, 1.0
        self.tokens_per_step = args.batch_size * args.block_size
        if not args.overfit:
            self.total_steps = int(args.tokens // self.tokens_per_step)
        self.eval_steps = {round(self.total_steps * (i + 1) / args.n_evals) for i in range(args.n_evals)}

        self.opt = build_optimizer(args.optimizer, self.model, lr=args.lr, weight_decay=args.weight_decay,
                                   aux_lr=args.aux_lr, other_lr=args.other_lr, hidden_wd=args.hidden_wd,
                                   row_norm=args.row_norm, fixed_norm=args.fixed_norm,
                                   polar=args.polar, cautious_wd=args.cautious_wd,
                                   beta1=args.beta1, beta2=args.beta2,
                                   pair_norm=(args.pair_norm or args.pair_shuffle) or None, pair_shuffle=args.pair_shuffle or None,
                                   vocab_rule=args.vocab_rule, input_rule=args.input_rule, input_damp=args.input_damp, input_every=args.input_every, input_sub=args.input_sub,
                                   left_pow=args.left_pow or None, left_damp=args.left_damp if args.left_pow else None, left_rot=args.left_rot or None,
                                   token_freq=(np.bincount(self.train_tokens, minlength=meta["vocab_size"]) / len(self.train_tokens))
                                   if args.vocab_rule else None)

        self.averages = {d: WeightAverage(self.model, float(d)) for d in args.ema.split(",") if d}

        self.out_dir = os.path.join("runs", args.name)
        os.makedirs(self.out_dir, exist_ok=True)
        config = {**vars(args), "n_params": self.n_params, "total_steps": self.total_steps,
                  "tokens_per_step": self.tokens_per_step, "env": environment(device), "data": meta}
        json.dump(config, open(os.path.join(self.out_dir, "config.json"), "w"), indent=2)
        self.log = open(os.path.join(self.out_dir, "log.jsonl"), "w")
        print(f"[{args.name}] device={device} params={self.n_params:,} steps={self.total_steps} "
              f"tokens/step={self.tokens_per_step} optimizer={args.optimizer} lr={args.lr}")

        self.rng = np.random.default_rng(args.data_seed)          # the data order
        self.max_start = len(self.train_tokens) - args.block_size - 1
        self.fixed_starts = (self.rng.integers(0, self.max_start, size=args.batch_size)
                             if args.overfit else None)

        self.step = 0
        self.done = False
        self.failed = False
        self.pending = []        # (step, lr_mult, loss tensor, grad-norm tensor) not yet read back
        self.since_eval = []     # train losses since the previous eval
        self.last_loss = None
        self.train_seconds = 0.0
        self.val_loss = None
        if not args.overfit:
            self.val_loss = self.eval_and_log(None, None)
        self.model.train()

    def emit(self, rec):
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()

    def eval_and_log(self, train_loss, update_ratio):
        a = self.args
        t0 = time.perf_counter()
        val = evaluate(self.model, self.val_tokens, a.block_size, EVAL_BATCH, a.eval_batches, self.device)
        ema_val = {}
        for d, avg in self.averages.items():
            avg.swap()
            ema_val[d] = evaluate(self.model, self.val_tokens, a.block_size, EVAL_BATCH, a.eval_batches, self.device)
            avg.swap()
        hidden_norm = math.sqrt(sum(p.detach().pow(2).sum().item()
                                    for n, p in self.named.items() if self.buckets[n] == "hidden"))
        rec = {"kind": "eval", "ema_val": ema_val, "hidden_norm": hidden_norm, "step": self.step, "tokens": self.step * self.tokens_per_step,
               "train_seconds": self.train_seconds, "val_loss": val, "train_loss": train_loss,
               "update_ratio": update_ratio, "eval_seconds": time.perf_counter() - t0}
        self.emit(rec)
        tl = f"{train_loss:.4f}" if train_loss is not None else "  n/a "
        print(f"[{a.name}] step {self.step:5d} | {rec['tokens']/1e6:7.2f}M tok | "
              f"{self.train_seconds:7.1f}s train | train {tl} | val {val:.4f}"
              + "".join(f" | ema{d} {v:.4f}" for d, v in ema_val.items()))
        return val

    def advance(self):
        """Train until the next logging point (at most --log-every steps)."""
        a, model, opt, device = self.args, self.model, self.opt, self.device
        sync(device)
        t_start = time.perf_counter()            # the clock runs only inside this method
        while True:
            self.step += 1
            step = self.step
            starts = (self.fixed_starts if a.overfit
                      else self.rng.integers(0, self.max_start, size=a.batch_size))
            x, y = make_batch(self.train_tokens, starts, a.block_size, device)

            mult = lr_multiplier(step - 1, self.total_steps, a.warmup_steps, a.final_lr_frac, a.decay_shape)
            for g in opt.param_groups:
                g["lr"] = g["base_lr"] * mult

            if step in self.eval_steps:
                before = {n: p.detach().clone() for n, p in self.named.items()}

            _, loss = model(x, y)                    # LOSS: forward pass + cross-entropy
            opt.zero_grad(set_to_none=True)
            loss.backward()                          # GRADIENT: d(loss)/d(every parameter)
            grad_norm = torch.linalg.vector_norm(
                torch.stack([p.grad.norm() for p in model.parameters()]))
            opt.step()                               # UPDATE: optimizer changes the weights
            for avg in self.averages.values():       # counted in the training clock
                avg.update()

            self.pending.append((step, mult, loss.detach(), grad_norm))
            if step % a.log_every == 0 or step in self.eval_steps or step == self.total_steps:
                break

        sync(device)                                 # flush GPU work before reading the clock
        self.train_seconds += time.perf_counter() - t_start
        for s, m, l, g in self.pending:              # .item() here, not every step
            self.last_loss = l.item()
            self.since_eval.append(self.last_loss)
            self.emit({"kind": "train", "step": s, "tokens": s * self.tokens_per_step,
                       "loss": self.last_loss, "grad_norm": g.item(), "lr_mult": m})
        self.pending.clear()
        if not math.isfinite(self.last_loss):
            self.emit({"kind": "failed", "step": step, "reason": "non-finite training loss"})
            print(f"[{a.name}] FAILED: non-finite training loss at step {step}")
            self.failed = self.done = True
            return

        if step in self.eval_steps:
            # Size of this one step relative to the weights, per parameter bucket.
            ratio = {}
            for b in ("embed", "hidden", "other"):
                names = [n for n in self.named if self.buckets[n] == b]
                du = math.sqrt(sum((self.named[n].detach() - before[n]).pow(2).sum().item() for n in names))
                w = math.sqrt(sum(before[n].pow(2).sum().item() for n in names))
                ratio[b] = du / w
            self.val_loss = self.eval_and_log(float(np.mean(self.since_eval)), ratio)
            self.since_eval.clear()
        elif a.overfit and step % 50 == 0:
            print(f"step {step:4d} | loss {self.last_loss:.4f}")
        if step >= self.total_steps:
            self.done = True

    def finish(self):
        a = self.args
        tokens_done = self.step * self.tokens_per_step
        summary = {"name": a.name, "optimizer": a.optimizer, "lr": a.lr,
                   "n_params": self.n_params, "steps": self.step, "tokens": tokens_done,
                   "train_seconds": self.train_seconds,
                   "tokens_per_second": tokens_done / self.train_seconds if self.train_seconds else None,
                   "final_val_loss": self.val_loss, "failed": self.failed,
                   "final_train_loss_last_step": self.last_loss}
        if a.overfit:
            final = float(np.mean(self.since_eval[-10:]))
            summary["final_train_loss_mean_last_10"] = final
            summary["overfit_passed"] = final < 0.1
            print(f"overfit check: mean loss over last 10 steps = {final:.4f} "
                  f"(chance = ln({self.cfg.vocab_size}) = {math.log(self.cfg.vocab_size):.2f}) -> "
                  f"{'PASS' if final < 0.1 else 'FAIL'}")
        json.dump(summary, open(os.path.join(self.out_dir, "summary.json"), "w"), indent=2)
        print(json.dumps(summary, indent=2))
        return summary


def main():
    run = Run(parse_args())
    while not run.done:
        run.advance()
    run.finish()


if __name__ == "__main__":
    main()

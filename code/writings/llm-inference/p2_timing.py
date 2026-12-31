"""Part 2: the time to produce one more token, with and without a KV cache, and for a batch of 1 and of 16.
Both sides do the same work: they process a text of exactly n tokens and pick the next token (argmax).
Without the cache, all n tokens go through the model. With it, n - 1 are in the cache and token n goes through.
The cache is cut back to n - 1 tokens before each repeat, outside the timed part.
The fastest of 25 runs counts, because other programs on the machine can only make a run slower.
Qwen2.5-0.5B in BF16 on an Apple GPU. Output: results/p2_timing.json and p2_timing_stdout.txt"""
import inspect, json, os, platform, statistics, time
import torch, transformers
from transformers import AutoModelForCausalLM, DynamicCache

HERE = os.path.dirname(os.path.abspath(__file__))
DEV, sync = "mps", torch.mps.synchronize          # "cuda", torch.cuda.synchronize on NVIDIA
REPS = 25
model = AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-0.5B", dtype=torch.bfloat16).to(DEV).eval()
# the argument was renamed from past_key_values to cache in Transformers 5.24
NAME = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
lines = []


def say(s):
    print(s, flush=True); lines.append(s)


def fastest_ms(fn, before=lambda first: None):
    ts = []
    for r in range(REPS + 2):                     # the first two are warm-up
        before(r == 0); sync()
        t = time.perf_counter(); fn(); sync()
        ts.append((time.perf_counter() - t) * 1000)
    return min(ts[2:]), statistics.median(ts[2:])


def next_token(x, cache=None):
    kw = {NAME: cache} if cache is not None else {}
    return model(input_ids=x, use_cache=cache is not None, logits_to_keep=1, **kw).logits[:, -1].argmax(-1)


out = {"torch": torch.__version__, "transformers": transformers.__version__, "reps": REPS, "rows": []}
say(f"Qwen2.5-0.5B, bfloat16, {DEV}, PyTorch {torch.__version__}, Transformers {transformers.__version__}, fastest of {REPS} runs (median in brackets)")
with torch.inference_mode():
    for batch, lengths in ((1, (128, 512, 1024, 2048, 4096, 8192)), (16, (128, 1024, 4096, 8192))):
        for n in lengths:
            torch.manual_seed(n)
            x = torch.randint(0, model.config.vocab_size, (batch, n), device=DEV)
            row = {"batch": batch, "n": n}
            if batch == 1:
                row["none"] = fastest_ms(lambda: next_token(x))
            cache = DynamicCache(config=model.config)
            for a in range(0, n - 1, 1024):       # fill the cache in pieces, to keep the working memory small
                next_token(x[:, a:min(a + 1024, n - 1)], cache)
            row["kv"] = fastest_ms(lambda: next_token(x[:, -1:], cache), lambda first: first or cache.crop(-1))   # take the last token out again
            assert cache.get_seq_length() == n
            fmt = lambda v: f"{v[0]:6.1f} ms ({v[1]:.1f})"
            say(f"batch {batch:2d}, {n:5d} tokens: " + (f"no cache {fmt(row['none'])}, " if "none" in row else "") + f"cache {fmt(row['kv'])}"
                + (f", {row['none'][0] / row['kv'][0]:.1f} times" if "none" in row else f", {batch * 1000 / row['kv'][0]:.0f} tokens per second together"))
            out["rows"].append(row)
            del cache; torch.mps.empty_cache()
json.dump(out, open(os.path.join(HERE, "results", "p2_timing.json"), "w"), indent=1)
open(os.path.join(HERE, "results", "p2_timing_stdout.txt"), "w").write("\n".join(lines) + "\n")

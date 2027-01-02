"""Part 10: the work that a Quick Instruction can save. We time two forward passes of Qwen2.5-0.5B: 4,000 random tokens without a cache, and one more
token with those 4,000 in the cache. No chat, no side answer, one length only. --report prints the saved result again without a new measurement."""
import json, os, sys, time, statistics as st
import torch
from transformers import AutoModelForCausalLM
from common import Log, save, heavy, RESULTS

NAME, N = 'Qwen/Qwen2.5-0.5B', 4000


def report(d):
    log = Log('v4_part10_quick'); a, b = d['all_read'], d['all_quick']; log(f'{NAME} on a Mac, {N:,} random tokens, middle of {len(a)} runs after a warm-up')
    log(f'one step that reads all {N:,} tokens, no cache: {d["read"]:.0f} ms   (from {min(a):.0f} to {max(a):.0f})')
    log(f'one step that reads 1 more token, with the cache: {d["quick"]:.0f} ms   (from {min(b):.0f} to {max(b):.0f})'); log(f'the first takes {d["read"] / d["quick"]:.0f} times as long')


if '--report' in sys.argv: report(json.load(open(os.path.join(RESULTS, 'v4_part10_quick.json')))); sys.exit()
with heavy('v4 part10 quick'), torch.no_grad():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'; m = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to(dev).eval(); torch.manual_seed(0)
    x = torch.randint(1000, 50000, (1, N), device=dev); one = torch.tensor([[1234]], device=dev)
    def clock(f): t = time.perf_counter(); r = f(); r.logits[0, -1, 0].item(); return (time.perf_counter() - t) * 1000, r
    read, quick = [], []
    for i in range(33):                                                                     # the first 3 rounds warm up both steps and are not counted
        t, r = clock(lambda: m(x, use_cache=True, logits_to_keep=1)); u = clock(lambda: m(one, past_key_values=r.past_key_values))[0]
        if i >= 3: read.append(t); quick.append(u)
d = {'read': st.median(read), 'quick': st.median(quick), 'all_read': read, 'all_quick': quick}; report(d); save('v4_part10_quick', d)

"""Part 1: the benchmark of the article, with every timing saved. Qwen2.5-0.5B (BF16) on the GPU, random token ids.
Each prefill and each decode step is timed several times; the median and the fastest are saved.
Run: python p1_timing.py  ->  results/p1_timing.json, results/p1_timing_stdout.txt"""
import json, os, statistics, time
import torch, transformers
from transformers import AutoModelForCausalLM, DynamicCache

DEV = 'cuda' if torch.cuda.is_available() else 'mps'
sync = torch.cuda.synchronize if DEV == 'cuda' else torch.mps.synchronize
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B', dtype=torch.bfloat16).to(DEV).eval()
OUT, LOG = {'torch': torch.__version__, 'transformers': transformers.__version__, 'load_before': os.getloadavg()[0], 'prefill': {}, 'decode': {}}, []


def log(s):
    print(s, flush=True); LOG.append(s)


@torch.inference_mode()
def step(x, cache):
    out = model(input_ids=x, past_key_values=cache, logits_to_keep=1)
    return out.logits[:, -1:].argmax(-1), out.past_key_values


def ids(b, n):
    return torch.randint(0, model.config.vocab_size, (b, n), device=DEV)


def timed(f):
    sync(); t = time.perf_counter(); r = f(); sync()
    return (time.perf_counter() - t) * 1e3, r


log(f"device {DEV}, torch {OUT['torch']}, transformers {OUT['transformers']}, load average before {OUT['load_before']:.1f}")
# first, in a fresh process: after the large batches below, the same loop is about a third slower


def write():
    tok, cache = step(ids(1, 512), DynamicCache())
    sync(); t = time.perf_counter()
    for _ in range(512):
        tok, cache = step(tok, cache)
    sync()
    return (time.perf_counter() - t) * 1e3


write()
OUT['write_512'] = [write() for _ in range(3)]
log('write 512 tokens after a 512-token prompt, three runs: ' + ', '.join(f'{v:,.0f}' for v in OUT['write_512']) + ' ms')
for n in (16, 256, 512, 1024, 2048, 8192):
    x = ids(1, n); step(x, DynamicCache())
    ms = [timed(lambda: step(x, DynamicCache()))[0] for _ in range(9 if n < 4096 else 5)]
    OUT['prefill'][n] = dict(median=statistics.median(ms), fastest=min(ms))
    log(f'prefill {n:5d} tokens: median {statistics.median(ms):7.1f} ms, fastest {min(ms):7.1f} ms, {n / statistics.median(ms) * 1e3:7,.0f} tokens/s')
for b in (1, 2, 4, 8, 16, 32, 64, 128):
    tok, cache = step(ids(b, 512), DynamicCache()); ms = []
    for _ in range(30):
        t, (tok, cache) = timed(lambda: step(tok, cache)); ms.append(t)
    ms = ms[3:]
    OUT['decode'][b] = dict(median=statistics.median(ms), fastest=min(ms))
    log(f'decode batch {b:3d}: median {statistics.median(ms):6.2f} ms per step, fastest {min(ms):6.2f} ms, {b / statistics.median(ms) * 1e3:6,.0f} tokens/s')
here = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
json.dump(OUT, open(os.path.join(here, 'p1_timing.json'), 'w'), indent=1)
open(os.path.join(here, 'p1_timing_stdout.txt'), 'w').write('\n'.join(LOG) + '\n')

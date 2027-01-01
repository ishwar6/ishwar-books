"""How many numbers does a token need? GPT-2 small, full attention, 12 heads.
For every layer: put the keys and values of all heads of one token in one row (1,536 numbers), find the best r directions
(singular value decomposition, on one book), and then run the model on another book with every row replaced by its
projection on these r directions. Writes results/part6_lowrank.json. About a minute on an Apple M5 Pro."""
import json, math, os, time, torch
from transformers import AutoModelForCausalLM, AutoTokenizer
HERE = os.path.dirname(os.path.abspath(__file__))
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained('gpt2')
model = AutoModelForCausalLM.from_pretrained('gpt2', dtype=torch.float32).to(dev).eval()
blocks, D = model.transformer.h, model.config.n_embd


def pieces(num, count, start, n=1024):
    t = open(os.path.expanduser(f'~/.cache/gutenberg_{num}.txt')).read()
    ids = tok(t[start:start + count * n * 8], return_tensors='pt').input_ids[0]
    return ids[:count * n].view(count, n)


fit, test = pieces(1661, 16, 20000), pieces(1342, 8, 50000)
state = {'mode': 'run', 'rows': [[] for _ in blocks], 'proj': None}


def hook(i):
    def f(mod, inp, out):                                  # c_attn gives q, k, v side by side, 768 numbers each
        kv = out[..., D:]
        if state['mode'] == 'collect': state['rows'][i].append(kv.reshape(-1, 2 * D).cpu())
        if state['proj']:
            mean, P = state['proj'][i]
            return torch.cat([out[..., :D], (kv - mean) @ P @ P.T + mean], -1)
    return f


for i, b in enumerate(blocks): b.attn.c_attn.register_forward_hook(hook(i))


@torch.no_grad()
def ppl():
    s, n = 0.0, 0
    for row in test:
        lp = model(row[None].to(dev)).logits[0, :-1].float().log_softmax(-1)
        s -= lp.gather(1, row[1:, None].to(dev)).sum().item(); n += len(row) - 1
    return math.exp(s / n)


t0 = time.time()
state['mode'] = 'collect'
with torch.no_grad():
    for row in fit: model(row[None].to(dev))
state['mode'] = 'run'
basis, need = [], {'0.9': [], '0.99': []}
for rows in state['rows']:
    M = torch.cat(rows).double(); mean = M.mean(0)
    lam, V = torch.linalg.eigh((M - mean).T @ (M - mean))   # the squared singular values, and the directions
    lam, V = lam.flip(0).clamp(min=0), V.flip(1)
    part = lam.cumsum(0) / lam.sum()
    for k in need: need[k].append(int((part < float(k)).sum()) + 1)
    basis.append((mean.float(), V.float(), part))
ranks = [64, 128, 256, 384, 512, 768]
out = {'model': 'gpt2', 'numbers_per_token_and_layer': 2 * D, 'fit_tokens': fit.numel(), 'test_tokens': test.numel(), 'directions_needed': need, 'full': ppl(), 'ranks': ranks, 'ppl': [], 'energy_mean': []}
for r in ranks:
    state['proj'] = [(m.to(dev), V[:, :r].to(dev)) for m, V, _ in basis]
    out['ppl'].append(ppl()); out['energy_mean'].append(float(sum(p[r - 1] for *_, p in basis) / len(basis)))
out['seconds'] = time.time() - t0
json.dump(out, open(os.path.join(HERE, 'results/part6_lowrank.json'), 'w'), indent=1)
print(f"GPT-2 small: {2 * D} numbers of keys and values for each token in each layer; directions from {fit.numel():,} tokens of one book, tested on {test.numel():,} of another")
print('directions that hold 90% / 99% of the squared size, by layer:', need['0.9'], need['0.99'])
print(f"perplexity with everything: {out['full']:.2f}")
for r, p, e in zip(ranks, out['ppl'], out['energy_mean']): print(f'  note of {r:4} numbers: perplexity {p:8.2f}   part of the squared size kept {e:.4f}')

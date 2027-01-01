"""Round the KV cache of Qwen2.5-0.5B to 8, 4 and 2 bits and measure what it costs.

The model reads 1,024 tokens of Wikipedia text (WikiText-2, test split) with exact numbers. Then its stored keys and values
are rounded in groups of 32 numbers that share one step and one lowest value, as in KIVI (Liu et al., 2024). The model
then reads the next 128 tokens with the rounded store; the 128 new tokens stay exact, as KIVI keeps its newest tokens exact.
  per channel: a group is 32 tokens, one place of the vector.   per token: a group is 32 places of the vector, one token.
Run: python part2_round_cache.py   (writes results/part2_round.json)
"""
import json, math
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

NAME, CTX, NEW, WINDOWS, G = 'Qwen/Qwen2.5-0.5B', 1024, 128, 64, 32
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(dev).eval()
text = '\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'])
ids = tok(text, return_tensors='pt').input_ids[0]
step = CTX + NEW
assert len(ids) >= WINDOWS * step, len(ids)


def round_groups(x, bits):
    """Round the last dimension in groups of G: one lowest value z and one step s for each group."""
    shape = x.shape
    g = x.reshape(*shape[:-1], shape[-1] // G, G)
    z = g.amin(-1, keepdim=True)
    s = (g.amax(-1, keepdim=True) - z).clamp(min=1e-9) / (2 ** bits - 1)
    return (((g - z) / s).round() * s + z).reshape(shape)


def rounded(x, bits, way):                                     # x: (1, heads, tokens, places)
    return round_groups(x, bits) if way == 'token' else round_groups(x.transpose(2, 3), bits).transpose(2, 3)


@torch.no_grad()
def nll(cache_kv, new):
    """Sum of -log p over the 128 new tokens, except the first (its guess comes from the exact pass)."""
    cache = DynamicCache()
    for i, (k, v) in enumerate(cache_kv): cache.update(k.clone(), v.clone(), i)
    lp = model(new[None], past_key_values=cache, use_cache=True).logits[0, :-1].float().log_softmax(-1)
    return -lp.gather(1, new[1:, None]).sum().item()


runs = {'16 bits (exact)': None, 'only the first token stored': 'none'}
for bits in (8, 4, 2):
    for kw, vw in (('channel', 'token'), ('token', 'token'), ('channel', 'channel'), ('token', 'channel')):
        runs[f'{bits} bits, keys per {kw}, values per {vw}'] = (bits, kw, vw)
total = dict.fromkeys(runs, 0.0)
per_window = {r: [] for r in runs}
spread = {'keys': [], 'values': []}
n = 0
for w in range(WINDOWS):
    part = ids[w * step:(w + 1) * step].to(dev)
    with torch.no_grad():
        full = model(part[None, :CTX], use_cache=True).past_key_values
    kv = [(l.keys, l.values) for l in full.layers]
    if w < 8:                                                  # how uneven are the places of a vector, and the tokens?
        for name, j in (('keys', 0), ('values', 1)):
            for pair in kv:
                a = pair[j][0].abs()                           # heads, tokens, places
                ch, tk = a.mean(1), a.mean(2)
                spread[name].append([(ch.amax(1) / ch.median(1).values).mean().item(), (tk[:, 1:].amax(1) / tk[:, 1:].median(1).values).mean().item()])
    for r, how in runs.items():
        if how is None: use = kv
        elif how == 'none': use = [(k[:, :, :1], v[:, :, :1]) for k, v in kv]   # only the first token stays
        else: use = [(rounded(k, how[0], how[1]), rounded(v, how[0], how[2])) for k, v in kv]
        if how == 'none':
            cache = DynamicCache()
            for i, (k, v) in enumerate(use): cache.update(k.clone(), v.clone(), i)
            with torch.no_grad():
                pos = torch.arange(CTX, CTX + NEW, device=dev)[None]
                lp = model(part[None, CTX:], past_key_values=cache, position_ids=pos, use_cache=True).logits[0, :-1].float().log_softmax(-1)
            x = -lp.gather(1, part[CTX + 1:, None]).sum().item()
        else: x = nll(use, part[CTX:])
        total[r] += x; per_window[r].append(x / (NEW - 1))
    n += NEW - 1

out = {'model': NAME, 'device': dev, 'context': CTX, 'new_tokens': NEW, 'windows': WINDOWS, 'group': G, 'scored': n, 'runs': {}, 'spread': {}}
base = per_window['16 bits (exact)']
print(f'{NAME}, {dev}, WikiText-2 test, {WINDOWS} windows: {CTX} stored tokens, then {NEW} new ones; {n} guesses scored')
for r in runs:
    ppl = math.exp(total[r] / n)
    d = torch.tensor(per_window[r]) - torch.tensor(base)
    se = (d.std() / math.sqrt(WINDOWS)).item()
    out['runs'][r] = {'perplexity': ppl, 'extra_nll': d.mean().item(), 'standard_error': se}
    print(f'{r:46s} perplexity {ppl:8.2f}   extra loss {d.mean().item():+.4f} (+- {se:.4f})')
for name, rows in spread.items():
    m = torch.tensor(rows).mean(0).tolist()
    out['spread'][name] = {'largest_place_over_median': m[0], 'largest_token_over_median': m[1]}
    print(f'{name}: the largest place of a vector is {m[0]:.1f} times the median place; the largest token {m[1]:.1f} times the median token (first token left out)')
for b in (8, 4, 2):
    out[f'real_bits_{b}'] = b + 2 * 16 / G
    print(f'{b} bits in groups of {G} with two 16-bit numbers each: {b + 2 * 16 / G:g} bits per number, {16 / (b + 2 * 16 / G):.1f} times smaller than 16 bits')
json.dump(out, open('results/part2_round.json', 'w'), indent=1)

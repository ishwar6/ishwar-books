"""Throw away three quarters of the KV cache of Qwen2.5-0.5B, by different rules, and measure two things.

  Text:  the model has read 1,024 tokens of Wikipedia text. 256 stay in the store. How well does it guess the next 128?
  Fact:  eight facts ("The secret code of the red lamp is 4821.") are hidden in the text. Then a question asks for one.
Rules, each with 256 tokens for every key/value head:
  window       the first 4 tokens and the last 252
  h2o          one cut instead of a cut at every step: the 128 tokens with the largest attention received so far, and the last 128
  snapkv       the last 16 tokens vote with their attention; 240 winners (max pooling over 5 places) and the last 16 stay
  random       256 tokens at random
"asked first" means that the question is already in the store when the rule decides. Otherwise it arrives after the cut.
Run: python part2_forget.py   (writes results/part2_forget.json)
"""
import json, math, random
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

NAME, CTX, KEEP, NEW, WINDOWS, TRIALS, OBS = 'Qwen/Qwen2.5-0.5B', 1024, 256, 128, 64, 200, 16
random.seed(0); torch.manual_seed(0)
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32, attn_implementation='eager').to(dev).eval()
HKV = model.config.num_key_value_heads
ids = tok('\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'])).input_ids


@torch.no_grad()
def read(x):
    o = model(x[None], use_cache=True, output_attentions=True)
    att = [a[0].view(HKV, -1, len(x), len(x)).mean(1) for a in o.attentions]   # mean over the query heads that share a pair
    return [(l.keys, l.values) for l in o.past_key_values.layers], att, o.logits[0, -1]


def choose(rule, a):                                           # a: (key/value heads, askers, stored tokens) -> kept places for each head
    T = a.shape[-1]
    if rule == 'window': keep = torch.cat([torch.arange(4), torch.arange(T - KEEP + 4, T)]).expand(HKV, -1)
    elif rule == 'random': keep = torch.stack([torch.randperm(T)[:KEEP] for _ in range(HKV)])
    elif rule == 'h2o':
        s = a.sum(1)[:, :T - KEEP // 2]
        keep = torch.cat([s.topk(KEEP // 2).indices.cpu(), torch.arange(T - KEEP // 2, T).expand(HKV, -1)], 1)
    elif rule == 'snapkv':
        s = a[:, -OBS:, :T - OBS].sum(1)
        s = torch.nn.functional.max_pool1d(s[:, None], 5, 1, 2)[:, 0]
        keep = torch.cat([s.topk(KEEP - OBS).indices.cpu(), torch.arange(T - OBS, T).expand(HKV, -1)], 1)
    return keep.sort(1).values.to(dev)


def cut(rule, kv, att):
    cache = DynamicCache()
    for i, ((k, v), a) in enumerate(zip(kv, att)):
        if rule != 'full':
            j = choose(rule, a)[None, :, :, None].expand(-1, -1, -1, k.shape[-1])
            k, v = k.gather(2, j), v.gather(2, j)
        cache.update(k.clone(), v.clone(), i)
    return cache


@torch.no_grad()
def go_on(cache, x, start):
    pos = torch.arange(start, start + len(x), device=dev)[None]
    return model(x[None], past_key_values=cache, position_ids=pos, use_cache=True).logits[0].float()


out = {'model': NAME, 'device': dev, 'stored': CTX, 'kept': KEEP, 'text': {}, 'fact': {}}
RULES = ('full', 'window', 'h2o', 'snapkv', 'random')
# ------------------------------------------------ 1. the text goes on
loss = {r: [] for r in RULES}
for w in range(WINDOWS):
    x = torch.tensor(ids[w * (CTX + NEW):(w + 1) * (CTX + NEW)], device=dev)
    kv, att, _ = read(x[:CTX])
    for r in RULES:
        lp = go_on(cut(r, kv, att), x[CTX:], CTX)[:-1].log_softmax(-1)
        loss[r].append(-lp.gather(1, x[CTX + 1:, None]).mean().item())
print(f'{NAME}, {dev}: {CTX} tokens read, {KEEP} kept for each key/value head')
for r in RULES:
    d = torch.tensor(loss[r]) - torch.tensor(loss['full'])
    out['text'][r] = {'perplexity': math.exp(sum(loss[r]) / WINDOWS), 'extra_loss': d.mean().item(), 'standard_error': (d.std() / WINDOWS ** 0.5).item()}
    print(f"text  {r:8s} perplexity {out['text'][r]['perplexity']:6.2f}   extra loss {d.mean():+.3f} (+- {out['text'][r]['standard_error']:.3f})")

# ------------------------------------------------ 2. a fact is asked for
COLOURS = 'red blue green yellow black white silver golden'.split()
THINGS = 'lamp door boat clock bridge piano ladder garden'.split()
right = {}
for t in range(TRIALS):
    names = [f'{c} {o}' for c, o in zip(random.sample(COLOURS, 8), random.sample(THINGS, 8))]
    codes = [str(random.randint(1000, 9999)) for _ in names]
    facts = [tok(f' The secret code of the {n} is {c}.').input_ids for n, c in zip(names, codes)]
    room = CTX - sum(map(len, facts))
    at = random.randrange(0, len(ids) - CTX)
    filler, part, ctx = ids[at:at + room], room // 9, []
    for i, f in enumerate(facts): ctx += filler[i * part:(i + 1) * part] + f
    ctx += filler[8 * part:]
    ask = random.randrange(6)                                  # one of the first six facts, so the window does not hold it
    q = tok(f'\n\nQuestion: What is the secret code of the {names[ask]}?\nAnswer: The secret code of the {names[ask]} is').input_ids
    a = tok(' ' + codes[ask]).input_ids
    assert len(a) == 5, a                                      # a space and four digits
    c, q, a = (torch.tensor(z, device=dev) for z in (ctx, q, a))
    def score(name, logits): right.setdefault(name, []).append(bool((logits.argmax(-1) == a[1:]).all()))
    kv, att, _ = read(c)
    for r in RULES:                                            # cut first, then the question arrives
        l = go_on(cut(r, kv, att), torch.cat([q, a]), CTX)
        score(f'{r}, question after the cut', l[len(q):-1])
    kv, att, _ = read(torch.cat([c, q]))                       # the question is in the store when the rule decides
    for r in ('h2o', 'snapkv'):
        l = go_on(cut(r, kv, att), a, CTX + len(q))
        score(f'{r}, question before the cut', l[:-1])
out['trials'] = TRIALS
for name, xs in right.items():
    out['fact'][name] = {'right': sum(xs), 'of': len(xs)}
    print(f'fact  {name:34s} {sum(xs):3d} of {len(xs)} right')
json.dump(out, open('results/part2_forget.json', 'w'), indent=1)

"""Part 2c: a small lightning indexer on a real model. Can cheap scores find the tokens that the model really reads?
We take three layers of Qwen2.5-0.5B, save what goes into attention (h) and what attention does (the target), train an indexer
for a few hundred steps, and test it on other text. Part 4 explains the training.
Two versions of the same size: with the ReLU of Equation 1, and without it.
Usage: python v32_part2_real.py [--saved]   (--saved prints the saved results again, without training)"""
import json, os, sys, time
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import RESULTS, Log, heavy, save

log = Log('v32_part2_real')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)
NAME, LAYERS = 'Qwen/Qwen2.5-0.5B', (6, 12, 18)
L, TRAIN, TEST, STEPS, KEEP = 1024, 40, 6, 300, 64
HI, DI = 8, 32                                                   # 8 heads of 32 numbers (V3.2: 64 of 128)


def rope(x, base=10000.0):
    """Turn the first half of each vector by an angle that grows with the position. x: (..., L, d)"""
    d = x.shape[-1] // 2
    f = base ** (-torch.arange(0, d, 2, device=x.device) / d)
    a = torch.arange(x.shape[-2], device=x.device)[:, None] * f
    p, q = x[..., :d // 2], x[..., d // 2:d]
    return torch.cat([p * a.cos() - q * a.sin(), p * a.sin() + q * a.cos(), x[..., d:]], -1)


class Indexer(torch.nn.Module):
    def __init__(self, d, relu):
        super().__init__()
        self.relu = relu
        self.wq = torch.nn.Linear(d, HI * DI, bias=False)        # this token -> one small query for each head
        self.wk = torch.nn.Linear(d, DI, bias=False)             # earlier token -> ONE small key
        self.ww = torch.nn.Linear(d, HI, bias=False)             # this token -> one weight for each head
        self.norm = torch.nn.LayerNorm(DI)

    def parts(self, h):
        q = rope(self.wq(h).view(*h.shape[:2], HI, DI).transpose(1, 2))    # (B, heads, L, 32)
        return q, rope(self.norm(self.wk(h))), self.ww(h) / (HI * DI) ** 0.5

    def score(self, q, k, w):
        s = q @ k.transpose(-1, -2).unsqueeze(1)                 # (B, heads, L, L): one dot product for each pair
        return torch.einsum('bhts,bth->bts', s.relu() if self.relu else s, w)


def collect():
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32, attn_implementation='eager').to(DEV).eval()
    data = {}
    for split, n in (('train', TRAIN), ('test', TEST)):
        text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split=split)['text'][:4000])
        ids = tok(text, return_tensors='pt').input_ids[0][:n * L].view(n, L)
        h, p, hooks = {l: [] for l in LAYERS}, {l: [] for l in LAYERS}, []
        for l in LAYERS:
            hooks.append(model.model.layers[l].input_layernorm.register_forward_hook(lambda m, i, o, l=l: h[l].append(o.detach())))
        for row in ids:
            with torch.no_grad():
                att = model.model(row[None].to(DEV), output_attentions=True, use_cache=False).attentions
            for l in LAYERS:
                p[l].append(att[l].sum(1) / att[l].shape[1])     # add the heads, then make each row sum to 1
        for x in hooks:
            x.remove()
        data[split] = {l: (torch.cat(h[l]), torch.cat(p[l])) for l in LAYERS}
    return data


later = torch.ones(L, L, dtype=torch.bool, device=DEV).triu(1)


def train(h, p, relu):
    torch.manual_seed(1)
    net = Indexer(h.shape[-1], relu).to(DEV)
    opt = torch.optim.Adam(net.parameters(), 1e-3)               # the paper's warm-up rate
    for _ in range(STEPS):
        i = torch.randint(0, len(h), (4,), device=DEV)
        s = net.score(*net.parts(h[i])).masked_fill(later, -1e9)
        loss = F.kl_div(s.log_softmax(-1), p[i], reduction='none').sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return net


def grade(rank, p):
    """Share of the model's attention that falls on the KEEP tokens we picked, for the second half of each text."""
    top = rank.masked_fill(later, -1e9).topk(KEEP, -1).indices
    return p.gather(-1, top).sum(-1)[:, L // 2:].mean().item(), top


def report(rows):
    log(f'{NAME}, {TRAIN} training texts and {TEST} test texts of {L:,} tokens, {STEPS} steps')
    log(f'Each token keeps {KEEP} of the tokens so far. How much of its attention lands on them?')
    log(f'{"how we pick":<26}' + ''.join(f'layer {l:>2}   ' for l in LAYERS))
    for n, v in rows.items():
        if n == 'same pick in 8 bits':
            log()
            log(f'Queries and keys rounded to 8 bits: how many of the {KEEP} picks stay, on average?')
        log(f'{n:<26}' + ''.join(f'{x:>7.1%}    ' for x in v))


if '--saved' in sys.argv:
    report(json.load(open(os.path.join(RESULTS, 'v32_part2_real.json')))['rows'])
    sys.exit()
out, t0 = {}, time.time()
with heavy('v32 part2 real'):
    data = collect()
    rows = {n: [] for n in ('best possible', 'indexer with ReLU', 'indexer without ReLU', 'recent + first', 'random', 'same pick in 8 bits')}
    for l in LAYERS:
        h, p = data['test'][l]
        rows['best possible'].append(grade(p, p)[0])
        for relu in (True, False):
            net = train(*data['train'][l], relu)
            with torch.no_grad():
                q, k, w = net.parts(h)
                share, top = grade(net.score(q, k, w), p)
                rows['indexer with ReLU' if relu else 'indexer without ReLU'].append(share)
                if relu:                                          # round queries and keys to 8-bit floats and pick again
                    def fp8(x):
                        m = x.abs().amax(-1, keepdim=True) / 8    # one scale for each vector
                        return (x / m).cpu().to(torch.float8_e4m3fn).float().to(DEV) * m
                    _, top8 = grade(net.score(fp8(q), fp8(k), w), p)
                    a, b = (torch.zeros(p.shape, device=DEV).scatter_(-1, t, 1.0) for t in (top, top8))
                    rows['same pick in 8 bits'].append(((a * b).sum(-1) / KEEP)[:, L // 2:].mean().item())
        pos = torch.arange(1, L + 1, device=DEV).float().expand(p.shape).clone(); pos[..., 0] = 2 * L
        rows['recent + first'].append(grade(pos, p)[0])
        rows['random'].append(grade(torch.rand(p.shape, device=DEV), p)[0])
    report(rows)
    save('v32_part2_real', {'layers': LAYERS, 'rows': rows})
print(f'{time.time() - t0:.0f} s')

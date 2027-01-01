"""Turn GPT-2 (12 key/value heads) into GQA with 3 pairs, in three ways, and train it a little more.

  mean    each shared key and value matrix is the average of the four matrices of its group
  first   the matrix of the first head of the group
  random  new random numbers of the same size
  (none)  GPT-2 as it is, with the same extra training, as the fair comparison
Text: WikiText-2, train split for the training and test split for the score. Tied heads are simulated: the 12 heads stay, and
the four heads of a group are forced to hold the same matrix at every step, so the function is exactly GQA.
Run: python part2_uptrain.py   (writes results/part2_uptrain.json)
"""
import json, math, time
import torch
from datasets import load_dataset
from transformers import GPT2LMHeadModel, GPT2TokenizerFast

STEPS, EVERY, BATCH, LEN, LR, PAIRS = 300, 50, 8, 256, 5e-5, 3
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = GPT2TokenizerFast.from_pretrained('gpt2')
def text(split): return torch.tensor(tok('\n\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split=split)['text'])).input_ids)
train, test = text('train'), text('test')
test = test[:128 * 512].view(128, 512)
E, H = 768, 12
D, g = E // H, H // PAIRS


def group(w):                                                  # (inputs, 768) -> (inputs, pairs, heads of the group, 64)
    return w.view(w.shape[0], PAIRS, g, D)


@torch.no_grad()
def start(model, how):
    for b in model.transformer.h:
        for p in (b.attn.c_attn.weight, b.attn.c_attn.bias[None]):
            for lo in (E, 2 * E):                              # the keys, then the values
                x = group(p[:, lo:lo + E])
                if how == 'mean': y = x.mean(2, keepdim=True)
                elif how == 'first': y = x[:, :, :1]
                else: y = torch.randn_like(x[:, :, :1]) * x.std()
                x.copy_(y.expand_as(x).clone())


def tie_gradients(model):
    """The four copies get the same step: the gradient of a shared matrix is the sum over the heads that use it."""
    for b in model.transformer.h:
        for p in (b.attn.c_attn.weight, b.attn.c_attn.bias):
            q = p.grad if p.dim() == 2 else p.grad[None]
            for lo in (E, 2 * E):
                x = group(q[:, lo:lo + E])
                x.copy_(x.sum(2, keepdim=True).expand_as(x).clone())


@torch.no_grad()
def perplexity(model):
    model.eval()
    l = [model(x.to(dev), labels=x.to(dev)).loss.item() for x in test.split(8)]
    return math.exp(sum(l) / len(l))


out = {'model': 'gpt2', 'device': dev, 'pairs': PAIRS, 'steps': STEPS, 'batch': BATCH, 'length': LEN, 'lr': LR, 'runs': {}}
for how in ('none', 'mean', 'first', 'random'):
    torch.manual_seed(0); t0 = time.time()
    model = GPT2LMHeadModel.from_pretrained('gpt2').to(dev)
    if how != 'none': start(model, how)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    curve = [(0, perplexity(model))]
    model.config.use_cache = False
    gen = torch.Generator().manual_seed(1)
    for s in range(1, STEPS + 1):
        model.eval()                                           # no dropout: the four copies must stay equal
        at = torch.randint(0, len(train) - LEN, (BATCH,), generator=gen)
        x = torch.stack([train[i:i + LEN] for i in at]).to(dev)
        model(x, labels=x).loss.backward()
        if how != 'none': tie_gradients(model)
        opt.step(); opt.zero_grad()
        if s % EVERY == 0: curve.append((s, perplexity(model)))
    if how != 'none':
        x = group(model.transformer.h[5].attn.c_attn.weight[:, E:2 * E])
        assert (x - x[:, :, :1]).abs().max().item() < 1e-6
    out['runs'][how] = curve
    print(f'{how:7s}', '  '.join(f'{s}: {p:.1f}' for s, p in curve), f'  ({time.time() - t0:.0f} s)', flush=True)
json.dump(out, open('results/part2_uptrain.json', 'w'), indent=1)

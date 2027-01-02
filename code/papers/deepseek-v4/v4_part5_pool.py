"""Part 5: what happens if we press the old memory of a model that never learned it? Qwen2.5-0.5B reads 1,921 tokens of Wikipedia. Then we
change its memory: everything, only the newest 128, or the newest 128 plus averages of 4 or 128 older entries (for keys: after undoing their turn, see press). We give it the next token
and score the 64 tokens after that one. The very first entry is always kept, because this model leans on it. Lower loss is better.
Usage: python v4_part5_pool.py            (run the model, then print)
       python v4_part5_pool.py --report   (print the saved results again, without the model)"""
import json, os, sys
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache
from common import RESULTS, Log, heavy, save

NAME, OLD, NEW, WIN, TEXTS = 'Qwen/Qwen2.5-0.5B', 1921, 64, 128, 48
WAYS = {'all': 'everything', 4: 'first + newest 128 + averages of 4', 128: 'first + newest 128 + averages of 128', 0: 'only the first + newest 128'}


def turn(x, pos, inv, sign):
    """Rotary positions, as in the model: turn pairs (i, i + half) by pos * frequency."""
    a = pos[:, None].float() * inv[None]; c, s = torch.cat([a, a], -1).cos(), torch.cat([a, a], -1).sin() * sign
    h = x.shape[-1] // 2
    return x * c + torch.cat([-x[..., h:], x[..., :h]], -1) * s


def press(k, v, m, inv):
    """Average every m entries. Keys are turned back to position 0 first, averaged, and turned to the first position of their block."""
    n = k.shape[2]; old = torch.arange(1, n - WIN, device=k.device); use = len(old) // m * m
    old = old[len(old) - use:]
    avg = lambda x: x[:, :, old].unflatten(2, (-1, m)).mean(3)
    k0 = turn(k, torch.arange(n, device=k.device), inv, -1)
    return turn(avg(k0), old[::m], inv, 1), avg(v)


def memory(cache, how, inv):
    out = DynamicCache()
    for i, l in enumerate(cache.layers):
        k, v = l.keys, l.values
        if how == 'all':
            K, V = k, v
        else:
            mid = press(k, v, how, inv) if how else (k[:, :, :0], v[:, :, :0])
            K, V = torch.cat([k[:, :, :1], mid[0], k[:, :, -WIN:]], 2), torch.cat([v[:, :, :1], mid[1], v[:, :, -WIN:]], 2)
        out.update(K.clone(), V.clone(), i)
    return out


def measure():
    with heavy('v4 part5 pool'), torch.no_grad():
        dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
        tok = AutoTokenizer.from_pretrained(NAME); model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(dev).eval()
        ids = tok('\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text']), return_tensors='pt').input_ids[0]
        inv, size = model.model.rotary_emb.inv_freq.to(dev), OLD + NEW + 1
        loss, n = {}, {}
        for t in range(TEXTS):
            x = ids[t * size:(t + 1) * size][None].to(dev); cache = model.model(x[:, :OLD], use_cache=True).past_key_values
            for w in WAYS:
                mem = memory(cache, w, inv); n[w] = mem.layers[0].keys.shape[2]
                mask = torch.ones(1, 1, NEW, n[w] + NEW, dtype=torch.bool, device=dev); mask[..., n[w]:] = torch.ones(NEW, NEW, dtype=torch.bool, device=dev).tril()
                out = model(x[:, OLD:OLD + NEW], past_key_values=mem, position_ids=torch.arange(OLD, OLD + NEW, device=dev)[None], attention_mask=mask).logits[0]
                loss.setdefault(w, []).append(torch.nn.functional.cross_entropy(out, x[0, OLD + 1:]).item())
    res, all_ = {}, torch.tensor(loss['all'])
    for w in WAYS:
        a = torch.tensor(loss[w]); d = a - all_; res[str(w)] = [n[w], a.mean().item(), int((d > 0).sum()), d.mean().item(), (d.std() / TEXTS ** .5).item()]
    for w in (4, 128):
        d = torch.tensor(loss[w]) - torch.tensor(loss[0]); res[f'gain{w}'] = [-d.mean().item(), (d.std() / TEXTS ** .5).item()]
    save('v4_part5_pool', res)


def report():
    res, log = json.load(open(os.path.join(RESULTS, 'v4_part5_pool.json'))), Log('v4_part5_pool')
    log(f'{NAME}, {TEXTS} pieces of Wikipedia, {OLD:,} tokens read, 1 more given, then {NEW} tokens scored')
    log(f'{"what it may remember":42}{"entries":>9}{"loss":>8}{"worse than everything in":>27}')
    for w, name in WAYS.items():
        n, a, worse = res[str(w)][:3]; log(f'{name:42}{n:>9,}{a:>8.3f}' + ('' if w == 'all' else f'{worse:>18} of {TEXTS}'))
    log('better than only first + newest 128 by (standard error over the pieces in brackets):')
    for w in (4, 128):
        g, e = res[f'gain{w}']; log(f'  averages of {w:>3}: {g:+.6f} ({e:.6f})')


if __name__ == '__main__':
    if '--report' not in sys.argv: measure()
    report()

"""The small model of this series: a byte-level language model with the plan of V4.1, at a size that trains on a laptop in a few minutes.
8 layers, width 128. Every layer reads (a) a window of the newest 16 tokens, and (b) a global memory of all older tokens of the 256 in view. One entry of the
memory is a list of 64 numbers that is key and value at once. Three versions differ only in who writes the memory:
  own     every layer except the first writes its own memory (7 memories), as in a usual model
  shared  layer 2 writes one memory for layers 2 to 4. Layer 5 writes one, from the output of layer 4, for layers 5 to 8 (2 memories), as in V4.1
  window  no global memory at all
Left out: picking only some entries (every query reads all), compression, experts, mHC, Engram. It is a toy: it shows mechanisms, not the quality of V4.1.
Usage: python v41_tiny.py   trains the three versions and saves them in ~/.cache/v41_tiny (not in the repo)."""
import glob, math, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from common import Log, heavy, save

L, D, HEADS, LAT, W, CTX = 8, 128, 2, 64, 16, 256
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
STORE = os.path.expanduser('~/.cache/v41_tiny')
SOURCE = {'own': [None, 1, 2, 3, 4, 5, 6, 7], 'shared': [None, 1, 1, 1, 4, 4, 4, 4], 'window': [None] * 8}   # layers counted from 0
rms = lambda x: x / (x.pow(2).mean(-1, keepdim=True) + 1e-6).sqrt()


def text(split):
    import pyarrow.ipc as ipc
    f = sorted(glob.glob(os.path.expanduser(f'~/.cache/huggingface/datasets/**/wikitext-{split}*.arrow'), recursive=True))
    if f:
        t = ''.join(ipc.open_stream(f[0]).read_all()['text'].to_pylist())
    else:
        import pandas as pd
        f = sorted(glob.glob(os.path.expanduser(f'~/.cache/huggingface/hub/datasets--*wikitext/snapshots/*/*raw*/{split}*.parquet'), recursive=True))
        t = ''.join(pd.read_parquet(f[0])['text'])
    return torch.tensor(list(t.encode()[:12_000_000]), dtype=torch.long)


def turn(x, pos):
    """rotary position: pairs of numbers are turned by an angle that grows with the position"""
    d = x.shape[-1]; w = 1 / 100 ** (torch.arange(0, d, 2, device=x.device) / d); a = pos[:, None].float() * w
    u, v = x[..., ::2], x[..., 1::2]
    return torch.stack((u * a.cos() - v * a.sin(), u * a.sin() + v * a.cos()), -1).flatten(-2)


class Layer(nn.Module):
    def __init__(s, writes):
        super().__init__(); s.q = nn.Linear(D, HEADS * LAT, bias=False); s.win = nn.Linear(D, LAT, bias=False)
        s.mem = nn.Linear(D, LAT, bias=False) if writes else None
        s.out = nn.Linear(HEADS * LAT, D, bias=False); s.ff = nn.Sequential(nn.Linear(D, 4 * D), nn.GELU(), nn.Linear(4 * D, D))

    def forward(s, x, pos, mem):
        """x: states of the tokens at `pos`. mem: (entries, their positions) or None. The window holds only tokens of x."""
        B, T, _ = x.shape; h = rms(x); q = turn(rms(s.q(h).view(B, T, HEADS, LAT)).transpose(1, 2), pos)
        w = rms(s.win(h)); gap = pos[:, None] - pos[None]
        keys, vals, ok = [turn(w, pos)], [w], [(gap >= 0) & (gap < W)]
        if mem is not None:
            m, mp = mem; keys.append(turn(m, mp)); vals.append(m); ok.append(pos[:, None] - mp[None] >= 0)
        k, v = (torch.cat(z, 1)[:, None].expand(-1, HEADS, -1, -1) for z in (keys, vals))
        x = x + s.out(F.scaled_dot_product_attention(q * 4, k, v, attn_mask=torch.cat(ok, 1)).transpose(1, 2).reshape(B, T, -1))
        return x + s.ff(rms(x))


class Tiny(nn.Module):
    def __init__(s, kind):
        super().__init__(); s.src = SOURCE[kind]; s.emb = nn.Embedding(256, D); s.head = nn.Linear(D, 256, bias=False)
        s.layers = nn.ModuleList(Layer(s.src[l] == l) for l in range(L))

    def run(s, x, pos, layers, mems=None, keep=None, squeeze=None):
        """Runs some layers. mems: memory written so far, {source layer: (entries, positions)}. keep: {source layer: entries that are already stored}:
        they stand before the new ones and are not written over. squeeze: a function applied to an entry when it is stored (4-bit numbers, for example)."""
        mems = {} if mems is None else mems
        for l in layers:
            if s.src[l] == l and l not in mems:
                m = rms(s.layers[l].mem(rms(x))); m = squeeze(m) if squeeze else m
                if keep: old, op = keep[l]; new = pos > op[-1]; mems[l] = (torch.cat((old, m[:, new]), 1), torch.cat((op, pos[new])))
                else: mems[l] = (m, pos)
            x = s.layers[l](x, pos, mems.get(s.src[l]))
        return x, mems

    def forward(s, ids, squeeze=None):
        x, _ = s.run(s.emb(ids), torch.arange(ids.shape[1], device=ids.device), range(L), squeeze=squeeze)
        return s.head(rms(x))


def batch(data, n, g, length=CTX):
    i = torch.randint(len(data) - length - 1, (n,), generator=g); b = torch.stack([data[k:k + length + 1] for k in i]).to(DEV)
    return b[:, :-1], b[:, 1:]


def load(kind):
    m = Tiny(kind).to(DEV); m.load_state_dict(torch.load(os.path.join(STORE, f'{kind}.pt'), map_location=DEV)); return m.eval()


def score(m, data, rounds=24, **k):
    g = torch.Generator().manual_seed(1); t = []
    with torch.no_grad():
        for _ in range(rounds): x, y = batch(data, 64, g); t.append(F.cross_entropy(m(x, **k)[:, 64:].flatten(0, 1), y[:, 64:].flatten()).item())
    return sum(t) / len(t)


if __name__ == '__main__':
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1200
    os.makedirs(STORE, exist_ok=True); log, res = Log('v41_tiny'), {}; train, test = text('train'), text('test')
    log(f'{len(train):,} bytes of Wikipedia to learn from, {len(test):,} other bytes for the test. {steps} steps, 32 texts of {CTX} bytes each')
    log(f'{"version":10}{"weights":>11}{"memories":>10}{"numbers kept per token":>25}{"test loss, 2 starts (nats per byte)":>40}{"time":>9}')
    with heavy('tiny'):
        for kind in ('own', 'shared', 'window'):
            losses, t0 = [], time.time()
            for seed in (0, 1):
                torch.manual_seed(seed); m = Tiny(kind).to(DEV); g = torch.Generator().manual_seed(seed); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=.05)
                for i in range(steps):
                    for p in opt.param_groups: p['lr'] = 2e-3 * min(1, (i + 1) / 100) * (.05 + .95 * (1 + math.cos(math.pi * i / steps)) / 2)
                    x, y = batch(train, 32, g); loss = F.cross_entropy(m(x).flatten(0, 1), y.flatten()); opt.zero_grad(); loss.backward()
                    nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step()
                losses.append(score(m.eval(), test))
                if seed == 0: torch.save(m.state_dict(), os.path.join(STORE, f'{kind}.pt'))
            n = len({s for s in SOURCE[kind] if s is not None}); w = sum(p.numel() for p in m.parameters())
            res[kind] = {'weights': w, 'memories': n, 'numbers': n * LAT, 'losses': losses, 'mean': sum(losses) / 2, 'seconds': time.time() - t0}
            log(f'{kind:10}{w:>11,}{n:>10}{n * LAT:>25}{"  ".join(f"{v:.3f}" for v in losses):>40}{time.time() - t0:>7.0f} s')
    save('v41_tiny', res)

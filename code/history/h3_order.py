"""Page 1 (the Transformer): three small facts about attention and recurrence, on the Mac's GPU.
1. Waiting: an LSTM reads one word after the other, attention reads all words in one step. Time for one layer, forward and backward.
2. Order: without a position signal, attention gives the same answer when the words are shuffled.
3. The hand example of the page, as code.
One layer each, random input, not trained. The times belong to this Mac and these sizes only."""
import math, platform, time
import torch
from h3_common import Log, heavy, save

D, HEADS, BATCH = 256, 4, 16


def attention(q, k, v):
    w = torch.softmax(q @ k.transpose(-2, -1) / math.sqrt(k.shape[-1]), -1)
    return w @ v, w


def wait(dev):
    torch.mps.synchronize() if dev == 'mps' else None


def clock(f, dev, n=7):
    for _ in range(3): f()
    ts = []
    for _ in range(n):
        wait(dev); t = time.perf_counter(); f(); wait(dev); ts.append(time.perf_counter() - t)
    return sorted(ts)[n // 2] * 1000


class Att(torch.nn.Module):
    def __init__(self):
        super().__init__(); self.qkv = torch.nn.Linear(D, 3 * D); self.o = torch.nn.Linear(D, D)

    def forward(self, x):
        b, t, _ = x.shape
        q, k, v = (z.view(b, t, HEADS, D // HEADS).transpose(1, 2) for z in self.qkv(x).chunk(3, -1))
        return self.o(attention(q, k, v)[0].transpose(1, 2).reshape(b, t, D))


if __name__ == '__main__':
    log = Log('h3_order'); torch.manual_seed(0)
    log('-- the example of the page')
    out, w = attention(torch.tensor([[2., 2., 0., 0.]]), torch.tensor([[1., 1., 0., 0.], [0., 0., 1., 1.]]), torch.tensor([[10.], [0.]]))
    log('match scores 4 and 0, d_k = 4  ->  weights', [round(x, 2) for x in w[0].tolist()], ' output', round(out.item(), 1))
    log(); log('-- does attention know the order of the words?')
    words = 'the dog bit the man'.split(); torch.manual_seed(1)
    table = {x: torch.randn(16) for x in sorted(set(words))}
    pos = torch.stack([torch.tensor([f(p / 10000 ** (i / 16)) for i in range(0, 16, 2) for f in (math.sin, math.cos)]) for p in range(5)])
    def read(s, use_pos):
        x = torch.stack([table[c] for c in s]) + (pos if use_pos else 0)
        return attention(x, x, x)[0][s.index('bit')]
    other = 'the man bit the dog'.split(); gaps = {}
    for flag in (False, True):
        gaps[flag] = (read(words, flag) - read(other, flag)).abs().max().item()
        log(f'vector of "bit" in "dog bit man" and "man bit dog", {"with" if flag else "without"} positions: largest difference {gaps[flag]:.3f}')
    log(); log('-- one layer, 16 texts, 256 numbers per word, forward and backward')
    log(f'{"words in the text":>18s} {"LSTM, loop":>12s} {"LSTM, built in":>15s} {"attention":>11s} {"built in / att.":>16s}')
    rows = []
    with heavy('h3_order'):
        dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
        cell, rnn, att = torch.nn.LSTMCell(D, D).to(dev), torch.nn.LSTM(D, D, batch_first=True).to(dev), Att().to(dev)
        for n in (32, 64, 128, 256, 512):
            x = torch.randn(BATCH, n, D, device=dev)
            def fr():
                h = c = torch.zeros(BATCH, D, device=dev); s = 0
                for t in range(n):
                    h, c = cell(x[:, t], (h, c)); s = s + h.sum()
                s.backward()
            fb, fa = (lambda: rnn(x)[0].sum().backward()), (lambda: att(x).sum().backward())
            a, r, b = clock(fr, dev), clock(fb, dev), clock(fa, dev)
            rows.append([n, a, r, b]); log(f'{n:18d} {a:9.1f} ms {r:12.1f} ms {b:8.1f} ms {r / b:15.0f}x')
    log(f'(median of 7 runs, {platform.machine()} Mac, PyTorch {torch.__version__}, device {dev}; loop = our own loop over the words)')
    save('h3_order', {'rows': rows, 'gaps': [gaps[False], gaps[True]], 'weights': w[0].tolist(), 'device': dev})

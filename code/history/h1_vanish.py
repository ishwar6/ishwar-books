"""Remember the first symbol of a sequence until the end. A plain recurrent network against an LSTM, and how much error signal reaches step 1."""
import numpy as np, torch
from h1_common import Log, save, heavy
log = Log('h1_vanish'); torch.set_num_threads(4)
LAGS, H, STEPS, B = (10, 20, 50, 100), 16, 1000, 64


class Net(torch.nn.Module):
    def __init__(s, kind):
        super().__init__(); s.r = (torch.nn.LSTM if kind == 'LSTM' else torch.nn.RNN)(3, H, batch_first=True); s.o = torch.nn.Linear(H, 2)
        if kind == 'LSTM': s.r.bias_ih_l0.data[H:2 * H] = 1.0; s.r.bias_hh_l0.data[H:2 * H] = 1.0   # forget gate starts open (a later habit, not in 1997)
    def forward(s, x): return s.o(s.r(x)[0][:, -1])


def batch(T, g, n=B):   # step 1 shows A or B (one of two flags); every later step is noise on a third input
    y = torch.randint(2, (n,), generator=g); x = torch.zeros(n, T + 1, 3); x[torch.arange(n), 0, y] = 1; x[:, 1:, 2] = torch.randn(n, T, generator=g); return x, y


with heavy('h1_vanish'):
    log(f'== Task: after T noisy steps, say what the first symbol was. {H} hidden units, {STEPS} training steps, 5 runs')
    acc = {}
    for kind in ('RNN', 'LSTM'):
        acc[kind] = []
        for T in LAGS:
            a = []
            for seed in range(5):
                torch.manual_seed(seed); g = torch.Generator().manual_seed(100 + seed); m = Net(kind); o = torch.optim.Adam(m.parameters(), 1e-2)
                for _ in range(STEPS):
                    x, y = batch(T, g); l = torch.nn.functional.cross_entropy(m(x), y); o.zero_grad(); l.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); o.step()
                with torch.no_grad(): x, y = batch(T, g, 1000); a.append(float((m(x).argmax(1) == y).float().mean()))
            acc[kind].append(a); log(f'{kind:<4} T = {T:>3}: {np.mean(a):.0%} right on new sequences   (runs: {" ".join(f"{v:.0%}" for v in a)})')
    log('\n== Before training: size of the error signal at each step back, divided by its size one step back (geometric mean of 20 networks)')
    sig = {}
    for kind in ('RNN', 'LSTM'):
        R = []
        for seed in range(20):
            torch.manual_seed(seed); g = torch.Generator().manual_seed(seed); m = Net(kind); x, y = batch(50, g); hs, st = [], None
            for k in range(51):
                out, st = m.r(x[:, k:k + 1], st); c = st[1] if kind == 'LSTM' else st; c.retain_grad(); hs.append(c)
            torch.nn.functional.cross_entropy(m.o(out[:, -1]), y).backward(); n = [float(c.grad.norm()) for c in hs[:-1]][::-1]   # the last state is used inside the step, so start one step back
            R.append([v / n[0] for v in n])
        sig[kind] = np.exp(np.log(np.array(R)).mean(0)).tolist(); log(f'{kind:<4} ' + '  '.join(f'{k} back: {sig[kind][k - 1]:.1e}' for k in (1, 10, 20, 50)))
save('h1_vanish', dict(lags=LAGS, acc=acc, signal=sig))

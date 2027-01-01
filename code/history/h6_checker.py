"""The idea of RLVR and GRPO, small: a tiny model, sums, and a program that checks the answer.
A GRU with 128 units first reads noisy text: lines such as "7+8=15." where many sums are wrong, and some lines hold several guesses ("7+8=12 15.").
Then GRPO: 16 answers a question, reward 1 or 0 from a checker, advantage = (r - mean) / std, no value model.
strict checker: the line must be exactly the right number.     loose checker: the right number may stand anywhere in the line.
Run: ~/.venvs/attn/bin/python h6_checker.py"""
import copy, torch, torch.nn.functional as F
from h6_common import Log, save, timer, heavy
CH = '0123456789+= .'; ID = {c: i for i, c in enumerate(CH)}; END, SP = ID['.'], ID[' ']
T, G = 18, 16
PAIRS = [(a, b) for a in range(10) for b in range(10)]


class Net(torch.nn.Module):
    def __init__(s, d=128):
        super().__init__(); s.e = torch.nn.Embedding(len(CH), 32); s.r = torch.nn.GRU(32, d, batch_first=True); s.o = torch.nn.Linear(d, len(CH))

    def forward(s, x, h=None):
        y, h = s.r(s.e(x), h); return s.o(y), h


def line(rng, p_right):
    a, b = (int(torch.randint(10, (1,), generator=rng)) for _ in range(2))
    k = 1 if torch.rand(1, generator=rng) < 0.85 else int(torch.randint(2, 4, (1,), generator=rng))
    g = [a + b if torch.rand(1, generator=rng) < p_right else int(torch.randint(19, (1,), generator=rng)) for _ in range(k)]
    return f'{a}+{b}=' + ' '.join(map(str, g)) + '.'


def sample(net, pairs):
    """One answer per pair. Returns tokens (B, T), mask (1 up to and including the full stop) and the text."""
    x = torch.tensor([[ID[c] for c in f'{a}+{b}='] for a, b in pairs])
    lg, h = net(x); out, lg = [], lg[:, -1]
    for _ in range(T):
        t = torch.multinomial(F.softmax(lg, -1), 1); out.append(t); lg, h = net(t, h); lg = lg[:, -1]
    y = torch.cat(out, 1); done = (y == END).cumsum(1); mask = ((done == 0) | ((y == END) & (done == 1))).float()
    txt = [''.join(CH[c] for c in row[:int(m.sum())]) for row, m in zip(y.tolist(), mask)]
    return x, y, mask, txt


right = lambda p, s: s == f'{p[0] + p[1]}.'
loose = lambda p, s: s.endswith('.') and str(p[0] + p[1]) in s[:-1].split(' ')


def logp(net, x, y):
    lg, _ = net(torch.cat([x, y[:, :-1]], 1)); return F.log_softmax(lg[:, x.shape[1] - 1:], -1).gather(-1, y[..., None])[..., 0]


@torch.no_grad()
def test(net, n=20):
    P = PAIRS * n; _, _, m, s = sample(net, P)
    return dict(right=100 * sum(map(right, P, s)) / len(P), loose=100 * sum(map(loose, P, s)) / len(P), length=float(m.sum(1).mean())), s[:100]


@torch.no_grad()
def greedy(net):
    x = torch.tensor([[ID[c] for c in f'{a}+{b}='] for a, b in PAIRS]); lg, h = net(x); out, lg = [], lg[:, -1]
    for _ in range(T):
        t = lg.argmax(-1, keepdim=True); out.append(t); lg, h = net(t, h); lg = lg[:, -1]
    return 100 * sum(right(p, ''.join(CH[c] for c in r).split('.')[0] + '.') for p, r in zip(PAIRS, torch.cat(out, 1).tolist())) / 100


def grpo(net, check, steps=400, Q=32, clip=0.2, beta=0.002, lr=1e-3):
    ref, opt, hist = copy.deepcopy(net), torch.optim.Adam(net.parameters(), lr=lr), []
    for k in range(steps + 1):
        if k % 40 == 0: hist.append(dict(step=k, **test(net)[0]))
        ps = [PAIRS[i] for i in torch.randint(100, (Q,)).tolist() for _ in range(G)]
        with torch.no_grad():
            x, y, m, s = sample(net, ps); old, lr_ = logp(net, x, y), logp(ref, x, y)
        r = torch.tensor([float(check(p, t)) for p, t in zip(ps, s)]).view(Q, G)
        A = ((r - r.mean(1, keepdim=True)) / (r.std(1, unbiased=False, keepdim=True) + 1e-6)).view(-1, 1)
        for _ in range(2):
            new = logp(net, x, y); rho = (new - old).exp()
            obj = torch.minimum(rho * A, rho.clamp(1 - clip, 1 + clip) * A)
            d = lr_ - new; kl = d.exp() - d - 1
            loss = -(((obj - beta * kl) * m).sum(1) / m.sum(1)).mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); opt.step()
    return hist


if __name__ == '__main__':
    log, t = Log('h6_checker'), timer(); torch.set_num_threads(4); torch.manual_seed(0)
    with heavy('h6_checker'):
        rng = torch.Generator().manual_seed(0); L = [line(rng, 0.25) for _ in range(20000)]
        log('Text for the base model, one line in four right on average:', '   '.join(L[:6]))
        W = max(map(len, L)); X = torch.tensor([[ID[c] for c in s.ljust(W, '.')] for s in L]); lens = torch.tensor([len(s) for s in L])
        base = Net(); opt = torch.optim.Adam(base.parameters(), lr=3e-3)
        for k in range(1500):
            i = torch.randint(len(L), (256,)); b = X[i]; lg, _ = base(b[:, :-1])
            ce = F.cross_entropy(lg.transpose(1, 2), b[:, 1:], reduction='none'); m = (torch.arange(1, W)[None] < lens[i][:, None]).float()
            m[:, :3] = 0; loss = (ce * m).sum() / m.sum(); opt.zero_grad(); loss.backward(); opt.step()
        b0, _ = test(base); res = dict(base=b0)
        log(f'base model, answers sampled: exactly right {b0["right"]:.1f}%   right number somewhere {b0["loose"]:.1f}%   length {b0["length"]:.1f} characters')
        res['greedy'] = greedy(base); log(f'base model, always the most likely character: exactly right {res["greedy"]:.0f}% (the knowledge is there, buried in noise)')
        for name, check in (('strict', right), ('loose', loose)):
            net = copy.deepcopy(base); torch.manual_seed(1); hist = grpo(net, check); e, s = test(net)
            log(f'-- GRPO with the {name} checker: 400 steps, 32 questions x 16 answers')
            log('   step   ' + ' '.join(f'{h["step"]:5d}' for h in hist)); log('   right  ' + ' '.join(f'{h["right"]:5.1f}' for h in hist))
            log('   passes ' + ' '.join(f'{h["right" if name == "strict" else "loose"]:5.1f}' for h in hist))
            log('   answers to 7+8=, 3+4=, 9+9= :', ' | '.join(s[p] for p in (78, 34, 99)), f'  (mean length {e["length"]:.1f})')
            res[name] = dict(hist=hist, end=e, examples=[s[p] for p in (78, 34, 99)])
    save('h6_checker', res); log(f'time {t():.0f} s, PyTorch on a CPU')

"""The update rules of source part 2, from scratch. Each one is step(w, g, t, state) -> new w, for common.run or for any array."""
import math
import numpy as np


def adagrad(lr, eps=1e-10):
    def step(w, g, t, s):
        s['G'] = s.get('G', 0) + g * g
        return w - lr * g / (np.sqrt(s['G']) + eps)
    return step


def rmsprop(lr, beta=0.99, eps=1e-8):
    def step(w, g, t, s):
        s['v'] = beta * s.get('v', 0) + (1 - beta) * g * g
        return w - lr * g / (np.sqrt(s['v']) + eps)
    return step


def adadelta(rho=0.9, eps=1e-6, lr=1.0):
    def step(w, g, t, s):
        s['v'] = rho * s.get('v', 0) + (1 - rho) * g * g
        d = np.sqrt(s.get('u', 0) + eps) / np.sqrt(s['v'] + eps) * g
        s['u'] = rho * s.get('u', 0) + (1 - rho) * d * d
        return w - lr * d
    return step


def adam(lr, b1=0.9, b2=0.999, eps=1e-8, wd=0.0, l2=0.0, amsgrad=False, correct=True):
    """wd: decoupled decay (AdamW).  l2: decay added to the slope (Adam with L2)."""
    def step(w, g, t, s):
        g = g + l2 * w
        s['m'] = b1 * s.get('m', 0) + (1 - b1) * g
        s['v'] = b2 * s.get('v', 0) + (1 - b2) * g * g
        v = s['v']
        if amsgrad: v = s['top'] = np.maximum(s.get('top', 0), v)
        m = s['m']
        if correct: m, v = m / (1 - b1 ** t), v / (1 - b2 ** t)
        return w * (1 - lr * wd) - lr * m / (np.sqrt(v) + eps)
    return step


def adamax(lr, b1=0.9, b2=0.999, eps=1e-8):
    def step(w, g, t, s):
        s['m'] = b1 * s.get('m', 0) + (1 - b1) * g
        s['u'] = np.maximum(b2 * s.get('u', 0), np.abs(g) + eps)
        return w - lr / (1 - b1 ** t) * s['m'] / s['u']
    return step


def nadam(lr, b1=0.9, b2=0.999, eps=1e-8, psi=0.004):
    def step(w, g, t, s):
        mu, nxt = b1 * (1 - .5 * .96 ** (t * psi)), b1 * (1 - .5 * .96 ** ((t + 1) * psi))
        s['P'] = s.get('P', 1) * mu
        s['m'] = b1 * s.get('m', 0) + (1 - b1) * g
        s['v'] = b2 * s.get('v', 0) + (1 - b2) * g * g
        m = nxt * s['m'] / (1 - s['P'] * nxt) + (1 - mu) * g / (1 - s['P'])
        return w - lr * m / (np.sqrt(s['v'] / (1 - b2 ** t)) + eps)
    return step


def rectify(t, b2=0.999):
    """(rho_t, r_t) of RAdam; r_t is None while rho_t is 5 or less."""
    top = 2 / (1 - b2) - 1
    rho = top - 2 * t * b2 ** t / (1 - b2 ** t)
    return rho, math.sqrt((rho - 4) * (rho - 2) * top / ((top - 4) * (top - 2) * rho)) if rho > 5 else None


def radam(lr, b1=0.9, b2=0.999, eps=1e-8):
    def step(w, g, t, s):
        s['m'] = b1 * s.get('m', 0) + (1 - b1) * g
        s['v'] = b2 * s.get('v', 0) + (1 - b2) * g * g
        m, r = s['m'] / (1 - b1 ** t), rectify(t, b2)[1]
        return w - lr * m if r is None else w - lr * r * m * math.sqrt(1 - b2 ** t) / (np.sqrt(s['v']) + eps)
    return step


def adabelief(lr, b1=0.9, b2=0.999, eps=1e-8):
    def step(w, g, t, s):
        s['m'] = b1 * s.get('m', 0) + (1 - b1) * g
        s['s'] = b2 * s.get('s', 0) + (1 - b2) * (g - s['m']) ** 2 + eps
        return w - lr * s['m'] / (1 - b1 ** t) / (np.sqrt(s['s'] / (1 - b2 ** t)) + eps)
    return step


def adan(lr, b1=0.02, b2=0.08, b3=0.01, eps=1e-8):
    """Adan as in the paper, without its restart. Here a beta is the weight of the NEW slope, as the paper writes it."""
    def step(w, g, t, s):
        d = g - s['g'] if t > 1 else np.zeros_like(g)
        s['m'] = (1 - b1) * s['m'] + b1 * g if t > 1 else g.copy()
        s['v'] = (1 - b2) * s['v'] + b2 * d if t > 1 else d
        s['n'] = (1 - b3) * s['n'] + b3 * (g + (1 - b2) * d) ** 2 if t > 1 else g * g
        s['g'] = g.copy()
        return w - lr * (s['m'] + (1 - b2) * s['v']) / (np.sqrt(s['n']) + eps)
    return step


def torch_version(rule):
    """Any rule above as a torch optimizer: class, used as torch_version(lambda lr: adan(lr))(params, lr)."""
    import torch

    class Opt(torch.optim.Optimizer):
        def __init__(self, params, lr):
            super().__init__(params, dict(lr=lr)); self.t, self.step_of, self.mem = 0, rule(lr), {}

        @torch.no_grad()
        def step(self):
            self.t += 1
            for group in self.param_groups:
                for p in group['params']:
                    p.copy_(torch.from_numpy(np.asarray(self.step_of(p.numpy().copy(), p.grad.numpy().copy(), self.t, self.mem.setdefault(p, {})), dtype=np.float32)))
    return Opt


def same_as_torch(mine, theirs, steps=50, tol=1e-9):
    """Largest difference between a rule of this file and a torch optimizer on 5 weights with random slopes, in 64-bit numbers."""
    import torch
    rng = np.random.default_rng(0); w, s = rng.normal(size=5), {}
    p = torch.tensor(w.copy(), requires_grad=True); o = theirs([p]); worst = 0
    for t in range(1, steps + 1):
        g = rng.normal(size=5) * np.array([.01, .1, 1, 10, 100]); p.grad = torch.tensor(g); o.step(); w = mine(w, g, t, s)
        worst = max(worst, float(np.abs(w - p.detach().numpy()).max()))
    assert worst < tol, worst
    return worst

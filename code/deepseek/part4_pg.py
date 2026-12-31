"""Part 4: the policy gradient by hand, on two possible answers, checked with PyTorch.

A policy chooses between "56" (probability 0.25) and "54" (probability 0.75). Reward: 2 for the right, well-formatted
answer, 1 for the wrong, well-formatted one. We sample four answers (one "56", three "54") and compute the push on the
two scores (logits), with and without a baseline. Then one step of size 1.
Every printed line is saved to results/part4_pg_stdout.txt, numbers to results/part4_pg.json.
CPU only. Run: ~/.venvs/attn/bin/python part4_pg.py"""
import math
import torch
from common import Log, save

log = Log('part4_pg')
p = [0.25, 0.75]                      # probability of "56" and of "54"
reward = [2.0, 1.0]
samples = [0, 1, 1, 1]                # one "56", three "54"


def push(a, weight):
    """weight x gradient of log pi(a) with respect to the two scores: weight x (onehot(a) - p)."""
    return [weight * ((1.0 if k == a else 0.0) - p[k]) for k in range(2)]


out = {}
for name, b in [('no baseline', 0.0), ('baseline = mean reward', sum(reward[a] for a in samples) / len(samples))]:
    log(f'== {name} (b = {b:.2f}) ==')
    rows = [push(a, reward[a] - b) for a in samples]
    for a, row in zip(samples, rows):
        log(f'  sampled {"56" if a == 0 else "54"}: reward {reward[a]:.0f}, weight {reward[a] - b:+.2f}, push on (56, 54) = ({row[0]:+.4f}, {row[1]:+.4f})')
    mean = [sum(r[k] for r in rows) / len(rows) for k in range(2)]
    log(f'  average push = ({mean[0]:+.4f}, {mean[1]:+.4f})')
    out[name] = {'b': b, 'rows': rows, 'mean': mean}

# the same with autograd: loss = -mean((r - b) * log pi(a))
z = torch.tensor([math.log(0.25), math.log(0.75)], requires_grad=True)
b = out['baseline = mean reward']['b']
logp = z.log_softmax(0)
loss = -sum((reward[a] - b) * logp[a] for a in samples) / len(samples)
loss.backward()
log(f'PyTorch: minus the gradient of the loss = ({-z.grad[0].item():+.4f}, {-z.grad[1].item():+.4f})')
new = (z - 1.0 * z.grad).detach().softmax(0)
log(f'one step of size 1: p(56) goes from 0.2500 to {new[0].item():.4f}')
out['torch'] = [-z.grad[0].item(), -z.grad[1].item()]
out['p_after'] = new[0].item()

# ---- the group mean includes the answer itself: every possible group of four, weighted by its probability
import itertools, re
def expected(baseline):
    tot = 0.0
    for g in itertools.product([0, 1], repeat=4):
        w = math.prod(p[a] for a in g)
        r = [reward[a] for a in g]
        tot += w * sum((r[i] - baseline(r, i)) * ((1.0 if g[i] == 0 else 0.0) - p[0]) for i in range(4)) / 4
    return tot
true = p[0] * (1 - p[0]) * (reward[0] - reward[1])      # exact gradient of the expected reward for the score of "56"
own = expected(lambda r, i: sum(r) / 4)
loo = expected(lambda r, i: (sum(r) - r[i]) / 3)
log('== all 16 possible groups of four, weighted by their probability ==')
log(f'  exact gradient of the expected reward, score of 56: {true:+.6f}')
log(f'  baseline = mean of the whole group:                 {own:+.6f}  (3/4 of the exact value)')
log(f'  baseline = mean of the other three answers:         {loo:+.6f}')
out['all_groups'] = {'true': true, 'own_mean': own, 'leave_one_out': loo}

# ---- k3: the value is right on average, its gradient is not the gradient of the KL
pt, pr = 0.9, 0.1                                        # two tokens; the model gives the first 0.9, the reference 0.1
z = torch.tensor(math.log(pt / (1 - pt)), requires_grad=True)
pm = torch.stack([torch.sigmoid(z), 1 - torch.sigmoid(z)]); ref = torch.tensor([pr, 1 - pr])
kl = (pm * (pm / ref).log()).sum()
g_kl, = torch.autograd.grad(kl, z, retain_graph=True)
x = ref / pm
g_k3, = torch.autograd.grad((pm.detach() * (x - x.log() - 1)).sum(), z)   # samples fixed, gradient through k3 only
log('== k3 with two tokens, model 0.9 / 0.1, reference 0.1 / 0.9 ==')
log(f'  gradient of the exact KL for the score: {g_kl.item():+.4f}')
log(f'  average gradient of k3 on sampled tokens: {g_k3.item():+.4f}')
out['k3_grad'] = {'kl': g_kl.item(), 'k3': g_k3.item()}

# ---- two holes in our toy checker
def accuracy_reward(text, truth):
    boxes = re.findall(r'\\boxed\{([^}]*)\}', text)
    return 1.0 if boxes and boxes[-1].strip() == truth else 0.0
def format_reward(text):
    return 1.0 if re.fullmatch(r'\s*<think>.+?</think>\s*<answer>.+?</answer>\s*', text, flags=re.S) else 0.0
log('== two holes in our toy checker ==')
for t, truth in [('<think>\\boxed{56}</think><answer>54</answer>', '56'), ('<think>half</think><answer>\\boxed{\\frac{1}{2}}</answer>', '\\frac{1}{2}')]:
    log(f'  accuracy {accuracy_reward(t, truth):.0f} + format {format_reward(t):.0f}   | truth {truth} | {t}')
save('part4_pg', out)

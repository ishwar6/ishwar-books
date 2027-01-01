"""Part 6b: is Equation 7 right? Exact sums over a three-token vocabulary, then a million samples, then autograd for the gradients."""
import torch
from common import Log, save

log = Log('v32_part6_kl')
torch.set_default_dtype(torch.float64); torch.manual_seed(0)
WORDS = ['teapot', 'cup', 'box']
new = torch.tensor([0.70, 0.25, 0.05])                      # the current policy, pi_theta
old = torch.tensor([0.60, 0.30, 0.10])                      # the policy that wrote the samples
ref = torch.tensor([0.50, 0.25, 0.25])                      # the reference


def k3(new, old, ref):
    x = ref / new
    return x - x.log() - 1


def fixed(new, old, ref):                                   # Equation 7
    return new / old * k3(new, old, ref)


true = (new * (new / ref).log()).sum().item()
log(f'true KL(new || ref), all three words added up: {true:.4f}')
log('                            samples from new   samples from old')
log(f'k3, exact average                     {(new * k3(new, old, ref)).sum():.4f}             {(old * k3(new, old, ref)).sum():.4f}')
log(f'Equation 7, exact average                  -             {(old * fixed(new, old, ref)).sum():.4f}')
s = torch.multinomial(old, 1_000_000, replacement=True)
a, b = k3(new, old, ref)[s], fixed(new, old, ref)[s]
log(f'one million samples from old: k3 {a.mean():.4f} (spread {a.std():.3f}), Equation 7 {b.mean():.4f} (spread {b.std():.3f})')


def grad(f, weight, detach=False):
    """Slope of the average estimate for the three logits. The samples stay fixed, as in training."""
    z = new.log().clone().requires_grad_()
    p = z.softmax(-1)
    if f == 'true':
        loss = (p * (p / ref).log()).sum()
    elif detach:
        loss = (weight * (p / old).detach() * k3(p, old, ref)).sum()
    else:
        loss = (weight * f(p, old, ref)).sum()
    return torch.autograd.grad(loss, z)[0]


G = {'true KL(new || ref)': grad('true', None), 'Equation 7': grad(fixed, old), 'k3, samples from old': grad(k3, old),
     'k3, samples from new': grad(k3, new), 'Eq. 7, ratio frozen': grad(None, old, detach=True)}
q = new.log().clone().requires_grad_()
G['true KL(ref || new)'] = torch.autograd.grad((ref * (ref / q.softmax(-1)).log()).sum(), q)[0]
log()
log('-- slope for each logit' + ' ' * 6 + ''.join(f'{w:>9}' for w in WORDS))
for name, g in G.items():
    log(f'{name:<29}' + ''.join(f'{v:>+9.4f}' for v in g.tolist()))

log()
log('-- the word "box": old 0.10, reference 0.25, and the new policy falls')
log('  new p   weight of k3   weight of Equation 7')
rows = []
for p in (0.25, 0.1, 0.05, 0.005, 0.0005, 0.00005):
    t = torch.tensor(p, requires_grad=True)
    w = [torch.autograd.grad(f(t, 0.1, 0.25), t)[0].item() * p for f in (k3, fixed)]   # d/dp times p = the factor of grad log p
    rows.append([p, *w]); log(f'{p:>7g} {w[0]:>+14.3f} {w[1]:>+19.4f}')
log(f'largest size that Equation 7 can reach below the reference: 0.25 / (e x 0.1) = {0.25 / (torch.e * 0.1):.4f}')
save('v32_part6_kl', {'true': true, 'rows': rows, 'grads': {k: v.tolist() for k, v in G.items()}})

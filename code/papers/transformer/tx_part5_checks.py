"""Part 5, three extra checks. They add to tx_part5.py and tx_part5_code.py and change nothing there.

1. Where the Adam step really peaks after the jump of the gradient (every step, not only the chosen ones).
2. How many of the 500 test lists of the tiny Transformer also occurred in its training batches, and how many of
   the lists that never occurred it reverses.
3. The start of the embeddings as the ONLY difference: the same first weights, the same batches and the same dropout
   masks, but with every embedding multiplied by 8 at the start.
4. The eight sentences of the packing example in their given order, with the same budget of 48 places.
"""
import copy, math, os, re
import torch
import torch.nn as nn
from common import Log, save

log, R = Log('part5_checks'), {}
for B2 in (0.98, 0.999):
    m = v = 0.0; best = (0, 0)
    for t in range(1, 401):
        g = 1.0 if t <= 200 else 10.0
        m = .9 * m + .1 * g; v = B2 * v + (1 - B2) * g * g
        best = max(best, ((m / (1 - .9 ** t)) / (math.sqrt(v / (1 - B2 ** t)) + 1e-9), t))
    log(f'beta2 = {B2}: the largest step is {best[0]:.3f} learning rates, at step {best[1]}'); R[f'peak_{B2}'] = best

L = [7, 19, 9, 17, 8, 12, 22, 16]
def pack(order):
    out, cur = [], []
    for n in order:
        if cur and max(cur + [n]) * (len(cur) + 1) > 48: out.append(cur); cur = []
        cur.append(n)
    return [max(b) * len(b) - sum(b) for b in out + [cur]]
log(f'padding per batch, given order {pack(L)} = {sum(pack(L))}; sorted {pack(sorted(L))} = {sum(pack(sorted(L)))}')
R['pack'] = [pack(L), pack(sorted(L))]

# the definitions of tx_part5_code.py, taken from the file itself
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'tx_part5_code.py')).read()
for name in ('lrate', 'pad_and_mask', 'make_batch', 'train_step', 'greedy'):
    exec(re.search(rf'^(@torch.no_grad\(\)\n)?def {name}\(.*?(?=\n\n\n)', src, re.S | re.M).group(0))
PAD_ID, BOS, EOS, V = 0, 1, 2, 13
D_MODEL, HEADS, D_FF, LAYERS = 64, 4, 128, 2
exec(re.search(r'^class TinyTransformer.*?(?=\n\n\n)', src, re.S | re.M).group(0))
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=PAD_ID)
test = make_batch(500, torch.Generator().manual_seed(99))
key = lambda row: tuple(x for x in row.tolist() if x > 2)

def run(model):
    opt = torch.optim.Adam(model.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: lrate(k + 1, D_MODEL, 200))
    gen = torch.Generator().manual_seed(1); seen = {key(r) for r in make_batch(64, gen)[0]} and set()
    torch.manual_seed(0)
    for _ in range(1000):
        b = make_batch(64, gen); seen |= {key(r) for r in b[0]}
        loss, _ = train_step(model, b, opt, sched, loss_fn)
    pred = greedy(model, test[0]); ok = []
    for i in range(500):
        want = test[2][i][test[2][i] != PAD_ID].tolist()
        ok.append(pred[i, 1:1 + len(want)].tolist() == want)
    old = [key(r) in seen for r in test[0]]
    return loss, sum(ok), sum(old), sum(a and b for a, b in zip(ok, old))

torch.manual_seed(0)
A = TinyTransformer(); B = copy.deepcopy(A)
with torch.no_grad(): B.emb.weight *= 8
for name, M in (('small start', A), ('the same start, embeddings x 8', B)):
    loss, ok, old, okold = run(M)
    log(f'{name}: loss {loss:.3f}, right {ok} / 500; {old} of the lists occurred in training ({okold} right), '
        f'{500 - old} did not ({ok - okold} right, {100 * (ok - okold) / (500 - old):.1f}%)')
    R[name] = [loss, ok, old, okold]
save('part5_checks', R)

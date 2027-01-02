"""Two counts from the saved routing decisions of OLMoE that moe_routing.py does not print: how many extra copies its
placement really makes (the number in its table is the most it may make), and how many of the 8 busiest experts of a
layer stay the same from the first half of a text to the second. No model and no timing.
Run: python code/multigpu/moe_copies.py -> results/moe_copies.json"""
import numpy as np
from common import RES, save
from moe_routing import E, add_redundant, balanced_placement

picks = np.load(RES / 'moe_picks.npz')
top8 = lambda p: set(np.argsort(-np.bincount(p.ravel(), minlength=E))[:8])
out = {}
for name in picks.files:
    p = picks[name].astype(np.int64)
    half = p.shape[1] // 2
    res = {'copies': {}}
    for gpus, most in ((8, 8), (16, 16), (64, 64)):
        made = [sum(len(g) - 1 for g in add_redundant(l[:half], gpus, most, balanced_placement(l[:half], gpus)).values()) for l in p]
        res['copies'][f'EP{gpus}'] = dict(most=most, mean=float(np.mean(made)), lowest=min(made), highest=max(made))
    res['same_busiest_8'] = float(np.mean([len(top8(l[:half]) & top8(l[half:])) for l in p]))
    out[name] = res
    print(name, res)
save('moe_copies', out)

"""Three checks after the runs of g4_train.py.   python code/jepa/g4_after.py
1. Is there anything left to read? Add a little noise to every number of the embedding (std 0.01), then probe again.
2. The same small cloud of test pictures at every check, for the 3D scene (src/three/jepa/data4.json).
3. How much the patches of one photo differ, in the SIGReg arm and in the others.
4. What the cut to the shortest list leaves for our own sampler, for two batch sizes."""
import json, os, sys
sys.argv = ['g4_train.py', '--epochs', '0']
import torch, g4_train as g

say_lines = []
def say(*a): print(*a, flush=True); say_lines.append(' '.join(map(str, a)))
HERE = os.path.dirname(os.path.abspath(g.__file__)); SAVED = os.path.expanduser('~/.cache/jepa_g4_{}.pt')
g.Xtr, g.Ytr = g.load('train'); g.Xte, g.Yte = g.load('test'); mean, std = g.Xtr.mean((0, 2, 3), keepdim=True), g.Xtr.std((0, 2, 3), keepdim=True)
g.Xtr, g.Xte, g.Ytr, g.Yte = ((g.Xtr - mean) / std).to(g.dev), ((g.Xte - mean) / std).to(g.dev), g.Ytr.to(g.dev), g.Yte.to(g.dev)
out = dict(noise={}, context={}, inside={}, inside_no_address={})

for name in ('ijepa_init_default_e0_s0', 'collapse_e4_s0', 'ijepa_e10_s0', 'sigreg_e10_s0', 'ijepa_e40_s0'):
    if not os.path.exists(SAVED.format(name)): continue
    net = g.Encoder().to(g.dev); net.load_state_dict(torch.load(SAVED.format(name))['net']); torch.manual_seed(0)
    clean, noisy = g.probe(lambda x: net(x).mean(1)), g.probe(lambda x: (lambda s: s + .01 * torch.randn_like(s))(net(x).mean(1)))
    out['noise'][name] = dict(clean=clean, noisy=noisy)
    say(f"{name:26s} linear {clean['linear']:.1f}, with noise of 0.01 {noisy['linear']:.1f}   kNN {clean['knn']:.1f}, with noise {noisy['knn']:.1f}")

for name in ('ijepa_init_default_e0_s0', 'ijepa_e10_s0', 'sigreg_e10_s0'):      # how much do the 64 patches of one photo differ?
    if not os.path.exists(SAVED.format(name)): continue
    net = g.Encoder().to(g.dev); net.load_state_dict(torch.load(SAVED.format(name))['net']); s = g.embed(net, g.Xte[:2000])
    out['inside'][name] = (s.var(1, unbiased=False).mean(0).sum() / s.flatten(0, 1).var(0, unbiased=False).sum()).item()
    c = s - s.mean(0); out['inside_no_address'][name] = (c.var(1, unbiased=False).mean(0).sum() / c.flatten(0, 1).var(0, unbiased=False).sum()).item()
    say(f"{name:26s} share of the patch variance that lies inside one photo: {out['inside'][name]:.3f}, without the address {out['inside_no_address'][name]:.3f}")
    if 'sigreg' not in name: continue
    torch.manual_seed(0); real, fair = [], []                       # the penalty at the end, as in training, and for a truly Gaussian batch
    with torch.no_grad():
        for _ in range(40):
            x = g.crop(g.Xte[torch.randperm(10000)[:128]]); real.append(g.sigreg(net(x)[:, torch.randperm(64, device=g.dev)[:8]].transpose(0, 1)).item()); fair.append(g.sigreg(torch.randn(8, 128, 192, device=g.dev)).item())
    out['penalty'] = dict(real=sum(real) / 40, gaussian=sum(fair) / 40); say(f"SIGReg term at the end: {out['penalty']['real']:.2f}; for a Gaussian batch of this size {out['penalty']['gaussian']:.2f}")

for n in (64, 128, 256):
    c = [g.sample_masks(n)[0].shape[1] for _ in range(400)]; out['context'][n] = sum(c) / len(c)
    say(f'batch {n}: {sum(c) / len(c):.1f} of 64 patches left for the context encoder')

pick = torch.cat([(g.Yte[:2000].cpu() == c).nonzero()[:30, 0] for c in (0, 6, 1)])         # 30 airplanes, 30 frogs, 30 cars
scene = dict(names=['aeroplane', 'frog', 'car'], each=30, arms={})
for arm, name in (('collapse', 'collapse_e4_s0'), ('ijepa', 'ijepa_e10_s0')):
    clouds = torch.load(SAVED.format(name))['clouds'].double(); log = json.load(open(f'{HERE}/results/g4_{name}.json'))['log']
    clouds = clouds - clouds.mean(1, keepdim=True); axes = torch.linalg.svd(clouds.flatten(0, 1), full_matrices=False)[2][:3]
    scene['arms'][arm] = [dict(epoch=round(r['epoch'], 1), loss=r['loss'], std=r['std'], linear=r['linear'], p=[[round(v, 4) for v in q] for q in (c[pick] @ axes.T).tolist()]) for r, c in zip(log, clouds)]
json.dump(scene, open(f'{HERE}/../../src/three/jepa/data4.json', 'w'), separators=(',', ':'))
json.dump(out, open(f'{HERE}/results/g4_after.json', 'w'), indent=1); open(f'{HERE}/results/g4_after_stdout.txt', 'w').write('\n'.join(say_lines) + '\n')

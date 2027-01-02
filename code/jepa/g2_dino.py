"""Centering against sharpening (DINO) in the toy world of g2_toy.py: switch one of them off and look at the teacher.

Student and teacher give 16 scores for each look. The teacher is a slow copy (EMA, momentum 0.99). Its scores lose their running mean
(centering) and are divided by a low temperature (sharpening); then softmax. Student temperature 0.1, teacher 0.04 with sharpening, 1 without.
run: ~/.venvs/attn/bin/python code/jepa/g2_dino.py      (CPU, under a minute)"""
import copy, math, statistics as st
import torch, torch.nn as nn, torch.nn.functional as F
from common import Log, save, timer
from g2_toy import balls, look, BATCH, SENSORS
torch.set_num_threads(3)
K, STEPS, SEEDS = 16, 2000, 5

def H(p): return -(p * (p + 1e-12).log()).sum(-1)

def train(center, sharp, seed):
    torch.manual_seed(seed); g = torch.Generator().manual_seed(1000 + seed)
    student = nn.Sequential(nn.Linear(SENSORS, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, K))
    teacher, c = copy.deepcopy(student), torch.zeros(K)
    opt, tt = torch.optim.AdamW(student.parameters(), lr=1e-3, weight_decay=1e-4), .04 if sharp else 1.
    for _ in range(STEPS):
        u = balls(BATCH, g); a, b = look(u, g), look(u, g)
        with torch.no_grad():
            ta, tb = teacher(a), teacher(b)
            pa, pb = [F.softmax((t - c if center else t) / tt, 1) for t in (ta, tb)]
            c = .9 * c + .1 * torch.cat([ta, tb]).mean(0)
        loss = -((pa * F.log_softmax(student(b) / .1, 1)).sum(1).mean() + (pb * F.log_softmax(student(a) / .1, 1)).sum(1).mean()) / 2
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            for p, q in zip(teacher.parameters(), student.parameters()): p.lerp_(q, .01)
    with torch.no_grad():
        u = balls(4000, torch.Generator().manual_seed(99)); g = torch.Generator().manual_seed(98); x, y = look(u, g), look(u, g)
        p, q = F.softmax((teacher(x) - c * center) / tt, 1), F.log_softmax(student(y) / .1, 1)
    h, kl = H(p).mean().item(), ((p * ((p + 1e-12).log() - q)).sum(1)).mean().item()
    return dict(loss=loss.item(), entropy=h / math.log(K), mean_entropy=H(p.mean(0)).item() / math.log(K), kl=kl, used=len(p.argmax(1).unique()), top=p.mean(0).max().item())

if __name__ == '__main__':
    log, out, t = Log('g2_dino'), {}, timer()
    log('entropy of one answer and of the mean answer, as a part of the maximum ln(16); outputs that are ever the largest')
    for name, c, s in (('both', 1, 1), ('sharpening only', 0, 1), ('centering only', 1, 0), ('neither', 0, 0)):
        out[name] = r = [train(c, s, k) for k in range(SEEDS)]
        m = {k: st.mean(x[k] for x in r) for k in r[0]}
        log(f'{name:16s} loss {m["loss"]:.4f}  one answer {m["entropy"]:.3f}  mean answer {m["mean_entropy"]:.3f}  KL {m["kl"]:.4f}  outputs used {[x["used"] for x in r]}')
    save('g2_dino', out); log(f'{t():.0f} s')

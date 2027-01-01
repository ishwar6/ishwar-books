"""One vector against a soft search. A reader network takes in a row of digits; a writer network must write it backwards.
Model 1 passes only the reader's last state (Sutskever 2014). Model 2 may also look back at every state (Bahdanau 2014)."""
import numpy as np, torch
from torch import nn
from h2_common import Log, save, heavy
log = Log('h2_attention'); dev = 'cpu'; H, STEPS, B, MAXLEN = 64, 4000, 128, 20; torch.set_num_threads(6)


class Seq(nn.Module):
    def __init__(s, att):
        super().__init__(); s.att = att; s.e = nn.Embedding(11, 32); s.enc = nn.GRU(32, H, batch_first=True); s.dec = nn.GRUCell(32 + (H if att else 0), H)
        s.out = nn.Linear(H + (H if att else 0), 10)
        if att: s.W, s.U, s.v = nn.Linear(H, H, bias=False), nn.Linear(H, H), nn.Linear(H, 1, bias=False)

    def forward(s, x, y):                                    # y: the right answer, or None to write freely
        h, last = s.enc(s.e(x)); z = last[0]; prev = torch.full((len(x),), 10); outs, al = [], []; keys = s.U(h) if s.att else None; ctx = h.new_zeros(len(x), H)
        for t in range(x.shape[1]):
            if s.att:
                a = s.v(torch.tanh(s.W(z)[:, None] + keys)).squeeze(-1).softmax(1); ctx = (a[..., None] * h).sum(1); al.append(a); z = s.dec(torch.cat([s.e(prev), ctx], 1), z); o = s.out(torch.cat([z, ctx], 1))
            else: z = s.dec(s.e(prev), z); o = s.out(z)
            outs.append(o); prev = y[:, t] if y is not None else o.argmax(1)
        return torch.stack(outs, 1), al


LENS = [4, 8, 12, 16, 20]; out = {'lens': LENS}
with heavy('h2_attention'):
    for name, att in (('one vector', False), ('soft search', True)):
        res = []
        for seed in range(3):
            torch.manual_seed(seed); m = Seq(att); opt = torch.optim.Adam(m.parameters(), 3e-3); sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-3, total_steps=STEPS)
            for st in range(STEPS):
                n = int(torch.randint(2, MAXLEN + 1, (1,))); x = torch.randint(0, 10, (B, n)); y = x.flip(1)
                l = nn.functional.cross_entropy(m(x, y)[0].reshape(-1, 10), y.reshape(-1)); opt.zero_grad(); l.backward(); nn.utils.clip_grad_norm_(m.parameters(), 1.); opt.step(); sch.step()
            torch.manual_seed(99)
            with torch.no_grad():
                r = []
                for n in LENS: x = torch.randint(0, 10, (1000, n)); r.append(100 * (m(x, None)[0].argmax(-1) == x.flip(1)).all(1).float().mean().item())
                res.append(r); print(name, seed, r, flush=True)
                if att and seed == 0: x = torch.tensor([[3, 1, 4, 1, 5, 9, 2, 6]]); o, al = m(x, None); out['example'] = dict(x=x[0].tolist(), y=o.argmax(-1)[0].tolist(), a=[[round(v, 3) for v in a[0].tolist()] for a in al])
        out[name] = dict(mean=np.mean(res, 0).tolist(), all=res, params=sum(p.numel() for p in m.parameters()))
log('Write a row of digits backwards. Share of rows with no mistake at all (1,000 new rows, mean of 3 seeds)'); log('')
log('digits in the row    one vector    soft search')
for i, n in enumerate(LENS): log(f"{n:3d}                    {out['one vector']['mean'][i]:5.1f} %       {out['soft search']['mean'][i]:5.1f} %")
log(''); log('input   ', *out['example']['x']); log('output  ', *out['example']['y']); log('most weight, for each output digit, on input number:', *[int(np.argmax(a)) + 1 for a in out['example']['a']])
save('h2_attention', out)

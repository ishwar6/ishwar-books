"""Part 7c: Keep Routing. First rounding, then a toy with four experts, then a real mixture-of-experts model
(granite-3.1-1b-a400m: 24 layers, 32 experts, 8 used) that reads the same text in two number formats."""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save

log = Log('v32_part7_routing')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)
log('-- the same numbers, added in another order')
log('(0.1 + 1e20) - 1e20 =', (0.1 + 1e20) - 1e20, '    0.1 + (1e20 - 1e20) =', 0.1 + (1e20 - 1e20))

log(); log('-- a toy router: four experts, the best two are used')
OUT = torch.tensor([1.0, 3.0, -2.0, 0.5])                   # what each expert answers
SCORE = torch.tensor([2.0, 1.3000, 1.2999, 0.5])            # experts 2 and 3 are almost tied


def moe(score, keep=None):
    top = score.topk(2).indices if keep is None else keep   # keep = the choice saved while sampling
    return top, (score[top].softmax(-1) * OUT[top]).sum()


top0, y0 = moe(SCORE)
toy = []
for nudge in (0.0, 0.00005, 0.0002, 0.01):
    s = SCORE + torch.tensor([0, 0, nudge, 0])
    t, y = moe(s); _, yk = moe(s, top0)
    toy.append([nudge, y.item(), yk.item()]); log(f'nudge {nudge:<8} experts {(t + 1).tolist()}  output {y:+.4f}   with the saved choice {yk:+.4f}')

log(); log('-- a real model: the same weights and the same text, in 16-bit and in 32-bit numbers')
NAME, N, NEW = 'ibm-granite/granite-3.1-1b-a400m-base', 16, 160
START = ['Mira hid the silver key inside the blue teapot. Then she', 'The history of the lock begins in', 'To solve the equation, first we',
         'def find_key(rooms):\n']
SAVED, MODE = [], ['free']


def patch(model):
    for i, layer in enumerate(model.model.layers):
        router = layer.block_sparse_moe.router

        def forward(h, router=router, i=i):
            logits = torch.nn.functional.linear(h, router.weight).float()
            top = SAVED[i].to(h.device) if MODE[0] == 'keep' else logits.topk(router.top_k, -1).indices
            if MODE[0] == 'save':
                SAVED.append(top.cpu())
            if MODE[0] == 'look':
                LOOK.append(top.cpu())
            return top, logits.gather(-1, top).softmax(-1).type_as(h), logits
        router.forward = forward
    return model


LOOK, t0 = [], time.time()
with heavy('v32 part7 routing'), torch.no_grad():
    tok = AutoTokenizer.from_pretrained(NAME)
    m16, m32 = (patch(AutoModelForCausalLM.from_pretrained(NAME, dtype=d).to(DEV).eval()) for d in (torch.bfloat16, torch.float32))
    acc = []; flips = []; tokflip = []
    for q in START:
        ids = tok(q, return_tensors='pt').input_ids.to(DEV)
        out = m16.generate(ids.repeat(N, 1), do_sample=True, top_k=0, top_p=1.0, temperature=1.0, min_new_tokens=NEW, max_new_tokens=NEW, pad_token_id=0)
        SAVED.clear(); LOOK.clear()
        run = lambda m, mode: (MODE.__setitem__(0, mode), m(out).logits[:, ids.shape[1] - 1:-1].float().log_softmax(-1))[1]
        old = run(m16, 'save'); free = run(m32, 'look'); kept = run(m32, 'keep'); MODE[0] = 'free'
        same = torch.stack([(a[:, :, None] == b[:, None, :]).any(-1).all(-1) for a, b in zip(SAVED, LOOK)])   # (layers, all tokens)
        same = same.view(len(SAVED), len(out), -1)[:, :, ids.shape[1]:].flatten(1)                          # the written tokens only
        flips.append(1 - same.float().mean(1)); tokflip.append((~same).any(0).float().mean())
        x = out[:, ids.shape[1]:, None]
        for new in (free, kept):
            r = (new - old).gather(-1, x)[..., 0].exp()
            acc.append(torch.stack([(old.exp() * (old - new)).sum(-1).mean(), (torch.maximum(r, 1 / r) > 1.2).float().mean(), torch.maximum(r, 1 / r).max()]).cpu())
    n = len(START) * N * NEW
acc = torch.stack(acc).view(len(START), 2, 3)
kl, far, worst = acc[..., 0].mean(0), acc[..., 1].mean(0), acc[..., 2].max(0).values
flip = torch.stack(flips).mean(0)
log(f'{n:,} written tokens. Sets of 8 experts (one token, one layer) that changed: {flip.mean():.1%}')
log(f'tokens with a changed set in at least one of the 24 layers: {torch.stack(tokflip).mean():.1%}')
log('                            mean KL, tokens   ratio off by 1.2 times   worst ratio')
for name, i in (('32-bit, routes free', 0), ('32-bit, routes kept', 1)):
    log(f'{name:<25} {kl[i]:>17.6f} {far[i]:>22.3%} {worst[i]:>13.2f}')
save('v32_part7_routing', {'toy': toy, 'flip': flip.tolist(), 'kl': kl.tolist(), 'far': far.tolist(), 'worst': worst.tolist(), 'n': n})
print(f'{time.time() - t0:.0f} s')

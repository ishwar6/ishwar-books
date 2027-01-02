"""Part 6c: the two KL estimates on a real model. Reference = Qwen2.5-0.5B (base). Current policy = its Instruct version.
Old policy = a mix of the two: 90% Instruct (nearly up to date) or 50% (stale). The old policy writes. We know all three full
distributions at every token, so we can compare each estimate, and its slope for the logits, with the true KL."""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save

log = Log('v32_part6_real')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
BASE, INST, N, NEW = 'Qwen/Qwen2.5-0.5B', 'Qwen/Qwen2.5-0.5B-Instruct', 12, 100
ASK = ['Write a short story about a silver key.', 'Why is the sky blue?', 'Give me a recipe for lentil soup.',
       'Explain how a lock works.', 'What is 17 times 23? Think step by step.', 'Write a poem about a blue teapot.']
ENDS = torch.tensor([151645, 151643], device=DEV)
load = lambda n: AutoModelForCausalLM.from_pretrained(n, dtype=torch.float32).to(DEV).eval()


def study(old, new, ref, tok):
    est, wt, low, top = [], [], [], []
    for q in ASK:
        ids = tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].to(DEV)
        out = old.generate(ids.repeat(N, 1), do_sample=True, top_k=0, top_p=1.0, temperature=1.0, repetition_penalty=1.0, max_new_tokens=NEW, pad_token_id=tok.pad_token_id)
        m = ids.shape[1]
        for row in out:                                     # one answer at a time, up to its end mark
            stop = torch.isin(row[m:], ENDS).nonzero()     # Qwen has two end marks; the second is also the padding
            row = row[: m + (stop[0].item() + 1 if len(stop) else NEW)]
            lo, ln, lr = (x(row[None]).logits[0, m - 1:-1].float().cpu().double().log_softmax(-1) for x in (old, new, ref))
            x = row[m:, None].cpu()
            po, pn, r = lo.exp(), ln.exp(), (lr - ln).exp()
            true = (pn * (ln - lr)).sum(-1)
            k3, w3 = r - r.log() - 1, 1 - r                  # the estimate, and the number in front of grad log new
            k7, w7 = pn / po * k3, pn / po * (ln - lr)
            slope = lambda w: po * w - pn * (po * w).sum(-1, keepdim=True)      # exact average slope for every logit
            g, g3, g7 = pn * (ln - lr) - pn * true[:, None], slope(w3), slope(w7)
            pick = lambda a: a.gather(1, x)[:, 0]
            est.append(torch.stack([true, (po * k3).sum(-1), (po * k7).sum(-1), pick(k3), pick(k7), g.norm(dim=-1), (g3 - g).norm(dim=-1), (g7 - g).norm(dim=-1)]))
            wt.append(torch.stack([pick(w3).abs(), pick(w7).abs()])); low.append(pick(r) > 10)
            top.append(torch.stack([pick(po), pick(pn), pick(lr.exp())]))
    return torch.cat(est, 1), torch.cat(wt, 1), torch.cat(low), torch.cat(top, 1)


t0, res = time.time(), {}
with heavy('v32 part6 real'), torch.no_grad():
    tok = AutoTokenizer.from_pretrained(INST); ref, new = load(BASE), load(INST)
    for mix in (0.9, 0.5):
        torch.manual_seed(0); tops = {}
        old = load(INST)
        for o, b in zip(old.parameters(), ref.parameters()):
            o.lerp_(b, 1 - mix)
        est, wt, low, top = study(old, new, ref, tok); m = est.mean(1); n = est.shape[1]
        log(f'-- old policy = {mix:.0%} Instruct, {n:,} sampled tokens. Mean true KL(new || ref) over their places = {m[0]:.4f}')
        log('                                       k3      Equation 7')
        log(f'exact average under old          {m[1]:>8.4f} {m[2]:>12.4f}')
        log(f'error of the average             {m[1] / m[0] - 1:>+8.1%} {abs(m[2] / m[0] - 1):>12.1%}')
        log(f'error of the slope               {m[6] / m[5]:>8.1%} {m[7] / m[5]:>12.1%}')
        log(f'average over the sampled tokens  {m[3]:>8.4f} {m[4]:>12.4f}')
        log(f'largest |weight|, sampled tokens {wt[0].max():>8.1f} {wt[1].max():>12.1f}')
        a = wt[:, low].mean(1); b = wt[:, low].max(1).values
        log(f'sampled tokens with new < ref / 10:  {int(low.sum())} of {n:,}')
        log(f'    their mean |weight|          {a[0]:>8.1f} {a[1]:>12.1f}')
        log(f'    their largest |weight|       {b[0]:>8.1f} {b[1]:>12.1f}')
        for i, name in ((0, 'k3'), (1, 'Equation 7')):
            o, p, q = top[:, wt[i].argmax()].tolist()
            log(f'largest {name} |weight|: old {o:.2g}, new {p:.2g}, ref {q:.2g}')
            tops[name] = [o, p, q]
        log()
        res[str(mix)] = {'n': n, 'means': m.tolist(), 'tops': tops, 'low': int(low.sum()), 'low_mean': a.tolist(), 'low_max': b.tolist(), 'max': wt.max(1).values.tolist()}
save('v32_part6_real', res)
print(f'{time.time() - t0:.0f} s')

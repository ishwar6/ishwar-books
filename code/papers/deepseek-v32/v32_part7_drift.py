"""Part 7b: off-policy drift in a real, small GRPO run. Qwen2.5-0.5B-Instruct answers sums, and the same batch of answers is used
for many update steps. We watch Equation 9's drift of each answer, without the mask and with it."""
import re, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save

log = Log('v32_part7_drift')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
NAME, G, NEW, EPOCHS, LR, EPS, DELTA = 'Qwen/Qwen2.5-0.5B-Instruct', 8, 40, 6, 2e-7, 0.2, 0.05
ASK = [(17, 26, 9), (48, 35, 12), (63, 29, 14), (81, 47, 25), (36, 58, 7), (92, 15, 33), (27, 64, 18), (55, 38, 21)]


def logps(model, ids, m):
    lp = model(ids).logits[:, m - 1:-1].float().log_softmax(-1)
    return lp.gather(-1, ids[:, m:, None])[..., 0]


def rollout(model, tok):
    data = []
    for a, b, c in ASK:
        q = f'What is {a} + {b} - {c}? Reply with one short line of working and the result.'
        ids = tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].to(DEV)
        m = ids.shape[1]
        with torch.no_grad():
            out = model.generate(ids.repeat(G, 1), do_sample=True, top_k=0, top_p=1.0, temperature=1.0, repetition_penalty=1.0, max_new_tokens=NEW, pad_token_id=tok.pad_token_id)
            old = logps(model, out, m)
        ans = out[:, m:]
        end = (ans == tok.eos_token_id).int().cumsum(1)
        keep = ((end == 0) | ((end == 1) & (ans == tok.eos_token_id))).float()       # tokens up to the end mark
        R = torch.tensor([float((re.findall(r'-?\d+', tok.decode(x, skip_special_tokens=True)) or ['x'])[-1] == str(a + b - c)) for x in ans], device=DEV)
        data.append((out, m, old, keep, R - R.mean(), R))
    return data


def run(use_mask, data, tok):
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(DEV).eval()
    opt = torch.optim.AdamW(model.parameters(), LR, weight_decay=0.0)
    hist, hidden = [], 0
    for step in range(EPOCHS * len(data) + 1):
        if step % len(data) == 0:
            with torch.no_grad():
                d = torch.cat([((old - logps(model, o, m)) * k).sum(1) / k.sum(1) for o, m, old, k, A, R in data])
            A = torch.cat([x[4] for x in data])
            hist.append([step, d[A > 0].mean().item(), d[A < 0].mean().item(), d[A < 0].max().item(), int((d[A < 0] > DELTA).sum())])
        if step == EPOCHS * len(data):
            return hist, hidden
        out, m, old, keep, A, _ = data[step % len(data)]
        new = logps(model, out, m)
        r = (new - old).exp()
        value = torch.minimum(r * A[:, None], r.clamp(1 - EPS, 1 + EPS) * A[:, None])
        if use_mask:
            far = ((old - new.detach()) * keep).sum(1) / keep.sum(1) > DELTA         # Equation 9
            M = 1 - (far & (A < 0)).float(); hidden += int((1 - M).sum())
            value = value * M[:, None]
        loss = -((value * keep).sum(1) / keep.sum(1)).mean()
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()


t0 = time.time()
with heavy('v32 part7 drift'):
    torch.manual_seed(0)
    tok = AutoTokenizer.from_pretrained(NAME)
    first = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(DEV).eval()
    data = rollout(first, tok)
    R, A = torch.cat([x[5] for x in data]), torch.cat([x[4] for x in data])
    log(f'{len(R)} answers, {int(R.sum())} right. Negative advantage: {int((A < 0).sum())}. Positive: {int((A > 0).sum())}.')
    res = {}
    for name, use in (('no mask', False), ('mask', True)):
        h, hidden = run(use, data, tok); res[name] = h
        log(); log(f'-- {name}' + (f', threshold {DELTA}: {hidden} times an answer was left out of a step' if use else ''))
        log('update steps   drift, positive   drift, negative   largest negative   over the threshold')
        for s, p, n, mx, c in h:
            log(f'{s:>12} {p:>+17.4f} {n:>+17.4f} {mx:>+18.4f} {c:>20}')
save('v32_part7_drift', res)
print(f'{time.time() - t0:.0f} s')

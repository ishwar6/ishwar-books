"""Part 7: the 10 steps of Newton-Schulz (equation 28). We take a real gradient of a small model, run the steps, and look at its singular values.
The goal is 1 for each of them. We also try each set of numbers alone for all 10 steps, and 16-bit arithmetic."""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, save, heavy

FAST, CALM = (3.4445, -4.7750, 2.0315), (2, -1.5, 0.5)
HYBRID = [FAST] * 8 + [CALM] * 2


def schulz(M, plan=HYBRID, watch=None):
    M = M / M.float().norm().clamp_min(1e-30).to(M.dtype)      # a matrix of zeros stays zero
    for a, b, c in plan:
        G = M @ M.mT if M.shape[-2] <= M.shape[-1] else None
        if G is not None:
            X = G @ M; M = a * M + b * X + c * (G @ X)
        else:
            G = M.mT @ M; X = M @ G; M = a * M + b * X + c * (X @ G)
        if watch is not None: watch.append(torch.linalg.svdvals(M.float().cpu()))
    return M


if __name__ == '__main__':
    log, name = Log('v4_part7_schulz'), 'Qwen/Qwen2.5-0.5B'
    with heavy('v4 part7 schulz'):
        tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
        ids = tok('\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'][:400]), return_tensors='pt').input_ids[0, :4096].view(8, 512)
        W = model.model.layers[10].mlp.down_proj.weight; model.requires_grad_(False); W.requires_grad_(True)
        model(ids, labels=ids).loss.backward(); G = W.grad
    log(f'the gradient of one matrix of {name}: {G.shape[0]} x {G.shape[1]}')
    s0 = torch.linalg.svdvals(G); s0 = s0 / G.norm(); res = {'start': s0.tolist()}
    log(f'{"":30}{"smallest":>10}{"middle":>9}{"largest":>9}{"within 1% of 1":>17}')
    def show(t, s):
        r = [s.min().item(), s.median().item(), s.max().item(), ((s - 1).abs() < .01).float().mean().item()]; res[t] = r
        log(f'{t:30}{r[0]:>10.4f}{r[1]:>9.4f}{r[2]:>9.4f}{r[3]:>17.1%}')
    show('at the start', s0)
    w = []; schulz(G, watch=w); show('after the 8 fast steps', w[7]); show('after the 2 calm steps', w[9])
    v = []; schulz(G, [FAST] * 10, v); show('10 fast steps, no calm ones', v[9])
    u = []; schulz(G, [CALM] * 10, u); show('10 calm steps, no fast ones', u[9])
    b = []; schulz(G.to(torch.bfloat16), watch=b); show('8 + 2, in 16-bit numbers', b[9])
    res['end'] = w[9].tolist(); res['mid'] = w[7].tolist(); save('v4_part7_schulz', res)

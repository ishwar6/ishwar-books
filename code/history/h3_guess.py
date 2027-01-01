"""Page 1: what next-word prediction teaches. GPT-1 (2018) and GPT-2 small (2019), real weights, no training by us.
We ask for the most likely next pieces of text, and work out the loss of the true next word."""
import math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from h3_common import Log, heavy, save

ASK = [('The capital of France is', ' Paris'), ('The cat sat on the', ' mat'), ('Two plus two equals', ' four'),
       ('She dropped the glass and it', ' broke')]

if __name__ == '__main__':
    log, out = Log('h3_guess'), {}
    with heavy('h3_guess'), torch.no_grad():
        for name in ('openai-community/openai-gpt', 'openai-community/gpt2'):
            tok, m = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name).eval()
            log(f'-- {name.split("/")[1]}: {sum(p.numel() for p in m.parameters()) / 1e6:.0f} million parameters')
            for text, truth in ASK:
                ids = tok(text, return_tensors='pt').input_ids
                p = m(ids).logits[0, -1].softmax(-1)
                top = p.topk(4); t = tok.encode(truth if 'gpt2' in name else truth.strip())[0]
                best = ', '.join(f'{tok.decode([i]).strip()} {v:.0%}' for v, i in zip(top.values.tolist(), top.indices.tolist()))
                log(f'{text} ... {best}'); log(f'      true next word "{truth.strip()}": probability {p[t]:.4f}, loss {-math.log(p[t]):.2f}')
                out.setdefault(name, []).append([text, truth.strip(), p[t].item(), best])
    save('h3_guess', out)

"""Part 8: does a model give the same answer if other requests share its batch? We send 16 prompts of the same length to Qwen2.5-0.5B, each
one alone and then all together, and compare the bits of the raw scores. Once for the first 127 tokens, read at once, and once for the
128th token, given alone with the saved memory (as in writing, but the token is known). Each run is done twice. On the GPU and on the CPU of a Mac."""
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, save, heavy

NAME, N, LEN = 'Qwen/Qwen2.5-0.5B', 16, 128


def same(a, b):
    """Share of scores with the same bits. (== would call 0.0 and -0.0 equal. From 16 to 32 bits, no two different numbers become one.)"""
    return (a.view(torch.int32) == b.view(torch.int32)).sum().item() / a.numel()


def scores(m, ids):
    """Scores of the first 127 tokens, and then of the last one, given alone."""
    o = m(ids[:, :-1], use_cache=True); return o.logits.float().cpu(), m(ids[:, -1:], past_key_values=o.past_key_values).logits.float().cpu()


if __name__ == '__main__':
    log, res = Log('v4_part8_batch'), {}
    log(f'a first look: (0.1 + 0.2) + 0.3 = {(0.1 + 0.2) + 0.3!r}   0.1 + (0.2 + 0.3) = {0.1 + (0.2 + 0.3)!r}')
    with heavy('v4 part8 batch'), torch.no_grad():
        tok = AutoTokenizer.from_pretrained(NAME)
        ids = tok('\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'][:800]), return_tensors='pt').input_ids[0, :N * LEN].view(N, LEN)
        log(f'{NAME}, {N} prompts of {LEN} tokens. Scores with exactly the same bits:')
        log(f'{"":26}{"alone, twice":>14}{"batch, twice":>14}{"alone / batch":>15}{"largest gap":>13}{"other best token":>18}')
        for dev, dt, name in (('mps', torch.float32, 'GPU, 32 bits'), ('mps', torch.float16, 'GPU, 16 bits'), ('cpu', torch.float32, 'CPU, 32 bits')):
            m = AutoModelForCausalLM.from_pretrained(NAME, dtype=dt).to(dev).eval(); x = ids.to(dev)
            one, two = ([torch.cat(z) for z in zip(*(scores(m, x[i:i + 1]) for i in range(N)))] for _ in range(2)); both, again = scores(m, x), scores(m, x)
            for k, what in enumerate(('127 at once', '1 token')):
                a, b, c, d = one[k], two[k], both[k], again[k]; r = [same(a, b), same(a, c), (a - c).abs().max().item(), (a.argmax(-1) != c.argmax(-1)).sum().item(), a.shape[0] * a.shape[1], same(c, d)]
                res[f'{name}, {what}'] = r; log(f'{name + ", " + what:26}{r[0]:>14.1%}{r[5]:>14.1%}{r[1]:>15.1%}{r[2]:>13.1e}{f"{r[3]} of {r[4]:,}":>18}')
        save('v4_part8_batch', res)

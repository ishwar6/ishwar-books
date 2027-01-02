"""Part 6: numbers of 4 bits for a memory. (1) The format of the paper, built by hand: values of E2M1, and one E4M3 scale for each 16 numbers.
(2) The stored memory of a real model (Qwen2.5-0.5B, not trained for this) is squeezed into several formats, and we measure how well it continues a text."""
import glob, os
import torch, torch.nn.functional as F
from common import Log, heavy, save

E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6]); MAX = {'e2m1': 6., 'e4m3': 448.}


def minifloat(x, exp_bits, man_bits, bias, top):
    """rounds to the nearest number of a small floating-point format"""
    a = x.abs().clamp(max=top); e = torch.floor(torch.log2(a.clamp(min=1e-30))).clamp(min=1 - bias); step = 2. ** (e - man_bits)
    return torch.sign(x) * (torch.round(a / step) * step).clamp(max=top)


e4m3 = lambda x: minifloat(x, 4, 3, 7, 448.)
e2m1 = lambda x: minifloat(x, 2, 1, 1, 6.)


def fp4(x, group=16, power2=False):
    """x: (..., channels). One scale for each group: the largest size in the group becomes 6."""
    s = x.shape; x = x.reshape(-1, group); k = x.abs().amax(-1, keepdim=True) / 6
    k = 2. ** torch.ceil(torch.log2(k.clamp(min=1e-30))) if power2 else e4m3(k).clamp(min=2. ** -9)
    return (e2m1(x / k) * k).reshape(s)


def fp8(x):
    """8 bits for each number, and one scale for the whole entry"""
    k = x.abs().amax(-1, keepdim=True).clamp(min=1e-30) / 448; return e4m3(x / k) * k


FORMATS = {'8 bits, E4M3, a scale for 64': (fp8, 8.5), '4 bits, one scale for 16 (the paper)': (lambda x: fp4(x, 16), 4.5), '4 bits, one scale for 64': (lambda x: fp4(x, 64), 4.125), '4 bits, scale 2^n for 32 (MXFP4)': (lambda x: fp4(x, 32, True), 4.25)}

if __name__ == '__main__':
    log = Log('v41_part6_fp4')
    x = torch.tensor([.9, -.3, .05, 2.4, -1.1, .6, .2, -.7]); k = e4m3(x.abs().max() / 6)
    log('by hand: numbers   ', *[f'{v:6.2f}' for v in x.tolist()]); log(f'scale {k.item():.4f}, divided', *[f'{v:6.2f}' for v in (x / k).tolist()])
    log('nearest of 15 values', *[f'{v:5.1f} ' for v in e2m1(x / k).tolist()]); log('read back          ', *[f'{v:6.2f}' for v in (e2m1(x / k) * k).tolist()])
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from v41_tiny import text
    name, dev = 'Qwen/Qwen2.5-0.5B', 'mps'; tok = AutoTokenizer.from_pretrained(name, local_files_only=True); m = AutoModelForCausalLM.from_pretrained(name, local_files_only=True, dtype=torch.float32).to(dev).eval()
    ids = tok(bytes(text('test').tolist()).decode(errors='ignore')[:1_200_000], return_tensors='pt').input_ids[0]; A, B, N = 512, 128, 48
    ids = ids[:N * (A + B)].view(N, A + B).to(dev); res = {}
    with torch.no_grad(), heavy('fp4'):
        def run(f):
            tot, err, size = 0., 0., 0.
            for b in ids.split(8):
                c = m(b[:, :A], use_cache=True).past_key_values
                if f:
                    for l in c.layers:
                        for n in ('keys', 'values'):
                            o = getattr(l, n); q = f(o); err += (q - o).pow(2).sum().item(); size += o.pow(2).sum().item(); setattr(l, n, q)
                out = m(b[:, A:-1], past_key_values=c, use_cache=True).logits; tot += F.cross_entropy(out.flatten(0, 1), b[:, A + 1:].flatten()).item() * len(b) / N
            return tot, (err / size) ** .5 if f else 0.
        log(f'{N} texts: the memory of {A} tokens is squeezed, then the model gets one more token and predicts the following {B - 1}')
        log(f'{"format of the memory":40}{"bits for a number":>18}{"error of the numbers":>22}{"loss":>9}')
        base = run(None)[0]; res['full'] = {'loss': base}; log(f'{"32 bits":40}{32:>18}{"":>22}{base:>9.4f}')
        for n, (f, bits) in FORMATS.items(): l, e = run(f); res[n] = {'loss': l, 'err': e, 'bits': bits}; log(f'{n:40}{bits:>18}{100 * e:>21.1f}%{l:>9.4f}')
    log(f'largest size that one scale and one 4-bit number can store: 448 x 6 = {448 * 6:,}. Largest possible number in an entry of 512: {512 ** .5:.1f}')
    log(f'one entry of 512 numbers: {512 // 2} + {512 // 16} = {512 // 2 + 512 // 16} bytes. With V4\'s formats: 448 + 128 + 8 = 584')
    save('v41_part6_fp4', res)

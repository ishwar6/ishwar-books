"""Page 3: fewer bits for each weight. Every weight matrix of Qwen2.5-0.5B is rounded to a grid of 2^bits values, one grid for each block of
64 weights, and the loss on 20 pieces of Wikipedia text is measured. Simple rounding, without the tricks of real tools."""
import glob, math, os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from h3_common import Log, heavy, save


def squeeze(w, bits, block=64):
    f = w.flatten(); pad = (-len(f)) % block; b = torch.cat((f, f.new_zeros(pad))).view(-1, block)
    lo, hi = b.min(1, True).values, b.max(1, True).values; step = ((hi - lo) / (2 ** bits - 1)).clamp(min=1e-12)
    return (((b - lo) / step).round() * step + lo).flatten()[:len(f)].view_as(w)


if __name__ == '__main__':
    import pyarrow.parquet as pq
    log = Log('h3_bits'); rows = []; name = 'Qwen/Qwen2.5-0.5B'; dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    f = sorted(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/datasets--*wikitext/snapshots/*/wikitext-2-raw-v1/test*.parquet')))[0]
    with heavy('h3_bits'), torch.no_grad():
        tok = AutoTokenizer.from_pretrained(name); ids = tok(''.join(pq.read_table(f)['text'].to_pylist()), return_tensors='pt').input_ids[0][:20 * 512].view(20, 512).to(dev)
        log(f'{name}, 20 pieces of 512 tokens'); log(f'{"bits":>5s} {"memory":>9s} {"loss":>7s} {"right next token":>17s}')
        for bits in (16, 8, 4, 3, 2):
            m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(dev).eval(); n = sum(p.numel() for p in m.parameters())
            if bits < 16:
                for q in m.parameters():
                    if q.ndim == 2: q.copy_(squeeze(q, bits))
            L = hit = 0
            for x in ids.split(4):
                lg = m(x).logits[:, :-1]; y = x[:, 1:]
                L += torch.nn.functional.cross_entropy(lg.flatten(0, 1), y.flatten(), reduction='sum').item(); hit += (lg.argmax(-1) == y).sum().item()
            c = ids[:, 1:].numel(); mem = n * (bits + (0 if bits == 16 else 32 / 64)) / 8 / 1e9
            rows.append([bits, mem, L / c, hit / c]); log(f'{bits:5d} {mem:6.2f} GB {L / c:7.3f} {hit / c:17.1%}'); del m
        log('memory is calculated: bits for each weight, plus two 16-bit numbers for each block of 64')
    save('h3_bits', rows)

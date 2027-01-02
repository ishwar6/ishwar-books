"""Part 4: the bytes of the global memory for each token, step by step from V4-Flash to V4.1-Flash, and what sharing costs on our small model.
Sizes of one entry: V4 stores 448 numbers of 8 bits, 64 of 16 bits and 8 bytes of scales. V4.1 stores 512 numbers of 4 bits and 32 scales of 8 bits.
Each entry also has a small key for finding it: 128 numbers of 4 bits and 4 bytes of scales."""
import numpy as np
from common import Log, save
from testlib import config, load

KEY = np.zeros(64, np.uint8).nbytes + 4
E8 = np.zeros(448, np.uint8).nbytes + np.zeros(64, np.float16).nbytes + 8
E4 = np.zeros(256, np.uint8).nbytes + 32


def lists(name):
    """(layers that store, tokens in one entry, has a key)"""
    c = config(name); c = c.get('text_config', c)
    if 'kv_source_layer_ids' in c: return [(l, c['compress_ratios'][l], True) for l in c['kv_source_layer_ids']]
    return [(l, m, m == 4) for l, m in enumerate(c['compress_ratios'][:c['num_hidden_layers']]) if m]


bytes_per_token = lambda ls, e: sum((e + KEY * k) / m for _, m, k in ls)

if __name__ == '__main__':
    log, v4, v41 = Log('v41_part4_share'), lists('V4-Flash'), lists('V4.1-Flash'); c = config('V4.1-Flash')['text_config']
    each = [(l, c['compress_ratios'][l], True) for l in range(2, 40)]
    rows = [('V4-Flash', v4, E8), ('V4.1, if each layer had its own list', each, E4), ('V4.1, as published', v41, E4)]; out = []
    log(f'{"model":36}{"lists":>7}{"entries, 1,000 tokens":>23}{"bytes, entry + key":>20}{"bytes per token":>17}')
    for n, ls, e in rows:
        b = bytes_per_token(ls, e); out.append({'name': n, 'lists': len(ls), 'entries': sum(1000 / m for _, m, _ in ls), 'bytes': b})
        log(f'{n:36}{len(ls):>7}{out[-1]["entries"]:>23,.0f}{e + KEY:>20}{b:>17,.0f}')
    log(f'sharing makes the memory of V4.1 {out[1]["bytes"] / out[2]["bytes"]:.1f} times smaller'); t = load('v41_tiny')
    log(f'our small model, test loss (lower is better): {t["own"]["memories"]} lists {t["own"]["mean"]:.3f}   {t["shared"]["memories"]} lists {t["shared"]["mean"]:.3f}   no list {t["window"]["mean"]:.3f}')
    save('v41_part4_share', out)

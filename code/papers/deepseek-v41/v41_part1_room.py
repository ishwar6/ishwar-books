"""Part 1: what the four numbers of Figure 1(b) mean for one GPU. We rebuild the bytes for each token from the published settings and packed number
formats, and count how many long texts fit into 40 GB of free memory. 40 GB is our choice. Only the global memory is counted, as in the figure."""
import numpy as np
from common import Log, save
from testlib import config

size = lambda *parts: sum(np.zeros(n, t).nbytes for n, t in parts)
B1, B2, B4 = np.uint8, np.uint16, np.float32
V4_ENTRY, KEY = size((448, B1), (64, B2), (8, B1)), size((64, B1), (4, B1))   # one entry of V4, and the small key for finding it
V41_ENTRY = size((256, B1), (32, B1))                                         # V4.1: 512 numbers of 4 bits, and a scale for each 16


def per_token():
    a = config('deepseek-llm-67b-base'); first = 2 * a['num_hidden_layers'] * a['num_key_value_heads'] * (a['hidden_size'] // a['num_attention_heads']) * 2
    v32 = config('V3.2')['num_hidden_layers'] * (size((512, B1), (64, B2), (4, B4)) + size((128, B1), (1, B4)))
    f = config('V4-Flash'); r = f['compress_ratios'][:f['num_hidden_layers']]; v4 = r.count(4) * (V4_ENTRY + KEY) / 4 + r.count(128) * V4_ENTRY / 128
    t = config('V4.1-Flash')['text_config']; share = sum(1 / t['compress_ratios'][l] for l in t['kv_source_layer_ids'])
    return {'V1 (67B)': first, 'V3.2': v32, 'V4-Flash': v4, 'V4.1-Flash': share * (V41_ENTRY + KEY)}, share * (V4_ENTRY + KEY)


if __name__ == '__main__':
    log, M, FREE = Log('v41_part1_room'), 2 ** 20, 40e9
    b, same_format = per_token(); last = None
    log(f'{"model":14}{"bytes per token":>17}{"times smaller":>15}{"one text of 1,048,576 tokens":>31}{"such texts in 40 GB":>22}')
    for k, v in b.items():
        log(f'{k:14}{v:>17,.0f}{"" if last is None else f"{last / v:.1f}":>15}{v * M / 1e9:>28.2f} GB{int(FREE // (v * M)):>22}'); last = v
    log(f'from the first model to the last: {b["V1 (67B)"] / b["V4.1-Flash"]:.0f} times smaller')
    log(f'V4.1 with the number formats of V4: {same_format:,.0f} bytes. So the new plan of lists gives {b["V4-Flash"] / same_format:.2f} times, and smaller numbers give {same_format / b["V4.1-Flash"]:.2f} times')
    log('V1 and V3.2 do not accept a million tokens. Their rows are for comparison')
    save('v41_part1_room', {'bytes': b, 'same_format': same_format})

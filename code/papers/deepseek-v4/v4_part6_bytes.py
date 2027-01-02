"""Part 6: weigh the memory. We build the stored entries of one token as small arrays, in the packed formats that DeepSeek describes, and add
up their bytes over all layers. This is an estimate: a server also needs buffers for unfinished cards, padding and bookkeeping. Settings: config.json of each model. Nothing is taken from the chart in the paper: we compare at the end."""
import json, os
import numpy as np
from common import Log, save

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'deepseek', 'results', 'part6_configs')
cfg = lambda n: json.load(open(os.path.join(D, f'DeepSeek-{n}.json')))
size = lambda *parts: sum(np.zeros(n, t).nbytes for n, t in parts)
FP8, BF16, FP32 = np.uint8, np.uint16, np.float32
CARD = size((448, FP8), (64, BF16), (8, np.uint8))            # V4: one card or one recent token. 7 scales (one for 64 numbers) and 1 empty byte
HEADING = size((64, np.uint8), (4, np.uint8))              # V4: 128 numbers of 4 bits for the scorer, two in one byte, and a scale for each 32
V32 = size((512, FP8), (64, BF16), (4, FP32)) + size((128, FP8), (1, FP32))
GQA8 = size(*[(128, BF16)] * 16)                           # 8 heads, each with a key and a value of 128 numbers


def grow(c):
    """Bytes for each new token once the text is long, without and with the headings of the scorer."""
    r = c['compress_ratios'][:c['num_hidden_layers']]
    return sum(CARD / m for m in r if m), sum((CARD + (HEADING if m == 4 else 0)) / m for m in r if m)


if __name__ == '__main__':
    log, M, res = Log('v4_part6_bytes'), 2 ** 20, {'card': CARD, 'heading': HEADING}
    log(f'one card: {CARD} bytes. In BF16 only: {512 * 2}. One heading for the scorer: {HEADING} bytes')
    v32 = 61 * V32; res['v32'] = v32
    log(f'{"model":10}{"bytes per token":>17}{"at 1,048,576":>15}{"smaller than V3.2":>20}{"share of GQA8":>16}')
    log(f'{"V3.2":10}{v32:>17,.1f}{v32 * M / 1e9:>12.2f} GB')
    for n in ('V4-Pro', 'V4-Flash'):
        c = cfg(n); L = c['num_hidden_layers']; cards, per = grow(c); win = L * 128 * CARD
        total = per * M + win; ratio, gqa = v32 * M / total, total / (L * GQA8 * M)   # at 1,048,576 tokens, with the window, as in Figure 1
        log(f'{n:10}{per:>17,.1f}{total / 1e9:>12.2f} GB{ratio:>18.3f} x{gqa:>15.2%}')
        res[n] = {'per': per, 'cards': cards, 'gb': total / 1e9, 'ratio': ratio, 'gqa': gqa, 'gqa_128': (per * 128 + win) / (L * GQA8 * 128), 'window': win, 'swa': L * CARD / cards}
    log('the last three columns count the window too. V3.2 itself supports 128K (131,072): its 50.40 GB is only for comparison')
    log(f'the window of V4-Pro: {res["V4-Pro"]["window"] / 1e6:.1f} MB, however long the text is')
    log(f'V4-Pro, if all window entries were stored for every token: {61 * CARD:,} bytes, {res["V4-Pro"]["swa"]:.1f} times the cards')
    log('the paper, Figure 1: 9.5 x for V4-Pro and 13.7 x for V4-Flash. Text: about 2% of GQA8, and about 8 times')
    save('v4_part6_bytes', res)

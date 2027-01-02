"""Part 3: reading with half of the model, tried on our small model (v41_tiny.py, version "shared": 8 layers, window 16). A text of 192 bytes is read in two
ways: with all 8 layers, or with the lower 4, and then the upper 4 run only for the last tokens. Then the next byte is predicted. Are the results the same?
First: python v41_tiny.py, which trains the model."""
import torch
from common import Log, save
from v41_tiny import Tiny, L, W, DEV, batch, load, text, rms

N, HALF = 192, L // 2


def read(m, ids, tail):
    """Lower half for all tokens, upper half only for the last `tail` tokens. Returns the scores for the next byte, the memories, the layer steps."""
    pos = torch.arange(ids.shape[1], device=ids.device)
    h, mems = m.run(m.emb(ids), pos, range(HALF))
    src = m.src[HALF]; mems[src] = (rms(m.layers[src].mem(rms(h))), pos)         # Eq. 1: the upper half's memory comes from the lower half's last state
    x, _ = m.run(h[:, -tail:], pos[-tail:], range(HALF, L), mems=mems)
    return m.head(rms(x))[:, -1], mems, ids.shape[1] * HALF + tail * (L - HALF)


if __name__ == '__main__':
    log, m, test = Log('v41_part3_half'), load('shared'), text('test'); res = {}
    ids, _ = batch(test, 64, torch.Generator().manual_seed(7), N)
    with torch.no_grad():
        pos = torch.arange(N, device=ids.device); x, full = m.run(m.emb(ids), pos, range(L)); want = m.head(rms(x))[:, -1]
        log(f'64 texts of {N} bytes. The small model has {L} layers and a window of {W}. One layer step = one token through one layer')
        log(f'{"way to read":44}{"layer steps":>12}{"memory: largest difference":>28}{"next byte: largest difference":>31}')
        log(f'{"all 8 layers for all tokens":44}{N * L:>12,}{"":>28}{"":>31}')
        for name, tail in (('lower 4 for all, upper 4 for the last 64', W * (L - HALF)), ('lower 4 for all, upper 4 for the last 1', 1)):
            got, mems, steps = read(m, ids, tail)
            dm = max((mems[k][0] - full[k][0]).abs().max().item() for k in full); dp = (got.softmax(-1) - want.softmax(-1)).abs().max().item()
            res[tail] = {'steps': steps, 'memory': dm, 'byte': dp, 'same_top': (got.argmax(-1) == want.argmax(-1)).float().mean().item()}
            log(f'{name:44}{steps:>12,}{dm:>28.6f}{dp:>31.6f}')
    log(f'with the last 1 only, the most likely next byte stays the same in {100 * res[1]["same_top"]:.0f}% of the texts')
    save('v41_part3_half', {'full': N * L, **{str(k): v for k, v in res.items()}})

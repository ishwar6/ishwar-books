"""Background page: the RoPE mistake in the first V3.2-Exp demo code, in miniature.
RoPE turns pairs of numbers by an angle that grows with the position. Two layouts choose the pairs in different ways:
    interleaved (the main attention):    (1st, 2nd), (3rd, 4th), ...
    not interleaved (the indexer):       (1st, 33rd), (2nd, 34th), ...      for 64 numbers
We make random questions and keys, and count how often the two layouts pick the same tokens.
Random numbers have no right answer: this shows how much the layout changes the picks, not whether that does harm."""
import torch
from common import Log, save


def turn(x, pos, interleaved):
    """Rotary position embedding. x: (..., d), pos: (...,)"""
    d = x.shape[-1]
    a, b = (x[..., 0::2], x[..., 1::2]) if interleaved else (x[..., :d // 2], x[..., d // 2:])      # the two halves of each pair
    angle = pos[..., None] * 10000 ** (-torch.arange(0, d, 2, dtype=x.dtype) / d)
    a2, b2 = a * angle.cos() - b * angle.sin(), a * angle.sin() + b * angle.cos()
    return torch.stack((a2, b2), -1).flatten(-2) if interleaved else torch.cat((a2, b2), -1)


if __name__ == '__main__':
    log = Log('v32_partb_rope')
    x = torch.tensor([1., 0., 0., 0.], dtype=torch.float64)
    log('the list (1, 0, 0, 0) at position 1')
    for name, flag in (('interleaved', True), ('not interleaved', False)):
        log(f'   {name:16s} ' + ' '.join(f'{v:.2f}' for v in turn(x, torch.tensor(1.), flag).tolist()))
    torch.manual_seed(0)
    n, k, q = 4096, 128, 200
    keys, ask = torch.randn(n, 64, dtype=torch.float64), torch.randn(q, 64, dtype=torch.float64)
    pos, now = torch.arange(n, dtype=torch.float64), torch.full((q,), float(n), dtype=torch.float64)
    picks = {f: (turn(ask, now, f) @ turn(keys, pos, f).T).topk(k, -1).indices for f in (True, False)}
    same = sum(len(set(a.tolist()) & set(b.tolist())) for a, b in zip(picks[True], picks[False])) / (q * k)
    log(f'top {k} of {n:,} tokens, {q} questions: the two layouts agree on {same:.1%} of the picks (two blind choices: {k / n:.1%})')
    save('v32_partb_rope', {'same': same, 'luck': k / n})

"""Part 5: bounded replay, tried on our small model (v41_tiny.py, "shared": 8 layers, window 16). The global memories of an old text of 160 bytes are saved,
the windows are lost. 32 new bytes arrive, then the model continues for 32 more bytes. Before that, r old bytes pass through the lower half again, and the last r
bytes of the prompt pass through the upper half. How much worse does the model predict the 32 bytes, compared with a model that lost nothing?"""
import torch, torch.nn.functional as F
from common import Log, save
from v41_tiny import L, W, batch, load, text, rms

P, NEW, NEXT, HALF = 160, 32, 32, L // 2
S, END = P + NEW, P + NEW + NEXT


def replay(m, ids, r, full):
    """ids: END bytes. r: how many bytes are replayed (at least 1 in the upper half, because the last byte of the prompt must be answered)."""
    pos = torch.arange(END, device=ids.device); emb = m.emb(ids); lo, up = P - r, S - max(r, 1)
    keep = {k: (e[:, :P], p[:P]) for k, (e, p) in full.items()}                       # saved entries of the old text: used, never written again
    h, mems = m.run(emb[:, lo:], pos[lo:], range(HALF), keep=keep)
    src = m.src[HALF]; e = rms(m.layers[src].mem(rms(h[:, P - lo:]))); mems[src] = (torch.cat((keep[src][0], e), 1), pos)
    x, _ = m.run(h[:, up - lo:], pos[up:], range(HALF, L), mems=mems)
    return m.head(rms(x))[:, S - 1 - up:END - 1 - up]


if __name__ == '__main__':
    log, m, test = Log('v41_part5_replay'), load('shared'), text('test'); g = torch.Generator().manual_seed(3); R = [0, 2, 4, 8, 16, 32, 64]
    loss = {r: 0. for r in R}; far = {r: 0. for r in R}; same = {r: 0. for r in R}; exact = 0.; ROUNDS = 32
    with torch.no_grad():
        for _ in range(ROUNDS):
            ids, y = batch(test, 64, g, END); pos = torch.arange(END, device=ids.device)
            x, full = m.run(m.emb(ids), pos, range(L)); want = m.head(rms(x))[:, S - 1:END - 1]; t = ids[:, S:END]
            exact += F.cross_entropy(want.flatten(0, 1), t.flatten()).item() / ROUNDS
            for r in R:
                got = replay(m, ids, r, full); loss[r] += F.cross_entropy(got.flatten(0, 1), t.flatten()).item() / ROUNDS
                far[r] = max(far[r], (got.softmax(-1) - want.softmax(-1)).abs().max().item()); same[r] += (got.argmax(-1) == want.argmax(-1)).float().mean().item() / ROUNDS
    log(f'{ROUNDS * 64:,} texts. Loss on the next {NEXT} bytes, in nats per byte. With nothing lost: {exact:.4f}')
    log(f'{"replayed bytes":>15}{"loss":>9}{"worse by":>10}{"same first choice":>19}{"largest change of a probability":>33}')
    for r in R: log(f'{r:>15}{loss[r]:>9.4f}{loss[r] - exact:>10.4f}{100 * same[r]:>18.1f}%{far[r]:>33.6f}' + ('   <- one window' if r == W else '   <- window x 4 layers' if r == 64 else ''))
    save('v41_part5_replay', {'exact': exact, 'R': R, 'loss': [loss[r] for r in R], 'same': [same[r] for r in R], 'far': [far[r] for r in R]})

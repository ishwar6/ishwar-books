"""Part 10: three counts for the engine room. (1) Who waits for whom in the picture-and-text training, with and without overlap (our example times).
(2) Bytes of picture files for each token: 400 real pictures of this website, counted with the rule of Part 2. (3) The same pictures shared out to 8 machines."""
import glob, heapq, math, os
from PIL import Image
from testlib import load
from common import Log, save

IMG = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', '..', 'public', 'img'))
T = {'pictures forward': 30, 'text forward': 20, 'text backward': 22, 'pictures backward': 33}; SEND = 12


def tokens(w, h):
    """tokens of one picture: 42 x 42 points each, at most about 1344 x 1344 points"""
    k = min(1, math.sqrt(1344 ** 2 / (w * h))); return max(1, round(w * k / 42)) * max(1, round(h * k / 42))


def share(sizes, n):
    even = [sum(sizes[i * len(sizes) // n:(i + 1) * len(sizes) // n]) for i in range(n)]; heap = [(0, i) for i in range(n)]
    for s in sorted(sizes, reverse=True): a, i = heapq.heappop(heap); heapq.heappush(heap, (a + s, i))
    return even, sorted(a for a, _ in heap)


if __name__ == '__main__':
    log = Log('v41_part10_load'); v, t, tb, vb = T.values()
    plain, over = [[v], [t], [SEND], [SEND], [tb], [vb]], [[v], [t, SEND], [tb, SEND], [vb]]; s1, s2 = (sum(max(g) for g in p) for p in (plain, over))
    log(f'one training step, example times: in a row {s1} units, with overlap {s2} units')
    files = sorted(glob.glob(os.path.join(IMG, 'papers', 'deepseek-v4', '*.png')) + glob.glob(os.path.join(IMG, 'deepseek', '**', '*.png'), recursive=True))[:400]
    size, tok = [os.path.getsize(f) for f in files], [tokens(*Image.open(f).size) for f in files]; rho = sum(size) / sum(tok)
    log(f'{len(files)} pictures: {sum(size) / 1e6:.0f} MB, {sum(tok):,} tokens, so {rho:.0f} bytes for each token. Our text of Part 8: {3_000_000 / load('v41_part8_table')['tokens']:.1f}')
    c = 6 * 16e9; io, gpu = 1e9, 1e15   # 6 calculations for each of 16 billion working weights (2 forward, 4 backward)
    log(f'loading rule, example machine: {rho / io * 1e6:.2f} microseconds to load a token, {c / gpu * 1e6:.0f} to train on it. A model with 1,000 times less work: {c / gpu * 1e3:.3f}')
    e, g = share(size, 8); log(f'8 machines, largest load against the average: in order {max(e) / (sum(e) / 8):.2f} times, shared out with a plan {max(g) / (sum(g) / 8):.3f} times')
    save('v41_part10_load', {'row': s1, 'overlap': s2, 'n': len(files), 'mb': sum(size) / 1e6, 'tokens': sum(tok), 'rho': rho, 'load_us': rho / io * 1e6, 'train_us': c / gpu * 1e6, 'small_us': c / gpu * 1e3, 'order': [x / (sum(e) / 8) for x in e], 'plan': [x / (sum(g) / 8) for x in g]})

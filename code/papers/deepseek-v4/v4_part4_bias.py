"""Part 4: the position biases in the real V4-Flash. From the second card on, each card is made from 8 tokens: the 4 of the block before
and the 4 of its own block. (The first card has no block before it.) We download only the biases B of the 21 CSA layers (about 16 KB each) and turn them into weights, as if the text said nothing (Z = 0)."""
import json, os, struct, urllib.request
import numpy as np
from common import Log, save
from v4_part2_hash import BASE, CACHE, part

DT = {'F32': np.float32, 'F16': np.float16}


def fetch():
    path = os.path.join(CACHE, 'ape.npz')
    if not os.path.exists(path):
        where = json.load(urllib.request.urlopen(BASE + 'model.safetensors.index.json'))['weight_map']
        cfg = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'deepseek', 'results', 'part6_configs', 'DeepSeek-V4-Flash.json')))
        out, heads = {}, {}
        for l, m in enumerate(cfg['compress_ratios'][:43]):
            for k in (['compressor.ape', 'indexer.compressor.ape'] if m == 4 else ['compressor.ape'] if m else []):
                key = f'layers.{l}.attn.{k}'; f = where[key]
                if f not in heads:
                    n = struct.unpack('<Q', part(f, 0, 7))[0]; heads[f] = (n, json.loads(part(f, 8, 7 + n)))
                n, h = heads[f]; a, b = h[key]['data_offsets']
                raw = part(f, 8 + n + a, 7 + n + b)
                if h[key]['dtype'] == 'BF16':
                    x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
                else:
                    x = np.frombuffer(raw, DT[h[key]['dtype']])
                out[key] = x.reshape(h[key]['shape']).astype(np.float32)
        np.savez_compressed(path, **out)
    return dict(np.load(path))


def weights(B):
    """B is 4 x 2c: first half for the next card, second half for the own card. Returns 8 x c weights, oldest token first."""
    c = B.shape[1] // 2; Z = np.concatenate([B[:, :c], B[:, c:]]); e = np.exp(Z - Z.max(0)); return e / e.sum(0)


if __name__ == '__main__':
    A, log = fetch(), Log('v4_part4_bias')
    csa = {int(k.split('.')[1]): weights(v) for k, v in A.items() if v.shape[0] == 4 and 'indexer' not in k}
    log(f'V4-Flash: position biases of {len(csa)} CSA layers, {next(iter(csa.values())).shape[1]} numbers on each card')
    log('average weight of each of the 8 tokens, if the text itself said nothing (equal: 12.5%)')
    mean = np.mean([w.mean(1) for w in csa.values()], 0)
    log('  block before: ' + ' '.join(f'{x:6.1%}' for x in mean[:4]) + '   own block: ' + ' '.join(f'{x:6.1%}' for x in mean[4:]))
    top = np.mean([w.max(0) for w in csa.values()]); big = np.mean([(w.argmax(0)[:, None] == np.arange(8)).mean(0) for w in csa.values()], 0)
    log(f'the strongest of the 8 tokens gets {top:.1%} of the weight for one number, on average')
    every = np.stack(list(csa.values())); lo, hi = np.percentile(every, [5, 95])
    log(f'single shares: 9 of 10 lie between {lo:.1%} and {hi:.1%}, the smallest is {every.min():.1%}, the largest {every.max():.1%}')
    log('how often each token is the strongest: ' + ' '.join(f'{x:5.1%}' for x in big))
    save('v4_part4_bias', {'mean': mean.tolist(), 'top': float(top), 'big': big.tolist(), 'layers': len(csa), 'low': float(every.min()), 'high': float(every.max()), 'p5': float(lo), 'p95': float(hi), 'one': csa[sorted(csa)[10]][:, :24].tolist(), 'one_layer': sorted(csa)[10]})

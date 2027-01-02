"""Part 8: a lookup table for short phrases, as in Engram, filled with real text. We cut 3 million bytes of Wikipedia into DeepSeek's tokens, take every phrase
of 3 tokens, and give it a row number by multiplying, mixing and dividing. Small tables here: 100,003 rows and the next primes. How often do two phrases collide?"""
import glob, os
import numpy as np
from tokenizers import Tokenizer
from common import Log, save
from testlib import config
from v41_tiny import text

TOK = Tokenizer.from_file(glob.glob(os.path.expanduser('~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1214/snapshots/*/tokenizer.json'))[0])


def primes(start, k):
    out, n = [], start
    while len(out) < k:
        if all(n % q for q in range(2, int(n ** .5) + 1)): out.append(n)
        n += 1
    return out


def rows(phrases, mult, prime):
    """phrases: (n, 3) token numbers. One row number for each phrase."""
    h = np.zeros(len(phrases), np.uint64)
    for c in range(phrases.shape[1]): h = np.bitwise_xor(h, phrases[:, c].astype(np.uint64) * mult[c])
    return h % np.uint64(prime)


if __name__ == '__main__':
    log = Log('v41_part8_table'); c = config('V4.1-Flash')['text_config']; r = c['engram_num_embeddings']; heads, dim = c['engram_n_heads'], c['engram_head_dim']
    log(f'V4.1: {len(r)} modules, {heads} tables for each of 3 phrase lengths, {sum(r):,} rows of {dim} numbers = {sum(r) * dim:,} weights')
    log(f'rows in one table, on average: {sum(r) / 48:,.0f}. Read for one token: 2 x 3 x {heads} = {2 * 3 * heads} rows, {2 * 3 * heads * dim:,} numbers of 8 bits')
    ids = np.array(TOK.encode(bytes(text('train')[:3_000_000].tolist()).decode(errors='ignore')).ids); ph = np.lib.stride_tricks.sliding_window_view(ids, 3); u, n = np.unique(ph, axis=0, return_counts=True)
    log(f'our text: {len(ids):,} tokens, {len(u):,} different phrases of 3 tokens, {100 * (n == 1).mean():.0f}% of them occur once')
    g = np.random.default_rng(0); P = primes(100_003, 8); H = [rows(u, g.integers(1, 2 ** 62, 3, dtype=np.uint64) | np.uint64(1), q) for q in P]; out = {}
    log(f'{"tables":>7}{"phrases that share ALL their rows with another phrase":>56}')
    for k in (1, 2, 3, 4, 8):
        _, inv, cnt = np.unique(np.stack(H[:k], 1), axis=0, return_inverse=True, return_counts=True); s = (cnt[inv.ravel()] > 1).mean(); out[k] = float(s); log(f'{k:>7}{100 * s:>55.3f}%')
    save('v41_part8_table', {'tokens': len(ids), 'phrases': len(u), 'once': float((n == 1).mean()), 'share': out, 'rows': sum(r), 'primes': P})

"""Page 2, byte-pair encoding twice: the toy words of Sennrich, Haddow and Birch (2016), then 1,000 merges on real Wikipedia text.
Then the same sentence in four languages with two real tokenizers: GPT-2 (2019) and Qwen3 (2025)."""
import re
from collections import Counter
from h7_common import Log, save, timer, wikitext


def pairs(vocab):
    c = Counter()
    for w, f in vocab.items():
        for a, b in zip(w, w[1:]):
            c[a, b] += f
    return c


def merge(w, p):
    out, i = [], 0
    while i < len(w):
        if i + 1 < len(w) and (w[i], w[i + 1]) == p:
            out.append(w[i] + w[i + 1]); i += 2
        else:
            out.append(w[i]); i += 1
    return tuple(out)


def learn(vocab, n, say=None):
    merges = []
    for _ in range(n):
        c = pairs(vocab)
        best = max(c, key=c.get)                       # ties: the first pair counted wins, as in the paper
        if say: say(best, c[best])
        vocab = {merge(w, best): f for w, f in vocab.items()} if say else {(merge(w, best) if best[0] in w else w): f for w, f in vocab.items()}
        merges.append(best)
    return merges, vocab


def encode(word, merges):
    w = tuple(word) + ('</w>',)
    for p in merges:
        w = merge(w, p)
    return w


SAY = {'English': 'The cat is sleeping under the table.', 'German': 'Die Katze schläft unter dem Tisch.',
       'Hindi': 'बिल्ली मेज़ के नीचे सो रही है।', 'Tamil': 'பூனை மேசையின் கீழ் தூங்குகிறது.'}

if __name__ == '__main__':
    log, out, t = Log('h7_tokens'), {}, timer()
    log('-- the toy of 2016: low x5, lower x2, newest x6, widest x3')
    toy = {tuple(w) + ('</w>',): f for w, f in (('low', 5), ('lower', 2), ('newest', 6), ('widest', 3))}
    steps = []
    m, _ = learn(toy, 10, lambda p, c: (steps.append([*p, c]), log(f'merge {len(steps):2d}: {p[0]} + {p[1]}  (seen {c} times)')))
    log('a new word, "lowest" ->', ' | '.join(encode('lowest', m)))
    out |= dict(steps=steps, lowest=encode('lowest', m))
    log('-- 1,000 merges on 2 million characters of Wikipedia')
    words = Counter(re.findall(r'[a-z]+', wikitext('train', 2_000_000).lower()))
    m, v = learn({tuple(w) + ('</w>',): f for w, f in words.items()}, 1000)
    chars, n = sum(len(w) * f for w, f in words.items()), sum(words.values())
    toks = sum(len(w) * f for w, f in v.items())
    log(f'{n:,} words, {chars:,} letters -> {toks:,} tokens: {chars / toks:.2f} letters in each token')
    log('first merges:', ', '.join(a + b for a, b in m[:8])); log('last merges: ', ', '.join(a + b for a, b in m[-5:]))
    for w in ('machine', 'unhappiness'):
        log(f'{w} ->', ' | '.join(encode(w, m))); out[w] = encode(w, m)
    out |= dict(words=n, chars=chars, toks=toks, per=chars / toks, first=[a + b for a, b in m[:8]])
    log('-- one sentence, four languages: number of tokens')
    from transformers import AutoTokenizer
    a, b = AutoTokenizer.from_pretrained('openai-community/gpt2'), AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B')
    log(f'              GPT-2 ({len(a):,})   Qwen3 ({len(b):,})'); out['langs'] = {}
    for k, s in SAY.items():
        x, y = len(a(s).input_ids), len(b(s).input_ids)
        log(f'{k:10s}  {x:8d}  {y:15d}'); out['langs'][k] = [x, y]
    out['sizes'] = [len(a), len(b)]
    log(f'({t():.0f} seconds)'); save('h7_tokens', out)

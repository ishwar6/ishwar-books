"""Page 1, Shannon's question of 1951 asked again: how many bits does one more letter of English cost?
Counting machines: the next letter is predicted from the 0 to 6 letters before it, with counts from Wikipedia text.
The shares of a longer context are mixed with those of the shorter one (Witten-Bell smoothing), so no letter has the chance 0.
GPT-2 (2019, 124 million weights) reads the same test text, turned into the same 27 signs."""
import math
from collections import Counter, defaultdict
from h7_common import Log, heavy, letters, save, timer, wikitext

TRAIN, TEST = 12_000_000, 60_000


def count(s, n):
    """context of n letters -> how often each next letter followed it"""
    c = defaultdict(Counter)
    for i in range(n, len(s)):
        c[s[i - n:i]][s[i]] += 1
    return c


def prob(tables, ctx, ch, n):
    p = 1 / 27
    for k in range(n + 1):
        c = tables[k].get(ctx[len(ctx) - k:] if k else '')
        if c:
            total, kinds = c.total(), len(c)
            p = (c[ch] + kinds * p) / (total + kinds)
    return p


if __name__ == '__main__':
    log, out, t = Log('h7_letters'), {}, timer()
    with heavy('h7_letters'):
        t = timer()          # the wait for the lock does not count
        train, test = letters(wikitext('train', TRAIN)), letters(wikitext('test', 200_000))[:TEST]
        log(f'counted {len(train):,} letters and spaces of Wikipedia text; tested on {len(test):,} others')
        log('letters seen before   bits for each letter   like a fair choice between')
        log(f'   no counts at all          {math.log2(27):.2f}                 27.0 signs')
        tables = [count(train, n) for n in range(7)]
        out['count'] = []
        for n in range(7):
            bits = sum(-math.log2(prob(tables, test[max(0, i - n):i], test[i], n)) for i in range(6, len(test))) / (len(test) - 6)
            log(f'          {n}                  {bits:.2f}                 {2 ** bits:4.1f} signs')
            out['count'].append(bits)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        name = 'openai-community/gpt2'
        tok, m = AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name).eval()
        ids = tok(test, return_tensors='pt', verbose=False).input_ids[0]
        nats, n_chars = 0.0, 0
        with torch.no_grad():
            for a in range(0, len(ids) - 1, 512):     # windows of 1,024 tokens; only the second half is scored, so each token has context
                lo = max(0, a - 511); w = ids[lo:a + 513][None]
                lp = m(w).logits[0, :-1].log_softmax(-1)
                tgt = w[0, 1:]; keep = len(ids[a:a + 513]) - 1
                nats -= lp[range(len(tgt)), tgt][-keep:].sum().item()
        n_chars = len(test) - len(tok.decode(ids[:1]))
        g = nats / math.log(2) / n_chars
        log(f'GPT-2, up to 1,023 tokens    {g:.2f}                 {2 ** g:4.1f} signs')
        out |= dict(gpt2=g, letters=len(test), train=len(train), tokens=len(ids))
    log('Shannon, 1951: a person who knew 100 letters: between 0.6 and 1.3 bits')
    log(f'({t():.0f} seconds)')
    save('h7_letters', out)

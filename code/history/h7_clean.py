"""Page 2, two steps that clean a web crawl.
1. MinHash on 3,000 pairs of texts with a known overlap: 112 hashes in 14 buckets of 8, the setting of FineWeb (2024).
2. The real quality classifier of FineWeb-Edu on six short texts that we wrote. It gives a score for educational value, 0 to 5."""
import random, zlib
from h7_common import Log, heavy, save, timer

P = (1 << 61) - 1


def signature(shingles, keys):
    h = [zlib.crc32(s.encode()) for s in shingles]
    return [min((a * x + b) % P for x in h) for a, b in keys]


def flagged(s1, s2, rows=8):
    return any(s1[i:i + rows] == s2[i:i + rows] for i in range(0, len(s1), rows))


TEXTS = {
    'a lesson': 'Photosynthesis is the process by which green plants make sugar. They take in carbon dioxide from the air and water from the soil. Light gives the energy. For example, a leaf in the sun makes more sugar than a leaf in the shade, because more light reaches it.',
    'a maths example': 'To find the area of a triangle, multiply the base by the height and divide by two. A triangle with a base of 6 cm and a height of 4 cm has an area of 6 times 4 divided by 2, which is 12 square centimetres.',
    'a news item': 'The city council met on Tuesday evening to discuss the new bus lanes. Several residents said that parking had become harder. The mayor promised a second meeting in March before any final decision.',
    'a diary': 'Woke up late again today. Had coffee with Sam and we talked for hours about nothing really. I think I will paint the kitchen yellow. Or maybe not. Anyway it rained all afternoon.',
    'a shop page': 'Buy now! Best price on running shoes, free delivery, 30 days return. Add to basket. Customers also bought: socks, water bottle, sports bag. Sign up for our newsletter and save 10 percent.',
    'a menu bar': 'Home | About us | Products | Contact | Login | Register | Cookie settings | Privacy policy | Terms of use | Share on social media | Next page | Previous page | Back to top'}

if __name__ == '__main__':
    log, out, t, r = Log('h7_clean'), {'pairs': []}, timer(), random.Random(0)
    keys = [(r.randrange(1, P), r.randrange(P)) for _ in range(112)]
    log('-- MinHash: 14 buckets of 8 hashes, 500 pairs for each overlap')
    log('true overlap J   flagged as copies   formula 1-(1-J^8)^14')
    for J in (0.5, 0.6, 0.7, 0.75, 0.8, 0.9):
        union, hit = 60, 0
        both = round(J * union)
        for k in range(500):
            w = [f'{J}-{k}-{i}' for i in range(union)]; only = (union - both) // 2
            A, B = w[:both + only], w[:both] + w[both + only:]
            hit += flagged(signature(A, keys), signature(B, keys))
        true = both / union; f = 1 - (1 - true ** 8) ** 14
        log(f'     {true:.2f}             {hit / 500:6.1%}              {f:6.1%}'); out['pairs'].append([true, hit / 500, f])
    with heavy('h7_clean'):
        t = timer()          # the wait for the lock does not count
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        name = 'HuggingFaceFW/fineweb-edu-classifier'
        tok, m = AutoTokenizer.from_pretrained(name), AutoModelForSequenceClassification.from_pretrained(name).eval()
        log('-- FineWeb-Edu classifier: pages with a score of 3 or more were kept'); out['edu'] = {}
        with torch.no_grad():
            for k, s in TEXTS.items():
                v = m(**tok(s, return_tensors='pt', truncation=True)).logits.item()
                log(f'{k:16s} {v:5.2f}   {"keep" if round(v) >= 3 else "drop"}'); out['edu'][k] = v
    log(f'({t():.0f} seconds)'); save('h7_clean', out)

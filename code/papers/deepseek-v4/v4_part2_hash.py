"""Part 2: the real expert tables of V4-Flash. In its first three layers, a token's number alone decides its 6 experts.
We download only these three tables (about 19 MB) and the tokenizer from DeepSeek's repository, and send real text through them."""
import json, os, struct, urllib.request
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer
from common import Log, save

BASE = 'https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/resolve/main/'
CACHE = os.path.expanduser('~/.cache/deepseek-v4-tables'); os.makedirs(CACHE, exist_ok=True)


def part(name, a, b):
    req = urllib.request.Request(BASE + name, headers={'Range': f'bytes={a}-{b}', 'User-Agent': 'Mozilla/5.0'})
    return urllib.request.urlopen(req).read()


def tables():
    path = os.path.join(CACHE, 'tid2eid.npy')
    if not os.path.exists(path):
        where, out = json.load(urllib.request.urlopen(BASE + 'model.safetensors.index.json'))['weight_map'], []
        for layer in range(3):
            key = f'layers.{layer}.ffn.gate.tid2eid'; name = where[key]
            n = struct.unpack('<Q', part(name, 0, 7))[0]
            info = json.loads(part(name, 8, 7 + n))[key]; a, b = info['data_offsets']
            out.append(np.frombuffer(part(name, 8 + n + a, 7 + n + b), np.int64).reshape(info['shape']))
        np.save(path, np.stack(out))
    return np.load(path)


if __name__ == '__main__':
    tok_path = os.path.join(CACHE, 'tokenizer.json')
    if not os.path.exists(tok_path):
        urllib.request.urlretrieve(BASE + 'tokenizer.json', tok_path)
    T, tok, log = tables(), Tokenizer.from_file(tok_path), Log('v4_part2_hash')
    log(f'table of one layer: {T.shape[1]:,} tokens, {T.shape[2]} experts for each')
    res_words = {}
    for w in (' key', 'key', ' teapot'):                               # a word can be several tokens, and each token has its own experts
        ids = tok.encode(w, add_special_tokens=False).ids
        log(f'{w!r} is {len(ids)} token{"s" if len(ids) > 1 else ""}')
        res_words[w] = [[i, tok.decode([i]), [sorted(T[l][i].tolist()) for l in range(3)]] for i in ids]
        for i, t, e in res_words[w]:
            log(f'  {t!r:7} number {i:>5}: ' + ', '.join(f'layer {l}: {e[l]}' for l in range(2)))
    text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'])
    ids = np.array(tok.encode(text, add_special_tokens=False).ids)
    words = sum(any(c.isalnum() for c in w) for w in text.split())     # the commas and full stops stand alone in this file
    log(f'Wikipedia text: {words:,} words, {len(ids):,} tokens, so a million tokens is about {1e6 * words / len(ids):,.0f} words')
    res = {'examples': res_words, 'words': words, 'tokens': len(ids), 'distinct': bool(all(len(set(r)) == 6 for r in T[0][:20000].tolist()))}
    log('each token visits 6 chosen experts. Share of all visits, busiest and idlest of 256 experts (equal: 0.39%)')
    for name, rows in (('every token once', np.arange(T.shape[1])), ('the real text', ids)):
        res[name] = []
        for l in range(3):
            c = np.bincount(T[l][rows].ravel(), minlength=256) / (6 * len(rows))
            log(f'  {name:18} layer {l}: {c.max():.2%} and {c.min():.2%}'); res[name].append([c.max(), c.min()])
    n = np.bincount(ids, minlength=T.shape[1]); top = n.argsort()[::-1][:3]
    log('the most common tokens: ' + ', '.join(f'{tok.decode([int(i)])!r} {n[i] / len(ids):.1%}' for i in top))
    res['top'] = [[tok.decode([int(i)]), n[i] / len(ids)] for i in top]
    c = np.bincount(T[0][ids].ravel(), minlength=256)
    res['load'] = (c / (6 * len(ids))).tolist()
    b = int(c.argmax()); own = np.where((T[0] == b).any(1), n, 0); best = own.argsort()[::-1][:2]      # which tokens fill the busiest expert?
    log(f'layer 0: {6 * len(ids):,} visits. Expert {b}: {c[b]:,}, with ' + ', '.join(f'{own[i]:,} from {tok.decode([int(i)])!r}' for i in best) + f'. The idlest: {c.min():,}')
    res['busiest'] = {'expert': b, 'visits': int(c[b]), 'all': 6 * len(ids), 'least': int(c.min()), 'from': [[tok.decode([int(i)]), int(own[i])] for i in best]}
    save('v4_part2_hash', res)

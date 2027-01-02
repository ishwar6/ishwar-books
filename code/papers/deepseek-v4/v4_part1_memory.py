"""Part 1: watch the working memory of a small real model grow with the text. We feed Qwen2.5-0.5B longer and longer pieces of
Wikipedia, count the bytes of its KV cache, and time one more token. Then we draw the straight line on to a million tokens."""
import time
import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save

NAME, SIZES = 'Qwen/Qwen2.5-0.5B', (1024, 2048, 4096, 8192, 16384)
log = Log('v4_part1_memory')

with heavy('v4 part1 memory'), torch.no_grad():
    dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float16).to(dev).eval()
    text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'])
    ids = tok(text, return_tensors='pt').input_ids[:, :max(SIZES) + 64].to(dev)
    log(f'{NAME}: what does it remember?')
    log(f'{"tokens read":>12}{"memory":>12}{"bytes per token":>18}{"one more token":>17}')
    rows = []
    for n in SIZES:
        cache = model.model(ids[:, :n], use_cache=True).past_key_values
        size = sum(l.keys.numel() * l.keys.element_size() + l.values.numel() * l.values.element_size() for l in cache.layers)
        t = []
        for i in range(24):                                   # each step adds one token, which changes the length very little
            t0 = time.perf_counter()
            model.model(ids[:, n + i:n + i + 1], past_key_values=cache, use_cache=True).last_hidden_state.sum().item()
            t.append(time.perf_counter() - t0)
        ms = 1000 * sorted(t[4:])[len(t[4:]) // 2]
        rows.append([n, size, size / n, ms])
        log(f'{n:>12,}{size / 1e6:>9.1f} MB{size / n:>18,.0f}{ms:>14.1f} ms')
        del cache
    per = rows[0][2]
    log(f'drawn on to 1,048,576 tokens: {per * 2 ** 20 / 1e9:.1f} GB. The weights of the model take {sum(p.numel() for p in model.parameters()) * 2 / 1e9:.1f} GB.')
    save('v4_part1_memory', {'rows': rows, 'weights': sum(p.numel() for p in model.parameters()) * 2})

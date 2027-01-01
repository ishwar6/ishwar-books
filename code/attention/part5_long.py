"""What a real model does when its rotation is stretched, and far beyond its trained length. Qwen2.5-0.5B, trained up to 32,768 tokens.
Page: attention-longer-than-trained.
    python part5_long.py tables      # the speeds of each method, by hand and for the configs of real models
    python part5_long.py squeeze     # the cost of stretching on short text
    python part5_long.py far none    # read 65,536 tokens: none, pi or yarn (about 2 minutes each)
    python part5_long.py middle      # lost in the middle, Qwen2.5-1.5B-Instruct
Results: results/part5_long.json"""
import json, math, random, sys, time
from pathlib import Path
import torch
OUT = Path(__file__).parent / 'results/part5_long.json'
L = 32768


def save(key, value):
    r = json.loads(OUT.read_text()) if OUT.exists() else {}
    r[key] = value; OUT.write_text(json.dumps(r, indent=1))


def speeds(d, base): return base ** (-torch.arange(0, d, 2).double() / d)


def ntk(d, base, s): return speeds(d, base * s ** (d / (d - 2)))


def parts(d, base, s, L, slow=1.0, fast=32.0):
    """YaRN, equations 11 and 13 of the paper: the ramp works on the number of turns inside the trained length."""
    th = speeds(d, base); turns = L * th / (2 * math.pi)
    g = ((turns - slow) / (fast - slow)).clamp(0, 1)
    return (1 - g) * th / s + g * th


def parts_library(d, base, s, L, slow=1.0, fast=32.0, whole=True):
    """YaRN as its code and most libraries compute it: the ramp is straight in the index of the pair. whole: round its two ends (gpt-oss does not)."""
    at = lambda turns: d * math.log(L / (turns * 2 * math.pi)) / (2 * math.log(base))
    lo, hi = at(fast), at(slow)
    if whole: lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, d - 1)
    g = 1 - ((torch.arange(d // 2).double() - lo) / (hi - lo)).clamp(0, 1)
    th = speeds(d, base)
    return (1 - g) * th / s + g * th, lo, hi


def llama3(d, base, s, L, slow=1.0, fast=4.0):
    th = speeds(d, base); turns = L * th / (2 * math.pi)
    g = ((turns - slow) / (fast - slow)).clamp(0, 1)
    return (1 - g) * th / s + g * th


def temperature(s): return 0.1 * math.log(s) + 1


def tables():
    R = {}
    print('1. a small case: d = 8, base 10,000, trained on 256 places, stretched 4 times')
    d, b, s, l = 8, 1e4, 4, 256
    th = speeds(d, b)
    for name, t in (('as trained', th), ('PI', th / s), ('NTK-aware', ntk(d, b, s)), ('by parts', parts(d, b, s, l))):
        print(f'   {name:11}', [f'{v:.5f}' for v in t.tolist()], ' slower by', [round(v, 2) for v in (th / t).tolist()]); R[name] = dict(speed=t.tolist(), slower=(th / t).tolist())
    print('   turns inside 256 places', [round(v, 2) for v in (l * th / 2 / math.pi).tolist()], ' new base', round(b * s ** (d / (d - 2)), 1))
    R['turns'] = (l * th / 2 / math.pi).tolist(); R['new_base'] = b * s ** (d / (d - 2))
    print('2. real settings')
    R['models'] = {}
    for name, d, b, s, l, f in (('Llama 3.1 8B', 128, 5e5, 8, 8192, 'llama3'), ('DeepSeek-V3', 64, 1e4, 40, 4096, 'yarn'), ('Qwen2.5 (long setting)', 128, 1e6, 4, 32768, 'yarn'),
                             ('gpt-oss', 64, 150000, 32, 4096, 'yarn'), ('DeepSeek-V4-Flash, compressed layers', 64, 1.6e5, 16, 65536, 'yarn'), ('Kimi K2', 64, 5e4, 32, 4096, 'yarn')):
        th = speeds(d, b)
        new = llama3(d, b, s, l) if f == 'llama3' else parts_library(d, b, s, l, fast=1.0 if 'Kimi' in name else 32.0, whole='oss' not in name)[0]
        slow = (th / new); n = d // 2
        free, full = (slow < 1.0001).sum().item(), (slow > s * 0.9999).sum().item()
        R['models'][name] = dict(pairs=n, untouched=free, between=n - free - full, fully=full, factor=s, slower=slow.tolist(), temperature=temperature(s) if f == 'yarn' else None)
        print(f'   {name:24} {n} pairs, x{s}: {free} untouched, {n - free - full} between, {full} fully slowed' + (f'; 0.1 ln s + 1 = {temperature(s):.3f}, squared {temperature(s) ** 2:.3f}' if f == 'yarn' else ''))
    from transformers import AutoConfig
    from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS
    from transformers import LlamaConfig
    c = LlamaConfig(hidden_size=4096, num_attention_heads=32, max_position_embeddings=131072, rope_parameters=dict(rope_type='llama3', rope_theta=5e5, factor=8.0, low_freq_factor=1.0, high_freq_factor=4.0, original_max_position_embeddings=8192))
    e1 = (ROPE_INIT_FUNCTIONS['llama3'](c, 'cpu')[0].double() / llama3(128, 5e5, 8, 8192) - 1).abs().max().item()
    c = LlamaConfig(hidden_size=64 * 64, num_attention_heads=64, max_position_embeddings=163840, rope_parameters=dict(rope_type='yarn', rope_theta=1e4, factor=40.0, beta_fast=32, beta_slow=1, original_max_position_embeddings=4096))
    e2 = (ROPE_INIT_FUNCTIONS['yarn'](c, 'cpu')[0].double() / parts_library(64, 1e4, 40, 4096)[0] - 1).abs().max().item()
    print(f'   ours against the transformers library: Llama 3.1 {e1:.1e}, YaRN {e2:.1e} (relative)'); R['library'] = [e1, e2]
    c = LlamaConfig(hidden_size=64 * 64, num_attention_heads=64, max_position_embeddings=131072, rope_parameters=dict(rope_type='yarn', rope_theta=150000.0, factor=32.0, beta_fast=32, beta_slow=1, truncate=False, original_max_position_embeddings=4096))
    e3 = (ROPE_INIT_FUNCTIONS['yarn'](c, 'cpu')[0].double() / parts_library(64, 150000, 32, 4096, whole=False)[0] - 1).abs().max().item()
    print(f'   gpt-oss, ends not rounded: {e3:.1e}'); R['library'].append(e3)
    small = parts_library(8, 1e4, 4, 256)[0]
    print('   the small case with the ramp of the code: slower by', [round(v, 2) for v in (speeds(8, 1e4) / small).tolist()]); R['small_case_code'] = (speeds(8, 1e4) / small).tolist()
    a, b_ = parts(64, 1e4, 40, 4096), parts_library(64, 1e4, 40, 4096)[0]
    print(f'   the ramp of the paper against the ramp of the code: speeds differ by up to {(a / b_ - 1).abs().max():.0%} in the middle pairs'); R['ramp_gap'] = (a / b_ - 1).abs().max().item()
    save('tables', R)


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    return AutoTokenizer.from_pretrained(name), AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).to('mps').eval()


def words(tok, n):
    from datasets import load_dataset
    text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='test')['text'])
    return torch.tensor(tok(text).input_ids[:n])


def turn(model, theta, temp=1.0):
    e = model.model.rotary_emb; e.inv_freq = theta.float().to('mps'); e.attention_scaling = temp


WAYS = {'none': lambda s: (speeds(64, 1e6), 1.0), 'pi': lambda s: (speeds(64, 1e6) / s, 1.0), 'ntk': lambda s: (ntk(64, 1e6, s), 1.0),
        'yarn': lambda s: (parts_library(64, 1e6, s, L)[0], temperature(s))}


@torch.no_grad()
def squeeze():
    tok, model = load('Qwen/Qwen2.5-0.5B'); ids = words(tok, 16 * 2048).view(16, 2048).to('mps'); R = {}
    for way in ('pi', 'ntk', 'yarn'):
        R[way] = {}
        for s in (1, 2, 4, 8, 16):
            turn(model, *WAYS[way](s)); tot = 0
            for i in range(0, 16, 4):
                lo = model(ids[i:i + 4]).logits[:, :-1].float()
                tot += torch.nn.functional.cross_entropy(lo.flatten(0, 1), ids[i:i + 4, 1:].flatten()).item() / 4
            R[way][s] = math.exp(tot)
        print('   short text, 16 x 2,048 tokens, perplexity when slowed by 1, 2, 4, 8, 16:', way, [round(v, 2) for v in R[way].values()], flush=True)
    save('squeeze', R)


@torch.no_grad()
def far(way, n=65536, chunk=1024):
    tok, model = load('Qwen/Qwen2.5-0.5B'); ids = words(tok, n + 1).to('mps'); t0 = time.time()
    turn(model, *WAYS[way](n / L)); past, loss = None, []
    for a in range(0, n, chunk):
        o = model(ids[None, a:a + chunk], past_key_values=past, use_cache=True); past = o.past_key_values
        loss.append(torch.nn.functional.cross_entropy(o.logits[0].float(), ids[a + 1:a + chunk + 1]).item())
    blocks = [math.exp(sum(loss[i:i + 8]) / 8) for i in range(0, len(loss), 8)]
    print(f'   {way:5} perplexity for each block of 8,192 places:', [round(v, 2) for v in blocks], f'({time.time() - t0:.0f} s)')
    save('far_' + way, dict(blocks=blocks, by_1024=loss, seconds=time.time() - t0))


@torch.no_grad()
def middle(pairs=140, tries=40):
    """Key-value retrieval as in Liu et al.: one of many lines holds the answer. A hit: the model's first choice is right for every token of the value."""
    tok, model = load('Qwen/Qwen2.5-1.5B-Instruct'); R = {}; rng = random.Random(0)
    spots = [round(i * (pairs - 1) / 6) for i in range(7)]
    new = lambda: ''.join(rng.choice('0123456789abcdef') for _ in range(8))
    hits, n_tok = {p: 0 for p in spots}, []
    for t in range(tries):
        kv = [(new(), new()) for _ in range(pairs)]; gold = (new(), new())
        for p in spots:
            lines = kv[:p] + [gold] + kv[p + 1:]
            text = 'Find the value of one key in the JSON object below.\n\n{' + ',\n'.join(f'"{a}": "{b}"' for a, b in lines) + f'}}\n\nKey: "{gold[0]}"\nAnswer with the value only.'
            head = tok.apply_chat_template([{'role': 'user', 'content': text}], tokenize=False, add_generation_prompt=True)
            a = tok(head).input_ids; b = tok(gold[1]).input_ids; n_tok.append(len(a))
            lo = model(torch.tensor([a + b]).to('mps'), logits_to_keep=len(b) + 1).logits[0, :-1]
            hits[p] += int((lo.argmax(-1).cpu() == torch.tensor(b)).all())
    R = dict(pairs=pairs, tries=tries, tokens=sum(n_tok) / len(n_tok), accuracy={p + 1: h / tries for p, h in hits.items()})
    print('   ', R); save('middle', R)


if __name__ == '__main__':
    {'tables': tables, 'squeeze': squeeze, 'middle': middle}.get(sys.argv[1], lambda: far(sys.argv[2]))()

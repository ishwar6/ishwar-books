"""Extra checks for Parts 2 to 7 (attn-only-1l and attn-only-2l, TransformerLens 3.x). Each block answers one question that
the main scripts leave open, and is saved as results/part<N>_extra_stdout.txt.
  Part 2: does head 0.3 read " tea" because " tea" followed "green" before? And what does it add after the final layer norm?
  Part 3: which frozen parts make the logits linear: the attention patterns, the layer-norm scales, or both?
  Part 4: why is the bay / mind ratio of head 0.2 2.44 in the table and 2.96 in the run? How much of +8.18 comes through " Ralph"?
  Part 5: the term-importance test again, with the scale frozen or computed from the partial sum; the two orders of adding.
  Part 7: how sure is the gap between two models that read the same windows? What would random directions score?
Runs on the CPU in about a minute after the models are downloaded."""
import re

import torch
from datasets import load_dataset
from transformer_lens import HookedTransformer
from common import Log

torch.set_grad_enabled(False)
m = HookedTransformer.from_pretrained('attn-only-1l', device='cpu').eval()
tok = m.to_single_token
PAT, LN1, LNF = 'blocks.0.attn.hook_pattern', 'blocks.0.ln1.hook_scale', 'ln_final.hook_scale'

# ---------------------------------------------------------------- Part 2
log = Log('part2_extra')
log('== E. HEAD 0.3 ON THE LAST " green" OF THREE PROMPTS')
for t in ['I like green tea, so I drink green', 'Some tea is good, so I drink green', 'I like green apples and tea, so I drink green']:
    logits, c = m.run_with_cache(t)
    words, A = m.to_str_tokens(t), c[PAT][0, 3, -1]
    w = ', '.join(f'{words[i]!r} {float(A[i]):.2f}' for i in range(len(words)) if words[i] in (' tea', ' apples'))
    scale = float(c[LNF][0, -1])
    out = c['blocks.0.attn.hook_z'][0, -1, 3] @ m.W_O[0, 3]
    log(f'  {t!r}: weight on {w}; the model gives " tea" {float(logits[0, -1].softmax(-1)[tok(" tea")]):.3f}')
    log(f'    score of " tea" in the head\'s output {float((out @ m.W_U)[tok(" tea")]):.2f}; divided by the final layer-norm scale {scale:.3f}: '
        f'{float(((out - out.mean()) / scale @ m.W_U)[tok(" tea")]):+.2f} to the logit')

# ---------------------------------------------------------------- Part 3
log = Log('part3_extra')
log('== 4b. WHAT MUST BE FROZEN? (the test of section 4; max difference for g(a + b) vs g(a) + g(b), and for g(2a) vs 2 g(a))')
T, Tb = m.to_tokens('I like green tea, so I drink green'), m.to_tokens('The cat sat on the mat and the dog')
logits, ca = m.run_with_cache(T)
log(f'  the real logits on this prompt run from {float(logits.min()):.1f} to {float(logits.max()):.1f}')


def run(e, frozen):
    hooks = [('hook_embed', lambda x, hook: e)] + [(k, (lambda v: (lambda x, hook: v))(ca[k])) for k in frozen]
    return m.run_with_hooks(T, fwd_hooks=hooks)[0]


a, b = m.W_E[T], m.W_E[Tb]
for name, fr in [('patterns and scales', [PAT, LN1, LNF]), ('patterns only', [PAT]), ('scales only', [LN1, LNF]), ('nothing', [])]:
    f0 = run(torch.zeros_like(a), fr)
    g = lambda e: run(e, fr) - f0
    log(f'  frozen: {name:<20} sum {float((g(a + b) - g(a) - g(b)).abs().max()):.5f}, double {float((g(2 * a) - 2 * g(a)).abs().max()):.5f}')

# ---------------------------------------------------------------- Part 4
log = Log('part4_extra')
log('== 5b. HEAD 0.2 READS " keep": THE PUSH OF ONE FULL READ, WITH AND WITHOUT THE POSITION')
ids, k = m.to_tokens('You need to keep this in')[0], m.run_with_cache('You need to keep this in')[1]
for name, v in [('token only', m.W_E[ids[4]]), ('token and position', m.W_E[ids[4]] + m.W_pos[4])]:
    o = v / k[LN1][0, 4, 0] @ m.W_V[0, 2] @ m.W_O[0, 2] @ m.W_U
    log(f'  {name}: mind {float(o[tok(" mind")]):+.2f}, bay {float(o[tok(" bay")]):+.2f}, ratio {float(o[tok(" bay")] / o[tok(" mind")]):.2f}')
p = 'My friend Ralph called me today.\n"R'
k = m.run_with_cache(p)[1]
i = m.to_str_tokens(p).index(' Ralph')
s = k['blocks.0.attn.hook_v'][0, i, 0] @ m.W_O[0, 0] @ m.W_U[:, tok('alph')] / k[LNF][0, -1, 0]
log(f'  head 0.0 on "R": through " Ralph" alone it adds {float(k[PAT][0, 0, -1, i] * s):+.2f} to the logit of "alph"')

# ---------------------------------------------------------------- Part 5
log = Log('part5_extra')
log('== 7b. TERM IMPORTANCE AGAIN: THE FINAL SCALE FROZEN, OR COMPUTED FROM THE PARTIAL SUM (3,072 tokens of WikiText)')
m = HookedTransformer.from_pretrained('attn-only-2l', device='cpu').eval()
H = m.cfg.n_heads
ds = load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')
text = ' '.join(x.strip() for x in ds['text'] if x.strip() and not x.strip().startswith('='))
ids = torch.tensor(m.tokenizer(text[:100000])['input_ids'])
T = torch.stack([torch.cat([torch.tensor([m.tokenizer.bos_token_id]), ids[j * 128:(j + 1) * 128]]) for j in range(24)])
cen = lambda x: x - x.mean(-1, keepdim=True)
acc = {}
for j in range(0, 24, 4):
    t = T[j:j + 4]
    _, c = m.run_with_cache(t, names_filter=lambda n: 'pattern' in n or 'scale' in n or 'embed' in n)
    x0, s0, s1, sf = c['hook_embed'] + c['hook_pos_embed'], c['blocks.0.ln1.hook_scale'], c['blocks.1.ln1.hook_scale'], c[LNF]
    A = [c[PAT], c['blocks.1.attn.hook_pattern']]

    def layer(L, x, bias=True):
        return sum(A[L][:, h] @ (x @ m.W_V[L, h] + (m.b_V[L, h] if bias else 0)) @ m.W_O[L, h] for h in range(H))
    x0n = cen(x0) / s0
    start = sum(A[0][:, h, :, :1] @ (x0n[:, :1] @ m.W_V[0, h] @ m.W_O[0, h]) for h in range(H))      # what layer 0 reads from the start token
    o0 = layer(0, x0n)
    o1 = layer(1, cen(x0 + m.b_O[0]) / s1)
    v_start, v_words = layer(1, cen(start) / s1, False), layer(1, cen(o0 - start) / s1, False)
    direct = x0 + m.b_O[0] + m.b_O[1]
    sums = {'direct path': direct, '+ single heads': direct + o0 + o1, '+ virtual heads, real words only': direct + o0 + o1 + v_words,
            '+ virtual heads, start token only': direct + o0 + o1 + v_start, '+ all virtual heads': direct + o0 + o1 + v_start + v_words}
    for name, x in sums.items():
        for how in ('frozen', 'own'):
            y = cen(x)
            y = y / (sf if how == 'frozen' else y.pow(2).mean(-1, keepdim=True).sqrt())
            lp = (y @ m.W_U + m.b_U)[:, :-1].log_softmax(-1)
            acc.setdefault(name, {}).setdefault(how, []).append(float(-lp.gather(-1, t[:, 1:, None]).mean()))
L = {n: {h: sum(v) / len(v) for h, v in d.items()} for n, d in acc.items()}
even = float(torch.log(torch.tensor(float(m.cfg.d_vocab))))
for n, d in L.items():
    log(f'  {n:<34} loss {d["frozen"]:.3f} with the frozen scale, {d["own"]:.3f} with its own scale')
log(f'  an even guess: {even:.2f}; the direct path gains {even - L["direct path"]["frozen"]:.2f} with the frozen scale, {even - L["direct path"]["own"]:.2f} with its own')
f = lambda n: L[n]['frozen']
log(f'  virtual heads through real words: {f("+ single heads") - f("+ virtual heads, real words only"):.2f} nats when added first, '
    f'{f("+ virtual heads, start token only") - f("+ all virtual heads"):.2f} nats when added after the start-token part')

# ---------------------------------------------------------------- Part 7
log = Log('part7_extra')
log('== 3b. THE GAP BETWEEN TWO MODELS ON THE SAME 300 WINDOWS (mean and standard error of the 300 differences)')
docs, cur = [], []
for line in load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='test')['text']:
    if re.match(r'^ = [^=].* = \n$', line) and cur:
        docs.append(''.join(cur)); cur = []
    cur.append(line)
docs.append(''.join(cur))
early, late = list(range(41, 61)), list(range(491, 511))
pos = early + late
score = {}
for name in ['attn-only-1l', 'attn-only-2l', 'gelu-1l', 'gelu-2l']:
    m = HookedTransformer.from_pretrained(name, device='cpu').eval()
    w = []
    for d in docs:
        ids = m.tokenizer(d)['input_ids']
        w += [[m.tokenizer.bos_token_id] + ids[j:j + 511] for j in range(0, len(ids) - 511, 512)]
        if len(w) >= 300: break
    w, out = torch.tensor(w[:300]), []
    for j in range(0, 300, 10):
        r = m.ln_final(m(w[j:j + 10], stop_at_layer=m.cfg.n_layers))[:, [k - 1 for k in pos]]
        out.append(-(r @ m.W_U + m.b_U).log_softmax(-1).gather(-1, w[j:j + 10][:, pos, None])[..., 0])
    L = torch.cat(out)
    score[name] = dict(single=L[:, pos.index(500)] - L[:, pos.index(50)], averaged=L[:, 20:].mean(1) - L[:, :20].mean(1))
    q = score[name]['averaged']
    log(f'  {name:<13} averaged score {float(q.mean()):.3f} (+/- {float(q.std() / 300 ** .5):.3f})')
for a, b in [('attn-only-1l', 'attn-only-2l'), ('gelu-1l', 'gelu-2l')]:
    for how in ('single', 'averaged'):
        q = score[b][how] - score[a][how]
        log(f'  {b} minus {a}, {how}: {float(q.mean()):.2f} (+/- {float(q.std() / 300 ** .5):.2f})')
log('== D2. WHAT WOULD CHANCE GIVE IN 10 DIMENSIONS? (random directions, seed 0)')
torch.manual_seed(0)
v, d = torch.randn(200000, 10), torch.randn(40, 10)
v, d = v / v.norm(dim=1, keepdim=True), d / d.norm(dim=1, keepdim=True)
log(f'  best |cosine| of a random direction with one of the 10 axes: median {float(v.abs().max(1).values.median()):.2f}')
log(f'  best cosine of a random direction with 40 random directions: median {float((v[:20000] @ d.T).max(1).values.median()):.2f}')

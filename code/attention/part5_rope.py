"""RoPE: the hand examples, and a check against a real model, Qwen2.5-0.5B, from its own weights.
Page: attention-rope.    python part5_rope.py   (CPU, writes results/part5_rope.json)"""
import json, math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from datasets import load_dataset

R = {}


def speeds(d, base=10000.0):
    """theta_i for the d/2 pairs of a vector with d numbers, in radians per place."""
    return base ** (-torch.arange(0, d, 2).double() / d)


def rope(x, pos, theta):
    """Turn every pair of x [..., places, d] by pos * theta. Numbers 1 and 2 are a pair, 3 and 4, and so on."""
    a = pos[:, None].double() * theta
    c, s = a.cos().to(x.dtype), a.sin().to(x.dtype)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], -1).flatten(-2)


def rope_half(x, pos, theta):
    """The same turn as most libraries write it: number i is paired with number i + d/2."""
    a = pos[:, None].double() * theta
    c, s = torch.cat([a, a], -1).cos().to(x.dtype), torch.cat([a, a], -1).sin().to(x.dtype)
    x1, x2 = x.chunk(2, -1)
    return x * c + torch.cat([-x2, x1], -1) * s


def block_matrix(d, m, theta):
    M = torch.zeros(d, d).double()
    for i, t in enumerate(theta.tolist()):
        c, s = math.cos(m * t), math.sin(m * t)
        M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, -s], [s, c]], dtype=torch.float64)
    return M


print('1. by hand: one pair, 30 degrees for each place')
th = torch.tensor([math.pi / 6]).double()
q, k = torch.tensor([2.0, 1.0]).double(), torch.tensor([1.0, 3.0]).double()
for n, m in ((1, 3), (7, 9), (3, 1), (0, 0)):
    qq, kk = rope(q[None], torch.tensor([m]), th)[0], rope(k[None], torch.tensor([n]), th)[0]
    print(f'   key at {n}: {[round(v, 3) for v in kk.tolist()]}, query at {m}: {[round(v, 3) for v in qq.tolist()]}, dot {qq @ kk:.3f}')
    R[f'hand_{n}_{m}'] = dict(key=kk.tolist(), query=qq.tolist(), dot=(qq @ kk).item())
g = 2
print(f'   the formula: {(q @ k) * math.cos(g * math.pi / 6) + (q[0] * k[1] - q[1] * k[0]) * -math.sin(-g * math.pi / 6):.3f}')

print('2. two pairs, d = 4, base 10,000, place 3')
t4 = speeds(4); x = torch.tensor([1.0, 0.0, 1.0, 0.0]).double()
print('   speeds', t4.tolist(), ' turned', [round(v, 4) for v in rope(x[None], torch.tensor([3]), t4)[0].tolist()])
big = torch.randn(64).double(); t64 = speeds(64)
e1 = (block_matrix(64, 1234, t64) @ big - rope(big[None], torch.tensor([1234]), t64)[0]).abs().max().item()
print(f'   block matrix and fast form, d = 64, place 1,234: largest difference {e1:.1e}')
R['block_vs_fast'] = e1

print('3. wavelengths 2 pi / theta, in places')
R['waves'] = {}
for name, d, base in (('RoFormer paper, 10,000', 64, 1e4), ('gpt-oss, 150,000', 64, 150000), ('Llama 3, 500,000', 128, 5e5), ('Qwen2.5, 1,000,000', 64, 1e6), ('Qwen3-VL, 5,000,000', 128, 5e6), ('Qwen3-Next, 10,000,000', 64, 1e7)):
    w = 2 * math.pi / speeds(d, base)
    R['waves'][name] = dict(d=d, base=base, shortest=w[0].item(), longest=w[-1].item(), waves=w.tolist())
    print(f'   {name:24} {d // 2} pairs: {w[0]:.2f} ... {w[-1]:,.0f};  pairs that finish no turn in 32,768 places: {(w > 32768).sum().item()}')

print('4. Qwen2.5-0.5B')
tok = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-0.5B')
model = AutoModelForCausalLM.from_pretrained('Qwen/Qwen2.5-0.5B', dtype=torch.float32, attn_implementation='eager').eval()
c = model.config; H, KV, d = c.num_attention_heads, c.num_key_value_heads, c.hidden_size // c.num_attention_heads
base = c.rope_parameters['rope_theta']; theta = speeds(d, base)
print(f'   {H} heads, {KV} key heads, {d} numbers each, base {base:,.0f}')
lib = model.model.rotary_emb.inv_freq.double()
ids = tok('The cat sat on the mat because it was tired.', return_tensors='pt').input_ids; T = ids.shape[1]; pos = torch.arange(T)
seen = {}
hooks = [layer.self_attn.register_forward_hook(lambda m, a, o, i=i: seen.__setitem__(i, o[1].detach()[0])) for i, layer in enumerate(model.model.layers)]
hooks += [getattr(layer.self_attn, n).register_forward_hook(lambda m, a, o, i=i, n=n: seen.__setitem__((i, n), o.detach()[0])) for i, layer in enumerate(model.model.layers) for n in ('q_proj', 'k_proj')]
with torch.no_grad(): model(ids)
worst = worst_none = 0
mask = torch.triu(torch.full((T, T), float('-inf')), 1)
for i in range(c.num_hidden_layers):
    q = seen[i, 'q_proj'].view(T, H, d).transpose(0, 1); k = seen[i, 'k_proj'].view(T, KV, d).transpose(0, 1).repeat_interleave(H // KV, 0)
    mine = torch.softmax(rope_half(q, pos, theta) @ rope_half(k, pos, theta).transpose(1, 2) / math.sqrt(d) + mask, -1)
    none = torch.softmax(q @ k.transpose(1, 2) / math.sqrt(d) + mask, -1)
    worst, worst_none = max(worst, (mine - seen[i]).abs().max().item()), max(worst_none, (none - seen[i]).abs().max().item())
print(f'   speeds: largest difference to the library {(lib - theta).abs().max():.1e}')
print(f'   attention weights of all {c.num_hidden_layers * H} heads, ours against the model: largest difference {worst:.1e}; without the turn: {worst_none:.2f}')
R['qwen'] = dict(base=base, d=d, heads=c.num_hidden_layers * H, weights_err=worst, weights_err_without=worst_none)
# the layout with neighbours as pairs is the same thing with the numbers in another order
order = torch.stack([torch.arange(d // 2), torch.arange(d // 2) + d // 2], -1).flatten()
x = torch.randn(T, d)
R['layouts'] = (rope(x[:, order], pos, theta) - rope_half(x, pos, theta)[:, order]).abs().max().item()
print(f'   neighbours as pairs, or i with i + d/2: the same after reordering, difference {R["layouts"]:.1e}')
@torch.no_grad()
def top(shift, double=False):
    return torch.softmax(model(ids, position_ids=(pos + shift)[None]).logits[0], -1)
ref = top(0); R['moved'] = {}
for s in (1, 1000, 30000):
    p = top(s); R['moved'][s] = (p - ref).abs().max().item(); print(f'   every place moved by {s:,}: a next-word probability changes by at most {R["moved"][s]:.1e}')
p = torch.softmax(model(ids, position_ids=torch.zeros_like(pos)[None]).logits[0], -1); R['moved']['all at place 0'] = (p - ref).abs().max().item()
print(f'   every token at place 0: by {R["moved"]["all at place 0"]:.2f}')
text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='test')['text'][:1500])
long = torch.tensor(tok(text).input_ids[:8 * 512]).view(8, 512)
@torch.no_grad()
def ppl(pos): 
    lo = model(long, position_ids=pos[None]).logits[:, :-1]
    return math.exp(torch.nn.functional.cross_entropy(lo.flatten(0, 1), long[:, 1:].flatten()).item())
R['perplexity'] = {'normal': ppl(torch.arange(512)), 'moved by 400': ppl(torch.arange(512) + 400), 'moved by 30,000': ppl(torch.arange(512) + 30000), 'all at place 0': ppl(torch.zeros(512, dtype=torch.long))}
print('   perplexity on 8 x 512 tokens of WikiText-103:', {a: round(b, 2) for a, b in R['perplexity'].items()})

print('5. which pairs does a head use? The score of the word before, split over the 32 pairs')
with torch.no_grad(): model(long[:1])
def split(layer, head):
    T = 512; q = seen[layer, 'q_proj'].view(T, H, d)[:, head]; k = seen[layer, 'k_proj'].view(T, KV, d)[:, head // (H // KV)]
    return rope_half(q, torch.arange(T), theta), rope_half(k, torch.arange(T), theta)
R['pairs'] = {}
best = []
for l in range(c.num_hidden_layers):
    A = seen[l]
    for h in range(H): best.append((A[h].diagonal(-1)[20:].mean().item(), l, h))
best.sort(reverse=True)
print('   heads that look most at the word before:', [(l, h, round(v, 2)) for v, l, h in best[:5]])
for l, h in [(best[0][1], best[0][2]), (15, 2)]:
    q, k = split(l, h); parts = []
    for i in range(d // 2):
        s = (q[:, i, None] * k[None, :, i] + q[:, i + d // 2, None] * k[None, :, i + d // 2]) / math.sqrt(d)
        # the word before against the words 2 to 20 places back
        near = s.diagonal(-1)[19:]; rest = torch.stack([s.diagonal(-g)[20 - g:] for g in range(2, 21)]).mean(0)
        parts.append((near - rest).mean().item())
    R['pairs'][f'{l}.{h}'] = dict(share=seen[l][h].diagonal(-1)[20:].mean().item(), lead=parts)
    print(f'   layer {l}, head {h}: weight on the word before {R["pairs"][f"{l}.{h}"]["share"]:.2f}; lead in the score {sum(parts):.1f}, of it pairs 1-8: {sum(parts[:8]):.1f}, 9-16: {sum(parts[8:16]):.1f}, 17-24: {sum(parts[16:24]):.1f}, 25-32: {sum(parts[24:]):.1f}')

size = torch.zeros(d // 2)          # how large the numbers of each pair are, in all heads together
for l in range(c.num_hidden_layers):
    q = seen[l, 'q_proj'].view(512, H, d).transpose(0, 1); k = seen[l, 'k_proj'].view(512, KV, d).transpose(0, 1).repeat_interleave(H // KV, 0)
    f = lambda x: (x[..., :d // 2] ** 2 + x[..., d // 2:] ** 2).sqrt()[:, 1:].mean(1)      # without the first token, whose vectors are unusual
    e = f(q) * f(k); size += (e / e.sum(-1, keepdim=True)).sum(0)
size /= c.num_hidden_layers * H; R['size_by_pair'] = size.tolist()
print('   share of |q||k| in pairs 1-8, 9-16, 17-24, 25-32, mean of 336 heads:', [round(size[a:a + 8].sum().item(), 2) for a in (0, 8, 16, 24)])

print('6. what if the values are turned too?')
torch.manual_seed(0); T, d = 6, 8; x = torch.randn(T, d).double(); t8 = speeds(d); W = [torch.randn(d, d).double() / math.sqrt(d) for _ in range(3)]
def att(shift, turn_v):
    p = torch.arange(T) + shift; q, k, v = (x @ w for w in W)
    a = torch.softmax(rope(q, p, t8) @ rope(k, p, t8).T / math.sqrt(d), -1)
    return a @ (rope(v, p, t8) if turn_v else v)
for tv in (False, True):
    R[f'value_turned_{tv}'] = (att(100, tv) - att(0, tv)).abs().max().item()
    print(f'   values turned: {tv!s:5}  move the text by 100 places: the answer changes by at most {R[f"value_turned_{tv}"]:.1e}')
Path(__file__).with_name('results').joinpath('part5_rope.json').write_text(json.dumps(R, indent=1))

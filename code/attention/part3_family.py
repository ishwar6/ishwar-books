"""The sparse family, in small checks:
  (a) the reach of plain, dilated and shifted windows, from the gradient or from the links
  (b) how many steps lie between two tokens: ring of near links, plus random links, plus one global token
  (c) Reformer's hash: how often two vectors get the same bucket, by the angle between them
  (d) Qwen2.5-0.5B: the share of real attention that each pattern catches with 256 tokens for each query
Writes results/part3_family.json."""
import json, math, os, random, re, time
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch

torch.manual_seed(0); random.seed(0)
t0 = time.time()
OUT = {}

# ---------------------------------------------------------------- (a) reach
def reach(offsets, layers):
    """The number of tokens that the last output depends on, if each layer reads the given steps back."""
    seen = {0}
    for _ in range(layers):
        seen = {s + o for s in seen for o in offsets}
    return len(seen), max(seen)

a = {'window_3_layers_3': reach(range(3), 3), 'dilated_2_window_3_layers_3': reach([0, 2, 4], 3),
     'one_plain_then_dilated_2_4': len({x + y + z for x in range(3) for y in (0, 2, 4) for z in (0, 4, 8)})}
def swin(side, M, layers, shift):
    """Patches that the centre patch of a side x side picture depends on. Windows of M x M; every second layer is shifted by M // 2."""
    c = side // 2
    seen, sizes = {(c, c)}, []
    for l in reversed(range(layers)):
        s = M // 2 if shift and l % 2 else 0
        win = {((y + s) // M, (x + s) // M) for y, x in seen}
        seen = {(y, x) for y in range(side) for x in range(side) if ((y + s) // M, (x + s) // M) in win}
        sizes.append(len(seen))
    return sizes
a['swin_16x16_M4_fixed'] = swin(16, 4, 4, False)
a['swin_16x16_M4_shifted'] = swin(16, 4, 4, True)
OUT['reach'] = a
print('a. reach:', a)
h = w = 56; M = 7; C = 96
OUT['swin_cost'] = {'h': h, 'w': w, 'M': M, 'C': C, 'global': 4 * h * w * C * C + 2 * (h * w) ** 2 * C, 'window': 4 * h * w * C * C + 2 * M * M * h * w * C}
print('   Swin-T, first stage: global %.3e, window %.3e, ratio %.1f' % (OUT['swin_cost']['global'], OUT['swin_cost']['window'], OUT['swin_cost']['global'] / OUT['swin_cost']['window']))

# ---------------------------------------------------------------- (b) steps between tokens
def steps(n, near, rand, glob):
    links = [set() for _ in range(n)]
    for i in range(n):
        for o in range(1, near // 2 + 1):
            links[i] |= {(i - o) % n, (i + o) % n}
        links[i] |= set(random.sample(range(n), rand))
    if glob:
        for i in range(n): links[i].add(0); links[0].add(i)
    total = worst = 0
    starts = random.sample(range(n), 50)
    for s in starts:
        dist, line = {s: 0}, [s]
        for u in line:
            for v in links[u]:
                if v not in dist: dist[v] = dist[u] + 1; line.append(v)
        total += sum(dist.values()) / (n - 1); worst = max(worst, max(dist.values()))
    return total / len(starts), worst
OUT['steps'] = {}
for n in (1024, 4096):
    for name, arg in {'6 near': (6, 0, 0), '6 near + 2 random': (6, 2, 0), '8 near': (8, 0, 0), '6 near + 1 global': (6, 0, 1)}.items():
        m, x = steps(n, *arg); OUT['steps'][f'{n}: {name}'] = [m, x]
        print('b. %5d tokens, %-18s mean %.1f steps, longest %d' % (n, name, m, x))

# ---------------------------------------------------------------- (c) Reformer's hash
def same_bucket(angle, b, rounds, n=20000, d=64):
    x = torch.randn(n, d); x /= x.norm(dim=-1, keepdim=True)
    y = torch.randn(n, d); y -= (y * x).sum(-1, keepdim=True) * x; y /= y.norm(dim=-1, keepdim=True)
    y = math.cos(angle) * x + math.sin(angle) * y
    hit = torch.zeros(n, dtype=torch.bool)
    for _ in range(rounds):
        R = torch.randn(n, d, b // 2)
        f = lambda v: (lambda p: torch.cat([p, -p], -1).argmax(-1))(torch.einsum('nd,ndb->nb', v, R))
        hit |= f(x) == f(y)
    return hit.float().mean().item()
B = 16
OUT['hash'] = {'buckets': B, 'degrees': [0, 15, 30, 45, 60, 90, 120, 180]}
for r in (1, 4):
    OUT['hash'][f'{r} rounds'] = [same_bucket(math.radians(g), B, r) for g in OUT['hash']['degrees']]
    print('c. %d buckets, %d round(s):' % (B, r), ['%d deg: %.2f' % (g, p) for g, p in zip(OUT['hash']['degrees'], OUT['hash'][f'{r} rounds'])])

# ---------------------------------------------------------------- (d) share of real attention caught
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
logging.set_verbosity_error(); logging.disable_progress_bar()
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
NAME, T, FROM, K = 'Qwen/Qwen2.5-0.5B', 2048, 1024, 256
tok = AutoTokenizer.from_pretrained(NAME)
text = open(os.path.expanduser('~/.cache/gutenberg_1342.txt'), encoding='utf-8').read()
text = re.sub(r'\n{3,}', '\n\n', text.split('*** START OF', 1)[1].split('\n', 1)[1].split('*** END OF', 1)[0])
ids = tok(text, return_tensors='pt').input_ids[0][20000:]
model = AutoModelForCausalLM.from_pretrained(NAME, attn_implementation='eager', dtype=torch.float32).to(dev).eval()
i, j = torch.arange(T, device=dev)[:, None], torch.arange(T, device=dev)[None, :]
past, back = j <= i, i - j
rnd = torch.rand(T, T, device=dev)
def random_far(far, r): return torch.zeros(T, T, dtype=torch.bool, device=dev).scatter(1, rnd.masked_fill(~far, -1).topk(r, -1).indices, True) & far
near = past & (back < 124)
first4 = past & (j < 4)
fixed = {'last 256': past & (back < 256),
         'last 128 + every 16th': past & ((back < 128) | (back % 16 == 0)),      # a merged head of the Sparse Transformer: cut to 256 below
         'first 4 + last 252': first4 | (past & (back < 252)),
         'first 4 + last 124 + 128 random': near | first4 | random_far(past & ~near & ~first4, 128)}
far16 = past & (back >= 128) & (back % 16 == 0)
fixed['last 128 + every 16th'] = (past & (back < 128)) | (far16 & (torch.cumsum(far16.flip(1), 1).flip(1) <= 128))
Bk = 64
blk = j // Bk
caught, used = {}, {}
def add(name, mask, p):                                                          # mask (T, T) or (H, T, T); p (H, T, T)
    caught.setdefault(name, []).append((p * mask)[:, FROM:].sum(-1).mean().item())
    used.setdefault(name, []).append((mask[..., FROM:, :].sum(-1).float().mean()).item())
qk = {}
for l, m in enumerate(model.model.layers):
    m.self_attn.q_proj.register_forward_hook(lambda m, a, o, l=l: qk.__setitem__(('q', l), o[0]))
    m.self_attn.k_proj.register_forward_hook(lambda m, a, o, l=l: qk.__setitem__(('k', l), o[0]))
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
H, G = model.config.num_attention_heads, model.config.num_key_value_heads
with torch.no_grad():
    for n in range(4):
        x = ids[n * T:(n + 1) * T][None].to(dev)
        att = model(x, output_attentions=True).attentions
        cos, sin = model.model.rotary_emb(torch.zeros(1, 1, device=dev), torch.arange(T, device=dev)[None])
        for l, p in enumerate(att):
            p = p[0].float()
            for name, mk in fixed.items(): add(name, mk, p)
            # blocks of 64: the block of the query itself, plus the 3 past blocks with the best score
            whole = (blk + 1) * Bk - 1 < (i // Bk) * Bk                          # blocks that end before the block of the query
            q = qk[('q', l)].view(1, T, H, -1).transpose(1, 2); k = qk[('k', l)].view(1, T, G, -1).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
            k = k.repeat_interleave(H // G, 1)[0]; q = q[0]
            own = past & (blk == i // Bk)
            ok = torch.arange(T // Bk, device=dev)[None, :] < (torch.arange(T, device=dev)[:, None] // Bk)
            mean_key = k.view(H, T // Bk, Bk, -1).mean(2)
            share = p.view(H, T, T // Bk, Bk).sum(-1)
            for name, s in {'own block + 3 by mean key': q @ mean_key.transpose(1, 2),
                            'own block + 3 best blocks': share}.items():
                best = s.masked_fill(~ok, float('-inf')).topk(3, -1).indices
                pick = torch.zeros(H, T, T // Bk, dtype=torch.bool, device=dev).scatter(-1, best, True)
                add(name, pick.repeat_interleave(Bk, -1) | own, p)
            tot = p.mean(0)                                                       # one list for all heads, as in DSA
            for name, v in {'own block + 3 by mean key, one list': (q @ mean_key.transpose(1, 2)).mean(0), 'own block + 3 best blocks, one list': share.mean(0)}.items():
                best = v.masked_fill(~ok, float('-inf')).topk(3, -1).indices          # the scores of the heads are averaged before the choice
                pick = torch.zeros(T, T // Bk, dtype=torch.bool, device=dev).scatter(-1, best, True)
                add(name, pick.repeat_interleave(Bk, -1) | own, p)
            add('best 256 for all heads', torch.zeros(T, T, dtype=torch.bool, device=dev).scatter(1, tot.topk(K, -1).indices, True) & past, p)
OUT['caught'] = {'model': NAME, 'T': T, 'scored_from': FROM, 'budget': K, 'block': Bk,
                 'share': {n: sum(v) / len(v) for n, v in caught.items()}, 'tokens': {n: sum(v) / len(v) for n, v in used.items()}}
for n in caught: print('d. %-34s %5.1f%% of the attention, %5.1f tokens for each query' % (n, 100 * OUT['caught']['share'][n], OUT['caught']['tokens'][n]))
OUT['seconds'] = time.time() - t0
json.dump(OUT, open('results/part3_family.json', 'w'), indent=1)
print('done in %.0f s' % OUT['seconds'])

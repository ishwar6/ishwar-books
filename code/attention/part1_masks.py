"""All words at once, checked: shuffled words give shuffled answers, the kinds of mask, and why one pass trains every position.
Usage: python part1_masks.py   (writes results/part1_masks.json; Qwen2.5-0.5B, CPU, 32-bit numbers)"""
import json, math
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.manual_seed(0)
OUT = {}


def attention(X, Wq, Wk, Wv, allow=None):
    Q, K, V = X @ Wq, X @ Wk, X @ Wv
    S = Q @ K.T / math.sqrt(K.shape[-1])
    if allow is not None: S = S.masked_fill(~allow, float('-inf'))
    A = torch.softmax(S, -1)
    return A, A @ V


# 1. shuffle the words: without a mask the answers are shuffled in the same way
X = torch.tensor([[1., 0.], [0., 1.], [1., 1.]], dtype=torch.float64)       # three words, two numbers each; Q = K = V = X
I = torch.eye(2, dtype=torch.float64)
p = torch.tensor([2, 0, 1])                                                   # new order: third, first, second
A, Z = attention(X, I, I, I)
_, Zp = attention(X[p], I, I, I)
print('1. toy answers, order 1 2 3:', [[round(v, 3) for v in r] for r in Z.tolist()])
print('   toy answers, order 3 1 2:', [[round(v, 3) for v in r] for r in Zp.tolist()])
print('   weights, order 1 2 3    :', [[round(v, 3) for v in r] for r in A.tolist()])
OUT['toy_shuffle'] = {'X': X.tolist(), 'A': A.tolist(), 'Z': Z.tolist(), 'Z_shuffled': Zp.tolist(), 'order': (p + 1).tolist()}
X = torch.randn(200, 64, dtype=torch.float64); W = [torch.randn(64, 64, dtype=torch.float64) / 8 for _ in range(3)]
p = torch.randperm(200); causal = torch.ones(200, 200, dtype=torch.bool).tril()
free = (attention(X[p], *W)[1] - attention(X, *W)[1][p]).abs().max().item()
masked = (attention(X[p], *W, causal)[1] - attention(X, *W, causal)[1][p]).abs().max().item()
print(f'   200 random words: largest difference without a mask {free:.1e}, with the causal mask {masked:.2f}')
OUT['random_shuffle'] = {'words': 200, 'no_mask': free, 'causal_mask': masked}

# 2. minus infinity against a large negative number, and a row that hides everything
s = torch.tensor([2., 0., 1., 0.])
row = lambda x: [round(v, 4) for v in torch.softmax(x, -1).tolist()]
inf = float('-inf')
OUT['minus_infinity'] = {'scores': s.tolist(), 'hide_last_two': row(s + torch.tensor([0, 0, inf, inf])), 'zero_instead': row(s * torch.tensor([1, 1, 0, 0])),
                         'hide_all': [str(v) for v in torch.softmax(torch.full((4,), inf), -1).tolist()]}
print('2.', OUT['minus_infinity'])

# 3. the kinds of mask for six places: how many pairs each one allows
n = 6; r = torch.arange(n); tril = r[:, None] >= r[None]
doc = torch.tensor([0, 0, 0, 1, 1, 1]); real = torch.tensor([1, 1, 1, 1, 0, 0], dtype=torch.bool); prefix = 3
masks = {'none': torch.ones(n, n, dtype=torch.bool), 'causal': tril, 'padding': tril & real[None] & real[:, None],
         'packed': tril & (doc[:, None] == doc[None]), 'prefix': tril | (r[None] < prefix)}
OUT['masks'] = {k: m.int().tolist() for k, m in masks.items()}
OUT['mask_pairs'] = {k: int(m.sum()) for k, m in masks.items()}
print('3. allowed pairs of 36:', OUT['mask_pairs'])

# 4. one pass with the causal mask holds every shorter pass
name = 'Qwen/Qwen2.5-0.5B'
tok = AutoTokenizer.from_pretrained(name); model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation='eager').eval()
ids = tok('The cat sat on the mat because it was tired.', return_tensors='pt').input_ids; T = ids.shape[1]
with torch.no_grad():
    full = model(ids).logits[0]
    diff = max((model(ids[:, :t]).logits[0, -1] - full[t - 1]).abs().max().item() for t in range(1, T + 1))
prob = torch.softmax(full, -1)
rows = [{'sees': tok.decode(ids[0, :t + 1]), 'next': tok.decode([ids[0, t + 1]]), 'p': prob[t, ids[0, t + 1]].item(), 'loss': -math.log(prob[t, ids[0, t + 1]].item())} for t in range(T - 1)]
print(f'4. one pass against {T} separate passes: largest difference of a logit {diff:.1e} (logits up to {full.abs().max():.1f})')
for x in rows: print(f"   {x['sees']!r:48} -> {x['next']!r:10} p={x['p']:.3f} loss={x['loss']:.2f}")
OUT['one_pass'] = {'model': name, 'tokens': T, 'max_diff': diff, 'max_logit': full.abs().max().item(), 'rows': rows, 'mean_loss': sum(x['loss'] for x in rows) / len(rows)}
print('   mean loss', round(OUT['one_pass']['mean_loss'], 3))

# 5. two documents in one sequence, with and without the block mask (positions restart in both cases)
def run(a, b, block):
    x = torch.cat([a, b], 1); la, lb = a.shape[1], b.shape[1]; L = la + lb
    allow = torch.ones(L, L, dtype=torch.bool).tril()
    if block: allow[la:, :la] = False
    m = torch.zeros(1, 1, L, L).masked_fill(~allow, torch.finfo(torch.float32).min)
    pos = torch.cat([torch.arange(la), torch.arange(lb)])[None]
    with torch.no_grad(): return model(x, attention_mask=m, position_ids=pos).logits[0, la:]
a = tok('The stock market fell sharply on Monday after the bank raised its rates.', return_tensors='pt').input_ids
with torch.no_grad(): alone = model(ids).logits[0]
OUT['packed'] = {k: (run(a, ids, b) - alone).abs().max().item() for k, b in (('with_block_mask', True), ('causal_only', False))}
print('5. second document against the same document alone, largest logit difference:', OUT['packed'])
json.dump(OUT, open('results/part1_masks.json', 'w'), indent=1)

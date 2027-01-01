"""Position before RoPE: the hand examples, and the learned position vectors of GPT-2 and BERT.
Page: attention-position-before-rope.    python part5_position.py   (CPU, writes results/part5_position.json)"""
import json, math
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoModel, AutoTokenizer
from datasets import load_dataset

R = {}
torch.manual_seed(0)


def sines(pos, d, base=10000.0):
    a = pos[:, None].double() * base ** (-torch.arange(0, d, 2).double() / d)
    return torch.stack([a.sin(), a.cos()], -1).flatten(-2)


print('1. the table of sines, d = 4')
P = sines(torch.arange(6), 4)
for t, row in enumerate(P): print('  ', t, [f'{v:.4f}' for v in row])
R['table_d4'] = P.tolist()

print('2. a shift is a rotation: p(t+k) = M(k) p(t), the same M for every t')
d, k = 512, 7
w = 10000.0 ** (-torch.arange(0, d, 2).double() / d)
M = torch.zeros(d, d).double()
for i, x in enumerate(w.tolist()):
    c, s = math.cos(k * x), math.sin(k * x)
    M[2 * i:2 * i + 2, 2 * i:2 * i + 2] = torch.tensor([[c, s], [-s, c]], dtype=torch.float64)
full = sines(torch.arange(5000), d)
err = (full[:-k] @ M.T - full[k:]).abs().max().item()
print(f'   d = {d}, k = {k}, {5000 - k} places: largest difference {err:.1e}')
dots = full[:200] @ full.T
print('   p(t).p(t+5):', dots[0, 5].item(), dots[100, 105].item(), ' length^2:', dots[0, 0].item())
R['shift'] = dict(d=d, k=k, err=err, dot5=[dots[0, 5].item(), dots[100, 105].item()], length2=dots[0, 0].item())

print('3. learned position vectors')
for name, get in (('gpt2', lambda m: m.wpe.weight), ('bert-base-uncased', lambda m: m.embeddings.position_embeddings.weight)):
    m = AutoModel.from_pretrained(name)
    E = get(m).detach()
    C = torch.nn.functional.normalize(E, dim=-1); C = C @ C.T
    mean = {g: torch.diagonal(C, g).mean().item() for g in (1, 2, 5, 10, 50, 100, 300)}
    print(f'   {name}: table {tuple(E.shape)} = {E.numel():,} numbers; mean cosine by distance', {a: round(b, 3) for a, b in mean.items()})
    R[name] = dict(shape=list(E.shape), cosine=mean, row=[C[min(300, len(E) - 1), j].item() for j in range(0, len(E), 8)], lengths=[E[i].norm().item() for i in (0, 1, 2, 100, 500, len(E) - 1)])

tok, gpt = AutoTokenizer.from_pretrained('gpt2'), AutoModelForCausalLM.from_pretrained('gpt2').eval()
try:
    gpt(torch.zeros(1, 1025, dtype=torch.long)); R['gpt2_1025'] = 'no error'
except Exception as e:
    R['gpt2_1025'] = f'{type(e).__name__}: {e}'
print('   1,025 tokens into GPT-2:', R['gpt2_1025'])

print('4. take the position vectors away from GPT-2')
text = '\n'.join(t for t in load_dataset('Salesforce/wikitext', 'wikitext-103-raw-v1', split='test')['text'][:1500])
ids = torch.tensor(tok(text).input_ids[:16 * 512]).view(16, 512)
E = gpt.transformer.wpe.weight.data.clone()
@torch.no_grad()
def ppl(pos=torch.arange(512)):
    lo = gpt(ids, position_ids=pos[None]).logits[:, :-1]
    return math.exp(torch.nn.functional.cross_entropy(lo.flatten(0, 1), ids[:, 1:].flatten()).item())
res = {'normal': ppl()}
gpt.transformer.wpe.weight.data = E.mean(0, keepdim=True).expand_as(E).clone(); res['one mean vector for every place'] = ppl()
gpt.transformer.wpe.weight.data = E[torch.cat([torch.randperm(512), torch.arange(512, 1024)])].clone(); res['vectors in a random order'] = ppl()
gpt.transformer.wpe.weight.data = E
for k in (1, 100, 400):      # the same text, every number of the place k higher
    at = torch.arange(512) + k; res[f'places moved by {k}'] = ppl(at)
    at[0] = 0; res[f'places moved by {k}, but the first token keeps place 0'] = ppl(at)
print('   perplexity on 16 x 512 tokens of WikiText-103:', {a: round(b, 1) for a, b in res.items()})
R['gpt2_perplexity'] = res

print('5. ALiBi, by hand')
m8 = [2.0 ** -(h + 1) for h in range(8)]
print('   slopes of 8 heads:', m8)
out = {}
for m in (0.5, 1 / 256):
    s = torch.tensor([2.0, 1.0, 1.0, 1.0]); gap = torch.tensor([3.0, 2.0, 1.0, 0.0])
    a = torch.softmax(s - m * gap, 0); out[m] = a.tolist()
    print(f'   slope {m:.4f}: scores', [round(v, 3) for v in (s - m * gap).tolist()], 'shares', [round(v, 2) for v in a.tolist()])
print('   no penalty: shares', [round(v, 2) for v in torch.softmax(torch.tensor([2.0, 1, 1, 1]), 0).tolist()])
R['alibi'] = {'slopes': m8, 'shares': {str(a): b for a, b in out.items()}, 'plain': torch.softmax(torch.tensor([2.0, 1, 1, 1]), 0).tolist()}
far = {g: [math.exp(-m * g) for m in m8] for g in (10, 100, 1000)}
print('   factor exp(-m*gap) at gap 10, 100, 1000:', {g: [f'{v:.1e}' for v in r] for g, r in far.items()})
R['alibi']['factor'] = far

print('6. the buckets of T5 (one direction, as in its decoder): 32 buckets, 128 places')
def bucket(n, buckets=32, far=128):
    half = buckets // 2
    return n if n < half else min(buckets - 1, half + int(math.log(n / half) / math.log(far / half) * (buckets - half)))
B = [bucket(n) for n in range(0, 200)]
spans = {}
for n, b in enumerate(B): spans.setdefault(b, [n, n])[1] = n
from transformers.models.t5.modeling_t5 import T5Attention
ref = T5Attention._relative_position_bucket(-torch.arange(200), bidirectional=False, num_buckets=32, max_distance=128).tolist()
print('   same as the library:', ref == B, ' spans:', spans)
R['t5'] = {'spans': spans, 'same_as_library': ref == B}
both = T5Attention._relative_position_bucket(torch.arange(-200, 201), bidirectional=True, num_buckets=32, max_distance=128).tolist()
Path(__file__).with_name('results').joinpath('part5_position.json').write_text(json.dumps(R, indent=1))

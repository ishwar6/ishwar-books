"""Checks around the first token of Qwen2.5-0.5B (same model and book as part3_sinks.py and part3_qwen.py).
  (a) the sink metric of Gu et al. (2024) exactly as in the paper: threshold for each piece and head, then the mean
  (b) is the key of the first token the same for any text? cosine between pieces
  (c) how many first tokens are enough: 0, 1, 2 and 4, with the same number of visible tokens
  (d) the three windows on the SAME words, long after the first token has left
  (e) inside a window, does any later token collect attention like a sink?
Writes results/part3_first.json."""
import json, math, os, re, time, urllib.request
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
logging.set_verbosity_error(); logging.disable_progress_bar()

NAME = 'Qwen/Qwen2.5-0.5B'
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(NAME)
t0 = time.time()
path = os.path.expanduser('~/.cache/gutenberg_1342.txt')
if not os.path.exists(path): urllib.request.urlretrieve('https://www.gutenberg.org/cache/epub/1342/pg1342.txt', path)
text = open(path, encoding='utf-8').read()
text = re.sub(r'\n{3,}', '\n\n', text.split('*** START OF', 1)[1].split('\n', 1)[1].split('*** END OF', 1)[0])
ids_all = tok(text, return_tensors='pt').input_ids[0][20000:]
OUT = {'model': NAME}


def rule(T, W, S=0):
    """True where query i may look at key j: inside the window, or one of the first S tokens."""
    i, j = torch.arange(T, device=dev)[:, None], torch.arange(T, device=dev)[None, :]
    return ((j <= i) & ((i - j < W) | (j < S)))[None, None]


model = AutoModelForCausalLM.from_pretrained(NAME, attn_implementation='eager', dtype=torch.float32).to(dev).eval()
L, H, G = model.config.num_hidden_layers, model.config.num_attention_heads, model.config.num_key_value_heads
d = model.config.hidden_size // H
# ---------------------------------------------------------------- (a), (b)
T, N, grab = 64, 64, {}
hooks = [m.self_attn.k_proj.register_forward_hook(lambda m, a, o, l=l: grab.__setitem__(l, o)) for l, m in enumerate(model.model.layers)]
with torch.no_grad(): out = model(ids_all[:T * N].view(N, T).to(dev), output_attentions=True)
for h in hooks: h.remove()
alpha = torch.stack([a[..., 0].mean(-1) for a in out.attentions])           # (L, N, H)
OUT['metric'] = {'eps': 0.3, 'per_piece_then_mean': (alpha > 0.3).float().mean().item(), 'mean_first': (alpha.mean(1) > 0.3).float().mean().item()}
print('a. sink metric of Gu et al., threshold 0.3: %.1f%% of the heads (threshold for each piece, then the mean)' % (100 * OUT['metric']['per_piece_then_mean']))


def likeness(x):                                                            # (N, G, d): mean cosine between two different pieces
    x = F.normalize(x, dim=-1).transpose(0, 1)
    c = x @ x.transpose(1, 2)
    return ((c.sum((1, 2)) - N) / (N * (N - 1))).mean().item()


first = [likeness(grab[l].view(N, T, G, d)[:, 0]) for l in range(L)]
other = [likeness(grab[l].view(N, T, G, d)[:, 32]) for l in range(L)]
OUT['key_cosine'] = {'first': first, 'token_33': other}
print('b. cosine between the keys of two texts, mean of layers 5 to %d: first token %.3f, token 33 %.3f; layer 1: %.3f and %.3f' % (L - 2, sum(first[4:L - 2]) / (L - 6), sum(other[4:L - 2]) / (L - 6), first[0], other[0]))
del out, alpha, grab

# ---------------------------------------------------------------- (e)
T, W, N = 1024, 128, 4
neg = torch.finfo(torch.float32).min
OUT['late_sink'] = {'T': T, 'W': W, 'pieces': N}
for name, mask in (('full', rule(T, T)), ('window', rule(T, W))):
    got = []
    with torch.no_grad():
        for n in range(N):
            o = model(ids_all[n * T:(n + 1) * T][None].to(dev), attention_mask=torch.zeros(T, T, device=dev).masked_fill(~mask[0, 0], neg)[None, None], output_attentions=True)
            A = sum(a[0].float().sum(0) for a in o.attentions) / (L * H)      # mean over all heads
            got.append(torch.stack([A[k:k + W, k].mean() for k in range(0, T - W)]).cpu())
            del o, A
    got = torch.stack(got)
    late = got[:, 2 * W:]
    OUT['late_sink'][name] = {'token_1': got[:, 0].mean().item(), 'late_largest': late.max().item(), 'late_mean': late.mean().item()}
    print('e. %-6s of the attention of the next %d queries, token 1 gets %.1f%%; the strongest token after token %d gets %.1f%%, a typical one %.1f%%' % (name, W, 100 * got[:, 0].mean(), 2 * W, 100 * late.max(), 100 * late.mean()))
del model
if dev == 'mps': torch.mps.empty_cache()

# ---------------------------------------------------------------- (c), (d)
model = AutoModelForCausalLM.from_pretrained(NAME, attn_implementation='sdpa', dtype=torch.float32).to(dev).eval()


@torch.no_grad()
def losses(T, N, mask):
    return torch.stack([F.cross_entropy(model(ids_all[n * T:(n + 1) * T][None].to(dev), attention_mask=mask).logits[0, :-1].float(), ids_all[n * T + 1:(n + 1) * T].to(dev), reduction='none').cpu() for n in range(N)])


OUT['first_tokens'] = {}
for B in (64, 256, 1024):
    row = {S: math.exp(losses(2048, 4, rule(2048, B - S, S))[:, 1023:].mean().item()) for S in (0, 1, 2, 4)}
    OUT['first_tokens'][B] = row
    print('c. %4d visible tokens, of them 0, 1, 2 or 4 first ones: perplexity ' % B + ', '.join('%.2f' % v for v in row.values()))
OUT['same_words'] = {}
for W in (64, 256, 1024, None):
    x = losses(4096, 4, rule(4096, W or 4096))
    r = [math.exp(x[:, a:b].mean().item()) for a, b in ((3071, 4095), (3071, 3583), (3583, 4095))]
    OUT['same_words'][str(W)] = r
    print('d. window %-5s tokens 3,072 to 4,095: perplexity %.1f (first half %.1f, second half %.1f)' % (W, *r))
OUT['seconds'] = time.time() - t0
json.dump(OUT, open('results/part3_first.json', 'w'), indent=1)
print('done in %.0f s' % OUT['seconds'])

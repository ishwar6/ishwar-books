"""The first token of Qwen2.5-0.5B: how many heads rest on it, how large its numbers are, and what happens when a window cuts it off.
  (a) the share of attention on token 1, head by head, and the sink metric of Gu et al. (2024)
  (b) the largest number in the hidden state of the first token, layer by layer (massive activations, Sun et al. 2024)
  (c) the length of its keys and values against those of the other tokens
  (d) perplexity as a function of the steps since the first token left the window
  (e) do other tokens grow such large numbers once the first token is hidden?
Writes results/part3_sinks.json. Same model and same book as part3_qwen.py."""
import json, math, os, re, time
os.environ['HF_HUB_DISABLE_PROGRESS_BARS'] = '1'
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, logging
logging.set_verbosity_error(); logging.disable_progress_bar()

NAME = 'Qwen/Qwen2.5-0.5B'
dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
tok = AutoTokenizer.from_pretrained(NAME)
t0 = time.time()
text = open(os.path.expanduser('~/.cache/gutenberg_1342.txt'), encoding='utf-8').read()
text = re.sub(r'\n{3,}', '\n\n', text.split('*** START OF', 1)[1].split('\n', 1)[1].split('*** END OF', 1)[0])
ids_all = tok(text, return_tensors='pt').input_ids[0][20000:]
OUT = {'model': NAME, 'text': 'Pride and Prejudice, the same place as in part3_qwen.py'}

# ---------------------------------------------------------------- (a), (b), (c): 64 pieces of 64 tokens
model = AutoModelForCausalLM.from_pretrained(NAME, attn_implementation='eager', dtype=torch.float32).to(dev).eval()
cfg = model.config
L, H, G, d = cfg.num_hidden_layers, cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
T, N = 64, 64
ids = ids_all[:T * N].view(N, T).to(dev)
grab = {}
hooks = [m.self_attn.k_proj.register_forward_hook(lambda m, a, o, l=l: grab.__setitem__(('k', l), o)) for l, m in enumerate(model.model.layers)]
hooks += [m.self_attn.v_proj.register_forward_hook(lambda m, a, o, l=l: grab.__setitem__(('v', l), o)) for l, m in enumerate(model.model.layers)]
with torch.no_grad():
    out = model(ids, output_attentions=True, output_hidden_states=True)
for h in hooks: h.remove()
A = torch.stack([a.float() for a in out.attentions])                       # (L, N, H, T, T)
score = A[..., 0].mean(-1).mean(1)                                         # mean over the queries 1..T and the pieces: (L, H)
later = A[..., 1:, 0].mean(-1).mean(1)                                     # the same without the first query, which can see only itself
OUT['sink'] = {'pieces': N, 'tokens': T, 'heads': L * H, 'metric_eps_0.3': (score > 0.3).float().mean().item(),
               'share_on_first_token_by_later_queries': later.mean().item(), 'by_layer': later.mean(1).tolist(),
               'heads_over_half': (later > 0.5).float().mean().item(), 'max_head': later.max().item(),
               'fair_share': sum(1 / (i + 1) for i in range(1, T)) / (T - 1)}
print('sink metric (threshold 0.3): %.1f%% of %d heads' % (100 * OUT['sink']['metric_eps_0.3'], L * H))
print('later queries give the first token %.1f%% of their attention on average (equal shares would give %.1f%%)' % (100 * OUT['sink']['share_on_first_token_by_later_queries'], 100 * OUT['sink']['fair_share']))
mass = []
for l, h in enumerate(out.hidden_states[:-1]):                             # the input of each layer
    first, rest = h[:, 0].abs(), h[:, 1:].abs()
    mass.append({'first_max': first.max(-1).values.mean().item(), 'rest_max_median': rest.max(-1).values.median().item(),
                 'rest_max_largest': rest.max().item(), 'median': h.abs().median().item(),
                 'dims': torch.topk(first.mean(0), 2).indices.tolist(), 'same_place': (first.argmax(-1) == first.argmax(-1)[0]).float().mean().item()})
OUT['massive'] = mass
for l in (0, 1, 2, 3, 4, 6, 12, 18, 23):
    m = mass[l]; print('input of layer %2d: largest number in token 1 %8.1f   in a typical other token %6.1f   median %.2f   places %s' % (l + 1, m['first_max'], m['rest_max_median'], m['median'], m['dims']))
norm = {}
for w in 'kv':
    first, rest = [], []
    for l in range(L):
        x = grab[(w, l)].view(N, T, G, d).norm(dim=-1)
        first.append(x[:, 0].mean().item()); rest.append(x[:, 1:].mean().item())
    norm[w] = {'first': first, 'rest': rest, 'ratio_mean_layers_5_on': sum(a / b for a, b in zip(first[4:], rest[4:])) / (L - 4)}
    print('length of the %s: first token / other tokens, mean of layers 5 to %d: %.2f' % ({'k': 'key', 'v': 'value'}[w], L, norm[w]['ratio_mean_layers_5_on']))
OUT['lengths'] = norm
# the part of the head's result that comes from token 1: |p1 v1| against |sum p v|
part = []
with torch.no_grad():
    for l in range(L):
        v = grab[('v', l)].view(N, T, G, d).repeat_interleave(H // G, 2).transpose(1, 2)   # (N, H, T, d)
        whole = (A[l] @ v)[:, :, 1:]
        from_first = A[l][:, :, 1:, :1] * v[:, :, :1]
        part.append((from_first.norm(dim=-1).mean() / (A[l][:, :, 1:].unsqueeze(-1) * v[:, :, None]).norm(dim=-1).sum(-1).mean()).item())
OUT['part_of_result_from_first'] = part
print('token 1 gives %.1f%% of the attention and %.1f%% of the summed length of p*v (mean of all layers)' % (100 * later.mean().item(), 100 * sum(part) / L))
del model, out, A, grab
if dev == 'mps': torch.mps.empty_cache()

# ---------------------------------------------------------------- (d) perplexity by steps since the first token left
model = AutoModelForCausalLM.from_pretrained(NAME, attn_implementation='sdpa', dtype=torch.float32).to(dev).eval()
T, N = 4096, 4
i, j = torch.arange(T, device=dev)[:, None], torch.arange(T, device=dev)[None, :]
edges = [0, 64, 256, 1024, 3072]
res = {}
with torch.no_grad():
    for W in (64, 256, 1024, None):
        mask = None if W is None else ((j <= i) & (i - j < W))[None, None]
        nll = torch.stack([F.cross_entropy(model(ids_all[n * T:(n + 1) * T][None].to(dev), attention_mask=mask).logits[0, :-1].float(), ids_all[n * T + 1:(n + 1) * T].to(dev), reduction='none').cpu() for n in range(N)])
        res[W] = nll.mean(0)                                               # nll[t]: the guess made from position t
        print('window', W, 'done', round(time.time() - t0), 's')
OUT['after_exit'] = {'T': T, 'pieces': N, 'steps': edges}
for W in (64, 256, 1024):
    row = []
    for a, b in zip(edges, edges[1:]):                                     # from position W on, token 1 is hidden
        lo, hi = W + a, min(W + b, T - 1)
        row.append([math.exp(res[W][lo:hi].mean().item()), math.exp(res[None][lo:hi].mean().item()), hi - lo])
    before = [math.exp(res[W][W // 2:W].mean().item()), math.exp(res[None][W // 2:W].mean().item())]
    OUT['after_exit'][W] = {'before': before, 'rows': row}
    print('window %4d: before %.1f | ' % (W, before[0]) + ' | '.join('%d-%d steps after: %.1f (full %.1f)' % (a, b, r[0], r[1]) for a, b, r in zip(edges, edges[1:], row)))

# ---------------------------------------------------------------- (e) tokens with a number above 500 at the input of layer 13
OUT['new_sinks'] = {'layer_input': 13, 'threshold': 500, 'T': T, 'pieces': N}
with torch.no_grad():
    for W in (None, 64, 256, 1024):
        mask = None if W is None else ((j <= i) & (i - j < W))[None, None]
        big = []
        for n in range(N):
            h = model.model(ids_all[n * T:(n + 1) * T][None].to(dev), attention_mask=mask, output_hidden_states=True).hidden_states[12][0]
            big.append((h.abs().max(-1).values > 500).nonzero().flatten().tolist())
        OUT['new_sinks'][str(W)] = big
        flat = [p for b in big for p in b if p > 0]
        print('window %-5s tokens with a number above 500: %s in each piece; the earliest after token 1 at %s' % (W, [len(b) for b in big], [next((p for p in b if p > 0), None) for b in big]))
        if W: print('             counted from the first token on, in steps of the window: ' + ', '.join('%d-%d: %d' % (a * W, (a + 1) * W, sum(a * W < p <= (a + 1) * W for p in flat)) for a in range(min(6, T // W))))
OUT['seconds'] = time.time() - t0
json.dump(OUT, open('results/part3_sinks.json', 'w'), indent=1)
print('done in %.0f s' % OUT['seconds'])

"""Induction heads: find them with repeated random tokens, look at one, and switch them off. And the size of the scores with and without QK normalisation.
Usage: python part1_heads.py   (writes results/part1_heads.json; CPU, 32-bit numbers)"""
import json, math, random, statistics
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

OUT = {}
SENTENCE = 'The cat sat on the mat because it was tired.'


def load(name):
    tok = AutoTokenizer.from_pretrained(name)
    return tok, AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32, attn_implementation='eager').eval()


def repeated(tok, n, half, seed=0):
    """n sequences: `half` random tokens, then the same tokens again. Only ordinary tokens, no control tokens."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(1000, 50000, (n, half), generator=g)
    return torch.cat([x, x], 1)


def losses(model, x, off=()):
    """Mean loss of the first and of the second copy. `off`: heads (layer, head) whose output is set to zero."""
    hooks = []
    layers = model.model.layers if hasattr(model, 'model') else model.transformer.h
    for l in {l for l, _ in off}:
        at = layers[l].self_attn if hasattr(layers[l], 'self_attn') else layers[l].attn
        out = at.o_proj if hasattr(at, 'o_proj') else at.c_proj
        heads = [h for m, h in off if m == l]; d = model.config.hidden_size // model.config.num_attention_heads
        def cut(mod, args, heads=heads, d=d):
            z = args[0].clone()
            for h in heads: z[..., h * d:(h + 1) * d] = 0
            return (z,)
        hooks.append(out.register_forward_pre_hook(cut))
    with torch.no_grad(): lp = torch.log_softmax(model(x).logits[:, :-1], -1)
    for h in hooks: h.remove()
    nll = -lp.gather(-1, x[:, 1:, None])[..., 0]; half = x.shape[1] // 2
    return nll[:, :half - 1].mean().item(), nll[:, half:].mean().item()      # predictions inside copy 1, and inside copy 2


def copying(model, x, heads):
    """What does a head write at a token of the second copy? Its piece of the output, scaled as by the final norm and read with the output matrix:
    the boost of the attended token's logit above the average token, and how often that token is among the 10 most raised of the whole vocabulary."""
    qwen = hasattr(model, 'model'); layers = model.model.layers if qwen else model.transformer.h; norm = model.model.norm if qwen else model.transformer.ln_f
    got, hooks, d = {}, [], model.config.hidden_size // model.config.num_attention_heads
    for l in {l for l, _ in heads}:
        out = layers[l].self_attn.o_proj if qwen else layers[l].attn.c_proj
        hooks.append(out.register_forward_pre_hook(lambda m, a, l=l: got.__setitem__(l, a[0])))
    hooks.append(norm.register_forward_pre_hook(lambda m, a: got.__setitem__('end', a[0])))
    with torch.no_grad(): model(x)
    for h in hooks: h.remove()
    end, T = got['end'], x.shape[1]; size = (end - (0 if qwen else end.mean(-1, keepdim=True))).pow(2).mean(-1, keepdim=True).sqrt()
    i = torch.arange(T // 2, T - 1); right = x[:, i + 1]; res = []
    for l, h in heads:
        out = layers[l].self_attn.o_proj if qwen else layers[l].attn.c_proj
        W = out.weight[:, h * d:(h + 1) * d].T if qwen else out.weight[h * d:(h + 1) * d]           # d x d_model
        with torch.no_grad(): w = (got[l][..., h * d:(h + 1) * d] @ W / size * norm.weight)[:, i] @ model.lm_head.weight.T
        b = w.gather(-1, right[..., None]) - w.mean(-1, keepdim=True); rank = (w > w.gather(-1, right[..., None])).sum(-1)
        res.append([l, h, b.mean().item(), (rank < 10).float().mean().item()])
    return res


def induction(name, n=16, half=50):
    tok, model = load(name); x = repeated(tok, n, half)
    with torch.no_grad(): att = torch.stack([a.float() for a in model(x, output_attentions=True).attentions])   # layers, batch, heads, T, T
    L, _, H, T, _ = att.shape
    i = torch.arange(half, T)
    score = att[:, :, :, i, i - half + 1].mean((1, 3))                       # to the token AFTER the earlier copy of this token
    same = att[:, :, :, i, i - half].mean((1, 3)); j = torch.arange(1, T)
    prev = att[:, :, :, j, j - 1].mean((1, 3))
    order = score.flatten().argsort(descending=True).tolist(); top = [divmod(k, H) for k in order]
    print(f'\n{name}: {L} layers x {H} heads, {n} sequences of 2 x {half} random tokens')
    print('   strongest induction heads:', [(l, h, round(score[l, h].item(), 2)) for l, h in top[:8]])
    print(f'   heads above 0.5: {(score > .5).sum().item()}, above 0.3: {(score > .3).sum().item()} of {L * H}; median {score.median():.4f}')
    ptop = [divmod(k, H) for k in prev.flatten().argsort(descending=True).tolist()[:3]]
    print('   strongest previous-token heads:', [(l, h, round(prev[l, h].item(), 2)) for l, h in ptop])
    base = losses(model, x); rng = random.Random(0); abl = {}
    for k in (1, 2, 4, 8, 16):
        cut = losses(model, x, top[:k])
        rest = []
        for _ in range(5):                                                    # random other heads of the whole model, none of the top 32
            rest.append(losses(model, x, rng.sample([divmod(c, H) for c in range(L * H) if divmod(c, H) not in top[:32]], k))[1])
        abl[k] = {'induction_copy1': cut[0], 'induction_copy2': cut[1], 'random_copy2': sum(rest) / 5, 'random_runs': rest}
        print(f'   without the top {k:2d}: loss of copy 2 {cut[1]:6.2f} (copy 1 {cut[0]:.2f}); without {k:2d} random other heads: {sum(rest) / 5:.2f}')
    print(f'   nothing removed: loss of copy 1 {base[0]:.2f}, of copy 2 {base[1]:.3f}')
    res = {'layers': L, 'heads': H, 'sequences': n, 'half': half, 'score': score.tolist(), 'top': [[l, h, score[l, h].item()] for l, h in top[:16]],
           'same_token_of_top': same[top[0]].item(), 'above_half': int((score > .5).sum()), 'above_03': int((score > .3).sum()), 'previous': [[l, h, prev[l, h].item()] for l, h in ptop],
           'loss': {'copy1': base[0], 'copy2': base[1]}, 'ablation': abl}
    strong = [t for t in order if score.flatten()[t] > .5]; cp = copying(model, x[:8], [divmod(k, H) for k in strong]); res['copying'] = cp
    print('   copying: boost of the attended logit, and share of places where it is among the 10 most raised:', [(l, h, round(b, 1), round(t, 2)) for l, h, b, t in cp])
    res['other_distances'] = {}                                                # a head that only looks a fixed number of places back would fail here
    for m in (30, 80):
        y = repeated(tok, 8, m, seed=1)
        with torch.no_grad(): at = torch.stack([a.float() for a in model(y, output_attentions=True).attentions])
        i = torch.arange(m, 2 * m); sc = at[:, :, :, i, i - m + 1].mean((1, 3)).flatten(); res['other_distances'][m] = [sc[k].item() for k in strong]
        print(f'   the same heads with lists of {m}: smallest score {min(res["other_distances"][m]):.2f}')
    # one readable pattern: eight common words in a random order, twice; and the running sentence, begun again
    words = ' river stone green seven paper lamp horse window'
    ids = tok(words + words, return_tensors='pt').input_ids
    l, h = top[0]
    with torch.no_grad(): a = model(ids, output_attentions=True).attentions[l][0, h]
    res['pattern'] = {'layer': l, 'head': h, 'tokens': [tok.decode([t]) for t in ids[0]], 'matrix': [[round(v, 4) for v in r] for r in a.tolist()]}
    ids = tok(SENTENCE + ' The cat', return_tensors='pt').input_ids
    with torch.no_grad(): o = model(ids, output_attentions=True)
    a = o.attentions[l][0, h, -1]; pr = torch.softmax(o.logits[0, -1], -1); nxt = pr.topk(3)
    res['sentence'] = {'tokens': [tok.decode([t]) for t in ids[0]], 'row': [round(v, 4) for v in a.tolist()], 'next': [[tok.decode([t]), p] for t, p in zip(nxt.indices.tolist(), nxt.values.tolist())]}
    with torch.no_grad(): p1 = torch.softmax(model(tok('The cat', return_tensors='pt').input_ids).logits[0, -1], -1)
    res['sentence']['p_sat_first_time'] = p1[ids[0, 2]].item()
    print('   second "cat" looks at:', sorted(zip(res['sentence']['row'], range(99), res['sentence']['tokens']), reverse=True)[:3], 'next:', res['sentence']['next'], 'first time p(sat) =', round(p1[ids[0, 2]].item(), 4))
    return res


OUT['induction'] = {n: induction(n) for n in ('Qwen/Qwen2.5-0.5B', 'gpt2')}


# ---- how large do the scores get? The same text, one model without and one with QK normalisation
def score_sizes(name):
    import importlib
    tok, model = load(name); c = model.config; d = getattr(c, 'head_dim', None) or c.hidden_size // c.num_attention_heads
    ids = tok(SENTENCE, return_tensors='pt').input_ids; got = []
    mod = importlib.import_module(type(model).__module__); old = mod.eager_attention_forward
    def spy(module, q, k, v, mask, **kw):
        k2 = mod.repeat_kv(k, module.num_key_value_groups); s = q @ k2.transpose(-1, -2) / math.sqrt(d); T = s.shape[-1]
        s = s[0][:, torch.ones(T, T, dtype=torch.bool).tril()]
        got.append([s.abs().max().item(), s.std().item(), q.norm(dim=-1).max().item(), k.norm(dim=-1).max().item()]); return old(module, q, k, v, mask, **kw)
    mod.eager_attention_forward = spy
    with torch.no_grad(): model(ids)
    mod.eager_attention_forward = old; assert len(got) == c.num_hidden_layers
    r = {'d': d, 'largest_per_layer': [g[0] for g in got], 'largest': max(g[0] for g in got), 'longest_q': max(g[2] for g in got), 'longest_k': max(g[3] for g in got)}
    a = model.model.layers[0].self_attn
    if hasattr(a, 'q_norm'): r['largest_gain_q'] = max(l.self_attn.q_norm.weight.abs().max().item() for l in model.model.layers); r['largest_gain_k'] = max(l.self_attn.k_norm.weight.abs().max().item() for l in model.model.layers)
    print(f'{name}: d = {d}, largest |score| after the division {r["largest"]:.1f}; median over layers {statistics.median(r["largest_per_layer"]):.1f};', {k: round(v, 1) for k, v in r.items() if k.startswith(('longest', 'largest_gain'))})
    return r
print()
OUT['score_size'] = {n: score_sizes(n) for n in ('Qwen/Qwen2.5-0.5B', 'Qwen/Qwen3-0.6B')}
q = torch.tensor([3., 4.]); rms = lambda x: x / x.pow(2).mean().sqrt()
OUT['qk_hand'] = {'q': q.tolist(), 'normal': rms(q).tolist(), 'ten_times': rms(10 * q).tolist()}
print(OUT['qk_hand'])
json.dump(OUT, open('results/part1_heads.json', 'w'), indent=1)

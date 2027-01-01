"""The equations of code/deepseek/part6.md (V4 attention, bytes per token, V4.1-Flash, Engram, mHC, FP4, Muon, DSpark).
The configs are the real config.json files in results/part6_configs/.   ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py p6"""
import itertools, json, math, pathlib
import numpy as np
import sympy as sp
from bench import eq, close

CFG = pathlib.Path(__file__).resolve().parent.parent / 'results/part6_configs'
V2 = 'https://arxiv.org/abs/2405.04434'
V4 = 'https://arxiv.org/abs/2606.19348'
V41 = 'https://arxiv.org/abs/2609.19969'
MHC = 'https://arxiv.org/abs/2512.24880'
HC = 'https://arxiv.org/abs/2409.19606'
SK67 = 'https://msp.org/pjm/1967/21-2/p14.xhtml'
ENGRAM = 'https://arxiv.org/abs/2601.07372'
CODE41 = 'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py'
DSPARK = 'https://arxiv.org/abs/2607.05147'
MX = 'https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf'
MIB = 1048576


def cfg(name):
    c = json.loads((CFG / f'{name}.json').read_text())
    return c.get('text_config', c)


def softmax(z, axis=0):
    e = np.exp(z - z.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)


def rms(v): return v / math.sqrt((v * v).mean())
def sigmoid(x): return 1 / (1 + math.exp(-x))


def stored(layers):
    """Bytes of a cache built entry by entry. layers: one list of (count, bytes of one number) for each layer."""
    return sum(n * b for layer in layers for n, b in layer)


# ---------------------------------------------------------------- bytes per token
@eq('kv-bytes', 'Bytes per token with a key and a value for each KV head', tex=[r'''\text{bytes per token} = 2 \times L \times H_{kv} \times d_h \times b''', r'''2 \times 95 \times 8 \times 128 \times 2 = 389{,}120 \text{ bytes}'''],
    kind='paper', source='DeepSeek-V2, Table 1, GQA row (elements); we multiply by the bytes', url=V2,
    matters='Without this count nobody sees that the memory of context, not arithmetic, limits long prompts.',
    at='what-one-token-of-context-costs', main=True)
def _():
    def build(L, H, d, b):          # fill arrays of the right type and ask them for their size
        t = {2: np.float16, 4: np.float32}[b]
        return sum(np.zeros(d, t).nbytes for _ in range(L) for _ in range(H) for _ in ('key', 'value'))
    close(build(2, 1, 4, 2), 32, 0)
    close(10 * build(2, 1, 4, 2), 320, 0)
    c = cfg('deepseek-llm-67b-base')
    L, H, d = c['num_hidden_layers'], c['num_key_value_heads'], c['hidden_size'] // c['num_attention_heads']
    assert (L, H, d) == (95, 8, 128)
    close(build(L, H, d, 2), 389120, 0)
    close(build(1, H, d, 2), 4096, 0)


@eq('mla-bytes', 'Bytes per token with one shared latent', tex=[r'''\text{bytes per token} = L \times (d_c + d_r) \times b''', r'''61 \times (512 + 64) \times 2 = 70{,}272 \text{ bytes}'''],
    kind='paper', source='DeepSeek-V2, Table 1, MLA row (elements); we multiply by the bytes', url=V2,
    matters='One latent for all heads makes the entry 5.5 times smaller than in the 67B model.',
    at='what-one-token-of-context-costs')
def _():
    c = cfg('DeepSeek-V3')
    L, dc, dr = c['num_hidden_layers'], c['kv_lora_rank'], c['qk_rope_head_dim']
    per = sum(np.zeros(dc, np.float16).nbytes + np.zeros(dr, np.float16).nbytes for _ in range(L))
    close(per, 70272, 0)
    close(389120 / per, 5.5, 0.05)


@eq('cache-size', 'The cache of a whole conversation', tex=r'''\text{cache} = \text{bytes per token} \times N''',
    kind='count', source='our count', url='',
    matters='The cache grows with every token, so one long conversation can fill a whole GPU.',
    at='what-70272-bytes-means-at-one-million-tokens')
def _():
    def grow(per, n):
        total = 0
        for _ in range(n): total += per
        return total
    close(grow(32, 10), 320, 0)
    close(grow(70272, 131072) / 1e9, 9.21, 0.005)
    close(grow(70272, MIB) / 1e9, 73.69, 0.005)
    close(grow(890, MIB) / 1e9, 0.93, 0.005)
    close(48068 * MIB / 1e9, 50.40, 0.005)
    close(389120 * MIB / 1e9, 408.02, 0.005)


@eq('v32-bytes', 'Bytes per token of V3.2 with the indexer key', tex=r'''61 \times (656 + 132) = 48{,}068 \text{ bytes}''',
    kind='count', source='our count from the FlashMLA README layout and config.json', url='https://github.com/deepseek-ai/FlashMLA/tree/ba89a3466e9470ad08ab39738d4e7bb66989e1e7',
    matters='Sparse reading does not make the store smaller: V3.2 still keeps every token.',
    at='what-70272-bytes-means-at-one-million-tokens')
def _():
    c = cfg('DeepSeek-V3.2')
    main = [(512, 1), (64, 2), (4, 4)]                # FP8 latent, BF16 position, four FP32 scales
    index = [(c['index_head_dim'], 1), (1, 4)]        # FP8 key and one FP32 scale
    close(stored([main]), 656, 0); close(stored([index]), 132, 0)
    close(stored([main + index] * c['num_hidden_layers']), 48068, 0)


# ---------------------------------------------------------------- compressed entries
def compress(Za, Zb, Ca, Cb, B, m, i):
    """Entry i of CSA, straight from equations 11 and 12, with the first group padded as the paper says."""
    own, prev = slice(m * i, m * (i + 1)), slice(m * (i - 1), m * i)
    zb = Zb[prev] if i else np.full_like(Zb[:m], -np.inf)
    cb = Cb[prev] if i else np.zeros_like(Cb[:m])
    z = np.concatenate([Za[own], zb]) + B
    S = np.exp(z) / np.exp(z).sum(0)
    return S, (S * np.concatenate([Ca[own], cb])).sum(0)


@eq('csa-weights', 'Softmax weights of the tokens in one compressed entry', tex=r'''S_j = \frac{e^{Z_j + B_j}}{\sum_{k=1}^{2m} e^{Z_k + B_k}}''',
    kind='paper', source='DeepSeek-V4, Eq. 11', url=V4,
    matters='A plain average would give a comma the same share of the entry as a name.',
    at='csa-step-by-step')
def _():
    Z = np.array([[0.], [math.log(3)], [0.], [0.]])
    S, _ = compress(np.vstack([np.zeros((2, 1)), Z[:2]]), np.vstack([Z[2:], np.zeros((2, 1))]),
                    np.zeros((4, 1)), np.zeros((4, 1)), 0., 2, 1)
    for got, want in zip(S[:, 0], (1 / 6, 1 / 2, 1 / 6, 1 / 6)): close(got, want, 1e-12)
    r = np.random.default_rng(0)
    Za, Zb, C = (r.normal(size=(12, 5)) for _ in range(3)); B = r.normal(size=(8, 5))
    S, _ = compress(Za, Zb, C, C, B, 4, 2)
    assert (S > 0).all() and np.allclose(S.sum(0), 1)           # each channel has its own weights
    shifted, _ = compress(Za + 7, Zb + 7, C, C, B, 4, 2)
    assert np.allclose(S, shifted)                              # only differences between scores count
    S0, _ = compress(Za, Zb, C, C, B, 4, 0)
    assert (S0[4:] == 0).all() and np.allclose(S0[:4].sum(0), 1)   # the first entry has no previous group


@eq('csa-entry', 'One compressed entry as a weighted sum of 2m tokens', tex=r'''C^{\text{Comp}}_i = \sum_{j \in \text{own } m} S^a_j \odot C^a_j \; + \sum_{j \in \text{previous } m} S^b_j \odot C^b_j''',
    kind='paper', source='DeepSeek-V4, Eq. 12', url=V4,
    matters='Eight tokens shape each entry, but only one entry is stored for every four.',
    at='csa-step-by-step')
def _():
    Za = np.array([[0.], [0.], [0.], [math.log(3)]]); Zb = np.zeros((4, 1))
    Ca = np.array([[0.], [0.], [4.], [8.]]); Cb = np.array([[2.], [6.], [0.], [0.]])
    close(compress(Za, Zb, Ca, Cb, 0., 2, 1)[1][0], 6, 1e-12)
    r = np.random.default_rng(1); n, m = 24, 4
    Za, Zb, Ca, Cb = (r.normal(size=(n, 3)) for _ in range(4)); B = r.normal(size=(8, 3))
    entry = lambda Ca, Cb, i: compress(Za, Zb, Ca, Cb, B, m, i)[1]
    for t in range(n):                                         # which entries does token t reach?
        Ca2, Cb2 = Ca.copy(), Cb.copy(); Ca2[t] += 1; Cb2[t] += 1
        hit = [i for i in range(n // m) if not np.allclose(entry(Ca, Cb, i), entry(Ca2, Cb2, i))]
        assert hit == [i for i in (t // m, t // m + 1) if i < n // m]
    for i in range(1, n // m):                                 # a mix never leaves the range of what it mixes
        pool = np.concatenate([Ca[m * i:m * i + m], Cb[m * i - m:m * i]])
        e = entry(Ca, Cb, i); assert (e <= pool.max(0)).all() and (e >= pool.min(0)).all()
    close(MIB / 4, 262144, 0); close(MIB / 128, 8192, 0)


# ---------------------------------------------------------------- the attention details of V4
def sink(s, z): return np.exp(s) / (np.exp(z) + np.exp(s).sum())


@eq('attention-sink', 'Attention weights with a sink', tex=r'''a_j = \frac{e^{s_j}}{e^{z} + \sum_k e^{s_k}}''',
    kind='paper', source='DeepSeek-V4, Eq. 27; the sink idea is from Xiao et al. (2023)', url=V4,
    matters='Without the sink a head must hand out all its attention, also when nothing is relevant.',
    at='the-window-and-why-it-is-needed')
def _():
    a = sink(np.zeros(2), math.log(2))
    close(a[0], 1 / 4, 1e-12); close(a.sum(), 1 / 2, 1e-12)
    s = np.random.default_rng(2).normal(size=9)
    # the sink is the same as one extra entry with score z and value 0
    assert np.allclose(sink(s, 0.7), softmax(np.append(s, 0.7))[:-1])


@eq('sink-total', 'The total attention of a head with a sink', tex=r'''\sum_j a_j = \frac{T}{T + e^{z}}''',
    kind='derived', source='our sum of DeepSeek-V4, Eq. 27', url=V4,
    matters='The total can fall to almost zero, so a head with nothing to say adds no noise.',
    at='the-window-and-why-it-is-needed')
def _():
    r = np.random.default_rng(3)
    for _ in range(200):
        s, z = r.normal(size=6), r.normal() * 3; T = sum(math.exp(x) for x in s)
        close(sink(s, z).sum(), T / (T + math.exp(z)), 1e-12)
        assert 0 < sink(s, z).sum() < 1
    assert sink(np.full(6, -12.), 0.).sum() < 1e-4 and sink(np.zeros(6), -40.).sum() > 1 - 1e-12


def turn(v, p):
    """RoPE at position p: each pair of numbers turns by its own angle."""
    w = v.reshape(-1, 2); th = p / 10000 ** (np.arange(len(w)) / len(w)); c, s = np.cos(th), np.sin(th)
    return np.stack([c * w[:, 0] - s * w[:, 1], s * w[:, 0] + c * w[:, 1]], 1).ravel()


@eq('turn-back', 'Turning the output back leaves only distances', tex=r'''R(-i) \sum_j a_j \, R(p_j) \, v_j = \sum_j a_j \, R(p_j - i) \, v_j''',
    kind='derived', source='our equation for the words of DeepSeek-V4, §2.3.3', url=V4,
    matters='Without the turn, the same pattern would give another output at another place in the text.',
    at='the-window-and-why-it-is-needed')
def _():
    r = np.random.default_rng(4); v = r.normal(size=(5, 64)); a = softmax(r.normal(size=5)); pos = np.array([3, 8, 9, 20, 31])
    def out(shift, back):
        o = sum(a[k] * turn(v[k], pos[k] + shift) for k in range(5))
        return turn(o, -(40 + shift)) if back else o
    right = sum(a[k] * turn(v[k], pos[k] - 40) for k in range(5))
    assert np.allclose(turn(turn(v[0], 4 * 3), -20), turn(v[0], -8))      # entry 3 of a CSA layer, query at token 20
    assert np.allclose(out(0, True), right)
    assert np.allclose(out(0, True), out(900, True))            # the same pattern 900 tokens later
    assert not np.allclose(out(0, False), out(900, False))      # not true without the turn


# ---------------------------------------------------------------- the bytes of V4 and V4.1
def grown(layers, n):
    """Bytes stored after n tokens when a layer writes one entry for each complete group of m tokens."""
    return sum((n // m) * e for e, m in layers)


@eq('v4-bytes', 'Bytes per token when one entry stands for m tokens', tex=r'''\text{bytes per token} = \sum_{\text{layers}} \frac{e_{\text{main}} + e_{\text{indexer}}}{m}''',
    kind='derived', source='our count; the total matches DeepSeek-V4.1-Flash, Figure 1', url=V41,
    matters='It shows that the CSA layers hold almost the whole cache, so the next model cuts there.',
    at='counting-the-bytes-of-v4', main=True)
def _():
    close(grown([(100, 4), (100, 50)], 10000) / 10000, 27, 1e-9)
    entry = stored([[(448, 1), (64, 2), (8, 1)]]); index = stored([[(128, .5), (128 / 32, 1)]])
    close(entry, 584, 0); close(index, 68, 0)
    def plan(name):
        c = cfg(name); ratios = c['compress_ratios'][:c['num_hidden_layers']]
        return [(entry + (index if m == 4 else 0), m) for m in ratios if m], ratios
    fl, rf = plan('DeepSeek-V4-Flash'); pro, rp = plan('DeepSeek-V4-Pro')
    assert (rf.count(0), rf.count(4), rf.count(128)) == (2, 21, 20) and (rp.count(4), rp.count(128)) == (30, 31)
    close(grown(fl, MIB) / MIB, 3514.25, 1e-9)
    close(grown(pro, MIB) / MIB, 5031, 0.5)
    close((entry + index) / 4, 163, 0); close(entry / 128, 4.5625, 0)
    close(48068 / 3514.25, 13.68, 0.005); close(48068 / 5031.4375, 9.55, 0.005)
    n = 1000003                                                  # any length: only the unfinished group is missing
    assert 0 <= 3514.25 * n - grown(fl, n) <= sum(e for e, _ in fl)
    close(3514.25 / stored([[(2 * 8 * 128, 2)]] * 43) * 100, 2.0, 0.05)
    close(128 * 43 * entry, 3214336, 0)


@eq('v41-bytes', 'Bytes per token when only the Full layers store', tex=r'''\text{bytes per token} = \sum_{\text{Full layers}} \frac{e_{\text{main}} + e_{\text{indexer}}}{m}''',
    kind='derived', source='our count; the total matches DeepSeek-V4.1-Flash, Figure 1', url=V41,
    matters='Four storing layers of forty make the cache four times smaller than that of V4-Flash.',
    at='counting-the-bytes-of-v41')
def _():
    c = cfg('DeepSeek-V4.1-Flash')
    main = stored([[(512, .5), (512 / 16, 1)]]); index = 128 * .5 + 128 / 32
    close(main, 288, 0)
    assert c['kv_source_layer_ids'] == [2, 8, 14, 20]
    full = [(main + index, c['compress_ratios'][l]) for l in c['kv_source_layer_ids']]
    close(grown(full, MIB) / MIB, 890, 0)
    assert [e / m for e, m in full] == [178, 178, 178, 356]
    close(389120 / 890, 437.2, 0.05); close(3514.25 / 890, 3.95, 0.005)
    close(40 * 128 * 528, 2703360, 0)


@eq('ced-passes', 'Layer passes to read a prompt with the causal encoder-decoder', tex=r'''N \times L \quad \longrightarrow \quad N \times \frac{L}{2} + \min(N, n_{\text{win}}) \times \frac{L}{2}''',
    kind='paper', source='DeepSeek-V4.1-Flash, §2.2, page 9', url=V41,
    matters='An agent reads far more than it writes, so half the reading work is a large saving.',
    at='the-causal-encoder-decoder')
def _():
    def passes(N, L, w):                       # walk over the grid: which (token, layer) pairs must run?
        return sum(1 for t in range(N) for l in range(L) if l < L // 2 or t >= N - w)
    close(passes(10, 4, 2), 24, 0); close(passes(10, 4, 10), 40, 0)
    for N, L, w in ((500, 40, 128), (129, 6, 7), (64, 40, 128), (5, 8, 5)): close(passes(N, L, w), N * L / 2 + min(N, w) * L / 2, 0)
    close(passes(64, 40, 128), 2560, 0)        # a prompt inside the window saves nothing
    big = 100000 * 40 / 2 + 128 * 40 / 2
    close(big, 2002560, 0); close(big / (100000 * 40), 0.5, 1e-3)


# ---------------------------------------------------------------- Engram
@eq('hash-collision', 'The chance to share a table row with another phrase', tex=r'''P(\text{share a row}) = 1 - \left(1 - \frac{1}{M}\right)^{n-1}''',
    kind='standard', source='the birthday count for one item', url='https://en.wikipedia.org/wiki/Birthday_problem',
    matters='One table mixes up half of the phrases in a tight table; a second one separates almost all.',
    at='go-deeper-engram-memory-you-look-up')
def _():
    same = lambda n, M: 1 - (1 - 1 / M) ** (n - 1)
    hits = [any(x == row[0] for x in row[1:]) for row in itertools.product(range(4), repeat=3)]
    close(sum(hits) / len(hits), same(3, 4), 1e-12); close(same(3, 4), 0.44, 0.005)     # all 64 placements
    close(same(50000, 65537), 0.534)
    r = np.random.default_rng(5); rows = r.integers(0, 65537, 50000)
    close((np.bincount(rows, minlength=65537)[rows] > 1).mean(), 0.534, 0.01)
    close(65537 ** 2 / 50000, 86000, 500)
    close(((3 * 3) ^ (2 * 5)) % 7, 3, 0)


@eq('engram-gate', 'The gate that decides how much of the memory passes', tex=r'''\alpha_t = \sigma\!\left(\frac{\text{RMSNorm}(h_t)^\top \, \text{RMSNorm}(k_t)}{\sqrt{d}}\right)''',
    kind='paper', source='Engram, Eq. 4; the division by the root of d is from Vaswani et al. (2017)', url=ENGRAM,
    matters='The looked-up fact ignores context, so without a gate it would also enter where it is wrong.',
    at='go-deeper-engram-memory-you-look-up')
def _():
    def score(h, k): return float(rms(h) @ rms(k)) / math.sqrt(len(h))
    r = np.random.default_rng(6); h = r.normal(size=16)
    close(score(h, h), 4, 1e-9); close(sigmoid(score(h, h)), 0.982); close(sigmoid(score(h, -h)), 0.018)
    for d in (16, 256, 4096):
        s = np.array([score(r.normal(size=d), r.normal(size=d)) for _ in range(6000)])
        close(math.sqrt((s * s).mean()), 1, 0.04)                 # typical size 1 for every d
        assert np.abs(s).max() <= math.sqrt(d)                    # and never above the root of d
    close(math.sqrt(5120), 71.6, 0.05)


@eq('engram-gate-code', 'The softer gate in the released code', tex=r'''\alpha_t = \sigma\!\left(\text{sign}(s)\sqrt{|s|}\right)''',
    kind='paper', source='DeepSeek-V4.1-Flash, inference/model.py, class Engram', url=CODE41,
    matters='In a wide model the plain gate would be flat at its ends, so it could hardly learn.',
    at='go-deeper-engram-memory-you-look-up')
def _():
    g = lambda s: sigmoid(math.copysign(math.sqrt(abs(s)), s))
    close(g(4), 0.881); close(g(-4), 0.119); close(math.sqrt(math.sqrt(5120)), 8.5, 0.05)
    for s in np.linspace(-70, 70, 57): close(g(s) + g(-s), 1, 1e-12)
    close(math.sqrt(.25), .5, 0); assert g(.25) > sigmoid(.25)       # small scores count more
    for s in (2, 4, 30): assert g(s) < sigmoid(s) and g(-s) > sigmoid(-s)
    slope = lambda f, s: (f(s + 1e-4) - f(s - 1e-4)) / 2e-4
    assert slope(g, 30) > 1e6 * slope(sigmoid, 30)


# ---------------------------------------------------------------- hyper-connections
@eq('hc-update', 'The update of the residual streams', tex=r'''X_{l+1} = B_l X_l + C_l \, F_l(A_l X_l)''',
    kind='paper', source='DeepSeek-V4, Eq. 1; first in Hyper-Connections (Zhu et al., 2024), Eq. 2', url=V4,
    matters='One stream forces every layer to read and write the same place; several streams give it a choice.',
    at='hyper-connections-four-streams-instead-of-one', main=True)
def _():
    r = np.random.default_rng(7); n, d = 4, 6
    X, B, A, C = r.normal(size=(n, d)), r.normal(size=(n, n)), r.normal(size=(1, n)), r.normal(size=(n, 1))
    F = np.tanh
    # the released code writes it with explicit sums (hc_pre and hc_post); there comb is B transposed
    x = (A.T * X).sum(0); comb = B.T
    code = C * F(x)[None] + (comb[:, :, None] * X[:, None, :]).sum(0)
    assert np.allclose(B @ X + C @ F(A @ X), code) and (A @ X).shape == (1, d)
    X = np.array([[4.], [2.]])                     # the example of the article
    assert np.allclose(np.full((2, 2), .5) @ X + np.array([[1.], [.5]]) @ (2 * (np.array([[.5, .5]]) @ X)), [[9.], [6.]])
    one = np.ones((1, 1)); x1 = r.normal(size=(1, d))
    assert np.allclose(one @ x1 + one @ F(one @ x1), x1 + F(x1))      # one stream: the ordinary residual


@eq('hc-unroll', 'Two layers of hyper-connections written as one', tex=r'''X_{l+2} = B_{l+1} B_l X_l + B_{l+1} C_l F_l + C_{l+1} F_{l+1}''',
    kind='paper', source='mHC, Eq. 4 (for any number of layers)', url=MHC,
    matters='It shows that the old state meets a product of matrices, which can grow without limit.',
    at='why-unconstrained-mixing-explodes')
def _():
    r = np.random.default_rng(8); n, d, L = 4, 3, 9
    Bs = [r.normal(size=(n, n)) for _ in range(L)]; Out = [r.normal(size=(n, 1)) @ r.normal(size=(1, d)) for _ in range(L)]
    X0 = r.normal(size=(n, d))
    def run(L):
        X = X0
        for l in range(L): X = Bs[l] @ X + Out[l]
        return X
    assert np.allclose(run(2), Bs[1] @ Bs[0] @ X0 + Bs[1] @ Out[0] + Out[1])
    prod = lambda ms: np.linalg.multi_dot([np.eye(n), *ms[::-1], np.eye(n)])
    assert np.allclose(run(L), prod(Bs) @ X0 + sum(prod(Bs[l + 1:]) @ Out[l] for l in range(L)))


def gain(M): return np.abs(M.sum(1)).max()


@eq('mhc-gain', 'The gain of a mixing matrix', tex=r'''\text{gain}(M) = \max_i \Big| \sum_j M_{ij} \Big|''',
    kind='paper', source='mHC, §3.1, page 6 (in words)', url=MHC,
    matters='Each layer looks harmless alone; only the gain of the product shows the explosion.',
    at='why-unconstrained-mixing-explodes')
def _():
    H = np.array([[1.1, .1], [.1, 1.1]]); close(gain(H), 1.2, 1e-12)
    close(np.linalg.matrix_power(H, 40) @ np.ones(2) @ np.array([1, 0]), 1470, 0.5)
    r = np.random.default_rng(9)
    for _ in range(50):
        M = r.normal(size=(4, 4)); close(gain(M), np.abs(M @ np.ones(4)).max(), 1e-12)
        close(gain(M.T), np.abs(np.ones(4) @ M).max(), 1e-12)      # the backward gain
    M = np.array([[100., -100], [0, 0]]); assert gain(M) == 0 and np.abs(M @ [1, -1]).max() == 200   # a sign, no limit
    last = []                                                      # the table of the article, layer 120
    for seed in range(5):
        r, P = np.random.default_rng(seed), np.eye(4)
        for _ in range(120): P = (np.eye(4) + .2 * r.standard_normal((4, 4))) @ P
        last.append(max(gain(P), gain(P.T)))
    close(np.median(last), 210.6, 0.05); close(max(last), 420.5, 0.05)


# ---------------------------------------------------------------- doubly stochastic matrices
def perm_mix(r, n, k=6):
    """An exactly doubly stochastic matrix: a random weighted average of permutation matrices."""
    w = r.dirichlet(np.ones(k) * .5)
    return sum(a * np.eye(n)[r.permutation(n)] for a in w)


def sinkhorn(M, rounds):
    for _ in range(rounds):
        M = M / M.sum(0, keepdims=True); M = M / M.sum(1, keepdims=True)
    return M


@eq('doubly-stochastic', 'The constraint on the mixing matrix', tex=r'''B \mathbf{1} = \mathbf{1}, \qquad \mathbf{1}^\top B = \mathbf{1}^\top, \qquad B_{ij} \ge 0''',
    kind='paper', source='DeepSeek-V4, Eq. 2; mHC, Eq. 6', url=V4,
    matters='Without this constraint the bypass can amplify a signal hundreds of times over the depth.',
    at='the-constraint-doubly-stochastic-mixing', main=True)
def _():
    r = np.random.default_rng(10)
    for n in (2, 4, 8):
        for _ in range(100):
            B, x = perm_mix(r, n), r.normal(size=n)
            assert np.allclose(B.sum(1), 1) and np.allclose(B.sum(0), 1) and (B >= 0).all()
            close((B @ x).sum(), x.sum(), 1e-9)                    # the sum of the streams is kept
            assert (B @ x).max() <= x.max() + 1e-12 and (B @ x).min() >= x.min() - 1e-12


@eq('closed-product', 'A product of doubly stochastic matrices is doubly stochastic', tex=r'''(PQ)\mathbf{1} = P(Q\mathbf{1}) = P\mathbf{1} = \mathbf{1}''',
    kind='derived', source='our proof of a fact stated in DeepSeek-V4, §2.2, and mHC, §4.1', url=V4,
    matters='The promise for one layer becomes a promise for a stack of 120 layers.',
    at='the-constraint-doubly-stochastic-mixing')
def _():
    r = np.random.default_rng(11); P = np.eye(4)
    for depth in range(1, 121):
        P = perm_mix(r, 4) @ P
        assert np.allclose(P @ np.ones(4), 1) and np.allclose(np.ones(4) @ P, 1) and (P >= 0).all()
        assert np.linalg.norm(P, 2) <= 1 + 1e-12
    x = np.array([3., -1, 2, 0]); assert np.allclose(P @ x, 1, atol=1e-3)     # the streams end at their mean


@eq('no-longer', 'A doubly stochastic matrix never makes a signal longer', tex=r'''\sum_i y_i^2 \;\le\; \sum_i \sum_j B_{ij} x_j^2 \;=\; \sum_j x_j^2 \sum_i B_{ij} \;=\; \sum_j x_j^2''',
    kind='derived', source='our proof of a fact stated in DeepSeek-V4, §2.2, and mHC, §4.1', url=V4,
    matters='It says why both sums are needed: rows alone still let a signal grow.',
    at='the-constraint-doubly-stochastic-mixing')
def _():
    r = np.random.default_rng(12)
    for _ in range(500):
        n = int(r.integers(2, 7)); B, x = perm_mix(r, n), r.normal(size=n) * 5
        y, mid = B @ x, sum(B[i, j] * x[j] ** 2 for i in range(n) for j in range(n))
        assert (y * y).sum() <= mid + 1e-9; close(mid, (x * x).sum(), 1e-8)
        close(mid - (y * y).sum(), sum(B[i] @ (x - y[i]) ** 2 for i in range(n)), 1e-8)   # the gap is a variance
    close((4 + 2) ** 2 / 4, 9, 0); close((16 + 4) / 2, 10, 0)
    rows_only = np.zeros((4, 4)); rows_only[:, 0] = 1              # every row sums to 1, the columns do not
    close(np.linalg.norm(rows_only @ np.array([1., 0, 0, 0])), 2, 1e-12)
    y = sinkhorn(np.array([[1., 3], [1, 1]]), 20) @ np.array([4., 2])
    close((y * y).sum(), 18.14, 0.005); close(y[0] ** 2, 7.46, 0.005); close(y[1] ** 2, 10.68, 0.005)


@eq('mix-example', 'Mixing two streams keeps their mean', tex=r'''\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix} \begin{pmatrix} 4 \\ 2 \end{pmatrix} = \begin{pmatrix} 2.732 \\ 3.268 \end{pmatrix}''',
    kind='count', source='our example', url='',
    matters='The streams exchange content, but the total signal on the bypass stays the same.',
    at='the-constraint-doubly-stochastic-mixing')
def _():
    y = sinkhorn(np.array([[1., 3], [1, 1]]), 20) @ np.array([4., 2])
    close(y[0], 2.732); close(y[1], 3.268); close(y.mean(), 3, 1e-9)


@eq('sinkhorn', 'The Sinkhorn-Knopp loop', tex=r'''M^{(0)} = \exp(\tilde B), \qquad M^{(t)} = T_r\big(T_c(M^{(t-1)})\big), \qquad B = M^{(20)}''',
    kind='paper', source='DeepSeek-V4, Eq. 8; mHC, Eq. 9; the algorithm is Sinkhorn and Knopp (1967)', url=V4,
    matters='A network can output any numbers; this loop turns them into a matrix that cannot explode.',
    at='getting-a-doubly-stochastic-matrix-sinkhorn-knopp', main=True)
def _():
    E = np.array([[1., 3], [1, 1]]); c = E / E.sum(0)
    assert np.allclose(c, [[.5, .75], [.5, .25]]) and np.allclose(c.sum(1), [1.25, .75])
    m1 = sinkhorn(E, 1); assert np.allclose(m1, [[.4, .6], [2 / 3, 1 / 3]]); close(m1.sum(0)[0], 1.067)
    r = np.random.default_rng(13)
    for _ in range(100):
        E = np.exp(r.normal(size=(4, 4))); M = sinkhorn(E, 400)
        assert np.allclose(M.sum(0), 1) and np.allclose(M.sum(1), 1)
        u, v = r.uniform(.1, 9, 4), r.uniform(.1, 9, 4)            # one limit: scaling the start changes nothing
        assert np.allclose(sinkhorn(u[:, None] * E * v, 400), M)
        ratio = M / E; assert np.allclose(ratio * ratio[0, 0], np.outer(ratio[:, 0], ratio[0]))   # B = D1 E D2
        assert np.allclose(sinkhorn(E, 20).sum(1), 1, atol=1e-14)   # rows are divided last, so they are exact


@eq('sinkhorn-limit', 'The limit of the 2 x 2 example', tex=r'''\frac{p^2}{(1-p)^2} = \frac13 \quad\Rightarrow\quad \frac{p}{1-p} = \frac{1}{\sqrt3} \quad\Rightarrow\quad p = \frac{1}{1 + \sqrt3} = 0.366''',
    kind='derived', source='our derivation, from the scaling form of Sinkhorn and Knopp (1967)', url=SK67,
    matters='The answer can be checked without the loop, so an error in the loop would show.',
    at='getting-a-doubly-stochastic-matrix-sinkhorn-knopp')
def _():
    p = sp.symbols('p', positive=True)
    sol = [s for s in sp.solve(sp.Eq(3 * p ** 2, (1 - p) ** 2), p) if s < 1]
    assert len(sol) == 1 and sp.simplify(sol[0] - 1 / (1 + sp.sqrt(3))) == 0
    M = np.array([[1., 3], [1, 1]]); close(float(sol[0]), 0.366)
    for _ in range(30):
        M = M / M.sum(0); close(M[0, 0] * M[1, 1] / (M[0, 1] * M[1, 0]), 1 / 3, 1e-12)
        M = M / M.sum(1, keepdims=True); close(M[0, 0] * M[1, 1] / (M[0, 1] * M[1, 0]), 1 / 3, 1e-12)
    close(M[0, 0], float(sol[0]), 1e-12)


@eq('sinkhorn-speed', 'How fast the error of Sinkhorn-Knopp shrinks', tex=r'''\varepsilon_{\text{new}} \approx (1 - 2p)^2 \, \varepsilon''',
    kind='derived', source='our derivation for a symmetric 2 x 2 limit', url=SK67,
    matters='When a matrix is close to a plain copy, 20 rounds leave a visible error.',
    at='getting-a-doubly-stochastic-matrix-sinkhorn-knopp')
def _():
    r = np.random.default_rng(14)
    for _ in range(40):
        E = np.exp(r.normal(size=(2, 2)) * 1.5); p = sinkhorn(E, 5000)[0, 0]
        err = lambda t: abs(sinkhorn(E, t).sum(0)[0] - 1)
        t = next(t for t in range(1, 900) if err(t) < 1e-4)
        if err(t) > 1e-9: close(err(t + 1) / err(t), (1 - 2 * p) ** 2, 1e-3)
    e, p = sp.symbols('e p'); r1 = p / (1 + e) + (1 - p) / (1 - e)
    assert sp.expand(sp.series(r1, e, 0, 2).removeO() - (1 + (1 - 2 * p) * e)) == 0
    q = 1 / (1 + math.sqrt(3)); close((1 - 2 * q) ** 2, 0.072); close(1 / (1 - 2 * q) ** 2, 14, 0.1)
    slow = np.array([[100., 3], [1, 100]]); p = sinkhorn(slow, 5000)[0, 0]
    close(p, 0.983); close((1 - 2 * p) ** 2, 0.93, 0.005); close(abs(sinkhorn(slow, 20).sum(0) - 1).max(), 0.005)


# ---------------------------------------------------------------- weights, optimizer, drafter
@eq('fp4-bytes', 'Bytes of weights in MXFP4', tex=r'''\text{bytes} = P \times \frac{4.25}{8}''',
    kind='derived', source='our count from the MXFP4 format of the OCP MX specification', url=MX,
    matters='The experts are most of the model, so half the bits make almost half the files.',
    at='fp4-expert-weights')
def _():
    def size(P): return sum(32 // 2 + 1 for _ in range(P // 32))   # blocks of 16 bytes of values and one scale
    close(size(32), 17, 0)
    c = cfg('DeepSeek-V4-Flash')
    P = c['num_hidden_layers'] * c['n_routed_experts'] * 3 * c['hidden_size'] * c['moe_intermediate_size']
    close(P / 1e9, 277.0, 0.05); close(P // 32 * 17, P * 4.25 / 8, 0); close(P // 32 * 17 / 1e9, 147.2, 0.05)
    mtp = 256 * 3 * 4096 * 2048; close(mtp / 1e9, 6.44, 0.005); close(mtp // 32 * 17 / 1e9, 3.4, 0.05)
    close(284 * 2, 568, 0)


FAST, FINE = (3.4445, -4.7750, 2.0315), (2, -1.5, .5)
def ns(M, k): a, b, c = k; G = M @ M.T; return a * M + b * G @ M + c * G @ G @ M
def scalar(s, k): return k[0] * s + k[1] * s ** 3 + k[2] * s ** 5


@eq('newton-schulz', 'The matrix polynomial inside Muon', tex=r'''M_k = a M_{k-1} + b \, (M_{k-1} M_{k-1}^\top) M_{k-1} + c \, (M_{k-1} M_{k-1}^\top)^2 M_{k-1}''',
    kind='paper', source='DeepSeek-V4, Eq. 28; Muon is from Jordan et al. (2024)', url=V4,
    matters='Without it, a few strong directions of the gradient take almost the whole training step.',
    at='muon-equal-steps-in-every-direction')
def _():
    r = np.random.default_rng(15)
    for shape in ((6, 6), (5, 9), (9, 5)):
        M = r.normal(size=shape); U, S, Vt = np.linalg.svd(M, full_matrices=False)
        X = M / np.linalg.norm(M); assert np.linalg.norm(X, 2) <= 1
        s = S / np.linalg.norm(M); assert s.min() > 1e-3
        for step in range(10): X = ns(X, FAST if step < 8 else FINE)
        assert np.abs(X - U @ Vt).max() < 1e-3                     # the directions stay, every strength is 1


@eq('strength-rule', 'What one Muon polynomial step does to one strength', tex=r'''s \;\rightarrow\; a s + b s^3 + c s^5''',
    kind='derived', source='our step from DeepSeek-V4, Eq. 28, with the singular value decomposition', url=V4,
    matters='It turns a matrix formula into one small rule that you can check with a calculator.',
    at='muon-equal-steps-in-every-direction')
def _():
    r = np.random.default_rng(16)
    for k in (FAST, FINE):
        U, S, Vt = np.linalg.svd(r.normal(size=(5, 7)), full_matrices=False); S = S / S.max()
        assert np.allclose(ns(U @ np.diag(S) @ Vt, k), U @ np.diag(scalar(S, k)) @ Vt)
    close(scalar(.1, FAST), 0.3397, 5e-5)
    s = np.geomspace(1e-3, 1, 200001)
    for _ in range(8): s = scalar(s, FAST)
    close(s.min(), 0.68, 0.005); close(s.max(), 1.13, 0.005)
    e = sp.symbols('e'); f = sp.expand(2 * (1 + e) - sp.Rational(3, 2) * (1 + e) ** 3 + sp.Rational(1, 2) * (1 + e) ** 5)
    assert [f.coeff(e, i) for i in range(3)] == [1, 0, sp.Rational(1, 2)]        # 1 stays, slope 0, then e^2 / 2
    assert scalar(0, FAST) == 0
    for _ in range(2): s = scalar(s, FINE)
    assert np.abs(s - 1).max() < 1e-3


def outcomes(cs):
    """Every way a draft can end: (accepted tokens, chance). It stops at the first refusal."""
    p = 1.
    for i, c in enumerate(cs): yield i, p * (1 - c); p *= c
    yield len(cs), p


@eq('prefix-survival', 'The chance that a draft survives up to a position', tex=r'''a_j = c_1 \times c_2 \times \cdots \times c_j''',
    kind='paper', source='DSpark, Algorithm 1, line 2', url=DSPARK,
    matters='A late guess is wasted when an early one fails, so its own confidence is not enough.',
    at='dspark-and-the-official-v4-releases')
def _():
    cs = [.9, .8, .7]
    for j in (1, 2, 3): close(sum(p for n, p in outcomes(cs) if n >= j), math.prod(cs[:j]), 1e-12)
    close(math.prod(cs), 0.504, 1e-9)


@eq('expected-accepted', 'The average number of accepted draft tokens', tex=r'''E[N] = \sum_{j=1}^{k} P(N \ge j) = a_1 + a_2 + \cdots + a_k''',
    kind='derived', source='our derivation; the sum is in DSpark, §3.2.2, page 8', url=DSPARK,
    matters='The scheduler needs this average to decide if a guess is worth its place in the batch.',
    at='dspark-and-the-official-v4-releases', main=True)
def _():
    out = list(outcomes([.9, .8, .7]))
    for (_, p), want in zip(out, (.1, .18, .216, .504)): close(p, want, 1e-9)
    close(sum(n * p for n, p in out), 2.124, 1e-9)
    r = np.random.default_rng(17)
    for _ in range(100):
        cs = r.random(int(r.integers(1, 8))); a = np.cumprod(cs)
        close(sum(n * p for n, p in outcomes(cs)), a.sum(), 1e-12); close(sum(p for _, p in outcomes(cs)), 1, 1e-12)
    # simulation with a real accept test: draft from q, keep with chance min(1, p/q)
    p, q = np.array([.5, .3, .2]), np.array([.2, .5, .3]); beta = np.minimum(p, q).sum()
    x = r.choice(3, p=q, size=(400000, 5)); keep = r.random(x.shape) < np.minimum(1, p[x] / q[x])
    close(np.cumprod(keep, 1).sum(1).mean(), sum(beta ** j for j in range(1, 6)), 0.01)


@eq('geometric-round', 'Tokens per round when every confidence is equal', tex=r'''1 + E[N] = 1 + c + c^2 + \cdots + c^k = \frac{1 - c^{k+1}}{1 - c}''',
    kind='standard', source='Leviathan et al. (2022), Eq. 1', url='https://arxiv.org/abs/2211.17192',
    matters='The sum has a ceiling, so longer drafts soon stop to help.',
    at='dspark-and-the-official-v4-releases')
def _():
    f = lambda c, k: (1 - c ** (k + 1)) / (1 - c)
    for c in np.linspace(.05, .95, 19):
        for k in (1, 5, 20): close(1 + sum(n * p for n, p in outcomes([c] * k)), f(c, k), 1e-9)
    close(f(.8, 5), 3.69, 0.005); close(.8 ** 6, 0.262); close(f(.8, 50), 5, 1e-3); assert f(.8, 50) < 5

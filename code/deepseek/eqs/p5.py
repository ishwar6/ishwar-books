"""The equations of code/deepseek/part5.md (NSA, DSA and V3.2). The costs are COUNTED: small attention programs run in plain
loops, and every multiply-add goes through one counter. The formula of the article is then compared with the count.
Sizes: inference/config_671B_v3.2.json of DeepSeek-V3.2-Exp.   ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py p5"""
import math
import numpy as np
from bench import eq, close

DSA = 'https://arxiv.org/abs/2512.02556'
NSA = 'https://arxiv.org/abs/2502.11089'
CODE = 'https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/model.py'
CONFIG = 'https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/inference/config_671B_v3.2.json'
LAYERS, HEADS, D_C, D_R, D_NOPE, D_V = 61, 128, 512, 64, 128, 128
IDX_HEADS, IDX_DIM, TOPK, L128 = 64, 128, 2048, 131072


# ---------------------------------------------------------------- a machine that counts
class Machine:
    """Every multiplication and addition of the programs below goes through one of these two loops."""
    def __init__(self): self.mul = self.add = 0

    def dot(self, a, b):
        total = 0.0
        assert len(a) == len(b)
        for x, y in zip(a, b):
            total += x * y; self.mul += 1; self.add += 1
        return total

    def mix(self, out, weight, v):              # out = out + weight * v
        assert len(out) == len(v)
        for i, y in enumerate(v):
            out[i] += weight * y; self.mul += 1; self.add += 1

    @property
    def macs(self):
        assert self.mul == self.add
        return self.mul


def softmax(z):
    e = np.exp(np.asarray(z, float) - np.max(z)); return e / e.sum()


def attend(m, queries, keys, values, chosen):
    """Attention of one token: queries[h] against keys[h][s], for the chosen s only. Returns one output for each head."""
    outs = []
    for h, q in enumerate(queries):
        a = softmax([m.dot(q, keys[h][s]) for s in chosen])
        out = [0.0] * len(values[h][0])
        for w, s in zip(a, chosen): m.mix(out, w, values[h][s])
        outs.append(out)
    return outs


def index_scores(m, w, q, k):                   # Eq. 1; the few w * ReLU steps are not part of the article's count
    return [sum(w[j] * max(0.0, m.dot(q[j], ks)) for j in range(len(w))) for ks in k]


def topk(scores, k): return sorted(sorted(range(len(scores)), key=lambda s: -scores[s])[:k])


def price(heads, key, value):
    """Multiply-adds for one (query, key) pair, counted by running one pair."""
    m = Machine(); one = [[1.0] * key] * heads
    attend(m, one, [[x] for x in one], [[[1.0] * value]] * heads, [0])
    return m.macs


def price_index(heads, dim):
    m = Machine(); index_scores(m, [1.0] * heads, [[1.0] * dim] * heads, [[1.0] * dim]); return m.macs


MQA, MHA, IDX = price(HEADS, D_C + D_R, D_C), price(HEADS, D_NOPE + D_R, D_V), price_index(IDX_HEADS, IDX_DIM)


def counted(t, k, c_idx, c_read):
    """The bill of one query that sees t tokens, added up token by token."""
    full = dsa = 0
    for s in range(t):
        full += c_read
        dsa += c_idx
        if s < k: dsa += c_read
    return full, dsa


# ================================================================ page 1
@eq('prefill-pairs', 'The number of (query, key) pairs in a prompt',
    tex=r'P(L) = 1 + 2 + \dots + L = \frac{L\,(L+1)}{2}',
    kind='standard', source='Arithmetic series; the pairs are counted from causal attention (Vaswani et al., 2017)', url='https://arxiv.org/abs/1706.03762',
    matters='Twice the prompt means about four times the attention work, so long prompts become the main cost.',
    at='prefill-the-pairs-grow-with-the-square', main=True)
def _():
    def count(L): return sum(1 for t in range(L) for s in range(L) if s <= t)
    for L in range(1, 60): assert count(L) == L * (L + 1) // 2
    assert count(4) == 10 and count(8) == 36
    assert all(a + b == 5 for a, b in zip([1, 2, 3, 4], [4, 3, 2, 1]))
    assert sum(range(1, L128 + 1)) == 8_590_000_128


@eq('price-of-a-pair', 'Multiply-adds for one pair, in the two forms of MLA',
    tex=r'''c_{\text{MQA}} = 128 \times (576 + 512) = 139{,}264
\qquad
c_{\text{MHA}} = 128 \times (192 + 128) = 40{,}960''',
    kind='count', source='Our count, with the sizes of the V3.2-Exp configuration file', url=CONFIG,
    matters='The two forms differ 3.4 times in price, so prefill and decode save different amounts with sparse attention.',
    at='the-real-numbers-for-deepseek-v3')
def _():
    assert (MQA, MHA) == (139_264, 40_960)
    assert price(2, 3, 2) == 10                                     # the check with small numbers
    # both forms give the same output: rebuild the keys (MHA), or move the matrices to the query and the output (MQA)
    r = np.random.default_rng(0); H, dc, dk, dv, dr, T = 3, 6, 4, 5, 2, 7
    uk, uv = r.normal(size=(H, dk, dc)), r.normal(size=(H, dv, dc)); c, kr = r.normal(size=(T, dc)), r.normal(size=(T, dr))
    q, qr = r.normal(size=(H, dk)), r.normal(size=(H, dr)); a, b = Machine(), Machine()
    mha = attend(a, [np.r_[q[h], qr[h]] for h in range(H)], [[np.r_[uk[h] @ c[s], kr[s]] for s in range(T)] for h in range(H)],
                 [[uv[h] @ c[s] for s in range(T)] for h in range(H)], range(T))
    mqa = attend(b, [np.r_[uk[h].T @ q[h], qr[h]] for h in range(H)], [[np.r_[c[s], kr[s]] for s in range(T)]] * H, [c] * H, range(T))
    assert np.allclose(mha, [uv[h] @ mqa[h] for h in range(H)], atol=1e-10)
    assert a.macs == T * H * (dk + dr + dv) and b.macs == T * H * (dc + dr + dc)
    rebuilt = HEADS * (D_NOPE + D_V); assert rebuilt == 32_768 and rebuilt * D_C == 16_777_216


@eq('decode-flops', 'Attention FLOPs for one new token, all layers',
    tex=r'F_{\text{decode}}(L) = 2 \times 61 \times 139{,}264 \times L',
    kind='count', source='Our count, with the sizes of the V3.2-Exp configuration file', url=CONFIG,
    matters='At 128K tokens, attention costs 30 times the rest of the model for each new token.',
    at='the-real-numbers-for-deepseek-v3')
def _():
    def flops(L):                                                   # one multiplication and one addition for each multiply-add
        total = 0
        for layer in range(LAYERS): total += counted(L, 0, 0, MQA)[0] * 2
        return total
    m = Machine(); attend(m, [[1.0] * 3] * 2, [[[1.0] * 3] * 5] * 2, [[[1.0] * 2] * 5] * 2, range(5))
    assert m.mul + m.add == 2 * price(2, 3, 2) * 5                  # linear in the tokens, two FLOPs each
    assert flops(1) == 16_990_208
    close(flops(8192) / 1e9, 139.2, .05); full = flops(L128) / 1e9
    close(full, 2226.9, .05); close(full / 74, 30.1, .05); close(74e9 / flops(1), 4355, .6)


@eq('indexer-score', 'The score of the lightning indexer',
    tex=r'I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)',
    kind='paper', source='DeepSeek-V3.2, Eq. 1', url=DSA,
    matters='It ranks every earlier token for a 17th of the price of reading it, so the large attention can skip most of them.',
    at='part-1-the-lightning-indexer', main=True)
def _():
    q, keys = [[1, 0], [0, 1]], [[3, -1], [-2, 2], [1, 1]]
    assert index_scores(Machine(), [2, 1], q, keys) == [6, 2, 3]
    assert index_scores(Machine(), [2, -1], q, keys) == [6, -2, 1]
    assert IDX == 64 * 128 == 8192 and MQA / IDX == 17 and MHA / IDX == 5
    # the two factors of the reference code never change the ranking
    r = np.random.default_rng(1); s = r.normal(size=500)
    assert topk(list(s), 40) == topk(list(s * 64 ** -.5 * 128 ** -.5), 40)
    assert softmax(s * 64 ** -.5 * 128 ** -.5).max() < softmax(s).max()       # but they make the softmax flatter
    # the Hadamard rotation of the reference code keeps dot products
    h = np.array([[1.0]])
    while len(h) < 128: h = np.block([[h, h], [h, -h]])
    a, b = r.normal(size=128), r.normal(size=128); h = h / math.sqrt(128)
    assert abs((h @ a) @ (h @ b) - a @ b) < 1e-9
    # the new weights: three matrices and a LayerNorm with 128 scales and 128 shifts
    n = 1536 * 8192 + 7168 * 128 + 7168 * 64 + 2 * 128
    assert n * LAYERS == 851_524_864; close(100 * n * LAYERS / 671e9, .13, .005)


@eq('indexer-needs-relu', 'Without ReLU, all heads of the indexer are one head',
    tex=r'\sum_{j} w_j \,(q_j \cdot k) = \sum_{j} (w_j\, q_j) \cdot k = \Big(\sum_{j} w_j\, q_j\Big) \cdot k',
    kind='derived', source='Our derivation, from the linearity of the dot product', url=DSA,
    matters='It shows that 64 heads without a function like ReLU would rank tokens no better than a single head.',
    at='part-1-the-lightning-indexer')
def _():
    r = np.random.default_rng(2)
    for _ in range(50):
        w, q, k = r.normal(size=64), r.normal(size=(64, 128)), r.normal(size=128)
        left, right = sum(w[j] * (q[j] @ k) for j in range(64)), (w[:, None] * q).sum(0) @ k
        assert abs(left - right) < 1e-9
        assert abs(sum(w[j] * max(0, q[j] @ k) for j in range(64)) - right) > 1e-6      # with ReLU they differ
    one = 2 * np.array([1, 0]) + 1 * np.array([0, 1])
    assert list(one) == [2, 1] and [int(one @ k) for k in ([3, -1], [-2, 2], [1, 1])] == [5, -2, 3]


@eq('dsa-output', 'Attention over the top-k tokens only',
    tex=r'u_t = \mathrm{Attn}\big(h_t,\ \{\, c_s \mid I_{t,s} \in \text{Top-}k(I_{t,:}) \,\}\big)',
    kind='paper', source='DeepSeek-V3.2, Eq. 2', url=DSA,
    matters='The expensive attention reads at most 2,048 tokens, however long the conversation is.',
    at='part-2-top-k-selection-shared-by-all-heads', main=True)
def _():
    assert topk([6, 2, 3], 2) == [0, 2]                             # A and C
    # the short list gives the same output as the reference code: all scores, minus infinity on the tokens not chosen
    r = np.random.default_rng(3); T, k, H, d = 40, 6, 3, 5
    c, q, I = r.normal(size=(T, d)), r.normal(size=(H, d)), list(r.normal(size=T)); S = topk(I, k)
    short = attend(Machine(), q, [c] * H, [c] * H, S)
    mask = np.full(T, -np.inf); mask[S] = 0
    for h in range(H):
        z = c @ q[h] + mask; e = np.exp(z - z.max()); assert np.allclose(short[h], (e / e.sum()) @ c, atol=1e-12)
    assert topk(I[:k], k) == list(range(k))                         # a short context keeps everything: dense attention
    close(100 * TOPK / L128, 1.56, .005)


@eq('sparse-softmax', 'The softmax over the chosen tokens',
    tex=r'''a_s = \frac{e^{z_s}}{\sum_{r \in S_t} e^{z_r}}
\qquad
u = \sum_{s \in S_t} a_s\, v_s''',
    kind='standard', source='Scaled dot-product attention (Vaswani et al., 2017), Eq. 1, on a subset', url='https://arxiv.org/abs/1706.03762',
    matters='The index scores only choose; the weights still come from the full attention scores of the model.',
    at='part-2-top-k-selection-shared-by-all-heads')
def _():
    a = softmax([math.log(3), 0]); close(a[0], .75, 1e-12); close(a[1], .25, 1e-12); close(a @ [2, 10], 4, 1e-12)


@eq('mla-score', 'The attention score of MLA, on the latent itself',
    tex=r'z_s = \frac{\big(W^{UK\top} q^{C}\big) \cdot c_s \;+\; q^{R} \cdot k^{R}_s}{\sqrt{192}}',
    kind='paper', source='DeepSeek-V2, Eqs. 16 to 18, with the matrix moved to the query', url='https://arxiv.org/abs/2405.04434',
    matters='All heads can score the same stored entry, so one read of a chosen token feeds 128 heads.',
    at='part-2-top-k-selection-shared-by-all-heads')
def _():
    r = np.random.default_rng(11); uk, c, qc, qr, kr = r.normal(size=(128, 512)), r.normal(size=512), r.normal(size=128), r.normal(size=64), r.normal(size=64)
    paper = np.r_[qc, qr] @ np.r_[uk @ c, kr] / math.sqrt(128 + 64)      # Eq. 18: q = [q_C; q_R], k = [k_C; k_R]
    assert abs(paper - ((uk.T @ qc) @ c + qr @ kr) / math.sqrt(192)) < 1e-10
    close(math.sqrt(192), 13.86, .005); close((14 + 10) / math.sqrt(192), 1.73, .005)


@eq('kept-share', 'Sparse weights are the full weights divided by their share',
    tex=r'''a_s = \frac{\bar a_s}{m}
\qquad
m = \sum_{r \in S_t} \bar a_r''',
    kind='derived', source='Our derivation, from the softmax', url='',
    matters='It ties the sparse output to one number, the share of attention weight that the selection keeps.',
    at='part-2-top-k-selection-shared-by-all-heads')
def _():
    r = np.random.default_rng(4)
    for _ in range(200):
        z = r.normal(size=30) * 3; S = r.choice(30, 7, replace=False); full = softmax(z)
        assert np.allclose(softmax(z[S]), full[S] / full[S].sum(), atol=1e-12)
    one = np.eye(2)                                                 # two heads that want different tokens, k = 1
    assert all(min(head[list(S)].sum() for head in one) == 0 for S in ([0], [1]))
    full = softmax([math.log(3), 0, 0]); assert np.allclose(full, [3 / 5, 1 / 5, 1 / 5]); close(full[0] + full[2], .8, 1e-12)


@eq('skip-error', 'The error of skipping tokens',
    tex=r'u_{\text{full}} - u = (1 - m)\,\big(u_{\text{rest}} - u\big)',
    kind='derived', source='Our derivation, from the softmax', url='',
    matters='The error follows the attention weight that was skipped, so the indexer must find weight and not a count of tokens.',
    at='part-2-top-k-selection-shared-by-all-heads')
def _():
    r = np.random.default_rng(5)
    for _ in range(200):
        z, v = r.normal(size=30) * 3, r.normal(size=(30, 4)); S = r.choice(30, 7, replace=False); R = np.setdiff1d(np.arange(30), S)
        a = softmax(z); u, rest = softmax(z[S]) @ v[S], softmax(z[R]) @ v[R]; m = a[S].sum()
        assert np.allclose(a @ v - u, (1 - m) * (rest - u), atol=1e-12)
        big = np.linalg.norm(v, axis=1).max(); assert np.linalg.norm(a @ v - u) <= 2 * big * (1 - m) + 1e-12
    a = softmax([math.log(3), 0, 0]); full = a @ [2, 5, 10]         # A, B, C
    close(full, 4.2, 1e-12); close(full - 4, .2 * (5 - 4), 1e-12)


# ================================================================ page 2
@eq('dsa-bill', 'The cost of one new token, full and sparse',
    tex=[r'''C_{\text{full}}(t) = c_{\text{main}} \times t
\qquad
C_{\text{DSA}}(t) = c_{\text{idx}} \times t \;+\; c_{\text{main}} \times \min(t, k)''',
         r'C_{\text{full}} = 139{,}264 \times 48 = 6{,}684{,}672',
         r'C_{\text{DSA}} = 8{,}192 \times 48 + 139{,}264 \times 6 = 393{,}216 + 835{,}584 = 1{,}228{,}800',
         r'C_{\text{full}} = 139{,}264 \times 131{,}072 = 18{,}253{,}611{,}008',
         r'C_{\text{DSA}} = 8{,}192 \times 131{,}072 + 139{,}264 \times 2{,}048 = 1{,}073{,}741{,}824 + 285{,}212{,}672 = 1{,}358{,}954{,}496'],
    kind='derived', source='Our count; the paper gives only O(L²) and O(Lk), in §2.3', url=DSA,
    matters='The indexer still pays for every token, so DSA makes the growth cheaper but does not remove it.',
    at='one-new-token', main=True)
def _():
    # run the whole of DSA on small tensors and count every multiply-add
    r = np.random.default_rng(6); H, dk, dv, HI, DI, k = 4, 9, 8, 3, 2, 5
    for t in (1, 3, 5, 6, 20):
        q, K, V = r.normal(size=(H, dk)), r.normal(size=(t, dk)), r.normal(size=(t, dv)); full, dsa = Machine(), Machine()
        attend(full, q, [K] * H, [V] * H, range(t))
        I = index_scores(dsa, r.normal(size=HI), r.normal(size=(HI, DI)), r.normal(size=(t, DI)))
        attend(dsa, q, [K] * H, [V] * H, topk(I, k))
        c_main, c_idx = H * (dk + dv), HI * DI
        assert full.macs == c_main * t and dsa.macs == c_idx * t + c_main * min(t, k)
    # the real prices, one token at a time
    assert counted(48, 6, IDX, MQA) == (6_684_672, 1_228_800); close(6_684_672 / 1_228_800, 5.4, .05)
    full, dsa = counted(L128, TOPK, IDX, MQA); assert (full, dsa) == (18_253_611_008, 1_358_954_496)
    idx = counted(L128, 0, IDX, 0)[1]; assert idx == 1_073_741_824 and dsa - idx == 285_212_672
    close(100 * idx / dsa, 79, .5); close(2 * LAYERS * full / 1e9, 2226.9, .05); close(2 * LAYERS * dsa / 1e9, 165.8, .05)
    assert IDX * 34_816 == MQA * TOPK                               # where the two parts are equal


@eq('dsa-ceiling', 'How many times cheaper, and the ceiling of 17',
    tex=r'''\frac{C_{\text{full}}(t)}{C_{\text{DSA}}(t)} = \frac{c_{\text{main}}\, t}{c_{\text{idx}}\, t + c_{\text{main}}\, k} = \frac{1}{\dfrac{c_{\text{idx}}}{c_{\text{main}}} + \dfrac{k}{t}}''',
    kind='derived', source='Our derivation, from the two costs', url='',
    matters='At long context the price of the indexer sets the limit, so a smaller k helps less than a cheaper scorer.',
    at='one-new-token')
def _():
    f = lambda t, i=IDX, k=TOPK: 1 / (i / MQA + k / t)
    for t in (2048, 5000, 34_816, L128):
        full, dsa = counted(t, TOPK, IDX, MQA); assert abs(full / dsa - f(t)) < 1e-9
    close(f(L128), 13.4, .05); close(f(1e12), 17, 1e-3); assert all(f(10 ** e) < 17 for e in range(4, 13))
    assert f(L128, IDX / 2) > f(L128, k=TOPK / 2)                   # half the scorer's price beats half the tokens
    close(1 / (1 / 4 + 1 / 64), 3.8, .05)                           # our own test on page 3: 1,024 a read, 256 a score, 64 of 4,096
    toy_read, toy_score = price(16, 32, 32), price_index(16, 16); assert toy_read == 4 * toy_score
    full, dsa = counted(4096, 64, toy_score, toy_read); assert (full, dsa) == (4_194_304, 1_114_112)
    close(full / (dsa + 16 * 4096), 3.6, .05); assert 64 / IDX < .01      # with the weights w counted too


@eq('sparse-pairs', 'Pairs of the main attention for a whole prompt',
    tex=[r'P_k(L) = \frac{k\,(k+1)}{2} + (L - k) \times k \qquad \text{for } L \ge k',
         r'P_k = \frac{2{,}048 \times 2{,}049}{2} + 129{,}024 \times 2{,}048 = 2{,}098{,}176 + 264{,}241{,}152 = 266{,}339{,}328'],
    kind='derived', source='Our sum of min(t, k); the paper writes it as O(Lk), in §2.3', url=DSA,
    matters='The main attention of a 128K prompt falls from 8.6 billion pairs to 266 million in each layer.',
    at='a-whole-prompt')
def _():
    def count(L, k): return sum(1 for t in range(1, L + 1) for _ in range(min(t, k)))
    for k in range(1, 9):
        for L in range(k, 30): assert count(L, k) == k * (k + 1) // 2 + (L - k) * k
    assert count(4, 2) == 7
    big = sum(min(t, TOPK) for t in range(1, L128 + 1)); assert big == 266_339_328 == 2_098_176 + 264_241_152
    close(8_590_000_128 / big, 32, .5); close(L128 * TOPK / 1e6, 268, .5); assert abs(L128 * TOPK / big - 1) < .01


@eq('prompt-flops', 'Attention FLOPs of a whole prompt',
    tex=r'''F_{\text{full}}(L) = 2 \times 61 \times c_{\text{MHA}} \times P(L)
\qquad
F_{\text{DSA}}(L) = 2 \times 61 \times \big(c_{\text{idx}} \times P(L) + c_{\text{MQA}} \times P_k(L)\big)''',
    kind='derived', source='Our count; which mode runs where: V3.2, Appendix A and §2.3', url=DSA,
    matters='A short prompt costs more with DSA, so the saving starts only at long prompts.',
    at='a-whole-prompt')
def _():
    def run(L, layers=LAYERS, flop=2):
        full = dsa = 0
        for t in range(1, L + 1): full += MHA * t; dsa += IDX * t + MQA * min(t, TOPK)
        return flop * layers * full, flop * layers * dsa
    tiny = sum(IDX * t + MQA * min(t, 2) for t in range(1, 5)); assert (MHA * 10, tiny) == (409_600, 1_056_768)
    for L, a, b in ((8192, 167.7, 283.0), (16384, 670.7, 668.6), (32768, 2682.9, 1641.2), (65536, 10731.4, 4391.1), (L128, 42925.3, 13110.2)):
        full, dsa = run(L); close(full / 1e12, a, .051); close(dsa / 1e12, b, .051)
    close(full / dsa, 3.3, .05)


@eq('masked-or-sparse', 'Where V3.2 changes from the masked pass to the sparse pass',
    tex=r'''(40{,}960 + 8{,}192) \times t = 8{,}192 \times t + 139{,}264 \times 2{,}048
\quad\Longrightarrow\quad
t = \frac{285{,}212{,}672}{40{,}960} = 6{,}963''',
    kind='derived', source='Our derivation; the masked mode is in V3.2, §2.3', url=DSA,
    matters='It explains the bend near 6,700 tokens in the measured prefill cost of DeepSeek.',
    at='where-dsa-starts-to-pay')
def _():
    first = next(t for t in range(TOPK, 20_000) if (MHA + IDX) * t > IDX * t + MQA * TOPK); assert first == 6964
    close(MQA * TOPK / MHA, 6963, .5); assert MQA * TOPK == 285_212_672
    t = 6.8; close((5 + 1) * t, t + 17 * 2, 1e-9)


@eq('break-even-token', 'From which position a token is cheaper with DSA',
    tex=r'''40{,}960 \times t = 8{,}192 \times t + 139{,}264 \times 2{,}048
\quad\Longrightarrow\quad
t = \frac{285{,}212{,}672}{32{,}768} = 8{,}704''',
    kind='derived', source='Our derivation', url='',
    matters='Tokens before this position cost more than on the older dense model, by our count.',
    at='where-dsa-starts-to-pay')
def _():
    gap = lambda t, i=IDX: MHA * t - (i * t + MQA * TOPK)
    assert gap(8703) < 0 == gap(8704) < gap(8705)
    close(next(t for t in range(TOPK, 20_000) if gap(t, IDX / 2) > 0), 7737, 1); close(5 * 8.5, 8.5 + 34, 1e-9)


@eq('break-even-prompt', 'From which length a whole prompt is cheaper with DSA',
    tex=r'(40{,}960 - 8{,}192) \times \frac{L\,(L+1)}{2} = 139{,}264 \times \Big(k\,L - \frac{k\,(k-1)}{2}\Big)',
    kind='derived', source='Our derivation, from the two totals', url='',
    matters='A prompt wins at about twice the length of a single token, because its early tokens cost more.',
    at='where-dsa-starts-to-pay')
def _():
    def first_win(cheap, read, score, k, stop):
        full = dsa = 0
        for t in range(1, stop):
            full += cheap * t; dsa += score * t + read * min(t, k)
            if dsa < full: return t
    assert first_win(MHA, MQA, IDX, TOPK, 40_000) == 16_315
    for k in range(1, 40):
        for L in range(k, 90): assert 2 * sum(min(t, k) for t in range(1, L + 1)) == 2 * k * L - k * (k - 1)
    assert (MHA - IDX) // 2 == 16_384 and MQA / 16_384 == 8.5 and 8.5 * TOPK == 17_408 and 8.5 * TOPK * 2047 / 2 == 17_817_088
    both = lambda t: min((MHA + IDX) * t, IDX * t + MQA * min(t, TOPK)) if t > 6963 else (MHA + IDX) * t     # the cheaper pass for each query
    full = dsa = 0
    for t in range(1, 40_000):
        full += MHA * t; dsa += both(t)
        if dsa < full: break
    assert t == 12_597
    small, large = sorted(np.roots([1, 1 - 17_408, 17_817_088])); close(large, 16_314.9, .05); close(small, 1092, .5)
    close(max(np.roots([2, 2 - 34, 17])), 15.45, .005); assert first_win(5, 17, 1, 2, 50) == 16
    full = lambda L: 5 * sum(range(1, L + 1)); dsa = lambda L: sum(t + 17 * min(t, 2) for t in range(1, L + 1))
    assert (full(15), dsa(15), full(16), dsa(16)) == (600, 613, 680, 663)


@eq('bytes-read', 'Cache bytes read for one new token',
    tex=r'''B_{\text{full}}(t) = 656 \times t
\qquad
B_{\text{DSA}}(t) = 132 \times t + 656 \times \min(t, k)''',
    kind='derived', source='Our count; the indexer row from the V3.2-Exp code, the 656-byte row from the FlashMLA README', url=CODE,
    matters='Decode waits for memory, so fewer bytes read is the saving that a user of a long chat gets.',
    at='dsa-saves-compute-and-reads-not-storage', main=True)
def _():
    row = np.zeros(512, np.uint8).nbytes + np.zeros(512 // 128, np.float32).nbytes + np.zeros(64, np.float16).nbytes
    key = np.zeros(128, np.uint8).nbytes + np.zeros(1, np.float32).nbytes; assert (row, key) == (656, 132)
    assert counted(48, 6, key, row) == (31_488, 10_272); close(31_488 / 10_272, 3.1, .05)
    full, dsa = counted(L128, TOPK, key, row); close(LAYERS * full / 1e6, 5245, .5); close(LAYERS * dsa / 1e6, 1137.3, .05)
    close(full / dsa, 4.6, .05); close(1152 * L128 / dsa, 8.1, .05); close(100 * key * L128 / dsa, 93, .5); close(row / key, 5.0, .05)
    assert LAYERS * (row + key) == 48_068 and LAYERS * row == 40_016 and LAYERS * 1152 == 70_272
    close(100 * key / row, 20.1, .05); close(100 * (1 - 48_068 / 70_272), 32, .5); close(LAYERS * full / 4.8e12 * 1e3, 1.09, .005)


@eq('indexer-target', 'The target of the indexer: the mean attention of all heads',
    tex=r'p_{t,s} = \frac{\sum_{h} a^{(h)}_{t,s}}{\sum_{r}\sum_{h} a^{(h)}_{t,r}} = \frac{1}{128}\sum_{h=1}^{128} a^{(h)}_{t,s}',
    kind='paper', source='DeepSeek-V3.2, §2.1.1 (in words: sum over heads, then L1-normalise)', url=DSA,
    matters='All heads share one selection, so the indexer must learn what the heads want together.',
    at='stage-1-dense-warm-up')
def _():
    r = np.random.default_rng(7); a = np.stack([softmax(r.normal(size=50) * 3) for _ in range(128)])
    p = a.sum(0) / np.abs(a.sum(0)).sum(); assert np.allclose(p, a.mean(0), atol=1e-14)
    assert np.allclose(np.sum([[.8, .1, .1], [.6, .3, .1]], 0) / 2, [.7, .2, .1])


def kl(p, q): return sum(a * math.log(a / b) for a, b in zip(p, q))


@eq('indexer-loss', 'The KL loss that trains the indexer',
    tex=[r'''\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,:} \,\big\|\, \mathrm{Softmax}(I_{t,:})\big)
\qquad
D_{\mathrm{KL}}(p \,\|\, q) = \sum_s p_s \ln \frac{p_s}{q_s}''',
         r'D_{\mathrm{KL}}(p \,\|\, q) = 0.7 \ln\tfrac{0.7}{0.5} + 0.2 \ln\tfrac{0.2}{0.3} + 0.1 \ln\tfrac{0.1}{0.2} = 0.2355 - 0.0811 - 0.0693 = 0.0851'],
    kind='paper', source='DeepSeek-V3.2, Eq. 3; the measure is from Kullback and Leibler (1951)', url=DSA,
    matters='The top-k cut passes no gradient, so without this loss the indexer would never learn what to pick.',
    at='stage-1-dense-warm-up', main=True)
def _():
    p, q = [.7, .2, .1], [.5, .3, .2]; close(kl(p, q), .0851, 5e-5)
    for a, b, want in zip(p, q, (.2355, -.0811, -.0693)): close(a * math.log(a / b), want, 5e-5)
    r = np.random.default_rng(8)
    for _ in range(500):
        a, b = softmax(r.normal(size=9) * 2), softmax(r.normal(size=9) * 2); assert kl(a, b) > 0 and abs(kl(a, a)) < 1e-12
        x = b / a; assert np.all(-np.log(x) >= 1 - x) and abs(sum(a * (1 - x))) < 1e-12       # the steps of the proof
    close(kl([.5, .5], [.99, .01]), 1.61, .005); close(kl([.99, .01], [.5, .5]), .64, .005)
    # the cut passes no gradient: a small move of a score leaves the choice, and so the output, as it was
    I = r.normal(size=100); assert topk(list(I), 10) == topk(list(I + 1e-9 * r.normal(size=100)), 10)
    assert 1000 * 16 * L128 == 2_097_152_000


@eq('indexer-gradient', 'The slope of the KL loss for one index score',
    tex=r'\frac{\partial D_{\mathrm{KL}}}{\partial I_s} = -\sum_r p_r\,\big([r = s] - q_s\big) = -p_s + q_s \sum_r p_r = q_s - p_s',
    kind='standard', source='The softmax and cross-entropy gradient; derived on the page and on the maths page', url='https://arxiv.org/abs/1503.02531',
    matters='Training stops moving a score exactly when the share of the indexer equals the share of the model.',
    at='stage-1-dense-warm-up')
def _():
    r = np.random.default_rng(9)
    for _ in range(50):
        p, I = softmax(r.normal(size=8)), r.normal(size=8); q = softmax(I)
        for s in range(8):
            e = np.zeros(8); e[s] = 1e-5
            slope = (kl(p, softmax(I + e)) - kl(p, softmax(I - e))) / 2e-5
            assert abs(slope - (q[s] - p[s])) < 1e-8 and abs(-sum(p[j] * ((j == s) - q[s]) for j in range(8)) - (q[s] - p[s])) < 1e-12
    q = softmax(np.log([.5, .3, .2])); close(q[0] - .7, -.2, 1e-9); close(q[1] - .2, .1, 1e-9); close(q[2] - .1, .1, 1e-9)


@eq('indexer-loss-sparse', 'The KL loss on the selected tokens only',
    tex=r'\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\big(p_{t,S_t} \,\big\|\, \mathrm{Softmax}(I_{t,S_t})\big)',
    kind='paper', source='DeepSeek-V3.2, Eq. 4', url=DSA,
    matters='A token that was not picked gives no signal here, so the indexer must pick well before this stage starts.',
    at='stage-2-sparse-training')
def _():
    full, I = np.array([.7, .2, .1]), np.log([.5, .3, .2]); S = topk(list(I), 2); assert S == [0, 1]
    p, q = full[S] / full[S].sum(), softmax(I[S])
    close(p[0], .778); close(p[1], .222); close(q[0], .625, 1e-9); close(q[1], .375, 1e-9)
    close(p[0] * math.log(p[0] / q[0]), .170); close(p[1] * math.log(p[1] / q[1]), -.116); close(kl(p, q), .054)
    a = np.array([[.8, .1, .1], [.1, .1, .8]]); each = np.mean([softmax(np.log(h[:2])) for h in a], 0); mean = a.mean(0)[:2] / a.mean(0)[:2].sum()
    close(each[0], .694); close(each[1], .306); close(mean[0], .818); close(mean[1], .182)
    loss = lambda I: kl(p, softmax(I[S])); e = np.array([0, 0, 1e-3]); assert loss(I + e) == loss(I)      # no signal outside S
    assert abs(loss(I + e[::-1]) - loss(I)) > 1e-6
    assert 15_000 * 480 * L128 == 943_718_400_000; close(100 * 1000 * 16 / (15_000 * 480 + 16_000), .2, .05)


# ================================================================ page 3
@eq('nsa-gates', 'The gated sum of the three branches of NSA',
    tex=r'o^*_t = \sum_{c \,\in\, \{\text{cmp},\, \text{slc},\, \text{win}\}} g^c_t \cdot \mathrm{Attn}\big(q_t,\ \tilde K^c_t,\ \tilde V^c_t\big)',
    kind='paper', source='NSA, Eq. 5', url=NSA,
    matters='The gates are smooth numbers, so all three branches learn together and each token gets its own mix.',
    at='the-gated-sum')
def _():
    close(sum(g * o for g, o in zip((.1, .8, .5), (2., 5., 1.))), 4.7, 1e-12)
    sig = lambda x: 1 / (1 + math.exp(-x)); close(sig(0), .5, 1e-12); assert 0 < sig(-9) < sig(9) < 1
    # each gate gets a gradient, and it is the output of its branch
    out, x = np.array([2., 5., 1.]), np.array([-2.2, 1.4, 0.]); f = lambda x: sum(sig(a) * o for a, o in zip(x, out))
    for i in range(3):
        e = np.zeros(3); e[i] = 1e-6; g = sig(x[i]); assert abs((f(x + e) - f(x - e)) / 2e-6 - g * (1 - g) * out[i]) < 1e-7


def blocks(t, l, d):
    """Every compression block that ends inside the t keys, found by trying all starts. Keys are counted from 1."""
    return [range(a + 1, a + l + 1) for a in range(0, t, d) if a + l <= t]


@eq('nsa-compression', 'One summary key for each block',
    tex=r'\tilde K^{\text{cmp}}_t = \Big\{\, \varphi\big(k_{id+1\,:\,id+l}\big) \;\Big|\; 0 \le i \le \Big\lfloor \frac{t - l}{d} \Big\rfloor \Big\}',
    kind='paper', source='NSA, Eq. 7', url=NSA,
    matters='The query sees the whole past at one key for each 16 tokens, so nothing is fully hidden from it.',
    at='branch-1-compression')
def _():
    assert [(b[0], b[-1]) for b in blocks(8, 4, 2)] == [(1, 4), (3, 6), (5, 8)]
    for t in range(32, 400): assert len(blocks(t, 32, 16)) == (t - 32) // 16 + 1
    assert len(blocks(65_536, 32, 16)) == 4095


@eq('nsa-importance', 'The importance of a selection block',
    tex=[r"b_j = \sum_{m=0}^{l'/d - 1}\ \sum_{n=0}^{l/d - 1} p_{\,(l'/d)\,j \,-\, m \,-\, n}",
         r'b_j = p_{4j-4} + 2\,p_{4j-3} + 2\,p_{4j-2} + 2\,p_{4j-1} + p_{4j}'],
    kind='paper', source='NSA, Eq. 9; the short form is ours, with the sizes of §4.1', url=NSA,
    matters='The scores are left over from the compression branch, so NSA chooses its blocks without a second scorer.',
    at='branch-2-selection-in-whole-blocks')
def _():
    r = np.random.default_rng(10); comp = blocks(1024, 32, 16); p = np.r_[0, softmax(r.normal(size=len(comp)))]    # p[1] is block 1
    for j in range(2, 16):                                          # away from the two edges
        double = sum(p[4 * j - m - n] for m in range(64 // 16) for n in range(32 // 16))
        short = p[4*j-4] + 2 * p[4*j-3] + 2 * p[4*j-2] + 2 * p[4*j-1] + p[4*j]
        sel = set(range(64 * (j - 1) + 1, 64 * j + 1))              # and from the tokens themselves: shared pieces of 16
        overlap = sum(p[i] * len(sel & set(b)) / 16 for i, b in enumerate(comp, 1))
        assert abs(double - short) < 1e-14 and abs(double - overlap) < 1e-14
    first = sum(p[4 - m - n] for m in range(4) for n in range(2))    # block 1: p[0] does not exist and counts as 0
    assert p[0] == 0 and abs(first - sum(p[i] * len(set(range(1, 65)) & set(b)) / 16 for i, b in enumerate(comp, 1))) < 1e-14
    assert [(comp[i - 1][0], comp[i - 1][-1]) for i in (4, 8)] == [(49, 80), (113, 144)]
    close(np.dot([1, 2, 2, 2, 1], [.1, .2, .3, .2, .1]), 1.6, 1e-12)


@eq('nsa-keys', 'How many keys one query of NSA reads',
    tex=[r"N_t = \frac{t}{d} + n\,l' + w",
         r'N_t = \frac{8{,}192}{16} + 16 \times 64 + 512 = 512 + 1{,}024 + 512 = 2{,}048',
         r'N_t = \frac{65{,}536}{16} + 16 \times 64 + 512 = 4{,}096 + 1{,}024 + 512 = 5{,}632'],
    kind='paper', source='NSA, Eq. 6 with §5.2; the results are in Table 4', url=NSA,
    matters='Decode is limited by reading, so this count is the expected speed-up of the paper, 11.6 times at 64K.',
    at='how-many-keys-one-query-reads', main=True)
def _():
    table = {8192: (2048, 4), 16384: (2560, 6.4), 32768: (3584, 9.1), 65536: (5632, 11.6)}      # printed in Table 4
    for t, (keys, times) in table.items():
        # list the keys: one for each compression block, 16 whole blocks (first, last two, 13 more), the last 512 tokens
        chosen = [0, t // 64 - 1, t // 64 - 2] + list(range(1, 14))
        read = len(blocks(t, 32, 16)) + sum(len(range(64 * b, 64 * b + 64)) for b in set(chosen)) + len(range(t - 512, t))
        assert read + 1 == keys == t / 16 + 16 * 64 + 512            # the paper rounds the summaries up by one
        close(t / keys, times, .05)
    r = lambda t: t / (t / 16 + 1536); assert all(r(2 ** e) < 16 for e in range(13, 40)); close(r(2 ** 39), 16, 1e-4)

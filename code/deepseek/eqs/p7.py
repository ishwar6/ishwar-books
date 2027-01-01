"""The equations of code/deepseek/part7.md: the memory sum, the KV cache, the speed ceiling, serving, and the 545% sum.
Sizes come from the saved config.json files, the tensor tables of two GGUF files and the text of DeepSeek's Day 6 overview."""
import json, pathlib, random
import numpy as np
from bench import eq, close

RES = pathlib.Path(__file__).resolve().parent.parent / 'results'
V2, V3 = 'https://arxiv.org/abs/2405.04434', 'https://arxiv.org/abs/2412.19437'
V41, ISCA = 'https://arxiv.org/abs/2609.19969', 'https://arxiv.org/abs/2505.09343'
SPEC = 'https://arxiv.org/abs/2211.17192'
DAY6 = 'https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md'
FIT = json.load(open(RES / 'part7_fits.json')); GGUF = json.load(open(RES / 'part7_gguf_bytes.json'))
R = random.Random(0)


def config(name):
    p = [f for d in ('part7_configs', 'configs') for f in (RES / d).glob(f'*{name}.json')][0]
    c = json.load(open(p)); return c.get('text_config', c)


# ---------------------------------------------------------------- the memory sum
@eq('weight-memory', 'The memory of the weights',
    tex=r'''M_{\text{weights}} = N \times \frac{b}{8}''',
    kind='count', source='Counting bits and bytes', url='',
    matters='It is the first question for any machine: does the file fit at all.', at='parameters-times-bits', main=True)
def _():
    for bits, dtype in ((16, np.float16), (8, np.int8)): assert np.zeros(1000, dtype).nbytes == 1000 * bits / 8
    four = np.random.default_rng(0).integers(0, 16, 1000)    # 4-bit numbers, packed bit by bit
    assert np.packbits(((four[:, None] >> np.arange(4)) & 1).astype(np.uint8)).nbytes == 500
    for b, gb in ((16, 1342.0), (8, 671.0), (4, 335.5)): close(671e9 * b / 8 / 1e9, gb, 0.05)


@eq('effective-bits', 'The real bits per weight of a file',
    tex=r'''b_{\text{eff}} = \frac{8 \times S}{N}''',
    kind='count', source='The rule above, solved for b', url='',
    matters='A file sold as 4 bits really spends 4.83 on each weight, which is 20% more memory.', at='real-files-never-match-the-rule-exactly')
def _():
    close(8 * 500 / 1000, 4, 1e-9)
    for gb, bits in ((404.9, 4.83), (185.5, 2.21), (251.1, 2.99), (140.2, 1.67)): close(8 * gb * 1e9 / 671e9, bits, 5e-3)
    g = GGUF['v3']['gb']; b = GGUF['v3']['bits']              # the same file from its tensor table: sum the groups
    n = sum(g[k] * 8 / b[k] for k in g); close(n, 671, 1.5); close(8 * sum(g.values()) / n, 4.83, 1e-2)


@eq('gib', 'From bytes to gibibytes',
    tex=r'''S_{\text{GiB}} = \frac{S_{\text{bytes}}}{2^{30}}''',
    kind='standard', source='NIST, prefixes for binary multiples', url='https://physics.nist.gov/cuu/Units/binary.html',
    matters='Two tools can show 131 and 140 for one file, and 7% can decide whether it fits.', at='the-gb-versus-gib-trap')
def _():
    assert 1024 ** 3 == 2 ** 30 == 1_073_741_824 and 2_147_483_648 / 2 ** 30 == 2
    close(140.2e9 / 2 ** 30, 130.6, 0.05); close(2 ** 30 / 1e9 - 1, 0.074)


# ---------------------------------------------------------------- the KV cache
def mla_cache(c, tokens, s=2):
    """Bytes of the arrays that MLA really keeps: a latent and a position key in each layer, no head dimension."""
    dt = {2: np.float16, 1: np.int8}[s]
    return sum(np.zeros((tokens, c[k]), dt).nbytes for _ in range(c['num_hidden_layers']) for k in ('kv_lora_rank', 'qk_rope_head_dim'))


@eq('cache-size', 'The cache of one conversation',
    tex=r'''M_{\text{cache}} = B_{\text{token}} \times T''',
    kind='count', source='Counting the notes of every token', url='',
    matters='The weights are paid once, and this part grows with every token of every user.', at='the-second-part-of-the-bill-the-kv-cache')
def _():
    c = config('DeepSeek-V3'); one = mla_cache(c, 1)
    for t in (10, 77): assert mla_cache(c, t) == one * t
    assert 36 * 10 == 360 and one * 32768 == 2_302_672_896


@eq('mla-cache', 'One token in V2 and V3 (MLA)',
    tex=r'''B_{\text{token}} = (d_c + d_R) \times L \times s''',
    kind='paper', source='DeepSeek-V2, section 2.1.3 and Table 1', url=V2,
    matters='The number of heads is gone from the formula, so a 671B model keeps smaller notes than an 8B one.', at='one-token-in-v3', main=True)
def _():
    toy = dict(kv_lora_rank=4, qk_rope_head_dim=2, num_hidden_layers=3); assert mla_cache(toy, 1) == 36
    assert mla_cache(config('DeepSeek-V3'), 1) == 70_272      # ISCA 2025, Table 1: 70.272 KB
    c = config('DeepSeek-V3'); naive = c['num_attention_heads'] * (128 + 64 + 128) * 61 * 2
    assert naive == 4_997_120; close(naive / 70_272, 71, 0.5); close(naive * 32768 / 1e9, 163.7, 0.05)


@eq('gqa-cache', 'One token in a distill (GQA)',
    tex=r'''B_{\text{token}} = 2 \times L \times h_{kv} \times d_h \times s''',
    kind='paper', source='DeepSeek-V2, Table 1 (GQA from Ainslie et al., 2023)', url=V2,
    matters='A small model without MLA can need more cache than the full V3.', at='one-token-in-a-distill')
def _():
    def cache(L, h, d): return sum(np.zeros((h, d), np.float16).nbytes for _ in range(L) for kv in 'kv')
    assert cache(2, 1, 4) == 32
    for name, want in (('Llama-8B', 131_072), ('Llama-70B', 327_680), ('Qwen-32B', 262_144), ('Qwen-1.5B', 28_672)):
        c = config('DeepSeek-R1-Distill-' + name); d = c.get('head_dim') or c['hidden_size'] // c['num_attention_heads']
        assert cache(c['num_hidden_layers'], c['num_key_value_heads'], d) == want, name
    close(131_072 / 70_272, 1.87, 5e-3)


@eq('v4-cache', 'One token in V4, on average',
    tex=r'''B_{\text{token}} = n_{4} \times \frac{652}{4} + n_{128} \times \frac{584}{128}''',
    kind='derived', source='Our own sum; matches Figure 1(b) of the V4.1 report for V4-Flash', url=V41,
    matters='Storing one entry for several tokens is what makes a million tokens affordable.', at='one-token-in-v32-v4-and-v41')
def _():
    def per_token(ratios, T=128 * 500):                       # write the entries of a long text block by block
        return sum((T // r) * (584 + (68 if r == 4 else 0)) for r in ratios if r in (4, 128)) / T
    close(per_token([4, 4, 128]), 330.6, 0.05)
    for name, n4, n128, want in (('V4-Flash', 21, 20, 3514), ('V4-Pro', 30, 31, 5031)):
        c = config('DeepSeek-' + name); r = c['compress_ratios'][:c['num_hidden_layers']]
        assert (r.count(4), r.count(128)) == (n4, n128); close(per_token(r), want, 0.5)
    assert 448 + 64 * 2 + 7 + 1 == 584
    v32 = 61 * (656 + 128 + 4); assert v32 == 48_068 and 512 + 16 + 64 * 2 == 656
    close(3514 / v32, 0.073, 1e-3); close(5031 / v32, 0.105)


@eq('v41-cache', 'One token in V4.1-Flash',
    tex=r'''B_{\text{token}} = \left(\frac{3}{2} + 1\right) \times (288 + 68) = 890''',
    kind='derived', source='Our own sum; the V4.1 abstract gives the 890 bytes', url=V41,
    matters='A one-million-token conversation takes 0.93 GB, less than V3 needs for 16K tokens.', at='one-token-in-v32-v4-and-v41', main=True)
def _():
    c = config('DeepSeek-V4.1-Flash'); r = [c['compress_ratios'][l] for l in c['kv_source_layer_ids']]
    assert r == [2, 2, 2, 1]
    main = np.packbits(np.zeros((c['head_dim'], 4), np.uint8)).nbytes + c['head_dim'] // 16   # FP4 numbers and one scale for 16
    row = main + c['index_head_dim'] / 2 + 4                  # FlashMLA README: 256 + 32 = 288 bytes
    assert main == 288 and row == 288 + 68 and sum(row / x for x in r) == 890
    assert sum((c['head_dim'] + c['index_head_dim']) * 2 / x for x in r) == 3200           # the same entries in 16 bits
    close(890 * 2 ** 20 / 1e9, 0.93, 5e-3); assert 890 * 2 ** 20 < 70_272 * 16_384


# ---------------------------------------------------------------- the whole bill
@eq('fit-test', 'Does the model fit',
    tex=r'''N \times \frac{b}{8} + B_{\text{token}} \times T \le 0.9 \times M_{\text{machine}}''',
    kind='derived', source='Our own rule; the 10% is a choice', url='',
    matters='A file that fits alone can still fail when the cache and the engine need room.', at='the-third-part-room-to-work-and-the-whole-bill', main=True)
def _():
    fits = lambda w, kv, m: w + kv <= 0.9 * m + 1e-9
    assert fits(8, 1, 10) and not fits(8, 1, 8)
    kv = 70_272 * 32_768 / 1e9
    close(404.9 + kv, 407.2, 0.05); assert fits(404.9, kv, 512) and not fits(404.9, kv, 128); close(0.9 * 512, 460.8, 1e-9)
    close(688.6 + kv, 690.9, 0.05); assert not fits(688.6, kv, 640) and fits(688.6, kv, 1128)
    for m, h, L, file, need in (('V2', 128, 60, 132.9, 294.0), ('V2-Lite', 16, 27, 8.9, 18.0)):   # old files, no MLA
        row = next(x for x in FIT['fits'] if x['setup'].startswith(m + ' 4-bit'))
        close(h * (128 + 64 + 128) * L * 2 * 32_768 / 1e9 + file, need, 0.05); close(row['need'], need, 0.05)
    assert not fits(8.9, 9.06, 16) and fits(122.4, 0.03, 128 * 2 ** 30 / 1e9)
    cap = dict(FIT['machines'])
    for row in FIT['fits']:                                   # the grid of the article, from its two columns
        assert row['fits'] == [fits(row['weights'], row['kv'], m) for m in cap.values()], row['setup']


@eq('cache-many', 'The cache of many conversations',
    tex=r'''M_{\text{cache}} = B_{\text{token}} \times (T_1 + T_2 + \dots + T_q)''',
    kind='derived', source='The cache formula, once for each conversation', url='',
    matters='Each new user adds cache but no weights, so the cache sets how many users fit.', at='the-third-part-room-to-work-and-the-whole-bill')
def _():
    c = config('DeepSeek-V3'); ts = [R.randint(1, 40) for _ in range(6)]
    assert sum(mla_cache(c, t) for t in ts) == 70_272 * sum(ts)
    assert 36 * (10 + 20) == 1080; close(16 * 70_272 * 32_768 / 1e9, 36.8, 0.05)


# ---------------------------------------------------------------- the speed ceiling
@eq('bytes-per-token', 'The bytes that one token reads',
    tex=r'''R_{\text{token}} = N_{\text{exp}} \times \frac{b_{\text{exp}}}{8} + N_{\text{rest}} \times \frac{b_{\text{rest}}}{8}''',
    kind='derived', source='The weight rule, for the weights that are read', url='',
    matters='A mixture of experts stores 404.9 GB but reads only 22.7 GB for each token.', at='the-speed-ceiling-bytes-read-for-each-token')
def _():
    assert 1000 * 4 / 8 + 500 * 8 / 8 == 1000
    v, g = FIT['v3'], GGUF['v3']
    n_exp, n_rest = 58 * 8 * 3 * 7168 * 2048, v['rest'] - v['embed']
    close(n_exp / 1e9, 20.43, 5e-3); close(n_rest / 1e9, 16.19, 5e-3); close((n_exp + n_rest) / 1e9, 36.6, 0.05)
    close(n_exp * 4.82 / 8 / 1e9, 12.31, 5e-3); close(n_rest * 5.15 / 8 / 1e9, 10.42, 5e-3)
    close(g['gb']['experts'] * 8 / 256 + g['gb']['rest'], 22.7, 0.05)     # from the tensor table, not from the average bits


@eq('speed-ceiling', 'The ceiling on writing speed',
    tex=r'''\text{tokens per second} \le \frac{W}{R_{\text{token}}}''',
    kind='standard', source='The memory limit of the roofline model (Williams et al., 2008)',
    url='https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf',
    matters='It shows why the 671B model has a higher ceiling than a dense 70B one on the same machine.', at='the-speed-ceiling-bytes-read-for-each-token', main=True)
def _():
    for _ in range(200):                                      # any extra time on top of the reading only lowers the speed
        W, r, n = R.uniform(1, 900), R.uniform(1, 50), R.randint(1, 50)
        t = sum(r / W + R.choice([0, R.random()]) for _ in range(n)); assert n / t <= W / r * (1 + 1e-9)
    assert 100 / 10 == 10
    big = 4_997_120 * 12_384 / 1e9; close(big, 61.9, 0.05); close(big + 22.74, 84.6, 0.05); close(819 / (big + 22.74), 9.7, 0.05); close(70_272 * 12_384 / 1e9, 0.87, 5e-3)
    v, d = GGUF['v3']['read_gb'], GGUF['d70']['read_gb']
    for w, r, want in ((819, v, 36.0), (819, d, 19.5), (1200, v, 52.8), (1200, d, 28.6), (614.4, v, 27.0), (614.4, d, 14.7)): close(w / r, want, 0.05)


# ---------------------------------------------------------------- one node of GPUs
def drafts(a, g):
    """Average tokens of a step with g guesses, by listing every pattern of accepted and refused guesses."""
    total = 0.0
    for m in range(2 ** g):
        ok = [m >> i & 1 for i in range(g)]; p = 1.0
        for o in ok: p *= a if o else 1 - a
        n = 1
        for o in ok:
            if not o: break
            n += 1
        total += p * n
    return total


@eq('one-guess', 'Tokens per step with one guess',
    tex=r'''\text{tokens per step} = 1 + a''',
    kind='paper', source='Leviathan et al., Eq. 1, with one guess', url=SPEC,
    matters='It is the best case, so one extra guess can never make a model more than twice as fast.', at='speculative-decoding-with-mtp-and-dspark')
def _():
    for a in (0, 0.3, 0.5, 0.85, 0.9, 1): close(drafts(a, 1), 1 + a, 1e-12)
    close(2 * drafts(0.5, 1), 3, 1e-12); close(drafts(0.85, 1), 1.85, 1e-12); assert 1.8 < drafts(0.85, 1)


@eq('many-guesses', 'Tokens per step with several guesses',
    tex=r'''\text{tokens per step} = 1 + a + a^2 + \dots + a^g = \frac{1 - a^{g+1}}{1 - a}''',
    kind='paper', source='Leviathan et al., Eq. 1', url=SPEC,
    matters='Late guesses are worth little unless almost every guess is accepted.', at='speculative-decoding-with-mtp-and-dspark')
def _():
    for a in (0.1, 0.5, 0.7, 0.9):
        for g in range(1, 8):
            close(drafts(a, g), sum(a ** i for i in range(g + 1)), 1e-12); close(drafts(a, g), (1 - a ** (g + 1)) / (1 - a), 1e-12)
    close(drafts(0.5, 2), 1.75, 1e-12); close(drafts(0.5, 3) - drafts(0.5, 2), 0.125, 1e-12)


@eq('spec-speedup', 'The real gain of guessing',
    tex=r'''S = \frac{(1 + a) \times t_{\text{plain}}}{t_{\text{spec}}}''',
    kind='derived', source='Our own ratio; the same as Theorem 3.8 of Leviathan et al. with one guess', url=SPEC,
    matters='If the check costs more than the extra tokens bring, guessing makes the model slower.', at='speculative-decoding-with-mtp-and-dspark')
def _():
    g = np.random.default_rng(0); n = 400_000                 # write tokens step by step and time them
    tokens = 1 + (g.random(n) < 0.9); close((tokens.sum() / (n * 12)) / (1 / 10), 1.58, 5e-3)
    for _ in range(50):
        a, c = R.random(), R.random(); close((1 + a) * 1 / (1 + c), (1 - a ** 2) / ((1 - a) * (c + 1)), 1e-9)
    assert 1.2 * 10 / 13 < 1


@eq('dp-attention', 'The weights on one GPU when a part is copied',
    tex=r'''M_{\text{GPU}} = A + \frac{S - A}{p}''',
    kind='derived', source='Our own count', url='',
    matters='The copy leaves about 10 GB less for the KV cache on every GPU.', at='the-recipes-model-by-model')
def _():
    for _ in range(100):                                      # place the bytes GPU by GPU; the copies are the only extra
        p, copied, piece = R.randint(1, 16), R.randint(0, 50), R.randint(1, 50); file = copied + p * piece
        gpus = [copied + piece for _ in range(p)]
        assert sum(gpus) == file + (p - 1) * copied; close(gpus[0], copied + (file - copied) / p, 1e-9)
    close(2 + 8 / 4, 4, 1e-9); a = FIT['v3']['mla_all_layers'] / 1e9; close(a, 11.4, 0.05)
    close(a + (688.6 - a) / 8, 96.1, 0.05); close(688.6 / 8, 86.1, 0.05); close(141 - 96.1, 45, 0.5)


# ---------------------------------------------------------------- the wire
def trip(n, k, d, W, out=1, back=2):
    """Send every number of every copy of every token, then take it back; count the bytes."""
    b = 0
    for _ in range(n):
        for _ in range(k): b += d * out; b += d * back
    return b / W


@eq('wire-trip', 'The time of one dispatch and one combine',
    tex=r'''t_{\text{trip}} = \frac{(s_{\text{out}} + s_{\text{back}}) \times n \times k \times d}{W}''',
    kind='paper', source='Insights into DeepSeek-V3 (ISCA 2025), section 2.3.2', url=ISCA,
    matters='It is time that no faster GPU can remove; only a faster wire can.', at='how-fast-can-expert-parallelism-be')
def _():
    close(trip(1, 1, 1000, 3000), 1, 1e-12); close(trip(32, 9, 7000, 50e9) * 1e6, 120.96, 1e-6); close(trip(32, 9, 7000, 900e9) * 1e6, 6.72, 1e-6)


@eq('tpot', 'The shortest time for one token',
    tex=r'''\text{TPOT} = 2 \times L \times t_{\text{trip}}''',
    kind='paper', source='Insights into DeepSeek-V3 (ISCA 2025), section 2.3.2', url=ISCA,
    matters='With 50 GB/s wires no user can get more than 67 tokens per second, on any GPU.', at='how-fast-can-expert-parallelism-be', main=True)
def _():
    def step(L, t):                                           # one wire, two micro-batches that take turns, no compute time
        clock = 0.0
        for _ in range(L):
            for _ in range(2): clock += t
        return clock
    close(step(3, 1), 6, 1e-12); s = step(61, trip(32, 9, 7000, 50e9))
    close(s * 1e6, 14757, 0.5); close(s * 1e3, 14.76, 5e-3); close(1 / s, 67.8, 0.05)
    s = step(61, trip(32, 9, 7000, 900e9)); close(s * 1e3, 0.82, 5e-3); close(1 / s, 1219.8, 0.05)


# ---------------------------------------------------------------- one day in February 2025
IN, HIT, OUT, NODES = 608e9, 342e9, 168e9, 226.75


@eq('node-split', 'How many nodes read and how many write',
    tex=r'''n_{\text{nodes}} = \frac{T_{\text{in}}}{86{,}400 \times x_{\text{in}}} + \frac{T_{\text{out}}}{86{,}400 \times x_{\text{out}}}''',
    kind='derived', source='Our own sum from the Day 6 overview', url=DAY6,
    matters='It checks the published numbers against each other, and shows that writing needs most of the fleet.', at='how-many-nodes-read-and-how-many-write')
def _():
    n = lambda T, x: T / (24 * 60 * 60 * x)
    close(n(864_000, 10) + n(864_000, 5), 3, 1e-9)
    r, w = n(IN, 73.7e3), n(OUT, 14.8e3); close(r, 95.5, 0.05); close(w, 131.4, 0.05); close(r + w, 226.9, 0.05)
    assert abs(r + w - NODES) / NODES < 0.005                 # an independent published number: the average node count
    close(w / (r + w), 0.58, 5e-3); close(OUT / (IN + OUT), 0.22, 5e-3)


@eq('cache-hits', 'What is left to read after the cache',
    tex=r'''T_{\text{read}} = (1 - h) \times T_{\text{in}}''',
    kind='derived', source='The definition of the hit share; inputs from the Day 6 overview', url=DAY6,
    matters='Without the cache on disk the GPUs would read 2.3 times as many tokens.', at='what-the-cache-on-disk-saves')
def _():
    toks = [i < 5 for i in range(10)]; assert sum(not t for t in toks) == (1 - 0.5) * 10
    h = HIT / IN; close(h, 0.5625, 1e-9); close((1 - h) * IN / 1e9, 266, 1e-6); close(IN / (IN - HIT), 2.3, 0.05)


@eq('streams', 'How many conversations one node writes at once',
    tex=r'''q = \frac{x_{\text{out}}}{v}''',
    kind='derived', source='Our own division; inputs from the Day 6 overview', url=DAY6,
    matters='Hundreds of caches must sit in the memory of one node at the same time.', at='what-the-cache-on-disk-saves')
def _():
    assert sum(20 for _ in range(5)) / 20 == 5
    q = 14.8e3 / 21; close(q, 705, 0.5); close(q / 8, 88, 0.5); close(4989 * 70_272 / 1e6, 350.6, 0.05)
    close(88 * 350.6 / 1e3, 30.9, 0.05); assert 5 * 88 * 0.3506 > 80; close(14.8e3 / 8, 1850, 1e-9)


COST, REPORTED = NODES * 8 * 24 * 2, 562_027


@eq('cost-profit-margin', "DeepSeek's 545%",
    tex=r'''m = \frac{R - C}{C}''',
    kind='derived', source='Our reading of the "cost profit margin" in the Day 6 overview', url=DAY6,
    matters='It is profit over cost at full R1 prices, so it is not the profit of the company.', at='the-famous-sum', main=True)
def _():
    close((30 - 10) / 10, 2.0, 1e-9); close(COST, 87_072, 1e-6)
    rev = HIT / 1e6 * 0.14 + (IN - HIT) / 1e6 * 0.55 + OUT / 1e6 * 2.19
    close(rev, 562_100, 0.5); close(rev - REPORTED, 73, 0.5); close(100 * (REPORTED - COST) / COST, 545, 0.5)
    assert abs(100 * (REPORTED - COST) / REPORTED - 545) > 100 and abs(100 * REPORTED / COST - 545) > 50


@eq('margin-over-revenue', 'The usual profit margin from the markup',
    tex=r'''\frac{R - C}{R} = \frac{m}{1 + m}''',
    kind='derived', source='Our own algebra', url='',
    matters='The usual margin can never pass 100%, so 545% must be another quantity.', at='the-famous-sum')
def _():
    import sympy as sp
    r, c = sp.symbols('R C', positive=True); m = (r - c) / c
    assert sp.simplify((r - c) / r - m / (1 + m)) == 0
    close(2 / 3, 0.667); close((REPORTED - COST) / REPORTED, 0.845); close(5.45 / 6.45, 0.845)

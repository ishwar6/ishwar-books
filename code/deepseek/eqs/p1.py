"""The equations of code/deepseek/part1.md: the two sizes of a model, the share, the cache hit rate and the training cost."""
import json, pathlib, random
from bench import eq, close

RES = pathlib.Path(__file__).resolve().parent.parent / 'results'
V3 = 'https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json'


def tensors(c):
    """Every weight tensor of a V3 model as (kind, layer, expert, number of weights), listed one by one from config.json."""
    d, V, h = c['hidden_size'], c['vocab_size'], c['num_attention_heads']
    out = [('embed', -1, None, V * d), ('head', -1, None, V * d), ('norm', -1, None, d)]
    for l in range(c['num_hidden_layers']):
        qk = c['qk_nope_head_dim'] + c['qk_rope_head_dim']
        a = [d * c['q_lora_rank'], c['q_lora_rank'], c['q_lora_rank'] * h * qk, d * (c['kv_lora_rank'] + c['qk_rope_head_dim']),
             c['kv_lora_rank'], c['kv_lora_rank'] * h * (c['qk_nope_head_dim'] + c['v_head_dim']), h * c['v_head_dim'] * d]
        out += [('attn', l, None, n) for n in a] + [('norm', l, None, d)] * 2
        if l < c['first_k_dense_replace']:
            out += [('dense', l, None, d * c['intermediate_size'])] * 3
        else:
            out.append(('router', l, None, d * c['n_routed_experts']))
            for e in range(c['n_routed_experts']): out += [('routed', l, e, d * c['moe_intermediate_size'])] * 3
            out += [('shared', l, 0, d * c['moe_intermediate_size'])] * 3
    return out


C = json.load(open(RES / 'configs/DeepSeek-V3.json')); T = tensors(C)
def size(*kinds): return sum(n for k, _, _, n in T if k in kinds)
TOTAL = sum(n for *_, n in T)
def picked(seed=0):
    """The weights one token uses when the router picks 8 random experts in each layer."""
    r = random.Random(seed); pick = {l: set(r.sample(range(256), 8)) for l in range(61)}
    return sum(n for k, l, e, n in T if k != 'routed' or e in pick[l])
P = 3 * 7168 * 2048


@eq('total-params', 'Every weight the model stores',
    tex=r'''N_{\text{total}} = N_{\text{always}} + (E + s)\, P\, L_{\text{moe}}''',
    kind='derived', source='Our own count from config.json', url=V3,
    matters='The total decides how much memory the model needs, used or not.', at='how-671b-becomes-37b', main=True)
def _():
    always = size('embed', 'head', 'norm', 'attn', 'dense', 'router')
    assert P == 44_040_192 and TOTAL == always + (256 + 1) * P * 58
    close(TOTAL / 1e9, 671.0, 0.05); close(257 * P * 58 / 1e9, 656.5, 0.05); close(always / 1e9, 14.56, 5e-3)
    for k, v in dict(attn=11.41, embed=0.93, head=0.93, dense=1.19, router=0.11).items(): close(size(k) / 1e9, v, 5e-3)
    assert sum(n for k, l, _, n in T if k == 'attn' and l == 5) == 187_107_328 and size('embed') == 129_280 * 7_168
    scorer = 61 * (1536 * 64 * 128 + 7168 * 128 + 7168 * 64 + 2 * 128); close((TOTAL + scorer) / 1e9, 671.9, 0.05)   # V3.2
    assert 10 + 4 * 5 * 2 == 50


@eq('active-params', 'The weights that work on one token',
    tex=r'''N_{\text{active}} = N_{\text{always}} + (k + s)\, P\, L_{\text{moe}}''',
    kind='derived', source='Our own count; the V3 weight notes give 36.6B without the embedding',
    url='https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md',
    matters='The active size decides how much work each token costs, and so the speed.', at='how-671b-becomes-37b', main=True)
def _():
    always = TOTAL - size('routed', 'shared')
    for s in range(5): assert picked(s) == always + (8 + 1) * P * 58
    close(picked() / 1e9, 37.55, 5e-3); close((picked() - size('embed')) / 1e9, 36.6, 0.05); close(9 * P * 58 / 1e9, 23.0, 0.05)
    assert 10 + 1 * 5 * 2 == 20


@eq('idle-params', 'The weights that sit idle for one token',
    tex=r'''N_{\text{total}} - N_{\text{active}} = (E - k)\, P\, L_{\text{moe}}''',
    kind='derived', source='Our own subtraction of the two counts', url=V3,
    matters='These are the weights you must store but do not compute with.', at='how-671b-becomes-37b')
def _():
    assert TOTAL - picked(3) == (256 - 8) * P * 58
    close((TOTAL - picked()) / 1e9, 633.5, 0.05); close((TOTAL - picked() + size('embed')) / 1e9, 634.4, 0.05); assert 50 - 20 == (4 - 1) * 5 * 2


@eq('active-share', 'The share of the model that one token uses',
    tex=r'''\text{share} = \frac{N_{\text{active}}}{N_{\text{total}}}''',
    kind='derived', source='Our division of the published sizes', url='https://arxiv.org/abs/2412.19437',
    matters='It compares models of different size, and it falls with each DeepSeek generation.', at='the-share-of-the-model-that-one-token-uses')
def _():
    close((picked() - size('embed')) / TOTAL, 0.055); close(9 / 257, 0.035)
    for a, b, s in ((21, 236, 8.9), (37, 671, 5.5), (13, 284, 4.6), (49, 1600, 3.1), (8, 552, 1.4), (16, 552, 2.9)): close(100 * a / b, s, 0.05)


@eq('hit-rate', 'The share of the input that a cache serves',
    tex=r'''h = \frac{T_{\text{hit}}}{T_{\text{hit}} + T_{\text{miss}}}''',
    kind='standard', source='The definition of a hit rate; DeepSeek API docs, Context Caching', url='https://api-docs.deepseek.com/guides/kv_cache',
    matters='A hit is text the model does not have to read again, so this share decides how much reading is left.', at='count-what-is-read-and-what-is-written')
def _():
    def day(requests, prompt, shared):                      # serve the requests one by one: the shared start is a hit
        hit = miss = 0
        for _ in range(requests):
            for t in range(prompt): hit, miss = (hit + 1, miss) if t < shared else (hit, miss + 1)
        return hit, miss
    hit, miss = day(100, 2000, 1500); hit, miss = hit * 100, miss * 100      # 100 requests counted, 10,000 in the text
    assert (hit, miss, hit + miss, 10_000 * 500) == (15_000_000, 5_000_000, 20_000_000, 5_000_000)
    close(hit / (hit + miss), 0.75, 1e-12); h, m = day(1, 10, 8); close(h / (h + m), 0.8, 1e-12); assert m == 2


@eq('training-cost', 'GPU hours times the price of an hour (inline)', tex=[], kind='count',
    source='DeepSeek-V3 report, Table 1; R1 in Nature', url='https://arxiv.org/abs/2412.19437',
    matters='The famous price covers one training run at a rental price, and nothing else.', at='2024-experts-latent-attention-and-v3')
def _():
    close((2664 + 119 + 5) * 1e3 * 2 / 1e6, 5.576, 1e-9)   # pre-training, context extension, post-training
    close(147 * 2, 294, 1e-9); assert 101 + 5 + 41 == 147


@eq('v2-cache-saving', 'How much smaller the cache of V2 is (inline)', tex=[], kind='derived',
    source='DeepSeek-V2, abstract and Table 1', url='https://arxiv.org/abs/2405.04434',
    matters='Part of the famous 93.3% comes from fewer bits and not from the new attention.', at='2024-experts-latent-attention-and-v3')
def _():
    c = json.load(open(RES / 'configs/deepseek-llm-67b-base.json')); v = json.load(open(RES / 'configs/DeepSeek-V2.json'))
    dense = 2 * c['num_hidden_layers'] * c['num_key_value_heads'] * (c['hidden_size'] // c['num_attention_heads']) * 2
    n = v['num_hidden_layers'] * (v['kv_lora_rank'] + v['qk_rope_head_dim'])
    assert dense == 389_120 and n * 2 == 69_120 and n * 6 / 8 == 25_920
    close(1 - n * 2 / dense, 0.822); close(1 - n * 6 / 8 / dense, 0.933)

"""Small sums for source 3: how many earlier tokens one new token reads in each design, the memory of Gemma 4, and the toy examples on the pages.
Everything comes from published settings (named beside each line). No model is loaded. Writes results/part3_costs.json."""
import json, math
import torch

N = 131072
OUT = {'n': N}
GiB = 2 ** 30

# a. one new token after N tokens: entries read in full, and things that only get a quick score
root = round(math.sqrt(N))
reads = {
    'full': (N, 0),
    'sparse_transformer_strided': (root + round(N / root), 0),          # l = sqrt(n): l near ones, and every l-th one
    'longformer_window_512': (512, 0),                                       # plus its few global tokens
    'bigbird': (2 * 64 + 3 * 64 + 3 * 64, 0),                                # g = 2b, w = 3b, r = 3b, b = 64
    'routing_sqrt_n': (root, root),                                          # k = sqrt(n) clusters of n/k tokens
    'nsa': (N // 16 + 16 * 64 + 512, N // 16),                               # one summary for each 16 tokens, 16 blocks of 64, window 512
    'moba_4096x12': (12 * 4096, N // 4096),                                  # blocks of 4,096, top 12 (own block included)
    'infllm_v2': (96 * 64, N // 16 + N // 64),                               # 1 + 32 + 63 blocks of 64; one summary for each 16 tokens, and a coarser one for each 64
    'dsa': (2048, N),
    'msa': (16 * 128, N),                                                    # 16 blocks of 128
    'v4_csa_flash': (512 + 128, N // 4),                                     # top 512 notes of 4 tokens, window 128
    'v4_hca': (N // 128 + 128, 0),
}
OUT['one_new_token'] = {k: {'read': r, 'scored': s, 'share_read': round(r / N, 5)} for k, (r, s) in reads.items()}
for k, (r, s) in reads.items():
    print(f'a. {k:28s} reads {r:7,}   quick scores {s:7,}   read {r / N * 100:6.2f}% of {N:,}')

# b. Sparse Transformer: l + n/l is smallest at l = sqrt(n); and every pair is linked by two steps
def strided(i, l): return {j for j in range(max(0, i - l + 1), i + 1)}, {j for j in range(i + 1) if (i - j) % l == 0}
OUT['strided'] = {}
for n in (16, 1024, 16384, N):
    l = round(math.sqrt(n))
    best = min(range(1, n + 1), key=lambda a: a + n / a)
    OUT['strided'][n] = {'l': l, 'best_l': best, 'reads': round(l + n / l, 1), 'times_fewer': round(n / (l + n / l), 1)}
    print(f'b. n = {n:7,}: best l = {best}, reads at most {l + n / l:,.0f} of {n:,}, {n / (l + n / l):.1f} times fewer')
ok = all(any(j in strided(m, 4)[1] for m in strided(i, 4)[0]) for i in range(64) for j in range(i + 1))
OUT['strided']['two_steps_reach_all'] = ok
print('b. 64 tokens, l = 4: a near step and then a long step reach every earlier token:', ok)

# c. Gemma 4 31B (config.json: 60 layers, 10 global; local 16 KV heads x 256, global 4 KV heads x 512; report: global values = keys, p-RoPE p = 0.25)
loc = 16 * 256 * 2 * 2
glo_kv = 4 * 512 * 2 * 2                         # keys and values stored apart
glo = 4 * 512 * 2 * 1.25                         # one shared vector, and the quarter that is turned is stored once more
T = 262144
OUT['gemma4_31b'] = {'bytes_local': loc, 'bytes_global_plain': glo_kv, 'bytes_global': glo, 'saved': 1 - glo / glo_kv,
                     'global_GiB': 10 * glo * T / GiB, 'local_GiB': 50 * loc * 1024 / GiB, 'all_like_local_GiB': 60 * loc * T / GiB}
g = OUT['gemma4_31b']
print(f"c. Gemma 4 31B at {T:,}: global {glo:,.0f} bytes/token/layer (plain {glo_kv:,}, saves {g['saved'] * 100:.1f}%), local {loc:,}")
print(f"c. global layers {g['global_GiB']:.1f} GiB, local layers {g['local_GiB']:.2f} GiB, together {g['global_GiB'] + g['local_GiB']:.1f} GiB; 60 global layers built like the local ones: {g['all_like_local_GiB']:.0f} GiB")

# d. limit of a mix: L / L_global
for name, L, G in (('Gemma 3 27B', 62, 10), ('Gemma 4 31B', 60, 10), ('gpt-oss-20b', 24, 12), ('MiMo-V2-Flash', 48, 9), ('3 to 1', 4, 1)):
    print(f'd. {name}: at most {L / G:.1f} times less')

# e. toys: a hash by hand, blocks by mean and by max
R = torch.tensor([[1., -1.], [2., 1.]])
toy = {}
for n, v in (('x', (3., 1.)), ('y', (2., 1.)), ('z', (-2., 1.))):
    a = torch.tensor(v) @ R
    a = torch.cat([a, -a])
    toy[n] = {'xR,-xR': a.tolist(), 'bucket': int(a.argmax()) + 1}
ang = lambda a, b: math.degrees(math.acos(sum(p * q for p, q in zip(a, b)) / math.hypot(*a) / math.hypot(*b)))
toy['angle_xy'], toy['angle_xz'] = ang((3, 1), (2, 1)), ang((3, 1), (-2, 1))
q = torch.tensor([1., 2.])
B = {'1': [(1., 0.), (1., 2.)], '2': [(2., 0.), (0., 0.)], '3': [(0., 3.), (0., -3.)]}
toy['blocks'] = {k: {'by_mean': float(q @ torch.tensor(v).mean(0)), 'keys': [float(q @ torch.tensor(u)) for u in v], 'by_max': max(float(q @ torch.tensor(u)) for u in v)} for k, v in B.items()}
OUT['toy'] = toy
print('e.', json.dumps(toy))

# f. bytes that one layer keeps for the scout, and index reuse in GLM-5.2 (config.json: 21 of 78 layers run the indexer)
OUT['glm52'] = {'layers': 78, 'index_layers': 21, 'left': 21 / 78}
print(f'f. GLM-5.2: {21 / 78 * 100:.0f}% of the layers run the indexer')
V3, V4 = 131072 * 8192 + 2048 * 73728, 131072 * 8192 * 0.25 + 2048 * 73728
OUT['reuse'] = {'dsa_scores_one_token': V3, 'with_quarter_of_the_indexers': V4, 'dense': 131072 * 73728}
print(f'f. one new token at 131,072, settings of V3.2: {131072 * 73728 / 1e9:.2f} billion dense, {V3 / 1e9:.2f} with DSA, {V4 / 1e9:.2f} if one layer in four runs the indexer')
json.dump(OUT, open('results/part3_costs.json', 'w'), indent=1)

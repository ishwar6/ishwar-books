"""The counts of source 2, from the published config files (read in January 2027). Writes results/part2_counts.json."""
import json
K = 1024
out = {}

# 1. GQA today: bytes that one token adds for good, 2 bytes per number. `grow` = layers whose store grows with the text.
rows = [  # model, released, query heads, pairs, numbers per head, layers, grow
    ('Llama 3.1 8B', '2024-07', 32, 8, 128, 32, 32), ('Qwen3-8B', '2025-04', 32, 8, 128, 36, 36),
    ('Qwen3-235B-A22B', '2025-04', 64, 4, 128, 94, 94), ('GLM-4.5', '2025-07', 96, 8, 128, 92, 92),
    ('gpt-oss-120b', '2025-08', 64, 8, 64, 36, 18), ('Olmo 3 7B', '2025-11', 32, 32, 128, 32, 8),
    ('MiniMax-M2.5', '2026-02', 48, 8, 128, 62, 62), ('Qwen3.5-397B-A17B', '2026-02', 32, 2, 256, 60, 15),
    ('MiniMax-M3', '2026-06', 64, 4, 128, 60, 60), ('Qwen4-35B-A3B', '2026-12', 16, 2, 256, 40, 10)]
out['gqa'] = []
for n, when, hq, hkv, d, L, grow in rows:
    b = 2 * grow * hkv * d * 2
    out['gqa'].append(dict(model=n, released=when, query_heads=hq, pairs=hkv, group=hq // hkv, head_dim=d, layers=L, growing_layers=grow, kib_per_token=b / K))
    print(f'{n:20s} {when}  {hq:3d} query heads, {hkv:2d} pairs, groups of {hq // hkv:2d}, {d} numbers, {grow} of {L} layers grow: {b / K:6.1f} KiB per token')

# 2. MLA today
for n, L in (('DeepSeek-V3', 61), ('Kimi K2.5', 61), ('Mistral Large 3', 61), ('GLM-5', 78)):
    print(f'{n:16s} {L} x (512 + 64) x 2 = {L * 576 * 2} bytes = {L * 576 * 2 / K:.2f} KiB'); out.setdefault('mla', {})[n] = L * 576 * 2

# 3. The weights of one attention layer of DeepSeek-V3
d, H, dq, dc, dr, dn, dv = 7168, 128, 1536, 512, 64, 128, 128
m = {'query squeeze': d * dq, 'queries': dq * H * (dn + dr), 'note': d * dc, 'position key': d * dr, 'keys from the note': dc * H * dn, 'values from the note': dc * H * dv, 'output': H * dv * d}
full = {'queries': d * H * (dn + dr), 'keys': d * H * (dn + dr), 'values': d * H * dv, 'output': H * dv * d}
kv = m['note'] + m['position key'] + m['keys from the note'] + m['values from the note']
for k, v in m.items(): print(f'MLA   {k:22s} {v:12,}')
print(f'MLA   sum {sum(m.values()):,}; without MLA {sum(full.values()):,}; ratio {sum(full.values()) / sum(m.values()):.2f}')
print(f'keys and values only: {kv:,} against {full["keys"] + full["values"]:,}: {(full["keys"] + full["values"]) / kv:.1f} times fewer')
print(f'61 layers: {61 * sum(m.values()):,} against {61 * sum(full.values()):,}')
out['mla_weights'] = dict(parts=m, total=sum(m.values()), full=full, full_total=sum(full.values()), kv=kv, kv_full=full['keys'] + full['values'])

# 4. Layers that share: Gemma 4 E2B (35 layers, every fifth is global; the last 20 reuse)
G, W = 2 * 1 * 512 * 2, 2 * 1 * 256 * 2                       # bytes per token of one global layer and one window layer
T = 131072
own, every = 3 * G, 7 * G
print(f'Gemma 4 E2B: one global layer {G} bytes, one window layer {W} bytes per token')
print(f'  grows by {own} bytes per token (without sharing {every}); windows {12 * W * 512 / 2**20} MiB (without sharing {28 * W * 512 / 2**20} MiB)')
a, b = own * T + 12 * W * 512, every * T + 28 * W * 512
print(f'  one chat of 131,072 tokens: {a / 2**20:.0f} MiB against {b / 2**20:.0f} MiB, {b / a:.2f} times less')
out['gemma4_e2b'] = dict(shared_mib=a / 2**20, unshared_mib=b / 2**20, per_token=own, per_token_unshared=every)

# 4b. Mistral Large 4: 54 layers with a position key, 18 without; 9 of the 18 read the note of layer 35
with_sharing, alone = 54 * (512 + 64) + 9 * 512, 54 * (512 + 64) + 18 * 512
print(f'Mistral Large 4: {with_sharing * 2} bytes = {with_sharing * 2 / K:.2f} KiB per token (without sharing {alone * 2 / K:.2f}), index keys not counted')
out['mistral_large_4'] = dict(bytes=with_sharing * 2, without_sharing=alone * 2)

# 5. Which savings multiply: one chat of 131,072 tokens with the sizes of Llama 3.1 8B
size = lambda L=32, H=8, bits=16, keep=1.0: 2 * L * H * 128 * bits / 8 * T * keep / 2**30
steps = [('32 pairs (MHA)', size(H=32)), ('8 pairs (GQA)', size()), ('and 4 bits, with steps and lowest values', size(bits=5)),
         ('and one store for two layers', size(L=16, bits=5)), ('and a quarter of the tokens', size(L=16, bits=5, keep=.25))]
for n, g in steps: print(f'{n:44s} {g:8.3f} GiB   {steps[0][1] / g:6.1f} times smaller')
out['multiply'] = [dict(step=n, gib=g) for n, g in steps]
json.dump(out, open('results/part2_counts.json', 'w'), indent=1)

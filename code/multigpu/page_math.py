"""The small sums of the Part 7 page that no other script prints: the opening, the memory count, the step limits,
the refinements of the two-server estimate, the overlap of the KV transfer, and the steps of the interference picture.
A calculation from published shapes and peak numbers, not a benchmark. Run: python code/multigpu/page_math.py
-> results/page_math.json"""
import contextlib, io, json
from common import LLAMA, DSV3, GPUS, LINKS, RES, GiB, llama_params, kv_bytes_per_token, dsv3_prefill_s, save
from disagg_sim import iter_time, attn_flops, P, PEAK, W_BYTES, KV_TOK, HBM as HBM_SIM
with contextlib.redirect_stdout(io.StringIO()):     # it prints its own report when it is imported
    from layout_model import ASSUME, allreduce, G, NV, IB

out = {}


def put(name, **kv):
    out[name] = kv
    print(f'{name}: ' + ', '.join(f'{k} {v:,.4g}' if isinstance(v, float) else f'{k} {v}' for k, v in kv.items()))


c8, c70, c405 = (LLAMA[f'Llama 3.1 {s}'] for s in ('8B', '70B', '405B'))
HBM, F, A = G['hbm'], G['bf16'], ASSUME['alpha_nvlink_us'] * 1e-6
W = {s: 2 * llama_params(c) for s, c in (('8B', c8), ('70B', c70), ('405B', c405))}
KV = {s: kv_bytes_per_token(c) for s, c in (('8B', c8), ('70B', c70), ('405B', c405))}
E = {s: 2 * c['vocab'] * c['d'] for s, c in (('8B', c8), ('70B', c70), ('405B', c405))}      # the input table

# The opening: 70B on 8 GPUs, one conversation of 4,096 tokens.
stops = 2 * c70['L']
read = (W['70B'] + 4096 * KV['70B']) / (8 * HBM)
wait, data = stops * 2 * A, stops * 2 * 7 / 8 * c70['d'] * 2 / NV
put('opening', stops=stops, read_ms=read * 1e3, wait_ms=wait * 1e3, data_ms=data * 1e3, step_ms=(read + wait + data) * 1e3,
    talking_share=(wait + data) / (read + wait + data), sent_per_gpu_per_stop_KiB=2 * 7 / 8 * c70['d'] * 2 / 1024)

# Memory for 32 conversations of 8,192 tokens, and the same weights in one byte.
one = 8192 * KV['70B']
put('memory_70b', per_chat_GiB=one / GiB, per_chat_GB=one / 1e9, chats32_GiB=32 * one / GiB, chats32_GB=32 * one / 1e9,
    total_GB=(W['70B'] + 32 * one) / 1e9, three_gpus_GB=3 * 72, four_gpus_GB=4 * 72, one_byte_GB=W['70B'] / 2e9, one_byte_plus_chat_GB=(W['70B'] / 2 + one) / 1e9)
big = 81559 * 2 ** 20
put('nvidia_smi', gpu_GB=big / 1e9, tp2_chats_at_80=int((0.9 * 160e9 - W['70B']) // (4096 * KV['70B'])), tp2_chats=int((0.9 * 2 * big - W['70B']) // (4096 * KV['70B'])),
    usable_GB=0.9 * big / 1e9, tp4_chats=int((0.9 * 4 * big - W['70B']) // (4096 * KV['70B'])), tp8_chats=int((0.9 * 8 * big - W['70B']) // (4096 * KV['70B'])))

# The lowest step time, without the input table.
for s, gpus in (('8B', (1, 2)), ('70B', (2, 8))):
    put(f'limit_{s}', input_table_GB=E[s] / 1e9, read_GB=(W[s] - E[s]) / 1e9, **{f'on_{p}_ms': (W[s] - E[s]) / (p * HBM) * 1e3 for p in gpus})
put('limit_too_long', **{s: W[s] / (W[s] - E[s]) - 1 for s in W})
put('attention_over_cache_70b', share=4 * c70['L'] * 4096 * c70['d'] / (2 * llama_params(c70)))

# TP=8 against two copies at TP=4 for the same conversations on the server, with PCIe in place of NVLink.
step = lambda p, b, beta: (W['70B'] + b * 4096 * KV['70B']) / (p * HBM) + stops * allreduce(b * c70['d'] * 2, p, beta, A)
PCIE = LINKS['PCIe Gen5 x16']
put('pcie', tp8_stops_winning_at_chats=next(n for n in range(2, 400, 2) if step(8, n, PCIE) > step(4, n // 2, PCIE)))

# 405B with TP=16: a two-level exchange (add up inside each server, swap one eighth across, share again), and one copy of the cache.
A_IB = ASSUME['alpha_ib_us'] * 1e-6
def tp16(n, copies, levels, a=A_IB):
    v = n * c405['d'] * 2
    talk = allreduce(v, 8, NV, A) + a + v / 8 / IB if levels == 2 else 2 * a + v / IB
    return (W['405B'] + copies * n * 4096 * KV['405B']) / (16 * HBM) + 2 * c405['L'] * talk
pipe = json.loads((RES / 'two_servers.json').read_text())['rows']
for n in (64, 128):
    put(f'tp16_{n}_chats', direct_two_copies_ms=tp16(n, 2, 1) * 1e3, two_level_two_copies_ms=tp16(n, 2, 2) * 1e3, two_level_one_copy_ms=tp16(n, 1, 2) * 1e3,
        two_level_one_copy_tok_s=n / tp16(n, 1, 2), pipeline_ms=pipe[str(n)]['pp_ms'])
free = 0.9 * 16 * 80e9 - W['405B']
put('fit_405b', weights_GB=W['405B'] / 1e9, usable_GB=0.9 * 16 * 80, free_GB=free / 1e9, chat_GB=4096 * KV['405B'] / 1e9, one_copy=int(free // (4096 * KV['405B'])), two_copies=int(free // (8192 * KV['405B'])))

# Ordinary TP=16 also stores the K and V projection weights of each KV head twice.
twice = 2 * c405['L'] * c405['d'] * c405['Hkv'] * c405['hd'] * 2
put('tp16_projections', extra_GB=twice / 1e9, chats=int((free - twice) // (8192 * KV['405B'])), extra_read_ms=twice / (16 * HBM) * 1e3)

# One stage of the two-server pipeline with 32 conversations: reading, and the 126 all-reduces inside the server.
put('stage_405b', read_ms=(W['405B'] + 32 * 4096 * KV['405B']) / 2 / (8 * HBM) * 1e3, talk_ms=c405['L'] * allreduce(32 * c405['d'] * 2, 8, NV, A) * 1e3,
    hop_ms=(A_IB + 32 * c405['d'] * 2 / IB) * 1e3)

# 8B on two GPUs, 64 conversations of 8,192 tokens: two copies, or one copy at TP=2.
step8 = lambda p, b: (W['8B'] + b * 8192 * KV['8B']) / (p * HBM) + (2 * c8['L'] * allreduce(b * c8['d'] * 2, p, NV, A) if p > 1 else 0)
put('8b_two_gpus', copies_tok_s=64 / step8(1, 32), tp2_tok_s=64 / step8(2, 64), copies_ms=step8(1, 32) * 1e3, tp2_ms=step8(2, 64) * 1e3,
    copies_chats=2 * int((72e9 - W['8B']) // (8192 * KV['8B'])), tp2_chats=int((144e9 - W['8B']) // (8192 * KV['8B'])))

# Pipeline: 4 stages, 12 passes; one conversation makes 3 passes in 12 slots.
put('pipeline', idle_12_passes=3 / 15, idle_one_chat=1 - 3 / 12, idle_16_passes=3 / 19)

# Experts.
q = [8, 1, 2, 1], [4, 1, 2, 5]
put('queues', before=max(q[0]) / 3, after=max(q[1]) / 3, useful_before=3 / max(q[0]), useful_after=3 / max(q[1]))
per_layer, moe = 7168 * 3, DSV3['L'] - DSV3['dense_layers']
put('moe_bytes', eight_trips_MB=8 * per_layer * moe / 1e6, nine_trips_MB=9 * per_layer * moe / 1e6)

# The KV cache of one 8,192-token prompt of 70B moves to another group.
row = next(r for r in json.loads((RES / 'kv_transfer.json').read_text())['rows'] if '70B' in r['model'] and r['tokens'] == 8192)
pre, L = row['prefill_ms'], c70['L']
put('overlap', prefill_ms=pre, can_hide_ms=pre * (L - 1) / L)
for name, key in (('NVLink', 'NVLink path'), ('400G', '1 x 400G NIC'), ('100G', '100G Ethernet')):
    t = row[key]['transfer_ms']
    put(f'overlap_{name}', trip_ms=t, left_ms=max(t / L, t - pre * (L - 1) / L), end_of_reading_plus_trip_ms=pre + t)
put('link_limit', prompts_per_s=IB / one)
pre3_of = lambda T: dsv3_prefill_s(T) * 1e3
pre3 = pre3_of(8192)
trip3 = next(r for r in json.loads((RES / 'kv_transfer.json').read_text())['rows'] if r['model'].startswith('DeepSeek') and r['tokens'] == 8192)['100G Ethernet']['transfer_ms']
put('dsv3_prefill', ms=pre3, ms_1024=pre3_of(1024), ms_32768=pre3_of(32768), ethernet_trip_ms=trip3, ethernet_left_ms=max(trip3 / 61, trip3 - pre3 * 60 / 61))

# The first 256-token slice beside 32 answers of 2,000 tokens, and the longest whole prompt that Llama 3.1 8B reads in 0.5 s (the cost model of disagg_sim.py).
put('slice_256', slice_ms=(2 * P * 256 + attn_flops(0, 256)) / PEAK * 1e3, decode_ms=2 * P * 32 / PEAK * 1e3, reading_ms=(W_BYTES + 32 * 2000 * KV_TOK) / HBM_SIM * 1e3)
fit = next(T for T in range(8000, 16001) if iter_time([], T + 1, attn_flops(0, T + 1)) > 0.5)
put('longest_in_half_a_second', tokens=fit, share_of_long_prompts=(fit - 7999) / 8001)

# A 2,000-token prompt beside 32 running conversations of 2,000 tokens (Llama 3.1 8B, the cost model of disagg_sim.py).
run = [dict(ctx=2000)] * 32
plain, whole = iter_time(run, 0) * 1e3, iter_time([], 2000, attn_flops(0, 2000)) * 1e3
put('interference', step_ms=plain, prompt_ms=whole, gap_ms=plain + whole, chunk_steps_ms=[round(iter_time(run, n, attn_flops(a, n)) * 1e3, 2) for a, n in ((0, 512), (512, 512), (1024, 512), (1536, 464))])
save('page_math', out)

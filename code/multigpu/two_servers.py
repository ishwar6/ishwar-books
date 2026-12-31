"""Llama 3.1 405B on two servers with 8 H100s each: TP=16 against TP=8 x PP=2, at the same number of conversations.
The same peak-spec roofline as layout_model.py, with two corrections: 16 GPUs share 8 KV heads, so TP=16 stores and reads
the KV cache twice, and only the part of an all-reduce that leaves the server is timed (8 of 16 partners).
A calculation, not a benchmark. Run: python code/multigpu/two_servers.py -> results/two_servers.json"""
from common import LLAMA, GPUS, LINKS, llama_params, kv_bytes_per_token, save
from layout_model import ASSUME, allreduce, G, NV, IB

c = LLAMA['Llama 3.1 405B']
W, KV = 2 * llama_params(c), ASSUME['context_tokens'] * kv_bytes_per_token(c)
A_IB, A_NV, HBM, F = ASSUME['alpha_ib_us'] * 1e-6, ASSUME['alpha_nvlink_us'] * 1e-6, G['hbm'], G['bf16']
FREE = 16 * G['mem'] * ASSUME['usable_fraction'] - W
out = {'fit': {'tp16': int(FREE // (2 * KV)), 'pp': int(FREE // KV)}, 'rows': {}}
print(f"weights {W/1e9:.0f} GB, KV cache per conversation {KV/1e9:.2f} GB; most that fit: TP=16 {out['fit']['tp16']}, TP=8 x PP=2 {out['fit']['pp']}")
for n in (32, 64, 128):
    N = n * c['d'] * 2
    net = 2 * A_IB + 2 * 8 / 16 * N / IB
    tp = max((W + 2 * n * KV) / (16 * HBM), W * n / (16 * F)) + 2 * c['L'] * net
    b = n // 2                                                   # two micro-batches, one in each server
    stage = max((W + b * KV) / 2 / (8 * HBM), W * b / 2 / (8 * F)) + c['L'] * allreduce(b * c['d'] * 2, 8, NV, A_NV)
    hop = A_IB + b * c['d'] * 2 / IB
    tok = 2 * stage + hop
    out['rows'][n] = dict(tp16_ms=tp * 1e3, net_us=net * 1e6, net_ms=2 * c['L'] * net * 1e3, tp16_tok_s=n / tp, pp_stage_ms=stage * 1e3, pp_hop_ms=hop * 1e3, pp_ms=tok * 1e3, pp_tok_s=n / tok, tp16_fits=n <= out['fit']['tp16'])
    print(f"{n:4d} conversations: TP=16 {tp*1e3:5.1f} ms ({2*c['L']*net*1e3:.1f} network), {n/tp:6,.0f} tok/s{'' if n <= out['fit']['tp16'] else ' (does not fit)'}; "
          f"TP=8 x PP=2 stage {stage*1e3:.2f} + hop {hop*1e3:.2f} -> {tok*1e3:5.1f} ms, {n/tok:6,.0f} tok/s")
save('two_servers', out)

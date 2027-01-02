"""How much does the result of disagg_sim.py depend on one assumption of its cost model? There, arithmetic and memory
reads overlap perfectly, so an iteration takes the longer of the two. Here they never overlap, so it takes their sum.
Only the overlap differs; a real GPU can also be slower than both. The chat workload, the same layouts, limits and samples of traffic. A simulation.
Run: python code/multigpu/disagg_overlap.py  -> results/disagg_overlap.json (about 4 minutes)"""
import disagg_sim as d
from common import save


def no_overlap(decode_reqs, prefill_tokens, extra_flops=0.0, earlier=0):
    kv = (sum(r['ctx'] for r in decode_reqs) + earlier) * d.KV_TOK
    flops = 2 * d.P * (len(decode_reqs) + prefill_tokens) + extra_flops
    return (d.W_BYTES + kv) / d.HBM + flops / d.PEAK + d.OVH


d.iter_time = no_overlap
out = {}
print(f'Chat workload, no overlap of arithmetic and memory reads. {d.SEEDS} samples of traffic at each rate. Goodput in requests per second:')
for name, layout in d.LAYOUTS.items():
    res = [d.sweep_point(layout, rate, 'chat') for rate in range(2, 41, 2)]
    good = {k: max([x['rate'] for x in res if x['slo_attainment'][k] >= 0.9], default=0) for k in d.SLOS}
    out[name] = dict(goodput_rps=good, sweep=res)
    print(f'{name}: ' + ', '.join(f'{k.split()[0]} {v}' for k, v in good.items()), flush=True)
save('disagg_overlap', out)

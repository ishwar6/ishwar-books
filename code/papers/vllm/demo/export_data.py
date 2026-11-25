"""Copy the saved numbers that the vLLM demo shows into one small file, src/demos/vllm/results.json.

Every number comes from a saved result of the series; nothing is computed here except rounding and picking:
  results/part3.json  waste and speed of our paged attention against the block size (Part 3)
  results/part4.json  Figures 8 to 10 rebuilt on OPT-125M: block counts, the parents of every beam, memory saved by sharing (Part 4)
  results/part5.json  our simulator of the paper's §6.2 setup: latency curves, capacity, batch sizes, sharing;
                      Figure 19 rebuilt: moving a KV cache block by block against recomputing it (Part 5)
  ../../vllm-colab/vllm_colab_results.json  the real vLLM run on a Colab T4 (LLM Inference, Part 8)
Run: python3 code/papers/vllm/demo/export_data.py
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..', '..'))
RES = os.path.join(HERE, '..', 'results')
load = lambda p: json.load(open(p))
p3, p4, p5 = (load(os.path.join(RES, f'part{i}.json')) for i in (3, 4, 5))
colab = load(os.path.join(ROOT, 'code', 'vllm-colab', 'vllm_colab_results.json'))
r = lambda x, n=4: round(x, n)

out = {
    'sim': {
        'rates': p5['rates'],
        'curves': {ds: {s: [r(v) for v in vals] for s, vals in c.items()} for ds, c in p5['curves'].items()},
        'capacity': {ds: {s: r(v, 2) for s, v in c.items()} for ds, c in p5['capacity'].items()},
        'batch': {ds: {s: r(v['sim'], 2) for s, v in c.items()} for ds, c in p5['batch'].items()},
        'sharing': {ds: {k: r(v, 2) for k, v in c.items()} for ds, c in p5['sharing'].items()},
        'limit': 0.1,
    },
    'fig8': {'prompt_len': p4['fig8']['prompt_len'], 'steps': p4['fig8']['steps'], 'cow': p4['fig8']['cow']},
    'fig9': {'prompt_len': p4['fig9']['prompt_len'], 'history': p4['fig9']['history'], 'steps': p4['fig9']['steps'],
             'cow': p4['fig9']['cow'], 'contiguous_copy': p4['fig9']['contiguous_copy'], 'beams': p4['fig9']['beams']},
    'prefix': {k: p4['prefix'][k] for k in ('len', 'blocks', 'cow')},
    'ours_sharing': {k: {n: r(v, 1) for n, v in c.items()} for k, c in p4['sweep'].items()},
    'block_waste': {b: {'use': r(v['use'], 1), 'mean': v['mean'], 'max': v['max']} for b, v in p3['waste'].items()},
    'swap': {'recompute_ms': r(p5['swap']['recompute_ms'], 1), 'kv_mb': r(p5['swap']['kv_mb'], 1),
             'blocks': {b: {'out': r(v['out_ms'], 1), 'in': r(v['in_ms'], 1)} for b, v in p5['swap']['blocks'].items()}},
    'step': {k: p5['step'][k] for k in ('a', 'b', 'c', 'e', 'max_err')},
    'colab': {
        'gpu': colab['gpu']['name'], 'memory_gib': colab['gpu']['memory_gib'], 'vllm': colab['vllm_version'],
        'model': colab['model'], 'util': colab['gpu_memory_utilization'], 'max_model_len': colab['max_model_len'],
        'start': {k: colab['starts'][0][k] for k in ('kv_cache_memory_gib', 'kv_cache_tokens', 'max_concurrency', 'weights_gib_and_load_s', 'cuda_graphs_s_and_gib')},
        'kv_math': colab['kv_math'],
        'conc': [{'c': b['max_concurrency'], 'out_tok_s': r(b['output_throughput'], 1), 'req_s': r(b['request_throughput'], 2),
                  'tpot': r(b['mean_tpot_ms'], 1), 'ttft': r(b['mean_ttft_ms'], 0), 'n': b['num_prompts']}
                 for k, b in colab['bench'].items() if k.startswith('conc_')],
        'rate': [{'rate': b['request_rate'], 'req_s': r(b['request_throughput'], 2), 'tpot': r(b['mean_tpot_ms'], 1),
                  'ttft': r(b['mean_ttft_ms'], 0), 'e2e': r(b['mean_e2el_ms'] / 1000, 2), 'n': b['num_prompts']}
                 for k, b in colab['bench'].items() if k.startswith('rate_')],
        'prefix': {k: {'req_s': r(colab['bench'][k]['request_throughput'], 2), 'ttft': r(colab['bench'][k]['mean_ttft_ms'], 0),
                       'hit': colab['bench'][k]['prefix_cache_hit_rate'], 'n': colab['bench'][k]['num_prompts'],
                       'prefix_len': colab['bench'][k]['prefix_len'], 'input_len': colab['bench'][k]['input_len'],
                       'output_len': colab['bench'][k]['output_len']} for k in ('prefix_on', 'prefix_off')},
        'preempt': {k: {'req_s': r(colab['bench'][k]['request_throughput'], 2), 'preemptions': colab['bench'][k]['preemptions'],
                        'ttft': r(colab['bench'][k]['mean_ttft_ms'], 0), 'out_tok_s': r(colab['bench'][k]['output_throughput'], 1)}
                    for k in ('preempt_baseline', 'preempt_small_kv')},
        'small_kv_tokens': colab['starts'][3]['kv_cache_tokens'],
        'capacity_req_s': r(colab['capacity_req_s'], 2),
    },
}
path = os.path.join(ROOT, 'src', 'demos', 'vllm', 'results.json')
json.dump(out, open(path, 'w'), indent=1)
print(f'wrote {path}: {os.path.getsize(path):,} bytes')

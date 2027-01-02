"""Background: what changed between the settings files of V3.2, V4-Flash and V4-Pro? We read DeepSeek's three config.json files
(saved in code/deepseek/results/part6_configs) and print the lines that describe the design."""
import json, os
from common import Log, save

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'deepseek', 'results', 'part6_configs')
C = [json.load(open(os.path.join(D, f'DeepSeek-{n}.json'))) for n in ('V3.2', 'V4-Flash', 'V4-Pro')]
ROWS = [('layers', 'num_hidden_layers'), ('width of a token (hidden size)', 'hidden_size'), ('largest position in the settings', 'max_position_embeddings'),
        ('experts to choose from', 'n_routed_experts'), ('chosen experts for each token', 'num_experts_per_tok'), ('shared experts in an expert layer', 'n_shared_experts'), ('first layers without experts', 'first_k_dense_replace'),
        ('layers with a fixed expert table', 'num_hash_layers'), ('expert score', 'scoring_func'), ('entries picked, at most', 'index_topk'),
        ('recent tokens kept in full', 'sliding_window'), ('parallel streams past each layer', 'hc_mult'), ('format of the chosen experts', 'expert_dtype')]

if __name__ == '__main__':
    log, out = Log('v4_partb_configs'), []
    log(f'{"":34}{"V3.2":>12}{"V4-Flash":>14}{"V4-Pro":>14}')
    for name, key in ROWS:
        v = [c.get(key) for c in C]
        log(f'{name:34}' + ''.join(f'{"-" if x is None else f"{x:,}" if isinstance(x, int) else x:>{w}}' for x, w in zip(v, (12, 14, 14))))
        out.append([name, *v])
    r = [c.get('compress_ratios', [])[:c['num_hidden_layers']] for c in C]
    for label, m in (('layers: an entry every 4 tokens', 4), ('layers: an entry every 128 tokens', 128), ('layers: the recent window only', 0)):
        log(f'{label:34}' + ''.join(f'{x.count(m) if x else "-":>{w}}' for x, w in zip(r, (12, 14, 14))))
        out.append([label, *[x.count(m) if x else None for x in r]])
    save('v4_partb_configs', {'rows': out})

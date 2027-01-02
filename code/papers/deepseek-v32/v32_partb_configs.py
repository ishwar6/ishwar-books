"""Background page: compare the published settings files of the models, line by line.
Files: huggingface.co/deepseek-ai/<model>/raw/main/config.json (downloaded once to ~/.cache/papers/v32_configs)."""
import json, os, urllib.request
from common import Log, save

CACHE = os.path.expanduser('~/.cache/papers/v32_configs')


def config(model):
    path = os.path.join(CACHE, model + '.json')
    if not os.path.exists(path):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(f'https://huggingface.co/deepseek-ai/{model}/raw/main/config.json', path)
    return json.load(open(path))


def flat(c, head=''):
    """{'a': {'b': 1}} -> {'a.b': 1}"""
    out = {}
    for k, v in c.items():
        out.update(flat(v, f'{head}{k}.') if isinstance(v, dict) else {head + k: v})
    return out


def diff(a, b):
    a, b = flat(config(a)), flat(config(b))
    return {k: (a.get(k, '(none)'), b.get(k, '(none)')) for k in sorted(set(a) | set(b)) if a.get(k) != b.get(k)}


if __name__ == '__main__':
    log, out = Log('v32_partb_configs'), {}
    for a, b in (('DeepSeek-V3.1', 'DeepSeek-V3.1-Terminus'), ('DeepSeek-V3.1-Terminus', 'DeepSeek-V3.2-Exp'),
                 ('DeepSeek-V3.2-Exp', 'DeepSeek-V3.2'), ('DeepSeek-V3.2', 'DeepSeek-V3.2-Speciale')):
        d = {k: v for k, v in diff(a, b).items() if not k.startswith('auto_map') and v != ([], '(none)')}   # skip the references to Python classes, and an empty list that goes away
        log(f'== {a[9:]} -> {b[9:]}: {len(d)} settings differ')
        for k, (x, y) in d.items():
            log(f'   {k:33s} {str(x):26s} -> {y}')
        out[f'{a[9:]} -> {b[9:]}'] = d
    log('(left out of the second step: three references to Python classes, and the removal of an empty list)')
    c, same = config('DeepSeek-V3.2'), ('num_hidden_layers', 'num_attention_heads', 'n_routed_experts', 'n_shared_experts')
    assert all(config('DeepSeek-' + m)[k] == c[k] for m in ('V3.1', 'V3.1-Terminus', 'V3.2-Exp', 'V3.2-Speciale') for k in same)
    log(f'the same in all five: {c["num_hidden_layers"]} layers, {c["num_attention_heads"]} main heads')
    log(f'   and in each expert layer {c["n_routed_experts"]} routed experts and {c["n_shared_experts"]} shared expert')
    save('v32_partb_configs', out)

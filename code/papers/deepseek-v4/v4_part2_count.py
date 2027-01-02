"""Part 2: count the weights of V4-Flash and V4-Pro from their settings files. The list of weights follows DeepSeek's published model.py,
down to the small ones. test_part2.py compares the sums with the shapes in the headers of DeepSeek's weight files.
Not counted: the scales of the small number formats and the fixed expert tables, because they are not trained weights.
Settings: config.json of each model (saved in code/deepseek/results/part6_configs)."""
import json, os
from common import Log, save

D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'deepseek', 'results', 'part6_configs')
OTHER = 'expert choice, shortcuts, norms'


def expert(c):
    return 3 * c['hidden_size'] * c['moe_intermediate_size']        # three matrices: up, gate, down


def attention(c, m):
    """One attention layer. m is the press ratio of the layer: 4 (CSA), 128 (HCA) or 0 (only the recent window)."""
    d, H, h, dc, g, dg = (c[k] for k in ('hidden_size', 'num_attention_heads', 'head_dim', 'q_lora_rank', 'o_groups', 'o_lora_rank'))
    n = d * dc + dc * H * h + d * h                                 # questions in two steps, one shared entry for each recent token
    n += (H * h // g) * dg * g + g * dg * d                         # the output, in g groups
    n += H + dc + h                                                 # one "look at nothing" number for each head, and two norms
    two = 2 if m == 4 else 1                                        # a CSA card also uses the group before
    if m:
        n += 2 * d * h * two + m * two * h + h                      # what goes on a card, how much each token counts (with its place), a norm
    if m == 4:
        ih, iw = c['index_n_heads'], c['index_head_dim']
        n += dc * ih * iw + d * ih + 2 * d * two * iw + m * two * iw + iw   # the scorer
    return n


def leave_shortcuts(c):
    """The last mixing step: the parallel streams become one again. Then one norm."""
    d, k = c['hidden_size'], c['hc_mult']
    return k * k * d + k + 1 + d


def count(c):
    d, V, k, N = c['hidden_size'], c['vocab_size'], c['hc_mult'], c['n_routed_experts']
    out = {'experts': 0, 'attention': 0, 'word tables': 2 * V * d, OTHER: leave_shortcuts(c), 'extra layer (MTP)': 0}
    active = V * d + leave_shortcuts(c)                             # the output table; of the input table, a token uses one row
    work = {'experts': 0, 'attention': 0, 'output table': V * d, OTHER: leave_shortcuts(c)}
    for i, m in enumerate(c['compress_ratios']):                    # one ratio for each layer, and one for the extra MTP layer
        mix = (2 + k) * k                                           # mHC: one matrix, one row of start values and 3 scales, twice
        a, rest = attention(c, m), N * d + 2 * (mix * k * d + mix + 3) + 2 * d
        rest += N if i >= c['num_hash_layers'] else 0               # the small correction of each expert; the fixed tables need none
        e = (N + c['n_shared_experts']) * expert(c)
        if i == c['num_hidden_layers']:                             # two more matrices (d x d) and two norms join the state and the next token
            out['extra layer (MTP)'] += e + a + rest + 2 * d * d + 2 * d + leave_shortcuts(c); continue
        busy = (c['num_experts_per_tok'] + c['n_shared_experts']) * expert(c)
        out['experts'] += e; out['attention'] += a; out[OTHER] += rest
        work['experts'] += busy; work['attention'] += a; work[OTHER] += rest
        active += a + rest + busy
    assert sum(work.values()) == active
    return out, active, work


if __name__ == '__main__':
    log, res = Log('v4_part2_count'), {}
    for name, paper in (('V4-Flash', '284B, 13B'), ('V4-Pro', '1.6T, 49B')):
        out, active, work = count(json.load(open(os.path.join(D, f'DeepSeek-{name}.json'))))
        total = sum(out.values()); body = total - out['extra layer (MTP)']
        log(f'{name:32}{"all":>10}{"":16}{"at work for one token":>22}')
        for k, w in (('experts', 'experts'), ('attention', 'attention'), ('word tables', 'output table'), (OTHER, OTHER)):
            log(f'  {k:32}{out[k] / 1e9:>8.2f} billion{out[k] / body:>7.1%}{work[w] / 1e9:>14.2f} billion')
        log(f'  {"together":32}{body / 1e9:>8,.1f} billion{"":7}{active / 1e9:>14.2f} billion  (paper: {paper})')
        log(f'  {"the extra layer (MTP) adds":32}{out["extra layer (MTP)"] / 1e9:>8.2f} billion, so {total / 1e9:,.1f} in all')
        res[name] = {**out, 'total': total, 'body': body, 'active': active, 'work': work}
    save('v4_part2_count', res)

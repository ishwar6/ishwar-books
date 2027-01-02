"""Part 2: counts the weights of DeepSeek-V4.1-Flash from its published settings, and compares with the paper: 552 billion in the main model,
196 billion in the lookup tables, 16 billion at work for a written token, 8 billion for a read one.
Only the large matrices are counted. A token uses one row of the input list, so that list does not count as work."""
from common import Log, save
from testlib import config


def count():
    c = config('V4.1-Flash')['text_config']; d, n = c['hidden_size'], c['num_hidden_layers']
    heads = c['num_attention_heads'] * c['head_dim']; r, g = c['o_lora_rank'], c['o_groups']
    expert = 3 * d * c['moe_intermediate_size']
    attention = d * c['q_lora_rank'] + c['q_lora_rank'] * heads + d * c['head_dim'] + heads * r + r * g * d
    words = d * c['vocab_size']
    layer_all = (c['n_routed_experts'] + c['n_shared_experts']) * expert + c['n_routed_experts'] * d + attention
    layer_on = (c['num_experts_per_tok'] + c['n_shared_experts']) * expert + c['n_routed_experts'] * d + attention
    return {'expert': expert, 'attention': attention, 'words': words, 'total': n * layer_all + 2 * words, 'write': n * layer_on + words,
            'read': n // 2 * layer_on, 'rows': sum(c['engram_num_embeddings']), 'tables': sum(c['engram_num_embeddings']) * c['engram_head_dim'], 'experts_share': n * 385 * expert}


if __name__ == '__main__':
    log, r = Log('v41_part2_count'), count()
    log(f'{"one expert":46}{r["expert"]:>20,}')
    log(f'{"attention of one layer, large matrices only":46}{r["attention"]:>20,}')
    log(f'{"list of token vectors (one in, one out)":46}{r["words"]:>20,}')
    log(f'{"the whole main model":46}{r["total"]:>20,}   the paper says 552B')
    log(f'{"  of these, experts":46}{r["experts_share"]:>20,}   {100 * r["experts_share"] / r["total"]:.1f}%')
    log(f'{"at work for a written token (40 layers, output)":46}{r["write"]:>20,}   the paper says 16B')
    log(f'{"at work for a read token (20 layers)":46}{r["read"]:>20,}   the paper says 8B')
    log(f'{"the lookup tables of Part 8":46}{r["tables"]:>20,}   the paper says 196B')
    save('v41_part2_count', r)

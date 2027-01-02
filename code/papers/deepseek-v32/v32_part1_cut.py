"""Part 1b: let every token of a real model read at most k of the tokens so far, and measure how much worse it predicts the next one.
Four ways to choose the k tokens:
  best           the k tokens with the most attention, by the model's own full attention
  recent         the k most recent tokens
  recent + 1st   the same, but the first token of the text always stays (models lean on it: Xiao et al., 2023)
  random         any k tokens
"Best" is an oracle: it computes full attention first and then throws most of it away, so it saves no time.
The paper's lightning indexer (Part 2) is a cheap way to estimate which tokens to keep."""
import torch
import torch.nn.functional as F
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from common import Log, heavy, save

log = Log('v32_part1_cut')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)
out = {}


RULES = ('best', 'recent', 'recent + 1st', 'random')
RULE, KEEP = 'all', 0


def keep_k(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
    """The model's own attention, but each token may read only KEEP of the tokens it can see."""
    g = module.num_key_value_groups
    key, value = key.repeat_interleave(g, 1), value.repeat_interleave(g, 1)      # (B, heads, L, d)
    L = query.shape[2]
    scores = query @ key.transpose(2, 3) * scaling                               # (B, heads, L, L)
    later = torch.ones(L, L, dtype=torch.bool, device=query.device).triu(1)
    scores = scores.masked_fill(later, -torch.inf)
    if RULE != 'all':
        if RULE == 'best':
            rank = scores.float().softmax(-1).sum(1)                             # add the heads: one list for all
        elif RULE.startswith('recent'):
            rank = torch.arange(1, L + 1, device=query.device).float().expand(scores.shape[0], L, L).clone()
            if RULE == 'recent + 1st':
                rank[..., 0] = L + 1                                             # the first token always stays
        else:
            rank = torch.rand(scores.shape[0], L, L, device=query.device)
        rank = rank.masked_fill(later, -1.0)
        chosen = rank.topk(KEEP, -1).indices                                     # (B, L, k)
        keep = torch.zeros_like(rank, dtype=torch.bool).scatter_(-1, chosen, True)
        scores = scores.masked_fill(~(keep & ~later).unsqueeze(1), -torch.inf)
    w = scores.float().softmax(-1).nan_to_num(0.0).to(value.dtype)
    return (w @ value).transpose(1, 2).contiguous(), None


def cut_the_reading():
    global RULE, KEEP
    name = 'Qwen/Qwen2.5-0.5B'
    tok = AutoTokenizer.from_pretrained(name)
    ALL_ATTENTION_FUNCTIONS['keep_k'] = keep_k
    text = '\n'.join(load_dataset('Salesforce/wikitext', 'wikitext-2-raw-v1', split='test')['text'])
    ids = tok(text, return_tensors='pt').input_ids[0]
    W, N = 2048, 8
    batch = ids[:W * N].view(N, W)
    log(f'== Let {name} read at most k tokens ==')
    log(f'text: Wikipedia (WikiText-2 test), {N} pieces of {W:,} tokens; scored on the second half of each piece')

    def loss(model):
        total = []
        for rows in batch.split(2):                              # two pieces at a time
            with torch.no_grad():
                lg = model(rows.to(DEV), use_cache=False).logits[:, W // 2:-1].float()
            total += [F.cross_entropy(a, b.to(DEV)).item() for a, b in zip(lg, rows[:, W // 2 + 1:])]
        return sum(total) / len(total), total

    ref = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(DEV).eval()
    lib, _ = loss(ref)
    ref.config._attn_implementation = 'keep_k'
    base, each = loss(ref)
    log(f'check: library attention {lib:.4f}, our attention with nothing cut {base:.4f}')
    assert abs(lib - base) < 2e-3
    out['base'], out['cut'] = base, {}
    log(f'{"k":>6} {"share read":>11} ' + ' '.join(f'{r:>12}' for r in RULES))
    for k in (16, 32, 64, 128, 256, 512):
        row = []
        for rule in RULES:
            RULE, KEEP = rule, k
            row.append(loss(ref)[0])
        out['cut'][k] = row
        share = k / (0.75 * W)                                   # a scored token can see 1,536 tokens on average
        log(f'{k:>6} {share:>10.1%} ' + ' '.join(f'{v:>12.3f}' for v in row))
    log(f'{"all":>6} {"100.0%":>11} {base:>12.3f}   (lower is better)')


cut_the_reading()
save('v32_part1_cut', out)

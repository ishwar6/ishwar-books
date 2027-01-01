"""How long one training step of the small Gated DeltaNet model takes, with a triangular solve in place of the loop.
The models, data and training loop are those of part4_train.py. Writes results/part4_gdn_time.json.   usage: python part4_gdn_time.py"""
import json, sys
import torch
import torch.nn.functional as F

sys.argv = [sys.argv[0], 'none']
src = open('part4_train.py').read().split("out_path = os.environ.get")[0]      # the models, the data and the loop, without the runs
exec(compile(src, 'part4_train.py', 'exec'))


from part4_fastgdn import fast_kernel


from transformers.models.qwen3_next.modeling_qwen3_next import torch_chunk_gated_delta_rule as ref
torch.manual_seed(0)
q, k, v = (torch.randn(2, 128, 4, 32, device=dev) for _ in range(3))
g, b = -F.softplus(torch.randn(2, 128, 4, device=dev) - 2), torch.sigmoid(torch.randn(2, 128, 4, device=dev))
r = ref(q.cpu(), k.cpu(), v.cpu(), g=g.cpu(), beta=b.cpu(), use_qk_l2norm_in_kernel=True)[0]
OUT = {'max_diff_to_reference': (fast_kernel(q, k, v, g, b)[0].cpu() - r).abs().max().item(), 'seconds_per_step': {}}
print('triangular solve against the Qwen3-Next reference code: max |diff| = %.1e' % OUT['max_diff_to_reference'])
torch_chunk_gated_delta_rule = fast_kernel
for name in ('softmax', 'gdn', 'hybrid'):
    torch.manual_seed(0)
    m = LM(PATTERNS[name], 256).to(dev)
    train(m, 5, 2e-3, lambda g: lm_batch(train_bytes, g), torch.Generator().manual_seed(1))          # warm-up
    _, s = train(m, 20, 2e-3, lambda g: lm_batch(train_bytes, g), torch.Generator().manual_seed(1))
    m = LM(PATTERNS[name], AR_VOCAB).to(dev)
    _, r = train(m, 20, 1e-3, recall_batch, torch.Generator().manual_seed(2))
    OUT['seconds_per_step'][name] = {'books': s / 20, 'recall': r / 20}
    print('%-8s seconds per training step: books %.3f (1,500 steps: %.0f min), recall %.3f (3,000 steps: %.0f min)' % (name, s / 20, s / 20 * 1500 / 60, r / 20, r / 20 * 3000 / 60))
json.dump(OUT, open('results/part4_gdn_time.json', 'w'), indent=1)

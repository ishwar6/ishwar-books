"""Part 8: the real functions of minir1 against the equations, on small numbers and on a tiny random model.
No download and no training: seconds on the CPU. The bench code/deepseek/eqs/r8.py tests the same equations again."""
import json, math, os, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from minir1.grpo import group_advantages, grpo_loss, per_token_logps

log = common.Log('r1_part8_maths')
torch.manual_seed(0)
D = torch.float64


def random_batch(B=8, T=6):
    """Random log-probs of three policies, one advantage for each answer, and a mask with random lengths."""
    new, old, ref = [torch.log(torch.rand(B, T, dtype=D) * 0.9 + 0.05) for _ in range(3)]
    n = torch.randint(1, T + 1, (B,))
    return new, old, ref, torch.randn(B, dtype=D), (torch.arange(T)[None] < n[:, None]).long()


def by_the_equation(new, old, ref, A, mask, eps=0.2, beta=0.04):
    """The loss as two plain sums, written from the equation, one token at a time. Also its slope for each token."""
    G, total, slope = len(A), 0.0, torch.zeros_like(new)
    for i in range(G):
        n = int(mask[i].sum())
        for t in range(n):
            rho = math.exp(new[i, t]) / math.exp(old[i, t]); x = math.exp(ref[i, t]) / math.exp(new[i, t]); a = A[i].item()
            surrogate = min(rho * a, min(max(rho, 1 - eps), 1 + eps) * a)
            total -= (surrogate - beta * (x - math.log(x) - 1)) / n / G
            flat = (a > 0 and rho > 1 + eps) or (a < 0 and rho < 1 - eps)
            slope[i, t] = (-(0 if flat else rho * a) + beta * (1 - x)) / n / G
    return total, slope


log('== our functions against the equations (float64, seed 0)')
worst = 0.0
for _ in range(1000):
    r = torch.randint(0, 3, (8,)).to(D)
    m = r.sum().item() / 8; s = math.sqrt(sum((v - m) ** 2 for v in r.tolist()) / 7)
    worst = max(worst, max(abs(a - (v - m) / (s + 1e-4)) for a, v in zip(group_advantages(r, 8).tolist(), r.tolist())))
log(f'group_advantages, 1,000 random groups of 8: largest difference from Eq. 3 {worst:.1e}')
gap = slope_gap = fd_gap = 0.0
for _ in range(50):
    new, old, ref, A, mask = random_batch()
    new.requires_grad_(True)
    loss, _ = grpo_loss(new, old, ref, A, mask)
    loss.backward()
    want, slope = by_the_equation(new.detach(), old, ref, A, mask)
    gap = max(gap, abs(loss.item() - want)); slope_gap = max(slope_gap, (new.grad - slope).abs().max().item())
    for i, t in [(0, 0), (3, 0), (5, 2)]:              # a small move of one log-probability, up and down
        h = torch.zeros_like(new); h[i, t] = 1e-6
        up, down = [grpo_loss(new.detach() + d, old, ref, A, mask)[0].item() for d in (h, -h)]
        fd_gap = max(fd_gap, abs((up - down) / 2e-6 - new.grad[i, t].item()))
log(f'grpo_loss, 50 random batches of 8 answers: largest difference from the two plain sums {gap:.1e}')
log(f'its slope for each log-probability: from the formula {slope_gap:.1e}, from small moves {fd_gap:.1e}')

log('')
log('== the whole path on a tiny random model')
from transformers import Qwen2Config, Qwen2ForCausalLM
torch.manual_seed(0)
model = Qwen2ForCausalLM(Qwen2Config(vocab_size=23, hidden_size=16, intermediate_size=32, num_hidden_layers=2,
                                     num_attention_heads=2, num_key_value_heads=1)).to(D).eval()
B, P, T = 4, 5, 6
pad = torch.tensor([0, 2, 0, 1]); n = torch.tensor([6, 3, 1, 5])          # left padding of the prompts, answer lengths
batch = dict(prompt_ids=torch.randint(1, 23, (B, P)), prompt_mask=(torch.arange(P)[None] >= pad[:, None]).long(),
             completion_ids=torch.randint(1, 23, (B, T)), completion_mask=(torch.arange(T)[None] < n[:, None]).long())
with torch.no_grad():
    ours = per_token_logps(model, batch)
    alone = torch.zeros(B, T, dtype=D)
    for i in range(B):                                    # each row alone, without padding, full softmax
        ids = torch.cat([batch['prompt_ids'][i, pad[i]:], batch['completion_ids'][i, :n[i]]])[None]
        lp = torch.log_softmax(model(input_ids=ids).logits[0], -1)
        for t in range(n[i]):
            alone[i, t] = lp[P - pad[i] + t - 1, batch['completion_ids'][i, t]]
m = batch['completion_mask'].bool()
log(f'{sum(p.numel() for p in model.parameters()):,} weights, 4 answers of 6, 3, 1 and 5 tokens')
log(f'per_token_logps against a full softmax of each row alone, no padding: largest difference {(ours - alone).abs()[m].max():.1e}')
old = ours - 0.1 * torch.randn(B, T); ref = ours - 0.1 * torch.randn(B, T); A = group_advantages(torch.tensor([2.0, 0.0, 1.0, 0.0]), 4)
f = lambda: grpo_loss(per_token_logps(model, batch), old, ref, A, batch['completion_mask'])[0]
model.zero_grad(); f().backward()
grads = [p.grad.clone() for p in model.parameters()]
worst = 0.0
for _ in range(20):                                       # small moves of ALL weights along 20 random directions
    d = [torch.randn_like(p) for p in model.parameters()]
    size = math.sqrt(sum((v ** 2).sum().item() for v in d)); h = 3e-3
    out = []
    for sign in (1, -1):
        with torch.no_grad():
            for p, v in zip(model.parameters(), d): p.add_(v, alpha=sign * h / size)
            out.append(f().item())
            for p, v in zip(model.parameters(), d): p.add_(v, alpha=-sign * h / size)
    exact = sum((g * v).sum().item() for g, v in zip(grads, d)) / size
    worst = max(worst, abs((out[0] - out[1]) / (2 * h) - exact))
norm = math.sqrt(sum((g ** 2).sum().item() for g in grads))
log(f'gradient of the loss for all weights: size {norm:.4f}; slopes along 20 random directions differ from small moves by at most {worst:.1e}')
# slices of a mini-batch, weighted by their size, give the gradient of the whole mini-batch
model.zero_grad()
for idx in torch.arange(B).split(3):                      # slices of 3 and 1
    sub = {k: v[idx] for k, v in batch.items()}
    (grpo_loss(per_token_logps(model, sub), old[idx], ref[idx], A[idx], sub['completion_mask'])[0] * len(idx) / B).backward()
log(f'slices of 3 and 1 answers against one batch of 4: largest gradient difference {max((p.grad - g).abs().max().item() for p, g in zip(model.parameters(), grads)):.1e}')

log('')
log('== one group by hand: rewards 2, 0, 1, 0, epsilon 0.2, beta 0.04, reference = old policy')
RHO = [[1.5, 1.1, 0.9, 2.0], [0.7, 1.1, 2.0, 2.0], [1.0, 1.3, 1.1, 0.9], [1.3, 2.0, 2.0, 2.0]]   # 2.0 fills the padding places
LEN = [3, 2, 4, 1]
new = torch.log(torch.tensor(RHO, dtype=D)); zero = torch.zeros_like(new)
A = group_advantages(torch.tensor([2.0, 0.0, 1.0, 0.0], dtype=D), 4)
mask = (torch.arange(4)[None] < torch.tensor(LEN)[:, None]).long()
cell = torch.tensor([[grpo_loss(new[i:i+1, t:t+1], zero[:1, :1], zero[:1, :1], A[i:i+1], torch.ones(1, 1))[0].item() for t in range(4)] for i in range(4)])
for i in range(4):
    log(f'  answer {i + 1}: advantage {A[i]:+.4f}, token losses {[round(v, 4) for v in cell[i, :LEN[i]].tolist()]}, mean {cell[i, :LEN[i]].mean():+.4f}')
log(f'loss, grpo_loss {grpo_loss(new, zero, zero, A, mask)[0].item():+.4f}')
log(f'without the mask {grpo_loss(new, zero, zero, A, torch.ones(4, 4))[0].item():+.4f}, one mean over all 10 tokens {(cell * mask).sum().item() / 10:+.4f}')

log('')
log('== the step')
w = torch.nn.Parameter(torch.zeros(4, dtype=D)); opt = torch.optim.AdamW([w], lr=3e-6, betas=(0.9, 0.99), weight_decay=0.0)
w.grad = torch.tensor([0.5, -0.5, 0.0005, -0.0005], dtype=D); opt.step()
log(f'first AdamW step for the gradients 0.5, -0.5, 0.0005, -0.0005: {[f"{v:.3e}" for v in w.tolist()]}')
g = torch.nn.Parameter(torch.zeros(2)); g.grad = torch.tensor([3.0, 4.0]); torch.nn.utils.clip_grad_norm_([g], 1.0)
log(f'clip_grad_norm_ to 1 of the gradient (3, 4): {[round(v, 4) for v in g.grad.tolist()]}')

log('')
log('== the held-out scores')
for name in ('base', 'instruct'):
    e = json.load(open(os.path.join(common.RESULTS, f'r1_part8_eval_{name}.json')))
    p, q, N = e['before']['acc'], e['after']['acc'], e['before']['n']
    se = math.sqrt(p * (1 - p) / N + q * (1 - q) / N)
    b, a = [[o['acc'] for o in e[k]] for k in ('out_before', 'out_after')]
    log(f'{name}: {p:.3f} -> {q:.3f} on {N}: gap {q - p:+.3f}, standard error {se:.4f}, gap / error {(q - p) / se:+.2f}; '
        f'first {len(b)} questions (the saved ones): {sum(y > x for x, y in zip(b, a))} became right, {sum(y < x for x, y in zip(b, a))} became wrong')

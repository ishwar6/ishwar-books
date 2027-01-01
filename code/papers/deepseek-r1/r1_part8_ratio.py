"""Part 8: why is the loss of the TRL check about 64.7? The same fixed batch as r1_part8_check.py (b), then a look at the
tokens with the largest ratio. No training run: two optimiser steps on 8 answers, on the CPU in float32."""
import os, sys, random
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common
from minir1.template import make_prompt
from minir1.grpo import sample_group, per_token_logps, group_advantages, grpo_loss
from minir1.train import load_gsm8k

log = common.Log('r1_part8_ratio')
with common.heavy('part8'):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    name = 'Qwen/Qwen2.5-0.5B-Instruct'
    tok = AutoTokenizer.from_pretrained(name)
    policy = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    train, _ = load_gsm8k()
    random.seed(1); torch.manual_seed(1)
    batch = sample_group(policy, tok, [make_prompt(q['question']) for q in random.sample(train, 2)], 4, 96)
    adv = group_advantages(torch.tensor([2.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0]), 4)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-6, weight_decay=0.0)
    with torch.no_grad():
        start = per_token_logps(policy, batch)
    seen = [start]
    for k in range(2):
        opt.zero_grad()
        lp = per_token_logps(policy, batch)
        grpo_loss(lp, seen[-1], start, adv, batch['completion_mask'])[0].backward()
        if k == 0:
            before = {n: w.detach().clone() for n, w in policy.named_parameters()}
        opt.step()
        if k == 0:      # how far did the first step move each weight, in units of the learning rate?
            size = {n: (w.detach() - before[n]).abs() / 3e-6 for n, w in policy.named_parameters()}
            total = sum(d.numel() for d in size.values())
            near = sum(((d > 0.9) & (d < 1.1)).sum().item() for d in size.values())
            most = max(d.max().item() for d in size.values())
            log(f'first AdamW step: {total:,} weights, {near / total:.4f} of them moved by 0.9 to 1.1 learning rates, largest move {most:.3f}')
            del before, size
        with torch.no_grad():
            seen.append(per_token_logps(policy, batch))
    p0, p1, p2 = [s.exp() for s in seen]
    m = batch['completion_mask'].bool()
    loss, st = grpo_loss(seen[2], seen[1], start, adv, batch['completion_mask'])
    log(f'the batch of the TRL check: {int(m.sum())} real tokens, loss {loss.item():.4f}')
    ratio = p2 / p1
    order = torch.argsort(torch.where(m, ratio, torch.zeros_like(ratio)).flatten(), descending=True)[:5]
    T = m.size(1)
    log('largest ratios (current policy / old policy):')
    for j in order.tolist():
        i, t = divmod(j, T)
        log(f'  answer {i + 1}, token {t + 1} {tok.decode([int(batch["completion_ids"][i, t])])!r}: advantage {adv[i]:+.4f}, '
            f'probability at sampling {p0[i, t]:.3g}, after step 1 {p1[i, t]:.3g}, after step 2 {p2[i, t]:.3g}, ratio {ratio[i, t]:.4g}')
    n = m.sum(1)
    share = (-torch.min(ratio * adv[:, None], ratio.clamp(0.8, 1.2) * adv[:, None]) * m) / n[:, None] / len(n)
    top = share.flatten().sort(descending=True).values
    log(f'part of the loss from the largest token {top[0]:.4f}, from the largest three {top[:3].sum():.4f}, all clipped terms {share.sum():.4f}')
    r = ratio[m]
    log(f'median ratio {r.median():.4f}, tokens with a ratio between 0.8 and 1.2: {((r > 0.8) & (r < 1.2)).float().mean():.4f}')

"""Part 6a: GRPO (Equations 5 and 6) on one group of four answers, first with plain loops, then with PyTorch.
Also: the same rewards with and without the division by the standard deviation, and the proof reward of DeepSeekMath-V2."""
import math
import torch
from common import Log, save

log = Log('v32_part6_group')
R = [1, 0, 0, 0]                                            # only the first answer finds the key
NEW_OVER_OLD = [[1.1, 1.5], [0.9, 0.6], [1.0, 1.0], [1.0, 1.0]]   # Equation 6, for two tokens of each answer
EPS = 0.2


def advantages(rewards):
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]                      # V3.2: the mean only, no division


def reward_part(ratios, adv, eps=EPS):
    """Equation 5 for one group, without the KL term."""
    total = 0
    for r_i, a in zip(ratios, adv):                         # for each answer
        tokens = [min(r * a, max(1 - eps, min(r, 1 + eps)) * a) for r in r_i]
        total += sum(tokens) / len(tokens)                  # average over the tokens of this answer
    return total / len(ratios)                              # average over the group


adv = advantages(R)
log('advantages      ', adv)
for i, (r, a) in enumerate(zip(NEW_OVER_OLD, adv), 1):
    log(f'answer {i}: ratios {r}, value {reward_part([r], [a]):+.4f}')
slow = reward_part(NEW_OVER_OLD, adv)
log(f'reward part of Equation 5: {slow:.4f}')

r, a = torch.tensor(NEW_OVER_OLD), torch.tensor(adv)[:, None]
fast = torch.minimum(r * a, r.clamp(1 - EPS, 1 + EPS) * a).mean(1).mean()
log(f'PyTorch gives             {fast.item():.4f}')
assert abs(fast.item() - slow) < 1e-6

log()
log('-- right answers in a group of 16: top advantage without and with the division')
rows = []
for right in (1, 4, 8, 15):
    x = [1] * right + [0] * (16 - right)
    b = advantages(x); std = math.sqrt(sum(v * v for v in b) / 16)
    rows.append([right, b[0], b[0] / std])
    log(f'{right:>2} of 16 right: mean only {b[0]:.4f}   divided by std {b[0] / std:.4f}   ({1 / std:.2f} times larger)')

log()
log('-- DeepSeekMath-V2, a proof with a gap: verifier score 0.5 (format and self-check quality both 1)')
for name, claim in (('says "there is a gap"', 0.5), ('says "it is perfect"', 1.0)):
    log(f'{name:<22} reward = 0.76 x 0.5 + 0.24 x {1 - abs(claim - 0.5)} = {0.76 * 0.5 + 0.24 * (1 - abs(claim - 0.5)):.2f}')
save('v32_part6_group', {'rows': rows, 'J': slow})

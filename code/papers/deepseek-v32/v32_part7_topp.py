"""Part 7d: Keep Sampling Mask. Four words by hand, then a real model that samples with top-p 0.9."""
import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from common import Log, heavy, save

log = Log('v32_part7_topp')
DEV = 'mps' if torch.backends.mps.is_available() else 'cpu'
torch.manual_seed(0)


def keep_mask(p, top_p):
    """True for the smallest set of words, best first, whose chances reach top_p."""
    s, i = p.sort(-1, descending=True)
    return torch.zeros_like(p, dtype=torch.bool).scatter(-1, i, s.cumsum(-1) - s < top_p)


def cut(p, keep):
    p = p * keep
    return p / p.sum(-1, keepdim=True)                      # forget the other words, then make the rest add up to 1


WORDS = ['teapot', 'cup', 'box', 'theiere']
old, new = torch.tensor([0.50, 0.30, 0.12, 0.08]), torch.tensor([0.40, 0.40, 0.12, 0.08])
keep = keep_mask(old, 0.8)
draw = cut(old, keep)                                       # the chances that the sampler really used
log('word       old    used    new   plain ratio   ratio with the mask')
for i, w in enumerate(WORDS):
    log(f'{w:<8} {old[i]:>5.2f} {draw[i]:>7.3f} {new[i]:>6.2f}' + (f' {new[i] / draw[i]:>13.3f} {cut(new, keep)[i] / draw[i]:>21.3f}' if keep[i] else '      never drawn'))
log(f'average ratio over the draws: plain {(draw * new / draw.clamp(min=1e-9))[keep].sum():.3f}, with the mask {(draw * cut(new, keep) / draw.clamp(min=1e-9))[keep].sum():.3f}')
log(f'before any update (new = old): plain {old[0] / draw[0]:.3f}, with the mask {cut(old, keep)[0] / draw[0]:.3f}')

z = old.log().requires_grad_()
A = -0.5                                                    # "cup" was a mistake
r = z.softmax(-1)[1] / draw[1]
g1 = torch.autograd.grad(r * A, z)[0]
z2 = old.log().requires_grad_()
g2 = torch.autograd.grad(z2.masked_fill(~keep, -torch.inf).softmax(-1)[1] / draw[1] * A, z2)[0]
log(); log('-- "cup" was wrong (advantage -0.5). Push on each score from ratio x advantage, no clip:')
log('plain        ', [f'{v:+.3f}' for v in g1.tolist()]); log('with the mask', [f'{v + 0.0:+.3f}' for v in g2.tolist()])

NAME, N, NEW, P = 'Qwen/Qwen2.5-0.5B-Instruct', 12, 128, 0.9
ASK = ['Write a short story about a silver key.', 'Why is the sky blue?', 'Give me a recipe for lentil soup.', 'Explain how a lock works.']
t0, plain, fixed, size, product = time.time(), [], [], [], []
with heavy('v32 part7 topp'), torch.no_grad():
    tok = AutoTokenizer.from_pretrained(NAME)
    model = AutoModelForCausalLM.from_pretrained(NAME, dtype=torch.float32).to(DEV).eval()
    for q in ASK:
        ids = tok.apply_chat_template([{'role': 'user', 'content': q}], add_generation_prompt=True, return_tensors='pt', return_dict=True)['input_ids'].to(DEV)
        # the writer: keep the scores that it really drew from. A word that was cut has the score -inf.
        w = model.generate(ids.repeat(N, 1), do_sample=True, top_k=0, top_p=P, temperature=1.0, repetition_penalty=1.0, max_new_tokens=NEW,
                           pad_token_id=tok.pad_token_id, output_scores=True, return_dict_in_generate=True)
        out, m = w.sequences, ids.shape[1]
        scores = torch.stack(w.scores, 1).float()
        allowed, x = scores.isfinite(), out[:, m:, None]                         # the saved mask
        drawn = scores.softmax(-1).gather(-1, x)[..., 0]
        # the trainer: a separate pass over the finished text
        p = model(out).logits[:, m - 1:-1].float().softmax(-1)
        a = p.gather(-1, x)[..., 0] / drawn
        b = cut(p, allowed).gather(-1, x)[..., 0] / drawn
        end = (out[:, m:] == tok.eos_token_id).int().cumsum(1)
        real = (end == 0) | ((end == 1) & (out[:, m:] == tok.eos_token_id))      # tokens up to the end mark
        plain.append(a[real]); fixed.append(b[real]); size.append(allowed.sum(-1)[real])
        product.append((a.log() * real).sum(1).exp()[real.all(1)])               # answers that used all 128 tokens
plain, fixed, size, product = (torch.cat(v).float().cpu() for v in (plain, fixed, size, product))
log(); log(f'-- {NAME}, top-p {P}, {len(plain):,} sampled tokens, and no update at all')
log(f'words kept: median {size.median():.0f}, mean {size.mean():.0f}, largest {size.max():.0f} of 151,936')
log(f'plain ratio:          mean {plain.mean():.3f}, smallest {plain.min():.3f}, largest {plain.max():.3f}')
log(f'ratio with the mask:  mean {fixed.mean():.3f}, smallest {fixed.min():.3f}, largest {fixed.max():.3f}')
log(f'mean log(old / new) over all tokens, from the cut alone: {-plain.log().mean():.4f}, with the mask {abs(fixed.log().mean()):.4f}')
log(f'plain ratios multiplied over an answer of {NEW} tokens ({len(product)} answers): median {product.median():.5f}')
save('v32_part7_topp', {'n': len(plain), 'mean': plain.mean().item(), 'fixed': [fixed.mean().item(), fixed.min().item(), fixed.max().item()], 'drift': -plain.log().mean().item(), 'product': product.median().item(), 'answers': len(product), 'size': size.median().item()})
print(f'{time.time() - t0:.0f} s')

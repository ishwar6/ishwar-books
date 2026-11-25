"""The demo's tab 3, "One GRPO step by hand": real per-token log-probabilities for real groups of answers.

The groups are the saved samples of our Part 8 Instruct run (results/r1_part8_samples_instruct.json): one question and
its G = 8 answers at steps 1, 2, 3, 25, 50 and 100. For each group we
  1. re-tokenize the question (Table 1 template, minir1.template.make_prompt) and each saved answer,
  2. compute log pi_old(o_t) for every answer token with the starting model Qwen2.5-0.5B-Instruct (float32, CPU).
     The same numbers are log pi_ref: at the first update the policy, the old policy and the reference are one model,
  3. make ONE real GRPO update on this group alone (minir1.grpo.grpo_loss, eps 0.2, beta 0.04, AdamW, gradient norm
     clipped to 1, as minir1/train.py), with two learning rates: 1e-7 (a small step, as Part 2) and 3e-6 (our run's),
  4. compute log pi_theta(o_t) after the update, then put the weights back before the next group.
We did not save the weights of later training steps, so pi_old is the starting model for every group. The update and
the ratios use the same 8 answers, so the ratios move more than in the real run (there the second mini-batch held
other questions). Writes public/demos/deepseek-r1/grpo.json and results/grpo_step_stdout.txt.
Run: ~/.venvs/attn/bin/python code/papers/deepseek-r1/demo/grpo_step.py   (about 10 minutes on a CPU)"""
import json, math, os, sys, time
import torch
HERE = os.path.dirname(os.path.abspath(__file__))
SERIES = os.path.dirname(HERE)
ROOT = os.path.abspath(os.path.join(SERIES, '..', '..', '..'))
sys.path.insert(0, SERIES)
from minir1.template import make_prompt                                   # noqa: E402
from minir1.rewards import accuracy_reward, format_reward                  # noqa: E402
from minir1.grpo import per_token_logps, group_advantages, grpo_loss       # noqa: E402

MODEL = 'Qwen/Qwen2.5-0.5B-Instruct'
STEPS = [1, 2, 3, 25, 50, 100]
LRS = ['1e-07', '3e-06']
EPS, BETA = 0.2, 0.04
OUT = os.path.join(ROOT, 'public', 'demos', 'deepseek-r1', 'grpo.json')
lines = []


def log(*a):
    s = ' '.join(str(x) for x in a)
    print(s, flush=True)
    lines.append(s)
    open(os.path.join(HERE, 'results', 'grpo_step_stdout.txt'), 'w').write('\n'.join(lines) + '\n')


def r5(x):
    return [round(float(v), 5) for v in x]


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    torch.manual_seed(0)
    torch.set_num_threads(max(1, (os.cpu_count() or 4) - 2))
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    start = {k: v.detach().clone() for k, v in model.state_dict().items()}
    samples = json.load(open(os.path.join(SERIES, 'results', 'r1_part8_samples_instruct.json')))
    log(f'model {MODEL}, float32, CPU; one GRPO update per group, eps {EPS}, beta {BETA}, AdamW betas (0.9, 0.99)')
    out = dict(model=MODEL, eps=EPS, beta=BETA, lrs=LRS, groups=[])
    t0 = time.time()
    for s in samples:
        if s['step'] not in STEPS:
            continue
        prompt = make_prompt(s['question'])
        p_ids = tok(prompt, add_special_tokens=False).input_ids
        answers = s['answers']
        # the rewards, again, with our rules: they must equal the ones the run logged
        acc = [accuracy_reward(a['text'], s['gold']) for a in answers]
        fmt = [format_reward(a['text']) for a in answers]
        assert acc == [a['acc'] for a in answers] and fmt == [a['fmt'] for a in answers], 'rewards differ from the log'
        gen = [a['text'][len('<think>'):] if a['text'].startswith('<think>') else a['text'] for a in answers]
        c_ids = [tok(g, add_special_tokens=False).input_ids for g in gen]
        G, P, T = len(answers), len(p_ids), max(len(c) for c in c_ids)
        pad = tok.pad_token_id
        batch = dict(prompt_ids=torch.tensor([p_ids] * G), prompt_mask=torch.ones(G, P, dtype=torch.long),
                     completion_ids=torch.tensor([c + [pad] * (T - len(c)) for c in c_ids]),
                     completion_mask=torch.tensor([[1] * len(c) + [0] * (T - len(c)) for c in c_ids]))
        mask = batch['completion_mask']
        rewards = torch.tensor(acc) + torch.tensor(fmt)
        adv = group_advantages(rewards, G)
        model.load_state_dict(start)                                            # the starting model, for every group
        model.eval()
        with torch.no_grad():
            old = per_token_logps(model, batch)                                  # (G, T): log pi_old = log pi_ref
        g = dict(step=s['step'], question=s['question'], gold=s['gold'], prompt=prompt, prompt_tokens=P,
                 answers=[dict(text=a['text'], acc=a['acc'], fmt=a['fmt'],
                               tokens=[tok.decode([t]) for t in c], old=r5(old[i, :len(c)]))
                          for i, (a, c) in enumerate(zip(answers, c_ids))], updates={})
        log(f'\n== step {s["step"]}, gold {s["gold"]}: {G} answers, prompt {P} tokens, answers {[len(c) for c in c_ids]} tokens')
        log(f'rewards {rewards.tolist()}  advantages {[round(x, 4) for x in adv.tolist()]}')
        for lr in LRS:
            model.load_state_dict(start)
            opt = torch.optim.AdamW(model.parameters(), lr=float(lr), betas=(0.9, 0.99), weight_decay=0.0)
            model.train()
            opt.zero_grad()
            logps = per_token_logps(model, batch)
            loss, st = grpo_loss(logps, old, old, adv, mask, EPS, BETA)
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
            opt.step()
            model.eval()
            with torch.no_grad():
                new = per_token_logps(model, batch)                              # (G, T): log pi_theta after
            m = mask.bool()
            lr_ratio = (new - old)[m]
            seq_before, seq_after = (old * mask).sum(1), (new * mask).sum(1)
            for i, c in enumerate(c_ids):
                g['answers'][i].setdefault('new', {})[lr] = r5(new[i, :len(c)])
            with torch.no_grad():
                loss2, st2 = grpo_loss(new, old, old, adv, mask, EPS, BETA)
            g['updates'][lr] = dict(grad_norm=round(gn, 4), loss_at_update=round(float(loss), 8),
                                    loss_after=round(float(loss2), 8),
                                    clipped_after=round(st2['clipped_sum'] / st2['tokens'], 6),
                                    kl_after=round(st2['kl_sum'] / st2['tokens'], 6),
                                    seq_change=[round(float(x), 4) for x in (seq_after - seq_before)])
            log(f'  lr {lr}: loss at the update {float(loss):+.8f} (ratio 1 everywhere), gradient norm {gn:.3f}')
            log(f'           after: ratios min {math.exp(lr_ratio.min()):.4f} max {math.exp(lr_ratio.max()):.4f}, '
                f'clipped share {st2["clipped_sum"] / st2["tokens"]:.4f}, mean KL {st2["kl_sum"] / st2["tokens"]:.6f}, '
                f'loss {float(loss2):+.8f}')
            log(f'           change of log pi of each whole answer: {[round(float(x), 2) for x in (seq_after - seq_before)]}')
        out['groups'].append(g)
        log(f'  {time.time() - t0:.0f} s so far')
    model.load_state_dict(start)
    json.dump(out, open(OUT, 'w'), separators=(',', ':'), ensure_ascii=False)
    log(f'\nwrote {os.path.relpath(OUT, ROOT)} ({os.path.getsize(OUT) / 1e3:.0f} kB) in {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()

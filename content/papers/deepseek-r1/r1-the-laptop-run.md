---
title: "The Laptop Run: What 122 Steps of GRPO Did"
description: "The training loop and a held-out test. Two models improved their format, but only one gave more right answers. Then the same recipe with TRL."
part: 8.3
covers: "§2.2, §2.2.4, Figure 3, §4.1"
date: 2026-11-21
tags: [deepseek, grpo, reinforcement-learning, from-scratch, pytorch, trl]
---

What can a laptop teach a small pretrained model with nothing but two rule checks? This page runs the recipe twice and reports both results, the good one and the bad one.

[The first page](part-8-train-a-reasoner-from-scratch.md) wrote the prompt, the rewards and the sampler. [The second](r1-grpo-as-code.md) turned them into the GRPO loss and tested it. What is missing is the loop around them, and a fair test before and after.

## The loop {§2.2}

<figure class="fig"><svg viewBox="0 0 700 280" role="img" aria-label="The minir1 package as a loop. template.py turns a question into the Table 1 prompt; sample_group in grpo.py samples G answers; rewards.py scores them; the update part of grpo.py turns rewards into advantages and a loss; train.py repeats this; eval.py measures held-out questions. Highlighted: train."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="20.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="120.0" y="60.0" text-anchor="middle">template.py</text><text class="t-tick" x="120.0" y="82.0" text-anchor="middle">Table 1: the prompt</text><text class="t-tick" x="120.0" y="100.0" text-anchor="middle">question → text</text><rect class="box" x="250.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="350.0" y="60.0" text-anchor="middle">grpo.py: sample_group</text><text class="t-tick" x="350.0" y="82.0" text-anchor="middle">G answers per question</text><text class="t-tick" x="350.0" y="100.0" text-anchor="middle">from π_old</text><rect class="box" x="480.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="580.0" y="60.0" text-anchor="middle">rewards.py</text><text class="t-tick" x="580.0" y="82.0" text-anchor="middle">accuracy + format</text><text class="t-tick" x="580.0" y="100.0" text-anchor="middle">rules, no network</text><rect class="box" x="480.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="580.0" y="200.0" text-anchor="middle">grpo.py: Eq. 3, 1, 2</text><text class="t-tick" x="580.0" y="222.0" text-anchor="middle">advantages, clipped ratio,</text><text class="t-tick" x="580.0" y="240.0" text-anchor="middle">KL to π_ref → loss</text><rect class="box-on" x="250.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="350.0" y="200.0" text-anchor="middle">train.py</text><text class="t-tick" x="350.0" y="222.0" text-anchor="middle">the loop, the optimiser,</text><text class="t-tick" x="350.0" y="240.0" text-anchor="middle">one log line per step</text><text class="t-note" x="350.0" y="276.0" text-anchor="middle">you are here</text><rect class="box" x="20.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="120.0" y="200.0" text-anchor="middle">eval.py</text><text class="t-tick" x="120.0" y="222.0" text-anchor="middle">200 held-out questions</text><text class="t-tick" x="120.0" y="240.0" text-anchor="middle">before and after</text><line class="edge" x1="220.0" y1="75.0" x2="248.0" y2="75.0" marker-end="url(#ah)"/><line class="edge" x1="450.0" y1="75.0" x2="478.0" y2="75.0" marker-end="url(#ah)"/><line class="edge" x1="580.0" y1="120.0" x2="580.0" y2="168.0" marker-end="url(#ah)"/><line class="edge" x1="480.0" y1="215.0" x2="452.0" y2="215.0" marker-end="url(#ah)"/><line class="path" x1="350.0" y1="170.0" x2="350.0" y2="122.0" marker-end="url(#ah-on)"/><line class="edge" x1="250.0" y1="215.0" x2="222.0" y2="215.0" marker-end="url(#ah)"/><text class="t-tick" x="358.0" y="150.0" text-anchor="start">next step</text></svg><figcaption>You are here: train.py repeats sample, score, compare and update, and writes one log line per step.</figcaption></figure>

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, later version · §2.1 · page 3
> [![The later version of the paper: to train DeepSeek-R1-Zero, the learning rate is 3e-6, the KL coefficient 0.001, the sampling temperature 1; 16 outputs per question; each rollout of 8,192 outputs is randomly split into 16 mini-batches](/img/papers/deepseek-r1/p8-long-hparams.png)](/img/papers/deepseek-r1/p8-long-hparams.png)
>
> **What it says:** "learning rate to 3e-6, the KL coefficient to 0.001, and the sampling temperature to 1"; "we sample 16 outputs" for each question, with a maximum length of "32,768 tokens before the 8.2k step and 65,536 tokens afterward"; "Every 400 steps, we replace the reference model"; each rollout of 8,192 outputs is "randomly split into 16 mini-batches".
>
> **What it means:**
>
> Version 1 of the paper gives no settings for GRPO. The later, longer version does, and these are the numbers above. R1-Zero trained for 10,400 steps. Answers could be up to 32,768 tokens long until step 8,200 and up to 65,536 tokens after it. One training step is 32 questions with 16 answers each, 512 answers.
>
> One rollout writes 8,192 answers, 16 steps' worth, and they are used in 16 mini-batches of 512, one optimiser step each. So 10,400 steps are 650 rollouts.
>
> In our own logs, a "step" is one rollout, and it holds 2 optimiser steps. Keep that in mind when you compare the two counts.
>
> We copy what fits on a laptop: the learning rate of 3e-6, temperature 1, and the split into mini-batches. Everything else is smaller. One rollout of ours is 4 questions with 8 answers each, at most 300 new tokens, split into 2 mini-batches of 16. Our KL weight $$\beta$$ is 0.04, TRL's old default and 40 times the paper's value. Our reference model stays frozen for the whole run. That is our choice for a short run; the later paper replaces its reference with the current policy every 400 steps.

The settings of our run, as the script printed them:

```text
config: {"model": "Qwen/Qwen2.5-0.5B-Instruct", "steps": 400, "minutes": 80.0, "questions": 4, "G": 8, "max_new_tokens": 300, "temperature": 1.0, "lr": 3e-06, "eps": 0.2, "beta": 0.04, "minibatches": 2, "micro": 8, "seed": 0}
```

Here is the loop. It is the five steps above, in order:

```python
def train(cfg, policy, tok, data, log, jsonl_path, samples_path):
    random.seed(cfg['seed']); torch.manual_seed(cfg['seed'])
    ref = copy.deepcopy(policy).eval().requires_grad_(False)           # pi_ref: frozen copy of the start
    opt = torch.optim.AdamW(policy.parameters(), lr=cfg['lr'], betas=(0.9, 0.99), weight_decay=0.0)
    G, start, samples = cfg['G'], time.time(), []
    open(jsonl_path, 'w').close()
    log(f'memory at the start: {memory_gb():.1f} GB')
    for step in range(1, cfg['steps'] + 1):
        qs = random.sample(data, cfg['questions'])
        # 1. Sample a group of G answers per question from the current policy (pi_old).
        policy.eval()
        batch = sample_group(policy, tok, [make_prompt(q['question']) for q in qs], G,
                             cfg['max_new_tokens'], cfg['temperature'])
        # 2. Score every answer with the two rules, then compare it with its own group (Eq. 3).
        gold = [q['gold'] for q in qs for _ in range(G)]
        acc = torch.tensor([accuracy_reward(t, g) for t, g in zip(batch['texts'], gold)])
        fmt = torch.tensor([format_reward(t) for t in batch['texts']])
        rewards = acc + fmt                                              # (B,)
        adv = group_advantages(rewards, G).to(policy.device)           # (B,)
        # 3. Log-probs of pi_old and pi_ref, once, before any update of this step.
        B = rewards.numel()
        with torch.no_grad():
            old = torch.cat([per_token_logps(policy, rows(batch, slice(i, i + cfg['micro'])), cfg['temperature'])
                             for i in range(0, B, cfg['micro'])])
            refl = torch.cat([per_token_logps(ref, rows(batch, slice(i, i + cfg['micro'])), cfg['temperature'])
                              for i in range(0, B, cfg['micro'])])
        # 4. Split the answers into mini-batches; one optimiser step each. From the second one on, pi_theta != pi_old.
        policy.train()
        order, stats = torch.randperm(B), []
        for mb in order.chunk(cfg['minibatches']):
            opt.zero_grad()
            for idx in mb.split(cfg['micro']):
                sub = rows(batch, idx.to(policy.device))
                logps = per_token_logps(policy, sub, cfg['temperature'])
                loss, st = grpo_loss(logps, old[idx], refl[idx], adv[idx], sub['completion_mask'],
                                     cfg['eps'], cfg['beta'])
                (loss * len(idx) / len(mb)).backward()                  # mean over the mini-batch
                stats.append(st)                                        # plain floats, no tensors kept
                del sub, logps, loss
            torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            opt.step()
        # 5. Log the step.
        # KL and clipped share: one mean over every real token of the step (each slice has a different token count).
        lengths = batch['completion_mask'].sum(1).float()
        tokens = sum(s['tokens'] for s in stats)
        row = dict(step=step, reward=rewards.mean().item(), acc=acc.mean().item(), fmt=fmt.mean().item(),
                   length=lengths.mean().item(), kl=sum(s['kl_sum'] for s in stats) / tokens,
                   clipped=sum(s['clipped_sum'] for s in stats) / tokens,
                   zero_std_groups=(rewards.view(-1, G).std(1) == 0).float().mean().item(),
                   seconds=round(time.time() - start, 1))
        texts = batch['texts']
        del batch, old, refl, adv
        free_memory(policy.device)
        row['rss_gb'] = round(memory_gb(), 2)
        with open(jsonl_path, 'a') as f:
            f.write(json.dumps(row) + '\n')
        log(f"step {step:4d}  reward {row['reward']:.3f}  acc {row['acc']:.3f}  format {row['fmt']:.3f}  "
            f"length {row['length']:6.1f}  kl {row['kl']:.5f}  clipped {row['clipped']:.4f}  "
            f"memory {row['rss_gb']:.1f} GB  {row['seconds']:.0f} s")
        if step in (1, 2, 3) or step % 25 == 0:
            samples.append(dict(step=step, question=qs[0]['question'], gold=qs[0]['gold'],
                                answers=[dict(text=t, acc=a.item(), fmt=f.item())
                                         for t, a, f in zip(texts[:G], acc[:G], fmt[:G])]))
            with open(samples_path, 'w') as f:
                json.dump(samples, f, indent=1)
        if time.time() - start > cfg['minutes'] * 60:
            log(f'time budget of {cfg["minutes"]} minutes reached after step {step}')
            break
    return policy
```

Before the first step, `copy.deepcopy` makes the reference model, and `requires_grad_(False)` freezes it. Each step then does the following:

1. Pick 4 random training questions and sample 8 answers to each with the current model (one rollout).
2. Score the 32 answers with the two rules, and turn the scores into advantages, group by group.
3. Compute the log-probabilities of the old policy and of the reference, once, without gradients. They do not change during the step.
4. Shuffle the 32 answers into 2 mini-batches of 16. For each, compute the loss in slices of 8 to save memory and add up the gradients. Then clip their total size to 1 and take one AdamW step. The next two sections work out these lines.
5. Write one line of JSON with the mean rewards, the mean length, the KL, the share of clipped tokens and the memory the process uses. The KL and the clipped share are averaged over every real token of the step. Then free the memory the step left behind.

Every 25 steps it also saves the 8 answers to the first question, so we can read what the model writes.

### The slices add up

Step 4 computes the loss in slices of 8, but the equation wants one mean over the 16 answers of a mini-batch. Let slice $$k$$ hold $$b_k$$ of the $$b$$ answers and have the mean loss $$L_k$$. The sum of its answers is $$b_k L_k$$. Add the sums and divide by $$b$$:

$$
L = \sum_{k} \frac{b_k}{b}\, L_k
$$

That is the line `(loss * len(idx) / len(mb)).backward()`. PyTorch adds up the gradients of several `backward()` calls, so the result is the gradient of the whole mini-batch. With slices of 3 and 1 answers and mean losses 2 and 6, the sum is $$\frac{3}{4} \times 2 + \frac{1}{4} \times 6 = 3$$. A plain average would give 4. On the tiny model of the page before, the slices and the whole batch agree to $$10^{-16}$$.

### Two limits on the step

> [!DEFINITION] Gradient clipping
> `clip_grad_norm_` scales all gradients down together when their total size is above a limit (here 1). It is a different thing from the clip of Eq. 1, which acts on the ratio of each token.

$$
g \leftarrow g \times \min\Big(1,\ \frac{c}{\lVert g \rVert}\Big)
$$

$$g$$ is the list of all gradients, $$\lVert g \rVert$$ is its length (the root of the sum of squares), and $$c$$ is the limit. The gradient $$(3, 4)$$ has the length $$\sqrt{9 + 16} = 5$$. With $$c = 1$$ it becomes $$(0.6, 0.8)$$: the same direction, length 1. The rule comes from [Pascanu et al. (2012)](https://arxiv.org/abs/1211.5063). It guards against one batch with a huge gradient.

With AdamW, this guard is weaker than it looks, and the first step shows it best. Adam ([Kingma and Ba, 2014](https://arxiv.org/abs/1412.6980)) keeps two running averages for each weight: $$m$$ of the gradient and $$v$$ of its square. Both start at 0. After the first gradient $$g$$, they are $$m = (1-\beta_1)\,g$$ and $$v = (1-\beta_2)\,g^2$$. Adam then divides out the two factors, because an average that starts at 0 is too small at first. What is left is $$g$$ and $$g^2$$, and the step divides the first by the root of the second:

$$
\Delta w = -\eta\, \frac{g}{\sqrt{g^2} + \epsilon} \approx -\eta \times \text{sign}(g)
$$

$$\Delta w$$ is the change of one weight, $$\eta$$ is the learning rate, and $$\epsilon = 10^{-8}$$ prevents a division by zero. It also makes the step smaller when a gradient is tiny. It is not the $$\varepsilon$$ of the clip. These $$\beta_1$$ and $$\beta_2$$ are Adam's own settings, 0.9 and 0.99 here, not the KL weight. Our weight decay is 0, so AdamW and Adam are the same here.

So the size of the gradient cancels, as long as it is much larger than $$\epsilon$$. Gradients of 0.5 and of 0.0005 give the same first move:

```text
first AdamW step for the gradients 0.5, -0.5, 0.0005, -0.0005: ['-3.000e-06', '3.000e-06', '-3.000e-06', '3.000e-06']
```

Halving all gradients changes almost nothing, and so clipping hardly shrinks this step. Only gradients near $$\epsilon$$ move their weight less: a gradient of $$10^{-8}$$ gives half a learning rate, and one of $$10^{-9}$$ about a tenth. Most weights move by about a full learning rate at once, each in the direction the first batch prefers. In the TRL check, 73% of the 494 million weights moved by 0.9 to 1.1 learning rates in the first step.

The largest move was 1.272 learning rates, which seems to break the rule. It is rounding. A float32 number between 32 and 64 can only change in steps of $$2^{-18}$$, and that is 1.272 times $$3 \times 10^{-6}$$.

Each move is tiny, but they all work together. That is how one step could take the word " First" from 0.325 to 0.00001. Later steps are calmer: gradients that change their sign from batch to batch cancel in $$m$$, but not in $$v$$.

We did not use a warm-up, which starts with a smaller learning rate. It is the usual cure.

## The evaluation

<figure class="fig"><svg viewBox="0 0 700 280" role="img" aria-label="The minir1 package as a loop. template.py turns a question into the Table 1 prompt; sample_group in grpo.py samples G answers; rewards.py scores them; the update part of grpo.py turns rewards into advantages and a loss; train.py repeats this; eval.py measures held-out questions. Highlighted: eval."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="20.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="120.0" y="60.0" text-anchor="middle">template.py</text><text class="t-tick" x="120.0" y="82.0" text-anchor="middle">Table 1: the prompt</text><text class="t-tick" x="120.0" y="100.0" text-anchor="middle">question → text</text><rect class="box" x="250.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="350.0" y="60.0" text-anchor="middle">grpo.py: sample_group</text><text class="t-tick" x="350.0" y="82.0" text-anchor="middle">G answers per question</text><text class="t-tick" x="350.0" y="100.0" text-anchor="middle">from π_old</text><rect class="box" x="480.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="580.0" y="60.0" text-anchor="middle">rewards.py</text><text class="t-tick" x="580.0" y="82.0" text-anchor="middle">accuracy + format</text><text class="t-tick" x="580.0" y="100.0" text-anchor="middle">rules, no network</text><rect class="box" x="480.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="580.0" y="200.0" text-anchor="middle">grpo.py: Eq. 3, 1, 2</text><text class="t-tick" x="580.0" y="222.0" text-anchor="middle">advantages, clipped ratio,</text><text class="t-tick" x="580.0" y="240.0" text-anchor="middle">KL to π_ref → loss</text><rect class="box" x="250.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="350.0" y="200.0" text-anchor="middle">train.py</text><text class="t-tick" x="350.0" y="222.0" text-anchor="middle">the loop, the optimiser,</text><text class="t-tick" x="350.0" y="240.0" text-anchor="middle">one log line per step</text><rect class="box-on" x="20.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="120.0" y="200.0" text-anchor="middle">eval.py</text><text class="t-tick" x="120.0" y="222.0" text-anchor="middle">200 held-out questions</text><text class="t-tick" x="120.0" y="240.0" text-anchor="middle">before and after</text><text class="t-note" x="120.0" y="162.0" text-anchor="middle">you are here</text><line class="edge" x1="220.0" y1="75.0" x2="248.0" y2="75.0" marker-end="url(#ah)"/><line class="edge" x1="450.0" y1="75.0" x2="478.0" y2="75.0" marker-end="url(#ah)"/><line class="edge" x1="580.0" y1="120.0" x2="580.0" y2="168.0" marker-end="url(#ah)"/><line class="edge" x1="480.0" y1="215.0" x2="452.0" y2="215.0" marker-end="url(#ah)"/><line class="path" x1="350.0" y1="170.0" x2="350.0" y2="122.0" marker-end="url(#ah-on)"/><line class="edge" x1="250.0" y1="215.0" x2="222.0" y2="215.0" marker-end="url(#ah)"/><text class="t-tick" x="358.0" y="150.0" text-anchor="start">next step</text></svg><figcaption>You are here: eval.py answers 200 held-out questions and scores them with the same rules.</figcaption></figure>

```python
"""Held-out check: greedy answers to GSM8K test questions, scored with the same two rules as in training."""
import torch
from .template import make_prompt, full_completion
from .rewards import accuracy_reward, format_reward
from .grpo import end_token_ids, completion_lengths


@torch.no_grad()
def evaluate(model, tok, problems, max_new_tokens=300, batch=32):
    model.eval()
    end_ids = end_token_ids(model, tok)
    out = []
    for i in range(0, len(problems), batch):
        chunk = problems[i:i + batch]
        enc = tok([make_prompt(p['question']) for p in chunk], return_tensors='pt', padding=True,
                  padding_side='left').to(model.device)
        # Greedy, with no repetition penalty: the Instruct model's own generation config would add one of 1.1.
        gen = model.generate(**enc, do_sample=False, repetition_penalty=1.0, max_new_tokens=max_new_tokens,
                             stop_strings=['</answer>'], tokenizer=tok, pad_token_id=tok.pad_token_id)
        rows = gen[:, enc.input_ids.size(1):].tolist()
        for p, ids, n in zip(chunk, rows, completion_lengths(rows, tok, end_ids)):   # n: tokens really written
            text = full_completion(tok.decode(ids[:n], skip_special_tokens=True))
            out.append(dict(question=p['question'], gold=p['gold'], text=text, length=n,
                            acc=accuracy_reward(text, p['gold']), fmt=format_reward(text)))
    n = len(out)
    summary = dict(n=n, acc=sum(o['acc'] for o in out) / n, fmt=sum(o['fmt'] for o in out) / n,
                   length=sum(o['length'] for o in out) / n)
    return summary, out
```

The evaluation uses the first 200 questions of the GSM8K test split. The model never trains on them. It answers each one greedily, the most likely token every time, with the same limit of 300 new tokens. We set `repetition_penalty=1.0` on purpose.

The Instruct model's own generation settings add a repetition penalty of 1.1, which would quietly change "the most likely token" into "the most likely token after a penalty". Our first evaluation had that penalty; this one does not. The paper reports pass@1: it samples 4 to 64 answers to each question at temperature 0.6 and takes the share that is right. One greedy answer is cheaper, and it gives the same result every time.

## The run: first try, the base model

R1-Zero starts from a base model, so we did too: Qwen2.5-0.5B, a model of 0.5 billion parameters that was never tuned to follow instructions. Before training, it answered 10% of the 200 held-out questions correctly, and 35.5% of its greedy answers passed the format parser:

```text
BEFORE training: accuracy 0.100  format 0.355  mean length 98.9 tokens  (102 s)
before: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
before: our format parser and an independent regular expression agree on 200 of 200 answers
```

We gave this run 20 minutes, to keep most of our time budget for the second model. It made 35 steps. In windows of 10 steps:

```text
== base model: 35 steps in 20 minutes
steps    accuracy  format  length  KL      clipped  equal-reward groups  seconds per step     max RSS GB
  1- 10     0.044   0.762    47.5   2.654   0.0104                 0.35              34.3            1.5
 11- 20     0.050   0.894    54.2   0.209   0.0014                 0.42              36.8            1.3
 21- 30     0.041   0.872    43.7   0.224   0.0006                 0.28              37.4            1.3
 31- 35     0.031   0.944    34.1   0.241   0.0016                 0.50              27.9            1.3
base model, largest KL of one step: 24.257 at step 1; median KL 0.204
```

Each number is a plain mean of the values of its steps, except the last column, which is the largest value. So a step with few tokens counts as much as one with many, also for the KL. One mean over all tokens of steps 1 to 10 would give a KL of 7.284. Step 1 had the longest answers and the largest KL.

<figure class="fig"><svg viewBox="0 0 800 330" role="img" aria-label="Training rewards of the base model run, trailing 10-step averages. Format reward goes from 0.16 to 0.93; accuracy reward from 0.00 to 0.03, over 35 steps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="570" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">0</text><line class="grid" x1="64" y1="217.5" x2="570" y2="217.5"/><text class="t-tick" x="56.0" y="221.5" text-anchor="end">0.25</text><line class="grid" x1="64" y1="155.0" x2="570" y2="155.0"/><text class="t-tick" x="56.0" y="159.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="92.5" x2="570" y2="92.5"/><text class="t-tick" x="56.0" y="96.5" text-anchor="end">0.75</text><line class="grid" x1="64" y1="30.0" x2="570" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.00</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">1</text><text class="t-tick" x="197.9" y="300.0" text-anchor="middle">10</text><text class="t-tick" x="346.8" y="300.0" text-anchor="middle">20</text><text class="t-tick" x="495.6" y="300.0" text-anchor="middle">30</text><line class="axis" x1="64" y1="280" x2="570" y2="280"/><polyline class="l2" points="64.0,240.9 78.9,190.2 93.8,165.4 108.6,147.2 123.5,131.6 138.4,117.2 153.3,104.8 168.2,95.4 183.1,92.5 197.9,89.4 212.8,70.6 227.7,62.8 242.6,57.3 257.5,51.9 272.4,49.5 287.2,53.4 302.1,55.0 317.0,55.8 331.9,55.8 346.8,56.6 361.6,62.0 376.5,65.9 391.4,65.9 406.3,68.3 421.2,68.3 436.1,64.4 450.9,65.2 465.8,66.7 480.7,64.4 495.6,62.0 510.5,56.6 525.4,50.3 540.2,48.0 555.1,45.6 570.0,46.4"/><g class="mark"><title>format reward, 1: 0.16</title><circle class="s2 ring" cx="64.0" cy="240.9" r="5"/></g><g class="mark"><title>format reward, 2: 0.36</title><circle class="s2 ring" cx="78.9" cy="190.2" r="5"/></g><g class="mark"><title>format reward, 3: 0.46</title><circle class="s2 ring" cx="93.8" cy="165.4" r="5"/></g><g class="mark"><title>format reward, 4: 0.53</title><circle class="s2 ring" cx="108.6" cy="147.2" r="5"/></g><g class="mark"><title>format reward, 5: 0.59</title><circle class="s2 ring" cx="123.5" cy="131.6" r="5"/></g><g class="mark"><title>format reward, 6: 0.65</title><circle class="s2 ring" cx="138.4" cy="117.2" r="5"/></g><g class="mark"><title>format reward, 7: 0.70</title><circle class="s2 ring" cx="153.3" cy="104.8" r="5"/></g><g class="mark"><title>format reward, 8: 0.74</title><circle class="s2 ring" cx="168.2" cy="95.4" r="5"/></g><g class="mark"><title>format reward, 9: 0.75</title><circle class="s2 ring" cx="183.1" cy="92.5" r="5"/></g><g class="mark"><title>format reward, 10: 0.76</title><circle class="s2 ring" cx="197.9" cy="89.4" r="5"/></g><g class="mark"><title>format reward, 11: 0.84</title><circle class="s2 ring" cx="212.8" cy="70.6" r="5"/></g><g class="mark"><title>format reward, 12: 0.87</title><circle class="s2 ring" cx="227.7" cy="62.8" r="5"/></g><g class="mark"><title>format reward, 13: 0.89</title><circle class="s2 ring" cx="242.6" cy="57.3" r="5"/></g><g class="mark"><title>format reward, 14: 0.91</title><circle class="s2 ring" cx="257.5" cy="51.9" r="5"/></g><g class="mark"><title>format reward, 15: 0.92</title><circle class="s2 ring" cx="272.4" cy="49.5" r="5"/></g><g class="mark"><title>format reward, 16: 0.91</title><circle class="s2 ring" cx="287.2" cy="53.4" r="5"/></g><g class="mark"><title>format reward, 17: 0.90</title><circle class="s2 ring" cx="302.1" cy="55.0" r="5"/></g><g class="mark"><title>format reward, 18: 0.90</title><circle class="s2 ring" cx="317.0" cy="55.8" r="5"/></g><g class="mark"><title>format reward, 19: 0.90</title><circle class="s2 ring" cx="331.9" cy="55.8" r="5"/></g><g class="mark"><title>format reward, 20: 0.89</title><circle class="s2 ring" cx="346.8" cy="56.6" r="5"/></g><g class="mark"><title>format reward, 21: 0.87</title><circle class="s2 ring" cx="361.6" cy="62.0" r="5"/></g><g class="mark"><title>format reward, 22: 0.86</title><circle class="s2 ring" cx="376.5" cy="65.9" r="5"/></g><g class="mark"><title>format reward, 23: 0.86</title><circle class="s2 ring" cx="391.4" cy="65.9" r="5"/></g><g class="mark"><title>format reward, 24: 0.85</title><circle class="s2 ring" cx="406.3" cy="68.3" r="5"/></g><g class="mark"><title>format reward, 25: 0.85</title><circle class="s2 ring" cx="421.2" cy="68.3" r="5"/></g><g class="mark"><title>format reward, 26: 0.86</title><circle class="s2 ring" cx="436.1" cy="64.4" r="5"/></g><g class="mark"><title>format reward, 27: 0.86</title><circle class="s2 ring" cx="450.9" cy="65.2" r="5"/></g><g class="mark"><title>format reward, 28: 0.85</title><circle class="s2 ring" cx="465.8" cy="66.7" r="5"/></g><g class="mark"><title>format reward, 29: 0.86</title><circle class="s2 ring" cx="480.7" cy="64.4" r="5"/></g><g class="mark"><title>format reward, 30: 0.87</title><circle class="s2 ring" cx="495.6" cy="62.0" r="5"/></g><g class="mark"><title>format reward, 31: 0.89</title><circle class="s2 ring" cx="510.5" cy="56.6" r="5"/></g><g class="mark"><title>format reward, 32: 0.92</title><circle class="s2 ring" cx="525.4" cy="50.3" r="5"/></g><g class="mark"><title>format reward, 33: 0.93</title><circle class="s2 ring" cx="540.2" cy="48.0" r="5"/></g><g class="mark"><title>format reward, 34: 0.94</title><circle class="s2 ring" cx="555.1" cy="45.6" r="5"/></g><g class="mark"><title>format reward, 35: 0.93</title><circle class="s2 ring" cx="570.0" cy="46.4" r="5"/></g><polyline class="l1" points="64.0,280.0 78.9,260.5 93.8,267.0 108.6,268.3 123.5,270.6 138.4,269.6 153.3,271.1 168.2,272.2 183.1,268.7 197.9,269.1 212.8,267.5 227.7,271.4 242.6,269.1 257.5,268.3 272.4,265.9 287.2,266.7 302.1,266.7 317.0,264.4 331.9,268.3 346.8,267.5 361.6,267.5 376.5,265.9 391.4,267.5 406.3,268.3 421.2,269.1 436.1,269.8 450.9,269.8 465.8,271.4 480.7,270.6 495.6,269.8 510.5,271.4 525.4,272.2 540.2,271.4 555.1,270.6 570.0,272.2"/><g class="mark"><title>accuracy reward, 1: 0.00</title><circle class="s1 ring" cx="64.0" cy="280.0" r="5"/></g><g class="mark"><title>accuracy reward, 2: 0.08</title><circle class="s1 ring" cx="78.9" cy="260.5" r="5"/></g><g class="mark"><title>accuracy reward, 3: 0.05</title><circle class="s1 ring" cx="93.8" cy="267.0" r="5"/></g><g class="mark"><title>accuracy reward, 4: 0.05</title><circle class="s1 ring" cx="108.6" cy="268.3" r="5"/></g><g class="mark"><title>accuracy reward, 5: 0.04</title><circle class="s1 ring" cx="123.5" cy="270.6" r="5"/></g><g class="mark"><title>accuracy reward, 6: 0.04</title><circle class="s1 ring" cx="138.4" cy="269.6" r="5"/></g><g class="mark"><title>accuracy reward, 7: 0.04</title><circle class="s1 ring" cx="153.3" cy="271.1" r="5"/></g><g class="mark"><title>accuracy reward, 8: 0.03</title><circle class="s1 ring" cx="168.2" cy="272.2" r="5"/></g><g class="mark"><title>accuracy reward, 9: 0.05</title><circle class="s1 ring" cx="183.1" cy="268.7" r="5"/></g><g class="mark"><title>accuracy reward, 10: 0.04</title><circle class="s1 ring" cx="197.9" cy="269.1" r="5"/></g><g class="mark"><title>accuracy reward, 11: 0.05</title><circle class="s1 ring" cx="212.8" cy="267.5" r="5"/></g><g class="mark"><title>accuracy reward, 12: 0.03</title><circle class="s1 ring" cx="227.7" cy="271.4" r="5"/></g><g class="mark"><title>accuracy reward, 13: 0.04</title><circle class="s1 ring" cx="242.6" cy="269.1" r="5"/></g><g class="mark"><title>accuracy reward, 14: 0.05</title><circle class="s1 ring" cx="257.5" cy="268.3" r="5"/></g><g class="mark"><title>accuracy reward, 15: 0.06</title><circle class="s1 ring" cx="272.4" cy="265.9" r="5"/></g><g class="mark"><title>accuracy reward, 16: 0.05</title><circle class="s1 ring" cx="287.2" cy="266.7" r="5"/></g><g class="mark"><title>accuracy reward, 17: 0.05</title><circle class="s1 ring" cx="302.1" cy="266.7" r="5"/></g><g class="mark"><title>accuracy reward, 18: 0.06</title><circle class="s1 ring" cx="317.0" cy="264.4" r="5"/></g><g class="mark"><title>accuracy reward, 19: 0.05</title><circle class="s1 ring" cx="331.9" cy="268.3" r="5"/></g><g class="mark"><title>accuracy reward, 20: 0.05</title><circle class="s1 ring" cx="346.8" cy="267.5" r="5"/></g><g class="mark"><title>accuracy reward, 21: 0.05</title><circle class="s1 ring" cx="361.6" cy="267.5" r="5"/></g><g class="mark"><title>accuracy reward, 22: 0.06</title><circle class="s1 ring" cx="376.5" cy="265.9" r="5"/></g><g class="mark"><title>accuracy reward, 23: 0.05</title><circle class="s1 ring" cx="391.4" cy="267.5" r="5"/></g><g class="mark"><title>accuracy reward, 24: 0.05</title><circle class="s1 ring" cx="406.3" cy="268.3" r="5"/></g><g class="mark"><title>accuracy reward, 25: 0.04</title><circle class="s1 ring" cx="421.2" cy="269.1" r="5"/></g><g class="mark"><title>accuracy reward, 26: 0.04</title><circle class="s1 ring" cx="436.1" cy="269.8" r="5"/></g><g class="mark"><title>accuracy reward, 27: 0.04</title><circle class="s1 ring" cx="450.9" cy="269.8" r="5"/></g><g class="mark"><title>accuracy reward, 28: 0.03</title><circle class="s1 ring" cx="465.8" cy="271.4" r="5"/></g><g class="mark"><title>accuracy reward, 29: 0.04</title><circle class="s1 ring" cx="480.7" cy="270.6" r="5"/></g><g class="mark"><title>accuracy reward, 30: 0.04</title><circle class="s1 ring" cx="495.6" cy="269.8" r="5"/></g><g class="mark"><title>accuracy reward, 31: 0.03</title><circle class="s1 ring" cx="510.5" cy="271.4" r="5"/></g><g class="mark"><title>accuracy reward, 32: 0.03</title><circle class="s1 ring" cx="525.4" cy="272.2" r="5"/></g><g class="mark"><title>accuracy reward, 33: 0.03</title><circle class="s1 ring" cx="540.2" cy="271.4" r="5"/></g><g class="mark"><title>accuracy reward, 34: 0.04</title><circle class="s1 ring" cx="555.1" cy="270.6" r="5"/></g><g class="mark"><title>accuracy reward, 35: 0.03</title><circle class="s1 ring" cx="570.0" cy="272.2" r="5"/></g><line class="grid" x1="576.0" y1="46.4" x2="586.0" y2="46.4"/><rect class="s2" x="590.0" y="41.4" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="50.4" text-anchor="start">format reward: 0.93</text><line class="grid" x1="576.0" y1="272.2" x2="586.0" y2="272.2"/><rect class="s1" x="590.0" y="267.2" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="276.2" text-anchor="start">accuracy reward: 0.03</text><text class="t-tick" x="317.0" y="320.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">mean reward (trailing 10 steps)</text></svg><figcaption>The base model run. Trailing 10-step averages: each of the first nine points averages the steps so far. The tables use separate windows, so their numbers differ. The format reward climbs to about 0.9 within 15 steps. The accuracy reward stays near 0.04 the whole time.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 800 300" role="img" aria-label="Mean answer length in tokens of the base model run, trailing 10-step averages: 140 at the start and 35 at step 35."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="580" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0</text><line class="grid" x1="64" y1="140.0" x2="580" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">80</text><line class="grid" x1="64" y1="30.0" x2="580" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">160</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="200.6" y="270.0" text-anchor="middle">10</text><text class="t-tick" x="352.4" y="270.0" text-anchor="middle">20</text><text class="t-tick" x="504.1" y="270.0" text-anchor="middle">30</text><line class="axis" x1="64" y1="250" x2="580" y2="250"/><polyline class="l3" points="64.0,57.7 79.2,121.9 94.4,142.9 109.5,162.1 124.7,172.3 139.9,181.0 155.1,187.0 170.2,190.3 185.4,189.5 200.6,184.7 215.8,194.8 230.9,192.3 246.1,190.5 261.3,186.5 276.5,184.3 291.6,180.7 306.8,176.5 322.0,174.0 337.2,171.5 352.4,175.5 367.5,174.4 382.7,175.9 397.9,178.3 413.1,178.1 428.2,179.1 443.4,181.0 458.6,182.7 473.8,183.2 488.9,187.8 504.1,190.0 519.3,196.3 534.5,200.4 549.6,202.3 564.8,203.3 580.0,202.1"/><g class="mark"><title>mean length (tokens), 1: 140</title><circle class="s3 ring" cx="64.0" cy="57.7" r="5"/></g><g class="mark"><title>mean length (tokens), 2: 93</title><circle class="s3 ring" cx="79.2" cy="121.9" r="5"/></g><g class="mark"><title>mean length (tokens), 3: 78</title><circle class="s3 ring" cx="94.4" cy="142.9" r="5"/></g><g class="mark"><title>mean length (tokens), 4: 64</title><circle class="s3 ring" cx="109.5" cy="162.1" r="5"/></g><g class="mark"><title>mean length (tokens), 5: 56</title><circle class="s3 ring" cx="124.7" cy="172.3" r="5"/></g><g class="mark"><title>mean length (tokens), 6: 50</title><circle class="s3 ring" cx="139.9" cy="181.0" r="5"/></g><g class="mark"><title>mean length (tokens), 7: 46</title><circle class="s3 ring" cx="155.1" cy="187.0" r="5"/></g><g class="mark"><title>mean length (tokens), 8: 43</title><circle class="s3 ring" cx="170.2" cy="190.3" r="5"/></g><g class="mark"><title>mean length (tokens), 9: 44</title><circle class="s3 ring" cx="185.4" cy="189.5" r="5"/></g><g class="mark"><title>mean length (tokens), 10: 48</title><circle class="s3 ring" cx="200.6" cy="184.7" r="5"/></g><g class="mark"><title>mean length (tokens), 11: 40</title><circle class="s3 ring" cx="215.8" cy="194.8" r="5"/></g><g class="mark"><title>mean length (tokens), 12: 42</title><circle class="s3 ring" cx="230.9" cy="192.3" r="5"/></g><g class="mark"><title>mean length (tokens), 13: 43</title><circle class="s3 ring" cx="246.1" cy="190.5" r="5"/></g><g class="mark"><title>mean length (tokens), 14: 46</title><circle class="s3 ring" cx="261.3" cy="186.5" r="5"/></g><g class="mark"><title>mean length (tokens), 15: 48</title><circle class="s3 ring" cx="276.5" cy="184.3" r="5"/></g><g class="mark"><title>mean length (tokens), 16: 50</title><circle class="s3 ring" cx="291.6" cy="180.7" r="5"/></g><g class="mark"><title>mean length (tokens), 17: 53</title><circle class="s3 ring" cx="306.8" cy="176.5" r="5"/></g><g class="mark"><title>mean length (tokens), 18: 55</title><circle class="s3 ring" cx="322.0" cy="174.0" r="5"/></g><g class="mark"><title>mean length (tokens), 19: 57</title><circle class="s3 ring" cx="337.2" cy="171.5" r="5"/></g><g class="mark"><title>mean length (tokens), 20: 54</title><circle class="s3 ring" cx="352.4" cy="175.5" r="5"/></g><g class="mark"><title>mean length (tokens), 21: 55</title><circle class="s3 ring" cx="367.5" cy="174.4" r="5"/></g><g class="mark"><title>mean length (tokens), 22: 54</title><circle class="s3 ring" cx="382.7" cy="175.9" r="5"/></g><g class="mark"><title>mean length (tokens), 23: 52</title><circle class="s3 ring" cx="397.9" cy="178.3" r="5"/></g><g class="mark"><title>mean length (tokens), 24: 52</title><circle class="s3 ring" cx="413.1" cy="178.1" r="5"/></g><g class="mark"><title>mean length (tokens), 25: 52</title><circle class="s3 ring" cx="428.2" cy="179.1" r="5"/></g><g class="mark"><title>mean length (tokens), 26: 50</title><circle class="s3 ring" cx="443.4" cy="181.0" r="5"/></g><g class="mark"><title>mean length (tokens), 27: 49</title><circle class="s3 ring" cx="458.6" cy="182.7" r="5"/></g><g class="mark"><title>mean length (tokens), 28: 49</title><circle class="s3 ring" cx="473.8" cy="183.2" r="5"/></g><g class="mark"><title>mean length (tokens), 29: 45</title><circle class="s3 ring" cx="488.9" cy="187.8" r="5"/></g><g class="mark"><title>mean length (tokens), 30: 44</title><circle class="s3 ring" cx="504.1" cy="190.0" r="5"/></g><g class="mark"><title>mean length (tokens), 31: 39</title><circle class="s3 ring" cx="519.3" cy="196.3" r="5"/></g><g class="mark"><title>mean length (tokens), 32: 36</title><circle class="s3 ring" cx="534.5" cy="200.4" r="5"/></g><g class="mark"><title>mean length (tokens), 33: 35</title><circle class="s3 ring" cx="549.6" cy="202.3" r="5"/></g><g class="mark"><title>mean length (tokens), 34: 34</title><circle class="s3 ring" cx="564.8" cy="203.3" r="5"/></g><g class="mark"><title>mean length (tokens), 35: 35</title><circle class="s3 ring" cx="580.0" cy="202.1" r="5"/></g><line class="grid" x1="586.0" y1="202.1" x2="596.0" y2="202.1"/><rect class="s3" x="600.0" y="197.1" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="206.1" text-anchor="start">mean length (tokens): 35</text><text class="t-tick" x="322.0" y="290.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">tokens per answer (trailing 10 steps)</text></svg><figcaption>Answer length in the base model run, as trailing 10-step averages again, not the windows of the table. Answers get shorter, not longer: they drop from about 140 tokens at step 1 to between about 30 and 60 tokens.</figcaption></figure>

The format reward was 0.762 in the first 10 steps and 0.944 in the last 5. The accuracy reward stayed between 0.031 and 0.050. And the answers got much shorter, from 139.9 tokens at step 1 to 34.1 tokens on average in steps 31 to 35. The held-out test after training shows the same thing on new questions:

```text
AFTER training: accuracy 0.040  format 0.985  mean length 37.3 tokens  (51 s)
after: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
after: our format parser and an independent regular expression agree on 200 of 200 answers
```

Format went from 35.5% to 98.5%, but accuracy fell from 10% to 4%, and the mean answer shrank from 98.9 to 37.3 tokens. On this model and in this short run, the shape improved and the accuracy did not. Neither number measures reasoning by itself.

The samples show what the model writes. Here are three answers at step 2 and three at step 25:

```text
== base model, training step 2, gold answer 10
Q: At the burger hut, you can buy a burger for $5, french fries for $3, and a soft drink for $3.  If you order a special burger meal, you get all 3 of th...
  [accuracy 0, format 1] '<think> reasoning process here </think>\n<answer> Boone has eaten all but 1 of his burger meals </answer>'
  [accuracy 0, format 0] '<think> Burger-Broblems </think>. <answer> Joe eats at an awesome burger shack </answer>'
  [accuracy 0, format 0] "<think> calculating with burger marketing </think> <answer> (burger meals relate relationship 1 )<item> 1'* burger meals are 2 *$ 5 = $10 </item> <item> 1*\\$3 + 1*\\$3 = $6 </item> <item> 1*burger meals total = $12 </item> <think> assuming 1 * burger meals are equal to 1 * food items </think> <item> 6 * $2 = $12 </item> <item> 10 + $12 = $22 </item> <answer> savings = food items - burger meals = $12 - $10 = $2 </answe"
== base model, training step 25, gold answer 8000
Q: Mr. Wells has a garden of flowers with 50 rows. If each row has 400 flowers and Mr. Wells cuts 60% of the flowers, how many flowers are remaining in t...
  [accuracy 0, format 1] "<think> First, let's figure out the total number of flowers Mr. Wells has. </think> <answer> 50 x 400 = 20,000 flowers </answer>"
  [accuracy 0, format 1] '<think> Subtract 60% of total flowers </think> <answer> 40*50 - 0.6*50 = 1600 </answer>'
  [accuracy 0, format 1] '<think> Call us!</think> <answer> 400 </answer>'
```

At step 2 one answer copies "reasoning process here", the placeholder text of Table 1, into the think tags. The second has an answer with no number at all. The third opens new tags inside the answer, gets the prices wrong and ends with a saving of 2 dollars. The right one is 10.

The log cuts the question, so here is the rest. A burger meal costs 9.50 dollars and its three parts cost 11. A kid's meal costs 5 dollars and its parts cost 7. The family buys 4 burger meals and 2 kid's meals, so it saves $$4 \times (11 - 9.50) + 2 \times (7 - 5) = 10$$.

By step 25 the answers are short and tidy: a sentence of thinking, then an expression or a number. The format rule cannot tell real thinking from a copied placeholder, so a short well-formed answer is the cheapest way to earn one point.

This is the problem behind "equal-reward groups" in the table. Suppose all 8 answers to a question have the right shape and all 8 are wrong. Then they all get a reward of 1, and every advantage is 0. The group gives no reward signal; only the KL term still acts on it.

In steps 31 to 35, half of the groups had equal rewards. The log does not say how each of them looked. But accuracy was 0.031 and the format reward 0.944, so this case was very likely the common one.

By then most answers had the right shape and almost none were right, so the rewards had few differences to work with.

The table has one more surprise: a KL of 24.257 at step 1, against a median of 0.204. After a single optimiser step, the second mini-batch already had a very large KL. A few tokens whose probability fell far below the reference would explain it, but we saved only the mean, not the values of the tokens. The first AdamW step is the likely reason. It moves most weights by about a full learning rate, and in the TRL check one such step crushed a common first word.

The KL was back at 0.143 by step 2.

> [!PAPER] · §4.1 · page 15
> [![Section 4.1 of the paper: smaller models relying on the large-scale RL require enormous computational power and may not even achieve the performance of distillation; advancing further may require more powerful base models and larger-scale reinforcement learning](/img/papers/deepseek-r1/p8-small.png)](/img/papers/deepseek-r1/p8-small.png)
>
> **What it says:** "smaller models relying on the large-scale RL mentioned in this paper require enormous computational power and may not even achieve the performance of distillation". Going further "may still require more powerful base models and larger-scale reinforcement learning."
>
> **What it means:**
>
> The paper compares two ways to make a small model reason: RL on the small model itself, and distillation from a big one. For small models, it says, RL costs a lot and may still fall short. It does not say why, and it does not claim that RL can never find new behaviour.
>
> One plausible reason is easy to see in code. GRPO learns from the answers that score better than their group. If a model almost never writes a right answer, the accuracy rule gives almost no signal. Differences in format can still give positive advantages. Whether RL mostly sharpens what a model can already do, or also finds new things, is an open question ([Part 4](r1-zero-aha-moment.md#was-the-aha-moment-new) weighs the evidence). [Part 6](r1-distilled-models-tested.md#distillation-or-rl) shows the paper's own test on a 32B model.

Our plan was to try the base model first. If it earned almost no accuracy reward, we would switch to the instruction-tuned model. It earned almost none, and its held-out accuracy fell.

## The run: second try, the Instruct model

Qwen2.5-0.5B-Instruct has the same size, but it was fine-tuned to follow instructions and to explain its steps. That is a long way from R1-Zero's pure start, and we say so. It is closer to DeepSeek-R1, which starts RL from a fine-tuned model ([Part 5](part-5-the-r1-pipeline.md)).

Before training, its greedy answers were right 16.5% of the time, and 55% had the right shape:

```text
BEFORE training: accuracy 0.165  format 0.550  mean length 115.1 tokens  (90 s)
before: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
before: our format parser and an independent regular expression agree on 200 of 200 answers
```

Then 122 steps of our GRPO, the whole 80-minute budget. Here are the first steps and the last steps of the log:

```text
step    1  reward 0.500  acc 0.062  format 0.438  length  132.2  kl 1.16192  clipped 0.0395  memory 1.4 GB  43 s
step    2  reward 0.344  acc 0.062  format 0.281  length  158.5  kl 0.09710  clipped 0.0079  memory 1.4 GB  90 s
step    3  reward 0.406  acc 0.062  format 0.344  length  123.7  kl 0.13512  clipped 0.0134  memory 1.4 GB  134 s
step    4  reward 0.469  acc 0.000  format 0.469  length  183.0  kl 0.07868  clipped 0.0024  memory 1.4 GB  177 s
step    5  reward 0.625  acc 0.031  format 0.594  length  144.8  kl 0.08281  clipped 0.0026  memory 1.4 GB  223 s
step  118  reward 1.188  acc 0.281  format 0.906  length  165.5  kl 0.11107  clipped 0.0002  memory 1.1 GB  4672 s
step  119  reward 1.375  acc 0.406  format 0.969  length  141.3  kl 0.10981  clipped 0.0007  memory 1.1 GB  4705 s
step  120  reward 1.312  acc 0.344  format 0.969  length  158.0  kl 0.09827  clipped 0.0006  memory 1.1 GB  4745 s
step  121  reward 1.188  acc 0.281  format 0.906  length  158.6  kl 0.09319  clipped 0.0008  memory 1.1 GB  4787 s
step  122  reward 1.188  acc 0.344  format 0.844  length  187.2  kl 0.10839  clipped 0.0005  memory 1.1 GB  4829 s
```

And the 10-step windows:

```text
== instruct model: 122 steps in 80 minutes
steps    accuracy  format  length  KL      clipped  equal-reward groups  seconds per step     max RSS GB
  1- 10     0.041   0.656   114.7   0.217   0.0077                 0.23              40.2            1.4
 11- 20     0.075   0.966    78.9   0.120   0.0021                 0.42              36.4            1.4
 21- 30     0.131   0.931   125.3   0.088   0.0003                 0.20              40.4            1.5
 31- 40     0.113   0.944   117.3   0.106   0.0007                 0.42              35.7            1.5
 41- 50     0.338   0.953   133.5   0.109   0.0012                 0.33              39.6            1.5
 51- 60     0.206   0.950   140.2   0.103   0.0006                 0.33              40.3            1.4
 61- 70     0.122   0.963   108.3   0.143   0.0005                 0.47              41.5            1.2
 71- 80     0.259   0.972   124.6   0.121   0.0006                 0.28              38.1            1.1
 81- 90     0.297   0.959   148.0   0.122   0.0006                 0.28              41.6            1.1
 91-100     0.303   0.953   138.0   0.137   0.0008                 0.12              42.0            1.1
101-110     0.250   0.978   143.4   0.122   0.0002                 0.30              40.7            1.2
111-120     0.359   0.959   147.1   0.111   0.0004                 0.12              38.1            1.2
121-122     0.312   0.875   172.9   0.101   0.0006                 0.00              42.0            1.1
```

[![Terminal output of the Instruct run: evaluation before, 122 GRPO steps, evaluation after](/img/papers/deepseek-r1/r1_part8_train_instruct-run.png)](/img/papers/deepseek-r1/r1_part8_train_instruct-run.png)

<figure class="fig"><svg viewBox="0 0 800 330" role="img" aria-label="Training rewards of the Instruct model run, trailing 10-step averages. Format reward goes from 0.44 to 0.94; accuracy reward from 0.06 to 0.35, over 122 steps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="570" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">0</text><line class="grid" x1="64" y1="217.5" x2="570" y2="217.5"/><text class="t-tick" x="56.0" y="221.5" text-anchor="end">0.25</text><line class="grid" x1="64" y1="155.0" x2="570" y2="155.0"/><text class="t-tick" x="56.0" y="159.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="92.5" x2="570" y2="92.5"/><text class="t-tick" x="56.0" y="96.5" text-anchor="end">0.75</text><line class="grid" x1="64" y1="30.0" x2="570" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.00</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">1</text><text class="t-tick" x="164.4" y="300.0" text-anchor="middle">25</text><text class="t-tick" x="268.9" y="300.0" text-anchor="middle">50</text><text class="t-tick" x="373.5" y="300.0" text-anchor="middle">75</text><text class="t-tick" x="478.0" y="300.0" text-anchor="middle">100</text><line class="axis" x1="64" y1="280" x2="570" y2="280"/><polyline class="l2" points="64.0,170.6 80.7,173.8 97.5,121.1 114.2,73.0 130.9,45.6 147.6,35.5 164.4,40.2 181.1,46.4 197.8,46.4 214.5,41.7 231.3,42.5 248.0,41.7 264.7,41.7 281.5,46.4 298.2,47.2 314.9,42.5 331.6,40.2 348.4,39.4 365.1,34.7 381.8,31.6 398.5,37.0 415.3,42.5 432.0,37.0 448.7,42.5 465.5,40.2 482.2,41.7 498.9,37.8 515.6,33.9 532.4,33.9 549.1,39.4 565.8,42.5 570.0,45.6"/><g class="mark"><title>format reward, 1: 0.44</title><circle class="s2 ring" cx="64.0" cy="170.6" r="5"/></g><g class="mark"><title>format reward, 5: 0.42</title><circle class="s2 ring" cx="80.7" cy="173.8" r="5"/></g><g class="mark"><title>format reward, 9: 0.64</title><circle class="s2 ring" cx="97.5" cy="121.1" r="5"/></g><g class="mark"><title>format reward, 13: 0.83</title><circle class="s2 ring" cx="114.2" cy="73.0" r="5"/></g><g class="mark"><title>format reward, 17: 0.94</title><circle class="s2 ring" cx="130.9" cy="45.6" r="5"/></g><g class="mark"><title>format reward, 21: 0.98</title><circle class="s2 ring" cx="147.6" cy="35.5" r="5"/></g><g class="mark"><title>format reward, 25: 0.96</title><circle class="s2 ring" cx="164.4" cy="40.2" r="5"/></g><g class="mark"><title>format reward, 29: 0.93</title><circle class="s2 ring" cx="181.1" cy="46.4" r="5"/></g><g class="mark"><title>format reward, 33: 0.93</title><circle class="s2 ring" cx="197.8" cy="46.4" r="5"/></g><g class="mark"><title>format reward, 37: 0.95</title><circle class="s2 ring" cx="214.5" cy="41.7" r="5"/></g><g class="mark"><title>format reward, 41: 0.95</title><circle class="s2 ring" cx="231.3" cy="42.5" r="5"/></g><g class="mark"><title>format reward, 45: 0.95</title><circle class="s2 ring" cx="248.0" cy="41.7" r="5"/></g><g class="mark"><title>format reward, 49: 0.95</title><circle class="s2 ring" cx="264.7" cy="41.7" r="5"/></g><g class="mark"><title>format reward, 53: 0.93</title><circle class="s2 ring" cx="281.5" cy="46.4" r="5"/></g><g class="mark"><title>format reward, 57: 0.93</title><circle class="s2 ring" cx="298.2" cy="47.2" r="5"/></g><g class="mark"><title>format reward, 61: 0.95</title><circle class="s2 ring" cx="314.9" cy="42.5" r="5"/></g><g class="mark"><title>format reward, 65: 0.96</title><circle class="s2 ring" cx="331.6" cy="40.2" r="5"/></g><g class="mark"><title>format reward, 69: 0.96</title><circle class="s2 ring" cx="348.4" cy="39.4" r="5"/></g><g class="mark"><title>format reward, 73: 0.98</title><circle class="s2 ring" cx="365.1" cy="34.7" r="5"/></g><g class="mark"><title>format reward, 77: 0.99</title><circle class="s2 ring" cx="381.8" cy="31.6" r="5"/></g><g class="mark"><title>format reward, 81: 0.97</title><circle class="s2 ring" cx="398.5" cy="37.0" r="5"/></g><g class="mark"><title>format reward, 85: 0.95</title><circle class="s2 ring" cx="415.3" cy="42.5" r="5"/></g><g class="mark"><title>format reward, 89: 0.97</title><circle class="s2 ring" cx="432.0" cy="37.0" r="5"/></g><g class="mark"><title>format reward, 93: 0.95</title><circle class="s2 ring" cx="448.7" cy="42.5" r="5"/></g><g class="mark"><title>format reward, 97: 0.96</title><circle class="s2 ring" cx="465.5" cy="40.2" r="5"/></g><g class="mark"><title>format reward, 101: 0.95</title><circle class="s2 ring" cx="482.2" cy="41.7" r="5"/></g><g class="mark"><title>format reward, 105: 0.97</title><circle class="s2 ring" cx="498.9" cy="37.8" r="5"/></g><g class="mark"><title>format reward, 109: 0.98</title><circle class="s2 ring" cx="515.6" cy="33.9" r="5"/></g><g class="mark"><title>format reward, 113: 0.98</title><circle class="s2 ring" cx="532.4" cy="33.9" r="5"/></g><g class="mark"><title>format reward, 117: 0.96</title><circle class="s2 ring" cx="549.1" cy="39.4" r="5"/></g><g class="mark"><title>format reward, 121: 0.95</title><circle class="s2 ring" cx="565.8" cy="42.5" r="5"/></g><g class="mark"><title>format reward, 122: 0.94</title><circle class="s2 ring" cx="570.0" cy="45.6" r="5"/></g><polyline class="l1" points="64.0,264.4 80.7,269.1 97.5,270.5 114.2,273.0 130.9,267.5 147.6,256.6 164.4,250.3 181.1,242.5 197.8,251.1 214.5,257.3 231.3,248.8 248.0,220.6 264.7,198.0 281.5,205.8 298.2,222.2 314.9,226.1 331.6,234.7 348.4,246.4 365.1,238.6 381.8,221.4 398.5,215.9 415.3,215.9 432.0,203.4 448.7,201.1 465.5,208.1 482.2,213.6 498.9,223.0 515.6,220.6 532.4,202.7 549.1,198.0 565.8,190.9 570.0,191.7"/><g class="mark"><title>accuracy reward, 1: 0.06</title><circle class="s1 ring" cx="64.0" cy="264.4" r="5"/></g><g class="mark"><title>accuracy reward, 5: 0.04</title><circle class="s1 ring" cx="80.7" cy="269.1" r="5"/></g><g class="mark"><title>accuracy reward, 9: 0.04</title><circle class="s1 ring" cx="97.5" cy="270.5" r="5"/></g><g class="mark"><title>accuracy reward, 13: 0.03</title><circle class="s1 ring" cx="114.2" cy="273.0" r="5"/></g><g class="mark"><title>accuracy reward, 17: 0.05</title><circle class="s1 ring" cx="130.9" cy="267.5" r="5"/></g><g class="mark"><title>accuracy reward, 21: 0.09</title><circle class="s1 ring" cx="147.6" cy="256.6" r="5"/></g><g class="mark"><title>accuracy reward, 25: 0.12</title><circle class="s1 ring" cx="164.4" cy="250.3" r="5"/></g><g class="mark"><title>accuracy reward, 29: 0.15</title><circle class="s1 ring" cx="181.1" cy="242.5" r="5"/></g><g class="mark"><title>accuracy reward, 33: 0.12</title><circle class="s1 ring" cx="197.8" cy="251.1" r="5"/></g><g class="mark"><title>accuracy reward, 37: 0.09</title><circle class="s1 ring" cx="214.5" cy="257.3" r="5"/></g><g class="mark"><title>accuracy reward, 41: 0.12</title><circle class="s1 ring" cx="231.3" cy="248.8" r="5"/></g><g class="mark"><title>accuracy reward, 45: 0.24</title><circle class="s1 ring" cx="248.0" cy="220.6" r="5"/></g><g class="mark"><title>accuracy reward, 49: 0.33</title><circle class="s1 ring" cx="264.7" cy="198.0" r="5"/></g><g class="mark"><title>accuracy reward, 53: 0.30</title><circle class="s1 ring" cx="281.5" cy="205.8" r="5"/></g><g class="mark"><title>accuracy reward, 57: 0.23</title><circle class="s1 ring" cx="298.2" cy="222.2" r="5"/></g><g class="mark"><title>accuracy reward, 61: 0.22</title><circle class="s1 ring" cx="314.9" cy="226.1" r="5"/></g><g class="mark"><title>accuracy reward, 65: 0.18</title><circle class="s1 ring" cx="331.6" cy="234.7" r="5"/></g><g class="mark"><title>accuracy reward, 69: 0.13</title><circle class="s1 ring" cx="348.4" cy="246.4" r="5"/></g><g class="mark"><title>accuracy reward, 73: 0.17</title><circle class="s1 ring" cx="365.1" cy="238.6" r="5"/></g><g class="mark"><title>accuracy reward, 77: 0.23</title><circle class="s1 ring" cx="381.8" cy="221.4" r="5"/></g><g class="mark"><title>accuracy reward, 81: 0.26</title><circle class="s1 ring" cx="398.5" cy="215.9" r="5"/></g><g class="mark"><title>accuracy reward, 85: 0.26</title><circle class="s1 ring" cx="415.3" cy="215.9" r="5"/></g><g class="mark"><title>accuracy reward, 89: 0.31</title><circle class="s1 ring" cx="432.0" cy="203.4" r="5"/></g><g class="mark"><title>accuracy reward, 93: 0.32</title><circle class="s1 ring" cx="448.7" cy="201.1" r="5"/></g><g class="mark"><title>accuracy reward, 97: 0.29</title><circle class="s1 ring" cx="465.5" cy="208.1" r="5"/></g><g class="mark"><title>accuracy reward, 101: 0.27</title><circle class="s1 ring" cx="482.2" cy="213.6" r="5"/></g><g class="mark"><title>accuracy reward, 105: 0.23</title><circle class="s1 ring" cx="498.9" cy="223.0" r="5"/></g><g class="mark"><title>accuracy reward, 109: 0.24</title><circle class="s1 ring" cx="515.6" cy="220.6" r="5"/></g><g class="mark"><title>accuracy reward, 113: 0.31</title><circle class="s1 ring" cx="532.4" cy="202.7" r="5"/></g><g class="mark"><title>accuracy reward, 117: 0.33</title><circle class="s1 ring" cx="549.1" cy="198.0" r="5"/></g><g class="mark"><title>accuracy reward, 121: 0.36</title><circle class="s1 ring" cx="565.8" cy="190.9" r="5"/></g><g class="mark"><title>accuracy reward, 122: 0.35</title><circle class="s1 ring" cx="570.0" cy="191.7" r="5"/></g><line class="grid" x1="576.0" y1="45.6" x2="586.0" y2="45.6"/><rect class="s2" x="590.0" y="40.6" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="49.6" text-anchor="start">format reward: 0.94</text><line class="grid" x1="576.0" y1="191.7" x2="586.0" y2="191.7"/><rect class="s1" x="590.0" y="186.7" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="195.7" text-anchor="start">accuracy reward: 0.35</text><text class="t-tick" x="317.0" y="320.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">mean reward (trailing 10 steps)</text></svg><figcaption>The Instruct model run. Trailing 10-step averages: each of the first nine points averages the steps so far. The tables use separate windows, so their numbers differ. The format reward rises from below 0.5 to above 0.9 within about 15 steps. The accuracy reward rises from about 0.05 to about 0.3, and it moves a lot from step to step.</figcaption></figure>

Three things happened. The format was learned first: the format reward was 0.656 in the first 10 steps and 0.966 in the next 10. The accuracy reward rose more slowly. It was 0.041 in the first 10 steps, 0.338 in steps 41 to 50, and 0.359 in steps 111 to 120. On the way it dipped as low as 0.122.

With only 4 questions per step, one step can show 0.000 and two steps later 0.250, so read the trend, not single steps. And the answers did not collapse. They dipped to about 79 tokens on average in steps 11 to 20, then grew back to about 140.

The held-out test confirms the trend on questions the model never trained on:

```text
AFTER training: accuracy 0.390  format 0.980  mean length 159.8 tokens  (92 s)
after: our accuracy rule and math_verify agree on 200 of 200 answers (both read the text inside the last answer tags)
after: our format parser and an independent regular expression agree on 200 of 200 answers
```

<figure class="fig"><svg viewBox="0 0 680 300" role="img" aria-label="Held-out GSM8K, 200 questions, greedy: accuracy 0.165 before and 0.390 after training; format 0.550 before and 0.980 after."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-2" x="120.0" y="218.7" width="70.0" height="31.4" rx="4"/><text class="t-note" x="155.0" y="210.7" text-anchor="middle">0.165</text><text class="t-tick" x="155.0" y="268.0" text-anchor="middle">before</text><rect class="box-1" x="210.0" y="175.9" width="70.0" height="74.1" rx="4"/><text class="t-note" x="245.0" y="167.9" text-anchor="middle">0.390</text><text class="t-tick" x="245.0" y="268.0" text-anchor="middle">after</text><text class="t-title" x="200.0" y="290.0" text-anchor="middle">accuracy</text><rect class="box-2" x="380.0" y="145.5" width="70.0" height="104.5" rx="4"/><text class="t-note" x="415.0" y="137.5" text-anchor="middle">0.550</text><text class="t-tick" x="415.0" y="268.0" text-anchor="middle">before</text><rect class="box-1" x="470.0" y="63.8" width="70.0" height="186.2" rx="4"/><text class="t-note" x="505.0" y="55.8" text-anchor="middle">0.980</text><text class="t-tick" x="505.0" y="268.0" text-anchor="middle">after</text><text class="t-title" x="460.0" y="290.0" text-anchor="middle">format</text><line class="axis" x1="100" y1="250" x2="620" y2="250"/></svg><figcaption>The 200 held-out GSM8K questions, greedy answers, before and after 122 steps of GRPO. Accuracy goes from 0.165 to 0.390, and the share of well-formed answers from 0.550 to 0.980.</figcaption></figure>

Accuracy went from 16.5% to 39.0%: 33 right answers before, 78 after. 196 of the 200 answers now have the right shape.

This is accuracy under our rule, and the rule needs the answer tags. So part of the gain can be format, not maths. Held-out question 18 shows it: before training, the model worked out the right 7 dozen eggs, but never opened the answer tag, and got 0. After training it gave the same 7 in the tags and got 1. We did not measure how much of the gain is of this kind.

Is the gain more than luck?

### Is the gain larger than the noise?

Another 200 questions would give a slightly different score. How different? Each answer is right (1) or wrong (0). If the true accuracy is $$p$$, the squared distance from the mean is $$(1-p)^2$$ with probability $$p$$, and $$p^2$$ with probability $$1-p$$.

The average is $$p(1-p)^2 + (1-p)p^2 = p(1-p)$$. That is the variance of one answer. The mean of $$n$$ independent answers has a variance $$n$$ times smaller. For the gap between two scores from separate sets of questions, the two variances add up:

$$
\text{SE} = \sqrt{\frac{p_0(1-p_0)}{n} + \frac{p_1(1-p_1)}{n}}
$$

SE is the standard error, the typical size of the luck in the gap. $$p_0$$ is the accuracy before, $$p_1$$ the accuracy after, and $$n = 200$$. This is a textbook formula. For the Instruct model:

$$
\text{SE} = \sqrt{\frac{0.165 \times 0.835}{200} + \frac{0.39 \times 0.61}{200}} = \sqrt{0.000689 + 0.001190} = 0.0433
$$

The gap is 0.225, which would be 5.2 standard errors. But our two scores are not separate: both use the same 200 questions. The right formula looks at each question by itself. Its change is $$+1$$ if it became right, $$-1$$ if it became wrong, and 0 if nothing changed.

Let $$W$$ questions become right and $$F$$ become wrong. The changes add up to $$W - F$$, and their squares add up to $$W + F$$. Put both into the sample variance and divide by $$n$$ for the mean:

$$
\text{SE}_{\text{paired}} = \sqrt{\frac{W + F - (W-F)^2/n}{n\,(n-1)}}
$$

On the 40 questions with saved text, $$W = 9$$ and $$F = 4$$. That is a gain of 0.125 with a standard error of 0.089, which proves little alone. For all 200 we know only $$W - F = 45$$, because we did not save the other verdicts.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r8_flip"></div><figcaption>The 40 held-out questions with saved text, one tile each. A green tile is raised when the answer is right: 7 before training, 12 after. The third view shows only what changed. Nine tiles rise, because they became right, and four sink, because they became wrong. The gain of 5 hides 13 changes.</figcaption></figure>

The saved ones still give limits. At least 4 questions became wrong. At most 30 did, because 33 were right before and 3 of those are known to have stayed right. So the standard error lies between 0.033 and 0.049, and the gap is 4.6 to 6.9 of them. Luck alone almost never gives that; 2 is a common line for "probably real".

For the base model the same count gives 2.3 to 3.6 standard errors for the fall from 0.10 to 0.04, so that evidence is weaker. All of this covers only the choice of questions. This is one run with one seed, and another seed could give another gain, so we do not claim a precise size.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="Before and after training on 200 held-out questions. Base model: right shape 35.5% to 98.5%, right answer 10% to 4%. Instruct model: right shape 55% to 98%, right answer 16.5% to 39.0%."><text class="sk-t sk-b" x="232" y="34" font-size="22" text-anchor="middle">before</text><text class="sk-t sk-b" x="470" y="34" font-size="22" text-anchor="middle">after</text><text class="sk-t sk-c2 sk-b" x="16" y="80" font-size="22" text-anchor="start">base</text><text class="sk-t sk-cq" x="16" y="108" font-size="19.5" text-anchor="start">35 steps</text><text class="sk-t" x="16" y="150" font-size="19.5" text-anchor="start">right shape</text><text class="sk-t" x="16" y="194" font-size="19.5" text-anchor="start">right answer</text><path class="sk-f0" d="M172 52L292 52Q304 52 304 64L304 204Q304 216 292 216L172 216Q160 216 160 204L160 64Q160 52 172 52Z"/><path class="sk-l0" d="M169.8 50.6 C197.9 53.1, 220.1 52.8, 290.3 50.6 M171.4 51.8 C212.9 53.2, 256.5 53.2, 291.9 51.2 M292 52 C299.1 50.6, 303.7 55.7, 304.5 65.7 M292.7 52.6 C302.4 51.5, 304.5 55.7, 304.7 66.2 M304 65.9 C305.2 109, 305.8 150.6, 303.6 206 M303.3 64.1 C302 102.1, 303.3 138.4, 304.4 204.9 M304 204 C302.6 211.7, 299.1 215.9, 290.7 218.2 M305.3 204.6 C302.9 210.7, 297.5 217, 289.7 213.7 M292.2 215.5 C249.2 217.7, 202.8 216, 174.2 217.3 M291 217 C263.4 215.5, 233.5 215.9, 173 215.8 M172 216 C165.6 217.8, 162 211.5, 158.3 202.6 M173.5 214.3 C164.5 218.1, 159 213.1, 162.3 205.2 M159.6 205.7 C162 155.8, 161.6 112.9, 160.4 65.3 M159.5 202.9 C158.5 151.4, 159 100.7, 160.3 64.6 M160 64 C160.7 57.7, 164.5 50.4, 173.3 50 M160.8 65.6 C161.5 55.3, 164.8 52.8, 173.6 53.7 M172 52 C172 52, 172 52, 172 52 M172 52 C172 52, 172 52, 172 52"/><path class="sk-f2" d="M410 52L530 52Q542 52 542 64L542 204Q542 216 530 216L410 216Q398 216 398 204L398 64Q398 52 410 52Z"/><path class="sk-l2" d="M410.9 53.9 C433.4 50.3, 459.7 51.2, 529.6 53.3 M409.8 51 C455.1 50.7, 498.7 52.3, 530.4 50.9 M530 52 C539.8 50.1, 542 54.7, 542.9 62.5 M529.8 52.4 C536.8 53.2, 540.8 56.7, 543.1 65.4 M542.3 62.1 C541.4 97.9, 542.7 131.2, 540 206 M542.3 64.3 C542.3 95.3, 541.6 124.9, 541 203.9 M542 204 C542.7 210, 536.6 218.1, 528.8 215.7 M543.1 202.5 C543.3 212.3, 537.7 216.1, 529.9 218 M528.6 216.4 C483.6 215.4, 435.9 217.2, 412.2 217.7 M530.6 217 C497.4 216.4, 462.7 215.9, 410 215.9 M410 216 C404.1 215.9, 400 209.9, 399.5 202.1 M408.3 214.4 C402.9 217.3, 397.9 212.9, 396.6 202.8 M396.6 202.5 C397.3 163.7, 398.1 121.1, 398.8 65.8 M398.2 203.5 C397.5 164.4, 396.8 125.8, 397.9 63.2 M398 64 C399.1 53.8, 403.6 51.1, 408.6 51.9 M399.2 64.9 C399.4 54.1, 401.1 50.4, 410 51.5 M410 52 C410 52, 410 52, 410 52 M410 52 C410 52, 410 52, 410 52"/><text class="sk-t" x="232" y="151" font-size="22" text-anchor="middle">35.5%</text><text class="sk-t" x="232" y="195" font-size="22" text-anchor="middle">10%</text><text class="sk-t sk-b" x="470" y="151" font-size="22" text-anchor="middle">98.5%</text><text class="sk-t sk-b" x="470" y="195" font-size="22" text-anchor="middle">4%</text><path class="sk-l2 sk-thick" d="M311.7 134.7 C328.8 132.5, 342.1 134.7, 390.9 133.5 M312.2 134.4 C342.5 133.4, 374 134.3, 390.9 134.9"/><path class="sk-l2" d="M389.4 133.9 C387.3 135.9, 385.7 136.9, 378.1 141.5 M390.2 133.9 C387.4 135, 385.2 136.6, 378.5 140.9"/><path class="sk-l2" d="M390.6 133.5 C387.9 133, 386.2 131.7, 378.6 127.4 M390.3 134.4 C387.7 132.9, 385.2 131.2, 378.7 127.4"/><path class="sk-lbad sk-thick" d="M558.3 181.7 C559 183.3, 563.4 187.9, 574.5 194.6 M557.1 180.2 C562.5 184.9, 566.3 188.1, 574 196"/><path class="sk-lbad sk-thick" d="M573.1 180.6 C570.5 182.4, 568.2 188.2, 559.9 197.2 M573.5 179.4 C569 185, 563.9 187.9, 558.5 195.8"/><path class="sk-l3 sk-thick" d="M555.9 143.7 C559.1 144.5, 558.6 147.9, 563.1 150.9 M557 144.4 C558.5 146.5, 561.1 148.6, 564.2 150.9"/><path class="sk-l3 sk-thick" d="M564.7 149.5 C565.6 149.7, 568.6 142.7, 576.9 137.1 M564 151.2 C568.5 146.2, 571.2 140.4, 576 134.2"/><path class="sk-l0 sk-dash" d="M15.9 236.6 C130 235.5, 243.7 234.5, 584.6 236.1 M16.3 235.7 C210.1 236.3, 404.3 236.7, 583.9 235.6"/><text class="sk-t sk-c3 sk-b" x="16" y="280" font-size="22" text-anchor="start">Instruct</text><text class="sk-t sk-cq" x="16" y="308" font-size="19.5" text-anchor="start">122 steps</text><text class="sk-t" x="16" y="350" font-size="19.5" text-anchor="start">right shape</text><text class="sk-t" x="16" y="394" font-size="19.5" text-anchor="start">right answer</text><path class="sk-f0" d="M172 252L292 252Q304 252 304 264L304 404Q304 416 292 416L172 416Q160 416 160 404L160 264Q160 252 172 252Z"/><path class="sk-l0" d="M170.4 252.4 C194.4 252.6, 218.3 251.3, 290.4 250.5 M173.1 252.5 C215 252.9, 258.5 253.2, 292.1 252.9 M292 252 C299.7 249.9, 302.1 254.5, 303.9 264.3 M293 250.3 C301.5 253.6, 302.4 255.9, 304.1 263.5 M302.6 262.9 C305.8 294.9, 304.7 321, 305 405.8 M304.4 263.7 C304.1 318.9, 305 375.6, 304 403.9 M304 404 C305.1 413.1, 299 415.7, 291.9 415 M303.9 405.6 C306.4 411.7, 299 417.8, 291.4 416.9 M289.9 415.4 C269.7 416.3, 245 414.6, 174.1 417.8 M291.4 416.9 C245.8 416.1, 199.8 416.4, 172.2 417.1 M172 416 C162.2 416, 161.7 412.7, 159.7 401.9 M171.9 415 C163.7 415.3, 158.2 411.1, 161.2 401.8 M158.3 404.3 C160 357.1, 158.4 304.5, 159.8 265.9 M160 404.8 C160.8 366.9, 160.4 327.5, 160.4 264.5 M160 264 C160.5 254.5, 166 253.1, 173.3 251.4 M160.7 262.9 C160.1 253.6, 163.1 254, 172.9 251.2 M172 252 C172 252, 172 252, 172 252 M172 252 C172 252, 172 252, 172 252"/><path class="sk-f3" d="M410 252L530 252Q542 252 542 264L542 404Q542 416 530 416L410 416Q398 416 398 404L398 264Q398 252 410 252Z"/><path class="sk-l3 sk-hatch" d="M401.2 254.7 C401.2 254.7, 401.2 254.7, 401.2 254.7 M401.2 254.7 C401.2 254.7, 401.2 254.7, 401.2 254.7 M401.1 267.5 C405.4 264.1, 407.8 260.3, 414.5 256.9 M401.7 269.4 C404.4 263.9, 408.9 258.3, 413.2 255.7 M402.2 280.6 C406.7 276.9, 413.3 269.5, 426.8 254.9 M400.8 283 C408.9 272.4, 418.9 262.4, 424.4 254.2 M399.2 294.5 C412.5 281.9, 425.4 271.7, 436.5 255.5 M401.1 294.8 C410.3 284.7, 419.3 273, 436.6 254 M400.2 309.6 C420.8 286.9, 439.5 267.4, 448.4 254.2 M400.4 309.3 C418.8 292.2, 435.4 271.2, 447.9 255.1 M400.7 323.8 C416.7 305.9, 430 293.2, 460.9 253.5 M400.8 323.1 C418.3 303.9, 436.1 284.5, 460.2 255.8 M402.5 334.9 C429.5 307.8, 457.3 276.5, 470.9 256.4 M401.1 336.3 C421.3 311.7, 443.4 287.1, 473.6 255.4 M402.5 352.9 C421.5 329.2, 439 305.5, 482.3 255.3 M400.3 350.2 C422.5 325.5, 445.5 299.7, 484.2 254.6 M399.7 364.5 C431.7 323.5, 465.5 287.4, 496.4 257.3 M401.7 365.5 C428.9 334.6, 454.5 301.4, 496.7 255.7 M400 379.7 C442.2 336, 478.1 292.2, 507.5 255.5 M401.4 378.7 C431.6 343.4, 461.6 309.5, 508.1 255.4 M399.4 392.4 C442.6 342.8, 486.3 291.1, 520 254 M400.4 392.2 C431.2 356.7, 461.4 321.8, 519.8 253.9 M402.1 405.2 C436.3 366.4, 472.4 321.4, 533.9 253.1 M401 405.9 C437.7 361.9, 476.9 316.6, 531.6 255.2 M404.4 415.9 C446.8 365.5, 487.8 317.1, 540.2 257.5 M404.3 416.3 C434.3 385.5, 461.6 352.3, 541.6 257.5 M417.1 414.7 C445.8 386.6, 470.3 352.2, 543 272.7 M416.2 415.8 C451.2 373.5, 489.2 330.6, 542.1 270.1 M429.2 417.2 C473.4 367.1, 517.9 314.3, 543.1 287.4 M428.3 415.3 C454.1 384.7, 480.1 353.6, 541.4 285.1 M442 415.3 C476.4 376, 514.1 331.7, 540.1 297.7 M439.6 416.2 C462.5 390.1, 485.9 363.5, 542 299.1 M451.2 416.2 C478.5 390.7, 501.6 358.9, 543.2 311 M452.6 416.3 C477.9 385.9, 503.2 355, 543.1 311.6 M465.2 413.4 C485.4 386.5, 511.2 361.6, 542.8 328.5 M465.1 414.7 C481.9 396.5, 498.2 379, 540.6 327.5 M474.1 415.4 C494.7 393.2, 515.7 369.6, 543.4 339.8 M475.3 415 C488.6 400, 502.9 383.6, 541.3 339.3 M487.4 414.1 C498.7 399.7, 510.6 386.4, 543 351.7 M487.1 415.5 C505.8 393.6, 523.9 372.9, 542.2 354 M500.6 416.9 C509.7 402.2, 521.9 387.6, 543.6 369.5 M500.8 416.7 C511.2 402.4, 523.6 387.8, 542 367.3 M510.6 415.2 C518.6 408.2, 522.9 401, 541.1 379.7 M511.8 415.8 C519.8 406, 526.8 397.8, 542.2 380.5 M524.5 417.6 C529.5 409.3, 533.8 403.6, 543.1 395.2 M524.4 416.6 C529.5 408.2, 534.5 403.2, 541.2 394.8 M534.3 416.7 C537.5 414.6, 538.3 413.8, 541.4 407.7 M534.8 415.7 C536.8 414, 538.1 413.3, 542 409"/><path class="sk-l3" d="M410.3 250.1 C436.1 250.1, 459.5 251.3, 531 251.4 M409.6 250.9 C435.1 251.1, 459 252.4, 531.1 252.3 M530 252 C538.7 253.3, 540.6 257, 542.7 262.3 M529.3 249.8 C537.3 252, 542 258, 543 262 M541.2 264.1 C544.6 300.6, 545 338.3, 544.1 405.8 M542.2 264 C540.9 305.4, 542.1 348.5, 541.4 404.2 M542 404 C542.7 409.8, 536.1 415.7, 530.2 414.4 M541.6 405.7 C544.1 409.9, 536.3 415.9, 528.7 415.5 M529.2 417.2 C500.5 414.9, 468.8 415.9, 412.1 414.4 M530.4 416.8 C500 418, 468.1 416.5, 410.5 415.1 M410 416 C401.3 416.6, 399.7 413.8, 399.7 405.2 M412.2 415.1 C402.6 413.7, 398.1 410.7, 397 402.1 M398.7 402.3 C400.7 364.2, 401.4 329.7, 398.6 262.5 M397.3 403.9 C397.2 362.6, 396.6 323.8, 397.6 264 M398 264 C399.3 255.6, 401.6 250.1, 410.4 250.9 M399.6 265.9 C397.8 256.3, 402.7 254.3, 407.7 251.7 M410 252 C410 252, 410 252, 410 252 M410 252 C410 252, 410 252, 410 252"/><text class="sk-t" x="232" y="351" font-size="22" text-anchor="middle">55%</text><text class="sk-t" x="232" y="395" font-size="22" text-anchor="middle">16.5%</text><text class="sk-t sk-b" x="470" y="351" font-size="22" text-anchor="middle">98%</text><text class="sk-t sk-b" x="470" y="395" font-size="22" text-anchor="middle">39.0%</text><path class="sk-l3 sk-thick" d="M311.1 335.4 C327.2 336.4, 341.9 334.3, 387.9 336 M312 334.3 C329.5 333.6, 348.2 334.2, 389.3 334.1"/><path class="sk-l3" d="M389.2 334.1 C388.3 335.5, 385.7 336.6, 378.6 340.8 M390.1 333.8 C386.9 335.2, 384.4 336.9, 378.8 340.6"/><path class="sk-l3" d="M390.3 333.7 C387.3 332.5, 386.2 331.2, 379.1 326.8 M390.3 334.3 C387.3 332.6, 384.3 330.6, 379 327.1"/><path class="sk-l3 sk-thick" d="M556.8 387 C558.8 388.7, 559.3 390.9, 564.7 395.8 M556.5 388 C559.1 390.5, 561 392, 564.1 394.8"/><path class="sk-l3 sk-thick" d="M562.2 396.4 C564.7 394.1, 569.8 389.3, 575.6 378.4 M563.1 394.5 C567.4 390.8, 571 386.1, 575.8 378"/><path class="sk-l3 sk-thick" d="M557.8 344.1 C558.3 346.1, 560.7 347.4, 563.8 352.2 M556.9 344.3 C559.8 346.5, 561.6 348.8, 563.5 351.6"/><path class="sk-l3 sk-thick" d="M564.1 350.2 C568.3 348.2, 568.5 345.8, 578.3 335.2 M563.9 351.1 C569.1 345.6, 572.4 338.9, 576.7 335.6"/></svg><figcaption>In short: the two runs on the 200 held-out questions, before and after training. Both models learned the format. Only the Instruct model also got more answers right.</figcaption></figure>

> [!NOTE] Numbers from our first run
> An earlier version of this page reported a shorter run made with the bugs listed in the notes above. They were the extra padding token in the mask, the loose format and number rules, and the wrong clip count and KL average. The evaluation also had a repetition penalty of 1.1. Even the score of the untrained model changed, because the evaluation itself changed. Those numbers are not comparable with the ones here, and this page no longer uses them.

Here are four held-out questions, before and after. The text is cut at 500 characters:

```text
== held-out question 0, gold answer 18
Q: Janet’s ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the rem...
  before [accuracy 1, format 1, 128 tokens] "<think> First, we need to calculate the total number of eggs laid by the ducks per day. Janet's ducks lay 16 eggs per day. She eats 3 eggs for breakfast every morning, and she bakes muffins for her friends every day, which means she eats 3 + 4 = 7 eggs for her friends. So, the total number of eggs laid per day is 16 - 7 = 9 eggs. </think> <answer> Janet makes $2 per fresh duck egg, so she makes 9 x $2 = $18 every day at the farmers' market. </answer>"
  after  [accuracy 0, format 1, 183 tokens] "<think> First, we need to calculate the total number of eggs laid by Janet's ducks per day. Since Janet's ducks lay 16 eggs per day, and she eats 3 eggs for breakfast every morning, she will eat 3 eggs every day. She also bakes 4 muffins every day, which means she will bake 4 eggs every day. So, the total number of eggs laid by her ducks every day is 3 + 4 = 7 eggs. \n\nNext, we need to calculate how much money Janet makes every day from selling the eggs. Since she sells the eggs at $2 per fresh d"
== held-out question 1, gold answer 3
Q: A robe takes 2 bolts of blue fiber and half that much white fiber.  How many bolts in total does it take?
  before [accuracy 1, format 1, 83 tokens] '<think> To find the total number of bolts needed, we need to add the number of blue and white bolts together. We know that the number of blue bolts is 2 and the number of white bolts is half of that, which is 2/2 = 1. So, the total number of bolts needed is 2 + 1 = 3. </think> <answer> 3 </answer>'
  after  [accuracy 1, format 1, 76 tokens] '<think> First, we need to identify the amount of blue and white fibers that each robe takes. According to the question, a robe takes 2 bolts of blue fiber and half that much white fiber. So, each robe takes 2 blue fibers and 2/2 = 1 white fiber. </think> <answer> 2 + 1 = 3 </answer>'
== held-out question 2, gold answer 70000
Q: Josh decides to try flipping a house.  He buys a house for $80,000 and then puts in $50,000 in repairs.  This increased the value of the house by 150%...
  before [accuracy 0, format 1, 36 tokens] '<think> To calculate the profit, we need to subtract the initial cost from the final value of the house. </think> <answer> $30,000 </answer>'
  after  [accuracy 1, format 1, 234 tokens] '<think> First, we need to calculate the total cost of the house. Josh spent $80,000 on the house and $50,000 on repairs, so the total cost was $80,000 + $50,000 = $130,000. Next, we need to calculate the increase in the value of the house. The increase in value was 150% of the original value, which means the increase was $80,000 * 1.5 = $120,000. The increase in value is $120,000, so the total increase in value is $120,000 + $80,000 = $200,000. The profit is the increase in value minus the cost '
== held-out question 3, gold answer 540
Q: James decides to run 3 sprints 3 times a week.  He runs 60 meters each sprint.  How many total meters does he run a week?
  before [accuracy 0, format 1, 76 tokens] '<think> To calculate the total distance James runs in a week, we need to multiply the number of sprints he runs each week by the distance he runs each sprint. So, 3 sprints * 60 meters per sprint = 180 meters per week. </think> <answer> James runs a total of 180 meters a week. </answer>'
  after  [accuracy 0, format 1, 63 tokens] '<think> First, we need to calculate the total distance James runs each sprint. Since he runs 60 meters each sprint and he runs 3 times a week, he runs 60 * 3 = 180 meters each week. </think> <answer> 180 meters </answer>'
```

Training did not fix every answer, and it broke some. Question 2 went from wrong to right: the trained model now works out the cost, the new value and the profit step by step. The text above is cut before its end, "$200,000 - $130,000 = $70,000". It mixes up two words on the way: 120,000 dollars is the increase, and 200,000 is the new value, not the "total increase".

Question 0 went the other way: right before, wrong after. Question 3 is wrong both times, with the same mistake (it multiplies only two of the three numbers).

A held-out accuracy is a count of such wins and losses. On the 200 questions, the wins were 45 more than the losses (78 right answers against 33). We saved the full text of the first 40 only: there, 9 answers became right and 4 became wrong.

### The KL stayed small

The windows table shows a mean KL between 0.088 and 0.217 in every window. That average hides one spike. The largest KL of a single step was at step 1:

```text
instruct model, largest KL of one step: 1.162 at step 1; median KL 0.112
```

Eq. 2 shows how one step could jump much higher. For one token, the term is $$x - \ln x - 1$$ with $$x = \pi_{ref}/\pi_\theta$$. If the model has made a token very unlikely that the reference still likes, $$x$$ is huge, and the term grows like $$x$$ itself. A token with $$\pi_\theta$$ 100 times smaller than $$\pi_{ref}$$ costs $$100 - \ln 100 - 1 = 94.4$$. A few such tokens are enough to lift the mean of a whole step.

Our first Instruct run had such a step, with a mean KL far above every other step. The fixed runs have one too, at step 1. In the base run it is 24.257, as we saw above. In the Instruct run it is smaller, 1.162, but still 10 times the median and 4 times the next largest step. So such spikes are not only a product of the old padding bug.

In both fixed runs the largest KL came at step 1, which fits the large first step of AdamW. We did not test that with a warm-up, so it stays a likely cause.

### What did not happen: no Figure 3

> [!PAPER] · Figure 3 · page 8
> [![Figure 3 of the paper: the average length per response of DeepSeek-R1-Zero during training rises from a few hundred tokens to about 10,000 tokens over 8,000 steps](/img/papers/deepseek-r1/p8-fig3.png)](/img/papers/deepseek-r1/p8-fig3.png)
>
> **What it says:** "DeepSeek-R1-Zero naturally learns to solve reasoning tasks with more thinking time."
>
> **What it means:**
>
> Over about 8,000 steps, R1-Zero's answers grow from a few hundred tokens to nearly 10,000. Nobody asked for longer answers. The authors read this as the model learning to think longer because it helps. The curve alone cannot prove that, and the loss may add to it. With the same negative advantage and ratios and no clipping, a longer answer gets a smaller penalty for each token.
>
> This is the curve everyone wants to reproduce. [Part 4](r1-zero-longer-answers.md#the-self-evolution-process) reads it in detail.

> [!PAPER] · §2.2.4 · page 8
> [![Section 2.2.4: the computation ranges from generating hundreds to thousands of reasoning tokens, allowing the model to explore and refine its thought processes in greater depth](/img/papers/deepseek-r1/p8-thinking.png)](/img/papers/deepseek-r1/p8-thinking.png)
>
> **What it says:** the thinking "ranges from generating hundreds to thousands of reasoning tokens".
>
> **What it means:**
>
> The longer answers are not padding. They hold checks, second attempts and a change of plan when the first plan fails. That is the behaviour the paper calls self-evolution.
>
> Why would length grow at all? Here is a likely story. The model sometimes solves harder problems by thinking longer. The length limit leaves room for that. And training runs long enough for a slow drift to add up. The paper shows the curve; it does not test which of these conditions are needed.

<figure class="fig"><svg viewBox="0 0 800 300" role="img" aria-label="Mean answer length in tokens of the Instruct model run, trailing 10-step averages: 132 at the start and 156 at step 122."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="580" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0</text><line class="grid" x1="64" y1="140.0" x2="580" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">90</text><line class="grid" x1="64" y1="30.0" x2="580" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">180</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="166.3" y="270.0" text-anchor="middle">25</text><text class="t-tick" x="273.0" y="270.0" text-anchor="middle">50</text><text class="t-tick" x="379.6" y="270.0" text-anchor="middle">75</text><text class="t-tick" x="486.2" y="270.0" text-anchor="middle">100</text><line class="axis" x1="64" y1="250" x2="580" y2="250"/><polyline class="l3" points="64.0,88.4 81.1,68.6 98.1,109.1 115.2,130.7 132.2,161.8 149.3,154.1 166.3,119.4 183.4,98.4 200.5,97.9 217.5,110.8 234.6,106.4 251.6,90.4 268.7,85.4 285.8,79.1 302.8,72.9 319.9,83.2 336.9,100.3 354.0,113.9 371.0,118.3 388.1,118.6 405.2,95.1 422.2,80.0 439.3,74.2 456.3,70.9 473.4,75.5 490.4,80.5 507.5,76.1 524.6,75.9 541.6,81.8 558.7,71.2 575.7,67.5 580.0,59.7"/><g class="mark"><title>mean length (tokens), 1: 132</title><circle class="s3 ring" cx="64.0" cy="88.4" r="5"/></g><g class="mark"><title>mean length (tokens), 5: 148</title><circle class="s3 ring" cx="81.1" cy="68.6" r="5"/></g><g class="mark"><title>mean length (tokens), 9: 115</title><circle class="s3 ring" cx="98.1" cy="109.1" r="5"/></g><g class="mark"><title>mean length (tokens), 13: 98</title><circle class="s3 ring" cx="115.2" cy="130.7" r="5"/></g><g class="mark"><title>mean length (tokens), 17: 72</title><circle class="s3 ring" cx="132.2" cy="161.8" r="5"/></g><g class="mark"><title>mean length (tokens), 21: 78</title><circle class="s3 ring" cx="149.3" cy="154.1" r="5"/></g><g class="mark"><title>mean length (tokens), 25: 107</title><circle class="s3 ring" cx="166.3" cy="119.4" r="5"/></g><g class="mark"><title>mean length (tokens), 29: 124</title><circle class="s3 ring" cx="183.4" cy="98.4" r="5"/></g><g class="mark"><title>mean length (tokens), 33: 124</title><circle class="s3 ring" cx="200.5" cy="97.9" r="5"/></g><g class="mark"><title>mean length (tokens), 37: 114</title><circle class="s3 ring" cx="217.5" cy="110.8" r="5"/></g><g class="mark"><title>mean length (tokens), 41: 117</title><circle class="s3 ring" cx="234.6" cy="106.4" r="5"/></g><g class="mark"><title>mean length (tokens), 45: 131</title><circle class="s3 ring" cx="251.6" cy="90.4" r="5"/></g><g class="mark"><title>mean length (tokens), 49: 135</title><circle class="s3 ring" cx="268.7" cy="85.4" r="5"/></g><g class="mark"><title>mean length (tokens), 53: 140</title><circle class="s3 ring" cx="285.8" cy="79.1" r="5"/></g><g class="mark"><title>mean length (tokens), 57: 145</title><circle class="s3 ring" cx="302.8" cy="72.9" r="5"/></g><g class="mark"><title>mean length (tokens), 61: 136</title><circle class="s3 ring" cx="319.9" cy="83.2" r="5"/></g><g class="mark"><title>mean length (tokens), 65: 122</title><circle class="s3 ring" cx="336.9" cy="100.3" r="5"/></g><g class="mark"><title>mean length (tokens), 69: 111</title><circle class="s3 ring" cx="354.0" cy="113.9" r="5"/></g><g class="mark"><title>mean length (tokens), 73: 108</title><circle class="s3 ring" cx="371.0" cy="118.3" r="5"/></g><g class="mark"><title>mean length (tokens), 77: 108</title><circle class="s3 ring" cx="388.1" cy="118.6" r="5"/></g><g class="mark"><title>mean length (tokens), 81: 127</title><circle class="s3 ring" cx="405.2" cy="95.1" r="5"/></g><g class="mark"><title>mean length (tokens), 85: 139</title><circle class="s3 ring" cx="422.2" cy="80.0" r="5"/></g><g class="mark"><title>mean length (tokens), 89: 144</title><circle class="s3 ring" cx="439.3" cy="74.2" r="5"/></g><g class="mark"><title>mean length (tokens), 93: 147</title><circle class="s3 ring" cx="456.3" cy="70.9" r="5"/></g><g class="mark"><title>mean length (tokens), 97: 143</title><circle class="s3 ring" cx="473.4" cy="75.5" r="5"/></g><g class="mark"><title>mean length (tokens), 101: 139</title><circle class="s3 ring" cx="490.4" cy="80.5" r="5"/></g><g class="mark"><title>mean length (tokens), 105: 142</title><circle class="s3 ring" cx="507.5" cy="76.1" r="5"/></g><g class="mark"><title>mean length (tokens), 109: 142</title><circle class="s3 ring" cx="524.6" cy="75.9" r="5"/></g><g class="mark"><title>mean length (tokens), 113: 138</title><circle class="s3 ring" cx="541.6" cy="81.8" r="5"/></g><g class="mark"><title>mean length (tokens), 117: 146</title><circle class="s3 ring" cx="558.7" cy="71.2" r="5"/></g><g class="mark"><title>mean length (tokens), 121: 149</title><circle class="s3 ring" cx="575.7" cy="67.5" r="5"/></g><g class="mark"><title>mean length (tokens), 122: 156</title><circle class="s3 ring" cx="580.0" cy="59.7" r="5"/></g><line class="grid" x1="586.0" y1="59.7" x2="596.0" y2="59.7"/><rect class="s3" x="600.0" y="54.7" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="63.7" text-anchor="start">mean length (tokens): 156</text><text class="t-tick" x="322.0" y="290.0" text-anchor="middle">training step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">tokens per answer (trailing 10 steps)</text></svg><figcaption>Answer length in the Instruct model run, as trailing 10-step averages again, not the windows of the table. It dips to about 80 tokens around step 15, then climbs back to between about 125 and 150 tokens.</figcaption></figure>

Our answers did get somewhat longer. On the held-out questions the mean went from 115 tokens before training to 160 after. During training, the mean of the first 10-step window of the table was 115. After a dip in steps 11 to 20, it stayed between 138 and 148 from step 81 to step 120.

On the held-out questions, answered greedily, that is a rise of 39%. Figure 3 counts sampled training answers. The fair match is our training windows: 114.7 tokens in the first 10 steps and 147.1 in steps 111 to 120, a rise of 28%. Neither is near the twenty-fold growth of Figure 3. We cannot tell from one run why it happened. Longer answers may simply carry more of the arithmetic written out.

Our setting is far from R1-Zero's in every way the box above lists, so we did not expect a Figure 3. Our limit is 300 new tokens. That is about 3% of the mean length at the end of Figure 3. The last mean in the later version is near 13,650 tokens, and our limit is about 2% of that. So a long answer is cut off and earns nothing.

We ran 122 rollouts with 244 optimiser steps. R1-Zero ran 650 rollouts with 10,400 optimiser steps. And GSM8K problems need only a few arithmetic steps. These are differences, not a tested explanation: we did not run the experiment that would separate them.

We did not see an aha moment either. In the saved answers, the 0.5B model writes simple, linear arithmetic, and the word "Wait" never appears. But we saved only 56 of the 3,904 training answers of this run, and 80 of the 400 held-out ones. So we cannot say that it never happened.

We did reproduce the first part of the story. Rules alone, with no example of good reasoning, taught the model the format in about 15 steps. They also raised its tagged-answer accuracy on new questions.

### What the laptop could and could not do

The run used an Apple laptop with 64 GB of memory, through PyTorch's `mps` device. The policy and the frozen reference each hold one float32 number for each of the 494 million weights, about 2 GB for each model. AdamW keeps two more for each trained weight, $$m$$ and $$v$$, about 4 GB together.

Our first run did not get far. After about 30 steps its steps slowed down sharply, because the process kept growing until the machine started to swap. Every step writes answers of a different length, so the `mps` allocator keeps freed blocks of many sizes and the cache grows.

The fix is two lines in `free_memory`: drop the step's tensors, collect garbage and call `torch.mps.empty_cache()` after every step. The resident size that `psutil` reports does not see `mps` buffers: it stayed near 1.5 GB. So a small script, `r1_part8_memwatch.py`, read the process footprint once a minute. That is the number Activity Monitor shows:

```text
minute   0.0  after step    2  footprint  30.0 GB
minute   1.0  after step    4  footprint  22.0 GB
minute   2.0  after step    5  footprint  27.0 GB
minute  40.1  after step   64  footprint  27.0 GB
minute  77.1  after step  120  footprint  26.0 GB
minute  78.1  after step  121  footprint  29.0 GB
minute  79.1  after step  122  footprint  29.0 GB
```

Over the 80 readings of the fixed run, the footprint stayed between 20 and 34 GB, with no upward trend. It moves from reading to reading because a reading can land anywhere inside a step. The logits of 8 answers, with 151,936 scores at each position, take a lot of memory while they exist. The step time stayed flat too, as the seconds-per-step column of the windows table shows. So the run used its whole 80 minutes for 122 steps instead of stalling.

Generation is the slow part of RL. Each of our rollouts writes 32 answers of up to 300 tokens before the model can learn anything, and then takes 2 optimiser steps. In the later paper, each R1-Zero rollout wrote 8,192 answers of up to 32,768 tokens (65,536 after step 8,200). Then it took 16 optimiser steps.

Compare the most tokens one rollout may write: $$8{,}192 \times 32{,}768$$ against $$32 \times 300$$, almost 28,000 times more. After step 8,200 the limit doubles, and so does this number. That is a ratio of maximum rollout budgets, not of tokens actually written per optimiser step. Our run had 122 rollouts and 244 optimiser steps. The method is the same; the scale is not.

<figure class="fig sketch"><svg viewBox="0 0 600 462" role="img" aria-label="Four pairs of bars, R1-Zero and our run. Rollouts 650 and 122. Optimiser steps 10,400 and 244. Answers in one rollout 8,192 and 32. Token limit for one answer 32,768 before step 8,200 and 300; R1-Zero then allowed 65,536."><path class="sk-f1" d="M155 10L169 10Q174 10 174 15L174 29Q174 34 169 34L155 34Q150 34 150 29L150 15Q150 10 155 10Z"/><path class="sk-l1" d="M153.5 9 C159.2 10.2, 160.7 10, 167.8 9 M154.6 9.9 C159.2 9.9, 165.3 10, 169 9.4 M169 10 C171.4 8.6, 173.7 11.3, 174.5 16.7 M169.7 10.6 C174.8 9.5, 174.5 11.3, 174.7 17.2 M174 16.3 C174.4 20.6, 174.8 23.8, 173.7 30.4 M173.5 15.1 C173.4 19.1, 174.3 22, 174.3 29.6 M174 29 C172.6 32, 171.4 33.9, 167.7 36.2 M175.3 29.6 C172.9 31, 169.8 35, 166.7 31.7 M169.1 33.7 C164.6 34.6, 157.7 33.4, 156.5 34.9 M168.3 34.7 C165.9 33.9, 162 34.2, 155.7 33.9 M155 34 C153.3 35.8, 152 31.8, 148.3 27.6 M156.5 32.3 C152.2 36.1, 149 33.4, 152.3 30.2 M149.7 30.2 C151.5 23.1, 151.2 21.1, 150.3 15.9 M149.6 28.2 C149.6 23.3, 150 18.8, 150.2 15.4 M150 15 C150.7 13.4, 152.2 8.4, 156.3 8 M150.8 16.6 C151.5 11, 152.5 10.8, 156.6 11.7 M155 10 C155 10, 155 10, 155 10 M155 10 C155 10, 155 10, 155 10"/><text class="sk-t sk-b" x="184" y="30" font-size="20" text-anchor="start">R1-Zero</text><path class="sk-f2" d="M345 10L359 10Q364 10 364 15L364 29Q364 34 359 34L345 34Q340 34 340 29L340 15Q340 10 345 10Z"/><path class="sk-l2" d="M345.7 11.3 C347.4 9.4, 351.8 10, 358.7 10.9 M344.9 9.3 C350.6 9.5, 355.1 10.6, 359.3 9.2 M359 10 C364.1 8.1, 364 10.3, 364.9 13.5 M358.8 10.4 C361.1 11.2, 362.8 12.4, 365.1 16.4 M364.2 13.7 C362.9 18.7, 363.8 22.1, 362.6 30.4 M364.2 15.2 C364.1 18.4, 363.6 20.5, 363.3 28.9 M364 29 C364.7 30.4, 360.9 36.1, 357.8 33.7 M365.1 27.5 C365.3 32.6, 362 34.1, 358.9 36 M358 34.3 C353.7 33.8, 347.5 35.1, 346.5 35.2 M359.4 34.7 C355.6 34.5, 350.6 34.2, 345 34 M345 34 C343.8 33.9, 342 30.2, 341.5 27.1 M343.3 32.4 C342.6 35.3, 339.9 33.2, 338.6 27.8 M339 27.9 C340.1 25.5, 340.6 20.3, 340.6 16.3 M340.1 28.7 C340 24.8, 339.5 21.3, 339.9 14.5 M340 15 C341.1 9.5, 343.2 9.1, 343.6 9.9 M341.2 15.9 C341.4 9.8, 340.8 8.4, 345 9.5 M345 10 C345 10, 345 10, 345 10 M345 10 C345 10, 345 10, 345 10"/><text class="sk-t sk-b" x="374" y="30" font-size="20" text-anchor="start">ours</text><text class="sk-t sk-b" x="20" y="72" font-size="20" text-anchor="start">rollouts</text><path class="sk-f1" d="M23 82L457 82Q460 82 460 85L460 101Q460 104 457 104L23 104Q20 104 20 101L20 85Q20 82 23 82Z"/><path class="sk-l1" d="M22.8 82.4 C110.4 81.7, 196.1 82.8, 457.5 81.7 M23.1 82.2 C193.2 82, 363.8 82.4, 457.4 82.4 M457 82 C459.1 84, 460.3 85.1, 461.3 84.7 M456 82.1 C459.2 79.9, 462.1 84.7, 461.6 85.7 M460.5 83.9 C460.6 90.3, 458.7 97.5, 460.6 102.6 M459.2 85.4 C460.4 91.2, 460 97.7, 459.9 100.1 M460 101 C458.3 103.8, 457.2 103.8, 455.9 105.6 M461 101.8 C458.6 104.9, 460.9 103.2, 459.1 105.3 M457.7 104.6 C364.6 105.8, 272.7 106.3, 24.1 102.9 M457 104.5 C322.3 103.4, 187.1 103.8, 22.5 104 M23 104 C19.3 102, 22 103.6, 20.4 103 M22.4 102.4 C22.4 104.5, 20.8 103.7, 20.1 102.5 M21.6 100.7 C18.5 96.1, 20.1 93.8, 21 83.3 M20.7 101.1 C20.4 94.7, 20.7 88.5, 19.6 85.1 M20 85 C21.5 81.4, 19.2 81.8, 23.4 83.8 M21.7 85.2 C21.2 85, 23.5 83.1, 21.4 84.2 M23 82 C23 82, 23 82, 23 82 M23 82 C23 82, 23 82, 23 82"/><text class="sk-t" x="474" y="100" font-size="20" text-anchor="start">650</text><path class="sk-f2" d="M22 110L100.58461538461539 110Q102.58461538461539 110 102.58461538461539 112L102.58461538461539 126Q102.58461538461539 128 100.58461538461539 128L22 128Q20 128 20 126L20 112Q20 110 22 110Z"/><path class="sk-l2" d="M20.4 109.6 C36.4 112.8, 53.9 111.8, 98.5 112.1 M22.6 109.6 C38.1 109.8, 55.4 110.1, 99.7 110.6 M100.6 110 C100.3 111.5, 103.1 111.8, 104.2 112.8 M98.7 109.9 C103.6 109.6, 103 108.4, 104.6 111.9 M103.2 111.5 C101.3 114.7, 103.2 121.2, 102 127.4 M102.6 112.4 C102 116.7, 103.3 121.6, 103.1 126.1 M102.6 126 C102.9 126.5, 104 130, 99.6 127 M103.4 124.7 C103.5 125.8, 100.9 126.2, 99.8 128.7 M100.5 130.1 C80.7 126, 64.1 126.1, 24.2 126.3 M99.9 129 C74.5 128.1, 46.4 128.1, 22.3 128.2 M22 128 C19.5 128.4, 21.9 126.3, 19.2 127.5 M22.6 126.5 C22.5 127.7, 21.8 127.8, 21.5 125.2 M20.7 126.6 C20.7 124.1, 19.8 119, 21.1 110.9 M19.6 126.6 C20.7 122, 20.1 117.5, 19.3 112.7 M20 112 C22 109.6, 19.9 110.5, 24.2 109.3 M22.1 111.5 C21.1 111.5, 21.5 108.7, 23.9 109.9 M22 110 C22 110, 22 110, 22 110 M22 110 C22 110, 22 110, 22 110"/><text class="sk-t" x="116.58461538461539" y="126" font-size="20" text-anchor="start">122</text><text class="sk-t sk-b" x="20" y="162" font-size="20" text-anchor="start">optimiser steps</text><path class="sk-f1" d="M23 172L457 172Q460 172 460 175L460 191Q460 194 457 194L23 194Q20 194 20 191L20 175Q20 172 23 172Z"/><path class="sk-l1" d="M23.8 171.2 C110.1 171.8, 197.7 171.9, 456.6 172.2 M23.5 172.5 C125.4 170.3, 227.4 170.2, 456.8 172.2 M457 172 C460.1 173, 460.8 173.1, 462 177 M458.7 171.7 C457 173.3, 458.6 171.7, 462.5 174.1 M460.9 174.9 C460.4 179.5, 459.6 183.6, 461.5 192.6 M460.8 175.7 C460.1 179.6, 460 184.2, 459.5 190.3 M460 191 C457.9 195, 460.7 193.8, 456.2 194.9 M460.7 192 C458.3 193.1, 460.1 196.4, 458.4 194 M456.2 193.3 C343.3 197.8, 232.5 197.3, 24.1 193.4 M457.5 194.5 C291.3 194.7, 126.4 194.3, 22.7 194.2 M23 194 C20.4 192.5, 21.9 194.7, 18 191.9 M24.7 192.6 C23.2 192.9, 17.7 193.3, 17.8 192.8 M20 192.6 C19.2 184.8, 19.2 179.3, 21.6 174.1 M20.1 190.4 C19.5 188.2, 19.6 184.1, 20.6 174.7 M20 175 C18 172.5, 21.2 173.2, 22.5 173.2 M18.1 173.8 C20.9 172.6, 20.1 173.3, 23.3 169.7 M23 172 C23 172, 23 172, 23 172 M23 172 C23 172, 23 172, 23 172"/><text class="sk-t" x="474" y="190" font-size="20" text-anchor="start">10,400</text><path class="sk-f2" d="M22 200L28.323076923076925 200Q30.323076923076925 200 30.323076923076925 202L30.323076923076925 216Q30.323076923076925 218 28.323076923076925 218L22 218Q20 218 20 216L20 202Q20 200 22 200Z"/><path class="sk-l2" d="M22.1 200.5 C22.6 200, 24.3 200.5, 28.5 199.6 M21.7 200.1 C23.7 200.3, 25.3 200, 28.3 200 M28.3 200 C29.1 200.5, 31.4 199.8, 28.3 200.8 M29.2 199.4 C29.1 198, 32.3 200.4, 28.2 200.3 M31.4 202.3 C29.2 206.8, 29 213.4, 30.5 217.3 M30.2 202.7 C30.7 205.3, 30.7 208.6, 30.4 216.3 M30.3 216 C30.2 217.7, 30.9 220, 27.6 216.4 M30.9 214.9 C31 219, 27.9 219.4, 26.8 217.3 M28.7 217.8 C27 218.3, 25.4 217.7, 22.7 217.8 M28.4 218.3 C26.8 217.9, 25.3 218, 22.2 218.1 M22 218 C20.6 218.9, 21.9 217.4, 21.2 216.4 M20.5 216.6 C18.3 216.1, 18.6 217.4, 19.2 215.5 M19.3 215.2 C21 209.8, 18.7 205, 18.6 201.6 M20.6 215.9 C19.5 212.3, 20.3 206.8, 20.3 202.4 M20 202 C18.4 200.7, 21.9 201.9, 23.3 198.7 M18.6 200 C20.8 199.1, 23.1 198.9, 20.7 200.4 M22 200 C22 200, 22 200, 22 200 M22 200 C22 200, 22 200, 22 200"/><text class="sk-t" x="44.323076923076925" y="216" font-size="20" text-anchor="start">244</text><text class="sk-t sk-b" x="20" y="252" font-size="20" text-anchor="start">answers in one rollout</text><path class="sk-f1" d="M23 262L457 262Q460 262 460 265L460 281Q460 284 457 284L23 284Q20 284 20 281L20 265Q20 262 23 262Z"/><path class="sk-l1" d="M22.5 262.3 C109.7 259.7, 197.1 261, 457.9 262.6 M22.8 261.7 C143.3 263.5, 263.4 262.7, 457.3 261.9 M457 262 C461.1 262, 461.4 261.1, 458.4 265 M457 261.2 C459.9 261.7, 460.2 263.8, 458.3 262.6 M461.4 265.8 C460.5 268.3, 460.9 272.5, 458.9 282.5 M460.7 264.2 C459.4 271.1, 459.6 277.2, 460.8 280.5 M460 281 C461.9 281.7, 459.8 283.8, 456.4 284.3 M460.5 282.2 C457.9 281.3, 459.4 284.5, 457.7 282.6 M456.8 284.2 C324.3 281.6, 190.1 282.5, 24.1 283.9 M456.8 284.5 C348.3 285, 240.6 284.7, 22.8 284.3 M23 284 C21.4 283, 21.8 281.5, 20 280.9 M22.6 282.7 C19 286.4, 19.5 282.9, 20.7 283.2 M18.3 281 C19.5 276.6, 21.4 271.2, 18.6 264.9 M19.5 281.4 C19.9 276.7, 19.8 273.3, 20 264.4 M20 265 C18.8 263.6, 18.9 260.2, 21.6 262.6 M19 266.7 C20.7 265.3, 21.8 263.6, 25.2 260.2 M23 262 C23 262, 23 262, 23 262 M23 262 C23 262, 23 262, 23 262"/><text class="sk-t" x="474" y="280" font-size="20" text-anchor="start">8,192</text><path class="sk-f2" d="M22 290L22 290Q24 290 24 292L24 306Q24 308 22 308L22 308Q20 308 20 306L20 292Q20 290 22 290Z"/><path class="sk-l2" d="M22 290 C22 290, 22 290, 22 290 M22 290 C22 290, 22 290, 22 290 M22 290 C23.8 289.5, 25.7 292.2, 22.8 293.2 M21.1 289 C25.6 291.5, 22.5 292.5, 22.8 293.9 M25.5 293.1 C23 296.1, 23.9 296.8, 25 307.3 M23.7 291.4 C23.8 296.6, 24 301.1, 23.8 306.5 M24 306 C23.5 308.9, 23.6 310, 21.5 310.2 M24.3 305.1 C24.3 307.2, 20.9 307.6, 19.9 305.9 M22 308 C22 308, 22 308, 22 308 M22 308 C22 308, 22 308, 22 308 M22 308 C21.6 309.5, 21.8 308.5, 18.9 305.4 M22.8 306.8 C19.1 309.6, 20.5 307, 22.1 305.8 M20.9 306.8 C21.6 301.4, 21 299.8, 19.1 292.3 M20.1 305.2 C20.2 300.9, 19.4 296.1, 19.7 292 M20 292 C19.2 291.9, 19.6 289, 22.4 288.1 M19.4 293 C20.5 291.8, 19.7 289.2, 22.6 290.9 M22 290 C22 290, 22 290, 22 290 M22 290 C22 290, 22 290, 22 290"/><text class="sk-t" x="38" y="306" font-size="20" text-anchor="start">32</text><text class="sk-t sk-b" x="20" y="342" font-size="20" text-anchor="start">token limit before step 8,200</text><path class="sk-f1" d="M23 352L457 352Q460 352 460 355L460 371Q460 374 457 374L23 374Q20 374 20 371L20 355Q20 352 23 352Z"/><path class="sk-l1" d="M23.5 351.1 C109.4 355.6, 196.4 353.7, 457.1 353.1 M23.2 352 C162.3 350.7, 300.6 350.4, 456.6 351.6 M457 352 C457.7 351, 461.9 353.5, 459.2 353 M455.3 350.7 C457.7 350.1, 461.8 350.8, 459.2 356.1 M458.4 356.7 C460.7 360.7, 458.7 364.9, 459.9 372.5 M460.5 354.4 C460.5 359.4, 460.9 363.7, 460.4 370.8 M460 371 C461.5 372.9, 458.9 373.7, 456.7 373.7 M460.2 372.4 C457.6 374.5, 458.7 372.6, 457.1 376.2 M457.5 375.1 C303 371.2, 149.9 371.3, 24.1 374.4 M457.3 374.5 C318.5 375.2, 179.9 375.2, 22.9 374.4 M23 374 C22.5 373.5, 21.8 372.6, 22.1 369.9 M25 372.9 C19.9 374.8, 21.4 372.5, 18.4 373.5 M20.3 369.4 C20.2 368.4, 20.5 363.1, 19.3 355.7 M20.6 370.6 C20.7 367, 20.5 362.5, 19.3 355.7 M20 355 C19.6 354.7, 20.9 351.7, 25.1 352 M19.8 355.3 C20.4 353, 23.5 353.8, 22 350.7 M23 352 C23 352, 23 352, 23 352 M23 352 C23 352, 23 352, 23 352"/><text class="sk-t" x="474" y="370" font-size="20" text-anchor="start">32,768</text><path class="sk-f2" d="M22 380L22.0283203125 380Q24.0283203125 380 24.0283203125 382L24.0283203125 396Q24.0283203125 398 22.0283203125 398L22 398Q20 398 20 396L20 382Q20 380 22 380Z"/><path class="sk-l2" d="M22 380 C22 380, 22 380, 22 380 M22 380 C22 380, 22 380, 22 380 M22 380 C24.8 378.4, 21.8 380.2, 23.6 381.1 M23.9 378.5 C23.5 379.9, 24.1 379.5, 23.7 382.3 M22.9 380.8 C23.2 385.1, 25 389, 22.8 397.3 M23.6 381.6 C23.2 385.2, 23.7 388.1, 23.4 396.6 M24 396 C23.1 395.6, 22.8 399.9, 21.8 399.5 M24.1 395.3 C24 395.4, 25.3 395.7, 24.3 399.5 M22 398 C22 398, 22 398, 22 398 M22 398 C22 398, 22 398, 22 398 M22 398 C22.7 400, 21.8 395.3, 20.9 394.4 M20.7 396.9 C20 398.1, 22.3 396.6, 19.8 396.2 M19.5 395.4 C18.8 390.2, 19.9 385.8, 19.6 383 M19.5 396.1 C19.4 391.2, 20 385.4, 20.6 381.7 M20 382 C20 378.6, 21.6 380.4, 21.5 381.9 M20.3 381.6 C20.2 379.4, 21.4 379.4, 24.5 381.4 M22 380 C22 380, 22 380, 22 380 M22 380 C22 380, 22 380, 22 380"/><text class="sk-t" x="38.0283203125" y="396" font-size="20" text-anchor="start">300</text><text class="sk-t sk-cq" x="20" y="440" font-size="20" text-anchor="start">R1-Zero then allowed 65,536 tokens for each answer</text></svg><figcaption>In short: our run next to R1-Zero's, with the bars of each pair drawn to scale. The number of rollouts is the closest pair. In optimiser steps, answers for each rollout and the token limit, our bar is a thin line. The bar for 32 is drawn a little too wide, or you would not see it. The token limit of R1-Zero is the one before step 8,200; after that it was 65,536.</figcaption></figure>

## Method 2: the same recipe with TRL

TRL's `GRPOTrainer` does every step of our loop: sampling, rewards, advantages, the loss and the optimiser. We give it the same template and the same two rules. The learning rate, $$\varepsilon$$, $$\beta$$ and G are the same too. We run it for 4 steps only, to show the route. It is a demonstration, not a copy of our run. Each TRL step here uses 2 questions, not 4, and takes one optimiser step, not two.

```python
def accuracy(completions, gold, **kw):               # TRL passes the dataset columns (here: gold) as keyword arguments
    return [accuracy_reward(full_completion(c), g) for c, g in zip(completions, gold)]   # put the prefilled tag back


def fmt(completions, **kw):
    return [format_reward(full_completion(c)) for c in completions]


with common.heavy('part8'):
    from datasets import Dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    name = 'Qwen/Qwen2.5-0.5B-Instruct'
    train, _ = load_gsm8k()
    ds = Dataset.from_list([dict(prompt=make_prompt(q['question']), gold=q['gold']) for q in train[:64]])
    args = GRPOConfig(
        output_dir=tempfile.mkdtemp(), max_steps=4, learning_rate=3e-6, lr_scheduler_type='constant', loss_type='grpo', beta=0.04, epsilon=0.2,
        use_bias_correction_kl=False,                           # the KL of R1's Eq. 2, as in our package
        num_generations=8, per_device_train_batch_size=16,      # 16 completions per step = 2 questions x G = 8
        max_completion_length=300, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0,
        generation_kwargs=dict(stop_strings=['</answer>']),      # stop where our sampler stops
        logging_steps=1, report_to='none',
        bf16=False, save_strategy='no', seed=0)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32)
    tok = AutoTokenizer.from_pretrained(name)
    model.generate = functools.partial(model.generate, tokenizer=tok)   # generate() needs the tokenizer for a stop string
    trainer = GRPOTrainer(model=model, reward_funcs=[accuracy, fmt], args=args, train_dataset=ds,
                          processing_class=tok)
    t = common.timer()
    trainer.train()
```

TRL passes the extra columns of the dataset, here `gold`, to every reward function as keyword arguments. The reward functions put the prefilled `<think>` back in front, as `sample_group` does.

Three settings matter. `lr_scheduler_type='constant'` keeps the learning rate fixed, as in our loop. `use_bias_correction_kl=False` gives the KL of Eq. 2, as the loss check on the page before showed. And generation must stop at `</answer>`, as ours does. TRL passes `generation_kwargs` to `transformers`, but a stop string also needs the tokenizer, which TRL does not pass. So we bind the tokenizer to `model.generate` with `functools.partial`.

Without the stop string, TRL would keep sampling after `</answer>`. Those extra tokens would enter its loss, its KL and its lengths. The rewards would read them too: more text after the tag fails the format check, and a second answer could replace the first.

Our loop also sets AdamW's $$\beta_2$$ to 0.99, and this script leaves it at the default, 0.999. Add `adam_beta2=0.99` to match it.

With the stop string, one small difference in the tokens is left. After a stop on `</answer>`, TRL's mask keeps the first padding token. For Qwen, padding is the end-of-text token, and TRL reads it as a sampled end. Our `completion_lengths` leaves it out. So TRL's `completions/mean_length` counts one token more for each answer that stopped on `</answer>` and has padding after it. The longest answer of a batch has no padding, so it gains none.

TRL logs the same quantities as our loop:

```text
step 1: reward 0.8125  rewards/accuracy/mean 0.0625  rewards/fmt/mean 0.75  completions/mean_length 109.7  kl -8.389e-09  clip_ratio/region_mean 0  frac_reward_zero_std 0
step 2: reward 0.6875  rewards/accuracy/mean 0.0625  rewards/fmt/mean 0.625  completions/mean_length 175.8  kl 0.01768  clip_ratio/region_mean 0  frac_reward_zero_std 0
step 3: reward 1  rewards/accuracy/mean 0.0625  rewards/fmt/mean 0.9375  completions/mean_length 138.1  kl 0.05312  clip_ratio/region_mean 0  frac_reward_zero_std 0
step 4: reward 1.438  rewards/accuracy/mean 0.5  rewards/fmt/mean 0.9375  completions/mean_length 142.3  kl 0.05238  clip_ratio/region_mean 0  frac_reward_zero_std 0
4 steps in 96 s on mps
```

Four steps of 2 questions prove nothing about learning, and we do not read the rewards as a trend. The KL at step 1 is a tiny negative number, though Eq. 2 is never negative. That is rounding: the two models are still equal there, and the computer subtracts numbers that are almost the same.

One more column is worth a look. `clip_ratio/region_mean` is 0 at every step. Here TRL takes one optimiser step per batch of answers, so the ratio is exactly 1, as Step 4 of the page before predicts.

The library is the right tool for real work: it adds vLLM for fast sampling, many GPUs and many loss variants. Our package is the right tool to see what happens inside. The check on the page before shows that, on the same tensors, they compute the same loss.

## Run it yourself

The code needs Python 3.11 or newer (we used 3.12), `torch`, `transformers` and `datasets`, plus `psutil` for the log and `trl` for the checks. The training script also calls `math-verify` in its evaluation. Our versions are `torch` 2.14.1, `transformers` 5.18.0, `trl` 1.18.2 and `math-verify` 0.9.0. The TRL check calls an internal method, so another TRL version can break it. We ran it on a Mac with 64 GB of memory.

The script chooses `mps` or the processor; for an NVIDIA card, change its `dev` line to `'cuda'`. We have not tested that.

Each script writes its results into the folder `results/` and replaces the files of our runs there. Copy that folder first if you want to keep ours. The Instruct training script also replaces the model and the tokenizer in `~/.cache/minir1/part8-instruct`. Copy that folder too if you want to keep an earlier model.

```bash
git clone https://github.com/ishwar6/ishwar-books
cd ishwar-books/code/papers/deepseek-r1
python r1_part8_probe.py              # the plain template: do the models earn any reward before training?
python r1_part8_probe.py prefill      # the same with the prefilled <think>
python r1_part8_maths.py              # every function against its equation, and the slopes against small moves
python r1_part8_check.py              # the equations on small numbers, and our loss against TRL
python r1_part8_ratio.py              # which tokens make the loss of that check so large
python r1_part8_train.py Qwen/Qwen2.5-0.5B-Instruct 400 80   # before eval, 80 minutes of GRPO, after eval
python r1_part8_train.py Qwen/Qwen2.5-0.5B 400 20            # the base model, 20 minutes
pgrep -f r1_part8_train.py                   # optional, in a second terminal: the process number of the training
python r1_part8_memwatch.py 12345 instruct   # put that number in place of 12345: memory once a minute
python r1_part8_trl.py                # Method 2: 4 steps of TRL's GRPOTrainer
python r1_part8_stats.py              # the 10-step windows of the logs
```

Some good next experiments:

- Give the format reward a weight of 0.5, so a right answer counts more than a tidy one. Does the base model learn more?
- Raise the limit to 1,000 tokens and train on harder questions, such as MATH, to give length a reason to grow.
- Set `minibatches` to 1 and check that the share of clipped tokens drops to 0, as Step 4 predicts.
- Start with a small learning rate and raise it over the first 10 steps. Does the KL at step 1 stay small?

> [!TAKEAWAYS] Key takeaways
> - The loop is short: sample a group for each question, score it, compare inside the group, then take two optimiser steps on mini-batches.
> - The first step of AdamW moves most weights by about a full learning rate, almost whatever the size of the gradient. Gradient clipping hardly changes that. In both runs the largest KL came at step 1.
> - In 35 steps, the 0.5B base model improved its format: 35.5% to 98.5% on held-out questions. But its accuracy fell from 10% to 4%, as its answers shrank to short, tidy guesses.
> - In 122 steps and 80 minutes on a laptop, the 0.5B Instruct model went from 16.5% to 39.0% on 200 held-out GSM8K questions. Its well-formed answers went from 55% to 98%. The gap is at least 4.6 standard errors, but this is one run with one seed, and part of it can be format.
> - Answers grew by 28% in training and 39% on held-out questions, not twenty-fold, and the saved answers show no aha moment. With a 300-token limit, 122 steps and easy problems, this run cannot tell us what Figure 3 needs.

This is the last page of the series. The [interactive demo](/papers/deepseek-r1/demo) plays through this run step by step.

Next: go back to [the big idea](part-1-the-big-idea.md) with the code in mind, or read how [the later DeepSeek models](/writings/deepseek-distilling-r1-its-cost-and-what-came-after/#after-r1-thinking-modes-bigger-rl-and-distillation-again) changed the recipe.

## The paper and the code

[The paper, version 1 (January 2025)](https://arxiv.org/abs/2501.12948v1) · [the later version](https://arxiv.org/abs/2501.12948v2) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our scripts and the minir1 package](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)


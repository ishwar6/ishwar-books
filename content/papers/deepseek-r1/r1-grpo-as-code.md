---
title: "GRPO as Code: Each Equation, Its Line, Its Test"
description: "The advantage, the ratio, the clip, the KL term and the masked mean as lines of Python, each tested against its equation, and the loss against TRL."
part: 8.2
covers: "§2.2.1, Equations 1 to 3"
date: 2026-11-21
tags: [deepseek, grpo, reinforcement-learning, from-scratch, pytorch, trl]
---

A group of eight answers now has eight rewards, and every token has a log-probability. This page turns them into one number that training can lower. That number is the GRPO loss.

[The page before](part-8-train-a-reasoner-from-scratch.md) wrote the prompt, the rewards and the sampler. [Part 2](part-2-grpo.md) explains why GRPO has this form. Here each equation gets its line of code, a sum by hand and a test. The next page runs the training.

## From rewards to a loss {§2.2.1}

### Step 3: the group advantage (Eq. 3)

<figure class="fig"><svg viewBox="0 0 700 280" role="img" aria-label="The minir1 package as a loop. template.py turns a question into the Table 1 prompt; sample_group in grpo.py samples G answers; rewards.py scores them; the update part of grpo.py turns rewards into advantages and a loss; train.py repeats this; eval.py measures held-out questions. Highlighted: grpo_update."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="20.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="120.0" y="60.0" text-anchor="middle">template.py</text><text class="t-tick" x="120.0" y="82.0" text-anchor="middle">Table 1: the prompt</text><text class="t-tick" x="120.0" y="100.0" text-anchor="middle">question → text</text><rect class="box" x="250.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="350.0" y="60.0" text-anchor="middle">grpo.py: sample_group</text><text class="t-tick" x="350.0" y="82.0" text-anchor="middle">G answers per question</text><text class="t-tick" x="350.0" y="100.0" text-anchor="middle">from π_old</text><rect class="box" x="480.0" y="30.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="580.0" y="60.0" text-anchor="middle">rewards.py</text><text class="t-tick" x="580.0" y="82.0" text-anchor="middle">accuracy + format</text><text class="t-tick" x="580.0" y="100.0" text-anchor="middle">rules, no network</text><rect class="box-on" x="480.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="580.0" y="200.0" text-anchor="middle">grpo.py: Eq. 3, 1, 2</text><text class="t-tick" x="580.0" y="222.0" text-anchor="middle">advantages, clipped ratio,</text><text class="t-tick" x="580.0" y="240.0" text-anchor="middle">KL to π_ref → loss</text><text class="t-note" x="580.0" y="162.0" text-anchor="middle">you are here</text><rect class="box" x="250.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="350.0" y="200.0" text-anchor="middle">train.py</text><text class="t-tick" x="350.0" y="222.0" text-anchor="middle">the loop, the optimiser,</text><text class="t-tick" x="350.0" y="240.0" text-anchor="middle">one log line per step</text><rect class="box" x="20.0" y="170.0" width="200.0" height="90.0" rx="10"/><text class="t-title" x="120.0" y="200.0" text-anchor="middle">eval.py</text><text class="t-tick" x="120.0" y="222.0" text-anchor="middle">200 held-out questions</text><text class="t-tick" x="120.0" y="240.0" text-anchor="middle">before and after</text><line class="edge" x1="220.0" y1="75.0" x2="248.0" y2="75.0" marker-end="url(#ah)"/><line class="edge" x1="450.0" y1="75.0" x2="478.0" y2="75.0" marker-end="url(#ah)"/><line class="edge" x1="580.0" y1="120.0" x2="580.0" y2="168.0" marker-end="url(#ah)"/><line class="edge" x1="480.0" y1="215.0" x2="452.0" y2="215.0" marker-end="url(#ah)"/><line class="path" x1="350.0" y1="170.0" x2="350.0" y2="122.0" marker-end="url(#ah-on)"/><line class="edge" x1="250.0" y1="215.0" x2="222.0" y2="215.0" marker-end="url(#ah)"/><text class="t-tick" x="358.0" y="150.0" text-anchor="start">next step</text></svg><figcaption>You are here: the update half of grpo.py, from rewards to a loss.</figcaption></figure>

> [!PAPER] · §2.2.1 · page 5
> [![Equation 3 of the paper: the advantage A_i is the reward r_i minus the mean of the group's rewards, divided by the standard deviation of the group's rewards](/img/papers/deepseek-r1/p8-eq3.png)](/img/papers/deepseek-r1/p8-eq3.png)
>
> **What it says:** $$A_i$$ is "the advantage, computed using a group of rewards": $$A_i = \frac{r_i - \text{mean}(\{r_1, \ldots, r_G\})}{\text{std}(\{r_1, \ldots, r_G\})}$$.
>
> **What it means:**
>
> Subtract the group average, and answers above average get a positive number while answers below get a negative one. Divide by the spread, and the numbers have the same size whether the rewards differ by 0.1 or by 2.
>
> If all G answers get the same reward, the spread is 0, and the equation as printed gives 0 divided by 0. Our code adds a tiny number below the line, so every advantage is 0. Then the group gives no reward signal, right or wrong: nothing pushes its answers up or down. Only the KL term of the loss still acts on it.

$$
A_i = \frac{r_i - \text{mean}(r_1, \ldots, r_G)}{\text{std}(r_1, \ldots, r_G)}
$$

This is Equation 3 of the paper, and [DeepSeekMath](https://arxiv.org/abs/2402.03300) gives the same rule in words in §4.1.2. Read it left to right. The advantage of answer $$i$$ is its reward $$r_i$$, minus the mean reward of its group. That difference is divided by the standard deviation of the group's rewards, the typical distance from the mean.

Both parts are design choices. Subtracting a baseline is an old idea of reinforcement learning: a good one keeps the average direction of the push and makes it less noisy. [Part 2](r1-the-group-baseline-and-the-code.md#equation-3-the-group-is-the-baseline) gives the reason.

The group mean contains the answer itself. So subtracting it gives $$(G-1)/G$$ times what the mean of the other answers would give, which is 0.875 for 8 answers. For the plain policy gradient of whole answers, the average direction stays the same. The loss of this page also divides by the length of each answer, and then that promise no longer holds exactly.

The division by the standard deviation is a further change: it also decides how much each question counts. The division makes the push independent of the unit of the reward.

The paper does not say which standard deviation. We use the sample one, which divides by $$G-1$$, as TRL does:

$$
\text{std}(r_1, \ldots, r_G) = \sqrt{\frac{1}{G-1}\sum_{i=1}^{G}\big(r_i - \text{mean}\big)^2}
$$

With $$G$$ in place of $$G-1$$, every advantage would grow by the same factor, $$\sqrt{G/(G-1)}$$. For $$G = 8$$ that is 1.069. Our code also adds $$10^{-4}$$ below the line, so a group of equal rewards does not divide by zero. This is not in the paper. It changes an advantage of 1.3056 into 1.3054.

```python
def group_advantages(rewards, G):
    """Eq. 3: A_i = (r_i - mean(r_1..r_G)) / std(r_1..r_G), each answer against its own group."""
    r = rewards.view(-1, G)                                                             # (questions, G)
    mean, std = r.mean(1, keepdim=True), r.std(1, keepdim=True)                         # std with n - 1, as TRL
    return ((r - mean) / (std + 1e-4)).view(-1)                                         # (B,): 0 when all equal
```

A worked example with $$G = 4$$. The rewards are 2 (right and well formed), 0, 1 (well formed, wrong) and 0. The mean is 0.75.

The deviations are 1.25, -0.75, 0.25 and -0.75. Their squares add up to 2.75, and $$\sqrt{2.75/3} = 0.957$$. So the advantages are $$1.25/0.957 = 1.31$$, then -0.78, 0.26 and -0.78. Our function and Python's `statistics` module agree:

```text
Eq. 3, rewards of one group: [2.0, 0.0, 1.0, 0.0]
  mean 0.75  std (n - 1) 0.9574
  advantages (ours)      : [1.3054, -0.7833, 0.2611, -0.7833]
  advantages (statistics): [1.3054, -0.7833, 0.2611, -0.7833]
  all four the same reward: [0.0, 0.0, 0.0, 0.0]
```

We also gave the function 1,000 random groups of 8. Its largest difference from the equation, with the $$10^{-4}$$, was 0.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A number line of rewards from 0 to 2. Two answers sit at 0, one at 1 and one at 2. The group mean is 0.75. Answers right of the mean get a positive advantage, answers left of it a negative one."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">one group of 4 answers, by reward</text><path class="sk-l0 sk-thick" d="M39.1 199.4 C144.8 201.7, 248.1 201.5, 559.3 199.4 M39.8 199.9 C221.3 202.6, 403.7 202.6, 560 199.7"/><path class="sk-l0" d="M70.8 192.7 C69.5 193.9, 71.6 198.4, 69.7 210.1 M69.8 190.1 C70.3 197.2, 69.5 205.3, 70.4 208"/><text class="sk-t" x="70" y="236" font-size="21" text-anchor="middle">0</text><path class="sk-l0" d="M299.7 191.7 C301.2 193.1, 299.1 198.6, 300.8 208.5 M300.2 191.4 C299.9 197.4, 300.8 205.3, 300.8 209.8"/><text class="sk-t" x="300" y="236" font-size="21" text-anchor="middle">1</text><path class="sk-l0" d="M528.6 190.6 C529 196.2, 530.6 198.9, 528.1 210.9 M530.5 190.6 C529.6 194, 530 198.1, 529.2 209.5"/><text class="sk-t" x="530" y="236" font-size="21" text-anchor="middle">2</text><text class="sk-t sk-cq" x="300" y="264" font-size="19.5" text-anchor="middle">reward</text><circle class="sk-fbad" cx="53" cy="174" r="15"/><path class="sk-lbad" d="M48.7 160 C51.2 158.5, 54.4 158.4, 57 159.2 C59.6 160.1, 62.5 162.1, 64.3 165.1 C66.1 168.1, 68 173.6, 67.9 177.1 C67.7 180.7, 65.7 184.3, 63.5 186.6 C61.3 188.9, 57.6 190.9, 54.5 190.8 C51.5 190.6, 47.5 188, 45 186 C42.5 183.9, 40 181.4, 39.4 178.3 C38.9 175.2, 39.4 170.4, 41.5 167.2 C43.6 163.9, 49.7 160, 52.1 158.8 C54.4 157.5, 55.7 159.3, 55.6 159.7 M49.4 157.8 C52.2 156.6, 55.7 157, 58.7 158.9 C61.6 160.8, 66 165.8, 67.3 169.2 C68.6 172.7, 67.3 176.6, 66.3 179.6 C65.2 182.6, 63.5 185.4, 61.1 187.3 C58.7 189.1, 54.9 191.5, 52 191 C49.1 190.4, 45.7 186.9, 43.8 184 C41.8 181.1, 40.2 176.9, 40.2 173.8 C40.1 170.6, 41.9 167.9, 43.5 165.3 C45.2 162.8, 49.1 159.7, 50.2 158.7 C51.3 157.8, 50.1 159.4, 50 159.5"/><circle class="sk-fbad" cx="87" cy="174" r="15"/><path class="sk-lbad" d="M92.5 161.8 C95.4 162.7, 98.8 164.5, 100.1 167.2 C101.4 169.9, 101 175, 100.2 177.9 C99.5 180.8, 97.8 183, 95.4 184.7 C93 186.5, 89 188.6, 86 188.5 C83.1 188.4, 80.1 186.3, 77.9 184.1 C75.7 182, 73.2 178.6, 72.8 175.4 C72.4 172.2, 73.7 167.5, 75.4 164.9 C77 162.4, 79.4 160.4, 82.7 160 C85.9 159.6, 92.8 162, 95 162.6 C97.1 163.3, 95.9 164, 95.7 163.9 M83.3 160.6 C86.1 159.4, 90 158.4, 92.6 159.6 C95.3 160.8, 97.6 165.3, 99 167.9 C100.5 170.5, 101.8 172.6, 101.3 175.2 C100.8 177.8, 98.2 181.3, 96 183.5 C93.9 185.7, 91.4 188.4, 88.6 188.4 C85.9 188.5, 82.1 186.1, 79.5 183.9 C76.8 181.7, 73.5 177.8, 72.6 175.3 C71.8 172.7, 72.7 171, 74.4 168.5 C76.1 166.1, 81.5 162, 82.9 160.7 C84.4 159.5, 83.1 160.8, 83 161.2"/><circle class="sk-f3" cx="300" cy="174" r="15"/><path class="sk-l3" d="M302.5 160.6 C305.5 161.1, 309.6 163.1, 311.5 165.1 C313.4 167.1, 314.1 169.6, 313.9 172.5 C313.8 175.4, 312.6 179.9, 310.7 182.4 C308.7 185, 305 187.2, 302.2 187.7 C299.4 188.3, 296.6 187, 293.9 185.7 C291.2 184.3, 287.2 182.6, 285.9 179.8 C284.6 177, 285.2 171.5, 286.3 168.7 C287.4 165.9, 289.6 164.1, 292.6 162.8 C295.5 161.5, 301.9 161.2, 303.9 160.9 C305.9 160.6, 304.8 161.1, 304.7 161.1 M293 162.1 C295.3 160.4, 299.4 158.6, 302.2 159.2 C304.9 159.9, 307.3 163.5, 309.4 166.1 C311.5 168.6, 314.9 171.5, 314.9 174.5 C315 177.5, 312.1 182, 309.7 184.1 C307.4 186.2, 303.5 186.5, 300.9 187.1 C298.4 187.7, 296.6 189, 294.4 187.9 C292.2 186.7, 288.8 183.5, 287.7 180.1 C286.6 176.8, 287.2 170.7, 287.9 167.6 C288.5 164.5, 290.9 162.5, 291.5 161.5 C292.2 160.5, 291.4 161.6, 292 161.6"/><circle class="sk-f3" cx="530" cy="174" r="15"/><path class="sk-l3" d="M527 160.6 C529.6 160.1, 534.2 160, 536.9 161.4 C539.6 162.9, 542.6 166.3, 543.5 169.3 C544.3 172.3, 543.1 176.6, 542.1 179.3 C541.1 182.1, 539.9 184.4, 537.4 185.9 C535 187.4, 530.5 188.7, 527.5 188.4 C524.5 188.1, 521.3 186.5, 519.3 183.9 C517.3 181.3, 515.2 176.1, 515.3 172.9 C515.5 169.7, 517.9 166.6, 520.1 164.5 C522.2 162.4, 526.7 161.3, 528.3 160.4 C529.9 159.6, 529.9 159.4, 529.9 159.4 M534.6 161.9 C536.8 162.7, 539.6 164.3, 541.3 167.1 C542.9 170, 544.7 176, 544.4 178.9 C544.2 181.8, 542 183, 539.7 184.6 C537.3 186.2, 533.8 188.2, 530.4 188.4 C526.9 188.5, 521.2 187.7, 519 185.7 C516.8 183.7, 517.6 179.5, 517.3 176.3 C517.1 173.1, 516 169.4, 517.3 166.4 C518.6 163.5, 522.3 159.8, 525.3 158.8 C528.3 157.8, 533.6 160.2, 535.3 160.4 C537.1 160.7, 535.9 159.9, 535.7 160.3"/><path class="sk-l4 sk-dash sk-thick" d="M243.4 74.3 C240.8 104.8, 241.3 128.3, 242.6 214.1 M242.8 76 C244.2 119.8, 242.8 162.7, 241.7 211.2"/><text class="sk-t sk-c4 sk-b" x="242.5" y="64" font-size="20" text-anchor="middle">mean 0.75</text><text class="sk-t sk-cbad sk-b" x="70" y="118" font-size="21" text-anchor="middle">-0.78</text><text class="sk-t sk-cq" x="70" y="144" font-size="19.5" text-anchor="middle">each</text><text class="sk-t sk-c3 sk-b" x="300" y="144" font-size="21" text-anchor="middle">+0.26</text><text class="sk-t sk-c3 sk-b" x="530" y="144" font-size="21" text-anchor="middle">+1.31</text><path class="sk-lbad sk-thick" d="M230.2 301.6 C197.4 301.2, 163.4 298.7, 61.4 300.3 M231.2 299.2 C172.3 299.8, 114.4 300.8, 59.7 298.9"/><path class="sk-lbad" d="M59.4 300.2 C61.7 298.6, 63.9 296.8, 70.6 292.8 M60.4 300.2 C63.8 297.6, 67.9 295.2, 71.2 293.6"/><path class="sk-lbad" d="M60.6 299.7 C62.3 300.9, 64.4 302.2, 71 307.1 M59.7 299.9 C64.7 302.4, 68.8 304.9, 71.4 306.9"/><path class="sk-l3 sk-thick" d="M254.7 298.6 C314.8 298.9, 373.1 299.7, 548.8 299.6 M254.2 299.2 C315.2 299, 374.9 299.9, 548.8 300.2"/><path class="sk-l3" d="M547.7 300.5 C545.6 301.8, 543.1 302.4, 536.1 307.4 M548 300.1 C545.4 301.2, 543.2 303, 536.6 306.7"/><path class="sk-l3" d="M547.2 300.1 C546.2 298.8, 543.6 297.2, 536.6 293.4 M548.1 299.8 C545 297.9, 542.4 296.3, 536.8 293.2"/><text class="sk-t sk-cbad sk-b" x="150" y="332" font-size="20" text-anchor="middle">reward pushes down</text><text class="sk-t sk-c3 sk-b" x="396" y="332" font-size="20" text-anchor="middle">reward pushes up</text><text class="sk-t" x="300" y="380" font-size="19.5" text-anchor="middle">advantage = distance from the mean, divided by the spread</text></svg><figcaption>In short: the four rewards of one group on a line. The group mean, 0.75, is the zero point. An answer to the right of it gets a positive advantage, and an answer to the left gets a negative one.</figcaption></figure>

**One answer ahead of its group.** Say one answer gets 1 point and the other $$G-1$$ get 0. The mean is $$1/G$$. The best answer lies $$(G-1)/G$$ above it, and each other one lies $$1/G$$ below it. The squares add up to $$\frac{(G-1)^2}{G^2} + \frac{G-1}{G^2} = \frac{G-1}{G}$$. Divide by $$G-1$$ and take the root: the standard deviation is $$1/\sqrt{G}$$.

Divide the distances by it:

$$
A_{\text{best}} = \frac{(G-1)/G}{1/\sqrt{G}} = \frac{G-1}{\sqrt{G}}, \qquad A_{\text{other}} = -\frac{1}{\sqrt{G}}
$$

For our $$G = 8$$ that is $$+2.475$$ against $$-0.354$$: the advantage of the best answer is seven times as large as that of each other one. The $$10^{-4}$$ of our code makes them 2.474 and -0.353.

With two rules, a right answer is not always alone at the top. In a bad shape, it ties with a tidy wrong one.

How hard each token is pushed also depends on the length of its answer, as shown below. For R1-Zero's 16 answers it would be $$+3.75$$ against $$-0.25$$. This is why a larger group helps on hard questions. It is more likely to hold a success, and that success then stands out more.

The last line of the output is the case of equal rewards: four zero advantages. Such a group gives no reward signal. But the KL term of the next steps still pulls each token toward the reference model. With $$A = 0$$, $$\pi_\theta = 0.6$$, $$\pi_{ref} = 0.5$$ and $$\beta = 0.04$$, our loss still has a gradient:

```text
A = 0, pi_theta 0.6, pi_ref 0.5, beta 0.04: gradient of the loss on log pi_theta = 0.006667
```

That is $$\beta(1 - \pi_{ref}/\pi_\theta) = 0.04 \times (1 - 0.5/0.6)$$: a small pull back toward the reference. The section on slopes below derives this formula.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![DeepSeekMath, section 4.1.2: outcome supervision sets the advantages of all tokens in the output as the normalized reward](/img/papers/deepseek-r1/p8-math-outcome.png)](/img/papers/deepseek-r1/p8-math-outcome.png)
>
> **What it says:** outcome supervision "sets the advantages $$\hat{A}_{i,t}$$ of all tokens in the output as the normalized reward".
>
> **What it means:**
>
> The reward comes once, at the end of an answer. GRPO does not try to say which token earned it. Every token of answer $$i$$ gets the same advantage $$A_i$$.
>
> That is crude. But a token that appears in good and bad answers alike is pushed both ways, and those pushes partly cancel.

### Step 4: the clipped ratio (Eq. 1)

> [!PAPER] · §2.2.1 · page 5
> [![Equation 1 of the paper, the GRPO objective: the mean over the G outputs of the minimum of the probability ratio times the advantage and the clipped ratio times the advantage, minus beta times the KL divergence to the reference policy](/img/papers/deepseek-r1/p8-eq1.png)](/img/papers/deepseek-r1/p8-eq1.png)
>
> **What it says:** maximise, on average over questions and sampled groups, $$\frac{1}{G}\sum_{i=1}^{G}\left(\min\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)} A_i, \text{clip}\left(\frac{\pi_\theta(o_i \mid q)}{\pi_{\theta_{old}}(o_i \mid q)}, 1-\varepsilon, 1+\varepsilon\right) A_i\right) - \beta \mathbb{D}_{KL}(\pi_\theta \| \pi_{ref})\right)$$.
>
> **What it means:**
>
> The ratio compares the model now with the model that wrote the answers. A ratio of 1.3 means the answer has become 30% more likely since it was sampled. Multiplying by the advantage makes good answers more likely and bad ones less likely.
>
> The clip works like a speed limit on the incentive. Once the ratio has moved more than $$\varepsilon$$ in the right direction, the min picks the clipped value. That value is flat, so its gradient is zero, and this token stops pulling the model further.
>
> It is not a hard bound on how much the model can change. Other tokens, the KL term and the optimiser's momentum still move the weights, and a moved weight changes the probability of a clipped token too. The clip removes one reason to move far; it does not forbid it.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1 · page 13
> [![DeepSeekMath's Equation 3: the same GRPO objective written per token, with a mean over the tokens of each output, 1 over the length of o_i times the sum over t](/img/papers/deepseek-r1/p8-math-eq3.png)](/img/papers/deepseek-r1/p8-math-eq3.png)
>
> **What it says:** the GRPO objective, per token: $$\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\min\left[\frac{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})}\hat{A}_{i,t}, \ldots\right]$$.
>
> **What it means:**
>
> The R1 paper writes the ratio for a whole answer. The paper GRPO comes from writes it for each token, then averages over the $$|o_i|$$ tokens of the answer. Our package follows this per-token form, and so does TRL.
>
> The two forms are not equal. The ratio of a whole answer is the product of its token ratios. Take two tokens with ratio 1.1, advantage 1, $$\varepsilon = 0.2$$ and no KL term. The whole answer gives $$\min(1.21, 1.2) = 1.2$$, and the mean over tokens gives 1.1.
>
> The per-token form is also safer with numbers. Small changes of 300 tokens multiply up, so the ratio of a whole answer can be huge or tiny. The ratio of one token usually stays closer to 1. Not always: the check against TRL below meets three exceptions.

**The ratio.** Its symbol here is $$\rho$$ (rho), and it belongs to token $$t$$ of answer $$i$$:

$$
\rho_{i,t} = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})} = e^{\,\log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t}) - \log \pi_{\theta_{old}}(o_{i,t} \mid q, o_{i,\lt t})}
$$

The top is the probability under the weights we train now. The bottom is the probability under the weights that wrote the answer. The second form holds because $$e$$ undoes the logarithm, and a difference of logs is the log of a quotient. The code uses it: `torch.exp(logps - old_logps)`.

By hand: the old model gave a token 0.5 and the current one gives it 0.6. The ratio is $$0.6 / 0.5 = 1.2$$. From the logs, $$-0.511 - (-0.693) = 0.182$$, and $$e^{0.182} = 1.2$$.

Why a quotient, and not a difference? Because the samples come from the old model, and we want an average for the current one. Multiply each sample by the ratio, and the old probability cancels:

$$
\sum_{o} \pi_{old}(o)\, \frac{\pi_\theta(o)}{\pi_{old}(o)}\, f(o) = \sum_{o} \pi_\theta(o)\, f(o)
$$

$$f(o)$$ is any number that belongs to token $$o$$, such as a reward. The left side is an average over tokens of the old model, and the right side is one over tokens of the current model. This is called importance sampling, a standard tool that PPO also uses.

Try it with two tokens. The old model gives 0.5 and 0.5, the current one 0.6 and 0.4, and only the first token is worth a point. The plain average over old samples is 0.5. With the ratio it is $$0.5 \times 1.2 \times 1 = 0.6$$, the right value for the current model. For whole answers the per-token form is only an approximation, because the tokens before were also written by the old model.

**The loss.** Here is the per-token form of Equation 1, with a minus sign in front:

$$
L = -\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\left[\min\left(\rho_{i,t}A_i,\ \text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)A_i\right) - \beta\, D_{i,t}\right]
$$

This is the loss our code minimises. $$G$$ is the number of answers in a group, and $$|o_i|$$ is the number of tokens in answer $$i$$. $$A_i$$ is the advantage of Step 3. $$\varepsilon$$ sets the width of the clip, and $$\beta$$ is the weight of the KL term. $$D_{i,t}$$ is the KL term of Step 5, for the same token. The minus sign turns "maximise the objective" into "minimise the loss", which is what an optimiser does.

It is Equation 3 of DeepSeekMath in our notation. The average over questions, $$\mathbb{E}$$ in the paper, becomes a mean over the answers of the batch.

**The clip.** The clip and the min come from [PPO](https://arxiv.org/abs/1707.06347), Equation 7. $$\text{clip}(\rho, 1-\varepsilon, 1+\varepsilon)$$ keeps a ratio inside the interval: below it, the result is $$1-\varepsilon$$, and above it, $$1+\varepsilon$$. The min then takes the lower of the two products. So the clip can remove credit for a move, but it cannot add any.

Version 1 of the paper gives no value for $$\varepsilon$$. We use 0.2, the usual value of PPO and the default of TRL. The later version reports a much larger one, 10, but for the first RL stage of DeepSeek-R1, not for R1-Zero. [Part 2](r1-the-group-baseline-and-the-code.md#the-settings-v1-does-not-give) discusses it. Four tokens show what the min and the clip do, with $$\varepsilon = 0.2$$:

```text
Eq. 1 term, A = +1, ratio 1.5: min(+1.50, +1.20) = +1.20
Eq. 1 term, A = +1, ratio 0.7: min(+0.70, +0.80) = +0.70
Eq. 1 term, A = -1, ratio 0.5: min(-0.50, -0.80) = -0.80
Eq. 1 term, A = -1, ratio 1.3: min(-1.30, -1.20) = -1.30
```

With a positive advantage, a ratio of 1.5 is cut to 1.2: the token has already gained enough, so this batch stops pushing it. A ratio of 0.7 is kept: the token lost ground, and it may climb back. With a negative advantage the mirror holds. A ratio of 0.5 counts as 0.8, flat, so the push down stops. A ratio of 1.3 keeps its full value: the bad token became more likely, and the loss keeps pushing it down.

So a token counts as clipped only in two cases: ratio below $$1 - \varepsilon$$ with a negative advantage, or above $$1 + \varepsilon$$ with a positive one. Only then does the min pick the flat branch. Our loss counts clipped tokens this way, the same way as TRL's `clip_ratio/region_mean`:

```text
  clipped? A = +1, ratio 1.5: yes
  clipped? A = +1, ratio 0.7: no
  clipped? A = -1, ratio 0.5: yes
  clipped? A = -1, ratio 1.3: no
```

The ratios 0.7 and 1.3 lie outside the interval, but they are not clipped. Our first version counted every ratio outside the interval, so it reported these two as clipped too.

> [!DEFINITION] Old policy and mini-batch
> The old policy $$\pi_{\theta_{old}}$$ is the model at the moment it wrote the answers. A mini-batch is a slice of those answers used for one optimiser step. When one set of answers is split into several mini-batches, the model changes after the first step. The later steps then see a ratio different from 1.

The ratio is not 1 only when the model changed since sampling. With one optimiser step per batch of answers, it is 1 and the clip never acts. The later version of the paper splits each batch into 16 mini-batches. We split ours into 2, so the second half of each step meets a real ratio.

### Step 5: the KL leash (Eq. 2)

> [!PAPER] · §2.2.1 · page 5
> [![Equation 2 of the paper: the KL divergence term equals pi_ref over pi_theta, minus the log of pi_ref over pi_theta, minus 1](/img/papers/deepseek-r1/p8-eq2.png)](/img/papers/deepseek-r1/p8-eq2.png)
>
> **What it says:** $$\mathbb{D}_{KL}(\pi_\theta \| \pi_{ref}) = \frac{\pi_{ref}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - \log\frac{\pi_{ref}(o_i \mid q)}{\pi_\theta(o_i \mid q)} - 1$$.
>
> **What it means:**
>
> The reference model is a fixed copy. In our run it is the model from before training; R1-Zero replaced its copy every 400 steps. This term grows when the model drifts away from it, and the loss pays $$\beta$$ times that amount. It is a leash: the model can move, but every step away costs a little.
>
> The form $$x - \ln x - 1$$ is never negative and is 0 only at $$x = 1$$. It estimates the KL divergence from samples alone, without a sum over the whole vocabulary. [Part 2](r1-the-grpo-objective.md#equation-2-a-kl-that-is-never-negative) shows why the estimate is right on average, when the tokens are sampled from the current model $$\pi_\theta$$.
>
> In our loop that condition holds only for the first mini-batch of a step. After the first optimiser step, the model has changed, but the tokens were sampled by the old model. The KL we log for later mini-batches is then an estimate on old-policy samples, with no correction. It is close when the model moves little, but it is not exact. TRL computes the same thing, unless its `use_bias_correction_kl` setting is on. That setting multiplies each token's KL term by the ratio, which corrects the average, as shown below.

For one token, in the notation of our loss:

$$
D_{i,t} = x_{i,t} - \log x_{i,t} - 1, \qquad x_{i,t} = \frac{\pi_{ref}(o_{i,t} \mid q, o_{i,\lt t})}{\pi_\theta(o_{i,t} \mid q, o_{i,\lt t})}
$$

$$x_{i,t}$$ is the reference's probability of the token divided by the current model's. The form comes from [a 2020 note by John Schulman](http://joschu.net/blog/kl-approx.html), which DeepSeekMath cites for its Equation 4. It is never negative because the curve $$\log x$$ lies below the straight line $$x - 1$$ and touches it only at $$x = 1$$.

The code never divides. `log_r = ref_logps - logps` is $$\log x$$, and `torch.exp(log_r) - log_r - 1` is $$D$$. Four tokens:

```text
Eq. 2, pi_ref 0.5, pi_theta 0.5: 1.0000 - ln 1.0000 - 1 = 0.00000
Eq. 2, pi_ref 0.5, pi_theta 0.6: 0.8333 - ln 0.8333 - 1 = 0.01565
Eq. 2, pi_ref 0.5, pi_theta 0.4: 1.2500 - ln 1.2500 - 1 = 0.02686
Eq. 2, pi_ref 0.5, pi_theta 0.9: 0.5556 - ln 0.5556 - 1 = 0.14334
```

When the two models agree, the cost is 0. Moving a probability from 0.5 to 0.6 costs 0.016. Moving it from 0.5 to 0.9 costs 0.143, nine times more for four times the move. Small drifts are cheap and big ones are expensive.

**When the samples are old.** One token's value is not the KL. The average over many sampled tokens is, if the current model wrote them. Test it with two tokens. The reference and the old model give 0.5 and 0.5, and the current model gives 0.6 and 0.4. The table has both values: 0.01565 for the first token and 0.02686 for the second.

- The exact KL adds up probability times log-ratio over all tokens, here two: $$0.6 \log\frac{0.6}{0.5} + 0.4 \log\frac{0.4}{0.5} = 0.109393 - 0.089257 = 0.020136$$.
- Samples of the current model average to $$0.6 \times 0.01565 + 0.4 \times 0.02686 \approx 0.02014$$. That is the same.
- Samples of the old model average to $$0.5 \times 0.01565 + 0.5 \times 0.02686 \approx 0.02126$$. That is about 6% too high.

The repair is the ratio again, exactly as in Step 4. This is Equation 7 of the [DeepSeek-V3.2 paper](https://arxiv.org/abs/2512.02556):

$$
D_{i,t}^{\text{V3.2}} = \rho_{i,t}\,\big(x_{i,t} - \log x_{i,t} - 1\big)
$$

In the example the two ratios are 1.2 and 0.8. The old samples now average to $$0.5 \times 1.2 \times 0.01565 + 0.5 \times 0.8 \times 0.02686 \approx 0.02014$$. The R1 paper does not have this factor, so our package does not have it either.

### The whole loss, in one function

```python
def grpo_loss(logps, old_logps, ref_logps, advantages, mask, eps=0.2, beta=0.04):
    """Eq. 1 with Eq. 2, per token, as a loss to minimise (the paper maximises J, so the sign flips)."""
    ratio = torch.exp(logps - old_logps)                         # pi_theta / pi_theta_old, (B, T)
    clipped = torch.clamp(ratio, 1 - eps, 1 + eps)               # clip(ratio, 1 - eps, 1 + eps)
    A = advantages.unsqueeze(1)                                  # (B, 1): one advantage for every token of answer i
    surrogate = torch.min(ratio * A, clipped * A)                # the pessimistic one of the two
    log_r = ref_logps - logps                                    # log(pi_ref / pi_theta)
    kl = torch.exp(log_r) - log_r - 1                            # Eq. 2, always >= 0
    per_token = -(surrogate - beta * kl)                         # (B, T)
    m = mask.float()
    per_answer = (per_token * m).sum(1) / m.sum(1).clamp(min=1)  # 1/|o_i| sum over the tokens of answer i
    loss = per_answer.mean()                                     # 1/B sum over the answers in this call
    with torch.no_grad():   # sums and a token count, so the loop can take one token-weighted mean over a whole step
        # A token is clipped when the min of Eq. 1 picks the flat branch: ratio < 1 - eps with A < 0, or
        # ratio > 1 + eps with A > 0 (TRL's clip_ratio/region_mean counts the same tokens).
        is_clipped = ((ratio < 1 - eps) & (A < 0)) | ((ratio > 1 + eps) & (A > 0))
        stats = dict(kl_sum=(kl * m).sum().item(), clipped_sum=(is_clipped.float() * m).sum().item(),
                     tokens=m.sum().item())
    return loss, stats
```

Each line is one piece of the equations. $$B$$ is the number of answers in the batch, and $$T$$ is the length of the longest one:

| Line of code | In the equations | Shape |
|---|---|---|
| `ratio = torch.exp(logps - old_logps)` | $$\rho_{i,t}$$ | $$B \times T$$ |
| `clipped = torch.clamp(...)` | $$\text{clip}(\rho_{i,t}, 1-\varepsilon, 1+\varepsilon)$$ | $$B \times T$$ |
| `A = advantages.unsqueeze(1)` | $$A_i$$, the same for every $$t$$ | $$B \times 1$$ |
| `surrogate = torch.min(...)` | the min of Eq. 1 | $$B \times T$$ |
| `log_r = ref_logps - logps` | $$\log x_{i,t}$$ | $$B \times T$$ |
| `kl = torch.exp(log_r) - log_r - 1` | $$D_{i,t}$$, Eq. 2 | $$B \times T$$ |
| `per_token = -(surrogate - beta * kl)` | $$\ell_{i,t}$$: the bracket, with the minus sign | $$B \times T$$ |
| `per_answer = ...` | $$\frac{1}{\lvert o_i \rvert}\sum_t$$ | $$B$$ |
| `loss = per_answer.mean()` | $$\frac{1}{B}\sum_i$$; for one group, $$B = G$$ | one number |

### The masked mean

A computer wants a full table, but answers have different lengths. So short rows hold padding, and the mask $$m_{i,t}$$ marks the real tokens with 1 and the padding with 0. Multiply by the mask, and each padding place adds 0 to the sum. Add up the mask itself, and you get the number of real tokens:

$$
\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \ell_{i,t} = \frac{\sum_{t=1}^{T} m_{i,t}\,\ell_{i,t}}{\sum_{t=1}^{T} m_{i,t}}, \qquad L = \frac{1}{B}\sum_{i=1}^{B} \frac{\sum_{t=1}^{T} m_{i,t}\,\ell_{i,t}}{\sum_{t=1}^{T} m_{i,t}}
$$

$$\ell_{i,t}$$ is `per_token`, the loss of one token. The left side is the paper's sum over real tokens, and the right side is what the code computes.

Work through one group with the rewards 2, 0, 1 and 0 of Step 3. The answers have 3, 2, 4 and 1 tokens. We choose the ratios: 1.5, 1.1, 0.9 for answer 1, then 0.7, 1.1, then 1.0, 1.3, 1.1, 0.9, and 1.3 for answer 4. We let the reference be the old policy, so $$x = 1/\rho$$.

For the first token of answer 1, the ratio is 1.5 and the clip cuts it to 1.2. So $$\ell = -(1.2 \times 1.3054 - 0.04 \times 0.0721) \approx -1.5637$$, from unrounded numbers. All of them, from `grpo_loss`:

```text
  answer 1: advantage +1.3054, token losses [-1.5637, -1.4358, -1.1747], mean -1.3914
  answer 2: advantage -0.7833, token losses [0.6295, 0.8618], mean +0.7456
  answer 3: advantage +0.2611, token losses [-0.2611, -0.312, -0.287, -0.2348], mean -0.2737
  answer 4: advantage -0.7833, token losses [1.0195], mean +1.0195
loss, grpo_loss +0.0250
without the mask +0.2221, one mean over all 10 tokens -0.2758
```

The loss is $$(-1.3914 + 0.7456 - 0.2737 + 1.0195)/4 = 0.0250$$. The last line shows two mistakes. Without the mask, the padding places (we filled them with a ratio of 2) change the result to 0.2221. One mean over all 10 tokens gives $$-0.2758$$, because long answers then count more than short ones.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r8_mean"></div><figcaption>A table of 4 answers by 4 places, with one bar for the loss of each token. The mask removes the six padding places. Each row becomes one mean: -1.391, +0.746, -0.274 and +1.020. The mean of the four is the loss, 0.025. One mean over all ten tokens would give -0.276.</figcaption></figure>

The mean over tokens is a choice with a price. In a long answer, each token gets a smaller share of the push. Take two answers with the same negative advantage, the same ratios and no clipping. In the one with 200 tokens, each token gets a tenth of the reward push that it gets in the one with 20. That alone can make answers longer, with no better reasoning ([Liu et al., 2025](https://arxiv.org/abs/2503.20783)). [The maths page on the GRPO objective](/writings/deepseek-the-maths-of-the-grpo-objective/#all-of-it-together) comes back to that.

### The slope: what one training step feels

Training never sees the loss itself. It sees the slope of the loss for every weight. PyTorch finds it with `loss.backward()`, but the formula is short, and it shows who pushes what. Take one token and call its log-probability $$s = \log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t})$$. Four small moves:

1. **The ratio.** $$\rho = e^{\,s - s_{old}}$$, and $$s_{old}$$ is a fixed number. The slope of $$e^s$$ is $$e^s$$, so the slope of $$\rho$$ is $$\rho$$ itself.
2. **The min.** Where it picks the plain product, the slope of $$\rho A_i$$ is $$\rho A_i$$. Where it picks the clipped value, that value is a fixed number, so the slope is 0. Write $$c_{i,t} = 0$$ for a clipped token and $$c_{i,t} = 1$$ for any other.
3. **The KL term.** $$x = e^{\,s_{ref} - s}$$, so the slope of $$x$$ is $$-x$$. And $$-\log x = s - s_{ref}$$ has the slope 1. Together the slope of $$x - \log x - 1$$ is $$1 - x$$.
4. **The means.** Each token carries the factor $$1/(B\,|o_i|)$$, and the loss has a minus sign in front of the min. $$B$$ is the number of answers in the mean. For one group it equals $$G$$. Our training loop keeps groups of $$G = 8$$ but takes the mean over mini-batches of 16 answers, so there $$B = 16$$.

$$
\frac{\partial L}{\partial \log \pi_\theta(o_{i,t} \mid q, o_{i,\lt t})} = \frac{1}{B\,|o_i|}\Big[-c_{i,t}\,\rho_{i,t}\,A_i + \beta\,(1 - x_{i,t})\Big]
$$

We derived this one ourselves; the paper does not print it. It holds away from the corner of the clip. The loss has a corner at $$1 + \varepsilon$$ when the advantage is positive, and at $$1 - \varepsilon$$ when it is negative. Exactly there, PyTorch follows its own convention for the slope.

A training step goes against the slope. So a negative slope is a push up for this token, and a positive one is a push down.

It is a push, not a promise. All tokens share the same weights, so the gradient for the weights $$\theta$$ adds up every push. With $$s_{i,t}$$ for the log-probability of token $$t$$ in answer $$i$$:

$$
\nabla_\theta L = \sum_{i,t} \frac{\partial L}{\partial s_{i,t}}\, \nabla_\theta s_{i,t}
$$

This is the chain rule. Say two answers start with the same word, have the advantages $$+1$$ and $$-1$$, and have 2 and 4 tokens. At ratio 1 and without the KL term, that word gets $$-\frac{1}{2} + \frac{1}{4} = -\frac{1}{4}$$, times $$1/B$$. The two pushes do not cancel, and the shorter answer wins.

By hand, take token 2 of answer 1 above: $$\rho = 1.1$$, $$A_1 = 1.3054$$, $$x = 1/1.1 = 0.909$$, $$B = 4$$ and $$|o_1| = 3$$. The first part is $$-1.1 \times 1.3054 = -1.4359$$. The second is $$0.04 \times 0.0909 = 0.0036$$. The sum is $$-1.4323$$, and a twelfth of it is $$-0.1194$$.

The reward pushes the token up, and the KL term pulls back about 400 times more weakly. Token 1 of the same answer is clipped. Only its KL part is left, $$0.04 \times (1 - 0.667)/12 = +0.0011$$.

<figure class="fig sketch"><svg viewBox="0 0 600 360" role="img" aria-label="A block, one token, on a line. A thick arrow to the right, the reward, 1.4359. A tiny arrow to the left, the KL term, 0.0036. A note: a clipped token loses the big arrow."><text class="sk-t sk-b" x="300" y="32" font-size="23" text-anchor="middle">one token, two forces</text><path class="sk-l0 sk-thick" d="M23.1 177.4 C135.2 179.8, 244.9 179.6, 575.3 177.4 M23.8 177.9 C216.5 180.7, 410.1 180.7, 576 177.7"/><path class="sk-f1" d="M182 104L268 104Q280 104 280 116L280 162Q280 174 268 174L182 174Q170 174 170 162L170 116Q170 104 182 104Z"/><path class="sk-l1" d="M182.9 105.9 C198.6 102.5, 218.1 103.5, 267.6 105.3 M181.8 103 C214.5 102.9, 245.4 104.5, 268.4 102.9 M268 104 C277.8 102.1, 280 106.7, 280.9 114.5 M267.8 104.4 C274.8 105.2, 278.8 108.7, 281.1 117.4 M280.3 114.1 C278.6 127.5, 280 138.5, 278 164 M280.3 116.3 C280.1 126.6, 279.4 135.3, 279 161.9 M280 162 C280.7 168, 274.6 176.1, 266.8 173.7 M281.1 160.5 C281.3 170.3, 275.7 174.1, 267.9 176 M266.6 174.4 C234.8 173.5, 200.3 175.3, 184.2 175.7 M268.6 175 C244.8 174.5, 219.5 174, 182 173.9 M182 174 C176.1 173.9, 172 167.9, 171.5 160.1 M180.3 172.4 C174.9 175.3, 169.9 170.9, 168.6 160.8 M168.6 160.5 C169.9 149.3, 170.7 134.3, 170.8 117.8 M170.2 161.5 C169.9 148.7, 169.2 136.4, 169.9 115.2 M170 116 C171.1 105.8, 175.6 103.1, 180.6 103.9 M171.2 116.9 C171.4 106.1, 173.1 102.4, 182 103.5 M182 104 C182 104, 182 104, 182 104 M182 104 C182 104, 182 104, 182 104"/><text class="sk-t sk-b" x="225" y="146.5" font-size="22" text-anchor="middle">token</text><path class="sk-l3 sk-thick" d="M285.8 126.6 C341.8 125.2, 394.7 126.9, 560.7 125.6 M286.1 126.3 C393.4 125.7, 501.6 126.5, 560.7 126.7"/><path class="sk-l3" d="M559.4 125.9 C557.3 127.9, 555.7 128.9, 548.1 133.5 M560.2 125.9 C557.4 127, 555.2 128.6, 548.5 132.9"/><path class="sk-l3" d="M560.6 125.5 C557.9 125, 556.2 123.7, 548.6 119.4 M560.3 126.4 C557.7 124.9, 555.2 123.2, 548.7 119.4"/><path class="sk-l3 sk-thick" d="M286.2 133.3 C339.2 133.6, 395 134.7, 560.4 130.9 M285.3 132.1 C356.4 132.1, 426.4 131.4, 560 132"/><path class="sk-l3" d="M559.7 132.2 C557.7 133, 555.8 135.3, 549.5 139.1 M559.8 131.8 C556.7 134.1, 553.4 135.4, 549 138.6"/><path class="sk-l3" d="M559.2 131.8 C558.4 130, 554.9 130, 548.4 125.1 M560 132.3 C556.3 130.1, 553.4 128.1, 549.2 125.1"/><path class="sk-l3 sk-thick" d="M286.7 136.7 C340.1 141.9, 395.3 139, 560.1 139.6 M286.2 138 C374.3 136.8, 460.9 136.4, 559.4 137.4"/><path class="sk-l3" d="M559.9 138.6 C558.1 139.6, 555.9 140, 549.4 144.8 M560.2 137.7 C556.2 140.3, 552.5 142.9, 548.7 144.3"/><path class="sk-l3" d="M559.4 138.2 C557.2 136.5, 555 134.7, 548.3 130.8 M560.4 138.2 C555.7 135.4, 551.7 133.1, 548.9 131.6"/><text class="sk-t sk-c3 sk-b" x="424" y="78" font-size="22" text-anchor="middle">reward: 1.4359</text><text class="sk-t" x="424" y="106" font-size="20" text-anchor="middle">more likely</text><path class="sk-l2" d="M165.6 137.3 C159.1 137.1, 153.5 137, 137.7 139.2 M163.3 137.7 C155 137.9, 144.6 137.6, 138.6 138.6"/><path class="sk-l2" d="M138.1 137.3 C141 135.9, 143 135, 149.5 131.1 M137.9 137.6 C140.4 136.4, 142.5 135.5, 149.5 131.4"/><path class="sk-l2" d="M137.7 138.5 C140.1 139.9, 142 140.5, 148.4 145.4 M138 138.1 C140.5 139.3, 143.4 141, 148.9 144.7"/><text class="sk-t sk-c2 sk-b" x="84" y="78" font-size="22" text-anchor="middle">KL: 0.0036</text><text class="sk-t" x="84" y="106" font-size="20" text-anchor="middle">pulls back</text><text class="sk-t sk-cq" x="40" y="208" font-size="19.5" text-anchor="start">the reference</text><path class="sk-f0" d="M72 238L528 238Q540 238 540 250L540 316Q540 328 528 328L72 328Q60 328 60 316L60 250Q60 238 72 238Z"/><path class="sk-l0 sk-dash" d="M71 238.1 C163.9 237.5, 254.6 237.1, 527.7 238.1 M72.2 237.8 C184.9 240.2, 298.4 240.2, 527.9 237.9 M528 238 C537.7 238.3, 539.2 241, 541.5 250.7 M530 239.8 C538.2 236.4, 541.5 241, 542 251.5 M539.9 251.3 C540.6 272.7, 538 293.6, 538.9 317.7 M540 250.4 C540.1 262.8, 539.5 277.1, 538.9 316.4 M540 316 C540.3 323, 537.6 327.6, 528.4 330.2 M539.4 317.9 C541.7 325.1, 533.6 326.1, 526.1 326.1 M528.2 327.3 C392.8 328.6, 258.7 328.3, 73 327.7 M527.6 328.4 C378.6 325.4, 230.5 324.9, 72.3 327.7 M72 328 C64.4 329.1, 61.6 322.5, 59.4 316.2 M72.1 327.3 C65.5 329.2, 62 322.3, 61.8 314.5 M58.7 316.7 C61.8 289, 60.6 265.1, 61.3 249.5 M60.7 314.9 C59 295.5, 60.5 275.9, 60.9 249.5 M60 250 C62.1 242.7, 65.6 237.5, 71.5 236.3 M58 250.4 C59.5 239.9, 66.4 235.5, 71.6 238.1 M72 238 C72 238, 72 238, 72 238 M72 238 C72 238, 72 238, 72 238"/><text class="sk-t sk-b" x="300" y="277" font-size="20" text-anchor="middle">clipped token:</text><text class="sk-t" x="300" y="302.6" font-size="20" text-anchor="middle">the big arrow is gone, the small one stays</text></svg><figcaption>In short: two forces act on one token. The reward pushes with ratio times advantage, here 1.4359. The KL term pulls back toward the reference, here with 0.0036. When the token is clipped, the first force is gone.</figcaption></figure>

Two more links lead to the weights. The slope of a token's log-probability for the logit of token $$v$$ is

$$
\frac{\partial \log \pi_\theta(o_t)}{\partial z_v} = \frac{1}{\tau}\big(y_v - \pi_\theta(v)\big)
$$

where $$y_v$$ is 1 for the token that was written and 0 for all others. It follows from the equation of Step 2. The first term, $$z_{o_t}/\tau$$, has the slope $$1/\tau$$ only for the written token. The slope of the `logsumexp` is $$1/\tau$$ times the softmax share.

So for the scores 2, 1, 0 and -1 with the second token written, the slopes are $$-0.644$$, $$+0.763$$, $$-0.087$$ and $$-0.032$$. They add up to 0. Raising the score of the written token raises its log-probability, and raising any other score lowers it.

These slopes do not yet say which way training pushes. The sign of the loss slope decides that. Take a token that is not clipped. The reward term alone pushes it up when its advantage is positive, and down when it is negative. The KL term can weaken that push, or even reverse it. From the logits to the weights, backpropagation does the rest.

**The test.** A slope says how much the loss changes for a small move. So make small moves and measure. We did that for `grpo_loss` alone, and for the whole path from the weights of a tiny random model to the loss:

```text
grpo_loss, 50 random batches of 8 answers: largest difference from the two plain sums 4.4e-16
its slope for each log-probability: from the formula 2.2e-16, from small moves 1.1e-10
gradient of the loss for all weights: size 1.3637; slopes along 20 random directions differ from small moves by at most 1.8e-05
```

The first two lines compare our function with the equations, written as plain loops. The comparison with the slope formula covers every log-probability. The one with small moves covers three places in each batch. The third moves all 5,488 weights at once, along random directions. Its error is larger because `per_token_logps` works in float32.

### What the log keeps

For the log, the function returns sums, not means: the total KL, the number of clipped tokens and the number of real tokens. The loop adds them over all slices of a step and divides once. Slices hold different numbers of tokens, so an average of slice means would weight them wrongly, and our first version did exactly that:

$$
\text{KL per token} = \frac{\sum_{k} S_k}{\sum_{k} n_k}
$$

$$S_k$$ is the sum of the KL terms in slice $$k$$ (`kl_sum`), and $$n_k$$ is its number of real tokens (`tokens`). Take one slice of 100 tokens with a mean of 0.1 and one of 300 tokens with a mean of 0.3. The sums are 10 and 90, so the true mean is $$100/400 = 0.25$$. The average of the two slice means is 0.20.

This number weights tokens equally, and the loss weights answers equally. So the logged KL is not exactly the KL part of the loss. TRL also takes the mean over tokens inside one call of its loss. Over several calls it then averages those means.

## The loss against TRL

**Method 2, with TRL.** TRL's `GRPOTrainer` has a method, `_compute_loss`, that takes the same tensors: prompt and answer tokens, masks, advantages, old and reference log-probabilities. We built a trainer around the same model and called that method directly, so this is TRL's own code.

The batch is 8 real answers of Qwen2.5-0.5B-Instruct to 2 GSM8K questions. Real rewards of 8 short answers are often all equal, and then every advantage is 0. Fixed rewards turn every term on. The three policies should also differ, so we took two optimiser steps first. The reference is the start, the old policy comes after one step, and the current one after two.

This is a stress test of the formula, not a picture of training. In real training the old policy is always the model that wrote the answers.

```text
== (b) our loss against TRL on one fixed batch
batch: 2 questions x 4 completions, completion tensor (8, 96), 694 real completion tokens
fixed rewards used for the check: [2.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0, 2.0]
advantages: [1.3054, -0.7833, 0.2611, -0.7833, 0.0, 0.0, -1.2246, 1.2246]
epsilon 0.2, beta 0.04, TRL use_bias_correction_kl=False:
  tokens clipped, ours 0.0202, TRL clip_ratio/region_mean 0.0202
  mean KL per token, ours 0.273503, TRL kl 0.273503
  loss, ours: +64.69831085
  loss, TRL 1.18.2 GRPOTrainer._compute_loss: +64.69834900
  |difference|: loss 3.81e-05, per-token log-probs 1.30e-06, gradient of lm_head 1.29e-02
  relative difference of the two losses: 5.9e-07
  our loss on the log-probs TRL computed: +64.69834900, |difference| from TRL 0.00e+00
epsilon 0.02, beta 0.04, TRL use_bias_correction_kl=False:
  tokens clipped, ours 0.1254, TRL clip_ratio/region_mean 0.1254
  mean KL per token, ours 0.273503, TRL kl 0.273503
  loss, ours: +64.70719147
  loss, TRL 1.18.2 GRPOTrainer._compute_loss: +64.70722961
  |difference|: loss 3.81e-05, per-token log-probs 1.30e-06, gradient of lm_head 8.20e-03
  relative difference of the two losses: 5.9e-07
  our loss on the log-probs TRL computed: +64.70722961, |difference| from TRL 0.00e+00
epsilon 0.2, beta 0.04, TRL use_bias_correction_kl=True:
  tokens clipped, ours 0.0202, TRL clip_ratio/region_mean 0.0202
  mean KL per token, ours 0.273503, TRL kl 9.148457
  loss, ours: +64.69831085
  loss, TRL 1.18.2 GRPOTrainer._compute_loss: +65.01915741
  |difference|: loss 3.21e-01, per-token log-probs 1.30e-06, gradient of lm_head 1.50e+02
  relative difference of the two losses: 4.9e-03
  our loss on the log-probs TRL computed: +64.69834900, |difference| from TRL 3.21e-01
```

[![Terminal output of r1_part8_check.py: the equations on small numbers, then our loss against TRL's loss](/img/papers/deepseek-r1/r1_part8_check-run.png)](/img/papers/deepseek-r1/r1_part8_check-run.png)

Read the first two settings, which use the KL of Eq. 2. Our share of clipped tokens equals TRL's `clip_ratio/region_mean`: 0.0202 at $$\varepsilon = 0.2$$ and 0.1254 at $$\varepsilon = 0.02$$. Our mean KL per token equals TRL's `kl`: 0.273503.

The two losses differ by $$3.81 \times 10^{-5}$$ on a loss of about 64.7, a relative difference of $$5.9 \times 10^{-7}$$. Where does that come from? Not from the formula.

TRL computes the log-probabilities itself, through its own path to the output layer, and they differ from ours by at most $$1.3 \times 10^{-6}$$: float32 rounding. The ratio is an exponential of a log-probability difference, and a few ratios here are huge, so a tiny rounding difference becomes a visible one. The last line of each setting settles it. Fed with the log-probabilities TRL computed, our `grpo_loss` gives exactly TRL's loss: the difference is 0.00e+00.

### Why is this loss 64.7?

A loss of 64.7 looks wrong. The advantages are near 1, and a normal ratio is near 1 too. So we made the same batch again and looked at the tokens with the largest ratios:

```text
first AdamW step: 494,032,768 weights, 0.7332 of them moved by 0.9 to 1.1 learning rates, largest move 1.272
the batch of the TRL check: 694 real tokens, loss 64.6983
largest ratios (current policy / old policy):
  answer 7, token 1 ' First': advantage -1.2246, probability at sampling 0.325, after step 1 8.56e-06, after step 2 0.198, ratio 2.311e+04
  answer 4, token 1 ' First': advantage -0.7833, probability at sampling 0.184, after step 1 9e-06, after step 2 0.123, ratio 1.362e+04
  answer 2, token 1 ' First': advantage -0.7833, probability at sampling 0.184, after step 1 9e-06, after step 2 0.123, ratio 1.362e+04
```

Three tokens make 64.63 of the 64.70. All three are the same word, " First", at the start of an answer with a negative advantage. The model wrote it with an ordinary probability, 0.184 or 0.325. The first optimiser step pushed it down to about 0.00001, and the second step brought it back. The old policy of this test is the model between the two steps, so the ratio is 0.198 divided by 0.00000856, about 23,000.

Real training would divide by the probability at sampling: $$0.198 / 0.325 = 0.61$$. That is below 0.8 with a negative advantage, so the token would be clipped. The huge loss comes from our choice of old policy.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="Three moments. When the token was written its probability was 0.325. After step 1 it was about 0.00001. After step 2 it was 0.198. A bracket marks the last two: the ratio is about 23,000."><text class="sk-t sk-b" x="300" y="32" font-size="23" text-anchor="middle">how likely is the word "First"?</text><path class="sk-l0 sk-thick" d="M29.1 285.4 C138.8 287.7, 246.1 287.6, 569.3 285.4 M29.8 285.9 C218.3 288.7, 407.7 288.7, 570 285.7"/><path class="sk-f1" d="M76 78L144 78Q148 78 148 82L148 282Q148 286 144 286L76 286Q72 286 72 282L72 82Q72 78 76 78Z"/><path class="sk-l1" d="M76.9 79.9 C89 76.7, 104.9 77.6, 143.6 79.3 M75.8 77 C101.8 77.1, 126.1 78.6, 144.4 76.9 M144 78 C148.5 76.1, 148 78, 148.9 80.5 M143.8 78.4 C145.5 79.2, 146.8 80, 149.1 83.4 M148.2 80.3 C147.9 130.1, 149.1 177.8, 146.2 283.8 M148.2 82.3 C148.4 126.6, 147.7 169.5, 147.1 281.9 M148 282 C148.7 282.7, 145.3 288.1, 142.8 285.7 M149.1 280.5 C149.3 285, 146.3 286.1, 143.9 288 M142.6 286.4 C117.8 285.6, 90.3 287.4, 78.2 287.7 M144.6 287 C125.8 286.6, 105.4 286.1, 76 285.9 M76 286 C75.5 285.9, 74 282.5, 73.5 280.1 M74.3 284.4 C74.3 287.3, 71.9 285.6, 70.6 280.8 M70.7 280.6 C71 224, 71.7 163.9, 72.7 83.6 M72.2 281.6 C71.3 225.6, 70.7 170.1, 71.9 81.3 M72 82 C73.1 77.2, 74.9 77.1, 74.6 77.9 M73.2 82.9 C73.4 77.5, 72.4 76.4, 76 77.5 M76 78 C76 78, 76 78, 76 78 M76 78 C76 78, 76 78, 76 78"/><path class="sk-f1" d="M456 159.28L524 159.28Q528 159.28 528 163.28L528 282Q528 286 524 286L456 286Q452 286 452 282L452 163.28Q452 159.28 456 159.28Z"/><path class="sk-l1" d="M455.7 160 C470.8 157.8, 482.1 159.9, 524.9 158.8 M456.2 159.7 C482.6 158.6, 510.2 159.6, 524.9 160.1 M524 159.3 C526.8 161.3, 528.3 162.7, 529.3 162.9 M523 159.4 C526.9 157.1, 530.1 162.3, 529.6 163.9 M528.6 161.9 C529.8 206.2, 527.4 251.5, 528.8 284 M527 163.7 C527.2 207.9, 526.7 252.9, 527.9 280.9 M528 282 C526.3 285.5, 524.8 285.8, 522.9 287.6 M529 282.8 C526.6 286.6, 528.5 285.2, 526.1 287.3 M525.5 287.3 C509 285.7, 495 286.6, 458.2 283.8 M524 287 C503.7 285.2, 482.4 286.1, 455.1 286.1 M456 286 C451.6 284, 454 285.3, 452.4 284 M455.4 284.4 C454.7 286.5, 452.8 285.4, 452.1 283.5 M453.9 281.7 C448.9 250.7, 450.9 222.5, 453.2 161.2 M452.9 282.2 C452.5 235.7, 452.9 189.4, 451.5 163.4 M452 163.3 C453.5 159, 451.5 159.1, 456.4 161.1 M453.7 163.5 C453.2 162.6, 455.8 160.4, 454.4 161.5 M456 159.3 C456 159.3, 456 159.3, 456 159.3 M456 159.3 C456 159.3, 456 159.3, 456 159.3"/><path class="sk-lbad sk-thick" d="M260.4 282.6 C275.9 285.8, 292.8 284.7, 335.9 285.1 M262.6 282.6 C277.6 282.7, 294.3 283.1, 337.1 283.6"/><text class="sk-t sk-b" x="110" y="66" font-size="22" text-anchor="middle">0.325</text><text class="sk-t sk-cbad sk-b" x="300" y="268" font-size="21" text-anchor="middle">about 0.00001</text><text class="sk-t sk-b" x="490" y="147.28" font-size="22" text-anchor="middle">0.198</text><text class="sk-t" x="110" y="316" font-size="20" text-anchor="middle">written</text><text class="sk-t" x="300" y="316" font-size="20" text-anchor="middle">after step 1</text><text class="sk-t" x="490" y="316" font-size="20" text-anchor="middle">after step 2</text><path class="sk-l2" d="M301.3 330.8 C300.6 335.9, 301.8 339.3, 299.4 348.3 M300.8 332.8 C300.6 336.6, 300.7 340.1, 299.7 348.2"/><path class="sk-l2 sk-thick" d="M300.3 349.7 C336 349.4, 375.2 350.8, 490.5 346.6 M299.1 348.2 C349 348.4, 397.4 347.5, 490 348"/><path class="sk-l2" d="M489.2 348.5 C490 344, 490.8 342.9, 491.5 333 M489.6 347.5 C490 344.1, 489.4 338.4, 490.4 331.8"/><text class="sk-t sk-c2 sk-b" x="395" y="380" font-size="21" text-anchor="middle">this ratio is about 23,000</text><text class="sk-t sk-cq" x="300" y="416" font-size="19.5" text-anchor="middle">the clip does not limit it, because the advantage is negative</text></svg><figcaption>In short: the probability of the word " First" in answer 7. It was 0.325 when the answer was written, fell to about 0.00001 after one step, and came back to 0.198 after the next. The ratio compares the last two.</figcaption></figure>

Two lessons. The clip is one-sided: it limits the credit for a good move, never the bill for a bad one. And one optimiser step can move a single token very far, even at a learning rate of $$3 \times 10^{-6}$$. The next page shows why the first step of AdamW is such a large one.

### A default that changes the method

The third setting is a surprise worth knowing. TRL 1.18 has a setting, `use_bias_correction_kl`, that is on by default. It multiplies each token's KL term by the ratio: the V3.2 form of Step 5. With it on, TRL's loss is 65.019 and ours is 64.698, and TRL's logged KL is 9.148457 instead of 0.273503. That is not Eq. 2 of the R1 paper, so for R1 we turn it off. A library default can quietly change your method.

Two more defaults matter: `loss_type` is `'dapo'`, a different average, and `beta` is 0, so there is no KL term. For our loss, set `loss_type='grpo'` and a `beta` above 0.

The setting changes training even when every ratio is 1. The ratio is 1 there, but its slope is not 0. By the product rule, the slope of $$\rho\,(x - \log x - 1)$$ at $$\rho = 1$$ is

$$
(x - \log x - 1) + (1 - x) = -\log x
$$

Without the factor the slope is $$1 - x$$. For $$x = 0.5$$ the two are 0.693 and 0.5. Near $$x = 1$$ they almost agree. Each slope is then multiplied by the gradient of the token's log-probability. With $$-\log x$$, the average of these products is the gradient of the true KL, for a fixed text before the token. With $$1 - x$$ it is not.

[The maths page](/writings/deepseek-the-maths-of-the-grpo-objective/#the-kl-term) works an example. Our check also shows the effect on the gradient. With the setting off, the slopes of the output layer (`lm_head`) differ from TRL's by at most 0.013. With it on, the largest difference is 150. We did not compare long training runs.

> [!TAKEAWAYS] Key takeaways
> - GRPO needs no critic. Each answer is compared with its own group: $$A_i = (r_i - \text{mean})/\text{std}$$. With the small number our code adds to the std, a group of equal rewards gives advantages of 0. Only the KL term still acts on it.
> - When one of $$G$$ answers earns more and all the others tie, it gets the advantage $$(G-1)/\sqrt{G}$$, without that small number. That is 2.475 for a group of 8.
> - The ratio is $$e$$ to a difference of log-probabilities. It corrects for samples that an older model wrote.
> - The clip of Eq. 1 only acts when the model has changed since sampling, which is why the answers are split into mini-batches. It removes an incentive; it is not a hard bound on the change.
> - The mask and the two means decide the weights. Each answer counts the same, and each real token counts $$1/|o_i|$$ of its answer.
> - The slope for one token is $$-\rho A + \beta(1-x)$$, divided by $$B\,|o_i|$$, where $$B$$ counts the answers in the mean. A clipped token keeps only the KL part. Small moves of the weights confirm it.
> - On the same log-probabilities, our loss equals TRL 1.18's `GRPOTrainer._compute_loss` exactly. This holds once TRL's default `use_bias_correction_kl=True` (a later DeepSeek-V3.2 change) is turned off.
> - The loss of 64.7 in that check came from three tokens whose probability collapsed after one step and came back after the next. The test used the model in between as its old policy, which training never does.

Next: [the laptop run](r1-the-laptop-run.md) puts this loss in a loop and trains two small models.


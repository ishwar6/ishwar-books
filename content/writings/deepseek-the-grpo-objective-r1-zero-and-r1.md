---
title: "The GRPO Objective: a Ratio, a Clip and a Leash"
description: "The GRPO loss by hand and in code: where the probability ratio comes from, what the clip stops, why the KL estimate is right, and a toy that learns."
date: 2026-11-10
tags: [deepseek, reinforcement-learning, grpo, reasoning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 13
motif: graph
accent: "#7fd4a8"
---

[The page before this one](deepseek-4-r1-and-reasoning-by-rl.md) showed how a score becomes learning. The policy gradient pushes each sampled answer up or down, and GRPO compares each answer with its own group to decide the direction. This page adds the two devices that keep each push small, puts the whole loss into code, and trains a toy with it. The page after this one follows the same method on a real model, R1-Zero.

## The full objective: a clip and a leash

The running example is one question, "What is 7 x 8?", and a group of four sampled answers. Their rewards are 2, 1, 1 and 0: one point for the right boxed answer and one for the right format. GRPO turns these rewards into the advantages +1.414, 0, 0 and −1.414.

The advantage says which answers to make more likely. The objective says how far to move in one update. GRPO uses two safety devices, and both have roots in PPO. A **clip** stops paying for a change in a token's probability once the change is large enough. A **KL penalty** keeps the model near a reference copy of itself.

The maths of this section, from logarithms to the KL divergence, is built from zero on [the maths page](deepseek-10-the-maths-from-zero.md).

> [!DEFINITION] Probability ratio
> For a sampled token: its probability under the model being trained, divided by its probability under the model that sampled it (the "old" policy). A ratio of 1.3 means the update made that token 30% more likely.

> [!DEFINITION] KL divergence
> Kullback-Leibler divergence, a measure of how different two probability distributions are. It is 0 when they are the same and grows as they move apart. Here it measures how far the trained model has drifted from a frozen **reference model**.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 13
> [![Equation 3 of DeepSeekMath, the GRPO objective, with by maximizing the following objective highlighted](/img/deepseek/papers/p4-math-eq.png)](/img/deepseek/papers/p4-math-eq.png)
>
> **What it says:** GRPO samples a group of outputs "from the old policy" and optimizes the policy model "by maximizing the following objective", equation (3). $$\varepsilon$$ and $$\beta$$ are hyper-parameters.
>
> **What it means:**
>
> It looks heavy, but it has only three parts, and you have met two. The fraction inside min is the probability ratio of one token. $$\hat{A}_{i,t}$$ is the group advantage from the pencil example. The new piece is the min with a clip, and the KL term at the end.
>
> The two sums are bookkeeping. The inner sum runs over the tokens of answer $$i$$ and divides by its length $$|o_i|$$, so it is an average per token. The outer sum averages over the $$G$$ answers of the group.

Here is the objective, written out:

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

$$
\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,\lt t})}{\pi_{\theta_{old}}(o_{i,t}\mid q, o_{i,\lt t})}
$$

Read the symbols. $$\theta$$ are the weights being trained, and $$\pi_\theta$$ is the model with those weights. $$q$$ is the question and $$o_i$$ the $$i$$-th answer; $$o_{i,t}$$ is its token number $$t$$, and $$o_{i,\lt t}$$ the tokens before it.

$$\pi_{\theta_{old}}$$ is the model that sampled the group, and $$\pi_{ref}$$ the frozen reference. $$\rho_{i,t}$$ (rho) is the probability ratio. $$\varepsilon$$ (epsilon) sets the clip range, and $$\beta$$ (beta) the strength of the KL penalty. Training changes $$\theta$$ to make $$\mathcal{J}$$ larger.

Two notes on the form. This is the objective for one question and its group; the paper averages it over all questions. It is also the per-token form of DeepSeekMath. The Nature version of R1 writes one ratio for a whole answer, which is the product of the ratios of its tokens, and does not discuss the difference. Its KL estimate is written per answer too. The examples here use the per-token form.

### Where the ratio comes from

The policy gradient has a condition: the answers must come from the model as it is now. But long answers are costly to sample, so one group should serve for more than one update. After the first update, the answers come from a slightly older model.

A known trick repairs this. It is called importance sampling. Multiply and divide each term by the old probability, and an average over the new model becomes an average over the old one:

$$
\mathbb{E}_{o \sim \pi_\theta}\big[f(o)\big] = \sum_{o} \pi_{\theta_{old}}(o)\,\frac{\pi_\theta(o)}{\pi_{\theta_{old}}(o)}\,f(o) = \mathbb{E}_{o \sim \pi_{\theta_{old}}}\big[\rho(o)\,f(o)\big]
$$

$$f(o)$$ is any number that belongs to an answer, for example its reward. The ratio $$\rho(o)$$ counts an answer more if the new model writes it more often. One condition: the old model must be able to write every answer that the new one can. An answer with old probability 0 is never sampled, so no ratio can bring it back.

By hand: the old model wrote "56" with probability 0.25 and "54" with 0.75. The new one gives them 0.4 and 0.6. With rewards 2 and 1, the new model earns $$0.4 \times 2 + 0.6 \times 1 = 1.4$$ on average. From old samples, the ratios are $$0.4 / 0.25 = 1.6$$ and $$0.6 / 0.75 = 0.8$$. The weighted average is $$0.25 \times 1.6 \times 2 + 0.75 \times 0.8 \times 1 = 0.8 + 0.6 = 1.4$$. It is the same number, with no new answers.

<figure class="fig sketch"><svg viewBox="0 0 600 296" role="img" aria-label="A table with two rows. The answer 56 has the old probability 0.25, times the ratio 1.6, which gives the new probability 0.4. The answer 54 has the old probability 0.75, times the ratio 0.8, which gives the new probability 0.6."><text class="sk-t sk-b" x="172" y="32" font-size="21" text-anchor="middle">old model</text><text class="sk-t sk-b" x="340" y="32" font-size="21" text-anchor="middle">ratio</text><text class="sk-t sk-b" x="508" y="32" font-size="21" text-anchor="middle">new model</text><text class="sk-t sk-c2 sk-b" x="40" y="96" font-size="25" text-anchor="middle">56</text><path class="sk-f0" d="M120 52L224 52Q236 52 236 64L236 110Q236 122 224 122L120 122Q108 122 108 110L108 64Q108 52 120 52Z"/><path class="sk-l0" d="M117.8 50.6 C142.7 53, 161.7 52.7, 222.3 50.6 M119.4 51.8 C155.3 53, 193.4 53, 223.9 51.2 M224 52 C231.1 50.6, 235.7 55.7, 236.5 65.7 M224.7 52.6 C234.4 51.5, 236.5 55.7, 236.7 66.2 M236 65.9 C236.7 80.1, 237.3 92.6, 235.6 112 M235.3 64.1 C234.9 76.8, 236.2 87.9, 236.4 110.9 M236 110 C234.6 117.7, 231.1 121.9, 222.7 124.2 M237.3 110.6 C234.9 116.7, 229.5 123, 221.7 119.7 M224.2 121.5 C187.1 123.5, 146.5 121.8, 122.2 123.3 M223 123 C199.2 121.6, 173.2 122, 121 121.8 M120 122 C113.6 123.8, 110 117.5, 106.3 108.6 M121.5 120.3 C112.5 124.1, 107 119.1, 110.3 111.2 M107.6 111.7 C110.1 93, 109.7 81.4, 108.4 65.3 M107.5 108.9 C107.3 92.2, 107.8 76.2, 108.3 64.6 M108 64 C108.7 57.7, 112.5 50.4, 121.3 50 M108.8 65.6 C109.5 55.3, 112.8 52.8, 121.6 53.7 M120 52 C120 52, 120 52, 120 52 M120 52 C120 52, 120 52, 120 52"/><text class="sk-t" x="172" y="93.8" font-size="20" text-anchor="middle">0.25</text><text class="sk-t" x="260" y="94" font-size="26" text-anchor="middle">×</text><path class="sk-f3" d="M296 52L384 52Q396 52 396 64L396 110Q396 122 384 122L296 122Q284 122 284 110L284 64Q284 52 296 52Z"/><path class="sk-l3" d="M296.9 53.9 C313 50.5, 332.9 51.5, 383.6 53.3 M295.8 51 C329.2 50.9, 360.9 52.5, 384.4 50.9 M384 52 C393.8 50.1, 396 54.7, 396.9 62.5 M383.8 52.4 C390.8 53.2, 394.8 56.7, 397.1 65.4 M396.3 62.1 C394.6 75.5, 396 86.5, 394 112 M396.3 64.3 C396.1 74.6, 395.4 83.3, 395 109.9 M396 110 C396.7 116, 390.6 124.1, 382.8 121.7 M397.1 108.5 C397.3 118.3, 391.7 122.1, 383.9 124 M382.6 122.4 C350 121.5, 314.8 123.3, 298.2 123.7 M384.6 123 C360.3 122.5, 334.4 122, 296 121.9 M296 122 C290.1 121.9, 286 115.9, 285.5 108.1 M294.3 120.4 C288.9 123.3, 283.9 118.9, 282.6 108.8 M282.6 108.5 C283.9 97.3, 284.7 82.3, 284.8 65.8 M284.2 109.5 C283.9 96.7, 283.2 84.4, 283.9 63.2 M284 64 C285.1 53.8, 289.6 51.1, 294.6 51.9 M285.2 64.9 C285.4 54.1, 287.1 50.4, 296 51.5 M296 52 C296 52, 296 52, 296 52 M296 52 C296 52, 296 52, 296 52"/><text class="sk-t sk-b" x="340" y="93.8" font-size="20" text-anchor="middle">1.6</text><text class="sk-t" x="420" y="94" font-size="26" text-anchor="middle">=</text><path class="sk-f2" d="M456 52L560 52Q572 52 572 64L572 110Q572 122 560 122L456 122Q444 122 444 110L444 64Q444 52 456 52Z"/><path class="sk-l2 sk-hatch" d="M447.2 54.8 C447.2 54.8, 447.2 54.8, 447.2 54.8 M447.2 54.8 C447.2 54.8, 447.2 54.8, 447.2 54.8 M445.8 69.3 C452.8 64.7, 454.5 59.9, 459.2 56.5 M446.7 69.8 C451.5 62.9, 456.4 58.1, 460 55.4 M448.6 82.7 C451.2 78.3, 459.1 71.9, 472.7 56.2 M446.3 83.3 C452.5 75.5, 459.9 67.8, 471 54.2 M447.3 96.4 C457.2 85.7, 465 76.6, 481.4 54.3 M447.7 94.8 C454.4 86.6, 463.6 76.7, 482 54.1 M445.4 111 C465.6 88.3, 484.5 67.5, 495.6 53.5 M447.1 109.2 C460.7 96.6, 472.7 79.4, 493.7 54.6 M449.9 122.6 C463 106.9, 473 94.1, 507.9 55.4 M448.3 120.6 C468.7 99.5, 490 76.8, 507 54.9 M462.7 121.3 C479.8 102.2, 496.9 85.1, 516.7 56.7 M460.4 121.4 C474.7 104.5, 489.4 86.8, 519.7 55.7 M474.9 120.8 C484.5 105.4, 496.1 90.3, 531 53.5 M472.2 121.1 C487.2 104.7, 499.9 90.2, 531.3 54.9 M485.5 122 C506 95.9, 525.3 70.2, 541.1 55.2 M486 121.9 C504.9 99.9, 523.7 75.4, 541.9 56.1 M497.9 120.1 C521.5 95.7, 541.8 73.4, 552.7 54.3 M498.1 120.2 C516.8 99.1, 536.2 76, 554.7 54.8 M507.3 121.8 C532 96.8, 553.9 68.7, 567.2 53.5 M508.4 120.1 C528.1 99, 546.8 77.4, 565.4 55.1 M520 119.9 C540 100.8, 557.9 78.3, 576.3 57.4 M521 121.9 C532.3 107.3, 545.9 90.5, 574.5 60.2 M533.9 119.9 C547 103, 560.7 88.8, 571.9 74.6 M532.2 121.8 C546.1 107.4, 557 91.5, 573.3 73 M546.3 119.2 C553.7 112.2, 561.6 100.1, 573.5 86.7 M545.3 121.4 C551.2 113.4, 559.9 105.1, 574.8 86 M556.1 120.4 C563.2 112.9, 570.3 106.1, 576.3 102.7 M556.2 121.1 C560.9 117.2, 564.6 112.5, 573.7 100.9"/><path class="sk-l2" d="M454.4 51.6 C475.5 55.1, 498 54.1, 557.9 54.1 M456.6 51.6 C477.5 52, 500.3 52.3, 559.1 52.6 M560 52 C566.4 53.5, 572.6 57.1, 573.7 64.8 M558.1 51.9 C569.7 51.6, 572.4 53.7, 574 63.9 M572.9 63.2 C569.8 75.6, 572.5 92.6, 571.1 112 M572 64.6 C571.2 79.2, 573 94.7, 572.7 110.2 M572 110 C572.3 117.2, 570.1 124, 559 121 M572.9 108.7 C572.9 116.5, 567 120.2, 559.2 122.7 M559.9 124.1 C534.1 120, 511.6 120.1, 458.2 120.3 M559.3 123 C525.1 122.1, 488.3 122.1, 456.3 122.2 M456 122 C446.8 122.4, 445.9 117, 443.2 111.5 M456.6 120.5 C449.8 121.7, 445.8 118.5, 445.5 109.2 M444.9 110.8 C445.2 101.6, 444 88.7, 445.6 62.4 M443.4 110.8 C445.1 96.5, 444.3 82.3, 443 65 M444 64 C446 55, 447.2 52.5, 458.2 51.3 M446.1 63.5 C445.1 56.8, 448.8 50.7, 457.9 51.9 M456 52 C456 52, 456 52, 456 52 M456 52 C456 52, 456 52, 456 52"/><text class="sk-t sk-b" x="508" y="93.8" font-size="20" text-anchor="middle">0.4</text><text class="sk-t sk-c1 sk-b" x="40" y="188" font-size="25" text-anchor="middle">54</text><path class="sk-f0" d="M120 144L224 144Q236 144 236 156L236 202Q236 214 224 214L120 214Q108 214 108 202L108 156Q108 144 120 144Z"/><path class="sk-l0" d="M121.6 142.5 C141.3 144.6, 163.6 144.8, 223.2 144.3 M121 145 C145.3 144, 169.9 143.7, 223.6 144.3 M224 144 C233.1 145, 236.8 148.1, 238 158 M225.7 143.7 C230 145.3, 234.6 146.7, 238.5 155.1 M237.2 155.8 C236.2 167.5, 235.2 178.5, 237.9 203.9 M237 156.8 C236.4 168.9, 236.3 182.1, 235.3 201.2 M236 202 C233.9 212, 233.7 213.8, 223.2 214.9 M236.7 203 C234.3 210.1, 233.1 216.4, 225.4 214 M222.4 212.6 C194.9 217, 171.4 216.2, 122.2 212.8 M224.9 215 C183.5 215, 144.5 214.1, 119.3 214.3 M120 214 C111.4 212.5, 109.9 211.7, 106 202.9 M121.7 212.6 C114.2 212.9, 105.7 210.3, 105.8 203.8 M107.9 204 C107.1 184.4, 107 167.7, 110 154.9 M108.2 201.2 C107.6 193, 107.7 182.5, 108.8 155.7 M108 156 C106 147.5, 112.2 145.2, 119.5 145.2 M106.1 154.8 C108.9 147.6, 111.1 145.3, 120.3 141.7 M120 144 C120 144, 120 144, 120 144 M120 144 C120 144, 120 144, 120 144"/><text class="sk-t" x="172" y="185.8" font-size="20" text-anchor="middle">0.75</text><text class="sk-t" x="260" y="186" font-size="26" text-anchor="middle">×</text><path class="sk-f3" d="M296 144L384 144Q396 144 396 156L396 202Q396 214 384 214L296 214Q284 214 284 202L284 156Q284 144 296 144Z"/><path class="sk-l3" d="M296.3 145.7 C311.6 144.6, 330.4 146, 384.5 142.6 M295.1 144.2 C318.8 144.6, 341.1 143.7, 384 144 M384 144 C391.4 144.5, 397.1 147.1, 394 154.8 M384.8 143.4 C391.5 142, 398 147.8, 393.9 154.3 M397.5 156.4 C394.2 172.2, 393.9 190.8, 396.3 203.9 M395.8 157 C396.5 166.7, 396.5 177.4, 396.2 202.4 M396 202 C395.9 210.4, 393.2 216, 383.3 212.4 M396.6 200.9 C396.6 211.7, 390.3 215.4, 382.5 213.3 M385.2 213.5 C360.5 214.9, 336.2 213.2, 298.2 213.3 M384.3 214.9 C364.4 213.7, 345.3 214.1, 296.6 214.4 M296 214 C287.9 214.9, 285.9 210.1, 285.2 202.4 M294.5 212.6 C285.6 212.1, 282.6 210.1, 283.2 201.5 M282.9 200.8 C285.3 184.3, 282.1 168.6, 281.9 155.4 M284.9 201.9 C283 188.3, 284.1 172.2, 284.4 156.5 M284 156 C282.4 148.1, 289.3 145.9, 297.3 142.7 M282.6 154 C284.8 146.4, 290.5 142.9, 294.7 144.4 M296 144 C296 144, 296 144, 296 144 M296 144 C296 144, 296 144, 296 144"/><text class="sk-t sk-b" x="340" y="185.8" font-size="20" text-anchor="middle">0.8</text><text class="sk-t" x="420" y="186" font-size="26" text-anchor="middle">=</text><path class="sk-f1" d="M456 144L560 144Q572 144 572 156L572 202Q572 214 560 214L456 214Q444 214 444 202L444 156Q444 144 456 144Z"/><path class="sk-l1 sk-hatch" d="M446.8 147.2 C446.8 147.2, 446.8 147.2, 446.8 147.2 M446.8 147.2 C446.8 147.2, 446.8 147.2, 446.8 147.2 M447.5 162.4 C449.3 156.4, 451.8 153.7, 460.1 148.3 M446.3 160.7 C449.4 157.3, 452 153.5, 459.1 146.6 M446.2 175.9 C457.2 163.9, 463.7 158.6, 471.5 148.3 M446.8 173.2 C452.9 166.5, 459.9 159.1, 469.8 146.2 M446.4 186.5 C457.7 173.9, 471.4 160.8, 482.2 147.5 M447.7 188.2 C458.5 175.6, 468.9 162.9, 483.3 146.5 M446.5 202.6 C464.4 182.8, 480.6 162.5, 494.8 147.5 M446.1 200.9 C461.6 187.6, 473.9 170.9, 494.8 145.8 M452.6 208.7 C470.4 190.9, 487.2 169.5, 505.1 145.5 M450.4 210.9 C469.8 188.7, 489.5 164.9, 506.7 148 M462.6 212.5 C474.3 195.6, 490.2 179.3, 517.8 147.1 M462.9 210.7 C477.7 193.7, 491.8 176.6, 518.3 147 M474.9 209.9 C489 196.7, 500.1 184.7, 529.2 148.4 M475.6 211.1 C487.9 198.5, 499.6 184.6, 531.2 148.1 M485.3 211.1 C504 193, 520.3 177.4, 543.4 148.8 M487.7 211 C504.8 189.6, 522.8 170, 541.8 147.8 M500.3 209 C520.1 187.1, 538 164.1, 553.3 147.5 M497.9 211.1 C520.5 186.6, 542.7 162.4, 554.2 147.5 M509.1 211 C526.9 193.3, 544.7 171.5, 567.9 145.4 M511.5 211.2 C530.5 188.8, 547.7 169.1, 567.6 147 M523.9 210.6 C533.2 195.8, 547.6 181.8, 570.8 156.2 M523.2 211.4 C539.2 191.9, 555.5 172.2, 570.1 157 M534.6 210 C542.3 202.4, 550.9 194.7, 568.7 170.6 M534.6 211.7 C547.8 196.8, 560.8 181.2, 570.4 170.9 M547.1 210.6 C550.8 207, 558.1 200, 570.4 184.1 M546.2 210.1 C554.9 201.5, 561.1 194.4, 570.5 184.4 M556.8 209.2 C563 204.4, 566.3 200.5, 570.5 197.9 M558.8 210.3 C561.1 207.6, 565.8 204.4, 568.6 197.9"/><path class="sk-l1" d="M453.8 143.4 C478.5 142.3, 495.6 146.2, 558.8 143.4 M455.9 144.8 C486.2 145.7, 518.4 145.8, 561 143.5 M560 144 C568.4 143.5, 573.7 149.5, 570.8 157.2 M559.1 143 C570.3 145.5, 570.5 149.8, 570.8 157.9 M574.1 157.6 C570.5 167.5, 571.7 174.2, 573.4 203.9 M571.6 155.1 C571.5 171.3, 571.9 186.6, 571.6 202.7 M572 202 C571.5 211.5, 568.3 216, 559.5 216.2 M572.3 201.1 C572.3 209.9, 565.5 213.6, 557.9 211.9 M558.1 215.2 C525.5 213.5, 490.4 214.5, 458.1 214.3 M559.1 214.9 C530.2 215.6, 501.2 214.2, 456.9 214.7 M456 214 C449 215.5, 445.8 211.2, 442.9 201.4 M456.8 212.8 C446.5 215.6, 444.5 209.7, 446.1 201.8 M445.3 203.2 C446.6 188.6, 445.8 179.4, 442.7 156.4 M444.1 200.9 C444.2 185.9, 443 170.2, 443.5 156.1 M444 156 C443.2 149.2, 446.9 143, 456.4 142.1 M443.4 157 C444.5 149.1, 447.1 143.2, 456.6 144.9 M456 144 C456 144, 456 144, 456 144 M456 144 C456 144, 456 144, 456 144"/><text class="sk-t sk-b" x="508" y="185.8" font-size="20" text-anchor="middle">0.6</text><text class="sk-t sk-cq" x="300" y="268" font-size="20" text-anchor="middle">above 1: count it more. below 1: count it less.</text></svg><figcaption>In short: multiply each old probability by its ratio and you get the new one. So answers of the old model can stand in for answers of the new one.</figcaption></figure>

So training can make $$\rho \hat{A}$$ large. At the start of a round, $$\rho = 1$$. There the slope of $$\rho$$ is $$\nabla_\theta \pi_\theta / \pi_\theta$$, which is $$\nabla_\theta \log \pi_\theta$$. So with plain rewards the first step is exactly the policy gradient: the log of a whole answer is the sum of the logs of its tokens, and so are their slopes. GRPO then changes the size of the push. It divides by the answer's length and by the group's spread, and it adds the KL term.

Later steps are an approximation, for two reasons. The ratio of one token does not correct for the older tokens before it. And a large ratio makes the average noisy. That is why the ratio needs a limit.

### The clip

The idea in one sentence: pay a token for moving in the right direction, but stop paying once it has moved far enough.

The clip is equation 7 of the PPO paper, and GRPO took it over unchanged. It is a design choice, not a result of a derivation. PPO also tested a KL penalty in its place, and the clip scored better.

Think of a speed limit for learning. The samples came from the old model. They are a fair guide to the new model only while the new model stays close to the old one. So the objective refuses to pay for large moves.

$$
\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho,\,1-\varepsilon,\,1+\varepsilon)\,\hat{A}\big]
$$

$$\rho$$ is the probability ratio of the token and $$\hat{A}$$ the advantage of its answer. $$\operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)$$ returns $$\rho$$ when it lies between $$1-\varepsilon$$ and $$1+\varepsilon$$, and the nearer of those two limits when it does not. With $$\varepsilon = 0.2$$ the limits are 0.8 and 1.2. The min takes the smaller of the plain term and the clipped term.

Take one token of answer 1, with advantage +1.414. If the update makes it 10% more likely (ratio 1.1), it adds $$1.1 \times 1.4142 = 1.556$$. At ratio 1.2 it adds 1.697. At 1.5 the clip holds the ratio at 1.2, so it still adds only 1.697. Pushing that token further earns nothing, so the gradient stops pushing it. Our script prints the full table:

```text
ratio   A=+1.414   A=-1.414
 0.50     +0.707     -1.131
 0.80     +1.131     -1.131
 1.00     +1.414     -1.414
 1.10     +1.556     -1.556
 1.20     +1.697     -1.697
 1.50     +1.697     -2.121
 2.00     +1.697     -2.828
```

<figure class="fig"><svg viewBox="0 0 680 290" role="img" aria-label="The clipped surrogate: for a positive advantage the gain stops growing above ratio 1.2; for a negative advantage the gain stops below 0.8 but the loss keeps growing above 1.2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">What one token adds to the objective, as its probability ratio moves (eps = 0.2)</text><line class="grid" x1="70" y1="230.9" x2="590" y2="230.9"/><text class="t-tick" x="62.0" y="234.9" text-anchor="end">-2</text><line class="grid" x1="70" y1="185.5" x2="590" y2="185.5"/><text class="t-tick" x="62.0" y="189.5" text-anchor="end">-1</text><line class="grid" x1="70" y1="140.0" x2="590" y2="140.0"/><text class="t-tick" x="62.0" y="144.0" text-anchor="end">0</text><line class="grid" x1="70" y1="94.5" x2="590" y2="94.5"/><text class="t-tick" x="62.0" y="98.5" text-anchor="end">+1</text><line class="grid" x1="70" y1="49.1" x2="590" y2="49.1"/><text class="t-tick" x="62.0" y="53.1" text-anchor="end">+2</text><text class="t-tick" x="131.2" y="258.0" text-anchor="middle">0.5</text><text class="t-tick" x="222.9" y="258.0" text-anchor="middle">0.8</text><text class="t-tick" x="284.1" y="258.0" text-anchor="middle">1.0</text><text class="t-tick" x="345.3" y="258.0" text-anchor="middle">1.2</text><text class="t-tick" x="437.1" y="258.0" text-anchor="middle">1.5</text><text class="t-tick" x="590.0" y="258.0" text-anchor="middle">2.0</text><rect class="box-ghost" x="222.9" y="40" width="122.4" height="200"/><text class="t-muted" x="284.1" y="54.0" text-anchor="middle">trust region</text><polyline class="l1" points="70.0,126.4 76.1,125.5 82.2,124.5 88.4,123.6 94.5,122.7 100.6,121.8 106.7,120.9 112.8,120.0 118.9,119.1 125.1,118.2 131.2,117.3 137.3,116.4 143.4,115.5 149.5,114.5 155.6,113.6 161.8,112.7 167.9,111.8 174.0,110.9 180.1,110.0 186.2,109.1 192.4,108.2 198.5,107.3 204.6,106.4 210.7,105.5 216.8,104.5 222.9,103.6 229.1,102.7 235.2,101.8 241.3,100.9 247.4,100.0 253.5,99.1 259.6,98.2 265.8,97.3 271.9,96.4 278.0,95.5 284.1,94.5 290.2,93.6 296.4,92.7 302.5,91.8 308.6,90.9 314.7,90.0 320.8,89.1 326.9,88.2 333.1,87.3 339.2,86.4 345.3,85.5 351.4,85.5 357.5,85.5 363.6,85.5 369.8,85.5 375.9,85.5 382.0,85.5 388.1,85.5 394.2,85.5 400.4,85.5 406.5,85.5 412.6,85.5 418.7,85.5 424.8,85.5 430.9,85.5 437.1,85.5 443.2,85.5 449.3,85.5 455.4,85.5 461.5,85.5 467.6,85.5 473.8,85.5 479.9,85.5 486.0,85.5 492.1,85.5 498.2,85.5 504.4,85.5 510.5,85.5 516.6,85.5 522.7,85.5 528.8,85.5 534.9,85.5 541.1,85.5 547.2,85.5 553.3,85.5 559.4,85.5 565.5,85.5 571.6,85.5 577.8,85.5 583.9,85.5 590.0,85.5"/><polyline class="l2" points="70.0,176.4 76.1,176.4 82.2,176.4 88.4,176.4 94.5,176.4 100.6,176.4 106.7,176.4 112.8,176.4 118.9,176.4 125.1,176.4 131.2,176.4 137.3,176.4 143.4,176.4 149.5,176.4 155.6,176.4 161.8,176.4 167.9,176.4 174.0,176.4 180.1,176.4 186.2,176.4 192.4,176.4 198.5,176.4 204.6,176.4 210.7,176.4 216.8,176.4 222.9,176.4 229.1,177.3 235.2,178.2 241.3,179.1 247.4,180.0 253.5,180.9 259.6,181.8 265.8,182.7 271.9,183.6 278.0,184.5 284.1,185.5 290.2,186.4 296.4,187.3 302.5,188.2 308.6,189.1 314.7,190.0 320.8,190.9 326.9,191.8 333.1,192.7 339.2,193.6 345.3,194.5 351.4,195.5 357.5,196.4 363.6,197.3 369.8,198.2 375.9,199.1 382.0,200.0 388.1,200.9 394.2,201.8 400.4,202.7 406.5,203.6 412.6,204.5 418.7,205.5 424.8,206.4 430.9,207.3 437.1,208.2 443.2,209.1 449.3,210.0 455.4,210.9 461.5,211.8 467.6,212.7 473.8,213.6 479.9,214.5 486.0,215.5 492.1,216.4 498.2,217.3 504.4,218.2 510.5,219.1 516.6,220.0 522.7,220.9 528.8,221.8 534.9,222.7 541.1,223.6 547.2,224.5 553.3,225.5 559.4,226.4 565.5,227.3 571.6,228.2 577.8,229.1 583.9,230.0 590.0,230.9"/><text class="t-s1" x="596.0" y="89.5" text-anchor="start">A = +1: flat</text><text class="t-s1" x="596.0" y="105.5" text-anchor="start">above 1.2</text><text class="t-bad" x="76.1" y="210.5" text-anchor="start">A = -1: keeps falling</text><text class="t-bad" x="76.1" y="227.5" text-anchor="start">as the ratio grows past 1.2</text><text class="t-tick" x="330.0" y="280.0" text-anchor="middle">ratio = new probability / old probability of the sampled token</text></svg><figcaption>The clipped term for one token. With a positive advantage the gain stops at ratio 1.2. With a negative advantage the gain stops at 0.8, but the penalty keeps growing if a bad token became more likely.</figcaption></figure>

The min makes the clip one-sided in a careful way. A good token gets no extra credit for moving more than 20%. A bad token gets no extra credit for being pushed down more than 20%. But if an update made a bad token *more* likely (ratio 1.5 with a negative advantage), the min keeps the full penalty, −2.121. The objective is always the more pessimistic of the two readings: it is never larger than the plain $$\rho \hat{A}$$.

The clip does not forbid a large change. Tokens share the same weights, so an update for one token can carry another past the limit, to a ratio of 1.5 as in the table. The clip only removes the reward for going there.

The figure shows two advantages. The scene below shows all of them at once, as a surface.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p4_clip"></div><figcaption>The clipped term as a surface. Left to right is the probability ratio of one token, front to back is the advantage of its answer, and the height is what the objective counts. For a good answer the surface goes flat past ratio 1.2, at +1.697. For a bad answer it goes flat below ratio 0.8, at −1.131. On a flat part there is no slope, so nothing pushes the token further. A bad token that became more likely finds no flat part: at ratio 1.5 it counts −2.121.</figcaption></figure>

The value 0.2 is the one that the PPO paper found best in its own tests, and we use it for the examples. DeepSeekMath does not print its $$\varepsilon$$. It takes a single update after each round of sampling (its §4.2). Then every ratio is exactly 1, and the clip cannot act. The Nature version of R1 prints one value, for the first RL stage of R1, and it is far larger. The page on R1 [returns to it](deepseek-r1-zero-and-the-four-stages-of-r1.md#from-r1-zero-to-r1-four-stages).

### The KL leash

The second device is the KL term. The idea in one sentence: charge the model a small fee for every token on which it disagrees with a frozen reference copy.

The clip compares the model with the copy that sampled the answers, which can be several updates old. The leash compares it with a reference that stays fixed for many updates, so small steps cannot add up to a long walk away. GRPO estimates the KL per token with a formula that needs only the probabilities of the sampled token:

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - \log\frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1
$$

This is equation 4 of DeepSeekMath. The paper prints an equals sign; we write $$\approx$$, because one token gives an estimate and not the KL itself. We also leave out the condition "given $$q$$ and the tokens before". The estimator is often called **k3**, from John Schulman's note on KL approximations (2020).

Call the ratio $$x = \pi_{ref}/\pi_\theta$$. The formula is $$x - \log x - 1$$. A pencil check: if the trained model gives a token 0.5 and the reference gave it 0.4, then $$x = 0.8$$ and the term is $$0.8 + 0.223 - 1 = 0.023$$.

Why this formula? Start from the true KL, a sum over every token $$j$$ of the vocabulary:

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] = \sum_j \pi_\theta(j)\,\log\frac{\pi_\theta(j)}{\pi_{ref}(j)}
$$

The sum weights each token by $$\pi_\theta(j)$$, so it is an average over tokens that the trained model samples. The simplest estimate is then the logarithm alone, $$\log(\pi_\theta/\pi_{ref}) = -\log x$$. It is right on average, but one sample can be negative, and the values jump around. Schulman adds something that is zero on average:

$$
\mathbb{E}_{o \sim \pi_\theta}[x - 1] = \sum_j \pi_\theta(j)\,\frac{\pi_{ref}(j)}{\pi_\theta(j)} - 1 = \sum_j \pi_{ref}(j) - 1 = 0
$$

So $$-\log x + (x - 1)$$ has the same average, and that is k3. It is also never negative. The straight line $$x - 1$$ touches the curve $$\log x$$ at $$x = 1$$, and the curve bends down everywhere else. So $$\log x \le x - 1$$, and k3 is 0 only where the two models agree.

Our test uses a vocabulary of four tokens. The model gives them 0.50, 0.30, 0.15 and 0.05, and the reference 0.40, 0.40, 0.10 and 0.10. The first term of the sum is $$0.5 \times \log(0.5 / 0.4) = 0.1116$$, and the four terms add up to 0.0514. For these four tokens, the plain estimate has a standard deviation of 0.309 and k3 has 0.061. That is five times less noise here, though not for every pair of models.

```text
pi_theta 0.5  pi_ref 0.4  ->  k3 = 0.0231
pi_theta 0.9  pi_ref 0.1  ->  k3 = 1.3083
pi_theta 0.1  pi_ref 0.9  ->  k3 = 5.8028
exact KL(pi_theta || pi_ref) = 0.05143; mean of k3 over 200,000 samples = 0.05156
```

The last line is the point. One token's k3 can be large or small, but the average over 200,000 samples lands within 0.0002 of the exact value. That check is about the value of the KL, with tokens sampled from the trained model itself. The slope that training follows is a different matter.

Take two tokens, a model at 0.9 and 0.1, and a reference at 0.1 and 0.9. The slope of the exact KL for the model's score is +0.3955. The average slope of k3 on sampled tokens is +0.8000 (our script `part4_pg.py`). In training, the tokens also come from the old model and not from the current one. Then the value is off too. If the old model gave both tokens 0.5, k3 averages to $$(1.308 + 5.803)/2 = 3.556$$, and the true KL is 1.758. V3.2 [repairs this with the ratio](deepseek-distilling-r1-its-cost-and-what-came-after.md#four-changes-that-keep-big-rl-stable).

With the slope of k3 we can write the whole push on one sampled token. The slope of $$x$$ is $$-x\,\nabla_\theta \log \pi_\theta$$, because $$\pi_\theta$$ stands in the bottom of the fraction. The slope of $$-\log x$$ is $$+\nabla_\theta \log \pi_\theta$$. So the slope of k3 is $$(1 - x)\,\nabla_\theta \log \pi_\theta$$. At the first update of a round, where $$\rho = 1$$, the two parts of the objective add up to:

$$
\nabla_\theta\Big(\rho\,\hat{A} - \beta\,(x - \log x - 1)\Big) = \Big[\hat{A} + \beta\,(x - 1)\Big]\,\nabla_\theta \log \pi_\theta
$$

This is equation 20 of DeepSeekMath, for one token. The bracket is the weight of the push: the advantage, plus a pull toward the reference. Take $$\beta = 0.04$$. For our token with $$x = 0.8$$ in answer 1, the weight is $$1.414 + 0.04 \times (-0.2) = 1.406$$. The leash hardly shows. A token with advantage 0 that the reference liked, $$x = 0.9 / 0.1 = 9$$, gets $$0.04 \times 8 = +0.32$$, from the leash alone.

Note the third line of the output too: a token the trained model almost never picks (0.1) but the reference liked (0.9) gives a large penalty. V3.2 later found that this case caused trouble, as [the next page](deepseek-distilling-r1-its-cost-and-what-came-after.md#four-changes-that-keep-big-rl-stable) shows.

In the objective, the fee is multiplied by $$\beta$$. DeepSeekMath set $$\beta$$ to 0.04 (its §4.2). R1-Zero set it to 0.001, forty times weaker (Nature version, §2.1). The V3.2 paper later reports that for mathematics a weak leash, or none, can work better (its §3.1).

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="A slider for the strength of the KL leash, beta. At the left end, zero: no leash, which V3.2 found can be best for mathematics. In the middle, 0.001: R1-Zero. At the right, 0.04: DeepSeekMath. A weak leash lets the model travel far. A strong leash keeps it near the reference."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">how strong is the leash?</text><path class="sk-l0 sk-thick" d="M69 103.4 C162.9 105.7, 254.1 105.6, 529.2 103.4 M69.7 103.9 C230.3 106.6, 391.8 106.6, 530 103.6"/><circle class="sk-f0" cx="90" cy="104" r="12"/><path class="sk-l0" d="M96 93.2 C98.1 94.3, 99.3 97.6, 100.2 99.8 C101.2 102.1, 102.2 104.3, 101.6 106.7 C101 109, 99 112.4, 96.7 114.1 C94.4 115.7, 90.2 117.1, 87.7 116.7 C85.1 116.4, 82.5 114, 81.2 112 C79.9 110.1, 79.9 107.5, 79.7 105 C79.5 102.6, 78.7 99.1, 79.9 97.1 C81 95.1, 83.9 93.3, 86.7 93 C89.5 92.6, 94.8 94.3, 96.8 95 C98.8 95.8, 98.8 97.5, 98.8 97.7 M92.7 92.8 C94.9 93.4, 96.9 96.3, 98.6 98.5 C100.3 100.6, 103.2 103.6, 102.8 105.8 C102.4 108.1, 98.2 110.1, 96.2 111.8 C94.2 113.4, 93 115.9, 90.9 115.9 C88.8 116, 85.2 113.9, 83.5 112.2 C81.7 110.4, 81 107.9, 80.4 105.3 C79.9 102.7, 79.3 98.9, 80.2 96.9 C81.1 94.8, 83.9 93.8, 86.1 93.1 C88.3 92.5, 92.5 93.3, 93.5 92.9 C94.6 92.6, 92.7 91, 92.4 91"/><text class="sk-t sk-b" x="90" y="70" font-size="22" text-anchor="middle">0</text><text class="sk-t sk-cq" x="90" y="152" font-size="19.5" text-anchor="middle">V3.2, maths</text><circle class="sk-f3" cx="300" cy="104" r="17"/><path class="sk-l3" d="M302.4 87 C305.6 87.6, 310.4 89.8, 312.9 92.6 C315.3 95.5, 317.2 100.3, 317.1 104.1 C316.9 108, 314.4 112.7, 312.1 115.6 C309.7 118.4, 306.5 120.5, 303 121.2 C299.5 121.9, 294.1 121.7, 291.1 119.9 C288.1 118.1, 285.9 114.2, 285.1 110.7 C284.2 107.1, 284.7 102.1, 285.8 98.5 C287 94.8, 288.6 90.6, 292 88.8 C295.3 87, 303.4 87.7, 306.1 87.6 C308.8 87.4, 308.3 87.8, 308.1 88.2 M303.6 87.8 C307.1 88.5, 311 91, 313.1 93.6 C315.2 96.3, 316.6 100.3, 316.4 103.9 C316.1 107.4, 313.9 112.6, 311.6 115.2 C309.4 117.9, 305.8 119, 302.8 119.8 C299.7 120.6, 295.8 121.3, 293.1 120 C290.4 118.7, 288.2 115.1, 286.6 111.7 C284.9 108.3, 282.6 103.3, 283.1 99.6 C283.7 96, 286.7 91.9, 290.1 89.8 C293.5 87.8, 301.3 87.4, 303.4 87.1 C305.5 86.9, 302.8 88.4, 302.5 88.4"/><text class="sk-t sk-c3 sk-b" x="300" y="70" font-size="22" text-anchor="middle">0.001</text><text class="sk-t sk-cq" x="300" y="152" font-size="19.5" text-anchor="middle">R1-Zero</text><circle class="sk-f0" cx="510" cy="104" r="12"/><path class="sk-l0" d="M509.1 92 C511.3 91.6, 513.5 93.2, 515.3 94.8 C517.1 96.3, 519.3 98.9, 520 101.4 C520.7 103.9, 520.5 107.5, 519.6 109.7 C518.7 111.9, 516.7 113.5, 514.5 114.6 C512.3 115.6, 508.6 116.6, 506.2 115.9 C503.9 115.2, 501.3 112.4, 500.2 110.4 C499 108.4, 498.9 106.5, 499.3 103.9 C499.6 101.2, 500.5 96.5, 502.3 94.5 C504.1 92.5, 508.9 92.4, 510.3 91.8 C511.7 91.2, 510.8 90.5, 510.7 90.9 M509.9 90 C512.1 89.6, 515.3 90.6, 517 92.6 C518.7 94.6, 519.8 99.5, 520.2 102.2 C520.6 104.9, 520.7 106.4, 519.4 108.7 C518.1 111.1, 514.6 115.4, 512.6 116.5 C510.6 117.5, 509.1 116.1, 507.3 115.2 C505.5 114.3, 503.2 113.1, 501.8 110.9 C500.4 108.8, 498.5 105, 498.7 102.4 C498.8 99.9, 500.9 97.4, 502.5 95.6 C504.2 93.9, 507.1 92.3, 508.6 91.8 C510 91.4, 511 92.6, 511.3 92.8"/><text class="sk-t sk-b" x="510" y="70" font-size="22" text-anchor="middle">0.04</text><text class="sk-t sk-cq" x="510" y="152" font-size="19.5" text-anchor="middle">DeepSeekMath</text><path class="sk-l0 sk-dash" d="M14.6 183.4 C128.6 183.7, 243.7 183.7, 585.7 184.1 M14.4 184.4 C148.7 182.2, 283.1 182, 585.8 184.1"/><path class="sk-f4" d="M26 214L152 214Q164 214 164 226L164 258Q164 270 152 270L26 270Q14 270 14 258L14 226Q14 214 26 214Z"/><path class="sk-l4" d="M26.3 215.7 C49.2 214.9, 75.6 216.3, 152.5 212.6 M25.1 214.2 C58.6 214.5, 90.6 213.6, 152 214 M152 214 C159.4 214.5, 165.1 217.1, 162 224.8 M152.8 213.4 C159.5 212, 166 217.8, 161.9 224.3 M165.5 226.4 C162.3 237.2, 162 250.8, 164.3 259.9 M163.8 227 C164.5 233.4, 164.5 240.9, 164.2 258.4 M164 258 C163.9 266.4, 161.2 272, 151.3 268.4 M164.6 256.9 C164.6 267.7, 158.3 271.4, 150.5 269.3 M153.2 269.5 C117.8 271, 82.7 269.3, 28.2 269.3 M152.3 270.9 C124.2 269.8, 97 270.2, 26.6 270.4 M26 270 C17.9 270.9, 15.9 266.1, 15.2 258.4 M24.5 268.6 C15.6 268.1, 12.6 266.1, 13.2 257.5 M12.9 256.8 C15.3 245.1, 12.1 234.2, 11.9 225.4 M14.9 257.9 C13.2 248.8, 14.3 237.2, 14.4 226.5 M14 226 C12.4 218.1, 19.3 215.9, 27.3 212.7 M12.6 224 C14.8 216.4, 20.5 212.9, 24.7 214.4 M26 214 C26 214, 26 214, 26 214 M26 214 C26 214, 26 214, 26 214"/><text class="sk-t sk-b" x="89" y="248.8" font-size="20" text-anchor="middle">reference</text><path class="sk-f1" d="M448 214L574 214Q586 214 586 226L586 258Q586 270 574 270L448 270Q436 270 436 258L436 226Q436 214 448 214Z"/><path class="sk-l1" d="M447.1 214.6 C473 212, 499.2 214.6, 575.9 215.2 M447.5 213.4 C482.7 215.3, 517 213.7, 574.5 213.8 M574 214 C584.1 214, 587.4 216.1, 584.4 226 M574 213.2 C582.9 213.7, 586.2 218.8, 584.3 223.6 M587.8 227 C586.6 233.6, 587.1 242.2, 584.7 259.9 M586.8 225 C585.4 238.2, 585.6 250.5, 587 257.4 M586 258 C587.9 264.7, 582.8 269.8, 573.4 270.3 M586.5 259.2 C583.9 264.3, 582.4 270.5, 574.7 268.6 M573.7 270.4 C536 268.6, 495.1 270.5, 450.1 269.8 M573.7 270.9 C542.1 270.8, 511.9 270.2, 447.6 270.6 M448 270 C440.4 269, 437.8 264.5, 436 257.9 M447.6 268.7 C438 272.4, 435.5 265.9, 436.7 260.2 M433.9 258 C435.3 248.9, 437.6 238.5, 434.3 225.9 M435.4 258.5 C435.7 249.9, 435.7 242.8, 435.9 225.2 M436 226 C434.8 218.6, 437.9 212.2, 446.6 214.6 M435 227.7 C436.7 220.3, 440.8 215.6, 450.2 212.2 M448 214 C448 214, 448 214, 448 214 M448 214 C448 214, 448 214, 448 214"/><text class="sk-t sk-b" x="511" y="248.8" font-size="20" text-anchor="middle">model</text><path class="sk-l2 sk-thick" d="M163.8 241.1 C175 245.6, 207.2 267, 229.8 268.7 C252.3 270.4, 275.7 251.3, 299.2 251.1 C322.7 250.9, 348.1 269, 370.8 267.5 C393.6 266, 424.9 246.4, 435.8 242 M162.6 242.6 C173.7 247, 205.8 265.9, 228.9 267.4 C252 269, 277.7 251.6, 301 251.7 C324.3 251.8, 345.9 269.6, 368.6 268.1 C391.3 266.5, 426 246.5, 437.3 242.3"/><text class="sk-t sk-c2" x="300" y="228" font-size="19.5" text-anchor="middle">the KL term</text><path class="sk-l0" d="M120.9 314.3 C103.1 316.6, 87.5 312.8, 40.1 318.1 M120.3 316 C95 316.7, 68 316.1, 39.2 315.2"/><path class="sk-l0" d="M39.9 316.6 C42.6 314.9, 44.9 312.6, 51.6 309.4 M40.2 315.7 C43.8 313.7, 47.8 311.8, 51 308.9"/><path class="sk-l0" d="M39.4 316.2 C41.7 317.3, 43.9 318.2, 50.6 322.2 M40.4 316.2 C43.8 318.4, 47.9 321, 51.2 323"/><text class="sk-t" x="132" y="323" font-size="20" text-anchor="start">weak: free to travel far</text><path class="sk-l0" d="M481.6 353.3 C496.3 352.1, 511.9 352.1, 559.7 355.2 M479.3 353.7 C511.7 352.8, 542.1 352.5, 560.6 354.6"/><path class="sk-l0" d="M560.1 353.3 C558.5 354.6, 556.1 356.3, 549.2 360.5 M559.9 353.6 C557.8 355.2, 555.3 357, 549.2 360.8"/><path class="sk-l0" d="M559.7 354.5 C557.6 353.1, 555.1 351, 548.1 348 M560 354.1 C557.4 352.2, 555.2 350.9, 548.6 347.3"/><text class="sk-t" x="468" y="361" font-size="20" text-anchor="end">strong: stays near the reference</text></svg><figcaption>In short: the KL term ties the model to a reference copy, and β sets how strong the tie is. DeepSeek's own values went down over time: 0.04, then 0.001, then sometimes none.</figcaption></figure>

One more design choice. PPO for language models usually subtracts the KL from the reward at every token (DeepSeekMath, equation 2):

$$
r_t = r_\varphi(q, o_{\le t}) - \beta \log\frac{\pi_\theta(o_t \mid q, o_{\lt t})}{\pi_{ref}(o_t \mid q, o_{\lt t})}
$$

$$r_\varphi$$ is the score of the reward model, zero before the last token. The rest is the fee: the plain estimate $$-\log x$$, times $$\beta$$. For probabilities 0.5 and 0.4, the fee is $$0.04 \times 0.223 = 0.009$$. GRPO puts the KL straight into the loss instead, so the advantage stays a clean group comparison. The Nature version of the R1 paper adds a reason that matters for long reasoning.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, Nature version (arXiv v2) · Supplementary A.3 · page 16
> [![The R1 paper explaining that PPO's per-token KL penalty may implicitly penalize the length of the response, that the reference policy is periodically updated, and that PPO with lambda 0.95 performs considerably worse than GRPO](/img/deepseek/papers/p4-r1-kl-length.png)](/img/deepseek/papers/p4-r1-kl-length.png)
>
> **What it says:** PPO's per-token KL penalty "may implicitly penalize the length of the response". DeepSeek therefore "periodically update the reference policy". In their test on DeepSeek-Coder-V2-Lite, "When λ is set to 0.95" (the common default), "PPO performs considerably worse than GRPO"; with λ = 1.0 it comes close.
>
> **What it means:**
>
> If every token pays a small KL fee inside the reward, a 10,000-token answer pays 20 times the fee of a 500-token answer. The model learns that thinking longer is expensive. That is exactly the wrong lesson for a reasoning model. GRPO's average per token does not add up the fee that way.
>
> The second point is a leash that moves. R1-Zero ran for thousands of steps. A reference frozen at step 0 would pull the model back toward the base model forever. Resetting the reference to the current policy (every 400 steps in R1-Zero) lets the model travel far, while each stretch stays controlled.

## The whole loss in code

Here is the full objective on a toy group: four answers of 5, 3, 4 and 2 tokens, padded to 5. In the code, `EPS` is the clip range $$\varepsilon = 0.2$$ and `BETA` is $$\beta = 0.04$$. Only `logp_new` carries a gradient: `logp_old` was saved when the answers were sampled, and `logp_ref` comes from the frozen reference. Method 1 follows equation (3) with loops. Method 2 is the vectorised form, with a mask for padding.

```python
def grpo_loss_torch(logp_new, logp_old, logp_ref, A, mask, eps=EPS, beta=BETA):
    """Method 2: the same, vectorised. Shapes: logp_* and mask (G, T), A (G,)."""
    ratio = (logp_new - logp_old).exp()                                  # (G, T)
    surr = torch.minimum(ratio * A[:, None], ratio.clamp(1 - eps, 1 + eps) * A[:, None])
    x = (logp_ref - logp_new).exp()                                      # pi_ref / pi_theta
    kl = x - (logp_ref - logp_new) - 1                                   # k3, >= 0 up to rounding
    per_token = (surr - beta * kl) * mask
    per_answer = per_token.sum(dim=1) / mask.sum(dim=1)                  # 1/|o_i| sum_t
    return -per_answer.mean()                                            # 1/G sum_i, negated
```

```text
Method 1 (loops) loss = -0.054389
Method 2 (torch) loss = -0.054389   difference 2.2e-09
gradient of the loss summed over each answer (negative = that answer is pushed up): -0.199, +0.003, -0.004, +0.171
```

The two methods agree to eight decimal places. The last line shows the direction of learning. The optimizer moves against the gradient, so the signal pushes answer 1 (advantage +1.414) up, and answer 4 (−1.414) down. In a real model all tokens share the same weights, so the pushes also mix.

Single tokens inside an answer can differ, because their ratios and KL terms differ. Answers 2 and 3 have zero advantage. Their tiny gradients come only from the KL term.

## Watching a toy learn

The same rules can train a toy from start to finish. Our "policy" here is not a language model. It is a choice between the four answers of our group, with a probability for each. At the start, it prefers the unformatted answer, as a base model with no training might. Each step samples 8 answers, scores them with the rules, computes group advantages and takes two clipped updates.

```text
step  0: p(o1..o4) = 0.126, 0.229, 0.229, 0.417   expected reward 0.709
step  5: p(o1..o4) = 0.373, 0.270, 0.270, 0.087   expected reward 1.286
step 10: p(o1..o4) = 0.757, 0.117, 0.090, 0.036   expected reward 1.721
step 20: p(o1..o4) = 0.952, 0.023, 0.017, 0.008   expected reward 1.944
step 30: p(o1..o4) = 0.970, 0.014, 0.010, 0.006   expected reward 1.964
step 40: p(o1..o4) = 0.970, 0.014, 0.010, 0.006   expected reward 1.964
```

<figure class="fig"><svg viewBox="0 0 680 290" role="img" aria-label="In our toy run, the right and well-formatted answer rises from 0.126 to 0.970 in 30 steps, then the curve stops moving."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Toy GRPO run: probability of each answer to 7 x 8 (our run)</text><line class="grid" x1="60" y1="240.0" x2="500" y2="240.0"/><text class="t-tick" x="52.0" y="244.0" text-anchor="end">0.00</text><line class="grid" x1="60" y1="190.0" x2="500" y2="190.0"/><text class="t-tick" x="52.0" y="194.0" text-anchor="end">0.25</text><line class="grid" x1="60" y1="140.0" x2="500" y2="140.0"/><text class="t-tick" x="52.0" y="144.0" text-anchor="end">0.50</text><line class="grid" x1="60" y1="90.0" x2="500" y2="90.0"/><text class="t-tick" x="52.0" y="94.0" text-anchor="end">0.75</text><line class="grid" x1="60" y1="40.0" x2="500" y2="40.0"/><text class="t-tick" x="52.0" y="44.0" text-anchor="end">1.00</text><text class="t-tick" x="60.0" y="258.0" text-anchor="middle">0</text><text class="t-tick" x="170.0" y="258.0" text-anchor="middle">10</text><text class="t-tick" x="280.0" y="258.0" text-anchor="middle">20</text><text class="t-tick" x="390.0" y="258.0" text-anchor="middle">30</text><text class="t-tick" x="500.0" y="258.0" text-anchor="middle">40</text><polyline class="l1" points="60.0,214.9 71.0,206.9 82.0,197.1 93.0,186.9 104.0,178.6 115.0,165.4 126.0,158.4 137.0,133.6 148.0,110.0 159.0,110.0 170.0,88.5 181.0,76.4 192.0,69.0 203.0,64.0 214.0,59.1 225.0,59.1 236.0,59.1 247.0,55.1 258.0,52.0 269.0,49.6 280.0,49.6 291.0,49.6 302.0,49.6 313.0,49.6 324.0,49.6 335.0,47.7 346.0,47.7 357.0,47.7 368.0,46.0 379.0,46.0 390.0,46.0 401.0,46.0 412.0,46.0 423.0,46.0 434.0,46.0 445.0,46.0 456.0,46.0 467.0,46.0 478.0,46.0 489.0,46.0 500.0,46.0"/><polyline class="l3" points="60.0,194.2 71.0,187.4 82.0,184.3 93.0,181.9 104.0,182.3 115.0,186.0 126.0,182.4 137.0,197.1 148.0,205.1 159.0,205.1 170.0,216.6 181.0,223.0 192.0,227.7 203.0,229.6 214.0,231.2 225.0,231.2 236.0,231.2 247.0,233.6 258.0,234.6 269.0,235.4 280.0,235.4 291.0,235.4 302.0,235.4 313.0,235.4 324.0,235.4 335.0,236.1 346.0,236.1 357.0,236.1 368.0,237.2 379.0,237.2 390.0,237.2 401.0,237.2 412.0,237.2 423.0,237.2 434.0,237.2 445.0,237.2 456.0,237.2 467.0,237.2 478.0,237.2 489.0,237.2 500.0,237.2"/><polyline class="l4" points="60.0,194.2 71.0,187.4 82.0,182.8 93.0,181.9 104.0,182.3 115.0,186.0 126.0,192.2 137.0,201.5 148.0,213.8 159.0,213.8 170.0,222.1 181.0,225.6 192.0,227.7 203.0,229.6 214.0,232.5 225.0,232.5 236.0,232.5 247.0,233.6 258.0,235.4 269.0,236.7 280.0,236.7 291.0,236.7 302.0,236.7 313.0,236.7 324.0,236.7 335.0,237.6 346.0,237.6 357.0,237.6 368.0,238.0 379.0,238.0 390.0,238.0 401.0,238.0 412.0,238.0 423.0,238.0 434.0,238.0 445.0,238.0 456.0,238.0 467.0,238.0 478.0,238.0 489.0,238.0 500.0,238.0"/><polyline class="l2" points="60.0,156.6 71.0,178.3 82.0,195.7 93.0,209.3 104.0,216.7 115.0,222.6 126.0,227.0 137.0,227.8 148.0,231.0 159.0,231.0 170.0,232.8 181.0,235.0 192.0,235.7 203.0,236.9 214.0,237.3 225.0,237.3 236.0,237.3 247.0,237.7 258.0,238.1 269.0,238.3 280.0,238.3 291.0,238.3 302.0,238.3 313.0,238.3 324.0,238.3 335.0,238.6 346.0,238.6 357.0,238.6 368.0,238.8 379.0,238.8 390.0,238.8 401.0,238.8 412.0,238.8 423.0,238.8 434.0,238.8 445.0,238.8 456.0,238.8 467.0,238.8 478.0,238.8 489.0,238.8 500.0,238.8"/><rect class="s1" x="512.0" y="41.0" width="10" height="10" rx="2"/><text class="t-tick" x="528.0" y="50.0" text-anchor="start">o1 right + format: 0.970</text><rect class="s3" x="512.0" y="232.2" width="10" height="10" rx="2"/><text class="t-tick" x="528.0" y="241.2" text-anchor="start">o2 wrong (54): 0.014</text><rect class="s4" x="512.0" y="249.2" width="10" height="10" rx="2"/><text class="t-tick" x="528.0" y="258.2" text-anchor="start">o3 wrong (63): 0.010</text><rect class="s2" x="512.0" y="266.2" width="10" height="10" rx="2"/><text class="t-tick" x="528.0" y="275.2" text-anchor="start">o4 right, no format: 0.006</text><text class="t-tick" x="280.0" y="280.0" text-anchor="middle">GRPO step (8 samples per step, eps 0.2)</text></svg><figcaption>Our toy GRPO run. The unformatted answer falls first, the right and formatted answer rises, and after step 30 nothing changes.</figcaption></figure>

Two things to notice. First, the unformatted answer o4 falls fastest, even though its number was right. The format lesson comes first, just as in real runs.

Second, the curve stops at 0.970. From step 30, every group of 8 samples was eight copies of o1. All rewards equal, all advantages zero, no update. (The toy has no KL term.) A group where all rewards are equal teaches nothing, and here you see it happen. Real training keeps a stream of harder questions for exactly this reason.

**That is GRPO, complete.** The advantage picks the direction, the clip stops paying for large steps, and the leash limits the drift.

> [!TAKEAWAYS]
> - The probability ratio lets answers of the old model stand in for answers of the new one. At ratio 1, its slope is the policy gradient.
> - GRPO keeps PPO's clip. With ε = 0.2, a good token earns nothing more once its probability ratio passes 1.2, and a bad token nothing more below 0.8.
> - The min keeps the full penalty when a bad token became more likely: at ratio 1.5 our example counts −2.121.
> - The KL term ties the model to a reference copy. GRPO estimates it with k3, which is never negative. It averages to the true KL if the tokens come from the current model. Its slope is not the slope of the KL.
> - The push on one token has the weight $$\hat{A} + \beta(x - 1)$$: the advantage, plus a pull toward the reference.
> - DeepSeek's KL coefficient went down over time: 0.04 in DeepSeekMath, 0.001 in R1-Zero.

**Next:** [R1-Zero and the four stages of R1](deepseek-r1-zero-and-the-four-stages-of-r1.md): the experiment that took a base model from 15.6% to 77.9%, and what it took to turn it into a product.

## References

- Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, §4.1; the gradients, Appendix A.1.
- DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). arXiv v2 (January 2026, the Nature text with supplement).
- J. Schulman et al. [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347). 2017. The clip, equation 7.
- J. Schulman. [*Approximating KL Divergence*](http://joschu.net/blog/kl-approx.html). 2020. The k3 estimator.
- On this site: [the DeepSeek-R1 paper series](/papers/deepseek-r1) and [its demo](/papers/deepseek-r1/demo).
- Our scripts: `code/deepseek/part4_pg.py` and `part4_grpo.py`.


---
title: "Keeping RL Stable: When to Ignore Your Old Mistakes"
description: "The model learns from answers that an older version of itself wrote. Equations 8 and 9 decide which of those answers no longer help."
part: 7.1
covers: "§3.1, Equations 8 and 9"
date: 2027-01-01
tags: [deepseek, reinforcement-learning, grpo, stability, llm]
---

Your teacher returns an essay that you wrote three years ago, full of red ink. "Never write like this!" But you have not written like this for years. If you try hard to avoid those old mistakes, you may spoil the good habits that you have now.

A model in RL gets such old essays all the time. It writes many answers at once, because writing is slow. A program marks them. Then the model learns from them in several small steps, and each step changes the model. By the last step, some answers belong to an older version of itself.

This page shows how DeepSeek decides which of those answers to ignore.

## Why the answers are never quite the model's own {§3.1}

> [!PAPER] · §3.1, Off-Policy Sequence Masking · page 7
> [![Two sources of off-policy behaviour: reused batches and different software](/img/papers/deepseek-v32/p7-two-causes.png)](/img/papers/deepseek-v32/p7-two-causes.png)
>
> **What it says:** A large batch is "split into multiple mini-batches for several gradient update steps". This "inherently introduces off-policy behavior". On top comes "training-inference inconsistency".
>
> **What it means:**
>
> There are two reasons why the model that learns is not the model that wrote. The sketch shows both.

> [!DEFINITION] Off-policy
> The policy is the model as a chooser of words: a chance for every next word. Training is **on-policy** when the answers were drawn with exactly the chances that we now train. It is **off-policy** when they were drawn with other chances. An older version of the model is enough for that, and so is a different way of rounding.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Two reasons why the writer and the learner differ. One: answers are written once, then the model takes several update steps, so the later steps learn from an older self. Two: the answers are written by a fast inference program and read by a training program, and their numbers differ a little."><text class="sk-t sk-c2 sk-b" x="16" y="32" font-size="22" text-anchor="start">1. The answers get old</text><path class="sk-f2" d="M28 58L142 58Q154 58 154 70L154 112Q154 124 142 124L28 124Q16 124 16 112L16 70Q16 58 28 58Z"/><path class="sk-l2" d="M25.8 56.6 C52.7 59, 73.7 58.8, 140.3 56.6 M27.4 57.8 C66.8 59.1, 108.3 59.2, 141.9 57.2 M142 58 C149.1 56.6, 153.7 61.7, 154.5 71.7 M142.7 58.6 C152.4 57.5, 154.5 61.7, 154.7 72.2 M154 71.9 C154.6 84.8, 155.2 96.1, 153.6 114 M153.3 70.1 C153 81.7, 154.2 91.8, 154.4 112.9 M154 112 C152.6 119.7, 149.1 123.9, 140.7 126.2 M155.3 112.6 C152.9 118.7, 147.5 125, 139.7 121.7 M142.2 123.5 C101.4 125.6, 57.2 123.9, 30.2 125.3 M141 125 C114.8 123.5, 86.4 123.9, 29 123.8 M28 124 C21.6 125.8, 18 119.5, 14.3 110.6 M29.5 122.3 C20.5 126.1, 15 121.1, 18.3 113.2 M15.6 113.7 C18.1 96.3, 17.7 86, 16.4 71.3 M15.5 110.9 C15.3 95.7, 15.8 81.2, 16.3 70.6 M16 70 C16.7 63.7, 20.5 56.4, 29.3 56 M16.8 71.6 C17.5 61.3, 20.8 58.8, 29.6 59.7 M28 58 C28 58, 28 58, 28 58 M28 58 C28 58, 28 58, 28 58"/><text class="sk-t sk-b" x="85" y="85" font-size="20" text-anchor="middle">answers</text><text class="sk-t" x="85" y="110.6" font-size="20" text-anchor="middle">written once</text><path class="sk-f1" d="M208 58L268 58Q280 58 280 70L280 100Q280 112 268 112L208 112Q196 112 196 100L196 70Q196 58 208 58Z"/><path class="sk-l1" d="M208.9 59.9 C219.4 56.7, 233.7 57.7, 267.6 59.3 M207.8 57 C230.8 57.1, 252.2 58.7, 268.4 56.9 M268 58 C277.8 56.1, 280 60.7, 280.9 68.5 M267.8 58.4 C274.8 59.2, 278.8 62.7, 281.1 71.4 M280.3 68.1 C278.5 77.7, 279.8 84.8, 278 102 M280.3 70.3 C280.1 77, 279.4 82.2, 279 99.9 M280 100 C280.7 106, 274.6 114.1, 266.8 111.7 M281.1 98.5 C281.3 108.3, 275.7 112.1, 267.9 114 M266.6 112.4 C244.9 111.6, 220.5 113.4, 210.2 113.7 M268.6 113 C252 112.6, 233.9 112.1, 208 111.9 M208 112 C202.1 111.9, 198 105.9, 197.5 98.1 M206.3 110.4 C200.9 113.3, 195.9 108.9, 194.6 98.8 M194.6 98.5 C196 92, 196.8 81.8, 196.8 71.8 M196.2 99.5 C196 91.2, 195.3 83.3, 195.9 69.2 M196 70 C197.1 59.8, 201.6 57.1, 206.6 57.9 M197.2 70.9 C197.4 60.1, 199.1 56.4, 208 57.5 M208 58 C208 58, 208 58, 208 58 M208 58 C208 58, 208 58, 208 58"/><text class="sk-t sk-b" x="238" y="91.8" font-size="20" text-anchor="middle">step 1</text><path class="sk-l1" d="M281.8 86.5 C285.7 85.2, 286.8 87.2, 296.7 87.6 M282.1 86.3 C287.5 86.3, 293.6 87.7, 296.6 88.6"/><path class="sk-l1" d="M295.4 87.9 C293.2 89.6, 291.4 90.2, 283.3 93.8 M296.2 87.9 C293.2 88.7, 290.9 89.9, 283.7 93.3"/><path class="sk-l1" d="M296.6 87.5 C294.1 86.7, 292.6 85.1, 285.6 79.9 M296.3 88.4 C294 86.5, 291.7 84.5, 285.8 79.9"/><path class="sk-f1" d="M310 63L370 63Q382 63 382 75L382 105Q382 117 370 117L310 117Q298 117 298 105L298 75Q298 63 310 63Z"/><path class="sk-l1" d="M310.3 64.7 C320 63.4, 333.2 64.8, 370.5 61.6 M309.1 63.2 C325.7 63.7, 340.8 62.8, 370 63 M370 63 C377.4 63.5, 383.1 66.1, 380 73.8 M370.8 62.4 C377.5 61, 384 66.8, 379.9 73.3 M383.5 75.4 C380.3 85.5, 380.1 98.4, 382.3 106.9 M381.8 76 C382.5 82, 382.5 89, 382.2 105.4 M382 105 C381.9 113.4, 379.2 119, 369.3 115.4 M382.6 103.9 C382.6 114.7, 376.3 118.4, 368.5 116.3 M371.2 116.5 C354.5 117.9, 338.1 116.2, 312.2 116.3 M370.3 117.9 C356.4 116.6, 343.4 117, 310.6 117.4 M310 117 C301.9 117.9, 299.9 113.1, 299.2 105.4 M308.5 115.6 C299.6 115.1, 296.6 113.1, 297.2 104.5 M296.9 103.8 C299.3 92.8, 296.1 82.5, 295.9 74.4 M298.9 104.9 C297.2 96.5, 298.3 85.5, 298.4 75.5 M298 75 C296.4 67.1, 303.3 64.9, 311.3 61.7 M296.6 73 C298.8 65.4, 304.5 61.9, 308.7 63.4 M310 63 C310 63, 310 63, 310 63 M310 63 C310 63, 310 63, 310 63"/><text class="sk-t sk-b" x="340" y="96.8" font-size="20" text-anchor="middle">step 2</text><path class="sk-l1" d="M383.3 91.4 C386.7 90.6, 390.1 92.9, 399.3 93.9 M383.7 90.6 C387.6 92.1, 391.1 91.5, 398.4 92.8"/><path class="sk-l1" d="M397.2 92.8 C396.2 93.3, 392.5 95.7, 385.6 97.9 M398 93.3 C394.1 94.6, 390.9 96.1, 386.4 97.9"/><path class="sk-l1" d="M398.3 92.4 C395.7 91.9, 393.8 88.9, 388 85.5 M398.1 93 C395 90.5, 391.2 87.6, 387.6 84.5"/><path class="sk-f1" d="M412 68L472 68Q484 68 484 80L484 110Q484 122 472 122L412 122Q400 122 400 110L400 80Q400 68 412 68Z"/><path class="sk-l1" d="M411.7 69.6 C425 68.5, 437.2 66, 473.4 68.3 M412.7 67.2 C432.5 68.1, 453.4 69.1, 471.7 66.9 M472 68 C481.4 66.4, 481.8 71.5, 483.6 79.1 M473.9 66.5 C480.1 67.9, 484.1 70.9, 483.7 80.3 M482.3 78.3 C482.8 87.2, 485.5 95.5, 482.2 111.8 M483.4 79.5 C482.7 86.9, 483.5 93.6, 483.1 110.9 M484 110 C483.1 116.3, 479.4 123.9, 471.8 123.5 M484.1 109.3 C484 116.1, 481.9 119.7, 474.3 123.5 M471.4 120.6 C447.6 124.2, 427.3 123.4, 414.1 123.3 M472.1 122.9 C451 122.9, 428.9 121.9, 410.9 123 M412 122 C406.1 124, 401.8 115.9, 400.9 108.4 M410.7 120.9 C403.3 122.1, 402.3 117.3, 399.8 110.2 M399.3 109.2 C398.3 97.9, 399.8 87.7, 399.4 81.4 M399.3 110.2 C399.2 99.5, 400 87.6, 400.9 79.6 M400 80 C400 69.9, 404.9 68.4, 411.5 69.9 M400.3 79.6 C400.2 70.8, 404.8 67.4, 414.5 69.4 M412 68 C412 68, 412 68, 412 68 M412 68 C412 68, 412 68, 412 68"/><text class="sk-t sk-b" x="442" y="101.8" font-size="20" text-anchor="middle">step 3</text><path class="sk-l1" d="M484.9 96.3 C487.7 96.3, 490.4 95.8, 498.8 97 M486.8 96.4 C490.7 96.7, 495.8 97.7, 500.1 98.6"/><path class="sk-l1" d="M500.6 97.7 C497.7 98.7, 495.2 99.6, 487.9 103.5 M499.7 97.9 C495.8 99.9, 491 101.7, 488.2 103.3"/><path class="sk-l1" d="M500.1 97.3 C498.7 95.6, 496.5 94.4, 490.3 89.6 M499.9 97.6 C498.1 96.1, 495.7 94.9, 490.3 89.9"/><path class="sk-f1" d="M514 73L574 73Q586 73 586 85L586 115Q586 127 574 127L514 127Q502 127 502 115L502 85Q502 73 514 73Z"/><path class="sk-l1" d="M513.1 74.4 C525.6 75.1, 536.7 73.1, 571.9 75 M514 73.3 C527.4 72.5, 542 73.2, 573.3 73.1 M574 73 C581 73.8, 584.9 77, 587.1 84.5 M572.5 75 C582.8 74.7, 584.2 74.9, 587.5 87.3 M585.6 85.7 C584.6 95, 585.7 109, 586.5 116.7 M585 85.2 C585.9 91.9, 587.4 100.4, 586.3 114.2 M586 115 C584.3 123.6, 584 128.9, 574.3 127.3 M585.5 114.6 C585.4 122.5, 582.5 126, 574.9 125.8 M576 129.1 C557.2 126.1, 540.4 126.2, 516.1 125.9 M573.8 127.8 C557.6 126.9, 538.3 126.8, 513.5 126.3 M514 127 C505.8 125.6, 503.7 123.2, 502.6 115.7 M512.9 126.2 C507 129, 503 121.5, 502.4 115.8 M501.7 114.5 C501.6 109, 503.5 100.5, 503 84 M502 115.5 C502.6 102.6, 500.9 91.9, 501.1 85.9 M502 85 C503.7 77.1, 506.6 71.8, 516.1 73.8 M504 86.1 C501.7 76.1, 505.1 72.9, 515.2 75.4 M514 73 C514 73, 514 73, 514 73 M514 73 C514 73, 514 73, 514 73"/><text class="sk-t sk-b" x="544" y="106.8" font-size="20" text-anchor="middle">step 4</text><path class="sk-l2" d="M153.8 90.3 C164.6 89.5, 170.6 87.9, 191.3 86.3 M156.4 89.5 C164.1 88.4, 173.7 87.5, 191.8 85.8"/><path class="sk-l2" d="M192.3 85.7 C189.6 87.4, 188.6 89.1, 181.9 93.4 M192.3 86.3 C189.5 88.5, 186.8 90.4, 181.8 93.7"/><path class="sk-l2" d="M191.9 85.3 C189.9 84.5, 186.9 84, 180.9 81 M191.6 86 C188.6 84.7, 185.1 82.7, 180.4 80.3"/><text class="sk-t sk-cbad" x="584" y="160" font-size="20" text-anchor="end">a changed model</text><text class="sk-t sk-c3" x="238" y="144" font-size="20" text-anchor="middle">same model</text><text class="sk-t sk-c4 sk-b" x="16" y="222" font-size="22" text-anchor="start">2. Two programs do the sums</text><path class="sk-f4" d="M28 244L254 244Q266 244 266 256L266 298Q266 310 254 310L28 310Q16 310 16 298L16 256Q16 244 28 244Z"/><path class="sk-l4" d="M26.7 245.1 C71.6 246.2, 119 244.8, 253 243.4 M27.5 243.4 C98.2 246.1, 168.4 246.4, 253.1 243.1 M254 244 C263 242.8, 266 248.4, 264.2 255.8 M253.5 245.1 C263.4 242.5, 267.4 250.1, 264.3 255.2 M266.8 254.6 C265.1 270.9, 264.7 284.1, 264.4 299.6 M266.8 256.9 C266.4 266, 266.4 277.3, 265.2 297.7 M266 298 C268 304.5, 262.2 311.8, 254.8 309 M265 298 C264.7 306.9, 261 310.3, 253.6 311.1 M254.2 311 C171.9 307.4, 90.2 308.3, 29.8 310.7 M253.6 310.7 C201.7 308.5, 149.4 309.1, 28 309.8 M28 310 C22 309.7, 17.5 304, 16.2 296.7 M27.2 309.5 C17.7 308.8, 15.7 303.6, 17 299.5 M16.1 297.8 C17 284.3, 14.9 272.5, 14.1 257 M16.6 298.8 C15.7 288.9, 15.8 278.3, 15.6 255.9 M16 256 C15 245.9, 20.3 245.7, 28.3 243.6 M15.3 254.3 C15.1 247.4, 22.4 244.4, 27.9 242.4 M28 244 C28 244, 28 244, 28 244 M28 244 C28 244, 28 244, 28 244"/><text class="sk-t sk-b" x="141" y="271" font-size="20" text-anchor="middle">inference program</text><text class="sk-t" x="141" y="296.6" font-size="20" text-anchor="middle">writes: chance 0.301</text><path class="sk-f1" d="M346 244L572 244Q584 244 584 256L584 298Q584 310 572 310L346 310Q334 310 334 298L334 256Q334 244 346 244Z"/><path class="sk-l1" d="M347.3 244.1 C391.2 247.4, 438.3 247.1, 572.2 245.7 M345.8 244.6 C422.4 242.3, 497 242.1, 571.5 244.8 M572 244 C579.3 242.3, 584.3 247.4, 582.6 257 M570.6 244.8 C577.8 244.3, 583.7 246, 582.7 254.4 M585.1 255.2 C585.5 266.6, 585.8 278.5, 585.2 299.6 M583.5 257.1 C584.5 266.1, 584.7 275.2, 584.1 298.9 M584 298 C583.6 307.3, 579.8 309.6, 572.9 310.9 M582.8 295.9 C585.1 308.5, 581.2 309.4, 573.8 310.4 M570.9 311.7 C483.9 309.5, 394.4 309.6, 347.8 311.1 M571.1 310.7 C512.1 309.4, 451.3 309.3, 345.2 309.9 M346 310 C336.1 312.1, 335.5 306.7, 333.1 296.1 M346.3 309.6 C336.1 308, 334.7 308.5, 336.4 297.1 M333.1 299 C332.8 288.5, 332 277.6, 332.4 257.5 M333.1 297.2 C334.3 282.5, 333.3 268.9, 333.2 256.8 M334 256 C333.4 246.5, 339.3 242, 348.1 245.5 M333.7 258 C332.9 246.2, 338.7 242, 344.3 245.1 M346 244 C346 244, 346 244, 346 244 M346 244 C346 244, 346 244, 346 244"/><text class="sk-t sk-b" x="459" y="271" font-size="20" text-anchor="middle">training program</text><text class="sk-t" x="459" y="296.6" font-size="20" text-anchor="middle">reads: chance 0.298</text><text class="sk-t sk-cbad sk-b" x="300" y="286" font-size="34" text-anchor="middle">≠</text><text class="sk-t" x="300" y="356" font-size="20" text-anchor="middle">same words, same weights, other numbers</text></svg><figcaption>First, the model changes while it works through one pile of answers. Second, the program that writes and the program that trains do not compute exactly the same chances. The two chances are our example.</figcaption></figure>

### Same weights, other numbers?

The first reason is easy to believe. The second is strange: how can two programs with the same weights disagree? Ask Python:

```python
(0.1 + 1e20) - 1e20     # 0.0
0.1 + (1e20 - 1e20)     # 0.1
```

A computer keeps only so many digits. Next to a huge number, 0.1 is rounded away. So the order of an addition changes the result. A model does a huge number of additions for each word. Three things can change how they round:

- **Batch size.** A server answers many people at once. [A study by Thinking Machines](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) names the changing batch size as the main reason why the same question gets different answers, even with no randomness.
- **Number format.** Weights and results are often kept in 16 bits or fewer. [Qi et al. (2025)](https://arxiv.org/abs/2510.26788) trace much of the mismatch to the rounding of one common 16-bit format.
- **Different code.** The writing program is built for speed, and the training program for gradients.

Each rounding error is tiny. But after many operations, the chance of a word can differ a lot. Qi et al. saw cases near 1 in one program and near 0 in the other. The Thinking Machines study also trained a model with RL. Without a correction for this mismatch, the reward collapsed partway.

## Put a bad answer away if it is too old {§3.1}

> [!PAPER] · §3.1 · page 8
> [![Mask negative sequences with a large policy divergence](/img/papers/deepseek-v32/p7-mask-idea.png)](/img/papers/deepseek-v32/p7-mask-idea.png)
>
> **What it says:** "we mask negative sequences that introduce significant policy divergence", measured between the sampling policy and the current one.
>
> **What it means:**
>
> A sequence is one whole answer. Two forces act on each of its tokens. The **reward part** makes the token more or less likely. The **KL part** is the leash to a reference model, from [the last page](v32-the-kl-fix.md).
>
> To mask an answer means to switch off its reward part, for all its tokens. This happens only if two things are true: it was a bad answer, and the model has moved far away from it.

<figure class="fig"><svg viewBox="0 0 690 262" role="img" aria-label="A flow chart. An answer is masked only if its advantage is below zero and its drift is above the limit. Every other answer keeps mask 1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Which answers stay in the lesson?</text><rect class="box" x="20.0" y="60.0" width="150.0" height="60.0" rx="8"/><text class="t-node" x="95.0" y="87.0" text-anchor="middle">one answer</text><text class="t-muted" x="95.0" y="105.0" text-anchor="middle">all its tokens</text><line class="path" x1="170.0" y1="90.0" x2="206.0" y2="90.0" marker-end="url(#ah-on)"/><rect class="box-1" x="210.0" y="60.0" width="190.0" height="60.0" rx="8"/><text class="t-node" x="305.0" y="87.0" text-anchor="middle">was it a bad answer?</text><text class="t-muted" x="305.0" y="105.0" text-anchor="middle">advantage below 0</text><line class="path" x1="400.0" y1="90.0" x2="446.0" y2="90.0" marker-end="url(#ah-on)"/><text class="t-note" x="423.0" y="80.0" text-anchor="middle">yes</text><rect class="box-2" x="450.0" y="60.0" width="220.0" height="60.0" rx="8"/><text class="t-node" x="560.0" y="87.0" text-anchor="middle">has the model moved away?</text><text class="t-muted" x="560.0" y="105.0" text-anchor="middle">drift above the limit</text><line class="path" x1="560.0" y1="120.0" x2="560.0" y2="176.0" marker-end="url(#ah-on)"/><text class="t-note" x="572.0" y="152.0" text-anchor="start">yes</text><rect class="box-on" x="450.0" y="180.0" width="220.0" height="60.0" rx="8"/><text class="t-node" x="560.0" y="207.0" text-anchor="middle">mask 0</text><text class="t-muted" x="560.0" y="225.0" text-anchor="middle">reward part off, KL stays</text><rect class="box-3" x="210.0" y="180.0" width="190.0" height="60.0" rx="8"/><text class="t-node" x="305.0" y="207.0" text-anchor="middle">mask 1</text><text class="t-muted" x="305.0" y="225.0" text-anchor="middle">it teaches as before</text><line class="path" x1="305.0" y1="120.0" x2="305.0" y2="176.0" marker-end="url(#ah-on)"/><text class="t-note" x="317.0" y="152.0" text-anchor="start">no</text><line class="path" x1="480.0" y1="120.0" x2="392.0" y2="176.0" marker-end="url(#ah-on)"/><text class="t-note" x="450.0" y="152.0" text-anchor="start">no</text></svg><figcaption>Only an answer that is both bad and far away is masked.</figcaption></figure>

## Three answers by hand

Ask the model three times: "Where is the silver key?" Each answer has two tokens, and only A is right. A gets the mark 0.75, because it loses a little for its length. B and C get 0. The mean is $$0.75/3 = 0.25$$, and the advantage is the mark minus the mean.

| Answer | Advantage | Old chances | New chances | New / old |
|---|---|---|---|---|
| A, "blue teapot" | +0.50 | 0.25, 0.4 | 0.20, 0.25 | 0.8, 0.625 |
| B, "my cup" | -0.25 | 0.125, 0.8 | 0.12, 0.8 | 0.96, 1 |
| C, "a drawer" | -0.25 | 0.5, 0.2 | 0.1, 0.4 | 0.2, 2 |

The second chance is the chance of the second word **after** the first one. Other first words take the rest of the chance. We say that an advantage below 0 is a "bad" answer: worse than its group.

How far has the model moved from an answer? For this question we turn the fraction around. Take C:

| Token of C | Old | New | New / old, for the reward | Old / new, for the distance |
|---|---|---|---|---|
| a | 0.5 | 0.1 | 0.2 | 5 |
| drawer | 0.2 | 0.4 | 2 | 0.5 |

The model now starts with "a" five times less often. But after "a", it says "drawer" twice as often. Take the logarithm of old / new for each token, and average. We call the result the **drift** of the answer. If each token is now half as likely, the drift is $$\log 2 = 0.69$$. If nothing changed, it is 0.

Say that the limit is 0.1:

1. **C**: $$(\log 5 + \log 0.5)/2 = (1.609 - 0.693)/2 = 0.458$$. It is bad and far away, so it is **masked**.
2. **B**: $$(0.041 + 0)/2 = 0.020$$. It is bad, but the model would still say it. It **stays**.
3. **A**: $$(0.223 + 0.470)/2 = 0.347$$. It is far away, but it is a good answer. It **stays**.

The same three answers, with the limit as a glass plate:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_v32_drift"></div><figcaption>Each bar is log(old / new) for one token. The two bars of an answer melt into their average, the drift. An answer turns grey only if it is bad and its drift is above the plate. Raise the limit to 0.5 and nothing is masked. With the drift alone, the good answer A is lost too.</figcaption></figure>

You can run the whole rule:

```python
import math

def drift(old, new):
    return sum(math.log(o / n) for o, n in zip(old, new)) / len(old)

def mask(adv, old, new, limit):
    return 0 if adv < 0 and drift(old, new) > limit else 1   # both conditions, or the answer stays

print(drift([0.5, 0.2], [0.1, 0.4]))                 # answer C: 0.458
print(mask(-0.25, [0.5, 0.2], [0.1, 0.4], 0.1))      # 0
```

> [!TIP] Try it yourself
> Change the limit in the last line from 0.1 to 0.5. Say what you expect before you run it.

## Equation 9: the same rule in symbols {§3.1}

$$
M_{i,t} = \begin{cases} 0 & \text{if } \hat{A}_{i,t} < 0 \ \text{ and } \ \dfrac{1}{|o_i|}\displaystyle\sum_{t=1}^{|o_i|} \log\dfrac{\pi_{old}(o_{i,t})}{\pi_\theta(o_{i,t})} > \delta \\[2mm] 1 & \text{otherwise} \end{cases}
$$

We left out "after the question and the earlier words" to keep the line short.

| Symbol | Meaning | For answer C |
|---|---|---|
| $$M_{i,t}$$ | the mask, the same for all tokens $$t$$ of answer $$i$$ | 0 |
| $$\hat{A}_{i,t}$$ | the advantage | -0.25 |
| $$\lvert o_i \rvert$$ | the number of tokens in the answer | 2 |
| $$\pi_{old}$$ | the chance of the token when it was written | 0.5, 0.2 |
| $$\pi_\theta$$ | the chance of the token now | 0.1, 0.4 |
| $$\delta$$ | the limit, a number that the engineers choose | 0.1 |

> [!PAPER] · §3.1, Equation 9 · page 8
> [![Equation 9 and the note on the sampling probability](/img/papers/deepseek-v32/p7-equation9.png)](/img/papers/deepseek-v32/p7-equation9.png)
>
> **What it says:** Here $$\pi_{old}$$ is the "sampling probability directly returned by the inference framework", so the drift covers "both sources of off-policyness".
>
> **What it means:**
>
> This is a small and clever choice. They could ask the training program for the old chances. But then the rounding differences would be hidden. By saving the number that the writing program really used, one measure catches both problems: old answers and different software.

The paper does not give a value for $$\delta$$.

<details><summary>Where does the drift come from? It is built from KL estimates</summary>

It is Schulman's simplest estimate, $$k_1$$, for the pair $$\mathrm{KL}(\pi_{old} \,\|\, \pi_\theta)$$. Do not mix it up with the leash, which compares the new model with the **reference**.

At one fixed place in the text, average log(old / new) over words from the old model. In the long run, the result is exactly the KL for the next word. Equation 9 averages such values over one answer. This is not the KL between whole answers: for that, you add up the logs of an answer and do not divide by its length.

There is a second reason for care. The model has already learned from other answers of the same batch, and in our test below from these very answers. Read the drift as an alarm, not as an exact distance.

One answer can have a negative drift: the model now likes it more. Such an answer is never masked.

The open library [TRL](https://github.com/huggingface/trl) has this rule too. It is off by default, and its notes name 0.5 as an example limit.

</details>

## Equation 8: what the mask changes {§3.1}

In short, each token now counts as:

$$
\text{reward part} \times M \;-\; \text{KL part}
$$

> [!PAPER] · §3.1, Equation 8 · page 8
> [![Equation 8: the GRPO objective with the mask M](/img/papers/deepseek-v32/p7-equation8.png)](/img/papers/deepseek-v32/p7-equation8.png)
>
> **What it says:** "we introduce a binary mask" $$M$$ "into the GRPO loss".
>
> **What it means:**
>
> Put your finger on $$M$$. It is the only new symbol. It multiplies the reward part and not the KL part. So the marks of a masked answer no longer push its tokens, but the leash still holds. Its mark also stays in the group mean.

$$
\mathcal{J}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Big(\min\big(r_{i,t}\hat{A}_{i,t},\ \mathrm{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat{A}_{i,t}\big)\, M_{i,t} - \beta\, \mathbb{D}_{KL}\Big)\right]
$$

The rest is [Equation 5](part-6-grpo-and-the-kl-fix.md#equation-5-whole). $$\mathbb{E}$$ averages over questions and their groups, $$G$$ is the number of answers, and $$r$$ is new chance / old chance. The clip limits one copy of $$r$$ to the range from $$1-\varepsilon$$ to $$1+\varepsilon$$, and the other copy stays free. $$\beta$$ sets the strength of the KL part.

Work out the reward part of C, with $$\varepsilon = 0.2$$:

1. The first ratio is 0.2. Plain: $$0.2 \times (-0.25) = -0.05$$. Clipped to 0.8: $$-0.20$$. The min takes $$-0.20$$.
2. The second ratio is 2. Plain: $$2 \times (-0.25) = -0.50$$. Clipped to 1.2: $$-0.30$$. The min takes $$-0.50$$.
3. The average is $$-0.3500$$. The mask turns it into 0.

In the same way, A gives 0.3563 and B gives $$-0.2450$$. Without the mask, the group gives $$(0.3563 - 0.2450 - 0.3500)/3 = -0.0796$$. With it, the group gives $$+0.0371$$. We still divide by 3.

[![Terminal: drift and mask for the three answers, and the size of the push for several ratios](/img/papers/deepseek-v32/v32_part7_mask-run.png)](/img/papers/deepseek-v32/v32_part7_mask-run.png)

## Why only the bad ones?

> [!PAPER] · §3.1 · page 8
> [![Only negative sequences are masked: learn from your own mistakes](/img/papers/deepseek-v32/p7-only-negative.png)](/img/papers/deepseek-v32/p7-only-negative.png)
>
> **What it says:** "the model benefits the most by learning from its own mistakes", but "highly off-policy negative samples can be detrimental". The mask helps "in certain training scenarios".
>
> **What it means:**
>
> A mistake that you still make is a good lesson. A mistake that you no longer make is noise. The authors call this an intuition, and they show no plot. So let us look for a reason in the equation.

Take one token and ask how hard the reward part pushes it. The **push** is the slope of the reward part when the logarithm of the token's chance changes. Inside the limits this slope is $$r \times \hat{A}$$. Where the clip holds, it is 0. For an advantage of size 1:

<figure class="fig"><svg viewBox="0 0 680 322" role="img" aria-label="Two small graphs. For a good answer the push grows with the ratio up to 1.2 and is then zero. For a bad answer it is zero below ratio 0.8 and then grows without a limit. The curves are for an advantage of size 1. Two dots show the ratios of answer C: a at ratio 0.2 with no push, and drawer at ratio 2 with a push of 2. With the real advantage of C, -0.25, the sizes are 0 and 0.5."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Size of the push on one token, for an advantage of size 1</text><text class="t-strong" x="179.0" y="48.0" text-anchor="middle">good answer</text><line class="grid" x1="54" y1="272.0" x2="304" y2="272.0"/><text class="t-tick" x="46.0" y="276.0" text-anchor="end">0</text><line class="grid" x1="54" y1="202.0" x2="304" y2="202.0"/><text class="t-tick" x="46.0" y="206.0" text-anchor="end">1</text><line class="grid" x1="54" y1="132.0" x2="304" y2="132.0"/><text class="t-tick" x="46.0" y="136.0" text-anchor="end">2</text><line class="grid" x1="54" y1="62.0" x2="304" y2="62.0"/><text class="t-tick" x="46.0" y="66.0" text-anchor="end">3</text><line class="axis" x1="54" y1="272" x2="304" y2="272"/><text class="t-tick" x="54.0" y="292.0" text-anchor="middle">0</text><text class="t-tick" x="154.0" y="292.0" text-anchor="middle">1.2</text><text class="t-tick" x="220.7" y="292.0" text-anchor="middle">2</text><text class="t-tick" x="304.0" y="292.0" text-anchor="middle">3</text><polyline class="l1" points="54.0,272.0 154.0,188.0"/><polyline class="l1" points="154.0,272.0 304.0,272.0"/><text class="t-note" x="229.0" y="256.6" text-anchor="middle">no push after 1.2</text><text class="t-tick" x="179.0" y="314.0" text-anchor="middle">ratio: new chance / old chance</text><text class="t-strong" x="515.0" y="48.0" text-anchor="middle">bad answer</text><line class="grid" x1="390" y1="272.0" x2="640" y2="272.0"/><text class="t-tick" x="382.0" y="276.0" text-anchor="end">0</text><line class="grid" x1="390" y1="202.0" x2="640" y2="202.0"/><text class="t-tick" x="382.0" y="206.0" text-anchor="end">1</text><line class="grid" x1="390" y1="132.0" x2="640" y2="132.0"/><text class="t-tick" x="382.0" y="136.0" text-anchor="end">2</text><line class="grid" x1="390" y1="62.0" x2="640" y2="62.0"/><text class="t-tick" x="382.0" y="66.0" text-anchor="end">3</text><line class="axis" x1="390" y1="272" x2="640" y2="272"/><text class="t-tick" x="390.0" y="292.0" text-anchor="middle">0</text><text class="t-tick" x="456.7" y="292.0" text-anchor="middle">0.8</text><text class="t-tick" x="556.7" y="292.0" text-anchor="middle">2</text><text class="t-tick" x="640.0" y="292.0" text-anchor="middle">3</text><polyline class="l2" points="390.0,272.0 456.7,272.0"/><polyline class="l2" points="456.7,216.0 640.0,62.0"/><text class="t-note" x="573.3" y="79.5" text-anchor="end">no limit</text><text class="t-tick" x="515.0" y="314.0" text-anchor="middle">ratio: new chance / old chance</text><circle class="s2 ring" cx="406.7" cy="272.0" r="6"/><text class="t-strong" x="406.7" y="260.0" text-anchor="middle">"a"</text><circle class="s2 ring" cx="556.7" cy="132.0" r="6"/><text class="t-strong" x="568.7" y="146.0" text-anchor="start">"drawer"</text></svg><figcaption>The size of the push. For a good answer it stops at a ratio of 1.2. For a bad answer it starts at 0.8 and grows without a limit. The two dots are the ratios of answer C, drawn for an advantage of -1.</figcaption></figure>

- **Good answer:** the push is at most 1.2. An old good answer can only push gently, and it pulls the model **back** to something that worked.
- **Bad answer:** the push grows with the ratio. At ratio 10 its size is 10.

Look at C again. Its advantage is -0.25, so each push is a quarter of the picture. The clip already stops the push on "a", with ratio 0.2. But "drawer" has ratio 2, so its push has size $$2 \times 0.25 = 0.5$$. That is twice as hard as for a fresh token.

The model now likes that word more, perhaps for good reasons. The mask turns this push into 0. This is our reading of the equation, not the paper's.

But the mask is no guarantee. Take a bad answer with ratios 0.2 and 10. The second change is larger than the first, so the drift is $$-\log(0.2 \times 10)/2 = -0.35$$. It is not masked, and for an advantage of -1 its second token still gets a push of size 10.

There is a second asymmetry. A good answer says "go there", and that is one place. A bad answer only says "not there", and the chance must go somewhere, anywhere.

## Watch it happen on a small model

Does drift really grow during training, and for which answers? We ran a tiny GRPO lesson with Qwen2.5-0.5B-Instruct. It wrote 64 answers to eight sums such as "17 + 26 - 9", eight for each. Then it took 48 update steps: six rounds through the same answers. There was no KL part, so the leash was off.

We computed the old chances again from the finished answers, with the first weights. So this test shows only the drift from learning, not the difference between two programs.

Of the 64 answers, 14 were good and 34 were bad. The other 16 came from groups where every answer was wrong, so their advantage is 0 and they teach nothing.

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Drift of Equation 9 while one batch of answers is used again and again. Averages: step 0: good answers 0.000, bad answers 0.000; step 8: good answers -0.036, bad answers 0.088; step 16: good answers -0.040, bad answers 0.123; step 24: good answers -0.044, bad answers 0.169; step 32: good answers -0.048, bad answers 0.169; step 40: good answers -0.052, bad answers 0.175; step 48: good answers -0.049, bad answers 0.188."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="530" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">-0.10</text><line class="grid" x1="64" y1="238.3" x2="530" y2="238.3"/><text class="t-tick" x="56.0" y="242.3" text-anchor="end">-0.05</text><line class="grid" x1="64" y1="196.7" x2="530" y2="196.7"/><text class="t-tick" x="56.0" y="200.7" text-anchor="end">0.00</text><line class="grid" x1="64" y1="155.0" x2="530" y2="155.0"/><text class="t-tick" x="56.0" y="159.0" text-anchor="end">0.05</text><line class="grid" x1="64" y1="113.3" x2="530" y2="113.3"/><text class="t-tick" x="56.0" y="117.3" text-anchor="end">0.10</text><line class="grid" x1="64" y1="71.7" x2="530" y2="71.7"/><text class="t-tick" x="56.0" y="75.7" text-anchor="end">0.15</text><line class="grid" x1="64" y1="30.0" x2="530" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">0.20</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">0</text><text class="t-tick" x="141.7" y="300.0" text-anchor="middle">8</text><text class="t-tick" x="219.3" y="300.0" text-anchor="middle">16</text><text class="t-tick" x="297.0" y="300.0" text-anchor="middle">24</text><text class="t-tick" x="374.7" y="300.0" text-anchor="middle">32</text><text class="t-tick" x="452.3" y="300.0" text-anchor="middle">40</text><text class="t-tick" x="530.0" y="300.0" text-anchor="middle">48</text><line class="axis" x1="64" y1="280" x2="530" y2="280"/><polyline class="l2" points="64.0,196.7 141.7,123.2 219.3,93.8 297.0,56.0 374.7,55.8 452.3,50.8 530.0,40.2"/><g class="mark"><title>bad answers, 0: 0.00</title><circle class="s2 ring" cx="64.0" cy="196.7" r="5"/></g><g class="mark"><title>bad answers, 8: 0.09</title><circle class="s2 ring" cx="141.7" cy="123.2" r="5"/></g><g class="mark"><title>bad answers, 16: 0.12</title><circle class="s2 ring" cx="219.3" cy="93.8" r="5"/></g><g class="mark"><title>bad answers, 24: 0.17</title><circle class="s2 ring" cx="297.0" cy="56.0" r="5"/></g><g class="mark"><title>bad answers, 32: 0.17</title><circle class="s2 ring" cx="374.7" cy="55.8" r="5"/></g><g class="mark"><title>bad answers, 40: 0.18</title><circle class="s2 ring" cx="452.3" cy="50.8" r="5"/></g><g class="mark"><title>bad answers, 48: 0.19</title><circle class="s2 ring" cx="530.0" cy="40.2" r="5"/></g><polyline class="l1" points="64.0,196.7 141.7,226.6 219.3,230.0 297.0,232.9 374.7,237.0 452.3,240.0 530.0,237.3"/><g class="mark"><title>good answers, 0: 0.00</title><circle class="s1 ring" cx="64.0" cy="196.7" r="5"/></g><g class="mark"><title>good answers, 8: -0.04</title><circle class="s1 ring" cx="141.7" cy="226.6" r="5"/></g><g class="mark"><title>good answers, 16: -0.04</title><circle class="s1 ring" cx="219.3" cy="230.0" r="5"/></g><g class="mark"><title>good answers, 24: -0.04</title><circle class="s1 ring" cx="297.0" cy="232.9" r="5"/></g><g class="mark"><title>good answers, 32: -0.05</title><circle class="s1 ring" cx="374.7" cy="237.0" r="5"/></g><g class="mark"><title>good answers, 40: -0.05</title><circle class="s1 ring" cx="452.3" cy="240.0" r="5"/></g><g class="mark"><title>good answers, 48: -0.05</title><circle class="s1 ring" cx="530.0" cy="237.3" r="5"/></g><line class="grid" x1="536.0" y1="40.2" x2="546.0" y2="40.2"/><rect class="s2" x="550.0" y="35.2" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="44.2" text-anchor="start">bad answers: 0.19</text><line class="grid" x1="536.0" y1="237.3" x2="546.0" y2="237.3"/><rect class="s1" x="550.0" y="232.3" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="241.3" text-anchor="start">good answers: -0.05</text><text class="t-tick" x="297.0" y="320.0" text-anchor="middle">update steps on the same answers</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">drift</text></svg><figcaption>Averages without the mask. The bad answers drift away. The good ones become slightly more likely, so their average drift falls below zero.</figcaption></figure>

On average the bad answers drift away, to 0.188, and the good ones do not: they end at -0.049. That fits the rule: the lesson itself drives the bad answers off. At the end, 27 of the 34 bad answers had a drift above 0.05. Then we started again from the first weights, with the same answers and the mask on, $$\delta = 0.05$$:

| After 48 steps | Average drift of the bad answers |
|---|---|
| mask off | 0.188 |
| mask on | 0.289 |

The same answer can be masked in several rounds. In total, 151 of 204 bad answers shown to the model were skipped. Yet the drift did **not** get smaller. It got larger.

That is a useful surprise. The mask is not a leash. It stops listening to an old answer, but the other answers keep moving the model. Its job is to keep bad lessons out, not to keep the model near.

<details><summary>The full output</summary>

[![Terminal: drift of good and bad answers over 48 steps, without and with the mask](/img/papers/deepseek-v32/v32_part7_drift-run.png)](/img/papers/deepseek-v32/v32_part7_drift-run.png)

</details>

> [!NOTE] What this test does not show
> This is one run with one small model and a learning rate of 2e-7. We did not measure stability, or the quality of new answers. So we cannot confirm the paper's claim about stability. We also went through the same answers six times, to make the drift visible. R1-Zero did it [once](/papers/deepseek-r1/r1-the-group-baseline-and-the-code).

> [!WARNING] A common mistake
> Do not mask every answer that drifted. Answer A drifted a lot, and it is the best teacher in the group. The rule needs **both** conditions.

> [!TAKEAWAYS]
> - Answers are off-policy for two reasons: the model changes while it works through one batch, and the writing program rounds differently from the training program.
> - Drift is the average of log(old chance / new chance) over one answer.
> - Equation 9 masks an answer only if it is bad **and** its drift is above $$\delta$$.
> - Equation 8 multiplies the reward part by the mask. The KL leash stays, if one is used, and the mark still counts in the group mean.
> - Bad answers are the risky ones: their push grows with the ratio, without a limit. A good answer gets no push above the ratio $$1 + \varepsilon$$.

## Check yourself

<details><summary>Why is the old chance taken from the writing program?</summary>

Then the drift also contains the rounding differences between the two programs, not only the change of the weights.

</details>

<details><summary>An answer has advantage -0.25 and drift -0.3. Is it masked?</summary>

No. The drift is not above the limit. The new model likes this bad answer even more than before, so the lesson is still needed.

</details>

<details><summary>With a limit of 0.5, which of A, B and C is masked?</summary>

None. The drift of C is 0.458, which is below 0.5. This is the answer to the exercise.

</details>

<details><summary>What still acts on a masked answer?</summary>

The KL part, if $$\beta$$ is above 0. The mask multiplies only the reward part. And its mark still counts in the group mean.

</details>

The mask treats the damage after the two programs disagree. Can we make them disagree less? DeepSeek has two tricks for that, and [the next page](v32-keep-routing-and-mask.md) tests both.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 724" role="group" aria-label="Mind map: Old answers"><path class="sk-f0" d="M264 322L336 322Q352 322 352 338L352 386Q352 402 336 402L264 402Q248 402 248 386L248 338Q248 322 264 322Z"/><path class="sk-l0" d="M264.3 320.1 C280.5 320.1, 294.3 321.2, 337 321.4 M263.6 320.9 C279.2 321.2, 293.2 322.5, 337.1 322.3 M336 322 C347.4 323.3, 350.6 328.3, 352.7 336.3 M335.3 319.8 C346 322, 352 329.3, 353 336 M351.2 338.1 C353.7 350.2, 354 363.4, 354.1 387.8 M352.2 338 C350.9 351.8, 352.2 367.3, 351.4 386.2 M352 386 C352.7 394.5, 344.7 401.7, 336.2 400.4 M351.6 387.7 C354.1 394.5, 345 401.9, 334.7 401.5 M335.2 403.2 C318.4 401, 298.6 402, 266.1 400.4 M336.4 402.8 C318.3 403.4, 298.8 402, 264.5 401.1 M264 402 C252.6 402.6, 249.7 398.5, 249.7 387.2 M266.2 401.1 C253.9 399.7, 248.1 395.3, 247 384.1 M248.7 384.3 C249.8 371.4, 250.6 361.9, 248.6 336.5 M247.3 385.9 C247.9 371.3, 247.4 359.2, 247.6 338 M248 338 C249.3 326.9, 252.9 320.1, 264.4 320.9 M249.6 339.9 C247.8 327.6, 254.1 324.3, 261.7 321.7 M264 322 C264 322, 264 322, 264 322 M264 322 C264 322, 264 322, 264 322"/><text class="sk-t sk-b" x="300" y="356.1" font-size="19.5" text-anchor="middle">Old</text><text class="sk-t sk-b" x="300" y="381.1" font-size="19.5" text-anchor="middle">answers</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="171.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 342.0C242 342.0 242 28.5 236 28.5"/><path class="sk-l1" d="M248 343.6C242 343.6 242 30.1 236 30.1"/><path class="sk-f1" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l1" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">Why off-policy?</text><g class="mm-n"><path class="sk-l1" d="M7.9 54.9 C6.9 74.6, 9.2 98, 6.6 166.3 M6.8 52 C6.3 94, 5.4 137.1, 7.4 163.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">one pile of answers,</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">many steps</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">two programs round</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">in different ways</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="230.0" width="234" height="205.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 362.0C242 362.0 242 250.5 236 250.5"/><path class="sk-l2" d="M248 363.6C242 363.6 242 252.1 236 252.1"/><path class="sk-f2" d="M11 230L223 230Q233 230 233 240L233 261Q233 271 223 271L11 271Q1 271 1 261L1 240Q1 230 11 230Z"/><path class="sk-l2" d="M10.7 230.7 C54.5 229, 94.8 230.8, 223.8 229.5 M11.2 230.4 C94.1 229.6, 178 230.5, 223.8 230.8 M223 230 C229.8 232, 233.3 235.4, 234.3 239.7 M222 230.1 C229.9 227.9, 235.1 235.1, 234.6 240.7 M233.6 238.7 C233.8 247, 231.4 256.4, 233.8 263 M232 240.5 C233.5 248.1, 232.9 256.6, 232.9 259.9 M233 261 C231.3 268.5, 227.8 270.8, 221.9 272.6 M234 261.8 C231.6 269.6, 231.5 270.2, 225.1 272.3 M224.3 272.1 C177.5 272.1, 132.9 272.9, 12.9 269.1 M223 271.9 C157.7 270.2, 91.6 270.9, 10.2 271.1 M11 271 C2.6 269, 3 268.3, 1.4 263 M10.4 269.4 C5.7 271.5, 1.8 268.4, 1.1 262.5 M2.9 260.7 C-0.9 254.7, 1.1 251.5, 2.2 237.9 M1.9 261.2 C1.5 252.8, 1.8 244.7, 0.5 240.1 M1 240 C2.5 231.7, 2.5 229.8, 11.4 231.8 M2.7 240.2 C2.2 235.3, 6.8 231.1, 9.4 232.2 M11 230 C11 230, 11 230, 11 230 M11 230 C11 230, 11 230, 11 230"/><text class="sk-t sk-b" x="117" y="257.1" font-size="19.5" text-anchor="middle">What is drift?</text><g class="mm-n"><path class="sk-l2" d="M5.4 274.6 C7 306, 8.8 334.2, 4.9 423.1 M7.6 274.6 C7.7 305.2, 8.2 336.7, 6.1 421.6"/><text class="sk-t" x="20" y="300" font-size="19.5" text-anchor="start">average of log(old ÷</text><text class="sk-t" x="20" y="325" font-size="19.5" text-anchor="start">new) over one answer</text><text class="sk-t" x="20" y="359" font-size="19.5" text-anchor="start">0 if nothing changed</text><text class="sk-t" x="20" y="393" font-size="19.5" text-anchor="start">0.69 if each token is</text><text class="sk-t" x="20" y="418" font-size="19.5" text-anchor="start">half as likely</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="486.0" width="234" height="230.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 382.0C242 382.0 242 506.5 236 506.5"/><path class="sk-lbad" d="M248 383.6C242 383.6 242 508.1 236 508.1"/><path class="sk-fbad" d="M11 486L223 486Q233 486 233 496L233 517Q233 527 223 527L11 527Q1 527 1 517L1 496Q1 486 11 486Z"/><path class="sk-lbad" d="M12.4 484.6 C53.9 486.2, 97.6 486.4, 222.3 486.3 M11.8 486.9 C61.6 485.1, 111.5 484.8, 222.6 486.3 M223 486 C230.8 487, 233.8 489.4, 235 498 M224.7 485.7 C227.7 487.3, 231.6 488.1, 235.5 495.1 M234.2 495.8 C233.4 501.8, 232.5 507.1, 234.9 518.9 M234 496.8 C233.2 502, 233 508.1, 232.3 516.2 M233 517 C230.9 525.7, 231.3 526.8, 222.2 527.9 M233.7 518 C231.3 523.8, 230.8 529.4, 224.4 527 M221.6 525.8 C166.1 530.9, 114.2 530.2, 12.9 526 M223.8 527.8 C141.5 528, 61.4 527.2, 10.4 527.3 M11 527 C3.7 525.5, 2.9 525.4, -1 517.9 M12.7 525.6 C6.6 525.9, -1.3 524, -1.2 518.8 M0.9 519 C0 508.8, 0 501.6, 3 494.9 M1.2 516.2 C0.3 513.3, 0.5 508, 1.8 495.7 M1 496 C-1 488.8, 4.6 487.2, 10.5 487.2 M-0.9 494.8 C1.9 489, 3.4 487.3, 11.3 483.7 M11 486 C11 486, 11 486, 11 486 M11 486 C11 486, 11 486, 11 486"/><text class="sk-t sk-b" x="117" y="513.1" font-size="19.5" text-anchor="middle">When is it masked?</text><g class="mm-n"><path class="sk-lbad" d="M7.3 532.7 C2.8 565.2, 4 600.8, 7.5 700.6 M6.1 531.2 C7.9 575.7, 7.6 618.5, 7 702"/><text class="sk-t" x="20" y="556" font-size="19.5" text-anchor="start">a bad answer:</text><text class="sk-t" x="20" y="581" font-size="19.5" text-anchor="start">advantage below 0</text><text class="sk-t" x="20" y="615" font-size="19.5" text-anchor="start">and drift above the</text><text class="sk-t" x="20" y="640" font-size="19.5" text-anchor="start">limit</text><text class="sk-t" x="20" y="674" font-size="19.5" text-anchor="start">C: -0.25 and 0.458, so</text><text class="sk-t" x="20" y="699" font-size="19.5" text-anchor="start">mask 0</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="255.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 342.0C358 342.0 358 28.5 364 28.5"/><path class="sk-l3" d="M352 343.6C358 343.6 358 30.1 364 30.1"/><path class="sk-f3" d="M377 8L589 8Q599 8 599 18L599 39Q599 49 589 49L377 49Q367 49 367 39L367 18Q367 8 377 8Z"/><path class="sk-l3" d="M376.2 8.5 C419.3 5.6, 462.5 7.9, 590.6 9.1 M376.6 7.5 C435.6 9.5, 493.8 8.2, 589.4 7.8 M589 8 C597.8 8, 600.4 9.4, 597.4 18 M589 7.2 C596.6 7.7, 599.2 12.1, 597.3 15.6 M600.8 19 C599.7 22.5, 600.2 27.9, 597.7 40.9 M599.8 17 C598.3 26, 598.5 34, 600 38.4 M599 39 C600.9 44.4, 596.4 48.8, 588.4 49.3 M599.5 40.2 C596.9 43.9, 596.1 49.5, 589.7 47.6 M588.7 49.3 C524.6 47, 457.6 48.6, 378.9 48.8 M588.7 49.8 C535.6 50, 483.8 49.5, 376.7 49.5 M377 49 C370.8 48, 368.8 44.1, 367 38.9 M376.6 47.7 C368.4 51.4, 366.5 45.5, 367.7 41.2 M364.9 39 C366.4 33.2, 368.7 26.1, 365.3 17.9 M366.4 39.5 C366.8 33.4, 366.8 28.9, 366.9 17.2 M367 18 C365.8 12, 368.2 6.2, 375.6 8.6 M366 19.7 C367.7 13.7, 371.1 9.6, 379.2 6.2 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">What stays?</text><g class="mm-n"><path class="sk-l3" d="M370.8 52.4 C373.1 90.3, 369.4 133.4, 371.8 248.4 M372.9 53.8 C371.6 112, 372.7 170.6, 374 248.5"/><text class="sk-t" x="386" y="78" font-size="19.5" text-anchor="start">good answers, even</text><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">old ones</text><text class="sk-t" x="386" y="137" font-size="19.5" text-anchor="start">fresh mistakes: B,</text><text class="sk-t" x="386" y="162" font-size="19.5" text-anchor="start">drift 0.020</text><text class="sk-t" x="386" y="196" font-size="19.5" text-anchor="start">for all: the KL leash,</text><text class="sk-t" x="386" y="221" font-size="19.5" text-anchor="start">and the mark in the</text><text class="sk-t" x="386" y="246" font-size="19.5" text-anchor="start">mean</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="289.0" width="234" height="171.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 362.0C358 362.0 358 309.5 364 309.5"/><path class="sk-l4" d="M352 363.6C358 363.6 358 311.1 364 311.1"/><path class="sk-f4" d="M377 289L589 289Q599 289 599 299L599 320Q599 330 589 330L377 330Q367 330 367 320L367 299Q367 289 377 289Z"/><path class="sk-l4" d="M377.8 287.5 C418.6 292.8, 461.4 289.5, 589.1 290.8 M377.3 289 C445.5 288, 512.1 287.5, 588.3 288.3 M589 289 C594.4 288, 600.9 292.9, 598.2 297 M587.3 287.7 C594.4 287.1, 600.8 290.1, 598.2 300.1 M597 301.2 C599.9 306.5, 597.4 312.1, 598.8 321.8 M599.6 298.3 C599.6 304.8, 600.2 310.5, 599.5 319.7 M599 320 C600.5 326.6, 595.5 329.7, 588.7 329.7 M599.2 321.4 C596.6 328.2, 595.4 328.6, 589.1 332.2 M589.8 331.8 C513.2 326.9, 438.9 327, 378.9 330.7 M589.6 330.8 C521.4 330.9, 453.6 330.8, 376.9 330.7 M377 330 C371.8 329.5, 368.8 326.2, 369.1 318.9 M379 328.9 C369.2 330.8, 368.4 326.1, 365.4 322.5 M367.3 318 C367.3 316.6, 367.7 309.6, 366.1 299.9 M367.8 319.5 C367.9 314.7, 367.6 308.8, 366.1 299.9 M367 299 C366.6 294.1, 370.2 288.7, 379.1 289 M366.8 299.3 C367.4 292.3, 372.8 290.8, 376 287.7 M377 289 C377 289, 377 289, 377 289 M377 289 C377 289, 377 289, 377 289"/><text class="sk-t sk-b" x="483" y="316.1" font-size="19.5" text-anchor="middle">Why only bad ones?</text><g class="mm-n"><path class="sk-l4" d="M372.7 335.6 C373.6 357.1, 373.7 377, 374.4 446.3 M373.7 333.2 C372.1 372.3, 372.5 411.5, 372.7 444.9"/><text class="sk-t" x="386" y="359" font-size="19.5" text-anchor="start">good: no push above</text><text class="sk-t" x="386" y="384" font-size="19.5" text-anchor="start">ratio 1.2</text><text class="sk-t" x="386" y="418" font-size="19.5" text-anchor="start">bad: push grows with</text><text class="sk-t" x="386" y="443" font-size="19.5" text-anchor="start">the ratio, no limit</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="486.0" width="234" height="230.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 382.0C358 382.0 358 519.0 364 519.0"/><path class="sk-l0" d="M352 383.6C358 383.6 358 520.6 364 520.6"/><path class="sk-f0" d="M377 486L589 486Q599 486 599 496L599 542Q599 552 589 552L377 552Q367 552 367 542L367 496Q367 486 377 486Z"/><path class="sk-l0" d="M375.6 486.4 C418 487.1, 460.4 486, 587.6 484.7 M377.9 486.5 C453.4 487.5, 530.4 487.8, 589.1 486.8 M589 486 C595.4 483.9, 597.1 487.9, 598.9 496.3 M590 484.3 C597.2 487.6, 597.4 489.2, 599.1 495.5 M597.6 494.9 C600.3 507.5, 599.2 514.2, 600 543.8 M599.4 495.7 C598.8 513.7, 599.7 533.3, 599 541.9 M599 542 C600.1 549.7, 594.6 551.7, 588.9 551 M598.9 543.6 C601.4 548.4, 594.7 553.8, 588.4 552.9 M587.1 551.5 C548 551.7, 504.9 550.3, 378.9 553.6 M588.5 552.8 C507.1 552.8, 425.2 553.1, 377.2 553 M377 552 C368.5 552, 368.7 549.3, 366.7 539.9 M376.9 551 C370.1 551.3, 365.2 547.7, 368.2 539.8 M365.3 542.3 C367.5 528, 365.9 508.3, 366.8 497.9 M367 542.8 C366.9 530.2, 366.5 516.2, 367.4 496.5 M367 496 C367.5 487.8, 372.3 487.1, 378.3 485.4 M367.7 494.9 C367.1 486.9, 369.4 488, 377.9 485.2 M377 486 C377 486, 377 486, 377 486 M377 486 C377 486, 377 486, 377 486"/><text class="sk-t sk-b" x="483" y="513.1" font-size="19.5" text-anchor="middle">What did our run</text><text class="sk-t sk-b" x="483" y="538.1" font-size="19.5" text-anchor="middle">show?</text><g class="mm-n"><path class="sk-l0" d="M374.6 555.3 C373.4 584, 373 613.2, 372.7 703.2 M372.3 555.7 C375.7 611.7, 375.3 667.6, 373.6 702.6"/><text class="sk-t" x="386" y="581" font-size="19.5" text-anchor="start">average drift, bad</text><text class="sk-t" x="386" y="606" font-size="19.5" text-anchor="start">answers: 0.188</text><text class="sk-t" x="386" y="640" font-size="19.5" text-anchor="start">good answers: -0.049</text><text class="sk-t" x="386" y="674" font-size="19.5" text-anchor="start">the mask did not</text><text class="sk-t" x="386" y="699" font-size="19.5" text-anchor="start">lower the drift</text></g></g></svg><figcaption>The whole page: a bad answer that drifted past the limit loses its reward part. Its mark still counts in the mean.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the study on changing answers](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)


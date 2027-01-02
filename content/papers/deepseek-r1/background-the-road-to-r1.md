---
title: "The Road to R1"
label: "Background 1"
order: 1
description: "How a language model learns, how writing its steps helps it, and how it can learn from a score alone. Each idea with its equation and a small run you can check."
covers: "Radford et al. 2018, Wei et al. 2022, Wang et al. 2022, Williams 1992, Schulman et al. 2017 (§2.1)"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, rlhf, ppo, chain-of-thought, history]
---

The R1 paper introduces the algorithm, the rewards and the training template of R1-Zero in just two pages (5 and 6). Those pages assume that you know several earlier ideas. Our two background pages teach them in class order. Each main idea comes with its equation, and most come with a small run that you can check. This page goes from the first training loss to reinforcement learning. [The second page](r1-rlhf-and-ppo.md) goes from human feedback to the question that R1 asks.

The story has one question. A language model can write fluent text. How do you make it *think* before it answers, and how do you train that skill when nobody can show it good thinking?

<figure class="fig"><svg viewBox="0 0 770 304" role="img" aria-label="Timeline: PPO 2017, GPT-1 2018, chain of thought, self-consistency and InstructGPT 2022, process reward models 2023, DeepSeekMath with GRPO, OpenAI o1 and DeepSeek-V3 in 2024, and DeepSeek-R1 in January 2025."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="axis" x1="24.0" y1="150.0" x2="746.0" y2="150.0" marker-end="url(#ah)"/><circle class="s1" cx="50" cy="150" r="7"/><line class="grid" x1="50.0" y1="141.0" x2="50.0" y2="124.0"/><text class="t-title" x="50.0" y="52.0" text-anchor="middle">2017</text><text class="t-note" x="50.0" y="72.0" text-anchor="middle">PPO</text><text class="t-muted" x="50.0" y="92.0" text-anchor="middle">clipped policy</text><text class="t-muted" x="50.0" y="107.0" text-anchor="middle">updates</text><circle class="s1" cx="124" cy="150" r="7"/><line class="grid" x1="124.0" y1="159.0" x2="124.0" y2="176.0"/><text class="t-title" x="124.0" y="194.0" text-anchor="middle">2018</text><text class="t-note" x="124.0" y="214.0" text-anchor="middle">GPT-1</text><text class="t-muted" x="124.0" y="234.0" text-anchor="middle">pre-train, then</text><text class="t-muted" x="124.0" y="249.0" text-anchor="middle">fine-tune</text><circle class="s2" cx="198" cy="150" r="7"/><line class="grid" x1="198.0" y1="141.0" x2="198.0" y2="124.0"/><text class="t-title" x="198.0" y="52.0" text-anchor="middle">2022</text><text class="t-note" x="198.0" y="72.0" text-anchor="middle">Chain of thought</text><text class="t-muted" x="198.0" y="92.0" text-anchor="middle">write the steps</text><text class="t-muted" x="198.0" y="107.0" text-anchor="middle">before the answer</text><circle class="s2" cx="272" cy="150" r="7"/><line class="grid" x1="272.0" y1="159.0" x2="272.0" y2="176.0"/><text class="t-title" x="272.0" y="194.0" text-anchor="middle">2022</text><text class="t-note" x="272.0" y="214.0" text-anchor="middle">Self-consistency</text><text class="t-muted" x="272.0" y="234.0" text-anchor="middle">sample many,</text><text class="t-muted" x="272.0" y="249.0" text-anchor="middle">take the vote</text><circle class="s1" cx="346" cy="150" r="7"/><line class="grid" x1="346.0" y1="141.0" x2="346.0" y2="124.0"/><text class="t-title" x="346.0" y="52.0" text-anchor="middle">2022</text><text class="t-note" x="346.0" y="72.0" text-anchor="middle">InstructGPT</text><text class="t-muted" x="346.0" y="92.0" text-anchor="middle">SFT, reward model,</text><text class="t-muted" x="346.0" y="107.0" text-anchor="middle">PPO (RLHF)</text><circle class="s2" cx="420" cy="150" r="7"/><line class="grid" x1="420.0" y1="159.0" x2="420.0" y2="176.0"/><text class="t-title" x="420.0" y="194.0" text-anchor="middle">2023</text><text class="t-note" x="420.0" y="214.0" text-anchor="middle">Process rewards</text><text class="t-muted" x="420.0" y="234.0" text-anchor="middle">a score for</text><text class="t-muted" x="420.0" y="249.0" text-anchor="middle">every step</text><circle class="s3" cx="494" cy="150" r="7"/><line class="grid" x1="494.0" y1="141.0" x2="494.0" y2="124.0"/><text class="t-title" x="494.0" y="52.0" text-anchor="middle">Feb 2024</text><text class="t-note" x="494.0" y="72.0" text-anchor="middle">DeepSeekMath</text><text class="t-muted" x="494.0" y="92.0" text-anchor="middle">GRPO: PPO</text><text class="t-muted" x="494.0" y="107.0" text-anchor="middle">without a critic</text><circle class="s2" cx="568" cy="150" r="7"/><line class="grid" x1="568.0" y1="159.0" x2="568.0" y2="176.0"/><text class="t-title" x="568.0" y="194.0" text-anchor="middle">Sep 2024</text><text class="t-note" x="568.0" y="214.0" text-anchor="middle">OpenAI o1</text><text class="t-muted" x="568.0" y="234.0" text-anchor="middle">long thinking,</text><text class="t-muted" x="568.0" y="249.0" text-anchor="middle">method not public</text><circle class="s3" cx="642" cy="150" r="7"/><line class="grid" x1="642.0" y1="141.0" x2="642.0" y2="124.0"/><text class="t-title" x="642.0" y="52.0" text-anchor="middle">Dec 2024</text><text class="t-note" x="642.0" y="72.0" text-anchor="middle">DeepSeek-V3</text><text class="t-muted" x="642.0" y="92.0" text-anchor="middle">the base model</text><text class="t-muted" x="642.0" y="107.0" text-anchor="middle">for R1</text><circle class="s3" cx="716" cy="150" r="7"/><line class="grid" x1="716.0" y1="159.0" x2="716.0" y2="176.0"/><text class="t-title" x="716.0" y="194.0" text-anchor="middle">Jan 2025</text><text class="t-note" x="716.0" y="214.0" text-anchor="middle">DeepSeek-R1</text><text class="t-muted" x="716.0" y="234.0" text-anchor="middle">reasoning from</text><text class="t-muted" x="716.0" y="249.0" text-anchor="middle">RL with rules</text><rect class="s1" x="24" y="281" width="10" height="10" rx="2"/><text class="t-tick" x="40.0" y="290.0" text-anchor="start">training methods</text><rect class="s2" x="177.2" y="281" width="10" height="10" rx="2"/><text class="t-tick" x="193.2" y="290.0" text-anchor="start">reasoning and test time</text><rect class="s3" x="380.79999999999995" y="281" width="10" height="10" rx="2"/><text class="t-tick" x="396.8" y="290.0" text-anchor="start">DeepSeek</text></svg><figcaption>From 2017 to 2025. Training methods (PPO, GPT-1, InstructGPT) give the machinery. Chain of thought, voting, process rewards and o1 show that thinking helps. DeepSeek's own pieces (GRPO, V3) come last, and R1 puts them together.</figcaption></figure>

## How a language model learns

Every model on this page starts the same way. It reads a huge amount of text and learns one main skill: guess the next token. A **token** is a piece of text with a number: a word, a part of a word, a punctuation mark or a space. GPT-1 wrote this down in 2018, and this loss is still the core of pre-training. (DeepSeek-V3 adds a second loss, for the token after the next one.)

> [!PAPER] Radford et al. (2018), GPT-1 · §3.1 · page 3
> [![The GPT-1 pre-training objective: the sum over positions of the log probability of each token given the k tokens before it](/img/papers/deepseek-r1/pb-gpt1-loss.png)](/img/papers/deepseek-r1/pb-gpt1-loss.png)
>
> **What it says:** "we use a standard language modeling objective to maximize the following likelihood": $$L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)$$, "where k is the size of the context window".
>
> **What it means:**
>
> Cover a sentence with a card and slide the card one token to the right at a time. At each stop, the model says how likely each possible next token is. Then you show the real token, and the model scores the log of the probability that it gave to that token. Training changes the weights $$\Theta$$ to raise the total score.
>
> Nobody labels anything: the text is its own answer key. The result continues text very well, but nothing in this loss asks it to follow instructions.

We usually write the same idea as a loss that goes *down*, the **cross-entropy**. For a text of $$T$$ tokens:

$$
\mathcal{L} = -\frac{1}{T-1}\sum_{t=1}^{T-1} \log p_\theta(x_{t+1} \mid x_1, \dots, x_t)
$$

Read it from the right. $$p_\theta(x_{t+1} \mid x_1, \dots, x_t)$$ is the probability that the model, with weights $$\theta$$, gives to the token that really came next. The log of a probability is never above 0, so the minus sign makes each term 0 or more, and we take the mean. A perfect guess costs $$-\log 1 = 0$$.

A tiny example by hand. Say the model gives the three right tokens the probabilities 0.5, 0.25 and 0.9. The costs are $$-\log 0.5 = 0.693$$, $$-\log 0.25 = 1.386$$ and $$-\log 0.9 = 0.105$$. The loss is their mean, 0.728. The unsure middle guess costs the most.

This is GPT-1's Equation 1 with three changes. The minus sign turns "maximize" into "minimize". The mean replaces the sum, so that texts of different lengths can be compared. And we assume that the whole text fits in the context window.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="Three hidden words of a text. The model gives the right word a share of 0.5, 0.25 and 0.9. The costs are bars drawn to scale: 0.693, 1.386 and 0.105. Their mean is 0.728."><path class="sk-f0" d="M26 20L108 20Q120 20 120 32L120 66Q120 78 108 78L26 78Q14 78 14 66L14 32Q14 20 26 20Z"/><path class="sk-l0" d="M23.8 18.6 C44.3 20.8, 58.9 20.5, 106.3 18.6 M25.4 19.8 C53.6 20.7, 84 20.7, 107.9 19.2 M108 20 C115.1 18.6, 119.7 23.7, 120.5 33.7 M108.7 20.6 C118.4 19.5, 120.5 23.7, 120.7 34.2 M120 33.9 C120.6 44.4, 121.2 53.2, 119.6 68 M119.3 32.1 C119 41.6, 120.3 49.5, 120.4 66.9 M120 66 C118.6 73.7, 115.1 77.9, 106.7 80.2 M121.3 66.6 C118.9 72.7, 113.5 79, 105.7 75.7 M108.2 77.5 C79.1 79.4, 46.6 77.6, 28.2 79.3 M107 79 C88.6 77.6, 67.9 78, 27 77.8 M26 78 C19.6 79.8, 16 73.5, 12.3 64.6 M27.5 76.3 C18.5 80.1, 13 75.1, 16.3 67.2 M13.6 67.7 C16.1 53, 15.7 45.4, 14.4 33.3 M13.5 64.9 C13.4 52.7, 13.9 41.1, 14.3 32.6 M14 32 C14.7 25.7, 18.5 18.4, 27.3 18 M14.8 33.6 C15.5 23.3, 18.8 20.8, 27.6 21.7 M26 20 C26 20, 26 20, 26 20 M26 20 C26 20, 26 20, 26 20"/><text class="sk-t" x="67" y="55.8" font-size="20" text-anchor="middle">a word</text><path class="sk-f1" d="M162 20L264 20Q276 20 276 32L276 66Q276 78 264 78L162 78Q150 78 150 66L150 32Q150 20 162 20Z"/><path class="sk-l1 sk-hatch" d="M153 23 C153 23, 153 23, 153 23 M153 23 C153 23, 153 23, 153 23 M154 37.4 C155.6 34, 160.5 29.7, 165.6 23.8 M152.9 35.9 C157.2 32, 160.2 27.2, 165 23.4 M154 51.6 C157.4 44.7, 163.5 37.9, 176.3 21.4 M152.1 50.3 C161.3 39.1, 172.5 28.4, 177.3 22.2 M154.3 66.2 C167.6 49.8, 181.5 34.3, 187.1 24.3 M152.8 65 C167 50.3, 178.4 34.9, 189.3 23.7 M154 78.1 C170.2 61.8, 183.3 41.6, 200.6 21.2 M155.2 75.1 C165.3 65.9, 175 54.1, 201 23.4 M165.2 75.8 C178.8 63.3, 191.3 51.8, 214.3 25.2 M167.6 76.6 C178.6 63.8, 188.2 51.5, 211.7 23.4 M176.8 76.4 C192 62.2, 205.9 44.5, 225.4 21.1 M178.8 75.9 C189.8 63.6, 200.7 49, 223.6 21.9 M189 76.5 C198.3 64.1, 207.6 54.4, 236 21.1 M190.4 77.1 C206.4 57.4, 222.3 39.7, 236 23.4 M200.7 76.5 C211.5 67, 222.4 53.5, 250.4 24.4 M201.2 75.3 C218.3 56.5, 234.6 38.9, 249 21.8 M213.6 75.8 C231.3 58.6, 246.5 38.7, 258.5 24.3 M213.8 76.5 C225.8 61.9, 238.4 46.6, 259.6 24.4 M224.3 76.3 C235.1 61.6, 247.7 50.5, 270.7 21.6 M226 76.8 C237.7 65, 246.8 53.1, 272.5 22.6 M239.4 76.4 C249.7 65.9, 260.5 52.8, 280.5 28.3 M239.2 74.9 C246.5 65.3, 256.6 54.7, 279.5 27.7 M250 78.6 C257.9 66.1, 267.1 56.1, 279 42.7 M250.1 77.2 C260 65.5, 270.7 53.9, 278.6 43.4 M262.3 76.5 C267.6 73.4, 269.6 65.8, 279.5 54.5 M261.3 76.6 C267.9 69.5, 273 63, 278.3 55.7"/><path class="sk-l1" d="M161.7 20.7 C183.6 18.6, 201.7 20.7, 264.9 19.5 M162.2 20.4 C202 19.4, 242.9 20.4, 264.9 20.9 M264 20 C272.1 22, 276.3 26.1, 277.3 31.7 M263 20.1 C272.2 17.9, 278.1 25.7, 277.6 32.7 M276.6 30.7 C276.9 43.8, 274.5 57.9, 276.8 68 M275 32.5 C276.3 45, 275.8 58.3, 275.9 64.9 M276 66 C274.3 74.8, 270.2 77.8, 262.9 79.6 M277 66.8 C274.6 75.9, 273.9 77.2, 266.1 79.3 M265.5 79.3 C241.8 78.1, 220.6 79, 164.2 75.8 M264 79 C233.1 77.2, 201.2 78, 161.1 78.1 M162 78 C152.3 76, 152 74.6, 150.4 68 M161.4 76.4 C155.4 78.5, 150.8 74.7, 150.1 67.5 M151.9 65.7 C147.9 56.3, 149.9 49.9, 151.2 29.9 M150.9 66.2 C150.5 52.7, 150.8 39.5, 149.5 32.1 M150 32 C151.5 22.4, 152.2 19.8, 162.4 21.8 M151.7 32.2 C151.2 26, 156.5 21.1, 160.4 22.2 M162 20 C162 20, 162 20, 162 20 M162 20 C162 20, 162 20, 162 20"/><text class="sk-t" x="213" y="57.2" font-size="24" text-anchor="middle">?</text><text class="sk-t" x="213" y="112" font-size="20" text-anchor="middle">share 0.5</text><path class="sk-f1" d="M181 271.235L245 271.235Q248 271.235 248 274.235L248 341Q248 344 245 344L181 344Q178 344 178 341L178 274.235Q178 271.235 181 271.235Z"/><path class="sk-l1" d="M179.4 270.8 C192.5 273.9, 207 272.8, 242.9 273.4 M181.6 270.8 C194 270.9, 208.2 271.2, 244.1 271.8 M245 271.2 C245.4 272.7, 248.6 273.3, 249.7 275.1 M243.1 271.1 C248.7 270.8, 248.4 269.9, 250 274.1 M248.9 273.5 C245.5 292.1, 248.3 315.2, 247.1 343 M248 274.9 C247.2 296.2, 249 318.5, 248.7 341.2 M248 341 C248.3 342.2, 249.1 346, 244 343 M248.9 339.7 C248.9 341.5, 246 342.2, 244.2 344.7 M244.9 346.1 C228.5 342.1, 215.4 342.1, 183.2 342.3 M244.3 345 C224 344.1, 201 344.1, 181.3 344.2 M181 344 C177.8 344.4, 179.9 342, 177.2 342.5 M181.6 342.5 C180.8 343.7, 179.8 343.5, 179.5 340.2 M178.9 341.8 C179.4 328.1, 178.2 310.7, 179.6 272.6 M177.4 341.8 C179.2 321.3, 178.4 300.9, 177 275.2 M178 274.2 C180 271.2, 178.2 271.7, 183.2 270.5 M180.1 273.7 C179.1 273, 179.8 269.9, 182.9 271.2 M181 271.2 C181 271.2, 181 271.2, 181 271.2 M181 271.2 C181 271.2, 181 271.2, 181 271.2"/><text class="sk-t sk-c1 sk-b" x="213" y="259.235" font-size="21" text-anchor="middle">0.693</text><path class="sk-f2" d="M312 20L414 20Q426 20 426 32L426 66Q426 78 414 78L312 78Q300 78 300 66L300 32Q300 20 312 20Z"/><path class="sk-l2 sk-hatch" d="M302.7 23.3 C302.7 23.3, 302.7 23.3, 302.7 23.3 M302.7 23.3 C302.7 23.3, 302.7 23.3, 302.7 23.3 M302.8 35.8 C306.8 34.6, 308.8 27, 313.4 22.7 M303.6 36.1 C306.6 33.3, 310.2 28.2, 315.3 22.3 M301.3 49 C309.9 40.5, 317.1 34.6, 326 24.2 M302.6 51.3 C308.8 41.8, 316 34.2, 327.6 23.2 M304.8 65.9 C311.9 56.2, 319 46.9, 337.9 22.8 M302.3 63.8 C317.6 48.5, 329.9 33, 339.8 23.3 M306.2 74.2 C320.1 54.5, 339.1 37, 349.1 22.4 M304.6 74.7 C321.4 57, 338.7 35.5, 351.4 23.2 M318.1 75.1 C333.2 55.7, 352.7 34.4, 362.9 24.2 M317.3 76.3 C333.6 55.9, 348.2 39.1, 363.2 21.9 M327.7 76 C341.1 61.4, 354.5 48.2, 375.2 24.2 M330 75.2 C341.2 61.7, 352.6 47.8, 374.7 23.6 M340 74.5 C351.5 63.1, 360.4 50.2, 388 23.3 M340 76.3 C350.3 63, 359.9 51.8, 387 22.7 M352 74.2 C368.8 56.1, 383.2 41.7, 400.6 23.9 M352.3 76.3 C368.3 58, 383.2 41, 399 22.8 M363.5 74.4 C378.1 62.5, 386.6 47.3, 409.1 22.8 M363.4 75.5 C377.9 60.6, 388.1 47.6, 410.5 22 M374.8 74.1 C389.9 62.8, 399.3 49.5, 423.6 21.4 M376.5 76.6 C393.1 58.2, 406.5 40.5, 421.5 21.8 M388.8 74.7 C400.9 63.2, 410 52.7, 422.8 34 M387.9 75 C398.8 64.2, 410.4 52.2, 423.7 34.7 M399.3 76.2 C406.9 69.2, 413.5 61.2, 422.1 47.2 M400.6 75.8 C406.8 68.2, 410.3 62, 422.5 49.9 M411.2 74.9 C414.6 74, 417.9 67.7, 425 64.9 M412.2 76.6 C414.3 72.2, 418.5 68.2, 422.7 62.8"/><path class="sk-l2" d="M312.3 21.7 C330.4 20.7, 352 22.1, 414.5 18.6 M311.1 20.2 C338.4 20.6, 364.3 19.7, 414 20 M414 20 C421.4 20.5, 427.1 23.1, 424 30.8 M414.8 19.4 C421.5 18, 428 23.8, 423.9 30.3 M427.5 32.4 C424.3 43.9, 424 58.2, 426.3 67.9 M425.8 33 C426.5 39.9, 426.5 47.9, 426.2 66.4 M426 66 C425.9 74.4, 423.2 80, 413.3 76.4 M426.6 64.9 C426.6 75.7, 420.3 79.4, 412.5 77.3 M415.2 77.5 C386.6 78.9, 358.3 77.3, 314.2 77.3 M414.3 78.9 C391.4 77.7, 369.3 78.1, 312.6 78.4 M312 78 C303.9 78.9, 301.9 74.1, 301.2 66.4 M310.5 76.6 C301.6 76.1, 298.6 74.1, 299.2 65.5 M298.9 64.8 C301.3 52.4, 298.1 40.8, 297.9 31.4 M300.9 65.9 C299.1 56.2, 300.3 43.9, 300.4 32.5 M300 32 C298.4 24.1, 305.3 21.9, 313.3 18.7 M298.6 30 C300.8 22.4, 306.5 18.9, 310.7 20.4 M312 20 C312 20, 312 20, 312 20 M312 20 C312 20, 312 20, 312 20"/><text class="sk-t" x="363" y="57.2" font-size="24" text-anchor="middle">?</text><text class="sk-t" x="363" y="112" font-size="20" text-anchor="middle">share 0.25</text><path class="sk-f2" d="M331 198.47L395 198.47Q398 198.47 398 201.47L398 341Q398 344 395 344L331 344Q328 344 328 341L328 201.47Q328 198.47 331 198.47Z"/><path class="sk-l2" d="M330.1 199.1 C343.6 197, 357.4 199.6, 396.9 199.7 M330.5 197.9 C348.4 199.4, 365.6 197.9, 395.5 198.2 M395 198.5 C399.1 198.4, 399.4 197.6, 396.4 201.5 M395 197.7 C397.9 198.2, 398.2 200.3, 396.3 199 M399.8 202.5 C398.1 239.9, 398.6 279.4, 396.7 342.9 M398.8 200.4 C398.3 255, 398.4 308.6, 399 340.4 M398 341 C399.9 341.7, 397.8 343.8, 394.4 344.3 M398.5 342.2 C395.9 341.3, 397.4 344.5, 395.7 342.6 M394.7 344.4 C376 343.3, 354.1 345.1, 333.1 343.8 M394.7 344.9 C378.6 344.5, 363.9 344, 330.6 344.6 M331 344 C329.4 343, 329.8 341.5, 328 340.9 M330.6 342.7 C327 346.4, 327.5 342.9, 328.7 343.2 M325.9 341 C326.3 299.3, 328.7 256.4, 326.3 201.4 M327.4 341.5 C326.8 308.1, 326.8 276.4, 327.9 200.7 M328 201.5 C326.8 200.1, 326.9 196.7, 329.6 199.1 M327 203.2 C328.7 201.8, 329.8 200, 333.2 196.6 M331 198.5 C331 198.5, 331 198.5, 331 198.5 M331 198.5 C331 198.5, 331 198.5, 331 198.5"/><text class="sk-t sk-c2 sk-b" x="363" y="186.47" font-size="21" text-anchor="middle">1.386</text><path class="sk-f1" d="M462 20L564 20Q576 20 576 32L576 66Q576 78 564 78L462 78Q450 78 450 66L450 32Q450 20 462 20Z"/><path class="sk-l1 sk-hatch" d="M453.1 22.9 C453.1 22.9, 453.1 22.9, 453.1 22.9 M453.1 22.9 C453.1 22.9, 453.1 22.9, 453.1 22.9 M451.5 38.2 C458.7 30.5, 461.9 27.4, 465.8 20.8 M452.3 36.3 C456.2 32.1, 460.6 28.4, 464.3 22.4 M452.3 51.6 C462 41.9, 470.3 32.4, 475.7 22.6 M452.5 50.8 C460.6 41.7, 471 31.6, 475.6 24.3 M451.5 64.9 C459.2 54.9, 470.9 44, 487.9 22.1 M452.5 64.1 C467.2 48.8, 480 33.7, 487.5 23.6 M453.2 75.6 C464.6 62.9, 475.9 49.9, 501.3 24.4 M455.6 75.1 C471.3 59.5, 487 41, 501.2 23.7 M466 75.1 C483.5 60.5, 496.4 44.5, 510.8 23.9 M466.5 76.7 C478.7 61.6, 491.4 48.6, 512 23.3 M477.2 77 C488.1 64.7, 497.2 51, 525.6 22.2 M479.9 75.9 C491.7 60.8, 504.2 46.9, 524.3 22.4 M489.6 74 C499.3 64.3, 512.7 52.1, 536.3 24.6 M490.6 74.8 C504.8 60.2, 517.9 44.3, 536.5 23.4 M503.2 76.3 C515.5 61.5, 524.1 48, 546.3 23.5 M503.3 75.1 C517.5 59.4, 531.1 43, 549 23.7 M513.4 77.4 C534 56.1, 549 35.4, 559.1 22.1 M515.2 74.5 C526.2 62.9, 536.1 50.2, 560.8 22.5 M524.6 77 C538.2 64.8, 548.9 49.4, 571.4 21.9 M526.3 74.8 C538.6 63.9, 549.3 51, 572 24 M537.6 73.8 C548.8 63.8, 562.3 49.5, 571 37.3 M538.2 75.9 C550.7 59.9, 565.3 44.8, 573.9 34.9 M551.6 75.4 C557.3 67.1, 563.2 63.4, 574.9 50.1 M549.9 76 C557.7 67.5, 565.2 58.9, 573.9 48.1 M563.9 77.1 C567.2 72.8, 569.3 69.3, 573.3 63.7 M563.1 74.7 C564.9 72.3, 568.3 70.3, 573.6 62.4"/><path class="sk-l1" d="M462.9 18.3 C481.5 22.9, 502.4 19.1, 564.1 22.1 M462.3 20 C495.3 19.6, 526.6 19, 563.2 19.2 M564 20 C570.7 19, 577.9 24.5, 575.2 30 M562.3 18.7 C570.7 18.1, 577.8 21.8, 575.2 33.1 M574 34.2 C576.9 44, 574.4 54.1, 575.8 67.8 M576.6 31.3 C576.7 41.6, 577.3 51, 576.5 65.7 M576 66 C577.5 73.9, 571.9 77.7, 563.7 77.7 M576.2 67.4 C573.6 75.5, 571.7 76.6, 564.1 80.2 M565 80.1 C527 75.4, 491.7 75.5, 464.1 78.8 M564.7 78.9 C531.5 78.3, 498.7 78.2, 461.9 78.8 M462 78 C455.5 77.5, 451.8 73.6, 452.1 64.9 M464 76.9 C452.9 78.8, 451.4 73.5, 448.4 68.5 M450.3 64 C450.3 59.6, 450.7 49.8, 449.1 32.9 M450.8 65.5 C450.9 57.4, 450.7 48.3, 449.1 32.9 M450 32 C449.6 25.7, 453.9 19.7, 464.1 20 M449.8 32.3 C450.4 24, 456.5 21.8, 461 18.7 M462 20 C462 20, 462 20, 462 20 M462 20 C462 20, 462 20, 462 20"/><text class="sk-t" x="513" y="57.2" font-size="24" text-anchor="middle">?</text><text class="sk-t" x="513" y="112" font-size="20" text-anchor="middle">share 0.9</text><path class="sk-f1" d="M481 332.975L545 332.975Q548 332.975 548 335.975L548 341Q548 344 545 344L481 344Q478 344 478 341L478 335.975Q478 332.975 481 332.975Z"/><path class="sk-l1" d="M480.7 334.5 C494.8 333.4, 507.8 330.9, 546.4 333.3 M481.7 332.1 C502.9 333.1, 525.1 334, 544.7 331.9 M545 333 C548.4 331.4, 545.8 333.5, 547.6 335.1 M546.9 331.5 C547.1 332.8, 548.1 332.8, 547.7 336.3 M547.6 335.6 C547.7 337.1, 548.4 338.5, 547.5 341.5 M547.8 335.8 C547.7 337.1, 547.9 338.2, 547.8 341.2 M548 341 C547.1 341.3, 546.4 345.9, 544.8 345.5 M548.1 340.3 C548 341.1, 548.9 341.7, 547.3 345.5 M544.4 342.6 C519.1 346.2, 497.2 345.4, 483.1 345.3 M545.1 344.9 C522.6 344.9, 499 343.9, 479.9 345 M481 344 C481.1 346, 479.8 340.9, 478.9 339.4 M479.7 342.9 C478.3 344.1, 480.3 342.3, 477.8 341.2 M477.8 340.8 C477.6 338.9, 478 337.3, 477.9 336.3 M477.8 341 C477.8 339.3, 478 337.2, 478.2 335.9 M478 336 C478 331.9, 479.9 333.3, 480.5 334.9 M478.3 335.6 C478.2 332.7, 479.8 332.4, 483.5 334.4 M481 333 C481 333, 481 333, 481 333 M481 333 C481 333, 481 333, 481 333"/><text class="sk-t sk-c1 sk-b" x="513" y="320.975" font-size="21" text-anchor="middle">0.105</text><path class="sk-l0 sk-thick" d="M119.3 344.2 C212.1 345.4, 304.9 344.8, 583.2 343.3 M120.5 344.3 C288.2 345.8, 456.6 345.9, 584.1 344.4"/><text class="sk-t sk-b" x="62" y="284" font-size="21" text-anchor="middle">the cost</text><text class="sk-t" x="62" y="310" font-size="20" text-anchor="middle">of each</text><text class="sk-t" x="62" y="336" font-size="20" text-anchor="middle">guess</text><text class="sk-t sk-b" x="300" y="394" font-size="21" text-anchor="middle">the loss is the mean cost: 0.728</text></svg><figcaption>In short: cover the text, guess the next token (here, each token is a whole word), and pay for the surprise. The bars are drawn to scale: a share of 0.9 costs 0.105, and a share of 0.25 costs 1.386.</figcaption></figure>

### Where the logarithm comes from

The loss is not an arbitrary score. It follows from one wish: the model should give the real text a high probability. The chain rule of probability splits the probability of a text into one factor for each token, given the tokens before it. The first token $$x_1$$ has nothing before it, so we take it as given:

$$
p_\theta(x_2, \dots, x_T \mid x_1) = \prod_{t=1}^{T-1} p_\theta(x_{t+1} \mid x_1, \dots, x_t)
$$

The sign $$\prod$$ means "multiply all of these". For the three guesses above, the product is $$0.5 \times 0.25 \times 0.9 = 0.1125$$. Now make three moves.

1. **Take the log.** A log turns a product into a sum. It also grows whenever its input grows, so the weights that are best for the log are best for the product. Here $$\log 0.1125 = -2.185$$, which is $$-0.693 - 1.386 - 0.105$$, up to rounding.
2. **Change the sign.** Training code makes a number small, so we minimize $$2.185$$ in place of maximizing $$-2.185$$.
3. **Divide by the number of guesses.** $$2.185 / 3 = 0.728$$, the loss. For a given text this is a fixed number, so it does not change which weights are best.

The log also saves the arithmetic. For 1,000 guesses at 0.5 each, the product is about $$10^{-301}$$, which a 32-bit number stores as 0. The sum of the logs is only $$-693$$.

> [!DEFINITION] Base model
> A model after pre-training only. It continues any text, but it was not taught to answer questions. R1 starts from DeepSeek-V3-Base, a base model.

### The loss in code

The model gives every position a list of raw scores, one for each token of its vocabulary. These scores are the **logits**, and a **softmax** turns them into probabilities. For the scores $$z_1, \dots, z_V$$, the probability of token $$j$$ and its cost are:

$$
p_j = \frac{e^{z_j}}{\sum_{i=1}^{V} e^{z_i}}, \qquad -\log p_j = \log \sum_{i=1}^{V} e^{z_i} - z_j
$$

The exponential makes every score positive, and the division makes them add up to 1. Two tokens with the scores 0 and $$\log 2$$ get $$1/3$$ and $$2/3$$, so the second one costs 0.405. All logs here are natural logs. If you subtract the same number from every score, nothing changes. The code subtracts the largest one, so that the exponentials stay small.

Our **Method 1** writes the loss out: shift by one position, take the log-softmax by hand, and pick the probability of the right token. We compute in 32-bit numbers. **Method 2** is PyTorch's `F.cross_entropy`, and the model's own `loss`. We run both on Qwen2.5-0.5B, a small base model.

```python
def next_token_loss(logits, ids):
    """Method 1: the next-token cross-entropy written out.
    logits: (T, V) scores at each position; ids: (T,) the tokens. Position t predicts token t + 1."""
    pred = logits[:-1]                                   # (T-1, V): the guesses for tokens 1..T-1
    target = ids[1:]                                     # (T-1,):   the tokens that really came next
    m = pred.max(dim=-1, keepdim=True).values            # subtract the max so exp() cannot overflow
    log_z = m.squeeze(-1) + torch.log(torch.exp(pred - m).sum(-1))   # (T-1,): log of the softmax denominator
    log_p = pred.gather(-1, target[:, None]).squeeze(-1) - log_z     # (T-1,): log p(right token)
    return -log_p, -log_p.mean()                         # per-token losses and their mean
```

```python
    per_tok, ours = next_token_loss(logits, ids[0])
    lib = F.cross_entropy(logits[:-1], ids[0, 1:])                    # Method 2
```

```text
== 1. Next-token loss of Qwen2.5-0.5B (base model) on one sentence
  sentence: 'The capital of France is Paris, and the capital of Italy is Rome.'
  tokens T = 15, vocabulary V = 151,936, logits shape (15, 151936)
  next token        p(next)   -log p
  ' capital'         0.0001    9.317
  ' of'              0.5409    0.614
  ' France'          0.0416    3.179
  ' is'              0.7210    0.327
  ' Paris'           0.3156    1.153
  ','                0.2210    1.509
  ' and'             0.1819    1.705
  ' the'             0.2121    1.551
  ' capital'         0.1571    1.851
  ' of'              0.9671    0.033
  ' Italy'           0.0438    3.128
  ' is'              0.9876    0.013
  ' Rome'            0.9232    0.080
  '.'                0.6554    0.423
  mean loss, ours (Method 1)              : 1.7773
  mean loss, F.cross_entropy (Method 2)    : 1.7773
  mean loss, model(ids, labels=ids).loss   : 1.7773
  max |ours - library| per token: 9.5e-07
  perplexity exp(loss) = 5.91;  a uniform guess would give loss ln(V) = 11.93
```

The three numbers agree, and each token differs by less than one millionth. Look at the column of probabilities. After "The", the word "capital" is a surprise, so it costs 9.3. The script rounds the two columns separately: before rounding, this probability is about 0.00009, and minus its log is 9.317. But " Rome" gets 0.92, because by then the model has seen the pattern "the capital of X is Y" once. The last line of the log turns the loss into a count, the **perplexity**:

$$
\text{perplexity} = e^{\mathcal{L}}
$$

Why is this a count? A model that spreads its guess evenly over $$N$$ tokens gives each one the probability $$1/N$$, so its loss is $$-\log(1/N) = \log N$$. The exponential undoes the log and gives $$N$$ back. So $$e^{1.7773} = 5.91$$ says that our model has the same loss as a fair choice among about 6 tokens. Such a choice gives every real token the probability $$1/5.91 = 0.169$$.

Read it with care. Only the probabilities of the real tokens go into the loss. So perplexity does not say how widely the model spread the rest of its guesses. (The 151,936 in the log is the width of the model's output. The tokenizer itself has 151,665 tokens, and the other places are padding.)

### Supervised fine-tuning: from base model to chat model

To get a model that answers, you train it on example answers. People can write them, and so can another model. This is **supervised fine-tuning** (SFT). It was step 1 of the recipe that made the first instruction-following GPT models.

> [!PAPER] Ouyang et al. (2022), InstructGPT · §3.1 · page 6
> [![The three steps of InstructGPT: collect demonstrations and train a supervised policy, collect comparisons and train a reward model, optimize a policy against the reward model with PPO](/img/papers/deepseek-r1/pb-igpt-steps.png)](/img/papers/deepseek-r1/pb-igpt-steps.png)
>
> **What it says:** Step 1, "Collect demonstration data, and train a supervised policy." Step 2, "Collect comparison data, and train a reward model." Step 3, "Optimize a policy against the reward model using PPO."
>
> **What it means:**
>
> This is the classic recipe. Many chat models from 2022 to 2024 used it or a close variant. Step 1 is SFT: people write good answers to prompts, and the model learns to copy them. Steps 2 and 3 are reinforcement learning from human feedback (RLHF), which we reach below.
>
> Note the word **policy**. It is what reinforcement learning calls "the thing that acts", here the language model. R1 uses the same word.

SFT uses the same loss as pre-training. The data is a prompt and a response. In our example, as in many setups, the loss counts only the response tokens. The model should learn to *answer*, not to write questions. Give each token a mark $$m_t$$: 1 if it belongs to the response, 0 if it belongs to the prompt. Then:

$$
\mathcal{L}_{\text{SFT}} = -\frac{\sum_{t=1}^{T-1} m_{t+1} \log p_\theta(x_{t+1} \mid x_1, \dots, x_t)}{\sum_{t=1}^{T-1} m_{t+1}}
$$

The top adds the log-probabilities of the response tokens only. The bottom counts them. Take the three guesses from above, and say that the first one is still part of the prompt. Its mark is 0, and the loss is $$(1.386 + 0.105) / 2 = 0.746$$.

The mask is a design choice, not a law. The InstructGPT paper says only that it trains "using supervised learning" and prints no formula. Without the mask, a long prompt with a short answer would spend most of the training on writing prompts. In code, the prompt tokens get the label $$-100$$, the value that PyTorch's [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) skips by default. Both methods skip them:

```python
def sft_loss(logits, labels):
    """Method 1 for SFT: the same loss, but only where labels != -100 (the response tokens)."""
    per_tok, _ = next_token_loss(logits, labels.clamp(min=0))
    keep = (labels[1:] != -100).float()                  # (T-1,): 1 on response tokens, 0 on prompt tokens
    return (per_tok * keep).sum() / keep.sum()
```

```text
== 2. SFT loss: the same loss, only on the response tokens
  prompt 13 tokens (label -100), response 18 tokens
  SFT loss, ours (Method 1)                       : 0.5647
  SFT loss, F.cross_entropy(ignore_index=-100)     : 0.5647
  SFT loss, model(ids, labels=labels).loss         : 0.5647
  loss on every token (prompt too), for comparison  : 1.1737
```

All three give 0.5647. The loss on every token is twice as high, because the question itself is hard to predict. Our masked loss ignores that part.

> [!DEFINITION] Supervised fine-tuning (SFT)
> Training on example answers with the next-token loss, usually counted on the response only, as here. The result is a chat model, or instruct model. R1's pipeline has two SFT stages ([Part 5](part-5-the-r1-pipeline.md)), and its small models are made with SFT alone ([Part 6](part-6-distillation.md)).

<figure class="fig"><svg viewBox="0 0 760 152" role="img" aria-label="Four stages: pre-training gives a base model, SFT gives a chat model, then a reward model and RL with PPO make up RLHF."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-1" x="20.0" y="30.0" width="160.0" height="84.0" rx="10"/><text class="t-title" x="100.0" y="56.0" text-anchor="middle">Pre-training</text><text class="t-muted" x="100.0" y="80.0" text-anchor="middle">next token on</text><text class="t-muted" x="100.0" y="98.0" text-anchor="middle">trillions of tokens</text><rect class="box-1" x="205.0" y="30.0" width="160.0" height="84.0" rx="10"/><text class="t-title" x="285.0" y="56.0" text-anchor="middle">SFT</text><text class="t-muted" x="285.0" y="80.0" text-anchor="middle">copy written</text><text class="t-muted" x="285.0" y="98.0" text-anchor="middle">answers</text><line class="edge" x1="181.0" y1="72.0" x2="203.0" y2="72.0" marker-end="url(#ah)"/><rect class="box-2" x="390.0" y="30.0" width="160.0" height="84.0" rx="10"/><text class="t-title" x="470.0" y="56.0" text-anchor="middle">Reward model</text><text class="t-muted" x="470.0" y="80.0" text-anchor="middle">learn from</text><text class="t-muted" x="470.0" y="98.0" text-anchor="middle">human rankings</text><line class="edge" x1="366.0" y1="72.0" x2="388.0" y2="72.0" marker-end="url(#ah)"/><rect class="box-2" x="575.0" y="30.0" width="160.0" height="84.0" rx="10"/><text class="t-title" x="655.0" y="56.0" text-anchor="middle">RL with PPO</text><text class="t-muted" x="655.0" y="80.0" text-anchor="middle">raise the score,</text><text class="t-muted" x="655.0" y="98.0" text-anchor="middle">stay near SFT</text><line class="edge" x1="551.0" y1="72.0" x2="573.0" y2="72.0" marker-end="url(#ah)"/><text class="t-tick" x="100.0" y="140.0" text-anchor="middle">base model</text><text class="t-tick" x="285.0" y="140.0" text-anchor="middle">chat model</text><text class="t-tick" x="470.5" y="140.0" text-anchor="middle">RLHF (InstructGPT, 2022)</text></svg><figcaption>You are here: the four stages of the classic recipe. Pre-training makes a base model, SFT makes a chat model, and a reward model plus RL with PPO make up RLHF. R1-Zero will skip SFT and the learned reward model.</figcaption></figure>

SFT has a cost that matters for R1. It needs good answers to copy. For hard maths, thousands of long, correct, step-by-step solutions are slow and costly for people to write. The examples also shape what the model learns: it is trained to imitate them, not to find methods they do not show.

## Chain of thought: let the model write its steps

In early 2022, a Google team found that you can get much better answers with no training at all. You only show the model a few examples that write out their steps.

> [!PAPER] Wei et al. (2022), Chain-of-Thought Prompting · Abstract and Figure 1 · page 1
> [![The chain-of-thought abstract: a chain of thought is a series of intermediate reasoning steps, and the ability emerges in large models](/img/papers/deepseek-r1/pb-cot-abstract.png)](/img/papers/deepseek-r1/pb-cot-abstract.png)
> [![Figure 1 of the chain-of-thought paper: standard prompting answers 27 and is wrong; chain-of-thought prompting writes 23 - 20 = 3, 3 + 6 = 9 and is right](/img/papers/deepseek-r1/pb-cot-figure1.png)](/img/papers/deepseek-r1/pb-cot-figure1.png)
>
> **What it says:** A chain of thought is "a series of intermediate reasoning steps", and the skill appears "naturally in sufficiently large language models" when a few worked examples are in the prompt.
>
> **What it means:**
>
> Look at the figure. On the left, the model jumps from the question to a number, 27, and is wrong. On the right, the example in the prompt shows its working. So the model writes its working too: 23 minus 20 is 3, plus 6 is 9.
>
> Why does writing help? A model runs once through its layers for each token that it writes. A one-token answer gets one step of thought. A written chain gets one step per token. Each result that it writes, such as "3", stays in the text, where the next steps can read it. The text becomes the model's scratch paper.
>
> The word "naturally" matters for R1. The skill is already in a big base model; a prompt brings it out. R1 asks whether a reward can make it grow.

A second idea came two months later. If one chain of thought can go wrong, write many and take a vote.

> [!PAPER] Wang et al. (2022), Self-Consistency · Abstract · page 1
> [![The self-consistency abstract: sample a diverse set of reasoning paths, select the most consistent answer, plus 17.9 percent on GSM8K](/img/papers/deepseek-r1/pb-sc-abstract.png)](/img/papers/deepseek-r1/pb-sc-abstract.png)
>
> **What it says:** Self-consistency "samples a diverse set of reasoning paths" and "selects the most consistent answer", which improves GSM8K by "+17.9%" (points of accuracy).
>
> **What it means:**
>
> Ask five students to solve the same problem on their own. Wrong solutions are often wrong in different ways, so they spread over many answers. Right solutions all land on the same number. So the most common answer is often right when a single student is not. The vote fails when many students share one mistake.
>
> This works only when answers can be compared, like numbers, and $$k$$ samples of similar length cost about $$k$$ times the writing of one. The R1 paper reports such votes too. On AIME 2024, R1-Zero's single answers are right 71.0% of the time (pass@1). A vote over 64 answers is right 86.7% of the time (§1, page 3; Table 2).

The vote is one line of maths. Given $$k$$ sampled answers $$a_1, \dots, a_k$$:

$$
\hat{a} = \arg\max_{a} \sum_{i=1}^{k} \mathbb{1}[a_i = a]
$$

$$\mathbb{1}[a_i = a]$$ is 1 when sample $$i$$ gave the answer $$a$$, and 0 otherwise. The sum counts the votes for $$a$$, and $$\arg\max$$ picks the answer with the most votes. With five samples 18, 18, 16, 18, 20, the counts are 3, 1 and 1, so the vote says 18.

The formula is in §2 of the self-consistency paper, which writes $$m$$ for our $$k$$. The paper also explains why it counts answers and not whole solutions. Many different paths of reasoning can end in the same answer. What we want is the answer with the highest total probability, over all the paths $$z$$ that lead to it:

$$
P(a \mid x) = \sum_{z} P(z, a \mid x)
$$

Here $$x$$ is the question, and $$P(z, a \mid x)$$ is the probability that the model writes the path $$z$$ and ends with the answer $$a$$. Say one path has probability 0.4 and ends in 16. Three other paths have probability 0.2 each, and all end in 18. The single most likely path says 16. But the total for 18 is $$3 \times 0.2 = 0.6$$, so 18 is the better guess.

Nobody can list all the paths. But sampling does the sum for free: one sampled chain ends in $$a$$ with exactly the probability $$P(a \mid x)$$. Here $$P$$ belongs to the model with its sampling settings, such as the temperature. So the share of votes for $$a$$ is an estimate of that number, and more samples make it more exact.

With more and more samples, the vote thus settles on the model's own favourite answer. With few samples it can miss it, by bad or good luck. If the favourite is wrong, the chance of a right vote goes to zero as the number of samples grows.

A few more samples can still help a little. Say the right answer has probability 0.40, and two wrong ones have 0.41 and 0.19. One sample is right 40% of the time. Three samples, with our tie rule below (the answer seen first wins), are right 41.4% of the time. [Part 1](part-1-the-big-idea.md#why-a-vote-helps) works out how much a vote gains.

> [!DEFINITION] GSM8K
> Grade-school maths word problems with a number as the answer (Cobbe et al., 2021). The test set has 1,319 problems.

### Thinking and voting on a small model

We tried both ideas on Qwen2.5-0.5B-Instruct, a chat model of half a billion parameters, with the first 30 GSM8K test questions.

**Greedy** decoding always writes the token with the highest score, so it gives the same answer every time. In these runs, the model's default repetition penalty of 1.1 first lowers the scores of tokens already in the text.

**Sampling** draws the next token by chance from the model's probabilities, so each run can differ. The **temperature** sets how much chance: 0.7 stays close to the likely tokens, and higher values wander more. [Part 1](r1-running-a-distilled-model.md#one-decoding-step-by-hand) gives its formula with a worked example.

Method 1 reads the answer with our own patterns and counts the votes by hand. For a direct reply, it takes the number at the very start. For a chain, it searches the last 200 characters for words such as "the answer is" with a number after them. If that fails, it tries a closing sentence with "so" or "therefore". Method 2 uses the math-verify library to check answers and `collections.Counter` to count votes.

```python
def vote(answers):
    """Method 1: majority vote by hand. Count each answer; on a tie, the answer seen first wins."""
    counts = {}                                          # answer -> votes, in the order first seen
    for a in answers:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    best = None
    for a, c in counts.items():                          # strict > keeps the earlier answer on a tie
        if best is None or c > counts[best]:
            best = a
    return best


def vote_lib(answers):
    """Method 2: the same vote with collections.Counter."""
    c = Counter(a for a in answers if a is not None)
    return c.most_common(1)[0][0] if c else None
```

```text
== Chain of thought and majority vote: Qwen/Qwen2.5-0.5B-Instruct, first 30 GSM8K test questions, device mps
   direct: greedy, reply starts with 'The answer is ', max 16 new tokens; CoT: greedy, max 512; samples: 16 per question, temperature 0.7, max 512

                              our reader  math-verify   mean new tokens
  direct answer (greedy)        0/30         0/30            7.9
  step by step (greedy)        12/30        11/30          314.0
  one sample (mean of 16)         7.4/30       7.2/30        342.1
  majority vote of  1 samples    8/30
  majority vote of  2 samples    8/30
  majority vote of  4 samples   11/30
  majority vote of  8 samples   10/30
  majority vote of 16 samples   14/30
  at least one of 16 right       20/30
  vote by hand vs Counter: 0 differences over 5 values of k x 30 questions
  our reader vs math-verify: same verdict on 527 of 540 replies
  example, question 17: gold 230; greedy CoT said 115; 16 samples said [None, None, '320', None, None, '460', '230', None, None, '240', None, None, '230', '150', '230', None]; vote 230
  generation time 540 s
```

<figure class="fig"><svg viewBox="0 0 760 260" role="img" aria-label="Accuracy of Qwen2.5-0.5B-Instruct on 30 GSM8K questions: a direct answer, one greedy chain of thought, one sampled chain, and votes over 4, 8 and 16 sampled chains. The most frequent extracted answer wins, and unreadable replies are left out."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="30.0" text-anchor="start">Qwen2.5-0.5B-Instruct, first 30 GSM8K test questions</text><text class="t-tick" x="142.0" y="61.0" text-anchor="end">direct answer</text><g class="mark"><title>direct answer: 0%</title><rect class="s2" x="150.0" y="43.0" width="2.0" height="26.0" rx="3"/></g><text class="t-val" x="158.0" y="61.0" text-anchor="start">0%</text><text class="t-tick" x="142.0" y="95.0" text-anchor="end">step by step</text><g class="mark"><title>step by step: 40%</title><rect class="s2" x="150.0" y="77.0" width="188.0" height="26.0" rx="3"/></g><text class="t-val" x="344.0" y="95.0" text-anchor="start">40%</text><text class="t-tick" x="142.0" y="129.0" text-anchor="end">one sample</text><g class="mark"><title>one sample: 25%</title><rect class="s2" x="150.0" y="111.0" width="115.5" height="26.0" rx="3"/></g><text class="t-val" x="271.5" y="129.0" text-anchor="start">25%</text><text class="t-tick" x="142.0" y="163.0" text-anchor="end">vote of 4</text><g class="mark"><title>vote of 4: 37%</title><rect class="s2" x="150.0" y="145.0" width="172.3" height="26.0" rx="3"/></g><text class="t-val" x="328.3" y="163.0" text-anchor="start">37%</text><text class="t-tick" x="142.0" y="197.0" text-anchor="end">vote of 8</text><g class="mark"><title>vote of 8: 33%</title><rect class="s2" x="150.0" y="179.0" width="156.7" height="26.0" rx="3"/></g><text class="t-val" x="312.7" y="197.0" text-anchor="start">33%</text><text class="t-tick t-strong" x="142.0" y="231.0" text-anchor="end">vote of 16</text><g class="mark"><title>vote of 16: 47%</title><rect class="s2" x="150.0" y="213.0" width="219.3" height="26.0" rx="3"/></g><text class="t-val" x="375.3" y="231.0" text-anchor="start">47%</text></svg><figcaption>Our run on 30 GSM8K questions with Qwen2.5-0.5B-Instruct. A direct answer is never right. One greedy chain of thought is right 12 times. A vote over 16 sampled chains, where the most frequent readable answer wins, is right 14 times.</figcaption></figure>

Read the table from the top. When the reply must start with "The answer is", the model is right on 0 of 30. When the model writes its steps first, it is right on 12. The two runs differ in more than the steps: a direct answer gets 16 new tokens, and a chain gets 512.

One sampled chain (temperature 0.7) is right on 7.4 questions on average, fewer than the greedy chain. Sampling adds variety and also adds mistakes. But the vote turns that variety into accuracy: 8 with one sample, 11 with 4, and 14 with 16. The path is not smooth: with 8 samples it is 10. Against the greedy chain, the vote of 16 wins three questions and loses one.

The word "majority" in the log needs care. Our reader found a number in 361 of the 480 sampled replies, and we threw the other 119 away. Then the most frequent number won, even with few votes. Of the 14 right votes, only 6 had more than half of the 16 samples.

Question 17 shows how the vote works. The greedy chain said 115. Our reader extracted a number from 7 of the 16 samples. Three were 230, the right number, and no other came twice.

But read those three. One adds 80 miles and 150 miles for each train, but also claims that each trip lasted only one day. One gets there from wrong distances. And one says that 230 is the distance of the second day only. None of the three is a clean solution. A right number is not proof of right reasoning, and a checker of final answers cannot see the difference.

Now look at the line "at least one of 16 right": 20 questions. On those, at least one reply had the right number, but not reliably. One way to read RL is as a method that moves the single answer toward the best sample.

These numbers are a demonstration, not a benchmark. With 30 questions, one question moves the score by 3.3 points. The model is tiny, we cut chains at 512 tokens, and our answer reader and math-verify disagree on 13 of 540 replies. Our hand-written vote and `Counter` agree on all 150 votes.

The reader matters. Our first version was too kind: it fell back on the last number of the reply. It gave the direct method one right answer, from a cut sentence that happened to end in 7. So we made the reader strict and scored the same saved replies again. The order of the three methods did not change.

The strict reader still makes mistakes. One reply to question 28 reaches the right 16 dollars, then ends with "The answer is N.", and gets no credit. In RL, a careless answer checker pays for wrong answers.

## Reinforcement learning, in the words of a language model

SFT needs an example of the right answer. **Reinforcement learning** (RL) needs only a score after the model acts. The model tries, a judge scores the try, and training pushes toward the high-scoring tries. For maths, the judge can be a rule: is the final number right?

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="The loop of reinforcement learning: the model writes an answer, a rule scores it, the update makes the good tries more likely, and the loop runs again. No worked answer is shown."><path class="sk-f1" d="M182 16L418 16Q430 16 430 28L430 88Q430 100 418 100L182 100Q170 100 170 88L170 28Q170 16 182 16Z"/><path class="sk-l1" d="M180.2 14.8 C230.8 17.7, 276.5 17.4, 416.6 14.8 M181.5 15.9 C263.6 18.3, 347.5 18.3, 417.9 15.3 M418 16 C425.1 14.6, 429.7 19.7, 430.5 29.7 M418.7 16.6 C428.4 15.5, 430.5 19.7, 430.7 30.2 M430 29.9 C430.7 48.4, 431.3 65.2, 429.6 90 M429.3 28.1 C428.8 44.6, 430.1 59.5, 430.4 88.9 M430 88 C428.6 95.7, 425.1 99.9, 416.7 102.2 M431.3 88.6 C428.9 94.7, 423.5 101, 415.7 97.7 M418.1 99.6 C332.7 102.2, 244.4 100.8, 183.8 101.1 M417.2 100.8 C361.2 99.2, 303.3 99.5, 182.8 99.8 M182 100 C175.6 101.8, 172 95.5, 168.3 86.6 M183.5 98.3 C174.5 102.1, 169 97.1, 172.3 89.2 M169.6 89.7 C172.1 66.3, 171.7 50.1, 170.4 29.3 M169.5 86.9 C169.1 65, 169.6 43.9, 170.3 28.6 M170 28 C170.7 21.7, 174.5 14.4, 183.3 14 M170.8 29.6 C171.5 19.3, 174.8 16.8, 183.6 17.7 M182 16 C182 16, 182 16, 182 16 M182 16 C182 16, 182 16, 182 16"/><text class="sk-t sk-b" x="300" y="52" font-size="20" text-anchor="middle">1  try</text><text class="sk-t" x="300" y="77.6" font-size="20" text-anchor="middle">the model writes</text><path class="sk-f2" d="M334 236L578 236Q590 236 590 248L590 308Q590 320 578 320L334 320Q322 320 322 308L322 248Q322 236 334 236Z"/><path class="sk-l2" d="M334.8 237.6 C382.3 233.7, 433 234.5, 577.7 237 M333.8 235.2 C424.9 234.3, 514.7 235.7, 578.3 235.1 M578 236 C587.8 234.1, 590 238.7, 590.9 246.5 M577.8 236.4 C584.8 237.2, 588.8 240.7, 591.1 249.4 M590.3 246.1 C588.8 262.8, 590.1 277.1, 588 310 M590.3 248.3 C590.2 261.6, 589.4 273.5, 589 307.9 M590 308 C590.7 314, 584.6 322.1, 576.8 319.7 M591.1 306.5 C591.3 316.3, 585.7 320.1, 577.9 322 M576.8 320.3 C483.4 319.1, 387.6 320.6, 335.8 321.4 M578.5 320.8 C511 320.1, 442.2 319.7, 334 319.9 M334 320 C328.1 319.9, 324 313.9, 323.5 306.1 M332.3 318.4 C326.9 321.3, 321.9 316.9, 320.6 306.8 M320.6 306.5 C321.8 291.2, 322.6 272.1, 322.8 249.8 M322.2 307.5 C321.8 290.8, 321.1 274.5, 321.9 247.2 M322 248 C323.1 237.8, 327.6 235.1, 332.6 235.9 M323.2 248.9 C323.4 238.1, 325.1 234.4, 334 235.5 M334 236 C334 236, 334 236, 334 236 M334 236 C334 236, 334 236, 334 236"/><text class="sk-t sk-b" x="456" y="272" font-size="20" text-anchor="middle">2  score</text><text class="sk-t" x="456" y="297.6" font-size="20" text-anchor="middle">right: 1, wrong: 0</text><path class="sk-f3" d="M22 236L266 236Q278 236 278 248L278 308Q278 320 266 320L22 320Q10 320 10 308L10 248Q10 236 22 236Z"/><path class="sk-l3 sk-hatch" d="M12.9 239.1 C12.9 239.1, 12.9 239.1, 12.9 239.1 M12.9 239.1 C12.9 239.1, 12.9 239.1, 12.9 239.1 M12.3 252.9 C18.9 248.5, 20.5 243.9, 24.9 240.7 M13.1 253.3 C17.7 246.8, 22.3 242.2, 25.7 239.7 M14.4 267 C17.1 262.4, 25.1 255.8, 39.1 239.8 M12 267.6 C18.4 259.5, 26 251.6, 37.4 237.8 M13 280.7 C23.1 269.8, 31 260.5, 47.8 237.8 M13.4 279.1 C20.3 270.7, 29.6 260.6, 48.4 237.6 M11.7 294.6 C31.7 272.2, 50.4 251.7, 61.3 237.8 M13.5 292.7 C26.9 280.3, 38.8 263.4, 59.4 238.9 M13.7 309.2 C27.2 292.9, 37.6 279.7, 73.6 239.7 M12 307.1 C33.2 285.3, 55.2 261.9, 72.7 239.2 M16.6 319.2 C37.2 296.3, 57.7 275.3, 82.4 241 M14.3 319.3 C31.6 298.9, 49.3 277.8, 85.4 240 M28.9 318.7 C41 300.3, 55.1 282.2, 96.7 237.8 M26.1 319 C44 299.3, 59.5 281.6, 97.1 239.2 M39.4 319.9 C64.4 288.2, 88.5 257.2, 107.5 238.8 M39.9 319.8 C63.2 293, 86.2 263.5, 108.3 239.6 M51.8 318 C80.3 288.3, 105.3 260.5, 119.1 237.8 M52 318.1 C75.1 292.2, 98.7 264.2, 121.1 238.3 M61.2 319.7 C90.4 289.4, 116.8 256, 132.9 237.8 M62.3 317.9 C85.8 292.4, 108.3 266.4, 131.2 239.4 M73.9 317.8 C99.3 292.7, 122.5 264, 146 237.2 M74.9 319.8 C89.8 300.8, 107.3 279.5, 144.1 240 M87.8 317.8 C111 289.4, 134.7 263.7, 154.1 240.1 M86.1 319.7 C108.4 295.5, 127.9 269.8, 155.4 238.4 M100.2 317.1 C120.5 295.7, 140.6 269.5, 167.5 238.6 M99.2 319.3 C115.1 300.2, 133.8 280.4, 168.7 237.8 M110.1 318.3 C138 287.6, 165.6 257.2, 182 240.9 M110.2 319 C126.5 302.3, 141.3 284.6, 179.5 239.2 M124.7 317.3 C149.6 288.6, 174.4 257.2, 192.4 239.2 M121.8 319.4 C137.3 301.8, 152.2 285.9, 192.8 239.3 M133.1 319.9 C160.4 294.9, 180.8 266.4, 203.1 237.6 M135.4 319.4 C158.3 290.3, 182.8 263.6, 204.7 239.5 M147.7 317 C164.1 296.4, 182.7 277.4, 217.3 239.1 M147.1 318.2 C167.9 293.5, 190.2 270.8, 215.7 240.2 M158.5 319.8 C173.5 298.4, 193.6 280.2, 227.3 237.9 M157.4 319 C173 302.6, 186.3 286, 226.8 238.1 M171.2 316.8 C190.6 294.3, 214.3 269.8, 239 236.9 M169.4 319.2 C188.8 296.6, 207.4 275.4, 240.3 238.7 M183.8 318.1 C203.2 293.2, 227 263.4, 251.6 240.8 M182.2 318.6 C197.8 299.2, 216.1 279.3, 251.4 238 M192.6 317.2 C213.9 295.9, 234 269.4, 261.6 237.6 M194.8 319.2 C216.2 293.3, 239.5 266.6, 263.8 239.6 M204.9 321.3 C224.1 298, 241.6 277.6, 276.8 240.7 M205.4 319.2 C228.8 290.6, 253 264.3, 274.2 238.9 M217.9 318.4 C234.9 297.6, 254.6 277.6, 274 252.9 M217.9 318.1 C236.2 299, 253.7 279.6, 276.2 252.5 M227.7 320.3 C239.3 305.4, 251.1 298.4, 274.5 268.2 M229.6 318.9 C245.9 301.2, 261.3 282.2, 275.9 267.9 M243.7 320.4 C256 306.7, 268.6 288.4, 275.1 278.2 M242 317.7 C251.1 306.3, 261.4 295.1, 275.5 279.6 M252.5 320.1 C260.6 311.3, 265 308.9, 276.5 295 M254.1 317.7 C259.4 311.4, 267.1 304.7, 274.8 294.5 M264.9 319.9 C269.2 315.8, 270.4 313.9, 275.9 307.6 M265.9 318.8 C268.5 316, 270 314.1, 275.3 308"/><path class="sk-l3" d="M20.7 235.7 C69.7 240.1, 120 239.2, 264.2 237.7 M22.5 235.7 C73.5 237, 126.1 237.3, 265.3 236.5 M266 236 C272.4 237.5, 278.6 241.1, 279.7 248.8 M264.1 235.9 C275.7 235.6, 278.4 237.7, 280 247.9 M278.9 247.2 C275.6 263.8, 278.4 285, 277.1 310 M278 248.6 C277.2 267.8, 279 287.8, 278.7 308.2 M278 308 C278.3 315.2, 276.1 322, 265 319 M278.9 306.7 C278.9 314.5, 273 318.2, 265.2 320.7 M265.9 321.8 C207.3 318.2, 151.4 318.2, 23.8 318.6 M265.5 320.8 C182.5 320.1, 97.3 320, 22.2 320.2 M22 320 C12.8 320.4, 11.9 315, 9.2 309.5 M22.6 318.5 C15.8 319.7, 11.8 316.5, 11.5 307.2 M10.9 308.8 C11.3 296.6, 10.1 280.6, 11.6 246.4 M9.4 308.8 C11.2 290.3, 10.3 271.9, 9 249 M10 248 C12 239, 13.2 236.5, 24.2 235.3 M12.1 247.5 C11.1 240.8, 14.8 234.7, 23.9 235.9 M22 236 C22 236, 22 236, 22 236 M22 236 C22 236, 22 236, 22 236"/><text class="sk-t sk-b" x="144" y="272" font-size="20" text-anchor="middle">3  update</text><text class="sk-t" x="144" y="297.6" font-size="20" text-anchor="middle">more of the good tries</text><path class="sk-l1 sk-thick" d="M434.2 66.7 C445.9 77.7, 492.4 105.9, 503.5 133.3 C514.5 160.7, 500.9 214.8, 500.4 230.9 M433.2 66.2 C445.3 77.4, 494.1 104.6, 505.2 131.8 C516.3 159, 500.7 213.1, 500 229.5"/><path class="sk-l1" d="M500.1 230.6 C498.7 227.5, 498.5 225.4, 497 216.9 M499.7 230.1 C499.3 227.1, 498.3 223.5, 496.8 217.4"/><path class="sk-l1" d="M499.7 230.2 C501.9 227.9, 504.2 227, 510.3 221.7 M499.8 229.8 C502.6 227.8, 505.1 224.9, 509.8 221.2"/><path class="sk-l2 sk-thick" d="M315.8 277.4 C312.9 276, 302.4 279.9, 282.8 277.4 M317.9 278.8 C306.9 278, 297.9 278, 285 277.5"/><path class="sk-l2" d="M284.3 277.4 C285.9 277.3, 288.3 274.6, 295.2 272 M284.1 278 C287.8 275.9, 290.8 273.5, 294.9 271"/><path class="sk-l2" d="M283.9 278.6 C286.6 279.6, 288.8 280, 295.6 284.8 M284.2 277.7 C287.8 280.3, 291.7 282.9, 295 284.3"/><path class="sk-l3 sk-thick" d="M99.5 229.3 C99 213.1, 85 159.7, 96.1 132.4 C107.1 105.1, 154.3 76.5, 165.9 65.3 M100.9 231 C100.4 214.9, 84.7 160.8, 95.4 133.2 C106.2 105.7, 153.6 77.2, 165.3 65.9"/><path class="sk-l3" d="M166.6 65.7 C164.8 67.9, 163.4 70.1, 159.5 77.7 M165.7 65.9 C164 70.2, 161.4 74.5, 159.8 77.5"/><path class="sk-l3" d="M166.1 65.3 C164.1 65.2, 161.3 65.5, 153.4 65.4 M165.9 65.6 C163.5 65.7, 160.5 66.1, 153.4 65.7"/><text class="sk-t" x="300" y="160" font-size="20" text-anchor="middle">no worked answer</text><text class="sk-t" x="300" y="186" font-size="20" text-anchor="middle">is ever shown</text><text class="sk-t" x="300" y="372" font-size="20" text-anchor="middle">Thousands of rounds, one score each.</text></svg><figcaption>In short: reinforcement learning is a loop of try, score and update. The model never sees a worked answer, only the score of its own try.</figcaption></figure>

Here are the parts in the words of a language model. The **policy** $$\pi_\theta$$ is the model itself, with weights $$\theta$$. A prompt $$x$$ is the situation. Each token that the model writes is one **action**. The full response $$y$$ is one episode, and the **reward** $$r(x, y)$$ comes once, at the end. The goal is to make the average reward high:

$$
J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\, r(x, y) \,\big]
$$

Read it from the right. $$r(x, y)$$ is the reward of one response. $$y \sim \pi_\theta(\cdot \mid x)$$ means that the response is sampled from the model for the prompt $$x$$. $$\mathbb{E}$$ is the average over all such samples, each weighted by its probability. Written out, it is the sum $$\sum_y \pi_\theta(y \mid x)\, r(x, y)$$ over every possible response.

So $$J(\theta)$$ is the reward that the model with weights $$\theta$$ gets on average. This goal is a definition, a choice of what to want. Training then averages it over many prompts too.

A tiny example. The reward is 1 for a right answer and 0 for a wrong one. If the model is right in 3 of 10 tries, our estimate of $$J$$ is 0.3. The true $$J$$ is the average over endless tries. Training should raise that number.

Training needs a **gradient**: a list of slopes, one for each weight. A small enough step along it raises the quantity, unless all the slopes are zero. We cannot take the gradient of a rule like "is the number right". But in 1992, [Williams](https://doi.org/10.1007/BF00992696) showed a way around it, the **REINFORCE** estimate. Sample a response, then push its log-probability up in proportion to its reward:

$$
\nabla_\theta J = \mathbb{E}\big[\, (r(x, y) - b)\, \nabla_\theta \log \pi_\theta(y \mid x) \,\big],
\qquad
\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})
$$

Read the left formula. $$\nabla_\theta \log \pi_\theta(y \mid x)$$ is the direction that makes this response more likely. $$r - b$$ says how far to go, and in which direction. $$b$$ is a **baseline**, a number that must not depend on the sampled response. The right formula says that the log-probability of a response is the sum over its tokens. So every token of the response is pushed with the same weight, $$r - b$$, whether it was a good step or a bad one.

> [!PAPER] Schulman et al. (2017), PPO · §2.1 · page 2
> [![The policy gradient estimator of the PPO paper: the expected gradient of the log policy times the advantage estimate](/img/papers/deepseek-r1/pb-ppo-pg.png)](/img/papers/deepseek-r1/pb-ppo-pg.png)
>
> **What it says:** "The most commonly used gradient estimator has the form" $$\hat{g} = \hat{\mathbb{E}}_t[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\hat{A}_t]$$, where $$\hat{A}_t$$ "is an estimator of the advantage function at timestep t".
>
> **What it means:**
>
> This is REINFORCE with the baseline built in. The hat on $$\hat{\mathbb{E}}_t$$ means a mean over the tokens of a batch of samples, not an exact average. $$\hat{A}_t$$, the **advantage**, estimates how much better this action is than the average action from the same point. In the simplest form, it is all the reward still to come, minus the baseline. A positive advantage pushes this action up, and a negative one pushes it down. The pushes of other samples can outweigh that.
>
> For a language model, the state $$s_t$$ is the prompt plus the tokens so far, and the action $$a_t$$ is the next token. GRPO in [Part 2](part-2-grpo.md) is, at its heart, a new way to compute $$\hat{A}_t$$.

### Where the formula comes from

The formula looks like a trick, so here it is in four moves. [The maths page of the DeepSeek section](/writings/deepseek-the-maths-of-learning-to-reason/) takes the same road more slowly, with another example.

**Move 1: write the average as a sum, and take the slope.** The reward of a given response does not depend on the weights. Only its probability does. So the slope passes the reward by:

$$
\nabla_\theta J = \sum_y r(x, y)\, \nabla_\theta \pi_\theta(y \mid x)
$$

This is right but useless. The sum runs over every possible response, and no probability stands in front, so we cannot estimate it from samples.

**Move 2: bring the probability back.** The slope of $$\log f$$ is the slope of $$f$$ divided by $$f$$. Multiply both sides by $$f$$, and you get $$\nabla \pi = \pi\, \nabla \log \pi$$. Put that into the sum:

$$
\nabla_\theta J = \sum_y \pi_\theta(y \mid x)\, r(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x) = \mathbb{E}\big[\, r(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x) \,\big]
$$

Each term now has its probability in front, so the sum is an average over the model's own samples. You sample a few responses and take the mean. The reward is only a number that you multiply by. So it can come from any program, even one with no slope.

**Move 3: subtract a baseline for free.** What does a constant $$b$$ add to the average? Use move 2 backwards:

$$
\sum_y \pi_\theta(y \mid x)\, b\, \nabla_\theta \log \pi_\theta(y \mid x) = b \sum_y \nabla_\theta \pi_\theta(y \mid x) = b\, \nabla_\theta \sum_y \pi_\theta(y \mid x) = b\, \nabla_\theta 1 = 0
$$

The probabilities always add up to 1, and the slope of a constant is 0. So such a baseline never changes the average. The proof takes $$b$$ out of the sum, so $$b$$ must not depend on the response.

**Move 4: go from the response to its tokens.** The probability of a response is a product of token probabilities, as in the section on the loss. The log makes it a sum. That is the right half of the formula.

Williams proves this case as Theorem 2: one reward at the end of an episode of many steps. His Equation 11 is our formula in other symbols. The textbook of [Sutton and Barto](http://incompleteideas.net/book/the-book-2nd.html) has the baseline proof as the step after Equation 13.10.

### Why a baseline helps

Our tiny "model" picks one of four answers with probabilities 0.3875, 0.235, 0.1425 and 0.235. Only answer 2 is right, with reward 1. Its four parameters $$\theta_0$$ to $$\theta_3$$ are the four logits. Answers count from 0, so answer 2 is the third entry. For such a softmax policy, the slope of the log-probability has a short form:

$$
\frac{\partial \log \pi(a)}{\partial \theta_j} = \mathbb{1}[a = j] - \pi(j)
$$

To see it, write the log of the softmax: $$\log \pi(a) = \theta_a - \log \sum_k e^{\theta_k}$$. The first part has slope 1 for the logit $$\theta_a$$ and 0 for the others. The second part has the slope $$e^{\theta_j} / \sum_k e^{\theta_k}$$, which is $$\pi(j)$$ again.

So a sample of answer 2, with reward 1 and no baseline, gives the gradient estimate $$[-0.3875, -0.235, 0.8575, -0.235]$$: up for answer 2, down for the rest. A wrong sample has reward 0 and changes nothing.

With four answers we can also write down the exact gradient, with no sampling. Put the slope into the average of move 2. The part with $$\mathbb{1}[a = j]$$ leaves $$\pi(j)\, r(j)$$. The part with $$-\pi(j)$$ leaves $$-\pi(j)$$ times the mean reward $$J$$:

$$
\frac{\partial J}{\partial \theta_j} = \pi(j)\, \big(r(j) - J\big)
$$

The logit of an answer rises only if its reward is above the mean. For answer 2, this is $$0.1425 \times (1 - 0.1425) = 0.1222$$. The baseline is already hidden in the exact gradient.

Now add 5 to every reward. The true gradient does not change, because only differences matter. But a wrong answer now gets pushed *up* with weight 5, and only on average do the right answers win.

A baseline near the mean reward takes the 5 away again. The mean reward is now $$5 + 0.1425 = 5.1425$$. With that as the baseline, a wrong answer has the weight $$5 - 5.1425 = -0.1425$$, about $$-0.14$$. A right answer has $$6 - 5.1425 = +0.8575$$, about $$+0.86$$. These are the weights of the game without the shift.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="The same game with 5 added to every reward. Without a baseline, a wrong answer has weight 5 and a right one 6, so both are pushed up. With a baseline of 5.14, the wrong answer has weight minus 0.14 and the right one plus 0.86."><text class="sk-t sk-b" x="16" y="32" font-size="23" text-anchor="start">every reward + 5</text><text class="sk-t sk-c2 sk-b" x="16" y="72" font-size="20" text-anchor="start">no baseline</text><text class="sk-t sk-cq" x="584" y="72" font-size="19.5" text-anchor="end">weight = reward</text><path class="sk-l0" d="M39.1 139.4 C146 141.7, 250.5 141.6, 565.3 139.4 M39.8 139.9 C223.4 142.6, 407.9 142.6, 566 139.7"/><path class="sk-l0" d="M572.3 140.7 C569.6 141.1, 568.2 142.8, 560.7 147.1 M571.9 139.7 C568 142.3, 563.6 145.4, 561 146.3"/><path class="sk-l0" d="M571.9 140.3 C570.2 138, 567.1 137.5, 561.2 133.1 M572.1 140.1 C567.6 137.1, 563.6 134.8, 561.2 133.6"/><path class="sk-l0" d="M58.7 131.7 C59.1 136.6, 60.5 139, 58.3 149.7 M60.5 131.7 C59.6 134.7, 60 138.3, 59.3 148.5"/><text class="sk-t" x="60" y="172" font-size="20" text-anchor="middle">0</text><path class="sk-l0" d="M461.3 130.8 C460.6 135.9, 461.8 139.3, 459.4 148.3 M460.8 132.8 C460.6 136.6, 460.7 140.1, 459.7 148.2"/><text class="sk-t" x="460" y="172" font-size="20" text-anchor="middle">5</text><path class="sk-l0" d="M540.3 133.4 C538.2 135.2, 539.2 139.5, 540.4 146.9 M539.3 132.2 C540.3 136.8, 540.1 140.1, 540 148"/><text class="sk-t" x="540" y="172" font-size="20" text-anchor="middle">6</text><circle class="sk-fbad" cx="460" cy="140" r="9"/><path class="sk-lbad" d="M461.6 132.3 C463.5 132.6, 466.2 133.8, 467.3 134.9 C468.4 135.9, 468.4 137, 468.3 138.7 C468.1 140.4, 467.4 143.3, 466.2 144.9 C465.1 146.4, 462.7 147.8, 461.1 148.1 C459.5 148.4, 458.2 147.4, 456.6 146.6 C454.9 145.9, 452 145.4, 451.2 143.7 C450.4 142, 451 138.1, 451.7 136.5 C452.4 134.8, 453.8 134.4, 455.5 133.7 C457.3 133.1, 461.2 132.7, 462.3 132.4 C463.5 132.2, 462.5 132.4, 462.4 132.3 M455.9 133.1 C457.2 132, 459.7 130.4, 461.2 130.9 C462.8 131.3, 463.7 134.2, 465.1 135.8 C466.4 137.4, 469.2 138.8, 469.3 140.5 C469.3 142.3, 466.9 145.3, 465.4 146.5 C463.8 147.6, 461.3 147.1, 459.9 147.5 C458.6 147.9, 458.4 149.4, 457.2 148.9 C456.1 148.3, 453.7 146.4, 453 144.1 C452.4 141.9, 453 137.5, 453.2 135.5 C453.5 133.6, 454.2 133, 454.4 132.5 C454.7 132, 454.2 132.5, 454.8 132.5"/><circle class="sk-f3" cx="540" cy="140" r="9"/><path class="sk-l3" d="M537.8 132.4 C539.3 132.1, 542.2 131.6, 543.9 132.4 C545.6 133.1, 547.6 135.3, 548.1 137.1 C548.6 138.9, 547.4 141.6, 546.8 143.2 C546.3 144.8, 546.1 145.8, 544.8 146.7 C543.4 147.7, 540.5 148.8, 538.7 148.7 C536.8 148.7, 535 147.9, 533.8 146.3 C532.5 144.7, 530.9 141.1, 531 139.1 C531.1 137.1, 533 135.5, 534.3 134.4 C535.6 133.2, 537.9 132.7, 538.9 132.2 C539.9 131.6, 540.3 131.2, 540.2 131.1 M542.4 133.2 C543.5 133.6, 545.1 134, 546.2 135.8 C547.3 137.5, 548.9 141.9, 548.9 143.6 C548.9 145.3, 547.7 145.1, 546.3 145.9 C544.9 146.8, 542.9 148.3, 540.7 148.6 C538.4 148.8, 534.1 148.6, 532.9 147.4 C531.6 146.3, 533.1 143.6, 533 141.7 C532.8 139.7, 531.4 137.5, 532.1 135.6 C532.7 133.7, 535.1 131, 537 130.4 C538.8 129.7, 542 131.6, 543.1 131.8 C544.2 132, 543.7 131.2, 543.6 131.6"/><text class="sk-t sk-cbad" x="452" y="112" font-size="19.5" text-anchor="end">wrong +5</text><text class="sk-t sk-c3 sk-b" x="548" y="112" font-size="19.5" text-anchor="start">+6</text><text class="sk-t" x="200" y="112" font-size="19.5" text-anchor="middle">both are pushed up</text><path class="sk-l0 sk-dash" d="M16.4 199.3 C129.3 203.5, 243.1 202, 584 200.8 M16.1 200 C198.2 198.7, 379.5 198.4, 583.7 199.7"/><text class="sk-t sk-c3 sk-b" x="16" y="236" font-size="20" text-anchor="start">with a baseline</text><text class="sk-t sk-cq" x="584" y="236" font-size="19.5" text-anchor="end">weight = reward − 5.14</text><path class="sk-l0" d="M59.9 320.7 C157.6 319.6, 255 318.6, 546.6 320.1 M60.3 319.6 C226 320.3, 392.2 320.7, 545.9 319.6"/><path class="sk-l0" d="M98.7 312.3 C98.7 315, 98.6 317.2, 98.7 326.8 M100.9 312.4 C99.6 317.7, 99.6 323.7, 100.1 328.7"/><path class="sk-l0" d="M501.3 311.4 C500.2 314.3, 499.9 317.4, 499.7 328.9 M499.4 311.8 C501 317.8, 500.7 323.8, 500.5 328.5"/><text class="sk-t" x="100" y="354" font-size="20" text-anchor="middle">5</text><text class="sk-t" x="500" y="354" font-size="20" text-anchor="middle">6</text><path class="sk-l4 sk-dash" d="M157.3 284.1 C159.4 299.9, 158.7 317.1, 158 365.4 M156.6 284.9 C157 301.9, 156.2 319.6, 158.1 366.3"/><text class="sk-t sk-c4" x="157" y="390" font-size="19.5" text-anchor="start">baseline 5.14</text><circle class="sk-fbad" cx="100" cy="320" r="9"/><path class="sk-lbad" d="M102.3 311 C103.8 311.6, 105.5 314.6, 106.3 316.4 C107.2 318.3, 107.8 320.3, 107.6 322.1 C107.4 323.9, 106.3 325.9, 105 327.1 C103.8 328.2, 102.2 328.8, 100.3 329 C98.4 329.1, 95.2 329.2, 93.7 327.8 C92.3 326.5, 91.7 322.9, 91.5 320.9 C91.3 318.9, 91.8 317.6, 92.7 315.9 C93.6 314.3, 95 311.7, 96.9 310.9 C98.7 310.1, 102.7 311, 103.9 311.1 C105.1 311.2, 104 311, 104 311.4 M102.9 310.6 C104.7 310.9, 108.7 313, 109.5 315 C110.3 317, 108.6 320.6, 107.8 322.6 C107 324.6, 106.7 326, 105 327.1 C103.2 328.2, 99.2 329.3, 97.3 329.2 C95.5 329.1, 94.6 328.1, 93.8 326.5 C93.1 324.8, 92.6 321.7, 92.8 319.5 C92.9 317.2, 94.1 314.5, 94.8 313.1 C95.4 311.8, 95.3 311.6, 96.8 311.3 C98.2 310.9, 102 310.7, 103.5 310.9 C104.9 311.1, 105.5 312.3, 105.6 312.4"/><circle class="sk-f3" cx="500" cy="320" r="9"/><path class="sk-l3" d="M500.7 310.6 C502.3 310.5, 504.3 312.2, 505.5 313.4 C506.7 314.7, 507.8 316.1, 507.9 318.1 C508 320.1, 507 323.9, 506 325.6 C505 327.2, 503.6 327.6, 501.9 328.1 C500.1 328.5, 497.3 329, 495.6 328.3 C493.8 327.6, 492.1 325.5, 491.4 323.9 C490.7 322.3, 490.9 320.3, 491.5 318.5 C492.2 316.8, 493.7 314.7, 495.3 313.4 C496.9 312, 500.1 310.6, 501 310.4 C501.9 310.1, 500.6 311.6, 500.7 312 M503.8 310.5 C505.3 311, 507.2 312.1, 507.7 313.9 C508.2 315.7, 507.1 319, 506.9 321.3 C506.7 323.7, 507.5 326.8, 506.5 327.9 C505.6 329.1, 503 328.5, 501.1 328.3 C499.2 328, 496.5 327.7, 495.1 326.4 C493.8 325, 493.4 321.8, 492.9 320.2 C492.4 318.6, 491.5 318.3, 492.2 316.9 C492.8 315.5, 495.1 313, 496.9 311.9 C498.7 310.7, 502.3 310.1, 503.2 310 C504.1 309.9, 502.7 310.8, 502.3 311.3"/><path class="sk-l3 sk-thick" d="M160.6 299.4 C226.1 301.3, 294.9 301.6, 494.4 299 M160.5 300.6 C250.6 299.2, 340.9 298.8, 494.2 299.7"/><path class="sk-l3" d="M493.9 299.3 C492.1 300.9, 489.2 302.8, 483.5 307.1 M493.6 300 C490.8 302.2, 487.5 303.7, 483.1 306.4"/><path class="sk-l3" d="M493.4 300.4 C491.2 299.4, 489.8 297.5, 482.5 293.1 M493.8 299.7 C490.4 298.1, 486.7 296.1, 482.5 292.9"/><text class="sk-t sk-c3 sk-b" x="330" y="286" font-size="20" text-anchor="middle">right: +0.86</text><path class="sk-lbad" d="M154.6 300.1 C143.6 300.6, 136.4 300.2, 106.2 302 M152.8 300.7 C138.4 300.9, 121.8 300.6, 105.4 300.9"/><path class="sk-lbad" d="M106.1 299.6 C108.9 298.7, 110.3 297.7, 117.7 293.4 M106.1 300 C110.2 297.7, 113.7 295, 117.1 293.5"/><path class="sk-lbad" d="M105.7 299.2 C108 301.2, 110.8 303.2, 116.6 306.2 M106.2 299.7 C110.1 302.5, 114.5 305.3, 117.3 306.8"/><text class="sk-t sk-cbad" x="100" y="286" font-size="19.5" text-anchor="middle">−0.14</text><text class="sk-t" x="584" y="418" font-size="20" text-anchor="end">Now only the right answer goes up.</text></svg><figcaption>In short: with 5 added to every reward, each answer is pushed up unless a baseline is subtracted. A baseline at the mean reward, 5.14, leaves a small push down for a wrong answer and a push up for a right one.</figcaption></figure>

Here is the check, with 200,000 samples:

```python
def grad_log_pi(theta, a):
    """Method 1: d log pi(a) / d theta for a softmax policy = one_hot(a) - pi.   (4,)"""
    g = -softmax(theta)
    g[a] += 1.0
    return g
```

```python
        g = (r - b)[:, None] * glp                      # (S, 4): one REINFORCE estimate per sample
        mean = g.mean(0)
        var = g.var(0).sum()                            # total variance over the 4 entries
```

```text
== 1. REINFORCE: a policy picks one of 4 answers; only answer 2 is right (reward 1, else 0)
  pi = [0.3875, 0.235, 0.1425, 0.235]   expected reward J = 0.1425
  exact gradient dJ/dtheta = pi * (r - J) = [-0.0552, -0.0335, 0.1222, -0.0335]
  grad log pi(a=2): ours [-0.3875, -0.235, 0.8575, -0.235]   autograd [-0.3875, -0.235, 0.8575, -0.235]
  exact gradient by autograd           [-0.0552, -0.0335, 0.1222, -0.0335]
  rewards +0, no baseline    : mean of 200,000 estimates [-0.0554, -0.0336, 0.1227, -0.0336]  variance 0.1221
  rewards +0, baseline b = J : mean of 200,000 estimates [-0.0554, -0.0338, 0.1226, -0.0334]  variance 0.0961
  rewards +5, no baseline    : mean of 200,000 estimates [-0.0554, -0.0272, 0.1254, -0.0428]  variance 19.5260
  rewards +5, baseline b = J : mean of 200,000 estimates [-0.0554, -0.0338, 0.1226, -0.0334]  variance 0.0961
```

Method 2, PyTorch's autograd, gives the same $$\nabla \log \pi$$ and the same exact gradient as our formulas. All four estimates have the right mean, up to sampling noise, because $$\nabla \log \pi$$ is zero on average. But the variance falls from 0.1221 to 0.0961 with 0/1 rewards, and from 19.5 to 0.0961 with shifted rewards.

With only four answers, the variance too has an exact value. It is the mean squared length of one estimate, minus the squared length of the true gradient:

$$
\text{Var} = \sum_a \pi(a)\, (r(a) - b)^2\, \lVert \nabla \log \pi(a) \rVert^2 - \lVert \nabla J \rVert^2
$$

The baseline appears only in the first part, as a square. A useless 5 in every weight becomes a useless 25. The formula gives 19.52 without a baseline and 0.0959 with one, close to the sampled 19.5260 and 0.0961.

The mean reward is a good baseline, not always the best one. Only the first part of the formula contains $$b$$. Set its slope to zero, and you get the best baseline, a weighted mean of the rewards:

$$
b^* = \frac{\sum_a w_a\, r(a)}{\sum_a w_a}, \qquad w_a = \pi(a)\, \lVert \nabla \log \pi(a) \rVert^2
$$

Rewards count more when their answer moves the weights more. For the 0/1 rewards, this is $$0.14194 / 0.71911 = 0.1974$$, and the variance there is 0.0937. The gain over the mean is small, and the mean is easy to measure.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_rb_cloud"></div><figcaption>The four-answer game as a cloud. Each of the 200 dots is the mean of 100 REINFORCE estimates, and the arrow is the true gradient. With 5 added to every reward and no baseline, the dots fly far apart, and 50 of the 200 point away from the true direction. With the mean reward as the baseline, all 200 sit close to the tip of the arrow.</figcaption></figure>

Variance decides whether training works. We trained the same tiny policy for 300 steps, one sample per step, with 200 random seeds. Here the baseline is not the exact $$J$$. It is a running mean of the rewards seen so far, which starts at 0. Williams describes the same scheme in his Equation 10. One step samples an answer $$a_n$$ with reward $$r_n$$, and then makes two updates:

$$
\theta_{n+1} = \theta_n + \eta\, (r_n - b_n)\, \nabla_\theta \log \pi_{\theta_n}(a_n), \qquad b_{n+1} = b_n + \alpha\, (r_n - b_n)
$$

$$\eta$$ is the learning rate and $$\alpha$$ the speed of the mean. Both are 0.1 in our run. If the first sample is answer 2 with reward 1, its probability goes from 0.1425 to 0.1573, and the baseline goes from 0 to 0.1. The result after 300 steps:

```text
  rewards +0, no baseline     : step 50 mean 0.332, step 300 mean 0.960, worst seed 0.950, seeds below 0.5 at the end 0/200
  rewards +0, baseline        : step 50 mean 0.332, step 300 mean 0.959, worst seed 0.927, seeds below 0.5 at the end 0/200
  rewards +5, no baseline     : step 50 mean 0.270, step 300 mean 0.428, worst seed 0.001, seeds below 0.5 at the end 112/200
  rewards +5, baseline        : step 50 mean 0.333, step 300 mean 0.953, worst seed 0.872, seeds below 0.5 at the end 0/200
```

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="Probability of the right answer during REINFORCE training, average of 200 seeds. With every reward shifted up by 5, training without a baseline stalls; with a baseline it learns as fast as with 0/1 rewards."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="560" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0.00</text><line class="grid" x1="64" y1="195.0" x2="560" y2="195.0"/><text class="t-tick" x="56.0" y="199.0" text-anchor="end">0.25</text><line class="grid" x1="64" y1="140.0" x2="560" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="85.0" x2="560" y2="85.0"/><text class="t-tick" x="56.0" y="89.0" text-anchor="end">0.75</text><line class="grid" x1="64" y1="30.0" x2="560" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.00</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="149.5" y="270.0" text-anchor="middle">51</text><text class="t-tick" x="235.0" y="270.0" text-anchor="middle">101</text><text class="t-tick" x="320.6" y="270.0" text-anchor="middle">151</text><text class="t-tick" x="406.1" y="270.0" text-anchor="middle">201</text><text class="t-tick" x="491.6" y="270.0" text-anchor="middle">251</text><text class="t-tick" x="560.0" y="270.0" text-anchor="middle">291</text><line class="axis" x1="64" y1="250" x2="560" y2="250"/><polyline class="l1" points="64.0,217.7 81.1,208.2 98.2,204.7 115.3,199.3 132.4,193.6 149.5,189.5 166.6,182.0 183.7,180.2 200.8,176.7 217.9,171.5 235.0,168.3 252.1,168.0 269.2,166.9 286.3,165.2 303.4,166.2 320.6,168.3 337.7,165.2 354.8,163.3 371.9,161.3 389.0,158.1 406.1,157.8 423.2,157.4 440.3,157.5 457.4,157.1 474.5,155.4 491.6,155.6 508.7,157.2 525.8,156.8 542.9,156.9 560.0,157.0"/><g class="mark"><title>+5, no baseline, 1: 0.15</title><circle class="s1 ring" cx="64.0" cy="217.7" r="5"/></g><g class="mark"><title>+5, no baseline, 11: 0.19</title><circle class="s1 ring" cx="81.1" cy="208.2" r="5"/></g><g class="mark"><title>+5, no baseline, 21: 0.21</title><circle class="s1 ring" cx="98.2" cy="204.7" r="5"/></g><g class="mark"><title>+5, no baseline, 31: 0.23</title><circle class="s1 ring" cx="115.3" cy="199.3" r="5"/></g><g class="mark"><title>+5, no baseline, 41: 0.26</title><circle class="s1 ring" cx="132.4" cy="193.6" r="5"/></g><g class="mark"><title>+5, no baseline, 51: 0.28</title><circle class="s1 ring" cx="149.5" cy="189.5" r="5"/></g><g class="mark"><title>+5, no baseline, 61: 0.31</title><circle class="s1 ring" cx="166.6" cy="182.0" r="5"/></g><g class="mark"><title>+5, no baseline, 71: 0.32</title><circle class="s1 ring" cx="183.7" cy="180.2" r="5"/></g><g class="mark"><title>+5, no baseline, 81: 0.33</title><circle class="s1 ring" cx="200.8" cy="176.7" r="5"/></g><g class="mark"><title>+5, no baseline, 91: 0.36</title><circle class="s1 ring" cx="217.9" cy="171.5" r="5"/></g><g class="mark"><title>+5, no baseline, 101: 0.37</title><circle class="s1 ring" cx="235.0" cy="168.3" r="5"/></g><g class="mark"><title>+5, no baseline, 111: 0.37</title><circle class="s1 ring" cx="252.1" cy="168.0" r="5"/></g><g class="mark"><title>+5, no baseline, 121: 0.38</title><circle class="s1 ring" cx="269.2" cy="166.9" r="5"/></g><g class="mark"><title>+5, no baseline, 131: 0.39</title><circle class="s1 ring" cx="286.3" cy="165.2" r="5"/></g><g class="mark"><title>+5, no baseline, 141: 0.38</title><circle class="s1 ring" cx="303.4" cy="166.2" r="5"/></g><g class="mark"><title>+5, no baseline, 151: 0.37</title><circle class="s1 ring" cx="320.6" cy="168.3" r="5"/></g><g class="mark"><title>+5, no baseline, 161: 0.39</title><circle class="s1 ring" cx="337.7" cy="165.2" r="5"/></g><g class="mark"><title>+5, no baseline, 171: 0.39</title><circle class="s1 ring" cx="354.8" cy="163.3" r="5"/></g><g class="mark"><title>+5, no baseline, 181: 0.40</title><circle class="s1 ring" cx="371.9" cy="161.3" r="5"/></g><g class="mark"><title>+5, no baseline, 191: 0.42</title><circle class="s1 ring" cx="389.0" cy="158.1" r="5"/></g><g class="mark"><title>+5, no baseline, 201: 0.42</title><circle class="s1 ring" cx="406.1" cy="157.8" r="5"/></g><g class="mark"><title>+5, no baseline, 211: 0.42</title><circle class="s1 ring" cx="423.2" cy="157.4" r="5"/></g><g class="mark"><title>+5, no baseline, 221: 0.42</title><circle class="s1 ring" cx="440.3" cy="157.5" r="5"/></g><g class="mark"><title>+5, no baseline, 231: 0.42</title><circle class="s1 ring" cx="457.4" cy="157.1" r="5"/></g><g class="mark"><title>+5, no baseline, 241: 0.43</title><circle class="s1 ring" cx="474.5" cy="155.4" r="5"/></g><g class="mark"><title>+5, no baseline, 251: 0.43</title><circle class="s1 ring" cx="491.6" cy="155.6" r="5"/></g><g class="mark"><title>+5, no baseline, 261: 0.42</title><circle class="s1 ring" cx="508.7" cy="157.2" r="5"/></g><g class="mark"><title>+5, no baseline, 271: 0.42</title><circle class="s1 ring" cx="525.8" cy="156.8" r="5"/></g><g class="mark"><title>+5, no baseline, 281: 0.42</title><circle class="s1 ring" cx="542.9" cy="156.9" r="5"/></g><g class="mark"><title>+5, no baseline, 291: 0.42</title><circle class="s1 ring" cx="560.0" cy="157.0" r="5"/></g><polyline class="l2" points="64.0,217.7 81.1,209.6 98.2,202.9 115.3,195.0 132.4,185.5 149.5,175.6 166.6,165.1 183.7,153.8 200.8,142.4 217.9,131.0 235.0,120.3 252.1,110.5 269.2,100.8 286.3,92.8 303.4,84.8 320.6,78.1 337.7,72.1 354.8,66.9 371.9,62.4 389.0,58.5 406.1,55.2 423.2,52.4 440.3,50.0 457.4,48.0 474.5,46.2 491.6,44.8 508.7,43.5 525.8,42.6 542.9,41.7 560.0,41.0"/><g class="mark"><title>+5, baseline, 1: 0.15</title><circle class="s2 ring" cx="64.0" cy="217.7" r="5"/></g><g class="mark"><title>+5, baseline, 11: 0.18</title><circle class="s2 ring" cx="81.1" cy="209.6" r="5"/></g><g class="mark"><title>+5, baseline, 21: 0.21</title><circle class="s2 ring" cx="98.2" cy="202.9" r="5"/></g><g class="mark"><title>+5, baseline, 31: 0.25</title><circle class="s2 ring" cx="115.3" cy="195.0" r="5"/></g><g class="mark"><title>+5, baseline, 41: 0.29</title><circle class="s2 ring" cx="132.4" cy="185.5" r="5"/></g><g class="mark"><title>+5, baseline, 51: 0.34</title><circle class="s2 ring" cx="149.5" cy="175.6" r="5"/></g><g class="mark"><title>+5, baseline, 61: 0.39</title><circle class="s2 ring" cx="166.6" cy="165.1" r="5"/></g><g class="mark"><title>+5, baseline, 71: 0.44</title><circle class="s2 ring" cx="183.7" cy="153.8" r="5"/></g><g class="mark"><title>+5, baseline, 81: 0.49</title><circle class="s2 ring" cx="200.8" cy="142.4" r="5"/></g><g class="mark"><title>+5, baseline, 91: 0.54</title><circle class="s2 ring" cx="217.9" cy="131.0" r="5"/></g><g class="mark"><title>+5, baseline, 101: 0.59</title><circle class="s2 ring" cx="235.0" cy="120.3" r="5"/></g><g class="mark"><title>+5, baseline, 111: 0.63</title><circle class="s2 ring" cx="252.1" cy="110.5" r="5"/></g><g class="mark"><title>+5, baseline, 121: 0.68</title><circle class="s2 ring" cx="269.2" cy="100.8" r="5"/></g><g class="mark"><title>+5, baseline, 131: 0.71</title><circle class="s2 ring" cx="286.3" cy="92.8" r="5"/></g><g class="mark"><title>+5, baseline, 141: 0.75</title><circle class="s2 ring" cx="303.4" cy="84.8" r="5"/></g><g class="mark"><title>+5, baseline, 151: 0.78</title><circle class="s2 ring" cx="320.6" cy="78.1" r="5"/></g><g class="mark"><title>+5, baseline, 161: 0.81</title><circle class="s2 ring" cx="337.7" cy="72.1" r="5"/></g><g class="mark"><title>+5, baseline, 171: 0.83</title><circle class="s2 ring" cx="354.8" cy="66.9" r="5"/></g><g class="mark"><title>+5, baseline, 181: 0.85</title><circle class="s2 ring" cx="371.9" cy="62.4" r="5"/></g><g class="mark"><title>+5, baseline, 191: 0.87</title><circle class="s2 ring" cx="389.0" cy="58.5" r="5"/></g><g class="mark"><title>+5, baseline, 201: 0.89</title><circle class="s2 ring" cx="406.1" cy="55.2" r="5"/></g><g class="mark"><title>+5, baseline, 211: 0.90</title><circle class="s2 ring" cx="423.2" cy="52.4" r="5"/></g><g class="mark"><title>+5, baseline, 221: 0.91</title><circle class="s2 ring" cx="440.3" cy="50.0" r="5"/></g><g class="mark"><title>+5, baseline, 231: 0.92</title><circle class="s2 ring" cx="457.4" cy="48.0" r="5"/></g><g class="mark"><title>+5, baseline, 241: 0.93</title><circle class="s2 ring" cx="474.5" cy="46.2" r="5"/></g><g class="mark"><title>+5, baseline, 251: 0.93</title><circle class="s2 ring" cx="491.6" cy="44.8" r="5"/></g><g class="mark"><title>+5, baseline, 261: 0.94</title><circle class="s2 ring" cx="508.7" cy="43.5" r="5"/></g><g class="mark"><title>+5, baseline, 271: 0.94</title><circle class="s2 ring" cx="525.8" cy="42.6" r="5"/></g><g class="mark"><title>+5, baseline, 281: 0.95</title><circle class="s2 ring" cx="542.9" cy="41.7" r="5"/></g><g class="mark"><title>+5, baseline, 291: 0.95</title><circle class="s2 ring" cx="560.0" cy="41.0" r="5"/></g><polyline class="l3" points="64.0,218.2 81.1,213.5 98.2,206.8 115.3,198.7 132.4,188.3 149.5,175.4 166.6,160.6 183.7,143.7 200.8,126.8 217.9,110.5 235.0,96.6 252.1,85.3 269.2,76.3 286.3,69.0 303.4,63.4 320.6,59.0 337.7,55.4 354.8,52.6 371.9,50.3 389.0,48.3 406.1,46.7 423.2,45.4 440.3,44.2 457.4,43.2 474.5,42.3 491.6,41.5 508.7,40.8 525.8,40.2 542.9,39.7 560.0,39.2"/><g class="mark"><title>0/1, no baseline, 1: 0.14</title><circle class="s3 ring" cx="64.0" cy="218.2" r="5"/></g><g class="mark"><title>0/1, no baseline, 11: 0.17</title><circle class="s3 ring" cx="81.1" cy="213.5" r="5"/></g><g class="mark"><title>0/1, no baseline, 21: 0.20</title><circle class="s3 ring" cx="98.2" cy="206.8" r="5"/></g><g class="mark"><title>0/1, no baseline, 31: 0.23</title><circle class="s3 ring" cx="115.3" cy="198.7" r="5"/></g><g class="mark"><title>0/1, no baseline, 41: 0.28</title><circle class="s3 ring" cx="132.4" cy="188.3" r="5"/></g><g class="mark"><title>0/1, no baseline, 51: 0.34</title><circle class="s3 ring" cx="149.5" cy="175.4" r="5"/></g><g class="mark"><title>0/1, no baseline, 61: 0.41</title><circle class="s3 ring" cx="166.6" cy="160.6" r="5"/></g><g class="mark"><title>0/1, no baseline, 71: 0.48</title><circle class="s3 ring" cx="183.7" cy="143.7" r="5"/></g><g class="mark"><title>0/1, no baseline, 81: 0.56</title><circle class="s3 ring" cx="200.8" cy="126.8" r="5"/></g><g class="mark"><title>0/1, no baseline, 91: 0.63</title><circle class="s3 ring" cx="217.9" cy="110.5" r="5"/></g><g class="mark"><title>0/1, no baseline, 101: 0.70</title><circle class="s3 ring" cx="235.0" cy="96.6" r="5"/></g><g class="mark"><title>0/1, no baseline, 111: 0.75</title><circle class="s3 ring" cx="252.1" cy="85.3" r="5"/></g><g class="mark"><title>0/1, no baseline, 121: 0.79</title><circle class="s3 ring" cx="269.2" cy="76.3" r="5"/></g><g class="mark"><title>0/1, no baseline, 131: 0.82</title><circle class="s3 ring" cx="286.3" cy="69.0" r="5"/></g><g class="mark"><title>0/1, no baseline, 141: 0.85</title><circle class="s3 ring" cx="303.4" cy="63.4" r="5"/></g><g class="mark"><title>0/1, no baseline, 151: 0.87</title><circle class="s3 ring" cx="320.6" cy="59.0" r="5"/></g><g class="mark"><title>0/1, no baseline, 161: 0.88</title><circle class="s3 ring" cx="337.7" cy="55.4" r="5"/></g><g class="mark"><title>0/1, no baseline, 171: 0.90</title><circle class="s3 ring" cx="354.8" cy="52.6" r="5"/></g><g class="mark"><title>0/1, no baseline, 181: 0.91</title><circle class="s3 ring" cx="371.9" cy="50.3" r="5"/></g><g class="mark"><title>0/1, no baseline, 191: 0.92</title><circle class="s3 ring" cx="389.0" cy="48.3" r="5"/></g><g class="mark"><title>0/1, no baseline, 201: 0.92</title><circle class="s3 ring" cx="406.1" cy="46.7" r="5"/></g><g class="mark"><title>0/1, no baseline, 211: 0.93</title><circle class="s3 ring" cx="423.2" cy="45.4" r="5"/></g><g class="mark"><title>0/1, no baseline, 221: 0.94</title><circle class="s3 ring" cx="440.3" cy="44.2" r="5"/></g><g class="mark"><title>0/1, no baseline, 231: 0.94</title><circle class="s3 ring" cx="457.4" cy="43.2" r="5"/></g><g class="mark"><title>0/1, no baseline, 241: 0.94</title><circle class="s3 ring" cx="474.5" cy="42.3" r="5"/></g><g class="mark"><title>0/1, no baseline, 251: 0.95</title><circle class="s3 ring" cx="491.6" cy="41.5" r="5"/></g><g class="mark"><title>0/1, no baseline, 261: 0.95</title><circle class="s3 ring" cx="508.7" cy="40.8" r="5"/></g><g class="mark"><title>0/1, no baseline, 271: 0.95</title><circle class="s3 ring" cx="525.8" cy="40.2" r="5"/></g><g class="mark"><title>0/1, no baseline, 281: 0.96</title><circle class="s3 ring" cx="542.9" cy="39.7" r="5"/></g><g class="mark"><title>0/1, no baseline, 291: 0.96</title><circle class="s3 ring" cx="560.0" cy="39.2" r="5"/></g><line class="grid" x1="566.0" y1="39.2" x2="576.0" y2="39.2"/><rect class="s3" x="580.0" y="34.2" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="43.2" text-anchor="start">0/1, no baseline: 0.96</text><line class="grid" x1="566.0" y1="41.0" x2="576.0" y2="56.2"/><rect class="s2" x="580.0" y="51.2" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="60.2" text-anchor="start">+5, baseline: 0.95</text><line class="grid" x1="566.0" y1="157.0" x2="576.0" y2="157.0"/><rect class="s1" x="580.0" y="152.0" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="161.0" text-anchor="start">+5, no baseline: 0.42</text><text class="t-tick" x="312.0" y="290.0" text-anchor="middle">training step (one sample per step)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">P(right answer), mean of 200 seeds</text></svg><figcaption>Probability of the right answer while training, mean of 200 seeds. With 0/1 rewards, and with shifted rewards plus a baseline, the policy reaches about 0.95. With shifted rewards and no baseline, 112 of 200 seeds end below 0.5, and one seed ends at 0.001.</figcaption></figure>

With a baseline, every run learns. A baseline is not required: REINFORCE is correct without one, as the unshifted run shows. But it can help a great deal. With shifted rewards, the running baseline raised the final mean probability from 0.428 to 0.953. (The fall in variance from 19.5 to 0.0961 is the other experiment: the policy stays fixed, and the baseline is the exact mean.)

So most RL methods for language models use one, and the question is where it comes from. PPO learns it with a critic. GRPO takes it from a group of answers.

One warning about GRPO. Its group mean contains the reward of the answer itself, so the proof of move 3 does not hold exactly. Take $$G$$ independent answers and subtract only the group mean. The average gradient then shrinks by the factor $$(G - 1)/G$$, which is $$15/16$$ for 16 answers, and keeps its direction.

But GRPO also divides by the spread of the rewards in each group. With three or more possible answers, that can also change the direction. [Part 2](r1-the-group-baseline-and-the-code.md#what-the-group-mean-does-to-the-average-push) works out how both steps change the size.

> [!TAKEAWAYS] Key takeaways
> - **Pre-training is next-token cross-entropy.** It is minus the log of the text's probability, divided by the number of guesses. On one sentence, Qwen2.5-0.5B had a loss of 1.7773, and our hand-written loss matched `F.cross_entropy` to 9.5e-07.
> - **SFT is the same loss on example answers**, often with the prompt left out of the loss, as here. The examples can come from people, from another model or from an earlier checkpoint.
> - **Chain of thought gives the model scratch paper**, and a vote over samples can repair single mistakes. On 30 GSM8K questions our 0.5B model went from 0 right (direct) to 12 (steps) to 14 (vote of 16, unreadable replies left out).
> - **As samples grow, a vote settles on the model's favourite answer**, added up over all its paths. A small vote can still help a little when that favourite is wrong.
> - **REINFORCE pushes up the log-probability of a response in proportion to reward minus a baseline.** The reward needs no slope, so a program can give it.
> - **A baseline that does not depend on the sampled answer changes the noise, not the average.** GRPO's group mean does depend on it. With all rewards shifted by 5, the exact mean as the baseline cut the variance at the start from 19.5 to 0.0961.

**Next:** [From Human Feedback to R1's Question](r1-rlhf-and-ppo.md) puts these pieces to work: a learned reward, a leash, and steps that are held back.

The code: `r1_partb_loss.py` (losses), `r1_partb_cot.py` (thinking and voting), `r1_partb_rl.py` (REINFORCE) and `r1_partb_cloud.py` (exact variance), in [our folder for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1).


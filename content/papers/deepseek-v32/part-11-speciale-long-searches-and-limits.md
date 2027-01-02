---
title: "Speciale: What Happens When a Model May Think Longer"
description: "A sister model may think longer, and reaches gold-medal scores in four contests. We work out what each extra point costs and check every medal line."
part: 11.1
covers: "§4.2, Table 3, Table 4, Appendix D"
date: 2027-01-01
tags: [deepseek, reasoning, reinforcement-learning, olympiad, llm]
---

In July 2025, 630 of the best young mathematicians met for the International Mathematical Olympiad. Only five of them got full marks. The line for a gold medal was 35 points out of 42.

Later, a model called DeepSeek-V3.2-Speciale tried the same six problems. It scored 35. For the last problem it handed in a proof and gave itself a perfect mark. The human mark was 0.

Both halves of that story matter. What made this model so strong? And what did it get wrong in that last proof? We will find the exact step.

## What changed in Speciale {§3}

> [!PAPER] · §3 · page 6
> [![Speciale: reasoning data only, with a reduced length penalty](/img/papers/deepseek-v32/p11-recipe.png)](/img/papers/deepseek-v32/p11-recipe.png)
>
> **What it says:** Speciale "was trained exclusively on reasoning data with a reduced length penalty during RL".
>
> **What it means:**
>
> RL is reinforcement learning. The model tries, gets a score, and moves towards what scored well. Speciale had three changes:
>
> - It practised only on reasoning problems.
> - Long answers lost less of their reward. That is the smaller length penalty.
> - For proofs, it used the data and the scoring of an older model, DeepSeekMath-V2.
>
> The paper does not tell us how much each change helped.

What is a length penalty? Say a model can add one more step of reasoning before it answers. That step may make the answer better. But in training, the reward also depends on how many **tokens**, the small pieces of text, the model writes.

A right answer brings a reward, and a long answer loses some of it. So the model learns a habit: how long to think. With a large penalty it stops early, and with a small one it can think longer. The penalty exists only in training. When you use the model, a longer answer still takes more time and money.

The V3.2 paper does not tell us its penalty. A later DeepSeek paper does, and we use that one to see the idea.

> [!PAPER] DeepSeek-V4.1-Flash (2026) · Equation 9 · page 29
> [![The length penalty that a later DeepSeek paper prints](/img/papers/deepseek-v32/p11-penalty-v41.png)](/img/papers/deepseek-v32/p11-penalty-v41.png)
>
> **What it says:** "we add the length-penalty term" to the reward of each response.
>
> **What it means:**
>
> The penalty grows with the number of thinking tokens, up to a fixed maximum. We do not know if V3.2 used exactly this form. So read the next section as a model of the idea, not as DeepSeek's recipe.

### A toy: how long is best?

Let us build a small world. In it, more thinking helps a lot at first, and then less and less:

$$
P(\ell) = 0.9 - 0.8 \, e^{-\ell/s}
$$

With almost no thinking, the chance to solve a problem is 10%. With endless thinking it comes near 90%. The reward is this chance minus the penalty:

$$
R(\ell) = 0.9 - 0.8 \, e^{-\ell/s} - k \, \frac{\ell}{L}
$$

| Symbol | Meaning | Our value |
|---|---|---|
| $$\ell$$ | the number of thinking tokens | we look for the best one |
| $$P(\ell)$$, $$R(\ell)$$ | the chance to solve the problem, and the average reward | |
| $$e$$ | the number 2.718..., used for things that fade away | |
| $$s$$ | how slowly thinking pays off | 8,000 tokens |
| $$k$$ | the size of the penalty | 0.2, then smaller |
| $$L$$ | the length that costs exactly $$k$$ | 10,000 tokens |

We leave out the fixed maximum of Equation 9. The best length is where one more token brings exactly as much as it costs. For our values that is:

$$
\ell^{*} = s \, \ln \frac{0.8 \, L}{k \, s} = 8{,}000 \times \ln \frac{1}{k}
$$

Here $$\ln$$ is the natural logarithm, the opposite of $$e$$ to a power.

- For $$k = 0.1$$: $$8{,}000 \times 2.3026 \approx 18{,}421$$ tokens, and a chance of 82%.
- For $$k = 0.05$$: $$8{,}000 \times 2.9957 \approx 23{,}966$$ tokens, and a chance of 86%.

<details><summary>Where this formula comes from</summary>

At the best length, the slope of $$R$$ is zero:

$$
\frac{dR}{d\ell} = \frac{0.8}{s} e^{-\ell/s} - \frac{k}{L} = 0
$$

Move the second part to the other side, and take the logarithm:

$$
e^{-\ell/s} = \frac{k \, s}{0.8 \, L} \quad\Rightarrow\quad \ell^{*} = s \, \ln \frac{0.8 \, L}{k \, s}
$$

With our values, $$0.8 \times 10{,}000 / 8{,}000 = 1$$, and only $$1/k$$ is left. Before this point the slope is positive, and after it negative, so it is a maximum.

</details>

Each time you halve the penalty, the best answer grows by $$8{,}000 \times \ln 2 \approx 5{,}545$$ tokens. We also let a program search for the best length, without the formula:

[![Terminal: the best thinking length for four penalties, by search and by formula](/img/papers/deepseek-v32/v32_part11_penalty-run.png)](/img/papers/deepseek-v32/v32_part11_penalty-run.png)

Look at the last column. Going from 0.2 to 0.1 buys 1.44 points for each 1,000 extra tokens. From 0.1 to 0.05 it is 0.72, and from 0.05 to 0.025 only 0.36. In this toy you pay the same again and get half as much.

So a smaller penalty gives longer and better answers, at a rising price. Does the real model look like that?

> [!NOTE] What is real here
> The shape of the curve follows Appendix C of the [V4.1-Flash paper](https://arxiv.org/abs/2609.19969). All its numbers are ours, not DeepSeek's. A real model does not compute this formula when it stops. It learned a habit. And for a real model, more thinking can also do harm.

## What the longer thinking brought {§4.2}

> [!PAPER] · §4.2 · page 14
> [![Speciale reaches better results with more reasoning tokens](/img/papers/deepseek-v32/p11-more-tokens.png)](/img/papers/deepseek-v32/p11-more-tokens.png)
>
> **What it says:** Speciale "achieves superior performance by leveraging increased reasoning tokens".
>
> **What it means:**
>
> The authors link the gain to more tokens. But Speciale also had other training data, so the table cannot prove that length alone did it. They say that they did not train it specially for the two programming contests. For the proofs they did, as we saw above.

> [!PAPER] · Table 3 · page 15
> [![Table 3: accuracy and output tokens of five reasoning models](/img/papers/deepseek-v32/p11-table3.png)](/img/papers/deepseek-v32/p11-table3.png)
>
> **What it says:** "cells show accuracy and output token count (in thousands)".
>
> **What it means:**
>
> Read each cell as a pair: how good, and how long. On AIME, V3.2 gets 93.1 with 16,000 tokens. Speciale gets 96.0 with 23,000. Pass@1 is the chance that one single answer is right. It is usually measured with several answers to each question, and then averaged.

Most tables of scores hide the second number. This one shows it, so we can ask a better question: what does one extra point cost?

$$
c = \frac{n_S - n_V}{p_S - p_V}
$$

Here $$n$$ is the number of tokens for one answer and $$p$$ is the score in percent. $$S$$ stands for Speciale and $$V$$ for V3.2. The idea is ours, not the paper's, and it is the usual "extra cost for extra gain" of any purchase. For AIME:

$$
c = \frac{23{,}000 - 16{,}000}{96.0 - 93.1} = \frac{7{,}000}{2.9} \approx 2{,}414 \text{ tokens for each point}
$$

This compares two finished models. It does not promise that V3.2 gains a point if you let it write 2,414 tokens more.

> [!TIP] Try it yourself
> Take the HLE row: V3.2 has 25.1 with 21,000 tokens, Speciale 30.6 with 35,000. What does one extra point cost there? Is it cheaper or dearer than on AIME?

<details><summary>The answer</summary>

$$14{,}000 / 5.5 \approx 2{,}545$$ tokens. AIME gave 2,414. The table is rounded, so this small difference cannot show which point is really dearer.

</details>

<figure class="fig"><svg viewBox="0 0 680 506" role="img" aria-label="Score against output tokens for six tests of Table 3. On each test a line goes from V3.2 to Speciale, up and to the right. Gemini 3.0 Pro stands on the left, with fewer tokens than Speciale."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">What the extra thinking buys, test by test</text><line class="grid" x1="60" y1="386.7" x2="560" y2="386.7"/><text class="t-tick" x="52.0" y="390.7" text-anchor="end">80</text><line class="grid" x1="60" y1="307.5" x2="560" y2="307.5"/><text class="t-tick" x="52.0" y="311.5" text-anchor="end">85</text><line class="grid" x1="60" y1="228.3" x2="560" y2="228.3"/><text class="t-tick" x="52.0" y="232.3" text-anchor="end">90</text><line class="grid" x1="60" y1="149.2" x2="560" y2="149.2"/><text class="t-tick" x="52.0" y="153.2" text-anchor="end">95</text><line class="grid" x1="60" y1="70.0" x2="560" y2="70.0"/><text class="t-tick" x="52.0" y="74.0" text-anchor="end">100</text><text class="t-tick" x="60.0" y="470.0" text-anchor="middle">0</text><text class="t-tick" x="160.0" y="470.0" text-anchor="middle">10</text><text class="t-tick" x="260.0" y="470.0" text-anchor="middle">20</text><text class="t-tick" x="360.0" y="470.0" text-anchor="middle">30</text><text class="t-tick" x="460.0" y="470.0" text-anchor="middle">40</text><text class="t-tick" x="560.0" y="470.0" text-anchor="middle">50</text><line class="axis" x1="60" y1="450" x2="560" y2="450"/><text class="t-tick" x="310.0" y="492.0" text-anchor="middle">output tokens for one answer, in thousands</text><text class="t-tick" x="14.0" y="56.0" text-anchor="start">score</text><line class="path" x1="220.0" y1="179.3" x2="290.0" y2="133.3"/><g class="mark"><title>V3.2, AIME 2025: 93.1 with 16k</title><circle class="s1 ring" cx="220.0" cy="179.3" r="5.5"/></g><g class="mark"><title>Speciale, AIME 2025: 96.0 with 23k</title><circle class="s2 ring" cx="290.0" cy="133.3" r="5.5"/></g><g class="mark"><title>Gemini 3.0 Pro, AIME 2025: 95.0 with 15k</title><circle class="s4 ring" cx="210.0" cy="149.2" r="4"/></g><line class="path" x1="250.0" y1="188.8" x2="330.0" y2="82.7"/><g class="mark"><title>V3.2, HMMT Feb 2025: 92.5 with 19k</title><circle class="s1 ring" cx="250.0" cy="188.8" r="5.5"/></g><g class="mark"><title>Speciale, HMMT Feb 2025: 99.2 with 27k</title><circle class="s2 ring" cx="330.0" cy="82.7" r="5.5"/></g><g class="mark"><title>Gemini 3.0 Pro, HMMT Feb 2025: 97.5 with 16k</title><circle class="s4 ring" cx="220.0" cy="109.6" r="4"/></g><line class="path" x1="240.0" y1="225.2" x2="310.0" y2="158.7"/><g class="mark"><title>V3.2, HMMT Nov 2025: 90.2 with 18k</title><circle class="s1 ring" cx="240.0" cy="225.2" r="5.5"/></g><g class="mark"><title>Speciale, HMMT Nov 2025: 94.4 with 25k</title><circle class="s2 ring" cx="310.0" cy="158.7" r="5.5"/></g><g class="mark"><title>Gemini 3.0 Pro, HMMT Nov 2025: 93.3 with 15k</title><circle class="s4 ring" cx="210.0" cy="176.1" r="4"/></g><line class="path" x1="330.0" y1="413.6" x2="510.0" y2="315.4"/><g class="mark"><title>V3.2, IMOAnswerBench: 78.3 with 27k</title><circle class="s1 ring" cx="330.0" cy="413.6" r="5.5"/></g><g class="mark"><title>Speciale, IMOAnswerBench: 84.5 with 45k</title><circle class="s2 ring" cx="510.0" cy="315.4" r="5.5"/></g><g class="mark"><title>Gemini 3.0 Pro, IMOAnswerBench: 83.3 with 18k</title><circle class="s4 ring" cx="240.0" cy="334.4" r="4"/></g><line class="path" x1="220.0" y1="334.4" x2="330.0" y2="248.9"/><g class="mark"><title>V3.2, LiveCodeBench: 83.3 with 16k</title><circle class="s1 ring" cx="220.0" cy="334.4" r="5.5"/></g><g class="mark"><title>Speciale, LiveCodeBench: 88.7 with 27k</title><circle class="s2 ring" cx="330.0" cy="248.9" r="5.5"/></g><g class="mark"><title>Gemini 3.0 Pro, LiveCodeBench: 90.7 with 13k</title><circle class="s4 ring" cx="190.0" cy="217.2" r="4"/></g><line class="path" x1="130.0" y1="348.7" x2="220.0" y2="296.4"/><g class="mark"><title>V3.2, GPQA Diamond: 82.4 with 7k</title><circle class="s1 ring" cx="130.0" cy="348.7" r="5.5"/></g><g class="mark"><title>Speciale, GPQA Diamond: 85.7 with 16k</title><circle class="s2 ring" cx="220.0" cy="296.4" r="5.5"/></g><g class="mark"><title>Gemini 3.0 Pro, GPQA Diamond: 91.9 with 8k</title><circle class="s4 ring" cx="140.0" cy="198.2" r="4"/></g><text class="t-note" x="520.0" y="320.4" text-anchor="start">IMOAnswerBench</text><text class="t-note" x="220.0" y="284.4" text-anchor="middle">GPQA</text><text class="t-note" x="340.0" y="253.9" text-anchor="start">LiveCodeBench</text><text class="t-note" x="340.0" y="87.7" text-anchor="start">HMMT Feb</text><text class="t-note" x="320.0" y="163.7" text-anchor="start">HMMT Nov</text><text class="t-note" x="216.0" y="198.2" text-anchor="end">AIME</text><circle class="s1" cx="330" cy="44" r="5.5"/><text class="t-note" x="342.0" y="49.0" text-anchor="start">V3.2</text><circle class="s2" cx="410" cy="44" r="5.5"/><text class="t-note" x="422.0" y="49.0" text-anchor="start">Speciale</text><circle class="s4" cx="506" cy="44" r="5.5"/><text class="t-note" x="518.0" y="49.0" text-anchor="start">Gemini 3.0 Pro</text></svg><figcaption>Six tests of Table 3. Every line goes from V3.2 up (better) and to the right (longer) to Speciale. Gemini 3.0 Pro stands left of Speciale each time. HLE and Codeforces do not fit on this scale.</figcaption></figure>

A second view is the cost of one *right* answer. Ask $$Q$$ questions of the same kind. On average you pay $$Q \times n$$ tokens, and $$Q \times p/100$$ answers are right. Divide, and $$Q$$ goes away:

$$
\frac{Q \, n}{Q \, p / 100} = \frac{n}{p/100}, \qquad \text{for Speciale on AIME: } \frac{23{,}000}{0.96} \approx 23{,}958
$$

[![Terminal: points gained and tokens added for the eight tests of Table 3. Below: tokens for one right answer, without Codeforces](/img/papers/deepseek-v32/v32_part11_extra-run.png)](/img/papers/deepseek-v32/v32_part11_extra-run.png)

1. **The price of a point differs.** It is 1,194 tokens on HMMT February, and 2,903 on IMOAnswerBench.
2. **Speciale always writes more.** It uses 1.4 to 2.3 times the tokens of V3.2.
3. **Gemini 3.0 Pro needs fewer tokens.** Speciale beats it on four of the eight tests, but writes more on all eight.

The table rounds its numbers, so our prices are rough. For AIME, the true value can lie anywhere from about 2,000 to 2,860.

> [!PAPER] · §4.2 and footnote 5 · page 14
> [![Token efficiency is still inferior, and V3.2 got stricter limits](/img/papers/deepseek-v32/p11-efficiency.png)](/img/papers/deepseek-v32/p11-efficiency.png)
>
> **What it says:** Speciale's token efficiency "remains significantly inferior to that of Gemini-3.0-Pro", and for the official V3.2 "we imposed stricter token constraints".
>
> **What it means:**
>
> This is why there are two models. V3.2 is the one for daily use, and it was trained to be shorter. Speciale shows what the same body can do when time matters less. Footnote 5 adds that the Chinese olympiad was tried in its English version. It also says where the problems and the code are.

**Did others see it too?** The site [MathArena](https://matharena.ai/models/deepseek_deepseek_v32_special) tested both models. On its hardest set, Apex, V3.2 got 2.08% and Speciale 9.38%. The answers grew from 43,901 to 73,369 tokens on average. But for V3.2 the site lists [a limit of 64,000 tokens](https://matharena.ai/models/deepseek_deepseek_v32_dec). So a part of the gain may come from more room to think.

## Did Speciale reach gold? {Table 4}

Speciale did not sit in the hall with the others. DeepSeek gave it the contest problems and compared its marks with the medal lines. The paper does not say who marked the proofs.

Also, the tries were counted in different ways:

| Test | What counts |
|---|---|
| seven tests of Table 3, such as AIME | the chance that one answer is right |
| Codeforces, also in Table 3 | a rating from programming contests |
| IOI, ICPC | many programs are written, a filter picks which ones to send in |
| IMO, CMO | a proof is written, checked and repaired many times |

> [!PAPER] · Table 4 · page 15
> [![Table 4: results in four contests](/img/papers/deepseek-v32/p11-table4.png)](/img/papers/deepseek-v32/p11-table4.png)
>
> **What it says:** Speciale "ranked 2nd in ICPC WF 2025 and 10th in IOI 2025".
>
> **What it means:**
>
> The IMO and the CMO ask for written proofs. The IOI and the ICPC World Finals ask for programs. In the last table, the numbers under A to L are tries: 3 means two rejected programs and then a good one.

DeepSeek put the [submitted answers](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/main/assets/olympiad_cases) online. For the IMO and the CMO, we added up the marks in those files. For the IOI and the ICPC, we checked the sums of the table itself. We also checked that the files hold programs for the same ten ICPC problems.

[![Terminal: the marks in the released files, their sums, and the gold lines](/img/papers/deepseek-v32/v32_part11_medals-run.png)](/img/papers/deepseek-v32/v32_part11_medals-run.png)

All four sums are right. Now the medal lines, from the contests themselves:

| Contest | Speciale | Needed for gold | Source |
|---|---|---|---|
| IMO 2025 | 35 of 42 | 35; 72 of 630 people got gold | [official results](https://www.imo-official.org/editions/2025) |
| CMO 2025 | 102 of 126 | 78 | [a news report](https://news.qq.com/rain/a/20251201A05K5900); we found no official page |
| IOI 2025 | 492 of 600 | 438.30; 28 of 330 people got gold | [official statistics](https://stats.ioinformatics.org/olympiads/2025) |
| ICPC World Finals 2025 | 10 of 12 | the top four of 139 teams | [final scoreboard](https://www.cs.cmu.edu/~yangp/icpc/20250904WF.pdf) |

So 35 points is exactly the line: one point less, and the medal is silver. In the IOI, the ninth person had 502.78 and the tenth 491.65. With 492, Speciale fits between them, and that makes tenth place.

The ICPC place is harder to check. Two human teams solved 10 problems, and then time decides.

The contest adds the minutes until each solution, plus 20 for each rejected try before it. A program that does not compile [costs no minutes](https://docs.icpc.global/wp-content/uploads/2025/07/2025JudgingNotes.pdf). Speciale has 14 tries for 10 problems, so 4 were rejected: up to $$4 \times 20 = 80$$ minutes. The second team had 1,116 minutes in total. The paper does not give Speciale's minutes, so second place is DeepSeek's claim.

One result stands out: problem C. No university team solved it, and Speciale did.

> [!WARNING] A common mistake
> "The model won four gold medals." It reached the *score* for gold, outside the contest.

## How the answers were chosen {Appendix D}

> [!PAPER] · Appendix D · page 22
> [![500 candidates, then the 50 with the longest thinking](/img/papers/deepseek-v32/p11-ioi-method.png)](/img/papers/deepseek-v32/p11-ioi-method.png)
>
> **What it says:** "we selected the 50 samples with the longest thinking traces for final submission".
>
> **What it means:**
>
> The model did not write one program and win. It wrote 500 for each problem. The rules allow 50 tries, so a filter had to choose. No tools and no internet were used, and no answer could be longer than 128K tokens.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="A funnel for one olympiad problem. 500 programs go in. Programs that fail the sample tests or are too long go out. Programs where the model says it gave up go out. Of the rest, the 50 with the longest thinking are sent in."><path class="sk-f1" d="M30 20L400 20L368 104L62 104Z"/><path class="sk-l1" d="M28.6 19.2 C105.2 21.8, 178.1 21.7, 398.9 19.1 M29.6 19.9 C158.7 22.7, 289 22.7, 400 19.5 M398.6 19.7 C390.2 47.6, 380.8 74.6, 369.9 106.1 M400.1 20.4 C391 43.3, 383.3 67, 368.9 104.5 M367.5 102.8 C272.6 105.6, 178.6 105.8, 62.7 104.9 M367.5 104.8 C296.7 106.2, 226 106.3, 62.5 104.2 M60.9 101.8 C57.3 87.8, 50.5 70.3, 30.2 19.5 M61.5 105.1 C51.2 74, 39.6 45.2, 29 21"/><text class="sk-t sk-b" x="215" y="55.7" font-size="21" text-anchor="middle">500 programs</text><text class="sk-t" x="215" y="82.6" font-size="21" text-anchor="middle">for one problem</text><path class="sk-f4" d="M68 120L362 120L330 204L100 204Z"/><path class="sk-l4" d="M68.7 121.4 C126.4 117.6, 186.9 118.3, 361.7 120.9 M67.8 119.3 C177.4 118.3, 285.8 119.5, 362.3 119.2 M360.1 120 C349 148.7, 339.8 178.4, 331.2 202.9 M361.3 120.7 C351.4 149.4, 338.3 177.6, 330.3 203.8 M328.5 204.3 C253.5 206.8, 180.8 206.5, 100.6 202.9 M329.5 203.9 C282.6 203, 234.1 204.7, 100.5 203.4 M100.3 203.7 C89.8 181.4, 78.3 154.1, 66.6 120.4 M100.8 205.1 C91 177.5, 81.2 151.5, 68.6 121"/><text class="sk-t" x="215" y="156" font-size="20" text-anchor="middle">run the</text><text class="sk-t" x="215" y="181.6" font-size="20" text-anchor="middle">sample tests</text><path class="sk-f2" d="M106 220L324 220L292 304L138 304Z"/><path class="sk-l2" d="M105.7 220.6 C150.7 219, 192.2 220.9, 324.8 219.6 M106.2 220.4 C191.4 219.6, 277.7 220.5, 324.7 220.7 M326 220.3 C314.5 249, 301.1 281.4, 292.6 304.2 M324.7 220.9 C318.2 238.7, 310.5 256.8, 291.6 303.1 M293.6 301.9 C240.9 303.9, 187.9 307.3, 138.6 304.4 M291.5 304.8 C232.1 302.4, 173 302, 138.5 304.4 M139.7 305.6 C124.5 269.8, 112.7 241.5, 107.5 221.3 M138 305.1 C128.7 281.1, 120.5 257.8, 106 221"/><text class="sk-t sk-b" x="215" y="256" font-size="20" text-anchor="middle">did it</text><text class="sk-t sk-b" x="215" y="281.6" font-size="20" text-anchor="middle">give up?</text><path class="sk-f3" d="M144 320L286 320L262 388L168 388Z"/><path class="sk-l3" d="M142.4 319.6 C171.1 323.6, 201.3 322.6, 283.9 322.1 M144.6 319.6 C173.7 320.3, 204.5 320.7, 285.1 320.6 M287.5 320.6 C278.4 343.4, 268.2 372.5, 261.9 389.4 M286 318.9 C278.7 339.5, 272.1 357.5, 261 388.6 M262.6 387.9 C228.8 389.2, 196.2 387.6, 168.4 390.2 M261.5 387.5 C228.4 387.8, 195.5 389.2, 168.4 387.4 M166.7 387.1 C159.8 368.5, 156.3 351.4, 143.9 322.1 M167.1 389.1 C162.2 372.4, 157.7 355.8, 143.3 321"/><text class="sk-t" x="215" y="348.1" font-size="19.5" text-anchor="middle">longest</text><text class="sk-t" x="215" y="373.1" font-size="19.5" text-anchor="middle">thinking</text><path class="sk-l3 sk-thick" d="M216.6 390.5 C215.9 399.3, 217.4 405.9, 214.2 424.3 M216 393 C215.7 400.6, 215.8 407.8, 214.6 424.3"/><path class="sk-l3" d="M215.1 424.6 C213 421.7, 212.1 420, 208.5 412.4 M214.7 424.1 C213.4 421.5, 211.6 418.3, 208.3 412.9"/><path class="sk-l3" d="M214.7 424.2 C216.3 421.4, 218 420.1, 222.4 413.3 M214.8 423.8 C216.8 421.2, 218.5 417.5, 221.9 412.8"/><text class="sk-t sk-c3 sk-b" x="215" y="456" font-size="22" text-anchor="middle">50 sent to the judge</text><path class="sk-lbad" d="M349.8 161.4 C365.7 160.2, 374 164.1, 410.8 161.4 M351.9 162.8 C369 163.2, 388.1 163.2, 413 161.5"/><path class="sk-lbad" d="M412.3 161.4 C409.4 163.8, 407.4 163.8, 400.9 169.4 M412.1 162 C408.7 164.3, 404.6 166.2, 400.6 168.4"/><path class="sk-lbad" d="M411.9 162.6 C410.1 160.9, 408 158.7, 401.4 155.4 M412.2 161.7 C408.2 159.7, 404.6 157.8, 400.7 154.9"/><text class="sk-t" x="504" y="156.2" font-size="19.5" text-anchor="middle">out: wrong on a</text><text class="sk-t" x="504" y="181.1" font-size="19.5" text-anchor="middle">sample, or too long</text><path class="sk-lbad" d="M312.4 262.4 C332 262.5, 351.5 261.2, 410.4 260.5 M315.1 262.5 C349 262.7, 384.6 263, 412.1 262.9"/><path class="sk-lbad" d="M412.6 261.7 C409.9 263, 407.5 264.3, 400.7 269.1 M411.7 261.9 C408.1 264.5, 403.7 267, 401.1 268.9"/><path class="sk-lbad" d="M412.1 261.3 C410.5 259.9, 408.1 259, 401.2 255.1 M411.9 261.6 C409.9 260.4, 407.3 259.5, 401.2 255.4"/><text class="sk-t" x="504" y="256.2" font-size="19.5" text-anchor="middle">out: "I cannot</text><text class="sk-t" x="504" y="281.1" font-size="19.5" text-anchor="middle">solve this"</text><path class="sk-lbad" d="M279.1 355.4 C306 357, 331.5 355, 409.9 356 M280 354.3 C309.7 353.8, 340.7 354.5, 411.3 354.1"/><path class="sk-lbad" d="M411.2 354.1 C410.3 355.5, 407.7 356.6, 400.6 360.8 M412.1 353.8 C408.9 355.2, 406.4 356.9, 400.8 360.6"/><path class="sk-lbad" d="M412.3 353.7 C409.3 352.5, 408.2 351.2, 401.1 346.8 M412.3 354.3 C409.3 352.6, 406.3 350.6, 401 347.1"/><text class="sk-t" x="504" y="348.1" font-size="19.5" text-anchor="middle">out: the ones that</text><text class="sk-t" x="504" y="373.1" font-size="19.5" text-anchor="middle">thought less</text></svg><figcaption>The filter for one IOI problem. Each step throws some programs out. Nobody looks at the real tests of the contest.</figcaption></figure>

1. Write 500 programs for the problem.
2. Run each one on the sample tests from the problem text. Throw out those that fail, or are too long.
3. Let V3.2-Exp read the rest, and throw out those where the model says that it gave up.
4. Of what is left, send in the 50 with the longest thinking.

For the ICPC they wrote only 32 programs for each problem, and filtered them by the same rules. The paper does not say how many were left, or in which order they were sent.

Why the *longest* thinking? The paper gives no reason. Our guess: among programs that pass the samples, a long trace may mean that the model checked more cases. We cannot test it, because only the final answers were released.

And why so many? One reason is in the IOI rules. A problem has several parts, and for each part the best of all your programs counts. Say one program earns 30 points on the first part and 0 on the second. Another earns 0 and 70. Together they give 100.

The other reason is chance. Say one program is right with chance $$q$$. If the tries do not depend on each other, all $$m$$ fail with chance $$(1-q)^m$$. So at least one is right with chance:

$$
1 - (1 - q)^m, \qquad q = 0.02,\; m = 50: \quad 1 - 0.98^{50} \approx 0.64
$$

The 2% is our example, not a measurement. But what if the model makes the same mistake in every program? Then 50 tries are worth no more than one. More tries help when they differ.

### The proofs: write, mark, repair

A program can be run on examples. These proofs were ordinary text, so there was nothing to run. The model had to judge them by reading.

> [!PAPER] · Appendix D · page 22
> [![The generate-verify-refine loop](/img/papers/deepseek-v32/p11-proof-loop.png)](/img/papers/deepseek-v32/p11-proof-loop.png)
>
> **What it says:** the model improves its solution "until it achieves a perfect self-evaluation or hits the maximum revision cap".
>
> **What it means:**
>
> The model writes a proof, marks it, and repairs it. Then it marks it again. The process comes from [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570). That paper starts with 64 proofs and checks each of them 64 times. It goes on for up to 16 rounds. The V3.2 paper does not print the numbers for Speciale.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="A loop of three boxes: write a proof, mark it yourself, repair it, and back. When the own mark is perfect, or the limit of repairs is reached, the proof leaves the loop. For problem 6 of the IMO the own mark was 1.0 and the human mark was 0."><path class="sk-f1" d="M32 40L168 40Q180 40 180 52L180 104Q180 116 168 116L32 116Q20 116 20 104L20 52Q20 40 32 40Z"/><path class="sk-l1" d="M29.8 38.6 C61.1 41.2, 86.5 40.9, 166.3 38.6 M31.4 39.8 C78.5 41.4, 127.7 41.4, 167.9 39.2 M168 40 C175.1 38.6, 179.7 43.7, 180.5 53.7 M168.7 40.6 C178.4 39.5, 180.5 43.7, 180.7 54.2 M180 53.9 C180.7 69.9, 181.3 84.3, 179.6 106 M179.3 52.1 C178.9 66.4, 180.1 79.2, 180.4 104.9 M180 104 C178.6 111.7, 175.1 115.9, 166.7 118.2 M181.3 104.6 C178.9 110.7, 173.5 117, 165.7 113.7 M168.2 115.5 C119.4 117.8, 67.1 116.1, 34.2 117.3 M167 117 C135.5 115.4, 101.7 115.8, 33 115.8 M32 116 C25.6 117.8, 22 111.5, 18.3 102.6 M33.5 114.3 C24.5 118.1, 19 113.1, 22.3 105.2 M19.6 105.7 C22.1 85, 21.7 71.4, 20.4 53.3 M19.5 102.9 C19.2 84, 19.7 65.8, 20.3 52.6 M20 52 C20.7 45.7, 24.5 38.4, 33.3 38 M20.8 53.6 C21.5 43.3, 24.8 40.8, 33.6 41.7 M32 40 C32 40, 32 40, 32 40 M32 40 C32 40, 32 40, 32 40"/><text class="sk-t sk-b" x="100" y="71.7" font-size="21" text-anchor="middle">write</text><text class="sk-t" x="100" y="98.6" font-size="21" text-anchor="middle">a proof</text><path class="sk-f2" d="M232 40L378 40Q390 40 390 52L390 104Q390 116 378 116L232 116Q220 116 220 104L220 52Q220 40 232 40Z"/><path class="sk-l2" d="M232.9 41.9 C260.6 38, 292.1 39, 377.6 41.3 M231.8 39 C286.7 38.6, 339.9 40.2, 378.4 38.9 M378 40 C387.8 38.1, 390 42.7, 390.9 50.5 M377.8 40.4 C384.8 41.2, 388.8 44.7, 391.1 53.4 M390.3 50.1 C388.7 64.9, 390 77.3, 388 106 M390.3 52.3 C390.2 63.9, 389.4 74, 389 103.9 M390 104 C390.7 110, 384.6 118.1, 376.8 115.7 M391.1 102.5 C391.3 112.3, 385.7 116.1, 377.9 118 M376.6 116.4 C321.5 115.3, 263.7 117.1, 234.2 117.7 M378.6 117 C338.2 116.4, 296.3 115.9, 232 115.9 M232 116 C226.1 115.9, 222 109.9, 221.5 102.1 M230.3 114.4 C224.9 117.3, 219.9 112.9, 218.6 102.8 M218.6 102.5 C219.9 89.6, 220.7 72.8, 220.8 53.8 M220.2 103.5 C219.9 89, 219.2 75, 219.9 51.2 M220 52 C221.1 41.8, 225.6 39.1, 230.6 39.9 M221.2 52.9 C221.4 42.1, 223.1 38.4, 232 39.5 M232 40 C232 40, 232 40, 232 40 M232 40 C232 40, 232 40, 232 40"/><text class="sk-t sk-b" x="305" y="71.7" font-size="21" text-anchor="middle">mark it</text><text class="sk-t" x="305" y="98.6" font-size="21" text-anchor="middle">yourself</text><path class="sk-f4" d="M232 190L378 190Q390 190 390 202L390 254Q390 266 378 266L232 266Q220 266 220 254L220 202Q220 190 232 190Z"/><path class="sk-l4" d="M231.7 190.7 C262.4 188.7, 289.3 190.8, 378.9 189.5 M232.2 190.4 C289.2 189.5, 347.4 190.4, 378.9 190.9 M378 190 C386.1 192, 390.3 196.1, 391.3 201.7 M377 190.1 C386.2 187.9, 392.1 195.7, 391.6 202.7 M390.6 200.7 C391.1 220.4, 388.7 241.2, 390.8 256 M389 202.5 C390.1 221.7, 389.5 241.8, 389.9 252.9 M390 254 C388.3 262.8, 384.2 265.8, 376.9 267.6 M391 254.8 C388.6 263.9, 387.9 265.2, 380.1 267.3 M379.5 267.3 C346.4 266.5, 315.9 267.5, 234.2 263.8 M378 267 C333.4 265.1, 287.8 266, 231.1 266.1 M232 266 C222.3 264, 222 262.6, 220.4 256 M231.4 264.4 C225.4 266.5, 220.8 262.7, 220.1 255.5 M221.9 253.7 C217.7 239.7, 219.7 228.6, 221.2 199.9 M220.9 254.2 C220.5 233.7, 220.8 213.5, 219.5 202.1 M220 202 C221.5 192.4, 222.2 189.8, 232.4 191.8 M221.7 202.2 C221.2 196, 226.5 191.1, 230.4 192.2 M232 190 C232 190, 232 190, 232 190 M232 190 C232 190, 232 190, 232 190"/><text class="sk-t sk-b" x="305" y="221.7" font-size="21" text-anchor="middle">repair</text><text class="sk-t" x="305" y="248.6" font-size="21" text-anchor="middle">the weak step</text><path class="sk-l1 sk-thick" d="M182.4 77.6 C188.7 80.2, 196.4 79.2, 211.9 80.1 M184.6 77.6 C189.7 77.3, 196.7 77.7, 213.1 78.6"/><path class="sk-l1" d="M214.6 77.5 C212 79.7, 210.3 81.1, 202.6 84.8 M214.3 78.4 C211.7 80, 209.1 81.5, 202.7 84.8"/><path class="sk-l1" d="M214.1 78.6 C211.1 76.6, 209.3 75.8, 203 70.8 M213.7 78.1 C211.2 76.6, 208.3 74.6, 202.9 71.3"/><path class="sk-l2 sk-thick" d="M275.1 120.6 C275.2 131.8, 276.1 147.3, 277.9 185.2 M275.5 119.4 C274.9 138.4, 274.2 154.6, 276.5 183.8"/><path class="sk-l2" d="M275.2 183.8 C275.3 181.1, 272.6 180.2, 268.9 172.7 M276 184.3 C273.7 180.8, 272.1 177.5, 269.6 172.7"/><path class="sk-l2" d="M276.3 183.4 C277.1 182.4, 278.6 178.8, 282.7 173.6 M276.1 184 C278.3 180.5, 280 176.7, 282.4 172.6"/><path class="sk-l4 sk-thick" d="M335.7 187.6 C337.2 173.9, 337.4 158.5, 337.4 122.3 M336.7 185.2 C336.6 164.2, 337 143.3, 335.7 120.9"/><path class="sk-l4" d="M335.4 122.2 C336.8 124.2, 338.1 125.9, 342.1 132.6 M336.4 122.2 C338.2 126, 340.7 130.2, 342.8 133.5"/><path class="sk-l4" d="M336.6 121.7 C334.8 123.8, 333.3 126, 329.2 133.6 M335.7 121.9 C333.9 126.2, 331.1 130.4, 329.5 133.4"/><text class="sk-t" x="196" y="158" font-size="19.5" text-anchor="middle">not perfect yet</text><path class="sk-l3 sk-thick" d="M394.3 76.1 C406.1 76, 415.5 77.1, 445 77.4 M393.6 76.9 C404.7 77.3, 414.2 78.6, 445.1 78.3"/><path class="sk-l3" d="M443.7 78.5 C441.6 79.8, 439.1 80.4, 432.1 85.4 M444 78.1 C441.4 79.2, 439.2 81, 432.6 84.7"/><path class="sk-l3" d="M443.2 78.1 C442.2 76.8, 439.6 75.2, 432.6 71.4 M444.1 77.8 C441 75.9, 438.4 74.3, 432.8 71.2"/><path class="sk-f3" d="M462 40L574 40Q586 40 586 52L586 104Q586 116 574 116L462 116Q450 116 450 104L450 52Q450 40 462 40Z"/><path class="sk-l3" d="M462.9 39.1 C483.3 40.3, 508.7 40.7, 574.6 38.5 M462.8 40.9 C492.9 40.3, 523.4 39.7, 574.3 39.5 M574 40 C582 39.8, 585.5 42, 587.9 53.9 M575.2 41.5 C580.6 40.1, 585.8 44, 588.4 52.7 M586.2 53.9 C584.7 65.1, 587.2 79.5, 587.6 105.7 M587 52.5 C587.4 69.7, 587.1 88.9, 585.8 103.5 M586 104 C583.9 113.8, 583.1 117.8, 574.5 115.6 M585.2 103.8 C585 109.7, 581.8 118.2, 574.2 118.4 M572.9 115.4 C536.2 118.6, 503 117, 464.1 115.9 M574.8 116.8 C532.9 115.5, 493.6 115.8, 461.8 115.5 M462 116 C454.9 115.1, 451.6 113.3, 448.2 103.7 M463.3 115.4 C455.9 116.4, 447.9 110, 448.2 105.2 M452.1 105.9 C449.7 87.2, 449.6 65.6, 451.7 52 M449.2 103.5 C449.7 92.8, 450 81.8, 450.5 52.4 M450 52 C448.1 45.2, 452.3 40.2, 463.2 40.2 M448.4 51.7 C449.4 45.8, 454.7 40.1, 460 37.9 M462 40 C462 40, 462 40, 462 40 M462 40 C462 40, 462 40, 462 40"/><text class="sk-t sk-b" x="518" y="59.7" font-size="19.5" text-anchor="middle">perfect, or</text><text class="sk-t sk-b" x="518" y="84.6" font-size="19.5" text-anchor="middle">repair limit?</text><text class="sk-t" x="518" y="109.6" font-size="19.5" text-anchor="middle">hand it in</text><path class="sk-l0 sk-dash" d="M19.9 295.2 C132.3 293.5, 243.7 294.1, 580.8 296.5 M19.6 296 C183.1 296.5, 346 296, 580.3 295.7"/><text class="sk-t sk-cbad sk-b" x="20" y="334" font-size="22" text-anchor="start">The trap: IMO problem 6</text><text class="sk-t" x="20" y="374" font-size="21" text-anchor="start">own mark: 1.0 of 1</text><text class="sk-t sk-b" x="310" y="374" font-size="21" text-anchor="start">human mark: 0 of 7</text><path class="sk-l3 sk-thick" d="M235.1 366.7 C236.4 368.8, 239.2 369.5, 242.9 373.6 M235.7 365.6 C238 368.9, 240.1 371.6, 242.9 373.4"/><path class="sk-l3 sk-thick" d="M245.1 374.1 C246.6 371.8, 251.7 367.8, 258.2 358 M243.3 374.7 C249.4 368.2, 253.3 361.9, 257.4 356.9"/><path class="sk-lbad sk-thick" d="M540.3 356 C545.7 361.2, 547.2 366.1, 561.5 377.2 M540.1 356.9 C547.3 364.2, 553.1 370.4, 559.9 377.6"/><path class="sk-lbad sk-thick" d="M559.1 354.8 C555.2 360.2, 552.9 366.3, 538.4 375.5 M560.5 356.1 C552.3 364.4, 545.3 372.6, 540.4 377.4"/></svg><figcaption>The loop works only as well as the marker. On IMO problem 6 the model was sure, and wrong.</figcaption></figure>

Now back to problem 6. In the released file, `average_automatic_rating` is 1.0. That is the average mark of the automatic checks, and 1 is the best. The human mark is 0. What went wrong?

The problem: a board has 2,025 rows and 2,025 columns. Place rectangular tiles along the grid lines, and never let two overlap. Each row and each column must keep exactly one open square. What is the smallest number of tiles?

Speciale's proof gives the columns new names, so that the open square of row 1 is in "column 1", and so on. That is allowed, because nothing moves. But later the proof says that a tile covers every column between two column numbers. That is true for places, not for names.

Say the open square of row 1 is in the third column, and that of row 2 is in the first. Now the third column is called 1, and the first is called 2. The names are neighbours, but the columns are not.

A small board shows the trap:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_v32_columns"></div><figcaption>A board of 5 by 5 in place of 2,025 by 2,025. Each column carries the number of the row whose open square it holds. Sort the columns by these names, and one tile covers columns 1 and 2. Put them back in their places: the tile is torn, and between its halves lies an open square. A real tile cannot do that.</figcaption></figure>

So the proof holds when the open squares really lie on one of the two diagonals, but not for every arrangement. That is an easier question, and its answer is 4,048. The [right answer](https://web.evanchen.cc/exams/IMO-2025-notes.pdf) is 2,112.

So a model that checks itself has a blind spot. We know that all its checks passed a false step. We do not know why.

## What Speciale could not do

Speciale only thinks. Its [model card](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Speciale) says that it "does not support the tool-calling functionality". So it cannot ask for a web search or a calculator in the middle of its thinking. Its special training was on reasoning data only.

DeepSeek's own service offered it only for a short time. [DeepSeek's note](https://api-docs.deepseek.com/news/news251201) of 1 December 2025 offers it "until Dec 15th, 2025, 15:59 (UTC Time)", at the same price for a token as V3.2. That is two weeks. The weights stay open for anyone to download.

> [!TAKEAWAYS]
> - A length penalty takes reward away from long answers. Make it smaller, and the model can learn to think longer.
> - Speciale gains 2.9 to 6.7 points on seven tests, for 1.4 to 2.3 times the tokens.
> - All sums of Table 4 are right, and all four results reach the score for gold.
> - The contest answers were chosen from many: 500 programs for an IOI problem, of which 50 were sent in.
> - The proof of IMO problem 6 mixed up names and places of columns, and all automatic checks passed it.

## Check yourself

<details><summary>Why does a smaller length penalty make answers longer?</summary>

In training, a long right answer now keeps more of its reward. So it pays more to think longer, when that helps to get the answer right.

</details>

<details><summary>Speciale beats V3.2 on every test of Table 3. Why not always use it?</summary>

It writes up to 2.3 times as many tokens, so you wait longer and pay more. It also cannot use tools.

</details>

<details><summary>The IOI filter never sees the real tests. What does it use?</summary>

The sample tests in the problem text, a check for giving up, and the length of the thinking.

</details>

<details><summary>Why is a perfect self-mark not a proof?</summary>

The same model writes and marks. It can miss the same mistake twice, as on IMO problem 6.

</details>

Speciale shows one way to spend more effort: think longer in one go. But it cannot use tools. V3.2 can, and it can search the web for hundreds of steps. What happens when its memory fills up? [The last page](v32-long-searches-and-limits.md) shows it.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 767" role="group" aria-label="Mind map: Speciale"><path class="sk-f0" d="M264 356L336 356Q352 356 352 372L352 395Q352 411 336 411L264 411Q248 411 248 395L248 372Q248 356 264 356Z"/><path class="sk-l0" d="M264.3 354.1 C280.5 354.1, 294.3 355.2, 337 355.4 M263.6 354.9 C279.2 355.2, 293.2 356.5, 337.1 356.3 M336 356 C347.4 357.3, 350.6 362.3, 352.7 370.3 M335.3 353.8 C346 356, 352 363.3, 353 370 M351.2 372.1 C353.4 377.5, 353.8 384.2, 354.1 396.8 M352.2 372 C350.9 378.3, 352.2 386.3, 351.4 395.2 M352 395 C352.7 403.5, 344.7 410.7, 336.2 409.4 M351.6 396.7 C354.1 403.5, 345 410.9, 334.7 410.5 M335.2 412.2 C318.4 410, 298.6 411, 266.1 409.4 M336.4 411.8 C318.3 412.4, 298.8 411, 264.5 410.1 M264 411 C252.6 411.6, 249.7 407.5, 249.7 396.2 M266.2 410.1 C253.9 408.7, 248.1 404.3, 247 393.1 M248.7 393.3 C249.6 387.2, 250.3 384.6, 248.6 370.5 M247.3 394.9 C248.1 387.5, 247.6 382.7, 247.6 372 M248 372 C249.3 360.9, 252.9 354.1, 264.4 354.9 M249.6 373.9 C247.8 361.6, 254.1 358.3, 261.7 355.7 M264 356 C264 356, 264 356, 264 356 M264 356 C264 356, 264 356, 264 356"/><text class="sk-t sk-b" x="300" y="390.1" font-size="19.5" text-anchor="middle">Speciale</text><g class="mm-b"><rect class="mm-hit" x="0" y="22.5" width="234" height="214.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 369.8C242 369.8 242 43.0 236 43.0"/><path class="sk-l1" d="M248 371.4C242 371.4 242 44.6 236 44.6"/><path class="sk-f1" d="M11 22.5L223 22.5Q233 22.5 233 32.5L233 53.5Q233 63.5 223 63.5L11 63.5Q1 63.5 1 53.5L1 32.5Q1 22.5 11 22.5Z"/><path class="sk-l1" d="M9.1 21.3 C55.1 24.1, 95.9 23.8, 221.5 21.3 M10.5 22.4 C84.2 24.6, 159.8 24.6, 222.9 21.8 M223 22.5 C228.8 21.1, 232.7 25.5, 233.5 34.2 M223.7 23.1 C232.1 22, 233.5 25.5, 233.7 34.7 M233 34.4 C233.5 40.8, 234.1 45.7, 232.6 55.5 M232.3 32.6 C232.2 38.6, 233.4 43, 233.4 54.4 M233 53.5 C231.6 59.8, 228.7 63.4, 221.7 65.7 M234.3 54.1 C231.9 58.8, 227.2 64.5, 220.7 61.2 M223.1 63.1 C146.5 65.6, 66.8 64.1, 12.9 64.6 M222.1 64.4 C172 62.7, 120 63.1, 11.9 63.3 M11 63.5 C5.9 65.3, 3 59.7, -0.7 52.1 M12.5 61.8 C4.8 65.6, 0 61.3, 3.3 54.7 M0.6 55.2 C3.1 44.8, 2.7 41.5, 1.4 33.8 M0.5 52.4 C0.5 45, 1 38.2, 1.3 33.1 M1 32.5 C1.7 27.5, 4.9 20.9, 12.3 20.5 M1.8 34.1 C2.5 25.1, 5.1 23.3, 12.6 24.2 M11 22.5 C11 22.5, 11 22.5, 11 22.5 M11 22.5 C11 22.5, 11 22.5, 11 22.5"/><text class="sk-t sk-b" x="117" y="49.6" font-size="19.5" text-anchor="middle">What is it?</text><g class="mm-n"><path class="sk-l1" d="M7.9 69.4 C7.1 97.7, 9.4 129.7, 6.6 223.8 M6.8 66.5 C5.9 124.4, 5 183.5, 7.4 221.4"/><text class="sk-t" x="20" y="92.5" font-size="19.5" text-anchor="start">the body of V3.2</text><text class="sk-t" x="20" y="126.5" font-size="19.5" text-anchor="start">reasoning data only</text><text class="sk-t" x="20" y="160.5" font-size="19.5" text-anchor="start">a smaller length</text><text class="sk-t" x="20" y="185.5" font-size="19.5" text-anchor="start">penalty</text><text class="sk-t" x="20" y="219.5" font-size="19.5" text-anchor="start">proof training</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="302.5" width="234" height="171.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 383.5C242 383.5 242 323.0 236 323.0"/><path class="sk-l2" d="M248 385.1C242 385.1 242 324.6 236 324.6"/><path class="sk-f2" d="M11 302.5L223 302.5Q233 302.5 233 312.5L233 333.5Q233 343.5 223 343.5L11 343.5Q1 343.5 1 333.5L1 312.5Q1 302.5 11 302.5Z"/><path class="sk-l2" d="M10.7 303.2 C54.5 301.5, 94.8 303.3, 223.8 302 M11.2 302.9 C94.1 302.1, 178 303, 223.8 303.3 M223 302.5 C229.8 304.5, 233.3 307.9, 234.3 312.2 M222 302.6 C229.9 300.4, 235.1 307.6, 234.6 313.2 M233.6 311.2 C233.8 319.5, 231.4 328.9, 233.8 335.5 M232 313 C233.5 320.6, 232.9 329.1, 232.9 332.4 M233 333.5 C231.3 341, 227.8 343.3, 221.9 345.1 M234 334.3 C231.6 342.1, 231.5 342.7, 225.1 344.8 M224.3 344.6 C177.5 344.6, 132.9 345.4, 12.9 341.6 M223 344.4 C157.7 342.7, 91.6 343.4, 10.2 343.6 M11 343.5 C2.6 341.5, 3 340.8, 1.4 335.5 M10.4 341.9 C5.7 344, 1.8 340.9, 1.1 335 M2.9 333.2 C-0.9 327.2, 1.1 324, 2.2 310.4 M1.9 333.7 C1.5 325.3, 1.8 317.2, 0.5 312.6 M1 312.5 C2.5 304.2, 2.5 302.3, 11.4 304.3 M2.7 312.7 C2.2 307.8, 6.8 303.6, 9.4 304.7 M11 302.5 C11 302.5, 11 302.5, 11 302.5 M11 302.5 C11 302.5, 11 302.5, 11 302.5"/><text class="sk-t sk-b" x="117" y="329.6" font-size="19.5" text-anchor="middle">The penalty</text><g class="mm-n"><path class="sk-l2" d="M5.4 347.1 C6.7 371.7, 8.5 393.1, 4.9 461.6 M7.6 347.1 C7.4 370.5, 7.9 394.7, 6.1 460.1"/><text class="sk-t" x="20" y="372.5" font-size="19.5" text-anchor="start">long answers lose</text><text class="sk-t" x="20" y="397.5" font-size="19.5" text-anchor="start">some reward</text><text class="sk-t" x="20" y="431.5" font-size="19.5" text-anchor="start">smaller penalty,</text><text class="sk-t" x="20" y="456.5" font-size="19.5" text-anchor="start">longer thinking</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="539.5" width="234" height="205.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 397.3C242 397.3 242 560.0 236 560.0"/><path class="sk-l3" d="M248 398.9C242 398.9 242 561.6 236 561.6"/><path class="sk-f3" d="M11 539.5L223 539.5Q233 539.5 233 549.5L233 570.5Q233 580.5 223 580.5L11 580.5Q1 580.5 1 570.5L1 549.5Q1 539.5 11 539.5Z"/><path class="sk-l3" d="M12.4 538.1 C53.9 539.7, 97.6 539.9, 222.3 539.8 M11.8 540.4 C61.6 538.6, 111.5 538.3, 222.6 539.8 M223 539.5 C230.8 540.5, 233.8 542.9, 235 551.5 M224.7 539.2 C227.7 540.8, 231.6 541.6, 235.5 548.6 M234.2 549.3 C233.4 555.3, 232.5 560.6, 234.9 572.4 M234 550.3 C233.2 555.5, 233 561.6, 232.3 569.7 M233 570.5 C230.9 579.2, 231.3 580.3, 222.2 581.4 M233.7 571.5 C231.3 577.3, 230.8 582.9, 224.4 580.5 M221.6 579.3 C166.1 584.4, 114.2 583.7, 12.9 579.5 M223.8 581.3 C141.5 581.5, 61.4 580.7, 10.4 580.8 M11 580.5 C3.7 579, 2.9 578.9, -1 571.4 M12.7 579.1 C6.6 579.4, -1.3 577.5, -1.2 572.3 M0.9 572.5 C0 562.3, 0 555.1, 3 548.4 M1.2 569.7 C0.3 566.8, 0.5 561.5, 1.8 549.2 M1 549.5 C-1 542.3, 4.6 540.7, 10.5 540.7 M-0.9 548.3 C1.9 542.5, 3.4 540.8, 11.3 537.2 M11 539.5 C11 539.5, 11 539.5, 11 539.5 M11 539.5 C11 539.5, 11 539.5, 11 539.5"/><text class="sk-t sk-b" x="117" y="566.6" font-size="19.5" text-anchor="middle">Table 3</text><g class="mm-n"><path class="sk-l3" d="M7.3 586.2 C3.1 613.7, 4.4 644.3, 7.5 729.1 M6.1 584.7 C7.8 622.7, 7.5 659.2, 7 730.5"/><text class="sk-t" x="20" y="609.5" font-size="19.5" text-anchor="start">AIME: 93.1 to 96.0</text><text class="sk-t" x="20" y="643.5" font-size="19.5" text-anchor="start">price: 2,414 tokens a</text><text class="sk-t" x="20" y="668.5" font-size="19.5" text-anchor="start">point</text><text class="sk-t" x="20" y="702.5" font-size="19.5" text-anchor="start">1.4 to 2.3 times the</text><text class="sk-t" x="20" y="727.5" font-size="19.5" text-anchor="start">tokens</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="239.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 369.8C358 369.8 358 28.5 364 28.5"/><path class="sk-l4" d="M352 371.4C358 371.4 358 30.1 364 30.1"/><path class="sk-f4" d="M377 8L589 8Q599 8 599 18L599 39Q599 49 589 49L377 49Q367 49 367 39L367 18Q367 8 377 8Z"/><path class="sk-l4" d="M376.2 8.5 C419.3 5.6, 462.5 7.9, 590.6 9.1 M376.6 7.5 C435.6 9.5, 493.8 8.2, 589.4 7.8 M589 8 C597.8 8, 600.4 9.4, 597.4 18 M589 7.2 C596.6 7.7, 599.2 12.1, 597.3 15.6 M600.8 19 C599.7 22.5, 600.2 27.9, 597.7 40.9 M599.8 17 C598.3 26, 598.5 34, 600 38.4 M599 39 C600.9 44.4, 596.4 48.8, 588.4 49.3 M599.5 40.2 C596.9 43.9, 596.1 49.5, 589.7 47.6 M588.7 49.3 C524.6 47, 457.6 48.6, 378.9 48.8 M588.7 49.8 C535.6 50, 483.8 49.5, 376.7 49.5 M377 49 C370.8 48, 368.8 44.1, 367 38.9 M376.6 47.7 C368.4 51.4, 366.5 45.5, 367.7 41.2 M364.9 39 C366.4 33.2, 368.7 26.1, 365.3 17.9 M366.4 39.5 C366.8 33.4, 366.8 28.9, 366.9 17.2 M367 18 C365.8 12, 368.2 6.2, 375.6 8.6 M366 19.7 C367.7 13.7, 371.1 9.6, 379.2 6.2 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">Four contests</text><g class="mm-n"><path class="sk-l4" d="M370.8 52.4 C373.2 87.1, 369.5 127, 371.8 232.4 M372.9 53.8 C371.6 107.2, 372.8 161.1, 374 232.5"/><text class="sk-t" x="386" y="78" font-size="19.5" text-anchor="start">IMO 35 of 42, just</text><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">gold</text><text class="sk-t" x="386" y="137" font-size="19.5" text-anchor="start">CMO 102 of 126, gold</text><text class="sk-t" x="386" y="171" font-size="19.5" text-anchor="start">IOI 492 of 600,</text><text class="sk-t" x="386" y="196" font-size="19.5" text-anchor="start">tenth</text><text class="sk-t" x="386" y="230" font-size="19.5" text-anchor="start">ICPC 10 of 12</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="273.0" width="234" height="255.0" rx="10"/><path class="sk-l1 sk-thick" d="M352 383.5C358 383.5 358 293.5 364 293.5"/><path class="sk-l1" d="M352 385.1C358 385.1 358 295.1 364 295.1"/><path class="sk-f1" d="M377 273L589 273Q599 273 599 283L599 304Q599 314 589 314L377 314Q367 314 367 304L367 283Q367 273 377 273Z"/><path class="sk-l1" d="M377.8 271.5 C418.6 276.8, 461.4 273.5, 589.1 274.8 M377.3 273 C445.5 272, 512.1 271.5, 588.3 272.3 M589 273 C594.4 272, 600.9 276.9, 598.2 281 M587.3 271.7 C594.4 271.1, 600.8 274.1, 598.2 284.1 M597 285.2 C599.9 290.5, 597.4 296.1, 598.8 305.8 M599.6 282.3 C599.6 288.8, 600.2 294.5, 599.5 303.7 M599 304 C600.5 310.6, 595.5 313.7, 588.7 313.7 M599.2 305.4 C596.6 312.2, 595.4 312.6, 589.1 316.2 M589.8 315.8 C513.2 310.9, 438.9 311, 378.9 314.7 M589.6 314.8 C521.4 314.9, 453.6 314.8, 376.9 314.7 M377 314 C371.8 313.5, 368.8 310.2, 369.1 302.9 M379 312.9 C369.2 314.8, 368.4 310.1, 365.4 306.5 M367.3 302 C367.3 300.6, 367.7 293.6, 366.1 283.9 M367.8 303.5 C367.9 298.7, 367.6 292.8, 366.1 283.9 M367 283 C366.6 278.1, 370.2 272.7, 379.1 273 M366.8 283.3 C367.4 276.3, 372.8 274.8, 376 271.7 M377 273 C377 273, 377 273, 377 273 M377 273 C377 273, 377 273, 377 273"/><text class="sk-t sk-b" x="483" y="300.1" font-size="19.5" text-anchor="middle">How chosen?</text><g class="mm-n"><path class="sk-l1" d="M372.7 319.6 C373.3 357.9, 373.4 394.6, 374.4 514.3 M373.7 317.2 C371.3 385, 371.7 452.9, 372.7 512.9"/><text class="sk-t" x="386" y="343" font-size="19.5" text-anchor="start">IOI: 500 programs,</text><text class="sk-t" x="386" y="368" font-size="19.5" text-anchor="start">the 50 longest</text><text class="sk-t" x="386" y="393" font-size="19.5" text-anchor="start">thinkers sent</text><text class="sk-t" x="386" y="427" font-size="19.5" text-anchor="start">ICPC: 32 programs,</text><text class="sk-t" x="386" y="452" font-size="19.5" text-anchor="start">filtered</text><text class="sk-t" x="386" y="486" font-size="19.5" text-anchor="start">proofs: write, mark,</text><text class="sk-t" x="386" y="511" font-size="19.5" text-anchor="start">repair</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="554.0" width="234" height="205.0" rx="10"/><path class="sk-lbad sk-thick" d="M352 397.3C358 397.3 358 574.5 364 574.5"/><path class="sk-lbad" d="M352 398.9C358 398.9 358 576.1 364 576.1"/><path class="sk-fbad" d="M377 554L589 554Q599 554 599 564L599 585Q599 595 589 595L377 595Q367 595 367 585L367 564Q367 554 377 554Z"/><path class="sk-lbad" d="M375.6 554.4 C418 555.1, 460.4 554, 587.6 552.7 M377.9 554.5 C453.4 555.5, 530.4 555.8, 589.1 554.8 M589 554 C595.4 551.9, 597.1 555.9, 598.9 564.3 M590 552.3 C597.2 555.6, 597.4 557.2, 599.1 563.5 M597.6 562.9 C600.1 570.3, 599.1 571.9, 600 586.8 M599.4 563.7 C598.8 571.9, 599.7 581.6, 599 584.9 M599 585 C600.1 592.7, 594.6 594.7, 588.9 594 M598.9 586.6 C601.4 591.4, 594.7 596.8, 588.4 595.9 M587.1 594.5 C548 594.7, 504.9 593.3, 378.9 596.6 M588.5 595.8 C507.1 595.8, 425.2 596.1, 377.2 596 M377 595 C368.5 595, 368.7 592.3, 366.7 582.9 M376.9 594 C370.1 594.3, 365.2 590.7, 368.2 582.8 M365.3 585.3 C367.6 579.8, 366 568.7, 366.8 565.9 M367 585.8 C366.7 580, 366.3 572.7, 367.4 564.5 M367 564 C367.5 555.8, 372.3 555.1, 378.3 553.4 M367.7 562.9 C367.1 554.9, 369.4 556, 377.9 553.2 M377 554 C377 554, 377 554, 377 554 M377 554 C377 554, 377 554, 377 554"/><text class="sk-t sk-b" x="483" y="581.1" font-size="19.5" text-anchor="middle">Limits</text><g class="mm-n"><path class="sk-lbad" d="M374.6 598.3 C373.4 627, 373 656.2, 372.7 746.2 M372.3 598.7 C375.7 654.7, 375.3 710.6, 373.6 745.6"/><text class="sk-t" x="386" y="624" font-size="19.5" text-anchor="start">IMO 6: a false proof</text><text class="sk-t" x="386" y="649" font-size="19.5" text-anchor="start">passed</text><text class="sk-t" x="386" y="683" font-size="19.5" text-anchor="start">no tools</text><text class="sk-t" x="386" y="717" font-size="19.5" text-anchor="start">DeepSeek's own</text><text class="sk-t" x="386" y="742" font-size="19.5" text-anchor="start">service: two weeks</text></g></g></svg><figcaption>The whole page: a smaller penalty, longer thinking, better scores, and a bigger bill.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the Speciale model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Speciale) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)


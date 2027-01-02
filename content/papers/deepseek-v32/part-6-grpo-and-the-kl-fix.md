---
title: "GRPO: Learning From a Group of Answers"
description: "How DeepSeek-V3.2 practises after reading the library: specialists, one shared RL stage, and a rule that compares four answers with their own average."
part: 6.1
covers: "§3, §3.1, Equations 5 and 6"
date: 2027-01-01
tags: [deepseek, reinforcement-learning, grpo, llm]
---

Ask one model four times where Mira hid the silver key. It picks words by chance, so it can answer differently each time. Once it says "in the blue teapot". Twice it says "in the cup". Once it says "in the drawer". The key is in the teapot.

Nobody explained how to find it. We have only four tries and four marks. How can the model learn from that?

The first half of this series made reading cheap. Now the model must practise.

> [!DEFINITION] Reinforcement learning (RL)
> Learning from marks. The model writes an answer, something scores it, and the model changes its weights so that good answers become more likely.

## The group is the teacher {§3.1}

Is a mark of 1 good? You cannot know from one mark alone. If every try gets 1, none did better than the others, and there is no difference to learn from. So compare each mark with the average of its own group.

<figure class="fig sketch"><svg viewBox="0 0 600 372" role="img" aria-label="Four answers to one question: where is the silver key? In the blue teapot gets reward 1, the other three get 0. The mean is 0.25. The first answer is 0.75 above it and is pushed up. The others are 0.25 below it and are pushed down."><text class="sk-t sk-b" x="300" y="30" font-size="23" text-anchor="middle">"Where is the silver key?"</text><path class="sk-l4 sk-dash sk-thick" d="M19.1 236.9 C132.8 239.3, 244.1 239.2, 579.3 236.9 M19.8 237.4 C215.3 240.3, 411.7 240.3, 580 237.2"/><text class="sk-t sk-c4 sk-b" x="584" y="225.5" font-size="20" text-anchor="end">mean 0.25</text><circle class="sk-f3" cx="76" cy="80" r="20"/><path class="sk-l3" d="M85.4 61.9 C89 63.7, 91.6 68.8, 93.2 72.6 C94.8 76.5, 95.9 81, 94.9 85 C93.8 89.1, 90.5 94.3, 86.8 96.9 C83.1 99.5, 76.9 101.4, 72.7 100.8 C68.5 100.3, 64.1 96.8, 61.6 93.6 C59.2 90.4, 58.5 85.7, 58.2 81.5 C57.9 77.2, 57.7 71.6, 59.8 68.2 C62 64.8, 66.3 61.6, 71 61 C75.7 60.5, 84.6 63.6, 87.9 65.1 C91.3 66.5, 91.2 69.3, 91.2 69.6 M81 61 C84.7 62.1, 88.4 66.5, 91 70.1 C93.5 73.8, 96.9 79, 96.3 82.9 C95.7 86.9, 90.5 90.9, 87.3 93.8 C84.1 96.7, 80.9 99.9, 77.2 100.1 C73.4 100.2, 67.9 97.5, 64.9 94.6 C61.8 91.8, 59.9 87.3, 59 83 C58.1 78.8, 57.8 72.6, 59.5 69.1 C61.2 65.5, 65.5 62.9, 69.2 61.6 C72.9 60.2, 79.9 61.5, 81.8 61.1 C83.7 60.8, 81 59.2, 80.6 59.4"/><text class="sk-t sk-b" x="76" y="86.8" font-size="20" text-anchor="middle">1</text><text class="sk-t sk-b" x="76" y="340" font-size="21" text-anchor="middle">teapot</text><path class="sk-l3 sk-thick" d="M115.7 232.2 C116.2 199.5, 113.8 171.4, 116.9 79.5 M116.2 231.9 C116.1 171.3, 117 112.9, 116.9 80.9"/><path class="sk-l3" d="M115.4 79.9 C116.9 82.9, 118.9 84.8, 121.9 91.9 M116.2 79.9 C117.3 82.1, 118.9 84.6, 122.4 91.3"/><path class="sk-l3" d="M116.6 79.5 C114.9 82.5, 114.1 84.8, 109 91.3 M116.3 80.4 C114.7 83, 113.2 85.5, 109.1 91.2"/><text class="sk-t sk-c3 sk-b" x="128" y="159.8" font-size="23" text-anchor="start">+0.75</text><circle class="sk-fbad" cx="198" cy="290" r="20"/><path class="sk-lbad" d="M205.5 273.5 C209.3 274.7, 213.6 277.6, 215.3 281.2 C217.1 284.8, 216.8 291.2, 215.8 295.1 C214.8 299, 212.3 302.2, 209.1 304.6 C205.9 306.9, 200.6 309.4, 196.6 309.2 C192.7 309, 188.5 306.4, 185.5 303.5 C182.6 300.6, 179.6 296, 179.1 291.8 C178.6 287.6, 180.3 281.6, 182.5 278.2 C184.7 274.8, 188.1 272, 192.4 271.4 C196.8 270.8, 205.6 273.8, 208.5 274.7 C211.4 275.5, 210 276.4, 209.8 276.5 M192.6 272.1 C196.3 270.6, 201.6 269.6, 205.2 271.1 C208.8 272.7, 212.1 278, 214.1 281.4 C216.1 284.9, 217.6 288.3, 217 292 C216.3 295.6, 213 300.2, 210.1 303.1 C207.3 306, 203.5 309.1, 199.7 309.2 C195.9 309.2, 190.9 306.4, 187.5 303.5 C184 300.7, 180 295.7, 179 292.2 C177.9 288.6, 179 285.5, 181.3 282.2 C183.5 278.9, 190.4 273.9, 192.3 272.3 C194.1 270.7, 192.4 272.4, 192.4 272.8"/><text class="sk-t sk-b" x="198" y="296.8" font-size="20" text-anchor="middle">0</text><text class="sk-t sk-b" x="198" y="340" font-size="21" text-anchor="middle">cup</text><path class="sk-lbad sk-thick" d="M229.1 244.1 C229.3 251.8, 230.3 263.8, 231.9 291.2 M229.5 242.9 C229.1 257, 228.4 268.4, 230.5 289.8"/><path class="sk-lbad" d="M229.2 289.8 C229.3 287.1, 226.6 286.2, 222.9 278.7 M230 290.3 C227.7 286.8, 226.1 283.5, 223.6 278.7"/><path class="sk-lbad" d="M230.3 289.4 C231.1 288.4, 232.6 284.8, 236.7 279.6 M230.1 290 C232.3 286.5, 234 282.7, 236.4 278.6"/><text class="sk-t sk-cbad" x="236" y="269" font-size="20" text-anchor="start">-0.25</text><circle class="sk-fbad" cx="320" cy="290" r="20"/><path class="sk-lbad" d="M327.8 270.9 C331.5 272.1, 335.6 277.3, 337.5 281 C339.3 284.8, 339.9 289.3, 338.9 293.5 C337.9 297.7, 334.9 303.6, 331.4 306.3 C328 309, 322.4 309.9, 318.4 309.7 C314.3 309.5, 310 307.9, 307.3 305 C304.6 302.1, 303 296.6, 302.3 292.3 C301.5 288, 301.1 282.6, 303 279.2 C304.9 275.8, 309.5 273.1, 313.9 271.9 C318.2 270.8, 326.1 271.4, 329.2 272.1 C332.2 272.9, 332.1 275.9, 331.9 276.4 M321.4 269.6 C325.1 269.7, 329.6 273.3, 332.7 276.2 C335.9 279, 339.9 282.7, 340.2 286.7 C340.5 290.6, 337.1 296.2, 334.4 300.1 C331.8 303.9, 328.2 308.9, 324.4 310 C320.6 311.1, 314.9 308.7, 311.5 306.6 C308.2 304.6, 306.2 301.5, 304.4 297.7 C302.6 293.9, 299.9 288.1, 300.5 284 C301.1 279.9, 304.7 275.7, 308 273.3 C311.2 270.9, 317.7 270.5, 319.8 269.8 C322 269.2, 320.9 268.7, 320.9 269.3"/><text class="sk-t sk-b" x="320" y="296.8" font-size="20" text-anchor="middle">0</text><text class="sk-t sk-b" x="320" y="340" font-size="21" text-anchor="middle">cup</text><path class="sk-lbad sk-thick" d="M350.4 243.9 C350.4 252.6, 350.3 260.6, 350.4 288.5 M353.1 244 C351.5 260.2, 351.5 277.4, 352.1 290.9"/><path class="sk-lbad" d="M352.6 289.7 C350.7 287.4, 349.3 285.1, 345.2 279.3 M351.7 289.9 C349.7 285.6, 347 281.2, 345.5 279.1"/><path class="sk-lbad" d="M352.1 289.3 C354.1 287, 355.2 285.2, 359.1 278.6 M351.9 289.6 C353.5 287.5, 354.6 285.7, 359.1 279"/><text class="sk-t sk-cbad" x="358" y="269" font-size="20" text-anchor="start">-0.25</text><circle class="sk-fbad" cx="442" cy="290" r="20"/><path class="sk-lbad" d="M447.8 270.5 C451.4 271.7, 455.4 276.9, 457.4 280.8 C459.4 284.8, 460.4 289.9, 459.8 294.1 C459.2 298.2, 456.6 303, 453.7 305.7 C450.8 308.4, 446.4 310.1, 442.3 310.2 C438.2 310.3, 432.2 309.3, 429 306.4 C425.8 303.5, 423.8 297.2, 423.2 292.8 C422.7 288.5, 423.7 284, 425.7 280.3 C427.7 276.5, 431.2 271.9, 435.3 270.3 C439.4 268.7, 447.7 270.6, 450.3 270.9 C452.9 271.1, 451 271.2, 451 271.7 M449.9 270.7 C453.5 272, 459.5 276.6, 461.2 280.9 C462.8 285.1, 461.1 291.9, 459.7 296.2 C458.2 300.5, 456 304.3, 452.4 306.7 C448.7 309, 441.8 310.8, 437.8 310.3 C433.7 309.8, 430.3 307.3, 428.1 303.9 C425.8 300.5, 424.3 294.4, 424.4 289.7 C424.5 285.1, 426.6 279.4, 428.6 276.1 C430.7 272.9, 433.1 271.1, 436.7 270.2 C440.3 269.4, 447.8 270.6, 450.4 271 C453 271.4, 452.4 272.4, 452.4 272.7"/><text class="sk-t sk-b" x="442" y="296.8" font-size="20" text-anchor="middle">0</text><text class="sk-t sk-b" x="442" y="340" font-size="21" text-anchor="middle">drawer</text><path class="sk-lbad sk-thick" d="M471.8 243.8 C475.8 253.3, 474.6 261.7, 473.3 290.3 M474.4 243 C472.7 254, 473.3 265.6, 473.8 289.8"/><path class="sk-lbad" d="M474.3 289.7 C472.2 287.6, 471.9 285.5, 467.5 278.3 M474.3 290.3 C472.5 287.4, 470.7 284.2, 467.4 278.7"/><path class="sk-lbad" d="M473.9 289.3 C475.5 287.3, 476.3 285.6, 481.4 279.3 M473.6 290 C475.9 287, 477.8 283.4, 481 278.6"/><text class="sk-t sk-cbad" x="480" y="269" font-size="20" text-anchor="start">-0.25</text></svg><figcaption>The mean of 1, 0, 0, 0 is 0.25. The right answer stands 0.75 above it. Each wrong answer stands 0.25 below it.</figcaption></figure>

Subtract the group average from each mark. The result is called the **advantage**. It can be negative:

$$
\hat{A}_{i,t} = R_i - \mathrm{mean}(\mathbf{R})
$$

$$R_i$$ is the mark of answer $$i$$, and $$\mathbf{R}$$ is the list of all marks in the group. The small $$t$$ counts the tokens. The mark belongs to the whole answer, so every token $$t$$ of an answer gets the same advantage.

Here the mean is $$(1 + 0 + 0 + 0)/4 = 0.25$$, and the advantages are $$0.75, -0.25, -0.25, -0.25$$. They add up to 0. The group only says "this try was better than that one".

This is **GRPO**, Group Relative Policy Optimization. A **policy** is the model seen as a chooser: for each next word, it gives a chance to every possible word. Our page on [GRPO in the R1 series](/papers/deepseek-r1/part-2-grpo) builds the method from zero.

> [!WARNING] A common mistake
> A negative advantage does not mean "wrong", and a positive one does not mean "right". They mean "below" and "above this group". If rewards are 0.9 and 1.0, the 0.9 is pushed down.

### Why V3.2's formula has no division

> [!PAPER] · §3.1, the text after Equation 6 · page 7
> [![The ratio of Equation 6, and the advantage as reward minus the group mean](/img/papers/deepseek-v32/p6-advantage.png)](/img/papers/deepseek-v32/p6-advantage.png)
>
> **What it says:** The advantage comes from "subtracting the average reward of the group from the reward of output" $$o_i$$.
>
> **What it means:**
>
> The older recipe had one more step. An earlier sentence still says "normalizing", but the formula itself only subtracts the mean.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![DeepSeekMath divides by the group standard deviation](/img/papers/deepseek-v32/p6-math-std.png)](/img/papers/deepseek-v32/p6-math-std.png)
>
> **What it says:** The rewards are normalized by subtracting the average "and dividing by the group standard deviation".
>
> **What it means:**
>
> The **standard deviation** measures how far the marks usually lie from the mean. The first R1 paper divides by it too. V3.2 does not.

What did the division do? Take a group of $$G = 16$$ answers, and let $$\bar{R}$$ be their mean:

$$
\sigma = \sqrt{\frac{1}{G}\sum_{i=1}^{G}(R_i - \bar{R})^2}
$$

With 1 right answer of 16, the mean is $$1/16 = 0.0625$$ and the advantage is $$0.9375$$. For marks of 0 and 1, the formula becomes $$\sqrt{0.0625 \times 0.9375} = 0.242$$. Dividing gives $$0.9375 / 0.242 = 3.87$$.

<figure class="fig"><svg viewBox="0 0 700 332" role="img" aria-label="Bars. With 1 right answer of 16, the advantage is 0.94 with the mean only and 3.87 after the division. With 4: 0.75 and 1.73. With 8: 0.50 and 1.00. With 15: 0.06 and 0.26."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Advantage of a right answer in a group of 16</text><text class="t-note" x="118.0" y="79.0" text-anchor="end">1 of 16 right</text><path class="s1" d="M130,52H236.625Q240.625,52 240.625,56V66Q240.625,70 236.625,70H130Z"/><text class="t-strong" x="248.6" y="66.0" text-anchor="start">0.94</text><path class="s2" d="M130,74H583.0120348524752Q587.0120348524752,74 587.0120348524752,78V88Q587.0120348524752,92 583.0120348524752,92H130Z"/><text class="t-strong" x="595.0" y="88.0" text-anchor="start">3.87</text><text class="t-note" x="118.0" y="141.0" text-anchor="end">4 of 16 right</text><path class="s1" d="M130,114H214.5Q218.5,114 218.5,118V128Q218.5,132 214.5,132H130Z"/><text class="t-strong" x="226.5" y="128.0" text-anchor="start">0.75</text><path class="s2" d="M130,136H330.38199529312755Q334.38199529312755,136 334.38199529312755,140V150Q334.38199529312755,154 330.38199529312755,154H130Z"/><text class="t-strong" x="342.4" y="150.0" text-anchor="start">1.73</text><text class="t-note" x="118.0" y="203.0" text-anchor="end">8 of 16 right</text><path class="s1" d="M130,176H185.0Q189.0,176 189.0,180V190Q189.0,194 185.0,194H130Z"/><text class="t-strong" x="197.0" y="190.0" text-anchor="start">0.50</text><path class="s2" d="M130,198H244.0Q248.0,198 248.0,202V212Q248.0,216 244.0,216H130Z"/><text class="t-strong" x="256.0" y="212.0" text-anchor="start">1.00</text><text class="t-note" x="118.0" y="265.0" text-anchor="end">15 of 16 right</text><path class="s1" d="M130,238H133.375Q137.375,238 137.375,242V252Q137.375,256 133.375,256H130Z"/><text class="t-strong" x="145.4" y="252.0" text-anchor="start">0.06</text><path class="s2" d="M130,260H156.467468990165Q160.467468990165,260 160.467468990165,264V274Q160.467468990165,278 156.467468990165,278H130Z"/><text class="t-strong" x="168.5" y="274.0" text-anchor="start">0.26</text><rect class="s1" x="130" y="308" width="11" height="11" rx="2"/><text class="t-note" x="147.0" y="318.0" text-anchor="start">mean only (V3.2)</text><rect class="s2" x="290" y="308" width="11" height="11" rx="2"/><text class="t-note" x="307.0" y="318.0" text-anchor="start">also divided by the standard deviation (DeepSeekMath, R1)</text></svg><figcaption>Compare each orange bar with its blue partner. With 1 or 15 right answers the division multiplies the advantage by 4.13. With 8 right it doubles it.</figcaption></figure>

So the division enlarges the push most for very hard and very easy questions. [Liu et al. (2025)](https://arxiv.org/abs/2503.20783) call this a bias and advise against it. It also fails when all marks are equal, because it is then 0 divided by 0. DeepSeek does not say why it dropped the division.

## Who gives the marks? {§3}

> [!PAPER] · §3, Mixed RL Training · page 6
> [![Rewards for reasoning and agent tasks, and rubrics for general tasks](/img/papers/deepseek-v32/p6-rewards.png)](/img/papers/deepseek-v32/p6-rewards.png)
>
> **What it says:** Reasoning and agent tasks get a "rule-based outcome reward, length penalty, and language consistency reward". For general tasks, "each prompt has its own rubrics for evaluation".
>
> **What it means:**
>
> Some questions have an answer that a program can check. Others do not. So there are two kinds of marks.

| Task | Who grades it? | What is checked? | Example (ours) |
|---|---|---|---|
| reasoning, agents | rules in a program | the result | is the key in the teapot? 1 or 0 |
| | | the length | a small minus for rambling |
| | | the language | asked in English, answered in English |
| general tasks | another model | a list for this prompt | polite? names the key? under 50 words? |
| some search tasks | another model | a list of qualities | does the advice give reasons? |

The list is a **rubric**. In general tasks each prompt has its own, because a good poem and a good apology need different checks. A **generative reward model** is a language model that is used as the judge. The paper does not describe what this judge writes.

Search is the mixed case: some of its questions have one right answer, and others need a judge ([Part 9](part-9-practice-tasks-for-agents.md)).

The paper does not say how the separate marks are added up, or how large the penalties are.

## The school around it {§3}

> [!PAPER] · §3 · page 5
> [![Post-training has two steps and also uses sparse attention](/img/papers/deepseek-v32/p6-pipeline.png)](/img/papers/deepseek-v32/p6-pipeline.png)
>
> **What it says:** Post-training uses "sparse attention in the same way" as the sparse training before it. It "includes specialist distillation and mixed RL training".
>
> **What it means:**
>
> Pre-training is the library: the model reads a huge amount of text. Post-training is the school after it. V3.2 goes to the same school as V3.2-Exp, with two classes: learn from specialists, then practise everything together.

<figure class="fig"><svg viewBox="0 0 740 366" role="img" aria-label="The base model with sparse attention becomes specialists: mathematics, programming, logical reasoning, general agent tasks, agentic coding and agentic search, plus writing and general questions. Their data teaches one student, and one mixed reinforcement learning stage finishes DeepSeek-V3.2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">From one base model to V3.2</text><rect class="box" x="16.0" y="150.0" width="112.0" height="60.0" rx="8"/><text class="t-node" x="72.0" y="177.0" text-anchor="middle">base model</text><text class="t-muted" x="72.0" y="195.0" text-anchor="middle">sparse attention</text><rect class="box-1" x="186.0" y="48.0" width="158.0" height="30.0" rx="8"/><text class="t-node" x="265.0" y="68.0" text-anchor="middle">mathematics</text><line class="edge" x1="128.0" y1="180.0" x2="183.0" y2="63.0" marker-end="url(#ah)"/><line class="edge" x1="344.0" y1="63.0" x2="404.0" y2="180.0" marker-end="url(#ah)"/><rect class="box-1" x="186.0" y="88.0" width="158.0" height="30.0" rx="8"/><text class="t-node" x="265.0" y="108.0" text-anchor="middle">programming</text><line class="edge" x1="128.0" y1="180.0" x2="183.0" y2="103.0" marker-end="url(#ah)"/><line class="edge" x1="344.0" y1="103.0" x2="404.0" y2="180.0" marker-end="url(#ah)"/><rect class="box-1" x="186.0" y="128.0" width="158.0" height="30.0" rx="8"/><text class="t-node" x="265.0" y="148.0" text-anchor="middle">logical reasoning</text><line class="edge" x1="128.0" y1="180.0" x2="183.0" y2="143.0" marker-end="url(#ah)"/><line class="edge" x1="344.0" y1="143.0" x2="404.0" y2="180.0" marker-end="url(#ah)"/><rect class="box-1" x="186.0" y="168.0" width="158.0" height="30.0" rx="8"/><text class="t-node" x="265.0" y="188.0" text-anchor="middle">general agent tasks</text><line class="edge" x1="128.0" y1="180.0" x2="183.0" y2="183.0" marker-end="url(#ah)"/><line class="edge" x1="344.0" y1="183.0" x2="404.0" y2="180.0" marker-end="url(#ah)"/><rect class="box-1" x="186.0" y="208.0" width="158.0" height="30.0" rx="8"/><text class="t-node" x="265.0" y="228.0" text-anchor="middle">agentic coding</text><line class="edge" x1="128.0" y1="180.0" x2="183.0" y2="223.0" marker-end="url(#ah)"/><line class="edge" x1="344.0" y1="223.0" x2="404.0" y2="180.0" marker-end="url(#ah)"/><rect class="box-1" x="186.0" y="248.0" width="158.0" height="30.0" rx="8"/><text class="t-node" x="265.0" y="268.0" text-anchor="middle">agentic search</text><line class="edge" x1="128.0" y1="180.0" x2="183.0" y2="263.0" marker-end="url(#ah)"/><line class="edge" x1="344.0" y1="263.0" x2="404.0" y2="180.0" marker-end="url(#ah)"/><rect class="box-2" x="186.0" y="288.0" width="158.0" height="30.0" rx="8"/><text class="t-node" x="265.0" y="308.0" text-anchor="middle">writing and questions</text><line class="edge" x1="128.0" y1="180.0" x2="183.0" y2="303.0" marker-end="url(#ah)"/><line class="edge" x1="344.0" y1="303.0" x2="404.0" y2="180.0" marker-end="url(#ah)"/><rect class="box-3" x="408.0" y="150.0" width="120.0" height="60.0" rx="8"/><text class="t-node" x="468.0" y="177.0" text-anchor="middle">one student</text><text class="t-muted" x="468.0" y="195.0" text-anchor="middle">learns from their data</text><line class="path" x1="528.0" y1="180.0" x2="564.0" y2="180.0" marker-end="url(#ah-on)"/><rect class="box-on" x="568.0" y="150.0" width="156.0" height="60.0" rx="8"/><text class="t-node" x="646.0" y="177.0" text-anchor="middle">one mixed RL stage</text><text class="t-muted" x="646.0" y="195.0" text-anchor="middle">GRPO, all tasks at once</text><text class="t-muted" x="265.0" y="350.0" text-anchor="middle">specialists, each trained with RL</text><text class="t-note" x="646.0" y="234.0" text-anchor="middle">result: DeepSeek-V3.2</text></svg><figcaption>The base model becomes several specialists. Their work teaches one student, and one shared practice stage finishes the model.</figcaption></figure>

> [!PAPER] · §3, Specialist Distillation · pages 5 and 6
> [![Six specialist domains, and the gap closes after RL](/img/papers/deepseek-v32/p6-specialists.png)](/img/papers/deepseek-v32/p6-specialists.png)
>
> **What it says:** There are "six specialized domains", besides writing and general questions. A model trained on the specialists' data is "only marginally below those" specialists. Later RL "effectively eliminated" the gap.
>
> **What it means:**
>
> Each specialist starts from the same base model and practises one field, with a lot of RL. Then the specialists write worked examples, and one student learns from all of them. This copying is called **distillation**.
>
> Each field has examples in two styles: with long thinking, and with a direct answer. Different models write the two styles.
>
> The paper gives no table for the gap. We have only its word that the gap was small and then closed.

> [!PAPER] · §3, Mixed RL Training · page 6
> [![Reasoning, agent and alignment training are merged into one RL stage](/img/papers/deepseek-v32/p6-mixed-rl.png)](/img/papers/deepseek-v32/p6-mixed-rl.png)
>
> **What it says:** "we merge reasoning, agent, and human alignment training into one RL stage", which avoids "catastrophic forgetting".
>
> **What it means:**
>
> Train a network only on maths, and then only on code. The new lessons change the same weights, so its maths can get worse. This is **catastrophic forgetting**. A mixed stage helps: the model meets a little of everything all the time, so the old lessons stay in practice.

### Speciale: the same school, other rules

> [!PAPER] · §3 · page 6
> [![How V3.2 and V3.2-Speciale were trained](/img/papers/deepseek-v32/p6-speciale.png)](/img/papers/deepseek-v32/p6-speciale.png)
>
> **What it says:** V3.2 had "thousands of steps of continued RL training". Speciale was "trained exclusively on reasoning data with a reduced length penalty". It also uses the "dataset and reward method from DeepSeekMath-V2" for proofs.
>
> **What it means:**
>
> Three things change: the subjects (reasoning only), the penalty for long answers (reduced, but the paper gives no number), and the marks for proofs.

<details><summary>How does Speciale reward an honest self-check?</summary>

A proof cannot be marked by its last line. [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570) (§2.2) asks the model for a proof **and** a check of that proof. We use its published numbers here. The V3.2 paper does not say if Speciale used the same ones. The mark is:

$$
R = R_{format}\,(0.76\, R_Y + 0.24\, R_Z), \qquad R_Z = (1 - |s' - s|)\; R_{meta}
$$

$$R_Y$$ is the mark $$s$$ that a second model, the verifier, gives to the proof: 0, 0.5 or 1. The verifier can be wrong too. $$s'$$ is the mark that the first model gives itself. $$R_{format}$$ is 1 if the form is right. $$R_{meta}$$ is high if the faults that the self-check names are real and fit its mark, even if it missed one. We set both to 1.

Say the proof has a gap and the verifier gives 0.5. If the model admits the gap, $$R_Z = 1$$ and $$R = 0.76 \times 0.5 + 0.24 \times 1 = 0.62$$. If it claims a perfect proof, it is wrong by 0.5, so $$R_Z = 0.5$$ and $$R = 0.50$$. Honesty pays.

</details>

## How far may one push go? {§3.1}

Now we know **which** answers to push. The model takes several small learning steps on the same pile of answers. After the first step it is a slightly different model, but the answers are still from the old one. So we need to know how far each word has moved.

### The ratio (Equation 6)

If "teapot" had chance 0.4 and now has 0.6, its **ratio** is $$0.6 / 0.4 = 1.5$$.

$$
r_{i,t}(\theta) = \frac{\pi_\theta(o_{i,t} \mid q, o_{i,<t})}{\pi_{old}(o_{i,t} \mid q, o_{i,<t})}
$$

Read $$\pi(\text{word} \mid \text{before})$$ as "the chance that the model gives to this word, after this text". The text is the question $$q$$ and the tokens so far, $$o_{i,<t}$$.

The ratio has a second use. The old model writes "teapot" in 0.4 of the cases. Count each of them 1.5 times, and you get $$0.4 \times 1.5 = 0.6$$. That is how often the new model would write it. This trick is called **importance sampling**. In general, for any score $$f$$ of a word:

$$
\sum_{\text{words}} \pi_{old}\cdot \frac{\pi_\theta}{\pi_{old}}\cdot f = \sum_{\text{words}} \pi_\theta \cdot f
$$

The old chance cancels. This needs one condition: every word that the new model can say must be possible for the old one too. [Part 7](v32-keep-routing-and-mask.md) shows what happens when that fails.

> [!NOTE] One token, not the whole answer
> This ratio corrects one token, after a fixed text. For a whole answer you multiply the ratios of all its tokens. Two words that each rise from 0.5 to 0.6 lift the answer from 0.25 to 0.36. GRPO does not do that. Equation 5 is a practical stand-in, not an exact correction.

### The clip, side by side

The clip replaces a ratio outside the limits with the limit itself. The paper does not print its limits. We take 0.8 and 1.2, from $$\varepsilon = 0.2$$ in the original [PPO paper](https://arxiv.org/abs/1707.06347). Look at two tokens:

| Step | Token of the right answer | Token of a wrong answer |
|---|---|---|
| advantage | 0.75 | -0.25 |
| ratio | 1.5 | 0.6 |
| clipped ratio | 1.2 | 0.8 |
| ratio × advantage | 1.125 | -0.15 |
| clipped ratio × advantage | 0.9 | -0.2 |
| **the smaller one counts** | **0.9** | **-0.2** |

Both results stay the same if the ratio moves a little more. So these tokens get no more push from their marks in this step.

Walk along both rows of the table:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_v32_credit"></div><figcaption>The credit of a token against its ratio. For the right answer it climbs to 0.9 and then stays flat. For a wrong answer it is flat at -0.2 below the ratio 0.8, but there is no flat part on the other side. Pick a token, and compare the grey part with the thin line, which has no clip.</figcaption></figure>

The ratio itself is not locked, and it can pass the limit. Only the **credit** for going further stops. And if a wrong answer rises to ratio 1.5, the smaller value is $$1.5 \times (-0.25) = -0.375$$. No clip there: it is still pushed down.

### Equation 5, whole

> [!PAPER] · §3.1, Equation 5 · page 7
> [![Equation 5: the GRPO objective](/img/papers/deepseek-v32/p6-equation5.png)](/img/papers/deepseek-v32/p6-equation5.png)
>
> **What it says:** GRPO works on "a group of responses" that are "sampled from the old policy" for each question.
>
> **What it means:**
>
> "Old" is the important word. The model first writes a pile of answers. Then it takes several small learning steps on that pile. After the first step it is already a slightly different model, but the answers are still from the old one.

$$
\mathcal{J}(\theta) = \mathbb{E}\left[\frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|} \Big(\min\big(r_{i,t}\hat{A}_{i,t},\ \mathrm{clip}(r_{i,t}, 1-\varepsilon, 1+\varepsilon)\,\hat{A}_{i,t}\big) - \beta\, \mathbb{D}_{KL}\Big)\right]
$$

It looks heavy, but you know most pieces:

| Piece | Meaning | In our story |
|---|---|---|
| $$\mathcal{J}(\theta)$$ | the score to raise by changing the weights $$\theta$$ | the lesson |
| $$\mathbb{E}$$ | the average over many questions and groups | many questions |
| $$\frac{1}{G}\sum_i$$ | the average over the $$G$$ answers | 4 tries |
| $$\frac{1}{\lvert o_i \rvert}\sum_t$$ | the average over the tokens of answer $$o_i$$ | the words of one try |
| $$r_{i,t}$$ | new chance divided by old chance | how far we moved already |
| $$\mathrm{clip}$$, $$\min$$ | the smaller value of the table above | no credit past the limit |
| $$\beta\,\mathbb{D}_{KL}$$ | a fee for leaving the reference model | the next page |

### One group by hand

This is a separate small example. We keep the marks 1, 0, 0, 0, but take four answers of two tokens, each with a different first token. (Equal answers would have equal ratios.)

1. **Answer 1**, advantage 0.75, ratios 1.1 and 1.5. The tokens give $$1.1 \times 0.75 = 0.825$$ and 0.9. The average is 0.8625.
2. **Answer 2**, advantage $$-0.25$$, ratios 0.9 and 0.6. The tokens give $$-0.225$$ and $$-0.2$$. The average is $$-0.2125$$.
3. **Answers 3 and 4**, ratios 1. Each gives $$-0.25$$.

The reward part: $$(0.8625 - 0.2125 - 0.25 - 0.25)/4 = 0.0375$$.

Then comes the fee. With an invented KL of 0.02 and $$\beta = 0.1$$, the full score is $$0.0375 - 0.1 \times 0.02 = 0.0355$$.

What does 0.0375 mean? Before any change, every ratio was 1, so the reward part was the average of the four advantages: 0. Now it is above 0, so the model improved its score on this group.

**But how can a score of 0 teach anything?** Training follows the slope, not the score. For one written token, let $$g = \nabla_\theta \log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$$. This list of numbers says how the logarithm of the token's chance changes with each weight. The old chance is fixed, so the slope of the ratio is $$r_{i,t}\,g$$. An unclipped token therefore pushes with:

$$
\frac{1}{G\,|o_i|}\; r_{i,t}\,\hat{A}_{i,t}\; g
$$

At the start, each token of answer 1 gets $$0.75/(4 \times 2) = 0.09375$$. Each token of a wrong answer gets $$-0.25/8 = -0.03125$$. These numbers add up to 0, but each belongs to a **different token**, with its own $$g$$. So the pushes need not cancel.

A positive advantage pushes its token up, and a negative one pushes its token down. The sum of all pushes is the gradient. The optimizer, the rule that updates the weights, turns it into the change, often with a part of earlier gradients. All words share the same weights, and their chances must add up to 1. So one word can still move against its own push.

Note the $$|o_i|$$ below the line. Take two unclipped tokens with equal advantages and equal ratios. The one in a 2-token answer gets 5 times the factor of the one in a 10-token answer. Liu et al. call this a length bias. It is not the length penalty, which is part of the mark.

Here is the whole group in Python. You can paste it and run it:

```python
R = [1, 0, 0, 0]
ratios = [(1.1, 1.5), (0.9, 0.6), (1, 1), (1, 1)]

mean = sum(R) / len(R)
scores = []
for reward, pair in zip(R, ratios):
    advantage = reward - mean
    tokens = []
    for ratio in pair:
        clipped = max(0.8, min(ratio, 1.2))
        tokens.append(min(ratio * advantage, clipped * advantage))
    scores.append(sum(tokens) / len(tokens))

print(round(sum(scores) / len(scores), 4))    # 0.0375
```

Our longer script does the same by loops and by PyTorch:

[![Terminal: the advantages, the value of each answer, and 0.0375 by loops and by PyTorch](/img/papers/deepseek-v32/v32_part6_group-run.png)](/img/papers/deepseek-v32/v32_part6_group-run.png)

> [!TIP] Try it yourself
> Change the first line to `R = [1, 1, 1, 1]`. Predict the result before you run it. Then find the four advantages for the marks 1, 1, 0, 0 by hand.

> [!TAKEAWAYS]
> - One model answers the same question several times. The advantage is the mark minus the group mean.
> - V3.2 no longer divides by the standard deviation.
> - The ratio says how far one token has moved since the old model wrote it. The clip stops the credit when it has moved enough. It does not lock the ratio.
> - Rules grade the reasoning and agent tasks. A model with a rubric grades the general tasks, and also some search tasks.
> - Specialists in six domains teach one student. Then one mixed RL stage helps it keep all its skills.

## Check yourself

<details><summary>All four answers get the same total mark of 1. What do the marks teach?</summary>

Nothing. The mean is 1 and every advantage is 0. Only the KL fee can still give a push. This is also the first answer to the exercise. For 1, 1, 0, 0 the advantages are 0.5, 0.5, -0.5 and -0.5. (Four **right** answers can still differ: a length penalty gives them different marks.)

</details>

<details><summary>A token had chance 0.5 and now has 0.3. Its advantage is -0.25. Which value counts, and why?</summary>

The ratio is 0.3 / 0.5 = 0.6. The two values are -0.15 and, with the clip, -0.2. The smaller one counts: -0.2. It no longer changes if the token falls further, so there is no extra credit.

</details>

<details><summary>And if the advantage of that token is +0.75?</summary>

The values are 0.45 and 0.6. The smaller one is 0.45, without the clip. The token moved the wrong way, so it still gets a push up.

</details>

<details><summary>The advantages add up to 0. Why does the model still change?</summary>

Each advantage pushes its own tokens, and different tokens push the weights in different directions. So the pushes need not cancel.

</details>

<details><summary>Why mix all the tasks in one RL stage?</summary>

Training one skill after another can overwrite the earlier skills. A mixed stage keeps all of them in practice.

</details>

We still need the KL fee, $$\mathbb{D}_{KL}$$. DeepSeek found that the usual way to compute it can give one rare word far too much influence. [The next page](v32-the-kl-fix.md) shows why, and repairs it.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 817" role="group" aria-label="Mind map: GRPO"><path class="sk-f0" d="M264 381L336 381Q352 381 352 397L352 420Q352 436 336 436L264 436Q248 436 248 420L248 397Q248 381 264 381Z"/><path class="sk-l0" d="M264.3 379.1 C280.5 379.1, 294.3 380.2, 337 380.4 M263.6 379.9 C279.2 380.2, 293.2 381.5, 337.1 381.3 M336 381 C347.4 382.3, 350.6 387.3, 352.7 395.3 M335.3 378.8 C346 381, 352 388.3, 353 395 M351.2 397.1 C353.4 402.5, 353.8 409.2, 354.1 421.8 M352.2 397 C350.9 403.3, 352.2 411.3, 351.4 420.2 M352 420 C352.7 428.5, 344.7 435.7, 336.2 434.4 M351.6 421.7 C354.1 428.5, 345 435.9, 334.7 435.5 M335.2 437.2 C318.4 435, 298.6 436, 266.1 434.4 M336.4 436.8 C318.3 437.4, 298.8 436, 264.5 435.1 M264 436 C252.6 436.6, 249.7 432.5, 249.7 421.2 M266.2 435.1 C253.9 433.7, 248.1 429.3, 247 418.1 M248.7 418.3 C249.6 412.2, 250.3 409.6, 248.6 395.5 M247.3 419.9 C248.1 412.5, 247.6 407.7, 247.6 397 M248 397 C249.3 385.9, 252.9 379.1, 264.4 379.9 M249.6 398.9 C247.8 386.6, 254.1 383.3, 261.7 380.7 M264 381 C264 381, 264 381, 264 381 M264 381 C264 381, 264 381, 264 381"/><text class="sk-t sk-b" x="300" y="415.1" font-size="19.5" text-anchor="middle">GRPO</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="289.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 394.8C242 394.8 242 41.0 236 41.0"/><path class="sk-l3" d="M248 396.4C242 396.4 242 42.6 236 42.6"/><path class="sk-f3" d="M11 8L223 8Q233 8 233 18L233 64Q233 74 223 74L11 74Q1 74 1 64L1 18Q1 8 11 8Z"/><path class="sk-l3" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.7 34.1, 234.3 46.6, 232.6 66 M232.3 18.1 C231.9 30.8, 233.2 41.9, 233.4 64.9 M233 64 C231.6 70.3, 228.7 73.9, 221.7 76.2 M234.3 64.6 C231.9 69.3, 227.2 75, 220.7 71.7 M223.1 73.6 C146.5 76.1, 66.8 74.6, 12.9 75.1 M222.1 74.9 C172 73.2, 120 73.6, 11.9 73.8 M11 74 C5.9 75.8, 3 70.2, -0.7 62.6 M12.5 72.3 C4.8 76.1, 0 71.8, 3.3 65.2 M0.6 65.7 C3.1 47, 2.7 35.4, 1.4 19.3 M0.5 62.9 C0.3 46.2, 0.8 30.2, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">1. What is the</text><text class="sk-t sk-b" x="117" y="60.1" font-size="19.5" text-anchor="middle">advantage?</text><g class="mm-n"><path class="sk-l3" d="M7.8 79.7 C7.3 118.3, 9.4 160.2, 6.7 284.1 M6.8 77.1 C5.5 153.5, 4.7 231, 7.4 282"/><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">one model, four tries,</text><text class="sk-t" x="20" y="128" font-size="19.5" text-anchor="start">four marks</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">mark - group mean</text><text class="sk-t" x="20" y="196" font-size="19.5" text-anchor="start">1, 0, 0, 0 gives +0.75</text><text class="sk-t" x="20" y="221" font-size="19.5" text-anchor="start">and three times -0.25</text><text class="sk-t" x="20" y="255" font-size="19.5" text-anchor="start">no division by the</text><text class="sk-t" x="20" y="280" font-size="19.5" text-anchor="start">standard deviation</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="323.0" width="234" height="230.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 408.5C242 408.5 242 356.0 236 356.0"/><path class="sk-l2" d="M248 410.1C242 410.1 242 357.6 236 357.6"/><path class="sk-f2" d="M11 323L223 323Q233 323 233 333L233 379Q233 389 223 389L11 389Q1 389 1 379L1 333Q1 323 11 323Z"/><path class="sk-l2" d="M10.7 323.7 C54.5 322, 94.8 323.8, 223.8 322.5 M11.2 323.4 C94.1 322.6, 178 323.5, 223.8 323.8 M223 323 C229.8 325, 233.3 328.4, 234.3 332.7 M222 323.1 C229.9 320.9, 235.1 328.1, 234.6 333.7 M233.6 331.7 C234 349.2, 231.7 367.8, 233.8 381 M232 333.5 C233.2 350.5, 232.6 368.3, 232.9 377.9 M233 379 C231.3 386.5, 227.8 388.8, 221.9 390.6 M234 379.8 C231.6 387.6, 231.5 388.2, 225.1 390.3 M224.3 390.1 C177.5 390.1, 132.9 390.9, 12.9 387.1 M223 389.9 C157.7 388.2, 91.6 388.9, 10.2 389.1 M11 389 C2.6 387, 3 386.3, 1.4 381 M10.4 387.4 C5.7 389.5, 1.8 386.4, 1.1 380.5 M2.9 378.7 C-1.2 366.3, 0.8 356.7, 2.2 330.9 M1.9 379.2 C1.5 361, 1.8 343.2, 0.5 333.1 M1 333 C2.5 324.7, 2.5 322.8, 11.4 324.8 M2.7 333.2 C2.2 328.3, 6.8 324.1, 9.4 325.2 M11 323 C11 323, 11 323, 11 323 M11 323 C11 323, 11 323, 11 323"/><text class="sk-t sk-b" x="117" y="350.1" font-size="19.5" text-anchor="middle">2. What is the</text><text class="sk-t sk-b" x="117" y="375.1" font-size="19.5" text-anchor="middle">ratio?</text><g class="mm-n"><path class="sk-l2" d="M5.4 392.6 C7 424, 8.8 452.2, 4.9 541.1 M7.6 392.6 C7.7 423.2, 8.2 454.7, 6.1 539.6"/><text class="sk-t" x="20" y="418" font-size="19.5" text-anchor="start">new chance ÷ old</text><text class="sk-t" x="20" y="443" font-size="19.5" text-anchor="start">chance</text><text class="sk-t" x="20" y="477" font-size="19.5" text-anchor="start">0.4 to 0.6 is ratio 1.5</text><text class="sk-t" x="20" y="511" font-size="19.5" text-anchor="start">it corrects one token,</text><text class="sk-t" x="20" y="536" font-size="19.5" text-anchor="start">not the whole answer</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="579.0" width="234" height="230.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 422.3C242 422.3 242 599.5 236 599.5"/><path class="sk-lbad" d="M248 423.9C242 423.9 242 601.1 236 601.1"/><path class="sk-fbad" d="M11 579L223 579Q233 579 233 589L233 610Q233 620 223 620L11 620Q1 620 1 610L1 589Q1 579 11 579Z"/><path class="sk-lbad" d="M12.4 577.6 C53.9 579.2, 97.6 579.4, 222.3 579.3 M11.8 579.9 C61.6 578.1, 111.5 577.8, 222.6 579.3 M223 579 C230.8 580, 233.8 582.4, 235 591 M224.7 578.7 C227.7 580.3, 231.6 581.1, 235.5 588.1 M234.2 588.8 C233.4 594.8, 232.5 600.1, 234.9 611.9 M234 589.8 C233.2 595, 233 601.1, 232.3 609.2 M233 610 C230.9 618.7, 231.3 619.8, 222.2 620.9 M233.7 611 C231.3 616.8, 230.8 622.4, 224.4 620 M221.6 618.8 C166.1 623.9, 114.2 623.2, 12.9 619 M223.8 620.8 C141.5 621, 61.4 620.2, 10.4 620.3 M11 620 C3.7 618.5, 2.9 618.4, -1 610.9 M12.7 618.6 C6.6 618.9, -1.3 617, -1.2 611.8 M0.9 612 C0 601.8, 0 594.6, 3 587.9 M1.2 609.2 C0.3 606.3, 0.5 601, 1.8 588.7 M1 589 C-1 581.8, 4.6 580.2, 10.5 580.2 M-0.9 587.8 C1.9 582, 3.4 580.3, 11.3 576.7 M11 579 C11 579, 11 579, 11 579 M11 579 C11 579, 11 579, 11 579"/><text class="sk-t sk-b" x="117" y="606.1" font-size="19.5" text-anchor="middle">3. Why the clip?</text><g class="mm-n"><path class="sk-lbad" d="M7.3 625.7 C2.8 658.2, 4 693.8, 7.5 793.6 M6.1 624.2 C7.9 668.7, 7.6 711.5, 7 795"/><text class="sk-t" x="20" y="649" font-size="19.5" text-anchor="start">it stops the credit,</text><text class="sk-t" x="20" y="674" font-size="19.5" text-anchor="start">not the ratio</text><text class="sk-t" x="20" y="708" font-size="19.5" text-anchor="start">right: 0.9 counts, not</text><text class="sk-t" x="20" y="733" font-size="19.5" text-anchor="start">1.125</text><text class="sk-t" x="20" y="767" font-size="19.5" text-anchor="start">wrong: -0.2 counts,</text><text class="sk-t" x="20" y="792" font-size="19.5" text-anchor="start">not -0.15</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="205.0" rx="10"/><path class="sk-l1 sk-thick" d="M352 394.8C358 394.8 358 41.0 364 41.0"/><path class="sk-l1" d="M352 396.4C358 396.4 358 42.6 364 42.6"/><path class="sk-f1" d="M377 8L589 8Q599 8 599 18L599 64Q599 74 589 74L377 74Q367 74 367 64L367 18Q367 8 377 8Z"/><path class="sk-l1" d="M376.2 8.5 C419.3 5.6, 462.5 7.9, 590.6 9.1 M376.6 7.5 C435.6 9.5, 493.8 8.2, 589.4 7.8 M589 8 C597.8 8, 600.4 9.4, 597.4 18 M589 7.2 C596.6 7.7, 599.2 12.1, 597.3 15.6 M600.8 19 C599.5 29.6, 600 42.3, 597.7 65.9 M599.8 17 C598.5 35.6, 598.7 53.2, 600 63.4 M599 64 C600.9 69.4, 596.4 73.8, 588.4 74.3 M599.5 65.2 C596.9 68.9, 596.1 74.5, 589.7 72.6 M588.7 74.3 C524.6 72, 457.6 73.6, 378.9 73.8 M588.7 74.8 C535.6 75, 483.8 74.5, 376.7 74.5 M377 74 C370.8 73, 368.8 69.1, 367 63.9 M376.6 72.7 C368.4 76.4, 366.5 70.5, 367.7 66.2 M364.9 64 C366.1 50.6, 368.5 36, 365.3 17.9 M366.4 64.5 C366.6 52.6, 366.6 42.4, 366.9 17.2 M367 18 C365.8 12, 368.2 6.2, 375.6 8.6 M366 19.7 C367.7 13.7, 371.1 9.6, 379.2 6.2 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">4. What is the</text><text class="sk-t sk-b" x="483" y="60.1" font-size="19.5" text-anchor="middle">score?</text><g class="mm-n"><path class="sk-l1" d="M370.8 77.4 C373.7 100.3, 370 128.4, 371.8 198.4 M372.9 78.8 C371.8 114.6, 372.9 150.8, 374 198.5"/><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">average over tokens,</text><text class="sk-t" x="386" y="128" font-size="19.5" text-anchor="start">then over answers</text><text class="sk-t" x="386" y="162" font-size="19.5" text-anchor="start">our group: 0.0375</text><text class="sk-t" x="386" y="196" font-size="19.5" text-anchor="start">then minus the KL fee</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="248.0" width="234" height="221.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 408.5C358 408.5 358 281.0 364 281.0"/><path class="sk-l4" d="M352 410.1C358 410.1 358 282.6 364 282.6"/><path class="sk-f4" d="M377 248L589 248Q599 248 599 258L599 304Q599 314 589 314L377 314Q367 314 367 304L367 258Q367 248 377 248Z"/><path class="sk-l4" d="M377.8 246.5 C418.6 251.8, 461.4 248.5, 589.1 249.8 M377.3 248 C445.5 247, 512.1 246.5, 588.3 247.3 M589 248 C594.4 247, 600.9 251.9, 598.2 256 M587.3 246.7 C594.4 246.1, 600.8 249.1, 598.2 259.1 M597 260.2 C599.9 274.2, 597.4 288.5, 598.8 305.8 M599.6 257.3 C599.8 271.1, 600.3 284, 599.5 303.7 M599 304 C600.5 310.6, 595.5 313.7, 588.7 313.7 M599.2 305.4 C596.6 312.2, 595.4 312.6, 589.1 316.2 M589.8 315.8 C513.2 310.9, 438.9 311, 378.9 314.7 M589.6 314.8 C521.4 314.9, 453.6 314.8, 376.9 314.7 M377 314 C371.8 313.5, 368.8 310.2, 369.1 302.9 M379 312.9 C369.2 314.8, 368.4 310.1, 365.4 306.5 M367.3 302 C367.4 294.9, 367.8 282.3, 366.1 258.9 M367.8 303.5 C367.9 292.4, 367.7 280.3, 366.1 258.9 M367 258 C366.6 253.1, 370.2 247.7, 379.1 248 M366.8 258.3 C367.4 251.3, 372.8 249.8, 376 246.7 M377 248 C377 248, 377 248, 377 248 M377 248 C377 248, 377 248, 377 248"/><text class="sk-t sk-b" x="483" y="275.1" font-size="19.5" text-anchor="middle">Who gives the</text><text class="sk-t sk-b" x="483" y="300.1" font-size="19.5" text-anchor="middle">marks?</text><g class="mm-n"><path class="sk-l4" d="M372.7 319.6 C373.5 346.1, 373.6 371, 374.4 455.3 M373.7 317.2 C371.9 364.8, 372.2 412.6, 372.7 453.9"/><text class="sk-t" x="386" y="343" font-size="19.5" text-anchor="start">reasoning, agents:</text><text class="sk-t" x="386" y="368" font-size="19.5" text-anchor="start">rules in a program</text><text class="sk-t" x="386" y="402" font-size="19.5" text-anchor="start">general tasks, some</text><text class="sk-t" x="386" y="427" font-size="19.5" text-anchor="start">search: a model with a</text><text class="sk-t" x="386" y="452" font-size="19.5" text-anchor="start">rubric</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="504.0" width="234" height="305.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 422.3C358 422.3 358 537.0 364 537.0"/><path class="sk-l0" d="M352 423.9C358 423.9 358 538.6 364 538.6"/><path class="sk-f0" d="M377 504L589 504Q599 504 599 514L599 560Q599 570 589 570L377 570Q367 570 367 560L367 514Q367 504 377 504Z"/><path class="sk-l0" d="M375.6 504.4 C418 505.1, 460.4 504, 587.6 502.7 M377.9 504.5 C453.4 505.5, 530.4 505.8, 589.1 504.8 M589 504 C595.4 501.9, 597.1 505.9, 598.9 514.3 M590 502.3 C597.2 505.6, 597.4 507.2, 599.1 513.5 M597.6 512.9 C600.3 525.5, 599.2 532.2, 600 561.8 M599.4 513.7 C598.8 531.7, 599.7 551.3, 599 559.9 M599 560 C600.1 567.7, 594.6 569.7, 588.9 569 M598.9 561.6 C601.4 566.4, 594.7 571.8, 588.4 570.9 M587.1 569.5 C548 569.7, 504.9 568.3, 378.9 571.6 M588.5 570.8 C507.1 570.8, 425.2 571.1, 377.2 571 M377 570 C368.5 570, 368.7 567.3, 366.7 557.9 M376.9 569 C370.1 569.3, 365.2 565.7, 368.2 557.8 M365.3 560.3 C367.5 546, 365.9 526.3, 366.8 515.9 M367 560.8 C366.9 548.2, 366.5 534.2, 367.4 514.5 M367 514 C367.5 505.8, 372.3 505.1, 378.3 503.4 M367.7 512.9 C367.1 504.9, 369.4 506, 377.9 503.2 M377 504 C377 504, 377 504, 377 504 M377 504 C377 504, 377 504, 377 504"/><text class="sk-t sk-b" x="483" y="531.1" font-size="19.5" text-anchor="middle">How is the school</text><text class="sk-t sk-b" x="483" y="556.1" font-size="19.5" text-anchor="middle">built?</text><g class="mm-n"><path class="sk-l0" d="M374.4 573.4 C373.4 617.2, 373.1 661.3, 372.7 796 M372.4 573.8 C376.1 658.6, 375.8 743.3, 373.5 795.5"/><text class="sk-t" x="386" y="599" font-size="19.5" text-anchor="start">specialists in six</text><text class="sk-t" x="386" y="624" font-size="19.5" text-anchor="start">domains teach one</text><text class="sk-t" x="386" y="649" font-size="19.5" text-anchor="start">student</text><text class="sk-t" x="386" y="683" font-size="19.5" text-anchor="start">then one mixed RL</text><text class="sk-t" x="386" y="708" font-size="19.5" text-anchor="start">stage</text><text class="sk-t" x="386" y="742" font-size="19.5" text-anchor="start">Speciale: only</text><text class="sk-t" x="386" y="767" font-size="19.5" text-anchor="start">reasoning, a smaller</text><text class="sk-t" x="386" y="792" font-size="19.5" text-anchor="start">length fee</text></g></g></svg><figcaption>The whole page: compare each answer with its own group, and stop the credit once a token has moved far enough.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [DeepSeekMath, where GRPO began](https://arxiv.org/abs/2402.03300) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)


---
title: "The Maths of DeepSeek, From Zero"
description: "The tools behind every DeepSeek equation, from school arithmetic up: the dot product, the matrix, softmax, the logarithm, the loss and the slope."
date: 2027-01-01
tags: [deepseek, maths, attention, mixture-of-experts, grpo, reinforcement-learning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 30
motif: grid
accent: "#e0a84f"
---

DeepSeek-R1-Zero went from 15.6% to 77.9% on AIME 2024, a hard maths competition for school students. One kind of training rule did that, called GRPO. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) tells the story. Here is GRPO as the DeepSeekMath paper first wrote it:

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

It looks heavy. But every step in it is a small one: add, subtract, multiply, divide, or pick the smaller or larger of two numbers. Only three tools go beyond that: the square root, the exponential and the logarithm. The three maths pages build them from school arithmetic. At rung 14 you compute this whole line with a pencil for a group of four answers. The result is 0.123.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1, equation 3 · page 13
> [![DeepSeekMath page 13: GRPO samples a group of outputs from the old policy and optimizes the policy model by maximizing the following objective, followed by equation 3 with the min, the clip and the KL term](/img/deepseek/papers/p10-grpo-eq.png)](/img/deepseek/papers/p10-grpo-eq.png)
>
> **What it says:** GRPO samples a group of outputs and optimizes the policy model "by maximizing the following objective".
>
> **What it means:**
>
> This is the same line as above, in the paper's own print. Its first row, with the letter E, only says "on average over questions and over groups of answers". The fraction inside the min is a ratio of two probabilities. The letter A with a hat is a score for one answer, compared with the other answers of its group. The last term is a distance between two models.
>
> Each of the three needs a few smaller ideas first. A probability needs softmax. A distance between models needs the logarithm. The reason why this line trains a model at all needs the slope. So the ladder starts far below this line and climbs to it.

> [!TIP] The whole idea in one minute
> A language model does one thing many times: it multiplies numbers in pairs and adds the products. That is the **dot product**. Stack dot products and you get a **matrix**.
>
> **Softmax** turns a list of scores into shares that add up to 1. Minus the **logarithm** of the share of the right token is the **loss**, and the **slope** of the loss says how to change the weights.
>
> DeepSeek's own equations use these pieces again. **Attention** is dot products, a softmax and a weighted sum. **MLA** writes one big matrix as two small ones. The **router** keeps the 8 best of 256 scores.
>
> **FP8** rounds numbers to a coarse grid. **Sparse attention** keeps the best 2,048 scores. **GRPO** compares each answer with the mean of its group.

The pages before this one, up to [the late-2026 releases](deepseek-late-2026-releases.md), tell what DeepSeek built. These last three pages hold the maths under it.

The ladder has 15 rungs on three pages. This page holds rungs 1 to 5, the tools. Read the three pages in order once. After that, come in from any page of the series: every rung has its own heading, and every rung names the pages that use it.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A stair of three steps. Step one, the tools, rungs 1 to 5. Step two, the model, rungs 6 to 11. Step three, reasoning, rungs 12 to 15. You are on step 1: dot product, matrix, softmax, logarithm and loss, slope."><path class="sk-f3" d="M26 232L182 232Q194 232 194 244L194 302Q194 314 182 314L26 314Q14 314 14 302L14 244Q14 232 26 232Z"/><path class="sk-l3 sk-hatch" d="M17.1 234.8 C17.1 234.8, 17.1 234.8, 17.1 234.8 M17.1 234.8 C17.1 234.8, 17.1 234.8, 17.1 234.8 M15.1 250.7 C21.9 245.3, 24.8 242.3, 30.5 234.8 M16 249.2 C20.3 245.7, 23.8 242.4, 28.2 235 M17.7 264.1 C27.1 254, 36 241.6, 41.3 236.1 M16.2 263.2 C22.4 254.7, 30 246.9, 40.6 235.2 M15.3 275.3 C28.1 264.6, 41.1 251, 51.2 233.5 M16.3 276.6 C27.5 263.5, 38.5 253, 52.6 234.8 M17.1 288.9 C27.5 276.4, 36 264.2, 63.9 236.8 M17.7 289.2 C34.8 271.4, 52.6 250.8, 64.4 235.9 M17.7 302.2 C32.1 285.9, 48.9 268.5, 74.6 234.3 M17.4 303.5 C36.8 279.8, 56.9 257.5, 76.9 235.6 M22.8 310.6 C40.9 286, 61 261.3, 88.1 233.4 M22.5 311.7 C38.5 292.8, 53.1 274.9, 88 234 M35 311.2 C46.1 294.5, 63.9 278.2, 99.4 236.7 M33.8 310 C51.1 291.2, 66.3 272.1, 101.2 235.6 M47.8 310.1 C60.3 292.7, 76 275.5, 112.3 234.3 M46.2 310.1 C70.2 283.8, 92.2 256.8, 113.1 234.9 M56.1 311.4 C79.7 290.9, 95.7 266, 122.5 233.5 M58.6 310.4 C73.7 293.6, 87.8 276.8, 125 235.4 M68 310.7 C90.9 286.2, 114.1 260.5, 136.9 233.3 M70.6 311.3 C92 286.3, 113.1 261.8, 135.6 236.1 M80.6 309 C107.5 282, 133.1 253.2, 148.3 236.8 M81.4 310.6 C106.4 281, 134.1 252.3, 148.1 235 M93.6 312 C109.4 294, 126.9 278, 162.2 234.1 M93.2 311.7 C117.4 283.3, 142.8 256.4, 160 234.8 M105.9 312.9 C128.5 285.2, 153.2 258.7, 173.3 236.3 M107.1 310.9 C119.5 294.5, 135.4 278.6, 171.8 235 M118.2 308.9 C145.1 281.3, 169.7 250.5, 183.7 236.4 M118.3 310.4 C137.6 289.7, 154.8 268.9, 183.2 236.1 M129.1 310.3 C145.5 294.7, 161.6 274.7, 190.4 240.3 M130.6 310.5 C149.6 288.6, 170.3 265.9, 191.2 240.5 M140.8 309.4 C156.1 294.8, 173.7 275.4, 193.5 255.5 M141.2 310.2 C155 296.4, 168.2 279.9, 191.8 254.8 M151.4 311.4 C168.6 293.7, 180.3 280.2, 192 267.7 M153.1 310.4 C163.3 301.1, 171.4 290.6, 192.7 268.1 M165.4 312 C173.2 300.2, 183 289.7, 192.9 280.6 M165.3 311.9 C173.1 302, 180.1 294.5, 191.8 282.5 M176 311.7 C180 308.4, 186.3 300.9, 193.4 293 M177.1 310.6 C181.6 306.4, 184.6 303.1, 191.7 294.3 M189.2 311 C190.2 310.4, 190.7 309.3, 191.5 308.3 M189.2 311.6 C189.9 310.3, 191 309.5, 191.8 308.3"/><path class="sk-l3" d="M26.9 233.9 C56.6 230, 90.1 230.9, 181.6 233.3 M25.8 231 C84.4 230.5, 141.4 232.1, 182.4 230.9 M182 232 C191.8 230.1, 194 234.7, 194.9 242.5 M181.8 232.4 C188.8 233.2, 192.8 236.7, 195.1 245.4 M194.3 242.1 C192.7 258.4, 194.1 272.2, 192 304 M194.3 244.3 C194.2 257.2, 193.4 268.6, 193 301.9 M194 302 C194.7 308, 188.6 316.1, 180.8 313.7 M195.1 300.5 C195.3 310.3, 189.7 314.1, 181.9 316 M180.6 314.4 C121.6 313.3, 59.9 315.1, 28.2 315.7 M182.6 315 C139.5 314.3, 94.7 313.8, 26 313.9 M26 314 C20.1 313.9, 16 307.9, 15.5 300.1 M24.3 312.4 C18.9 315.3, 13.9 310.9, 12.6 300.8 M12.6 300.5 C13.8 285.8, 14.6 267.3, 14.8 245.8 M14.2 301.5 C13.8 285.4, 13.1 269.7, 13.9 243.2 M14 244 C15.1 233.8, 19.6 231.1, 24.6 231.9 M15.2 244.9 C15.4 234.1, 17.1 230.4, 26 231.5 M26 232 C26 232, 26 232, 26 232 M26 232 C26 232, 26 232, 26 232"/><text class="sk-t sk-b" x="104" y="267" font-size="20" text-anchor="middle">the tools</text><text class="sk-t sk-cq" x="104" y="292.6" font-size="19.5" text-anchor="middle">rungs 1 to 5</text><path class="sk-l0" d="M133.8 223.9 C138.7 219.1, 151 200.5, 162.2 195.7 C173.5 191, 194.6 195.4, 201.3 195.5 M132.6 223 C137.5 217.9, 149.9 198.8, 161.7 194.4 C173.4 189.9, 196.3 196.2, 203.2 196.3"/><path class="sk-l0" d="M201.4 195.9 C199 197.2, 197.2 197.6, 188.7 200.2 M202.2 195.9 C199.1 196.3, 196.6 197.2, 189.2 199.7"/><path class="sk-l0" d="M202.6 195.5 C200.3 194.4, 199.1 192.6, 192.8 186.7 M202.3 196.4 C200.3 194.2, 198.2 191.9, 192.9 186.7"/><path class="sk-f0" d="M222 156L378 156Q390 156 390 168L390 226Q390 238 378 238L222 238Q210 238 210 226L210 168Q210 156 222 156Z"/><path class="sk-l0" d="M222.3 157.7 C251.2 157.1, 283.6 158.5, 378.5 154.6 M221.1 156.2 C262.3 156.5, 302 155.5, 378 156 M378 156 C385.4 156.5, 391.1 159.1, 388 166.8 M378.8 155.4 C385.5 154, 392 159.8, 387.9 166.3 M391.5 168.4 C388.1 188.5, 387.8 211.4, 390.3 227.9 M389.8 169 C390.4 181.5, 390.4 195, 390.2 226.4 M390 226 C389.9 234.4, 387.2 240, 377.3 236.4 M390.6 224.9 C390.6 235.7, 384.3 239.4, 376.5 237.3 M379.2 237.5 C335.3 239, 291.8 237.3, 224.2 237.3 M378.3 238.9 C343.8 237.9, 310 238.3, 222.6 238.4 M222 238 C213.9 238.9, 211.9 234.1, 211.2 226.4 M220.5 236.6 C211.6 236.1, 208.6 234.1, 209.2 225.5 M208.9 224.8 C211.3 204.2, 208 184.4, 207.9 167.4 M210.9 225.9 C208.8 208.5, 210 188.6, 210.4 168.5 M210 168 C208.4 160.1, 215.3 157.9, 223.3 154.7 M208.6 166 C210.8 158.4, 216.5 154.9, 220.7 156.4 M222 156 C222 156, 222 156, 222 156 M222 156 C222 156, 222 156, 222 156"/><text class="sk-t sk-b" x="300" y="191" font-size="20" text-anchor="middle">the model</text><text class="sk-t sk-cq" x="300" y="216.6" font-size="19.5" text-anchor="middle">rungs 6 to 11</text><path class="sk-l0" d="M330.6 147.6 C335.4 142.9, 347 123.7, 358.2 119.1 C369.3 114.6, 390.8 120.1, 397.6 120.3 M329.8 146.6 C334.6 142.1, 346.4 124.9, 357.6 120.3 C368.7 115.6, 389.8 118.9, 396.8 118.7"/><path class="sk-l0" d="M397.2 119.8 C396.1 120, 392.3 122.1, 385 123.3 M398 120.3 C393.9 121.1, 390.6 122.2, 385.8 123.3"/><path class="sk-l0" d="M398.3 119.4 C395.9 118.6, 394.3 115.4, 389.1 111.3 M398.1 120 C395.3 117.1, 392 113.9, 388.8 110.3"/><path class="sk-f0" d="M418 80L574 80Q586 80 586 92L586 150Q586 162 574 162L418 162Q406 162 406 150L406 92Q406 80 418 80Z"/><path class="sk-l0" d="M417.7 81.6 C450.2 80.2, 481.6 77.6, 575.4 80.3 M418.7 79.2 C471.3 80.2, 525 81.2, 573.7 78.9 M574 80 C583.4 78.4, 583.8 83.5, 585.6 91.1 M575.9 78.5 C582.1 79.9, 586.1 82.9, 585.7 92.3 M584.3 90.3 C584.9 106.9, 587.6 123, 584.2 151.8 M585.4 91.5 C584.5 105.7, 585.2 119.2, 585.1 150.9 M586 150 C585.1 156.3, 581.4 163.9, 573.8 163.5 M586.1 149.3 C586 156.1, 583.9 159.7, 576.3 163.5 M573.4 160.6 C513.4 164.8, 456.8 164, 420.1 163.3 M574.1 162.9 C519 163.6, 462.9 162.7, 416.9 163 M418 162 C412.1 164, 407.8 155.9, 406.9 148.4 M416.7 160.9 C409.3 162.1, 408.3 157.3, 405.8 150.2 M405.3 149.2 C404.3 127, 405.8 106, 405.4 93.4 M405.3 150.2 C405.4 129.4, 406.2 107.4, 406.9 91.6 M406 92 C406 81.9, 410.9 80.4, 417.5 81.9 M406.3 91.6 C406.2 82.8, 410.8 79.4, 420.5 81.4 M418 80 C418 80, 418 80, 418 80 M418 80 C418 80, 418 80, 418 80"/><text class="sk-t sk-b" x="496" y="115" font-size="20" text-anchor="middle">reasoning</text><text class="sk-t sk-cq" x="496" y="140.6" font-size="19.5" text-anchor="middle">rungs 12 to 15</text><text class="sk-t sk-c2 sk-b" x="104" y="188" font-size="21" text-anchor="middle">you are here</text><path class="sk-l2" d="M102.4 196.4 C102.4 201.8, 102.3 206.5, 102.4 224.5 M105.1 196.5 C103.5 206.7, 103.5 217.9, 104.1 226.9"/><path class="sk-l2" d="M104.6 225.7 C102.7 223.4, 101.3 221.1, 97.2 215.3 M103.7 225.9 C101.7 221.6, 99 217.2, 97.5 215.1"/><path class="sk-l2" d="M104.1 225.3 C106.1 223, 107.2 221.2, 111.1 214.6 M103.9 225.6 C105.5 223.5, 106.6 221.7, 111.1 215"/><path class="sk-l0 sk-dash" d="M13.6 338.6 C128.3 341.4, 242.4 340.6, 585.2 338.8 M14 338.1 C143.8 338.8, 274.1 339.1, 585.7 338"/><text class="sk-t" x="300" y="374" font-size="20" text-anchor="middle">dot product, matrix, softmax,</text><text class="sk-t" x="300" y="402" font-size="20" text-anchor="middle">logarithm and loss, slope</text></svg><figcaption>The path of the three maths pages. You are on the first: rungs 1 to 5, the tools. The second page uses them to build the model, and the third to teach it to reason.</figcaption></figure>

| Rung | After it you can compute | Used on the page about |
|---|---|---|
| [1](#rung-1-the-weighted-sum-and-the-dot-product) | a score between two lists of numbers | every topic |
| [2](#rung-2-a-matrix-times-a-vector) | what a layer does to a vector | the V3 architecture, V4 |
| [3](#rung-3-softmax-and-sigmoid) | shares that add up to 1 | the V3 architecture, R1 |
| [4](#rung-4-the-logarithm-and-cross-entropy) | the loss of next-token prediction | training V3, R1 |
| [5](#rung-5-the-slope-and-one-training-step) | one step of training | training V3, R1 |
| [6](deepseek-the-maths-of-the-model.md#rung-6-attention-and-its-square-cost) | one attention output, and its cost | sparse attention |
| [7](deepseek-the-maths-of-the-model.md#rung-7-low-rank-and-the-bytes-for-each-token) | the 70,272 bytes of MLA | the V3 architecture, V4 |
| [8](deepseek-the-maths-of-the-model.md#rung-8-the-gate-that-picks-the-top-experts) | the gates of a mixture of experts | the V3 architecture |
| [9](deepseek-the-maths-of-the-model.md#rung-9-the-loss-of-multi-token-prediction) | the loss with a second prediction | the V3 architecture |
| [10](deepseek-the-maths-of-the-model.md#rung-10-rounding-to-8-and-4-bits) | the error that FP8 and FP4 leave | training V3, V4 |
| [11](deepseek-the-maths-of-the-model.md#rung-11-top-k-selection-in-sparse-attention) | the cost of sparse attention | sparse attention, V4 |
| [12](deepseek-the-maths-of-learning-to-reason.md#rung-12-the-policy-gradient) | why a reward can train a model | R1 |
| [13](deepseek-the-maths-of-learning-to-reason.md#rung-13-the-advantage) | the advantage of each answer | R1, the specialised models |
| [14](deepseek-the-maths-of-learning-to-reason.md#rung-14-the-ratio-the-clip-and-the-kl-term) | the GRPO objective | R1 |
| [15](deepseek-the-maths-of-learning-to-reason.md#rung-15-passk-and-majority-voting) | Pass@K and a majority vote | R1, the specialised models |

## Five signs you will see everywhere

**A small number below a letter is a label.** $$r_1$$, $$r_2$$ and $$r_3$$ are three numbers with one family name. $$r_i$$ means "one of them, number $$i$$". Two labels work the same way: $$s_{i,t}$$ is the score of expert $$i$$ for token $$t$$.

**The sign $$\sum$$ means "add them all".** The line below it says where the label starts, and the line above says where it stops:

$$
\sum_{i=1}^{3} r_i = r_1 + r_2 + r_3
$$

With $$r = (2, 1, 3)$$ the sum is 6. Nothing else hides in the sign.

**A vector is a list of numbers in a fixed order.** We write it in brackets: $$x = (3, 1, 2)$$. A model keeps one long vector for each token. In DeepSeek-V3 that vector has 7,168 numbers, and the papers call it the hidden state.

**A small number above a number is a power.** It says how often to multiply: $$3^2 = 3 \times 3 = 9$$. A minus sign above means "divide" in place of "multiply", so $$10^{-4}$$ is 1 divided by 10 four times, 0.0001. The **square root** goes the other way. $$\sqrt{9} = 3$$, because $$3 \times 3 = 9$$.

**A letter with brackets is a rule.** $$f(w)$$ means "put the number $$w$$ in, and the rule $$f$$ gives a number back". With the rule $$f(w) = w^2$$, $$f(3)$$ is 9.

The pages print rounded numbers, and the script behind them keeps all digits. So your own last digit can differ by one or two.

Greek letters are only names. Each one is said aloud at its first use: $$\eta$$ is eta, $$\theta$$ is theta, and so on.

## Rung 1: the weighted sum and the dot product

A school report gives three marks: 2, 1 and 3. The exam counts for half of the result, the homework for 0.2 and the project for 0.3. The final mark multiplies each mark by its weight and adds the products.

$$
0.5 \times 2 + 0.2 \times 1 + 0.3 \times 3 = 1.0 + 0.2 + 0.9 = 2.1
$$

That is a **weighted sum**. With the sum sign it is one short line:

$$
y = \sum_{j=1}^{n} w_j \, x_j
$$

Here $$x_j$$ is value number $$j$$, $$w_j$$ is its weight, $$n$$ is how many pairs there are, and $$y$$ is the result.

The **dot product** is the same sum with a different name. It takes two vectors of the same length, multiplies them place by place, and adds. We write it with a dot:

$$
q \cdot k = \sum_{j=1}^{n} q_j \, k_j
$$

> [!DEFINITION] Dot product
> One number made from two vectors of equal length: multiply the first numbers, the second numbers and so on, then add all the products. It is large and positive when the two vectors point the same way. It is zero when they are at a right angle, and negative when they point in opposite ways.

With $$q = (1, 2)$$ and $$k = (3, 1)$$:

$$
q \cdot k = 1 \times 3 + 2 \times 1 = 5
$$

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="The dot product of (1, 2) and (3, 1). The first numbers give 1 times 3 = 3, the second numbers give 2 times 1 = 2, and the sum is 5."><text class="sk-t sk-c2 sk-b" x="40" y="62" font-size="24" text-anchor="middle">q</text><text class="sk-t sk-c1 sk-b" x="40" y="172" font-size="24" text-anchor="middle">k</text><path class="sk-f2" d="M122 28L208 28Q220 28 220 40L220 70Q220 82 208 82L122 82Q110 82 110 70L110 40Q110 28 122 28Z"/><path class="sk-l2" d="M119.8 26.6 C141.1 28.8, 156.5 28.5, 206.3 26.6 M121.4 27.8 C151 28.8, 182.8 28.8, 207.9 27.2 M208 28 C215.1 26.6, 219.7 31.7, 220.5 41.7 M208.7 28.6 C218.4 27.5, 220.5 31.7, 220.7 42.2 M220 41.9 C220.6 51.1, 221.2 58.7, 219.6 72 M219.3 40.1 C219.1 48.5, 220.4 55.4, 220.4 70.9 M220 70 C218.6 77.7, 215.1 81.9, 206.7 84.2 M221.3 70.6 C218.9 76.7, 213.5 83, 205.7 79.7 M208.2 81.5 C177.6 83.4, 143.7 81.7, 124.2 83.3 M207 83 C187.6 81.6, 166 82, 123 81.8 M122 82 C115.6 83.8, 112 77.5, 108.3 68.6 M123.5 80.3 C114.5 84.1, 109 79.1, 112.3 71.2 M109.6 71.7 C112.1 58.3, 111.7 52, 110.4 41.3 M109.5 68.9 C109.4 58.1, 109.9 48.1, 110.3 40.6 M110 40 C110.7 33.7, 114.5 26.4, 123.3 26 M110.8 41.6 C111.5 31.3, 114.8 28.8, 123.6 29.7 M122 28 C122 28, 122 28, 122 28 M122 28 C122 28, 122 28, 122 28"/><text class="sk-t sk-b" x="165" y="61.8" font-size="20" text-anchor="middle">1</text><text class="sk-t sk-b" x="165" y="120" font-size="26" text-anchor="middle">×</text><path class="sk-f1" d="M122 138L208 138Q220 138 220 150L220 180Q220 192 208 192L122 192Q110 192 110 180L110 150Q110 138 122 138Z"/><path class="sk-l1" d="M122.9 139.9 C138.6 136.5, 158.1 137.5, 207.6 139.3 M121.8 137 C154.5 136.9, 185.4 138.5, 208.4 136.9 M208 138 C217.8 136.1, 220 140.7, 220.9 148.5 M207.8 138.4 C214.8 139.2, 218.8 142.7, 221.1 151.4 M220.3 148.1 C218.5 157.7, 219.8 164.8, 218 182 M220.3 150.3 C220.1 157, 219.4 162.2, 219 179.9 M220 180 C220.7 186, 214.6 194.1, 206.8 191.7 M221.1 178.5 C221.3 188.3, 215.7 192.1, 207.9 194 M206.6 192.4 C174.8 191.5, 140.3 193.3, 124.2 193.7 M208.6 193 C184.8 192.5, 159.5 192, 122 191.9 M122 192 C116.1 191.9, 112 185.9, 111.5 178.1 M120.3 190.4 C114.9 193.3, 109.9 188.9, 108.6 178.8 M108.6 178.5 C110 172, 110.8 161.8, 110.8 151.8 M110.2 179.5 C110 171.2, 109.3 163.3, 109.9 149.2 M110 150 C111.1 139.8, 115.6 137.1, 120.6 137.9 M111.2 150.9 C111.4 140.1, 113.1 136.4, 122 137.5 M122 138 C122 138, 122 138, 122 138 M122 138 C122 138, 122 138, 122 138"/><text class="sk-t sk-b" x="165" y="171.8" font-size="20" text-anchor="middle">3</text><path class="sk-l0" d="M164.7 198.7 C166.5 203.9, 164.1 213.7, 165.9 235.5 M165.2 198.4 C164.9 212.2, 165.8 228, 165.9 236.9"/><path class="sk-l0" d="M164.4 235.9 C163.1 234.4, 162.4 231.8, 157.5 225.6 M165.2 235.9 C163.3 233.3, 162 231, 158 225.1"/><path class="sk-l0" d="M165.6 235.5 C166.5 234.1, 168.3 231.9, 171.4 225 M165.3 236.4 C166.9 233.7, 168.6 231, 171.6 225"/><path class="sk-f0" d="M102 242L228 242Q240 242 240 254L240 284Q240 296 228 296L102 296Q90 296 90 284L90 254Q90 242 102 242Z"/><path class="sk-l0" d="M102.3 243.7 C125.2 242.9, 151.6 244.3, 228.5 240.6 M101.1 242.2 C134.6 242.5, 166.6 241.6, 228 242 M228 242 C235.4 242.5, 241.1 245.1, 238 252.8 M228.8 241.4 C235.5 240, 242 245.8, 237.9 252.3 M241.5 254.4 C238.3 264.5, 238.1 277.4, 240.3 285.9 M239.8 255 C240.5 261, 240.5 268, 240.2 284.4 M240 284 C239.9 292.4, 237.2 298, 227.3 294.4 M240.6 282.9 C240.6 293.7, 234.3 297.4, 226.5 295.3 M229.2 295.5 C193.8 297, 158.7 295.3, 104.2 295.3 M228.3 296.9 C200.2 295.8, 173 296.2, 102.6 296.4 M102 296 C93.9 296.9, 91.9 292.1, 91.2 284.4 M100.5 294.6 C91.6 294.1, 88.6 292.1, 89.2 283.5 M88.9 282.8 C91.3 271.8, 88.1 261.5, 87.9 253.4 M90.9 283.9 C89.2 275.5, 90.3 264.5, 90.4 254.5 M90 254 C88.4 246.1, 95.3 243.9, 103.3 240.7 M88.6 252 C90.8 244.4, 96.5 240.9, 100.7 242.4 M102 242 C102 242, 102 242, 102 242 M102 242 C102 242, 102 242, 102 242"/><text class="sk-t" x="165" y="275.8" font-size="20" text-anchor="middle">1 × 3 = 3</text><path class="sk-f2" d="M312 28L398 28Q410 28 410 40L410 70Q410 82 398 82L312 82Q300 82 300 70L300 40Q300 28 312 28Z"/><path class="sk-l2" d="M311.1 28.6 C329 26.3, 347.2 28.9, 399.9 29.2 M311.5 27.4 C335.6 29.1, 358.8 27.5, 398.5 27.8 M398 28 C408.1 28, 411.4 30.1, 408.4 40 M398 27.2 C406.9 27.7, 410.2 32.8, 408.3 37.6 M411.8 41 C410.6 47, 411.1 55.1, 408.7 71.9 M410.8 39 C409.4 51.5, 409.6 62.9, 411 69.4 M410 70 C411.9 76.7, 406.8 81.8, 397.4 82.3 M410.5 71.2 C407.9 76.3, 406.4 82.5, 398.7 80.6 M397.7 82.4 C372.3 81.1, 343.6 82.9, 314.1 81.8 M397.7 82.9 C376.1 82.6, 355.9 82.1, 311.6 82.6 M312 82 C304.4 81, 301.8 76.5, 300 69.9 M311.6 80.7 C302 84.4, 299.5 77.9, 300.7 72.2 M297.9 70 C299.3 61.5, 301.7 51.7, 298.3 39.9 M299.4 70.5 C299.7 62.3, 299.7 55.8, 299.9 39.2 M300 40 C298.8 32.6, 301.9 26.2, 310.6 28.6 M299 41.7 C300.7 34.3, 304.8 29.6, 314.2 26.2 M312 28 C312 28, 312 28, 312 28 M312 28 C312 28, 312 28, 312 28"/><text class="sk-t sk-b" x="355" y="61.8" font-size="20" text-anchor="middle">2</text><text class="sk-t sk-b" x="355" y="120" font-size="26" text-anchor="middle">×</text><path class="sk-f1" d="M312 138L398 138Q410 138 410 150L410 180Q410 192 398 192L312 192Q300 192 300 180L300 150Q300 138 312 138Z"/><path class="sk-l1" d="M309.8 137.4 C330.9 136.3, 344.4 140.1, 396.8 137.4 M311.9 138.8 C336.8 139.5, 363.6 139.5, 399 137.5 M398 138 C406.4 137.5, 411.7 143.5, 408.8 151.2 M397.1 137 C408.3 139.5, 408.5 143.8, 408.8 151.9 M412.1 151.6 C408.6 158, 409.8 161.2, 411.4 181.9 M409.6 149.1 C409.6 159.9, 410 169.8, 409.6 180.7 M410 180 C409.5 189.5, 406.3 194, 397.5 194.2 M410.3 179.1 C410.3 187.9, 403.5 191.6, 395.9 189.9 M396.1 193.2 C369.4 191.4, 340.3 192.4, 314.1 192.3 M397.1 192.9 C373.3 193.5, 349.4 192.1, 312.9 192.7 M312 192 C305 193.5, 301.8 189.2, 298.9 179.4 M312.8 190.8 C302.5 193.6, 300.5 187.7, 302.1 179.8 M301.3 181.2 C302.4 170.8, 301.6 165.8, 298.7 150.4 M300.1 178.9 C300.3 169.4, 299.1 159, 299.5 150.1 M300 150 C299.2 143.2, 302.9 137, 312.4 136.1 M299.4 151 C300.5 143.1, 303.1 137.2, 312.6 138.9 M312 138 C312 138, 312 138, 312 138 M312 138 C312 138, 312 138, 312 138"/><text class="sk-t sk-b" x="355" y="171.8" font-size="20" text-anchor="middle">1</text><path class="sk-l0" d="M355.9 196.3 C353.9 207.2, 354.3 211.1, 355.1 238.1 M355.3 198 C355.9 210.4, 354.5 222, 354.2 235.2"/><path class="sk-l0" d="M354.9 236.6 C354 234, 352.7 230.9, 348.8 225 M355.2 235.7 C352.8 232.2, 350.6 228.7, 348.2 224.5"/><path class="sk-l0" d="M354.4 236.2 C355.8 233.7, 357.1 231, 361.1 224.3 M355.4 236.2 C357.2 231.9, 359.6 228, 361.8 225.2"/><path class="sk-f0" d="M292 242L418 242Q430 242 430 254L430 284Q430 296 418 296L292 296Q280 296 280 284L280 254Q280 242 292 242Z"/><path class="sk-l0" d="M293.6 241.3 C317.5 239.8, 342.3 239.7, 417.7 243.2 M291.3 241.7 C341.4 240.3, 389.5 240, 418.6 242.6 M418 242 C424 243.8, 428.4 248, 430.3 255.5 M418.2 240.1 C423.9 240.3, 431.7 246.9, 430.6 252.8 M428.9 253.5 C429.1 264.8, 428.8 273.8, 429.3 285.8 M429.2 253.8 C430 263.9, 428.9 275.6, 430.8 283 M430 284 C428.7 291.4, 424.5 297.9, 418 296.9 M429.8 283.5 C429.7 293.3, 427.2 296.9, 419.6 296.2 M418.7 296.3 C390.8 297.2, 363.4 299.1, 294.1 293.9 M419 296.9 C390.6 297.1, 362.3 296.5, 291.2 295 M292 296 C282.7 294.1, 281.7 291, 278.5 285.7 M293 295.1 C284.2 294.5, 279.2 290.9, 277.6 284.5 M281.7 285.5 C278.5 274.9, 278.1 265.6, 280.2 252 M280.7 283.2 C279.5 273.6, 280.2 260.2, 280 253.1 M280 254 C280.9 245, 282.6 243.8, 290.6 243.4 M281.1 252.2 C279.9 247.5, 286.4 241.6, 291.3 243.9 M292 242 C292 242, 292 242, 292 242 M292 242 C292 242, 292 242, 292 242"/><text class="sk-t" x="355" y="275.8" font-size="20" text-anchor="middle">2 × 1 = 2</text><text class="sk-t sk-b" x="260" y="278" font-size="28" text-anchor="middle">+</text><path class="sk-l0 sk-thick" d="M434.3 267.1 C444.9 267, 453.1 268.1, 479 268.4 M433.6 267.9 C443.4 268.3, 451.7 269.6, 479.1 269.3"/><path class="sk-l0" d="M477.7 269.5 C475.6 270.8, 473.1 271.4, 466.1 276.4 M478 269.1 C475.4 270.2, 473.2 272, 466.6 275.7"/><path class="sk-l0" d="M477.2 269.1 C476.2 267.8, 473.6 266.2, 466.6 262.4 M478.1 268.8 C475 266.9, 472.4 265.3, 466.8 262.2"/><path class="sk-f3" d="M496 236L572 236Q584 236 584 248L584 290Q584 302 572 302L496 302Q484 302 484 290L484 248Q484 236 496 236Z"/><path class="sk-l3 sk-hatch" d="M486.9 239.1 C486.9 239.1, 486.9 239.1, 486.9 239.1 M486.9 239.1 C486.9 239.1, 486.9 239.1, 486.9 239.1 M488.8 252.6 C490.6 248.7, 496.3 240.2, 498.2 240 M487.4 252.3 C490.5 250, 493 247, 499 238.1 M485.2 266.5 C493.9 254.9, 503.7 248.4, 511.6 238.9 M486.7 267.8 C494.2 255.9, 504.1 245.9, 511.4 238.1 M488.8 281 C495.2 270.3, 502.4 264.4, 523.3 240.7 M487.2 280.1 C500.5 265.7, 512.9 251.2, 523.9 238.3 M487.4 293.1 C502.5 273.6, 522.7 254.8, 533.1 240.8 M487.6 293 C504.1 275.4, 520.7 255.1, 534.4 239 M494 301 C513.3 276.7, 531.8 257.1, 548.6 240.1 M493.6 300.1 C508.9 281.1, 523.9 264.1, 546 238.7 M505.5 298.5 C525 280.8, 540.7 262.1, 558 238.7 M506.8 300.1 C524 279.4, 540.2 259.3, 558.2 238.7 M518 300 C528.5 286.3, 543.3 268.9, 571.7 236.9 M517.1 300.3 C531 284.9, 543 268.6, 570.8 239.1 M531.3 298.1 C542.9 282.1, 559 268.5, 583.4 240 M530.8 299 C544.3 282.5, 557.1 268.1, 581.4 240.9 M541.6 299.4 C555.9 284.8, 565.9 271.9, 580.4 256.6 M540.4 300.4 C555.1 284.2, 566.5 271.3, 579.9 253.7 M552.2 298.8 C563 292.4, 567.4 282.5, 581.1 267.4 M554.6 300.5 C561.5 291.3, 567.3 282.6, 580.2 267.2 M563.9 300.2 C570.5 297.6, 570.8 292.7, 582.4 280.7 M565.3 299.7 C568.5 296.1, 571.7 292.6, 581 281 M577.5 299.3 C578.3 298, 579.5 296.4, 580.7 295.3 M577.9 299.4 C578.7 298.3, 579.1 297.3, 580.6 295.8"/><path class="sk-l3" d="M495.7 234 C511.9 234, 525.4 235.6, 573.9 237.1 M495 236.1 C518.2 236.9, 540.2 235.6, 572.7 235.2 M572 236 C578.3 235.3, 583.7 241.4, 581.9 246.6 M572.3 237.3 C580 237.8, 582.1 241, 581.8 248 M584.5 246 C585.2 262.7, 584 281.6, 584 291.7 M583.8 248.7 C583.2 260.1, 583 273.5, 584.6 290.7 M584 290 C584 298.1, 580.7 301.6, 572.7 303.5 M583.1 292.1 C585.4 297.3, 581.9 303.3, 574.4 303.8 M573.8 302.3 C547.4 302.4, 521.1 299.9, 498.1 302.3 M572.2 302.8 C541.5 300.6, 511.8 302.2, 497 301.7 M496 302 C489.4 303.6, 485.6 297.6, 485.4 289.2 M494 301.4 C490.3 301.6, 482.8 295.8, 483.6 288.8 M485.1 288.6 C482.7 276.5, 483.9 263.8, 486.1 248.5 M483.9 290.2 C484.2 276.8, 483.3 262.8, 484.1 247.1 M484 248 C482.5 241.8, 487.3 236.9, 494.6 238.1 M482.9 247 C483.2 240.6, 487 233.7, 497.5 236.6 M496 236 C496 236, 496 236, 496 236 M496 236 C496 236, 496 236, 496 236"/><text class="sk-t sk-b" x="534" y="277.8" font-size="26" text-anchor="middle">5</text><text class="sk-t sk-b" x="300" y="350" font-size="21" text-anchor="middle">multiply place by place, then add</text><text class="sk-t sk-cq" x="300" y="380" font-size="19.5" text-anchor="middle">one number says how much two lists agree</text></svg><figcaption>In short: a dot product multiplies two lists place by place and adds the products. (1, 2) and (3, 1) give 3 + 2 = 5.</figcaption></figure>

So the dot product is a score for "how much do these two agree". Draw $$q$$ as an arrow from the centre of a sheet: 1 step right, 2 steps up. The arrow $$(-2, 1)$$ stands at a right angle to it, and the score is $$1 \times (-2) + 2 \times 1 = 0$$. The arrow $$(-1, -2)$$ points the opposite way, and the score is $$-1 - 4 = -5$$.

Length counts too. Make $$k$$ twice as long, $$(6, 2)$$, and the score is twice as large, 10. So a high score can mean "same direction" or "long vector". Rung 6 comes back to that.

Some papers write the same thing as $$q^{\top} k$$. The small T means "laid on its side". It is a habit from matrix algebra, and the number is the same.

**In DeepSeek.** Almost every score in the series is a dot product. The router of [the V3 architecture](deepseek-2-the-v3-architecture.md) scores an expert with $$u_t^{\top} e_i$$: the token's 7,168 numbers against the expert's 7,168. Attention compares a query with a key. The indexer of [sparse attention](deepseek-5-sparse-attention-and-v3-2.md) does it with 128 numbers.

When a text says "multiply-adds", it counts the pairs inside these sums: one multiplication and one addition for each pair. A dot product of two vectors of 7,168 numbers is 7,168 multiply-adds. Hardware people count each multiply-add as 2 operations, called FLOPs.

## Rung 2: a matrix times a vector

One dot product gives one number. A layer needs many numbers at once, so it does many dot products with the same input. Write the weight vectors under each other and you have a **matrix**.

> [!DEFINITION] Matrix
> A grid of numbers with rows and columns. A matrix with 2 rows and 3 columns is "2 × 3" and holds 6 numbers. Multiplying it by a vector means: take the dot product of each row with the vector. The result has one number for each row.

In symbols, for a matrix $$W$$ with $$m$$ rows and a vector $$x$$ with $$n$$ numbers:

$$
y_i = \sum_{j=1}^{n} W_{i,j} \, x_j \qquad \text{for each row } i = 1, \ldots, m
$$

$$W_{i,j}$$ is the number in row $$i$$ and column $$j$$. $$y_i$$ is output number $$i$$. The short form is $$y = W x$$.

By hand, with 2 rows and 3 columns:

$$
\begin{pmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{pmatrix} \begin{pmatrix} 3 \\ 1 \\ 2 \end{pmatrix} = \begin{pmatrix} 1 \times 3 + 0 \times 1 + 2 \times 2 \\ 0 \times 3 + 1 \times 1 + 1 \times 2 \end{pmatrix} = \begin{pmatrix} 7 \\ 3 \end{pmatrix}
$$

Three numbers went in and two came out. A matrix with fewer rows than columns makes a vector shorter. One with more rows makes it longer. Rung 7 is built on this fact.

Count the cost too. The matrix holds $$m \times n$$ numbers, and one product uses each of them once. So a matrix costs $$m \times n$$ numbers of memory and $$m \times n$$ multiply-adds for each vector. The matrix above costs 6 of each.

The numbers in a model's matrices are its **weights**, also called parameters. When a model "has 671 billion parameters", most of them sit in matrices like this one. Training changes them; rung 5 shows how.

**In DeepSeek.** The matrix $$W^{DKV}$$ of V3 has 512 rows and 7,168 columns ([the V3 architecture](deepseek-2-the-v3-architecture.md)). It turns the hidden state of a token into 512 numbers, and it holds $$512 \times 7{,}168 = 3{,}670{,}016$$ weights.

[The page on V4](deepseek-6-v4-and-v4-1.md) has a small one you can check. V4 mixes its residual streams with a matrix whose entries are never negative and whose rows and columns each add up to 1:

$$
\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix} \begin{pmatrix} 4 \\ 2 \end{pmatrix} = \begin{pmatrix} 2.732 \\ 3.268 \end{pmatrix}
$$

The first row gives $$0.366 \times 4 + 0.634 \times 2 = 2.732$$. Add the two outputs: 6.000, the same as $$4 + 2$$. A matrix of that kind moves signal between the streams but cannot make it grow. That is the reason for the design called mHC. (In the real model the sums are 1 only very nearly, and each layer still adds its own output.)

## Rung 3: softmax and sigmoid

A model ends with one score for each possible next token. Scores can be any size and can be negative. To pick a token we need **shares**: numbers above zero that add up to 1, like slices of a pie. **Softmax** makes shares from scores.

It needs one new tool, the **exponential**. Take the fixed number $$e \approx 2.718$$ and raise it to the score: $$e^{x}$$. For whole numbers this is repeated multiplication: $$e^{2} = 2.718 \times 2.718 = 7.389$$. One step down divides by 2.718 once, so $$e^{0} = 2.718 / 2.718 = 1$$ and $$e^{-1} = 1 / 2.718 = 0.368$$. Between the whole numbers the values rise smoothly, and a calculator gives them: $$e^{0.5} = 1.649$$.

Two facts make the exponential useful here. It is always above zero, and each step of 1 in the score multiplies the result by 2.718.

| $$x$$ | $$-1$$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| $$e^{x}$$ | 0.368 | 1 | 2.718 | 7.389 | 20.086 |

One rule comes back many times: **adding in the exponent is multiplying outside**, $$e^{a+b} = e^{a} \times e^{b}$$. Check it: $$e^{3} = 20.086$$, and $$e^{2} \times e^{1} = 7.389 \times 2.718 = 20.086$$.

Softmax does two steps. It raises $$e$$ to each score. Then it divides each result by the sum of all of them:

$$
p_i = \frac{e^{z_i}}{\sum_{j=1}^{n} e^{z_j}}
$$

$$z_i$$ is the score of item $$i$$ (papers call the scores **logits**). $$n$$ is the number of items. $$p_i$$ is the share of item $$i$$. The bottom of the fraction is the same for every item, so the shares add up to 1.

> [!DEFINITION] Softmax
> A rule that turns any list of scores into shares that are all above zero and add up to 1. A higher score gets a larger share. Only the differences between the scores count.

By hand, for three scores $$z = (2, 1, 0)$$. The three exponentials are 7.389, 2.718 and 1, and their sum is 11.107.

$$
p = \left( \frac{7.389}{11.107},\ \frac{2.718}{11.107},\ \frac{1}{11.107} \right) = (0.665,\ 0.245,\ 0.090)
$$

Add them: 1.000. The score 2 is only twice the score 1, but its share is 2.7 times larger. Softmax looks at the difference, 1, and one step of 1 always means a factor of 2.718.

That is why only differences count. Add 10 to every score and each exponential grows by the same factor $$e^{10}$$, above and below the line. The factor cancels, and $$(12, 11, 10)$$ gives the same shares, 0.665, 0.245 and 0.090.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p10_softmax"></div><figcaption>Three bars are the shares that softmax gives to three scores. Raise the first score from 2 to 3 and its share grows from 0.665 to 0.844, while the other two shrink to 0.114 and 0.042. The three always add up to 1.</figcaption></figure>

**Temperature.** One knob changes how sharp the shares are. Divide every score by a number $$T$$ before the softmax:

$$
p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{n} e^{z_j / T}}
$$

$$T$$ is the **temperature**. With $$T = 1$$ nothing changes. With $$T = 2$$ the scores $$(2, 1, 0)$$ become $$(1, 0.5, 0)$$ and the shares flatten to $$(0.506, 0.307, 0.186)$$. With $$T = 0.5$$ they become $$(4, 2, 0)$$ and the shares sharpen to $$(0.867, 0.117, 0.016)$$. A high temperature makes the model try unusual tokens more often. R1-Zero sampled its training answers at $$T = 1$$.

**Sigmoid** is the same idea for one score that stands alone. It answers "how much, between 0 and 1?" with no other item to compete with:

$$
\mathrm{Sigmoid}(x) = \frac{1}{1 + e^{-x}}
$$

A score of 0 gives $$1 / (1 + 1) = 0.5$$. For a score of 2, $$e^{-2} = 1 / 7.389 = 0.135$$, and the result is $$1 / (1 + 0.135) = 0.881$$. A score of $$-2$$ gives $$1 / (1 + 7.389) = 0.119$$.

It is a softmax over two items, the score $$x$$ and a fixed score of 0. The share of the first is $$e^{x} / (e^{x} + 1)$$. Divide the top and the bottom by $$e^{x}$$, and that is $$1 / (1 + e^{-x})$$.

**In DeepSeek.** Softmax makes the final shares of the 129,280 tokens in V3's vocabulary, and the weights inside attention (rung 6). The router is where the two differ. DeepSeek-V2 gave its experts softmax scores, so they shared a total of 1. V3 uses sigmoid, so each expert gets its own score between 0 and 1 ([the V3 architecture](deepseek-2-the-v3-architecture.md)).

## Rung 4: the logarithm and cross-entropy

Training needs one number that says how wrong the model was. The model gave a share to every token. One token was the right one. A good loss is small when the right token had a large share and large when it had a small one.

The tool is the **natural logarithm**, written $$\ln$$. It is the exponential backwards. $$\ln y$$ answers the question "to which power must $$e$$ be raised to give $$y$$?".

| $$y$$ | 1 | 0.5 | 0.2 | 0.1 |
|---|---|---|---|---|
| $$\ln y$$ | 0 | $$-0.693$$ | $$-1.609$$ | $$-2.303$$ |

> [!DEFINITION] Natural logarithm
> $$\ln y$$ is the number $$x$$ for which $$e^{x} = y$$. It is 0 at $$y = 1$$, negative for shares below 1, and it falls without limit as $$y$$ goes to 0. In machine learning papers, $$\log$$ with no base almost always means $$\ln$$.

One rule again, the mirror of the rule in rung 3: **the log of a product is the sum of the logs**, $$\ln(a \times b) = \ln a + \ln b$$. Check it: $$\ln(0.5 \times 0.2) = \ln 0.1 = -2.303$$, and $$-0.693 - 1.609 = -2.302$$. The last digit differs only because the table is rounded. In the same way, the log of a quotient is a difference: $$\ln(a / b) = \ln a - \ln b$$.

Now the loss. Take the share that the model gave to the right token, take its logarithm, and turn the sign round:

$$
\mathcal{L} = -\ln p_{\text{right}}
$$

$$\mathcal{L}$$ is the loss for one position of the text. $$p_{\text{right}}$$ is the share of the token that really came next. This is the **cross-entropy** loss.

By hand, with the shares of rung 3, $$(0.665, 0.245, 0.090)$$. If token 1 was right, the loss is $$-\ln 0.665 = 0.408$$. If token 2 was right, it is 1.408. If token 3 was right, it is 2.408. A confident and right model pays little. A confident and wrong one pays a lot.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A curve of the loss against the share of the right token. It is high on the left and falls to zero at a share of 1. Three points are marked: a share of 0.090 costs 2.408, a share of 0.245 costs 1.408 and a share of 0.665 costs 0.408."><path class="sk-l0" d="M59.1 329.4 C165.6 331.7, 269.7 331.6, 583.3 329.4 M59.8 329.9 C242.7 332.6, 426.5 332.6, 584 329.7"/><path class="sk-l0" d="M584.3 330.7 C581.6 331.1, 580.2 332.8, 572.7 337.1 M583.9 329.7 C580 332.3, 575.6 335.4, 573 336.3"/><path class="sk-l0" d="M583.9 330.3 C582.2 328, 579.1 327.5, 573.2 323.1 M584.1 330.1 C579.6 327.1, 575.6 324.8, 573.2 323.6"/><path class="sk-l0" d="M58.9 329.7 C57 270.1, 58.3 208.1, 58.5 25.5 M60.4 329.7 C57.4 264, 57.8 198.9, 59.4 24.4"/><path class="sk-l0" d="M60.6 23.5 C61.6 26.5, 63.5 28.8, 66.4 35.3 M60.3 24.4 C61.9 27, 63.5 29.5, 66.6 35.2"/><path class="sk-l0" d="M60.1 24.6 C57.9 26.2, 57 28.9, 53.5 34.6 M59.7 24.1 C58.4 27.2, 56.6 29.7, 53.3 35.2"/><text class="sk-t sk-b" x="70" y="36" font-size="21" text-anchor="start">loss</text><text class="sk-t sk-b" x="320" y="386" font-size="21" text-anchor="middle">share of the right token</text><text class="sk-t" x="60" y="356" font-size="20" text-anchor="middle">0</text><text class="sk-t" x="560" y="356" font-size="20" text-anchor="middle">1</text><path class="sk-l1 sk-thick" d="M83.1 44.3 C86.2 53.2, 94.6 83.1, 100.2 97.6 C105.9 112.1, 111.2 121.6, 117.1 131.4 C123 141.1, 129.7 149, 135.7 156.2 C141.7 163.4, 147.4 168.9, 153 174.6 C158.6 180.2, 163.4 185.5, 169.1 190.3 C174.8 195.2, 181.2 199.4, 187.1 203.8 C193 208.1, 199 213, 204.7 216.7 C210.5 220.3, 215.7 222.6, 221.7 225.8 C227.6 229, 234.6 232.7, 240.4 235.8 C246.3 238.9, 250.9 241.8, 256.8 244.5 C262.7 247.3, 269.9 250, 275.9 252.3 C281.9 254.7, 287.4 256.5, 293.1 258.8 C298.8 261, 304.4 263.8, 310 265.9 C315.6 268, 321 269.5, 326.9 271.6 C332.8 273.6, 339.4 276.1, 345.3 278.2 C351.3 280.3, 356.8 282.3, 362.6 284.1 C368.3 285.8, 374.2 286.8, 379.9 288.6 C385.6 290.3, 390.8 292.9, 396.7 294.6 C402.6 296.3, 409.6 297.3, 415.4 298.8 C421.3 300.3, 426.2 302.2, 431.8 303.5 C437.5 304.7, 443 305.2, 449.1 306.6 C455.2 308, 462.2 310.4, 468.3 312 C474.4 313.5, 479.8 314.7, 485.6 315.7 C491.4 316.7, 497.6 316.8, 503.2 317.9 C508.8 319, 513.6 321, 519.3 322.3 C524.9 323.6, 530.8 324.6, 536.9 325.6 C543 326.7, 552.9 328, 555.9 328.6 M82.3 43.3 C85.4 52.4, 94 84.3, 99.6 98.7 C105.3 113.1, 110.2 120.4, 116.3 129.7 C122.4 139, 130.3 147.2, 136.3 154.7 C142.2 162.2, 146.6 169, 152.1 174.7 C157.7 180.5, 163.8 184.3, 169.7 189.4 C175.6 194.4, 181.7 200.7, 187.4 205.3 C193.1 209.8, 197.9 213, 203.8 216.7 C209.7 220.3, 216.6 224.1, 222.8 227.2 C229 230.3, 235.6 232.3, 241.2 235.4 C246.9 238.4, 251.1 242.5, 256.7 245.3 C262.4 248.1, 269.1 249.5, 275.3 252 C281.4 254.6, 287.9 258.3, 293.6 260.5 C299.3 262.8, 303.9 263.4, 309.5 265.6 C315 267.7, 320.7 271.2, 326.8 273.5 C333 275.7, 340.5 277.2, 346.3 279.1 C352.1 281, 356.2 283.2, 361.7 284.8 C367.1 286.4, 372.8 286.9, 378.8 288.7 C384.9 290.4, 391.9 293.7, 398 295.2 C404.2 296.7, 410.1 296.3, 416 297.6 C421.9 298.9, 428 301.1, 433.5 302.8 C439 304.6, 443 306.6, 448.9 308.1 C454.7 309.5, 462.8 310.5, 468.7 311.7 C474.6 312.9, 478.8 314.4, 484.3 315.3 C489.9 316.3, 496.1 316.5, 502 317.7 C507.9 318.8, 513.8 320.9, 519.8 322.1 C525.7 323.4, 532 323.9, 537.7 325.2 C543.5 326.5, 551.7 329.1, 554.5 329.9"/><circle class="sk-fbad" cx="105" cy="108.464" r="8"/><path class="sk-lbad" d="M102.9 101.8 C104.2 101.6, 106.9 101, 108.4 101.6 C109.9 102.3, 111.8 104.3, 112.2 105.9 C112.6 107.5, 111.4 109.9, 111 111.3 C110.5 112.7, 110.5 113.5, 109.3 114.4 C108.1 115.2, 105.5 116.3, 103.9 116.3 C102.2 116.2, 100.7 115.6, 99.5 114.2 C98.3 112.7, 96.9 109.4, 96.9 107.6 C97 105.8, 98.8 104.5, 100 103.5 C101.1 102.5, 103.1 102.1, 104 101.6 C104.9 101.1, 105.3 100.6, 105.3 100.5 M107 102.6 C108 102.9, 109.4 103.1, 110.4 104.7 C111.4 106.2, 112.9 110.3, 113 111.8 C113.1 113.3, 111.9 112.9, 110.7 113.6 C109.5 114.3, 107.8 115.8, 105.7 116.1 C103.7 116.3, 99.6 116.2, 98.5 115.2 C97.4 114.2, 99 111.8, 98.9 110 C98.8 108.2, 97.3 106.3, 97.9 104.6 C98.4 102.9, 100.6 100.4, 102.2 99.8 C103.9 99.2, 106.7 100.9, 107.7 101.1 C108.7 101.3, 108.3 100.6, 108.2 100.9"/><text class="sk-t sk-cbad sk-b" x="131" y="114.464" font-size="20" text-anchor="start">0.090 costs 2.408</text><circle class="sk-f2" cx="182.5" cy="200.464" r="8"/><path class="sk-l2" d="M179.2 192.3 C180.6 191.6, 183 193.3, 184.6 194 C186.2 194.7, 188 195.4, 189 196.7 C190 198, 190.8 199.9, 190.5 201.5 C190.3 203.2, 189 205.7, 187.7 206.7 C186.5 207.7, 185 207.6, 183.3 207.5 C181.6 207.4, 179.2 206.9, 177.7 206 C176.2 205.1, 174.9 203.6, 174.4 202 C173.9 200.4, 173.8 197.8, 174.7 196.4 C175.6 195.1, 178.7 194.7, 179.8 194 C181 193.2, 181.6 192.1, 181.6 192.1 M185.5 191.5 C187.2 191.9, 188.7 194.5, 189.3 195.8 C190 197.2, 189.4 197.7, 189.4 199.5 C189.5 201.2, 190.6 205.2, 189.6 206.5 C188.6 207.8, 185.6 207, 183.5 207 C181.5 207.1, 178.4 207.6, 177.3 206.8 C176.1 206.1, 176.8 204.2, 176.6 202.5 C176.5 200.9, 175.7 198.6, 176.2 196.9 C176.8 195.2, 178.6 193.2, 180 192.4 C181.5 191.7, 184.1 192.6, 185.1 192.5 C186 192.4, 185.9 191.9, 185.8 192"/><text class="sk-t sk-c2 sk-b" x="206.5" y="204.464" font-size="20" text-anchor="start">0.245 costs 1.408</text><circle class="sk-f3" cx="392.5" cy="292.464" r="8"/><path class="sk-l3" d="M396 284.3 C397.5 284.7, 399.2 287.4, 399.9 289 C400.6 290.5, 400.8 291.7, 400.3 293.4 C399.9 295.2, 398.5 298.2, 397 299.4 C395.5 300.5, 392.9 300.5, 391.3 300.4 C389.7 300.3, 388.3 299.9, 387.4 298.7 C386.5 297.5, 386.4 295, 386 293.2 C385.6 291.4, 384.4 289.3, 385.1 288 C385.7 286.8, 388 286.2, 389.8 285.7 C391.6 285.1, 394.5 284.4, 395.7 284.7 C396.9 285, 397.2 287.3, 397.1 287.6 M393.1 283.9 C394.5 283.9, 396 286.1, 397.4 287.1 C398.7 288.2, 401.4 288.9, 401.5 290.4 C401.5 291.8, 398.8 294.1, 397.5 295.9 C396.3 297.7, 395.3 300.7, 393.8 301.1 C392.3 301.5, 389.7 299.3, 388.6 298.3 C387.5 297.3, 387.8 296.5, 387.1 295 C386.3 293.5, 384 290.9, 384 289.3 C384 287.7, 385.9 286.2, 387.1 285.3 C388.4 284.5, 390.6 284.4, 391.5 284.1 C392.5 283.8, 392.6 282.9, 392.6 283.4"/><text class="sk-t sk-c3 sk-b" x="376.5" y="320.464" font-size="20" text-anchor="end">0.665 costs 0.408</text><text class="sk-t sk-cq" x="552" y="312" font-size="19.5" text-anchor="end">no cost</text></svg><figcaption>In short: the loss is minus the logarithm of the share of the right token. A share of 0.665 costs 0.408, a share of 0.090 costs 2.408, and a share of 1 costs nothing.</figcaption></figure>

A text has many positions, so the loss of a text is the average over its $$T$$ positions. Here $$T$$ is a count, not a temperature.

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \ln p_t(\text{right token at } t)
$$

Take three positions where the right token had shares 0.665, 0.5 and 0.1. The three losses are 0.408, 0.693 and 2.303. Their mean is 1.135.

The product rule explains why a sum is the right thing. The chance that the model writes the whole text is the product of the three shares, $$0.665 \times 0.5 \times 0.1 = 0.03325$$. Its logarithm is the sum of the three logarithms, $$-3.404$$. So for a text of a given length, a lower loss means a higher chance for the whole real text. The chance itself is still small for a long text, because it is a product of many shares.

A loss is easier to feel after one more step. Raise $$e$$ to it: $$e^{1.135} = 3.11$$. The model was as unsure as someone who must choose among about 3 equally likely tokens at each position. The reason: with $$N$$ equal choices each share is $$1 / N$$, the loss is $$\ln N$$, and $$e^{\ln N}$$ gives $$N$$ back. This number is called the perplexity.

> [!DEFINITION] Cross-entropy loss
> For one position: minus the natural logarithm of the share that the model gave to the token that really came next. For a text: the average of that over all positions. It is 0 only if the model gave the right token a share of 1 every time.

**In DeepSeek.** This is the loss of pre-training on [the page on training V3](deepseek-3-training-v3.md), over 14.8 trillion tokens. A model that knows nothing spreads its shares evenly over V3's 129,280 tokens, and its loss is $$-\ln(1 / 129{,}280) = \ln 129{,}280 = 11.77$$. Training pushes that number down. The same loss, used on a second prediction, is rung 9. The same logarithm of a share is what the reward multiplies in rung 12.

## Rung 5: the slope and one training step

The loss is a number that depends on the weights. Training asks one question about each weight: if this weight grows a little, does the loss go up or down, and how fast? The answer is the **slope**.

Measure it the direct way. Take $$f(w) = (w - 3)^2$$, a bowl with its lowest point at $$w = 3$$. At $$w = 5$$ the value is 4. Move a little, to $$w = 5.01$$, and the value is 4.0401. The slope is the change in the value divided by the change in $$w$$:

$$
\text{slope} \approx \frac{f(5.01) - f(5)}{0.01} = \frac{4.0401 - 4}{0.01} = 4.01
$$

Make the small move smaller and the result goes to exactly 4. Calculus gives rules that skip the measuring. We need four of them, and each can be checked the direct way.

| Function | Rule for its slope | Check with a small move |
|---|---|---|
| $$x^2$$ | $$2x$$ | at $$x = 3$$: rule 6, measured 6.001 |
| $$e^{x}$$ | $$e^{x}$$ | at $$x = 1$$: rule 2.718, measured 2.720 |
| $$\ln x$$ | $$1 / x$$ | at $$x = 2$$: rule 0.5, measured 0.500 |
| a function inside a function | multiply the two slopes (the chain rule) | $$\ln(x^2)$$ at $$x = 3$$: $$\tfrac{1}{9} \times 6 = 0.667$$, measured 0.667 |

The last row needs a word. In $$\ln(x^2)$$ the square is inside and the logarithm is outside. At $$x = 3$$ the inside is 9, and its slope is $$2 \times 3 = 6$$. The outside, $$\ln$$ at 9, has the slope $$1 / 9$$. The chain rule multiplies the two.

Three smaller rules follow from the counting itself. A fixed number never changes, so its slope is 0. A fixed factor stays in front: the slope of $$5x^2$$ is $$5 \times 2x$$. And the slope of a sum is the sum of the slopes.

Now the bowl needs no measuring. In $$(w - 3)^2$$ the inside is $$w - 3$$, with the slope 1. The outside is a square, with the slope $$2 \times (w - 3)$$. So the slope is $$2(w - 3)$$, and at $$w = 5$$ it is 4.

> [!DEFINITION] Slope, derivative and gradient
> The **slope** (or derivative) of a function at a point compares two very small changes. It is the change of the output divided by the change of the input. Papers write it $$\partial f / \partial w$$. A function of many weights has one slope for each weight. The list of all of them is the **gradient**, written $$\nabla_\theta f$$, where $$\theta$$ (theta) stands for all the weights.

The training step is now one line. Move each weight a little against its slope:

$$
w \leftarrow w - \eta \, \frac{\partial \mathcal{L}}{\partial w}
$$

$$w$$ is one weight. $$\partial \mathcal{L} / \partial w$$ is the slope of the loss for that weight. $$\eta$$ (eta) is the **learning rate**, a small positive number that sets the size of the step. The arrow means "replace the old value with this".

By hand on the bowl, with $$\eta = 0.1$$. At $$w = 5$$ the slope is 4, so the new weight is $$5 - 0.1 \times 4 = 4.6$$. The value fell from 4 to $$1.6^2 = 2.56$$. A second step gives 4.28 and a value of 1.6384. Each step walks down the bowl. This walk is called gradient descent.

### The slope of the loss

A language model changes its scores $$z$$, not its shares. So we need the slope of $$-\ln p_{\text{right}}$$ for each score. It has a very short form:

$$
\frac{\partial \mathcal{L}}{\partial z_j} = p_j - y_j
$$

$$p_j$$ is the share of token $$j$$. $$y_j$$ is 1 for the right token and 0 for all the others.

Here is where it comes from, with the rules above. Write $$S$$ for the bottom of the softmax fraction, the sum of all the exponentials. The share of the right token is $$e^{z_{\text{right}}} / S$$. The log of a quotient is a difference, and $$\ln$$ of $$e$$ to a power gives the power back:

$$
\ln p_{\text{right}} = z_{\text{right}} - \ln S
$$

Take the slope of each piece for score $$j$$. The first piece is the score of the right token itself. Its slope is 1 if $$j$$ is the right token and 0 if not: that is $$y_j$$.

The second piece uses the chain rule. The outside, $$\ln S$$, has the slope $$1 / S$$. The inside, $$S$$, changes with $$z_j$$ only through the term $$e^{z_j}$$, whose slope is $$e^{z_j}$$ again. Their product is $$e^{z_j} / S$$, and that is the share $$p_j$$.

So the slope of $$\ln p_{\text{right}}$$ is $$y_j - p_j$$. The loss has a minus sign in front, which gives $$p_j - y_j$$.

By hand, with scores $$(2, 1, 0)$$, shares $$(0.665, 0.245, 0.090)$$ and token 1 right. The three slopes are $$0.665 - 1 = -0.335$$, then 0.245 and 0.090. Our script measures the same three numbers with small moves. One step with $$\eta = 1$$ takes each slope away from its score: $$2 + 0.335$$, $$1 - 0.245$$ and $$0 - 0.090$$. The new scores are $$(2.335, 0.755, -0.090)$$. The share of the right token rises from 0.665 to 0.772, and the loss falls from 0.408 to 0.258.

So the rule reads: push the right token's score up by what is missing, and push each wrong score down by its own share. The scores come from the weights through matrices, and the chain rule carries these slopes back to every weight. That carrying is called backpropagation.

**In DeepSeek.** Pre-training of V3 took about 243,000 such steps, by the count on [the page on training V3](deepseek-3-training-v3.md). The learning rate was not fixed. For 4.3 trillion tokens it fell from $$\eta_{\max} = 2.2 \times 10^{-4}$$ to $$\eta_{\min} = 2.2 \times 10^{-5}$$ along a cosine curve:

$$
\eta(t) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T_{d}}\right)
$$

$$t$$ counts the tokens since the fall started, and $$T_d$$ is its length, 4.3 trillion tokens. Here $$\pi$$ (pi) is the circle number, 3.1416. The cosine (cos) is a smooth curve that starts at 1, passes 0 in the middle and ends at $$-1$$. So the last bracket goes from 2 to 1 to 0.

At the start, $$\eta = \eta_{\max}$$. In the middle it is $$2.2 \times 10^{-5} + 0.5 \times 1.98 \times 10^{-4} = 1.21 \times 10^{-4}$$. At the end it is $$\eta_{\min}$$. The report names the curve but does not print the formula; this is its usual form.

A number like $$2.2 \times 10^{-4}$$ is 0.00022. Steps are tiny, and there are very many of them.

V3 did not use the plain rule above. It used a common refinement called AdamW. AdamW keeps a running average of each weight's slope and divides it by the usual size of that slope. So weights with small and large slopes move at a similar speed. It also pulls each weight a little toward 0. The core is the same: step against the slope, with $$\eta$$ for the size.

## What you have now

> [!TAKEAWAYS]
> - A **weighted sum** multiplies values by weights and adds. A **dot product** is the same sum for two vectors: $$(1, 2) \cdot (3, 1) = 5$$.
> - A **matrix** times a vector is one dot product for each row. A matrix of $$m$$ rows and $$n$$ columns costs $$m \times n$$ numbers and $$m \times n$$ multiply-adds.
> - **Softmax** turns scores into shares that add up to 1. Scores $$(2, 1, 0)$$ give $$(0.665, 0.245, 0.090)$$, and only differences count.
> - **Sigmoid** gives one score its own value between 0 and 1.
> - The **logarithm** undoes the exponential, and the log of a product is a sum of logs.
> - The **cross-entropy loss** is $$-\ln$$ of the share of the right token: 0.408 for a share of 0.665.
> - The **slope** of that loss for each score is $$p_j - y_j$$, and one training step moves each weight against its slope.

**Next:** [the maths of the model](deepseek-the-maths-of-the-model.md) uses these five rungs for attention, low rank, the expert gate, rounding and sparse attention.

## References

1. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. Equation 3, the GRPO objective.
2. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. The sizes of V3 and its learning rate schedule.
3. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The AIME figures and the sampling temperature.


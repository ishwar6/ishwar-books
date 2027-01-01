---
title: "The Maths of DeepSeek, From Zero"
description: "The first tools behind every DeepSeek equation, built from school arithmetic: the weighted sum, the dot product, the matrix, softmax and the sigmoid."
date: 2027-01-01
tags: [deepseek, maths, attention, mixture-of-experts, grpo, reinforcement-learning, llm]
series: "DeepSeek, From the Ground Up"
series_part: 10
motif: grid
accent: "#e0a84f"
---

DeepSeek-R1-Zero went from 15.6% to 77.9% on AIME 2024, a hard maths competition for school students. One kind of training rule did that, called GRPO. [The page on R1](deepseek-4-r1-and-reasoning-by-rl.md) tells the story. Here is GRPO as the DeepSeekMath paper first wrote it:

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

It looks heavy. But every step in it is a small one: add, subtract, multiply, divide, or pick the smaller or larger of two numbers. Only three tools go beyond that: the square root, the exponential and the logarithm. The six maths pages build them from school arithmetic. At rung 14 you compute this whole line with a pencil for a group of four answers. The result is 0.123.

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

The pages before this one, up to [the late-2026 releases](deepseek-late-2026-releases.md), tell what DeepSeek built. These last six pages hold the maths under it.

The ladder has 15 rungs on six pages. This page holds rungs 1 to 3. Read the six pages in order once. After that, come in from any page of the series, because every rung has its own heading. Each rung also says where its idea came from and why DeepSeek needs it.

{{SK:d10_map|The path of the six maths pages. You are on the first: rungs 1 to 3, scores and shares. Then come one training step, the model, saving work, learning from a reward, and the GRPO objective.}}

| Rung | After it you can compute | Used on the page about |
|---|---|---|
| [1](#rung-1-the-weighted-sum-and-the-dot-product) | a score between two lists of numbers | every topic |
| [2](#rung-2-a-matrix-times-a-vector) | what a layer does to a vector | the V3 architecture, V4 |
| [3](#rung-3-softmax-and-sigmoid) | shares that add up to 1 | the V3 architecture, R1 |
| [4](#rung-4-the-logarithm-and-cross-entropy) | the loss of next-token prediction | training V3, R1 |
| [5](#rung-5-the-slope-and-one-training-step) | one step of training | training V3, R1 |
| [6](#rung-6-attention-and-its-square-cost) | one attention output, and its cost | sparse attention |
| [7](#rung-7-low-rank-and-the-bytes-for-each-token) | the 70,272 bytes of MLA | the V3 architecture, V4 |
| [8](#rung-8-the-gate-that-picks-the-top-experts) | the gates of a mixture of experts | the V3 architecture |
| [9](#rung-9-the-loss-of-multi-token-prediction) | the loss with a second prediction | the V3 architecture |
| [10](#rung-10-rounding-to-8-and-4-bits) | the error that FP8 and FP4 leave | training V3, V4 |
| [11](#rung-11-top-k-selection-in-sparse-attention) | the cost of sparse attention | sparse attention, V4 |
| [12](#rung-12-the-policy-gradient) | why a reward can train a model | R1 |
| [13](#rung-13-the-advantage) | the advantage of each answer | R1, the specialised models |
| [14](#rung-14-the-ratio-the-clip-and-the-kl-term) | the GRPO objective | R1 |
| [15](#rung-15-passk-and-majority-voting) | Pass@K and a majority vote | R1, the specialised models |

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

{{SK:d10_dot|In short: a dot product multiplies two lists place by place and adds the products. (1, 2) and (3, 1) give 3 + 2 = 5.}}

So the dot product is a score for "how much do these two agree". Draw $$q$$ as an arrow from the centre of a sheet: 1 step right, 2 steps up. The arrow $$(-2, 1)$$ stands at a right angle to it, and the score is $$1 \times (-2) + 2 \times 1 = 0$$. The arrow $$(-1, -2)$$ points the opposite way, and the score is $$-1 - 4 = -5$$.

Why does a right angle give exactly 0? Pythagoras answers that. Write $$|q|$$ for the length of an arrow. By Pythagoras its square is the sum of the squares of its numbers, so $$|q|^2 = 1^2 + 2^2 = 5$$. That is also $$q \cdot q$$.

Now join the two tips. The arrow from the tip of $$k$$ to the tip of $$q$$ is $$q - k$$, taken place by place. The school rule $$(a - b)^2 = a^2 + b^2 - 2ab$$ holds at each place. Add all the places:

$$
|q - k|^2 = |q|^2 + |k|^2 - 2\,(q \cdot k)
$$

The three arrows form a triangle. For a right angle at the centre, Pythagoras says $$|q - k|^2 = |q|^2 + |k|^2$$. So the last term must be 0. A smaller angle brings the tips closer together, so $$q \cdot k$$ is above 0. A wider angle pushes them apart, and it is below 0.

Check it with $$q = (1, 2)$$ and $$k = (3, 1)$$. The arrow $$q - k$$ is $$(-2, 1)$$, with the squared length 5. The right side is $$5 + 10 - 2 \times 5 = 5$$.

Length counts too. Make $$k$$ twice as long, $$(6, 2)$$, and the score is twice as large, 10. So a high score can mean "same direction" or "long vector". Rung 6 comes back to that.

There is a second way to see the same number. Hold a lamp above the line of $$q$$, and look at the shadow that $$k$$ throws on that line. Split $$k$$ into two arrows: the shadow, which runs along $$q$$, and a rest at a right angle to $$q$$. The rest adds 0. For two arrows on one line, the dot product is the product of their lengths. So

$$
q \cdot k = |q| \times (\text{length of the shadow of } k \text{ on } q)
$$

The shadow counts as negative when it falls on the far side of the centre. Three numbers make an arrow in space, and the rule is the same.

Take $$q = (1, 2, 2)$$ and $$k = (2, 2, 1)$$. The dot product is $$2 + 4 + 2 = 8$$. The length of $$q$$ is $$\sqrt{1 + 4 + 4} = 3$$, so the shadow is $$8 / 3 = 2.667$$ long.

{{SCENE:ds_p10_shadow|Two arrows in space, q = (1, 2, 2) and k. The dot product is the length of q, 3, times the shadow of k on the line of q. For k = (2, 2, 1) the shadow is 2.667 and the score is 8. At a right angle the shadow is a point and the score is 0. For the opposite arrow it is -9.}}

Some papers write the same thing as $$q^{\top} k$$. The small T means "laid on its side". It is a habit from matrix algebra, and the number is the same.

**Where it comes from.** The dot product came into textbooks with the vector algebra that J. Willard Gibbs taught at Yale in the 1880s ([the book made from his classes](https://en.wikipedia.org/wiki/Vector_Analysis)). The two rules above are school geometry, and the steps are ours.

**Why DeepSeek needs it.** A model must compare things all the time: a question with a note, a token with an expert. The dot product does that with one multiplication and one addition for each pair of numbers. So almost every score in the series is one.

The router of [the V3 architecture](deepseek-2-the-v3-architecture.md) scores an expert with $$u_t^{\top} e_i$$: the token's 7,168 numbers against the expert's 7,168. Attention compares a query with a key. The indexer of [sparse attention](deepseek-5-sparse-attention-and-v3-2.md) does it with 128 numbers.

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

**Why DeepSeek needs it.** Nearly all the weights and nearly all the work of a model sit in products of this kind. So every saving in this series makes a matrix smaller or uses it less often. The matrix $$W^{DKV}$$ of V3 has 512 rows and 7,168 columns ([the V3 architecture](deepseek-2-the-v3-architecture.md)). It turns the hidden state of a token into 512 numbers, and it holds $$512 \times 7{,}168 = 3{,}670{,}016$$ weights.

[The page on V4](deepseek-6-v4-and-v4-1.md) has a small one you can check. V4 mixes its residual streams with a matrix whose entries are never negative and whose rows and columns each add up to 1:

$$
\begin{pmatrix} 0.366 & 0.634 \\ 0.634 & 0.366 \end{pmatrix} \begin{pmatrix} 4 \\ 2 \end{pmatrix} = \begin{pmatrix} 2.732 \\ 3.268 \end{pmatrix}
$$

The first row gives $$0.366 \times 4 + 0.634 \times 2 = 2.732$$. Add the two outputs: 6.000, the same as $$4 + 2$$. A matrix of that kind moves signal between the streams but cannot make it grow. That is the reason for the design called mHC. (In the real model the sums are 1 only very nearly, and each layer still adds its own output.)

Why must the total stay the same? Add up all the outputs, and collect the terms that belong to one input $$x_j$$. The order of adding does not change a sum:

$$
\sum_{i} y_i = \sum_{i} \sum_{j} W_{i,j}\, x_j = \sum_{j} \Big( \sum_{i} W_{i,j} \Big) x_j = \sum_{j} x_j
$$

The bracket is the sum of column $$j$$, and that is 1. So each input is shared out among the outputs, and nothing is lost or made. The rows do the second half of the work. A row holds no negative number and adds up to 1, so each output is a weighted mean of the inputs. A mean never lies above the largest input or below the smallest one.

**Where it comes from.** Sylvester gave the matrix its name in 1850, and Cayley wrote down its algebra in 1858 ([a short history](https://mathshistory.st-andrews.ac.uk/HistTopics/Matrices_and_determinants/)). The rule for the mixing matrix is equation 6 of [the mHC paper](https://arxiv.org/abs/2512.24880), where it is called "doubly stochastic". The proof in one line above is ours.

## Rung 3: softmax and sigmoid

A model ends with one score for each possible next token. Scores can be any size and can be negative. To pick a token we need **shares**: numbers above zero that add up to 1, like slices of a pie. **Softmax** makes shares from scores.

It needs one new tool, the **exponential**. Take the fixed number $$e \approx 2.718$$ and raise it to the score: $$e^{x}$$. For whole numbers this is repeated multiplication: $$e^{2} = 2.718 \times 2.718 = 7.389$$. One step down divides by 2.718 once, so $$e^{0} = 2.718 / 2.718 = 1$$ and $$e^{-1} = 1 / 2.718 = 0.368$$. Between the whole numbers the values rise smoothly, and a calculator gives them: $$e^{0.5} = 1.649$$.

Two facts make the exponential useful here. It is always above zero, and each step of 1 in the score multiplies the result by 2.718.

| $$x$$ | $$-1$$ | 0 | 1 | 2 | 3 |
|---|---|---|---|---|---|
| $$e^{x}$$ | 0.368 | 1 | 2.718 | 7.389 | 20.086 |

One rule comes back many times: **adding in the exponent is multiplying outside**, $$e^{a+b} = e^{a} \times e^{b}$$. The reason is counting: $$a$$ factors of 2.718 followed by $$b$$ more are $$a + b$$ factors. Check it: $$e^{3} = 20.086$$, and $$e^{2} \times e^{1}$$ is the same number.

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

Add them: 1.000. The score 2 is only twice the score 1, but its share is 2.7 times larger. Softmax looks at the difference, 1, and a gap of 1 between two scores always means a factor of 2.718 between their shares.

That is why only differences count. Add the same number $$c$$ to every score. By the rule for exponents, each exponential grows by the same factor $$e^{c}$$, above and below the line, and the factor cancels:

$$
\frac{e^{z_i + c}}{\sum_{j} e^{z_j + c}} = \frac{e^{c}\, e^{z_i}}{e^{c} \sum_{j} e^{z_j}} = \frac{e^{z_i}}{\sum_{j} e^{z_j}} = p_i
$$

So $$(12, 11, 10)$$ gives the same shares, 0.665, 0.245 and 0.090. The quotient of two shares shows it too. The bottom cancels, and $$p_i / p_k = e^{z_i} / e^{z_k} = e^{z_i - z_k}$$.

Programs use this rule every time. The number $$e^{1002}$$ is too large for a computer to hold, so the scores $$(1002, 1001, 1000)$$ would break the plain formula. So the program first takes the largest score, $$m$$, away from all of them:

$$
p_i = \frac{e^{z_i - m}}{\sum_{j} e^{z_j - m}}, \qquad m = \max_j z_j
$$

That leaves $$(0, -1, -2)$$, and the shares are 0.665, 0.245 and 0.090 once more. No exponential is now above 1.

**Why the exponential, and not something easier?** Softmax is a choice, not a law. The easy way divides each score by the sum of the scores. That breaks at once: scores can be negative, and the sum of $$(1, 0, -1)$$ is 0. The exponential makes every score positive first.

It is also the natural choice if only differences should count. Then a gap of 1 between two scores must always mean the same factor between their two shares, whatever the scores are. Raising a fixed number to the score does exactly that. The base could be 2 or 10. The base $$e$$ has the simplest slope, as rung 5 shows.

{{SK:d10_exp|In short: each step of 1 in the score multiplies the result by 2.718. The bars for the scores -1, 0, 1 and 2 are 0.368, 1, 2.718 and 7.389 high, and none is negative.}}

{{SCENE:ds_p10_softmax|Three bars are the shares that softmax gives to three scores. Raise the first score from 2 to 3 and its share grows from 0.665 to 0.844, while the other two shrink to 0.114 and 0.042. The three always add up to 1.}}

**Temperature.** One knob changes how sharp the shares are. Divide every score by a number $$T$$ before the softmax:

$$
p_i = \frac{e^{z_i / T}}{\sum_{j=1}^{n} e^{z_j / T}}
$$

$$T$$ is the **temperature**. With $$T = 1$$ nothing changes. With $$T = 2$$ the scores $$(2, 1, 0)$$ become $$(1, 0.5, 0)$$ and the shares flatten to $$(0.506, 0.307, 0.186)$$. With $$T = 0.5$$ they become $$(4, 2, 0)$$ and the shares sharpen to $$(0.867, 0.117, 0.016)$$.

The reason: dividing all scores by $$T$$ divides every gap by $$T$$, and only the gaps count. So a high temperature makes the model try unusual tokens more often. R1-Zero sampled its training answers at $$T = 1$$.

**Sigmoid** is the same idea for one score that stands alone. It answers "how much, between 0 and 1?" with no other item to compete with:

$$
\mathrm{Sigmoid}(x) = \frac{1}{1 + e^{-x}}
$$

A score of 0 gives $$1 / (1 + 1) = 0.5$$. For a score of 2, $$e^{-2} = 1 / 7.389 = 0.135$$, and the result is $$1 / (1 + 0.135) = 0.881$$. A score of $$-2$$ gives $$1 / (1 + 7.389) = 0.119$$.

It is a softmax over two items, the score $$x$$ and a fixed score of 0. The share of the first is $$e^{x} / (e^{x} + 1)$$. Divide the top and the bottom by $$e^{x}$$, and that is $$1 / (1 + e^{-x})$$.

**Where it comes from.** Physicists have used this formula since Boltzmann in 1868, for the chance of each state of a gas ([history](https://en.wikipedia.org/wiki/Softmax_function)). John Bridle brought it to neural networks and called it softmax, in [a paper of 1989](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). The sigmoid is older still: Verhulst used the curve from 1838 to describe [how a population grows](https://en.wikipedia.org/wiki/Logistic_function).

**Why DeepSeek needs it.** Without shares there is no next token to pick and no loss to train on. Softmax makes the final shares of the 129,280 tokens in V3's vocabulary, and the weights inside attention (rung 6).

The router is where the two rules differ. DeepSeek-V2 gave its experts softmax scores (equation 22 of [its report](https://arxiv.org/abs/2405.04434)), so all experts shared a total of 1. V3 uses sigmoid (equation 15 of [its report](https://arxiv.org/abs/2412.19437)). So each expert gets its own score between 0 and 1, and a second good expert does not lower the first ([the V3 architecture](deepseek-2-the-v3-architecture.md)).

## What you have now

> [!TAKEAWAYS]
> - A **weighted sum** multiplies values by weights and adds. A **dot product** is the same sum for two vectors: $$(1, 2) \cdot (3, 1) = 5$$.
> - A dot product is the length of one arrow times the shadow of the other on it. At a right angle it is 0.
> - A **matrix** times a vector is one dot product for each row. A matrix of $$m$$ rows and $$n$$ columns costs $$m \times n$$ numbers and $$m \times n$$ multiply-adds.
> - If every column of a matrix adds up to 1, the total of the vector does not change.
> - **Softmax** turns scores into shares that add up to 1. Scores $$(2, 1, 0)$$ give $$(0.665, 0.245, 0.090)$$, and only differences count.
> - **Sigmoid** gives one score its own value between 0 and 1.

**Next:** [the maths of one training step](deepseek-the-maths-of-one-training-step.md) turns a share into a loss, and the loss into a change of the weights.

## References

1. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. Equation 3, the GRPO objective.
2. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. The sizes of V3 and the sigmoid of its router.
3. DeepSeek-AI. [*DeepSeek-V2*](https://arxiv.org/abs/2405.04434). 2024. The softmax of its router.
4. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The AIME figures and the sampling temperature.
5. J. Bridle. [*Training Stochastic Model Recognition Algorithms as Networks can Lead to Maximum Mutual Information Estimation of Parameters*](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). 1989. Softmax in neural networks.
6. Z. Xie et al. [*mHC: Manifold-Constrained Hyper-Connections*](https://arxiv.org/abs/2512.24880). 2025. Equation 6, the mixing matrix.

<!--PAGE
slug: deepseek-the-maths-of-one-training-step
title: "The Maths of One Training Step"
description: "The logarithm, the cross-entropy loss, the slope and its four rules, and one full training step by hand, up to AdamW, the optimizer of DeepSeek-V3."
-->

A model that knows nothing can do no better than give each of V3's 129,280 tokens the same share. Its loss is then 11.77. All of pre-training is one move, made about 243,000 times, that pushes this number down. This page computes the loss, and then the move, by hand.

This is the second of six maths pages. [The first](deepseek-10-the-maths-from-zero.md) built the dot product, the matrix and softmax. You need three facts from it. Softmax turns the scores $$(2, 1, 0)$$ into the shares $$(0.665, 0.245, 0.090)$$. The number $$e$$ is about 2.718. And adding in the exponent is multiplying outside: $$e^{a+b} = e^{a} \times e^{b}$$.

## Rung 4: the logarithm and cross-entropy

Training needs one number that says how wrong the model was. The model gave a share to every token. One token was the right one. A good loss is small when the right token had a large share and large when it had a small one.

The tool is the **natural logarithm**, written $$\ln$$. It is the exponential backwards. $$\ln y$$ answers the question "to which power must $$e$$ be raised to give $$y$$?".

| $$y$$ | 1 | 0.5 | 0.2 | 0.1 |
|---|---|---|---|---|
| $$\ln y$$ | 0 | $$-0.693$$ | $$-1.609$$ | $$-2.303$$ |

> [!DEFINITION] Natural logarithm
> $$\ln y$$ is the number $$x$$ for which $$e^{x} = y$$. It is 0 at $$y = 1$$, negative for shares below 1, and it falls without limit as $$y$$ goes to 0. In machine learning papers, $$\log$$ with no base almost always means $$\ln$$.

One rule again, the mirror of the rule in rung 3: **the log of a product is the sum of the logs**, $$\ln(a \times b) = \ln a + \ln b$$. It follows from the first rule in one line. Write each number as a power of $$e$$, which is what $$\ln$$ means: $$a = e^{\ln a}$$ and $$b = e^{\ln b}$$. Then

$$
a \times b = e^{\ln a} \times e^{\ln b} = e^{\ln a + \ln b}
$$

So the power that gives $$a \times b$$ is $$\ln a + \ln b$$, and that power is $$\ln(a \times b)$$ by definition. Check it: $$\ln(0.5 \times 0.2) = \ln 0.1 = -2.303$$, and $$-0.693 - 1.609 = -2.302$$. The last digit differs only because the table is rounded.

In the same way, dividing takes factors away, so the log of a quotient is a difference: $$\ln(a / b) = \ln a - \ln b$$.

Now the loss. Take the share that the model gave to the right token, take its logarithm, and turn the sign round:

$$
\mathcal{L} = -\ln p_{\text{right}}
$$

$$\mathcal{L}$$ is the loss for one position of the text. $$p_{\text{right}}$$ is the share of the token that really came next. This is the **cross-entropy** loss.

By hand, with the shares of rung 3, $$(0.665, 0.245, 0.090)$$. If token 1 was right, the loss is $$-\ln 0.665 = 0.408$$. If token 2 was right, it is 1.408. If token 3 was right, it is 2.408. A confident and right model pays little. A confident and wrong one pays a lot.

{{SK:d10_loss|In short: the loss is minus the logarithm of the share of the right token. A share of 0.665 costs 0.408, a share of 0.090 costs 2.408, and a share of 1 costs nothing.}}

A text has many positions, so the loss of a text is the average over its $$T$$ positions. Here $$T$$ is a count, not a temperature.

$$
\mathcal{L} = -\frac{1}{T}\sum_{t=1}^{T} \ln p_t(\text{right token at } t)
$$

Take three positions where the right token had shares 0.665, 0.5 and 0.1. The three losses are 0.408, 0.693 and 2.303. Their mean is 1.135.

**Why the logarithm, and not simply 1 minus the share?** The loss is a choice, and the product rule is the reason for it. The chance that the model writes the whole text is the product of its shares, because each token comes after the one before. The logarithm turns that product into a sum:

$$
-\ln\big(p_1 \times p_2 \times \cdots \times p_T\big) = -\ln p_1 - \ln p_2 - \cdots - \ln p_T
$$

So the losses of the positions add up to minus the log of the chance of the whole text. The loss of the text is that sum divided by $$T$$. For the three shares above the chance is $$0.665 \times 0.5 \times 0.1 = 0.03325$$, and $$-\ln 0.03325 = 3.404$$, the sum of the three losses. With "1 minus the share" nothing would add up like this. It would also hardly see the difference between a share of 0.01 and one of 0.0001. The logarithm charges 4.605 for the first and 9.210 for the second.

For a text of a given length, then, a lower loss means a higher chance for the whole real text. The chance itself is still small for a long text, because it is a product of many shares.

A loss is easier to feel after one more step. Raise $$e$$ to it: $$e^{1.135} = 3.11$$. The model was as unsure as someone who must choose among about 3 equally likely tokens at each position. The reason: with $$N$$ equal choices each share is $$1 / N$$, the loss is $$\ln N$$, and $$e^{\ln N}$$ gives $$N$$ back. This number is called the perplexity.

> [!DEFINITION] Cross-entropy loss
> For one position: minus the natural logarithm of the share that the model gave to the token that really came next. For a text: the average of that over all positions. It is 0 only if the model gave the right token a share of 1 every time.

**Where it comes from.** John Napier published the first logarithms [in 1614](https://mathshistory.st-andrews.ac.uk/Biographies/Napier/), to turn long multiplications into additions. That is still their job here. In 1948 [Shannon](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf) made the logarithm of a probability the measure of information. Bridle's 1989 paper then joined minus the log of the right share with softmax, as the loss of a network.

**Why DeepSeek needs it.** This is the loss of pre-training on [the page on training V3](deepseek-3-training-v3.md), over 14.8 trillion tokens. Equal shares for all of V3's 129,280 tokens give the loss $$-\ln(1 / 129{,}280) = \ln 129{,}280 = 11.77$$. That is the mark of pure guessing. A new model with random weights starts near it, not exactly on it. Training pushes that number down. The same loss, used on a second prediction, is rung 9. The same logarithm of a share is what the reward multiplies in rung 12.

## Rung 5: the slope and one training step

The loss is a number that depends on the weights. Training asks one question about each weight: if this weight grows a little, does the loss go up or down, and how fast? The answer is the **slope**.

Measure it the direct way. Take $$f(w) = (w - 3)^2$$, a bowl with its lowest point at $$w = 3$$. At $$w = 5$$ the value is 4. Move a little, to $$w = 5.01$$, and the value is 4.0401. The slope is the change in the value divided by the change in $$w$$:

$$
\text{slope} \approx \frac{f(5.01) - f(5)}{0.01} = \frac{4.0401 - 4}{0.01} = 4.01
$$

Make the small move smaller and the result goes to exactly 4. Calculus gives rules that skip the measuring. We need four of them. The table checks each one the direct way, and the reasons follow.

| Function | Rule for its slope | Check with a small move |
|---|---|---|
| $$x^2$$ | $$2x$$ | at $$x = 3$$: rule 6, measured 6.001 |
| $$e^{x}$$ | $$e^{x}$$ | at $$x = 1$$: rule 2.718, measured 2.720 |
| $$\ln x$$ | $$1 / x$$ | at $$x = 2$$: rule 0.5, measured 0.500 |
| a function inside a function | multiply the two slopes (the chain rule) | $$\ln(x^2)$$ at $$x = 3$$: $$\tfrac{1}{9} \times 6 = 0.667$$, measured 0.667 |

### Where the four rules come from

Each rule uses the same recipe: make a small move $$h$$, divide the change by $$h$$, and see what stays when $$h$$ shrinks to nothing.

**The square.** Multiply out $$(x + h)^2 = x^2 + 2xh + h^2$$ and take $$x^2$$ away:

$$
\frac{(x + h)^2 - x^2}{h} = \frac{2xh + h^2}{h} = 2x + h
$$

When $$h$$ goes to 0, only $$2x$$ stays. The picture shows the same thing. A square with the side $$x$$ grows by two thin strips and one tiny corner, and the corner is too small to count.

{{SK:d10_square|In short: a square of side 3 has the area 9. Make the side 0.1 longer: two strips add 0.3 each, and the corner adds only 0.01. The area grows 6 times as fast as the side, and 6 is 2 times 3.}}

**The exponential.** By the rule for exponents, $$e^{x + h} = e^{x} \times e^{h}$$. Take out the common factor $$e^{x}$$:

$$
\frac{e^{x + h} - e^{x}}{h} = e^{x} \times \frac{e^{h} - 1}{h}
$$

The last fraction does not depend on $$x$$. For $$h = 0.001$$ it is 1.0005, and it goes to 1. That is what makes $$e$$ special: it is the base for which this number is exactly 1. With the base 2 it would be 0.693. So $$e^{x}$$ is its own slope.

**The logarithm.** This one runs the exponential backwards. Let $$y = \ln x$$, so $$x = e^{y}$$. A small move $$k$$ in $$y$$ moves $$x$$ from $$e^{y}$$ to $$e^{y} \times e^{k}$$. Call the move of $$x$$ $$h$$. Then

$$
h = x\,(e^{k} - 1) \quad\Longrightarrow\quad \frac{\text{move of } \ln x}{\text{move of } x} = \frac{k}{h} = \frac{1}{x} \times \frac{k}{e^{k} - 1}
$$

The last fraction is the one from the exponential, turned over. It goes to 1 when $$k$$ goes to 0, and $$1/x$$ stays.

**A function inside a function.** Take $$\ln(x^2)$$ at $$x = 3$$. The square is inside and the logarithm is outside. Move $$x$$ by a small $$h$$. The inside is 9 and has the slope 6, so it moves by about $$6h$$. The outside has the slope $$1 / 9$$ there, so it moves by about $$\tfrac{1}{9}$$ of that. The smaller $$h$$ is, the closer both come, because the left-over $$h^2$$ shrinks faster than $$h$$. The two slopes are multiplied, because the move of the inside cancels:

$$
\frac{\text{move of the outside}}{\text{move of } x} = \frac{\text{move of the outside}}{\text{move of the inside}} \times \frac{\text{move of the inside}}{\text{move of } x}
$$

{{SK:d10_chain|In short: two slopes in a row multiply, like two gears. One turn of x turns the inside 6 times, and each turn of the inside moves the outside by 1/9. Together that is 6/9 = 0.667.}}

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

Why does a step against the slope always help, if it is small? Call the slope $$s$$. The step moves $$w$$ by $$-\eta s$$. Near $$w$$, the value changes by about the slope times the move:

$$
f(w - \eta\, s) \approx f(w) + s \times (-\eta\, s) = f(w) - \eta\, s^2
$$

A square is never negative, so the value falls until the slope is 0. The word "small" matters. Here the line promises $$4 - 0.1 \times 16 = 2.4$$, and the bowl gave 2.56, because it curves. With $$\eta = 1.1$$ the step lands at $$w = 0.6$$, where the value is 5.76. That is worse than the 4 we started from. A learning rate that is too large climbs out of the bowl.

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

So the slope of $$\ln p_{\text{right}}$$ is $$y_j - p_j$$. The loss has a minus sign in front, which gives $$p_j - y_j$$. The slopes of all the scores add up to $$1 - 1 = 0$$. That fits rung 3: adding the same number to every score changes nothing.

By hand, with scores $$(2, 1, 0)$$, shares $$(0.665, 0.245, 0.090)$$ and token 1 right. The three slopes are $$0.665 - 1 = -0.335$$, then 0.245 and 0.090. Our script measures the same three numbers with small moves. One step with $$\eta = 1$$ takes each slope away from its score: $$2 + 0.335$$, $$1 - 0.245$$ and $$0 - 0.090$$. The new scores are $$(2.335, 0.755, -0.090)$$. The share of the right token rises from 0.665 to 0.772, and the loss falls from 0.408 to 0.258.

So the rule reads: push the right token's score up by what is missing, and push each wrong score down by its own share.

{{SCENE:ds_p10_slope|The loss as a surface over two differences: score 1 and score 2, both measured from score 3. All three scores move. A ball starts at the scores 2, 1 and 0, where the loss is 0.408. Each step moves it against the slope: to 0.258 after one step and to 0.102 after five. The surface gets flatter, so the steps get shorter.}}

### From the scores back to the weights

The scores come from a matrix: $$z_j = \sum_k W_{j,k}\, h_k$$, with $$h$$ the hidden state of the token. How much does the loss change when one weight $$W_{j,k}$$ moves? The weight is multiplied by $$h_k$$ and touches only the score $$z_j$$. So $$z_j$$ moves $$h_k$$ times as far as the weight, and the chain rule gives:

$$
\frac{\partial \mathcal{L}}{\partial W_{j,k}} = \underbrace{(p_j - y_j)}_{\text{slope for the score}} \times \underbrace{h_k}_{\text{slope of the score}}
$$

With $$h = (1, 2)$$, the first row of the matrix gets the slopes $$-0.335 \times 1 = -0.335$$ and $$-0.335 \times 2 = -0.670$$. The layer below needs the slope for $$h_k$$ itself. This number goes into every score, not into one. So its slope is a sum over all the scores it touches:

$$
\frac{\partial \mathcal{L}}{\partial h_k} = \sum_{j} W_{j,k}\, (p_j - y_j)
$$

Each term is a chain of two slopes: $$z_j$$ moves $$W_{j,k}$$ times as far as $$h_k$$, and the loss moves $$p_j - y_j$$ times as far as $$z_j$$. Let the matrix have the rows $$(2, 0)$$, $$(1, 0)$$ and $$(0, 0)$$. With $$h = (1, 2)$$ it gives our scores 2, 1 and 0. The slope for $$h_1$$ is $$2 \times (-0.335) + 1 \times 0.245 + 0 \times 0.090 = -0.425$$. The layer below starts from these slopes and does the same again. Carrying the slopes back like this, layer by layer, is called **backpropagation**.

### The step that DeepSeek-V3 takes

**Why DeepSeek needs it.** Every weight of every DeepSeek model was set by steps like this one. Pre-training of V3 took about 243,000 of them, by the count on [the page on training V3](deepseek-3-training-v3.md). The learning rate was not fixed. For 4.3 trillion tokens it fell from $$\eta_{\max} = 2.2 \times 10^{-4}$$ to $$\eta_{\min} = 2.2 \times 10^{-5}$$ along a cosine curve:

$$
\eta(t) = \eta_{\min} + \frac{1}{2}\left(\eta_{\max} - \eta_{\min}\right)\left(1 + \cos\frac{\pi t}{T_{d}}\right)
$$

$$t$$ counts the tokens since the fall started, and $$T_d$$ is its length, 4.3 trillion tokens. Here $$\pi$$ (pi) is the circle number, 3.1416. The cosine (cos) is a smooth curve that starts at 1, passes 0 in the middle and ends at $$-1$$. So the last bracket goes from 2 to 1 to 0. The $$\frac{1}{2}$$ in front makes that 1, then 0.5, then 0: the part of the way that is still left.

At the start, $$\eta = \eta_{\max}$$. In the middle it is $$2.2 \times 10^{-5} + 0.5 \times 1.98 \times 10^{-4} = 1.21 \times 10^{-4}$$. At the end it is $$\eta_{\min}$$. The V3 report names the curve but does not print the formula. The form is equation 5 of [Loshchilov and Hutter (2016)](https://arxiv.org/abs/1608.03983), who count epochs where we count tokens.

A number like $$2.2 \times 10^{-4}$$ is 0.00022. Steps are tiny, and there are very many of them.

V3 did not use the plain rule above. The plain rule has a weak point: a weight with a tiny slope hardly moves, and one with a huge slope jumps. **AdamW** repairs that. It keeps two running averages for each weight, one of the slope $$g$$ and one of its square:

$$
m \leftarrow \beta_1 m + (1 - \beta_1)\, g, \qquad v \leftarrow \beta_2 v + (1 - \beta_2)\, g^2
$$

$$\beta_1$$ and $$\beta_2$$ (beta) are fractions just below 1. They say how much of the old average stays. Both averages start at 0, so they are too small at first. After $$t$$ steps with the same slope, $$m$$ is only $$(1 - \beta_1^{\,t})\, g$$, because each step closes the part $$1 - \beta_1$$ of the gap that is left. Dividing by that factor repairs it. Then comes the step:

$$
\hat m = \frac{m}{1 - \beta_1^{\,t}}, \qquad \hat v = \frac{v}{1 - \beta_2^{\,t}}, \qquad w \leftarrow w - \eta \left( \frac{\hat m}{\sqrt{\hat v} + \epsilon} + \lambda\, w \right)
$$

$$\sqrt{\hat v}$$ is the usual size of the slope. So the fraction is near $$\pm 1$$ when the slope stays about the same, and near 0 when it keeps changing its sign. $$\epsilon$$ is a tiny number that stops a division by 0. The last term, with the weight decay $$\lambda$$, pulls each weight a little toward 0.

By hand, the first step on the bowl, with $$w = 5$$, $$g = 4$$, $$\eta = 0.1$$ and V3's settings $$\beta_1 = 0.9$$, $$\beta_2 = 0.95$$, $$\lambda = 0.1$$. The averages are $$m = 0.4$$ and $$v = 0.05 \times 16 = 0.8$$. Repaired, they are $$\hat m = 4$$ and $$\hat v = 16$$. The fraction is $$4 / 4 = 1$$, and the new weight is $$5 - 0.1 \times (1 + 0.5) = 4.85$$. With a slope of 0.004 the fraction would be 1 again. So the size of a steady slope no longer matters, and $$\eta$$ sets the speed. Slopes that jump up and down still give smaller steps.

**Where it comes from.** Newton and Leibniz built the calculus of slopes [in the 1660s and 1670s](https://mathshistory.st-andrews.ac.uk/HistTopics/The_rise_of_calculus/). Cauchy proposed the walk down the slope [in 1847](https://en.wikipedia.org/wiki/Gradient_descent). Rumelhart, Hinton and Williams made backpropagation widely known [in 1986](https://www.nature.com/articles/323533a0). The slope $$p_j - y_j$$ stands in Bridle's 1989 paper. AdamW is Algorithm 2 of [Loshchilov and Hutter (2017)](https://arxiv.org/abs/1711.05101). We write one learning rate $$\eta$$ where they write a schedule and a step size.

## What you have now

> [!TAKEAWAYS]
> - The **logarithm** undoes the exponential, and the log of a product is a sum of logs.
> - The **cross-entropy loss** is $$-\ln$$ of the share of the right token: 0.408 for a share of 0.665.
> - Four **slope rules** are enough: $$2x$$ for a square, $$e^{x}$$ for itself, $$1/x$$ for the logarithm, and "multiply the slopes" for a function inside a function.
> - The **slope** of the loss for each score is $$p_j - y_j$$. For a weight it is that times the number the weight was multiplied by.
> - One **training step** moves each weight a little against its slope. A step that is too large makes the loss worse.
> - **AdamW** divides the running mean of the slope by its usual size. So a weight with a small but steady slope moves as fast as one with a large slope.

**Next:** [the maths of the model](deepseek-the-maths-of-the-model.md) uses these five rungs for attention, low rank and the expert gate.

## References

1. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. The optimizer settings and the learning rate schedule (§4.2).
2. C. Shannon. [*A Mathematical Theory of Communication*](https://people.math.harvard.edu/~ctm/home/text/others/shannon/entropy/entropy.pdf). 1948. The logarithm as a measure of information.
3. J. Bridle. [*Training Stochastic Model Recognition Algorithms as Networks*](https://proceedings.neurips.cc/paper/1989/hash/0336dcbab05b9d5ad24f4333c7658a0e-Abstract.html). 1989. The loss with softmax, and its slope.
4. D. Rumelhart, G. Hinton, R. Williams. [*Learning representations by back-propagating errors*](https://www.nature.com/articles/323533a0). Nature, 1986.
5. I. Loshchilov, F. Hutter. [*SGDR: Stochastic Gradient Descent with Warm Restarts*](https://arxiv.org/abs/1608.03983). 2016. Equation 5, the cosine curve.
6. I. Loshchilov, F. Hutter. [*Decoupled Weight Decay Regularization*](https://arxiv.org/abs/1711.05101). 2017. Algorithm 2, AdamW.

<!--PAGE
slug: deepseek-the-maths-of-the-model
title: "The Maths of the DeepSeek Models"
description: "Attention and its square cost, low rank and the 70,272 bytes of MLA, and the gate that picks 8 of 256 experts, each derived and worked by hand."
-->

DeepSeek-V3 stores 70,272 bytes for each token of a conversation. A plain design with the same heads would store 4,997,120. One line of algebra makes the difference, and this page works it by hand.

This is the third of six maths pages. [The first](deepseek-10-the-maths-from-zero.md) built the dot product, the matrix and softmax. [The second](deepseek-the-maths-of-one-training-step.md) built the loss and the slope. Here those tools become the three ideas that shape a DeepSeek model: attention, low rank, and the gate that picks the experts.

## Rung 6: attention and its square cost

To write the next token, a model must look back at the earlier ones and decide which of them matter now. Attention does that with the three rungs of the first page: dot products for the scores, softmax for the shares, and a weighted sum for the result.

Each earlier token $$s$$ left two vectors behind: a **key** $$k_s$$, which says what the token is about, and a **value** $$v_s$$, which is what it gives when it is read. The new token brings a **query** $$q$$, which says what it is looking for. ([Attention, Part 1](attention-1-self-attention.md) builds these three from nothing.)

$$
a_s = \frac{e^{\,q \cdot k_s / \sqrt{d}}}{\sum_{j=1}^{L} e^{\,q \cdot k_j / \sqrt{d}}}, \qquad \text{out} = \sum_{s=1}^{L} a_s \, v_s
$$

$$L$$ is the number of tokens the query may look at. $$q \cdot k_s$$ is the dot product, the raw score of token $$s$$. $$d$$ is how many numbers a key has, and $$\sqrt{d}$$ is its square root. The score is divided by it to keep its size steady; the reason comes after the example. $$a_s$$ is the attention weight of token $$s$$, a softmax share. The output is the weighted sum of the values.

By hand, with three earlier tokens and keys of $$d = 4$$ numbers, so $$\sqrt{d} = 2$$. The query is $$(1, 1, 1, 1)$$.

| Token | Key | $$q \cdot k$$ | divided by 2 | weight $$a$$ | Value |
|---|---|---|---|---|---|
| 1 | $$(2, 1, 0, 1)$$ | 4 | 2 | 0.665 | $$(1, 0)$$ |
| 2 | $$(1, 0, 1, 0)$$ | 2 | 1 | 0.245 | $$(0, 1)$$ |
| 3 | $$(0, 0, 0, 0)$$ | 0 | 0 | 0.090 | $$(1, 1)$$ |

The three scaled scores are 2, 1 and 0. Softmax turns them into the shares 0.665, 0.245 and 0.090: the exponentials are 7.389, 2.718 and 1, and each is divided by their sum, 11.107. The output mixes the three values with those weights:

$$
\text{out} = 0.665 \times (1, 0) + 0.245 \times (0, 1) + 0.090 \times (1, 1) = (0.755,\ 0.335)
$$

Its first number is $$0.665 + 0.090$$ and its second is $$0.245 + 0.090$$. Token 1 matched the query best, so the output is mostly token 1's value.

A real layer does this many times side by side, with different matrices that make the queries, keys and values. Each copy is a **head**. V3 has 128 heads in each of its 61 layers.

### Why divide by the square root of the length

A dot product of long vectors adds many terms, so it tends to be larger. How much larger? Take the simplest random case: every number of $$q$$ and $$k$$ is $$+1$$ or $$-1$$, by the toss of a coin. Then each product $$q_j k_j$$ is $$+1$$ or $$-1$$ too. The dot product is a walk of $$d$$ steps, each one forward or back.

Where does the walk end? On average at 0, because both ways are equally likely. So look at the square of the distance. Squaring a sum gives the square of each term, plus products of two different terms. Each square is 1, and there are $$d$$ of them. A product of two different terms is $$+1$$ as often as $$-1$$, so those average to 0:

$$
\operatorname{mean}\big[(q \cdot k)^2\big] = \underbrace{1 + 1 + \dots + 1}_{d \text{ squares}} + \underbrace{0}_{\text{all mixed products}} = d
$$

Check $$d = 2$$. The four equally likely walks end at 2, 0, 0 and $$-2$$. Their squares are 4, 0, 0 and 4, with the mean 2.

{{SK:d10_walk|In short: a walk of random steps gets away from its start only as fast as the square root of the number of steps. After 4 steps the typical distance is 2, and after 16 steps it is 4.}}

So the typical size of the score is $$\sqrt{d}$$, and dividing by $$\sqrt{d}$$ brings it back to 1 for every length. Without the division, keys of 128 numbers give scores of a typical size of 11.3. A gap of 11.3 between two scores means a factor of $$e^{11.3}$$, about 81,000, between their shares. One token would take nearly everything.

That also stops the learning. How much does an attention weight change when its own score moves? The steps of [rung 5](#the-slope-of-the-loss) give the slope of a softmax share for its own score:

$$
\frac{\partial a_s}{\partial z_s} = a_s \times \frac{\partial \ln a_s}{\partial z_s} = a_s\,(1 - a_s)
$$

$$z_s$$ is the scaled score of token $$s$$. The first step is the chain rule for $$\ln$$, read backwards, and the second is the $$1 - p$$ of rung 5. A share of 0.665 has the slope $$0.665 \times 0.335 = 0.223$$. With two tokens and a gap of 11.3, the slope is only 0.000012. The chain rule multiplies by this number, so almost nothing reaches the queries and keys. Then the model could hardly learn where to look.

### The cost

Every token is a query once, and it looks at itself and at all tokens before it. Token 1 makes 1 pair, token 2 makes 2, and so on. For a text of $$L$$ tokens the number of (query, key) pairs is:

$$
P(L) = 1 + 2 + \dots + L = \frac{L\,(L+1)}{2}
$$

Why the short form holds: write the sum forwards and backwards under each other. Each column adds up to $$L + 1$$, and there are $$L$$ columns. So two copies of the sum give $$L (L + 1)$$. For $$L = 4$$: $$4 \times 5 / 2 = 10$$, and $$1 + 2 + 3 + 4 = 10$$.

For $$L = 8$$ it is 36, which is 3.6 times the 10 pairs of $$L = 4$$. For long texts, each doubling of the length gives 4 times the pairs. That is the **square growth** of attention: the work follows $$L^2$$, not $$L$$.

**Where it comes from.** Bahdanau, Cho and Bengio let a translation model look back at its input with learned weights [in 2014](https://arxiv.org/abs/1409.0473). The form with a dot product and the square root is equation 1 of [Vaswani et al. (2017)](https://arxiv.org/abs/1706.03762). They print it for all queries at once, as matrices; ours is the line for one query. Their footnote 4 gives the argument about the size $$\sqrt{d}$$.

**Why DeepSeek needs it.** Attention is the only place where one token can read another, so the model cannot do without it. Its square cost is the reason for sparse attention. The keys and values it must store are a second bill, which grows with $$L$$ and not with $$L^2$$. MLA cuts that one, and the compressed attention of V4 cuts both. At 128K tokens ($$L = 128 \times 1{,}024 = 131{,}072$$) the count is 8,590,000,128 pairs, in each of V3's 61 layers ([the page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md)). One pair is not one multiplication. In the form that V3 uses when it writes, each of the 128 heads takes a dot product of 576 numbers and then adds 512 numbers into its output. Rung 7 shows where the two sizes come from.

$$
128 \times (576 + 512) = 139{,}264 \ \text{multiply-adds for each pair and layer}
$$

A new token at position $$L$$ makes $$L$$ pairs in each of 61 layers, and one multiply-add counts as 2 operations (FLOPs):

$$
\text{FLOPs for one new token} = 2 \times 61 \times 139{,}264 \times L
$$

At $$L = 131{,}072$$ that is 2,226.9 billion FLOPs for one token, about 30 times the cost of all the rest of the model. Rung 11 cuts it.

## Rung 7: low rank and the bytes for each token

A matrix with $$m$$ rows and $$n$$ columns costs $$m \times n$$ numbers. For large $$m$$ and $$n$$ that is a lot. There is an old way out: build the big matrix from two thin ones.

Start with the thinnest case, one column and one row. Multiply each number of the column $$(1, 2, 3)$$ by each number of the row $$(1, 0, 2)$$:

$$
\begin{pmatrix} 1 \\ 2 \\ 3 \end{pmatrix} \begin{pmatrix} 1 & 0 & 2 \end{pmatrix} = \begin{pmatrix} 1 & 0 & 2 \\ 2 & 0 & 4 \\ 3 & 0 & 6 \end{pmatrix}
$$

Six numbers made a grid of nine. Now use it on $$x = (1, 1, 1)$$ without building the grid. The row first: $$1 + 0 + 2 = 3$$, one number. Then the column times that number: $$(3, 6, 9)$$. The full grid gives the same, row by row: $$1 + 0 + 2 = 3$$, $$2 + 0 + 4 = 6$$, $$3 + 0 + 6 = 9$$.

Look at what happened in the middle. The whole input passed through **one number**, 3. With $$r$$ rows in the first matrix it passes through $$r$$ numbers. That middle size is the rank we choose.

$$
W = A\,B, \qquad \underbrace{m \times n}_{\text{numbers in } W} \quad \text{against} \quad \underbrace{m \times r + r \times n}_{\text{numbers in } A \text{ and } B}
$$

$$B$$ has $$r$$ rows and $$n$$ columns and makes the input short. $$A$$ has $$m$$ rows and $$r$$ columns and makes it long again. $$r$$ is the middle size. The true **rank** of $$W$$ is the smallest $$r$$ for which this works, so it is never above the $$r$$ we choose. The saving is large when $$r$$ is much smaller than $$m$$ and $$n$$.

When does it pay at all? Two strips cost $$m r + r n = r\,(m + n)$$. That is less than $$m n$$ exactly when

$$
r < \frac{m\,n}{m + n}
$$

For a grid of 6 by 6 the limit is $$36 / 12 = 3$$. Rank 1 and rank 2 save something, and rank 3 costs the same as the full grid.

> [!DEFINITION] Low rank and latent vector
> A matrix is **low rank** when it can be written as a product of two thin matrices. Every input then passes through a short vector in the middle, of $$r$$ numbers. That short vector is the **latent**. A low-rank matrix cannot do everything a full one can, because all it knows about the input must fit in the latent.

{{SCENE:ds_p10_lowrank|A full grid of 6 by 6 holds 36 numbers. Folded into a tall strip and a wide strip of rank 1 it holds 12, and at rank 2 it holds 24. With the sizes of DeepSeek-V3, 117,440,512 numbers become 12,058,624.}}

**Why DeepSeek needs it.** A long conversation must fit in the memory of the GPUs, and the stored keys and values fill it. Multi-head latent attention (MLA, on [the page on the V3 architecture](deepseek-2-the-v3-architecture.md)) is this trick used on the keys and values. V3 has 128 heads, and each key has 128 numbers for the content. (64 more hold the position; they come below.) A direct matrix from the hidden state to all keys would hold $$16{,}384 \times 7{,}168 = 117{,}440{,}512$$ numbers. V3 goes through a latent of $$d_c = 512$$ numbers:

$$
c^{KV}_t = W^{DKV} h_t, \qquad k^{C}_t = W^{UK} c^{KV}_t
$$

$$h_t$$ is the hidden state of token $$t$$, 7,168 numbers. $$W^{DKV}$$ (D for down) makes the latent $$c^{KV}_t$$. $$W^{UK}$$ (U for up, K for key) makes the keys $$k^{C}_t$$ from it. The raised letters are labels, not powers: KV says "for keys and values", and C says "content". The released code also puts an RMSNorm on the latent before it is stored ([rung 9](#rung-9-the-loss-of-multi-token-prediction) has the formula); the paper's lines leave it out. The two hold $$3{,}670{,}016 + 8{,}388{,}608 = 12{,}058{,}624$$ numbers, 9.74 times fewer than the direct matrix. This count is ours, from the sizes in the config file.

**Where it comes from.** Eckart and Young showed in 1936 how to find the best low-rank copy of any matrix ([the theorem](https://en.wikipedia.org/wiki/Low-rank_approximation)). MLA does not copy a finished matrix. It trains the two thin ones from the start. The two lines are equations 9 and 10 of [the DeepSeek-V2 report](https://arxiv.org/abs/2405.04434), which introduced MLA, and equation 11 makes the values from the same latent.

The saving in weights is not the main prize. The main prize is in what the model must **remember**. The keys and values of old tokens are stored, so that they are not computed again for each new token. With low rank, the model stores the latent in place of the content keys and the values.

### Bytes for each token

For a plain model the stored amount is:

$$
\text{bytes for each token} = 2 \times L \times H_{kv} \times d_h \times b
$$

The 2 counts one key and one value. $$L$$ is here the number of layers, as on the page on V4. $$H_{kv}$$ is the number of key and value heads in a layer, $$d_h$$ the numbers in one head's vector, and $$b$$ the bytes for one number. A toy model with 2 layers, 1 head of 4 numbers and 2 bytes a number stores $$2 \times 2 \times 1 \times 4 \times 2 = 32$$ bytes for each token.

DeepSeek's first large model, the 67B of 2023, has 95 layers and 8 such heads of 128 numbers. That gives $$2 \times 95 \times 8 \times 128 \times 2 = 389{,}120$$ bytes. With MLA, each layer stores the latent and one small key of 64 numbers for the position:

$$
(d_c + d^R_h) \times l \times b = (512 + 64) \times 61 \times 2 = 70{,}272 \ \text{bytes}
$$

$$d^R_h = 64$$ is the size of the position key, $$l = 61$$ is the number of layers (the V3 report writes a small $$l$$), and $$b = 2$$ bytes. Full keys and values for all 128 heads would need $$128 \times (192 + 128) \times 61 \times 2 = 4{,}997{,}120$$ bytes, 71.11 times more.

At 131,072 tokens, 70,272 bytes for each token come to 9.21 GB. V3 reads no more than that. At the 1,048,576 tokens of V4, the same storage would need 73.69 GB for one conversation. [The page on V4](deepseek-6-v4-and-v4-1.md) shows the design that cuts this.

### Never rebuild the keys

One more piece of algebra makes MLA fast. A score is $$q \cdot k$$, and the key is $$k = W^{UK} c$$, with $$c$$ short for one stored latent. The matrix can change sides:

$$
q^{\top} \big(W^{UK} c\big) \;=\; \big(W^{UK\top} q\big)^{\top} c
$$

$$W^{UK\top}$$ is the same matrix with rows and columns exchanged. Why may it change sides? Write both products as sums. The score adds up the terms $$q_i\, W_{i,j}\, c_j$$ for every row $$i$$ and every column $$j$$. The order of adding does not matter, so we may add along the rows first, or along the columns first:

$$
\sum_{i} q_i \Big( \sum_{j} W_{i,j}\, c_j \Big) = \sum_{i,\,j} q_i\, W_{i,j}\, c_j = \sum_{j} \Big( \sum_{i} W_{i,j}\, q_i \Big) c_j
$$

The bracket on the left is number $$i$$ of the key. The bracket on the right is column $$j$$ dotted with $$q$$: number $$j$$ of the changed query.

{{SK:d10_sides|In short: on the left every stored latent goes through the matrix before it meets the query. On the right the query goes through the matrix once, and meets the stored latents as they are. The scores are the same.}}

So the left side makes a key from every stored latent and then compares. The right side changes the query once and compares it with the latents directly.

Check it with a small matrix of 2 rows and 3 columns, $$q = (1, 2)$$ and $$c = (3, 1, 2)$$:

$$
W = \begin{pmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{pmatrix}
$$

Left: $$W c = (7, 3)$$, and $$q \cdot (7, 3) = 7 + 6 = 13$$. Right: each column of $$W$$ dotted with $$q$$ gives $$(1, 2, 4)$$, and $$(1, 2, 4) \cdot (3, 1, 2) = 3 + 2 + 8 = 13$$. The score is the same. The work is not: the left side uses the matrix once for each stored token, the right side once in total. The position key has its own dot product of 64 numbers, and the two scores are added. Adding them is allowed, because a dot product of two long vectors is the sum over all their places, in any grouping.

Now the sizes of rung 6 have a reason. After the swap, each head compares its query with the latent and the position key, $$512 + 64 = 576$$ numbers. The score is still the old one, a dot product of keys with $$128 + 64 = 192$$ numbers. So it is still divided by $$\sqrt{192} = 13.86$$, not by $$\sqrt{576}$$. The weighted sum then runs over the latents, 512 numbers, and the matrix that makes the values is used once at the end. [The architecture page](deepseek-2-the-v3-architecture.md) works that last step. The swap itself is a rule of matrix algebra; the V2 paper names it as a reason why MLA is fast.

## Rung 8: the gate that picks the top experts

In 58 of its 61 layers, V3 does not send a token through one large network. The layer holds 256 small ones, the **routed experts**, and a token uses 8 of them. Something must pick the 8 and decide how much each one counts. That is the **gate**, and it is three small steps.

{{SK:d10_funnel|In short: 256 experts get a score, 8 of the best stay, and their scores are divided by their sum so that the 8 gates add up to 1.}}

$$
s_{i,t} = \mathrm{Sigmoid}(u_t^{\top} e_i), \qquad
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r) \\ 0 & \text{otherwise} \end{cases}, \qquad
g_{i,t} = \frac{g'_{i,t}}{\sum_{j=1}^{N_r} g'_{j,t}}
$$

Read it in the order of the work. $$u_t$$ is the hidden state of token $$t$$ and $$e_i$$ is a learned vector for expert $$i$$. Their dot product goes through a sigmoid, and the result $$s_{i,t}$$ is the **affinity**: how well this token fits this expert.

The papers write "the score is among the top scores". The code keeps the places of exactly $$K_r$$ experts, so two equal scores cannot bring in an extra one.

$$\mathrm{Topk}$$ picks the $$K_r$$ largest affinities, and the rest become 0. The sign $$\in$$ reads "is one of", and the small curly brackets mean "the list of all experts' scores". The large brace means "the first line if its condition holds, the second line if not". The last step divides each kept score by the sum of the kept scores. $$N_r$$ is the number of routed experts, and $$g_{i,t}$$ is the gate. The gates add up to 1, because each one is a part of the sum divided by the whole sum.

The layer then adds three things:

$$
h'_t = u_t + \sum_{i=1}^{N_s} \mathrm{FFN}^{(s)}_i(u_t) + \sum_{i=1}^{N_r} g_{i,t}\, \mathrm{FFN}^{(r)}_i(u_t)
$$

$$h'_t$$ is the output. The first term is the input itself. The second is the output of the $$N_s$$ **shared experts**, which every token uses. The third is a weighted sum of the routed experts, with the gates as weights. $$\mathrm{FFN}_i$$ is expert $$i$$, a small network. Most gates are 0, so most experts never run.

By hand, with 6 experts and $$K_r = 2$$. The affinities are 0.90, 0.20, 0.60, 0.10, 0.55 and 0.30. The top 2 are experts 1 and 3. Their sum is 1.50, so the gates are $$0.90 / 1.50 = 0.6$$ and $$0.60 / 1.50 = 0.4$$. Now let each output be a single number: the input is 1.0, the shared expert gives 0.5, expert 1 gives 2.0 and expert 3 gives $$-1.0$$.

$$
h' = 1.0 + 0.5 + 0.6 \times 2.0 + 0.4 \times (-1.0) = 2.3
$$

Expert 5 had 0.55 and missed the cut by 0.05. Its gate is 0, as if it were not there.

**Where it comes from.** A gate that keeps only the top $$k$$ experts is from [Shazeer et al. (2017)](https://arxiv.org/abs/1701.06538), with a softmax and some noise. [DeepSeekMoE (2024)](https://arxiv.org/abs/2401.06066) cut the experts into smaller ones and added the shared experts, in its equations 9 to 11. The lines above are equations 12 to 15 of [the V3 report](https://arxiv.org/abs/2412.19437), where the sigmoid replaced the softmax.

**Why DeepSeek needs it.** A larger model knows more, but a dense one pays for all its weights at every token. The gate breaks that link. V3 has $$N_s = 1$$, $$N_r = 256$$ and $$K_r = 8$$ ([the page on the V3 architecture](deepseek-2-the-v3-architecture.md)). So 8 of 256 routed experts run for a token, about 3% of them. That is how a model of 671 billion parameters uses about 37 billion for each token.

The real choice has one step more. The 256 experts sit in 8 groups of 32. V3 first keeps the 4 groups whose two best scores have the largest sum, then takes the 8 best experts inside those groups. The released code also multiplies the 8 gates by 2.5, so they add up to 2.5 and not to 1.

### The bias that keeps the load fair

A top-k has a weak point. If a few experts score a little higher for most tokens, they get most of the work, and the others never learn. V3 adds one number $$b_i$$ for each expert, the **bias**, and uses it only for the choice:

$$
g'_{i,t} = \begin{cases} s_{i,t} & s_{i,t} + b_i \in \mathrm{Topk}(\{s_{j,t} + b_j\}, K_r) \\ 0 & \text{otherwise} \end{cases}
\qquad\quad
b_i \leftarrow b_i - \gamma \cdot \mathrm{sign}\big(\mathrm{load}_i - \overline{\mathrm{load}}\big)
$$

The left half ranks the experts by $$s + b$$ but still uses $$s$$ as the gate. The right half moves the bias after each training step. $$\mathrm{load}_i$$ is how many tokens expert $$i$$ got in that step, and the bar over the word means the mean over all experts.

$$\mathrm{sign}$$ is $$+1$$ for a positive number, $$-1$$ for a negative one and 0 for zero. $$\gamma$$ (gamma) is the size of one move. The left half is equation 16 of the V3 report, which gives the right half only in words. The line with the sign is Algorithm 1 of [Wang et al. (2024)](https://arxiv.org/abs/2408.15664), the paper that introduced the method. They write $$u$$ for the size of a move and take the difference the other way round, so their sign is a plus.

By hand, with 4 experts that got 5, 3, 2 and 2 tokens. The mean is 3. With $$\gamma = 0.001$$, the busy expert's bias goes down to $$-0.001$$, the second stays at 0, and the last two go up to $$+0.001$$.

A bias that small flips only close calls. After a few steps let $$b_A = -0.003$$ and $$b_B = +0.003$$. A token with affinities 0.62 for A and 0.60 for B sees 0.617 against 0.603, and A still wins. A token with 0.604 and 0.600 sees 0.601 against 0.603, and it goes to B.

One more line measures how uneven the load is:

$$
\mathrm{MaxVio} = \frac{\max_i \mathrm{load}_i - \overline{\mathrm{load}}}{\overline{\mathrm{load}}}
$$

$$\max_i$$ means the largest value over all experts. For the loads 5, 3, 2 and 2 it is $$(5 - 3) / 3 = 0.667$$: the busiest expert has 67% more than its fair share. A perfect balance gives 0. The name is short for "maximal violation", and the line is equation 4 of the same paper.

V3 uses $$\gamma = 0.001$$ for the first 14.3 trillion tokens and 0 for the last 500 billion.

### The older way: a balance loss

Before the bias, the usual fix was a second loss, and V3 still keeps a very weak one:

$$
\mathcal{L}_{\mathrm{Bal}} = \alpha \sum_{i=1}^{N_r} f_i P_i, \qquad
f_i = \frac{N_r}{K_r T} \sum_{t=1}^{T} \mathbb{1}\big(s_{i,t} \in \mathrm{Topk}(\{s_{j,t}\}, K_r)\big), \qquad
P_i = \frac{1}{T} \sum_{t=1}^{T} \frac{s_{i,t}}{\sum_{j} s_{j,t}}
$$

$$T$$ is the number of tokens in one text. The sign $$\mathbb{1}(\cdot)$$ is 1 when the statement in the brackets is true and 0 when it is not, so the sum next to it counts the tokens that have expert $$i$$ in their top $$K_r$$. This count uses the plain affinities, without the bias. $$f_i$$ is the load of expert $$i$$, scaled so that a fair share is 1. $$P_i$$ is the mean share of expert $$i$$ in the affinities. $$\alpha$$ (alpha) is the weight of this loss.

Where does the factor in front of $$f_i$$ come from? The $$T$$ tokens make $$K_r T$$ picks in total. Shared fairly among $$N_r$$ experts, each expert gets $$K_r T / N_r$$ of them. Dividing the count by this fair share gives $$\frac{N_r}{K_r T}$$ times the count.

Why does the product push the right way? A count jumps from one whole number to the next, so it has no useful slope. The share $$P_i$$ does have one. In the sum, $$P_i$$ is multiplied by $$\alpha f_i$$, so that is its slope. But one affinity cannot move alone, because the shares of a token add up to 1. As in rung 12's toy, what counts is $$f_i$$ against the mean load, weighted by the shares. In the example below that mean is 1.663. Expert 1 has the load 3 and is pulled down. The other three, with loads of 0, 0 and 1, are pushed up.

The architecture page works it for 4 experts, 4 tokens and one pick for each token. The mean shares are $$P = (0.48, 0.111, 0.185, 0.223)$$ in both cases. If expert 1 takes 3 tokens, its load is $$f_1 = \frac{4}{1 \times 4} \times 3 = 3$$. Expert 4 takes the last one, so $$f = (3, 0, 0, 1)$$:

$$
\sum_i f_i P_i = 3 \times 0.48 + 1 \times 0.223 = 1.663
$$

The saved run prints 1.664, because it does not round $$P$$ first. If every expert takes one token, each $$f_i$$ is 1 and the sum is the sum of the shares, 1.000. The uneven case costs 66% more, so training moves away from it. V3 sets $$\alpha = 0.0001$$, which is very weak, and leaves the real work to the bias. The three parts are equations 17 to 20 of the V3 report. The same loss stands in the DeepSeekMoE paper, equations 12 to 14, with softmax scores.

## What you have now

> [!TAKEAWAYS]
> - **Attention** is dot products, a softmax and a weighted sum. Its pairs grow as $$L(L+1)/2$$: 8.59 billion at 128K tokens.
> - A dot product of $$d$$ random numbers has the typical size $$\sqrt{d}$$. That is why the scores are divided by it.
> - **Low rank** writes one big matrix as two thin ones. MLA stores $$(512 + 64) \times 61 \times 2 = 70{,}272$$ bytes for each token, 71.11 times less than full keys and values.
> - The matrix that rebuilds the keys can move to the query side, so the keys are never rebuilt.
> - The **gate** keeps 8 of 256 experts, the best ones inside 4 chosen groups, and divides by their sum. A bias, moved by 0.001 a step, keeps the load fair.

**Next:** [the maths of saving work](deepseek-the-maths-of-saving-work.md) adds a second prediction, stores numbers in 8 and 4 bits, and cuts the square cost of attention.

## References

1. A. Vaswani et al. [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). 2017. Equation 1 and footnote 4, scaled dot-product attention.
2. D. Bahdanau, K. Cho, Y. Bengio. [*Neural Machine Translation by Jointly Learning to Align and Translate*](https://arxiv.org/abs/1409.0473). 2014. Attention with learned weights.
3. DeepSeek-AI. [*DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model*](https://arxiv.org/abs/2405.04434). 2024. Equations 9 to 19, MLA.
4. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. Equations 12 to 20, the gate, the bias and the balance loss.
5. N. Shazeer et al. [*Outrageously Large Neural Networks: The Sparsely-Gated Mixture-of-Experts Layer*](https://arxiv.org/abs/1701.06538). 2017. The top-k gate.
6. D. Dai et al. [*DeepSeekMoE*](https://arxiv.org/abs/2401.06066). 2024. Small experts and shared experts.
7. L. Wang et al. [*Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts*](https://arxiv.org/abs/2408.15664). 2024. Algorithm 1, the bias, and equation 4, MaxVio.

<!--PAGE
slug: deepseek-the-maths-of-saving-work
title: "The Maths of Saving Work: a Second Guess, Fewer Bits, Fewer Pairs"
description: "The loss of multi-token prediction, the error that 8-bit and 4-bit rounding leaves, and top-k sparse attention with its costs, derived and worked by hand."
-->

At 128K tokens, plain attention would need 2,226.9 billion operations to write one more token. DeepSeek-V3.2 needs 165.8 billion for the same step. This page derives that saving, and two others: a second guess that gets more out of each training text, and numbers of 8 or 4 bits in place of 16.

This is the fourth of six maths pages. [The one before](deepseek-the-maths-of-the-model.md) built attention, low rank and the expert gate. Three facts from it come back here. A query compares itself with every token before it, so a text of $$L$$ tokens makes $$L (L + 1) / 2$$ pairs. One pair costs V3 139,264 multiply-adds in each of its 61 layers. And a top-k keeps the $$k$$ largest scores and drops the rest.

## Rung 9: the loss of multi-token prediction

The cross-entropy loss of [rung 4](#rung-4-the-logarithm-and-cross-entropy) asks one thing at each position: how well did the model guess the next token? V3 adds a second guess while it trains. A small extra module is shown the real next token and guesses the one **after** it. Its loss is added with a weight.

$$
\mathcal{L} = \mathcal{L}_{\mathrm{main}} + \frac{\lambda}{D} \sum_{k=1}^{D} \mathcal{L}^{k}_{\mathrm{MTP}}
$$

$$\mathcal{L}_{\mathrm{main}}$$ is the cross-entropy for the next token. $$D$$ is the number of extra modules, and module $$k$$ guesses the token $$k + 1$$ places ahead. $$\mathcal{L}^{k}_{\mathrm{MTP}}$$ is the cross-entropy of that guess. $$\lambda$$ (lambda) is the weight of the extra losses. Dividing by $$D$$ makes the extra part an average, so more modules do not make it louder.

{{SK:d10_mtp|In short: at each position the main model guesses the next token. The extra module is shown that token and guesses the one after it. Both guesses get a loss, and the second one counts 0.3 or 0.1.}}

The loss of module $$k$$ is the sum of rung 4 once more, over the tokens that this module guesses, divided by $$T$$:

$$
\mathcal{L}^{k}_{\mathrm{MTP}} = -\frac{1}{T} \sum_{i=2+k}^{T+1} \ln P^{k}_{i}[t_i]
$$

$$t_i$$ is the real token at place $$i$$, and $$P^{k}_{i}[t_i]$$ is the share that module $$k$$ gave it. $$T$$ is the length of the input. Why does the sum start at $$2 + k$$? The main model reads token 1 and guesses token 2. Module 1 looks one place further, so its first guess is token 3. A text that gives the main model 4 guesses, tokens 2 to 5, gives module 1 only the 3 guesses from token 3 to 5. The report still divides by $$T$$.

By hand, with $$D = 1$$ and for one position only, before the division by $$T$$. The model gave the right next token a share of 0.5, so the main loss is $$-\ln 0.5 = 0.693$$. The extra module gave the right token after it a share of 0.25, so its loss is $$-\ln 0.25 = 1.386$$. Both shares are made up for this example.

$$
\lambda = 0.3: \quad 0.693 + 0.3 \times 1.386 = 1.109 \qquad\qquad \lambda = 0.1: \quad 0.693 + 0.1 \times 1.386 = 0.832
$$

For the whole text of 4 guesses, let every share be like these. The main loss stays 0.693. The module has only 3 guesses, so its loss is $$3 \times 1.386 / 4 = 1.040$$. The totals are then 1.005 and 0.797.

The slopes follow the total. So with $$\lambda = 0.3$$ the second guess pulls on the weights with 30% of the force of a full loss.

**Where it comes from.** Gloeckle et al. trained models to predict several tokens at once, with one output head for each, [in 2024](https://arxiv.org/abs/2404.19737). V3 puts its modules in a row instead, so each guess builds on the one before. The loss of a module is equation 24 of [the V3 report](https://arxiv.org/abs/2412.19437), and the weighted average is equation 25. We write the main loss in the same line.

**Why DeepSeek needs it.** Each position of the training text then teaches twice: the model must also prepare for the token after the next one. V3 has one such module, $$D = 1$$. Its weight was $$\lambda = 0.3$$ for the first 10 trillion tokens and 0.1 for the last 4.8 trillion ([the V3 architecture](deepseek-2-the-v3-architecture.md), [training V3](deepseek-3-training-v3.md)). The extra signal is strong early and fades at the end. The module's input also has an equation, which is one matrix times one vector:

$$
h'^{k}_i = M_k\big[\mathrm{RMSNorm}(h^{k-1}_i);\ \mathrm{RMSNorm}(\mathrm{Emb}(t_{i+k}))\big]
$$

$$h^{k-1}_i$$ is the hidden state at position $$i$$ from the level below. $$\mathrm{Emb}(t_{i+k})$$ is the vector of the real token $$k$$ places ahead. The square brackets with a semicolon put the two vectors end to end: two lists of 7,168 numbers make one of 14,336. $$M_k$$ is a matrix with 7,168 rows and 14,336 columns that makes it short again. This is equation 21 of the report.

$$\mathrm{RMSNorm}$$ brings a vector to a standard size. RMS stands for root mean square: square the numbers, take their mean, take the root. Then divide every number by it:

$$
\mathrm{RMSNorm}(a)_i = g_i \, \frac{a_i}{\sqrt{\frac{1}{n} \sum_{j=1}^{n} a_j^2}}
$$

$$a$$ is the vector, $$n$$ is its length, and $$g_i$$ is a learned factor for each place. By hand, for $$a = (1, 7)$$ with both factors 1: the mean square is $$(1 + 49) / 2 = 25$$, its root is 5, and the result is $$(0.2, 1.4)$$. The vector $$(10, 70)$$ gives the same result, because the 10 stands above and below the line. So the two halves enter the matrix at the same scale, whatever sizes they had. The rule is equation 4 of [Zhang and Sennrich (2019)](https://arxiv.org/abs/1910.07467).

## Rung 10: rounding to 8 and 4 bits

Every number in a model must be stored in a fixed number of bits. A **bit** is one yes or no. With 8 bits there are $$2^8 = 256$$ patterns, so at most 256 different numbers. With 4 bits there are $$2^4 = 16$$. Every other number must be **rounded** to the nearest one that exists.

Start with an even grid, in steps of 0.25. The number 1.1 lies between 1.0 and 1.25, and 1.0 is nearer. So 1.1 is stored as 1.0, and the error is 0.1. One rule holds for every grid, as long as the number lies inside the range of the grid:

$$
|\hat{x} - x| \le \frac{\text{step}}{2}
$$

$$x$$ is the true number and $$\hat{x}$$ (x with a hat) is the stored one. A number beyond the last grid point can be much further off. The upright lines mean "the size, without the sign". Why half a step? The number lies between two neighbours that are one step apart. Its distances to the two add up to that step, so the shorter distance is at most half of it. The worst case is exactly the middle. Here half a step is 0.125, and the error of 0.1 is below it.

A floating-point format does not use even steps. Its steps grow with the size of the number, so small numbers get fine steps and large numbers coarse ones. **FP8** in the form that V3 uses is called E4M3. One bit holds the sign, 4 bits hold an exponent $$E$$, and 3 bits hold a number $$m$$ from 0 to 7:

$$
x = \pm \Big(1 + \frac{m}{8}\Big) \times 2^{E}, \qquad m = 0, 1, \ldots, 7, \qquad E = -6, \ldots, 8
$$

So there are 8 steps between 1 and 2, 8 steps between 2 and 4, and so on. Each time the number doubles, the step doubles too. The largest number is $$\big(1 + \tfrac{6}{8}\big) \times 2^8 = 1.75 \times 256 = 448$$. The pattern with $$m = 7$$ at the top is kept for "not a number". Below $$2^{-6}$$ the 1 in the bracket is dropped, and the steps stay even down to 0.

{{SK:d10_line|In short: between 1 and 2, FP8 has only the points 1, 1.125, 1.25 and so on. The number 1.1 falls on 1.125. From 256 up to the largest number, 448, the points are 32 apart, so 300 falls on 288.}}

Between 1 and 2 the step is 0.125, so 1.1 becomes 1.125. From 256 up to 448 the step is 32, so 300 becomes 288. The second error, 12, is much larger than the first, 0.025. As a part of the number, both are a few percent.

That is no accident. Between $$2^E$$ and $$2^{E+1}$$ one step is $$2^E / 8$$, so the error is at most half of that, $$2^E / 16$$. The number itself is at least $$2^E$$. Divide the two, and the size cancels:

$$
\frac{|\hat{x} - x|}{|x|} \le \frac{2^{E} / 16}{2^{E}} = \frac{1}{16} = 6.25\%
$$

That is the trade of a floating-point format: the error follows the size of the number. The bound holds from $$2^{-6}$$, about 0.016, up to 448.

### The scale

The grid is fine only inside a window, so numbers are moved into the window first. A group of numbers shares one **scale**:

$$
s = \frac{448}{\max_{i \in G} |x_i|}, \qquad q_i = \mathrm{fp8}(s \, x_i), \qquad \hat{x}_i = \frac{q_i}{s}
$$

$$G$$ is the group that shares a scale, and $$\max_{i \in G} |x_i|$$ is the largest size in it. $$s$$ is the scale: it moves that largest number onto 448. $$\mathrm{fp8}(\cdot)$$ rounds to the nearest FP8 number. $$q_i$$ is what is stored, in one byte, and $$\hat{x}_i$$ is what comes back. If all numbers are 0, the bottom would be 0, so V3's code never lets it fall below 0.0001.

By hand, for the group $$(0.5, -1.2, 2.0, 0.01)$$. The largest size is 2.0, so $$s = 448 / 2 = 224$$. Follow the small number 0.01: times 224 is 2.24, the nearest FP8 number is 2.25, and $$2.25 / 224 = 0.010045$$. The error is 0.4%.

Now put one very large number in the group: $$(0.5, -1.2, 1000, 0.01)$$. The scale drops to $$448 / 1000 = 0.448$$. The same 0.01 becomes 0.00448. Below $$1/64$$ the FP8 steps stop shrinking and stay at $$1/512 = 0.00195$$, which is coarse for so small a number. It is stored as 0.00390625 and comes back as 0.008719, which is 12.8% wrong. One large number spoiled its whole group.

**Where it comes from.** The layout of E4M3, with its top value 448, is Table 1 of [Micikevicius et al. (2022)](https://arxiv.org/abs/2209.05433). The bound of 1/16 is our own step from that table. One scale for a small tile or block is in §3.3.2 of the V3 report; our line for $$s$$ writes it as an equation.

**Why DeepSeek needs it.** A number of 8 bits takes half the memory of one of 16 bits and half the time to move. But the example shows the risk. That is why [the page on training V3](deepseek-3-training-v3.md) gives a scale to each small group: 128 numbers in a row for the activations, a block of 128 by 128 for the weights. A large number then spoils only its own group.

### Four bits

FP4 (E2M1) has 16 patterns and only these sizes: 0, 0.5, 1, 1.5, 2, 3, 4 and 6, each with a plus or a minus. In the open [MXFP4 format](https://arxiv.org/abs/2310.10537), 32 values share one scale, and the scale is a power of two.

Take the group $$(0.9, -0.2, 2.6, 0.05)$$ with the scale 0.5. A power of two is 1, 2, 4 and so on, or 0.5, 0.25 and so on. Here 0.5 is the smallest one that works: the top value, $$6 \times 0.5 = 3$$, covers 2.6. The three steps are divide, round to the list, and multiply back:

$$
(1.8,\ -0.4,\ 5.2,\ 0.1) \ \rightarrow\ (2,\ -0.5,\ 6,\ 0) \ \rightarrow\ (1.0,\ -0.25,\ 3.0,\ 0)
$$

The errors are 0.1, 0.05, 0.4 and 0.05. The small 0.05 is gone. Four bits are coarse. A finished model can be rounded with care afterwards, but DeepSeek chose to train V4 with the rounding switched on, so that it learns to live with it.

The storage is easy to count. One scale of 8 bits for 32 values adds $$8 / 32 = 0.25$$ bits to each value:

$$
\text{bits for each value} = 4 + \frac{8}{32} = 4.25
$$

V4-Flash keeps its routed experts in this format ([the page on V4](deepseek-6-v4-and-v4-1.md)). By the count there, they hold 277,025,390,592 values. At 4.25 bits each that is 147.2 GB. The full model of 284 billion values at 16 bits each would be 568 GB.

## Rung 11: top-k selection in sparse attention

[Rung 6](#rung-6-attention-and-its-square-cost) ended with a bill: a new token at 128K reads 131,072 old tokens in every layer. The bet of **sparse attention** is that a few of them carry most of the weight. It finds those few and reads only them. That is a bet, not a law: many small shares can add up to a large one. [Rung 8](#rung-8-the-gate-that-picks-the-top-experts) already used the tool: a top-k.

The choice needs a score that is much cheaper than attention. V3.2 calls its scorer the **lightning indexer**, and trains it to copy the choices of full attention:

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \mathrm{ReLU}\big(q^I_{t,j} \cdot k^I_s\big)
$$

$$I_{t,s}$$ is the score that the new token $$t$$ gives to old token $$s$$. $$H^I$$ is the number of small heads of the indexer. $$q^I_{t,j}$$ is the query of head $$j$$, and $$k^I_s$$ is the one small key of token $$s$$. Their dot product goes through **ReLU**, which keeps a positive number and turns a negative one into 0.

$$w^I_{t,j}$$ is a weight for head $$j$$, so the whole line is a weighted sum of dot products. The raised I only marks "indexer".

> [!DEFINITION] ReLU
> The function that returns its input when the input is positive, and 0 when it is not. $$\mathrm{ReLU}(3) = 3$$ and $$\mathrm{ReLU}(-1) = 0$$. It costs one comparison, far less than an exponential.

By hand, the example of the sparse attention page: 2 heads with queries $$q_1 = (1, 0)$$ and $$q_2 = (0, 1)$$, and weights $$w = (2, 1)$$.

| Old token | Key | $$q_1 \cdot k$$ | ReLU | $$q_2 \cdot k$$ | ReLU | $$I = 2 \times \text{first} + 1 \times \text{second}$$ |
|---|---|---|---|---|---|---|
| A | $$(3, -1)$$ | 3 | 3 | $$-1$$ | 0 | 6 |
| B | $$(-2, 2)$$ | $$-2$$ | 0 | 2 | 2 | 2 |
| C | $$(1, 1)$$ | 1 | 1 | 1 | 1 | 3 |

With $$k = 2$$ the top-k keeps A and C. Then attention runs as in rung 6, but only over the tokens that were kept:

$$
u_t = \mathrm{Attn}\big(h_t,\ \{\, c_s \mid I_{t,s} \in \text{Top-}k(I_{t,:}) \,\}\big)
$$

$$u_t$$ is here the attention output for token $$t$$, and $$h_t$$ is its hidden state. The curly brackets hold a set, and the upright line inside reads "for which". So the set holds the stored entries $$c_s$$ for which the score is among the $$k$$ largest. $$I_{t,:}$$ means all the scores of token $$t$$.

**Where it comes from.** The two lines are equations 1 and 2 of [the V3.2 report](https://arxiv.org/abs/2512.02556). ReLU is a choice there, made for speed. A top-k has no useful slope, because a small move of a score changes nothing until the order flips. So the indexer gets its own loss, equation 3 of the report:

$$
\mathcal{L}^{I} = \sum_{t} \mathbb{D}_{KL}\big[\,p_{t,:}\ \|\ \mathrm{Softmax}(I_{t,:})\,\big]
$$

$$p_{t,:}$$ holds the true attention shares of token $$t$$, added over all heads and scaled to a sum of 1. $$\mathbb{D}_{KL}$$ is the distance between two lists of shares, which [rung 14](#the-kl-term) builds. In words: the indexer's shares must come close to the shares of full attention. For the toy scores 6, 2 and 3, softmax gives A, B and C the shares 0.936, 0.017 and 0.047. If the true shares were 0.9, 0.02 and 0.08, the distance would be 0.011.

That line is for a short warm-up of 1,000 steps, in which the model still uses full attention and only the indexer learns. In the long second stage the model reads only the kept tokens. Then the same distance is taken over the kept set $$S_t$$ alone, equation 4 of the report:

$$
\mathcal{L}^{I} = \sum_{t} \mathbb{D}_{KL}\big[\,p_{t,S_t}\ \|\ \mathrm{Softmax}(I_{t,S_t})\,\big]
$$

In the toy the kept set is A and C, with the scores 6 and 3, and softmax gives them 0.953 and 0.047. In both stages this loss trains only the indexer. The rest of the model learns from the language loss alone.

### The new cost

A query at position $$t$$ now reads $$t$$ tokens while $$t$$ is small, and never more than $$k$$:

$$
P_{\text{sparse}}(L) = \sum_{t=1}^{L} \min(t, k) = \frac{k\,(k+1)}{2} + (L - k)\,k \qquad \text{for } L > k
$$

$$\min(t, k)$$ is the smaller of the two numbers. The first $$k$$ queries make the same pairs as before, which is the formula of rung 6. Each of the other $$L - k$$ queries makes exactly $$k$$ pairs. So for a long text the count grows with $$L$$, not with $$L^2$$.

{{SK:d10_pairs|In short: with 8 tokens, plain attention makes 36 pairs. If each token reads at most 2 tokens, it makes 15. The filled triangle becomes at most two cells in each row.}}

For $$L = 8$$ and $$k = 2$$: $$2 \times 3 / 2 + 6 \times 2 = 3 + 12 = 15$$ pairs, against 36.

**Why DeepSeek needs it.** Long texts are where the price of a token comes from. V3.2 uses $$k = 2{,}048$$ ([the page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md)). At $$L = 131{,}072$$:

$$
\frac{2{,}048 \times 2{,}049}{2} + 129{,}024 \times 2{,}048 = 2{,}098{,}176 + 264{,}241{,}152 = 266{,}339{,}328
$$

That is 32.3 times fewer pairs for the main attention than the 8,590,000,128 of rung 6.

It is not free. The indexer still scores every pair, so its part still grows with $$L^2$$. But one of its pairs costs $$64 \times 128 = 8{,}192$$ multiply-adds (64 heads of 128 numbers), against 139,264 for the main attention. That is 17 times less. For one new token at 128K the two parts are:

$$
\underbrace{2 \times 61 \times 8{,}192 \times 131{,}072}_{\text{indexer: } 131.0 \text{ billion}} + \underbrace{2 \times 61 \times 139{,}264 \times 2{,}048}_{\text{main attention: } 34.8 \text{ billion}} = 165.8 \text{ billion FLOPs}
$$

Plain attention needed 2,226.9 billion, so the attention of this one token is 13.4 times cheaper. This is not the same comparison as the 32.3 above, which counts the pairs of a whole prompt and leaves the indexer out. The rest of the model costs the same as before. These counts are ours, from the config; the sparse attention page prints the whole table.

### Where it starts to pay

There is a length below which the trick does not pay. When plain attention reads a whole prompt at once, it can use a cheaper form that costs 40,960 multiply-adds for a pair. Sparse attention pays 8,192 for each pair it scores, plus 139,264 for each of the 2,048 it keeps. Set the two costs for a query at position $$t$$ equal and solve:

$$
40{,}960\,t = 8{,}192\,t + 139{,}264 \times 2{,}048 \quad\Longrightarrow\quad t = \frac{285{,}212{,}672}{32{,}768} = 8{,}704
$$

The step in the middle takes $$8{,}192\,t$$ from both sides, which leaves $$32{,}768\,t$$ on the left. So a query at a position below 8,704 is cheaper with plain attention. A whole prompt also contains all those early queries, so it starts to win later, at 16,315 tokens by the count of the sparse attention page.

### Store fewer entries

V3.2 reads fewer tokens but still stores them all. V4 stores one entry for every $$m$$ tokens ([the page on V4](deepseek-6-v4-and-v4-1.md)). Let $$e$$ now be a size in bytes. An entry of $$e$$ bytes for every $$m$$ tokens costs $$e / m$$ bytes for each token:

$$
\text{bytes for each token} = \sum_{\text{layers}} \frac{e_{\text{main}} + e_{\text{indexer}}}{m}
$$

$$e_{\text{main}}$$ is the size of an entry of the main attention and $$e_{\text{indexer}}$$ the size of its indexer key. A toy layer with an entry of 100 bytes for every 4 tokens costs 25 bytes for each token. For V4-Flash, 21 layers store 584 + 68 bytes for every 4 tokens, and 20 layers store 584 bytes for every 128:

$$
\frac{21 \times (584 + 68)}{4} + \frac{20 \times 584}{128} = 3{,}423 + 91.25 = 3{,}514.25
$$

DeepSeek prints 3,514 bytes for V4-Flash. This is the part that grows with the text. Each layer also keeps full entries for the last 128 tokens, a fixed amount. Compare the 70,272 of [rung 7](#bytes-for-each-token). The general line is ours; it only counts what is stored.

## What you have now

> [!TAKEAWAYS]
> - **Multi-token prediction** adds a second cross-entropy with a weight of 0.3, later 0.1.
> - **RMSNorm** divides a vector by its root mean square, so two vectors of different sizes can be put side by side.
> - **Rounding** leaves an error of at most half a step, inside the range of the grid. For FP8 that is at most 1/16 of the number, if the scaled number lies between $$2^{-6}$$ and 448. Smaller numbers can lose more.
> - One large number in a group spoils the scale of the whole group. So V3 keeps its groups small.
> - **Top-k** attention turns about $$L^2$$ pairs into about $$L \times k$$: 32.3 times fewer for the main attention at 128K.
> - The indexer still scores every pair. With it, the attention for one new token at 128K gets 13.4 times cheaper.

**Next:** [the maths of learning to reason](deepseek-the-maths-of-learning-to-reason.md) builds the policy gradient and the advantage.

## References

1. DeepSeek-AI. [*DeepSeek-V3 Technical Report*](https://arxiv.org/abs/2412.19437). 2024. Equations 21 to 25, multi-token prediction, and §3.3.2, FP8.
2. F. Gloeckle et al. [*Better & Faster Large Language Models via Multi-token Prediction*](https://arxiv.org/abs/2404.19737). 2024.
3. B. Zhang, R. Sennrich. [*Root Mean Square Layer Normalization*](https://arxiv.org/abs/1910.07467). 2019. Equation 4.
4. P. Micikevicius et al. [*FP8 Formats for Deep Learning*](https://arxiv.org/abs/2209.05433). 2022. Table 1.
5. B. Rouhani et al. [*Microscaling Data Formats for Deep Learning*](https://arxiv.org/abs/2310.10537). 2023. MXFP4.
6. DeepSeek-AI. [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556). 2025. Equations 1 to 3, the lightning indexer and top-k selection.

<!--PAGE
slug: deepseek-the-maths-of-learning-to-reason
title: "The Maths of Learning to Reason"
description: "Why a single reward can train a model: the expected reward, the policy gradient, the baseline and the advantage of GRPO, each derived and worked by hand."
-->

A model writes 16 answers to one maths question. A program marks each one right or wrong. From those 16 marks alone, training must decide how to change billions of weights. This page shows the arithmetic that does it, down to the last sign.

This is the fifth of six maths pages. [The first](deepseek-10-the-maths-from-zero.md) and [the second](deepseek-the-maths-of-one-training-step.md) built the tools. [The third](deepseek-the-maths-of-the-model.md) and [the fourth](deepseek-the-maths-of-saving-work.md) used them inside the model. Five tools come back here, so here they are in one place:

| Tool | In one line | Example |
|---|---|---|
| Softmax | scores become shares that add up to 1 | $$(2, 1, 0)$$ gives $$(0.665, 0.245, 0.090)$$ |
| Logarithm | $$\ln$$ undoes $$e$$ to a power; the log of a product is a sum of logs | $$\ln 0.5 = -0.693$$, $$\ln 0.2 = -1.609$$, $$\ln 0.1 = -2.303$$ |
| Slope | the change of the output for a small change of the input; the slope of $$\ln x$$ is $$1 / x$$ | at $$x = 2$$: 0.5 |
| Three slope rules | a sum: add the slopes; a fixed factor stays in front; one function inside another: multiply the two slopes | $$5x^2$$ has the slope $$5 \times 2x$$ |
| Training step | move each weight a little against the slope of the loss | $$w \leftarrow w - \eta \times \text{slope}$$ |

{{SK:d10_loop|In short: one round of learning from rewards. The model writes a group of answers, a program scores them, each answer is compared with its group, and the weights take one step. Then the round starts again.}}

## Rung 12: the policy gradient

Pre-training has the right next token at every position. Reasoning has no such thing. The model writes a long answer, and at the end a program says "right" or "wrong". The training rule must work with that one number, the **reward**. In the words of reinforcement learning, the model is the **policy**, written $$\pi_\theta$$. The letter $$\pi$$ (pi) is only a name here, and $$\theta$$ (theta) stands for all the weights.

The idea is short: raise the probability of what was rewarded. The maths has to say by how much, and for which weights.

Start with what we want to be large, the **expected reward**. It is a weighted sum: each possible answer's reward, weighted by the probability that the model writes it.

$$
J(\theta) = \sum_{a} \pi_\theta(a)\, r(a)
$$

$$a$$ runs over all possible answers. $$\pi_\theta(a)$$ is the probability of answer $$a$$, and $$r(a)$$ is its reward. Papers also write this sum as $$\mathbb{E}[r]$$, "the expected value of $$r$$".

> [!DEFINITION] Expected value
> The mean of a random number in the long run: each possible value, times its probability, all added up. A fair die shows 1 to 6 with a probability of $$1/6$$ each, so its expected value is $$21 / 6 = 3.5$$. No single throw shows 3.5, but the mean of many throws comes close to it.

By hand, with three possible answers that have the scores $$(2, 1, 0)$$ and so the shares $$(0.665, 0.245, 0.090)$$. Only answer 2 is right, so the rewards are $$(0, 1, 0)$$:

$$
J = 0.665 \times 0 + 0.245 \times 1 + 0.090 \times 0 = 0.245
$$

The model is right about one time in four. We want the slope of $$J$$ for each weight, so that a step can raise it. The step has a plus sign this time, because here larger is better.

The rewards do not depend on the weights; only the probabilities do. So each $$r(a)$$ is a fixed factor, and the slope of $$J$$ needs only the slope of each $$\pi_\theta(a)$$. One rule does the work. The slope of $$\ln x$$ is $$1 / x$$. So, by the chain rule, the slope of $$\ln \pi$$ is the slope of $$\pi$$ divided by $$\pi$$. Multiply both sides by $$\pi$$:

$$
\nabla_\theta\, \pi_\theta(a) = \pi_\theta(a)\; \nabla_\theta \ln \pi_\theta(a)
$$

The sign $$\nabla_\theta$$ (nabla) means "the slope for each weight", the gradient. This step is often called the log trick. Now take the slope of $$J$$ term by term. Each reward stays in front, and the line above replaces each slope of $$\pi$$:

$$
\nabla_\theta J = \sum_{a} \pi_\theta(a)\; r(a)\; \nabla_\theta \ln \pi_\theta(a)
$$

Look at its shape. It is again a weighted sum over answers with the probabilities as weights. That is why the trick is worth it. A sum of that shape can be estimated without a list of all answers: let the model write some answers, and average. An answer with the probability 0.245 comes up in 24.5% of the samples, so the average gives it the right weight with no extra work. In 1,000 samples of the toy, answer 2 comes up about 245 times. With $$G$$ sampled answers $$o_1$$ to $$o_G$$:

$$
\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} r_i \; \nabla_\theta \ln \pi_\theta(o_i)
$$

This is the **policy gradient**. $$o_i$$ is sampled answer $$i$$ and $$r_i$$ is its reward. The sign $$\approx$$ means "about equal": the average of a sample, not the exact sum.

Read it next to the cross-entropy loss. Cross-entropy training raises $$\ln$$ of the share of the right token. This rule raises $$\ln$$ of the probability of the model's own answer, and multiplies the push by the reward. A reward of 0 means no push. A large reward means a strong one.

One special case is worth a look. Let every reward be 0 or 1. Then the rule keeps the right answers, drops the wrong ones, and trains on the right ones as if they were a textbook. So the plain policy gradient with such rewards is ordinary training on the model's own good answers. What it lacks is a way to say "not like this". The baseline below adds that.

### An answer is many tokens

The probability of an answer is the product of the probabilities of its tokens. The log of a product is a sum of logs:

$$
\ln \pi_\theta(o_i) = \sum_{t=1}^{|o_i|} \ln \pi_\theta(o_{i,t} \mid q, o_{i,<t})
$$

$$|o_i|$$ is the number of tokens in the answer, and $$o_{i,t}$$ is token $$t$$ of it. The upright line reads "given". So each term is the probability of one token, given the question $$q$$ and the tokens before it, $$o_{i,<t}$$.

Why do the probabilities multiply? Take two tokens with probabilities 0.5 and 0.2. Of 100 tries, 50 begin with the first token. One fifth of those 50 go on with the second, which leaves 10. So the answer has the probability $$0.5 \times 0.2 = 0.1$$. And $$-0.693 - 1.609 = -2.302$$, which is $$\ln 0.1$$ up to rounding.

The slope of a sum is the sum of the slopes. So the slope for the whole answer splits into one slope for each token, and each of them is multiplied by the same reward. One reward at the end pushes on every token of the answer: on the good steps and on the lucky ones alike. With many answers the luck averages out.

### Check the toy

[Rung 5](#the-slope-of-the-loss) found the slope of $$\ln p_a$$ for score $$j$$ of a softmax. It is $$y_j - p_j$$, where $$y_j$$ is 1 for $$j = a$$ and 0 for the others. Put that into the exact sum over answers:

$$
\frac{\partial J}{\partial z_j} = \sum_{a} p_a\, r_a\, (y_j - p_j) = p_j\, r_j - p_j \sum_{a} p_a\, r_a = p_j\,(r_j - J)
$$

The middle step splits the bracket. The part with $$y_j$$ is 0 for every answer but $$a = j$$, so it leaves one term, $$p_j r_j$$. The part with $$p_j$$ holds the sum that defines $$J$$. With the numbers of the toy:

$$
\big(0.665 \times (0 - 0.245),\ \ 0.245 \times (1 - 0.245),\ \ 0.090 \times (0 - 0.245)\big) = (-0.163,\ +0.185,\ -0.022)
$$

Our script measures the same three slopes with small moves. One step up with $$\eta = 1$$ changes the scores to $$(1.837, 1.185, -0.022)$$. The shares become $$(0.596, 0.311, 0.093)$$ and the expected reward rises from 0.245 to 0.311.

### The baseline

One fact makes the next rung possible. Take any fixed number $$b$$ away from every reward, and the average push stays the same.

The reason is that the shares always add up to 1. A sum that never changes has the slope 0. Use the log trick backwards on the part with $$b$$:

$$
\sum_{a} \pi_\theta(a)\; b\; \nabla_\theta \ln \pi_\theta(a) = b \sum_{a} \nabla_\theta\, \pi_\theta(a) = b\; \nabla_\theta \sum_{a} \pi_\theta(a) = b\; \nabla_\theta\, 1 = 0
$$

So the part with $$b$$ adds nothing on average, whatever $$b$$ is. In the toy, the sum over answers of $$p_a\,(y_j - p_j)$$ is $$p_j - p_j = 0$$ for every score. Therefore

$$
\nabla_\theta J \approx \frac{1}{G} \sum_{i=1}^{G} (r_i - b) \; \nabla_\theta \ln \pi_\theta(o_i)
$$

has the same average as before. What changes is the noise. With rewards of 0 and 1, a sampled wrong answer gives no push of its own under the plain rule. It goes down only when a right answer is sampled and takes share from it. With $$b$$ between the two rewards, a wrong answer gets a negative number and is pushed down directly, and a right one is pushed up. The number $$b$$ is the **baseline**.

The toy shows how much noise goes away. Look at the push on the score of answer 2 from one sample. Without a baseline it is 0.755 when answer 2 is sampled, and 0 when it is not. With $$b = 0.245$$ it is 0.570 or 0.060. The mean is 0.185 both times. But the two values now lie closer together: the mean squared distance from 0.185 falls from 0.105 to 0.048. Less noise means fewer samples for the same step.

That is not true for every baseline. If the model is already right 90% of the time, the same choice makes this one push noisier: 0.0576 in place of 0.0009. Only the average is safe with any $$b$$.

**Where it comes from.** The rule is from [Williams (1992)](https://link.springer.com/article/10.1007/BF00992696), who called it REINFORCE. Theorem 1 there already has the baseline, and equation 11 already has one reward at the end of many steps. The derivation here is the standard one, written for a list of answers. The numbers of the toy are ours.

**Why DeepSeek needs it.** A checker that says "right" or "wrong" is a program. It has no slope, so the chain rule cannot pass through it. The policy gradient never needs the slope of the reward. That is what lets R1 learn from a plain answer check. The older method, PPO, gets its baseline from a learned predictor of the reward, often a second network. GRPO uses the mean reward of a group of answers to the same question ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)). That is the next rung.

## Rung 13: the advantage

A reward says how good an answer was. It does not say how good it was **for this question**. One right answer among fifteen wrong ones is a find. If all sixteen are right, none of them stands out, and the reward says nothing about which to prefer. GRPO compares each answer with its group:

$$
\hat{A}_i = \frac{r_i - \operatorname{mean}(r_1, \ldots, r_G)}{\operatorname{std}(r_1, \ldots, r_G)}
$$

$$\hat{A}_i$$ is the **advantage** of answer $$i$$. $$r_i$$ is its reward, and $$G$$ is the size of the group: the number of answers sampled for one question. The top of the fraction is the reward minus the baseline of rung 12, with the group's mean as the baseline. The bottom is the **standard deviation**, which needs its own small ladder.

> [!DEFINITION] Mean and standard deviation
> The **mean** is the sum of the numbers divided by how many there are. The **standard deviation** (std) is the typical distance of the numbers from their mean. To get it: take each number's distance from the mean, square it, take the mean of the squares, and take the square root.

$$
\operatorname{mean} = \frac{1}{G}\sum_{i=1}^{G} r_i, \qquad \operatorname{std} = \sqrt{\frac{1}{G}\sum_{i=1}^{G} \big(r_i - \operatorname{mean}\big)^2}
$$

By hand, with the group of the R1 page: four answers to "What is 7 × 8?" with rewards 2, 1, 1 and 0. An answer gets 1 point if the right result stands in the box it was told to use, and 1 point for the right format. Answer 4 says 56 with no box and no format, so it gets 0.

| Answer | Reward $$r_i$$ | $$r_i - \text{mean}$$ | squared | Advantage |
|---|---|---|---|---|
| 1 | 2 | $$+1$$ | 1 | $$+1.414$$ |
| 2 | 1 | 0 | 0 | 0 |
| 3 | 1 | 0 | 0 | 0 |
| 4 | 0 | $$-1$$ | 1 | $$-1.414$$ |

The mean is $$(2 + 1 + 1 + 0) / 4 = 1$$. The squares add up to 2, and their mean is 0.5. The standard deviation is $$\sqrt{0.5} = 0.7071$$, because $$0.7071 \times 0.7071 = 0.5$$. So answer 1 gets $$(2 - 1) / 0.7071 = +1.414$$ and answer 4 gets $$-1.414$$. The two in the middle get 0: they are exactly as good as the group, so the reward gives them no push.

{{SK:d10_seesaw|In short: put the four rewards 2, 1, 1 and 0 on a beam. It balances at the mean, 1. The advantage is the distance from that point, measured in units of the spread, 0.707.}}

Two things always hold, and both are worth a check. First, the advantages of a group add up to 0. The distances add up to the sum of the rewards minus $$G$$ times the mean, and those two are equal. Second, the division by the std removes the unit of the reward. Multiply every reward by 10, to 20, 10, 10 and 0. The mean is 10, the std is 7.071, and the advantages are again $$+1.414$$, 0, 0 and $$-1.414$$. The factor 10 stands above and below the line, and it cancels.

**Why divide at all?** The mean is needed, but the division is a choice. It keeps the size of a training step the same for every kind of reward: a score from 0 to 1, or a score from 0 to 100. Without it, the learning rate would have to be set again for each kind. The price is that the step no longer sees how large the difference was. The groups 2, 1, 1, 0 and 20, 10, 10, 0 push equally hard, and so do 1, 0 and 0.51, 0.49. A reader could make the other choice, and later work did, as the end of this rung tells.

### When every reward is 0 or 1

With rewards of 0 and 1 the formula gets very short. Let $$p$$ be the part of the group that is right. The mean is then $$p$$. A right answer lies $$1 - p$$ above it, and a wrong one lies $$p$$ below it. The mean of the squares weighs the two cases by how often they occur:

$$
\operatorname{std}^2 = p\,(1 - p)^2 + (1 - p)\,p^2 = p\,(1 - p)\,\big[(1 - p) + p\big] = p\,(1 - p)
$$

Now divide the two distances by the std, $$\sqrt{p\,(1 - p)}$$:

$$
\hat{A}_{\text{right}} = \frac{1 - p}{\sqrt{p\,(1 - p)}} = \sqrt{\frac{1 - p}{p}}, \qquad \hat{A}_{\text{wrong}} = -\sqrt{\frac{p}{1 - p}}
$$

One right answer among 16 gets $$\sqrt{15} = +3.873$$, and each of the 15 wrong ones gets $$-0.258$$. With 8 right and 8 wrong, everyone gets $$+1$$ or $$-1$$. With 15 right, each gets only $$+0.258$$, and the one wrong answer gets $$-3.873$$. So the rare case always gets the strong push.

The group of [the R1 paper pages](/papers/deepseek-r1/part-2-grpo) is even shorter. Rewards 1, 0, 0 and 1 have the mean 0.5 and the std 0.5, so the advantages are $$+1$$, $$-1$$, $$-1$$ and $$+1$$.

One case needs care. If all answers get the same reward, the mean equals each reward and the std is 0. The fraction would be 0 divided by 0. Real code adds a tiny number to the bottom, and all advantages come out as 0. A question that the model always gets right, or always gets wrong, gives no push from the reward. The KL term of [rung 14](#the-kl-term) can still act.

{{SCENE:ds_p10_advantage|Four bars are the rewards of four answers, and a flat sheet marks their mean. Change one reward and the sheet moves: with rewards 2, 1, 1 and 0 it lies at 1 and the advantages are +1.414, 0, 0 and -1.414. With 2, 0, 0 and 0 it drops to 0.5 and the one good answer gets +1.732.}}

### The mean contains the answer itself

Rung 12 allowed any **fixed** number as a baseline. The group mean is not quite fixed for answer $$i$$, because $$r_i$$ is one of the numbers in it. Split the mean into that part and the rest:

$$
r_i - \operatorname{mean} = \Big(1 - \frac{1}{G}\Big)\, r_i \;-\; \frac{1}{G}\sum_{k \ne i} r_k
$$

The sign $$k \ne i$$ means "all answers but $$i$$". Check it for answer 1 of the group 2, 1, 1, 0: $$\frac{3}{4} \times 2 - \frac{1}{4} \times (1 + 1 + 0) = 1.5 - 0.5 = 1$$. That is the $$+1$$ of the table.

The other answers were sampled on their own. So for answer $$i$$ their rewards act like a fixed number, and by rung 12 they change nothing on average. What stays is $$r_i$$ times this factor:

$$
1 - \frac{1}{G} = \frac{G - 1}{G}
$$

So the average push has the right direction, but only $$(G-1)/G$$ of the exact size. For $$G = 4$$ that is three quarters. Our script goes through all 81 groups of four that the toy of rung 12 can give, each weighted by its probability. The push on the score of answer 2 comes out as 0.139, which is three quarters of 0.185. For 16 answers the factor is $$15/16$$, close to 1. This counts the subtraction only.

The division by the std changes the push once more. A group where nearly all answers are right, or nearly all are wrong, has a small std, so its pushes grow. Very easy and very hard questions then weigh more than the rest. Liu et al. (2025) call this a difficulty bias.

### One full round by hand

Now put rungs 12 and 13 together on the toy. The scores are $$(2, 1, 0)$$, the shares are $$(0.665, 0.245, 0.090)$$, and only answer 2 is right. The model writes a group of four, and the draws are answer 1, answer 2, answer 1 and answer 3.

The rewards are 0, 1, 0 and 0. Their mean is 0.25 and their std is $$\sqrt{0.25 \times 0.75} = 0.433$$. So the one right draw has the advantage $$0.75 / 0.433 = +1.732$$. The three wrong ones have $$-0.25 / 0.433 = -0.577$$ each.

The push on score $$j$$ is the policy gradient with the advantage in the place of the reward. Write $$y_{i,j}$$ for 1 if draw $$i$$ is answer $$j$$, and 0 if not:

$$
\frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\,(y_{i,j} - p_j) = \frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\, y_{i,j} - \frac{p_j}{G} \sum_{i=1}^{G} \hat{A}_i = \frac{1}{G} \sum_{i=1}^{G} \hat{A}_i\, y_{i,j}
$$

The part with $$p_j$$ disappears, because the advantages of a group add up to 0. So the rule is short: the push on an answer is the sum of the advantages of its draws, divided by $$G$$.

| Answer | Drawn | Sum of its advantages | Push | New score |
|---|---|---|---|---|
| 1 | twice | $$-1.155$$ | $$-0.289$$ | 1.711 |
| 2 | once | $$+1.732$$ | $$+0.433$$ | 1.433 |
| 3 | once | $$-0.577$$ | $$-0.144$$ | $$-0.144$$ |

The new scores use a learning rate of 1. They give the shares 0.523, 0.396 and 0.082. The model is now right in 39.6% of its tries, up from 24.5%. The signs of the three pushes are those of the exact slopes in rung 12, $$-0.163$$, $$+0.185$$ and $$-0.022$$. The sizes differ, because four draws are a small sample and the std changed the scale.

In a real model nobody sets the scores by hand. Each push goes back through the matrices to the weights, by the chain rule of [rung 5](#from-the-scores-back-to-the-weights). There one step changes the scores of many other questions too. That is a risk, and it is also the hope: what helps on one problem may help on the next.

### When a group teaches nothing

Suppose all four draws had been wrong. Then every reward is 0, every advantage is 0, and the round is wasted. How often does that happen? Let $$p$$ be the chance that one answer is right. The draws do not depend on each other, so the chances multiply. The group is silent if all $$G$$ are right or all $$G$$ are wrong:

$$
\text{chance of a silent group} = p^{G} + (1 - p)^{G}
$$

In the toy, with $$p = 0.245$$ and $$G = 4$$, that is $$0.004 + 0.325 = 0.329$$. One group in three teaches nothing. With $$G = 16$$ it is only 0.011.

For a hard question the picture changes. Let the model be right once in 100 tries, $$p = 0.01$$. Then 85% of the groups of 16 are silent, and 53% of the groups of 64. So groups must be large, and questions must not be far too hard for the model. The same holds at the other end: a question that the model always gets right teaches nothing more. The most useful questions are the ones it gets right some of the time.

**Where it comes from.** The formula stands in §4.1.2 of [the DeepSeekMath paper](https://arxiv.org/abs/2402.03300), which introduced GRPO in 2024; the box below shows it. The standard deviation got its name from Karl Pearson [in 1893](https://mathshistory.st-andrews.ac.uk/Biographies/Pearson/). The two short formulas for 0 and 1, the factor $$(G - 1) / G$$ and the silent group are our own steps.

**Why DeepSeek needs it.** The group mean costs nothing extra, because the answers are there already. PPO must also learn to predict the reward, to get its baseline. For language models that is often a second network, as large as the model. DeepSeekMath used groups of $$G = 64$$ answers, and R1-Zero used 16 ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md), [the specialised models](deepseek-8-the-specialised-models.md)). Every token of answer $$i$$ gets the same $$\hat{A}_i$$. That is why the full equation writes $$\hat{A}_{i,t}$$ with a token label. The R1 page also tells how V3.2 later dropped the division by the std.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![DeepSeekMath page 14: equation 4, the estimator of the KL divergence, then outcome supervision, where the rewards of the group are normalized by subtracting the group average and dividing by the group standard deviation, and the advantage of every token is set to the normalized reward](/img/deepseek/papers/p10-grpo-adv.png)](/img/deepseek/papers/p10-grpo-adv.png)
>
> **What it says:** the rewards "are normalized by subtracting the group average and dividing by the group standard deviation". Outcome supervision then "sets the advantages" of all tokens in the output "as the normalized reward".
>
> **What it means:**
>
> This is the equation of this rung, in words. "Normalized" names the two steps: move the mean to 0, then make the spread 1. "Outcome supervision" means the reward comes once, at the end of the answer, and every token of that answer receives the same number.
>
> The top of the excerpt is equation 4, the short form of the KL term that [rung 14](#the-kl-term) works by hand.
>
> The paper does not say whether the std divides by $$G$$ or by $$G - 1$$. We divide by $$G$$, as the R1 page does. With $$G - 1$$ the group above would get $$\pm 1.225$$ in place of $$\pm 1.414$$. The signs and the order do not change.

## What you have now

> [!TAKEAWAYS]
> - The **expected reward** is a weighted sum of rewards. Its slope is the reward times the slope of $$\ln$$ of the answer's probability, averaged over sampled answers.
> - So the **policy gradient** is cross-entropy training on the model's own answers, with each push multiplied by a reward.
> - A **baseline** can be taken from every reward without a change in the average push. A good one lowers the noise, and wrong answers are then pushed down directly.
> - The **advantage** is the reward minus the group mean, divided by the group std. Rewards 2, 1, 1, 0 give $$+1.414$$, 0, 0, $$-1.414$$.
> - With rewards of 0 and 1, the rare case gets the strong push: one right answer among 16 gets $$+3.873$$.
> - The push on an answer is the sum of the advantages of its draws, divided by $$G$$. A group with equal rewards gives no push at all.
> - The group mean contains the answer's own reward, so the average push is $$(G-1)/G$$ of the exact one, before the division by the std.

**Next:** [the maths of the GRPO objective](deepseek-the-maths-of-the-grpo-objective.md) adds the ratio, the clip and the KL term, and computes the whole line.

## References

1. R. J. Williams. [*Simple statistical gradient-following algorithms for connectionist reinforcement learning*](https://link.springer.com/article/10.1007/BF00992696). Machine Learning, 1992. The policy gradient.
2. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. §4.1, GRPO and its advantage.
3. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The group size of R1-Zero.
4. Z. Liu et al. [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783). 2025. The difficulty bias of GRPO.

<!--PAGE
slug: deepseek-the-maths-of-the-grpo-objective
title: "The Maths of the GRPO Objective"
description: "The probability ratio, the clip and the KL term, each derived, then the full GRPO objective by hand, and what Pass@K and a majority vote really measure."
-->

The first maths page opened with one heavy line, the GRPO objective as the DeepSeekMath paper prints it. R1-Zero was trained with a close relative. This page builds its last three pieces and then computes the whole line for a group of four answers. The result is 0.123.

This is the last of six maths pages. [The one before](deepseek-the-maths-of-learning-to-reason.md) turned a reward into a push. The model should make its good answers more likely, and "good" means better than the rest of the group. In the running example, four answers with the rewards 2, 1, 1 and 0 have the advantages $$+1.414$$, 0, 0 and $$-1.414$$. The slope rules come from [the second page](deepseek-the-maths-of-one-training-step.md).

## Rung 14: the ratio, the clip and the KL term

The policy gradient of [rung 12](#rung-12-the-policy-gradient) has a hidden condition. The answers must come from the model **as it is now**. But long answers are costly to sample, so the method lets one group serve for more than one step. After the first step the model has changed, and the answers come from a slightly older model. Three small tools deal with that: the ratio corrects for it token by token, and the clip and the KL term discourage large changes.

### The ratio

Take one token of a sampled answer. The old model, the one that sampled it, gave it a probability. The model being trained gives it another. Their quotient is the **probability ratio**:

$$
\rho_{i,t} = \frac{\pi_\theta(o_{i,t}\mid q, o_{i,<t})}{\pi_{\theta_{old}}(o_{i,t}\mid q, o_{i,<t})}
$$

$$\rho$$ is the Greek letter rho. The top is the probability of token $$t$$ of answer $$i$$ under the weights $$\theta$$ that are being trained. The bottom is the same under $$\theta_{old}$$, the weights at sampling time. The conditions after the upright line are those of rung 12.

By hand: the old model gave a token 0.30 and the new one gives it 0.33. The ratio is $$0.33 / 0.30 = 1.1$$. The token is now 10% more likely. A ratio of 1 means "no change yet", and that is where each round of training starts.

Why is a ratio the right correction? Suppose we want the expected reward of the new model, but we hold samples from the old one. Multiply and divide each term by the old probability, which changes nothing:

$$
\sum_{a} \pi_\theta(a)\, r(a) = \sum_{a} \pi_{\theta_{old}}(a) \, \frac{\pi_\theta(a)}{\pi_{\theta_{old}}(a)}\, r(a)
$$

The right side is an average over answers of the old model. Each reward is multiplied by the ratio, and the average is exactly the expected reward of the new model. In the toy of rung 12, the share of the one right answer went from 0.245 to 0.311. The old model writes it in 24.5% of the samples, each counts $$0.311 / 0.245$$ times, and the result is 0.311. This is called **importance sampling**.

Why can a ratio replace the logarithm of rung 12? Because at the start, where $$\rho = 1$$, the two have the same slope. The bottom of $$\rho$$ is fixed, so the slope of $$\rho$$ is the slope of the top divided by the bottom. At $$\rho = 1$$ the bottom equals the top. So this is the slope of $$\pi$$ divided by $$\pi$$, which is the slope of $$\ln \pi$$.

So "make $$\rho \hat{A}$$ large" starts as the policy gradient, with the advantage in the place of the reward. After the first steps it is an approximation. The ratio corrects the probability of one token, but the older model also wrote all the tokens before it.

### The clip

Left alone, that rule would reward every further rise of a good token's ratio, on the word of one old group. A token that had 0.01 could go up to a ratio of 100. The **clip** stops the credit at a fixed distance from 1:

$$
\operatorname{clip}(\rho,\ 1-\varepsilon,\ 1+\varepsilon) = \begin{cases} 1-\varepsilon & \rho < 1-\varepsilon \\ \rho & 1-\varepsilon \le \rho \le 1+\varepsilon \\ 1+\varepsilon & \rho > 1+\varepsilon \end{cases}
$$

$$\varepsilon$$ (epsilon) is a small number such as 0.2. Read the brace line by line: the value on the left counts when the condition on the right holds. So the clip returns $$\rho$$ when it lies between 0.8 and 1.2, and the nearer end when it does not. Then the objective for one token takes the smaller of two products:

$$
\min\big[\rho\,\hat{A},\ \operatorname{clip}(\rho, 1-\varepsilon, 1+\varepsilon)\,\hat{A}\big]
$$

By hand with $$\varepsilon = 0.2$$ and the advantage $$+1.414$$ of rung 13. At $$\rho = 1.1$$ both products are $$1.1 \times 1.414 = 1.556$$. At $$\rho = 1.5$$ the first is 2.121, the clipped one is $$1.2 \times 1.414 = 1.697$$, and the min takes 1.697. More push earns nothing more, so the slope is 0 and the push stops.

Now a bad token, with advantage $$-1.414$$. At $$\rho = 0.5$$ the first product is $$-0.707$$ and the clipped one is $$0.8 \times (-1.414) = -1.131$$. The min takes $$-1.131$$: no more credit for pushing it down past 0.8.

But at $$\rho = 1.5$$ a bad token has become **more** likely. The products are $$-2.121$$ and $$-1.697$$, and the min takes $$-2.121$$. A mistake keeps its full price. That is the job of the min: the result is never better than the plain product, so the clip can only take credit away.

| Ratio $$\rho$$ | $$\hat{A} = +1.414$$ | $$\hat{A} = -1.414$$ |
|---|---|---|
| 0.50 | $$+0.707$$ | $$-1.131$$ |
| 0.80 | $$+1.131$$ | $$-1.131$$ |
| 1.00 | $$+1.414$$ | $$-1.414$$ |
| 1.10 | $$+1.556$$ | $$-1.556$$ |
| 1.20 | $$+1.697$$ | $$-1.697$$ |
| 1.50 | $$+1.697$$ | $$-2.121$$ |
| 2.00 | $$+1.697$$ | $$-2.828$$ |

{{SCENE:ds_p10_clip|A surface shows the clipped objective for every ratio and every advantage. For a good token it rises with the ratio and goes flat at 1 plus epsilon: with epsilon 0.2 and advantage +1.414 it stops at 1.697. For a bad token it is flat below 1 minus epsilon, at -1.131, and keeps falling above it.}}

**The clip is not a wall.** It takes away the reward for going further, and that is all it does. All tokens share the same weights, so a push on one token can carry another one far past 1.2. Nothing in the clip pulls a good token back from there: on the flat part its slope is 0.

DeepSeekMath itself takes one update for each sampled group. Then every ratio is exactly 1, and the clip does not act at all.

### The KL term

The clip compares the model with the one that sampled the group. The last tool looks further back. A frozen copy of the model, the **reference** $$\pi_{ref}$$, stays behind, and the trained model pays for its distance from it. The distance between two lists of shares is the **KL divergence**:

$$
\mathbb{D}_{KL}\big[p\,\|\,q\big] = \sum_{x} p(x)\, \ln\frac{p(x)}{q(x)}
$$

$$p$$ and $$q$$ are two lists of shares over the same items $$x$$. For each item, take the logarithm of the quotient of the two shares, and weight it with $$p$$. The result is 0 when the lists are equal, because $$\ln 1 = 0$$, and positive when they differ. The proof comes below, together with the short form.

> [!DEFINITION] KL divergence
> A measure of how far one list of shares lies from another: the mean, weighted by the first list, of the logarithm of the quotient of the shares. It is 0 only when the two lists are the same. The order counts: the distance from $$p$$ to $$q$$ can differ from the distance from $$q$$ to $$p$$.

By hand, the example of the sparse attention page, with $$p = (0.7, 0.2, 0.1)$$ and $$q = (0.5, 0.3, 0.2)$$:

$$
0.7 \ln\tfrac{0.7}{0.5} + 0.2 \ln\tfrac{0.2}{0.3} + 0.1 \ln\tfrac{0.1}{0.2} = 0.2355 - 0.0811 - 0.0693 = 0.0851
$$

The exact sum runs over all 129,280 tokens of the vocabulary at every position. GRPO uses a form that needs the sampled token only:

$$
\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big] \approx \frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - \ln\frac{\pi_{ref}(o_{i,t})}{\pi_\theta(o_{i,t})} - 1
$$

Call the quotient $$x$$. The form is $$x - \ln x - 1$$. At $$x = 1$$ it is $$1 - 0 - 1 = 0$$. Everywhere else it is positive. The slope of $$x - \ln x - 1$$ is $$1 - 1/x$$. That is below 0 for $$x$$ below 1 and above 0 for $$x$$ above 1. So the curve falls until $$x = 1$$ and rises after it, and its lowest value is the 0 at $$x = 1$$. For $$x = 2$$ the form gives $$2 - 0.693 - 1 = 0.307$$. If the trained model gives a token 0.5 and the reference gave it 0.4, then $$x = 0.8$$ and the term is $$0.8 + 0.223 - 1 = 0.023$$.

One token's value is not the KL. The mean over many sampled tokens is. Check it on the three items above, with $$p$$ as the trained model and $$q$$ as the reference. For item 1, $$x = 0.5 / 0.7 = 0.7143$$, and the value is $$0.7143 + 0.3365 - 1 = 0.0508$$, or 0.051. The other two values are 0.095 and 0.307. A model that samples from $$p$$ meets item 1 in 70% of the cases, item 2 in 20% and item 3 in 10%:

$$
0.7 \times 0.051 + 0.2 \times 0.095 + 0.1 \times 0.307 = 0.085
$$

That is the exact KL again, 0.0851 to three places. And it is no accident. Write $$p(x)$$ and $$q(x)$$ for the two shares of one item, and take the mean of the short form over samples from $$p$$:

$$
\sum_{x} p(x) \Big( \frac{q(x)}{p(x)} - \ln\frac{q(x)}{p(x)} - 1 \Big) = \underbrace{\sum_{x} q(x)}_{1} + \sum_{x} p(x) \ln\frac{p(x)}{q(x)} - \underbrace{\sum_{x} p(x)}_{1} = \mathbb{D}_{KL}\big[p\,\|\,q\big]
$$

In the first piece $$p(x)$$ cancels. In the second, turning the fraction over changes the sign of its logarithm. Both lists add up to 1, so the 1s cancel. The line also proves the claim from above. Every value of the short form is 0 or more, so their mean, the KL, is 0 or more too. It is 0 only if every quotient is 1.

Why not use the logarithm alone, which has the same mean? Its single values jump between plus and minus: here 0.336, $$-0.405$$ and $$-0.693$$. The short form is never negative, and its values vary less when the two models are close.

The match needs samples from the trained model itself, and very many of them. A few samples give an estimate. When the group comes from a slightly older model, even the long-run mean is only close to the KL.

The **slope** does not match, even with the right samples. The reason: a change of the weights also changes which tokens are sampled, and the short form leaves that part out. Take a model with shares $$(0.9, 0.1)$$ and a reference with $$(0.1, 0.9)$$. The slope of the exact KL for the first score is 0.396, and the short form gives 0.800 on average. V3.2 repairs this. It multiplies the term by the ratio $$\rho$$ and takes the slope of the product:

$$
\rho_{i,t}\,\big(x - \ln x - 1\big)
$$

Why does that repair it? Write $$s$$ for the slope of $$\ln \pi_\theta$$ of the sampled token. The reference is fixed, so $$\ln x$$ has the slope $$-s$$, and by the log trick $$x$$ has the slope $$-x\,s$$. The bracket $$x - \ln x - 1$$ then has the slope $$(1 - x)\,s$$. That is all the plain short form gives. With the ratio in front there is a second part, because $$\rho$$ moves too. At $$\rho = 1$$ its slope is $$s$$, and the two parts add up:

$$
\underbrace{(x - \ln x - 1)\,s}_{\text{from the ratio}} + \underbrace{(1 - x)\,s}_{\text{from the bracket}} = -\ln x \; s = \ln\frac{\pi_\theta}{\pi_{ref}}\; s
$$

The last form is the policy gradient of rung 12, with $$\ln (\pi_\theta / \pi_{ref})$$ in the place of the reward. Its average is the exact slope of the KL. (The logarithm itself also moves with the weights, but that part averages to 0, like the baseline of rung 12.) In the example the average slope is then 0.396, as it should be.

The plain form has a short average too: for the score $$j$$ of a softmax it is $$p_j - q_j$$. In the example that is $$0.9 - 0.1 = 0.8$$.

### All of it together

$$
\mathcal{J}(\theta) = \frac{1}{G}\sum_{i=1}^{G}\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\Big\{\min\big[\rho_{i,t}\hat{A}_{i,t},\ \operatorname{clip}(\rho_{i,t},1-\varepsilon,1+\varepsilon)\,\hat{A}_{i,t}\big]-\beta\,\mathbb{D}_{KL}\big[\pi_\theta\,\|\,\pi_{ref}\big]\Big\}
$$

Now every piece has a rung. $$\mathcal{J}(\theta)$$ is the objective, the number that training makes larger. The inner sum with $$1 / |o_i|$$ is a mean over the tokens of answer $$i$$. Rung 12 had a plain sum there; the mean keeps a long answer from counting more than a short one. It has a price: each token of a long answer gets a smaller push. So long wrong answers are punished less for each token (Liu et al. call this a length bias). The outer sum with $$1 / G$$ is a mean over the answers of the group. Inside the braces stand the clipped product and the KL term, and $$\beta$$ (beta) is the weight of the KL term.

By hand, for the group of four of rung 13, with $$\varepsilon = 0.2$$. Start with the clipped products only.

- Answer 1 has the advantage $$+1.414$$ and two tokens, with ratios 1.1 and 1.5. The table gives 1.556 and 1.697, and their mean is 1.626.
- Answers 2 and 3 have the advantage 0. Zero times any ratio is 0.
- Answer 4 has the advantage $$-1.414$$ and one token with ratio 0.5, which gives $$-1.131$$.

$$
\frac{1.626 + 0 + 0 - 1.131}{4} = 0.124
$$

Now the KL term, with $$\beta = 0.04$$. Let every token have the value 0.023 from above. A mean of equal numbers is that number, so the whole group pays $$0.04 \times 0.023$$, about 0.0009:

$$
\mathcal{J} = 0.124 - 0.0009 = 0.123
$$

That is the line from the top of the first maths page, worked to the end.

**Where it comes from.** The whole line is equation 3 of [the DeepSeekMath paper](https://arxiv.org/abs/2402.03300). There the ratio is printed as a fraction inside the min; we write it as $$\rho$$. The ratio and the clip are equations 6 and 7 of [the PPO paper](https://arxiv.org/abs/1707.06347) (2017), which writes $$r_t$$ for the ratio.

The KL divergence is from [Kullback and Leibler (1951)](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence). Its short form is from [a note by John Schulman (2020)](http://joschu.net/blog/kl-approx.html), and DeepSeekMath prints it as equation 4. The corrected form is equation 7 of [the V3.2 report](https://arxiv.org/abs/2512.02556). The steps between these lines are ours.

The R1 paper prints a second form of this rule. It takes one ratio for the whole answer, the product of the token ratios, and clips that once. For answer 1 that ratio is $$1.1 \times 1.5 = 1.65$$, and the clipped product is $$1.2 \times 1.414 = 1.697$$ in place of 1.626. The KL term changes in the same way: its quotient is also one for the whole answer. Two tokens with $$x = 0.8$$ make $$0.8 \times 0.8 = 0.64$$, and the term is $$0.64 + 0.446 - 1 = 0.086$$, not the 0.023 of the mean. The paper does not discuss the difference. In our toy the KL part is tiny because the trained model still lies close to its reference.

**Why DeepSeek needs it.** R1-Zero, R1 and V3.2 were all trained with a form of this line. Its settings decide how far one group of answers may move the model. DeepSeekMath used $$\beta = 0.04$$. R1-Zero used a KL weight of 0.001 and replaced the reference with the newest model every 400 steps ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)). The Nature version of the R1 paper sets $$\varepsilon$$ to 10 for the first RL stage of R1, far from the usual 0.2. With that value the lower end, $$1 - 10 = -9$$, lies below any ratio. So only the upper end, 11, can act.

## Rung 15: Pass@K and majority voting

The last rung is about measuring. A model that samples can be asked the same question $$K$$ times. Two ways of scoring those $$K$$ answers tell two different stories.

**Pass@K** asks: is at least one of the $$K$$ answers right? Say one answer is right with probability $$p$$, and the answers do not depend on each other.

$$
\text{Pass@}K = 1 - (1 - p)^K
$$

Read it from the inside. $$1 - p$$ is the chance that one answer is wrong. The chance that $$K$$ independent answers are all wrong is that number multiplied by itself $$K$$ times. One minus that is the chance that at least one is right.

By hand, with $$p = 0.3$$ and $$K = 4$$: $$0.7^4 = 0.2401$$, so Pass@4 is $$1 - 0.2401 = 0.7599$$. A model that is right 30% of the time finds the answer in four tries 76% of the time. But somebody else must then know which of the four it is.

This $$p$$ belongs to one question. A test has many questions, so compute Pass@K for each question first and then take the mean. Two questions with $$p = 0$$ and $$p = 1$$ show why. Pass@2 is 0 and 1, with the mean 0.5. The mean $$p$$ of 0.5 in the formula would give 0.75.

One warning for real tests. Nobody knows $$p$$, so it must be measured from samples. Putting the measured value into the formula gives a result that is too low on average. The usual repair counts choices. Take $$n$$ samples with $$c$$ right ones, and ask how many ways of drawing $$K$$ of them hold no right one:

$$
\text{Pass@}K \approx 1 - \frac{\binom{n - c}{K}}{\binom{n}{K}}
$$

$$\binom{n}{K}$$ (say "n choose K") is the number of ways to draw $$K$$ things from $$n$$. With $$n = 4$$ samples, $$c = 2$$ right ones and $$K = 2$$ there are 6 pairs, and only 1 pair has two wrong answers. The result is $$1 - 1/6 = 0.833$$. The plain formula with $$p = 0.5$$ gives 0.75.

**Maj@K** needs no such help. It takes the answer that comes up most often. Take the smallest case: only two answers are possible, right and wrong, and $$K = 3$$. The vote is right when all three are right, or when exactly two are. Two right and one wrong can happen in 3 orders: the wrong one comes first, second or third.

$$
\text{Maj@}3 = p^3 + 3\,p^2\,(1 - p)
$$

$$p^3$$ is the chance of three right answers. $$p^2 (1 - p)$$ is the chance of one given order of two right and one wrong, and the 3 counts the orders.

{{SK:d10_votes|In short: three answers, each right with probability 0.6, can come out in 8 ways. Four of the ways have at least two right answers. Their chances are 0.216 and three times 0.144, together 0.648.}}

| $$p$$ | Pass@3 | Maj@3 |
|---|---|---|
| 0.6 | 0.936 | $$0.216 + 0.432 = 0.648$$ |
| 0.4 | 0.784 | $$0.064 + 0.288 = 0.352$$ |

Pass@K only grows with $$K$$. The vote does something else: it makes a favourite stronger. A right answer that is the favourite (0.6) wins more often than one sample would, 0.648. A right answer that is not the favourite (0.4) wins less often, 0.352.

Where does it turn? Take one single try, $$p$$, away from the vote, and factor what is left:

$$
\text{Maj@}3 - p = 3p^2 - 2p^3 - p = p\,(1 - p)\,(2p - 1)
$$

The first two factors are never negative. So the sign is the sign of $$2p - 1$$: the vote helps when $$p$$ is above one half and hurts when it is below. For $$p = 0.6$$ the gain is $$0.6 \times 0.4 \times 0.2 = 0.048$$. With more than two possible answers the limit can be lower, because the right answer only has to beat each wrong one.

**Where it comes from.** Condorcet studied the vote [in 1785](https://plato.stanford.edu/entries/jury-theorems/), for juries. Wang et al. used it to pick a model's answer [in 2022](https://arxiv.org/abs/2203.11171). Pass@K and its repaired form are equation 1 of [Chen et al. (2021)](https://arxiv.org/abs/2107.03374), the paper on OpenAI's Codex model.

**Why DeepSeek needs it.** The two numbers answer different questions, and a report that mixes them up misleads. This is the difference behind a much quoted line of the DeepSeekMath paper: "RL enhances Maj@K but not Pass@K" ([the specialised models](deepseek-8-the-specialised-models.md)). The authors' reading is that rewards made right answers the model already had come up more reliably, and did not give it new skill. The two averages support that reading but do not prove it, because gains on some questions can hide losses on others. R1-Zero's 77.9% on AIME 2024 is the mean of single tries, called pass@1. With a majority vote the paper reports 86.7% ([the page on R1](deepseek-4-r1-and-reasoning-by-rl.md)).

## The other equations of the series

A few equations of the series were not rungs. Each one stands on a rung of these six pages.

| Equation | Page | What it says, with a check by hand | Rung |
|---|---|---|---|
| $$C \approx 6\,N\,D$$ | training V3 | Training compute: about 6 operations for each parameter $$N$$ and each token $$D$$. Reading a token uses each weight once, 2 operations, and the way back costs about twice that ([Kaplan et al., 2020](https://arxiv.org/abs/2001.08361)). A toy of 10 parameters and 100 tokens: 6,000. For V3, $$6 \times 37 \times 10^{9} \times 14.8 \times 10^{12} \approx 3.3 \times 10^{24}$$. | 2 |
| $$(PP - 1)(F + B)$$ | training V3 | Idle time of a plain pipeline with $$PP$$ stages ($$PP$$ is one name, not a product), forward time $$F$$ and backward time $$B$$. For 4 stages, $$F = 1$$, $$B = 2$$: $$3 \times 3 = 9$$. | 1 |
| $$N_t \approx t/d + n\,l' + w$$ | sparse attention | Tokens that a query at position $$t$$ reads in NSA: one summary for every $$d$$ tokens, $$n$$ chosen blocks of $$l'$$ tokens, and a window of the last $$w$$. $$65{,}536 / 16 + 16 \times 64 + 512 = 5{,}632$$. | 11 |
| $$X_{l+1} = B_l X_l + C_l\,F_l(A_l X_l)$$ | V4 | The residual streams $$X_l$$ of V4 at layer $$l$$. $$A_l$$ mixes them into the input of the layer $$F_l$$, $$C_l$$ spreads its output over them, and $$B_l$$ mixes the streams that pass by. Rung 2 has a 2 by 2 example of $$B_l$$. | 2 |
| $$\alpha_t = \sigma\big(\mathrm{sign}(z)\sqrt{\lvert z \rvert}\big)$$ | V4 | The gate of V4.1's lookup memory, as in the released code. $$z$$ is a scaled dot product, and $$\sigma$$ is the sigmoid. For $$z = 4$$: the root is 2, and the gate is 0.881. The paper's form has no root. | 3 |
| $$R_{\text{score}} = 1 - \lvert s' - s \rvert$$ | the specialised models | One factor of the reward for a model that grades proofs: 1 minus the distance between its grade $$s'$$ and the true grade $$s$$. Grades 0.5 and 1 give 0.5. It is multiplied by a format check (0 or 1) and by a score for the grader's reasons. | 13 |

## What you have now

> [!TAKEAWAYS]
> - The **ratio** compares the new probability of a token with the old one. The **clip** stops the credit outside $$1 \pm \varepsilon$$, but a mistake keeps its full price. It does not bound how far a probability moves.
> - The **KL term** is $$x - \ln x - 1$$ for each sampled token, and its long-run mean is exactly the distance from the reference model, if the samples come from the trained model itself. Its slope needs a correction, which V3.2 added.
> - **Pass@K** is $$1 - (1 - p)^K$$. A majority vote makes the favourite answer stronger, whether it is right or wrong. With two possible answers it helps when $$p$$ is above one half.

Every displayed equation on the six maths pages has a test in `code/deepseek/eqs/p10.py`. The derivations are tested as identities, at many random inputs, and the slopes against small moves. The script `code/deepseek/part10_check.py` compares the shared numbers with the saved results of the other pages.

**Next:** this is the last page of the series. To see these rungs at work on a real model, go back to [the page on R1](deepseek-4-r1-and-reasoning-by-rl.md) and [the page on its objective](deepseek-the-grpo-objective-r1-zero-and-r1.md). To start again from the top, open [the first page](deepseek-1-every-model-and-what-is-open.md).

## References

1. Z. Shao et al. [*DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models*](https://arxiv.org/abs/2402.03300). 2024. GRPO, the advantage, Maj@K and Pass@K.
2. DeepSeek-AI. [*DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning*](https://arxiv.org/abs/2501.12948). 2025. The R1 settings and the AIME figures.
3. J. Schulman et al. [*Proximal Policy Optimization Algorithms*](https://arxiv.org/abs/1707.06347). 2017. The ratio and the clip.
4. S. Kullback, R. Leibler. [*On Information and Sufficiency*](https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence). 1951. The link opens an overview.
5. J. Schulman. [*Approximating KL Divergence*](http://joschu.net/blog/kl-approx.html). 2020. The short form of the KL term.
6. Z. Liu et al. [*Understanding R1-Zero-Like Training: A Critical Perspective*](https://arxiv.org/abs/2503.20783). 2025. The length bias of GRPO.
7. DeepSeek-AI. [*DeepSeek-V3.2*](https://arxiv.org/abs/2512.02556). 2025. Equation 7, the corrected KL term.
8. M. Chen et al. [*Evaluating Large Language Models Trained on Code*](https://arxiv.org/abs/2107.03374). 2021. Equation 1, Pass@K.
9. X. Wang et al. [*Self-Consistency Improves Chain of Thought Reasoning in Language Models*](https://arxiv.org/abs/2203.11171). 2022. The majority vote.

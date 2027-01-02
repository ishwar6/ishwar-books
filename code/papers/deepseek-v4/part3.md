---
title: "Safer Shortcuts: How Four Copies Mix"
description: "How mHC carries a token past 61 blocks in four copies, why free mixing can explode, and a look at the learned mixing numbers inside V4-Flash."
part: 3
covers: "§2.2 with equations 1 to 8, §3.4.2"
date: 2027-01-01
tags: [deepseek, residual-connections, hyper-connections, training-stability, llm]
---

Two jugs stand on Mira's table, with 10 and 2 cups of water. Mira pours some water from each jug into the other. However Mira pours, there are 12 cups at the end.

Now imagine a magic jug that gives back 5% more than you pour in. Once, you would not notice. After 122 times, you would have almost 400 times as much water.

The stairs of a deep model can have the same problem. V4 limits it with two rules for its mixing. The first is the rule of the normal jugs: all the water stays. The second comes later on this page.

## The shortcut that made deep models possible

On each floor of our tower, a layer computes something new. But the token does not go **through** the layer and come out changed. It goes past it, and the layer only adds its part:

$$
x_{\text{new}} = x + F(x)
$$

Here $$x$$ is the list of numbers that describes the token, and $$F$$ is the layer, either attention or experts. If $$x = 10$$ and the layer answers 3, then 13 goes up.

This is a **residual connection**. It gives the old message a direct way to the next step. If a layer adds 0, the token passes unchanged. Almost every large model uses it.

A word about counting. Each Transformer block holds two such layers: first attention, then the experts. On this page, as in equation 1, a **layer** is one of the two. So V4-Pro has 61 blocks and 122 of these steps. V4-Flash has 43 blocks and 86 steps.

## From one copy to four {§2.2}

> [!PAPER] · §2.2 · page 7
> [![What mHC is for](/img/papers/deepseek-v4/p3-idea.png)](/img/papers/deepseek-v4/p3-idea.png)
>
> **What it says:** mHC should "strengthen the conventional residual connections". The core idea is "to constrain the residual mapping onto a specific manifold".
>
> **What it means:**
>
> Here "manifold" is the name for a set of allowed mixing tables. We will see its two rules in a moment. The model makes a table of positive numbers, and then brings it close to this set.

The older idea, **Hyper-Connections** (HC), carries several copies of the token. V4 uses 4. The copies can hold different things, and they mix on the way.

{{FIG:rk3_stairs|Left: one copy goes past each layer. Right: four copies go up, and at each layer they mix.}}

> [!PAPER] · §2.2 · page 7
> [![Equation 1, the standard hyper-connection](/img/papers/deepseek-v4/p3-hc.png)](/img/papers/deepseek-v4/p3-hc.png)
>
> **What it says:** HC "expands the width of the residual stream", and uses "three linear mappings": A for the input, B for the copies, C for the output.
>
> **What it means:**
>
> The layer itself does not change. It still gets one list of numbers and gives one back. Only the traffic around it is new.

The idea in one sentence: mix the copies, and add the layer's answer to each of them. This is equation 1:

$$
X_{l+1} = B_l X_l + C_l \, F_l(A_l X_l)
$$

| Symbol | Meaning | Size in V4-Pro |
|---|---|---|
| $$X_l$$ | the copies of the token before layer $$l$$ | 4 rows of 7,168 numbers |
| $$A_l$$ | how to blend the copies into one input | 1 × 4 |
| $$F_l$$ | the layer: attention or experts | |
| $$B_l$$ | how the copies mix with each other | 4 × 4 |
| $$C_l$$ | how strongly each copy takes in the answer | 4 × 1 |

With one copy and $$A = B = C = 1$$, we get the old shortcut back. So this is a wider version of the same thing.

Let us do one step by hand, with two copies that hold one number each. Take the copies 10 and 2, and a layer that halves its input:

$$
B = \begin{pmatrix} 0.8 & 0.2 \\ 0.2 & 0.8 \end{pmatrix}, \quad
A = \begin{pmatrix} 0.5 & 0.5 \end{pmatrix}, \quad
C = \begin{pmatrix} 1 \\ 0.5 \end{pmatrix}
$$

- **Mix:** $$0.8 \times 10 + 0.2 \times 2 = 8.4$$ and $$0.2 \times 10 + 0.8 \times 2 = 3.6$$.
- **Blend for the layer:** $$0.5 \times 10 + 0.5 \times 2 = 6$$. The layer answers 3.
- **Add:** $$8.4 + 1 \times 3 = 11.4$$ and $$3.6 + 0.5 \times 3 = 5.1$$.

{{FIG:step|The same step as a picture. Both old copies go into each output of B, and into A. The layer's answer goes back to both new copies.}}

## Why free mixing can explode {§2.2}

> [!PAPER] · §2.2 · page 8
> [![Training becomes unstable when many layers are stacked](/img/papers/deepseek-v4/p3-unstable.png)](/img/papers/deepseek-v4/p3-unstable.png)
>
> **What it says:** with HC, "the training will frequently exhibit numerical instability when stacking multiple layers".
>
> **What it means:**
>
> In plain HC, the numbers in B are free. Each layer multiplies the copies by its own B, so the effects multiply too. A little growth in each step can become a lot after many steps.

The start of this page shows the size of the problem: $$1.05^{122} \approx 385$$. We chose 122 because V4-Pro has 122 mixing steps.

[The mHC paper](https://arxiv.org/abs/2512.24880) measured this in a model with 27 billion weights. The authors multiplied the mixing matrices of many layers. For each token, they added up each row with its signs, dropped the sign of the sum, and kept the largest. They did the same for the columns. They averaged each of the two over the tokens of a text. With free mixing, the peak was near 3,000, and with the new rule it was about 1.6.

Our tests below measure size in another way, so do not compare the numbers.

## The rule: share out everything, exactly once {§2.2}

> [!PAPER] · §2.2 · page 8
> [![Equation 2, the doubly stochastic matrices](/img/papers/deepseek-v4/p3-manifold.png)](/img/papers/deepseek-v4/p3-manifold.png)
>
> **What it says:** B must be one of the "doubly stochastic matrices". Then its largest stretch "is bounded by 1", and the set is "closed under multiplication".
>
> **What it means:**
>
> A matrix is doubly stochastic if no entry is negative, every row adds up to 1 and every column adds up to 1. The columns are the rule of the jugs. The rows are the second rule.

Equation 2 writes the rule in symbols:

$$
M \mathbf{1} = \mathbf{1}, \qquad \mathbf{1}^T M = \mathbf{1}^T, \qquad M \geq 0
$$

Here $$\mathbf{1}$$ is a list of ones. Multiplying by it adds up a row or a column. So the first part says "each row adds up to 1", and the second says it for each column.

{{FIG:rk3_jugs|Columns that add up to 1: each old jug is shared out completely. Rows that add up to 1: each new jug is an average.}}

**Why are two rules needed?** Let Mira pour 40% of the small jug into the large one. Now they hold 10.8 and 1.2 cups. The large jug keeps all its water, so its column is $$1 + 0 = 1$$. The small jug gives 40% and keeps 60%: $$0.4 + 0.6 = 1$$. So both columns are right.

But the large jug got larger: its row adds up to 1.4.

With the second rule, each new jug is an average of the old ones. So no new jug can hold more than the fullest old one.

**What cannot grow?** The combined length of all copies. Take the same place in the list of each copy, and call these numbers $$x_j$$. Each new number $$y_i$$ is an average of them, with the shares $$M_{ij}$$. The square of an average is never larger than the average of the squares. So for each new copy:

$$
y_i^2 \leq \sum_j M_{ij} \, x_j^2
$$

Now add this up over all new copies. Each old copy is shared out exactly once, so the shares $$M_{ij}$$ of each $$x_j^2$$ add up to 1:

$$
\sum_i y_i^2 \leq \sum_j x_j^2
$$

This holds for every place in the list, so it holds for the whole copies. Check it with our jugs. Before: $$10^2 + 2^2 = 104$$. After: $$8.4^2 + 3.6^2 = 83.52$$. The sum of squares did not grow, although the second copy did, from 2 to 3.6. With Mira's 10.8 and 1.2, it would grow to 118.08.

**What about a stack?** Take two allowed matrices $$M$$ and $$N$$. Their product keeps both rules:

$$
MN\mathbf{1} = M\mathbf{1} = \mathbf{1}, \qquad \mathbf{1}^T MN = \mathbf{1}^T N = \mathbf{1}^T
$$

So two allowed steps in a row are again an allowed step. That is what "closed under multiplication" means, and it holds for 122 steps as well.

> [!NOTE]
> The rule covers only the mixing. The layers still add their answers, and an answer can grow with its input. Say all copies are equal, and each layer adds 5% to each of them. Then the copies grow by $$1.05^{122}$$ again, even with perfect mixing. The rule only removes the growth that comes from B.

## How to get such a matrix {§2.2}

The model must learn its mixing. But learned numbers do not obey a rule by themselves. So V4 works in two steps: it makes raw numbers, and then it repairs them.

> [!PAPER] · §2.2 · page 8
> [![Equations 3 to 5, the raw parameters](/img/papers/deepseek-v4/p3-dynamic.png)](/img/papers/deepseek-v4/p3-dynamic.png)
>
> **What it says:** the raw numbers have "a dynamic (input-dependent) component and a static (input-independent) component".
>
> **What it means:**
>
> Each mapping has a fixed part, the same for every text, and a part that depends on the token. The second part starts small, so that training begins calmly.

The three equations have the same shape. This is equation 4, for B:

$$
\tilde{B}_l = \alpha_l^{\text{res}} \cdot \text{Mat}(\hat{X}_l W_l^{\text{res}}) + S_l^{\text{res}}
$$

| Symbol | Meaning |
|---|---|
| $$\hat{X}_l$$ | all copies in one long row: $$4 \times 7{,}168 = 28{,}672$$ numbers in V4-Pro, divided by their root mean square (RMSNorm). The code adds $$10^{-6}$$ under the root, so their average square is usually close to 1, not exactly 1 |
| $$W_l^{\text{res}}$$ | learned weights that read the token, 28,672 × 16 |
| $$\text{Mat}$$ | writes the 16 results as a 4 × 4 table |
| $$\alpha_l^{\text{res}}$$ | a learned volume knob for the part that depends on the token |
| $$S_l^{\text{res}}$$ | the fixed part, also learned |

A small example for one entry: the token gives 2, the knob is 0.1 and the fixed part is 1.5. Then the raw entry is $$0.1 \times 2 + 1.5 = 1.7$$. Equations 3 and 5 do the same for A and C, with weights of 28,672 × 4 each:

$$
\tilde{A}_l = \alpha_l^{\text{pre}} \cdot (\hat{X}_l W_l^{\text{pre}}) + S_l^{\text{pre}},
\qquad
\tilde{C}_l = \alpha_l^{\text{post}} \cdot (\hat{X}_l W_l^{\text{post}})^T + S_l^{\text{post}}
$$

So each step has $$16 + 4 + 4 = 24$$ fixed numbers.

Now the repair.

> [!PAPER] · §2.2 · page 8
> [![Equations 6 to 8, the constraints](/img/papers/deepseek-v4/p3-sinkhorn.png)](/img/papers/deepseek-v4/p3-sinkhorn.png)
>
> **What it says:** B goes through "the Sinkhorn-Knopp algorithm", which "iteratively performs column and row normalization". The authors "choose" 20 rounds "as a practical value".
>
> **What it means:**
>
> Make all numbers positive. Divide each column by its sum. Now the columns are right, but the rows are not. Divide each row by its sum. Now the columns are wrong again, and sometimes far off. Repeat.
>
> Round by round, the table comes closer to the rule, but a single sum can move away for a while.

For A and C, a sigmoid is enough (equations 6 and 7):

$$
A_l = \sigma(\tilde{A}_l), \qquad C_l = 2\,\sigma(\tilde{C}_l)
$$

The sigmoid $$\sigma$$ gives values between 0 and 1. So A cannot subtract one copy from another. The paper wants this to avoid "the risk of signal cancellation". But values with opposite signs can still cancel: with equal weights, 1 and −1 add up to 0. And the weights of A need not add up to 1.

Why the 2 in front of C? The paper does not say. But at a raw value of 0, $$2\,\sigma(0) = 2 \times 0.5 = 1$$. Then the layer adds its answer exactly once, as in the old shortcut. The paper does not say that the raw values start at 0.

And this is equation 8 for B:

$$
M^{(0)} = \exp(\tilde{B}_l), \qquad M^{(t)} = T_r\big(T_c(M^{(t-1)})\big), \qquad B_l = M^{(20)}
$$

Here exp works on each entry alone: it raises $$e$$ to this number, so 0 becomes 1. $$T_c$$ divides each column by its sum, and $$T_r$$ does it for each row. Let us run it by hand. We start after the exponential, so this small table is already $$M^{(0)}$$:

$$
\begin{pmatrix} 3 & 1 \\ 1 & 1 \end{pmatrix}
\xrightarrow{\;T_c\;}
\begin{pmatrix} 0.75 & 0.5 \\ 0.25 & 0.5 \end{pmatrix}
\xrightarrow{\;T_r\;}
\begin{pmatrix} 0.6 & 0.4 \\ 0.333 & 0.667 \end{pmatrix}
$$

The column sums are now 0.933 and 1.067. That is already close to 1. After 20 rounds, the diagonal holds 0.634 and the other two entries are 0.366. All four sums are 1 to three decimals.

Here is the same table in motion:

{{SCENE:pp_v4_balance|The table from our example as four posts, with the sums of its rows and columns beside them. Go through the steps: each repair of the columns disturbs the rows a little, and the other way round.}}

> [!TIP] Try it yourself
> Do one more round on the last table. Use the exact fractions $$1/3$$ and $$2/3$$ in its second row. What are the column sums after it?

<details><summary>The answer</summary>

Columns first: 0.643 and 0.375 in the first row, 0.357 and 0.625 in the second. Then rows: 0.632 and 0.368, 0.364 and 0.636. The column sums are about 0.995 and 1.005.

</details>

## Test 1: free or constrained

How do we measure a whole stack? Multiply all its matrices, in the order of the steps. Start with the identity matrix, $$P = I$$, which changes nothing. At each step, replace $$P$$ by $$B_l P$$. After three steps, $$P = B_3 B_2 B_1$$. Then ask how many times longer $$P$$ can make a list of numbers:

$$
\lVert P \rVert_2 = \max_{x \neq 0} \frac{\lVert Px \rVert}{\lVert x \rVert}
$$

Here $$\lVert x \rVert$$ is the length: the root of the sum of squares. This largest stretch is called the **spectral norm**. Our proof above says that it is at most 1 under the rule.

We stacked 122 random mixing steps. Each raw matrix is "keep your own copy" plus a little noise. We used it once as it is, and once after exp and 20 rounds of scaling:

[![Terminal: the spectral norm of free and constrained stacks](/img/papers/deepseek-v4/v4_part3_stack-run.png)](/img/papers/deepseek-v4/v4_part3_stack-run.png)

{{FIG:growth|200 random stacks. The free line is the median at each depth. The constrained line is the largest value at each depth, and it stays at 1.}}

After 122 free steps, the median of the stretch was 8.5, and the largest was 175. With the rule, the largest was 1, up to rounding.

> [!WARNING] What this test does not show
> These matrices are random, not learned. The size of the noise, a standard deviation of 0.1, is our choice. With more noise, the typical stack grows more, but a single stack can also grow less. The test shows the kind of problem, not its size in a real model.

## Test 2: the fixed numbers inside V4-Flash

The fixed parts are in the published model. For each of the 86 steps, we took the 16 numbers for B. Then we did the repair ourselves, as DeepSeek's code does it:

[![Terminal: one mixing matrix from the fixed part, and the product of all of them](/img/papers/deepseek-v4/v4_part3_real-run.png)](/img/papers/deepseek-v4/v4_part3_real-run.png)

Look at the matrix on the right. Almost everything is on the diagonal: each copy keeps itself and takes a tiny bit from the others. Over all 86 matrices, the average on the diagonal is 97.3%. One matrix has only 62.7%.

But small steps add up. In the product of all 86 matrices, every entry lies between 18% and 41%:

{{FIG:spread|The largest and the smallest entry of the product at each depth. Different places in the matrix can supply them. With perfect mixing, both would be 0.25.}}

There is one more thing to see. After 20 rounds, one row or column sum was still 7.6% away from 1, and the largest stretch of one matrix was 1.0176. So the rule holds only nearly, and a small growth stays possible. The mHC paper says the same about its own models. Over the whole stack, the stretch was 1.002.

> [!WARNING] What this test does not show
> We used only the fixed part. In the running model, a part that depends on the text is added, and the layers add their answers. We did not run the model. So we do not know how much it really mixes, or how much that helps its answers.

A trap for readers of [DeepSeek's code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/tree/main/inference): it stores the matrix turned, with the old copy first. So its "rows first" is the "columns first" of equation 8. It also adds a tiny number, $$10^{-6}$$, so that no division goes wrong.

## What it costs {§3.4.2}

> [!PAPER] · §3.4.2 · page 20
> [![The cost of mHC in training](/img/papers/deepseek-v4/p3-cost.png)](/img/papers/deepseek-v4/p3-cost.png)
>
> **What it says:** mHC "increases both activation memory consumption and communication volume". With several optimizations, the extra time is "only 6.7% of the overlapped 1F1B pipeline stage".
>
> **What it means:**
>
> Four copies need four times the space between layers, and four times the traffic when the next layer sits on another GPU.
>
> DeepSeek does three things about it. It joins groups of small steps into larger GPU programs. It throws some values away and computes them again later. And it sends data while other work goes on.
>
> "1F1B" is a plan for a model that is split over many GPUs. Each GPU holds some layers. Once the pipeline is full, it changes between one forward and one backward pass on small batches, while the others do the same. At the start and the end, some GPUs wait. DeepSeek uses a changed form of this plan, in which the two passes partly overlap. The 6.7% belongs to that form.

The V4 paper shows no test of V4 with and without mHC. The separate mHC paper has one for a model with 27 billion weights. There, mHC beat the old shortcut in all eight benchmarks.

> [!TAKEAWAYS]
> - A residual connection carries the token past each layer, and the layer adds its answer.
> - Hyper-Connections carry 4 copies and let them mix. Free mixing can grow without limit.
> - The rule of mHC: no entry is negative, and each row and column adds up to 1. Then mixing cannot make the combined length of the copies larger.
> - Sinkhorn-Knopp gets close to this by scaling columns and rows in turn, 20 times. Small growth stays possible.
> - With only the fixed part of V4-Flash, a mixing step has 97.3% on its diagonal on average. The product of all 86 still mixes the copies well.

## Check yourself

<details><summary>Is the matrix with rows (0.5, 0.5) and (0.9, 0.1) allowed?</summary>

No. The rows add up to 1, but the columns add up to 1.4 and 0.6. The first jug would give out more water than it holds.

</details>

<details><summary>Why does it matter that the set is closed under multiplication?</summary>

The layers are stacked, so their matrices multiply. If each product is again an allowed matrix, the mixing of the whole stack has the same limit as one step.

</details>

<details><summary>Why does V4 use exp before it scales the columns and rows?</summary>

Learned numbers can be negative. The exponential makes each of them positive, and scaling keeps them positive.

</details>

<details><summary>Does mHC stop all growth in the model?</summary>

No. Each layer still adds its answer, and this can grow with its input. The rule only limits the mixing, and only the combined length: a single copy can still get larger. And 20 rounds do not reach the rule exactly. How close they come depends on the raw numbers.

</details>

Now we leave the stairs and enter the archive. [Part 4](part-4-compressed-sparse-attention.md) explains Compressed Sparse Attention, and starts with one card made from four tokens.

## The page on one map

{{MAP:part-3-safer-shortcuts}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [the mHC paper](https://arxiv.org/abs/2512.24880) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)

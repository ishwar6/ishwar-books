---
title: "Read the Stream Once"
description: "Between two blocks, V4 walks four times through its numbers. V4.1 walks once. The trick is to use a recipe that is one step old. We write all three versions in C and time them."
part: 7
covers: "§2.4.1, Equations 2 to 6"
date: 2027-01-02
tags: [deepseek, hyper-connections, memory-bandwidth, residual-connections, llm]
---

Every card on a shelf has four numbers. A porter brings them up to date, and mixes the four into one. The rule for mixing depends on the totals of the whole shelf. So they walk once to update and add up, and once more to mix. The work itself is quick. The walking takes the day.

"Do it in one walk," says Mira.

"I can't. I need the rule at the first card, and I know the totals only at the last."

"Then mix today's numbers with yesterday's rule. Add up as you go. That gives you the rule for tomorrow."

This is Single-Pass mHC. It is one of the smallest changes in the paper, and a lovely example of how to remove a wait.

## Four streams between the layers {§2.4.1}

In an ordinary model, a token's numbers travel on one path from layer to layer, and each layer adds something. V4 replaced the one path by four parallel **streams**. Each step mixes them a little. The method is called **mHC**, and [the V4 series](/papers/deepseek-v4/part-3-safer-shortcuts) explains why it helps. Here we look only at its cost.

> [!PAPER] · §2.4.1, Equation 2 · page 12
> [![Equation 2: the streams, mixed and updated](/img/papers/deepseek-v41/p7-eq2.png)](/img/papers/deepseek-v41/p7-eq2.png)
>
> **What it says:** mHC "maintains" n "residual streams between adjacent Transformer blocks". The matrices are "token-wise coefficients predicted from" the streams. "The coefficient predictor H includes normalization and projection."
>
> **What it means:**
>
> A **block** is one job of a layer, attention or experts. Before the block, the four streams are mixed into one input. After it, its result is written back into all four. How to mix is not fixed: each token gets its own small recipe, made from its own numbers.

$$
X_{l+1} = B_l X_l + C_l\, F_l(A_l X_l), \qquad (A_l, B_l, C_l) = H(X_l)
$$

| Sign | Meaning | Size |
|---|---|---|
| $$X_l$$ | the streams of one token before block $$l$$ | 4 rows of 5,120 numbers |
| $$A_l$$ | recipe for the input: how much of each stream | 1 × 4 |
| $$F_l$$ | the block: attention or experts | |
| $$C_l$$ | how much of the result goes into each stream | 4 × 1 |
| $$B_l$$ | how the streams mix with each other | 4 × 4 |
| $$H$$ | the small calculation that makes the recipe | |

**A small example** with 2 streams of 2 numbers. Let $$X = \begin{pmatrix}1 & 2\\ 3 & 0\end{pmatrix}$$ and $$A = (0.5,\ 0.5)$$. The recipe $$A$$ takes half of each stream: $$0.5 \times 1 + 0.5 \times 3 = 2$$ and $$0.5 \times 2 + 0.5 \times 0 = 1$$. So the input of the block is $$A X = (2, 1)$$. Say that the block doubles it: $$(4, 2)$$. With $$C = \begin{pmatrix}1\\ 0.5\end{pmatrix}$$ and $$B$$ leaving the streams as they are, the new streams are

$$
\begin{pmatrix}1 & 2\\ 3 & 0\end{pmatrix} + \begin{pmatrix}4 & 2\\ 2 & 1\end{pmatrix} = \begin{pmatrix}5 & 4\\ 5 & 1\end{pmatrix}
$$

## The cost is in the walking {§2.4.1}

These sums are tiny next to the work of the experts. But the streams are wide. We count with the size of V4.1-Flash for all methods: $$4 \times 5{,}120 = 20{,}480$$ numbers for each token. They lie in the large memory of the GPU. Fetching a number from there takes longer than adding it. So we count **trips**: numbers read plus numbers written.

> [!PAPER] · §2.4.1 · page 12
> [![The lower bound for the traffic](/img/papers/deepseek-v41/p7-ideal.png)](/img/papers/deepseek-v41/p7-ideal.png)
>
> **What it says:** ideally, the step between two blocks "is a single map" from the old streams and the last result to the new streams and the next input. This gives "a lower bound" for the traffic.
>
> **What it means:**
>
> Look at the gap between two blocks. What must come in? The $$n$$ streams and the result of the last block. Each has $$d$$ numbers, so $$(n + 1)\,d$$ are read.
>
> What must go out? The $$n$$ new streams and the input of the next block: again $$(n + 1)\,d$$. Nobody can do it with less.

$$
\text{least traffic} = (n+1)\,d + (n+1)\,d = (2n + 2)\,d
$$

With $$n = 4$$, that is $$10\,d$$. What did V4 need?

> [!PAPER] · §2.4.1, Equations 3 to 5 · page 12
> [![Three kernels, one after the other](/img/papers/deepseek-v41/p7-three.png)](/img/papers/deepseek-v41/p7-three.png)
>
> **What it says:** V4 uses "three kernels that execute sequentially due to data dependencies". With the normalization before the block, the total is "twice the lower bound".
>
> **What it means:**
>
> A **kernel** is one program that runs on the GPU. It reads its input from the large memory, works, and writes its output back. "Data dependencies" means: the second needs what the first one made.

Here are the three equations, and the normalization as a fourth walk. We count each:

| Walk | What it does | Reads | Writes |
|---|---|---|---|
| Update (3) | $$X_l = B_{l-1} X_{l-1} + C_{l-1} Y_{l-1}$$ | $$(n+1)\,d$$ | $$n\,d$$ |
| Recipe (4) | $$(A_l, B_l, C_l) = H(X_l)$$ | $$n\,d$$ | almost nothing |
| Mix (5) | $$\hat X_l = A_l X_l$$ | $$n\,d$$ | $$d$$ |
| Norm | brings $$\hat X_l$$ to a standard size | $$d$$ | $$d$$ |

Here $$Y_{l-1}$$ is the result of the last block. Add the columns: $$(3n + 2)\,d$$ read and $$(n + 2)\,d$$ written. Together $$(4n + 4)\,d$$, and that is $$20\,d$$ for four streams. Twice the least.

## Two jobs in one walk {§2.4.1}

To update one place in the four streams, you need only the four old numbers there and one number of the last result. So the kernels do not wait for a whole row. They take a small piece, a **tile**, and do as much as possible with it while it is in the fast memory of the chip.

{{FIG:rk7_tiles|A tile is a few dozen numbers wide. What can be done with it now needs no second trip.}}

Can the update and the recipe share a walk? There is a small obstacle. The recipe has a normalization of its own. It takes all $$N = 20{,}480$$ numbers of the four streams and divides them by their typical size. This is the **RMS**, the root of the mean square. That size is known only after the last tile.

> [!PAPER] · §2.4.1 · page 12
> [![The division can come after the projection](/img/papers/deepseek-v41/p7-two.png)](/img/papers/deepseek-v41/p7-two.png)
>
> **What it says:** the "RMS division is applied after the projection". So two of the three stages "share one traversal of the residual".
>
> **What it means:**
>
> A **projection** is a sum of products with fixed weights. If you divide every number by the same size first, or divide the finished sum at the end, the result is equal.

$$
\sum_j w_j\, \frac{x_j}{r} = \frac{1}{r} \sum_j w_j\, x_j, \qquad r = \sqrt{\tfrac{1}{N}\textstyle\sum_j x_j^2}
$$

So the kernel collects two sums on its way: $$\sum w_j x_j$$ and $$\sum x_j^2$$. At the end it divides once. (For four streams, the recipe needs $$4 + 16 + 4 = 24$$ sums of the first kind, and all share one $$r$$.)

Try it with $$x = (3, 4)$$ and $$w = (1, 2)$$. The sum is 11 and $$r = \sqrt{12.5} \approx 3.54$$, so the result is 3.11. Dividing first gives $$0.849 + 2 \times 1.131 \approx 3.11$$. The same.

Now the mix and the norm are left. They can share a walk too, which saves writing and reading the input once more. And here the porter's problem appears.

> [!PAPER] · §2.4.1 · page 13
> [![Input mixing must wait for the whole reduction](/img/papers/deepseek-v41/p7-wait.png)](/img/papers/deepseek-v41/p7-wait.png)
>
> **What it says:** the mix "cannot be fused into this pass", because its recipe "is not available until the reduction over all hidden tiles is complete". It "requires a second read".
>
> **What it means:**
>
> The recipe $$A_l$$ needs **all** numbers of the token. The mix needs $$A_l$$ already for the **first** tile. So the walk must end before the mix can begin. With two walks, we save $$4\,d$$ for the recipe and $$2\,d$$ for the norm. The traffic is $$(3n + 2)\,d = 14\,d$$.

## The shift {§2.4.1}

> [!PAPER] · §2.4.1, Equation 6 · page 13
> [![Equation 6: the mixing recipe comes from the block before](/img/papers/deepseek-v41/p7-eq6.png)](/img/papers/deepseek-v41/p7-eq6.png)
>
> **What it says:** the new version "shifts the input-mixing coefficients by one block, i.e. every block consumes the mixing coefficients produced by the previous one". This works "without waiting for the full reduction" and costs "negligible performance degradation".
>
> **What it means:**
>
> Block 5 mixes its input with $$A_4$$, which was made from the streams before block 4. It is ready before the walk begins. So for each tile, the kernel updates the streams, mixes them with $$A_4$$, and adds up for the next recipe. Only $$A$$ is older. $$B$$ and $$C$$ are not.

$$
X_{l+1} = B_l X_l + C_l\, F_l(A_{l-1} X_l)
$$

Compare it with the first equation. One small index changed, from $$A_l$$ to $$A_{l-1}$$.

And the first block, which has no block before it? In the [published code](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/inference/model.py), it starts with the fixed recipe $$(1, 0, 0, 0)$$: take the first stream alone. At this place, all four streams are still equal copies.

{{FIG:rk7_wait|Above: the rule of V4 in two walks. The mix waits for the end of the first. Below: an older recipe is already there.}}

Is this cheating? It is a **different** model, not a faster version of the same one. The authors trained the weights with the shift, and report almost no loss. They show no table for it.

Why might it hurt so little? The paper does not say. Our guess: because the shift is there from the start of training, each block learns to make a recipe that suits the next one.

> [!PAPER] · §2.4.1 · page 13
> [![Mega-mHC reads once and writes once](/img/papers/deepseek-v41/p7-mega.png)](/img/papers/deepseek-v41/p7-mega.png)
>
> **What it says:** in training, the authors "keep the existing multi-kernel implementation". For service, they fuse everything "into a single kernel, Mega-mHC". The streams are "read once and written once", "halving the activation memory traffic of our original implementation".
>
> **What it means:**
>
> The traffic is now $$(2n + 2)\,d = 10\,d$$, exactly the least possible. It is half of $$20\,d$$.

{{FIG:traffic|The number of trips for the three ways. The last one reaches the limit.}}

{{SCENE:pp_v41_stream|Four streams, cut into tiles. Compare the four walks of V4 with the single walk of V4.1, and look at the counter of moved numbers.}}

## We let a laptop walk

We wrote the three ways of walking in C, with four streams of 5,120 numbers and 1,024 tokens. The recipe is made in a simpler way than in the real method, and its first values are random. Only the walking counts here. The streams take 84 MB, so they do not fit into the fast memory of one core.

[![Terminal: traffic and time of the three versions](/img/papers/deepseek-v41/v41_part7_passes-run.png)](/img/papers/deepseek-v41/v41_part7_passes-run.png)

Count first: for each token, the single walk moves half as many numbers as the four walks. The last line of the output is a check. The streams agree in all versions. The input of the block does not, because the single walk uses the older recipe on purpose.

Then look at the clock. With one thread, there is hardly a difference: 33.8 against 33.0 milliseconds. One core is probably busy with calculating most of the time, so the trips hardly matter.

With 12 threads at work, all of them want numbers from the same memory. Now the single walk needs 4.21 milliseconds in place of 4.97, which is 15% less. This fits the idea that fewer trips help where many cores share one memory. We measured only the time, not how busy the cores or the memory were. So it is not a proof.

{{FIG:clock|The middle of 20 runs, with 12 threads at work. The last version uses the older recipe.}}

> [!WARNING] What this test does not show
> A laptop core is not a GPU. The balance between calculation and trips is different there, and DeepSeek's kernels use smaller number formats. The traffic is counted from the formulas, and we did not measure it. The times hold only for our program on our machine, and the paper gives none.

> [!TIP] Try it yourself
> A model uses 8 streams. How much traffic do the three ways need, in units of $$d$$? What share does the single walk save?

<details><summary>The answer</summary>

Four walks: $$4 \times 8 + 4 = 36$$. Two walks: $$3 \times 8 + 2 = 26$$. One walk: $$2 \times 8 + 2 = 18$$. That is half of 36. The factor is 2 for any number of streams, because $$4n + 4 = 2\,(2n + 2)$$.

</details>

> [!TAKEAWAYS]
> - mHC moves four wide streams between the blocks. The paper counts the traffic between the chip and its large memory.
> - Nobody can do the step with less than $$(2n+2)\,d$$ numbers moved. V4 needed twice that.
> - Dividing at the end of a sum equals dividing at the start. So the recipe can be collected during the walk.
> - Using the recipe of the block before removes the last wait.
> - The shift makes a different model. The authors trained it that way from the start.

## Check yourself

<details><summary>Why can the recipe share a walk with the update, but the mix cannot, in the old version?</summary>

The recipe only collects sums, so each tile can be used and forgotten. The mix needs the finished recipe from the very first tile on.

</details>

<details><summary>Could you take a V4 model and run it with the shift?</summary>

You could, but it would calculate something else than it was trained for. Each block would get an input that is mixed with the wrong recipe.

</details>

<details><summary>Why is the single walk exactly at the limit?</summary>

It reads each stream and the last result once, and writes each stream and the next input once. All of these are needed, so nothing can be left out.

</details>

The path between the layers is clear. Next, the model gets two helpers: a phone book, and a colleague who guesses ahead. [Part 8](part-8-look-up-and-guess-ahead.md) introduces them.

## The page on one map

{{MAP:part-7-read-the-stream-once}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)

---
title: "Scaling: What Does More Compute Buy?"
description: "Eighteen models, three families, one question: who learns most from the same amount of work? We rebuild the cost of every ViT in the study from its shape, and check the claim of 2 to 4 times less compute."
part: 5
covers: "§4.4, Figure 5, Table 6"
date: 2027-01-02
tags: [vit, vision-transformer, scaling, compute, transfer-learning]
---

Two students take the same exam. One scores 92, the other 89. Who is the better learner? You cannot say yet. First you must ask how long each one studied.

[Part 4](part-4-results.md) compared finished models, and each team had its own way of training. This page asks the fairer question. Give a ViT and a ResNet the same amount of work. Who knows more at the end?

Part 5 has five short pages. After this one come [shape and speed](vit-shape-speed-and-axial-attention.md), [filters and positions](vit-filters-and-positions.md), [where the model looks](vit-where-the-model-looks.md), and [learning without labels](vit-masked-patch-prediction.md).

## Eighteen models, one exam {§4.4}

> [!PAPER] · §4.4 · page 8
> [![Section 4.4: 7 ResNets, 6 Vision Transformers and 5 hybrids](/img/papers/vit/p5-scaling-models.png)](/img/papers/vit/p5-scaling-models.png)
>
> **What it says:** "We perform a controlled scaling study of different models by evaluating transfer performance from JFT-300M." The set has "7 ResNets", "6 Vision Transformers" and "5 hybrids".
>
> **What it means:**
>
> All models study the same 303 million pictures, for 7 or 14 rounds. The authors say that with so many pictures, "data size does not bottleneck the models' performances". So the differences come from the design and from the amount of work.
>
> A **hybrid** is a mix. A ResNet reads the pixels first, and a Transformer reads the ResNet's output. In a hybrid's name, the last number is not a patch size. It tells how much the ResNet shrinks the picture: "/32" means 32 pixels become one step.

After this pre-training, every model takes the same five exams: ImageNet, CIFAR-10, CIFAR-100, Pets and Flowers. Before each exam, a copy of the model trains a little more on that set. This is the "transfer" in the quote. The mark is the mean of the five. Here are all eighteen results.

> [!PAPER] · Table 6 · page 15
> [![Table 6: accuracy and exaFLOPs of eighteen models](/img/papers/vit/p5-table6.png)](/img/papers/vit/p5-table6.png)
>
> **What it says:** "We show transfer accuracy on several datasets, as well as the pre-training compute (in exaFLOPs)."
>
> **What it means:**
>
> Each row is one student. The last column is the amount of study, counted in calculations and only for the pre-training. The others are marks. Take ViT-B/32: it has 80.73 on ImageNet, 98.61 on CIFAR-10, 90.49 on CIFAR-100, 93.40 on Pets and 99.27 on Flowers. The mean is 92.50, for 55 exaFLOPs.
>
> The second column of marks, ImageNet ReaL, uses the same pictures with cleaner labels. It does not count in the mean of five.

> [!DEFINITION] FLOP and exaFLOP
> A FLOP is one multiplication or one addition. An **exaFLOP** here is an amount of work: $$10^{18}$$ FLOPs, a 1 with 18 zeros. It is not a speed, and it is not a time. A faster machine does the same exaFLOPs in fewer days.

## Where does 224 come from?

Table 6 gives ViT-B/16 a bill of 224 exaFLOPs. The paper does not show how it got that number. Let us try to build it from the shape of the model alone.

A layer does three kinds of work. Say there are $$N$$ tokens, and each token is a list of $$D$$ numbers.

1. **Make the questions, keys and values, and mix the heads at the end.** That is four tables of $$D \times D$$ numbers, used once for each token: $$4ND^2$$.
2. **Compare and collect.** Every token meets every token. One comparison costs $$D$$ multiplications, and one collection costs $$D$$ more: $$2N^2D$$.
3. **The MLP.** It goes from $$D$$ to $$4D$$ numbers and back: $$4ND^2 + 4ND^2 = 8ND^2$$.

Add them up for $$L$$ layers:

$$
M = L\,(12\,N D^2 + 2\,N^2 D) + M_{\text{embed}}
$$

| Symbol | Meaning | ViT-B/16 |
|---|---|---|
| $$M$$ | multiply-adds for one picture, one way through | 17.56 billion |
| $$N$$ | tokens: 196 patches and the [class] token | 197 |
| $$D$$ | numbers in one token | 768 |
| $$L$$ | layers | 12 |
| $$M_{\text{embed}}$$ | the first projection, $$196 \times 768 \times 768$$ | 0.12 billion |

The picture has 224 × 224 pixels, so there are $$14 \times 14 = 196$$ patches of 16 × 16. One patch holds $$16 \times 16 \times 3 = 768$$ colour values. The projection turns them into a token, which happens to have 768 numbers too.

Try it with a toy: 5 tokens, 4 numbers each, one layer, no embedding. The first term is $$12 \times 5 \times 16 = 960$$. The second is $$2 \times 25 \times 4 = 200$$. Together that makes 1,160.

A multiply-add is two FLOPs. So ViT-B/16 needs $$2 \times 17.563 = 35.13$$ billion FLOPs to read one picture. PyTorch has its own counter, and it gives the same number to the last digit.

Reading is not learning. To learn, the model also goes backwards through all layers, to find out how each number should change. That way back costs about twice as much as the way forward. So one picture in training costs about three times one reading. This is a common rule of thumb, and it is our assumption here:

$$
\text{training work} = 2M \times 3 \times \text{pictures} \times \text{epochs}
$$

For ViT-B/16 that is $$35.13 \times 10^{9} \times 3 \times 303 \times 10^{6} \times 7 = 2.24 \times 10^{20}$$, or 224 exaFLOPs. Table 6 says 224.

{{SCENE:pp_vt_bill|The bill of a training run as a block. Its floor is the work for one picture, its height is the number of epochs, and its volume is the exaFLOPs of Table 6. Press the buttons: a smaller patch makes the floor wider, and a second round of study makes the block taller.}}

One match can be luck, so we did it for all six ViTs:

[![Terminal: our count against Table 6 for six ViTs](/img/papers/vit/p5-run-scaling.png)](/img/papers/vit/p5-run-scaling.png)

Four of the six match exactly. ViT-B/32 is off by one exaFLOP, and ViT-H/14 by four out of 4,262. So the authors very likely counted in the same way.

```python
def forward_macs(N, D, L, patch):
    """Multiply-adds of one forward pass. N tokens with [class], width D, L layers, MLP width 4D."""
    attention = 4 * N * D * D                    # q, k, v and the output projection
    pairs = 2 * N * N * D                        # all scores q.k, then the weighted sum of the values
    mlp = 8 * N * D * D                          # D -> 4D -> D
    embed = (N - 1) * patch * patch * 3 * D      # the patch projection
    return L * (attention + pairs + mlp) + embed
```

{{FIG:rk5_bill|Inside one reading of ViT-B/16. The famous "every patch looks at every patch" is only 4% of the work. Most of it is the MLP.}}

This surprises many people. Attention is called expensive, because $$N^2$$ grows fast. But at 197 tokens, the MLP alone does 11.15 of the 17.56 billion multiply-adds. The pairs do 0.72. The next page shows at which picture size the pairs catch up.

## Who wins for the same work?

> [!PAPER] · Figure 5 · page 7
> [![Figure 5: accuracy against compute for ViT, ResNet and hybrids](/img/papers/vit/p5-figure5.png)](/img/papers/vit/p5-figure5.png)
>
> **What it says:** "Vision Transformers generally outperform ResNets with the same computational budget." And for hybrids, "the gap vanishes for larger models".
>
> **What it means:**
>
> Walk from left to right: the amount of work grows ten times with each thick line. A higher point is a better mark. Blue ViTs lie above grey ResNets almost everywhere. At the left, orange hybrids are on top. At the right, orange and blue meet.

> [!PAPER] · §4.4 · page 8
> [![The three findings of the scaling study](/img/papers/vit/p5-scaling-findings.png)](/img/papers/vit/p5-scaling-findings.png)
>
> **What it says:** "ViT uses approximately 2 − 4× less compute to attain the same performance (average over 5 datasets)." Hybrids are a little better "at small computational budgets". And ViTs "appear not to saturate within the range tried".
>
> **What it means:**
>
> These are the three results of the study. The first is about the price of a mark. The second says that a ResNet in front helps a small Transformer. The third is a promise: the curve still goes up at the largest model, so a larger one should be better again.

## Check the claim: 2 to 4 times less

"The same performance" needs care, because no ResNet in the table has exactly the mark of a ViT. So we draw a line through the best ResNets and read the price off that line.

Take ViT-B/32, with a mark of 92.50. Below it stands ResNet152x1, with 92.41 for 141 exaFLOPs. Above it stands ResNet152x2, with 94.01 for 563. How far up the step is 92.50? We use one more decimal:

$$
t = \frac{92.500 - 92.406}{94.014 - 92.406} = 0.058
$$

So we go 5.8% of the way. On the axis of Figure 5, equal steps to the right *multiply* the price. Halfway from 100 to 400 is then 200, not 250. That is why the fraction becomes a power:

$$
\text{price} = 141 \times \left(\frac{563}{141}\right)^{0.058} = 153
$$

A ResNet would need about 153 exaFLOPs, and the ViT needed 55. That is 2.8 times less.

{{FIG:p5_scatter|Our drawing of Table 6: the mean of five tasks against compute. The line joins the ResNets that no cheaper ResNet beats. Each arrow goes from a ViT to the ResNet price of the same mark. For the three best ViTs there is no such ResNet in the table.}}

| ViT | Its compute | A ResNet needs about | Times less |
|---|---|---|---|
| ViT-B/32 | 55 | 153 | 2.8 |
| ViT-B/16 | 224 | 679 | 3.0 |
| ViT-L/32 | 196 | 1,167 | 6.0 |
| ViT-L/16, 7 epochs | 783 | none reaches 95.12 | |
| ViT-L/16, 14 epochs | 1,567 | none reaches 95.44 | |
| ViT-H/14 | 4,262 | none reaches 95.82 | |

Two of our three ratios lie inside "2 to 4". ViT-L/32 comes out higher, at 6.0. The paper does not say how it read its range, and a different way to draw the line gives a different ratio. In all three the ViT is cheaper. The three best ViTs score above every ResNet in the table, so for them there is no ratio at all.

> [!WARNING] What this study does not show
> It counts pre-training on 303 million pictures. With less data the result changes: [the data experiment](vit-how-much-data.md) showed that ResNets win on small sets. Also, FLOPs are not seconds. And each point is one training run, so small gaps between two models can be luck.

## Why does a ResNet help only small ViTs?

We compare each hybrid with the plain ViT of the same name. Note the last column: the hybrid also does more work, so this is not a comparison at equal compute.

| | Plain ViT | Hybrid | Gain | Extra compute |
|---|---|---|---|---|
| B/32, 7 epochs | 92.50 | 94.27 | +1.77 | × 1.9 |
| B/16, 7 epochs | 94.08 | 94.68 | +0.60 | × 1.2 |
| L/32, 7 epochs | 94.27 | 94.85 | +0.58 | × 1.3 |
| L/16, 7 epochs | 95.12 | 95.17 | +0.05 | × 1.1 |
| L/16, 14 epochs | 95.44 | 95.36 | −0.08 | × 1.1 |

The gain melts away from the top row to the bottom row. The authors call this "somewhat surprising". One might expect that convolutions, which look at near pixels first, would "assist ViT at any size".

{{FIG:rk5_crutch|The ResNet in front is like training wheels. A small model rides better with them. A large model that studied enough has learned the same skill.}}

Our reading, not a claim of the paper: a small ViT has few layers and little capacity to learn what an edge is. A ResNet in front is built to find near patterns, so it can learn them faster. A large ViT may learn them by itself. The page on [where the model looks](vit-where-the-model-looks.md) finds a trace of this. In low layers, some heads look mostly at near patches, much like a convolution.

> [!TAKEAWAYS]
> - The study gives 18 models the same pictures, and compares their marks for the same work.
> - One layer costs $$12ND^2 + 2N^2D$$ multiply-adds. From this we rebuilt the ViT bills of Table 6 to within about 2%, and most of them exactly.
> - At 224 pixels, comparing all pairs is only 4% of the work of ViT-B/16. The MLP is the largest part.
> - For the same mark, a ResNet needs 2.8, 3.0 and 6.0 times more compute than the three smallest ViTs by our reading. The paper says 2 to 4.
> - A ResNet in front adds 1.77 points to B/32, for 1.9 times the compute. For L/16 it adds almost nothing.
> - ViT had not stopped improving at the largest size that the authors tried.

## Check yourself

<details><summary>ViT-L/32 is a larger model than ViT-B/16, but it costs less. Why?</summary>

Its patches are larger: $$7 \times 7 = 49$$ patches in place of 196. With a quarter of the tokens, it does less work, although each token is longer and there are twice as many layers.

</details>

<details><summary>Why does a second round of 7 epochs exactly double the bill?</summary>

The work for one picture stays the same, and the model reads twice as many pictures. ViT-L/16 goes from 783 to 1,567 exaFLOPs. (The numbers are rounded after doubling.)

</details>

Next: if you have more compute to spend, [which part of the model should you grow?](vit-shape-speed-and-axial-attention.md)

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Google's code](https://github.com/google-research/vision_transformer) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)
<!--PAGE
slug: vit-shape-speed-and-axial-attention
title: "Deeper, Wider or Finer? The Shape and Speed of a ViT"
description: "Where should extra compute go: more layers, longer tokens or smaller patches? Then a stopwatch test, and a way to look along rows and columns only."
covers: "Appendix D.2, D.5 and D.6, Figures 8, 12 and 13"
-->

A small kitchen wants to cook better food. It can add more cooks in a row, so that each dish passes through more hands. It can give each cook a bigger table. Or it can cut the vegetables finer. All three cost money. Which one should it choose?

A ViT has the same three choices: more layers, longer tokens, or smaller patches. The appendix tests them one at a time.

## Grow one thing at a time {§D.2}

> [!PAPER] · Appendix D.2 · page 16
> [![Appendix D.2: depth helps most, width least, smaller patches help without new parameters](/img/papers/vit/p5-d2.png)](/img/papers/vit/p5-d2.png)
>
> **What it says:** "scaling the depth results in the biggest improvements", but "diminishing returns are already visible after 16 layers". Width gives "the smallest changes". Smaller patches show "surprisingly robust improvements without introducing parameters".
>
> **What it means:**
>
> The base kitchen has 8 cooks: 8 layers, tokens of 1,024 numbers, an MLP of 2,048, and patches of 32 pixels. Each test changes one of these and keeps the rest.
>
> The last point is the nicest. With finer patches, the model has no more parameters to learn. It only looks at the same picture in smaller pieces, and so it has more to compare.

> [!PAPER] · Figure 8 · page 16
> [![Figure 8: accuracy when one dimension grows](/img/papers/vit/p5-figure8.png)](/img/papers/vit/p5-figure8.png)
>
> **What it says:** "Scaling different model dimensions of the Vision Transformer." The left plot is ImageNet with five examples for each class. The right plot is a mean over several tasks.
>
> **What it means:**
>
> All lines cross at the base model, where the relative compute is $$10^0 = 1$$. To the right, a steeper line is a better way to spend. Among the single changes, the yellow depth line climbs highest and the pink width line stays lowest. The blue line grows everything at once, and it ends highest of all, for the most compute.
>
> Look left of the crossing too. There the depth line falls fastest. Taking layers away hurts most, so depth matters in both directions.

How much does each change cost? We can answer with the formula from [the last page](part-5-scaling-and-inside-vit.md). One thing differs. Here the MLP is only $$2D$$ wide, not $$4D$$, so its part is $$4ND^2$$ and one layer costs $$8ND^2 + 2N^2D$$:

{{FIG:p5_grow|The same step in size costs very different things. Halving the patch side almost leaves the number of parameters alone, but it makes four times the work.}}

Halving the patch side gives $$4$$ times as many patches. So the compute grows 3.95 times, while the parameters even fall a little, to 0.97 times, because the first projection reads smaller patches. This is why the authors write that "compute might be a better predictor of performance than the number of parameters".

> [!NOTE]
> The text speaks of depth "up until 64 layers". In Figure 8, the last depth point lies near 6 times the compute of the base. By our count, 64 layers would cost 7.7 times. The paper does not explain the difference, so we only report it.

The advice at the end of D.2 is modest: "scaling all dimensions proportionally results in robust improvements". The blue line, which grows everything, is never far from the best one.

## When does the square start to hurt? {§D.5}

> [!PAPER] · Appendix D.5 · pages 18 and 19
> [![D.5: real speed is not always well predicted by FLOPs](/img/papers/vit/p5-d5-a.png)](/img/papers/vit/p5-d5-a.png)
> [![D.5: timing on a TPUv3 and the largest batch size](/img/papers/vit/p5-d5-b.png)](/img/papers/vit/p5-d5-b.png)
>
> **What it says:** Real speed is "not always well predicted by theoretical FLOPs". The "theoretical bi-quadratic scaling of ViT with image size only barely starts happening for the largest models at the largest resolutions".
>
> **What it means:**
>
> "Bi-quadratic" means to the power of four. Make the picture twice as wide, and it has 4 times as many patches. Then there are $$4 \times 4 = 16$$ times as many pairs. That sounds terrible. The authors measured it, and for most sizes the terrible part does not show.

Why not? Look at one layer again. The pairs cost $$2N^2D$$ and all the rest costs $$12ND^2$$. They are equal when:

$$
2N^2D = 12ND^2 \quad\Rightarrow\quad N = 6D
$$

| Symbol | Meaning | ViT-B/16 |
|---|---|---|
| $$N$$ | tokens where the pairs cost as much as the rest | 4,608 |
| $$D$$ | numbers in one token | 768 |

So ViT-B/16 needs $$6 \times 768 = 4{,}608$$ tokens before the pairs are half of the work. That is a picture of about 1,086 pixels on each side. At 224 pixels it has 196 patches, more than twenty times fewer. The square is there, but it is still small.

> [!PAPER] · Figure 12 · page 19
> [![Figure 12: speed and largest batch size for several picture sizes](/img/papers/vit/p5-figure12.png)](/img/papers/vit/p5-figure12.png)
>
> **What it says:** "ViT models have speed comparable to similar ResNets." And "ViT models are clearly more memory-efficient".
>
> **What it means:**
>
> Left: how many pictures one core reads in a second. Every line falls as the pictures grow. The lines of a ViT and of a ResNet of the same class run close together.
>
> Right: how many pictures fit into the memory of one core at once. Higher is better. Look at 512 pixels. ViT-H/14, a very large model, still fits more pictures than the ResNet R152x4.

### Our stopwatch

We timed three networks on our own machine, with pictures of five sizes. Each time is for a batch of 16 pictures, divided by 16:

[![Terminal: milliseconds for one picture at five sizes](/img/papers/vit/p5-run-shape.png)](/img/papers/vit/p5-run-shape.png)

{{FIG:p5_speed|Time for one picture on our machine. From 224 to 512 pixels, ViT-B/16 needs 7.8 times as long. The number of patches grows 5.2 times, and the number of pairs 27.3 times.}}

From 224 to 512 pixels, the count by formula grows 6.1 times and our clock says 7.8 times. Both are far closer to 5.2, the growth of the patches, than to 27.3, the growth of the pairs. So we see the same thing as the authors: the square barely starts.

On our machine the ResNet-50 is faster than ViT-B/16 at every size. That does not contradict Figure 12. ResNet-50 is a smaller network, its closest partner in the figure is ViT-B/32, and our chip is not a TPU.

## Look along rows and columns {§D.6}

What if you do want very large pictures? Then the square must go. One idea: a patch does not look at all others. First it looks along its own row. Then it looks along its own column.

Think of a cinema. You want to pass a message from any seat to any other seat. Everyone whispers along the row. Then everyone whispers along the column. After two steps, the message can be everywhere.

> [!PAPER] · Appendix D.6 · page 19
> [![D.6: what axial attention is](/img/papers/vit/p5-d6-a.png)](/img/papers/vit/p5-d6-a.png)
> [![D.6: the Axial Transformer block](/img/papers/vit/p5-d6-b.png)](/img/papers/vit/p5-d6-b.png)
>
> **What it says:** Axial attention runs several attentions, "each along a single axis of the input tensor". In the new ViT block there is "a row-self-attention plus an MLP followed by a column-self-attention plus an MLP".
>
> **What it means:**
>
> "Axis" is a direction: along the row or along the column. The authors tried this in two places. AxialResNet replaces the $$3 \times 3$$ convolutions of a ResNet-50 with it. Axial-ViT replaces each block of ViT with two.

Count the pairs for a picture of $$H \times W$$ patches:

$$
\text{full: } (HW)^2 \qquad\qquad \text{rows, then columns: } HW\,(W + H)
$$

Each of the $$HW$$ patches meets $$W$$ patches in its row, and then $$H$$ in its column. For $$14 \times 14$$ patches, full attention has $$196 \times 196 = 38{,}416$$ pairs. Rows and columns have $$196 \times 28 = 5{,}488$$, seven times fewer.

{{SCENE:pp_vt_axial|One patch of a 14 × 14 picture asks a question. In full attention it meets all 196 patches. Along its row it meets 14, and along its column 14. The last button shows why two steps are enough: news from one patch reaches its row, and then every column.}}

Our version in PyTorch is short, because a row is just a short sequence. `attend` is ordinary self-attention from our script. It takes a stack of sequences and treats each one alone:

```python
def row_attention(g):                            # g: (H, W, D). Every row is its own short sequence
    return attend(g)


def column_attention(g):                         # the same, after a turn of the grid
    return attend(g.transpose(0, 1)).transpose(0, 1)
```

We checked it against full attention where a mask closes everything outside the row. The largest difference is $$6.0 \times 10^{-8}$$, which is rounding. We also changed one corner patch of a small $$4 \times 4$$ picture. After the row step, 4 of 16 outputs change. After the column step, all 16 do.

> [!PAPER] · Figure 13 and Appendix D.6 · pages 19 and 20
> [![Figure 13: accuracy of axial models against compute and speed](/img/papers/vit/p5-figure13.png)](/img/papers/vit/p5-figure13.png)
> [![D.6: both axial models do better than their ViT-B counterpart](/img/papers/vit/p5-d6-c.png)](/img/papers/vit/p5-d6-c.png)
> [![D.6: it costs more compute because each block becomes two](/img/papers/vit/p5-d6-d.png)](/img/papers/vit/p5-d6-d.png)
>
> **What it says:** Both axial ViTs "do better than their ViT-B counterpart in terms of performance, but it comes at the cost of more compute". Each block is "replaced by two Axial Transformer blocks", so there is an "extra MLP".
>
> **What it means:**
>
> This sounds odd. Fewer pairs, but more work? You already know the reason: the pairs are only a few percent of the bill. Axial-ViT saves there, and then pays for a second MLP and a second set of projections.
>
> By our count, the two axial blocks of B/16 cost 1.92 times one plain block. So we cannot tell how much of the better accuracy comes from axial attention and how much from more compute. (The caption calls both plots "left". The second one is the right plot.)

{{FIG:rk5_axial|Fewer pairs, and still a higher bill. At 196 patches the saving is small, and the second MLP is large.}}

> [!PAPER] · Footnote 3 · page 19
> [![Footnote 3: the axial implementation is very slow on TPUs](/img/papers/vit/p5-footnote3.png)](/img/papers/vit/p5-footnote3.png)
>
> **What it says:** The implementation "is very slow on TPUs". Large experiments "may be unlocked by a carefully optimized implementation".
>
> **What it means:**
>
> AxialResNet50 looks good when you count FLOPs, and terrible when you look at the clock. In the right plot of Figure 13 it stands alone at the slow end. Counting work and measuring time are two different tests. A design must pass both.

> [!TAKEAWAYS]
> - Growing the depth helped most, the width least. Growing everything together was a safe choice.
> - Smaller patches improve the model with almost no change in parameters. They cost compute: half the side, about 4 times the work.
> - The pairs cost as much as the rest only at $$N = 6D$$ tokens. For ViT-B/16 that is a picture of about 1,086 pixels.
> - So the feared square "only barely starts" at usual picture sizes. Our clock agrees: 7.8 times the time for 5.2 times the patches.
> - Axial attention looks along rows, then columns. It has 7 times fewer pairs at 14 × 14, but two blocks for each one, so 1.92 times the compute.

## Check yourself

<details><summary>You halve the patch side from 16 to 8. What happens to the patches and to the pairs?</summary>

There are 4 times as many patches, and 16 times as many pairs. The number of parameters hardly changes.

</details>

<details><summary>At which picture sizes would axial attention save a lot of compute?</summary>

Only at very large ones. The two blocks do about twice the other work, so the pairs must first be more than half of the bill. For ViT-B/16 the two are equal near 69 × 69 patches, a picture of about 1,100 pixels. At 128 × 128 patches, 2,048 pixels, axial attention needs 55% less.

</details>

Next, we open the model and look at [what it learned](vit-filters-and-positions.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Axial attention, Ho et al.](https://arxiv.org/abs/1912.12180) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)
<!--PAGE
slug: vit-filters-and-positions
title: "What the First Layer Learned: Filters and Positions"
description: "Nobody told ViT what an edge is, or that a picture has rows and columns. We open a released model and find both. Then we shuffle a picture, to see what happens without positions."
covers: "§4.5 (filters, positions), Figure 7 (left, centre), Appendix D.3 and D.4, Table 8, Figures 9 and 10"
-->

Empty a jigsaw puzzle on the table. On the back of every piece stands a number: 1, 2, 3 and so on. Nobody tells you how wide the puzzle is. Could you still find out which pieces lie above each other?

ViT has this problem. It gets 196 pieces, and each place has its own list of numbers to learn. Nobody tells it that place 15 lies just below place 1. This page shows that it finds out.

## The first look at the pixels {§4.5}

> [!PAPER] · §4.5 · page 8
> [![Section 4.5: the principal components of the embedding filters](/img/papers/vit/p5-inspect-filters.png)](/img/papers/vit/p5-inspect-filters.png)
>
> **What it says:** The main parts of the filters "resemble plausible basis functions for a low-dimensional representation of the fine structure within each patch".
>
> **What it means:**
>
> The first layer compares each patch with $$D$$ stored patterns, called filters. Each result says how strongly that pattern occurs. ViT-L/32 has 1,024 of them. That is too many to look at, so the authors show a summary: the 28 directions in which the filters differ most.

> [!PAPER] · Figure 7 · page 9
> [![Figure 7: filters, position similarity and attention distance](/img/papers/vit/p5-figure7.png)](/img/papers/vit/p5-figure7.png)
>
> **What it says:** "**Left:** Filters of the initial linear embedding of RGB values of ViT-L/32. **Center:** Similarity of position embeddings of ViT-L/32." The right part is about attention.
>
> **What it means:**
>
> Three looks inside one family of models. This page explains the left and the centre. The right plot has [its own page](vit-where-the-model-looks.md).

How do you find the main directions of 1,024 filters? A direction is a small pattern, such as a dark stripe beside a light one. We look for the pattern in which the filters differ most, then for the next one, and so on.

Put each filter into one row of a table $$W$$ and subtract the mean row. Then a standard method splits the table and sorts the patterns by strength:

$$
W - \bar{W} = U\,S\,V^{\top}
$$

| Symbol | Meaning | ViT-L/32 |
|---|---|---|
| $$W$$ | the filters, one in each row | 1,024 × 3,072 |
| $$\bar{W}$$ | the mean filter | 3,072 numbers |
| $$V$$ | the directions, each one a small colour picture | the first 28 are shown |
| $$S$$ | the strengths $$s_1, s_2, \ldots$$: how much the filters differ in each direction | sorted, large first |
| $$U$$ | with $$S$$, how much of each direction a filter uses | not shown |

This is the singular value decomposition, and the directions are called **principal components**. The share of direction $$i$$ is $$s_i^2 / \sum_j s_j^2$$. Say the strengths are 3, 2 and 1. Then the first direction holds $$9 / 14 = 64\%$$ of all differences.

We ran it on the released ViT-L/32:

[![The 28 main directions of the filters of the released ViT-L/32](/img/papers/vit/p5-run-filters.png)](/img/papers/vit/p5-run-filters.png)

You see spots, rings, stripes and colour contrasts: green against pink, orange against blue. Nobody designed them. They are not the same pictures as in the paper. Our model studied ImageNet-21k, and the paper does not say which ViT-L/32 it drew. The kind of pattern is the same.

We also asked what these directions are good for. We took 9,800 real patches and kept only what the 28 directions can express. That left 0.9% of the differences between the patches, no more than 28 random directions keep. The best 28 directions for plain copying would keep 92.3%.

So these directions do not make a small copy of the picture. Most of a patch is its plain brightness, and a copy must keep that. The pictures above show contrasts and detail instead, like the "fine structure" in the paper's words.

> [!NOTE]
> Our pictures were enlarged from 160 to 224 pixels, so they have little fine detail. Sharper pictures would give a somewhat different percentage.

## The model finds the grid {§4.5}

> [!PAPER] · §4.5 · page 8
> [![Section 4.5: closer patches have more similar position embeddings](/img/papers/vit/p5-inspect-pos.png)](/img/papers/vit/p5-inspect-pos.png)
>
> **What it says:** "closer patches tend to have more similar position embeddings". Also, "the row-column structure appears".
>
> **What it means:**
>
> The position embedding of a place is a list of numbers that training fills in. It starts out random. If two places end up with similar lists, the model treats them as related. And it is the near places that end up similar.

"Similar" is measured with the cosine:

$$
\cos(u, v) = \frac{u \cdot v}{\lVert u \rVert\, \lVert v \rVert}
$$

It is 1 when two lists point the same way, 0 when they stand at a right angle, and −1 when they are opposite. Take $$u = (3, 4)$$ and $$v = (4, 3)$$. Then $$u \cdot v = 24$$, both lengths are 5, and the cosine is $$24 / 25 = 0.96$$.

Now compare each of the 49 places of ViT-L/32 with all 49:

[![Similarity of the 49 positions of ViT-L/32](/img/papers/vit/p5-run-positions.png)](/img/papers/vit/p5-run-positions.png)

Each small square asks for one place. Yellow is most similar. In every square the yellow spot sits at the place itself, and a bright cross runs through it: its row and its column.

{{SCENE:pp_vt_like|The same numbers as a landscape. Choose a place, and the height shows how similar every other place of the 7 × 7 grid is. A ridge runs along the row and another along the column. Nobody told the model that rows and columns exist.}}

{{FIG:p5_poslike|Mean similarity between two places, in three released models. Places that touch are most alike. Places in the same row or column are alike too. Places that share neither are not.}}

> [!PAPER] · Figure 10 · page 18
> [![Figure 10: position similarity of ViT-L/16 under three training recipes](/img/papers/vit/p5-figure10.png)](/img/papers/vit/p5-figure10.png)
>
> **What it says:** "Position embeddings of models trained with different hyperparameters."
>
> **What it means:**
>
> The same model, ViT-L/16, trained in three ways. In all three, near places are similar. But the pattern differs. One shows round spots, and the others show finer stripes. So the grid is found every time, and the details depend on the recipe.

## Does it need to find the grid by itself? {§D.4}

People could simply tell the model about rows and columns. The authors tried four ways:

> [!PAPER] · Appendix D.4 · page 17
> [![D.4: four ways to encode the position](/img/papers/vit/p5-d4-bullets.png)](/img/papers/vit/p5-d4-bullets.png)
>
> **What it says:** No position at all, "a *bag of patches*". One number in "raster order". Two halves, "X-embedding, and Y-embedding, each with size $$D/2$$". Or "the relative distance between patches".
>
> **What it means:**
>
> Think of four ways to seat people in a hall. No seat numbers. Seats numbered from 1 to 196, row by row from the top: that is raster order. A row and a column on each ticket. Or no fixed seats, only "three places before me".

{{FIG:rk5_seats|The four tickets, with the accuracy of each from the first column of Table 8. The fourth one is not added at the start. It works inside the attention.}}

The two-dimensional way joins two short lists, one for the column and one for the row:

$$
p_{(x, y)} = [\,X_x\,;\;Y_y\,] \qquad X_x,\, Y_y \in \mathbb{R}^{D/2}
$$

With $$D = 768$$, each half has 384 numbers. Two places in the same row share the whole second half. So the grid is built in, and the table is small: 14 + 14 short lists in place of 196 long ones.

The relative way changes the attention score. If patch 31 looks at patch 28, the offset is $$31 - 28 = 3$$. Each offset $$p_q - p_k$$ has its own learned list $$r$$:

$$
\text{score}_{qk} = \frac{q \cdot k}{\sqrt{D_h}} + \frac{q \cdot r_{\,p_q - p_k}}{\sqrt{D_h}}
$$

The first part asks "does the content fit?". The second asks "does the distance fit?". Here $$q$$ and $$k$$ are the query and the key from [Attention by Hand](vit-attention-by-hand.md), and $$D_h$$ is the size of a head. The paper describes this in words, and the formula is our writing of it. For example, take $$q = (1, 2, 0, 1)$$, $$k = (2, 1, 3, 0)$$ and $$r = (1, 0, 2, 0)$$, so $$D_h = 4$$. The score is $$4/2 + 1/2 = 2.5$$.

> [!PAPER] · Appendix D.4 · pages 17 and 18
> [![D.4: where to add the position, part one](/img/papers/vit/p5-d4-place-a.png)](/img/papers/vit/p5-d4-place-a.png)
> [![D.4: where to add the position, part two](/img/papers/vit/p5-d4-place-b.png)](/img/papers/vit/p5-d4-place-b.png)
>
> **What it says:** They add the positions once at the start, or "at the beginning of each layer", or at each layer but "shared between layers".
>
> **What it means:**
>
> Maybe the model forgets the seat number on the way up. Then it would help to say it again on every floor. In the second way each floor has its own table of positions. In the third, "shared", all floors use the same table.

> [!PAPER] · Table 8 and Appendix D.4 · pages 17 and 18
> [![Table 8: accuracy with different position embeddings](/img/papers/vit/p5-table8.png)](/img/papers/vit/p5-table8.png)
> [![D.4: a large gap without positions, little difference between the ways](/img/papers/vit/p5-d4-result.png)](/img/papers/vit/p5-d4-result.png)
>
> **What it says:** There is "a large gap" between no positions and some positions, and "little to no difference between different ways of encoding positional information".
>
> **What it means:**
>
> Without positions the model gets 61.38%. With any kind it gets between 63.96% and 64.29%. So positions are worth about 2.8 points against the default, and all seven results with positions lie within 0.33 points.
>
> The authors guess why. There are only 14 × 14 places. A grid that small is easy to learn, whatever way you write the numbers.

The surprise may be how *good* the bag of patches is. It lost all order and still gets 61.38%. Many pictures can be named from their pieces alone.

### Shuffle a picture

Without positions, the order of the patches truly means nothing. We tested it on ViT-B/16. We cut 50 pictures into 196 patches, shuffled them, and read the 1,000 class scores.

[![Terminal: similarity in three models, and the shuffle test](/img/papers/vit/p5-run-posterm.png)](/img/papers/vit/p5-run-posterm.png)

{{FIG:rk5_shuffle|With positions, a shuffled picture is a different picture. Without them, it is the same bag.}}

With positions, shuffling drops the right answers from 80% to 14%. When we set the positions to zero, no score changes by more than $$2.2 \times 10^{-5}$$. That is rounding.

But accuracy is then 18% in both cases. This does not contradict the 61.38% of Table 8. Their model *learned* without positions. Ours learned with them, and then we took them away.

The tests differ too. Theirs teaches a new classifier from five pictures per class. Ours uses the finished classifier on 50 pictures. Ours shows only that the order stops mattering.

## Who speaks for the picture? {§D.3}

> [!PAPER] · Appendix D.3 · pages 16 and 17
> [![D.3: the class token is taken as image representation](/img/papers/vit/p5-d3-a.png)](/img/papers/vit/p5-d3-a.png)
> [![D.3: averaging the patches first performed very poorly](/img/papers/vit/p5-d3-b.png)](/img/papers/vit/p5-d3-b.png)
> [![D.3: the difference is explained by the learning rate](/img/papers/vit/p5-d3-c.png)](/img/papers/vit/p5-d3-c.png)
>
> **What it says:** A first try without the extra [class] token, "globally average-pooling (GAP)" all patches, "performed very poorly". But the difference "is fully explained by the requirement for a different learning-rate".
>
> **What it means:**
>
> To name a picture, you need one list of numbers. ViT uses an extra token as a speaker for the others. ResNets take the average of all places. The average failed at first, and it would have been easy to write "ViT needs a class token".
>
> The authors looked again. With a smaller learning rate, the average works just as well.

> [!PAPER] · Figure 9 · page 17
> [![Figure 9: class token and average pooling during training](/img/papers/vit/p5-figure9.png)](/img/papers/vit/p5-figure9.png)
>
> **What it says:** "Both work similarly well, but require different learning-rates."
>
> **What it means:**
>
> Orange is the average with the learning rate of the class token, $$8 \times 10^{-4}$$. It lags behind all the way. Green is the average with $$3 \times 10^{-4}$$, and it ends beside the blue class token. The lesson is wider than this paper: before you blame a design, tune it.

> [!TAKEAWAYS]
> - The first layer learns spots, stripes and colour contrasts by itself.
> - Position embeddings start out random and end up as a map. In ViT-L/32, touching places have a mean cosine of 0.62, and places that share no row or column have −0.10.
> - Any kind of position beats none by about 2.8 points. Which kind hardly matters.
> - Without positions, a shuffled picture gives the same scores as the original.
> - The [class] token and the plain average work equally well, if each gets its own learning rate.

## Check yourself

<details><summary>Why do hand-made two-dimensional positions not help?</summary>

Because the model finds the grid by itself. Its learned embeddings already show rows and columns.

</details>

Next: the heads. Do they look at the neighbours, or at the [whole picture](vit-where-the-model-looks.md)?

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the released ViT-L/32](https://huggingface.co/google/vit-large-patch32-224-in21k) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)
<!--PAGE
slug: vit-where-the-model-looks
title: "Where the Model Looks: Attention Distance and Rollout"
description: "How far does each head look, and which patches does the answer come from? We measure all 384 heads of ViT-L/16, then hide the patches that the map calls important."
covers: "§4.5 (attention), Figure 6, Figure 7 (right), Figures 11 and 14, Appendix D.7 and D.8"
-->

Watch a group of people in a museum. One stands with their nose at the canvas and studies a brush stroke. Another stands far back and sees the whole wall. You can learn much about a group if you know who looks how far.

A head in ViT is such a visitor. Every head could look at the whole picture from the first layer on. This page measures how far each one really looks.

## How far does a head look? {§4.5}

> [!PAPER] · §4.5 · page 8
> [![Section 4.5: the average distance over which information is integrated](/img/papers/vit/p5-inspect-dist.png)](/img/papers/vit/p5-inspect-dist.png)
>
> **What it says:** "we compute the average distance in image space across which information is integrated, based on the attention weights". It is "analogous to receptive field size in CNNs".
>
> **What it means:**
>
> In a CNN, a first-layer filter sees only a few pixels. That is its **receptive field**, and the designer fixed it. In ViT nobody fixes it. So we can ask what the model chose.

A head gives every patch a share of its attention. The shares add up to 1. Multiply each share by how far away that patch is, and add:

$$
d_i = \sum_{j} A_{ij}\, \lVert p_i - p_j \rVert
$$

| Symbol | Meaning |
|---|---|
| $$i$$ | the patch that asks |
| $$j$$ | the patch that is looked at |
| $$A_{ij}$$ | the share of attention that $$i$$ gives to $$j$$ |
| $$p_i,\ p_j$$ | the centres of the two patches, in pixels |
| $$\lVert p_i - p_j \rVert$$ | the straight distance between them |
| $$d_i$$ | the mean distance for patch $$i$$ |

This is an ordinary weighted average. The paper explains it in words (Appendix D.7), and the symbols are ours.

Try three patches in a row, 16 pixels apart. The first one asks, and gives shares of 0.5, 0.3 and 0.2. Then $$d = 0.5 \times 0 + 0.3 \times 16 + 0.2 \times 32 = 11.2$$ pixels. If it looked only at itself, $$d$$ would be 0.

For one head, we average $$d_i$$ over all patches and over many pictures. That gives one dot:

> [!PAPER] · Figure 11 · page 18
> [![Figure 11: attention distance of all heads, for ViT-L/16 and a hybrid](/img/papers/vit/p5-figure11.png)](/img/papers/vit/p5-figure11.png)
>
> **What it says:** "Attention distance was computed for 128 example images". "Each dot shows the mean attention distance across images for one of 16 heads at one layer."
>
> **What it means:**
>
> The left plot is ViT-L/16, and it is the same as the right part of [Figure 7](vit-filters-and-positions.md). The right plot is a hybrid with a ResNet in front. Each column of dots is one layer. At the left, the dots spread from near 10 pixels up to 110. At the right, they all sit together near 110.

{{FIG:rk5_visitors|Two heads of the first layer of ViT-L/16, by our measurement. Both could see the whole picture. One of them chooses to stand close.}}

### We measured all 384 heads

The JFT models are not public. So we took the released ViT-L/16, pre-trained on ImageNet-21k, and 128 pictures of our own. It has 24 layers with 16 heads, 384 in all. We leave out the [class] token, which has no place in the picture. Then we scale the remaining shares so that they add up to 1 again.

{{FIG:p5_distance|Attention distance of every head of ViT-L/16, one dot each. In the low layers, some heads look at near patches and others far across the picture. From layer 13 on, every head looks far. The dashed line is a head that looks everywhere evenly.}}

[![Terminal: shortest, mean and longest attention distance for ten layers](/img/papers/vit/p5-run-distance.png)](/img/papers/vit/p5-run-distance.png)

How large is "far"? The picture is 224 pixels wide. A head that looks at all patches evenly would have a mean distance of 116 pixels. So a head near 116 may look everywhere. It may also look at a few special places wherever they are. The distance alone cannot tell the two apart.

> [!PAPER] · §4.5 and Appendix D.7 · pages 8 and 20
> [![Section 4.5: what the heads do in low and high layers](/img/papers/vit/p5-inspect-heads.png)](/img/papers/vit/p5-inspect-heads.png)
> [![Appendix D.7: the distance varies across heads in lower layers](/img/papers/vit/p5-d7.png)](/img/papers/vit/p5-d7.png)
>
> **What it says:** "some heads attend to most of the image already in the lowest layers". Others "have consistently small attention distances in the low layers". Near looking is "less pronounced in hybrid models". And "the attention distance increases with network depth".
>
> **What it means:**
>
> Three findings. First, the freedom to look far is used at once. A CNN needs many layers for that. Second, some low heads still choose to look near, as a convolution must. Third, in hybrids this is weaker. The authors suggest that near looking "may serve a similar function as early convolutional layers in CNNs".

Our run agrees on the main points. In layer 1 the shortest head reaches 25.7 pixels and the longest 118.2. In layers 1 to 6, 11 of 96 heads stay below 40 pixels. In layers 13 to 24, none of 192 does.

One detail differs. The appendix says that the distance "increases for all heads" with depth. In our model the mean first falls, from 99.4 pixels in layer 1 to 76.1 in layer 6. Then it climbs to 114.9 in layer 24. We did not measure a hybrid.

## From attention to a map {§D.8}

Now the second question. Which patches does the *answer* come from?

> [!PAPER] · Figure 6 · page 8
> [![Figure 6: three pictures and their attention maps](/img/papers/vit/p5-figure6.png)](/img/papers/vit/p5-figure6.png)
>
> **What it says:** "Representative examples of attention from the output token to the input space."
>
> **What it means:**
>
> Left the picture, right the same picture with the unattended parts made dark. The dog, the plane and the snake stay bright. Nobody told the model where they are. It only ever saw labels for whole pictures. (The caption points to D.7 for details. The method is in D.8.)

> [!PAPER] · Appendix D.8 · page 20
> [![Appendix D.8: attention rollout](/img/papers/vit/p5-d8.png)](/img/papers/vit/p5-d8.png)
>
> **What it says:** "we averaged attention weights of ViT-L/16 across all heads and then recursively multiplied the weight matrices of all layers".
>
> **What it means:**
>
> Why not simply look at the last layer? Because a patch in the last layer is no longer only that patch. In the layers below, it has listened to others. If the [class] token looks at patch B, and B had listened to patch A, then part of the message comes from A.

The method is called **attention rollout**. It comes from a paper about language models:

> [!PAPER] Abnar and Zuidema (2020), Attention flow · §3 · page 3
> [![Attention rollout: Equation 1](/img/papers/vit/p5-rollout-eq.png)](/img/papers/vit/p5-rollout-eq.png)
> [![The residual connection as an identity matrix](/img/papers/vit/p5-rollout-residual.png)](/img/papers/vit/p5-rollout-residual.png)
>
> **What it says:** "we recursively multiply the attention weights matrices in all the layers below". And for the shortcut around each layer: "we add an identity matrix to the attention matrix and re-normalize the weights".
>
> **What it means:**
>
> It is like tracing gossip. Ann heard 80% from Bob, and Bob heard all of it from Cem. Then 80% of what Ann knows is Cem's. To follow a chain, you multiply. If there are several chains, you add them. That is what a matrix product does.

In symbols, for the layers $$l = 1$$ to $$L$$:

$$
\hat{A}_l = \tfrac{1}{2} A_l + \tfrac{1}{2} I \qquad\qquad R = \hat{A}_L \cdots \hat{A}_2\, \hat{A}_1
$$

| Symbol | Meaning |
|---|---|
| $$A_l$$ | the attention of layer $$l$$, averaged over its heads |
| $$I$$ | the identity: each token looks only at itself |
| $$\tfrac12$$ | half comes through attention, half through the shortcut |
| $$R$$ | the rollout. Its first row belongs to the [class] token |

The half is a choice of the method, not a measured fact. A real layer does not mix in equal parts.

Here is a small case with three tokens: [class], patch A and patch B, and two layers. In layer 1, A and B listen only to themselves, and [class] gives shares (0.2, 0.6, 0.2). In layer 2, [class] gives (0.2, 0.2, 0.6). So the last layer alone says: [class] looks at B.

Now multiply the two layers, still without shortcuts. A gets $$0.2 \times 0.6 + 0.2 \times 1 = 0.32$$. In all, [class] ends with (0.04, 0.32, 0.64). A has grown, because layer 1 had already brought news from it.

With the shortcut, the layer-2 row of [class] becomes $$(0.6, 0.1, 0.3)$$. Its layer-1 row becomes $$(0.6, 0.3, 0.1)$$. In layer 1, A and B only look at themselves. So:

1. Share of [class]: $$0.6 \times 0.6 = 0.36$$.
2. Share of A: $$0.6 \times 0.3 + 0.1 \times 1 = 0.28$$.
3. Share of B: $$0.6 \times 0.1 + 0.3 \times 1 = 0.36$$.

The last layer alone gave A 0.2 and B 0.6. In the rollout they are much closer.

{{SCENE:pp_vt_roll|The small example as pipes. Each pipe is as thick as the share that flows through it. Press the buttons: first only the last layer, then both layers, then both with their shortcuts. The table shows what reaches [class] at the top.}}

```python
def rollout(layers):
    """layers: one (T, T) attention matrix for each layer, the mean over its heads"""
    out = torch.eye(layers[0].shape[-1], dtype=layers[0].dtype, device=layers[0].device)
    for A in layers:
        A = 0.5 * A + 0.5 * torch.eye(A.shape[-1], dtype=A.dtype, device=A.device)     # the residual path keeps half
        out = A @ out
    return out
```

To draw a map, take the first row of $$R$$ and drop its first number, which points at [class] itself. The other 196 numbers belong to the patches. Lay them out as 14 × 14 and make large ones bright. Our maps, from the released ViT-L/16 that was fine-tuned on ImageNet:

[![Six pictures and their rollout maps](/img/papers/vit/p5-run-rollout.png)](/img/papers/vit/p5-run-rollout.png)

They are softer than the ones in Figure 6. We stretch each map so that its weakest patch is black and its strongest is fully bright. Even so, the strongest 20% of the patches hold only 27% of the rollout. The truck and the radio stand out. The parachute and the church do not.

> [!PAPER] · Figure 14 · page 21
> [![Figure 14: 128 more attention maps, chosen at random](/img/papers/vit/p5-figure14.png)](/img/papers/vit/p5-figure14.png)
>
> **What it says:** "Further example attention maps as in Figure 6 (random selection)."
>
> **What it means:**
>
> The last two words matter. Anyone can find three pretty examples. Here are 128 that nobody picked. Many show the object. Some are nearly black, or bright at an odd place. Showing those too is honest work.

## Does the map tell the truth?

A map can look right and still be only decoration. So we tested ours. If the bright patches matter, then hiding them should hurt. We took 200 pictures and painted grey over 20% of the patches, and then over 50%. Each time we chose the patches in three ways.

{{FIG:p5_hide|Right answers of ViT-L/16 after we hide patches. Hiding the patches with the most rollout hurts far more than hiding random ones or the ones with the least.}}

[![Terminal: accuracy with patches hidden](/img/papers/vit/p5-run-hide.png)](/img/papers/vit/p5-run-hide.png)

With nothing hidden, 81.0% are right. Hide the brightest half of the patches, and 32.5% are left. Hide a random half, and it is 65.5%. Hide the darkest half, and it is still 71.5%.

{{FIG:rk5_hidetest|The test in one picture. Cover the half that the map calls important, and most answers go wrong. Cover the other half, and most stay right.}}

So the map carries real information about what the model uses. This supports the paper's sentence that the model "attends to image regions that are semantically relevant for classification".

> [!WARNING] What this does not show
> Rollout is not an explanation of the decision. It follows attention only, and ignores what the MLPs do. Large grey areas are also unusual pictures for the model. And our pictures come from ImageNet, so the model may have seen them in training.

> [!TAKEAWAYS]
> - Attention distance is a weighted average of how far a head looks.
> - In the low layers, heads differ: in ours, from 21.0 to 121.2 pixels in layers 1 to 6. In the high layers they all look far.
> - Some low heads look near, like a convolution. They chose it.
> - Rollout multiplies the attention of all layers, so it finds the sources behind the sources.
> - Hiding the half with the most rollout cut our accuracy from 81.0% to 32.5%. A random half cut it to 65.5%.

## Check yourself

<details><summary>A head has a mean distance of 116 pixels. Does it look at everything?</summary>

Perhaps, but not for sure. An even look gives 116. A head that always picks a few special patches, near and far, can give the same mean.

</details>

Next: can a ViT learn from pictures that [have no labels at all](vit-masked-patch-prediction.md)?

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Attention rollout](https://arxiv.org/abs/2005.00928) · [the released ViT-L/16](https://huggingface.co/google/vit-large-patch16-224-in21k) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)
<!--PAGE
slug: vit-masked-patch-prediction
title: "Masked Patches: Can ViT Learn Without Labels?"
description: "Hide half of a picture and ask for the missing colours. The paper tried this game, and it helped, but less than labels. We follow the recipe and train a small copy of it."
covers: "§4.6, Appendix B.1.2"
-->

Half of a photo is covered with paper squares. You are asked: which colour is under this one? Beside it you see blue sky, so you say blue. At the next square you see a fish and two hands. Now you need to know what a fish looks like.

Nobody gave you a label. The photo itself was the teacher. This page is about the paper's first attempt to train ViT this way.

## The idea comes from BERT {§4.6}

> [!PAPER] · §4.6 · pages 8 and 9
> [![Section 4.6: much of the success of Transformers comes from self-supervised pre-training](/img/papers/vit/p5-selfsup-a.png)](/img/papers/vit/p5-selfsup-a.png)
> [![Section 4.6: masked patch prediction reaches 79.9% on ImageNet](/img/papers/vit/p5-selfsup-b.png)](/img/papers/vit/p5-selfsup-b.png)
>
> **What it says:** With "*masked patch prediction* for self-supervision", "our smaller ViT-B/16 model achieves 79.9% accuracy on ImageNet, a significant improvement of 2% to training from scratch, but still 4% behind supervised pre-training".
>
> **What it means:**
>
> In language, nobody labels billions of sentences. [BERT](/papers/bert) hides some words and learns to fill them in. The authors copy the game: hide patches, and fill them in.
>
> The 79.9% is not the share of good guesses in the game. First the model plays. Then it trains on ImageNet with labels, and 79.9% of its answers there are right. This is a "preliminary exploration": one short paragraph with one final score, and some details in the appendix.

> [!DEFINITION] Self-supervised learning
> The data makes its own questions and answers. You hide a part, and the hidden part is the right answer. No person has to label anything.

The three numbers in context: from scratch on ImageNet, ViT-B/16 gets 77.9%. With the game first, 79.9%. With labels first, Table 5 has 83.97% after 14 million pictures and 84.15% after 303 million. So the game closes about a third of the gap.

## The recipe, step by step {§B.1.2}

> [!PAPER] · Appendix B.1.2 · page 14
> [![B.1.2: corrupt half of the patch embeddings](/img/papers/vit/p5-b12-setup.png)](/img/papers/vit/p5-b12-setup.png)
>
> **What it says:** "we corrupt 50% of patch embeddings by either replacing their embeddings with a learnable [mask] embedding (80%), a random other patch embedding (10%) or just keeping them as is (10%)". Then "we predict the 3-bit, mean color (i.e., 512 colors in total) of every corrupted patch".
>
> **What it means:**
>
> Two steps: damage, then question. The damage happens after the first projection, on the token and not on the pixels. Attention comes later. The position is still added. So the model knows *where* the hole is, but not what was in it.

### Step 1: the damage

Of 196 patches, about 98 are chosen. Say we look at ten of them:

{{FIG:rk5_damage|Three kinds of damage. The model is asked about all ten, and it is not told which kind it got.}}

Why not hide all ten? The authors point to BERT, and BERT gives the reason:

> [!PAPER] Devlin et al. (2019), BERT · §3.1 · page 4
> [![BERT: the 80, 10, 10 rule](/img/papers/vit/p5-bert-801010.png)](/img/papers/vit/p5-bert-801010.png)
>
> **What it says:** There would be "a mismatch between pre-training and fine-tuning, since the [MASK] token does not appear during fine-tuning".
>
> **What it means:**
>
> Later, in real use, there are no holes. A model that has only ever been asked about holes may ignore the tokens it can see. So sometimes the token is real, and sometimes it is wrong. The model has to check every token against its neighbours.

### Step 2: the question

The model does not have to paint all 768 numbers of the patch. It only names the patch's mean colour, and only roughly. Each of red, green and blue runs from 0 to 255. Cut each range into 8 steps of 32. Eight steps are 3 bits, and $$8 \times 8 \times 8 = 512$$ colours.

$$
c = 64\left\lfloor \frac{\bar r}{32} \right\rfloor + 8\left\lfloor \frac{\bar g}{32} \right\rfloor + \left\lfloor \frac{\bar b}{32} \right\rfloor
$$

| Symbol | Meaning | Example |
|---|---|---|
| $$\bar r, \bar g, \bar b$$ | mean red, green and blue of the patch | 200, 120, 40 |
| $$\lfloor\;\rfloor$$ | round down to a whole number | 6, 3, 1 |
| $$c$$ | the number of the colour, from 0 to 511 | 409 |

The paper says only "3-bit, mean color". The way to number the colours is ours, and any order would do. For our orange patch: $$64 \times 6 + 8 \times 3 + 1 = 409$$.

{{FIG:rk5_pots|From a mean colour to one pot out of 512.}}

{{SCENE:pp_vt_pots|All 512 colours as a cube of paint pots. Choose a colour and follow the path: first along red, then green, then blue. A slightly different colour ends in the same pot. A step more red ends in the next one.}}

Now it is an ordinary classification. For each chosen patch, the model gives a share to each of the 512 colours:

$$
\mathcal{L} = -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \log p_i(c_i)
$$

$$\mathcal{M}$$ is the set of chosen patches, and $$c_i$$ is the right colour of patch $$i$$. $$p_i(c_i)$$ is the probability that the model gives to it. $$|\mathcal{M}|$$ counts the chosen patches.

Say there are two, and the model gives the right colours 0.5 and 0.25. Their penalties are $$-\ln 0.5 = 0.693$$ and $$-\ln 0.25 = 1.386$$. So the loss is $$(0.693 + 1.386)/2 = 1.040$$. A blind guess over all colours would cost $$\ln 512 = 6.24$$.

```python
def colour_class(p):
    """p: (..., 3 P P) with values -1..1 -> class 0..511"""
    mean = (p.reshape(*p.shape[:-1], 3, -1).mean(-1) + 1) * 127.5          # one mean for each channel, 0..255
    r, g, b = (mean / 32).floor().clamp(0, 7).long().unbind(-1)            # 8 steps of 32: 3 bits
    return 64 * r + 8 * g + b
```

### What else they tried

> [!PAPER] · Appendix B.1.2 · page 14
> [![B.1.2: three prediction targets and the training setup](/img/papers/vit/p5-b12-targets.png)](/img/papers/vit/p5-b12-targets.png)
>
> **What it says:** "1M steps (ca. 14 epochs) with batch size 4096 on JFT". They tried three targets: the mean colour, a "4 × 4 downsized version" of the patch, and "regression on the full patch using L2". "Surprisingly, we found that all worked quite well, though L2 was slightly worse."
>
> **What it means:**
>
> The size of the run: one million steps of 4,096 pictures are 4.1 billion looks at a picture. Divided by 303 million, that is 13.5 rounds. The paper rounds it to "ca. 14".
>
> The second target asks for 16 small colours in place of one. The third asks for every pixel. Choosing only 15% of the patches, as BERT does with its tokens, was "slightly worse" too in their few-shot tests. Remember these two: the page on [later models](vit-learning-without-labels.md) shows what became of the pixels, and of the share to hide.

> [!PAPER] · Appendix B.1.2 · page 14
> [![B.1.2: diminishing returns after 100k steps](/img/papers/vit/p5-b12-returns.png)](/img/papers/vit/p5-b12-returns.png)
>
> **What it says:** "we observed diminishing returns on downstream performance after 100k pretraining steps, and see similar gains when pretraining on ImageNet".
>
> **What it means:**
>
> After a tenth of the training, more steps helped less and less. And 1.3 million pictures gave a similar gain as 303 million. The paper gives no numbers for either.
>
> Our guess at the reason: to name a mean colour, looking at the neighbours is often enough, so the game runs out of lessons early.

## A small copy of the experiment

Does the game teach anything about *classes*? We tried it with a tiny ViT of 2.8 million numbers and 9,469 pictures of ten classes. The pictures are 96 pixels wide, cut into 64 patches of 12 × 12.

1. **Masked first.** 2,000 steps of filling in colours without labels, then 600 steps with labels.
2. **Labels only.** A random start and the same 600 steps with labels.
3. **Labels only, longer.** A random start and 2,600 steps with labels, so the same number of steps in total as the first.

[![Hidden patches, the colours that the model fills in, and the real pictures](/img/papers/vit/p5-run-masked.png)](/img/papers/vit/p5-run-masked.png)

At the top you see what the model gets. In the middle it has filled the holes. At the bottom stands the truth. It names the exact colour out of 512 for 31.0% of the hidden patches. Always naming the most common colour would be right for 6.2%.

{{FIG:p5_masked|Right answers on new pictures in our small copy. Each dot is one of three runs. The game helps when labels are used for a short time. The same number of steps with labels helps more.}}

[![Terminal: three runs of the small experiment](/img/papers/vit/p5-run-maskedterm.png)](/img/papers/vit/p5-run-maskedterm.png)

The order is the same in all three runs. Filling in colours first lifts the result from 52.1% to 65.7%. So colours do teach something about classes. But with labels for the whole time, the model gets 70.3%.

That is the story of the paper in small: better than from scratch, worse than with labels.

> [!WARNING] What this test does not show
> It is thousands of times smaller than the paper's run. Our third model used the labels of the *same* pictures for longer. The paper's supervised model saw labels for 303 million other pictures. So only the direction can be compared, not the sizes.

> [!TAKEAWAYS]
> - Masked patch prediction: choose half of the patches, damage them, and ask for their mean colour.
> - Of the chosen ones, 80% become [mask], 10% another patch, and 10% stay.
> - The mean colour is one of 512 classes, so the loss is ordinary cross-entropy.
> - ViT-B/16 reached 79.9%: 2 points above a start from zero, 4 points below pre-training with labels.
> - Our small copy shows the same order in each of three runs.

## Check yourself

<details><summary>Why does the model get asked about patches that were not changed at all?</summary>

So that it also learns to use what it sees. It does not know which tokens are real. It has to compare each one with its surroundings.

</details>

<details><summary>Patch A has the mean colour (90, 90, 90). What is its class?</summary>

Each channel: 90 / 32 = 2.8, so step 2. The class is 64 × 2 + 8 × 2 + 2 = 146.

</details>

This was the paper's last experiment. [The next page](part-6-impact-and-summary.md) reads its conclusion, and what other teams made of it.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [BERT](https://arxiv.org/abs/1810.04805) · [Google's code](https://github.com/google-research/vision_transformer) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)

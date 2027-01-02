---
title: "Scaling: What Does More Compute Buy?"
description: "Eighteen models, three families, one question: who learns most from the same amount of work? We rebuild the cost of every ViT in the study from its shape, and check the claim of 2 to 4 times less compute."
part: 5.1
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

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vt_bill"></div><figcaption>The bill of a training run as a block. Its floor is the work for one picture, its height is the number of epochs, and its volume is the exaFLOPs of Table 6. Press the buttons: a smaller patch makes the floor wider, and a second round of study makes the block taller.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 250" role="img" aria-label="The 17.56 billion multiply-adds of ViT-B/16 as one long bar. The MLP takes 63.5%, questions, keys, values and mixing take 31.8%, comparing all pairs takes 4.1% and the first projection 0.7%."><text class="sk-t sk-b" x="300" y="30" font-size="20" text-anchor="middle">17.56 billion multiply-adds</text><path class="sk-f1" d="M32 62L360 62Q372 62 372 74L372 126Q372 138 360 138L32 138Q20 138 20 126L20 74Q20 62 32 62Z"/><path class="sk-l1 sk-hatch" d="M23 65 C23 65, 23 65, 23 65 M23 65 C23 65, 23 65, 23 65 M21.7 80 C28.1 74.9, 30.9 72.1, 36.3 64.9 M22.5 78.6 C26.6 75.3, 29.9 72.2, 34.1 65.2 M23.6 94.3 C33.2 83.9, 42.3 71.3, 47.8 65.5 M22 93.4 C28.5 84.6, 36.2 76.6, 47.1 64.7 M21.1 105.5 C34.2 94.6, 47.3 80.7, 57.7 62.9 M22.1 106.8 C33.5 93.5, 44.7 82.7, 59.1 64.3 M23.6 118.3 C33.8 106, 42.2 93.9, 69.8 67 M24.2 118.6 C41 101.1, 58.6 80.7, 70.2 66.1 M23.5 132.3 C37.9 116.1, 54.7 98.7, 80.5 64.5 M23.2 133.7 C42.7 110, 62.8 87.7, 82.7 65.8 M33.9 134.8 C50.4 112.1, 68.9 89.2, 93.9 63.6 M33.5 135.8 C48.3 118.4, 61.7 102, 93.8 64.2 M46.1 135.4 C56.1 119.9, 72.8 104.8, 105.3 66.9 M44.9 134.1 C61 116.8, 74.8 99.3, 107 65.8 M58.9 134.3 C70.4 118, 85 102, 118.8 63.7 M57.3 134.2 C79.7 109.8, 100 84.7, 119.6 64.4 M67.8 134.7 C89.7 116.3, 104 93.4, 128.4 63.7 M70.4 133.8 C84.1 118.6, 96.9 103.2, 130.9 65.5 M79.1 134.8 C100.3 112.3, 121.8 88.5, 142.8 63.5 M81.6 135.4 C101.5 112.4, 120.8 89.8, 141.4 66.2 M91.7 133.2 C116.6 108.5, 140.2 82, 154.2 66.9 M92.5 134.8 C115.5 107.4, 141.1 81.1, 154 65.2 M104.7 136.1 C119.2 119.5, 135.5 104.9, 168 64.3 M104.3 135.9 C126.6 109.6, 150.1 85, 165.9 65 M117 137 C137.8 111.5, 160.7 87.1, 179.2 66.5 M118.1 135.1 C129.5 119.9, 144.2 105.3, 177.7 65.2 M129.3 133 C154.3 107.6, 177.1 78.8, 190.2 65.9 M129.4 134.6 C147.3 115.3, 163.3 95.9, 189.7 65.5 M140.9 133.7 C156.9 118.5, 172.7 98.8, 200.8 65.2 M142.3 133.9 C160.9 112.5, 181.2 90.3, 201.6 65.4 M151.9 133.5 C170.8 114.7, 192.1 91.2, 215.7 66.8 M152.3 134.3 C169 117.2, 185.2 97.2, 214 66.1 M162.5 135.5 C187.6 108.5, 207.4 85.7, 226 65.5 M164.2 134.5 C180.1 118.8, 193.7 102, 226.7 65.9 M176.5 136.2 C195.3 110.8, 216.5 87.2, 239.4 64 M176.4 136.1 C194.2 113.9, 211.6 94.4, 238.3 65.9 M187.1 135.8 C204.1 118.8, 222.8 97.1, 251.7 62.8 M188.1 134.7 C205.4 115.7, 221.4 97.5, 250 64.1 M201.5 132.9 C224.8 109.3, 245.3 83.4, 260.7 64.3 M201.5 135.7 C221.1 110.5, 243.2 87.4, 262.3 64.1 M211.1 133.1 C227.1 120.5, 239.4 102.8, 273.5 63.4 M211.8 134.4 C227.6 118.5, 241.8 102.2, 272.3 64.5 M224.2 135 C237.6 119, 254.1 98.6, 283.1 66.3 M224.3 136.2 C245.2 108.1, 268.3 84.9, 284.2 65.1 M235 135.7 C249.7 124, 259.7 109.1, 298.6 66.6 M236.2 134.4 C254.8 114.2, 274.2 91.8, 296.7 64.1 M248.7 133.6 C263.3 121.3, 275.9 104.8, 309.4 64.9 M248.2 135.5 C267.2 112.9, 285.6 90.1, 308.8 64.4 M259 134.7 C275.5 120.1, 288.3 102.3, 322.3 62.6 M259.6 135.3 C282.2 110, 304.1 84.2, 321.6 64.9 M271.9 132.9 C288.4 114.6, 308.4 93.9, 331.1 63.4 M271.9 134 C291 113.4, 310.3 90.3, 332.3 65.9 M284.7 134 C299 120.2, 311.7 103, 344.8 63.4 M283.1 135.2 C301 115.3, 319.5 94.8, 345.6 65.9 M295.5 136.7 C309.7 115.6, 327.1 98.6, 357.3 64.9 M296.6 136 C314.6 113, 334.2 92.6, 357.8 66 M309.5 133.2 C321.6 119.4, 337.6 100.9, 367.2 62.8 M308 135.7 C321.9 119.2, 337.4 102.4, 368.6 64.5 M317.8 135.1 C339 115.2, 360.4 91.6, 370.5 79.8 M320.4 135 C340.1 111.4, 359 90, 369.9 77.2 M333.1 134.7 C346.6 120.4, 357.5 107.1, 370.2 92.7 M332.4 134.8 C343.6 118.5, 358.6 103.3, 369.8 91.1 M344.5 133.6 C352.3 127.8, 358.9 116.8, 369.5 105.4 M344.2 135.2 C351.6 126.7, 359.2 116.3, 369.2 104.7 M357.1 135.2 C357.3 128.7, 363.7 128.2, 367.8 118.7 M356.4 135.1 C360.1 131, 363.1 126.1, 369 119.2 M367.4 135.2 C368.3 134.3, 368.6 133.4, 369.2 132.8 M367.5 135.1 C368.1 134.7, 368.4 133.8, 369.5 133"/><path class="sk-l1" d="M32.6 63.3 C97.2 59.6, 164.4 60.3, 359.7 62.9 M31.9 61.3 C154 60.3, 275 61.4, 360.3 61.3 M360 62 C369.8 60.1, 372 64.7, 372.9 72.5 M359.8 62.4 C366.8 63.2, 370.8 66.7, 373.1 75.4 M372.3 72.1 C370.7 86.9, 372 99.3, 370 128 M372.3 74.3 C372.2 85.9, 371.4 96, 371 125.9 M372 126 C372.7 132, 366.6 140.1, 358.8 137.7 M373.1 124.5 C373.3 134.3, 367.7 138.1, 359.9 140 M359 138.3 C232.7 137, 104.5 138.3, 33.5 139.2 M360.4 138.7 C269.6 137.9, 177.8 137.6, 32 138 M32 138 C26.1 137.9, 22 131.9, 21.5 124.1 M30.3 136.4 C24.9 139.3, 19.9 134.9, 18.6 124.8 M18.6 124.5 C19.9 111.6, 20.7 94.8, 20.8 75.8 M20.2 125.5 C19.9 111, 19.2 97, 19.9 73.2 M20 74 C21.1 63.8, 25.6 61.1, 30.6 61.9 M21.2 74.9 C21.4 64.1, 23.1 60.4, 32 61.5 M32 62 C32 62, 32 62, 32 62 M32 62 C32 62, 32 62, 32 62"/><text class="sk-t sk-b" x="196" y="94" font-size="20" text-anchor="middle">MLP</text><text class="sk-t" x="196" y="119.6" font-size="20" text-anchor="middle">63.5%</text><path class="sk-f3" d="M388 62L538 62Q550 62 550 74L550 126Q550 138 538 138L388 138Q376 138 376 126L376 74Q376 62 388 62Z"/><path class="sk-l3" d="M387.7 62.7 C419.2 60.7, 446.9 62.8, 538.9 61.5 M388.2 62.4 C446.8 61.5, 506.5 62.4, 538.9 62.9 M538 62 C546.1 64, 550.3 68.1, 551.3 73.7 M537 62.1 C546.2 59.9, 552.1 67.7, 551.6 74.7 M550.6 72.7 C551.1 92.4, 548.7 113.2, 550.8 128 M549 74.5 C550.1 93.7, 549.5 113.8, 549.9 124.9 M550 126 C548.3 134.8, 544.2 137.8, 536.9 139.6 M551 126.8 C548.6 135.9, 547.9 137.2, 540.1 139.3 M539.5 139.3 C505.6 138.6, 474.2 139.5, 390.2 135.8 M538 139 C492.2 137.1, 445.3 138, 387.1 138.1 M388 138 C378.3 136, 378 134.6, 376.4 128 M387.4 136.4 C381.4 138.5, 376.8 134.7, 376.1 127.5 M377.9 125.7 C373.7 111.7, 375.7 100.6, 377.2 71.9 M376.9 126.2 C376.5 105.7, 376.8 85.5, 375.5 74.1 M376 74 C377.5 64.4, 378.2 61.8, 388.4 63.8 M377.7 74.2 C377.2 68, 382.5 63.1, 386.4 64.2 M388 62 C388 62, 388 62, 388 62 M388 62 C388 62, 388 62, 388 62"/><text class="sk-t sk-b" x="463" y="94" font-size="20" text-anchor="middle">Q, K, V, mix</text><text class="sk-t" x="463" y="119.6" font-size="20" text-anchor="middle">31.8%</text><path class="sk-f2" d="M559 62L575 62Q580 62 580 67L580 133Q580 138 575 138L559 138Q554 138 554 133L554 67Q554 62 559 62Z"/><path class="sk-l2" d="M557.7 61.7 C561.1 63.6, 565.8 62.8, 573.3 63.7 M559.5 61.7 C561.9 61.4, 565.7 61.7, 574.3 62.5 M575 62 C576.8 63.5, 580.6 64.8, 581.7 67.8 M573.1 61.9 C580 61.6, 580.4 61.4, 582 66.9 M580.9 66.2 C577.5 84.6, 580.3 107.5, 579.1 135 M580 67.6 C579.2 88.7, 581 110.7, 580.7 133.2 M580 133 C580.3 135.5, 580.4 140, 574 137 M580.9 131.7 C580.9 134.8, 577.3 136.2, 574.2 138.7 M574.9 139.7 C570.1 136.5, 567.9 136.5, 560.7 136.7 M574.5 138.8 C570.3 138.1, 564.1 138, 559.2 138.1 M559 138 C554.5 138.4, 555.9 135.3, 553.2 134.5 M559.6 136.5 C557.5 137.7, 555.8 136.8, 555.5 132.2 M554.9 133.8 C555.4 120.3, 554.2 103, 555.6 65.4 M553.4 133.8 C555.2 113.5, 554.4 93.3, 553 68 M554 67 C556 62.6, 554.9 62.5, 561.2 61.3 M556.1 66.5 C555.1 64.5, 556.5 60.7, 560.9 61.9 M559 62 C559 62, 559 62, 559 62 M559 62 C559 62, 559 62, 559 62"/><path class="sk-l2" d="M470.2 196.7 C476.8 190.3, 493.3 167.2, 508.7 158.9 C524 150.6, 553.4 149.1, 562.4 146.9 M469.2 196.2 C476.2 190, 495 165.9, 510.4 157.4 C525.9 149, 553.2 147.3, 562 145.5"/><path class="sk-l2" d="M562.1 146.6 C559 147.2, 557.2 149.1, 551 152 M561.7 146.1 C559.2 148, 556.3 149.3, 550.8 152.6"/><path class="sk-l2" d="M561.7 146.2 C559.8 144.3, 557.9 143.9, 551.6 139.6 M561.8 145.8 C558.9 144.3, 555.6 141.8, 551.1 139.1"/><text class="sk-t sk-c2 sk-b" x="312" y="190" font-size="20" text-anchor="middle">every patch meets every patch</text><text class="sk-t sk-cq" x="312" y="215.6" font-size="19.5" text-anchor="middle">only 4.1%</text><text class="sk-t sk-cq" x="290" y="244" font-size="19.5" text-anchor="middle">first projection: 0.7%, not drawn</text></svg><figcaption>Inside one reading of ViT-B/16. The famous "every patch looks at every patch" is only 4% of the work. Most of it is the MLP.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 412" role="img" aria-label="Scatter of pre-training compute against the mean accuracy on five tasks for the eighteen models of Table 6. ViTs and hybrids lie above the line of the best ResNets. Arrows from ViT-B/32, ViT-B/16 and ViT-L/32 to the ResNet line show 2.8, 3.0 and 6.0 times more compute for the same accuracy."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="20.0" y="46.0" text-anchor="start">mean accuracy on five tasks, %</text><line class="grid" x1="64" y1="352.0" x2="684" y2="352.0"/><text class="t-tick" x="56.0" y="356.0" text-anchor="end">89</text><line class="grid" x1="64" y1="312.3" x2="684" y2="312.3"/><text class="t-tick" x="56.0" y="316.3" text-anchor="end">90</text><line class="grid" x1="64" y1="272.5" x2="684" y2="272.5"/><text class="t-tick" x="56.0" y="276.5" text-anchor="end">91</text><line class="grid" x1="64" y1="232.8" x2="684" y2="232.8"/><text class="t-tick" x="56.0" y="236.8" text-anchor="end">92</text><line class="grid" x1="64" y1="193.1" x2="684" y2="193.1"/><text class="t-tick" x="56.0" y="197.1" text-anchor="end">93</text><line class="grid" x1="64" y1="153.4" x2="684" y2="153.4"/><text class="t-tick" x="56.0" y="157.4" text-anchor="end">94</text><line class="grid" x1="64" y1="113.6" x2="684" y2="113.6"/><text class="t-tick" x="56.0" y="117.6" text-anchor="end">95</text><line class="grid" x1="64" y1="73.9" x2="684" y2="73.9"/><text class="t-tick" x="56.0" y="77.9" text-anchor="end">96</text><line class="axis" x1="64" y1="352" x2="684" y2="352"/><line class="grid" x1="91.6" y1="62" x2="91.6" y2="352"/><text class="t-tick" x="91.6" y="372.0" text-anchor="middle">50</text><line class="grid" x1="177.4" y1="62" x2="177.4" y2="352"/><text class="t-tick" x="177.4" y="372.0" text-anchor="middle">100</text><line class="grid" x1="263.1" y1="62" x2="263.1" y2="352"/><text class="t-tick" x="263.1" y="372.0" text-anchor="middle">200</text><line class="grid" x1="376.5" y1="62" x2="376.5" y2="352"/><text class="t-tick" x="376.5" y="372.0" text-anchor="middle">500</text><line class="grid" x1="462.3" y1="62" x2="462.3" y2="352"/><text class="t-tick" x="462.3" y="372.0" text-anchor="middle">1,000</text><line class="grid" x1="548.1" y1="62" x2="548.1" y2="352"/><text class="t-tick" x="548.1" y="372.0" text-anchor="middle">2,000</text><line class="grid" x1="661.4" y1="62" x2="661.4" y2="352"/><text class="t-tick" x="661.4" y="372.0" text-anchor="middle">5,000</text><text class="t-tick" x="374.0" y="394.0" text-anchor="middle">exaFLOPs of pre-training; each step to the right multiplies</text><path class="l2" fill="none" d="M91.6 338.9L172.3 245.9L219.9 216.7L391.2 152.8L477.0 143.7L610.3 110.1"/><line class="edge" x1="111.4" y1="213.0" x2="226.9" y2="213.0" marker-end="url(#ah)"/><text class="t-note t-strong" x="172.7" y="206.0" text-anchor="middle">× 2.8</text><line class="edge" x1="285.2" y1="150.4" x2="411.3" y2="150.4" marker-end="url(#ah)"/><text class="t-note t-strong" x="321.7" y="167.4" text-anchor="middle">× 3.0</text><line class="edge" x1="268.6" y1="142.6" x2="478.4" y2="142.6" marker-end="url(#ah)"/><text class="t-note t-strong" x="377.0" y="135.6" text-anchor="middle">× 6.0</text><g class="mark"><title>ViT-B/32, 7 epochs: 92.50% for 55 exaFLOPs</title><circle class="s1 ring" cx="103.4" cy="213.0" r="6"/></g><g class="mark"><title>ViT-B/16, 7 epochs: 94.08% for 224 exaFLOPs</title><circle class="s1 ring" cx="277.2" cy="150.4" r="6"/></g><g class="mark"><title>ViT-L/32, 7 epochs: 94.27% for 196 exaFLOPs</title><circle class="s1 ring" cx="260.6" cy="142.6" r="6"/></g><g class="mark"><title>ViT-L/16, 7 epochs: 95.12% for 783 exaFLOPs</title><circle class="s1 ring" cx="432.0" cy="108.8" r="6"/></g><g class="mark"><title>ViT-L/16, 14 epochs: 95.44% for 1,567 exaFLOPs</title><circle class="s1 ring" cx="517.9" cy="96.1" r="6"/></g><g class="mark"><title>ViT-H/14, 14 epochs: 95.82% for 4,262 exaFLOPs</title><circle class="s1 ring" cx="641.7" cy="81.0" r="6"/></g><g class="mark"><title>ResNet50x1, 7 epochs: 89.33% for 50 exaFLOPs</title><rect class="s2 ring" x="85.6" y="332.9" width="12" height="12" rx="1.5"/></g><g class="mark"><title>ResNet50x2, 7 epochs: 92.01% for 199 exaFLOPs</title><rect class="s2 ring" x="256.5" y="226.3" width="12" height="12" rx="1.5"/></g><g class="mark"><title>ResNet101x1, 7 epochs: 91.67% for 96 exaFLOPs</title><rect class="s2 ring" x="166.3" y="239.9" width="12" height="12" rx="1.5"/></g><g class="mark"><title>ResNet152x1, 7 epochs: 92.41% for 141 exaFLOPs</title><rect class="s2 ring" x="213.9" y="210.7" width="12" height="12" rx="1.5"/></g><g class="mark"><title>ResNet152x2, 7 epochs: 94.01% for 563 exaFLOPs</title><rect class="s2 ring" x="385.2" y="146.8" width="12" height="12" rx="1.5"/></g><g class="mark"><title>ResNet152x2, 14 epochs: 94.24% for 1,126 exaFLOPs</title><rect class="s2 ring" x="471.0" y="137.7" width="12" height="12" rx="1.5"/></g><g class="mark"><title>ResNet200x3, 14 epochs: 95.09% for 3,306 exaFLOPs</title><rect class="s2 ring" x="604.3" y="104.1" width="12" height="12" rx="1.5"/></g><g class="mark"><title>R50x1+ViT-B/32, 7 epochs: 94.27% for 106 exaFLOPs</title><circle class="s3 ring" cx="184.6" cy="142.6" r="6"/></g><g class="mark"><title>R50x1+ViT-B/16, 7 epochs: 94.68% for 274 exaFLOPs</title><circle class="s3 ring" cx="302.1" cy="126.4" r="6"/></g><g class="mark"><title>R50x1+ViT-L/32, 7 epochs: 94.85% for 246 exaFLOPs</title><circle class="s3 ring" cx="288.8" cy="119.6" r="6"/></g><g class="mark"><title>R50x1+ViT-L/16, 7 epochs: 95.17% for 859 exaFLOPs</title><circle class="s3 ring" cx="443.5" cy="106.9" r="6"/></g><g class="mark"><title>R50x1+ViT-L/16, 14 epochs: 95.36% for 1,668 exaFLOPs</title><circle class="s3 ring" cx="525.6" cy="99.4" r="6"/></g><text class="t-tick" x="116.0" y="201.0" text-anchor="end">ViT-B/32</text><text class="t-tick" x="256.6" y="162.6" text-anchor="end">ViT-L/32</text><text class="t-tick" x="436.0" y="96.8" text-anchor="end">ViT-L/16</text><text class="t-tick" x="630.7" y="75.0" text-anchor="end">ViT-H/14</text><g class="mark"><title>ViT</title><circle class="s1 ring" cx="220.0" cy="18.0" r="5"/></g><text class="t-tick" x="231.0" y="22.0" text-anchor="start">ViT</text><g class="mark"><title>Hybrid</title><circle class="s3 ring" cx="330.0" cy="18.0" r="5"/></g><text class="t-tick" x="341.0" y="22.0" text-anchor="start">Hybrid</text><g class="mark"><title>ResNet</title><rect class="s2 ring" x="435.0" y="13.0" width="10" height="10" rx="1.5"/></g><text class="t-tick" x="451.0" y="22.0" text-anchor="start">ResNet</text></svg><figcaption>Our drawing of Table 6: the mean of five tasks against compute. The line joins the ResNets that no cheaper ResNet beats. Each arrow goes from a ViT to the ResNet price of the same mark. For the three best ViTs there is no such ResNet in the table.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="Two bicycles. The small one, ViT-B/32, rides on training wheels called ResNet and gains 1.77 points. The large one, ViT-L/16, gains 0.05 points: it has learned to ride."><circle class="sk-f1" cx="89.6" cy="160" r="35"/><path class="sk-l1" d="M78.5 126.7 C83.8 123.9, 91.7 123.3, 98 125.4 C104.3 127.4, 112.4 133.3, 116.3 138.8 C120.2 144.3, 121.5 151.6, 121.6 158.3 C121.7 165, 120.3 173, 116.8 178.9 C113.2 184.8, 106.6 191.5, 100.4 194 C94.3 196.5, 86.3 195.9, 80 193.9 C73.7 191.9, 66.4 187.4, 62.6 181.9 C58.9 176.4, 57.6 167.6, 57.4 160.6 C57.2 153.6, 57.9 145.6, 61.6 140 C65.2 134.3, 76.1 128.8, 79.3 126.7 C82.6 124.5, 80.7 126.2, 81.1 126.9 M85.9 125.5 C91.8 124.3, 99.4 125.8, 105.3 129.1 C111.2 132.5, 118 139.1, 121.1 145.5 C124.1 152, 124.9 161, 123.4 167.7 C122 174.4, 116.9 181.2, 112.2 185.7 C107.4 190.2, 101.6 193.9, 95 194.6 C88.3 195.4, 78.3 193.5, 72.2 190.2 C66.1 186.9, 61.1 181, 58.4 175 C55.8 168.9, 54.6 160.8, 56.2 153.8 C57.8 146.8, 63.1 137.5, 68.1 132.9 C73.2 128.3, 83.5 127.1, 86.3 126.2 C89.1 125.3, 85 126.9, 84.8 127.2"/><circle class="sk-f1" cx="190.4" cy="160" r="35"/><path class="sk-l1" d="M206.2 128.3 C211.9 131, 216.7 138.3, 219.7 144.4 C222.6 150.5, 224.7 157.9, 223.9 164.7 C223 171.4, 219.2 179.8, 214.3 185 C209.4 190.2, 201.2 194.7, 194.6 195.8 C188.1 196.9, 180.3 194.7, 174.9 191.5 C169.4 188.3, 165 182.7, 162 176.6 C159 170.5, 155.9 161.7, 156.7 154.9 C157.4 148.1, 161.6 140.7, 166.2 135.7 C170.8 130.7, 176.7 125.2, 184.3 124.8 C191.8 124.3, 206.1 130.4, 211.6 133.1 C217.1 135.8, 217.5 140.4, 217.3 140.8 M197.9 126.5 C204.3 127.7, 213.6 132.6, 217.6 137.7 C221.6 142.7, 221.8 149.9, 222 156.8 C222.1 163.7, 221.8 173.2, 218.6 179.1 C215.4 184.9, 208.6 189.4, 202.7 191.8 C196.9 194.1, 189.7 195, 183.4 193.2 C177.1 191.4, 169.3 186.2, 165 181.1 C160.7 175.9, 158.1 169, 157.7 162.4 C157.4 155.7, 159.4 147.4, 162.7 141.2 C166 135, 171.7 127.8, 177.5 125.2 C183.2 122.5, 194 125.2, 197.4 125.4 C200.8 125.5, 197.6 125.6, 197.8 125.9"/><path class="sk-l0 sk-thick" d="M89.3 160.7 C98.8 149.3, 104.8 142.4, 132.2 114 M89.8 160.4 C105.9 141.5, 123.2 124.6, 132.1 115.4"/><path class="sk-l0 sk-thick" d="M129.7 114.1 C139.2 116.9, 150.3 115.9, 175.7 116.6 M131.8 114.1 C140.5 114, 151 114.3, 176.9 115.1"/><path class="sk-l0 sk-thick" d="M192 158.5 C187.2 148.3, 185.6 135.9, 174.5 97.3 M191.4 161 C188.2 146.4, 184.8 131.3, 174.9 97.3"/><path class="sk-l0 sk-thick" d="M89.9 161.7 C98.2 160.4, 110 161.8, 143 158.6 M88.7 160.2 C103.5 160.7, 116.8 159.8, 142.6 160"/><path class="sk-l0 sk-thick" d="M141.6 160.6 C149.9 149.6, 157.9 143.2, 179.7 115.7 M142 159.4 C152.6 148.2, 161.7 134, 178.3 114.3"/><path class="sk-l0 sk-thick" d="M118.6 105.2 C126.6 103.9, 127.1 107.8, 140.5 105.2 M120.7 106.5 C126.1 106.4, 133.5 106.5, 142.7 105.2"/><circle class="sk-f2" cx="64" cy="184" r="13"/><path class="sk-l2" d="M58.7 171.4 C61 170.2, 64.8 171.8, 67.4 172.8 C70 173.9, 72.8 175.4, 74.4 177.5 C75.9 179.6, 77.1 182.9, 76.7 185.6 C76.4 188.3, 74.5 192, 72.5 193.7 C70.6 195.4, 67.8 195.9, 65.1 195.9 C62.5 195.8, 58.8 195, 56.5 193.5 C54.2 192, 52.1 189.3, 51.3 186.7 C50.6 184.1, 50.5 180.2, 51.9 177.9 C53.4 175.5, 58.2 174, 60 172.8 C61.7 171.6, 62.4 170.9, 62.4 170.9 M68.1 170.2 C70.8 170.9, 73.4 174.3, 74.6 176.5 C75.9 178.7, 75.7 180.5, 75.7 183.3 C75.6 186.1, 76.2 191.4, 74.5 193.4 C72.8 195.4, 68.6 195.2, 65.6 195.4 C62.5 195.6, 58.1 195.8, 56.1 194.4 C54.2 193.1, 54.1 190.1, 53.6 187.4 C53.1 184.8, 52.4 181.1, 53.4 178.5 C54.4 175.9, 57.1 172.8, 59.4 171.6 C61.8 170.4, 66.2 171.4, 67.7 171.3 C69.2 171.2, 68.5 170.7, 68.4 170.9"/><circle class="sk-f2" cx="116" cy="184" r="13"/><path class="sk-l2" d="M121.3 171.2 C123.7 172.1, 126.4 175.8, 127.6 178.2 C128.8 180.7, 129.2 183.3, 128.5 186 C127.8 188.8, 125.7 193, 123.4 194.8 C121.1 196.6, 117.3 197, 114.6 196.8 C112 196.7, 109.4 195.8, 107.7 193.9 C106.1 192, 105.3 188.2, 104.8 185.4 C104.3 182.6, 103.4 179.1, 104.6 176.9 C105.8 174.8, 109 173.3, 111.9 172.5 C114.7 171.7, 119.7 171.5, 121.7 172 C123.6 172.5, 123.8 175.1, 123.7 175.5 M116.9 170.5 C119.3 170.6, 122 173.3, 124.1 175.1 C126.3 176.9, 129.5 178.9, 129.7 181.4 C129.8 183.9, 126.8 187.6, 125 190.2 C123.1 192.9, 121.1 196.7, 118.6 197.3 C116.1 198, 112.3 195.8, 110.2 194.3 C108.2 192.9, 107.5 191.1, 106.3 188.7 C105.1 186.2, 102.7 182.3, 102.9 179.7 C103.2 177, 105.8 174.4, 107.9 172.9 C109.9 171.4, 113.9 171.2, 115.4 170.7 C116.8 170.3, 116.4 169.5, 116.4 170.1"/><path class="sk-l2" d="M88.4 162.4 C83.6 165.6, 78.7 168.3, 64.4 180.5 M91.1 162.5 C80.7 168.9, 72 176.5, 66.1 182.9"/><path class="sk-l2" d="M91.6 161.3 C95.1 164.6, 99.5 168.5, 113.7 183.2 M89.3 161.7 C100.5 169.1, 109.3 176.5, 114.6 182.6"/><path class="sk-l2" d="M66.3 242.1 C71.6 234.3, 74.6 227.9, 85 205.4 M65.6 242.9 C70.3 235.5, 73.2 229, 85.1 206.3"/><path class="sk-l2" d="M83.7 206.5 C84.1 209.1, 84.1 211, 84.6 219.7 M84 206.1 C84.3 208.7, 84.9 211.8, 85.1 219"/><path class="sk-l2" d="M83.2 206.1 C82.4 207.6, 79.8 208.8, 72.9 213.3 M84.1 205.8 C81 207.4, 78.5 209.2, 73.1 213.1"/><text class="sk-t sk-c2" x="74" y="268" font-size="20" text-anchor="middle">ResNet wheels</text><text class="sk-t sk-b" x="206" y="36.8" font-size="20" text-anchor="middle">ViT-B/32: +1.77</text><circle class="sk-f1" cx="365.12" cy="142" r="52"/><path class="sk-l1" d="M355.4 89.1 C363 86.4, 372.6 86.9, 380.2 89.6 C387.8 92.3, 395.4 98.5, 401 105.4 C406.6 112.3, 411.7 122.1, 413.6 131.1 C415.6 140, 415.3 150.4, 412.9 159 C410.5 167.6, 405.4 176.9, 399.3 182.9 C393.2 188.9, 384.4 193.1, 376.2 195.1 C367.9 197, 357.6 197.3, 349.9 194.6 C342.2 191.8, 335.3 185.4, 329.8 178.6 C324.4 171.7, 319.1 162.2, 317 153.5 C314.9 144.8, 314.6 134.7, 317.2 126.3 C319.8 117.9, 325.4 109.6, 332.7 103.2 C340 96.7, 355.4 89.8, 361.1 87.5 C366.8 85.1, 367.1 88, 367.2 88.9 M351 90 C358.1 86.7, 367 88.1, 374.9 90.2 C382.8 92.3, 392.1 96.8, 398.5 102.8 C404.8 108.7, 410.4 117.4, 413 125.9 C415.7 134.3, 416 144.6, 414.3 153.4 C412.7 162.2, 408.7 172.3, 403.3 178.7 C397.9 185.2, 390 189.4, 382.1 192 C374.3 194.7, 364.5 196.2, 356.2 194.5 C347.8 192.8, 338.4 187.6, 332.1 181.7 C325.9 175.7, 321.7 167, 318.9 158.8 C316.1 150.6, 313.7 141, 315.4 132.4 C317.2 123.9, 323.6 114.4, 329.2 107.4 C334.8 100.5, 345.6 92.9, 349 90.5 C352.5 88.2, 349.8 92.6, 350.1 93.3"/><circle class="sk-f1" cx="514.88" cy="142" r="52"/><path class="sk-l1" d="M490.7 94.3 C497.3 89.6, 508.6 87.7, 516.8 88 C525.1 88.3, 533.4 91.6, 540.2 96.1 C547 100.5, 553.9 106.8, 557.8 114.6 C561.8 122.5, 564.1 134, 564.1 143.2 C564.1 152.5, 562 162.3, 557.7 170.2 C553.4 178.1, 545.6 186.3, 538.2 190.5 C530.7 194.8, 521.4 196, 513.1 195.5 C504.9 195.1, 495.7 192.5, 488.8 187.9 C481.8 183.3, 475.2 176, 471.5 168.2 C467.8 160.4, 466.1 150.3, 466.4 141.1 C466.8 131.8, 468.3 121.1, 473.5 112.8 C478.6 104.4, 492.1 95, 497.3 91 C502.6 87, 504.5 88, 504.9 89 M503.1 89.6 C510.5 87, 520.7 87.6, 528.9 90.2 C537.1 92.8, 546.5 98.7, 552.4 105.4 C558.2 112.2, 562.8 121.9, 564.2 130.7 C565.6 139.6, 563.7 149.7, 560.9 158.6 C558.1 167.4, 553.5 177.7, 547.5 183.6 C541.4 189.5, 532.5 192.4, 524.4 193.9 C516.3 195.5, 506.2 195.5, 498.7 193.1 C491.2 190.7, 484.5 186.1, 479.3 179.6 C474.1 173.2, 469.2 163.6, 467.3 154.6 C465.5 145.5, 465.6 134.2, 468.1 125.3 C470.6 116.4, 476.5 107, 482.5 101.2 C488.4 95.3, 499.9 91.9, 503.9 90.2 C507.9 88.5, 506 90.3, 506.4 90.8"/><path class="sk-l0 sk-thick" d="M363.6 143.2 C376.5 130.7, 391.3 115.6, 425.8 73.8 M364.5 141.3 C384.4 122, 403.2 101.2, 426 73.4"/><path class="sk-l0 sk-thick" d="M428.6 74.5 C440.8 76.4, 456.9 76.1, 496.3 76.4 M426.8 75.1 C451.2 74.1, 473.3 73.8, 495.6 75.3"/><path class="sk-l0 sk-thick" d="M515.2 141 C513 123.6, 506 105.7, 493.9 48.6 M515 141.9 C508.5 109, 499.3 74.9, 492.3 49"/><path class="sk-l0 sk-thick" d="M364.2 139.8 C380.2 141.9, 397.6 144, 442.2 140.5 M365.7 141.1 C394.6 142.3, 424.7 143, 444.1 142.4"/><path class="sk-l0 sk-thick" d="M441.5 143.1 C455.6 126.4, 463.1 116.2, 495.9 75.5 M444.7 142.4 C463.3 115.5, 484.3 88.7, 497 74.5"/><path class="sk-l0 sk-thick" d="M412.3 61.3 C416.2 63.4, 423.6 63.5, 443.7 60.7 M410.5 61 C419.1 60.7, 425.6 60.2, 441.7 61.2"/><text class="sk-t sk-cq" x="440" y="274.8" font-size="19.5" text-anchor="middle">wheels make no difference</text><text class="sk-t sk-b" x="470" y="30" font-size="20" text-anchor="middle">ViT-L/16: +0.05</text><path class="sk-l0" d="M13.9 198.5 C128.7 202.2, 243.5 200.9, 585.2 199.8 M13.8 199.4 C151.7 198.9, 289 199.3, 585.8 198.8"/></svg><figcaption>The ResNet in front is like training wheels. A small model rides better with them. A large model that studied enough has learned the same skill.</figcaption></figure>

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

---
title: "Deeper, Wider or Finer? The Shape and Speed of a ViT"
description: "Where should extra compute go: more layers, longer tokens or smaller patches? Then a stopwatch test, and a way to look along rows and columns only."
part: 5.2
covers: "Appendix D.2, D.5 and D.6, Figures 8, 12 and 13"
date: 2027-01-02
tags: [vit, vision-transformer, scaling, compute, transfer-learning]
---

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

<figure class="fig"><svg viewBox="0 0 700 318" role="img" aria-label="Bars: how much parameters and compute grow when one dimension of the base model of Figure 8 grows. twice as many layers: parameters times 1.95, compute times 1.96; tokens twice as long: parameters times 2.95, compute times 2.95; MLP twice as wide: parameters times 1.48, compute times 1.47; patch side halved: parameters times 0.97, compute times 3.95."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><g class="mark"><title>parameters</title><circle class="s2 ring" cx="196.0" cy="18.0" r="5"/></g><text class="t-tick" x="207.0" y="22.0" text-anchor="start">parameters</text><g class="mark"><title>compute</title><circle class="s1 ring" cx="326.0" cy="18.0" r="5"/></g><text class="t-tick" x="337.0" y="22.0" text-anchor="start">compute</text><text class="t-note" x="178.0" y="71.0" text-anchor="end">twice as many layers</text><g class="mark"><title>twice as many layers: parameters × 1.95</title><rect class="s2" x="190" y="44" width="205.2" height="18" rx="3"/></g><text class="t-val" x="403.2" y="58.0" text-anchor="start">× 1.95</text><g class="mark"><title>twice as many layers: compute × 1.96</title><rect class="s1" x="190" y="66" width="205.4" height="18" rx="3"/></g><text class="t-val" x="403.4" y="80.0" text-anchor="start">× 1.96</text><text class="t-note" x="178.0" y="133.0" text-anchor="end">tokens twice as long</text><g class="mark"><title>tokens twice as long: parameters × 2.95</title><rect class="s2" x="190" y="106" width="310.1" height="18" rx="3"/></g><text class="t-val" x="508.1" y="120.0" text-anchor="start">× 2.95</text><g class="mark"><title>tokens twice as long: compute × 2.95</title><rect class="s1" x="190" y="128" width="309.2" height="18" rx="3"/></g><text class="t-val" x="507.2" y="142.0" text-anchor="start">× 2.95</text><text class="t-note" x="178.0" y="195.0" text-anchor="end">MLP twice as wide</text><g class="mark"><title>MLP twice as wide: parameters × 1.48</title><rect class="s2" x="190" y="168" width="155.1" height="18" rx="3"/></g><text class="t-val" x="353.1" y="182.0" text-anchor="start">× 1.48</text><g class="mark"><title>MLP twice as wide: compute × 1.47</title><rect class="s1" x="190" y="190" width="154.6" height="18" rx="3"/></g><text class="t-val" x="352.6" y="204.0" text-anchor="start">× 1.47</text><text class="t-note" x="178.0" y="257.0" text-anchor="end">patch side halved</text><g class="mark"><title>patch side halved: parameters × 0.97</title><rect class="s2" x="190" y="230" width="101.7" height="18" rx="3"/></g><text class="t-val" x="299.7" y="244.0" text-anchor="start">× 0.97</text><g class="mark"><title>patch side halved: compute × 3.95</title><rect class="s1" x="190" y="252" width="414.3" height="18" rx="3"/></g><text class="t-val" x="612.3" y="266.0" text-anchor="start">× 3.95</text><line class="axis" stroke-dasharray="4 4" x1="295" y1="36" x2="295" y2="290"/><text class="t-tick" x="295.0" y="308.0" text-anchor="middle">× 1: no change</text></svg><figcaption>The same step in size costs very different things. Halving the patch side almost leaves the number of parameters alone, but it makes four times the work.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 378" role="img" aria-label="Line chart of milliseconds for one picture at 64, 128, 224, 384 and 512 pixels on our machine. ViT-B/16 rises from 0.8 to 62.9, ResNet-50 from 0.6 to 14.7, ViT-B/32 from 0.5 to 12.2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="16.0" y="40.0" text-anchor="start">milliseconds for one picture</text><line class="grid" x1="60" y1="326.0" x2="620" y2="326.0"/><text class="t-tick" x="52.0" y="330.0" text-anchor="end">0</text><line class="grid" x1="60" y1="287.4" x2="620" y2="287.4"/><text class="t-tick" x="52.0" y="291.4" text-anchor="end">10</text><line class="grid" x1="60" y1="248.9" x2="620" y2="248.9"/><text class="t-tick" x="52.0" y="252.9" text-anchor="end">20</text><line class="grid" x1="60" y1="210.3" x2="620" y2="210.3"/><text class="t-tick" x="52.0" y="214.3" text-anchor="end">30</text><line class="grid" x1="60" y1="171.7" x2="620" y2="171.7"/><text class="t-tick" x="52.0" y="175.7" text-anchor="end">40</text><line class="grid" x1="60" y1="133.1" x2="620" y2="133.1"/><text class="t-tick" x="52.0" y="137.1" text-anchor="end">50</text><line class="grid" x1="60" y1="94.6" x2="620" y2="94.6"/><text class="t-tick" x="52.0" y="98.6" text-anchor="end">60</text><line class="grid" x1="60" y1="56.0" x2="620" y2="56.0"/><text class="t-tick" x="52.0" y="60.0" text-anchor="end">70</text><line class="axis" x1="60" y1="326" x2="620" y2="326"/><text class="t-tick" x="76.0" y="346.0" text-anchor="middle">64</text><text class="t-tick" x="150.3" y="346.0" text-anchor="middle">128</text><text class="t-tick" x="261.7" y="346.0" text-anchor="middle">224</text><text class="t-tick" x="447.4" y="346.0" text-anchor="middle">384</text><text class="t-tick" x="596.0" y="346.0" text-anchor="middle">512</text><text class="t-tick" x="340.0" y="368.0" text-anchor="middle">side of the picture in pixels</text><path class="l1" fill="none" d="M76.0 322.9L150.3 316.4L261.7 294.9L447.4 213.1L596.0 83.4"/><g class="mark"><title>ViT-B/16 at 64 pixels: 0.79 ms</title><circle class="s1 ring" cx="76.0" cy="322.9" r="5"/></g><g class="mark"><title>ViT-B/16 at 128 pixels: 2.48 ms</title><circle class="s1 ring" cx="150.3" cy="316.4" r="5"/></g><g class="mark"><title>ViT-B/16 at 224 pixels: 8.07 ms</title><circle class="s1 ring" cx="261.7" cy="294.9" r="5"/></g><g class="mark"><title>ViT-B/16 at 384 pixels: 29.27 ms</title><circle class="s1 ring" cx="447.4" cy="213.1" r="5"/></g><g class="mark"><title>ViT-B/16 at 512 pixels: 62.90 ms</title><circle class="s1 ring" cx="596.0" cy="83.4" r="5"/></g><text class="t-note" x="610.0" y="87.4" text-anchor="start">ViT-B/16: 62.9</text><path class="l2" fill="none" d="M76.0 323.8L150.3 322.0L261.7 311.9L447.4 291.0L596.0 269.1"/><g class="mark"><title>ResNet-50 at 64 pixels: 0.56 ms</title><circle class="s2 ring" cx="76.0" cy="323.8" r="5"/></g><g class="mark"><title>ResNet-50 at 128 pixels: 1.05 ms</title><circle class="s2 ring" cx="150.3" cy="322.0" r="5"/></g><g class="mark"><title>ResNet-50 at 224 pixels: 3.65 ms</title><circle class="s2 ring" cx="261.7" cy="311.9" r="5"/></g><g class="mark"><title>ResNet-50 at 384 pixels: 9.07 ms</title><circle class="s2 ring" cx="447.4" cy="291.0" r="5"/></g><g class="mark"><title>ResNet-50 at 512 pixels: 14.74 ms</title><circle class="s2 ring" cx="596.0" cy="269.1" r="5"/></g><text class="t-note" x="610.0" y="264.1" text-anchor="start">ResNet-50: 14.7</text><path class="l3" fill="none" d="M76.0 324.3L150.3 322.8L261.7 318.4L447.4 302.3L596.0 279.0"/><g class="mark"><title>ViT-B/32 at 64 pixels: 0.45 ms</title><circle class="s3 ring" cx="76.0" cy="324.3" r="5"/></g><g class="mark"><title>ViT-B/32 at 128 pixels: 0.84 ms</title><circle class="s3 ring" cx="150.3" cy="322.8" r="5"/></g><g class="mark"><title>ViT-B/32 at 224 pixels: 1.97 ms</title><circle class="s3 ring" cx="261.7" cy="318.4" r="5"/></g><g class="mark"><title>ViT-B/32 at 384 pixels: 6.14 ms</title><circle class="s3 ring" cx="447.4" cy="302.3" r="5"/></g><g class="mark"><title>ViT-B/32 at 512 pixels: 12.19 ms</title><circle class="s3 ring" cx="596.0" cy="279.0" r="5"/></g><text class="t-note" x="610.0" y="295.0" text-anchor="start">ViT-B/32: 12.2</text></svg><figcaption>Time for one picture on our machine. From 224 to 512 pixels, ViT-B/16 needs 7.8 times as long. The number of patches grows 5.2 times, and the number of pairs 27.3 times.</figcaption></figure>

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

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vt_axial"></div><figcaption>One patch of a 14 × 14 picture asks a question. In full attention it meets all 196 patches. Along its row it meets 14, and along its column 14. The last button shows why two steps are enough: news from one patch reaches its row, and then every column.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Two balances. Pairs: one plain block has 38,416 and two axial blocks have 5,488. Whole work: one plain block counts as 1, two axial blocks as 1.92."><text class="sk-t sk-b" x="150" y="28" font-size="20" text-anchor="middle">Pairs</text><path class="sk-l0 sk-thick" d="M147.8 76.6 C152.3 106.2, 150.4 133.9, 148.3 216.6 M149.4 77.8 C149.7 126.6, 151.4 175.5, 149.9 217.2"/><path class="sk-l0 sk-thick" d="M108.9 219.9 C124.2 216.5, 143.3 217.5, 191.6 219.3 M107.8 217 C139.7 217, 170 218.5, 192.4 216.9"/><path class="sk-l0 sk-thick" d="M57.7 118.7 C95.7 106.3, 130.1 98.1, 242.9 65.5 M58.2 118.4 C130.1 97.1, 203.2 77.7, 242.9 66.9"/><path class="sk-l1" d="M56.4 117.6 C50.7 129.4, 46.1 138.4, 23.9 170.1 M58.6 117.6 C51 127.4, 44.7 138.4, 25.1 168.6"/><path class="sk-l1" d="M59.6 116.5 C65.5 128.8, 73.4 139, 89.2 168.3 M59 119 C66.1 130.5, 73.7 141.9, 89.6 168.3"/><path class="sk-l1 sk-thick" d="M15.5 168.1 C22.7 170.8, 44.6 183.2, 58.7 183.1 C72.8 183.1, 93 170.2, 100 167.7 M16.9 167.4 C24.2 170.2, 44.6 183.7, 58.4 183.9 C72.1 184.1, 92.3 171, 99.4 168.5"/><text class="sk-t sk-c1 sk-b" x="58" y="210" font-size="20" text-anchor="middle">38,416</text><path class="sk-l2" d="M241.1 66.6 C234.9 75.3, 229.5 87.9, 211.9 117.2 M241.5 65.4 C232.2 80.4, 222.6 92.7, 210.5 115.8"/><path class="sk-l2" d="M239.8 65.4 C249.7 74.2, 252.4 88, 272.8 115.4 M241.9 66.8 C250.5 81.8, 261.2 96.8, 275 115.5"/><path class="sk-l2 sk-thick" d="M199.1 116.4 C206.1 119.1, 227 131.7, 241.3 131.6 C255.5 131.5, 277.7 118.4, 284.7 115.8 M200.3 115.8 C207.7 118.6, 229 132.5, 243 132.6 C257 132.8, 277.8 119.3, 284.4 116.7"/><text class="sk-t sk-c2 sk-b" x="242" y="158" font-size="20" text-anchor="middle">5,488</text><text class="sk-t sk-b" x="450" y="28" font-size="20" text-anchor="middle">Whole work</text><path class="sk-l0 sk-thick" d="M449.7 79.6 C450.5 106.7, 450.6 132.2, 451.4 218.3 M450.7 77.2 C448.8 125.8, 449.2 174.7, 449.7 216.9"/><path class="sk-l0 sk-thick" d="M406.4 218.4 C423.2 218.4, 439.9 217.1, 490.4 216.5 M409.1 218.5 C437.9 218.5, 468.4 218.9, 492.1 218.9"/><path class="sk-l0 sk-thick" d="M359.6 73.3 C395.1 78.5, 431.6 85.6, 541.7 111.2 M357.3 73.7 C430.1 85.6, 500.5 99.1, 542.6 110.6"/><path class="sk-l1" d="M358.3 72.1 C353.9 81.9, 346.8 93, 327 123.4 M357.6 72.9 C351.6 83.8, 344.2 95.4, 327.1 124.3"/><path class="sk-l1" d="M357.1 75.4 C364.2 85.8, 369.7 93.7, 387.9 126 M358 74.3 C365.3 84.7, 373.6 96.7, 389.3 124.1"/><path class="sk-l1 sk-thick" d="M316.2 123.1 C323.4 125.8, 344.1 140.4, 358.1 140.6 C372.1 140.8, 393.2 126.9, 400.2 124.1 M315.2 124.6 C322.4 127, 343.4 139.2, 357.4 139.3 C371.5 139.4, 392.6 127.7, 399.7 125.2"/><text class="sk-t sk-c1 sk-b" x="358" y="166" font-size="20" text-anchor="middle">1</text><path class="sk-l2" d="M542.9 109.1 C534.9 119.3, 531.5 129.7, 510.6 158.5 M542.8 110.9 C534.1 124.7, 525.7 137.6, 510.3 159.5"/><path class="sk-l2" d="M541.7 108 C549.7 118.4, 554.4 130, 575.9 161.1 M541 110.1 C551.9 125.4, 561.1 138.7, 574.7 159.2"/><path class="sk-l2 sk-thick" d="M499.9 159.3 C507.1 162, 528.4 175.1, 542.5 175.2 C556.7 175.4, 577.9 162.9, 584.9 160.3 M498.7 161 C505.9 163.9, 527.7 175.9, 542.1 176 C556.4 176.1, 577.7 164.1, 584.8 161.4"/><text class="sk-t sk-c2 sk-b" x="542" y="202" font-size="20" text-anchor="middle">1.92</text><path class="sk-f1" d="M52 262L258 262Q270 262 270 274L270 302Q270 314 258 314L52 314Q40 314 40 302L40 274Q40 262 52 262Z"/><path class="sk-l1" d="M53.4 262.1 C93.2 265.3, 136.4 265, 258.2 263.8 M51.8 262.6 C121.7 260.4, 189.7 260.2, 257.5 262.8 M258 262 C265.3 260.3, 270.3 265.4, 268.6 275 M256.6 262.8 C263.8 262.3, 269.7 264, 268.7 272.4 M271.1 273.2 C271.5 281.2, 271.8 289.7, 271.2 303.6 M269.5 275.1 C270.6 281.1, 270.8 287.2, 270.1 302.9 M270 302 C269.6 311.3, 265.8 313.6, 258.9 314.9 M268.8 299.9 C271.1 312.5, 267.2 313.4, 259.8 314.4 M256.8 315.8 C177.6 313.4, 95.9 313.5, 53.9 315.2 M257 314.7 C203.4 313.5, 147.8 313.4, 51.2 313.9 M52 314 C42.1 316.1, 41.5 310.7, 39.1 300.1 M52.3 313.6 C42.1 312, 40.7 312.5, 42.4 301.1 M39.1 303 C38.8 295.9, 38 288.4, 38.4 275.5 M39.1 301.2 C40.4 291.4, 39.4 282.7, 39.2 274.8 M40 274 C39.4 264.5, 45.3 260, 54.1 263.5 M39.7 276 C38.9 264.2, 44.7 260, 50.3 263.1 M52 262 C52 262, 52 262, 52 262 M52 262 C52 262, 52 262, 52 262"/><text class="sk-t" x="155" y="294.8" font-size="20" text-anchor="middle">one plain block</text><path class="sk-f2" d="M322 262L558 262Q570 262 570 274L570 302Q570 314 558 314L322 314Q310 314 310 302L310 274Q310 262 322 262Z"/><path class="sk-l2" d="M322.3 261.1 C370.8 261.5, 415.9 262.2, 559.3 262.2 M322.1 261.9 C406.2 261.6, 488.9 260.8, 557.9 262.5 M558 262 C568 264.1, 570.6 264.4, 569 276.2 M560.2 262.6 C565.2 264, 567.9 265.1, 569.2 271.7 M571.4 273.8 C569.4 283.5, 570.4 292.9, 569.5 303.6 M570.5 273 C569.5 285.3, 569.8 295.5, 570.9 302 M570 302 C571.6 309.7, 565.3 315.8, 559 312.4 M568.7 302.2 C568.4 309.1, 564.3 312.5, 556.9 313.7 M559.3 312.7 C506.9 314.1, 456.5 313.5, 323.8 315.5 M558.4 314.6 C487.4 312.4, 417.1 313.4, 322.3 314 M322 314 C312.7 314.2, 311.5 309.1, 307.9 304 M323.5 313.6 C312.6 316.3, 311.6 312.3, 308.8 303.8 M308.1 299.8 C311.2 295.2, 311.5 292.4, 308.8 276 M309.9 301.9 C311 294.3, 310.9 287.7, 311 273.5 M310 274 C309.8 265.1, 311.9 260.7, 321.5 261 M310.2 275.3 C308.8 268.1, 313 262.6, 323.8 260.9 M322 262 C322 262, 322 262, 322 262 M322 262 C322 262, 322 262, 322 262"/><text class="sk-t" x="440" y="294.8" font-size="20" text-anchor="middle">a row + a column block</text></svg><figcaption>Fewer pairs, and still a higher bill. At 196 patches the saving is small, and the second MLP is large.</figcaption></figure>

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

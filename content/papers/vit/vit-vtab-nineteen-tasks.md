---
title: "Nineteen Small Tasks: The VTAB Test"
description: "Flowers, tissue slides, and 'how many objects are in this scene?', each with only 1,000 labelled pictures. We rebuild the groups of Figure 2 from Table 9 and see where ViT gains most."
part: 4.3
covers: "§4.2 (Figure 2), Appendix D.10 (Table 9)"
date: 2026-10-17
tags: [vit, vision-transformer, transformers, computer-vision, transfer-learning, benchmarks]
---

One student gets 99.7 points in botany and 33.2 in reading angles. The average is 66 and describes neither. The same happens to a Vision Transformer (ViT) on VTAB, a test of 19 very different tasks.

ViT-H/14 has an average of 77.63 there. Where is it strong, and where is it weak? The paper shows the groups as bars. We rebuild them from the single scores.

### VTAB and Figure 2

> [!PAPER] Zhai et al. (2019), The Visual Task Adaptation Benchmark · Abstract
> [![The abstract of the VTAB paper: representation learning promises to unlock deep learning for the long tail of vision tasks without expensive labelled datasets. We present the Visual Task Adaptation Benchmark (VTAB), which defines good representations as those that adapt to diverse, unseen tasks with few examples](/img/papers/vit/p4-ext-vtab.png)](/img/papers/vit/p4-ext-vtab.png)
>
> **What it says:** VTAB "defines good representations as those that adapt to diverse, unseen tasks with few examples".
>
> **What it means:**
>
> ImageNet tests one task with a million labels. VTAB tests the opposite: many unlike tasks, each with only 1,000 labels. Some tasks are ordinary photos. Others are satellite images, tissue slides, or synthetic scenes where the question is "how many objects?" or "how far away?".
>
> A model that only memorised ImageNet's classes does poorly here. A model that learned general visual features adapts. So VTAB is the paper's test of how general ViT's features are.

The 19 tasks form three groups:

| Group | Typical task |
|---|---|
| **Natural** | photos of flowers, pets, things |
| **Specialized** | special cameras: satellites, microscopes |
| **Structured** | the layout of a scene: how many, how far, at which angle |

> [!PAPER] · Figure 2
> [![Figure 2 of the ViT paper: four bar charts, VTAB (19 tasks), Natural (7 tasks), Specialized (4 tasks) and Structured (8 tasks), each with four bars for ViT-H/14, BiT-L (R152x4), VIVI-Ex-100% (R50x3) and S4L (R50x1). ViT-H/14 is the tallest bar in every group](/img/papers/vit/p4-figure2.png)](/img/papers/vit/p4-figure2.png)
> [![The text on Figure 2: Figure 2 decomposes the VTAB tasks into their respective groups, and compares to previous SOTA methods on this benchmark: BiT, VIVI, a ResNet co-trained on ImageNet and online videos, and S4L, supervised plus semi-supervised learning on ImageNet. ViT-H/14 outperforms BiT-R152x4, and other methods, on the Natural and Structured tasks. On the Specialized the performance of the top two models is similar](/img/papers/vit/p4-figure2-text.png)](/img/papers/vit/p4-figure2-text.png)
>
> **What it says:** Figure 2 splits VTAB into its three groups and compares ViT-H/14 with BiT, "VIVI" (a ResNet "co-trained on ImageNet" and on online videos) and "S4L" ("supervised plus semi-supervised learning on ImageNet"). ViT-H/14 "outperforms BiT-R152x4, and other methods, on the Natural and Structured tasks". On the Specialized tasks "the performance of the top two models is similar".
>
> **What it means:**
>
> Read the four panels left to right. The first is the total VTAB score; the other three split it into Natural, Specialized and Structured tasks. Note that each panel has its own vertical scale. The bars look very different in height, but the y-axis starts at 65, 70, 80 or 50.
>
> The Structured group is where ViT's lead over BiT looks largest. These tasks ask about geometry: counting objects, judging distance, reading an angle. A CNN pools its features into a summary of "what" is in the picture. Global attention can relate any two patches directly, which may suit "where" questions. That is our reading; the paper does not test the reason.

> [!DEFINITION] VIVI and S4L
> Two older ResNets with good VTAB scores. **VIVI** learns from ImageNet labels and from videos without labels. **S4L** learns from ImageNet labels and from a made-up task without labels, such as guessing how far a picture was turned.

Appendix D.10 gives all the scores behind the blue bars.

## Appendix D.10: the VTAB breakdown {§D.10}

> [!PAPER] · Table 9
> [![Table 9 of the ViT paper: breakdown of VTAB-1k performance across tasks, for ViT-H/14 (JFT), ViT-L/16 (JFT) and ViT-L/16 (I21k). Columns: Caltech101, CIFAR-100, DTD, Flowers102, Pets, Sun397, SVHN (Natural, red dots), Camelyon, EuroSAT, Resisc45, Retinopathy (Specialized, green dots), Clevr-Count, Clevr-Dist, DMLab, dSpr-Loc, dSpr-Ori, KITTI-Dist, sNORB-Azim, sNORB-Elev (Structured, blue dots) and the Mean: 77.6, 76.3 and 72.7](/img/papers/vit/p4-table9.png)](/img/papers/vit/p4-table9.png)
>
> **What it says:** a "Breakdown of VTAB-1k performance across tasks": the 19 task scores and their mean for ViT-H/14 (JFT), ViT-L/16 (JFT) and ViT-L/16 (I21k).
>
> **What it means:**
>
> The coloured dots under the task names mark the groups of Figure 2: red for Natural, green for Specialized, blue for Structured. We use them below to rebuild the ViT bars of Figure 2.
>
> The table shows how uneven VTAB is. Flowers102 is at 99.7 for both JFT models, while sNORB-Azim (the angle of a toy, photographed from different sides) is at 33.2 to 36.2. One average over 19 such tasks hides a lot. The per-task view shows where the extra data went.

A group score is the plain average of its tasks. We compute it from Table 9:

```text
== 6. Table 9: the 19 VTAB-1k tasks, grouped as in Figure 2 ==
  ViT-H/14 (JFT)   mean of 19 = 77.63 (table: 77.6)   Natural 86.7   Specialized 87.0   Structured 65.0   lowest task: sNORB-Azim 33.2
  ViT-L/16 (JFT)   mean of 19 = 76.29 (table: 76.3)   Natural 85.6   Specialized 86.7   Structured 63.0   lowest task: sNORB-Azim 36.2
  ViT-L/16 (I21k)  mean of 19 = 72.71 (table: 72.7)   Natural 83.3   Specialized 84.7   Structured 57.5   lowest task: sNORB-Azim 30.5
```

Our ViT-H/14 values (86.7, 87.0 and 65.0) agree with the blue bars of Figure 2, as far as a bar chart can be read. The mean of the 19 tasks gives back Table 2's 77.63 exactly.

<figure class="fig"><svg viewBox="0 0 700 320" role="img" aria-label="The 19 VTAB tasks of Table 9 averaged into the three groups of Figure 2, for the three ViT models of Table 2. Natural and Specialized tasks score in the 80s; the Structured tasks (counting, distances, angles) are much harder, 57.5 to 65.0, and gain the most from JFT pre-training and a larger model."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="70" y1="280.0" x2="670" y2="280.0"/><text class="t-tick" x="62.0" y="284.0" text-anchor="end">50%</text><line class="grid" x1="70" y1="222.5" x2="670" y2="222.5"/><text class="t-tick" x="62.0" y="226.5" text-anchor="end">60%</text><line class="grid" x1="70" y1="165.0" x2="670" y2="165.0"/><text class="t-tick" x="62.0" y="169.0" text-anchor="end">70%</text><line class="grid" x1="70" y1="107.5" x2="670" y2="107.5"/><text class="t-tick" x="62.0" y="111.5" text-anchor="end">80%</text><line class="grid" x1="70" y1="50.0" x2="670" y2="50.0"/><text class="t-tick" x="62.0" y="54.0" text-anchor="end">90%</text><line class="axis" x1="70" y1="280" x2="670" y2="280"/><text class="t-tick" x="24.0" y="36.0" text-anchor="start">mean accuracy</text><g class="mark"><title>ViT-H/14 (JFT)</title><circle class="s1 ring" cx="116.0" cy="20.0" r="5"/></g><text class="t-tick" x="126.0" y="24.0" text-anchor="start">ViT-H/14 (JFT)</text><g class="mark"><title>ViT-L/16 (JFT)</title><circle class="s2 ring" cx="291.0" cy="20.0" r="5"/></g><text class="t-tick" x="301.0" y="24.0" text-anchor="start">ViT-L/16 (JFT)</text><g class="mark"><title>ViT-L/16 (I21k)</title><circle class="s3 ring" cx="466.0" cy="20.0" r="5"/></g><text class="t-tick" x="476.0" y="24.0" text-anchor="start">ViT-L/16 (I21k)</text><g class="mark"><title>ViT-H/14 (JFT), All 19 tasks: 77.6%</title><rect class="s1" x="92.0" y="121.1" width="32" height="158.9" rx="3"/></g><text class="t-cell" x="108.0" y="115.1" text-anchor="middle">77.6</text><g class="mark"><title>ViT-L/16 (JFT), All 19 tasks: 76.3%</title><rect class="s2" x="130.0" y="128.8" width="32" height="151.2" rx="3"/></g><text class="t-cell" x="146.0" y="122.8" text-anchor="middle">76.3</text><g class="mark"><title>ViT-L/16 (I21k), All 19 tasks: 72.7%</title><rect class="s3" x="168.0" y="149.4" width="32" height="130.6" rx="3"/></g><text class="t-cell" x="184.0" y="143.4" text-anchor="middle">72.7</text><text class="t-tick" x="145.0" y="300.0" text-anchor="middle">All 19 tasks</text><g class="mark"><title>ViT-H/14 (JFT), Natural (7): 86.7%</title><rect class="s1" x="242.0" y="69.0" width="32" height="211.0" rx="3"/></g><text class="t-cell" x="258.0" y="63.0" text-anchor="middle">86.7</text><g class="mark"><title>ViT-L/16 (JFT), Natural (7): 85.6%</title><rect class="s2" x="280.0" y="75.5" width="32" height="204.5" rx="3"/></g><text class="t-cell" x="296.0" y="69.5" text-anchor="middle">85.6</text><g class="mark"><title>ViT-L/16 (I21k), Natural (7): 83.3%</title><rect class="s3" x="318.0" y="88.7" width="32" height="191.3" rx="3"/></g><text class="t-cell" x="334.0" y="82.7" text-anchor="middle">83.3</text><text class="t-tick" x="295.0" y="300.0" text-anchor="middle">Natural (7)</text><g class="mark"><title>ViT-H/14 (JFT), Specialized (4): 87.0%</title><rect class="s1" x="392.0" y="67.2" width="32" height="212.8" rx="3"/></g><text class="t-cell" x="408.0" y="61.2" text-anchor="middle">87.0</text><g class="mark"><title>ViT-L/16 (JFT), Specialized (4): 86.7%</title><rect class="s2" x="430.0" y="68.9" width="32" height="211.1" rx="3"/></g><text class="t-cell" x="446.0" y="62.9" text-anchor="middle">86.7</text><g class="mark"><title>ViT-L/16 (I21k), Specialized (4): 84.7%</title><rect class="s3" x="468.0" y="80.8" width="32" height="199.2" rx="3"/></g><text class="t-cell" x="484.0" y="74.8" text-anchor="middle">84.7</text><text class="t-tick" x="445.0" y="300.0" text-anchor="middle">Specialized (4)</text><g class="mark"><title>ViT-H/14 (JFT), Structured (8): 65.0%</title><rect class="s1" x="542.0" y="193.6" width="32" height="86.4" rx="3"/></g><text class="t-cell" x="558.0" y="187.6" text-anchor="middle">65.0</text><g class="mark"><title>ViT-L/16 (JFT), Structured (8): 63.0%</title><rect class="s2" x="580.0" y="205.5" width="32" height="74.5" rx="3"/></g><text class="t-cell" x="596.0" y="199.5" text-anchor="middle">63.0</text><g class="mark"><title>ViT-L/16 (I21k), Structured (8): 57.5%</title><rect class="s3" x="618.0" y="236.9" width="32" height="43.1" rx="3"/></g><text class="t-cell" x="634.0" y="230.9" text-anchor="middle">57.5</text><text class="t-tick" x="595.0" y="300.0" text-anchor="middle">Structured (8)</text></svg><figcaption>The 19 VTAB tasks of Table 9 averaged into Figure 2's groups, for the three ViT models of Table 2. Natural and Specialized tasks score in the 80s. Structured tasks are much harder (57.5 to 65.0) and gain the most from JFT-300M and a larger model.</figcaption></figure>

Now compare the smallest training with the largest: ViT-L/16 on ImageNet-21k and ViT-H/14 on JFT-300M.

```text
  ViT-H/14 (JFT) minus ViT-L/16 (I21k), largest gaps: Clevr-Count +21.4, DMLab +11.2, sNORB-Elev +9.5, SVHN +8.0
  ... smallest: Camelyon +0.8, Flowers102 +0.4, dSpr-Ori -1.6
```

Clevr-Count asks for the number of objects in a computer-made scene. It gains 21.4 points. Flowers gains only 0.4, because it was already at 99.3. And dSpr-Ori, the angle of a simple shape, even loses 1.6.

So the Structured tasks gain most on average: 7.5 points, against 3.4 for Natural and 2.3 for Specialized. But it varies a lot from task to task. One warning: two things change at once here, the model and its pre-training. Table 9 also lets us change them one at a time:

- **The same model, other pre-training** (ViT-L/16, from ImageNet-21k to JFT): Structured tasks rise from 57.5 to 63.0, by 5.5 points.
- **Only the model** (on JFT, from ViT-L/16 to ViT-H/14): they rise from 63.0 to 65.0, by 2.0 points.

> [!TAKEAWAYS]
> - VTAB has 19 tasks with 1,000 training pictures each, in three groups: Natural, Specialized and Structured.
> - ViT-H/14 averages 86.7, 87.0 and 65.0 in the three groups. Structured tasks are by far the hardest.
> - Structured tasks also gain most. Pre-training on JFT in place of ImageNet-21k adds 5.5 points for ViT-L/16, and a larger model 2.0 more.
> - One average hides a range from 33.2 to 99.7.

## Check yourself

<details><summary>Why might global attention help in tasks such as "how many objects"?</summary>

Counting needs information from all corners of the picture at the same time. In ViT, every patch can look at every other patch from the first layer on. The paper does not test this reason, so it stays a guess.

</details>

<details><summary>Why must you look at the vertical axis of Figure 2?</summary>

Each panel starts at another value: 65, 70, 80 or 50. A bar that is twice as high does not mean a score that is twice as good.

</details>

**Try it yourself.** A model scores 90, 80 and 40 on three Natural, Specialized and Structured tasks. A new one scores 91, 81 and 55. Which group explains most of the gain in the average?

<details><summary>Answer</summary>

The average goes from 70 to 75.67, a gain of 5.67. The Structured task adds $$15/3 = 5$$ of it.

</details>

Next: the question behind the whole paper. [How much data does a Transformer need before it wins?](vit-how-much-data.md)

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [VTAB](https://arxiv.org/abs/1910.04867) · [vit_part4_tables.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_tables.py)


---
title: "ViT Against the Best of 2020"
description: "Table 2 of the paper, row by row: two large Vision Transformers against the two strongest convolutional networks of their time. What 'better for less work' means, and how far the claim goes."
part: 4.1
covers: "§4.2, Table 2"
date: 2026-10-17
tags: [vit, vision-transformer, transformers, computer-vision, transfer-learning, benchmarks]
---

A newcomer enters a race. Two champions stand at the start, each with a record. The newcomer wins, and uses a quarter of the fuel. That would be news even if the lead at the finish were small.

This is the story of the main table in the paper. The newcomer is the Vision Transformer (ViT). The champions are two large convolutional networks (CNNs). Is the claim true in every row? We recompute each one.

## Comparison to the state of the art {§4.2}

> [!PAPER] · §4.2
> [![The opening of Section 4.2, Comparison to State of the Art: we first compare our largest models, ViT-H/14 and ViT-L/16, to state-of-the-art CNNs from the literature. The first comparison point is Big Transfer (BiT), which performs supervised transfer learning with large ResNets. The second is Noisy Student, which is a large EfficientNet trained using semi-supervised learning on ImageNet and JFT-300M with the labels removed. Currently, Noisy Student is the state of the art on ImageNet](/img/papers/vit/p4-sota-intro.png)](/img/papers/vit/p4-sota-intro.png)
>
> **What it says:** the paper compares "our largest models, ViT-H/14 and ViT-L/16" with "state-of-the-art CNNs from the literature". The first rival is "Big Transfer (BiT)", which "performs supervised transfer learning with large ResNets". The second is "Noisy Student", "a large EfficientNet trained using semi-supervised learning on ImageNet and JFT-300M with the labels removed". Noisy Student holds "the state of the art on ImageNet", and BiT-L holds it on the other datasets.
>
> **What it means:**
>
> A new design has to beat the record holders, not an average network. So the paper picks the two strongest networks of 2020, one for each kind of record. Noisy Student holds the ImageNet record. BiT-L holds the records on the smaller transfer benchmarks.
>
> The two rivals play different roles. BiT shares several authors with ViT, uses the same JFT-300M pictures and the same plan: pre-train, then fine-tune. The big difference is the network: a ResNet against a Transformer. But the training settings differ too, so this is not a controlled experiment.
>
> Noisy Student is a fair rival in a different way. It learns with a trick that ViT does not use: labels that a teacher network invents. So it shows where the field stood with every trick available. If ViT matches it with plain supervised training, the result is strong.

**ViT-L/16** is the Large model: 24 layers and patches of 16×16 pixels. **ViT-H/14** is the Huge model: 32 layers and patches of 14×14. Both were pre-trained on JFT-300M, 303 million pictures with labels. A third column shows ViT-L/16 pre-trained on the public ImageNet-21k, 14 million pictures.

> [!DEFINITION] BiT-L and ResNet152x4
> Big Transfer (BiT) is a family of ResNets, pre-trained on a large set and then fine-tuned. **BiT-L** is the one pre-trained on JFT-300M. It is a **ResNet152x4**: 152 layers, each 4 times wider than usual.

Here is how the first rival describes itself:

> [!PAPER] Kolesnikov et al. (2020), Big Transfer (BiT) · Abstract
> [![The abstract of the Big Transfer paper: we revisit the paradigm of pre-training on large supervised datasets and fine-tuning the model on a target task. BiT performs well across a surprisingly wide range of data regimes, from 1 example per class to 1 M total examples. BiT achieves 87.5% top-1 accuracy on ILSVRC-2012, 99.4% on CIFAR-10, and 76.3% on the 19 task Visual Task Adaptation Benchmark (VTAB)](/img/papers/vit/p4-ext-bit.png)](/img/papers/vit/p4-ext-bit.png)
>
> **What it says:** BiT revisits "pre-training on large supervised datasets and fine-tuning the model on a target task". It works "from 1 example per class to 1 M total examples", and reaches "87.5% top-1 accuracy on ILSVRC-2012" (ImageNet) and "76.3% on the 19 task Visual Task Adaptation Benchmark (VTAB)".
>
> **What it means:**
>
> BiT is the recipe that ViT borrows, applied to ResNets. The two numbers in the abstract are the BiT-L column of the ViT paper's Table 2, rounded: 87.54 on ImageNet and 76.29 on VTAB.
>
> Note the phrase "from 1 example per class". BiT already tested models with very few labelled examples. But it fine-tuned them. The ViT paper uses a cheaper test: it freezes the model and fits one layer with a formula. We run it in [the few-shot test](vit-few-shot-test.md).

And the second:

> [!PAPER] Xie et al. (2020), Self-training with Noisy Student · Abstract
> [![The abstract of Noisy Student: Noisy Student Training achieves 88.4% top-1 accuracy on ImageNet. On ImageNet, we first train an EfficientNet model on labeled images and use it as a teacher to generate pseudo labels for 300M unlabeled images. We then train a larger EfficientNet as a student model on the combination of labeled and pseudo labeled images. We iterate this process by putting back the student as the teacher, and inject noise such as dropout, stochastic depth and data augmentation via RandAugment to the student](/img/papers/vit/p4-ext-noisy.png)](/img/papers/vit/p4-ext-noisy.png)
>
> **What it says:** Noisy Student reaches "88.4% top-1 accuracy on ImageNet". A first EfficientNet is used "as a teacher to generate pseudo labels for 300M unlabeled images", then the authors "train a larger EfficientNet as a student model" on real and invented labels, and repeat with the student as the new teacher.
>
> **What it means:**
>
> Think of a teacher who marks a huge pile of unmarked homework, then trains a student on the marked pile. The student gets noise in training (dropout, distorted pictures), so it must learn more robust rules than the teacher had. Then the student becomes the next teacher.
>
> The "300M unlabeled images" are the JFT-300M pictures with their labels thrown away. So both start from the same collection. ViT learns from JFT's own labels. Noisy Student learns from its teacher's guesses, on the 81 million pictures that suit the ImageNet classes best.

### The cost unit: TPUv3-core-days

> [!PAPER] · §4.2
> [![Section 4.2 continued: all models were trained on TPUv3 hardware, and we report the number of TPUv3-core-days taken to pre-train each of them, that is, the number of TPU v3 cores (2 per chip) used for training multiplied by the training time in days](/img/papers/vit/p4-core-days.png)](/img/papers/vit/p4-core-days.png)
>
> **What it says:** "All models were trained on TPUv3 hardware", and the paper reports "the number of TPUv3-core-days taken to pre-train each of them", which is "the number of TPU v3 cores (2 per chip) used for training multiplied by the training time in days".
>
> **What it means:**
>
> This is a unit of work, like "person-days" on a building site. Ten workers for three days is 30 person-days, and so is one worker for 30 days. The unit ignores how the work was split, and counts only how much was done.
>
> All five models in the table trained on the same kind of chip. So core-days compare their cost directly, without the question of whose hardware was faster. The count covers pre-training only. Fine-tuning is cheap next to it, and the paper leaves it out.

> [!DEFINITION] TPUv3 core
> A TPU is a chip for the arithmetic of neural networks, like a GPU. One TPUv3 chip holds 2 cores.

The unit is one multiplication:

$$
\text{core-days} = \text{number of cores} \times \text{days of training}
$$

Read it as: count the cores that worked in parallel, and multiply by the number of days they worked. A tiny example: 4 cores for 10 days is $$4 \times 10 = 40$$ core-days, the same as 1 core for 40 days.

The paper gives one real check of the unit. It says that ViT-L/16 on ImageNet-21k "could be trained using a standard cloud TPUv3 with 8 cores in approximately 30 days". That is $$8 \times 30 = 240$$ core-days, or 0.24k, and Table 2 lists 0.23k for that model. The script [`vit_part4_tables.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_tables.py) turns every column into the same units:

```text
== 1. TPUv3-core-days: cores x days ==
  one TPUv3 chip has 2 cores; "core-days" = (number of cores) x (days of training)
  8 cores x 30 days = 240 core-days = 0.24k   (Table 2 says 0.23k for ViT-L/16, I21k)
  ViT-H/14 (JFT)               2.50k core-days =  1,250 chip-days =   312 days on one 8-core TPUv3
  ViT-L/16 (JFT)               0.68k core-days =    340 chip-days =    85 days on one 8-core TPUv3
  ViT-L/16 (I21k)              0.23k core-days =    115 chip-days =    29 days on one 8-core TPUv3
  BiT-L (R152x4)               9.90k core-days =  4,950 chip-days = 1,238 days on one 8-core TPUv3
  Noisy Student (EffNet-L2)   12.30k core-days =  6,150 chip-days = 1,538 days on one 8-core TPUv3
  BiT-L / ViT-L/16 (JFT) = 9.9k / 0.68k = 14.6x more pre-training compute for BiT-L
  BiT-L / ViT-H/14       = 9.9k / 2.5k  = 4.0x
  Noisy Student / ViT-H/14 = 12.3k / 2.5k = 4.9x
```

With 8 cores, BiT-L would take 1,238 days, more than three years. ViT-L/16 on JFT would take 85 days. In practice many chips share the work, so the waiting time is much shorter. The total stays the same.

## Table 2: ViT against the record holders {§4.2}

> [!PAPER] · Table 2
> [![Table 2 of the ViT paper: five columns, Ours-JFT ViT-H/14, Ours-JFT ViT-L/16, Ours-I21k ViT-L/16, BiT-L ResNet152x4 and Noisy Student EfficientNet-L2. Rows: ImageNet 88.55, 87.76, 85.30, 87.54, 88.4/88.5; ImageNet ReaL 90.72, 90.54, 88.62, 90.54, 90.55; CIFAR-10 99.50, 99.42, 99.15, 99.37; CIFAR-100 94.55, 93.90, 93.25, 93.51; Oxford-IIIT Pets 97.56, 97.32, 94.67, 96.62; Oxford Flowers-102 99.68, 99.74, 99.61, 99.63; VTAB 77.63, 76.28, 72.72, 76.29; TPUv3-core-days 2.5k, 0.68k, 0.23k, 9.9k, 12.3k. The caption: mean and standard deviation of the accuracies, averaged over three fine-tuning runs](/img/papers/vit/p4-table2.png)](/img/papers/vit/p4-table2.png)
>
> **What it says:** a "Comparison with state of the art on popular image classification benchmarks". The numbers are the "mean and standard deviation of the accuracies, averaged over three fine-tuning runs". ViT models pre-trained on JFT-300M "outperform ResNet-based baselines on all datasets, while taking substantially less computational resources to pre-train". The ImageNet-21k model "performs well too".
>
> **What it means:**
>
> This is the paper's main result in one table. Read it by columns first. Three ViT columns (two pre-trained on JFT-300M, one on the public ImageNet-21k) face two CNN columns. "Ours-JFT" and "Ours-I21k" name the pre-training set, and a dash means that no score is given. The last row is the price: core-days of pre-training.
>
> Then read it by rows. Seven benchmarks, from ImageNet's 1,000 classes to the 19 small tasks of VTAB. The bold number is the best in its row. ViT-H/14 holds six of the seven; ViT-L/16 holds Flowers.
>
> Now look at the price row together with the ImageNet row. ViT-H/14 beats both CNNs for a quarter to a fifth of their cost. ViT-L/16 beats BiT-L for a fifteenth of its cost. That pairing, more accuracy for less compute, is the claim. Accuracy alone would not have been news.

> [!DEFINITION] Mean ± standard deviation
> Each model was fine-tuned three times on each task, with other random numbers. "88.55 ± 0.04" means: the average is 88.55%, and the runs typically lie about 0.04 points from it.

**Near 100%, count the mistakes.** 99.37% and 99.50% look the same. But the errors are 0.63% and 0.50%. What share of the old mistakes has gone?

$$
\text{error cut} = \frac{e_{\text{old}} - e_{\text{new}}}{e_{\text{old}}}, \qquad e = 100 - \text{accuracy}
$$

Here $$e_{\text{old}}$$ is the error of the old model and $$e_{\text{new}}$$ that of the new one. On 1,000 pictures, let the old model make 6.3 mistakes on average and the new one 5.0. The cut is $$(6.3 - 5.0)/6.3 = 0.21$$: a fifth of the mistakes is gone. That is CIFAR-10 in Table 2, for BiT-L and ViT-H/14. Every row:

```text
== 2. Table 2 as error rates (100 - accuracy) ==
  dataset                    ViT-H/14        ViT-L/16        ViT-L/16           BiT-L   H/14 vs BiT-L: error cut
  ImageNet                      11.45           12.24           14.70           12.46   12.46 -> 11.45: 8% fewer errors
  ImageNet ReaL                  9.28            9.46           11.38            9.46   9.46 -> 9.28: 2% fewer errors
  CIFAR-10                       0.50            0.58            0.85            0.63   0.63 -> 0.50: 21% fewer errors
  CIFAR-100                      5.45            6.10            6.75            6.49   6.49 -> 5.45: 16% fewer errors
  Oxford-IIIT Pets               2.44            2.68            5.33            3.38   3.38 -> 2.44: 28% fewer errors
  Oxford Flowers-102             0.32            0.26            0.39            0.37   0.37 -> 0.32: 14% fewer errors
  VTAB (19 tasks)               22.37           23.72           27.28           23.71   23.71 -> 22.37: 6% fewer errors
```

<figure class="fig"><svg viewBox="0 0 700 358" role="img" aria-label="Table 2 rewritten as error rates. For each benchmark, two bars: the errors of ViT-H/14 pre-trained on JFT-300M and of BiT-L. ViT-H/14 makes fewer errors on every row, from 2% fewer on ImageNet ReaL to 28% fewer on Oxford-IIIT Pets."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="16.0" y="22.0" text-anchor="start">error = 100 − accuracy; each row on its own scale</text><g class="mark"><title>ViT-H/14 (JFT)</title><circle class="s1 ring" cx="386.0" cy="18.0" r="5"/></g><text class="t-tick" x="396.0" y="22.0" text-anchor="start">ViT-H/14 (JFT)</text><g class="mark"><title>BiT-L (ResNet152x4)</title><rect class="s2 ring" x="551.0" y="13.0" width="10" height="10" rx="1.5"/></g><text class="t-tick" x="566.0" y="22.0" text-anchor="start">BiT-L (ResNet152x4)</text><text class="t-tick" x="170.0" y="66.0" text-anchor="end">ImageNet</text><g class="mark"><title>ImageNet: 11.45% error</title><rect class="s1" x="180" y="48" width="349.2" height="14" rx="3"/></g><text class="t-tick" x="535.2" y="59.0" text-anchor="start">11.45%</text><g class="mark"><title>ImageNet: 12.46% error</title><rect class="s2" x="180" y="65" width="380.0" height="14" rx="3"/></g><text class="t-tick" x="566.0" y="76.0" text-anchor="start">12.46%</text><text class="t-val" x="690.0" y="68.0" text-anchor="end">8% fewer</text><text class="t-tick" x="170.0" y="110.0" text-anchor="end">ImageNet ReaL</text><g class="mark"><title>ImageNet ReaL: 9.28% error</title><rect class="s1" x="180" y="92" width="372.8" height="14" rx="3"/></g><text class="t-tick" x="558.8" y="103.0" text-anchor="start">9.28%</text><g class="mark"><title>ImageNet ReaL: 9.46% error</title><rect class="s2" x="180" y="109" width="380.0" height="14" rx="3"/></g><text class="t-tick" x="566.0" y="120.0" text-anchor="start">9.46%</text><text class="t-val" x="690.0" y="112.0" text-anchor="end">2% fewer</text><text class="t-tick" x="170.0" y="154.0" text-anchor="end">CIFAR-10</text><g class="mark"><title>CIFAR-10: 0.50% error</title><rect class="s1" x="180" y="136" width="301.6" height="14" rx="3"/></g><text class="t-tick" x="487.6" y="147.0" text-anchor="start">0.50%</text><g class="mark"><title>CIFAR-10: 0.63% error</title><rect class="s2" x="180" y="153" width="380.0" height="14" rx="3"/></g><text class="t-tick" x="566.0" y="164.0" text-anchor="start">0.63%</text><text class="t-val" x="690.0" y="156.0" text-anchor="end">21% fewer</text><text class="t-tick" x="170.0" y="198.0" text-anchor="end">CIFAR-100</text><g class="mark"><title>CIFAR-100: 5.45% error</title><rect class="s1" x="180" y="180" width="319.1" height="14" rx="3"/></g><text class="t-tick" x="505.1" y="191.0" text-anchor="start">5.45%</text><g class="mark"><title>CIFAR-100: 6.49% error</title><rect class="s2" x="180" y="197" width="380.0" height="14" rx="3"/></g><text class="t-tick" x="566.0" y="208.0" text-anchor="start">6.49%</text><text class="t-val" x="690.0" y="200.0" text-anchor="end">16% fewer</text><text class="t-tick" x="170.0" y="242.0" text-anchor="end">Oxford-IIIT Pets</text><g class="mark"><title>Oxford-IIIT Pets: 2.44% error</title><rect class="s1" x="180" y="224" width="274.3" height="14" rx="3"/></g><text class="t-tick" x="460.3" y="235.0" text-anchor="start">2.44%</text><g class="mark"><title>Oxford-IIIT Pets: 3.38% error</title><rect class="s2" x="180" y="241" width="380.0" height="14" rx="3"/></g><text class="t-tick" x="566.0" y="252.0" text-anchor="start">3.38%</text><text class="t-val" x="690.0" y="244.0" text-anchor="end">28% fewer</text><text class="t-tick" x="170.0" y="286.0" text-anchor="end">Oxford Flowers-102</text><g class="mark"><title>Oxford Flowers-102: 0.32% error</title><rect class="s1" x="180" y="268" width="328.6" height="14" rx="3"/></g><text class="t-tick" x="514.6" y="279.0" text-anchor="start">0.32%</text><g class="mark"><title>Oxford Flowers-102: 0.37% error</title><rect class="s2" x="180" y="285" width="380.0" height="14" rx="3"/></g><text class="t-tick" x="566.0" y="296.0" text-anchor="start">0.37%</text><text class="t-val" x="690.0" y="288.0" text-anchor="end">14% fewer</text><text class="t-tick" x="170.0" y="330.0" text-anchor="end">VTAB (19 tasks)</text><g class="mark"><title>VTAB (19 tasks): 22.37% error</title><rect class="s1" x="180" y="312" width="358.5" height="14" rx="3"/></g><text class="t-tick" x="544.5" y="323.0" text-anchor="start">22.37%</text><g class="mark"><title>VTAB (19 tasks): 23.71% error</title><rect class="s2" x="180" y="329" width="380.0" height="14" rx="3"/></g><text class="t-tick" x="566.0" y="340.0" text-anchor="start">23.71%</text><text class="t-val" x="690.0" y="332.0" text-anchor="end">6% fewer</text></svg><figcaption>Table 2 as error rates, ViT-H/14 (JFT) against BiT-L. Each row has its own scale. ViT-H/14 makes fewer mistakes on every benchmark: 8% fewer on ImageNet, 16% on CIFAR-100, 21% on CIFAR-10 and 28% on Oxford-IIIT Pets.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 880 350" role="img" aria-label="Scatter of pre-training compute in TPUv3-core-days, log scale, against ImageNet top-1 accuracy for the five columns of Table 2. The two JFT ViTs sit up and to the left of BiT-L and Noisy Student: as accurate or more, for 4 to 15 times less compute."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="80" y1="265.0" x2="640" y2="265.0"/><text class="t-tick" x="72.0" y="269.0" text-anchor="end">85%</text><line class="grid" x1="80" y1="215.0" x2="640" y2="215.0"/><text class="t-tick" x="72.0" y="219.0" text-anchor="end">86%</text><line class="grid" x1="80" y1="165.0" x2="640" y2="165.0"/><text class="t-tick" x="72.0" y="169.0" text-anchor="end">87%</text><line class="grid" x1="80" y1="115.0" x2="640" y2="115.0"/><text class="t-tick" x="72.0" y="119.0" text-anchor="end">88%</text><line class="grid" x1="80" y1="65.0" x2="640" y2="65.0"/><text class="t-tick" x="72.0" y="69.0" text-anchor="end">89%</text><line class="axis" x1="80" y1="290" x2="640" y2="290"/><text class="t-tick" x="34.0" y="26.0" text-anchor="start">ImageNet top-1</text><line class="grid" x1="80.0" y1="40" x2="80.0" y2="290"/><text class="t-tick" x="80.0" y="310.0" text-anchor="middle">100</text><line class="grid" x1="187.9" y1="40" x2="187.9" y2="290"/><text class="t-tick" x="187.9" y="310.0" text-anchor="middle">300</text><line class="grid" x1="306.1" y1="40" x2="306.1" y2="290"/><text class="t-tick" x="306.1" y="310.0" text-anchor="middle">1,000</text><line class="grid" x1="413.9" y1="40" x2="413.9" y2="290"/><text class="t-tick" x="413.9" y="310.0" text-anchor="middle">3,000</text><line class="grid" x1="532.1" y1="40" x2="532.1" y2="290"/><text class="t-tick" x="532.1" y="310.0" text-anchor="middle">10,000</text><line class="grid" x1="640.0" y1="40" x2="640.0" y2="290"/><text class="t-tick" x="640.0" y="310.0" text-anchor="middle">30,000</text><text class="t-tick" x="360.0" y="334.0" text-anchor="middle">TPUv3-core-days to pre-train (log scale)</text><g class="mark"><title>ViT-H/14 (JFT): 2,500 core-days, 88.55%</title><circle class="s1 ring" cx="396.0" cy="87.5" r="7"/></g><text class="t-note" x="384.0" y="91.5" text-anchor="end">ViT-H/14 (JFT): 88.55%</text><g class="mark"><title>ViT-L/16 (JFT): 680 core-days, 87.76%</title><circle class="s1 ring" cx="268.2" cy="127.0" r="7"/></g><text class="t-note" x="278.2" y="147.0" text-anchor="start">ViT-L/16 (JFT): 87.76%</text><g class="mark"><title>ViT-L/16 (I21k): 230 core-days, 85.3%</title><circle class="s3 ring" cx="161.8" cy="250.0" r="7"/></g><text class="t-note" x="171.8" y="254.0" text-anchor="start">ViT-L/16 (I21k): 85.3%</text><g class="mark"><title>BiT-L (ResNet152x4): 9,900 core-days, 87.54%</title><rect class="s2 ring" x="524.2" y="131.0" width="14" height="14" rx="1.5"/></g><text class="t-note" x="543.2" y="142.0" text-anchor="start">BiT-L (ResNet152x4): 87.54%</text><g class="mark"><title>Noisy Student (EfficientNet-L2): 12,300 core-days, 88.4%</title><rect class="s4 ring" x="545.5" y="88.0" width="14" height="14" rx="1.5"/></g><text class="t-note" x="564.5" y="99.0" text-anchor="start">Noisy Student (EfficientNet-L2): 88.4%</text><line class="long" x1="268.2" y1="127.0" x2="531.2" y2="127.0"/><text class="t-tick" x="399.7" y="119.0" text-anchor="middle">14.6× less compute, +0.22 points</text></svg><figcaption>Pre-training compute against ImageNet accuracy for the five columns of Table 2. The JFT ViTs sit up and to the left of the two CNNs. ViT-L/16 (JFT) is 0.22 points above BiT-L for 14.6 times less compute.</figcaption></figure>

## Three claims, checked

> [!PAPER] · §4.2
> [![The paragraph after the table, part 1: Table 2 shows the results. The smaller ViT-L/16 model pre-trained on JFT-300M outperforms BiT-L, which is pre-trained on the same dataset, on all tasks, while requiring substantially less computational resources to train. The larger model, ViT-H/14, further improves the performance, especially on the more challenging datasets: ImageNet, CIFAR-100, and the VTAB suite](/img/papers/vit/p4-table2-text.png)](/img/papers/vit/p4-table2-text.png)
> [![The paragraph continues on the next page: this model still took substantially less compute to pre-train than prior state of the art. However, pre-training efficiency may be affected not only by the architecture choice, but also other parameters, such as training schedule, optimizer, weight decay. A controlled study follows in Section 4.4. Finally, the ViT-L/16 model pre-trained on the public ImageNet-21k dataset performs well on most datasets too, while taking fewer resources to pre-train: it could be trained using a standard cloud TPUv3 with 8 cores in approximately 30 days](/img/papers/vit/p4-table2-text2.png)](/img/papers/vit/p4-table2-text2.png)
>
> **What it says:** ViT-L/16 on JFT-300M "outperforms BiT-L (which is pre-trained on the same dataset) on all tasks, while requiring substantially less computational resources to train". ViT-H/14 "further improves the performance, especially on the more challenging datasets". Then a warning: "pre-training efficiency may be affected not only by the architecture choice, but also other parameters, such as training schedule, optimizer, weight decay". Last, the ImageNet-21k model "could be trained using a standard cloud TPUv3 with 8 cores in approximately 30 days".
>
> **What it means:**
>
> The paragraph makes three claims, and each one deserves a check. The first is the strongest: same data, a smaller ViT, better everywhere. We check "on all tasks" row by row below.
>
> The second claim is about where the Huge model helps. "Challenging" means the datasets where accuracy is still far from 100%, so there is room to improve. On CIFAR-10 or Flowers both models are already near the ceiling.
>
> The warning is honest and important. The compute numbers come from each team's own training runs, with their own schedules and settings. So "14.6 times cheaper" compares two recipes, not only two designs. Section 4.4 ([Part 5](part-5-scaling-and-inside-vit.md)) runs the controlled version of this comparison.

**"On all tasks".** The program compares ViT-L/16 (JFT) with BiT-L in each row. It also divides each gap by the larger of the two ± values ("std"). A result below 1 means that the gap is smaller than the usual spread between runs, so it may be luck:

```text
== 3. ViT-L/16 (JFT) against BiT-L, row by row (gap in points, and in units of the larger std) ==
  ImageNet             87.76 -  87.54 = +0.22   (larger std 0.03, gap = 7.3 std)   ViT-L/16 higher
  ImageNet ReaL        90.54 -  90.54 = +0.00   (larger std 0.03, gap = 0.0 std)   equal
  CIFAR-10             99.42 -  99.37 = +0.05   (larger std 0.06, gap = 0.8 std)   ViT-L/16 higher
  CIFAR-100            93.90 -  93.51 = +0.39   (larger std 0.08, gap = 4.9 std)   ViT-L/16 higher
  Oxford-IIIT Pets     97.32 -  96.62 = +0.70   (larger std 0.23, gap = 3.0 std)   ViT-L/16 higher
  Oxford Flowers-102   99.74 -  99.63 = +0.11   (larger std 0.03, gap = 3.7 std)   ViT-L/16 higher
  VTAB (19 tasks)      76.28 -  76.29 = -0.01   (larger std 1.70, gap = -0.0 std)   BiT-L higher
  ViT-L/16 (JFT) is strictly higher on 5 of 7 rows; ImageNet ReaL is a tie and VTAB is 0.01 lower, inside BiT-L's std of 1.70
```

So the exact count is five wins, one tie, and one row where BiT-L is 0.01 higher. The tie and the 0.01 are far inside the noise. BiT-L's VTAB results alone spread by 1.70 points. A fair reading is: ViT-L/16 is never measurably worse, and clearly better on four rows.

One more caution about the ± values. They measure only the luck of fine-tuning, because each model was pre-trained once. A second pre-training run of the same model could land a little higher or lower, and the table cannot show that spread. So a gap of 7.3 standard deviations on ImageNet is very unlikely to be fine-tuning luck for these two checkpoints. It is a weaker statement about the two designs in general.

**"Especially on the more challenging datasets".** The Huge model gains most where much is left to gain: VTAB (+1.35), ImageNet (+0.79) and CIFAR-100 (+0.65). On CIFAR-10 (+0.08) and Flowers (−0.06) almost nothing changes:

```text
  ViT-H/14 minus ViT-L/16 (both JFT), row by row: ImageNet +0.79, ImageNet ReaL +0.18, CIFAR-10 +0.08, CIFAR-100 +0.65, Oxford-IIIT Pets +0.24, Oxford Flowers-102 -0.06, VTAB (19 tasks) +1.35
```

**The public model.** ViT-L/16 from ImageNet-21k reaches 85.30% on ImageNet. That is 2.24 points below BiT-L, for 0.23k core-days against 9.9k:

```text
  ViT-L/16 (I21k) against BiT-L on ImageNet: -2.24 points, for 0.23k against 9.9k core-days
```

> [!TAKEAWAYS]
> - ViT-H/14 is best in 6 of 7 rows of Table 2, with 88.55% on ImageNet. ViT-L/16 takes the seventh, Flowers.
> - It needs 2.5k core-days to pre-train: 4.0 times less than BiT-L and 4.9 times less than Noisy Student.
> - ViT-L/16 against BiT-L, on the same data: 5 wins, 1 tie, and one row 0.01 lower, for 14.6 times less work.
> - Near 100%, compare errors. ViT-H/14 makes 2% to 28% fewer mistakes than BiT-L.
> - The costs come from different recipes, so "14.6 times" is not a clean comparison of two designs.

## Check yourself

<details><summary>Why is BiT-L a better test of the design than Noisy Student?</summary>

BiT-L uses the same pictures with the same labels, and the same plan: pre-train, then fine-tune. The main difference is the network. Noisy Student also learns in another way.

</details>

<details><summary>What does a small ± value not tell you?</summary>

It shows only the luck of fine-tuning. Each model was pre-trained once. A second pre-training could end a little higher or lower, and the table cannot show by how much.

</details>

**Try it yourself.** Model A has 98.0% and model B 98.5%. What share of the mistakes has gone?

<details><summary>Answer</summary>

The errors are 2.0% and 1.5%. The cut is $$(2.0 - 1.5)/2.0 = 25\%$$.

</details>

Next: what do [the scores themselves](vit-reading-the-scores.md) hide? Wrong labels, small tricks and pictures taken from odd angles.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Big Transfer](https://arxiv.org/abs/1912.11370) · [Noisy Student](https://arxiv.org/abs/1911.04252) · [vit_part4_tables.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_tables.py)

<figure><img src="/img/papers/vit/part4_tables-run.png" alt="Terminal output of vit_part4_tables.py: TPUv3-core-days in other units and the compute ratios, Table 2 as error rates, ViT-L/16 against BiT-L row by row, and the start of the Table 2 versus Table 5 comparison" loading="lazy" /><figcaption>The real output of vit_part4_tables.py (first 60 lines).</figcaption></figure>


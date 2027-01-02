---
title: "ViT Against the Best of 2020"
description: "Table 2 of the paper, row by row: two large Vision Transformers against the two strongest convolutional networks of their time. What 'better for less work' means, and how far the claim goes."
part: 4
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

{{FIG:p4_errors|Table 2 as error rates, ViT-H/14 (JFT) against BiT-L. Each row has its own scale. ViT-H/14 makes fewer mistakes on every benchmark: 8% fewer on ImageNet, 16% on CIFAR-100, 21% on CIFAR-10 and 28% on Oxford-IIIT Pets.}}

{{FIG:p4_compute|Pre-training compute against ImageNet accuracy for the five columns of Table 2. The JFT ViTs sit up and to the left of the two CNNs. ViT-L/16 (JFT) is 0.22 points above BiT-L for 14.6 times less compute.}}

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

<!--PAGE
slug: vit-reading-the-scores
title: "How to Read an ImageNet Score"
description: "ViT-H/14 scores 88.55% on ImageNet, 88.04% in another table, 90.72% with better labels and 61.7% on harder pictures. Four numbers for one model, and what each one means."
covers: "§4.2 (ReaL), Appendix C, Appendix D.9"
-->

A photo shows a cassette inside a cassette player. The model says "cassette". The label says "cassette player". Is the model wrong?

The largest Vision Transformer of the paper, ViT-H/14, has four different top scores: 88.55%, 88.04%, 90.72% and 61.7%. All are correct. They differ in the labels, in the last steps of training, and in the pictures. This page explains each of them.

### Top-1, top-5 and ImageNet ReaL

Models are tested on ImageNet's 50,000 validation pictures, each with one label out of 1,000. **Top-1 accuracy** is the share of pictures where the model's best guess is that label. In 2020, a group of researchers looked at the labels again:

> [!PAPER] Beyer et al. (2020), Are we done with ImageNet? · Abstract
> [![The abstract of Are we done with ImageNet: we ask whether recent progress on the ImageNet classification benchmark continues to represent meaningful generalization, or whether the community has started to overfit to the idiosyncrasies of its labeling procedure. We therefore develop a significantly more robust procedure for collecting human annotations of the ImageNet validation set. Using these new labels, we reassess the accuracy of recently proposed ImageNet classifiers, and find their gains to be substantially smaller than those reported on the original labels](/img/papers/vit/p4-ext-real.png)](/img/papers/vit/p4-ext-real.png)
>
> **What it says:** the authors ask whether progress on ImageNet still means real progress, or whether models now "overfit to the idiosyncrasies of its labeling procedure". They build "a significantly more robust procedure for collecting human annotations" of ImageNet's validation pictures, and find the recent "gains to be substantially smaller than those reported on the original labels".
>
> **What it means:**
>
> Each ImageNet test picture has one label, picked by one process years ago. Many pictures show two objects, and some labels are simply wrong. A model that answers "keyboard" for a photo of a keyboard and a mouse, labelled "mouse", is marked wrong.
>
> ReaL ("Reassessed Labels") lets a picture have several correct labels, chosen with more care. A model is right if its top answer is any of them. ReaL also leaves out the 3,163 pictures that got no valid label. Both changes help to explain why every ReaL number in Table 2 is higher than the ImageNet number above it.

> [!DEFINITION] Top-5 accuracy
> The share of pictures whose label is among the model's five best guesses. It forgives a model that puts a second sensible answer first.

We can see the problem with released models. [`vit_part4_top5.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_top5.py) runs three of them on 3,925 pictures of Imagenette, ten classes of ImageNet. Each model still chooses among all 1,000 classes:

```text
== top-1 and top-5 accuracy over all 1000 ImageNet classes, on the 3,925 Imagenette validation pictures ==
  ViT-B/16     top-1 83.13%   top-5 96.66%   top-1 wrong on 662 pictures, of which 531 have the label in the top 5
  ViT-L/16     top-1 84.92%   top-5 97.63%   top-1 wrong on 592 pictures, of which 499 have the label in the top 5
  ResNet-50    top-1 79.36%   top-5 95.95%   top-1 wrong on 810 pictures, of which 651 have the label in the top 5
```

ViT-L/16 is "wrong" on 592 pictures. In 499 of them, the label is among its five best guesses. Are those real mistakes? Here are eight, picked at random:

```text
  ViT-L/16, pictures whose top-1 is not the label but whose top-5 contains it (8 picked at random, seed 3):
    n02102040_2700.JPEG          label: English springer top-1: Boston bull            label at rank 3
    n02102040_8260.JPEG          label: English springer top-1: German short-haired pointer label at rank 3
    n02102040_880.JPEG           label: English springer top-1: Sussex spaniel         label at rank 2
    n02979186_15511.JPEG         label: cassette player  top-1: cassette               label at rank 2
    n03028079_26940.JPEG         label: church           top-1: bell cote              label at rank 2
    n03028079_9481.JPEG          label: church           top-1: monastery              label at rank 2
    n03028079_9560.JPEG          label: church           top-1: vault                  label at rank 3
    n03394916_38702.JPEG         label: French horn      top-1: cornet                 label at rank 2
```

<figure><img src="/img/papers/vit/p4-top5-misses.png" alt="Eight photos with their ImageNet label and ViT-L/16's top answer. Three English springer spaniels called Boston bull, German short-haired pointer and Sussex spaniel. A hand holding a cassette inside a cassette player, called cassette. A church tower called bell cote, a small church called monastery, a church interior called vault, and two musicians with a French horn and a large brass instrument called cornet" loading="lazy" /><figcaption>Eight of ViT-L/16's top-1 "errors" on Imagenette, picked at random. The label is in black, the model's first answer in orange. In each case the correct label is the model's second or third answer.</figcaption></figure>

Look at the pictures. The cassette is in the photo, inside the cassette player. A bell cote is the small tower that holds a church's bell, and the church photo shows one. The third church photo is taken inside, under its vault. The musicians hold a French horn and a second, larger brass instrument.

Only the three dog pictures are plain mistakes, and two of them name a similar hunting breed. Under ImageNet's single-label rule, all eight count as errors. Several of them are exactly what ReaL fixes.

So treat a single ImageNet number with care, above all near the top of a table. The second row of Table 2 is the check: with the ReaL labels, ViT-H/14 still leads, with 90.72%.

What this run cannot show: ten classes are far easier than 1,000, and these pictures are stored at 160 pixels. All three models were trained on ImageNet, and 3,791 of our 3,925 pictures have the file names of its training set. So the models have seen most of them before. Our numbers teach how the scores work. They are not a benchmark.

## Appendix C: the numbers behind Figure 3 {§C}

> [!PAPER] · Appendix C
> [![The start of Appendix C, Additional Results: we report detailed results corresponding to the figures presented in the paper. Table 5 corresponds to Figure 3 from the paper and shows transfer performance of different ViT models pre-trained on datasets of increasing size: ImageNet, ImageNet-21k, and JFT-300M](/img/papers/vit/p4-appc.png)](/img/papers/vit/p4-appc.png)
> [![Table 5 of the ViT paper: top-1 accuracy in percent of ViT-B/16, ViT-B/32, ViT-L/16, ViT-L/32 and ViT-H/14 on CIFAR-10, CIFAR-100, ImageNet, ImageNet ReaL, Oxford Flowers-102 and Oxford-IIIT Pets, after pre-training on ImageNet, ImageNet-21k or JFT-300M. Caption: these values correspond to Figure 3 in the main text. Models are fine-tuned at 384 resolution. Note that the ImageNet results are computed without additional techniques (Polyak averaging and 512 resolution images) used to achieve results in Table 2](/img/papers/vit/p4-table5.png)](/img/papers/vit/p4-table5.png)
>
> **What it says:** "Table 5 corresponds to Figure 3." Its models "are fine-tuned at 384 resolution", and its ImageNet results are "computed without additional techniques (Polyak averaging and 512 resolution images) used to achieve results in Table 2".
>
> **What it means:**
>
> Table 5 is Figure 3 as numbers, plus five more fine-tuning datasets. [How Much Data?](vit-how-much-data.md) draws three of them. The caption also explains a small puzzle: why ViT-H/14 on JFT scores 88.04 here but 88.55 in Table 2.
>
> The Table 2 runs used two extra tricks for ImageNet: a higher fine-tuning resolution (512 for ViT-L/16, 518 for ViT-H/14) and Polyak averaging. Table 5 uses neither. So the gap between the two tables measures what the tricks are worth.

> [!DEFINITION] Polyak averaging
> Keep a running average of the weights during fine-tuning, and use the average at the end. Each step does $$\bar\theta \leftarrow 0.9999\,\bar\theta + 0.0001\,\theta$$. Here $$\theta$$ are the current weights and $$\bar\theta$$ their average. It covers roughly the last $$1/(1 - 0.9999) = 10{,}000$$ steps, and smooths out the noise of single steps.

```text
== 4. Table 2 versus Table 5: ImageNet with and without Polyak averaging and 512/518 px fine-tuning ==
  ViT-H/14 (JFT)   Table 2: 88.55   Table 5 (384 px, no averaging): 88.04   difference +0.51
  ViT-L/16 (JFT)   Table 2: 87.76   Table 5 (384 px, no averaging): 87.12   difference +0.64
  ViT-L/16 (I21k)  Table 2: 85.30   Table 5 (384 px, no averaging): 85.15   difference +0.15
```

Together, the averaging and the larger pictures are worth 0.51 and 0.64 points for the JFT models, and 0.15 for the model from ImageNet-21k. We cannot tell how much each of the two adds.

So a part of the 88.55% is careful fine-tuning, not design. Without it, ViT-H/14 would still beat BiT-L (88.04 against 87.54). It would not pass the 88.4 of Noisy Student.

## Appendix D.9: ObjectNet {§D.9}

> [!PAPER] · Appendix D.9
> [![Appendix D.9, ObjectNet Results: we also evaluate our flagship ViT-H/14 model on the ObjectNet benchmark following the evaluation setup in Kolesnikov et al. (2020), resulting in 82.1% top-5 accuracy and 61.7% top-1 accuracy](/img/papers/vit/p4-d9.png)](/img/papers/vit/p4-d9.png)
>
> **What it says:** ViT-H/14 was evaluated on "the ObjectNet benchmark", with BiT's evaluation setup, "resulting in 82.1% top-5 accuracy and 61.7% top-1 accuracy".
>
> **What it means:**
>
> One sentence, and a sobering number. The same model that scores 88.55% on ImageNet scores 61.7% top-1 on ObjectNet. That is 26.85 points lower, on pictures of the same kinds of everyday objects.
>
> The drop is not special to ViT; every ImageNet model falls on ObjectNet. The point of the test is robustness: does the model recognise a chair when it lies on its side, on a bed, photographed from below?

> [!PAPER] Barbu et al. (2019), ObjectNet · Abstract
> [![The abstract of ObjectNet: we collect a large real-world test set, ObjectNet, for object recognition with controls where object backgrounds, rotations, and imaging viewpoints are random. When tested on ObjectNet, object detectors show a 40-45% drop in performance, with respect to their performance on other benchmarks, due to the controls for biases. ObjectNet is the same size as the ImageNet test set, 50,000 images, and by design does not come paired with a training set](/img/papers/vit/p4-ext-objectnet.png)](/img/papers/vit/p4-ext-objectnet.png)
>
> **What it says:** ObjectNet is a test set where "backgrounds, rotations, and imaging viewpoints are random". Models show "a 40-45% drop in performance" against other benchmarks. It is as large as the ImageNet test set and "does not come paired with a training set".
>
> **What it means:**
>
> Photos on the web are posed: mugs stand upright on tables, chairs face the camera. Models learn these habits along with the objects. ObjectNet's photographers were told to place each object at a random angle, on a random background, from a random viewpoint, so the habits stop working.
>
> No training set means no fine-tuning. A model must arrive with whatever robustness it has. ObjectNet shares 113 of its classes with ImageNet, and models are scored on those classes only.

How does ViT-H/14 compare with BiT-L on the same test? The ViT paper does not say, but the BiT paper lists BiT-L's score:

> [!PAPER] Kolesnikov et al. (2020), Big Transfer (BiT) · Table 6
> [![Table 6 of the BiT paper: results in percent on the ObjectNet test set, top-1 and top-5 accuracy, resize and crop or bounding box, for BiT-S, BiT-M and BiT-L ResNets from R50x1 to R152x4. BiT-L R152x4 reaches 58.7 top-1 and 80.0 top-5 with resize and crop](/img/papers/vit/p4-ext-bit-objectnet.png)](/img/papers/vit/p4-ext-bit-objectnet.png)
>
> **What it says:** "Results (%) on the ObjectNet test set", for BiT models of five sizes and three pre-training sets. With the standard "resize and crop" setting, BiT-L R152x4 gets 58.7% top-1 and 80.0% top-5.
>
> **What it means:**
>
> The ViT paper used "the evaluation setup in Kolesnikov et al. (2020)", which is this table's resize-and-crop setting. So the two numbers can be compared directly.
>
> ViT-H/14 is ahead by 3.0 points top-1 (61.7 against 58.7) and 2.1 points top-5 (82.1 against 80.0). The table also shows the paper's theme from the CNN side. More pre-training data helps a big model far more than a small one. From BiT-S to BiT-L, R50x1 gains 6.8 points top-1 and R152x4 gains 22.7.

```text
== 8. ObjectNet (Appendix D.9) ==
  ViT-H/14: ObjectNet top-1 61.7%, top-5 82.1%;  ImageNet top-1 (Table 2) 88.55%
  drop from ImageNet to ObjectNet, top-1: 26.85 points
  BiT-L (R152x4, JFT), the BiT paper, Table 6, resize and crop: ObjectNet top-1 58.7%, top-5 80.0%
  ViT-H/14 minus BiT-L on ObjectNet: top-1 +3.0, top-5 +2.1 points
  BiT paper, Table 6, top-1, BiT-S -> BiT-L: R50x1 30.8 -> 37.6 (+6.8), R152x4 36.0 -> 58.7 (+22.7)
```

> [!TAKEAWAYS]
> - Many ImageNet pictures have more than one right answer. ReaL accepts several, so scores rise: 90.72% for ViT-H/14.
> - In our run, 499 of 592 top-1 "mistakes" of ViT-L/16 had the label among the five best guesses.
> - Averaged weights and larger pictures add 0.51 points to ViT-H/14. Table 5 leaves them out, Table 2 includes them.
> - On ObjectNet, with odd angles and backgrounds, the same model falls from 88.55% to 61.7%. It is still 3.0 points above BiT-L.

## Check yourself

<details><summary>Two tables of one paper give 88.55 and 88.04 for the same model. Which one is right?</summary>

Both. They measure two ways to fine-tune it. Table 5 compares many models in the same plain way. Table 2 compares the best result with other records, so it uses every trick.

</details>

<details><summary>Why does ObjectNet come without a training set?</summary>

So that nobody can adapt to its odd angles and backgrounds. The model must already have learned to recognise things in unusual positions.

</details>

**Try it yourself.** A model makes 200 top-1 mistakes on 1,000 pictures. In 150 of them, the label is in the top five. What are its top-1 and top-5 accuracy?

<details><summary>Answer</summary>

Top-1 is $$800/1{,}000 = 80\%$$. Top-5 is $$(800 + 150)/1{,}000 = 95\%$$.

</details>

Next: one exam with 19 very different questions. [VTAB shows where ViT gains most](vit-vtab-nineteen-tasks.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Are we done with ImageNet?](https://arxiv.org/abs/2006.07159) · [vit_part4_top5.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_top5.py) · [vit_part4_tables.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_tables.py)

<!--PAGE
slug: vit-vtab-nineteen-tasks
title: "Nineteen Small Tasks: The VTAB Test"
description: "Flowers, tissue slides, and 'how many objects are in this scene?', each with only 1,000 labelled pictures. We rebuild the groups of Figure 2 from Table 9 and see where ViT gains most."
covers: "§4.2 (Figure 2), Appendix D.10 (Table 9)"
-->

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

{{FIG:p4_vtab_groups|The 19 VTAB tasks of Table 9 averaged into Figure 2's groups, for the three ViT models of Table 2. Natural and Specialized tasks score in the 80s. Structured tasks are much harder (57.5 to 65.0) and gain the most from JFT-300M and a larger model.}}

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

<!--PAGE
slug: vit-how-much-data
title: "How Much Data Does ViT Need?"
description: "Section 4.3: with one million pictures ViT loses to ResNets, with 300 million it wins. Two series of experiments show where the lines cross, and that the amount of data is the reason."
covers: "§4.3, Figures 3 and 4, Table 5"
-->

Train a large and a smaller Vision Transformer (ViT) on 1.3 million pictures. The large one is worse. Train both on 303 million. Now the large one wins by 3 points. The designs are the same. The data has changed, and the training recipe with it.

This is the most important experiment of the paper. ViT has very little knowledge about pictures built in. So it must learn that knowledge, and learning needs examples. How many?

## Pre-training data requirements {§4.3}

> [!PAPER] · §4.3
> [![The opening of Section 4.3, Pre-training Data Requirements: the Vision Transformer performs well when pre-trained on a large JFT-300M dataset. With fewer inductive biases for vision than ResNets, how crucial is the dataset size? We perform two series of experiments. First, we pre-train ViT models on datasets of increasing size: ImageNet, ImageNet-21k, and JFT-300M. To boost the performance on the smaller datasets, we optimize three basic regularization parameters: weight decay, dropout, and label smoothing. When pre-trained on the smallest dataset, ImageNet, ViT-Large models underperform compared to ViT-Base models, despite moderate regularization. With ImageNet-21k pre-training, their performances are similar. Only with JFT-300M, do we see the full benefit of larger models](/img/papers/vit/p4-data-intro.png)](/img/papers/vit/p4-data-intro.png)
>
> **What it says:** "With fewer inductive biases for vision than ResNets, how crucial is the dataset size?" (An inductive bias is an assumption built into the design.) Two series of experiments answer it. In the first, ViT models are pre-trained "on datasets of increasing size", and three regularization settings ("weight decay, dropout, and label smoothing") are tuned to help on the smaller ones. After ImageNet pre-training, "ViT-Large models underperform compared to ViT-Base models". After ImageNet-21k, "their performances are similar". "Only with JFT-300M, do we see the full benefit of larger models."
>
> **What it means:**
>
> This section turns the paper's thesis into an experiment. [Part 2](part-2-the-model.md) showed that ViT builds in almost no knowledge about pictures. If that is true, it must learn everything from data, so the amount of data should decide how well it does.
>
> The first series is generous to the small datasets. Small data invites memorising, and the three tuned settings fight memorising. So when Large still loses to Base on ImageNet, the loss is not for lack of effort. It is the data.
>
> The pattern has three steps: Large loses (1.3 million pictures), ties (14 million), wins clearly (303 million). Bigger models are hungrier, and only the largest set feeds them.

The three brakes against memorising work in different ways:

> [!DEFINITION] Weight decay, dropout, label smoothing
> **Weight decay** pulls every weight a little towards zero at each step. **Dropout** sets some of the numbers between layers to zero at random, for example 10%, so the model cannot rely on one path. **Label smoothing** asks for a little less than 100% certainty.

Label smoothing in numbers: with $$K$$ classes and a value $$\varepsilon$$, the right class gets the target $$1 - \varepsilon + \varepsilon/K$$ and every other class $$\varepsilon/K$$. For $$K = 4$$ and $$\varepsilon = 0.1$$ the target is $$(0.925, 0.025, 0.025, 0.025)$$.

## The first series: three datasets

> [!PAPER] · Figure 3
> [![Figure 3 of the ViT paper: ImageNet top-1 accuracy against the pre-training dataset, ImageNet, ImageNet-21k and JFT-300M. A grey band shows the range of BiT ResNets. Circles for ViT-B/32, ViT-B/16, ViT-L/32, ViT-L/16 and ViT-H/14, larger circles for larger models. Caption: transfer to ImageNet. While large ViT models perform worse than BiT ResNets (shaded area) when pre-trained on small datasets, they shine when pre-trained on larger datasets. Similarly, larger ViT variants overtake smaller ones as the dataset grows](/img/papers/vit/p4-figure3.png)](/img/papers/vit/p4-figure3.png)
> [![The text on Figure 3: Figure 3 also shows the performance region spanned by BiT models of different sizes. The BiT CNNs outperform ViT on ImageNet, but with the larger datasets, ViT overtakes](/img/papers/vit/p4-figure3-text.png)](/img/papers/vit/p4-figure3-text.png)
>
> **What it says:** "While large ViT models perform worse than BiT ResNets (shaded area) when pre-trained on small datasets, they shine when pre-trained on larger datasets." Also, "larger ViT variants overtake smaller ones as the dataset grows". The grey band is the "region spanned by BiT models of different sizes".
>
> **What it means:**
>
> Read the figure as three columns, one per pre-training set. In each column, the grey band shows where the BiT ResNets landed, from the smallest to the largest. The coloured circles are the five ViTs, and a bigger circle means a bigger model.
>
> In the ImageNet column every ViT sits inside or below the band: the CNNs are as good or better. In the JFT-300M column the picture flips. ViT-H/14 reaches the top edge of the band, and ViT-L/16 sits just under it. The small ViT-B/32 is still far below. Size only pays when the data is there.

{{FIG:p4_table5|Table 5 as three small charts, one per fine-tuning dataset. Each line is one ViT size across the three pre-training sets; dashed lines are the /32 models. On ImageNet, ViT-B/16 leads after ImageNet pre-training (77.91), and ViT-H/14 leads after JFT-300M (88.04). On CIFAR-100, the /32 models keep up after the two smaller sets, but fall about 1.5 points behind after JFT-300M.}}

Table 5 in Appendix C gives the numbers behind this figure:

```text
== 5. Table 5: ImageNet top-1 after fine-tuning, by pre-training dataset (the numbers behind Figure 3) ==
  pre-trained on ImageNet      ViT-B/16 77.91  ViT-B/32 73.38  ViT-L/16 76.53  ViT-L/32 71.16
      best to worst: ViT-B/16 > ViT-L/16 > ViT-B/32 > ViT-L/32;   ViT-L/16 - ViT-B/16 = -1.38
  pre-trained on ImageNet-21k  ViT-B/16 83.97  ViT-B/32 81.28  ViT-L/16 85.15  ViT-L/32 80.99  ViT-H/14 85.13
      best to worst: ViT-L/16 > ViT-H/14 > ViT-B/16 > ViT-B/32 > ViT-L/32;   ViT-L/16 - ViT-B/16 = +1.18
  pre-trained on JFT-300M      ViT-B/16 84.15  ViT-B/32 80.73  ViT-L/16 87.12  ViT-L/32 84.37  ViT-H/14 88.04
      best to worst: ViT-H/14 > ViT-L/16 > ViT-L/32 > ViT-B/16 > ViT-B/32;   ViT-L/16 - ViT-B/16 = +2.97
  ImageNet -> JFT-300M pre-training: ViT-B/16 gains +6.24 points, ViT-L/16 gains +10.59 points
```

Three things stand out. First, the winner changes. ViT-B/16 leads after ImageNet pre-training, and ViT-H/14 leads after JFT-300M. On ImageNet-21k the Huge model only ties ViT-L/16 (85.13 against 85.15), and the paper did not train it on ImageNet alone.

Second, more data helps the bigger model more: from ImageNet to JFT-300M, ViT-B/16 gains 6.24 points and ViT-L/16 gains 10.59. (On JFT, ViT-L/16 made 14 passes and ViT-B/16 only 7. With 7 each, the gap is 86.30 − 84.15 = 2.15 points.) Third, ViT-L/32 jumps from last place to third. With a 32-pixel patch it has 4 times fewer tokens than ViT-L/16, so it sees the picture more coarsely. With enough data, its size starts to pay anyway.

A footnote explains one detail:

> [!PAPER] · Footnote 2
> [![Footnote 2: note that the ImageNet pre-trained models are also fine-tuned, but again on ImageNet. This is because the resolution increase during fine-tuning improves the performance](/img/papers/vit/p4-footnote2.png)](/img/papers/vit/p4-footnote2.png)
>
> **What it says:** "the ImageNet pre-trained models are also fine-tuned, but again on ImageNet", because "the resolution increase during fine-tuning improves the performance".
>
> **What it means:**
>
> A model pre-trained on ImageNet and tested on ImageNet seems to need no fine-tuning. It gets one anyway, at a higher resolution, for the same reason every other model does.
>
> [Part 3](part-3-fine-tuning-and-setup.md) showed the step: pre-train at 224 pixels, fine-tune at 384, with the position embeddings stretched in 2D. Doing it for every row keeps the comparison fair. Each ImageNet number then comes from the same two-step recipe, whatever the pre-training set.

## The second series: one dataset, four sizes

> [!PAPER] · §4.3
> [![The second series of Section 4.3: second, we train our models on random subsets of 9M, 30M, and 90M as well as the full JFT-300M dataset. We do not perform additional regularization on the smaller subsets and use the same hyper-parameters for all settings. This way, we assess the intrinsic model properties, and not the effect of regularization. We do, however, use early-stopping, and report the best validation accuracy achieved during training. To save compute, we report few-shot linear accuracy instead of full fine-tuning accuracy. Vision Transformers overfit more than ResNets with comparable computational cost on smaller datasets. For example, ViT-B/32 is slightly faster than ResNet50; it performs much worse on the 9M subset, but better on 90M+ subsets. The same is true for ResNet152x2 and ViT-L/16. This result reinforces the intuition that the convolutional inductive bias is useful for smaller datasets, but for larger ones, learning the relevant patterns directly from data is sufficient, even beneficial](/img/papers/vit/p4-subsets.png)](/img/papers/vit/p4-subsets.png)
>
> **What it says:** the second series trains on "random subsets of 9M, 30M, and 90M" pictures and on the full JFT-300M. It does "not perform additional regularization" and keeps the same settings everywhere, to measure "intrinsic model properties". It uses "early-stopping" and reports "few-shot linear accuracy". The finding: "Vision Transformers overfit more than ResNets with comparable computational cost on smaller datasets". "ViT-B/32 is slightly faster than ResNet50; it performs much worse on the 9M subset, but better on 90M+ subsets." The conclusion: "the convolutional inductive bias is useful for smaller datasets, but for larger ones, learning the relevant patterns directly from data is sufficient, even beneficial."
>
> **What it means:**
>
> The first series compared datasets that differ in more than size: ImageNet, ImageNet-21k and JFT have different pictures and different labels. The second series removes that doubt. All four training sets are random samples of one dataset, so only the amount changes.
>
> It also removes the tuning. The first series helped small data with regularization; this one uses one fixed recipe. What is left is the bare tendency of each design. Think of two students with different talents. Both read a short part of one textbook, then a longer part. After each part, we compare them.
>
> The pairs are matched by cost, not by size: ViT-B/32 against ResNet-50, ViT-L/16 against ResNet152x2. In each pair the ResNet wins with 9 million pictures and loses with 90 million or more. "Even beneficial" is the bold part. With enough data, the CNN's built-in assumptions stop helping and start to hold it back.

> [!DEFINITION] Overfitting
> The model learns details that are true only for its training pictures. It scores high on them and lower on new ones. More freedom and less data make this worse.

> [!DEFINITION] Early stopping
> Test the model now and then on pictures that were set aside, and keep the best version, not the last one.

These models are not fine-tuned. They are judged by [the few-shot test](vit-few-shot-test.md). Freeze the model and take 5 labelled pictures for each of the 1,000 classes. Then fit one linear layer with a formula. That is cheap, so many models can be tested.

> [!PAPER] · Figure 4
> [![Figure 4 of the ViT paper: linear 5-shot ImageNet top-1 accuracy against the number of JFT pre-training samples, 10M, 30M, 100M and 300M, for ViT-L/16, ViT-L/32, ViT-B/32, ViT-b/32, ResNet50x1 (BiT) and ResNet152x2 (BiT). Caption: linear few-shot evaluation on ImageNet versus pre-training size. ResNets perform better with smaller pre-training datasets but plateau sooner than ViT, which performs better with larger pre-training. ViT-b is ViT-B with all hidden dimensions halved](/img/papers/vit/p4-figure4.png)](/img/papers/vit/p4-figure4.png)
>
> **What it says:** "Linear few-shot evaluation on ImageNet versus pre-training size. ResNets perform better with smaller pre-training datasets but plateau sooner than ViT, which performs better with larger pre-training." "ViT-b is ViT-B with all hidden dimensions halved."
>
> **What it means:**
>
> The x-axis is the size of the JFT subset, on a log scale, from about 10 million to 300 million pictures. The y-axis is 5-shot ImageNet accuracy of the frozen model. Each line is one model trained from scratch on that much data.
>
> Look at the slopes. The two grey ResNet lines are nearly flat after 30 million pictures: more data barely helps them. The ViT-L/16 and ViT-L/32 lines climb all the way. On the smallest subset, the ResNet152x2 line is the highest of all. At 300 million, ViT-L/16 is above it.
>
> "Plateau" is the key word. A built-in assumption is like a ceiling as well as a head start. The ResNets reach their ceiling early. The two large ViTs are still rising at 300 million pictures.

Put the two series together. The first has the best recipe for each dataset, but its datasets differ in more than size. The second changes only the amount, with one plain recipe. Both tell the same story, and that makes it strong.

| Pictures | Who leads |
|---|---|
| 1.3 million (ImageNet) | ResNets. Among ViTs, Base beats Large |
| 9 million (JFT subset) | ResNets, at similar cost |
| 14 million (ImageNet-21k) | Large and Base ViT are close |
| 90 million and more (JFT subsets) | ViT, at similar cost |
| 303 million (JFT-300M) | the largest ViT |

Where exactly is the crossing? The paper tested 9, 30, 90 and 303 million. For its two pairs of similar cost, it lies somewhere between 9 and 90 million. The match is rough: ViT-L/16 costs about 1.4 times as much as its ResNet. It is not a law of nature: another recipe or another test would move it.

> [!TAKEAWAYS]
> - After pre-training on ImageNet, ViT-L/16 is 1.38 points *below* ViT-B/16. After ImageNet-21k it is 1.18 above, and after JFT-300M 2.97 above (2.15 with equally long training).
> - On parts of JFT, ResNets win with 9 million pictures, and ViTs of similar cost win with 90 million or more.
> - ResNets start higher and flatten earlier. The large ViTs are still rising at 300 million.
> - Built-in knowledge about pictures is a head start when data is scarce. With enough data, learning it is as good or better.

## Check yourself

<details><summary>Why was the second series needed?</summary>

ImageNet, ImageNet-21k and JFT differ in their pictures and labels, not only in size. The second series takes random parts of one dataset. Then only the amount changes.

</details>

<details><summary>Why does a large ViT lose to a smaller one on ImageNet?</summary>

It has more freedom, so with only 1.3 million pictures it memorises more and learns fewer general rules. Even with three brakes against memorising, it stays behind.

</details>

**Try it yourself.** Label smoothing with $$K = 10$$ and $$\varepsilon = 0.2$$: what are the targets?

<details><summary>Answer</summary>

The right class gets $$1 - 0.2 + 0.02 = 0.82$$. Each of the other nine gets 0.02. The sum is $$0.82 + 9 \times 0.02 = 1$$.

</details>

Next: can we see this on one laptop? [Two experiments of our own](vit-two-experiments.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Big Transfer](https://arxiv.org/abs/1912.11370) · [vit_part4_tables.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_tables.py)

<!--PAGE
slug: vit-two-experiments
title: "Two Experiments of Our Own"
description: "A small ViT against a small ResNet from scratch on 1,000 to 50,000 pictures, and seven released models with one to ten labelled pictures per class. What the results show, and what they cannot."
covers: "§4.3, in small"
-->

The paper needed hundreds of millions of pictures for its data experiment. We have a laptop. Can we still see its two main points?

The first point: with little data, a Vision Transformer (ViT) loses to a ResNet. For that, we train both from scratch. The second point: once it is pre-trained on much data, a ViT needs very little for a new task. For that, we freeze seven released models and give them one to ten pictures per class.

### Section 4.3 in miniature: training from scratch on growing data

[`vit_part4_scratch.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_scratch.py) uses CIFAR-10, tiny pictures in ten classes:

- **The data:** 1,000, 5,000 and all 50,000 training pictures. Each set lies inside the next.
- **Two models of equal cost:** a small ViT with patches of 4×4, so 64 tokens and the [class] token, and a small ResNet.
- **One recipe for all six runs:** 2,500 steps of 128 pictures, with random crops and flips.
- **Early stopping:** we test every 250 steps and keep the best score. We use 5,000 of the official test pictures for this, so the scores are slightly too kind. That holds for both models.

```text
== Section 4.3 in miniature: CIFAR-10 from scratch, same recipe for both models and every data size ==
  ViT    (4x4 patches -> 64 tokens + [class], D 128, 6 layers, 4 heads, MLP 512): 1.21M parameters, 77M multiply-adds per image
  ResNet (ResNet-18 layout, widths 24-48-96-192, BatchNorm):                     1.58M parameters, 79M multiply-adds per image
  recipe: AdamW lr 0.001, warm-up 250 steps then cosine, weight decay 0.05, batch 128, 2500 steps, crop + flip;
          validation on 5,000 CIFAR-10 test images every 250 steps, best value kept (early stopping)
    images  per class  epochs   ViT best  ResNet best  ResNet - ViT
     1,000        100     320      39.0%        54.6%        +15.5
     5,000        500      64      57.4%        76.5%        +19.1
    50,000      5,000       6      63.8%        84.2%        +20.5
  going from 1,000 to 50,000 images: ViT 39.0% -> 63.8% (+24.7), ResNet 54.6% -> 84.2% (+29.7)
```

{{FIG:p4_scratch|Best validation accuracy of the small ViT and the small ResNet, trained from scratch on 1,000, 5,000 and 50,000 CIFAR-10 pictures with one recipe. The ResNet is ahead at every size we can afford, by 15.5 to 20.5 points.}}

**The ResNet wins at every size, by 15.5 to 20.5 points.** Our largest set has 50,000 pictures. The smallest part of JFT in the paper has 9 million, 180 times more, and even there the ResNet-50 beats ViT-B/32. So we are far below the place where the lines cross.

**Both models memorise, but not equally well.** The training curves:

```text
== the training curves of vit_part4_scratch.py: validation accuracy (%) and smoothed training loss ==
   1,000 images  ViT    step 500: 36.0% / loss 1.272  step 1500: 37.7% / loss 0.080  step 2500: 38.6% / loss 0.004   best 39.0% at step 2000
   1,000 images  ResNet step 500: 47.5% / loss 0.360  step 1500: 53.3% / loss 0.003  step 2500: 54.1% / loss 0.001   best 54.6% at step 2000
  50,000 images  ViT    step 500: 41.5% / loss 1.657  step 1500: 57.7% / loss 1.230  step 2500: 63.8% / loss 1.059   best 63.8% at step 2500
  50,000 images  ResNet step 500: 55.0% / loss 1.047  step 1500: 79.7% / loss 0.594  step 2500: 84.2% / loss 0.432   best 84.2% at step 2500
```

With 1,000 pictures, both push the training loss almost to zero. They know their pictures by heart. But the ViT stops near 38% to 39% on new pictures, and the ResNet reaches 54%. The ResNet's built-in rules make even memorised pictures more useful.

**More data does not close the gap here.** From 1,000 to 50,000 pictures, the ViT gains 24.7 points and the ResNet 29.7. With 50,000 pictures, 2,500 steps are only about 6 passes, and both curves are still rising. So the short training limits both, and probably the ViT more.

What this cannot show: the crossing itself. Each point is also one single run, so a difference of a point or two means nothing.

### Few-shot on the released models: our small analogue of Figure 4

Now the second point. [`vit_part4_fewshot.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_fewshot.py) freezes each model and fits [one linear layer with an exact formula](vit-few-shot-test.md).

- **Five ViTs,** from B/32 to H/14, pre-trained on ImageNet-21k (14 million pictures).
- **Two ResNet-50s:** one from Big Transfer (BiT), and one trained on ImageNet only (1.3 million).
- **Two tasks:** CIFAR-100 with 100 classes, and Oxford-IIIT Pets with 37 breeds. We test on 1,000 and 1,110 pictures.

For each $$k$$, we draw 5 random sets of $$k$$ pictures per class from a pool of 20 per class. Each set gets the closed form of [the few-shot test](vit-few-shot-test.md). First, every vector is scaled to length 1, and the mean of the training vectors is subtracted. The penalty $$\lambda$$ is chosen once per model and dataset, from nine values, on 5 other training pictures per class. No test picture is ever used to choose anything.

For Pets, this is a whole training set with one picture per breed:

<figure><img src="/img/papers/vit/p4-pets-oneshot.png" alt="A grid of 37 small photos, one per breed of the Oxford-IIIT Pets dataset, each labelled with its breed: abyssinian, american bulldog, american pit bull terrier, basset hound, beagle, bengal, birman, bombay, boxer, british shorthair, chihuahua, egyptian mau, english cocker spaniel, english setter, german shorthaired, great pyrenees, havanese, japanese chin, keeshond, leonberger, maine coon, miniature pinscher, newfoundland, persian, pomeranian, pug, ragdoll, russian blue, saint bernard, samoyed, scottish terrier, shiba inu, siamese, sphynx, staffordshire bull terrier, wheaten terrier and yorkshire terrier" loading="lazy" /><figcaption>The complete training set of one 1-shot draw on Oxford-IIIT Pets: 37 pictures, one per breed. The frozen model never sees any other labelled picture of these breeds.</figcaption></figure>

The results, with the spread over the five draws:

```text
-- CIFAR-100 (100 classes, chance = 1.0%) --
  model                      dim  lambda        1-shot        2-shot        5-shot       10-shot
  ViT-B/32                   768       1    53.9 ± 2.6    67.1 ± 1.1    77.8 ± 0.8    81.3 ± 0.5
  ViT-B/16                   768       1    54.4 ± 2.0    68.1 ± 0.3    77.2 ± 0.4    80.6 ± 0.7
  ViT-L/32                  1024       1    55.1 ± 2.8    68.7 ± 0.8    78.3 ± 0.9    81.1 ± 0.3
  ViT-L/16                  1024     0.1    64.0 ± 3.3    74.9 ± 1.5    82.2 ± 0.9    84.3 ± 0.3
  ViT-H/14                  1280       1    46.8 ± 2.6    59.8 ± 1.7    69.8 ± 0.7    74.9 ± 0.7
  BiT R50x1                 2048     0.1    42.2 ± 2.6    54.0 ± 1.2    64.0 ± 1.3    69.4 ± 0.4
  ResNet-50 (ImageNet-1k)   2048     0.1    26.1 ± 2.5    37.0 ± 2.2    49.2 ± 1.2    56.1 ± 1.0

-- Oxford-IIIT Pets (37 classes, chance = 2.7%) --
  model                      dim  lambda        1-shot        2-shot        5-shot       10-shot
  ViT-B/32                   768     100    67.5 ± 6.1    77.1 ± 2.5    82.0 ± 0.6    83.3 ± 0.7
  ViT-B/16                   768     0.1    75.0 ± 4.6    81.3 ± 1.9    85.7 ± 0.6    87.6 ± 0.6
  ViT-L/32                  1024       1    65.7 ± 3.5    74.6 ± 2.1    79.5 ± 0.7    81.9 ± 0.2
  ViT-L/16                  1024     0.1    74.6 ± 3.0    80.7 ± 1.9    84.6 ± 0.5    86.9 ± 0.2
  ViT-H/14                  1280     0.1    66.6 ± 5.1    77.6 ± 1.7    83.0 ± 0.7    85.2 ± 0.7
  BiT R50x1                 2048     0.1    66.8 ± 4.5    77.7 ± 1.4    84.7 ± 1.2    87.6 ± 1.2
  ResNet-50 (ImageNet-1k)   2048       1    76.6 ± 5.2    82.8 ± 2.1    86.6 ± 1.1    88.9 ± 0.6
```

{{FIG:p4_fewshot|Our few-shot linear accuracy on frozen features, against labelled pictures per class (log scale). On CIFAR-100 every ViT pre-trained on ImageNet-21k is above both ResNet-50s at every k. On Pets the ResNet-50 trained on ImageNet-1k is on top at 10-shot (88.9%), and ViT-B/16 and the BiT ResNet share second place (87.6%).}}

**One picture per class already works.** The frozen ViT-L/16 names 64.0% of the CIFAR-100 pictures correctly, where guessing gives 1%. With ten it reaches 84.3%. Table 2 gives 93.25% for this kind of model after fine-tuning on all 50,000 pictures. We used 1,000.

**On CIFAR-100, the ViTs win.** With ten pictures per class they score 74.9% to 84.3%, the two ResNets 69.4% and 56.1%. But we could not confirm which data the BiT model was trained on, and the other ResNet saw only 1.3 million pictures. So this compares released files, not designs.

**On Pets, the order turns.** At least 20 of the 37 breeds have an ImageNet class of the same name:

```text
  20 of 37 breeds have an ImageNet-1k class of the same name: american pit bull terrier, basset hound, beagle, boxer, chihuahua, english cocker spaniel, english setter, great pyrenees, keeshond, miniature pinscher, newfoundland, persian, pomeranian, pug, saint bernard, samoyed, scottish terrier, siamese, staffordshire bull terrier, yorkshire terrier
```

The ResNet-50 from ImageNet learned these very labels, and it leads with 88.9%. ImageNet-21k has these breeds too, but among about 21,000 classes. That may explain the lead, but we did not test it. ViT-B/16 and the BiT model follow with 87.6%. On CIFAR-100, with classes such as "apple" and "cloud", the same ResNet is last. So a few-shot score may also depend on how well the old labels fit the new task.

**Larger is not always better.** ViT-H/14 is below ViT-L/16 on both tasks, 74.9% against 84.3% on CIFAR-100. In the paper's Table 5, after ImageNet-21k and fine-tuning, it is slightly ahead on CIFAR-100, 93.82 against 93.44. Our test is different, because it freezes the model. We do not know why the Huge model does so much worse here.

Could it be our rounding? We ran the models with 16-bit numbers, so we compared the vectors with 32-bit ones:

```text
== 4. does float16 change the features? ViT-H/14 on 4 CIFAR-100 test pictures, float16 on the GPU against float32 on the CPU ==
  cosine similarity float16 vs float32, per picture: 1.000000, 0.999999, 1.000000, 1.000000
```

A cosine of 1 means the same direction. So rounding is not the reason.

**For the Base models, the patch size hardly matters on CIFAR-100.** ViT-B/32 (81.3%) is level with ViT-B/16 (80.6%) at 10-shot. The paper's Table 5 shows the same thing after ImageNet-21k pre-training: ViT-B/32 91.97 against ViT-B/16 91.67 on CIFAR-100. But for the Large models it does matter in our test: ViT-L/16 has 84.3% and ViT-L/32 81.1%.

What this experiment cannot show: it uses no JFT-300M, no fine-tuning and small test sets, and the checkpoints are not the paper's exact runs. The ± values are the spread over 5 draws of the training pictures (at $$k = 10$$ they are below 1.3 points), not over test sets. The one thing it can show is the paper's practical point: a large pre-trained ViT gives useful features from a handful of labelled pictures.

> [!PAPER] · §4.3
> [![The last paragraph of Section 4.3: overall, the few-shot results on ImageNet (Figure 4), as well as the low-data results on VTAB (Table 2) seem promising for very low-data transfer. Further analysis of few-shot properties of ViT is an exciting direction of future work](/img/papers/vit/p4-outlook.png)](/img/papers/vit/p4-outlook.png)
>
> **What it says:** the few-shot results and the VTAB results "seem promising for very low-data transfer", and "further analysis of few-shot properties of ViT is an exciting direction of future work".
>
> **What it means:**
>
> Note the turn in this sentence. The whole section said that ViT needs a lot of data. That is true of pre-training. Once pre-trained on a lot of data, the model needs very little data for a new task. VTAB gives it 1,000 examples, and Figure 4 gives it 5 per class.
>
> So the data cost is paid once, up front, and every later task is cheap. This is the same trade that language models made with BERT. Our own few-shot runs above show the same pattern on released checkpoints.

> [!TAKEAWAYS]
> - From scratch on 1,000 to 50,000 pictures, a small ResNet beats a small ViT of equal cost by 15.5 to 20.5 points.
> - With 1,000 pictures both memorise all of them. On new pictures the ViT gets 39.0% and the ResNet 54.6%.
> - A frozen ViT-L/16, pre-trained on 14 million pictures, reaches 64.0% on CIFAR-100 from one picture per class, and 84.3% from ten.
> - A few-shot score may also depend on the labels seen before. On Pets, a ResNet-50 trained only on ImageNet came first.
> - The data is paid for once, in pre-training. Each later task needs little.

## Check yourself

<details><summary>Our ResNet wins at every size. Does that contradict the paper?</summary>

No. The paper also finds ResNets ahead with few pictures. Its smallest JFT subset is 180 times larger than our largest set. The crossing lies above 9 million pictures.

</details>

<details><summary>Why is the spread so large with one picture per class?</summary>

Everything depends on the single picture that was drawn. An unusual photo of a beagle gives a poor idea of beagles. With ten pictures, one odd photo matters less.

</details>

**Try it yourself.** How many labelled pictures does the 5-shot test use on Pets, and on CIFAR-100?

<details><summary>Answer</summary>

On Pets $$5 \times 37 = 185$$, and on CIFAR-100 $$5 \times 100 = 500$$.

</details>

Next: what does a model cost for the quality it gives? [The scaling study](part-5-scaling-and-inside-vit.md) compares ViTs, ResNets and hybrids at equal compute.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [vit_part4_scratch.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_scratch.py) · [vit_part4_fewshot.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_fewshot.py)

<figure><img src="/img/papers/vit/part4_fewshot-run.png" alt="Terminal output of vit_part4_fewshot.py: the tiny closed-form example, the dataset sizes, the few-shot accuracy tables for CIFAR-100 and Oxford-IIIT Pets, the breed overlap with ImageNet-1k and the float16 check" loading="lazy" /><figcaption>The real output of vit_part4_fewshot.py.</figcaption></figure>

<figure><img src="/img/papers/vit/part4_scratch-run.png" alt="Terminal output of vit_part4_scratch.py: the two models with their parameters and multiply-adds, the training recipe, and the best validation accuracy of each model for each CIFAR-10 subset size" loading="lazy" /><figcaption>The real output of vit_part4_scratch.py.</figcaption></figure>

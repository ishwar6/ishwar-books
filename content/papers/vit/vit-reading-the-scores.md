---
title: "How to Read an ImageNet Score"
description: "ViT-H/14 scores 88.55% on ImageNet, 88.04% in another table, 90.72% with better labels and 61.7% on harder pictures. Four numbers for one model, and what each one means."
part: 4.2
covers: "§4.2 (ReaL), Appendix C, Appendix D.9"
date: 2026-10-17
tags: [vit, vision-transformer, transformers, computer-vision, transfer-learning, benchmarks]
---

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


---
title: "The Pictures and the Rivals"
description: "Section 4.1: three training sets from 1.3 million to 303 million pictures, the tests that follow, and the two convolutional rivals. With Batch Norm, Group Norm and Weight Standardization worked by hand."
part: 3.2
covers: "§4 (opening), §4.1 (Datasets, baselines)"
date: 2026-10-17
tags: [vit, vision-transformer, fine-tuning, transfer-learning, computer-vision]
---

You have built a new kind of engine. To show that it is good, you need three things: fuel, a race track and a strong opponent. A weak opponent would prove nothing.

For the Vision Transformer (ViT), the fuel is pictures, up to 303 million of them. The tracks are public tests such as ImageNet. The opponents are the best convolutional networks (CNNs) of 2020. This page introduces all three, and shows one small change that makes a CNN a stronger opponent. The main opponent is a **ResNet**, a deep CNN in which each block adds its input back to its output.

## The experiments: three model families {§4}

> [!PAPER] · §4
> [![The opening of Section 4, Experiments: we evaluate the representation learning capabilities of ResNet, Vision Transformer (ViT), and the hybrid. To understand the data requirements of each model, we pre-train on datasets of varying size and evaluate many benchmark tasks. When considering the computational cost of pre-training the model, ViT performs very favourably, attaining state of the art on most recognition benchmarks at a lower pre-training cost. Lastly, we perform a small experiment using self-supervision](/img/papers/vit/p3-experiments-intro.png)](/img/papers/vit/p3-experiments-intro.png)
>
> **What it says:** the paper evaluates "the representation learning capabilities of ResNet, Vision Transformer (ViT), and the hybrid", pre-trained on "datasets of varying size". ViT reaches the state of the art "at a lower pre-training cost". A small experiment uses "self-supervision".
>
> **What it means:**
>
> This paragraph is the table of contents of the results. Three model families, three dataset sizes, many tasks, and the cost of each run. [ViT Against the Best](part-4-results.md) starts with the results. [The scaling study](part-5-scaling-and-inside-vit.md) reads the cost.
>
> "Representation learning" is the frame for everything. The real product of pre-training is not the head, which is thrown away. It is the body, which turns any picture into a useful vector. Every test that follows asks how good that vector is for a new task.

> [!DEFINITION] Representation
> The vector that a model makes from a picture, before any head for a special task. In ViT-B it has 768 numbers. In a good representation, pictures of the same kind lie close together, so a simple head can separate the classes.

## Datasets {§4.1}

> [!PAPER] · §4.1
> [![Section 4.1, Datasets: to explore model scalability, we use the ILSVRC-2012 ImageNet dataset with 1k classes and 1.3M images, its superset ImageNet-21k with 21k classes and 14M images, and JFT with 18k classes and 303M high-resolution images. We de-duplicate the pre-training datasets with respect to the test sets of the downstream tasks following Kolesnikov et al. (2020)](/img/papers/vit/p3-datasets.png)](/img/papers/vit/p3-datasets.png)
>
> **What it says:** three pre-training sets of growing size: ImageNet ("1k classes and 1.3M images"), ImageNet-21k ("21k classes and 14M images") and JFT ("18k classes and 303M high-resolution images"). "We de-duplicate the pre-training datasets w.r.t. the test sets of the downstream tasks."
>
> **What it means:**
>
> Each step up is about 11 and then 22 times bigger in pictures: 1.3 million, 14 million, 303 million. That ladder is the paper's main experiment. Train the same model on each rung and see when ViT starts to beat ResNets (see [How Much Data?](vit-how-much-data.md)).
>
> De-duplication is a quiet but important step. A collection of 303 million pictures can easily hold copies of test pictures of CIFAR or Pets. A model that saw the test picture in pre-training would get an unfair head start. So near-copies of every downstream test picture are removed from the pre-training data first.

<figure class="fig"><svg viewBox="0 0 800 244" role="img" aria-label="Bars on a log scale of the number of training pictures: Imagenette 9,469 (ours), ImageNet 1.3 million, ImageNet-21k 14 million and JFT-300M 303 million."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Training pictures, log scale</text><line class="grid" x1="170.0" y1="40" x2="170.0" y2="210"/><text class="t-tick" x="170.0" y="228.0" text-anchor="middle">1k</text><line class="grid" x1="256.7" y1="40" x2="256.7" y2="210"/><text class="t-tick" x="256.7" y="228.0" text-anchor="middle">10k</text><line class="grid" x1="343.3" y1="40" x2="343.3" y2="210"/><text class="t-tick" x="343.3" y="228.0" text-anchor="middle">100k</text><line class="grid" x1="430.0" y1="40" x2="430.0" y2="210"/><text class="t-tick" x="430.0" y="228.0" text-anchor="middle">1M</text><line class="grid" x1="516.7" y1="40" x2="516.7" y2="210"/><text class="t-tick" x="516.7" y="228.0" text-anchor="middle">10M</text><line class="grid" x1="603.3" y1="40" x2="603.3" y2="210"/><text class="t-tick" x="603.3" y="228.0" text-anchor="middle">100M</text><line class="grid" x1="690.0" y1="40" x2="690.0" y2="210"/><text class="t-tick" x="690.0" y="228.0" text-anchor="middle">1B</text><text class="t-tick t-strong" x="162.0" y="68.0" text-anchor="end">Imagenette (ours)</text><g class="mark"><title>Imagenette (ours): 9,469 pictures</title><rect class="s2" x="170" y="54" width="84.6" height="20" rx="3"/></g><text class="t-tick" x="260.6" y="69.0" text-anchor="start">9,469, 10 classes</text><text class="t-tick t-strong" x="162.0" y="108.0" text-anchor="end">ImageNet</text><g class="mark"><title>ImageNet: 1,300,000 pictures</title><rect class="s1" x="170" y="94" width="269.9" height="20" rx="3"/></g><text class="t-tick" x="445.9" y="109.0" text-anchor="start">1.3M, 1k classes</text><text class="t-tick t-strong" x="162.0" y="148.0" text-anchor="end">ImageNet-21k</text><g class="mark"><title>ImageNet-21k: 14,000,000 pictures</title><rect class="s1" x="170" y="134" width="359.3" height="20" rx="3"/></g><text class="t-tick" x="535.3" y="149.0" text-anchor="start">14M, 21k classes</text><text class="t-tick t-strong" x="162.0" y="188.0" text-anchor="end">JFT-300M</text><g class="mark"><title>JFT-300M: 303,000,000 pictures</title><rect class="s1" x="170" y="174" width="475.1" height="20" rx="3"/></g><text class="t-tick" x="651.1" y="189.0" text-anchor="start">303M, 18k classes</text></svg><figcaption>The three pre-training datasets of the paper on a log scale, with our fine-tuning set for comparison. ImageNet: 1.3M pictures, 1k classes. ImageNet-21k: 14M, 21k classes. JFT-300M: 303M, 18k classes. Imagenette, which we use: 9,469 training pictures, 10 classes, 31,999 times fewer than JFT.</figcaption></figure>

> [!PAPER] · §4.1
> [![Section 4.1 continued: we transfer the models trained on these dataset to several benchmark tasks: ImageNet on the original validation labels and the cleaned-up ReaL labels (Beyer et al., 2020), CIFAR-10/100 (Krizhevsky, 2009), Oxford-IIIT Pets (Parkhi et al., 2012), and Oxford Flowers-102 (Nilsback and Zisserman, 2008). For these datasets, pre-processing follows Kolesnikov et al. (2020)](/img/papers/vit/p3-transfer-tasks.png)](/img/papers/vit/p3-transfer-tasks.png)
>
> **What it says:** the pre-trained models are transferred to ImageNet (with its original labels and "the cleaned-up ReaL labels"), "CIFAR-10/100", "Oxford-IIIT Pets" and "Oxford Flowers-102". The "pre-processing follows Kolesnikov et al. (2020)".
>
> **What it means:**
>
> These are the downstream tasks of Table 2. There is a big one (ImageNet), two with tiny 32 × 32 pictures (CIFAR) and two fine-grained ones (pet breeds and flower species). Together they test whether one pre-trained body helps on very different problems.
>
> Copying the pre-processing of BiT matters for a fair fight. BiT is the ResNet baseline, so the pictures are prepared in the same way for both families.

> [!DEFINITION] ImageNet ReaL
> "Reassessed Labels" (Beyer et al., 2020): new labels for the ImageNet validation pictures, collected again by people. Some original labels were wrong or too narrow (a picture with a dog and a ball has one label). ReaL allows several correct labels, so it rewards models that are right and were marked wrong.

> [!DEFINITION] CIFAR-10 and CIFAR-100, Pets, Flowers-102
> **CIFAR-10** and **CIFAR-100** have tiny pictures of 32×32 pixels in 10 and 100 classes. **Oxford-IIIT Pets** has 37 breeds of cats and dogs. **Oxford Flowers-102** has 102 kinds of flowers. The last two are small and need a sharp eye.

> [!PAPER] · §4.1
> [![Section 4.1 continued: we also evaluate on the 19-task VTAB classification suite (Zhai et al., 2019b). VTAB evaluates low-data transfer to diverse tasks, using 1 000 training examples per task. The tasks are divided into three groups: Natural, tasks like the above, Pets, CIFAR, etc.; Specialized, medical and satellite imagery; and Structured, tasks that require geometric understanding like localization](/img/papers/vit/p3-vtab.png)](/img/papers/vit/p3-vtab.png)
>
> **What it says:** "the 19-task VTAB classification suite" tests "low-data transfer to diverse tasks, using 1 000 training examples per task", in three groups: "Natural", "Specialized" (medical and satellite pictures) and "Structured" ("geometric understanding like localization").
>
> **What it means:**
>
> VTAB, the Visual Task Adaptation Benchmark, is the hard exam. Each task gives only 1,000 labelled pictures. Some tasks look nothing like photos: a microscope slide, a satellite tile, or a rendered scene that asks how far away an object is.
>
> The three groups matter because a model can be good at one and poor at another. Natural tasks reward knowing objects. Structured tasks reward knowing where things are and how many there are, which a classifier of photos never practised. [Figure 2 of the paper](vit-vtab-nineteen-tasks.md) breaks the score down by group.

## The CNN baselines: ResNet (BiT) and Noisy Student {§4.1}

> [!PAPER] · §4.1, Model Variants
> [![For the baseline CNNs, we use ResNet (He et al., 2016), but replace the Batch Normalization layers (Ioffe and Szegedy, 2015) with Group Normalization (Wu and He, 2018), and used standardized convolutions (Qiao et al., 2019). These modifications improve transfer (Kolesnikov et al., 2020), and we denote the modified model ResNet (BiT)](/img/papers/vit/p3-bit-baseline.png)](/img/papers/vit/p3-bit-baseline.png)
>
> **What it says:** the baseline is a ResNet in which the authors "replace the Batch Normalization layers" with "Group Normalization" and use "standardized convolutions". "These modifications improve transfer", and the result is called "ResNet (BiT)".
>
> **What it means:**
>
> A fair race needs a strong opponent. A plain ResNet is not the best CNN for transfer. So the paper uses the version that the BiT paper tuned for exactly this job: pre-train big, fine-tune small.
>
> The two changes are both about normalisation, the step that keeps numbers inside a network in a sane range. The standard version, Batch Norm, depends on the other pictures in the batch. The BiT version depends only on the picture itself. The tiny example below shows the difference.

> [!DEFINITION] Batch Norm and Group Norm
> Both subtract a mean and divide by a spread. In training, **Batch Norm** takes them for each channel, over all places in all pictures of the batch. So the output of one picture depends on the others. Later it uses stored averages. **Group Norm** takes them inside one picture, over a group of channels.

> [!DEFINITION] Weight Standardization
> Normalise the weights, not the picture. Before a filter is used, its weights are moved to mean 0 and scaled to spread 1. The paper calls this "standardized convolutions".

The common formula is $$(x - \mu)/\sigma$$: the value minus the mean $$\mu$$, divided by the spread $$\sigma$$. The methods differ only in *which* numbers go into $$\mu$$ and $$\sigma$$. Here is picture A with 4 channels of 2 pixels each. We normalise it twice, each time with another partner:

```text
== 3. Batch Norm vs Group Norm on a tiny batch (4 channels, 2 pixels per channel, 2 groups) ==
  picture A, channel 1 = [1.0, 3.0]
  Batch Norm, A batched with partner 1: A channel 1 -> [-1.260, -0.700]
  Batch Norm, A batched with partner 2: A channel 1 -> [ 0.632,  1.265]   (same picture, different output)
  Group Norm, group 1 = channels 1 and 2 of A = [1.0, 3.0, 2.0, 2.0]: mean 2.000, std 0.707
  Group Norm: A channel 1 -> [-1.414,  1.414] with any partner (it never looks at the batch); torch GroupNorm agrees: True
  Weight Standardization: filter 2 = [1.0, 2.0, 3.0, 2.0]: mean 2.00, std 0.7071 -> [-1.414,  0.000,  1.414,  0.000]
  filter 1 = [0.2, -0.1, 0.5, 0.0] -> [ 0.218, -1.091,  1.528, -0.655]   (every filter now has mean 0 and std 1 before the convolution uses it)
```

With Batch Norm, the same picture gives $$[-1.260, -0.700]$$ with one partner and $$[0.632, 1.265]$$ with another. Its output depends on a stranger.

You can check the first number. Channel 1 of picture A is $$(1, 3)$$, and the first partner has $$(9, 9)$$. The mean of the four values is 5.5 and their variance is 12.75. So 1 becomes $$(1 - 5.5)/\sqrt{12.75} = -1.260$$. The second partner has $$(-5, -3)$$, with mean −1 and variance 10, so 1 becomes $$2/\sqrt{10} = 0.632$$.

With Group Norm, channels 1 and 2 of A form a group with the values 1, 3, 2 and 2. The mean is 2. The spread is $$\sqrt{(1 + 1 + 0 + 0)/4} = 0.707$$. So channel 1 becomes $$(1 - 2)/0.707 = -1.414$$ and $$(3 - 2)/0.707 = 1.414$$, with any partner.

<figure class="fig"><svg viewBox="0 0 800 296" role="img" aria-label="Two batches of two pictures with four channels of two pixels. Batch Norm highlights channel 1 in both pictures, averaged together; Group Norm highlights channels 1 and 2 of picture A only."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Which numbers are averaged: Batch Norm against Group Norm</text><text class="t-note" x="170.0" y="56.0" text-anchor="middle">Batch Norm: channel 1 across the batch</text><text class="t-tick" x="90.0" y="80.0" text-anchor="middle">picture A</text><rect class="box-on" x="50.0" y="90.0" width="38.0" height="30.0" rx="4"/><rect class="box-on" x="90.0" y="90.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="40.0" y="110.0" text-anchor="end">c1</text><rect class="box" x="50.0" y="124.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="90.0" y="124.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="40.0" y="144.0" text-anchor="end">c2</text><rect class="box" x="50.0" y="158.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="90.0" y="158.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="40.0" y="178.0" text-anchor="end">c3</text><rect class="box" x="50.0" y="192.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="90.0" y="192.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="40.0" y="212.0" text-anchor="end">c4</text><text class="t-tick" x="250.0" y="80.0" text-anchor="middle">picture B</text><rect class="box-on" x="210.0" y="90.0" width="38.0" height="30.0" rx="4"/><rect class="box-on" x="250.0" y="90.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="200.0" y="110.0" text-anchor="end">c1</text><rect class="box" x="210.0" y="124.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="250.0" y="124.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="200.0" y="144.0" text-anchor="end">c2</text><rect class="box" x="210.0" y="158.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="250.0" y="158.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="200.0" y="178.0" text-anchor="end">c3</text><rect class="box" x="210.0" y="192.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="250.0" y="192.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="200.0" y="212.0" text-anchor="end">c4</text><text class="t-note" x="570.0" y="56.0" text-anchor="middle">Group Norm: channels 1 and 2 of one picture</text><text class="t-tick" x="490.0" y="80.0" text-anchor="middle">picture A</text><rect class="box-on" x="450.0" y="90.0" width="38.0" height="30.0" rx="4"/><rect class="box-on" x="490.0" y="90.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="440.0" y="110.0" text-anchor="end">c1</text><rect class="box-on" x="450.0" y="124.0" width="38.0" height="30.0" rx="4"/><rect class="box-on" x="490.0" y="124.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="440.0" y="144.0" text-anchor="end">c2</text><rect class="box" x="450.0" y="158.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="490.0" y="158.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="440.0" y="178.0" text-anchor="end">c3</text><rect class="box" x="450.0" y="192.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="490.0" y="192.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="440.0" y="212.0" text-anchor="end">c4</text><text class="t-tick" x="650.0" y="80.0" text-anchor="middle">picture B</text><rect class="box" x="610.0" y="90.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="650.0" y="90.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="600.0" y="110.0" text-anchor="end">c1</text><rect class="box" x="610.0" y="124.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="650.0" y="124.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="600.0" y="144.0" text-anchor="end">c2</text><rect class="box" x="610.0" y="158.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="650.0" y="158.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="600.0" y="178.0" text-anchor="end">c3</text><rect class="box" x="610.0" y="192.0" width="38.0" height="30.0" rx="4"/><rect class="box" x="650.0" y="192.0" width="38.0" height="30.0" rx="4"/><text class="t-tick" x="600.0" y="212.0" text-anchor="end">c4</text><text class="t-muted" x="20.0" y="250.0" text-anchor="start">Tiny example, picture A channel 1 = [1.0, 3.0]: with Batch Norm it becomes [-1.260, -0.700] with one partner and [0.632, 1.265] with another.</text><text class="t-muted" x="20.0" y="268.0" text-anchor="start">With Group Norm (group mean 2.0, std 0.707) it is always [-1.414, 1.414]: the batch never enters.</text></svg><figcaption>Which numbers are averaged. A batch of two pictures, each with four channels. Batch Norm (left) takes the mean of one channel across both pictures, so picture A's result depends on picture B. Group Norm (right) takes the mean of a group of channels inside one picture. The numbers are the tiny example: A's first channel becomes −1.260, −0.700 or 0.632, 1.265 with Batch Norm, and always −1.414, 1.414 with Group Norm.</figcaption></figure>

The paper on Big Transfer gives the reason:

> [!PAPER] Kolesnikov et al. (2020), Big Transfer (BiT) · §2.1
> [![The BiT paper, Section 2.1: the second component is Group Normalization (GN) and Weight Standardization (WS). Batch Normalization (BN) is used in most state-of-the-art vision models to stabilize training. However, we find that BN is detrimental to Big Transfer for two reasons. First, when training large models with small per-device batches, BN performs poorly or incurs inter-device synchronization cost. Second, due to the requirement to update running statistics, BN is detrimental for transfer. GN, when combined with WS, has been shown to improve performance on small-batch training](/img/papers/vit/p3-ext-bit-gnws.png)](/img/papers/vit/p3-ext-bit-gnws.png)
>
> **What it says:** "BN is detrimental to Big Transfer for two reasons." With "small per-device batches" it "performs poorly or incurs inter-device synchronization cost", and the "requirement to update running statistics" hurts transfer. GN with WS fixes both.
>
> **What it means:**
>
> A big model trained on many chips sees only a few pictures per chip. Batch Norm then either averages over too few pictures, or must stop and share its averages across chips, which is slow.
>
> The second reason is about fine-tuning. Batch Norm carries running averages from pre-training, and a new task with different pictures makes them wrong. Group Norm has no running averages to go stale. ViT has the same property: its LayerNorm also works inside one token at a time.

> [!DEFINITION] BiT (Big Transfer)
> A recipe from the same Google team (Kolesnikov et al., 2020). Large ResNets with Group Norm and Weight Standardization are pre-trained on ImageNet-21k (BiT-M) or JFT-300M (BiT-L), then fine-tuned with one fixed rule. BiT-L is the main opponent in Table 2. The paper names ResNets by depth and width: R152x4 is 152 layers, four times wider than usual.

The second rival is Noisy Student. At the time, it held the record on ImageNet:

> [!PAPER] Xie et al. (2020), Self-training with Noisy Student · Abstract
> [![The abstract of Noisy Student: we present Noisy Student Training, a semi-supervised learning approach that works well even when labeled data is abundant; it achieves 88.4% top-1 accuracy on ImageNet. We first train an EfficientNet model on labeled images and use it as a teacher to generate pseudo labels for 300M unlabeled images. We then train a larger EfficientNet as a student model on the combination of labeled and pseudo labeled images, and iterate. During the learning of the student, we inject noise such as dropout, stochastic depth, and data augmentation via RandAugment](/img/papers/vit/p3-ext-noisy.png)](/img/papers/vit/p3-ext-noisy.png)
>
> **What it says:** "a semi-supervised learning approach" that reaches 88.4% on ImageNet. A teacher EfficientNet "generate[s] pseudo labels for 300M unlabeled images"; a "larger EfficientNet as a student model" learns from both, with noise such as "dropout, stochastic depth" and RandAugment; the student then becomes the next teacher.
>
> **What it means:**
>
> Noisy Student starts from the same JFT collection as ViT, but ignores the labels. From it, it picks 81 million pictures that suit the ImageNet classes. A teacher model labels them itself, and a bigger student learns from those guesses while being made to work under noise. Repeat a few times, and the student passes the teacher.
>
> So the two opponents of ViT are both strong in different ways. BiT is the closer comparison: several of the same authors, the same JFT pictures and the same plan of pre-training and fine-tuning. But its training settings differ, with SGD in place of Adam, for example. [The scaling study](part-5-scaling-and-inside-vit.md) compares the designs under one recipe. Noisy Student is the record to beat on ImageNet, with a very different method.

> [!DEFINITION] Semi-supervised learning and pseudo labels
> Training with some labelled pictures and many without labels. A **pseudo label** is the guess of a trained model for such a picture. It is then used as if it were true.

> [!DEFINITION] EfficientNet
> A family of CNNs (Tan and Le, 2019) whose depth, width and picture size are scaled together by one rule. Noisy Student's largest model is EfficientNet-L2.

| | ViT | Big Transfer (BiT-L) | Noisy Student |
|---|---|---|---|
| Kind of network | Transformer | ResNet | EfficientNet |
| Pictures | JFT-300M, with labels | JFT-300M, with labels | ImageNet with labels, and JFT-300M without |
| Role in the paper | the new design | same pictures, other design | the record on ImageNet |

> [!TAKEAWAYS]
> - The paper trains on three sets: 1.3 million, 14 million and 303 million pictures. The steps are about 11 and 22 times.
> - Copies of test pictures are removed from the training sets first.
> - The tests are ImageNet, ReaL, CIFAR-10 and CIFAR-100, Pets, Flowers and the 19 tasks of VTAB.
> - In training, Batch Norm makes a picture's output depend on its neighbours in the batch. Group Norm does not.
> - BiT is the closer rival: the same pictures and the same plan, another network. Noisy Student is the record holder.

## Check yourself

<details><summary>Why must copies of test pictures be removed from the training set?</summary>

A model could have seen the exact picture with its label. Then the test measures memory, not understanding. With 303 million pictures from the web, such copies are likely.

</details>

<details><summary>Which normalisation inside ViT behaves like Group Norm in this respect?</summary>

LayerNorm. It takes the mean and the spread inside one token, so no other picture plays a part.

</details>

**Try it yourself.** Apply Weight Standardization to a filter with the weights 0, 2, 0 and 2.

<details><summary>Answer</summary>

The mean is 1. The squared distances are all 1, so the spread is 1. The result is −1, 1, −1 and 1.

</details>

Next: [how do you train on 303 million pictures](vit-pre-training-recipe.md)? Adam, warm-up and weight decay, step by step.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Big Transfer](https://arxiv.org/abs/1912.11370) · [Noisy Student](https://arxiv.org/abs/1911.04252) · [Group Norm](https://arxiv.org/abs/1803.08494) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py)


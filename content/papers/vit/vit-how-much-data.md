---
title: "How Much Data Does ViT Need?"
description: "Section 4.3: with one million pictures ViT loses to ResNets, with 300 million it wins. Two series of experiments show where the lines cross, and that the amount of data is the reason."
part: 4.4
covers: "§4.3, Figures 3 and 4, Table 5"
date: 2026-10-17
tags: [vit, vision-transformer, transformers, computer-vision, transfer-learning, benchmarks]
---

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

<figure class="fig"><svg viewBox="0 0 760 330" role="img" aria-label="Table 5 drawn as three small charts, one per fine-tuning dataset (ImageNet, CIFAR-100, Oxford-IIIT Pets). Each line is one ViT size across the three pre-training datasets. On ImageNet the smaller ViT-B/16 leads after ImageNet pre-training, and ViT-L/16 and ViT-H/14 lead after JFT-300M."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><g class="mark"><title>ViT-B (solid: /16, dashed: /32)</title><circle class="s1 ring" cx="46.0" cy="18.0" r="5"/></g><text class="t-tick" x="56.0" y="22.0" text-anchor="start">ViT-B (solid: /16, dashed: /32)</text><g class="mark"><title>ViT-L</title><circle class="s2 ring" cx="296.0" cy="18.0" r="5"/></g><text class="t-tick" x="306.0" y="22.0" text-anchor="start">ViT-L</text><g class="mark"><title>ViT-H/14</title><circle class="s3 ring" cx="546.0" cy="18.0" r="5"/></g><text class="t-tick" x="556.0" y="22.0" text-anchor="start">ViT-H/14</text><line class="grid" x1="58" y1="270.0" x2="228" y2="270.0"/><text class="t-tick" x="50.0" y="274.0" text-anchor="end">70</text><line class="grid" x1="58" y1="217.5" x2="228" y2="217.5"/><text class="t-tick" x="50.0" y="221.5" text-anchor="end">75</text><line class="grid" x1="58" y1="165.0" x2="228" y2="165.0"/><text class="t-tick" x="50.0" y="169.0" text-anchor="end">80</text><line class="grid" x1="58" y1="112.5" x2="228" y2="112.5"/><text class="t-tick" x="50.0" y="116.5" text-anchor="end">85</text><line class="grid" x1="58" y1="60.0" x2="228" y2="60.0"/><text class="t-tick" x="50.0" y="64.0" text-anchor="end">90</text><line class="axis" x1="58" y1="270" x2="228" y2="270"/><text class="t-title" x="143.0" y="48.0" text-anchor="middle">fine-tuned on ImageNet</text><text class="t-tick" x="72.0" y="288.0" text-anchor="middle">IN-1k</text><text class="t-tick" x="143.0" y="288.0" text-anchor="middle">IN-21k</text><text class="t-tick" x="214.0" y="288.0" text-anchor="middle">JFT</text><polyline class="l1" points="72.0,186.9 143.0,123.3 214.0,121.4"/><g class="mark"><title>ViT-B/16, pre-trained on ImageNet, fine-tuned on ImageNet: 77.91%</title><circle class="s1 ring" cx="72.0" cy="186.9" r="4.5"/></g><g class="mark"><title>ViT-B/16, pre-trained on ImageNet-21k, fine-tuned on ImageNet: 83.97%</title><circle class="s1 ring" cx="143.0" cy="123.3" r="4.5"/></g><g class="mark"><title>ViT-B/16, pre-trained on JFT-300M, fine-tuned on ImageNet: 84.15%</title><circle class="s1 ring" cx="214.0" cy="121.4" r="4.5"/></g><polyline class="l1" style="stroke-dasharray:5 4" points="72.0,234.5 143.0,151.6 214.0,157.3"/><g class="mark"><title>ViT-B/32, pre-trained on ImageNet, fine-tuned on ImageNet: 73.38%</title><circle class="s1 ring" cx="72.0" cy="234.5" r="4.5"/></g><g class="mark"><title>ViT-B/32, pre-trained on ImageNet-21k, fine-tuned on ImageNet: 81.28%</title><circle class="s1 ring" cx="143.0" cy="151.6" r="4.5"/></g><g class="mark"><title>ViT-B/32, pre-trained on JFT-300M, fine-tuned on ImageNet: 80.73%</title><circle class="s1 ring" cx="214.0" cy="157.3" r="4.5"/></g><polyline class="l2" points="72.0,201.4 143.0,110.9 214.0,90.2"/><g class="mark"><title>ViT-L/16, pre-trained on ImageNet, fine-tuned on ImageNet: 76.53%</title><circle class="s2 ring" cx="72.0" cy="201.4" r="4.5"/></g><g class="mark"><title>ViT-L/16, pre-trained on ImageNet-21k, fine-tuned on ImageNet: 85.15%</title><circle class="s2 ring" cx="143.0" cy="110.9" r="4.5"/></g><g class="mark"><title>ViT-L/16, pre-trained on JFT-300M, fine-tuned on ImageNet: 87.12%</title><circle class="s2 ring" cx="214.0" cy="90.2" r="4.5"/></g><polyline class="l2" style="stroke-dasharray:5 4" points="72.0,257.8 143.0,154.6 214.0,119.1"/><g class="mark"><title>ViT-L/32, pre-trained on ImageNet, fine-tuned on ImageNet: 71.16%</title><circle class="s2 ring" cx="72.0" cy="257.8" r="4.5"/></g><g class="mark"><title>ViT-L/32, pre-trained on ImageNet-21k, fine-tuned on ImageNet: 80.99%</title><circle class="s2 ring" cx="143.0" cy="154.6" r="4.5"/></g><g class="mark"><title>ViT-L/32, pre-trained on JFT-300M, fine-tuned on ImageNet: 84.37%</title><circle class="s2 ring" cx="214.0" cy="119.1" r="4.5"/></g><polyline class="l3" points="143.0,111.1 214.0,80.6"/><g class="mark"><title>ViT-H/14, pre-trained on ImageNet-21k, fine-tuned on ImageNet: 85.13%</title><circle class="s3 ring" cx="143.0" cy="111.1" r="4.5"/></g><g class="mark"><title>ViT-H/14, pre-trained on JFT-300M, fine-tuned on ImageNet: 88.04%</title><circle class="s3 ring" cx="214.0" cy="80.6" r="4.5"/></g><line class="grid" x1="294" y1="270.0" x2="464" y2="270.0"/><text class="t-tick" x="286.0" y="274.0" text-anchor="end">85</text><line class="grid" x1="294" y1="165.0" x2="464" y2="165.0"/><text class="t-tick" x="286.0" y="169.0" text-anchor="end">90</text><line class="grid" x1="294" y1="60.0" x2="464" y2="60.0"/><text class="t-tick" x="286.0" y="64.0" text-anchor="end">95</text><line class="axis" x1="294" y1="270" x2="464" y2="270"/><text class="t-title" x="379.0" y="48.0" text-anchor="middle">fine-tuned on CIFAR-100</text><text class="t-tick" x="308.0" y="288.0" text-anchor="middle">IN-1k</text><text class="t-tick" x="379.0" y="288.0" text-anchor="middle">IN-21k</text><text class="t-tick" x="450.0" y="288.0" text-anchor="middle">JFT</text><polyline class="l1" points="308.0,225.3 379.0,129.9 450.0,125.7"/><g class="mark"><title>ViT-B/16, pre-trained on ImageNet, fine-tuned on CIFAR-100: 87.13%</title><circle class="s1 ring" cx="308.0" cy="225.3" r="4.5"/></g><g class="mark"><title>ViT-B/16, pre-trained on ImageNet-21k, fine-tuned on CIFAR-100: 91.67%</title><circle class="s1 ring" cx="379.0" cy="129.9" r="4.5"/></g><g class="mark"><title>ViT-B/16, pre-trained on JFT-300M, fine-tuned on CIFAR-100: 91.87%</title><circle class="s1 ring" cx="450.0" cy="125.7" r="4.5"/></g><polyline class="l1" style="stroke-dasharray:5 4" points="308.0,242.5 379.0,123.6 450.0,154.7"/><g class="mark"><title>ViT-B/32, pre-trained on ImageNet, fine-tuned on CIFAR-100: 86.31%</title><circle class="s1 ring" cx="308.0" cy="242.5" r="4.5"/></g><g class="mark"><title>ViT-B/32, pre-trained on ImageNet-21k, fine-tuned on CIFAR-100: 91.97%</title><circle class="s1 ring" cx="379.0" cy="123.6" r="4.5"/></g><g class="mark"><title>ViT-B/32, pre-trained on JFT-300M, fine-tuned on CIFAR-100: 90.49%</title><circle class="s1 ring" cx="450.0" cy="154.7" r="4.5"/></g><polyline class="l2" points="308.0,241.7 379.0,92.8 450.0,80.2"/><g class="mark"><title>ViT-L/16, pre-trained on ImageNet, fine-tuned on CIFAR-100: 86.35%</title><circle class="s2 ring" cx="308.0" cy="241.7" r="4.5"/></g><g class="mark"><title>ViT-L/16, pre-trained on ImageNet-21k, fine-tuned on CIFAR-100: 93.44%</title><circle class="s2 ring" cx="379.0" cy="92.8" r="4.5"/></g><g class="mark"><title>ViT-L/16, pre-trained on JFT-300M, fine-tuned on CIFAR-100: 94.04%</title><circle class="s2 ring" cx="450.0" cy="80.2" r="4.5"/></g><polyline class="l2" style="stroke-dasharray:5 4" points="308.0,226.5 379.0,101.2 450.0,112.1"/><g class="mark"><title>ViT-L/32, pre-trained on ImageNet, fine-tuned on CIFAR-100: 87.07%</title><circle class="s2 ring" cx="308.0" cy="226.5" r="4.5"/></g><g class="mark"><title>ViT-L/32, pre-trained on ImageNet-21k, fine-tuned on CIFAR-100: 93.04%</title><circle class="s2 ring" cx="379.0" cy="101.2" r="4.5"/></g><g class="mark"><title>ViT-L/32, pre-trained on JFT-300M, fine-tuned on CIFAR-100: 92.52%</title><circle class="s2 ring" cx="450.0" cy="112.1" r="4.5"/></g><polyline class="l3" points="379.0,84.8 450.0,69.5"/><g class="mark"><title>ViT-H/14, pre-trained on ImageNet-21k, fine-tuned on CIFAR-100: 93.82%</title><circle class="s3 ring" cx="379.0" cy="84.8" r="4.5"/></g><g class="mark"><title>ViT-H/14, pre-trained on JFT-300M, fine-tuned on CIFAR-100: 94.55%</title><circle class="s3 ring" cx="450.0" cy="69.5" r="4.5"/></g><line class="grid" x1="530" y1="270.0" x2="700" y2="270.0"/><text class="t-tick" x="522.0" y="274.0" text-anchor="end">90</text><line class="grid" x1="530" y1="165.0" x2="700" y2="165.0"/><text class="t-tick" x="522.0" y="169.0" text-anchor="end">94</text><line class="grid" x1="530" y1="60.0" x2="700" y2="60.0"/><text class="t-tick" x="522.0" y="64.0" text-anchor="end">98</text><line class="axis" x1="530" y1="270" x2="700" y2="270"/><text class="t-title" x="615.0" y="48.0" text-anchor="middle">fine-tuned on Pets</text><text class="t-tick" x="544.0" y="288.0" text-anchor="middle">IN-1k</text><text class="t-tick" x="615.0" y="288.0" text-anchor="middle">IN-21k</text><text class="t-tick" x="686.0" y="288.0" text-anchor="middle">JFT</text><polyline class="l1" points="544.0,170.0 615.0,153.7 686.0,117.8"/><g class="mark"><title>ViT-B/16, pre-trained on ImageNet, fine-tuned on Pets: 93.81%</title><circle class="s1 ring" cx="544.0" cy="170.0" r="4.5"/></g><g class="mark"><title>ViT-B/16, pre-trained on ImageNet-21k, fine-tuned on Pets: 94.43%</title><circle class="s1 ring" cx="615.0" cy="153.7" r="4.5"/></g><g class="mark"><title>ViT-B/16, pre-trained on JFT-300M, fine-tuned on Pets: 95.8%</title><circle class="s1 ring" cx="686.0" cy="117.8" r="4.5"/></g><polyline class="l1" style="stroke-dasharray:5 4" points="544.0,216.4 615.0,190.7 686.0,180.7"/><g class="mark"><title>ViT-B/32, pre-trained on ImageNet, fine-tuned on Pets: 92.04%</title><circle class="s1 ring" cx="544.0" cy="216.4" r="4.5"/></g><g class="mark"><title>ViT-B/32, pre-trained on ImageNet-21k, fine-tuned on Pets: 93.02%</title><circle class="s1 ring" cx="615.0" cy="190.7" r="4.5"/></g><g class="mark"><title>ViT-B/32, pre-trained on JFT-300M, fine-tuned on Pets: 93.4%</title><circle class="s1 ring" cx="686.0" cy="180.7" r="4.5"/></g><polyline class="l2" points="544.0,174.4 615.0,145.8 686.0,83.4"/><g class="mark"><title>ViT-L/16, pre-trained on ImageNet, fine-tuned on Pets: 93.64%</title><circle class="s2 ring" cx="544.0" cy="174.4" r="4.5"/></g><g class="mark"><title>ViT-L/16, pre-trained on ImageNet-21k, fine-tuned on Pets: 94.73%</title><circle class="s2 ring" cx="615.0" cy="145.8" r="4.5"/></g><g class="mark"><title>ViT-L/16, pre-trained on JFT-300M, fine-tuned on Pets: 97.11%</title><circle class="s2 ring" cx="686.0" cy="83.4" r="4.5"/></g><polyline class="l2" style="stroke-dasharray:5 4" points="544.0,234.6 615.0,188.9 686.0,117.0"/><g class="mark"><title>ViT-L/32, pre-trained on ImageNet, fine-tuned on Pets: 91.35%</title><circle class="s2 ring" cx="544.0" cy="234.6" r="4.5"/></g><g class="mark"><title>ViT-L/32, pre-trained on ImageNet-21k, fine-tuned on Pets: 93.09%</title><circle class="s2 ring" cx="615.0" cy="188.9" r="4.5"/></g><g class="mark"><title>ViT-L/32, pre-trained on JFT-300M, fine-tuned on Pets: 95.83%</title><circle class="s2 ring" cx="686.0" cy="117.0" r="4.5"/></g><polyline class="l3" points="615.0,143.5 686.0,71.5"/><g class="mark"><title>ViT-H/14, pre-trained on ImageNet-21k, fine-tuned on Pets: 94.82%</title><circle class="s3 ring" cx="615.0" cy="143.5" r="4.5"/></g><g class="mark"><title>ViT-H/14, pre-trained on JFT-300M, fine-tuned on Pets: 97.56%</title><circle class="s3 ring" cx="686.0" cy="71.5" r="4.5"/></g><text class="t-tick" x="380.0" y="318.0" text-anchor="middle">pre-training dataset: ImageNet (1.3M pictures), ImageNet-21k (14M), JFT-300M (303M)</text></svg><figcaption>Table 5 as three small charts, one per fine-tuning dataset. Each line is one ViT size across the three pre-training sets; dashed lines are the /32 models. On ImageNet, ViT-B/16 leads after ImageNet pre-training (77.91), and ViT-H/14 leads after JFT-300M (88.04). On CIFAR-100, the /32 models keep up after the two smaller sets, but fall about 1.5 points behind after JFT-300M.</figcaption></figure>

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


---
title: "LeJEPA, Tested: Results, One Knob and Its Critics"
description: "LeJEPA replaces the old tricks with one extra loss. Its results, a number without a table, our small runs, and what the papers of 2026 found wrong."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 3
motif: graph
accent: "#4fd1a1"
---

We trained a small network on CIFAR-10 pictures without labels. Its only wish was that two views of the same picture get the same embedding. After 1,000 steps the loss was 0.000007, the mean of three runs. It looked like a triumph, but the features were **worse** than before the training.

Then we added one term with the weight 0.02 and changed nothing else. Nearest neighbours on the features now named 47% of the test pictures correctly, against 26% without the term. There was no slow copy, no blocked gradient and no predictor.

The term is [SIGReg](jepa-sigreg.md), and the recipe is **LeJEPA**, by Balestriero and LeCun (November 2025). This page looks at it from both sides: what it delivers, and what a year of other papers found.

> [!TIP] The whole idea in one minute
> - LeJEPA is two terms: all views of an image agree, and the whole batch forms a round Gaussian cloud. One weight λ sits between them.
> - It trains without the usual tricks and stays close to the older methods. It does not beat all of them.
> - In 2026, others found four weak points. It can miss lost dimensions in normal batches. Its push is weak near a collapse. It guards the projector and not the backbone. And even a perfect optimum can miss the task.
> - The idea of one honest loss survived. Several papers now replace SIGReg with a better term of the same kind.

## The full loss

Take one image and cut several views from it: 2 large ones and 8 small ones. One encoder and one projector turn each view into an embedding. Call the average of the large views the centre $$\mu$$.

{{SK:g3_loss|The parts of LeJEPA. Both terms work on the output of the projector.}}

$$
\mathcal{L} = (1-\lambda)\;\underbrace{\frac{1}{V d}\sum_{v=1}^{V} \lVert \mu - s_v \rVert^2}_{\text{all views agree}} \;+\; \lambda\;\underbrace{\frac{1}{V}\sum_{v=1}^{V} \text{SIGReg}(S_v)}_{\text{the batch is round}}
$$

$$s_v$$ is the embedding of view $$v$$ with its $$d$$ numbers, and $$V$$ is the number of views. The first term is averaged over all images. (The printed formula in the paper has no $$d$$, but its code takes this mean, and so does ours.)

$$S_v$$ is the whole batch of embeddings for view $$v$$. The weight $$\lambda$$ lies between 0 and 1, and the authors recommend 0.05.

Put numbers in. An image has the large views (1, 0) and (0, 1) and one small view (0, 0). The centre is (0.5, 0.5), and each view has the squared distance 0.5. Divided by $$d = 2$$, the first term is 0.25. A fair Gaussian batch has a SIGReg of about 1.06. The loss is 0.95 × 0.25 + 0.05 × 1.06 = 0.29.

Now let the encoder send everything to zero, with 256 images in the batch. The first term becomes 0, which is perfect. But SIGReg rises to about 0.41 × 256 = 105. The loss is 0.05 × 105 = 5.2, eighteen times worse. The collapse no longer pays.

There is no separate predictor here. The paper calls the first term a prediction, since each view must predict the centre. In the language of this section, it is closer to [balancing](jepa-push-apart-or-balance.md) two views than to the masks of [I-JEPA](jepa-i-jepa.md).

## One knob

Older recipes have many settings: how slow the teacher is, how its speed changes, how the output is sharpened. LeJEPA has λ. The paper varies it on ImageNet-100 with a ResNet-50 and 8 views:

| λ | 0.001 | 0.01 | 0.05 | 0.1 | 0.2 | 0.5 |
|---|---|---|---|---|---|---|
| Top-1, % | 76.7 | 83.6 | 84.3 | 83.7 | 82.2 | 77.7 |

Between 0.01 and 0.1, a factor of ten, the result moves by less than one point. But "one knob" is a claim about the loss only. The number of views, the batch size and the projector are choices too.

In most earlier methods the loss says little about the quality. The authors trained many LeJEPA models with different settings and ranked them by the loss. The ranking by accuracy was nearly the same. For a ViT-B/8 on ImageNet, their Figure 11 shows a rank correlation of 0.88, and 0.93 after a correction for $$\lambda$$. So the loss can help to choose between models without labels.

## The results, and a number without a table

The abstract has the headline: 79% on ImageNet with a ViT-H/14, with a frozen backbone and a linear probe.

> [!PAPER] Balestriero and LeCun (2025), LeJEPA · Abstract · page 1
> [![The abstract of LeJEPA with the sentence about 79 percent with a ViT-H/14](/img/jepa/papers/g3-abstract.png)](/img/jepa/papers/g3-abstract.png)
>
> **What it says:** with ImageNet-1k for training and a linear probe on the frozen backbone, LeJEPA "reaches 79% with a ViT-H/14".
>
> **What it means:** this would put it next to I-JEPA with the same size of network, which has 79.3%. But we searched all 50 pages of version 3, and no table or figure shows this run. The only ViT-H rows belong to I-JEPA.
>
> Section 6.4 gives two other numbers in its text: 77.1% for a ViT-L and 78.5% for a ConvNeXtV2-Huge. Both come from an online probe, which is trained next to the model. We quote these two. The 79% may well be true, but the paper does not document it.

How does it compare on other data? Table 2 of the paper averages over eight data sets. The probe gets one label per class or all of them:

| Method | Epochs | 1 label per class | All labels |
|---|---|---|---|
| LeJEPA, ViT-L | 100 | 29.6 | 79.5 |
| LeJEPA, ConvNeXtV2-H | 100 | 31.6 | 77.6 |
| I-JEPA, ViT-H | 300 | 30.2 | 78.5 |
| I-JEPA with STOP, ViT-H | 300 | 32.1 | 80.7 |

The text says that LeJEPA models "consistently outperform I-JEPA". The table is more modest. Against the plain I-JEPA, each LeJEPA model wins one column and loses the other, by 0.6 to 1.4 points. Against the improved one, both lose both. Still, LeJEPA needed a third of the epochs, and its ViT-L has half the parameters of the ViT-H.

The strongest result is on strange data. On Galaxy10, with 11,000 pictures of galaxies, a ResNet-34 trained from zero with LeJEPA got 78.2% with a frozen backbone. The small DINOv2 and DINOv3 models got 67.6% and 71.4%. If your data looks like nothing on the internet, a small model of your own is a real option.

## Our small run

Our network has six convolution layers and 256 numbers at the end, plus a projector to 64 numbers. We trained it for 1,000 steps of 256 pictures and asked a k-NN probe with 10,000 labels.

{{FIG:g3_train|Our runs on CIFAR-10. Each dot is one seed, and the bar is the mean. The dashed line is the network before training.}}

| Weight λ of SIGReg | k-NN, % | Three seeds | Spread | Rank, projector (of 64) | Rank, backbone (of 256) |
|---|---|---|---|---|---|
| 0 | 26.3 | 25.8 to 26.8 | 0.004 | 61 | 9 |
| 0.002 | 48.3 | 47.7 to 49.1 | 0.847 | 17 | 103 |
| 0.02 | 47.4 | 46.7 to 47.8 | 1.020 | 40 | 116 |
| 0.2 | 41.1 | 40.9 to 41.3 | 1.028 | 48 | 126 |
| 0.8 | 36.8 | 36.4 to 37.4 | 1.025 | 47 | 126 |
| 0, then 0.02 | 36.2 | 35.2 to 37.5 | 0.988 | 27 | 58 |

Without SIGReg the network collapses and falls below its own untrained state, which has 29%. A small weight is enough: 0.002 and 0.02 give nearly the same result.

The surprise is another one. A fuller projector did **not** mean better features. With λ = 0.8 its effective rank is 47 of 64, and the accuracy is only 37%. Nearest neighbours on tiny raw pixels reach 38.8%. With λ = 0.002 the rank is just 17, and the features are the best of all. A larger λ also leaves less weight for the agreement.

So we read the round cloud as a fence against the collapse. It is not the goal. This is one tiny network, and its best λ says nothing about a large model.

Look again at the first row. Without SIGReg, the embedding had an effective rank of 61 out of 64, and a spread of 0.004. The rank does not see the scale. So a collapsed cloud can look healthy in one number and dead in the other. Log both.

## What others found in 2026

### 1. Lost dimensions in normal batches

Suppose 16 of 64 directions are dead, and the other 48 share the whole variance equally. From one random side, this cloud looks almost right. Its shadow is only a little too wide or too narrow. The width of the shadow now depends on the direction. Across random directions, the variance of the shadow's variance is

$$
\text{tilt} = \frac{2(d-r)}{r(d+2)} = \frac{2 \times 16}{48 \times 66} = 0.0101
$$

with $$d = 64$$ directions, of which $$r = 48$$ are used. But a batch of $$N$$ points has its own noise. Even for a perfect cloud, the measured variance of a shadow scatters, and the variance of this scatter is about $$2/N$$. For $$N = 256$$ that is 0.0078, almost the same size. For $$N = 1024$$ it is 0.0020, and the tilt stands out. More slices help only a little, since they all look at the same small batch.

We tested this with plain samples. How often does SIGReg find the batch suspicious, if it also suspects 5% of the good ones?

{{FIG:g3_lost|Our sampling test with 256 slices, 300 batches for each dot. Losing 4 of 64 directions stays hidden until the batch is large.}}

With half of the directions lost, the test nearly always sees it. With 16 lost, it catches 89 of 100 batches of 256 points. With 4 lost, it catches only 11, and four times as many slices raise this to 21.

Training makes this harder. A network does not sample, it **searches** for a batch that pleases the test. Das and Chaudhari (November 2026) let gradient descent do that inside 48 of 64 directions. With 256 points, SIGReg accepted every one of these batches.

> [!PAPER] Das and Chaudhari (2026), LeJEPA Features Are Not Isotropic · Figure 2 · page 3
> [![Figure 2: SIGReg accepts batches that use 48 or 32 of 64 dimensions, and an angular penalty rejects them](/img/jepa/papers/g3-lostrank.png)](/img/jepa/papers/g3-lostrank.png)
>
> **What it says:** "SIGReg cannot sufficiently distinguish between" fair samples and batches that were pushed into fewer directions. Grey is the fair sample, pink uses 48 of 64 directions, yellow uses 32.
>
> **What it means:** in picture (a), pink lies left of grey, so the broken batch gets the better score. Picture (d) shows the cure: with 1,024 points the line crosses the limit, and the batch is rejected. The three markers for the number of slices lie on top of each other. In (b), a test that looks at the angles between pairs of points has no such problem.

### 2. A weak push when it is needed most

If all points sit close together around zero, SIGReg is high, but it is also nearly flat. We measured the gradient for 256 points in one dimension with the spread $$s$$:

| Spread s | 0.001 | 0.01 | 0.1 | 0.5 |
|---|---|---|---|---|
| Push of SIGReg | 0.05 | 0.49 | 4.7 | 10.2 |
| Push of (1 − s)² | 0.125 | 0.124 | 0.113 | 0.063 |

Below a spread of 0.1, SIGReg pushes ten times less whenever the spread is ten times smaller. The simple variance term does the opposite: the closer the collapse, the harder it pushes.

Wu, Balestriero and Levine made this point in June 2026 and built **VISReg** from it. It uses separate terms for the scale, the shape and the centre. A blocked gradient returns with it.

"Weak" does not mean "never". In the last row of our table, the network trained without SIGReg for 500 steps and had collapsed. Then we switched the term on.

The spread came back from 0.006 to almost 1. The features recovered only in part: 36% against 47%. Fewer steps with SIGReg, and a falling learning rate, could explain a part of the gap.

### 3. A healthy projector on a poor backbone

SIGReg looks at the output of the projector. We throw the projector away and use the backbone. Can the first fill all its directions while the second does not?

Yes, and it takes one line. Let the backbone give the pair $$(u, 0)$$, where $$u$$ is −1, 0 or 1 with equal chance. Its second direction is dead. Let the projector return $$(u, |u|)$$. These two numbers have the variances 2/3 and 2/9 and no correlation at all. So the projector fills both directions, while the backbone knows a single number.

Three points are no Gaussian, of course. The example is about rank only.

{{SCENE:jp_g3_fold|A projector folds one number into three directions. At the last fold the covariance is the identity, and all 90 points still lie on one curve.}}

This example comes from the λ-JEPA paper (Demirel and others, September 2026). They also measure it in trained networks. Their answer is a new term on the backbone **and** on the projector, which punishes every direction that is nearly flat. With a ViT-B/16 and 100 epochs on ImageNet they report 74.2%, against 69.7% for LeJEPA and 77.0% for iBOT. SIGReg itself on the backbone did not help in their test on ImageNet-100: 58.9% after 60.4%.

The authors of LeJEPA know this gap. Balestriero wrote in April 2026 that "empirical enforcement of the theory does not hold at the backbone level for typical models".

### 4. A perfect optimum that misses the task

The last point is less about SIGReg than about agreement. Imagine pictures with a wall and an object. From one picture to the next, the wall stays the same in 95 of 100 cases, and the object in 80 of 100. Your embedding has room for one number.

{{SK:g3_wall|The loss keeps what is easiest to predict. It does not know that you care about the object.}}

Write both as independent signs, $$A$$ for the wall and $$B$$ for the object, each +1 or −1 with equal chance. Mix them with a small $$m$$ between 0 and 0.4: $$s = \sqrt{1-m^2}\,A + m\,B$$. Every mix has variance 1. The wall keeps a correlation of 0.9 and the object one of 0.6. With two views, the agreement term of LeJEPA is a quarter of the average $$(s - s')^2$$:

$$
\text{agree}(m) = \frac{1 - 0.9\,(1-m^2) - 0.6\,m^2}{2} = 0.05 + 0.15\,m^2
$$

The minimum is at $$m = 0$$: only the wall. There, guessing the next object is a coin flip. With $$m = 0.1$$ the term is 0.0515, barely higher. Now a probe can read the object from $$s$$ and name the **next** object with 80% accuracy.

Would SIGReg save the object? With only two walls, yes: two lumps are no bell curve, and it asks for a mix. With very many walls, spread like a bell curve, it has nothing to add. Then the full loss also prefers the wall alone, by our calculation with 0.1005 against 0.1019 for $$m = 0.1$$.

In December 2026 Tianhao Chen turned this into a theorem, in a preprint with a machine-checked proof. For a constructed world with 100 classes, the input allows 99% accuracy. Yet **every** best solution of two-view LeJEPA gives 1%.

The embedding there has a single number, and the world was built to be nasty. The theorem is about the output that the loss sees, not about a backbone behind a projector. But room is not the problem: our mix holds both in one number, and the loss still prefers to drop the object. It keeps what is predictable, and you must check that your task is part of it.

## The other side of the scale

- On CIFAR-10, the EB-JEPA library (2026) tuned both terms. SIGReg reached 91.0% and VICReg 90.1%, and SIGReg was less sensitive to its settings.
- In the PEIRA paper (NeurIPS 2026) SIGReg won on CIFAR-10 with 92.3% against 90.9% for VICReg. On ImageNet with a ResNet-50 it lost, with 66.3% against 68.8%. Its projector was narrower there.
- In December 2026, a user repeated the small Imagenette example of the repository. The machine was taken away at epoch 600 of 800. The best score until then was 90.3%, and the last one 89.5%. The authors give 90.7% for the full run.
- LeWorldModel trains a [world model from pixels](jepa-leworldmodel.md) with SIGReg.

Most critics kept the plan and changed one part:

| Method | What it changes | ImageNet, 100 epochs |
|---|---|---|
| LeJEPA, ViT-L/14 | the original | 75.6 |
| VISReg, ViT-L/14 | separate terms for scale, shape and centre | 75.6 |
| PolarReg, ViT-L/14 | looks at lengths and angles, no slices | 77.2 |

All three rows are linear probes on frozen features and come from the PolarReg paper, by the critics Das and Chaudhari. PolarReg also gives up a part of the Gaussian on purpose: length and direction may depend on each other. In their ImageNet-100 test this raised the accuracy from 80.0% to 81.0%. The older methods with a slow teacher are still ahead when they train longer: iBOT has 79.8% with the smaller ViT-B/16 after 400 epochs.

So what did LeJEPA change? Clear terms against the collapse existed before: VICReg is one, and C-JEPA added it to I-JEPA in 2024. LeJEPA named a full target, the round Gaussian. It gave a reason for the target and a cheap test, and then it dropped the other tricks. The critics could be this precise **because** the claim was precise.

## Summary

- LeJEPA is one agreement term plus λ times SIGReg. The suggested λ is 0.05, and values from 0.01 to 0.1 gave nearly the same result.
- The ImageNet results with details are 77.1% and 78.5%, from online probes. The 79% of the abstract appears in no table of version 3.
- In our small run, SIGReg raised the k-NN accuracy from 26% to 47%. Without it the network fell below its untrained state.
- In a batch of 256, SIGReg can miss lost directions, above all if training has learned to hide them. The sampling noise 2/N is nearly as large as the sign that it looks for.
- Its push fades near a collapse, it guards the projector and not the backbone, and no anti-collapse term knows your task.

Next we go back to 2023, to the model that made JEPA famous with pictures: [I-JEPA](jepa-i-jepa.md).

## References

- Randall Balestriero and Yann LeCun (2025). [LeJEPA](https://arxiv.org/abs/2511.08544). Version 3. Sections 5 and 6, tables 1, 2, 3 and 7.
- Richeek Das and Pratik Chaudhari (2026). [LeJEPA Features Are Not Isotropic, and Should Not Be](https://arxiv.org/abs/2611.31216). Preprint, November 2026.
- Haiyu Wu, Randall Balestriero and Morgan Levine (2026). [VISReg](https://arxiv.org/abs/2606.02572). June 2026.
- Berker Demirel and others (2026). [λ-JEPA: Spectral Anti-Collapse Regularization](https://arxiv.org/abs/2609.35288). Preprint, September 2026.
- Shentong Mo and Shengbang Tong (2024). [Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning](https://arxiv.org/abs/2410.19560) (C-JEPA).
- Tianhao Chen (2026). [Why JEPA and LeJEPA Can Fail at Every Global Optimum](https://arxiv.org/abs/2612.26987). Preprint, December 2026.
- Basile Terver and others (2026). [EB-JEPA](https://arxiv.org/abs/2602.03604), and [PEIRA](https://arxiv.org/abs/2605.17671), NeurIPS 2026.
- LeJEPA repository: [issue 43](https://github.com/galilai-group/lejepa/issues/43) on the theory, [issue 53](https://github.com/galilai-group/lejepa/issues/53) with the repeated run.

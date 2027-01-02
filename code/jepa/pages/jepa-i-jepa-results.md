---
title: "I-JEPA Results: What It Learned, and Who Does Better"
description: "What I-JEPA reaches on ImageNet and other tests, what its training costs, which design choices matter most, and where MAE, DINO and newer models win."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 4
motif: grid
accent: "#4fd1a1"
---

A network looks at 1.28 million photos, 300 times each. Nobody tells it what is in any of them. Then you freeze it, put one thin layer on top, and train only that layer to name the objects. There are 1,000 names to choose from. It is right **79.3%** of the time.

That is I-JEPA with its ViT-H/14, in the words of its authors. The number is good, and it is also easy to misread. With another exam, its lead over the older MAE shrinks to almost nothing. This page reads the tables slowly.

> [!TIP] The whole idea in one minute
> I-JEPA gives embeddings from which a simple layer can read the class of an object. It needs no pairs of edited photos, and much less training than MAE. Its success hangs on the shape of the holes and on the kind of target. MAE still counts objects better, and it is slightly ahead after full fine-tuning. iBOT and DINOv2 compare edited views of a photo. They give stronger embeddings for most tasks.

## Two exams for a frozen encoder

Training without labels ends with an encoder, not with an answer. To see what its embeddings are worth, the encoder is frozen and then given an exam. Photo $$n$$ goes in, and the mean of its patch embeddings, $$\bar s$$, comes out. From there, two exams are common.

{{SK:g4_exam|The same frozen encoder, two exams. The linear probe learns one layer. The k-NN probe learns nothing at all. We use 20 neighbours on the next page.}}

> [!DEFINITION] Linear probe
> One layer of weights, trained with labels on top of a frozen encoder. Its accuracy says how easily a property can be read from the embeddings with straight cuts.

The layer has a row of weights $$w_c$$ and a bias $$b_c$$ for each class $$c$$. Every class gets a score, and a softmax turns the scores into chances:

$$
P(c \mid \bar s) = \frac{\exp(w_c^\top \bar s + b_c)}{\sum_{c'} \exp(w_{c'}^\top \bar s + b_{c'})}
$$

**By hand.** Let $$\bar s = (1, 2)$$. The row for "cat" is $$(2, 0.5)$$, the row for "dog" is $$(0, 1)$$, and both biases are 0. The scores are $$2 + 1 = 3$$ and $$0 + 2 = 2$$. The chance of "cat" is $$e^3 / (e^3 + e^2) = 0.73$$.

For ViT-H and 1,000 classes, this layer has $$1280 \times 1000 + 1000$$ weights, about 1.3 million. The 79.3% comes from a richer one: it reads the last four blocks of the encoder side by side, so it has 5.1 million. Both can only use what the encoder has already sorted out.

> [!DEFINITION] k-NN probe
> Nothing is trained. The embedding of a new photo is compared with those of all training photos, and the $$k$$ nearest ones vote with their labels.

Nearer neighbours get a louder voice. With the cosine similarity $$q_i$$ of neighbour $$i$$ and a small temperature $$\tau$$:

$$
\text{votes}(c) = \sum_{i \in \text{nearest } k} e^{q_i / \tau} \; \mathbb{1}[\,y_i = c\,]
$$

The last factor is 1 if neighbour $$i$$ has the label $$c$$, and 0 if not.

**By hand.** Take $$k = 3$$ and $$\tau = 0.07$$. A cat has the similarity 0.9, and two dogs have 0.8 and 0.7. Count the cat's vote as 1. The dogs then have $$e^{-0.1/0.07} = 0.24$$ and $$e^{-0.2/0.07} = 0.06$$. So the cat wins, 1 against 0.30, although the dogs are two.

The two exams ask different things. The probe asks if the classes can be separated. The neighbours ask if they already lie in separate groups. Embeddings can pass the first and fail the second.

## The main table

> [!PAPER] Assran et al. (2023), I-JEPA · §5 · page 5
> [![Table 1 of the paper: linear probe accuracy on ImageNet for methods without and with view augmentations](/img/jepa/papers/g4-table1.png)](/img/jepa/papers/g4-table1.png)
>
> **What it says:** accuracy of a linear probe on ImageNet. Among methods without edited views, I-JEPA has the best score. Its largest model "matches the performance of view-invariance approaches".
>
> **What it means:** read the table in two halves. In the upper half, compare equal networks. ViT-B/16 has 72.9 against 68.0 for MAE, ViT-L/16 has 77.5 against 76.0, and ViT-H/14 has 79.3 against 77.2. I-JEPA trained for 300 or 600 epochs, and MAE for 1600. One rival is ahead at equal size: CAE has 78.1 with ViT-L/16.
>
> In the lower half are methods that see pairs of edited photos. Here the last I-JEPA line needs care. Its 81.1 comes from a ViT-H on photos of 448 pixels. iBOT has 81.0 with the smaller ViT-L at 224. It is a tie between unequal networks.

The appendix says that the better of the two probes is reported, last layer or last four. Another group later [measured the last layer alone](https://arxiv.org/abs/2308.00566). It got 70.9, 76.1 and 78.2 for the three sizes, one to two points less.

**With few labels.** Now use only 1% of the labels, 12 or 13 photos for each class. I-JEPA reaches 73.3% with ViT-H/14, against 71.5% for MAE with the same network. With ViT-L/16 it has 69.4%, and data2vec has 73.3% at that size, after 1600 epochs. The 448-pixel model reaches 77.3%, the best of that table. Each method was allowed fine-tuning or a linear probe, whichever worked better for it.

**On other photos.** Linear probes on three other data sets tell a clear story:

| Method, network | CIFAR-100 | Places205 | iNat18 |
|---|---|---|---|
| MAE, ViT-H/14 | 77.3 | 55.0 | 32.9 |
| I-JEPA, ViT-H/14 | 87.5 | 58.4 | 47.6 |
| DINO, ViT-B/8 | 84.9 | 57.9 | 55.9 |
| iBOT, ViT-L/16 | **88.3** | **60.4** | **57.3** |

I-JEPA is far ahead of MAE. iBOT wins all three, with a smaller network. The gap is largest on iNat18, where the classes are species of animals and plants. Fine differences of kind are where edited views still help.

**On distance and counting.** Clevr is a set of drawn scenes with simple solids. On "how far is the nearest object", I-JEPA and MAE both have 72.4, against 53.4 for DINO and 62.8 for iBOT. Our reading: edited views teach a network to ignore position and size, because crops change both. On "how many objects", MAE leads with 90.5. I-JEPA has 86.7, level with DINO at 86.6 and iBOT at 85.7.

## What it costs

The paper's other claim is speed. The direction is clear, but the size is not.

The authors say that ViT-H/14 needs "under 72 hours" on 16 A100 GPUs, so fewer than 1,200 GPU hours. That is the 224-pixel model, **not** the one with 81.1%. They call it "over 10× more efficient" than the same network trained with MAE.

Now check it with their own step counts. I-JEPA trains for 300 epochs and MAE for 1600. Each step of I-JEPA is about 7% *slower*, because of the second encoder:

$$
\frac{1600}{300} \times \frac{1}{1.07} \approx 5
$$

That is a factor of 5, not 10. The two cost plots of the paper disagree in the same way. We measured the positions of the dots, so these values are read from a plot:

| GPU hours | Figure 1 | Figure 5 |
|---|---|---|
| I-JEPA, ViT-H/14, 300 epochs | about 1,200 | about 2,500 |
| MAE, ViT-H/14, 1600 epochs | about 12,300 | about 12,300 |
| iBOT, ViT-S/16, 800 epochs | about 3,100 | about 3,100 |

The first plot gives a factor of 10, the second a factor of 5. The paper does not explain the difference. So "about 5 times cheaper than MAE" is what you can safely repeat. The comparison with iBOT, "over 2.5×", also rests on the first plot. It sets I-JEPA's **huge** network against iBOT's **small** one.

Why fewer steps? The authors' view is that a target without useless detail is a better teacher. That fits the results, but the paper does not isolate the cause.

## The experiments that teach most

The main table says that I-JEPA works. The ablations say why, and they are more useful if you want to build one. All scores below use 1% of the labels.

### Change the hole

> [!PAPER] Assran et al. (2023), I-JEPA · §9 · page 8
> [![Table 6 of the paper: multi-block masking scores 54.2, rasterized 15.5, block 20.2, random 17.6](/img/jepa/papers/g4-mask-table.png)](/img/jepa/papers/g4-mask-table.png)
>
> **What it says:** a ViT-B/16 was trained four times for 300 epochs with four kinds of mask. The score of a linear probe with "only 1% of the available labels" is 54.2 for multi-block. For the other three it is between 15.5 and 20.2.
>
> **What it means:** the network, the photos and the loss are the same in all four rows. Only the mask is different: its shape, the number of targets, and how much stays visible. The score falls to a third. "JEPA works because it predicts embeddings" is therefore half of the story. The other half is what you ask for.
>
> Random holes are the rule in MAE, and there they work well. Here, nearly every hidden patch has a visible neighbour, and its embedding can be guessed from nearby. That is our reading, and it cannot explain the two other rows, where the hole is large. The authors' rule covers all: ask for several large targets, and spread the context over the photo.

{{SCENE:jp_g4_holes|The four rules of Table 6. Tall blue tiles are what the context encoder sees. The green tower is the score that the paper reports for this rule.}}

Even inside multi-block the setting is narrow:

| What changes | Scores |
|---|---|
| Number of targets: 1, 2, 3, 4 | 9.0, 22.0, 48.5, **54.2** |
| Smallest target area: 0.075, 0.1, 0.125, 0.15 | 19.2, 39.2, 42.4, **54.2** |
| Larger targets: 0.2 to 0.25, 0.2 to 0.3 | 38.9, 33.6 |
| Smallest context block: 0.40, 0.65, 0.75, 0.85 | 31.2, 47.1, 49.3, **54.2** |

Move the smallest area from 0.15 to 0.125, and 12 points are gone. [A later paper](https://arxiv.org/abs/2502.08769) names exactly this step as a sign that the method is sensitive. If you bring I-JEPA to another kind of image, expect to search for the mask again.

### Change the target

- **Embeddings or pixels?** With ViT-L/16, predicting embeddings gives 66.9 after 500 epochs. Predicting pixels gives 40.7, even after 800. That is a wide gap in favour of [predicting the meaning](jepa-why-not-pixels.md). But the paper does not say that the mask was tuned again for pixels. [V-JEPA](jepa-v-jepa.md) has a cleaner test on video, with equal steps: 73.7 against 68.6 on one data set, and almost no gap on another.
- **Cut at the output or at the input?** With ViT-H/16 it is 67.3 for the output and 56.1 for the input. [The page before](jepa-i-jepa.md) explains why.

### Change the predictor

A deeper predictor helps: 12 blocks give 66.9, and 6 blocks give 64.0 (ViT-L/16, 500 epochs). A wider one does not. With 384 numbers the score is 70.7, and with the full 1,024 it is 68.4. This last pair was measured with fine-tuning, so do not compare it with the others.

Our reading: a narrow predictor must get its facts from the encoder. So the useful work happens in the part that you keep.

## What the predictor knows

A guess in embedding space cannot be looked at. So the authors trained a separate painter, a diffusion model, to turn a guess back into pixels. They freeze I-JEPA, take the predictor's guess for one hole, average it, and paint it several times with new noise.

{{SK:g4_common|How to read such pictures. Only what stays the same was in the guess.}}

> [!PAPER] Assran et al. (2023), I-JEPA · §8 · page 8
> [![Figure 6 of the paper: eight photos with a hidden block, and for each one four paintings of what the predictor expects there](/img/jepa/papers/g4-predictor.png)](/img/jepa/papers/g4-predictor.png)
>
> **What it says:** the predictor is "correctly capturing positional uncertainty". It gives object parts in the right pose, such as the back of the bird and the top of the car. Exact details and the background are not in it.
>
> **What it means:** look at the first row on the left. All four paintings continue the bird's back at the right angle, and its feathers differ each time. The pose was in the guess. The feathers came from the painter.
>
> This is the hand over the photo of the dog. The model says "the front legs", and leaves the hairs open. Keep one caution: these are chosen examples, and the painter has learned what photos look like. It can make a vague guess look sharp.

## Where others do better

Put I-JEPA and MAE side by side on everything we have, and the picture is mixed:

{{FIG:g4_gap|I-JEPA minus MAE, in points, with both scores in brackets. Rows without a star: the I-JEPA paper, ViT-H for both (fine-tuning at 448 pixels, distance and counting on Clevr). Rows with a star: measured by the CAPI authors with their own probes, I-JEPA ViT-H/14 against MAE ViT-L/16.}}

The two ImageNet probes deserve a second look. With a linear probe, I-JEPA leads by 2.1 points. With an **attentive probe**, which may choose the patches that it looks at, the lead is 0.1, and MAE even has the smaller network. Another group measured that.

So part of MAE's weakness was never in its patches. It was in squeezing the photo into one vector: for MAE, an extra token that its loss never trains directly. [The V-JEPA page](jepa-v-jepa.md) defines this probe.

On patches it is the other way round. To name every region of a photo in ADE20K, a linear layer on I-JEPA's patches scores 25.7, and on MAE's 27.4. The same group measured two newer models under the same rules. CAPI also predicts embeddings, but sorts them into clusters. It has 82.9 and 34.4 on the two exams.

DINOv2 has 87.4 and 39.0 with the large ViT-g/14. Its ViT-L/14, trained to copy a larger one, still has 86.5 and 38.3, and that is a smaller network than I-JEPA's. DINOv2 learned from 142 million chosen images and with edited views.

So as a tool for photos today, I-JEPA is not the first choice. Its code is archived, and its licence forbids commercial use. Its value is the idea, which went on [to video](jepa-v-jepa.md).

## Other image JEPAs, in short

- **IWM** (2024) also edits the photo, with colours and blur, and tells the predictor which edit to undo. Now the predictor itself is useful. On a frozen ViT-B/16, its predictor of 18 blocks is fine-tuned to 83.3. What it had learned before is worth 1.8 points over random weights, against 0.9 for I-JEPA's. But with 12 blocks, it learned the edits in only 1 of 5 runs.
- **C-JEPA** (2024) says that the slow copy is not enough against [collapse](jepa-collapse.md), and adds the terms of [VICReg](jepa-vicreg.md). ViT-B/16 goes from 72.9 to 73.7. That is a small gain for a strong claim.
- **MC-JEPA** (2023) trains one encoder on motion between video frames and on content together. Objects in Pascal VOC are outlined better: 67.1, against 60.1 with VICReg alone. But VICRegL, without motion, has 66.8. MC-JEPA hides nothing and has no slow copy, so only the wide idea of a JEPA is shared.
- **seq-JEPA** (2025) looks at an image as a row of glances, and predicts the next one from the movement of the eye. Single glances keep the pose, and the summary forgets it. The tests are small, and on STL-10 the older SimCLR is still ahead, 85.2 to 83.4.

## Summary

- A frozen I-JEPA ViT-H/14 with a linear probe reaches 79.3% on ImageNet. Training was about 5 times cheaper than MAE's; the paper's factor of 10 fits only one of its two plots.
- A linear probe trains one layer. A k-NN probe trains nothing and lets the nearest photos vote.
- At equal size I-JEPA beats MAE with a linear probe. With an attentive probe, the lead is almost gone.
- The shape of the hole decides: 54.2 for four blocks, and 15.5 to 20.2 for three other rules.
- Predicting embeddings gives 66.9, predicting pixels 40.7, with the same kind of network.
- The predictor keeps the part and its pose, and drops texture and background.
- iBOT and DINOv2 give stronger embeddings for most image tasks. MAE counts better, and leads by 0.7 points after full fine-tuning.

Next: enough tables. [Train a small one yourself](jepa-train-your-own.md), and watch it fail first.

## References

- Assran et al. (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243). Tables 1 to 4, 6 to 12, 14 and 15.
- He et al. (2021). [Masked Autoencoders Are Scalable Vision Learners](https://arxiv.org/abs/2111.06377).
- Darcet et al. (2025). [Cluster and Predict Latent Patches for Improved Masked Image Modeling](https://arxiv.org/abs/2502.08769). The attentive probe and ADE20K scores.
- Bar et al. (2023). [Stochastic positional embeddings improve masked image modeling](https://arxiv.org/abs/2308.00566). Scores of the last layer.
- Garrido et al. (2024). [Learning and Leveraging World Models in Visual Representation Learning](https://arxiv.org/abs/2403.00504).
- Mo and Tong (2024). [Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning](https://arxiv.org/abs/2410.19560).
- Bardes, Ponce and LeCun (2023). [MC-JEPA](https://arxiv.org/abs/2307.12698).
- Ghaemi, Muller and Bakhtiari (2025). [seq-JEPA](https://arxiv.org/abs/2505.03176).

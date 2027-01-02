---
title: "I-JEPA Results: What It Learned, and Who Does Better"
description: "What I-JEPA reaches on ImageNet and other tests, what its training costs, which design choices matter most, and where MAE, DINO and newer models win."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
motif: grid
accent: "#4fd1a1"
series_part: 15
---

A network looks at 1.28 million photos, 300 times each. Nobody tells it what is in any of them. Then you freeze it, put one thin layer on top, and train only that layer to name the objects. There are 1,000 names to choose from. It is right **79.3%** of the time.

That is I-JEPA with its ViT-H/14, in the words of its authors. The number is good, and it is also easy to misread. With another exam, its lead over the older MAE shrinks to almost nothing. This page reads the tables slowly.

> [!TIP] The whole idea in one minute
> I-JEPA gives embeddings from which a simple layer can read the class of an object. It needs no pairs of edited photos, and much less training than MAE. Its success hangs on the shape of the holes and on the kind of target. MAE still counts objects better, and it is slightly ahead after full fine-tuning. iBOT and DINOv2 compare edited views of a photo. They give stronger embeddings for most tasks.

## Two exams for a frozen encoder

Training without labels ends with an encoder, not with an answer. To see what its embeddings are worth, the encoder is frozen and then given an exam. Photo $$n$$ goes in, and the mean of its patch embeddings, $$\bar s$$, comes out. From there, two exams are common.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Two exams for a frozen encoder. Linear probe: one layer of weights is trained on the embeddings. k-NN probe: nothing is trained, the nearest training pictures vote."><path class="sk-f0" d="M26 150L112 150Q124 150 124 162L124 214Q124 226 112 226L26 226Q14 226 14 214L14 162Q14 150 26 150Z"/><path class="sk-l0" d="M23.8 148.6 C45.1 150.8, 60.5 150.5, 110.3 148.6 M25.4 149.8 C55 150.8, 86.8 150.8, 111.9 149.2 M112 150 C119.1 148.6, 123.7 153.7, 124.5 163.7 M112.7 150.6 C122.4 149.5, 124.5 153.7, 124.7 164.2 M124 163.9 C124.7 179.9, 125.3 194.3, 123.6 216 M123.3 162.1 C122.9 176.4, 124.1 189.2, 124.4 214.9 M124 214 C122.6 221.7, 119.1 225.9, 110.7 228.2 M125.3 214.6 C122.9 220.7, 117.5 227, 109.7 223.7 M112.2 225.5 C81.6 227.4, 47.7 225.7, 28.2 227.3 M111 227 C91.6 225.6, 70 226, 27 225.8 M26 226 C19.6 227.8, 16 221.5, 12.3 212.6 M27.5 224.3 C18.5 228.1, 13 223.1, 16.3 215.2 M13.6 215.7 C16.1 195, 15.7 181.4, 14.4 163.3 M13.5 212.9 C13.2 194, 13.7 175.8, 14.3 162.6 M14 162 C14.7 155.7, 18.5 148.4, 27.3 148 M14.8 163.6 C15.5 153.3, 18.8 150.8, 27.6 151.7 M26 150 C26 150, 26 150, 26 150 M26 150 C26 150, 26 150, 26 150"/><text class="sk-t" x="69" y="194.8" font-size="20" text-anchor="middle">a photo</text><path class="sk-l0 sk-thick" d="M130.9 189.9 C135.4 187, 143.7 187.9, 159.6 189.3 M129.8 187 C141.7 187.3, 151.9 188.9, 160.4 186.9"/><path class="sk-l0" d="M159.9 188.3 C158.2 188.7, 155.2 190.8, 149.2 194.5 M160.1 188.1 C155.6 190.4, 151.6 193.3, 149.2 195"/><path class="sk-l0" d="M159.4 187.9 C157.3 187.2, 155.7 185.5, 148.1 182 M160.2 187.9 C157.4 186.2, 155.2 184.9, 148.5 181.5"/><path class="sk-f1" d="M178 140L294 140Q306 140 306 152L306 224Q306 236 294 236L178 236Q166 236 166 224L166 152Q166 140 178 140Z"/><path class="sk-l1" d="M179.6 138.5 C201.7 140.5, 226.4 140.7, 293.2 140.3 M179 141 C206.2 139.9, 233.5 139.6, 293.6 140.3 M294 140 C303.1 141, 306.8 144.1, 308 154 M295.7 139.7 C300 141.3, 304.6 142.7, 308.5 151.1 M307.2 151.8 C305.9 169.4, 305 186.3, 307.9 225.9 M307 152.8 C306.7 172.2, 306.5 192.6, 305.3 223.2 M306 224 C303.9 234, 303.7 235.8, 293.2 236.9 M306.7 225 C304.3 232.1, 303.1 238.4, 295.4 236 M292.4 234.6 C261.7 239.2, 235.1 238.4, 180.2 234.8 M294.9 237 C249 237, 205.4 236.1, 177.3 236.3 M178 236 C169.4 234.5, 167.9 233.7, 164 224.9 M179.7 234.6 C172.2 234.9, 163.7 232.3, 163.8 225.8 M165.9 226 C165.1 196.5, 165.1 169.9, 168 150.9 M166.2 223.2 C165.8 209.6, 166 193.6, 166.8 151.7 M166 152 C164 143.5, 170.2 141.2, 177.5 141.2 M164.1 150.8 C166.9 143.6, 169.1 141.3, 178.3 137.7 M178 140 C178 140, 178 140, 178 140 M178 140 C178 140, 178 140, 178 140"/><text class="sk-t sk-b" x="236" y="182" font-size="20" text-anchor="middle">encoder</text><text class="sk-t" x="236" y="207.6" font-size="20" text-anchor="middle">frozen</text><path class="sk-l1 sk-thick" d="M312.3 169.7 C318.8 155.5, 328 144.1, 352.5 102.6 M311.1 168.2 C322.3 152.3, 332.3 135, 352 104"/><path class="sk-l1" d="M351.7 104.2 C351.8 106.3, 352.1 109.8, 352.4 117.4 M351.8 103.8 C351.7 107.8, 351.4 110.9, 352 116.9"/><path class="sk-l1" d="M351.2 103.8 C350.2 104.5, 346.6 107, 340 109.7 M352 104.3 C348.2 105.8, 345.1 107.6, 340.8 109.7"/><path class="sk-l1 sk-thick" d="M312.9 206.3 C318.7 222.9, 327.2 232, 352.1 274.1 M312.3 208 C325.9 228.5, 337.3 248.4, 351.2 271.2"/><path class="sk-l1" d="M351.9 272.6 C350 271.1, 347.8 269, 340.9 266.2 M352.2 271.7 C348.1 270, 344.3 268.3, 340.3 265.7"/><path class="sk-l1" d="M351.4 272.2 C351.4 269.3, 351.3 266.2, 351.2 258.5 M352.4 272.2 C351.7 267.2, 351.6 262.6, 351.8 259.3"/><path class="sk-f2" d="M370 46L574 46Q586 46 586 58L586 138Q586 150 574 150L370 150Q358 150 358 138L358 58Q358 46 370 46Z"/><path class="sk-l2" d="M371.4 45.4 C411.1 43.4, 451.6 43.3, 573.7 47 M369.3 45.8 C449.3 43.8, 527.4 43.5, 574.5 46.5 M574 46 C580 47.8, 584.4 52, 586.3 59.5 M574.2 44.1 C579.9 44.3, 587.7 50.9, 586.6 56.8 M584.9 57.5 C585.5 85.6, 585.2 111.3, 585.3 139.8 M585.2 57.8 C585.4 85.3, 584.3 114.3, 586.8 137 M586 138 C584.7 145.4, 580.5 151.9, 574 150.9 M585.8 137.5 C585.7 147.3, 583.2 150.9, 575.6 150.2 M574.6 150.3 C529.1 151.6, 484.2 153.3, 371.9 148.1 M574.9 150.8 C529.1 151.7, 483.5 151.2, 369.3 149.1 M370 150 C360.7 148.1, 359.7 145, 356.5 139.7 M371 149.1 C362.2 148.5, 357.2 144.9, 355.6 138.5 M359.7 139.5 C356 113.4, 355.5 88.5, 358.2 56 M358.7 137.2 C356.9 108.6, 357.5 76.2, 358 57.1 M358 58 C358.9 49, 360.6 47.8, 368.6 47.4 M359.1 56.2 C357.9 51.5, 364.4 45.6, 369.3 47.9 M370 46 C370 46, 370 46, 370 46 M370 46 C370 46, 370 46, 370 46"/><text class="sk-t sk-b" x="472" y="79.2" font-size="20" text-anchor="middle">linear probe</text><text class="sk-t" x="472" y="104.8" font-size="20" text-anchor="middle">train one layer</text><text class="sk-t" x="472" y="130.4" font-size="20" text-anchor="middle">with labels</text><path class="sk-f3" d="M370 222L574 222Q586 222 586 234L586 314Q586 326 574 326L370 326Q358 326 358 314L358 234Q358 222 370 222Z"/><path class="sk-l3" d="M370.3 220.3 C412.7 220.5, 453 221.5, 574.9 221.5 M369.7 221 C412.3 221, 453.6 222.1, 575 222.3 M574 222 C582.7 223.3, 584.6 227, 586.7 232.3 M573.3 219.8 C581.3 222, 586 228, 587 232 M585.2 234.1 C588 254.7, 588.4 276.4, 588.1 315.8 M586.2 234 C584.9 257.4, 586.2 282.5, 585.4 314.2 M586 314 C586.7 319.8, 580.1 325.7, 574.2 324.4 M585.6 315.7 C588.1 319.9, 580.3 325.9, 572.7 325.5 M573.3 327.1 C523.6 324.7, 471.3 325.6, 371.9 324.5 M574.4 326.8 C522.2 328.6, 468.9 327.4, 370.4 325.2 M370 326 C361.3 326.6, 359.7 323.8, 359.7 315.2 M372.2 325.1 C362.6 323.7, 358.1 320.7, 357 312.1 M358.7 312.3 C360.1 290.6, 360.9 272.4, 358.6 232.5 M357.3 313.9 C357.7 290, 357.1 268.6, 357.6 234 M358 234 C359.3 225.6, 361.6 220.1, 370.4 220.9 M359.6 235.9 C357.8 226.3, 362.7 224.3, 367.7 221.7 M370 222 C370 222, 370 222, 370 222 M370 222 C370 222, 370 222, 370 222"/><text class="sk-t sk-b" x="472" y="255.2" font-size="20" text-anchor="middle">k-NN probe</text><text class="sk-t" x="472" y="280.8" font-size="20" text-anchor="middle">train nothing, ask</text><text class="sk-t" x="472" y="306.4" font-size="20" text-anchor="middle">the 20 nearest</text><text class="sk-t sk-b" x="472" y="184" font-size="20" text-anchor="middle">two exams</text><text class="sk-t sk-c1 sk-b" x="160" y="360" font-size="20" text-anchor="middle">the encoder never changes</text></svg><figcaption>The same frozen encoder, two exams. The linear probe learns one layer. The k-NN probe learns nothing at all. We use 20 neighbours on the next page.</figcaption></figure>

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

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g4_holes"></div><figcaption>The four rules of Table 6. Tall blue tiles are what the context encoder sees. The green tower is the score that the paper reports for this rule.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="How to read the paintings. One prediction goes to a painter several times, each time with new noise. Three paintings of the back of a bird come out. What is the same in all of them, the pose, was in the prediction. What changes, the colour and the background, was not."><path class="sk-f2" d="M26 130L122 130Q134 130 134 142L134 202Q134 214 122 214L26 214Q14 214 14 202L14 142Q14 130 26 130Z"/><path class="sk-l2" d="M23.8 128.6 C47.1 130.9, 64.5 130.6, 120.3 128.6 M25.4 129.8 C58.5 130.9, 93.8 130.9, 121.9 129.2 M122 130 C129.1 128.6, 133.7 133.7, 134.5 143.7 M122.7 130.6 C132.4 129.5, 134.5 133.7, 134.7 144.2 M134 143.9 C134.7 162.4, 135.3 179.2, 133.6 204 M133.3 142.1 C132.8 158.6, 134.1 173.5, 134.4 202.9 M134 202 C132.6 209.7, 129.1 213.9, 120.7 216.2 M135.3 202.6 C132.9 208.7, 127.5 215, 119.7 211.7 M122.2 213.5 C88 215.5, 50.4 213.8, 28.2 215.3 M121 215 C99.2 213.6, 75.1 214, 27 213.8 M26 214 C19.6 215.8, 16 209.5, 12.3 200.6 M27.5 212.3 C18.5 216.1, 13 211.1, 16.3 203.2 M13.6 203.7 C16.1 180.3, 15.7 164.1, 14.4 143.3 M13.5 200.9 C13.1 179, 13.6 157.9, 14.3 142.6 M14 142 C14.7 135.7, 18.5 128.4, 27.3 128 M14.8 143.6 C15.5 133.3, 18.8 130.8, 27.6 131.7 M26 130 C26 130, 26 130, 26 130 M26 130 C26 130, 26 130, 26 130"/><text class="sk-t sk-b" x="74" y="166" font-size="20" text-anchor="middle">one guess</text><text class="sk-t" x="74" y="191.6" font-size="20" text-anchor="middle">for a hole</text><path class="sk-l2 sk-thick" d="M140.9 173.9 C145.4 171, 153.7 171.9, 169.6 173.3 M139.8 171 C151.7 171.3, 161.9 172.9, 170.4 170.9"/><path class="sk-l2" d="M169.9 172.3 C168.2 172.7, 165.2 174.8, 159.2 178.5 M170.1 172.1 C165.6 174.4, 161.6 177.3, 159.2 179"/><path class="sk-l2" d="M169.4 171.9 C167.3 171.2, 165.7 169.5, 158.1 166 M170.2 171.9 C167.4 170.2, 165.2 168.9, 158.5 165.5"/><path class="sk-f0" d="M188 130L276 130Q288 130 288 142L288 202Q288 214 276 214L188 214Q176 214 176 202L176 142Q176 130 188 130Z"/><path class="sk-l0" d="M189.6 128.5 C206.1 130.6, 225.2 130.8, 275.2 130.3 M189 131 C209.6 130.2, 230.4 129.9, 275.6 130.3 M276 130 C285.1 131, 288.8 134.1, 290 144 M277.7 129.7 C282 131.3, 286.6 132.7, 290.5 141.1 M289.2 141.8 C288 156.7, 287.1 170.9, 289.9 203.9 M289 142.8 C288.6 158.9, 288.4 175.9, 287.3 201.2 M288 202 C285.9 212, 285.7 213.8, 275.2 214.9 M288.7 203 C286.3 210.1, 285.1 216.4, 277.4 214 M274.4 212.6 C251 216.8, 231.7 216, 190.2 212.8 M276.9 215 C241.6 215, 208.7 214.1, 187.3 214.3 M188 214 C179.4 212.5, 177.9 211.7, 174 202.9 M189.7 212.6 C182.2 212.9, 173.7 210.3, 173.8 203.8 M175.9 204 C175.1 179.1, 175.1 157, 178 140.9 M176.2 201.2 C175.7 190.1, 175.8 176.6, 176.8 141.7 M176 142 C174 133.5, 180.2 131.2, 187.5 131.2 M174.1 140.8 C176.9 133.6, 179.1 131.3, 188.3 127.7 M188 130 C188 130, 188 130, 188 130 M188 130 C188 130, 188 130, 188 130"/><text class="sk-t sk-b" x="232" y="166" font-size="20" text-anchor="middle">painter</text><text class="sk-t" x="232" y="191.6" font-size="20" text-anchor="middle">new noise</text><path class="sk-l0" d="M294.3 173.7 C303.8 149.9, 315.4 128.9, 346.5 58.6 M293.1 172.2 C307.2 144, 320.3 114.4, 346 60"/><path class="sk-l0" d="M345.7 60.2 C346.1 62.2, 346.8 65.8, 348 73.4 M345.8 59.8 C346.2 63.8, 346.3 66.9, 347.6 72.8"/><path class="sk-l0" d="M345.2 59.8 C344.4 60.8, 340.9 63.6, 334.8 67.1 M346 60.3 C342.4 62.3, 339.6 64.4, 335.6 67.1"/><path class="sk-f0" d="M364 14L468 14Q480 14 480 26L480 94Q480 106 468 106L364 106Q352 106 352 94L352 26Q352 14 364 14Z"/><path class="sk-l0" d="M364.9 12.3 C383.9 16.9, 405.2 13.2, 468.1 16.1 M364.3 14 C398 13.6, 429.8 13, 467.2 13.2 M468 14 C474.7 13, 481.9 18.5, 479.2 24 M466.3 12.7 C474.7 12.1, 481.8 15.8, 479.2 27.1 M478 28.2 C480.9 49.8, 478.4 71.7, 479.8 95.8 M480.6 25.3 C480.9 45.4, 481.4 64.7, 480.5 93.7 M480 94 C481.5 101.9, 475.9 105.7, 467.7 105.7 M480.2 95.4 C477.6 103.5, 475.7 104.6, 468.1 108.2 M469 108.1 C430.3 103.4, 394.2 103.5, 366.1 106.8 M468.7 106.9 C434.8 106.3, 401.5 106.2, 363.9 106.8 M364 106 C357.5 105.5, 353.8 101.6, 354.1 92.9 M366 104.9 C354.9 106.8, 353.4 101.5, 350.4 96.5 M352.3 92 C352.6 80, 352.9 62.4, 351.1 26.9 M352.8 93.5 C352.9 76.9, 352.7 59.3, 351.1 26.9 M352 26 C351.6 19.7, 355.9 13.7, 366.1 14 M351.8 26.3 C352.4 18, 358.5 15.8, 363 12.7 M364 14 C364 14, 364 14, 364 14 M364 14 C364 14, 364 14, 364 14"/><path class="sk-l1 sk-thick" d="M366.2 87.9 C370.8 82.6, 382 64.6, 392.7 56.4 C403.3 48.2, 418.2 42.1, 430.3 38.5 C442.4 34.8, 459.2 35.3, 465.2 34.6 M365.2 87 C369.8 81.5, 381.5 63.3, 392.3 55 C403 46.6, 417.7 40.6, 429.8 36.9 C442 33.3, 459.1 33.3, 465 32.9"/><path class="sk-l1 sk-thick" d="M365.5 87.3 C372 87.9, 391.8 93.3, 404.2 91.3 C416.6 89.3, 429.7 85, 439.9 75.3 C450.1 65.6, 461.1 40.1, 465.3 33.3 M366.9 89 C373.4 89.7, 391.5 94.4, 403.5 92.2 C415.6 90, 429 85.7, 439.3 75.9 C449.5 66.2, 460.6 40.6, 465.2 33.8"/><path class="sk-l0" d="M295.6 171.3 C304.7 170, 314.7 169.5, 345.7 171.2 M293.3 171.7 C315 170.3, 334.6 169.3, 346.6 170.6"/><path class="sk-l0" d="M346.1 169.3 C344.6 170.7, 342.2 172.5, 335.5 176.9 M345.9 169.6 C343.9 171.3, 341.4 173.2, 335.5 177.2"/><path class="sk-l0" d="M345.7 170.5 C343.5 169.2, 341 167.2, 333.9 164.5 M346 170.1 C343.3 168.3, 341.1 167.1, 334.4 163.8"/><path class="sk-f0" d="M364 124L468 124Q480 124 480 136L480 204Q480 216 468 216L364 216Q352 216 352 204L352 136Q352 124 364 124Z"/><path class="sk-l0" d="M361.8 124.3 C386.2 124.1, 405.9 123.3, 467.3 124.3 M364.4 123.5 C389 124.3, 415.5 124.3, 467.8 123.8 M468 124 C477.7 124.3, 479.2 127, 481.5 136.7 M470 125.8 C478.2 122.4, 481.5 127, 482 137.5 M479.9 137.3 C480.6 159.3, 478 180.9, 478.9 205.7 M480 136.4 C480.1 149.2, 479.5 163.9, 478.9 204.4 M480 204 C480.3 211, 477.6 215.6, 468.4 218.2 M479.4 205.9 C481.7 213.1, 473.6 214.1, 466.1 214.1 M468.5 214.5 C436 217.9, 406.3 217.1, 366.1 215.4 M467.2 216.8 C433.1 214.7, 401.1 213.7, 364.7 215.4 M364 216 C356.4 217.1, 353.6 210.5, 351.4 204.2 M364.1 215.3 C357.5 217.2, 354 210.3, 353.8 202.5 M350.7 204.7 C353.8 176.3, 352.6 151.5, 353.3 135.5 M352.7 202.9 C351 182.8, 352.5 162.6, 352.9 135.5 M352 136 C354.1 128.7, 357.6 123.5, 363.5 122.3 M350 136.4 C351.5 125.9, 358.4 121.5, 363.6 124.1 M364 124 C364 124, 364 124, 364 124 M364 124 C364 124, 364 124, 364 124"/><path class="sk-l4 sk-thick" d="M365.5 198.4 C369.9 192.9, 380.9 173.8, 391.6 165.5 C402.4 157.2, 417.4 152.3, 429.8 148.8 C442.2 145.2, 460 145.1, 466 144.3 M366.9 197.8 C371.3 192.3, 380.3 174.9, 390.7 166.5 C401.1 158.1, 416.5 150.9, 429.1 147.4 C441.7 143.8, 459.9 145.8, 466.1 145.2"/><path class="sk-l4 sk-thick" d="M366.6 197.9 C373 198.4, 391 204.3, 403.2 202.3 C415.3 200.3, 428.9 195.2, 439.4 185.6 C449.9 176, 461.6 151.8, 466.1 144.8 M365.8 197 C372.5 197.7, 392.2 202.6, 404.8 200.8 C417.4 199.1, 431.1 196, 441.4 186.4 C451.6 176.8, 462.3 150.3, 466.3 143.3"/><path class="sk-l0" d="M292.4 173.2 C301.3 195.8, 314.1 215.8, 344.8 279.4 M293.4 171.3 C309.1 206.8, 324.8 240.9, 345 279"/><path class="sk-l0" d="M346.6 280 C343.9 278.9, 342.5 277.4, 335.2 273.6 M345.9 280.2 C342.7 277.8, 338.8 275.3, 334.9 273.2"/><path class="sk-l0" d="M346.1 279.6 C347 277.5, 346.3 275.2, 347.7 267.1 M346.1 280 C346.7 275.5, 346.6 270.5, 347.2 267.3"/><path class="sk-f0" d="M364 234L468 234Q480 234 480 246L480 314Q480 326 468 326L364 326Q352 326 352 314L352 246Q352 234 364 234Z"/><path class="sk-l0" d="M363.1 231.8 C384.1 234.1, 406.6 236.1, 466.4 232.5 M364.5 233.1 C403 234.4, 442.7 235.1, 468.4 234.4 M468 234 C476.3 235.6, 480.8 239.8, 479.4 245 M469.3 234.4 C476.7 232.7, 481.3 238.1, 479.6 248 M481.7 246.4 C482 268.8, 479.3 285.6, 477.9 315.6 M479.3 245.2 C479.3 268.7, 479.8 290.2, 479.6 313 M480 314 C479.2 320.1, 474.9 325.5, 469.2 326.3 M478.6 312.1 C480.8 322.7, 476.5 323.5, 469.1 325 M468 325.4 C441.7 327.9, 418.4 326.3, 366.1 323.9 M467.9 326.7 C433.7 325.8, 398.6 326.1, 363.4 326.2 M364 326 C355.2 324.3, 353.5 323.9, 353.1 315.5 M362.2 325.7 C355 327.5, 349.5 324.1, 352.2 313.5 M353.4 313 C350.7 290.6, 352.2 263.4, 351.2 244.1 M352.6 314.5 C351.4 288.7, 352.3 263.8, 352.6 246.4 M352 246 C352.2 237.6, 355 233.4, 365.2 234.9 M352.6 246.6 C350.6 238.9, 358.4 232.2, 364.2 235.6 M364 234 C364 234, 364 234, 364 234 M364 234 C364 234, 364 234, 364 234"/><path class="sk-l2 sk-thick" d="M366.6 307.1 C371.2 301.9, 382 284.8, 392.5 276.5 C402.9 268.2, 417 261, 429.3 257.2 C441.7 253.5, 460.5 254.3, 466.7 253.9 M365.8 308.6 C370.4 303.1, 381.1 283.6, 392 275.1 C402.9 266.6, 418.7 261.2, 431.2 257.8 C443.8 254.4, 461.6 255.5, 467.3 254.7"/><path class="sk-l2 sk-thick" d="M365.9 308.4 C372.4 309, 391.5 313.5, 404 311.4 C416.5 309.3, 430.3 305.4, 440.8 295.9 C451.3 286.4, 462.7 261.6, 466.8 254.5 M364.7 307.8 C371.1 308.5, 390.6 314.1, 403.2 312.3 C415.9 310.5, 430.4 306.8, 440.6 296.8 C450.9 286.9, 460.2 260, 464.7 252.7"/><text class="sk-t" x="490" y="160" font-size="20" text-anchor="start">same</text><text class="sk-t sk-b" x="490" y="186" font-size="20" text-anchor="start">curve</text><text class="sk-t sk-c3 sk-b" x="300" y="360" font-size="20" text-anchor="middle">same in all: it was in the guess</text><text class="sk-t sk-cbad sk-b" x="300" y="388" font-size="20" text-anchor="middle">different each time: the painter made it up</text></svg><figcaption>How to read such pictures. Only what stays the same was in the guess.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 580 366" role="img" aria-label="I-JEPA minus MAE in points on nine exams. I-JEPA leads by 14.7 on fine species and 10.2 on CIFAR-100, they tie on distance and with an attentive probe, and MAE leads by 3.8 on counting."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="14.0" y="59.0" text-anchor="start">species, iNat18</text><path class="s3" d="M262,44H384.41999999999996Q388.41999999999996,44 388.41999999999996,48V60Q388.41999999999996,64 384.41999999999996,64H262Z"/><text class="t-note" x="396.4" y="59.0" text-anchor="start">+14.7 (47.6, 32.9)</text><text class="t-note" x="14.0" y="93.0" text-anchor="start">CIFAR-100</text><path class="s3" d="M262,78H345.71999999999997Q349.71999999999997,78 349.71999999999997,82V94Q349.71999999999997,98 345.71999999999997,98H262Z"/><text class="t-note" x="357.7" y="93.0" text-anchor="start">+10.2 (87.5, 77.3)</text><text class="t-note" x="14.0" y="127.0" text-anchor="start">places, Places205</text><path class="s3" d="M262,112H287.24Q291.24,112 291.24,116V128Q291.24,132 287.24,132H262Z"/><text class="t-note" x="299.2" y="127.0" text-anchor="start">+3.4 (58.4, 55.0)</text><text class="t-note" x="14.0" y="161.0" text-anchor="start">ImageNet, linear</text><path class="s3" d="M262,146H276.06Q280.06,146 280.06,150V162Q280.06,166 276.06,166H262Z"/><text class="t-note" x="288.1" y="161.0" text-anchor="start">+2.1 (79.3, 77.2)</text><text class="t-note" x="14.0" y="195.0" text-anchor="start">ImageNet, attentive*</text><path class="s3" d="M262,180H262.0Q262.86,180 262.86,180.86V199.14Q262.86,200 262.0,200H262Z"/><text class="t-note" x="270.9" y="195.0" text-anchor="start">+0.1 (79.5, 79.4)</text><text class="t-note" x="14.0" y="229.0" text-anchor="start">distance, Clevr</text><text class="t-note" x="270.0" y="229.0" text-anchor="start">0.0 (72.4, 72.4)</text><text class="t-note" x="14.0" y="263.0" text-anchor="start">ImageNet, fine-tuned</text><path class="s1" transform="translate(524,0) scale(-1,1)" d="M262,248H264.02Q268.02,248 268.02,252V264Q268.02,268 264.02,268H262Z"/><text class="t-note" x="272.0" y="263.0" text-anchor="start">−0.7 (87.1, 87.8)</text><text class="t-note" x="14.0" y="297.0" text-anchor="start">segments, ADE20K*</text><path class="s1" transform="translate(524,0) scale(-1,1)" d="M262,282H272.62Q276.62,282 276.62,286V298Q276.62,302 272.62,302H262Z"/><text class="t-note" x="272.0" y="297.0" text-anchor="start">−1.7 (25.7, 27.4)</text><text class="t-note" x="14.0" y="331.0" text-anchor="start">counting, Clevr</text><path class="s1" transform="translate(524,0) scale(-1,1)" d="M262,316H290.68Q294.68,316 294.68,320V332Q294.68,336 290.68,336H262Z"/><text class="t-note" x="272.0" y="331.0" text-anchor="start">−3.8 (86.7, 90.5)</text><line class="axis" x1="262" y1="36" x2="262" y2="350"/><text class="t-title" x="270.0" y="24.0" text-anchor="start">I-JEPA better</text><text class="t-title" x="254.0" y="24.0" text-anchor="end">MAE better</text></svg><figcaption>I-JEPA minus MAE, in points, with both scores in brackets. Rows without a star: the I-JEPA paper, ViT-H for both (fine-tuning at 448 pixels, distance and counting on Clevr). Rows with a star: measured by the CAPI authors with their own probes, I-JEPA ViT-H/14 against MAE ViT-L/16.</figcaption></figure>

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

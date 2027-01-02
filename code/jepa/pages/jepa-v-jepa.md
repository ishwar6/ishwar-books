---
title: "V-JEPA: Learning from Video by Filling Tubes"
description: "How V-JEPA learns from video without labels: why a hole must run through all frames, why the loss became L1, and what a frozen encoder can do."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 5
motif: blocks
accent: "#4fd1a1"
---

Cover a cup in one frame of a film. What is under your hand? You do not need to think about it. Look at the frame before: the cup is there, in the same place.

That is the problem with video as a teacher. A film repeats itself, so a hole in one frame is often answered by another frame. Hide **90%** of a clip piece by piece, at random. Then more than half of the hidden pieces, **52%**, can still be seen at the same place in another frame. We counted it below.

A network that is trained like this can win by copying, without understanding. In February 2024 a group at Meta, with Yann LeCun, published a model that closes this way out. It is called **V-JEPA**, and the V stands for video.

> [!TIP] The whole idea in one minute
> V-JEPA hides wide blocks of a clip, and each hole goes through **all** frames like a tunnel. An encoder reads the small rest, and a predictor guesses the *embeddings* of the hidden part, as a slow copy of the encoder gives them. The error is the sum of absolute differences, L1. After training on 2 million videos without labels, the encoder is frozen and tested. On tests of motion it beat every frozen model in the authors' tables. On single pictures it stayed behind image models.

## From a clip to 1,568 tokens

V-JEPA is [I-JEPA](jepa-i-jepa.md) with time added. So the first question is how to cut a film.

> [!DEFINITION] Tubelet
> A small brick of video: a patch of the picture, taken over a few frames. In V-JEPA it is 2 frames long and 16 by 16 pixels wide. One tubelet becomes one token.

A training clip has 16 frames. They are not neighbours: the loader takes every fourth frame, so the clip covers about two seconds of a normal film. Each frame has 224 by 224 pixels. Count the bricks:

$$
\frac{16}{2} \times \frac{224}{16} \times \frac{224}{16} = 8 \times 14 \times 14 = 1568
$$

These are 8 time steps with 196 places each. Every token also gets a fixed code for its time, row and column. An image of this size had only 196 tokens, so a clip costs much more to read. This is one more reason to hide most of it.

## Why the hole must be a tube

Take one place on the picture, say row 7, column 3. It exists in 8 time steps. Now hide every token by its own throw of the dice, with a chance of 90%.

Our place is hidden in step 4. Is it visible in at least one of the other 7 steps? The chance that all 7 are hidden too is $$0.9^7$$. So the chance of a leak is:

$$
1 - 0.9^{7} = 1 - 0.478 = 0.522
$$

More than half. And if the camera stands still and nothing moves there, the visible token shows almost the same thing.

{{SK:g5_leak|Above, each frame has its own holes, and frame 1 shows the cup that is hidden in frame 2. Below, the hole stays at one place in all frames.}}

Now hide the same *places* in all 8 steps. The hole becomes a tube through the clip. No other frame shows the place, so the share of leaks is exactly 0. We checked both with 2,000 random clips of 8 × 14 × 14 tokens, each with exactly 75% or 90% hidden:

```text
hide 75%:  one by one 86.8%   (formula 1 - 0.75^7 = 86.7%)   tubes 0.0%
hide 90%:  one by one 52.3%   (formula 1 - 0.9^7 = 52.2%)   tubes 0.0%
```

Hiding more helps, but it does not close the door. The tube does. The idea is older than V-JEPA: VideoMAE used tubes in 2022, for a model that paints pixels.

A way to copy is a risk and not yet a damage. Another pixel model of 2022 did slightly *better* with single holes at 90% than with tubes, 84.4% against 83.5% on Kinetics-400. So the shape of the hole must be tested for each method.

{{SCENE:jp_g5_tubes|A clip as eight sheets of tokens. Follow one hidden place through time, first with single holes and then with tubes. The last two buttons show the masks of V-JEPA, and what is left of them when the batch is cut.}}

### A tube is not enough

A moving camera shifts the cup by a few pixels. Then the copy sits beside the tube and not behind it. In thin tubes, one patch wide, a hidden place is on average only 1.8 patches from a visible one. So the hole must also be **wide**. With the large blocks of V-JEPA the distance is 4.5.

> [!PAPER] Bardes et al. (2024), V-JEPA · §3.2 · page 4
> [![A passage of the paper: masking a large block that covers the full temporal dimension limits information leakage; short-range masks are 8 blocks of 15 percent, long-range masks 2 blocks of 70 percent](/img/jepa/papers/g5-vjepa-masks.png)](/img/jepa/papers/g5-vjepa-masks.png)
>
> **What it says:** a block that "covers the full temporal dimension" limits leakage, because videos repeat themselves in space and time. Short-range masks join 8 blocks of 15% of the frame. Long-range masks join 2 blocks of 70%.
>
> **What it means:** two different lessons come from one clip. The eight small blocks leave islands of context between them. To fill a hole, look around its edge. The two large blocks leave only a rim. To fill that hole, you must know what usually happens in such a scene.
>
> Every clip is trained with both. The slow copy reads the full clip only once, and its answer serves both lessons.

The size of a block works as in [I-JEPA](jepa-i-jepa.md). For a short-range block with height to width 0.75, the area is $$196 \times 0.15 = 29$$ patches. That gives 5 rows and 6 columns. And through all 8 time steps it gives a tunnel of $$5 \times 6 \times 8 = 240$$ tokens.

The authors tested the shape of the hole with a ViT-L. For this test they trained on less data and showed the frozen encoder one clip of each film. So compare these scores with each other, and not with the final ones:

| What is hidden | Kinetics-400 | Something-Something v2 |
|---|---|---|
| thin random tubes, 90% | 51.5 | 46.4 |
| wide blocks, and everything after frame 6 | 61.3 | 49.8 |
| wide blocks, and everything after frame 12 | 71.9 | 63.6 |
| only wide blocks, through all frames | **72.9** | **67.4** |

Kinetics-400 asks which of 400 actions a clip shows. Something-Something v2, or SSv2, asks what a hand does: "pushing something from left to right". The object does not matter there, so a single frame helps little. Against wide blocks, thin tubes lose 21 points on both tests. Hiding the end of the clip as well did not help.

### What the encoder really sees

The paper gives an average of about 90% hidden. We wrote the sampler again from the rules of the released code, and we counted over 24,000 clips. As in I-JEPA, all clips of a batch are cut to the shortest list, here with 224 pixels and 24 clips in a batch.

| Our count | short-range | long-range |
|---|---|---|
| visible before the cut | 37% | 19% |
| visible after the cut | 23% | 6% |
| time steps in which something is visible | 5.7 of 8 | 3.6 of 8 |
| targets later than everything visible | 16% | 50% |

The list starts with the first frame, so the cut always removes the *end* of the clip. In the long-range lesson, half of the targets lie later than everything that the encoder sees. So V-JEPA does not only fill holes. It is also asked for the future. The settings matter: for the model with 384 pixels and 10 clips in a batch, we get 9% visible and 38% later. We found no remark about this in the paper, and it is a count of masks, not a training run.

## The loss: from squares to absolute values

> [!PAPER] Bardes et al. (2024), V-JEPA · Figure 3 · page 4
> [![The architecture of V-JEPA: masked tokens are removed, the x-encoder reads the rest, mask tokens are added, the predictor guesses, and an L1 loss compares with the output of the y-encoder behind a stop-gradient](/img/jepa/papers/g5-vjepa-architecture.png)](/img/jepa/papers/g5-vjepa-architecture.png)
>
> **What it says:** the input is made "by dropping tokens from the video clip". The outputs of the predictor are "regressed to the prediction targets using an L1 loss".
>
> **What it means:** follow the lengths below the drawing. $$L$$ tokens go in, $$N$$ visible ones stay. The predictor gets $$L$$ again, because every hole is filled with a mask token. (In the released code it gets fewer. Both lists are cut, so some places are neither shown nor asked for.) $$M$$ guesses come out. On the right, the slow copy reads everything, and only then are the $$M$$ hidden ones picked. The red bars on the dashed line are the stop-gradient: no learning goes that way.

Let $$x$$ be the visible part of the clip and $$y$$ the whole clip. $$f_\theta$$ is the encoder, $$f_{\bar\theta}$$ its [slow copy](jepa-the-slow-teacher.md) and $$g_\phi$$ the predictor. $$\Delta = (i_1, \dots, i_M)$$ holds the addresses of the hidden tokens. The loss of V-JEPA is:

$$
\mathcal{L} = \frac{1}{M} \sum_{k=1}^{M} \big\lVert\, g_\phi\big(f_\theta(x), \Delta\big)_k - \mathrm{sg}\big(f_{\bar\theta}(y)\big)_{i_k} \big\rVert_1
$$

$$\mathrm{sg}$$ means stop-gradient. The double bars with the small 1 mean: take the difference of every number, drop the signs, add up. The released code also normalises each target, and it divides by the number of numbers. The paper on I-JEPA had squares here. The authors changed to L1 because they found it "more stable". They give no measurement for that.

**What does the change do?** Say one hidden number is 0, 0 or 10, each as likely. The predictor must give one guess.

- With the guess 0, the mean absolute error is $$(0 + 0 + 10)/3 = 3.33$$.
- With the guess 3.33, it is $$(3.33 + 3.33 + 6.67)/3 = 4.44$$.

So for L1 the best guess is 0, the **median**. For squares the best guess is 3.33, the mean. This value never happens in the film. The median is one of the real answers here, and one strange case cannot pull it away.

{{SK:g5_median|Three equally likely answers. The two losses ask for different guesses.}}

This is not magic. If the ball goes left or right with equal chance, L1 has no favourite: every guess between the two costs the same. It only makes the guess less sensitive to rare, large errors.

### Why does it not collapse?

A constant encoder would make this loss 0. The paper borrows an argument from BYOL to say why that does not happen. Assume that the predictor is always perfect for the present encoder. Then it says the median, and what remains of the loss is the spread around it:

$$
g^{*} = \mathrm{median}\big(Y \mid f_\theta(x)\big), \qquad \nabla_\theta\, \mathbb{E}\,\big\lvert g^{*} - Y \big\rvert = \nabla_\theta\, \mathbb{E}\,\big\lvert Y - \mathrm{median}(Y \mid f_\theta(x)) \big\rvert
$$

$$Y$$ is the hidden number, $$\mathbb{E}$$ an average over clips, and $$\nabla_\theta$$ the direction in which the encoder learns. In our example, an encoder that says nothing leaves a spread of 3.33. An encoder that tells the three cases apart leaves 0. So an encoder that carries *more* information about the clip can lower the loss. The argument keeps the target still while it asks this, and it is no guarantee.

> [!PAPER] Bardes et al. (2024), V-JEPA · §3.1 · page 3
> [![The end of the theoretical motivation: the hypothesis is that the moving average ensures that the predictor evolves faster than the encoder and remains close to optimal, thereby preventing collapse](/img/jepa/papers/g5-vjepa-hypothesis.png)](/img/jepa/papers/g5-vjepa-hypothesis.png)
>
> **What it says:** "the hypothesis is" that the moving average lets the predictor evolve faster than the encoder, so that it stays close to the best one.
>
> **What it means:** read the word *hypothesis* with care. The argument holds for a perfect predictor, and nobody can promise one. The slow copy moves the target slowly, so the predictor has time to keep up. That is a good reason to hope, and it agrees with the runs. It is not a proof.
>
> A detail for careful readers: the paper calls the spread the "median absolute deviation". For 0, 0 and 10 that would be 0. What the L1 loss really leaves is the *mean* distance to the median, 3.33.

## The data and the training

The training set is called **VideoMix2M**. It joins HowTo100M, the Kinetics sets and SSv2, without labels and without the clips of the tests. Together they hold about 2 million videos.

The encoder is a ViT-L with 300 million weights or a ViT-H with 630 million. Table 6 of the paper prints 200 million for the ViT-L, but its 24 blocks of width 1,024 make 300. The predictor is narrow: 12 blocks, 384 numbers wide. A batch has 3,072 clips, or 2,400 at 384 pixels, and training takes 90,000 steps. The slow copy keeps 99.8% of itself at each step at the start, and 99.96% at the end.

## How do you test a video encoder?

After training, the predictor is put aside. The released tests load the *slow copy*, and not the encoder that learned by gradient. It is frozen and gives 1,568 embeddings for a clip. A classifier needs one vector. The simple way is the average of all tokens. It is a bad way: a hand that is visible in 50 tokens drowns in the other 1,518.

> [!DEFINITION] Attentive probe
> A small trained layer on top of a frozen encoder. One learned question looks at all embeddings, gives each a weight, and adds them up. A small network reads the sum and names the class. Everything in the probe learns from labels, and nothing in the encoder does.

{{SK:g5_probe|The probe decides where to look. The encoder does not change.}}

Here is the core of it, with one attention head. Call the learned question $$q$$ and the embedding of token $$i$$ $$s_i$$. Two learned matrices, $$W_k$$ and $$W_v$$, turn an embedding into a key and a value. Then:

$$
a_i = \frac{\exp\big(q^\top W_k\, s_i\big)}{\sum_j \exp\big(q^\top W_k\, s_j\big)}, \qquad h = \sum_i a_i\, W_v\, s_i
$$

$$a_i$$ is the weight of token $$i$$ and $$h$$ is the sum. **By hand:** three tokens have the scores 0, 0 and 2 and the values 0, 0 and 10. The exponentials are 1, 1 and 7.39. So the weights are 0.11, 0.11 and 0.79, and the sum is $$0.79 \times 10 = 7.9$$. The plain average would give 3.3.

The effect is large. Take the same frozen ViT-L and one clip of each film. The attentive probe raised Kinetics-400 from 56.7% to 73.7%, and SSv2 from 50.1% to 66.2%. Keep this in mind for every table about video models: **the exam changes the mark**. The next page shows how much.

## What came out

For the final scores, the probe reads 8 clips of a Kinetics film and 2 of SSv2. Three crops of the picture are averaged.

{{FIG:g5_frozen|One frozen encoder, one attentive probe for each test. Numbers of the V-JEPA paper, Table 6. The letters L, H, G and g are sizes.}}

On motion, V-JEPA is ahead of every frozen model in the table, image models and pixel models alike. Models for pictures fall behind on SSv2, DINOv2 with 50.6% and OpenCLIP with 34.8%. The reason is not only the encoder. These models read each frame alone, and here the probe is not told the order of the frames. [The next page](jepa-v-jepa-2.md) shows a probe that is told, and DINOv2 then scores much higher.

On ImageNet it is the other way round. DINOv2 has 86.2% and V-JEPA 77.4%. The same holds for places and for species of animals.

**Embeddings against pixels.** One test changes only the goal: L1 on embeddings, or squares on pixels. With a frozen ViT-L, guessing embeddings gives 73.7% on Kinetics-400, and guessing pixels gives 68.6%. On SSv2 the two are nearly equal: 66.2% and 66.0%. If the whole network may learn from the labels of Kinetics, the gap is also nearly gone, with 85.6% and 85.4%. So the gain is real, but it lies mostly in the *frozen* features.

**Few labels.** With 5% of the labels of SSv2, about 48 clips for each class, V-JEPA reaches 54.0%. The best rival, MVD, reaches 42.9%, and VideoMAE, which paints pixels, 41.4%. With half of the labels the lead over MVD shrinks from 11 points to 7. This is the practical promise: learn from films without labels, and then pay for a few.

**Less work.** The ViT-L saw about 270 million clips in training, VideoMAEv2 1,600 million. For their largest model, the authors estimate about half the wall-clock time of a large pixel model. They measured one GPU and calculated the rest.

## Where it stops

- **Single pictures.** The authors blame the data: the public video sets are "too constrained and lack the visual diversity" of the picture sets.
- **Short memory.** A clip lasts two to three seconds.
- **Little about details.** Nearly all tests ask for one label for a clip. What does a single patch know? For the successor, V-JEPA 2, the answer was not good. It fills [a page of its own](jepa-v-jepa-2-1.md).
- **One guess.** The predictor gives one answer for each hole. If the future is open, it cannot say so.

> [!WARNING] A frozen score is not a world model
> V-JEPA has no actions in it. It can tell that something was pushed. It cannot tell you what happens if *you* push. That step needs more than holes, and it comes with [world models](jepa-world-models.md).

## Summary

- Hide 90% of the tokens of a clip one by one, and 52% of them still show at the same place in another frame. Tubes through all frames bring this to 0.
- Tubes must be wide. Thin random tubes gave 51.5% on Kinetics-400, wide blocks 72.9%.
- In the released sampler at 224 pixels, the long-range lesson shows about 6% of the clip. Half of its targets lie later than all that is visible.
- L1 asks for the median, squares ask for the mean. That the slow copy prevents collapse is the authors' hypothesis, not a proof.
- The attentive probe lets a learned question pick the tokens. It was worth 16 to 17 points against the plain average.
- Frozen V-JEPA led on motion with 72.2% on SSv2. On ImageNet it stayed 9 points behind DINOv2.

Two million videos were too few, said the authors. [The next page](jepa-v-jepa-2.md) takes a million hours.

## References

- A. Bardes et al., [Revisiting Feature Prediction for Learning Visual Representations from Video](https://arxiv.org/abs/2404.08471), 2024. V-JEPA. Tables 1, 3, 4, 6, 7, 8, 15 and 16.
- [The code of V-JEPA](https://github.com/facebookresearch/jepa), files `src/masks/multiblock3d.py` for our count, `app/vjepa/train.py` and `configs/evals`.
- Z. Tong et al., [VideoMAE: Masked Autoencoders are Data-Efficient Learners](https://arxiv.org/abs/2203.12602), 2022. Tubes for a pixel model.
- C. Feichtenhofer et al., [Masked Autoencoders As Spatiotemporal Learners](https://arxiv.org/abs/2205.09113), 2022. Table 2a, tubes against single holes.
- J.-B. Grill et al., [Bootstrap Your Own Latent](https://arxiv.org/abs/2006.07733), 2020. The argument about the perfect predictor.

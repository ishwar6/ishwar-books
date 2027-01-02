---
title: "V-JEPA 2.1: How the Details Came Back, and DINOv3"
description: "Why V-JEPA 2 lost the details of a picture, how a loss on the visible patches brought them back, what it cost, and where DINOv3 is still better."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 5
motif: grid
accent: "#4fd1a1"
---

Three puppies sleep on a blanket. Take V-JEPA 2, with its million hours of video, and ask every small patch of this photo: what are you? Paint equal answers in the same colour.

You would expect a dog-shaped stain. You get confetti.

The numbers say the same. On a test that wants the class of every pixel, a simple layer on top of V-JEPA 2 reached **24.4** points out of 100. DINOv2, with the same kind of test, has 49.5. The model that leads on motion is lost when it has to say *where* things are.

In March 2026 the same group explained why, and they repaired it. The repair first broke something else.

> [!TIP] The whole idea in one minute
> V-JEPA checks only its guesses for the hidden patches. Nobody checks directly what the model says about the **visible** ones, so they may forget their own content. V-JEPA 2.1 adds a second loss for the visible patches, strongest near a hole. In a ViT-L, segmentation rose from 22.2 to 33.8 at once, but ImageNet fell from 82.2% to 72.6%. Checks at four depths of the network won most of that back. At the end the largest model is best on SSv2 and close to level on depth, but DINOv3 stays clearly ahead on segmentation.

## One answer, or one for each patch?

{{SK:g5_dense|Left, one label for the photo. Right, a label for every patch. The second needs to know where things are.}}

> [!DEFINITION] Dense features
> Embeddings that are useful patch by patch. Each one says what is at its own place. They are needed for segmentation (which pixels are dog?), depth (how far is this point?) and tracking (where did this point go?). The opposite is a **global** feature, one answer for the whole picture or clip.

The tests of the last two pages were all global. An attentive probe may look for the answer in any token. If the word "dog" is written on a patch of the blanket, the probe finds it there. A dense test does not forgive that.

Each patch must answer for itself. For segments and depth, one linear layer reads it. For tracking there is no trained layer at all: a mask is passed from frame to frame, always to the most similar patches.

> [!PAPER] Mur-Labadia et al. (2026), V-JEPA 2.1 · Figure 3 · page 4
> [![Two photos, three sleeping puppies and a car. The feature map of V-JEPA 2 looks like coloured noise. With the context loss, heads, bodies and wheels get their own colours](/img/jepa/papers/g5-vjepa21-pca.png)](/img/jepa/papers/g5-vjepa21-pca.png)
>
> **What it says:** V-JEPA 2 features "only show fragmented local spatial structure". With the new loss, similar parts such as the heads of dogs or the wheels of cars get the same colours.
>
> **What it means:** each small square is one patch. Its long embedding was pressed into three numbers, and these became red, green and blue. So equal colour means "similar in these three directions", and the other directions are not shown. In the middle row you can guess the car only if you know it is there. In the last row the wheels match each other, and nobody told the model what a wheel is.

## Why were the details lost?

Look again at the loss of V-JEPA. The sum runs over the set $$M$$ of hidden tokens:

$$
\mathcal{L}_{\text{predict}} = \frac{1}{|M|} \sum_{i \in M} \big\lVert\, \hat s_i - \mathrm{sg}(s_i) \big\rVert_1
$$

$$\hat s_i$$ is the guess of the predictor for token $$i$$, and $$s_i$$ is what the slow copy says. $$\mathrm{sg}$$ stops the gradient, and $$|M|$$ is the number of hidden tokens.

The visible tokens are missing in this sum. The predictor gives an output for them too, but nobody looks at it. So think about what the encoder is paid for. It is paid for helping with the *holes*. A visible patch of blanket is most useful if it carries news about the whole scene: "three dogs, asleep, indoors". That it is itself a piece of blanket is never asked for directly.

The authors write this as a **hypothesis**: there is "no incentive to encode local information". The tokens become notepaper for the whole picture. Such notepaper was known from other Vision Transformers, where extra empty tokens, called registers, are added for this purpose.

The hypothesis can be tested. Pay for the visible patches, and see whether the details return.

## The context loss

Let $$C$$ be the set of visible tokens. The new term is the same L1 error, now on them, with a weight $$\lambda_i$$ for each:

$$
\mathcal{L}_{\text{ctx}} = \frac{1}{|C|} \sum_{i \in C} \lambda_i \big\lVert\, \hat s_i - \mathrm{sg}(s_i) \big\rVert_1, \qquad \mathcal{L} = \mathcal{L}_{\text{predict}} + \mathcal{L}_{\text{ctx}}
$$

Other pages use $$\lambda$$ for a term against collapse. Here it is only the weight of a patch in this loss.

But this task is dangerous. The predictor *has* the visible token as its input. It can pass it on and be nearly right. Not quite, because the target comes from the slow copy, which has seen the whole clip. The authors name this: the system may find trivial solutions, "such as copying the context features". If that is rewarded too much, the model stops thinking about the whole.

So how large should the weight be? They measured it, on a ViT-L:

| Weight of the context loss | ADE20K, segments | SSv2, motion |
|---|---|---|
| 0, as in V-JEPA 2 | 22.2 | **72.8** |
| 0.05 for all | 26.4 | 71.0 |
| 0.2 for all | 29.6 | 62.5 |
| 0.5 for all | 27.5 | 53.8 |
| 1.0 for all | 24.6 | 51.1 |
| 0.5 for all, switched on slowly (epochs 50 to 100) | 32.2 | 61.5 |
| 0.5, less with distance, switched on slowly | **33.8** | 62.5 |

ADE20K asks for the class of every pixel. Its score, mIoU, says how well the painted areas overlap with the true ones: 100 is perfect. Read the middle rows. With a weight of 0.5 for all, motion lost 19 points, and even the segments were worse than with 0.2.

### Near a hole counts more

The best line uses the distance to the nearest hole:

$$
\lambda_i = \frac{\lambda}{\sqrt{d_{\min}(i, M)}}
$$

$$d_{\min}(i, M)$$ is the distance from the visible token $$i$$ to the nearest hidden one, in time, row and column together. $$\lambda$$ is 0.5 for video and 0.7 for pictures. (The released settings of the largest model have 0.5 for both.)

**By hand**, for video:

- A patch beside the hole: $$0.5 / \sqrt{1} = 0.5$$.
- Four patches away: $$0.5 / \sqrt{4} = 0.25$$.
- Nine patches away: $$0.5 / \sqrt{9} = 0.17$$.

If the first patch has an error of 0.2 and the second one of 0.4, the loss of these two is $$(0.5 \times 0.2 + 0.25 \times 0.4)/2 = 0.1$$. The patch far away had twice the error, and it counts the same.

{{SCENE:jp_g5_weight|One frame with one hole. The height of a green pillar is the weight of a visible patch. Compare no context loss, one weight for all, and a weight that falls with the distance.}}

Why should near patches count more? The seam between seen and guessed is where a copy does not help enough. To continue an edge into the hole, both sides must use the same language. Far away from any hole, the task is mostly copying. The second half of this reading is ours. The paper says that the weight enforces "local continuity between masked and context areas", and it shows that it works.

One doubt stays. A weight that falls with the distance is also a smaller weight on average. In our 3D picture the mean drops from 0.5 to 0.31. The gain in the last row of the table is 1.6 and 1.0 points. The paper does not test which of the two causes it.

## The price, and how it was paid back

{{FIG:g5_price|Each row adds one change to the row above. Numbers of the V-JEPA 2.1 paper, Table 1.}}

The context loss alone raised segmentation by 11.6 points. Depth got better too: on the test NYUv2 the error (the root of the mean square) fell from 0.682 to 0.474 metres. But ImageNet fell by **9.6** points, and SSv2 by 10.3. The patches learned to speak for themselves and forgot to speak about the whole.

The second change brought nearly all of it back.

### Four checks instead of one

{{SK:g5_levels|The output is checked after four depths of the network, here with the block numbers of the largest model.}}

In V-JEPA 2, only the last layer of the encoder is used. Everything must fit in there: the edge of a wheel and the idea of a race. V-JEPA 2.1 takes the output at four depths. In the largest model these are the blocks 12, 24, 36 and 48. A small network fuses them for the predictor. The predictor then gives four guesses for each token, one for each depth, and both losses are used at all four.

> [!PAPER] Mur-Labadia et al. (2026), V-JEPA 2.1 · Figure 4 · page 5
> [![The architecture of V-JEPA 2.1: separate patch cutters for images and video, an encoder with outputs at several levels, a fusing network, a predictor with several outputs, and the two losses](/img/jepa/papers/g5-vjepa21-architecture.png)](/img/jepa/papers/g5-vjepa21-architecture.png)
>
> **What it says:** outputs of several encoder blocks are joined and fused by a small network. The predictor makes multi-level predictions. Two losses are used, and both targets come from the slow copy.
>
> **What it means:** follow the colours on the right. Red squares are guesses for the hidden tokens, blue squares are outputs for the visible ones. In V-JEPA 2 the blue ones were thrown away. Here they get their own arrow to the "Context loss".
>
> On the left you see the third change. A picture is cut by a 2D cutter, a clip by a 3D cutter, and a learned mark says which one it was. V-JEPA 2 had repeated a picture 16 times to make it a clip.

With four depths, ImageNet came back to 80.8% and SSv2 to 72.1%. Segmentation did not pay for it: it rose again, to 38.6. Why does this help? One picture is that early layers can now be paid for details and late layers for meaning. The paper measures the gain but does not prove this cause.

### The rest is scale

- **More pictures.** The set VisionMix163M has 142 million curated pictures in place of ImageNet's 1 million. Among the videos, the web set YT-Temporal-1B now gives 72%, and before about 25%. ImageNet 81.6%, segments 40.8.
- **Two cutters,** for pictures and clips. Segments 41.4.
- **A larger model,** ViT-G with 2 billion weights. ImageNet 84.8%, segments 47.1.
- **The cooldown** with larger inputs. ImageNet 85.5%, segments 47.9.

So the steps tell two stories. The idea, two losses at four depths, moved segmentation from 22.2 to 38.6 on the same size of model. The larger model gave 5.7 more, and pictures, cutters and cooldown 3.6 together.

## A fair comparison

The first page of the paper shows beautiful feature maps. The tables are more sober. All the scores below are for frozen encoders. But in the last two columns, the lines with a star are copied from other papers, with another probe.

| Frozen encoder | Weights | NYUv2, error in m ↓ | ADE20K ↑ | Tracking, DAVIS (J&F) ↑ | SSv2 ↑ | ImageNet ↑ |
|---|---|---|---|---|---|---|
| V-JEPA 2 g | 1 B | 0.642 | 24.4 | 52.5 | 77.3 | 85.1 |
| **V-JEPA 2.1 g** | 1 B | 0.350 | 47.8 | 68.1 | 76.9 | 84.8 |
| **V-JEPA 2.1 G** | 2 B | **0.307** | 47.9 | 69.0 | **77.7** | 85.5 |
| DINOv3 H+ * | 0.8 B | 0.352 | 54.8 | **71.1** | 69.8 | 87.9 |
| DINOv3 7B * | 7 B | 0.309 | **55.9** | **71.1** | 70.1 | **88.4** |
| DINOv2 g | 1 B | 0.372 | 49.5 | 63.9 | 50.7 | 86.1 |
| PEcore G | 2 B | 0.590 | 38.9 | 48.2 | 55.4 | 87.6 |
| SigLIP 2 g | 1 B | 0.494 | 42.7 | 56.1 | 49.9 | 88.0 |
| VideoMAE v2 g * | 1 B | not given | not given | not given | 56.1 | 71.4 |

The numbers are from Tables 8 and 9 of the V-JEPA 2.1 paper. PEcore is the *Perception Encoder* of Meta, which learns from pictures and films with texts. SigLIP 2, from Google, learns from pictures with texts.

**Where JEPA wins.** SSv2, by 7 to 8 points against DINOv3. The probes differ, so the gap is not exact. But those of DINOv3 had *more* help: they were told the time and place of each patch. Depth on NYUv2 is nearly equal, with 2 billion weights against 7 billion. And the progress against V-JEPA 2 is large on every dense test.

**Where it loses.** Segmentation, by 8 points against DINOv3 7B, and by 7 at about equal size. Tracking, by 2 points. Single pictures, by 3 points on ImageNet. Depth on a second test, KITTI with its street scenes: an error of 2.461 against 2.346.

**What was not free.** Compare the two ViT-g models. V-JEPA 2.1 is a little *lower* than V-JEPA 2 on SSv2 and ImageNet. The new record on SSv2 comes with the model of twice the size. And on Diving-48, another test of motion, even this one stays behind V-JEPA 2, with 89.2 against 90.2.

Two remarks help you to read such tables. SSv2 depends on the probe, as [the page before](jepa-v-jepa-2.md) showed. In the exam of the DINOv3 paper, the gap between V-JEPA 2 and DINOv3 is 4 points and not 7. And we found no repeated runs in the paper, so nobody can say if a difference of 0.002 metres between two models is real.

### Is DINOv3 the better idea then?

Not in general. DINOv3 learns by making different views of a picture agree, in the family of [DINO](jepa-push-apart-or-balance.md). It was made for pictures, with 1.7 billion of them.

It also met the same problem: its dense features got worse in long training, and a special loss holds them in place. This loss is called Gram anchoring. It takes the similarity of each pair of patches and keeps it close to that of an earlier, still sharp version of the model. Two families lost the details, and two families needed an extra term to keep them.

If you need segments or labels for photos, take DINOv3. If you need motion, or a model that *predicts* what comes next, V-JEPA 2.1 has the better start.

## Does it help with other tasks?

- **The next action in a kitchen.** 40.8 against 39.7 for V-JEPA 2, as recall among five guesses on Epic-Kitchens-100. The smaller ViT-g has 38.4. The open question about this test, on [the page before](jepa-v-jepa-2.md), holds here too.
- **What will the hand touch next, how and when?** On Ego4D, 7.71 against 6.02 for V-JEPA 2 and 5.68 for DINOv3 7B. Box, object, action and time must all be right, so the numbers are small. For the box alone it is 50.7, 45.7 and 50.2.
- **Questions about films.** Nearly nothing: 57.9 against 57.8 on average, with the same training data.
- **Grasping with a robot.** 7 of 10 trials worked, and 6 of 10 before. Ten trials cannot tell these two apart. More on that in [JEPA on real robots](jepa-robots.md).

## Summary

- V-JEPA 2 was strong on whole clips and weak on single patches: 24.4 mIoU on ADE20K, against 49.5 for DINOv2.
- The likely reason is that the loss looked only at hidden patches. Visible ones were never asked directly to describe themselves.
- The context loss pays them, with the weight $$0.5/\sqrt{d}$$ near a hole. In a ViT-L, segmentation rose from 22.2 to 33.8, and ImageNet fell from 82.2% to 72.6%.
- Checks at four depths brought ImageNet back to 80.8% and raised segmentation to 38.6.
- At the end V-JEPA 2.1 leads on SSv2, is about level on NYUv2 depth, and loses on segmentation and photos against DINOv3.

The model now sees where things are. Does it also know that they do not vanish behind a box? [The next page](jepa-intuitive-physics.md) shows it some magic tricks.

## References

- L. Mur-Labadia et al., [V-JEPA 2.1: Unlocking Dense Features in Video Self-Supervised Learning](https://arxiv.org/abs/2603.14482), [ECCV 2026](https://doi.org/10.1007/978-3-032-37369-4_36). We read version 3 on arXiv, June 2026. Tables 1 to 5, 8, 9 and 12.
- [The code of V-JEPA 2.1](https://github.com/facebookresearch/vjepa2), file `configs/train_2_1/vitG16/pretrain-256px-16f.yaml`.
- M. Assran et al., [V-JEPA 2](https://arxiv.org/abs/2506.09985), 2025.
- O. Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104), 2025. Section 4 on Gram anchoring, and Table 6.
- D. Bolya et al., [Perception Encoder](https://arxiv.org/abs/2504.13181), 2025.
- M. Tschannen et al., [SigLIP 2](https://arxiv.org/abs/2502.14786), 2025.
- L. Wang et al., [VideoMAE V2](https://arxiv.org/abs/2303.16727), 2023.
- T. Darcet et al., [Vision Transformers Need Registers](https://arxiv.org/abs/2309.16588), 2023.

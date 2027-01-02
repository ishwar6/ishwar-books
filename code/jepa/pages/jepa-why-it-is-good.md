---
title: "Why JEPA Is Good: The Evidence"
description: "Seven claims for JEPA, each with its best table, the condition under which it holds, and an honest mark for how strong the evidence is."
date: 2027-01-02
tags: [jepa, self-supervised-learning, robotics]
series: "JEPA, From the Ground Up"
group: 8
motif: blocks
accent: "#4fd1a1"
---
In 2026 a group in Melbourne took four video models that they had not built. They froze them, damaged the videos with noise and blur, and asked which model still knew what was going on. One extreme distortion left aside, V-JEPA 2.1 kept 97.2% of its accuracy. The model trained to rebuild pixels kept 90.2%, and one trained with texts kept 70.4%.

Then they used each frozen model as the eyes of a simulated robot arm with two jobs: open a drawer, close a door. With a clean picture the two JEPAs reached the goal in 98.3% and 96.7% of the tries, and the other two in 35.0% and 31.7%.

With a damaged picture all fell: V-JEPA 2.1 to 46.1%, V-JEPA 2 to 22.2%, the others below 7%.

This is the best evidence for JEPA that we found, because the people who measured did not build the models.

> [!TIP] The whole idea in one minute
> Seven claims are made for JEPA. Two have support from outside: steady features when the picture is bad, and a sense of motion. The third, that an embedding target beats a pixel target, holds for frozen features in three papers, by very different margins. The others rest mostly on the authors' own tables: few labels, less compute, no hand-made pairs, fast planning. Every claim has a condition. The next page takes the other side, with the same numbers.

{{SK:good_strength|Our marks for six of the claims. Three green dots: another group measured it too. Two: several tests by the authors, or one from outside. One: mainly the authors' own comparison.}}

## How we mark a claim

A score in a table depends on size, data, computing time and the probe on top. So we ask three questions for each claim:

1. **Who measured?** The authors, or somebody else?
2. **Was only one thing changed?** Or did data and size differ too?
3. **Does it hold elsewhere?** On a second data set or task?

**Strong** means at least two good answers. **Fair** means one. **Open** means none yet.

## Claim 1: it stays steady when the picture is bad

Alrasheed and colleagues (NeurIPS 2026) compared frozen encoders of like size, with the same probe and the same damage.

*Retention* is the accuracy on damaged video divided by the accuracy on clean video. By hand, for V-JEPA 2.1 over all six kinds of damage: clean accuracy is 79.19% and retention 0.872. So $$79.19\times0.872=69.1\%$$ is left.

{{FIG:good_robust|How much accuracy is left, on kitchen videos. Orange: models that predict embeddings. Blue: a pixel model and a model trained with text. The upper block leaves out one kind of damage, stretching, that breaks all models.}}

> [!PAPER] Alrasheed et al. (NeurIPS 2026) · Table 2 · page 21
> [![Table 2 of the paper: V-JEPA 2.1 has the highest clean accuracy and the highest retention without elastic damage](/img/jepa/papers/g8-robust-table.png)](/img/jepa/papers/g8-robust-table.png)
>
> **What it says:** without the stretching, the order of retention is the same as the order of clean accuracy. With all six, V-JEPA 1 is first by a hair: 0.874 against 0.872.
>
> **What it means:** look at the last column too. VideoPrism's embeddings hardly move under damage (cosine 0.994), yet its accuracy falls most. Embeddings that do not move are not the same as embeddings that stay useful.

**Condition.** The models come from different makers, with different data, clip lengths and picture sizes. The authors say so themselves: they see evidence "consistent with" the training goal as the cause, and no proof.

The robot test has a catch too. In closing the door, V-JEPA 2 did as well with an untrained predictor, 27 of 30 tries against 28. In the drawer task the untrained one never succeeded.

**Strength: strong.** Outside group, two data sets, and a robot test that points the same way. It is still one study.

## Claim 2: it sees motion

*Something-Something v2* (SSv2) has clips such as "pushing something from left to right". One frame does not give the answer.

| Frozen model, same probe | SSv2, motion | ImageNet, still pictures |
|---|---|---|
| V-JEPA 2, ViT-g, 384 px, more frames | **77.3** | 85.1 |
| V-JEPA 2, ViT-g, 256 px | 75.3 | 84.6 |
| InternVideo2, 1B | 69.7 | 85.8 |
| PE-Core-G | 55.4 | 87.6 |
| DINOv2 | 50.7 | 86.1 |
| SigLIP2 | 49.9 | **88.0** |

These numbers are from the [V-JEPA 2](jepa-v-jepa-2.md) paper. The Melbourne group found a like gap with smaller models and its own probe. There V-JEPA 2 has 70.1 on SSv2, and VideoMAEv2, trained on pixels, has 51.8.

**Condition.** It holds for naming actions. For the movement of the camera, another outside study found the pixel model VideoMAE v2 slightly ahead, 93.8 against 91.0 (mean AUC). On still pictures the same table puts V-JEPA 2 behind SigLIP2, and [the page on V-JEPA 2.1](jepa-v-jepa-2-1.md) shows the gap to DINOv3. DINOv2 and SigLIP2 learned from still pictures only, and V-JEPA 2 saw the SSv2 training clips without their labels. So a part of the lead is the data.

**Strength: strong** for actions, against other frozen models.

## Claim 3: an embedding target beats a pixel target

Is it the masks, the network, or the target? Three papers compared the two targets with the same encoder and the same data:

| Same encoder, same data | Embedding target | Pixel target |
|---|---|---|
| V-JEPA, ViT-L, Kinetics-400, frozen | **73.7** | 68.6 |
| V-JEPA, ViT-L, SSv2, frozen | 66.2 | 66.0 |
| V-JEPA, ViT-L, Kinetics-400, trained further | 85.6 | 85.4 |
| I-JEPA, ViT-L, ImageNet with 1% of the labels | **66.9** | 40.7 |
| EchoJEPA-L, view of a heart scan | **85.5** | 40.4 |
| EchoJEPA-L, error of the pumping measure (lower is better) | **5.97** | 8.15 |

The V-JEPA rows are the cleanest: same masks, same batch, same 90,000 steps. There the gain is 5 points for naming actions, and almost nothing on motion or after further training. In the I-JEPA row the pixel model even trained longer, 800 passes against 500. In EchoJEPA the masks, the loss and the predictor differ too.

**Condition.** The gain is for frozen features. Pixel models such as MAE are made to be trained further on labels, and then the gap shrinks. Look also at counting objects: with a linear probe MAE has 90.5 and I-JEPA 86.7. Detail that the embedding drops is sometimes the answer.

**Strength: fair.** Three papers and two fields point the same way, from a tiny gain to a huge one. All are by authors of a JEPA. And the motion lead of claim 2 does not come from the target alone.

## Why should an embedding target help?

Because it lets the model ignore what cannot be foretold. Van Assel and colleagues (2025) proved a version of this for linear models. The condition is about the views: how well do the changes between them match the clutter? If the clutter in the data is strong, predicting between two views gets by with a looser match than rebuilding. If the clutter is weak, rebuilding needs less. So the theory does not say that JEPA always wins.

{{SK:good_views|Two photos of one dog in the rain. The drops differ, so the second photo cannot be foretold drop by drop. What both share is the dog.}}

We can see it in a tiny world. Two numbers are the signal, and 18 numbers are clutter. Each thing is seen twice. The signal is the same in both views, except for a small measuring error of 0.3. The clutter is new. Each method may keep only two numbers. 

- *Rebuild* keeps the two directions with the most spread, the best that a linear autoencoder can do.
- *Predict* keeps the two directions in which one view tells most about the other (canonical correlation analysis).

No network is trained here. Both are the exact linear solutions:

```python
def rebuild(x, y):
    w, v = np.linalg.eigh(np.cov(x.T))
    return x @ v[:, -2:]


def predict(x, y):
    x, y = x - x.mean(0), y - y.mean(0)
    w, v = np.linalg.eigh(x.T @ x / N)
    white = v / np.sqrt(w) @ v.T
    wy, vy = np.linalg.eigh(y.T @ y / N)
    u, _, _ = np.linalg.svd(white @ (x.T @ y / N) @ (vy / np.sqrt(wy) @ vy.T))
    return x @ white @ u[:, :2]
```

```
clutter is new in every view: how well can the signal be read (R2)?
clutter size | rebuild | predict
        0.50 | 0.92 ±0.00 | 0.92 ±0.00
        1.00 | 0.45 ±0.09 | 0.92 ±0.00
        1.50 | 0.00 ±0.00 | 0.92 ±0.00
        3.00 | 0.00 ±0.00 | 0.92 ±0.00
```

{{FIG:good_noise|R² is 1 if a linear probe can read the signal and 0 if it is gone (negative values are shown as 0). As soon as the clutter is stronger than the signal, rebuilding spends its two numbers on clutter. Mean of five seeds.}}

{{SCENE:jp_g8_noise|Blue and green are two views of one thing, joined by a thin line. Rebuilding keeps the tall direction, and predicting keeps the direction in which the views agree. The third button makes the clutter equal in both views, and then predicting fails too. A simplified drawing of the experiment.}}

Press the third button. If the clutter is **the same** in both views, like a wall behind every frame, it is the easiest thing to foretell. Then prediction keeps the wall and drops the signal. Our script gives 0.00 for that case. So the claim needs its condition: *the signal must agree between the views better than the clutter does*.

On real pictures the paper damaged ImageNet images more and more. From the lightest to the heaviest level, MAE lost 25.1% of its accuracy, DINO 10.5% and BYOL 12.4%. DINO and BYOL are relatives of JEPA without a mask predictor, so this supports the principle and not one model.

**Strength: fair.** A proof for linear models, and a test on relatives.

## Claim 4: few labels are enough

With 1% of the ImageNet labels, about 13 pictures for each class. For each model the paper takes the better of two ways, a probe or further training:

| Model | Accuracy |
|---|---|
| I-JEPA, ViT-H/16, 448 px | **77.3** |
| MSN, ViT-B/4 | 75.7 |
| I-JEPA, ViT-H/14 | 73.3 |
| data2vec, ViT-L/16 | 73.3 |
| MAE, ViT-H/14 | 71.5 |
| DINO, ViT-B/8 | 70.0 |

**Condition.** The first place belongs to a huge network with large pictures. The same method at the usual size ties with data2vec and is below MSN, which is a far smaller network. [The I-JEPA results](jepa-i-jepa-results.md) go through this.

Heart scans give a second case. With 1% of the labels, EchoJEPA-L names 57.55% of the views. The best rival has 42.1% with all labels.

An outside check exists for a smaller network. Another group retrained I-JEPA at size ViT-B and found 56.1% with a probe and 1% of the labels. MAE had 36.9% and iBOT 47.1%.

**Strength: fair.** Two fields and one outside check.

## Claim 5: it costs less to train

The I-JEPA paper trains its ViT-H/14 in under 1,200 GPU hours. It states more than 10 times less work than the same network with MAE, and more than 2.5 times less than a *small* iBOT. Its own chart shows a smaller gap to MAE, about 2,500 against 12,000 hours. One step is about 7% slower than in MAE, since a second network makes the targets.

But it needs about five times fewer steps: $$1.07/5=0.21$$. So by steps alone, about a fifth of the work remains. So we trust "about five times" more than "ten times".

**LeVJEPA** (August 2026) drops the slow copy and the predictor. At the same number of passes, it needs 5.6 to 20.8 times less computation than V-JEPA 2. Its ImageNet score is as good or better. At equal computation, on a fifth of the Kinetics-710 clips:

| ViT-B, equal computation | ImageNet | SSv2, motion | Kinetics-400 |
|---|---|---|---|
| LeVJEPA | **61.0** | 40.4 | **44.6** |
| V-JEPA 2 | 51.6 | 42.5 | 40.7 |
| VideoMAEv2, pixels | 53.4 | **43.6** | 37.4 |

**Condition.** Read the middle column. With a small budget, the pixel model is best at motion, the field where JEPA is said to lead. Claim 2 is about large models with much training.

**Strength: fair.** All of it comes from the authors.

## Claim 6: no hand-made pairs

Methods such as SimCLR and DINO learn that two changed versions of a photo are the same: cropped, recoloured, blurred. A person must choose the changes, and each choice says what does not matter. If colour is thrown away in training, the model may find it hard to tell a ripe tomato from a green one.

I-JEPA needs no such pairs. With a linear probe on ImageNet it reaches 81.1%. iBOT, which uses them, has 81.0% with a smaller network and smaller pictures.

**Condition.** It does crop pictures at random. And the newer branch of the family took the pairs back: [LeJEPA](jepa-lejepa-tested.md) and LeVJEPA compare several changed views. So this is a property of I-JEPA and V-JEPA, and not of JEPA in general.

**Strength: fair,** and true only for a part of the family.

## Claim 7: it plans fast

A planner tries hundreds of action sequences in its head. Rolling a small vector forward is cheaper than painting each future as a video.

> [!PAPER] Assran et al. (2025), V-JEPA 2 · Table 3 · page 15
> [![Table 3 of the V-JEPA 2 paper: Cosmos needs 4 minutes per action and V-JEPA 2-AC 16 seconds, with success rates for five skills](/img/jepa/papers/g8-planning-speed.png)](/img/jepa/papers/g8-planning-speed.png)
>
> **What it says:** 16 seconds per action against 4 minutes for the video model Cosmos, on one graphics card, with ten times more samples.
>
> **What it means:** $$240/16=15$$ times faster, while it tries ten times more samples in each round. Look at the row of results as well: in this lab, grasping a box works in 20% of the tries for both.

A smaller model goes further. [LeWorldModel](jepa-leworldmodel.md) makes a full plan in 0.98 seconds, and DINO-WM in 47. Another group measured 0.6 and 132 seconds with a larger search. The reason is simple: it describes a picture with about 200 times fewer tokens.

**Condition.** Fast is not far. Both plan only a short way ahead. And 16 seconds for one action is still slow for a robot. [Robots](jepa-robots.md) has the full account, with the sub-goal pictures that the tasks needed.

**Strength: fair.** The speed of the small model was confirmed from outside. The success rates of V-JEPA 2-AC rest on 10 tries for each skill.

## And it seems to scale

Two studies of late 2026 train families of models and find smooth laws. For LeVJEPA, from 22 million to 1 billion parameters, a lower loss goes with better results on later tasks ($$|r|$$ between 0.87 and 0.99). For RoboJEPA, up to 8 billion, better imagination goes with better planning on most tasks. On one with an obstacle, the link was weak until the training was changed. Both come from groups that work on JEPA. The next page shows where this link breaks.

## Summary

- **Steady under damage: strong.** An outside group measured 97.2% retention for V-JEPA 2.1 and 90.2% for the pixel model, one damage left aside. With all six it is 87.2%.
- **Motion: strong.** 77.3 on SSv2 against 50.7 for DINOv2. An outside group found a like gap to other video models.
- **Embedding target: fair.** Better frozen features in three papers. The gain goes from 0.2 points to 45, and nearly vanishes after further training.
- **Noise: fair.** Prediction drops clutter that is new in each view. It keeps clutter that never changes.
- **Few labels, less computation, fast plans: fair.** Good numbers, mostly measured by the authors.
- **No hand-made pairs: fair,** and true for I-JEPA and V-JEPA only.

Behind most of these conditions stands a weakness that somebody has measured.

## References

1. Alrasheed et al. (2026). [Latent Video Prediction for World Modeling](https://arxiv.org/abs/2605.15618). NeurIPS 2026.
2. Assran et al. (2025). [V-JEPA 2](https://arxiv.org/abs/2506.09985).
3. Assran et al. (2023). [I-JEPA](https://arxiv.org/abs/2301.08243). CVPR 2023. Bardes et al. (2024). [V-JEPA](https://arxiv.org/abs/2404.08471), Table 1.
4. Munim et al. (2026). [EchoJEPA](https://arxiv.org/abs/2602.02603).
5. Van Assel et al. (2025). [Joint-Embedding vs Reconstruction](https://arxiv.org/abs/2505.12477).
6. Kuhn et al. (2026). [LeVJEPA](https://arxiv.org/abs/2608.27395). Liu et al. (2026). [Scaling laws for LeVJEPA](https://arxiv.org/abs/2612.06223).
7. Maes et al. (2026). [LeWorldModel](https://arxiv.org/abs/2603.19312). Zholus et al. (2026). [RoboJEPA](https://arxiv.org/abs/2610.10515).
8. Checks from outside: Musa et al. (2026). [Camera motion](https://arxiv.org/abs/2609.01551). Yamada, Rhim and Tsai (2026). [PhiJEPA](https://arxiv.org/abs/2611.27516), few labels. Fang et al. (2026). [Efficient Latent Planning](https://arxiv.org/abs/2612.06637), planning time.

---
title: "V-JEPA 2: What a Million Hours of Video Buys"
description: "V-JEPA 2 step by step: what its million hours really hold, 3D-RoPE by hand, four changes that raised the score, and why two papers disagree on a rival."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 5
motif: waves
accent: "#4fd1a1"
---

"Trained on more than one million hours of video." Say it slowly. That is 114 years of film, day and night.

In June 2025 this was the headline of **V-JEPA 2**. The data set does hold such an amount. But how much of it did the model see? The paper gives the number of steps, the size of a batch and the length of a clip. Multiply them, and you get about **0.98 million** hours of clips.

A quarter of these are still pictures that are repeated to look like film. And 313,000 hours come from a source that holds only 134,000. That is more than twice its whole length.

The headline is not false. It describes the shelf and not the reading. So let us look at what was read, and at what it was good for.

> [!TIP] The whole idea in one minute
> V-JEPA 2 keeps the game of [V-JEPA](jepa-v-jepa.md): hide tubes of a clip, guess their embeddings, use an L1 loss and a slow copy. What changed is the scale: data, model, training time and clip size. The average of six frozen tests rose from 84.2 to 88.2. The model is strong on motion. But its lead depends on the exam: in another paper, the same rival got 18 points more than in this one.

## Four changes, four points

{{SK:g5_stairs|The average of six tests with a frozen encoder, after each change. The bars start at 83.4 and not at 0, so the steps look large. Numbers from the V-JEPA 2 paper, Figure 3 and the text around it.}}

The six tests are SSv2, Diving-48 and Jester for motion, and Kinetics-400, COIN and ImageNet for content. Each gets its own probe. The start is a ViT-L trained on the 2 million videos of V-JEPA. Then the authors changed one thing after the other:

1. **Data:** from 2 million to 22 million samples. +1.0.
2. **Model:** from 300 million weights to 1 billion, a ViT-g. +1.5.
3. **Time:** from 90,000 to 252,000 steps. +0.8.
4. **Clip:** from 256 to 384 pixels, and from 16 to 64 frames in the last phase. The tests use larger clips too. +0.7.

Together that is 4.0 points. None of the four changes is a new idea about learning. This tells you two things. The idea of V-JEPA could be scaled without breaking. And at this height, a point is expensive.

> [!PAPER] Assran et al. (2025), V-JEPA 2 · Figure 2 · page 4
> [![Two drawings. Left: V-JEPA 2 with encoder, predictor, mask tokens, slow copy and L1 loss. Right: V-JEPA 2-AC, with a frozen encoder and a predictor that gets robot actions](/img/jepa/papers/g5-vjepa2-pretraining.png)](/img/jepa/papers/g5-vjepa2-pretraining.png)
>
> **What it says:** first the video encoder is trained by filling in masked clips. Then it is frozen, and a new predictor learns from robot films with actions.
>
> **What it means:** this page is about the left half. The right half is another model with the same eyes, and it has its own page: [JEPA on real robots](jepa-robots.md).
>
> Look at the red $$z$$ in both drawings. On the left it is only an address, "which hole?". On the right its place is taken by the actions and poses of a robot arm. With them, a new and much larger predictor learns to say what the next frames will be.

## What is in the million hours?

> [!PAPER] Assran et al. (2025), V-JEPA 2 · Table 1 · page 6
> [![Table 1 of the paper: five sources with the number of samples, hours and sampling weight](/img/jepa/papers/g5-vjepa2-data.png)](/img/jepa/papers/g5-vjepa2-data.png)
>
> **What it says:** the set VideoMix22M joins four video sources and one picture set. Each source has a "source-specific sampling probability".
>
> **What it means:** read the last two columns against each other. SSv2 holds 168 hours and gets a weight of 0.056. YT-Temporal-1B holds 1.6 million hours and gets 0.188. An hour of SSv2 is therefore used thousands of times more often. The weights, and not the hours, say what the model learns from.

We can turn the weights into hours. The main phase has 240,000 steps with 3,072 clips of 4 seconds. The last phase has 12,000 steps with clips of 16 seconds:

$$
\frac{240{,}000 \times 3072 \times 4}{3600} + \frac{12{,}000 \times 3072 \times 16}{3600} = 819{,}200 + 163{,}840 = 983{,}040 \ \text{hours}
$$

We assume that the weights are shares of the clips, and that every clip has its full length in both phases. This is **our estimate**, and the paper does not print it. If the still pictures stay short in the last phase, the sum is 952,000.

{{FIG:g5_hours|Above: what the sources hold, from Table 1. Below: what the training shows, by our estimate.}}

| Source | It holds | Shown in training | Shown, against what it holds |
|---|---|---|---|
| SSv2, hands and objects | 168 h | 55,000 h | 328 times |
| Kinetics, human actions | 614 h | 185,000 h | 301 times |
| HowTo100M, how-to films | 134,000 h | 313,000 h | 2.3 times |
| YT-Temporal-1B, mixed web films | 1,600,000 h | 185,000 h | 12% |
| ImageNet, still pictures | no hours | 246,000 h | each picture as a 16-frame clip |

These are lengths and not a list of films: some scenes come up often, others never. For YT-Temporal-1B the text of the paper says 1.4 million hours, and the table 1.6.

The large web source was also **curated**. The authors cut it into 316 million scenes, grouped them by content, and kept the groups that lie close to a few chosen sets. That left 115 million scenes, some of them counted twice. On a ViT-L this gave +1.4 points on average against the raw source. So more hours alone were not the recipe: the choice of hours mattered too.

The paper does not say how many *hours* were left after this step. It is one more reason not to lean on the million.

## Where is a token? 3D-RoPE by hand

V-JEPA added a fixed code for the place to each token. In V-JEPA 2 the place is a **rotation** inside attention, as in [RoPE](attention-rope.md). Attention compares a query with a key. RoPE turns both by an angle that grows with the position. So for the same two vectors, the product depends only on the *difference* of their positions.

A video token has three positions: time $$t$$, row $$r$$ and column $$c$$. So the numbers of a vector are split into three groups. The first is turned by the time, the second by the row, the third by the column. In one group, a pair of numbers $$(a, b)$$ at position $$p$$ becomes:

$$
\begin{pmatrix} a' \\ b' \end{pmatrix} = \begin{pmatrix} \cos \omega p & -\sin \omega p \\ \sin \omega p & \cos \omega p \end{pmatrix} \begin{pmatrix} a \\ b \end{pmatrix}
$$

$$\omega$$ is the angle for one step. A real group has many pairs, and each pair has its own $$\omega$$, some fast and some slow. Call the matrix $$R(\omega p)$$. For a query $$q$$ at position $$p$$ and a key $$k$$ at position $$m$$, one line shows why this works:

$$
\big(R(\omega p)\, q\big)^\top \big(R(\omega m)\, k\big) = q^\top R\big(\omega (m - p)\big)\, k
$$

Turning back by $$p$$ and forward by $$m$$ is one turn by $$m - p$$. Move both by the same step, and nothing changes.

**By hand.** Take six numbers, one pair for each axis, and 36° for each step. Query and key both start as $$(1, 0,\; 1, 0,\; 1, 0)$$. Each pair then adds the cosine of its difference in angle:

$$
q \cdot k = \cos(36^\circ \Delta t) + \cos(36^\circ \Delta r) + \cos(36^\circ \Delta c)
$$

- Same place: $$1 + 1 + 1 = 3$$.
- Query at $$(1, 4, 3)$$ and key at $$(0, 4, 3)$$, one step earlier: $$0.809 + 1 + 1 = 2.809$$.
- Query at $$(6, 9, 2)$$ and key at $$(5, 9, 2)$$. Another place, the same difference: again $$2.809$$.
- Query at $$(1, 4, 3)$$ and key at $$(1, 4, 5)$$, two columns apart: $$1 + 1 + 0.309 = 2.309$$.

{{SCENE:jp_g5_rope|Blue is the query, orange the key. Move both in time and nothing changes. Move only the query, and the product falls until half a turn and then comes back.}}

Why does this help with video? "The same ball, one step later and one column to the right" looks the same everywhere in the clip. With rotations the network can learn this once. The authors report that it "helps stabilize training for the largest models". They give no table for it.

**The released code does something else.** In the largest model, a head has 64 numbers. The code gives 20 to each axis and leaves 4 unturned. A comment in the file admits "a subtle bug": the two numbers of a pair can get *different* angles. Then it is no rotation any more.

Take $$(1, 0)$$ as the first pair of query and key, both at position 1. Exact RoPE gives 1, as at position 0. The code gives $$\cos^2(1) + \sin^2(0.398) = 0.44$$. So in the real model, the product depends on the position too. The bug stays, because a repair would break the trained model. It works all the same.

## Cheap first, sharp at the end

A clip of 16 frames at 256 pixels has $$8 \times 16 \times 16 = 2048$$ tokens. A clip of 64 frames at 384 pixels has $$32 \times 24 \times 24 = 18{,}432$$, nine times as many. Attention compares every token with every other, so the cost grows even faster.

{{SK:g5_cool|Most steps use small clips. Only the last phase pays for long and sharp ones.}}

Training at full size from the first step would need about 60 GPU-years, the authors say. So they train on small clips and go to full size only at the end. In the first 12,000 steps the learning rate goes up. It stays constant for 228,000 steps. In the last 12,000 steps, the **cooldown**, the clips grow and the rate falls to almost nothing.

How much does the plan save? The text says a factor of 8.4. But look at the bars in Figure 5 of the same paper. They show about 7,300 days of one GPU against 21,900, a factor of **3**. The paper does not explain the difference.

The cooldown is worth a lot. On SSv2 the ViT-g rises from 75.1% to 76.5% with it, and on Kinetics-400 from 85.8% to 87.3%. Longer clips have a limit, however: 128 or 256 frames brought no more gain.

The slow copy became simpler too. It keeps a fixed 99.925% of itself in each step. At this pace, half of it is new after 924 steps, a fraction of one percent of the training.

## What the frozen encoder can do

Three sizes were released: ViT-L with 300 million weights, ViT-H with 600 million and ViT-g with 1 billion. All of them learn with the same small predictor of 22 million weights.

The table shows what the authors report, with an attentive probe of four layers, in June 2025:

| Frozen encoder | SSv2, motion | Kinetics-400 | ImageNet | Average of six |
|---|---|---|---|---|
| V-JEPA 2, g at 384 px | **77.3** | 87.3 | 85.1 | **88.2** |
| InternVideo2, 1B | 69.7 | **89.4** | 85.8 | 87.0 |
| PEcore, G | 55.4 | 88.5 | 87.6 | 82.3 |
| SigLIP 2, g | 49.9 | 87.3 | **88.0** | 81.1 |
| DINOv2, g | 50.7 | 83.6 | 86.1 | 81.1 |

The pattern of V-JEPA is still there: first on motion, behind on pictures. The gap on pictures is smaller now. The rivals learned from other data, and some of them from texts. So the authors compare them "at a system level" only. The table does not prove that one *method* is better.

### What will the cook do next?

One test fits this model better than all others. Epic-Kitchens-100 holds 100 hours of cooking, filmed from the head of the cook, in 45 kitchens. The film stops. One second later the next action begins. Which one is it, out of 3,568 pairs of verb and noun?

The score counts how often the right action is among five guesses, averaged over the classes. A system with 8 billion weights had reached 27.6. V-JEPA 2 reached **39.7**. The probe read the frozen encoder, and also what the predictor expects one second later.

It is tempting to say: the model foresees. The paper's own check says otherwise. The encoder alone gives 39.1, the predictor alone 20.2. So nearly all of the score comes from seeing well what is going on now.

> [!WARNING] The code and the paper disagree on this test
> The paper stops the film one second before the action *starts*. The released code, with its default settings, stops it one second before the action *ends*. If the action lasts longer than a second, the model has already seen a part of it. In a [public report](https://github.com/facebookresearch/vjepa2/issues/173), an outside user ran the released probe and got 37.9 with the default and 13.5 with the strict rule. That probe was trained with the loose rule, so 13.5 may be too low.
>
> We checked the lines of the code but did not repeat the run. On 2 January 2027 the authors had not answered there. Nobody outside knows which rule gave 39.7.

### With a language model on top

Freeze the encoder and connect it to a language model. Now you can ask questions about a film. With the same language model and the same training data, V-JEPA 2 gave an average of 52.3 over the question sets. Three encoders for pictures gave 45.7 to 49.1. So an encoder that never saw a word during its own training can serve a talking system. The authors believe they are the first to show this with a *video* encoder.

A second experiment took another language model and five times more data. It set the best score among systems of its size on PerceptionTest, 84.0 against 82.7. On other sets it lost, such as MVBench with 73.5 against 77.1. How the two parts are joined is the subject of [the page on vision and language](jepa-vision-and-language.md).

## Same model, two judges

Now look at DINOv2 in the table: 50.7% on SSv2. Two months later, in August 2025, the DINOv3 paper tested the same frozen models on the same test.

> [!PAPER] Siméoni et al. (2025), DINOv3 · Table 6 · page 23
> [![Table 6 of the DINOv3 paper with video classification results. On SSv2, V-JEPA 2 has 73.8 and DINOv2 67.4 with a single clip](/img/jepa/papers/g5-dinov3-video.png)](/img/jepa/papers/g5-dinov3-video.png)
>
> **What it says:** with one clip for each video ("Single"), DINOv2 reaches 67.4% on SSv2 and V-JEPA 2 73.8%. With several clips ("TTA") it is 68.4% and 75.4%.
>
> **What it means:** the first paper used several clips too, so compare with the second pair. V-JEPA 2 is still first, and just where its own paper put it at this size, 75.3%. But DINOv2 is **18 points** higher. Nobody retrained DINOv2 in between. Only the exam on top of it changed.
>
> Look also at the last columns. On Kinetics-400, V-JEPA 2 has the lowest score in this table with a single clip.

{{FIG:g5_judges|The same frozen encoders and the same test, in two papers. SSv2 accuracy with several clips of each video, V-JEPA 2 at 256 pixels.}}

What is different about the exam? DINOv2 reads every frame alone, so its tokens carry no time. In the DINOv3 paper, the probe itself is told the time and the place of each token. So it can put the frames in order. It is also one layer deeper, and it takes its frames in another way. So the probe can learn motion, even if the encoder did not.

Both exams are honest, but they ask different things:

- "What does the encoder **know** about motion?" Then the probe should add nothing, and 50.7% is a fair mark.
- "What can I **build** on this encoder?" Then a good probe is allowed, and 68.4% is a fair mark.

The later paper on V-JEPA 2.1 names this difference in the probes. We know of no test that changes only this. So we call it the likely one.

The lesson goes beyond JEPA. "25 points ahead of DINOv2" and "7 points ahead of DINOv2" are both true. A number for a frozen encoder is always a number for a pair: the encoder and its probe.

## Where it stops

- **Details.** Ask one patch what it shows, and V-JEPA 2 knows surprisingly little. [The next page](jepa-v-jepa-2-1.md) begins there.
- **One guess.** As before, the predictor gives one answer for each hole, even if several are possible.
- **Single changes.** The four steps were added one on top of the other. The paper does not show what each would give alone.
- **Cost.** The saving starts from 60 GPU-years. By the paper's own bars, about 20 are left. That is a training for few laboratories.

## Summary

- Four changes of scale gave four points: 84.2 to 88.2 on the average of six frozen tests.
- The sources hold more than a million hours. By our estimate, the training shows 0.98 million hours of clips, a quarter of them still pictures.
- 3D-RoPE turns one third of the numbers by time, one by row and one by column. In exact RoPE the product depends only on differences. The released code breaks this a little.
- Small clips first and large ones at the end save computing. The text of the paper says 8.4 times, its figure 3 times.
- In June 2025 V-JEPA 2 led on motion, with 77.3% on SSv2. Its 39.7 for the next action in a kitchen has an open question about the test.
- DINOv2 has 50.7% on SSv2 in one paper and 68.4% in another. Always ask which probe was used.

A frozen score says what a *clip* means. What does a single *patch* know? [V-JEPA 2.1](jepa-v-jepa-2-1.md) asks, and the first answer is a surprise.

## References

- M. Assran et al., [V-JEPA 2: Self-Supervised Video Models Enable Understanding, Prediction and Planning](https://arxiv.org/abs/2506.09985), 2025. Tables 1, 4 to 9, 11, 12, 14 and 20, Figures 2, 3 and 5.
- [The code of V-JEPA 2](https://github.com/facebookresearch/vjepa2), file `src/models/utils/modules.py`, for 3D-RoPE, and `evals/action_anticipation_frozen/` for the kitchen test.
- O. Siméoni et al., [DINOv3](https://arxiv.org/abs/2508.10104), 2025. Table 6 and Appendix D.6.
- L. Mur-Labadia et al., [V-JEPA 2.1](https://arxiv.org/abs/2603.14482), preprint, March 2026. Page 19, on the two probes.
- J. Su et al., [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864), 2021.

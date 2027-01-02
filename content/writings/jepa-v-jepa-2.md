---
title: "V-JEPA 2: What a Million Hours of Video Buys"
description: "V-JEPA 2 step by step: what its million hours really hold, 3D-RoPE by hand, four changes that raised the score, and why two papers disagree on a rival."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
motif: waves
accent: "#4fd1a1"
series_part: 18
---

"Trained on more than one million hours of video." Say it slowly. That is 114 years of film, day and night.

In June 2025 this was the headline of **V-JEPA 2**. The data set does hold such an amount. But how much of it did the model see? The paper gives the number of steps, the size of a batch and the length of a clip. Multiply them, and you get about **0.98 million** hours of clips.

A quarter of these are still pictures that are repeated to look like film. And 313,000 hours come from a source that holds only 134,000. That is more than twice its whole length.

The headline is not false. It describes the shelf and not the reading. So let us look at what was read, and at what it was good for.

> [!TIP] The whole idea in one minute
> V-JEPA 2 keeps the game of [V-JEPA](jepa-v-jepa.md): hide tubes of a clip, guess their embeddings, use an L1 loss and a slow copy. What changed is the scale: data, model, training time and clip size. The average of six frozen tests rose from 84.2 to 88.2. The model is strong on motion. But its lead depends on the exam: in another paper, the same rival got 18 points more than in this one.

## Four changes, four points

<figure class="fig sketch"><svg viewBox="0 0 600 372" role="img" aria-label="Four steps from V-JEPA to V-JEPA 2, as the average of six tests. 84.2 at the start, 85.2 with more data, 86.7 with a larger model, 87.5 with longer training, 88.2 with more pixels."><path class="sk-f1" d="M28 242L108 242Q120 242 120 254L120 264Q120 276 108 276L28 276Q16 276 16 264L16 254Q16 242 28 242Z"/><path class="sk-l1" d="M25.8 240.6 C45.9 242.8, 60.1 242.5, 106.3 240.6 M27.4 241.8 C54.9 242.7, 84.6 242.7, 107.9 241.2 M108 242 C115.1 240.6, 119.7 245.7, 120.5 255.7 M108.7 242.6 C118.4 241.5, 120.5 245.7, 120.7 256.2 M120 254.9 C120.3 258, 120.6 260.3, 119.8 265 M119.6 254.1 C119.6 256.9, 120.2 259, 120.2 264.4 M120 264 C118.6 271.7, 115.1 275.9, 106.7 278.2 M121.3 264.6 C118.9 270.7, 113.5 277, 105.7 273.7 M108.2 275.5 C79.8 277.3, 48 275.6, 30.2 277.3 M107 277 C89.1 275.7, 68.9 276.1, 29 275.8 M28 276 C21.6 277.8, 18 271.5, 14.3 262.6 M29.5 274.3 C20.5 278.1, 15 273.1, 18.3 265.2 M15.8 264.8 C17.1 259.8, 16.8 258.3, 16.2 254.7 M15.7 263.5 C15.7 259.9, 16 256.7, 16.2 254.3 M16 254 C16.7 247.7, 20.5 240.4, 29.3 240 M16.8 255.6 C17.5 245.3, 20.8 242.8, 29.6 243.7 M28 242 C28 242, 28 242, 28 242 M28 242 C28 242, 28 242, 28 242"/><text class="sk-t sk-c1 sk-b" x="68" y="230" font-size="22" text-anchor="middle">84.2</text><text class="sk-t sk-b" x="68" y="302" font-size="20" text-anchor="middle">start</text><text class="sk-t" x="68" y="330" font-size="20" text-anchor="middle">2M videos</text><text class="sk-t" x="68" y="355.6" font-size="20" text-anchor="middle">ViT-L</text><path class="sk-f3" d="M144 200L224 200Q236 200 236 212L236 264Q236 276 224 276L144 276Q132 276 132 264L132 212Q132 200 144 200Z"/><path class="sk-l3" d="M144.9 201.9 C159.4 198.6, 177.7 199.5, 223.6 201.3 M143.8 199 C174.2 199, 203 200.6, 224.4 198.9 M224 200 C233.8 198.1, 236 202.7, 236.9 210.5 M223.8 200.4 C230.8 201.2, 234.8 204.7, 237.1 213.4 M236.3 210.1 C234.7 224.9, 236 237.3, 234 266 M236.3 212.3 C236.2 223.9, 235.4 234, 235 263.9 M236 264 C236.7 270, 230.6 278.1, 222.8 275.7 M237.1 262.5 C237.3 272.3, 231.7 276.1, 223.9 278 M222.6 276.4 C193.1 275.5, 161 277.3, 146.2 277.7 M224.6 277 C202.5 276.5, 178.8 276.1, 144 275.9 M144 276 C138.1 275.9, 134 269.9, 133.5 262.1 M142.3 274.4 C136.9 277.3, 131.9 272.9, 130.6 262.8 M130.6 262.5 C131.9 249.6, 132.7 232.8, 132.8 213.8 M132.2 263.5 C131.9 249, 131.2 235, 131.9 211.2 M132 212 C133.1 201.8, 137.6 199.1, 142.6 199.9 M133.2 212.9 C133.4 202.1, 135.1 198.4, 144 199.5 M144 200 C144 200, 144 200, 144 200 M144 200 C144 200, 144 200, 144 200"/><text class="sk-t sk-c3 sk-b" x="184" y="188" font-size="22" text-anchor="middle">85.2</text><text class="sk-t sk-b" x="184" y="302" font-size="20" text-anchor="middle">data</text><text class="sk-t" x="184" y="330" font-size="20" text-anchor="middle">22M</text><text class="sk-t" x="184" y="355.6" font-size="20" text-anchor="middle">samples</text><text class="sk-t" x="184" y="226" font-size="20" text-anchor="middle">+1.0</text><path class="sk-f3" d="M260 137L340 137Q352 137 352 149L352 264Q352 276 340 276L260 276Q248 276 248 264L248 149Q248 137 260 137Z"/><path class="sk-l3" d="M259.7 137.7 C277.2 135.5, 290.9 137.7, 340.9 136.5 M260.2 137.4 C291.3 136.4, 323.6 137.3, 340.9 137.9 M340 137 C348.1 139, 352.3 143.1, 353.3 148.7 M339 137.1 C348.2 134.9, 354.1 142.7, 353.6 149.7 M352.6 147.7 C353.8 190.6, 351.4 234.5, 352.8 266 M351 149.5 C351.3 192.3, 350.7 235.9, 351.9 262.9 M352 264 C350.3 272.8, 346.2 275.8, 338.9 277.6 M353 264.8 C350.6 273.9, 349.9 275.2, 342.1 277.3 M341.5 277.3 C322.4 275.8, 305.9 276.8, 262.2 273.8 M340 277 C316 275.2, 290.9 276.1, 259.1 276.1 M260 276 C250.3 274, 250 272.6, 248.4 266 M259.4 274.4 C253.4 276.5, 248.8 272.7, 248.1 265.5 M249.9 263.7 C244.9 233.6, 246.9 206.4, 249.2 146.9 M248.9 264.2 C248.5 219.1, 248.9 174.3, 247.5 149.1 M248 149 C249.5 139.4, 250.2 136.8, 260.4 138.8 M249.7 149.2 C249.2 143, 254.5 138.1, 258.4 139.2 M260 137 C260 137, 260 137, 260 137 M260 137 C260 137, 260 137, 260 137"/><text class="sk-t sk-c3 sk-b" x="300" y="125" font-size="22" text-anchor="middle">86.7</text><text class="sk-t sk-b" x="300" y="302" font-size="20" text-anchor="middle">model</text><text class="sk-t" x="300" y="330" font-size="20" text-anchor="middle">300M to</text><text class="sk-t" x="300" y="355.6" font-size="20" text-anchor="middle">1 billion</text><text class="sk-t" x="300" y="163" font-size="20" text-anchor="middle">+1.5</text><path class="sk-f3" d="M376 103.40000000000012L456 103.40000000000012Q468 103.40000000000012 468 115.40000000000012L468 264Q468 276 456 276L376 276Q364 276 364 264L364 115.40000000000012Q364 103.40000000000012 376 103.40000000000012Z"/><path class="sk-l3" d="M374.4 103 C390.7 106.2, 408.4 105.2, 453.9 105.5 M376.6 103 C392.4 103.2, 410 103.5, 455.1 104 M456 103.4 C462.4 104.9, 468.6 108.5, 469.7 116.2 M454.1 103.3 C465.7 103, 468.4 105.1, 470 115.3 M468.9 114.6 C464.5 157.6, 467.2 205.1, 467.1 266 M468 116 C467.1 164.1, 468.9 213.1, 468.7 264.2 M468 264 C468.3 271.2, 466.1 278, 455 275 M468.9 262.7 C468.9 270.5, 463 274.2, 455.2 276.7 M455.9 278.1 C435.8 274, 418.9 274.1, 378.2 274.3 M455.3 277 C429.4 276.1, 400.9 276.1, 376.3 276.2 M376 276 C366.8 276.4, 365.9 271, 363.2 265.5 M376.6 274.5 C369.8 275.7, 365.8 272.5, 365.5 263.2 M364.9 264.8 C366.1 233.3, 364.9 198.1, 365.6 113.8 M363.4 264.8 C365.6 219.7, 364.8 174.8, 363 116.4 M364 115.4 C366 106.4, 367.2 103.9, 378.2 102.7 M366.1 114.9 C365.1 108.2, 368.8 102.1, 377.9 103.3 M376 103.4 C376 103.4, 376 103.4, 376 103.4 M376 103.4 C376 103.4, 376 103.4, 376 103.4"/><text class="sk-t sk-c3 sk-b" x="416" y="91.40000000000012" font-size="22" text-anchor="middle">87.5</text><text class="sk-t sk-b" x="416" y="302" font-size="20" text-anchor="middle">time</text><text class="sk-t" x="416" y="330" font-size="20" text-anchor="middle">90k to</text><text class="sk-t" x="416" y="355.6" font-size="20" text-anchor="middle">252k steps</text><text class="sk-t" x="416" y="129.40000000000012" font-size="20" text-anchor="middle">+0.8</text><path class="sk-f3" d="M492 74L572 74Q584 74 584 86L584 264Q584 276 572 276L492 276Q480 276 480 264L480 86Q480 74 492 74Z"/><path class="sk-l3" d="M493.6 72.5 C508.5 74.6, 526 74.8, 571.2 74.3 M493 75 C511.7 74.3, 530.6 74, 571.6 74.3 M572 74 C581.1 75, 584.8 78.1, 586 88 M573.7 73.7 C578 75.3, 582.6 76.7, 586.5 85.1 M585.2 85.8 C582.8 127.5, 581.9 168.6, 585.9 265.9 M585 86.8 C585.9 135.8, 585.7 185.7, 583.3 263.2 M584 264 C581.9 274, 581.7 275.8, 571.2 276.9 M584.7 265 C582.3 272.1, 581.1 278.4, 573.4 276 M570.4 274.6 C549.1 278.7, 531.8 277.9, 494.2 274.8 M572.9 277 C540.7 277, 510.8 276.1, 491.3 276.3 M492 276 C483.4 274.5, 481.9 273.7, 478 264.9 M493.7 274.6 C486.2 274.9, 477.7 272.3, 477.8 265.8 M479.9 266 C479.4 196.3, 479.4 129.6, 482 84.9 M480.2 263.2 C480.8 227.3, 480.9 189, 480.8 85.7 M480 86 C478 77.5, 484.2 75.2, 491.5 75.2 M478.1 84.8 C480.9 77.6, 483.1 75.3, 492.3 71.7 M492 74 C492 74, 492 74, 492 74 M492 74 C492 74, 492 74, 492 74"/><text class="sk-t sk-c3 sk-b" x="532" y="62" font-size="22" text-anchor="middle">88.2</text><text class="sk-t sk-b" x="532" y="302" font-size="20" text-anchor="middle">clip</text><text class="sk-t" x="532" y="330" font-size="20" text-anchor="middle">384 px</text><text class="sk-t" x="532" y="355.6" font-size="20" text-anchor="middle">64 frames</text><text class="sk-t" x="532" y="100" font-size="20" text-anchor="middle">+0.7</text></svg><figcaption>The average of six tests with a frozen encoder, after each change. The bars start at 83.4 and not at 0, so the steps look large. Numbers from the V-JEPA 2 paper, Figure 3 and the text around it.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 248" role="img" aria-label="Two bars. Of the 1.73 million hours that the sources hold, YT-Temporal-1B has 92 percent and HowTo100M 8 percent. Of the 0.98 million hours of clips shown in training, by our estimate, YT-Temporal-1B has 19 percent, HowTo100M 32, Kinetics 19, Something-Something 6 and still pictures of ImageNet 25."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="14.0" y="22.0" text-anchor="start">hours that the sources hold: 1.73 million</text><g class="mark"><title>YT-Temporal-1B: 1,600,000 hours</title><rect class="s1" x="14.0" y="34" width="636.2" height="44" rx="3"/></g><text class="t-val" x="333.1" y="96.0" text-anchor="middle">92%</text><g class="mark"><title>HowTo100M: 134,000 hours</title><rect class="s3" x="652.2" y="34" width="51.5" height="44" rx="3"/></g><text class="t-val" x="679.0" y="96.0" text-anchor="middle">8%</text><g class="mark"><title>Kinetics: 614 hours</title><rect class="s2" x="705.7" y="34" width="1.2" height="44" rx="3"/></g><text class="t-title" x="14.0" y="126.0" text-anchor="start">hours of clips shown in training: 0.98 million (our estimate)</text><g class="mark"><title>YT-Temporal-1B: 184,812 hours</title><rect class="s1" x="14.0" y="138" width="128.1" height="44" rx="3"/></g><text class="t-val" x="79.0" y="200.0" text-anchor="middle">19%</text><g class="mark"><title>HowTo100M: 312,607 hours</title><rect class="s3" x="144.1" y="138" width="218.1" height="44" rx="3"/></g><text class="t-val" x="254.1" y="200.0" text-anchor="middle">32%</text><g class="mark"><title>Kinetics: 184,812 hours</title><rect class="s2" x="364.2" y="138" width="128.1" height="44" rx="3"/></g><text class="t-val" x="429.2" y="200.0" text-anchor="middle">19%</text><g class="mark"><title>SSv2: 55,050 hours</title><rect class="s4" x="494.2" y="138" width="36.8" height="44" rx="3"/></g><text class="t-val" x="513.6" y="200.0" text-anchor="middle">6%</text><g class="mark"><title>ImageNet, still: 245,760 hours</title><rect class="box" x="533.0" y="138" width="171.0" height="44" rx="3"/></g><text class="t-val" x="619.5" y="200.0" text-anchor="middle">25%</text><rect class="s1" x="14" y="226" width="11" height="11" rx="2"/><text class="t-note" x="31.0" y="236.0" text-anchor="start">YT-Temp.-1B</text><rect class="s3" x="156" y="226" width="11" height="11" rx="2"/><text class="t-note" x="173.0" y="236.0" text-anchor="start">HowTo100M</text><rect class="s2" x="298" y="226" width="11" height="11" rx="2"/><text class="t-note" x="315.0" y="236.0" text-anchor="start">Kinetics</text><rect class="s4" x="440" y="226" width="11" height="11" rx="2"/><text class="t-note" x="457.0" y="236.0" text-anchor="start">SSv2</text><rect class="box" x="582" y="226" width="11" height="11" rx="2"/><text class="t-note" x="599.0" y="236.0" text-anchor="start">ImageNet (still)</text></svg><figcaption>Above: what the sources hold, from Table 1. Below: what the training shows, by our estimate.</figcaption></figure>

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

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g5_rope"></div><figcaption>Blue is the query, orange the key. Move both in time and nothing changes. Move only the query, and the product falls until half a turn and then comes back.</figcaption></figure>

Why does this help with video? "The same ball, one step later and one column to the right" looks the same everywhere in the clip. With rotations the network can learn this once. The authors report that it "helps stabilize training for the largest models". They give no table for it.

**The released code does something else.** In the largest model, a head has 64 numbers. The code gives 20 to each axis and leaves 4 unturned. A comment in the file admits "a subtle bug": the two numbers of a pair can get *different* angles. Then it is no rotation any more.

Take $$(1, 0)$$ as the first pair of query and key, both at position 1. Exact RoPE gives 1, as at position 0. The code gives $$\cos^2(1) + \sin^2(0.398) = 0.44$$. So in the real model, the product depends on the position too. The bug stays, because a repair would break the trained model. It works all the same.

## Cheap first, sharp at the end

A clip of 16 frames at 256 pixels has $$8 \times 16 \times 16 = 2048$$ tokens. A clip of 64 frames at 384 pixels has $$32 \times 24 \times 24 = 18{,}432$$, nine times as many. Attention compares every token with every other, so the cost grows even faster.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="The training in two phases. 240,000 steps with clips of 4 seconds at 256 pixels, 2,048 tokens each. Then 12,000 steps with clips of 16 seconds at 384 pixels, 18,432 tokens each, nine times as many."><path class="sk-f1" d="M26 64L374 64Q386 64 386 76L386 172Q386 184 374 184L26 184Q14 184 14 172L14 76Q14 64 26 64Z"/><path class="sk-l1" d="M24.6 63.1 C96.9 65.8, 165.3 65.7, 372.9 63.1 M25.6 63.9 C146.9 66.7, 269.7 66.7, 374 63.5 M374 64 C381.1 62.6, 385.7 67.7, 386.5 77.7 M374.7 64.6 C384.4 63.5, 386.5 67.7, 386.7 78.2 M386 77.9 C386.9 107.5, 387.5 135.4, 385.6 174 M385.3 76.1 C384.4 102.2, 385.7 126.8, 386.4 172.9 M386 172 C384.6 179.7, 381.1 183.9, 372.7 186.2 M387.3 172.6 C384.9 178.7, 379.5 185, 371.7 181.7 M374.1 183.7 C247.6 186.3, 118.9 185.2, 27.4 184.8 M373.3 184.7 C290 183.1, 205.2 183.3, 26.6 183.9 M26 184 C19.6 185.8, 16 179.5, 12.3 170.6 M27.5 182.3 C18.5 186.1, 13 181.1, 16.3 173.2 M13.6 173.7 C16.1 138.4, 15.6 110.2, 14.4 77.3 M13.5 170.9 C12.8 135.7, 13.3 101.2, 14.3 76.6 M14 76 C14.7 69.7, 18.5 62.4, 27.3 62 M14.8 77.6 C15.5 67.3, 18.8 64.8, 27.6 65.7 M26 64 C26 64, 26 64, 26 64 M26 64 C26 64, 26 64, 26 64"/><text class="sk-t sk-b" x="200" y="105.2" font-size="20" text-anchor="middle">240,000 steps</text><text class="sk-t" x="200" y="130.8" font-size="20" text-anchor="middle">4 seconds, 256 × 256 pixels</text><text class="sk-t" x="200" y="156.4" font-size="20" text-anchor="middle">8 × 16 × 16 = 2,048 tokens</text><path class="sk-l0 sk-thick" d="M392.9 125.9 C397 123, 404.9 123.9, 419.6 125.3 M391.8 123 C403 123.3, 412.4 124.9, 420.4 122.9"/><path class="sk-l0" d="M419.9 124.3 C418.2 124.7, 415.2 126.8, 409.2 130.5 M420.1 124.1 C415.6 126.4, 411.6 129.3, 409.2 131"/><path class="sk-l0" d="M419.4 123.9 C417.3 123.2, 415.7 121.5, 408.1 118 M420.2 123.9 C417.4 122.2, 415.2 120.9, 408.5 117.5"/><path class="sk-f2" d="M438 44L576 44Q588 44 588 56L588 192Q588 204 576 204L438 204Q426 204 426 192L426 56Q426 44 438 44Z"/><path class="sk-l2" d="M439.6 42.5 C466.1 44.5, 495.2 44.6, 575.2 44.3 M439 45 C471.3 43.7, 503.9 43.4, 575.6 44.3 M576 44 C585.1 45, 588.8 48.1, 590 58 M577.7 43.7 C582 45.3, 586.6 46.7, 590.5 55.1 M589.2 55.8 C587.2 88, 586.3 119.5, 589.9 193.9 M589 56.8 C589.4 94.1, 589.2 132.3, 587.3 191.2 M588 192 C585.9 202, 585.7 203.8, 575.2 204.9 M588.7 193 C586.3 200.1, 585.1 206.4, 577.4 204 M574.4 202.6 C538 207.5, 505.7 206.7, 440.2 202.8 M576.9 205 C522.6 205.1, 470.7 204.1, 437.3 204.3 M438 204 C429.4 202.5, 427.9 201.7, 424 192.9 M439.7 202.6 C432.2 202.9, 423.7 200.3, 423.8 193.8 M425.9 194 C425.3 140.2, 425.3 89.4, 428 54.9 M426.2 191.2 C426.4 164.1, 426.5 134.7, 426.8 55.7 M426 56 C424 47.5, 430.2 45.2, 437.5 45.2 M424.1 54.8 C426.9 47.6, 429.1 45.3, 438.3 41.7 M438 44 C438 44, 438 44, 438 44 M438 44 C438 44, 438 44, 438 44"/><text class="sk-t sk-b" x="507" y="92.4" font-size="20" text-anchor="middle">12,000 steps</text><text class="sk-t" x="507" y="118" font-size="20" text-anchor="middle">16 s, 384 px</text><text class="sk-t" x="507" y="143.6" font-size="20" text-anchor="middle">32 × 24 × 24</text><text class="sk-t" x="507" y="169.2" font-size="20" text-anchor="middle">= 18,432</text><text class="sk-t sk-c1 sk-b" x="200" y="42" font-size="20" text-anchor="middle">cheap and long</text><text class="sk-t sk-c2 sk-b" x="507" y="26" font-size="20" text-anchor="middle">dear and short</text><path class="sk-l0 sk-thick" d="M19.5 290.1 C26.4 281.1, 30.6 244.2, 60.7 235.1 C90.8 226.1, 146 235.5, 200 235.7 C254 235.8, 354 236.2, 384.6 236.2 M20.9 289.4 C27.9 280.6, 30.6 244.7, 60.4 235.9 C90.1 227.1, 145.3 236.3, 199.4 236.5 C253.5 236.7, 354.2 237.3, 385.1 237.2"/><path class="sk-l0 sk-thick" d="M384.6 235.6 C392.5 235.7, 407.7 230.5, 430.2 235.9 C452.7 241.4, 493.5 258.9, 519.6 268.3 C545.7 277.8, 575.5 288.9, 586.7 292.8 M383.8 234.6 C391.6 234.9, 407.1 231.7, 429.6 237.1 C452.1 242.4, 492.5 257.7, 518.8 266.7 C545.1 275.7, 576.1 287, 587.3 291.2"/><text class="sk-t" x="200" y="272" font-size="20" text-anchor="middle">learning rate: up, then constant</text><text class="sk-t" x="470" y="318" font-size="20" text-anchor="middle">down to almost 0</text></svg><figcaption>Most steps use small clips. Only the last phase pays for long and sharp ones.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 700 248" role="img" aria-label="Accuracy on Something-Something v2 measured by two papers. V-JEPA 2: 75.3 and 75.4. PEcore: 55.4 and 70.4. DINOv2: 50.7 and 68.4. SigLIP 2: 49.9 and 70.2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="s3" x="190" y="12" width="11" height="11" rx="2"/><text class="t-note" x="207.0" y="22.0" text-anchor="start">judge 1: the V-JEPA 2 paper</text><rect class="s1" x="440" y="12" width="11" height="11" rx="2"/><text class="t-note" x="457.0" y="22.0" text-anchor="start">judge 2: the DINOv3 paper</text><text class="t-note" x="178.0" y="65.0" text-anchor="end">V-JEPA 2, g</text><g class="mark"><title>V-JEPA 2, g, judge 1: the V-JEPA 2 paper: 75.3%</title><path class="s3" d="M190,42H517.3199999999999Q521.3199999999999,42 521.3199999999999,46V53Q521.3199999999999,57 517.3199999999999,57H190Z"/></g><text class="t-val" x="529.3" y="54.0" text-anchor="start">75.3%</text><g class="mark"><title>V-JEPA 2, g, judge 2: the DINOv3 paper: 75.4%</title><path class="s1" d="M190,60H517.76Q521.76,60 521.76,64V71Q521.76,75 517.76,75H190Z"/></g><text class="t-val" x="529.8" y="72.0" text-anchor="start">75.4%</text><text class="t-note" x="178.0" y="115.0" text-anchor="end">PEcore, G</text><g class="mark"><title>PEcore, G, judge 1: the V-JEPA 2 paper: 55.4%</title><path class="s3" d="M190,92H429.76Q433.76,92 433.76,96V103Q433.76,107 429.76,107H190Z"/></g><text class="t-val" x="441.8" y="104.0" text-anchor="start">55.4%</text><g class="mark"><title>PEcore, G, judge 2: the DINOv3 paper: 70.4%</title><path class="s1" d="M190,110H495.76000000000005Q499.76000000000005,110 499.76000000000005,114V121Q499.76000000000005,125 495.76000000000005,125H190Z"/></g><text class="t-val" x="507.8" y="122.0" text-anchor="start">70.4%</text><text class="t-note" x="178.0" y="165.0" text-anchor="end">DINOv2, g</text><g class="mark"><title>DINOv2, g, judge 1: the V-JEPA 2 paper: 50.7%</title><path class="s3" d="M190,142H409.08000000000004Q413.08000000000004,142 413.08000000000004,146V153Q413.08000000000004,157 409.08000000000004,157H190Z"/></g><text class="t-val" x="421.1" y="154.0" text-anchor="start">50.7%</text><g class="mark"><title>DINOv2, g, judge 2: the DINOv3 paper: 68.4%</title><path class="s1" d="M190,160H486.96000000000004Q490.96000000000004,160 490.96000000000004,164V171Q490.96000000000004,175 486.96000000000004,175H190Z"/></g><text class="t-val" x="499.0" y="172.0" text-anchor="start">68.4%</text><text class="t-note" x="178.0" y="215.0" text-anchor="end">SigLIP 2, g</text><g class="mark"><title>SigLIP 2, g, judge 1: the V-JEPA 2 paper: 49.9%</title><path class="s3" d="M190,192H405.56Q409.56,192 409.56,196V203Q409.56,207 405.56,207H190Z"/></g><text class="t-val" x="417.6" y="204.0" text-anchor="start">49.9%</text><g class="mark"><title>SigLIP 2, g, judge 2: the DINOv3 paper: 70.2%</title><path class="s1" d="M190,210H494.88Q498.88,210 498.88,214V221Q498.88,225 494.88,225H190Z"/></g><text class="t-val" x="506.9" y="222.0" text-anchor="start">70.2%</text><line class="axis" x1="190" y1="36" x2="190" y2="236"/></svg><figcaption>The same frozen encoders and the same test, in two papers. SSv2 accuracy with several clips of each video, V-JEPA 2 at 256 pixels.</figcaption></figure>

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

---
title: "Right Mask, Wrong Rank: The Exam in Small"
description: "On our 40 objects, SAM had a good mask for most of them but often put another one first. We measure that gap, read what people say about the masks, and add points one by one."
part: 5.2
covers: "§7.1 (Results), Figure 9, Appendix D.1, Appendix E"
date: 2026-10-17
tags: [sam, segmentation, evaluation, zero-shot, computer-vision]
---

You show a photo of a stop sign and click in its middle. The model answers with the letter O. It is a perfect cut-out of the letter O. But the answer sheet says "stop sign", so the mark is 0.05 out of 1.

Is the model wrong? This page gives the exam of Segment Anything to the real SAM in a small version, with one click for each of 40 objects. **When SAM gets a low score, did it not know the right mask, or did it only pick another one?**

The marks are IoUs: overlap divided by total area. The mean over all objects is the **mIoU**.

## Our small copy of the test

We cannot run the paper's 23 datasets. We built a small honest copy. The photos and masks come from COCO, a public dataset of everyday scenes with masks drawn by people. We read it from Hugging Face with no login. We took the first 16 pictures, and in each picture up to 4 objects at random, each with an area of at least 576 pixels:

```text
COCO panoptic val2017 (Hugging Face nielsr/coco-panoptic-val2017), the first 16 images
objects: 40 from 13 images (up to 4 per image, chosen at random, area >= 576 px = 24 x 24)
object size: smallest 664 px, median 7,343 px, largest 275,827 px
categories: person 14, chair 3, teddy bear 3, refrigerator 2, potted plant 2, tennis racket 2, backpack 2, tv 1, bear 1, book 1, stop sign 1, bed 1, skis 1, oven 1, baseball glove 1, bird 1, boat 1, handbag 1, cell phone 1
```

That is 40 objects. The datasets of the paper have from 546 to 11,953 masks each (Table 7). Our numbers can show the effects that the paper describes. They cannot rank SAM against other models, and the error of a mean over 40 objects is large. COCO is also not new to every model: RITM trained on it, and LVIS uses its photos. SAM never trained on it.

For each object, we clicked on [the point farthest from its edge](part-5-zero-shot-experiments.md), gave it to SAM ViT-H, and kept all three masks. Here are a few rows of the output:

```text
  # object            area       center  IoU mask 1  mask 2  mask 3   top oracle    1 pt
  1 tv              13,247    (54, 215)       0.025   0.026   0.951     3      3   0.951
  9 stop sign       16,446   (187, 149)       0.050   0.181   0.965     1      3   0.049
 35 cell phone       7,653   (335, 179)       0.012   0.062   0.936     1      3   0.012
mIoU over 40 objects, 1 center point: top-scored mask 0.601, oracle (best of 3) 0.789
the top-scored mask was also the best of the 3 for 17 of 40 objects
```

For the TV, SAM ranked mask 3 first, and mask 3 matches the TV (IoU 0.951). For the stop sign and the cell phone, SAM ranked mask 1 first: a small part. For the stop sign, it is the letter O under the click. Its IoU with the full object is 0.049 for the sign and 0.012 for the phone. Mask 3 was the whole object both times, with IoU 0.965 and 0.936.

## The oracle: best of three

> [!PAPER] · Figure 9 · page 9
> [![Figure 9 of the paper. (a) Horizontal bars: the IoU difference between SAM and RITM on each of 23 datasets, from +46.9 on PPDLS to -21.4 on GTEA, with light circles for the oracle further right. (b) Mean human ratings for 7 datasets: ground truth highest, then SAM, then single-output SAM, then RITM. (c) and (d) mIoU against the number of points, for center points and random points, for SAM, RITM, SimpleClick and FocalClick, with a cross for the SAM oracle at one point](/img/papers/sam/p5-figure9.png)](/img/papers/sam/p5-figure9.png)
>
> **What it says:** "(a) Mean IoU of SAM and the strongest single point segmenter, RITM." "Due to ambiguity, a single mask may not match ground truth; circles show 'oracle' results of the most relevant of SAM's 3 predictions." Panel (b) has ratings "from 1 (worst) to 10 (best)". "Low absolute mIoU at 1 point is the result of ambiguity."
>
> **What it means:**
>
> Panel (a) is the main result. Each bar is one dataset: SAM's mIoU minus RITM's mIoU, with one center point. The figure counts IoU from 0 to 100, so +10 means 0.10. Orange bars are wins for SAM, up to +46.9 on PPDLS, a dataset of plants seen from above. Blue bars are losses, down to −21.4 on GTEA, a dataset of hands in kitchen videos.
>
> The light circles at the end of each bar are the oracle. For every dataset, even GTEA, the circle is to the right of zero. So on each dataset, the best of SAM's three masks beats RITM on average. On some datasets, SAM often ranked another mask first. Panels (c) and (d) show more points, and panel (b) the human study. We take them one at a time.

> [!PAPER] · §7.1 · page 9
> [![The Results paragraph of 7.1: SAM is higher on 16 of the 23 datasets, by as much as 47 IoU, and with the oracle, SAM outperforms RITM on all datasets](/img/papers/sam/p5-71-results.png)](/img/papers/sam/p5-71-results.png)
>
> [![Appendix D.1: the oracle evaluates the predicted mask that best matches ground truth from amongst SAM's three predictions, which relaxes the requirement to guess the one right mask](/img/papers/sam/p5-d1-oracle.png)](/img/papers/sam/p5-d1-oracle.png)
>
> **What it says:** SAM gives "higher results on 16 of the 23 datasets, by as much as ∼47 IoU". The oracle takes "the most relevant of SAM's 3 masks", the one that "best matches ground truth". "With the oracle to perform ambiguity resolution, SAM outperforms RITM on all datasets." It relaxes "the requirement to guess the one right mask among several valid objects".
>
> **What it means:**
>
> "Oracle" is an old word for a voice that knows the answer. Here the oracle is allowed to look at the ground truth and pick the best of SAM's three masks. A real user does the same with their eyes: SAM shows three masks, and the user picks the one they meant.
>
> So the two numbers answer two questions. The top-scored mask answers "how good is SAM if nobody helps it choose?". The oracle answers "does SAM know the right mask at all?". The gap between them is large. It is the cost of picking the wrong one of the three, and ambiguity is its main reason.

The oracle score of one object is the best of three IoUs:

$$
\text{IoU}_{\text{oracle}} = \max_{k \in \{1, 2, 3\}} \text{IoU}(M_k, G), \qquad \text{IoU}_{\text{top}} = \text{IoU}(M_{k^*}, G), \quad k^* = \arg\max_k \hat{s}_k
$$

$$M_1, M_2, M_3$$ are SAM's three masks and $$\hat{s}_k$$ is SAM's own score for mask $$k$$, the [predicted IoU](sam-how-sam-learns.md). The top mask is the one with the highest score; the oracle mask is the one with the highest true IoU. They are the same mask only when SAM's own ranking agrees with the ground truth. For the stop sign, the three IoUs are 0.049, 0.181 and 0.965. SAM ranked mask 1 first, so the top IoU is 0.049 and the oracle IoU is 0.965. (The table above prints 0.050 in one column, because the script rounded that number twice.)

On our 40 objects, the oracle lifts the mIoU from 0.601 to 0.789. The top-scored mask was also the best mask for only 17 objects. The figure shows every object:

<figure class="fig"><svg viewBox="0 0 780 330" role="img" aria-label="IoU of SAM ViT-H for each of our 40 objects with one center point. Orange: the mask with the highest score. Green: the best of the three masks. The mean is 0.601 for the top-scored mask and 0.789 for the oracle."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="56" y1="284.0" x2="750" y2="284.0"/><text class="t-tick" x="48.0" y="288.0" text-anchor="end">0.00</text><line class="grid" x1="56" y1="220.5" x2="750" y2="220.5"/><text class="t-tick" x="48.0" y="224.5" text-anchor="end">0.25</text><line class="grid" x1="56" y1="157.0" x2="750" y2="157.0"/><text class="t-tick" x="48.0" y="161.0" text-anchor="end">0.50</text><line class="grid" x1="56" y1="93.5" x2="750" y2="93.5"/><text class="t-tick" x="48.0" y="97.5" text-anchor="end">0.75</text><line class="grid" x1="56" y1="30.0" x2="750" y2="30.0"/><text class="t-tick" x="48.0" y="34.0" text-anchor="end">1.00</text><line class="edge-dim" x1="64.7" y1="283.6" x2="64.7" y2="53.5"/><g class="mark"><title>person: top-scored 0.001, oracle 0.908</title><circle class="s3 ring" cx="64.7" cy="53.5" r="5"/><circle class="s2 ring" cx="64.7" cy="283.6" r="5"/></g><line class="edge-dim" x1="82.0" y1="280.9" x2="82.0" y2="46.3"/><g class="mark"><title>cell phone: top-scored 0.012, oracle 0.936</title><circle class="s3 ring" cx="82.0" cy="46.3" r="5"/><circle class="s2 ring" cx="82.0" cy="280.9" r="5"/></g><line class="edge-dim" x1="99.4" y1="277.8" x2="99.4" y2="159.4"/><g class="mark"><title>refrigerator: top-scored 0.025, oracle 0.490</title><circle class="s3 ring" cx="99.4" cy="159.4" r="5"/><circle class="s2 ring" cx="99.4" cy="277.8" r="5"/></g><line class="edge-dim" x1="116.7" y1="271.4" x2="116.7" y2="38.9"/><g class="mark"><title>stop sign: top-scored 0.049, oracle 0.965</title><circle class="s3 ring" cx="116.7" cy="38.9" r="5"/><circle class="s2 ring" cx="116.7" cy="271.4" r="5"/></g><line class="edge-dim" x1="134.1" y1="228.5" x2="134.1" y2="222.6"/><g class="mark"><title>skis: top-scored 0.219, oracle 0.242</title><circle class="s3 ring" cx="134.1" cy="222.6" r="5"/><circle class="s2 ring" cx="134.1" cy="228.5" r="5"/></g><line class="edge-dim" x1="151.4" y1="221.7" x2="151.4" y2="57.1"/><g class="mark"><title>person: top-scored 0.245, oracle 0.893</title><circle class="s3 ring" cx="151.4" cy="57.1" r="5"/><circle class="s2 ring" cx="151.4" cy="221.7" r="5"/></g><line class="edge-dim" x1="168.8" y1="218.2" x2="168.8" y2="112.8"/><g class="mark"><title>person: top-scored 0.259, oracle 0.674</title><circle class="s3 ring" cx="168.8" cy="112.8" r="5"/><circle class="s2 ring" cx="168.8" cy="218.2" r="5"/></g><line class="edge-dim" x1="186.1" y1="212.4" x2="186.1" y2="74.8"/><g class="mark"><title>person: top-scored 0.282, oracle 0.824</title><circle class="s3 ring" cx="186.1" cy="74.8" r="5"/><circle class="s2 ring" cx="186.1" cy="212.4" r="5"/></g><line class="edge-dim" x1="203.5" y1="197.9" x2="203.5" y2="50.2"/><g class="mark"><title>person: top-scored 0.339, oracle 0.920</title><circle class="s3 ring" cx="203.5" cy="50.2" r="5"/><circle class="s2 ring" cx="203.5" cy="197.9" r="5"/></g><line class="edge-dim" x1="220.8" y1="191.4" x2="220.8" y2="83.9"/><g class="mark"><title>person: top-scored 0.365, oracle 0.788</title><circle class="s3 ring" cx="220.8" cy="83.9" r="5"/><circle class="s2 ring" cx="220.8" cy="191.4" r="5"/></g><line class="edge-dim" x1="238.2" y1="180.4" x2="238.2" y2="162.5"/><g class="mark"><title>backpack: top-scored 0.408, oracle 0.478</title><circle class="s3 ring" cx="238.2" cy="162.5" r="5"/><circle class="s2 ring" cx="238.2" cy="180.4" r="5"/></g><g class="mark"><title>person: top-scored 0.465, oracle 0.465</title><circle class="s3 ring" cx="255.5" cy="165.8" r="5"/><circle class="s2 ring" cx="255.5" cy="165.8" r="5"/></g><line class="edge-dim" x1="272.9" y1="161.1" x2="272.9" y2="130.1"/><g class="mark"><title>chair: top-scored 0.484, oracle 0.606</title><circle class="s3 ring" cx="272.9" cy="130.1" r="5"/><circle class="s2 ring" cx="272.9" cy="161.1" r="5"/></g><g class="mark"><title>bed: top-scored 0.527, oracle 0.527</title><circle class="s3 ring" cx="290.2" cy="150.0" r="5"/><circle class="s2 ring" cx="290.2" cy="150.0" r="5"/></g><line class="edge-dim" x1="307.6" y1="147.8" x2="307.6" y2="103.6"/><g class="mark"><title>person: top-scored 0.536, oracle 0.710</title><circle class="s3 ring" cx="307.6" cy="103.6" r="5"/><circle class="s2 ring" cx="307.6" cy="147.8" r="5"/></g><line class="edge-dim" x1="324.9" y1="145.2" x2="324.9" y2="55.6"/><g class="mark"><title>person: top-scored 0.547, oracle 0.899</title><circle class="s3 ring" cx="324.9" cy="55.6" r="5"/><circle class="s2 ring" cx="324.9" cy="145.2" r="5"/></g><line class="edge-dim" x1="342.3" y1="138.6" x2="342.3" y2="114.7"/><g class="mark"><title>person: top-scored 0.572, oracle 0.667</title><circle class="s3 ring" cx="342.3" cy="114.7" r="5"/><circle class="s2 ring" cx="342.3" cy="138.6" r="5"/></g><g class="mark"><title>teddy bear: top-scored 0.580, oracle 0.580</title><circle class="s3 ring" cx="359.6" cy="136.6" r="5"/><circle class="s2 ring" cx="359.6" cy="136.6" r="5"/></g><g class="mark"><title>chair: top-scored 0.649, oracle 0.649</title><circle class="s3 ring" cx="377.0" cy="119.3" r="5"/><circle class="s2 ring" cx="377.0" cy="119.3" r="5"/></g><line class="edge-dim" x1="394.3" y1="116.6" x2="394.3" y2="56.1"/><g class="mark"><title>person: top-scored 0.659, oracle 0.897</title><circle class="s3 ring" cx="394.3" cy="56.1" r="5"/><circle class="s2 ring" cx="394.3" cy="116.6" r="5"/></g><line class="edge-dim" x1="411.7" y1="116.1" x2="411.7" y2="53.9"/><g class="mark"><title>tennis racket: top-scored 0.661, oracle 0.906</title><circle class="s3 ring" cx="411.7" cy="53.9" r="5"/><circle class="s2 ring" cx="411.7" cy="116.1" r="5"/></g><g class="mark"><title>teddy bear: top-scored 0.700, oracle 0.700</title><circle class="s3 ring" cx="429.0" cy="106.1" r="5"/><circle class="s2 ring" cx="429.0" cy="106.1" r="5"/></g><line class="edge-dim" x1="446.4" y1="97.5" x2="446.4" y2="51.2"/><g class="mark"><title>book: top-scored 0.734, oracle 0.916</title><circle class="s3 ring" cx="446.4" cy="51.2" r="5"/><circle class="s2 ring" cx="446.4" cy="97.5" r="5"/></g><line class="edge-dim" x1="463.7" y1="95.2" x2="463.7" y2="57.1"/><g class="mark"><title>potted plant: top-scored 0.743, oracle 0.893</title><circle class="s3 ring" cx="463.7" cy="57.1" r="5"/><circle class="s2 ring" cx="463.7" cy="95.2" r="5"/></g><line class="edge-dim" x1="481.1" y1="93.1" x2="481.1" y2="89.3"/><g class="mark"><title>chair: top-scored 0.751, oracle 0.766</title><circle class="s3 ring" cx="481.1" cy="89.3" r="5"/><circle class="s2 ring" cx="481.1" cy="93.1" r="5"/></g><g class="mark"><title>boat: top-scored 0.791, oracle 0.790</title><circle class="s3 ring" cx="498.4" cy="83.2" r="5"/><circle class="s2 ring" cx="498.4" cy="83.2" r="5"/></g><line class="edge-dim" x1="515.8" y1="74.5" x2="515.8" y2="71.4"/><g class="mark"><title>bird: top-scored 0.825, oracle 0.837</title><circle class="s3 ring" cx="515.8" cy="71.4" r="5"/><circle class="s2 ring" cx="515.8" cy="74.5" r="5"/></g><g class="mark"><title>potted plant: top-scored 0.842, oracle 0.845</title><circle class="s3 ring" cx="533.1" cy="69.4" r="5"/><circle class="s2 ring" cx="533.1" cy="70.2" r="5"/></g><g class="mark"><title>backpack: top-scored 0.845, oracle 0.845</title><circle class="s3 ring" cx="550.5" cy="69.4" r="5"/><circle class="s2 ring" cx="550.5" cy="69.4" r="5"/></g><g class="mark"><title>person: top-scored 0.851, oracle 0.851</title><circle class="s3 ring" cx="567.8" cy="67.7" r="5"/><circle class="s2 ring" cx="567.8" cy="67.7" r="5"/></g><g class="mark"><title>refrigerator: top-scored 0.863, oracle 0.863</title><circle class="s3 ring" cx="585.2" cy="64.8" r="5"/><circle class="s2 ring" cx="585.2" cy="64.9" r="5"/></g><g class="mark"><title>person: top-scored 0.865, oracle 0.865</title><circle class="s3 ring" cx="602.5" cy="64.3" r="5"/><circle class="s2 ring" cx="602.5" cy="64.3" r="5"/></g><g class="mark"><title>baseball glove: top-scored 0.874, oracle 0.874</title><circle class="s3 ring" cx="619.9" cy="62.1" r="5"/><circle class="s2 ring" cx="619.9" cy="62.1" r="5"/></g><g class="mark"><title>person: top-scored 0.899, oracle 0.902</title><circle class="s3 ring" cx="637.2" cy="54.9" r="5"/><circle class="s2 ring" cx="637.2" cy="55.5" r="5"/></g><g class="mark"><title>tennis racket: top-scored 0.906, oracle 0.906</title><circle class="s3 ring" cx="654.6" cy="53.9" r="5"/><circle class="s2 ring" cx="654.6" cy="53.9" r="5"/></g><g class="mark"><title>teddy bear: top-scored 0.913, oracle 0.913</title><circle class="s3 ring" cx="671.9" cy="52.0" r="5"/><circle class="s2 ring" cx="671.9" cy="52.0" r="5"/></g><g class="mark"><title>handbag: top-scored 0.917, oracle 0.917</title><circle class="s3 ring" cx="689.3" cy="51.2" r="5"/><circle class="s2 ring" cx="689.3" cy="51.2" r="5"/></g><g class="mark"><title>bear: top-scored 0.935, oracle 0.934</title><circle class="s3 ring" cx="706.6" cy="46.6" r="5"/><circle class="s2 ring" cx="706.6" cy="46.6" r="5"/></g><g class="mark"><title>tv: top-scored 0.951, oracle 0.951</title><circle class="s3 ring" cx="724.0" cy="42.3" r="5"/><circle class="s2 ring" cx="724.0" cy="42.3" r="5"/></g><g class="mark"><title>oven: top-scored 0.964, oracle 0.964</title><circle class="s3 ring" cx="741.3" cy="39.1" r="5"/><circle class="s2 ring" cx="741.3" cy="39.1" r="5"/></g><line class="l2" x1="56" y1="131.3" x2="750" y2="131.3" style="stroke-dasharray:5 4"/><line class="l3" x1="56" y1="83.6" x2="750" y2="83.6" style="stroke-dasharray:5 4"/><text class="t-s3" x="64.0" y="77.6" text-anchor="start">mean of the oracle masks: 0.789</text><text class="t-s2" x="742.0" y="149.3" text-anchor="end">mean of the top-scored masks: 0.601</text><text class="t-tick" x="12.0" y="18.0" text-anchor="start">IoU with the mask drawn by people</text><text class="t-tick" x="403.0" y="318.0" text-anchor="middle">the 40 objects, sorted by the IoU of the top-scored mask</text><rect class="s2" x="316" y="293" width="10" height="10" rx="2"/><text class="t-tick" x="332.0" y="302.0" text-anchor="start">top-scored mask</text><rect class="s3" x="459.0" y="293" width="10" height="10" rx="2"/><text class="t-tick" x="475.0" y="302.0" text-anchor="start">oracle: best of 3</text></svg><figcaption>Our 40 COCO objects with one center point and SAM ViT-H. For each object, orange is the IoU of the mask with the highest score and green is the best of the three masks. For many objects, the best mask is near 0.9 while the top-scored mask is far lower. The means are 0.601 and 0.789.</figcaption></figure>

The pictures show three objects. In the first two rows, SAM ranked a small part first. In the last row, the top mask and the oracle are the same mask:

<figure><img src="/img/papers/sam/p5-one-point.png" alt="Three rows of three crops from COCO photos. Each row shows the object that people drew in yellow with the green center point, then SAM's top-scored mask in blue with the people's outline in red, then the oracle mask" loading="lazy" /><figcaption>One center point (green) per object. Left: the mask that people drew. Middle: SAM's top-scored mask (blue; the red line is the people's outline). Right: the oracle, the best of the three masks. The top-scored mask can be a valid part of the object, but the dataset wanted the whole object.</figcaption></figure>

Does this mean that SAM is wrong? Not always. The letter O is a valid answer to a click on the letter O. COCO's annotators chose the whole phone. The automatic score cannot tell "wrong" from "a different valid answer". The human study can.

## More points

> [!PAPER] · §7.1 · page 9
> [![The last paragraph of 7.1: as the number of points increases, the gap between methods decreases; SAM is not optimized for the very high IoU regime; with random first points the gap grows](/img/papers/sam/p5-71-points.png)](/img/papers/sam/p5-71-points.png)
>
> **What it says:** "As the number of points increases from 1 to 9, we observe that the gap between methods decreases." SAM "is not optimized for the very high IoU regime". With "random point sampling" for the first point, "the gap between SAM and the baselines grows".
>
> **What it means:**
>
> With nine clicks, it is mostly clear which object you mean, and every decent model gets close to the truth. The remaining errors are at the edge: a few pixels of hair or a thin strap. SAM's decoder works at 256 × 256 and in training it saw at most 9 points for an object. So SAM is quick and good, not pixel-perfect after many clicks.
>
> A random first point is harder than the center: it can land near the edge or on a thin part. RITM drops much more than SAM when that happens. A likely reason: SAM's training game placed its first points anywhere inside the mask. A real user, or a point from eye tracking, behaves more like the random point.

We ran the same protocol on our 40 objects. The paper does not say whether the earlier mask goes back in as a mask prompt, so we ran both ways:

```text
mIoU after N points (error-region rule): 1 -> 0.601, 2 -> 0.718, 3 -> 0.786, 5 -> 0.804, 9 -> 0.845
variant: the previous mask logits also go back in as a mask prompt: 1 -> 0.601, 2 -> 0.774, 3 -> 0.844, 5 -> 0.866, 9 -> 0.884
random first point (Figure 9d): 1 -> 0.604, 2 -> 0.704, 3 -> 0.793, 5 -> 0.860, 9 -> 0.841, oracle at 1 point 0.809
```

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="Mean IoU of SAM ViT-H on our 40 objects after 1 to 9 points placed by the error-region rule. With the previous mask as an extra prompt, the IoU grows from 0.601 to 0.884. With points only, it grows more slowly. With a random first point, it starts lower."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="550" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0.4</text><line class="grid" x1="64" y1="230.0" x2="550" y2="230.0"/><text class="t-tick" x="56.0" y="234.0" text-anchor="end">0.5</text><line class="grid" x1="64" y1="190.0" x2="550" y2="190.0"/><text class="t-tick" x="56.0" y="194.0" text-anchor="end">0.6</text><line class="grid" x1="64" y1="150.0" x2="550" y2="150.0"/><text class="t-tick" x="56.0" y="154.0" text-anchor="end">0.7</text><line class="grid" x1="64" y1="110.0" x2="550" y2="110.0"/><text class="t-tick" x="56.0" y="114.0" text-anchor="end">0.8</text><line class="grid" x1="64" y1="70.0" x2="550" y2="70.0"/><text class="t-tick" x="56.0" y="74.0" text-anchor="end">0.9</text><line class="grid" x1="64" y1="30.0" x2="550" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.0</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">1</text><text class="t-tick" x="124.8" y="290.0" text-anchor="middle">2</text><text class="t-tick" x="185.5" y="290.0" text-anchor="middle">3</text><text class="t-tick" x="307.0" y="290.0" text-anchor="middle">5</text><text class="t-tick" x="550.0" y="290.0" text-anchor="middle">9</text><line class="axis" x1="64" y1="270" x2="550" y2="270"/><polyline class="l3" points="64.0,189.5 124.8,120.5 185.5,92.3 307.0,83.5 550.0,76.4"/><g class="mark"><title>points + previous mask, 1: 0.601</title><circle class="s3 ring" cx="64.0" cy="189.5" r="5"/></g><g class="mark"><title>points + previous mask, 2: 0.774</title><circle class="s3 ring" cx="124.8" cy="120.5" r="5"/></g><g class="mark"><title>points + previous mask, 3: 0.844</title><circle class="s3 ring" cx="185.5" cy="92.3" r="5"/></g><g class="mark"><title>points + previous mask, 5: 0.866</title><circle class="s3 ring" cx="307.0" cy="83.5" r="5"/></g><g class="mark"><title>points + previous mask, 9: 0.884</title><circle class="s3 ring" cx="550.0" cy="76.4" r="5"/></g><polyline class="l1" points="64.0,189.5 124.8,142.7 185.5,115.5 307.0,108.2 550.0,91.9"/><g class="mark"><title>points only, 1: 0.601</title><circle class="s1 ring" cx="64.0" cy="189.5" r="5"/></g><g class="mark"><title>points only, 2: 0.718</title><circle class="s1 ring" cx="124.8" cy="142.7" r="5"/></g><g class="mark"><title>points only, 3: 0.786</title><circle class="s1 ring" cx="185.5" cy="115.5" r="5"/></g><g class="mark"><title>points only, 5: 0.804</title><circle class="s1 ring" cx="307.0" cy="108.2" r="5"/></g><g class="mark"><title>points only, 9: 0.845</title><circle class="s1 ring" cx="550.0" cy="91.9" r="5"/></g><polyline class="l2" points="64.0,188.3 124.8,148.5 185.5,112.6 307.0,86.0 550.0,93.6"/><g class="mark"><title>random first point, 1: 0.604</title><circle class="s2 ring" cx="64.0" cy="188.3" r="5"/></g><g class="mark"><title>random first point, 2: 0.704</title><circle class="s2 ring" cx="124.8" cy="148.5" r="5"/></g><g class="mark"><title>random first point, 3: 0.793</title><circle class="s2 ring" cx="185.5" cy="112.6" r="5"/></g><g class="mark"><title>random first point, 5: 0.860</title><circle class="s2 ring" cx="307.0" cy="86.0" r="5"/></g><g class="mark"><title>random first point, 9: 0.841</title><circle class="s2 ring" cx="550.0" cy="93.6" r="5"/></g><line class="grid" x1="556.0" y1="76.4" x2="566.0" y2="76.4"/><rect class="s3" x="570.0" y="71.4" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="80.4" text-anchor="start">points + previous mask: 0.884</text><line class="grid" x1="556.0" y1="91.9" x2="566.0" y2="93.4"/><rect class="s1" x="570.0" y="88.4" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="97.4" text-anchor="start">points only: 0.845</text><line class="grid" x1="556.0" y1="93.6" x2="566.0" y2="110.4"/><rect class="s2" x="570.0" y="105.4" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="114.4" text-anchor="start">random first point: 0.841</text><text class="t-tick" x="307.0" y="310.0" text-anchor="middle">number of points</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">mIoU, our 40 objects</text></svg><figcaption>Mean IoU on our 40 objects as the points accumulate. With the previous mask as an extra prompt (green), one more point lifts the mIoU from 0.601 to 0.774, and nine points reach 0.884. With points only (blue), the curve is lower. A random first point (orange, points only) gives about the same curve as the center point on our small sample.</figcaption></figure>

The second point brings the largest step: it tells SAM that you meant the whole and not a part. The cell phone is a clear case. Its first mask was a tiny piece of the print, so almost the whole phone was error region. The second point landed in the middle of that region, at (341, 216), and the IoU went from 0.012 to 0.623.

With points only, the curve is not smooth for every object. The large bear went from 0.935 after one point to 0.334 after three, then back to 0.805 after nine. Each extra point is a new question, and without its last answer SAM can change its mind. With the previous mask as a prompt, SAM keeps its last answer and corrects it, as in [the training game](sam-the-training-game.md). This is why the mask-prompt curve is higher.

<figure><img src="/img/papers/sam/p5-more-points.png" alt="Three crops of the photo of a woman holding a cell phone. With one point, SAM's mask is a tiny piece of the print. With two points on the phone, the mask covers most of the phone. With three points, it covers the whole phone" loading="lazy" /><figcaption>The error-region rule on the cell phone, with points only. Each new point (green) lands in the center of the largest missed region. The IoU goes from 0.012 to 0.623 to 0.956. The red line is the mask in COCO.</figcaption></figure>

Our random first point did not start lower: 0.604 against 0.601 for the center point. In the paper, a random click costs SAM little and the other models much more. We tested only SAM. And on 40 objects, the luck of 40 random clicks is as large as a small effect. COCO's objects are also mostly compact, so a random point inside them is rarely near a thin part. This is the limit of a small sample, and we report it as it came out.

> [!TAKEAWAYS] Key takeaways
> - **Right mask, wrong rank.** On 40 objects, the top-scored mask gets an mIoU of 0.601, and the best of the three gets 0.789.
> - **In the paper,** SAM beats RITM on 16 of 23 datasets with its top mask, and on all 23 with the oracle.
> - **The oracle** may look at the answer sheet. A real user does the same with the eyes.
> - **The second click brings the largest step:** 0.601 to 0.718 with points only, and to 0.774 when the old mask goes back in.
> - **A small sample has limits.** A random first click gave 0.604 and a center click 0.601, and we tested no other model.

## Check yourself

<details>
<summary>An object gets the IoUs 0.20, 0.90 and 0.60, and SAM's scores are 0.95, 0.90 and 0.70. What are the top IoU and the oracle IoU?</summary>

The top score is on mask 1, so the top IoU is 0.20. The oracle takes the best IoU, 0.90.

</details>

<details>
<summary>The oracle beats the baseline on every dataset. Is that a fair win?</summary>

Partly. RITM has one answer and SAM has three tries. It shows that SAM knows the right mask, not that it would pick it alone.

</details>

<details>
<summary>Why does a second click help so much?</summary>

The first mask is often a small part. Then nearly the whole object is an error, and the second click lands in its middle.

</details>

## Try it yourself

Open the [live demo](/papers/sam/demo). Choose a thing, press Clear and click once. Do this for ten things. For each click, write down if the mask with the highest score is what you meant, and if any of the three is. Divide both counts by ten. You have then measured your own "top" and "oracle" success.

**Next:** [What people say](sam-what-people-say.md) asks human judges, on seven of the 23 datasets of the paper, with no answer sheet.


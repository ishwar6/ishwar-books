---
title: "Where SAM Fails: Spokes, Islands and Edges"
description: "The paper names three faults of its own model in one sentence. We draw a wheel, a saw and two photos where every pixel is known, and measure how SAM fails at each one, and why."
part: 6.1
covers: "§8 (Limitations), Appendix B (Postprocessing)"
date: 2026-10-17
tags: [sam, segmentation, limitations, sam-2, computer-vision]
---

Click on a bicycle wheel in a photo. Does the cut-out show the road between the spokes, or a solid disc?

SAM, the model that cuts out what you click on, often gives the disc. Section 8 of its paper lists this fault and two more: small stray pieces, and edges that are not sharp. **How bad are they, can you measure them, and where do they come from?** A photo cannot tell, because nobody drew each spoke. So we draw our own test pictures, where every pixel is known.

## The limits {§8}

> [!PAPER] · §8 · page 12
> [![The start of the Limitations paragraph: it can miss fine structures, hallucinates small disconnected components at times, and does not produce boundaries as crisply as more computationally intensive methods that zoom-in, highlighted](/img/papers/sam/p6-limits-1.png)](/img/papers/sam/p6-limits-1.png)
>
> **What it says:** "While SAM performs well in general, it is not perfect. It can miss fine structures, hallucinates small disconnected components at times, and does not produce boundaries as crisply as more computationally intensive methods that 'zoom-in'."
>
> **What it means:**
>
> Three faults in one sentence. "Fine structures" are thin parts: spokes, wires, legs of an insect, strands of hair. "Hallucinates" means the mask contains small islands of pixels where no object is. "Boundaries as crisply" is about the exact line of the edge.
>
> The last phrase names the cure. A "zoom-in" method looks at the picture once and finds the rough edge. Then it cuts out a small window around the edge at high resolution and looks again. That costs more computation, and SAM does not do it. SAM looks once.

All three faults have one cause. [The mask decoder](sam-the-mask-decoder.md) predicts the mask on a grid of 256 × 256 cells, and the final mask is that grid, enlarged by interpolation. For a 1024 × 1024 picture, one cell covers 4 × 4 pixels. Anything thinner than a cell has no cell of its own.

> [!DEFINITION] Interpolation
> A way to fill the pixels between known values. **Bilinear** interpolation gives each new pixel a weighted average of the four nearest known values, with more weight on the nearer ones. It makes smooth slopes, never new detail.

We tested the three faults with the released ViT-H and ViT-B models.

## Fault 1: thin structures

A bicycle is the classic test: a wheel is mostly empty space with thin spokes. We took a photo from the COCO dataset. SAM got two prompts: a box around the whole bicycle, and one point on the rear tyre.

```text
ViT-H: box [195, 8, 497, 388] -> 1 mask, predicted IoU 0.972, 61,124 pixels
ViT-H: point (482, 270) on the rear tyre -> mask 2 (the wheel), predicted IoU 1.003, 34,976 pixels; holes inside it: 6 (77 pixels)
```

<figure><img src="/img/papers/sam/p6-bike.png" alt="Two copies of a photo of a blue bicycle on a city sidewalk, both overlaid with a pink mask. Left: a box around the bicycle; the mask covers the frame and both wheels as solid discs, including the road visible between the spokes. Right: one green point on the rear tyre; the mask is the whole rear wheel as a solid disc" loading="lazy" /><figcaption>SAM ViT-H on a COCO photo. Both masks paint each wheel as a solid disc: the road seen between the spokes becomes "bicycle". The wheel mask has only 6 tiny holes (77 pixels in total).</figcaption></figure>

The predicted IoU is 0.972 for the box and 1.003 for the wheel.

This is SAM's own guess of the **IoU**: the pixels shared with the right mask, divided by the pixels in either mask. A real IoU is never above 1, but the guess can be. So SAM expects both masks to be nearly perfect. But look at the wheels. The road between the spokes is pink. To SAM, the wheel is a disc.

A photo cannot tell us how wrong this is, because nobody drew the exact correct mask for every spoke. So we drew a wheel ourselves, where we know every pixel. The picture is 1024 × 1024 pixels with a dark rim, a hub and 24 spokes. We drew it eight times, with spokes 1 to 16 pixels wide, and gave SAM a box around the wheel each time.

Two numbers grade each mask. **Spoke recall** is the share of spoke pixels that the mask covers. **Gap fill** is the share of the empty pixels between the spokes that the mask covers. The correct mask has a spoke recall of 1 and a gap fill of 0.

> [!DEFINITION] Recall
> Of all the pixels that should be in the mask, the share that really is in it. A recall of 1 means nothing was missed. Recall does not care about extra pixels; that is why we also measure the gap fill.

```text
model   spoke width  spoke px   score  spoke recall  gap fill    IoU  best of 3 IoU
ViT-H          1 px     7,907   0.917         0.000     0.000  0.835          0.839
ViT-H          2 px    16,188   0.733         0.208     0.014  0.745          0.771
ViT-H          3 px    26,062   0.756         0.620     0.534  0.263          0.709
ViT-H          4 px    34,234   0.893         0.988     0.991  0.193          0.656
ViT-H          6 px    52,289   0.989         1.000     1.000  0.222          0.569
ViT-H          8 px    69,115   0.994         1.000     1.000  0.249          0.586
ViT-B          3 px    26,062   0.871         0.506     0.046  0.681          0.708
ViT-B          4 px    34,234   0.915         0.888     0.402  0.358          0.681
ViT-H: widths with spoke recall > 0.9 and gap fill < 0.1 (the correct shape): none
ViT-B: widths with spoke recall > 0.9 and gap fill < 0.1 (the correct shape): none
```

<figure><img src="/img/papers/sam/p6-wheels.png" alt="Ten drawn wheels in two rows, ViT-H on top and ViT-B below, with spokes 1, 2, 3, 4 and 8 pixels wide. With 1 and 2 pixel spokes only the rim is pink. With 3 and 4 pixel spokes the inside is partly pink in a blotchy pattern. With 8 pixel spokes the whole disc is pink" loading="lazy" /><figcaption>The drawn wheel. Thin spokes vanish (only the rim is masked). Thick spokes turn the wheel into a solid disc. In between, the mask is a blotchy mix. At no width do we get clean spokes with empty gaps.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="The drawn wheel. Spoke recall (the share of spoke pixels inside the mask) and gap fill (the share of the empty pixels between the spokes inside the mask) against the spoke width. For thin spokes both are near 0; from 4 to 6 pixels both jump to near 1. The correct answer, recall 1 and gap fill 0, never appears."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="580" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="210.0" x2="580" y2="210.0"/><text class="t-tick" x="56.0" y="214.0" text-anchor="end">0.25</text><line class="grid" x1="64" y1="150.0" x2="580" y2="150.0"/><text class="t-tick" x="56.0" y="154.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="90.0" x2="580" y2="90.0"/><text class="t-tick" x="56.0" y="94.0" text-anchor="end">0.75</text><line class="grid" x1="64" y1="30.0" x2="580" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.00</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">1</text><text class="t-tick" x="193.0" y="290.0" text-anchor="middle">2</text><text class="t-tick" x="268.5" y="290.0" text-anchor="middle">3</text><text class="t-tick" x="322.0" y="290.0" text-anchor="middle">4</text><text class="t-tick" x="397.5" y="290.0" text-anchor="middle">6</text><text class="t-tick" x="451.0" y="290.0" text-anchor="middle">8</text><text class="t-tick" x="526.5" y="290.0" text-anchor="middle">12</text><text class="t-tick" x="580.0" y="290.0" text-anchor="middle">16</text><line class="axis" x1="64" y1="270" x2="580" y2="270"/><polyline class="l1" points="64.0,269.9 193.0,220.1 268.5,121.3 322.0,32.9 397.5,30.0 451.0,30.0 526.5,30.0 580.0,30.0"/><g class="mark"><title>ViT-H spoke recall, 1: 0.00</title><circle class="s1 ring" cx="64.0" cy="269.9" r="5"/></g><g class="mark"><title>ViT-H spoke recall, 2: 0.21</title><circle class="s1 ring" cx="193.0" cy="220.1" r="5"/></g><g class="mark"><title>ViT-H spoke recall, 3: 0.62</title><circle class="s1 ring" cx="268.5" cy="121.3" r="5"/></g><g class="mark"><title>ViT-H spoke recall, 4: 0.99</title><circle class="s1 ring" cx="322.0" cy="32.9" r="5"/></g><g class="mark"><title>ViT-H spoke recall, 6: 1.00</title><circle class="s1 ring" cx="397.5" cy="30.0" r="5"/></g><g class="mark"><title>ViT-H spoke recall, 8: 1.00</title><circle class="s1 ring" cx="451.0" cy="30.0" r="5"/></g><g class="mark"><title>ViT-H spoke recall, 12: 1.00</title><circle class="s1 ring" cx="526.5" cy="30.0" r="5"/></g><g class="mark"><title>ViT-H spoke recall, 16: 1.00</title><circle class="s1 ring" cx="580.0" cy="30.0" r="5"/></g><polyline class="l2" points="64.0,270.0 193.0,266.6 268.5,141.8 322.0,32.3 397.5,30.0 451.0,30.0 526.5,30.0 580.0,30.0"/><g class="mark"><title>ViT-H gap fill, 1: 0.00</title><circle class="s2 ring" cx="64.0" cy="270.0" r="5"/></g><g class="mark"><title>ViT-H gap fill, 2: 0.01</title><circle class="s2 ring" cx="193.0" cy="266.6" r="5"/></g><g class="mark"><title>ViT-H gap fill, 3: 0.53</title><circle class="s2 ring" cx="268.5" cy="141.8" r="5"/></g><g class="mark"><title>ViT-H gap fill, 4: 0.99</title><circle class="s2 ring" cx="322.0" cy="32.3" r="5"/></g><g class="mark"><title>ViT-H gap fill, 6: 1.00</title><circle class="s2 ring" cx="397.5" cy="30.0" r="5"/></g><g class="mark"><title>ViT-H gap fill, 8: 1.00</title><circle class="s2 ring" cx="451.0" cy="30.0" r="5"/></g><g class="mark"><title>ViT-H gap fill, 12: 1.00</title><circle class="s2 ring" cx="526.5" cy="30.0" r="5"/></g><g class="mark"><title>ViT-H gap fill, 16: 1.00</title><circle class="s2 ring" cx="580.0" cy="30.0" r="5"/></g><polyline class="l3" points="64.0,259.1 193.0,241.4 268.5,148.6 322.0,56.9 397.5,30.0 451.0,30.0 526.5,30.0 580.0,30.0"/><g class="mark"><title>ViT-B spoke recall, 1: 0.05</title><circle class="s3 ring" cx="64.0" cy="259.1" r="5"/></g><g class="mark"><title>ViT-B spoke recall, 2: 0.12</title><circle class="s3 ring" cx="193.0" cy="241.4" r="5"/></g><g class="mark"><title>ViT-B spoke recall, 3: 0.51</title><circle class="s3 ring" cx="268.5" cy="148.6" r="5"/></g><g class="mark"><title>ViT-B spoke recall, 4: 0.89</title><circle class="s3 ring" cx="322.0" cy="56.9" r="5"/></g><g class="mark"><title>ViT-B spoke recall, 6: 1.00</title><circle class="s3 ring" cx="397.5" cy="30.0" r="5"/></g><g class="mark"><title>ViT-B spoke recall, 8: 1.00</title><circle class="s3 ring" cx="451.0" cy="30.0" r="5"/></g><g class="mark"><title>ViT-B spoke recall, 12: 1.00</title><circle class="s3 ring" cx="526.5" cy="30.0" r="5"/></g><g class="mark"><title>ViT-B spoke recall, 16: 1.00</title><circle class="s3 ring" cx="580.0" cy="30.0" r="5"/></g><polyline class="l4" points="64.0,269.7 193.0,269.1 268.5,258.9 322.0,173.5 397.5,43.2 451.0,31.4 526.5,30.6 580.0,31.3"/><g class="mark"><title>ViT-B gap fill, 1: 0.00</title><circle class="s4 ring" cx="64.0" cy="269.7" r="5"/></g><g class="mark"><title>ViT-B gap fill, 2: 0.00</title><circle class="s4 ring" cx="193.0" cy="269.1" r="5"/></g><g class="mark"><title>ViT-B gap fill, 3: 0.05</title><circle class="s4 ring" cx="268.5" cy="258.9" r="5"/></g><g class="mark"><title>ViT-B gap fill, 4: 0.40</title><circle class="s4 ring" cx="322.0" cy="173.5" r="5"/></g><g class="mark"><title>ViT-B gap fill, 6: 0.95</title><circle class="s4 ring" cx="397.5" cy="43.2" r="5"/></g><g class="mark"><title>ViT-B gap fill, 8: 0.99</title><circle class="s4 ring" cx="451.0" cy="31.4" r="5"/></g><g class="mark"><title>ViT-B gap fill, 12: 1.00</title><circle class="s4 ring" cx="526.5" cy="30.6" r="5"/></g><g class="mark"><title>ViT-B gap fill, 16: 0.99</title><circle class="s4 ring" cx="580.0" cy="31.3" r="5"/></g><line class="grid" x1="586.0" y1="30.0" x2="596.0" y2="30.0"/><rect class="s3" x="600.0" y="25.0" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="34.0" text-anchor="start">ViT-B spoke recall: 1.00</text><line class="grid" x1="586.0" y1="30.0" x2="596.0" y2="47.0"/><rect class="s2" x="600.0" y="42.0" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="51.0" text-anchor="start">ViT-H gap fill: 1.00</text><line class="grid" x1="586.0" y1="30.0" x2="596.0" y2="64.0"/><rect class="s1" x="600.0" y="59.0" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="68.0" text-anchor="start">ViT-H spoke recall: 1.00</text><line class="grid" x1="586.0" y1="31.3" x2="596.0" y2="81.0"/><rect class="s4" x="600.0" y="76.0" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="85.0" text-anchor="start">ViT-B gap fill: 0.99</text><text class="t-tick" x="322.0" y="310.0" text-anchor="middle">spoke width (pixels, in a 1024 × 1024 picture)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">share of pixels</text></svg><figcaption>Spoke recall and gap fill against the spoke width, for ViT-H and ViT-B. All four lines stay near 0 for thin spokes and jump to near 1 between 3 and 8 pixels. The correct answer (recall 1, gap fill 0) never appears.</figcaption></figure>

The result has two sides, and both are wrong. With spokes of 1 or 2 pixels, ViT-H mostly loses them: recall 0.000 (2 of 7,907 pixels) and 0.208. With spokes of 6 pixels or more, it covers them and fills the whole disc: gap fill 1.000. The switch happens at 3 to 4 pixels, which is one cell of the 256 × 256 grid.

The grid is a likely part of the reason. A gap between two spokes is narrow near the hub, where one cell holds spoke and gap together. But it is not the whole reason. SAM stores a score for each cell, not a yes or no, and it smooths the scores before the cut.

And the wide gaps near the rim are filled too. SAM may also have learned that a wheel is one object. Our test cannot tell how much each cause adds.

The IoU column hides all this. For 1-pixel spokes, the IoU is 0.835, a fine score, because the rim and the hub are most of the pixels. A good average can hide a total failure on the thin parts. The column "best of 3" gives the best of the three ambiguity masks; none of them is correct either.

ViT-B is closer at 3 pixels: recall 0.506 with a gap fill of only 0.046. That is not a general win for the small model. It only shows that the two models switch at slightly different widths.

What this test cannot show: a drawn wheel on a flat grey ground is not a photo. Real spokes have shadows, blur and a busy background. But the bicycle photo shows the same solid disc.

## Fault 2: small islands

The second fault is "small disconnected components". A **connected component** is a group of mask pixels that touch each other. A mask of one cat is usually one component, or a few if something hides a part of the cat. Many tiny islands are a sign of errors, so we count those.

We clicked a regular grid of 16 × 16 = 256 points on each of two photos, the bicycle and our two cats. For each click we kept the mask with the highest predicted IoU and counted its components. An island under 100 pixels that is not the main piece is a "stray piece".

```text
bike ViT-H: 256 prompts, 152 masks with more than one piece (59%), 145 with stray pieces under 100 pixels (57%), 1051 such pieces in total, median size 5 pixels
cats ViT-H: 256 prompts, 154 masks with more than one piece (60%), 87 with stray pieces under 100 pixels (34%), 1195 such pieces in total, median size 4 pixels
cats ViT-B: 256 prompts, 210 masks with more than one piece (82%), 209 with stray pieces under 100 pixels (82%), 9212 such pieces in total, median size 4 pixels
```

<figure><img src="/img/papers/sam/p6-specks.png" alt="Two photos with pink masks and yellow rings. Top: the cats photo, a click on the blanket at the left; the blanket mask is pink, and a dense row of yellow rings marks hundreds of tiny islands on the red cloth at the top. Bottom: the bicycle photo, a click on the sidewalk; the sidewalk mask is pink, and many yellow rings mark small islands on the bricks around the tree" loading="lazy" /><figcaption>Stray pieces in confident ViT-H masks. Top: a click on the blanket gives a mask with 395 islands under 100 pixels on the red cloth (predicted IoU 0.959). Bottom: a click on the sidewalk gives 57 islands on the bricks (predicted IoU 0.924).</figcaption></figure>

The pictures show where the islands come from. They sit on textures that look a little like the clicked surface: the red cloth beside the blanket, the bricks beside the sidewalk. The logit there is just above 0, and the threshold turns each lucky pixel into an island. The median island has 4 or 5 pixels.

The paper knew this. Appendix B estimates that "4% of masks include small, spurious components" in the automatic stage of the data engine. It removes islands under 100 pixels and fills holes under 100 pixels. It also keeps only masks with a predicted IoU above 0.88 and a high **stability score** ([which masks to keep](sam-which-masks-to-keep.md) explains both). We applied the two filters to our masks:

```text
bike ViT-H: only masks with predicted IoU > 0.88: 231 masks, 125 with stray pieces under 100 pixels (54%)
   and also stable (IoU of the masks at logit +1 and -1 >= 0.95): 153 masks, 57 with stray pieces under 100 pixels (37%)
cats ViT-B: only masks with predicted IoU > 0.88: 224 masks, 182 with stray pieces under 100 pixels (81%)
   and also stable (IoU of the masks at logit +1 and -1 >= 0.95): 37 masks, 3 with stray pieces under 100 pixels (8%)
```

<figure class="fig"><svg viewBox="0 0 620 504" role="img" aria-label="The share of masks with stray pieces under 100 pixels, for the bicycle and the cats photos, with ViT-H and ViT-B. Between 34 and 82 percent of the raw masks have them. The two filters of Appendix B lower the share, most for ViT-B, but they never remove it."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Masks with stray pieces under 100 pixels (16 × 16 clicks per photo)</text><text class="t-note" x="20.0" y="62.0" text-anchor="start">bicycle photo, ViT-H</text><text class="t-tick" x="122.0" y="86.0" text-anchor="end">all masks</text><g class="mark"><title>all masks: 57%</title><rect class="s1" x="130.0" y="73.0" width="237.9" height="16.0" rx="3"/></g><text class="t-val" x="373.9" y="86.0" text-anchor="start">57%</text><text class="t-tick" x="122.0" y="110.0" text-anchor="end">IoU &gt; 0.88</text><g class="mark"><title>IoU &gt; 0.88: 54%</title><rect class="s1" x="130.0" y="97.0" width="227.3" height="16.0" rx="3"/></g><text class="t-val" x="363.3" y="110.0" text-anchor="start">54%</text><text class="t-tick" x="122.0" y="134.0" text-anchor="end">+ stable</text><g class="mark"><title>+ stable: 37%</title><rect class="s1" x="130.0" y="121.0" width="156.5" height="16.0" rx="3"/></g><text class="t-val" x="292.5" y="134.0" text-anchor="start">37%</text><text class="t-note" x="20.0" y="170.0" text-anchor="start">bicycle photo, ViT-B</text><text class="t-tick" x="122.0" y="194.0" text-anchor="end">all masks</text><g class="mark"><title>all masks: 49%</title><rect class="s3" x="130.0" y="181.0" width="205.1" height="16.0" rx="3"/></g><text class="t-val" x="341.1" y="194.0" text-anchor="start">49%</text><text class="t-tick" x="122.0" y="218.0" text-anchor="end">IoU &gt; 0.88</text><g class="mark"><title>IoU &gt; 0.88: 41%</title><rect class="s3" x="130.0" y="205.0" width="173.6" height="16.0" rx="3"/></g><text class="t-val" x="309.6" y="218.0" text-anchor="start">41%</text><text class="t-tick" x="122.0" y="242.0" text-anchor="end">+ stable</text><g class="mark"><title>+ stable: 15%</title><rect class="s3" x="130.0" y="229.0" width="61.9" height="16.0" rx="3"/></g><text class="t-val" x="197.9" y="242.0" text-anchor="start">15%</text><text class="t-note" x="20.0" y="278.0" text-anchor="start">cats photo, ViT-H</text><text class="t-tick" x="122.0" y="302.0" text-anchor="end">all masks</text><g class="mark"><title>all masks: 34%</title><rect class="s1" x="130.0" y="289.0" width="142.7" height="16.0" rx="3"/></g><text class="t-val" x="278.7" y="302.0" text-anchor="start">34%</text><text class="t-tick" x="122.0" y="326.0" text-anchor="end">IoU &gt; 0.88</text><g class="mark"><title>IoU &gt; 0.88: 34%</title><rect class="s1" x="130.0" y="313.0" width="141.6" height="16.0" rx="3"/></g><text class="t-val" x="277.6" y="326.0" text-anchor="start">34%</text><text class="t-tick" x="122.0" y="350.0" text-anchor="end">+ stable</text><g class="mark"><title>+ stable: 30%</title><rect class="s1" x="130.0" y="337.0" width="124.8" height="16.0" rx="3"/></g><text class="t-val" x="260.8" y="350.0" text-anchor="start">30%</text><text class="t-note" x="20.0" y="386.0" text-anchor="start">cats photo, ViT-B</text><text class="t-tick" x="122.0" y="410.0" text-anchor="end">all masks</text><g class="mark"><title>all masks: 82%</title><rect class="s3" x="130.0" y="397.0" width="342.9" height="16.0" rx="3"/></g><text class="t-val" x="478.9" y="410.0" text-anchor="start">82%</text><text class="t-tick" x="122.0" y="434.0" text-anchor="end">IoU &gt; 0.88</text><g class="mark"><title>IoU &gt; 0.88: 81%</title><rect class="s3" x="130.0" y="421.0" width="341.2" height="16.0" rx="3"/></g><text class="t-val" x="477.2" y="434.0" text-anchor="start">81%</text><text class="t-tick" x="122.0" y="458.0" text-anchor="end">+ stable</text><g class="mark"><title>+ stable: 8%</title><rect class="s3" x="130.0" y="445.0" width="34.1" height="16.0" rx="3"/></g><text class="t-val" x="170.1" y="458.0" text-anchor="start">8%</text><text class="t-tick" x="20.0" y="488.0" text-anchor="start">"+ stable": predicted IoU &gt; 0.88 and IoU of the masks at logit +1 and −1 of at least 0.95 (Appendix B)</text></svg><figcaption>The share of masks with stray pieces under 100 pixels, for both photos and both models: all masks, then masks with predicted IoU above 0.88, then masks that are also stable. The filters lower the share, most for ViT-B, but they never remove it.</figcaption></figure>

The stability filter helps most. It looks at the whole mask, not at one island: 4 pixels in a mask of 10,000 change the stability by only 0.0004. So it must remove *masks* that are unsure in many places, and those masks often have islands too. For ViT-B on the cats it removes most masks: 37 of 224 survive. The predicted IoU alone barely helps. SAM gives a mask full of islands a score of 0.959.

Our 37% to 8% is far above the paper's 4%, and the two numbers are not comparable. The paper counted on its own automatic masks. They came from large photos, zoomed crops and a special SAM trained for automatic generation. We counted on photos of 640 pixels, with raw single clicks and no crops. The lesson is the same: islands are common in raw masks, and a short clean-up step removes them.

## Fault 3: edges that are not crisp

The third fault is the exact line of the edge. We zoomed into the tyre of the bicycle, 64 × 64 pixels, and drew four views of the same place:

<figure><img src="/img/papers/sam/p6-boundary.png" alt="Four zoomed views of the same 64 by 64 pixel patch at the edge of the bicycle tyre. First: the photo, dark tyre with knobbly tread on a grey road. Second: the 256 by 256 low-resolution mask as square blocks. Third: the final mask, almost the same shape with slightly smoother steps. Fourth: the probability map, white inside and black outside, with a thin grey edge" loading="lazy" /><figcaption>The tyre edge in four views. The final mask (third) is the 256 × 256 grid (second) with its steps smoothed; it adds no new detail. The probability (fourth) is uncertain only in a thin band at the edge.</figcaption></figure>

```text
ViT-H: low-resolution logits (256, 256); one cell covers 2.50 x 2.50 photo pixels
ViT-H: wheel mask edge 1,060 pixels long; pixels with probability between 0.1 and 0.9: 3,768; mean width of the soft band 3.55 pixels
ViT-H: the final mask and the 256 x 256 cell mask (blown up without interpolation) differ in 648 pixels, 1.9% of the mask area
```

The photo is 640 pixels wide, so one cell covers 2.5 × 2.5 photo pixels. The final mask and the blocky cell mask differ in only 1.9% of the mask's pixels. Interpolation rounds the corners of the blocks, but it cannot add a knob of the tread that the grid did not have.

The "soft band" is the strip where SAM is unsure: the probability is between 0.1 and 0.9. We divide its area by the length of the edge to get its average width. It is 3.55 pixels for ViT-H and 8.54 for ViT-B. This tells how unsure SAM is, not how wrong it is. To measure the error, we need a picture where we know the true edge.

> [!DEFINITION] Logit and probability
> The decoder outputs a **logit** for each pixel: any number, positive for "in" and negative for "out". The sigmoid function turns it into a **probability** between 0 and 1. A logit of 0 is a probability of 0.5, the threshold of the mask.

So we drew a dark block with teeth on its top edge, 16 pixels high. The teeth and the gaps between them have the same width $$t$$. We graded tooth recall and gap fill, as for the spokes:

```text
model       t  tooth recall  gap fill   edge error (no teeth)
ViT-H    none                                         2.27 px
ViT-H     1 px         0.968     0.968
ViT-H     2 px         0.986     0.989
ViT-H     4 px         0.993     0.985
ViT-H     8 px         0.916     0.469
ViT-H    16 px         0.384     0.011
ViT-H    32 px         0.807     0.004
```

<figure><img src="/img/papers/sam/p6-teeth.png" alt="Four zoomed crops of a dark block with teeth on top, overlaid with the ViT-H mask in pink. Teeth of 2 and 4 pixels: the mask is a straight band that covers teeth and gaps alike. Teeth of 8 pixels: the mask follows the teeth with rounded corners and partly fills the gaps. Teeth of 16 pixels: the mask covers only a low rounded bump inside each tooth" loading="lazy" /><figcaption>The edge with teeth, ViT-H. Up to 4 pixels the mask draws a straight line over the tips. At 8 pixels it starts to follow the teeth, with round corners. At 16 pixels it cuts the teeth down to rounded bumps.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="The edge with teeth. Tooth recall and gap fill against the tooth width. Up to 4 pixels the mask is a straight line over the tips of the teeth (both near 1). At 8 pixels it starts to follow them. At 32 pixels it follows them, but with rounded corners."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="580" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0</text><line class="grid" x1="64" y1="210.0" x2="580" y2="210.0"/><text class="t-tick" x="56.0" y="214.0" text-anchor="end">0.25</text><line class="grid" x1="64" y1="150.0" x2="580" y2="150.0"/><text class="t-tick" x="56.0" y="154.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="90.0" x2="580" y2="90.0"/><text class="t-tick" x="56.0" y="94.0" text-anchor="end">0.75</text><line class="grid" x1="64" y1="30.0" x2="580" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.00</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">1</text><text class="t-tick" x="167.2" y="290.0" text-anchor="middle">2</text><text class="t-tick" x="270.4" y="290.0" text-anchor="middle">4</text><text class="t-tick" x="373.6" y="290.0" text-anchor="middle">8</text><text class="t-tick" x="476.8" y="290.0" text-anchor="middle">16</text><text class="t-tick" x="580.0" y="290.0" text-anchor="middle">32</text><line class="axis" x1="64" y1="270" x2="580" y2="270"/><polyline class="l1" points="64.0,37.6 167.2,33.4 270.4,31.7 373.6,50.1 476.8,177.9 580.0,76.3"/><g class="mark"><title>ViT-H tooth recall, 1: 0.97</title><circle class="s1 ring" cx="64.0" cy="37.6" r="5"/></g><g class="mark"><title>ViT-H tooth recall, 2: 0.99</title><circle class="s1 ring" cx="167.2" cy="33.4" r="5"/></g><g class="mark"><title>ViT-H tooth recall, 4: 0.99</title><circle class="s1 ring" cx="270.4" cy="31.7" r="5"/></g><g class="mark"><title>ViT-H tooth recall, 8: 0.92</title><circle class="s1 ring" cx="373.6" cy="50.1" r="5"/></g><g class="mark"><title>ViT-H tooth recall, 16: 0.38</title><circle class="s1 ring" cx="476.8" cy="177.9" r="5"/></g><g class="mark"><title>ViT-H tooth recall, 32: 0.81</title><circle class="s1 ring" cx="580.0" cy="76.3" r="5"/></g><polyline class="l2" points="64.0,37.6 167.2,32.6 270.4,33.6 373.6,157.5 476.8,267.4 580.0,269.0"/><g class="mark"><title>ViT-H gap fill, 1: 0.97</title><circle class="s2 ring" cx="64.0" cy="37.6" r="5"/></g><g class="mark"><title>ViT-H gap fill, 2: 0.99</title><circle class="s2 ring" cx="167.2" cy="32.6" r="5"/></g><g class="mark"><title>ViT-H gap fill, 4: 0.98</title><circle class="s2 ring" cx="270.4" cy="33.6" r="5"/></g><g class="mark"><title>ViT-H gap fill, 8: 0.47</title><circle class="s2 ring" cx="373.6" cy="157.5" r="5"/></g><g class="mark"><title>ViT-H gap fill, 16: 0.01</title><circle class="s2 ring" cx="476.8" cy="267.4" r="5"/></g><g class="mark"><title>ViT-H gap fill, 32: 0.00</title><circle class="s2 ring" cx="580.0" cy="269.0" r="5"/></g><polyline class="l3" points="64.0,96.8 167.2,59.7 270.4,55.2 373.6,71.5 476.8,200.9 580.0,72.5"/><g class="mark"><title>ViT-B tooth recall, 1: 0.72</title><circle class="s3 ring" cx="64.0" cy="96.8" r="5"/></g><g class="mark"><title>ViT-B tooth recall, 2: 0.88</title><circle class="s3 ring" cx="167.2" cy="59.7" r="5"/></g><g class="mark"><title>ViT-B tooth recall, 4: 0.89</title><circle class="s3 ring" cx="270.4" cy="55.2" r="5"/></g><g class="mark"><title>ViT-B tooth recall, 8: 0.83</title><circle class="s3 ring" cx="373.6" cy="71.5" r="5"/></g><g class="mark"><title>ViT-B tooth recall, 16: 0.29</title><circle class="s3 ring" cx="476.8" cy="200.9" r="5"/></g><g class="mark"><title>ViT-B tooth recall, 32: 0.82</title><circle class="s3 ring" cx="580.0" cy="72.5" r="5"/></g><polyline class="l4" points="64.0,97.1 167.2,59.7 270.4,60.3 373.6,168.2 476.8,263.0 580.0,268.8"/><g class="mark"><title>ViT-B gap fill, 1: 0.72</title><circle class="s4 ring" cx="64.0" cy="97.1" r="5"/></g><g class="mark"><title>ViT-B gap fill, 2: 0.88</title><circle class="s4 ring" cx="167.2" cy="59.7" r="5"/></g><g class="mark"><title>ViT-B gap fill, 4: 0.87</title><circle class="s4 ring" cx="270.4" cy="60.3" r="5"/></g><g class="mark"><title>ViT-B gap fill, 8: 0.42</title><circle class="s4 ring" cx="373.6" cy="168.2" r="5"/></g><g class="mark"><title>ViT-B gap fill, 16: 0.03</title><circle class="s4 ring" cx="476.8" cy="263.0" r="5"/></g><g class="mark"><title>ViT-B gap fill, 32: 0.01</title><circle class="s4 ring" cx="580.0" cy="268.8" r="5"/></g><line class="grid" x1="586.0" y1="72.5" x2="596.0" y2="72.5"/><rect class="s3" x="600.0" y="67.5" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="76.5" text-anchor="start">ViT-B tooth recall: 0.82</text><line class="grid" x1="586.0" y1="76.3" x2="596.0" y2="89.5"/><rect class="s1" x="600.0" y="84.5" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="93.5" text-anchor="start">ViT-H tooth recall: 0.81</text><line class="grid" x1="586.0" y1="268.8" x2="596.0" y2="268.8"/><rect class="s4" x="600.0" y="263.8" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="272.8" text-anchor="start">ViT-B gap fill: 0.01</text><line class="grid" x1="586.0" y1="269.0" x2="596.0" y2="285.8"/><rect class="s2" x="600.0" y="280.8" width="10" height="10" rx="2"/><text class="t-note" x="616.0" y="289.8" text-anchor="start">ViT-H gap fill: 0.00</text><text class="t-tick" x="322.0" y="310.0" text-anchor="middle">tooth width = gap width (pixels, in a 1024 × 1024 picture)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">share of pixels</text></svg><figcaption>Tooth recall and gap fill against the tooth width. Up to 4 pixels both are near 1: the mask is a straight line over the tips. At 8 pixels the mask starts to follow the teeth. At 16 pixels it keeps only 38% of the tooth pixels (ViT-H).</figcaption></figure>

Up to 4 pixels, the mask is a straight line over the tips: recall and gap fill both near 1. At 8 pixels, two cells per tooth, the mask starts to follow the teeth. Even at 32 pixels, the mask misses 19% of the tooth pixels, mostly at the sharp corners. Even a straight edge with no teeth is off by 2.27 pixels on average.

A zoom-in method could do better. It would cut a window around the edge from the full photo and run a second, sharper pass on it. SAM chose one pass for speed.

> [!TAKEAWAYS] Key takeaways
> - **The grid limits the detail:** the decoder gives scores for 256 × 256 cells, and the final mask is that map made larger. What the model learned plays a part too.
> - **Thin things fail in two ways.** On our drawn wheel, spokes of 1 and 2 pixels are missed (recall 0.000 and 0.208). From 6 pixels on, the whole disc is filled (gap fill 1.000).
> - **Islands are common in raw masks.** In 34% to 82% of our single-click masks there are stray pieces under 100 pixels. Filters and a clean-up remove most of them.
> - **Edges lose their detail.** Teeth up to 4 pixels wide vanish under a straight line.
> - **A good average can hide a total failure.** Almost without spokes, the wheel still got an IoU of 0.835.

## Check yourself

<details>
<summary>A photo has 2048 × 1536 pixels. How many photo pixels does one cell of the grid cover on each side?</summary>

The longer side fills the grid, so it is $$2048 / 256 = 8$$ pixels. A wire of 3 pixels is much thinner than a cell, so it is easily lost.

</details>

<details>
<summary>A mask has a spoke recall of 1.0 and a gap fill of 1.0. What does it look like?</summary>

A solid disc. It covers all the spokes and also everything between them.

</details>

<details>
<summary>A mask of 10,000 pixels has one island of 4 pixels that vanishes at the cut-off +1. Does the stability filter catch it?</summary>

No. If nothing else changes, the stability is $$9{,}996 / 10{,}000 = 0.9996$$, far above 0.95. Single islands need the clean-up step, which removes every piece under 100 pixels.

</details>

## Try it yourself

Draw a comb on squared paper with teeth of one square and gaps of one square. Now lay a coarser net over it, where each cell covers 2 × 2 squares, and colour each cell fully or not at all. Can any colouring show the teeth? This is a part of the decoder's problem. Its cells hold scores and not only yes or no, which helps a little.

**Next:** [When to use SAM](sam-when-to-use-sam.md) looks at the other limits of the paper: many clicks, slow pictures, and names.


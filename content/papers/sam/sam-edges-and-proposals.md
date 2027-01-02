---
title: "Edges and Proposals: Old Jobs for a New Model"
description: "SAM has no output for edges and no list of objects. With a grid of clicks and a few lines of code it does both jobs. We build the two pipelines and learn to read ODS, R50 and average recall."
part: 5.4
covers: "§7.2, §7.3, Tables 3 and 4, Figure 10, Appendices D.2 and D.3"
date: 2026-10-17
tags: [sam, segmentation, evaluation, zero-shot, computer-vision]
---

SAM marks the pixels of the thing that you point at. A click on a shirt button can mean the button, the shirt or the whole person, so SAM offers three masks. To compare two masks, we use IoU: the shared pixels, divided by the pixels in either mask.

That is all it does. Nobody trained it to draw edges or to list the objects in a photo. **Can a model that only cuts do these two old jobs of computer vision, and how do you grade the result?** Each job needs a trick with the clicks and a score of its own.

## Edges {§7.2}

> [!PAPER] · §7.2 · page 10 · details in Appendix D.2, page 21
> [![The Approach paragraph of 7.2: a 16 by 16 grid of foreground points gives 768 masks, NMS removes duplicates, and edge maps come from Sobel filtering of unthresholded mask probability maps, with edge NMS](/img/papers/sam/p5-72-approach.png)](/img/papers/sam/p5-72-approach.png)
>
> [![Appendix D.2: BSDS500 with annotations from five subjects, the metrics ODS, OIS, AP and R50, and the method: no filter, NMS, a Sobel filter, values kept only on the outer boundary pixels of a mask, a pixel-wise max, normalization and edge NMS](/img/papers/sam/p5-d2.png)](/img/papers/sam/p5-d2.png)
>
> **What it says:** SAM gets "a 16×16 regular grid of foreground points", which gives "768 predicted masks (3 per point)". "Redundant masks are removed by NMS". Edges come from "Sobel filtering of unthresholded mask probability maps", kept only where they meet the "outer boundary pixels" of a mask, then "a pixel-wise max" over all masks, and "edge NMS" to thin them. The test set is BSDS500, with edges from "five different subjects", scored by ODS, OIS, AP and R50.
>
> **What it means:**
>
> SAM has no "edge" output. But a mask has an edge by definition: the line where it stops. So the trick is to make many masks, everywhere in the picture, and collect their outlines. A grid of 16 × 16 points covers the picture evenly, and each point gives three masks, often a part, a larger part and the whole.
>
> Many masks repeat: two neighbouring points on the same wall give the same wall. NMS removes the copies. Then each remaining mask gives its outline. The outlines of all masks are stacked, and at each pixel the strongest one wins.
>
> "Unthresholded probability maps" is a detail with a reason. A mask cut at 0.5 has a hard, jagged step. The probability itself rises smoothly from 0 to 1 across the edge. The Sobel filter measures the slope of that rise, which gives a soft line with a strength, as a real edge detector does.

> [!DEFINITION] Edge detection
> A task that marks the pixels where one region of a picture ends and another begins: the outline of objects and the borders between surfaces. The output is an **edge map**: a grey picture where bright means "edge here".

> [!DEFINITION] Non-maximum suppression (NMS)
> A clean-up step for many overlapping answers. Sort the answers by score; keep the best; remove every other answer that overlaps it more than a threshold; repeat. For masks and boxes, the overlap is the IoU of their boxes. **Edge NMS** is a version for edge maps: across an edge, keep only the brightest pixel, so a thick line becomes one pixel wide.

The Sobel filter is from 1968, the oldest row of Table 3. It measures how fast the brightness changes. It slides two small tables of weights over the picture:

$$
S_x = \begin{bmatrix} -1 & 0 & +1 \\ -2 & 0 & +2 \\ -1 & 0 & +1 \end{bmatrix}, \qquad S_y = S_x^{\top}, \qquad E = \sqrt{(S_x * I)^2 + (S_y * I)^2}
$$

$$I$$ is the picture (here, one mask's probability map), and $$*$$ means "slide the table over the picture and take the weighted sum at each place". $$S_x * I$$ is the change from left to right; $$S_y * I$$ is the change from top to bottom. $$E$$ combines them into one strength, whatever the direction of the edge.

A tiny example. Three columns of a probability map read 0.0, 0.5, 1.0 in all three rows. $$S_x$$ gives $$(-1 - 2 - 1) \times 0.0 + (1 + 2 + 1) \times 1.0 = 4.0$$ at the middle column. $$S_y$$ gives 0, because nothing changes from top to bottom. So $$E = 4.0$$ there: a strong vertical edge. On a flat region of all 1.0, both are 0.

We built this pipeline on our photo of two cats. We have no BSDS500 here, so there is no score, only a picture. We compared it with the Sobel filter applied to the photo itself, the 1968 baseline:

```text
16 x 16 grid -> 768 masks (3 per point), no filter by predicted IoU or stability; 57 left after box NMS 0.7
SAM edge map: 17,338 edge pixels above 0.1 after thinning; Sobel on the photo: 33,837
```

Only 57 of the 768 masks survive NMS. The cat photo has few objects, so most points repeat a mask of a cat, a remote or the blanket. After thinning, the Sobel filter on the photo marks 33,837 pixels above 0.1, and SAM's map marks 17,338, about half.

<figure><img src="/img/papers/sam/p5-edges.png" alt="Three panels: the photo of two cats on a pink blanket with two remotes; the Sobel filter on the photo, full of fine lines from the blanket's texture and the fur; and SAM's edge map, with clean outlines of the cats, the remotes and the blanket folds" loading="lazy" /><figcaption>Left: the photo. Middle: the Sobel filter on the photo, thinned. It marks every change of brightness, including the texture of the blanket and the fur. Right: the edges of SAM's masks, thinned. It marks the borders between things. The dotted patches on the fur come from masks with ragged edges there.</figcaption></figure>

The difference is the whole point of the experiment. The Sobel filter on the photo sees brightness, so every stripe of fur is an edge. The Sobel filter on SAM's masks sees *things*, because each mask is a thing. Our code follows Appendix D.2, with one difference. It keeps slopes on both sides of the mask's border, and the paper keeps the outer side.

Then it scales the map to the range 0 to 1 and thins the edges. The box-NMS threshold (0.7) and the exact edge-NMS settings are our choices, because the paper does not give them.

## How edges are scored

> [!PAPER] · Table 3 · page 10
> [![Figure 10 and Table 3 of the paper: two BSDS500 photos, their human edges and SAM's edges; then a table of ODS, OIS, AP and R50 for HED, EDETR, the Sobel filter, Canny, Felz-Hutt and SAM](/img/papers/sam/p5-fig10-table3.png)](/img/papers/sam/p5-fig10-table3.png)
>
> [![The Results paragraph of 7.2: SAM predicts more edges than the ground truth, R50 is high at the cost of precision, and SAM lags methods that learn which edges to suppress](/img/papers/sam/p5-72-results.png)](/img/papers/sam/p5-72-results.png)
>
> **What it says:** "SAM was not trained to predict edge maps". In Table 3, SAM gets ODS .768, OIS .786, AP .794 and R50 .928. The Sobel filter gets .539 and Canny .600. HED, trained on BSDS500, gets .788, and EDETR .840 (the usual name is EDTER). "SAM predicts more edges", so "recall at 50% precision (R50) is high, at the cost of precision". It lags methods that learn "which edges to suppress".
>
> **What it means:**
>
> Look at Figure 10. The people who drew BSDS500 drew only the main outlines. SAM also draws the windows of the building and the small leaves. Many of these edges are real, but the people did not draw them, so the score counts them as false alarms.
>
> The numbers make this exact. SAM is far above every older zero-shot method (.768 against .539 to .610) and close to HED (.788), a 2015 network trained on BSDS500 itself. EDTER, a 2022 network trained on BSDS500, is clearly better (.840). It has learned the taste of the BSDS annotators: which edges they leave out. SAM's R50 (.928) is as high as EDTER's (.930): when SAM is allowed to be half right, it finds almost every edge.

The four metrics come from two counts, precision and recall:

$$
P = \frac{\text{true edge pixels found}}{\text{edge pixels predicted}}, \qquad R = \frac{\text{true edge pixels found}}{\text{true edge pixels}}, \qquad F = \frac{2 P R}{P + R}
$$

Precision $$P$$ asks "of what I marked, how much was right?". Recall $$R$$ asks "of what was there, how much did I find?". The F-score combines them, and it is high only when both are high. A predicted pixel counts as right if it can be matched to a human edge pixel a small distance away. BSDS500 has about five human drawings for each photo. A pixel is right if it matches any one of them, and recall counts the edge pixels of all the drawings.

A tiny example. The people drew 100 edge pixels. A model marks 150 pixels, and 90 of them match. Then $$P = 90 / 150 = 0.60$$, $$R = 90 / 100 = 0.90$$, and $$F = 2 \times 0.60 \times 0.90 / 1.50 = 0.72$$. A model that marks more edges raises $$R$$ and lowers $$P$$. That is SAM's profile.

An edge map is grey, not black and white, so a threshold decides which pixels count as "marked". Each metric handles the threshold differently:

- **ODS** (optimal dataset scale): one threshold for the whole dataset, the one that gives the best F. Report that F.
- **OIS** (optimal image scale): the best threshold for each picture separately. It is higher than the ODS for every method in Table 3 that reports both.
- **AP** (average precision): sweep all thresholds, draw precision against recall, and take the area under the curve.
- **R50**: the recall at the threshold where precision is 50%.

So R50 rewards a model that finds every edge even with many false alarms, and ODS punishes those false alarms. SAM's high R50 and lower ODS tell the same story as the picture: SAM finds more edges than people draw.

> [!DEFINITION] Precision and recall
> **Precision** is the share of the model's answers that are correct. **Recall** is the share of the correct answers that the model found. A model that answers "everything" has perfect recall and poor precision; a model that answers only when it is sure has the opposite.

## Object proposals {§7.3}

> [!PAPER] · §7.3 · page 10
> [![Section 7.3: the standard average recall metric on LVIS v1, chosen for its large number of categories, against a ViTDet detector, a baseline shown to game AR](/img/papers/sam/p5-73-ar.png)](/img/papers/sam/p5-73-ar.png)
>
> **What it says:** the team computes "the standard average recall (AR) metric on LVIS v1", because its "large number of categories" makes a hard test. The baseline is a ViTDet detector. It corresponds to a method "that was shown to game AR", so it is a demanding comparison.
>
> **What it means:**
>
> An object proposal is a guess: "there may be an object here". Old detection systems worked in two steps. First, a cheap method listed about a thousand guesses per picture. Then a slow classifier looked at each guess and named it. If the first step missed an object, the second step could never find it. So a proposal method is graded on one thing: did it miss anything?
>
> That is recall. Precision does not matter much here, because the classifier will throw away the bad guesses. LVIS has 1,203 categories, from "person" to "mushroom" and "pocket watch". A proposal method must catch all of them without knowing any names.
>
> "Game AR" is honest language. A trained detector, used as a proposal method, already knows the categories of LVIS. Its guesses are excellent on exactly the objects that the test counts. So this baseline is hard to beat.

> [!DEFINITION] Object proposal
> A mask or box that marks a place where an object may be, with no name attached. A proposal method returns many of them per picture, here up to 1,000, and is judged by how many real objects they cover.

Average recall is recall, averaged over strictness. An object counts as "found" if some proposal overlaps it with an IoU of at least $$t$$. Then:

$$
\text{AR@1000} = \frac{1}{10} \sum_{t \in \{0.50, 0.55, \ldots, 0.95\}} \text{Recall}(t), \qquad \text{Recall}(t) = \frac{\#\{\text{objects with a proposal of IoU} \ge t\}}{\#\{\text{objects}\}}
$$

"@1000" means that only the top 1,000 proposals of each picture count. $$t$$ takes 10 values, from loose (0.50: half the overlap is enough) to strict (0.95: almost exact). The average over $$t$$ rewards a proposal method that finds objects *and* outlines them well.

A tiny example with 4 objects. The best proposals have IoUs of 0.97, 0.82, 0.66 and 0.40 with them. From $$t = 0.50$$ to $$0.65$$, three objects are found: recall 0.75. From $$t = 0.70$$ to $$0.80$$: two, recall 0.50. From $$t = 0.85$$: one, recall 0.25. The ten recalls are 0.75, 0.75, 0.75, 0.75, 0.50, 0.50, 0.50, 0.25, 0.25, 0.25, and their mean is AR = 0.525.

> [!PAPER] · §D.3 · page 21
> [![Appendix D.3, method: no image crops, no filtering by predicted IoU and stability, a 64 by 64 point grid and an NMS threshold of 0.9, about 900 masks per image, ranked by the average of confidence and stability](/img/papers/sam/p5-d3.png)](/img/papers/sam/p5-d3.png)
>
> **What it says:** the team uses "a 64×64 point grid and an NMS threshold of 0.9", which "produces ∼900 masks per image on average". There is no filter by predicted IoU or stability. With more than 1,000 masks, they rank them by "the average of their confidence and stability scores" and keep the top 1,000.
>
> **What it means:**
>
> 64 × 64 points with 3 masks each is 12,288 masks per picture. The NMS threshold of 0.9 is very loose: it removes a mask only if its box is almost identical to a better mask's box. Proposals want many guesses, so the team keeps more near-copies than usual. Still, only about 900 of the 12,288 masks stay, 7.3%.
>
> "Stability" is a score that SAM's automatic mask generator uses ([which masks to keep](sam-which-masks-to-keep.md)). Cut the mask's probability map at a slightly higher and a slightly lower level, and compare the two masks. A good mask has a sharp edge, so both cuts give almost the same mask.

> [!DEFINITION] Stability score
> The IoU between the mask cut at logit +1 and the mask cut at logit −1 (the logit is the raw score before the sigmoid). A crisp mask barely changes between the two cuts and scores near 1. A blurry, unsure mask changes a lot and scores lower.

> [!PAPER] · Table 4 · page 10
> [![Table 4: mask AR@1000 on LVIS v1 for ViTDet-H, single-output SAM and SAM, overall, by size and by category frequency](/img/papers/sam/p5-table4.png)](/img/papers/sam/p5-table4.png)
>
> [![The Results paragraph of 7.3: SAM outperforms ViTDet-H on medium and large objects and on rare and common objects; the single-output SAM is worse on all AR metrics](/img/papers/sam/p5-73-results.png)](/img/papers/sam/p5-73-results.png)
>
> **What it says:** ViTDet-H gets AR@1000 63.0 overall and SAM 59.3. SAM "outperforms ViTDet-H on medium and large objects". The table agrees for medium objects (81.6 against 80.8). For large objects, it shows 86.9 against 87.0, a tie. SAM also wins on "rare and common objects" (65.8 against 58.3, 63.9 against 63.3). It is behind on small objects (45.5 against 51.7) and frequent ones (59.1 against 63.1). The single-output SAM, at 54.9, is "significantly worse than SAM on all AR metrics".
>
> **What it means:**
>
> The pattern fits the story of habits. ViTDet trained on LVIS. Frequent categories have thousands of training examples, so ViTDet knows them well; it also learned how LVIS annotators draw small things. On rare categories, ViTDet saw only a few examples, and SAM, which knows no categories at all, wins by 7.5 points.
>
> The single-output row shows what three answers bring. Three masks per point give proposals at three scales from one click: the button, the shirt and the person. One mask per point gives one scale. Even with a denser grid of 128 × 128 points, the single-output model loses 4.4 points overall. (The team also had to change the NMS settings for it, so the two rows differ in more than one thing.)

> [!DEFINITION] Small, medium and large objects
> The size classes of COCO and LVIS. Small objects have an area below 32 × 32 = 1,024 pixels, large objects above 96 × 96 = 9,216 pixels, and medium objects are in between.

We ran a small version on all 111 objects of our 16 COCO pictures. To save time, we used a grid of 32 × 32 points, not 64 × 64, with the same NMS threshold, ranking and limit:

```text
  image 139: 3,072 masks -> 430 after box NMS 0.9; 20 objects drawn by people
  image 285: 3,072 masks -> 165 after box NMS 0.9; 1 objects drawn by people
  ...
  image 1503: 3,072 masks -> 293 after box NMS 0.9; 5 objects drawn by people
ground-truth objects: 111 (small 41, medium 40, large 30); proposals per image: mean 306
recall at each IoU threshold (top 1000): 0.50 0.820, 0.55 0.793, 0.60 0.748, 0.65 0.730, 0.70 0.667, 0.75 0.622, 0.80 0.568, 0.85 0.441, 0.90 0.234, 0.95 0.072
AR@1000 = mean of the 10 recalls = 0.569   (AR@100 = 0.458)
AR@1000 by size: small 0.329, medium 0.647, large 0.793
```

<figure class="fig"><svg viewBox="0 0 780 300" role="img" aria-label="Recall of our SAM proposals at each of the ten IoU thresholds, from 0.50 to 0.95. Average recall is the mean of the ten bars: 0.569."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="580" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0.00</text><line class="grid" x1="64" y1="195.0" x2="580" y2="195.0"/><text class="t-tick" x="56.0" y="199.0" text-anchor="end">0.25</text><line class="grid" x1="64" y1="140.0" x2="580" y2="140.0"/><text class="t-tick" x="56.0" y="144.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="85.0" x2="580" y2="85.0"/><text class="t-tick" x="56.0" y="89.0" text-anchor="end">0.75</text><line class="grid" x1="64" y1="30.0" x2="580" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1.00</text><g class="mark"><title>IoU threshold 0.50: recall 0.820</title><rect class="s1" x="82.0" y="69.6" width="32.0" height="180.4" rx="3"/></g><text class="t-tick" x="98.0" y="268.0" text-anchor="middle">0.50</text><text class="t-tick" x="98.0" y="63.6" text-anchor="middle">0.82</text><g class="mark"><title>IoU threshold 0.55: recall 0.793</title><rect class="s1" x="133.8" y="75.6" width="32.0" height="174.4" rx="3"/></g><text class="t-tick" x="149.8" y="268.0" text-anchor="middle">0.55</text><text class="t-tick" x="149.8" y="69.6" text-anchor="middle">0.79</text><g class="mark"><title>IoU threshold 0.60: recall 0.748</title><rect class="s1" x="185.6" y="85.5" width="32.0" height="164.5" rx="3"/></g><text class="t-tick" x="201.6" y="268.0" text-anchor="middle">0.60</text><text class="t-tick" x="201.6" y="79.5" text-anchor="middle">0.75</text><g class="mark"><title>IoU threshold 0.65: recall 0.730</title><rect class="s1" x="237.3" y="89.5" width="32.0" height="160.5" rx="3"/></g><text class="t-tick" x="253.3" y="268.0" text-anchor="middle">0.65</text><text class="t-tick" x="253.3" y="83.5" text-anchor="middle">0.73</text><g class="mark"><title>IoU threshold 0.70: recall 0.667</title><rect class="s1" x="289.1" y="103.3" width="32.0" height="146.7" rx="3"/></g><text class="t-tick" x="305.1" y="268.0" text-anchor="middle">0.70</text><text class="t-tick" x="305.1" y="97.3" text-anchor="middle">0.67</text><g class="mark"><title>IoU threshold 0.75: recall 0.622</title><rect class="s1" x="340.9" y="113.2" width="32.0" height="136.8" rx="3"/></g><text class="t-tick" x="356.9" y="268.0" text-anchor="middle">0.75</text><text class="t-tick" x="356.9" y="107.2" text-anchor="middle">0.62</text><g class="mark"><title>IoU threshold 0.80: recall 0.568</title><rect class="s1" x="392.7" y="125.1" width="32.0" height="124.9" rx="3"/></g><text class="t-tick" x="408.7" y="268.0" text-anchor="middle">0.80</text><text class="t-tick" x="408.7" y="119.1" text-anchor="middle">0.57</text><g class="mark"><title>IoU threshold 0.85: recall 0.441</title><rect class="s1" x="444.4" y="152.9" width="32.0" height="97.1" rx="3"/></g><text class="t-tick" x="460.4" y="268.0" text-anchor="middle">0.85</text><text class="t-tick" x="460.4" y="146.9" text-anchor="middle">0.44</text><g class="mark"><title>IoU threshold 0.90: recall 0.234</title><rect class="s1" x="496.2" y="198.5" width="32.0" height="51.5" rx="3"/></g><text class="t-tick" x="512.2" y="268.0" text-anchor="middle">0.90</text><text class="t-tick" x="512.2" y="192.5" text-anchor="middle">0.23</text><g class="mark"><title>IoU threshold 0.95: recall 0.072</title><rect class="s1" x="548.0" y="234.1" width="32.0" height="15.9" rx="3"/></g><text class="t-tick" x="564.0" y="268.0" text-anchor="middle">0.95</text><text class="t-tick" x="564.0" y="228.1" text-anchor="middle">0.07</text><line class="l2" x1="58" y1="124.7" x2="588" y2="124.7" style="stroke-dasharray:5 4"/><text class="t-s2" x="594.0" y="128.7" text-anchor="start">AR@1000 = mean = 0.569</text><text class="t-tick" x="322.0" y="290.0" text-anchor="middle">IoU threshold: how close a proposal must be to count as "found"</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">recall: share of the 111 objects found</text></svg><figcaption>Recall of our SAM proposals at each of the ten IoU thresholds. At 0.50, almost every object has a matching proposal. At 0.95, few proposals are almost exact. Average recall is the mean of the ten bars.</figcaption></figure>

Our grid gives 3,072 masks per picture, and NMS leaves between 143 and 560 (306 on average). So our "AR@1000" never reaches its limit of 1,000; the paper's denser grid gives about 900. Even so, 82% of the 111 objects have a proposal with IoU at least 0.5. At the strict end, only 7.2% have a proposal with IoU at least 0.95. Part of that is COCO itself: its polygons are coarse, and a crisp SAM mask cannot match them pixel for pixel.

Our AR@1000 is 0.569, and the pattern by size is the paper's pattern: small objects 0.329, medium 0.647, large 0.793. The paper reports 59.3 on LVIS, in percent. Our 16 pictures, our sparser grid and COCO's masks make the two numbers different experiments, so we do not compare them directly.

<figure><img src="/img/papers/sam/p5-proposals.png" alt="Two copies of one COCO photo. Left: the outlines of the objects that people drew, each in a colour. Right: for each object, the best proposal of SAM, filled in the same colour, with its IoU written on it" loading="lazy" /><figcaption>Left: the objects that people drew in one of our COCO pictures. Right: for each object, the best of SAM's proposals, with its IoU. SAM was told nothing about these objects; the grid of points found them.</figcaption></figure>

> [!TAKEAWAYS] Key takeaways
> - **Edges from masks:** many clicks, many masks, and the outline of each one. SAM gets an ODS of .768 on BSDS500. The Sobel filter on the photo gets .539, and HED, trained on that set, gets .788.
> - **SAM draws more edges than people do.** So its recall is high (R50 .928), and its precision is lower.
> - **Proposals:** up to 1,000 masks for each picture, graded only by what they miss. SAM gets an AR@1000 of 59.3, and a detector trained on LVIS gets 63.0.
> - **SAM wins on rare objects** (65.8 against 58.3), because it never learned which objects are common.
> - **Three masks for each click matter here too.** With one mask, the score falls to 54.9.

## Check yourself

<details>
<summary>People drew 200 edge pixels. A model marks 400 and hits 180. What are <i>P</i>, <i>R</i> and <i>F</i>?</summary>

$$P = 180 / 400 = 0.45$$, $$R = 180 / 200 = 0.90$$ and $$F = 2 \times 0.45 \times 0.90 / 1.35 = 0.60$$.

</details>

<details>
<summary>Why does an edge map from masks ignore the stripes in the fur?</summary>

A stripe is a change of brightness, but it is not the border of a thing. SAM gives masks of things, so only their borders appear.

</details>

<details>
<summary>Why is recall, and not precision, the right score for proposals?</summary>

A later step throws away the bad guesses. But an object that no proposal covers is lost for ever.

</details>

## Try it yourself

Use the Sobel example. Three columns read 0.0, 0.5, 1.0, and $$E$$ is 4.0. Now make the edge soft: 0.4, 0.5, 0.6. What is $$E$$ now? (It is $$4 \times 0.6 - 4 \times 0.4 = 0.8$$.) A sure mask gives a strong line, and an unsure one a weak line.

**Next:** [Boxes and words](sam-boxes-and-words.md) connects SAM to a detector and then to a sentence.


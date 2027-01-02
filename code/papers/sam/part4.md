---
title: "The Data Engine: Three Stages to a Billion Masks"
description: "First SAM helps people, then people help SAM, then SAM works alone. We follow the three stages, count what each one cost, and see why a person could not have done the last one."
part: 4
covers: "§4, Appendix B (Automatic mask generation model)"
date: 2026-10-17
tags: [sam, segmentation, datasets, data-engine, computer-vision]
---

A new cook starts in a kitchen. In the first weeks, the chef cooks and the new cook hands over the knives. Later, the new cook makes the easy dishes, and the chef only the hard ones. One day, the chef goes home, and the kitchen still works.

The makers of Segment Anything needed a billion masks, and a mask is the exact outline of one object in a photo. No website has them. So they let their own model, SAM, grow up like that cook. **How do you get from a model that helps a little to a model that labels eleven million photos alone?**

## Why a data engine {§4}

> [!PAPER] · §4 · page 5
> [![The opening of Section 4: segmentation masks are not abundant on the internet, so the team built a data engine with three stages: model-assisted manual annotation, semi-automatic, and fully automatic](/img/papers/sam/p4-engine-intro.png)](/img/papers/sam/p4-engine-intro.png)
>
> **What it says:** "As segmentation masks are not abundant on the internet, we built a data engine to enable the collection of our 1.1B mask dataset, SA-1B." The engine has three stages: "a model-assisted manual annotation stage", "a semi-automatic stage", and "a fully automatic stage in which our model generates masks without annotator input".
>
> **What it means:**
>
> Language models learn from text that people already wrote, and the web has trillions of words of it. Masks are rare there. A photo on a website has no outline of each object. So the team had to make the masks.
>
> Drawing masks by hand is slow, so the team used the model to help. At first, the model helps a person. Later, the person helps the model. At the end, the model works alone. Each stage makes more masks, and the masks train a better model for the next stage.

> [!DEFINITION] Data engine
> A loop that makes training data with the help of the model that the data trains. The model proposes masks, people accept or correct them, the corrected masks train a better model, and the better model proposes better masks. The paper also calls this "model-in-the-loop" annotation.

The picture collects every number that Section 4 gives for the three stages.

{{FIG:p4_engine|The three stages of the data engine with the numbers of Section 4. People drew the masks of stages 1 and 2 with SAM's help: 10.2 million masks. SAM alone drew the 1.1 billion masks of stage 3.}}

## Stage 1: assisted-manual {§4}

> [!PAPER] · §4 · page 5
> [![The Assisted-manual stage paragraph: professional annotators click foreground and background points in a browser tool powered by SAM, refine with brush and eraser, with no semantic constraints, labelling objects in order of prominence and moving on after 30 seconds](/img/papers/sam/p4-assisted-1.png)](/img/papers/sam/p4-assisted-1.png)
>
> **What it says:** "professional annotators labeled masks by clicking foreground / background object points" in a browser tool powered by SAM. They fixed the masks with "pixel-precise 'brush' and 'eraser' tools". The team "did not impose semantic constraints", and annotators labelled both "'stuff' and 'things'". Names were suggested but the team "did not collect these names". Annotators worked "in order of prominence" and moved on once a mask took "over 30 seconds".
>
> **What it means:**
>
> This is a game of clicks: a person points, and the model answers. The person clicks on an object, SAM draws a mask at once, and the person adds a point to fix it. Where SAM cannot get an edge right, the brush and the eraser change single pixels.
>
> "No semantic constraints" is the key choice. Most datasets give the annotator a list of classes, for example the 80 object types of COCO, and only objects of those classes get masks. Here, any object counts, even one with no name in a list. The team did not even save the names. So SA-1B has masks with no labels at all: only "this is one thing".
>
> The 30-second rule protects the budget. An object that takes longer is usually small or unclear. The annotator moves on, and the next picture gives more masks for the same time.

> [!DEFINITION] Stuff and things
> Two kinds of visual content. **Things** are countable objects with a clear shape: a cat, a car, a cup. **Stuff** is a region of material with no fixed shape: sky, grass, road, a blanket. Many detection datasets label only things. SAM's annotators labelled both.

> [!PAPER] · §4 · page 6
> [![The end of the Assisted-manual paragraph: SAM retrained 6 times, encoder scaled from ViT-B to ViT-H, time per mask from 34 to 14 seconds, 6.5 times faster than COCO, masks per image from 20 to 44, 4.3M masks from 120k images](/img/papers/sam/p4-assisted-2.png)](/img/papers/sam/p4-assisted-2.png)
>
> **What it says:** SAM started from "common public segmentation datasets" and was then "retrained using only newly annotated masks". The encoder "scaled from ViT-B to ViT-H", and "in total we retrained our model 6 times". The time per mask "decreased from 34 to 14 seconds", which is "6.5× faster than mask annotation for COCO" and "only 2× slower than bounding-box labeling". Masks per image "increased from 20 to 44". In total: "4.3M masks from 120k images".
>
> **What it means:**
>
> Here the loop turns. Each retrain makes SAM better, and a better SAM needs fewer correction clicks. So the same annotator draws a mask in 14 seconds in place of 34. The model grew too: it started as the smallest encoder, ViT-B, and ended as ViT-H, the largest one.
>
> The comparison with boxes is striking. A **bounding box**, the smallest frame around an object, is a cheap and common label in computer vision. A mask that costs only twice as much as a box makes masks affordable at scale.

Our script did the divisions:

```text
stage 1: 4.3M masks / 120k images = 35.8 masks per image (it grew from 20 to 44 during the stage)
time per mask: 14 s x 6.5 = 91 s for a COCO mask; 14 s / 2 = 7 s for a box with extreme points
1.1B masks by hand at 14 s each: 4.28 million hours = 488 years of work without a pause
```

The paper gives only the ratios; the 91 and 7 seconds are our arithmetic from them. The last line shows why the engine could not stay manual. Even at the best speed of stage 1, one person would need 488 years to draw SA-1B.

## Stage 2: semi-automatic {§4}

> [!PAPER] · §4 · page 6
> [![The Semi-automatic stage paragraph: increase diversity, focus on less prominent objects, confident masks detected automatically and prefilled, a bounding box detector with a generic object category, 5.9M masks in 180k images, retrained 5 times, 34 seconds per mask, 44 to 72 masks per image](/img/papers/sam/p4-semi.png)](/img/papers/sam/p4-semi.png)
>
> **What it says:** the goal was to "increase the *diversity* of masks". To focus annotators on "less prominent objects", SAM first "automatically detected confident masks", and the annotators saw images "prefilled" with them. The confident masks came from "a bounding box detector [84]" trained on stage-1 masks with "a generic 'object' category". This stage gave "5.9M masks in 180k images (for a total of 10.2M masks)", with "(5 times)" retraining. The time per mask "went back up to 34 seconds", and masks per image went "from 44 to 72 masks".
>
> **What it means:**
>
> In stage 1, people labelled objects "in order of prominence": the big, clear objects first. That is a bias. A model trained only on such masks would be weak on small, half-hidden objects. Stage 2 removes the easy work from the people, so their time goes to the hard objects.
>
> The trick has two steps. A detector, trained to find "an object" of any kind, puts boxes on the picture. SAM turns each box into a mask, and only the confident masks stay. The person sees these masks already in place and adds the rest.
>
> Why did the time go up to 34 seconds? The remaining objects are the hard ones. The number of masks per picture rose to 72, so each picture now had many more labelled objects.

> [!DEFINITION] Object detector
> A model that finds objects in a picture and draws a bounding box around each one, usually with a class name and a confidence score. YOLO ([the road to SAM](background-the-road-to-sam.md)) is a detector. So is Faster R-CNN, the one that the team used. With one generic class, "object", a detector finds things of any kind.

```text
stage 2: 5.9M new masks / 180k images = 32.8 new masks per image (72 per image with the automatic ones)
stages 1 + 2: 10.2M masks; retrains: 6 + 5 = 11
```

## Stage 3: fully automatic {§4}

> [!PAPER] · §4 · page 6
> [![The Fully automatic stage paragraph: enough masks, the ambiguity-aware model, a 32×32 regular grid of points, and the subpart, part and whole object for each point](/img/papers/sam/p4-auto-1.png)](/img/papers/sam/p4-auto-1.png)
>
> **What it says:** in the last stage, "annotation was *fully automatic*". Two things made this possible: the team had "collected enough masks", and they had the "ambiguity-aware" model. They "prompted the model with a 32×32 regular grid of points", and for a point on a part, the model "will return the subpart, part, and whole object".
>
> **What it means:**
>
> The two reasons fit together. Ten million masks made SAM good. The three outputs made SAM safe to use with no person. A click on a button can give the button, the shirt and the person, so fewer meanings are lost.
>
> A "regular grid" is a net of points at equal distances. The program clicks once on each point of the net, as a very patient annotator who clicks everywhere. On a picture of 640 × 480 pixels, the 32 × 32 points are 20 pixels apart across and 15 pixels apart down.

We did the same on our cat photo, with the released ViT-H. Each grid point is one prompt, and each prompt gives three masks:

<figure><img src="/img/papers/sam/p4-grid.png" alt="Four copies of the cat photo. The first has a net of 1,024 small green dots over the whole photo, with one red dot on the head of the left cat. The other three show the three masks of that point: the head and a front leg with a ragged edge (rejected), the cat without its tail, and the whole cat" loading="lazy" /><figcaption>The 32 × 32 grid on the cat photo, and the three masks of one grid point (red dot). Each mask carries two numbers, the predicted IoU and the stability. The filters use them.</figcaption></figure>

```text
grid: 32 x 32 = 1024 points; first point at (10.0, 7.5) px, spacing 20.0 px across and 15.0 px down
candidates: 1024 points x 3 masks = 3072
```

So the full photo gives 3,072 **candidate** masks. (The paper also runs on 20 zoomed crops, which brings the count to 9,216.) Most are poor or are copies of each other. The next lines of the paper say how SAM keeps the good ones.

> [!PAPER] · §4 · page 6
> [![The end of the Fully automatic paragraph: confident masks by the IoU prediction, stable masks by thresholding the probability map at 0.5 minus and plus delta, non-maximal suppression to filter duplicates, zoomed-in crops, and 1.1B masks in total](/img/papers/sam/p4-auto-2.png)](/img/papers/sam/p4-auto-2.png)
>
> **What it says:** the IoU prediction module is used to "select *confident* masks". Then the team "selected only *stable* masks": a mask is stable if "thresholding the probability map at 0.5 −δ and 0.5 + δ" gives similar masks. Then "non-maximal suppression (NMS)" is used to "filter duplicates". For small masks, the team also processed "zoomed-in" image crops. On all 11M images, this gave "a total of 1.1B high-quality masks".
>
> **What it means:**
>
> Three questions sort the 3,072 candidates. Is SAM sure about this mask? Does the mask keep its shape if we cut it a little differently? Is it a copy of a mask that we already have? Each question is one filter. The [next page](sam-which-masks-to-keep.md) works them out.
>
> The crops answer a fourth problem. A 32 × 32 net has holes 20 pixels wide on our photo, and much wider holes on a large SA-1B picture. A small object can fall between the points. Zooming into parts of the picture makes the net finer.

[Which masks to keep](sam-which-masks-to-keep.md) takes these rules one at a time and applies each to our candidates.

## The model that drew the masks {§B}

The SAM that you can download did not draw SA-1B. A sister model did:

> [!PAPER] · §B · page 18
> [![The Automatic mask generation model paragraph: a special version of SAM, trained on manual and semi-automatic data only, for 177,656 iterations, with point and mask prompts only, and a mask decoder of 3 layers](/img/papers/sam/p4-b-model.png)](/img/papers/sam/p4-b-model.png)
>
> **What it says:** the team "trained a special version of SAM" for this stage. It "was trained on manual and semi-automatic data only", for "177656 iterations instead of 90k", with "only point and mask prompts (no boxes)", and "the mask decoder used 3 layers instead of 2".
>
> **What it means:**
>
> The order matters. The masks of SA-1B could not come from a model trained on SA-1B, because SA-1B did not exist yet. So the generator learned from the 10.2 million masks of stages 1 and 2. The released SAM was then trained on SA-1B, the output of the generator.
>
> The other changes trade speed for quality. A third decoder layer costs time at each prompt, but this model worked offline. It never needed to answer a user in 50 ms. And because the grid uses only points, the model did not need to learn boxes.
>
> Two more changes are in the same paragraph. The training used "large-scale jitter": each picture is made larger or smaller at random, so an object comes in many sizes. And it took only 4 points for each mask, where the normal training takes 9. That made the training faster, and it did no harm when the model gets one point, as it does from the grid.

> [!TAKEAWAYS] Key takeaways
> - **The web has no masks, so the team built a data engine.** The model helps to make the data, and the data makes the model better.
> - **Stage 1:** people click with SAM's help. 4.3M masks, from 34 down to 14 seconds for each mask, 6 retrains.
> - **Stage 2:** SAM fills in the sure masks, and people add the hard objects. 5.9M masks, 5 retrains.
> - **Stage 3:** SAM alone, with a grid of 32 × 32 points. 1.1B masks on 11M pictures.
> - **A special SAM drew SA-1B.** It learned only from stages 1 and 2, because SA-1B did not exist yet.

## Check yourself

<details>
<summary>The time for each mask went from 34 to 14 seconds in stage 1, and back to 34 in stage 2. Is that a step back?</summary>

No. In stage 2, SAM had already done the easy masks. The people worked only on the hard, small and hidden objects.

</details>

<details>
<summary>Why could stage 3 work only with a model that gives three masks?</summary>

A grid point can lie on a button, a shirt and a person at the same time. With three answers, the common meanings fit, and nobody has to choose.

</details>

<details>
<summary>How many years of work are 1.1 billion masks at 14 seconds each, without a pause?</summary>

$$1.1 \times 10^9 \times 14$$ seconds are 4.28 million hours, so 488 years.

</details>

## Try it yourself

Take a photo and put a sheet with a 5 × 5 net of dots on it, or imagine one. For each dot, write down the smallest thing and the largest thing under it. How many different things do your 25 dots find, and which small things fall between the dots?

**Next:** [Which masks to keep](sam-which-masks-to-keep.md) takes the 3,072 raw masks of one photo and throws away all but 23.

<!--PAGE
slug: sam-which-masks-to-keep
title: "Which Masks to Keep: From 3,072 to 23"
description: "A program clicks 1,024 times on one photo and gets 3,072 masks. Most are copies or guesses. We rebuild the filters of the paper, work the stability score by hand and match the library mask for mask."
covers: "§4 (Fully automatic), Appendix B"
-->

A mask marks the pixels of one object. Click on a cat's paw, and SAM may outline the paw, the leg or the whole cat. So it gives three masks for each click.

In the automatic stage, a program clicks on a net of 32 × 32 points over a photo. That makes $$1{,}024 \times 3 = 3{,}072$$ masks, and many of them show the same thing. **Which of the 3,072 masks are good, which are copies, and how can a program know that with no person to ask?**

Three numbers decide: how sure SAM is, how stable the mask is, and how much it overlaps a better one.

## Appendix B: the three filters {§B}

> [!PAPER] · §B · page 18
> [![The Filtering paragraph of Appendix B: predicted IoU at a threshold of 88.0, the stability of the pair of masks thresholded at -1 and +1 at 95.0 or more, and the removal of masks that cover 95% or more of the image](/img/papers/sam/p4-b-filtering.png)](/img/papers/sam/p4-b-filtering.png)
>
> **What it says:** first, "the model's predicted IoU score at a threshold of 88.0". Second, the mask is the result of "thresholding logits at 0", and it is kept only if the IoU between its "pair of -1 and +1 thresholded masks" is "equal to or greater than 95.0". Third, masks that "covered 95% or more of an image" are removed. The thresholds were chosen for many masks and high quality "as judged by" professional annotators.
>
> **What it means:**
>
> The paper writes the thresholds as percentages: 88.0 means 0.88, and 95.0 means 0.95. Each filter uses a number that SAM already computes. The predicted IoU is the score that SAM gives to each of its masks. The stability comes from the mask logits. The size is a count of pixels.
>
> The last sentence is honest about where the numbers come from. Nothing in theory says "0.88". The team tried values, showed the results to annotators, and kept the values that gave many good masks.

> [!DEFINITION] Threshold (cut-off)
> A fixed value that turns a number into a yes or a no. "Predicted IoU above 0.88" keeps a mask with 0.91 and removes a mask with 0.85. An **IoU threshold** is a threshold on an IoU value. [IoU](sam-one-click-three-masks.md) is the overlap of two masks divided by their union.

### Filter 1: is SAM confident?

A small part of SAM, the [IoU head](sam-how-sam-learns.md), predicts how well each mask fits the object it covers. A real IoU is the number of shared pixels, divided by the number of pixels in either mask. It lies between 0 and 1.

The head must guess it, with no correct mask to look at. A score of 0.95 means "I think the IoU with the true object is about 0.95". Because it is a guess, it can come out a little above 1. Filter 1 keeps only masks with a predicted IoU above 0.88. On the cat photo:

```text
  predicted IoU > 0.88:                     2507  (removed 565)
```

565 candidates fail. Here are three of them, from the lowest score upward:

<figure><img src="/img/papers/sam/p4-reject-iou.png" alt="Three copies of the cat photo, each with one rejected mask in orange. The first covers the blanket and the sofa around both cats, with predicted IoU 0.831. The second and the third are thin pieces of the sofa at the top edge, with predicted IoU 0.841 and 0.868" loading="lazy" /><figcaption>Masks that filter 1 removes. Each has a predicted IoU under 0.88, though each is stable (stability 0.951 to 0.983). The green dot is the grid point that made the mask.</figcaption></figure>

These masks are not nonsense, but they are not clear objects either. The first one is "everything except the cats". The other two are slices of the sofa at the edge of the photo. SAM gives them a low score, so they go.

### Filter 2: is the mask stable?

The second filter asks a different question. Think of a drawing made with a soft pencil. If you trace it with a thin pen, then with a thick marker, a clear drawing gives almost the same shape twice. A fuzzy drawing gives two very different shapes. The stability score measures this.

SAM's mask is really a map of logits, one number for each pixel (a logit is the raw score before it becomes a probability). The mask is the set of pixels with a logit above 0. Now cut the same map at +1 and at −1. The pixels above +1 form a smaller mask; the pixels above −1 form a larger mask. Every pixel above +1 is also above −1, so the small mask sits inside the large one.

$$
S = \text{IoU}\big(M_{+1}, M_{-1}\big) = \frac{|M_{+1} \cap M_{-1}|}{|M_{+1} \cup M_{-1}|} = \frac{|M_{+1}|}{|M_{-1}|}, \qquad M_{c} = \{\, \text{pixels } i : \ell_i > c \,\}
$$

Read it from right to left:

- $$\ell_i$$ is the logit of pixel $$i$$: positive means "inside", negative means "outside", and far from 0 means "sure".
- $$M_c$$ is the mask cut at the value $$c$$: all pixels with a logit above $$c$$.
- $$|M_{+1}|$$ counts the pixels that are clearly inside, and $$|M_{-1}|$$ counts the pixels that are inside or nearly inside.
- Because $$M_{+1}$$ is inside $$M_{-1}$$, their intersection is $$M_{+1}$$ and their union is $$M_{-1}$$. So the IoU is a plain ratio of two counts.
- $$S$$ is near 1 when few pixels have a logit between −1 and +1. Those pixels are the unsure ones.

Section 4 describes the same rule with probabilities: cut "at 0.5 − δ and 0.5 + δ". A logit $$z$$ becomes a probability with $$p = 1 / (1 + e^{-z})$$. For $$z = 1$$, this is $$1 / (1 + 0.368) = 0.731$$. For $$z = -1$$, it is $$1 / (1 + 2.718) = 0.269$$. Both are 0.231 away from 0.5, so the two descriptions agree with $$\delta = 0.231$$:

```text
  logit +1 = probability 0.731;  logit -1 = probability 0.269  -> in the words of Section 4: 0.5 - delta and 0.5 + delta with delta = 0.231
```

A tiny example with one row of 10 pixels:

{{FIG:p4_stab_toy|Ten pixels of one mask. Three pixels have a logit above +1 and seven have a logit above −1, so the stability is 3 / 7 = 0.429. The four pixels between the two cut-offs are the unsure edge.}}

```text
one row of 10 mask logits: -4.0, -1.5, -0.6, +0.3, +1.8, +3.2, +2.5, +0.9, -0.4, -2.0
  cut at +1: 3 pixels;  cut at 0 (the mask): 5 pixels;  cut at -1: 7 pixels;  stability = 3 / 7 = 0.429
```

The mask itself has 5 pixels. But 4 of the 7 pixels near the mask sit between −1 and +1. A small change of the cut-off changes this mask a lot. The stability is 0.429, far under 0.95, and the mask is rejected. A real mask passes only if at most 5% of its "nearly inside" pixels are unsure.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_cut"></div><figcaption>The pink sheet is the cut-off, and the bars that stand above it are the mask. Move it from 0 to +1 and to −1. This mask changes from 3 to 7 pixels, so it is not stable. A good mask hardly changes.</figcaption></figure>

Now the real thing. Here are the three masks of one grid point on the head of the left cat.

```text
the three masks of grid point 205 at (270, 98):
  mask 1: 11,045 px  predicted IoU 0.612  pixels > +1:  7,441  pixels > -1: 13,022  stability 7,441 / 13,022 = 0.571  ->  rejected
  mask 2: 48,135 px  predicted IoU 1.011  pixels > +1: 47,736  pixels > -1: 48,458  stability 47,736 / 48,458 = 0.985  ->  kept
  mask 3: 50,501 px  predicted IoU 1.004  pixels > +1: 50,127  pixels > -1: 50,880  stability 50,127 / 50,880 = 0.985  ->  kept
```

Mask 1 covers the head and a front leg, with a ragged edge into the body. SAM is unsure where "the head" ends: 5,581 pixels lie between the two cut-offs. So $$S = 7{,}441 / 13{,}022 = 0.571$$, and the mask fails. Its predicted IoU of 0.612 fails too. Masks 2 and 3 are the cat without its tail and the cat with its tail. Only 722 and 753 of their pixels are unsure, so both have $$S = 0.985$$ and pass.

On the whole cat photo, filter 2 removes 380 of the 2,507 masks that passed filter 1:

```text
  and stability >= 0.95:                   2127  (removed 380)
```

Here are three of them. Blue is the sure part (logit above +1); red is the unsure band (between −1 and +1):

<figure><img src="/img/papers/sam/p4-reject-stab.png" alt="Three copies of the cat photo. In the first, the whole right cat is red, with only a small blue paw: stability 0.024. In the second, the blanket is blue with a wide red band over the sofa at the top: stability 0.802. In the third, the blanket is blue with a thinner red band at the top: stability 0.935" loading="lazy" /><figcaption>Masks that filter 2 removes, although their predicted IoU is high (0.898 to 0.999). Blue: logit above +1. Red: logit between −1 and +1, the unsure pixels. The first mask is almost all doubt: 58,299 unsure pixels around a sure paw.</figcaption></figure>

```text
unstable example: stability 1,438 / 59,737 = 0.024, predicted IoU 0.916, 58,299 pixels between -1 and +1
unstable example: stability 150,707 / 187,803 = 0.802, predicted IoU 0.898, 37,096 pixels between -1 and +1
unstable example: stability 137,460 / 146,938 = 0.935, predicted IoU 0.999, 9,478 pixels between -1 and +1
```

The first example is a good lesson. The grid point sits on a paw of the right cat. SAM is sure about the paw, and it half believes that the whole cat belongs to the mask. The IoU head gives 0.916, so filter 1 lets it pass, and only the stability catches it.

The third example has a predicted IoU of 0.999, but its edge with the sofa is unsure. The two filters see different faults, which is why the paper uses both.

{{FIG:p4_scatter|All 3,072 candidate masks of the cat photo, by predicted IoU and stability. The kept masks are in the top right box. Many masks have a high predicted IoU and a low stability, and the reverse: each filter removes masks that the other one keeps.}}

```text
stability only (ignoring the IoU filter): 2135 of 3072 pass;  both fail: 557
```

> [!DEFINITION] Stability score
> The IoU between a mask cut at a high logit (+1) and the same mask cut at a low logit (−1). It is near 1 when the mask's edge is sharp, and small when many pixels are unsure. SAM's automatic stage keeps a mask only if its stability is at least 0.95.

### Filter 3: not the whole picture

Sometimes a point on a plain background gives a mask of the whole picture. Such a mask says nothing, so masks that cover 95% or more of the picture go. On the cat photo, this filter removes nothing:

```text
  and covers < 95% of the picture:           2127  (removed 0)
```

## Appendix B: duplicates and crops {§B}

2,127 masks pass the three filters, but the photo shows only a few dozen objects. Many grid points sit on the same object, so they give the same mask again and again. The blanket under the cats is one region. But masks from 563 grid points have almost the same box as the blanket:

```text
duplicates: candidates (after the filters) whose box overlaps a final mask by more than 0.7
  final mask of 137,171 px: 1193 candidates from 563 grid points
  final mask of 57,277 px: 319 candidates from 193 grid points
  final mask of 48,240 px: 303 candidates from 164 grid points
```

> [!PAPER] · §B · page 18
> [![The Cropping paragraph of Appendix B: a 32×32 grid on the full image and 20 zoomed-in crops from 2×2 and 4×4 overlapping windows with 16×16 and 8×8 grids, removal of masks at inner crop boundaries, greedy box-based NMS within and across crops, ranked by predicted IoU and by zoom, threshold 0.7](/img/papers/sam/p4-b-cropping.png)](/img/papers/sam/p4-b-cropping.png)
>
> **What it says:** masks come from "32×32 points on the full image" and "20 additional zoomed-in image crops" from "2×2 and 4×4 partially overlapping windows" with "16×16 and 8×8 regular point grids". The team "removed masks that touch the inner boundaries" of crops. They used "greedy box-based NMS" twice: inside each crop, with the "predicted IoU to rank masks", and across crops, from the "most zoomed-in" crop first. Both used an "NMS threshold of 0.7".
>
> **What it means:**
>
> The paragraph holds two ideas. The first is NMS, the rule that removes copies. The second is the crops, which add small objects. We take NMS first.
>
> "Box-based" is a shortcut. To compare two masks exactly, you must compare every pixel. To compare their bounding boxes, you need four numbers each. A picture needs hundreds of thousands of comparisons, so the boxes save a lot of time. And two masks with almost the same box are almost always copies.

### NMS: keep the best copy

**Non-maximum suppression** is a greedy rule from object detection. Sort all masks by score, from the best down. Take the best mask and keep it. Delete every other mask whose box overlaps it with an IoU above 0.7. Then take the best mask that is left, and repeat until no mask is left.

Think of 3,072 holiday photos that show the same few faces. You sort them by quality. You keep the best photo of the first face, and you throw away all other photos of that face. Then you go to the best photo that is left, which shows a new face.

Here is our version, in a few lines. It gives the same result as the NMS of `torchvision`; the script checks this on every crop.

```python
def greedy_nms(boxes, scores, thr):
    order = scores.argsort(descending=True).tolist()      # best mask first
    keep, gone = [], set()
    iou = box_iou(boxes, boxes)                            # the IoU of every pair of boxes
    for i in order:
        if i in gone:
            continue
        keep.append(i)                                     # the best mask that is left
        for j in order:
            if j not in gone and j != i and iou[i, j] > thr:
                gone.add(j)                                # its copies go
    return keep
```

On the cat photo, NMS removes almost everything:

```text
  box NMS at 0.7 (duplicates):                 30  (removed 2097)
```

<figure><img src="/img/papers/sam/p4-nms.png" alt="Three copies of the cat photo. The first shows the kept mask of the blanket in purple. The second shows a removed copy in orange that is almost the same, with box IoU 0.889 and mask IoU 0.997. The third shows a removed copy that also covers the sofa, with box IoU 0.755 and mask IoU 0.740" loading="lazy" /><figcaption>NMS on the blanket. Left: the kept mask, with the highest predicted IoU among its copies. Middle and right: two of its 1,192 copies. Their boxes overlap the kept box by more than 0.7, so they go, even the right one, which also covers the sofa.</figcaption></figure>

```text
NMS example: duplicate with box IoU 0.889, predicted IoU 1.015 (kept mask: 1.017), mask IoU 0.997
NMS example: duplicate with box IoU 0.755, predicted IoU 1.001 (kept mask: 1.017), mask IoU 0.740
```

The right-hand copy covers a part of the sofa too, so its mask overlaps the kept mask by only 0.740. Its box overlaps by 0.755. Both numbers are above 0.7, so here the boxes and the masks give the same answer. That is not always so: two crossed skis have almost the same box and share few pixels.

The scores of 1.015 and 1.017 are above 1. The IoU head is a plain network with no limit, so it can overshoot a little when it is very sure.

> [!DEFINITION] NMS (non-maximum suppression)
> A rule that removes duplicate predictions. Sort the predictions by score. Keep the best one, and remove every prediction that overlaps it by more than a threshold (here, a box IoU of 0.7). Repeat with the best prediction that is left.

### Zoomed-in crops

On the car photo, the crops add many small masks. We resized the photo to 1500 × 1000 pixels. That is smaller than the released SA-1B pictures, whose *shortest* side is 1500. The paper cut its crops from the original high-resolution pictures; we cut ours from the resized photo.

```text
crops: 21 = 1 full picture + 4 (2 x 2) + 16 (4 x 4); sizes 921 x 671 and 503 x 378 px; points 32 x 32, 16 x 16 and 8 x 8
```

<figure><img src="/img/papers/sam/p4-crops.png" alt="Two copies of a photo of a white pickup truck parked on a street. The first shows the 20 crop windows: 4 large yellow rectangles and 16 smaller blue rectangles that overlap. The second shows 78 masks that came from the crops: windows, door, wheels, hubcaps, the kerb, small marks on the road and pieces of the wall" loading="lazy" /><figcaption>The 20 crops of the car photo and the 78 masks that survive from them. Each crop is resized to 1024 pixels on its long side before SAM sees it, so small objects become large.</figcaption></figure>

Why does a crop help? SAM always reads a picture at 1024 pixels on its long side. The full photo of 1500 pixels is shrunk to fit, and a crop of 503 pixels is enlarged:

```text
scale that SAM applies: full car photo 1024 / 1500 = 0.68; a 4 x 4 crop 1024 / 503 = 2.04 -> an object looks 3.0x larger in the crop
```

A hubcap looks three times larger in a small crop than in the full photo. The crop also adds new places to click. Its own net of 8 × 8 points is wider, though. It has a point every 63 × 47 pixels of the photo, and the net of the full picture has one every 47 × 31.

The crops bring one new problem. An object cut by the edge of a crop gives a half mask. So a mask that touches an inner edge of its crop (an edge that is not also an edge of the picture) is removed. When the same object appears in several crops, NMS across crops keeps the mask from the most zoomed-in crop.

```text
full picture only: 3072 candidates -> IoU 2607 -> stability 1641 -> < 95% 1641 -> NMS 76 -> final 70
with crops: 3072 points, 9216 candidates -> IoU 7969 -> stability 5197 -> < 95% 5197 -> not at an inner crop edge 2098 -> NMS in each crop 218 -> NMS across crops 110 -> final 101
final masks by source: full picture 23, 2 x 2 crops 33, 4 x 4 crops 45
```

<figure><img src="/img/papers/sam/p4-amg-car.png" alt="Three copies of the car photo. The first is the photo. The second has 70 coloured masks from the full picture only. The third has 101 masks with the crops: more small masks on the wall, the kerb, the windows and the road" loading="lazy" /><figcaption>The car photo with the masks of the fully automatic stage. Middle: 32 × 32 points on the full picture, 70 masks. Right: with the 20 crops, 101 masks.</figcaption></figure>

The crops raise the count from 70 to 101 masks. 78 of the 101 come from crops, and only 23 from the full picture. Our count is close to the "∼100 masks per image" of SA-1B, but that is partly luck. A busy market photo gives many more, and a photo of the sky gives fewer.

### Clean-up: small pieces and holes

> [!PAPER] · §B · page 18
> [![The Postprocessing paragraph of Appendix B: about 4% of masks have small spurious components and 4% have small holes; components and holes under 100 pixels are removed or filled](/img/papers/sam/p4-b-post.png)](/img/papers/sam/p4-b-post.png)
>
> **What it says:** "an estimated 4% of masks include small, spurious components", so the team "removed connected components with area less than 100 pixels", including whole masks whose largest piece is that small. Another 4% have "small, spurious holes", so they "filled holes with area less than 100 pixels".
>
> **What it means:**
>
> A mask of a cat can come with a few stray pixels on the blanket, or with a pinhole in the fur. Neither is part of a real object. Both are easy to find. A stray piece is a separate island of pixels, and a hole is an island of the background inside the mask.
>
> 100 pixels is tiny on a picture of 1500 × 2250 pixels: a square of 10 × 10. So the clean-up changes the edges of a few masks, not their meaning.

> [!DEFINITION] Connected component
> A group of mask pixels that touch each other (here, also at the corners). A mask with two separate islands has two connected components. A hole is a connected component of the pixels outside the mask that does not touch the edge of the picture.

On the cat photo, 30 masks reach the clean-up. It changes 7 of them and removes 3, which leaves 27. A last NMS prefers the masks that did not change, and it removes 4 more. So 23 are left:

```text
  pieces and holes under 100 px: 7 masks changed, 3 removed; NMS again: 23 final masks
```

### The whole funnel

{{FIG:p4_funnel|The number of masks after each step. The cat photo goes from 3,072 candidates to 23 masks. The car photo with crops goes from 9,216 candidates to 101 masks. NMS removes the most, because so many grid points land on the same object.}}

<figure><img src="/img/papers/sam/p4-amg-cats.png" alt="Two copies of the cat photo. The second shows 23 coloured masks: each cat, the blanket, the sofa back, the two remote controls, a tail, paws, a collar and a few pieces of the sofa" loading="lazy" /><figcaption>The 23 final masks of the cat photo, with the 32 × 32 grid on the full picture. Both cats, both remotes, the blanket and parts of the sofa each get one mask; some small parts, such as a tail and paws, get their own.</figcaption></figure>

Does our hand-made version match the library? The transformers library has an automatic mask generator, `pipeline("mask-generation")`, which follows the released code. It does no clean-up and has no 95% filter, so we compare it with our list before the clean-up:

```text
pipeline: 30 masks;  ours before the clean-up: 30 masks (after it: 23)
each of our masks against its best match in the pipeline output: IoU >= 0.99 for 30 of 30, lowest 1.000;  pipeline masks with a match >= 0.99 in ours: 30 of 30
```

The two lists are the same, mask for mask. This checks the filters and NMS on the full picture. It does not check our crops, the 95% filter or the clean-up.

What can our run not show? It used the released SAM ViT-H. The masks of SA-1B came from [a special model](part-4-data-engine-and-sa-1b.md), which was not released. Our two photos are also far from the variety of 11 million pictures.

> [!TAKEAWAYS] Key takeaways
> - **Three filters:** predicted IoU above 0.88, stability at least 0.95, and less than 95% of the picture.
> - **Stability is an IoU of two cut-offs.** Cut the same map at logit +1 and at −1. A sharp mask hardly changes. One of ours had a predicted IoU of 0.916 and a stability of 0.024.
> - **NMS removes the copies.** On the cat photo, 2,127 masks pass the filters and 30 stay. The blanket alone has copies from 563 grid points.
> - **Crops find small things.** On the car photo, 20 crops raise the count from 70 to 101 masks.
> - **Our version equals the library** on the full cat photo, before the clean-up: all 30 masks match.

## Check yourself

<details>
<summary>A mask has 9,700 pixels above +1 and 10,000 above −1. Does it pass filter 2?</summary>

Yes. The stability is $$9{,}700 / 10{,}000 = 0.97$$, which is at least 0.95.

</details>

<details>
<summary>Why do we need both filter 1 and filter 2?</summary>

They see different faults. SAM can be confident about an object and unsure about its edge, or draw a sharp edge around nothing useful.

</details>

<details>
<summary>Two different objects have almost the same box. What does box NMS do, and is it right?</summary>

It removes the one with the lower score. That is wrong here, and it is the price for comparing four numbers and not thousands of pixels.

</details>

## Try it yourself

Run NMS by hand. Mask A has the score 0.98, B has 0.95 and C has 0.93. The box IoUs are A-B 0.75, A-C 0.60 and B-C 0.80. Which masks stay at a threshold of 0.7? (A and C. B goes first, so it can no longer remove C.)

**Next:** [SA-1B, the dataset](sam-sa-1b-the-dataset.md) looks at what came out when this machine ran on eleven million photos.

<!--PAGE
slug: sam-sa-1b-the-dataset
title: "SA-1B: Is a Billion Machine-Made Masks Any Good?"
description: "No person drew a single released mask. We read how the team checked them, what the pictures look like, and how you compare the size and the shape of masks between datasets."
covers: "§5, Figures 2, 5 and 6"
-->

A student writes a textbook, and the next class learns from it. If the student believed that whales are fish, the whole class will believe it too.

SA-1B has this risk. It is the dataset of the Segment Anything project: 11 million photos with 1.1 billion masks, and a model drew all of them. **How do you check masks that no person drew, and what do you compare them with?** The answer needs a small experiment with professionals and two simple measures of size and shape.

## The dataset: SA-1B {§5}

> [!PAPER] · §5 · page 6
> [![The opening of Section 5: SA-1B has 11M diverse, high-resolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks, released under a license for research](/img/papers/sam/p4-dataset.png)](/img/papers/sam/p4-dataset.png)
>
> **What it says:** SA-1B "consists of 11M diverse, high-resolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks". It is released "under a favorable license agreement for certain research uses".
>
> **What it means:**
>
> Each adjective of the first sentence is a promise, and the next paragraphs check them one by one. "Licensed" means that the team has the right to use the photos. Many datasets were collected from the web with no such right. "Privacy protecting" means that faces and number plates are blurred.
>
> We did not download SA-1B, because it is very large. Every number about SA-1B on this page comes from the paper.

Figure 2 shows what the masks look like. Here are its busiest rows ([the whole figure is here](sam-data-that-did-not-exist.md)):

> [!PAPER] · Figure 2 · page 3
> [![The bottom rows of Figure 2: photos with 300 to 400, 400 to 500 and more than 500 masks, such as a market stall, fruit boxes, a café from above, a shop shelf, a mosaic and a pile of fruit, each covered with coloured masks](/img/papers/sam/p4-figure2.png)](/img/papers/sam/p4-figure2.png)
>
> **What it says:** the masks "were annotated *fully automatically* by SAM". The rows group the pictures by the number of masks, and there are "∼100 masks per image on average".
>
> **What it means:**
>
> These are the pictures where the crops pay off: shelves of tins, boxes of fruit, a mosaic of small stones. A mask can be one tin, a part of it or a whole shelf. To draw 500 masks by hand would take a person many hours. A program that clicks thousands of times and keeps the good answers needs no person. The figure does not tell us how many objects SAM missed.

> [!PAPER] · §5 · page 6
> [![The Images paragraph of Section 5: 3300×4950 pixels on average, released with the shortest side at 1500 pixels, much larger than COCO images of about 480×640, faces and licence plates blurred](/img/papers/sam/p4-images.png)](/img/papers/sam/p4-images.png)
>
> **What it says:** the images are "3300×4950 pixels on average", released with the "shortest side set to 1500 pixels". COCO images are "∼480×640 pixels". "Faces and vehicle license plates have been blurred".
>
> **What it means:**
>
> A picture of 3300 × 4950 pixels has 16.3 million pixels, 53 times more than a COCO picture of 480 × 640. Even the released size, 1500 × 2250, has 11 times more pixels than COCO. Large pictures matter for masks: an exact edge needs pixels to sit on.
>
> SAM itself reads only 1024 pixels on the long side. The extra resolution helped the data engine, through the zoomed-in crops, more than the model.

```text
SA-1B pictures: 3300 x 4950 = 16.3M pixels = 53x a COCO picture (480 x 640); released at 1500 x 2250 = 3.38M pixels = 11x COCO
grid spacing on an average SA-1B picture: 103 x 155 px; in the 1024 frame that SAM reads: 32 px
```

> [!PAPER] · §5 · page 6
> [![The Masks paragraph of Section 5: 99.1% of the 1.1B masks were generated fully automatically, and SA-1B only includes automatically generated masks](/img/papers/sam/p4-masks.png)](/img/papers/sam/p4-masks.png)
>
> **What it says:** of the 1.1B masks, "99.1%" were "generated fully automatically". So the quality of the automatic masks is "centrally important". The release "*only includes automatically generated masks*".
>
> **What it means:**
>
> The 99.1% is easy to check.
>
> Stages 1 and 2, with people, gave 10.2 million masks. Stage 3 gave about 1,129 million. So the automatic share is $$1{,}129 / (1{,}129 + 10.2) = 99.1\%$$. 
>
> The last sentence is the surprise. The 10.2 million earlier masks trained the model that made the others, but they are not in the release. The released dataset is all machine-made.
>
> Why? Section 7 of the paper tests it. SAM trained on the automatic masks alone is almost as good as SAM trained on all masks ([what matters most](sam-what-matters-most.md) shows the numbers). One kind of mask also keeps the dataset simple and uniform.

```text
stage 3: 1.1B masks / 11M images = 100 masks per image; share made fully automatically: (1129M - 10.2M) / 1129M = 99.1%
```

## Are the automatic masks good? {§5}

> [!PAPER] · §5 · page 6
> [![The Mask quality paragraph: 500 images with about 50k masks corrected by professional annotators; 94% of pairs have more than 90% IoU and 97% more than 75% IoU; inter-annotator consistency is 85-91% IoU](/img/papers/sam/p4-quality.png)](/img/papers/sam/p4-quality.png)
>
> **What it says:** the team sampled "500 images (∼50k masks)" and asked annotators to "improve the quality of all masks". This gave "pairs of automatically predicted and professionally corrected masks". "94% of pairs have greater than 90% IoU" and "97% of pairs have greater than 75% IoU". For comparison, earlier work puts "inter-annotator consistency at 85-91%" IoU.
>
> **What it means:**
>
> The test is simple. Give SAM's mask to a professional and say "fix it". If the professional changes almost nothing, the mask was good. The IoU between the mask before and after the fix measures how much changed.
>
> For 94% of the masks, the fix changed less than 10% of the union. Now the comparison. In earlier studies, two people who label the same object agree at an IoU of about 85% to 91%. So the automatic masks look good. But be careful: to correct a mask is not the same task as to draw a new one. The numbers do not prove that SAM agrees better than two people do.
>
> There is a catch that the paper does not hide. The annotators started from SAM's mask, and a person who edits a mask tends to keep what is already there. That is why Section 7 adds a second check, human ratings of masks from different sources.

> [!DEFINITION] Inter-annotator consistency
> How much two annotators agree when they label the same thing on their own. For masks, it is the IoU between two people's masks of one object. It is a useful yardstick: if people differ by 10%, a model that differs by 10% is not clearly wrong.

```text
mask quality study: 500 images, ~50k masks -> ~100 masks per image; 94% of ~50k = ~47,000 pairs above 0.90 IoU
```

We cannot repeat this study. It needs professional annotators and the SA-1B pictures.

## Mask properties: where, how many, how big, what shape {§5}

> [!PAPER] · Figure 5 · page 6
> [![Figure 5: five heat maps of mask centre positions, for SA-1B, LVIS v1, COCO, ADE20K and Open Images; SA-1B and ADE20K spread more toward the corners, COCO and Open Images are concentrated at the centre](/img/papers/sam/p4-figure5.png)](/img/papers/sam/p4-figure5.png)
>
> **What it says:** "Image-size normalized mask center distributions" for five datasets.
>
> **What it means:**
>
> Take the centre of every mask, and scale each picture to a unit square. Then pile all the centres into one heat map: a dark spot means "many objects are here". A photographer puts the subject in the middle, so every dataset has a dark centre.
>
> The difference is in the spread. COCO and Open Images have a tight spot: their labels are mostly the main subject. SA-1B is spread over the whole square, with a cross along the middle lines. Its masks cover background objects too, wherever they are.

> [!PAPER] · Figure 6 · page 7
> [![Figure 6: three line charts comparing SA-1B, LVIS v1, COCO, ADE20K and Open Images: number of masks per image, relative segmentation mask size, and concavity; SA-1B has 11× more images and 400× more masks than Open Images](/img/papers/sam/p4-figure6.png)](/img/papers/sam/p4-figure6.png)
>
> [![The Mask properties paragraph: photographer biases, coverage of corners, 36 times more masks per image than Open Images, 3.5 times fewer for ADE20K, relative mask size as the square root of mask area over image area, concavity as 1 minus mask area over convex hull area, stratified sampling, broadly similar concavity](/img/papers/sam/p4-properties.png)](/img/papers/sam/p4-properties.png)
>
> **What it says:** "Common photographer biases are present in all datasets", but SA-1B has "greater coverage of image corners". SA-1B has "36× more masks per image" than Open Images, and ADE20K still has "3.5× fewer masks per image". The relative mask size is the "square root of the mask area divided by image area". The concavity is "1 minus mask area divided by area of mask's convex hull". To compare shapes fairly, the team used "stratified sampling" by size, and found the concavity "broadly similar" to other datasets.
>
> **What it means:**
>
> Figure 6 compares three properties. The left chart counts masks per picture. Most SA-1B pictures have 51 to 200 masks, and most pictures of the other datasets have fewer than 50. The middle chart shows the size of the masks: SA-1B has more small masks, because it has so many masks per picture. The right chart shows the shape: SA-1B masks are as complex as human-drawn masks.
>
> The last point answers a fair worry. A machine might draw only simple blobs, and simple blobs are easy to get right. The concavity curve says no: SA-1B's shapes look like the shapes that people draw.

Two measures need a closer look. The **relative size** of a mask is

$$
s = \sqrt{\frac{\text{mask area}}{\text{picture area}}}
$$

The square root turns an area into a length. A mask that fills a quarter of the picture has $$s = \sqrt{0.25} = 0.5$$. In a square picture, a square mask of that size has half the side length. A long, thin mask with the same area gets the same $$s$$. A mask of 1% of the picture has $$s = 0.1$$.

The **concavity** of a mask is

$$
c = 1 - \frac{\text{mask area}}{\text{convex hull area}}
$$

The **convex hull** is the shape that you get when you stretch a rubber band around the mask. A convex shape, such as a disc or a square, fills its rubber band completely, so $$c = 0$$. A shape with bays and dents leaves empty space inside the band, so $$c$$ grows. A tiny example: a 4 × 4 square with a 2 × 2 bite out of one corner. Its area is 12, its hull cuts the corner diagonally and has area 14, so $$c = 1 - 12/14 = 0.143$$.

```text
tiny example: a 4 x 4 square with a 2 x 2 bite: area 12, convex hull area 14, concavity 1 - 12/14 = 0.143
```

> [!DEFINITION] Convex and concave
> A shape is **convex** when the straight line between any two of its points stays inside the shape: a disc, a square, an egg. A shape is **concave** when some of those lines leave the shape: a crescent, the letter L, a cat with its legs out. The **convex hull** is the smallest convex shape that contains the shape.

> [!DEFINITION] Stratified sampling
> Sampling in groups. Split the masks into bins by size. Then sample from each dataset so that all samples have the same mix of sizes. The paper says that concavity depends on the mask size. With the same mix of sizes, a difference in concavity is not just a difference in size.

The legend of Figure 6 gives the size of each dataset. Our script did the divisions:

```text
dataset sizes (Figure 6 legend): masks per image: SA-1B 103, Open Images 2.7, ADE20K 25, COCO 7.3, LVIS 12.5
  SA-1B / Open Images: images 11x, masks 418x, masks per image 38x; SA-1B / ADE20K masks per image 4.1x (the paper: 3.5x, from exact counts)
```

With the rounded numbers of the legend, we get 38 times and 4.1 times, where the paper says 36 and 3.5. The paper does not explain the gap, and rounding alone is too small to explain the 4.1. So take the ratios as "about 40 times" and "about 4 times".

We can compute the same three properties on our own output. This is a tiny sample, two photos and 130 masks, with crops on both. It is not SA-1B:

```text
cats: 29 masks;  relative size sqrt(area / picture): median 0.057, under 0.1: 20 (69%), 0.1 to 0.3: 6, 0.3 and above: 3
      concavity: median 0.101, mean 0.157, max 0.591;  under 0.1: 14
car: 101 masks;  relative size sqrt(area / picture): median 0.039, under 0.1: 83 (82%), 0.1 to 0.3: 14, 0.3 and above: 4
      concavity: median 0.049, mean 0.074, max 0.591;  under 0.1: 74
both photos: 130 masks, 65.0 per photo (SA-1B: 1.1B / 11M = 100 per image); relative size bins 0-0.05-0.1-0.2-0.3-0.5-0.75-1: [72, 31, 17, 3, 4, 3, 0]
```

{{FIG:p4_sizes|Our 130 final masks from two photos. Left: most masks are small, with a relative size under 0.1, as in the SA-1B curve of Figure 6. Right: most masks are almost convex, with a concavity under 0.1.}}

Most of our masks are small: 103 of the 130 have a relative size under 0.1. That fits Figure 6, but two photos are too few for a real comparison. Most masks on the car are windows, wheels, hubcaps and marks on the road. The few concave masks are the cats with their legs out and the blanket around them. Two photos cannot show a distribution of masks per picture; for that, you need thousands of pictures.

> [!TAKEAWAYS] Key takeaways
> - **SA-1B is 11M licensed photos and 1.1B masks,** and every released mask is automatic. The masks that people drew were left out.
> - **The check:** professionals corrected about 50k masks. 94% of the pairs keep an IoU above 90%. Two people agree only at 85% to 91%.
> - **Small and everywhere.** SA-1B has more small masks than the others, and its masks reach further into the corners.
> - **Two measures:** relative size is the root of an area share, and concavity is the empty space inside a rubber band.
> - **Our 130 masks from two photos** show the same pattern: most are small and nearly convex.

## Check yourself

<details>
<summary>A mask fills 4% of a picture. What is its relative size?</summary>

$$\sqrt{0.04} = 0.2$$. A square mask of that size in a square picture has one fifth of its side length.

</details>

<details>
<summary>A 3 × 3 square has lost one corner pixel, and its hull then has an area of 8.5. What is the concavity?</summary>

The area is 8, so $$c = 1 - 8 / 8.5 = 0.059$$. It is almost convex.

</details>

<details>
<summary>Why is "94% above 90% IoU" perhaps a little too kind?</summary>

The professionals started from the mask of SAM. A person who edits a mask tends to keep what is already there.

</details>

## Try it yourself

Draw the letter C on squared paper and stretch a rubber band around it, or draw the band. Count the squares in the letter and in the band, and compute the concavity. Then do the same for the letter O, filled. Which letter would a lazy model find easier to draw?

**Next:** [Fair to whom?](sam-fairness.md) asks where the photos come from and whether SAM works equally well for different people.

<!--PAGE
slug: sam-fairness
title: "Fair to Whom? Where SA-1B Comes From and Who It Serves"
description: "Almost half of the photos in COCO come from North America. We read the tables of the paper on countries, incomes and people, learn to read a confidence interval, and find one real gap."
covers: "§6, Tables 1, 2 and 6, Figure 7, Appendix C, Appendix F"
-->

A model learned to recognise kitchens from photos of large kitchens with a dishwasher. Then somebody shows it a room with one gas ring and a bucket. It has never seen such a kitchen, and nobody told its makers.

The team behind Segment Anything asked two questions about their own work. **Where in the world do the 11 million photos of the dataset SA-1B come from? And does the model SAM cut out every person equally well?** To answer the second one, you must know when a difference between two numbers is real.

## Responsible AI {§6}

> [!PAPER] · §6 · page 7
> [![The opening of Section 6: a Responsible AI analysis of fairness concerns and biases, of the geographic and income distribution of SA-1B and of SAM across protected attributes of people, with cards in §F](/img/papers/sam/p4-rai.png)](/img/papers/sam/p4-rai.png)
>
> **What it says:** the team investigates "potential fairness concerns and biases" in two ways: the "geographic and income distribution of SA-1B", and the "fairness of SAM across protected attributes of people". The appendix gives "dataset, data annotation, and model cards in §F".
>
> **What it means:**
>
> The two questions now get numbers. Where do the pictures come from? Does SAM work equally well for different people? A model trained mostly on pictures from rich countries may be weaker on streets, homes and objects from other places.
>
> A "protected attribute" is a property such as gender, age or skin colour, which must not decide how well a system works for a person.

## Where the pictures come from {§6}

> [!PAPER] · Figure 7 · page 7
> [![Figure 7: a world map coloured by image count per country, and a bar chart of the 50 countries with the most SA-1B images; Russia, Thailand and the USA lead](/img/papers/sam/p4-figure7.png)](/img/papers/sam/p4-figure7.png)
>
> **What it says:** "Most of the world's countries have more than 1000 images in SA-1B, and the three countries with the most images are from different parts of the world."
>
> **What it means:**
>
> On the bar chart, the first three bars are Russia, Thailand and the USA: Europe, Asia and North America. The bars fall fast after the first few countries, and the map shows grey and light countries in Africa and Central Asia. "More than 1000 images" is a low bar for a dataset of 11 million.

The pictures have no GPS tags, so how does the team know the country? Appendix C explains:

> [!PAPER] · §C · page 18
> [![Appendix C: SA-1B images are not geo-tagged; a caption gives the place; a named entity recognition model extracts locations; Georgia is an example of an ambiguity; the inferred locations are not released](/img/papers/sam/p4-c-geo.png)](/img/papers/sam/p4-c-geo.png)
>
> **What it says:** the images "are not geo-tagged", but each has a "caption describing its contents and where it was taken". A "named entity recognition model" finds place names in the caption. There are ambiguities, for example "Georgia". The team does "not release the inferred locations".
>
> **What it means:**
>
> A named entity recognition model reads a sentence and marks the names in it: people, places, companies. From "Sunset over the old port of Lisbon", it pulls "Lisbon", and a lookup maps Lisbon to Portugal. "Georgia" can be a country or a state of the USA, so some pictures land in the wrong country. The numbers of Figure 7 are estimates, which is why the caption says "Estimated".

> [!PAPER] · Table 1 · page 7
> [![Table 1 of the paper: for each region and income group, the number of countries, SA-1B images and masks, and the percentage of images in SA-1B, COCO and Open Images](/img/papers/sam/p4-table1.png)](/img/papers/sam/p4-table1.png)
>
> [![The Geographic and income representation paragraph: SA-1B has a substantially higher share in Europe, Asia and Oceania and middle income countries; all datasets underrepresent Africa and low income countries; every region has at least 28 million masks; 94 to 108 masks per image in every group](/img/papers/sam/p4-geo.png)](/img/papers/sam/p4-geo.png)
>
> **What it says:** SA-1B has "a substantially higher percentage of images in Europe and Asia & Oceania as well as in middle income countries". "All datasets underrepresent Africa as well as low income countries." Every region has "at least 28 million masks". The masks per image are "fairly consistent across region and income (94-108 per image)".
>
> **What it means:**
>
> Read the last three columns of the table. In COCO and Open Images, almost half of all pictures come from North America: 48.3% and 42.8%. In SA-1B, North America has 7.7%, and Asia and Oceania have 36.2%. So the weight moves away from North America. But SA-1B has a centre of its own: Europe gives 49.8% of its pictures.
>
> But look at the bottom row. "Income" is the World Bank group of the *country*, not the income of the people in the photo. Low income countries give 0.9% of the pictures in SA-1B. That is better than 0.4% and 0.5%, but still tiny. The paper says this plainly: "all datasets underrepresent Africa as well as low income countries".
>
> The 28 million masks of Africa are the size argument. A small share of a huge dataset is still large: 28 million masks are 10 times all the masks of Open Images.

{{FIG:p4_table1|The share of images from each region, from Table 1. COCO and Open Images draw almost half of their pictures from North America. SA-1B draws half from Europe and a third from Asia and Oceania. Africa stays under 5% in all three, and Latin America at 5% or less.}}

The paper does not print the masks per image of each group, only the range "94-108". We can compute it from the table:

```text
Table 1: masks per image in each group = #masks / #images
  Africa                      28M /  0.3M =   93.3;  share of SA-1B images  2.8%  COCO  3.0%  Open Images  1.7%
  Asia & Oceania             423M /  3.9M =  108.5;  share of SA-1B images 36.2%  COCO 11.4%  Open Images 14.3%
  Europe                     540M /  5.4M =  100.0;  share of SA-1B images 49.8%  COCO 34.2%  Open Images 36.2%
  Latin America & Carib.      36M / 0.38M =   94.7;  share of SA-1B images  3.5%  COCO  3.1%  Open Images  5.0%
  North America               80M / 0.83M =   96.4;  share of SA-1B images  7.7%  COCO 48.3%  Open Images 42.8%
  high income                598M /  5.8M =  103.1;  share of SA-1B images 54.0%  COCO 89.1%  Open Images 87.5%
  middle income              499M /  4.9M =  101.8;  share of SA-1B images 45.0%  COCO 10.5%  Open Images 12.0%
  low income                 9.4M /  0.1M =   94.0;  share of SA-1B images  0.9%  COCO  0.4%  Open Images  0.5%
```

From the rounded table, Africa gives 93.3 masks per image, just under the paper's 94; the exact counts are not printed. The point stands: the engine draws about as many masks on a picture from Lagos as on a picture from Paris. It treats every picture the same way, because no person decides what to label.

The other two columns are estimates as well. COCO and Open Images do not store places either, so the team asked the photo site Flickr. It knew the place for only 24% of the COCO training pictures and for 18% of those of Open Images. The paper warns that this sample "may not fully match the full dataset distribution".

## Does SAM work equally well for different people? {§6}

> [!PAPER] · §6 · page 8
> [![The Fairness in segmenting people paragraph: performance discrepancy across perceived gender presentation, age group and skin tone, with MIAP and a proprietary dataset, 1 and 3 random points; SAM performs similarly across groups; no significant difference by Fitzpatrick skin type; biases may arise in larger systems; a bias for clothing](/img/papers/sam/p4-fairness.png)](/img/papers/sam/p4-fairness.png)
>
> **What it says:** the team measures the "performance discrepancy" of SAM "across perceived gender presentation, perceived age group, and perceived skin tone". The test is simulated interactive segmentation with "random sampling of 1 and 3 points". "SAM performs similarly across groups." For skin tone, measured on the "Fitzpatrick skin type [36]" scale, they "do not find a significant difference". They add that "biases may arise when SAM is used as a component in larger systems", and in Appendix C they find an "indication of bias across perceived gender presentation".
>
> **What it means:**
>
> The photos are not from SA-1B. The tests for gender presentation and age use labels of people in Open Images. The test for skin tone uses a private dataset with six types, from 1 (lightest) to 6 (darkest).
>
> The test is a click game. Take a photo with a person and the person's true mask. Click one random point on the person, and compute the IoU of SAM's mask with the true mask. For the test with three points, each new click goes to a place where SAM's last mask was wrong. Average the IoU over all people of one group, and compare the groups.
>
> The word "perceived" matters. Nobody asked the people in the photos about their gender, age or skin type. Annotators judged from the picture. So the groups describe how a person looks, not who the person is.

> [!DEFINITION] mIoU (mean IoU)
> The average of the IoU over many masks. Each prediction gets its IoU with the true mask, and the mIoU is the mean of these numbers. Table 2 gives it in percent: 54.4 means an average IoU of 0.544.

> [!DEFINITION] Confidence interval
> A range around a measured average that shows how sure the measurement is. Take a 95% interval of 54.4 ± 1.7. It runs from 52.7 to 56.1. If you repeat the study many times, about 95% of such intervals hold the true average. Two intervals that do not touch are a strong sign of a real difference. If they overlap a little, the groups can still differ: you must then compute the interval of the *difference*.

> [!PAPER] · Table 2 · page 8
> [![Table 2: mIoU at 1 point and 3 points with 95% confidence intervals, for perceived gender presentation, perceived age group and perceived skin tone 1 to 6; all intervals overlap within each group except older versus middle](/img/papers/sam/p4-table2.png)](/img/papers/sam/p4-table2.png)
>
> **What it says:** "Within each grouping, all confidence intervals overlap except older *vs.* middle."
>
> **What it means:**
>
> With one point, SAM scores between 51.5 and 56.7 for every group except the older group. The numbers are low because one point on a person is very ambiguous. The shirt, the face and the whole person are all valid answers, and the test knows only one. With three points, all groups reach 90 to 93.
>
> The one difference favours a group that datasets usually under-represent: older people get 62.9, middle-aged people 54.5. But the interval of the older group is wide, ±6.7, because the sample is small. The six skin types also differ a little in the averages, but every pair of intervals overlaps.

Our script checked the overlaps from the published numbers:

```text
Tables 2 and 6: 95% confidence intervals (mean +- half-width), 1 point
  people   older     [56.2, 69.6]  middle    [53.2, 55.8]  -> disjoint
  people   feminine  [52.7, 56.1]  masculine [54.0, 57.4]  -> overlap
  clothing feminine  [75.2, 77.4]  masculine [79.8, 82.2]  -> disjoint
  clothing older     [78.1, 85.7]  middle    [77.4, 79.0]  -> overlap
```

The clothing rows come from Appendix C, and they show a clear gap:

> [!PAPER] · §C · page 19
> [![Table 6: SAM's mIoU segmenting clothing by perceived gender presentation and age group; the intervals for gender are disjoint, with masculine higher](/img/papers/sam/p4-table6.png)](/img/papers/sam/p4-table6.png)
>
> [![Appendix C, fairness in segmenting clothing: 6.5k masks from Open Images, SAM is better at segmenting clothing on people who present predominantly masculine, with disjoint 95% intervals; the gap closes with 3 points; there is a bias with a one point prompt](/img/papers/sam/p4-c-clothing.png)](/img/papers/sam/p4-c-clothing.png)
>
> **What it says:** on "6.5k ground truth masks" of clothing, SAM is "better at segmenting clothing on those who present predominantly masculine, with disjoint 95% confidence intervals". "The gap closes when moving from 1 to 3 point evaluation." The conclusion: "there is a bias when segmenting clothing" with a one-point prompt.
>
> **What it means:**
>
> With one click, clothing on masculine-presenting people gets 81.0, and on feminine-presenting people 76.3. The intervals do not touch, so this is very unlikely to be noise. The paper does not explain the cause. One guess is that clothing styles differ, for example in layers and in the borders between garments, which make one click more ambiguous.
>
> The difference shrinks with more information. With three clicks, it is 92.3 against 90.7. The paper says that the gap "closes", but the intervals still do not touch: 91.9 to 92.7 against 90.2 to 91.2. In an interactive tool, a user adds clicks until the mask is right, so the gap matters less. In an automatic system that uses one click, it matters more. That is the warning of Section 6 about "larger systems".

{{FIG:p4_fairness|Mean IoU with one point and its 95% confidence interval, from Tables 2 and 6. For people, only older and middle age do not overlap. For clothing, feminine (76.3 ± 1.1) and masculine (81.0 ± 1.2) do not overlap: the one bias that the paper reports.}}

```text
  clothing, gender: gap 81.0 - 76.3 = 4.7 points at 1 point; 92.3 - 90.7 = 1.6 at 3 points; 3-point intervals [90.2, 91.2] and [91.9, 92.7]
```

Our run cannot test fairness: it would need photos of many people with true masks and group labels. The numbers above are the paper's, and our script only checks the arithmetic.

Appendix F closes the paper's account of the data with three standard documents. They are a dataset card for SA-1B, an annotation card for stages 1 and 2, and a model card for SAM. They answer fixed questions, such as who made the data, what it contains and what it should not be used for. Two answers matter here. The released masks have "no categories or text", and the masks that people drew in stages 1 and 2 "will not be released".

> [!TAKEAWAYS] Key takeaways
> - **Fairer, not fair.** North America gives 48.3% of the COCO pictures and 7.7% of the SA-1B pictures. Low income countries still give only 0.9%.
> - **The places are estimates,** from captions for SA-1B and from Flickr for a part of the other two sets.
> - **The groups get similar numbers of masks:** on average, 94 to 108 for each picture. Single pictures differ much more.
> - **People:** for one click, the intervals of all groups overlap, except older against middle-aged people (62.9 against 54.5).
> - **Clothing shows one real gap:** 81.0 for people who look masculine against 76.3 for people who look feminine. With three clicks, it shrinks to 1.6 points.

## Check yourself

<details>
<summary>Group A scores 70 ± 3 and group B 75 ± 3. Can this test tell the two apart?</summary>

Maybe. The ranges are 67 to 73 and 72 to 78, and they overlap a little. But the interval of the *difference* is $$5 \pm \sqrt{3^2 + 3^2} = 5 \pm 4.2$$, if the two samples are independent. It runs from 0.8 to 9.2 and does not hold 0. So there is a sign of a difference.

</details>

<details>
<summary>Africa gives only 2.8% of the pictures. Why does the paper still call its 28 million masks a lot?</summary>

SA-1B is so large that a small share is still large. 28 million masks are about 10 times all the masks of Open Images.

</details>

<details>
<summary>Why does the gap for clothing matter more in an automatic system?</summary>

A person adds clicks until the mask is right, and with three clicks the gap is small. A system with one click per object keeps the full gap.

</details>

## Try it yourself

Compute the masks per picture for North America from Table 1 (80 million masks on 0.83 million pictures). Then look at the last ten photos that you took. In how many could a stranger guess the country? This is what a caption had to do for SA-1B.

**Next:** [The zero-shot experiments](part-5-zero-shot-experiments.md) test SAM on 23 datasets that it never saw.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_part4.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part4.py) rebuilds the fully automatic stage by hand. It makes the grid and the three masks of each point and computes the two scores. Then it applies the three filters, greedy NMS, the 20 crops and the clean-up. It checks the result against `pipeline("mask-generation")` and draws the rejected masks.

It also computes the Section 5 statistics on our two photos and works out the numbers of Tables 1, 2 and 6. Every number of this part is in `results/part4.json` and `results/part4_stdout.txt`. The script downloads the car photo from the Hugging Face Hub; it does not download SA-1B.

```bash
pip install torch torchvision transformers datasets pillow opencv-python
python sam_part4.py        # uses facebook/sam-vit-huge
```

<figure><img src="/img/papers/sam/part4-run.png" alt="Terminal output of sam_part4.py: the stability score by hand, the funnel of the cat photo from 3,072 candidates to 23 masks, the three masks of one grid point, the duplicates, the comparison with the pipeline, and the car photo with crops" loading="lazy" /><figcaption>The first part of the output of sam_part4.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)


---
title: "The Data Engine: Three Stages to a Billion Masks"
description: "First SAM helps people, then people help SAM, then SAM works alone. We follow the three stages, count what each one cost, and see why a person could not have done the last one."
part: 4.1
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

<figure class="fig"><svg viewBox="0 0 780 340" role="img" aria-label="The three stages of the data engine. Stage 1, assisted-manual: 120 thousand images, 4.3 million masks, 34 to 14 seconds per mask, 20 to 44 masks per image, 6 retrains. Stage 2, semi-automatic: 180 thousand images, 5.9 million new masks, 34 seconds per mask, 44 to 72 masks per image, 5 retrains. Stage 3, fully automatic: 11 million images, 1.1 billion masks, about 100 per image."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">The data engine: three stages, one model that improves on the way</text><rect class="box-1" x="20.0" y="38.0" width="236.0" height="262.0" rx="10"/><text class="t-note" x="34.0" y="62.0" text-anchor="start">1  assisted-manual</text><text class="t-muted" x="34.0" y="84.0" text-anchor="start">annotators click, SAM draws,</text><text class="t-muted" x="34.0" y="100.0" text-anchor="start">brush and eraser fix it</text><line class="grid" x1="32.0" y1="116.0" x2="244.0" y2="116.0"/><text class="t-tick" x="34.0" y="132.0" text-anchor="start">images</text><text class="t-val" x="242.0" y="132.0" text-anchor="end">120k</text><line class="grid" x1="32.0" y1="150.0" x2="244.0" y2="150.0"/><text class="t-tick" x="34.0" y="166.0" text-anchor="start">new masks</text><text class="t-val" x="242.0" y="166.0" text-anchor="end">4.3M</text><line class="grid" x1="32.0" y1="184.0" x2="244.0" y2="184.0"/><text class="t-tick" x="34.0" y="200.0" text-anchor="start">time per mask</text><text class="t-val" x="242.0" y="200.0" text-anchor="end">34 s → 14 s</text><line class="grid" x1="32.0" y1="218.0" x2="244.0" y2="218.0"/><text class="t-tick" x="34.0" y="234.0" text-anchor="start">masks per image</text><text class="t-val" x="242.0" y="234.0" text-anchor="end">20 → 44</text><line class="grid" x1="32.0" y1="252.0" x2="244.0" y2="252.0"/><text class="t-tick" x="34.0" y="268.0" text-anchor="start">model retrained</text><text class="t-val" x="242.0" y="268.0" text-anchor="end">6 times</text><line class="edge" x1="258.0" y1="170.0" x2="270.0" y2="170.0" marker-end="url(#ah)"/><rect class="box-4" x="272.0" y="38.0" width="236.0" height="262.0" rx="10"/><text class="t-note" x="286.0" y="62.0" text-anchor="start">2  semi-automatic</text><text class="t-muted" x="286.0" y="84.0" text-anchor="start">SAM pre-fills confident masks,</text><text class="t-muted" x="286.0" y="100.0" text-anchor="start">people add the missed objects</text><line class="grid" x1="284.0" y1="116.0" x2="496.0" y2="116.0"/><text class="t-tick" x="286.0" y="132.0" text-anchor="start">images</text><text class="t-val" x="494.0" y="132.0" text-anchor="end">180k</text><line class="grid" x1="284.0" y1="150.0" x2="496.0" y2="150.0"/><text class="t-tick" x="286.0" y="166.0" text-anchor="start">new masks</text><text class="t-val" x="494.0" y="166.0" text-anchor="end">5.9M</text><line class="grid" x1="284.0" y1="184.0" x2="496.0" y2="184.0"/><text class="t-tick" x="286.0" y="200.0" text-anchor="start">time per mask</text><text class="t-val" x="494.0" y="200.0" text-anchor="end">back to 34 s</text><line class="grid" x1="284.0" y1="218.0" x2="496.0" y2="218.0"/><text class="t-tick" x="286.0" y="234.0" text-anchor="start">masks per image</text><text class="t-val" x="494.0" y="234.0" text-anchor="end">44 → 72</text><line class="grid" x1="284.0" y1="252.0" x2="496.0" y2="252.0"/><text class="t-tick" x="286.0" y="268.0" text-anchor="start">model retrained</text><text class="t-val" x="494.0" y="268.0" text-anchor="end">5 times</text><line class="edge" x1="510.0" y1="170.0" x2="522.0" y2="170.0" marker-end="url(#ah)"/><rect class="box-3" x="524.0" y="38.0" width="236.0" height="262.0" rx="10"/><text class="t-note" x="538.0" y="62.0" text-anchor="start">3  fully automatic</text><text class="t-muted" x="538.0" y="84.0" text-anchor="start">SAM alone: 32 × 32 points,</text><text class="t-muted" x="538.0" y="100.0" text-anchor="start">filters, NMS, crops</text><line class="grid" x1="536.0" y1="116.0" x2="748.0" y2="116.0"/><text class="t-tick" x="538.0" y="132.0" text-anchor="start">images</text><text class="t-val" x="746.0" y="132.0" text-anchor="end">11M</text><line class="grid" x1="536.0" y1="150.0" x2="748.0" y2="150.0"/><text class="t-tick" x="538.0" y="166.0" text-anchor="start">new masks</text><text class="t-val" x="746.0" y="166.0" text-anchor="end">1.1B</text><line class="grid" x1="536.0" y1="184.0" x2="748.0" y2="184.0"/><text class="t-tick" x="538.0" y="200.0" text-anchor="start">time per mask</text><text class="t-val" x="746.0" y="200.0" text-anchor="end">no person</text><line class="grid" x1="536.0" y1="218.0" x2="748.0" y2="218.0"/><text class="t-tick" x="538.0" y="234.0" text-anchor="start">masks per image</text><text class="t-val" x="746.0" y="234.0" text-anchor="end">about 100</text><line class="grid" x1="536.0" y1="252.0" x2="748.0" y2="252.0"/><text class="t-tick" x="538.0" y="268.0" text-anchor="start">model retrained</text><text class="t-val" x="746.0" y="268.0" text-anchor="end">no more</text><text class="t-muted" x="20.0" y="326.0" text-anchor="start">Stages 1 and 2 give 10.2M masks from people; stage 3 gives 1.1B. SA-1B keeps only the masks of stage 3 (99.1% of all).</text></svg><figcaption>The three stages of the data engine with the numbers of Section 4. People drew the masks of stages 1 and 2 with SAM's help: 10.2 million masks. SAM alone drew the 1.1 billion masks of stage 3.</figcaption></figure>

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


---
title: "The Zero-Shot Exam: 23 Datasets and One Click"
description: "How do you test a model that should work on everything? Cells, paintings, X-rays and dolphins, one click each. We build the score from zero and find the one fair place to click."
part: 5.1
covers: "§7, §7.1 (Task, Datasets), Figure 8, Appendix D.1"
date: 2026-10-17
tags: [sam, segmentation, evaluation, zero-shot, computer-vision]
---

A student knows one textbook by heart. To see if they understood the subject, you do not ask for page 12 again. You give them a question from another book.

SAM is a model that cuts out the object that you point at. It learned from its own set of 11 million photos, SA-1B. Section 7 of the paper gives it questions from 23 other books: cells under a microscope, paintings, dolphins, bags in an X-ray machine. Nobody trains it again. **How do you set up such an exam so that the mark means something?** You need a fair question, a fair score and a fair place to click.

## Five tasks, one model {§7}

> [!PAPER] · §7 · page 8
> [![The first sentences of Section 7: zero-shot transfer experiments with SAM on five tasks, four of which differ significantly from the promptable segmentation task](/img/papers/sam/p5-intro-1a.png)](/img/papers/sam/p5-intro-1a.png)
>
> [![The end of the paragraph: zero-shot transfer follows its usage in CLIP, and the datasets include underwater or ego-centric images that do not appear in SA-1B](/img/papers/sam/p5-intro-1b.png)](/img/papers/sam/p5-intro-1b.png)
>
> **What it says:** the team runs "zero-shot transfer experiments" on "five tasks, four of which differ significantly" from the task that trained SAM. The datasets and tasks were "not seen during training". The term follows its "usage in CLIP [82]". Some pictures, such as "underwater or ego-centric images", do not appear in SA-1B.
>
> **What it means:**
>
> Zero-shot transfer means: use a trained model on a new job with no more training. [The prompt](sam-one-model-many-jobs.md) makes it possible. Here the team puts the claim to work. They take the one SAM model, freeze it, and point it at datasets made by other people for other purposes.
>
> "Ego-centric" means pictures from a camera on a person's head, so the hands and the tools fill the view. Underwater pictures are blue and blurred. As far as the authors know, SA-1B has neither kind. So a good score here is hard to explain by similar training pictures.
>
> Why does "five tasks, four of which differ" matter? The first task is the training task itself, on new pictures. The other four are new jobs. For them, the team must invent a prompt that turns the new job into "give me a mask".

> [!DEFINITION] Zero-shot transfer
> Use a trained model on a new dataset or a new task with no more training and no examples of the new task. For SAM, the only tool is the prompt: [this page](sam-one-model-many-jobs.md#zero-shot-transfer-the-prompt-is-the-connection) explains why the prompt is the connection.

> [!DEFINITION] Benchmark
> A fixed test set plus a fixed way to score it. Everybody runs their model on the same pictures with the same rules, so the scores can be compared. A **baseline** is an earlier method that the new model is compared with.

> [!PAPER] · §7 · page 8
> [![The second paragraph of Section 7: a valid mask from any prompt, a single foreground point, then edge detection, segment everything, segment detected objects and segment objects from free-form text, implemented via prompt engineering](/img/papers/sam/p5-intro-2.png)](/img/papers/sam/p5-intro-2.png)
>
> **What it says:** the tests start with the core goal, "producing a valid mask from any prompt", with "a single foreground point prompt". Then SAM must "(1) perform edge detection, (2) segment everything", "(3) segment detected objects", and "segment objects from free-form text". All four are "implemented via prompt engineering".
>
> **What it means:**
>
> The order is a short history of computer vision. Edge detection is the oldest and "lowest" job: it only asks where one region ends and the next one starts. Object proposals ask "where could there be objects?". Instance segmentation asks "where is each person, each car?". Text asks "where is the thing with this name?". Each step needs more understanding of the scene.
>
> "Prompt engineering" is the method for every step. The model stays as it is. Only [the last task](sam-boxes-and-words.md) needed a special version.
>
> A small program around it makes the prompts: a grid of points, a detector's boxes, a sentence. The figure shows the plan.

<figure class="fig"><svg viewBox="0 0 780 370" role="img" aria-label="The five experiments of section 7. The core test gives one point and expects one valid mask. Then four tasks from low-level to high-level vision: edge detection from a 16 by 16 grid of points, object proposals from a 64 by 64 grid, instance segmentation from the boxes of a detector, and text to mask through CLIP."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Core test (§7.1): one point → one valid mask</text><rect class="box-on" x="20.0" y="36.0" width="740.0" height="40.0" rx="8"/><text class="t-tick" x="36.0" y="61.0" text-anchor="start">prompt: the "center" of a mask drawn by people</text><text class="t-tick" x="744.0" y="61.0" text-anchor="end">output: SAM's most confident mask</text><text class="t-title" x="20.0" y="106.0" text-anchor="start">Four tasks that SAM never trained for, from low-level to high-level vision</text><rect class="box-1" x="20.0" y="120.0" width="740.0" height="46.0" rx="8"/><text class="t-strong" x="34.0" y="140.0" text-anchor="start">Edge detection  §7.2</text><text class="t-tick" x="34.0" y="157.0" text-anchor="start">low-level</text><text class="t-tick" x="440.0" y="140.0" text-anchor="start">prompt: 16 × 16 grid of points</text><text class="t-tick" x="440.0" y="157.0" text-anchor="start">output: the edges between regions</text><rect class="box-2" x="42.0" y="176.0" width="718.0" height="46.0" rx="8"/><text class="t-strong" x="56.0" y="196.0" text-anchor="start">Object proposals  §7.3</text><text class="t-tick" x="56.0" y="213.0" text-anchor="start">mid-level</text><text class="t-tick" x="440.0" y="196.0" text-anchor="start">prompt: 64 × 64 grid of points</text><text class="t-tick" x="440.0" y="213.0" text-anchor="start">output: about 1,000 masks of possible objects</text><rect class="box-3" x="64.0" y="232.0" width="696.0" height="46.0" rx="8"/><text class="t-strong" x="78.0" y="252.0" text-anchor="start">Instance segmentation  §7.4</text><text class="t-tick" x="78.0" y="269.0" text-anchor="start">high-level</text><text class="t-tick" x="440.0" y="252.0" text-anchor="start">prompt: the boxes of a detector</text><text class="t-tick" x="440.0" y="269.0" text-anchor="start">output: one mask for each detected object</text><rect class="box-4" x="86.0" y="288.0" width="674.0" height="46.0" rx="8"/><text class="t-strong" x="100.0" y="308.0" text-anchor="start">Text to mask  §7.5</text><text class="t-tick" x="100.0" y="325.0" text-anchor="start">higher-level</text><text class="t-tick" x="440.0" y="308.0" text-anchor="start">prompt: a sentence, through CLIP</text><text class="t-tick" x="440.0" y="325.0" text-anchor="start">output: the mask of the named object</text><text class="t-note" x="20.0" y="358.0" text-anchor="start">The same weights in every row. Only the prompts change: "prompt engineering".</text></svg><figcaption>The five experiments of §7. The core test gives SAM one point and expects one valid mask. The four new tasks climb from low-level to high-level vision. In every row, the weights are the same; only the prompts change.</figcaption></figure>

## One point, one mask {§7.1}

> [!PAPER] · §7.1 · page 8
> [![The Task paragraph of Section 7.1: the task is ill-posed, ground truth does not enumerate all masks, the mIoU metric, a human study with ratings from 1 to 10, points from the center of the mask, the most confident mask, and RITM as the main baseline](/img/papers/sam/p5-71-task.png)](/img/papers/sam/p5-71-task.png)
>
> **What it says:** "This task is ill-posed as one point can refer to multiple objects", and datasets "do not enumerate all possible masks". So the team adds to "the mean of all IoUs between predicted and ground truth masks" a human study, with ratings "from 1 (nonsense) to 10 (pixel-perfect)". The point sits at the "maximal value of the mask's interior distance transform". SAM is judged on its "most confident mask". The main baseline is "RITM [92]".
>
> **What it means:**
>
> "Ill-posed" means that the question has more than one right answer. A point on a shirt can mean the shirt or the whole person, as [the task](part-2-the-task.md) explains. But each test dataset stores only one answer: the mask that its annotator drew. If SAM gives the person and the dataset holds the shirt, SAM loses points for a valid answer.
>
> The team handles this in two ways. First, they keep the automatic score, mIoU, because it is cheap and standard. Second, they ask people to look at the masks and grade them, with no reference mask at all. [What people say](sam-what-people-say.md) reads that study.
>
> RITM is a model built for interactive segmentation: a person clicks, the model draws a mask, the person clicks again to fix it. It was trained on COCO and LVIS. It is the strongest of the earlier click-to-mask models on this benchmark, so it is the fair opponent.

## The score: mean IoU

The [IoU](sam-one-click-three-masks.md) of two masks is their overlap divided by their total area. One IoU grades one mask. A benchmark has thousands of masks, so it needs one number for all of them. The simplest choice is the average, as a teacher averages the marks of a class.

$$
\text{mIoU} = \frac{1}{N} \sum_{i=1}^{N} \text{IoU}(M_i, G_i), \qquad \text{IoU}(M, G) = \frac{|M \cap G|}{|M \cup G|}
$$

Read it from the right. $$G_i$$ is the ground-truth mask of object $$i$$, drawn by a person. $$M_i$$ is the mask that the model gives for it. $$|M \cap G|$$ counts the pixels in both masks, and $$|M \cup G|$$ counts the pixels in at least one. $$N$$ is the number of objects, and the sum adds their IoUs.

A tiny example with three objects. SAM gets IoU 0.9 on a cup, 0.8 on a dog and 0.1 on a shirt, where it gave the whole person. The mIoU is $$(0.9 + 0.8 + 0.1) / 3 = 0.600$$. The cup and the dog alone have a mean of 0.850, so one ambiguous click costs 0.250. This is why the paper says "low absolute mIoU at 1 point is the result of ambiguity".

The paper averages twice: first over the objects of one dataset, then over the 23 datasets. So a small dataset counts as much as a large one.

> [!DEFINITION] mIoU (mean intersection over union)
> The average of the IoUs of many masks, each against its ground-truth mask. It goes from 0 (no overlap anywhere) to 1 (every mask exact). In §7.1, it is the average over the objects of each dataset, then over the 23 datasets.

## Twenty-three new test sets

> [!PAPER] · Figure 8 · page 9
> [![Figure 8 of the paper: 23 small sample pictures with coloured masks, one from each dataset: a theatre hall, microscope cells, a street, boulders, a painting, hands from a head camera, a drone view of houses, toys, dolphins underwater, parked cars, plants seen from above, deer in an infrared picture, logs, an X-ray picture of a bag, a kitchen and waste on a conveyor belt](/img/papers/sam/p5-figure8.png)](/img/papers/sam/p5-figure8.png)
>
> **What it says:** "Samples from the 23 diverse segmentation datasets used to evaluate SAM's zero-shot transfer capabilities."
>
> **What it means:**
>
> Look at the variety. There are cells under a microscope (BBBC038v1), an X-ray of a bag (PIDRay), dolphins under water (NDD20), and paintings (DRAM). There are first-person kitchen views (EgoHOS, VISOR, GTEA), and a fish-eye car camera (WoodScape). A model that learned "what an object looks like in holiday photos" would fail on most of them.
>
> Appendix D.1 adds two practical details. A dataset with more than 15,000 masks was cut down to about 10,000, so that one dataset does not cost days. And they blurred the faces of people in all of them. One of the 23 is LVIS, which uses the photos of COCO. [Our own small test](sam-our-own-test.md) uses COCO photos too.

## Where to click: the center of the object

The paper does not let a person click. A person clicks in a different place each time, so two runs of the benchmark would differ. Instead, a fixed rule chooses the point, the same rule as earlier papers on interactive segmentation:

> [!PAPER] · §D.1 · page 19
> [![Appendix D.1, point sampling and evaluation: the first point is the point farthest from the object boundary, each later point is the farthest from the boundary of the error region, N is 1, 2, 3, 5 or 9, and the per-dataset mIoUs are averaged across all 23 datasets](/img/papers/sam/p5-d1-points.png)](/img/papers/sam/p5-d1-points.png)
>
> **What it says:** "The first point is chosen deterministically as the point farthest from the object boundary. Each subsequent point is the farthest from the boundary of the error region between ground truth and the previous prediction." The scores use "N = {1, 2, 3, 5, 9}" points, and the top-line number averages "the per-dataset mIoUs across all 23 datasets".
>
> **What it means:**
>
> Picture the mask as a lake on a map. Walk inland from every point of the shore, and ask how far you are from the nearest shore. The point that is farthest from all shores is the "center" of the lake. For a round object, it is the middle. For a letter C, it is somewhere in the thick part of the stroke, never in the empty gap.
>
> The later points copy a careful annotator. After each answer, compare it with the true mask. Some pixels were missed, and some were added by mistake: together they are the **error region**.

Find the deepest pixel of the missed part and the deepest pixel of the extra part. Click on the deeper of the two. In the missed part, the click is a foreground point. In the extra part, it is a background point.
>
> The paper scores SAM after 1, 2, 3, 5 and 9 such points. The usual protocol in interactive segmentation counts how many clicks a model needs to reach a target IoU, with up to 20 clicks. SAM's use cases have one click, or a few, so the paper scores those.

> [!DEFINITION] Distance transform
> A picture in which each pixel of a mask stores its distance to the nearest pixel outside the mask. The edge of the mask gets small values; the deep inside gets large values. The pixel with the largest value is the point farthest from the boundary.

The rule fits in one line:

$$
p_1 = \arg\max_{p \in G} \; d(p, \partial G)
$$

$$G$$ is the ground-truth mask, $$\partial G$$ is its boundary, and $$d(p, \partial G)$$ is the distance from pixel $$p$$ to the boundary. Our code measures it to the nearest pixel outside the mask. $$\arg\max$$ returns the pixel, not the distance. For the later points, use the missed pixels and the extra pixels in place of $$G$$, and keep the deeper point.

A tiny example: a mask of 5 rows and 7 columns. The distance transform counts the steps to the outside. The outer ring of pixels gets 1, the next ring gets 2, and the middle row gets 3:

```text
1 1 1 1 1 1 1
1 2 2 2 2 2 1
1 2 3 3 3 2 1
1 2 2 2 2 2 1
1 1 1 1 1 1 1
```

The largest value, 3, sits in the middle row. Our code takes the first of the tied pixels. The real distance transform uses straight-line distances, but ties still happen: for 13 of our 40 objects.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_center"></div><figcaption>The mask as an island. Take one, two and three steps from the shore: 35, then 15, then 3 pixels are far enough inland. The click goes to the deepest place, never to the edge.</figcaption></figure>

> [!TAKEAWAYS] Key takeaways
> - **Zero-shot means frozen.** One SAM, trained on SA-1B, meets 23 new datasets and new jobs. Only the prompts change. Text is the exception: it needed a special version.
> - **The question has more than one right answer,** but each dataset stores only one. So a valid mask can still get a low score.
> - **mIoU** is the mean of the IoU over all objects of a dataset, and then over the 23 datasets.
> - **The click goes to the deepest place of the object,** the point farthest from the edge. Later clicks go to the deepest place of the error.
> - **The scores** are taken after 1, 2, 3, 5 and 9 points.

## Check yourself

<details>
<summary>SAM gets the IoUs 0.95, 0.90, 0.85 and 0.10. What is the mIoU, and what would it be without the last object?</summary>

$$(0.95 + 0.90 + 0.85 + 0.10) / 4 = 0.70$$. Without the last one it is 0.90. One ambiguous click can pull a mean down a lot.

</details>

<details>
<summary>Where does the rule put the click on a ring, such as a doughnut?</summary>

In the middle of the dough, halfway between the inner and the outer edge. The hole is not part of the mask.

</details>

<details>
<summary>Why does the paper not let a person click?</summary>

Two people click in different places, and so does one person on two days. A fixed rule gives the same test every time.

</details>

## Try it yourself

Draw a mask of 7 rows and 7 columns, all filled, and write the number of steps to the outside in each square. What is the largest number, and where is it? (It is 4, in the middle.) Then remove the middle square and do it again. Where does the click go now?

**Next:** [Right mask, wrong rank](sam-our-own-test.md) gives this exam to the real SAM, on 40 objects.


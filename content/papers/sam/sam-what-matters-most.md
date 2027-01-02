---
title: "What Matters Most: Data, Size or Kind of Mask?"
description: "Take away most of the data, or most of the model, and see what breaks. We read the three tests of the paper, work out how unsure our own numbers are, and look at what SAM knows without being told."
part: 5.6
covers: "§7.6, Figure 13, Appendix D.6"
date: 2026-10-17
tags: [sam, segmentation, evaluation, zero-shot, computer-vision]
---

SAM learned from eleven million photos. What happens if it gets only one million, and the test stays the same?

Researchers do this with models. SAM, the model that cuts out what you click on, has three expensive ingredients. They are masks drawn with the help of people, eleven million photos, and a very large network. **Which of them could you leave out, and what would you lose?** The answer is good news for anybody with a small budget.

## Ablations {§7.6}

> [!DEFINITION] Ablation
> An experiment that removes or changes one part of a system and measures the effect. If the score drops, that part mattered.

> [!PAPER] · §7.6 · page 11
> [![The first paragraphs of 7.6: ablations on the 23 datasets with one center point and an oracle; each data engine stage increases mIoU; manual and semi-automatic masks oversampled 10 times; automatic masks only are marginally lower, about 0.5 mIoU](/img/papers/sam/p5-76-stages.png)](/img/papers/sam/p5-76-stages.png)
>
> [![The data volume paragraph: at 0.1M images a large mIoU decline, at 1M images, about 10% of the dataset, results comparable to the full dataset, still about 100M masks](/img/papers/sam/p5-76-volume.png)](/img/papers/sam/p5-76-volume.png)
>
> **What it says:** "each stage increases mIoU". With all three stages, the team found that "oversampling the manual and semi-automatic masks" 10 times worked best. But automatic masks alone are "only marginally lower than using all data (∼0.5 mIoU)", so SAM trains on automatic masks only. "At 0.1M images, we observe a large mIoU decline", but "with 1M images, about 10% of the full dataset", the results are comparable, with "approximately 100M" masks.
>
> **What it means:**
>
> These are tests of [the data engine](part-4-data-engine-and-sa-1b.md), which made the masks in three stages. Each stage adds data, and each stage helps. The surprise is the last bar: the automatic masks alone are almost as good a teacher as all the masks together. The team chose the simpler recipe, and gave up about half a point.
>
> But the human masks were not useless: an earlier SAM learned from them, and that model made the automatic masks.
>
> The data-volume result is practical news. You do not need all 11 million pictures to train a good SAM. One million pictures, still about 100 million masks, gets close. One hundred thousand pictures is too few.

> [!PAPER] · Figure 13 · page 12
> [![Figure 13: three plots of mIoU on the 23 datasets: training data stages (manual, plus semi-automatic, plus automatic, automatic only), training images (0.1M, 1M, 11M) and image encoder size (ViT-B 91M, ViT-L 308M, ViT-H 636M parameters)](/img/papers/sam/p5-figure13.png)](/img/papers/sam/p5-figure13.png)
>
> [![The last paragraph of 7.6: ViT-H improves substantially over ViT-B but has only marginal gains over ViT-L; further image encoder scaling does not appear fruitful](/img/papers/sam/p5-76-encoder.png)](/img/papers/sam/p5-76-encoder.png)
>
> **What it says:** the encoders have "91M", "308M" and "636M" parameters. "ViT-H improves substantially over ViT-B, but has only marginal gains over ViT-L." The caption calls the gains "meaningful, yet saturating", and "further image encoder scaling does not appear fruitful at this time".
>
> **What it means:**
>
> The paper gives these three plots without a table, so we read the trends, not exact values. The plots show mIoU, the mean IoU over all objects, from 0 to 100. The ordinary line uses the mask that SAM ranks first. The **oracle** line looks at the true mask and takes the best of SAM's three.
>
> In the right plot, the one-point line climbs from ViT-B to ViT-L, then flattens to ViT-H. The oracle line does the same. Doubling the encoder from ViT-L to ViT-H buys very little.
>
> "Saturating" is the important word. It means that each further step in size brings less. From ViT-L to ViT-H, the encoder doubles and the score hardly moves, with the same data. The plot does not show the reason.

Why oversample by 10? Count the masks. People helped to make 10.2 million, and SAM alone made about 1,129 million. So only 0.9% of the training masks would come from people. If each of them counts 10 times, they are $$102 / (102 + 1{,}129) = 8.3\%$$. That is still a small voice, but it is heard.

In the end, the simpler recipe without them lost only half a point.

## Our own test of three sizes

We ran our [test with 40 objects](sam-our-own-test.md) with all three released encoders:

```text
ViT-B: 1 point 0.505, oracle 0.746, 3 points 0.819, 5 points 0.797
ViT-L: 1 point 0.555, oracle 0.791, 3 points 0.825, 5 points 0.821
ViT-H: 1 point 0.601, oracle 0.789, 3 points 0.786, 5 points 0.804
```

<figure class="fig"><svg viewBox="0 0 780 250" role="img" aria-label="Our mini test with the three released image encoders. Top-scored mask and oracle mIoU for ViT-B, ViT-L and ViT-H on our 40 objects with one center point."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Our 40 objects, one center point (mIoU)</text><text class="t-tick" x="158.0" y="58.0" text-anchor="end">ViT-B (91M)</text><g class="mark"><title>ViT-B top-scored: 0.505</title><rect class="s2" x="170" y="46" width="262.4" height="16" rx="3"/></g><text class="t-val" x="438.4" y="59.0" text-anchor="start">0.505</text><text class="t-tick" x="158.0" y="80.0" text-anchor="end"></text><g class="mark"><title>ViT-B oracle: 0.746</title><rect class="s3" x="170" y="68" width="387.9" height="16" rx="3"/></g><text class="t-val" x="563.9" y="81.0" text-anchor="start">0.746</text><text class="t-tick" x="158.0" y="116.0" text-anchor="end">ViT-L (308M)</text><g class="mark"><title>ViT-L top-scored: 0.555</title><rect class="s2" x="170" y="104" width="288.8" height="16" rx="3"/></g><text class="t-val" x="464.8" y="117.0" text-anchor="start">0.555</text><text class="t-tick" x="158.0" y="138.0" text-anchor="end"></text><g class="mark"><title>ViT-L oracle: 0.791</title><rect class="s3" x="170" y="126" width="411.4" height="16" rx="3"/></g><text class="t-val" x="587.4" y="139.0" text-anchor="start">0.791</text><text class="t-tick" x="158.0" y="174.0" text-anchor="end">ViT-H (636M)</text><g class="mark"><title>ViT-H top-scored: 0.601</title><rect class="s2" x="170" y="162" width="312.7" height="16" rx="3"/></g><text class="t-val" x="488.7" y="175.0" text-anchor="start">0.601</text><text class="t-tick" x="158.0" y="196.0" text-anchor="end"></text><g class="mark"><title>ViT-H oracle: 0.789</title><rect class="s3" x="170" y="184" width="410.3" height="16" rx="3"/></g><text class="t-val" x="586.3" y="197.0" text-anchor="start">0.789</text><rect class="s2" x="170" y="217" width="10" height="10" rx="2"/><text class="t-tick" x="186.0" y="226.0" text-anchor="start">top-scored mask</text><rect class="s3" x="313.0" y="217" width="10" height="10" rx="2"/><text class="t-tick" x="329.0" y="226.0" text-anchor="start">oracle: best of 3</text></svg><figcaption>Our mini test with the three released image encoders, one center point on our 40 COCO objects. Orange: the top-scored mask. Green: the oracle.</figcaption></figure>

The oracle column repeats the paper's shape. It rises from ViT-B to ViT-L (0.746 to 0.791) and then stays flat (0.789 for ViT-H). So the larger encoders already *have* the right mask. The top-scored column keeps rising (0.505, 0.555, 0.601): on our sample, the larger encoder ranks its three masks better. With three or five points, the order is mixed, and 40 objects are too few to settle it. The paper's 23 datasets settle what our sample cannot.

### How unsure is a mean of 40?

We can put a number on that noise. The 40 IoUs of ViT-H with one point have a mean of 0.601 and a standard deviation of 0.293. Some clicks get 0.95, and some get 0.01. The **standard error** tells how far such a mean usually lies from the mean of very many objects:

$$
\text{SE} = \frac{s}{\sqrt{N}} = \frac{0.293}{\sqrt{40}} = 0.046
$$

$$s$$ is the standard deviation, the usual distance of one IoU from the mean, and $$N$$ is the number of objects. A 95% range is about two standard errors on each side, so 0.601 ± 0.09. That is the range for one model.

The step from ViT-L to ViT-H on the top-scored mask is also 0.046. Is it real? Both encoders saw the same 40 objects, so the right test looks at the difference for each object. For ViT-L we saved only the mean, so we cannot run that test. The step can be real, but we have not proved it. To halve the error, you need four times as many objects.

## What does SAM know without being told? {§D.6}

SAM never learned a name. Does it still know that two wheels are alike? The last page of the experiments takes a quick look inside.

> [!PAPER] · §D.6 · pages 22 and 23
> [![Appendix D.6: to see if SAM captures any semantics, the team computes mask embeddings from an image crop around a mask and its flipped version, multiplies the image embedding by the binary mask and averages over the places](/img/papers/sam/p5-d6.png)](/img/papers/sam/p5-d6.png)
>
> [![Figure 17: a truck, a group of runners and boxes of fruit; a magenta box marks the query, and similar masks are coloured, at a low threshold in the top row and a high threshold in the bottom row](/img/papers/sam/p5-figure17.png)](/img/papers/sam/p5-figure17.png)
>
> **What it says:** the team asks if SAM can "capture any semantics in its representation", although it is "not trained with explicit semantic supervision". A mask embedding comes from "multiplying the image embedding by the binary mask, and averaging over spatial locations".
>
> **What it means:**
>
> Take the notes that the image encoder wrote about the picture. Keep only the notes under one mask, and average them. Now each mask is one vector, and you can ask which vectors are close.
>
> In the figure, the magenta box is the question. For one wheel of a truck, the nearest masks are other wheels. For one runner, they are other runners. So something about *kind* is in the vectors, although nobody gave SAM a name. The authors call the likeness "imperfect" and the result "preliminary".

A tiny example of such a mask embedding. Three places have the notes $$(1, 0)$$, $$(3, 2)$$ and $$(5, 9)$$, and the mask covers only the first two. Multiply by the mask, which drops the third, and average: $$\big((1, 0) + (3, 2)\big) / 2 = (2, 1)$$. That vector stands for the object.

> [!TAKEAWAYS] Key takeaways
> - **Masks from SAM alone are almost enough.** Without the masks that people helped to draw, the mIoU is only about 0.5 lower.
> - **One million photos are almost as good as eleven.** With 0.1 million, the score falls a lot.
> - **A bigger encoder helps, and then it stops.** ViT-H is much better than ViT-B but only a little better than ViT-L.
> - **In our test the large encoders ranked better.** The oracle stayed flat from ViT-L to ViT-H (0.791 and 0.789), and the top mask rose from 0.555 to 0.601. With only 40 objects, we have not proved that step.
> - **SAM groups like with like.** Masks of similar things get similar vectors, with no names in the training.

## Check yourself

<details>
<summary>You can pay for a ViT-L or for ten times more photos than your 1 million. What does Figure 13 advise?</summary>

Ten times more photos bring little beyond 1 million. Going from ViT-B to ViT-L brings a clear gain. So take the encoder first.

</details>

<details>
<summary>Our standard error is 0.046 with 40 objects. What is it with 160 objects and the same spread?</summary>

Half: $$0.293 / \sqrt{160} = 0.023$$.

</details>

<details>
<summary>Why is the gain from ViT-L to ViT-H a sign that the limit is somewhere else?</summary>

Doubling the encoder brought little *in this recipe*. So a larger encoder alone is not the next easy win. The plot does not say what is: more data, a longer training, another decoder or another test could each change the picture.

</details>

## Try it yourself

Use our table of three encoders. For each one, subtract the top score from the oracle score. (You get 0.241, 0.236 and 0.188.) Which encoder ranks its own masks best? Then write down what you would have to measure to be sure that this is not luck.

**Next:** [Where SAM fails](part-6-impact-and-summary.md) tests the model on thin spokes, small islands and sharp teeth.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_part5.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part5.py) reads 16 COCO pictures from Hugging Face. It places the center point of each of 40 objects by a distance transform and scores SAM's top-scored and oracle masks. It adds points by the error-region rule, prompts with the true boxes, makes proposals from a grid of points and computes the average recall. It also draws edge maps from SAM's masks, and repeats the point test with ViT-B and ViT-L. Every number of this part is in `results/part5.json` and `results/part5_stdout.txt`.

```bash
pip install torch torchvision transformers datasets pillow scipy opencv-python
python sam_part5.py        # uses facebook/sam-vit-base, -large and -huge, and about 140 MB of COCO data
```

<figure><img src="/img/papers/sam/part5-run.png" alt="Terminal output of sam_part5.py: the sample of 40 COCO objects and, for each object, the center point, the IoU of the three masks, the top-scored and oracle mask, and the IoU after 1 to 9 points" loading="lazy" /><figcaption>The first part of the output of sam_part5.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)


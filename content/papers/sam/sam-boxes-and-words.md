---
title: "Boxes and Words: SAM as a Partner"
description: "A detector draws the box, and SAM cuts out the object. People like the result more than the score does. Then a sentence takes the place of the box, with a trick that needs no captions."
part: 5.5
covers: "§7.4, §7.5, Table 5, Figures 11, 12 and 16, Appendices D.4 and D.5"
date: 2026-10-17
tags: [sam, segmentation, evaluation, zero-shot, computer-vision]
---

One worker in a warehouse knows every product by name and points at it with a laser. Another one is very good with a knife but knows no names. Together they can cut out "every box of tea".

SAM is the one with the knife. It cuts out what a **prompt** shows, and it never says what the thing is. So give it a partner. First a detector, which finds objects and draws boxes. Then a sentence. **How well do the pairs work, and what happens when the official score and human eyes disagree?**

## Instance segmentation {§7.4}

> [!PAPER] · §7.4 and Table 5 · pages 10 and 11
> [![Section 7.4: SAM is prompted with the output boxes of a detector; on mask AP it is reasonably close but behind ViTDet; its masks have crisper boundaries; in a human study SAM outperforms ViTDet](/img/papers/sam/p5-74.png)](/img/papers/sam/p5-74.png)
>
> [![Table 5: mask AP on COCO and LVIS v1, overall and by size, for ViTDet-H and SAM prompted with ViTDet boxes; the gap shrinks on the higher-quality LVIS masks](/img/papers/sam/p5-table5.png)](/img/papers/sam/p5-table5.png)
>
> **What it says:** the team runs a detector and will "prompt SAM with its output boxes". On mask AP, SAM is "reasonably close, though certainly behind ViTDet": 46.5 against 51.0 on COCO, and 44.7 against 46.6 on LVIS. Yet SAM's masks have "crisper boundaries", and "SAM consistently outperforms ViTDet in the human study". The caption adds that "the gap shrinks on the higher-quality LVIS masks".
>
> **What it means:**
>
> This is [composition](sam-one-model-many-jobs.md): a detector finds each object and draws a box, and SAM turns each box into a mask. The detector is ViTDet, a strong model that trained on these datasets. It also makes its own masks, so the comparison is exact: same boxes, two ways to draw the mask.
>
> The gap is 4.5 points on COCO but only 1.9 on LVIS. LVIS masks were drawn more carefully than COCO masks. The worse the reference masks, the more a model gains by copying their habits, and the more SAM loses by drawing what it sees.

> [!DEFINITION] Instance segmentation
> Find every object of known categories in a picture, and give each one its own mask and name. Two people get two masks. Semantic segmentation would paint both people with one class.

Mask AP is the standard score of instance segmentation. It is built from two counts. **Precision** is the share of the answers that are right. **Recall** is the share of the true objects that were found. The detector gives each mask a confidence, and for each class we sort all masks of the dataset by it.

Now walk down the list. A mask is a "hit" if its IoU with a true object of its category is at least $$t$$. That object must not have a hit yet. Otherwise it is a false alarm. At each step, compute precision and recall so far. The **average precision** is the area under the precision-recall curve:

$$
\text{AP}_t = \int_0^1 P_t(R) \, dR, \qquad \text{AP} = \frac{1}{10} \sum_{t \in \{0.50, \ldots, 0.95\}} \text{AP}_t
$$

$$P_t(R)$$ is the precision at recall $$R$$ with IoU threshold $$t$$. The integral is the area under that curve, a number from 0 to 1. COCO then averages over the ten thresholds from 0.50 to 0.95, and over the categories, and reports it in percent. **AP$$^S$$**, **AP$$^M$$** and **AP$$^L$$** are the same score for small, medium and large objects only.

A tiny example at $$t = 0.5$$, with 2 true objects and 3 predicted masks in order of confidence. The first is a hit: precision 1/1, recall 1/2. The second is a false alarm: precision 1/2, recall 1/2. The third is a hit: precision 2/3, recall 2/2.

The usual rule takes, at each recall, the best precision at that recall or higher. So the curve is 1.0 up to recall 0.5, then 2/3 up to recall 1.0. The area is $$0.5 \times 1 + 0.5 \times 2/3 = 0.833$$. (The COCO program reads the curve at 101 recall levels, from 0 to 1. Here 51 levels give 1 and 50 give 2/3, so it prints 0.835.)

The mask's IoU enters through $$t$$. At $$t = 0.95$$, a mask must match the reference almost pixel for pixel. If the reference has loose polygon edges, a crisp mask fails this test, and a mask that copies the loose style passes.

> [!PAPER] · Figure 11 · page 11
> [![Figure 11: histograms of mask quality ratings: LVIS ground truth 8.6, SAM 8.1, ViTDet-H 7.9, COCO ground truth 7.6](/img/papers/sam/p5-figure11.png)](/img/papers/sam/p5-figure11.png)
>
> [![The paragraph after Table 5: COCO ground truth quality is relatively low, SAM is unable to exploit these biases, and LVIS masks do not contain holes](/img/papers/sam/p5-74-biases.png)](/img/papers/sam/p5-74-biases.png)
>
> **What it says:** with LVIS ground-truth boxes, people rate SAM's masks "8.1 ± 0.07" and ViTDet's "7.9 ± 0.08". The LVIS masks get 8.6 and the COCO masks 7.6. "ViTDet exploits biases in the COCO and LVIS training data." On COCO, "ground truth quality is relatively low", and SAM is "unable to exploit these (generally undesirable) biases". LVIS masks also have habits: "masks do not contain holes".
>
> **What it means:**
>
> The surprising line is the last one in the legend. People rate COCO's own reference masks at 7.6, *below* both models. The people saw the COCO masks and the model masks as separate sets, so this is a hint and not a proof. The authors suspect that ViTDet learned the habits of the COCO labels, and that AP rewards those habits.
>
> "No holes" is an example of a habit. LVIS masks are simple polygons, so a plate with food on it is one solid shape. SAM sees the food on top and cuts it out. That is the next box.

> [!PAPER] · Figure 16 · page 22
> [![Figure 16: four examples from LVIS with the ground truth, ViTDet and SAM side by side: a table, a plate with orange slices, an airplane and an elephant; SAM's masks follow the edges more closely, and for the plate SAM cuts out the fruit](/img/papers/sam/p5-figure16.png)](/img/papers/sam/p5-figure16.png)
>
> [![Appendix D.4: an additional mask refinement iteration feeds the most confident mask with the box back to the decoder; SAM makes a valid modal prediction for the plate, which LVIS annotates amodally](/img/papers/sam/p5-d4.png)](/img/papers/sam/p5-d4.png)
>
> **What it says:** SAM gets "an additional mask refinement iteration": the most confident mask goes back to the decoder "together with the box prompt". For the plate, "SAM makes a valid modal prediction", whereas LVIS is "annotated amodally".
>
> **What it means:**
>
> Look at the elephant and the airplane in Figure 16. ViTDet's edges are wavy, as if drawn with a thick pen. SAM's edges follow the trunk and the wings. This is the "crisper boundaries" of §7.4, and the 256 × 256 masks of SAM's decoder help here.
>
> The refinement is one round of [the training game](sam-the-training-game.md). SAM draws a mask from the box, then gets its own mask back with the same box and draws again. It costs one more decoder pass, a fraction of a second.

> [!DEFINITION] Modal and amodal masks
> A **modal** mask covers only the visible pixels of an object. An **amodal** mask also covers the hidden parts, as you imagine them: the whole plate under the fruit. Both are valid; a dataset chooses one style.

We could not run ViTDet, so we took the true COCO boxes as prompts. The human study of Figure 11 also used true boxes, from LVIS. We scored SAM's masks with IoU against COCO's masks, before and after the refinement pass:

```text
mIoU with the box prompt: 0.808; after one refinement pass (mask + box back in): 0.823
refinement helped 26 objects, hurt 13
lowest box IoUs: #11 bed 0.003; #14 skis 0.528; #2 chair 0.651; #6 chair 0.660
```

A box is a much clearer prompt than a point. The mIoU rises from 0.601 with one center point to 0.808 with the box, and the refinement pass adds 0.015, to 0.823. It helped 26 objects, hurt 13 and left one almost unchanged: a small gain on average, not a gain on every object.

<figure><img src="/img/papers/sam/p5-boxes.png" alt="Three crops from COCO photos. Each has a green box prompt, SAM's mask in blue and the COCO mask as a red line" loading="lazy" /><figcaption>The true box (green) as the prompt. Blue: SAM's mask after the refinement pass. Red line: the mask in COCO. Left and middle: our two lowest IoUs. Right: an object with the median IoU.</figcaption></figure>

The lowest score is a lesson in ambiguity of a different kind. The "bed" in this COCO picture is almost hidden under teddy bears, so its box is full of bears. SAM itself guessed an IoU of only 0.569 for this mask. The real IoU with COCO's mask was 0.077, and after the refinement 0.003. The skis are thin and cross each other, so a small shift at the edge costs much IoU. On the refrigerator, at the median, look at the red line: COCO's polygon cuts a straight edge, and SAM follows the real one.

## Text to mask {§7.5}

> [!PAPER] · §7.5 · page 11
> [![Section 7.5: a proof-of-concept text prompt; training with CLIP image embeddings of masks larger than 100 squared pixels, which needs no new text annotations; at inference, CLIP text embeddings are the prompt](/img/papers/sam/p5-75.png)](/img/papers/sam/p5-75.png)
>
> [![Figure 12: a car photo with masks from text prompts: a wheel and beaver tooth grille are correct; a wiper and wipers fail, and succeed with one added point](/img/papers/sam/p5-figure12.png)](/img/papers/sam/p5-figure12.png)
>
> **What it says:** this is "a proof-of-concept". The training changes "in a way that does not require new text annotations". For each mask larger than $$100^2$$ pixels, the team extracts "the CLIP image embedding" of the masked object. Because CLIP aligns pictures and text, "we can train with image embeddings, but use text embeddings for inference". In Figure 12, "a wheel" and "beaver tooth grille" work; "a wiper" fails, and "an additional point prompt can help".
>
> **What it means:**
>
> The training masks have no words. For this test, the team used only the masks from the two stages where people helped.
>
> How can SAM learn text without text? The trick uses CLIP, which places a picture and its caption at almost the same point in one shared space. During training, SAM's prompt is the CLIP vector of the *picture* of the object. At test time, the prompt is the CLIP vector of a *sentence*. If CLIP's alignment is good, the two are close enough, and SAM never notices the swap.
>
> Appendix D.5 gives the recipe. It uses the largest public CLIP model (ViT-L/14 at 336 pixels). The crops around each object are enlarged 1 to 2 times, and half of the time the pixels outside the mask are set to zero. "Proof-of-concept" is honest: the paper shows pictures, not a score.

This is the one experiment that we cannot repeat. The released SAM weights have no text prompt: the model was trained without this CLIP path, and the text-trained version was not published. So we show no text result. The paper itself lists text among the [limits](sam-when-to-use-sam.md) of SAM.

> [!TAKEAWAYS] Key takeaways
> - **A detector plus SAM** gives a mask for each object. On the score, SAM is behind ViTDet: 46.5 against 51.0 on COCO, and 44.7 against 46.6 on LVIS.
> - **People see it the other way round:** 8.1 for SAM and 7.9 for ViTDet. The reference masks of COCO get only 7.6.
> - **Average precision rewards the habits of the reference masks.** ViTDet learned them, and SAM did not.
> - **A box says more than a point.** On our 40 objects, the mIoU is 0.601 with a point and 0.808 with a box.
> - **Text works through CLIP:** train with the vector of the picture of the object, and use the vector of a sentence later. The paper calls it a proof of concept, and it was not released.

## Check yourself

<details>
<summary>Two true objects, and the three answers in order are: hit, hit, false alarm. What is the AP?</summary>

Precision is 1 up to recall 1, because both hits come first. So the AP is 1.0. A false alarm at the end costs nothing.

</details>

<details>
<summary>An orange lies on a plate. What is a modal and what is an amodal mask of the plate?</summary>

The modal mask covers only the visible plate and leaves out the orange. The amodal mask also covers the part under the orange.

</details>

<details>
<summary>How can SAM learn to follow text with no text in the training data?</summary>

CLIP gives a picture and its own description a higher similarity than a picture and a wrong description. So the two vectors point in related directions, though they are not equal. SAM trains with the picture vector, and later gets the text vector from the same space.

</details>

## Try it yourself

Work out the AP of this list at $$t = 0.5$$, with 2 true objects: false alarm, hit, hit. Precision is 1/2 at recall 0.5 and 2/3 at recall 1.0. With the usual rule, the best precision at a recall or higher counts. (So it is 2/3 everywhere, and the AP is 0.667.)

**Next:** [What matters most](sam-what-matters-most.md) takes SAM apart and asks which piece does the work.


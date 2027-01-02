---
title: "One Click, Three Masks: We Run SAM"
description: "One click on a cat's ear gives three different masks, and all of them are right. We follow the photo through SAM step by step, and build IoU, the number that compares two masks."
part: 1.2
covers: "§1 (Task)"
date: 2026-10-15
tags: [sam, segmentation, foundation-models, computer-vision]
---

Touch the ear of a cat in a photo and say "this". Do you mean the ear, or the cat? You know what you want. A computer that sees only the place of your finger cannot know.

So what should a good model do with a click that has two right answers? We put that question to the real SAM: one photo, one click on an ear, and three masks come back. Then we need a fair way to say how much two masks agree.

## Let us run it

We loaded the released SAM with the largest image encoder, ViT-H (`facebook/sam-vit-huge`). The paper uses this model in its experiments. We gave the model one picture, the test photo from the `huggingface/cats-image` dataset. Then we made two separate tests: a click on an ear, and a click on a remote control.

> [!TIP] Try it
> Click on this photo yourself in the [live demo](/papers/sam/demo). The real SAM ViT-H answers each click with three masks and their scores.

<figure><img src="/img/papers/sam/p1-sample.png" alt="The sample picture: two tabby cats on a pink sofa with two remote controls. Two green dots mark the two clicks, one on the ear of the left cat and one on the buttons of the left remote control" loading="lazy" width="560" /><figcaption>The picture that this series uses: 640 × 480 pixels. The green dots are the two clicks: one on the left cat's ear at pixel (275, 62), and one on the buttons of the left remote control at pixel (80, 90).</figcaption></figure>

The code is in [`sam_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part1.py). These are its main lines for the first test:

```python
proc = SamProcessor.from_pretrained('facebook/sam-vit-huge')
sam = SamModel.from_pretrained('facebook/sam-vit-huge').to('mps').eval()
inp = proc(images=image, return_tensors='pt')
emb = sam.get_image_embeddings(inp['pixel_values'].to('mps'))       # the heavy part: once per picture

p = proc(images=image, input_points=[[[[275, 62]]]], input_labels=[[[1]]], return_tensors='pt')
out = sam(image_embeddings=emb, input_points=p['input_points'].float().to('mps'),
          input_labels=p['input_labels'].to('mps'), multimask_output=True)   # the light part: once per prompt
masks = proc.image_processor.post_process_masks(out.pred_masks.cpu(), p['original_sizes'], p['reshaped_input_sizes'])
```

```text
== the input pipeline (facebook/sam-vit-huge) ==
resize: longest side 640 -> 1024, scale 1.6000; picture becomes 1024 x 768
pad: 1024 x 768 -> 1024 x 1024 (zeros added below: 256 rows)
pixel tensor: (1, 3, 1024, 1024) = 3,145,728 numbers
image embedding: (1, 256, 64, 64) = 1,048,576 numbers (each of 64 x 64 = 4,096 cells covers 16 x 16 pixels)

== one click at (275, 62) on the left cat's ear ==
low-resolution mask logits from the decoder: (1, 1, 3, 256, 256)  (batch, prompts, 3 masks, 256, 256)
  mask 1: predicted IoU 0.946       427 pixels =   0.14% of the picture
  mask 2: predicted IoU 0.944       470 pixels =   0.15% of the picture
  mask 3: predicted IoU 0.980    49,520 pixels =  16.12% of the picture
  SAM ranks mask 3 first (highest predicted IoU)
```

A **tensor** is a table of numbers, and a **logit** is the raw score of one pixel. The "predicted IoU" is SAM's own mark for its mask; we build that number below. Most lines of the output are simple arithmetic, so we do it once by hand.

**Step 1: resize.** SAM's image encoder accepts only one size: a square of 1024 × 1024 pixels. Our photo is 640 × 480. SAM must make the photo larger, but it must not change its shape, because a stretched cat is a different picture. So SAM multiplies both sides by the same number $$s$$. It chooses $$s$$ so that the longer side becomes exactly 1024:

$$
s = \frac{1024}{\max(W, H)} = \frac{1024}{640} = 1.6, \qquad (W', H') = (s W, s H) = (1024, 768)
$$

Read it in three steps:

- $$W = 640$$ is the width and $$H = 480$$ is the height of the photo. $$\max(W, H)$$ means "the larger of the two numbers". Here $$\max(640, 480) = 640$$.
- $$s = 1024 / 640 = 1.6$$. Each side becomes 1.6 times longer.
- The new width is $$W' = 1.6 \times 640 = 1024$$ and the new height is $$H' = 1.6 \times 480 = 768$$. The shape does not change, because $$640 / 480 = 1024 / 768$$.

Why the longer side? If SAM made the shorter side 1024, the longer side would become $$640 \times 1024 / 480 \approx 1365$$. That is too wide for the square.

**Step 2: pad.** The picture is now 1024 pixels wide but only 768 pixels high. A square needs 1024 rows, so SAM adds $$1024 - 768 = 256$$ rows of zeros at the bottom. Think of a photo in a square frame, with a black strip below it. The input then has 3 colour numbers for each of the $$1024 \times 1024$$ pixels: $$3 \times 1024 \times 1024 = 3{,}145{,}728$$ numbers.

**Step 3: encode.** Put a grid of $$64 \times 64$$ squares over the picture, as a large chessboard. Each square covers $$1024 / 64 = 16$$ pixels on each side. The image encoder writes a list of 256 numbers for each square. The list describes what is in that square and around it: fur, the edge of an ear, the sofa. All the lists together are the **image embedding**: $$256 \times 64 \times 64 = 1{,}048{,}576$$ numbers.

**Step 4: decode.** The prompt and the image embedding go into the mask decoder. The decoder makes **three** masks of 256 × 256 and three scores. SAM then goes back to the size of the photo. It enlarges the scores to 1024 × 1024, cuts off the 256 padded rows and shrinks the rest to 640 × 480. A pixel with a score above 0 is in the mask.

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="SAM on our photo: the 640 by 480 photo is resized to 1024 by 768 and padded to 1024 by 1024, the image encoder makes a 256 by 64 by 64 embedding once, and the prompt encoder and mask decoder turn each prompt into three masks and three scores."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="14.0" y="40.0" width="120.0" height="74.0" rx="10"/><text class="t-note" x="74.0" y="62.0" text-anchor="middle">photo</text><text class="t-tick" x="74.0" y="82.0" text-anchor="middle">640 × 480</text><text class="t-tick" x="74.0" y="99.0" text-anchor="middle">× 3 colours</text><rect class="box" x="150.0" y="40.0" width="120.0" height="74.0" rx="10"/><text class="t-note" x="210.0" y="62.0" text-anchor="middle">resize + pad</text><text class="t-tick" x="210.0" y="82.0" text-anchor="middle">1024 × 768</text><text class="t-tick" x="210.0" y="99.0" text-anchor="middle">→ 1024 × 1024</text><rect class="box-2" x="286.0" y="40.0" width="120.0" height="74.0" rx="10"/><text class="t-note" x="346.0" y="62.0" text-anchor="middle">image encoder</text><text class="t-tick" x="346.0" y="82.0" text-anchor="middle">ViT-H/16</text><text class="t-tick" x="346.0" y="99.0" text-anchor="middle">runs once</text><rect class="box-ghost" x="422.0" y="40.0" width="120.0" height="74.0" rx="10"/><text class="t-note" x="482.0" y="62.0" text-anchor="middle">image embedding</text><text class="t-tick" x="482.0" y="82.0" text-anchor="middle">256 × 64 × 64</text><text class="t-tick" x="482.0" y="99.0" text-anchor="middle">1,048,576 numbers</text><line class="edge" x1="135.0" y1="77.0" x2="149.0" y2="77.0" marker-end="url(#ah)"/><line class="edge" x1="271.0" y1="77.0" x2="285.0" y2="77.0" marker-end="url(#ah)"/><line class="edge" x1="407.0" y1="77.0" x2="421.0" y2="77.0" marker-end="url(#ah)"/><rect class="box-1" x="422.0" y="160.0" width="120.0" height="54.0" rx="10"/><text class="t-note" x="482.0" y="182.0" text-anchor="middle">prompt</text><text class="t-tick" x="482.0" y="200.0" text-anchor="middle">click (275, 62)</text><line class="edge" x1="542.0" y1="187.0" x2="570.0" y2="187.0" marker-end="url(#ah)"/><line class="edge" x1="542.0" y1="77.0" x2="570.0" y2="120.0" marker-end="url(#ah)"/><rect class="box-3" x="574.0" y="96.0" width="170.0" height="116.0" rx="10"/><text class="t-note" x="659.0" y="120.0" text-anchor="middle">prompt encoder</text><text class="t-note" x="659.0" y="138.0" text-anchor="middle">+ mask decoder</text><text class="t-tick" x="659.0" y="160.0" text-anchor="middle">runs per prompt</text><text class="t-tick" x="659.0" y="178.0" text-anchor="middle">3 masks of 256 × 256</text><text class="t-tick" x="659.0" y="196.0" text-anchor="middle">+ 3 scores</text><line class="edge" x1="659.0" y1="216.0" x2="659.0" y2="244.0" marker-end="url(#ah)"/><rect class="box-on" x="540.0" y="248.0" width="204.0" height="46.0" rx="10"/><text class="t-note" x="642.0" y="268.0" text-anchor="middle">resize back to 640 × 480</text><text class="t-tick" x="642.0" y="285.0" text-anchor="middle">3 masks, 3 scores</text><text class="t-title" x="14.0" y="150.0" text-anchor="start">Heavy, once per picture</text><text class="t-muted" x="14.0" y="170.0" text-anchor="start">ViT-H: 637M weights</text><text class="t-title" x="14.0" y="268.0" text-anchor="start">Light, once per prompt</text><text class="t-muted" x="14.0" y="288.0" text-anchor="start">decoder: 4.1M weights</text><line class="edge-dim" x1="290.0" y1="140.0" x2="290.0" y2="300.0"/></svg><figcaption>SAM on our photo. The photo is resized to 1024 × 768 and padded to 1024 × 1024. The image encoder makes the 256 × 64 × 64 image embedding once. For each prompt, the prompt encoder and the mask decoder make three masks and three scores.</figcaption></figure>

> [!DEFINITION] Embedding
> A list of numbers (a vector) that describes something in a form that a network can use. A word, a patch of a picture, or a click can each become an embedding. SAM's **image embedding** is a grid of 64 × 64 vectors, with 256 numbers in each vector.

> [!DEFINITION] Encoder and decoder
> An **encoder** changes an input into an embedding. A **decoder** changes embeddings into the output that you want. SAM has two encoders (one for the picture, one for the prompt) and one decoder (for the mask).

## Three right answers

Now look at the three masks. One click on the ear gave three different answers.

<figure><img src="/img/papers/sam/p1-ear-masks.png" alt="Three zoomed panels of the left cat's head with the click on its ear. Mask 1 in yellow covers the ear, score 0.946, 427 pixels. Mask 2 in blue covers a slightly larger ear area, score 0.944, 470 pixels. Mask 3 in dark blue covers the whole cat, score 0.980, 49,520 pixels" loading="lazy" /><figcaption>One click on the ear gives three masks. Mask 1 and mask 2 are the ear (427 and 470 pixels). Mask 3 is the whole cat (49,520 pixels). SAM's own score is highest for the whole cat, 0.980.</figcaption></figure>

All three masks are correct answers. The click was on the ear, but a person who clicks there can want the ear or the cat. The paper calls this **ambiguity**.

SAM does not choose one answer. It gives a small set of valid answers and a **score** for each one. The score is SAM's own estimate of the quality of the mask. [How SAM learns](sam-how-sam-learns.md) shows where the score comes from.

> [!DEFINITION] Ambiguous prompt
> A prompt that fits more than one object. One point on an ear fits the ear, the head and the whole cat. The paper's example is "a point on a shirt": the person can want the shirt or the person who wears it.

## The score helps you to choose

The second click shows why the score is important. The click is on the buttons of a remote control.

<figure><img src="/img/papers/sam/p1-remote-masks-full.png" alt="Three panels of the full picture with the click on the remote control. Mask 1 in yellow covers some buttons, score 0.656. Mask 2 in blue covers the whole remote control, score 0.989. Mask 3 covers the back of the sofa with many holes, score 0.793" loading="lazy" /><figcaption>One click on the buttons of the remote control. Mask 1 is a group of buttons (score 0.656). Mask 2 is the whole remote control (0.989). Mask 3 is a large region of the sofa back with many holes (0.793). The scores put the whole remote first and the bad mask second, but the bad mask has the lowest quality.</figcaption></figure>

Here, the three masks are not all valid. Mask 3 covers the back of the sofa and has many holes. SAM gives it the score 0.793, which is lower than the score 0.989 of the good mask. So the score helps an application to choose. An application can keep the mask with the highest score, or it can show all three masks to a person. The score is not perfect: here, the bad mask 3 has a higher score than the good but small mask 1.

## A valid mask is enough {§1}

The paper makes this behaviour a rule. Its introduction describes the job of the model with one careful word:

> [!PAPER] · §1 Introduction · page 2
> [![The Task paragraph: In NLP and more recently computer vision, foundation models are a promising development that can perform zero-shot and few-shot learning for new datasets and tasks often by using prompting techniques. Inspired by this line of work, we propose the promptable segmentation task, where the goal is to return a valid segmentation mask given any segmentation prompt. A prompt simply specifies what to segment in an image, e.g., a prompt can include spatial or text information identifying an object. The requirement of a valid output mask means that even when a prompt is ambiguous and could refer to multiple objects (for example, a point on a shirt may indicate either the shirt or the person wearing it), the output should be a reasonable mask for at least one of those objects. We use the promptable segmentation task as both a pre-training objective and to solve general downstream segmentation tasks via prompt engineering](/img/papers/sam/p1-intro-task.png)](/img/papers/sam/p1-intro-task.png)
>
> **What it says:** the task is to "return a valid segmentation mask given any segmentation prompt". A prompt "simply specifies what to segment". When a prompt is ambiguous, for example "a point on a shirt may indicate either the shirt or the person wearing it", the output must be "a reasonable mask for at least one of those objects". The same task is "both a pre-training objective" and the way to solve other tasks.
>
> **What it means:**
>
> The task is simple to say: a hint goes in, and a mask comes out. "Any" is a strong word here. It means any type of hint, on any picture. The hint can be a position (a point or a box) or words.
>
> The difficult case is an ambiguous hint, a hint with two or more meanings. You touch a shirt in a photo and you say "this". Do you mean the shirt or the person? Both are fair answers, so the paper accepts a mask of either one. But the rule is not empty: a mask of half the shirt and half the wall is not reasonable.
>
> Why does the paper say "valid" and not "correct"? A "correct" mask needs one true answer. For an ambiguous click, there is no one true answer, so a strict teacher would punish good answers. "Valid" makes the job fair. [The training](sam-how-sam-learns.md) does this in a simple way: SAM makes three masks, and only the best of the three gets the error signal.

Our ear click is an example. "The ear" and "the cat" are both valid masks. A mask of half the ear and half the sofa is not valid. SAM gave the ear and the cat, so its answer is valid for this click.

## How much do two masks agree?

To compare two masks, the paper uses a number called **IoU**. It is on almost every page of the paper, so we build it slowly.

Draw one shape on a sheet of tracing paper, and a second shape on a second sheet. Put one sheet on the other and hold them up to a lamp. Some area is dark on both sheets: this is the **overlap**. Some area is dark on at least one sheet: this is the **total area** of the two shapes together. IoU asks one question: which fraction of the total area is overlap?

> [!DEFINITION] IoU (intersection over union)
> A number from 0 to 1 that tells how much two masks overlap. Count the pixels that are in both masks (the intersection). Divide by the pixels that are in at least one mask (the union). IoU = 1 means that the two masks are identical. IoU = 0 means that they have no pixel in common.

Why do we divide by the total area, and not by the size of the object? Imagine a lazy model that marks the *whole* picture as the cat. Its mask covers the cat completely. If we divided by the size of the cat, the lazy mask would get a perfect score. With IoU, the total area is now the whole picture, so the score is low: for our cat, $$49{,}520 / 307{,}200 = 0.16$$. IoU punishes missing pixels, and it also punishes extra pixels.

Now the formula. For two masks $$A$$ and $$B$$:

$$
\text{IoU}(A, B) = \frac{|A \cap B|}{|A \cup B|} = \frac{\sum_{i,j} A_{ij} B_{ij}}{\sum_{i,j} \max(A_{ij}, B_{ij})}
$$

Read the middle part first:

- $$A \cap B$$ (say "A and B") is the overlap: the pixels that are in both masks.
- $$A \cup B$$ (say "A or B") is the pixels that are in at least one mask.
- The bars $$| \ldots |$$ mean "count the pixels".

The right part gives the same counts with the 0s and 1s of the two masks. It looks at each pixel $$(i, j)$$ one at a time. There are only four possible cases:

| $$A_{ij}$$ | $$B_{ij}$$ | $$A_{ij} B_{ij}$$: in both? | $$\max(A_{ij}, B_{ij})$$: in at least one? |
|---|---|---|---|
| 0 | 0 | 0 | 0 |
| 1 | 0 | 0 | 1 |
| 0 | 1 | 0 | 1 |
| 1 | 1 | 1 | 1 |

The product is 1 only in the last row, where the pixel is in both masks. The maximum is 1 in the last three rows, where the pixel is in at least one mask. So the top sum counts the overlap, and the bottom sum counts the total area.

First, a small example. Mask $$A$$ has 4 pixels and mask $$B$$ has 4 pixels. 2 pixels are in both masks. The total area is not $$4 + 4 = 8$$, because then we count the 2 shared pixels two times: once in $$A$$ and once in $$B$$. So we subtract them one time:

$$
\text{IoU}(A, B) = \frac{2}{4 + 4 - 2} = \frac{2}{6} \approx 0.33
$$

Now the real masks. We computed the IoU of the two ear masks:

$$
\text{IoU}(\text{mask 1}, \text{mask 2}) = \frac{424}{473} = 0.896
$$

Mask 1 has 427 pixels and mask 2 has 470 pixels. 424 pixels are in both masks, and 473 pixels are in at least one mask. The check: $$427 + 470 - 424 = 473$$, because the union counts each pixel in the intersection once, not two times.

<figure class="fig"><svg viewBox="0 0 760 250" role="img" aria-label="IoU is the number of pixels in both masks divided by the number of pixels in at least one mask. For the two ear masks it is 424 divided by 473, which is 0.896."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Intersection over union (IoU)</text><circle class="s1" cx="130" cy="120" r="62" style="fill-opacity:0.45"/><circle class="s3" cx="190" cy="120" r="62" style="fill-opacity:0.45"/><text class="t-note" x="92.0" y="124.0" text-anchor="middle">A</text><text class="t-note" x="228.0" y="124.0" text-anchor="middle">B</text><text class="t-muted" x="160.0" y="206.0" text-anchor="middle">two masks A and B</text><text class="t-note" x="400.0" y="64.0" text-anchor="middle">intersection A ∩ B</text><text class="t-muted" x="400.0" y="84.0" text-anchor="middle">pixels in both</text><line class="edge" x1="320.0" y1="104.0" x2="480.0" y2="104.0"/><text class="t-note" x="400.0" y="128.0" text-anchor="middle">union A ∪ B</text><text class="t-muted" x="400.0" y="148.0" text-anchor="middle">pixels in at least one</text><text class="t-tick" x="560.0" y="64.0" text-anchor="start">ear mask 1 vs ear mask 2</text><text class="t-tick" x="560.0" y="92.0" text-anchor="start">A = 427 pixels, B = 470 pixels</text><text class="t-tick" x="560.0" y="116.0" text-anchor="start">both: 424 pixels</text><text class="t-tick" x="560.0" y="140.0" text-anchor="start">either: 473 pixels</text><text class="t-on" x="560.0" y="168.0" text-anchor="start">IoU = 424 / 473 = 0.896</text><text class="t-muted" x="20.0" y="236.0" text-anchor="start">IoU = 1 means the two masks are identical. IoU = 0 means they share no pixel.</text></svg><figcaption>IoU is the number of pixels in both masks divided by the number of pixels in at least one mask. For the two ear masks, IoU = 424 / 473 = 0.896.</figcaption></figure>

How do you read an IoU value? 1.0 means that the two masks are identical. Two careful people who draw the same object usually agree at an IoU of 0.85 to 0.91 (§5 of the paper). So above 0.9, two masks agree about as well as two people.

But if you need a thin part, such as a tail, a mask can miss it and still get 0.95. 0.5 means that only half of the total area is overlap. 0 means that the masks have no pixel in common.

Now we can understand SAM's scores. They are **predicted IoU** values. To measure how good a mask is, you compare it with a correct mask. SAM does not have one: it has only the picture and the click. So SAM *estimates* the IoU of its own mask.

A score of 0.98 means: "I think that this mask fits the thing that it covers with an IoU of about 0.98".

It does not mean "this is the thing that you want". The whole cat gets 0.980 even if you wanted only the ear. SAM learns to give these marks from masks where the right answer is known.

## A clearer hint gives one mask

A box is a less ambiguous prompt than a point. For a box, we asked SAM for its separate single mask (`multimask_output=False` in the code). This is a box around the right cat:

<figure><img src="/img/papers/sam/p1-box-mask.png" alt="The full picture with a green box around the right cat. The mask in blue covers the right cat. Score 0.996, 58,209 pixels" loading="lazy" width="480" /><figcaption>A box prompt from (255, 20) to (640, 360) around the right cat. SAM's single mask has the score 0.996: 58,209 pixels, 18.95% of the picture.</figcaption></figure>

More points also make the hint clearer. With two clicks, one on the ear and one on the body, the single mask is the whole cat (50,214 pixels, score 0.969). With the ear click alone, the same setting gives only the ear (465 pixels). [The task](part-2-the-task.md) looks at such cases one by one.

> [!TAKEAWAYS] Key takeaways
> - **One click on the ear gave three masks:** 427, 470 and 49,520 pixels, with the scores 0.946, 0.944 and 0.980. All three are valid.
> - **A valid mask** fits at least one sensible meaning of the prompt. Half an ear and half a sofa is not valid.
> - **IoU** is the pixels in both masks divided by the pixels in at least one. For the two ear masks it is 424 / 473 = 0.896.
> - **The score is a predicted IoU.** It is a guess of the model about its own mask, and it is not perfect.
> - **The path of a photo:** 640 × 480, then 1024 × 768, then a padded square of 1024 × 1024, then 256 × 64 × 64 numbers, then three masks.

## Check yourself

<details>
<summary>Mask A has 100 pixels, mask B has 80, and 60 are in both. What is the IoU?</summary>

The union is $$100 + 80 - 60 = 120$$, so the IoU is $$60 / 120 = 0.5$$.

</details>

<details>
<summary>A lazy model marks the whole photo as "cat". Why does it get a low IoU?</summary>

The union is then the whole photo, 307,200 pixels, and the cat is only 49,520 of them. The IoU is 0.16.

</details>

<details>
<summary>A photo has 800 × 1000 pixels (width × height). What are the scale and the padding?</summary>

The longer side is 1000, so $$s = 1024 / 1000 = 1.024$$. The photo becomes about 819 × 1024, and about 205 columns of zeros make it square.

</details>

## Try it yourself

Open the [live demo](/papers/sam/demo). The click on the ear is already there, so compare masks 1, 2 and 3. Then press Clear and click on the cat's back. Which mask wins now, and is it still ambiguous what you meant?

**Next:** [Foundation models](sam-foundation-models.md) explains where the idea of a model that you steer with a prompt comes from.

<details>
<summary>Run it yourself</summary>

The script behind this part is [`code/papers/sam/sam_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part1.py). It counts the weights of the three models and runs the picture through SAM ViT-H. It makes the masks for the two clicks and the box. It measures the time of the encoder and the decoder, and it saves every number in `results/part1.json`. The timing part needs the GPU of a Mac (PyTorch "mps").

```bash
pip install torch transformers datasets pillow
python sam_part1.py        # downloads facebook/sam-vit-base, -large and -huge (about 4.2 GB in total)
```

<figure><img src="/img/papers/sam/part1-run.png" alt="Terminal output of sam_part1.py: the parameter counts of the three SAM models, the input pipeline shapes, the three masks and scores for the ear click and the remote click, the worked IoU, the box prompt, the timing table, the amortized times and the dataset ratios" loading="lazy" /><figcaption>The full output of sam_part1.py, as it ran for this article.</figcaption></figure>

</details>


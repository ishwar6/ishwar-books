---
title: "The Task: A Valid Mask for Any Prompt"
description: "What may a prompt be, and when is a mask right if the click has two meanings? We turn the word valid into a formula and test it with clicks, a second point and a box on the cat photo."
part: 2.1
covers: "§2 (Task), Figure 3, §3 (Resolving ambiguity)"
date: 2026-10-17
tags: [sam, segmentation, prompts, ambiguity, computer-vision]
---

Put your finger on a shirt in a photo and say: "cut this out". One friend cuts out the shirt, and another one cuts out the whole person. Who is right? Both are. A third friend cuts out half the shirt and a piece of the wall, and that is wrong.

A model that learns from such requests needs a rule that says the same. Segment Anything puts the rule into one word: the mask must be **valid**. This page asks **what a prompt can be, and exactly when an answer to it is valid**. Then we test the rule on SAM itself.

## The idea: a task like "predict the next word" {§2}

> [!PAPER] · §2 · page 4
> [![The start of Section 2 of the paper, Segment Anything Task: next token prediction serves for pre-training and for downstream tasks, and the team wants a task with analogous capabilities](/img/papers/sam/p2-intro.png)](/img/papers/sam/p2-intro.png)
>
> **What it says:** in NLP, one task, next token prediction, serves for pre-training *and* for new tasks via prompts. The team wants "a task with analogous capabilities".
>
> **What it means:**
>
> GPT-3 learned one task: predict the next word. That one task let it do many others. The authors look for a task with the same power for masks.
>
> Look at the word *and* (the paper prints it in italics). The task of a language model does two jobs. First, it is the training job: read a text and guess the next word, billions of times. Second, it is the way to use the model after training. You write the start of a text, and the model continues it. A question, a translation and a summary are all "continue this text".
>
> So one task is both the school and the exam. The authors want the same two-in-one for pictures. The task must train a model on a very large set of masks. It must also be the handle that people and programs use later, for jobs that nobody planned.

> [!DEFINITION] Token
> One piece of text that a language model reads or writes: a word, a part of a word or a punctuation mark. "Next token prediction" means: from the tokens so far, guess the next one.

> [!DEFINITION] Pre-training
> The first, large training of a model, on a broad set of data, before any special job. A pre-trained model is the starting point. You then use it with prompts, or you train it a little more for one job. The task that the model learns in pre-training is its **pre-training objective**.

## What a prompt can be {§2}

> [!PAPER] · §2 · page 4
> [![The Task paragraph of Section 2: a prompt can be points, a box, a mask, text or any information indicating what to segment, and the task is to return a valid mask for any prompt](/img/papers/sam/p2-task-1.png)](/img/papers/sam/p2-task-1.png)
>
> **What it says:** a prompt is "any information indicating what to segment". The task is "to return a *valid* segmentation mask given any *prompt*".
>
> **What it means:**
>
> Imagine that you sit next to a friend with a photo between you. You want your friend to cut out one thing. You can put a finger on it, or say "not this part" with a finger somewhere else. You can draw a rough frame around it, or a quick outline. Or you can say "the cat". Each of these is a prompt, and each one gives a different kind of hint.
>
> The words "in general, any information" are important. The authors do not want a closed list of prompt types. A prompt is anything that tells the model *which* thing, as a text prompt can be any words. The task itself is one line: prompt in, valid mask out.

> [!DEFINITION] Foreground and background point
> A **foreground point** (a positive point, label 1) says "this pixel is part of the object". A **background point** (a negative point, label 0) says "this pixel is not part of the object". One prompt can hold many points of both kinds.

> [!DEFINITION] Bounding box
> The smallest rectangle around an object, with sides parallel to the edges of the picture. Four numbers give it: the left, top, right and bottom edges, $$(x_0, y_0, x_1, y_1)$$, in pixels. A detector gives its answers as bounding boxes.

<figure class="fig"><svg viewBox="0 0 760 244" role="img" aria-label="Five kinds of prompt: a foreground point, a background point, a box, a rough mask, and text."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="10.0" y="10.0" width="140.0" height="150.0" rx="10"/><g transform="translate(14,30) scale(0.95)" style="fill-opacity:0.35"><ellipse class="s4" cx="60" cy="70" rx="48" ry="26"/><circle class="s4" cx="112" cy="46" r="20"/><path class="s4" d="M98,32 L102,14 L112,28 Z"/><path class="s4" d="M114,28 L124,12 L128,32 Z"/><path class="s4" d="M14,66 C-4,60 -6,36 6,26 C10,38 14,52 22,58 Z"/></g><circle class="s3 ring" cx="72" cy="96" r="7"/><text class="t-note" x="80.0" y="182.0" text-anchor="middle">foreground point</text><text class="t-muted" x="80.0" y="200.0" text-anchor="middle">"this is part of it"</text><rect class="box-ghost" x="160.0" y="10.0" width="140.0" height="150.0" rx="10"/><g transform="translate(164,30) scale(0.95)" style="fill-opacity:0.35"><ellipse class="s4" cx="60" cy="70" rx="48" ry="26"/><circle class="s4" cx="112" cy="46" r="20"/><path class="s4" d="M98,32 L102,14 L112,28 Z"/><path class="s4" d="M114,28 L124,12 L128,32 Z"/><path class="s4" d="M14,66 C-4,60 -6,36 6,26 C10,38 14,52 22,58 Z"/></g><circle class="s3 ring" cx="222" cy="96" r="7"/><circle class="s2 ring" cx="280" cy="132" r="7"/><text class="t-tick" x="280.0" y="136.0" text-anchor="middle">−</text><text class="t-note" x="230.0" y="182.0" text-anchor="middle">background point</text><text class="t-muted" x="230.0" y="200.0" text-anchor="middle">"this is not part of it"</text><rect class="box-ghost" x="310.0" y="10.0" width="140.0" height="150.0" rx="10"/><g transform="translate(314,30) scale(0.95)" style="fill-opacity:0.35"><ellipse class="s4" cx="60" cy="70" rx="48" ry="26"/><circle class="s4" cx="112" cy="46" r="20"/><path class="s4" d="M98,32 L102,14 L112,28 Z"/><path class="s4" d="M114,28 L124,12 L128,32 Z"/><path class="s4" d="M14,66 C-4,60 -6,36 6,26 C10,38 14,52 22,58 Z"/></g><rect class="edge-on" x="316" y="36" width="128" height="78" rx="2" style="fill:none"/><text class="t-note" x="380.0" y="182.0" text-anchor="middle">box</text><text class="t-muted" x="380.0" y="200.0" text-anchor="middle">"it is inside here"</text><rect class="box-ghost" x="460.0" y="10.0" width="140.0" height="150.0" rx="10"/><g transform="translate(464,30) scale(0.95)" style="fill-opacity:0.35"><ellipse class="s4" cx="60" cy="70" rx="48" ry="26"/><circle class="s4" cx="112" cy="46" r="20"/><path class="s4" d="M98,32 L102,14 L112,28 Z"/><path class="s4" d="M114,28 L124,12 L128,32 Z"/><path class="s4" d="M14,66 C-4,60 -6,36 6,26 C10,38 14,52 22,58 Z"/></g><ellipse class="s1" cx="530" cy="89" rx="58" ry="32" style="fill-opacity:0.55"/><text class="t-note" x="530.0" y="182.0" text-anchor="middle">rough mask</text><text class="t-muted" x="530.0" y="200.0" text-anchor="middle">"about this shape"</text><rect class="box-ghost" x="610.0" y="10.0" width="140.0" height="150.0" rx="10"/><g transform="translate(614,30) scale(0.95)" style="fill-opacity:0.35"><ellipse class="s4" cx="60" cy="70" rx="48" ry="26"/><circle class="s4" cx="112" cy="46" r="20"/><path class="s4" d="M98,32 L102,14 L112,28 Z"/><path class="s4" d="M114,28 L124,12 L128,32 Z"/><path class="s4" d="M14,66 C-4,60 -6,36 6,26 C10,38 14,52 22,58 Z"/></g><text class="t-note" x="680.0" y="138.0" text-anchor="middle">"the cat"</text><text class="t-note" x="680.0" y="182.0" text-anchor="middle">text</text><text class="t-muted" x="680.0" y="200.0" text-anchor="middle">"the cat"</text><text class="t-muted" x="10.0" y="232.0" text-anchor="start">Each prompt gives the model a different kind of hint. Points can be mixed: two foreground points and one background point are one prompt.</text></svg><figcaption>Five kinds of prompt for the same object. A point says "here". A negative point says "not here". A box says "inside this frame". A rough mask gives the approximate shape. Text gives a name.</figcaption></figure>

The released SAM accepts points, boxes and masks. Text was [a separate experiment](sam-boxes-and-words.md) in §7.5 of the paper, and the released weights do not include a text encoder. In the Hugging Face version of SAM, each kind of prompt has its own input. Our script [`sam_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part2.py) uses all of them:

Here are its inputs. A mask prompt is a grid of **logits**, the raw scores of each pixel from an earlier answer:

```python
emb = sam.get_image_embeddings(proc(images=image, return_tensors='pt')['pixel_values'])    # once per picture

# points: (x, y) in pixels of the photo; label 1 = foreground, 0 = background
p = proc(images=image, input_points=[[[[180, 305], [100, 200]]]], input_labels=[[[1, 0]]], return_tensors='pt')
# a box: (x0, y0, x1, y1)
p = proc(images=image, input_boxes=[[[140, 285, 220, 345]]], return_tensors='pt')
# a mask: prev_logits, the 256 x 256 logits of an earlier answer; the dots stand for the inputs above
out = sam(image_embeddings=emb, input_points=..., input_labels=..., input_masks=prev_logits.reshape(1, 1, 256, 256),
          multimask_output=True)       # True: 3 masks and 3 scores; False: 1 mask and 1 score
```

## "Valid": one sensible meaning is enough {§2}

> [!PAPER] · §2 · page 4
> [![The rest of the Task paragraph: for an ambiguous prompt, the output should be a reasonable mask for at least one of the objects, like a coherent answer of a language model](/img/papers/sam/p2-task-2.png)](/img/papers/sam/p2-task-2.png)
>
> **What it says:** for an ambiguous prompt, the output "should be a reasonable mask for at least *one* of those objects", as a language model gives "a coherent response to an ambiguous prompt".
>
> **What it means:**
>
> Put your finger on a shirt in a photo and say "cut this out". Your friend can cut out the shirt or the whole person. Both answers are fair, because your finger was on both. A cut that takes half the shirt and a piece of the wall is not fair. It matches nothing that your finger could mean.
>
> The language model comparison makes this clear. Ask a chat model "Tell me about Java". It can talk about the island or about the programming language, and both answers are coherent. A text that mixes coffee, islands and code in every sentence is not.
>
> Between the lines, this rule also solves a practical problem. For an ambiguous prompt, there is no single correct mask to compare against, and a strict test would punish good answers. So the evaluation in §7 also reports an "oracle" score: of SAM's three masks, it takes the one that best matches the ground truth.

The paper gives the rule in words. To test it, we choose one way to put it in numbers. Think of a prompt as a finger on the photo, and list all the things that the finger can mean. A mask is valid if it matches at least one item of that list well.

$$
M \text{ is valid for } P \quad \Longleftrightarrow \quad \max_{O \in \mathcal{O}(P)} \text{IoU}(M, O) \ge \tau
$$

Read it from left to right:

- $$M$$ is the mask that the model gives, and $$P$$ is the prompt.
- $$\Longleftrightarrow$$ means "exactly when".
- $$\mathcal{O}(P)$$ is the set of objects that the prompt can mean. For a finger on a shirt, $$\mathcal{O}(P) = \{\text{shirt}, \text{person}\}$$.
- $$\max_{O \in \mathcal{O}(P)} \text{IoU}(M, O)$$ computes the IoU of the mask with each possible object and keeps the largest value. ([IoU](sam-one-click-three-masks.md) is the pixels in both, divided by the pixels in at least one.)
- $$\tau$$ (the Greek letter tau) is a threshold: the lowest IoU that we accept as "a reasonable mask". The paper gives no number. We use $$\tau = 0.5$$ here.

A small example. A mask with IoU 0.20 with the shirt and 0.90 with the person is valid, because the maximum, 0.90, is more than 0.5. It is a good mask of the person. A mask of half the shirt and part of the wall has 0.30 and 0.10. Its maximum is 0.30, so it is not valid.

Now a real click. We clicked once on the head of the right cat, at pixel (400, 325). The click can mean the head or the whole cat. As the reference for the head, we took SAM's best mask for a box around the head. For the cat, we took the mask that SAM gives for a box around the whole cat:

```text
reference "head": box [350, 262, 475, 362], the best of its 3 masks, 8,633 pixels (predicted IoU 0.904)
reference "cat":  Part 1 box mask of the right cat, 58,209 pixels
click at (400, 325):
  mask 1:   8,803 pixels, predicted IoU 0.740   IoU with head 0.739, with cat 0.151   -> best 0.739 (head)
  mask 2:  58,124 pixels, predicted IoU 1.006   IoU with head 0.149, with cat 0.996   -> best 0.996 (cat)
  mask 3: 144,150 pixels, predicted IoU 0.877   IoU with head 0.060, with cat 0.401   -> best 0.401 (cat)
  mask 3 covers 46.9% of the picture; 99.6% of the cat is inside it, and 86,200 of its pixels are not the cat
```

<figure><img src="/img/papers/sam/p2-valid.png" alt="Three copies of the photo with the click on the right cat's head. Mask 1 in yellow covers the head, score 0.740. Mask 2 in light blue covers the whole right cat, score 1.006. Mask 3 in dark blue covers the cat and large parts of the blanket and the sofa with many holes, score 0.877" loading="lazy" /><figcaption>One click on the right cat's head. Mask 1 is the head and mask 2 is the whole cat: both are valid. Mask 3 covers the cat and also 86,200 other pixels (blanket, sofa and parts of the other cat), so it matches no sensible meaning of the click.</figcaption></figure>

Apply the formula with $$\tau = 0.5$$:

$$
\begin{aligned}
\text{mask 1:}\quad & \max(0.739,\ 0.151) = 0.739 \ge 0.5 && \text{valid (the head)} \\
\text{mask 2:}\quad & \max(0.149,\ 0.996) = 0.996 \ge 0.5 && \text{valid (the cat)} \\
\text{mask 3:}\quad & \max(0.060,\ 0.401) = 0.401 < 0.5 && \text{not valid}
\end{aligned}
$$

Mask 3 contains almost all of the cat, but IoU punishes its 86,200 extra pixels. So "valid" asks for one good mask among the answers, not for three. SAM ranks mask 2 first, so an application that keeps the top mask gets a valid answer here. Its score, 1.006, is a little above 1. A real IoU cannot be above 1, but the score is only SAM's *estimate*, made without any reference.

## Figure 3: one point, three valid masks {§Figure 3}

> [!PAPER] · Figure 3 · page 4
> [![Figure 3 of the paper: four photos (an emu, a person with a backpack, an arm with a bottle, a sign with the word Zurich), each with one green point and three masks from whole to part to subpart](/img/papers/sam/p2-fig3.png)](/img/papers/sam/p2-fig3.png)
>
> **What it says:** "Each column shows 3 valid masks generated by SAM from a single ambiguous point prompt (green circle)."
>
> **What it means:**
>
> Read each column from top to bottom. The point stays in the same place, but the mask becomes smaller. In the second column, the point is on a backpack. The top mask is the whole person, the middle one is the backpack, and the bottom one is a small pocket of the backpack. In the fourth column, the point is on a sign: the whole board, then the word "ZURICH", then only the letter "Z".
>
> So the three masks are not three random guesses. They are the same object at three levels: the whole thing, a part of it and a part of that part. A person who clicked on the pocket can want any of the three. Note also what is missing: no mask of "the pocket and the ground next to it".

We did the same on our photo with three new clicks. They are on the dark tail of the left cat, a back paw of the right cat and the right remote control. This is the log of the tail click:

```text
click at (180, 305) on the dark tail of the left cat:
  mask 1 (tail              )   2,347 pixels =  0.76%   predicted IoU 0.980
  mask 2 (tail + back leg   )  12,024 pixels =  3.91%   predicted IoU 0.874
  mask 3 (whole cat         )  50,290 pixels = 16.37%   predicted IoU 0.962
  nested: 99.7% of mask 1 is inside mask 2, 99.4% of mask 2 is inside mask 3
  IoU between the masks: 1-2: 0.194, 1-3: 0.045, 2-3: 0.237
```

<figure><img src="/img/papers/sam/p2-fig3-ours.png" alt="A grid of nine crops in three columns and three rows, like Figure 3 of the paper. Column 1: the tail click gives the tail, the tail with the back leg, and the whole left cat. Column 2: the paw click gives the paw, the paw with the lower leg, and the whole right cat. Column 3: the remote click gives a few buttons, part of the remote, and the whole remote" loading="lazy" /><figcaption>Our version of Figure 3. Each column is one click (green dot), and each row is one of SAM's three masks. The masks grow from subpart to part to whole, and each one sits inside the next.</figcaption></figure>

The numbers show the structure of Figure 3. More than 99% of each mask lies inside the next one, and the size grows 5.1 times and then 4.2 times. The IoU between mask 1 and mask 3 is only 0.045, so these are really different answers.

<figure class="fig"><svg viewBox="0 0 760 290" role="img" aria-label="The three masks of the tail click are nested: the tail inside the tail and back leg inside the whole cat, with 2,347, 12,024 and 50,290 pixels."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">One click on the tail: three masks, each inside the next</text><g class="mark"><title>mask 3: 50,290 pixels</title><circle class="s3" cx="190.0" cy="160.0" r="110.0" style="fill-opacity:0.55"/></g><g class="mark"><title>mask 2: 12,024 pixels</title><circle class="s1" cx="220.9" cy="185.3" r="53.8" style="fill-opacity:0.55"/></g><g class="mark"><title>mask 1: 2,347 pixels</title><circle class="s2" cx="237.4" cy="198.8" r="23.8" style="fill-opacity:0.55"/></g><circle class="s4 ring" cx="237.4" cy="198.8" r="4"/><rect class="s2" x="380" y="59" width="12" height="12" rx="2"/><text class="t-note" x="400.0" y="70.0" text-anchor="start">subpart: mask 1: tail</text><text class="t-tick" x="400.0" y="90.0" text-anchor="start">2,347 pixels, predicted IoU 0.980</text><rect class="s1" x="380" y="117" width="12" height="12" rx="2"/><text class="t-note" x="400.0" y="128.0" text-anchor="start">part: mask 2: tail + back leg</text><text class="t-tick" x="400.0" y="148.0" text-anchor="start">12,024 pixels, predicted IoU 0.874</text><rect class="s3" x="380" y="175" width="12" height="12" rx="2"/><text class="t-note" x="400.0" y="186.0" text-anchor="start">whole: mask 3: whole cat</text><text class="t-tick" x="400.0" y="206.0" text-anchor="start">50,290 pixels, predicted IoU 0.962</text><text class="t-muted" x="380.0" y="252.0" text-anchor="start">99.7% of mask 1 is inside mask 2; 99.4% of mask 2 is inside mask 3</text><text class="t-muted" x="380.0" y="272.0" text-anchor="start">circle area is in proportion to the number of pixels</text></svg><figcaption>The tail click as three nested regions. The area of each circle is in proportion to the number of pixels: 2,347 for the tail, 12,024 for the tail and back leg, 50,290 for the whole cat.</figcaption></figure>

The ranking changes from click to click. On the tail, SAM puts the tail first (0.980). On the paw, it puts the whole cat first (0.998). But the score only says how well SAM thinks that a mask fits its thing. It does not know which of the things *you* meant.

## Why three masks, and not one?

§2 only asks for a valid mask. Why does SAM give three? One paragraph of §3 answers, and it explains why Figure 3 exists.

> [!PAPER] · §3 · page 5
> [![The Resolving ambiguity paragraph of Section 3: one output averages valid masks, so SAM predicts three masks (whole, part, subpart), trains only the one with the minimum loss and ranks them by estimated IoU](/img/papers/sam/p2-resolving.png)](/img/papers/sam/p2-resolving.png)
>
> **What it says:** "With one output, the model will average multiple valid masks". So SAM gives three masks ("whole, part, and subpart"), trains only the best one, and ranks them by an "estimated IoU".
>
> **What it means:**
>
> Imagine a student who sees the same exam question many times. Half of the time the answer key says "tail", and half of the time it says "cat". The safest single answer is a blur: half tail, half cat. A model with one output is that student, because in training the same kind of click comes with different masks.
>
> Three outputs remove the problem. Each output can learn one level. Only the output closest to the ground truth gets the penalty, so the other outputs keep their own answers. [How SAM learns](sam-how-sam-learns.md) explains this loss.

The averaging shows clearly in the numbers of one pixel. We use a simple loss here, the cross-entropy; [SAM's own loss](sam-how-sam-learns.md) has two other parts, but the idea is the same.

Take a pixel on the cat's back: it is part of the cat, but not part of the tail. A fraction $$q$$ of the people want the whole cat, so for them the correct answer at this pixel is 1. For the other people it is 0. A single output gives the pixel a probability $$p$$. Its average penalty is $$-\ln$$ of the probability of the right answer, weighted by how often each answer occurs:

$$
L(p) = q \cdot (-\ln p) \;+\; (1 - q) \cdot \big(-\ln (1 - p)\big)
$$

Read it from left to right:

- $$q \cdot (-\ln p)$$ is the penalty when the person wants the cat (correct answer 1), times how often that happens.
- $$(1 - q) \cdot (-\ln(1 - p))$$ is the penalty when the person wants only the tail (correct answer 0), times how often that happens.
- $$\ln$$ is the natural logarithm. $$-\ln$$ of a number near 1 is near 0, and $$-\ln$$ of a small number is large.

With $$q = 0.5$$, a confident "yes" ($$p = 0.99$$) costs $$0.5 \times 0.010 + 0.5 \times 4.605 = 2.308$$. A confident "no" ($$p = 0.01$$) costs the same 2.308. A shrug ($$p = 0.5$$) costs only 0.693. With $$q = 0.8$$, the best value is $$p = 0.8$$ with a loss of 0.500. In general, the smallest loss is always at $$p = q$$. The output learns the average answer.

<figure class="fig"><svg viewBox="0 0 760 316" role="img" aria-label="The loss of one pixel for a single output, when a fraction q of people want the cat and the rest want only the tail. The smallest loss is at p = q: 0.5 for q = 0.5 and 0.8 for q = 0.8."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Loss of one pixel when people disagree: L(p) = q·(−ln p) + (1 − q)·(−ln(1 − p))</text><line class="grid" x1="70.0" y1="262.0" x2="490.0" y2="262.0"/><text class="t-tick" x="62.0" y="266.0" text-anchor="end">0</text><line class="grid" x1="70.0" y1="194.0" x2="490.0" y2="194.0"/><text class="t-tick" x="62.0" y="198.0" text-anchor="end">1</text><line class="grid" x1="70.0" y1="126.0" x2="490.0" y2="126.0"/><text class="t-tick" x="62.0" y="130.0" text-anchor="end">2</text><line class="grid" x1="70.0" y1="58.0" x2="490.0" y2="58.0"/><text class="t-tick" x="62.0" y="62.0" text-anchor="end">3</text><text class="t-tick" x="70.0" y="280.0" text-anchor="middle">0</text><text class="t-tick" x="175.0" y="280.0" text-anchor="middle">0.25</text><text class="t-tick" x="280.0" y="280.0" text-anchor="middle">0.5</text><text class="t-tick" x="385.0" y="280.0" text-anchor="middle">0.75</text><text class="t-tick" x="490.0" y="280.0" text-anchor="middle">1</text><line class="axis" x1="70" y1="262" x2="490" y2="262"/><polyline class="l1" points="74.2,105.1 76.3,118.7 78.4,128.3 80.5,135.7 82.6,141.7 84.7,146.8 86.8,151.2 88.9,155.0 91.0,158.4 93.1,161.5 95.2,164.2 97.3,166.8 99.4,169.1 101.5,171.3 103.6,173.3 105.7,175.2 107.8,176.9 109.9,178.6 112.0,180.1 114.1,181.6 116.2,183.0 118.3,184.3 120.4,185.6 122.5,186.8 124.6,187.9 126.7,189.0 128.8,190.0 130.9,191.0 133.0,192.0 135.1,192.9 137.2,193.8 139.3,194.6 141.4,195.4 143.5,196.2 145.6,196.9 147.7,197.7 149.8,198.4 151.9,199.0 154.0,199.7 156.1,200.3 158.2,200.9 160.3,201.5 162.4,202.1 164.5,202.6 166.6,203.1 168.7,203.7 170.8,204.1 172.9,204.6 175.0,205.1 177.1,205.5 179.2,206.0 181.3,206.4 183.4,206.8 185.5,207.2 187.6,207.6 189.7,207.9 191.8,208.3 193.9,208.6 196.0,208.9 198.1,209.3 200.2,209.6 202.3,209.9 204.4,210.1 206.5,210.4 208.6,210.7 210.7,210.9 212.8,211.2 214.9,211.4 217.0,211.7 219.1,211.9 221.2,212.1 223.3,212.3 225.4,212.5 227.5,212.7 229.6,212.8 231.7,213.0 233.8,213.2 235.9,213.3 238.0,213.5 240.1,213.6 242.2,213.7 244.3,213.9 246.4,214.0 248.5,214.1 250.6,214.2 252.7,214.3 254.8,214.4 256.9,214.5 259.0,214.5 261.1,214.6 263.2,214.6 265.3,214.7 267.4,214.7 269.5,214.8 271.6,214.8 273.7,214.8 275.8,214.9 277.9,214.9 280.0,214.9 282.1,214.9 284.2,214.9 286.3,214.8 288.4,214.8 290.5,214.8 292.6,214.7 294.7,214.7 296.8,214.6 298.9,214.6 301.0,214.5 303.1,214.5 305.2,214.4 307.3,214.3 309.4,214.2 311.5,214.1 313.6,214.0 315.7,213.9 317.8,213.7 319.9,213.6 322.0,213.5 324.1,213.3 326.2,213.2 328.3,213.0 330.4,212.8 332.5,212.7 334.6,212.5 336.7,212.3 338.8,212.1 340.9,211.9 343.0,211.7 345.1,211.4 347.2,211.2 349.3,210.9 351.4,210.7 353.5,210.4 355.6,210.1 357.7,209.9 359.8,209.6 361.9,209.3 364.0,208.9 366.1,208.6 368.2,208.3 370.3,207.9 372.4,207.6 374.5,207.2 376.6,206.8 378.7,206.4 380.8,206.0 382.9,205.5 385.0,205.1 387.1,204.6 389.2,204.1 391.3,203.7 393.4,203.1 395.5,202.6 397.6,202.1 399.7,201.5 401.8,200.9 403.9,200.3 406.0,199.7 408.1,199.0 410.2,198.4 412.3,197.7 414.4,196.9 416.5,196.2 418.6,195.4 420.7,194.6 422.8,193.8 424.9,192.9 427.0,192.0 429.1,191.0 431.2,190.0 433.3,189.0 435.4,187.9 437.5,186.8 439.6,185.6 441.7,184.3 443.8,183.0 445.9,181.6 448.0,180.1 450.1,178.6 452.2,176.9 454.3,175.2 456.4,173.3 458.5,171.3 460.6,169.1 462.7,166.8 464.8,164.2 466.9,161.5 469.0,158.4 471.1,155.0 473.2,151.2 475.3,146.8 477.4,141.7 479.5,135.7 481.6,128.3 483.7,118.7 485.8,105.1" style="fill:none"/><g class="mark"><title>q = 0.5: smallest loss 0.693 at p = 0.5</title><circle class="s1 ring" cx="280.0" cy="214.9" r="6"/></g><polyline class="l3" points="74.2,58.0 76.3,58.0 78.4,58.0 80.5,61.0 82.6,70.8 84.7,79.1 86.8,86.3 88.9,92.7 91.0,98.3 93.1,103.4 95.2,108.1 97.3,112.4 99.4,116.3 101.5,120.0 103.6,123.5 105.7,126.7 107.8,129.7 109.9,132.6 112.0,135.3 114.1,137.9 116.2,140.3 118.3,142.7 120.4,144.9 122.5,147.1 124.6,149.1 126.7,151.1 128.8,153.0 130.9,154.8 133.0,156.6 135.1,158.3 137.2,159.9 139.3,161.5 141.4,163.1 143.5,164.6 145.6,166.0 147.7,167.4 149.8,168.8 151.9,170.1 154.0,171.4 156.1,172.7 158.2,173.9 160.3,175.1 162.4,176.3 164.5,177.4 166.6,178.5 168.7,179.6 170.8,180.6 172.9,181.7 175.0,182.7 177.1,183.7 179.2,184.6 181.3,185.6 183.4,186.5 185.5,187.4 187.6,188.3 189.7,189.2 191.8,190.0 193.9,190.8 196.0,191.7 198.1,192.5 200.2,193.2 202.3,194.0 204.4,194.8 206.5,195.5 208.6,196.2 210.7,197.0 212.8,197.7 214.9,198.4 217.0,199.0 219.1,199.7 221.2,200.4 223.3,201.0 225.4,201.6 227.5,202.3 229.6,202.9 231.7,203.5 233.8,204.1 235.9,204.6 238.0,205.2 240.1,205.8 242.2,206.3 244.3,206.9 246.4,207.4 248.5,207.9 250.6,208.4 252.7,209.0 254.8,209.5 256.9,209.9 259.0,210.4 261.1,210.9 263.2,211.4 265.3,211.8 267.4,212.3 269.5,212.7 271.6,213.2 273.7,213.6 275.8,214.0 277.9,214.5 280.0,214.9 282.1,215.3 284.2,215.7 286.3,216.1 288.4,216.4 290.5,216.8 292.6,217.2 294.7,217.6 296.8,217.9 298.9,218.3 301.0,218.6 303.1,219.0 305.2,219.3 307.3,219.6 309.4,219.9 311.5,220.3 313.6,220.6 315.7,220.9 317.8,221.2 319.9,221.5 322.0,221.7 324.1,222.0 326.2,222.3 328.3,222.6 330.4,222.8 332.5,223.1 334.6,223.3 336.7,223.6 338.8,223.8 340.9,224.1 343.0,224.3 345.1,224.5 347.2,224.7 349.3,224.9 351.4,225.1 353.5,225.3 355.6,225.5 357.7,225.7 359.8,225.9 361.9,226.1 364.0,226.2 366.1,226.4 368.2,226.5 370.3,226.7 372.4,226.8 374.5,226.9 376.6,227.1 378.7,227.2 380.8,227.3 382.9,227.4 385.0,227.5 387.1,227.6 389.2,227.7 391.3,227.7 393.4,227.8 395.5,227.8 397.6,227.9 399.7,227.9 401.8,228.0 403.9,228.0 406.0,228.0 408.1,228.0 410.2,228.0 412.3,227.9 414.4,227.9 416.5,227.8 418.6,227.8 420.7,227.7 422.8,227.6 424.9,227.5 427.0,227.4 429.1,227.2 431.2,227.1 433.3,226.9 435.4,226.7 437.5,226.5 439.6,226.2 441.7,225.9 443.8,225.6 445.9,225.3 448.0,225.0 450.1,224.6 452.2,224.1 454.3,223.6 456.4,223.1 458.5,222.5 460.6,221.9 462.7,221.2 464.8,220.4 466.9,219.5 469.0,218.5 471.1,217.3 473.2,216.0 475.3,214.5 477.4,212.7 479.5,210.5 481.6,207.7 483.7,204.1 485.8,198.8" style="fill:none"/><g class="mark"><title>q = 0.8: smallest loss 0.500 at p = 0.8</title><circle class="s3 ring" cx="406.0" cy="228.0" r="6"/></g><text class="t-tick" x="280.0" y="304.0" text-anchor="middle">p: the probability that the single output gives to "this pixel is part of the mask"</text><text class="t-tick" x="20.0" y="48.0" text-anchor="start">loss</text><text class="t-note" x="520.0" y="70.0" text-anchor="start">A pixel on the cat, not on the tail.</text><text class="t-muted" x="520.0" y="90.0" text-anchor="start">q = fraction of people who want the cat.</text><rect class="s1" x="520" y="113" width="10" height="10" rx="2"/><text class="t-note" x="536.0" y="122.0" text-anchor="start">q = 0.5: best p = 0.50</text><rect class="s3" x="520" y="139" width="10" height="10" rx="2"/><text class="t-note" x="536.0" y="148.0" text-anchor="start">q = 0.8: best p = 0.80</text><text class="t-muted" x="520.0" y="186.0" text-anchor="start">The best single answer is the</text><text class="t-muted" x="520.0" y="204.0" text-anchor="start">average of the answers, not one</text><text class="t-muted" x="520.0" y="222.0" text-anchor="start">of them. At p = 0.5 the pixel sits</text><text class="t-muted" x="520.0" y="240.0" text-anchor="start">on the threshold: a blurred mask.</text></svg><figcaption>The loss of one pixel for a single output. When half of the people want the cat (q = 0.5), the best probability is 0.5, exactly on the threshold. When 80% want the cat, the best probability is 0.8. One output learns the average of the answers.</figcaption></figure>

The released SAM has a fourth output for one mask (`multimask_output=False`). Training used it only for prompts with more than one point or box, so one click is new to it. We tried it anyway. We counted the pixels of its 256 × 256 output with a probability between 0.25 and 0.75: the pixels where the model hedges.

```text
tail    1 mask:   2,369 pixels, predicted IoU 0.999; IoU with masks 1/2/3: 0.991 / 0.195 / 0.045; low-res pixels with probability 0.25-0.75: 11 of 65,536
paw     1 mask:   1,851 pixels, predicted IoU 0.658; IoU with masks 1/2/3: 0.589 / 0.895 / 0.032; low-res pixels with probability 0.25-0.75: 2,746 of 65,536
paw     3 masks: low-res pixels with probability 0.25-0.75: 31 / 55 / 325
```

For the tail, the single output picks one level and is confident. For the paw, it hedges: 2,746 unsure pixels, against 325 or fewer in each normal mask, and a score of only 0.658. That looks like the blurred student, though one click is no proof. The team also trained a separate SAM with only one output, and people gave it lower ratings ([what people say](sam-what-people-say.md)).

## More prompts remove the ambiguity

Ambiguity is a property of the *prompt*, not of the model. Add information, and there is less of it. We gave the tail click a second point on the body of the left cat. We tried it once as a foreground point and once as a background point:

```text
tail (180, 305) + positive (foreground) point at (100, 200): 1 mask, 50,567 pixels, predicted IoU 0.983; IoU with tail mask 1 / 2 / 3: 0.045 / 0.236 / 0.991
tail (180, 305) + negative (background) point at (100, 200): 1 mask, 2,379 pixels, predicted IoU 0.970; IoU with tail mask 1 / 2 / 3: 0.987 / 0.195 / 0.045
```

<figure><img src="/img/papers/sam/p2-second-point.png" alt="Three copies of the left cat. Left: one green dot on the tail. Middle: a second green dot on the body gives a blue mask of the whole cat, 50,567 pixels, score 0.983. Right: a red dot on the body gives a yellow mask of only the tail, 2,379 pixels, score 0.970" loading="lazy" /><figcaption>The same tail click with a second point on the body. A foreground point (green) says "the body is part of it", and SAM gives the whole cat. A background point (red) says "the body is not part of it", and SAM gives only the tail.</figcaption></figure>

The second point picks the level: the whole cat (IoU 0.991 with mask 3 of the first click) or the tail (0.987 with mask 1). A little doubt can stay: after "not the body", the tail with the back leg would also fit.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_nested"></div><figcaption>The click on the tail as a rod through three masks, each one larger than the last. Add a second point on the body. As "and here", it leaves the whole cat. As "not here", it leaves the tail.</figcaption></figure>

A box also removes most of the ambiguity, because it tells the size of the object. We drew a box around the tail only:

```text
point (180, 305), 3 masks: 2,347 px (0.980), 12,024 px (0.874), 50,290 px (0.962)
box [140, 285, 220, 345], 3 masks: 2,315 px (0.989), 2,347 px (0.990), 2,402 px (0.986)
largest / smallest mask: point 21.4x, box 1.04x; IoU of box masks 1-2 0.986, 1-3 0.964, 2-3 0.977
```

<figure><img src="/img/papers/sam/p2-point-box.png" alt="Two rows of three crops of the left cat's tail. Top row, a point: the tail, the tail with the back leg, and the whole cat. Bottom row, a green box around the tail: three almost identical tail masks of 2,315, 2,347 and 2,402 pixels" loading="lazy" /><figcaption>Top: a point gives three levels, from 2,347 to 50,290 pixels. Bottom: a box around the tail gives three almost identical tail masks. The largest of them is only 1.04 times the smallest.</figcaption></figure>

With a point, the largest mask is 21.4 times the smallest. With a box, it is 1.04 times, and the three masks overlap with an IoU of 0.96 to 0.99. The box already answered the question "how large?". This is why the paper uses one mask for prompts with more than one element. In the released code, the user can choose.

> [!TAKEAWAYS] Key takeaways
> - **The task:** return a valid mask for any prompt: points, a box, a rough mask or text. Like next-word prediction, it is both the training job and the way to use the model.
> - **Valid** means a good mask for at least one sensible meaning. On the head click, the head (IoU 0.739) and the cat (0.996) are valid. A mask with 86,200 extra pixels has a best IoU of 0.401, so it is not.
> - **One point can give masks at several levels:** our tail click gave 2,347, 12,024 and 50,290 pixels. Each lies more than 99% inside the next.
> - **One output would learn the average.** The loss of a pixel is smallest at $$p = q$$, so a 50:50 pixel sits exactly on the threshold.
> - **More hints remove the doubt:** a second point picks the level, and a box tells the size.

## Check yourself

<details>
<summary>A mask has an IoU of 0.10 with the shirt and 0.62 with the person. Is it valid at τ = 0.5?</summary>

Yes. The largest value counts, and 0.62 is above 0.5. It is a fair mask of the person.

</details>

<details>
<summary>70% of the people who click here want the cat and 30% want the tail. What probability does a single output learn for a pixel on the back?</summary>

0.7, because the loss is smallest at $$p = q$$. That is the average of the answers, not an answer that anybody gave.

</details>

<details>
<summary>Why does a box leave almost no doubt, when a point does?</summary>

A box tells how large the object is. Around the tail, the three masks differ by a factor of 1.04, and for the point by a factor of 21.4.

</details>

## Try it yourself

Open the [live demo](/papers/sam/demo), choose the two cats and press Clear. Click on the dark tail of the left cat. Then add one Exclude point on its body, and look at Mask 0, the single mask. Is it only the tail? Try to find a click on the photo where all three masks are the same.

**Next:** [The training game](sam-the-training-game.md) shows how this task teaches a model, one click and one correction at a time.


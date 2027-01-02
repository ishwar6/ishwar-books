---
title: "The Task: A Valid Mask for Any Prompt"
description: "What may a prompt be, and when is a mask right if the click has two meanings? We turn the word valid into a formula and test it with clicks, a second point and a box on the cat photo."
part: 2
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

{{FIG:p2_prompt_kinds|Five kinds of prompt for the same object. A point says "here". A negative point says "not here". A box says "inside this frame". A rough mask gives the approximate shape. Text gives a name.}}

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

{{FIG:p2_nested|The tail click as three nested regions. The area of each circle is in proportion to the number of pixels: 2,347 for the tail, 12,024 for the tail and back leg, 50,290 for the whole cat.}}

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

{{FIG:p2_averaging|The loss of one pixel for a single output. When half of the people want the cat (q = 0.5), the best probability is 0.5, exactly on the threshold. When 80% want the cat, the best probability is 0.8. One output learns the average of the answers.}}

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

<!--PAGE
slug: sam-the-training-game
title: "The Training Game: Click, Look, Correct"
description: "A program plays the person: it clicks on an object, looks at the mask and clicks again where it is wrong. We read the rules of the eleven rounds and play them with the real SAM."
covers: "§2 (Pre-training), Appendix A (Training algorithm)"
-->

A teacher looks at a drawing of a cat. The tail is missing, so the teacher puts a finger there: "add this". A piece of sofa is coloured in: "remove this". The student draws again, with the old drawing still on the desk.

SAM learns in the same way, but nobody has time to be the teacher for a billion masks. So a program does it. **How do you write a program that behaves like a person who clicks and corrects?** This page reads the rules, turns each one into a small formula, and then plays the game.

## Pre-training: a game of prompts {§2}

The task of SAM is to give a valid mask for any prompt. That sentence already contains the training method:

> [!PAPER] · §2 · page 4
> [![The start of the Pre-training paragraph: the task suggests a pre-training algorithm that simulates a sequence of prompts for each sample and compares the masks with the ground truth](/img/papers/sam/p2-pretrain-1.png)](/img/papers/sam/p2-pretrain-1.png)
>
> **What it says:** pre-training "simulates a sequence of prompts" for each mask and "compares the model's mask predictions against the ground truth".
>
> **What it means:**
>
> For a language model, the training data writes its own questions: hide the next word, and ask the model for it. Masks can do the same. A program pretends to be a person who wants one object of the dataset. It clicks on it, looks at the model's answer, and clicks again where the answer is wrong. Each answer is compared with the true mask, and the difference trains the model. Of three masks, only the one closest to the truth is corrected ([how SAM learns](sam-how-sam-learns.md)).
>
> So the model learns from a short conversation: a first, vague hint, then corrections.

The **ground truth** is the correct mask of a training example. Appendix A of the paper gives the exact rules of the game.

> [!PAPER] · Appendix A · page 17
> [![The Training algorithm paragraph of Appendix A: the first prompt is a random foreground point or a noisy box, with box noise of 10% of the side length, at most 20 pixels](/img/papers/sam/p2-algo-1.png)](/img/papers/sam/p2-algo-1.png)
>
> **What it says:** the first prompt is a random point in the mask or a noisy box, with equal probability. The box noise has a "standard deviation equal to 10% of the box sidelength, to a maximum of 20 pixels".
>
> **What it means:**
>
> The first move of the game is a coin toss: a point or a box. A point lands on a random pixel of the object, so each pixel has the same chance. Large parts get more clicks than small ones, but a click can land on the tail. This is how ambiguity enters the training.
>
> A box is never perfect in real life. A person drags it by hand, and a detector makes small errors. So the training box shakes a little around the true box. A large object gets larger shifts, but the shift has a limit.

> [!DEFINITION] Standard deviation and normal noise
> **Normal noise** is a random number from the bell-shaped normal distribution, centred on 0. The **standard deviation** $$\sigma$$ (sigma) gives its usual size. About two thirds of the values fall between $$-\sigma$$ and $$+\sigma$$, and about 95% between $$-2\sigma$$ and $$+2\sigma$$.

The paper does not give a formula for the noise. This is the one of our script, for the left edge $$x_0$$ of a box of width $$w$$:

$$
\tilde{x}_0 = x_0 + \varepsilon, \qquad \varepsilon = \max\big(-20,\ \min(20,\ z)\big), \qquad z \sim \mathcal{N}\big(0,\ (0.1\, w)^2\big)
$$

Read it from left to right:

- $$\tilde{x}_0$$ (say "x-nought tilde") is the noisy left edge, and $$x_0$$ is the true left edge.
- $$\varepsilon$$ (epsilon) is the shift, and $$z$$ is the random number behind it. $$\sim \mathcal{N}(0, \sigma^2)$$ means "is drawn from a normal distribution with centre 0 and standard deviation $$\sigma$$". Here $$\sigma = 0.1\,w$$.
- $$\max$$ and $$\min$$ cut the shift at 20 pixels to each side. The same rule applies to the other three edges, with the height for $$y_0$$ and $$y_1$$.

A small example: a box 100 pixels wide gets $$\sigma = 10$$. Its left edge usually moves by up to 10 pixels, and rarely by up to 20. Our right cat has a tight box of 291 × 343 pixels, so $$\sigma = 29.1$$ for the x edges and $$34.3$$ for the y edges. Here the 20-pixel limit cuts the larger shifts.

(The paper's sentence can also mean a limit on $$\sigma$$ itself. This script limits each shift.) [One model, many jobs](sam-one-model-many-jobs.md) tests such boxes on the photo.

> [!PAPER] · Appendix A · page 17
> [![The rest of the Training algorithm: later points come from the error region, the previous mask logits go back in as a prompt, and there are 11 iterations in total](/img/papers/sam/p2-algo-2.png)](/img/papers/sam/p2-algo-2.png)
>
> **What it says:** each next point comes "uniformly from the error region". The last mask goes back in as "unthresholded mask logits", and with three masks the game goes on with "the one with the highest predicted IoU". There are "11 total iterations".
>
> **What it means:**
>
> This is the teacher with the drawing. One finger goes on a mistake: "add this" where the student missed a piece, "remove this" where the student coloured too much. The student draws again, with the old drawing still on the desk. The old drawing is the mask prompt. It goes back in as raw scores, not 0s and 1s, so "very sure" and "only just yes" stay different.
>
> The 11 rounds are one first prompt, 8 corrections, and 2 rounds with no new point. In those 2 rounds, the model gets its last mask and the old clicks, but no new one. So it can learn to clean up its own work.

> [!DEFINITION] False negative and false positive
> A **false negative** is a pixel of the object that the mask missed. A **false positive** is a pixel outside the object that the mask included. The **error region** is all pixels of both kinds.

> [!DEFINITION] Logits
> The raw scores of a network before the last step changes them into probabilities. A logit of 0 means a probability of 0.5. Large positive logits mean "almost surely yes", and large negative logits mean "almost surely no". SAM's mask logits form a grid of 256 × 256 numbers.

How likely is the next point to be a foreground point? The point is a random pixel of the error region, so the answer is the share of missed pixels in that region:

$$
E = \underbrace{(Y \setminus M)}_{\text{missed}} \;\cup\; \underbrace{(M \setminus Y)}_{\text{extra}}, \qquad \Pr(\text{next point is foreground}) = \frac{|Y \setminus M|}{|E|}
$$

Read it from left to right:

- $$Y$$ is the ground truth mask and $$M$$ is the model's mask.
- $$Y \setminus M$$ (say "Y without M") is the set of pixels in the truth but not in the mask: the false negatives. $$M \setminus Y$$ is the false positives.
- $$\cup$$ joins the two sets into the error region $$E$$, and $$|\ldots|$$ counts pixels.

A small example: the mask missed 30 pixels and added 10 extra pixels. Then $$|E| = 40$$, and the next point is a foreground point with probability $$30 / 40 = 0.75$$. Large errors attract more points, because they hold more pixels.

{{FIG:p2_sim_loop|The training game for one mask. The first prompt goes to SAM. The mask is compared with the ground truth. A point from the error region, plus the last mask logits, makes the next prompt. Only the small parts run again in each round: the prompt encoder and the mask decoder.}}

## We played the game

We cannot train SAM again, but we can play the same game with the trained model and watch the IoU after each round. We have no hand-drawn mask for our photo, so the target was the whole left cat (49,520 pixels). SAM drew that mask after [one click on the ear](sam-one-click-three-masks.md). The first point was the tail click, and all later points came from the error region. In the log, "only the previous mask" means that no point was added; the old points stay.

```text
target: the whole left cat (Part 1, ear click, mask 3), 49,520 pixels; its tight box [14, 56, 314, 472]
  round  1: first prompt: point (180, 305)                                                   ->   2,347 px, IoU 0.027 (score 0.980)
  round  2: + point (308, 214); error region 48,170 missed + 997 extra, P(+) = 0.980         ->  50,826 px, IoU 0.972 (score 0.998)
  round  3: - point (196, 293); error region 65 missed + 1,371 extra, P(+) = 0.045           ->  50,341 px, IoU 0.977 (score 0.996)
  round  4: - point (209, 294); error region 160 missed + 981 extra, P(+) = 0.140            ->  50,216 px, IoU 0.979 (score 0.993)
  ...
  round  8: no new point, only the previous mask                                             ->  50,318 px, IoU 0.978 (score 0.997)
  ...
  round 11: no new point, only the previous mask                                             ->  50,052 px, IoU 0.981 (score 0.993)
```

<figure><img src="/img/papers/sam/p2-sim-rounds.png" alt="Four crops of the left cat with a yellow outline of the target. Round 1: one green dot on the tail, only the tail is blue, IoU 0.027. Round 2: a second green dot on a front paw, the whole cat is blue, IoU 0.972. Round 3: a red dot near the tail, IoU 0.977. Round 11: nine dots, green and red, IoU 0.981" loading="lazy" /><figcaption>Rounds 1, 2, 3 and 11 of the game. The yellow line is the target, the whole left cat. Green dots are foreground points and red dots are background points. One foreground point in round 2 changes the tail into the whole cat.</figcaption></figure>

Round 1 shows two choices at work. SAM's third mask already fitted the whole cat, but SAM ranked the tail first. So the game went on with the tail.

Now use the formula on round 2. The tail mask missed 48,170 pixels of the cat and added 997 extra pixels. (Our target was drawn by SAM too, and it leaves out a part of the tail. That is why some tail pixels count as extra.)

So $$|E| = 49{,}167$$, and the next point is a foreground point with probability $$48{,}170 / 49{,}167 = 0.980$$. It was: a point on the front paw. In round 3, almost all of the error is extra pixels. The probability falls to 0.045, and the game sent a background point.

After round 2, the IoU stays near 0.98. The error that remains is a thin band of about 1,100 pixels along the edge of the fur. A point in that band adds little. The paper saw the same effect: "diminishing returns after 8 iteratively sampled points".

We also played 20 games with random first prompts, as the paper does: 7 started with a point and 13 with a noisy box. We played each game twice, with and without the mask prompt.

```text
  round:                  1      2      3      4      5      6      7      8      9     10     11
  with mask prompt:   0.974  0.971  0.973  0.975  0.975  0.976  0.979  0.979  0.979  0.979  0.979
  without:            0.974  0.969  0.970  0.954  0.965  0.972  0.965  0.965  0.964  0.967  0.967
```

{{FIG:p2_sim_curve|The IoU with the target after each round. The run from the tail click jumps from 0.027 to 0.972 in round 2. The mean of 20 games ends at 0.979 with the mask prompt and at 0.967 without it.}}

With a random first prompt on the whole cat, the mean starts high, at 0.974. The mask prompt keeps the answer steady. Without it, each new point on the fuzzy edge can push the mask the wrong way. The mean then ends at 0.967 instead of 0.979. Our target came from SAM itself, so this game cannot show how close SAM gets to a human mask. [The zero-shot experiments](part-5-zero-shot-experiments.md) do that.

> [!TAKEAWAYS] Key takeaways
> - **The game has 11 rounds:** one first prompt, 8 corrections and 2 rounds with no new point.
> - **The first prompt** is a random point of the mask or a noisy box, with equal chance. The noise is 10% of the side, at most 20 pixels.
> - **Each correction** is a random pixel of the error region. It is a foreground point with probability missed / (missed + extra).
> - **The old mask goes back in as logits,** so the model still knows where it was sure and where it was not.
> - **In our game** one point took the IoU from 0.027 to 0.972. Over 20 games, the mask prompt ended at 0.979, and without it the mean was 0.967.

## Check yourself

<details>
<summary>A mask missed 12 pixels and has 36 extra ones. How likely is the next point a background point?</summary>

The error region has 48 pixels, and 36 of them are extra. So the chance of a background point is $$36 / 48 = 0.75$$.

</details>

<details>
<summary>A box is 300 pixels wide. What is σ for its left edge, and how often does the limit of 20 pixels matter?</summary>

$$\sigma = 0.1 \times 300 = 30$$ pixels. About a third of the shifts lie beyond $$\pm 30$$, so more than a third lie beyond 20. The exact share is about half, 50%, and our script cuts them to 20.

</details>

<details>
<summary>Why are there two rounds without a new point?</summary>

The model then gets its last mask and the old clicks, but no new hint. It can learn to clean up its own work.

</details>

## Try it yourself

Play one round by hand. Draw the letter T on squared paper as the truth. Ask a friend to copy it from memory on a second sheet. Count the missed and the extra squares, and compute the chance that the next click is a foreground click. Then pick one wrong square at random and see if it matches.

**Next:** [One model, many jobs](sam-one-model-many-jobs.md) uses the trained model for work that it never practised.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part2.py) runs SAM ViT-H on the cat photo. It makes the three masks of each click, checks which masks are valid, and tries one output, a second point and a box. It plays the training game of Appendix A and tests noisy boxes. Every number goes to `results/part2.json`.

```bash
pip install torch transformers datasets pillow
python sam_part1.py        # the second script uses two masks that the first one saves
python sam_part2.py        # downloads facebook/sam-vit-huge (2.6 GB) if it is not cached
```

<figure><img src="/img/papers/sam/part2-run.png" alt="Terminal output of sam_part2.py: the three masks of the tail, paw and remote clicks, the validity check of the head click, the single-output test, the second point, the point and box on the tail, the 11 rounds of the training game and the noisy boxes" loading="lazy" /><figcaption>The first 60 lines of the output of sam_part2.py, as it ran for this article.</figcaption></figure>

</details>

<!--PAGE
slug: sam-one-model-many-jobs
title: "One Model, Many Jobs"
description: "A power socket does not know the lamp. SAM does not know the job: any program that can make a point or a box can use it. We shake a detector box until SAM fails, and see which jobs need a partner."
covers: "§2 (Zero-shot transfer, Related tasks, Discussion)"
-->

A power socket does not know what you will plug in. A lamp, a radio, a machine that nobody has invented yet: each works, because each has the right plug.

SAM has such a socket. Its plug is the **prompt**: a point, a box or a rough mask that says which object you want. A person can send it, and so can a program. **Which jobs can SAM then do that nobody trained it for, and where does it stop?**

## Promptable is not the same as interactive {§2}

> [!PAPER] · §2 · page 4
> [![The rest of the Pre-training paragraph: unlike interactive segmentation, the aim is to always predict a valid mask for any prompt, which automatic annotation needs](/img/papers/sam/p2-pretrain-2.png)](/img/papers/sam/p2-pretrain-2.png)
>
> **What it says:** interactive segmentation wants a valid mask "after enough user input". This task wants "to *always* predict a *valid mask* for *any prompt*", which "automatic annotation" needs.
>
> **What it means:**
>
> **Interactive segmentation** is the older field of click-and-correct tools, such as the "select object" tool in a photo editor. A person clicks, looks and clicks again until the mask is right. The first answer can be poor, because the person is there to fix it.
>
> Promptable segmentation removes that safety net: the first answer must already be valid. Why so strict? In the last stage of the data engine ([the data engine](part-4-data-engine-and-sa-1b.md)), a program puts a grid of points on each picture and keeps SAM's answers. Nobody clicks again. Filters remove many bad answers, but the good ones must already be there.

We played this click-and-correct game with SAM ([the training game](sam-the-training-game.md)), and it shows both views. The goal was the whole left cat, and the first click was on its tail. As an interactive tool, SAM was poor in round 1 (IoU 0.027) and good from round 2 (0.972). As a promptable model, SAM was right in every round. The tail was a valid answer to a click on the tail, and SAM was sure of it (0.980).

## Zero-shot transfer: the prompt is the connection {§2}

The task of SAM has two jobs. The first is training. The second is to be the handle for new work.

> [!PAPER] · §2 · page 4
> [![The Zero-shot transfer paragraph: downstream tasks are solved by engineering prompts, for example a cat detector box as the prompt for cat instance segmentation](/img/papers/sam/p2-zeroshot.png)](/img/papers/sam/p2-zeroshot.png)
>
> **What it says:** new tasks "can be solved by engineering appropriate prompts". For example, a cat detector's boxes, given to SAM as prompts, solve cat instance segmentation.
>
> **What it means:**
>
> This is the power socket. The maker of a lamp does not need to know the power station, because both follow the socket. For SAM, the prompt is the socket. Any program that can make points or boxes can use SAM.
>
> The cat example shows the recipe. A detector knows how to *find* cats, but it only gives boxes. SAM knows how to *cut out* a thing, but not how to find it. Connect the two, and you get a mask for each cat, with no more training of SAM. This is **zero-shot transfer**: a trained model does a new job, and its weights stay as they are. [Prompts meet masks](sam-prompts-meet-masks.md) does this with the boxes of YOLO and SAM on our photo.

> [!DEFINITION] Inference time
> The time when you use a trained model, after training has ended. At inference time, the weights do not change. "Test time" means the same.

A detector's box is never perfect. SAM saw noisy boxes in training, and here they pay off. We took the tight box of the right cat and shook it 30 times with our version of the training noise. Then we did 30 more with each of three larger noises. We compared each answer with the mask of the tight box. ("Corner shift" in the log is the mean change of one edge of the box.)

```text
tight box of the Part 1 cat mask: [348, 26, 639, 369] (width 291, height 343); its mask: 58,087 px, score 0.991, IoU with the Part 1 mask 0.998
  noise sd 10% of the side, at most 20 px (training)    mean corner shift  15.6 px: mean IoU 0.995, worst 0.970, 30/30 above 0.9
  noise sd 10% of the side, no limit                    mean corner shift  25.2 px: mean IoU 0.889, worst 0.000, 22/30 above 0.9
  noise sd 20% of the side, no limit                    mean corner shift  50.3 px: mean IoU 0.514, worst 0.000, 8/30 above 0.9
  noise sd 40% of the side, no limit                    mean corner shift 100.7 px: mean IoU 0.225, worst 0.000, 3/30 above 0.9
```

{{FIG:p2_box_noise|Noisy boxes around the right cat. With noise as in training, the masks hardly change (mean IoU 0.995). With larger noise, the boxes cut off parts of the cat or become very loose, and the mean IoU falls to 0.889, 0.514 and 0.225.}}

With the training noise, each edge moved 15.6 pixels on average, and all 30 masks stayed above IoU 0.9 (mean 0.995). SAM ignores a small error in the box, and a detector box needs exactly that. With larger noise, the boxes cut off the head or the legs, or become much too loose. Then the box no longer says "this cat".

The worst box without the limit, (377, 5, 692, 324), cuts off the cat's head. Its mask has almost no pixel of the cat (the IoU rounds to 0.000), and SAM's score is low, 0.474. But a loose box with 20% noise gave a wrong 2,035-pixel mask with a score of 0.824. So SAM handles small errors of the box well, and large errors badly. That fits its training with small noise, but one photo cannot prove the reason.

## Related tasks: many, but not all {§2}

> [!PAPER] · §2 · page 4
> [![The start of the Related tasks paragraph: a list of segmentation tasks, from interactive segmentation and edge detection to semantic, instance and panoptic segmentation](/img/papers/sam/p2-related-1.png)](/img/papers/sam/p2-related-1.png)
>
> **What it says:** "Segmentation is a broad field", and the paper names eight of its tasks.
>
> **What it means:**
>
> Each name in this list was a separate research field, with its own datasets, models and scores. The list is a quiet claim: one promptable model can stand in for many of these specialist models.

The table gives each task in one line, and the prompt that can turn it into a job for SAM. Semantic segmentation gives each pixel a class name. Instance segmentation gives each object its own mask.

| Task | What it gives | How SAM can do it |
|---|---|---|
| Interactive segmentation | a mask from a person's clicks | the clicks are the prompts |
| Edge detection | the lines where objects meet | a grid of points, then the edges of all the masks (§7.2) |
| Superpixelization | small groups of similar neighbour pixels | not a goal of the paper |
| Object proposal generation | about 1,000 masks of things that may be objects | a dense grid of points (§7.3) |
| Foreground segmentation | the main object against the background | a point or box on the main object |
| Semantic segmentation | a class name for each pixel | not alone: SAM gives no class names |
| Instance segmentation | a mask and a class for each object | detector boxes as prompts (§7.4) |
| Panoptic segmentation | semantic and instance segmentation together | not alone: it needs class names |

> [!PAPER] · §2 · page 4
> [![The rest of the Related tasks paragraph: the model adapts to many but not all tasks, and unlike a multi-task system it can do a new task as a component in a larger system](/img/papers/sam/p2-related-2.png)](/img/papers/sam/p2-related-2.png)
>
> **What it says:** the model adapts "to *many* (though not all)" tasks. Unlike a multi-task system, it can do "a new, different task at inference time" as "a *component* in a larger system".
>
> **What it means:**
>
> "Though not all" is an honest phrase. SAM does not know names. Semantic and panoptic segmentation need a name for each pixel, so SAM alone cannot do them. It needs a partner that knows names.
>
> A multi-task model is like a cook with three fixed recipes: it makes those three dishes very well, and nothing else. SAM is like a sharp knife. It makes no dish by itself, but every new recipe can use it.

> [!DEFINITION] Multi-task model
> One model that learns several fixed tasks at the same time, for example semantic, instance and panoptic segmentation. It is tested on the same tasks that it learned.

> [!DEFINITION] Task generalization
> The ability to do a task that was not part of the training. For SAM, the new task comes from a new way to make prompts, or from a new system around the model.

{{FIG:p2_multitask|Left: a multi-task model learns three fixed tasks and is tested on the same three. Right: SAM learns one task, and each new task comes from the part that makes its prompts: a detector, a grid of points or a person.}}

## Discussion: composition {§2}

> [!PAPER] · §2 · page 4
> [![The Discussion paragraph: prompting and composition allow tasks unknown at design time, as CLIP is a component of DALL-E, and a promptable model can be part of a larger algorithmic system](/img/papers/sam/p2-discussion.png)](/img/papers/sam/p2-discussion.png)
>
> **What it says:** prompting and composition allow "tasks unknown at the time of model design", as CLIP is a component of DALL·E. A promptable model can be "composed into a larger algorithmic system".
>
> **What it means:**
>
> Think of a building brick with a standard stud on top. The maker of the brick does not know what you will build, but every brick has the same connection. A foundation model with a prompt is such a brick. CLIP, which matches pictures with texts, is the example of the paper. The first DALL·E made many candidate pictures for a text, and CLIP ranked them by how well they matched it.
>
> The last sentence makes a fine point. An interactive tool is designed for a person who reads the screen. A promptable model can also take its prompts from a program, millions of times, with nobody watching. [The data engine](part-4-data-engine-and-sa-1b.md) and [the experiments](part-5-zero-shot-experiments.md) are such programs.

> [!DEFINITION] Composition
> Building a system from separate models, where the output of one model becomes the input of the next. For SAM, a detector's boxes or a grid of points become SAM's prompts, and SAM's masks become the output of the system.

{{FIG:p2_composition|Two examples of composition. CLIP is one block in the DALL·E image generator: it ranks the candidate pictures. SAM is one block in a cat instance segmenter: a cat detector gives the boxes, and SAM gives one mask for each box.}}

> [!TAKEAWAYS] Key takeaways
> - **Promptable, not only interactive:** the first answer must already be valid, because programs also send prompts and nobody corrects them.
> - **The prompt is the connection.** The boxes of a cat detector turn SAM into a tool that cuts out every cat.
> - **Small errors in a box do no harm.** With the noise of training, the mean IoU stayed at 0.995. With four times as much noise and no limit, it fell to 0.225.
> - **Many jobs, not all.** Jobs that need class names, such as semantic segmentation, need a partner that knows names.

## Check yourself

<details>
<summary>SAM gave the tail (IoU 0.027 with the cat) in round 1. Was that a failure?</summary>

As an interactive tool, yes: the person wanted the cat. As a promptable model, no: the tail is a valid answer to a click on the tail.

</details>

<details>
<summary>What do you need to count all the apples on a tree with SAM?</summary>

A partner that finds apples and gives a box for each one, or a grid of points and a way to tell apples from leaves. SAM alone gives masks with no names.

</details>

<details>
<summary>A loose box got a wrong mask with a score of 0.824. What does that teach you about the score?</summary>

The score is a guess of the model. Outside the kind of errors that it saw in training, a wrong mask can still get a high score.

</details>

## Try it yourself

Think of a job with pictures in your own work or hobby. Write three lines. Who makes the prompt: a person, a grid or a detector? What does SAM return? What is still missing? If the last line says "a name", you need a partner model.

**Next:** [The model](part-3-the-model.md) opens SAM and starts with its largest block, the image encoder.

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)


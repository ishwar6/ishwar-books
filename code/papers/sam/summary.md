---
title: "The Whole Paper on One Page: One Model That Cuts Out Anything"
label: Summary
order: -1
description: "Segment Anything from start to end in one sitting: the problem, five ideas with one equation each, one drawing of the whole system, the results in one table, and the limits."
covers: "The whole paper, §1 to §8 and the main appendices"
date: 2027-01-02
tags: [sam, segmentation, foundation-models, computer-vision, summary]
---

You want to cut a cat out of a photo. You click once on its ear. A program that is any good should now show you a clean cut-out. But did you mean the ear, or the cat? And what if the next photo shows cells under a microscope, which the program has never seen?

*Segment Anything* answers both questions with one model, called **SAM**. This page tells the whole story, from the problem to the limits. You need no other page to follow it.

## The paper in five sentences

1. To **segment** is to find the exact pixels of a thing in a picture, and older models usually knew only a fixed list of things.
2. The paper sets a new task: for any hint, such as a click or a box, return a mask that makes sense.
3. The model, SAM, reads a photo once with a large network, and then answers each click with a very small one.
4. Nobody had enough masks to train it, so SAM helped people to make them, and then made 1.1 billion more alone.
5. With no more training, SAM is often close to special models on new pictures and new jobs, but not always better.

## The problem: a list is never long enough

A **mask** is a grid of numbers with one number for each pixel: 1 on the object, 0 elsewhere. Here is the mask of a small object in a tiny photo of 3 rows and 4 columns:

$$
M = \begin{pmatrix} 0 & 1 & 1 & 0 \\ 1 & 1 & 1 & 0 \\ 0 & 0 & 0 & 0 \end{pmatrix}
$$

The object has 5 pixels, the five ones.

Before this paper, most models started with a list: person, car, dog. People drew masks for everything on the list, edge by edge, and the model learned those types. For a new type of cell, you started again with new photos and new masks. Some models could follow clicks and cut out unknown things, but each was made for that one job.

Language models had found a way out. You train one large model once, on very broad data. For a new job, you change only the text that you give it, the **prompt**. Such a model is called a **foundation model**. Using it on a new job with no more training is called **zero-shot**.

Can this work for cutting out objects? The team needed three things: a task that is broad enough, a model that is fast enough, and data that did not exist.

## Idea 1: any hint in, a sensible mask out {§2}

**The problem.** A language model learns from one simple game: guess the next word. What is the game for masks?

**The idea.** The prompt says *what* to cut out. It can be a click, a click that means "not this", a box or a rough mask. (The team also tried short texts, with a special version of SAM.)

The model must return a **valid** mask: a good mask for at least one thing that the prompt can mean.

The word "valid" does much work. We gave the real SAM one click on a cat's ear. Three masks came back: the ear with 427 pixels, a slightly larger ear with 470, and the whole cat with 49,520. All are right answers to the same click.

<figure><img src="/img/papers/sam/p1-ear-masks.png" alt="Three zoomed panels of a cat's head with a click on its ear. Two masks cover the ear, with 427 and 470 pixels. The third covers the whole cat, with 49,520 pixels" loading="lazy" /><figcaption>Our run of the released SAM: one click on the ear, three masks. SAM's own score is highest for the whole cat.</figcaption></figure>

To say how well two masks agree, the paper uses **IoU**, intersection over union:

$$
\text{IoU}(A, B) = \frac{\text{pixels in both masks}}{\text{pixels in at least one mask}}
$$

Our two ear masks share 424 pixels. Together they cover $$427 + 470 - 424 = 473$$, because we count the shared pixels only once. So their IoU is $$424 / 473 = 0.896$$. Equal masks get 1, and masks that do not touch get 0. The ear and the whole cat have an IoU near 0, although both are valid.

**What it changed.** One task now serves for training and for use. A program can also send the prompt: a cat detector sends boxes, and SAM cuts out every cat.

The full part: [what counts as a right answer](part-2-the-task.md) and [one model, many jobs](sam-one-model-many-jobs.md).

## Idea 2: read the photo once, answer each click fast {§3}

**The problem.** A good reading of a photo needs a large network, and a large network is slow. But a person who clicks wants the mask at once. The paper's target is about 50 milliseconds for each prompt, in a web browser.

**The idea.** Split the model in three.

- The **image encoder** is large. It is a Vision Transformer, a network that cuts the photo into small squares and lets them exchange information. It writes 256 numbers for each place of a 64 × 64 grid. This is the **image embedding**, the notes about the photo.
- The **prompt encoder** is tiny. It turns a click into 256 numbers that say where it is and what kind it is.
- The **mask decoder** is small. It reads the notes and the click, and draws the masks.

In the largest version, the image encoder holds 637.0 of 641.1 million weights, which is 99.4%. It runs once for each photo. Only the small parts run again for each click. So the average time for each click is

$$
T = \frac{T_{\text{enc}}}{k} + T_{\text{dec}}
$$

$$T_{\text{enc}}$$ is the time of the image encoder, and $$T_{\text{dec}}$$ is the time of the small parts. $$k$$ is the number of clicks on the photo. On our laptop, the first was 3,069 ms on the graphics chip and the second 17.5 ms on the processor. For one click, that makes about 3,087 ms. For 100 clicks, it is $$3{,}069 / 100 + 17.5 \approx 48$$ ms each.

{{FIG:p1_amortized|Our measurement: the time for each prompt when 1, 10 or 100 prompts share one reading of the photo. The slow part is shared, and the fast part stays at 17.5 ms.}}

**What it changed.** Clicking feels instant, once the photo has been read. The same trick makes extra training rounds cheap and lets SAM put a thousand clicks on one photo, as we will see.

The full part: [slow once, fast for each click](sam-slow-once-fast-per-click.md) and [the image encoder](part-3-the-model.md).

## Idea 3: a mask is a question to every pixel {§3, §A}

**The problem.** How can a network with only 4 million weights draw an exact shape?

**The idea.** It does not draw. It writes a short description of the wanted thing and compares it with each pixel. The decoder first lets the click and the photo's notes read each other, two times.

Then it gives one list $$w$$ of 32 numbers for each mask. It also gives one list $$f$$ of 32 numbers for each cell of a 256 × 256 grid. The score of a cell is their **dot product**: multiply the numbers in pairs and add.

$$
s = w \cdot f = w_1 f_1 + w_2 f_2 + \dots + w_{32} f_{32}
$$

If $$s$$ is above 0, the cell is in the mask. At the end, SAM enlarges the map of scores to the size of the photo.

A tiny example with 2 numbers: the description is $$w = (2, -1)$$. A fur cell with $$f = (3, 1)$$ gets $$2 \times 3 - 1 \times 1 = 5$$, so it is in. A sofa cell with $$f = (1, 4)$$ gets $$2 - 4 = -2$$, so it is out.

In the scene, each tile is a place of the photo, and its height is this score. Change the description from "ear" to "cat", and other tiles rise.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_card"></div><figcaption>The places of the photo never change. Only the description does. The tiles that rise above zero are the mask.</figcaption></figure>

**What it changed.** One more mask needs only one more list of 32 numbers and one more round of dot products. The expensive reading of the photo is shared. That is why SAM can offer three masks at almost no extra cost.

The full part: [how a click becomes numbers](sam-how-a-click-becomes-numbers.md) and [the mask decoder](sam-the-mask-decoder.md).

## Idea 4: three tries, and only the best one learns {§3, §A}

**The problem.** In training, the same click on an ear has the answer "ear" in one example and "cat" in another. A model with one output learns the average of the two, a blur that is wrong for everybody.

**The idea.** Let SAM give three masks, and correct only the one that is nearest to the answer:

$$
L_{\text{mask}} = \min_{m = 1, 2, 3} \left( 20 \, L_{\text{focal}}^{(m)} + L_{\text{dice}}^{(m)} \right)
$$

$$L_{\text{mask}}$$ is the **loss** of the masks, a number that training makes smaller, and $$m$$ counts the three masks. The **focal loss** grades each pixel and gives little weight to the easy ones. The **dice loss** grades the overlap of the whole mask.

Say the three masks have the losses 0.9, 0.2 and 1.5. Only the second one is corrected, and the others are left alone. In this way, the three can settle on different meanings, such as part, larger part and whole. Nobody forces them to.

{{FIG:p2_averaging|Why one output is not enough. If half of the people want the cat and half do not, the best single answer for a pixel of the body is 0.5: exactly undecided. (For this drawing we used the plain log loss.)}}

SAM must also say which of its three masks to show first. So it learns to guess the IoU of each of its own masks, with a second loss that is added to the first. That guess is its **score**. It can be wrong: on a phone in our test, SAM gave its favourite mask 0.951, and the real IoU was 0.012.

The training itself is a game of 11 rounds for each object. The first prompt is a click or a rough box. Then the program looks where the mask is wrong and clicks there, 8 times. Two more rounds have no new click. In each round, SAM also gets its last mask back as a hint. Only the small parts run again, so the rounds cost little.

**What it changed.** SAM answers a doubtful click with a short list in place of a blur.

The full part: [how SAM learns](sam-how-sam-learns.md), [the training game](sam-the-training-game.md) and [the training recipe](sam-the-training-recipe.md).

## Idea 5: let the model help to make its own data {§4, §5, §6}

**The problem.** The web is full of text and photos, but masks are rare there. The largest earlier set had 2.7 million masks.

**The idea.** A **data engine**: the model helps people to make masks, the new masks train a better model, and the better model helps more.

1. **People with SAM's help.** They click, SAM draws, and they correct. The time for a mask fell from 34 to 14 seconds. Result: 4.3 million masks.
2. **SAM first, then people.** SAM fills in the objects that it is sure about, and people add the difficult ones. Result: 5.9 million more.
3. **SAM alone.** It clicks on a net of 32 × 32 = 1,024 points in each photo and makes three masks for each. Result: 1.1 billion masks on 11 million photos.

But who throws away the bad masks in the third stage? Two tests look at the quality. First, SAM's own score must be above 0.88. Second, the mask must be **stable**. SAM cuts the same score map at two heights:

$$
\text{stability} = \frac{\text{pixels with } s > +1}{\text{pixels with } s > -1}
$$

If 95 pixels are above +1 and 98 are above −1, the stability is $$95 / 98 = 0.97$$: the mask hardly depends on the cut. The limit is 0.95. If it is 30 and 70, the stability is 0.43, and the mask goes. After that, copies of the same object are removed, and this step removes the most.

On our cat photo, 1,024 clicks gave 3,072 masks. After all the steps, 23 were left. The paper also clicks on 20 zoomed pieces of each photo. With them, we got 29.

{{FIG:p4_funnel|Our run of the third stage on two photos: the number of masks after each step. Most of them disappear because many clicks land on the same object.}}

The result is the dataset **SA-1B**, with masks from SAM alone. Are they good? Professionals corrected a sample of about 50,000 masks, and 94% of them kept an IoU above 90% with the corrected version.

The paper also asks who is in the photos. SA-1B has more photos from Europe and Asia than earlier sets, but Africa and low income countries stay rare. For groups of people, SAM's results are mostly alike, though older people got a higher score than middle-aged people. One clear gap is in clothing. One click gives 81.0 on people who look masculine and 76.3 on people who look feminine.

**What it changed.** A dataset with about 400 times more masks than the largest before it, and a model trained on it.

The full part: [the data engine](part-4-data-engine-and-sa-1b.md), [which masks to keep](sam-which-masks-to-keep.md), [the dataset](sam-sa-1b-the-dataset.md) and [fairness](sam-fairness.md).

## The whole system in one drawing

{{FIG:rks_system|Above: SAM at work. The photo is read once, and each click needs only the small parts on the right. The weights are our count of the largest released SAM. Below: the data engine. Each stage leaves less to people, and the last one makes the dataset that trains the final SAM.}}

Follow the lower half. A special version of SAM gets its clicks from a program, and its masks are filtered. The result trains the SAM that you can use.

## The results, and how to read them {§7}

The exam uses SAM as it is, with no more training. Each job gets its own prompts and a small program around them. (Text is the one exception: for it, the team trained a special version.)

| The job | The prompt | SAM | A model made for it |
|---|---|---|---|
| One click on 23 datasets, new to SAM | one point, far from the edges | ahead on 16 of 23 | RITM, the strongest older click model |
| The same, best of SAM's three masks | the same | ahead on 23 of 23 | RITM |
| People judge the masks, 7 datasets | one click | higher on all 7 | RITM |
| Draw the edges (ODS on BSDS500) | a net of points | 0.768 | HED 0.788, EDTER 0.840 |
| Find all objects (AR@1000 on LVIS) | a net of points | 59.3 | ViTDet-H 63.0 |
| Cut out each object (AP on COCO) | boxes from a detector | 46.5 | ViTDet-H 51.0 |

For all numbers, higher is better. **ODS** goes from 0 to 1 and balances the edges that are found and the edges that are right. **AR@1000** is the share of the objects that were found with up to 1,000 masks for each photo. **AP** rewards right masks and punishes false ones. Both go from 0 to 100, and both are averages over ten limits of IoU, from 0.50 to 0.95.

{{FIG:rks_wins|The key result as squares, one for each dataset. With the mask that SAM ranks first, it beats RITM on 16 of 23. If we may take the best of its three masks, it wins on all of them.}}

The range is wide. On cells under a microscope (BBBC038v1), SAM is 44.7 points of IoU ahead of RITM. On hands at daily work (GTEA), it is 21.4 points behind.

Read these numbers with care, for three reasons.

**One stored answer.** If you click on a shirt and the answer sheet says "person", a perfect shirt gets a low mark. So the score is hard on SAM. The second row lifts this, but it is a generous test: somebody who knows the answer picks the mask.

We saw the same gap in our own small test with 40 objects. The mean IoU was 0.601 for the mask that SAM ranks first and 0.789 for the best of three.

**Habits of the answer sheet.** ViTDet learned from the same kind of masks that it is graded on. SAM did not. On LVIS, ViTDet wins on the score, 46.6 against 44.7. In a separate test with the true boxes, people gave SAM's masks 8.1 out of 10, and those of ViTDet 7.9. The authors suspect that ViTDet learned the habits of the labels.

**Zero-shot is not free.** SAM loses on the scores of the last three rows, but it comes near with no training for the job.

The team also took pieces away. One million photos gave almost the same result as eleven million. The largest encoder was only a little better than the middle one.

The full part: [the exam](part-5-zero-shot-experiments.md), [our own test](sam-our-own-test.md), [what people say](sam-what-people-say.md), [edges and proposals](sam-edges-and-proposals.md), [boxes and words](sam-boxes-and-words.md) and [what matters most](sam-what-matters-most.md).

## Limits, and what the paper does not show {§8}

- **Thin parts and sharp edges.** The masks are drawn on a 256 × 256 grid. On a wheel that we drew ourselves, spokes of 1 or 2 pixels were mostly lost.
- **Small stray pieces.** The authors say that SAM sometimes invents them.
- **Many clicks.** A tool made for careful work with many clicks can be better.
- **Not real-time as a whole.** A click is fast, but each new photo needs the slow encoder. That is a problem for live video.
- **No names.** SAM knows where a thing ends, not what it is. Text prompts were only a first test, and the released model does not have them.
- **Special fields.** The authors expect tools made for one field to win there.

The paper does not show how well SAM's score picks the right one of its three masks in daily use. It also cannot tell you how SAM does on *your* pictures. For that, try twenty of them.

Later papers took up several of these limits. They add a memory for video, a small encoder, sharper edges or medical pictures. One finds all things that fit a short phrase. They are in [five papers after SAM](sam-five-papers-after-sam.md).

This page leaves out the details of the layers, the loss formulas, the full training settings and the list of the 23 datasets.

> [!TAKEAWAYS] What to remember
> - **The task:** any hint in, a valid mask out. Training and use play the same game.
> - **The split:** a large encoder reads the photo once, and a small decoder answers each click.
> - **The mask:** a dot product between one short description and every cell of a grid.
> - **The doubt:** three masks, and only the best one is corrected. A learned score ranks them.
> - **The data:** SAM helped people, then worked alone. 1.1 billion masks on 11 million photos.
> - **The result:** one click beats the older click model on 16 of 23 new datasets, and on all 23 with the best of three.
> - **The limits:** thin parts, slow first reading, no names.

## Check yourself

<details>
<summary>You click on the wheel of a car. Why is one mask not enough, and what does SAM give?</summary>

You can mean the tyre, the wheel or the car. A model with one output would learn the average, a blur. SAM gives three masks, each with a score.

</details>

<details>
<summary>The encoder needs 2,000 ms and the decoder 20 ms. What does each click cost for 1 click and for 50 clicks on the same photo?</summary>

One click: $$2{,}000 + 20 = 2{,}020$$ ms. Fifty clicks: $$2{,}000 / 50 + 20 = 60$$ ms each.

</details>

<details>
<summary>The description is <i>w</i> = (1, 3). Is a cell with <i>f</i> = (4, −2) in the mask?</summary>

$$1 \times 4 + 3 \times (-2) = -2$$. That is below 0, so the cell is outside.

</details>

<details>
<summary>A mask has 40 pixels above +1 and 80 above −1. What is its stability, and what happens to it?</summary>

$$40 / 80 = 0.5$$. Half of the mask depends on where you cut, so the filter throws it away.

</details>

<details>
<summary>SAM has a lower AP than ViTDet, but people prefer its masks. How can both be true?</summary>

The AP compares with stored masks, and ViTDet probably learned their habits. People look at the photo and judge the edge itself. The two tests also used different boxes.

</details>

## Where to go next

| Your question | Start here |
|---|---|
| I want to click on a photo myself | [the live demo](/papers/sam/demo) |
| What came before, and what is a loss? | [the road to SAM](background-the-road-to-sam.md) |
| I want the story from the start, slowly | [the big idea](part-1-the-big-idea.md) |
| How does the network work inside? | [the model](part-3-the-model.md) |
| How do you make a billion masks? | [the data engine](part-4-data-engine-and-sa-1b.md) |
| Can I trust the results? | [the exam](part-5-zero-shot-experiments.md) |
| Should I use SAM for my job? | [when to use SAM](sam-when-to-use-sam.md) |

---
title: "The Big Idea: Segment Anything"
description: "You point at a thing in a photo and the model cuts it out. We read the title, Figure 1 and the abstract of the paper, and build the one object you need first: a mask, a sheet of 0s and 1s."
part: 1
covers: "Title, Figure 1, Abstract"
date: 2026-10-15
tags: [sam, segmentation, foundation-models, computer-vision]
---

Hold a photo in one hand and a pair of scissors in the other. A friend points at something in the photo and says: "cut that out". You do not need a list of allowed things. You do not even need its name. You see where the finger is, and you cut.

In April 2023, twelve researchers at Meta AI Research (FAIR) built a computer model that does this, and called the paper *Segment Anything*. You click on a thing, and the model returns the pixels that it takes for that thing. This page reads the title, the first figure and the abstract. **What did they promise, and what three things did they have to build?**

Each piece shows the exact lines of the paper and then explains them.

> [!DEFINITION] Definition boxes
> A yellow box like this explains one technical word, the first time that the word occurs. If you know the word, skip the box.

## The title {§Title}

> [!PAPER] · Title · page 1
> [![The title of the paper: Segment Anything](/img/papers/sam/p1-title.png)](/img/papers/sam/p1-title.png)
>
> **What it says:** "Segment Anything."
>
> **What it means:**
>
> Imagine a photo and a pair of scissors. You want to cut out one thing: the cat, only its ear, or the cup on the table. "Segment" means this cut, but on a computer. For each dot of the photo, the computer must say "inside" or "outside".
>
> "Anything" is the difficult word. Before this paper, most models learned a fixed list, for example 80 types of object. It could cut out a "dog", but not the dog's collar if "collar" was not on the list. The title promises a model with no list: you show it a thing, and it cuts out that thing. The thing can be a cat, a button on a remote control, a cell in a microscope picture or a bag in an X-ray picture.
>
> Also see what the title does not say. It does not say "*Recognize* Anything". SAM cuts out the object, but it does not tell you the name of the object.

> [!DEFINITION] Pixel
> One dot of a digital picture. A picture of 640 × 480 pixels has 480 rows of 640 dots, which is 307,200 dots. Each dot holds a colour as three numbers: red, green and blue.

> [!DEFINITION] Segmentation
> The job to find which pixels of a picture belong to which object. Classification gives one label for the whole picture. Segmentation gives an answer for each pixel.

> [!DEFINITION] Mask
> A grid with one number for each pixel of the picture. The number is 1 where the object is and 0 where the object is not. A model usually makes a score for each pixel first. A threshold then changes the scores into 1s and 0s.

Computer vision has many types of output for one picture. The figure shows four of them on a small toy picture with two cats on a sofa.

{{FIG:p1_seg_kinds|Four types of output for one picture. Classification gives one label. Detection gives one box for each object. Semantic segmentation gives a class to each pixel, but it does not separate the two cats. Instance segmentation gives a separate mask for each cat.}}

> [!DEFINITION] Semantic and instance segmentation
> **Semantic segmentation** gives each pixel a class from a fixed list, for example "cat", "sofa" or "sky". Two cats get the same class, so the model does not separate them. **Instance segmentation** gives a separate mask to each object, so "cat 1" and "cat 2" are different. SAM makes masks of single objects, so its output is like instance segmentation. But SAM does not give a class name to the mask.

Think of the photo as a sheet of squared paper, with one square for each pixel. Take a pen. Write 1 in each square that the object covers, and write 0 in all the other squares. This sheet of numbers is the mask.

{{FIG:p1_mask_grid|A mask is a grid of numbers with the same size as the picture: 1 where the object is and 0 elsewhere. The area of the mask is the number of 1s. On our cat photo, SAM's smallest mask for a cat's ear has 427 ones in a grid of 307,200 numbers.}}

Mathematics writes the same sheet in one line. For a picture with $$H$$ rows and $$W$$ columns of pixels:

$$
M \in \{0, 1\}^{H \times W}, \qquad M_{ij} = \begin{cases} 1 & \text{if pixel } (i, j) \text{ is part of the object} \\ 0 & \text{if it is not} \end{cases}
$$

Read the line from left to right:

- $$M$$ is the name of the sheet: the mask.
- $$\in$$ means "is a". So the first part says: "$$M$$ is a grid of $$H$$ rows and $$W$$ columns, and each square holds 0 or 1". For a photo of 640 × 480 pixels, $$H = 480$$ and $$W = 640$$.
- $$M_{ij}$$ is the number in row $$i$$ and column $$j$$. The large bracket gives the rule for this number: 1 inside the object, 0 outside.

Here is a very small example: a mask of 4 rows and 5 columns. The object is the group of 1s.

$$
M = \begin{bmatrix} 0 & 0 & 0 & 0 & 0 \\ 0 & 1 & 1 & 0 & 0 \\ 0 & 1 & 1 & 1 & 0 \\ 0 & 0 & 0 & 0 & 0 \end{bmatrix}, \qquad M_{2,3} = 1, \qquad M_{1,1} = 0
$$

$$M_{2,3} = 1$$ because the square in row 2, column 3 is part of the object. $$M_{1,1} = 0$$ because the top-left square is not.

How large is the object? Count the 1s. Each 1 is one pixel of the object, so the count is the area:

$$
\text{area}(M) = \sum_{i=1}^{H} \sum_{j=1}^{W} M_{ij}
$$

The symbol $$\sum$$ (the Greek capital letter sigma) means "add all of these". There are two of them, because the grid has two directions. The inner sum adds the numbers along one row, from column 1 to column $$W$$. The outer sum does this for each row, from row 1 to row $$H$$. For the small example, the four rows give:

$$
\text{area}(M) = \underbrace{0}_{\text{row 1}} + \underbrace{2}_{\text{row 2}} + \underbrace{3}_{\text{row 3}} + \underbrace{0}_{\text{row 4}} = 5
$$

The same count works on a real mask. In [our first run](sam-one-click-three-masks.md), SAM cuts out a cat's ear, and the sheet has 427 ones.

How did the field get here, and how is SAM different from a detector such as YOLO? The [road to SAM](background-the-road-to-sam.md) tells that story.

## Figure 1: the project in one picture {§Figure 1}

> [!PAPER] · Figure 1 · page 1
> [![Figure 1 of the paper in three panels. (a) Task: promptable segmentation. Points, a box, a mask or the text cat with black ears go into a model with an image, and a valid mask comes out. (b) Model: SAM. An image encoder and a prompt encoder feed a lightweight mask decoder that outputs a valid mask. (c) Data: a loop where the model annotates data and the data trains the model, and the dataset Segment Anything 1B with 1+ billion masks on 11 million privacy respecting, licensed images](/img/papers/sam/p1-figure1.png)](/img/papers/sam/p1-figure1.png)
>
> **What it says:** "We aim to build a foundation model for segmentation by introducing three interconnected components: a **promptable segmentation task**, a **segmentation model (SAM)** that powers data annotation and enables zero-shot transfer to a range of tasks via prompt engineering, and a **data engine for collecting SA-1B**, our dataset of over 1 billion masks."
>
> **What it means:**
>
> Read the figure as three answers to three questions.
>
> - **(a) What must the model learn?** Different hints go in: dots, a box, a rough shape or the words "cat with black ears". The picture also goes in, and one mask comes out. The hint is the **prompt**.
> - **(b) What does the model look like?** A large part reads the picture (the **image encoder**). A small part reads the hint (the **prompt encoder**). A third small part joins the two and draws the mask (the **mask decoder**). It is "lightweight" because it must be fast: you click, and you see the mask at once.
> - **(c) Where do the training masks come from?** Two arrows make a circle. The model helps people to label pictures, and the labelled pictures train the model.
>
> The circle in (c) is the new idea of the paper. A first, weak SAM helps people to draw masks quickly. The new masks train a better SAM, the better SAM helps more, and the circle continues. The result is at the bottom of (c): **SA-1B**, more than 1 billion masks.

{{FIG:p1_three_parts|The three linked parts of the project. The task tells what to learn. The model learns it. The data engine uses the model to collect more masks, and the new masks train a better model.}}

> [!DEFINITION] Annotation (labelling)
> The work to add the correct answer to training data. For segmentation, a person draws the outline of each object, and the outline becomes a mask. A person that does this work is an **annotator**. Annotation is slow and costs money, so segmentation datasets were small before SAM.

## The abstract, sentence by sentence {§Abstract}

The abstract has five sentences. We read it in two halves.

> [!PAPER] · Abstract · page 1
> [![The first half of the abstract: We introduce the Segment Anything (SA) project: a new task, model, and dataset for image segmentation. Using our efficient model in a data collection loop, we built the largest segmentation dataset to date (by far), with over 1 billion masks on 11M licensed and privacy respecting images](/img/papers/sam/p1-abstract-1.png)](/img/papers/sam/p1-abstract-1.png)
>
> **What it says:** the Segment Anything (SA) project is "a new task, model, and dataset for image segmentation". The model works "in a data collection loop". The result is "the largest segmentation dataset to date (by far), with over 1 billion masks on 11M licensed and privacy respecting images".
>
> **What it means:**
>
> Most papers give one new thing, for example a better model for an old dataset. This paper gives three new things at the same time: a task, a model and a dataset. All three are new because each one needs the other two.
>
> The model is "efficient", which means fast. So a person can use it during the labelling work, in the "loop" of Figure 1(c). The result is the largest set of masks "by far": about 400 times more masks than the largest dataset before it. "Licensed" means that the team has permission to use the pictures. "Privacy respecting" means that faces and car number plates are blurred.
>
> Why does the abstract name the dataset before the results of the model? The abstract does not say. But the dataset is one of the three main results, and it is hard to copy. Other people can rebuild a model design. To make 1.1 billion masks again is much harder.

> [!DEFINITION] Dataset
> A collection of examples to train or to test a model. A segmentation dataset holds pictures and, for each picture, the masks of its objects.

> [!PAPER] · Abstract · page 1
> [![The second half of the abstract: The model is designed and trained to be promptable, so it can transfer zero-shot to new image distributions and tasks. We evaluate its capabilities on numerous tasks and find that its zero-shot performance is impressive, often competitive with or even superior to prior fully supervised results. We are releasing the Segment Anything Model (SAM) and corresponding dataset (SA-1B) of 1B masks and 11M images at segment-anything.com to foster research into foundation models for computer vision](/img/papers/sam/p1-abstract-2.png)](/img/papers/sam/p1-abstract-2.png)
>
> **What it says:** the model is "designed and trained to be promptable, so it can transfer zero-shot to new image distributions and tasks". Its zero-shot results are "often competitive with or even superior to prior fully supervised results". The team releases the model, the **Segment Anything Model (SAM)**, and the dataset, **SA-1B**.
>
> **What it means:**
>
> "Promptable" means that SAM gets a hint as an input, together with the picture. In training, it always gets a hint, and it must give the mask that matches the hint. "Transfer zero-shot" means that you use the model on new things with no more training.
>
> For SAM, the new things are new types of pictures (microscope, underwater, X-ray) and new jobs. For example, a program clicks on a grid of points and collects the outlines of all masks. Now SAM finds edges, a job that it never had in training. To find such inputs is called "prompt engineering".
>
> The result: the other models learned from training pictures of the same benchmark, and SAM did not. But SAM's score is often near their score, and sometimes higher.
>
> Look at the word "often" in "often competitive". It is an honest word, and it means "not always". SAM loses to the specialists in some tests, for example in [instance segmentation](sam-boxes-and-words.md).

Four words in this half are new. The yellow boxes explain them.

> [!DEFINITION] Prompt and promptable
> A **prompt** is an input that tells the model what to do. For a language model, the prompt is text. For SAM, the prompt tells *which object* to segment: a point on the object, a box around it or a rough mask. (Short texts work only in a special version, which was not released.) A **promptable** model takes a prompt as part of its input.

> [!DEFINITION] Zero-shot transfer
> Use a trained model on a new dataset or a new task with **no** more training. "Zero-shot" means "zero training examples of the new task". The opposite is **fine-tuning**, where you train the model more on examples of the new task.

> [!DEFINITION] Image distribution
> The type of pictures in a dataset: for example, holiday photos, microscope pictures, X-ray pictures of bags or paintings. A model that works on holiday photos can fail on X-ray pictures. A "new image distribution" is a type of picture that the model did not see in training.

> [!DEFINITION] Fully supervised
> A model that has training on labelled examples of the exact task and dataset of the test. It is the strong baseline that a zero-shot model must approach.

> [!TAKEAWAYS] Key takeaways
> - **The goal** is one model that gives a mask for any object in any picture, from a hint, with no more training.
> - **A mask** is a grid with one number for each pixel: 1 inside the object and 0 outside. Its area is the number of 1s.
> - **The hint is a prompt:** a point, a box or a rough mask. SAM gives the pixels of the thing, not its name.
> - **Three linked parts:** a task (promptable segmentation), a model (SAM) and data (SA-1B, more than 1 billion masks). The model helps to make the data, and the data trains the model.
> - **Zero-shot transfer** means new pictures and new jobs with no more training. The paper says "often competitive", not "always".

## Check yourself

<details>
<summary>A mask of 3 rows and 4 columns has the rows 0110, 1111 and 0000. What is its area, and what is <i>M</i><sub>1,1</sub>?</summary>

The area is $$2 + 4 + 0 = 6$$ pixels. $$M_{1,1} = 0$$, because the top-left square is outside the object.

</details>

<details>
<summary>Two cats lie side by side. How do semantic and instance segmentation differ here, and which one is nearer to SAM?</summary>

Semantic segmentation paints both cats with one class. Instance segmentation gives each cat its own mask. SAM is nearer to the second, but it gives no class name.

</details>

<details>
<summary>Why does the abstract talk about the dataset before the results?</summary>

Because the sets of masks that existed were too small and too narrow. The model helped to make a larger one, and the final model learned from it. A billion masks are much harder to copy than a design.

</details>

## Try it yourself

Take squared paper and draw the letter L, three squares high and two squares wide. Write 1 in each square that the letter covers and 0 in the others. Write the grid as a matrix and add the rows, as we did for the small example. You should get an area of 4.

**Next:** [One click, three masks](sam-one-click-three-masks.md) runs the real model on a photo of two cats and measures its answers.

<!--PAGE
slug: sam-one-click-three-masks
title: "One Click, Three Masks: We Run SAM"
description: "One click on a cat's ear gives three different masks, and all of them are right. We follow the photo through SAM step by step, and build IoU, the number that compares two masks."
covers: "§1 (Task)"
-->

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

{{FIG:p1_pipeline|SAM on our photo. The photo is resized to 1024 × 768 and padded to 1024 × 1024. The image encoder makes the 256 × 64 × 64 image embedding once. For each prompt, the prompt encoder and the mask decoder make three masks and three scores.}}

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

{{FIG:p1_iou|IoU is the number of pixels in both masks divided by the number of pixels in at least one mask. For the two ear masks, IoU = 424 / 473 = 0.896.}}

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

<!--PAGE
slug: sam-foundation-models
title: "Foundation Models: From Words to Masks"
description: "GPT-3 does new jobs from a text prompt, and CLIP does it for pictures. The authors of SAM want the same for masks. But masks are rare on the web, and that changes everything."
covers: "§1 (language, vision and the three questions)"
-->

A calculator does a new sum each time you press the keys. Nobody opens it to change the wiring. Large language models work in the same way: you type a new request, and the same model does a new job.

The authors of Segment Anything wanted this for pictures: one trained model, and a click or a box in place of the text. They call such a model a **foundation model**. **What does the recipe need, and why is it so much harder for masks than for words?**

## Foundation models in language {§1}

The introduction of the paper starts with language models.

> [!PAPER] · §1 Introduction · page 1
> [![The first paragraph of the introduction: Large language models pre-trained on web-scale datasets are revolutionizing NLP with strong zero-shot and few-shot generalization. These foundation models can generalize to tasks and data distributions beyond those seen during training. This capability is often implemented with prompt engineering in which hand-crafted text is used to prompt the language model to generate a valid textual response for the task at hand](/img/papers/sam/p1-intro-llm-1.png)](/img/papers/sam/p1-intro-llm-1.png)
>
> **What it says:** large language models, trained on text from the web, show "strong zero-shot and few-shot generalization". The paper calls them "foundation models". You use them with "prompt engineering": you write a text that makes the model give "a valid textual response for the task at hand".
>
> **What it means:**
>
> Models such as GPT-3 first read a very large amount of text from the internet. This is the "pre-training". After that, they do new tasks with no examples (zero-shot) or with a few examples in the prompt (few-shot). The paper calls them "foundation models": one model is the base for many tasks, as the foundation of a building carries many rooms. To use one, a person writes the prompt carefully, by hand. This is "prompt engineering".
>
> Why does a paper about pictures start with language models? Because the authors want to copy their recipe: much data, one large training, and then a prompt for each new task. The rest of the paper uses this recipe for pictures.
>
> Remember the word "valid" in "a valid textual response". A question can have many good answers. The model must give *one* good answer, not *the* one exact answer. §2 uses the same word for masks.

> [!DEFINITION] Large language model (LLM)
> A very large neural network that has training on text from the internet. GPT-3 is an example. Its job in training is to predict the next token: a word or a piece of a word. The abbreviation NLP means **natural language processing**, the field that works with text.

> [!DEFINITION] Few-shot
> Give the model a few examples of the task in the prompt, and no more training. For example: "cat → chat, dog → chien, bird → ?". Zero-shot gives no example. Few-shot gives a small number of examples.

> [!DEFINITION] Prompt engineering
> The work to find a prompt that makes a trained model do the task that you want. For language models, you change the words of the prompt. For SAM, you change the points, boxes or masks that you give it, or you build a program that makes them.

The paragraph continues in the right column:

> [!PAPER] · §1 Introduction · page 1
> [![The end of the first paragraph: When scaled and trained with abundant text corpora from the web, these models' zero and few-shot performance compares surprisingly well to (even matching in some cases) fine-tuned models. Empirical trends show this behavior improving with model scale, dataset size, and total training compute](/img/papers/sam/p1-intro-llm-2.png)](/img/papers/sam/p1-intro-llm-2.png)
>
> **What it says:** zero-shot and few-shot results of large models are near to fine-tuned models, and they become better "with model scale, dataset size, and total training compute".
>
> **What it means:**
>
> On some tasks, a large model that only reads the task comes close to a model with special training for it. On other tasks, the gap stays large. The paper also says that the results become better with three things: a larger model, more data and more computing power. "Empirical" means that people saw this in experiments. It is an observation, not a proof.
>
> Now ask: which of the three can the SAM team increase? A larger model is easy: use a larger network. More computing power is easy for Meta: use more GPUs. More data is the hard one, because no set of masks was large enough. So the one blocked control is the data. This is why half of the paper is about data.

The paper cites GPT-3 here as reference [10]. The GPT-3 abstract states the zero-shot and few-shot idea clearly:

> [!PAPER] Brown et al. (2020), GPT-3 · Abstract · page 1
> [![The GPT-3 abstract: we train GPT-3, an autoregressive language model with 175 billion parameters, and test its performance in the few-shot setting. For all tasks, GPT-3 is applied without any gradient updates or fine-tuning, with tasks and few-shot demonstrations specified purely via text interaction with the model](/img/papers/sam/p1-gpt3-abstract.png)](/img/papers/sam/p1-gpt3-abstract.png)
>
> **What it says:** GPT-3 has "175 billion parameters". It does each task "without any gradient updates or fine-tuning". The task is "specified purely via text interaction with the model".
>
> **What it means:**
>
> GPT-3 has 175 billion learned numbers. SAM ViT-H has 641 million, about 270 times fewer. "Without any gradient updates" means that these numbers do not change. A gradient update is the step of training that changes the numbers, so no update means no training. You give the task only with words.
>
> Think of a calculator that you never program again. You only type different questions. This is GPT-3 with prompts. SAM wants the same property: its weights stay fixed, and only the clicks and the boxes change.

The figure puts the two kinds of prompt side by side.

{{FIG:p1_prompt_analogy|Left: a language model gets a text prompt and gives text. Right: SAM gets a point, a box or a mask, together with a picture, and it gives a valid mask and a score. (Text works only in a special version of SAM.)}}

## Foundation models in vision {§1}

> [!PAPER] · §1 Introduction · page 1
> [![The second paragraph of the introduction: Foundation models have also been explored in computer vision, albeit to a lesser extent. Perhaps the most prominent illustration aligns paired text and images from the web. For example, CLIP and ALIGN use contrastive learning to train text and image encoders that align the two modalities. Once trained, engineered text prompts enable zero-shot generalization to novel visual concepts and data distributions. Such encoders also compose effectively with other modules to enable downstream tasks, such as image generation (e.g., DALL·E). While much progress has been made on vision and language encoders, computer vision includes a wide range of problems beyond this scope, and for many of these, abundant training data does not exist](/img/papers/sam/p1-intro-clip.png)](/img/papers/sam/p1-intro-clip.png)
>
> **What it says:** in vision, the best known foundation models are CLIP and ALIGN. They "use contrastive learning to train text and image encoders". Text prompts then give "zero-shot generalization to novel visual concepts". These encoders also work as parts of larger systems, for example image generation with DALL·E. But for many vision problems, "abundant training data does not exist".
>
> **What it means:**
>
> In vision, the best known foundation models are CLIP and ALIGN. The web has many pictures with text next to them, for example captions. These pairs are free training data, and CLIP learns which caption goes with which picture. After the training, you write "a photo of a dog", and CLIP finds the pictures of dogs with no more training. CLIP can also work as one part of a larger system, as a brick works as one part of a wall. DALL·E uses it in this way.
>
> The most important sentence is the last one: for many vision problems, "abundant training data does not exist". CLIP could use words that people had already written next to their pictures. "Two cats on a sofa" teaches which words fit the photo. But it does not say which pixels belong to which cat, and SAM needs exactly that. So the method of CLIP, "collect the data from the web", does not work for masks.

> [!DEFINITION] Contrastive learning
> A training method that puts matching pairs near each other and non-matching pairs far apart. CLIP gets pictures with their captions. It learns to give a picture and its own caption similar embeddings, and to give a picture and a wrong caption different embeddings.

> [!DEFINITION] Modality
> One kind of data: text, pictures, sound or video. "Align the two modalities" means: make the embeddings of text and of pictures comparable, so that a picture of a dog and the text "a dog" give similar vectors.

The CLIP abstract gives the method in one sentence:

> [!PAPER] Radford et al. (2021), CLIP · Abstract · page 1
> [![Part of the CLIP abstract: the simple pre-training task of predicting which caption goes with which image is an efficient and scalable way to learn state-of-the-art image representations from scratch on a dataset of 400 million (image, text) pairs collected from the internet. After pre-training, natural language is used to reference learned visual concepts, enabling zero-shot transfer of the model to downstream tasks](/img/papers/sam/p1-clip-abstract.png)](/img/papers/sam/p1-clip-abstract.png)
>
> **What it says:** CLIP learns by "predicting which caption goes with which image", on "400 million (image, text) pairs collected from the internet". After training, "natural language is used to reference learned visual concepts", and this gives "zero-shot transfer".
>
> **What it means:**
>
> CLIP learns with a matching game. It gets a large group of pictures and their captions, mixed, and it must find the correct caption for each picture. The game is cheap, and it becomes better with more data. Nobody made the 400 million labels for CLIP: the captions already existed on the web.
>
> Compare this with SAM. A CLIP label cost almost nothing. A SAM label is a mask, and even with SAM's help, a person needed 14 to 34 seconds for one mask ([the data engine](part-4-data-engine-and-sa-1b.md)). At 14 seconds for each mask, 1.1 billion masks take about 4.3 million hours of work. SAM must find a different way.

The paragraph also says that CLIP "composes" with other modules: DALL·E uses CLIP as one part of an image generator. Composition is an important idea in SAM. SAM can also be one part of a larger system: a detector finds the boxes, and SAM makes the masks.

## The goal: a foundation model for segmentation {§1}

> [!PAPER] · §1 Introduction · page 1
> [![The goal paragraph: In this work, our goal is to build a foundation model for image segmentation. That is, we seek to develop a promptable model and pre-train it on a broad dataset using a task that enables powerful generalization. With this model, we aim to solve a range of downstream segmentation problems on new data distributions using prompt engineering. The success of this plan hinges on three components: task, model, and data. To develop them, we address the following questions about image segmentation: 1. What task will enable zero-shot generalization? 2. What is the corresponding model architecture? 3. What data can power this task and model?](/img/papers/sam/p1-intro-goal.png)](/img/papers/sam/p1-intro-goal.png)
>
> **What it says:** "our goal is to build a foundation model for image segmentation". The model is "promptable". It has pre-training "on a broad dataset", and then it solves new segmentation problems "using prompt engineering". The plan has "three components: task, model, and data", and three questions.
>
> **What it means:**
>
> The goal is one model for many segmentation jobs. First, the model has one large training on many types of pictures. Then it solves new jobs, on new types of pictures, with prompts. The difficult part is the training job.
>
> For GPT-3, the job "predict the next word" teaches grammar, facts and some reasoning. Which job teaches a general skill for pictures? This is the open question.
>
> This paragraph is the recipe of the language paragraph, with some words changed. "Language model" becomes "segmentation model", and "text prompt" becomes "segmentation prompt". The three questions are also the plan of the paper. §2 answers question 1, §3 answers question 2, and §4 and §5 answer question 3.

The term "foundation model" comes from a 2021 report from Stanford. The SAM paper cites it as [8] and uses its definition in §8:

> [!PAPER] Bommasani et al. (2021), On the Opportunities and Risks of Foundation Models · §1 · page 3
> [![The definition from the foundation models report: A foundation model is any model that is trained on broad data (generally using self-supervision at scale) that can be adapted (e.g., fine-tuned) to a wide range of downstream tasks](/img/papers/sam/p1-foundation-def.png)](/img/papers/sam/p1-foundation-def.png)
>
> **What it says:** a foundation model is "trained on broad data (generally using self-supervision at scale)" and it "can be adapted (e.g., fine-tuned) to a wide range of downstream tasks".
>
> **What it means:**
>
> A foundation model learns from broad data: many types of data, not one small type. Usually, the data gives its own labels. For text, the next word is the label, and nobody writes it by hand. This is "self-supervision". After the training, you can change the model a little for many later jobs.
>
> SAM fits most of this definition. Its data is broad, and it adapts to many jobs with prompts. One point differs. SAM's image encoder starts with self-supervision: it learned to fill in hidden parts of pictures. But most of SAM's skill comes from masks, and masks are labels. The paper says this itself in [§8](sam-when-to-use-sam.md).

> [!DEFINITION] Foundation model
> One large model, trained once on broad data, that you can use for many different tasks. You adapt it with a prompt or with a small amount of more training. You do not train a new model for each task.

> [!DEFINITION] Downstream task
> A task that you do with a model after its main training. For SAM, downstream tasks include edge detection, object proposals and instance segmentation. "Downstream" means "later in the process".

The three questions are:

1. **What task will enable zero-shot generalization?** The task must teach a skill that is useful for many other tasks. For language, the task is "predict the next word". For SAM, the task is "give a valid mask for any prompt" (§2, [the task](part-2-the-task.md)).
2. **What is the corresponding model architecture?** The model must accept many types of prompt. It must be fast enough for a person to use it, and it must deal with ambiguity (§3, [the model](part-3-the-model.md)).
3. **What data can power this task and model?** The data must be very large and very diverse. No such data existed, so the team made it (§4 and §5, [the data engine](part-4-data-engine-and-sa-1b.md)).

## The papers behind this page

| Short name | Paper | Year | What it is, in one line | Role in the SAM paper |
|---|---|---|---|---|
| GPT-3 [10] | Brown et al., [*Language Models are Few-Shot Learners*](https://arxiv.org/abs/2005.14165) | 2020 | a language model with 175 billion parameters | the zero-shot and few-shot idea |
| Foundation models [8] | Bommasani et al., [*On the Opportunities and Risks of Foundation Models*](https://arxiv.org/abs/2108.07258) | 2021 | the Stanford report that named foundation models | the definition that SAM uses |
| Scaling laws [56] | Kaplan et al., [*Scaling Laws for Neural Language Models*](https://arxiv.org/abs/2001.08361) | 2020 | loss falls as a power law of model size, data and compute | "model scale, dataset size, and total training compute" |
| CLIP [82] | Radford et al., [*Learning Transferable Visual Models From Natural Language Supervision*](https://arxiv.org/abs/2103.00020) | 2021 | an image and a text encoder trained on 400 million pairs | a vision foundation model; SAM's text encoder |
| ALIGN [55] | Jia et al., [*Scaling Up Visual and Vision-Language Representation Learning With Noisy Text Supervision*](https://arxiv.org/abs/2102.05918) | 2021 | a CLIP-like model trained on 1.8 billion noisy pairs | a vision foundation model |
| DALL·E [83] | Ramesh et al., [*Zero-Shot Text-to-Image Generation*](https://arxiv.org/abs/2102.12092) | 2021 | an image generator from text | the example of composition |

> [!TAKEAWAYS] Key takeaways
> - **The recipe** is broad data, one large training, and then a prompt for each new job. GPT-3 showed it for text and CLIP for pictures with captions.
> - **A prompt does not change the weights.** It only changes the input.
> - **The blocked control is data.** CLIP found 400 million picture-caption pairs on the web. Masks are rare on the web.
> - **SAM learns mostly from labels.** Only the start of its image encoder is self-supervised. Then it learns from masks, and masks are labels.

## Check yourself

<details>
<summary>What do zero-shot, few-shot and fine-tuning have different?</summary>

Zero-shot gives no example. Few-shot puts a few examples in the prompt. Both leave the weights alone. Fine-tuning trains the model more and changes the weights.

</details>

<details>
<summary>Why could CLIP use 400 million labels, when a mask dataset had fewer than 3 million?</summary>

A caption is already on the web next to its picture, so nobody has to write it again. A mask needs a person who draws an outline, even with help 14 to 34 seconds each.

</details>

## Try it yourself

Compute how long one person would need for 1.1 billion masks at 14 seconds each, with 2,000 hours of work in a year. ($$1.1 \times 10^9 \times 14 / 3600 \approx 4.3$$ million hours, so more than 2,000 years.) What is the largest dataset that a team of 100 people could draw in one year?

**Next:** [Slow once, fast for each click](sam-slow-once-fast-per-click.md) shows the trick that makes the model fast enough.

<!--PAGE
slug: sam-slow-once-fast-per-click
title: "Slow Once, Fast for Each Click"
description: "SAM needs three seconds to read a photo and 17.5 milliseconds to answer a click. We measure both, count the weights and work out what one click really costs."
covers: "§1 (Model)"
-->

You open a photo in a labelling tool and click. The mask appears at once. You click again, and again it is there. But the model behind the tool has 641 million weights, and one full run takes three seconds on our laptop.

How can a model with a slow body answer so fast? This page opens the design that the introduction describes, measures its two halves with a clock, and turns the answer into one small equation.

## The three answers depend on each other {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The paragraph at the top of page 2: These questions are entangled and require a comprehensive solution. We start by defining a promptable segmentation task that is general enough to provide a powerful pre-training objective and to enable a wide range of downstream applications. This task requires a model that supports flexible prompting and can output segmentation masks in real-time when prompted to allow for interactive use. To train our model, we need a diverse, large-scale source of data. Unfortunately, there is no web-scale data source for segmentation; to address this, we build a data engine, i.e., we iterate between using our efficient model to assist in data collection and using the newly collected data to improve the model](/img/papers/sam/p1-intro-entangled.png)](/img/papers/sam/p1-intro-entangled.png)
>
> **What it says:** "These questions are entangled". The task needs a model that can "output segmentation masks in real-time". The model needs a lot of data, but "there is no web-scale data source for segmentation". So the team builds "a data engine": the model helps to collect data, and the new data makes the model better.
>
> **What it means:**
>
> "Entangled" means that the questions are tied together, as strings in a knot. You cannot pull one string without moving the others. Follow the knot from one end to the other:
>
> 1. The **task** says: any hint must give a valid mask.
> 2. To learn this task, the **model** needs very many masks.
> 3. These masks do not exist, so people must make them, with the model as a tool.
> 4. People can use the model as a tool only if it is fast. So the **model must be fast**.
>
> So the speed is not mainly for the final users. It is a requirement of the data plan: the team's own annotators need it.

> [!DEFINITION] Real-time and interactive
> **Real-time** means that the answer comes so fast that a person does not wait for it. For a click, this is about 50 milliseconds or less. **Interactive** means that a person and the model work together in a loop. The person clicks, and the model shows a mask. Then the person clicks again to correct the mask.

## The model {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Model paragraph: the promptable segmentation task and the goal of real-world use impose constraints on the model architecture. The model must support flexible prompts, needs to compute masks in amortized real-time to allow interactive use, and must be ambiguity-aware. A simple design satisfies all three constraints: a powerful image encoder computes an image embedding, a prompt encoder embeds prompts, and then the two information sources are combined in a lightweight mask decoder that predicts segmentation masks. By separating SAM into an image encoder and a fast prompt encoder and mask decoder, the same image embedding can be reused with different prompts. Given an image embedding, the prompt encoder and mask decoder predict a mask from a prompt in about 50ms in a web browser. To make SAM ambiguity-aware, it predicts multiple masks for a single prompt](/img/papers/sam/p1-intro-model.png)](/img/papers/sam/p1-intro-model.png)
>
> **What it says:** the model has three constraints. It must "support flexible prompts", compute masks "in amortized real-time", and be "ambiguity-aware". The design has three blocks: an "image encoder", a "prompt encoder" and a "lightweight mask decoder". The image embedding is computed once and "reused" for different prompts. The prompt encoder and the mask decoder take "∼50ms in a web browser". For ambiguity, SAM can "predict multiple masks for a single prompt".
>
> **What it means:**
>
> The task gives three rules for the design, and each rule gives one part of the model. The model must accept many types of hint, so it has a **prompt encoder** that changes a click or a box into numbers. The model must be fast, so the work is in two pieces.
>
> A large **image encoder** reads the picture once and writes a summary of it as numbers. A small **mask decoder** then uses this summary to answer each click. The same summary serves every click on that picture. A hint can have more than one meaning, so the decoder gives three masks, for example an ear, a larger ear and the whole cat.
>
> Read "Given an image embedding" carefully. The 50 ms (one twentieth of a second) is the time of the small parts only. The image encoder must run first, and it is much slower. We measure both times on this page.

## Where the weights are

We counted the weights of the three released models:

```text
model                  image encoder  prompt encoder  mask decoder           total
facebook/sam-vit-base      89,670,912           6,476     4,058,340      93,735,728
facebook/sam-vit-large    308,278,272           6,476     4,058,340     312,343,088
facebook/sam-vit-huge     637,026,048           6,476     4,058,340     641,090,864
```

{{FIG:p1_params|The image encoder holds 95.7% (ViT-B) to 99.4% (ViT-H) of all weights. The mask decoder has 4.06 million weights and the prompt encoder has only 6,476. The three models differ only in the image encoder.}}

> [!DEFINITION] Parameter (weight)
> One learned number in a model. SAM with ViT-H has about 641 million parameters. Training sets their values, and after training they do not change.

The three models have the same prompt encoder and the same mask decoder. Only the image encoder changes: ViT-B (Base), ViT-L (Large) or ViT-H (Huge).

The paper's Figure 13 gives the sizes 91M, 308M and 636M. Our counts of the released image encoders are 89.7M, 308.3M and 637.0M. The small differences can come from which layers each count includes. In all three models, almost all the weights are in the image encoder. This split is the reason for the words "amortized real-time".

## What one click costs

The word **amortized** needs an explanation. The image encoder is slow, but it runs only one time for each picture. The decoder is fast, and it runs one time for each prompt. When a person clicks many times on the same picture, the cost of the encoder is shared among all the clicks.

> [!DEFINITION] Amortized cost
> A large cost that you pay one time and then share among many uses. If a tool costs 100 and you use it 100 times, its amortized cost is 1 for each use. For SAM, the encoder time is shared among all the prompts on the same picture.

We measured the two times on our computer:

```text
facebook/sam-vit-base: image encoder   756.2 ms (GPU)    1444.3 ms (CPU)   prompt encoder + mask decoder   5.7 ms (GPU)   17.6 ms (CPU)
facebook/sam-vit-huge: image encoder  3069.4 ms (GPU)    6809.4 ms (CPU)   prompt encoder + mask decoder   5.8 ms (GPU)   17.5 ms (CPU)
```

For ViT-H, the image encoder takes 3,069 ms on the laptop GPU. The prompt encoder and the mask decoder take 17.5 ms on the CPU. The paper's number is "∼50 ms in a web browser", also on a CPU. The computers and the programs differ, so we cannot compare the two exactly. Both are far below the time of the encoder.

Now click ten times on a new picture. The first answer comes after $$3069 + 17.5 \approx 3087$$ ms. Each of the next nine needs only 17.5 ms. All ten together take $$3069 + 10 \times 17.5 = 3244$$ ms, or 324 ms for each click *on average*. The tenth click itself still needs only 17.5 ms.

With $$k$$ prompts on one picture, the average time for each prompt is the total time divided by $$k$$. (We add our GPU time of the encoder and our CPU time of the small parts.)

$$
T_{\text{prompt}}(k) = \frac{T_{\text{enc}} + k \, T_{\text{dec}}}{k} = \frac{T_{\text{enc}}}{k} + T_{\text{dec}}
$$

where:

- $$T_{\text{enc}}$$ is the time of the image encoder, which runs once (3,069 ms);
- $$T_{\text{dec}}$$ is the time of the prompt encoder and the mask decoder, which run once for each prompt (17.5 ms);
- $$k$$ is the number of prompts on the same picture.

Read the right side. The first part, $$T_{\text{enc}} / k$$, is the share of the encoder for one prompt. It becomes smaller when $$k$$ becomes larger. The second part, $$T_{\text{dec}}$$, does not change. So the time for each prompt comes near to 17.5 ms after many clicks, but it never goes below 17.5 ms.

With our numbers:

$$
\begin{aligned}
T_{\text{prompt}}(1) &= 3069 + 17.5 \approx 3087 \text{ ms} \\
T_{\text{prompt}}(10) &= 306.9 + 17.5 \approx 324 \text{ ms} \\
T_{\text{prompt}}(100) &= 30.7 + 17.5 \approx 48 \text{ ms}
\end{aligned}
$$

{{FIG:p1_amortized|Time for each prompt when one image embedding is reused for 1, 10 and 100 prompts on our computer: about 3,087, 324 and 48 milliseconds. The encoder time is shared; the decoder time stays at 17.5 ms.}}

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_once"></div><figcaption>The blue block is the one slow pass of the encoder, 3,069 ms. Cut it among 1, 10 or 100 clicks and it spreads out flat. The thin orange layer is the decoder, 17.5 ms, and no click can avoid it.</figcaption></figure>

This is the meaning of "amortized real-time". The first click on a new picture is slow. All the next clicks are fast. In the annotation tool of the paper, the server computes the image embedding before the annotator starts. The annotator then sees only the decoder time. This is possible because 99.4% of the weights are in the encoder, and the 4.1-million-weight decoder is very small.

> [!NOTE] What "real-time" does not mean here
> The full SAM with ViT-H is not real-time for a new picture. The encoder takes seconds on a laptop. The authors of MobileSAM measured 452 ms for it on one GPU ([arXiv:2306.14289](https://arxiv.org/abs/2306.14289), Table 3). The paper states this limit in §8. Only the prompt step is real-time.

> [!TAKEAWAYS] Key takeaways
> - **Three blocks:** a large image encoder, a small prompt encoder and a light mask decoder. Each one answers a rule that the task makes.
> - **The weights sit in one place.** The image encoder of SAM ViT-H holds 637.0 million of 641.1 million, which is 99.4%.
> - **The encoder runs once for each picture** (3,069 ms on our laptop GPU). The decoder runs once for each prompt (17.5 ms on the CPU).
> - **Amortized cost:** $$T_{\text{enc}} / k + T_{\text{dec}}$$. It falls from about 3,087 ms for one click to about 48 ms for each of 100 clicks.
> - **Task, model and data form one knot.** People need a fast model to make the masks, and the model needs those masks to learn.
> - **Only the prompt step is real-time.** A new picture still has to wait for the encoder.

## Check yourself

<details>
<summary>Why must SAM be fast, apart from the comfort of the users?</summary>

Because the people who label the data use SAM as their tool. A slow model would make the billion masks impossible.

</details>

<details>
<summary>Why does the time for each click never go below 17.5 ms?</summary>

The decoder must run for every click. Only the encoder time is shared, so only that part can go to zero.

</details>

<details>
<summary>With our ViT-H numbers, how many clicks on one picture bring the time for each click to about 100 ms?</summary>

We need $$3069 / k + 17.5 = 100$$, so $$k = 3069 / 82.5 \approx 37$$ clicks.

</details>

<details>
<summary>ViT-B, ViT-L and ViT-H give very different model sizes. What is the same in all three?</summary>

The prompt encoder (6,476 weights) and the mask decoder (4,058,340 weights). Only the image encoder changes.

</details>

## Try it yourself

Use the ViT-B times from the table: 756.2 ms for the encoder on the GPU and 17.6 ms for the decoder on the CPU. Work out the time for each click with 1, 10 and 100 clicks. (You should get about 774, 93 and 25 ms.) Where does the small model help most?

**Next:** [The data that did not exist](sam-data-that-did-not-exist.md) follows the introduction to the third part, a billion masks.

<!--PAGE
slug: sam-data-that-did-not-exist
title: "The Data That Did Not Exist"
description: "A billion masks cannot be drawn by hand. The introduction tells how SAM helped to make its own training data, how large the result is, and how the team tested it."
covers: "§1 (Data engine to Release), Figure 2"
-->

Ask a person to outline every leaf, window and button in one photo. After an hour they are still at it. Now ask for eleven million photos.

SAM needs masks in such numbers, and the largest collection before it had 2.7 million. **Where do a billion masks come from, and how do you check what nobody drew?** The rest of the introduction gives a first answer. Later pages of the series open each piece.

## The data engine {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Data engine paragraph: To achieve strong generalization to new data distributions, we found it necessary to train SAM on a large and diverse set of masks, beyond any segmentation dataset that already exists. While a typical approach for foundation models is to obtain data online, masks are not naturally abundant and thus we need an alternative strategy. Our solution is to build a data engine, i.e., we co-develop our model with model-in-the-loop dataset annotation. Our data engine has three stages: assisted-manual, semi-automatic, and fully automatic. In the first stage, SAM assists annotators in annotating masks, similar to a classic interactive segmentation setup. In the second stage, SAM can automatically generate masks for a subset of objects by prompting it with likely object locations and annotators focus on annotating the remaining objects,](/img/papers/sam/p1-intro-data-1.png)](/img/papers/sam/p1-intro-data-1.png)
>
> **What it says:** SAM needs "a large and diverse set of masks, beyond any segmentation dataset that already exists". Foundation models usually get their data online, but "masks are not naturally abundant". The solution is "model-in-the-loop dataset annotation" in "three stages: assisted-manual, semi-automatic, and fully automatic".
>
> **What it means:**
>
> The team learned from experiments that SAM needs very many masks. [One of them](sam-what-matters-most.md) changes only the amount of data. With 0.1 million pictures, SAM is clearly worse. With 1 million pictures, it is almost as good as with all 11 million. So "large" means millions of pictures, not thousands.
>
> GPT-3 and CLIP got their data online, but masks are rare on the web. So the team made the masks, and the model and the data grew together.
>
> How can SAM help to make the masks that it needs for its own training?
>
> It did not start from zero. A first SAM learned from public datasets. People used it to draw new masks (assisted-manual), and the team trained it again on those masks. Then it did the easy objects, and people did the others (semi-automatic).
>
> Last, a special SAM made all the masks alone (fully automatic). Those masks trained the SAM that the paper tests.

> [!PAPER] · §1 Introduction · page 2
> [![The end of the Data engine paragraph: helping increase mask diversity. In the final stage, we prompt SAM with a regular grid of foreground points, yielding on average about 100 high-quality masks per image](/img/papers/sam/p1-intro-data-2.png)](/img/papers/sam/p1-intro-data-2.png)
>
> **What it says:** in the last stage, SAM gets "a regular grid of foreground points", and it gives "on average ∼100 high-quality masks per image".
>
> **What it means:**
>
> A "regular grid" is a set of points at equal distances over the full picture, as the holes in a net. Imagine a person who clicks once on each point of a 32 × 32 net over the photo. That is 1,024 clicks. Each click gives three masks, so there are up to 3,072 masks. Clicks on 20 zoomed pieces of the photo raise this to 9,216.
>
> Many are bad, and many are copies of each other. A filter keeps the good ones, and about 100 stay.
>
> No person does these clicks: a program does them. This is how one model can label 11 million pictures.

The three stages, in short ([the data engine](part-4-data-engine-and-sa-1b.md) gives the details):

1. **Assisted-manual.** A person clicks, SAM proposes a mask, and the person corrects it. 4.3 million masks on 120,000 pictures.
2. **Semi-automatic.** SAM first adds the masks that it is sure of. The person then labels the objects that SAM missed. 5.9 million more masks on 180,000 pictures.
3. **Fully automatic.** SAM gets a grid of 32 × 32 points on each picture and makes all the masks. 1.1 billion masks on 11 million pictures.

> [!DEFINITION] Model-in-the-loop
> A way to make data where a model helps the people who label the data. The model proposes an answer, and a person accepts or corrects it. The corrected data then trains a better model.

## The dataset {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Dataset paragraph: Our final dataset, SA-1B, includes more than 1B masks from 11M licensed and privacy-preserving images. SA-1B, collected fully automatically using the final stage of our data engine, has 400 times more masks than any existing segmentation dataset, and as we verify extensively, the masks are of high quality and diversity. Beyond its use in training SAM to be robust and general, we hope SA-1B becomes a valuable resource for research aiming to build new foundation models](/img/papers/sam/p1-intro-dataset.png)](/img/papers/sam/p1-intro-dataset.png)
>
> **What it says:** SA-1B has "more than 1B masks from 11M licensed and privacy-preserving images". It was "collected fully automatically", and it has "400× more masks than any existing segmentation dataset".
>
> **What it means:**
>
> No person drew the released masks. SAM drew all 1.1 billion of them, about 100 on each picture. The largest dataset before SA-1B had about 2.7 million masks, so SA-1B has about 400 times more.
>
> But SAM made its own training data. If SAM makes a type of error, the dataset contains the same error. So the team checked the masks. People corrected the masks on 500 pictures, and the team compared each SAM mask with its corrected mask. For 94% of the pairs, the overlap was more than 90% ([the dataset](sam-sa-1b-the-dataset.md) explains this check).
>
> This tests the masks that exist. An object that SAM missed has no mask, so the test cannot see it.

The paper's Figure 6 gives the size of the other datasets. We put them on one scale:

{{FIG:p1_data_scale|Masks in each dataset, on a log scale. SA-1B has 1,129 million masks on 11 million pictures, about 103 masks for each picture. Open Images, the largest earlier dataset, has 2.7 million masks on 1 million pictures.}}

The ratios are simple divisions:

$$
\frac{1129 \text{M masks}}{2.7 \text{M masks}} \approx 418, \qquad \frac{11 \text{M images}}{1 \text{M images}} = 11, \qquad \frac{1129 \text{M}}{11 \text{M}} \approx 103 \text{ masks per image}
$$

The paper rounds the first ratio down to "400×". It also says that SA-1B has "36× more masks per image" than Open Images. With the rounded numbers of the figure we get $$103 / 2.7 \approx 38$$. The small difference comes from the rounding of the dataset sizes.

> [!DEFINITION] Log scale
> An axis where each step multiplies the value by the same number, for example by 10: 1, 10, 100, 1,000. A log scale lets you show 0.7 million and 1,129 million on the same chart. On a normal axis, the small bars would be too short to see.

Page 3 of the paper shows sample pictures of SA-1B with all their masks:

> [!PAPER] · Figure 2 · page 3
> [![Figure 2 of the paper: a full page of photos with coloured masks over them, in rows grouped by the number of masks per image, from fewer than 50 masks to more than 500 masks. The caption says that SA-1B contains 11M diverse, high-resolution, licensed, and privacy protecting images and 1.1B high-quality segmentation masks, annotated fully automatically by SAM](/img/papers/sam/p1-figure2.png)](/img/papers/sam/p1-figure2.png)
>
> **What it says:** SA-1B has "11M diverse, high-resolution, licensed, and privacy protecting images and **1.1B high-quality segmentation masks**". The masks "were **annotated fully automatically by SAM**". The rows group the pictures by the number of masks, from fewer than 50 to more than 500. On average there are "∼100 masks per image".
>
> **What it means:**
>
> Each coloured shape is one mask, and SAM made all of them. The pictures are in rows by the number of masks, from fewer than 50 to more than 500. The original pictures are large: 3,300 × 4,950 pixels on average, about 50 times more pixels than our cat photo.
>
> Look at the bottom rows, with more than 500 masks. The masks cover small things: windows, leaves, stones and pieces of food. A person does not label 500 objects in one picture, because it takes hours. Also look closely: a mask of a window can be inside a mask of a house. One pixel can be in many masks. This is different from semantic segmentation, where each pixel has only one class.

The names in the figure stand for these datasets:

| Short name | Paper | Year | What it is, in one line | Role in the SAM paper |
|---|---|---|---|---|
| COCO [66] | Lin et al., [*Microsoft COCO: Common Objects in Context*](https://arxiv.org/abs/1405.0312) | 2014 | 123,000 pictures with masks of 80 object types | a dataset that SA-1B is compared to |
| LVIS [44] | Gupta et al., [*LVIS: A Dataset for Large Vocabulary Instance Segmentation*](https://arxiv.org/abs/1908.03195) | 2019 | high-quality masks for more than 1,000 object types | a dataset that SA-1B is compared to |
| Open Images [60] | Kuznetsova et al., [*The Open Images Dataset V4*](https://arxiv.org/abs/1811.00982) | 2020 | 9 million pictures; 2.7 million masks in the version that SAM compares to | the largest earlier set of masks |
| ADE20K [117] | Zhou et al., [*Semantic Understanding of Scenes through the ADE20K Dataset*](https://arxiv.org/abs/1608.05442) | 2019 | 28,000 scene pictures with many masks each | the dataset with the most masks per picture before SA-1B |

## Responsible AI {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Responsible AI paragraph: We study and report on potential fairness concerns and biases when using SA-1B and SAM. Images in SA-1B span a geographically and economically diverse set of countries and we found that SAM performs similarly across different groups of people. Together, we hope this will make our work more equitable for real-world use cases. We provide model and dataset cards in the appendix](/img/papers/sam/p1-intro-rai.png)](/img/papers/sam/p1-intro-rai.png)
>
> **What it says:** the team studies "potential fairness concerns and biases". The pictures come from "a geographically and economically diverse set of countries". SAM "performs similarly across different groups of people".
>
> **What it means:**
>
> The team asks two questions. Does the data come mostly from some places? Does the model work less well for some people? The pictures come from many countries, rich and poor. The team also tested masks of people in groups by perceived gender, age and skin tone. "Model and dataset cards" are short standard documents that tell what a model or a dataset is for, and what its limits are.
>
> The paper says "similarly", not "identically", and this is a careful word. In Appendix C, the team finds one bias. With one click, SAM segments the clothing of people who look masculine better than the clothing of people who look feminine. With three clicks, the difference is much smaller. The [fairness page](sam-fairness.md) shows the numbers.

> [!DEFINITION] Bias (in data)
> A dataset has a bias when some groups or some situations occur much more than in the real world. A model that has training on biased data can work less well for the groups that occur less.

## The experiments {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Experiments paragraph: We extensively evaluate SAM. First, using a diverse new suite of 23 segmentation datasets, we find that SAM produces high-quality masks from a single foreground point, often only slightly below that of the manually annotated ground truth. Second, we find consistently strong quantitative and qualitative results on a variety of downstream tasks under a zero-shot transfer protocol using prompt engineering, including edge detection, object proposal generation, instance segmentation, and a preliminary exploration of text-to-mask prediction. These results suggest that SAM can be used out-of-the-box with prompt engineering to solve a variety of tasks involving object and image distributions beyond SAM's training data. Nevertheless, room for improvement remains, as we discuss in section 8](/img/papers/sam/p1-intro-exp.png)](/img/papers/sam/p1-intro-exp.png)
>
> **What it says:** the team tests SAM on "23 segmentation datasets". From "a single foreground point", SAM's masks are "often only slightly below" the masks that people drew. SAM also does "edge detection, object proposal generation, instance segmentation, and a preliminary exploration of text-to-mask prediction", all zero-shot.
>
> **What it means:**
>
> The team tests SAM on 23 datasets with very different pictures: underwater, cells, X-ray pictures, paintings and more. On seven of them, people also gave marks from 1 to 10 for masks from one click.
>
> On some sets, SAM was close to the masks that people drew (8.3 against 8.5 on VISOR). On others it was not (7.1 against 9.3 on iShape). Then SAM does three jobs that it never had training for: edge detection, object proposals and instance segmentation (the table below explains each one). It also gets a first, incomplete test with text prompts, and these results are weaker.
>
> The trick in each experiment is the prompt. For each job, the team writes a small program that makes the right hints, and the model stays the same. Only the test with text needed a special version of SAM. This is the real test of the claim "foundation model".

> [!DEFINITION] Ground truth
> The correct answer for a test example, usually made by people. For segmentation, the ground truth is the mask that an annotator drew. A model's mask is compared to it, for example with IoU.

{{FIG:p1_zero_shot|Zero-shot transfer. SAM learned its masks only from SA-1B. It is then used with no more training on new types of pictures: underwater, microscope cells, X-ray pictures of bags, paintings, drone views and first-person kitchen video.}}

The five experiments go from low-level to high-level vision ([the experiments](part-5-zero-shot-experiments.md)):

| Experiment | Prompt | What SAM must give |
|---|---|---|
| Single point to mask | one point in the object | the object's mask |
| Edge detection | a 16 × 16 grid of points | the edges between all objects |
| Object proposals | a 64 × 64 grid of points | masks of all possible objects, with no names (at most 1,000 count) |
| Instance segmentation | the boxes of a detector | one mask for each object that the detector found and named |
| Text to mask | a short text such as "a wheel" | the mask of the object in the text |

## The release {§1}

> [!PAPER] · §1 Introduction · page 2
> [![The Release paragraph: We are releasing the SA-1B dataset for research purposes and making SAM available under a permissive open license (Apache 2.0) at segment-anything.com. We also showcase SAM's capabilities with an online demo](/img/papers/sam/p1-intro-release.png)](/img/papers/sam/p1-intro-release.png)
>
> **What it says:** SA-1B is released "for research purposes". SAM is released "under a permissive open license (Apache 2.0)". There is "an online demo".
>
> **What it means:**
>
> The trained model is open, so anybody can run it and check the claims. The data is for research. Every measurement in this series uses the released weights.

> [!TAKEAWAYS] Key takeaways
> - **The web has few masks,** so the team built a data engine. SAM helps to make the data, and the data makes SAM better.
> - **Three stages:** SAM helps a person (4.3 million masks), a person fills the gaps (5.9 million), and SAM works alone (1.1 billion).
> - **SA-1B** has 1,129 million masks on 11 million pictures, about 103 for each picture, and about 400 times more masks than Open Images.
> - **SAM drew every released mask.** People checked a sample: 94% of the mask pairs have an IoU above 90%.
> - **Five kinds of test:** one point, edges, proposals and instances use the same model with different prompts. The test with text used a special version.

## Check yourself

<details>
<summary>In the last stage, a 32 × 32 grid of points is used. How many masks can it give before the filters?</summary>

There are $$32 \times 32 = 1{,}024$$ points with three masks each, so up to 3,072 for the full picture. With the 20 zoomed pieces, it is 9,216. About 100 stay.

</details>

<details>
<summary>SAM made its own training data. What is the danger, and how did the team look for it?</summary>

An error that SAM makes again and again would also be in the data. So people corrected the masks of 500 pictures, and the team compared each pair.

</details>

<details>
<summary>Why does our chart use a log scale to compare datasets?</summary>

The smallest set has 0.7 million masks and the largest 1,129 million. On a normal axis, the small bars would disappear.

</details>

## Try it yourself

Look at the photo nearest to you and count the things that you could outline in one minute of looking. Compare with the 103 masks of an average SA-1B picture. Which things did you skip, and would SAM skip them too?

**Next:** [The task](part-2-the-task.md) asks what a prompt can be and when a mask is valid.

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)


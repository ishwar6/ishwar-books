---
title: "The Road to SAM: From One Label to One Mask per Object"
label: Background
description: "Before SAM, most models could cut out only the objects on their list. How FCN, YOLO and Mask R-CNN got from one label for a picture to one mask for each object, with the equation of each step."
date: 2026-10-15
tags: [sam, yolo, segmentation, object-detection, history]
---

Two cats sleep on a sofa. You want the exact outline of the left cat, and nothing else. You want its **mask**: a grid with a 1 for each dot (pixel) of the cat and a 0 everywhere else. In 2012, a good network could only tell you "cat". In 2017, another one could give you a mask for each cat. But it could not give you the left cat's ear, because "ear" was not on its list.

Why not? That question leads to Segment Anything, a model that cuts out the thing that you point at. This page walks the first half of the road to it. **How did computers learn to cut out objects, and which limit stayed in every step?**

There are two roads. On the first road, computers learned to find objects and to cut them out of pictures. On the second road, large models learned to do a new task when you only *ask* for it. SAM is the place where the two roads meet.

{{FIG:road_timeline|Two roads. FCN (2015), YOLO (2016) and Mask R-CNN (2017) find and cut out objects, but only the objects of a fixed list. GPT-3 (2020) and CLIP (2021) do new tasks from a prompt. SAM (2023) brings the prompt to segmentation.}}

## The first road: find the object, then cut it out

## Before 2015: rules made by hand

The first programs used rules that people wrote: "an edge is where the colour changes quickly", "a region is a group of pixels with similar colour". In 2004, **GrabCut** added a person to the loop. You drew a box around the object, and the program separated the object from the background by colour.

Look at what GrabCut asked of you: a box. This is the same hint that SAM accepts today. Later tools of this kind used neural networks, and people could click on things with no name too. SAM makes that idea work for many pictures and many jobs. But GrabCut knew only colours. A brown cat on a brown sofa was a problem, because the program did not know what a cat is.

## 2015, FCN: a class for every pixel

In 2012, deep networks became very good at **classification**: one label for one picture, "cat". But a label does not tell you *where* the cat is. The **fully convolutional network** (FCN) changed the end of a classification network. In place of one answer for the whole picture, it gives one answer for each pixel. This is **semantic segmentation**.

FCN had two limits, and the rest of the road is an answer to them:

1. **A fixed list.** FCN learned 21 classes (20 object types and "background"). A pixel of a dog's collar gets the class "dog" or "background", because "collar" is not on the list.
2. **No separate objects.** All pixels of two cats get the same label, "cat". FCN does not say which pixel belongs to which cat.

**The equation of FCN.** How does a network learn to give a class to each pixel? It gets a score for each class at each pixel, and it changes the scores into probabilities. Then it gets a penalty for each pixel where the probability of the correct class is low. The total penalty is the **loss**, and training makes it small:

$$
L = -\frac{1}{N} \sum_{\text{pixels } n=1}^{N} \log p_n(y_n)
$$

Read it from the inside out. $$y_n$$ is the correct class of pixel $$n$$, for example "cat". $$p_n(y_n)$$ is the probability that the network gives to that correct class, a number from 0 to 1. The $$\log$$ of a number near 1 is near 0, and the $$\log$$ of a small number is a large negative number. The minus sign makes the penalty positive, and $$\frac{1}{N} \sum$$ takes the average over all $$N$$ pixels.

Two pixels show how it works ($$\log$$ is the natural logarithm). If the network gives "cat" a probability of 0.8 on a cat pixel, the penalty is $$-\log 0.8 = 0.22$$. If it gives only 0.1, the penalty is $$-\log 0.1 = 2.30$$, ten times larger. The loss of the two is their average, $$(0.22 + 2.30) / 2 = 1.26$$. Most of it comes from the pixel where the network is most wrong. This loss is **cross-entropy**, and most segmentation models after FCN use it, or a form of it.

## 2016, YOLO: find the objects, fast

**YOLO** ("You Only Look Once") solved a different problem: **detection**. Detection means a box around each object, and a name for each box.

Before YOLO, a detector looked at a picture many times. It first proposed thousands of possible regions, and then it classified each region. This was slow. YOLO looks at the picture once. It puts a grid of 7 × 7 cells over the picture. Each cell predicts some boxes, a score for each box and a class.

One pass of one network gives all the boxes. The first YOLO ran at 45 pictures each second, and a small version ran at 155. That is fast enough for live video.

Today, YOLO is a family of models. The versions from the company Ultralytics, for example YOLO11, usually learn the 80 object types of the COCO dataset. A "-seg" version also gives a mask for each box. But the main limit stays: the list is fixed when you train the model. (A few newer versions accept names as text.)

> [!DEFINITION] COCO
> A dataset from 2014 with about 118,000 training pictures of everyday scenes. People drew the masks of objects of 80 types: person, car, cat, cup, and others. Most detection and segmentation models of this time learn and test on COCO.

**The equation of YOLO.** The whole answer of YOLO is one block of numbers. The first YOLO used a grid of $$S \times S = 7 \times 7$$ cells. Each cell predicts $$B = 2$$ boxes with 5 numbers each, and one probability for each of the $$C = 20$$ classes:

$$
S \times S \times (B \cdot 5 + C) = 7 \times 7 \times (2 \cdot 5 + 20) = 7 \times 7 \times 30 = 1{,}470 \text{ numbers}
$$

The 5 numbers of a box are its centre $$(x, y)$$, its width $$w$$, its height $$h$$ and a **confidence**. The confidence answers two questions at the same time: is there an object in this box, and how well does the box fit it?

$$
\text{confidence} = \Pr(\text{object}) \times \text{IoU}(\text{predicted box}, \text{true box})
$$

IoU is the overlap of two areas divided by the total area they cover. So a box with no object gets 0. A box on an object, but in the wrong place, gets a low IoU and a low confidence.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_yolo"></div><figcaption>The whole output of the first YOLO as a block of numbers. Pull out one cell and open it: two boxes of 5 numbers, and 20 class numbers. The list of 20 is fixed, and that is the limit that SAM removes.</figcaption></figure>

One more detail shows how carefully YOLO was designed.

In its loss, YOLO compares $$\sqrt{w}$$ and $$\sqrt{h}$$, not $$w$$ and $$h$$. Why? An error of 10 pixels is small for a large box and large for a small box.

For a box of width 100 that the network predicts as 110, the error is $$\sqrt{110} - \sqrt{100} = 0.49$$. For a box of width 10 that it predicts as 20, the error is $$\sqrt{20} - \sqrt{10} = 1.31$$. The loss then squares these errors: $$0.49^2 = 0.24$$ and $$1.31^2 = 1.72$$. So the same 10 pixels cost about 7 times more on the small box.

## 2017, Mask R-CNN: a mask for every object

**Mask R-CNN** joined detection and segmentation. It first finds a box for each object, as a detector does. Then a small extra branch draws the mask inside each box. Now the two cats are two masks. This is **instance segmentation**, and Mask R-CNN was the standard method for years.

But look at what did not change. Mask R-CNN learns the 80 types of COCO. For a new type of object, you collect new pictures, people draw new masks, and you train again. Each model is a specialist with a closed list.

**The equation of Mask R-CNN.** Mask R-CNN learns three jobs at the same time: the class, the box and the mask. Its loss is the sum of three losses, one for each job:

$$
L = L_{\text{cls}} + L_{\text{box}} + L_{\text{mask}}
$$

The new part is $$L_{\text{mask}}$$. Inside each box, the network makes a small mask of $$28 \times 28$$ pixels. For each pixel, it gives a probability $$\hat{y}$$ that the pixel is part of the object. The correct value $$y$$ is 1 or 0. The penalty is **binary cross-entropy**, the average over the $$m \times m$$ pixels:

$$
L_{\text{mask}} = -\frac{1}{m^2} \sum_{i,j} \Big[ y_{ij} \log \hat{y}_{ij} + (1 - y_{ij}) \log (1 - \hat{y}_{ij}) \Big]
$$

Only one of the two terms is active for each pixel. When $$y = 1$$, the penalty is $$-\log \hat{y}$$: a pixel of the object with $$\hat{y} = 0.9$$ costs 0.11. When $$y = 0$$, the penalty is $$-\log(1 - \hat{y})$$: a background pixel with $$\hat{y} = 0.7$$ costs 1.20.

The clever part: Mask R-CNN makes one mask for each class, but it uses only the mask of the correct class in the loss. So the classes do not compete for the pixels. The box branch says "this is a cat", and the mask branch only has to answer "which pixels?". SAM goes further: it has no class at all. Your prompt says what to cut out.

{{FIG:road_questions|The question that each type of model answers. Each step gives a more exact answer, but every model on the first road answers only for its own list of object types.}}

## The limit that stayed

Each step answers a more exact question. FCN separates the pixels, YOLO separates the objects, and Mask R-CNN does both. But the list of names is in all three equations: $$y_n$$ is a class, $$C = 20$$ counts the classes, and $$L_{\text{cls}}$$ teaches the class.

SAM removes that part. It keeps the mask and it drops the name. To tell the model *which* object you want, you then need something new in place of the name. That something is a prompt, and it comes from the second road.

> [!TAKEAWAYS] Key takeaways
> - **FCN (2015)** gives one class to each pixel. Two cats get the same label.
> - **YOLO (2016)** looks at the picture once. Its whole answer is a block of 7 × 7 × 30 = 1,470 numbers: boxes, confidences and class scores.
> - **Mask R-CNN (2017)** adds a small mask of 28 × 28 pixels inside each box. Its loss is the sum of a class, a box and a mask loss.
> - **Cross-entropy,** $$-\log p$$, trains the pixels of FCN and the masks of Mask R-CNN. A sure and wrong pixel costs much more than a right one. (The first YOLO used squared errors.)
> - **One limit is in all of them:** the list of object types is fixed when you train the model.

## Check yourself

<details>
<summary>Two cats lie side by side. What does FCN give you, and what does Mask R-CNN give you?</summary>

FCN gives each pixel the class "cat", so you cannot tell the two cats apart. Mask R-CNN first finds a box for each cat and then draws a mask inside each box, so you get two masks.

</details>

<details>
<summary>A network gives the correct class a probability of 0.1 at one pixel and 0.8 at another. Which pixel adds more to the loss, and why?</summary>

The pixel with 0.1. Its penalty is $$-\log 0.1 = 2.30$$, and the other one is only $$-\log 0.8 = 0.22$$.

</details>

<details>
<summary>YOLO learns 80 classes in place of 20, on the same 7 × 7 grid with 2 boxes. How many numbers does it give?</summary>

$$7 \times 7 \times (2 \cdot 5 + 80) = 49 \times 90 = 4{,}410$$. Only the class part of each cell grows.

</details>

## Try it yourself

Take a photo on your phone. Write down the first ten things that you could point at: a handle, a button, a shadow, a leaf. Now count how many of them are on the COCO list of 80 types (person, car, cat, cup, chair and so on). The things that are missing are the reason for the word "anything".

**Next:** [Prompts meet masks](sam-prompts-meet-masks.md) walks the second road, and then runs YOLO and SAM on the same photo.

## The papers

[FCN](https://arxiv.org/abs/1411.4038) (2015) · [YOLO](https://arxiv.org/abs/1506.02640) (2016) · [Mask R-CNN](https://arxiv.org/abs/1703.06870) (2017)

<!--PAGE
slug: sam-prompts-meet-masks
title: "Prompts Meet Masks: YOLO and SAM on One Photo"
description: "GPT-3 and CLIP do a new job when you only ask for it. SAM brings that idea to masks. We give the same photo to YOLO and to SAM and read the difference line by line."
covers: "Background to §1"
-->

You show a photo to two helpers. The first one says: "two cats, a remote control, a couch", in a hundredth of a second. The second one says nothing and waits. Then you touch the cat's ear, and it cuts out the ear.

The first helper is YOLO, a detector with a fixed list of 80 object types. The second is SAM, the model of the Segment Anything paper. **Where does the idea of a model that waits for your question come from, and what does it cost?**

[The first road](background-the-road-to-sam.md) taught computers to cut out objects from a list. This page walks the second road, from GPT-3 to CLIP, and shows where the two meet.

## The second road: ask, and the model does it

The second road starts in language. **GPT-3** (2020) showed that one very large model can do many tasks with no more training. You write the task as text, and the model does it. The text is a **prompt**, and the use of a task with no training examples is **zero-shot**.

**The equation of GPT-3.** GPT-3 has one job in training: predict the next word. Its words are really *tokens*: whole words or pieces of words.

The probability of a whole text is the product of the probabilities of each word, given all the words before it:

$$
p(x_1, \ldots, x_T) = \prod_{t=1}^{T} p(x_t \mid x_1, \ldots, x_{t-1}), \qquad L = -\sum_{t=1}^{T} \log p(x_t \mid x_1, \ldots, x_{t-1})
$$

$$\prod$$ means "multiply all of these", and the bar $$\mid$$ means "given". So $$p(x_t \mid x_1, \ldots, x_{t-1})$$ reads "the probability of word $$t$$, given the words before it". The loss $$L$$ is the same cross-entropy that trains a segmentation model such as FCN, but for words in place of pixels. After "The cat sat on the", a good model gives "mat" a probability of perhaps 0.6, a penalty of $$-\log 0.6 = 0.51$$. A weak model gives 0.05, a penalty of 3.00.

The logarithm turns the product into a sum. Two words with 0.6 and 0.05 have together the probability $$0.6 \times 0.05 = 0.03$$. And $$-\log 0.03 = 3.51$$, which is $$0.51 + 3.00$$.

Now see why a prompt works. A prompt is only the first words $$x_1, \ldots, x_{t-1}$$. The model continues the text, so the prompt *conditions* the answer. The weights do not change. SAM copies this idea: the click is the condition, and the mask is the continuation.

**CLIP** (2021) brought this idea to pictures. CLIP learned from 400 million pictures with their captions from the web. After training, you can write any name, "a photo of a dog collar", and CLIP can tell you if a picture matches it. There is no fixed list. But CLIP gives one answer for the whole picture. It does not tell you which pixels are the collar.

**The equation of CLIP.** CLIP has two encoders: one changes a picture into a vector $$I$$, and one changes a caption into a vector $$T$$. In training, it gets $$N$$ pictures with their $$N$$ captions. It computes a score for each picture-caption pair, the **cosine similarity**, divided by a small number $$\tau$$:

$$
s_{ij} = \frac{\cos(I_i, T_j)}{\tau}, \qquad L_{\text{picture } i} = -\log \frac{e^{s_{ii}}}{\sum_{j=1}^{N} e^{s_{ij}}}
$$

The cosine is 1 when two vectors point the same way and 0 when they are at a right angle. It is −1 when they point in opposite ways. The fraction is a **softmax**: it changes the $$N$$ scores of picture $$i$$ into probabilities that add up to 1. $$e^{s_{ii}}$$ is the score of the correct caption, so the fraction is "the probability that CLIP chooses the correct caption". The loss is again cross-entropy. CLIP computes the same loss in the other direction, from each caption to the pictures, and takes the average of the two.

An example with three captions and $$\tau = 0.1$$. A cat picture has the cosines 0.9 with its own caption, and 0.2 and 0.1 with two wrong captions. The softmax gives the correct caption a probability of 0.999, so the loss is almost 0. Now say that one wrong caption, "a kitten", has a cosine of 0.85. The probability falls to 0.62, and the loss rises to 0.47. CLIP learns from such near misses.

After training, zero-shot classification is one line. Write a caption for each class, "a photo of a {class}", and choose the class whose caption has the largest cosine with the picture. Any word can be a class, so there is no fixed list.

[Foundation models](sam-foundation-models.md) reads these two papers in the words of the SAM paper.

## SAM: the two roads meet

Now put the two roads side by side. The first road knows how to cut out objects, but only from a fixed list. The second road has no fixed list, but it does not cut out anything.

SAM takes the best part of each road. From the first road, it takes the mask. From the second road, it takes the prompt. The result is a model that answers a new question. The question is not "where are the cats?" but "which pixels belong to the thing that I show you?".

To answer that question, SAM does not need a list of object types at all. It never says the word "cat". It learned what an object *looks like*: a region with a clear edge, a part of a larger thing. This is why one click can give the ear, the head or the whole cat. This property is called **class-agnostic**: the mask has no class name.

How do you train such a model? The losses for the masks judge each pixel and the overlap of the whole mask, as in other segmentation models. The new part is that SAM makes three masks for one click, and only the best one is corrected. [How SAM learns from one click](sam-how-sam-learns.md) builds that equation piece by piece.

> [!DEFINITION] Class-agnostic
> A model is class-agnostic when its output does not depend on a list of object types. SAM gives a mask for a thing, but it never says what the thing is.

## YOLO and SAM on the same photo

The best way to see the difference is to run both models on the same picture. We used a photo of two cats on a sofa (640 × 480 pixels), YOLO11n-seg, and SAM with the ViT-H encoder. The script is [`sam_road.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_road.py).

These lines show how the two models connect (the full script prepares SAM and the picture first):

```python
yolo = YOLO('yolo11n-seg.pt')
res = yolo.predict(image, conf=0.25)[0]                          # one pass: boxes, names, scores, masks

for box in res.boxes.xyxy:                                        # each YOLO box becomes a SAM prompt
    p = proc(images=image, input_boxes=[[box.tolist()]], return_tensors='pt')
    out = sam(image_embeddings=emb, input_boxes=p['input_boxes'], multimask_output=False)
```

```text
== YOLO11n-seg ==
parameters: 2,876,848   classes it knows: 80
is "ear" a class? False   is "button" a class? False
object      score   box (x1, y1, x2, y2)     mask pixels
cat         0.860   (5, 53, 317, 470)             54,371
cat         0.846   (339, 27, 640, 374)           61,884
remote      0.821   (40, 73, 176, 118)             4,564
couch       0.555   (1, 1, 637, 473)             174,666
time for the whole picture (all objects): 10.1 ms (mps)   11.8 ms (cpu)

== SAM ViT-H, prompted with the YOLO boxes ==
parameters: 641,090,864 (223 times YOLO11n-seg)
object     SAM score  SAM pixels  YOLO pixels  IoU(YOLO, SAM)
cat            0.964      50,508       54,371           0.928
cat            0.992      58,097       61,884           0.923
remote         0.972       4,105        4,564           0.899
couch          0.991     183,830      174,666           0.944
time: SAM image encoder 2947.5 ms (mps), then about 6 ms for each box (Part 1)
```

<figure><img src="/img/papers/sam/road-yolo-sam.png" alt="Two copies of the cat photo. Left: YOLO's result, with boxes labelled cat 0.86, cat 0.85, remote 0.82 and couch 0.56, and a coloured mask in each box. Right: SAM's masks for the same four boxes, with no labels" loading="lazy" /><figcaption>Left: YOLO finds four objects and names them. Right: SAM gets YOLO's four boxes as prompts and gives one mask for each box. SAM gives no names. Neither model shows the second remote control, next to the right cat: YOLO did not find it, so SAM got no box for it.</figcaption></figure>

Read the output slowly. There are three kinds of score. For the first cat, YOLO is 0.860 sure of its find. SAM guesses the quality of its own mask as 0.964. The last column compares the two masks: they agree with an IoU of 0.928.

**YOLO knows names, and SAM does not.** YOLO says "cat", "remote" and "couch". SAM says nothing about what the objects are. It only gives the pixels and a score for the quality of the mask.

**YOLO has a list, and SAM does not.** YOLO has no class "ear" and no class "button". It cannot give you the cat's ear, because nobody trained it on ears. In [our first run](sam-one-click-three-masks.md), one click on the ear gave SAM a mask of the ear (427 pixels). SAM can cut out a thing that has no name in any list.

**YOLO is very fast, and SAM is slow for each new picture.** YOLO finds all four objects in 10 ms. SAM's image encoder needs 2,948 ms before it can answer the first prompt. YOLO is about 290 times faster on this picture. It is also 223 times smaller. YOLO11n is the smallest of the YOLO11 family, but even the largest one has about 60 million weights, ten times fewer than SAM ViT-H.

**The masks agree well, but not at the edges.** The IoU is 0.90 to 0.94. YOLO's masks for the cats and the remote are 7% to 11% larger than SAM's, and its couch is 5% smaller. Which edge is right? The numbers cannot say, because nobody drew the correct mask here.

**SAM needs someone to show it the object.** YOLO did not find the second remote control, which lies between the two cats. So SAM did not get a box for it, and it made no mask. SAM never searches the picture for objects by itself. A person, a grid of points or another model must tell it *where* to look.

{{FIG:road_yolo_sam|The two models side by side, with our numbers. YOLO takes only the picture and gives boxes, names and masks for 80 fixed types. SAM takes the picture and a prompt, and gives a mask and a score with no name.}}

| | YOLO11n-seg | SAM ViT-H |
|---|---|---|
| Question | Which objects of my list are in the picture, and where? | Which pixels belong to the thing that you show me? |
| Input | the picture | the picture and a prompt (point, box, mask) |
| Output | boxes, class names, scores, masks | masks and a quality score, no names |
| Object types | 80, fixed in training | no list |
| Training data | COCO: about 118,000 pictures | SA-1B: 11 million pictures, 1.1 billion masks |
| Weights | 2.9 million | 641 million |
| Time on our laptop | 10 ms for the whole picture | 2,948 ms for each picture, then about 6 ms for each click (from another run) |
| Good for | live video, counting, tracking known objects | cut-outs, new object types, labelling tools |

## The two together

So which model is better? Neither. They answer different questions, and they work well together. YOLO finds the objects and names them. SAM turns each YOLO box into a mask. You get the names of YOLO and the masks of SAM, for the time of both.

The SAM paper does the same thing in one of its experiments ([boxes to masks](sam-boxes-and-words.md)). A detector called ViTDet gives the boxes, and SAM gives the masks. On the score of the benchmark, SAM stays a little behind. In a separate test with the true boxes, people rated SAM's masks a little higher, 8.1 against 7.9 out of 10. Later tools such as Grounded-SAM add a detector that takes text. You write "the dog's collar", the detector finds a box, and SAM cuts it out.

## Why this matters for reading the paper

Keep three facts from this page. Each one explains a decision in the paper.

1. **"Anything" is the answer to the fixed list.** FCN, YOLO and Mask R-CNN each learned a closed list of object types. SAM is class-agnostic, so it has no list. This is why the paper defines its task with prompts, not with classes ([the task](part-2-the-task.md)).
2. **The words "prompt", "zero-shot" and "foundation model" come from the second road.** The paper copies the recipe of GPT-3 and CLIP: one large training, then a prompt for each new task ([foundation models](sam-foundation-models.md)).
3. **SAM is fast for each click, not for each picture.** YOLO is fast for the whole picture. SAM puts almost all its work in the image encoder, which runs once. Then each click takes only milliseconds. The paper calls this "amortized real-time" ([slow once, fast for each click](sam-slow-once-fast-per-click.md)).

> [!TAKEAWAYS] Key takeaways
> - **The second road:** GPT-3 (2020) and CLIP (2021) do a new task from a prompt, with no more training. CLIP has no fixed list, but it gives no pixels.
> - **SAM joins the two roads:** a mask from the first, a prompt from the second. It is class-agnostic: it gives the pixels of a thing, but not its name.
> - **YOLO and SAM answer different questions.** On our photo, YOLO found and named four objects in 10 ms with 2.9 million weights. SAM needed 2,948 ms and 641 million weights, but it can cut out things with no name, such as an ear.
> - **Together they are strong:** a detector gives boxes and names, and SAM turns each box into a mask.

## Check yourself

<details>
<summary>CLIP has no fixed list of names. Why is it not a segmentation model?</summary>

It gives one score for the whole picture and a text. It can say that a collar is in the photo, but not which pixels are the collar.

</details>

<details>
<summary>YOLO missed the second remote control. Why does SAM miss it too in our test?</summary>

SAM never searches by itself. In this test its prompts were the boxes of YOLO, so an object with no box gets no mask. A click on the remote is enough: [in another run](part-2-the-task.md), it gave a mask of 1,949 pixels.

</details>

<details>
<summary>When is the slow encoder of SAM not a problem?</summary>

When you ask many questions about one picture. The encoder runs once (2,948 ms here). Each click after that took about 6 ms in our timing test.

</details>

## Try it yourself

Work out the time for 20 boxes on one photo. YOLO needs about 10 ms for all its boxes. Say that a box costs SAM 6 ms, like a click. Then SAM needs $$2{,}948 + 20 \times 6 = 3{,}068$$ ms. Now ask for 20 boxes on each of 20 photos. Which part of SAM's bill grows, and which part hardly matters?

**Next:** [The big idea](part-1-the-big-idea.md) opens the paper itself: the title, the first figure and the abstract.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_road.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_road.py) runs YOLO11n-seg and SAM ViT-H on the same photo. It saves the numbers in `results/road.json` and the picture of this page.

```bash
pip install torch transformers datasets pillow ultralytics
python sam_road.py        # downloads yolo11n-seg.pt (6 MB) and facebook/sam-vit-huge (2.6 GB)
```

</details>

## The papers

[GPT-3](https://arxiv.org/abs/2005.14165) (2020) · [CLIP](https://arxiv.org/abs/2103.00020) (2021) · [SAM](https://arxiv.org/abs/2304.02643) (2023)

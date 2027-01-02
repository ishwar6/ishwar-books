---
title: "The Road to SAM: From One Label to One Mask per Object"
label: "Background 1"
order: 1
description: "Before SAM, most models could cut out only the objects on their list. How FCN, YOLO and Mask R-CNN got from one label for a picture to one mask for each object, with the equation of each step."
date: 2026-10-15
tags: [sam, yolo, segmentation, object-detection, history]
---

Two cats sleep on a sofa. You want the exact outline of the left cat, and nothing else. You want its **mask**: a grid with a 1 for each dot (pixel) of the cat and a 0 everywhere else. In 2012, a good network could only tell you "cat". In 2017, another one could give you a mask for each cat. But it could not give you the left cat's ear, because "ear" was not on its list.

Why not? That question leads to Segment Anything, a model that cuts out the thing that you point at. This page walks the first half of the road to it. **How did computers learn to cut out objects, and which limit stayed in every step?**

There are two roads. On the first road, computers learned to find objects and to cut them out of pictures. On the second road, large models learned to do a new task when you only *ask* for it. SAM is the place where the two roads meet.

<figure class="fig"><svg viewBox="0 0 760 204" role="img" aria-label="Timeline: FCN 2015, YOLO 2016 and Mask R-CNN 2017 find and segment objects from a fixed list. GPT-3 2020 and CLIP 2021 take prompts. SAM 2023 joins the two."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="axis" x1="40.0" y1="96.0" x2="735.0" y2="96.0" marker-end="url(#ah)"/><circle class="s1" cx="75" cy="96" r="8"/><text class="t-title" x="75.0" y="40.0" text-anchor="middle">2015</text><text class="t-note" x="75.0" y="64.0" text-anchor="middle">FCN</text><text class="t-muted" x="75.0" y="124.0" text-anchor="middle">a class for</text><text class="t-muted" x="75.0" y="141.0" text-anchor="middle">every pixel</text><circle class="s1" cx="197" cy="96" r="8"/><text class="t-title" x="197.0" y="40.0" text-anchor="middle">2016</text><text class="t-note" x="197.0" y="64.0" text-anchor="middle">YOLO</text><text class="t-muted" x="197.0" y="124.0" text-anchor="middle">boxes and names,</text><text class="t-muted" x="197.0" y="141.0" text-anchor="middle">in one pass</text><circle class="s1" cx="319" cy="96" r="8"/><text class="t-title" x="319.0" y="40.0" text-anchor="middle">2017</text><text class="t-note" x="319.0" y="64.0" text-anchor="middle">Mask R-CNN</text><text class="t-muted" x="319.0" y="124.0" text-anchor="middle">a mask for</text><text class="t-muted" x="319.0" y="141.0" text-anchor="middle">every object</text><circle class="s2" cx="441" cy="96" r="8"/><text class="t-title" x="441.0" y="40.0" text-anchor="middle">2020</text><text class="t-note" x="441.0" y="64.0" text-anchor="middle">GPT-3</text><text class="t-muted" x="441.0" y="124.0" text-anchor="middle">one model, many</text><text class="t-muted" x="441.0" y="141.0" text-anchor="middle">tasks, by prompt</text><circle class="s2" cx="563" cy="96" r="8"/><text class="t-title" x="563.0" y="40.0" text-anchor="middle">2021</text><text class="t-note" x="563.0" y="64.0" text-anchor="middle">CLIP</text><text class="t-muted" x="563.0" y="124.0" text-anchor="middle">pictures and text,</text><text class="t-muted" x="563.0" y="141.0" text-anchor="middle">any name</text><circle class="s3" cx="685" cy="96" r="8"/><text class="t-title" x="685.0" y="40.0" text-anchor="middle">2023</text><text class="t-note" x="685.0" y="64.0" text-anchor="middle">SAM</text><text class="t-muted" x="685.0" y="124.0" text-anchor="middle">any object,</text><text class="t-muted" x="685.0" y="141.0" text-anchor="middle">by prompt</text><rect class="s1" x="40" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="56.0" y="190.0" text-anchor="start">segmentation and detection</text><rect class="s2" x="265.20000000000005" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="281.2" y="190.0" text-anchor="start">models that take a prompt</text><rect class="s3" x="483.20000000000005" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="499.2" y="190.0" text-anchor="start">SAM: the two roads meet</text></svg><figcaption>Two roads. FCN (2015), YOLO (2016) and Mask R-CNN (2017) find and cut out objects, but only the objects of a fixed list. GPT-3 (2020) and CLIP (2021) do new tasks from a prompt. SAM (2023) brings the prompt to segmentation.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 790 252" role="img" aria-label="Four types of model and the question that each one answers. Classification: what is in the picture. Detection: where are the objects of my list. Segmentation: which pixels belong to each object of my list. SAM: which pixels belong to the thing that I show you."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="20.0" y="24.0" text-anchor="start">Model type</text><text class="t-tick" x="255.0" y="24.0" text-anchor="start">The question it answers</text><text class="t-tick" x="630.0" y="24.0" text-anchor="start">Output</text><rect class="box-1" x="14.0" y="40.0" width="762.0" height="36.0" rx="8"/><text class="t-note" x="26.0" y="63.0" text-anchor="start">Classification</text><text class="t-note" x="255.0" y="63.0" text-anchor="start">What is in this picture?</text><text class="t-note" x="630.0" y="63.0" text-anchor="start">"cat"</text><rect class="box-1" x="14.0" y="86.0" width="762.0" height="36.0" rx="8"/><text class="t-note" x="26.0" y="109.0" text-anchor="start">Detection (YOLO)</text><text class="t-note" x="255.0" y="109.0" text-anchor="start">Where are the objects of my list?</text><text class="t-note" x="630.0" y="109.0" text-anchor="start">boxes + names</text><rect class="box-1" x="14.0" y="132.0" width="762.0" height="36.0" rx="8"/><text class="t-note" x="26.0" y="155.0" text-anchor="start">Segmentation (FCN, Mask R-CNN)</text><text class="t-note" x="255.0" y="155.0" text-anchor="start">Which pixels belong to each object of my list?</text><text class="t-note" x="630.0" y="155.0" text-anchor="start">masks + names</text><rect class="box-on" x="14.0" y="178.0" width="762.0" height="36.0" rx="8"/><text class="t-note" x="26.0" y="201.0" text-anchor="start">Promptable segmentation (SAM)</text><text class="t-note" x="255.0" y="201.0" text-anchor="start">Which pixels belong to the thing that I show you?</text><text class="t-note" x="630.0" y="201.0" text-anchor="start">masks, no names</text><text class="t-muted" x="20.0" y="238.0" text-anchor="start">From top to bottom, the answer becomes more exact. Only the last row has no fixed list of object types.</text></svg><figcaption>The question that each type of model answers. Each step gives a more exact answer, but every model on the first road answers only for its own list of object types.</figcaption></figure>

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


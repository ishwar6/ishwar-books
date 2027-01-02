---
title: "Segment Anything"
short: SAM
description: "The 2023 paper that made one model cut out any object in any picture from a click, a box or a rough mask. It shows a new task, the model SAM and a dataset of 1.1 billion masks. Six parts in short pages, with the paper's own text, pictures, worked equations and real code on the released models."
authors: [Alexander Kirillov, Eric Mintun, Nikhila Ravi, Hanzi Mao, Chloe Rolland, Laura Gustafson, Tete Xiao, Spencer Whitehead, Alexander C. Berg, Wan-Yen Lo, Piotr Dollár, Ross Girshick]
org: Meta AI Research, FAIR
year: 2023
venue: ICCV 2023
arxiv: "2304.02643"
code: https://github.com/facebookresearch/segment-anything
accent: "#5bb8a6"
date: 2026-10-15
parts: 6
tags: [sam, segmentation, foundation-models, computer-vision, vision-transformer]
learn:
  - "What segmentation is, what a mask is, and how to measure if two masks agree (a number called IoU)"
  - "What a foundation model is, and how the paper moves the idea of a prompt from language to segmentation"
  - "Why one click is ambiguous, and how SAM gives three masks and a score for each one"
  - "How the image encoder, the prompt encoder and the mask decoder work, with the real shapes and numbers of the released models"
  - "How the data engine used SAM to label data that trained a better SAM, until it made 1.1 billion masks with no people"
  - "What the zero-shot experiments show on 23 datasets, edge detection, object proposals, instance segmentation and text prompts"
  - "What SAM cannot do, and what came after it"
---

## Why this paper

Segmentation means to find the exact pixels of an object in a picture. Before 2023, a segmentation model usually knew a fixed list of object types. It also worked well only on pictures like its training pictures. For a new kind of object or a new kind of picture, you collected new labels and trained a new model.

This paper asks a different question. Can one model cut out *any* object, in *any* picture, when you only show it *which* object you want? You show the object with a click, a box or a rough mask. The model returns a mask. The paper calls this a **prompt**, the same word that language models use.

The paper has three linked parts. A new task: promptable segmentation. A new model: the Segment Anything Model (SAM). A new dataset: SA-1B, with 1.1 billion masks on 11 million pictures. SAM helped people make the dataset, and the dataset trained SAM. SAM is now a standard tool in labelling software, in medical imaging research and in robotics.

## How to read this series

**Short on time?** [The whole paper on one page](sam-the-whole-paper-on-one-page.md) tells it all in about 15 minutes.

The series has a background and six parts. Each page takes 8 to 14 minutes and answers one question. You can also click on photos yourself in the [live demo](/papers/sam/demo).

**Before Part 1: where SAM comes from**

- [The road to SAM](background-the-road-to-sam.md): how FCN, YOLO and Mask R-CNN cut out objects from a fixed list.
- [Prompts meet masks](sam-prompts-meet-masks.md): GPT-3 and CLIP bring the prompt, and YOLO and SAM look at the same photo.

**Part 1: the idea** (title, Figure 1, abstract, §1)

- [The big idea](part-1-the-big-idea.md): one model for any object, and the three parts of the project.
- [One click, three masks](sam-one-click-three-masks.md): we run SAM on a photo and measure the answers with IoU.
- [Foundation models](sam-foundation-models.md): one model and many jobs, and what was missing for masks.
- [Slow once, fast for each click](sam-slow-once-fast-per-click.md): why the model is split in three.
- [Data that did not exist](sam-data-that-did-not-exist.md): a first look at the data engine and the results.

**Part 2: the task** (§2, Figure 3)

- [The task](part-2-the-task.md): what a prompt can be, what "valid" means, and why one output is not enough.
- [The training game](sam-the-training-game.md): eleven rounds of clicks against the right answer.
- [One model, many jobs](sam-one-model-many-jobs.md): how a prompt turns SAM into a part of other systems.

**Part 3: the model** (§3, Figures 4 and 14, Appendix A)

- [The image encoder](part-3-the-model.md): a large ViT reads the photo once.
- [How a click becomes numbers](sam-how-a-click-becomes-numbers.md): sines, cosines and a learned label.
- [The mask decoder](sam-the-mask-decoder.md): tokens read the image, and a dot product draws the mask.
- [How SAM learns](sam-how-sam-learns.md): three tries, the focal loss, the dice loss and the score.
- [The training recipe](sam-the-training-recipe.md): what each step costs, and the settings.

**Part 4: the data** (§4, §5, §6, Appendices B and C)

- [The data engine](part-4-data-engine-and-sa-1b.md): three stages, from people to SAM alone.
- [Which masks to keep](sam-which-masks-to-keep.md): three filters, NMS and crops, on our own photos.
- [SA-1B](sam-sa-1b-the-dataset.md): what is in the dataset, and how good the masks are.
- [Fairness](sam-fairness.md): where the photos come from, and whether SAM works alike for all people.

**Part 5: the exam** (§7, Appendices D and E)

- [The zero-shot exam](part-5-zero-shot-experiments.md): 23 new datasets, a fair click and a score.
- [Right mask, wrong rank](sam-our-own-test.md): the exam in small, on 40 objects.
- [What people say](sam-what-people-say.md): a judge with no answer sheet.
- [Edges and proposals](sam-edges-and-proposals.md): two old jobs from a net of clicks.
- [Boxes and words](sam-boxes-and-words.md): SAM after a detector, and SAM with text.
- [What matters most](sam-what-matters-most.md): less data, smaller models, and what SAM knows about likeness.

**Part 6: the limits and what came next** (§8)

- [Where SAM fails](part-6-impact-and-summary.md): thin spokes, stray islands and soft edges.
- [When to use SAM](sam-when-to-use-sam.md): what the authors say, and a test of the small encoder.
- [Five papers after SAM](sam-five-papers-after-sam.md): SAM 2, MobileSAM, HQ-SAM, MedSAM and SAM 3.

## How to read the boxes

- A **teal "From the paper" box** shows the exact lines of the paper as a highlighted screenshot. Click the screenshot to see it at full size. Under it, **What it says** gives the main words of the paper. **What it means** then explains those lines, and what the authors mean but do not write. When the box shows a different paper, the box gives the name of that paper.
- A **yellow definition box** explains a technical word the first time it occurs. If you know the word, skip the box.
- The small **Paper §3** tag above a heading tells you which section of the paper you read. Use it to find the text in the PDF.
- A **green "Key takeaways" box** near the end of each page holds the facts to remember. Questions and a small task follow it.

Code blocks show real code. The output under a code block is the output that the code printed. The scripts are in [`code/papers/sam`](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam). They use the models that Meta released, through the Hugging Face `transformers` library, on an Apple M5 Pro (64 GB).


## What you need to know first

You do not need to know about computer vision. Each term has an explanation when it first occurs. SAM's image encoder is a Vision Transformer (ViT). The [ViT breakdown](/papers/vit/) explains it from zero, but you need it only for [the image encoder](part-3-the-model.md). If attention is new to you, the [attention series](/writings/attention-1-self-attention/) starts from zero. For the model pages you need only this idea: each token looks at the other tokens.

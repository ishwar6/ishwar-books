---
title: "Five Papers After SAM: One Limit Each"
description: "SAM forgets, is slow, misses thin things, does not know medicine and does not know names. Five later papers each work on one of these. We read what they changed and how they measured it."
part: 6.3
covers: "SAM 2, MobileSAM, HQ-SAM, MedSAM, SAM 3"
date: 2026-10-17
tags: [sam, segmentation, limitations, sam-2, computer-vision]
---

A good tool gets better in the hands of other people. One adds a longer handle, another a smaller blade, and a third one sharpens it. They do not invent the knife again.

Segment Anything came out in 2023 with a list of its own limits. It cuts an object out of one photo after one click. But it forgets everything between two pictures, and it is slow on a new one. It misses thin parts, it is weak on medical scans, and it knows no names. **Who fixed which limit, and how little did they have to change?**

<figure class="fig"><svg viewBox="0 0 780 336" role="img" aria-label="Five limits from Section 8 and five later papers. One picture at a time: SAM 2 adds a memory for video. Heavy encoder: MobileSAM trains a small encoder to copy ViT-H. Coarse edges: HQ-SAM adds one output token. Domain tools: MedSAM fine-tunes SAM on medical images. Text prompts: SAM 3 finds all instances of a noun phrase."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">A limit of Section 8</text><text class="t-title" x="450.0" y="24.0" text-anchor="start">A later paper, and its main idea</text><rect class="box" x="20.0" y="40.0" width="360.0" height="46.0" rx="8"/><text class="t-note" x="36.0" y="68.0" text-anchor="start">one picture at a time, no video</text><line class="path" x1="384.0" y1="63.0" x2="444.0" y2="63.0" marker-end="url(#ah-on)"/><rect class="box-on" x="448.0" y="40.0" width="312.0" height="46.0" rx="8"/><text class="t-note t-strong" x="464.0" y="60.0" text-anchor="start">SAM 2 (2024)</text><text class="t-tick" x="464.0" y="77.0" text-anchor="start">a memory of past frames</text><rect class="box" x="20.0" y="98.0" width="360.0" height="46.0" rx="8"/><text class="t-note" x="36.0" y="126.0" text-anchor="start">heavy image encoder, not real-time</text><line class="path" x1="384.0" y1="121.0" x2="444.0" y2="121.0" marker-end="url(#ah-on)"/><rect class="box-on" x="448.0" y="98.0" width="312.0" height="46.0" rx="8"/><text class="t-note t-strong" x="464.0" y="118.0" text-anchor="start">MobileSAM (2023)</text><text class="t-tick" x="464.0" y="135.0" text-anchor="start">a small encoder copies ViT-H</text><rect class="box" x="20.0" y="156.0" width="360.0" height="46.0" rx="8"/><text class="t-note" x="36.0" y="184.0" text-anchor="start">coarse edges, missed thin parts</text><line class="path" x1="384.0" y1="179.0" x2="444.0" y2="179.0" marker-end="url(#ah-on)"/><rect class="box-on" x="448.0" y="156.0" width="312.0" height="46.0" rx="8"/><text class="t-note t-strong" x="464.0" y="176.0" text-anchor="start">HQ-SAM (2023)</text><text class="t-tick" x="464.0" y="193.0" text-anchor="start">one extra output token</text><rect class="box" x="20.0" y="214.0" width="360.0" height="46.0" rx="8"/><text class="t-note" x="36.0" y="242.0" text-anchor="start">domain tools do better</text><line class="path" x1="384.0" y1="237.0" x2="444.0" y2="237.0" marker-end="url(#ah-on)"/><rect class="box-on" x="448.0" y="214.0" width="312.0" height="46.0" rx="8"/><text class="t-note t-strong" x="464.0" y="234.0" text-anchor="start">MedSAM (2024)</text><text class="t-tick" x="464.0" y="251.0" text-anchor="start">fine-tuned on medical images</text><rect class="box" x="20.0" y="272.0" width="360.0" height="46.0" rx="8"/><text class="t-note" x="36.0" y="300.0" text-anchor="start">text prompts exploratory, no semantic</text><line class="path" x1="384.0" y1="295.0" x2="444.0" y2="295.0" marker-end="url(#ah-on)"/><rect class="box-on" x="448.0" y="272.0" width="312.0" height="46.0" rx="8"/><text class="t-note t-strong" x="464.0" y="292.0" text-anchor="start">SAM 3 (2025)</text><text class="t-tick" x="464.0" y="309.0" text-anchor="start">noun phrases find all instances</text></svg><figcaption>Five limits of Section 8 and five later papers. SAM 2 adds a memory for video. MobileSAM trains a small encoder to copy ViT-H. HQ-SAM adds one output token for sharper masks. MedSAM fine-tunes SAM on medical images. SAM 3 finds all instances of a noun phrase.</figcaption></figure>



## Video: SAM 2

> [!PAPER] Ravi et al. (2024), SAM 2 · Abstract · page 1
> [![The abstract of SAM 2: a foundation model towards solving promptable visual segmentation in images and videos, a simple transformer architecture with streaming memory for real-time video processing, and in image segmentation more accurate and 6x faster than SAM](/img/papers/sam/p6-sam2-abstract.png)](/img/papers/sam/p6-sam2-abstract.png)
>
> **What it says:** SAM 2 is "a foundation model towards solving promptable visual segmentation in images and videos". It is "a simple transformer architecture with streaming memory for real-time video processing". On images, it is "more accurate and 6× faster than the Segment Anything Model (SAM)".
>
> **What it means:**
>
> A video is a stack of pictures. SAM could cut an object out of each frame, but it would need a new click on every frame. It would also forget which object you meant. SAM 2 adds memory: you click once, and the model follows the object through the video.
>
> Notice the same recipe as SAM: a task (prompts on any frame), a model, and a data engine that built a large video dataset. The SAM 2 paper says that a single image is treated as "a single-frame video". So SAM 2 also replaces SAM on photos.

> [!PAPER] Ravi et al. (2024), SAM 2 · §4 · page 5
> [![The Memory bank paragraph of SAM 2: a FIFO queue of memories of up to N recent frames, up to M prompted frames, and object pointers](/img/papers/sam/p6-sam2-memory.png)](/img/papers/sam/p6-sam2-memory.png)
>
> **What it says:** the memory bank keeps "a FIFO queue of memories of up to N recent frames" and a queue of "up to M prompted frames". It also stores "object pointers", small vectors that summarise the object.
>
> **What it means:**
>
> Think of a guard who watches one person in a crowd. The guard remembers the last few seconds (the recent frames) and the photo on the poster (the frames where you clicked). On each new frame, the model looks at the new picture and asks the memory: "which of these regions looks like what I followed so far?"
>
> In both models, the encoder turns a picture into an embedding, a grid of numbers about its content. SAM 2 adds a step before the decoder, **memory attention**. Each place of the new grid is compared with the stored grids of earlier frames, and it takes over what fits.
>
 The same paper adds a head that predicts whether the object is visible at all. In a video, the object can walk out of the picture.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_memory"></div><figcaption>Seven frames and one moving object. SAM needs a click on each frame, because it remembers nothing. SAM 2 gets one click, and each new frame reads a small memory: the clicked frame and the most recent ones. Old frames leave it.</figcaption></figure>

> [!DEFINITION] FIFO queue
> "First in, first out": a list with a fixed size. A new item enters at one end, and when the list is full, the oldest item leaves at the other end. It keeps the memory to the most recent frames.

> [!PAPER] Ravi et al. (2024), SAM 2 · §6.3 · page 10
> [![SAM 2, Section 6.3: on the 23 datasets of SAM, SAM 2 gets 58.9 mIoU with 1 click against 58.1 for SAM, mainly because of the smaller but more effective Hiera image encoder](/img/papers/sam/p6-sam2-image.png)](/img/papers/sam/p6-sam2-image.png)
>
> **What it says:** on the 23 datasets of SAM, SAM 2 reaches "58.9 mIoU with 1 click" against "58.1 mIoU with 1 click" for SAM, with no extra data and 6 times faster. The gain is "mainly attributed to the smaller but more effective Hiera image encoder".
>
> **What it means:**
>
> This is the same [exam with one click on 23 datasets](part-5-zero-shot-experiments.md), so the numbers compare directly. The gain of 0.8 points is small, and Table 5 shows where it comes from. On the datasets made of photos, both models get 60.8. On those made of video frames, the score rises from 54.5 to 56.4.
>
> The speed gain is large: 21.7 pictures per second for SAM and 130.1 for SAM 2, on one A100 GPU.
>
> The lesson matches Figure 13 of SAM: a bigger encoder was not the way forward. A better-designed encoder was. Hiera is a hierarchical encoder: it works at several resolutions, and the decoder gets its sharper early features.

## A small encoder: MobileSAM

> [!PAPER] Zhang et al. (2023), MobileSAM · Abstract · page 1
> [![The MobileSAM abstract: replacing the heavyweight image encoder with a lightweight one, decoupled distillation, training on a single GPU within less than one day, more than 60 times smaller](/img/papers/sam/p6-mobilesam-abstract.png)](/img/papers/sam/p6-mobilesam-abstract.png)
>
> **What it says:** MobileSAM makes SAM mobile-friendly "by replacing the heavyweight image encoder with a lightweight one". The method is "decoupled distillation". Training takes a "single GPU within less than one day", and the model is "more than 60 times smaller".
>
> **What it means:**
>
> More than 99% of the weights of SAM ViT-H are in the encoder. So MobileSAM keeps SAM's decoder and changes only the encoder. The trick is in how the small encoder learns.
>
> It does not learn from masks. It learns to copy ViT-H's embedding directly. Show both encoders the same photo. Make the small one's 256 × 64 × 64 output as close as possible to the big one's. If the copy is good, SAM's own decoder cannot tell the difference.

> [!DEFINITION] Knowledge distillation
> Training a small model (the student) to copy the outputs of a large trained model (the teacher). The student learns from the teacher's answers, not from human labels. MobileSAM's student copies the image embedding, with a mean squared error loss.

> [!PAPER] Zhang et al. (2023), MobileSAM · Table 3 · page 5
> [![Table 3 of MobileSAM: the image encoder of the original SAM has 632M parameters and takes 452ms; the MobileSAM encoder has 5.78M parameters and takes 8ms, on a single GPU](/img/papers/sam/p6-mobilesam-table.png)](/img/papers/sam/p6-mobilesam-table.png)
>
> **What it says:** the image encoder of the original SAM has "632M" parameters and takes "452ms" on one GPU. MobileSAM's encoder has "5.78M" parameters and takes "8ms".
>
> **What it means:**
>
> 632 divided by 5.78 is about 109: the encoder is over 100 times smaller. The time drops by a factor of about 56. Table 6 of the same paper gives 12 ms for the whole model. A video with 30 frames per second leaves 33 ms for each frame, so on that GPU, MobileSAM is fast enough. A phone needs its own measurement.

> [!PAPER] Zhang et al. (2023), MobileSAM · §4.1 · page 6
> [![MobileSAM, Section 4.1: we compute the mIoU between the masks predicted by the original SAM and our MobileSAM](/img/papers/sam/p6-mobilesam-eval.png)](/img/papers/sam/p6-mobilesam-eval.png)
>
> **What it says:** "we compute the mIoU between the masks predicted by the original SAM and our MobileSAM".
>
> **What it means:**
>
> Read this sentence before you read any claim of "on par". The reference is not a human mask. It is SAM's own mask. A perfect score would mean "exactly as good as SAM, including SAM's mistakes". The MobileSAM paper reports values from 0.706 to 0.745 in its ablation (Table 4).
>
> Our own test of [ViT-B against ViT-H](sam-when-to-use-sam.md) used the same kind of measure. It gave a median of 0.915 on the bicycle, but a mean of 0.753 because of ambiguity. A single average can hide very different situations, so a careful reader asks what the reference was.

## Sharper masks: HQ-SAM

> [!PAPER] Ke et al. (2023), HQ-SAM · §1 · page 1
> [![The HQ-SAM introduction: SAM suffers from two key problems, coarse mask boundaries, often even neglecting the segmentation of thin object structures, and incorrect predictions, broken masks](/img/papers/sam/p6-hq-problem.png)](/img/papers/sam/p6-hq-problem.png)
>
> **What it says:** SAM has two key problems: "Coarse mask boundaries, often even neglecting the segmentation of thin object structures", and "Incorrect predictions, broken masks".
>
> **What it means:**
>
> These are two of the faults that [our drawn wheel and saw](part-6-impact-and-summary.md) show, named by another team. Their Figure 1 uses kite lines.

> [!PAPER] Ke et al. (2023), HQ-SAM · Abstract · page 1
> [![The HQ-SAM abstract: a learnable High-Quality Output Token injected into SAM's mask decoder, fused with early and final ViT features, trained on 44K fine-grained masks in 4 hours on 8 GPUs](/img/papers/sam/p6-hq-token.png)](/img/papers/sam/p6-hq-token.png)
>
> **What it says:** HQ-SAM adds "a learnable High-Quality Output Token" to SAM's mask decoder. It fuses the decoder's features "with early and final ViT features". It trains on "44K fine-grained masks", in "4 hours on 8 GPUs".
>
> **What it means:**
>
> In SAM, each mask comes from [one output token](sam-the-mask-decoder.md). The token becomes 32 numbers, and a dot product with each pixel's 32 numbers gives the mask. HQ-SAM adds one more token of the same kind. SAM's weights stay frozen; only the new token and a few small layers learn.
>
> Early blocks of the encoder still see edges and small details; late blocks see whole objects. HQ-SAM brings the early features back into the mask, at the same 256 × 256 grid as before. The paper measures mBIoU, the IoU in a thin band along the edges.
>
> On the DIS dataset, SAM gets 52.8. With the new token alone, it is 66.0, and with the early and final features too, 70.4. So the token brings most of the gain.

The 44,000 training masks are tiny next to SA-1B's 1.1 billion. But the paper calls them "extremely accurate", taken from six existing datasets. A small set of very exact masks taught what a billion good masks did not.

## Medicine: MedSAM

> [!PAPER] Ma et al. (2024), MedSAM · Abstract · page 1
> [![The MedSAM abstract: a large-scale medical image dataset with 1,570,263 image-mask pairs covering 10 imaging modalities, evaluated on 86 internal validation tasks and 60 external validation tasks](/img/papers/sam/p6-medsam-abstract.png)](/img/papers/sam/p6-medsam-abstract.png)
>
> **What it says:** MedSAM is developed on "1,570,263 image-mask pairs" from "10 imaging modalities". (80% of them are for training, and the rest are for tuning and tests.) The tests cover "86 internal validation tasks and 60 external validation tasks".
>
> **What it means:**
>
> The SAM paper expected domain tools to beat SAM in their domain. MedSAM shows the other path: take SAM and make it a domain tool. The MedSAM paper cites studies that found SAM good on targets with distinct boundaries, and weak on targets with weak boundaries or low contrast. Scans are full of such targets.

> [!DEFINITION] Imaging modality
> A kind of medical picture, made with a different physical method. Examples are CT (X-rays from many angles), MRI (magnetic fields), ultrasound and endoscopy (a camera inside the body). Each looks very different from a phone photo, and from each other.

> [!PAPER] Ma et al. (2024), MedSAM · Methods · page 12
> [![MedSAM methods: the model was initialized with the pre-trained SAM ViT-Base model; the trainable parameters of the image encoder and mask decoder are 89,670,912 and 4,058,340; the bounding box prompt was simulated with a random perturbation of 0-20 pixels](/img/papers/sam/p6-medsam-train.png)](/img/papers/sam/p6-medsam-train.png)
>
> **What it says:** MedSAM starts from "the pre-trained SAM model with the ViT-Base model". The trainable parameters of the image encoder and mask decoder are "89,670,912 and 4,058,340". The box prompt gets "a random perturbation of 0-20 pixels".
>
> **What it means:**
>
> Compare the first number with [our weight count](sam-slow-once-fast-per-click.md): the image encoder of ViT-B has 89,670,912 weights. It is the same network. MedSAM chose the small encoder, and it uses box prompts. Its paper argues that a box gives a less ambiguous target than a point.
>
> The random shift of the box is close to [SAM's own training game](sam-the-training-game.md). There, the noise had a standard deviation of 10% of the side, at most 20 pixels. **Fine-tuning** means to continue the training of a trained model on new data: here, SAM's weights are the start, and medical images teach the rest.

> [!PAPER] Ma et al. (2024), MedSAM · Discussion · page 9
> [![MedSAM limitations: modality imbalance in the training set, and difficulty with vessel-like branching structures, because arteries and veins share the same bounding box](/img/papers/sam/p6-medsam-limits.png)](/img/papers/sam/p6-medsam-limits.png)
>
> **What it says:** MedSAM has its own limits: "modality imbalance in the training set", and difficulty with "vessel-like branching structures", because "arteries and veins share the same bounding box" in eye pictures.
>
> **What it means:**
>
> The second limit is about the prompt. Blood vessels are thin and branch like a tree. A box around one vessel tree is also a box around the other tree, so the prompt is ambiguous. New training data does not remove the doubt in a prompt.

## Concepts: SAM 3

> [!PAPER] Carion et al. (2025), SAM 3 · Abstract · page 1
> [![The SAM 3 abstract: a unified model that detects, segments and tracks objects based on concept prompts, short noun phrases or image exemplars, returning masks for all matching object instances, with a dataset of 4M unique concept labels](/img/papers/sam/p6-sam3-abstract.png)](/img/papers/sam/p6-sam3-abstract.png)
>
> **What it says:** SAM 3 segments objects "based on concept prompts", which are "short noun phrases" such as "yellow school bus", image examples, or both. It returns masks for "all matching object instances". Its data engine produced "4M unique concept labels".
>
> **What it means:**
>
> SAM answers "what is at this point?" SAM 3 answers "where are all the yellow school buses?" One click gives one object. One phrase gives every object that matches it, each with its own mask.
>
> This is the answer to two limits of SAM at once. Text prompts are now a main feature, trained on millions of phrases, not a proof of concept. And "all instances of a concept" is close to the semantic and instance segmentation that SAM could not express with a click. The SAM 3 paper says that it predicts "instance and semantic masks".

> [!DEFINITION] Noun phrase
> A noun with optional words that describe it: "cat", "striped cat", "red apple". SAM 3 accepts short noun phrases, not long sentences. Its paper shows that a multimodal large language model, combined with SAM 3, can handle longer requests.

> [!PAPER] Carion et al. (2025), SAM 3 · Appendix B · page 18
> [![SAM 3 limitations: SAM 3 struggles to generalize to fine-grained out-of-domain concepts such as aircraft types and medical terms; concept generalization is inherently more challenging than the class-agnostic generalization of SAM and SAM 2](/img/papers/sam/p6-sam3-limits.png)](/img/papers/sam/p6-sam3-limits.png)
>
> **What it says:** "SAM 3 struggles to generalize to fine-grained out-of-domain concepts", such as aircraft types and medical terms. Concepts are "inherently more challenging than the class-agnostic generalization" of SAM and SAM 2.
>
> **What it means:**
>
> This closes a circle. SAM never named anything, and that looks like a weakness. Here we see the strength in it: a model that only cuts, with no names, transfers to X-rays and paintings with no training. A model that must find every "Airbus A320" needs more: it must tell one type of aircraft from another. SAM 3 can handle many new phrases, but such special ones stay hard.

## The whole paper on one page

<figure class="fig"><svg viewBox="0 0 800 190" role="img" aria-label="The paper in one picture: the task (Part 2), the model (Part 3), the data engine and SA-1B (Part 4) and the zero-shot experiments (Part 5). The model makes the data, the data trains the model, and the prompt lets one model do many tasks."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="14.0" y="20.0" width="176.0" height="130.0" rx="10"/><text class="t-title" x="102.0" y="46.0" text-anchor="middle">The task</text><text class="t-tick" x="102.0" y="66.0" text-anchor="middle">Part 2</text><text class="t-note" x="102.0" y="92.0" text-anchor="middle">a prompt in,</text><text class="t-note" x="102.0" y="109.0" text-anchor="middle">a valid mask out</text><text class="t-note" x="102.0" y="126.0" text-anchor="middle">(3 masks if ambiguous)</text><line class="edge" x1="192.0" y1="85.0" x2="210.0" y2="85.0" marker-end="url(#ah)"/><rect class="box-on" x="210.0" y="20.0" width="176.0" height="130.0" rx="10"/><text class="t-title" x="298.0" y="46.0" text-anchor="middle">The model</text><text class="t-tick" x="298.0" y="66.0" text-anchor="middle">Part 3</text><text class="t-note" x="298.0" y="92.0" text-anchor="middle">encoder 637 M weights,</text><text class="t-note" x="298.0" y="109.0" text-anchor="middle">once per picture;</text><text class="t-note" x="298.0" y="126.0" text-anchor="middle">decoder 4.06 M, per click</text><line class="edge" x1="388.0" y1="85.0" x2="406.0" y2="85.0" marker-end="url(#ah)"/><rect class="box" x="406.0" y="20.0" width="176.0" height="130.0" rx="10"/><text class="t-title" x="494.0" y="46.0" text-anchor="middle">The data engine</text><text class="t-tick" x="494.0" y="66.0" text-anchor="middle">Part 4</text><text class="t-note" x="494.0" y="92.0" text-anchor="middle">assisted, semi-automatic,</text><text class="t-note" x="494.0" y="109.0" text-anchor="middle">then fully automatic:</text><text class="t-note" x="494.0" y="126.0" text-anchor="middle">11 M pictures, 1.1 B masks</text><line class="edge" x1="584.0" y1="85.0" x2="602.0" y2="85.0" marker-end="url(#ah)"/><rect class="box" x="602.0" y="20.0" width="176.0" height="130.0" rx="10"/><text class="t-title" x="690.0" y="46.0" text-anchor="middle">The experiments</text><text class="t-tick" x="690.0" y="66.0" text-anchor="middle">Part 5</text><text class="t-note" x="690.0" y="92.0" text-anchor="middle">zero-shot, 23 datasets</text><text class="t-note" x="690.0" y="109.0" text-anchor="middle">and 4 other tasks,</text><text class="t-note" x="690.0" y="126.0" text-anchor="middle">no extra training</text><text class="t-tick" x="394.0" y="176.0" text-anchor="middle">The model makes the data; the data trains the model; the prompt lets one model do many tasks.</text></svg><figcaption>The paper in one picture: the task (Part 2), the model (Part 3), the data engine and SA-1B (Part 4) and the zero-shot experiments (Part 5). The model makes the data, the data trains the model, and the prompt lets one model do many tasks.</figcaption></figure>

This picture is the map of the series. [The whole paper on one page](sam-the-whole-paper-on-one-page.md) tells it again from the start, for somebody who has read nothing.

> [!TAKEAWAYS] Key takeaways
> - **SAM 2 adds a memory for video.** One click, and the model follows the object. On photos it is 6 times faster (130.1 against 21.7 frames in a second).
> - **MobileSAM changes only the encoder.** A student with 5.78M weights copies the output of ViT-H, and its encoder needs 8 ms in place of 452 ms.
> - **HQ-SAM adds one output token** and early features for thin parts. On the DIS set, the boundary score rises from 52.8 to 70.4.
> - **MedSAM continues the training** of the small SAM on a set of 1,570,263 pairs of medical pictures and masks.
> - **SAM 3 takes a noun phrase** and finds all matching objects. It pays for the names: it struggles with concepts that it never saw.

## Check yourself

<details>
<summary>MobileSAM reports an mIoU of 0.745. Does that mean 74.5% agreement with human masks?</summary>

No. The reference is the mask of the original SAM. It tells how well the copy follows the teacher, including the mistakes of the teacher.

</details>

<details>
<summary>HQ-SAM learned from 44,000 masks and SAM from 1.1 billion. Why could the small set still help?</summary>

The 44,000 masks are very exact, and only a new token and a few small layers had to learn. Everything else stayed as SAM had learned it.

</details>

<details>
<summary>Why does a model without names travel better to new kinds of pictures?</summary>

To cut, a model needs no meaning of a word. To find "every Airbus A320", it must know how this type differs from others, and a new field brings new fine differences.

</details>

## Try it yourself

Choose the limit that would hurt most in your own use of SAM. Then name the block that you would change: the image encoder, the prompt encoder, the decoder or the data. Which of the five papers changed the same block? Last, describe one test that would show if your change helped.

**Next:** [The whole paper on one page](sam-the-whole-paper-on-one-page.md) is a good last stop, and a good page to send to a friend.

<details>
<summary>Run it yourself</summary>

The script [`code/papers/sam/sam_part6.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/sam/sam_part6.py) runs ViT-H and ViT-B on the bicycle photo, which it downloads from COCO. It draws the spoked wheel and the edge with teeth. It counts the islands in 512 masks per model, measures the soft band at the tyre edge and compares the two models. Our own numbers are in `results/part6.json` and `results/part6_stdout.txt`. The numbers of the later papers come from those papers. We ran it on a laptop GPU (Apple MPS); no timing numbers are used, because other jobs ran at the same time.

```bash
pip install torch transformers datasets pillow scipy
python sam_part6.py        # uses facebook/sam-vit-huge and facebook/sam-vit-base
```

<figure><img src="/img/papers/sam/part6-run.png" alt="Terminal output of sam_part6.py: the weights of the two models, the bicycle masks, the table of the drawn wheel with spoke recall and gap fill for each width, and the counts of stray pieces" loading="lazy" /><figcaption>The first part of the output of sam_part6.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[Segment Anything](https://arxiv.org/abs/2304.02643) (ICCV 2023) · [code and weights](https://github.com/facebookresearch/segment-anything) · [SAM 2](https://arxiv.org/abs/2408.00714) · [MobileSAM](https://arxiv.org/abs/2306.14289) · [HQ-SAM](https://arxiv.org/abs/2306.01567) · [MedSAM](https://arxiv.org/abs/2304.12306) · [SAM 3](https://arxiv.org/abs/2511.16719) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/sam)


---
title: "One Model, Many Jobs"
description: "A power socket does not know the lamp. SAM does not know the job: any program that can make a point or a box can use it. We shake a detector box until SAM fails, and see which jobs need a partner."
part: 2.3
covers: "§2 (Zero-shot transfer, Related tasks, Discussion)"
date: 2026-10-17
tags: [sam, segmentation, prompts, ambiguity, computer-vision]
---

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

<figure class="fig"><svg viewBox="0 0 760 250" role="img" aria-label="Mean IoU with the tight-box mask for noisy boxes: 0.995 with the training noise, 0.889, 0.514 and 0.225 with larger noise."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Noisy boxes around the right cat: mean IoU with the tight-box mask (30 boxes each)</text><line class="grid" x1="250.0" y1="44.0" x2="250.0" y2="220.0"/><text class="t-muted" x="250.0" y="236.0" text-anchor="middle">0.0</text><line class="grid" x1="415.0" y1="44.0" x2="415.0" y2="220.0"/><text class="t-muted" x="415.0" y="236.0" text-anchor="middle">0.5</text><line class="grid" x1="580.0" y1="44.0" x2="580.0" y2="220.0"/><text class="t-muted" x="580.0" y="236.0" text-anchor="middle">1.0</text><text class="t-tick t-strong" x="240.0" y="65.0" text-anchor="end">10%, max 20 px (training)</text><text class="t-muted" x="240.0" y="81.0" text-anchor="end">corners move 16 px on average</text><g class="mark"><title>10%, max 20 px (training): mean IoU 0.995, worst 0.970</title><rect class="s3" x="250" y="54" width="328.2" height="22" rx="3"/></g><text class="t-val" x="586.2" y="70.0" text-anchor="start">0.995  (30/30 above 0.9)</text><text class="t-tick" x="240.0" y="109.0" text-anchor="end">10%, no limit</text><text class="t-muted" x="240.0" y="125.0" text-anchor="end">corners move 25 px on average</text><g class="mark"><title>10%, no limit: mean IoU 0.889, worst 0.000</title><rect class="s1" x="250" y="98" width="293.4" height="22" rx="3"/></g><text class="t-val" x="551.4" y="114.0" text-anchor="start">0.889  (22/30 above 0.9)</text><text class="t-tick" x="240.0" y="153.0" text-anchor="end">20%, no limit</text><text class="t-muted" x="240.0" y="169.0" text-anchor="end">corners move 50 px on average</text><g class="mark"><title>20%, no limit: mean IoU 0.514, worst 0.000</title><rect class="s1" x="250" y="142" width="169.5" height="22" rx="3"/></g><text class="t-val" x="427.5" y="158.0" text-anchor="start">0.514  (8/30 above 0.9)</text><text class="t-tick" x="240.0" y="197.0" text-anchor="end">40%, no limit</text><text class="t-muted" x="240.0" y="213.0" text-anchor="end">corners move 101 px on average</text><g class="mark"><title>40%, no limit: mean IoU 0.225, worst 0.000</title><rect class="s1" x="250" y="186" width="74.2" height="22" rx="3"/></g><text class="t-val" x="332.2" y="202.0" text-anchor="start">0.225  (3/30 above 0.9)</text></svg><figcaption>Noisy boxes around the right cat. With noise as in training, the masks hardly change (mean IoU 0.995). With larger noise, the boxes cut off parts of the cat or become very loose, and the mean IoU falls to 0.889, 0.514 and 0.225.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 234" role="img" aria-label="Left: a multi-task model learns a fixed set of tasks and is tested on the same tasks. Right: one promptable model becomes a part of different systems: a detector gives boxes for instance masks, a grid of points gives object proposals and edges, a person gives clicks."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Multi-task model</text><text class="t-title" x="400.0" y="24.0" text-anchor="start">Promptable model, used as a component</text><rect class="box-1" x="20.0" y="44.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="64.0" text-anchor="middle">semantic</text><line class="edge" x1="134.0" y1="59.0" x2="170.0" y2="100.0" marker-end="url(#ah)"/><line class="edge" x1="290.0" y1="100.0" x2="326.0" y2="59.0" marker-end="url(#ah)"/><rect class="box-1" x="330.0" y="44.0" width="50.0" height="30.0" rx="6"/><text class="t-tick" x="355.0" y="64.0" text-anchor="middle">sema.</text><rect class="box-1" x="20.0" y="84.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="104.0" text-anchor="middle">instance</text><line class="edge" x1="134.0" y1="99.0" x2="170.0" y2="100.0" marker-end="url(#ah)"/><line class="edge" x1="290.0" y1="100.0" x2="326.0" y2="99.0" marker-end="url(#ah)"/><rect class="box-1" x="330.0" y="84.0" width="50.0" height="30.0" rx="6"/><text class="t-tick" x="355.0" y="104.0" text-anchor="middle">inst.</text><rect class="box-1" x="20.0" y="124.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="75.0" y="144.0" text-anchor="middle">panoptic</text><line class="edge" x1="134.0" y1="139.0" x2="170.0" y2="100.0" marker-end="url(#ah)"/><line class="edge" x1="290.0" y1="100.0" x2="326.0" y2="139.0" marker-end="url(#ah)"/><rect class="box-1" x="330.0" y="124.0" width="50.0" height="30.0" rx="6"/><text class="t-tick" x="355.0" y="144.0" text-anchor="middle">pano.</text><rect class="box-on" x="174.0" y="70.0" width="112.0" height="60.0" rx="8"/><text class="t-note" x="230.0" y="96.0" text-anchor="middle">one model</text><text class="t-tick" x="230.0" y="114.0" text-anchor="middle">3 fixed tasks</text><text class="t-muted" x="20.0" y="184.0" text-anchor="start">train: these 3 tasks</text><text class="t-muted" x="250.0" y="184.0" text-anchor="start">test: the same 3</text><rect class="box-2" x="400.0" y="44.0" width="124.0" height="28.0" rx="6"/><text class="t-tick" x="462.0" y="63.0" text-anchor="middle">detector</text><line class="edge" x1="528.0" y1="58.0" x2="566.0" y2="58.0" marker-end="url(#ah)"/><text class="t-muted" x="547.0" y="49.0" text-anchor="middle">boxes</text><rect class="box-on" x="570.0" y="44.0" width="54.0" height="28.0" rx="6"/><text class="t-tick" x="597.0" y="63.0" text-anchor="middle">SAM</text><line class="edge" x1="628.0" y1="58.0" x2="650.0" y2="58.0" marker-end="url(#ah)"/><text class="t-tick" x="654.0" y="63.0" text-anchor="start">instance masks</text><rect class="box-2" x="400.0" y="80.0" width="124.0" height="28.0" rx="6"/><text class="t-tick" x="462.0" y="99.0" text-anchor="middle">grid of points</text><line class="edge" x1="528.0" y1="94.0" x2="566.0" y2="94.0" marker-end="url(#ah)"/><text class="t-muted" x="547.0" y="85.0" text-anchor="middle">points</text><rect class="box-on" x="570.0" y="80.0" width="54.0" height="28.0" rx="6"/><text class="t-tick" x="597.0" y="99.0" text-anchor="middle">SAM</text><line class="edge" x1="628.0" y1="94.0" x2="650.0" y2="94.0" marker-end="url(#ah)"/><text class="t-tick" x="654.0" y="99.0" text-anchor="start">object proposals</text><rect class="box-2" x="400.0" y="116.0" width="124.0" height="28.0" rx="6"/><text class="t-tick" x="462.0" y="135.0" text-anchor="middle">grid + edge filter</text><line class="edge" x1="528.0" y1="130.0" x2="566.0" y2="130.0" marker-end="url(#ah)"/><text class="t-muted" x="547.0" y="121.0" text-anchor="middle">points</text><rect class="box-on" x="570.0" y="116.0" width="54.0" height="28.0" rx="6"/><text class="t-tick" x="597.0" y="135.0" text-anchor="middle">SAM</text><line class="edge" x1="628.0" y1="130.0" x2="650.0" y2="130.0" marker-end="url(#ah)"/><text class="t-tick" x="654.0" y="135.0" text-anchor="start">edges</text><rect class="box-2" x="400.0" y="152.0" width="124.0" height="28.0" rx="6"/><text class="t-tick" x="462.0" y="171.0" text-anchor="middle">a person</text><line class="edge" x1="528.0" y1="166.0" x2="566.0" y2="166.0" marker-end="url(#ah)"/><text class="t-muted" x="547.0" y="157.0" text-anchor="middle">clicks</text><rect class="box-on" x="570.0" y="152.0" width="54.0" height="28.0" rx="6"/><text class="t-tick" x="597.0" y="171.0" text-anchor="middle">SAM</text><line class="edge" x1="628.0" y1="166.0" x2="650.0" y2="166.0" marker-end="url(#ah)"/><text class="t-tick" x="654.0" y="171.0" text-anchor="start">interactive masks</text><text class="t-muted" x="400.0" y="202.0" text-anchor="start">train: one task (prompt → valid mask)</text><text class="t-muted" x="400.0" y="220.0" text-anchor="start">test: new tasks, by what you connect to it</text></svg><figcaption>Left: a multi-task model learns three fixed tasks and is tested on the same three. Right: SAM learns one task, and each new task comes from the part that makes its prompts: a detector, a grid of points or a person.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 236" role="img" aria-label="Two examples of composition. CLIP is one block inside the DALL·E image generator. SAM is one block inside a cat instance segmenter, after a cat detector that gives the boxes."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Composition: a foundation model as one block of a larger system</text><rect class="box-1" x="20.0" y="46.0" width="140.0" height="46.0" rx="8"/><text class="t-note" x="90.0" y="74.0" text-anchor="middle">text</text><line class="edge" x1="164.0" y1="69.0" x2="196.0" y2="69.0" marker-end="url(#ah)"/><rect class="box-ghost" x="200.0" y="40.0" width="330.0" height="58.0" rx="10"/><text class="t-tick" x="212.0" y="58.0" text-anchor="start">DALL·E (an image generator)</text><rect class="box-on" x="300.0" y="62.0" width="90.0" height="30.0" rx="6"/><text class="t-note" x="345.0" y="82.0" text-anchor="middle">CLIP</text><text class="t-muted" x="400.0" y="82.0" text-anchor="start">ranks the pictures</text><line class="edge" x1="534.0" y1="69.0" x2="566.0" y2="69.0" marker-end="url(#ah)"/><rect class="box-3" x="570.0" y="46.0" width="170.0" height="46.0" rx="8"/><text class="t-note" x="655.0" y="74.0" text-anchor="middle">pictures</text><rect class="box-1" x="20.0" y="136.0" width="140.0" height="46.0" rx="8"/><text class="t-note" x="90.0" y="164.0" text-anchor="middle">photo</text><line class="edge" x1="164.0" y1="159.0" x2="196.0" y2="159.0" marker-end="url(#ah)"/><rect class="box-ghost" x="200.0" y="124.0" width="330.0" height="70.0" rx="10"/><text class="t-tick" x="212.0" y="142.0" text-anchor="start">a cat instance segmenter</text><rect class="box-2" x="212.0" y="152.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="267.0" y="172.0" text-anchor="middle">cat detector</text><line class="edge" x1="326.0" y1="167.0" x2="360.0" y2="167.0" marker-end="url(#ah)"/><text class="t-muted" x="343.0" y="157.0" text-anchor="middle">box</text><rect class="box-on" x="364.0" y="152.0" width="70.0" height="30.0" rx="6"/><text class="t-note" x="399.0" y="172.0" text-anchor="middle">SAM</text><line class="edge" x1="534.0" y1="159.0" x2="566.0" y2="159.0" marker-end="url(#ah)"/><rect class="box-3" x="570.0" y="136.0" width="170.0" height="46.0" rx="8"/><text class="t-note" x="655.0" y="164.0" text-anchor="middle">one mask per cat</text><text class="t-muted" x="20.0" y="222.0" text-anchor="start">Neither block was trained for the whole system. The prompt is the connection between them.</text></svg><figcaption>Two examples of composition. CLIP is one block in the DALL·E image generator: it ranks the candidate pictures. SAM is one block in a cat instance segmenter: a cat detector gives the boxes, and SAM gives one mask for each box.</figcaption></figure>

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


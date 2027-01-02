---
title: "Slow Once, Fast for Each Click"
description: "SAM needs three seconds to read a photo and 17.5 milliseconds to answer a click. We measure both, count the weights and work out what one click really costs."
part: 1.4
covers: "§1 (Model)"
date: 2026-10-15
tags: [sam, segmentation, foundation-models, computer-vision]
---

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

<figure class="fig"><svg viewBox="0 0 760 222" role="img" aria-label="The image encoder holds 95.7 to 99.4 percent of the weights; the mask decoder has 4.06 million and the prompt encoder only 6,476."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Weights in each part of SAM (bar length = number of weights)</text><text class="t-tick" x="100.0" y="70.0" text-anchor="end">SAM ViT-B</text><g class="mark"><title>SAM ViT-B image encoder: 89,670,912</title><rect class="s2" x="110" y="56" width="55.9" height="22" rx="3"/></g><g class="mark"><title>SAM ViT-B mask decoder: 4,058,340</title><rect class="s3" x="166.9" y="56" width="2.5" height="22" rx="3"/></g><text class="t-val" x="176.5" y="72.0" text-anchor="start">93.7M in total; encoder 95.7%</text><text class="t-tick" x="100.0" y="118.0" text-anchor="end">SAM ViT-L</text><g class="mark"><title>SAM ViT-L image encoder: 308,278,272</title><rect class="s2" x="110" y="104" width="192.3" height="22" rx="3"/></g><g class="mark"><title>SAM ViT-L mask decoder: 4,058,340</title><rect class="s3" x="303.3" y="104" width="2.5" height="22" rx="3"/></g><text class="t-val" x="312.9" y="120.0" text-anchor="start">312.3M in total; encoder 98.7%</text><text class="t-tick" x="100.0" y="166.0" text-anchor="end">SAM ViT-H</text><g class="mark"><title>SAM ViT-H image encoder: 637,026,048</title><rect class="s2" x="110" y="152" width="397.5" height="22" rx="3"/></g><g class="mark"><title>SAM ViT-H mask decoder: 4,058,340</title><rect class="s3" x="508.5" y="152" width="2.5" height="22" rx="3"/></g><text class="t-val" x="518.0" y="168.0" text-anchor="start">641.1M in total; encoder 99.4%</text><rect class="s2" x="110" y="199" width="10" height="10" rx="2"/><text class="t-tick" x="126.0" y="208.0" text-anchor="start">image encoder</text><rect class="s3" x="241.60000000000002" y="199" width="10" height="10" rx="2"/><text class="t-tick" x="257.6" y="208.0" text-anchor="start">mask decoder (4.06M)</text><rect class="s1" x="423.6" y="199" width="10" height="10" rx="2"/><text class="t-tick" x="439.6" y="208.0" text-anchor="start">prompt encoder: 6,476 weights, too small to see</text></svg><figcaption>The image encoder holds 95.7% (ViT-B) to 99.4% (ViT-H) of all weights. The mask decoder has 4.06 million weights and the prompt encoder has only 6,476. The three models differ only in the image encoder.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 224" role="img" aria-label="Time per prompt when one image embedding is reused for 1, 10 and 100 prompts: about 3,087, 324 and 48 milliseconds."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Milliseconds per prompt, ViT-H (log scale)</text><line class="grid" x1="170.0" y1="44.0" x2="170.0" y2="170.0"/><text class="t-muted" x="170.0" y="186.0" text-anchor="middle">10 ms</text><line class="grid" x1="256.1" y1="44.0" x2="256.1" y2="170.0"/><text class="t-muted" x="256.1" y="186.0" text-anchor="middle">30 ms</text><line class="grid" x1="350.5" y1="44.0" x2="350.5" y2="170.0"/><text class="t-muted" x="350.5" y="186.0" text-anchor="middle">100 ms</text><line class="grid" x1="436.7" y1="44.0" x2="436.7" y2="170.0"/><text class="t-muted" x="436.7" y="186.0" text-anchor="middle">300 ms</text><line class="grid" x1="531.1" y1="44.0" x2="531.1" y2="170.0"/><text class="t-muted" x="531.1" y="186.0" text-anchor="middle">1,000 ms</text><line class="grid" x1="617.2" y1="44.0" x2="617.2" y2="170.0"/><text class="t-muted" x="617.2" y="186.0" text-anchor="middle">3,000 ms</text><text class="t-tick" x="160.0" y="72.0" text-anchor="end">1 prompt per picture</text><g class="mark"><title>1 prompt: 3086.9 ms per prompt</title><rect class="s2" x="170" y="58" width="449.0" height="20" rx="3"/></g><text class="t-val" x="627.0" y="73.0" text-anchor="start">3,086.9 ms</text><text class="t-tick" x="160.0" y="112.0" text-anchor="end">10 prompts per picture</text><g class="mark"><title>10 prompts: 324.4 ms per prompt</title><rect class="s2" x="170" y="98" width="272.8" height="20" rx="3"/></g><text class="t-val" x="450.8" y="113.0" text-anchor="start">324.4 ms</text><text class="t-tick" x="160.0" y="152.0" text-anchor="end">100 prompts per picture</text><g class="mark"><title>100 prompts: 48.2 ms per prompt</title><rect class="s2" x="170" y="138" width="123.3" height="20" rx="3"/></g><text class="t-val" x="301.3" y="153.0" text-anchor="start">48.2 ms</text><line class="edge-on" x1="296.2" y1="36.0" x2="296.2" y2="172.0"/><text class="t-on" x="302.2" y="36.0" text-anchor="start">the paper's ~50 ms</text><text class="t-muted" x="20.0" y="212.0" text-anchor="start">(encoder 3,069 ms on the GPU, once) / k  +  decoder 17.5 ms on the CPU, per prompt</text></svg><figcaption>Time for each prompt when one image embedding is reused for 1, 10 and 100 prompts on our computer: about 3,087, 324 and 48 milliseconds. The encoder time is shared; the decoder time stays at 17.5 ms.</figcaption></figure>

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


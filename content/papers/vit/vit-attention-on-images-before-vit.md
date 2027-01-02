---
title: "Attention on Images Before ViT"
description: "Section 2 of the paper: local, sparse and axial attention, 2×2 patches, attention on top of a CNN, and a GPT that reads pixels. What each one gave up, and what was really new in ViT."
part: 1.4
covers: "§2"
date: 2026-10-06
tags: [vit, vision-transformer, transformers, computer-vision]
---

A meeting of 10 people is easy: 100 pairs, and everybody can hear everybody. A meeting of 50,176 people, one for each pixel of a small photo, has 2.5 billion pairs. Before ViT, several teams had put attention on pictures, and each had to cut that number down. How did they do it, and what did each of them give up?

This page reads Section 2, the related work. At the end you can say what was old in ViT and what was new.

## Related work: attention on images before ViT {§2}

> [!PAPER] · §2
> [![The first paragraph of Section 2: Transformers were proposed by Vaswani et al. (2017) for machine translation and have since become the state of the art method in many NLP tasks. Large Transformer-based models are often pre-trained on large corpora and then fine-tuned: BERT uses a denoising self-supervised pre-training task, while the GPT line of work uses language modeling as its pre-training task](/img/papers/vit/p2-related-transformers.png)](/img/papers/vit/p2-related-transformers.png)
>
> **What it says:** Transformers "were proposed by Vaswani et al. (2017) for machine translation" and are now the standard in language. Big ones are pre-trained and then fine-tuned: BERT with "a denoising self-supervised pre-training task" (hide words, predict them), the GPT line with "language modeling" (predict the next word).
>
> **What it means:**
>
> Related Work opens with language, not pictures, because language is where the recipe comes from. A plain Transformer is pre-trained on a lot of data, then fine-tuned for each task. BERT and GPT play different games in pre-training: fill in hidden words, or guess the next one. (GPT also hides the later words from each word.)
>
> This is the recipe ViT wants to copy for images. The whole paper asks one question: does the recipe survive the move from words to pixels?

> [!PAPER] · §2
> [![The second paragraph of Section 2: naive application of self-attention to images would require that each pixel attends to every other pixel, with quadratic cost in the number of pixels. Parmar et al. applied self-attention only in local neighborhoods for each query pixel; such local blocks can completely replace convolutions (Hu, Ramachandran, Zhao); Sparse Transformers (Child et al.) employ scalable approximations; attention in blocks of varying sizes (Weissenborn) or only along individual axes (Ho, Wang); these require complex engineering to be implemented efficiently on hardware accelerators](/img/papers/vit/p2-related-approx.png)](/img/papers/vit/p2-related-approx.png)
>
> **What it says:** attention over pixels means "each pixel attends to every other pixel", which has "quadratic cost in the number of pixels" and "does not scale to realistic input sizes". So people approximated: attention "only in local neighborhoods for each query pixel" (Parmar et al., 2018), local attention blocks that "can completely replace convolutions" (Hu et al., 2019; Ramachandran et al., 2019; Zhao et al., 2020), "Sparse Transformers" (Child et al., 2019), attention "in blocks of varying sizes" (Weissenborn et al., 2019) or "only along individual axes" (Ho et al., 2019; Wang et al., 2020a). All of them work, but "require complex engineering to be implemented efficiently on hardware accelerators".
>
> **What it means:**
>
> Picture a meeting where every person must talk to every other person. With 10 people that is 100 talks; with 50,176 people (the pixels of a 224×224 picture) it is about 2.5 billion. Every method in this paragraph cuts the talks: neighbours only, rows and columns only, or fixed patterns.
>
> The last sentence is the real argument. Each shortcut is a custom attention pattern, and custom patterns need custom code to run fast on GPUs and TPUs. ViT solves the problem another way. It does not make attention cheaper; it makes the sequence shorter (196 patches instead of 50,176 pixels), so plain attention is affordable.

> [!DEFINITION] Global and local
> A **global** step lets every position see every other position at once, as plain attention does. A **local** step lets each position see only a neighbourhood, as a convolution does. Global is freer. Local is cheaper, and it assumes that near things matter most.

> [!DEFINITION] Sparse and axial attention
> In **sparse** attention, each token looks at a chosen subset of the tokens, by a fixed pattern. **Axial** attention is the version for grids. A pixel looks along its row, and in the next layer along its column. Two cheap passes cover the whole picture.

How much does each pattern save? Take a grid of 64×64 = 4,096 tokens:

| Pattern | Each token looks at | Pairs in all |
|---|---|---|
| all tokens | 4,096 | 16,777,216 |
| its row, then its column | 64 + 64 = 128 | 524,288 |
| a window of 7×7 around it | 49 | about 200,000 |

The savings are large. The price is a pattern that somebody must design, and write special code for.

Two of these ideas are worth seeing in their own papers. First the Image Transformer, which went local:

> [!PAPER] Parmar et al. (2018), Image Transformer · Abstract
> [![The abstract of the Image Transformer: by restricting the self-attention mechanism to attend to local neighborhoods we significantly increase the size of images the model can process in practice, despite maintaining significantly larger receptive fields per layer than typical convolutional neural networks](/img/papers/vit/p2-ext-parmar.png)](/img/papers/vit/p2-ext-parmar.png)
>
> **What it says:** "By restricting the self-attention mechanism to attend to local neighborhoods we significantly increase the size of images the model can process in practice", while still seeing more than a convolution does.
>
> **What it means:**
>
> The Image Transformer is the paper that ViT cites for "self-attention only in local neighborhoods". Its goal was different: it generated images pixel by pixel, and did not classify them.
>
> Its abstract shows the trade that every method in the paragraph makes. Give up global attention, and you can afford larger images. ViT makes the opposite trade: it keeps global attention and gives up single pixels as tokens.

And here are the patterns of the Sparse Transformer:

> [!PAPER] Child et al. (2019), Generating Long Sequences with Sparse Transformers · Figure 3
> [![Figure 3 of the Sparse Transformer paper: three connectivity patterns for a 6 by 6 image. (a) full attention of a standard Transformer, (b) strided sparse attention where a position attends to its row and to every k-th position, (c) fixed sparse attention where positions attend within blocks and to summary positions; the bottom row shows each pattern as a connectivity matrix](/img/papers/vit/p2-ext-child-fig3.png)](/img/papers/vit/p2-ext-child-fig3.png)
>
> **What it says:** in (a) every output can see every input (the full lower triangle of the matrix). In (b) and (c) only the coloured cells are computed: a row, a column stride, a block. The patterns are chosen so that a few layers together still connect everything.
>
> **What it means:**
>
> The figure compares full attention with "two 2d factorized attention schemes" on a tiny 6×6 image. Each grid in the bottom row is an attention matrix: a coloured cell means "this output may look at this input".
>
> These pictures make "scalable approximations to global self-attention" concrete. It means deleting most cells of the attention matrix by hand, with a pattern that a person designs. ViT deletes nothing. Its matrix is a full square of 197×197, without even the empty upper half of (a).

## The closest relative: patches of 2×2

> [!PAPER] · §2
> [![The third paragraph of Section 2: most related to ours is the model of Cordonnier et al. (2020), which extracts patches of size 2 by 2 from the input image and applies full self-attention on top. This model is very similar to ViT, but our work goes further to demonstrate that large scale pre-training makes vanilla transformers competitive with state-of-the-art CNNs. Cordonnier et al. use a small patch size of 2 by 2 pixels, which makes the model applicable only to small-resolution images](/img/papers/vit/p2-related-cordonnier.png)](/img/papers/vit/p2-related-cordonnier.png)
>
> **What it says:** Cordonnier et al. (2020) "extracts patches of size 2 × 2 from the input image and applies full self-attention on top". "This model is very similar to ViT." The differences the authors claim: ViT shows that "large scale pre-training makes vanilla transformers competitive with (or even better than) state-of-the-art CNNs", and 2×2 patches make the earlier model "applicable only to small-resolution images", while 16×16 patches handle "medium-resolution images as well".
>
> **What it means:**
>
> This is the honest answer to "was the idea new?". No: cutting a picture into patches and running full attention on top already existed.
>
> What was new is the scale, of both the patches and the data. Patches of 2×2 pixels keep the sequence long, so the earlier model could only handle small pictures. Patches of 16×16 make medium-sized pictures affordable, and huge pre-training sets make the plain Transformer competitive. The result that followed is the real contribution.

The Cordonnier paper is about another question. It proves that attention *can* do what a convolution does. Its 2×2 step is a detail of the experiments:

> [!PAPER] Cordonnier, Loukas and Jaggi (2020), On the Relationship between Self-Attention and Convolutional Layers · Abstract
> [![The abstract of Cordonnier et al.: this work provides evidence that attention layers can perform convolution and indeed they often learn to do so in practice. Specifically, we prove that a multi-head self-attention layer with sufficient number of heads is at least as expressive as any convolutional layer](/img/papers/vit/p2-ext-cordonnier-abs.png)](/img/papers/vit/p2-ext-cordonnier-abs.png)
> [![The experimental setup of Cordonnier et al.: in all experiments, we use a 2 by 2 invertible down-sampling on the input to reduce the size of the image, since the attention coefficient tensors scale quadratically with the size of the input image and full attention cannot be applied to bigger images](/img/papers/vit/p2-ext-cordonnier-2x2.png)](/img/papers/vit/p2-ext-cordonnier-2x2.png)
>
> **What it says:** they "prove that a multi-head self-attention layer with sufficient number of heads is at least as expressive as any convolutional layer". In the experiments "we use a 2 × 2 invertible down-sampling on the input", because the attention tensors "scale quadratically with the size of the input image" and "full attention cannot be applied to bigger images".
>
> **What it means:**
>
> The two crops come from the abstract and from the experiments on CIFAR-10, whose pictures are only 32×32 pixels. The 2×2 groups of the experiments are the "patches" that the ViT paper refers to.
>
> Count the tokens. A 32×32 picture in 2×2 groups gives 256 tokens. A 224×224 picture would give 12,544, far too many for full attention. ViT's 16×16 patches give 196 at 224×224. It is the same idea with patches eight times as wide. It also serves a different question: what attention *can* do, against what it does at scale.

## Attention on top of a CNN

> [!PAPER] · §2
> [![The fourth paragraph of Section 2: there has also been a lot of interest in combining convolutional neural networks with forms of self-attention, by augmenting feature maps for image classification (Bello et al.) or by further processing the output of a CNN using self-attention, for object detection (Hu et al., Carion et al.), video processing (Wang et al., Sun et al.), image classification (Wu et al.), unsupervised object discovery (Locatello et al.) or unified text-vision tasks (Chen et al., Lu et al., Li et al.)](/img/papers/vit/p2-related-cnn-attn.png)](/img/papers/vit/p2-related-cnn-attn.png)
>
> **What it says:** people have combined CNNs "with forms of self-attention", either "by augmenting feature maps" inside the CNN (Bello et al., 2019) or "by further processing the output of a CNN using self-attention". The second kind covers object detection (relation networks; DETR), video (non-local networks; VideoBERT), classification (Visual Transformers), object discovery (slot attention) and joint text-and-image models (UNITER, ViLBERT, VisualBERT).
>
> **What it means:**
>
> In all these models the CNN does the seeing and attention does the reasoning on top. Attention is an add-on to the CNN, not a replacement for it.
>
> ViT's "hybrid" model, defined at the end of Section 3.1, is exactly this kind of design. The paper builds it so that it can test the add-on design against the pure Transformer, with everything else the same.

> [!DEFINITION] Feature map
> The output of a convolutional layer: a grid of places, each holding a vector. A ResNet can turn a 224×224×3 picture into a 14×14×1024 feature map. That is 196 places with 1,024 numbers each.

## A GPT that reads pixels

> [!PAPER] · §2
> [![The fifth paragraph of Section 2: another recent related model is image GPT (iGPT), which applies Transformers to image pixels after reducing image resolution and color space. The model is trained in an unsupervised fashion as a generative model, and the resulting representation can then be fine-tuned or probed linearly for classification performance, achieving a maximal accuracy of 72% on ImageNet](/img/papers/vit/p2-related-igpt.png)](/img/papers/vit/p2-related-igpt.png)
>
> **What it says:** iGPT "applies Transformers to image pixels after reducing image resolution and color space". It is trained "as a generative model" (predict the next pixel), and its representation "can then be fine-tuned or probed linearly", reaching "a maximal accuracy of 72% on ImageNet".
>
> **What it means:**
>
> iGPT ran a large Transformer on pixels, and then tested it on classification. It shows the other way to shorten the sequence. It shrinks the picture (to 32×32 or 64×64) and squashes the colours into 512 values, so that one pixel is one token.
>
> It reached 72% on ImageNet. The best CNNs had 85% to 88%, but they learned with labels or extra pictures. So the lost detail is only one possible reason for the gap. ViT keeps the resolution and shortens the sequence by cutting it into patches.

> [!DEFINITION] Generative model and linear probe
> A **generative** model is trained to produce the data itself, such as the next pixel after the ones before. No labels are needed. A **linear probe** then tests what it has learned. Freeze the model, and train only one linear layer on its output vectors.

## More pictures, not a new layer

> [!PAPER] · §2
> [![The last paragraph of Section 2: our work adds to the increasing collection of papers that explore image recognition at larger scales than the standard ImageNet dataset. Additional data sources allow state-of-the-art results (Mahajan et al., Touvron et al., Xie et al.). Sun et al. (2017) study how CNN performance scales with dataset size, and Kolesnikov et al. (2020) and Djolonga et al. (2020) explore CNN transfer learning from ImageNet-21k and JFT-300M. We focus on these two latter datasets as well, but train Transformers instead of ResNet-based models](/img/papers/vit/p2-related-scale.png)](/img/papers/vit/p2-related-scale.png)
>
> **What it says:** the paper "adds to the increasing collection of papers that explore image recognition at larger scales than the standard ImageNet dataset": Mahajan et al. (2018, Instagram hashtags), Touvron et al. (2019), Xie et al. (2020, Noisy Student). Sun et al. (2017) studied "how CNN performance scales with dataset size"; Kolesnikov et al. (2020, Big Transfer) and Djolonga et al. (2020) studied transfer from "ImageNet-21k and JFT-300M". ViT uses "these two latter datasets as well, but train[s] Transformers instead of ResNet-based models".
>
> **What it means:**
>
> The closing paragraph places ViT in the "more data" line of work, not in the "new attention" line. Its idea is not a clever new layer. Its idea is a plain design fed with far more pictures.
>
> This tells you how to read [the results](part-4-results.md). The comparison that matters to the authors is with Big Transfer, ResNets by several of the same authors, trained on the same pictures. So the data is not the reason for a difference. The design may be, but the optimizer and the training schedule differ too. [The scaling study](part-5-scaling-and-inside-vit.md) uses one recipe for all.

<figure class="fig"><svg viewBox="0 0 760 340" role="img" aria-label="Map of the related work in Section 2: five earlier ways of putting attention on images (local attention, sparse and axial attention, small 2 by 2 patches, CNN plus attention, iGPT on pixels) and ViT below them, which uses 16 by 16 patches, full attention and the standard encoder with large-scale pre-training."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="150.0" y="14.0" width="460.0" height="40.0" rx="10"/><text class="t-note" x="380.0" y="39.0" text-anchor="middle">Full self-attention over pixels: cost grows with (number of pixels)²</text><rect class="box" x="4.0" y="90.0" width="144.0" height="128.0" rx="10"/><text class="t-note" x="76.0" y="110.0" text-anchor="middle">Local attention</text><text class="t-tick" x="12.0" y="130.0" text-anchor="start">Parmar 2018 (Image</text><text class="t-tick" x="12.0" y="145.0" text-anchor="start">Transformer): each</text><text class="t-tick" x="12.0" y="160.0" text-anchor="start">pixel attends to a</text><text class="t-tick" x="12.0" y="175.0" text-anchor="start">neighbourhood.</text><text class="t-tick" x="12.0" y="190.0" text-anchor="start">Hu, Ramachandran,</text><text class="t-tick" x="12.0" y="205.0" text-anchor="start">Zhao: replace convs</text><line class="edge" x1="380.0" y1="54.0" x2="76.0" y2="88.0" marker-end="url(#ah)"/><rect class="box" x="156.0" y="90.0" width="144.0" height="128.0" rx="10"/><text class="t-note" x="228.0" y="110.0" text-anchor="middle">Sparse and axial</text><text class="t-tick" x="164.0" y="130.0" text-anchor="start">Child 2019 (Sparse</text><text class="t-tick" x="164.0" y="145.0" text-anchor="start">Transformers);</text><text class="t-tick" x="164.0" y="160.0" text-anchor="start">Weissenborn 2019</text><text class="t-tick" x="164.0" y="175.0" text-anchor="start">(blocks); Ho 2019,</text><text class="t-tick" x="164.0" y="190.0" text-anchor="start">Wang 2020a: one</text><text class="t-tick" x="164.0" y="205.0" text-anchor="start">axis at a time</text><line class="edge" x1="380.0" y1="54.0" x2="228.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-on" x="308.0" y="90.0" width="144.0" height="128.0" rx="10"/><text class="t-note" x="380.0" y="110.0" text-anchor="middle">Small patches</text><text class="t-tick" x="316.0" y="130.0" text-anchor="start">Cordonnier 2020:</text><text class="t-tick" x="316.0" y="145.0" text-anchor="start">2×2 patches, full</text><text class="t-tick" x="316.0" y="160.0" text-anchor="start">attention on top.</text><text class="t-tick" x="316.0" y="175.0" text-anchor="start">Small images only.</text><text class="t-tick" x="316.0" y="190.0" text-anchor="start">Closest to ViT.</text><text class="t-tick" x="316.0" y="205.0" text-anchor="start"></text><line class="edge" x1="380.0" y1="54.0" x2="380.0" y2="88.0" marker-end="url(#ah)"/><rect class="box" x="460.0" y="90.0" width="144.0" height="128.0" rx="10"/><text class="t-note" x="532.0" y="110.0" text-anchor="middle">CNN + attention</text><text class="t-tick" x="468.0" y="130.0" text-anchor="start">Bello 2019; Hu 2018;</text><text class="t-tick" x="468.0" y="145.0" text-anchor="start">Carion 2020 (DETR);</text><text class="t-tick" x="468.0" y="160.0" text-anchor="start">Wang 2018; Sun 2019;</text><text class="t-tick" x="468.0" y="175.0" text-anchor="start">Wu 2020; Locatello</text><text class="t-tick" x="468.0" y="190.0" text-anchor="start">2020; UNITER,</text><text class="t-tick" x="468.0" y="205.0" text-anchor="start">ViLBERT, VisualBERT</text><line class="edge" x1="380.0" y1="54.0" x2="532.0" y2="88.0" marker-end="url(#ah)"/><rect class="box" x="612.0" y="90.0" width="144.0" height="128.0" rx="10"/><text class="t-note" x="684.0" y="110.0" text-anchor="middle">Pixels as tokens</text><text class="t-tick" x="620.0" y="130.0" text-anchor="start">iGPT (Chen 2020a):</text><text class="t-tick" x="620.0" y="145.0" text-anchor="start">generative model</text><text class="t-tick" x="620.0" y="160.0" text-anchor="start">on down-scaled</text><text class="t-tick" x="620.0" y="175.0" text-anchor="start">pixels; linear</text><text class="t-tick" x="620.0" y="190.0" text-anchor="start">probe reaches 72%</text><text class="t-tick" x="620.0" y="205.0" text-anchor="start">on ImageNet</text><line class="edge" x1="380.0" y1="54.0" x2="684.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-1" x="100.0" y="252.0" width="560.0" height="50.0" rx="10"/><text class="t-note" x="380.0" y="272.0" text-anchor="middle">ViT: 16×16 patches, full (global) attention, the standard encoder unchanged,</text><text class="t-note" x="380.0" y="290.0" text-anchor="middle">and pre-training on 14M to 300M images</text><line class="path" x1="380.0" y1="218.0" x2="380.0" y2="250.0" marker-end="url(#ah-on)"/><text class="t-muted" x="380.0" y="326.0" text-anchor="middle">the large-data line it joins: Mahajan 2018, Touvron 2019, Xie 2020, Sun 2017, Kolesnikov 2020 (BiT), Djolonga 2020</text></svg><figcaption>The related work on one map. Five earlier ways of putting attention on images, each a different answer to the quadratic cost: local attention, sparse and axial patterns, 2×2 patches with full attention, attention bolted on to a CNN, and iGPT on shrunken pixels. ViT, below, keeps full attention and the standard encoder, uses 16×16 patches, and joins the large-data line of work.</figcaption></figure>

> [!TAKEAWAYS]
> - Attention over pixels is too expensive. Local, sparse and axial attention cut the *pairs*. iGPT shrank the *picture*.
> - ViT cuts the *list*: 196 patches in place of 50,176 pixels. Attention itself stays complete.
> - Patches with full attention existed before, in Cordonnier et al. (2020), with 2×2 pixels and small pictures.
> - New in ViT are the scale of the patches and the scale of the data. The layers are not new.
> - The comparison to watch is with Big Transfer: several of the same authors, the same data, and ResNets in place of Transformers.

## Check yourself

<details><summary>Was ViT the first model that cut a picture into patches for attention?</summary>

No, and the paper says so. Cordonnier et al. (2020) used patches of 2×2 pixels with full attention. Such small patches keep the list long, so it worked only for small pictures. ViT used 16×16 patches and far more training data.

</details>

<details><summary>What did iGPT give up to fit a picture into a Transformer?</summary>

Detail. It made the picture smaller and reduced the colours, so that each pixel could be one token. It reached at most 72% on ImageNet.

</details>

**Try it yourself.** How many tokens does a 224×224 picture give with patches of 2×2, and how many pairs is that?

<details><summary>Answer</summary>

$$112 \times 112 = 12{,}544$$ tokens, and $$12{,}544^2 \approx 157$$ million pairs in each attention table. With patches of 16×16 it is 196 tokens and 38,416 pairs.

</details>

Next: a CNN starts with knowledge about pictures, and ViT does not. [What is that knowledge, and when does it stop helping?](vit-inductive-bias.md)

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Image Transformer](https://arxiv.org/abs/1802.05751) · [Sparse Transformers](https://arxiv.org/abs/1904.10509) · [Cordonnier et al.](https://arxiv.org/abs/1911.03584) · [Big Transfer](https://arxiv.org/abs/1912.11370)


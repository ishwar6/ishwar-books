---
title: "Base, Large, Huge: Sizes, Patches and Weights"
description: "How to read a name like ViT-L/16. Table 1 of the paper, a formula that counts all 86,567,656 weights, and why a smaller patch makes a model dearer but not larger."
part: 2.5
covers: "§4.1 (Model Variants), Table 1"
date: 2026-10-06
tags: [vit, vision-transformer, transformers, computer-vision]
---

ViT-B/32 and ViT-B/16 are almost the same model. One of them needs four times the work for each picture. And the cheaper one even has slightly *more* weights. How can that be?

A name like ViT-B/16 holds two separate choices: the size of the Transformer and the size of a patch. This page explains both, and then counts every weight.

## Model variants and the "/16" in the name {§4.1}

> [!PAPER] · §4.1, Model Variants
> [![The Model Variants paragraph: we base ViT configurations on those used for BERT, as summarized in Table 1. The Base and Large models are directly adopted from BERT and we add the larger Huge model. We use brief notation to indicate the model size and the input patch size: for instance, ViT-L/16 means the Large variant with 16 by 16 input patch size. Note that the Transformer's sequence length is inversely proportional to the square of the patch size, thus models with smaller patch size are computationally more expensive](/img/papers/vit/p3-variants.png)](/img/papers/vit/p3-variants.png)
> [![Table 1, details of Vision Transformer model variants: ViT-Base 12 layers, hidden size 768, MLP size 3072, 12 heads, 86M parameters; ViT-Large 24, 1024, 4096, 16, 307M; ViT-Huge 32, 1280, 5120, 16, 632M](/img/papers/vit/p3-table1.png)](/img/papers/vit/p3-table1.png)
>
> **What it says:** "Base" and "Large" are "directly adopted from BERT", and the paper adds "the larger 'Huge' model". "ViT-L/16 means the 'Large' variant with 16×16 input patch size." "The Transformer's sequence length is inversely proportional to the square of the patch size, thus models with smaller patch size are computationally more expensive."
>
> **What it means:**
>
> A ViT name has two parts. The letter is the size of the Transformer (Table 1: Base, Large, Huge). The number is the side of a patch in pixels. ViT-B/32 and ViT-B/16 are the same network, fed differently cut pictures.
>
> "Inversely proportional to the square" is the key to reading every result table. Halve the patch side, and each side of the picture holds twice as many patches, so there are four times as many patches. The weights barely change, but the work grows about four times. A smaller patch is a more expensive model, not a bigger one.

<figure class="fig"><svg viewBox="0 0 760 408" role="img" aria-label="Table 1 of the paper as three stacks of blocks: ViT-Base with 12 layers of width 768, ViT-Large with 24 layers of width 1024 and ViT-Huge with 32 layers of width 1280, with the paper parameter counts of 86M, 307M and 632M and our counts without a head."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Table 1 drawn: one block per layer, block width ∝ hidden size D</text><rect class="s1" x="102.0" y="216.8" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="225.4" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="234.0" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="242.6" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="251.2" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="259.8" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="268.4" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="277.0" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="285.6" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="294.2" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="302.8" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="102.0" y="311.4" width="96.0" height="7" rx="1.5" style="fill-opacity:0.55"/><text class="t-note" x="150.0" y="206.8" text-anchor="middle">ViT-Base</text><text class="t-tick" x="150.0" y="338.0" text-anchor="middle">L = 12 layers, D = 768</text><text class="t-tick" x="150.0" y="354.0" text-anchor="middle">MLP 3072, 12 heads</text><text class="t-tick" x="150.0" y="370.0" text-anchor="middle">paper: 86M; ours: 85.8M</text><rect class="s1" x="316.0" y="113.6" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="122.2" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="130.8" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="139.4" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="148.0" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="156.6" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="165.2" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="173.8" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="182.4" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="191.0" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="199.6" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="208.2" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="216.8" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="225.4" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="234.0" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="242.6" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="251.2" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="259.8" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="268.4" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="277.0" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="285.6" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="294.2" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="302.8" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="316.0" y="311.4" width="128.0" height="7" rx="1.5" style="fill-opacity:0.55"/><text class="t-note" x="380.0" y="103.6" text-anchor="middle">ViT-Large</text><text class="t-tick" x="380.0" y="338.0" text-anchor="middle">L = 24 layers, D = 1024</text><text class="t-tick" x="380.0" y="354.0" text-anchor="middle">MLP 4096, 16 heads</text><text class="t-tick" x="380.0" y="370.0" text-anchor="middle">paper: 307M; ours: 303.3M</text><rect class="s1" x="530.0" y="44.8" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="53.4" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="62.0" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="70.6" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="79.2" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="87.8" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="96.4" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="105.0" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="113.6" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="122.2" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="130.8" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="139.4" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="148.0" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="156.6" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="165.2" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="173.8" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="182.4" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="191.0" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="199.6" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="208.2" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="216.8" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="225.4" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="234.0" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="242.6" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="251.2" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="259.8" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="268.4" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="277.0" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="285.6" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="294.2" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="302.8" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><rect class="s1" x="530.0" y="311.4" width="160.0" height="7" rx="1.5" style="fill-opacity:0.55"/><text class="t-note" x="610.0" y="34.8" text-anchor="middle">ViT-Huge</text><text class="t-tick" x="610.0" y="338.0" text-anchor="middle">L = 32 layers, D = 1280</text><text class="t-tick" x="610.0" y="354.0" text-anchor="middle">MLP 5120, 16 heads</text><text class="t-tick" x="610.0" y="370.0" text-anchor="middle">paper: 632M; ours: 630.8M</text><text class="t-muted" x="20.0" y="396.0" text-anchor="start">"ours" counts the model without any classification head (the formula of this part); Part 3 reads Table 1 properly.</text></svg><figcaption>Table 1 as three stacks of blocks, one block per layer, block width proportional to D. ViT-Base: 12 layers of 768. ViT-Large: 24 of 1,024. ViT-Huge: 32 of 1,280. Under each, the paper's parameter count and ours without a classification head.</figcaption></figure>

Each row of Table 1 is a recipe. The **hidden size** $$D$$ is how many numbers describe a token. The **MLP size** is the width of the small network inside each layer, always $$4D$$. The number of numbers in one attention head is $$D$$ divided by the heads: 64 for Base and Large, 80 for Huge.

> [!DEFINITION] FLOPs
> Floating-point operations: how many additions and multiplications a model does. One multiply-and-add counts as 2. "GFLOPs" means billions of them.

How much work is one picture? Here, and only here, $$N$$ counts all tokens, with [class]: 197 for ViT-B/16. For tokens of width $$D$$, the large products of one layer are:

| Product | Multiply-and-adds |
|---|---|
| queries, keys, values and the mix of the heads: four matrices of $$D \times D$$ | $$4ND^2$$ |
| the MLP: $$D \times 4D$$ and back | $$8ND^2$$ |
| all pairs of scores, and the weighted sum of the values | $$2N^2D$$ |

Together one layer needs $$2 \times (12ND^2 + 2N^2D)$$ FLOPs. For ViT-B/16 with 197 tokens that is $$2 \times (12 \cdot 197 \cdot 768^2 + 2 \cdot 197^2 \cdot 768) = 2.91$$ billion, and about 34.9 billion for 12 layers. The program does the same for each model. It leaves out the small patch layer, about 0.2 billion:

```text
== 1. Table 1 and the patch-size notation: ViT-<size>/<patch> ==
  N = (resolution / patch)^2 patches, plus 1 [class] token; attention compares every pair: (N+1)^2 pairs per head
  ViT-B/32 at 224: grid  7x7  N =   49  sequence   50  pairs per head     2,500  forward compute about    8.6 GFLOPs
  ViT-B/32 at 384: grid 12x12 N =  144  sequence  145  pairs per head    21,025  forward compute about   25.4 GFLOPs
  ViT-B/16 at 224: grid 14x14 N =  196  sequence  197  pairs per head    38,809  forward compute about   34.9 GFLOPs
  ViT-B/16 at 384: grid 24x24 N =  576  sequence  577  pairs per head   332,929  forward compute about  110.3 GFLOPs
  ViT-L/32 at 224: grid  7x7  N =   49  sequence   50  pairs per head     2,500  forward compute about   30.4 GFLOPs
  ViT-L/32 at 384: grid 12x12 N =  144  sequence  145  pairs per head    21,025  forward compute about   89.6 GFLOPs
  ViT-L/16 at 224: grid 14x14 N =  196  sequence  197  pairs per head    38,809  forward compute about  122.8 GFLOPs
  ViT-L/16 at 384: grid 24x24 N =  576  sequence  577  pairs per head   332,929  forward compute about  381.2 GFLOPs
  ViT-H/14 at 224: grid 16x16 N =  256  sequence  257  pairs per head    66,049  forward compute about  334.2 GFLOPs
  ViT-H/14 at 384: grid 27x27 N =  729  sequence  730  pairs per head   532,900  forward compute about 1005.9 GFLOPs
  ViT-B/16 vs ViT-B/32 at 224: 196 vs 49 patches = x4 (patch side halved, so (1/2)^-2 = 4); compute x4.06
  Table 2 fine-tuning resolution: ViT-L/16 at 512: grid 32x32, N = 1024, sequence 1025
  Table 2 fine-tuning resolution: ViT-H/14 at 518: grid 37x37, N = 1369, sequence 1370
```

ViT-B/16 needs 4.06 times the work of ViT-B/32. It has 197 tokens against 50, which is 3.94 times as many. The rest comes from the pairs, which grow with the square.

<figure class="fig"><svg viewBox="0 0 800 328" role="img" aria-label="Horizontal bars of the estimated forward compute for ViT-B/32, B/16, L/32, L/16 and H/14 at 224 and 384 pixels, with the sequence length of each; smaller patches and larger pictures both multiply the work."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Forward compute of one picture (billions of operations), at 224 and 384 pixels</text><text class="t-tick t-strong" x="102.0" y="70.0" text-anchor="end">ViT-B/32</text><g class="mark"><title>ViT-B/32 at 224: 8.6 GFLOPs, sequence 50</title><rect class="s1" x="110" y="52" width="4.4" height="14" rx="3"/></g><text class="t-tick" x="120.4" y="64.0" text-anchor="start">8.6   (50 tokens)</text><g class="mark"><title>ViT-B/32 at 384: 25.4 GFLOPs, sequence 145</title><rect class="s2" x="110" y="70" width="13.1" height="14" rx="3"/></g><text class="t-tick" x="129.1" y="82.0" text-anchor="start">25.4   (145 tokens)</text><text class="t-tick t-strong" x="102.0" y="116.0" text-anchor="end">ViT-B/16</text><g class="mark"><title>ViT-B/16 at 224: 34.9 GFLOPs, sequence 197</title><rect class="s1" x="110" y="98" width="18.0" height="14" rx="3"/></g><text class="t-tick" x="134.0" y="110.0" text-anchor="start">34.9   (197 tokens)</text><g class="mark"><title>ViT-B/16 at 384: 110.3 GFLOPs, sequence 577</title><rect class="s2" x="110" y="116" width="57.0" height="14" rx="3"/></g><text class="t-tick" x="173.0" y="128.0" text-anchor="start">110.3   (577 tokens)</text><text class="t-tick t-strong" x="102.0" y="162.0" text-anchor="end">ViT-L/32</text><g class="mark"><title>ViT-L/32 at 224: 30.4 GFLOPs, sequence 50</title><rect class="s1" x="110" y="144" width="15.7" height="14" rx="3"/></g><text class="t-tick" x="131.7" y="156.0" text-anchor="start">30.4   (50 tokens)</text><g class="mark"><title>ViT-L/32 at 384: 89.6 GFLOPs, sequence 145</title><rect class="s2" x="110" y="162" width="46.3" height="14" rx="3"/></g><text class="t-tick" x="162.3" y="174.0" text-anchor="start">89.6   (145 tokens)</text><text class="t-tick t-strong" x="102.0" y="208.0" text-anchor="end">ViT-L/16</text><g class="mark"><title>ViT-L/16 at 224: 122.8 GFLOPs, sequence 197</title><rect class="s1" x="110" y="190" width="63.5" height="14" rx="3"/></g><text class="t-tick" x="179.5" y="202.0" text-anchor="start">122.8   (197 tokens)</text><g class="mark"><title>ViT-L/16 at 384: 381.2 GFLOPs, sequence 577</title><rect class="s2" x="110" y="208" width="197.1" height="14" rx="3"/></g><text class="t-tick" x="313.1" y="220.0" text-anchor="start">381.2   (577 tokens)</text><text class="t-tick t-strong" x="102.0" y="254.0" text-anchor="end">ViT-H/14</text><g class="mark"><title>ViT-H/14 at 224: 334.2 GFLOPs, sequence 257</title><rect class="s1" x="110" y="236" width="172.8" height="14" rx="3"/></g><text class="t-tick" x="288.8" y="248.0" text-anchor="start">334.2   (257 tokens)</text><g class="mark"><title>ViT-H/14 at 384: 1005.9 GFLOPs, sequence 730</title><rect class="s2" x="110" y="254" width="520.0" height="14" rx="3"/></g><text class="t-tick" x="636.0" y="266.0" text-anchor="start">1,005.9   (730 tokens)</text><rect class="s1" x="560" y="40" width="12" height="12" rx="2"/><text class="t-tick" x="578.0" y="51.0" text-anchor="start">224 × 224</text><rect class="s2" x="660" y="40" width="12" height="12" rx="2"/><text class="t-tick" x="678.0" y="51.0" text-anchor="start">384 × 384</text><text class="t-muted" x="20.0" y="294.0" text-anchor="start">Estimate from the shapes: 2 × (12 N D² + 2 N² D) per layer, N tokens of width D. Halving the patch side</text><text class="t-muted" x="20.0" y="310.0" text-anchor="start">gives 4 times the tokens; ViT-B/16 costs 4.06 times ViT-B/32 while having 1.9% fewer parameters.</text></svg><figcaption>Patch size and resolution set the work, not the size of the model. For each variant, the bar is the forward compute of one picture in billions of operations (our estimate from the shapes) at 224 and at 384 pixels, with the sequence length written beside it. ViT-B/16 costs about 4 times ViT-B/32; going from 224 to 384 costs about 3 times more again.</figcaption></figure>

### Where the 86 million parameters come from

Each piece of the model has a known shape. So the number of weights is a formula. For hidden size $$D$$, $$L$$ layers, patch size $$P$$, $$C$$ colours, $$N$$ patches and $$K$$ classes:

$$
\underbrace{P^2 C \cdot D + D}_{\text{patch embedding } \mathbf{E} \text{ + bias}} + \underbrace{D}_{\mathbf{x}_{\text{class}}} + \underbrace{(N+1)\,D}_{\mathbf{E}_{pos}} + L\,\big(\underbrace{4(D^2 + D)}_{\text{q, k, v, } U_{msa}} + \underbrace{8D^2 + 5D}_{\text{MLP}} + \underbrace{4D}_{\text{2 LayerNorms}}\big) + \underbrace{2D}_{\text{final LN}} + \underbrace{D K + K}_{\text{head}}
$$

Each matrix of $$a \times b$$ has $$ab$$ weights, and a bias adds $$b$$ more. The attention has four matrices of $$D \times D$$. The MLP has $$D \times 4D$$ and $$4D \times D$$, so $$8D^2$$, plus biases of $$4D + D$$. Each LayerNorm has a $$\gamma$$ and a $$\beta$$ of $$D$$ numbers. One layer comes to $$12D^2 + 13D$$.

For ViT-B/16 at 224 pixels with $$K = 1{,}000$$:

| Piece | Count | Weights |
|---|---|---|
| patch layer $$\mathbf{E}$$ | $$768 \cdot 768 + 768$$ | 590,592 |
| [class] token | 768 | 768 |
| positions | $$197 \cdot 768$$ | 151,296 |
| attention, one layer | $$4 \cdot (768^2 + 768)$$ | 2,362,368 |
| MLP, one layer | $$8 \cdot 768^2 + 5 \cdot 768$$ | 4,722,432 |
| two LayerNorms, one layer | $$4 \cdot 768$$ | 3,072 |
| twelve layers | $$12 \cdot 7{,}087{,}872$$ | 85,054,464 |
| last LayerNorm | $$2 \cdot 768$$ | 1,536 |
| head | $$768 \cdot 1{,}000 + 1{,}000$$ | 769,000 |
| **all** | | **86,567,656** |

The program compares the formula with the real model. For the two larger sizes it builds only the shapes, without loading weights:

```python
def formula(D, L, P, C, N, K, mlp=None):
    mlp = mlp or 4 * D
    return (P * P * C * D + D) + D + (N + 1) * D + L * (4 * (D * D + D) + D * mlp + mlp + mlp * D + D + 4 * D) + 2 * D + (D * K + K)

c = ViTConfig(hidden_size=1280, num_hidden_layers=32, num_attention_heads=16, intermediate_size=5120, patch_size=14, num_labels=1000)
with torch.device('meta'):                       # shapes only, no memory for weights
    huge = ViTForImageClassification(c)
print(sum(p.numel() for p in huge.parameters()))
```

```text
== 7. counting the parameters ==
  formula: (P^2 C D + D) + D + (N+1) D + L (12 D^2 + 13 D) + 2 D + (D K + K)
           patch emb       cls  position  L layers            LN   head
  ViT-B/16 at 224, K = 1000:
    patch embedding      590,592   [class]    768   positions   151,296
    one layer: attention 4(D^2 + D) = 2,362,368   MLP 8D^2 + 5D = 4,722,432   2 LayerNorms 4D = 3,072   -> 7,087,872   x 12 = 85,054,464
    final LayerNorm 1,536   head D K + K = 769,000
    formula total 86,567,656   counted in model.parameters() 86,567,656   same: True
    without the 1000-class head: 85,798,656   (paper, Table 1: 86M)
    where they sit: attention 28.35M (32.7%)   mlp 56.67M (65.5%)   embeddings 0.74M (0.9%)   layernorms 0.04M (0.0%)   head 0.77M (0.9%)
  ViT-L/16 at 224 (meta device, no weights): D=1024 L=24 heads=16 MLP=4096 N=196
    formula 304,326,632   counted 304,326,632   same: True
    with the 1000-class head 304.3M, without it 303.3M   (paper: 307M)
  ViT-H/14 at 224 (meta device, no weights): D=1280 L=32 heads=16 MLP=5120 N=256
    formula 632,045,800   counted 632,045,800   same: True
    with the 1000-class head 632.0M, without it 630.8M   (paper: 632M)
```

The formula is exact for all three sizes. How well does Table 1 fit?

- **Base:** 85.8 million without the head and 86.6 with it. The table says 86.
- **Huge:** 632.0 million with a head for 1,000 classes, 630.8 without. The table says 632.
- **Large:** 303.3 or 304.3 million. The table says 307, and we cannot explain the gap with certainty.

<figure class="fig"><svg viewBox="0 0 760 240" role="img" aria-label="Horizontal bars of the parameter count of ViT-B/16: the MLP blocks hold 56.67 million (65.5 percent), attention 28.35 million (32.7 percent), the embeddings 0.74 million, the head 0.77 million and the LayerNorms 0.04 million."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="40.0" text-anchor="start">Where the 86,567,656 parameters of ViT-B/16 (1000-class head) sit</text><text class="t-tick" x="232.0" y="71.0" text-anchor="end">attention (12 layers)</text><g class="mark"><title>attention (12 layers): 28.35 M  (32.7%)</title><rect class="s1" x="240.0" y="53.0" width="179.5" height="26.0" rx="3"/></g><text class="t-val" x="425.5" y="71.0" text-anchor="start">28.35 M  (32.7%)</text><text class="t-tick" x="232.0" y="105.0" text-anchor="end">MLP (12 layers)</text><g class="mark"><title>MLP (12 layers): 56.67 M  (65.5%)</title><rect class="s1" x="240.0" y="87.0" width="358.9" height="26.0" rx="3"/></g><text class="t-val" x="604.9" y="105.0" text-anchor="start">56.67 M  (65.5%)</text><text class="t-tick" x="232.0" y="139.0" text-anchor="end">embeddings (E, [class], E_pos)</text><g class="mark"><title>embeddings (E, [class], E_pos): 0.74 M  (0.9%)</title><rect class="s1" x="240.0" y="121.0" width="4.7" height="26.0" rx="3"/></g><text class="t-val" x="250.7" y="139.0" text-anchor="start">0.74 M  (0.9%)</text><text class="t-tick" x="232.0" y="173.0" text-anchor="end">head (768 × 1000 + 1000)</text><g class="mark"><title>head (768 × 1000 + 1000): 0.77 M  (0.9%)</title><rect class="s1" x="240.0" y="155.0" width="4.9" height="26.0" rx="3"/></g><text class="t-val" x="250.9" y="173.0" text-anchor="start">0.77 M  (0.9%)</text><text class="t-tick" x="232.0" y="207.0" text-anchor="end">LayerNorms (25 of them)</text><g class="mark"><title>LayerNorms (25 of them): 0.04 M  (0.0%)</title><rect class="s1" x="240.0" y="189.0" width="2.0" height="26.0" rx="3"/></g><text class="t-val" x="248.0" y="207.0" text-anchor="start">0.04 M  (0.0%)</text></svg><figcaption>Where the 86,567,656 parameters of ViT-B/16 sit. The MLP blocks hold 56.67 million (65.5%), attention 28.35 million (32.7%), the embeddings (E, the class token and the 197 position rows) only 0.74 million, the head 0.77 million and all 25 LayerNorms 0.04 million.</figcaption></figure>

Two things stand out. Two thirds of ViT is MLP and one third is attention, because $$8D^2$$ is twice $$4D^2$$. And the patch layer, the [class] token and the positions are only 0.9% of the weights. In BERT-base the table of 30,522 word pieces alone is about a fifth.

### Patch size: more work, not more weights

We also counted the weights in the released files:

```text
-- parameters of the released checkpoints, read from the weight files (no head, no pre-logits layer) --
  ViT-B/32 (vit-base-patch32-224-in21k, weight file): backbone  87,455,232  =   87.5M   pre-logits layer   590,592   Table 1: 86M
  ViT-B/16 (vit-base-patch16-224-in21k, weight file): backbone  85,798,656  =   85.8M   pre-logits layer   590,592   Table 1: 86M
  ViT-L/32 (vit-large-patch32-224-in21k, weight file): backbone 305,510,400  =  305.5M   pre-logits layer 1,049,600   Table 1: 307M
  ViT-L/16 (vit-large-patch16-224, weight file): backbone 303,301,632  =  303.3M   pre-logits layer         0   Table 1: 307M
  ViT-H/14 (vit-huge-patch14-224-in21k, weight file): backbone 630,764,800  =  630.8M   pre-logits layer 1,639,680   Table 1: 632M
  ViT-B/32 minus ViT-B/16: 1,656,576 parameters (1.9% more), because E grows from 768x768 to 3072x768 (+1,769,472) and the position table shrinks from 197 to 50 rows (-112,896)
  ViT-L/32 with its pre-logits layer: 306.6M; ViT-L/16 has 303.3M without one
```

ViT-B/32 has 1.9% *more* weights than ViT-B/16. Its patches hold 3,072 numbers, so its $$\mathbf{E}$$ is four times larger. Its position table is shorter, but that saves less. Weights and work are two separate dials.

The files also give a hint about the 307 million. ViT-L/32 with its "pre-logits" layer, the hidden layer of the pre-training head, has 306.6 million. Perhaps the table counts that version. We cannot tell.

> [!TAKEAWAYS]
> - In ViT-L/16, "L" is the size of the Transformer and 16 the side of a patch.
> - Half the patch side gives 4 times the tokens and about 4 times the work: 34.9 against 8.6 GFLOPs.
> - One layer has $$12D^2 + 13D$$ weights. Two thirds are MLP, one third is attention.
> - Our formula gives exactly 86,567,656 weights for ViT-B/16. Base and Huge agree with Table 1. Large is about 3 million below it.
> - A smaller patch makes a model dearer, not larger.

## Check yourself

<details><summary>You double the picture from 224 to 448 pixels. What happens to the weights and to the work?</summary>

The weights stay almost the same. Only the position table needs more rows. The number of patches grows 4 times, and the work a little more than 4 times, because the pairs grow 16 times.

</details>

<details><summary>Why does the number of heads not appear in the formula for the weights?</summary>

More heads means smaller heads, $$D_h = D/k$$. All heads together always use the same matrices of $$D \times D$$.

</details>

**Try it yourself.** How many weights does one layer of ViT-L have, with $$D = 1{,}024$$?

<details><summary>Answer</summary>

$$12 \cdot 1{,}024^2 + 13 \cdot 1{,}024 = 12{,}582{,}912 + 13{,}312 = 12{,}596{,}224$$. Twenty-four such layers make 302.3 million.

</details>

Next: which knowledge about pictures is [built into ViT, and what happens with a ResNet in front](vit-what-is-built-in-and-the-hybrid.md)?

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the released models](https://github.com/google-research/vision_transformer) · [vit_part2_math.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part2_math.py) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py)


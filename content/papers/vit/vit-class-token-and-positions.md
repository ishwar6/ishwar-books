---
title: "The Class Token and the Positions"
description: "Equation 1 of the paper: an extra token that will speak for the whole picture, and a learned vector for each place. With the real numbers of ViT-B/16."
part: 2.2
covers: "§3.1, Equation 1"
date: 2026-10-06
tags: [vit, vision-transformer, transformers, computer-vision]
---

Cut a photo into 196 stamps and throw them into a box. Two things are now missing. Nobody can say where each stamp came from. And if you ask the box "what is in the photo?", no single stamp can answer.

A Vision Transformer (ViT) has the same two problems. Each of its tokens is one patch of 16×16 pixels, turned into 768 numbers. This page shows the two small additions that solve them, and the first equation of the paper.

## The [class] token and the head {§3.1}

> [!PAPER] · §3.1
> [![The second paragraph of Section 3.1: similar to BERT's class token, we prepend a learnable embedding to the sequence of embedded patches (z 0 0 equals x class), whose state at the output of the Transformer encoder (z L 0) serves as the image representation y (Eq. 4). Both during pre-training and fine-tuning, a classification head is attached to z L 0. The classification head is implemented by a MLP with one hidden layer at pre-training time and by a single linear layer at fine-tuning time](/img/papers/vit/p2-vit-class.png)](/img/papers/vit/p2-vit-class.png)
>
> (In $$\mathbf{z}_L^0$$, the lower sign is the layer and the upper sign is the place in the list. So it is token 0 after the last layer, $$L$$.)
>
> **What it says:** "Similar to BERT's [class] token, we prepend a learnable embedding to the sequence of embedded patches ($$\mathbf{z}_0^0 = \mathbf{x}_{\text{class}}$$)". Its state at the encoder output, $$\mathbf{z}_L^0$$, "serves as the image representation $$\mathbf{y}$$ (Eq. 4)". A classification head sits on $$\mathbf{z}_L^0$$ both in pre-training and fine-tuning; it is "a MLP with one hidden layer at pre-training time and ... a single linear layer at fine-tuning time".
>
> **What it means:**
>
> The [class] token is the one token that is not a patch. Think of a reporter at a meeting who has no news of their own. They listen to everyone, and at the end only their notes are read out.
>
> So the model does not average the 196 patch outputs. It reads one token, which never saw a pixel directly and must gather everything through attention. This is copied from BERT. [Appendix D.3 of the paper](vit-filters-and-positions.md) shows that averaging the patch outputs would also have worked, with a different learning rate.

> [!DEFINITION] [class] token
> An extra token at place 0 that belongs to no patch. Its input is a learned list of 768 numbers, the same for every picture. In 12 layers it collects information from all the patches. The classifier reads only its output.

> [!DEFINITION] Learned embedding
> A vector that is a weight of the model. It starts at zero or at small random values, and training changes it, like any other weight. Nothing computes it from the picture.

> [!DEFINITION] Head, representation and logits
> The **image representation** is the one vector that stands for the whole picture: 768 numbers, called $$\mathbf{y}$$. The **head** is the last small piece of the model. It turns $$\mathbf{y}$$ into one raw score for each class. These raw scores are called **logits**.

The idea comes from BERT:

> [!PAPER] Devlin et al. (2018), BERT · §3, Input/Output Representations
> [![The BERT paper: the first token of every sequence is always a special classification token ([CLS]). The final hidden state corresponding to this token is used as the aggregate sequence representation for classification tasks](/img/papers/vit/p2-ext-bert-cls.png)](/img/papers/vit/p2-ext-bert-cls.png)
>
> **What it says:** "The first token of every sequence is always a special classification token ([CLS]). The final hidden state corresponding to this token is used as the aggregate sequence representation for classification tasks."
>
> **What it means:**
>
> This is the paragraph of the BERT paper that introduces `[CLS]`. ViT took the sentence almost as it is and renamed the token.
>
> "Aggregate sequence representation" becomes "image representation". The idea is the same in both papers: one extra token collects the whole input, and the classifier reads only that token.

The released files show both heads that the paper describes. The model that was fine-tuned on ImageNet ends in one linear layer. The model that was only pre-trained ends in a dense layer with a **tanh**, a curve that presses each number between −1 and 1. That is the hidden layer of the pre-training head. The layer for the 21,843 classes on top of it was not released.

```text
  head of the fine-tuned checkpoint: Linear(in_features=768, out_features=1000, bias=True)   (one linear layer, as Section 3.1 says for fine-tuning)
  the pre-trained-only checkpoint google/vit-base-patch16-224-in21k ends in: ViTPooler(
  (dense): Linear(in_features=768, out_features=768, bias=True)
  (activation): Tanh()
)
  fine-tuned checkpoint has a pooler: False;  in21k checkpoint has a pooler: True
  (the paper: an MLP with one hidden layer at pre-training time, a single linear layer at fine-tuning time)
```

[Adapting ViT to a New Task](part-3-fine-tuning-and-setup.md) shows how one head is swapped for the other.

## Position embeddings {§3.1}

> [!PAPER] · §3.1
> [![The third paragraph of Section 3.1: position embeddings are added to the patch embeddings to retain positional information. We use standard learnable 1D position embeddings, since we have not observed significant performance gains from using more advanced 2D-aware position embeddings (Appendix D.4). The resulting sequence of embedding vectors serves as input to the encoder](/img/papers/vit/p2-vit-pos.png)](/img/papers/vit/p2-vit-pos.png)
>
> **What it says:** position embeddings "are added to the patch embeddings to retain positional information". They are "standard learnable 1D position embeddings", because "more advanced 2D-aware position embeddings (Appendix D.4)" did not help significantly. The sum "serves as input to the encoder".
>
> **What it means:**
>
> Think of a pile of stamps cut from a photo, with no note of where each one came from. A position embedding is that note. Each position gets its own learned vector, added to the patch at that place.
>
> "1D" means the model is told "you are token 37", not "you are at row 2, column 8" (counting from 0). It is like seat numbers in a cinema with no row letters. The model must work out the grid from data. [Appendix D.4](vit-filters-and-positions.md) shows that it does: the learned position vectors end up arranged in a grid.

> [!DEFINITION] Position embedding
> A learned vector for each place in the list, added to the token at that place. ViT-B/16 at 224 pixels learns 197 of them: one for each patch, and one for the [class] token.

Why is this needed at all? Attention takes a weighted sum of the tokens, and a sum has no order. Take two patches with the values 4 and 10, and weights 0.25 and 0.75. The sum is $$0.25 \cdot 4 + 0.75 \cdot 10 = 8.5$$.

Now swap the patches. The weights depend only on what the tokens contain, so they move along: $$0.75 \cdot 10 + 0.25 \cdot 4 = 8.5$$. Nothing has changed.

So without positions, a photo and the same photo with its patches mixed up would get the same answer. [Attention by Hand](vit-attention-by-hand.md) shows this on a full example. Adding a different vector at each place breaks the tie: the same patch is now a different token in another place.

## Equation 1: the input sequence

In one sentence: put the [class] token in front of the patches, then add a position vector to each.

$$
\mathbf{z}_0 = [\mathbf{x}_{\text{class}};\ \mathbf{x}_p^1 \mathbf{E};\ \mathbf{x}_p^2 \mathbf{E};\ \cdots;\ \mathbf{x}_p^N \mathbf{E}] + \mathbf{E}_{pos}, \qquad \mathbf{E} \in \mathbb{R}^{(P^2 \cdot C) \times D},\ \mathbf{E}_{pos} \in \mathbb{R}^{(N+1) \times D}
$$

| Sign | Shape | Meaning |
|---|---|---|
| $$\mathbf{x}_{\text{class}}$$ | $$1 \times 768$$ | the learned [class] token |
| $$\mathbf{x}_p^n$$ | $$1 \times 768$$ | the pixels of patch $$n$$, as one row |
| $$\mathbf{E}$$ | $$768 \times 768$$ | the matrix that turns pixels into a token |
| $$[\ ;\ ]$$ | $$197 \times 768$$ | stack the rows on top of each other |
| $$\mathbf{E}_{pos}$$ | $$197 \times 768$$ | the table of positions, one row for each token |
| $$\mathbf{z}_0$$ | $$197 \times 768$$ | the result, which goes into layer 1 |

The small 0 means "before the first layer". The equation leaves out a bias of 768 numbers that the released model adds to each patch.

With tokens of two numbers: let the [class] token be $$(1, 0)$$ and one patch token $$(3, 5)$$. Let the positions be $$(0.1, 0.2)$$ and $$(-1, 1)$$. Then $$\mathbf{z}_0$$ has the rows $$(1.1, 0.2)$$ and $$(2, 6)$$.

Now the real model:

```python
emb = model.vit.embeddings
x_class = emb.cls_token.detach()[0]                 # (1, 768)
E_pos = emb.position_embeddings.detach()[0]         # (197, 768)
z0 = torch.cat([x_class, our_patch_emb], 0) + E_pos # (197, 768)   Eq. 1
print((z0 - emb(pixel_values)[0]).abs().max())      # against the library's embedding layer
```

```text
== 3. Eq. 1: z_0 = [x_class; x_p^1 E; ...; x_p^N E] + E_pos ==
  x_class (1, 768)   [x_class; patches] (197, 768)   E_pos (197, 768)   z_0 (197, 768)
  x_class, first 6:        [  0.010,   0.015,  -0.267,  -0.001,   0.405,   0.054]
  E_pos[0] (for [class]):  [  0.010,   0.015,  -0.267,  -0.000,   0.406,   0.054]
  z_0[0] = x_class + E_pos[0]: [  0.020,   0.030,  -0.534,  -0.001,   0.811,   0.108]
  E_pos[1] (for patch 1):  [  0.156,  -0.124,   0.447,   0.009,   0.428,  -0.462]
  z_0[1] = x_p^1 E + E_pos[1]: [  0.214,  -0.148,   0.198,   3.698,   0.783,  -0.365]
  max |difference|, our z_0 vs the library embedding output: 5.13e-06
```

Check the patch row by hand. (The paper counts patches from 1, and our code counts from 0. So patch 1 here is the first patch, "patch 0" in [From Pixels to Tokens](part-2-the-model.md).)

Its embedding starts with 0.058, −0.024, −0.248, 3.689. Its position vector starts with 0.156, −0.124, 0.447, 0.009. The sums are 0.214, −0.148, 0.199 and 3.698. The program prints 0.198 for the third, because it adds the unrounded numbers.

Look also at the [class] row. Its token and its position vector are almost the same list of numbers. There is a simple reason. The two vectors are only ever used as a sum, so each training step pushes both in the same way. Both also start near zero.

<figure class="fig"><svg viewBox="0 0 760 348" role="img" aria-label="Equation 1 drawn: the learned class embedding is prepended to the 196 patch embeddings, the 197 learned position rows are added, and the result is z_0 with shape 197 by 768; the real first six numbers of the class position are listed."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Eq. 1 with the real shapes and numbers</text><rect class="box-2" x="110.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="140.0" y="62.5" text-anchor="middle">x_class</text><rect class="box-1" x="176.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="206.0" y="62.5" text-anchor="middle">x_p¹E</text><rect class="box-1" x="242.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="272.0" y="62.5" text-anchor="middle">x_p²E</text><rect class="box-1" x="308.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="338.0" y="62.5" text-anchor="middle">x_p³E</text><rect class="box-1" x="374.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="404.0" y="62.5" text-anchor="middle">x_p⁴E</text><rect class="box-1" x="440.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="470.0" y="62.5" text-anchor="middle">…</text><rect class="box-1" x="506.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="536.0" y="62.5" text-anchor="middle">x_p¹⁹⁶E</text><text class="t-tick" x="100.0" y="62.0" text-anchor="end">[ … ]</text><text class="t-tick" x="576.0" y="62.0" text-anchor="start">197 × 768</text><rect class="box-3" x="110.0" y="92.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="140.0" y="110.5" text-anchor="middle">E_pos[0]</text><rect class="box-3" x="176.0" y="92.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="206.0" y="110.5" text-anchor="middle">E_pos[1]</text><rect class="box-3" x="242.0" y="92.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="272.0" y="110.5" text-anchor="middle">E_pos[2]</text><rect class="box-3" x="308.0" y="92.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="338.0" y="110.5" text-anchor="middle">E_pos[3]</text><rect class="box-3" x="374.0" y="92.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="404.0" y="110.5" text-anchor="middle">E_pos[4]</text><rect class="box-3" x="440.0" y="92.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="470.0" y="110.5" text-anchor="middle">…</text><rect class="box-3" x="506.0" y="92.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="536.0" y="110.5" text-anchor="middle">E_pos[196]</text><text class="t-big" x="100.0" y="110.0" text-anchor="end">+</text><text class="t-tick" x="576.0" y="110.0" text-anchor="start">197 × 768</text><rect class="box" x="110.0" y="140.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="140.0" y="158.5" text-anchor="middle">z₀[0]</text><rect class="box" x="176.0" y="140.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="206.0" y="158.5" text-anchor="middle">z₀[1]</text><rect class="box" x="242.0" y="140.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="272.0" y="158.5" text-anchor="middle">z₀[2]</text><rect class="box" x="308.0" y="140.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="338.0" y="158.5" text-anchor="middle">z₀[3]</text><rect class="box" x="374.0" y="140.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="404.0" y="158.5" text-anchor="middle">z₀[4]</text><rect class="box" x="440.0" y="140.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="470.0" y="158.5" text-anchor="middle">…</text><rect class="box" x="506.0" y="140.0" width="60.0" height="28.0" rx="6"/><text class="t-cell" x="536.0" y="158.5" text-anchor="middle">z₀[196]</text><text class="t-big" x="100.0" y="158.0" text-anchor="end">=</text><text class="t-tick" x="576.0" y="158.0" text-anchor="start">197 × 768</text><line class="edge" x1="140.0" y1="172.0" x2="140.0" y2="188.0" marker-end="url(#ah)"/><text class="t-tick" x="20.0" y="206.0" text-anchor="start">the [class] position, first 6 of 768 numbers:</text><text class="t-code" x="20.0" y="226.0" text-anchor="start">x_class    [ 0.010,  0.015, -0.267, -0.001,  0.405,  0.054, …]</text><text class="t-code" x="20.0" y="244.0" text-anchor="start">E_pos[0]   [ 0.010,  0.015, -0.267, -0.000,  0.406,  0.054, …]</text><text class="t-code" x="20.0" y="262.0" text-anchor="start">z_0[0]     [ 0.019,  0.030, -0.534, -0.001,  0.811,  0.108, …]</text><text class="t-muted" x="20.0" y="288.0" text-anchor="start">the first patch: x_p¹E [ 0.058, -0.024, -0.248,  3.689,  0.356,  0.098, …]</text><text class="t-muted" x="20.0" y="304.0" text-anchor="start">+ E_pos[1] [ 0.156, -0.124,  0.447,  0.009,  0.428, -0.462, …]</text><text class="t-muted" x="20.0" y="320.0" text-anchor="start">= z_0[1] [ 0.214, -0.148,  0.198,  3.698,  0.783, -0.364, …]</text><text class="t-muted" x="20.0" y="336.0" text-anchor="start">Our z_0 matches the library embedding output to 5.1e-06.</text></svg><figcaption>Equation 1 drawn with the real shapes. Top row: the learned class embedding and the 196 patch embeddings, 197 rows of 768. Middle: the 197 learned position rows. Bottom: their sum z_0. Below, the real first six numbers of the class position; our z_0 matches the library's embedding output to 5e-6.</figcaption></figure>

> [!TAKEAWAYS]
> - The [class] token belongs to no patch. It gathers information through attention, and the answer is read from it.
> - At pre-training the head has one hidden layer. At fine-tuning it is a single linear layer.
> - Attention sums over tokens, and a sum has no order. So each place gets its own learned vector.
> - Equation 1: stack [class] and the 196 patch tokens, add 197 position rows. The result has the shape 197 × 768.
> - Our $$\mathbf{z}_0$$ matches the library to $$5 \times 10^{-6}$$.

## Check yourself

<details><summary>Does the model know at the start that patch 15 lies below patch 1?</summary>

No. The position vectors are 197 separate lists of numbers, random before training. Any knowledge about rows and columns must be learned. [Filters and Positions](vit-filters-and-positions.md) shows that it is.

</details>

<details><summary>The [class] token is the same for every picture. How can its output differ?</summary>

In each layer it takes a weighted mix of the other tokens, and those depend on the picture. Only its start is the same.

</details>

**Try it yourself.** How many numbers does the position table of ViT-B/32 hold at 224 pixels?

<details><summary>Answer</summary>

$$224/32 = 7$$, so 49 patches and 50 tokens. The table has $$50 \times 768 = 38{,}400$$ numbers. ViT-B/16 has $$197 \times 768 = 151{,}296$$.

</details>

Next: how do 197 tokens exchange information? We work through [attention by hand](vit-attention-by-hand.md), with four tokens.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [BERT](https://arxiv.org/abs/1810.04805) · [the model that was only pre-trained](https://huggingface.co/google/vit-base-patch16-224-in21k) · [vit_part2_math.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part2_math.py)


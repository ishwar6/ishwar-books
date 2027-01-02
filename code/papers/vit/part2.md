---
title: "Inside ViT: From Pixels to Tokens"
description: "Figure 1 and the first half of Section 3.1: how a 224×224 picture becomes 196 rows of 768 numbers, and how one matrix turns them into tokens. Every step is computed by hand on the released ViT-B/16."
part: 2
covers: "§3, Figure 1, §3.1 (the patches)"
date: 2026-10-06
tags: [vit, vision-transformer, transformers, computer-vision]
---

A Transformer reads a list. A photo is not a list: it has rows, columns and three colours. So the first job of a Vision Transformer (ViT) is a translation. It cuts the photo into small squares, called **patches**, and lays them in one row.

How exactly does a photo of 224×224 pixels become a list of vectors? This page follows the numbers, step by step. We check each step on `google/vit-base-patch16-224`, a model that Google released. We compute it in plain PyTorch and compare it with the library.

## Figure 1: the whole model in one picture {§3}

> [!PAPER] · Figure 1
> [![Figure 1 of the ViT paper. Left: a picture is split into nine patches, each goes through a linear projection of flattened patches, position embeddings 1 to 9 are added along with an extra learnable class embedding at position 0, the sequence enters a Transformer encoder, and an MLP head on the class token outputs Bird, Ball, Car. Right: the Transformer encoder block, repeated L times: Norm, Multi-Head Attention, a residual addition, Norm, MLP, another residual addition. Caption: we split an image into fixed-size patches, linearly embed each of them, add position embeddings, and feed the resulting sequence of vectors to a standard Transformer encoder; to perform classification we use the standard approach of adding an extra learnable classification token](/img/papers/vit/p2-figure1.png)](/img/papers/vit/p2-figure1.png)
>
> **What it says:** "We split an image into fixed-size patches, linearly embed each of them, add position embeddings, and feed the resulting sequence of vectors to a standard Transformer encoder. In order to perform classification, we use the standard approach of adding an extra learnable 'classification token' to the sequence."
>
> **What it means:**
>
> This is the one figure of the method section, and its caption is the whole method in two sentences. Learn to read the picture, and the four equations of Section 3.1 are just its labels.
>
> Note the word "standard" twice: a "standard Transformer encoder" and "the standard approach" of a classification token. The authors want you to see how little is new here. Only the bottom row, where the photo becomes patches, differs from a model for text. Even patches had been tried before, with smaller ones.

Read the drawing from the bottom left to the top:

- **The picture** is cut into a grid: nine patches in the drawing, 196 for a real picture of 224×224 pixels.
- **"Linear Projection of Flattened Patches":** each patch becomes one long row of numbers. One matrix, $$\mathbf{E}$$, multiplies every row.
- **"Patch + Position Embedding":** each patch gets a learned vector that says where it came from. Circle 0 is an extra token, [class], that belongs to no patch.
- **"Transformer Encoder":** $$L$$ equal layers. In each, every token can look at every token.
- **"MLP Head" and "Class":** only the output at place 0 is read. A small head turns it into a label.

The right half of the drawing shows one layer. "Norm" comes before each block, and a plus sign after it.

{{FIG:p2_figure1_frames|Figure 1 redrawn as nine numbered frames with the real sizes. The 224×224×3 picture is cut into 196 patches of 16×16×3; each is flattened to 768 numbers and multiplied by E (768×768); the [class] token is prepended and 197 position rows are added; the 12-layer encoder keeps the shape 197×768; the [class] output is normalised and a single linear layer gives 1000 scores, the largest of which is "Egyptian cat" with probability 0.937 on our picture.}}

> [!PAPER] · §3
> [![The opening of Section 3: in model design we follow the original Transformer (Vaswani et al., 2017) as closely as possible. An advantage of this intentionally simple setup is that scalable NLP Transformer architectures, and their efficient implementations, can be used almost out of the box](/img/papers/vit/p2-method-intro.png)](/img/papers/vit/p2-method-intro.png)
>
> **What it says:** "we follow the original Transformer (Vaswani et al., 2017) as closely as possible." The reason: "scalable NLP Transformer architectures, and their efficient implementations, can be used almost out of the box."
>
> **What it means:**
>
> To follow the original Transformer "as closely as possible" is a deliberate choice, not laziness. Related Work complained that custom attention needs custom engineering. A standard Transformer needs none.
>
> The code, the hardware kernels and the scaling know-how from language transfer directly. Think of a new car that fits every existing fuel station: nobody has to build anything before it can drive. This is what let the authors train models of 632 million parameters.

The plain design also lets us check the paper closely. ViT-B/16 has the same number of layers, heads and hidden numbers as [BERT-base](/papers/bert/part-2-architecture-and-input/).

{{FIG:p2_bert_vs_vit|BERT and ViT side by side. BERT reads word pieces with a [CLS] token in front; ViT reads 16×16 patches with a [class] token in front. BERT embeds a token by table lookup plus segment plus position; ViT embeds a patch by a linear projection plus position. The encoder in between has the same dimensions (12 layers, width 768, 12 heads, MLP 3072), and in both the first output token feeds the task head.}}

## From pixels to a sequence: the reshape {§3.1}

> [!PAPER] · §3.1
> [![The first paragraph of Section 3.1: the standard Transformer receives as input a 1D sequence of token embeddings. To handle 2D images, we reshape the image x in R H by W by C into a sequence of flattened 2D patches x p in R N by P squared times C, where (H, W) is the resolution of the original image, C is the number of channels, (P, P) is the resolution of each image patch, and N equals HW over P squared is the resulting number of patches, which also serves as the effective input sequence length. The Transformer uses constant latent vector size D through all of its layers, so we flatten the patches and map to D dimensions with a trainable linear projection (Eq. 1). We refer to the output of this projection as the patch embeddings](/img/papers/vit/p2-vit-reshape.png)](/img/papers/vit/p2-vit-reshape.png)
>
> **What it says:** a Transformer wants "a 1D sequence of token embeddings". So the picture $$\mathbf{x} \in \mathbb{R}^{H \times W \times C}$$ is reshaped into "a sequence of flattened 2D patches" $$\mathbf{x}_p \in \mathbb{R}^{N \times (P^2 \cdot C)}$$. $$(H, W)$$ is the picture's resolution, $$C$$ its number of channels, $$(P, P)$$ the patch size, and $$N = HW/P^2$$ the number of patches, "which also serves as the effective input sequence length". Because the Transformer "uses constant latent vector size $$D$$ through all of its layers", the flattened patches are mapped "to $$D$$ dimensions with a trainable linear projection". The result is called "the patch embeddings".
>
> **What it means:**
>
> This paragraph does the only real translation work in the paper: it turns a 2D picture into a 1D sequence. Think of cutting a photo into stamps and laying them in one row, left to right and top to bottom. Each stamp is then flattened into a list of numbers and multiplied by one matrix.
>
> Five symbols ($$H, W, C, P, N$$) and that one matrix do the whole job. There is no stack of convolutions and no feature pyramid. The only learned step before the Transformer is that one matrix. The paper's "surprising" results rest on how little happens here.

> [!DEFINITION] Shape, reshape and flatten
> The **shape** of an array is the list of its sizes. A colour picture has the shape $$224 \times 224 \times 3$$. To **reshape** is to put the same numbers into another shape. To **flatten** is to lay a block of numbers out as one long row.

> [!DEFINITION] Hidden size D
> How many numbers describe one token inside the model. ViT-B uses $$D = 768$$, like BERT-base. It is the same in every layer. That is what "constant latent vector size" means.

Start with a picture small enough for a pencil: 4×4 pixels, one colour, patches of 2×2.

$$
\begin{pmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{pmatrix}
\quad\longrightarrow\quad
\mathbf{x}_p = \begin{pmatrix} 1 & 2 & 5 & 6 \\ 3 & 4 & 7 & 8 \\ 9 & 10 & 13 & 14 \\ 11 & 12 & 15 & 16 \end{pmatrix}
$$

Each row of $$\mathbf{x}_p$$ is one patch. The first row is the top left square. All 16 numbers are still there. But 1 and 5, which were neighbours, are now two places apart.

Now the real sizes, with the paper's signs:

$$
N = \frac{HW}{P^2} = \frac{224 \times 224}{16^2} = \frac{50{,}176}{256} = 196, \qquad P^2 \cdot C = 16 \times 16 \times 3 = 768
$$

| Sign | Meaning |
|---|---|
| $$H, W$$ | height and width of the picture, both 224 |
| $$C$$ | number of colours, 3 |
| $$P$$ | side of a patch, 16. It is the "/16" in "ViT-B/16" |
| $$N$$ | number of patches, and so the length of the list |
| $$\mathbf{x}_p$$ | the matrix of all patches, $$N$$ rows of $$P^2 C$$ numbers |

The first formula is a count of areas: the picture has $$HW$$ pixels, and each patch takes $$P^2$$ of them. The number $$N$$ decides the cost, because attention compares every pair.

{{FIG:p2_reshape|The reshape of Section 3.1 drawn out. Left: the 224×224×3 picture as a 14×14 grid of 16-pixel patches (224/16 = 14 per side). Right: the matrix x_p with 196 rows and 768 columns; row 0 is the top-left patch, row 195 the bottom-right. N = 224·224/16² = 50,176/256 = 196.}}

<figure><img src="/img/papers/vit/p2-sample-grid.png" alt="The sample picture: two cats lying on a red sofa with remote controls, resized to 224 by 224 pixels and shown with a 14 by 14 grid of white lines marking the 16 by 16 pixel patches" loading="lazy" width="448" /><figcaption>Our test picture (from the `huggingface/cats-image` dataset) at 224×224 with the 196 patches marked. Each cell is one token for the model.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vt_patches"></div><figcaption>The reshape as a movement. Cut the picture into 196 patches, then let them walk into one row, left to right and top to bottom. The last step puts the [class] token in front, which makes 197.</figcaption></figure>

In PyTorch this takes two lines ([`vit_part2_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part2_math.py)). `unfold` cuts windows of 16 pixels with a step of 16, first down and then across. `permute` and `reshape` then make one row of each patch:

```python
patches = x.unfold(1, P, P).unfold(2, P, P)                      # (3, 14, 14, 16, 16)
patches = patches.permute(1, 2, 0, 3, 4).reshape(N, C * P * P)   # (196, 768): row n = patch n
```

```text
== 1. cut x (3, 224, 224) into 196 patches of 16x16x3 and flatten each to 768 numbers ==
  x.unfold -> (3, 14, 14, 16, 16)  (channels, 14 rows of patches, 14 columns, 16, 16)
  x_p = flattened patches: (196, 768)   (N = 196 patches, P^2*C = 768 numbers each)
  patch 0 (top-left corner), first 8 of its 768 numbers: [  0.114,   0.169,   0.184,   0.200,   0.208,   0.239,   0.231,   0.200]
  patch 0, number 0 is red channel, pixel (0,0): x[0,0,0] = 0.114; number 256 is green (0,0): -0.804; number 512 is blue (0,0): -0.545
  check: patch 17 (row 1, col 3) == x[:, 16:32, 48:64] flattened: True
```

The values were scaled first: each colour goes from 0 to 255 to the range $$[-1, 1]$$, by $$(v/255 - 0.5)/0.5$$. The first pixel is red: red 0.114, green −0.804, blue −0.545. That is the sofa.

The check on patch 17 confirms the order. Counting from 0, patch $$n$$ stands in row $$\lfloor n/14 \rfloor$$ and column $$n \bmod 14$$. For 17 that is row 1 and column 3.

{{FIG:p2_patch_flatten|One 16×16×3 patch becomes one row of 768 numbers: the 256 red values first, then 256 green, then 256 blue. The strip shows the real first 40 numbers of patch 0 (the red channel of pixel row 0, then the start of row 1); the darker the square, the larger the value.}}

## The projection: one matrix for every patch

Each row now meets the same learned matrix $$\mathbf{E}$$. One product does all 196 patches at once:

$$
\underbrace{\mathbf{x}_p}_{196 \times 768} \cdot \underbrace{\mathbf{E}}_{768 \times 768} = \underbrace{\mathbf{x}_p \mathbf{E}}_{196 \times 768}
$$

Each output number is a **dot product**: multiply the 768 pixels of a patch by the 768 numbers of one column of $$\mathbf{E}$$, and add. So each column of $$\mathbf{E}$$ asks one question about the patch. In our small example, a column $$(1, 1, -1, -1)$$ asks: is the top brighter than the bottom? For the first patch the answer is $$1 + 2 - 5 - 6 = -8$$, so no.

{{FIG:p2_E_matrix|The patch embedding is one matrix multiplication. x_p (196×768) times E (768×768) gives 196 patch embeddings of 768 numbers. E holds 768 × 768 = 589,824 weights plus a bias of 768, and it is the only thing the model learns about pixels before the Transformer.}}

For ViT-B/16 the matrix is square only by chance: $$P^2 C$$ and $$D$$ are both 768. ViT-B/32 has rows of $$32 \cdot 32 \cdot 3 = 3{,}072$$ numbers, so its $$\mathbf{E}$$ is $$3{,}072 \times 768$$.

### The code says "convolution"

The paper says "linear projection". The released code uses a **convolution**: 768 filters of 16×16 pixels that move in steps of 16. Both are the same computation. The step is as large as the filter, so each filter touches each patch exactly once. What it does there is a dot product with the patch.

We checked it. We turn the filters into a matrix, multiply the flattened patches, and compare:

```python
conv = model.vit.embeddings.patch_embeddings.projection    # Conv2d(3, 768, kernel_size=16, stride=16)
E = conv.weight.reshape(768, 768).T                        # (P²·C) × D: column d is filter d, flattened
ours = patches @ E + conv.bias                             # Eq. 1's x_p E, for all 196 patches
theirs = conv(pixel_values).flatten(2).transpose(1, 2)[0]  # what the library computes
print((ours - theirs).abs().max())
```

```text
== 2. the patch embedding E: the library's Conv2d(3, 768, kernel 16, stride 16) equals Linear(768 -> 768) on x_p ==
  conv weight (768, 3, 16, 16) reshaped to E (768, 768) (rows = the 768 pixel numbers of a patch, columns = D = 768)
  x_p E: (196 x 768) . (768 x 768) = (196, 768)
  max |difference|, our x_p E + b vs the library conv: 5.13e-06
  patch 0 embedding, first 6 of 768: [  0.058,  -0.024,  -0.248,   3.689,   0.356,   0.098]
```

A difference of $$5 \times 10^{-6}$$ is rounding in 32-bit numbers. So both names stand for the same $$768 \times 768 = 589{,}824$$ weights, plus 768 **bias** numbers that are added at the end. The equation in the paper leaves out the bias.

{{FIG:p2_conv_linear|Two views of the same patch embedding. Left: the library's convolution places a 16×16×3 filter on each patch with stride 16, so there is no overlap, and 768 filters give 768 numbers per patch. Right: Eq. 1's linear layer on the flattened rows. The weights are the same numbers reshaped; the outputs agree to 5e-6.}}

> [!TAKEAWAYS]
> - A picture of $$H \times W$$ pixels gives $$N = HW/P^2$$ patches: 196 for 224×224 pixels and patches of 16.
> - The reshape changes only the order of the numbers. Nothing is added or lost.
> - One matrix $$\mathbf{E}$$ turns each patch into a token. Each of its columns asks one question about the patch.
> - A convolution with filter 16 and step 16 is the same computation. Our result matched the library to $$5 \times 10^{-6}$$.

## Check yourself

<details><summary>Where is the red value of the pixel below the top left pixel of a patch?</summary>

The row starts with the 256 red values, one line of 16 pixels after another. So the pixel one line down is at place 16, counting from 0.

</details>

<details><summary>Why does a step of 16 matter for the convolution?</summary>

With a smaller step the filters would overlap, and a pixel would be used several times. With a step equal to the size, each pixel belongs to exactly one place. Only then is the convolution the same as "cut, flatten, multiply".

</details>

**Try it yourself.** In the small 4×4 example, a column of $$\mathbf{E}$$ is $$(1, -1, 1, -1)$$. What does it give for the four patches, and what does it ask?

<details><summary>Answer</summary>

For the first patch: $$1 - 2 + 5 - 6 = -2$$. All four give −2. It asks whether the left side is brighter than the right side. In this picture the right side is always brighter, by the same amount.

</details>

Next: the list still needs [a token that speaks for the picture, and a note for each place](vit-class-token-and-positions.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the official code](https://github.com/google-research/vision_transformer) · [ViT-B/16](https://huggingface.co/google/vit-base-patch16-224) · [vit_part2_math.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part2_math.py)

<!--PAGE
slug: vit-class-token-and-positions
title: "The Class Token and the Positions"
description: "Equation 1 of the paper: an extra token that will speak for the whole picture, and a learned vector for each place. With the real numbers of ViT-B/16."
covers: "§3.1, Equation 1"
-->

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

{{FIG:p2_class_pos|Equation 1 drawn with the real shapes. Top row: the learned class embedding and the 196 patch embeddings, 197 rows of 768. Middle: the 197 learned position rows. Bottom: their sum z_0. Below, the real first six numbers of the class position; our z_0 matches the library's embedding output to 5e-6.}}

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

<!--PAGE
slug: vit-attention-by-hand
title: "Attention by Hand, With Four Tokens"
description: "Appendix A of the paper, Equations 5 to 8, on an example small enough for a pencil: queries, keys, values, two heads, and a test that shows what attention cannot see."
covers: "Appendix A, Equations 5 to 8"
-->

Four people sit at a table. Each has a question, a label that says what they know, and a story to tell. Each person compares their question with every label. Then they listen most to the people whose labels fit. That is attention, and it is the only place in a Vision Transformer where patches exchange information.

The paper puts its formulas in Appendix A. How do they work, number by number? We use four tokens with six numbers each, all small and whole.

## Appendix A: the attention equations {§A}

> [!PAPER] · Appendix A
> [![Appendix A, Multihead Self-Attention: standard qkv self-attention is a popular building block. For each element in an input sequence z in R N by D, we compute a weighted sum over all values v in the sequence. The attention weights A i j are based on the pairwise similarity between two elements of the sequence and their respective query q i and key k j representations. Equation 5: q, k, v equals z U qkv, with U qkv in R D by 3 D h. Equation 6: A equals softmax of q k transpose over square root of D h, with A in R N by N. Equation 7: SA of z equals A v](/img/papers/vit/p2-appendix-a.png)](/img/papers/vit/p2-appendix-a.png)
>
> **What it says:** for each element of the input $$\mathbf{z} \in \mathbb{R}^{N \times D}$$, "we compute a weighted sum over all values $$\mathbf{v}$$ in the sequence", with weights $$A_{ij}$$ "based on the pairwise similarity between two elements of the sequence and their respective query $$\mathbf{q}^i$$ and key $$\mathbf{k}^j$$ representations". Then Equations 5, 6 and 7.
>
> **What it means:**
>
> Think of a library. Each token writes a question (its query), puts a label on its own shelf (its key), and keeps a book there (its value). A token compares its question with every label, and takes most from the books whose labels match best.
>
> Equations 5 to 7 are those steps, for one head. They define the one operation in the whole model that lets tokens interact. Everything else in ViT works on one token at a time.

> [!DEFINITION] Query, key and value
> Three vectors that are computed from each token. The **query** is what the token is looking for. The **key** is what it offers to be compared with. The **value** is what it hands over. The weight from token $$i$$ to token $$j$$ depends on how well $$i$$'s query fits $$j$$'s key.

> [!DEFINITION] Head
> One complete attention step with its own weights. A layer runs several heads side by side, 12 in ViT-B. So different heads can learn different ways to connect tokens.

### Equations 5 to 7: one head

First make queries, keys and values from the same input. Then score every pair, and turn the scores into weights. Last, take the weighted average of the values.

$$
[\mathbf{q}, \mathbf{k}, \mathbf{v}] = \mathbf{z}\,\mathbf{U}_{qkv}, \qquad \mathbf{U}_{qkv} \in \mathbb{R}^{D \times 3D_h}
$$

$$
A = \text{softmax}\!\left(\mathbf{q}\mathbf{k}^\top / \sqrt{D_h}\right), \qquad A \in \mathbb{R}^{N \times N}
$$

$$
\text{SA}(\mathbf{z}) = A\,\mathbf{v}
$$

| Sign | In ViT-B | Meaning |
|---|---|---|
| $$\mathbf{z}$$ | 197 × 768 | the input, one row for each token |
| $$\mathbf{U}_{qkv}$$ | 768 × 192 for one head | a learned matrix that makes all three at once. 192 is three times 64 |
| $$D_h$$ | 64 | the length of one query, key or value |
| $$\mathbf{q}\mathbf{k}^\top$$ | 197 × 197 | the dot product of each query with each key |
| $$A$$ | 197 × 197 | the weights. Each row adds up to 1 |
| $$\mathbf{v}$$ | 197 × 64 | the values |

The softmax works on each row: each score $$s_j$$ becomes $$e^{s_j} / \sum_m e^{s_m}$$. All weights are then positive, and a larger score gets a larger weight.

**Why divide by $$\sqrt{D_h}$$?** A dot product adds $$D_h$$ products. If the numbers in a query and a key are independent, with mean 0 and variance 1, each product has variance 1. Variances of independent terms add up, so the sum has variance $$D_h$$. Its typical size is $$\sqrt{D_h}$$, which is 8 for 64 numbers.

Scores of that size would push the softmax to give almost all weight to one token. Then the weights hardly react to small changes, and learning stalls. Dividing by $$\sqrt{D_h}$$ brings the typical size back to 1.

These are the formulas of the original Transformer, with other letters:

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3.2.1, Equation (1)
> [![Section 3.2.1 of Attention Is All You Need: in practice we compute the attention function on a set of queries simultaneously, packed together into a matrix Q; the keys and values are also packed into matrices K and V; Attention of Q, K, V equals softmax of Q K transpose over square root of d k, times V](/img/papers/vit/p2-ext-vaswani-eq1.png)](/img/papers/vit/p2-ext-vaswani-eq1.png)
>
> **What it says:** queries are "packed together into a matrix $$Q$$", keys and values into $$K$$ and $$V$$, and $$\text{Attention}(Q, K, V) = \text{softmax}(QK^T/\sqrt{d_k})\,V$$.
>
> **What it means:**
>
> This is scaled dot-product attention as the original Transformer paper writes it. Only the letters differ from ViT's Appendix A.
>
> ViT's $$\mathbf{q}, \mathbf{k}, \mathbf{v}, D_h$$ are $$Q, K, V, d_k$$. The paper changed nothing here, as Section 3 promised when it said it follows the original Transformer "as closely as possible".

### One head on four tokens

Now the small example: $$D = 6$$ and two heads, so $$D_h = 3$$. The code is [`vit_part2_attn.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part2_attn.py).

```text
== Eq. 5 to 8 on a tiny example: N = 4 tokens, D = 6, k = 2 heads, D_h = D/k = 3 ==
  z (the input, one row per token)  shape (4, 6)
       t0      0      1      0      0      1      0
       t1      0      1      1      1      2      1
       t2      1      1      1      0      0      0
       t3      2      2      2      1      2      1
-- head 1 --
  U_qkv (head 1): D x 3 D_h  shape (6, 9)
               0      1      0      0      0      0     -1      1      0
               1     -1      1      0      1      0      0      0      1
               0      1      0     -1      1      1     -1      1      0
               1      1     -1     -1      0     -1     -1     -1      0
               1      0      1      1     -1      0      0     -1     -1
               0     -1     -1      1      0     -1      0      0     -1
  [q, k, v] = z U_qkv  (the first 3 columns are q, the next 3 k, the last 3 v)  shape (4, 9)
       t0      2     -1      2      1      0      0      0     -1      0
       t1      4      0      1      1      0     -1     -2     -2     -2
       t2      1      1      1     -1      2      1     -2      2      1
       t3      5      2      2      0      2      0     -5      1     -1
  q k^T / sqrt(D_h) = q k^T / 1.732  shape (4, 4)   (row i = query of token i, column j = key of token j)
       t0  1.155  0.000 -1.155 -1.155
       t1  2.309  1.732 -1.732  0.000
       t2  0.577  0.000  1.155  1.155
       t3  2.887  1.732  0.577  2.309
  A = softmax(row by row)  shape (4, 4)
       t0  0.661  0.208  0.066  0.066
       t1  0.596  0.335  0.010  0.059
       t2  0.195  0.110  0.348  0.348
       t3  0.506  0.160  0.050  0.284
    row sums: [1.0, 1.0, 1.0, 1.0]
  SA(z) = A v  (row i = weighted average of the value rows, weights = row i of A)  shape (4, 3)
       t0 -0.876 -0.880 -0.416
       t1 -0.986 -1.185 -0.718
       t2 -2.653  0.629 -0.219
       t3 -1.840 -0.440 -0.553
```

Follow token t0 through the table.

1. **Its query.** Its row in $$\mathbf{z}$$ is $$(0, 1, 0, 0, 1, 0)$$. So it adds rows 2 and 5 of the first three columns of $$\mathbf{U}_{qkv}$$: $$(1, -1, 1) + (1, 0, 1) = (2, -1, 2)$$.
2. **One score.** Its own key is $$(1, 0, 0)$$. The dot product is $$2 \cdot 1 + (-1) \cdot 0 + 2 \cdot 0 = 2$$. Divided by $$\sqrt{3} = 1.732$$, that is 1.155.
3. **One weight.** The softmax over its row $$(1.155,\ 0,\ -1.155,\ -1.155)$$ gives:

$$
\frac{e^{1.155}}{e^{1.155} + e^{0} + e^{-1.155} + e^{-1.155}} = \frac{3.173}{3.173 + 1.000 + 0.315 + 0.315} = \frac{3.173}{4.803} = 0.661
$$

4. **One output number.** The first column of $$\mathbf{v}$$ is $$(0, -2, -2, -5)$$. So the output is $$0.661 \cdot 0 + 0.208 \cdot (-2) + 0.066 \cdot (-2) + 0.066 \cdot (-5) = -0.878$$. The program prints −0.876, because it keeps more digits of the weights.

Token t0 listens mostly to itself (0.661) and to t1 (0.208).

{{FIG:p2_tiny_attention|Head 1 of the tiny example as a picture. Left: the 4×4 scaled scores. Middle: softmax turns each row into weights that add up to 1. Right: the four value rows, and below them SA(z), each row a weighted average of the value rows. Orange cells are negative numbers.}}

## Equation 8: many heads

> [!PAPER] · Appendix A
> [![The second half of Appendix A: multihead self-attention (MSA) is an extension of SA in which we run k self-attention operations, called heads, in parallel, and project their concatenated outputs. To keep compute and number of parameters constant when changing k, D h (Eq. 5) is typically set to D over k. Equation 8: MSA of z equals the concatenation of SA 1 of z to SA k of z, times U msa, with U msa in R k D h by D](/img/papers/vit/p2-appendix-msa.png)](/img/papers/vit/p2-appendix-msa.png)
>
> **What it says:** MSA runs "$$k$$ self-attention operations, called 'heads', in parallel", and projects "their concatenated outputs". "To keep compute and number of parameters constant when changing $$k$$, $$D_h$$ (Eq. 5) is typically set to $$D/k$$." Then Equation 8.
>
> **What it means:**
>
> One head can learn one way of relating tokens, such as "look at your neighbour". Many heads side by side can learn many ways at once, like a team in which each member watches for something different.
>
> The rule $$D_h = D/k$$ keeps the size of the team fixed. That is why ViT-B has 12 heads of 64 numbers each: $$768/12 = 64$$. More heads means smaller heads, so the head count does not change the size of the model.

$$
\text{MSA}(\mathbf{z}) = [\text{SA}_1(\mathbf{z});\ \text{SA}_2(\mathbf{z});\ \cdots;\ \text{SA}_k(\mathbf{z})]\ \mathbf{U}_{msa}, \qquad \mathbf{U}_{msa} \in \mathbb{R}^{k \cdot D_h \times D}
$$

Each $$\text{SA}_h(\mathbf{z})$$ is the output of one head, $$N \times D_h$$. The brackets put the $$k$$ outputs side by side, which gives $$N \times k D_h$$ numbers. With $$D_h = D/k$$ that is $$N \times D$$ again. The matrix $$\mathbf{U}_{msa}$$ then mixes the heads.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Figure 2
> [![Figure 2 of Attention Is All You Need. Left: scaled dot-product attention as a flow of MatMul, Scale, optional Mask, SoftMax, MatMul over Q, K, V. Right: multi-head attention, where V, K and Q each pass through h parallel linear layers into h scaled dot-product attention blocks whose outputs are concatenated and passed through a final linear layer](/img/papers/vit/p2-ext-vaswani-fig2.png)](/img/papers/vit/p2-ext-vaswani-fig2.png)
>
> **What it says:** multi-head attention "consists of several attention layers running in parallel". Each head has its own linear projections of $$V, K, Q$$; the heads are concatenated and go through one more linear layer.
>
> **What it means:**
>
> This is the original drawing of one head (left) and of multi-head attention (right). The right half is Equation 8 as a picture: parallel heads, then a join, then one more linear layer.
>
> The "Mask (opt.)" box in the left half is the one piece ViT never uses. A model that writes text must hide the future words from each word. A picture has no future, so every patch may see every patch.

In the example, the second head has its own $$\mathbf{U}_{qkv}$$. Here are both outputs side by side, and the mix:

```text
-- Eq. 8 --
  [SA_1(z); SA_2(z)]  (the two heads side by side: 4 x 6)  shape (4, 6)
       t0 -0.876 -0.880 -0.416  0.727  0.760  0.367
       t1 -0.986 -1.185 -0.718  0.673  0.910  0.288
       t2 -2.653  0.629 -0.219  0.950  0.210  0.615
       t3 -1.840 -0.440 -0.553  0.884  0.769  0.653
  U_msa: k D_h x D = 6 x 6  shape (6, 6)
               0     -1      0      0      0      0
               0      1      0     -1     -1     -1
              -1     -1      0      1      1      0
               1      0      0      0     -1     -1
               0      0      0     -1     -1     -1
               1     -1      0      1      0      1
  MSA(z) = [SA_1(z); SA_2(z)] U_msa  shape (4, 6)
       t0  1.510  0.045  0.000  0.070 -1.023 -0.240
       t1  1.679  0.231  0.000 -0.155 -1.116 -0.110
       t2  1.784  2.885  0.000 -0.442 -2.007 -1.173
       t3  2.091  1.299  0.000 -0.228 -1.766 -0.560
```

Check the first number. The first row is $$(-0.876, -0.880, -0.416)$$ from head 1, then $$(0.727, 0.760, 0.367)$$ from head 2. The first column of $$\mathbf{U}_{msa}$$ is $$(0, 0, -1, 1, 0, 1)$$. So the result is $$0.416 + 0.727 + 0.367 = 1.510$$.

(The third column of our random matrix holds only zeros, so the third output is zero. A trained matrix would not do that.) The output has four rows of six numbers, like the input. So another layer can follow.

In the real ViT-B the shapes are larger, and nothing else changes:

{{FIG:p2_msa_shapes|The shapes inside multi-head self-attention for ViT-B/16. The normalised input (197×768) goes through 12 heads; in each, q, k and v are 197×64, the attention matrix is 197×197 with rows that sum to 1, and the output is 197×64. The 12 outputs are concatenated to 197×768 and multiplied by U_msa (768×768). Four 768×768 matrices and four biases make 2,362,368 attention parameters per layer.}}

## What attention cannot see

Shuffle the four tokens and run the same two heads again:

```text
== permutation equivariance: shuffle the input rows, the output rows shuffle the same way ==
  new order of the tokens: ['t2', 't0', 't3', 't1']
  MSA(z shuffled)  shape (4, 6)      (MSA(z) in the original order is printed in the Appendix A section)
       t2  1.784  2.885  0.000 -0.442 -2.007 -1.173
       t0  1.510  0.045  0.000  0.070 -1.023 -0.240
       t3  2.091  1.299  0.000 -0.228 -1.766 -0.560
       t1  1.679  0.231  0.000 -0.155 -1.116 -0.110
  MSA(z shuffled) == MSA(z) with its rows shuffled the same way: True   (max |difference| 4.8e-07)
  so without position embeddings the model cannot tell where a patch came from: only the set of patches matters.
  with a position row added before attention (z + E_pos), the shuffled run no longer matches: max |difference| 3.875
```

Compare this with the output before. The row of each token has the same numbers as before. Only the order of the rows has changed. This property is called **permutation equivariance**.

So attention alone cannot know where a patch stood in the picture. That is why ViT adds [a position vector to each token](vit-class-token-and-positions.md). With such vectors, the last line of the output says, the shuffled run differs by up to 3.875.

{{FIG:p2_permutation|Permutation equivariance in the tiny example. The four tokens go through multi-head self-attention in the original order (left) and in a shuffled order (right); the dashed lines join equal output rows. The numbers are identical, only the order moved. With a position row added to each token first, the two runs differ.}}

> [!TAKEAWAYS]
> - Each token makes a query, a key and a value. Query and key decide the weight, and the value is what moves.
> - $$A = \text{softmax}(\mathbf{q}\mathbf{k}^\top/\sqrt{D_h})$$, and the output is $$A\mathbf{v}$$: for each token, a weighted average of all values.
> - The division by $$\sqrt{D_h}$$ keeps the scores at a normal size, so the softmax stays able to learn.
> - Many heads run side by side on smaller vectors, $$D_h = D/k$$. Their outputs are joined and mixed by $$\mathbf{U}_{msa}$$.
> - Shuffle the tokens, and the outputs are shuffled in the same way. Attention does not see order.

## Check yourself

<details><summary>Which part of the formulas mixes different tokens?</summary>

Only the product $$A\mathbf{v}$$. Each row of $$A$$ takes numbers from all rows of $$\mathbf{v}$$. The matrices $$\mathbf{U}_{qkv}$$ and $$\mathbf{U}_{msa}$$ work on each token alone.

</details>

<details><summary>ViT-B could use 6 heads in place of 12. Would it have fewer weights?</summary>

No. With $$D_h = D/k$$ each head would have 128 numbers in place of 64. The matrices for all heads together stay 768 × 768.

</details>

**Try it yourself.** A token has the scores 1, 1 and 1 for three tokens, whose values are 3, 6 and 9. What is its output?

<details><summary>Answer</summary>

Equal scores give equal weights of 1/3. The output is $$(3 + 6 + 9)/3 = 6$$, the plain average.

</details>

Next: attention is half of a layer. We put [one whole layer together](vit-one-encoder-layer.md) and run it on a real picture.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [vit_part2_attn.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part2_attn.py)

<figure><img src="/img/papers/vit/part2_attn-run.png" alt="Terminal output of vit_part2_attn.py: the input z, U qkv, q k v, the scores, the softmax weights and SA of z for two heads, the concatenation and U msa, the hand check of one softmax entry and the permutation equivariance test" loading="lazy" /><figcaption>The real output of vit_part2_attn.py (first 60 lines).</figcaption></figure>

<!--PAGE
slug: vit-one-encoder-layer
title: "One Encoder Layer, Number by Number"
description: "Equations 2, 3 and 4 on a real photo: LayerNorm, attention, the residual path, the MLP with GELU, twelve times, and then the answer. Our own code matches the library at each step."
covers: "§3.1, Equations 2 to 4"
-->

A ViT has read a photo of two cats as 197 tokens: one [class] token and 196 patches, with 768 numbers each. Now twelve equal layers work on them. At the end the model says "Egyptian cat". What does one layer do to one token?

Here we compute it ourselves, in plain PyTorch, on the released ViT-B/16. After each step we compare with the library. If our numbers match, we have understood the layer.

## The encoder: LayerNorm, attention, MLP {§3.1}

> [!PAPER] · §3.1
> [![The fourth paragraph of Section 3.1: the Transformer encoder (Vaswani et al., 2017) consists of alternating layers of multiheaded self-attention (MSA, see Appendix A) and MLP blocks (Eq. 2, 3). Layernorm (LN) is applied before every block, and residual connections after every block (Wang et al., 2019; Baevski and Auli, 2019)](/img/papers/vit/p2-vit-encoder.png)](/img/papers/vit/p2-vit-encoder.png)
> [![The paragraph continues at the top of page 4: the MLP contains two layers with a GELU non-linearity, followed by Equations 1 to 4](/img/papers/vit/p2-eq1-4.png)](/img/papers/vit/p2-eq1-4.png)
>
> **What it says:** the encoder "consists of alternating layers of multiheaded self-attention (MSA, see Appendix A) and MLP blocks (Eq. 2, 3)". "Layernorm (LN) is applied before every block, and residual connections after every block", citing Wang et al. (2019) and Baevski and Auli (2019) for this pre-norm arrangement. "The MLP contains two layers with a GELU non-linearity."
>
> **What it means:**
>
> This is the standard Transformer encoder with two later changes. First, LayerNorm comes *before* each block, not after it. The two cited papers found that training works better in this order, above all for deep models. BERT and the 2017 Transformer normalise after.
>
> Think of the residual path as a main road and each block as a side road. In pre-norm, each side road cleans its own traffic before it joins, and the main road changes only by addition. The second change is the curve in the MLP: GELU in place of ReLU. The rest is the 2017 design. The four equations then write the whole model down in symbols.

> [!DEFINITION] Residual connection
> Add the input of a block to its output: $$y = F(x) + x$$. Here $$x$$ is the input and $$F(x)$$ what the block computes. The block learns only a correction, and information can flow straight through the stack. The two plus signs in Figure 1 are residual connections.

> [!DEFINITION] LayerNorm, before or after
> **LayerNorm** brings the numbers of one token to mean 0 and spread 1, and then rescales them with learned numbers. In **pre-norm**, as in ViT, it stands at the entrance of each block. The main path is then never rescaled. In **post-norm**, as in BERT, it stands after the addition.

> [!DEFINITION] MLP
> Two linear layers with a curve between them, used on each token alone. In ViT-B the sizes are 768, 3,072 and 768 again. This part of the layer does not look at other tokens.

{{FIG:p2_encoder_block|One encoder layer, left to right. The input from the previous layer goes through LayerNorm and multi-head self-attention and is added back to itself (Eq. 2, the first residual arc), then through LayerNorm and the MLP and is added back again (Eq. 3, the second arc). Every box keeps the shape 197×768. LayerNorm and the MLP work on one token at a time; only MSA mixes tokens.}}

## Equation 2: LayerNorm, attention, residual

In one sentence: normalise every token, let the tokens look at each other, and add the result to what came in.

$$
\mathbf{z}'_\ell = \text{MSA}(\text{LN}(\mathbf{z}_{\ell-1})) + \mathbf{z}_{\ell-1}, \qquad \ell = 1 \dots L
$$

Here $$\mathbf{z}_{\ell-1}$$ is what the layer before gave, and $$\mathbf{z}'_\ell$$ is the half-finished result. LN is LayerNorm, and MSA is [multi-head attention](vit-attention-by-hand.md). Each term has the shape 197 × 768, so they can be added. ViT-B has $$L = 12$$ layers.

### LayerNorm by hand

For the $$D$$ numbers $$x$$ of one token:

$$
\mu = \frac{1}{D}\sum_{i=1}^{D} x_i, \qquad \sigma = \sqrt{\frac{1}{D}\sum_{i=1}^{D}(x_i - \mu)^2 + \epsilon}, \qquad \text{LN}(x)_i = \gamma_i\,\frac{x_i - \mu}{\sigma} + \beta_i
$$

| Sign | Meaning |
|---|---|
| $$\mu$$ | the mean of the numbers of this token |
| $$\sigma$$ | their spread (standard deviation) |
| $$\epsilon$$ | a tiny number, here $$10^{-12}$$, so that we never divide by 0 |
| $$\gamma_i, \beta_i$$ | learned numbers, one pair for each place $$i$$, the same for all tokens |

Take a token of four numbers, $$(1, 3, 5, 7)$$. The mean is 4. The squared distances are 9, 1, 1 and 9, with mean 5, so $$\sigma = 2.236$$. The result, before $$\gamma$$ and $$\beta$$, is $$(-1.342, -0.447, 0.447, 1.342)$$.

Now the [class] token on its way into layer 1:

```python
v = z0[0]                                                  # the [class] token, 768 numbers
ln = model.vit.layers[0].layernorm_before
mu, var = v.mean(), ((v - v.mean()) ** 2).mean()
ours = ln.weight * (v - mu) / torch.sqrt(var + 1e-12) + ln.bias
```

```text
  LayerNorm of the [class] token (768 numbers), eps = 1e-12:
    input, first 6:            [  0.020,   0.030,  -0.534,  -0.001,   0.811,   0.108]
    mean mu = 0.0034   variance = 0.0349   std = sqrt(var + eps) = 0.1869
    (x - mu)/std, first 6:     [  0.086,   0.141,  -2.875,  -0.023,   4.320,   0.561]
    gamma, first 6:            [  0.156,   0.191,   0.033,   0.119,   0.065,   0.126]
    beta, first 6:             [  0.008,   0.016,   0.091,   0.067,   0.007,  -0.034]
    gamma*(..)+beta, first 6:  [  0.022,   0.043,  -0.005,   0.064,   0.287,   0.036]
    library LayerNorm:         [  0.022,   0.043,  -0.005,   0.064,   0.287,   0.036]   max |difference| 6.0e-08
```

Check the fifth number: $$(0.811 - 0.0034)/0.1869 = 4.321$$, and $$0.065 \times 4.321 + 0.007 = 0.288$$. The program prints 0.287, from unrounded numbers. The $$\gamma$$ shown are small, 0.033 to 0.191. So this model makes the numbers much smaller before attention sees them.

{{FIG:p2_layernorm|LayerNorm step by step on the first six of the 768 numbers of the class token: the input, minus the mean (0.0034), divided by the standard deviation (0.1869), times the learned gamma, plus the learned beta. Orange cells are negative. Our hand computation matches the library to 6e-8.}}

### Attention on the real picture

Three matrices make queries, keys and values. Each result is cut into 12 heads of 64 numbers. In each head, the 197 scores of a token are divided by $$\sqrt{64} = 8$$ and go through a softmax:

```python
lay = model.vit.layers[0]; at = lay.attention
q = ln1 @ at.q_proj.weight.T + at.q_proj.bias          # (197, 768); the same for k and v
qh, kh, vh = (t.view(197, 12, 64).transpose(0, 1) for t in (q, k, v))   # (12, 197, 64)
scores = qh @ kh.transpose(1, 2) / 8.0                 # (12, 197, 197)
A = torch.softmax(scores, -1)                          # every row sums to 1
SA = A @ vh                                            # (12, 197, 64)
concat = SA.transpose(0, 1).reshape(197, 768)          # the 12 heads side by side
msa = concat @ at.o_proj.weight.T + at.o_proj.bias     # U_msa
z_prime = msa + z0                                     # Eq. 2
```

We print the weights of the [class] token in layer 1:

```text
  q = LN(z_0) W_q + b_q: (197, 768)  (the same for k and v); split into 12 heads of 64: (12, 197, 64)
  head 1: q_class . k_j / sqrt(64) for all 197 tokens j: (197,); first 6 scores: [  5.125,  -0.698,  -0.880,  -0.946,  -1.040,  -1.146]
  softmax -> weights, first 6: [  0.761,   0.002,   0.002,   0.002,   0.002,   0.001]   sum of all 197 = 1.0000   max 0.7613   min 0.0005
  the 6 largest weights of the [class] query in head 1 of layer 1:
    token   0  weight 0.7613   [class] itself
    token  14  weight 0.0026   patch  13 = grid row  0, col 13
    token   1  weight 0.0023   patch   0 = grid row  0, col  0
    token 109  weight 0.0022   patch 108 = grid row  7, col 10
    token  13  weight 0.0021   patch  12 = grid row  0, col 12
    token 153  weight 0.0020   patch 152 = grid row 10, col 12
  weight on [class] itself: 0.7613;  on all 196 patches together: 0.2387
  weight of the [class] query on itself in each of the 12 heads of layer 1: 0.76 0.90 0.78 0.11 0.90 0.65 0.79 0.02 0.82 1.00 0.37 0.39
  head 8 spreads the [class] query most (self weight 0.022); its top-5 patches:
    token   0  weight 0.0219   [class] itself
    token   8  weight 0.0146   patch   7 = grid row  0, col  7
    token   3  weight 0.0122   patch   2 = grid row  0, col  2
    token   7  weight 0.0122   patch   6 = grid row  0, col  6
    token   4  weight 0.0120   patch   3 = grid row  0, col  3
```

Two things to notice. First, the [class] token scores 5.125 against itself and about −1 against the others shown. After the softmax it keeps 0.761 of the weight for itself. In 8 of the 12 heads it keeps 0.65 or more. Heads 4, 8, 11 and 12 look outward more.

Second, even head 8, which looks outward most, gives no patch much: at most 0.0146. Its four strongest patches lie in the top row, on the red sofa behind the cats. But that whole row gets only about 15% of the weight on patches. This is only layer 1, and there is no "cat detector" yet. [Where the Model Looks](vit-where-the-model-looks.md) follows the attention through all layers.

{{FIG:p2_cls_attention|The class token's 196 patch weights in layer 1, drawn on the 14×14 grid, for two heads of the real model. Head 1 (left) puts 0.76 on the class token itself and at most 0.0026 on any patch. Head 8 (right) puts only 0.022 on itself and spreads its weight over the whole picture. Its four strongest patches are in the top row. Each heatmap is scaled to its own largest weight.}}

{{FIG:p2_attn_on_grid|Head 8 of layer 1 on top of the patch grid of the picture, with the four strongest patches outlined and numbered. All four are in the top row (patches 7, 2, 6 and 3 of row 0). The largest weight is only 0.0146, because this head spreads its attention widely.}}

Now mix the heads, and add what came in:

```text
  SA_1 for [class] = sum_j A_0j v_j: (64,), first 6: [ -0.019,   0.029,  -0.053,   0.131,  -0.007,   0.001]
  concat of 12 heads: (197, 768);  times U_msa (768, 768) + bias: (197, 768)
  Eq. 2: z'_1 = MSA + z_0, [class] first 6: [ -0.178,  -0.015,  -0.848,  -0.393,   0.661,   0.162]
```

## Equation 3: LayerNorm, MLP, residual

In one sentence: normalise again, send each token through the same small network, and add the result.

$$
\mathbf{z}_\ell = \text{MLP}(\text{LN}(\mathbf{z}'_\ell)) + \mathbf{z}'_\ell, \qquad \ell = 1 \dots L
$$

The MLP is $$\text{GELU}(x W_1 + b_1)\, W_2 + b_2$$. $$W_1$$ has the shape 768 × 3,072 and $$W_2$$ the shape 3,072 × 768, and $$b_1$$ and $$b_2$$ are biases. Without a curve between them, two matrices in a row would be no more than one matrix. The curve is GELU:

$$
\text{GELU}(x) = x \cdot \Phi(x), \qquad \Phi(x) = \tfrac{1}{2}\left(1 + \operatorname{erf}\!\left(x/\sqrt{2}\right)\right)
$$

Here erf is a standard function that every maths library has. $$\Phi(x)$$ is the probability that a normal random number is smaller than $$x$$. It is near 0 for very negative $$x$$, 0.5 at 0, and near 1 for large $$x$$. So GELU lets large positive numbers through and brings very negative ones close to 0. Its simpler cousin is ReLU, $$\max(0, x)$$.

```text
  GELU(x) = x * Phi(x) at a few values, against torch.nn.functional.gelu:
    x:                 -3.00   -2.00   -1.00   -0.50    0.00    0.50    1.00    2.00    3.00
    Phi(x):           0.0013  0.0228  0.1587  0.3085  0.5000  0.6915  0.8413  0.9772  0.9987
    x*Phi(x):        -0.0040 -0.0455 -0.1587 -0.1543  0.0000  0.3457  0.8413  1.9545  2.9960
    F.gelu(x):       -0.0040 -0.0455 -0.1587 -0.1543  0.0000  0.3457  0.8413  1.9545  2.9960
    relu(x):          0.0000  0.0000  0.0000  0.0000  0.0000  0.5000  1.0000  2.0000  3.0000
```

By hand: $$\text{GELU}(-1) = -1 \times 0.1587 = -0.159$$, where ReLU would give 0. And $$\text{GELU}(2) = 2 \times 0.9772 = 1.954$$ (1.955 with more digits), close to the 2 of ReLU. Now the [class] token in layer 1:

```python
ln2 = lay.layernorm_after(z_prime)                               # second LayerNorm, own gamma and beta
h = ln2 @ lay.mlp.fc1.weight.T + lay.mlp.fc1.bias                # (197, 3072)
mlp = gelu_exact(h) @ lay.mlp.fc2.weight.T + lay.mlp.fc2.bias    # (197, 768)
z1 = mlp + z_prime                                               # Eq. 3
```

```text
  LN(z'_1) [class] first 6:   [ -0.055,  -0.043,  -0.247,   0.003,   0.249,   0.020]
  MLP: LN(z') W_1 + b_1 -> (197, 3072); GELU; W_2 + b_2 -> (197, 768)
  [class] before GELU, first 6: [ -2.016,  -2.504,   0.053,  -1.484,  -0.649,   0.060]
  [class] after GELU, first 6:  [ -0.044,  -0.015,   0.028,  -0.102,  -0.168,   0.031]
  share of the 3072 numbers that are positive before GELU ([class]): 0.071
  Eq. 3: z_1 = MLP + z'_1, [class] first 6: [ -0.212,  -0.046,  -0.840,  -0.748,   0.774,   0.083]
  max |difference|, our z_1 vs the library hidden_states[1]: 6.68e-06
  max |difference|, our head-1 weights vs the library attentions[0] (all 12 heads): 2.68e-06
```

Only 7.1% of the 3,072 hidden numbers are positive before GELU. The others come out small, between −0.17 and 0. Our result matches the library to $$6.7 \times 10^{-6}$$. So Equations 2 and 3 really are the complete layer.

{{FIG:p2_mlp_gelu|Left: the MLP block of one layer, 768 numbers widened to 3,072 by W₁, passed through GELU and narrowed back to 768 by W₂; 4,722,432 parameters per layer, two thirds of the layer. Right: the GELU curve x·Φ(x) computed in code, with ReLU dashed; GELU(−1) = −0.159 and GELU(2) = 1.955.}}

## Twelve layers

The same two equations run 12 times. Each layer has its own weights. We compare after every layer:

```text
== 5. all 12 layers, our loop vs the library ==
  layer  1: z_1 (197, 768)   max |difference| vs hidden_states[1]: 6.68e-06   (largest value in z_1:    21.2, so relative 3.1e-07)
  layer  2: z_2 (197, 768)   max |difference| vs hidden_states[2]: 8.34e-06   (largest value in z_2:    23.7, so relative 3.5e-07)
  layer  3: z_3 (197, 768)   max |difference| vs hidden_states[3]: 9.54e-06   (largest value in z_3:    24.1, so relative 4.0e-07)
  layer  4: z_4 (197, 768)   max |difference| vs hidden_states[4]: 8.39e-05   (largest value in z_4:    56.0, so relative 1.5e-06)
  layer  5: z_5 (197, 768)   max |difference| vs hidden_states[5]: 9.16e-04   (largest value in z_5:   336.9, so relative 2.7e-06)
  layer  6: z_6 (197, 768)   max |difference| vs hidden_states[6]: 1.50e-03   (largest value in z_6:   989.2, so relative 1.5e-06)
  ... (layers 7 to 11: 1.65e-03 to 1.77e-03, relative 1.0e-06 to 1.1e-06)
  layer 12: z_12 (197, 768)   max |difference| vs hidden_states[12]: 1.83e-03   (largest value in z_12:  1699.6, so relative 1.1e-06)
  the final logits from our z_12 vs the library differ by at most 2.86e-06 (see step 6)
```

The difference grows from $$7 \times 10^{-6}$$ to $$1.8 \times 10^{-3}$$. That is not a mistake in the equations. The tokens of a trained ViT hold a few very large numbers, up to 1,700 in layer 12 against 21 in layer 1. A 32-bit number keeps about seven digits, so the rounding grows with the size. Divided by the largest value, the difference stays at a few millionths or less in every layer.

## Equation 4: the image representation

After the last layer, normalise the [class] token once more. That vector stands for the picture:

$$
\mathbf{y} = \text{LN}(\mathbf{z}_L^0)
$$

The upper 0 picks the [class] row, and $$L$$ the last layer. The 196 patch rows are not used any more. The head then gives the scores: $$\text{logits} = \mathbf{y}\,W_{\text{head}} + b_{\text{head}}$$, with a matrix of 768 × 1,000.

```python
y = model.vit.layernorm(zL[0])                                 # Eq. 4, 768 numbers
logits = y @ model.classifier.weight.T + model.classifier.bias # (1000,)
probs = torch.softmax(logits, -1)
```

```text
== 6. Eq. 4: y = LN(z_L^0), then the classification head ==
  z_L^0 (the [class] token after 12 layers), first 6: [  2.313,   5.512,  11.788,   0.577,   6.548,  -2.913]   mean 0.073 var 34.490
  y = LN(z_L^0), first 6: [  0.294,   0.835,   1.904,   0.081,   1.039,  -0.518]   max |difference| vs the library: 3.81e-06
  head of the fine-tuned checkpoint: Linear(in_features=768, out_features=1000, bias=True)   (one linear layer, as Section 3.1 says for fine-tuning)
  logits = y W_head + b: (1000,)   max |difference| vs model.logits: 2.86e-06
  top-5 ImageNet classes:
     0.937  class 285  Egyptian cat
     0.038  class 281  tabby, tabby cat
     0.014  class 282  tiger cat
     0.003  class 287  lynx, catamount
     0.001  class 284  Siamese cat, Siamese
```

"Egyptian cat", with 0.937, and the next four guesses are all cats. Between the pixels and this answer there were only matrix products, LayerNorm, softmax and GELU.

> [!TAKEAWAYS]
> - A layer has two halves: attention mixes the tokens, and the MLP works on each token alone. Each half starts with LayerNorm and ends with an addition.
> - Each step keeps the shape 197 × 768, so layers can be stacked.
> - In layer 1 the [class] token mostly looks at itself: 0.76 of the weight in head 1.
> - After 12 layers, only the [class] row is read. One linear layer gives 1,000 scores.
> - Our own code matched the library: layer 1 to $$6.7 \times 10^{-6}$$, the final scores to $$2.9 \times 10^{-6}$$.

## Check yourself

<details><summary>Which of LayerNorm, attention and MLP could run if the picture had only one patch?</summary>

All of them. But attention would only mix the [class] token and that patch. LayerNorm and the MLP never look at other tokens, so nothing changes for them.

</details>

<details><summary>Why add the input back after each block?</summary>

A block then only has to learn a correction. If it has nothing useful to add, it can give values near 0 and do no harm. Information and learning signals also have a direct way through all 12 layers.

</details>

**Try it yourself.** Apply LayerNorm to $$(2, 4)$$, with $$\gamma = 1$$ and $$\beta = 0$$.

<details><summary>Answer</summary>

The mean is 3. The squared distances are 1 and 1, so $$\sigma = 1$$. The result is $$(-1, 1)$$. Any two different numbers give −1 for the smaller and 1 for the larger, which shows how much LayerNorm takes away.

</details>

Next: where do [86 million weights](vit-sizes-patches-and-weights.md) come from, and what does "/16" have to do with the cost?

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [LayerNorm](https://arxiv.org/abs/1607.06450) · [GELU](https://arxiv.org/abs/1606.08415) · [vit_part2_math.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part2_math.py)

<figure><img src="/img/papers/vit/part2_math-run.png" alt="Terminal output of vit_part2_math.py: the picture and model configuration, the 196 patches and the first numbers of patch 0, the conv-equals-linear check, Equation 1 with the class token and position numbers, LayerNorm by hand, the attention of head 1 and head 8 of layer 1 for the class token, GELU values, the twelve layers compared with the library, Equation 4 and the top-5 classes, the head and pooler check and the parameter counts" loading="lazy" /><figcaption>The real output of vit_part2_math.py (first 60 lines).</figcaption></figure>

<!--PAGE
slug: vit-sizes-patches-and-weights
title: "Base, Large, Huge: Sizes, Patches and Weights"
description: "How to read a name like ViT-L/16. Table 1 of the paper, a formula that counts all 86,567,656 weights, and why a smaller patch makes a model dearer but not larger."
covers: "§4.1 (Model Variants), Table 1"
-->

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

{{FIG:p2_table1_blocks|Table 1 as three stacks of blocks, one block per layer, block width proportional to D. ViT-Base: 12 layers of 768. ViT-Large: 24 of 1,024. ViT-Huge: 32 of 1,280. Under each, the paper's parameter count and ours without a classification head.}}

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

{{FIG:p3_seq_len|Patch size and resolution set the work, not the size of the model. For each variant, the bar is the forward compute of one picture in billions of operations (our estimate from the shapes) at 224 and at 384 pixels, with the sequence length written beside it. ViT-B/16 costs about 4 times ViT-B/32; going from 224 to 384 costs about 3 times more again.}}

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

{{FIG:p2_params|Where the 86,567,656 parameters of ViT-B/16 sit. The MLP blocks hold 56.67 million (65.5%), attention 28.35 million (32.7%), the embeddings (E, the class token and the 197 position rows) only 0.74 million, the head 0.77 million and all 25 LayerNorms 0.04 million.}}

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

<!--PAGE
slug: vit-what-is-built-in-and-the-hybrid
title: "What Is Built In, and the Hybrid"
description: "A CNN holds its rules about pictures in every layer. ViT holds them in two places. What are they, and what changes when a ResNet does the first steps of seeing?"
covers: "§3.1 (Inductive bias, Hybrid Architecture), §4.1 (hybrids)"
-->

Mix up the patches of a photo in the same way for every training picture. A convolutional network (CNN) is then in trouble, because its filters expect neighbours to be neighbours. A Vision Transformer (ViT) would not notice at all. How much does ViT know about pictures before training, and where does that knowledge sit?

The paper answers in one paragraph. Then it describes a mixed model, a **hybrid**, in which a CNN does the first steps.

## Inductive bias {§3.1}

> [!PAPER] · §3.1, Inductive bias
> [![The Inductive bias paragraph: we note that Vision Transformer has much less image-specific inductive bias than CNNs. In CNNs, locality, two-dimensional neighborhood structure, and translation equivariance are baked into each layer throughout the whole model. In ViT, only MLP layers are local and translationally equivariant, while the self-attention layers are global. The two-dimensional neighborhood structure is used very sparingly: in the beginning of the model by cutting the image into patches and at fine-tuning time for adjusting the position embeddings for images of different resolution. Other than that, the position embeddings at initialization time carry no information about the 2D positions of the patches and all spatial relations between the patches have to be learned from scratch](/img/papers/vit/p2-inductive.png)](/img/papers/vit/p2-inductive.png)
>
> **What it says:** ViT "has much less image-specific inductive bias than CNNs". In a CNN, "locality, two-dimensional neighborhood structure, and translation equivariance are baked into each layer". In ViT "only MLP layers are local and translationally equivariant, while the self-attention layers are global". The 2D grid is used "very sparingly": when "cutting the image into patches" and at fine-tuning time when "adjusting the position embeddings for images of different resolution". The position embeddings "at initialization time carry no information about the 2D positions of the patches", so "all spatial relations between the patches have to be learned from scratch".
>
> **What it means:**
>
> This paragraph restates the thesis of the introduction in the words of the model. A CNN has its assumptions about pictures built into every layer. ViT uses the grid of the picture in only two places: the cut into patches, and the resizing of position embeddings at fine-tuning time.
>
> That is the mechanism behind the paper's main finding. Less built-in knowledge means more must be learned from data. So ViT loses on small datasets and wins on huge ones, as [the data experiment](vit-how-much-data.md) shows.
>
> It also tells you where to look for the learned knowledge: in the position embeddings and the attention patterns. [Filters and Positions](vit-filters-and-positions.md) looks there.

> [!DEFINITION] Inductive bias
> What a design assumes about the data before it sees any. A CNN assumes that near pixels matter most, and that a cat is a cat wherever it stands.

> [!DEFINITION] Translation equivariance
> Shift the input, and the output shifts in the same way, and nothing else changes. A convolution has this property, because it uses the same filter at every place. [A test with real numbers](vit-inductive-bias.md) shows it.

Two claims in this paragraph can be checked in the numbers of [one encoder layer](vit-one-encoder-layer.md).

- **"Only MLP layers are local and translationally equivariant."** The MLP works on one token at a time, with the same weights for every token. Move a token to another place, and its output moves with it. This holds for shifts by whole patches. A shift of 5 pixels changes what is inside each patch.
- **"The self-attention layers are global."** In the row of the [class] token that we printed, every one of the 197 weights was above zero. The smallest was 0.0005. So every token can reach every token in one step.

And the positions? They are 197 separate learned rows, random at the start. Nothing in the equations says that row 15 lies below row 1.

Now the puzzle from the start of this page has an answer. If every training picture is mixed in the same way, the position vectors simply end up mixed in the same way too. Every other weight can stay as it is. For a CNN there is no such way out.

{{FIG:p2_inductive_bias|The two places where the 2D structure of the picture enters ViT, highlighted: cutting into 16×16 patches at the start, and the 2D interpolation of position embeddings when fine-tuning at a new resolution. The embedding and the encoder in between carry no built-in knowledge of the grid; the position rows start random and the global attention treats all patches alike.}}

Here is the comparison in one table:

| | CNN | ViT |
|---|---|---|
| Near pixels belong together | in every layer | only inside a patch |
| The picture has rows and columns | in every layer | when patches are cut, and when positions are stretched |
| A shift changes nothing but the place | in every layer, roughly | in the patch layer and the MLPs, by whole patches |
| All else | | must be learned from data |

The second place, stretching the positions for a larger picture, is worked out in [Adapting ViT to a New Task](part-3-fine-tuning-and-setup.md).

## Hybrid architecture {§3.1}

> [!PAPER] · §3.1, Hybrid Architecture
> [![The Hybrid Architecture paragraph: as an alternative to raw image patches, the input sequence can be formed from feature maps of a CNN (LeCun et al., 1989). In this hybrid model, the patch embedding projection E (Eq. 1) is applied to patches extracted from a CNN feature map. As a special case, the patches can have spatial size 1x1, which means that the input sequence is obtained by simply flattening the spatial dimensions of the feature map and projecting to the Transformer dimension. The classification input embedding and position embeddings are added as described above](/img/papers/vit/p2-hybrid.png)](/img/papers/vit/p2-hybrid.png)
>
> **What it says:** "the input sequence can be formed from feature maps of a CNN". The projection $$\mathbf{E}$$ "is applied to patches extracted from a CNN feature map". In the special case of "spatial size 1x1" patches, the sequence is "obtained by simply flattening the spatial dimensions of the feature map and projecting to the Transformer dimension". The class embedding and position embeddings "are added as described above".
>
> **What it means:**
>
> This paragraph defines the third model family of the paper, next to the ResNet and the pure ViT. In the hybrid, a CNN does the first steps of seeing, and its output grid becomes the tokens.
>
> It is the "CNN + attention" family of Section 2, built inside ViT's own design so that the three families can be compared fairly. In [the scaling study](part-5-scaling-and-inside-vit.md), the hybrid wins at small compute budgets. With more compute, the difference vanishes.

> [!DEFINITION] Feature map and CNN stage
> A **feature map** is the output of a convolutional layer: a grid of places, each with a vector of numbers. A **stage** is a group of layers that work on one grid size. Between stages, each side of the grid is halved.

In numbers: a ResNet can turn the 224×224×3 picture into a grid of 14×14 places with 1,024 numbers each. Read each place as one "patch" of size 1×1. That gives 196 tokens of 1,024 numbers, and $$\mathbf{E}$$ has the shape 1,024 × 768. Everything after that is the same as in a plain ViT.

{{FIG:p2_hybrid|The hybrid architecture. The picture goes through ResNet stages; the 14×14×1024 feature map is read as 196 one-by-one patches of 1,024 numbers; E (now 1,024 × 768) projects them; the class token and position embeddings are added; and the same encoder follows. Everything after E is identical to the plain ViT.}}

## The hybrids: which ResNet stage feeds ViT {§4.1}

> [!PAPER] · §4.1, Model Variants
> [![For the hybrids, we feed the intermediate feature maps into ViT with patch size of one pixel. To experiment with different sequence lengths, we either (i) take the output of stage 4 of a regular ResNet50 or (ii) remove stage 4, place the same number of layers in stage 3 (keeping the total number of layers), and take the output of this extended stage 3. Option (ii) results in a 4x longer sequence length, and a more expensive ViT model](/img/papers/vit/p3-hybrid-stages.png)](/img/papers/vit/p3-hybrid-stages.png)
>
> **What it says:** the hybrids read a CNN feature map "with patch size of one 'pixel'". Either "(i) take the output of stage 4 of a regular ResNet50" or "(ii) remove stage 4, place the same number of layers in stage 3", and "take the output of this extended stage 3". Option (ii) "results in a 4x longer sequence length".
>
> **What it means:**
>
> [Part 2](part-2-the-model.md) defined the hybrid: a ResNet does the first steps of seeing, and each position of its feature map becomes a token. This paragraph says which feature map. A ResNet halves its grid at each stage, so the later the stage, the shorter the sequence.
>
> Option (ii) is a clever trade. Moving stage 4's layers into stage 3 keeps the CNN's depth but skips the last halving. The grid stays at 14 × 14, so the hybrid gets 196 tokens, the same as ViT-B/16. The Transformer part then costs about four times as much as in option (i).

A real ResNet-50 shows the four grids for one picture:

```text
== 2. the hybrid: which ResNet-50 stage feeds ViT ==
  stage 1 output:  256 channels x 56 x 56 -> as 1x1 patches:  3136 tokens of 256 numbers
  stage 2 output:  512 channels x 28 x 28 -> as 1x1 patches:   784 tokens of 512 numbers
  stage 3 output: 1024 channels x 14 x 14 -> as 1x1 patches:   196 tokens of 1024 numbers
  stage 4 output: 2048 channels x  7 x 7  -> as 1x1 patches:    49 tokens of 2048 numbers
  option (i), stage 4: 49 tokens; option (ii), extended stage 3: 196 tokens = x4 (the "4x longer sequence")
  microsoft/resnet-50 is a standard ResNet: it has 53 BatchNorm2d layers (BiT replaces each with Group Norm)
```

{{FIG:p3_hybrid|The four stages of ResNet-50 on a 224×224 picture. Each stage halves the grid: 56×56, 28×28, 14×14, 7×7. Option (i) reads stage 4: 49 tokens. Option (ii) moves stage 4's layers into stage 3 and reads its 14×14 grid: 196 tokens, four times longer, as many as ViT-B/16.}}

Why does the paper care about this choice? It wants to test different lengths of the list of tokens. Option (i) gives 49 tokens, as many as ViT-B/32. Option (ii) gives 196, as many as ViT-B/16. In [the scaling study](part-5-scaling-and-inside-vit.md), the hybrid wins when the models are small. For the largest models, the ResNet in front brings almost nothing.

One possible reading: the ResNet adds built-in knowledge, and a large model with enough data learns it alone. The paper does not test this, and calls the result "somewhat surprising".

> [!TAKEAWAYS]
> - A CNN has its assumptions about pictures in every layer. ViT uses the 2D grid in two places: when it cuts patches, and when it stretches the positions.
> - The MLP works on each token alone. Attention connects all tokens in one step.
> - A hybrid takes its tokens from the grid of a CNN. Each place of the grid is one token.
> - Stage 4 of a ResNet-50 gives 49 tokens. An extended stage 3 gives 196, four times more.

## Check yourself

<details><summary>Does a hybrid still need position embeddings?</summary>

Yes. Its tokens also go through attention, which does not see order. The paper adds the [class] token and the positions in the same way as in the plain model.

</details>

<details><summary>Why not feed the output of stage 1 into ViT?</summary>

It has 56 × 56 = 3,136 places. Attention would compare $$3{,}136^2 \approx 9.8$$ million pairs in each head, against 38,416 for 196 tokens.

</details>

**Try it yourself.** A ResNet gives a grid of 7×7 places with 2,048 numbers each. How many tokens does ViT-B read, and what is the shape of $$\mathbf{E}$$?

<details><summary>Answer</summary>

$$7 \times 7 = 49$$ tokens, and 50 with the [class] token. $$\mathbf{E}$$ has the shape 2,048 × 768.

</details>

Next: a trained ViT meets a new task. [What do we keep, and what do we throw away?](part-3-fine-tuning-and-setup.md)

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [ResNet](https://arxiv.org/abs/1512.03385) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py)

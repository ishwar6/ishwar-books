---
title: "The Mask Decoder: Seven Tokens Draw a Mask"
description: "Seven small vectors meet 4,096 notes about the photo, and out comes a mask. We rebuild the decoder by hand, match the real one to 0.0004 and see that a mask is one dot product at each pixel."
part: 3.3
covers: "§3 (Mask decoder), Appendix A (Lightweight mask decoder), Figure 14"
date: 2026-10-17
tags: [sam, segmentation, vision-transformer, attention, computer-vision]
---

In a paint shop, you hold a colour card next to a wall and ask one question at every spot: does it match? If somebody hands you another card, the same wall gives other answers.

SAM draws a mask in this way. It already has the notes of the image encoder, 64 × 64 vectors that describe the photo, and the click as a few more vectors. The **mask decoder** must turn them into a card for "the thing that you meant". **How do a handful of tokens learn what to look for, and how does a card become a mask?**

## The mask decoder {§3}

> [!PAPER] · §3 · page 5
> [![The Mask decoder paragraph of Section 3: output token, modified transformer decoder, cross-attention in two directions, dynamic linear classifier](/img/papers/sam/p3-mask-decoder.png)](/img/papers/sam/p3-mask-decoder.png)
>
> **What it says:** the decoder maps "the image embedding, prompt embeddings, and an output token to a mask". It is "a modification of a Transformer decoder block [103] followed by a dynamic mask prediction head". The block uses "cross-attention in two directions (prompt-to-image embedding and vice-versa)". At the end, "an MLP maps the output token to a dynamic linear classifier, which then computes the mask foreground probability at each image location".
>
> **What it means:**
>
> The decoder has a strange job. Its inputs are a few tokens and a large grid, and its output is a picture-sized mask. The paragraph gives the plan in three steps.
>
> First, the tokens and the image talk to each other, in both directions, for two rounds. Second, the image grid is made larger again. Third, a special token, the "output token", turns into a small filter. The filter is applied at every pixel, and the result is the mask.
>
> "Dynamic linear classifier" is the clever part. A normal classifier has fixed weights after training. Here the weights of the last layer are *computed* for each prompt, from the output token. A click on an ear makes an "ear detector"; a click on a remote makes a "remote detector". The same decoder can draw any object, because it builds the right detector on the fly.

Appendix A draws the decoder in Figure 14:

> [!PAPER] · Figure 14 · page 16
> [![Figure 14 of the paper: the mask decoder. On the left, the image embedding (256x64x64) and the output tokens plus prompt tokens (N tokens x 256) enter an inner block repeated two times, with four steps from bottom to top: self attn., token to image attn., mlp, image to token attn. On the right, the image embedding goes through a 2x conv. trans. block; the tokens go through a final token to image attn.; each output token per mask goes through an mlp, and a dot product per mask gives the masks; the IoU output token goes through an mlp and gives the IoU scores. The caption says that a two-layer decoder updates both the image embedding and prompt tokens via cross-attention, then the image embedding is upscaled, from which the updated output tokens are used to dynamically predict masks](/img/papers/sam/p3-figure14.png)](/img/papers/sam/p3-figure14.png)
>
> **What it says:** "A two-layer decoder updates both the image embedding and prompt tokens via cross-attention. Then the image embedding is upscaled, from which the updated output tokens are used to dynamically predict masks." At every attention layer, "positional encodings are added to the image embedding, and the entire original prompt token (including position encoding) is re-added to the token queries and keys".
>
> **What it means:**
>
> Read the figure as two lanes. The top lane carries the image embedding, 256 × 64 × 64. The bottom lane carries the tokens. The darker box in the middle is one decoder layer, and "x2" says that SAM runs it two times.
>
> On the right, the lanes separate. The image lane goes up through "2x conv. trans.", which makes the grid larger. The token lane meets the image once more, then splits. Each mask token goes through its own MLP and meets the large grid in a "dot product per mask". The IoU token goes through a different MLP and gives the scores.

Before we read the four steps, we need the word "token" in its exact meaning here:

> [!PAPER] · §A · page 16
> [![Appendix A: the learned output token, analogous to the class token of ViT](/img/papers/sam/p3-a-decoder-1.png)](/img/papers/sam/p3-a-decoder-1.png)
>
> **What it says:** before the decoder runs, SAM inserts "a learned output token embedding that will be used at the decoder's output, analogous to the [class] token in [33]". The prompt embeddings and the output tokens together are the "tokens".
>
> **What it means:**
>
> An output token is an empty notebook that SAM sends into the meeting. It carries no information about this picture at the start: it is the same learned vector for every picture and every click. During the decoder, it collects information from the prompt tokens and from the image. At the end, SAM reads the notebook and draws the mask from it.
>
> ViT uses the same trick for classification: an extra **[class] token** collects a summary of the picture, and the classifier reads only that token. SAM has five such notebooks. Three are for the three answers to a doubtful click. A fourth is for a single answer, when many prompts leave no doubt. The fifth is for the scores: SAM's guess of the IoU of each mask, its overlap with the right mask divided by their total area.

Our run lists the tokens that enter the decoder for the click on the ear:

```text
tokens: 5 output tokens (1 IoU + 4 mask) + 2 prompt tokens = (1, 7, 256)
image: embedding + dense prompt, flattened: (1, 4096, 256)  (the 64 x 64 grid as 4,096 vectors)
```

Seven tokens on one side, 4,096 image vectors on the other side. Now the four steps:

> [!PAPER] · §A · page 16
> [![Appendix A: the four steps of each decoder layer, and a two-layer decoder](/img/papers/sam/p3-a-decoder-steps.png)](/img/papers/sam/p3-a-decoder-steps.png)
>
> **What it says:** each decoder layer performs four steps: "(1) self-attention on the tokens, (2) cross-attention from tokens (as queries) to the image embedding, (3) a point-wise MLP updates each token, and (4) cross-attention from the image embedding (as queries) to tokens". Each step has "a residual connection [49], layer normalization, and a dropout [93] of 0.1 at training". "We use a two-layer decoder."
>
> **What it means:**
>
> Picture a meeting between seven detectives (the tokens) and a wall with 4,096 notes, one for each place of the photo (the image vectors). Each step is one part of the meeting:
>
> 1. **The detectives talk to each other** (self-attention). The output tokens learn where the click is and what kind of click it is.
> 2. **The detectives look at the wall** (token-to-image attention). Each token asks a question, and the image vectors answer. The mask tokens collect what the image looks like near the click.
> 3. **Each detective thinks alone** (MLP). Each token passes through a small network by itself, with no exchange.
> 4. **The wall looks at the detectives** (image-to-token attention). Now the image vectors ask, and the tokens answer. Each image vector learns about the prompt: "someone clicked on an ear near here".
>
> In step 2, the score table has 7 rows and 4,096 columns, and 7 tokens change. In step 4, it has 4,096 rows and 7 columns, and 4,096 image vectors change.
>
> Step 4 is the new idea, and it gives the name "two-way". A standard transformer decoder only lets the tokens read the image. SAM also lets the image read the tokens. So after two layers, the image grid itself knows about the click, and the final dot product can use that knowledge at every pixel.

<figure class="fig"><svg viewBox="0 0 780 450" role="img" aria-label="One two-way layer of the mask decoder. Step 1: the 7 tokens attend to each other. Step 2: the tokens attend to the 4,096 image vectors. Step 3: an MLP updates each token. Step 4: the image vectors attend to the tokens. Steps 1 to 3 change the tokens, step 4 changes the image."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">One layer of the mask decoder (the decoder has two)</text><rect class="box-1" x="20.0" y="40.0" width="150.0" height="56.0" rx="8"/><text class="t-note" x="95.0" y="62.0" text-anchor="middle">tokens</text><text class="t-tick" x="95.0" y="82.0" text-anchor="middle">7 × 256</text><rect class="box-2" x="610.0" y="40.0" width="150.0" height="56.0" rx="8"/><text class="t-note" x="685.0" y="62.0" text-anchor="middle">image</text><text class="t-tick" x="685.0" y="82.0" text-anchor="middle">4,096 × 256</text><rect class="box-1" x="200.0" y="114.0" width="380.0" height="50.0" rx="8"/><text class="t-note" x="214.0" y="135.0" text-anchor="start">1  self-attention</text><text class="t-tick" x="214.0" y="153.0" text-anchor="start">each token looks at the 7 tokens</text><text class="t-muted" x="566.0" y="135.0" text-anchor="end">tokens ask, tokens answer</text><rect class="box-3" x="200.0" y="176.0" width="380.0" height="50.0" rx="8"/><text class="t-note" x="214.0" y="197.0" text-anchor="start">2  token-to-image attention</text><text class="t-tick" x="214.0" y="215.0" text-anchor="start">each token looks at the 4,096 image vectors</text><text class="t-muted" x="566.0" y="197.0" text-anchor="end">tokens ask, image answers</text><rect class="box-1" x="200.0" y="238.0" width="380.0" height="50.0" rx="8"/><text class="t-note" x="214.0" y="259.0" text-anchor="start">3  MLP</text><text class="t-tick" x="214.0" y="277.0" text-anchor="start">each token alone: 256 → 2,048 → 256</text><text class="t-muted" x="566.0" y="259.0" text-anchor="end">no mixing</text><rect class="box-3" x="200.0" y="300.0" width="380.0" height="50.0" rx="8"/><text class="t-note" x="214.0" y="321.0" text-anchor="start">4  image-to-token attention</text><text class="t-tick" x="214.0" y="339.0" text-anchor="start">each image vector looks at the 7 tokens</text><text class="t-muted" x="566.0" y="321.0" text-anchor="end">image asks, tokens answer</text><line class="edge" x1="95.0" y1="98.0" x2="198.0" y2="139.0" marker-end="url(#ah)"/><line class="edge" x1="95.0" y1="98.0" x2="198.0" y2="201.0" marker-end="url(#ah)"/><line class="edge" x1="685.0" y1="98.0" x2="582.0" y2="201.0" marker-end="url(#ah)"/><line class="edge" x1="95.0" y1="98.0" x2="198.0" y2="263.0" marker-end="url(#ah)"/><line class="edge" x1="582.0" y1="325.0" x2="685.0" y2="360.0" marker-end="url(#ah)"/><line class="edge" x1="198.0" y1="325.0" x2="95.0" y2="360.0" marker-end="url(#ah)"/><rect class="box-1" x="20.0" y="362.0" width="150.0" height="50.0" rx="8"/><text class="t-note" x="95.0" y="383.0" text-anchor="middle">new tokens</text><text class="t-tick" x="95.0" y="401.0" text-anchor="middle">7 × 256</text><rect class="box-2" x="610.0" y="362.0" width="150.0" height="50.0" rx="8"/><text class="t-note" x="685.0" y="383.0" text-anchor="middle">new image</text><text class="t-tick" x="685.0" y="401.0" text-anchor="middle">4,096 × 256</text><text class="t-muted" x="390.0" y="436.0" text-anchor="middle">Steps 1 to 3 change the tokens. Step 4 changes the image. Each step: + residual, then layer norm.</text></svg><figcaption>One layer of the mask decoder. Steps 1 to 3 update the 7 tokens: they talk to each other, read the 4,096 image vectors, and each passes through an MLP. Step 4 updates the image: each image vector reads the tokens. The decoder runs this layer two times.</figcaption></figure>

> [!DEFINITION] Self-attention and cross-attention
> In **self-attention**, the queries, keys and values all come from the same set of tokens. In **cross-attention**, the queries come from one set and the keys and values from another set. In step 2, the tokens ask and the image answers. In step 4, the image asks and the tokens answer.

> [!DEFINITION] Residual connection
> A shortcut that adds the input of a step to its output: new = old + step(old). The step only has to learn a *change*, and the old information has a direct way through. Almost all deep networks use it.

To check that we understand the four steps, we wrote the decoder again by hand, with the model's own weights. Then we compared our result with the model's output. The core is a few lines:

```python
def attend(mod, q, k, v):      # SAM's attention: project, 8 heads, softmax(q k^T / sqrt(d)) v, join, project
    Q, K, V = mod.q_proj(q), mod.k_proj(k), mod.v_proj(v)
    ...
q = tokens
for i, L in enumerate(decoder.transformer.layers):       # two layers
    if i == 0: q = L.layer_norm1(attend(L.self_attn, q, q, q))                                       # step 1, first layer
    else:      q = L.layer_norm1(q + attend(L.self_attn, q + tokens, q + tokens, q))                 # step 1, second layer
    q = L.layer_norm2(q + attend(L.cross_attn_token_to_image, q + tokens, keys + kpe, keys))         # step 2
    q = L.layer_norm3(q + L.mlp(q))                                                                  # step 3
    keys = L.layer_norm4(keys + attend(L.cross_attn_image_to_token, keys + kpe, q + tokens, q))      # step 4
```

Here `q` is the 7 tokens and `keys` is the 4,096 image vectors. `tokens` is the original tokens, and `kpe` is the positional code of each image cell. In the first layer, step 1 is simpler: nothing is added back, because `q` still *is* the original tokens. The output:

```text
  layer 1, step 1: self-attention among the 7 tokens         (1, 7, 256)
  layer 1, step 2: tokens attend to the 4,096 image vectors  (1, 7, 256)
  layer 1, step 3: MLP on each token                         (1, 7, 256)
  layer 1, step 4: image vectors attend to the tokens        (1, 4096, 256)
  layer 2, step 1: self-attention among the 7 tokens         (1, 7, 256)
  layer 2, step 2: tokens attend to the 4,096 image vectors  (1, 7, 256)
  layer 2, step 3: MLP on each token                         (1, 7, 256)
  layer 2, step 4: image vectors attend to the tokens        (1, 4096, 256)
  final: tokens attend to the image once more                (1, 7, 256)
  upscale: transposed conv 2x2, stride 2                     (1, 64, 128, 128)
  upscale: transposed conv 2x2, stride 2                     (1, 32, 256, 256)
  4 mask tokens through their MLPs                           (1, 4, 32)
  dot product with every pixel vector -> 4 masks             (1, 4, 256, 256)
  IoU token through the IoU head -> 4 scores                 (1, 4)
our hand-written decoder vs the model: masks max difference 3.66e-04, scores max difference 1.19e-07
```

Over all three masks, the largest difference between our logits and the model's is 0.0004. The scores agree to the seventh decimal place. So we have the whole decoder: the two layers, and the steps after them.

Look at the code again. After that first step, every attention call adds `tokens` to the token side and `kpe` to the image side. The paper explains why:

> [!PAPER] · §A · page 16
> [![Appendix A: positional encodings and the original prompt tokens are re-added at every attention layer](/img/papers/sam/p3-a-decoder-pe.png)](/img/papers/sam/p3-a-decoder-pe.png)
>
> **What it says:** "the positional encodings are added to the image embedding whenever they participate in an attention layer". Also, "the entire original prompt tokens (including their positional encodings) are re-added to the updated tokens". This "allows for a strong dependence on both the prompt token's geometric location and type".
>
> **What it means:**
>
> Attention by itself has no sense of place. It treats the 4,096 image vectors as a bag, with no order. If the positions go in only once, at the start, the decoder can lose them as the vectors change from step to step.
>
> So SAM pins the address on again before every attention step. The image vectors get their cell codes, and the tokens get their original values, with the click's code inside. Think of a guide who repeats "we are at the ear" before every question. The answer can never drift away from the place of the click.

We counted the weights of each piece of the decoder:

```text
weights of the mask decoder:
  output tokens (1 IoU + 4 mask, x 256)           1,280
  two-way layer 1                             1,579,520
  two-way layer 2                             1,579,520
  final token-to-image attention + norm         132,224
  upscaling (2 transposed convs + norm)          73,952
  4 mask MLPs (256 -> 256 -> 256 -> 32)         559,232
  IoU head (256 -> 256 -> 256 -> 4)             132,612
  total                                       4,058,340
  inside one two-way layer: self-attention 263,168, token-to-image attention 131,712, MLP 256 -> 2048 -> 256 1,050,880, image-to-token attention 131,712, 4 layer norms 2,048
attention widths: self-attention q, k, v = 256 (8 heads of 32); cross-attention q, k, v = 128 (8 heads of 16)
```

Appendix A gives the sizes behind these counts: width 256, an MLP of 2,048 numbers inside, and 8 heads in each attention. The MLP holds two thirds of each layer's weights, but it touches only the 7 tokens, so it is cheap. The two cross-attentions touch all 4,096 image vectors, so the team halved their width to 128. The whole decoder, 4.06 million weights, is smaller than one block of the image encoder (19.7 million).

## From tokens to a mask

After the two layers, the decoder has 7 updated tokens and an updated 64 × 64 grid. One cell of the grid covers 16 × 16 pixels, which is too coarse for an exact edge. So the decoder first makes the grid larger:

> [!PAPER] · §A · pages 16 and 17
> [![Appendix A: the image embedding is upsampled by 4× with two transposed convolutional layers](/img/papers/sam/p3-a-upsample-1.png)](/img/papers/sam/p3-a-upsample-1.png)
>
> [![Appendix A, page 17: a final token-to-image attention, a 3-layer MLP per output token, and a point-wise product that gives the mask](/img/papers/sam/p3-a-upsample-2.png)](/img/papers/sam/p3-a-upsample-2.png)
>
> [![Appendix A: the transposed convolutions are 2×2, stride 2, with 64 and 32 output channels](/img/papers/sam/p3-a-transposed.png)](/img/papers/sam/p3-a-transposed.png)
>
> **What it says:** SAM upsamples "the updated image embedding by 4×" with two transposed convolutions, "2×2, stride 2 with output channel dimensions of 64 and 32". Then "the tokens attend once more to the image embedding". Each output token goes through "a small 3-layer MLP". The mask is "a spatially point-wise product between the upscaled image embedding and the MLP's output".
>
> **What it means:**
>
> Each transposed convolution doubles the width and the height of the grid: 64 to 128 to 256. At the same time, it reduces the numbers at each cell: 256 to 64 to 32. So the decoder trades depth for detail. Each pixel of the 256 × 256 grid gets a short description of 32 numbers.
>
> The mask token goes through its own small MLP and becomes 32 numbers too. Now the two sides have the same length, and SAM takes their dot product at every one of the 65,536 places. The result is one number at each place: the mask, at a quarter of the 1024 × 1024 input size. At the end, SAM scales the masks back to the size of the photo.

> [!DEFINITION] Transposed convolution
> A learned step that makes a grid larger. A 2 × 2 transposed convolution with stride 2 changes each cell into a 2 × 2 block of new cells, with learned weights. The grid becomes two times wider and two times higher.

The dot product is the "dynamic linear classifier" of §3. Here is its equation, for mask $$k$$ at pixel $$(i, j)$$:

$$
m_k(i, j) = \mathbf{w}_k \cdot \mathbf{f}(i, j) = \sum_{c=1}^{32} w_{k,c} \, f_c(i, j), \qquad p_k(i, j) = \sigma\big(m_k(i, j)\big) = \frac{1}{1 + e^{-m_k(i, j)}}
$$

This is the card from the paint shop. The mask token describes the object that the user wants, as 32 numbers: the card. Each pixel has its own description, also 32 numbers. At each pixel, SAM holds the card next to the pixel and asks "how well do they match?". The dot product is that match.

Read it from left to right:

- $$m_k(i, j)$$ is the raw score of mask $$k$$ at pixel $$(i, j)$$, the **logit**. Positive means "inside", negative means "outside".
- $$\mathbf{w}_k$$ is the card: the 32 numbers that the MLP made from mask token $$k$$. It is the same at all pixels, and it changes with the prompt.
- $$\mathbf{f}(i, j)$$ is the description of the pixel: the 32 numbers of the upscaled grid. It is the same for all masks.
- The sum multiplies the 32 pairs and adds the products.
- $$\sigma$$, the **sigmoid**, changes the logit into a probability between 0 and 1. A logit of 0 gives 0.5.

A tiny example with 3 numbers in place of 32. Let the card be $$\mathbf{w} = (2, -1, 0.5)$$. A pixel with $$\mathbf{f} = (0.3, 0.2, 0.4)$$ gets $$m = 0.6 - 0.2 + 0.2 = 0.6$$, so $$p = \sigma(0.6) = 0.646$$: probably inside. A pixel with $$\mathbf{f} = (-0.1, 0.5, 0)$$ gets $$m = -0.2 - 0.5 + 0 = -0.7$$, so $$p = 0.332$$: probably outside.

Now the real numbers from the ear click, at three places. The decoder draws on a grid of 256 × 256 cells, so each photo pixel first becomes a cell. We multiply by 1.6 and divide by 4: pixel (275, 62) lies in cell (110, 24). Later, SAM enlarges the grid to the size of the photo, which changes the values a little.

```text
the dynamic dot product: mask logit at pixel = (32 numbers from the mask token) . (32 numbers of the upscaled pixel)
  mask token 1, first 4 numbers w = -139.524, -5.909, -194.530, +5.933;  pixel at the ear, first 4 numbers f = -0.053, +0.129, -0.145, +0.372
  the 3 largest products w_i f_i: i=20: +278.544 x +0.109 = +30.370, i=2: -194.530 x -0.145 = +28.284, i=13: +191.332 x +0.139 = +26.634
  ear       photo (275, 62)   -> 256 grid (110,  24):  mask 1 (ear) logit  +33.97 -> p 1.000;   mask 3 (cat) logit   +9.90 -> p 1.000
  cat body  photo (120, 220)  -> 256 grid ( 48,  88):  mask 1 (ear) logit  -22.51 -> p 0.000;   mask 3 (cat) logit   +4.14 -> p 0.984
  blanket   photo (250, 400)  -> 256 grid (100, 160):  mask 1 (ear) logit  -35.86 -> p 0.000;   mask 3 (cat) logit  -10.85 -> p 0.000
```

<figure class="fig"><svg viewBox="0 0 790 318" role="img" aria-label="The dynamic dot product. Each mask token goes through a small MLP and becomes 32 numbers w. Each pixel of the upscaled image has 32 numbers f. The mask logit is the dot product. At the ear pixel both masks are positive; at the cat body only the cat mask is positive; at the blanket both are negative."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">A mask token becomes a 32-number filter; each pixel has 32 numbers</text><rect class="box-3" x="20.0" y="40.0" width="170.0" height="60.0" rx="8"/><text class="t-note" x="105.0" y="62.0" text-anchor="middle">mask token (256)</text><text class="t-tick" x="105.0" y="82.0" text-anchor="middle">→ its own 3-layer MLP</text><line class="edge" x1="192.0" y1="70.0" x2="226.0" y2="70.0" marker-end="url(#ah)"/><rect class="box-on" x="228.0" y="40.0" width="150.0" height="60.0" rx="8"/><text class="t-note" x="303.0" y="62.0" text-anchor="middle">w: 32 numbers</text><text class="t-tick" x="303.0" y="82.0" text-anchor="middle">one per mask</text><rect class="box-2" x="420.0" y="40.0" width="170.0" height="60.0" rx="8"/><text class="t-note" x="505.0" y="62.0" text-anchor="middle">upscaled image</text><text class="t-tick" x="505.0" y="82.0" text-anchor="middle">32 × 256 × 256</text><line class="edge" x1="592.0" y1="70.0" x2="626.0" y2="70.0" marker-end="url(#ah)"/><rect class="box-2" x="628.0" y="40.0" width="140.0" height="60.0" rx="8"/><text class="t-note" x="698.0" y="62.0" text-anchor="middle">f: 32 numbers</text><text class="t-tick" x="698.0" y="82.0" text-anchor="middle">at each pixel</text><text class="t-on" x="390.0" y="132.0" text-anchor="middle">mask logit at a pixel = w · f = w₁f₁ + w₂f₂ + … + w₃₂f₃₂</text><text class="t-tick" x="30.0" y="160.0" text-anchor="start">pixel of the photo</text><text class="t-tick" x="300.0" y="160.0" text-anchor="middle">mask 1 (the ear)</text><text class="t-tick" x="560.0" y="160.0" text-anchor="middle">mask 3 (the cat)</text><rect class="box" x="20.0" y="174.0" width="750.0" height="30.0" rx="6"/><text class="t-note" x="30.0" y="194.0" text-anchor="start">ear (275, 62)</text><text class="t-on" x="300.0" y="194.0" text-anchor="middle">logit +33.97  →  p = 1.000</text><text class="t-on" x="560.0" y="194.0" text-anchor="middle">logit +9.90  →  p = 1.000</text><rect class="box" x="20.0" y="212.0" width="750.0" height="30.0" rx="6"/><text class="t-note" x="30.0" y="232.0" text-anchor="start">cat body (120, 220)</text><text class="t-tick" x="300.0" y="232.0" text-anchor="middle">logit -22.51  →  p = 0.000</text><text class="t-on" x="560.0" y="232.0" text-anchor="middle">logit +4.14  →  p = 0.984</text><rect class="box" x="20.0" y="250.0" width="750.0" height="30.0" rx="6"/><text class="t-note" x="30.0" y="270.0" text-anchor="start">blanket (250, 400)</text><text class="t-tick" x="300.0" y="270.0" text-anchor="middle">logit -35.86  →  p = 0.000</text><text class="t-tick" x="560.0" y="270.0" text-anchor="middle">logit -10.85  →  p = 0.000</text><text class="t-muted" x="20.0" y="304.0" text-anchor="start">Positive logit: the pixel is in the mask. The same pixel vectors serve all masks; only w changes.</text></svg><figcaption>The dynamic dot product at three pixels. At the ear, both the ear mask and the cat mask are positive. On the cat's body, only the cat mask is positive (+4.14). On the blanket, both are negative. The pixel descriptions are the same for every mask; only the 32 numbers of the mask token change.</figcaption></figure>

The table reads like a sentence. At the ear, both cards match: the ear is part of the ear and part of the cat. On the body, the ear card says "no" (−22.51) and the cat card says "yes" (+4.14). On the blanket, both cards say "no". The pixel descriptions did not change between the two masks. Only the card changed.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_sm_card"></div><figcaption>Each tile is a pixel, and its height is the match with the card of a mask token. Tiles above zero turn amber: they are the mask. Change the card from the ear to the cat. The pixels are the same, but other ones rise.</figcaption></figure>

The card's numbers are large (−139.5, −194.5) and the pixel numbers are small (−0.053, −0.145). Their products are large: the three largest products alone add up to more than 85. (The output shows rounded factors. The products come from the exact ones.) The other 29 products pull the sum back to 33.97. So the logits are often far from 0, and the sigmoid gives almost exactly 0 or 1. A logit near 0 means that the model is unsure there, usually near an edge.

Where do the mask tokens look? The last token-to-image attention shows it. We averaged its 8 heads for each mask token:

<figure><img src="/img/papers/sam/p3-token-attention.png" alt="Three dark copies of the photo, each with a bright heat map. For mask tokens 1 and 2, a small bright spot sits on the left cat's ear, at the click. For mask token 3, a weaker glow spreads over the head and the body of the left cat" loading="lazy" /><figcaption>The final token-to-image attention of the three mask tokens, averaged over the 8 heads (brighter = more attention, square-root scale). The ear tokens 1 and 2 put up to 0.217 of their attention on one cell near the click. The cat token 3 spreads its attention: its strongest cell gets only 0.023.</figcaption></figure>

The ear tokens look at one small place. The cat token spreads its attention over the cat, because its answer is large. Nobody told the tokens to do this. Training discovered it.

> [!TAKEAWAYS] Key takeaways
> - **The decoder is two-way.** In each of two layers, the tokens talk, the tokens read the image, each token thinks alone, and the image reads the tokens.
> - **Seven tokens for one click:** one for the scores, four for masks, and two for the click. They meet 4,096 image vectors.
> - **A mask is a dot product.** Each mask token becomes 32 numbers, and each pixel of the 256 × 256 grid has 32 numbers.
> - **Same pixels, other card.** On the cat's body, the ear token gives −22.51 and the cat token gives +4.14.
> - **It is small:** 4.06 million weights, less than one block of the image encoder. Our own version matches it to 0.0004.

## Check yourself

<details>
<summary>The card is (2, −1, 0.5) and a pixel is (0.5, 0.5, 0). Is the pixel inside the mask?</summary>

$$m = 1 - 0.5 + 0 = 0.5$$. It is positive, so yes, with $$p = \sigma(0.5) = 0.622$$.

</details>

<details>
<summary>What does step 4 add that a standard decoder does not have?</summary>

The image vectors read the tokens. So the grid itself knows about the click before the dot product uses it.

</details>

<details>
<summary>Why does SAM add the position codes again before every attention step?</summary>

Attention has no sense of place. If the address went in only once, it could fade as the vectors change.

</details>

## Try it yourself

Keep the two example pixels and take the card $$(-2, 1, 0.5)$$. The first pixel now gets $$-0.6 + 0.2 + 0.2 = -0.2$$ and the second one $$0.2 + 0.5 + 0 = 0.7$$. So the two have changed places, and you touched only the card. Find a card that puts both pixels inside.

**Next:** [How SAM learns](sam-how-sam-learns.md) shows how the three answers stay different from each other.


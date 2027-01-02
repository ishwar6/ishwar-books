---
title: "The Model: How SAM Reads a Photo"
description: "SAM reads a photo once, with 637 million weights, and writes down 64 × 64 short notes about it. We open that reader, work one attention step by hand and see why 28 of its 32 blocks look through small windows."
part: 3.1
covers: "Figure 4, §3 (Image encoder), Appendix A (Image encoder)"
date: 2026-10-17
tags: [sam, segmentation, vision-transformer, attention, computer-vision]
---

A librarian reads a thick book once and writes a card about every page. After that, each visitor gets an answer in a second, because the librarian looks only at the cards.

SAM, the model of the Segment Anything paper, works on a photo in the same way. A large network, the **image encoder**, reads the photo once. Then each click gets its answer from the notes. **What does this reader look like, and how can it read a megapixel without drowning in comparisons?** We follow the numbers through the released SAM ViT-H.

## Figure 4: the model in one picture {§Figure 4}

> [!PAPER] · Figure 4 · page 5
> [![Figure 4 of the paper: a photo of scissors goes into a large green box, the image encoder, which outputs an image embedding drawn as a column of small squares. A mask enters through a conv block and is added to the embedding. Points, a box and text go into the prompt encoder. The mask decoder takes both and outputs three masks of the scissors, each with a score. The caption says that a heavyweight image encoder outputs an image embedding that can then be efficiently queried by a variety of input prompts to produce object masks at amortized real-time speed, and that for ambiguous prompts SAM can output multiple valid masks and associated confidence scores](/img/papers/sam/p3-figure4.png)](/img/papers/sam/p3-figure4.png)
>
> **What it says:** "A heavyweight image encoder outputs an image embedding that can then be efficiently queried by a variety of input prompts to produce object masks at amortized real-time speed. For ambiguous prompts corresponding to more than one object, SAM can output multiple valid masks and associated confidence scores."
>
> **What it means:**
>
> Follow the figure from left to right. The photo goes into the large green box, the image encoder. Out comes the image embedding, drawn as a column of small squares. That column is the summary of the picture that every later step reads.
>
> The key word in the caption is "queried". The embedding is the box of cards that the encoder writes once. Each prompt is a visitor who asks one question: "which pixels belong to the thing at this point?" The original cards stay in the box. Each question works on a copy, so the encoder never has to write them again, and each question is cheap.
>
> Two paths bring the prompt in. Points, boxes and text go through the prompt encoder. A rough mask takes a different path: a small "conv" block, and then a plus sign that adds it to the embedding. At the right end, three masks of the same scissors come out, each with a score. One prompt, several valid answers.

Section 3 names the three components with one adjective each: "an image encoder, a flexible prompt encoder, and a fast mask decoder". The encoder gets no adjective, because it may be slow: it runs once for each picture. Section 3 gives the summary and Appendix A the details, so we read the two together.

The figure below is Figure 4 again, with the real shapes that we measured in the released model. Each number in it comes from our script.

<figure class="fig"><svg viewBox="0 0 780 372" role="img" aria-label="SAM with the real shapes. The image encoder turns the 640 by 480 photo into 3 by 1024 by 1024 pixels, then 64 by 64 by 1280 patch vectors, then 32 blocks (28 windowed, 4 global) and a neck, giving the 256 by 64 by 64 image embedding. For each prompt, the prompt encoder makes tokens, and the mask decoder makes 3 masks of 256 by 256 and 3 scores."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Image encoder: once per picture</text><rect class="box" x="14.0" y="36.0" width="112.0" height="74.0" rx="8"/><text class="t-note" x="70.0" y="56.0" text-anchor="middle">photo</text><text class="t-tick" x="70.0" y="74.0" text-anchor="middle">640 × 480 × 3</text><text class="t-tick" x="70.0" y="90.0" text-anchor="middle">resize + pad</text><line class="edge" x1="128.0" y1="73.0" x2="144.0" y2="73.0" marker-end="url(#ah)"/><rect class="box" x="146.0" y="36.0" width="112.0" height="74.0" rx="8"/><text class="t-note" x="202.0" y="56.0" text-anchor="middle">pixels</text><text class="t-tick" x="202.0" y="74.0" text-anchor="middle">3 × 1024 × 1024</text><text class="t-tick" x="202.0" y="90.0" text-anchor="middle">3,145,728 numbers</text><line class="edge" x1="260.0" y1="73.0" x2="276.0" y2="73.0" marker-end="url(#ah)"/><rect class="box-2" x="278.0" y="36.0" width="120.0" height="74.0" rx="8"/><text class="t-note" x="338.0" y="56.0" text-anchor="middle">patch embedding</text><text class="t-tick" x="338.0" y="74.0" text-anchor="middle">16 × 16 conv</text><text class="t-tick" x="338.0" y="90.0" text-anchor="middle">64 × 64 × 1280</text><line class="edge" x1="400.0" y1="73.0" x2="416.0" y2="73.0" marker-end="url(#ah)"/><rect class="box-2" x="418.0" y="36.0" width="222.0" height="74.0" rx="8"/><text class="t-note" x="529.0" y="56.0" text-anchor="middle">32 transformer blocks</text><rect class="s2" x="428.0" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="434.4" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="440.8" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="447.2" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="453.6" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="460.0" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="466.4" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s3" x="472.8" y="66" width="5" height="16" rx="1" style="fill-opacity:0.95"/><rect class="s2" x="479.2" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="485.6" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="492.0" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="498.4" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="504.8" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="511.2" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="517.6" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s3" x="524.0" y="66" width="5" height="16" rx="1" style="fill-opacity:0.95"/><rect class="s2" x="530.4" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="536.8" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="543.2" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="549.6" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="556.0" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="562.4" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="568.8" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s3" x="575.2" y="66" width="5" height="16" rx="1" style="fill-opacity:0.95"/><rect class="s2" x="581.6" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="588.0" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="594.4" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="600.8" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="607.2" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="613.6" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s2" x="620.0" y="66" width="5" height="16" rx="1" style="fill-opacity:0.55"/><rect class="s3" x="626.4" y="66" width="5" height="16" rx="1" style="fill-opacity:0.95"/><text class="t-tick" x="529.0" y="100.0" text-anchor="middle">28 windowed + 4 global</text><line class="edge" x1="642.0" y1="73.0" x2="656.0" y2="73.0" marker-end="url(#ah)"/><rect class="box-2" x="658.0" y="36.0" width="108.0" height="74.0" rx="8"/><text class="t-note" x="712.0" y="56.0" text-anchor="middle">neck</text><text class="t-tick" x="712.0" y="74.0" text-anchor="middle">1×1 conv, 3×3 conv</text><text class="t-tick" x="712.0" y="90.0" text-anchor="middle">256 × 64 × 64</text><line class="edge" x1="712.0" y1="112.0" x2="712.0" y2="150.0"/><line class="edge" x1="712.0" y1="150.0" x2="120.0" y2="150.0"/><line class="edge" x1="120.0" y1="150.0" x2="120.0" y2="172.0" marker-end="url(#ah)"/><text class="t-tick" x="420.0" y="144.0" text-anchor="middle">image embedding 256 × 64 × 64 = 1,048,576 numbers</text><text class="t-title" x="20.0" y="172.0" text-anchor="start">Prompt encoder and mask decoder: once per prompt</text><rect class="box-1" x="14.0" y="186.0" width="150.0" height="88.0" rx="8"/><text class="t-note" x="89.0" y="206.0" text-anchor="middle">click (275, 62)</text><text class="t-tick" x="89.0" y="224.0" text-anchor="middle">Fourier encoding</text><text class="t-tick" x="89.0" y="240.0" text-anchor="middle">+ "foreground" vector</text><text class="t-tick" x="89.0" y="256.0" text-anchor="middle">→ 1 token × 256</text><rect class="box-1" x="14.0" y="284.0" width="150.0" height="74.0" rx="8"/><text class="t-note" x="89.0" y="304.0" text-anchor="middle">mask prompt (optional)</text><text class="t-tick" x="89.0" y="322.0" text-anchor="middle">256 × 256 → 3 convs</text><text class="t-tick" x="89.0" y="338.0" text-anchor="middle">→ 256 × 64 × 64</text><line class="edge" x1="166.0" y1="230.0" x2="196.0" y2="230.0" marker-end="url(#ah)"/><line class="edge" x1="166.0" y1="321.0" x2="196.0" y2="286.0" marker-end="url(#ah)"/><rect class="box-3" x="198.0" y="186.0" width="160.0" height="172.0" rx="8"/><text class="t-note" x="278.0" y="206.0" text-anchor="middle">mask decoder</text><text class="t-tick" x="278.0" y="228.0" text-anchor="middle">7 tokens × 256:</text><text class="t-tick" x="278.0" y="243.5" text-anchor="middle">1 IoU + 4 mask + 2 prompt</text><text class="t-tick" x="278.0" y="259.0" text-anchor="middle"></text><text class="t-tick" x="278.0" y="274.5" text-anchor="middle">image: 4,096 × 256</text><text class="t-tick" x="278.0" y="290.0" text-anchor="middle">(embedding + mask prompt)</text><text class="t-tick" x="278.0" y="305.5" text-anchor="middle"></text><text class="t-tick" x="278.0" y="321.0" text-anchor="middle">2 two-way layers</text><text class="t-tick" x="278.0" y="336.5" text-anchor="middle">+ 1 final attention</text><line class="edge" x1="360.0" y1="246.0" x2="390.0" y2="226.0" marker-end="url(#ah)"/><line class="edge" x1="360.0" y1="316.0" x2="390.0" y2="316.0" marker-end="url(#ah)"/><rect class="box-3" x="392.0" y="186.0" width="180.0" height="74.0" rx="8"/><text class="t-note" x="482.0" y="206.0" text-anchor="middle">upscale ×4</text><text class="t-tick" x="482.0" y="224.0" text-anchor="middle">2 transposed convs</text><text class="t-tick" x="482.0" y="240.0" text-anchor="middle">32 × 256 × 256</text><rect class="box-3" x="392.0" y="284.0" width="180.0" height="74.0" rx="8"/><text class="t-note" x="482.0" y="304.0" text-anchor="middle">token MLPs</text><text class="t-tick" x="482.0" y="322.0" text-anchor="middle">each mask token → 32 numbers</text><text class="t-tick" x="482.0" y="338.0" text-anchor="middle">IoU token → 4 scores</text><line class="edge" x1="574.0" y1="223.0" x2="604.0" y2="256.0" marker-end="url(#ah)"/><line class="edge" x1="574.0" y1="321.0" x2="604.0" y2="286.0" marker-end="url(#ah)"/><rect class="box-on" x="606.0" y="226.0" width="160.0" height="92.0" rx="8"/><text class="t-note" x="686.0" y="246.0" text-anchor="middle">dot product</text><text class="t-tick" x="686.0" y="264.0" text-anchor="middle">32 · 32 at each pixel</text><text class="t-tick" x="686.0" y="280.0" text-anchor="middle">→ 3 masks 256 × 256</text><text class="t-tick" x="686.0" y="296.0" text-anchor="middle">+ 3 scores</text></svg><figcaption>SAM ViT-H with the real shapes. The image encoder runs once: 3 × 1024 × 1024 pixels become 64 × 64 patch vectors of 1,280 numbers, then pass through 32 transformer blocks and a neck, and give the 256 × 64 × 64 image embedding. For each prompt, the prompt encoder makes tokens, and the mask decoder returns three masks of 256 × 256 and three scores. (Inside, it makes a fourth one for prompts that leave no doubt.)</figcaption></figure>

## The image encoder {§3}

> [!PAPER] · §3 · page 5
> [![The Image encoder paragraph of Section 3, with MAE pre-trained Vision Transformer and runs once per image highlighted](/img/papers/sam/p3-image-encoder.png)](/img/papers/sam/p3-image-encoder.png)
>
> **What it says:** "Motivated by scalability and powerful pre-training methods, we use an MAE [47] pre-trained Vision Transformer (ViT) [33] minimally adapted to process high resolution inputs [62]. The image encoder runs once per image and can be applied prior to prompting the model."
>
> **What it means:**
>
> This sentence packs three choices. The first is the network: a **Vision Transformer**, which cuts the picture into small squares and treats each square as a word. The second is how it learned before SAM: **MAE**, a fill-in-the-blanks game on pictures (the yellow boxes below explain both). The third is a change: "minimally adapted to process high resolution inputs".
>
> Why "high resolution"? A standard ViT reads a picture of 224 × 224 pixels. SAM must draw exact edges, so it reads 1024 × 1024 pixels, about 21 times more pixels. The "minimal adaptations" make this possible at a fair cost. Appendix A names them, and we measure them on this page.
>
> The last sentence is [the amortized design](sam-slow-once-fast-per-click.md): pay once, then share the cost among the clicks. "Prior to prompting" means that the encoder can run before the user clicks. The annotation tool of the team used embeddings that were computed before, so the annotator got each mask at once.

> [!DEFINITION] Vision Transformer (ViT)
> A transformer network for pictures. It cuts the picture into square **patches** and changes each patch into a vector. A stack of identical **blocks** then lets the vectors exchange information. Each block has an attention step and a small two-layer network (an **MLP**). The [ViT series](/papers/vit/) explains it in full.

> [!DEFINITION] Patch
> One square piece of the picture. SAM uses patches of 16 × 16 pixels. A picture of 1024 × 1024 pixels gives 64 × 64 = 4,096 patches. Each patch becomes one **token**: one vector that moves through the network.

> [!DEFINITION] MAE (masked autoencoder)
> A way to train an image encoder with no labels. Hide 75% of the patches of a picture, and train the network to draw the hidden patches again from the visible ones. To fill the gaps, the network must learn what objects look like. SAM starts from an encoder trained in this way, and then trains it further on masks. The first training is **pre-training**.

The encoder is a ViT-H/16. Decode the name: **H** means "Huge", the largest of the three sizes, and **/16** means patches of 16 × 16 pixels. Appendix A gives the details:

> [!PAPER] · §A · page 16
> [![The Image encoder paragraph of Appendix A, with ViT-H/16, 14×14 windowed attention and four global attention blocks highlighted](/img/papers/sam/p3-a-image-encoder.png)](/img/papers/sam/p3-a-image-encoder.png)
>
> **What it says:** the encoder is "a ViT-H/16 with 14×14 windowed attention and four equally-spaced global attention blocks". Its output is "a 16× downscaled embedding of the input image". The team "can afford a high number of image encoder FLOPs because they are computed only once per image, not per prompt".
>
> **What it means:**
>
> "Windowed attention" is the main adaptation. Think of a conference with 4,096 people. If each person must talk to every other person, the conference never ends. So the organisers split the people into small rooms of 14 × 14 = 196 people, and people talk only inside their room. Four times during the day, everybody meets in the main hall. These are the four "global attention blocks".
>
> "16× downscaled" is the patch size again: 1024 / 16 = 64, so the embedding is a grid of 64 × 64 cells. The last sentence gives the reason for the whole design. The encoder may be expensive, because its cost is paid once for each picture and then shared by all the clicks.

> [!DEFINITION] FLOP
> One floating-point operation: one addition or one multiplication of two decimal numbers. Engineers count FLOPs to compare the work of two networks, independent of the computer. A **TFLOP** is $$10^{12}$$ FLOPs and a **GFLOP** is $$10^{9}$$ FLOPs.

### Attention, the step that mixes the tokens

Each of the 32 blocks has one attention step. It is the only step in which a token gets information from other tokens, so we read its equation carefully.

Think of a library. Each token writes a short question (its **query**). Each token also has a label on its spine (its **key**) and some content inside (its **value**). A token compares its question with every label. It then takes a mix of the contents, with the most weight on the best matches.

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left( \frac{Q K^\top}{\sqrt{d}} \right) V
$$

Read it from left to right:

- $$Q$$, $$K$$ and $$V$$ are tables with one row for each token: the queries, the keys and the values. Each row has $$d$$ numbers. The network makes them from the tokens with three learned matrices.
- $$Q K^\top$$ multiplies each query with each key (a **dot product**). The result is a table of scores: one score for each pair of tokens. A large score means "this label matches my question".
- $$\sqrt{d}$$ divides the scores to keep them in a moderate range when $$d$$ is large.
- $$\text{softmax}$$ changes each row of scores into weights that are positive and add up to 1.
- The weights multiply $$V$$. Each token gets a weighted average of the values: its new information.

A tiny example with $$d = 2$$, one query and two keys. Let $$q = (1, 0)$$, $$k_1 = (2, 0)$$ and $$k_2 = (0, 2)$$. The scores are $$q \cdot k_1 / \sqrt{2} = 1.414$$ and $$q \cdot k_2 / \sqrt{2} = 0$$. The softmax gives the weights:

$$
\frac{e^{1.414}}{e^{1.414} + e^{0}} = 0.804, \qquad \frac{e^{0}}{e^{1.414} + e^{0}} = 0.196
$$

With the values $$v_1 = (10, 0)$$ and $$v_2 = (0, 10)$$, the output is $$0.804 \times (10, 0) + 0.196 \times (0, 10) = (8.04, 1.96)$$. The query matched $$k_1$$ better, so the output is mostly $$v_1$$.

In ViT-H, each block runs 16 copies of this step side by side, the attention **heads**, each with $$d = 80$$ and its own matrices. The real cost is in the size of the score table. With global attention, each of the 4,096 tokens compares itself with all 4,096 tokens.

SAM's image encoder adds one more thing. Before the softmax, each score gets a small learned bonus. It depends on how far apart the two patches are, in height and in width. So the encoder knows that two patches are neighbours. We left this out of the equation to keep the first look simple.

### Windowed and global attention

Our script loaded the three released encoders and read their configuration:

```text
model    blocks  width  heads head dim    MLP  window  global-attention blocks (0-based)
ViT-B        12    768     12       64   3072      14  [2, 5, 8, 11]
ViT-L        24   1024     16       64   4096      14  [5, 11, 17, 23]
ViT-H        32   1280     16       80   5120      14  [7, 15, 23, 31]
```

All three use windows of 14 × 14 tokens, and all three have exactly four global blocks, spaced evenly. In ViT-H, the global blocks are blocks 8, 16, 24 and 32 (the configuration counts from 0). So the tokens work in their rooms for seven blocks, then meet in the hall once, four times in total.

Why windows of 14 × 14? SAM does not say. It follows the ViTDet paper [62], where 14 × 14 is the default. A common ViT learns on pictures of 224 × 224 pixels with patches of 16 pixels, and that makes 14 × 14 patches. So a window shows about as much as the encoder saw in its first training.

There is one small problem: 64 is not a multiple of 14. So each windowed block first pads the grid to 70 × 70 tokens with zeros. It then cuts the grid into 5 × 5 = 25 windows:

```text
windowed attention: the 64 x 64 grid is padded to 70 x 70 (804 padding cells), then cut into 5 x 5 = 25 windows of 14 x 14 = 196 tokens
  score pairs per head: windowed 25 x 196^2 = 960,400;  global 4096^2 = 16,777,216;  ratio 17.5
```

<figure class="fig"><svg viewBox="0 0 780 360" role="img" aria-label="Windowed attention. The 64 by 64 token grid is padded to 70 by 70 and cut into 25 windows of 14 by 14 tokens. Each window attends only inside itself: 960,400 scores per head instead of 16,777,216 for global attention. Blocks 8, 16, 24 and 32 of ViT-H use global attention."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The 64 × 64 token grid, padded to 70 × 70</text><rect class="s4" x="20" y="44" width="268.8" height="268.8" style="fill-opacity:0.25"/><rect class="waste" x="288.8" y="44" width="25.2" height="294.0"/><rect class="waste" x="20" y="312.8" width="268.8" height="25.2"/><line class="edge-on" x1="20.0" y1="44.0" x2="20.0" y2="338.0"/><line class="edge-on" x1="20.0" y1="44.0" x2="314.0" y2="44.0"/><line class="edge-on" x1="78.8" y1="44.0" x2="78.8" y2="338.0"/><line class="edge-on" x1="20.0" y1="102.8" x2="314.0" y2="102.8"/><line class="edge-on" x1="137.6" y1="44.0" x2="137.6" y2="338.0"/><line class="edge-on" x1="20.0" y1="161.6" x2="314.0" y2="161.6"/><line class="edge-on" x1="196.4" y1="44.0" x2="196.4" y2="338.0"/><line class="edge-on" x1="20.0" y1="220.4" x2="314.0" y2="220.4"/><line class="edge-on" x1="255.2" y1="44.0" x2="255.2" y2="338.0"/><line class="edge-on" x1="20.0" y1="279.2" x2="314.0" y2="279.2"/><line class="edge-on" x1="314.0" y1="44.0" x2="314.0" y2="338.0"/><line class="edge-on" x1="20.0" y1="338.0" x2="314.0" y2="338.0"/><rect class="box-on" x="78.8" y="102.8" width="58.8" height="58.8" rx="0"/><text class="t-muted" x="167.0" y="360.0" text-anchor="middle">25 windows of 14 × 14 = 196 tokens; 804 padding cells</text><text class="t-title" x="360.0" y="24.0" text-anchor="start">Attention scores per head, per block</text><text class="t-tick" x="430.0" y="68.0" text-anchor="end">global</text><g class="mark"><title>global: 16,777,216</title><rect class="s3" x="438" y="54" width="240.0" height="20" rx="3"/></g><text class="t-val" x="684.0" y="69.0" text-anchor="start">16,777,216</text><text class="t-tick" x="430.0" y="112.0" text-anchor="end">windowed</text><g class="mark"><title>windowed: 960,400</title><rect class="s2" x="438" y="98" width="13.7" height="20" rx="3"/></g><text class="t-val" x="457.7" y="113.0" text-anchor="start">960,400</text><text class="t-muted" x="360.0" y="160.0" text-anchor="start">4,096 × 4,096 against 25 × 196 × 196: 17.5 times fewer</text><text class="t-title" x="360.0" y="200.0" text-anchor="start">The 32 blocks of ViT-H</text><g class="mark"><title>block 1: windowed</title><rect class="s2" x="360.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 2: windowed</title><rect class="s2" x="372.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 3: windowed</title><rect class="s2" x="384.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 4: windowed</title><rect class="s2" x="396.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 5: windowed</title><rect class="s2" x="408.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 6: windowed</title><rect class="s2" x="420.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 7: windowed</title><rect class="s2" x="432.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 8: global</title><rect class="s3" x="444.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><title>block 9: windowed</title><rect class="s2" x="456.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 10: windowed</title><rect class="s2" x="468.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 11: windowed</title><rect class="s2" x="480.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 12: windowed</title><rect class="s2" x="492.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 13: windowed</title><rect class="s2" x="504.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 14: windowed</title><rect class="s2" x="516.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 15: windowed</title><rect class="s2" x="528.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 16: global</title><rect class="s3" x="540.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><title>block 17: windowed</title><rect class="s2" x="552.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 18: windowed</title><rect class="s2" x="564.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 19: windowed</title><rect class="s2" x="576.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 20: windowed</title><rect class="s2" x="588.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 21: windowed</title><rect class="s2" x="600.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 22: windowed</title><rect class="s2" x="612.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 23: windowed</title><rect class="s2" x="624.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 24: global</title><rect class="s3" x="636.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><title>block 25: windowed</title><rect class="s2" x="648.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 26: windowed</title><rect class="s2" x="660.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 27: windowed</title><rect class="s2" x="672.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 28: windowed</title><rect class="s2" x="684.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 29: windowed</title><rect class="s2" x="696.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 30: windowed</title><rect class="s2" x="708.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 31: windowed</title><rect class="s2" x="720.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.5"/></g><g class="mark"><title>block 32: global</title><rect class="s3" x="732.0" y="214" width="10" height="26" rx="2" style="fill-opacity:0.95"/></g><text class="t-tick" x="449.0" y="256.0" text-anchor="middle">8</text><text class="t-tick" x="545.0" y="256.0" text-anchor="middle">16</text><text class="t-tick" x="641.0" y="256.0" text-anchor="middle">24</text><text class="t-tick" x="737.0" y="256.0" text-anchor="middle">32</text><rect class="s2" x="360" y="281" width="10" height="10" rx="2"/><text class="t-tick" x="376.0" y="290.0" text-anchor="start">windowed (14 × 14)</text><rect class="s3" x="527.6" y="281" width="10" height="10" rx="2"/><text class="t-tick" x="543.6" y="290.0" text-anchor="start">global (all 4,096)</text></svg><figcaption>Left: the 64 × 64 grid of tokens, padded to 70 × 70 (red strips) and cut into 25 windows of 14 × 14 tokens. One window is highlighted. Right: one global block computes 16,777,216 attention scores per head; one windowed block computes 960,400, 17.5 times fewer. Blocks 8, 16, 24 and 32 of ViT-H are global.</figcaption></figure>

The saving in attention scores is 17.5 times. But attention scores are only part of the work of a block. The MLP does the same work in both kinds of block. The matrices that make $$Q$$, $$K$$ and $$V$$ even do a little more in a windowed block, because they also process the 804 padding cells. We counted the FLOPs of one block of each kind:

```text
one windowed block 176.9 GFLOPs, one global block 248.3 GFLOPs (1.40 x)
  of which attention scores and mixing (2 matrix products, 2 FLOPs per multiply-add): global 4 x 4096^2 x 1280 = 85.9 GFLOPs, windowed 4 x 25 x 196^2 x 1280 = 4.9 GFLOPs
if all 32 blocks were global: 7.96 TFLOPs (1.34 x)
```

A global block costs 1.4 times a windowed block. With global attention in all 32 blocks, the encoder would need 7.96 TFLOPs in place of 5.96, about 34% more. On the GPU of our laptop, the difference is larger: a global block takes about 2.7 times as long as a windowed block. Our clock showed 217.5 against 81.9 milliseconds. The large table of attention scores also needs much memory.

Windows have a cost: a token in one room cannot see a token in the next room. Think of a cat whose head is in one window and whose tail is in another. The four global blocks fix this. After each global block, every token carries some news from the whole picture back into its room.

> [!DEFINITION] Windowed and global attention
> In **global attention**, each token attends to all tokens of the picture. In **windowed attention**, the grid is cut into square windows, and each token attends only to the tokens of its own window. Windowed attention is much cheaper, but information moves only inside a window.

We followed one picture through the encoder of ViT-H and printed the shape of the data after each step:

```text
  pixel values                                     (1, 3, 1024, 1024)          3,145,728 numbers
  patch embedding (16 x 16 conv, stride 16)        (1, 64, 64, 1280)           5,242,880 numbers
  + absolute position embedding                    (1, 64, 64, 1280)           5,242,880 numbers
  windowed block: pad 64 -> 70, cut into windows   (25, 14, 14, 1280)          6,272,000 numbers
  after 32 blocks                                  (1, 64, 64, 1280)           5,242,880 numbers
  neck: 1 x 1 conv 1280 -> 256 + layer norm        (1, 256, 64, 64)            1,048,576 numbers
  neck: 3 x 3 conv 256 -> 256 + layer norm         (1, 256, 64, 64)            1,048,576 numbers
  our step-by-step embedding vs get_image_embeddings: max difference 0.00e+00
```

The 3 colour numbers of each of the 1024 × 1024 pixels become 4,096 tokens of 1,280 numbers. The encoder adds a learned position vector to each token. Inside a windowed block, the grid becomes 25 separate windows; the extra numbers are the padding. After the 32 blocks, the grid has the same shape as before. But each token now describes its place in the context of the whole picture. Our step-by-step run gives exactly the same embedding as the library function.

The weights of the encoder follow the same plan. Each of the 32 blocks has almost 20 million weights:

```text
model     patch embed  pos. embed  window block  global block      neck         total
ViT-B         590,592   3,145,728     7,091,328     7,104,128   787,456    89,670,912
ViT-L         787,456   4,194,304    12,599,680    12,612,480   852,992   308,278,272
ViT-H         984,320   5,242,880    19,681,760    19,697,760   918,528   637,026,048
check ViT-H: 984,320 + 5,242,880 + 28 x 19,681,760 + 4 x 19,697,760 + 918,528 = 637,026,048
```

The 32 blocks hold 98.9% of the encoder's weights. The neck at the end is very small. It is the last part of the encoder:

> [!PAPER] · §A · page 16
> [![Appendix A on the input size and the neck: 1024×1024 input, a 64×64 embedding, a 1×1 and a 3×3 convolution to 256 channels](/img/papers/sam/p3-a-resolution.png)](/img/papers/sam/p3-a-resolution.png)
>
> **What it says:** the input is "1024×1024 obtained by rescaling the image and padding the shorter side". "The image embedding is therefore 64×64." To reduce the channels, SAM uses "a 1×1 convolution to get to 256 channels, followed by a 3×3 convolution also with 256 channels". Each convolution is followed by "a layer normalization".
>
> **What it means:**
>
> Our 640 × 480 photo became 1024 × 768, plus 256 rows of zeros ([worked by hand here](sam-one-click-three-masks.md)). The new part is the **neck**, two small layers after the 32 blocks.
>
> After the blocks, each of the 64 × 64 cells has 1,280 numbers. The 1 × 1 convolution shrinks this to 256 numbers. It applies the same small table of weights at every cell, as one translator who shortens each of 4,096 reports in the same way. The 3 × 3 convolution then lets each cell look at its 8 neighbours, which smooths the grid a little.
>
> Why 256? The decoder works with vectors of 256 numbers. A smaller embedding makes every step of the decoder cheaper, and the decoder runs after every click. So the neck is a gate between the expensive world of the encoder and the cheap world of the decoder.

> [!DEFINITION] Convolution
> A small table of weights (the **kernel**) that slides over a grid and computes a weighted sum at each place. A 3 × 3 kernel mixes each cell with its 8 neighbours. A 1 × 1 kernel mixes only the numbers inside one cell. The **stride** is the step of the slide: stride 2 halves the width and the height of the grid.

> [!DEFINITION] Channel
> One of the numbers stored at each cell of a grid. A colour picture has 3 channels (red, green, blue). SAM's image embedding has 256 channels at each of its 64 × 64 cells.

> [!DEFINITION] Layer normalization
> A step that rescales the numbers of one vector to a mean of 0 and a spread of 1. It then applies a learned scale and shift. It keeps the numbers in a stable range from layer to layer, which makes training stable.

> [!TAKEAWAYS] Key takeaways
> - **The image encoder is a ViT-H/16.** It cuts the picture into 4,096 patches, and 32 blocks work on them. It has 637 million weights and needs 5.96 TFLOPs.
> - **Attention** compares every query with every key, and the scores decide how much of each value a token takes.
> - **28 blocks look only inside 25 windows** of 14 × 14 tokens. That needs 17.5 times fewer scores. Blocks 8, 16, 24 and 32 look at the whole picture.
> - **The neck** shrinks 1,280 numbers in each cell to 256. The result is the image embedding, 256 × 64 × 64.

## Check yourself

<details>
<summary>Our tiny example had scores 1.414 and 0. What are the two weights if both scores are 0?</summary>

Both are 0.5, because the softmax of two equal scores is equal. The output is then $$(5, 5)$$, the plain average.

</details>

<details>
<summary>Attention scores fall by a factor of 17.5 in a windowed block. Why does the whole block become only 1.4 times cheaper?</summary>

Only the score table shrinks. The MLP does the same work in both kinds of block. The matrices for $$Q$$, $$K$$ and $$V$$ do slightly more with windows, because of the padding.

</details>

<details>
<summary>What would go wrong with windows in all 32 blocks?</summary>

News could never cross the wall of a window. The head and the tail of a cat in two windows would never meet.

</details>

## Try it yourself

Change the windows to 16 × 16 tokens. Now 64 is a multiple of the window, so no padding is needed. How many windows are there, and how many score pairs for each head? (You should get 16 windows and $$16 \times 256^2 = 1{,}048{,}576$$ pairs.) Compare with the 960,400 pairs of the real design.

**Next:** [How a click becomes numbers](sam-how-a-click-becomes-numbers.md) looks at the other input of the model, the hint.


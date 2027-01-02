---
title: "I-JEPA, Step by Step: How It Learns from One Photo"
description: "How I-JEPA trains on a photo: the three networks, multi-block masking worked out by hand, the loss in the paper and in the code, and the slow copy."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 4
motif: grid
accent: "#4fd1a1"
---

Hold your hand over part of a photo of a dog. What is under it? "The front legs," you say, and you are probably right. Now draw them, hair by hair. You cannot, and nobody should mark you down for it.

Networks such as MAE learn from photos with holes too, but they have to do the drawing.

In January 2023, a group at Meta with Yann LeCun asked only for the first answer. Their model is called **I-JEPA**, and the I stands for image.

Its training is a game with holes, and the shape of the holes matters a lot. In one test of the paper, a simple layer with few labels then had to name the object in new photos. After training with four large holes it was right for **54.2%** of them. After training with scattered holes, 17.6%.

This page follows one photo through one step of training.

> [!TIP] The whole idea in one minute
> Cut a photo into 196 patches and hide four blocks of them. The **context encoder** reads only the visible patches. The **target encoder**, a slow copy of it, reads the whole photo. The **predictor** gets the context and the address of a hidden block, and guesses what the slow copy says about that block. The error trains the context encoder and the predictor. No label is used, and no pixel is ever painted.

## Three networks, one photo

[Context, target and predictor](jepa-predict-the-meaning.md) are the parts of every JEPA. In I-JEPA all three are Vision Transformers, and the photo is both question and answer.

{{SK:g4_flow|The top row sees the photo with holes and makes a guess. The bottom row sees everything and gives the answer. The dashed arrow copies weights, a little at each step.}}

Take a photo of 224 by 224 pixels. Cut it into patches of 16 by 16. That gives a grid of 14 by 14, so 196 patches. Each becomes one token: a vector of 768 numbers in the base model, ViT-B/16. A fixed code for its row and column is added. Then the ways part:

- **The context encoder** $$f_\theta$$ gets only the visible patches. The hidden ones are not blacked out. They are simply not in the list, so the encoder has less to compute.
- **The target encoder** $$f_{\bar\theta}$$ has the same shape and gets all 196 patches. No gradient reaches it. Its weights follow those of the context encoder slowly.
- **The predictor** $$g_\phi$$ is a narrow transformer, 384 numbers wide and 6 blocks deep for ViT-B. One linear layer takes each context embedding from 768 numbers to 384, and another takes each guess back to 768.

> [!PAPER] Assran et al. (2023), I-JEPA · §3 · page 3
> [![Figure 3 of the paper: the context goes through the context encoder and the predictor, the target image goes through the target encoder, and an L2 loss joins each predicted block with its target block](/img/jepa/papers/g4-architecture.png)](/img/jepa/papers/g4-architecture.png)
>
> **What it says:** one context block is used to predict several target blocks of the same image. The context encoder "only processes the visible context patches". The target encoder's weights are an "exponential moving average" of the context encoder's weights.
>
> **What it means:** look at the three grey columns marked $$g_\phi$$. They are one and the same predictor, used once for each block. The coloured squares that enter it carry no content. They only say where the hole is. In the same colours, the dashed lines lead to the place in the target where each guess is checked.
>
> Notice also what is missing: there is no arrow back to the pixels. Nothing in the drawing can paint.

At the input of the predictor, the places of a hidden block are filled with **mask tokens**. They all start from one shared vector, which is learned. Each gets the position code of its patch. So a mask token is a question such as "what is at row 7, column 3?".

Without that address, the predictor could not know which hole is meant. In the general drawing of a JEPA, this is extra information for the predictor. It is not a random [latent variable](jepa-energy-and-probability.md): I-JEPA makes one guess for each patch, and always the same one.

## Where the holes go

> [!DEFINITION] Multi-block masking
> The rule that chooses what I-JEPA sees. Draw four target blocks, each 15% to 20% of the photo. Draw one large context block, 85% to 100% of the photo. Then remove from the context every patch that lies in a target.

The rule has two aims. A target must be large enough to hold a *thing*: a head, a wheel, a pair of legs. And the context must be spread over the photo, so that the thing can be guessed.

> [!PAPER] Assran et al. (2023), I-JEPA · §3 · page 4
> [![Figure 4 of the paper: four photos, each with its context and four target blocks](/img/jepa/papers/g4-masks.png)](/img/jepa/papers/g4-masks.png)
>
> **What it says:** sample 4 target blocks and a context block, then "remove any overlapping target blocks" from the context. The targets are "relatively semantic", and the context is informative but sparse.
>
> **What it means:** compare the columns of one row. Each target shows a part that you could name. The context shows scraps from everywhere, and from them you can still tell dog from ship. That balance is the design. Overlapping targets are allowed, so the same patch can be asked for twice.

### One block by hand

A block has an area and an aspect ratio, which here is height divided by width. The area is a share between 0.15 and 0.2, and the aspect ratio lies between 0.75 and 1.5. On a grid with $$G$$ patches, an area $$a$$ and an aspect ratio $$r$$ give:

$$
n = \lfloor G\,a \rfloor, \qquad h = \mathrm{round}\big(\sqrt{n\,r}\big), \qquad w = \mathrm{round}\big(\sqrt{n / r}\big)
$$

Here $$n$$ is the number of patches that we want, $$h$$ the height and $$w$$ the width, both in patches. The brackets mean "round down". The two roots do what they should: $$h \times w$$ is about $$n$$, and $$h / w$$ is about $$r$$.

Take the smallest case, $$a = 0.15$$ and $$r = 0.75$$. Then $$n = \lfloor 196 \times 0.15 \rfloor = 29$$. The height is $$\sqrt{29 \times 0.75} = 4.66$$, so 5. The width is $$\sqrt{29 / 0.75} = 6.22$$, so 6. The block has $$5 \times 6 = 30$$ patches, or 80 by 96 pixels.

{{SK:g4_block|An area and an aspect ratio become a block of whole patches.}}

Now put four of these blocks on the grid, and take the context. In the released code, the context block on this grid is always the same square of 13 by 13, or 169 patches. In our example the four blocks cover 115 different patches, and $$4 \times 30 = 120$$ with the overlap counted. The context keeps **54 of 196**.

### What the code does to the context

So "85% to 100%" is not what the encoder sees. We wrote the sampler again from the rules in the released code. Then we counted over 12,800 pictures, with 128 on each GPU as in their settings. After the targets are removed, 42% of the patches are left on average.

Then comes a step that the paper mentions in one sentence. All pictures on one GPU must have lists of the same length. The code cuts every list to the shortest one of the batch. That leaves **26%**, which agrees with the 0.25 that the paper reports in its table of masks.

{{SK:g4_cut|Left: the example of this page. Right: what is left on average, in our count with the rules of the released code.}}

The cut has a side effect. The lists run row by row from the top, so the cut always removes the bottom. In our count, the encoder sees 75% of the top row and almost nothing of the last three. The last row and the last column are never shown to the context encoder and never asked for. Only the target encoder sees them.

One more detail: the code draws a single random number for both area and aspect ratio. So on this grid its blocks run from 5 by 6 to 8 by 5, and the largest are always tall. All photos of a batch share one size, and only the places differ.

We found no paper that discusses these effects. This is our count of the public code, not a run of their training.

## The guess and the loss

Now the formulas. Number the patches by $$j$$, and let $$B_i$$ be the list of patches in target block $$i$$. There are $$M = 4$$ blocks. The slow copy reads the whole photo $$y$$, the context encoder reads the visible part $$x$$, and the predictor is asked once for each block:

$$
s_x = f_\theta(x), \qquad s_y = f_{\bar\theta}(y), \qquad \{\hat s_{y_j}\}_{j \in B_i} = g_\phi\big(s_x, \{m_j\}_{j \in B_i}\big)
$$

$$s_x$$ holds one embedding for each visible patch, and $$s_y$$ one for each of the 196. $$m_j$$ is the mask token with the address of patch $$j$$. $$\hat s_{y_j}$$ is the guess for that patch, and $$s_{y_j}$$ is its target.

In our example the predictor reads $$54 + 30 = 84$$ tokens, four times. Block 2 cannot peek at the questions of block 1. The loss adds the squared distances in a block and takes the mean over the blocks:

$$
\mathcal{L} = \frac{1}{M} \sum_{i=1}^{M} \sum_{j \in B_i} \big\lVert \hat s_{y_j} - s_{y_j} \big\rVert_2^2
$$

**By hand.** Let an embedding have two numbers, and a block four patches. Every target is $$(1, -1)$$ and every guess is $$(0.5, -1)$$. One patch costs $$0.5^2 + 0^2 = 0.25$$. The block costs $$4 \times 0.25 = 1$$. If all four blocks are like this, the loss is $$1$$.

### The code is not the paper

If you read the released code, you meet a different loss. It differs in two ways, and both are worth knowing before you build your own.

First, each target vector is normalised: take its numbers, subtract their mean and divide by their standard deviation. Say the slow copy gives $$(3, 1)$$. The mean is 2 and the standard deviation is 1, so the target becomes $$(1, -1)$$. The copy can no longer make the task easier by making all its numbers small.

Second, the distance is the **smooth L1** loss. For one number with the error $$e$$:

$$
\ell(e) = \begin{cases} \tfrac12 e^2 & \text{if } |e| < 1 \\ |e| - \tfrac12 & \text{otherwise} \end{cases}
$$

Small errors count as squares, large ones only in proportion. An error of 3 costs 2.5 here. If the square went on, it would cost 4.5. So one strange patch cannot take over the step. The code then takes the mean over everything and not a sum. For our patch with errors $$-0.5$$ and $$0$$, that is $$(0.125 + 0) / 2 = 0.0625$$.

| | The paper | The released code |
|---|---|---|
| Distance | squared L2, summed over a block | smooth L1, mean over all numbers |
| Target | as the slow copy gives it | normalised, each vector for itself |
| Warm-up | 15 epochs from 0.0001 | 40 epochs from 0.0002 (ViT-H/14) |
| Crops | not mentioned for this training | a random crop, 30% to 100% of the photo |

The last line corrects a common sentence, "I-JEPA uses no augmentation". It uses random crops. It does not use flips, colour changes, or pairs of edited views.

## Cut at the output, not at the input

There are two ways to get the target of a hidden block. You could cut the block out of the photo and encode it alone. Or you encode the whole photo and then keep only the embeddings of the block. I-JEPA does the second.

> [!PAPER] Assran et al. (2023), I-JEPA · §3 · page 4
> [![A paragraph of the paper that says the target blocks are obtained by masking the output of the target encoder](/img/jepa/papers/g4-output.png)](/img/jepa/papers/g4-output.png)
>
> **What it says:** the target blocks come from "masking the output of the target-encoder, not the input". The authors call this distinction crucial.
>
> **What it means:** think of a brown patch without a shape. Alone, it may be fur, wood or earth, and a target can say no more than "brown". In the whole photo, attention has already linked it to the ears and the collar. Now the same patch means "side of a dog".
>
> The predictor is asked for the second answer, so the context encoder must learn what dogs look like. This is why the holes are in the question but never in the answer.

The paper tested both with its ViT-H/16 and a linear probe on 1% of the labels. Cutting the output gives 67.3%. Cutting the input gives 56.1%.

{{SCENE:jp_g4_blocks|The example of this page as one training step. Below is the photo, in the middle the context and the guesses, above the targets. Choose "Cut the input" to see what the target encoder loses.}}

## The slow copy

The target encoder starts as an exact copy. After each step, every weight moves a little towards the trained one. This is the **moving average, EMA**:

$$
\bar\theta \leftarrow m\,\bar\theta + (1 - m)\,\theta
$$

$$\theta$$ are the weights of the context encoder, $$\bar\theta$$ those of the target encoder, and $$m$$ is the share of the old value that stays. With $$m = 0.9$$, an old weight of 2 and a trained weight of 1, the new value is $$0.9 \times 2 + 0.1 \times 1 = 1.9$$.

I-JEPA is much slower than that. It starts at $$m = 0.996$$, so one step takes over 0.4% of the new weight. How long does an old weight live? After $$k$$ steps, a share $$m^k$$ is left. Half is gone when

$$
m^k = \tfrac12 \quad\Longrightarrow\quad k = \frac{\ln 0.5}{\ln 0.996} \approx 173 \text{ steps}
$$

And $$m$$ itself grows during training, in a straight line up to 1. With $$K$$ steps in total, at step $$k$$:

$$
m_k = 0.996 + 0.004\,\frac{k}{K}
$$

Half way, $$m = 0.998$$ and the half-life is 346 steps. At the end $$m = 1$$, and the copy stands still. So the teacher follows its student at first, and becomes steadier as the student gets better.

Why all this care? The loss has a lazy answer: every encoder output is the same vector, and every guess is right. That is [collapse](jepa-collapse.md). Nothing in the loss forbids it.

I-JEPA relies on the unequal sides: a predictor on one side only, no gradient to the target, and a copy that lags. [Why that helps](jepa-the-slow-teacher.md) is a page of its own. The authors say that the slow copy was essential in their training. They do not claim a proof.

After training, the predictor and the context encoder are put aside. The **target encoder** is what you keep. The mean of its patch embeddings describes the whole photo.

## The recipe

| Setting | Value in the paper |
|---|---|
| Encoders | ViT-B/16, L/16, H/14, H/16 at 448 pixels |
| Predictor | 384 wide; 6 blocks for B, 12 for L and H |
| Data | ImageNet-1k, 1.28 million photos, labels not used |
| Batch, optimiser | 2048 photos, AdamW |
| Learning rate | 0.0001 up to 0.001, then down to 0.000001 on a cosine |
| Weight decay | grows from 0.04 to 0.4 |
| Length | 600 epochs for B and L, 300 for H |

A ViT-G/16 and a second ViT-H/14 were trained on the larger ImageNet-22k.

An epoch of ImageNet has about 625 steps at this batch size. So 300 epochs are about 187,000 steps, and the half-life of 173 steps is short beside that.

## Where it stops

One step is now complete. Three limits are built into it:

- **One guess only.** If a hole could hold a cat or a cushion, the predictor cannot offer both. It gives one vector between them.
- **The hole is the teacher.** The rules for the blocks were found by trying. They fit centred ImageNet photos. Nobody promises that they fit X-rays or satellite pictures.
- **Collapse is kept away, not forbidden.** The loss alone does not tell you if training went well. You have to measure it.

## Summary

- I-JEPA hides four blocks of a photo and predicts their embeddings, never their pixels.
- The context encoder sees only visible patches. The target encoder sees the whole photo, and the cut is made at its output.
- Cutting the output and not the input is worth 11 points in the paper: 67.3% against 56.1%.
- A target block covers 15% to 20% of the grid: with area 0.15 and aspect ratio 0.75, it has 5 by 6 patches.
- The context is about a quarter of the photo after the targets and the batch cut are taken away.
- The paper writes a squared L2 loss. The released code uses smooth L1 on normalised targets.
- The target encoder is a moving average with $$m$$ from 0.996 to 1, and it is the network you keep.

Next: what comes out of 300 epochs of this game, and who does better. [I-JEPA, the results](jepa-i-jepa-results.md)

## References

- Assran, Duval, Misra, Bojanowski, Vincent, Rabbat, LeCun, Ballas (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243). CVPR 2023.
- [The released code of I-JEPA](https://github.com/facebookresearch/ijepa): `src/masks/multiblock.py`, `src/train.py` and `configs/in1k_vith14_ep300.yaml`, read on 2 January 2027.
- Our count of the masks: `code/jepa/g4_masks.py` in the repository of this site.

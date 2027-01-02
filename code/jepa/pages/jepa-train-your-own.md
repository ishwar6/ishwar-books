---
title: "Train Your Own I-JEPA on a Laptop"
description: "A small I-JEPA in one Python file: the masks, the training step, the slow copy and the probes, with honest results and everything that went wrong."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 4
motif: code
accent: "#4fd1a1"
---

Our first model was dead after half an epoch. It gave almost the same embedding to every test picture. We let it run on, and it seemed to learn. A linear probe named 33.3% of the test pictures correctly before training, and **40.0%** after four epochs.

This page trains a small I-JEPA in one Python file, from the masks to the exam. It also shows how to tell a dead model from a living one. All runs were made on a laptop with an Apple M5 Pro. Ten epochs took between 5 and 12 minutes of pure training, while the graphics chip also did other work.

> [!TIP] The whole idea in one minute
> Four short pieces of code make an I-JEPA: the holes, the two networks, the step with its slow copy, and the probes.
>
> Without its protection, the model collapses at once. The loss looks perfect, and the effective rank and the linear probe even rise. The spread gives it away.
>
> With the real recipe, ten epochs without labels give 48.7% with a linear probe, and twenty give 54.7%. Raw pixels give 41.1%. The same network trained with labels gets 67.5%.

## The plan

We use CIFAR-10: 50,000 training pictures and 10,000 test pictures of ten kinds of things, 32 by 32 pixels. The labels stay in a drawer until the exam. The three networks are those of [the I-JEPA page](jepa-i-jepa.md), cut down to laptop size:

| | I-JEPA, ViT-B/16 | Ours |
|---|---|---|
| Picture, patch, grid | 224, 16, 14 × 14 | 32, 4, 8 × 8 |
| Encoder | 768 wide, 12 blocks | 192 wide, 6 blocks: 2.68 million weights |
| Predictor | 384 wide, 6 blocks | 96 wide, 3 blocks: 0.37 million weights |
| Batch, steps per epoch | 2048, about 625 | 128, 390 |

A score means nothing alone. So ask four questions first. What do the **raw pixels** give, without any network? What does the **untrained** network give? What does the same network reach **with labels**? And what does a **broken** recipe give?

{{SK:g4_arms|Three ways to train the same encoder and predictor. The main change is on the right side.}}

The whole program is one file, [g4_train.py](https://github.com/ishwar6/ishwar-books/blob/main/code/jepa/g4_train.py). Here are its four pieces. All code on this page is from that file, with a few lines left out where you see three dots.

## Piece 1: the holes

Four target blocks, one large context, and no target patch in the context. On our grid of 64 patches, a target has 8, 9 or 12 patches.

```python
def sample_masks(n, m=4):
    h, w = block_size((.15, .2), (.75, 1.5)); H, W = block_size((.85, 1.), (1., 1.))
    ...
    targets = place(m * n, h, w).flatten(1)
    context = place(n, H, W).flatten(1) & ~targets.view(m, n, -1).any(0)                # no target patch may stay
    c = int(context.sum(1).min())                               # all pictures of a batch keep the same number
    ...
    keep = (torch.rand(n, GRID * GRID) + context).topk(c).indices   # a random choice, so the cut has no favourite corner
```

`place` draws random corners and returns a yes/no grid. `context` is such a grid too. The lists of a batch must have the same length, so each picture keeps only `c` patches, as many as the poorest picture has.

The last line does that cut. The official code always drops the patches at the bottom, and here we do it differently. We add a random number between 0 and 1 to each patch. Visible patches then have more than 1, so the `c` largest are a random choice among them.

There are two smaller differences. We draw area and aspect ratio separately, and our blocks may touch the last row and column.

## Piece 2: the networks

The encoder is a plain Vision Transformer. Two lines make it a JEPA encoder:

```python
    def forward(self, x, keep=None):
        x = self.patch(x).flatten(2).transpose(1, 2) + self.pos     # the address goes in first ...
        if keep is not None: x = pick(x, keep)                      # ... then the hidden patches go out
        return self.norm(self.blocks(x))
```

The order matters. Drop the patches first, and the encoder no longer knows where the others were.

The predictor gets the context and a question for each hidden patch:

```python
    def forward(self, s_x, context, targets):
        m, n, k = targets.shape; pos = self.pos.expand(n, -1, -1)
        seen = self.inp(s_x) + pick(pos, context)
        ask = self.hole + torch.cat([pick(pos, t) for t in targets])                       # [m*n, k, d]: the address of each hole
        x = self.blocks(torch.cat([seen.repeat(m, 1, 1), ask], 1))                         # each target block is guessed alone
        return self.out(self.norm(x[:, -k:]))
```

`self.hole` is the one learned vector that says "something is missing here". Only the address makes one question different from the next. The `repeat` puts the four blocks of a photo into the batch as four separate tasks, so they cannot help each other.

## Piece 3: the step

```python
    if A.arm == 'ijepa':
        with torch.no_grad(): s_y = F.layer_norm(slow(x), (DIM,))   # the slow copy sees the FULL picture; no gradient
    else: s_y = enc(x)                                              # the two other arms: same network, gradient flows
    goal = pick(s_y.repeat(4, 1, 1), flat)                          # cut the targets out of the OUTPUT
    guess = pred(enc(x, context), context, targets)
    if A.arm != 'sigreg': return F.smooth_l1_loss(guess, goal)
```

Read the second line twice. `torch.no_grad()` and `slow` are two parts of the protection against [collapse](jepa-collapse.md). The predictor is [the third](jepa-the-slow-teacher.md), and it is in all our runs. After the optimiser has moved the encoder, the copy follows:

```python
        m = A.ema + (1 - A.ema) * step / total                      # from 0.996 up to 1
        with torch.no_grad(): torch._foreach_lerp_(list(slow.parameters()), list(enc.parameters()), 1 - m)
```

`lerp` is the moving average $$\bar\theta \leftarrow \bar\theta + (1 - m)(\theta - \bar\theta)$$, for all weights at once. It is the same formula as $$m\,\bar\theta + (1 - m)\,\theta$$.

> [!PAPER] Assran et al. (2023), I-JEPA · Appendix A.1 · page 12
> [![The paragraph of the paper about optimisation: AdamW, batch size 2048, the learning rate, the weight decay and the momentum](/img/jepa/papers/g4-recipe.png)](/img/jepa/papers/g4-recipe.png)
>
> **What it says:** the learning rate climbs and then falls on a cosine. The slow copy starts with a "momentum value of 0.996", which grows to 1 during training.
>
> **What it means:** we keep this shape and change the scale. Our rate climbs for a tenth of the run to 0.001, then falls. We keep the weight decay at 0.05, which the paper also tried. Our batch is 16 times smaller. Ten epochs make 3,900 steps, and the paper's 300 epochs make about 187,000.

Three small things in the file are not shown here. Each training picture is a random crop, 30% to 100% of its area, scaled back to 32 pixels. There are no flips and no colour changes. Weight decay acts on the matrices only, not on biases and norms. And for I-JEPA the exam reads the slow copy, while for the other runs it reads the trained encoder.

## Piece 4: is it alive, and is it any good?

The loss cannot answer this, because a dead model has a perfect loss. We read four meters at every check.

{{SK:g4_meters|Four meters. Each one can be fooled, but hardly all of them together.}}

**The spread.** Take the mean embedding $$\bar s_n$$ of each of $$N$$ test pictures. For each of the $$d$$ numbers, compute the standard deviation over the pictures. Then average:

$$
\text{spread} = \frac1d \sum_{j=1}^{d} \sqrt{\frac{1}{N-1} \sum_{n=1}^{N} \big(\bar s_{n,j} - \mu_j\big)^2}
$$

$$\mu_j$$ is the mean of number $$j$$ over the pictures. If all pictures get the same embedding, the spread is 0.

**The effective rank.** How many directions does the cloud use? Let $$\lambda_i$$ be the variances of the cloud along its main axes, and $$p_i = \lambda_i / \sum_k \lambda_k$$ their shares. Then:

$$
\text{rank} = \exp\Big(-\sum_i p_i \ln p_i\Big)
$$

Two equal shares of 0.5 give $$e^{\ln 2} = 2$$. Shares of 0.9 and 0.1 give $$e^{0.325} = 1.38$$. [Other formulas](jepa-collapse.md) carry the same name, so compare only values from one formula.

**The two probes.** They are [the exams](jepa-i-jepa-results.md) of the last page: 20 nearest neighbours, and one linear layer. Here is the line that will matter later:

```python
    mean, std = a.mean(0), a.std(0) + 1e-6; a, b = (a - mean) / std, (b - mean) / std
```

It brings every number of the embedding to the same scale before the linear layer. That is normal practice. It is also a trap.

## First run: no protection

We start with the broken recipe. The target comes from the same network, and the gradient flows through it. Four epochs are enough:

| Epoch | Loss | Spread | Effective rank | k-NN | Linear probe |
|---|---|---|---|---|---|
| 0, random weights | | 0.3360 | 2.4 | 31.0 | 33.3 |
| 0.5 | 0.00020 | 0.0044 | 5.9 | 32.6 | 36.4 |
| 2 | 0.00002 | 0.0016 | 9.1 | 29.9 | 39.6 |
| 4 | 0.00001 | **0.0012** | 11.2 | 27.3 | **40.0** |

Read it as a tired engineer would. The loss is almost perfect. The rank goes up, so the cloud seems richer. The linear probe climbs by 6.6 points. At epoch 2 it is at 39.6%, and our healthy run has 40.3% at the same time.

But two columns warn you. The k-NN score ends below the untrained network, and the spread is about 270 times smaller than at the start.

{{SCENE:jp_g4_cloud|Ninety test pictures in two of our runs, at the real places of their embeddings. Choose a recipe and watch the cloud and the loss together.}}

Why does the probe pass a dead model? Look again at the line that brings every number to the same scale. It divides by the standard deviation. With a spread of 0.0012, it multiplies what is left by about 800. The embeddings are dust, but the dust still has a faint order, and the probe looks through a microscope.

There is an easy test. Add random noise with a standard deviation of 0.01 to every number of the embedding, and repeat the exams:

| | Linear probe | with noise | k-NN | with noise |
|---|---|---|---|---|
| No protection, 4 epochs | 40.0 | **16.6** | 27.3 | **11.9** |
| I-JEPA, 10 epochs | 48.6 | 48.7 | 46.1 | 46.0 |

Guessing gives 10%. Noise that the healthy model does not feel wipes out the dead one. The test measures how large the differences are, not whether they exist. Multiply the dead embeddings by 250 first, and the noise would do little.

One point of fairness. Our broken recipe lacks three things: the stop-gradient, the slow copy, and the layer normalisation of the targets. We did not test them one by one. The SIGReg run below also has targets without normalisation, and a squared error in place of smooth L1.

## Second run: the real recipe

Now the target comes from the slow copy, without a gradient. We ran ten epochs with three different random seeds. Every other row is a single run.

| Run | Spread | Rank | k-NN | Linear probe |
|---|---|---|---|---|
| Raw pixels | | | 45.7 | 41.1 |
| Untrained network | 0.336 | 2.4 | 31.0 | 33.3 |
| No protection, 4 epochs | 0.0012 | 11.2 | 27.3 | 40.0 |
| **I-JEPA, 10 epochs, 3 seeds** | 0.287 to 0.307 | 8.9 to 10.2 | **45.9** | **48.7** |
| I-JEPA, 20 epochs | 0.340 | 17.3 | **54.1** | **54.7** |
| SIGReg in place of the copy, 10 epochs | 0.708 | 4.6 | 30.6 | 31.6 |
| With labels, 10 epochs | 0.591 | 12.3 | 67.4 | 67.5 |

{{FIG:g4_curves|The linear probe during our runs. Each dot is one check on the 10,000 test pictures. I-JEPA with 10 epochs is seed 0.}}

**Does it beat the pixels?** With the linear probe, clearly: 7.5 points. With k-NN after ten epochs, no. 45.9 against 45.7 is a tie, because 10,000 test pictures alone make a score uncertain by about half a point. Our three seeds lie within 0.1 of each other in the linear probe, and that is partly luck.

**What does it take, then?** Time. We doubled the training to 20 epochs, about 11 minutes. Now I-JEPA beats the pixels on both exams: 54.7 against 41.1, and 54.1 against 45.7. This is one seed, but the lead is far larger than that uncertainty.

**How far is it from labels?** The same encoder with labels reaches 67.5 in the same ten epochs. So our I-JEPA has covered less than half of the way from the untrained network to that mark.

### A model that is alive and useless

Our third recipe is the one with [SIGReg](jepa-sigreg.md). The gradient flows through both sides, and a penalty asks the cloud of embeddings to look like a round bell. It did prevent the collapse. The spread is even larger than I-JEPA's. But the linear probe gives 31.6%, less than before training.

So we looked inside. Remove the address, and ask how much of the variance between patches lies inside a photo. In the untrained network it is 71%, in our I-JEPA 57%, and in the SIGReg run 31%. The patches of one photo say much of the same thing, and that is easy to predict.

But the cloud never became round. At the end, the penalty was still about six times as large as for a truly Gaussian batch. It made up most of the loss that was left. So this run shows a training that got stuck. It does not show what a round cloud is worth.

In fact, [our other small test](jepa-lejepa-tested.md) on CIFAR-10 had the opposite result. There a little SIGReg lifted the k-NN score from 29% to 47%. The two tests differ in many ways:

| | The other test, SIGReg helps | This test, it does not |
|---|---|---|
| What must agree | two crops of a photo, with new colours | hidden and visible patches of one crop |
| SIGReg acts on | one vector for each photo, after a projector | single patches, straight from the encoder |
| The cloud | 256 points, 64 numbers each | 128 points, 192 numbers each |
| Network | convolutions | Vision Transformer |
| Runs | 5 weights, 3 seeds | 1 weight, 1 seed |

We did not test which of these matters. So do not read our row as a verdict on SIGReg.

## What went wrong on the way

**A larger batch was worse.** We began with 256 pictures per batch. After five epochs the linear probe gave 37.4%. With 128 pictures, it gave 42.4%. The larger batch makes half as many steps, but that is not the whole reason.

After 975 steps, the small batch was already at 40.3%, and the large one ended there with 37.4%. We did not change the learning rate with the batch, and we do not know the cause.

These are single runs, and we chose by looking at test scores. Only the I-JEPA recipe got such a choice, and it was worth 5 points at that moment. So the table favours I-JEPA over our other runs.

**The address can drown the picture.** The encoder adds a position code to each patch. What share of the variance between patch embeddings comes from the address alone? With PyTorch's default weights in the patch layer, it is 22% before training. With the small weights of the official code, a standard deviation of 0.02, it is 76%.

Our patches have only 48 numbers, and the paper's have 768, so our picture signal is much weaker. A predictor that knows the address then knows most of the answer. We kept the default weights.

**The loss went the wrong way.** With two of three seeds it rose by more than half between epoch 2 and epoch 10, for example from 0.032 to 0.054. The linear probe rose at the same time, from 40.3% to 48.6%.

In the long run the loss fell a little at the end, and the probe still climbed. The target is not fixed. As the slow copy learns, its embeddings hold more, and more is harder to guess. So you cannot choose a model by this loss.

## How far to trust this

- **Small pictures, small network, short training.** CIFAR-10 pictures have 64 patches, and the paper trains at least 300 epochs on 25 times as many photos.
- **Raw pixels are a strong rival here.** At 32 by 32 pixels, colour and rough shape already say a lot, such as the blue around many ships. We did not test large photos.
- **One seed** for every row except the main one.
- **We saw the test scores while we chose the batch size.** A clean study keeps a third set of pictures for such choices.

> [!PAPER] Mo and Tong (2024), C-JEPA · Table 9 · page 19
> [![Table of I-JEPA and C-JEPA with small Vision Transformers on ImageNet after 100 epochs: k-NN, linear probe and fine-tuning](/img/jepa/papers/g4-small-vit.png)](/img/jepa/papers/g4-small-vit.png)
>
> **What it says:** I-JEPA with a ViT-S/16 reaches 24.36% with k-NN and 29.61% with a linear probe on ImageNet, after 100 epochs.
>
> **What it means:** small models are hard for this method, also for other people with more machines. The same table gives 76.87% after fine-tuning with all labels. The exam decides what you see. These numbers are from authors who propose a rival method.

## Run it yourself

You need PyTorch, NumPy, PyArrow and Pillow. The first line puts CIFAR-10 into the Hugging Face cache.

```bash
hf download uoft-cs/cifar10 --repo-type dataset
python g4_train.py --arm pixels --epochs 0            # the free answer
python g4_train.py --arm collapse --epochs 4          # watch it die
python g4_train.py --arm ijepa --epochs 10 --checks 5 # the real recipe
```

Each run prints one line per check. Look at the spread first. If it falls below a tenth of its first value and stays there, stop the run.

Good next experiments: change `--ema`, use `--masks random`, or train for 100 epochs. Change one thing at a time, and use three seeds before you believe a small difference.

## Summary

- An I-JEPA needs four pieces: masks, two small networks with a slow copy, one smooth L1 loss, and probes.
- Without stop-gradient, slow copy and normalised targets, the spread fell about 270 times within four epochs, and the loss looked perfect.
- The linear probe still gave 40.0% on the dead model, because it rescales the embeddings. Noise of 0.01 brought it down to 16.6%.
- With the real recipe, ten epochs gave 48.7% with a linear probe (three seeds), against 41.1% for raw pixels and 67.5% with labels. Twenty epochs gave 54.7% (one seed), and beat the pixels with k-NN too.
- A cloud that is wide is alive, but not always useful. Our SIGReg run got stuck with a healthy spread and scored 31.6%. Our other test, with two crops and a projector, went well.
- The loss of a healthy run can rise while the model improves. Never choose a model by it.

Next: [V-JEPA](jepa-v-jepa.md) does the same with video, where a hole goes through time.

## References

- Assran et al. (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243). Appendix A.1, and the [released code](https://github.com/facebookresearch/ijepa).
- Mo and Tong (2024). [Connecting Joint-Embedding Predictive Architecture with Contrastive Self-supervised Learning](https://arxiv.org/abs/2410.19560). Table 9.
- Balestriero and LeCun (2025). [LeJEPA](https://arxiv.org/abs/2511.08544). The SIGReg term, and the weight of 0.05 that we start from.
- Krizhevsky (2009). [CIFAR-10 and CIFAR-100](https://www.cs.toronto.edu/~kriz/cifar.html).


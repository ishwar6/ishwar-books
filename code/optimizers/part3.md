---
title: "LARS and LAMB: One Step Size for Each Layer"
description: "With a very large batch there are few steps, so each one must be long. LARS and LAMB give every layer a step in proportion to its own size. The idea, the maths, a run with digits, and what later tests found."
date: 2027-01-02
tags: [optimizers, deep-learning, large-batch, training]
series: "Optimizers from the Ground Up"
series_part: 10
motif: waves
accent: "#7c9cff"
---

AdamW gives every weight its own step. So why would anyone need another optimizer? The trouble starts when you train on hundreds of GPUs at the same time.

To use many GPUs, you give each one a part of the batch. More GPUs means a larger batch. But the data stays the same, so a larger batch means **fewer steps**. To go equally far in fewer steps, each step must be longer. And long steps make training break.

A group at Facebook found the limit in 2017. They [trained ResNet-50](https://arxiv.org/abs/1706.02677) with a batch of 8,192 pictures and lost no accuracy. With larger batches the accuracy fell.

> [!TIP] The whole idea in one minute
> One learning rate for the whole model is a compromise. For one layer the step is tiny, for another it is larger than the layer itself. **LARS** measures each layer and its gradient, and makes every step a fixed share of the layer's length, such as 1%. **LAMB** does the same with the step of Adam.

## The failure: one rate, two layers

The size of a layer is its length as one long list of numbers. Square every weight, add the squares, and take the root:

$$
\lVert w \rVert = \sqrt{w_1^2 + w_2^2 + \dots + w_n^2}
$$

Now take two small layers and a learning rate $$\eta = 0.1$$.

| | Weights | Length | Gradient | Its length | Step $$\eta \lVert g \rVert$$ | Share of the layer |
|---|---|---|---|---|---|---|
| Layer A | (3, 4) | 5 | (0.3, 0.4) | 0.5 | 0.05 | 1% |
| Layer B | (0.06, 0.08) | 0.1 | (6, 8) | 10 | 1 | 1,000% |

Layer A barely moves. Layer B is thrown ten times its own length away, and everything that it had learned is gone. A smaller rate saves B and freezes A. No single rate is right for both.

{{SK:o3_stride|The same learning rate is careful with one layer and destroys the other.}}

Real networks look like this. The LARS paper measured $$\lVert w \rVert / \lVert g \rVert$$ in an AlexNet after one step. It was 5.76 in the first layer and 1,345 in the last one.

![A highlighted paragraph of the LARS paper on the ratio between the size of the weights and of the gradient](/img/writings/optimizers/o3-lars-ratio.png)

*From [Large Batch Training of Convolutional Networks](https://arxiv.org/abs/1708.03888), You, Gitman and Ginsburg, 2017. The paper writes λ for the learning rate.*

## The idea: a stride that fits the leg

A child and an adult walk together. If you tell both to take steps of one metre, the child falls. If you tell both to take steps of half a leg length, both walk well.

LARS says this to the layers. It does not say "move by 0.1". It says "move by 1% of your own length". The name means **layer-wise adaptive rate scaling**.

> [!DEFINITION] Trust ratio
> The length of a layer's weights divided by the length of the step it was going to take. Multiply the step by this ratio, and the step becomes as long as the layer. The learning rate then says what share of that length to use.

## The equation, and where it comes from

We want a step $$\Delta w$$ for one layer with two properties:

1. It goes straight down the slope, so it points along $$-g$$.
2. Its length is $$\eta$$ times the length of the layer.

A vector divided by its own length has length 1 and keeps its direction. So $$-g / \lVert g \rVert$$ is a step of length 1 down the slope. Multiply it by the length that we want:

$$
\Delta w = -\,\eta\, \lVert w \rVert\, \frac{g}{\lVert g \rVert} = -\,\eta\, \frac{\lVert w \rVert}{\lVert g \rVert}\, g
$$

- $$w$$ and $$g$$ are the weights and the gradient of **one layer**, not of the whole model.
- $$\lVert w \rVert / \lVert g \rVert$$ is the trust ratio. It is one number for each layer.
- $$\eta$$ is the share of its length that a layer moves at each step.

Check the length: $$\lVert \Delta w \rVert = \eta \lVert w \rVert \cdot \lVert g \rVert / \lVert g \rVert = \eta \lVert w \rVert$$. The size of the gradient is gone. Layer A has ratio $$5 / 0.5 = 10$$ and layer B has ratio $$0.1 / 10 = 0.01$$. With $$\eta = 0.01$$ both move by exactly 1%.

### LARS: add momentum and weight decay

The full rule keeps a [momentum](optimizer-momentum.md) average $$v$$ and adds weight decay $$\lambda$$:

$$
v_t = \beta v_{t-1} + \eta\, \frac{\lVert w_t \rVert}{\lVert g_t \rVert + \lambda \lVert w_t \rVert}\,(g_t + \lambda w_t), \qquad w_{t+1} = w_t - v_t
$$

The lower part of the fraction is the sum of the two lengths that make up the step. With momentum, the step is no longer exactly $$\eta \lVert w \rVert$$, because old steps are added to it.

The paper splits our $$\eta$$ in two: a global learning rate $$\gamma$$ that follows a schedule, and a fixed "trust coefficient" of 0.001. Only their product counts, so we write one number.

### LAMB: the same with Adam

LARS starts from plain momentum. Transformers train better with [Adam](optimizer-adam.md). So You and others changed the first box of the recipe in 2019. They took the step that Adam wants:

$$
u_t = \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda w_t, \qquad w_{t+1} = w_t - \eta\, \frac{\lVert w_t \rVert}{\lVert u_t \rVert}\, u_t
$$

$$\hat m_t$$ and $$\hat v_t$$ are Adam's two averages after bias correction, and $$\lambda w_t$$ is the weight decay of [AdamW](optimizer-adamw.md). Inside a layer, Adam decides how the weights share the step. Between layers, the trust ratio decides how long the step is.

{{SK:o3_recipe|LAMB in four boxes. LARS is the same recipe with another first box.}}

## Three steps by hand

Take the valley of this section, $$f(x, y) = (x^2 + 20y^2)/2$$, from $$(10, 1)$$. Let each weight be its own layer, and let each step be 10% of the length. A layer with one weight has $$\lVert w \rVert = |w|$$ and $$g / \lVert g \rVert = \pm 1$$.

| Step | $$x$$ | Gradient $$x$$ | Move | $$y$$ | Gradient $$20y$$ | Move | New place | Loss |
|---|---|---|---|---|---|---|---|---|
| 1 | 10 | 10 | −1 | 1 | 20 | −0.1 | (9, 0.9) | 48.60 |
| 2 | 9 | 9 | −0.9 | 0.9 | 18 | −0.09 | (8.1, 0.81) | 39.37 |
| 3 | 8.1 | 8.1 | −0.81 | 0.81 | 16.2 | −0.081 | (7.29, 0.729) | 31.89 |

The steep direction has twice the gradient, but it does not zigzag. Both weights shrink by 10% a step. Plain gradient descent breaks down on this valley above a learning rate of 0.1.

The example also shows a weakness. A layer whose weights are all zero has length 0, so its step is 0. **It can never move.** This is why real code treats biases and the scales of normalization layers apart: they get the plain rule without a trust ratio.

## In code

```python
def lamb_step(w, g, m, v, t, lr, b1=0.9, b2=0.999, eps=1e-6, wd=0.01):
    m = b1 * m + (1 - b1) * g                       # Adam's first average
    v = b2 * v + (1 - b2) * g * g                   # Adam's second average
    u = (m / (1 - b1**t)) / ((v / (1 - b2**t)).sqrt() + eps) + wd * w
    trust = w.norm() / u.norm() if w.dim() > 1 else 1.0    # matrices only
    return w - lr * trust * u, m, v
```

Take away the `trust` line and you have AdamW again. We tested that: with the ratio fixed at 1 and no weight decay, 25 steps of our LAMB match `torch.optim.Adam` to 16 digits. PyTorch has no LARS or LAMB of its own. The `timm` library has both.

## A real run: 50,000 digits in 30 steps

We trained a network with five layers on pictures of digits. First we measured the ratio $$\lVert w \rVert / \lVert g \rVert$$ at the first step. It was between 217 and 265 in the first four layers and 39 in the last one. One rate for all is already a compromise here.

Then we trained with batches of 128 and of 8,192. Every optimizer got the same number of learning rates to try, chosen on digits kept apart. The best one then ran with five new random starts.

| Batch and steps | Momentum | LARS | AdamW | LAMB |
|---|---|---|---|---|
| 128, 1,950 steps | 98.3% | 98.4% | 98.4% | 98.3% |
| 8,192, 120 steps | 92.1% | 98.0% | 96.8% | 97.8% |
| 8,192, 30 steps | 72.4% | 87.3% | 88.1% | 88.2% |

{{FIG:o3_layers_runs|Accuracy on test digits. A dot is the average of five random starts, and the line goes from the worst to the best one.}}

With the small batch all four are equal. With the large batch, the trust ratio lifts momentum by 6 points in 120 steps and by 15 points in 30 steps. Adam gains far less: 1 point in 120 steps and almost nothing in 30. The first and the last row see the data about the same number of times. So the large batch lost accuracy, and no optimizer brought all of it back.

![A terminal window with the output of the script: the valley, the ratio of each layer and the accuracy of each optimizer](/img/writings/optimizers/o3_layers-run.png)

*The output of our script `o3_layers.py`.*

**What this does not show.** The network is small, the digits are easy, and we tuned only the learning rate. We used no weight decay. A longer warm-up or other settings could help momentum more.

## What the papers claim, and what came after

These are the numbers of the authors. We did not repeat them.

- **LARS, 2017.** AlexNet fell from 58.8% at a batch of 512 to 44.8% at 8,192. With LARS it reached 58.2%. ResNet-50 kept 72.3% at a batch of 32,768, against 73.0% at 256.
- **[LAMB](https://arxiv.org/abs/1904.00962), 2019.** BERT trained in 76 minutes with a batch of up to 65,536, against 81.4 hours for the baseline on a far smaller machine. The authors say that AdamW stopped working beyond 16,384.

Then a group at Google looked again. They tuned the old optimizers with the same care and got another answer.

![The abstract of the paper that compares LARS and LAMB with well tuned Nesterov momentum and Adam, with the main result highlighted](/img/writings/optimizers/o3-reality-check.png)

*From [A Large Batch Optimizer Reality Check](https://arxiv.org/abs/2102.06356), Nado and others, 2021.*

At a batch of 32,768, [Nesterov momentum](optimizer-nesterov.md) got 75.93% on ResNet-50, and LARS 75.97%. On BERT, Adam got a score of 91.58, and LAMB 91.48. Part of the old gap came from small things. The Adam in the first BERT code had no bias correction, and its learning rate schedule had a sudden jump.

So the trust ratio is not the only way to train with large batches. What it gives is a step that fits every layer. You still have to search for the best share.

## LARS and LAMB at a glance

| | |
|---|---|
| Stores per weight | LARS: 1 number (momentum). LAMB: 2 numbers (as Adam) |
| Extra cost | two lengths for each layer at every step; very small |
| Settings | $$\eta$$ as a share of the layer, with warm-up; no trust ratio for biases and normalization |
| Good at | batches of many thousands, models whose layers differ a lot |
| Weak at | small batches, where it added nothing in our run; a layer at zero cannot move |
| Used by | [SimCLR](https://arxiv.org/abs/2002.05709) (LARS, batch 4,096); [ResNet strikes back](https://arxiv.org/abs/2110.00476) (LAMB, batch 2,048) |

Use them when you have many GPUs and few steps. With a normal batch, stay with AdamW.

> [!TAKEAWAYS]
> - A larger batch means fewer steps, and so each step must be longer.
> - One learning rate can be too small for one layer and far too large for another.
> - The trust ratio $$\lVert w \rVert / \lVert u \rVert$$ makes each step a fixed share of the layer's length.
> - LARS applies it to momentum, LAMB to the step of Adam.
> - Well tuned Nesterov momentum and Adam matched both in a later test.

## Check yourself

<details>
<summary>A layer has length 20 and its gradient has length 4. How far does LARS move it with a rate of 0.01, without momentum?</summary>

By $$0.01 \times 20 = 0.2$$. The length of the gradient does not count; only its direction does.

</details>

<details>
<summary>Why do biases often get no trust ratio?</summary>

They often start at zero. The ratio is then zero, and they would never move.

</details>

<details>
<summary>What is the difference between LARS and LAMB?</summary>

The step that gets scaled. LARS scales the gradient and adds momentum. LAMB scales the full step of Adam, with weight decay.

</details>

## The next problem

LAMB keeps two extra numbers for every weight, as Adam does. In a model with billions of weights, those two numbers need more memory than the model itself. Can we get the same step and store less? That is [Adafactor and 8-bit Adam](optimizer-adafactor-and-8-bit-adam.md).

<!--PAGE
slug: optimizer-adafactor-and-8-bit-adam
title: "Adafactor and 8-bit Adam: The Same Step from Less Memory"
description: "Adam stores two extra numbers for every weight. Adafactor replaces a whole table by its row and column sums. 8-bit Adam keeps the table and stores each number in one byte. Both derived, worked by hand and tested on a small language model."
-->

Adam keeps two averages for every weight: $$m$$, the average gradient, and $$v$$, the average squared gradient. Each is a 32-bit number, which takes 4 bytes. That makes **8 bytes for each weight**, only for the optimizer.

Take a model with 7 billion weights. The averages need $$7 \times 8 = 56$$ GB. The weights themselves, in 16-bit numbers, need 14 GB. So the notes of the optimizer are four times as large as the model. Often they decide whether a model fits on your GPU at all.

> [!TIP] The whole idea in one minute
> There are two ways to make the notes smaller. **Adafactor** stores fewer numbers: for a table of squared gradients it keeps only the sum of each row and each column, and rebuilds the rest. **8-bit Adam** stores all the numbers, but each in one byte in place of four.

{{SK:o3_bytes|The same model with three optimizers. Adafactor here runs without momentum, as in its paper.}}

## Adafactor: the seats in a theatre

A theatre sold tickets, and you lost the seating plan. You only know how many people sat in each row and in each column. If row 3 was very full and column 5 was very full, then seat (3, 5) was most likely taken. You guess each seat from two totals.

Adafactor does this with $$v$$. A layer is a table of weights with $$n$$ rows and $$m$$ columns. Adam keeps $$n \times m$$ squared gradients. Adafactor keeps $$n$$ row sums and $$m$$ column sums. For a table of 4,096 by 4,096 this is 8,192 numbers and not 16,777,216.

{{SK:o3_seats|Four numbers rebuilt from their sums. In a table of 2 by 2 this saves nothing. In a large one it saves almost everything.}}

### Where the formula comes from

Suppose each squared gradient is a row part times a column part: $$v_{ij} = a_i b_j$$. This is a guess about the table, and we will test it. Now add up a row, a column and the whole table.

Row $$i$$ has the same $$a_i$$ everywhere, so it comes out of the sum:

$$
r_i = \sum_j a_i b_j = a_i \sum_j b_j, \qquad c_j = \sum_i a_i b_j = b_j \sum_i a_i
$$

The total is $$s = \sum_i \sum_j a_i b_j = \big(\sum_i a_i\big)\big(\sum_j b_j\big)$$. Multiply a row sum by a column sum:

$$
r_i\, c_j = a_i b_j \Big(\sum_j b_j\Big)\Big(\sum_i a_i\Big) = a_i b_j\, s
$$

Divide by $$s$$, and the value is back:

$$
\hat v_{ij} = \frac{r_i\, c_j}{s}
$$

- $$r_i$$ is the sum of row $$i$$, and $$c_j$$ is the sum of column $$j$$.
- $$s$$ is the sum of all entries. It is also the sum of all $$r_i$$, so you need not store it.

If the guess is right, the formula is exact. If not, it is an estimate. In the sketch, the true value 4 came back as $$12 \times 5 / 16 = 3.75$$. The row and column sums of the rebuilt table are always right.

> [!DEFINITION] Rank-1 table
> A table in which every entry is a row number times a column number. All its rows are multiples of each other. You can store it as one column and one row.

## The other parts of Adafactor

Three small changes come with it.

**A memory that grows.** Adam uses a fixed $$\beta_2$$ and must correct the start. Adafactor lets the share of the new gradient shrink with time:

$$
\hat\beta_{2,t} = 1 - t^{-0.8}
$$

At step 1 this is 0, so the average is simply the first squared gradient. There is nothing to correct. At step 2 the new gradient counts for 57%, and at step 3 for 42%.

**Clip the update.** A long memory is slow. If gradients suddenly grow, the old average is too small, and the step is too large. So Adafactor measures the typical size of the whole update, $$\text{RMS}(U)$$, the root of the mean square. If it is above 1, the update is divided by it:

$$
U_t = \frac{G_t}{\sqrt{\hat V_t}}, \qquad \bar U_t = \frac{U_t}{\max(1,\ \text{RMS}(U_t))}
$$

**A relative step.** The step is a share of the typical size of the weights, close to the idea of [LAMB](optimizer-lars-and-lamb.md):

$$
W_{t+1} = W_t - \rho_t\, \max(\epsilon_2,\ \text{RMS}(W_t))\, \bar U_t
$$

$$\rho_t$$ is the learning rate as a share. The small number $$\epsilon_2 = 0.001$$ lets a table of zeros start to move.

There is no $$m$$. The paper leaves momentum out to save its memory. You can add it, and then you pay 4 bytes for each weight again.

### Three steps by hand

Take one lone weight, $$w = 5$$, and a share of $$\rho = 0.1$$. Its gradients are 2, 2 and then suddenly 10. A lone weight has no row or column, so $$v$$ is kept as it is. Its RMS is its own size.

| Step | $$g$$ | Share of new | $$v$$ | $$u = g/\sqrt{v}$$ | After the clip | Step $$0.1\,w\,\bar u$$ | New $$w$$ |
|---|---|---|---|---|---|---|---|
| 1 | 2 | 1 | 4 | 1 | 1 | 0.5 | 4.5 |
| 2 | 2 | 0.574 | 4 | 1 | 1 | 0.45 | 4.05 |
| 3 | 10 | 0.415 | 43.9 | 1.51 | 1 | 0.405 | 3.645 |

In step 3 the gradient is five times larger. Without the clip, the step would be 51% too long.

## 8-bit Adam: one byte for each number

The second way keeps both averages and writes each number in one byte. A byte has only 256 different values. How can it hold an average that may be 0.9 or 0.0000001?

> [!DEFINITION] Quantization
> Storing a number as the index of the nearest value in a short list. The list is the same for all numbers, so you store only the index.

The simple way is to find the largest number in the whole table and to cut the range up to it into equal parts. Then one large value spoils everything. Take the block $$(0.9,\ -0.3,\ 0.02,\ 0.001)$$ with 127 equal parts on each side. One part is $$0.9 / 127 = 0.0071$$. The last number is only a seventh of a part, so it becomes 0. Adam then thinks that this weight has no gradient at all.

The [paper of Dettmers and others](https://arxiv.org/abs/2110.02861) has two main repairs:

1. **Blocks.** Cut the table into blocks of 2,048 numbers. Each block has its own largest value, so one outlier harms only its own block. The cost is one 4-byte number for each block.
2. **Levels that are dense near zero.** Most averages are small. So put many of the 256 values near zero, and few near 1.

The step itself is still done in 32 bits. Each block is unpacked, used, and packed again. There is a third repair for the table of word vectors: it gets its own normalization and keeps 32-bit averages.

## In code

The memory of Adafactor for one table, and its step:

```python
new = t ** -0.8                                   # share of the new gradient
row = (1 - new) * row + new * (g * g).mean(1, keepdim=True)
col = (1 - new) * col + new * (g * g).mean(0, keepdim=True)
v   = row @ col / row.mean()                      # rebuilt, never stored
u   = g / v.sqrt()
u   = u / max(1.0, rms(u))                        # clip the update
w   = w - lr * max(1e-3, rms(w)) * u
```

It uses means in place of sums. The division by the mean of the rows makes the result the same. PyTorch has it built in:

```python
opt = torch.optim.Adafactor(model.parameters(), lr=0.01)   # beta2_decay=-0.8, d=1.0
```

Here `lr` is the largest share; after many steps it falls as $$1/\sqrt{t}$$. Our rule and this one agree to 16 digits after 25 steps. For 8-bit Adam, the authors' library has `bitsandbytes.optim.AdamW8bit`. We wrote our own small version, because we wanted to see inside.

## A real run: the same model, a quarter of the notes or less

**First: is the guess about rows and columns any good?** We trained a small letter model with Adam for 200 steps and looked at its $$v$$. Then we rebuilt each table from its sums.

What counts is the size of the step, so we compared $$\sqrt{v}$$. In the two largest tables, 91% and 95% of the values came within a factor of two. In the attention table only 77% did. So it is a rough estimate, not a copy.

**Second: what does one byte lose?** We packed the average gradients of the same model in four ways. "Typical error" is the middle one of all relative errors.

| Levels | Scale | Typical error | Became exactly zero |
|---|---|---|---|
| Equal parts | one for everything | 100% | 77% |
| Equal parts | one for each block | 2.5% | 3.9% |
| Dense near zero | one for everything | 5.1% | 0.0% |
| Dense near zero | one for each block | 1.6% | 0.0% |

**Third: does the model still learn?** It has 409,600 weights and reads 27 signs: the letters and the space.

We gave every optimizer five learning rates and two random starts to choose the best one. Then it ran for 400 steps with three new starts. A lower loss is better.

| Optimizer | Loss on new text | Bytes for each weight |
|---|---|---|
| AdamW | 1.932 | 8.00 |
| Adafactor | 1.895 | 0.06 |
| 8-bit AdamW, blocks, dense levels | 1.916 | 2.12 |
| 8-bit AdamW, equal parts, one scale | 2.865 | 2.12 |

{{FIG:o3_memory_runs|The same small model with four ways to remember. Three reach about the same loss. The simple 8-bit version does not learn.}}

8-bit AdamW is as good as AdamW with about a quarter of the memory. Adafactor is even a little better here, with less than 1% of it. The simple version never gets below a loss of 2.86. Most of its averages were rounded to zero, and the steps became useless.

One warning: Adafactor's best share was 0.16, and the smallest one that we tried, 0.02, gave a clearly worse loss of 2.23. The PyTorch default is smaller still, 0.01. Do not judge Adafactor by its default.

![A terminal window with the rebuilt table, the errors of one byte and the loss of each optimizer](/img/writings/optimizers/o3_memory-run.png)

*The output of our script `o3_memory.py`.*

**What this does not show.** The run is very short and the model is tiny. Our 8-bit levels follow the idea of the paper but are not its exact list. And we measured only memory and loss, not speed.

## What the papers claim

<figure class="narrow"><img src="/img/writings/optimizers/o3-adafactor.png" alt="The abstract of the Adafactor paper with the row and column sums highlighted" loading="lazy" /><figcaption>From <a href="https://arxiv.org/abs/1804.04235">Adafactor: Adaptive Learning Rates with Sublinear Memory Cost</a>, Shazeer and Stern, 2018.</figcaption></figure>

On English to German translation, the Adafactor authors report a score close to Adam's: 25.4 against 25.6, when only the table of squares is replaced. When they kept only one average for each column, training failed, with a score of 0.3.

![A table from the 8-bit optimizer paper that compares 32-bit Adam, Adafactor and 8-bit Adam on many tasks](/img/writings/optimizers/o3-8bit.png)

*From [8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861), Dettmers, Lewis, Shleifer and Zettlemoyer. The Adafactor in this table uses momentum, so it saves less.*

The 8-bit authors report the same quality as 32-bit on every task. For a language model of 1.5 billion weights they saved 8.5 GB. A [benchmark of 2026](https://arxiv.org/abs/2607.04033) by another group trained a model of 1 billion weights with both. 8-bit Adam reached a perplexity of 14.53 against 14.48 for AdamW, where lower is better. Adafactor reached 14.92.

## Adafactor and 8-bit Adam at a glance

| | |
|---|---|
| Stores per weight | Adafactor: almost nothing in a large table. 8-bit Adam: 2 bytes. Adam: 8 bytes |
| Extra cost | Adafactor: a product of two lists. 8-bit Adam: packing and unpacking |
| Settings | Adafactor: $$\eta$$ as a share, 0.01 in PyTorch, with warm-up. 8-bit Adam: the settings of AdamW |
| Good at | large models on small memory |
| Weak at | Adafactor: needs its own tuning, has no momentum. 8-bit Adam: needs a library that fits your hardware |
| Used by | [T5](https://arxiv.org/abs/1910.10683) (Adafactor). [PaLM](https://arxiv.org/abs/2204.02311) used Adafactor too, but without the row and column trick |

If you already use AdamW and memory is short, try 8-bit AdamW first: you need no new settings. Use Adafactor when even 2 bytes are too much.

> [!TAKEAWAYS]
> - Adam's two averages take 8 bytes for each weight, more than the model itself.
> - Adafactor rebuilds the squared gradients from row sums and column sums: $$\hat v_{ij} = r_i c_j / s$$.
> - The formula is exact when every entry is a row part times a column part.
> - 8-bit Adam keeps every number in one byte, with a scale for each block of 2,048.
> - Levels that are dense near zero matter, because most averages are small.

## Check yourself

<details>
<summary>A table has row sums 6 and 2 and column sums 4 and 4. What does Adafactor rebuild in the first row, first column?</summary>

The total is 8. So $$6 \times 4 / 8 = 3$$.

</details>

<details>
<summary>Why does Adafactor need no bias correction?</summary>

Its decay starts at 0. The first average is the first squared gradient itself and not a mix with zero.

</details>

<details>
<summary>Why is one scale for the whole table bad in 8-bit Adam?</summary>

One very large number stretches the scale. Many small averages then become exactly zero.

</details>

<details>
<summary>A model has 1 billion weights. How much do the averages take in Adam and in 8-bit Adam?</summary>

8 GB and about 2 GB.

</details>

## The next problem

Both methods compress what Adam remembers. But does the step need all those numbers at all? The next optimizer throws away every size and keeps only plus or minus: [Lion](optimizer-lion.md).

<!--PAGE
slug: optimizer-lion
title: "Lion: Only the Sign"
description: "signSGD and Lion move every weight by the same amount, up or down. Why this works, where it comes from, how a program search found Lion, and how it compares with AdamW at three batch sizes."
-->

Adam divides each average gradient by its typical size. After the division, most steps are near +1 or −1, times the learning rate. All the work with $$v$$, and the 4 bytes for each weight, are there to get a number close to plus or minus one.

Look at the first step of Adam. After bias correction, $$\hat m = g$$ and $$\hat v = g^2$$. So, without the tiny $$\epsilon$$, the step is $$g / \sqrt{g^2}$$, which is exactly $$+1$$ or $$-1$$. Why not take the sign at once and never store $$v$$?

> [!TIP] The whole idea in one minute
> **signSGD** looks only at the direction of each slope and moves every weight by the same amount. It is simple, but a single noisy gradient can flip the sign. **Lion** takes the sign of an average. It stores one number for each weight, half as much as Adam.

## The idea: a vote with hands

A group decides whether to open a window. You do not ask each person for a long speech. You ask for a hand: yes or no. One loud person cannot win alone, and counting is fast.

The sign does this with slopes. A slope of 10 and a slope of 0.001 give the same vote.

{{SK:o3_arrows|Three weights with very different slopes. Gradient descent hardly moves the third one. The sign moves all three equally.}}

## The equation, and where it comes from

signSGD is one line:

$$
w_{t+1} = w_t - \eta\, \text{sign}(g_t)
$$

- $$\text{sign}(g)$$ is $$+1$$ where the slope is positive, $$-1$$ where it is negative, and 0 where it is zero.
- $$\eta$$ is now a distance: each weight moves by exactly $$\eta$$.

Is the sign only a trick? No. It is the best step under one certain rule. Suppose no weight may move by more than $$\eta$$. Which step lowers the loss most? For a small step $$\Delta$$, the loss changes by about

$$
g \cdot \Delta = g_1 \Delta_1 + g_2 \Delta_2 + \dots + g_n \Delta_n
$$

Each weight has its own term, and each $$\Delta_i$$ can be chosen alone, between $$-\eta$$ and $$+\eta$$. To make $$g_i \Delta_i$$ as low as possible, go as far as you may, against the slope. So $$\Delta_i = -\eta\, \text{sign}(g_i)$$.

Gradient descent is the answer to another rule: the length of the whole step is limited. So **each optimizer is steepest descent, with its own way to measure a step**. [Muon](/papers/deepseek-v4/part-7-the-muon-optimizer) follows the same thought with whole matrices.

### What a sign loses

A sign forgets sizes, and sometimes this is wrong. Suppose a weight sees the gradient $$-1$$ in three of four batches, and $$+4$$ in the fourth. The average is $$(-3 + 4)/4 = +0.25$$, so the weight should go down. But the sign votes "up" three times and "down" once. signSGD goes the wrong way.

Averages help here. If you first average and then take the sign, the rare large gradient counts again. This is the reason for the next step.

## Lion: average first, then the sign

Lion keeps one average $$m$$ and uses it in two ways:

$$
u_t = \text{sign}\big(\beta_1 m_{t-1} + (1 - \beta_1)\, g_t\big)
$$

$$
m_t = \beta_2 m_{t-1} + (1 - \beta_2)\, g_t
$$

$$
w_{t+1} = w_t - \eta\,(u_t + \lambda w_t)
$$

- $$m_{t-1}$$ is the memory from before this step. It starts at zero.
- $$\beta_1 = 0.9$$ makes the mix for today: 90% memory and 10% new gradient.
- $$\beta_2 = 0.99$$ updates the memory slowly, with 1% of the new gradient.
- $$\lambda w_t$$ is weight decay outside the sign, as in [AdamW](optimizer-adamw.md).

{{SK:o3_two|The new gradient counts for 10% today and for 1% in the memory.}}

Why two different numbers? The memory should be long, so that noise cancels. But a long memory is slow to react. So Lion gives the newest gradient extra weight for today only. This is close to the look ahead of [Nesterov](optimizer-nesterov.md).

Lion has no bias correction. Only the sign of the mix counts, not its size. In the first steps the memory is still small, so the newest gradient weighs more.

### A wall around the weights

The sign also gives weight decay a clear meaning. A weight moves by $$-\eta(u + \lambda w)$$, and $$u$$ is at most 1 in size. If $$|w|$$ is above $$1/\lambda$$, then $$\lambda |w|$$ is above 1, and the decay is stronger than any vote. The weight must shrink. So with $$\lambda = 1$$, weights are pushed back whenever they leave the range from −1 to 1. A later paper, [Lion Secretly Solves Constrained Optimization](https://arxiv.org/abs/2310.05898), works this out in full.

## Three steps by hand

The valley $$f = (x^2 + 20y^2)/2$$ from $$(10, 1)$$, with $$\eta = 0.5$$ and no weight decay:

| Step | Gradient | Mix $$0.9m + 0.1g$$ | Sign | New place | Memory $$m$$ after | Loss |
|---|---|---|---|---|---|---|
| 1 | (10, 20) | (1, 2) | (+, +) | (9.5, 0.5) | (0.1, 0.2) | 47.625 |
| 2 | (9.5, 10) | (1.04, 1.18) | (+, +) | (9, 0) | (0.194, 0.298) | 40.5 |
| 3 | (9, 0) | (1.07, 0.27) | (+, +) | (8.5, −0.5) | (0.282, 0.295) | 38.625 |

See step 3. The steep weight is exactly at its best place, $$y = 0$$, with slope 0.

The memory is still positive, so it moves on, by a full 0.5. This is the price of the sign: **a step never gets shorter by itself**. At step 20, Lion passes exactly through the lowest point, and then it walks on. From step 31 to 40 its loss lies between 2.00 and 17.62. Only a falling learning rate can bring Lion to rest.

## In code

```python
def lion_step(w, g, m, lr, b1=0.9, b2=0.99, wd=0.0):
    u = torch.sign(b1 * m + (1 - b1) * g)     # vote with the old memory
    m = b2 * m + (1 - b2) * g                 # then refresh it
    return w - lr * (u + wd * w), m
```

PyTorch has no Lion. The authors publish [their code](https://github.com/google/automl/tree/master/lion). For signSGD there is a nice check inside PyTorch: Adam with both $$\beta$$ at 0 and $$\epsilon = 0$$ is $$g / \sqrt{g^2}$$, which is the sign. Our signSGD and `torch.optim.Adam(..., betas=(0, 0), eps=0)` agree to 16 digits after 25 steps.

## Votes between many GPUs

signSGD has a second use. When many GPUs train one model, they must send each other their gradients. A full number takes 32 bits, a sign only 1. [Bernstein and others](https://arxiv.org/abs/1802.04434) let each worker send its signs and take the majority.

We tried it for one weight with a true slope of 1 and noise three times as large. One worker finds the right direction in 63% of the cases. A majority of 27 finds it in 92%. Sending full numbers gets 96%, for 32 times the traffic.

{{FIG:o3_votes|A majority of one-bit votes is a little worse than a full average, and far cheaper to send. From our script, 200,000 rounds for each point.}}

## A real run: AdamW against Lion at three batch sizes

We trained the small letter model of the [page before this one](optimizer-adafactor-and-8-bit-adam.md) again. Each row reads the same number of text pieces, 25,600, so a larger batch means fewer steps. Both optimizers got five learning rates to try, with two random starts each. Then the best rate ran with three new starts. Weight decay was 0.1 for AdamW and 1.0 for Lion.

| Batch | Steps | AdamW | Lion |
|---|---|---|---|
| 16 | 1,600 | 1.748 | 1.881 |
| 64 | 400 | 1.932 | 2.147 |
| 256 | 100 | 2.386 | 2.380 |

{{FIG:o3_lion_runs|Loss on new text, lower is better. Lion is behind with small batches and level with the largest one.}}

With small batches AdamW is clearly better. With a batch of 256 they are level, and Lion stores half as much. This fits the sign: a small batch gives a noisy gradient, and noise flips signs.

We also ran the two simpler rules with a batch of 64. Pure signSGD gets 2.269. The sign of a plain average with $$\beta = 0.9$$ gets 2.093, here even a little better than Lion. So most of the gain comes from averaging before the sign.

![A terminal window with three steps of Lion, the votes of several workers and the loss at three batch sizes](/img/writings/optimizers/o3_sign-run.png)

*The output of our script `o3_sign.py`.*

**What this does not show.** The model is tiny and the runs are short. The best rate of signSGD was the largest that we tried, so a larger one might help it. Lion's own paper tested far larger models.

## What the paper claims

Lion was not designed by a person. In 2023 a group at Google wrote optimizers as short programs, started from AdamW, and let a search change them at random. The search kept the programs that trained small models best. People then removed the parts that did nothing.

![The program of Lion from the paper, next to two graphs that compare it with AdamW](/img/writings/optimizers/o3-lion-program.png)

*From [Symbolic Discovery of Optimization Algorithms](https://arxiv.org/abs/2302.06675), Chen and others, 2023.*

The authors report a better result for a vision transformer on ImageNet, 77.44% against 75.48%. With strong changes to the pictures during training, the gap fell to 0.65 points. They also say openly where it does not help.

![A paragraph of the Lion paper on its limits, with the sentence about small batches highlighted](/img/writings/optimizers/o3-lion-limits.png)

*The same paper on its limits. On a large language data set, Lion and AdamW were equal.*

Others tested it later. In [a study from 2025](https://arxiv.org/abs/2509.02046) with careful tuning, Lion stayed close to AdamW on language models. In the [benchmark of 2026](https://arxiv.org/abs/2607.04033), with no weight decay, it was worse at 1 billion weights: a perplexity of 17.02 against 14.48.

## Lion at a glance

| | |
|---|---|
| Stores per weight | 1 number (4 bytes), half of Adam |
| Extra cost | none; the step is simpler than Adam's |
| Settings | $$\eta$$ 3 to 10 times smaller than for AdamW, $$\lambda$$ 3 to 10 times larger; $$\beta$$ 0.9 and 0.99 |
| Good at | large batches, less memory, large models for pictures |
| Weak at | small batches; it needs a schedule that ends low |
| Used by | [MPT-7B](https://www.databricks.com/blog/mpt-7b), a language model of MosaicML |

Do not take your learning rate from AdamW. A step of Adam is often far below $$\eta$$, but a step of Lion is always $$\eta$$.

> [!TAKEAWAYS]
> - The first step of Adam is already a pure sign.
> - The sign is the best step when no weight may move more than $$\eta$$.
> - Lion takes the sign of an average and stores one number for each weight.
> - Its step never shrinks by itself, so the learning rate must fall.
> - Later tests find it close to AdamW, not clearly better.

## Check yourself

<details>
<summary>A weight sees slopes 0.5, 0.5 and −3. What do signSGD and the sign of the average do?</summary>

signSGD steps down twice and up once: one step down in total. The average is $$-2/3$$, so its sign says up. They disagree.

</details>

<details>
<summary>Why does Lion need a smaller learning rate than AdamW?</summary>

Each of its steps has the full size $$\eta$$ for every weight. Adam's steps are smaller when the gradient is noisy.

</details>

<details>
<summary>With weight decay 0.5, at what size does the decay win over any vote?</summary>

Above $$1/0.5 = 2$$.

</details>

## The next problem

Lion knows the direction of each slope and nothing else. It cannot know how far the lowest point is. For that you need to know how fast the slope changes: the curvature. [Sophia](optimizer-sophia.md) finds a cheap way to measure it.

<!--PAGE
slug: optimizer-sophia
title: "Sophia: A Cheap Look at the Curvature"
description: "Adam divides by the size of the gradient. Sophia divides by the curvature, which tells how far the lowest point is, and clips the result. How to measure curvature without the full matrix, three steps by hand, a run, and why the claimed speed-up is disputed."
-->

Stand on a slope in thick fog. You feel how steep the ground is. Can you tell how far away the bottom is? No. A wide valley and a narrow one can have the same slope at your feet.

{{SK:o3_bowls|The slope is the same at both dots, but the way to the bottom is four times longer on the left.}}

You need one more number: how fast the slope changes when you move. This is the **curvature**. If the slope is 10 and it falls by 2 with each metre, the bottom is 5 metres away.

[Lion](optimizer-lion.md) sees only the direction of the slope. Adam divides by the size of past gradients, and this is not the curvature either. In our valley, both can only guess.

> [!TIP] The whole idea in one minute
> Slope divided by curvature is the distance to the bottom. **Sophia** uses this for every weight. Curvature is expensive to measure, so it takes a cheap estimate once in ten steps. The estimate can be wrong, so it limits every step to the learning rate.

## The equation, and where it comes from

### The perfect step for one weight

Near the place where you are, a loss with one weight looks like a parabola:

$$
L(w + \Delta) \approx L(w) + g\,\Delta + \tfrac{1}{2} h\,\Delta^2
$$

$$g$$ is the slope and $$h$$ is the curvature, the second derivative. To find the lowest point, take the derivative with respect to $$\Delta$$ and set it to zero:

$$
g + h\,\Delta = 0 \quad\Rightarrow\quad \Delta = -\frac{g}{h}
$$

This is **Newton's step**. In our valley the curvature is 1 for $$x$$ and 20 for $$y$$. From $$(10, 1)$$ with gradient $$(10, 20)$$, the step is $$(-10/1,\ -20/20) = (-10, -1)$$. One step, and we are at the lowest point.

### Two things go wrong

**First, the curvature can be zero or negative.** On top of a hill the surface bends down, and $$h < 0$$. Then $$-g/h$$ points **up**.

Take the loss $$x^4/4 - x^2/2$$ from $$x = 0.3$$. The slope is $$0.3^3 - 0.3 = -0.273$$, and the curvature is $$3 \times 0.09 - 1 = -0.73$$. Newton's step is $$-0.374$$. It lands at −0.074, next to the top of the hill at 0, and not near the lowest point at 1.

**Second, one noisy estimate near zero** makes the step enormous.

### The repair: a clip

Sophia allows no step longer than the learning rate:

$$
w_{t+1} = w_t - \eta\ \text{clip}\!\left(\frac{m_t}{\max(\gamma h_t,\ \epsilon)},\ 1\right)
$$

- $$m_t$$ is the average gradient, as in Adam, with $$\beta_1 = 0.965$$ in the authors' code.
- $$h_t$$ is the average of the curvature estimates, one number for each weight.
- $$\gamma$$ decides how much to trust the curvature. The paper uses 0.01 or 0.05.
- $$\epsilon$$ is a tiny number. If $$h_t$$ is negative or zero, it takes its place.
- $$\text{clip}(z, 1)$$ cuts $$z$$ to the range from −1 to 1.

Weight decay is applied first and apart, as in [AdamW](optimizer-adamw.md).

{{SK:o3_clip|Sophia is two optimizers in one. In the middle it takes Newton's step, outside it takes the step of the sign.}}

In the middle part, the step is $$(\eta/\gamma)\, m/h$$: Newton's step times $$\eta/\gamma$$.

When the curvature is negative, the lower part is the tiny $$\epsilon$$. The fraction becomes very large, the clip cuts it to ±1, and only the sign is left. The sign always points down. So Sophia leaves the hill where Newton gets stuck.

{{SCENE:opt_o3_hill|Three rules on a valley with a saddle in the middle. Newton's step rests on the saddle. Sophia leaves it, and comes to rest at the lowest point.}}

## How to measure curvature cheaply

With $$n$$ weights, the full table of second derivatives, the **Hessian** $$H$$, has $$n^2$$ entries. For a million weights that is a million million numbers. Sophia wants only its diagonal: one number for each weight. There are two ways to get it.

### Way one: random signs

There is a cheap way to get $$Hu$$ for any list $$u$$, without ever writing down $$H$$. It costs about as much as a few gradients. Now choose $$u$$ at random: each entry is +1 or −1, like a coin. Then multiply $$u$$ and $$Hu$$ entry by entry. For the first weight of two:

$$
u_1 (Hu)_1 = u_1 (H_{11} u_1 + H_{12} u_2) = H_{11} u_1^2 + H_{12}\, u_1 u_2
$$

$$u_1^2$$ is always 1. And $$u_1 u_2$$ is +1 half of the time and −1 the other half, so on average it is 0. What is left is $$H_{11}$$, the curvature that we want.

Check it with $$H = \begin{pmatrix} 1 & 2 \\ 2 & 20 \end{pmatrix}$$. The coin gives $$u = (1, 1)$$ or $$u = (1, -1)$$, or the same with all signs turned.

| $$u$$ | $$Hu$$ | $$u \odot Hu$$ |
|---|---|---|
| (1, 1) | (3, 22) | (3, 22) |
| (1, −1) | (−1, −18) | (−1, 18) |
| Average | | **(1, 20)** |

The sign $$\odot$$ means: multiply entry by entry. This is **Hutchinson's estimator**. The version of Sophia that uses it is called Sophia-H. The paper draws $$u$$ from a bell curve, and the average is the same.

### Way two: let the model make up its own labels

A language model gives a probability for each next word. Draw a word from these probabilities and pretend that it was the right answer. Compute the gradient $$\hat g$$ for this made-up label. Square it. On average, this is a part of the curvature that is never negative.

See it for one yes or no question.

The input is $$x = 2$$, and the model says "yes" with $$p = 0.8$$. The gradient for the weight is $$(p - 1)x = -0.4$$ if the label is "yes", and $$p\,x = 1.6$$ if it is "no".

- Average of the gradient: $$0.8 \times (-0.4) + 0.2 \times 1.6 = 0$$.
- Average of its square: $$0.8 \times 0.16 + 0.2 \times 2.56 = 0.64$$.
- True curvature of this loss: $$p(1 - p)x^2 = 0.16 \times 4 = 0.64$$.

They are equal. This works only with labels from the model itself. With the real labels, the average gradient is not 0, and the square measures something else.

With a batch of $$B$$ examples, $$\hat g$$ is an average, and averaging makes the noise smaller. The terms between different examples cancel, because each average is 0. So the mean of $$\hat g^2$$ is $$B$$ times too small, and the estimate is

$$
\hat h = B\ \hat g \odot \hat g
$$

The paper calls this the **Gauss-Newton-Bartlett** estimator, and the version Sophia-G. It needs only one more gradient. Sophia does it every 10 steps, so the average cost is small.

## Steps by hand

The valley again, with true curvatures 1 and 20, no averages, $$\eta = 2$$ and $$\gamma = 2$$. The step is $$2\,\text{clip}(g / (2h), 1)$$.

| Step | Place | $$g / (2h)$$ for $$x$$ | Step in $$x$$ | $$g / (2h)$$ for $$y$$ | Step in $$y$$ | New place |
|---|---|---|---|---|---|---|
| 1 | (10, 1) | $$10/2 = 5$$, cut to 1 | −2 | $$20/40 = 0.5$$ | −1 | (8, 0) |
| 2 | (8, 0) | 4, cut to 1 | −2 | 0 | 0 | (6, 0) |
| 3 | (6, 0) | 3, cut to 1 | −2 | 0 | 0 | (4, 0) |

The steep weight $$y$$ is done after one step. The flat weight walks at the speed limit of 2, and after step 5 it is exactly at 0. It does not jump around the lowest point, because there the curvature sets the step.

{{FIG:o3_valley|Gradient descent zigzags, Newton jumps, and Sophia walks at a limited speed and then stops at the right place.}}

## In code

```python
if t % 10 == 0:                                  # a fresh look at the curvature
    drawn = torch.multinomial(logits.softmax(-1), 1)[:, 0]     # labels from the model
    ghat  = grad(cross_entropy(logits, drawn), w)
    h = b2 * h + (1 - b2) * B * ghat * ghat      # B = number of predicted words
m = b1 * m + (1 - b1) * g
w = w * (1 - lr * wd)
w = w - lr * (m / (gamma * h).clamp(min=1e-15)).clamp(-1, 1)
```

PyTorch has no Sophia. The authors publish [their code](https://github.com/Liuhong99/Sophia), and our rule follows it line by line. We did not run the two side by side. We tested the parts: the numbers by hand above, and the curvature estimate against exact second derivatives.

## A real run

We trained the small letter model once more, for 400 steps with a batch of 64. AdamW and Sophia-G got the same number of learning rates to try.

| Optimizer | Loss on new text, three starts | Weights in the middle part of the clip, last 50 steps |
|---|---|---|
| AdamW | 1.932 | |
| Sophia-G, $$\gamma = 0.01$$ | 2.233 | 2% |
| Sophia-G, $$\gamma = 0.05$$ | 2.234 | 8% |

{{FIG:o3_sophia_runs|Loss on new text during training, first of the three starts. Sophia stays behind AdamW in this short run. Its two lines lie almost on each other.}}

Sophia is clearly worse here. The last column gives a likely reason. The authors advise that 10% to 50% of the weights should be in the middle part, where the curvature counts. In our run it was 2% and 8%. For nearly all weights only the sign was left, so Sophia worked almost like Lion.

Why? The average $$h$$ starts at 0 and gets one new value in ten steps. In 400 steps it gets 40 values, each with a share of 1%. So it reaches only $$1 - 0.99^{40} = 33\%$$ of its full size. Too small an $$h$$ makes the fraction too large, and the clip cuts it.

![A terminal window with the steps on the valley, the estimate from random signs and the loss of each optimizer](/img/writings/optimizers/o3_curve-run.png)

*The output of our script `o3_curve.py`. Ten random draws give a poor estimate of the curvature, 10,000 give a good one.*

**What this does not show.** Sophia was made for long runs, and ours is very short. This run does not test the authors' claim. It shows that the settings of a long run do not carry over to a short one.

## What the paper claims, and the dispute

![The abstract of the Sophia paper, with the rule and the claim of a double speed highlighted](/img/writings/optimizers/o3-sophia.png)

*From [Sophia: A Scalable Stochastic Second-order Optimizer for Language Model Pre-training](https://arxiv.org/abs/2305.14342), Liu, Li, Hall, Liang and Ma, 2023.*

The authors trained GPT models of 125 million to 1.5 billion weights. They report the same loss as AdamW in half of the steps.

Others did not find this. [Kaddour and others](https://arxiv.org/abs/2307.06440) trained BERT and T5 models with a fixed budget of time in 2023. Sophia was no faster than the AdamW baseline. In 2025, a second group looked for the reason.

![A paragraph of a later study that explains why the AdamW baseline in the Sophia code had a small learning rate](/img/writings/optimizers/o3-sophia-check.png)

*From [Fantastic Pretraining Optimizers and Where to Find Them](https://arxiv.org/abs/2509.02046), Wen and others, 2025.*

Their finding: in the code base that Sophia used, the data was not fully mixed. There AdamW needs a smaller learning rate, and a small rate makes it slow. With well mixed data, AdamW can use a larger rate, and most of the gap goes away. Their own test found Sophia behind AdamW in short runs and slightly ahead in longer ones.

The lesson is larger than Sophia. A comparison is only as good as the tuning of the **old** method.

## Sophia at a glance

| | |
|---|---|
| Stores per weight | 2 numbers (8 bytes), as Adam |
| Extra cost | one more gradient every 10 steps; the authors report below 5% in time |
| Settings | $$\eta$$ near that of AdamW, $$\gamma$$ 0.01 to 0.05, curvature every 10 steps |
| Good at | directions with very different curvature |
| Weak at | the curvature code depends on the loss; its gain over a tuned AdamW is disputed |
| Used by | we found no large public model that reports it |

Learn from Sophia, but start with AdamW. Try Sophia when you have the budget to tune both.

> [!TAKEAWAYS]
> - Slope divided by curvature is the distance to the bottom of a parabola.
> - Where the curvature is negative, Newton's step goes up. The clip turns it into a safe step of the sign.
> - Random signs, or labels drawn from the model, give the curvature of each weight without the full matrix.
> - The claim of double speed did not hold in later tests with a well tuned AdamW.

## Check yourself

<details>
<summary>The slope is −6 and the curvature is 3. Where is the lowest point of the parabola?</summary>

At $$-(-6)/3 = +2$$ from here.

</details>

<details>
<summary>What does Sophia do when its curvature estimate is exactly zero?</summary>

It divides by the tiny $$\epsilon$$. The clip cuts the result to ±1, so the weight moves by $$\eta$$ against the slope.

</details>

<details>
<summary>Why must the labels for the curvature come from the model and not from the data?</summary>

Only then is the average gradient zero and the average square equal to the curvature part. With real labels it measures the errors of the model as well.

</details>

## The next problem

Sophia uses curvature to get down faster. But curvature tells one more thing: whether you ended in a narrow hole or in a wide plain. Does it matter which one? [Sharpness-aware minimization](optimizer-sharpness-aware.md) says yes.

<!--PAGE
slug: optimizer-sharpness-aware
title: "Sharpness-Aware Minimization: Look Uphill First"
description: "Two models can have the same training loss and do very differently on new data. SAM looks for places where the whole neighbourhood is low. Its derivation, steps by hand, a run with wrong labels, and the open question of why it works."
-->

Every optimizer so far had one goal: a low training loss. But you do not want a low training loss. You want a model that works on data it has never seen.

A large network can learn its training set by heart, even when some of the labels are wrong. Then the training loss is near zero, and the answers on new data are poor. Many settings of the weights reach zero. Which one should the optimizer choose?

> [!TIP] The whole idea in one minute
> Choose a place where the loss is low **and stays low all around**. **SAM**, sharpness-aware minimization, first takes a small step up to the worst point nearby. It measures the slope there, goes back, and steps down with that slope. It costs two gradients for each step.

## The idea: where to put your tent

You look for a place for your tent. One spot is at the bottom of a narrow hole, another in a wide and flat field. Both are low. If you put the tent one metre beside the plan, the hole is a disaster, and the field is fine.

New data moves the loss surface a little. A narrow minimum has no room for this.

{{SK:o3_shift|The training loss and the loss on new data are never quite the same. In a wide valley the difference costs less.}}

> [!DEFINITION] Sharpness
> How much the training loss can rise when the weights move by at most a small distance $$\rho$$. A narrow valley is sharp, a wide one is flat.

## The equation, and where it comes from

SAM changes the goal. In place of the loss at $$w$$, it lowers the **worst loss nearby**:

$$
\min_w\ \max_{\lVert e \rVert \le \rho}\ L(w + e)
$$

- $$e$$ is a small move of the weights. The paper writes $$\epsilon$$ for it.
- $$\rho$$ is the radius: how far around we look. The usual start is 0.05.
- $$\lVert e \rVert$$ is the length of the move, over all weights of the model together.

To find the exact worst point, we would need a search at every step. Two approximations make it cheap.

### First: where is the worst point?

For a small move, the loss changes by about the slope times the move:

$$
L(w + e) \approx L(w) + g \cdot e
$$

We want the $$e$$ of length $$\rho$$ that makes $$g \cdot e$$ largest. A product of two arrows is largest when they point the same way. So $$e$$ points along $$g$$, and has length $$\rho$$:

$$
\hat e = \rho\, \frac{g}{\lVert g \rVert}
$$

It is one step **uphill**.

### Second: which way is down?

Now we lower $$L(w + \hat e)$$. But $$\hat e$$ depends on $$w$$ too. By the chain rule, the exact gradient has two parts. One is the slope at the new point. The other comes from the change of $$\hat e$$ and needs second derivatives. SAM drops it:

$$
w_{t+1} = w_t - \eta\ \nabla L\big(w_t + \hat e_t\big)
$$

So the recipe is four moves. Note that the step starts from the old place, not from the point up the hill.

{{SK:o3_moves|One step of SAM. Only the slope from up the hill is used for the step.}}

### What it really lowers

Put $$\hat e$$ into the first approximation:

$$
L(w + \hat e) \approx L(w) + \rho\, \frac{g \cdot g}{\lVert g \rVert} = L(w) + \rho\, \lVert g \rVert
$$

So, for small $$\rho$$, SAM lowers the loss **plus ρ times the length of the gradient**. It likes places that are low and where the ground is level all around.

## Three steps by hand

Our valley from $$(10, 1)$$, with $$\eta = 0.05$$ and $$\rho = 0.5$$. In step 1 the gradient is $$(10, 20)$$ with length 22.36. So $$\hat e = 0.5 \times (10, 20) / 22.36 = (0.224, 0.447)$$.

| Step | Slope here | Look at | Slope there | New place | Loss |
|---|---|---|---|---|---|
| 1 | (10, 20) | (10.224, 1.447) | (10.224, 28.944) | (9.489, −0.447) | 47.02 |
| 2 | (9.489, −8.944) | (9.853, −0.790) | (9.853, −15.803) | (8.996, 0.343) | 41.64 |
| 3 | (8.996, 6.859) | (9.394, 0.646) | (9.394, 12.922) | (8.526, −0.303) | 37.27 |

Here SAM is no help. Plain gradient descent with the same rate would reach $$y = 0$$ in one step. SAM sees a steeper slope up the wall and goes too far. This valley has only one lowest point, so there is nothing to choose.

### A valley where there is a choice

Take $$L = (1 + y^2)\,x^2/2$$. Every place with $$x = 0$$ has loss 0. But the walls are steep where $$y$$ is large: the curvature across the floor is $$1 + y^2$$.

Start at $$(1, 2)$$ with $$\eta = 0.1$$. A plain step goes down to the floor and stops at $$y = 1.73$$, with curvature 4.00. There the slope is zero.

SAM with $$\rho = 0.5$$ also reaches the floor. But it looks up the wall, and on the wall the slope points a little toward the wide end. After 50 steps it is at $$y = 0.33$$, after 200 steps at 0.00, where the curvature is 1.00. **The loss is the same, but the place is four times flatter.**

{{SCENE:opt_o3_floor|A valley with a level floor, narrow at one end and wide at the other. The plain step stops where it first touches the floor. SAM slides to the wide end.}}

## In code

```python
def sam_step(w, loss_fn, lr, rho=0.05):
    g = grad(loss_fn, w)                      # slope here
    e = rho * g / (g.norm() + 1e-12)          # a short way up
    g_up = grad(loss_fn, w + e)               # slope there
    return w - lr * g_up                      # step from the old place
```

Use one length for the whole model, not one for each layer. In place of the last line you can give `g_up` to any optimizer, such as momentum or AdamW. SAM is a **wrapper**, not a full optimizer. PyTorch has none built in. Our base step is the same as `torch.optim.SGD` with momentum to 16 digits, and with $$\rho = 0$$ our SAM is exactly that.

## A real run: digits with wrong labels

We took only 4,000 digits for training and trained a network with three layers. In a second round we gave 40% of them a wrong label. The test digits are always correct. SAM needs two gradients for each step, so it got **half of the passes**: 50 against 100.

Then we asked a harder question. Everyone may choose the best length of training, and SAM its radius, on digits kept apart. This "stopping early" is the simplest protection against learning by heart.

| Test accuracy, five random starts | Correct labels | 40% wrong labels |
|---|---|---|
| Plain momentum, 100 passes | 94.2% | 67.3% |
| SAM, 50 passes | 94.9% | 72.7% |
| Plain momentum, best length | 94.2% | 90.0% |
| SAM, best length | 94.9% | 91.2% |

{{FIG:o3_sam_runs|With wrong labels, SAM helps a little, and stopping early helps far more. Both together are best.}}

With correct labels, SAM gains 0.7 points. With wrong labels and full length, the plain network repeats every wrong label, and SAM repeats 97.5% of the training labels. So SAM also learns them by heart, only more slowly.

Stopping early is the big win: after 4 passes, plain momentum gets 90.0%. SAM with its best length adds 1.2 points more.

![A terminal window with the steps on two valleys and the accuracy of each method on digits](/img/writings/optimizers/o3_sharp-run.png)

*The output of our script `o3_sharp.py`.*

We also measured how much the training loss rises after one uphill step of length 0.1. With wrong labels, the plain network at full length rises the **least**, 0.0002 against 0.0083 for SAM. Yet it is the worst on new data. It has made its answers so sure that the loss is near zero all around. So this simple measure of sharpness does not predict the result here.

**What this does not show.** This is a small network on easy pictures, with one pattern of wrong labels. We tuned only the radius and the length.

## What the paper claims

![Error reduction by SAM on several data sets, next to a sharp minimum of SGD and a wide minimum of SAM](/img/writings/optimizers/o3-sam-figure.png)

*From [Sharpness-Aware Minimization for Efficiently Improving Generalization](https://arxiv.org/abs/2010.01412), Foret, Kleiner, Mobahi and Neyshabur.*

These are the numbers of the authors. They gave the plain method twice as many passes over the data, which is fair.

- A wide ResNet on CIFAR-100: the error fell from 18.8% to 16.5%.
- CIFAR-10 with 40% wrong labels: accuracy rose from 68.8% to 93.4%.

Vision transformers gain as well. [Chen, Hsieh and Gong](https://arxiv.org/abs/2106.01548) report 79.9% in place of 74.6% for a ViT-B/16 on ImageNet, without extra data.

## Does a wide valley really explain it?

The picture with the tent is helpful, but it is not proven. There are two problems.

**You can change the sharpness and keep the model.** Take a network with two layers and ReLU between them. Multiply the first layer by 10 and divide the second by 10. Every output stays the same, so new data gets the same answers.

But the loss is now much sharper along some weights. [Dinh and others](https://arxiv.org/abs/1703.04933) showed this in 2017. A version named [ASAM](https://arxiv.org/abs/2102.11600) measures the radius in proportion to each weight to avoid the problem.

**Flat is not always good.**

![The abstract of a paper that finds cases where flatness does not explain good results on new data](/img/writings/optimizers/o3-sam-doubt.png)

*From [Sharpness Minimization Algorithms Do Not Only Minimize Sharpness To Achieve Better Generalization](https://arxiv.org/abs/2307.11007), Wen, Li and Ma, 2023.*

For small networks they found very flat solutions that do badly on new data. In some of these cases SAM still did well. So SAM can help, but "because it is flat" is not the full reason.

## SAM at a glance

| | |
|---|---|
| Stores per weight | that of the base optimizer, and a copy of the move $$\hat e$$ during the step |
| Extra cost | a second gradient at each step, so about twice the time |
| Settings | $$\rho$$ = 0.05 to start; try 0.01 to 0.5; the other settings stay |
| Good at | small data, wrong labels, vision transformers trained from the start |
| Weak at | training with one pass over huge data, where there is little to learn by heart; double cost |
| Used by | research on vision models, such as the ViT study above |

Use it when the training score is much better than the score on new data, and when you can pay double. First compare it with simpler help, such as stopping early.

> [!TAKEAWAYS]
> - The same training loss can hide very different results on new data.
> - SAM lowers the worst loss within a distance $$\rho$$, not the loss at one point.
> - One step: slope here, a short way up, slope there, go back, step down.
> - For small $$\rho$$ it lowers the loss plus $$\rho$$ times the length of the gradient.
> - It often helps, but flatness alone does not explain why.

## Check yourself

<details>
<summary>The gradient is (3, 4) and ρ is 0.1. Where does SAM measure its second slope?</summary>

The length is 5, so $$\hat e = 0.1 \times (3, 4)/5 = (0.06, 0.08)$$. It measures at $$w + (0.06, 0.08)$$.

</details>

<details>
<summary>Why must a fair test give the plain method twice as many steps?</summary>

SAM uses two gradients for each step. With equal steps it would get twice the computing time.

</details>

<details>
<summary>Why does a plain step stop at the narrow end of the level floor?</summary>

The loss on the floor is 0, and the slope is zero there. The plain step sees only the point where it stands.

</details>

<details>
<summary>Name one reason to doubt that flatness is the full answer.</summary>

You can rescale two layers so that the loss gets sharper and every output stays the same.

</details>

## The whole path

This is the last page of the section. Every optimizer on the path repaired one failure of an earlier one:

1. [Gradient descent](optimizer-what-it-does.md) takes one step down the slope. In a narrow valley it zigzags.
2. [Momentum](optimizer-momentum.md) averages the slopes, so the zigzag cancels. But all weights still share one rate.
3. [Adam](optimizer-adam.md) gives every weight its own step, and [AdamW](optimizer-adamw.md) repairs its weight decay.
4. [LARS and LAMB](optimizer-lars-and-lamb.md) fit the step to each layer, for very large batches.
5. [Adafactor and 8-bit Adam](optimizer-adafactor-and-8-bit-adam.md) store less.
6. [Lion](optimizer-lion.md) keeps only the sign, and [Sophia](optimizer-sophia.md) adds a cheap look at the curvature.
7. SAM asks a new question: not how to get down, but where to end.

All of these treat a layer as a list of separate weights. [Muon](/papers/deepseek-v4/part-7-the-muon-optimizer) treats it as a matrix, and that page explains how. To see a race between AdamW and other ideas on one machine, with every failed try, read [Racing AdamW on a laptop](racing-adamw-on-a-laptop.md).

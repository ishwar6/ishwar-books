---
title: "Adapting ViT to a New Task"
description: "Section 3.2 by hand: a new head that starts at zero, larger pictures, and a table of positions that must be stretched like a map. Tested on the released ViT-B/16."
part: 3
covers: "§3.2, Appendix B.1.1 (the head)"
date: 2026-10-17
tags: [vit, vision-transformer, fine-tuning, transfer-learning, computer-vision]
---

A Vision Transformer (ViT) has learned to name 21,843 kinds of things in 14 million pictures. You need it for ten. Your pictures are also larger than the ones it was trained on. What can you keep, what must go, and what has to be stretched?

The paper answers in one short section. Two things change: the last layer, and the table that tells the model where each patch stands. We do both here on a real model and measure what happens.

## Fine-tuning: a new head for a new task {§3.2}

> [!PAPER] · §3.2
> [![The opening of Section 3.2, Fine-tuning and higher resolution: typically, we pre-train ViT on large datasets, and fine-tune to (smaller) downstream tasks. For this, we remove the pre-trained prediction head and attach a zero-initialized D by K feedforward layer, where K is the number of downstream classes](/img/papers/vit/p3-finetune-head.png)](/img/papers/vit/p3-finetune-head.png)
>
> **What it says:** "we pre-train ViT on large datasets, and fine-tune to (smaller) downstream tasks". To do so, "we remove the pre-trained prediction head and attach a zero-initialized $$D \times K$$ feedforward layer, where $$K$$ is the number of downstream classes."
>
> **What it means:**
>
> Think of a doctor who trained for years in a big hospital and then joins a small clinic. The clinic does not retrain the doctor from zero. It keeps everything the doctor knows and only teaches the clinic's own forms. The pre-trained body of ViT is the doctor; the head is the form.
>
> The old head answered one question: which of the 21,843 ImageNet-21k classes (or 18,000 JFT classes) is this? A new task asks a different question, with $$K$$ answers, so the old head is useless and is thrown away. The new head is one matrix of $$D \times K$$ numbers, 768 × 10 for ViT-B on a 10-class task, and every one of them starts at zero.
>
> The word "zero-initialized" looks like a detail, but it has a clean effect that we can measure. At the first step every class gets the same score, and the body of the network receives no gradient at all. We check this below.

> [!DEFINITION] Fine-tuning and downstream task
> **Pre-training** is the long first training on a very large set of pictures. **Fine-tuning** is a short second training on the task you care about. That task is called **downstream**, because it comes after.

> [!DEFINITION] Zero initialisation
> Starting a layer with every weight and bias equal to 0, instead of small random numbers. A zero layer outputs 0 for every input, so at the start it says nothing and adds no noise.

The released ViT-B/16 that was pre-trained on ImageNet-21k still has part of its old head. It is a "pre-logits" layer, a matrix of 768 × 768 followed by a tanh curve. The layer for the 21,843 classes on top of it was not released. Appendix B.1.1 says what is removed:

> [!PAPER] · Appendix B.1.1
> [![Appendix B.1.1: when transferring ViT models to another dataset, we remove the whole head (two linear layers) and replace it by a single, zero-initialized linear layer outputting the number of classes required by the target dataset. We found this to be a little more robust than simply re-initializing the very last layer](/img/papers/vit/p3-b11-head.png)](/img/papers/vit/p3-b11-head.png)
>
> **What it says:** "we remove the whole head (two linear layers) and replace it by a single, zero-initialized linear layer". This was "a little more robust than simply re-initializing the very last layer."
>
> **What it means:**
>
> The pre-training head has two layers: the pre-logits layer and the class layer. A common habit is to keep the first and replace only the second. The paper removes both, so the new task reads the [class] token's representation directly, as [Equation 4](vit-one-encoder-layer.md) defines it.
>
> "A little more robust" is an honest phrase. The authors do not claim it is much better, only that it worked a little more reliably. One way to read it: the pre-logits layer was shaped to serve 21,843 classes. For a new task, it is one more layer that must unlearn that shape.

We load this model into a classifier for 10 classes, set the new head to zero, and send in one batch of 32 pictures. They come from Imagenette, a small public set with 10 easy ImageNet classes.

```python
model = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224-in21k', num_labels=10)
torch.nn.init.zeros_(model.classifier.weight); torch.nn.init.zeros_(model.classifier.bias)
loss = F.cross_entropy(model(pixel_values=x).logits, y); loss.backward()
```

```text
== 0. data: Imagenette, 9469 training and 3925 validation pictures, 10 classes; device mps ==
  loaded google/vit-base-patch16-224-in21k into a 10-class classifier
  the pre-logits layer (768 x 768 + tanh) is dropped: model.vit.pooler is None
  new head: Linear(in_features=768, out_features=10, bias=True) with every weight and bias set to 0 (7,690 numbers)

== 1. step 0 with the zero head ==
  logits of the first picture: [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]  -> softmax gives 0.1 to each of the 10 classes
  loss = -ln(0.1) = ln 10 = 2.302585;  measured 2.302585
  gradient of the head weight by hand, (softmax - one_hot)^T y / batch: norm 1.2152; autograd: 1.2152; max |difference| 0.0e+00
  gradient reaching the body (all 85.8M other numbers): norm 0.0  (W_head^T (softmax - one_hot) = 0 because W_head = 0)
  for comparison, a random head (normal, std 0.02): loss 2.3175, gradient reaching the body: norm 0.561, logits of picture 1 range -0.13 to 0.13
```

The first loss is exactly $$\ln 10$$. Ten equal scores give each class a probability of 0.1, and the loss is minus the logarithm of the probability of the right class: $$-\ln 0.1 = 2.3026$$.

The last lines are the surprise. The body gets a gradient of exactly 0. A **gradient** says how each weight should change to lower the loss. To see why it is 0, write the scores as $$\mathbf{s} = W\mathbf{y}$$. Here $$\mathbf{y}$$ holds the 768 numbers that stand for the picture. $$W$$ is the new head, written here with one row for each of the 10 classes.

1. For a softmax with this loss, the gradient for the scores is $$\mathbf{p} - \mathbf{t}$$. $$\mathbf{p}$$ holds the ten probabilities. $$\mathbf{t}$$ is 1 for the right class and 0 for the others ("one-hot"). So the gradient is negative for the right class, and a training step raises its score.
2. A small change of $$\mathbf{y}$$ changes the scores through $$W$$. So the gradient travels back through $$W$$:

$$
\frac{\partial \mathcal{L}}{\partial \mathbf{y}} = W^\top(\mathbf{p} - \mathbf{t}) = \mathbf{0} \quad \text{when } W = \mathbf{0}
$$

3. The head itself gets the gradient $$(\mathbf{p} - \mathbf{t})\,\mathbf{y}^\top$$. That is not zero, because $$\mathbf{y}$$ is not zero.

With two classes and $$\mathbf{y} = (2, 1)$$: both probabilities are 0.5. If class 1 is right, $$\mathbf{p} - \mathbf{t} = (-0.5, 0.5)$$. The head gets the gradient rows $$(-1, -0.5)$$ and $$(1, 0.5)$$. The body gets zeros.

So step 1 changes only the head. From step 2 on, the head is no longer zero and the body starts to move.

A random head does the opposite. Its scores are noise, and its loss starts at 2.3175, above $$\ln 10$$. That noise sends a gradient of size 0.561 into all 85.8 million trained weights in the first step. The zero head lets the body wait until the head has learned something.

{{FIG:p3_head_swap|The head swap. Left: the ImageNet-21k checkpoint ends in a pre-logits layer (768 × 768, tanh) and a 21,843-class layer. Both are removed. Right: one new 768 × 10 layer of zeros reads the [class] representation. At step 0 all ten scores are 0, the loss is ln 10 = 2.3026, the head gets a gradient and the body gets none.}}

## Fine-tuning at a higher resolution {§3.2}

> [!PAPER] · §3.2
> [![Section 3.2 continued: it is often beneficial to fine-tune at higher resolution than pre-training (Touvron et al., 2019; Kolesnikov et al., 2020). When feeding images of higher resolution, we keep the patch size the same, which results in a larger effective sequence length. The Vision Transformer can handle arbitrary sequence lengths (up to memory constraints), however, the pre-trained position embeddings may no longer be meaningful](/img/papers/vit/p3-higher-res.png)](/img/papers/vit/p3-higher-res.png)
>
> **What it says:** "It is often beneficial to fine-tune at higher resolution than pre-training". The patch size stays the same, "which results in a larger effective sequence length". ViT "can handle arbitrary sequence lengths", but "the pre-trained position embeddings may no longer be meaningful."
>
> **What it means:**
>
> Pre-training runs at 224 × 224 pixels because it is long and expensive. Fine-tuning is short, so it can afford bigger pictures, and bigger pictures show finer detail. Table 4 sets the usual fine-tuning size at 384 × 384.
>
> Keep the patch at 16 × 16 pixels and the picture at 384, and you get $$384/16 = 24$$ patches per side, so 576 patches instead of 196. The weights of the encoder do not care: the same matrices act on every token, however many there are. Only one part of the model has a fixed size, the table of position embeddings. It has 197 rows, and the longer sequence needs 577.

The arithmetic for patches of side $$P = 16$$, with $$N = HW/P^2$$:

$$
N_{224} = \frac{224 \times 224}{16^2} = 14 \times 14 = 196, \qquad N_{384} = \frac{384 \times 384}{16^2} = 24 \times 24 = 576
$$

With the extra [class] token, the list grows from 197 to 577 tokens, about 2.9 times. Attention compares every pair, so its pairs grow from 38,809 to 332,929, about 8.6 times. The whole work for one picture grows from about 34.9 to 110.3 billion operations. That is our count from the shapes.

Why is a larger size "often beneficial"? One of the two papers that ViT cites for this looks exactly at this effect:

> [!PAPER] Touvron et al. (2019), Fixing the train-test resolution discrepancy · Abstract
> [![The abstract of Touvron et al. (2019): data-augmentation is key; existing augmentations induce a significant discrepancy between the size of the objects seen by the classifier at train and test time: in fact, a lower train resolution improves the classification at test time. We propose a simple strategy that employs different train and test resolutions, relying on a computationally cheap fine-tuning of the network at the test resolution. A ResNet-50 trained on 128 by 128 images reaches 77.1% top-1 accuracy on ImageNet, and 79.8% when trained at 224 by 224](/img/papers/vit/p3-ext-touvron.png)](/img/papers/vit/p3-ext-touvron.png)
>
> **What it says:** common augmentations create "a significant discrepancy between the size of the objects seen by the classifier at train and test time"; "a lower train resolution improves the classification at test time"; the fix is "a computationally cheap fine-tuning of the network at the test resolution".
>
> **What it means:**
>
> During training, pictures are randomly cropped and zoomed, so objects look larger than in the plain test pictures. Testing at a higher resolution makes test objects larger too, so the two match again. A short fine-tuning at the test resolution then repairs the rest.
>
> This is the habit ViT follows: train long at a small size, fine-tune briefly at a larger one. For a CNN the change is easy, because a convolution slides over any size of grid. For ViT one piece does not stretch by itself, and the next sentence of the paper fixes it.

## Stretching the table of positions

> [!PAPER] · §3.2
> [![The end of Section 3.2: we therefore perform 2D interpolation of the pre-trained position embeddings, according to their location in the original image. Note that this resolution adjustment and patch extraction are the only points at which an inductive bias about the 2D structure of the images is manually injected into the Vision Transformer](/img/papers/vit/p3-interpolation.png)](/img/papers/vit/p3-interpolation.png)
>
> **What it says:** "We therefore perform 2D interpolation of the pre-trained position embeddings, according to their location in the original image." This step and the patch cutting "are the only points at which an inductive bias about the 2D structure of the images is manually injected".
>
> **What it means:**
>
> The 196 position rows were learned for a 14 × 14 grid. Lay them out on that grid, like 196 pins on a map. Now stretch the map to 24 × 24. Each new pin gets a value made from the old pins nearest to its place, and the stretched map has 576 pins.
>
> "2D" is the key word. The rows are not stretched as one long list, which would mix the end of one grid row with the start of the next. They are stretched as a grid, rows and columns separately. Together with the cut into patches, it is the only moment when the model is told that its patches form a picture.

> [!DEFINITION] Interpolation
> Filling in values between known values. If a thermometer reads 10° at noon and 14° at 2 pm, linear interpolation guesses 12° at 1 pm. **Bilinear** interpolation does the same on a grid: first along the rows, then along the columns. **Bicubic** uses 4 × 4 neighbours and a smoother curve.

**A tiny example first.** The official code stretches the grid with linear interpolation in each direction, and keeps the corners. Here a 2×2 grid becomes 3×3 ([`vit_part3_posemb.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_posemb.py)):

```text
== 1. resize a 2x2 grid to 3x3 the way the official code does (scipy.ndimage.zoom, order=1 = linear) ==
  grid 2x2: [[0.0, 1.0], [2.0, 3.0]]
    0.00  0.50  1.00
    1.00  1.50  2.00
    2.00  2.50  3.00
  corners stay, the new middle row and column are averages of their neighbours: (0+1)/2 = 0.5, (0+2)/2 = 1, (0+1+2+3)/4 = 1.5
```

Check it by hand. The four corners keep their values 0, 1, 2 and 3. The new top-middle value sits halfway between 0 and 1, so it is 0.5. The centre sits halfway between all four, so it is $$(0 + 1 + 2 + 3)/4 = 1.5$$.

{{FIG:p3_interp_tiny|Bilinear interpolation on the smallest grid. Left: a 2×2 grid of values 0, 1, 2, 3. Right: the same grid stretched to 3×3. The corners keep their values; each new cell is the average of the old cells around its place (0.5, 1, 1.5, 2, 2.5).}}

**The formula.** The old grid has $$n_{\text{old}}$$ rows and the new one $$n_{\text{new}}$$, both counted from 0. First and last row must stay first and last. So row $$n_{\text{new}} - 1$$ must land on $$n_{\text{old}} - 1$$, and the rows between are spread evenly:

$$
y = i \cdot \frac{n_{\text{old}} - 1}{n_{\text{new}} - 1}, \qquad \text{row}_{\text{new}}(i) = (1 - \delta)\,\text{row}_{\text{old}}(\lfloor y \rfloor) + \delta\,\text{row}_{\text{old}}(\lfloor y \rfloor + 1), \quad \delta = y - \lfloor y \rfloor
$$

| Sign | Meaning |
|---|---|
| $$i$$ | a row of the new grid |
| $$y$$ | its place on the old grid, usually between two rows |
| $$\lfloor y \rfloor$$ | $$y$$ rounded down: the old row just before it |
| $$\delta$$ | how far the place lies past that row, from 0 to 1 |

The same rule then runs along the columns. Each "value" here is a whole vector of 768 numbers, mixed number by number. For ViT-B/16 at 384 pixels, new row 5 sits at $$5 \times 13/23 = 2.8261$$. So it takes 0.1739 of old row 2 and 0.8261 of old row 3.

**The real table.** We wrote this rule as a plain loop and compared it with SciPy and with the library:

```text
== 2. the position table of google/vit-base-patch16-224 ==
  E_pos (197, 768) = 1 row for [class] + 196 rows = a 14x14 grid of 768 numbers
  at 384 pixels: 384/16 = 24 patches per side, N = 576, so 577 rows are needed: 380 rows do not exist
  our bilinear 14x14 -> 24x24: (24, 24, 768); max |difference| vs scipy.ndimage.zoom(order=1): 2.3e-15
  new row 5 sits at old position 5 x 13/23 = 2.8261: 0.1739 of old row 2 + 0.8261 of old row 3
  library interpolate_pos_encoding: bicubic, align_corners=False; our bicubic call matches it: max |difference| 0.0e+00
  bilinear (official) vs bicubic (library) position rows: mean |difference| 0.0131, mean |value| 0.0784
  corner row (0,0) kept by bilinear: max |difference| 0.0e+00
```

Our loop agrees with SciPy to $$2 \times 10^{-15}$$, which is rounding. The Hugging Face library does something slightly different: it uses bicubic interpolation. The two tables differ by 0.0131 on average, while the numbers themselves have an average size of 0.0784. They are close, but not the same.

What does the stretch keep? Take the position vector of row 3, column 10, and compare it with all others by their **cosine**. That is 1 for the same direction and 0 for unrelated ones. In the old grid it is most like its four neighbours (0.79 to 0.81) and unlike the far corner (−0.29). After the stretch, the same place shows the same pattern, only smoother (0.92 to 0.95).

{{FIG:p3_posemb_sim|Cosine similarity of one position row with all others, before and after the 2D interpolation. Left: the 14×14 grid of google/vit-base-patch16-224, row (3, 10), bright near itself and dark far away. Right: the 24×24 grid after the bilinear stretch, the same place (5, 18): the same map, stretched.}}

## Does it work?

We ran the ViT-B/16 that was fine-tuned on ImageNet on 3,925 pictures of Imagenette. We tried 224 and 384 pixels, and several ways to fill the table. Nothing is trained here.

```text
== 4. accuracy on the Imagenette validation set: 3925 pictures (160 px on the short side), device mps ==
  the ImageNet head of the checkpoint is read at the 10 Imagenette classes; no training; "of 1000" = the top class of all 1000 must be right
  224, the training resolution (196 patches)     accuracy 99.54% (of 10)   83.13% (of 1000)   [65 s]
  384, 2D bilinear (the official code)           accuracy 99.69% (of 10)   84.76% (of 1000)   [196 s]
  384, 2D bicubic (the library)                  accuracy 99.69% (of 10)   84.97% (of 1000)   [1582 s]
  384, 1D: the 196 rows stretched as one list    accuracy 92.00% (of 10)   48.38% (of 1000)   [1583 s]
  384, no position rows at all (zeros)           accuracy 52.64% (of 10)   13.99% (of 1000)   [297 s]
```

Scored over all 1,000 ImageNet classes, the two stretched maps keep the model working at 384 pixels: 84.76% and 84.97%, against 83.13% at 224.

The wrong stretch is a disaster. Stretch the 196 rows as one list, and the accuracy falls to 48.38%. A list treats the last patch of one row and the first patch of the next as neighbours. So most new vectors land in the wrong place. With no positions at all, the model falls to 13.99%, because attention alone [cannot see order](vit-attention-by-hand.md).

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vt_stretch"></div><figcaption>One smooth hill on the 14 × 14 grid of positions, and two ways to make it 24 × 24. As a map, the hill stays a hill. As a list, its rows slip against each other and the hill is torn. The accuracy of the real model falls with it.</figcaption></figure>

{{FIG:p3_res_acc|Accuracy of the released ViT-B/16 (ImageNet fine-tuned) on the 3,925 Imagenette validation pictures, scored over all 1,000 ImageNet classes, with five versions of the position table and no training. The 2D stretches keep the model working at 384; a 1D stretch of the list or no position rows at all break it.}}

Three limits. Most of these pictures come from ImageNet's training set, so this model has seen them before. Compare the five ways with each other, and do not read them as scores on new pictures.

The paper always fine-tunes after the stretch, and we did not. So our numbers show only that the stretched table is a good start. Also, Imagenette stores its pictures at 160 pixels, so 384 pixels add no new detail. The small gain cannot come from detail. It fits the explanation of Touvron et al. that objects simply look larger.

(The times in brackets include waiting for another job on the same chip. They say nothing about speed.)

> [!TAKEAWAYS]
> - Fine-tuning removes the whole old head and adds one new layer of $$D \times K$$ zeros.
> - With a zero head, the first loss is exactly $$\ln K$$, and the body gets no gradient in the first step.
> - Fine-tuning at 384 pixels with the same patch size gives 577 tokens in place of 197.
> - The table of positions is stretched as a 2D map. As a list it breaks: 48.38% against 84.76% in our test.
> - The patch cut and this stretch are the only places where the 2D structure of a picture is put in by hand.

## Check yourself

<details><summary>Why do the weights of the encoder not care about the number of tokens?</summary>

Each matrix works on one token at a time, and attention makes a table of any size. Only the table of positions has one row per token, so only it must change.

</details>

<details><summary>After step 1, why does the body start to learn?</summary>

The first step changed the head, so $$W$$ is no longer zero. Then $$W^\top(\mathbf{p} - \mathbf{t})$$ is not zero either, and the gradient reaches the body.

</details>

**Try it yourself.** Stretch a row of three values, 0, 4 and 6, to five values.

<details><summary>Answer</summary>

New place $$i$$ sits at $$i \cdot 2/4$$: 0, 0.5, 1, 1.5 and 2. The values are 0, 2, 4, 5 and 6.

</details>

Next: on [which pictures is ViT trained, and who are its rivals](vit-datasets-and-rivals.md)?

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Touvron et al. on picture size](https://arxiv.org/abs/1906.06423) · [the model from ImageNet-21k](https://huggingface.co/google/vit-base-patch16-224-in21k) · [vit_part3_posemb.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_posemb.py)

<figure><img src="/img/papers/vit/part3_posemb-run.png" alt="Terminal output of vit_part3_posemb.py: the 2 by 2 to 3 by 3 example, the 14 by 14 to 24 by 24 stretch checked against SciPy and the library, the similarity numbers and the accuracy of five position tables on Imagenette" loading="lazy" /><figcaption>The real output of vit_part3_posemb.py.</figcaption></figure>

<!--PAGE
slug: vit-datasets-and-rivals
title: "The Pictures and the Rivals"
description: "Section 4.1: three training sets from 1.3 million to 303 million pictures, the tests that follow, and the two convolutional rivals. With Batch Norm, Group Norm and Weight Standardization worked by hand."
covers: "§4 (opening), §4.1 (Datasets, baselines)"
-->

You have built a new kind of engine. To show that it is good, you need three things: fuel, a race track and a strong opponent. A weak opponent would prove nothing.

For the Vision Transformer (ViT), the fuel is pictures, up to 303 million of them. The tracks are public tests such as ImageNet. The opponents are the best convolutional networks (CNNs) of 2020. This page introduces all three, and shows one small change that makes a CNN a stronger opponent. The main opponent is a **ResNet**, a deep CNN in which each block adds its input back to its output.

## The experiments: three model families {§4}

> [!PAPER] · §4
> [![The opening of Section 4, Experiments: we evaluate the representation learning capabilities of ResNet, Vision Transformer (ViT), and the hybrid. To understand the data requirements of each model, we pre-train on datasets of varying size and evaluate many benchmark tasks. When considering the computational cost of pre-training the model, ViT performs very favourably, attaining state of the art on most recognition benchmarks at a lower pre-training cost. Lastly, we perform a small experiment using self-supervision](/img/papers/vit/p3-experiments-intro.png)](/img/papers/vit/p3-experiments-intro.png)
>
> **What it says:** the paper evaluates "the representation learning capabilities of ResNet, Vision Transformer (ViT), and the hybrid", pre-trained on "datasets of varying size". ViT reaches the state of the art "at a lower pre-training cost". A small experiment uses "self-supervision".
>
> **What it means:**
>
> This paragraph is the table of contents of the results. Three model families, three dataset sizes, many tasks, and the cost of each run. [ViT Against the Best](part-4-results.md) starts with the results. [The scaling study](part-5-scaling-and-inside-vit.md) reads the cost.
>
> "Representation learning" is the frame for everything. The real product of pre-training is not the head, which is thrown away. It is the body, which turns any picture into a useful vector. Every test that follows asks how good that vector is for a new task.

> [!DEFINITION] Representation
> The vector that a model makes from a picture, before any head for a special task. In ViT-B it has 768 numbers. In a good representation, pictures of the same kind lie close together, so a simple head can separate the classes.

## Datasets {§4.1}

> [!PAPER] · §4.1
> [![Section 4.1, Datasets: to explore model scalability, we use the ILSVRC-2012 ImageNet dataset with 1k classes and 1.3M images, its superset ImageNet-21k with 21k classes and 14M images, and JFT with 18k classes and 303M high-resolution images. We de-duplicate the pre-training datasets with respect to the test sets of the downstream tasks following Kolesnikov et al. (2020)](/img/papers/vit/p3-datasets.png)](/img/papers/vit/p3-datasets.png)
>
> **What it says:** three pre-training sets of growing size: ImageNet ("1k classes and 1.3M images"), ImageNet-21k ("21k classes and 14M images") and JFT ("18k classes and 303M high-resolution images"). "We de-duplicate the pre-training datasets w.r.t. the test sets of the downstream tasks."
>
> **What it means:**
>
> Each step up is about 11 and then 22 times bigger in pictures: 1.3 million, 14 million, 303 million. That ladder is the paper's main experiment. Train the same model on each rung and see when ViT starts to beat ResNets (see [How Much Data?](vit-how-much-data.md)).
>
> De-duplication is a quiet but important step. A collection of 303 million pictures can easily hold copies of test pictures of CIFAR or Pets. A model that saw the test picture in pre-training would get an unfair head start. So near-copies of every downstream test picture are removed from the pre-training data first.

{{FIG:p3_datasets|The three pre-training datasets of the paper on a log scale, with our fine-tuning set for comparison. ImageNet: 1.3M pictures, 1k classes. ImageNet-21k: 14M, 21k classes. JFT-300M: 303M, 18k classes. Imagenette, which we use: 9,469 training pictures, 10 classes, 31,999 times fewer than JFT.}}

> [!PAPER] · §4.1
> [![Section 4.1 continued: we transfer the models trained on these dataset to several benchmark tasks: ImageNet on the original validation labels and the cleaned-up ReaL labels (Beyer et al., 2020), CIFAR-10/100 (Krizhevsky, 2009), Oxford-IIIT Pets (Parkhi et al., 2012), and Oxford Flowers-102 (Nilsback and Zisserman, 2008). For these datasets, pre-processing follows Kolesnikov et al. (2020)](/img/papers/vit/p3-transfer-tasks.png)](/img/papers/vit/p3-transfer-tasks.png)
>
> **What it says:** the pre-trained models are transferred to ImageNet (with its original labels and "the cleaned-up ReaL labels"), "CIFAR-10/100", "Oxford-IIIT Pets" and "Oxford Flowers-102". The "pre-processing follows Kolesnikov et al. (2020)".
>
> **What it means:**
>
> These are the downstream tasks of Table 2. There is a big one (ImageNet), two with tiny 32 × 32 pictures (CIFAR) and two fine-grained ones (pet breeds and flower species). Together they test whether one pre-trained body helps on very different problems.
>
> Copying the pre-processing of BiT matters for a fair fight. BiT is the ResNet baseline, so the pictures are prepared in the same way for both families.

> [!DEFINITION] ImageNet ReaL
> "Reassessed Labels" (Beyer et al., 2020): new labels for the ImageNet validation pictures, collected again by people. Some original labels were wrong or too narrow (a picture with a dog and a ball has one label). ReaL allows several correct labels, so it rewards models that are right and were marked wrong.

> [!DEFINITION] CIFAR-10 and CIFAR-100, Pets, Flowers-102
> **CIFAR-10** and **CIFAR-100** have tiny pictures of 32×32 pixels in 10 and 100 classes. **Oxford-IIIT Pets** has 37 breeds of cats and dogs. **Oxford Flowers-102** has 102 kinds of flowers. The last two are small and need a sharp eye.

> [!PAPER] · §4.1
> [![Section 4.1 continued: we also evaluate on the 19-task VTAB classification suite (Zhai et al., 2019b). VTAB evaluates low-data transfer to diverse tasks, using 1 000 training examples per task. The tasks are divided into three groups: Natural, tasks like the above, Pets, CIFAR, etc.; Specialized, medical and satellite imagery; and Structured, tasks that require geometric understanding like localization](/img/papers/vit/p3-vtab.png)](/img/papers/vit/p3-vtab.png)
>
> **What it says:** "the 19-task VTAB classification suite" tests "low-data transfer to diverse tasks, using 1 000 training examples per task", in three groups: "Natural", "Specialized" (medical and satellite pictures) and "Structured" ("geometric understanding like localization").
>
> **What it means:**
>
> VTAB, the Visual Task Adaptation Benchmark, is the hard exam. Each task gives only 1,000 labelled pictures. Some tasks look nothing like photos: a microscope slide, a satellite tile, or a rendered scene that asks how far away an object is.
>
> The three groups matter because a model can be good at one and poor at another. Natural tasks reward knowing objects. Structured tasks reward knowing where things are and how many there are, which a classifier of photos never practised. [Figure 2 of the paper](vit-vtab-nineteen-tasks.md) breaks the score down by group.

## The CNN baselines: ResNet (BiT) and Noisy Student {§4.1}

> [!PAPER] · §4.1, Model Variants
> [![For the baseline CNNs, we use ResNet (He et al., 2016), but replace the Batch Normalization layers (Ioffe and Szegedy, 2015) with Group Normalization (Wu and He, 2018), and used standardized convolutions (Qiao et al., 2019). These modifications improve transfer (Kolesnikov et al., 2020), and we denote the modified model ResNet (BiT)](/img/papers/vit/p3-bit-baseline.png)](/img/papers/vit/p3-bit-baseline.png)
>
> **What it says:** the baseline is a ResNet in which the authors "replace the Batch Normalization layers" with "Group Normalization" and use "standardized convolutions". "These modifications improve transfer", and the result is called "ResNet (BiT)".
>
> **What it means:**
>
> A fair race needs a strong opponent. A plain ResNet is not the best CNN for transfer. So the paper uses the version that the BiT paper tuned for exactly this job: pre-train big, fine-tune small.
>
> The two changes are both about normalisation, the step that keeps numbers inside a network in a sane range. The standard version, Batch Norm, depends on the other pictures in the batch. The BiT version depends only on the picture itself. The tiny example below shows the difference.

> [!DEFINITION] Batch Norm and Group Norm
> Both subtract a mean and divide by a spread. In training, **Batch Norm** takes them for each channel, over all places in all pictures of the batch. So the output of one picture depends on the others. Later it uses stored averages. **Group Norm** takes them inside one picture, over a group of channels.

> [!DEFINITION] Weight Standardization
> Normalise the weights, not the picture. Before a filter is used, its weights are moved to mean 0 and scaled to spread 1. The paper calls this "standardized convolutions".

The common formula is $$(x - \mu)/\sigma$$: the value minus the mean $$\mu$$, divided by the spread $$\sigma$$. The methods differ only in *which* numbers go into $$\mu$$ and $$\sigma$$. Here is picture A with 4 channels of 2 pixels each. We normalise it twice, each time with another partner:

```text
== 3. Batch Norm vs Group Norm on a tiny batch (4 channels, 2 pixels per channel, 2 groups) ==
  picture A, channel 1 = [1.0, 3.0]
  Batch Norm, A batched with partner 1: A channel 1 -> [-1.260, -0.700]
  Batch Norm, A batched with partner 2: A channel 1 -> [ 0.632,  1.265]   (same picture, different output)
  Group Norm, group 1 = channels 1 and 2 of A = [1.0, 3.0, 2.0, 2.0]: mean 2.000, std 0.707
  Group Norm: A channel 1 -> [-1.414,  1.414] with any partner (it never looks at the batch); torch GroupNorm agrees: True
  Weight Standardization: filter 2 = [1.0, 2.0, 3.0, 2.0]: mean 2.00, std 0.7071 -> [-1.414,  0.000,  1.414,  0.000]
  filter 1 = [0.2, -0.1, 0.5, 0.0] -> [ 0.218, -1.091,  1.528, -0.655]   (every filter now has mean 0 and std 1 before the convolution uses it)
```

With Batch Norm, the same picture gives $$[-1.260, -0.700]$$ with one partner and $$[0.632, 1.265]$$ with another. Its output depends on a stranger.

You can check the first number. Channel 1 of picture A is $$(1, 3)$$, and the first partner has $$(9, 9)$$. The mean of the four values is 5.5 and their variance is 12.75. So 1 becomes $$(1 - 5.5)/\sqrt{12.75} = -1.260$$. The second partner has $$(-5, -3)$$, with mean −1 and variance 10, so 1 becomes $$2/\sqrt{10} = 0.632$$.

With Group Norm, channels 1 and 2 of A form a group with the values 1, 3, 2 and 2. The mean is 2. The spread is $$\sqrt{(1 + 1 + 0 + 0)/4} = 0.707$$. So channel 1 becomes $$(1 - 2)/0.707 = -1.414$$ and $$(3 - 2)/0.707 = 1.414$$, with any partner.

{{FIG:p3_bn_gn|Which numbers are averaged. A batch of two pictures, each with four channels. Batch Norm (left) takes the mean of one channel across both pictures, so picture A's result depends on picture B. Group Norm (right) takes the mean of a group of channels inside one picture. The numbers are the tiny example: A's first channel becomes −1.260, −0.700 or 0.632, 1.265 with Batch Norm, and always −1.414, 1.414 with Group Norm.}}

The paper on Big Transfer gives the reason:

> [!PAPER] Kolesnikov et al. (2020), Big Transfer (BiT) · §2.1
> [![The BiT paper, Section 2.1: the second component is Group Normalization (GN) and Weight Standardization (WS). Batch Normalization (BN) is used in most state-of-the-art vision models to stabilize training. However, we find that BN is detrimental to Big Transfer for two reasons. First, when training large models with small per-device batches, BN performs poorly or incurs inter-device synchronization cost. Second, due to the requirement to update running statistics, BN is detrimental for transfer. GN, when combined with WS, has been shown to improve performance on small-batch training](/img/papers/vit/p3-ext-bit-gnws.png)](/img/papers/vit/p3-ext-bit-gnws.png)
>
> **What it says:** "BN is detrimental to Big Transfer for two reasons." With "small per-device batches" it "performs poorly or incurs inter-device synchronization cost", and the "requirement to update running statistics" hurts transfer. GN with WS fixes both.
>
> **What it means:**
>
> A big model trained on many chips sees only a few pictures per chip. Batch Norm then either averages over too few pictures, or must stop and share its averages across chips, which is slow.
>
> The second reason is about fine-tuning. Batch Norm carries running averages from pre-training, and a new task with different pictures makes them wrong. Group Norm has no running averages to go stale. ViT has the same property: its LayerNorm also works inside one token at a time.

> [!DEFINITION] BiT (Big Transfer)
> A recipe from the same Google team (Kolesnikov et al., 2020). Large ResNets with Group Norm and Weight Standardization are pre-trained on ImageNet-21k (BiT-M) or JFT-300M (BiT-L), then fine-tuned with one fixed rule. BiT-L is the main opponent in Table 2. The paper names ResNets by depth and width: R152x4 is 152 layers, four times wider than usual.

The second rival is Noisy Student. At the time, it held the record on ImageNet:

> [!PAPER] Xie et al. (2020), Self-training with Noisy Student · Abstract
> [![The abstract of Noisy Student: we present Noisy Student Training, a semi-supervised learning approach that works well even when labeled data is abundant; it achieves 88.4% top-1 accuracy on ImageNet. We first train an EfficientNet model on labeled images and use it as a teacher to generate pseudo labels for 300M unlabeled images. We then train a larger EfficientNet as a student model on the combination of labeled and pseudo labeled images, and iterate. During the learning of the student, we inject noise such as dropout, stochastic depth, and data augmentation via RandAugment](/img/papers/vit/p3-ext-noisy.png)](/img/papers/vit/p3-ext-noisy.png)
>
> **What it says:** "a semi-supervised learning approach" that reaches 88.4% on ImageNet. A teacher EfficientNet "generate[s] pseudo labels for 300M unlabeled images"; a "larger EfficientNet as a student model" learns from both, with noise such as "dropout, stochastic depth" and RandAugment; the student then becomes the next teacher.
>
> **What it means:**
>
> Noisy Student starts from the same JFT collection as ViT, but ignores the labels. From it, it picks 81 million pictures that suit the ImageNet classes. A teacher model labels them itself, and a bigger student learns from those guesses while being made to work under noise. Repeat a few times, and the student passes the teacher.
>
> So the two opponents of ViT are both strong in different ways. BiT is the closer comparison: several of the same authors, the same JFT pictures and the same plan of pre-training and fine-tuning. But its training settings differ, with SGD in place of Adam, for example. [The scaling study](part-5-scaling-and-inside-vit.md) compares the designs under one recipe. Noisy Student is the record to beat on ImageNet, with a very different method.

> [!DEFINITION] Semi-supervised learning and pseudo labels
> Training with some labelled pictures and many without labels. A **pseudo label** is the guess of a trained model for such a picture. It is then used as if it were true.

> [!DEFINITION] EfficientNet
> A family of CNNs (Tan and Le, 2019) whose depth, width and picture size are scaled together by one rule. Noisy Student's largest model is EfficientNet-L2.

| | ViT | Big Transfer (BiT-L) | Noisy Student |
|---|---|---|---|
| Kind of network | Transformer | ResNet | EfficientNet |
| Pictures | JFT-300M, with labels | JFT-300M, with labels | ImageNet with labels, and JFT-300M without |
| Role in the paper | the new design | same pictures, other design | the record on ImageNet |

> [!TAKEAWAYS]
> - The paper trains on three sets: 1.3 million, 14 million and 303 million pictures. The steps are about 11 and 22 times.
> - Copies of test pictures are removed from the training sets first.
> - The tests are ImageNet, ReaL, CIFAR-10 and CIFAR-100, Pets, Flowers and the 19 tasks of VTAB.
> - In training, Batch Norm makes a picture's output depend on its neighbours in the batch. Group Norm does not.
> - BiT is the closer rival: the same pictures and the same plan, another network. Noisy Student is the record holder.

## Check yourself

<details><summary>Why must copies of test pictures be removed from the training set?</summary>

A model could have seen the exact picture with its label. Then the test measures memory, not understanding. With 303 million pictures from the web, such copies are likely.

</details>

<details><summary>Which normalisation inside ViT behaves like Group Norm in this respect?</summary>

LayerNorm. It takes the mean and the spread inside one token, so no other picture plays a part.

</details>

**Try it yourself.** Apply Weight Standardization to a filter with the weights 0, 2, 0 and 2.

<details><summary>Answer</summary>

The mean is 1. The squared distances are all 1, so the spread is 1. The result is −1, 1, −1 and 1.

</details>

Next: [how do you train on 303 million pictures](vit-pre-training-recipe.md)? Adam, warm-up and weight decay, step by step.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Big Transfer](https://arxiv.org/abs/1912.11370) · [Noisy Student](https://arxiv.org/abs/1911.04252) · [Group Norm](https://arxiv.org/abs/1803.08494) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py)

<!--PAGE
slug: vit-pre-training-recipe
title: "The Pre-training Recipe: Adam, Warm-up, Weight Decay"
description: "How ViT is trained on up to 303 million pictures: Adam by hand, the learning rate over half a million steps, Table 3, and a check that the ResNet rivals were not put at a disadvantage."
covers: "§4.1 (Training), Table 3, Appendix B.1, Appendix D.1, Table 7"
-->

A model with 86 million random numbers sees its first pictures. Its first corrections are wild guesses. If it followed them with full force, it could be thrown off course before it has learned anything. How do you lead it safely through half a million steps?

This page reads the training recipe of the Vision Transformer (ViT). You compute three steps of its optimizer by hand. At the end, one appendix checks whether the recipe was fair to the convolutional rivals.

## Pre-training: Adam, a big batch and strong weight decay {§4.1}

> [!PAPER] · §4.1, Training and Fine-tuning
> [![Training and Fine-tuning: we train all models, including ResNets, using Adam (Kingma and Ba, 2015) with beta1 = 0.9, beta2 = 0.999, a batch size of 4096 and apply a high weight decay of 0.1, which we found to be useful for transfer of all models (Appendix D.1 shows that, in contrast to common practices, Adam works slightly better than SGD for ResNets in our setting). We use a linear learning rate warmup and decay, see Appendix B.1 for details](/img/papers/vit/p3-training.png)](/img/papers/vit/p3-training.png)
>
> **What it says:** all models, "including ResNets", are trained "using Adam" with "$$\beta_1 = 0.9, \beta_2 = 0.999$$, a batch size of 4096" and "a high weight decay of 0.1", which was "useful for transfer of all models". The learning rate follows "a linear learning rate warmup and decay".
>
> **What it means:**
>
> Every model in the race gets the same optimizer, batch and warm-up, ResNets included. That is unusual: ResNets are normally trained with plain SGD. The authors checked that Adam suits their ResNets slightly better (Appendix D.1, at the end of this page), so the baseline is not handicapped.
>
> Each piece of the sentence is a dial. Adam decides how each weight moves. The batch says how many pictures each step averages over. Weight decay pulls every weight a little towards zero, and the warm-up and decay set the step size over time. The boxes below define them, and a tiny example shows Adam's arithmetic.

> [!DEFINITION] Gradient, batch and optimizer
> The **gradient** says for each weight in which direction the error grows, and how fast. It is averaged over a **batch** of pictures, here 4,096. The **optimizer** is the rule that turns gradients into changes of the weights.

> [!DEFINITION] Learning rate, warm-up and decay
> The **learning rate** scales every step. A **warm-up** starts it at 0 and raises it in a straight line over the first steps. The first gradients of a fresh model are wild. **Decay** lowers it again towards the end, so the last steps are small and careful. "Linear" decay is a straight line down; "cosine" follows half a cosine wave.

> [!DEFINITION] Weight decay
> At every step, shrink each weight a little towards zero. A model must then "pay" to keep a weight large, so it keeps only the weights that really help. It is a form of regularization: a brake against memorising. The paper calls its value of 0.1 "high".

### Adam, by hand

Think of a hiker in fog. They keep a running sense of which way is downhill. They also remember how steep the ground usually is, and measure each step against that.

Adam does this for each weight $$w$$ alone. It keeps two running averages, of the gradient and of its square. At step $$t$$ it sees the gradient $$g_t$$:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1)\,g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2)\,g_t^2
$$

$$
\hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}, \qquad w_t = w_{t-1} - \eta\,\frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon}
$$

| Sign | Meaning |
|---|---|
| $$m_t$$ | running average of the gradients: the direction. $$\beta_1 = 0.9$$ is how much it remembers |
| $$v_t$$ | running average of the squared gradients: the size. $$\beta_2 = 0.999$$ |
| $$\hat m_t, \hat v_t$$ | the same averages, corrected for their start at 0 |
| $$\eta$$ | the learning rate, which scales each step |
| $$\epsilon$$ | a tiny number, $$10^{-8}$$, so that we never divide by 0 |

**Why the correction?** Both averages start at 0, so at first they are too small. If every gradient were the same number $$g$$, then after $$t$$ steps $$m_t = (1 - \beta_1^t)\,g$$. For step 1 that is $$0.1\,g$$. Dividing by $$1 - \beta_1^t$$ gives back exactly $$g$$.

Start with $$w = 1$$ and $$m_0 = v_0 = 0$$. We use three gradients, 0.5, −0.1 and 0.3, and $$\eta = 0.001$$. To see Adam alone, there is no weight decay here:

```text
  Adam t=1: g= 0.50  m=0.0500  v=0.000250  m_hat=0.5000  v_hat=0.2500  step = lr*m_hat/sqrt(v_hat) = 0.001000  w=0.999000
  Adam t=2: g=-0.10  m=0.0350  v=0.000260  m_hat=0.1842  v_hat=0.1299  step = lr*m_hat/sqrt(v_hat) = 0.000511  w=0.998489
  Adam t=3: g= 0.30  m=0.0615  v=0.000349  m_hat=0.2269  v_hat=0.1166  step = lr*m_hat/sqrt(v_hat) = 0.000665  w=0.997824
  torch.optim.Adam after the same three gradients: w=0.997824  (ours 0.997824)
```

Check step 1 with a pencil. $$m_1 = 0.1 \times 0.5 = 0.05$$ and $$v_1 = 0.001 \times 0.25 = 0.00025$$. The corrections divide by 0.1 and by 0.001, so $$\hat m_1 = 0.5$$ and $$\hat v_1 = 0.25$$. The step is $$0.001 \times 0.5/\sqrt{0.25} = 0.001$$.

The first step of Adam has the length $$\eta$$, whatever the size of the gradient. (The tiny $$\epsilon$$ changes this a little, and a gradient of 0 gives no step.) That is why a warm-up matters. Without it, every weight would jump by the full learning rate at once, on the word of a single batch.

## Table 3: less data, more passes

> [!PAPER] · Table 3
> [![Table 3, hyperparameters for training: ViT-B/16 and B/32 on JFT-300M 7 epochs, base LR 8 times 10 to the minus 4, linear decay, weight decay 0.1, dropout 0.0; ViT-L/32 6e-4; ViT-L/16 7 or 14 epochs, 4e-4; ViT-H/14 14 epochs, 3e-4; ResNets and hybrids similar; ViT-B on ImageNet-21k 90 epochs, 1e-3, weight decay 0.03, dropout 0.1; ViT-L on ImageNet-21k 30 or 90 epochs; ViT on ImageNet 300 epochs, 3e-3, cosine decay, weight decay 0.3, dropout 0.1. Caption: all models are trained with a batch size of 4096 and learning rate warmup of 10k steps. For ImageNet we found it beneficial to additionally apply gradient clipping at global norm 1. Training resolution is 224](/img/papers/vit/p3-table3.png)](/img/papers/vit/p3-table3.png)
>
> **What it says:** on JFT-300M every model trains for 7 or 14 epochs with linear decay, weight decay 0.1 and no dropout; the base learning rate falls as models grow ($$8 \cdot 10^{-4}$$ for ViT-B, $$3 \cdot 10^{-4}$$ for ViT-H). On ImageNet-21k: 30 or 90 epochs, weight decay 0.03, dropout 0.1. On ImageNet: 300 epochs, cosine decay, weight decay 0.3, dropout 0.1. All use "a batch size of 4096 and learning rate warmup of 10k steps"; ImageNet adds "gradient clipping at global norm 1".
>
> **What it means:**
>
> Read the table from top to bottom and a pattern appears. The smaller the dataset, the more epochs. JFT is so big that 7 or 14 passes are enough, with no dropout. ImageNet is small for ViT, so the model sees it 300 times. It then gets dropout and three times the weight decay of JFT, to avoid memorising. The middle row breaks the pattern: on ImageNet-21k the weight decay is the smallest of all, 0.03, but with dropout.
>
> The learning rate shrinks as the model grows. The paper gives no reason. A common one: a bigger model has more weights moving at once, so the same step shakes it more. Note also the single line "Training resolution is 224": all pre-training uses small pictures, and the bigger ones come only at fine-tuning.

> [!DEFINITION] Epoch
> One full pass over the training set. Seven epochs of JFT-300M means that each of its 303 million pictures is seen about seven times.

To turn epochs into steps, multiply by the number of pictures and divide by the batch: $$7 \times 303{,}000{,}000 / 4{,}096 = 517{,}822$$ steps.

```text
  pre-training ViT-B/16 on JFT-300M      :   7 epochs x 303.00M images / batch 4096 =   517,822 steps; warm-up 10,000 =  1.9% of them; base LR 0.0008, linear decay
  pre-training ViT-H/14 on JFT-300M      :  14 epochs x 303.00M images / batch 4096 = 1,035,645 steps; warm-up 10,000 =  1.0% of them; base LR 0.0003, linear decay
  pre-training ViT-B/16 on ImageNet-21k  :  90 epochs x  14.00M images / batch 4096 =   307,617 steps; warm-up 10,000 =  3.3% of them; base LR 0.001, linear decay
  pre-training ViT on ImageNet           : 300 epochs x   1.28M images / batch 4096 =    93,750 steps; warm-up 10,000 = 10.7% of them; base LR 0.003, cosine decay
  ViT-B/16 on JFT: LR at step 5,000 = 4.0e-04 (half way up the warm-up), at 10,000 = 8.0e-04, at the middle of the decay = 4.0e-04
```

The warm-up of 10,000 steps is under 2% of a run on JFT, but almost 11% of a run on ImageNet. The learning rate rises in a straight line, and then falls:

{{FIG:p3_lr_schedules|The learning-rate schedules of Table 3 and Table 4, computed from their numbers. Left: pre-training ViT-B/16 on JFT-300M, a linear warm-up to 8·10⁻⁴ over 10,000 steps, then a straight line down over the remaining 507,822 steps (we assume it ends at 0; the paper does not say). Middle: ViT on ImageNet, the same warm-up to 3·10⁻³ and a cosine decay, 93,750 steps in all. Right: fine-tuning on ImageNet, 20,000 steps of cosine decay from a base of 0.03.}}

> [!PAPER] · Appendix B.1
> [![Appendix B.1, Training: Table 3 summarizes our training setups for our different models. We found strong regularization to be key when training models from scratch on ImageNet. Dropout, when used, is applied after every dense layer except for the qkv-projections and directly after adding positional- to patch embeddings. Hybrid models are trained with the exact setup as their ViT counterparts. Finally, all training is done on resolution 224](/img/papers/vit/p3-b1-training.png)](/img/papers/vit/p3-b1-training.png)
>
> **What it says:** "strong regularization" is "key when training models from scratch on ImageNet". Dropout is "applied after every dense layer except for the the qkv-projections and directly after adding positional- to patch embeddings". Hybrids use "the exact setup as their ViT counterparts", and "all training is done on resolution 224".
>
> **What it means:**
>
> "From scratch on ImageNet" is the case where ViT struggles. With only 1.3 million pictures and few built-in assumptions, it can memorise the training set. Dropout and weight decay make memorising harder.
>
> The exact placement of dropout is given because it matters for reproduction. Every dense layer gets it, except the one that makes queries, keys and values. The input sequence also gets it, right after the position embeddings are added. The released checkpoints set dropout to 0.0 in their configuration, which is what fine-tuning and inference use.

> [!DEFINITION] Dropout
> During training, set a random share of the numbers in a layer's output to zero (10% for a rate of 0.1). Scale the rest up to keep the average. The network cannot rely on any single number, so it learns more robust patterns. At test time dropout is off.

## Appendix D.1: Adam or SGD for the ResNets? {§D.1}

The ResNets of this paper were also trained with Adam. That is unusual. Was it unfair to them?

> [!PAPER] · Appendix D.1
> [![Appendix D.1, SGD vs. Adam for ResNets: ResNets are typically trained with SGD and our use of Adam as optimizer is quite unconventional. Here we show the experiments that motivated this choice](/img/papers/vit/p4-d1.png)](/img/papers/vit/p4-d1.png)
> [![Appendix D.1 continued: we compare the fine-tuning performance of two ResNets, 50x1 and 152x2, pre-trained on JFT with SGD and Adam. For SGD, we use the hyperparameters recommended by Kolesnikov et al. Results are presented in Table 7. Adam pre-training outperforms SGD pre-training on most datasets and on average. Note that the absolute numbers are lower than those reported by Kolesnikov et al., since we pre-train only for 7 epochs, not 30](/img/papers/vit/p4-d1-text.png)](/img/papers/vit/p4-d1-text.png)
>
> **What it says:** "ResNets are typically trained with SGD and our use of Adam as optimizer is quite unconventional." Two ResNets were pre-trained on JFT with each optimizer and then fine-tuned. "Adam pre-training outperforms SGD pre-training on most datasets and on average." The numbers are lower than BiT's own "since we pre-train only for 7 epochs, not 30".
>
> **What it means:**
>
> This appendix answers a reviewer's natural worry. If the ResNet baselines were trained with an unusual optimizer, maybe they were handicapped, and ViT's win is partly a weak opponent.
>
> The test is direct: train the same ResNet both ways and compare. Adam comes out slightly ahead, so the authors kept one optimizer, Adam, for every model. That keeps the comparison simpler. Learning rates and the number of passes still differ between the models.

> [!DEFINITION] SGD
> The simpler rule: every weight moves by the same learning rate times its gradient, smoothed over the last steps. Adam also divides by the usual size of each weight's gradient. ResNets were mostly trained with SGD, Transformers with Adam.

> [!PAPER] · Table 7
> [![Table 7: fine-tuning ResNet models pre-trained with Adam and SGD. ResNet50 Adam and SGD, ResNet152x2 Adam and SGD, on ImageNet 77.54, 78.24, 84.97, 84.37; CIFAR10 97.67, 97.46, 99.06, 99.07; CIFAR100 86.07, 85.17, 92.05, 91.06; Oxford-IIIT Pets 91.11, 91.00, 95.37, 94.79; Oxford Flowers-102 94.26, 92.06, 98.62, 99.32; Average 89.33, 88.79, 94.01, 93.72](/img/papers/vit/p4-table7.png)](/img/papers/vit/p4-table7.png)
>
> **What it says:** "Fine-tuning ResNet models pre-trained with Adam and SGD": five datasets, two ResNets, two optimizers, and an average row.
>
> **What it means:**
>
> Read across each row: the left pair is ResNet-50, the right pair ResNet152x2. Adam is ahead on the average row for both models, by about half a point and a third of a point.
>
> The rows disagree with each other, though. With SGD, ResNet-50 is better on ImageNet and ResNet152x2 is better on Flowers. "On most datasets" is the honest phrase. Adam wins 7 of the 10 comparisons, as the check below shows.

```text
== 7. Table 7 (Appendix D.1): ResNets pre-trained on JFT with Adam or SGD, then fine-tuned ==
                       R50 Adam   R50 SGD  Adam-SGD  R152x2 Adam  R152x2 SGD  Adam-SGD
  ImageNet                77.54     78.24     -0.70        84.97       84.37     +0.60
  CIFAR10                 97.67     97.46     +0.21        99.06       99.07     -0.01
  CIFAR100                86.07     85.17     +0.90        92.05       91.06     +0.99
  Oxford-IIIT Pets        91.11     91.00     +0.11        95.37       94.79     +0.58
  Oxford Flowers-102      94.26     92.06     +2.20        98.62       99.32     -0.70
  average (ours)          89.33     88.79     +0.54        94.01       93.72     +0.29
  average (table)         89.33     88.79                  94.01       93.72
  Adam is higher in 7 of 10 dataset-model pairs
```

Our averages agree with the table to the last digit. One limit: the test uses short training, 7 epochs. It shows that Adam did not hold the ResNets back in this setting. It does not show that Adam is better for ResNets in general.

> [!TAKEAWAYS]
> - All models, ResNets too, are pre-trained with Adam, batches of 4,096 pictures, a warm-up of 10,000 steps and pictures of 224 pixels.
> - Adam divides a smoothed gradient by its usual size. Its first step has the length of the learning rate, almost exactly.
> - The smaller the dataset, the more passes: 7 or 14 on JFT, 30 or 90 on ImageNet-21k, 300 on ImageNet.
> - Training on ImageNet alone also needs the most protection against memorising: weight decay 0.3 and dropout 0.1.
> - Adam was no handicap for the ResNets. It was better in 7 of 10 comparisons.

## Check yourself

<details><summary>Why does Adam correct its two averages in the first steps?</summary>

The running average starts at 0. After one step it holds only a tenth of the first gradient. The correction removes this false start. After many steps $$\beta_1^t$$ is almost 0, and the correction disappears.

</details>

<details><summary>Why are 7 passes enough on JFT-300M and not on ImageNet?</summary>

Seven passes over 303 million pictures are more than two billion views. Seven passes over ImageNet would be only 9 million. Even with 300 passes, the model gets 384 million views there.

</details>

**Try it yourself.** The first gradient of a weight is −8. With $$\eta = 0.001$$, where does Adam move the weight in step 1?

<details><summary>Answer</summary>

Up by 0.001. $$\hat m_1 = -8$$ and $$\sqrt{\hat v_1} = 8$$, so the fraction is −1. The weight becomes $$w + 0.001$$. The size 8 plays no part.

</details>

Next: the second, much shorter training. [Fine-tuning](vit-fine-tuning-recipe.md) uses another optimizer and other rules.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Adam](https://arxiv.org/abs/1412.6980) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py) · [vit_part4_tables.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part4_tables.py)

<figure><img src="/img/papers/vit/part3_setup-run.png" alt="Terminal output of vit_part3_setup.py: sequence lengths and compute for each ViT variant, parameter counts from the weight files, the ResNet-50 stage shapes, the Batch Norm and Group Norm example, the schedules of Tables 3 and 4, and Adam, SGD, clipping and Polyak averaging by hand" loading="lazy" /><figcaption>The real output of vit_part3_setup.py (first 60 lines).</figcaption></figure>

<!--PAGE
slug: vit-fine-tuning-recipe
title: "The Fine-tuning Recipe, and a Run of Our Own"
description: "SGD with momentum, averaged weights, cosine decay and clipping, each with small numbers. Then 300 steps on a laptop that take a ViT from 10.0% to 99.7% on ten easy classes."
covers: "§4.1 (Fine-tuning), Table 4, Appendix B.1.1"
-->

We gave a pre-trained Vision Transformer (ViT) a new, empty last layer for ten classes. After 5 small steps it named 983 of 1,000 test pictures correctly. Before the first step it was at 10.0%, pure chance. How can so little training do so much?

The long work was done before, in pre-training. Fine-tuning only has to point a trained model at a new question. This page reads the paper's recipe for it, works through each part with small numbers, and then runs it.

## Fine-tuning: SGD with momentum, cosine decay, clipping {§4.1}

> [!PAPER] · §4.1, Training and Fine-tuning
> [![For fine-tuning we use SGD with momentum, batch size 512, for all models, see Appendix B.1.1. For ImageNet results in Table 2, we fine-tuned at higher resolution: 512 for ViT-L/16 and 518 for ViT-H/14, and also used Polyak and Juditsky (1992) averaging with a factor of 0.9999](/img/papers/vit/p3-finetune-recipe.png)](/img/papers/vit/p3-finetune-recipe.png)
>
> **What it says:** "For fine-tuning we use SGD with momentum, batch size 512, for all models". For the ImageNet results of Table 2, the models are fine-tuned at "512 for ViT-L/16 and 518 for ViT-H/14", with "Polyak & Juditsky (1992) averaging with a factor of 0.9999".
>
> **What it means:**
>
> Pre-training and fine-tuning use different optimizers. Adam is good at finding its way from a random start. Fine-tuning starts from a good place and only needs small, steady steps, and plain SGD with momentum does that with less memory.
>
> The two odd resolutions follow from the patch sizes. 512 is $$32 \times 16$$, so ViT-L/16 gets a 32 × 32 grid of 1,024 patches. 518 is $$37 \times 14$$, so ViT-H/14 gets 37 × 37 = 1,369 patches. Both are chosen to divide evenly by the patch. Polyak averaging, defined below, is the last polish for the headline numbers.

> [!DEFINITION] SGD with momentum
> Stochastic gradient descent: step against the gradient of the current batch. **Momentum** keeps a running "velocity" that adds up past gradients, like a ball rolling downhill. It smooths out the noise of single batches and speeds up travel along steady slopes.

> [!DEFINITION] Polyak averaging
> Keeping a running average of the weights during training and using the average, not the last weights, at the end. The last weights jitter from step to step; their average sits in the middle of the jitter. A factor of 0.9999 means each step moves the average by 0.0001 of the way to the current weights.

### Momentum and averaging, by hand

For one weight $$w$$ with the gradient $$g_t$$ at step $$t$$:

$$
u_t = \mu\,u_{t-1} + g_t, \qquad w_t = w_{t-1} - \eta\,u_t, \qquad \bar w_t = \beta\,\bar w_{t-1} + (1 - \beta)\,w_t
$$

| Sign | Meaning |
|---|---|
| $$u_t$$ | the velocity: past gradients added up, with 10% forgotten at each step |
| $$\mu$$ | the momentum, 0.9: how much of the old velocity stays |
| $$\eta$$ | the learning rate |
| $$\bar w_t$$ | the running average of the weight (Polyak averaging) |
| $$\beta$$ | how slowly the average moves. The paper uses 0.9999 |

With a steady gradient $$g$$, the velocity grows towards $$g\,(1 + 0.9 + 0.81 + \dots) = g/(1 - 0.9) = 10g$$. So with a steady gradient, the steps become up to ten times longer than without momentum. Gradients that change their sign mostly cancel.

Here are the gradients 0.5, −0.1 and 0.3 with $$\eta = 0.01$$, and an average of five weights with $$\beta = 0.9$$:

```text
  SGD momentum 0.9, lr 0.01, t=1: g= 0.50  velocity = 0.9*velocity + g = 0.5000  w = w - lr*velocity = 0.99500
  SGD momentum 0.9, lr 0.01, t=2: g=-0.10  velocity = 0.9*velocity + g = 0.3500  w = w - lr*velocity = 0.99150
  SGD momentum 0.9, lr 0.01, t=3: g= 0.30  velocity = 0.9*velocity + g = 0.6150  w = w - lr*velocity = 0.98535
  torch.optim.SGD(momentum=0.9) after the same gradients: w=0.98535  (ours 0.98535)
  Polyak (exponential) averaging, factor 0.9: weights [1.0, 1.2, 0.9, 1.1, 1.05] -> averages [1.0, 1.02, 1.008, 1.0172, 1.0205]
  a factor of 0.9999 averages over roughly the last 1/(1 - 0.9999) = 10,000 steps
```

At step 2 the gradient is −0.1, which asks the weight to go up. But the velocity is still $$0.9 \times 0.5 - 0.1 = 0.35$$, so the weight goes on down. One weak push does not turn the direction. A strong one can: a gradient of −0.6 would give $$0.45 - 0.6 = -0.15$$. The average in the lower lines is calm too: the weights jump between 0.9 and 1.2, and it moves only from 1.0 to 1.0205.

### Table 4: short runs

> [!PAPER] · Table 4
> [![Table 4, hyperparameters for fine-tuning: ImageNet 20 000 steps, base LR in 0.003, 0.01, 0.03, 0.06; CIFAR100 and CIFAR10 10 000 steps, base LR in 0.001, 0.003, 0.01, 0.03; Oxford-IIIT Pets and Oxford Flowers-102 500 steps, same range; VTAB (19 tasks) 2 500 steps, 0.01. Caption: all models are fine-tuned with cosine learning rate decay, a batch size of 512, no weight decay, and grad clipping at global norm 1. If not mentioned otherwise, fine-tuning resolution is 384](/img/papers/vit/p3-table4.png)](/img/papers/vit/p3-table4.png)
>
> **What it says:** ImageNet is fine-tuned for 20,000 steps, CIFAR for 10,000, Pets and Flowers for 500, each VTAB task for 2,500 at a learning rate of 0.01. All runs use "cosine learning rate decay, a batch size of 512, no weight decay, and grad clipping at global norm 1". The usual "fine-tuning resolution is 384".
>
> **What it means:**
>
> Fine-tuning is short. Pre-training ViT-B/16 on JFT took about 518,000 steps of 4,096 pictures; fine-tuning on Pets takes 500 steps of 512. The body already knows how to see. Fine-tuning only points it at a new question.
>
> "No weight decay" is a deliberate change from pre-training. Weight decay pulls weights towards zero, and in fine-tuning that means pulling them away from the pre-trained values that make the model good. Clipping, the last item, guards against single bad steps.

> [!DEFINITION] Gradient clipping at global norm 1
> Before each step, measure the length of the whole gradient, all weights together, as one long vector. If it is longer than 1, shrink every number by the same factor so the length becomes 1. The direction stays; only an unusually large step is cut down.

**Cosine decay.** With the start value $$\eta_0$$ and $$T$$ steps in all, step $$t$$ gets:

$$
\eta_t = \eta_0 \cdot \tfrac{1}{2}\left(1 + \cos\frac{\pi t}{T}\right)
$$

The cosine runs from 1 to −1 while $$t$$ runs from 0 to $$T$$. Adding 1 and halving turns this into a smooth slope from 1 to 0. For ImageNet with $$\eta_0 = 0.03$$ and $$T = 20{,}000$$, step 10,000 gets 0.015 and step 15,000 gets 0.0044.

**Clipping.** The length of the whole gradient is $$\lVert g \rVert = \sqrt{\sum_i g_i^2}$$. The gradient is divided by $$\max(1,\ \lVert g \rVert)$$. So a short gradient stays as it is, and a long one is cut to length 1:

```text
  clipping at global norm 1: gradients of two tensors [3, 0] and [4]; global norm sqrt(9 + 0 + 16) = 5.0 > 1, so every gradient is multiplied by 1/5: [0.6, 0.0] and [0.8]; direction kept, length 1
  torch.nn.utils.clip_grad_norm_: [0.6, 0.0] and [0.8]
```

The length is $$\sqrt{9 + 16} = 5$$, so every number is divided by 5. The direction stays the same.

Here is Table 4 in passes over the data:

```text
  fine-tuning ImageNet           : 20,000 steps x batch 512 =  10.24M pictures seen =     8.0 passes over 1,280,000 training pictures
  fine-tuning CIFAR-100          : 10,000 steps x batch 512 =   5.12M pictures seen =   102.4 passes over 50,000 training pictures
  fine-tuning CIFAR-10           : 10,000 steps x batch 512 =   5.12M pictures seen =   102.4 passes over 50,000 training pictures
  fine-tuning Oxford-IIIT Pets   :    500 steps x batch 512 =   0.26M pictures seen =    69.6 passes over 3,680 training pictures
  fine-tuning Oxford Flowers-102 :    500 steps x batch 512 =   0.26M pictures seen =   125.5 passes over 2,040 training pictures
  fine-tuning VTAB task          :  2,500 steps x batch 512 =   1.28M pictures seen =  1280.0 passes over 1,000 training pictures
  ImageNet fine-tuning at base LR 0.03, cosine: step 0 -> 0.03, step 10,000 -> 0.015, step 15,000 -> 0.0044, step 20,000 -> 0
```

Pets is seen about 70 times, and a VTAB task with 1,000 pictures 1,280 times. For Flowers we count the training and the validation pictures together. With the 1,020 training pictures alone it would be 251 passes. Small tasks get many passes but few steps.

### How the settings were chosen

> [!PAPER] · Appendix B.1.1
> [![Appendix B.1.1, Fine-tuning: we fine-tune all ViT models using SGD with a momentum of 0.9. We run a small grid search over learning rates, see learning rate ranges in Table 4. To do so, we use small sub-splits from the training set (10% for Pets and Flowers, 2% for CIFAR, 1% ImageNet) as development set and train on the remaining data. For final results we train on the entire training set and evaluate on the respective test data. For fine-tuning ResNets and hybrid models we use the exact same setup, with the only exception of ImageNet where we add another value 0.06 to the learning rate sweep](/img/papers/vit/p3-b11-sweep.png)](/img/papers/vit/p3-b11-sweep.png)
>
> **What it says:** "SGD with a momentum of 0.9", and "a small grid search over learning rates". To choose, they hold out "10% for Pets and Flowers, 2% for CIFAR, 1% ImageNet" of the training set as a development set. "For final results we train on the entire training set". ResNets and hybrids get the same setup, plus a learning rate of 0.06 on ImageNet.
>
> **What it means:**
>
> A few learning rates are tried for each task, and the winner is chosen on held-out training pictures, never on the test set. Picking on the test set would be like a student who sees the exam before choosing how to study.
>
> After the choice, the held-out pictures go back in, and the final model trains on everything. The table lists 0.06 for ImageNet, and this text explains it: only ResNets and hybrids get that extra try.

> [!DEFINITION] Development set and grid search
> A **development set** (or validation set) is a slice of the training data kept aside to choose settings. A **grid search** tries every value in a short list, here four learning rates, and keeps the one that does best on the development set.

> [!PAPER] · Appendix B.1.1
> [![Appendix B.1.1 continued: for ResNets we also run the setup of Kolesnikov et al. (2020) and select the best results across this run and our sweep. Finally, if not mentioned otherwise, all fine-tuning experiments run at 384 resolution (running fine-tuning at different resolution than training is common practice (Kolesnikov et al., 2020))](/img/papers/vit/p3-b11-res.png)](/img/papers/vit/p3-b11-res.png)
>
> **What it says:** ResNets get BiT's own fine-tuning setup as well, and "the best results across this run and our sweep" count. "All fine-tuning experiments run at 384 resolution", which "is common practice".
>
> **What it means:**
>
> The baseline gets two chances: the paper's recipe and its own original recipe, whichever is better. This is how a careful paper protects itself from the charge "you tuned your model and not the opponent".
>
> The 384 rule ties back to Section 3.2. Unless the paper says otherwise, every ViT fine-tuning number comes from a model whose position table was stretched first. For a /16 model, that is 14 × 14 to 24 × 24.

> [!PAPER] · Appendix B.1.1
> [![Appendix B.1.1, VTAB: for VTAB we follow the protocol in Kolesnikov et al. (2020), and use the same hyperparameter setting for all tasks. We use a learning rate of 0.01 and train for 2500 steps. We chose this setting by running a small sweep over two learning rates and two schedules, and selecting the setting with the highest VTAB score on the 200-example validation sets. We follow the pre-processing used in Kolesnikov et al. (2020), except that we do not use task-specific input resolutions. Instead we find that Vision Transformer benefits most from a high resolution (384 by 384) for all tasks](/img/papers/vit/p3-b11-vtab.png)](/img/papers/vit/p3-b11-vtab.png)
>
> **What it says:** VTAB uses "the same hyperparameter setting for all tasks": "a learning rate of 0.01 and train for 2500 steps", chosen on "200-example validation sets". Unlike BiT, no task-specific picture sizes: ViT "benefits most from a high resolution (384 × 384) for all tasks".
>
> **What it means:**
>
> On VTAB, tuning each of 19 tasks separately would be both costly and unfair, since each task has only 1,000 pictures. So one setting serves all 19, chosen once on small validation slices of 200 pictures.
>
> The last sentence is a finding, not only a setting. BiT picks the picture size task by task. ViT does best at 384 on every task, so it needs no such rule.

### Our fine-tuning run

The paper's runs are too large for one computer: 20,000 steps of 512 pictures at 384 pixels. We keep the parts of the recipe and make everything smaller. We start from ViT-B/16 with its ImageNet-21k weights and [a new head of zeros](part-3-fine-tuning-and-setup.md).

The task is **Imagenette**, ten easy ImageNet classes such as tench (a fish), church, golf ball and parachute. It has 9,469 training and 3,925 validation pictures, stored at 160 pixels.

[`vit_part3_finetune.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_finetune.py) runs 300 steps of 32 pictures at 224 pixels. That is 9,600 pictures, about one pass. Four choices are ours. The batch has 32 pictures, the warm-up 30 steps, and the learning rate is 0.003 without a search. The weights are averaged with a factor of 0.99, because the run is so short.

```python
opt = torch.optim.SGD(model.parameters(), lr=LR, momentum=0.9, weight_decay=0.0)
for step in range(1, STEPS + 1):
    for g in opt.param_groups:
        g['lr'] = lr_at(step - 1)                               # warm-up, then cosine to 0
    loss = F.cross_entropy(model(pixel_values=x).logits, y)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)    # global norm 1
    opt.step()
    for pe, pm in zip(ema.parameters(), model.parameters()):   # Polyak average, factor 0.99
        pe.mul_(0.99).add_(pm.detach(), alpha=0.01)
```

```text
== 2. fine-tuning: 300 steps, batch 32, SGD momentum 0.9, no weight decay, base LR 0.003, linear warm-up 30 steps, cosine decay to 0, clip at global norm 1.0, weight average factor 0.99, random horizontal flips ==
  step   0: validation accuracy (1,000 pictures, 100 per class) 10.0%  (zero head: every class ties, the first wins)
  step   5: lr 0.00040  loss 2.3014  gradient norm before clipping   1.151  validation  98.3%   [39 s]
  step  10: lr 0.00090  loss 2.2914  gradient norm before clipping   1.197  validation  99.0%   [76 s]
  step  25: lr 0.00240  loss 2.1605  gradient norm before clipping   1.123  validation  99.0%   [137 s]
  step  50: lr 0.00296  loss 1.6761  gradient norm before clipping   1.280  validation  99.1%   [220 s]
  step 100: lr 0.00254  loss 0.9975  gradient norm before clipping   1.655  validation  99.4%   [359 s]
  step 150: lr 0.00178  loss 0.6214  gradient norm before clipping   1.523  validation  99.6%   [494 s]
  step 200: lr 0.00092  loss 0.4379  gradient norm before clipping   1.217  validation  99.7%   [599 s]
  step 250: lr 0.00026  loss 0.4833  gradient norm before clipping   1.825  validation  99.7%   [718 s]
  step 300: lr 0.00000  loss 0.3019  gradient norm before clipping   1.104  validation  99.7%   [850 s]
  clipping was active in 292 of 300 steps; median gradient norm: first 50 steps 1.197, last 50 steps 1.393
  mean training loss: steps 1 to 10 2.299, steps 291 to 300 0.350; pictures seen 9,600 = 1.01 passes over the training set
```

Read the loss and the accuracy side by side. After 5 steps the accuracy jumps from 10.0% to 98.3%. The loss has hardly moved from $$\ln 10 = 2.3026$$: it is 2.3014.

How can both be true? Accuracy asks only which class has the highest score. The loss asks how sure the model is of the right class.

Suppose the right class gets 0.101 and each of the other nine about 0.0999. The answer is right, but the loss is $$-\ln 0.101 = 2.293$$, still close to the start. With 0.9 for the right class, the answer is the same and the loss is only 0.105.

(The two numbers in our log also come from different pictures: the loss from the training batch, the accuracy from test pictures.)

{{FIG:p3_finetune_curve|Our fine-tuning run of ViT-B/16 (ImageNet-21k weights) on Imagenette, 300 steps of 32 pictures. Left: the training loss of every step, from ln 10 down to about 0.3, with the learning rate dashed (30 warm-up steps, then cosine to 0). Right: accuracy on 1,000 validation pictures, 10.0% at step 0, 98.3% at step 5 and 99.7% at the end.}}

Two more numbers. Clipping was active in 292 of the 300 steps. With only 32 pictures the gradient is noisy and long, so it was nearly always cut to length 1. The real step still varies with the momentum and the learning rate.

On all 3,925 test pictures, the averaged weights ended at 99.52%, against 99.57% for the last ones. That is a difference of two pictures, so this run cannot tell whether averaging helps. (The log counts 1,000 pictures until the last step.)

**What this run cannot show.** The ten classes are easy, and ImageNet-21k has labels for them, so the body knew such things already. We made one run with one learning rate. It shows how the recipe works, not how good it is.

> [!TAKEAWAYS]
> - Fine-tuning uses SGD with momentum 0.9, batches of 512, cosine decay, no weight decay, and clipping at length 1.
> - Momentum adds up past gradients, so one weak push the other way does not turn the direction.
> - The runs are short: 500 to 20,000 steps, against about 518,000 for pre-training ViT-B/16 on JFT.
> - Learning rates are chosen on training pictures that were set aside, never on the test.
> - In our run, 5 steps brought the accuracy from 10.0% to 98.3%. The body already knew how to see.

## Check yourself

<details><summary>Why no weight decay in fine-tuning?</summary>

Weight decay pulls every weight towards zero. In fine-tuning the weights start at good values from pre-training, and a pull to zero would move them away from there.

</details>

<details><summary>The accuracy is 98.3% and the loss is almost at its start value. Is something broken?</summary>

No. The right class already has the highest score, so the answer is right. But all scores are close together, so the model gives the right class only a little more than 10%. The loss sees that, the accuracy does not.

</details>

**Try it yourself.** Two tensors have the gradients $$[6]$$ and $$[0, 8]$$. What does clipping at length 1 make of them?

<details><summary>Answer</summary>

The length is $$\sqrt{36 + 64} = 10$$. Divide by 10: $$[0.6]$$ and $$[0, 0.8]$$.

</details>

Next: fine-tuning still costs thousands of steps. There is [a test that needs none](vit-few-shot-test.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the model from ImageNet-21k](https://huggingface.co/google/vit-base-patch16-224-in21k) · [Imagenette](https://github.com/fastai/imagenette) · [vit_part3_setup.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_setup.py) · [vit_part3_finetune.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_finetune.py)

<figure><img src="/img/papers/vit/part3_finetune-run.png" alt="Terminal output of vit_part3_finetune.py: the zero head at step 0 with the loss ln 10 and no gradient in the body, the random head for comparison, and the 300-step fine-tuning run with loss, learning rate, gradient norm and validation accuracy" loading="lazy" /><figcaption>The real output of vit_part3_finetune.py.</figcaption></figure>

<!--PAGE
slug: vit-few-shot-test
title: "The Few-shot Test: One Formula, No Training"
description: "How good is a frozen model with a handful of labelled pictures? The paper answers with a closed form. We derive it, solve it with a pencil, and then run it on a real ViT."
covers: "§4.1 (Metrics)"
-->

You have a trained model and ten labelled pictures, one for each of ten classes. Can you build a classifier from that, without a single training step? With a frozen Vision Transformer (ViT) we got 98.0% right on 3,925 other pictures.

The paper uses this trick as a quick test of its models. It rests on one formula from least squares. We derive the formula, solve it by hand, and then run it.

## Metrics: fine-tuning accuracy and few-shot accuracy {§4.1}

> [!PAPER] · §4.1, Metrics
> [![Metrics: we report results on downstream datasets either through few-shot or fine-tuning accuracy. Fine-tuning accuracies capture the performance of each model after fine-tuning it on the respective dataset. Few-shot accuracies are obtained by solving a regularized least-squares regression problem that maps the (frozen) representation of a subset of training images to minus one, one to the K target vectors. This formulation allows us to recover the exact solution in closed form. Though we mainly focus on fine-tuning performance, we sometimes use linear few-shot accuracies for fast on-the-fly evaluation where fine-tuning would be too costly](/img/papers/vit/p3-metrics.png)](/img/papers/vit/p3-metrics.png)
>
> **What it says:** results are "few-shot or fine-tuning accuracy". Few-shot accuracy comes from "a regularized least-squares regression problem that maps the (frozen) representation of a subset of training images to $$\{-1, 1\}^K$$ target vectors", which has an "exact solution in closed form". It is used "for fast on-the-fly evaluation where fine-tuning would be too costly".
>
> **What it means:**
>
> Fine-tuning accuracy is the real exam: adapt the whole model, then test it. It costs a full training run per model and per task. Few-shot accuracy is the quick quiz. Freeze the model, take a handful of labelled pictures per class, and fit one linear layer on their vectors.
>
> The clever part is how the layer is fitted. There are no gradient steps. The paper asks for scores of +1 for the right class and −1 for the others, and solves for the best layer in one formula. No learning rate, no epochs, just one solve of a linear system. That is why the paper can use it "on the fly", for the many models of Figure 4 and the appendix.

> [!DEFINITION] Few-shot and frozen
> **Few-shot** means learning from very few labelled examples. "5-shot" is five pictures for each class. A **frozen** model is only run, never changed. It gives one vector for each picture, its **representation**.

> [!DEFINITION] Least squares and regularization (ridge regression)
> Least squares picks the weights that make the squared errors between predictions and targets as small as possible. Adding $$\lambda$$ times the squared size of the weights keeps the weights small ("regularized", also called ridge regression). That matters when there are fewer examples than features.

## The closed form

Put the vectors of the training pictures into a table $$X$$, and the wished scores into a table $$Y$$. We look for a matrix $$W$$ so that $$XW$$ comes close to $$Y$$:

$$
W^{*} = \arg\min_{W}\ \lVert XW - Y \rVert^2 + \lambda \lVert W \rVert^2 = (X^\top X + \lambda I)^{-1} X^\top Y
$$

| Sign | Meaning |
|---|---|
| $$X$$ | one row for each training picture: its $$d$$ numbers, and a 1 at the end for a bias |
| $$Y$$ | one row for each picture: +1 in the column of its class, −1 in all others |
| $$W$$ | the linear layer that we look for, one column for each class |
| $$\lVert \cdot \rVert^2$$ | the sum of the squares of all entries |
| $$\lambda$$ | the fine for large weights, a number that we choose |
| $$I$$ | the identity matrix: 1 on the diagonal, 0 elsewhere |

The first term is the total miss. The second keeps the weights small, which matters when there are fewer pictures than numbers in a vector.

**Where the right side comes from.** At the lowest point of a curve its slope is zero.

1. The slope of $$\lVert XW - Y \rVert^2$$ with respect to $$W$$ is $$2X^\top(XW - Y)$$. The slope of $$\lambda \lVert W \rVert^2$$ is $$2\lambda W$$.
2. Set the sum to zero and divide by 2: $$X^\top X W - X^\top Y + \lambda W = 0$$.
3. Collect the terms with $$W$$: $$(X^\top X + \lambda I)\,W = X^\top Y$$.
4. Multiply by the inverse of the bracket. That is the formula.

For $$\lambda > 0$$ the inverse always exists, so there is exactly one answer. In one dimension you can see it all. Take $$x = 2$$, the target $$y = 1$$ and $$\lambda = 1$$. Then $$w = (2 \cdot 1)/(2^2 + 1) = 0.4$$. Without the fine it would be 0.5.

A new picture $$x$$ gets the scores $$xW$$, and the largest score names the class.

## Four pictures, by hand

Two pictures of class A, two of class B, two numbers for each picture. We take $$\lambda = 1$$ and leave out the bias ([`vit_part3_fewshot.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_fewshot.py)):

```text
== 1. the closed form by hand: 4 pictures, 2 features, K = 2 classes, lambda = 1 ==
  X (rows = pictures A1, A2, B1, B2) = [[2.0, 1.0], [1.0, 0.0], [0.0, 2.0], [1.0, 3.0]]
  Y (targets in {-1, 1}: class A = [1, -1], class B = [-1, 1]) = [[1.0, -1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, 1.0]]
  X^T X = [[6.0, 5.0], [5.0, 14.0]]   + lambda I = [[7.0, 5.0], [5.0, 15.0]]   det = 80
  (X^T X + I)^-1 = [[0.1875, -0.0625], [-0.0625, 0.0875]]
  X^T Y = [[2.0, -2.0], [-4.0, 4.0]]
  W = (X^T X + I)^-1 X^T Y = [[0.625, -0.625], [-0.475, 0.475]]
  new picture x = [1.5, 0.5]: scores x W = [0.7, -0.7] -> class A
  training scores X W = [[0.775, -0.775], [0.625, -0.625], [-0.95, 0.95], [-0.8, 0.8]] (all on the right side of 0)
```

Check it with a pencil. The top-left entry of $$X^\top X$$ is $$2^2 + 1^2 + 0^2 + 1^2 = 6$$, and the off-diagonal entry is $$2 \cdot 1 + 1 \cdot 0 + 0 \cdot 2 + 1 \cdot 3 = 5$$. Adding $$\lambda = 1$$ on the diagonal gives $$\begin{bmatrix} 7 & 5 \\ 5 & 15 \end{bmatrix}$$, with determinant $$7 \cdot 15 - 5 \cdot 5 = 80$$, so its inverse is $$\tfrac{1}{80}\begin{bmatrix} 15 & -5 \\ -5 & 7 \end{bmatrix}$$. The first column of $$X^\top Y$$ is $$(2 + 1 - 0 - 1,\ 1 + 0 - 2 - 3) = (2, -4)$$. So the first column of $$W$$ is

$$
\tfrac{1}{80}\,(15 \cdot 2 - 5 \cdot (-4),\ -5 \cdot 2 + 7 \cdot (-4)) = \tfrac{1}{80}\,(50, -38) = (0.625, -0.475)
$$

The new picture $$(1.5, 0.5)$$ gets $$1.5 \times 0.625 + 0.5 \times (-0.475) = 0.7$$ for class A and −0.7 for class B. So it is class A. With two classes, the second column is the first with its sign turned. With more classes, each column is its own line of "this class against all others".

{{FIG:p3_ridge_tiny|The tiny example as a picture. Two class-A pictures (blue) and two class-B pictures (green) in a plane of two features. The orange line is where the two class scores of W are equal; the new picture (1.5, 0.5) falls on the class-A side with scores 0.7 and −0.7.}}

## On a real ViT

We freeze ViT-B/16 with its ImageNet-21k weights. Our pictures are Imagenette, ten easy ImageNet classes. ImageNet is part of ImageNet-21k, so the model has probably seen most of these pictures before. Our scores are therefore too kind. For each test we draw 1, 5 or 10 pictures per class, five times, and solve the formula:

```python
X = np.hstack([features[idx], np.ones((len(idx), 1))])     # n x 769: 768 features and a bias
Y = -np.ones((len(idx), 10)); Y[np.arange(len(idx)), labels[idx]] = 1
W = np.linalg.solve(X.T @ X + lam * np.eye(769), X.T @ Y)  # the closed form
pred = (np.hstack([val_features, ones]) @ W).argmax(1)
```

```text
== 2. frozen ViT-B/16 (ImageNet-21k weights), device mps: features of 500 training pictures (a pool of 50 per class) and 3925 validation pictures ==
  representation "pre-logits": the tanh layer on the [class] token, 768 numbers;  "class token": the final LayerNorm output (Eq. 4)
  accuracy on the 3,925 validation pictures, mean +- std over 5 random draws of the training pictures
  pre-logits  lambda   0.01:  1-shot  98.0 +-  0.6%   5-shot  99.0 +-  0.2%   10-shot  99.0 +-  0.1%
  pre-logits  lambda      1:  1-shot  98.0 +-  0.6%   5-shot  99.1 +-  0.1%   10-shot  99.0 +-  0.1%
  pre-logits  lambda    100:  1-shot  98.2 +-  0.5%   5-shot  99.1 +-  0.2%   10-shot  99.2 +-  0.1%
  class token lambda   0.01:  1-shot  98.1 +-  0.5%   5-shot  99.0 +-  0.1%   10-shot  99.0 +-  0.0%
  class token lambda      1:  1-shot  98.1 +-  0.5%   5-shot  99.1 +-  0.1%   10-shot  99.0 +-  0.1%
  class token lambda    100:  1-shot  98.3 +-  0.3%   5-shot  99.2 +-  0.1%   10-shot  99.2 +-  0.1%
  chance is 10%; 1-shot means 10 training pictures in total, one per class
  5-shot, draw 0, pre-logits, lambda 1: X is (50, 769) (50 pictures x 768 features + bias), Y is (50, 10), W is (769, 10); one solve of a 769x769 system
  per-class accuracy (5-shot, draw 0): tench 100%, springer 100%, cassette player 99%, chain saw 96%, church 99%, French horn 99%, garbage truck 99%, gas pump 99%, golf ball 99%, parachute 99%
  scores of the first validation picture (a tench): +0.92 -0.96 -1.01 -1.04 -1.02 -0.97 -0.97 -0.94 -0.95 -1.02  -> class tench
```

One picture for each class already gives 98.0% on the 3,925 other pictures. Five give 99.1%. The value of $$\lambda$$ hardly matters here. The scores of one tench picture show the targets at work: +0.92 for tench, and about −1 for every other class.

{{FIG:p3_fewshot_scores|The ten scores that the 5-shot layer gives one new tench picture. It was fitted to targets of +1 for the right class and −1 for the others, and on this picture, which was not used for the fit, it gives +0.92 for tench and between −0.94 and −1.04 for the other nine classes.}}

Do not read this as "ViT learns anything from one picture". Imagenette is easy, and ImageNet-21k has labels for such things. So the vectors already separated the ten classes. That is exactly what the test measures: how much of the work is done *before* the new task.

| | Fine-tuning | Few-shot |
|---|---|---|
| What changes | the whole model | only one linear layer |
| How | thousands of steps | one system of equations |
| The question | how good can the model become? | how good are its vectors already? |
| In the paper | the main tables | where many models must be tested, as in Figure 4 |

[Two Experiments of Our Own](vit-two-experiments.md) runs the same test on seven models and two harder tasks.

> [!TAKEAWAYS]
> - The few-shot test freezes the model and fits one linear layer to targets of +1 and −1.
> - The layer has an exact formula, $$W = (X^\top X + \lambda I)^{-1} X^\top Y$$. It comes from setting a slope to zero.
> - $$\lambda$$ keeps the weights small, and makes sure that the inverse exists.
> - On frozen ViT-B/16 vectors, one picture for each class gave 98.0% on ten easy classes.
> - The test shows how good the vectors are. Fine-tuning shows how good the model can become.

## Check yourself

<details><summary>Why does the paper not use fine-tuning everywhere?</summary>

It costs thousands of training steps for each model and each task. The few-shot test needs one run of the frozen model over a few pictures, and one system of equations.

</details>

<details><summary>What would happen with λ = 0 and only 10 pictures of 768 numbers?</summary>

There are more unknowns than pictures, so $$X^\top X$$ has no inverse. Endlessly many layers would fit the ten pictures perfectly. The fine picks the one with the smallest weights that still fits well.

</details>

**Try it yourself.** In the example by hand, which class does the new picture $$(1, 2)$$ get?

<details><summary>Answer</summary>

Class A scores $$1 \times 0.625 + 2 \times (-0.475) = -0.325$$, and class B scores 0.325. So it is class B.

{{FIG:p4_ridge|The tiny example as a picture. The pictures of class A (squares, "class 0" in the drawing) and class B (circles, "class 1") sit on either side of the line where both scores are equal. The new picture (1, 2) lands on the side of class B.}}

</details>

Next: the race. [ViT against the best convolutional networks of 2020](part-4-results.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the model from ImageNet-21k](https://huggingface.co/google/vit-base-patch16-224-in21k) · [vit_part3_fewshot.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part3_fewshot.py)

<figure><img src="/img/papers/vit/part3_fewshot-run.png" alt="Terminal output of vit_part3_fewshot.py: the closed-form example by hand, and the 1, 5 and 10-shot accuracies of frozen ViT-B/16 for three values of lambda and two representations" loading="lazy" /><figcaption>The real output of vit_part3_fewshot.py.</figcaption></figure>

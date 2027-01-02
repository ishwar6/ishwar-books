---
title: "After ViT: Less Data, More Tasks, Bigger Models"
description: "The conclusion of the paper names three challenges, and its huge dataset is a fourth. We follow DeiT, Swin and ViT-22B through these doors and work one key equation of each by hand."
part: 6
covers: "§5, and DeiT, AugReg, Swin and ViT-22B"
date: 2027-01-02
tags: [vit, vision-transformer, deit, swin, scaling]
---

A cook publishes a recipe with two honest notes at the bottom. "I only tried it for dinner. And you need a very large garden." Soon other cooks write back. One makes it with a small garden. One serves it for breakfast. One cooks it for a whole city.

The ViT paper ends in the same way. It says what worked, and then it names what is missing. This page reads that ending, and then the letters that came back. Part 6 has two more pages: [learning without labels](vit-learning-without-labels.md), and [the limits, with the whole paper on one page](vit-limits-and-the-paper-on-one-page.md).

## What the paper claims at the end {§5}

> [!PAPER] · §5 · page 9
> [![The conclusion, first half: no image-specific inductive biases](/img/papers/vit/p6-conclusion-1.png)](/img/papers/vit/p6-conclusion-1.png)
> [![The conclusion, second half: simple, scalable, cheap to pre-train](/img/papers/vit/p6-conclusion-2.png)](/img/papers/vit/p6-conclusion-2.png)
>
> **What it says:** "we do not introduce image-specific inductive biases into the architecture apart from the initial patch extraction step". This "simple, yet scalable, strategy works surprisingly well when coupled with pre-training on large datasets".
>
> **What it means:**
>
> The claim has a condition in it: "when coupled with". The design alone does not win. The design together with a lot of data does. [The data experiment](vit-how-much-data.md) showed both sides of that.
>
> The words "apart from" are careful too. Cutting into patches does use one fact about pictures: near pixels belong together. Some of the fine-tuning does as well, when it stretches the position map in two dimensions.

> [!PAPER] · §5 · page 9
> [![The three challenges that remain](/img/papers/vit/p6-challenges.png)](/img/papers/vit/p6-challenges.png)
>
> **What it says:** "many challenges remain". One is "detection and segmentation". Another is "self-supervised pre-training", where there is "still large gap". Finally, "further scaling of ViT would likely lead to improved performance".
>
> **What it means:**
>
> Three open doors: other tasks, learning without labels, and larger models. There is a fourth that the paper does not list. The best results needed 303 million pictures that nobody outside Google could use.

{{FIG:rk6_doors|The open questions of the paper, and the answers that this part covers.}}

## Door one: do you really need 303 million pictures?

Two months after ViT, a team showed that the smaller public set can be enough.

> [!PAPER] Touvron et al. (2020), DeiT · Abstract · page 1
> [![DeiT: trained on ImageNet only, on one computer](/img/papers/vit/p6-deit.png)](/img/papers/vit/p6-deit.png)
>
> **What it says:** "we produce competitive convolution-free transformers by training on Imagenet only". They train "on a single computer in less than 3 days", and a model with 86M parameters "achieves top-1 accuracy of 83.1%".
>
> **What it means:**
>
> Same design as ViT-B, same 1.3 million pictures on which the ViT paper's own ViT-B/16 reached 77.9%. What changed is the training. The pictures are mixed, cut and recoloured much more strongly, so the model hardly ever sees the same one twice. The 83.1% also includes a last fine-tuning on larger pictures. Without it, the model has 81.8%.

DeiT also adds a teacher. The teacher is a trained CNN. The student learns from two voices: the label, and the teacher's own answer.

> [!PAPER] Touvron et al. (2020), DeiT · §4 · page 6
> [![DeiT, Equation 3: hard-label distillation](/img/papers/vit/p6-deit-eq.png)](/img/papers/vit/p6-deit-eq.png)
>
> **What it says:** "we take the hard decision of the teacher as a true label".
>
> **What it means:**
>
> "Hard decision" means only the name of the class, not how sure the teacher is. Older methods copy all of the teacher's percentages. The authors found that the plain name works better here.

$$
\mathcal{L} = \tfrac12\, \mathcal{L}_{CE}\big(\psi(Z_s), y\big) + \tfrac12\, \mathcal{L}_{CE}\big(\psi(Z_s), y_t\big)
$$

| Symbol | Meaning |
|---|---|
| $$Z_s$$ | the scores of the student |
| $$\psi$$ | softmax: it turns scores into probabilities |
| $$y$$ | the label of the picture |
| $$y_t$$ | the class that the teacher names |
| $$\mathcal{L}_{CE}$$ | cross-entropy: minus the logarithm of the probability of the right class |

Let the student have the scores 2, 1 and 0 for cat, dog and fox. Softmax gives 0.665, 0.245 and 0.090. The label says cat and the teacher says dog. Then:

$$
\mathcal{L} = \tfrac12 (-\ln 0.665) + \tfrac12 (-\ln 0.245) \approx \tfrac12 (0.408 + 1.408) = 0.908
$$

{{FIG:rk6_voices|The small example. The student gives most of its share to cat, and the teacher pulls it towards dog.}}

(We add with the unrounded shares.) If both say cat, the loss is only 0.408. So when label and teacher disagree, the student is pulled both ways. That can be useful. After a strong crop, the cat may be out of the picture, and the teacher names what is really there.

In practice DeiT gives each voice its own ear, so there are two predictions. The [class] token answers to the label. A second extra token, the **distillation token**, answers to the teacher. For a new picture, the shares of both are added, and the highest total wins.

> [!PAPER] Steiner et al. (2021), How to train your ViT? · Abstract · page 1
> [![AugReg: regularisation and augmentation can replace ten times more data](/img/papers/vit/p6-augreg.png)](/img/papers/vit/p6-augreg.png)
>
> **What it says:** With more compute and the right training tricks, models reach "the same performance as models trained on an order of magnitude more training data".
>
> **What it means:**
>
> "An order of magnitude" is ten times. Several of these authors also wrote the ViT paper. They trained many ViTs and measured what careful training is worth.
>
> *Augmentation* makes changed copies of the pictures. *Regularisation* makes it harder to learn pictures by heart. Together they can stand in for a good part of the data, but not for all of it.

## Door two: pictures with many things in them

To find every car in a street, you need a fine grid for the far cars, which cover only a few pixels. You also need a coarse view for the near ones. ViT has only one coarse grid. A finer one is possible, but its pairs grow with the square.

> [!PAPER] Liu et al. (2021), Swin Transformer · Figure 1 · page 1
> [![Swin: small patches first, merged later, attention inside windows](/img/papers/vit/p6-swin-fig1.png)](/img/papers/vit/p6-swin-fig1.png)
>
> **What it says:** Swin "builds hierarchical feature maps by merging image patches" and has "linear computation complexity to input image size". Earlier ViTs have "a single low resolution" and "quadratic computation complexity".
>
> **What it means:**
>
> Look at the left tower from below. It starts with small patches of 4 × 4 pixels. Higher up, groups of four patches merge into one. The red lines are windows. A patch only looks at patches inside its own window.
>
> At the right stands ViT: the same coarse grid on every floor, and one window for everything.

> [!PAPER] Liu et al. (2021), Swin Transformer · §3.2 · page 4
> [![Swin, Equations 1 and 2: the cost of full and window attention](/img/papers/vit/p6-swin-eq.png)](/img/papers/vit/p6-swin-eq.png)
>
> **What it says:** "the former is quadratic to patch number $$hw$$, and the latter is linear when $$M$$ is fixed (set to 7 by default)".
>
> **What it means:**
>
> These are the first two terms from [our count of a layer](part-5-scaling-and-inside-vit.md#where-does-224-come-from), without the MLP. The sign Ω counts the multiply-adds. MSA is full attention and W-MSA is attention in windows. Only the second term changes. With twice as many patches, it grows four times for MSA and two times for W-MSA.

$$
\Omega(\text{MSA}) = 4hwC^2 + 2(hw)^2C \qquad\qquad \Omega(\text{W-MSA}) = 4hwC^2 + 2M^2hwC
$$

| Symbol | Meaning | First stage of Swin-T |
|---|---|---|
| $$h, w$$ | patches from top to bottom, and across | 56 and 56 |
| $$C$$ | numbers in one token | 96 |
| $$M$$ | patches along one side of a window | 7 |

Why the new term? Each of the $$hw$$ patches used to meet $$hw$$ others. Now it meets $$M^2 = 49$$. So one $$hw$$ becomes $$M^2$$.

For $$56 \times 56 = 3{,}136$$ patches, full attention costs 2,004 million multiply-adds. Windows cost 145 million. That is 13.8 times less. At $$14 \times 14$$ patches, the grid of a ViT-B/16 at 224 pixels, the gain with the same $$C$$ would be only 1.6 times.

{{FIG:p6_windows|The cost of one attention step by the two equations, with C = 96. Full attention climbs with the square of the number of patches. Windows climb in a straight line with it.}}

### But now the windows are walls

A patch at the edge of a window cannot see its neighbour on the other side. So in every second layer, Swin moves all windows by half their size.

> [!PAPER] Liu et al. (2021), Swin Transformer · Figure 2 · page 2
> [![Swin: the windows move in the next layer](/img/papers/vit/p6-swin-fig2.png)](/img/papers/vit/p6-swin-fig2.png)
>
> **What it says:** In the next layer "the window partitioning is shifted", so attention "crosses the boundaries of the previous windows".
>
> **What it means:**
>
> Think of school classes. If the groups never change, a rumour stays in its group forever. Let the groups overlap in a new way every day, and soon the whole school knows.

We counted how far the rumour gets. One patch in a grid of 56 × 56 patches knows something, and every layer shares it inside each window. With fixed windows, 49 patches know it after six layers, as many as after one. With moving windows it is 49, 196, 441, 784, 1,225 and 1,764. After the first move, the 49 patches lie in four windows, and $$4 \times 49 = 196$$.

(This is our simulation with six equal layers. The real Swin also merges patches after every few layers, which spreads news too.)

{{SCENE:pp_vt_windows|One patch knows something, and each layer spreads it inside the windows. With fixed windows the news stops at the wall. With shifted windows, which move by 3 patches, its square gets 7 patches wider with each layer. Our count, on a grid of 56 × 56 patches.}}

[![Terminal: window attention, and the other calculations of this page](/img/papers/vit/p6-run-after.png)](/img/papers/vit/p6-run-after.png)

Notice what happened here. Small windows and growing patches are ideas from CNNs. Swin puts a part of the inductive bias back, because these tasks need it at a price one can pay.

## Door three: how large can it get?

> [!PAPER] Dehghani et al. (2023), ViT-22B · Abstract · page 1
> [![ViT-22B: a ViT with 22 billion parameters](/img/papers/vit/p6-vit22b.png)](/img/papers/vit/p6-vit22b.png)
>
> **What it says:** "We present a recipe for highly efficient and stable training of a 22B-parameter ViT". It shows "increasing performance with scale".
>
> **What it means:**
>
> ViT-H, the giant of 2020, has 632 million parameters. This one has 21,743 million, 34 times more. The guess of the ViT paper held for many tests, although accuracy on ImageNet itself had almost stopped rising by then. But a plain ViT could not simply be made larger. It broke, and the paper says how.

{{FIG:p6_size|Parameters of plain ViTs, in millions. Each step on the scale is ten times more. The first three sizes are from the ViT paper, the last two from Table 1 of the ViT-22B paper.}}

> [!PAPER] Dehghani et al. (2023), ViT-22B · §2 · page 2
> [![Parallel layers](/img/papers/vit/p6-22b-parallel.png)](/img/papers/vit/p6-22b-parallel.png)
> [![Query-key normalisation](/img/papers/vit/p6-22b-qk.png)](/img/papers/vit/p6-22b-qk.png)
>
> **What it says:** ViT-22B applies attention and MLP "in parallel, instead of sequentially". And because of "extremely large values in attention logits", it "applies LayerNorm" to the queries and keys.
>
> **What it means:**
>
> Two changes, one for speed and one for safety. We take them in turn. (A third, smaller one leaves out some constants: the biases, and the step of LayerNorm that subtracts the mean.)

**Parallel layers.** In ViT, the MLP waits for the attention. Here both read the same input and their results are added:

$$
y' = \mathrm{LN}(x) \qquad\qquad y = x + \mathrm{MLP}(y') + \mathrm{Attention}(y')
$$

Now the chip can join the first multiplication of both into one large one. But it is a different model, not only a different order. The MLP no longer sees what the attention found in this layer. It sees it one layer later.

**Query-key normalisation.** Softmax cares how far apart the scores are. Scores of 2, 1 and 0 give the shares 0.665, 0.245 and 0.090. Make them ten times larger, and the shares are 1.000, 0.000 and 0.000. One token takes everything, and the model can hardly learn which other token would have been better. At about 8 billion parameters, the training fell apart for this reason.

The cure puts both lists on a fixed scale before they meet:

$$
A = \mathrm{softmax}\!\left(\frac{\mathrm{LN}(q)\cdot \mathrm{LN}(k)^{\top}}{\sqrt{d}}\right)
$$

LayerNorm here divides each list of $$d$$ numbers so that its length becomes $$\sqrt{d}$$. (ViT-22B also lets the model learn a scale for each number, which we leave out. With such scales a score can be larger.) A dot product is never larger than the two lengths multiplied, here $$\sqrt{d} \times \sqrt{d} = d$$. So after the division, no score can pass $$d / \sqrt{d} = \sqrt{d}$$.

Try $$q = (300, -100, 200, 0)$$ and $$k = (150, 50, -250, 50)$$. The raw score is $$-10{,}000 / 2 = -5{,}000$$. The lengths are 374.2 and 300, and LayerNorm makes both 2. So the product is multiplied by $$2/374.2$$ and by $$2/300$$, and then divided by 2: $$2 \times (-10{,}000) / (374.2 \times 300) = -0.18$$. It can never pass 2.

> [!TAKEAWAYS]
> - The paper names three open challenges: other tasks, learning without labels, and larger models.
> - DeiT trained a ViT-B on ImageNet alone to 83.1%, with stronger picture changes. A teacher adds a second label for each picture.
> - Swin looks inside windows of 7 × 7 patches. The pairs then grow in a line, not as a square. Moving the windows lets news travel.
> - ViT-22B is 34 times larger than ViT-H. It runs attention and MLP side by side, and puts queries and keys on a fixed scale.
> - All three keep the idea: patches in, Transformer, answer out.

## Check yourself

<details><summary>Why does shifting by half a window help more than making no shift at all?</summary>

Without a shift, no patch sees over the wall until patches are merged. After a shift, each new window covers parts of up to four old ones, so their news can mix.

</details>

<details><summary>What would happen to Swin's cost if its windows were as large as the picture?</summary>

Then $$M^2 = hw$$, and the second equation becomes the first. It would be full attention again.

</details>

Next: the challenge that got the most answers, [learning without labels](vit-learning-without-labels.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [DeiT](https://arxiv.org/abs/2012.12877) · [How to train your ViT?](https://arxiv.org/abs/2106.10270) · [Swin](https://arxiv.org/abs/2103.14030) · [ViT-22B](https://arxiv.org/abs/2302.05442) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)
<!--PAGE
slug: vit-learning-without-labels
title: "No Labels Needed: BEiT, MAE, DINO and CLIP"
description: "The paper left a gap of 4 points between learning with and without labels. Four later models found better games. We compare them, and run two of them."
covers: "After §4.6: BEiT, MAE, DINO and CLIP"
-->

A small child learns to see long before anyone names things. It hides a toy and finds it again. It walks around a chair and learns that it is still the same chair. Later it hears "chair" while someone points.

Each of these is a way to learn without class labels. In 2021, researchers built a ViT for every one of them. The paper's own first try, [filling in hidden colours](vit-masked-patch-prediction.md), ended 4 points behind learning with labels.

{{FIG:rk6_four|Four games, no class labels. Two hide patches, one compares two views, one uses captions.}}

## BEiT: guess a word, not a colour

> [!PAPER] Bao et al. (2021), BEiT · Abstract · page 1
> [![BEiT: recover the visual tokens of hidden patches](/img/papers/vit/p6-beit.png)](/img/papers/vit/p6-beit.png)
>
> **What it says:** "The pre-training objective is to recover the original visual tokens based on the corrupted image patches."
>
> **What it means:**
>
> In BERT, the hidden thing is a word or a piece of one, and that carries meaning. In ViT's first try, the hidden thing was a mean colour, and a colour carries little. BEiT looks for something in between: a small dictionary of picture pieces.

> [!PAPER] Bao et al. (2021), BEiT · Figure 1 · page 2
> [![BEiT: the picture goes two ways, as patches and as visual tokens](/img/papers/vit/p6-beit-fig1.png)](/img/papers/vit/p6-beit-fig1.png)
>
> **What it says:** "each image has two views, i.e., image patches, and visual tokens".
>
> **What it means:**
>
> Follow the picture of the dog. Along the top, a tokenizer that was trained earlier turns it into a grid of numbers. Each number names one of 8,192 dictionary entries. Along the bottom, some patches are hidden, and the ViT must name the numbers of the hidden ones.

It hides about 40% of the patches, in blocks and not as single pieces. The loss is the one we know from masked patch prediction, with 8,192 classes in place of 512:

$$
\mathcal{L} = -\frac{1}{|\mathcal{M}|}\sum_{i \in \mathcal{M}} \log p\,(z_i \mid x^{\mathcal{M}})
$$

Here $$\mathcal{M}$$ is the set of hidden patches, $$z_i$$ is the right dictionary entry, and $$x^{\mathcal{M}}$$ is the damaged picture. $$|\mathcal{M}|$$ counts the hidden patches, and $$p$$ is the share the model gives to the right entry. A blind guess gives $$1/8192$$ to each entry and costs $$\ln 8192 = 9.01$$. If the model gives the right entries of two hidden patches 0.5 and 0.25, the loss is $$(0.693 + 1.386)/2 = 1.040$$.

## MAE: hide almost everything

> [!PAPER] He et al. (2021), MAE · Figure 1 · page 1
> [![MAE: the encoder sees only the visible patches](/img/papers/vit/p6-mae-fig1.png)](/img/papers/vit/p6-mae-fig1.png)
>
> **What it says:** "The encoder is applied to the small subset of visible patches." A "small decoder" then "reconstructs the original image in pixels". After pre-training, "the decoder is discarded".
>
> **What it means:**
>
> Of 196 patches, the encoder reads only 49. The decoder gets those results and 147 markers for the holes, and it paints the missing pixels. Later only the encoder is kept, and it reads whole pictures.
>
> BERT chooses only 15% of its tokens. The authors of MAE argue that language is dense: each word says a lot. Pictures repeat themselves. If a small piece of a bicycle tyre is hidden, the patches beside it show how it goes on. So MAE hides 75%. Now the neighbours are mostly gone too, and the model must use the rest of the wheel.

> [!PAPER] He et al. (2021), MAE · Abstract · page 1
> [![MAE: 75% masking, training 3 times faster or more, 87.8%](/img/papers/vit/p6-mae.png)](/img/papers/vit/p6-mae.png)
>
> **What it says:** "masking a high proportion of the input image, e.g., 75%, yields a nontrivial and meaningful self-supervisory task". A ViT-Huge reaches 87.8%, the best "among methods that use only ImageNet-1K data".
>
> **What it means:**
>
> It predicts pixels. The ViT paper had tried that too, and found it "slightly worse". With more hidden patches, a separate decoder and longer training, the simple target works very well. For the best result, 87.8%, the pixels of each patch are first put on a common scale, and the fine-tuning uses pictures of 448 pixels.

{{FIG:p6_ratio|Accuracy on ImageNet against the share of hidden patches, from Figure 5 of the MAE paper. The upper line adapts the whole model, the lower line trains only one new layer on top. Both are best between 60% and 75%.}}

The loss is the mean squared difference, over the hidden patches only:

$$
\mathcal{L} = \frac{1}{|\mathcal{M}|\,n}\sum_{i \in \mathcal{M}} \lVert \hat{x}_i - x_i \rVert^2
$$

$$x_i$$ holds the $$n$$ pixel values of hidden patch $$i$$, and $$\hat{x}_i$$ is the guess. Say one patch with two values, 0.8 and 0.2, is guessed as 0.6 and 0.3. The loss is $$(0.04 + 0.01)/2 = 0.025$$.

There is a second gift. The large encoder never sees the hidden patches. For ViT-L/16, our [formula](part-5-scaling-and-inside-vit.md#where-does-224-come-from) gives 61.6 billion multiply-adds for 196 patches and 15.3 billion for 49, both with the [class] token. That is 4.0 times less for the encoder. The decoder costs something too. For this model the paper reports 3.3 times fewer FLOPs in total, and 2.8 times less time on the clock.

## DINO: be your own teacher

> [!PAPER] Caron et al. (2021), DINO · Abstract · page 1
> [![DINO: self-supervised features show the outline of objects](/img/papers/vit/p6-dino.png)](/img/papers/vit/p6-dino.png)
>
> **What it says:** "self-supervised ViT features contain explicit information about the semantic segmentation of an image, which does not emerge as clearly with supervised ViTs, nor with convnets".
>
> **What it means:**
>
> "Semantic segmentation" gives each pixel a class, such as bird or sky. DINO never practised that. Yet what it learned holds much of the information that is needed for it.

The game has no hidden patches. Cut two different views from one picture. A student network looks at one and a teacher network looks at the other. The student must give the same answer as the teacher. Then the two views change places.

> [!PAPER] Caron et al. (2021), DINO · §3.1 · page 3
> [![DINO, Equation 2: the student matches the teacher](/img/papers/vit/p6-dino-loss.png)](/img/papers/vit/p6-dino-loss.png)
>
> **What it says:** "we learn to match these distributions by minimizing the cross-entropy loss w.r.t. the parameters of the student network".
>
> **What it means:**
>
> The answer is a list of shares over many slots that have no names. The student's numbers are changed so that its shares come closer to the teacher's. During this step the teacher stays fixed.

For two views $$x$$ and $$x'$$, this is one direction. DINO adds the same loss with $$x$$ and $$x'$$ exchanged and takes the mean. It also shows the student some small cuts of the picture.

$$
\mathcal{L} = -\sum_{k} P_t(x)_k \,\log P_s(x')_k \qquad\qquad \theta_t \leftarrow \lambda\,\theta_t + (1 - \lambda)\,\theta_s
$$

| Symbol | Meaning |
|---|---|
| $$P_t,\ P_s$$ | the shares from the teacher and from the student |
| $$k$$ | one slot of the answer |
| $$\theta_t,\ \theta_s$$ | the numbers inside the teacher and the student |
| $$\lambda$$ | how slowly the teacher moves, from 0.996 up to 1 |

If the teacher says (0.9, 0.1) and the student says (0.6, 0.4), the loss of this direction is $$-0.9 \ln 0.6 - 0.1 \ln 0.4 = 0.551$$.

Where does the teacher come from, if there are no labels? It is a slow average of the student's own past. With $$\lambda = 0.996$$, a number that is 1.0 in the teacher and 2.0 in the student becomes $$0.996 + 0.008 = 1.004$$.

{{FIG:rk6_dino|One step of DINO. The answer of the teacher pulls the student, and the student slowly pulls the teacher.}}

There is a trap. Both could put everything into one slot for every picture, and the loss would be small. DINO avoids this in two ways. For each slot it keeps a running mean of the teacher's scores and subtracts it, so that no slot can always win. And it divides the teacher's scores by a small number before softmax. That makes small differences large, so that not all slots stay equal.

> [!PAPER] Caron et al. (2021), DINO · Figure 1 · page 1
> [![DINO: attention of the class token without any supervision](/img/papers/vit/p6-dino-fig1.png)](/img/papers/vit/p6-dino-fig1.png)
>
> **What it says:** "This token is not attached to any label nor supervision."
>
> **What it means:**
>
> These are maps of the [class] token in the last layer. The bird, the boat and the giraffes have clean outlines.

### We looked inside two models

We drew similar maps for the released DINO ViT-S/16 and for ViT-B/16, which learned with labels. Ours are coarser than those in the figure: patches of 16 pixels, not 8, and the mean of all heads.

[![Five pictures, the DINO map, and the map of ViT-B/16](/img/papers/vit/p6-run-dino.png)](/img/papers/vit/p6-run-dino.png)

The middle row is DINO. You can find the dog and the truck in it. In the bottom row, a few bright patches stand here and there, some of them on empty ground.

To put a number on it, we measured how far the attention spreads, over 200 pictures. We find the balance point of each map. Then we take the mean distance of the patches from it, weighted by their attention. In patch widths, DINO has 4.44 patches and the labelled ViT has 4.88.

DINO is the more compact one on 162 of the 200 pictures. An even map would have 5.35. So the difference is there, but it is modest. And compact is not the same as correct: we did not measure whether the map follows the outline of the object.

> [!WARNING] Not a fair race
> The two models differ in size, in training data and in recipe. This shows what these two released models do. It does not prove that the missing labels are the cause.

## CLIP: let the captions teach

The internet is full of pictures with a sentence beside them. Nobody has to label anything.

> [!PAPER] Radford et al. (2021), CLIP · Abstract · page 1
> [![CLIP: predict which caption goes with which image](/img/papers/vit/p6-clip.png)](/img/papers/vit/p6-clip.png)
>
> **What it says:** The task is "predicting which caption goes with which image", on "400 million (image, text) pairs". It can "match the accuracy of the original ResNet-50 on ImageNet zero-shot".
>
> **What it means:**
>
> "Zero-shot" means: without one training example of the task. CLIP never studied the 1,000 classes of ImageNet as classes. It reads their names.

> [!PAPER] Radford et al. (2021), CLIP · Figures 1 and 3 · pages 2 and 5
> [![CLIP: an image encoder, a text encoder, and a table of pairs](/img/papers/vit/p6-clip-fig1.png)](/img/papers/vit/p6-clip-fig1.png)
> [![CLIP: the loss in a few lines of code](/img/papers/vit/p6-clip-code.png)](/img/papers/vit/p6-clip-code.png)
>
> **What it says:** CLIP "jointly trains an image encoder and a text encoder to predict the correct pairings of a batch".
>
> **What it means:**
>
> Play it with cards. Lay down three pictures and three captions. For each picture, choose its caption. Then for each caption, choose its picture. CLIP plays this with 32,768 pairs at a time.

Both encoders give lists of the same length. The score of a pair is their cosine, times a learned factor. Then softmax runs along each row and down each column of the table $$S$$:

$$
\mathcal{L} = \frac12\left(-\frac1n\sum_i \log \frac{e^{S_{ii}}}{\sum_j e^{S_{ij}}} \;-\; \frac1n\sum_i \log \frac{e^{S_{ii}}}{\sum_j e^{S_{ji}}}\right)
$$

$$S_{ij}$$ is the score of picture $$i$$ with caption $$j$$, and $$n$$ is the number of pairs. The right pairs stand on the diagonal. Take this table:

| | caption 1 | caption 2 | caption 3 |
|---|---|---|---|
| **picture 1** | **4** | 1 | 0 |
| **picture 2** | 2 | **3** | 1 |
| **picture 3** | 0 | 1 | **2** |

Along the first row, the right share is $$e^4 / (e^4 + e^1 + e^0) = 0.936$$, and its loss is 0.066. The three rows give 0.066, 0.408 and 0.408. The three columns give 0.143, 0.240 and 0.408. The mean of both means is 0.279.

{{SCENE:pp_vt_clip|The same table as towers. The scores stand on the floor. Press "pictures choose": each row becomes shares that add up to 1. Press "captions choose": now each column does. Training makes the diagonal grow.}}

Why is this so useful? A caption is open. A label says "dog". A caption can say "a wet dog on a red sofa". And a new task needs only a new list of sentences: compare the picture with each one and take the best match.

We tried it on 200 pictures with ten sentences such as "a photo of a church.":

[![Terminal: the results of this page](/img/papers/vit/p6-run-selfsup.png)](/img/papers/vit/p6-run-selfsup.png)

CLIP gets 99.0% right without any training for this task. Then we replaced the ten names with made-up words such as "dax" and "wug". Accuracy falls to 14.5%, near the 10% of a blind guess. So the answer really depends on the words.

Ten very different classes are an easy test, though. On all of ImageNet, it took the largest CLIP model to match a ResNet-50. Ours is a small one.

## What they share

| Model | What is the task? | What is the target? |
|---|---|---|
| ViT's first try | fill 50% damaged patches | one of 512 colours |
| BEiT | fill about 40% hidden patches | one of 8,192 dictionary entries |
| MAE | fill 75% hidden patches | the pixels |
| DINO | agree on two views | the answer of a slow teacher |
| CLIP | match picture and caption | the right pair |

How much of the gap is left? All of these are for a ViT-B/16 on ImageNet. The ViT paper had 79.9% after its game and about 84% after labels. Table 3 of the MAE paper lists 82.8% for DINO, 83.2% for BEiT and 83.6% for MAE. The recipes differ too, so this is not a clean race.

In all of them, the part that reads the picture can be a ViT. What is new stands around it: a tokenizer, a decoder, a teacher or a text encoder. After the game, most of that is thrown away.

> [!TAKEAWAYS]
> - BEiT hides patches and asks for entries of a picture dictionary.
> - MAE hides 75% and asks for pixels. Its encoder reads only the visible quarter, so it does about 4 times less work.
> - DINO learns from a slow copy of itself. In our test its attention was more compact than that of a labelled ViT on 162 of 200 pictures.
> - CLIP learns from captions. It can name new classes from sentences alone.
> - Better games brought learning without labels much closer to learning with them. In all four, a ViT still reads the picture.

## Check yourself

<details><summary>Why can MAE hide 75% when BERT hides only 15%?</summary>

Neighbouring patches often look alike, so a picture model could fill a few holes by copying from next door. Hide the neighbours too, and it must use the whole picture. In a sentence, even one missing word is often hard to guess.

</details>

Next, the last page: [what ViT still cannot do, and the whole paper on one page](vit-limits-and-the-paper-on-one-page.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [BEiT](https://arxiv.org/abs/2106.08254) · [MAE](https://arxiv.org/abs/2111.06377) · [DINO](https://arxiv.org/abs/2104.14294) · [CLIP](https://arxiv.org/abs/2103.00020) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)
<!--PAGE
slug: vit-limits-and-the-paper-on-one-page
title: "What ViT Cannot Do, and the Whole Paper on One Page"
description: "Five limits, two of them tested on real models: things that are too small, and pictures of nothing. Then the full paper, from pixels to conclusion, on one page."
covers: "Limits, and a summary of §1 to §5"
-->

Every tool has an edge where it stops working. A good worker knows where that edge is. This last page looks for the edges of ViT, and then folds the whole paper into one page.

## Limit one: small things

A patch is 16 × 16 pixels, and the first layer turns it into one token. If an object fits inside one patch, its details share one token with everything else there. Attention works between tokens, so no later layer looks at single pixels again.

We tried a related case. We took 400 pictures of ten classes and made them smaller and smaller, in the middle of a grey frame of 224 pixels. Two models had to name them out of 1,000 classes: ViT-B/16 and a ResNet-50.

[![The same picture at six sizes on grey](/img/papers/vit/p6-run-small.png)](/img/papers/vit/p6-run-small.png)

{{SCENE:pp_vt_small|The grid of patches stays, and the picture shrinks. Its area goes from 196 patches to 49, then to about 12 and about 3. Press the buttons: our measured accuracy falls with it, and at 56 pixels the ResNet passes the ViT.}}

{{FIG:p6_small|Right answers out of 1,000 classes as the picture shrinks. ViT-B/16 leads while the picture is large. From 56 pixels down, the ResNet-50 holds on better. Both are poor there.}}

[![Terminal: accuracy at seven sizes, and the answers to noise](/img/papers/vit/p6-run-limits.png)](/img/papers/vit/p6-run-limits.png)

At full size, ViT gets 83.2% and the ResNet 77.7%. At 56 pixels the picture has the area of only about 12 patches. Now ViT gets 22.8% and the ResNet 26.8%. At 28 pixels it is 2.3% against 7.0%.

This fits the design, because a convolution slides over every pixel and a patch grid does not. But it is not a proof. The two models also had different training, and a small picture on grey is unusual for both. We made whole photos small, which is not the same as one small object in a large scene. What you can take from it: for small things, give ViT a larger picture or smaller patches. Or cut a large photo into overlapping tiles, read each tile, and put the answers back in their places.

## Limit two: large pictures

So why not always use larger pictures? Because of the square. For a picture of $$S \times S$$ pixels and patches of $$P \times P$$:

$$
N = \left(\frac{S}{P}\right)^2 \qquad\qquad \text{pairs} = N^2 = \left(\frac{S}{P}\right)^4
$$

| Picture | Patches | Patch pairs for one head |
|---|---|---|
| 224 | 196 | 38,416 |
| 384 | 576 | 331,776 |
| 1,024 | 4,096 | 16,777,216 |

From 224 to 1,024 pixels, a side grows 4.6 times and the pairs 437 times. In the middle of this range the square hardly hurts, as [Part 5](vit-shape-speed-and-axial-attention.md) showed. For scans, maps and street scenes it does. This is the reason for the windows of [Swin](part-6-impact-and-summary.md).

## Limit three: a label is not an outline

The paper tests one kind of task: name the whole picture. The answer is read from the [class] token. The other tokens form a coarse grid, 14 × 14 at 224 pixels. To draw the edge of a cat you need something finer. Later work added such parts on top of a ViT. One of them is explained on this site: [Segment Anything](/papers/sam) uses a ViT as its eye, and a small decoder that draws the mask.

## Limit four: it is hungry

ViT knows little about pictures when it starts. That is its freedom and its price. In Table 5, ViT-L/16 gets 76.53% on ImageNet after it studied 1.3 million pictures, and 87.12% after 303 million. The same design gains 10.6 points with the large set and the training recipe that goes with it.

Strong picture changes, teachers and learning without labels have made this much better. They have not made it vanish. With a small set and no released model to start from, a CNN is still a sensible first choice.

## Limit five: it always answers

The last step of a classifier is softmax over a fixed list. The shares must add up to 1:

$$
p_k = \frac{e^{s_k}}{\sum_{j=1}^{K} e^{s_j}} \qquad\qquad \sum_{k=1}^{K} p_k = 1
$$

$$s_k$$ is the score of class $$k$$, and $$K$$ is the length of the list. There is no place for "none of these". With scores of 1, 0 and 0 the shares are 0.576, 0.212 and 0.212, even if the picture shows none of the three.

So we gave both models 200 pictures of pure noise. ViT-B/16 most often said "tray". Whatever class won, it got 21.4% on average. The ResNet most often said "wool". For one class out of 1,000, an even share would be 0.1%.

{{FIG:rk6_noise|A fixed list has no door marked "nothing". The model must share out 100%, whatever it sees.}}

This is true for every classifier of this kind, not only for ViT. A model such as [CLIP](vit-learning-without-labels.md) can take a new list, but it has to choose from that list too.

## The whole paper on one page

**The question.** Transformers rule language. Can one read pictures, with almost no changes?

**The idea.** Cut the picture into patches of 16 × 16 pixels. Treat each patch as a word.

**The model.** Four equations:

$$
\begin{aligned}
z_0 &= [\,x_{\text{class}};\; x_p^1E;\; \cdots;\; x_p^NE\,] + E_{pos} \\
z'_l &= \mathrm{MSA}(\mathrm{LN}(z_{l-1})) + z_{l-1} \\
z_l &= \mathrm{MLP}(\mathrm{LN}(z'_l)) + z'_l \\
y &= \mathrm{LN}(z_L^0)
\end{aligned}
$$

| Equation | In words | ViT-B/16 |
|---|---|---|
| 1 | project each patch, put [class] in front, add positions | 196 patches, 197 tokens of 768 numbers |
| 2 | all tokens look at each other | 12 heads |
| 3 | each token thinks alone | 768 → 3,072 → 768 |
| 4 | read token 0, the [class] token, after the last of $$L$$ layers; a head turns $$y$$ into one score per class | 12 layers, 86 million parameters |

[Part 2](part-2-the-model.md) works through each one with real numbers.

{{FIG:rk6_page|The whole method in six steps.}}

**The training.** Pre-train on a very large set. Then replace the head and fine-tune, often on larger pictures. ([Part 3](part-3-fine-tuning-and-setup.md))

**The results.** Every line below is a claim of the paper, and the page where we checked it.

| Claim | Number | Read more |
|---|---|---|
| It matches or beats the best CNNs | ViT-H/14: 88.55% on ImageNet | [Part 4](part-4-results.md) |
| It needs data | L/16: 76.53% after 1.3M pictures, 87.12% after 303M | [Part 4](vit-how-much-data.md) |
| It is cheaper to pre-train on JFT | about 2 to 4 times less compute than a ResNet for the same mark | [Part 5.1](part-5-scaling-and-inside-vit.md) |
| Depth and small patches help most | width helps least | [Part 5.2](vit-shape-speed-and-axial-attention.md) |
| It learns which patches are neighbours | 61.4% without positions, 64.2% with them; the kind hardly matters | [Part 5.3](vit-filters-and-positions.md) |
| Some heads look far from the first layer | in our run, up to 118 of 224 pixels | [Part 5.4](vit-where-the-model-looks.md) |
| It can learn without labels | 79.9%, 2 points above scratch, 4 below labels | [Part 5.5](vit-masked-patch-prediction.md) |

**The sentence to remember.** In the paper's own words, "large scale training trumps inductive bias". A model that is told less can learn more, if it sees enough.

> [!TAKEAWAYS]
> - ViT packs all details of a patch into one token. In our test with shrunken photos, the ResNet passed it at 56 pixels.
> - The pairs grow with the fourth power of the picture's side.
> - ViT gives a label. Outlines and boxes need something on top.
> - It needs much data, or a released model that has already seen it.
> - A classifier always picks from its list, even for noise.

## Check yourself

<details><summary>You must find tiny cracks in photos of 4,000 pixels. What do you change?</summary>

Do not shrink the photo to 224 pixels, or the cracks vanish. Cut it into tiles and read each tile, or use a model with windows, such as Swin.

</details>

<details><summary>Explain the paper to a friend in two sentences.</summary>

Cut a picture into small squares and let a Transformer read them like words. With enough pictures to learn from, this beats networks that were designed for pictures.

</details>

That is the whole paper. If you want to see it move, open [the step-by-step demo](/papers/vit/demo) and give it a photo of your own.

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Google's code](https://github.com/google-research/vision_transformer) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)

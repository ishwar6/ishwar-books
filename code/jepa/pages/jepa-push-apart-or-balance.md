---
title: "InfoNCE, SimCLR, MoCo, SwAV, DINO: How They Avoid Collapse"
description: "Push the others away, or share the answers out fairly. InfoNCE, Sinkhorn, centering and sharpening worked by hand, and three families of cures."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision, maths]
series: "JEPA, From the Ground Up"
group: 2
motif: grid
accent: "#4fd1a1"
---

Somebody cuts two pieces out of one photo, changes the colours of one, and asks: what do you see? You must say the same about both. A lazy trick is to answer "a picture" to every piece. You would never contradict yourself. That is [collapse](jepa-collapse.md).

Now the game changes. Here is one piece, and here are **8,191 others**. Exactly one of them comes from the same photo. Find it. "A picture" does not help you now.

The number is real. SimCLR, a method from 2020, plays this game with every image in a batch of 4,096. Each image appears in two versions, so each version has 1 partner and 8,190 strangers.

This is the first cure against collapse: push the strangers away. There is a second cure that needs no strangers. It only says: you may not give everybody the same answer. This page works through both by hand.

> [!TIP] The whole idea in one minute
> - **InfoNCE** is a softmax over similarities: pick the partner among the strangers. A constant answer gives the loss of pure guessing, so collapse is expensive.
> - **SimCLR** takes the strangers from a huge batch. **MoCo** keeps them in a queue and needs a slowly changing encoder for it.
> - **SwAV** and **DINO** do not push. They steer the targets, so that one answer cannot win for all images.
> - All cures belong to three families: push apart, steer the targets, or put a price on a bad cloud. [I-JEPA](jepa-i-jepa.md) uses the second, and several of the newest JEPAs go to the third.

## The game as a formula

Two versions of the same image, for example two different crops, form a **positive pair**. Everything else in the batch is a stranger.

> [!DEFINITION] Negative
> An embedding of a different input. The loss pushes it away. A loss that needs negatives is called contrastive.

Each embedding is scaled to length 1, so it lies on a sphere. The similarity of two embeddings is their cosine: 1 for the same direction, 0 for a right angle. For one image with the embedding $$s_i$$, its partner $$s_j$$ and all others $$s_k$$, the loss is

$$
L_i = -\ln \frac{\exp(\cos(s_i, s_j)/\tau)}{\sum_{k \ne i} \exp(\cos(s_i, s_k)/\tau)}
$$

> [!DEFINITION] InfoNCE and temperature
> **InfoNCE** is this loss: the cross-entropy for finding the partner among all others. The **temperature** $$\tau$$ divides the similarities before the softmax. A small $$\tau$$ makes the softmax strict.

You know the shape from [the page on energy and probability](jepa-energy-and-probability.md). Take the energy $$-\cos(s_i, s_k)$$ and $$\beta = 1/\tau$$. InfoNCE has the same form as the negative log-likelihood, but it asks a smaller question. Not "which of all possible images?", but "which of **these candidates**?" So the sum has only as many terms as the batch, and it is affordable.

### By hand: one partner, two strangers

Take $$\tau = 1$$. The partner has the cosine 1, and the two strangers have 0.

$$
L = -\ln \frac{e^{1}}{e^{1} + e^0 + e^0} = -\ln \frac{2.718}{4.718} = -\ln 0.5761 = 0.551
$$

Now let the network collapse. All embeddings are equal, so all cosines are 1:

$$
L = -\ln \frac{e}{e + e + e} = \ln 3 = 1.099
$$

The constant answer is no longer free. It gives the loss of somebody who picks blindly among three. (Expensive, but not impossible: if all embeddings are exactly equal, the slope is zero and nobody moves.) With SimCLR's batch the blind loss is $$\ln 8191 = 9.01$$.

{{SK:g2_pull|The example as a picture. The partner gets a share of 0.58, each stranger 0.21.}}

### Who gets pushed hardest?

The slope of the loss tells it. Let $$p_k$$ be the softmax share of embedding $$k$$, and $$c_k$$ its cosine. Then, by the same steps as for the likelihood:

$$
\frac{\partial L}{\partial c_j} = -\frac{1 - p_j}{\tau} \;\text{ for the partner}, \qquad \frac{\partial L}{\partial c_k} = +\frac{p_k}{\tau} \;\text{ for a stranger}
$$

The slope on the similarity of a stranger is its share. So the loss works hardest on the stranger that looks most like you. The temperature decides how unfair this is. Take one stranger close by, with the cosine 0.8, and one far away, with 0:

| $$\tau$$ | Share of the partner | Close stranger | Far stranger | Part of the two slopes on the close one |
|---|---|---|---|---|
| 1 | 0.457 | 0.374 | 0.168 | 69% |
| 0.1 | 0.881 | 0.119 | 0.00004 | 99.97% |

With a low temperature the loss works almost only on the hard cases. This is useful, and risky. The hardest "stranger" of a dog photo may be another photo of a dog.

{{SCENE:jp_g2_sphere|Our toy network, here with embeddings of 3 numbers, trained in two ways. Blue and green are two looks at the same ball. Without the push all directions become the same.}}

## SimCLR: take the strangers from the batch

> [!PAPER] Chen et al. (2020), SimCLR · §2.1 · page 2
> [![Two augmented versions of one image go through the same encoder f and a small head g, and their outputs are made to agree](/img/jepa/papers/g2-simclr.png)](/img/jepa/papers/g2-simclr.png)
>
> **What it says:** two random versions of an image go through the same encoder $$f$$ and then through a small head $$g$$. The loss acts behind $$g$$. After training "we throw away the projection head" and keep $$f$$.
>
> **What it means:** there are two levels of output here. The level $$h$$ is what later tasks use. The level behind $$g$$ is where the loss lives. The authors report that $$h$$ gives more than 10 points better linear accuracy than the output of $$g$$. The loss wants to forget everything that differs between two versions, for example the colour. The small head can do this forgetting, so that the encoder does not have to.
>
> The paper calls the output of the head $$z$$. We call it an embedding.

> [!DEFINITION] Projector
> A small network between the encoder and the loss. It is used in training and removed afterwards. SimCLR's "projection head" and VICReg's "expander" are projectors.

SimCLR has no predictor and no slow copy. Everything hangs on the negatives, so their number matters. Here are the authors' results on ImageNet, linear evaluation:

| Batch size | 100 epochs | 800 epochs |
|---|---|---|
| 256 | 57.5% | 66.6% |
| 4,096 | 64.6% | 68.9% |

The small batch loses 7 points in a short training, and only 2 in a long one. With another rule for the learning rate, the gap at 100 epochs shrinks to 1.7 points (62.8% against 64.5%). So "contrastive learning needs giant batches" is half true. In these runs, longer training or another learning rate closed most of the gap.

## MoCo: keep the strangers in a queue

A big batch needs many GPUs. MoCo, from 2019, found a cheaper place for negatives: the past. Keep the embeddings of the last batches in a queue. With 65,536 entries you have eight times more strangers than SimCLR, and the batch can stay at 256.

But there is a catch. The embeddings in the queue were made by **older** versions of the encoder. If the encoder changes quickly, the old entries speak another dialect, and a comparison with them means little.

MoCo's answer is a second encoder that changes slowly. It makes the partner and all entries of the queue, and no gradient flows into it. With the weights $$\theta$$ of the learning encoder and $$\bar\theta$$ of the slow one:

$$
\bar\theta \leftarrow m\,\bar\theta + (1 - m)\,\theta
$$

With $$m = 0.999$$, each step takes only a thousandth of the new weights. The authors tried several values, with a queue of 4,096:

| $$m$$ | 0 | 0.9 | 0.99 | 0.999 | 0.9999 |
|---|---|---|---|---|---|
| ImageNet accuracy | fails | 55.2% | 57.8% | 59.0% | 58.9% |

MoCo invented its slow copy to keep a **queue consistent**. The negatives already made collapse expensive.

Less than a year later BYOL took a slow copy, added a small predictor, and dropped the negatives. It still worked. That surprise gets [its own page](jepa-the-slow-teacher.md).

## What pushing does not solve

Three limits of the first cure:

1. **Dimensional collapse.** The push keeps points apart, but it does not ask them to use all directions. [Jing et al.](jepa-collapse.md) found dead directions in a trained SimCLR.
2. **False strangers.** The batch contains other dogs. The loss pushes them away from your dog, because nobody told it.
3. **The count.** In many dimensions there are many ways to be wrong, and you only push where you have a sample.

Our toy adds a fourth observation. With InfoNCE and embeddings of 8 numbers, the $$R^2$$ of the probe reached 0.97 after 200 steps and then fell to 0.48 after 2,000. In the same time the loss kept improving, from 3.42 to 2.78. This is the mean of five seeds, in one toy, with one temperature. We do not claim this for real images. But it shows again that the loss and the usefulness are two things.

## SwAV: everybody gets a fair share

Now the second cure. Put up $$K$$ posts, called prototypes. They are vectors that the network learns. Each image says how strongly it belongs to each post, and two versions of an image must give the same answer. That alone can collapse: all go to post 1.

So SwAV adds a rule. The images of a batch must be **spread equally** over the posts.

How do you turn scores into fair shares? By hand, with two images and two posts:

| Score | Post 1 | Post 2 |
|---|---|---|
| image A | 2 | 0 |
| image B | 1 | 0 |

Both images like post 1 more. A softmax for each image gives A (0.88, 0.12) and B (0.73, 0.27): post 1 wins twice. That is the way into the collapse.

Now demand that each row sums to 1 and **each column too**. (With $$N$$ images and $$K$$ posts, each column gets $$N/K$$.) The method is simple, and it is called Sinkhorn-Knopp. Take the exponentials, divide each column by its sum, divide each row by its sum, and repeat. For our table it gives

$$
\begin{pmatrix} 7.39 & 1 \\ 2.72 & 1 \end{pmatrix} \;\longrightarrow\; \begin{pmatrix} 0.622 & 0.378 \\ 0.378 & 0.622 \end{pmatrix}
$$

B now goes to post 2. It did not prefer post 2. But it liked post 1 **less strongly** than A did, and somebody had to go.

You can check the result without repeating anything. Dividing rows and columns never changes the cross ratio $$\frac{e^2 \times 1}{1 \times e} = e$$. The balanced table has the rows $$(a, 1-a)$$ and $$(1-a, a)$$. So $$a$$ must satisfy $$\left(\frac{a}{1-a}\right)^2 = e$$. This gives $$\frac{a}{1-a} = 1.649$$ and $$a = 0.622$$.

The balanced table becomes the **target**, and no gradient flows into it. Each version of the image must predict the balanced shares of the **other** version, with a cross-entropy. SwAV reports that three rounds are enough in practice. In our example three rounds come within about 0.0001 of the limit. The authors reach 75.3% on ImageNet with a linear classifier on a ResNet-50.

No image is pushed away from another one. The batch is only forbidden to choose **one post** together.

One hole stays open. If every image says "half and half", the table is balanced too, and nobody has said anything.

So SwAV divides the scores by a small number, 0.05, before the exponential. Our hand example used 1. Small means sharp, and a sharp table cannot be lazy so easily. The next method has the same two dangers, and a name for each cure.

## DINO: two wrongs that make a right

DINO, from 2021, is even cheaper. A student network must match the output of a teacher for another crop of the same image, with a cross-entropy. The teacher is a slow copy of the student and gets no gradient. Both outputs are a softmax over $$K$$ = 65,536 numbers. Two simple operations on the teacher stop the collapse.

**Centering:** subtract the running average $$c$$ of the teacher's scores. **Sharpening:** divide by a small temperature $$\tau_t$$. The student uses 0.1, and the teacher is always sharper, with 0.04 to 0.07. Together, for the teacher's scores $$t$$:

$$
P = \text{softmax}\left(\frac{t - c}{\tau_t}\right), \qquad c \leftarrow m\,c + (1 - m) \cdot \text{mean of } t \text{ over the batch}
$$

### By hand: two images, two outputs

The teacher gives (4, 0) for image 1 and (6, 0) for image 2. Output 1 dominates. Say the running average has settled at (5, 0), and take $$\tau_t = 0.1$$.

| | Image 1 | Image 2 | What you see |
|---|---|---|---|
| sharpen only | (1.00, 0.00) | (1.00, 0.00) | one output takes all |
| centre only, $$\tau_t = 1$$ | (0.27, 0.73) | (0.73, 0.27) | balanced, but soft |
| both | (0.00, 1.00) | (1.00, 0.00) | balanced and decided |

After centering, the scores are (−1, 0) and (1, 0). Output 1 no longer wins for everybody, only for the image that likes it **more than usual**. It is the same thought as in SwAV.

{{SK:g2_balance|Each operation alone fails in its own way. Together they hold each other.}}

Each operation has its own collapse. With sharpening alone, one or a few outputs can win for all images. With centering alone, the teacher can drift to the same soft answer everywhere. They fail in **opposite** directions, so they can block each other.

> [!PAPER] Caron et al. (2021), DINO · §5.3 · page 9
> [![Entropy of the teacher and KL divergence during training, with sharpening only, centering only, and both](/img/jepa/papers/g2-dino-fig7.png)](/img/jepa/papers/g2-dino-fig7.png)
>
> **What it says:** without one of the operations the KL divergence between teacher and student goes to zero, and the authors read this as a constant output. The "entropy" shows which collapse it is: 0 with sharpening only, and $$\ln K$$ with centering only.
>
> **What it means:** the loss is a sum, cross-entropy = entropy + KL. The entropy says how undecided the teacher is, and the KL says how far the student is from it. Here the healthy run keeps both above zero: the orange line.
>
> (A KL of zero alone only says that student and teacher agree. The entropy shows that they agree on nothing useful.) Blue is a teacher that always gives the same sharp answer. Red is a teacher that always shrugs.
>
> Check the scale: with $$K = 65{,}536$$ outputs, the largest possible entropy is $$\ln 65{,}536 = 11.1$$. The red line lies near 8.3, and $$\ln 4{,}096 = 8.3$$. So this figure seems to come from a run with 4,096 outputs, a size that the appendix uses too. That is our reading. The caption does not say it.

We did the same test in our toy, with 16 outputs and five seeds:

| Teacher | Entropy of one answer | Entropy of the average answer | Outputs in use |
|---|---|---|---|
| both | 3% of the maximum | 84% | 12 to 14 of 16 |
| sharpening only | 0.5% | 13% | 1 to 4 |
| centering only | 100% | 100% | all equal |

The first row is what you want: each single answer is sure, and the answers of many images are spread. The two other rows are the two deaths. With sharpening only, two of the five runs ended with a single output for all images.

One thing to remember about SwAV: it assumes that the batch **should** be spread evenly. For a mixed set like ImageNet this is a good guess. For a video of one empty street it is not. DINO is milder. It only works against an output that wins all the time.

## Three families

With the next two pages in view, here is the map that we use from now on.

{{SK:g2_families|The cures, sorted by what holds the cloud open.}}

| Family | What stops the collapse | Members | Weak spot |
|---|---|---|---|
| Push apart | negatives | SimCLR, MoCo | many samples, false strangers |
| Steer the targets | the target is balanced, blocked or slow | SwAV, DINO, [BYOL, SimSiam](jepa-the-slow-teacher.md), I-JEPA, V-JEPA | the loss itself still allows collapse |
| Price for a bad cloud | a term for the shape of the batch | [Barlow Twins, VICReg](jepa-vicreg.md), [SIGReg](jepa-sigreg.md) | the term may look at the wrong statistic |

The border between the families is not sharp. SwAV balances a batch, which is close to a statistic. MoCo is a contrastive method with a slow copy. Sort by the question "which part must I remove to make it collapse?", and the table holds.

Why did I-JEPA not simply take negatives? The architecture does not forbid it: [VL-JEPA](jepa-vision-and-language.md) trains with InfoNCE. One reason comes up again and again in the papers of the group around LeCun: pushing needs more samples when the space grows.

Here is a second one, as our own picture and not as a result. I-JEPA predicts many parts of an image, and two patches of blue sky **are** nearly the same. To push them apart would teach something false.

## Summary

- InfoNCE asks for the partner among strangers. A collapsed network pays $$\ln(2N - 1)$$, the loss of blind guessing.
- The slope on a stranger's similarity is its softmax share divided by the temperature. In our example with $$\tau = 0.1$$, the closer stranger gets nearly all of it.
- SimCLR takes negatives from a large batch. MoCo takes them from a queue, and needs a slow copy to keep the queue consistent.
- SwAV shares the images of a batch equally over prototypes, and keeps the shares sharp. DINO centres and sharpens the teacher.
- Centering alone drifts to a uniform answer, and sharpening alone to one or a few outputs for all. They block each other.
- Three families: push apart, steer the targets, or put a price on a bad cloud.

The third family is the easiest to understand: say what a healthy cloud looks like, and charge for every deviation. [The next page](jepa-vicreg.md) does it with three small terms.

## References

- T. Chen, S. Kornblith, M. Norouzi, G. Hinton, [A Simple Framework for Contrastive Learning of Visual Representations](https://arxiv.org/abs/2002.05709) (SimCLR), 2020.
- K. He, H. Fan, Y. Wu, S. Xie, R. Girshick, [Momentum Contrast for Unsupervised Visual Representation Learning](https://arxiv.org/abs/1911.05722) (MoCo), 2019.
- M. Caron et al., [Unsupervised Learning of Visual Features by Contrasting Cluster Assignments](https://arxiv.org/abs/2006.09882) (SwAV), 2020.
- M. Caron et al., [Emerging Properties in Self-Supervised Vision Transformers](https://arxiv.org/abs/2104.14294) (DINO), 2021.
- L. Jing, P. Vincent, Y. LeCun, Y. Tian, [Understanding Dimensional Collapse in Contrastive Self-supervised Learning](https://arxiv.org/abs/2110.09348), 2022.
- Our scripts: `code/jepa/g2_toy.py`, `g2_dino.py` and `g2_hand.py`.

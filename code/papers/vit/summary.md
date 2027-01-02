---
title: "The Whole Paper on One Page: A Picture Read Like a Sentence"
label: Summary
order: -1
description: "The Vision Transformer from start to end in one sitting: the problem, six ideas with one equation each, one drawing of the whole system, the results in one table, and the limits."
covers: "The whole paper, §1 to §5 and the main appendices"
date: 2027-01-02
tags: [vit, vision-transformer, transformers, computer-vision, summary]
---

Show a photo of two cats to a computer and ask: what is this? For years, the best programs looked through tiny windows, three pixels wide, and built the answer up from edges and corners. Programs for language worked in another way. They read a list of words, and every word could look at every other word.

In 2020, a paper tried the language method on photos, with almost no changes. Its model is called the **Vision Transformer**, or **ViT**. This page tells the whole story, from the problem to the limits. You need no other page to follow it.

## The paper in five sentences

1. Cut a picture into squares of 16 × 16 pixels, and treat each square as a word.
2. Feed the list of squares to a **Transformer**, the network that is used for language.
3. Trained on about one million pictures, this model is worse than older networks of similar size.
4. With 14 million it catches up. With 303 million, the largest model beats the best of them, for less work in training.
5. So knowledge about pictures need not be built into a network: with enough examples, the network can learn it.

## The problem: too many pairs

The heart of a Transformer is **attention**. Each item in a list looks at every other item and decides which ones matter. For a sentence of 20 words, that is $$20 \times 20 = 400$$ pairs. No computer minds that.

Now take a small photo of 224 × 224 pixels. If every pixel is an item, the list has 50,176 items. The number of pairs is $$50{,}176^2$$, about 2.5 billion, and that is for one step of the model. With 4 bytes for each pair, one such table fills 10 GB.

The older networks avoid this. A **convolutional network** (CNN) slides a small filter over the picture, for example 3 × 3 pixels. Each step sees only near pixels, so it is cheap. This also builds two beliefs into the network. Near pixels belong together, and the same filter is useful in every place. Such built-in beliefs are called **inductive bias**.

The beliefs are useful. But are they necessary? To find out, we need a Transformer that can afford to read a picture.

More: [why patches, not pixels](vit-why-patches-not-pixels.md) and [what others had tried](vit-attention-on-images-before-vit.md).

## Idea 1: a patch is a word

**The problem.** The list is too long.

**The idea.** Do not make attention cheaper. Make the list shorter. Cut the picture into squares, called **patches**, and use each patch as one item. With a picture of $$H \times W$$ pixels and patches of side $$P$$, the number of patches is:

$$
N = \frac{H \cdot W}{P^2} = \frac{224 \cdot 224}{16^2} = 196
$$

The pairs fall from 2.5 billion to $$196^2 = 38{,}416$$. (Idea 2 adds one more token, which makes $$197^2 = 38{,}809$$.)

Each patch is a block of 16 × 16 pixels with three colours, so $$16 \cdot 16 \cdot 3 = 768$$ numbers. We write them as one row. Then one learned matrix $$\mathbf{E}$$ turns the row into a **token**, the vector that describes this patch inside the model.

This page follows the base model, ViT-B/16. Its designers chose 768 numbers for a token too. Larger models use more.

What does the matrix do? Each of its columns asks one question. Take a tiny patch with four pixels, $$(9, 8, 1, 2)$$, the upper two first. A column $$(1, 1, -1, -1)$$ gives $$9 + 8 - 1 - 2 = 14$$. That is a large number, and it says: the top is bright and the bottom is dark. Training finds 768 useful questions.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vt_patches"></div><figcaption>Cut the picture into 196 patches, then let them walk into one row, left to right and top to bottom. The last step puts one extra token in front, which makes 197. The next idea explains it.</figcaption></figure>

**What it changed.** A picture is now a list of 196 tokens. Everything that was built for language can read it.

More: [from pixels to tokens](part-2-the-model.md).

## Idea 2: one token that answers, and a note for each place

**The problem.** Two things are missing. No single patch can speak for the whole picture. And a list of tokens does not say where each patch came from.

**The idea.** Put one extra token in front, the **[class] token**. It belongs to no patch. It will collect information from all of them, and the answer is read from it. Then add to each token a learned vector for its place, a **position embedding**:

$$
\mathbf{z}_0 = [\mathbf{x}_{\text{class}};\ \mathbf{x}_p^1\mathbf{E};\ \cdots;\ \mathbf{x}_p^N\mathbf{E}] + \mathbf{E}_{pos}
$$

$$\mathbf{x}_p^1$$ to $$\mathbf{x}_p^N$$ are the patches as rows of pixels. The semicolons stack rows on top of each other. $$\mathbf{E}_{pos}$$ is the table of positions, with one row for each token. The result $$\mathbf{z}_0$$ has 197 rows of 768 numbers.

With two numbers per token: a patch token $$(3, 5)$$ and the position $$(-1, 1)$$ give $$(2, 6)$$. The same patch in another place gets another position, and so becomes another token.

Nobody tells the model that place 15 lies below place 1. It learns the grid from the pictures. After training, near places have similar position vectors, and so do places in one row or column.

How much do positions matter? The paper tested it on ImageNet, a set of 1.3 million photos in 1,000 kinds, called classes. The trained model was kept fixed. Only a simple classifier on top was fitted, from 5 pictures per class. A model without positions reached 61.4%, and with them about 64.2%. Which kind of position vector was used hardly mattered.

More: [the class token and the positions](vit-class-token-and-positions.md) and [what the positions learn](vit-filters-and-positions.md).

## Idea 3: every patch can look at every patch

**The problem.** A token knows only its own 16 × 16 pixels. An ear alone is not a cat.

**The idea.** Each token makes three vectors. The **query** says what it looks for. The **key** says what it offers. The **value** is what it hands over. A token compares its query with all keys, and then takes a weighted average of the values:

$$
\text{SA}(\mathbf{z}) = \text{softmax}\!\left(\frac{\mathbf{q}\,\mathbf{k}^\top}{\sqrt{D_h}}\right)\mathbf{v}
$$

SA stands for self-attention. $$\mathbf{q}\,\mathbf{k}^\top$$ holds one score for each pair of tokens. $$D_h$$ is the length of a query, here 64. Dividing by its square root keeps the scores from growing with that length. The **softmax** turns the scores of one token into positive weights that add up to 1.

Take three patches: an ear, an eye and a sofa. The ear compares its query with all three keys, its own too. Say the scores are 16, 8 and 0. Divided by $$\sqrt{64} = 8$$, they are 2, 1 and 0. Softmax raises $$e = 2.718$$ to each: 7.389, 2.718 and 1, together 11.107. So the weights are 0.665, 0.245 and 0.090.

If the first numbers of the three values are 10, 4 and 0, the ear gets $$0.665 \cdot 10 + 0.245 \cdot 4 + 0.090 \cdot 0 = 7.63$$. It keeps most of its own content, and adds a little of the eye.

{{FIG:p2_tiny_attention|The same steps for another example, with four tokens and short vectors. Left: the scores. Middle: softmax turns each row into weights that add up to 1. Right: the values, and below them the weighted averages. Orange cells are negative numbers.}}

ViT runs 12 such **heads** side by side, each with its own matrices. They can look for different things. Each gives 64 numbers per token, and side by side they make $$12 \cdot 64 = 768$$ again. One more learned matrix mixes them.

**What it changed.** In a CNN, far parts of a picture meet only after many layers. Here they can meet in the first one. Measurements on trained models show both habits: some heads in the first layers look at near patches, others far across the picture. The paper also traced the attention of the [class] token back to the photo. It falls on the parts that matter for the answer.

More: [attention by hand](vit-attention-by-hand.md) and [where the model looks](vit-where-the-model-looks.md).

## Idea 4: twelve equal layers, and one answer

**The problem.** One look is not enough. The model must look, think, and look again.

**The idea.** One layer has two halves. First the tokens exchange information by attention. Then each token is worked on alone by a small network, the **MLP**. It is one matrix, then a bent curve applied to each number, then another matrix. After each half, the input is added back.

Before each half, **LayerNorm** subtracts the mean of a token's numbers and divides by their spread. So no token is far louder than another:

$$
\mathbf{z}' = \text{MSA}(\text{LN}(\mathbf{z})) + \mathbf{z}, \qquad \mathbf{z}_{\text{next}} = \text{MLP}(\text{LN}(\mathbf{z}')) + \mathbf{z}'
$$

MSA is attention with many heads, and LN is LayerNorm. Why add the input back? Then a layer has to learn only a correction. If a token holds $$(2, 6)$$ and the block says $$(0.5, -1)$$, the result is $$(2.5, 5)$$. If the correction is zero, the input passes through unchanged.

The base model, ViT-B/16, has 12 such layers and about 86 million weights. The "/16" is the side of a patch. At the end, only the [class] token is read. One last matrix, the **head**, turns its 768 numbers into one score for each class. A softmax makes probabilities of the scores.

We ran the released model on a photo of two cats. It said "Egyptian cat", with probability 0.937.

More: [one encoder layer, number by number](vit-one-encoder-layer.md) and [the sizes of the models](vit-sizes-patches-and-weights.md).

## Idea 5: learn once, then adapt

**The problem.** ViT starts with very few beliefs about pictures. It needs very many examples. But most tasks have only a few thousand.

**The idea.** Train in two steps. **Pre-training** is long and uses a huge set with labels: ImageNet-21k with 14 million pictures, or JFT-300M with 303 million. **Fine-tuning** is short and uses the pictures of your own task. For it, the old head is thrown away. A new one starts with zeros.

Zeros give a calm start. With $$K$$ classes, all scores are equal, so each class gets the probability $$1/K$$. The error measure of the training, called the **loss**, is then:

$$
\text{loss} = -\ln\frac{1}{K} = \ln K
$$

For 10 classes that is $$\ln 10 = 2.303$$. We ran it with an easy set of ten classes. The first loss was 2.303, and only the new head got a correction signal. After 5 small steps, the model named 98.3% of 1,000 test pictures correctly. (It may have seen some of them in pre-training.)

Fine-tuning often uses larger pictures, such as 384 × 384 pixels. The patches keep their size, so there are more of them: $$24 \times 24 = 576$$. Now the table of positions is too short. It is stretched like a map, from 14 × 14 places to 24 × 24.

We tested this on another released ViT-B/16, with no new training. The test had 3,925 pictures from ten easy classes, so do not compare it with the results table. At 224 pixels it had 83.1%. At 384 pixels it had 84.8% with the table stretched as a map, and 48.4% with the table stretched as a plain list.

More: [adapting ViT](part-3-fine-tuning-and-setup.md) and [the recipe of the long training](vit-pre-training-recipe.md).

## Idea 6: data in place of built-in beliefs

**The problem.** Is it wise to throw away the beliefs of a CNN?

**The test.** Pre-train a base and a large ViT on three sets of growing size, and compare them on ImageNet.

{{FIG:rks_cross|Accuracy on ImageNet after pre-training on three sets, from Table 5 of the paper. With little data the large model is worse than the base model. With much data it is clearly better.}}

With 1.3 million pictures, the large model is worse: 76.53% against 77.91%. It has more weights, so with few pictures it can fit them too closely. That is the likely reason, though the paper does not prove it. With 303 million, it is ahead by $$87.12 - 84.15 = 2.97$$ points.

Part of that lead is longer training: 14 passes over the pictures, against 7 for the base model. With 7 passes each, the lead is 2.15 points.

The same happens between ViT and CNNs. The paper trained both on parts of JFT-300M, in two pairs that cost about the same to run. Then it gave each a quick classifier, from 5 pictures per class. With 9 million pictures, the CNN wins. With 90 million or more, ViT wins. In the paper's words: "large scale training trumps inductive bias".

Think of a new worker. The CNN arrives with a handbook. ViT arrives with only a few notes, and is lost in the first week. After enough weeks, it can do as well, or better.

More: [how much data ViT needs](vit-how-much-data.md) and [two small experiments of our own](vit-two-experiments.md).

## The whole system in one drawing

{{FIG:rks_system|The whole paper in one drawing. Above: the way of one photo through ViT-B/16. Below: the two trainings. The body of the model is kept, and only the head is new.}}

Follow the photo once more. It is cut into 196 patches. One matrix makes tokens of them. The [class] token joins, and each token gets its position. Twelve times, the tokens look at each other and then think alone. The [class] token carries the answer to the head.

There is also a mixed model, the **hybrid**. There, a CNN reads the picture first, and ViT gets its output in place of raw patches. This helps small models. For the largest ones, it brings almost nothing. That fits Idea 6: a large model with enough data learns the first steps alone. ([More about the hybrid](vit-what-is-built-in-and-the-hybrid.md))

## The results in one table

**Accuracy** is the share of test pictures that get the right label. **Core-days** count the work of pre-training: chip cores times days. BiT-L is a very large CNN, trained on the same 303 million pictures with their labels. ViT-H/14 is the largest ViT, with 632 million weights and patches of 14 × 14 pixels. ViT-L/16 is the middle size.

ViT-L/16 scores higher here than in Idea 6. For this table it was fine-tuned on larger pictures, and its weights were averaged over the last steps.

| | ViT-H/14 | ViT-L/16 | BiT-L (CNN) |
|---|---|---|---|
| ImageNet, 1,000 classes | **88.55%** | 87.76% | 87.54% |
| CIFAR-100, tiny pictures | **94.55%** | 93.90% | 93.51% |
| VTAB, mean of 19 small tasks | **77.63%** | 76.28% | 76.29% |
| Work, in core-days | 2,500 | **680** | 9,900 |

How to read it with care:

- **The lead in accuracy is small.** On ImageNet, ViT-H/14 is 1.01 points above BiT-L, and ViT-L/16 only 0.22. On VTAB, ViT-L/16 and BiT-L are equal within the noise.
- **The lead in work is large.** ViT-H/14 needed $$9{,}900 / 2{,}500 = 4.0$$ times less work than BiT-L.
- **But the recipes differ.** Each team chose its own training, so this is not a clean test of two designs. A cleaner one in the paper trained many models in nearly the same way. There, ViT needed about 2 to 4 times less computing than a CNN for the same mean accuracy on five tasks. And accuracy was still rising at the largest ViT.
- **One more rival.** Noisy Student, another CNN, had 88.4% on ImageNet, for 12,300 core-days. ViT-H/14 is just above it.

{{FIG:p4_compute|Work in pre-training against accuracy on ImageNet. Up is better and left is cheaper. Both ViTs trained on JFT-300M are cheaper than the two CNNs. ViT-H/14 is also above both. ViT-L/16 is above BiT-L, but below Noisy Student.}}

More: [the full table, row by row](part-4-results.md) and [the same work for all](part-5-scaling-and-inside-vit.md).

## What the paper does not show

- **It is hungry.** With only 1.3 million pictures, ViT lost to CNNs of similar size. The best results need JFT-300M, which is not public. But the public ImageNet-21k also works well: ViT-L/16 trained on it reached 85.30%, for 230 core-days. Later work, such as DeiT, found recipes that do well with ImageNet alone.
- **Only one job.** The paper tests labels for whole pictures. To outline things or draw boxes around them, the model needs extra parts.
- **Large pictures are dear.** Double the side of a picture, and there are 4 times as many patches and about 16 times as many pairs.
- **Learning without labels is only a first try.** The authors hid patches and let ViT guess their mean colours. Then they fine-tuned it with labels, and it reached 79.9% on ImageNet. That is 2 points better than training from scratch, but 4 points behind pre-training with labels.
- **The reason is not proved.** The results fit the story "data replaces built-in beliefs". They do not show exactly what the model learned in their place.

More: [what ViT cannot do](vit-limits-and-the-paper-on-one-page.md) and [what came after](part-6-impact-and-summary.md).

> [!TAKEAWAYS] What to remember
> - A picture of 224 × 224 pixels becomes 196 patches, and with the [class] token a list of 197 tokens.
> - Patches make attention affordable: 38,416 pairs of patches in place of 2.5 billion pairs of pixels.
> - The model is almost the same as the one for language. Only the cutting of patches and the stretching of positions know that a picture is flat.
> - Each layer does two things: the tokens look at each other, then each one thinks alone.
> - Train once on very many pictures, then adapt with a new head.
> - In the paper's tests, built-in beliefs win with few pictures. With very many, learning catches up and wins.
> - ViT-H/14 reached 88.55% on ImageNet with 4.0 times less work than BiT-L, a large CNN trained on the same pictures.

## Check yourself

<details><summary>Why does ViT use patches and not pixels?</summary>

Attention compares every item with every other. With 50,176 pixels that is 2.5 billion pairs in one table. With 196 patches it is 38,416.

</details>

<details><summary>What would happen without position embeddings?</summary>

Attention sees only what the tokens contain, not where they stand. A photo and the same photo with its patches mixed up would get the same answer.

</details>

<details><summary>Why can a larger model be worse?</summary>

The likely reason is that it has more weights. With few pictures, it can fit them too closely and do worse on new ones. In the paper, the large ViT was behind the base one after 1.3 million pictures, and ahead after 303 million.

</details>

<details><summary>Somebody says: "ViT is 4 times cheaper than a CNN." What do you answer?</summary>

That is the comparison of ViT-H/14 with BiT-L, and each had its own recipe. With nearly one recipe for all, the paper finds about 2 to 4 times. And it holds for pre-training on very many pictures, not for small sets.

</details>

<details><summary>You have 2,000 photos of plants. Should you train a ViT from scratch?</summary>

No. Take one that was pre-trained on millions of pictures, put a new head on it, and fine-tune it.

</details>

**Try it yourself.** A picture has 320 × 320 pixels, and the patches have a side of 16. How many tokens does ViT read, and how many pairs are there?

<details><summary>Answer</summary>

$$320/16 = 20$$, so $$20 \times 20 = 400$$ patches and 401 tokens with [class]. That makes $$401^2 = 160{,}801$$ pairs.

</details>

## Where to go next

| Your question | The page |
|---|---|
| How does a photo become numbers, exactly? | [From Pixels to Tokens](part-2-the-model.md) |
| Can I compute attention with a pencil? | [Attention by Hand](vit-attention-by-hand.md) |
| How is such a model trained? | [The Pre-training Recipe](vit-pre-training-recipe.md) |
| How can I adapt it to my pictures? | [The Fine-tuning Recipe](vit-fine-tuning-recipe.md) |
| Is it really better? | [ViT Against the Best](part-4-results.md) |
| What does it see inside? | [Where the Model Looks](vit-where-the-model-looks.md) |
| What came after it? | [Less Data, More Tasks, Bigger Models](part-6-impact-and-summary.md) |

Left out here: the details of the training settings, the test on 19 small tasks, and attention along rows and columns. The series covers them all. It starts with [the title of the paper](part-1-the-big-idea.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [the official code](https://github.com/google-research/vision_transformer) · [our scripts](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)

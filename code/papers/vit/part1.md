---
title: "The Big Idea: An Image Is Worth 16×16 Words"
description: "The title, Figure 1 and the abstract of the Vision Transformer paper, line by line: what it means to cut a picture into patches and read them like words, and what the paper claims."
part: 1
covers: "Title, Figure 1, Abstract"
date: 2026-10-06
tags: [vit, vision-transformer, transformers, computer-vision]
---

You show a computer a photo of a cat. For ten years, the best programs for this job slid small filters over the picture. In October 2020, twelve researchers at Google tried something else. They cut the photo into small squares and gave the squares to a network made for reading sentences.

The network is a Transformer, and the squares play the part of words. The result is called the **Vision Transformer**, or **ViT**. Can a network that knows nothing about pictures really beat the ones that were built for them?

This page reads the title, the one drawing of the model and the abstract. Each teal box shows the exact lines of the paper, then explains them. A yellow box explains one technical word. Skip it if you know the word.

> [!TIP] Try it
> [Vision Transformer, step by step](/papers/vit/demo): pick a picture or your own photo. Watch a real ViT turn it into a class, one step at a time.

## The title {§Title}

> [!PAPER] · Title
> [![The title of the ViT paper: An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale, with 16x16 Words and Image Recognition at Scale highlighted](/img/papers/vit/p1-title.png)](/img/papers/vit/p1-title.png)
>
> **What it says:** "An Image is Worth **16×16 Words**: Transformers for **Image Recognition at Scale**."
>
> **What it means:**
>
> The title plays on the old saying "a picture is worth a thousand words". The joke is the method. The paper turns a picture into a sequence of words, and each "word" is a square of 16×16 pixels.
>
> Every page of the paper carries the line "Published as a conference paper at ICLR 2021". ICLR is one of the three big machine-learning conferences, so the paper passed peer review there.

Take the title apart, one piece at a time.

- **An image.** A digital picture. For this paper, a photo of one main thing: a cat, a car, a bird.
- **16×16 words.** The picture is cut into squares of 16 by 16 pixels, and each square is treated as one "word". The paper calls the squares **patches**. A 224×224 picture gives 14 × 14 = 196 of them.
- **Transformers.** The kind of network. It was made in 2017 to translate sentences, and by 2020 it was the standard network for text.
- **Image recognition.** The task: say what is in the picture. Here it means choosing one label from a fixed list.
- **At scale.** The words that carry the finding. In this paper the method wins after training on very many pictures: it catches up at 14 million and leads at 300 million. On the 1.3 million pictures of ImageNet alone, it loses.

> [!DEFINITION] Image recognition and image classification
> **Image recognition** is the general job of understanding what a picture shows. **Image classification** is the simplest version: the model gets a picture and must pick one label from a fixed list ("tabby cat", "sports car", "goldfinch"). It does not say *where* the thing is, only *what* it is.

> [!DEFINITION] Pixel
> One dot of a digital picture. A 224×224 picture has 224 rows of 224 dots, 50,176 in all. Each dot stores a colour as numbers.

> [!DEFINITION] Channel (RGB)
> A colour pixel is stored as three numbers: how much red, green and blue. Each of the three is a **channel**. So a 224×224 colour picture is really 3 × 224 × 224 = 150,528 numbers.

> [!DEFINITION] Token
> One unit of input to a Transformer. In language, it is a word or a piece of a word. In ViT, it is a patch. The model sees only a list of tokens, each one turned into a list of numbers.

> [!DEFINITION] Transformer
> A neural network built around **attention**. Every token decides how much to look at every other token, and mixes in information from the ones it looks at. ViT uses the **encoder**, the half that reads, as [BERT](/papers/bert/) does. The [attention series](/writings/attention-1-self-attention/) explains it from zero.

The analogy carries the whole paper. A language model reads a sentence as a list of word tokens, each turned into a vector, which is a list of numbers. ViT reads a picture as a list of patch tokens, each turned into a vector of the same size. After that step, the Transformer cannot tell a sentence from a photo.

{{FIG:p1_analogy|The analogy of the title. Left: a sentence becomes six word tokens, and each token becomes a vector of 768 numbers. Right: a picture is cut into nine patches, each patch becomes a token, and each token becomes a vector of 768 numbers. The same kind of Transformer reads both, trained separately for each.}}

## Where the idea comes from

Two lines of research meet in this paper.

{{FIG:p1_timeline|Two lines of research meet. In vision, AlexNet (2012) and ResNet (2015) made convolutional networks the standard. In language, the Transformer (2017) and BERT (2018) replaced older designs and introduced the pre-train-then-fine-tune recipe. ViT (2020) takes the language design, unchanged, to pictures.}}

In vision, AlexNet won the ImageNet contest in 2012 with a deep convolutional network. Its top-5 error was 15.3%, against 26.2% for the next team. (A top-5 error means that the right label is not among the model's five best guesses.) In 2015, ResNet made networks of 152 layers trainable. Its trick is a shortcut around each block, $$y = F(x) + x$$: the block $$F$$ learns only what to change in its input $$x$$.

In language, the Transformer of 2017 used attention, not recurrence, to connect the words. In 2018, BERT made a recipe famous: train once on a huge amount of text, then adapt the model to each task. ViT takes both the network and the recipe from language. It also has ResNet's shortcut, because the Transformer itself borrowed it.

## Figure 1: the picture becomes a sentence

> [!PAPER] · Figure 1
> [![Figure 1 of the ViT paper: a picture is cut into nine patches, the patches are flattened and passed through a linear projection, a class token and position embeddings are added, the sequence goes through a Transformer encoder, and an MLP head on the class token outputs the class. On the right, the Transformer encoder block with layer norm, multi-head attention, an MLP and residual connections](/img/papers/vit/p1-figure1.png)](/img/papers/vit/p1-figure1.png)
>
> **What it says:** "We split an image into fixed-size patches, linearly embed each of them, add position embeddings, and feed the resulting sequence of vectors to a standard Transformer encoder." For classification, an extra learnable "classification token" is added to the sequence, "the standard approach" from BERT.
>
> **What it means:**
>
> Look at the bottom row of the left panel. Nine small photo squares, numbered 1 to 9, go into a box. That row *is* the title: the picture has become a short sentence of patches.
>
> Everything above that box is a Transformer encoder, copied from the language world with almost no change. This is the only drawing of the model in the paper.

The rest of this series takes the drawing apart. [From Pixels to Tokens](part-2-the-model.md) starts with the bottom row.

## The authors and the footnotes {§Title}

> [!PAPER] · Authors
> [![The author list of the ViT paper: Alexey Dosovitskiy, Lucas Beyer, Alexander Kolesnikov, Dirk Weissenborn, Xiaohua Zhai, Thomas Unterthiner, Mostafa Dehghani, Matthias Minderer, Georg Heigold, Sylvain Gelly, Jakob Uszkoreit, Neil Houlsby, with footnotes for equal technical contribution and equal advising, and the affiliation Google Research, Brain Team](/img/papers/vit/p1-authors.png)](/img/papers/vit/p1-authors.png)
>
> **What it says:** the asterisk marks "equal technical contribution": five people (Dosovitskiy, Beyer, Kolesnikov, Weissenborn, Zhai) plus Houlsby share the credit for building and running the experiments. The dagger marks "equal advising": Dosovitskiy and Houlsby led the project. The affiliation is "Google Research, Brain Team", and the two contact e-mails belong to the two leads.
>
> **What it means:**
>
> This is the work of a large industrial team: twelve authors with one affiliation. Six of them share the equal-contribution mark, so the order of the names says less than usual.
>
> The names also explain the baseline. Kolesnikov, Beyer, Zhai and Houlsby had just written the Big Transfer paper, which scaled up convolutional networks on the same giant datasets. Those Big Transfer models are the main competitors here, so the team tests ViT against its own earlier work. One more author, Jakob Uszkoreit, is also an author of the original Transformer paper.

> [!PAPER] · Footnote 1
> [![Footnote 1 of the ViT paper: Fine-tuning code and pre-trained models are available at https://github.com/google-research/vision_transformer](/img/papers/vit/p1-footnote.png)](/img/papers/vit/p1-footnote.png)
>
> **What it says:** "Fine-tuning code and pre-trained models are available at" the `google-research/vision_transformer` repository on GitHub.
>
> **What it means:**
>
> This one line is the reason this series can run the real model. Google released the trained weights. The Hugging Face checkpoints we use (`google/vit-base-patch16-224` and its relatives) are conversions of those files.
>
> Read the wording with care: it says *fine-tuning* code. The best models were pre-trained on Google's private JFT-300M dataset. So you can download released models and adapt them, but you cannot repeat that step at home.

## The abstract, sentence by sentence {§Abstract}

The abstract is one paragraph of four sentences. We read it in two halves.

> [!PAPER] · Abstract
> [![The first half of the ViT abstract: while the Transformer architecture has become the de-facto standard for natural language processing tasks, its applications to computer vision remain limited. In vision, attention is either applied in conjunction with convolutional networks, or used to replace certain components of convolutional networks while keeping their overall structure in place](/img/papers/vit/p1-abstract-1.png)](/img/papers/vit/p1-abstract-1.png)
>
> **What it says:** the Transformer is "the de-facto standard" for language, but "its applications to computer vision remain limited". Where vision does use attention, it is either "in conjunction with convolutional networks" or used to "replace certain components of convolutional networks while keeping their overall structure in place".
>
> **What it means:**
>
> Think of a workshop that buys a new tool but uses it only inside its old machines. Vision in 2020 was like that. It had borrowed attention from language, but always inside a convolutional design that stayed in charge.
>
> The two sentences set up the gap that the paper fills. A few small models had already worked without convolutions. But none had matched the best CNNs at large scale. The last two sentences of the abstract claim to do exactly that.

**Sentence 1** says that in language the question was settled. "De-facto standard" means the standard in practice, even if nobody voted on it. Vision had not followed.

**Sentence 2** names the two ways in which vision had used attention so far. Both keep the **convolutional network** in charge.

> [!DEFINITION] Convolution and filter
> A small table of learned numbers, the **filter** or kernel, slides over the picture. At each place, its numbers are multiplied with the pixels under it and added up. That gives one output number. A 3×3 filter looks at 9 neighbouring pixels at a time.

> [!DEFINITION] Convolutional neural network (CNN)
> A network built from layers of convolutions. Early layers find edges and colours, middle layers find textures and parts, late layers find whole objects. From 2012 to 2020, almost every strong image model was a CNN.

> [!DEFINITION] Self-attention
> The core step of a Transformer. Each token gives every token a score: how useful is that one to me? The scores become weights that add up to 1. Then the token takes a weighted mix of all the vectors.

{{FIG:p1_local_vs_global|The two operations side by side. Left: a convolution slides a 3×3 window over the picture; each output sees only a 3×3 window, and the same 9 learned weights are used at every position (27 for a colour picture). Right: in a Transformer one patch attends to all 49 patches at once, in the very first layer, with weights that are learned rather than fixed by position.}}

A convolution is **local**: each output sees a small neighbourhood. It also **shares weights**: the same filter works everywhere. Self-attention is **global**: each token can look at every token, and the weights depend on what the tokens contain.

> [!PAPER] · Abstract
> [![The second half of the ViT abstract: we show that this reliance on CNNs is not necessary and a pure transformer applied directly to sequences of image patches can perform very well on image classification tasks. When pre-trained on large amounts of data and transferred to multiple mid-sized or small image recognition benchmarks (ImageNet, CIFAR-100, VTAB, etc.), Vision Transformer (ViT) attains excellent results compared to state-of-the-art convolutional networks while requiring substantially fewer computational resources to train](/img/papers/vit/p1-abstract-2.png)](/img/papers/vit/p1-abstract-2.png)
>
> **What it says:** "this reliance on CNNs is not necessary". A "pure transformer applied directly to sequences of image patches" works well for classification. The recipe: pre-train "on large amounts of data", then transfer to "mid-sized or small image recognition benchmarks (ImageNet, CIFAR-100, VTAB, etc.)". The result: "excellent results compared to state-of-the-art convolutional networks while requiring substantially fewer computational resources to train".
>
> **What it means:**
>
> Two sentences hold three separate claims. First, no convolutions are needed. Second, the model works when it is pre-trained on a lot of data and then transferred. Third, it costs less to train than the best convolutional networks.
>
> The second claim is the condition on the first. The abstract does not say that a Transformer beats a CNN on any data. It says this happens after pre-training "on large amounts of data". [The results](part-4-results.md) and [the scaling study](part-5-scaling-and-inside-vit.md) test the three claims.

**Sentence 3** is the claim. "Pure transformer" means that no convolutional network sits inside. "Sequences of image patches" is the title again.

**Sentence 4** gives the recipe and the result. It brings in the words that the rest of the paper uses.

> [!DEFINITION] Pre-training
> Training a model first on a very large, general dataset, before it sees the task you care about. For ViT this means learning to name the 14 million pictures of ImageNet-21k or the 303 million of JFT-300M. It is the expensive step, done once.

> [!DEFINITION] Fine-tuning and transfer
> Taking the pre-trained model and training it a little more on a smaller task, with a new output layer for that task's labels. What it learned on the big dataset "transfers" to the small one.

> [!DEFINITION] Benchmark and state of the art
> A **benchmark** is a fixed, public dataset and scoring rule, so that results can be compared. The **state of the art** is the best published result on it so far.

The three benchmarks in the sentence are very different:

| Name | What is in it |
|---|---|
| ImageNet | about 1.3 million training photos in 1,000 classes, and 50,000 validation photos for testing |
| CIFAR-100 | 60,000 tiny 32×32 pictures in 100 classes, 50,000 of them for training |
| VTAB | 19 different tasks, from photos to satellite images, each with only 1,000 training examples |

{{FIG:p1_recipe|The recipe of the paper. Step 1: pre-train ViT once on a very large labelled picture set (ImageNet-21k or JFT-300M), which costs hundreds to thousands of TPU-core-days. Step 2: for each small benchmark, start from a copy of the pre-trained model, add one new output layer, and fine-tune.}}

BERT learns from text without labels: it hides words and guesses them. ViT's pre-training here is **supervised**: every picture comes with a label, such as "tabby cat". (JFT's labels were made automatically, so some are wrong.) The paper tries to learn without labels only in one small experiment, in [Masked Patches](vit-masked-patch-prediction.md).

The abstract also shows what the paper does *not* do. It says "image classification tasks", and no more.

{{FIG:p1_scope|What the paper does and does not do. It trains ViT for image classification: one label for the whole picture. Object detection (a box around every object) and segmentation (a class for every pixel) are left to later work, such as Swin.}}

> [!TAKEAWAYS]
> - **The title is the method.** Cut a picture into patches of 16×16 pixels, treat each patch as a word, and let a standard Transformer read the list.
> - **"At scale" is the finding.** With 1.3 million pictures ViT loses to CNNs. With 14 million to 300 million it matches or beats them.
> - A convolution is local and shares its weights. Attention is global, and its weights depend on the content.
> - The recipe has two steps: pre-train once on a huge labelled set, then fine-tune a copy for each task.
> - The paper claims three things: no convolutions are needed, it works after large pre-training, and it costs less to train.

## Check yourself

<details><summary>Why does the Transformer not care whether it reads words or patches?</summary>

It never sees either of them. It sees a list of vectors, all of the same length. A word and a patch are both turned into such a vector before the Transformer starts.

</details>

<details><summary>The abstract says ViT does "very well". Under which condition?</summary>

It must first be pre-trained "on large amounts of data" and then transferred to smaller benchmarks. Trained on ImageNet alone, it does worse than a ResNet of similar size.

</details>

**Try it yourself.** A picture has 320×320 pixels. How many patches of 16×16 does it give, and how many numbers does one patch hold?

<details><summary>Answer</summary>

$$320 / 16 = 20$$ patches on each side, so $$20 \times 20 = 400$$ patches. One patch holds $$16 \times 16 \times 3 = 768$$ numbers, whatever the size of the picture.

</details>

Next: we give a real ViT [one picture of two cats](vit-one-picture.md), and count every number on the way.

## The paper and the code

[The paper (arXiv 2010.11929)](https://arxiv.org/abs/2010.11929) · [The released models](https://github.com/google-research/vision_transformer) · [BERT](https://arxiv.org/abs/1810.04805) · [ResNet](https://arxiv.org/abs/1512.03385) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vit)

<!--PAGE
slug: vit-one-picture
title: "One Picture Through a Real ViT"
description: "A photo of two cats goes through the released ViT-B/16. We count every number on the way, from 150,528 pixel values to 1,000 class scores, and give the same photo to a ResNet-50."
covers: "§1 (the method)"
-->

Two cats sleep on a red sofa, on a pink blanket, with two remote controls beside them. We give this photo to a ViT that Google released. It answers "Egyptian cat", with a probability of 94%. What happened to the picture between the sofa and the answer?

This page follows the numbers once from start to end. It needs only multiplication and one formula.

## The fewest possible modifications {§1}

The introduction of the paper describes the whole method in four sentences.

> [!PAPER] · §1
> [![The third paragraph of the ViT introduction: inspired by the Transformer scaling successes in NLP, we experiment with applying a standard Transformer directly to images, with the fewest possible modifications. To do so, we split an image into patches and provide the sequence of linear embeddings of these patches as an input to a Transformer. Image patches are treated the same way as tokens (words) in an NLP application. We train the model on image classification in supervised fashion](/img/papers/vit/p1-intro-ours.png)](/img/papers/vit/p1-intro-ours.png)
>
> **What it says:** apply "a standard Transformer directly to images, with the fewest possible modifications". Split the image into patches, feed "the sequence of linear embeddings of these patches" to the Transformer. "Image patches are treated the same way as tokens (words) in an NLP application." Train "on image classification in supervised fashion".
>
> **What it means:**
>
> "Fewest possible modifications" is a choice about the experiment, not only about the design.
>
> The body of the network stays the same, and only the input and the output layer are new. So a good result speaks for the plain Transformer, not for a clever new design. The choice also has a practical side: fast code for language Transformers can be used "almost out of the box".

**"Split an image into patches."** The picture is cut into a grid of equal squares. The squares are read row by row, like text.

{{FIG:p1_grid_flatten|An image cut into a 3×3 grid of patches and flattened, row by row, into a sequence of nine patch tokens. Patch 1 is the top-left corner and patch 9 the bottom-right. The order is fixed. A position embedding, added later, tells the model where each patch came from.}}

**"The sequence of linear embeddings of these patches."** One patch is 16 × 16 × 3 = 768 pixel numbers. An **embedding** is the vector that stands for one token inside the model. ViT makes it with a single matrix:

$$
\mathbf{x}_p^i \mathbf{E}, \qquad \mathbf{x}_p^i \in \mathbb{R}^{1 \times 768}, \quad \mathbf{E} \in \mathbb{R}^{768 \times D}
$$

| Sign | Meaning |
|---|---|
| $$\mathbf{x}_p^i$$ | patch number $$i$$, written as one row of 768 numbers |
| $$\mathbf{E}$$ | a learned matrix, the same one for every patch |
| $$D$$ | the width of the Transformer: how many numbers describe a token. It is 768 for ViT-B |

"Linear" means that there is only this multiplication. The released model also adds one learned vector, a bias, which the paper does not write.

To see it with small numbers, take a patch of two pixels, $$(2, 1)$$, and the matrix with rows $$(1, 0, 3)$$ and $$(0, 4, 1)$$. The result is $$2 \cdot (1, 0, 3) + 1 \cdot (0, 4, 1) = (2, 4, 7)$$. Two pixel numbers became a token of three numbers.

{{FIG:p1_patch_vector|One patch becomes one token. The 16×16×3 block of pixels is flattened into a row of 768 numbers, multiplied by a learned 768×768 matrix E (the "linear embedding"), and comes out as a vector of 768 numbers, the same shape as a word vector in BERT.}}

**"Treated the same way as tokens (words)."** After this step the Transformer holds 196 vectors of 768 numbers. A sentence of 196 words in BERT looks the same. Nothing in the design of the Transformer knows about pixels, rows or columns. What it needs to know about places, it must learn.

**"In supervised fashion."** Every training picture has a label. BERT needed a trick to learn without labels. ViT does not, because Google had hundreds of millions of labelled pictures.

## Let us run it

We load `google/vit-base-patch16-224`. It was pre-trained on ImageNet-21k (14 million pictures) and fine-tuned on ImageNet (1,000 classes).

<figure><img src="/img/papers/vit/p1-sample.png" alt="The sample picture: two tabby cats lying on a pink blanket on a red sofa, with two remote controls beside them" loading="lazy" width="480" /><figcaption>The picture of this series, from the huggingface/cats-image dataset. It has 640×480 pixels. The model's preparation step resizes it to 224×224.</figcaption></figure>

The code is in [`vit_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part1.py):

```python
proc = AutoImageProcessor.from_pretrained('google/vit-base-patch16-224')
vit = ViTForImageClassification.from_pretrained('google/vit-base-patch16-224').eval()
x = proc(images=image, return_tensors='pt').pixel_values            # resized to 224 x 224, scaled to [-1, 1]
C, H, W = x.shape[1:]
P = vit.config.patch_size
N = (H // P) * (W // P)
```

```text
ViT-B/16 (google/vit-base-patch16-224)
  image tensor: (1, 3, 224, 224)  = batch of 1, 3 channels, 224 x 224 pixels
  numbers in one image: 3 x 224 x 224 = 150,528
  patch size P = 16; patches per side = 224 // 16 = 14; number of patches N = 14 x 14 = 196
  numbers in one patch: 16 x 16 x 3 = 768
  sequence length with the [class] token: 196 + 1 = 197
  hidden size D = 768, layers = 12, heads = 12
  parameters: 86,567,656
  token matrix after the embedding step: (1, 197, 768)  (1 image, 197 tokens, 768 numbers each)
  output scores: (1, 1000)  (one score per ImageNet class)
```

Each line of that output is one piece of arithmetic. The picture is a block of numbers, channels × height × width:

$$
\mathbf{x} \in \mathbb{R}^{C \times H \times W}, \qquad C \cdot H \cdot W = 3 \times 224 \times 224 = 150{,}528
$$

Here $$C = 3$$ counts the colours, and $$H = W = 224$$ are the height and the width in pixels. Cut it into patches of side $$P = 16$$:

$$
N = \frac{H}{P} \cdot \frac{W}{P} = \frac{224}{16} \cdot \frac{224}{16} = 14 \times 14 = 196 \ \text{patches},
\qquad
P^2 C = 16 \times 16 \times 3 = 768 \ \text{numbers per patch}
$$

Cutting loses nothing. The patches hold $$196 \times 768 = 150{,}528$$ numbers, exactly as many as the picture.

One more token goes to the front, the `[class]` token. It is a learned vector. In the 12 layers it collects information from the patches through attention. At the end, a last layer turns its 768 numbers into 1,000 scores. The count of tokens is now:

$$
N + 1 = 197
$$

{{FIG:p1_arithmetic|The arithmetic of ViT-B/16. A 224×224 picture is a 14×14 grid of 16×16 patches: 196 patches, each 16 × 16 × 3 = 768 numbers. With one class token the sequence has 197 tokens, each a vector of 768 numbers.}}

The name **ViT-B/16** holds two of these facts. "B" is for Base, the size of BERT-base: 12 layers, vectors of 768 numbers, 12 attention heads. "/16" is the side of a patch.

> [!DEFINITION] Parameter
> One learned number inside a model, also called a weight. ViT-B/16 has about 86 million of them. Training sets them, and then they stay fixed.

## From scores to an answer

At the end the model gives 1,000 raw scores, one for each ImageNet class. A **softmax** turns them into probabilities that add up to 1:

$$
p_k = \frac{e^{s_k}}{\sum_{j=1}^{1000} e^{s_j}}
$$

Here $$s_k$$ is the score of class $$k$$ and $$p_k$$ its probability. The exponential makes every number positive, and the division makes the sum 1. With three scores 3, 1 and 0: $$e^3 = 20.086$$, $$e^1 = 2.718$$ and $$e^0 = 1$$, together 23.804. So the probabilities are 0.844, 0.114 and 0.042.

We run the model and print the five largest:

```python
with torch.no_grad():
    out = vit(pixel_values=x, output_hidden_states=True)
p_vit = torch.softmax(out.logits[0], -1)
for p, i in zip(*p_vit.topk(5)):
    print(f'{float(p):.4f}', vit.config.id2label[int(i)].split(',')[0])
```

Then we do the same with a well-known convolutional network, ResNet-50:

```python
rproc = AutoImageProcessor.from_pretrained('microsoft/resnet-50')
resnet = ResNetForImageClassification.from_pretrained('microsoft/resnet-50').eval()
xr = rproc(images=image, return_tensors='pt').pixel_values
with torch.no_grad():
    ro = resnet(pixel_values=xr, output_hidden_states=True)
p_res = torch.softmax(ro.logits[0], -1)
```

```text
  top-5 classes:                       (ViT-B/16)
     0.9374  Egyptian cat
     0.0384  tabby
     0.0144  tiger cat
     0.0033  lynx
     0.0007  Siamese cat

ResNet-50 (microsoft/resnet-50), a convolutional network
  image tensor: (1, 3, 224, 224)
  parameters: 25,557,032
  feature map after stage 0: (64, 56, 56)  (channels, height, width)
  feature map after stage 1: (256, 56, 56)  (channels, height, width)
  feature map after stage 2: (512, 28, 28)  (channels, height, width)
  feature map after stage 3: (1024, 14, 14)  (channels, height, width)
  feature map after stage 4: (2048, 7, 7)  (channels, height, width)
  top-5 classes:
     0.9416  tiger cat
     0.0344  tabby
     0.0016  remote control
     0.0014  Egyptian cat
     0.0008  jinrikisha

both models agree on the top class: False  (ViT: Egyptian cat, ResNet-50: tiger cat)
```

{{FIG:p1_top5|The same picture through two models. ViT-B/16 says Egyptian cat with probability 0.937; ResNet-50 says tiger cat with 0.942. Both are sure it is a cat and both put "tabby" second. They disagree about the kind of cat, and ResNet-50 has "remote control" in third place, with 0.0016.}}

Three things to notice:

- **Both see cats.** ImageNet has several house-cat classes, such as Egyptian cat, tabby and tiger cat. This photo does not clearly belong to one. The two models disagree about a fine label, not about the object.
- **ResNet-50 is a different kind of machine.** Its grids shrink from 56×56 to 7×7, while the channels grow from 64 to 2,048. It sums up larger and larger neighbourhoods. ViT keeps 197 tokens of 768 numbers in every layer.
- **The sizes differ.** ResNet-50 has 25.6 million parameters, ViT-B/16 86.6 million. So this is a first look, not a contest. The paper's own contest is in [the results](part-4-results.md).

<figure><img src="/img/papers/vit/part1-run.png" alt="Terminal output of vit_part1.py: the picture size, the ViT-B/16 tensor shapes and patch arithmetic, its top-5 classes led by Egyptian cat 0.9374, the ResNet-50 feature-map shapes and its top-5 classes led by tiger cat 0.9416" loading="lazy" /><figcaption>The real output of vit_part1.py. It runs on a CPU in under a minute.</figcaption></figure>

> [!TAKEAWAYS]
> - A 224×224 picture is 150,528 numbers. As patches it is 196 rows of 768 numbers: the same numbers in another order.
> - One learned matrix turns each patch into a token. With the [class] token, the Transformer reads 197 tokens.
> - The number of tokens and their width stay the same in all 12 layers. In a CNN the grid shrinks.
> - Softmax turns 1,000 scores into probabilities. ViT-B/16 said "Egyptian cat" with 0.937, ResNet-50 "tiger cat" with 0.942.

## Check yourself

<details><summary>Does cutting the picture into patches throw anything away?</summary>

No. $$196 \times 768$$ is 150,528, the same count as $$3 \times 224 \times 224$$. Only the order changes. What is lost is not a number: the list no longer shows which patches were neighbours.

</details>

<details><summary>What do "L" and "16" mean in ViT-L/16?</summary>

"L" is the Large size of the Transformer. "16" is the side of a patch in pixels. A ViT-L/32 has the same Transformer and reads four times fewer patches.

</details>

**Try it yourself.** Work out the softmax of the two scores 2 and 0.

<details><summary>Answer</summary>

$$e^2 = 7.39$$ and $$e^0 = 1$$, together 8.39. The probabilities are $$7.39 / 8.39 = 0.881$$ and $$1 / 8.39 = 0.119$$.

</details>

Next: why squares of 16×16 pixels, and not [every pixel as a word](vit-why-patches-not-pixels.md)?

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [ViT-B/16](https://huggingface.co/google/vit-base-patch16-224) · [ResNet-50](https://huggingface.co/microsoft/resnet-50) · [the picture](https://huggingface.co/datasets/huggingface/cats-image) · [vit_part1.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part1.py)

<!--PAGE
slug: vit-why-patches-not-pixels
title: "Why Patches, Not Pixels"
description: "Language models grew and grew, and vision stayed with convolutions. The reason is a cost that grows with the square of the input: 10 GB for one attention table over pixels, 155 kB over patches."
covers: "§1 (first two paragraphs)"
-->

By 2020, a language model could have 175 billion parameters, and larger ones kept getting better. So why not simply give such a network a photo, one pixel for each word? The answer is a table. For a small photo of 224×224 pixels, one attention table over all pixels would fill 10 GB of memory.

This page reads the first two paragraphs of the introduction. Then it works out that number, and the one that replaces it.

## Transformers took over language {§1}

> [!PAPER] · §1
> [![The first paragraph of the ViT introduction: self-attention-based architectures, in particular Transformers, have become the model of choice in natural language processing. The dominant approach is to pre-train on a large text corpus and then fine-tune on a smaller task-specific dataset. Thanks to Transformers' computational efficiency and scalability, it has become possible to train models of unprecedented size, with over 100B parameters. With the models and datasets growing, there is still no sign of saturating performance](/img/papers/vit/p1-intro-nlp.png)](/img/papers/vit/p1-intro-nlp.png)
>
> **What it says:** Transformers are "the model of choice" in NLP. The standard recipe is to "pre-train on a large text corpus and then fine-tune on a smaller task-specific dataset". Because Transformers are efficient and scale well, models "with over 100B parameters" exist, and "there is still no sign of saturating performance".
>
> **What it means:**
>
> In language, the story of 2017 to 2020 was short: make the Transformer bigger, give it more text, and it gets better. Nobody had found the ceiling. Four citations back this up. They are the Transformer (Vaswani et al., 2017), BERT (Devlin et al., 2019), GPT-3 (Brown et al., 2020) and GShard (Lepikhin et al., 2020).
>
> The paragraph says nothing about pictures, and that is the point. It is the motivation for everything that follows. If the same design and the same recipe keep getting better with scale in language, do pictures behave the same way?

The paragraph leans on four papers. Each stands for one idea:

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Abstract
> [![The first sentences of the Transformer paper's abstract: the dominant sequence transduction models are based on complex recurrent or convolutional neural networks. We propose a new simple network architecture, the Transformer, based solely on attention mechanisms, dispensing with recurrence and convolutions entirely](/img/papers/vit/p1-vaswani-abstract.png)](/img/papers/vit/p1-vaswani-abstract.png)
>
> **What it says:** earlier models used recurrent or convolutional networks. The Transformer is "based solely on attention mechanisms, dispensing with recurrence and convolutions entirely".
>
> **What it means:**
>
> In 2017 the Transformer was a model for translation between languages. Its pitch was to drop the older building blocks, recurrence and convolution, and keep only attention. "Dispensing with recurrence and convolutions entirely" was a bold claim for text.
>
> ViT makes the same move for pictures. There the claim is bolder, because convolutions had been the base of every strong vision model since 2012.

> [!PAPER] Devlin et al. (2019), BERT · Abstract
> [![The first paragraph of the BERT abstract: BERT is designed to pre-train deep bidirectional representations from unlabeled text, and the pre-trained model can be fine-tuned with just one additional output layer to create state-of-the-art models for a wide range of tasks](/img/papers/vit/p1-bert-abstract.png)](/img/papers/vit/p1-bert-abstract.png)
>
> **What it says:** BERT is designed to "pre-train deep bidirectional representations from unlabeled text" and then be "fine-tuned with just one additional output layer".
>
> **What it means:**
>
> BERT, from 2018, made "pre-train, then fine-tune" the standard recipe of language processing. It is "the dominant approach" that the ViT paragraph describes. The [BERT breakdown](/papers/bert/) on this site reads it in full.
>
> ViT copies the shape of the recipe: pre-train once, then fine-tune with one new output layer. It also copies BERT's model sizes and its `[class]` token. A reader who knows BERT already knows half of ViT.

> [!PAPER] Brown et al. (2020), GPT-3 · Abstract
> [![A sentence from the GPT-3 abstract: we train GPT-3, an autoregressive language model with 175 billion parameters, 10x more than any previous non-sparse language model](/img/papers/vit/p1-gpt3-abstract.png)](/img/papers/vit/p1-gpt3-abstract.png)
>
> **What it says:** a language model "with 175 billion parameters, 10x more than any previous non-sparse language model".
>
> **What it means:**
>
> GPT-3 came out five months before ViT. It is one of the two "over 100B parameters" examples of the paragraph.
>
> The number itself is not the point. The point is that the model kept getting better as it got bigger, with no sign of a ceiling. ViT asks whether pictures show the same trend.

> [!PAPER] Lepikhin et al. (2020), GShard · Abstract
> [![A sentence from the GShard abstract: GShard enabled us to scale up a multilingual neural machine translation Transformer model with Sparsely-Gated Mixture-of-Experts beyond 600 billion parameters using automatic sharding](/img/papers/vit/p1-gshard-abstract.png)](/img/papers/vit/p1-gshard-abstract.png)
>
> **What it says:** a translation Transformer scaled "beyond 600 billion parameters".
>
> **What it means:**
>
> GShard is a Google paper on how to spread one giant model across many chips. It is the other "over 100B" example of the paragraph.
>
> It also tells us something the paper does not write. The authors worked next to the people who trained such giant models, so they had the tools to train very large models. The open question was whether vision would reward those tools.

{{FIG:p1_params|How big the language Transformers in that paragraph are, on a log scale: 213 million parameters for the 2017 Transformer's large version, 340 million for BERT-large, 175 billion for GPT-3 and 600 billion for GShard. The ViT models of this paper (86 million to 632 million) are BERT-sized, not GPT-3-sized.}}

Keep the last sentence of the paragraph: "there is still no sign of saturating performance". In language, a bigger model with more text was still a better model. Is that also true for pictures?

## In vision, convolutions still ruled {§1}

> [!PAPER] · §1
> [![The second paragraph of the ViT introduction: in computer vision, convolutional architectures remain dominant. Inspired by NLP successes, multiple works try combining CNN-like architectures with self-attention, some replacing the convolutions entirely. The latter models, while theoretically efficient, have not yet been scaled effectively on modern hardware accelerators due to the use of specialized attention patterns. Therefore, in large-scale image recognition, classic ResNet-like architectures are still state of the art](/img/papers/vit/p1-intro-cnn.png)](/img/papers/vit/p1-intro-cnn.png)
>
> **What it says:** "convolutional architectures remain dominant" (LeCun 1989, AlexNet 2012, ResNet 2016). Several works tried "combining CNN-like architectures with self-attention" (Non-local networks, DETR), some "replacing the convolutions entirely" (stand-alone self-attention, Axial-DeepLab). The latter are "theoretically efficient" but "have not yet been scaled effectively on modern hardware accelerators due to the use of specialized attention patterns". So "classic ResNet-like architectures are still state of the art" (Mahajan 2018, Noisy Student, Big Transfer).
>
> **What it means:**
>
> This paragraph explains *why the obvious thing had not worked at full size*. Plain attention over every pixel is far too expensive. So people invented clever attention patterns, in which a pixel looks only at some of the others.
>
> Those patterns work on paper ("theoretically efficient"). But the chips that train big models are fast only at plain, dense matrix work, and the custom patterns did not run fast on them. So those models never grew large. The paper's way out is to attend over patches, not pixels, so that plain attention becomes cheap enough.

Take its sentences in turn.

**"Convolutional architectures remain dominant."** The paper names three steps. In 1989, LeCun and others trained a convolutional network to read handwritten postcodes. In 2012, AlexNet won the ImageNet contest. In 2015, ResNet made networks with more than 100 layers trainable:

> [!PAPER] He et al. (2015), Deep Residual Learning (ResNet) · Abstract
> [![A sentence from the ResNet abstract: on the ImageNet dataset we evaluate residual nets with a depth of up to 152 layers, 8 times deeper than VGG nets but still having lower complexity. An ensemble of these residual nets achieves 3.57% error on the ImageNet test set. This result won the 1st place on the ILSVRC 2015 classification task](/img/papers/vit/p1-resnet-abstract.png)](/img/papers/vit/p1-resnet-abstract.png)
>
> **What it says:** residual networks "with a depth of up to 152 layers" reached "3.57% error on the ImageNet test set" (top-5 error, several networks together) and "won the 1st place on the ILSVRC 2015 classification task".
>
> **What it means:**
>
> ResNet, from 2015, is the CNN design behind most baselines in the ViT paper. (One rival, Noisy Student, uses another CNN, EfficientNet.) The "ResNet-like architectures" of the paragraph are its descendants.
>
> So this is what ViT has to beat. The main rival in the paper, Big Transfer (BiT), is a very large ResNet trained on the same giant datasets as ViT. Same pictures, different design: that makes the comparison useful.

> [!DEFINITION] ResNet
> A family of CNNs from 2015. In each block, the input is added to the output, so very deep stacks of 50, 101 or 152 layers can be trained. The paper's baselines are ResNets too, and the largest are several times wider than usual.

**"Combining CNN-like architectures with self-attention."** People had tried it in two ways. Some added attention to a CNN: Non-local networks for video, and DETR for finding objects. Others replaced the convolutions by a restricted kind of attention. Stand-alone self-attention looks only at nearby pixels. Axial-DeepLab looks along one row, then along one column.

{{FIG:p1_prior|The three earlier ways of using attention in vision, next to ViT. (1) A CNN does the work and attention is added on top (Non-local networks, DETR). (2) Some CNN layers are swapped for local attention, but the CNN skeleton stays (stand-alone self-attention, Axial-DeepLab). (3) Every layer is local attention with a special pattern, efficient in theory but hard to run fast. ViT is a standard Transformer with global attention over patch tokens: the "fewest possible modifications".}}

**"Specialized attention patterns."** This is the technical heart of the paragraph. Why did attention need special patterns at all?

> [!DEFINITION] Hardware accelerator (GPU, TPU)
> A chip that does very many multiplications at once. GPUs came from video games, TPUs are Google's own chips. Both are fastest on large, regular blocks of numbers. A pattern in which each pixel looks at a hand-picked set of others does not fit them well.

### The quadratic cost of attention over pixels

Attention gives every token a score for every token. With $$n$$ tokens that is a table of $$n \times n$$ scores.

One **head** is one separate set of comparisons. In ViT-B, each token gives a head a query and a key of 64 numbers. A score multiplies them number by number and adds: $$(1, 2) \cdot (3, 4) = 3 + 8 = 11$$. The sign $$\top$$ turns the rows of $$K$$ into columns, so that one matrix product computes every pair. Here is the formula with its shapes:

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right) V
$$

| Sign | Shape | Meaning |
|---|---|---|
| $$Q$$ | $$n \times d$$ | the **queries**: what each token is looking for |
| $$K$$ | $$n \times d$$ | the **keys**: what each token offers |
| $$V$$ | $$n \times d$$ | the **values**: what each token hands over |
| $$QK^\top$$ | $$n \times n$$ | the score of each query against each key |
| $$d$$ | one number | the length of a query. Dividing by $$\sqrt{d}$$ keeps the scores small |

The softmax turns each row of scores into weights that add up to 1. The expensive part is the $$n \times n$$ table. Each of its numbers takes 4 bytes in the usual 32-bit format:

$$
\text{attention weights per head per layer} = n^2, \qquad \text{memory in float32} = 4\,n^2 \ \text{bytes}
$$

This is a **quadratic cost**: it grows with the square of the input. Three tokens need $$3 \times 3 = 9$$ weights. Six tokens need $$6 \times 6 = 36$$, four times as many.

Now with real sizes, from [`vit_part1_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part1_math.py):

```python
for name, n in [('32 x 32 CIFAR pixels', 32 * 32), ('224 x 224 ImageNet pixels', 224 * 224),
                ('ViT-B/32 patches + [class] (7x7+1)', 7 * 7 + 1), ('ViT-B/16 patches + [class] (14x14+1)', 14 * 14 + 1),
                ('ViT-B/16 at 384 px (24x24+1)', 24 * 24 + 1)]:
    nn_ = n * n
    bytes_ = nn_ * 4
```

```text
    tokens are                                n            n x n  float32 memory
    32 x 32 CIFAR pixels                  1,024        1,048,576         4.19 MB
    224 x 224 ImageNet pixels            50,176    2,517,630,976        10.07 GB
    ViT-B/32 patches + [class] (7x7+1)       50            2,500         10.0 kB
    ViT-B/16 patches + [class] (14x14+1)      197           38,809        155.2 kB
    ViT-B/16 at 384 px (24x24+1)            577          332,929         1.33 MB
    pixels / patch tokens = 50,176 / 197 = 254.7 x more tokens, so 64,872 x more attention weights
    ViT-B/16 has 12 heads x 12 layers = 144 attention tables of 197 x 197 = 5,588,496 weights for one image
```

{{FIG:p1_quadratic|Attention weights per head per layer, on a log scale. Over the 50,176 pixels of a 224×224 picture, one attention table has 2.5 billion entries (10 GB in float32). Over ViT-B/16's 197 tokens it has 38,809 entries (155 kB). Even the 1,024 pixels of a tiny CIFAR picture need a million entries.}}

Read the second row. One table over all pixels would hold $$50{,}176^2 \approx 2.5$$ billion numbers, about 10 GB. ViT-B has 12 heads in each of 12 layers, so 144 such tables. Keeping them all for training would take about 1,450 GB for one picture. Programs can save memory by computing the tables in pieces. But the work, 2.5 billion pairs in each table, stays.

Even the tiny pictures of CIFAR, with 32×32 pixels, need a million numbers in one table. So the earlier models let each pixel look only at its neighbours, or along its row. These are the "specialized attention patterns" that ran badly on the chips.

Now read the fourth row. With patches of 16×16 pixels, $$n = 197$$. One table has 38,809 numbers, about 155 kB. The two differ by this factor:

$$
\frac{50{,}176^2}{197^2} = \left(\frac{50{,}176}{197}\right)^2 \approx 254.7^2 \approx 64{,}872
$$

**Patches make the table about 65,000 times smaller.** That is why the title says "16×16 words". And 197 tokens is an ordinary length for a Transformer: BERT reads up to 512. So the plain, dense attention that the chips like can be used without a change.

**"Classic ResNet-like architectures are still state of the art."** The paragraph ends with the three best results of the time. Mahajan and others pre-trained CNNs on 3.5 billion Instagram pictures. Noisy Student learned from 300 million pictures without labels. Big Transfer (BiT) pre-trained very large ResNets on the two datasets that ViT will use. All three are CNNs made better by *more data*. ViT will use the same lever.

> [!TAKEAWAYS]
> - In language, larger Transformers with more text kept getting better. The paper asks whether pictures behave in the same way.
> - Attention compares every token with every token, so its table grows with $$n^2$$.
> - Over 50,176 pixels, one table has 2.5 billion weights, or 10 GB. Over 197 tokens it has 38,809, or 155 kB.
> - Others made attention cheaper with special patterns that run badly on chips. ViT keeps plain attention and makes the list shorter.

## Check yourself

<details><summary>ViT does not make attention cheaper. What does it do?</summary>

It makes the list shorter. The cost for $$n$$ tokens is still $$n^2$$. But a token is now a square of 256 pixels, so $$n$$ falls from 50,176 to 197.

</details>

<details><summary>Why was "theoretically efficient" not good enough?</summary>

A pattern can need few multiplications on paper and still run slowly. Chips are fast on large, regular blocks of numbers. Hand-made patterns jump around in memory, so those models never grew large.

</details>

**Try it yourself.** With patches of 32×32 pixels, how many weights does one attention table need for a 224×224 picture? Include the [class] token.

<details><summary>Answer</summary>

$$224 / 32 = 7$$, so $$7 \times 7 = 49$$ patches and 50 tokens. The table has $$50^2 = 2{,}500$$ weights, about 15.5 times fewer than with patches of 16×16.

</details>

Next: others had put attention on pictures before. [What did they try, and what was new in ViT?](vit-attention-on-images-before-vit.md)

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [GPT-3](https://arxiv.org/abs/2005.14165) · [GShard](https://arxiv.org/abs/2006.16668) · [Big Transfer](https://arxiv.org/abs/1912.11370) · [vit_part1_math.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part1_math.py)

<!--PAGE
slug: vit-attention-on-images-before-vit
title: "Attention on Images Before ViT"
description: "Section 2 of the paper: local, sparse and axial attention, 2×2 patches, attention on top of a CNN, and a GPT that reads pixels. What each one gave up, and what was really new in ViT."
covers: "§2"
-->

A meeting of 10 people is easy: 100 pairs, and everybody can hear everybody. A meeting of 50,176 people, one for each pixel of a small photo, has 2.5 billion pairs. Before ViT, several teams had put attention on pictures, and each had to cut that number down. How did they do it, and what did each of them give up?

This page reads Section 2, the related work. At the end you can say what was old in ViT and what was new.

## Related work: attention on images before ViT {§2}

> [!PAPER] · §2
> [![The first paragraph of Section 2: Transformers were proposed by Vaswani et al. (2017) for machine translation and have since become the state of the art method in many NLP tasks. Large Transformer-based models are often pre-trained on large corpora and then fine-tuned: BERT uses a denoising self-supervised pre-training task, while the GPT line of work uses language modeling as its pre-training task](/img/papers/vit/p2-related-transformers.png)](/img/papers/vit/p2-related-transformers.png)
>
> **What it says:** Transformers "were proposed by Vaswani et al. (2017) for machine translation" and are now the standard in language. Big ones are pre-trained and then fine-tuned: BERT with "a denoising self-supervised pre-training task" (hide words, predict them), the GPT line with "language modeling" (predict the next word).
>
> **What it means:**
>
> Related Work opens with language, not pictures, because language is where the recipe comes from. A plain Transformer is pre-trained on a lot of data, then fine-tuned for each task. BERT and GPT play different games in pre-training: fill in hidden words, or guess the next one. (GPT also hides the later words from each word.)
>
> This is the recipe ViT wants to copy for images. The whole paper asks one question: does the recipe survive the move from words to pixels?

> [!PAPER] · §2
> [![The second paragraph of Section 2: naive application of self-attention to images would require that each pixel attends to every other pixel, with quadratic cost in the number of pixels. Parmar et al. applied self-attention only in local neighborhoods for each query pixel; such local blocks can completely replace convolutions (Hu, Ramachandran, Zhao); Sparse Transformers (Child et al.) employ scalable approximations; attention in blocks of varying sizes (Weissenborn) or only along individual axes (Ho, Wang); these require complex engineering to be implemented efficiently on hardware accelerators](/img/papers/vit/p2-related-approx.png)](/img/papers/vit/p2-related-approx.png)
>
> **What it says:** attention over pixels means "each pixel attends to every other pixel", which has "quadratic cost in the number of pixels" and "does not scale to realistic input sizes". So people approximated: attention "only in local neighborhoods for each query pixel" (Parmar et al., 2018), local attention blocks that "can completely replace convolutions" (Hu et al., 2019; Ramachandran et al., 2019; Zhao et al., 2020), "Sparse Transformers" (Child et al., 2019), attention "in blocks of varying sizes" (Weissenborn et al., 2019) or "only along individual axes" (Ho et al., 2019; Wang et al., 2020a). All of them work, but "require complex engineering to be implemented efficiently on hardware accelerators".
>
> **What it means:**
>
> Picture a meeting where every person must talk to every other person. With 10 people that is 100 talks; with 50,176 people (the pixels of a 224×224 picture) it is about 2.5 billion. Every method in this paragraph cuts the talks: neighbours only, rows and columns only, or fixed patterns.
>
> The last sentence is the real argument. Each shortcut is a custom attention pattern, and custom patterns need custom code to run fast on GPUs and TPUs. ViT solves the problem another way. It does not make attention cheaper; it makes the sequence shorter (196 patches instead of 50,176 pixels), so plain attention is affordable.

> [!DEFINITION] Global and local
> A **global** step lets every position see every other position at once, as plain attention does. A **local** step lets each position see only a neighbourhood, as a convolution does. Global is freer. Local is cheaper, and it assumes that near things matter most.

> [!DEFINITION] Sparse and axial attention
> In **sparse** attention, each token looks at a chosen subset of the tokens, by a fixed pattern. **Axial** attention is the version for grids. A pixel looks along its row, and in the next layer along its column. Two cheap passes cover the whole picture.

How much does each pattern save? Take a grid of 64×64 = 4,096 tokens:

| Pattern | Each token looks at | Pairs in all |
|---|---|---|
| all tokens | 4,096 | 16,777,216 |
| its row, then its column | 64 + 64 = 128 | 524,288 |
| a window of 7×7 around it | 49 | about 200,000 |

The savings are large. The price is a pattern that somebody must design, and write special code for.

Two of these ideas are worth seeing in their own papers. First the Image Transformer, which went local:

> [!PAPER] Parmar et al. (2018), Image Transformer · Abstract
> [![The abstract of the Image Transformer: by restricting the self-attention mechanism to attend to local neighborhoods we significantly increase the size of images the model can process in practice, despite maintaining significantly larger receptive fields per layer than typical convolutional neural networks](/img/papers/vit/p2-ext-parmar.png)](/img/papers/vit/p2-ext-parmar.png)
>
> **What it says:** "By restricting the self-attention mechanism to attend to local neighborhoods we significantly increase the size of images the model can process in practice", while still seeing more than a convolution does.
>
> **What it means:**
>
> The Image Transformer is the paper that ViT cites for "self-attention only in local neighborhoods". Its goal was different: it generated images pixel by pixel, and did not classify them.
>
> Its abstract shows the trade that every method in the paragraph makes. Give up global attention, and you can afford larger images. ViT makes the opposite trade: it keeps global attention and gives up single pixels as tokens.

And here are the patterns of the Sparse Transformer:

> [!PAPER] Child et al. (2019), Generating Long Sequences with Sparse Transformers · Figure 3
> [![Figure 3 of the Sparse Transformer paper: three connectivity patterns for a 6 by 6 image. (a) full attention of a standard Transformer, (b) strided sparse attention where a position attends to its row and to every k-th position, (c) fixed sparse attention where positions attend within blocks and to summary positions; the bottom row shows each pattern as a connectivity matrix](/img/papers/vit/p2-ext-child-fig3.png)](/img/papers/vit/p2-ext-child-fig3.png)
>
> **What it says:** in (a) every output can see every input (the full lower triangle of the matrix). In (b) and (c) only the coloured cells are computed: a row, a column stride, a block. The patterns are chosen so that a few layers together still connect everything.
>
> **What it means:**
>
> The figure compares full attention with "two 2d factorized attention schemes" on a tiny 6×6 image. Each grid in the bottom row is an attention matrix: a coloured cell means "this output may look at this input".
>
> These pictures make "scalable approximations to global self-attention" concrete. It means deleting most cells of the attention matrix by hand, with a pattern that a person designs. ViT deletes nothing. Its matrix is a full square of 197×197, without even the empty upper half of (a).

## The closest relative: patches of 2×2

> [!PAPER] · §2
> [![The third paragraph of Section 2: most related to ours is the model of Cordonnier et al. (2020), which extracts patches of size 2 by 2 from the input image and applies full self-attention on top. This model is very similar to ViT, but our work goes further to demonstrate that large scale pre-training makes vanilla transformers competitive with state-of-the-art CNNs. Cordonnier et al. use a small patch size of 2 by 2 pixels, which makes the model applicable only to small-resolution images](/img/papers/vit/p2-related-cordonnier.png)](/img/papers/vit/p2-related-cordonnier.png)
>
> **What it says:** Cordonnier et al. (2020) "extracts patches of size 2 × 2 from the input image and applies full self-attention on top". "This model is very similar to ViT." The differences the authors claim: ViT shows that "large scale pre-training makes vanilla transformers competitive with (or even better than) state-of-the-art CNNs", and 2×2 patches make the earlier model "applicable only to small-resolution images", while 16×16 patches handle "medium-resolution images as well".
>
> **What it means:**
>
> This is the honest answer to "was the idea new?". No: cutting a picture into patches and running full attention on top already existed.
>
> What was new is the scale, of both the patches and the data. Patches of 2×2 pixels keep the sequence long, so the earlier model could only handle small pictures. Patches of 16×16 make medium-sized pictures affordable, and huge pre-training sets make the plain Transformer competitive. The result that followed is the real contribution.

The Cordonnier paper is about another question. It proves that attention *can* do what a convolution does. Its 2×2 step is a detail of the experiments:

> [!PAPER] Cordonnier, Loukas and Jaggi (2020), On the Relationship between Self-Attention and Convolutional Layers · Abstract
> [![The abstract of Cordonnier et al.: this work provides evidence that attention layers can perform convolution and indeed they often learn to do so in practice. Specifically, we prove that a multi-head self-attention layer with sufficient number of heads is at least as expressive as any convolutional layer](/img/papers/vit/p2-ext-cordonnier-abs.png)](/img/papers/vit/p2-ext-cordonnier-abs.png)
> [![The experimental setup of Cordonnier et al.: in all experiments, we use a 2 by 2 invertible down-sampling on the input to reduce the size of the image, since the attention coefficient tensors scale quadratically with the size of the input image and full attention cannot be applied to bigger images](/img/papers/vit/p2-ext-cordonnier-2x2.png)](/img/papers/vit/p2-ext-cordonnier-2x2.png)
>
> **What it says:** they "prove that a multi-head self-attention layer with sufficient number of heads is at least as expressive as any convolutional layer". In the experiments "we use a 2 × 2 invertible down-sampling on the input", because the attention tensors "scale quadratically with the size of the input image" and "full attention cannot be applied to bigger images".
>
> **What it means:**
>
> The two crops come from the abstract and from the experiments on CIFAR-10, whose pictures are only 32×32 pixels. The 2×2 groups of the experiments are the "patches" that the ViT paper refers to.
>
> Count the tokens. A 32×32 picture in 2×2 groups gives 256 tokens. A 224×224 picture would give 12,544, far too many for full attention. ViT's 16×16 patches give 196 at 224×224. It is the same idea with patches eight times as wide. It also serves a different question: what attention *can* do, against what it does at scale.

## Attention on top of a CNN

> [!PAPER] · §2
> [![The fourth paragraph of Section 2: there has also been a lot of interest in combining convolutional neural networks with forms of self-attention, by augmenting feature maps for image classification (Bello et al.) or by further processing the output of a CNN using self-attention, for object detection (Hu et al., Carion et al.), video processing (Wang et al., Sun et al.), image classification (Wu et al.), unsupervised object discovery (Locatello et al.) or unified text-vision tasks (Chen et al., Lu et al., Li et al.)](/img/papers/vit/p2-related-cnn-attn.png)](/img/papers/vit/p2-related-cnn-attn.png)
>
> **What it says:** people have combined CNNs "with forms of self-attention", either "by augmenting feature maps" inside the CNN (Bello et al., 2019) or "by further processing the output of a CNN using self-attention". The second kind covers object detection (relation networks; DETR), video (non-local networks; VideoBERT), classification (Visual Transformers), object discovery (slot attention) and joint text-and-image models (UNITER, ViLBERT, VisualBERT).
>
> **What it means:**
>
> In all these models the CNN does the seeing and attention does the reasoning on top. Attention is an add-on to the CNN, not a replacement for it.
>
> ViT's "hybrid" model, defined at the end of Section 3.1, is exactly this kind of design. The paper builds it so that it can test the add-on design against the pure Transformer, with everything else the same.

> [!DEFINITION] Feature map
> The output of a convolutional layer: a grid of places, each holding a vector. A ResNet can turn a 224×224×3 picture into a 14×14×1024 feature map. That is 196 places with 1,024 numbers each.

## A GPT that reads pixels

> [!PAPER] · §2
> [![The fifth paragraph of Section 2: another recent related model is image GPT (iGPT), which applies Transformers to image pixels after reducing image resolution and color space. The model is trained in an unsupervised fashion as a generative model, and the resulting representation can then be fine-tuned or probed linearly for classification performance, achieving a maximal accuracy of 72% on ImageNet](/img/papers/vit/p2-related-igpt.png)](/img/papers/vit/p2-related-igpt.png)
>
> **What it says:** iGPT "applies Transformers to image pixels after reducing image resolution and color space". It is trained "as a generative model" (predict the next pixel), and its representation "can then be fine-tuned or probed linearly", reaching "a maximal accuracy of 72% on ImageNet".
>
> **What it means:**
>
> iGPT ran a large Transformer on pixels, and then tested it on classification. It shows the other way to shorten the sequence. It shrinks the picture (to 32×32 or 64×64) and squashes the colours into 512 values, so that one pixel is one token.
>
> It reached 72% on ImageNet. The best CNNs had 85% to 88%, but they learned with labels or extra pictures. So the lost detail is only one possible reason for the gap. ViT keeps the resolution and shortens the sequence by cutting it into patches.

> [!DEFINITION] Generative model and linear probe
> A **generative** model is trained to produce the data itself, such as the next pixel after the ones before. No labels are needed. A **linear probe** then tests what it has learned. Freeze the model, and train only one linear layer on its output vectors.

## More pictures, not a new layer

> [!PAPER] · §2
> [![The last paragraph of Section 2: our work adds to the increasing collection of papers that explore image recognition at larger scales than the standard ImageNet dataset. Additional data sources allow state-of-the-art results (Mahajan et al., Touvron et al., Xie et al.). Sun et al. (2017) study how CNN performance scales with dataset size, and Kolesnikov et al. (2020) and Djolonga et al. (2020) explore CNN transfer learning from ImageNet-21k and JFT-300M. We focus on these two latter datasets as well, but train Transformers instead of ResNet-based models](/img/papers/vit/p2-related-scale.png)](/img/papers/vit/p2-related-scale.png)
>
> **What it says:** the paper "adds to the increasing collection of papers that explore image recognition at larger scales than the standard ImageNet dataset": Mahajan et al. (2018, Instagram hashtags), Touvron et al. (2019), Xie et al. (2020, Noisy Student). Sun et al. (2017) studied "how CNN performance scales with dataset size"; Kolesnikov et al. (2020, Big Transfer) and Djolonga et al. (2020) studied transfer from "ImageNet-21k and JFT-300M". ViT uses "these two latter datasets as well, but train[s] Transformers instead of ResNet-based models".
>
> **What it means:**
>
> The closing paragraph places ViT in the "more data" line of work, not in the "new attention" line. Its idea is not a clever new layer. Its idea is a plain design fed with far more pictures.
>
> This tells you how to read [the results](part-4-results.md). The comparison that matters to the authors is with Big Transfer, ResNets by several of the same authors, trained on the same pictures. So the data is not the reason for a difference. The design may be, but the optimizer and the training schedule differ too. [The scaling study](part-5-scaling-and-inside-vit.md) uses one recipe for all.

{{FIG:p2_related_map|The related work on one map. Five earlier ways of putting attention on images, each a different answer to the quadratic cost: local attention, sparse and axial patterns, 2×2 patches with full attention, attention bolted on to a CNN, and iGPT on shrunken pixels. ViT, below, keeps full attention and the standard encoder, uses 16×16 patches, and joins the large-data line of work.}}

> [!TAKEAWAYS]
> - Attention over pixels is too expensive. Local, sparse and axial attention cut the *pairs*. iGPT shrank the *picture*.
> - ViT cuts the *list*: 196 patches in place of 50,176 pixels. Attention itself stays complete.
> - Patches with full attention existed before, in Cordonnier et al. (2020), with 2×2 pixels and small pictures.
> - New in ViT are the scale of the patches and the scale of the data. The layers are not new.
> - The comparison to watch is with Big Transfer: several of the same authors, the same data, and ResNets in place of Transformers.

## Check yourself

<details><summary>Was ViT the first model that cut a picture into patches for attention?</summary>

No, and the paper says so. Cordonnier et al. (2020) used patches of 2×2 pixels with full attention. Such small patches keep the list long, so it worked only for small pictures. ViT used 16×16 patches and far more training data.

</details>

<details><summary>What did iGPT give up to fit a picture into a Transformer?</summary>

Detail. It made the picture smaller and reduced the colours, so that each pixel could be one token. It reached at most 72% on ImageNet.

</details>

**Try it yourself.** How many tokens does a 224×224 picture give with patches of 2×2, and how many pairs is that?

<details><summary>Answer</summary>

$$112 \times 112 = 12{,}544$$ tokens, and $$12{,}544^2 \approx 157$$ million pairs in each attention table. With patches of 16×16 it is 196 tokens and 38,416 pairs.

</details>

Next: a CNN starts with knowledge about pictures, and ViT does not. [What is that knowledge, and when does it stop helping?](vit-inductive-bias.md)

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [Image Transformer](https://arxiv.org/abs/1802.05751) · [Sparse Transformers](https://arxiv.org/abs/1904.10509) · [Cordonnier et al.](https://arxiv.org/abs/1911.03584) · [Big Transfer](https://arxiv.org/abs/1912.11370)

<!--PAGE
slug: vit-inductive-bias
title: "What a CNN Knows Before Training"
description: "Inductive bias, locality and translation equivariance, with an exact test on a small filter and on the real ViT-B/16. Then the sentence the paper is known for: large scale training trumps inductive bias."
covers: "§1 (last paragraphs), part of §4.3, Table 5"
-->

Two students take the same test. One gets a sheet with rules before the lessons. The other gets only examples. With ten examples, the one with the rules wins. What happens with ten million?

A convolutional network is the first student. Its design already holds two rules about pictures. ViT is the second. This page shows the two rules, tests them on real models, and reads the numbers that show when the rules stop helping.

## Mid-sized data, and the inductive-bias explanation {§1}

> [!PAPER] · §1
> [![The fourth paragraph of the ViT introduction, first part: when trained on mid-sized datasets such as ImageNet without strong regularization, these models yield modest accuracies of a few percentage points below ResNets of comparable size. This seemingly discouraging outcome may be expected: Transformers lack some of the inductive biases](/img/papers/vit/p1-intro-midsize.png)](/img/papers/vit/p1-intro-midsize.png)
> [![The paragraph continues on page 2: inherent to CNNs, such as translation equivariance and locality, and therefore do not generalize well when trained on insufficient amounts of data](/img/papers/vit/p1-intro-midsize2.png)](/img/papers/vit/p1-intro-midsize2.png)
>
> **What it says:** trained on "mid-sized datasets such as ImageNet without strong regularization", ViT models reach "modest accuracies of a few percentage points below ResNets of comparable size". The authors call this "seemingly discouraging" but expected: "Transformers lack some of the inductive biases inherent to CNNs, such as translation equivariance and locality, and therefore do not generalize well when trained on insufficient amounts of data."
>
> **What it means:**
>
> This is the first honest result of the paper, and it is a loss. On ImageNet alone, with no strong tricks against memorising, ViT is a few points worse than a ResNet of the same size.
>
> The authors expected it, and their reason is the centre of the paper. A CNN comes with built-in assumptions about pictures; a Transformer does not. Think of two students: one gets a summary sheet before the test, the other must work everything out from examples. With few examples, the summary sheet wins. With many examples, the story changes.

Four words in this passage come back on almost every page of this series.

> [!DEFINITION] Regularization
> Any method that stops a model from learning its training pictures by heart. Examples: drop parts of the network at random (dropout), shrink the weights (weight decay), or distort the pictures. "Without strong regularization" means that little of this was used here.

> [!DEFINITION] Inductive bias
> What a design assumes about the data before it sees any. A CNN assumes that near pixels belong together, and that an object looks the same wherever it is. This helps it learn from few examples. It also limits what it can learn.

> [!DEFINITION] Locality
> The assumption that what matters for a pixel is mostly its neighbours. With a 3×3 filter, each output depends on 9 pixels and nothing else. Far parts of the picture meet only after many layers. In ViT, all patches can meet in layer 1.

> [!DEFINITION] Translation equivariance
> "Translation" means a shift. A step is **equivariant** if a shifted input gives the same output, shifted by the same amount. If the cat moves 2 pixels to the right, the "cat features" move 2 pixels too. **Invariance** is something else: the output does not change at all.

A classifier should be invariant: a cat is a cat wherever it sits. The layers inside a CNN are equivariant. A last step averages over all places and turns one into the other.

### The two properties as formulas

A picture is a function $$x[i, j]$$ of its row $$i$$ and its column $$j$$. A 3×3 filter $$w$$ computes:

$$
(x * w)[i, j] = \sum_{u=0}^{2} \sum_{v=0}^{2} w[u, v] \, x[i + u, \, j + v]
$$

For each place $$(i, j)$$, take the 9 pixels from that place on, multiply each by its weight, and add. The weights $$w[u, v]$$ are the same at every place. Now let $$T_t$$ be the shift by $$t$$ pixels to the right:

$$
(T_{t}\, x)[i, j] = x[i, \, j - t]
$$

The value that stood at column $$j - t$$ now stands at column $$j$$. With it, the two properties of a step $$f$$ are:

$$
\text{equivariance:}\quad f(T_{t}\, x) = T_{t}\, f(x)
\qquad\qquad
\text{invariance:}\quad f(T_{t}\, x) = f(x)
$$

Equivariant: shift and then filter, or filter and then shift, and you get the same. Why does a convolution have this property? Put the shifted picture into the sum:

$$
\sum_{u,v} w[u, v]\,(T_t\,x)[i + u,\ j + v] = \sum_{u,v} w[u, v]\, x[i + u,\ (j - t) + v] = (x * w)[i,\ j - t]
$$

The right side is the old output, $$t$$ columns further left. That is the shifted output. The step works because $$w$$ does not depend on $$j$$.

### A test with real numbers

We draw a bright 5×5 square on a dark 12×12 picture. Then we apply a filter that finds vertical edges, shift the picture by 2 pixels, and apply it again:

```python
img = torch.zeros(1, 1, 12, 12)
img[0, 0, 3:8, 2:7] = 1.0                                           # a bright 5 x 5 square at rows 3..7, columns 2..6
k = torch.tensor([[-1., 0., 1.], [-2., 0., 2.], [-1., 0., 1.]]).view(1, 1, 3, 3)   # a 3 x 3 vertical-edge filter (Sobel)
shift = 2
shifted = torch.zeros_like(img)
shifted[..., shift:] = img[..., :-shift]                             # the same square, 2 pixels to the right
out = Fn.conv2d(img, k)                                              # 10 x 10 output (no padding)
out_s = Fn.conv2d(shifted, k)
diff = (out_s[..., shift:] - out[..., :-shift]).abs().max().item()   # move the second output back by 2 and compare
```

```text
    toy image (12, 12), bright square at rows 3-7, columns 2-6; filter (3, 3) (vertical edges)
    filter weights: [[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]
    output (10, 10); strongest response in the original at column 0, in the shifted at column 2
    max |shifted output moved back by 2 - original output| = 0.0
    row 5 of the output, original:    4    4    0    0    0   -4   -4    0    0    0
    row 5 of the output, shifted:     0    0    4    4    0    0    0   -4   -4    0
    the same filter weights (9 numbers) are used at every one of the 100 output positions (weight sharing)
```

Read the two printed rows. The filter gives +4 at the left edge of the square and −4 at the right edge. One +4 by hand: the filter's right column covers bright pixels and its left column dark ones, so $$1 \cdot 1 + 2 \cdot 1 + 1 \cdot 1 = 4$$.

In the shifted picture the same values come back, two columns to the right. Move them back, and the largest difference is exactly 0.0. The feature moved with the object, and nothing else changed.

{{FIG:p1_equivariance|Translation equivariance made concrete. Left pair: the toy picture and the edge filter's output, which marks the square's left edge (positive) and right edge (negative). Right pair: the same picture moved 2 pixels to the right, and the output, which has moved by exactly 2 pixels and is otherwise identical. The maximum difference after shifting back is 0.0.}}

This is why a CNN needs fewer examples. A cat in the top left corner teaches the same filters as a cat in the bottom right.

### Patch tokens are not shift-equivariant

ViT cuts the picture along a fixed grid of 16 pixels. Shift the picture by 5 pixels, and every patch holds a new mix of pixels. Shift it by 16, and each patch moves, whole, to the next place. We measured this on a [photo of two cats](vit-one-picture.md) and the real patch layer of ViT-B/16. To compare two vectors we use the cosine:

$$
\cos(\mathbf{a}, \mathbf{b}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\lVert \mathbf{a} \rVert \, \lVert \mathbf{b} \rVert}
$$

The top is the dot product, and the bottom divides by the two lengths. The cosine is 1 for the same direction, 0 for unrelated ones, and below 0 for opposite ones. For $$(1, 0)$$ and $$(1, 1)$$ it is $$1 / (1 \cdot \sqrt{2}) = 0.707$$.

For a shift of 16 pixels we first move the grid of tokens back by one place. For smaller shifts there is no whole place to move:

```python
embed = vit.vit.embeddings.patch_embeddings                          # one 16 x 16 convolution with stride 16 = the linear patch projection
with torch.no_grad():
    ek = embed(shift_right(x, k))[0].view(14, 14, -1)
back = k // P                                                    # whole patches the picture moved
a, b = grid[:, :14 - back], ek[:, back:]                        # compare patch (i, j) of the original with patch (i, j + back) of the shifted
cos = Fn.cosine_similarity(a.reshape(-1, 768), b.reshape(-1, 768), dim=-1)
```

```text
     shift k  grid moved back  mean cosine  min cosine   ViT-B/16 top-1             ResNet-50 top-1
           0                0        1.000       1.000   Egyptian cat 0.937         tiger cat 0.942
           1                0        0.935       0.643   Egyptian cat 0.888         tiger cat 0.939
           4                0        0.649      -0.219   Egyptian cat 0.861         tiger cat 0.847
           8                0        0.507      -0.353   Egyptian cat 0.939         tiger cat 0.826
          12                0        0.457      -0.446   Egyptian cat 0.847         tiger cat 0.607
          16                1        1.000       1.000   Egyptian cat 0.908         tiger cat 0.737
    for k = 16 compared at the SAME grid position (no moving back): mean cosine = 0.428  (each slot now holds its left neighbour)
```

{{FIG:p1_shift|What a shift does to ViT's patch tokens, and to both models' answers. Green: the mean cosine similarity between the original and shifted patch vectors falls from 1.000 to 0.457 as the shift grows to 12 pixels, then jumps back to 1.000 at 16 pixels, when whole patches move one slot. Blue and orange: the probability of each model's top class moves around but the class never changes.}}

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vt_shift"></div><figcaption>The frame of patches stays, and the picture slides under it. Move it by 4 or 12 pixels: every patch gets a new mix of pixels. Move it by 16: the pink frame finds its old pixels again, one place further on.</figcaption></figure>

Two lessons:

- **The patch tokens are not equivariant.** A shift of 1 pixel, which no person would see, brings the average cosine down to 0.935, and the worst one to 0.643. At 12 pixels the average is 0.457. Only a shift of one whole patch gives 1.000 again.
- **ViT still gives the same answer.** At every shift it says "Egyptian cat", with a probability between 0.847 and 0.939. The patch layer does not guarantee that. Training probably taught it, but one picture cannot prove it.

ResNet-50 also keeps its answer, but its probability falls to 0.607 at 12 pixels. A whole ResNet is only roughly equivariant, because it skips pixels on its way to smaller grids. Our shift also fills the free strip by repeating the edge, which adds a small false band.

## Large scale training trumps inductive bias {§1}

> [!PAPER] · §1
> [![The fifth paragraph of the ViT introduction: however, the picture changes if the models are trained on larger datasets (14M-300M images). We find that large scale training trumps inductive bias. Our Vision Transformer (ViT) attains excellent results when pre-trained at sufficient scale and transferred to tasks with fewer datapoints. When pre-trained on the public ImageNet-21k dataset or the in-house JFT-300M dataset, ViT approaches or beats state of the art on multiple image recognition benchmarks. In particular, the best model reaches the accuracy of 88.55% on ImageNet, 90.72% on ImageNet-ReaL, 94.55% on CIFAR-100, and 77.63% on the VTAB suite of 19 tasks](/img/papers/vit/p1-intro-scale.png)](/img/papers/vit/p1-intro-scale.png)
>
> **What it says:** "the picture changes if the models are trained on larger datasets (14M-300M images). We find that large scale training trumps inductive bias." Pre-trained on "the public ImageNet-21k dataset or the in-house JFT-300M dataset", ViT "approaches or beats state of the art on multiple image recognition benchmarks". The best model reaches "88.55% on ImageNet, 90.72% on ImageNet-ReaL, 94.55% on CIFAR-100, and 77.63% on the VTAB suite of 19 tasks".
>
> **What it means:**
>
> This is the turn of the story. "Large scale training trumps inductive bias" is the sentence the paper is remembered for.
>
> Go back to the two students. The one with the summary sheet starts faster, but the sheet also limits them: it holds only the rules a teacher thought of. Give the other student millions of examples, and they can learn better rules than the sheet holds. With enough data, the model with fewer built-in assumptions wins.

> [!DEFINITION] ImageNet-21k and JFT-300M
> **ImageNet-21k** is the full ImageNet collection: about 14 million pictures in about 21,000 classes. It is public. **JFT-300M** is Google's own set of about 303 million pictures in about 18,000 classes, with noisy labels. It is not public.

{{FIG:p1_data_sketch|A sketch of the paper's claim. With little pre-training data, a convolutional network's built-in assumptions help, and it beats ViT. With a lot of data, ViT learns those assumptions, and more, from the pictures themselves, and overtakes. This is a drawing of the idea, not measured data; the measured numbers follow.}}

The evidence comes in Section 4.3 of the paper. Two sentences from it are worth seeing now:

> [!PAPER] · §4.3
> [![A passage from Section 4.3: first, we pre-train ViT models on datasets of increasing size: ImageNet, ImageNet-21k, and JFT-300M. When pre-trained on the smallest dataset, ImageNet, ViT-Large models underperform compared to ViT-Base models](/img/papers/vit/p1-sec43-small.png)](/img/papers/vit/p1-sec43-small.png)
> [![A sentence from Section 4.3 on page 7: the BiT CNNs outperform ViT on ImageNet, but with the larger datasets, ViT overtakes](/img/papers/vit/p1-sec43-overtake.png)](/img/papers/vit/p1-sec43-overtake.png)
>
> **What it says:** ViT models were pre-trained "on datasets of increasing size: ImageNet, ImageNet-21k, and JFT-300M". On the smallest, "ViT-Large models underperform compared to ViT-Base models". And: "The BiT CNNs outperform ViT on ImageNet, but with the larger datasets, ViT overtakes."
>
> **What it means:**
>
> These sentences come from Section 4.3, "Pre-training Data Requirements", the experiment that tests the claim of the introduction. They report two crossovers. Only the second compares a CNN with a Transformer.
>
> First, a bigger Transformer is worse than a smaller one on small data. More freedom means more ways to learn the wrong thing from too few pictures. Second, a CNN beats the Transformer on small data and loses on large data. Its built-in assumptions help while data is short, and hold it back once there is plenty.

> [!PAPER] · Table 5
> [![Table 5 of the ViT paper: top-1 accuracy of ViT-B/16, ViT-B/32, ViT-L/16, ViT-L/32 and ViT-H/14 on CIFAR-10, CIFAR-100, ImageNet, ImageNet ReaL, Oxford Flowers-102 and Oxford-IIIT Pets, after pre-training on ImageNet, ImageNet-21k or JFT-300M. The ImageNet rows are highlighted: 77.91, 73.38, 76.53, 71.16 after ImageNet pre-training; 83.97, 81.28, 85.15, 80.99, 85.13 after ImageNet-21k; 84.15, 80.73, 87.12, 84.37, 88.04 after JFT-300M](/img/papers/vit/p1-table5.png)](/img/papers/vit/p1-table5.png)
>
> **What it says:** on ImageNet, almost every model gets better as the pre-training set grows. (ViT-B/32 slips at the end, from 81.28 to 80.73.) B and L mean Base and Large, and 16 is the side of a patch. Read the highlighted ImageNet rows for ViT-B/16 and ViT-L/16: 77.91 and 76.53 after ImageNet, 83.97 and 85.15 after ImageNet-21k, 84.15 and 87.12 after JFT-300M.
>
> **What it means:**
>
> Table 5 sits in Appendix C and holds the numbers behind Figure 3 of the main text. All models here were fine-tuned on pictures of 384 pixels.
>
> Compare the two highlighted model rows. With 1.3 million pictures, the larger model (L/16) is *worse* than the smaller one (B/16). With 14 million or 303 million pictures, it is *better*. So a bigger model needs more data before its size pays. This compares two ViTs, so it does not test inductive bias itself. That test is ViT against the CNNs.

{{FIG:p1_table5|The ImageNet rows of Table 5 for ViT-B/16 and ViT-L/16, against the size of the pre-training set on a log scale. With 1.3 million pictures the smaller model wins (77.91 against 76.53). With 14 million the larger model is ahead (85.15 against 83.97), and with 303 million it is far ahead (87.12 against 84.15).}}

A model that loses at 1.3 million pictures is 2.97 points ahead at 303 million. (Part of that is longer training: 14 passes over the pictures against 7. With 7 each, the lead is 2.15.) [How Much Data Does ViT Need?](vit-how-much-data.md) reads the whole experiment.

Now the four numbers of the introduction. They belong to the largest model, ViT-H/14, with 632 million parameters and patches of 14 pixels, pre-trained on JFT-300M:

| Benchmark | What it tests | ViT-H/14 |
|---|---|---|
| ImageNet | photos in 1,000 classes | 88.55% |
| ImageNet-ReaL | the same photos with corrected labels | 90.72% |
| CIFAR-100 | tiny 32×32 pictures in 100 classes | 94.55% |
| VTAB | the average of 19 tasks with 1,000 training examples each | 77.63% |

{{FIG:p1_headline|The four headline results of the introduction: 88.55% top-1 on ImageNet, 90.72% on ImageNet-ReaL (ImageNet with cleaner labels), 94.55% on CIFAR-100 and 77.63% averaged over the 19 tasks of VTAB. All from ViT-H/14 pre-trained on JFT-300M.}}

> [!TAKEAWAYS]
> - An inductive bias is what a design assumes before training. A CNN assumes locality and translation equivariance.
> - A convolution is exactly equivariant: our shifted output differed by 0.0.
> - ViT's patch tokens are not. A shift of 12 pixels brought their mean cosine down to 0.457. The final answer still stayed the same on this picture.
> - On ImageNet alone ViT is a few points below ResNets. With 14 million to 300 million pictures it catches up and passes them.
> - ViT-L/16 against ViT-B/16 on ImageNet: 76.53 against 77.91 with little data, 87.12 against 84.15 with JFT-300M.

## Check yourself

<details><summary>What is the difference between equivariant and invariant?</summary>

Shift the cat by 2 pixels. An equivariant step gives the same features, 2 pixels further on. An invariant step gives exactly the same output as before. The layers of a CNN are (roughly) equivariant, and its final answer should be invariant.

</details>

<details><summary>Why can a built-in rule become a disadvantage?</summary>

It limits what the model can learn. A 3×3 filter cannot connect two far corners in one step, even when that would help. With few pictures the rule saves work. With many pictures the model can learn better rules by itself.

</details>

**Try it yourself.** Is "take the largest value of the whole picture" equivariant or invariant to shifts, as long as nothing leaves the picture?

<details><summary>Answer</summary>

Invariant. The largest value is the same wherever it stands, so $$f(T_t\,x) = f(x)$$.

</details>

Next: we open the model and follow a picture [from pixels to tokens](part-2-the-model.md).

## The paper and the code

[The paper](https://arxiv.org/abs/2010.11929) · [JFT-300M](https://arxiv.org/abs/1707.02968) · [ImageNet-ReaL](https://arxiv.org/abs/2006.07159) · [VTAB](https://arxiv.org/abs/1910.04867) · [vit_part1_math.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vit/vit_part1_math.py)

<figure><img src="/img/papers/vit/part1_math-run.png" alt="Terminal output of vit_part1_math.py: the table of attention weights for pixels versus patches, the toy convolution equivariance check with a maximum difference of 0.0, and the patch-shift table with mean cosine similarities and both models' top-1 classes for shifts of 0, 1, 4, 8, 12 and 16 pixels" loading="lazy" /><figcaption>The real output of vit_part1_math.py.</figcaption></figure>

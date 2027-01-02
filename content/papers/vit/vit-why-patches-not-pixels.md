---
title: "Why Patches, Not Pixels"
description: "Language models grew and grew, and vision stayed with convolutions. The reason is a cost that grows with the square of the input: 10 GB for one attention table over pixels, 155 kB over patches."
part: 1.3
covers: "§1 (first two paragraphs)"
date: 2026-10-06
tags: [vit, vision-transformer, transformers, computer-vision]
---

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

<figure class="fig"><svg viewBox="0 0 760 244" role="img" aria-label="Parameter counts of the language Transformers the introduction points to, on a log scale: 213 million for the 2017 Transformer, 340 million for BERT-large, 175 billion for GPT-3 and 600 billion for GShard."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">parameters of NLP Transformers named in the first paragraph (log scale)</text><text class="t-tick" x="230.0" y="70.0" text-anchor="end">Transformer "big", 2017</text><g class="mark"><title>Transformer "big", 2017: 213,000,000 parameters</title><rect class="s2" x="240" y="54" width="34.5" height="24" rx="3"/></g><text class="t-val" x="280.5" y="70.0" text-anchor="start">213M</text><text class="t-tick" x="230.0" y="104.0" text-anchor="end">BERT-large, 2018</text><g class="mark"><title>BERT-large, 2018: 340,000,000 parameters</title><rect class="s2" x="240" y="88" width="55.8" height="24" rx="3"/></g><text class="t-val" x="301.8" y="104.0" text-anchor="start">340M</text><text class="t-tick" x="230.0" y="138.0" text-anchor="end">GPT-3, 2020</text><g class="mark"><title>GPT-3, 2020: 175,000,000,000 parameters</title><rect class="s2" x="240" y="122" width="340.5" height="24" rx="3"/></g><text class="t-val" x="586.5" y="138.0" text-anchor="start">175B</text><text class="t-tick" x="230.0" y="172.0" text-anchor="end">GShard, 2020</text><g class="mark"><title>GShard, 2020: 600,000,000,000 parameters</title><rect class="s2" x="240" y="156" width="396.7" height="24" rx="3"/></g><text class="t-val" x="642.7" y="172.0" text-anchor="start">600B</text><line class="grid" x1="240.0" y1="46.0" x2="240.0" y2="186.0"/><text class="t-muted" x="240.0" y="202.0" text-anchor="middle">100M</text><line class="grid" x1="345.0" y1="46.0" x2="345.0" y2="186.0"/><text class="t-muted" x="345.0" y="202.0" text-anchor="middle">1B</text><line class="grid" x1="450.0" y1="46.0" x2="450.0" y2="186.0"/><text class="t-muted" x="450.0" y="202.0" text-anchor="middle">10B</text><line class="grid" x1="555.0" y1="46.0" x2="555.0" y2="186.0"/><text class="t-muted" x="555.0" y="202.0" text-anchor="middle">100B</text><line class="grid" x1="660.0" y1="46.0" x2="660.0" y2="186.0"/><text class="t-muted" x="660.0" y="202.0" text-anchor="middle">1T</text><text class="t-muted" x="20.0" y="228.0" text-anchor="start">ViT-B/16 has 86M parameters, ViT-L/16 307M, ViT-H/14 632M: the sizes of BERT, not of GPT-3</text></svg><figcaption>How big the language Transformers in that paragraph are, on a log scale: 213 million parameters for the 2017 Transformer's large version, 340 million for BERT-large, 175 billion for GPT-3 and 600 billion for GShard. The ViT models of this paper (86 million to 632 million) are BERT-sized, not GPT-3-sized.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 330" role="img" aria-label="The three earlier ways of using attention in vision (attention added on top of a CNN, attention replacing some CNN layers, and pure local attention with special patterns) next to ViT, which is a standard Transformer with global attention over patch tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="105.0" y="26.0" text-anchor="middle">1. CNN + attention</text><text class="t-muted" x="105.0" y="46.0" text-anchor="middle">Non-local nets (2018)</text><text class="t-muted" x="105.0" y="62.0" text-anchor="middle">DETR (2020)</text><rect class="box-1" x="45.0" y="220.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="105.0" y="236.0" text-anchor="middle">conv layer</text><rect class="box-1" x="45.0" y="190.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="105.0" y="206.0" text-anchor="middle">conv layer</text><rect class="box-1" x="45.0" y="160.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="105.0" y="176.0" text-anchor="middle">conv layer</text><rect class="box-1" x="45.0" y="130.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="105.0" y="146.0" text-anchor="middle">conv layer</text><rect class="box-2" x="45.0" y="100.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="105.0" y="116.0" text-anchor="middle">attention on top</text><rect class="box" x="45.0" y="260.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="105.0" y="276.0" text-anchor="middle">pixels</text><line class="edge" x1="105.0" y1="258.0" x2="105.0" y2="248.0" marker-end="url(#ah)"/><text class="t-tick" x="105.0" y="310.0" text-anchor="middle">the CNN still does the work</text><text class="t-title" x="290.0" y="26.0" text-anchor="middle">2. attention inside a CNN</text><text class="t-muted" x="290.0" y="46.0" text-anchor="middle">Stand-alone (2019)</text><text class="t-muted" x="290.0" y="62.0" text-anchor="middle">Axial-DeepLab (2020)</text><rect class="box-1" x="230.0" y="220.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="290.0" y="236.0" text-anchor="middle">conv layer</text><rect class="box-2" x="230.0" y="190.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="290.0" y="206.0" text-anchor="middle">local attention</text><rect class="box-1" x="230.0" y="160.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="290.0" y="176.0" text-anchor="middle">conv layer</text><rect class="box-2" x="230.0" y="130.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="290.0" y="146.0" text-anchor="middle">local attention</text><rect class="box-1" x="230.0" y="100.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="290.0" y="116.0" text-anchor="middle">conv layer</text><rect class="box" x="230.0" y="260.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="290.0" y="276.0" text-anchor="middle">pixels</text><line class="edge" x1="290.0" y1="258.0" x2="290.0" y2="248.0" marker-end="url(#ah)"/><text class="t-tick" x="290.0" y="310.0" text-anchor="middle">the CNN skeleton stays</text><text class="t-title" x="475.0" y="26.0" text-anchor="middle">3. pure local attention</text><text class="t-muted" x="475.0" y="46.0" text-anchor="middle">"specialized attention</text><text class="t-muted" x="475.0" y="62.0" text-anchor="middle">patterns", hard on TPUs</text><rect class="box-2" x="415.0" y="220.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="475.0" y="236.0" text-anchor="middle">local attention</text><rect class="box-2" x="415.0" y="190.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="475.0" y="206.0" text-anchor="middle">local attention</text><rect class="box-2" x="415.0" y="160.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="475.0" y="176.0" text-anchor="middle">local attention</text><rect class="box-2" x="415.0" y="130.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="475.0" y="146.0" text-anchor="middle">local attention</text><rect class="box-2" x="415.0" y="100.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="475.0" y="116.0" text-anchor="middle">local attention</text><rect class="box" x="415.0" y="260.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="475.0" y="276.0" text-anchor="middle">pixels</text><line class="edge" x1="475.0" y1="258.0" x2="475.0" y2="248.0" marker-end="url(#ah)"/><text class="t-tick" x="475.0" y="310.0" text-anchor="middle">efficient in theory, slow in practice</text><text class="t-on" x="660.0" y="26.0" text-anchor="middle">ViT: a standard Transformer</text><text class="t-muted" x="660.0" y="46.0" text-anchor="middle">global attention,</text><text class="t-muted" x="660.0" y="62.0" text-anchor="middle">patches as tokens</text><rect class="box-on" x="600.0" y="220.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="660.0" y="236.0" text-anchor="middle">Transformer layer</text><rect class="box-on" x="600.0" y="190.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="660.0" y="206.0" text-anchor="middle">Transformer layer</text><rect class="box-on" x="600.0" y="160.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="660.0" y="176.0" text-anchor="middle">Transformer layer</text><rect class="box-on" x="600.0" y="130.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="660.0" y="146.0" text-anchor="middle">Transformer layer</text><rect class="box-on" x="600.0" y="100.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="660.0" y="116.0" text-anchor="middle">Transformer layer</text><rect class="box" x="600.0" y="260.0" width="120.0" height="24.0" rx="5"/><text class="t-tick" x="660.0" y="276.0" text-anchor="middle">16 × 16 patches</text><line class="edge" x1="660.0" y1="258.0" x2="660.0" y2="248.0" marker-end="url(#ah)"/><text class="t-tick" x="660.0" y="310.0" text-anchor="middle">"fewest possible modifications"</text></svg><figcaption>The three earlier ways of using attention in vision, next to ViT. (1) A CNN does the work and attention is added on top (Non-local networks, DETR). (2) Some CNN layers are swapped for local attention, but the CNN skeleton stays (stand-alone self-attention, Axial-DeepLab). (3) Every layer is local attention with a special pattern, efficient in theory but hard to run fast. ViT is a standard Transformer with global attention over patch tokens: the "fewest possible modifications".</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 268" role="img" aria-label="Attention weights per head per layer on a log scale: 2,500 for ViT-B/32, 38,809 for ViT-B/16, about one million for 32 by 32 CIFAR pixels and 2.5 billion (10 GB in float32) for the 50,176 pixels of a 224 by 224 image."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="38.0" text-anchor="start">attention weights per head per layer = n × n (log scale)</text><text class="t-tick" x="262.0" y="70.0" text-anchor="end">ViT-B/32 patches (7x7+1)</text><g class="mark"><title>ViT-B/32 patches (7x7+1): 2,500 weights</title><rect class="s3" x="270.0" y="54.0" width="18.1" height="22.0" rx="3"/></g><text class="t-val" x="294.1" y="70.0" text-anchor="start">2,500   (10.0 kB)</text><text class="t-tick" x="262.0" y="102.0" text-anchor="end">ViT-B/16 patches (14x14+1)</text><g class="mark"><title>ViT-B/16 patches (14x14+1): 38,809 weights</title><rect class="s3" x="270.0" y="86.0" width="72.2" height="22.0" rx="3"/></g><text class="t-val" x="348.2" y="102.0" text-anchor="start">38,809   (155.2 kB)</text><text class="t-tick" x="262.0" y="134.0" text-anchor="end">ViT-B/16 at 384 px (24x24+1)</text><g class="mark"><title>ViT-B/16 at 384 px (24x24+1): 332,929 weights</title><rect class="s3" x="270.0" y="118.0" width="114.6" height="22.0" rx="3"/></g><text class="t-val" x="390.6" y="134.0" text-anchor="start">332,929   (1.33 MB)</text><text class="t-tick" x="262.0" y="166.0" text-anchor="end">32 x 32 CIFAR pixels</text><g class="mark"><title>32 x 32 CIFAR pixels: 1,048,576 weights</title><rect class="s1" x="270.0" y="150.0" width="137.3" height="22.0" rx="3"/></g><text class="t-val" x="413.3" y="166.0" text-anchor="start">1,048,576   (4.19 MB)</text><text class="t-tick" x="262.0" y="198.0" text-anchor="end">224 x 224 ImageNet pixels</text><g class="mark"><title>224 x 224 ImageNet pixels: 2,517,630,976 weights</title><rect class="s1" x="270.0" y="182.0" width="290.9" height="22.0" rx="3"/></g><text class="t-val" x="566.9" y="198.0" text-anchor="start">2,517,630,976   (10.07 GB)</text><line class="grid" x1="270.0" y1="48.0" x2="270.0" y2="210.0"/><text class="t-muted" x="270.0" y="226.0" text-anchor="middle">10^3</text><line class="grid" x1="315.4" y1="48.0" x2="315.4" y2="210.0"/><text class="t-muted" x="315.4" y="226.0" text-anchor="middle">10^4</text><line class="grid" x1="360.9" y1="48.0" x2="360.9" y2="210.0"/><text class="t-muted" x="360.9" y="226.0" text-anchor="middle">10^5</text><line class="grid" x1="406.3" y1="48.0" x2="406.3" y2="210.0"/><text class="t-muted" x="406.3" y="226.0" text-anchor="middle">10^6</text><line class="grid" x1="451.8" y1="48.0" x2="451.8" y2="210.0"/><text class="t-muted" x="451.8" y="226.0" text-anchor="middle">10^7</text><line class="grid" x1="497.2" y1="48.0" x2="497.2" y2="210.0"/><text class="t-muted" x="497.2" y="226.0" text-anchor="middle">10^8</text><line class="grid" x1="542.7" y1="48.0" x2="542.7" y2="210.0"/><text class="t-muted" x="542.7" y="226.0" text-anchor="middle">10^9</text><text class="t-note" x="20.0" y="252.0" text-anchor="start">pixels of a 224 × 224 image: 254.7 × more tokens than ViT-B/16, so 64,872 × more attention weights</text></svg><figcaption>Attention weights per head per layer, on a log scale. Over the 50,176 pixels of a 224×224 picture, one attention table has 2.5 billion entries (10 GB in float32). Over ViT-B/16's 197 tokens it has 38,809 entries (155 kB). Even the 1,024 pixels of a tiny CIFAR picture need a million entries.</figcaption></figure>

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


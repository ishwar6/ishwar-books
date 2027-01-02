---
title: "Inside BERT: One Stack, Two Sizes"
description: "Section 3 of the BERT paper, line by line: the two steps, Figure 1, the stack of Transformer layers, what L, H and A mean, and why one blocked triangle makes a decoder out of an encoder."
part: 2
covers: "§3, Figure 1, footnotes 1 to 4"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

You download BERT. It is one file with 110 million numbers in it. The same file can sort reviews, find names and answer questions, after a short training for each. What is this thing made of, and why does one design fit all these jobs?

This page opens the box from the outside. It reads the first half of Section 3 of the paper: the two steps, the main picture, the stack of layers and the two sizes. Whatever can be checked, we check on the released model, `bert-base-uncased`.

BERT is made in two steps. In **pre-training**, the model learns from a huge amount of plain text, without labels. In **fine-tuning**, a copy of it is trained a little more, on labelled examples of one task. The paper says that the copies are "initialized with the same pre-trained parameters".

> [!DEFINITION] Initialized with
> The numbers a model starts from before training. "Initialized with the pre-trained parameters" means the copy starts as an exact clone of pre-trained BERT, not from random numbers.

> [!PAPER] · §3, Figure 1
> [![Figure 1 of the BERT paper. Left, pre-training: an unlabeled sentence A and B pair goes in as [CLS], the tokens of masked sentence A, [SEP], and the tokens of masked sentence B. BERT turns input embeddings E into outputs C and T; C feeds NSP and the T vectors feed Mask LM. Right, fine-tuning: the same BERT is copied for MNLI, NER and SQuAD; for SQuAD a question and a paragraph go in and start and end span outputs come out](/img/papers/bert/p2-figure1.png)](/img/papers/bert/p2-figure1.png)
>
> **What it says:** "Apart from output layers, the same architectures are used in both pre-training and fine-tuning." "During fine-tuning, all parameters are fine-tuned." `[CLS]` is added in front of every input, and `[SEP]` separates two pieces of text, such as a question and its answer.
>
> **What it means:**
>
> This one picture shows the whole system. The left side is the long general course; the right side is the short course for each task. The big box in the middle is the same on both sides.
>
> The question-answering example on the right is the paper's running example for Section 3. A question and a paragraph go in together, separated by `[SEP]`, and the model points at the answer in the paragraph.
>
> Learn to read this figure and the rest of the paper is easy to follow. Our list reads it from bottom to top.

How to read Figure 1, from bottom to top:

- **Bottom (pink):** the input tokens. `[CLS]`, then the tokens of sentence A (Tok 1 to Tok N), then `[SEP]`, then the tokens of sentence B (Tok 1 to Tok M).
- **Yellow:** **E**, the input embedding of each token. We build one by hand in [three vectors in](bert-three-vectors-in-one-out.md).
- **Blue box:** BERT itself, the stack of layers. Every position is connected to every other (the faint lines).
- **Green (top):** the outputs. **C** is the output for `[CLS]`. **T₁, …, T_N** and **T₁′, …, T_M′** are the outputs for the other tokens.
- **Red arrows (top):** the output layers. In pre-training, C feeds **NSP** (next sentence prediction: does B really follow A?). The T vectors at the hidden places feed **Mask LM** (which word was hidden?). In fine-tuning, the output layer depends on the task. For **SQuAD** (question answering), the T vectors of the paragraph say where the answer starts and ends.

{{FIG:p2_figure1|Figure 1 redrawn with real words. Left, pre-training: "[CLS] my [MASK] [SEP] he [MASK] [SEP]"; C feeds the IsNext question, the T vectors at the masked positions predict "dog" and "likes". Right, fine-tuning on SQuAD: a question and a paragraph go through the same encoder, starting from the same weights, and the paragraph's T vectors predict where the answer "Ada" starts and ends. C is unused there.}}

> [!DEFINITION] MNLI, NER, SQuAD
> Three of the downstream tasks in Figure 1. **MNLI** (MultiNLI): natural language inference on sentence pairs. **NER**: named entity recognition, a label for every token. **SQuAD**: question answering, find the answer span in a paragraph. They come back in [fine-tuning](part-4-fine-tuning-and-results.md).

> [!PAPER] · §3
> [![A distinctive feature of BERT is its unified architecture across different tasks](/img/papers/bert/p2-unified.png)](/img/papers/bert/p2-unified.png)
> [![There is minimal difference between the pre-trained architecture and the final downstream architecture. Then the Model Architecture paragraph: a multi-layer bidirectional Transformer encoder based on the original implementation of Vaswani et al. 2017, almost identical to the original](/img/papers/bert/p2-architecture.png)](/img/papers/bert/p2-architecture.png)
>
> **What it says:** "A distinctive feature of BERT is its unified architecture across different tasks." There is "minimal difference between the pre-trained architecture and the final downstream architecture". The model is "a multi-layer bidirectional Transformer encoder" based on Vaswani et al. (2017), released in the `tensor2tensor` library, and "almost identical to the original".
>
> **What it means:**
>
> Think of one engine that goes into a car, a boat and a generator. Only the parts attached to it change. BERT's encoder is that engine, and only the output layer changes from task to task.
>
> The "Model Architecture" paragraph then says where the engine comes from. BERT invents no new kind of layer. The architecture is the standard 2017 Transformer encoder. Everything new is in how it is trained.

## The model: a stack of Transformer encoder layers {§3}

The paper skips the details of the Transformer and points to Vaswani et al. (2017) and the guide "The Annotated Transformer". Here is the short version, enough to follow the rest of the paper.

> [!DEFINITION] Layer (Transformer block)
> One repeated unit of the model. Each layer takes one vector per token and returns one improved vector per token, of the same size. BERT stacks 12 or 24 identical layers, each with its own weights.

> [!DEFINITION] Hidden size
> How many numbers are in each token's vector inside the model. BERT-base uses 768. It stays the same from the first layer to the last.

> [!DEFINITION] Self-attention head
> One attention calculation: every token compares itself with every other token, decides how much to look at each, and mixes in their information. A layer runs several heads side by side; each can learn a different pattern. One may follow the previous word, another may link a pronoun to its noun. See the [attention series](/writings/attention-1-self-attention/) for the full story.

Every BERT layer has the same two parts:

1. **Self-attention** with A heads: each token gathers information from the other tokens.
2. **A feed-forward network**: each token's vector is processed on its own by two matrix multiplications with a non-linear step between them.

After each part there is an **add-and-normalise** step. The part's output is added to its input (a "residual connection"). Then the sum is normalised with **LayerNorm**. Written as equations, for the vectors $$h$$ of all tokens entering a layer:

$$
h' = \text{LayerNorm}\big(h + \text{MultiHeadAttention}(h)\big)
$$

$$
\text{output} = \text{LayerNorm}\big(h' + \text{FFN}(h')\big), \qquad \text{FFN}(x) = \text{GELU}(x W_1 + b_1)\, W_2 + b_2
$$

where:

- $$h$$ holds one $$H$$-number vector per token (the input of the layer), and $$h'$$ is the result after attention;
- $$\text{MultiHeadAttention}$$ runs $$A$$ attention heads in parallel and joins their results;
- $$W_1$$ is an $$H \times 4H$$ matrix and $$W_2$$ a $$4H \times H$$ matrix, with bias vectors $$b_1$$ and $$b_2$$. The feed-forward network makes each vector four times wider, then narrows it back;
- $$\text{GELU}$$ is a smooth version of "keep positive numbers, set negative ones to zero" ([its shape](bert-inside-one-layer.md#gelu-instead-of-relu));
- $$\text{LayerNorm}$$ rescales each vector to have mean 0 and spread 1, then applies a learned scale and shift.

> [!DEFINITION] Residual connection
> Adding a block's input to its output: output = input + block(input). The block only has to learn a correction. This keeps deep stacks of layers trainable.

> [!DEFINITION] LayerNorm (layer normalisation)
> A step that rescales each token's vector so its numbers have average 0 and spread 1, then multiplies and shifts them by two learned vectors. It keeps the numbers in a stable range from layer to layer.

The paper hands the details to Vaswani et al. and to "The Annotated Transformer" in two footnotes:

> [!PAPER] · §3, footnotes 1 and 2
> [![Footnotes 1 and 2 of the BERT paper: the tensor2tensor library on GitHub, and The Annotated Transformer at nlp.seas.harvard.edu](/img/papers/bert/p2-footnotes12.png)](/img/papers/bert/p2-footnotes12.png)
>
> **What it says:** these are the two links behind "the tensor2tensor library" and "excellent guides such as The Annotated Transformer". Footnote 1 is Google's [tensor2tensor](https://github.com/tensorflow/tensor2tensor) code; footnote 2 is [The Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html), a line-by-line code walk-through of Vaswani et al. by Harvard NLP.
>
> **What it means:**
>
> Footnotes like these tell you where to look instead of repeating the text. The authors skip the Transformer's details on purpose, because the code and a good guide already exist.
>
> BERT's code started from that Transformer code, so its layer is the 2017 one, with a different activation function.

{{FIG:p2_stack|The BERT-base encoder. Tokens become input embeddings, go up through 12 identical layers (each with 12-head self-attention and a feed-forward network), and come out as one 768-number vector per token: C for [CLS] and T for every other token.}}

## Two model sizes: L, H and A {§3}

> [!PAPER] · §3
> [![We denote the number of layers as L, the hidden size as H, and the number of self-attention heads as A. BERT-BASE: L=12, H=768, A=12, Total Parameters=110M. BERT-LARGE: L=24, H=1024, A=16, Total Parameters=340M. BERT-BASE was chosen to have the same model size as OpenAI GPT. BERT uses bidirectional self-attention, while the GPT Transformer uses constrained self-attention where every token can only attend to context to its left](/img/papers/bert/p2-sizes.png)](/img/papers/bert/p2-sizes.png)
>
> **What it says:** **L** is the number of layers, **H** the hidden size, **A** the number of attention heads. Two sizes: **BERT-base** (L=12, H=768, A=12, 110M parameters) and **BERT-large** (L=24, H=1024, A=16, 340M parameters). BERT-base "was chosen to have the same model size as OpenAI GPT for comparison purposes". The one critical difference: "bidirectional self-attention" in BERT versus "constrained self-attention where every token can only attend to context to its left" in GPT.
>
> **What it means:**
>
> To compare two cooks fairly, give them the same kitchen and the same food. BERT-base was made the same size as GPT for this reason. So when BERT-base wins, the size is not the reason.
>
> The main difference in the design is the direction of attention. The training differs too: BERT has other tasks, more text and larger batches (Appendix A.4). [Taking BERT apart](part-5-ablations.md) tests the direction alone. BERT-large then asks a second question: what happens when the same design gets bigger? [Does size help?](bert-does-size-help.md) gives the answer.

| | Layers L | Hidden size H | Heads A | Numbers per head H/A | Feed-forward size 4H | Parameters (paper) |
|---|---|---|---|---|---|---|
| BERT-base | 12 | 768 | 12 | 64 | 3,072 | 110M |
| BERT-large | 24 | 1,024 | 16 | 64 | 4,096 | 340M |

> [!DEFINITION] Parameter
> One learned number inside the model (a weight or a bias). "110M parameters" means about 110 million such numbers, all set by training.

The feed-forward size comes from a footnote:

> [!PAPER] · §3, footnote 3
> [![Footnote 3: In all cases we set the feed-forward/filter size to be 4H, i.e., 3072 for the H = 768 and 4096 for the H = 1024](/img/papers/bert/p2-footnote3.png)](/img/papers/bert/p2-footnote3.png)
>
> **What it says:** the feed-forward ("filter") size is always 4H: 3,072 for BERT-base and 4,096 for BERT-large.
>
> **What it means:**
>
> One rule, "always 4H", fixes a whole part of the model. Once you know H, you know the size of the feed-forward network, so the paper needs no extra table for it.
>
> With this number we can [compute the exact parameter count](bert-inside-one-layer.md#where-110-million-comes-from) ourselves.

And footnote 4 explains two names you will see everywhere:

> [!PAPER] · §3, footnote 4
> [![Footnote 4, first line: We note that in the literature the bidirectional Trans-](/img/papers/bert/p2-footnote4a.png)](/img/papers/bert/p2-footnote4a.png)
> [![Footnote 4, continued on page 4: former is often referred to as a Transformer encoder while the left-context-only version is referred to as a Transformer decoder since it can be used for text generation](/img/papers/bert/p2-footnote4.png)](/img/papers/bert/p2-footnote4.png)
>
> **What it says:** the bidirectional Transformer "is often referred to as a **Transformer encoder**", and the left-context-only version "as a **Transformer decoder** since it can be used for text generation".
>
> **What it means:**
>
> The names come from what each version can do. A model that can only look left can **write** text one token at a time, because it never needs the future. People call it a decoder. A model that looks both ways has more to go on when it **reads**, but it cannot simply write the next word. People call it an encoder.
>
> This is why BERT is called an *encoder* model and GPT a *decoder* model. The layers are almost the same; the difference is the attention mask. The trade-off between writing and understanding is why BERT is used for understanding tasks and GPT-style models for generation.

The mask is easiest to see as a grid. Each row is a token doing the looking; each column a token being looked at.

{{FIG:p2_masks|Attention masks. In BERT (left) every square is allowed: every token can attend to every token. In GPT (right) the upper triangle is blocked, so each token attends only to itself and to the tokens on its left. That one triangle is the difference between an encoder and a decoder.}}

> [!TIP] Try it yourself
> You design a smaller BERT with 6 layers, a hidden size of 512 and 8 heads, and you follow the rules of the paper. How many numbers does each head get? How wide is the feed-forward network inside?

<details><summary>The answer</summary>

Each head gets $$H / A = 512 / 8 = 64$$ numbers, as in both BERTs. The feed-forward size is $$4H = 2{,}048$$. A hidden size of 500 would not work with 8 heads, because $$500 / 8$$ is not a whole number.

</details>

> [!TAKEAWAYS] Key takeaways
> - BERT has **two steps** and **one body**. Pre-training and fine-tuning use the same stack of layers. Only the output layer changes.
> - The body is the **standard Transformer encoder**: self-attention, then a feed-forward network, each followed by add and LayerNorm.
> - **BERT-base**: $$L = 12$$, $$H = 768$$, $$A = 12$$. **BERT-large**: $$L = 24$$, $$H = 1{,}024$$, $$A = 16$$. The feed-forward size is always $$4H$$.
> - BERT-base has the size of OpenAI GPT on purpose. The mask separates them: an **encoder** sees both sides, a **decoder** only the left.

## Check yourself

<details><summary>Which vectors feed which output in Figure 1?</summary>

$$C$$, the output for `[CLS]`, feeds next sentence prediction. The vectors $$T_i$$ at the hidden places feed the masked language model. In SQuAD, the $$T_i$$ of the paragraph predict where the answer starts and ends.

</details>

<details><summary>Why does each layer add its input to its output?</summary>

The layer then only has to learn a correction. This keeps deep stacks trainable.

</details>

<details><summary>What is new in the architecture of BERT?</summary>

Nearly nothing, and the paper says so: "almost identical to the original". What is new is the training.

</details>

Next we open one layer and compute it by hand: [attention, the feed-forward network, and where 110 million comes from](bert-inside-one-layer.md).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [The Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-inside-one-layer
title: "Inside One Layer of BERT, by Hand"
description: "One BERT layer in numbers: attention on three tokens, why the scores are divided by the square root of 64, twelve heads, the feed-forward network, GELU, and the exact count of 109,482,240 parameters."
covers: "§3, Appendix A.2, footnote 3"
-->

A layer of BERT takes one list of 768 numbers for each token and gives back one list of 768 numbers for each token. Do this 12 times, and "kid" knows that it smiles.

What happens in between? This page computes one layer with a pencil, on three tokens and four numbers. Then it repeats the same steps on the real model and compares. At the end we count every weight and find out where the paper's "110M" comes from.

## Inside one layer: attention, with real numbers {§3}

A BERT layer has two parts: **self-attention**, where tokens exchange information, and a **feed-forward network**, where each token works alone. The heart is the attention equation of Vaswani et al.:

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3.2.1, Equation (1)
> [![Section 3.2.1 of Attention Is All You Need: queries are packed together into a matrix Q, keys and values into matrices K and V, and the matrix of outputs is Attention of Q, K, V equals softmax of Q K transpose over square root of d k, times V](/img/papers/bert/p2-ext-vaswani-eq1.png)](/img/papers/bert/p2-ext-vaswani-eq1.png)
>
> **What it says:** this is scaled dot-product attention, computed for all tokens at once: "we compute the attention function on a set of queries simultaneously, packed together into a matrix $$Q$$", and likewise $$K$$ and $$V$$, then $$\text{softmax}(QK^T / \sqrt{d_k})V$$.
>
> **What it means:**
>
> Think of a library search. Each token writes a question (a query), and every token shows a label (a key). The best matching labels decide which contents (values) each token takes home. Packing all the questions into one matrix lets a computer answer them all in one step.
>
> This one line is most of what BERT computes. BERT uses it [with no mask](bert-one-mask-apart.md), so every token may match every other token.

Where do $$Q$$, $$K$$ and $$V$$ come from? Each is the layer input $$X$$ (one row of $$H = 768$$ numbers per token) multiplied by a learned matrix:

$$
Q = X W^Q, \qquad K = X W^K, \qquad V = X W^V, \qquad \text{head} = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

where, for one head of BERT-base and a text of $$n$$ tokens:

- $$X$$ is $$n \times 768$$;
- $$W^Q$$, $$W^K$$, $$W^V$$ are each $$768 \times 64$$, so $$Q$$, $$K$$, $$V$$ are $$n \times 64$$ (here $$d_k = 64$$);
- $$QK^\top$$ is $$n \times n$$: one score for every pair of tokens;
- softmax works row by row, so each row of weights adds up to 1;
- multiplying by $$V$$ gives the head's output, $$n \times 64$$: for each token, a weighted mix of all tokens' value rows.

{{FIG:p2_attn_shapes|One attention head of BERT-base, shape by shape, for a text of n tokens. X (n × 768) times W_Q (768 × 64) gives Q (n × 64); the same for K and V. Q times Kᵀ gives an n × n table of scores; divided by 8 and passed through softmax, it becomes weights; the weights times V give the head's output Z (n × 64).}}

**A worked example small enough to check by hand.** Three tokens, $$d_k = 4$$, with simple numbers chosen for the example ([`bert_part2_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part2_math.py)):

```text
Q (query rows)           K (key rows)             V (value rows)
  the     1  0  1  0       the     1  0  0  0       the     1  0
  kid     0  2  0  1       kid     0  1  0  1       kid     0  1
  smiles  1  1  1  1       smiles  1  1  1  0       smiles  1  1
```

The script multiplies them step by step:

```text
Q K^T:
  the      1.000  0.000  2.000
  kid      0.000  3.000  2.000
  smiles   1.000  2.000  3.000
/ sqrt(d_k):
  the      0.500  0.000  1.000
  kid      0.000  1.500  1.000
  smiles   0.500  1.000  1.500
softmax:
  the      0.307  0.186  0.506
  kid      0.122  0.547  0.331
  smiles   0.186  0.307  0.506
output = weights V:
  the      0.814  0.693
  kid      0.453  0.878
  smiles   0.693  0.814
row sums of the weights: [1.0, 1.0, 1.0]
```

Check the row for "kid": the scaled scores are 0, 1.5 and 1.0, and

$$
\frac{e^{0}}{e^{0} + e^{1.5} + e^{1.0}} = \frac{1}{1 + 4.482 + 2.718} = \frac{1}{8.200} = 0.122
$$

and likewise $$4.482 / 8.200 = 0.547$$ and $$2.718 / 8.200 = 0.331$$. "kid" looks mostly at itself, then at "smiles", and all three weights add up to 1.

Two more checks. The score of "kid" with itself is $$0 \cdot 0 + 2 \cdot 1 + 0 \cdot 0 + 1 \cdot 1 = 3$$. Its output mixes the three rows of $$V$$: $$0.122 \times (1, 0) + 0.547 \times (0, 1) + 0.331 \times (1, 1) = (0.453, 0.878)$$.

{{FIG:p2_attn_tiny|The tiny example as a picture. Left: the scaled scores. Middle: softmax turns each row into weights that add up to 1. Right: each token's output is the weighted mix of the value rows.}}

**Why divide by $$\sqrt{d_k}$$?** If the numbers in $$q$$ and $$k$$ are random with spread 1, their dot product (a sum of $$d_k$$ products) has spread about $$\sqrt{d_k}$$. With $$d_k = 64$$ that is 8, and softmax over numbers that large gives almost all the weight to one or two keys. Measured:

```text
10,000 random pairs, each number drawn with mean 0 and spread 1
spread (standard deviation) of q.k:          8.002   (about sqrt(64) = 8)
spread of q.k / sqrt(64):                     1.000
softmax WITHOUT the division (scores x 8):    [ 0.530,  0.023,  0.004,  0.385,  0.000,  0.001,  0.000,  0.057]   max 0.530
softmax WITH the division:                    [ 0.208,  0.140,  0.114,  0.199,  0.068,  0.091,  0.023,  0.157]   max 0.208
```

{{FIG:p2_scale|The same eight scores through softmax, without and with the division by 8. Without it, one key takes 0.53 and four get almost nothing, so they give almost no signal for learning. With it, the weights stay spread out and every key still gets some signal.}}

**Many heads.** One head learns one way of looking. BERT-base runs $$A = 12$$ heads side by side, each with its own $$W^Q, W^K, W^V$$ of $$768 \times 64$$, and joins their outputs:

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3.2.2
> [![Section 3.2.2 of Attention Is All You Need: multi-head attention allows the model to jointly attend to information from different representation subspaces at different positions; MultiHead of Q, K, V equals Concat of head 1 to head h times W O, where head i is Attention of Q W i Q, K W i K, V W i V](/img/papers/bert/p2-ext-vaswani-mha.png)](/img/papers/bert/p2-ext-vaswani-mha.png)
>
> **What it says:** in multi-head attention, the version every Transformer uses, multiple heads let the model "jointly attend to information from different representation subspaces at different positions". The outputs are concatenated and multiplied by $$W^O$$.
>
> **What it means:**
>
> One reader can follow one thread of a story at a time: the plot, or who said what. Twelve readers can follow twelve threads at once. Each head is such a reader, with its own way of looking.
>
> With $$A$$ heads of $$H/A$$ numbers each, the joined output is again $$H$$ wide: $$12 \times 64 = 768$$. That is why BERT's $$H$$ is always a multiple of $$A$$.

$$
\text{MultiHead}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_A)\, W^O
$$

where each $$\text{head}_i$$ is $$n \times 64$$, the concatenation is $$n \times 768$$, and $$W^O$$ is $$768 \times 768$$.

{{FIG:p2_multihead|Multi-head attention in BERT-base. Twelve heads, each producing 64 numbers per token, are joined side by side into 768 numbers and mixed by W_O (768 × 768).}}

Here is a real head of the real model on "the kid smiles":

```text
tokens: ['[CLS]', 'the', 'kid', 'smiles', '[SEP]']  (n = 5)
X (input embeddings) (5, 768);  W_Q (768, 768) holds 12 heads of 64 columns
per head: Q (5, 64), K (5, 64), V (5, 64); Q K^T (5, 5); output (5, 64)
12 heads joined: (5, 768); after W_O (768, 768): (5, 768)
head 1 of layer 1, attention weights:
             [CLS]     the     kid  smiles   [SEP]
  [CLS]      0.108   0.246   0.063   0.076   0.506
  the        0.198   0.212   0.175   0.217   0.198
  kid        0.152   0.088   0.139   0.281   0.340
  smiles     0.144   0.160   0.185   0.235   0.276
  [SEP]      0.189   0.200   0.091   0.171   0.348
```

{{FIG:p2_attn_real|Head 1 of layer 1 of the real bert-base-uncased. Every square is allowed (no mask) and every row adds up to 1. "kid" looks most at [SEP] (0.340) and at "smiles" (0.281), the word on its right.}}

## Inside one layer: the feed-forward network {§3}

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3.3, Equation (2)
> [![Section 3.3 of Attention Is All You Need: each layer contains a fully connected feed-forward network applied to each position separately and identically, two linear transformations with a ReLU activation in between, FFN of x equals max of 0 and x W1 plus b1, times W2, plus b2](/img/papers/bert/p2-ext-vaswani-ffn.png)](/img/papers/bert/p2-ext-vaswani-ffn.png)
>
> **What it says:** the second part of every Transformer layer is a feed-forward network "applied to each position separately and identically": "two linear transformations with a ReLU activation in between".
>
> **What it means:**
>
> Attention is a meeting where the tokens share information. The feed-forward network is the time after the meeting, when each token works alone on what it heard. The same weights are used for every position.
>
> BERT uses the same shape. The inner size is $$4H$$ (footnote 3 of the paper), and GELU replaces ReLU.

{{FIG:p2_ffn|The feed-forward network for one token. "kid" (768 numbers after attention) is widened to 3,072 by W₁, passed through GELU, and narrowed back to 768 by W₂. The same weights are used for every position in the layer. In this real example only 5.2% of the 3,072 numbers were positive before GELU.}}

Real numbers, for "kid" in layer 1:

```text
in (768,) -> x W1 + b1 (3072,) -> GELU -> x W2 + b2 (768,)
first 6 of the 3072 numbers before GELU: [-1.334, -0.569, -4.067, -1.991, -1.904, -0.816]
the same 6 after GELU:                   [-0.122, -0.162, -0.000, -0.046, -0.054, -0.169]
share of the 3072 that are positive before GELU: 0.052
```

Negative inputs come out of GELU small but not exactly zero (-1.334 becomes -0.122), unlike ReLU, which would make them all 0. Very negative inputs (-4.067) do become almost exactly 0.

### GELU instead of ReLU {§A.2}

> [!DEFINITION] Activation function
> A simple function applied to every number inside the network's feed-forward layers. Without one, a stack of layers would collapse into a single matrix multiplication and could learn much less.

The usual choice was **ReLU**, which keeps positive numbers and turns negative ones into 0. BERT uses **GELU** (Hendrycks and Gimpel, 2016), as OpenAI GPT did:

$$
\text{ReLU}(x) = \max(0, x), \qquad \text{GELU}(x) = x \cdot \Phi(x)
$$

where:

- $$x$$ is the input number;
- $$\Phi(x)$$ (the Greek letter "phi") is a probability. Draw a random number from a standard bell curve, with mean 0 and spread 1. $$\Phi(x)$$ is the chance that it is smaller than $$x$$. It goes smoothly from 0 (for very negative $$x$$) to 1 (for very positive $$x$$).

So GELU keeps $$x$$ in proportion to how large $$x$$ is. Big positive inputs pass almost unchanged, big negative inputs become almost 0, and small inputs are scaled down smoothly.

> [!PAPER] Hendrycks and Gimpel (2016), Gaussian Error Linear Units (GELUs) · Abstract
> [![The GELU abstract: the GELU activation function is x times Phi of x, where Phi of x is the standard Gaussian cumulative distribution function; the GELU nonlinearity weights inputs by their value, rather than gates inputs by their sign as in ReLUs](/img/papers/bert/p3-gelu-paper.png)](/img/papers/bert/p3-gelu-paper.png)
>
> **What it says:** this is the paper the BERT appendix cites for "gelu". "The GELU activation function is $$x\Phi(x)$$, where $$\Phi(x)$$ the standard Gaussian cumulative distribution function." It "weights inputs by their value, rather than gates inputs by their sign as in ReLUs".
>
> **What it means:**
>
> ReLU is a gate: a number passes if it is positive and stops if it is negative. GELU is more like a dimmer: it lets each number through in part, more for large numbers and less for small ones.
>
> "Weights by value, not by sign" is the one-line difference from ReLU, and it is easy to see in numbers.

$$\Phi$$ has no simple closed form, so the released code uses a fast approximation based on tanh:

$$
\Phi(x) = \frac{1}{2}\left(1 + \operatorname{erf}\frac{x}{\sqrt{2}}\right), \qquad \text{GELU}(x) \approx \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{2/\pi}\,\big(x + 0.044715\,x^3\big)\right)\right)
$$

where $$\operatorname{erf}$$ is the "error function" of statistics. Worked values:

```text
x = -1.0: Phi(x) = 0.1587, GELU = -1.0 x 0.1587 = -0.1587; tanh formula -0.1588; ReLU +0.0
x = -0.5: Phi(x) = 0.3085, GELU = -0.5 x 0.3085 = -0.1543; tanh formula -0.1543; ReLU +0.0
x = +0.5: Phi(x) = 0.6915, GELU = +0.5 x 0.6915 = +0.3457; tanh formula +0.3457; ReLU +0.5
x = +1.0: Phi(x) = 0.8413, GELU = +1.0 x 0.8413 = +0.8413; tanh formula +0.8412; ReLU +1.0
```

Read the $$x = +0.5$$ row: a standard bell-curve number is below 0.5 with probability 0.6915, so GELU lets 69% of the input through: $$0.5 \times 0.6915 = 0.346$$. ReLU would pass all of it.

{{FIG:p3_gelu|ReLU and GELU. For large positive inputs they agree. GELU bends smoothly through zero and lets small negative inputs out as small negative numbers.}}

```text
GELU: largest gap between the exact form x*Phi(x) and the tanh formula of the released code: 4.7e-04
   x = -3.0: ReLU +0.000   GELU -0.0040
   x = -1.0: ReLU +0.000   GELU -0.1587
   x = -0.5: ReLU +0.000   GELU -0.1543
   x = +0.0: ReLU +0.000   GELU +0.0000
   x = +0.5: ReLU +0.500   GELU +0.3457
   x = +1.0: ReLU +1.000   GELU +0.8413
   x = +3.0: ReLU +3.000   GELU +2.9960
```

The released code computes $$\Phi$$ with a fast formula based on tanh. It differs from the exact GELU by at most 0.00047.

### The whole layer, checked

Is this description complete? We recomputed layer 1 of the real `bert-base-uncased` by hand, with only its weights and these equations. After each of the two parts, the input is added and LayerNorm is applied:

```python
x = model.embeddings(input_ids=ids, token_type_ids=seg)[0]     # (10 tokens, 768)
lay = model.encoder.layer[0]
A, d = 12, 64                                                  # 12 heads of 64 numbers
q = lay.attention.self.query(x).view(-1, A, d).transpose(0, 1) # (12, 10, 64)
k = lay.attention.self.key(x).view(-1, A, d).transpose(0, 1)
v = lay.attention.self.value(x).view(-1, A, d).transpose(0, 1)
att = torch.softmax(q @ k.transpose(1, 2) / d ** 0.5, dim=-1)  # no mask: both directions
heads = (att @ v).transpose(0, 1).reshape(-1, 768)             # join the 12 heads
h1 = lay.attention.output.LayerNorm(x + lay.attention.output.dense(heads))
out = lay.output.LayerNorm(h1 + lay.output.dense(F.gelu(lay.intermediate.dense(h1))))
```

```text
== 7. layer 1 of BERT, recomputed by hand ==
  12 heads of 64 numbers each; every attention row sums to 1: True
  max |difference|, our layer vs the model's layer 1: 8.34e-07
```

The largest difference from the model's own layer is $$8.34 \times 10^{-7}$$, the size of normal rounding errors in 32-bit arithmetic. So these steps are the whole layer: attention, add and normalise, feed-forward, add and normalise.

## Where "110 million" comes from {§3}

The paper gives the parameter counts as rounded totals. We can rebuild them from L, H, A, the 4H footnote and the vocabulary size. We check every count against the real model.

**Embeddings.** Three lookup tables of $$H$$ numbers per row, plus one LayerNorm (a scale and a shift, $$2H$$):

$$
\underbrace{30{,}522 \times 768}_{\text{tokens}} + \underbrace{512 \times 768}_{\text{positions}} + \underbrace{2 \times 768}_{\text{segments}} + \underbrace{2 \times 768}_{\text{LayerNorm}} = 23{,}837{,}184
$$

**One layer.** Attention has four $$H \times H$$ matrices (query, key, value, output), each with a bias of $$H$$. The feed-forward network has an $$H \times 4H$$ matrix with bias $$4H$$ and a $$4H \times H$$ matrix with bias $$H$$. Two LayerNorms add $$4H$$:

$$
\underbrace{4(H^2 + H)}_{\text{attention}} + \underbrace{2 \cdot 4H^2 + 4H + H}_{\text{feed-forward}} + \underbrace{4H}_{\text{2 LayerNorms}} = 2{,}362{,}368 + 4{,}722{,}432 + 3{,}072 = 7{,}087{,}872
$$

where $$H = 768$$. Twelve layers give $$12 \times 7{,}087{,}872 = 85{,}054{,}464$$.

**Pooler.** One more $$H \times H$$ matrix with a bias, $$H^2 + H = 590{,}592$$ (it sits on top of the `[CLS]` output).

**Total:** $$23{,}837{,}184 + 85{,}054{,}464 + 590{,}592 = 109{,}482{,}240$$.

The script computes the same formula and also counts every parameter in the downloaded model. For BERT-large, it builds the shape from the configuration file, on PyTorch's "meta" device. That creates the layers without any weights, so nothing big is downloaded:

```python
from transformers import BertConfig, BertModel
import torch

c = BertConfig.from_pretrained("bert-large-uncased")   # only the small config file
with torch.device("meta"):                             # shapes only, no memory used for weights
    large = BertModel(c)
print(sum(p.numel() for p in large.parameters()))
```

```text
bert-base-uncased: L=12 H=768 A=12 feed-forward=3072
  embeddings   23,837,184   one layer   7,087,872   x12 =   85,054,464   pooler   590,592
  formula total  109,482,240   counted in the model  109,482,240   same: True
  without the pooler 108,891,648
bert-large-uncased: L=24 H=1024 A=16 feed-forward=4096
  embeddings   31,782,912   one layer  12,596,224   x24 =  302,309,376   pooler 1,049,600
  formula total  335,141,888   counted in the model  335,141,888   same: True
  without the pooler 334,092,288
```

{{FIG:p2_params|Where BERT-base's 109,482,240 parameters live. The feed-forward networks hold about half (56.67 million), attention about a quarter (28.35 million), the embedding tables about a fifth (23.84 million).}}

{{FIG:p2_params_terms|The same count as bars, for BERT-base and BERT-large, with OpenAI GPT for comparison. In both BERTs the feed-forward networks are the biggest part. GPT has the same L, H and A as BERT-base, but 116.5 million parameters, mostly because its vocabulary is larger (40,478 tokens against 30,522).}}

So the formula and the real models agree exactly: **109,482,240** for BERT-base and **335,141,888** for BERT-large. The paper's "110M" and "340M" are both what you get by rounding these to the nearest 10 million (109.5 → 110, 335.1 → 340). The paper does not say how it rounded, so treat this as arithmetic, not as the authors' stated method.

Two things stand out in the picture:

- **The feed-forward networks are the biggest part**, about 52% of all parameters. Making them 4H wide is expensive.
- **The token table alone is about a fifth** of BERT-base: $$30{,}522 \times 768 = 23{,}440{,}896$$ numbers just to look up one vector per token. A later model, [ALBERT](part-6-impact-and-summary.md), attacks exactly this.

> [!TIP] Try it yourself
> Put the two parts of the count for one layer together. Show that they give $$12H^2 + 13H$$, and use it for BERT-large, with $$H = 1{,}024$$.

<details><summary>The answer</summary>

Attention gives $$4H^2 + 4H$$. The feed-forward network gives $$8H^2 + 5H$$. The two LayerNorms give $$4H$$. The sum is $$12H^2 + 13H$$. For $$H = 1{,}024$$ it is $$12{,}582{,}912 + 13{,}312 = 12{,}596{,}224$$, the number that the script printed.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Attention**: each token asks with $$q$$, every token answers with $$k$$, and the matches decide how the $$v$$ are mixed.
> - The division by $$\sqrt{d_k} = 8$$ keeps the scores near a spread of 1. Without it, our test gave one key 0.530 of the weight, and with it 0.208.
> - The **feed-forward network** works on each token alone: 768 to 3,072 and back, with **GELU** in the middle.
> - Our layer, written by hand, matches the real one to $$8.34 \times 10^{-7}$$.
> - BERT-base has **109,482,240** parameters and BERT-large **335,141,888**. About half are in the feed-forward networks.

## Check yourself

<details><summary>In which step do tokens exchange information?</summary>

Only in attention. The feed-forward network, GELU and LayerNorm work on each token by itself.

</details>

<details><summary>ReLU turns −0.5 into 0. What does GELU do with it?</summary>

It gives $$-0.5 \times 0.3085 = -0.1543$$. A small negative number passes in part.

</details>

<details><summary>Which part of the model grows with the vocabulary?</summary>

The token table: one row of $$H$$ numbers for each entry. In BERT-base it holds 23.4 million numbers, about a fifth of the model.

</details>

The layer expects numbers, but we have text. Next: [how does a sentence become tokens?](bert-how-text-becomes-tokens.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [GELU](https://arxiv.org/abs/1606.08415) · [BERT code](https://github.com/google-research/bert) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-how-text-becomes-tokens
title: "How Text Becomes Tokens"
description: "The input of BERT: what the paper calls a sentence, how WordPiece cuts words with a greedy rule, what the 30,522 entries of the vocabulary are, and what [CLS] and [SEP] do."
covers: "§3, Input/Output Representations"
-->

BERT has never seen the word "embeddings" as one piece. It reads `em`, `##bed`, `##ding`, `##s`. And it reads "playing" as one piece, although the paper draws it as two.

A model can read only entries of a fixed list. So every text must first be cut into pieces of that list. Which pieces, who decides, and what are the odd signs `[CLS]` and `[SEP]` for?

## Input: sentences and sequences {§3}

> [!PAPER] · §3, Input/Output Representations
> [![Input/Output Representations: the input representation can unambiguously represent both a single sentence and a pair of sentences in one token sequence. A sentence can be an arbitrary span of contiguous text, rather than an actual linguistic sentence. A sequence refers to the input token sequence to BERT, which may be a single sentence or two sentences packed together](/img/papers/bert/p2-input.png)](/img/papers/bert/p2-input.png)
>
> **What it says:** one input format must handle both a single sentence and a pair, such as ⟨Question, Answer⟩. In this paper, "a 'sentence' can be an arbitrary span of contiguous text, rather than an actual linguistic sentence". A "sequence" is the whole input: one sentence, or two packed together.
>
> **What it means:**
>
> In everyday speech, a sentence ends with a full stop. In this paper, a "sentence" is any piece of text cut out in one go, and it may be a whole paragraph. A "sequence" is what BERT actually reads: one such piece, or two packed together.
>
> The authors need these words because many tasks come in pairs, such as a question and a passage. One input format handles both cases, so no task needs a second design.

> [!DEFINITION] Contiguous
> Next to each other, without gaps. A contiguous span of text is a piece cut out in one go, from some word to some later word.

## WordPiece: how text becomes tokens {§3}

> [!PAPER] · §3, Input/Output Representations
> [![We use WordPiece embeddings with a 30,000 token vocabulary. The first token of every sequence is always a special classification token [CLS], whose final hidden state is used as the aggregate sequence representation for classification tasks. Sentence pairs are separated with a special token [SEP], and a learned embedding is added to every token indicating whether it belongs to sentence A or sentence B. The input embedding is E, the final hidden vector of [CLS] is C in R to the H, and the final hidden vector of the i-th token is T i in R to the H](/img/papers/bert/p2-wordpiece.png)](/img/papers/bert/p2-wordpiece.png)
>
> **What it says:** (1) "WordPiece embeddings (Wu et al., 2016) with a 30,000 token vocabulary". (2) Every sequence starts with `[CLS]`, whose final vector is "the aggregate sequence representation for classification tasks". (3) Two sentences are separated by `[SEP]`. (4) A "learned embedding" on every token says whether it belongs to sentence A or B. (5) Names: **E** for input embeddings, $$C \in \mathbb{R}^H$$ for the final vector of `[CLS]`, $$T_i \in \mathbb{R}^H$$ for the final vector of token $$i$$.
>
> **What it means:**
>
> This paragraph is short but dense: five ideas in one paragraph. It works like the key on a map. Each symbol is introduced once, and the rest of the paper uses it without explanation.
>
> These are the symbols used in every formula from here to the end of the paper. $$C$$ is the one vector that speaks for the whole input, and each $$T_i$$ speaks for one token. Sentence-level tasks read $$C$$, and token-level tasks read the $$T_i$$.

We take the five ideas one at a time, starting with WordPiece.

> [!DEFINITION] Vocabulary
> The fixed list of all tokens a model knows, each with an id number. Any text must be cut into pieces from this list before the model can read it.

> [!DEFINITION] WordPiece
> A way to cut words into pieces from a fixed vocabulary of about 30,000 entries (Wu et al., 2016, from Google's translation system). Common words are one piece. Rare words are split into smaller pieces; a piece that continues a word starts with `##`. "embeddings" becomes `em ##bed ##ding ##s`. No word is ever "unknown" as long as its characters are in the vocabulary.

Why not just use whole words? Because there are too many: names, typos, technical terms, word forms. A whole-word vocabulary would either be enormous or would map many words to "unknown". Why not single letters? Because sequences would get very long. WordPiece is the middle path: about 30,000 pieces cover everything.

The released tokenizer cuts each word with a simple rule. Its code comment calls it "a greedy longest-match-first algorithm". Take the longest piece at the start of the word that is in the vocabulary. Then repeat on the rest, with `##` in front. Here it is in a few lines of Python:

```python
def wordpiece(word, vocab, unk="[UNK]"):
    pieces, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start:                       # try the longest piece first
            piece = ("##" if start > 0 else "") + word[start:end]
            if piece in vocab:
                break
            end -= 1
        if end == start:                         # not even one character matched
            return [unk]
        pieces.append(piece)
        start = end
    return pieces
```

Before this step, the real tokenizer makes the text lower case, because this is the "uncased" model. It also removes accents, and it splits on spaces and punctuation. We ran our function on every word of pages 1 to 9 of the BERT paper and compared with the real tokenizer:

```text
our WordPiece function vs the real tokenizer, pages 1-9 of the BERT paper:
  8,525 words -> 9,878 pieces (ours), 9,878 pieces (real); identical: True
  distinct words that needed more than one piece: 416
```

Identical, piece for piece. (One detail: the paper's text contains the literal strings `[CLS]`, `[SEP]` and `[MASK]`, which the real tokenizer keeps as special tokens before WordPiece runs. The script removes their brackets so that only the WordPiece step is compared.)

Some real splits:

```text
  playing         -> playing
  likes           -> likes
  embeddings      -> em ##bed ##ding ##s
  unaffable       -> una ##ffa ##ble
  tokenization    -> token ##ization
  bidirectional   -> bid ##ire ##ction ##al
```

Two honest notes. First, the pieces are chosen by frequency, not by meaning: "bidirectional" becomes `bid ##ire ##ction ##al`, which a person would never choose. Second, Figure 2 of the paper shows "playing" split into `play ##ing`, but in the released uncased vocabulary "playing" is a single token. The figure illustrates the idea; it is not the output of the real tokenizer. Even the example in the code comment of the tokenizer differs. It says `un ##aff ##able`, and the released vocabulary gives `una ##ffa ##ble`.

The paper cites Wu et al. (2016) for WordPiece. Their own example shows the idea:

> [!PAPER] Wu et al. (2016), Google's Neural Machine Translation System · §4
> [![The WordPiece example from the Google neural machine translation paper: Jet makers feud over seat width with big orders at stake becomes _J et _makers _fe ud _over _seat _width _with _big _orders _at _stake, where the underscore is a special character added to mark the beginning of a word](/img/papers/bert/p2-ext-wu-wordpiece.png)](/img/papers/bert/p2-ext-wu-wordpiece.png)
>
> **What it says:** in the WordPiece model, built for Google's translation system, "Jet" becomes two pieces, `_J` and `et`, and "feud" becomes `_fe` and `ud`; the other words stay whole. "_" "is a special character added to mark the beginning of a word".
>
> **What it means:**
>
> Think of a box of toy bricks. A few thousand standard bricks can build any shape. WordPiece keeps common words as single bricks and builds rare words from smaller ones.
>
> BERT uses the same idea with the opposite marker: it marks the pieces that *continue* a word (`##`) instead of the ones that start one.

Here is the greedy rule on "embeddings", with the lookups it makes:

```text
18 lookups, 4 pieces: em ##bed ##ding ##s
  embeddings     not in the vocabulary
  embedding      not in the vocabulary
  ...            (6 more misses)
  em             in the vocabulary -> keep
  ##beddings     not in the vocabulary
  ...            (4 more misses)
  ##bed          in the vocabulary -> keep
  ##dings        not in the vocabulary
  ##ding         in the vocabulary -> keep
  ##s            in the vocabulary -> keep
```

{{FIG:p2_wordpiece_frames|Greedy longest-match-first on "embeddings", in four rounds. Each round tries the longest remaining piece first and shortens it one letter at a time until a piece is in the vocabulary: em, then ##bed, then ##ding, then ##s.}}

Interesting detail: "embedding" (singular) is not in the vocabulary either, so the plural is not simply `embedding ##s`. The rule is greedy: it never goes back to try a different split, even if a nicer one exists.

## The vocabulary: "30,000" is 30,522 {§3}

The paper says "a 30,000 token vocabulary". The released `vocab.txt` of `bert-base-uncased` has **30,522** lines. We sorted every entry into groups:

| Group | Entries | Examples |
|---|---|---|
| special tokens | 5 | `[PAD]` `[UNK]` `[CLS]` `[SEP]` `[MASK]` |
| unused placeholders | 994 | `[unused0]` `[unused1]` … |
| single characters | 997 | `!` `"` `#` `a` … |
| `##` + one character | 997 | `##s` `##a` `##e` … |
| `##` pieces, longer | 4,831 | `##ing` `##ed` `##er` `##ly` … |
| whole tokens of 2+ characters | 22,698 | `the` `of` `and` `in` … |
| **total** | **30,522** | |

So "30,000" is a round number. 994 entries are empty placeholder slots (`[unused0]` to `[unused993]`) that the paper does not mention, and 5 are special tokens. The special tokens have fixed ids: `[PAD]`=0, `[UNK]`=100, `[CLS]`=101, `[SEP]`=102, `[MASK]`=103.

> [!DEFINITION] [PAD] and [UNK]
> `[PAD]` fills the empty places when several sequences of different lengths are put in one batch. `[UNK]` ("unknown") stands for a piece of text that cannot be built from the vocabulary at all. An example is a character that the vocabulary does not contain.

## [CLS], [SEP] and the two segments {§3}

Back to the paragraph. Two special tokens and one added vector shape every input:

> [!DEFINITION] [CLS]
> "Classification" token. Always the first token of every sequence. It is not a word, so it has no meaning of its own. Through self-attention it can gather information from the whole sequence. Its final vector, **C**, is used for whole-sequence tasks like sentiment or next sentence prediction.

> [!DEFINITION] [SEP]
> "Separator" token. Marks the end of sentence A, and the end of sentence B if there is one.

> [!DEFINITION] Segment embedding
> A learned vector added to every token to say which sentence it belongs to. Tokens of sentence A get the vector $$E_A$$, also `[CLS]` and the first `[SEP]`. Tokens of sentence B get $$E_B$$. There are only two of these vectors in the whole model.

> [!DEFINITION] R to the H
> $$\mathbb{R}^H$$ is the set of all lists of $$H$$ real numbers. $$C \in \mathbb{R}^H$$ just says C is a vector of $$H$$ numbers (768 for BERT-base).

Here is what the real tokenizer makes of the pair from Figure 2, `my dog is cute` and `he likes playing`:

```text
Figure 2 pair ("my dog is cute", "he likes playing"):
  tokens:     [CLS]      my     dog      is    cute   [SEP]      he   likes playing   [SEP]
  ids:          101    2026    3899    2003   10140     102    2002    7777    2652     102
  segment:        A       A       A       A       A       A       B       B       B       B
  position:       0       1       2       3       4       5       6       7       8       9
```

Two things tell the sentences apart, as the paper says. One is the `[SEP]` token between them. The other is the segment row: A for the first six tokens, B for the last four.

<details>
<summary>Run it yourself</summary>

The numbers of this page and of the other pages on the model come from [`bert_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part2.py). It runs on a CPU in under a minute. It downloads `bert-base-uncased` (about 440 MB) and only the configuration file of `bert-large-uncased`. The WordPiece check reads the BERT paper PDF from `~/.cache/papers/1810.04805.pdf`, which `paper_shots.py` downloads.

```bash
pip install torch transformers pymupdf
python bert_part2.py      # prints the numbers, writes results/part2.json
```

<figure><img src="/img/papers/bert/part2-run.png" alt="Terminal output of bert_part2.py: parameter counts by formula and by the real models, the vocabulary groups, WordPiece splits and the check against the real tokenizer, the Figure 2 pair with ids, segments and positions, the embedding check, the bank cosine similarities, the pooler check and the hand-computed layer" loading="lazy" /><figcaption>The real output of bert_part2.py.</figcaption></figure>

</details>

> [!TIP] Try it yourself
> A toy vocabulary holds `un`, `##h`, `##happ`, `##happi`, `##i`, `##ness` and `##n`. Cut "unhappiness" with the greedy rule. What happens if `##ness` is missing?

<details><summary>The answer</summary>

The longest piece at the start is `un`. Of "happiness", the longest continuing piece is `##happi`. The rest is `##ness`. So the result is `un ##happi ##ness`. Without `##ness`, the rule takes `##n` and then finds nothing for "ess". It never goes back, so the whole word becomes `[UNK]`.

</details>

> [!TAKEAWAYS] Key takeaways
> - **WordPiece** cuts a word with a greedy rule: take the longest piece in the list, then repeat on the rest, with `##` in front.
> - Our few lines of Python gave the same 9,878 pieces as the real tokenizer on pages 1 to 9 of the paper.
> - The paper's "30,000" is a list of **30,522** entries. 994 of them are empty places.
> - Every input starts with `[CLS]`. `[SEP]` closes each text. A segment letter says which of the two texts a token belongs to.

## Check yourself

<details><summary>Why not one entry for each whole word?</summary>

There are too many words: names, typing errors, technical terms. Each missing word would become "unknown". Pieces can build nearly every word.

</details>

<details><summary>What does a "sentence" mean in the paper?</summary>

Any piece of text cut out in one go. It can be a whole paragraph. A "sequence" is what the model reads: one such piece, or two together.

</details>

<details><summary>What is the job of `[CLS]`?</summary>

It stands for no word. Through attention it can collect information from the whole input. Its output vector $$C$$ is used for decisions about the whole input.

</details>

A token is still only an id number. Next: [how do 3899, "sentence A" and "place 2" become one vector?](bert-three-vectors-in-one-out.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [WordPiece in Google's translation system](https://arxiv.org/abs/1609.08144) · [BERT tokenizer code](https://github.com/google-research/bert/blob/master/tokenization.py) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-three-vectors-in-one-out
title: "Three Vectors In, One Vector Out"
description: "The first and the last step of BERT with real numbers: token, segment and position embeddings are added and normalised, and the outputs C and T leave the stack. Followed for the token dog."
covers: "§3, Figure 2"
-->

"Dog bites man" and "man bites dog" have the same three words. Attention compares words by what they are, not by where they stand. Without help, it could not tell who was bitten.

So BERT gives each token its place as a second vector, and its sentence as a third. This page follows the token "dog" through that first step, number by number. Then it goes to the other end of the stack and looks at what comes out.

## Three embeddings, added together {§3}

> [!PAPER] · §3, Input/Output Representations
> [![For a given token, its input representation is constructed by summing the corresponding token, segment, and position embeddings. A visualization of this construction can be seen in Figure 2](/img/papers/bert/p2-sum.png)](/img/papers/bert/p2-sum.png)
>
> **What it says:** a token's input representation is made "by summing the corresponding token, segment, and position embeddings".
>
> **What it means:**
>
> Think of the label on a parcel: what is inside, which order it belongs to, and its place in the queue. BERT gives every token the same three facts as three vectors, and adds them into one.
>
> This is the very first computation BERT does. Everything else builds on these vectors.

> [!PAPER] · §3, Figure 2
> [![Figure 2 of the BERT paper: the input [CLS] my dog is cute [SEP] he likes play ##ing [SEP]. Below each token: its token embedding E with the token as subscript, plus a segment embedding E A for the first six tokens and E B for the rest, plus a position embedding E 0 to E 10](/img/papers/bert/p2-figure2.png)](/img/papers/bert/p2-figure2.png)
>
> **What it says:** "The input embeddings are the sum of the token embeddings, the segmentation embeddings and the position embeddings." Each column is one token; each row is one kind of embedding.
>
> **What it means:**
>
> Read each column from top to bottom. The token "dog" gets three rows: its own row of the token table, $$E_A$$ for sentence A, and the row for position 2. The three are added into one vector.
>
> Three tables, one lookup in each, one addition. That is the whole input layer. Adding, instead of joining the vectors side by side, keeps the result at $$H$$ numbers.

> [!DEFINITION] Position embedding
> A learned vector for each position in the sequence: one for position 0, one for position 1, and so on. Attention by itself does not know word order: "dog bites man" and "man bites dog" would look the same. The position vector tells the model where each token sits. BERT learns a table of 512 of them, which is why its inputs are at most 512 tokens long.

As an equation, the input embedding of the token at position $$i$$ is:

$$
E_i = \text{LayerNorm}\big(\, \text{Tok}[\,t_i\,] + \text{Seg}[\,s_i\,] + \text{Pos}[\,i\,] \,\big)
$$

where:

- $$t_i$$ is the token's id (for example 3899 for "dog"), and $$\text{Tok}$$ is the token table, 30,522 rows of 768 numbers;
- $$s_i$$ is the segment (A or B), and $$\text{Seg}$$ is the segment table, 2 rows of 768 numbers;
- $$i$$ is the position (0 to 511), and $$\text{Pos}$$ is the position table, 512 rows of 768 numbers;
- $$\text{Tok}[\,t_i\,]$$ means "row $$t_i$$ of the table", a simple lookup;
- $$\text{LayerNorm}$$ is the same normalisation as inside the layers.

{{FIG:p2_embed_sum|The real input for the Figure 2 pair. Each token looks up three vectors (its token id, its segment, its position), the three are added, then normalised. Note that the real tokenizer keeps "playing" as one token, so there are 10 tokens, not the 11 drawn in the paper.}}

Let us follow one token through this step with real numbers: "dog" in the Figure 2 pair (token id 3899, segment A, position 2). Its input vector is

$$
E_{\text{dog}} = \text{LayerNorm}\big(\text{Tok}[3899] + \text{Seg}[A] + \text{Pos}[2]\big)
$$

All three tables are learned during pre-training. The first 6 of the 768 numbers:

```text
Tok[3899]           [-0.015,  0.012,  0.009, -0.014, -0.024, -0.009]  ...
Seg[A]              [ 0.000,  0.011,  0.004,  0.002,  0.001, -0.011]  ...
Pos[2]              [-0.011, -0.002, -0.012, -0.022, -0.010,  0.012]  ...
sum                 [-0.026,  0.021,  0.001, -0.035, -0.034, -0.008]  ...
mean of all 768 numbers of the sum: -0.0185; spread (standard deviation): 0.0517
(sum - mean)/spread [-0.141,  0.773,  0.382, -0.309, -0.292,  0.200]  ...
x gamma + beta      [-0.156,  0.665,  0.352, -0.178, -0.324,  0.166]  ...   (LayerNorm output)
model.embeddings    [-0.156,  0.665,  0.352, -0.178, -0.324,  0.166]  ...   max |difference| 0.0e+00
```

LayerNorm, written out for one vector $$x$$ of $$H$$ numbers:

$$
\mu = \frac{1}{H}\sum_{i=1}^{H} x_i, \qquad \sigma = \sqrt{\frac{1}{H}\sum_{i=1}^{H} (x_i - \mu)^2}, \qquad \text{LayerNorm}(x)_i = \gamma_i \, \frac{x_i - \mu}{\sigma} + \beta_i
$$

where $$\mu$$ is the mean, $$\sigma$$ the spread, and $$\gamma$$, $$\beta$$ are two learned vectors of $$H$$ numbers (a scale and a shift). Check the second number by hand: $$(0.021 - (-0.0185)) / 0.0517 = 0.764$$, close to the printed 0.773 (the printed inputs are rounded to three decimals). Our hand computation matches the model's own embedding layer exactly (difference 0.0).

{{FIG:p2_embed_numbers|The three lookups for "dog", number by number (first 6 of 768). Blue is positive, orange negative, darker is larger. They are added, then LayerNorm rescales the sum to mean 0 and spread 1 and applies the learned scale and shift.}}

Notice the sizes: the three vectors are small (lengths 1.069, 0.897 and 0.494), and the sum has length 1.522. After LayerNorm the vector has length 16.659. LayerNorm does not keep vectors short. It puts every token on the same footing, whatever the size of its raw lookups.

{{SCENE:pp_bt_sum|The input vector of "dog", built from its three lookups. The arrows have their real lengths, and the green one is the sum, 1.522 long. Press "LayerNorm": the picture zooms out, because the vector grows to 16.659. Drag to see the three directions.}}

The paper says "summing". The released model also applies **LayerNorm** after the sum (and **dropout** during training), which the paper does not mention in this paragraph. To check exactly what happens, we rebuilt the input embeddings from the model's own three tables and compared them with the model's embedding layer:

```python
E = model.embeddings
s = E.word_embeddings(ids) + E.token_type_embeddings(seg) + E.position_embeddings(pos)
mine = E.LayerNorm(s)
theirs = E(input_ids=ids, token_type_ids=seg)
```

```text
== 4. input embedding = LayerNorm(token + segment + position) ==
  tables: token (30522, 768), segment (2, 768), position (512, 768)
  output shape (1, 10, 768) (1 sequence, 10 tokens, 768 numbers each)
  max |difference|, our LayerNorm(sum) vs the model: 0.00e+00
  max |difference|, plain sum without LayerNorm vs the model: 9.15
```

> [!DEFINITION] Dropout
> During training, randomly setting some numbers to zero (10% of them in BERT) so the model cannot rely too much on any single number. It is switched off when the model is used, which is why our check (done in evaluation mode) has no dropout.

With LayerNorm, the difference is exactly zero: this is the model's embedding layer, bit for bit. Without LayerNorm, values differ by up to 9.15. So the precise rule is "sum, then LayerNorm". 

A note on positions: the original Transformer (Vaswani et al., 2017) used fixed sine and cosine patterns for positions. BERT instead **learns** its position vectors; they are ordinary weights in a table of 512 rows. Appendix A.2 says the last 10% of pre-training used length 512 "to learn the positional embeddings". [The training run](bert-the-training-run.md) shows why.

**Use case.** Every BERT-based system, from a spam filter to a search ranker, starts with exactly these three lookups. When an input is longer than 512 tokens, there is no position vector for token 513, so long documents must be cut into pieces. This is one of BERT's [practical limits](bert-what-it-cannot-do.md).

## The outputs: C, Tᵢ and the pooler {§3}

After 12 layers, every token has an output vector of 768 numbers: **C** for `[CLS]`, and $$T_i$$ for token $$i$$. The paper uses C for whole-sequence tasks and the T vectors for token-level tasks.

There is one honest detail here. The paper defines C as the final hidden vector of `[CLS]`. The released code adds one more small layer on top of it, called the **pooler**: a 768 × 768 matrix and a `tanh`. Its comment in `modeling.py` says:

```python
# We "pool" the model by simply taking the hidden state corresponding
# to the first token. We assume that this has been pre-trained
first_token_tensor = tf.squeeze(self.sequence_output[:, 0:1, :], axis=1)
self.pooled_output = tf.layers.dense(first_token_tensor, config.hidden_size,
                                     activation=tf.tanh, ...)   # (initializer argument shortened)
```

The pooler has $$768^2 + 768 = 590{,}592$$ parameters. We checked the formula on the downloaded model:

```text
== 6. the [CLS] vector C and the released pooler ==
  C = final hidden vector of [CLS], shape (768,)
  pooler = tanh(W C + b), W shape (768, 768); max |difference| vs model.pooler_output: 0.00e+00
```

> [!DEFINITION] tanh
> A smooth function that squeezes any number into the range from -1 to 1. Large positive numbers become close to 1, large negative numbers close to -1.

So in the released model, $$\text{pooled} = \tanh(W C + b)$$. In the original pre-training code, the next sentence prediction layer reads this pooled vector (`model.get_pooled_output()` in `run_pretraining.py`), and so does the classifier in `run_classifier.py`. So it is trained during pre-training, through next sentence prediction. For understanding the paper, think of it as part of the small output layer on top of C.

> [!TIP] Try it yourself
> Three numbers for each vector: $$\text{Tok} = (1, 0, 2)$$, $$\text{Seg} = (0, 1, 0)$$, $$\text{Pos} = (1, 1, -2)$$. Add them and apply LayerNorm, with $$\gamma = 1$$ and $$\beta = 0$$.

<details><summary>The answer</summary>

The sum is $$(2, 2, 0)$$. Its mean is $$1.333$$. The distances from the mean are $$0.667$$, $$0.667$$ and $$-1.333$$, so the spread is $$\sqrt{(0.444 + 0.444 + 1.778)/3} = 0.943$$. The result is $$(0.707, 0.707, -1.414)$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - Each token gets **three** vectors: what it is, which text it is in, and where it stands. They are **added**, then LayerNorm is applied.
> - We rebuilt this step from the three tables. The difference from the model is exactly 0. Without LayerNorm it is up to 9.15.
> - The positions are **learned**, and the table has 512 rows. So BERT reads at most 512 tokens.
> - The outputs are $$C$$ for the whole input and $$T_i$$ for each token. The released code puts a small **pooler** on $$C$$.

## Check yourself

<details><summary>Why are the three vectors added and not laid side by side?</summary>

Side by side, the input would be three times as wide. Added, it stays at $$H$$ numbers, the width that every layer expects.

</details>

<details><summary>What goes wrong with 600 tokens?</summary>

There is no position vector for places 512 to 599. The text must be cut into pieces.

</details>

<details><summary>Who trains the pooler?</summary>

Next sentence prediction. In the original code, that task reads the pooled vector. Later the classifiers read it too.

</details>

We looked at a trained BERT. But every new BERT starts with random weights. Next: [how do you train a model that can see the answer?](part-3-pre-training.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [BERT code](https://github.com/google-research/bert/blob/master/modeling.py) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

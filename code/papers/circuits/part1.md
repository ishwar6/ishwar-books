---
title: "Reading Rules from the Weights"
description: "A trained model is a pile of numbers that nobody wrote. What does it mean to read its rules back out, and why does the paper start with models that are far too small to be useful?"
part: 1
covers: "Introduction, Model Simplifications"
date: 2026-10-12
tags: [interpretability, transformers, residual-stream, circuits]
---

A trained language model is a big pile of numbers. Even the small two-layer model in this series has 52 million of them. Nobody chose these numbers by hand: training found them. The model uses them to predict the next word, and it does this well. But if you ask "what rule did it learn?", the numbers do not say.

In December 2021, a team at Anthropic published a long web article, [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html). It tried to read the rules out of the numbers. It took the smallest transformers it could and wrote them in a new but exactly equal way. Then each one is a **sum of simple pieces** that you can read straight from the weights.

This page answers the first question: what does "reading the rules" mean, and which parts of a normal model must go before it works?

A few words on how to read. A teal box shows the paper's own words and what they mean. A yellow box explains one new word. All our measurements use small public models, run with the TransformerLens library on an ordinary computer.

## The paper {§Title}

> [!PAPER] · Title and authors
> [![The title, authors, affiliation (Anthropic) and date (Dec 22, 2021) of the paper](/img/papers/circuits/p1-title.png)](/img/papers/circuits/p1-title.png)
>
> **What it says:** the key word of the title is "framework". Twenty-five authors from Anthropic wrote it, and it is dated 22 December 2021.
>
> **What it means:**
>
> A framework is not a new machine. It is a new way to write an old machine down. Think of a map of the city you already live in: the streets stay the same, but now you can find your way.
>
> So the paper does not train a new kind of model. It writes the usual transformer in a different but exactly equal form, a set of equations and names that a person can read. The paper's findings are not added on top. They fall out of that new way of writing.
>
> The same vocabulary then carried a long series from the same group: induction heads, superposition, sparse autoencoders and circuit tracing. [They all build on](part-7-after-the-paper.md) the words set out here.

A **circuit** is a small part of a network that does one understandable job, such as "after the word *Barack*, predict *Obama*". The word comes from earlier work, [the Distill Circuits thread](https://distill.pub/2020/circuits/), which found such parts inside an image network.

> [!DEFINITION] Token
> One unit of text that a language model reads. A token is a word, a piece of a word, or a symbol. " Barack" (with its leading space) is one token. "Dursley" might be three: "D", "urs", "ley". The model never sees letters, only token numbers.

> [!DEFINITION] Vocabulary
> The fixed list of all tokens a model knows. Each token has a number, its index in the list. The small models in this series have a vocabulary of 48,262 tokens; GPT-2 has 50,257.

## Why reverse-engineer a model? {§Introduction}

> [!PAPER] · Introduction
> [![The introduction paragraph defining mechanistic interpretability as reverse engineering, like turning binaries into source code](/img/papers/circuits/p1-intro-reverse.png)](/img/papers/circuits/p1-intro-reverse.png)
>
> **What it says:** large language models keep surprising their own builders. New abilities and harmful behaviours are sometimes found years after training. One answer is **mechanistic interpretability**: reverse-engineering "the detailed computations performed by transformers", the way a programmer turns binaries back into source code.
>
> **What it means:**
>
> A **compiler** turns readable source code into a binary file that a computer runs but a person cannot read. If you only have the binary, you **reverse engineer** it: you work back from the bytes to what the program does.
>
> A trained transformer is in the same place. Training is the compiler, the weights are the binary, and nobody ever wrote the source code. Mechanistic interpretability tries to recover it.
>
> This sets a high goal. A rough story, such as "the model looks at *Barack*", is not enough. The goal is the exact computation, in a form a person can read.

{{FIG:p1_reverse|This is the comparison the paper makes. At the top, a compiler turns readable source code into an unreadable binary (the bytes shown are the real first bytes of the Python program), and reverse engineering goes back. At the bottom, training turns an unknown algorithm into weights (the 52 million numbers of the two-layer model we use; the first three are shown), and mechanistic interpretability tries to go back.}}

> [!DEFINITION] Mechanistic interpretability
> Mechanistic interpretability means explaining a neural network by finding the exact steps it computes. The steps are described with its weights and its inner signals. It is like explaining a program by reading its code. "Mechanistic" means that we describe the mechanism, not only the behaviour.

> [!DEFINITION] Weights (parameters)
> Weights are the numbers inside a network that training adjusts. A weight matrix is a table of such numbers. "Reading a rule from the weights" means finding the rule by looking at these tables, without running the model on any text.

Why want this? The paper's answer is safety. If we could read the algorithm, we could explain known problems and find new ones. Perhaps we could even foresee the problems of bigger models that do not exist yet.

### Start with the smallest models {§Introduction}

Modern models are huge, so the authors "start with the simplest possible models and work our way up": transformers with **two layers or fewer** and **only attention blocks**. The plan is to find simple patterns in these toy models, then look for them in big ones. [The follow-up paper](https://arxiv.org/abs/2209.11895) did that.

The paper's summary of results has one finding per model size:

- **Zero layers:** the model learns **bigram** statistics, readable straight from the weights ([a table of word pairs](circuits-zero-layers-a-table-of-word-pairs.md)).
- **One layer:** the model learns bigrams plus **skip-trigrams**, patterns "A … B C" where token A earlier and token B now make C more likely ([one-layer models](part-4-one-layer-models.md)).
- **Two layers:** heads combine into **induction heads**, which continue a pattern seen earlier in the text ([induction heads](part-6-induction-heads.md)).

{{FIG:p1_ladder|The ladder that the paper climbs. Each model adds one layer of attention heads (eight in our models). Each step adds a new kind of rule. This series follows the same ladder.}}

> [!DEFINITION] Bigram
> A pair of tokens that follow each other, such as "Hong Kong". **Bigram statistics** are the probabilities of the next token given only the current token: how often "Kong" comes after "Hong". A bigram model ignores everything earlier in the text.

> [!DEFINITION] Layer and attention head
> A transformer is a stack of **layers**. Here each layer is a group of **attention heads** running side by side. A head lets each token look at earlier tokens and copy some information from them. For now, a head is just "a box that reads a vector and adds something to it". A later page [opens one up](part-2-one-attention-head.md).

## The simplifications {§Model Simplifications}

> [!PAPER] · Model Simplifications
> [![The Model Simplifications paragraphs: attention-only transformers, no biases, no layer normalization](/img/papers/circuits/p1-simplifications.png)](/img/papers/circuits/p1-simplifications.png)
>
> **What it says:** the paper makes one big change: it removes the MLP layers. One reason is that the authors "had much less success in understanding MLP layers". It also makes two small changes, but only in the equations. It leaves out biases and layer norm, because both can be folded into the weights (layer norm only up to a scale).
>
> **What it means:**
>
> Think of a recipe with only two kinds of steps: "multiply by" and "add". You can merge and reorder such steps freely, and the dish stays the same. Without MLPs and layer norm, almost every step in the model is a matrix multiplication or an addition.
>
> That is the property the whole paper needs. It lets the model split into a sum of pieces that can each be read alone. A non-linear step in the middle would mix the pieces, and the split would fail.
>
> The three changes do not cost the same. The big one is a real loss; the two small ones cost almost nothing. We take them one at a time.

A normal transformer layer (GPT-2, for example) has layer normalization, attention heads, an MLP, and biases inside each. The paper's equations keep only the attention heads.

{{FIG:p1_simplify|On the left is a standard GPT-2 style block, with layer norm, attention heads with biases, an addition, a second layer norm, an MLP with biases and a second addition. On the right, the paper's toy block keeps only the attention heads and the addition. The dashed red parts are removed.}}

### 1. No MLP layers: the big change

> [!DEFINITION] MLP layer
> MLP stands for "multi-layer perceptron". In a transformer, an MLP takes each token's vector and multiplies it by a big matrix, to about 4 times the width. Then it applies a non-linear function such as GeLU to every number. A second matrix brings the vector back to the original width. It works on each token separately.
>
> In GPT-2 small, one MLP has 2 × 768 × 3,072 = 4.7 million weights. That is twice as many as the four 768 × 768 attention matrices of the same layer.

**Why remove it.** Attention heads raise new questions, and studying them alone answers these cleanly. And, honestly, MLPs were much harder to understand. Their non-linear function breaks the "sum of pieces" picture.

**What it costs.** It costs a lot, and the paper calls it "a major weakness". These models are toys. They learn real behaviours, such as copying, but real models have MLPs. Later work [went back to them](part-7-after-the-paper.md).

### 2. No biases: a free change

> [!DEFINITION] Bias
> A bias is an extra vector added after a matrix multiplication, as in $$y=Wx+b$$. It lets a layer output something even when its input is zero.

**Why remove it.** A bias can always be turned into one more column of weights. Add an extra input number that is always 1, and put the bias in the matching column:

$$
W x+b\;=\;\begin{bmatrix}W&b\end{bmatrix}\begin{bmatrix}x\\1\end{bmatrix}
$$

Read it in words: multiplying the bigger matrix by the longer vector gives $$W x$$ (from the first columns) plus $$b\times1$$ (from the last column). Here $$W$$ is any weight matrix (say $$m\times n$$), $$x$$ is the input ($$n$$ numbers), $$b$$ is the bias ($$m$$ numbers). The new matrix $$[W\;b]$$ is $$m\times(n+1)$$.

A tiny check from our toy script, with $$W=\begin{bmatrix}2&1\\0&3\end{bmatrix}$$, $$b=(1,-1)$$ and $$x=(4,5)$$:

$$
\begin{aligned}
W x+b&=(13,15)+(1,-1)\\
&=(14,14)
\end{aligned}
$$

The bigger matrix times the longer vector gives the same answer:

$$
\begin{bmatrix}2&1&1\\0&3&-1\end{bmatrix}\begin{bmatrix}4\\5\\1\end{bmatrix}=\begin{bmatrix}14\\14\end{bmatrix}
$$

**What it costs.** It costs nothing. A model with biases is a model without biases plus one always-1 dimension. The paper adds that in attention-only models the biases mostly act like a fixed bias on the final scores. We see exactly that [in a real model](circuits-the-stream-is-a-sum.md).

### 3. No layer normalization: almost free

> [!DEFINITION] Layer normalization (layer norm)
> Layer norm is a step that rescales each token's vector before a layer uses it. It subtracts the vector's mean and divides by its size (its standard deviation). Then it multiplies by learned weights and adds a learned bias. It keeps the numbers in a steady range during training.

**Why remove it.** The learned multiply-and-add part is linear, so it can be merged into the next matrix. What is left, "divide by the size", changes a vector's scale but not its direction: layer norm folds into nearby weights "up to a variable scaling".

**What it costs.** It costs very little. TransformerLens does this folding when it loads a model. We loaded `attn-only-2l` folded and unfolded, ran both on the same 31-token prompt, and compared every output log-probability:

```text
== 2. FOLDING LAYER NORM INTO THE WEIGHTS
  prompt has 31 tokens; largest change in any log-probability after folding: 7.82e-05
```

A change of 0.00008 is rounding noise: the folded model is the same model. The division by the size cannot be folded. It is one positive number per token: it changes the length of the vector, not its direction. It still matters, because it can change the attention scores and the final probabilities. So when we split the model into pieces, we take this number from a real run and hold it fixed.

> [!TAKEAWAYS]
> - **Mechanistic interpretability** reverse-engineers the exact computation inside a network, like turning a binary back into source code.
> - The paper starts small: transformers with zero, one and two layers, and attention only.
> - Dropping the MLP layers is a real loss. The paper calls it "a major weakness".
> - Dropping biases is free, because a bias is one more column of weights for an input that is always 1.
> - Dropping layer norm is almost free. Folding it into the weights changed no log-probability by more than 0.00008.

## Check yourself

<details>
<summary>The paper does not build a new model. So what is new in it?</summary>

A new way to write the usual model. The equations give the same outputs. But in the new form the model is a sum of pieces, and a person can read each piece alone.

</details>

<details>
<summary>Why is an MLP layer a problem for this plan, when a bias is not?</summary>

A bias folds into a matrix, so the model stays a chain of multiplications and additions. An MLP applies a non-linear function to its numbers. Such a step mixes the pieces, and the sum can no longer be split.

</details>

<details>
<summary>A model finds that "Obama" follows "Barack". Which of the three model sizes is enough for this?</summary>

Zero layers. The rule uses only the current token, so it is a bigram.

</details>

**Try it yourself.** Take $$W=\begin{bmatrix}1&2\\0&1\end{bmatrix}$$, $$b=(3,0)$$ and $$x=(1,1)$$. Compute $$W x+b$$. Then fold $$b$$ into a third column, add a 1 to $$x$$, and check that you get the same vector. (Both give $$(6,1)$$.)

Next: with the extra parts gone, the whole model fits in [four short equations](circuits-the-model-in-four-equations.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Model Simplifications" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [the Distill Circuits thread](https://distill.pub/2020/circuits/)

<!--PAGE
slug: circuits-the-model-in-four-equations
title: "A Whole Transformer in Four Equations"
description: "Embed, add, add again, unembed. We take a language model apart into four lines, give every symbol a shape, and run them by hand on a vocabulary of four words."
covers: "High-Level Architecture"
-->

Give a model the word "the". A moment later it says: "cat", probability 0.61. What happened in between?

In code, a transformer fills several files. On paper it is four short equations. This page goes through them one at a time, with a toy model so small that you can do every step with a pencil. Our toy knows four words: the, cat, dog, sat.

The models here are **attention-only**: they have no MLP layers, the blocks that work on each token alone. The page on [reading rules from the weights](part-1-the-residual-stream.md) explains why the paper removes them.

## The model in four equations {§High-Level Architecture}

Now the model itself. The paper studies **autoregressive, decoder-only** transformers like GPT-3: models that read text left to right and predict the next token. Here is the paper's own drawing.

> [!PAPER] · High-Level Architecture
> [![The paper's diagram of a transformer with its four equations, from x0 = W_E t to T(t) = W_U x_{-1}](/img/papers/circuits/p1-architecture.png)](/img/papers/circuits/p1-architecture.png)
>
> **What it says:** a transformer "starts with a token embedding, followed by a series of residual blocks, and finally a token unembedding". The drawing writes this as four equations, bottom to top: embed, add every head's output, add the MLP's output, unembed.
>
> **What it means:**
>
> Read the drawing from the bottom up. The token enters at the bottom and becomes a vector. One vertical line then carries that vector to the top, where it becomes a score for every possible next token.
>
> Every block on the way takes its input from that line and puts its output back with a "+". No block replaces the vector; each one only adds to it. That line is the **residual stream**, and the whole paper is built on it.
>
> The drawing has a row for MLPs. Attention-only models do not have that row, so for us only the attention row stays.

We now go through the equations one at a time. The real model we use is `attn-only-2l` from TransformerLens. It has two layers with eight heads each. It was trained on web text and code, in the style of the paper. Here are its sizes:

```python
from transformer_lens import HookedTransformer
model = HookedTransformer.from_pretrained('attn-only-2l', device='cpu')
for name in ['W_E', 'W_pos', 'W_U', 'W_Q', 'W_K', 'W_V', 'W_O']:
    print(name, tuple(getattr(model, name).shape))
```

```text
attn-only-2l: layers=2 heads/layer=8 d_model=512 d_head=64 n_vocab=48262 n_ctx=1024 attn_only=True params=52,094,086
  attn-only-2l W_E: (48262, 512)
  attn-only-2l W_pos: (1024, 512)
  attn-only-2l W_U: (512, 48262)
  attn-only-2l W_Q: (2, 8, 512, 64)
  attn-only-2l W_K: (2, 8, 512, 64)
  attn-only-2l W_V: (2, 8, 512, 64)
  attn-only-2l W_O: (2, 8, 64, 512)
  W_E + W_U hold 49,420,288 of 52,094,086 parameters
```

One warning. The paper writes vectors as **columns** ($$W x$$); TransformerLens writes them as **rows** ($$x W$$). So every TransformerLens matrix is the **transpose** of the paper's: the paper's $$W_{\mathrm{E}}$$ is 512 × 48,262, TransformerLens stores 48,262 × 512. In the text we always use the paper's shapes. Notice also that 95% of the weights sit in the embedding and unembedding; the sixteen heads are small.

> [!DEFINITION] Dimension and $$d_\text{model}$$
> A vector's **dimension** is how many numbers it has; each position is also called a dimension ("dimension 3"). $$d_\text{model}$$ is the width of the stream: 512 in our small models, 768 in GPT-2 small.

### Equation 1: the embedding

The model cannot do maths on words, so the first step turns each token into a vector of 512 numbers.

$$
x_0=W_{\mathrm{E}}\,t
$$

Here is what each symbol means:

- $$t$$ is the token, written as a **one-hot vector**. It has 48,262 numbers, all 0 except a single 1 at the token's index. Its shape is $$n_\text{vocab}=48{,}262$$.
- $$W_{\mathrm{E}}$$ is the **embedding matrix**, with one column per token. Its shape is $$d_\text{model}\times n_\text{vocab}=512\times48{,}262$$.
- $$x_0$$ is the result, the token's starting vector in the residual stream. Its shape is $$d_\text{model}=512$$.

> [!DEFINITION] One-hot vector
> A one-hot vector is a vector of zeros with a single 1. It is a way to write "token number $$k$$" so that a matrix can use it: the 1 sits at position $$k$$.

> [!DEFINITION] Embedding
> An embedding is the vector a model uses to stand for a token. The **embedding matrix** $$W_{\mathrm{E}}$$ stores one such vector per token in the vocabulary, learned in training.

**Derivation.** Why does multiplying by a one-hot vector give "the token's vector"? Write out the matrix-vector product for output number $$i$$:

$$
(W_{\mathrm{E}} t)_i=\sum_{j=1}^{n_\text{vocab}}(W_{\mathrm{E}})_{i j}\,t_j
$$

Every $$t_j$$ is 0 except $$t_k=1$$, where $$k$$ is our token. So every term of the sum is 0 except one:

$$
(W_{\mathrm{E}} t)_i=(W_{\mathrm{E}})_{i k}\cdot1=(W_{\mathrm{E}})_{i k}
$$

That is true for every row $$i$$. So $$W_{\mathrm{E}} t$$ is simply **column $$k$$ of $$W_{\mathrm{E}}$$**. The multiplication is a lookup.

**Toy example.** Take a vocabulary of four tokens (the, cat, dog, sat) and a stream of only 3 dimensions. Our toy script uses this $$W_{\mathrm{E}}$$ (3 × 4), with one column per token:

$$
W_{\mathrm{E}}=\begin{bmatrix}1&0&0&0\\0&1&1&0\\0&0&1&1\end{bmatrix}
$$

The token "the" is the one-hot vector

$$
t_\text{the}=\begin{bmatrix}1\\0\\0\\0\end{bmatrix}
$$

So its starting vector is

$$
x_0=W_{\mathrm{E}}\,t_\text{the}=\begin{bmatrix}1\\0\\0\end{bmatrix}
$$

{{FIG:p1_onehot|This is Equation 1 worked by hand. The one-hot vector for "the" has a 1 in position 1, so the product keeps column 1 of W_E and throws away the other columns. The result (1, 0, 0) is the vector that stands for "the".}}

**Why write it this way, and what is it useful for?** Code does a lookup, not a multiplication. The paper writes the multiplication on purpose. It makes the embedding a **linear map** like every other step, so it can be multiplied with later matrices. The product $$W_{\mathrm{U}} W_{\mathrm{E}}$$ turns out to be [a table of word pairs](circuits-zero-layers-a-table-of-word-pairs.md).

> [!DEFINITION] Linear map
> A linear map is a function $$f$$ that respects addition and scaling: $$f(a+b)=f(a)+f(b)$$ and $$f(c\,a)=c\,f(a)$$. Multiplying by a matrix is always a linear map, and every linear map between vectors can be written as a matrix. Linear maps are the easiest functions to take apart, because you can handle each piece of the input separately and add up the results.

The real model also adds a **position embedding** from a 1024 × 512 table `W_pos` ("this is position 31"). The paper's own models do not put the position into the stream. They give it only to the queries and keys. So in our checks, we treat it as one more piece.

### Equation 2: each layer adds to the stream

$$
x_{i+1}=x_i+\sum_{h\in H_i}h(x_i)
$$

Here is what each symbol means:

- $$x_i$$ is the residual stream vector before layer $$i$$. Its shape is 512 numbers, and there is one such vector per token position.
- $$H_i$$ is the set of attention heads in layer $$i$$: eight heads in our model.
- $$h(x_i)$$ is what head $$h$$ computes from the stream. Its shape is 512, the same as the stream, so it can be added.
- $$x_{i+1}$$ is the stream after the layer.

> [!DEFINITION] Residual stream
> The residual stream is the running vector, one per token position, that flows from the embedding to the unembedding. Every layer reads it and adds its own output to it. The paper's definition: the residual stream "is simply the sum of the output of all the previous layers and the original embedding".

In words: **every head reads the stream, computes something, and adds its result back**. Nothing is overwritten or multiplied. The plus sign is the **residual connection** from [ResNets](https://arxiv.org/abs/1512.03385). (A head also looks at the stream at [earlier positions](circuits-a-head-moves-information.md). Here we only need that its output is added.)

The paper's third equation, $$x_{i+2}=x_{i+1}+m(x_{i+1})$$, is the same "read, compute, add" for an MLP $$m$$. Attention-only models simply do not have it.

### Equation 4: the unembedding

$$
T(t)=W_{\mathrm{U}}\,x_{-1}
$$

Here is what each symbol means:

- $$x_{-1}$$ is the stream after the last layer (index $$-1$$ means "the last one", as in Python). Its shape is 512.
- $$W_{\mathrm{U}}$$ is the **unembedding matrix**, with one row per token. Its shape is $$n_\text{vocab}\times d_\text{model}=48{,}262\times512$$.
- $$T(t)$$ is a vector of **logits**, one score per token in the vocabulary. Its shape is 48,262. ($$T$$ stands for "transformer", because the whole model is the function $$T$$.)

> [!DEFINITION] Logit
> A logit is a raw score for one possible next token, any real number. Higher means "more likely". Logits are turned into probabilities by the **softmax**.

> [!DEFINITION] Softmax
> Softmax is the function that turns a list of scores $$z_1,\dots,z_n$$ into probabilities: $$\operatorname{softmax}(z)_b=e^{z_b}/\sum_c e^{z_c}$$. Each result is between 0 and 1, and they add up to 1. Bigger scores get bigger probabilities.

> [!DEFINITION] Unembedding
> The unembedding is the last matrix of the model, $$W_{\mathrm{U}}$$. Row $$b$$ of $$W_{\mathrm{U}}$$ is a direction in the stream. The logit for token $$b$$ is the dot product of that row with the final stream vector. So "how much the stream points in direction $$b$$" becomes "how likely token $$b$$ is next".

**Toy example.** In our 3-dimensional toy, take this $$W_{\mathrm{U}}$$ (4 × 3), one row per possible next token:

$$
W_{\mathrm{U}}=\begin{bmatrix}0&0&1\\2&0&0\\1&0&0\\0&2&0\end{bmatrix}
\begin{matrix}\leftarrow\text{the}\\\leftarrow\text{cat}\\\leftarrow\text{dog}\\\leftarrow\text{sat}\end{matrix}
$$

With no layers at all, $$x_{-1}=x_0=(1,0,0)$$, the vector of "the". Each logit is one row of $$W_{\mathrm{U}}$$ times that vector:

$$
\begin{aligned}
W_{\mathrm{U}} x_0&=(0\cdot1,\;2\cdot1,\;1\cdot1,\;0\cdot1)\\
&=(0,2,1,0)
\end{aligned}
$$

The softmax turns these scores into probabilities. The four exponentials are $$e^0=1$$, $$e^2=7.389$$, $$e^1=2.718$$ and $$e^0=1$$, which add up to 12.107. Dividing each by 12.107:

```text
  logits = W_U x0 = [0.0, 2.0, 1.0, 0.0]
  softmax(logits) = [0.083, 0.61, 0.225, 0.083]  -> after "the": the 0.083, cat 0.610, dog 0.225, sat 0.083
```

So this toy model says: after "the", the next word is "cat" with probability 0.61.

**What it is useful for.** The unembedding is linear too. So if the stream is a sum of pieces, the logits are the same sum of pieces.

Here is the whole real model in one picture, with the paper's shapes.

{{FIG:p1_pipeline|This is the two-layer model as the paper sees it. One vertical line, the residual stream, carries 512 numbers per token from the embedding to the unembedding. Each layer's eight heads read the stream and add their outputs at a + node. Nothing on the line itself is ever transformed.}}

> [!TAKEAWAYS]
> - **Equation 1**, $$x_0=W_{\mathrm{E}} t$$, looks up one column of the embedding matrix.
> - **Equation 2**, $$x_{i+1}=x_i+\sum_h h(x_i)$$, says that every head adds its result to the stream. Nothing is overwritten.
> - **Equation 3** is the same for an MLP layer. Attention-only models do not have it.
> - **Equation 4**, $$T(t)=W_{\mathrm{U}} x_{-1}$$, turns the last stream vector into one score for each possible next token.
> - In our two-layer model, the embedding and the unembedding hold 95% of the weights.

## Check yourself

<details>
<summary>Why does the paper write the embedding as a multiplication, when code does a lookup?</summary>

The result is the same column. But as a multiplication it is a linear map, and we can multiply it with the matrices that come later.

</details>

<details>
<summary>The token is "dog" in our toy, with no layers. What are the logits?</summary>

Column 3 of $$W_{\mathrm{E}}$$ is $$(0,1,1)$$. Each row of $$W_{\mathrm{U}}$$ times this vector gives the: 1, cat: 0, dog: 0, sat: 2. So "sat" wins.

</details>

<details>
<summary>What does Equation 2 forbid?</summary>

Changing what is already in the stream. A layer can only add a vector to it.

</details>

**Try it yourself.** Do the same for the token "cat" in the toy. Find its column in $$W_{\mathrm{E}}$$, multiply by $$W_{\mathrm{U}}$$, and take the softmax. (The logits are $$(0,0,0,2)$$, so "sat" gets $$7.389/10.389=0.711$$.)

Next: Equation 2 only ever adds. That small fact lets us [ask each head for its share of the answer](circuits-the-stream-is-a-sum.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "High-Level Architecture" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-the-stream-is-a-sum
title: "Who Wrote the Answer? The Stream Is a Sum"
description: "A model finishes a name with 99% confidence. Because its layers only ever add, we can split that answer into 21 shares and see which head gave almost half of it."
covers: "Virtual Weights and the Residual Stream as a Communication Channel"
-->

Give our small two-layer model a sentence that ends with *"Mr and Mrs D‑urs"*. It answers "ley", with probability 0.988. Sixteen attention heads took part. Which of them knew the answer?

In most networks this question has no clean reply, because every layer changes what the last one made. In a transformer it has an exact reply, in numbers. This page shows why, and then asks the sixteen heads.

Two terms first. The **residual stream** is the running vector, one for each token, that flows from the first step of the model to the last. An **attention head** reads that vector and adds a vector of its own.

## The residual stream as a communication channel {§Virtual Weights and the Residual Stream}

> [!PAPER] · Virtual Weights and the Residual Stream as a Communication Channel
> [![The paragraph defining the residual stream as the sum of all previous outputs and a communication channel](/img/papers/circuits/p1-residual-stream.png)](/img/papers/circuits/p1-residual-stream.png)
>
> **What it says:** the residual stream "is simply the sum of the output of all the previous layers and the original embedding". It is a "communication channel" that does no processing itself.
>
> **What it means:**
>
> The usual picture of a deep network is a pipeline. Each layer takes the data, changes it and hands it on, like workers on an assembly line.
>
> The paper's picture is a shared whiteboard in a meeting room. Every layer reads the same board and writes on it. What one layer writes stays there for every later layer, unless another layer wipes it.
>
> So the stream itself does no work. It only carries messages between layers. The derivation shows that this picture is exact, not only a comparison.

### Derivation: the stream is a sum

The claim follows from one rule: each layer adds its heads' outputs to the stream. (We write $$h(x)$$ for short. A head can also read the vectors of earlier tokens, but here we need only what it adds at one place.)

Here $$x_0$$ is the embedding, $$h(x)$$ is what head $$h$$ writes, and $$H_0$$, $$H_1$$ are the heads of the two layers. Layer 0 gives

$$
x_1=x_0+\sum_{h\in H_0}h(x_0)
$$

Layer 1 gives

$$
x_2=x_1+\sum_{h\in H_1}h(x_1)
$$

Now replace $$x_1$$ in the second line by the right side of the first line:

$$
\begin{aligned}
x_2&=\underbrace{x_0}_{\text{embedding}}\\
&\quad+\underbrace{\sum_{h\in H_0}h(x_0)}_{\text{8 heads of layer 0}}\\
&\quad+\underbrace{\sum_{h\in H_1}h(x_1)}_{\text{8 heads of layer 1}}
\end{aligned}
$$

That is the whole proof. The final stream is the embedding plus the output of every head, each added once. The real model also has the position embedding and one output bias per layer. So the final vector at one position has $$1+1+8+1+8+1=20$$ pieces.

**Why this is special.** In most networks the output of one layer goes through a non-linear function before the next layer sees it. Then the pieces cannot be pulled apart. In the transformer, nothing is ever applied to the stream itself; layers only add to it. Even ResNets apply non-linear functions on their residual path.

**Toy example.** In our 3-dimensional toy, say head 1 writes $$(0,0.5,0)$$ and head 2 writes $$(0.2,0,-0.3)$$:

$$
\begin{aligned}
x_\text{final}&=\begin{bmatrix}1\\0\\0\end{bmatrix}+\begin{bmatrix}0\\0.5\\0\end{bmatrix}+\begin{bmatrix}0.2\\0\\-0.3\end{bmatrix}\\
&=\begin{bmatrix}1.2\\0.5\\-0.3\end{bmatrix}
\end{aligned}
$$

Now turn this vector into scores. The **unembedding** $$W_{\mathrm{U}}$$ has one row per word, and each row gives one score, a **logit**. Our toy has four words (the, cat, dog, sat):

$$
W_{\mathrm{U}}=\begin{bmatrix}0&0&1\\2&0&0\\1&0&0\\0&2&0\end{bmatrix}
\begin{matrix}\leftarrow\text{the}\\\leftarrow\text{cat}\\\leftarrow\text{dog}\\\leftarrow\text{sat}\end{matrix}
$$

Now apply the unembedding. Because $$W_{\mathrm{U}}$$ is linear, $$W_{\mathrm{U}}(a+b+c)=W_{\mathrm{U}} a+W_{\mathrm{U}} b+W_{\mathrm{U}} c$$, so the logits split into one piece per writer:

$$
\begin{aligned}
W_{\mathrm{U}} x_\text{final}&=\underbrace{(0,2,1,0)}_{W_{\mathrm{U}} x_0}\\
&\quad+\underbrace{(0,0,0,1)}_{W_{\mathrm{U}} h_1}\\
&\quad+\underbrace{(-0.3,0.4,0.2,0)}_{W_{\mathrm{U}} h_2}\\
&=(-0.3,2.4,1.2,1.0)
\end{aligned}
$$

{{FIG:p1_sum|At the top, the final stream is the sum of what the embedding and the two heads wrote. At the bottom, multiplying each piece by W_U gives each piece's own logits, and they add up to the real logits. "cat" wins with 2.4, and we can see that 2.0 of it came from the embedding and 0.4 from head 2.}}

**What it is useful for.** If the logits are a sum, you can ask **which piece pushed which token up**. In the toy, "cat" gets 2.4: 2.0 from the token itself, 0.4 from head 2. This is called **direct logit attribution**.

### Check it on the real model

Now test both claims on `attn-only-2l`. The prompt is the opening sentence of a well-known novel, cut off halfway through a name it has already used: *"Mr and Mrs Dursley, of number four, Privet Drive, were proud to say that they were perfectly normal. Mr and Mrs Durs"*. We split the stream at the last position into its 20 pieces and add them up (a shortened version of `circuits_part1.py`):

```python
logits, cache = model.run_with_cache(tokens)       # run once, keep every inner signal
pos = tokens.shape[1] - 1                          # the last position ("urs")
parts = [cache['hook_embed'][0, pos], cache['hook_pos_embed'][0, pos]]
for L in range(2):
    z = cache[f'blocks.{L}.attn.hook_z'][0, pos]   # [8, 64]: each head's result vector
    for h in range(8):
        parts.append(z[h] @ model.W_O[L, h])       # what head L.h writes: 512 numbers
    parts.append(model.b_O[L])                     # the layer's output bias
real = cache['blocks.1.hook_resid_post'][0, pos]   # the real final stream vector
print((sum(parts) - real).abs().max())
```

In words: `run_with_cache` runs the model once and keeps every inner signal. The first two pieces are the token and position embeddings. For each head, `hook_z` holds its 64-number result, and multiplying by its output matrix `W_O` gives the 512 numbers it writes. Each layer also adds a bias `b_O`. Finally we compare the sum with the real vector.

```text
== 3. THE RESIDUAL STREAM AT THE LAST POSITION, TAKEN APART (attn-only-2l)
  last tokens: ['.', ' Mr', ' and', ' Mrs', ' D', 'urs']  -> model predicts 'ley'
  top 5: 'ley' 0.988, 'leys' 0.005, 'ki' 0.000, 'y' 0.000, 'a' 0.000
  20 parts; |sum of parts - real residual vector| max = 2.38e-06; ||x_final|| = 21.37
  first 4 coordinates of the real vector: [-0.256, -0.06, -0.569, -0.621]
  first 4 coordinates of the sum:         [-0.256, -0.06, -0.569, -0.621]
```

The model finishes "Dursley" ("ley", probability 0.988). The 20 pieces add up to the real vector. The largest difference is 0.0000024, which is rounding noise. The stream really is a sum.

Now split the logit of "ley". One detail: before the unembedding, what is left of the last layer norm is "subtract the mean, divide by the size". Subtracting the mean is linear, so we apply it to each piece. The size is one number for the whole vector (0.945 here), so we divide every piece by it. Each piece's share is

$$
\begin{aligned}
\text{share of }p&=\frac{1}{0.945}\big(p-\text{mean}(p)\big)\\
&\qquad\cdot W_{\mathrm{U}}[\,:,\text{ley}\,]
\end{aligned}
$$

where $$W_{\mathrm{U}}[\,:,\text{ley}\,]$$ is the unembedding direction of "ley". The shares plus the unembedding bias add up to the real logit:

```text
  sum of all lines = 20.645; the model's real logit = 20.645
```

{{FIG:p1_dla|The logit of "ley" (20.65) split into 21 shares. One head of the second layer, head 1.6 (layer 1, head 6, both counted from 0), adds 9.63, almost half. The token embedding adds 2.22. The output bias of layer 1 and the unembedding bias add about 2.7 each, which is the paper's remark that biases mostly act like a fixed bias on the logits.}}

Head 1.6 does almost half of the work. Where is it looking?

```text
  head 1.6 at the last position attends to: position 6 'ley' 0.65, position 0 '<|BOS|>' 0.33, position 7 ',' 0.00
```

It looks back at the "ley" that followed "urs" the first time, and pushes "ley" up. So this head continues a pattern from earlier in the text. That is [an induction head](part-6-induction-heads.md), found here with nothing more than addition.

### Big is not the same as useful

The run also prints how long each written vector is. It is tempting to think that the longest vector matters most. Look at four of the 20 pieces:

| who wrote it | length of the vector | added to the logit of "ley" |
|---|---|---|
| head 1.6 | 12.25 | +9.630 |
| bias of layer 1 | 12.09 | +2.776 |
| head 1.7 | 9.75 | +0.255 |
| token embedding | 4.55 | +2.218 |

Head 1.7 writes a vector more than twice as long as the embedding. But it adds about a ninth as much to "ley". The length says how loudly a head speaks. The dot product with the "ley" direction says whether it speaks about "ley". Only the second one counts here.

### Linear and additive: the key property

> [!PAPER] · Virtual Weights and the Residual Stream as a Communication Channel
> [![The paragraph on the deeply linear, additive structure of the residual stream and its lack of a privileged basis](/img/papers/circuits/p1-linear.png)](/img/papers/circuits/p1-linear.png)
>
> **What it says:** every layer reads with one linear map and writes, by adding, with another. One consequence is that the stream "doesn't have a privileged basis".
>
> **What it means:**
>
> "Linear" and "additive" are two different gifts. Linear means each layer reads with a matrix, so we can multiply matrices across layers ([virtual weights](circuits-virtual-weights-and-bandwidth.md)). Additive means each layer writes by adding, so we can split the stream into pieces, as we just did.
>
> "No privileged basis" follows from the same two facts. The model never looks at one dimension of the stream on its own. It only reads through matrices and writes by adding. So we can rotate the whole stream, rotate every matrix that touches it to match, and the output stays the same.

> [!DEFINITION] Basis and privileged basis
> A **basis** is a set of directions used to write a vector as a list of numbers; the usual one is "dimension 1, dimension 2, ...". A basis is **privileged** when the model treats those exact directions specially. An MLP does this: its GeLU acts on each number on its own. The residual stream has no such function, so no direction is special: dimension 7 means nothing by itself.

**Derivation.** Let $$R$$ be a rotation: a square matrix with $$R^\top R=I$$ (turning back undoes turning). Rotate the stream: $$x'=R x$$. A reader with matrix $$W$$ is replaced by $$W'=W R^\top$$. Then the reader sees

$$
\begin{aligned}
W'x'&=(W R^\top)(R x)\\
&=W(R^\top R)x\\
&=W I x=W x
\end{aligned}
$$

This is exactly what it saw before. A writer $$W_{\mathrm{O}}$$ becomes $$R\,W_{\mathrm{O}}$$. Every number in the stream changes; every output stays the same.

**Toy example.** Turn the last two dimensions of our toy by 90 degrees. The word "cat" has the vector $$(0,1,0)$$:

$$
\begin{aligned}
R&=\begin{bmatrix}1&0&0\\0&0&-1\\0&1&0\end{bmatrix}\\
R\begin{bmatrix}0\\1\\0\end{bmatrix}&=\begin{bmatrix}0\\0\\1\end{bmatrix}
\end{aligned}
$$

The stream vector of "cat" is now a different list of numbers. We must turn the reader too:

$$
\begin{aligned}
W_{\mathrm{U}}R^\top&=\begin{bmatrix}0&-1&0\\2&0&0\\1&0&0\\0&0&2\end{bmatrix}\\
W_{\mathrm{U}}R^\top\begin{bmatrix}0\\0\\1\end{bmatrix}&=\begin{bmatrix}0\\0\\0\\2\end{bmatrix}
\end{aligned}
$$

The old model gives $$W_{\mathrm{U}}(0,1,0)^\top=(0,0,0,2)$$, the same four logits. "sat" still wins.

**Real model.** We rotated all 512 dimensions of `attn-only-1l` at random, together with every matrix that reads or writes the stream. Only the all-ones direction stays fixed, because layer norm uses it:

```text
== 7. ROTATE THE RESIDUAL STREAM (attn-only-1l)
  rotation is orthogonal: max |R R^T - I| = 1.3e-06; keeps ones: 8.6e-08
  every weight that touches the stream changed (mean |change| in W_E: 0.218)
  largest change in any output logit: 9.6e-05
```

**What it is useful for.** It is a warning: "dimension 7 of the stream" has no meaning of its own, since a rotated model with a different dimension 7 behaves identically. Study the **matrices** that read and write the stream, and their products.

> [!TAKEAWAYS]
> - The final stream is the embedding plus everything the layers wrote, each added once.
> - In our model that is 20 pieces. They add up to the real vector, with an error of 0.0000024.
> - The logits split the same way. Of the 20.645 points for "ley", head 1.6 gave 9.63.
> - A long vector is not always a useful one. Head 1.7 wrote a long vector and gave 0.255.
> - No dimension of the stream is special. Turning the whole stream of a one-layer model moved no logit by more than 0.0001.

## Check yourself

<details>
<summary>Why can we not do the same split across an MLP layer?</summary>

An MLP applies a non-linear function to its input. The output for a sum is not the sum of the outputs, so the share of each piece is not defined.

</details>

<details>
<summary>In the toy, which writer gave "sat" its logit of 1.0?</summary>

Head 1. It wrote $$(0,0.5,0)$$, and the "sat" row of $$W_{\mathrm{U}}$$ is $$(0,2,0)$$. The product is 1.0.

</details>

<details>
<summary>Someone says "dimension 7 of the stream stores the topic". What is wrong?</summary>

Nothing in the model singles out dimension 7. A turned copy of the model gives the same answers with other numbers in dimension 7. A direction can have a meaning; a position in the list does not, by itself.

</details>

**Try it yourself.** Change head 2 in the toy to write $$(-0.4,0,0)$$. What is the new logit of "cat", and does "cat" still win? (Head 2 now gives $$2\times(-0.4)=-0.8$$, so "cat" has $$2-0.8=1.2$$. It still wins against "sat" with 1.0.)

Next: if every layer reads with a matrix and writes with a matrix, we can multiply the two. The product shows [which layers talk to each other](circuits-virtual-weights-and-bandwidth.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Virtual Weights and the Residual Stream as a Communication Channel" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [ResNet](https://arxiv.org/abs/1512.03385)

<!--PAGE
slug: circuits-virtual-weights-and-bandwidth
title: "Virtual Weights: Wires That Nobody Built"
description: "Two layers never touch, yet one hears the other. Multiply two weight matrices and you see the hidden wire between them, without running the model."
covers: "Virtual Weights, Subspaces and Residual Stream Bandwidth"
-->

Layer 1 writes a note. Layer 3 acts on it. No wire in the code joins them, and layer 2 sits in between. So how can you know, from the weights alone, whether layer 3 listens to layer 1?

The answer is one matrix product. It also shows the limits of this way of talking. All layers share one channel, and that channel is narrow.

The channel is the **residual stream**: one vector for each token, which every layer reads and adds to. [It is a plain sum](circuits-the-stream-is-a-sum.md) of everything written so far, and this page needs only that fact.

## Virtual weights {§Virtual Weights}

> [!PAPER] · Virtual Weights
> [![The paper's figure of layers reading and writing the residual stream, and virtual weights such as W_I^3 W_O^1](/img/papers/circuits/p1-virtual-weights-fig.png)](/img/papers/circuits/p1-virtual-weights-fig.png)
>
> **What it says:** each layer reads with $$W_{\mathrm{I}}$$ and writes with $$W_{\mathrm{O}}$$. Because both are linear, one can think of direct connections between any two layers, "by multiplying out their interactions through the residual stream". Products such as $$W_{\mathrm{I}}^2W_{\mathrm{O}}^1$$ are **"virtual weights"** that connect two layers directly.
>
> **What it means:**
>
> Think of two people who never meet but share a mailbox. One drops letters in through one slot, and the other reads them through another slot. What the reader gets from the writer depends on the two slots together. The virtual weight is those two slots, multiplied into one matrix.
>
> The product acts like a wire from the earlier layer to the later one, though no such wire exists in the code. It also skips layers: $$W_{\mathrm{I}}^3W_{\mathrm{O}}^1$$ connects layer 1 to layer 3, even with layer 2 in between.
>
> So we can find which layers talk to which by multiplying two weight matrices, without running the model. The derivation below shows where the product comes from.

### Reading and writing, as equations

Give every layer two matrices:

- An **input matrix** $$W_{\mathrm{I}}$$ reads from the stream: the layer's input is $$W_{\mathrm{I}} x$$. Its shape is $$d_\text{in}\times d_\text{model}$$.
- An **output matrix** $$W_{\mathrm{O}}$$ writes to the stream: the layer adds $$W_{\mathrm{O}} a$$, where $$a$$ is what the layer computed. Its shape is $$d_\text{model}\times d_\text{out}$$.

(A head has three input matrices, $$W_{\mathrm{Q}}$$, $$W_{\mathrm{K}}$$ and $$W_{\mathrm{V}}$$. Here they are all "input weights". [Inside one head](part-2-one-attention-head.md) they have different jobs.)

> [!DEFINITION] Projection (reading with a matrix)
> Multiplying the stream by a short, wide matrix, such as $$W_{\mathrm{V}}$$ (64 × 512), keeps only some parts of the stream. It drops all that the matrix does not "look at". The paper calls this reading "by performing a linear projection".

### Derivation: where virtual weights come from

A small number at the top right is the number of the layer, not a power: $$W_{\mathrm{I}}^2$$ is the input matrix of layer 2.

Let layer 1 write $$W_{\mathrm{O}}^1a^1$$ into the stream. Later, layer 2 reads the stream. The stream is a sum, so the stream it reads contains layer 1's output as one term:

$$
\begin{aligned}
x={}&x_0+W_{\mathrm{O}}^1a^1\\
&+\text{(everything else written}\\
&\quad\text{before layer 2)}
\end{aligned}
$$

Layer 2 multiplies this by its input matrix. Matrix multiplication spreads over a sum, so:

$$
\begin{aligned}
W_{\mathrm{I}}^2x={}&W_{\mathrm{I}}^2x_0\\
&+\big(W_{\mathrm{I}}^2W_{\mathrm{O}}^1\big)\,a^1\\
&+W_{\mathrm{I}}^2(\text{everything else})
\end{aligned}
$$

Look at the middle term: what layer 2 receives **from layer 1** is $$a^1$$ times one matrix, $$W_{\mathrm{I}}^2W_{\mathrm{O}}^1$$. It acts like a direct wire from layer 1 to layer 2, though no such wire exists in the code. The paper calls it a **virtual weight**.

$$
W_\text{virtual}^{1\to2}=W_{\mathrm{I}}^2\,W_{\mathrm{O}}^1
$$

Its shape is (input size of layer 2 × 512) times (512 × output size of layer 1). That gives (input size of layer 2 × output size of layer 1). The 512-wide stream drops out of the shape. What is left connects layer 1's outputs straight to layer 2's inputs.

> [!DEFINITION] Virtual weight
> A virtual weight is the product $$W_{\mathrm{I}}^\text{later}W_{\mathrm{O}}^\text{earlier}$$ of a later layer's read matrix and an earlier layer's write matrix. It describes how strongly, and in which way, the later layer reads what the earlier one wrote. It is "virtual" because it is not stored anywhere in the model; it is computed from two real matrices.

**Toy example.** One writer and two readers on our 3-dimensional stream. The writer has $$W_{\mathrm{O}}=(0,0,1)^\top$$: it writes its single number into dimension 3. It sends $$a=0.7$$.

Reader A has $$W_{\mathrm{I}}=(0,0,2)$$: it reads dimension 3. Reader B has $$W_{\mathrm{I}}=(1,0,0)$$: it reads dimension 1. The virtual weight of reader A is

$$
\begin{aligned}
W_{\mathrm{I}}^A W_{\mathrm{O}}&=(0,0,2)\cdot(0,0,1)^\top\\
&=2
\end{aligned}
$$

The virtual weight of reader B is

$$
\begin{aligned}
W_{\mathrm{I}}^B W_{\mathrm{O}}&=(1,0,0)\cdot(0,0,1)^\top\\
&=0
\end{aligned}
$$

Reader A receives $$2\times0.7=1.4$$. Reader B receives 0: the virtual weight says these two layers never talk, without running anything.

{{FIG:p1_virtual|This figure works out virtual weights by hand. The writer puts 0.7 into dimension 3. Reader A reads dimension 3 with weight 2 and gets 1.4, so its virtual weight with the writer is 2. Reader B reads only dimension 1 and gets nothing, so its virtual weight is 0.}}

**Real model.** The code counts from 0, so the two layers are now called 0 and 1. In `attn-only-2l`, take head 0.0 (layer 0, head 0). In the paper's shapes it reads with $$W_{\mathrm{V}}$$ (64 × 512) and writes with $$W_{\mathrm{O}}$$ (512 × 64). A head in layer 1 reads with its own $$W_{\mathrm{V}}$$ (64 × 512). The virtual weight from a layer-0 head to a layer-1 head is therefore 64 × 64, much smaller than either matrix:

```python
V = model.W_V[1, h2].T @ model.W_O[0, h1].T    # paper's W_V (64 x 512) times paper's W_O (512 x 64)
```

```text
== 5. READING, WRITING AND VIRTUAL WEIGHTS (attn-only-2l, paper notation: W_V is d_head x d_model)
  head 0.0 reads with W_V (64, 512) and writes with W_O (512, 64)
  W_O W_V is (512, 512) = 262,144 numbers, but its rank is only 64
  virtual weight W_V(1.h2) W_O(0.h1): shape (64, 64), one for each of the 64 head pairs
  largest size (Frobenius norm): head 0.2 -> head 1.6: 5.41; smallest: head 0.0 -> head 1.5: 1.16
  (raw sizes are not yet a fair score of how much two heads talk; Part 5 normalises them)
  the embedding as a "layer 0 writer": W_E is (512, 48262); head 0.0 reading it: W_V W_E is (64, 48262)
```

The Frobenius norm in this log is the size of a matrix: square all its numbers, add them, and take the square root.

There are three things to see. First, each of the 64 pairs of heads has a 64 × 64 virtual weight. We show the one that the later head reads with $$W_{\mathrm{V}}$$. There are two more, through $$W_{\mathrm{Q}}$$ and $$W_{\mathrm{K}}$$.

Another page turns their sizes into [a fair score](circuits-which-heads-talk.md). Second, the embedding is a writer too: $$W_{\mathrm{V}} W_{\mathrm{E}}$$ says what head 0.0 reads about each of the 48,262 tokens. Third, a head's own write-after-read matrix $$W_{\mathrm{O}} W_{\mathrm{V}}$$ is 512 × 512 but has **rank** only 64. Everything passes through the head's 64 numbers.

> [!DEFINITION] Rank
> The rank of a matrix is the number of independent directions it can output. Take a 512 × 512 matrix built as (512 × 64) times (64 × 512). It can only output vectors from a 64-dimensional space, so its rank is at most 64. A matrix with a rank much smaller than its size is called **low-rank**.

## Subspaces and bandwidth {§Subspaces and Residual Stream Bandwidth}

> [!PAPER] · Subspaces and Residual Stream Bandwidth
> [![The paper's figure of subspaces of the residual stream: shared, disjoint, and deleting information](/img/papers/circuits/p1-subspaces-fig.png)](/img/papers/circuits/p1-subspaces-fig.png)
>
> **What it says:** the stream has hundreds of dimensions in small models and tens of thousands in big ones. So "layers can send different information to different layers by storing it in different subspaces". Layers interact only through shared subspaces. A layer can also **delete** information by reading a subspace and writing back the negative.
>
> **What it means:**
>
> Think of the stream as a road with 512 lanes. One layer writes in lanes 1 to 10, and a later layer reads lanes 1 to 10. Another pair of layers uses lanes 300 to 310. Both conversations share the road, but neither hears the other. In a real model the lanes are directions, not single dimensions, but the idea is the same.
>
> This is the toy again, in general form. Reader B did not hear the writer because they used different subspaces: the writer wrote dimension 3, and reader B read dimension 1. Their virtual weight was 0.
>
> Deleting uses the same lanes. A layer reads a subspace and writes back the negative, so the sum there becomes zero and the lane is free again.

> [!DEFINITION] Subspace
> Choose a few directions. All the vectors you can make by adding and scaling them form a subspace. It is a "flat" part of the whole space that passes through zero. In our toy, "dimension 3 only" is a 1-dimensional subspace. A head that writes through a 512 × 64 matrix can only write into a subspace of at most 64 dimensions.

Once a layer writes something, it stays "unless another layer actively deletes it". So the stream's dimensions act like **memory**, or **bandwidth**: a limited number of lanes every message must share.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_road"></div><figcaption>The residual stream as a road through three layers. A note stays in its lanes until a later layer reads it. Send one note, then two at the same time, then let layer 2 wipe the lanes by writing the negative.</figcaption></figure>

> [!DEFINITION] Bandwidth
> Bandwidth is how much information a channel can carry at once. For the residual stream, the bandwidth is its number of dimensions: 512 numbers per token in our small models.

> [!PAPER] · Subspaces and Residual Stream Bandwidth
> [![The paragraphs on residual stream bandwidth being in high demand, and memory management](/img/papers/circuits/p1-bandwidth.png)](/img/papers/circuits/p1-bandwidth.png)
>
> **What it says:** "we should expect residual stream bandwidth to be in very high demand". In the middle of a 50-layer model, about 100 times more neurons write before that point than the stream has dimensions. So some neurons and heads may do **"memory management"**, clearing dimensions by writing the negative of what they read.
>
> **What it means:**
>
> Imagine an office where 100 people share one small whiteboard. Space runs out fast. People write small, write over each other and wipe old notes. The paper expects the same in the middle of a big model.
>
> "Memory management" is the wiping. Some heads or neurons may exist only to read a subspace and write its negative, so that a later layer can reuse the space.
>
> A crowded board is hard to read by looking at it directly. That is why the paper studies virtual weights, the channels between layers, and not the stream itself. Below we count how crowded our own models are.

We counted the same numbers for our models. "Head outputs" is the number of heads times 64 (each head computes 64 numbers before writing); "MLP neurons" is 3,072 per layer in GPT-2 small.

{{FIG:p1_bandwidth|How many numbers are computed inside each model, against how wide its residual stream is. In attn-only-2l the 16 heads compute 1,024 numbers and share a 512-wide stream. In GPT-2 small, heads and MLP neurons compute 46,080 numbers and share a 768-wide stream: 60 times more.}}

```text
== 6. BANDWIDTH
  attn-only-2l: residual stream 512 dims; heads write 1024 dims in total; MLP neurons 0; ratio 2.0x
  gpt2: residual stream 768 dims; heads write 9216 dims in total; MLP neurons 36864; ratio 60.0x
```

The toy model is mildly crowded (2 times). GPT-2 small, a real 12-layer model, is at 60 times. The paper's "100 times" counts in another way: only the MLP neurons before the middle of a 50-layer model, 25 × 4. Counted like that, GPT-2 small has 6 × 4 = 24 times.

The paper adds, in a footnote, that in models with a large $$d_\text{model}$$ the embedding sits mostly in "a relatively small fraction" of the dimensions. Our small model does not show this. We looked for the directions along which the token vectors differ most (this is called PCA). To keep 90% of their differences, our model needs 360 of 512 directions, and GPT-2 small needs 558 of 768.

The bandwidth paragraph also says the model is "somehow communicating in superposition". The paper only names the idea. It later got [its own paper](circuits-superposition.md).

> [!DEFINITION] Superposition
> Superposition means storing more separate pieces of information than a vector has dimensions. Each piece gets a direction that is almost, but not exactly, at right angles to the others. It saves space, at the cost of a little interference between pieces.

> [!TAKEAWAYS]
> - A layer reads with a matrix $$W_{\mathrm{I}}$$ and writes with a matrix $$W_{\mathrm{O}}$$.
> - The product $$W_{\mathrm{I}}^\text{later}W_{\mathrm{O}}^\text{earlier}$$ is a **virtual weight**: a direct wire between two layers, found without running the model.
> - If a later layer reads only directions at right angles to what an earlier layer writes, their virtual weight is 0. They never talk.
> - Between two heads of our model, each such wire is only 64 × 64.
> - The channel is crowded. GPT-2 small computes 60 times more numbers than its stream has dimensions.

## Check yourself

<details>
<summary>A virtual weight is computed from weights only. What does it not tell you?</summary>

How much is sent. It says how the later layer would read a message. The message itself, $$a^1$$, depends on the text.

</details>

<details>
<summary>How can a layer free some space in the stream?</summary>

It reads a subspace and writes back the negative. The sum there becomes zero, and a later layer can use the space.

</details>

<details>
<summary>Why is the virtual weight between two heads 64 × 64 and not 512 × 512?</summary>

The first matrix turns 64 numbers into 512, and the second turns 512 into 64. In the product, the 512 in the middle drops out.

</details>

**Try it yourself.** A writer has $$W_{\mathrm{O}}=(1,0,1)^\top$$ and a reader has $$W_{\mathrm{I}}=(3,5,-3)$$. Both use dimensions 1 and 3. Do they talk? (The virtual weight is $$3+0-3=0$$. They do not: sharing dimensions is not enough, the directions must match.)

Next: take all layers away, and [one table of word pairs is left](circuits-zero-layers-a-table-of-word-pairs.md). It is the first rule that the paper reads from real weights.

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Subspaces and Residual Stream Bandwidth" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-zero-layers-a-table-of-word-pairs
title: "Zero Layers: A Table of Word Pairs"
description: "After Barack, say Obama. We find this rule in a real model by multiplying two weight matrices, with no text at all, and prove that a model without layers can learn nothing else."
covers: "Zero-Layer Transformers"
-->

Take a transformer and remove every layer. Only the first step and the last step are left. What can such a model still know?

It knows that "Obama" follows "Barack". It knows "Hong Kong" and "Los Angeles". And we can read all this from the weights, without giving the model one word of text. This is the first real result of the paper.

Two matrices do the work. The **embedding** $$W_{\mathrm{E}}$$ turns a token into a vector: $$x_0=W_{\mathrm{E}}t$$, where $$t$$ is all zeros with a single 1 at the token's place. The **unembedding** $$W_{\mathrm{U}}$$ turns the last vector into scores, one **logit** for each possible next token. [The model in four equations](circuits-the-model-in-four-equations.md) explains both.

## The zero-layer transformer {§Zero-Layer Transformers}

> [!PAPER] · Zero-Layer Transformers
> [![The zero-layer section: T = W_U W_E approximates the bigram log-likelihood; the direct path; Barack followed by Obama](/img/papers/circuits/p1-zero-layer.png)](/img/papers/circuits/p1-zero-layer.png)
>
> **What it says:** a zero-layer model is $$T=W_{\mathrm{U}} W_{\mathrm{E}}$$, and the best it can do is "approximate the bigram log-likelihood". The same term sits inside every transformer as the **direct path**, often storing pairs like "Barack" followed by "Obama".
>
> **What it means:**
>
> A zero-layer model sees only the current token and nothing before it. So the best it can do is a lookup table: "after this token, these tokens are likely". That is a bigram table.
>
> The table is one matrix product, $$W_{\mathrm{U}} W_{\mathrm{E}}$$, read straight from the weights. It is the simplest circuit in the paper.
>
> The table does not go away when layers are added. It stays inside every transformer as the direct path. Two derivations show why it must hold log bigram probabilities. Then we read it from a real model.

### Derivation 1: the model is one matrix

With no layers, nothing is added to the stream. So the last stream vector is the first one, $$x_0=W_{\mathrm{E}}t$$. Unembed it:

$$
\begin{aligned}
T(t)&=W_{\mathrm{U}}\,x_0\\
&=W_{\mathrm{U}}\,(W_{\mathrm{E}}\,t)\\
&=(W_{\mathrm{U}} W_{\mathrm{E}})\,t
\end{aligned}
$$

The last step only moves the brackets, which is allowed for matrix products. So the whole model is a single matrix $$W_{\mathrm{U}} W_{\mathrm{E}}$$ applied to the one-hot token. The paper drops the $$t$$ and writes $$T=W_{\mathrm{U}} W_{\mathrm{E}}$$.

Here are the shapes:

$$
\begin{aligned}
&\underbrace{W_{\mathrm{U}}}_{48{,}262\times512}\;\underbrace{W_{\mathrm{E}}}_{512\times48{,}262}\\
&=\underbrace{W_{\mathrm{U}} W_{\mathrm{E}}}_{48{,}262\times48{,}262}
\end{aligned}
$$

The vector $$t$$ has a single 1, so multiplying by it picks one **column**. Column $$a$$ of $$W_{\mathrm{U}} W_{\mathrm{E}}$$ is the list of next-token logits when the current token is $$a$$. The matrix is a **table** with one row per next token and one column per current token: the shape of a bigram table.

**Toy example.** Our toy knows four words (the, cat, dog, sat) and has a stream of 3 numbers:

$$
\begin{aligned}
W_{\mathrm{E}}&=\begin{bmatrix}1&0&0&0\\0&1&1&0\\0&0&1&1\end{bmatrix}\\
W_{\mathrm{U}}&=\begin{bmatrix}0&0&1\\2&0&0\\1&0&0\\0&2&0\end{bmatrix}
\end{aligned}
$$

The table $$W_{\mathrm{U}} W_{\mathrm{E}}$$ is (4 × 3)(3 × 4) = 4 × 4. The script computed it:

```text
  the whole table W_U W_E (row = next token, column = current token):
     the: [0.0, 0.0, 1.0, 1.0]
     cat: [2.0, 0.0, 0.0, 0.0]
     dog: [1.0, 0.0, 0.0, 0.0]
     sat: [0.0, 2.0, 2.0, 0.0]
```

Check one column by hand: column "the" is $$W_{\mathrm{U}}(1,0,0)^\top$$, the first column of $$W_{\mathrm{U}}$$, which is $$(0,2,1,0)$$. This toy table has learned "the → cat", "cat → sat" and "dog → sat".

{{FIG:p1_bigram|The toy zero-layer model is one 4 by 4 table, W_U W_E. Each column is a current token and lists the scores of every possible next token. The softmax of the "the" column gives the probabilities after "the": cat 0.610, dog 0.225, and 0.083 for the other two.}}

### Derivation 2: the best table is the log of the bigram probabilities

Why does the paper say the best $$W_{\mathrm{U}} W_{\mathrm{E}}$$ is "the bigram log-likelihood"? Here is the reasoning in three steps.

**Step 1: what training rewards.** A language model is trained to make the real next token likely. Take one current token $$a$$. Its training loss is the average of $$-\log q(b\mid a)$$ over all the times a token $$b$$ followed $$a$$ in the text. Here $$q(b\mid a)$$ is the model's probability for $$b$$, the softmax of column $$a$$.

> [!DEFINITION] Cross-entropy loss
> Cross-entropy loss is the usual training loss of a language model. It is the average of $$-\log p$$, where $$p$$ is the probability that the model gave to the real next token. If the model gives the real token probability 1, the loss is 0. If it gives it a small probability, the loss is large.

**Step 2: the best possible guess.** Let $$P(b\mid a)$$ be the true fraction of times $$b$$ follows $$a$$ in the data. A standard fact of probability (Gibbs' inequality) says that the average of $$-\log q$$, taken over data drawn from $$P$$, is smallest when $$q=P$$. In words: the loss is lowest when the model's probabilities equal the real frequencies. So the best zero-layer model has

$$
\begin{aligned}
&\operatorname{softmax}\big(\text{column }a\text{ of }W_{\mathrm{U}} W_{\mathrm{E}}\big)_b\\
&=P(b\mid a)
\end{aligned}
$$

**Step 3: undo the softmax.** Which logits give those probabilities? Try $$z_b=\log P(b\mid a)+c$$ for any number $$c$$:

$$
\begin{aligned}
\operatorname{softmax}(z)_b&=\frac{e^{\log P(b\mid a)+c}}{\sum_{b'}e^{\log P(b'\mid a)+c}}\\
&=\frac{e^c\,P(b\mid a)}{e^c\sum_{b'}P(b'\mid a)}\\
&=\frac{P(b\mid a)}{1}\\
&=P(b\mid a)
\end{aligned}
$$

The $$e^c$$ cancels, and the probabilities in the bottom add up to 1. So the best column is the **log of the bigram probabilities**, plus any constant. That is what "bigram log-likelihood" means.

> [!DEFINITION] Log-likelihood
> A log-likelihood is the logarithm of a probability. "Bigram log-likelihood" is $$\log P(b\mid a)$$: the log of the probability that token $$b$$ comes after token $$a$$. Logs turn small probabilities into large negative numbers, which is the natural scale for logits.

**Toy example.** Take the nine-word text "the cat sat . the cat ran . the dog sat .". The word "the" is followed twice by "cat" and once by "dog":

```text
== A. BIGRAMS IN A TINY CORPUS
  corpus: the cat sat . the cat ran . the dog sat .
  words that follow "the": ['cat', 'cat', 'dog']  counts {'cat': 2, 'dog': 1}
  P(next | the): {'cat': 0.667, 'dog': 0.333}
  log P(next | the): {'cat': -0.405, 'dog': -1.099}
  softmax(log P + 0.0) = [0.667, 0.333]  (adding the same number to every logit changes nothing)
  softmax(log P + 5.0) = [0.667, 0.333]  (adding the same number to every logit changes nothing)
```

The best column for "the" holds $$\log(2/3)=-0.405$$ for "cat" and $$\log(1/3)=-1.099$$ for "dog" (and very negative numbers for unseen words). Adding 5 to both changes nothing, as Step 3 promised.

**The catch.** A full bigram table for our vocabulary has $$48{,}262^2\approx2.33$$ billion entries, but $$W_{\mathrm{U}} W_{\mathrm{E}}$$ passes through a 512-wide middle, so its rank is at most 512. It cannot hold an arbitrary table. That is why the paper says "approximate": the model stores the best **low-rank** version it can.

### The direct path in a real model

The term $$W_{\mathrm{U}} W_{\mathrm{E}}$$ is not only the zero-layer model. In every transformer the stream is "embedding plus everything the layers add", so the logits always contain $$W_{\mathrm{U}} x_0=W_{\mathrm{U}} W_{\mathrm{E}} t$$: the token's embedding going straight to the unembedding. The paper calls it the **direct path**.

> [!DEFINITION] Direct path
> The direct path is the term $$W_{\mathrm{U}} W_{\mathrm{E}}$$ inside any transformer. It is the route from the embedding straight to the unembedding, skipping every layer. It can only use the current token, so it can only store bigram-like knowledge.

In a model with layers, heads can predict part of the bigram table. So the direct path holds a kind of "residual": pairs that no general rule explains, like "Barack" followed by "Obama".

Let us read it from the weights of the one-layer `attn-only-1l`. We take one token's embedding, multiply by $$W_{\mathrm{U}}$$, and list the five highest of the 48,262 scores.

```python
t = model.to_single_token(' Barack')
row = model.W_E[t] @ model.W_U          # 48,262 scores: "after ' Barack', which token?"
print(model.to_str_tokens(row.topk(5).indices))
```

No text is run through the model; this reads the weights only.

```text
== 4. THE DIRECT PATH W_U W_E (top 5 "next tokens" from the token alone)
  attn-only-1l
       ' Barack' -> ' Obama', ' Hussein', 'lung', 'Obama', 'hurst'   (rank of the token itself: 33)
       ' United' -> ' States', ' Nations', ' Kingdom', ' Methodist', ' Arab'   (rank of the token itself: 2623)
          ' New' -> ' Zealand', ' York', ' Yorker', ' Orleans', ' Testament'   (rank of the token itself: 33197)
         ' Hong' -> ' Kong', 'wei', 'chen', 'qi', 'yang'   (rank of the token itself: 2794)
           ' Mr' -> ' Corbyn', 'unal', ' Modi', ' Putin', ' Trump'   (rank of the token itself: 9452)
    ' according' -> ' to', ' specific', ' logger', ' diligence', ' respective'   (rank of the token itself: 620)
          ' Los' -> ' Angeles', 'artan', ' Santos', 'opian', 'erville'   (rank of the token itself: 15214)
```

{{FIG:p1_direct|The direct path of attn-only-1l, read from two weight matrices. After "Barack" it predicts "Obama", after "United" it predicts "States", after "Hong" "Kong", after "according" "to", after "Los" "Angeles". These are bigrams. The token itself is never the top choice.}}

This is the paper's own example, found in a different model: "Barack" → "Obama". The other rows are bigrams too: "United States", "New Zealand", "Hong Kong", "according to", "Los Angeles". After "Mr" come surnames from the news.

### The unembedding is not the inverse of the embedding

A footnote adds: although $$W_{\mathrm{U}}$$ is called the "un-embedding", it should not be the **inverse** of $$W_{\mathrm{E}}$$. If it acted like one, $$W_{\mathrm{U}} W_{\mathrm{E}}$$ would be as close to the identity matrix as a table of rank 512 can be. The direct path would then mostly predict "the next token repeats this one", which is rarely true of text. Our output agrees: after "Barack", 33 other tokens score higher than "Barack" itself. After "New", it is 33,197 tokens. Over 2,000 ordinary tokens, we compared GPT-2, which uses the **same** matrix to embed and unembed ("tied" weights):

```text
  attn-only-1l: tokens 1000..2999, share whose top direct-path prediction is the token itself: 0.000
  gpt2: tokens 1000..2999, share whose top direct-path prediction is the token itself: 0.988
```

The untied toy never picks the token itself; tied GPT-2 does so 98.8% of the time, and must use its layers to undo it. The direct path is a clean bigram table only when $$W_{\mathrm{U}}$$ is free to differ from $$W_{\mathrm{E}}$$, as in the paper's models.

**What it is useful for.** This is the paper's method in miniature: a behaviour ("after Barack, say Obama") found by multiplying two weight matrices, with no input text, and read by a person. [Every model in the paper](part-3-paths-through-the-model.md) splits into terms like this one.

> [!TAKEAWAYS]
> - A zero-layer model is one table, $$W_{\mathrm{U}} W_{\mathrm{E}}$$. Each column holds the scores that follow one token.
> - The best table holds the logs of the real word-pair probabilities. Any constant added to a column changes nothing.
> - The table has rank at most 512, so it can only approximate 2.33 billion entries.
> - The same table sits inside every transformer as the **direct path**.
> - In a real one-layer model we read Barack → Obama, Hong → Kong and Los → Angeles from it.

## Check yourself

<details>
<summary>Can a zero-layer model learn that a name comes back later in a text?</summary>

No. It sees only the current token. Everything before it is invisible.

</details>

<details>
<summary>In the tiny text, "the" is followed by "cat" twice and "dog" once. Which logits give these probabilities?</summary>

$$\log(2/3)=-0.405$$ and $$\log(1/3)=-1.099$$, or both plus the same number. The softmax cancels the constant.

</details>

<details>
<summary>In GPT-2, the direct path mostly predicts the same token again. Why?</summary>

GPT-2 uses one matrix to embed and to unembed. The vector of a token then points most strongly at the token itself. Its layers must correct this.

</details>

**Try it yourself.** Write one short paragraph of your own. Count what follows the word "the". Turn the counts into fractions, take the logs, and you have one column of the best table for your text.

Next: to look further back than one token, a model needs attention. We [open one attention head](part-2-one-attention-head.md).

<details>
<summary>Run it yourself</summary>

The two scripts behind these five pages are [`circuits_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part1.py) for every real-model number and [`circuits_part1_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part1_toy.py) (the hand-sized examples). The first one downloads `attn-only-1l`, `attn-only-2l` and `gpt2` from Hugging Face the first time, then runs on the CPU in about 15 seconds.

TransformerLens 4 replaced the `HookedTransformer` class used here, so install a 3.x version:

```bash
pip install torch "transformer_lens<4"
python circuits_part1.py        # writes results/part1.json and results/part1_stdout.txt
python circuits_part1_toy.py    # writes results/part1_toy.json
```

<figure><img src="/img/papers/circuits/part1-run.png" alt="Terminal output of circuits_part1.py: the model shapes, the layer-norm folding check, the residual stream split into 20 parts with the share of each in the logit of ley, the direct-path top five tokens for three models, the virtual weight shapes, the bandwidth and PCA numbers, and the rotation test" loading="lazy" /><figcaption>The real output of circuits_part1.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/part1_toy-run.png" alt="Terminal output of circuits_part1_toy.py: the bigram counts of a nine-word corpus, the toy zero-layer model with its 4 by 4 table, the residual stream as a sum, the virtual weights 2 and 0, the bias folding and the rotation" loading="lazy" /><figcaption>The real output of circuits_part1_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Zero-Layer Transformers" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [Levy and Goldberg on word embeddings as tables](https://proceedings.neurips.cc/paper/2014/hash/b78666971ceae55a8e87efb7cbfd9ad4-Abstract.html) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

---
title: "The Architecture: Two Halves and Six Layers"
description: "The one picture of the whole model, box by box: an encoder that reads, a decoder that writes, and the same layer six times on each side. With the shapes of one real sentence."
part: 2
covers: "§3, Figure 1, §3.1"
date: 2026-10-18
tags: [transformer, attention, architecture, positional-encoding, nlp]
---

Open the case of a strange machine and you see wires and boxes everywhere. It gets easy when someone tells you that one box is used twelve times.

The Transformer is such a machine. It has two halves, and each half is the same kind of layer, six times. This page reads the one picture that shows it all, Figure 1, and names every box. To keep it concrete, we send one English sentence through a released English-to-German Transformer and watch the shapes.

## An encoder and a decoder {§3}

> [!PAPER] · §3
> [![The first paragraph of Section 3, with encoder-decoder structure, continuous representations z, one element at a time and auto-regressive highlighted](/img/papers/transformer/p2-encoder-decoder.png)](/img/papers/transformer/p2-encoder-decoder.png)
>
> **What it says:** most strong translation models "have an encoder-decoder structure". The encoder maps the input symbols to "continuous representations z = (z1, ..., zn)". The decoder then makes the output "one element at a time", and it is "auto-regressive".
>
> **What it means:**
>
> Think of a human interpreter. First the interpreter listens to the whole English sentence and understands it. Then comes the German sentence, one word after the other. The encoder is the listening half. The decoder is the speaking half.
>
> The "continuous representations" are the understanding. For each input word, the encoder writes one list of numbers, a vector. So a sentence of 12 tokens becomes 12 vectors. The paper calls this set $$z$$. The decoder can look at all of $$z$$ at any time, as the interpreter can think back to any part of the sentence.
>
> "Auto-regressive" says how the speaking works. To choose word 5, the decoder reads $$z$$ and also the 4 words it already said. Then word 5 joins the input for word 6. The Transformer keeps this outer design from [the older models](tr-encoder-decoder-and-the-bottleneck.md). What it changes is what is inside each half.

> [!DEFINITION] Token
> One piece of text that the model reads as a unit. It can be a whole word, part of a word or a punctuation mark. A tokenizer cuts the text into tokens, and each token has a number, its **id**, in a fixed **vocabulary**.

> [!DEFINITION] Vector
> An ordered list of numbers. In this paper, almost every vector has 512 numbers. The length of the list is its **dimension**.

### Our model and one sentence

The paper's own trained weights are not easy to run today. So we use `Helsinki-NLP/opus-mt-en-de`, a released MarianMT model that translates English to German. It has the paper's base shapes: 6 encoder layers, 6 decoder layers, vectors of 512 numbers, 8 attention heads and a feed-forward size of 2048. It is a different model, trained on different data, and it has a few small differences that we point out when we meet them.

Our script reads its configuration:

```text
== 1. configuration of Helsinki-NLP/opus-mt-en-de
  d_model                    512
  encoder_layers             6
  decoder_layers             6
  encoder_attention_heads    8
  encoder_ffn_dim            2048
  vocab_size                 58101
  activation_function        swish
  scale_embedding            True
  max_position_embeddings    512
```

Then it translates one sentence:

```text
  input  : The cat sat on the mat because it was tired.
  tokens : ▁The ▁cat ▁sat ▁on ▁the ▁mat ▁because ▁it ▁was ▁tired . </s> (12 tokens)
  ids    : [36, 12064, 10369, 32, 4, 19160, 433, 56, 58, 15871, 3, 0]
  output : Die Katze saß auf der Matte, weil sie müde war.
```

The `▁` sign marks the start of a word. The tokenizer adds `</s>`, an "end of sentence" token, so the encoder sees 12 tokens. The German output is correct. The model even chose "sie" for "it", because "Katze" is a feminine noun in German.

## Figure 1: the whole model in one picture {§Figure 1}

> [!PAPER] · Figure 1
> [![Figure 1 of the paper: on the left, the encoder: Inputs go into Input Embedding, a Positional Encoding is added, then a grey box repeated N times holds Multi-Head Attention with Add and Norm, and Feed Forward with Add and Norm. On the right, the decoder: Outputs shifted right go into Output Embedding plus Positional Encoding, then a grey box repeated N times holds Masked Multi-Head Attention, Multi-Head Attention that also takes the encoder output, and Feed Forward, each with Add and Norm. On top, Linear and Softmax give Output Probabilities](/img/papers/transformer/p2-figure1.png)](/img/papers/transformer/p2-figure1.png)
>
> **What it says:** "Figure 1: The Transformer - model architecture."
>
> **What it means:**
>
> Read the figure from the bottom up. On the left, the input words become vectors (Input Embedding), and a wave sign adds their positions. The vectors then pass through a grey box. The "N×" next to it means that the box is repeated: the paper uses N = 6 copies, one on top of the other.
>
> On the right, the decoder does the same with the words it already wrote ("Outputs (shifted right)"). Its grey box has three parts, not two. The middle part receives an arrow from the encoder: this is where the German side reads the English side. At the top, a Linear layer and a Softmax turn each decoder vector into a probability for each word of the vocabulary.
>
> Notice what is missing. There is no loop and no arrow from one word to the next word. Each yellow "Add & Norm" box has a second arrow that goes around the block below it. These two facts shape the whole design.

{{FIG:sk2_map|In short: Figure 1 again, with plain names. Read each side from the bottom up.}}

> [!PAPER] · §3
> [![The sentence under Figure 1, with stacked self-attention and point-wise, fully connected layers and left and right halves of Figure 1 highlighted](/img/papers/transformer/p2-overall.png)](/img/papers/transformer/p2-overall.png)
>
> **What it says:** the Transformer uses "stacked self-attention and point-wise, fully connected layers for both the encoder and decoder", shown in the "left and right halves of Figure 1".
>
> **What it means:**
>
> This sentence lists the only two kinds of blocks in the model. "Self-attention" lets the words of one sentence exchange information. "Point-wise, fully connected layers" then work on each word alone. "Stacked" means that the model repeats this pair many times.
>
> A useful way to see it: attention is a meeting where everyone listens to everyone. The point-wise layer is the time after the meeting, where each person thinks alone about what they heard. The encoder alternates meeting and thinking, six times. A decoder layer has two meetings before each thinking: one among the German words, and one with the English side.

## The encoder stack {§3.1}

> [!PAPER] · §3.1
> [![The Encoder paragraph of Section 3.1, with N = 6 identical layers, multi-head self-attention mechanism, position-wise, residual connection, LayerNorm(x + Sublayer(x)) and d_model = 512 highlighted](/img/papers/transformer/p2-encoder.png)](/img/papers/transformer/p2-encoder.png)
>
> **What it says:** the encoder is "a stack of N = 6 identical layers". Each layer has two sub-layers: "multi-head self-attention" and a "position-wise fully connected feed-forward network". Each sub-layer has a "residual connection" and layer normalization, so its output is "LayerNorm(x + Sublayer(x))". All outputs have "dmodel = 512" numbers.
>
> **What it means:**
>
> "Identical" means the same design, not the same weights. Each of the six layers has its own learned numbers. A sentence goes into layer 1, and its output goes into layer 2, and so on up to layer 6.
>
> The formula $$\text{LayerNorm}(x + \text{Sublayer}(x))$$ is the "Add & Norm" box of Figure 1. The sub-layer does not replace its input. It computes a change, and the model adds that change to the input. Then a layer norm puts the numbers back into a standard range. [The next page](tr-residual-connections-and-layer-norm.md) explains both steps.
>
> The last sentence is a rule that makes the additions possible. You can add two vectors only if they have the same length. So every sub-layer, and the embedding too, must give vectors of exactly 512 numbers. The paper calls this number $$d_{\text{model}}$$.

> [!DEFINITION] Layer and sub-layer
> A **layer** is one copy of the grey box of Figure 1. A **sub-layer** is one block inside it, such as attention or the feed-forward network. Each sub-layer is wrapped in an Add & Norm. An encoder layer has two sub-layers; a decoder layer has three.

{{FIG:p2_layer|One encoder layer of our model, with the real shapes for our sentence of 12 tokens. The two curved arrows are the residual connections. The weight counts come from the released model.}}

Our script follows the 12 tokens through the six encoder layers:

```text
  embedding lookup           (1, 12, 512)
  times sqrt(d_model) = 22.627, plus positions (12, 512)  -> (1, 12, 512)
  after encoder layer 1      (1, 12, 512)
  after encoder layer 2      (1, 12, 512)
  after encoder layer 3      (1, 12, 512)
  after encoder layer 4      (1, 12, 512)
  after encoder layer 5      (1, 12, 512)
  after encoder layer 6      (1, 12, 512)
  encoder output z           (1, 12, 512)  (one vector of 512 numbers per input token)
```

The first number, 1, is the batch: one sentence. The shape never changes. Twelve vectors of 512 numbers go in, and twelve vectors of 512 numbers come out of each layer. What changes is the content: at the end, each vector also carries information about the other words of the sentence. This final set is the $$z$$ of Section 3.

On the next pages, we write each block of this layer as our own short Python function, next to the library's version. Then we [stack our functions into a full encoder](tr-an-encoder-layer-checked.md) and compare its $$z$$ with the library's $$z$$. That code starts from the same sentence and turns it into a tensor of token ids:

```text
sentence: The cat sat on the mat because it was tired.
ids (1, 12): [36, 12064, 10369, 32, 4, 19160, 433, 56, 58, 15871, 3, 0]
```

The shape (1, 12) means one sentence of 12 token ids. Keep the number 12 in mind. It is $$n$$, the length of the sentence, in every shape of these pages.

## The decoder stack {§3.1}

> [!PAPER] · §3.1
> [![The Decoder paragraph of Section 3.1, with inserts a third sub-layer, over the output of the encoder stack, prevent positions from attending to subsequent positions and offset by one position highlighted](/img/papers/transformer/p2-decoder.png)](/img/papers/transformer/p2-decoder.png)
>
> **What it says:** the decoder is also "a stack of N = 6 identical layers". It "inserts a third sub-layer" that attends "over the output of the encoder stack". Its self-attention is changed "to prevent positions from attending to subsequent positions", and the output embeddings are "offset by one position".
>
> **What it means:**
>
> The decoder layer has the same two sub-layers as the encoder layer, plus one in the middle. That middle sub-layer is the bridge of Figure 1. Its questions come from the German side, and its answers come from the 12 English vectors of $$z$$. Our script counts its cost: a decoder layer has 1,051,648 more weights than an encoder layer. That is one more attention block (1,050,624) and its layer norm (1,024).
>
> The two last phrases solve one problem. In training, the model sees the whole German sentence at once, to train all positions in parallel. But at position 5, it must not read word 5 or any later word. That would be cheating, and in real use those words do not exist yet. So the self-attention of the decoder hides all later positions. [A later page](tr-three-uses-of-attention.md#the-mask-no-looking-ahead) shows this mask in detail.
>
> "Offset by one position" is the other half of the trick. The decoder input is the German sentence moved one step to the right, with a start token in front. So at each position, the model reads the words before it and predicts the word at that position.

Our model shows the shift. The decoder starts from a start token, which is `<pad>` in MarianMT, and the output ends with `</s>`:

```text
  output tokens: <pad> ▁Die ▁Katze ▁saß ▁auf ▁der ▁Matt e , ▁weil ▁sie ▁müde ▁war . </s>
```

From `<pad>`, the model predicted `▁Die`. From `<pad> ▁Die`, it predicted `▁Katze`, and so on. The word "Matte" became two tokens, `▁Matt` and `e`, because the vocabulary has no single token for it.

Count the lengths. The line shows 15 tokens. The decoder reads the first 14, from `<pad>` to the full stop. It predicts the last 14, from `▁Die` to `</s>`. So the German side has 14 positions, and the English side has 12.

> [!TIP] Try it yourself
> A sentence has 20 tokens. What is the shape of the encoder output for one sentence? And for a batch of 32 such sentences?
>
> <details><summary>Show the answer</summary>
>
> (1, 20, 512), and (32, 20, 512). The number of tokens changes, the 512 does not.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Two halves.** The encoder reads the whole input and writes one vector of 512 numbers for each token. The decoder writes the output one token at a time.
> - **Six layers on each side,** each with its own weights. In the encoder, the shape (12 tokens, 512 numbers) never changes on the way.
> - **An encoder layer has two sub-layers:** attention, then a small network for each token. A decoder layer has one more, which reads the English side.
> - **The decoder may not look ahead.** Its input is the German sentence moved one step to the right, and a mask hides the later words.

## Check yourself

<details><summary>The six layers are "identical". Do they have the same weights?</summary>

No. They have the same design, and each one has its own learned numbers.

</details>

<details><summary>Where does the German side read the English side?</summary>

In the middle sub-layer of each decoder layer. Its questions come from the German side, its answers from the encoder output.

</details>

<details><summary>Why must every sub-layer give vectors of exactly 512 numbers?</summary>

Its output is added to its input, and you can add two vectors only if they have the same length.

</details>

**Next:** what the second arrow around each box does, and [what "Add & Norm" means](tr-residual-connections-and-layer-norm.md).

## The paper and the code

`tx_part2.py` prints the shapes and the weight counts.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), §3 and §3.1 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-residual-connections-and-layer-norm
title: "Add and Norm: How a Deep Stack Stays Healthy"
description: "Each block of the Transformer adds a change to its input and then resets the scale. Both steps by hand, in code, and checked against a released model."
covers: "§3.1 (residual connection, layer normalization)"
-->

Twelve people edit the same letter, one after the other. If each of them writes it again from memory, little of the first version is left at the end. If each one only marks changes, nothing gets lost.

A Transformer passes each word vector through a dozen blocks in its encoder. It uses the second method. Every block writes $$\text{LayerNorm}(x + \text{Sublayer}(x))$$, the "Add & Norm" box of [Figure 1](part-2-the-architecture.md#figure-1-the-whole-model-in-one-picture). Here $$x$$ is a vector of 512 numbers, and the sub-layer is attention or a small network. This page takes that formula apart.

## The residual connection

Imagine you edit a document with "track changes" on. You do not write the document again. You only write your changes, and the editor adds them to the old text. If you have nothing useful to add, the document stays as it was.

A residual connection does the same for a vector. The sub-layer reads $$x$$ and computes a change. The output is the old vector plus the change:

$$
y = x + \text{Sublayer}(x)
$$

Here $$x$$ is the vector that enters, $$\text{Sublayer}(x)$$ is what attention or the feed-forward network computes from it, and $$y$$ is the result. For example, if $$x = (2, 0)$$ and the sub-layer returns $$(0.5, -1)$$, then $$y = (2.5, -1)$$.

Why is this useful? In a deep stack, a network without this path must pass all the information through every block. The path "around" the block passes the original vector on, next to the change. In training, the error signal can also flow back along this direct path, so the lower layers keep learning. The paper takes the idea from ResNet, its reference [11].

A derivative shows the direct path. For one number, the slope of $$y = x + F(x)$$ is

$$
\frac{dy}{dx} = 1 + F'(x)
$$

Here $$F$$ is the sub-layer, and $$F'(x)$$ is its own slope. The 1 is the direct path. Suppose each of 6 blocks has a small slope of 0.1. Without the direct path, the signal is multiplied by 0.1 six times: $$0.1^6 = 0.000001$$. With it, the factor is $$1.1^6 = 1.77$$.

So in this example the signal still arrives. It is not a guarantee: a block with the slope −1 would cancel the direct path. The real model also has a layer norm after each sum, which this small example leaves out.

Our model shows how much each sub-layer adds. The vectors that enter layer 1 have a length of 11 to 20. The attention outputs have a length of about 3 to 10:

```text
  x (layer input) norm per token: 19.5 18.9 19.6 19.7 14.0 18.3 19.8 20.2 20.3 18.5 15.0 11.4
  attention output norm per token: 9.7 3.7 3.7 9.3 9.3 3.2 3.9 10.4 6.5 2.9 10.1 7.2
  cosine(x, LayerNorm(x + attn)) per token: 0.67 0.71 0.76 0.71 0.62 0.74 0.77 0.72 0.81 0.74 0.66 0.68
```

The change is smaller than the input, so the output still points in a similar direction. The cosine of 0.62 to 0.81 between input and output measures this (1 would be "same direction"). The layer edits the vector; it does not rewrite it.

> [!DEFINITION] Norm (length) of a vector
> The square root of the sum of the squares of its numbers. The vector $$(3, 4)$$ has the norm $$\sqrt{9 + 16} = 5$$. **Cosine similarity** compares two vectors by direction only: 1 means the same direction, 0 means at right angles.

{{FIG:sk2_residual|In short: the block writes only a change. The old vector takes the direct path around it, the two are added, and the layer norm resets the scale.}}

### The residual wrapper in code

In code, the residual connection with its layer norm is one line. We write it as a function of three things: the vector, the sub-layer and the norm. The same wrapper goes around attention and around the feed-forward network:

```python
def add_and_norm(x, sublayer, norm):
    """The residual wrapper of §3.1: LayerNorm(x + Sublayer(x))."""
    return norm(x + sublayer(x))
```

`sublayer` and `norm` are functions. The line reads like the paper's formula: compute `sublayer(x)`, add it to `x`, then normalize the sum. In our sentence, `x` has the shape (1, 12, 512), and `sublayer(x)` must have the same shape. With a wrong shape, the addition usually fails. Sometimes PyTorch stretches one tensor silently, which is worse. This is the $$d_{\text{model}}$$ rule in practice.

A common mistake is to write `norm(sublayer(x))` and forget the `+ x`. The code still runs, and the shapes still fit, but the direct path is gone. In a deep stack, such a model is much harder to train. With the released weights, its outputs would be wrong.

Another mistake is the order. `x + sublayer(norm(x))` is the "pre-norm" form of later models, which the next section explains. It needs different weights, so it does not match this model.

## Layer normalization

After each addition, the numbers of a vector can drift: one layer may make them large, another small. Layer normalization resets each vector to a standard scale, like a sound engineer who sets each track to the same volume before the mix.

For one vector $$v$$ of $$d$$ numbers:

$$
\text{LayerNorm}(v) = \gamma \odot \frac{v - \mu}{\sqrt{\sigma^2 + \epsilon}} + \beta,
\qquad \mu = \frac{1}{d}\sum_{j=1}^{d} v_j,
\qquad \sigma^2 = \frac{1}{d}\sum_{j=1}^{d} (v_j - \mu)^2
$$

Read it from left to right. $$\mu$$ is the mean of the $$d$$ numbers, and $$\sigma^2$$ is their variance (the mean squared distance from $$\mu$$). Subtract the mean and divide by the standard deviation $$\sigma$$: now the vector has mean 0 and standard deviation 1. The small $$\epsilon$$ avoids a division by zero. Then $$\gamma$$ and $$\beta$$, two learned vectors of $$d$$ numbers, let the model scale and move each number again where that helps. The sign $$\odot$$ means "multiply number by number".

A tiny example with $$d = 4$$ and $$v = (2, 0, -1, 3)$$. The mean is $$\mu = 4/4 = 1$$. The squared distances are $$1, 1, 4, 4$$, so $$\sigma^2 = 10/4 = 2.5$$ and $$\sigma = 1.581$$. The normalized vector is $$(0.632, -0.632, -1.265, 1.265)$$, with mean 0 and standard deviation 1.

The word "layer" in the name means that the statistics come from the numbers of one vector, for one token. They do not mix tokens or sentences. In our model, for the token "sat" after the first addition, the 512 numbers had mean 0.208 and standard deviation 0.836. We computed the layer norm by hand and compared it with the model's own layer:

```text
  token 2 (▁sat): x + attn has mean 0.208 and std 0.836
  max |layer norm by hand - library layer norm| = 4.77e-07
  max |our layer 1 output - library layer 1 output| = 0.00e+00
```

The last line is the full test. We rebuilt encoder layer 1 from the formula $$\text{LayerNorm}(x + \text{Sublayer}(x))$$, twice, with the library's own attention, network and layer norm inside. The two outputs agree exactly. With [all pieces written by ourselves](tr-an-encoder-layer-checked.md), a rounding difference of 0.000002 remains.

This confirms that the released model uses the same order as the paper: first add, then normalize.

The order matters. Here, the layer norm sits after the addition, on the main path. Many later models move it before the sub-layer, to the form $$x + \text{Sublayer}(\text{LayerNorm}(x))$$, which is easier to train in very deep stacks. The 2017 paper uses the form after the addition.

### Layer normalization in code

That check used the model's layer norm on one token. Here is our own function for all 12 tokens at once, our **Method 1**. The code pieces on this page come from one script, `tx_part2_scratch.py`. It first builds `x0`, the 12 vectors that enter layer 1, [from the embeddings](tr-feed-forward-and-embeddings.md#the-embedding-and-the-output-layer-in-code) and [the positions](tr-word-order-from-sines.md#the-position-encoding-in-code). Each line is one symbol of the formula:

```python
def layer_norm(x, gamma, beta, eps=1e-5):
    """Method 1: normalise each token vector over its own d_model numbers."""
    mu = x.mean(dim=-1, keepdim=True)                       # (1, n, 1): one mean per token
    var = ((x - mu) ** 2).mean(dim=-1, keepdim=True)        # (1, n, 1): divide by d, not d - 1
    x_hat = (x - mu) / torch.sqrt(var + eps)                # mean 0, standard deviation 1
    return gamma * x_hat + beta                             # learned scale and shift, (d_model,) each
```

`dim=-1` means "along the last axis", the 512 numbers of one token. So `mu` has one mean for each of the 12 tokens. `keepdim=True` keeps that axis with size 1, so `mu` has the shape (1, 12, 1), not (1, 12). Then `x - mu` works: PyTorch repeats the one mean over the 512 numbers of its token. This repetition is called **broadcasting**, and it appears in almost every line of Transformer code.

> [!DEFINITION] Broadcasting
> PyTorch's rule for maths between tensors of different shapes. An axis of size 1 is repeated to match the other tensor. In `x - mu`, the means have the shape (1, 12, 1) and `x` has (1, 12, 512). So each token's mean is subtracted from all 512 of its numbers.

**Method 2** is the model's own `nn.LayerNorm`. We feed both the input of layer 1, the 12 vectors of embedding plus position:

```python
L0 = enc.layers[0]
ln = L0.self_attn_layer_norm                                 # an nn.LayerNorm(512) with eps = 1e-5
with torch.no_grad():
    v = x0 + 0.0                                             # any (1, 12, 512) tensor works; we use layer 1's input
    ln_ours = layer_norm(v, ln.weight, ln.bias, ln.eps)
    ln_lib = ln(v)                                           # Method 2
    x_hat = layer_norm(v, torch.ones(d_model), torch.zeros(d_model))
```

```text
== 3. layer normalization
  input (1, 12, 512): token 1 ("▁cat") mean 0.255, std 0.794
  after normalising (before gamma, beta): mean -2.6e-08, std 1.0000
  gamma: mean 1.167, range 0.113 to 1.997; beta: mean -0.006
  max |ours - nn.LayerNorm| = 7.15e-07
  mistake, dividing by d - 1 (torch.var default): max |wrong - nn.LayerNorm| = 3.70e-03
```

Read the output from the top. The token "cat" enters with mean 0.255 and standard deviation 0.794. After the normalising step, its mean is 0 (the $$-2.6 \times 10^{-8}$$ is rounding) and its standard deviation is 1.0000. (The small $$\epsilon$$ keeps it a tiny bit below 1.)

Then $$\gamma$$ and $$\beta$$ act. The learned $$\gamma$$ is not 1 everywhere: its mean is 1.167, and it ranges from 0.113 to 1.997. So the model keeps some of the 512 numbers small and makes others large. Our function and `nn.LayerNorm` agree to $$7 \times 10^{-7}$$.

The last line is a real trap. `torch.var` divides by $$d - 1$$ by default, the "unbiased" variance of statistics. Layer norm divides by $$d$$. With $$d = 512$$, the difference is small, 0.0037 at most here. But it is not rounding: it is a bug. Our function avoids it by computing the mean of the squares itself.

> [!DEFINITION] Mean, variance and standard deviation
> The **mean** is the average. The **variance** is the average of the squared distances from the mean. The **standard deviation** is the square root of the variance: a typical distance from the mean.

> [!TIP] Try it yourself
> Normalize the vector $$v = (4, 0)$$. What are the mean, the standard deviation and the result?
>
> <details><summary>Show the answer</summary>
>
> The mean is 2. The squared distances are 4 and 4, so $$\sigma^2 = 4$$ and $$\sigma = 2$$. The result is $$(1, -1)$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Add:** the block computes a change, and the model adds it to the input. The input has a direct path around the block.
> - **The direct path also helps training.** The slope of $$x + F(x)$$ is $$1 + F'(x)$$, so the learning signal has a direct path too, and it vanishes less easily.
> - **Norm:** each token vector is moved to mean 0 and standard deviation 1 (almost exactly). Then two learned vectors scale and shift it.
> - **First add, then normalize.** The paper and our released model use this order. Many later models normalize before the block.

## Check yourself

<details><summary>You write <code>norm(sublayer(x))</code> by mistake. Does the program stop?</summary>

No. All shapes fit. But the direct path is gone, and the numbers are wrong.

</details>

<details><summary>Does layer norm mix the words of a sentence?</summary>

No. Each mean and each standard deviation comes from the 512 numbers of one token.

</details>

<details><summary>The attention block changed the vector of "cat" by 3.7, and the vector had a length of 18.9. What does that tell you?</summary>

The block edits the vector. It does not replace it.

</details>

**Next:** what is inside [the small network that follows attention](tr-feed-forward-and-embeddings.md), and where the word vectors come from.

## The paper and the code

`tx_part2.py` rebuilds layer 1. `tx_part2_scratch.py` holds `add_and_norm` and `layer_norm`.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.1 · [ResNet](https://arxiv.org/abs/1512.03385) · [Layer normalization](https://arxiv.org/abs/1607.06450) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-feed-forward-and-embeddings
title: "The Small Network and the Big Table"
description: "Two thirds of the weights of an encoder layer sit in a small network that looks at one word at a time. One big table turns words into vectors and back. By hand and in code."
covers: "§3.3, §3.4"
-->

Ask where the weights of a Transformer are, and most people say: in the attention. They are not. In each encoder layer, attention holds one third of them. A plain two-step network holds the rest. And the largest single piece of the model is a table of words.

This page is about these two parts. The first is the **feed-forward network**, which works on each word alone, after [attention](part-3-attention.md) has let the words exchange information. The second is the **embedding** table, which turns a word into 512 numbers at the start, and 512 numbers into a word at the end.

## The feed-forward network {§3.3}

> [!PAPER] · §3.3
> [![Section 3.3, Position-wise Feed-Forward Networks, with applied to each position separately and identically, two linear transformations with a ReLU activation, different parameters, two convolutions with kernel size 1 and d_ff = 2048 highlighted, and Equation 2](/img/papers/transformer/p2-ffn.png)](/img/papers/transformer/p2-ffn.png)
>
> **What it says:** each layer has a feed-forward network, "applied to each position separately and identically". It is "two linear transformations with a ReLU activation" in between: $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$. Each layer has "different parameters". The inner size is "dff = 2048".
>
> **What it means:**
>
> Attention is a meeting of all the words. After it, each token thinks alone. The same small network runs on each of the 12 vectors, one at a time. "Identically" means that all positions use the same weights, so the word in position 1 and the word in position 9 get the same treatment.
>
> The network makes each vector wider and then narrow again: 512 numbers go to 2048, and then back to 512. The wide middle gives the model room to compute many features of each token. The ReLU in the middle sets the negative numbers to zero, so the network is not one big linear function.
>
> "Two convolutions with kernel size 1" is the same idea in the words of image models. A convolution of size 1 looks at one position at a time. It is a second name for "the same small network at each position".

{{FIG:sk2_ffn|In short: each word goes from 512 numbers to 2048 and back to 512, alone. In the wide middle, the ReLU sets negative numbers to 0.}}

> [!DEFINITION] Linear transformation
> A multiplication by a matrix of learned weights, plus a learned vector called the **bias**: $$xW + b$$. It turns a vector of one size into a vector of another size. Each number of the output is a weighted sum of all the numbers of the input.

> [!DEFINITION] ReLU
> The function $$\max(0, x)$$: it keeps a positive number and changes a negative number to 0. Without a function like this between two linear transformations, the two would collapse into one: $$(xW_1 + b_1)W_2 + b_2 = x(W_1W_2) + (b_1W_2 + b_2)$$.

Equation 2 reads from the inside out. Multiply the vector $$x$$ by $$W_1$$ (512 × 2048) and add $$b_1$$: now there are 2048 numbers. Apply the ReLU: each negative number becomes 0. Multiply by $$W_2$$ (2048 × 512) and add $$b_2$$: we are back to 512 numbers.

$$
\text{FFN}(x) = \max(0,\ xW_1 + b_1)\,W_2 + b_2
$$

A tiny example with 2 numbers in and 3 in the middle. Let $$x = (1, 2)$$ and

$$
W_1 = \begin{pmatrix} 1 & 0 & -1 \\ 0 & 1 & 1 \end{pmatrix},\quad b_1 = (0, -3, 0),\quad
W_2 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix},\quad b_2 = (0, 0)
$$

Then $$xW_1 = (1, 2, 1)$$, and with $$b_1$$ we get $$(1, -1, 1)$$. The ReLU changes the $$-1$$ to $$0$$: $$(1, 0, 1)$$. Multiply by $$W_2$$: $$1 \times (1, 0) + 0 \times (0, 1) + 1 \times (1, 1) = (2, 1)$$. The middle unit with a negative value had no effect on the output. This on and off switching is what makes the network more than a linear map.

Our script checks the shapes and the "separately" claim in the released model:

```text
  W1 (512, 2048)  b1 (2048,)  W2 (2048, 512)  b2 (512,)
  one token: 512 -> 2048 -> 512
  max |each token alone - whole sentence at once| = 5.72e-05
  hidden units near zero (|h| < 0.001) for this sentence: 0.2% (Marian uses swish, the paper uses ReLU)
```

We ran the network on each token alone and on all 12 tokens at once. The results agree to about 0.00006, the size of rounding differences in 32-bit numbers. So the feed-forward network never mixes tokens: only attention does that.

The last line shows one difference from the paper. MarianMT uses the **swish** function, also called SiLU, in place of ReLU. It is $$x \cdot \text{sigmoid}(x)$$, where $$\text{sigmoid}(x) = 1/(1 + e^{-x})$$ lies between 0 and 1. For $$x = -2$$ the sigmoid is 0.119, so swish gives −0.238. Swish is close to 0 for negative inputs but not exactly 0. So only 0.2% of the hidden numbers are near zero here; with ReLU, many would be exactly zero.

The feed-forward network is small in idea but large in weights. Our script counts them:

```text
  encoder layer: attention 1,050,624  feed-forward 2,099,712  layer norms 2,048  total 3,152,384
  feed-forward share of an encoder layer: 66.6%
```

Check the feed-forward count by hand: $$512 \times 2048 + 2048 + 2048 \times 512 + 512 = 2{,}099{,}712$$. Attention has four matrices of 512 × 512 plus their biases: $$4 \times 262{,}656 = 1{,}050{,}624$$. So two thirds of each encoder layer is the feed-forward network, not attention.

### The feed-forward network in code

Equation 2 becomes two lines of code. We pass the activation function as an argument, so that we can try both swish and ReLU:

```python
def swish(z):
    return z * torch.sigmoid(z)                              # Marian's activation; the paper uses max(0, z)


def ffn(x, W1, b1, W2, b2, act):
    """Method 1: FFN(x) = act(x W1 + b1) W2 + b2, applied to every token with the same weights."""
    hidden = act(x @ W1 + b1)                                # (1, n, 512) @ (512, 2048) -> (1, n, 2048)
    return hidden @ W2 + b2                                  # (1, n, 2048) @ (2048, 512) -> (1, n, 512)
```

Now we take the weights from the model. Here is the detail that confuses almost everyone the first time. `nn.Linear` stores its weight with the shape (out, in), so `fc1.weight` is (2048, 512). The paper writes $$x W_1$$ with $$W_1$$ of the shape (512, 2048). So the paper's $$W_1$$ is the transpose, `.T`:

```python
W1, b1 = L0.fc1.weight.T, L0.fc1.bias                        # nn.Linear stores (out, in); the paper's W1 is (in, out)
W2, b2 = L0.fc2.weight.T, L0.fc2.bias
with torch.no_grad():
    s = L0.self_attn_layer_norm(x0 + L0.self_attn(x0)[0])    # the FFN input in layer 1: (1, 12, 512)
    f_ours = ffn(s, W1, b1, W2, b2, swish)
    f_lib = L0.fc2(L0.activation_fn(L0.fc1(s)))              # Method 2: two nn.Linear layers and SiLU
    f_relu = ffn(s, W1, b1, W2, b2, torch.relu)
    hid_relu = torch.relu(s @ W1 + b1)
```

The input `s` is the real input of the feed-forward network in layer 1: the 12 token vectors after attention and the first Add & Norm. **Method 2** is the library's path: `fc1`, the activation and `fc2`.

```text
== 4. position-wise feed-forward network
  W1 (512, 2048)  b1 (2048,)  W2 (2048, 512)  b2 (512,)
  x (1, 12, 512) -> x W1 + b1 (1, 12, 2048) -> act -> times W2 + b2 (1, 12, 512)
  max |ours (swish) - library fc1, SiLU, fc2| = 7.63e-06
  swish(z) = z * sigmoid(z): swish(-2) = -0.238, swish(0) = 0, swish(2) = 1.762
  with ReLU in place of swish: 93.2% of the 2048 hidden numbers are exactly 0; output changes by up to 1.59
```

Follow the shapes of the second line. The 12 vectors of 512 numbers become 12 vectors of 2048 numbers, and then 12 vectors of 512 again. The 12 never changes, because the network never mixes tokens. Our code and the library agree to about $$8 \times 10^{-6}$$, which is rounding in a sum of 2048 products.

The last two lines show how swish differs from ReLU. Swish lets a small negative value through: $$\text{swish}(-2) = -0.238$$, where ReLU gives 0. For large inputs, the two are close: $$\text{swish}(2) = 1.762$$, against 2.

If we put ReLU into this layer, 93.2% of the hidden numbers of the 12 tokens become exactly 0. So on average, few of the 2048 units are "on" for a token. The output of the layer then changes by up to 1.59. That is a different computation, so released weights should run with the activation that they were trained with. With ReLU in this one layer, our test sentence still got the same translation. One sentence does not show how much quality is lost.

## Embeddings and the shared matrix {§3.4}

> [!PAPER] · §3.4
> [![Section 3.4, Embeddings and Softmax, with learned embeddings, predicted next-token probabilities, share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, and multiply those weights by the square root of d_model highlighted](/img/papers/transformer/p2-embeddings.png)](/img/papers/transformer/p2-embeddings.png)
>
> **What it says:** the model uses "learned embeddings" to turn tokens into vectors of $$d_{\text{model}}$$ numbers, and a linear layer and softmax to give "predicted next-token probabilities". It shares "the same weight matrix between the two embedding layers and the pre-softmax linear transformation". In the embeddings, it multiplies "those weights by √dmodel".
>
> **What it means:**
>
> An embedding is a table with one row for each token of the vocabulary. Each row is a vector of 512 learned numbers. To read the token with id 12064 ("cat"), the model takes row 12064. Training moves the rows so that tokens with similar uses get similar vectors.
>
> At the top of the decoder, the model must do the reverse. It has a vector of 512 numbers and must give a score to each token of the vocabulary. The paper uses the same table for this. The score of a token is the dot product of the decoder vector with that token's row. So a vector that points the way of the "Katze" row gives a high score to "Katze". (The length of a row counts too.)
>
> One table does three jobs: the encoder input, the decoder input and the output scores. This needs a vocabulary that both languages share, which [the paper builds in Section 5](part-5-training.md). The saving is large, as our numbers show.

> [!DEFINITION] Embedding
> A learned table that maps each token id to a vector. The table has one row per token in the vocabulary and $$d_{\text{model}}$$ columns.

> [!DEFINITION] Softmax
> A function that turns a list of scores into probabilities. It takes $$e$$ to the power of each score and divides each result by their sum. The outputs are positive and add up to 1, and the largest score gets the largest probability.

Our model shares the table in the same way:

```text
  shared embedding matrix   58,101 x 512 = 29,747,712
  encoder embedding is the shared matrix: True; decoder embedding: True; output layer: True
  without sharing: 3 x 29,747,712 = 89,243,136 numbers; with sharing: 29,747,712
```

The script checked that the three layers point to the same memory, not to three equal copies. Sharing saves about 59.5 million numbers. The script counts 74,410,496 numbers in the whole model, so the shared table alone is 40% of it. Of these, $$2 \times 512 \times 512 = 524{,}288$$ are two fixed tables of positions. The trained weights are 73,886,208: the table and the twelve layers.

For comparison, Table 3 of the paper gives 65 million weights for its base model. Its vocabulary of about 37,000 tokens is smaller than Marian's 58,101.

### Why multiply by $$\sqrt{d_{\text{model}}}$$?

The paper gives no reason for the scale, so here is our reading. The embedding and the position vector are added. If one of them is much larger than the other, the sum is mostly that one.

In our model, the rows of the table are small, and the position vectors are not:

```text
  embedding row norm: median 1.08  (min 0.00, max 2.21)
  times sqrt(512) = 22.63: median 24.5
  position vector norm: 16.00 at pos 0, 16.00 at pos 10, sqrt(256) = 16
```

A row has a typical length of 1.08. A position vector always has the length 16, because it holds 256 pairs of $$\sin$$ and $$\cos$$, and each pair gives $$\sin^2 + \cos^2 = 1$$. Without the scale, the word would be a whisper next to its position. With $$\sqrt{512} = 22.63$$, the word has a typical length of 24.5 and the position 16. The word now leads, and the position is still clearly present. The row with length 0.00 belongs to the token `<pad>`.

Marian also starts its decoder with this token. So the first input of the decoder is a word vector of zeros plus the vector of position 0.

The shared table explains why the rows are small. The same rows also make the output scores, and large rows would give extreme scores. So the table stays small, and the scale is applied only where the table is used as an embedding.

### The embedding and the output layer in code

The embedding is a table lookup. In PyTorch, `E[ids]` picks one row of `E` for each id. With ids of the shape (1, 12), it gives the shape (1, 12, 512). Then we multiply by $$\sqrt{512}$$:

```python
def embed(ids, E):
    """Method 1: pick one row of the table E for each token id, then scale by sqrt(d_model)."""
    rows = E[ids]                                   # (1, n) ids -> (1, n, d_model) vectors
    return rows * math.sqrt(d_model)                # sqrt(512) = 22.627


E = model.model.shared.weight                       # (58101, 512): one row per vocabulary token
with torch.no_grad():
    x_ours = embed(ids, E)
    x_lib = enc.embed_tokens(ids) * enc.embed_scale  # Method 2: nn.Embedding, then Marian's scale
```

```text
== 1. embedding: row lookup times sqrt(d_model)
  table E (58101, 512), ids (1, 12) -> vectors (1, 12, 512)
  row 12064 ("▁cat") first 4 numbers: [0.0251, 0.0315, -0.0259, 0.0201]
  after the scale x 22.627:          [0.5674, 0.7125, -0.5864, 0.4555]
  max |ours - library| = 0.00e+00
```

The row of "cat" starts with 0.0251, 0.0315, and so on: small numbers, as the median length of 1.08 suggests. The scale makes them 0.5674, 0.7125. Our lookup equals the library's `nn.Embedding` exactly, because `nn.Embedding` is this lookup and nothing more.

Now the other end of the model. The decoder's last layer gives one vector of 512 numbers for each German position. The output layer must turn each one into 58,101 scores. With the shared table, this is a product with the transposed table, $$h E^\top$$, plus a bias:

```python
de_ids = tok(text_target=['Die Katze saß auf der Matte, weil sie müde war.'], return_tensors='pt')['input_ids']
with torch.no_grad():
    out = model(input_ids=ids, labels=de_ids, output_hidden_states=True)
    top = out.decoder_hidden_states[-1]                       # (1, m, 512): the last decoder layer
    logits_ours = top @ E.T + model.final_logits_bias         # (1, m, 512) @ (512, 58101) -> (1, m, 58101)
```

```text
== 8. the output layer reuses the embedding table
  decoder vectors (1, 14, 512) @ E^T (512, 58101) -> logits (1, 14, 58101)
  max |ours - model logits| = 0.00e+00
  position 0 (after the start token), top 3: ▁Die 0.768, ▁Der 0.033, ▁Sie 0.015
  position 1: the row of ▁Katze gets score rank 1 of 58,101
```

Follow the shapes. The decoder gives 14 vectors, one for each German token. Each vector times $$E^\top$$ (512 × 58,101) gives 58,101 scores. The result has the shape (1, 14, 58101), and it equals the model's own logits exactly. MarianMT adds one small extra: `final_logits_bias`, a bias of one number per token. The paper does not mention one.

The score of a token is the dot product of the decoder vector with that token's row of $$E$$, plus the token's bias. At position 0, after the start token, "Die" gets the highest score: the softmax gives it 0.768. Without the bias it would get only 0.414, so this small extra matters. At position 1, the row of "Katze" gets the highest score of all 58,101 rows. 

"cat" and "Katze" are different tokens, so they have different rows of the one table. What is shared is each token's own row. The row that says "Katze" when the decoder reads the word is also the row that scores "Katze" when the decoder writes. This is the meaning of tied weights.

> [!TIP] Try it yourself
> Use the small network of this page with $$x = (3, 1)$$. What comes out?
>
> <details><summary>Show the answer</summary>
>
> $$xW_1 = (3, 1, -2)$$. Add $$b_1 = (0, -3, 0)$$: $$(3, -2, -2)$$. The ReLU gives $$(3, 0, 0)$$. Times $$W_2$$, the output is $$(3, 0)$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The feed-forward network works on each token alone:** 512 numbers to 2048, a ReLU, and back to 512.
> - **It holds two thirds of the weights** of an encoder layer, 2,099,712 of 3,152,384.
> - **One table, three jobs.** The same matrix is the encoder embedding, the decoder embedding and the output layer. In our model this saves about 59.5 million numbers.
> - **The scale $$\sqrt{512} = 22.63$$** lifts the small rows of the table (typical length 1.08) above the position vectors (length 16).

## Check yourself

<details><summary>Why does the network need the ReLU?</summary>

Without it, the two steps would act like one matrix and one bias. The second step would add nothing new.

</details>

<details><summary>What does "position-wise" mean?</summary>

The same network, with the same weights, runs on each token alone. Only attention mixes tokens.

</details>

<details><summary>How can one table both read and write words?</summary>

To read, the model takes the row of a token. To write, it compares its vector with every row, and the best match gets the highest score.

</details>

**Next:** the model still cannot tell the order of the words, and [waves repair that](tr-word-order-from-sines.md).

## The paper and the code

`tx_part2.py` counts the weights. `tx_part2_scratch.py` holds `ffn` and `embed`. `tx_part2_checks.py` makes the tests with ReLU and without the bias.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.3 and §3.4 · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-word-order-from-sines
title: "Word Order from Sines and Cosines"
description: "Attention alone sees a bag of words. The paper adds a vector for each position, made of waves. Why waves, how a shift becomes a rotation, and the whole table in code."
covers: "§3.5"
-->

"Dog bites man" is a bad day for a man. "Man bites dog" is news. The words are the same, and only the order differs.

[Attention](part-3-attention.md) compares every word with every other word, and it does not see the order at all. So the model must be told where each word stands. This page shows how the paper does it. It adds a second vector to each word vector, and that vector is a clock with 256 hands.

## Positional encoding {§3.5}

> [!PAPER] · §3.5
> [![The first paragraph of Section 3.5, Positional Encoding, with no recurrence and no convolution, relative or absolute position, add positional encodings and same dimension d_model highlighted](/img/papers/transformer/p2-pe-1.png)](/img/papers/transformer/p2-pe-1.png)
>
> **What it says:** because the model has "no recurrence and no convolution", it must get information about the "relative or absolute position" of the tokens. So the paper adds "positional encodings" to the input embeddings. They have the "same dimension dmodel", so that the two can be summed.
>
> **What it means:**
>
> Attention compares every token with every token, but it does not know which token came first. To the attention of the encoder, a sentence is a bag of words. "Dog bites man" and "man bites dog" would look the same. A recurrent model knows the order because it reads word after word. A convolution knows it because it looks at neighbours. The Transformer has neither, so it must get the order from outside.
>
> The solution is a label of position. For each position (0, 1, 2 and so on), the model has a vector of 512 numbers. It adds this vector to the embedding of the token in that position. The token "cat" in position 1 then has a different input vector than "cat" in position 7.

{{FIG:sk2_input|In short: the word vector says what, the position vector says where. The model adds the two.}}

Our script tests the bag-of-words claim. It takes encoder layer 1 and swaps the first and fourth tokens ("The" and "on"). Without positions, the layer gives exactly the same vectors, only in the swapped order. With positions, the outputs change:

```text
  swap tokens 0 and 3 (▁The <-> ▁on), no positions: outputs are the same vectors, swapped; max difference 1.4e-06
  same swap with positions added: max difference 2.67
```

The first line is the problem in numbers: without positions, the layer cannot see that the order changed. The difference of 0.0000014 is rounding only.

> [!PAPER] · §3.5
> [![The sine and cosine formulas of Section 3.5 and the paragraph under them, with geometric progression from 2π to 10000 · 2π, attend by relative positions and PE pos+k can be represented as a linear function highlighted](/img/papers/transformer/p2-pe-2.png)](/img/papers/transformer/p2-pe-2.png)
>
> **What it says:** the encoding uses "sine and cosine functions of different frequencies": $$PE_{(pos,2i)} = \sin(pos/10000^{2i/d_{\text{model}}})$$ and $$PE_{(pos,2i+1)} = \cos(pos/10000^{2i/d_{\text{model}}})$$. The wavelengths form "a geometric progression from 2π to 10000 · 2π". The reason: "for any fixed offset k, PEpos+k can be represented as a linear function of PEpos".
>
> **What it means:**
>
> Think of a clock with many hands. The second hand turns fast, the minute hand slower, the hour hand slower still. From the positions of all hands you can read the time exactly. The position encoding is a clock with 256 hands. Each hand is one pair of numbers, a sine and a cosine, and each turns at its own speed as the position grows.
>
> The fastest hand makes a full turn every $$2\pi = 6.28$$ positions, so it tells near neighbours apart. The slowest needs about $$10000 \cdot 2\pi$$ positions, so over a sentence it moves slowly and tells the beginning from the end. Each hand is a fixed factor slower than the one before: that is a "geometric progression".
>
> The last sentence is the deep reason. To move a clock forward by 5 minutes, you turn each hand by a fixed angle, the same for any start time. In the same way, $$PE_{pos+k}$$ is $$PE_{pos}$$ turned by fixed angles that depend only on $$k$$. So "3 places back" is the same turn everywhere in the sentence. The authors expected that this makes it easy to learn to attend by relative positions.

The formula, read from left to right:

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right), \qquad
PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/d_{\text{model}}}}\right)
$$

- $$pos$$ is the position of the token: 0, 1, 2 and so on.
- $$i$$ numbers the pairs, from 0 to 255. Pair $$i$$ fills dimensions $$2i$$ (the sine) and $$2i + 1$$ (the cosine).
- $$10000^{2i/d_{\text{model}}}$$ sets the speed of pair $$i$$. For $$i = 0$$ it is 1, so the angle is the position itself, in radians. For larger $$i$$ it grows, and the hand turns more slowly.

A tiny example: position 1, pair 0. The angle is $$1 / 10000^{0} = 1$$ radian, so $$PE_{(1,0)} = \sin 1 = 0.8415$$ and $$PE_{(1,1)} = \cos 1 = 0.5403$$. For pair 1, the angle is $$1 / 10000^{2/512} = 0.9647$$, so $$PE_{(1,2)} = \sin 0.9647 = 0.8219$$. Our script computes the same table:

```text
  pos  dim0 sin   dim1 cos   dim2 sin   dim3 cos  ...  dim510 sin  dim511 cos
    0    0.0000    1.0000    0.0000    1.0000  ...   0.000000   1.000000
    1    0.8415    0.5403    0.8219    0.5697  ...   0.000104   1.000000
    2    0.9093   -0.4161    0.9364   -0.3509  ...   0.000207   1.000000
    3    0.1411   -0.9900    0.2451   -0.9695  ...   0.000311   1.000000
   10   -0.5440   -0.8391   -0.2200   -0.9755  ...   0.001037   0.999999
   50   -0.2624    0.9650   -0.8953   -0.4454  ...   0.005183   0.999987
```

Read the columns. The first two dimensions change a lot from one position to the next. The last two barely move: even at position 50, dimension 511 is still 0.99999. Position 0 is always $$(0, 1, 0, 1, \ldots)$$, because $$\sin 0 = 0$$ and $$\cos 0 = 1$$.

{{FIG:p2_waves|Three dimensions of the position encoding over positions 0 to 63. Each is a sine wave with its own wavelength: 6.3, 19.9 and 62.8 positions. Low dimensions turn fast; high dimensions turn slowly.}}

The wavelength of pair $$i$$ is $$2\pi \cdot 10000^{2i/d_{\text{model}}}$$:

```text
  wavelengths (positions per full turn) for i = 0, 1, 2, 32, 64, 128, 192, 255: 6.3, 6.5, 6.8, 19.9, 62.8, 628.3, 6,283.2, 60,611.5
  shortest 2*pi = 6.28; longest limit 10000*2*pi = 62,832
```

Every 64 pairs, the wavelength grows by a factor of 10: 6.3, 62.8, 628.3, 6,283.2. The last pair, $$i = 255$$, has 60,611.5, just under the limit of 62,832 that the paper names.

The released model stores the same numbers in a different order: first all 256 sines, then all 256 cosines. Our script put the paper's table in that order and compared:

```text
  max |paper formula (reordered) - model table| = 2.98e-08
```

The values are the paper's formula. A new model could be trained with either order. But a trained model needs the order that it was trained with.

### Why a shift is a rotation

Take one pair with the speed $$\omega = 1/10000^{2i/d_{\text{model}}}$$. At position $$pos$$ it holds $$(\sin \omega\, pos,\ \cos \omega\, pos)$$. The angle-sum rules of trigonometry give the pair at position $$pos + k$$:

$$
\begin{pmatrix} \sin \omega(pos+k) \\ \cos \omega(pos+k) \end{pmatrix}
=
\begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix}
\begin{pmatrix} \sin \omega\, pos \\ \cos \omega\, pos \end{pmatrix}
$$

The matrix in the middle depends on $$k$$ and $$\omega$$ but not on $$pos$$. It is a rotation by the angle $$\omega k$$ (clockwise, if the sine is drawn to the right and the cosine up). So "move $$k$$ places forward" is the same matrix at every position. This is the "linear function" of the paper. Our script applied this matrix with $$k = 5$$ to every pair and every position from 0 to 49:

```text
  PE(pos + 5) = rotation(k=5) applied to PE(pos), max error over pos 0..49 and all 256 pairs: 6.2e-15
```

The error is at the limit of 64-bit arithmetic: the rule is exact.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_clocks"></div><figcaption>Three of the 256 pairs as clock hands that move along the text. Walk from position 0 to 63 and watch each hand turn at its own speed. Then move two different positions by 5: the hands turn by the same angles at both, so the shift is one fixed rotation.</figcaption></figure>

A second consequence is useful for attention, which compares vectors with dot products. The dot product of two position vectors is $$\sum_i \cos(\omega_i k)$$, which depends only on the distance $$k$$:

```text
  dot product PE(pos) . PE(pos + k) for pos = 0, 7, 20, 40:
    k =  0:  256.00   256.00   256.00   256.00
    k =  1:  249.10   249.10   249.10   249.10
    k =  2:  231.73   231.73   231.73   231.73
    k =  5:  189.60   189.60   189.60   189.60
    k = 10:  173.79   173.79   173.79   173.79
    k = 20:  157.57   157.57   157.57   157.57
```

Each row has four equal numbers. The starting position does not matter; only the distance does. The number is the same for 3 places ahead and 3 places back, so it does not tell the direction. In this table, the number falls as the distance grows, so near positions look more alike than far ones. Over longer distances, the curve also has small bumps: from 43 to 44 places apart, it rises from 134.76 to 134.77.

{{FIG:p2_dots|The dot product of two position vectors against their distance k. The curves from position 0 and from position 3 are the same: the dot product depends only on the distance.}}

### The position encoding in code

Our first script filled the table of sines and cosines with two loops, one value at a time. Real code computes the whole table at once. Here is our **Method 1**, in the paper's order:

```python
def positional_encoding(n_pos, d_model):
    """Method 1: the formula of §3.5, in the paper's order (sin in even dimensions, cos in odd ones)."""
    pos = torch.arange(n_pos, dtype=torch.float64).unsqueeze(1)          # (n_pos, 1): 0, 1, 2, ...
    i = torch.arange(d_model // 2, dtype=torch.float64).unsqueeze(0)     # (1, 256): pair number i
    angle = pos / 10000 ** (2 * i / d_model)                             # (n_pos, 256): one angle per pair
    PE = torch.zeros(n_pos, d_model, dtype=torch.float64)
    PE[:, 0::2] = torch.sin(angle)                                       # dimensions 0, 2, 4, ...
    PE[:, 1::2] = torch.cos(angle)                                       # dimensions 1, 3, 5, ...
    return PE
```

The trick is in the two `unsqueeze` calls. `pos` becomes a column of the shape (12, 1), and `i` becomes a row of the shape (1, 256). Broadcasting turns `pos / 10000 ** (2 * i / d_model)` into a full table of the shape (12, 256): one angle for each position and each pair. Then `0::2` means "every second column, from column 0", and `1::2` "every second column, from column 1". So the sines go into the even dimensions and the cosines into the odd ones.

**Method 2** is the model's frozen table. We also build Marian's order, all sines first, and add the positions to our embeddings:

```python
with torch.no_grad():
    PE = positional_encoding(n, d_model)                                 # (12, 512)
    PE_marian = torch.cat([PE[:, 0::2], PE[:, 1::2]], dim=1)             # Marian: all 256 sines, then all 256 cosines
    PE_lib = enc.embed_positions(ids.shape)                              # Method 2: the model's frozen table
log('')
log('== 2. sinusoidal position encoding')
log(f'  PE {tuple(PE.shape)}; position 1, dims 0-3: {[round(v, 4) for v in PE[1, :4].tolist()]}')
log(f'  max |our formula (paper order) - model table| = {diff(PE.float(), PE_lib):.2f}  (different order)')
log(f'  max |our formula (sines first) - model table| = {diff(PE_marian.float(), PE_lib):.2e}')
with torch.no_grad():
    x0 = x_ours + PE_marian.float()                                      # (1, 12, 512): the input of layer 1
    eo = enc(input_ids=ids, output_hidden_states=True)
```

```text
== 2. sinusoidal position encoding
  PE (12, 512); position 1, dims 0-3: [0.8415, 0.5403, 0.8219, 0.5697]
  max |our formula (paper order) - model table| = 2.00  (different order)
  max |our formula (sines first) - model table| = 0.00e+00
  input of layer 1 = embedding + PE (1, 12, 512); max |ours - library| = 0.00e+00
```

In the paper's order, our table differs from the model's by 2.00. That is the largest possible gap between two numbers from -1 to 1. In Marian's order, the difference is exactly 0. This is a real trap for a learner who loads released weights into their own code. Both orders are correct versions of §3.5, but a trained model only works with the order that it learned. The last line shows that embedding plus position, by our code, is exactly the input of the library's layer 1.

> [!PAPER] · §3.5
> [![The last paragraph of Section 3.5, with nearly identical results and extrapolate to sequence lengths longer highlighted](/img/papers/transformer/p2-pe-3.png)](/img/papers/transformer/p2-pe-3.png)
>
> **What it says:** the team also tried "learned positional embeddings" and got "nearly identical results" (Table 3, row E). They chose the sine version because "it may allow the model to extrapolate to sequence lengths longer than the ones encountered during training".
>
> **What it means:**
>
> The other choice is a learned table, like the word embedding: one row of 512 free numbers for each position. Training fills the rows. It worked just as well, which tells us that the exact form of the label is not critical. The model mostly needs some distinct label for each position.
>
> The sine version has one advantage in theory. A learned table has rows only for the positions seen in training; a sentence longer than that has no label. The formula gives a value for any position, even position 10,000. Note the word "may": the paper does not test this claim. [A later page](tr-what-matters-in-the-design.md) reads row E of Table 3.

> [!TIP] Try it yourself
> Take one hand with the speed $$\omega = \pi/2$$, so it makes a quarter turn for each position. Write the pair $$(\sin, \cos)$$ at positions 0, 1 and 2. What does "one place forward" do?
>
> <details><summary>Show the answer</summary>
>
> The pairs are $$(0, 1)$$, $$(1, 0)$$ and $$(0, -1)$$. Each step turns the hand by 90 degrees, at every position.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Without positions, the encoder's attention sees a bag of words.** In our test, swapping two tokens only swapped the outputs.
> - **Each position gets a vector of sines and cosines.** The model adds it to the word vector.
> - **It is a clock with 256 hands.** The fastest turns once in 6.3 positions, the slowest once in about 60,611.
> - **A shift by $$k$$ places is a fixed rotation,** the same at every position. The dot product of two positions depends only on their distance.

## Check yourself

<details><summary>Why is one wave not enough?</summary>

It repeats. With a wave of 6.3 positions, a place and another one about 6 places later look almost alike. Slower waves tell them apart.

</details>

<details><summary>Learned position vectors gave nearly the same score. Why did the authors choose sines?</summary>

The formula gives a value for any position. They hoped it would work for longer sentences than those in training, but they did not test it in this paper.

</details>

<details><summary>Our table and the model's table differed by 2.00 at first. Was one of them wrong?</summary>

No. They held the same numbers in a different order. But a trained model works only with the order that it learned.

</details>

**Next:** we put all the pieces together and [test a full encoder](tr-an-encoder-layer-checked.md).

## The paper and the code

`tx_part2.py` computes the table and tests the rotation. `tx_part2_scratch.py` holds `positional_encoding`.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.5 · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

<!--PAGE
slug: tr-an-encoder-layer-checked
title: "A Whole Encoder from Our Own Pieces"
description: "We stack our own functions into the six-layer encoder of a released translator and get its numbers back. Then we break one detail at a time and measure the damage."
covers: "§3.1 (the full encoder), checked in code"
-->

You built every part of a clock, and now you put it together. Does it keep time? The only way to know is to hold it next to a clock that you trust.

Our clock is the **encoder** of the Transformer, the half that reads the sentence. Its parts are [the residual connection and the layer norm](tr-residual-connections-and-layer-norm.md), [the feed-forward network and the embedding](tr-feed-forward-and-embeddings.md) and [the positions](tr-word-order-from-sines.md). The trusted clock is a released English-to-German model. We use its trained weights in our own code, and every number must agree.

## One encoder layer from our own pieces

We have every block of the encoder except attention, and [the pages on attention](part-3-attention.md) explain it line by line. Here we only need a working version, so that we can build a full layer. The comments give the shapes for our 12 tokens:

```python
def self_attention(x, attn):
    """Method 1: softmax(Q K^T / sqrt(d_k)) V in h = 8 heads, then the output projection W_O."""
    B, n, _ = x.shape
    Q = x @ attn.q_proj.weight.T + attn.q_proj.bias              # (1, n, 512)
    K = x @ attn.k_proj.weight.T + attn.k_proj.bias              # (1, n, 512)
    V = x @ attn.v_proj.weight.T + attn.v_proj.bias              # (1, n, 512)
    Q = Q.view(B, n, h, d_k).transpose(1, 2)                     # (1, 8, n, 64): 8 heads of 64 numbers
    K = K.view(B, n, h, d_k).transpose(1, 2)
    V = V.view(B, n, h, d_k).transpose(1, 2)
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)            # (1, 8, n, n): every token against every token
    weights = torch.softmax(scores, dim=-1)                      # each row adds up to 1
    heads = weights @ V                                          # (1, 8, n, 64)
    concat = heads.transpose(1, 2).reshape(B, n, d_model)        # (1, n, 512): the 8 heads side by side
    return concat @ attn.out_proj.weight.T + attn.out_proj.bias  # (1, n, 512)
```

Each token first gives three new vectors: a query (what it looks for), a key (what it offers) and a value (what it hands over). Each is made from all 512 numbers of the token.

The new idea for this page is the shape (1, 8, 12, 64). These new vectors are cut into 8 heads of 64 numbers, and each head computes its own 12 × 12 table of scores. [The page on heads](tr-multi-head-attention.md#multi-head-attention-from-scratch-line-by-line) goes through the code. At the end, the 8 heads are put side by side again, back to 512 numbers.

```text
== 5. multi-head self-attention (shapes; Part 3 explains the formula)
  x (1, 12, 512) -> Q, K, V (1, 12, 512) -> 8 heads (1, 8, 12, 64) -> scores (1, 8, 12, 12) -> output (1, 12, 512)
  max |ours - library attention| = 1.43e-06
```

Now the whole layer is two calls of [our residual wrapper](tr-residual-connections-and-layer-norm.md#the-residual-wrapper-in-code), `add_and_norm`, with our `layer_norm` and [our `ffn`](tr-feed-forward-and-embeddings.md#the-feed-forward-network-in-code). The first wraps attention, and the second wraps the feed-forward network. Each sub-layer has its own layer norm, with its own $$\gamma$$ and $$\beta$$:

```python
def encoder_layer(x, L):
    """One encoder layer from our own pieces, with the weights of the Marian layer L."""
    ln1 = lambda t: layer_norm(t, L.self_attn_layer_norm.weight, L.self_attn_layer_norm.bias)
    ln2 = lambda t: layer_norm(t, L.final_layer_norm.weight, L.final_layer_norm.bias)
    attn = lambda t: self_attention(t, L.self_attn)
    ff = lambda t: ffn(t, L.fc1.weight.T, L.fc1.bias, L.fc2.weight.T, L.fc2.bias, swish)
    x = add_and_norm(x, attn, ln1)        # sub-layer 1: tokens exchange information
    x = add_and_norm(x, ff, ln2)          # sub-layer 2: each token alone
    return x
```

A `lambda` is a small function without a name. `ln1` is "our layer norm with the first set of $$\gamma$$ and $$\beta$$", and so on. The last three lines are Figure 1's grey box: attention with Add & Norm, then feed-forward with Add & Norm.

```text
== 6. Add & Norm, and encoder layer 1 from our pieces
  x (1, 12, 512): norm of token 1 ("▁cat") 18.9; attention adds a change of norm 3.7
  x + Sublayer(x) (1, 12, 512); after the layer norm, norm 22.6 = sqrt(512) before gamma and beta
  our encoder layer (1, 12, 512); max |ours - Marian layer 1| = 1.91e-06
```

The first line puts numbers on the residual idea. The vector of "cat" has a length of 18.9, and attention adds a change of length 3.7. So the layer edits the vector, it does not replace it.

After the normalizing step, the length is 22.6, which is $$\sqrt{512}$$. A vector of 512 numbers with mean 0 and standard deviation 1 always has this length. The learned scale and shift then change it a little. Our full layer equals the Marian layer to $$2 \times 10^{-6}$$.

### The whole encoder

The encoder is our layer six times, each time with the weights of the next Marian layer. The input is [our embedding](tr-feed-forward-and-embeddings.md#the-embedding-and-the-output-layer-in-code) plus [our position table](tr-word-order-from-sines.md#the-position-encoding-in-code):

```python
with torch.no_grad():
    z = embed(ids, E) + PE_marian.float()            # (1, 12, 512)
    for i, L in enumerate(enc.layers, 1):
        z = encoder_layer(z, L)                       # six layers, each with its own weights
        log(f'  ours, after layer {i}: {tuple(z.shape)}; max |ours - library| = {diff(z, eo.hidden_states[i]):.2e}')
log(f'  encoder output z {tuple(z.shape)}; max |ours - library encoder| = {diff(z, eo.last_hidden_state):.2e}')
```

```text
== 7. the whole encoder: our layer six times, with the weights of each Marian layer
  ours, after layer 1: (1, 12, 512); max |ours - library| = 1.91e-06
  ours, after layer 2: (1, 12, 512); max |ours - library| = 2.03e-06
  ours, after layer 3: (1, 12, 512); max |ours - library| = 1.91e-06
  ours, after layer 4: (1, 12, 512); max |ours - library| = 2.15e-06
  ours, after layer 5: (1, 12, 512); max |ours - library| = 2.38e-06
  ours, after layer 6: (1, 12, 512); max |ours - library| = 1.43e-06
  encoder output z (1, 12, 512); max |ours - library encoder| = 1.43e-06
```

The difference stays near $$2 \times 10^{-6}$$ after every layer: it does not grow. So our six functions, about 50 lines in all, are the encoder of a released translation model. The only things that we took from the library are the trained numbers. [A later page](tr-layers-and-the-whole-model.md#the-whole-model) puts the whole model, encoder and decoder, into one file of this kind.

## What goes wrong when one detail is missing

A from-scratch model can run, give tensors of the right shape, and still be wrong. To show how much each detail matters, we break one detail at a time and run the whole encoder again:

```python
def encode(ids, scale=math.sqrt(d_model), pe=PE_marian.float(), use_pe=True):
    z = E[ids] * scale + (pe if use_pe else 0)
    for L in enc.layers:
        z = encoder_layer(z, L)
    return z
```

```text
== 9. the usual mistakes, measured on the encoder output z
  forget the sqrt(d_model) scale                 max difference   8.72, mean cosine with the right z 0.113
  positions in the paper order, not sines first  max difference   4.12, mean cosine with the right z 0.776
  no position encoding at all                    max difference   1.99, mean cosine with the right z 0.641
  the decoder reads our correct z and writes:  Die Katze saß auf der Matte, weil sie müde war.
  the decoder reads the unscaled z and writes: s s ow en s  in s ow s s , s  in s
```

The cosine compares each wrong vector with the right one: 1 would mean "same direction". Without the $$\sqrt{d_{\text{model}}}$$ scale, the mean cosine falls to 0.113: the vectors point in almost unrelated directions. The word vectors are a whisper next to the positions, as [the section on the scale](tr-feed-forward-and-embeddings.md) predicted, so the encoder mostly sees positions.

The last two lines give the same decoder both versions of $$z$$. From our correct $$z$$, it writes the correct German sentence. From the unscaled $$z$$, it writes nonsense. One missing multiplication breaks the translation completely.

The other two rows are smaller, but they are still bugs. The wrong order of sines and cosines gives a mean cosine of 0.776. Without positions, it is 0.641, and the model sees a bag of words. None of these bugs gives an error message. The safe test is the one that we use on all these pages: compare your numbers with a trusted model.

{{FIG:sk2_bugs|In short: how close each broken encoder stays to the right one. A cosine of 1 means the same direction, and 0 means a right angle.}}

## What our model cannot show

MarianMT has the paper's shapes and the paper's order of operations, and it shares one table across its three jobs. But it is not the paper's model. It was trained on other data, with a larger vocabulary, and it uses swish where the paper uses ReLU. Its weights tell us how the design works; they do not tell us what the paper's own weights looked like. We report no translation scores of our own.

<figure><img src="/img/papers/transformer/part2-run.png" alt="Terminal output of tx_part2.py: the configuration and weight counts, the translation of one sentence, the shapes through the encoder, layer 1 rebuilt by hand, the feed-forward and shared-table checks, and the position encoding table" loading="lazy" /><figcaption>The first part of the output of tx_part2.py, as it ran for this article.</figcaption></figure>

> [!TIP] Try it yourself
> You build the same encoder, and your output differs from the library by 0.0037 after the first layer norm. Is it rounding?
>
> <details><summary>Show the answer</summary>
>
> No. Rounding in 32-bit numbers is near 0.000001 here. A gap of that size is a bug. One suspect is the variance with $$d - 1$$ in place of $$d$$. In our test on the input of the layer, it gave a gap of this size.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Our pieces are the real encoder.** After six layers, our output and the library's differ by less than 0.000003.
> - **A layer edits its vectors.** Attention changed the vector of "cat" by 3.7, and the vector has a length of 18.9.
> - **Small details are not optional.** Without the scale of 22.63 on the word vectors, the decoder wrote nonsense.
> - **None of these bugs gives an error message.** Compare your numbers with a model that you trust.

## Check yourself

<details><summary>Why does the whole encoder need so little code?</summary>

The six layers have one design. The same function runs six times, each time with other weights.

</details>

<details><summary>Without positions, the mean cosine with the right output was 0.641. What does the encoder see then?</summary>

A bag of words. It knows which words are there, but not in which order.

</details>

<details><summary>Why can this test not tell us how well the paper's own model translates?</summary>

The weights come from another model, with other training data. We check the design, not the score.

</details>

**Next:** the one block that we have only used so far: [attention itself](part-3-attention.md).

## The paper and the code

`python tx_part2_scratch.py` runs every block of these pages against the library, then the full encoder and the broken versions. It needs `torch`, `transformers` and `sentencepiece`, and a CPU is enough.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

---
title: "Add and Norm: How a Deep Stack Stays Healthy"
description: "Each block of the Transformer adds a change to its input and then resets the scale. Both steps by hand, in code, and checked against a released model."
part: 2.2
covers: "§3.1 (residual connection, layer normalization)"
date: 2026-10-18
tags: [transformer, attention, architecture, positional-encoding, nlp]
---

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

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="The vector x goes into the block and also around it. The block gives a change. The two are added, then the layer norm resets the scale."><path class="sk-f1" d="M26 150L86 150Q98 150 98 162L98 214Q98 226 86 226L26 226Q14 226 14 214L14 162Q14 150 26 150Z"/><path class="sk-l1" d="M23.8 148.6 C39.9 150.6, 50.1 150.3, 84.3 148.6 M25.4 149.8 C46 150.4, 68.6 150.5, 85.9 149.2 M86 150 C93.1 148.6, 97.7 153.7, 98.5 163.7 M86.7 150.6 C96.4 149.5, 98.5 153.7, 98.7 164.2 M98 163.9 C98.7 179.9, 99.3 194.3, 97.6 216 M97.3 162.1 C96.9 176.4, 98.1 189.2, 98.4 214.9 M98 214 C96.6 221.7, 93.1 225.9, 84.7 228.2 M99.3 214.6 C96.9 220.7, 91.5 227, 83.7 223.7 M86.2 225.5 C65.1 227.2, 40.6 225.5, 28.2 227.3 M85 227 C71.9 225.7, 56.6 226.1, 27 225.8 M26 226 C19.6 227.8, 16 221.5, 12.3 212.6 M27.5 224.3 C18.5 228.1, 13 223.1, 16.3 215.2 M13.6 215.7 C16.1 195, 15.7 181.4, 14.4 163.3 M13.5 212.9 C13.2 194, 13.7 175.8, 14.3 162.6 M14 162 C14.7 155.7, 18.5 148.4, 27.3 148 M14.8 163.6 C15.5 153.3, 18.8 150.8, 27.6 151.7 M26 150 C26 150, 26 150, 26 150 M26 150 C26 150, 26 150, 26 150"/><text class="sk-t sk-b" x="56" y="182" font-size="20" text-anchor="middle">x</text><text class="sk-t sk-cq" x="56" y="207.6" font-size="19.5" text-anchor="middle">2, 0</text><path class="sk-l1" d="M102.9 189.9 C112.6 186.8, 126.1 187.7, 157.6 189.3 M101.8 187 C123.3 187.1, 143.2 188.7, 158.4 186.9"/><path class="sk-l1" d="M157.9 188.3 C156.2 188.7, 153.2 190.8, 147.2 194.5 M158.1 188.1 C153.6 190.4, 149.6 193.3, 147.2 195"/><path class="sk-l1" d="M157.4 187.9 C155.3 187.2, 153.7 185.5, 146.1 182 M158.2 187.9 C155.4 186.2, 153.2 184.9, 146.5 181.5"/><path class="sk-f2" d="M176 142L294 142Q306 142 306 154L306 222Q306 234 294 234L176 234Q164 234 164 222L164 154Q164 142 176 142Z"/><path class="sk-l2" d="M177.6 140.5 C200.1 142.5, 225.2 142.7, 293.2 142.3 M177 143 C204.6 141.9, 232.5 141.6, 293.6 142.3 M294 142 C303.1 143, 306.8 146.1, 308 156 M295.7 141.7 C300 143.3, 304.6 144.7, 308.5 153.1 M307.2 153.8 C306 170.5, 305 186.5, 307.9 223.9 M307 154.8 C306.7 173.1, 306.5 192.3, 305.3 221.2 M306 222 C303.9 232, 303.7 233.8, 293.2 234.9 M306.7 223 C304.3 230.1, 303.1 236.4, 295.4 234 M292.4 232.6 C261.2 237.2, 234.1 236.4, 178.2 232.8 M294.9 235 C248.2 235, 203.9 234.1, 175.3 234.3 M176 234 C167.4 232.5, 165.9 231.7, 162 222.9 M177.7 232.6 C170.2 232.9, 161.7 230.3, 161.8 223.8 M163.9 224 C163.1 196, 163.1 171, 166 152.9 M164.2 221.2 C163.8 208.4, 163.9 193.2, 164.8 153.7 M164 154 C162 145.5, 168.2 143.2, 175.5 143.2 M162.1 152.8 C164.9 145.6, 167.1 143.3, 176.3 139.7 M176 142 C176 142, 176 142, 176 142 M176 142 C176 142, 176 142, 176 142"/><text class="sk-t sk-b" x="235" y="169.2" font-size="20" text-anchor="middle">the block</text><text class="sk-t sk-cq" x="235" y="194.8" font-size="19.5" text-anchor="middle">writes a</text><text class="sk-t sk-cq" x="235" y="220.4" font-size="19.5" text-anchor="middle">change</text><path class="sk-l2" d="M310.3 189.7 C317.6 188.3, 328.4 189.7, 358.5 186.6 M309.1 188.2 C322.6 188.7, 334.6 187.8, 358 188"/><path class="sk-l2" d="M357.7 188.2 C355.7 189, 353.8 191.3, 347.5 195.1 M357.8 187.8 C354.7 190.1, 351.4 191.4, 347 194.6"/><path class="sk-l2" d="M357.2 187.8 C356.4 186, 352.9 186, 346.4 181.1 M358 188.3 C354.3 186.1, 351.4 184.1, 347.2 181.1"/><circle class="sk-f3" cx="386" cy="188" r="24"/><path class="sk-l3" d="M376.4 165.6 C380.6 163.4, 387.4 164.9, 392.2 166.5 C396.9 168.1, 402.1 171.4, 405 175.4 C407.8 179.5, 409.6 185.6, 409.1 190.6 C408.6 195.6, 405.3 202.1, 401.8 205.4 C398.3 208.7, 392.8 210.4, 387.9 210.6 C383 210.7, 376.5 209.1, 372.4 206.2 C368.3 203.4, 364.5 198.2, 363.2 193.4 C361.9 188.5, 361.9 181.7, 364.5 177.2 C367.2 172.7, 376 168.7, 379 166.5 C382.1 164.4, 382.8 164.3, 382.9 164.5 M392.5 163.8 C397.3 164.8, 402.4 170.1, 405 174.1 C407.6 178.1, 408.2 182.8, 408 188 C407.9 193.1, 407.3 201.1, 404.1 204.8 C400.9 208.5, 394 209.6, 388.7 210.1 C383.5 210.5, 376.3 210, 372.4 207.4 C368.6 204.8, 366.7 199.3, 365.6 194.5 C364.5 189.6, 364 183, 365.9 178.2 C367.7 173.5, 372.4 168.2, 376.8 166 C381.2 163.8, 389.4 165.1, 392.1 164.9 C394.8 164.6, 392.9 164.3, 392.8 164.7"/><text class="sk-t sk-b" x="386" y="196.84" font-size="26" text-anchor="middle">+</text><path class="sk-l3" d="M413.7 189.6 C423.4 188.5, 431.9 186, 457.4 188.3 M414.7 187.2 C428.4 188.1, 443.1 189, 455.7 186.9"/><path class="sk-l3" d="M455.4 188.2 C453.2 189.2, 450.9 190.1, 444.3 194.2 M456.4 188.2 C451.8 190.3, 447.7 192.9, 444.9 195"/><path class="sk-l3" d="M456.6 187.7 C453.9 186.3, 451.5 184.9, 444.7 181.7 M455.7 187.9 C452 185.3, 447.6 182.7, 445.1 181.5"/><path class="sk-f4" d="M474 142L574 142Q586 142 586 154L586 222Q586 234 574 234L474 234Q462 234 462 222L462 154Q462 142 474 142Z"/><path class="sk-l4" d="M474.3 140.1 C496.1 140.1, 515.5 141.2, 575 141.4 M473.6 140.9 C495 141.1, 514.7 142.4, 575.1 142.3 M574 142 C582.7 143.3, 584.6 147, 586.7 152.3 M573.3 139.8 C581.3 142, 586 148, 587 152 M585.2 154.1 C587.9 171.5, 588.3 190.1, 588.1 223.8 M586.2 154 C584.9 173.8, 586.2 195.3, 585.4 222.2 M586 222 C586.7 227.8, 580.1 233.7, 574.2 232.4 M585.6 223.7 C588.1 227.9, 580.3 233.9, 572.7 233.5 M573.2 235.2 C549.5 232.9, 522.7 233.9, 476.1 232.4 M574.4 234.8 C549.1 235.7, 522.4 234.3, 474.5 233.1 M474 234 C465.3 234.6, 463.7 231.8, 463.7 223.2 M476.2 233.1 C466.6 231.7, 462.1 228.7, 461 220.1 M462.7 220.3 C464 201.9, 464.8 187, 462.6 152.5 M461.3 221.9 C461.8 201.5, 461.2 183.6, 461.6 154 M462 154 C463.3 145.6, 465.6 140.1, 474.4 140.9 M463.6 155.9 C461.8 146.3, 466.7 144.3, 471.7 141.7 M474 142 C474 142, 474 142, 474 142 M474 142 C474 142, 474 142, 474 142"/><text class="sk-t sk-b" x="524" y="169.2" font-size="20" text-anchor="middle">layer</text><text class="sk-t sk-b" x="524" y="194.8" font-size="20" text-anchor="middle">norm</text><text class="sk-t sk-cq" x="524" y="220.4" font-size="19.5" text-anchor="middle">same scale</text><path class="sk-l1 sk-thick" d="M55.1 143.6 C83.4 128.7, 169.8 52.6, 224.7 54.9 C279.6 57.2, 358.1 140.4, 384.6 157.4 M56.4 142.6 C84.6 127.8, 169.6 53.4, 224.3 56 C278.9 58.6, 357.7 141.2, 384.3 158.2"/><path class="sk-l1" d="M383.2 158.1 C382 157.5, 379.1 156.5, 371.2 154.5 M384.1 157.8 C380.6 156.7, 377.7 155.8, 371.4 154.3"/><path class="sk-l1" d="M384.3 157.7 C383 155.3, 383.5 152.9, 381.5 144.7 M384.3 158.3 C383.5 154.9, 382.9 151.3, 381.4 145.1"/><text class="sk-t sk-c1 sk-b" x="228" y="40" font-size="20" text-anchor="middle">the direct path keeps the old vector</text><text class="sk-t" x="300" y="276" font-size="20" text-anchor="middle">(2, 0) + (0.5, −1) = (2.5, −1)</text></svg><figcaption>In short: the block writes only a change. The old vector takes the direct path around it, the two are added, and the layer norm resets the scale.</figcaption></figure>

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


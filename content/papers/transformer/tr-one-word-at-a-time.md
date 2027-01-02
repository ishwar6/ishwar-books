---
title: "Why Reading One Word at a Time Is Slow"
description: "A recurrent network must finish word 4 before it can start word 5. Attention has no such order. The equation by hand, both layers in code, and a timing on a laptop."
part: 1.2
covers: "§1"
date: 2026-10-18
tags: [transformer, attention, machine-translation, recurrent-networks, nlp]
---

Play the whispering game with a hundred people. Each person hears the message from a neighbour and passes it on. It takes a hundred turns, and the last person hears something quite different from the first. More people only make it worse.

The networks that read text before 2017 worked like this game. The introduction of the paper, §1, says why that is a dead end, and what to do instead. This page follows its argument with one small calculation, two short functions and a clock. It uses one idea that [other pages explain in full](part-3-attention.md): **attention**, a step in which each word takes a weighted average of all the words.

## The problem with recurrence {§1}

> [!PAPER] · §1
> [![The first paragraph of the Introduction, with recurrent neural networks, long short-term memory, gated recurrent and language modeling and machine translation highlighted](/img/papers/transformer/p1-intro-1.png)](/img/papers/transformer/p1-intro-1.png)
>
> **What it says:** "Recurrent neural networks, long short-term memory [13] and gated recurrent [7] neural networks in particular, have been firmly established as state of the art approaches in sequence modeling and transduction problems such as language modeling and machine translation."
>
> **What it means:**
>
> The introduction starts with the opponent. In 2017, the recurrent network was the standard tool for text. The **LSTM** (1997) and the **GRU** (2014) are improved recurrent networks that remember information over more words. Google described a large LSTM model for its own translation service in 2016.
>
> "Firmly established" tells you how big the claim of the title is. The paper does not attack a weak method. It attacks the standard method of the time. To replace it, the new model must be better on the same tasks, and the paper must show it with numbers.

> [!DEFINITION] Recurrent neural network (RNN)
> A network that reads a sequence one element at a time. It keeps a vector called the **hidden state**, its memory of everything that it has read. At each step, it combines the old hidden state with the new word and makes the next hidden state. The **LSTM** and the **GRU** are recurrent networks with gates: small learned switches that decide what to keep and what to forget.

> [!PAPER] · §1
> [![The second paragraph of the Introduction, with the hidden states h_t as a function of h_(t-1) and the input for position t, the sequential nature that precludes parallelization within training examples, and the fundamental constraint of sequential computation highlighted](/img/papers/transformer/p1-intro-2.png)](/img/papers/transformer/p1-intro-2.png)
>
> **What it says:** recurrent models "generate a sequence of hidden states $$h_t$$, as a function of the previous hidden state $$h_{t-1}$$ and the input for position $$t$$". "This inherently sequential nature precludes parallelization within training examples." Tricks have made recurrent models faster, but "the fundamental constraint of sequential computation, however, remains."
>
> **What it means:**
>
> This paragraph is the heart of the paper's argument. Think of a line of people who pass a message by whispering. Person 5 cannot start before person 4 finishes. A hundred people in the line need a hundred turns, and more people do not shorten the line.
>
> A recurrent network is that line. To compute the state of word 5, it needs the state of word 4. So a sentence of 50 words needs 50 steps, one after the other, even on a GPU with thousands of cores. "Within training examples" is the exact point. The GPU can still work on many sentences at the same time, but not on the words of one sentence.
>
> Why not just process more sentences at the same time? The paper answers: "memory constraints limit batching across examples". Each sentence in a batch needs memory for all its hidden states. Long sentences fill the memory of the GPU quickly. So the number of sentences in a batch is limited, and the GPU waits.

> [!DEFINITION] Batch
> A group of training examples that the network processes together, in one pass. A GPU is fast with large batches, because it can work on all the examples at the same time. The size of a batch is limited by the memory of the GPU.

The paper writes the recurrence in words. In symbols, it is this:

$$
h_t = f(h_{t-1},\, x_t)
$$

Read it from left to right. $$h_t$$ is the hidden state after word $$t$$, a vector. $$h_{t-1}$$ is the hidden state after the word before. $$x_t$$ is the vector of word $$t$$. $$f$$ is a function with learned weights, the same function at every step. The arrow of time is inside the formula: you cannot compute $$h_t$$ before you have $$h_{t-1}$$.

The most basic recurrent network uses this $$f$$:

$$
h_t = \tanh\left(W h_{t-1} + U x_t\right)
$$

Here $$W$$ and $$U$$ are learned matrices: $$W$$ works on the old state and $$U$$ on the word. And $$\tanh$$ squeezes each number into the range from -1 to 1. To see the problem with long sentences, shrink everything to one number (our output writes the letters small). Let $$W = 0.5$$, $$U = 1$$ and $$h_0 = 0$$. The first word has the value 1, and every later word has the value 0. Our script follows the trace of the first word:

```text
== 2. The recurrence h_t = tanh(w * h_(t-1) + u * x_t), with w = 0.5, u = 1.0, h_0 = 0
  t=1: x=1  h = tanh(0.5 x 0.0000 + 1.0 x 1) = tanh(1.0000) = 0.7616
  t=2: x=0  h = tanh(0.5 x 0.7616 + 1.0 x 0) = tanh(0.3808) = 0.3634
  t=3: x=0  h = tanh(0.5 x 0.3634 + 1.0 x 0) = tanh(0.1817) = 0.1797
  t=4: x=0  h = tanh(0.5 x 0.1797 + 1.0 x 0) = tanh(0.0899) = 0.0896
  t=5: x=0  h = tanh(0.5 x 0.0896 + 1.0 x 0) = tanh(0.0448) = 0.0448
  t=6: x=0  h = tanh(0.5 x 0.0448 + 1.0 x 0) = tanh(0.0224) = 0.0224
  the trace of word 1 shrinks by about half at each step: it must pass through every later state
```

Check the first line by hand: $$0.5 \times 0 + 1 \times 1 = 1$$, and $$\tanh(1) = 0.7616$$. At each later step, the old value is multiplied by 0.5, and $$\tanh$$ makes it a little smaller still. So the trace of word 1 shrinks by about half. After five more words, only 0.0224 is left.

Other weights can keep a signal longer. Real networks learn their weights, many have gates, and the LSTM was designed to slow this fading. But two facts stay: word 1 reaches word 6 only through all the states between them, and the six steps must run in order.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_turns"></div><figcaption>Time runs into the picture. The recurrent network builds its six states in six turns, and the trace of word 1 shrinks from 0.7616 to 0.0224. Self-attention makes all six new vectors in one turn. Switch between the two and compare the depth.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 720 452" role="img" aria-label="Two diagrams. Top: a recurrent network reads six words one at a time, and each state h1 to h6 waits for the one before it. Bottom: self-attention computes six new word vectors at once, each one reading all six words."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">A recurrent network: one state after the other</text><rect class="box" x="60.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="139.5" text-anchor="middle">The</text><rect class="box-1" x="60.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="81.5" text-anchor="middle">h1</text><line class="edge" x1="97.0" y1="120.0" x2="97.0" y2="94.0" marker-end="url(#ah)"/><rect class="box" x="160.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="139.5" text-anchor="middle">cat</text><rect class="box-1" x="160.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="81.5" text-anchor="middle">h2</text><line class="edge" x1="197.0" y1="120.0" x2="197.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="134.0" y1="77.0" x2="158.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="260.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="139.5" text-anchor="middle">sat</text><rect class="box-1" x="260.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="81.5" text-anchor="middle">h3</text><line class="edge" x1="297.0" y1="120.0" x2="297.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="234.0" y1="77.0" x2="258.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="360.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="139.5" text-anchor="middle">on</text><rect class="box-1" x="360.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="81.5" text-anchor="middle">h4</text><line class="edge" x1="397.0" y1="120.0" x2="397.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="334.0" y1="77.0" x2="358.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="460.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="139.5" text-anchor="middle">the</text><rect class="box-1" x="460.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="81.5" text-anchor="middle">h5</text><line class="edge" x1="497.0" y1="120.0" x2="497.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="434.0" y1="77.0" x2="458.0" y2="77.0" marker-end="url(#ah-on)"/><rect class="box" x="560.0" y="120.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="139.5" text-anchor="middle">mat</text><rect class="box-on" x="560.0" y="62.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="81.5" text-anchor="middle">h6</text><line class="edge" x1="597.0" y1="120.0" x2="597.0" y2="94.0" marker-end="url(#ah)"/><line class="path" x1="534.0" y1="77.0" x2="558.0" y2="77.0" marker-end="url(#ah-on)"/><text class="t-note" x="20.0" y="178.0" text-anchor="start">Step t must wait for step t - 1. The word "The" reaches h6 through 5 later states.</text><text class="t-title" x="20.0" y="230.0" text-anchor="start">Self-attention: every word looks at every word in one step</text><rect class="box" x="60.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="399.5" text-anchor="middle">The</text><rect class="box-1" x="60.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="97.0" y="283.5" text-anchor="middle">The'</text><rect class="box" x="160.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="399.5" text-anchor="middle">cat</text><rect class="box-1" x="160.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="283.5" text-anchor="middle">cat'</text><rect class="box" x="260.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="399.5" text-anchor="middle">sat</text><rect class="box-1" x="260.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="297.0" y="283.5" text-anchor="middle">sat'</text><rect class="box" x="360.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="399.5" text-anchor="middle">on</text><rect class="box-1" x="360.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="397.0" y="283.5" text-anchor="middle">on'</text><rect class="box" x="460.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="399.5" text-anchor="middle">the</text><rect class="box-1" x="460.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="497.0" y="283.5" text-anchor="middle">the'</text><rect class="box" x="560.0" y="380.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="399.5" text-anchor="middle">mat</text><rect class="box-on" x="560.0" y="264.0" width="74.0" height="30.0" rx="6"/><text class="t-tick" x="597.0" y="283.5" text-anchor="middle">mat'</text><line class="path" x1="97.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="197.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="297.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="397.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="497.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="path" x1="597.0" y1="380.0" x2="597.0" y2="296.0" marker-end="url(#ah-on)"/><line class="edge" x1="97.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="97.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="197.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="297.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="397.0" y2="296.0"/><line class="edge" x1="97.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="197.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="297.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="397.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="497.0" y1="380.0" x2="497.0" y2="296.0"/><line class="edge" x1="597.0" y1="380.0" x2="497.0" y2="296.0"/><text class="t-note" x="20.0" y="438.0" text-anchor="start">All six outputs are computed together. "The" reaches the new "mat" in one step.</text></svg><figcaption>Top: a recurrent network computes the states h1 to h6 one after the other, so the first word reaches h6 only through five later states. Bottom: self-attention computes six new vectors together, and each one reads all six words directly. The highlighted lines show the six links of the last word.</figcaption></figure>

### The loop and the matrix product, in code

The figure is the whole argument of §1, and it fits in two short functions. Take care with the letters: in this code, `W` works on the word and `U` on the old state. That is the order of PyTorch, and the opposite of the equation with $$W h_{t-1}$$. The code also adds a learned offset `b`.

The first is a recurrent layer, our **Method 1**. Read the `for` line: step `t` uses `h`, and `h` is the result of step `t - 1`. There is no way to start step 5 before step 4 is done.

```python
def rnn_layer(X, W, U, b):
    """Method 1: a recurrent layer. X is (batch, n, d). Step t cannot start before step t - 1 ends."""
    B, n, d = X.shape
    h = torch.zeros(B, d)                               # h_0
    states = []
    for t in range(n):                                  # n steps, one after the other
        h = torch.tanh(X[:, t] @ W.T + h @ U.T + b)     # (B, d): needs the h of the step before
        states.append(h)
    return torch.stack(states, 1)                       # (B, n, d)
```

The second is self-attention in its most basic form, with no learned weights: each word is its own query, key and value. [Part 3](part-3-attention.md) adds the learned matrices and the heads. Here we only need the shape of the computation. There is no loop over words. One matrix product compares every word with every word, a softmax turns each row into weights, and a second product mixes the words.

```python
def attention_layer(X):
    """Method 1: self-attention with no learned weights, Q = K = V = X. All n rows in one go."""
    d = X.shape[-1]
    scores = X @ X.transpose(1, 2) / math.sqrt(d)      # (B, n, n): every word against every word
    weights = torch.softmax(scores, dim=-1)             # each row adds up to 1
    return weights @ X                                  # (B, n, d): a weighted mix for every word at once
```

Follow the shapes for a batch of 32 sentences of 12 words, each word a vector of 512 numbers. `X` has the shape (32, 12, 512). `X.transpose(1, 2)` swaps the last two axes, so it has the shape (32, 512, 12). Their product has the shape (32, 12, 12): for each sentence, a table of 12 × 12 scores. The division by $$\sqrt{d}$$ keeps the scores in a useful range, and [this page](tr-why-divide-by-the-square-root.md) explains why.

Our **Method 2** is the library: `nn.RNN` for the loop, with the same weights, and `F.scaled_dot_product_attention`, the attention function that PyTorch ships. We also run two small tests. First, we compute row 7 of the attention output alone. Second, we change only word 3 and measure how much each output moves.

```python
# Each attention row needs only X, not the other outputs: compute row 7 alone.
with torch.no_grad():
    row7 = torch.softmax(X[:, 7:8] @ X.transpose(1, 2) / math.sqrt(d), -1) @ X     # (B, 1, d)
log(f'  attention row 7 computed alone, from X only: max |row 7 alone - row 7 of the full product| = {diff(row7[:, 0], A_ours[:, 7]):.1e}')

# Change word 3 only, and see which outputs move. Small word vectors keep the attention weights spread out.
with torch.no_grad():
    Xs = 0.05 * torch.randn(B, n, d)                    # (B, 12, 512)
    Xs2 = Xs.clone(); Xs2[:, 3] += 0.05                 # the same sentence, word 3 changed
    move_rnn = (rnn_layer(Xs2, W, U, b) - rnn_layer(Xs, W, U, b)).abs().amax(dim=(0, 2))   # (12,): one number per output
    move_att = (attention_layer(Xs2) - attention_layer(Xs)).abs().amax(dim=(0, 2))
```

```text
== 1. Sequential against parallel (width d = 512, batch 32)
  X (32, 12, 512)
  RNN loop: 12 steps in order -> (32, 12, 512); max |ours - nn.RNN| = 8.3e-07
  attention: 1 product X X^T (32, 12, 12), softmax, 1 product with X -> (32, 12, 512); max |ours - F.scaled_dot_product_attention| = 1.2e-07
  attention row 7 computed alone, from X only: max |row 7 alone - row 7 of the full product| = 0.0e+00
  change word 3 only; largest change of each output 0..11:
    RNN       0.000 0.000 0.000 0.089 0.053 0.031 0.016 0.013 0.005 0.003 0.002 0.001
    attention 0.004 0.004 0.004 0.006 0.004 0.004 0.004 0.004 0.004 0.004 0.004 0.004
```

Both of our functions agree with the library to less than one millionth. Now read the last four lines, because they are the point of §1.

Row 7 of attention, computed alone, is exactly row 7 of the full product. It needs only the inputs `X`, not any other output. So the 12 rows can go to 12 groups of GPU cores at the same time. The RNN has no such row: $$h_7$$ needs $$h_6$$, which needs $$h_5$$, and so on.

The change test shows the two kinds of path. In the RNN, outputs 0 to 2 do not move at all, because they were computed before word 3. Output 3 moves by 0.089, and then the change fades along the chain: 0.053, 0.031, and only 0.001 at output 11. That is the fading trace of the [Background](background-the-road-to-the-transformer.md) page, in a real layer of 512 numbers.

In attention, every output moves, even outputs 0, 1 and 2, which come before word 3. In this example, the change at output 11 is as large as at output 0, because each output reads word 3 directly, in one step. Here the weights are almost equal. In a trained model they differ, and so do the changes. Output 3 moves a little more, because word 3 is also its own query.

A learner often reads "parallel" as "no dependencies at all". That is wrong. Each attention output depends on every input word, as the second row shows. What attention removes is the dependence of one *output* on another *output*. All the inputs are known at the start, so all the outputs can start at once.

How long does each take on a laptop CPU? The script times all four versions, with 16, 64 and 256 words:

```python
def fastest(f, k=10):
    f()
    best = 1e9
    for _ in range(k):
        t0 = time.perf_counter(); f(); best = min(best, time.perf_counter() - t0)
    return best * 1000
```

```text
   time on the CPU (4 threads), forward pass only, fastest of 10 runs, random weights
     n  steps in order  our loop ms  nn.RNN ms  our attention ms  SDPA ms
    16         16 vs 1          2.1        1.8               0.3      0.1
    64         64 vs 1          9.0        7.4               0.7      0.5
   256        256 vs 1         51.9       38.2               7.9      4.3
```

We take the fastest of 10 runs, because a slow run usually means that the computer did something else at that moment. The library's `nn.RNN` is faster than our loop, because its loop is written in C++. But it still takes 256 steps in order for 256 words. Our attention and the library's SDPA (scaled dot-product attention) take one step of matrix products at every length.

Keep the warnings in mind. These are untrained layers with no learned query, key and value matrices, on a CPU with 4 threads. The times change from run to run. And attention's work grows with $$n^2$$: at 256 words, the score table has 256 × 256 entries for each sentence. So we also timed it on a GPU and at 1,024 words.

### Real layers on a laptop GPU

How much does the order cost with real layers on a GPU? We timed one GRU layer and one self-attention layer, both with vectors of 512 numbers, on batches of 32 random sentences. The **GRU** is a recurrent layer with gates, a lighter cousin of the LSTM. The attention layer is PyTorch's `nn.MultiheadAttention`, with learned matrices and 8 heads. The script `tx_part1.py` also writes the GRU as the loop that it is:

```python
def gru_loop(x):
    """The GRU of §1, written as the loop that it is: step t needs h_(t-1)."""
    cell = torch.nn.GRUCell(d, d)
    cell.weight_ih, cell.weight_hh, cell.bias_ih, cell.bias_hh = gru.weight_ih_l0, gru.weight_hh_l0, gru.bias_ih_l0, gru.bias_hh_l0
    h = torch.zeros(x.shape[0], d)
    for t in range(x.shape[1]):
        h = cell(x[:, t], h)
    return h
```

The cell gets the weights of the full GRU layer, and the `for` loop takes one word per step. The output:

```text
== 3. One GRU layer (a loop over the words) against one self-attention layer (all words at once)
   width 512, batch 32, device mps (Apple M5 Pro laptop GPU), forward pass only, fastest of 20 runs
 words n  GRU steps   GRU ms  attention steps  attention ms  GRU / attention
      16         16      2.3                1           0.7             3.3x
      64         64      6.8                1           2.0             3.4x
     256        256     18.4                1           4.8             3.8x
    1024       1024     75.5                1          39.1             1.9x
check: the library GRU equals our step-by-step loop, max difference 3.3e-07
```

The GRU needs $$n$$ steps in order; the attention layer needs one. On our laptop GPU, the attention layer was 1.9 to 3.8 times faster at every length.

The last line checks that the library GRU is the loop that we wrote by hand. The two results differ by less than one part in a million.

This table needs two warnings. First, attention is not free. Each word compares itself with every other word, so the work grows with $$n^2$$, and the gap gets smaller at 1,024 words. [Part 4](part-4-why-self-attention.md) counts this cost exactly.

Second, these are single layers with random weights, timed on a laptop while other jobs ran. The ratio jumps from run to run. At 1,024 words, the GPU was still 1.9 times faster with attention, but the lead shrinks. The table shows the shape of the problem, not the paper's training speed-up.

## What attention changes {§1}

> [!PAPER] · §1
> [![The third paragraph of the Introduction, with without regard to their distance and used in conjunction with a recurrent network highlighted](/img/papers/transformer/p1-intro-3.png)](/img/papers/transformer/p1-intro-3.png)
>
> **What it says:** attention mechanisms allow "modeling of dependencies without regard to their distance in the input or output sequences". But "in all but a few cases", they "are used in conjunction with a recurrent network".
>
> **What it means:**
>
> Here is the good news that sits next to the bad news. In a recurrent network, word 1 reaches word 30 only through 29 states, and the signal fades on the way. Attention has no such road. When the decoder writes a word, it can look straight at any input word, the first one or the last one, at the same cost.
>
> A **dependency** is a link between two words that the model must get right. In "The dog sat on the mat because it was tired", "it" depends on "dog". A German translation needs that link, because the dog decides the gender of "er". Some dependencies span many words, for example a verb at the end of a long German sentence.
>
> The last sentence names the strange situation of 2017. The strong part, attention, was used as an addition to the weak part, the recurrent network. The loop was still there, and so was its speed limit. The paper's next paragraph draws the conclusion.

> [!PAPER] · §1
> [![The last paragraph of the Introduction, with eschewing recurrence, relying entirely on an attention mechanism, global dependencies and twelve hours on eight P100 GPUs highlighted](/img/papers/transformer/p1-intro-4.png)](/img/papers/transformer/p1-intro-4.png)
>
> **What it says:** the Transformer is "a model architecture eschewing recurrence and instead relying entirely on an attention mechanism to draw global dependencies between input and output". It reaches a new state of the art "after being trained for as little as twelve hours on eight P100 GPUs".
>
> **What it means:**
>
> "Eschewing" means "keeping away from". The paper removes the loop completely. Every link between words, inside the input, inside the output and between the two, goes through attention. "Global" means that a word can reach far words directly, not only its neighbours. (When the decoder writes, it may look only at the words so far.)
>
> Twelve hours on eight GPUs is the training time of the smaller base model (from [§5.2 of the paper](part-5-training.md#eight-gpus-twelve-hours)). The P100 was a strong NVIDIA data-centre GPU in 2016. Earlier top systems, such as Google's LSTM translation model of 2016, trained for days on many more GPUs. So the claim is not "slightly faster". It is a model that a single machine can train overnight.

> [!TIP] Try it yourself
> In the one-number network, change the weight of the old state from 0.5 to 0.9. The first state is still $$\tanh(1) = 0.7616$$. Compute the second and the third.
>
> <details><summary>Show the answer</summary>
>
> $$\tanh(0.9 \times 0.7616) = \tanh(0.6854) = 0.5950$$. Then $$\tanh(0.9 \times 0.5950) = \tanh(0.5355) = 0.4896$$. The trace still fades, but more slowly.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The chain is in the equation.** In $$h_t = f(h_{t-1}, x_t)$$, each state waits for the one before, so the words of one sentence cannot be processed together.
> - **The trace of a word fades along the chain.** In our one-number example it fell from 0.7616 in the first state to 0.0224 in the sixth.
> - **Each output of attention needs only the inputs.** So all outputs can start at the same time, and each word is one step away.
> - **On our laptop GPU,** one attention layer was 1.9 to 3.8 times faster than one recurrent layer, for 16 to 1,024 words.

## Check yourself

<details><summary>A GPU has thousands of cores. Why does that not help a recurrent network with one sentence?</summary>

Only one step can run at a time, because each step needs the result of the one before.

</details>

<details><summary>Attention is "parallel". Does that mean that its outputs do not depend on other words?</summary>

No. Each output depends on every input word. It does not depend on any other output.

</details>

<details><summary>Why does the lead of attention shrink at 1,024 words?</summary>

Each word is compared with every word, so the work grows with the square of the length.

</details>

**Next:** training can score all words in one call, but [can the model also write in one call](tr-teacher-forcing-and-writing.md)?

## The paper and the code

`tx_part1.py` works the chain by hand and times the layers on the GPU. `tx_part1_scratch.py` holds the two functions and the change test.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §1 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


---
title: "Waiting Steps and the Path Between Two Words"
description: "Two layers can do the same work and still take very different times, and a signal can get lost on a long way. We measure the chain of waiting steps, the clock and the gradient."
part: 4.2
covers: "§4, Table 1 (columns 2 and 3)"
date: 2026-10-18
tags: [transformer, attention, complexity, rnn, deep-learning]
---

Four runners in a relay need four turns, because each one waits for the baton. Four swimmers start together and need one. And a message that passes through fifty hands arrives in a worse state than one that is handed over directly.

These are the last two questions that the paper asks about a layer. How many steps must wait for an earlier step? And how many steps lie between two words that are far apart? We compare **self-attention**, where every word looks at every word, with a **recurrent** layer, which reads one word after the other. The [first question, the amount of work](part-4-why-self-attention.md), has its own page.

## The second column: steps that must wait {§4}

> [!PAPER] · §4
> [![The lines of Section 4 that say a self-attention layer connects all positions with a constant number of sequentially executed operations, a recurrent layer requires O(n), and self-attention is faster when the sequence](/img/papers/transformer/p4-constant.png)](/img/papers/transformer/p4-constant.png)
>
> **What it says:** "a self-attention layer connects all positions with a constant number of sequentially executed operations, whereas a recurrent layer requires $$O(n)$$ sequential operations." The next sentence, about sentences shorter than $$d$$, has [its own section on the page about work](part-4-why-self-attention.md#are-real-sentences-short-enough).
>
> **What it means:**
>
> Picture a relay race and a swimming race. In a relay, runner 2 cannot start before runner 1 hands over the baton. Four runners take four legs of time. In a swimming race, all swimmers start at the same moment. Eight swimmers take the time of one length.
>
> A recurrent layer is a relay: the memory after word $$t$$ needs the memory after word $$t-1$$. Self-attention is the swimming race. The scores of all $$n \times n$$ pairs are independent, so one large matrix product computes them all at once. That is why "sequential operations" is $$O(n)$$ for one and $$O(1)$$ for the other.

### Counting the waiting steps in code

We can measure this column too. PyTorch records every operation of a computation in a graph, to compute the gradients later. Each operation points to the operations whose results it used. The longest chain in that graph shows how many of these operations wait for each other. The exact number depends on how the layer is written. What matters is how it grows with $$n$$.

> [!DEFINITION] Autograd graph
> The record that PyTorch keeps of a computation: one node for each operation, with links to the operations that made its inputs. PyTorch walks it backwards to compute gradients. Its longest chain shows which steps must wait for each other.

```python
def graph_depth(t):
    """The longest chain of operations from the output back to the inputs, in PyTorch's autograd graph.
    Operations on one chain must run one after another; operations on different chains can run in parallel."""
    memo = {}

    def depth(node):
        if node is None:
            return 0
        if node not in memo:
            parents = [p for p, _ in node.next_functions]
            memo[node] = 1 + max([depth(p) for p in parents] or [0])
        return memo[node]
    return depth(t.grad_fn)

def self_attention_layer(x, Wq, Wk, Wv):
    """A whole self-attention layer (one head): the projections, then the core."""
    return attention_core(x @ Wq, x @ Wk, x @ Wv)                            # (n, d)

def recurrent_layer(x, W, U):
    """A whole recurrent layer: the input part x W for all positions at once, then the chain."""
    return recurrent_chain(x @ W, U)
```

The code uses `attention_core` and `recurrent_chain` from [the page about work](part-4-why-self-attention.md#counting-the-work-in-code). The attention layer here leaves out the output matrix $$W^O$$, which would add one more link. Long chains also need `sys.setrecursionlimit(10000)`.

We give the weights `requires_grad=True`, so that PyTorch records the graph. Then we measure both layers for four lengths:

```python
dd = 64
Aq, Ak, Av, Wr, Ur = (torch.randn(dd, dd, requires_grad=True) for _ in range(5))
for n2 in [4, 16, 64, 256]:
    xs = torch.randn(n2, dd)
    da = graph_depth(self_attention_layer(xs, Aq, Ak, Av))
    dr = graph_depth(recurrent_layer(xs, Wr, Ur))
```

```text
== 2. Sequential operations: longest chain in the autograd graph (d = 64)
     n  self-attention  recurrent
     4               7         20
    16               7         80
    64               7        320
   256               7       1280
```

For self-attention, the longest chain has 7 operations at every length: a few matrix products, the scale and the softmax. A longer sentence makes each product larger, but it does not add a link to the chain. The recurrent chain grows in step with $$n$$: 20 operations for 4 tokens, 1,280 for 256 tokens. This is the second column of Table 1, measured: $$O(1)$$ against $$O(n)$$.

The $$O(1)$$ means "does not grow", so a constant 7 fits it. Where we write 1 waiting step for attention, we count one round over all the words. A GPU can run the many multiplications inside one attention product at the same time. It cannot start step 2 of the recurrent chain before step 1 ends.

### Time on a real computer

Counting multiplications is one thing. Does a real computer agree? Our script times one self-attention step against one recurrent loop, both with $$d = 512$$. The attention step includes the three projections to queries, keys and values. The recurrent loop does its input projection for all words at once, then runs the chain of $$n$$ updates.

[![Terminal output of tx_part4.py with the work counts, sentence lengths, CPU timings, gradient sizes and layer counts](/img/papers/transformer/part4-run.png)](/img/papers/transformer/part4-run.png)

```text
3. Wall time on CPU (4 threads), d = 512, median of 7 runs, milliseconds
     n  self-attn  recurrent loop  steps attn  steps rnn
    16      0.059           0.156           1         16
    64      0.147           0.573           1         64
   256      0.578           2.449           1        256
  1024      4.568           8.970           1       1024
  4096     42.882          37.640           1       4096
```

At 16 tokens, attention takes 0.059 ms and the loop takes 0.156 ms. At 1,024 tokens, attention is still about two times faster. At 4,096 tokens, the $$n^2$$ term wins and attention becomes the slower one, as the arithmetic predicts.

Two limits apply to this test. It ran on a laptop CPU with 4 threads, in PyTorch, with random weights and one batch of one sentence. A GPU runs the large matrix products of attention much faster, and it can speed up each small step of the loop too. But the 4,096 steps must still run one after the other.

So the gap at short lengths can be larger on a GPU. [Another test of ours](tr-one-word-at-a-time.md#real-layers-on-a-laptop-gpu) ran on a laptop GPU, with other layers. There, attention was 1.9 to 3.8 times faster for 16 to 1,024 words.

## The path between two words {§4}

> [!PAPER] · §4
> [![The lines of Section 4 about long-range dependencies, with key challenge in many sequence transduction tasks and paths forward and backward signals have to traverse in the network highlighted](/img/papers/transformer/p4-long-range.png)](/img/papers/transformer/p4-long-range.png)
>
> **What it says:** "Learning long-range dependencies is a key challenge in many sequence transduction tasks." One key factor is "the length of the paths forward and backward signals have to traverse in the network".
>
> **What it means:**
>
> A long-range dependency is a link between two words far apart, like "keys ... are" in "The keys that the man left on the table are lost". The network must carry information along a path from one word to the other. The forward signal is the information itself, on its way to the output. The backward signal is the gradient, on its way back from the loss to the weights that must change.
>
> Both signals pass through every step of the path, and each step can weaken or blur them. So the paper measures a layer by the longest path it creates between two positions. It does not count the work along the path, only the number of steps.

> [!DEFINITION] Long-range dependency
> A link between two positions far apart in a sequence, where one affects the other. In "The keys that the man left on the table are lost", the verb "are" depends on "keys", eight words back.

The third column of Table 1 is about learning, not speed. The next figure draws the three layers for a sentence of 8 words. The bold lines show the shortest route from word 1 to the output at word 8.

<figure class="fig"><svg viewBox="0 0 780 326" role="img" aria-label="Three ways to connect 8 words. A recurrent layer passes the signal from word 1 through a chain of 7 steps. A dilated convolution with kernel 3 needs 2 layers. A self-attention layer connects every word to the output in 1 step."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">How many steps from word 1 to the output at word 8?</text><text class="t-note" x="32.0" y="52.0" text-anchor="start">Recurrent: 7 steps, one after another</text><line class="edge-on" x1="53.0" y1="165.0" x2="59.0" y2="165.0"/><line class="edge-on" x1="81.0" y1="165.0" x2="87.0" y2="165.0"/><line class="edge-on" x1="109.0" y1="165.0" x2="115.0" y2="165.0"/><line class="edge-on" x1="137.0" y1="165.0" x2="143.0" y2="165.0"/><line class="edge-on" x1="165.0" y1="165.0" x2="171.0" y2="165.0"/><line class="edge-on" x1="193.0" y1="165.0" x2="199.0" y2="165.0"/><line class="edge-on" x1="221.0" y1="165.0" x2="227.0" y2="165.0"/><line class="edge-on" x1="42.0" y1="239.0" x2="42.0" y2="176.0"/><rect class="box" x="31.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="31.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="70.0" y1="239.0" x2="70.0" y2="176.0"/><rect class="box" x="59.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="59.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="98.0" y1="239.0" x2="98.0" y2="176.0"/><rect class="box" x="87.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="87.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="126.0" y1="239.0" x2="126.0" y2="176.0"/><rect class="box" x="115.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="115.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="154.0" y1="239.0" x2="154.0" y2="176.0"/><rect class="box" x="143.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="143.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="182.0" y1="239.0" x2="182.0" y2="176.0"/><rect class="box" x="171.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="171.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="210.0" y1="239.0" x2="210.0" y2="176.0"/><rect class="box" x="199.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="199.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="238.0" y1="239.0" x2="238.0" y2="176.0"/><rect class="box" x="227.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="227.0" y="154.0" width="22.0" height="22.0" rx="11"/><line class="edge-on" x1="238.0" y1="154.0" x2="238.0" y2="91.0"/><rect class="box-3" x="227.0" y="69.0" width="22.0" height="22.0" rx="11"/><text class="t-note" x="292.0" y="52.0" text-anchor="start">Dilated convolution (k = 3): 2 layers</text><line class="edge-on" x1="302.0" y1="239.0" x2="330.0" y2="176.0"/><line class="edge-dim" x1="330.0" y1="239.0" x2="330.0" y2="176.0"/><line class="edge-dim" x1="358.0" y1="239.0" x2="330.0" y2="176.0"/><line class="edge-on" x1="330.0" y1="154.0" x2="498.0" y2="91.0"/><line class="edge-dim" x1="386.0" y1="239.0" x2="414.0" y2="176.0"/><line class="edge-dim" x1="414.0" y1="239.0" x2="414.0" y2="176.0"/><line class="edge-dim" x1="442.0" y1="239.0" x2="414.0" y2="176.0"/><line class="edge-dim" x1="414.0" y1="154.0" x2="498.0" y2="91.0"/><line class="edge-dim" x1="470.0" y1="239.0" x2="498.0" y2="176.0"/><line class="edge-dim" x1="498.0" y1="239.0" x2="498.0" y2="176.0"/><line class="edge-dim" x1="498.0" y1="154.0" x2="498.0" y2="91.0"/><rect class="box" x="291.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box" x="319.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box" x="347.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box" x="375.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box" x="403.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box" x="431.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box" x="459.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box" x="487.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="319.0" y="154.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="403.0" y="154.0" width="22.0" height="22.0" rx="11"/><rect class="box-1" x="487.0" y="154.0" width="22.0" height="22.0" rx="11"/><rect class="box-3" x="487.0" y="69.0" width="22.0" height="22.0" rx="11"/><text class="t-note" x="552.0" y="52.0" text-anchor="start">Self-attention: 1 step from every word</text><line class="edge-on" x1="562.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="551.0" y="239.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="590.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="579.0" y="239.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="618.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="607.0" y="239.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="646.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="635.0" y="239.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="674.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="663.0" y="239.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="702.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="691.0" y="239.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="730.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="719.0" y="239.0" width="22.0" height="22.0" rx="11"/><line class="edge-dim" x1="758.0" y1="239.0" x2="758.0" y2="91.0"/><rect class="box" x="747.0" y="239.0" width="22.0" height="22.0" rx="11"/><rect class="box-3" x="747.0" y="69.0" width="22.0" height="22.0" rx="11"/><text class="t-tick" x="42.0" y="280.0" text-anchor="middle">word 1</text><text class="t-tick" x="238.0" y="280.0" text-anchor="middle">word 8</text><text class="t-tick" x="302.0" y="280.0" text-anchor="middle">word 1</text><text class="t-tick" x="498.0" y="280.0" text-anchor="middle">word 8</text><text class="t-tick" x="562.0" y="280.0" text-anchor="middle">word 1</text><text class="t-tick" x="758.0" y="280.0" text-anchor="middle">word 8</text><text class="t-muted" x="20.0" y="312.0" text-anchor="start">Bold lines: the shortest path from word 1 to the output at word 8. The longer the path, the harder the signal is to learn.</text></svg><figcaption>The maximum path length of Table 1, drawn for 8 words. A recurrent layer passes word 1 through a chain of 7 memory updates. A dilated convolution with kernel 3 reaches it in 2 layers. Self-attention reaches it in 1 step.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_path"></div><figcaption>The shortest way from word 1 to output 8, run by the orange ball. Count the steps in the three layers, and compare what happens when the text has 100 words.</figcaption></figure>

Why does a long path hurt? During training, the network learns from the gradient: a signal that says how much each input should change. In a recurrent layer, the gradient from word 8 to word 1 passes through 7 updates. Each update multiplies it by a matrix and by the slope of the tanh function. If these factors are a little smaller than 1, the product shrinks fast, like $$0.6^7 \approx 0.03$$.

> [!DEFINITION] Gradient
> For each number in the network, how much the loss changes when that number changes a little. Training uses it to change the weights. Here we ask a different question: how much does the last output change when one input word changes a little? We add up the 64 numbers of that output and take the gradient of the sum for each input.

We measured this. Our script builds a recurrent network with tanh and a single self-attention layer, both with random weights. Each has vectors of 64 numbers and reads 50 positions. We compute the size of the gradient of the last output with respect to each input, and take the mean of 20 random networks.

```text
4. Gradient norm |d out_last / d x_i| (random weights, d = 64, n = 50), mean of 20 seeds
 input i  distance          RNN    self-attn
       1        49     1.55e-09     2.97e-01
      10        40     7.31e-08     2.76e-01
      20        30     5.23e-06     2.13e-01
      30        20     6.06e-04     1.77e-01
      40        10     4.66e-02     2.14e-01
      45         5     5.58e-01     3.11e-01
      49         1     3.33e+00     1.99e-01
      50         0     5.02e+00     1.87e+00
```

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="Size of the gradient of the last output with respect to each input, against the distance between them, mean of 20 random networks with 64 numbers per vector and 50 positions. For the recurrent network it falls from about 5 at distance 0 to about 1.6 times 10 to the minus 9 at distance 49. For one self-attention layer it stays between about 0.18 and 0.31 at every distance above 0."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="550" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">10^-9</text><line class="grid" x1="64" y1="222.0" x2="550" y2="222.0"/><text class="t-tick" x="56.0" y="226.0" text-anchor="end">10^-7</text><line class="grid" x1="64" y1="174.0" x2="550" y2="174.0"/><text class="t-tick" x="56.0" y="178.0" text-anchor="end">10^-5</text><line class="grid" x1="64" y1="126.0" x2="550" y2="126.0"/><text class="t-tick" x="56.0" y="130.0" text-anchor="end">10^-3</text><line class="grid" x1="64" y1="78.0" x2="550" y2="78.0"/><text class="t-tick" x="56.0" y="82.0" text-anchor="end">10^-1</text><line class="grid" x1="64" y1="30.0" x2="550" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">10^1</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">0</text><text class="t-tick" x="163.2" y="290.0" text-anchor="middle">10</text><text class="t-tick" x="262.4" y="290.0" text-anchor="middle">20</text><text class="t-tick" x="361.6" y="290.0" text-anchor="middle">30</text><text class="t-tick" x="460.7" y="290.0" text-anchor="middle">40</text><text class="t-tick" x="550.0" y="290.0" text-anchor="middle">49</text><line class="axis" x1="64" y1="270" x2="550" y2="270"/><polyline class="l2" points="64.0,37.2 73.9,41.5 83.8,46.9 113.6,60.1 163.2,86.0 212.8,108.7 262.4,131.2 312.0,157.9 361.6,180.8 411.1,202.9 460.7,225.3 510.3,249.4 550.0,265.4"/><g class="mark"><title>recurrent (tanh), 0: 10^0.7</title><circle class="s2 ring" cx="64.0" cy="37.2" r="5"/></g><g class="mark"><title>recurrent (tanh), 1: 10^0.5</title><circle class="s2 ring" cx="73.9" cy="41.5" r="5"/></g><g class="mark"><title>recurrent (tanh), 2: 10^0.3</title><circle class="s2 ring" cx="83.8" cy="46.9" r="5"/></g><g class="mark"><title>recurrent (tanh), 5: 10^-0.3</title><circle class="s2 ring" cx="113.6" cy="60.1" r="5"/></g><g class="mark"><title>recurrent (tanh), 10: 10^-1.3</title><circle class="s2 ring" cx="163.2" cy="86.0" r="5"/></g><g class="mark"><title>recurrent (tanh), 15: 10^-2.3</title><circle class="s2 ring" cx="212.8" cy="108.7" r="5"/></g><g class="mark"><title>recurrent (tanh), 20: 10^-3.2</title><circle class="s2 ring" cx="262.4" cy="131.2" r="5"/></g><g class="mark"><title>recurrent (tanh), 25: 10^-4.3</title><circle class="s2 ring" cx="312.0" cy="157.9" r="5"/></g><g class="mark"><title>recurrent (tanh), 30: 10^-5.3</title><circle class="s2 ring" cx="361.6" cy="180.8" r="5"/></g><g class="mark"><title>recurrent (tanh), 35: 10^-6.2</title><circle class="s2 ring" cx="411.1" cy="202.9" r="5"/></g><g class="mark"><title>recurrent (tanh), 40: 10^-7.1</title><circle class="s2 ring" cx="460.7" cy="225.3" r="5"/></g><g class="mark"><title>recurrent (tanh), 45: 10^-8.1</title><circle class="s2 ring" cx="510.3" cy="249.4" r="5"/></g><g class="mark"><title>recurrent (tanh), 49: 10^-8.8</title><circle class="s2 ring" cx="550.0" cy="265.4" r="5"/></g><polyline class="l3" points="64.0,47.5 73.9,70.9 83.8,70.3 113.6,66.2 163.2,70.1 212.8,73.9 262.4,72.0 312.0,72.8 361.6,70.1 411.1,69.3 460.7,67.4 510.3,66.6 550.0,66.7"/><g class="mark"><title>self-attention, 0: 10^0.3</title><circle class="s3 ring" cx="64.0" cy="47.5" r="5"/></g><g class="mark"><title>self-attention, 1: 10^-0.7</title><circle class="s3 ring" cx="73.9" cy="70.9" r="5"/></g><g class="mark"><title>self-attention, 2: 10^-0.7</title><circle class="s3 ring" cx="83.8" cy="70.3" r="5"/></g><g class="mark"><title>self-attention, 5: 10^-0.5</title><circle class="s3 ring" cx="113.6" cy="66.2" r="5"/></g><g class="mark"><title>self-attention, 10: 10^-0.7</title><circle class="s3 ring" cx="163.2" cy="70.1" r="5"/></g><g class="mark"><title>self-attention, 15: 10^-0.8</title><circle class="s3 ring" cx="212.8" cy="73.9" r="5"/></g><g class="mark"><title>self-attention, 20: 10^-0.8</title><circle class="s3 ring" cx="262.4" cy="72.0" r="5"/></g><g class="mark"><title>self-attention, 25: 10^-0.8</title><circle class="s3 ring" cx="312.0" cy="72.8" r="5"/></g><g class="mark"><title>self-attention, 30: 10^-0.7</title><circle class="s3 ring" cx="361.6" cy="70.1" r="5"/></g><g class="mark"><title>self-attention, 35: 10^-0.6</title><circle class="s3 ring" cx="411.1" cy="69.3" r="5"/></g><g class="mark"><title>self-attention, 40: 10^-0.6</title><circle class="s3 ring" cx="460.7" cy="67.4" r="5"/></g><g class="mark"><title>self-attention, 45: 10^-0.5</title><circle class="s3 ring" cx="510.3" cy="66.6" r="5"/></g><g class="mark"><title>self-attention, 49: 10^-0.5</title><circle class="s3 ring" cx="550.0" cy="66.7" r="5"/></g><line class="grid" x1="556.0" y1="66.7" x2="566.0" y2="66.7"/><rect class="s3" x="570.0" y="61.7" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="70.7" text-anchor="start">self-attention: 10^-0.5</text><line class="grid" x1="556.0" y1="265.4" x2="566.0" y2="265.4"/><rect class="s2" x="570.0" y="260.4" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="269.4" text-anchor="start">recurrent (tanh): 10^-8.8</text><text class="t-tick" x="307.0" y="310.0" text-anchor="middle">distance between the input and the last position (in positions)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">gradient size (log scale)</text></svg><figcaption>How strongly the last output depends on each input, against the distance between them (log scale). In the recurrent network the gradient falls by about 10 to the power 9 over 49 positions. In one self-attention layer it stays between 0.097 and 0.468 at every distance above 0, with no steady fall. Random weights, 64 numbers per vector, mean of 20 networks.</figcaption></figure>

The numbers tell the story of the third column. In the recurrent network, the first word has a gradient of $$1.55 \times 10^{-9}$$, about three billion times smaller than the last word. A change of that word hardly reaches the last output, and a learning signal on the same path would be just as weak. In the attention layer, the first word gets 0.297 and the 49th word gets 0.199. Distance hardly matters.

This test has limits too. The weights are random, not trained. A trained LSTM keeps gradients much better than our plain tanh network, because its gates were designed for this problem. And the input at distance 0 is larger in attention because it also feeds the query of the last position. The test shows the shape of the effect, not the size it has in a real trained model.

### The path length in code

The figure draws the paths for 8 words. Code can count them for any length. The idea is to describe one layer by a table of links. Entry $$(i, j)$$ is True if output $$i$$ reads input $$j$$ directly. A stack of layers is the product of their tables, with True and False in place of numbers. We stack layers until the last output depends on the first input.

```python
def window_links(n, offsets):
    """links[i, j] = True if output i of one layer reads input j directly, for j = i + offset.
    A one-sided kernel of width 3 has offsets (0, -1, -2); dilated by 3 it has (0, -3, -6)."""
    links = torch.zeros(n, n, dtype=torch.bool)
    for i in range(n):
        for o in offsets:
            if 0 <= i + o < n:
                links[i, i + o] = True
    return links

def layers_to_connect(n, layer_links):
    """Stack layers until the last output depends on the first input; return how many layers that takes.
    layer_links(L) gives the links of layer L. The dependency of a stack is the boolean product of its layers."""
    reach = torch.eye(n, dtype=torch.bool)           # before any layer, each position depends only on itself
    for L in range(1, 10 * n):
        reach = (layer_links(L).int() @ reach.int()) > 0
        if reach[n - 1, 0]:                          # output n now depends on input 1
            return L
    return None

def recurrent_path(n):
    """x_1 enters the memory at h_1. To reach the output z_n = h_n, it must pass h_1 -> h_2 -> ... -> h_n."""
    t, hops = 1, 0                        # x_1 is now inside h_1
    while t < n:
        t += 1                            # one recurrent step: h_t is computed from h_(t-1)
        hops += 1
    return hops
```

Each layer type is one table of links. Self-attention links every pair. A convolution with kernel 3 links each output to its own position and the two before it. A dilated convolution spreads the same three links further apart in each layer: 1, 3 and 9 positions. Restricted attention links each output to the $$r$$ inputs centred on it.

```python
k = 3
for n2 in [8, 27, 64, 100]:
    full = torch.ones(n2, n2, dtype=torch.bool)
    p_attn = layers_to_connect(n2, lambda L: full)                                       # every query sees every key
    p_conv = layers_to_connect(n2, lambda L: window_links(n2, [0, -1, -2]))               # kernel 3, contiguous
    p_dil = layers_to_connect(n2, lambda L: window_links(n2, [0, -k ** (L - 1), -2 * k ** (L - 1)]))   # dilation 1, 3, 9, ...
    p_loc = layers_to_connect(n2, lambda L: window_links(n2, range(-2, 3)))               # window of r = 5, centred
    p_loc17 = layers_to_connect(n2, lambda L: window_links(n2, range(-8, 9)))             # window of r = 17, centred
    p_rnn = recurrent_path(n2)
```

```text
    n  self-attn  recurrent  conv k=3  dilated k=3  restricted r=5  r=17
    8          1          7         4            2               4     1
   27          1         26        13            3              13     4
   64          1         63        32            4              32     8
  100          1         99        50            5              50    13
```

Read the row for $$n = 27$$. Self-attention needs 1 layer, the recurrent layer 26 steps, the contiguous convolution 13 layers and the dilated convolution 3. These are the counts of Table 1: $$O(1)$$, $$O(n)$$, $$O(n/k)$$ and $$O(\log_k n)$$. The last two columns are restricted attention. With a window of 5, it needs 13 layers, because each layer reaches only 2 positions further. A window of 17 reaches 8 positions per layer and needs 4: the $$O(n/r)$$ of the last row of Table 1.

Our convolutions are one-sided: each output looks only at its own position and earlier ones. The decoder of ByteNet, reference [18] of the paper, works this way. Their reach matches the $$\log_k(n)$$ of the paper exactly. A centred kernel reaches as many positions, but half of them on each side. So from the first word to the last, it moves only 1 position per layer. Then 27 tokens would take 26 layers in place of 13.

> [!TIP] Try it yourself
> A centred window of 9 words slides over a text of 41 words. How many layers does it take to connect the first word with the last one?
>
> <details><summary>Show the answer</summary>
>
> The window reaches 4 places to each side. The distance is 40, so it takes $$40 / 4 = 10$$ layers.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **A recurrent layer has a chain as long as the sentence.** In our count it grew from 20 to 1,280 operations. For attention it stayed at 7.
> - **On our CPU, attention was faster up to 1,024 tokens.** At 4,096 the $$n^2$$ work made it the slower one.
> - **The path from any word to any other is one step** with attention. In a recurrent layer, the longest one is $$n - 1$$ steps.
> - **Long paths weaken the learning signal.** Over 49 positions it fell to $$1.55 \times 10^{-9}$$ in our recurrent network, and was still 0.297 with attention.

## Check yourself

<details><summary>More processors make one of the two layers faster. Which one, and why?</summary>

Attention. Its many products do not depend on each other. In a recurrent layer, each step still waits for the one before.

</details>

<details><summary>What does "path length" count, and what does it not count?</summary>

It counts the steps between two words. It does not count the work along the way.

</details>

<details><summary>Why do our gradient numbers not prove that LSTMs fail?</summary>

We measured a plain network with random weights. The gates of an LSTM were made to keep the signal.

</details>

**Next:** two rivals are left: [a smaller window, and convolutions](tr-long-texts-and-convolutions.md).

## The paper and the code

`tx_part4.py` measures the time and the gradients. `tx_part4b.py` counts the chains and the paths.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §4 · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


---
title: "Freeze the Attention, and the Rest Is Linear"
description: "Run the model twice. Keep the attention from the first run, change the words in the second. Now every change in the output is one weight times one difference, and a two-layer model opens up too."
part: 3.3
covers: "OV and QK Independence (The Freezing Attention Patterns Trick), Path Expansion of Logits"
date: 2026-10-17
tags: [interpretability, transformers, path-expansion, circuits, attention]
---

Swap one word in a prompt, " tea" for " coffee". Two things change at once. The heads move other information, and they also look at other places. How can you study one without the other?

The paper's answer is a trick: record where the heads look, and play the recording back. This page tests the trick on a real model. Then it uses it to open a model with two layers.

[The path expansion](part-3-paths-through-the-model.md) writes a model as a sum of paths. The path through head $$h$$ is $$A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$. The **attention pattern** $$A^h$$ says how much each word reads each other word. The matrices say what is moved. The pattern comes from a softmax of the words. It is the only part that is not linear.

## Freezing the attention patterns {§OV and QK Independence (The Freezing Attention Patterns Trick)}

> [!PAPER] · OV and QK Independence (The Freezing Attention Patterns Trick)
> [![The freezing trick: imagine running the model twice; the first time collect the attention patterns, which only depend on the QK circuit; the second time replace them with the frozen patterns, which gives logits that are a linear function of the tokens](/img/papers/circuits/p3-freeze.png)](/img/papers/circuits/p3-freeze.png)
>
> **What it says:** the OV and QK circuits are each "functions we can understand (linear or bilinear functions operating on matrices we understand)". But "is it really principled to think about them independently?" The paper suggests to "imagine running the model twice". The first run collects the attention patterns, and "this only depends on the QK circuit". The second run replaces the patterns with the "frozen" ones. "This gives you a function where the logits are a linear function of the tokens!"
>
> **What it means:**
>
> Think of a factory with a sorting machine and a painting machine. The sorter decides which parts go to which station, and it is hard to predict. The painter is simple: twice the paint in, twice the colour out. To study the painter, you film the sorter once. Then you replay the film and feed in new parts.
>
> The sorter is the QK circuit, and its film is the attention pattern. Once the pattern is recorded, it is a fixed table of numbers. Every path term becomes "a fixed table times the tokens". A sum of such terms is linear in the tokens.
>
> The trick answers the question in the box. Thinking about OV and QK apart is principled, because it is exact once the pattern is fixed. The QK circuit decides the pattern, and the OV circuit does everything else.

> [!DEFINITION] Frozen attention pattern
> An attention pattern recorded in one run of the model and then reused, unchanged, in a second run. In the second run the heads do not compute their patterns from the input; they use the recorded ones. The second run is not the real model, but it equals the real model on the input that made the patterns.

What does "linear in the tokens" promise? A **linear map** keeps sums and scales. The output for $$a+b$$ is the output for $$a$$ plus the output for $$b$$. The output for $$2a$$ is twice the output for $$a$$.

A toy shows it. It has three tokens (a, b, c) and one head, and position 2 reads both positions with weight 0.5. We keep $$A$$ fixed and swap the first token from a to c:

```text
== C. FREEZING THE PATTERN
  "c b" with A frozen: logits [[2.0, 2.0, 0.0], [1.0, 1.5, 0.0]]; change at position 2 = [0.5, 0.0, 0.0]
  A[2,1] x (OV column c - OV column a) = 0.5 x ([1.0, 1.0, 0.0] - [0.0, 1.0, 0.0]) = [0.5, 0.0, 0.0]
  linear: T("a b" + "c b") = [3.0, 3.0, 0.0, 1.5, 3.0, 0.0];  T("a b") + T("c b") = [3.0, 3.0, 0.0, 1.5, 3.0, 0.0]
```

The change at position 2 is exactly the weight, 0.5, times the difference between two OV columns. You can check it with a pencil: column c is $$(1,1,0)$$, column a is $$(0,1,0)$$, so the change is $$(0.5,0,0)$$.

### The test on the real model

On `attn-only-1l` we froze the patterns of all eight heads, recorded on *"I like green tea, so I drink green"*. We also froze the layer-norm scales, because they too depend on the text. Then we fed in token embeddings that are not real text: the sum of two prompts, and twice one prompt.

We call $$g(t)$$ the part of the logits that depends on the tokens. It is the logits for $$t$$ minus the logits with every token embedding set to zero. The zero run keeps the positions and biases, so subtracting it leaves only the token paths. Prompt $$a$$ is ours, and prompt $$b$$ is *"The cat sat on the mat and the dog"*, also ten tokens.

```python
frozen = {'blocks.0.attn.hook_pattern': ..., 'blocks.0.ln1.hook_scale': ..., 'ln_final.hook_scale': ...}  # from run 1
g = lambda e: run(e, freeze) - run(zero, freeze)        # run 2: replace the token embeddings, reuse the patterns
```

```text
== 4. FREEZE THE ATTENTION PATTERNS: THE LOGITS BECOME LINEAR IN THE TOKENS
  frozen    : g(a + b) vs g(a) + g(b): max diff 4.4e-05;  g(2a) vs 2 g(a): max diff 5.4e-05  (typical |g(a)| = 1.73)
  not frozen: g(a + b) vs g(a) + g(b): max diff 1.7e+01;  g(2a) vs 2 g(a): max diff 2.7e+01  (typical |g(a)| = 2.14)
```

<figure class="fig"><svg viewBox="0 0 760 312" role="img" aria-label="A diagram of the freezing trick. Run 1 on real text records the attention pattern A of every head, which depends only on the QK circuits. Run 2 on any tokens reuses the recorded patterns, and the logits become a linear function of the tokens. Below, a test on attn-only-1l: with frozen patterns, g(a + b) and g(a) + g(b) differ by at most 0.00004; with recomputed patterns they differ by up to 17."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">The freezing trick: run the model twice</text><rect class="box" x="24.0" y="50.0" width="190.0" height="32.0" rx="6"/><text class="t-tick" x="119.0" y="70.5" text-anchor="middle">run 1: real text</text><line class="edge" x1="218.0" y1="66.0" x2="262.0" y2="66.0" marker-end="url(#ah)"/><rect class="box-1" x="266.0" y="50.0" width="220.0" height="32.0" rx="6"/><text class="t-tick" x="376.0" y="70.5" text-anchor="middle">record A of every head</text><text class="t-muted" x="496.0" y="71.0" text-anchor="start">this run uses only</text><text class="t-muted" x="496.0" y="89.0" text-anchor="start">the QK circuits</text><rect class="box" x="24.0" y="124.0" width="190.0" height="32.0" rx="6"/><text class="t-tick" x="119.0" y="144.5" text-anchor="middle">run 2: any tokens</text><line class="edge" x1="218.0" y1="140.0" x2="262.0" y2="140.0" marker-end="url(#ah)"/><rect class="box-2" x="266.0" y="124.0" width="220.0" height="32.0" rx="6"/><text class="t-tick" x="376.0" y="144.5" text-anchor="middle">heads use the recorded A</text><line class="edge" x1="490.0" y1="140.0" x2="534.0" y2="140.0" marker-end="url(#ah)"/><rect class="box-3" x="538.0" y="124.0" width="196.0" height="32.0" rx="6"/><text class="t-tick" x="636.0" y="144.5" text-anchor="middle">logits: linear in tokens</text><line class="path" x1="376.0" y1="86.0" x2="376.0" y2="120.0" marker-end="url(#ah-on)"/><text class="t-note" x="24.0" y="196.0" text-anchor="start">Test on attn-only-1l: is g(a + b) = g(a) + g(b)?  (g = the part of the logits that depends on the tokens)</text><text class="t-tick" x="24.0" y="232.0" text-anchor="start">patterns frozen</text><rect class="s1" x="190" y="219" width="3.0" height="20" rx="3"/><text class="t-val" x="203.0" y="233.0" text-anchor="start">largest error 4.4e-05</text><text class="t-tick" x="24.0" y="266.0" text-anchor="start">patterns recomputed</text><rect class="s2" x="190" y="253" width="389.1" height="20" rx="3"/><text class="t-val" x="589.1" y="267.0" text-anchor="start">largest error 1.7e+01</text><text class="t-muted" x="24.0" y="296.0" text-anchor="start">typical size of g(a): 1.73. Frozen, the error is rounding noise; recomputed, it is larger than the logits.</text></svg><figcaption>The freezing trick as two runs. Run 1 on real text records the pattern of every head; that run uses only the QK circuits. Run 2 feeds in any tokens and reuses the recorded patterns, so the logits become linear in the tokens. The test on attn-only-1l: with frozen patterns, g(a + b) and g(a) + g(b) differ by at most 0.000044; with patterns and scales computed again, by up to 17.</figcaption></figure>

With frozen patterns, the largest error is 0.000044, while a typical logit part is 1.73. That is rounding noise: the frozen model is exactly linear. Without freezing, the error reaches 17 for sums and 27 for doubling, about as large as the biggest logits.

Two things changed in that row: the softmax of the patterns and the layer-norm scales were both computed again. We also tested them one at a time. With only the scales frozen, the errors are 20 and 35. With only the patterns frozen, they are 9 and 16. So both must be held fixed.

Now a more useful use of the trick. We swap one source token, " tea" at position 4, for " coffee", with the patterns frozen. The formula predicts the change at the last position: for each head, the weight on position 4 times the difference of two OV columns.

```text
  swap source token 4 " tea" -> " coffee", patterns and scales frozen, watch the last position:
    change of all logits = sum over heads of A[last, 4] x (OV column coffee - OV column tea): max diff 2.9e-05
    frozen run: logit of " tea" changes by -2.361, logit of " coffee" by +2.739
    the real model on "I like green coffee, so I drink green" predicts: [(' coffee', 0.562), (' tea', 0.241), (' and', 0.015)]
```

The prediction from the OV columns matches the frozen run over all 48,262 logits, to 0.000029. The swap lowers " tea" by 2.361 and raises " coffee" by 2.739. So, with the reading fixed, what the heads move depends only on which token they read.

The real model, with its patterns free, agrees in direction: it now predicts " coffee" with probability 0.562, and " tea" falls to 0.241. The direct path still sees only " green", so its vote for " tea" is unchanged. That is one reason tea keeps some probability.

**What the frozen test cannot show.** A frozen run equals the real model only on the text that made the patterns. On new text the real patterns change, and the frozen answer can be wrong. We also froze the layer-norm scales; the real model computes them again. The trick is a tool for reading the OV side, not a replacement for the model.

## Two layers, in outline {§Path Expansion of Logits}

The trick does not stop at one layer. The paper applies it again to two layers.

> [!PAPER] · Path Expansion of Logits
> [![The two-layer model as a product of four factors, expanded into the direct path, the individual attention head terms of both layers, and the virtual attention head terms (A^h2 A^h1) ⊗ (W_U W_OV^h2 W_OV^h1 W_E)](/img/papers/circuits/p3-two-layer-fig.png)](/img/papers/circuits/p3-two-layer-fig.png)
>
> **What it says:** with two layers, $$T=(\text{Id}\otimes W_{\mathrm{U}})\big(\text{Id}+\sum_{h\in H_2}A^h\otimes W_{\mathrm{OV}}^h\big)\big(\text{Id}+\sum_{h\in H_1}A^h\otimes W_{\mathrm{OV}}^h\big)(\text{Id}\otimes W_{\mathrm{E}})$$. Expanded, it is the direct path, plus "individual attention head" terms for the heads of both layers, plus "virtual attention head" terms $$(A^{h_2}A^{h_1})\otimes(W_{\mathrm{U}} W_{\mathrm{OV}}^{h_2} W_{\mathrm{OV}}^{h_1} W_{\mathrm{E}})$$.
>
> **What it means:**
>
> Now there are two middle brackets, and each has a choice: pass through with $$\text{Id}$$, or go through one of its heads. Pass through both, and you get the direct path. Go through one head in either layer, and you get a single-head term, just like the one-layer model.
>
> The new kind of path goes through a head in layer 1 and then a head in layer 2. The mixed-product property multiplies the two patterns and the two OV matrices. The result looks like one head with pattern $$A^{h_2}A^{h_1}$$ and OV matrix $$W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}$$. That is a **virtual head**.

Count the paths like the brackets in $$(1+2)(1+3)$$. Each middle bracket has $$1+8$$ parts, so there are $$9\times9=81$$ products. The toy script counts them for a few head numbers:

```text
== D. COUNTING PATHS
   8 heads per layer: one layer 9 terms; two layers 81 terms (1 + 16 + 64)
  12 heads per layer: one layer 13 terms; two layers 169 terms (1 + 24 + 144)
```

So the two-layer model has 1 direct path, 16 single-head terms and 64 virtual-head terms. The paper's numbering of layers starts at 1; TransformerLens names the same layers 0 and 1.

> [!PAPER] · Path Expansion of Logits
> [![Two of these terms, the direct path and the individual head terms, are identical to the one-layer model; the virtual attention head term corresponds to V-Composition, and virtual heads tend to not play a significant role in small two-layer models](/img/papers/circuits/p3-two-layer.png)](/img/papers/circuits/p3-two-layer.png)
>
> **What it says:** the direct path and the individual head terms "are identical to the one-layer model". The virtual attention head term "corresponds to V-Composition". Virtual heads are "conceptually very interesting", but in practice "they tend to not play a significant role in small two-layer models".
>
> **What it means:**
>
> The first sentence is the payoff of the method. Everything we learned to read on one layer can be read again on two layers, unchanged. Only the new terms need new tools.
>
> "V-composition" means that a head in layer 2 reads, as its value, something a head in layer 1 wrote. The information hops twice: from token A to token B, then from token B to token C. [Two other kinds](part-5-two-layer-models.md) of composition exist.
>
> The last sentence is a measured result of the paper, not a rule. We show [how the paper measures it](circuits-which-terms-matter.md).

> [!DEFINITION] Virtual attention head
> A path through one head of an early layer and then one head of a later layer. It acts like a single head with pattern $$A^{h_2}A^{h_1}$$ and OV matrix $$W_{\mathrm{OV}}^{h_2}W_{\mathrm{OV}}^{h_1}$$, although no such head exists in the weights.

There is one catch, and a footnote of the freezing section flags it. In models with more than one layer, the QK circuit "can be more complicated". A layer-2 head computes its pattern from the stream, and the stream already holds what layer-1 heads wrote. So the layer-2 patterns depend on layer 1. This is Q- and K-composition, and [induction heads](part-6-induction-heads.md) are built from it.

With frozen patterns the expansion is still exact. The patterns themselves are what need explaining.

### A first look at the real two-layer model

We expanded `attn-only-2l`, a two-layer model with eight heads per layer, on the same prompt. With frozen patterns and scales, we computed all 81 path terms, plus the position and bias parts, and grouped them:

```text
== 6. TWO LAYERS IN OUTLINE (attn-only-2l): 1 + 16 + 64 PATH TERMS
  same prompt; attn-only-2l predicts ' tea' after the last " green"
  terms: direct path 1, layer-0 heads 8, layer-1 heads 8, virtual heads 64, positions and biases 92  (paper's terms: 1 + 16 + 64 = 81)
  |sum of all terms - model logits| max = 2.7e-05
  group                    adds to logit of ' tea'   spread of the 48,262 logits (std)
  direct path                               +3.068                               0.907
  layer-0 heads                             +0.376                               0.881
  layer-1 heads                            +15.291                               2.002
  virtual heads                             +1.061                               1.082
  positions and biases                      +2.962                               2.933
  sum                                      +22.758   (model logit 22.758, probability 0.986)
```

<figure class="fig"><svg viewBox="0 0 760 250" role="img" aria-label="Diverging bars for attn-only-2l at the last position: the logit of tea split into groups of path terms: direct path (1) +3.068, layer-0 heads (8) +0.376, layer-1 heads (8) +15.291, virtual heads (64) +1.061, positions and biases +2.962."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">attn-only-2l at the last "green": what each group of paths adds to the logit of "tea"</text><text class="t-muted" x="24.0" y="48.0" text-anchor="start">the paper's 81 terms in four groups, plus the parts the paper leaves out</text><line class="axis" x1="464.0" y1="62.0" x2="464.0" y2="216.0"/><text class="t-tick" x="204.0" y="85.0" text-anchor="end">direct path (1)</text><g class="mark"><title>direct path (1): +3.068</title><rect class="s1" x="464.0" y="70.0" width="47.9" height="21.0" rx="3"/></g><text class="t-val" x="517.9" y="85.0" text-anchor="start">+3.068</text><text class="t-tick" x="204.0" y="115.0" text-anchor="end">layer-0 heads (8)</text><g class="mark"><title>layer-0 heads (8): +0.376</title><rect class="s1" x="464.0" y="100.0" width="5.9" height="21.0" rx="3"/></g><text class="t-val" x="475.9" y="115.0" text-anchor="start">+0.376</text><text class="t-tick t-strong" x="204.0" y="145.0" text-anchor="end">layer-1 heads (8)</text><g class="mark"><title>layer-1 heads (8): +15.291</title><rect class="s1" x="464.0" y="130.0" width="238.9" height="21.0" rx="3"/></g><text class="t-val" x="708.9" y="145.0" text-anchor="start">+15.291</text><text class="t-tick" x="204.0" y="175.0" text-anchor="end">virtual heads (64)</text><g class="mark"><title>virtual heads (64): +1.061</title><rect class="s1" x="464.0" y="160.0" width="16.6" height="21.0" rx="3"/></g><text class="t-val" x="486.6" y="175.0" text-anchor="start">+1.061</text><text class="t-tick" x="204.0" y="205.0" text-anchor="end">positions and biases</text><g class="mark"><title>positions and biases: +2.962</title><rect class="s1" x="464.0" y="190.0" width="46.3" height="21.0" rx="3"/></g><text class="t-val" x="516.3" y="205.0" text-anchor="start">+2.962</text><text class="t-note" x="24.0" y="234.0" text-anchor="start">sum: +22.758 = the model's logit. Part 5 takes the groups apart.</text></svg><figcaption>The logit of "tea" in attn-only-2l at the last "green", split into groups of paths. The eight layer-1 heads add +15.291, the direct path +3.068, the 64 virtual heads together +1.061, the layer-0 heads +0.376, and the positions and biases +2.962. The groups add up to the model's logit, 22.758.</figcaption></figure>

The sum again matches the model, to 0.000027. On this prompt, the second-layer heads carry most of the vote for " tea": +15.291 of 22.758. The 64 virtual heads together add +1.061, less than a tenth of what the layer-1 heads add. That fits the paper's remark, but one prompt cannot test it. The [real measurement](circuits-which-terms-matter.md) uses many texts.

> [!TAKEAWAYS]
> - Record the patterns in one run and reuse them in a second run. The logits are then linear in the words.
> - On a real model, the sum test failed by at most 0.000044 with the patterns and scales frozen. With nothing frozen, it failed by up to 17.
> - With frozen patterns, swapping a word changes the logits by weight times the difference of two OV columns.
> - Two layers with eight heads each give 81 paths: 1 direct, 16 through one head, 64 through two heads.
> - On our prompt, the heads of the second layer carry most of the vote for " tea": 15.291 of 22.758.

## Check yourself

<details>
<summary>The frozen run on new words is not the real model. So why is it useful?</summary>

It answers a clean question: with the reading fixed, what do the heads move? It is exact for the text that made the patterns.

</details>

<details>
<summary>Where do the 64 paths come from?</summary>

Each of the 8 heads of the first layer can be followed by each of the 8 heads of the second: $$8\times8=64$$.

</details>

<details>
<summary>With two layers, what does freezing hide?</summary>

How the patterns of the second layer came about. They depend on what the first layer wrote.

</details>

**Try it yourself.** How many paths does a two-layer model with 3 heads per layer have? Write them as direct, one-head and two-head paths. ($$(1+3)(1+3)=16$$: 1, 6 and 9.)

Next: with the tools ready, we [read a one-layer model](part-4-one-layer-models.md) and see what it has learned.

<details>
<summary>Run it yourself</summary>

The two scripts behind these three pages are [`circuits_part3.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part3.py) for every real-model number and [`circuits_part3_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part3_toy.py) (the hand-sized examples). They use `attn-only-1l` and `attn-only-2l` and run on the CPU.

```bash
pip install torch "transformer_lens<4"
python circuits_part3.py        # writes results/part3.json and results/part3_stdout.txt
python circuits_part3_toy.py    # writes results/part3_toy.json
```

<figure><img src="/img/papers/circuits/part3-run.png" alt="Terminal output of circuits_part3.py: the product of three terms checked against the model, the twelve expanded terms and their effect on the logit of tea, head 0.3 taken apart by source token, the freezing tests, the softmax row test, and the two-layer outline" loading="lazy" /><figcaption>The real output of circuits_part3.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/part3_toy-run.png" alt="Terminal output of circuits_part3_toy.py: a product of sums expanded, the toy model as a product and as a sum of paths, the freezing test, and the number of path terms for one and two layers" loading="lazy" /><figcaption>The real output of circuits_part3_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "OV and QK Independence" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

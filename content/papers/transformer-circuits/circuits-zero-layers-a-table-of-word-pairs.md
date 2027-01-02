---
title: "Zero Layers: A Table of Word Pairs"
description: "After Barack, say Obama. We find this rule in a real model by multiplying two weight matrices, with no text at all, and prove that a model without layers can learn nothing else."
part: 1.5
covers: "Zero-Layer Transformers"
date: 2026-10-12
tags: [interpretability, transformers, residual-stream, circuits]
---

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

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="A 4 by 4 table of logits W_U W_E for the toy model, rows are the next token and columns the current token. The column for "the" is 0, 2, 1, 0; its softmax gives the 0.083, cat 0.610, dog 0.225, sat 0.083."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">The zero-layer model is one table: W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><text class="t-muted" x="212.0" y="42.0" text-anchor="middle">current token (column)</text><text class="t-note" x="143.0" y="66.0" text-anchor="middle">the</text><text class="t-tick" x="189.0" y="66.0" text-anchor="middle">cat</text><text class="t-tick" x="235.0" y="66.0" text-anchor="middle">dog</text><text class="t-tick" x="281.0" y="66.0" text-anchor="middle">sat</text><text class="t-muted" x="56.0" y="172.0" text-anchor="end">next</text><text class="t-muted" x="56.0" y="188.0" text-anchor="end">token</text><text class="t-muted" x="56.0" y="204.0" text-anchor="end">(row)</text><text class="t-tick" x="110.0" y="103.0" text-anchor="end">the</text><g class="mark"><title>after the, logit of the: 0</title><rect class="cell" x="122" y="78" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="143.0" y="103.0" text-anchor="middle">0</text><g class="mark"><title>after cat, logit of the: 0</title><rect class="cell" x="168" y="78" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="189.0" y="103.0" text-anchor="middle">0</text><g class="mark"><title>after dog, logit of the: 1</title><rect class="cell" x="214" y="78" width="42" height="42" rx="5" style="fill-opacity:0.28"/></g><text class="t-val" x="235.0" y="103.0" text-anchor="middle">1</text><g class="mark"><title>after sat, logit of the: 1</title><rect class="cell" x="260" y="78" width="42" height="42" rx="5" style="fill-opacity:0.28"/></g><text class="t-val" x="281.0" y="103.0" text-anchor="middle">1</text><text class="t-tick" x="110.0" y="149.0" text-anchor="end">cat</text><g class="mark"><title>after the, logit of cat: 2</title><rect class="cell" x="122" y="124" width="42" height="42" rx="5" style="fill-opacity:0.48"/></g><text class="t-val" x="143.0" y="149.0" text-anchor="middle">2</text><g class="mark"><title>after cat, logit of cat: 0</title><rect class="cell" x="168" y="124" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="189.0" y="149.0" text-anchor="middle">0</text><g class="mark"><title>after dog, logit of cat: 0</title><rect class="cell" x="214" y="124" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="235.0" y="149.0" text-anchor="middle">0</text><g class="mark"><title>after sat, logit of cat: 0</title><rect class="cell" x="260" y="124" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="281.0" y="149.0" text-anchor="middle">0</text><text class="t-tick" x="110.0" y="195.0" text-anchor="end">dog</text><g class="mark"><title>after the, logit of dog: 1</title><rect class="cell" x="122" y="170" width="42" height="42" rx="5" style="fill-opacity:0.28"/></g><text class="t-val" x="143.0" y="195.0" text-anchor="middle">1</text><g class="mark"><title>after cat, logit of dog: 0</title><rect class="cell" x="168" y="170" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="189.0" y="195.0" text-anchor="middle">0</text><g class="mark"><title>after dog, logit of dog: 0</title><rect class="cell" x="214" y="170" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="235.0" y="195.0" text-anchor="middle">0</text><g class="mark"><title>after sat, logit of dog: 0</title><rect class="cell" x="260" y="170" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="281.0" y="195.0" text-anchor="middle">0</text><text class="t-tick" x="110.0" y="241.0" text-anchor="end">sat</text><g class="mark"><title>after the, logit of sat: 0</title><rect class="cell" x="122" y="216" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="143.0" y="241.0" text-anchor="middle">0</text><g class="mark"><title>after cat, logit of sat: 2</title><rect class="cell" x="168" y="216" width="42" height="42" rx="5" style="fill-opacity:0.48"/></g><text class="t-val" x="189.0" y="241.0" text-anchor="middle">2</text><g class="mark"><title>after dog, logit of sat: 2</title><rect class="cell" x="214" y="216" width="42" height="42" rx="5" style="fill-opacity:0.48"/></g><text class="t-val" x="235.0" y="241.0" text-anchor="middle">2</text><g class="mark"><title>after sat, logit of sat: 0</title><rect class="cell" x="260" y="216" width="42" height="42" rx="5" style="fill-opacity:0.08"/></g><text class="t-val" x="281.0" y="241.0" text-anchor="middle">0</text><rect class="box-on" x="120" y="76" width="46" height="184" rx="6" style="fill:none"/><text class="t-tick" x="212.0" y="286.0" text-anchor="middle">the "the" column = logits after "the"</text><text class="t-note" x="470.0" y="66.0" text-anchor="start">softmax of that column</text><text class="t-tick" x="500.0" y="103.0" text-anchor="end">the</text><g class="mark"><title>P(the | the) = 0.083</title><rect class="s1" x="510" y="90" width="16.6" height="20" rx="3"/></g><text class="t-val" x="534.6" y="105.0" text-anchor="start">0.083</text><text class="t-tick" x="500.0" y="149.0" text-anchor="end">cat</text><g class="mark"><title>P(cat | the) = 0.610</title><rect class="s1" x="510" y="136" width="122.0" height="20" rx="3"/></g><text class="t-val" x="640.0" y="151.0" text-anchor="start">0.610</text><text class="t-tick" x="500.0" y="195.0" text-anchor="end">dog</text><g class="mark"><title>P(dog | the) = 0.225</title><rect class="s1" x="510" y="182" width="45.0" height="20" rx="3"/></g><text class="t-val" x="563.0" y="197.0" text-anchor="start">0.225</text><text class="t-tick" x="500.0" y="241.0" text-anchor="end">sat</text><g class="mark"><title>P(sat | the) = 0.083</title><rect class="s1" x="510" y="228" width="16.6" height="20" rx="3"/></g><text class="t-val" x="534.6" y="243.0" text-anchor="start">0.083</text><text class="t-tick" x="470.0" y="286.0" text-anchor="start">probabilities of the next token</text></svg><figcaption>The toy zero-layer model is one 4 by 4 table, W_U W_E. Each column is a current token and lists the scores of every possible next token. The softmax of the "the" column gives the probabilities after "the": cat 0.610, dog 0.225, and 0.083 for the other two.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 352" role="img" aria-label="For each of seven tokens, the three next tokens the direct path of attn-only-1l scores highest: Barack to Obama, Hussein, -lung; United to States, Nations, Kingdom; New to Zealand, York, Yorker; Hong to Kong, -wei, -chen; Mr to Corbyn, -unal, Modi; according to to, specific, logger; Los to Angeles, -artan, Santos."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">attn-only-1l: the top 3 rows of W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan> for a few tokens</text><text class="t-tick" x="24.0" y="44.0" text-anchor="start">no context at all: just "this token, then which token?"  (a leading dash marks a piece glued to the word before)</text><rect class="box-1" x="24.0" y="66.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="84.0" y="85.5" text-anchor="middle">Barack</text><line class="edge" x1="150.0" y1="81.0" x2="196.0" y2="81.0" marker-end="url(#ah)"/><rect class="box-3" x="204.0" y="66.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="264.0" y="85.5" text-anchor="middle">Obama</text><rect class="box" x="334.0" y="66.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="394.0" y="85.5" text-anchor="middle">Hussein</text><rect class="box" x="464.0" y="66.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="85.5" text-anchor="middle">-lung</text><text class="t-muted" x="604.0" y="86.0" text-anchor="start">itself: rank 33</text><rect class="box-1" x="24.0" y="106.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="84.0" y="125.5" text-anchor="middle">United</text><line class="edge" x1="150.0" y1="121.0" x2="196.0" y2="121.0" marker-end="url(#ah)"/><rect class="box-3" x="204.0" y="106.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="264.0" y="125.5" text-anchor="middle">States</text><rect class="box" x="334.0" y="106.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="394.0" y="125.5" text-anchor="middle">Nations</text><rect class="box" x="464.0" y="106.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="125.5" text-anchor="middle">Kingdom</text><text class="t-muted" x="604.0" y="126.0" text-anchor="start">itself: rank 2,623</text><rect class="box-1" x="24.0" y="146.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="84.0" y="165.5" text-anchor="middle">New</text><line class="edge" x1="150.0" y1="161.0" x2="196.0" y2="161.0" marker-end="url(#ah)"/><rect class="box-3" x="204.0" y="146.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="264.0" y="165.5" text-anchor="middle">Zealand</text><rect class="box" x="334.0" y="146.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="394.0" y="165.5" text-anchor="middle">York</text><rect class="box" x="464.0" y="146.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="165.5" text-anchor="middle">Yorker</text><text class="t-muted" x="604.0" y="166.0" text-anchor="start">itself: rank 33,197</text><rect class="box-1" x="24.0" y="186.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="84.0" y="205.5" text-anchor="middle">Hong</text><line class="edge" x1="150.0" y1="201.0" x2="196.0" y2="201.0" marker-end="url(#ah)"/><rect class="box-3" x="204.0" y="186.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="264.0" y="205.5" text-anchor="middle">Kong</text><rect class="box" x="334.0" y="186.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="394.0" y="205.5" text-anchor="middle">-wei</text><rect class="box" x="464.0" y="186.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="205.5" text-anchor="middle">-chen</text><text class="t-muted" x="604.0" y="206.0" text-anchor="start">itself: rank 2,794</text><rect class="box-1" x="24.0" y="226.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="84.0" y="245.5" text-anchor="middle">Mr</text><line class="edge" x1="150.0" y1="241.0" x2="196.0" y2="241.0" marker-end="url(#ah)"/><rect class="box-3" x="204.0" y="226.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="264.0" y="245.5" text-anchor="middle">Corbyn</text><rect class="box" x="334.0" y="226.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="394.0" y="245.5" text-anchor="middle">-unal</text><rect class="box" x="464.0" y="226.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="245.5" text-anchor="middle">Modi</text><text class="t-muted" x="604.0" y="246.0" text-anchor="start">itself: rank 9,452</text><rect class="box-1" x="24.0" y="266.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="84.0" y="285.5" text-anchor="middle">according</text><line class="edge" x1="150.0" y1="281.0" x2="196.0" y2="281.0" marker-end="url(#ah)"/><rect class="box-3" x="204.0" y="266.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="264.0" y="285.5" text-anchor="middle">to</text><rect class="box" x="334.0" y="266.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="394.0" y="285.5" text-anchor="middle">specific</text><rect class="box" x="464.0" y="266.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="285.5" text-anchor="middle">logger</text><text class="t-muted" x="604.0" y="286.0" text-anchor="start">itself: rank 620</text><rect class="box-1" x="24.0" y="306.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="84.0" y="325.5" text-anchor="middle">Los</text><line class="edge" x1="150.0" y1="321.0" x2="196.0" y2="321.0" marker-end="url(#ah)"/><rect class="box-3" x="204.0" y="306.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="264.0" y="325.5" text-anchor="middle">Angeles</text><rect class="box" x="334.0" y="306.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="394.0" y="325.5" text-anchor="middle">-artan</text><rect class="box" x="464.0" y="306.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="524.0" y="325.5" text-anchor="middle">Santos</text><text class="t-muted" x="604.0" y="326.0" text-anchor="start">itself: rank 15,214</text></svg><figcaption>The direct path of attn-only-1l, read from two weight matrices. After "Barack" it predicts "Obama", after "United" it predicts "States", after "Hong" "Kong", after "according" "to", after "Los" "Angeles". These are bigrams. The token itself is never the top choice.</figcaption></figure>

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

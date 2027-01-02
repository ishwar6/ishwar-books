---
title: "Which Path Said Tea?"
description: "A real model predicts " tea". We split that one score into twelve paths and find two strong reasons: a common phrase, and a head that looked back."
part: 3.2
covers: "The Path Expansion Trick, Splitting Attention Head terms into Query-Key and Output-Value Circuits"
date: 2026-10-17
tags: [interpretability, transformers, path-expansion, circuits, attention]
---

*"I like green tea, so I drink green"*. Our one-layer model, `attn-only-1l`, says " tea" with probability 0.897. Why?

There could be two reasons. "Green tea" is a common phrase. And " tea" stood in the text a moment ago. A person can only guess which reason weighs more. Here we can measure it.

The tool is the [path expansion](part-3-paths-through-the-model.md). It writes the model as a sum. One **direct path** $$W_{\mathrm{U}} W_{\mathrm{E}}$$ goes from the present word straight to the output. One path $$A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$ goes through each head $$h$$. In a head's path, the pattern $$A^h$$ says which words are read. The table $$W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$, the head's OV circuit, says what reading each word does to the scores.

## The paths of the real model

At the last position, the one that predicts " tea", we computed every path term over all 48,262 logits. Each head term is computed in tokens, as the formula says: the pattern of the head times the token columns of its OV table.

```python
terms['direct path (token)'] = (E[i] / sf[i]) @ W_U                                     # Id ⊗ W_U W_E
for h in range(8):
    terms[f'head 0.{h} (tokens)'] = (A[h, i] @ (E / s1[:, None]) @ OV[h] / sf[i]) @ W_U   # A^h ⊗ W_U W_OV^h W_E
```

```text
== 2. EXPAND THE PRODUCT: A SUM OF END-TO-END PATHS (logits at the last position, " green")
  12 terms: the direct path, 8 head terms (the paper's 9 terms), and 3 parts the paper leaves out
  |sum of the terms - model logits| max over all 48,262 logits = 2.1e-05
  term                        adds to logit of tea   tokens it pushes up most
  direct path (token)                       +5.501   ['ery', 'houses', 'belt', 'wich']
  head 0.0 (tokens)                         +1.321   [' moderation', 'avour', 'mented', ' replen']
  head 0.1 (tokens)                         -1.466   ['ated', 'ided', 'rices', 'istant']
  head 0.2 (tokens)                         +1.545   [' moderation', ' wouldn', ' gotta', '))))']
  head 0.3 (tokens)                         +5.465   [' tea', ' Tea', ' teac', ' brew']
  head 0.4 (tokens)                         +0.012   ['\n\n\n       ', '\n\n\n\n', '\n    ', '\n\n        ']
  head 0.5 (tokens)                         +1.146   ['MENT', 'MENTS', 'vent', ' WARRANTIES']
  head 0.6 (tokens)                         +0.317   [')],', '”).', ']),', '”)']
  head 0.7 (tokens)                         +3.353   [' vinegar', ' snacks', ' cigarettes', ' candles']
  direct path (position)                    +0.653   [' yang', '”),', '?”', '”).']
  heads (positions)                         -1.215   ['aliana', 'gmail', 'visors', 'vironments']
  biases b_O and b_U                        +3.495   [',', '.', ' and', ' in']
  sum                                      +20.128   (model logit of " tea": 20.128)
```

<figure class="fig"><svg viewBox="0 0 760 412" role="img" aria-label="Diverging bars: how much each path term of attn-only-1l adds to the logit of tea at the last position: direct path +5.501, head 0.0 +1.321, head 0.1 -1.466, head 0.2 +1.545, head 0.3 +5.465, head 0.4 +0.012, head 0.5 +1.146, head 0.6 +0.317, head 0.7 +3.353, position, direct +0.653, position, via heads -1.215, biases +3.495. They add up to 20.128, the model logit."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">attn-only-1l at the last "green": how much each path adds to the logit of "tea"</text><text class="t-muted" x="24.0" y="48.0" text-anchor="start">the first 9 rows are the paper's terms; the last 3 are parts the paper leaves out</text><line class="axis" x1="444.0" y1="62.0" x2="444.0" y2="378.0"/><text class="t-tick t-strong" x="204.0" y="83.0" text-anchor="end">direct path</text><g class="mark"><title>direct path: +5.501</title><rect class="s1" x="444.0" y="70.0" width="210.9" height="17.0" rx="3"/></g><text class="t-val" x="660.9" y="83.0" text-anchor="start">+5.501</text><text class="t-tick" x="204.0" y="109.0" text-anchor="end">head 0.0</text><g class="mark"><title>head 0.0: +1.321</title><rect class="s1" x="444.0" y="96.0" width="50.6" height="17.0" rx="3"/></g><text class="t-val" x="500.6" y="109.0" text-anchor="start">+1.321</text><text class="t-tick" x="204.0" y="135.0" text-anchor="end">head 0.1</text><g class="mark"><title>head 0.1: -1.466</title><rect class="s2" x="387.8" y="122.0" width="56.2" height="17.0" rx="3"/></g><text class="t-val" x="381.8" y="135.0" text-anchor="end">-1.466</text><text class="t-tick" x="204.0" y="161.0" text-anchor="end">head 0.2</text><g class="mark"><title>head 0.2: +1.545</title><rect class="s1" x="444.0" y="148.0" width="59.2" height="17.0" rx="3"/></g><text class="t-val" x="509.2" y="161.0" text-anchor="start">+1.545</text><text class="t-tick t-strong" x="204.0" y="187.0" text-anchor="end">head 0.3</text><g class="mark"><title>head 0.3: +5.465</title><rect class="s1" x="444.0" y="174.0" width="209.5" height="17.0" rx="3"/></g><text class="t-val" x="659.5" y="187.0" text-anchor="start">+5.465</text><text class="t-tick" x="204.0" y="213.0" text-anchor="end">head 0.4</text><g class="mark"><title>head 0.4: +0.012</title><rect class="s1" x="444.0" y="200.0" width="2.0" height="17.0" rx="3"/></g><text class="t-val" x="452.0" y="213.0" text-anchor="start">+0.012</text><text class="t-tick" x="204.0" y="239.0" text-anchor="end">head 0.5</text><g class="mark"><title>head 0.5: +1.146</title><rect class="s1" x="444.0" y="226.0" width="43.9" height="17.0" rx="3"/></g><text class="t-val" x="493.9" y="239.0" text-anchor="start">+1.146</text><text class="t-tick" x="204.0" y="265.0" text-anchor="end">head 0.6</text><g class="mark"><title>head 0.6: +0.317</title><rect class="s1" x="444.0" y="252.0" width="12.2" height="17.0" rx="3"/></g><text class="t-val" x="462.2" y="265.0" text-anchor="start">+0.317</text><text class="t-tick" x="204.0" y="291.0" text-anchor="end">head 0.7</text><g class="mark"><title>head 0.7: +3.353</title><rect class="s1" x="444.0" y="278.0" width="128.5" height="17.0" rx="3"/></g><text class="t-val" x="578.5" y="291.0" text-anchor="start">+3.353</text><text class="t-tick" x="204.0" y="317.0" text-anchor="end">position, direct</text><g class="mark"><title>position, direct: +0.653</title><rect class="s1" x="444.0" y="304.0" width="25.0" height="17.0" rx="3"/></g><text class="t-val" x="475.0" y="317.0" text-anchor="start">+0.653</text><text class="t-tick" x="204.0" y="343.0" text-anchor="end">position, via heads</text><g class="mark"><title>position, via heads: -1.215</title><rect class="s2" x="397.4" y="330.0" width="46.6" height="17.0" rx="3"/></g><text class="t-val" x="391.4" y="343.0" text-anchor="end">-1.215</text><text class="t-tick" x="204.0" y="369.0" text-anchor="end">biases</text><g class="mark"><title>biases: +3.495</title><rect class="s1" x="444.0" y="356.0" width="134.0" height="17.0" rx="3"/></g><text class="t-val" x="584.0" y="369.0" text-anchor="start">+3.495</text><text class="t-note" x="24.0" y="396.0" text-anchor="start">sum of all 12 rows = the model's logit of "tea", 20.128</text></svg><figcaption>How much each path of attn-only-1l adds to the logit of "tea" at the last "green". The direct path adds +5.501 and head 0.3 adds +5.465; head 0.7 adds +3.353 and the biases +3.495; head 0.1 takes away 1.466. The first nine rows are the paper's terms, and all twelve add up to 20.128, the model's real logit.</figcaption></figure>

The twelve terms add up to the model's logits. The largest error over all 48,262 logits is 0.000021. So the expansion is not an approximation. It is the model, written another way.

Now the table can be read. Two paths carry most of the vote for " tea". The **direct path** adds +5.501, and **head 0.3** adds +5.465. Head 0.7 adds +3.353, and head 0.1 votes against with −1.466. The other heads add a little.

The last three rows are parts that the paper leaves out of its equations: the position embedding and the biases. They bring in no information of the kind "this word was in the text". One of them is not fully blind to the words, though. The row "heads (positions)" uses the attention patterns, and these do depend on the words.

### The direct path {§The Path Expansion Trick}

> [!PAPER] · The Path Expansion Trick
> [![The direct path term Id ⊗ W_U W_E also occurred in the zero-layer transformer; it doesn't move information between positions, so it can only contribute to bigram statistics and fills gaps other terms don't handle](/img/papers/circuits/p3-direct.png)](/img/papers/circuits/p3-direct.png)
>
> **What it says:** the direct path term, $$\text{Id}\otimes W_{\mathrm{U}} W_{\mathrm{E}}$$, "also occurred when we looked at the zero-layer transformer". "Because it doesn't move information between positions", "the only thing it can contribute to is the bigram statistics". It will "fill in missing gaps that other terms don't handle".
>
> **What it means:**
>
> The $$\text{Id}$$ on the left of $$\otimes$$ says it all. The direct path at position $$i$$ only sees the token at position $$i$$. It is [the zero-layer model](circuits-zero-layers-a-table-of-word-pairs.md), still sitting inside the one-layer model.
>
> A path that sees one token can only store "after this token, that token is likely". So it can only hold bigrams. And because the heads also predict some bigrams, the direct path does not hold the full bigram table. It holds what is left: the bigrams that the heads do not already cover.
>
> This is how the terms share work. No term is told what to do. Training shapes all of them together, and each one ends up with the part of the job that suits its shape.

Look at the top tokens of the direct path at the last " green": "ery", "houses", "belt" and "wich". These pieces complete "greenery", "greenhouses", "greenbelt" and "Greenwich". That is bigram knowledge in its purest form: it only needs the current token.

But the direct path also adds +5.501 to " tea". "Green tea" is a common phrase, so " tea" after " green" is a good bigram too. Head 0.3 adds a second, separate reason of the same size: "tea" appeared earlier in this text. Other heads and the biases add smaller votes.

### The head terms {§Splitting Attention Head terms into Query-Key and Output-Value Circuits}

The paper then starts from one head term and asks what it means.

> [!PAPER] · Splitting Attention Head terms into Query-Key and Output-Value Circuits
> [![For each attention head h we have a term A^h ⊗ (W_U W_OV^h W_E) where A^h = softmax(t^T W_E^T W_QK^h W_E t); how can we map these terms to model behavior, and why these particular products of matrices](/img/papers/circuits/p3-head-term.png)](/img/papers/circuits/p3-head-term.png)
>
> **What it says:** "For each attention head $$h$$ we have a term $$A^h\otimes(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})$$ where $$A^h=\text{softmax}(t^\top\cdot W_{\mathrm{E}}^\top W_{\mathrm{QK}}^h W_{\mathrm{E}}\cdot t)$$." Then two questions: "How can we map these terms to model behavior?" and "why do we get these particular products of matrices on our equations?"
>
> **What it means:**
>
> The head term has two halves, and each half comes from a chain of matrices. Both chains begin with $$W_{\mathrm{E}}$$, because both begin at tokens. The OV chain ends with $$W_{\mathrm{U}}$$, because it ends at logits. The QK chain ends with a token on each side, because a score compares two tokens.
>
> That is the answer to "why these products". Each product is a path traced through the model, from where the information enters to where it is used. The two tables have names: [the QK circuit and the OV circuit](circuits-qk-and-ov-read-as-words.md).
>
> The first question, about behaviour, gets its answer with [skip-trigrams](part-4-one-layer-models.md). Here we do one smaller step: we take one real head term apart into its tokens.

What does $$A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$ do at one position $$i$$? Apply it to the prompt $$t$$, and read row $$i$$. The result is a sum over the source positions $$j$$:

$$
\big[(A^h\otimes W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})\,t\big]_i=\sum_{j\le i}A^h_{ij}\,\big(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}\big)\,t_j
$$

Read it left to right. The head term at position $$i$$ is a weighted sum. Each source position $$j$$ gives one column of the OV table: the column of its own token $$t_j$$. The weight of that column is $$A^h_{ij}$$, how much position $$i$$ reads position $$j$$.

A tiny case: a position reads two tokens, a and b, with weights 0.5 and 0.5. Then its head term is half of column a plus half of column b. Here is the real head 0.3 at the last " green", for the logit of " tea":

```text
== 3. ONE HEAD TERM IN TOKENS: A^h (x) W_U W_OV^h W_E (head 0.3, destination = last " green")
  each source token j adds  A[last, j] x (column t_j of the OV circuit)  to the logits; its effect on " tea":
    j=0 '<|BOS|>'  weight 0.366 x column value  -0.456 = -0.167
    j=1 'I'        weight 0.003 x column value  +3.673 = +0.011
    j=2 ' like'    weight 0.001 x column value  -6.281 = -0.008
    j=3 ' green'   weight 0.013 x column value  +6.110 = +0.077
    j=4 ' tea'     weight 0.370 x column value +12.150 = +4.497
    j=5 ','        weight 0.087 x column value  +0.040 = +0.003
    j=6 ' so'      weight 0.001 x column value  +2.496 = +0.001
    j=7 ' I'       weight 0.002 x column value  +1.022 = +0.002
    j=8 ' drink'   weight 0.147 x column value  +6.649 = +0.979
    j=9 ' green'   weight 0.011 x column value  +6.281 = +0.070
  sum = +5.465  (term "head 0.3 (tokens)" above: +5.465)
```

<figure class="fig"><svg viewBox="0 0 760 364" role="img" aria-label="A table for head 0.3 at the last position. For each of the 10 source tokens: the attention weight, the value of its OV column in the row for tea, and their product. Tea has weight 0.370 and column value +12.15, so it adds +4.497. Drink adds +0.979, BOS -0.167, the rest almost nothing. The total is +5.465."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Head 0.3 at the last "green": weight × OV column value = what each source adds to "tea"</text><text class="t-note" x="24.0" y="56.0" text-anchor="start">source token</text><text class="t-note" x="170.0" y="56.0" text-anchor="start">weight A</text><text class="t-note" x="290.0" y="56.0" text-anchor="start">OV column, tea row</text><text class="t-note" x="450.0" y="56.0" text-anchor="start">adds to "tea"</text><text class="t-tick" x="24.0" y="85.0" text-anchor="start">BOS  (j=0)</text><rect class="cell" x="170" y="72" width="36.6" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="212.6" y="85.0" text-anchor="start">0.366</text><text class="t-val" x="290.0" y="85.0" text-anchor="start">-0.46</text><rect class="s2" x="450" y="72" width="8.5" height="17" rx="3"/><text class="t-val" x="464.5" y="85.0" text-anchor="start">-0.167</text><text class="t-tick" x="24.0" y="111.0" text-anchor="start">I  (j=1)</text><rect class="cell" x="170" y="98" width="2.0" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="178.0" y="111.0" text-anchor="start">0.003</text><text class="t-val" x="290.0" y="111.0" text-anchor="start">+3.67</text><rect class="s1" x="450" y="98" width="2.0" height="17" rx="3"/><text class="t-val" x="458.0" y="111.0" text-anchor="start">+0.011</text><text class="t-tick" x="24.0" y="137.0" text-anchor="start">like  (j=2)</text><rect class="cell" x="170" y="124" width="2.0" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="178.0" y="137.0" text-anchor="start">0.001</text><text class="t-val" x="290.0" y="137.0" text-anchor="start">-6.28</text><rect class="s2" x="450" y="124" width="2.0" height="17" rx="3"/><text class="t-val" x="458.0" y="137.0" text-anchor="start">-0.008</text><text class="t-tick" x="24.0" y="163.0" text-anchor="start">green  (j=3)</text><rect class="cell" x="170" y="150" width="2.0" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="178.0" y="163.0" text-anchor="start">0.013</text><text class="t-val" x="290.0" y="163.0" text-anchor="start">+6.11</text><rect class="s1" x="450" y="150" width="3.9" height="17" rx="3"/><text class="t-val" x="459.9" y="163.0" text-anchor="start">+0.077</text><text class="t-tick t-strong" x="24.0" y="189.0" text-anchor="start">tea  (j=4)</text><rect class="cell" x="170" y="176" width="37.0" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="213.0" y="189.0" text-anchor="start">0.370</text><text class="t-val" x="290.0" y="189.0" text-anchor="start">+12.15</text><rect class="s1" x="450" y="176" width="230.0" height="17" rx="3"/><text class="t-val" x="686.0" y="189.0" text-anchor="start">+4.497</text><text class="t-tick" x="24.0" y="215.0" text-anchor="start">,  (j=5)</text><rect class="cell" x="170" y="202" width="8.7" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="184.7" y="215.0" text-anchor="start">0.087</text><text class="t-val" x="290.0" y="215.0" text-anchor="start">+0.04</text><rect class="s1" x="450" y="202" width="2.0" height="17" rx="3"/><text class="t-val" x="458.0" y="215.0" text-anchor="start">+0.003</text><text class="t-tick" x="24.0" y="241.0" text-anchor="start">so  (j=6)</text><rect class="cell" x="170" y="228" width="2.0" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="178.0" y="241.0" text-anchor="start">0.001</text><text class="t-val" x="290.0" y="241.0" text-anchor="start">+2.50</text><rect class="s1" x="450" y="228" width="2.0" height="17" rx="3"/><text class="t-val" x="458.0" y="241.0" text-anchor="start">+0.001</text><text class="t-tick" x="24.0" y="267.0" text-anchor="start">I  (j=7)</text><rect class="cell" x="170" y="254" width="2.0" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="178.0" y="267.0" text-anchor="start">0.002</text><text class="t-val" x="290.0" y="267.0" text-anchor="start">+1.02</text><rect class="s1" x="450" y="254" width="2.0" height="17" rx="3"/><text class="t-val" x="458.0" y="267.0" text-anchor="start">+0.002</text><text class="t-tick" x="24.0" y="293.0" text-anchor="start">drink  (j=8)</text><rect class="cell" x="170" y="280" width="14.7" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="190.7" y="293.0" text-anchor="start">0.147</text><text class="t-val" x="290.0" y="293.0" text-anchor="start">+6.65</text><rect class="s1" x="450" y="280" width="50.1" height="17" rx="3"/><text class="t-val" x="506.1" y="293.0" text-anchor="start">+0.979</text><text class="t-tick" x="24.0" y="319.0" text-anchor="start">green  (j=9)</text><rect class="cell" x="170" y="306" width="2.0" height="17" rx="3" style="fill-opacity:0.7"/><text class="t-val" x="178.0" y="319.0" text-anchor="start">0.011</text><text class="t-val" x="290.0" y="319.0" text-anchor="start">+6.28</text><rect class="s1" x="450" y="306" width="3.6" height="17" rx="3"/><text class="t-val" x="459.6" y="319.0" text-anchor="start">+0.070</text><text class="t-note" x="24.0" y="350.0" text-anchor="start">sum +5.465: the head 0.3 term of the expansion. Almost all of it comes from "tea" itself.</text></svg><figcaption>Head 0.3 at the last "green", taken apart by source token. For each token: the attention weight, the value of that token's OV column in the row for "tea", and their product. "Tea" has weight 0.370 and column value +12.15, so it adds +4.497. "Drink" adds +0.979 and BOS takes away 0.167. The total, +5.465, is the head 0.3 term.</figcaption></figure>

Most of the head's vote, 82%, comes from one source: " tea" at position 4. " drink" gives most of the rest. Its column has the value +12.15 in the row for " tea", the largest of all ten sources. This is copying: reading " tea" pushes up " tea". The weight 0.370 decides how much of that column arrives.

The two rows for " green" have different column values, +6.110 and +6.281. The token is the same, but the layer-norm scales of the two positions differ a little, because their position embeddings differ. Our columns include the scales. In the paper's equations, which leave out layer norm, the two columns are equal.

### Where and what, once more

The paper then explains why the two halves of the head term can be thought about apart.

> [!PAPER] · Splitting Attention Head terms into Query-Key and Output-Value Circuits
> [![The attention pattern is a function of both the source and destination token, but once a destination token has decided how much to attend to a source token, the effect on the output is solely a function of that source token](/img/papers/circuits/p3-separable.png)](/img/papers/circuits/p3-separable.png)
>
> **What it says:** the attention pattern depends on both the source and the destination token. But once the weight is set, the effect on the output "is solely a function of that source token". If several destinations read the same source by the same amount, "the source token will have the same effect on the logits". A footnote adds that, technically, the pattern depends on "all possible source tokens from the start to the destination token", because the softmax normalises.
>
> **What it means:**
>
> Think of a radio. The volume knob depends on who is listening and what they want. But the song on the station does not depend on the listener. Two people with the knob at the same level hear exactly the same song.
>
> In the head, the knob is the weight $$A^h_{ij}$$, and the song is the OV column of the source token. Look at the formula: the column $$(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}})\,t_j$$ contains only $$t_j$$. Nothing about position $$i$$ enters it. Only the weight knows about the destination.
>
> The footnote is a fair warning. The weight on one source is not decided by that source alone. The softmax divides by a sum over all sources, so a change anywhere in the row moves every weight. We test this next.

We changed one token of the prompt, " drink", to " want", and looked at the last row of head 0.3 again:

```text
== 5. ONE ROW OF THE PATTERN DEPENDS ON EVERY SOURCE TOKEN (softmax), head 0.3, last row
  before: "I like green tea, so I drink green"   weight on " tea" 0.370, on BOS 0.366, on token 8 ' drink' 0.147
  after : "I like green tea, so I want green"   weight on " tea" 0.434, on BOS 0.429, on token 8 ' want' 0.000
  the raw score of " tea" is the same in both runs: 2.929 and 2.929
```

<figure class="fig"><svg viewBox="0 0 780 278" role="img" aria-label="Two rows of attention weights of head 0.3 from the last token. Before: BOS 0.37, tea 0.37, drink 0.15, comma 0.09, the rest near zero. After drink is replaced by want: BOS 0.43, tea 0.43, want 0.00. The scores of tea and BOS are unchanged, but their weights grow because the softmax divides by a smaller total."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Head 0.3, last row of the pattern: change one source token, every weight moves</text><text class="t-note" x="24.0" y="90.0" text-anchor="start">before</text><text class="t-tick" x="140.0" y="64.0" text-anchor="middle">BOS</text><g class="mark"><title>BOS: 0.366</title><rect class="cell" x="110.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.366"/></g><text class="t-cell" x="140.0" y="94.0" text-anchor="middle">0.37</text><text class="t-tick" x="206.0" y="64.0" text-anchor="middle">I</text><g class="mark"><title>I: 0.003</title><rect class="cell" x="176.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="206.0" y="94.0" text-anchor="middle">0.00</text><text class="t-tick" x="272.0" y="64.0" text-anchor="middle">like</text><g class="mark"><title>like: 0.001</title><rect class="cell" x="242.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="272.0" y="94.0" text-anchor="middle">0.00</text><text class="t-tick" x="338.0" y="64.0" text-anchor="middle">green</text><g class="mark"><title>green: 0.013</title><rect class="cell" x="308.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="338.0" y="94.0" text-anchor="middle">0.01</text><text class="t-tick" x="404.0" y="64.0" text-anchor="middle">tea</text><g class="mark"><title>tea: 0.370</title><rect class="cell" x="374.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.370"/></g><text class="t-cell" x="404.0" y="94.0" text-anchor="middle">0.37</text><text class="t-tick" x="470.0" y="64.0" text-anchor="middle">,</text><g class="mark"><title>,: 0.087</title><rect class="cell" x="440.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.087"/></g><text class="t-cell" x="470.0" y="94.0" text-anchor="middle">0.09</text><text class="t-tick" x="536.0" y="64.0" text-anchor="middle">so</text><g class="mark"><title>so: 0.001</title><rect class="cell" x="506.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="536.0" y="94.0" text-anchor="middle">0.00</text><text class="t-tick" x="602.0" y="64.0" text-anchor="middle">I</text><g class="mark"><title>I: 0.002</title><rect class="cell" x="572.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="602.0" y="94.0" text-anchor="middle">0.00</text><text class="t-tick t-strong" x="668.0" y="64.0" text-anchor="middle">drink</text><g class="mark"><title>drink: 0.147</title><rect class="cell" x="638.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.147"/></g><text class="t-cell" x="668.0" y="94.0" text-anchor="middle">0.15</text><text class="t-tick" x="734.0" y="64.0" text-anchor="middle">green</text><g class="mark"><title>green: 0.011</title><rect class="cell" x="704.0" y="72" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="734.0" y="94.0" text-anchor="middle">0.01</text><text class="t-note" x="24.0" y="182.0" text-anchor="start">after</text><text class="t-tick" x="140.0" y="156.0" text-anchor="middle">BOS</text><g class="mark"><title>BOS: 0.429</title><rect class="cell" x="110.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.429"/></g><text class="t-cell" x="140.0" y="186.0" text-anchor="middle">0.43</text><text class="t-tick" x="206.0" y="156.0" text-anchor="middle">I</text><g class="mark"><title>I: 0.003</title><rect class="cell" x="176.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="206.0" y="186.0" text-anchor="middle">0.00</text><text class="t-tick" x="272.0" y="156.0" text-anchor="middle">like</text><g class="mark"><title>like: 0.001</title><rect class="cell" x="242.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="272.0" y="186.0" text-anchor="middle">0.00</text><text class="t-tick" x="338.0" y="156.0" text-anchor="middle">green</text><g class="mark"><title>green: 0.015</title><rect class="cell" x="308.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="338.0" y="186.0" text-anchor="middle">0.01</text><text class="t-tick" x="404.0" y="156.0" text-anchor="middle">tea</text><g class="mark"><title>tea: 0.434</title><rect class="cell" x="374.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.434"/></g><text class="t-cell" x="404.0" y="186.0" text-anchor="middle">0.43</text><text class="t-tick" x="470.0" y="156.0" text-anchor="middle">,</text><g class="mark"><title>,: 0.102</title><rect class="cell" x="440.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.102"/></g><text class="t-cell" x="470.0" y="186.0" text-anchor="middle">0.10</text><text class="t-tick" x="536.0" y="156.0" text-anchor="middle">so</text><g class="mark"><title>so: 0.001</title><rect class="cell" x="506.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="536.0" y="186.0" text-anchor="middle">0.00</text><text class="t-tick" x="602.0" y="156.0" text-anchor="middle">I</text><g class="mark"><title>I: 0.002</title><rect class="cell" x="572.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="602.0" y="186.0" text-anchor="middle">0.00</text><text class="t-tick t-strong" x="668.0" y="156.0" text-anchor="middle">want</text><g class="mark"><title>want: 0.000</title><rect class="cell" x="638.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="668.0" y="186.0" text-anchor="middle">0.00</text><text class="t-tick" x="734.0" y="156.0" text-anchor="middle">green</text><g class="mark"><title>green: 0.013</title><rect class="cell" x="704.0" y="164" width="60" height="34" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="734.0" y="186.0" text-anchor="middle">0.01</text><text class="t-muted" x="24.0" y="246.0" text-anchor="start">Only "drink" became "want", and the head now ignores it. The scores of "tea" and BOS did not change,</text><text class="t-muted" x="24.0" y="264.0" text-anchor="start">but the softmax shares out the freed weight: "tea" goes from 0.37 to 0.43.</text></svg><figcaption>The last row of head 0.3's pattern, before and after one token changes. Before, BOS and "tea" each get about 0.37 and "drink" gets 0.15. After "drink" becomes "want", the head gives "want" no weight, and BOS and "tea" rise to 0.43 each. The score of "tea" did not change, but the softmax shares out the weight that "want" left free.</figcaption></figure>

The score between the last " green" and " tea" did not change: 2.929 in both runs. Only the token at position 8 changed. Yet the weight on " tea" rose from 0.370 to 0.434. The new token " want" took no weight, and the softmax gave its share to the others. This is what the footnote means: the QK circuit gives each pair a score, but the weight of a pair depends on the whole row.

> [!TAKEAWAYS]
> - The twelve terms add up to the real score of " tea", 20.128.
> - Two paths carry most of it. The direct path adds 5.501, and head 0.3 adds 5.465.
> - The direct path sees one word only. After " green" it also pushes up "ery", "houses" and "wich".
> - A head's vote is **weight times column**. Reading " tea" gave $$0.370\times12.15$$, about 4.5.
> - One weight depends on the whole row. Changing " drink" to " want" raised the weight of " tea" from 0.370 to 0.434.

## Check yourself

<details>
<summary>Head 0.1 gives −1.466 to " tea". Is the head broken?</summary>

Not for that reason. Each head pushes many words up and down for all kinds of texts. Only the sum has to be right.

</details>

<details>
<summary>Why did the weight of " tea" rise when another word changed?</summary>

The softmax shares out a total of 1. The new word took almost nothing, so its share went to the others. The score of " tea" itself stayed at 2.929.

</details>

<details>
<summary>What would be left of the model if all heads gave nothing?</summary>

The direct path, the position part and the biases. Word by word, it would be a table of word pairs.

</details>

**Try it yourself.** From the table of head 0.3, suppose the weight on " tea" were 0.5 in place of 0.370, and all else stayed the same. How much would this one source add? ($$0.5\times12.15=6.075$$.)

Next: the paths are simple, except for one piece, the pattern. So [let us freeze it](circuits-freeze-the-attention.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Splitting Attention Head terms into Query-Key and Output-Value Circuits" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)


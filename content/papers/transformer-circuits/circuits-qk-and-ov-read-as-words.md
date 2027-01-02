---
title: "Two Circuits You Can Read in Words"
description: "Ask the weights of one head two questions: standing on this word, what do you look for, and what do you say once you find it? It answers with place names, names of people and tea."
part: 2.4
covers: "Splitting Attention Head terms into Query-Key and Output-Value Circuits"
date: 2026-10-12
tags: [interpretability, transformers, attention, qk-circuit, ov-circuit, circuits]
---

Stand on the word "in". What would you look for earlier in the text? One head of a small model looks for place names: Bulgaria, Cambodia. And once it has found one, it says that name again.

We did not watch it do this. We read it from its weights, with no text at all. This page shows how.

A head has two matrices that matter, and [the page before](circuits-two-matrices-are-the-whole-head.md) derives both. $$W_{\mathrm{QK}}$$ gives the score of a pair of positions: where to read. $$W_{\mathrm{OV}}$$ turns what was read into what is written. Both are 512 × 512 and work on the **residual stream**, the running vector of each token. Nobody can read that vector. But everybody can read words.

## From weights to tokens: the QK and OV circuits {§Splitting Attention Head terms into Query-Key and Output-Value Circuits}

> [!PAPER] · Splitting Attention Head terms into Query-Key and Output-Value Circuits
> [![The paper's figure of the OV circuit W_U W_O W_V W_E from a source token to the output, and the QK circuit W_E^T W_Q^T W_K W_E from the source and destination tokens to an attention score](/img/papers/circuits/p2-circuits-fig.png)](/img/papers/circuits/p2-circuits-fig.png)
>
> **What it says:** the **OV ("output-value") circuit**, $$W_{\mathrm{U}} W_{\mathrm{O}} W_{\mathrm{V}} W_{\mathrm{E}}$$, "determines how attending to a given token affects the logits". The **QK ("query-key") circuit**, $${W_{\mathrm{E}}}^{\top} {W_{\mathrm{Q}}}^{\top} W_{\mathrm{K}} W_{\mathrm{E}}$$, "controls which tokens the head prefers to attend to". Each one is a path through the model that starts and ends at tokens.
>
> **What it means:**
>
> So far $$W_{\mathrm{QK}}$$ and $$W_{\mathrm{OV}}$$ act on the 512-number stream, and a stream vector is hard to read. A token is easy to read. Attach the embedding at the start and the unembedding at the end, and both matrices become tables with a token on each side.
>
> The OV circuit answers one question: "if the head reads this token, which next tokens go up?" The QK circuit answers another: "standing on this token, which earlier tokens does the head want to read?"
>
> The paper defines them inside its study of the one-layer model. Here we only build them and read one head. The paper then reads them as [skip-trigrams](part-4-one-layer-models.md).

### The derivation

Take a one-layer model and ignore the position embedding for now, as the paper does. Then the stream that the head reads at position $$j$$ is just the token's embedding, $$x_j=W_{\mathrm{E}}\,t_j$$. Here $$t_j$$ is the one-hot vector of the token: all zeros, with a single 1 at its place.

**The QK circuit.** Put $$x_i=W_{\mathrm{E}} t_i$$ and $$x_j=W_{\mathrm{E}} t_j$$ into the score:

$$
\begin{aligned}
s_{ij}&=x_i^\top W_{\mathrm{QK}}\,x_j\\
&=(W_{\mathrm{E}} t_i)^\top W_{\mathrm{QK}}\,(W_{\mathrm{E}} t_j)\\
&=t_i^\top\big({W_{\mathrm{E}}}^{\top} W_{\mathrm{QK}} W_{\mathrm{E}}\big)\,t_j
\end{aligned}
$$

The matrix in the bracket is the QK circuit. It multiplies a 48,262 × 512 matrix, a 512 × 512 matrix and a 512 × 48,262 matrix, so its shape is 48,262 × 48,262. Multiplying by two one-hot vectors just picks one entry. So the entry in row $$a$$, column $$b$$ is the score that a destination token $$a$$ gives to a source token $$b$$. It is a table of "how much does token $$a$$ want to read token $$b$$".

**The OV circuit.** The head adds $$h(x)_i$$ to the stream, and in a one-layer model the stream goes straight to the unembedding. So the head's effect on the logits at position $$i$$ is $$W_{\mathrm{U}}\,h(x)_i$$. The formula of a head, for one position, is $$h(x)_i=\sum_j A_{ij}\,W_{\mathrm{OV}}\,x_j$$. So:

$$
\begin{aligned}
W_{\mathrm{U}} h(x)_i&=\sum_j A_{ij}\,W_{\mathrm{U}} W_{\mathrm{OV}}\,x_j\\
&=\sum_j A_{ij}\,\big(W_{\mathrm{U}} W_{\mathrm{OV}} W_{\mathrm{E}}\big)\,t_j
\end{aligned}
$$

The matrix in the bracket is the OV circuit, also $$48{,}262\times48{,}262$$. Column $$b$$ of it is a list of 48,262 logit changes. It answers: "if this head reads token $$b$$ with full weight, which next tokens does it push up?"

> [!DEFINITION] QK circuit and OV circuit
> The **QK circuit** $${W_{\mathrm{E}}}^{\top} W_{\mathrm{QK}} W_{\mathrm{E}}$$ is a table of attention scores, with one row per destination token and one column per source token. The **OV circuit** $$W_{\mathrm{U}} W_{\mathrm{OV}} W_{\mathrm{E}}$$ is a table of logit effects, with one column per source token and one row per output token. Together they describe one head of a one-layer model completely, apart from positions.

<figure class="fig"><svg viewBox="0 0 760 350" role="img" aria-label="Two path diagrams. QK circuit: a destination token goes through W_E and W_Q to a 64-number query, a source token goes through W_E and W_K to a 64-number key, and their dot product is one attention score. OV circuit: a source token goes through W_E, W_V, W_O and W_U to 48,262 logits. Each circuit is a 48,262 by 48,262 table."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">The two circuits of one head, as paths from tokens to tokens</text><text class="t-note" x="24.0" y="58.0" text-anchor="start">QK circuit  W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>ᵀ W<tspan baseline-shift="sub" style="font-size:72%">Q</tspan>ᵀ W<tspan baseline-shift="sub" style="font-size:72%">K</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>: how much a destination token wants to read a source token</text><rect class="box-1" x="24.0" y="72.0" width="116.0" height="32.0" rx="6"/><text class="t-tick" x="82.0" y="92.5" text-anchor="middle">destination</text><line class="edge" x1="144.0" y1="88.0" x2="164.0" y2="88.0" marker-end="url(#ah)"/><rect class="box" x="168.0" y="72.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="214.0" y="92.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><text class="t-muted" x="214.0" y="122.0" text-anchor="middle">512 × 48,262</text><line class="edge" x1="264.0" y1="88.0" x2="284.0" y2="88.0" marker-end="url(#ah)"/><rect class="box" x="288.0" y="72.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="334.0" y="92.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">Q</tspan></text><text class="t-muted" x="334.0" y="122.0" text-anchor="middle">64 × 512</text><line class="edge" x1="384.0" y1="88.0" x2="404.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-1" x="408.0" y="72.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="454.0" y="92.5" text-anchor="middle">query q</text><text class="t-muted" x="454.0" y="122.0" text-anchor="middle">64</text><rect class="box-1" x="24.0" y="140.0" width="116.0" height="32.0" rx="6"/><text class="t-tick" x="82.0" y="160.5" text-anchor="middle">source</text><line class="edge" x1="144.0" y1="156.0" x2="164.0" y2="156.0" marker-end="url(#ah)"/><rect class="box" x="168.0" y="140.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="214.0" y="160.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><text class="t-muted" x="214.0" y="190.0" text-anchor="middle">512 × 48,262</text><line class="edge" x1="264.0" y1="156.0" x2="284.0" y2="156.0" marker-end="url(#ah)"/><rect class="box" x="288.0" y="140.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="334.0" y="160.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">K</tspan></text><text class="t-muted" x="334.0" y="190.0" text-anchor="middle">64 × 512</text><line class="edge" x1="384.0" y1="156.0" x2="404.0" y2="156.0" marker-end="url(#ah)"/><rect class="box-1" x="408.0" y="140.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="454.0" y="160.5" text-anchor="middle">key k</text><text class="t-muted" x="454.0" y="190.0" text-anchor="middle">64</text><line class="edge" x1="504.0" y1="88.0" x2="530.0" y2="118.0"/><line class="edge" x1="504.0" y1="156.0" x2="530.0" y2="126.0"/><rect class="box-3" x="536.0" y="106.0" width="200.0" height="32.0" rx="6"/><text class="t-tick" x="636.0" y="126.5" text-anchor="middle">score q · k (one number)</text><text class="t-note" x="24.0" y="232.0" text-anchor="start">OV circuit  W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">O</tspan> W<tspan baseline-shift="sub" style="font-size:72%">V</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>: what reading a source token does to the output logits</text><rect class="box-2" x="24.0" y="248.0" width="116.0" height="32.0" rx="6"/><text class="t-tick" x="82.0" y="268.5" text-anchor="middle">source</text><line class="edge" x1="144.0" y1="264.0" x2="164.0" y2="264.0" marker-end="url(#ah)"/><rect class="box" x="168.0" y="248.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="214.0" y="268.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><text class="t-muted" x="214.0" y="298.0" text-anchor="middle">512 × 48,262</text><line class="edge" x1="264.0" y1="264.0" x2="284.0" y2="264.0" marker-end="url(#ah)"/><rect class="box" x="288.0" y="248.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="334.0" y="268.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">V</tspan></text><text class="t-muted" x="334.0" y="298.0" text-anchor="middle">64 × 512</text><line class="edge" x1="384.0" y1="264.0" x2="404.0" y2="264.0" marker-end="url(#ah)"/><rect class="box" x="408.0" y="248.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="454.0" y="268.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">O</tspan></text><text class="t-muted" x="454.0" y="298.0" text-anchor="middle">512 × 64</text><line class="edge" x1="504.0" y1="264.0" x2="524.0" y2="264.0" marker-end="url(#ah)"/><rect class="box" x="528.0" y="248.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="574.0" y="268.5" text-anchor="middle">W<tspan baseline-shift="sub" style="font-size:72%">U</tspan></text><text class="t-muted" x="574.0" y="298.0" text-anchor="middle">48,262 × 512</text><line class="edge" x1="624.0" y1="264.0" x2="644.0" y2="264.0" marker-end="url(#ah)"/><rect class="box-2" x="648.0" y="248.0" width="92.0" height="32.0" rx="6"/><text class="t-tick" x="694.0" y="268.5" text-anchor="middle">logits</text><text class="t-muted" x="694.0" y="298.0" text-anchor="middle">48,262</text><text class="t-tick" x="24.0" y="336.0" text-anchor="start">Each circuit is one 48,262 × 48,262 table: one row or column per token.</text></svg><figcaption>The two circuits as paths. QK: the destination token goes through W_E and W_Q to a 64-number query, a source token goes through W_E and W_K to a 64-number key, and their dot product is one score. OV: the source token goes through W_E, W_V, W_O and W_U to 48,262 logits. Each circuit is a 48,262 by 48,262 table.</figcaption></figure>

Look at the formula for $$W_{\mathrm{U}} h(x)_i$$ once more. It is the sum over source tokens of **(weight from QK) × (effect from OV)**. The QK circuit only affects the weights $$A_{ij}$$. The OV circuit only affects what each source contributes. The paper calls the two "completely separable". Here you see it in words.

**Why splitting is useful.** Each circuit is a fixed table that can be read from the weights alone, without any input text. The QK circuit is bilinear (a score between two tokens), and the OV circuit is linear (an effect of one token). Both are easy kinds of function. The only hard part, the softmax, sits between them and does not change what either table says.

### Reading the OV circuit of head 0.3

A full circuit has $$48{,}262^2\approx2.33$$ billion entries, which is too many to store comfortably. So we compute one column at a time. There is one practical step. The leftover layer norm divides each token's vector by its size before the head reads it. So we scale every embedding to that same size first. A scale does not change which outputs come top in a column, but it keeps different tokens comparable.

```python
WE = model.W_E - model.W_E.mean(1, keepdim=True)
WE = WE / WE.std(1, keepdim=True)                                 # what layer norm does to each token
t = model.to_single_token(' tea')
col = (WE[t] @ model.W_V[0, 3] @ model.W_O[0, 3]) @ model.W_U     # column ' tea' of W_U W_OV W_E
print(model.to_str_tokens(col.topk(6).indices))
```

```text
== 7. THE OV CIRCUIT W_U W_OV W_E AND THE QK CIRCUIT W_E^T W_QK W_E (head 0.3, read from the weights only)
  each full circuit is 48,262 x 48,262 = 2.33 billion numbers, so we compute one column or row at a time
  OV  attend to ' tea'     -> raises [' tea', ' Tea', ' teac', ' brew', ' brewing', ' flavon']
  OV  attend to ' green'   -> raises [' green', 'Green', ' greens', 'green', ' Green', ' cyan']
  OV  attend to ' Paris'   -> raises ['Paris', ' Paris', 'France', ' rue', 'French', 'rès']
  OV  attend to ' Obama'   -> raises ['Obama', ' Obama', ' McCain', ' Romney', ' Barack', ' Palin']
  OV  attend to ' coffee'  -> raises [' Coffee', ' coffee', ' caffeine', ' Starbucks', ' roast', ' caffe']
  OV  attend to ' cat'     -> raises [' cats', ' cat', 'Cat', ' Cat', 'cats', ' euthan']
  OV  attend to ' London'  -> raises ['London', ' London', 'inburgh', ' Thames', 'Brit', 'Oxford']
  OV  attend to ' Potter'  -> raises [' Potter', ' Hog', 'Harry', ' wand', ' teac', 'Ep']
```

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="For six source tokens, the four output tokens whose logits head 0.3 raises most when it attends to them: tea to tea, Tea, teac, brew; green to green, -Green, greens, -green; Paris to -Paris, Paris, -France, rue; Obama to -Obama, Obama, McCain, Romney; coffee to Coffee, coffee, caffeine, Starbucks; London to -London, London, -inburgh, Thames."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">OV circuit of head 0.3: "if I read this token, I raise these logits"</text><text class="t-tick" x="24.0" y="44.0" text-anchor="start">top 4 entries of a column of W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">OV</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>, computed from the weights only (no text is run)</text><rect class="box-2" x="24.0" y="64.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="83.5" text-anchor="middle">tea</text><line class="edge" x1="140.0" y1="79.0" x2="176.0" y2="79.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="83.5" text-anchor="middle">tea</text><rect class="box" x="324.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="83.5" text-anchor="middle">Tea</text><rect class="box" x="464.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="83.5" text-anchor="middle">teac</text><rect class="box" x="604.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="83.5" text-anchor="middle">brew</text><rect class="box-2" x="24.0" y="104.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="123.5" text-anchor="middle">green</text><line class="edge" x1="140.0" y1="119.0" x2="176.0" y2="119.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="123.5" text-anchor="middle">green</text><rect class="box" x="324.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="123.5" text-anchor="middle">-Green</text><rect class="box" x="464.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="123.5" text-anchor="middle">greens</text><rect class="box" x="604.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="123.5" text-anchor="middle">-green</text><rect class="box-2" x="24.0" y="144.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="163.5" text-anchor="middle">Paris</text><line class="edge" x1="140.0" y1="159.0" x2="176.0" y2="159.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="163.5" text-anchor="middle">-Paris</text><rect class="box" x="324.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="163.5" text-anchor="middle">Paris</text><rect class="box" x="464.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="163.5" text-anchor="middle">-France</text><rect class="box" x="604.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="163.5" text-anchor="middle">rue</text><rect class="box-2" x="24.0" y="184.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="203.5" text-anchor="middle">Obama</text><line class="edge" x1="140.0" y1="199.0" x2="176.0" y2="199.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="203.5" text-anchor="middle">-Obama</text><rect class="box" x="324.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="203.5" text-anchor="middle">Obama</text><rect class="box" x="464.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="203.5" text-anchor="middle">McCain</text><rect class="box" x="604.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="203.5" text-anchor="middle">Romney</text><rect class="box-2" x="24.0" y="224.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="243.5" text-anchor="middle">coffee</text><line class="edge" x1="140.0" y1="239.0" x2="176.0" y2="239.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="243.5" text-anchor="middle">Coffee</text><rect class="box" x="324.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="243.5" text-anchor="middle">coffee</text><rect class="box" x="464.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="243.5" text-anchor="middle">caffeine</text><rect class="box" x="604.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="243.5" text-anchor="middle">Starbucks</text><rect class="box-2" x="24.0" y="264.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="283.5" text-anchor="middle">London</text><line class="edge" x1="140.0" y1="279.0" x2="176.0" y2="279.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="283.5" text-anchor="middle">-London</text><rect class="box" x="324.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="283.5" text-anchor="middle">London</text><rect class="box" x="464.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="283.5" text-anchor="middle">-inburgh</text><rect class="box" x="604.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="283.5" text-anchor="middle">Thames</text></svg><figcaption>The OV circuit of head 0.3, read from the weights with no text at all. When the head reads "tea", it raises tea, Tea, teac and brew. When it reads "Paris", it raises Paris and France. When it reads "Obama", it raises Obama, McCain and Romney. A leading dash marks a piece glued to the word before.</figcaption></figure>

The pattern is clear. Whatever token head 0.3 reads, it pushes up **that same token** and close relatives: other spellings, plurals, related words ("Paris" brings "France", "Obama" brings "McCain"). This is a **copying** head. We can count it over 2,000 ordinary tokens (numbers 1,000 to 2,999):

```text
  share of tokens 1000..2999 whose top OV output is the token itself: 0.0: 0.37, 0.1: 0.00, 0.2: 0.00, 0.3: 0.34, 0.4: 0.26, 0.5: 0.00, 0.6: 0.12, 0.7: 0.00
```

For head 0.3, the top output is the token itself for 34% of tokens. Heads 0.0 and 0.4 copy too; heads 0.1, 0.2, 0.5 and 0.7 almost never do. So the eight heads of one layer really do different jobs, and the OV circuit tells them apart from the weights alone.

Now take the prompt *"I like green tea, so I drink green"*. On the last " green", the head reads " tea" with weight 0.37. Then the OV side turns "I read tea" into "push up tea". [In that run](circuits-a-head-moves-information.md) the head's output scored 2.62 for " tea", which adds about 5.3 to the logit after the last layer norm.

This number is built the same way. Take this column of the OV circuit, weighted by 0.37. Then add the columns of the other tokens that the head read, each with its own weight. In the real model the values also carry a position part, so the match is not exact, but the mechanism is the same.

### Reading the QK circuit of head 0.3

For the QK circuit we fix a destination token and compute its row. The row holds the score it gives to each of the 48,262 possible source tokens. This leaves out positions and biases, so it shows only the token part of the score.

```python
K = WE @ model.W_K[0, 3]                                  # the key of every token: [48262, 64]
q = WE[model.to_single_token(' in')] @ model.W_Q[0, 3]    # the query of ' in'
row = K @ q / 8                                           # row ' in' of W_E^T W_QK W_E
```

```text
  QK  query ' in'    -> attends most to ['imbabwe', ' Bulgaria', ' Cambodia', 'agua', 'htra', ' vivo', ' Aires', 'alore']  (scores 4.6 .. 3.9; median 0.5)
  QK  query ' see'   -> attends most to [' Derek', ' Trudeau', ' Shawn', ' Stephanie', ' Laden', ' Elaine', ' Bess', ' Cassie']  (scores 2.8 .. 2.7; median 0.2)
  QK  query ' of'    -> attends most to [' HBV', ' schizophrenia', ' cirrhosis', ' hepatocellular', ' sepsis', 'aucoma', ' ovarian', ' psori']  (scores 2.7 .. 2.4; median 0.4)
  QK  query ' the'   -> attends most to [' cytosol', 'arynx', ' myocardium', ' landlord', 'aucoma', ' cerebellum', ' cytoplasm', ' debtor']  (scores 2.8 .. 2.5; median 0.5)
  QK  query ' drink' -> attends most to ['()))', "']))", 'ength', '())', ',)', 'ayout', ' and', 'er']  (scores 3.0 .. 2.6; median -0.1)
```

<figure class="fig"><svg viewBox="0 0 760 270" role="img" aria-label="For five destination tokens, the four source tokens head 0.3 scores highest: in to -imbabwe (from Zimbabwe), Bulgaria, Cambodia, -agua; see to Derek, Trudeau, Shawn, Stephanie; of to HBV, schizophrenia, cirrhosis, hepatocellular; the to cytosol, -arynx, myocardium, landlord; drink to code punctuation with no clear pattern."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">QK circuit of head 0.3: "standing on this token, which earlier tokens do I read?"</text><text class="t-tick" x="24.0" y="44.0" text-anchor="start">top 4 entries of a row of W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>ᵀ W<tspan baseline-shift="sub" style="font-size:72%">QK</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan> (no positions, no biases), from the weights only</text><rect class="box-1" x="24.0" y="64.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="69.0" y="83.5" text-anchor="middle">in</text><line class="edge" x1="120.0" y1="79.0" x2="152.0" y2="79.0" marker-end="url(#ah)"/><rect class="box-3" x="160.0" y="64.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="220.0" y="83.5" text-anchor="middle">-imbabwe</text><rect class="box" x="288.0" y="64.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="348.0" y="83.5" text-anchor="middle">Bulgaria</text><rect class="box" x="416.0" y="64.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="476.0" y="83.5" text-anchor="middle">Cambodia</text><rect class="box" x="544.0" y="64.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="604.0" y="83.5" text-anchor="middle">-agua</text><rect class="box-1" x="24.0" y="104.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="69.0" y="123.5" text-anchor="middle">see</text><line class="edge" x1="120.0" y1="119.0" x2="152.0" y2="119.0" marker-end="url(#ah)"/><rect class="box-3" x="160.0" y="104.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="220.0" y="123.5" text-anchor="middle">Derek</text><rect class="box" x="288.0" y="104.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="348.0" y="123.5" text-anchor="middle">Trudeau</text><rect class="box" x="416.0" y="104.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="476.0" y="123.5" text-anchor="middle">Shawn</text><rect class="box" x="544.0" y="104.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="604.0" y="123.5" text-anchor="middle">Stephanie</text><rect class="box-1" x="24.0" y="144.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="69.0" y="163.5" text-anchor="middle">of</text><line class="edge" x1="120.0" y1="159.0" x2="152.0" y2="159.0" marker-end="url(#ah)"/><rect class="box-3" x="160.0" y="144.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="220.0" y="163.5" text-anchor="middle">HBV</text><rect class="box" x="288.0" y="144.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="348.0" y="163.5" text-anchor="middle">schizophrenia</text><rect class="box" x="416.0" y="144.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="476.0" y="163.5" text-anchor="middle">cirrhosis</text><rect class="box" x="544.0" y="144.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="604.0" y="163.5" text-anchor="middle">hepatocellular</text><rect class="box-1" x="24.0" y="184.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="69.0" y="203.5" text-anchor="middle">the</text><line class="edge" x1="120.0" y1="199.0" x2="152.0" y2="199.0" marker-end="url(#ah)"/><rect class="box-3" x="160.0" y="184.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="220.0" y="203.5" text-anchor="middle">cytosol</text><rect class="box" x="288.0" y="184.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="348.0" y="203.5" text-anchor="middle">-arynx</text><rect class="box" x="416.0" y="184.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="476.0" y="203.5" text-anchor="middle">myocardium</text><rect class="box" x="544.0" y="184.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="604.0" y="203.5" text-anchor="middle">landlord</text><rect class="box-1" x="24.0" y="224.0" width="90.0" height="30.0" rx="6"/><text class="t-tick" x="69.0" y="243.5" text-anchor="middle">drink</text><line class="edge" x1="120.0" y1="239.0" x2="152.0" y2="239.0" marker-end="url(#ah)"/><rect class="box" x="160.0" y="224.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="220.0" y="243.5" text-anchor="middle">-()))</text><rect class="box" x="288.0" y="224.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="348.0" y="243.5" text-anchor="middle">-']))</text><rect class="box" x="416.0" y="224.0" width="120.0" height="30.0" rx="6"/><text class="t-tick" x="476.0" y="243.5" text-anchor="middle">-ength</text><text class="t-muted" x="604.0" y="244.0" text-anchor="middle">(no clear pattern)</text></svg><figcaption>The QK circuit of head 0.3, read from the weights. Standing on "in", the head most wants to read place names (-imbabwe from Zimbabwe, Bulgaria, Cambodia). On "see", it wants names of people (Derek, Shawn, Stephanie). On "of", it wants diseases (HBV, schizophrenia, cirrhosis). On "the", it wants nouns such as cytosol and landlord. The row for "drink" shows no clear pattern.</figcaption></figure>

Most rows make sense once you pair them with the OV circuit. Standing on " in", the head looks for an earlier place name, and its OV circuit then copies that place: "... Bulgaria ... in" → "Bulgaria". Standing on " see", it looks for the earlier name of a person. High scores alone prove little: among 48,262 tokens, some are always far above the middle. These rows convince because their top words belong together.

Not every row is this clean. The row for " drink" is topped by pieces of code punctuation. This is honest data: a single head has 64 dimensions to serve 48,262 tokens, and the token-only view leaves out positions and biases. The paper also has a way to [sum up a whole circuit](circuits-eigenvalues-find-copying.md) instead of picking rows.

> [!TAKEAWAYS]
> - Put the embedding and the unembedding on the two ends, and a head's two matrices become tables of words.
> - The **QK circuit** $${W_{\mathrm{E}}}^{\top} W_{\mathrm{QK}} W_{\mathrm{E}}$$ says which words a head wants to read.
> - The **OV circuit** $$W_{\mathrm{U}} W_{\mathrm{OV}} W_{\mathrm{E}}$$ says what reading a word does to the next word.
> - Head 0.3 is a copying head. For 34% of 2,000 tokens, the word it pushes up most is the word it read.
> - Not every row is clean. The row for " drink" shows mostly code punctuation.

## Check yourself

<details>
<summary>Which circuit tells you that a head copies?</summary>

The OV circuit. It copies if reading a word pushes up the same word.

</details>

<details>
<summary>A head gives " Paris" the highest score in its QK row for " in". Will it always read " Paris"?</summary>

No. The word must be in the text, before the present word. And the softmax compares its score with the scores of the other words there.

</details>

<details>
<summary>Why do we scale every embedding to the same size first?</summary>

The model does this too. Layer norm divides each vector by its size before the head reads it. Without it, tokens with long vectors would look stronger than they are.

</details>

**Try it yourself.** Our head stands on " see" and looks for names of people, and it copies what it reads. Write a short text in which this head would help the model. (For example: "Stephanie left early. Did you see ...")

Next: one head gives one term. Multiply out the whole model, and it becomes [a sum of such paths](part-3-paths-through-the-model.md).

<details>
<summary>Run it yourself</summary>

The two scripts behind these four pages are [`circuits_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part2.py) for every real-model number and [`circuits_part2_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part2_toy.py) (the hand-sized examples). The first one downloads `attn-only-1l` and `attn-only-2l` from Hugging Face the first time, then runs on the CPU in under 10 seconds.

TransformerLens 4 replaced the `HookedTransformer` class used here, so install a 3.x version:

```bash
pip install torch "transformer_lens<4"
python circuits_part2.py        # writes results/part2.json and results/part2_stdout.txt
python circuits_part2_toy.py    # writes results/part2_toy.json
```

<figure><img src="/img/papers/circuits/part2-run.png" alt="Terminal output of circuits_part2.py: the head's four matrix shapes, the concatenate-versus-sum check for three layers, the attention pattern of head 0.3 and what it moved, the one-step pattern from W_QK, the ranks and singular values of W_OV and W_QK, the reparametrisation test, and the OV and QK circuits of head 0.3" loading="lazy" /><figcaption>The real output of circuits_part2.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/part2_toy-run.png" alt="Terminal output of circuits_part2_toy.py: two heads added both ways, one head moving information in three steps, the tensor product in both orders and as a 4 by 4 matrix, one attention score computed two ways, and rescaled values" loading="lazy" /><figcaption>The real output of circuits_part2_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Splitting Attention Head terms into Query-Key and Output-Value Circuits" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

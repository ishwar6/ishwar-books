---
title: "How Two Heads Find the Next Word"
description: "A coat check where each ticket hangs one hook too far to the right. That shift, made by one dull head, is the whole secret of the induction head."
part: 6.3
covers: "How Induction Heads Work"
date: 2026-10-17
tags: [interpretability, transformers, induction-heads, in-context-learning, circuits]
---

You stand on "Br" and want the word that came after the last "Br". A search for "Br" finds "Br", not the word after it. So how does the head land one place later?

The trick needs a second head, in the layer below. It leaves a small note at every place. This page shows the note and writes it as an equation. Then it builds the whole circuit with three letters, and finds the note in a real model.

The goal, in one line: an **induction head** completes [A][B] ... [A] → [B]. In our two-layer model it is head 1.6 (layer 1, head 6), and [we found it](circuits-random-tokens-test.md) with random text. Its partner is head 0.3, a **previous-token head**, which mostly looks at the token just before.

## How the two heads work together {§How Induction Heads Work}

> [!PAPER] · How Induction Heads Work
> [![The two sentences that state the central trick: the key is computed from tokens shifted one token back; the query searches for similar key vectors, but because keys are shifted, finds the next token](/img/papers/circuits/p6-trick.png)](/img/papers/circuits/p6-trick.png)
>
> **What it says:** "The central trick to induction heads is that the key is computed from tokens shifted one token back." The query searches for similar keys. "But because keys are shifted", it "finds the next token".
>
> **What it means:**
>
> Picture a coat check where each hook carries the ticket of the coat to its left. You hold ticket 7 and look for the hook that says "7". You find it, but the coat on that hook is the one to the right of coat 7. The tickets are shifted by one place, so a plain search finds the next coat.
>
> In the model, the previous-token head does the shifting. It writes "the token before me" into each position. The induction head's key then reads that note instead of the token itself. So a search for "a key that matches my token" lands one place after the earlier copy.

> [!PAPER] · How Induction Heads Work
> [![The paper's mechanism diagram on two examples from the novel: the key of the source is built from the token before it (green); the query is the present token (teal); the query matches the key, the attention pattern moves information from the source (red), and the logit effect raises that token (purple)](/img/papers/circuits/p6-how-fig.png)](/img/papers/circuits/p6-how-fig.png)
>
> **What it says:** the diagram, from a larger model, shows the parts on "Potters" and "Dursley". The key (green) at the source "ters" comes from the token before it, "Pot". The query (teal) is the present token "Pot". They match, so attention (red) moves information from "ters", and the logit effect (purple) raises "ters".
>
> **What it means:**
>
> Follow the colours from bottom to top. Green: the key of "ters" carries "Pot", because the previous-token head copied it there. Teal: the query of the present "Pot" asks for "Pot". The two meet, and the red line carries "ters" up to the present position.
>
> The last step is the OV circuit. The head reads "ters" and copies it, so "ters" goes up as the next token. The QK side finds the place; the OV side copies the token. These are the two separate jobs of any head, now chained across two layers.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_induct"></div><figcaption>The two heads at work on a name that came before. Step 1: each place gets a note about the token before it. Step 2: the second "Br" looks for the note "Br" and lands on "indle". Step 3: "indle" is copied as the prediction. Go through the three steps.</figcaption></figure>

### The K-composition term, step by step

The paper writes the trick as a term of the QK circuit. We build it step by step. Leave out positions and layer norm for now, as the paper does.

The stream at a source position $$j$$, as layer 1 reads it, holds the token's embedding plus what layer 0 wrote. Keep only the previous-token head $$p$$, and say that it reads the position just before with weight 1:

$$
x_j=W_{\mathrm{E}}\,t_j+W_{\mathrm{OV}}^{p}\,W_{\mathrm{E}}\,t_{j-1}
$$

Read it left to right. $$t_j$$ is the one-hot vector of the token at $$j$$, and $$W_{\mathrm{E}}t_j$$ is its embedding. The second term is head $$p$$'s output: the embedding of the token **before** $$j$$, passed through its OV matrix. The destination $$i$$ gets such a note too. Here we ignore it, because we study only the key side: $$x_i=W_{\mathrm{E}}t_i$$. With both notes there would be [four terms](circuits-attention-scores-as-paths.md), not two.

The attention score of the layer-1 head $$h$$ is $$s_{ij}=x_i^\top W_{\mathrm{QK}}^{h}\,x_j$$. Put the two streams in and multiply out:

$$
\begin{aligned}
s_{ij}={}&t_i^\top\big({W_{\mathrm{E}}}^{\top}W_{\mathrm{QK}}^{h}W_{\mathrm{E}}\big)\,t_j\\
&+t_i^\top\big({W_{\mathrm{E}}}^{\top}W_{\mathrm{QK}}^{h}W_{\mathrm{OV}}^{p}W_{\mathrm{E}}\big)\,t_{j-1}
\end{aligned}
$$

The first line is [the plain QK circuit](circuits-qk-and-ov-read-as-words.md): present token against source token. The second line is new. It compares the present token $$t_i$$ with the token **before** the source, $$t_{j-1}$$. Call its matrix $$W$$:

$$
W={W_{\mathrm{E}}}^{\top}W_{\mathrm{QK}}^{h}W_{\mathrm{OV}}^{p}W_{\mathrm{E}}
$$

$$W$$ is a token-by-token table. Its entry in row $$a$$, column $$b$$ says how much a destination token $$a$$ likes a source whose previous token is $$b$$. Now suppose $$W$$ is large on its diagonal and small elsewhere. Then this term is large exactly when $$t_{j-1}=t_i$$: the token before the source equals the present token. If the first line does not pull harder somewhere else, that source wins. That is the induction rule, written as a matrix.

> [!PAPER] · How Induction Heads Work
> [![The paragraph on the minimal way to create an induction head: K-composition with a previous token head shifts the key forward one token, creating a term Id ⊗ A^{h-1} ⊗ W in the QK circuit; if W matches cases where the tokens are the same, the QK version of a copying matrix, the term raises attention when the previous token before the source equals the destination token](/img/papers/circuits/p6-minimal.png)](/img/papers/circuits/p6-minimal.png)
>
> **What it says:** "The minimal way to create an induction head" is K-composition with a previous-token head. It creates a term $$\text{Id}\otimes A^{h_{-1}}\otimes W$$ in the QK circuit, where $$A^{h_{-1}}$$ attends to the previous token. Suppose $$W$$ matches equal tokens, like "the QK version of a" copying matrix. Then the term raises attention "when the previous token before the source position is the same as the destination token".
>
> **What it means:**
>
> This is our derivation in the paper's notation. The middle factor $$A^{h_{-1}}$$ is the shift: it moves each source back by one token. The right factor $$W$$ is the table we just built. "Same matching" means $$W$$ behaves like the identity: token $$a$$ matches token $$a$$.
>
> The bracket notes that other models build longer shifts, $$A^{h_{-1}}\otimes A^{h_{-2}}\otimes W$$, by using a head that looks a bit further back. Such a term compares the token **before** the present one with the token two places before the source. Together with the first term, it asks for a match of two tokens in a row. We see a hint of this in our model: head 0.0, which also looks back but less sharply, feeds head 1.6 too.

**A tiny example by hand.** Our toy script builds the whole circuit with three tokens, a, b and c. The stream has six numbers. Three say "this token is a, b or c". Three say "the token before me was a, b or c".

The sequence is a b c a. We want the last "a" to predict "b".

Layer 0 is a previous-token head. It copies each token's "this token" numbers into the "token before" numbers of the next position. Position 1 has no token before it, so its note is empty. Layer 1 is the induction head, with $$W_{\mathrm{QK}}$$ that multiplies "this token" at the destination with "token before" at the source, times 4:

```text
== A. AN INDUCTION HEAD BUILT BY HAND (tokens a, b, c; sequence a b c a)
  stream after layer 0 (first 3 = this token, last 3 = previous token): [[1.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]]
  scores from the last position (token a) to positions 1..4: [0.0, 4.0, 0.0, 0.0]
  softmax: [0.017, 0.948, 0.017, 0.017]   (e^4 / (e^4 + 3) = 0.948)
  induction head output read as logits for a, b, c: [0.035, 0.948, 0.017]  -> predicts 'b'
```

Check it by hand. Position 2 holds "b", with the note "the token before me was a", and the last position holds "a". Only position 2 has a note that matches "a", so only it scores 4. The softmax gives it $$e^4/(e^4+3)\approx0.948$$. The head's OV circuit copies what is at position 2, which is "b". So "b" gets 0.948, the largest number in the head's output.

In a whole model, the last "a" is also still in the stream, and it adds 1 to the score of "a". The head must then write more strongly to win: with twice the output, "b" gets 1.896 and "a" gets 1.069.

The $$W$$ table of this toy is $$4$$ times the identity, a pure "same matching" table:

```text
== B. THE K-COMPOSITION TERM W_E^T W_QK W_OV^prev W_E (3 x 3, one row and column per token)
  term = [[4.0, 0.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 4.0]]; eigenvalues [4.0, 4.0, 4.0]; positivity 1.00
```

### Where the real key comes from

Does head 1.6 really get its match from head 0.3? We can check it on the real model and the first 20 sequences, with positions, biases and layer norm included. The stream that layer 1 reads is a sum: embedding plus position, plus each layer-0 head's output, plus a bias. Layer norm only divides the sum by one number per position. So the key, and the score, also split into one part per piece.

```python
parts = {'token': cache['hook_embed'], 'position': cache['hook_pos_embed']}
for p in range(8):
    parts[f'0.{p}'] = cache['blocks.0.attn.hook_z'][:, :, p] @ model.W_O[0, p]   # what head 0.p wrote
parts['bias'] = model.b_O[0]                                                      # layer 0 also adds one fixed vector
keys = {k: (centre(v) / scale) @ model.W_K[1, 6] for k, v in parts.items()}       # the key, one part at a time
```

For each part we compare its share of the score at the right source with its share at an average allowed source. The difference is the **lift**: how much that part helps the right source win.

```text
== 8. WHERE THE INDUCTION HEAD'S KEY COMES FROM (head 1.6, the repeated sequences)
  share of the attention score, at the induction target vs averaged over all allowed sources:
    from       0.3: target +6.30, average source +2.12, lift +4.18
    from       0.0: target +3.01, average source +0.77, lift +2.24
    from       0.1: target +0.63, average source +0.39, lift +0.24
    from  position: target +3.24, average source +3.04, lift +0.20
    from       0.6: target +1.43, average source +1.33, lift +0.10
    from       0.2: target +1.23, average source +1.16, lift +0.07
    from     token: target +0.10, average source +0.05, lift +0.05
    from       0.5: target -0.94, average source -0.96, lift +0.02
    from      bias: target +9.76, average source +9.78, lift -0.02
    from       0.4: target +1.41, average source +1.41, lift +0.00
    from       0.7: target -0.74, average source -0.75, lift +0.00
    key bias part: +5.49 (the same for every source, so the softmax ignores it)
  sum of the parts at the target 30.93; the model's own score 30.93
```

<figure class="fig"><svg viewBox="0 0 800 330" role="img" aria-label="The lift each part of the stream gives to the attention score of head 1.6 at the right source, compared with an average allowed source. Head 0.3 gives +4.18, head 0.0 gives +2.24, the token embedding gives +0.05, the position embedding gives +0.20, and every other head gives less than 0.3."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="30.0" y="40.0" text-anchor="start">How much each part of the stream lifts the score of the right source (head 1.6)</text><text class="t-tick t-strong" x="132.0" y="67.0" text-anchor="end">head 0.3</text><g class="mark"><title>head 0.3: +4.18</title><rect class="s1" x="140.0" y="53.0" width="500.0" height="18.0" rx="3"/></g><text class="t-val" x="646.0" y="67.0" text-anchor="start">+4.18</text><text class="t-tick" x="132.0" y="93.0" text-anchor="end">head 0.0</text><g class="mark"><title>head 0.0: +2.24</title><rect class="s1" x="140.0" y="79.0" width="267.9" height="18.0" rx="3"/></g><text class="t-val" x="413.9" y="93.0" text-anchor="start">+2.24</text><text class="t-tick" x="132.0" y="119.0" text-anchor="end">head 0.1</text><g class="mark"><title>head 0.1: +0.24</title><rect class="s1" x="140.0" y="105.0" width="28.7" height="18.0" rx="3"/></g><text class="t-val" x="174.7" y="119.0" text-anchor="start">+0.24</text><text class="t-tick" x="132.0" y="145.0" text-anchor="end">position</text><g class="mark"><title>position: +0.20</title><rect class="s1" x="140.0" y="131.0" width="23.9" height="18.0" rx="3"/></g><text class="t-val" x="169.9" y="145.0" text-anchor="start">+0.20</text><text class="t-tick" x="132.0" y="171.0" text-anchor="end">head 0.6</text><g class="mark"><title>head 0.6: +0.10</title><rect class="s1" x="140.0" y="157.0" width="12.0" height="18.0" rx="3"/></g><text class="t-val" x="158.0" y="171.0" text-anchor="start">+0.10</text><text class="t-tick" x="132.0" y="197.0" text-anchor="end">head 0.2</text><g class="mark"><title>head 0.2: +0.07</title><rect class="s1" x="140.0" y="183.0" width="8.4" height="18.0" rx="3"/></g><text class="t-val" x="154.4" y="197.0" text-anchor="start">+0.07</text><text class="t-tick" x="132.0" y="223.0" text-anchor="end">token</text><g class="mark"><title>token: +0.05</title><rect class="s1" x="140.0" y="209.0" width="6.0" height="18.0" rx="3"/></g><text class="t-val" x="152.0" y="223.0" text-anchor="start">+0.05</text><text class="t-tick" x="132.0" y="249.0" text-anchor="end">head 0.5</text><g class="mark"><title>head 0.5: +0.02</title><rect class="s1" x="140.0" y="235.0" width="2.4" height="18.0" rx="3"/></g><text class="t-val" x="148.4" y="249.0" text-anchor="start">+0.02</text><text class="t-tick" x="132.0" y="275.0" text-anchor="end">head 0.7</text><g class="mark"><title>head 0.7: +0.01</title><rect class="s1" x="140.0" y="261.0" width="2.0" height="18.0" rx="3"/></g><text class="t-val" x="148.0" y="275.0" text-anchor="start">+0.01</text><text class="t-tick" x="132.0" y="301.0" text-anchor="end">head 0.4</text><g class="mark"><title>head 0.4: +0.00</title><rect class="s1" x="140.0" y="287.0" width="2.0" height="18.0" rx="3"/></g><text class="t-val" x="148.0" y="301.0" text-anchor="start">+0.00</text></svg><figcaption>How much each part of the stream lifts head 1.6's score at the right source, above an average source. Head 0.3 gives +4.18 and head 0.0 gives +2.24. The token embedding and the position vector give only +0.05 and +0.20, and every other layer-0 head gives less than 0.3.</figcaption></figure>

The parts add up to the model's own score, 30.93, so the split is exact. Almost all of the lift comes from what heads 0.3 and 0.0 wrote: +4.18 and +2.24. The source token's own embedding gives only +0.05, and its position vector +0.20. So head 1.6 does not choose its source by what the source **is**. It chooses it by the note that the previous-token heads left there. That is K-composition, measured.

> [!TAKEAWAYS]
> - The previous-token head writes "the token before me" at each place.
> - The induction head's **key** reads this note. So a search for the present token lands one place after the earlier copy.
> - In symbols, the new part of the score is $$t_i^\top W\,t_{j-1}$$. If $$W$$ is close to the identity, it is large when $$t_{j-1}=t_i$$.
> - Then the OV circuit copies the token that was found.
> - In the real model, the notes of heads 0.3 and 0.0 lift the right place by 4.18 and 2.24. The word itself gives only 0.05.

## Check yourself

<details>
<summary>Is this Q-, K- or V-composition?</summary>

K-composition. The first head prepares the key of the source.

</details>

<details>
<summary>In the toy, why is the softmax weight 0.948 and not 1?</summary>

The other three places have score 0, and $$e^0=1$$ each. So the weight is $$e^4/(e^4+3)$$.

</details>

<details>
<summary>What would the head find if the notes were missing and it compared plain tokens?</summary>

The earlier copy itself, and also its own place, which holds the same token. It would then copy the present token again, not the next one.

</details>

**Try it yourself.** Use the toy with the sequence b c a b. Write the note of each place. Which place matches the last "b", and what does the head predict? (The notes are: none, b, c, a. Place 2 has the note "b", so the prediction is "c".)

Next: the story is neat. [Is it true?](circuits-prove-it-from-the-weights.md) We check the weights, and then we break the circuit on purpose.

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "How Induction Heads Work" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)


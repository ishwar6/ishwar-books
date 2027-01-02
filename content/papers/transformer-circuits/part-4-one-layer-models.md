---
title: "Three Words Make a Rule"
description: "If Ralph came earlier and the text now says R, say alph. A model with one layer is a giant pile of such cards. We read some of them from the weights, and then watch one at work."
part: 4.1
covers: "Splitting Attention Head terms into Query-Key and Output-Value Circuits, Interpretation as Skip-Trigrams"
date: 2026-10-17
tags: [interpretability, transformers, skip-trigrams, copying, eigenvalues, circuits]
---

*"My friend Ralph called me today."* A new line starts with a quote mark and the letter "R". What comes next? You say "alph" without a thought. Our one-layer model says so too, with probability 0.83.

Change one word at the start, "Ralph" to "Bob", and the probability falls to 0.02. So the model holds a rule like this: "if *Ralph* came earlier, and I now stand on *R*, say *alph*".

This page finds that rule in the weights. It also counts how many such rules the model holds, and the number is a shock.

## The two circuits of every head {§Splitting Attention Head terms into Query-Key and Output-Value Circuits}

A **one-layer model** has one layer of attention heads between its first and last step. [Multiply it out](part-3-paths-through-the-model.md), and its scores are a sum of separate terms. One term uses only the present word. Then there is one term for each head. Here is the term of head $$h$$:

$$
A^h\otimes\big(W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}\big),\qquad A^h=\text{softmax}^*\big(t^\top {W_{\mathrm{E}}}^{\top} W_{\mathrm{QK}}^h W_{\mathrm{E}}\,t\big)
$$

Read it from the inside. The table $$t$$ holds the tokens of the text, one one-hot vector per position. The matrix $$A^h$$ is the attention pattern of the head: which position reads which. (The star means that no position can read a later one.) The bracket after $$\otimes$$ is what reading a token does to the logits. So the term says: "read some earlier tokens with weights $$A^h$$, and let each token you read change the logits through one fixed table."

> [!PAPER] · Splitting Attention Head terms into Query-Key and Output-Value Circuits
> [![The paragraph naming the two separable operations of a head: W_E^T W_QK W_E, the query-key circuit, which gives the attention score for every query and key token, and W_U W_OV W_E, the output-value circuit, which describes how a token affects the logits if attended to](/img/papers/circuits/p4-split.png)](/img/papers/circuits/p4-split.png)
>
> **What it says:** each head term contains "two separable operations", two matrices of size $$n_\text{vocab}\times n_\text{vocab}$$. The **QK circuit** $${W_{\mathrm{E}}}^{\top} W_{\mathrm{QK}}^h W_{\mathrm{E}}$$ scores every pair of tokens: "how much a given query token 'wants' to attend" to a key token. The **OV circuit** $$W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$ describes "how a given token will affect the output logits if attended to".
>
> **What it means:**
>
> Think of a head as a reader with two cards. The first card lists preferences: "standing on *in*, I look back at place names". The second lists reactions: "reading *Paris*, I say *Paris* and *France* louder". The QK circuit is the first card, the OV circuit the second.
>
> Both cards have a token on each side, one row and one column per token of the vocabulary. Our model has 48,262 tokens, so each card has 48,262 × 48,262 entries.
>
> The important word is "separable". The two cards do not talk to each other. One decides where to look, and the other decides what to say about what was seen. This simple fact explains both the strength and [the bugs](circuits-skip-trigram-bugs.md) of one-layer models.

The paper then adds one sentence that is easy to read past. It is the key to [the bugs](circuits-skip-trigram-bugs.md) of these tables.

> [!PAPER] · Splitting Attention Head terms into Query-Key and Output-Value Circuits
> [![The paragraph saying that the attention pattern depends on source and destination, but once the destination has decided how much to attend to a source, the effect on the output is solely a function of that source token](/img/papers/circuits/p4-source-only.png)](/img/papers/circuits/p4-source-only.png)
>
> **What it says:** the attention pattern depends on both the source and the destination token. But once the destination has decided how much to attend, "the effect on the output is solely a function of that source token".
>
> **What it means:**
>
> Picture a radio station that plays a song when a listener calls. The listener decides whether to call and how loud to turn the volume. But the song is the same for every listener. Only the volume changes.
>
> In a head, the destination token is the listener and the source token is the song. The destination only controls one number: the attention weight. What the source then adds to the logits is always the same column of the OV circuit, scaled by that weight. Keep this picture in mind.

The two circuits really can be studied apart: [freeze the attention pattern](circuits-freeze-the-attention.md), and the rest of the model is linear. Here we use them as tables and read them.

## Skip-trigrams {§Interpretation as Skip-Trigrams}

A model with zero layers can only learn [pairs](circuits-zero-layers-a-table-of-word-pairs.md): "after token A, token B is likely". A one-layer model can do more. The paper gives the new pattern a name.

> [!DEFINITION] Bigram, trigram and skip-trigram
> A **bigram** is a pair of tokens that follow each other, like "New York". A **trigram** is three tokens in a row. A **skip-trigram** is three tokens where the first one can be anywhere earlier in the text: "[source] ... [destination] [out]". The dots mean "any number of tokens in between". The pattern says: "if the source appeared earlier, and the current token is the destination, then the out token is likely next".

> [!PAPER] · Interpretation as Skip-Trigrams
> [![The paragraph saying that the parameters are now simple linear or bilinear functions on tokens, and that the source, destination and out tokens form a skip-trigram of the form source ... destination out](/img/papers/circuits/p4-skip-trigrams.png)](/img/papers/circuits/p4-skip-trigrams.png)
>
> **What it says:** after the QK and OV circuits are multiplied out, the parameters are "simple linear or bilinear functions on tokens". The QK circuit decides which source token the destination attends back to. The OV circuit decides the effect on the prediction of the next token. "Together, the three tokens involved form a 'skip-trigram' of the form [source]... [destination][out]".
>
> **What it means:**
>
> A head works at one position, the **destination**: the token we are standing on. It looks back and reads an earlier token, the **source**. Then it changes the guess for the next token, the **out** token. Three tokens, one rule.
>
> Why "skip"? A normal trigram needs its three tokens side by side. Here the source can be 2 tokens back or 200 tokens back; attention reaches it either way. The skip is the gap between source and destination.

Here is one skip-trigram at work in our model, `attn-only-1l`. The prompt ends with a quote mark and the letter "R". Without a space in front, the name "Ralph" is cut into two tokens, "R" and "alph". It happens often with [names after a quote mark](circuits-heads-that-copy.md#copying-words-that-are-split-in-two).

<figure class="fig"><svg viewBox="0 0 800 220" role="img" aria-label="The prompt My friend Ralph called me today, new line, quote, R. Head 0.0 at the last token R reads back to Ralph with weight 0.59 (the QK part) and raises the logit of the piece alph by 8.18 (the OV part). Ralph is the source, R the destination, alph the out token."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">One skip-trigram at work: [source] ... [destination] → [out]</text><rect class="box" x="24.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="54.0" y="139.5" text-anchor="middle">-My</text><rect class="box" x="90.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="120.0" y="139.5" text-anchor="middle">friend</text><rect class="box-1" x="156.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="186.0" y="139.5" text-anchor="middle">Ralph</text><rect class="box" x="222.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="252.0" y="139.5" text-anchor="middle">called</text><rect class="box" x="288.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="318.0" y="139.5" text-anchor="middle">me</text><rect class="box" x="354.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="384.0" y="139.5" text-anchor="middle">today</text><rect class="box" x="420.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="450.0" y="139.5" text-anchor="middle">-.</text><rect class="box" x="486.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="516.0" y="139.5" text-anchor="middle">-\n</text><rect class="box" x="552.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="582.0" y="139.5" text-anchor="middle">-"</text><rect class="box-2" x="618.0" y="120.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="648.0" y="139.5" text-anchor="middle">-R</text><path class="path" d="M648.0,116 C648.0,50 186.0,50 186.0,114" fill="none" marker-end="url(#ah-on)"/><text class="t-note" x="417.0" y="58.0" text-anchor="middle">QK: the destination "R" reads the source " Ralph" (head 0.0 weight 0.59)</text><line class="path" x1="682.0" y1="135.0" x2="708.0" y2="135.0" marker-end="url(#ah-on)"/><rect class="box-3" x="714.0" y="120.0" width="56.0" height="30.0" rx="6"/><text class="t-tick" x="742.0" y="139.5" text-anchor="middle">-alph</text><text class="t-tick" x="742.0" y="172.0" text-anchor="middle">out</text><text class="t-tick" x="186.0" y="172.0" text-anchor="middle">source</text><text class="t-tick" x="648.0" y="172.0" text-anchor="middle">destination</text><text class="t-note" x="24.0" y="204.0" text-anchor="start">OV: reading " Ralph" raises "alph"; head 0.0 adds +8.18 to its logit at "R"</text></svg><figcaption>The prompt "My friend Ralph called me today", a new line, a quote mark and "R". Head 0.0 stands on the last token "R" (the destination). Its QK side reads back to " Ralph" (the source) with weight 0.59. In total, the head raises the logit of the piece "alph" (the out token) by 8.18, and 7.67 of this comes through " Ralph".</figcaption></figure>

How much does a source push an out token? Use the radio picture: the volume times the song. Write $$a$$ for the source, $$b$$ for the destination and $$c$$ for the out token:

$$
\Delta\,\text{logit}_c=A^h_{b\leftarrow a}\;M^h_{c,a},\qquad M^h=W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}
$$

Read it left to right. $$\Delta\,\text{logit}_c$$ is how much the head raises the logit of token $$c$$. $$A^h_{b\leftarrow a}$$ is the attention weight from the destination to the source; it comes from the QK circuit through the softmax. $$M^h_{c,a}$$ is one entry of the OV circuit: row $$c$$, column $$a$$. If a head reads several earlier tokens, their pushes add up.

**A tiny example.** Say the head gives weight 0.5 to the source, and the OV entry is 4. The push on the out token is $$0.5\times4=2$$. If the head gives weight 0.1 to the same source, the push is $$0.4$$. The volume changes, the song does not.

**On the real model.** On our prompt, head 0.0 at "R" gives 0.59 of its attention to " Ralph". The whole head raises the logit of "alph" by 8.18. The other seven heads add between −0.24 and +1.67. This is our script's output:

```text
  tokens: ['<|BOS|>', 'My', ' friend', ' Ralph', ' called', ' me', ' today', '.', '\n', '"', 'R']
  each head's push on the logit of "alph" at the last token: 0.0: +8.18, 0.1: +1.60, 0.2: -0.18, 0.3: +0.16, 0.4: +0.27, 0.5: +0.60, 0.6: +1.67, 0.7: -0.24
  head 0.0 at "R" puts 0.59 of its attention on " Ralph"
```

### A giant pile of cards

The paper then warns that "readable" does not mean "easy".

> [!PAPER] · Interpretation as Skip-Trigrams
> [![The paragraph warning that interpretation is not trivial: the matrices are enormous, the model is a compressed Chinese room with a giant pile of cards, variables are fungible, and QK weights are not comparable between different query vectors](/img/papers/circuits/p4-not-trivial.png)](/img/papers/circuits/p4-not-trivial.png)
>
> **What it says:** interpretation is not trivial. A single expanded OV matrix has about 2.5 billion entries. The model is "a compressed Chinese room", and "we're left with a giant pile of cards". There is also "fungibility between variables": one head may do nothing for a token because another head already does the job. And "QK weights aren't comparable between different query vectors".
>
> **What it means:**
>
> The next yellow box explains the Chinese room. The paper's point is this: we opened the room, and we found the rule cards. Each card is simple. But there are billions of them, and no one can read billions of cards.
>
> "Fungibility" is a word from economics: one dollar note can replace another. Here it means that two heads can share a job in many ways. If head A handles a pattern, head B may show a zero for it. A zero in one table does not mean the model ignores the pattern.
>
> The last warning matters when we rank entries. Each destination gets its own softmax, so a score of 3 may win in one row and lose in another. The top entries of a QK column are hints, not exact rankings.

> [!DEFINITION] Chinese room
> A thought experiment. A person who knows no Chinese sits in a room with a huge book of rules. Notes in Chinese come in. The person finds the matching rule, copies out the answer, and passes it back. From outside, the room seems to understand Chinese. Inside, there is only rule lookup.

How big is the pile for our model? Our script counts it:

```text
== 1. HOW BIG THE EXPANDED CIRCUITS ARE (attn-only-1l)
  vocabulary 48,262 tokens, 8 heads; one expanded circuit is 48,262 x 48,262 = 2.33 billion numbers
  QK + OV for all 8 heads: 37.3 billion numbers; the model stores 51.0 million weights
```

The model stores 51.0 million numbers. Written out as cards, the same model is 37.3 billion numbers, more than 700 times as many. Nothing new was added. The cards are a different way to write the same weights, and a much longer one.

> [!TAKEAWAYS]
> - Each head has two tables. The QK circuit says where to look. The OV circuit says what to do with what was read.
> - Together they store **skip-trigrams**: "[source] ... [destination] → [out]".
> - The push on a word is volume times song: attention weight times one entry of the OV table.
> - In our model, head 0.0 stands on "R", reads " Ralph" with weight 0.59 and raises "alph" by 8.18.
> - Written out, 51.0 million weights become 37.3 billion numbers. Each is easy to read, and nobody can read them all.

## Check yourself

<details>
<summary>In "Ralph ... R → alph", which token is the source, which is the destination and which is the out token?</summary>

" Ralph" is the source, "R" is the destination, and "alph" is the out token.

</details>

<details>
<summary>A table entry of one head is zero. May you say that the model ignores this pattern?</summary>

No. Another head, or the direct path, may already do the job. The paper calls this fungibility.

</details>

<details>
<summary>Why can you not compare QK scores of two different destinations?</summary>

Each destination has its own softmax. A score of 3 may win in one row and lose in another.

</details>

**Try it yourself.** A head reads a source with weight 0.25. The OV entry for the word "tea" is 12. How much does it push "tea"? What weight would give a push of 6? (3, and 0.5.)

Next: we look at the largest cards in the pile. Most of them say the same thing: [say again what you have read](circuits-heads-that-copy.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Interpretation as Skip-Trigrams" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)


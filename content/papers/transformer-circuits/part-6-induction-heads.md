---
title: "Induction Heads: Say What Came Next Last Time"
description: "Read Mrs Brindlewick once, and you can finish the name the second time. So can a tiny model, with two heads that work as a team. A model with one layer fails at the same name."
part: 6.1
covers: "Analyzing a Two-Layer Model, Induction Heads, Function of Induction Heads"
date: 2026-10-17
tags: [interpretability, transformers, induction-heads, in-context-learning, circuits]
---

*"The new teacher was Mrs Brindlewick. On Monday the class met Mrs Br..."*

You finish the name at once, though you never saw it before today. We made it up. A model with two layers can finish it too, with probability 0.98 for the last piece. A model with one layer gives that piece a probability of about 0.001.

What does the second layer have that the first has not? The answer is the best-known result of the paper: an **induction head**. Later work found the same kind of head in [large models](circuits-induction-in-large-models.md).

> [!DEFINITION] In-context learning
> A model does **in-context learning** when it uses the text it has just read to make a better prediction, with no change to its weights. If a made-up name appears once, and the model then predicts the rest of the name the second time, that is in-context learning. The "context" is the text the model can see.

## The model we study

The paper's two-layer model has 12 heads per layer and no position vectors in the stream. We cannot get those weights. Our model is the open `attn-only-2l`: two attention layers, eight heads per layer, and no MLP layers. It has one difference that matters later: it adds a learned **position vector** to the stream of each token.

```text
== 1. THE MODEL: attn-only-2l (TransformerLens)
  layers 2, heads per layer 8, d_model 512, d_head 64, vocabulary 48,262, context 1024
  position: standard (learned position vectors added to the stream; the paper's model has none in the stream)
  the paper's two-layer model has 12 heads per layer; ours has 8, so head numbers differ
```

Head **0.3** is head 3 of layer 0, and head **1.6** is head 6 of layer 1. Head numbers in our model have no link to the numbers in the paper's model.

## A narrow mystery {§Analyzing a Two-Layer Model}

With two layers, a head can read [what an earlier head wrote](part-5-two-layer-models.md). The paper now looks at one real model and asks where this happens.

> [!PAPER] · Analyzing a Two-Layer Model
> [![The paragraphs that open the analysis: without composition a two-layer model is a one-layer model with extra heads; small models often use only K-composition between one first-layer head and some second-layer heads; that first-layer head attends to the previous token, and the second-layer heads are induction heads](/img/papers/circuits/p6-analyzing.png)](/img/papers/circuits/p6-analyzing.png)
>
> **What it says:** "Without composition, the model is just a one-layer model with extra heads." In small two-layer models, often "the only type of composition is K-composition between a single first layer head and some of the second layer heads." That first-layer head "primarily attends to the previous token". The second-layer heads "are what we call induction heads".
>
> **What it means:**
>
> A second layer is only useful if it builds on the first one. If the layer-1 heads ignore what the layer-0 heads wrote, then each of them reads only token embeddings. The model is then a one-layer model with more heads: 24 in the paper's model, and 16 in ours.
>
> The paper finds that its model uses few of the possible connections. The strongest one runs from one layer-0 head into the **keys** of a few layer-1 heads: [K-composition](part-5-two-layer-models.md). A key is the vector by which a head recognises a place to read. A later [correction of the diagram](circuits-which-heads-talk.md) adds weaker links, and a second helper for some of the heads.
>
> So the mystery is small. Most of the model is skip-trigrams, which [one-layer models](part-4-one-layer-models.md) have too. The new part is mainly this one connection.

> [!DEFINITION] Skip-trigram
> A rule of the form "A ... B → C": when the present token is B and an earlier token is A, raise C. A single head of a one-layer model is a large table of such rules, read from its QK and OV circuits.

> [!DEFINITION] Previous-token head
> An attention head that, at each position, puts most of its weight on the position just before. Its job is to copy information about the previous token into the present token's stream. After it runs, each position "knows" which token came before it.

The paper adds that "most attention heads are not involved in any substantive composition". So an induction head must be worth a lot: the model gives up a simpler head to build it.

## What an induction head does {§Function of Induction Heads}

> [!PAPER] · Induction Heads
> [![The opening of the Induction Heads section: in small two-layer attention-only transformers, composition is primarily used for the creation of induction heads, a much more powerful mechanism for in-context learning than the copying heads of the one-layer model](/img/papers/circuits/p6-intro.png)](/img/papers/circuits/p6-intro.png)
>
> **What it says:** in small two-layer models, composition is mainly used for "the creation of what we call induction heads". The one-layer model used copying heads as a crude form of in-context learning. Induction heads are "a much more powerful mechanism for achieving in-context learning".
>
> **What it means:**
>
> A one-layer model has [copying heads](circuits-heads-that-copy.md). Such a head sees a token earlier in the text and raises the chance that the same token comes again. That helps a little, but it is a guess: it does not know where the token should come.
>
> An induction head knows where. The next box gives its rule.

> [!PAPER] · Function of Induction Heads
> [![The paragraph describing the function of induction heads: they search over the context for previous examples of the present token; if they don't find it they attend to the first token and do nothing; if they do, they look at the next token and copy it](/img/papers/circuits/p6-function.png)](/img/papers/circuits/p6-function.png)
>
> **What it says:** "Induction heads search over the context for previous examples of the present token." If they find none, "they attend to the first token" and do nothing. If they find one, they look at the next token "and copy it". So they can repeat earlier sequences, "both exactly and approximately".
>
> **What it means:**
>
> Think of reading a story aloud. You reach the word "Mrs" and wonder what comes next. You look back for the last "Mrs", see that "Brindlewick" came after it, and guess "Brindlewick" again.
>
> That is the whole rule, in two steps. Step one: find an earlier copy of the present token. Step two: read the token **after** that copy, and predict it. The first token is a parking spot. When there is no earlier copy, the head parks there and adds almost nothing.

> [!DEFINITION] Induction head
> An attention head that stands on a token A and attends to the token right after an earlier A. It raises the logit of that token. In short: it completes the pattern [A][B] ... [A] → [B]. The name comes from inductive reasoning: what happened after A before will probably happen again.

<figure class="fig"><svg viewBox="0 0 800 300" role="img" aria-label="Two steps of an induction head. In layer 0 a previous-token head writes into the position of indle a note that the token before it was Br. In layer 1, the induction head standing on the second Br has the query Br; it matches the note at indle, attends there, and copies indle as the prediction."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">An induction head on "... Mrs Brindlewick ... Mrs Br" (two steps, two layers)</text><rect class="box" x="40.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="169.5" text-anchor="middle">Mrs</text><rect class="box" x="132.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="171.0" y="169.5" text-anchor="middle">Br</text><rect class="box-2" x="224.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="263.0" y="169.5" text-anchor="middle">indle</text><rect class="box" x="316.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="355.0" y="169.5" text-anchor="middle">wick</text><rect class="box-ghost" x="408.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="447.0" y="169.5" text-anchor="middle">...</text><rect class="box" x="500.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="539.0" y="169.5" text-anchor="middle">Mrs</text><rect class="box-1" x="592.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="631.0" y="169.5" text-anchor="middle">Br</text><rect class="box-ghost" x="684.0" y="150.0" width="78.0" height="30.0" rx="6"/><text class="t-tick" x="723.0" y="169.5" text-anchor="middle">?</text><text class="t-note" x="40.0" y="66.0" text-anchor="start">Layer 0, previous-token head: each token gets a note "the token before me was ...".</text><text class="t-s2" x="309.0" y="128.0" text-anchor="start">note: "Br"</text><path class="key-line" d="M171.0,146 C171.0,120 263.0,116 263.0,147" marker-end="url(#ah-2)"/><text class="t-s1" x="631.0" y="134.0" text-anchor="middle">query: "Br"</text><path class="path" d="M631.0,184 C631.0,250 263.0,250 263.0,188" marker-end="url(#ah-on)"/><text class="t-on" x="447.0" y="254.0" text-anchor="middle">Layer 1, induction head: the query "Br" matches the note "Br", so it attends to "indle"</text><text class="t-note" x="447.0" y="276.0" text-anchor="middle">and its OV circuit copies "indle": the prediction for "?" is "indle".</text></svg><figcaption>The two heads of an induction circuit on a made-up name. In layer 0, a previous-token head gives each position a note that says which token came before it; the position of "indle" gets the note "Br". In layer 1, the induction head stands on the second "Br". Its query looks for the note "Br", finds it at "indle", attends there, and copies "indle" as the prediction.</figcaption></figure>

### Why this beats a copying head

> [!PAPER] · Function of Induction Heads
> [![The comparison: a one-layer copying head does [b] … [a] → [b], or [ab] … [a] → [b] when tokenization allows; a two-layer induction head does [a][b] … [a] → [b]; the two-layer algorithm knows how the token was previously used and is less vulnerable to distributional shift](/img/papers/circuits/p6-compare.png)](/img/papers/circuits/p6-compare.png)
>
> **What it says:** a one-layer copying head does [b] … [a] → [b]. An induction head does [a][b] … [a] → [b]. The two-layer algorithm "knows how the token was previously used and looks out for similar cases". It is also "less vulnerable to distributional shift", because it does not depend on learned statistics about which tokens follow which.
>
> **What it means:**
>
> Read the one-layer pattern slowly. The head stands on [a], sees [b] somewhere earlier, and raises [b]. It needs the weights to know that [b] can follow [a]. This is a skip-trigram, with all [its bugs](circuits-skip-trigram-bugs.md).
>
> The induction pattern needs no such knowledge. It uses only one fact from the text itself: [b] followed [a] before. It would work for two tokens that never met in training.
>
> That is what "less vulnerable to distributional shift" means. Distributional shift is text unlike the training text, such as new names or random strings. Statistics learned in training say nothing about such text, but the rule "repeat what came before" still works.

Our sentence with a made-up name shows the difference. The tokenizer splits " Brindlewick" into " Br", "indle" and "wick". We gave both models the text "The new teacher was Mrs Brindlewick. On Monday the class met Mrs Brindlewick", and looked at the second copy of the name. The full text is no help to the models: at each position, a model sees only the tokens up to there. For the logit of a head, our log divides by the scale of the final layer norm, as the model does.

```text
== 10. A MADE-UP NAME IN A SENTENCE
  attn-only-1l: at ' Mrs' (pos 15) the next token ' Br' gets probability 0.01
  attn-only-1l: at ' Br' (pos 16) the next token 'indle' gets probability 0.82
  attn-only-1l: at 'indle' (pos 17) the next token 'wick' gets probability 0.00
  attn-only-2l: at ' Mrs' (pos 15) the next token ' Br' gets probability 0.63; head 1.6 reads '<|BOS|>' (pos 0) with 0.55, adds +5.69 to the logit of ' Br'
  attn-only-2l: at ' Br' (pos 16) the next token 'indle' gets probability 0.93; head 1.6 reads 'indle' (pos 7) with 0.93, adds +9.96 to the logit of 'indle'
  attn-only-2l: at 'indle' (pos 17) the next token 'wick' gets probability 0.98; head 1.6 reads 'wick' (pos 8) with 0.75, adds +12.59 to the logit of 'wick'
```

The two-layer model gets all three pieces: 0.63, 0.93 and 0.98. On "indle", head 1.6 reads the earlier "wick" with weight 0.75 and adds +12.59 to the logit of "wick". That is the rule from the paper, exactly.

The one-layer model gets "indle" right (0.82), which is a skip-trigram at work: "indle" appeared earlier, so a copying head raised it. But it gives "wick" a probability of only 0.0014, which the log rounds to 0.00. Its copying heads cannot tell which earlier token is the one to repeat.

The first row of the two-layer model is less clean. On " Mrs", head 1.6's largest single weight (0.55) is on the first token, its parking spot. Yet it still adds +5.69 to " Br". Our log does not show where the rest of its weight went, so we only report what it shows.

### The paper's examples

> [!PAPER] · Function of Induction Heads
> [![Two example strips from the paper: on the novel's first paragraph, at the second "D" of "Dursley" the induction head 1:8 attends to "urs" after the first "D" and raises it; at the later "Pot" of "Potters" it attends to "ters" and raises it](/img/papers/circuits/p6-examples-fig.png)](/img/papers/circuits/p6-examples-fig.png)
>
> **What it says:** the strips show the raw attention (red) and the logit effect (blue) of induction head 1:8 on the novel's first paragraph. At a later "D" of "Dursley", the head attends to "urs" after an earlier "D" and raises "urs". At "Pot" of "Potters", it attends to "ters" and raises "ters".
>
> **What it means:**
>
> Each row of a strip is one present token, framed in a box. Red marks where the head looks, and blue marks what it pushes up. In the good rows the red and the blue sit on the same token. The head reads the token after the earlier copy, and predicts that token.
>
> The "logit effect" is the head's output read through the unembedding. It is the same kind of number that our log prints as "adds +12.59 to the logit of 'wick'". Note also the rows where the red sits on the first token: there was nothing to repeat, so the head parked.

> [!TAKEAWAYS]
> - An induction head completes **[A][B] ... [A] → [B]**. It finds an earlier copy of the present word and says what came next.
> - If there is no earlier copy, it parks its attention on the first token and does almost nothing.
> - A copying head of a one-layer model only knows that a word appeared. An induction head knows what it followed.
> - The rule needs no word statistics, so it also works for a made-up name.
> - On "Brindlewick", the two-layer model gave 0.63, 0.93 and 0.98 to the three pieces.

## Check yourself

<details>
<summary>The text so far is "blue seven cat blue". What does an induction head push up?</summary>

"seven". It finds the earlier "blue" and copies the word after it.

</details>

<details>
<summary>The one-layer model got "indle" right with 0.82. Is that induction?</summary>

No. "indle" had appeared, and it often fits after " Br" in this text, so a copying head raised it. At the next step the same model fails: "wick" gets 0.00.

</details>

<details>
<summary>Why does the head look at the first token when it finds nothing?</summary>

The weights of a row must add up to 1, so they have to go somewhere. The first token is a parking spot.

</details>

**Try it yourself.** Write down a sentence with a name that you have invented. Use the name twice. Mark the place where an induction head would look when it stands on the first piece of the second copy.

Next: a name is still a kind of word. To be sure, we give the model [pure nonsense](circuits-random-tokens-test.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Function of Induction Heads" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)


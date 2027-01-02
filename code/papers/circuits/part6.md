---
title: "Induction Heads: Say What Came Next Last Time"
description: "Read Mrs Brindlewick once, and you can finish the name the second time. So can a tiny model, with two heads that work as a team. A model with one layer fails at the same name."
part: 6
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

{{FIG:p6_algorithm|The two heads of an induction circuit on a made-up name. In layer 0, a previous-token head gives each position a note that says which token came before it; the position of "indle" gets the note "Br". In layer 1, the induction head stands on the second "Br". Its query looks for the note "Br", finds it at "indle", attends there, and copies "indle" as the prediction.}}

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

<!--PAGE
slug: circuits-random-tokens-test
title: "The Hardest Test: Pure Nonsense, Twice"
description: "Fifty random tokens, and then the same fifty again. No statistic of language can help. One model falls from 15 nats to 3, the other stays lost, and two heads give themselves away."
covers: "Function of Induction Heads, Analyzing a Two-Layer Model"
-->

Show a model fifty random tokens. It cannot guess the next one; nobody can. Now show the same fifty again. If the model suddenly gets them right, it must be looking back and repeating.

This is the hardest test the paper names for an **induction head**. Such a head finds an earlier copy of the present token and [says what came next](part-6-induction-heads.md). We run the test on two small models, and then we ask all sixteen heads of the better one who did it.

## The hardest test: random tokens {§Function of Induction Heads}

Text from a novel has a weakness as evidence. A name like "Dursley" is also a common pattern in training text, so other heads may help. The paper removes that help.

> [!PAPER] · Function of Induction Heads
> [![The paragraph proposing the test on totally random repeated patterns: the hardest test one can give induction heads, since they cannot rely on normal statistics; the tokens are uniformly sampled from the vocabulary, which is totally off distribution](/img/papers/circuits/p6-random.png)](/img/papers/circuits/p6-random.png)
>
> **What it says:** if induction heads attend to earlier copies and shift forward, "they should be able to do this on" totally random repeated patterns. "This is likely the hardest test one can give them". The tokens are uniformly sampled from the vocabulary, which is "totally off distribution".
>
> **What it means:**
>
> A random string of tokens is nonsense, such as "<21549> <15231> <1396> ...". No statistic from training predicts the next one. So on the first copy, any model must fail.
>
> On the second copy, one thing changes: the string has appeared before. A head that follows the rule "repeat what came after the last copy" should now be right. Word statistics cannot help, so most other explanations are gone.
>
> One is left. A head that always reads a fixed distance back would pass too, if every string has the same length. So the paper's picture is strong evidence, and the [check of the weights](circuits-prove-it-from-the-weights.md) completes it.

> [!PAPER] · Function of Induction Heads
> [![The paper's interactive diagram on a random sequence of tokens repeated three times: the attention pattern panel shows off-diagonal stripes, with the previous-token head 0:7 in red and induction heads such as 1:3 and 1:8 in teal](/img/papers/circuits/p6-random-fig.png)](/img/papers/circuits/p6-random-fig.png)
>
> **What it says:** the value-weighted patterns on a random sequence, repeated three times. Head 0:7 is the previous-token head (red), and heads such as 1:8 are induction heads (teal). The pattern shows straight stripes below the diagonal.
>
> **What it means:**
>
> In such a picture, each row is a token that reads, and each column is a token that it can read. On the diagonal, a token reads itself. Bright means more weight, here multiplied by [the size of what is read](#looking-at-the-patterns).
>
> Each stripe is a fixed distance below the diagonal. The string is 20 tokens long, so the token after an earlier copy is always 19 places back. A stripe 19 places below the diagonal means "every token reads the token 19 places back". In the third copy a token can also reach the first copy, 39 places back, which makes a second stripe.
>
> A stripe is the picture of the rule. A head that reads by meaning would make scattered dots. A head that reads by "the token after my last copy" makes a perfect line, because the distance is the same for every token.

**Check the distance yourself.** Number the places of the string 1 to 20, and its second copy 21 to 40. Stand on place 25. It holds the same token as place 5. The token after that copy is at place 6, and $$25-6=19$$.

Stand on place 30: the copy is at 10, the next is 11, and $$30-11=19$$ again. For a string of length $$n$$ the distance is always $$n-1$$.

### Our run

We built 100 sequences. Each is the first token, then 50 random tokens, then the same 50 tokens again. We measure the **loss** of each model on tokens 2 to 50 of each copy. The first token of the second copy is left out, because nothing yet tells the model that a repeat begins.

> [!DEFINITION] Loss (in nats)
> For one token, the loss is $$-\ln p$$, where $$p$$ is the probability the model gave to the right next token. A sure and right model ($$p=1$$) has loss 0. Lower is better. The unit is the **nat**, because the logarithm is the natural one.

The loss of one token is

$$
\ell=-\ln p_{\text{right}}
$$

Here $$p_{\text{right}}$$ is the probability the model gave to the token that really came next. Take three small cases by hand. If $$p=0.5$$, the loss is $$\ln 2\approx0.69$$. If $$p=0.05$$, it is about 3.0. A model that guesses evenly over our 48,262 tokens gives each one $$p=1/48{,}262$$, so its loss is $$\ln 48{,}262\approx10.78$$.

```python
logits = model(toks)                                        # toks: [100, 101] = BOS + 50 random + the same 50
loss = -logits.log_softmax(-1)[:, :-1].gather(-1, toks[:, 1:, None])[..., 0]
first, second = loss[:, 1:50].mean(), loss[:, 51:].mean()    # first copy, second copy
```

```text
== 2. REPEATED RANDOM TOKENS: [BOS] t1 ... t50 t1 ... t50, 100 sequences, tokens drawn uniformly from the vocabulary
  a model that guesses uniformly over 48,262 tokens has loss ln(48262) = 10.78 nats on every token
  attn-only-1l: loss on the first copy 15.52, on the second copy 14.83 nats; top-1 right: first 0.0%, second 0.0%
  attn-only-2l: loss on the first copy 15.04, on the second copy 3.41 nats; top-1 right: first 0.0%, second 55.9%
  probability the 2-layer model gives the right token on the second copy: geometric mean exp(-3.41) = 0.033, plain mean 0.196, median 0.080
```

On the first copy both models do worse than an even guess: about 15 nats against 10.78. They are sure of next tokens that real text would have, and random text punishes that. On the second copy the one-layer model barely moves, from 15.52 to 14.83. The two-layer model drops to 3.41 nats, and its top guess is right 55.9% of the time.

Read 3.41 back as a probability: $$e^{-3.41}\approx0.03$$. This is a geometric mean: it comes from an average of logarithms, so a few very hard tokens pull it down. The plain mean of the probabilities is 0.196, and the median is 0.080.

{{FIG:p6_loss|Loss at each position, averaged over 100 sequences. The one-layer model stays near 15 nats on both copies. The two-layer model falls from about 15 to about 3 nats soon after the second copy starts, at position 51. The curve is smoothed over five positions.}}

The drop is fast. The first repeated token still costs 13.50 nats, since nothing announces the repeat. The next ones cost 8.1, 5.0, 4.1 and 3.5. So the model uses the rule after one repeated token, and it is good at it after a few. Our one-layer model never gets there, as the paper predicts: the circuit needs a helper in an earlier layer.

### Finding the two heads

Which heads do this? We give every head two scores on the repeated sequences. The **previous-token score** is the average weight a head puts on the position just before. The **induction score** is the average weight, on the second copy, on the token right after the earlier copy of the present token.

```text
== 3. WHICH HEADS DO WHAT, MEASURED ON THE REPEATED SEQUENCES
  previous-token score (average attention to the token just before):
    layer 0: 0.0 0.20, 0.1 0.05, 0.2 0.03, 0.3 0.52, 0.4 0.02, 0.5 0.05, 0.6 0.08, 0.7 0.01
    layer 1: 1.0 0.07, 1.1 0.10, 1.2 0.10, 1.3 0.09, 1.4 0.08, 1.5 0.04, 1.6 0.02, 1.7 0.03
  induction score (on the second copy, average attention to the token after the earlier copy of the present token):
    layer 0: 0.0 0.00, 0.1 0.00, 0.2 0.00, 0.3 0.00, 0.4 0.00, 0.5 0.00, 0.6 0.01, 0.7 0.00
    layer 1: 1.0 0.00, 1.1 0.00, 1.2 0.00, 1.3 0.00, 1.4 0.00, 1.5 0.00, 1.6 0.67, 1.7 0.03
  previous-token head: 0.3; induction head: 1.6 (the next best layer-1 head is 1.7 with 0.03)
  a head that spread its weight evenly over the 52 to 101 tokens it can see would score about 0.014
```

The answer is clear. Head 0.3 puts 0.52 of its weight on the previous token, and head 0.0 is a weaker second with 0.20. Head 1.6 puts 0.67 of its weight on the exact right source.

How good is 0.67? The head can choose among all tokens up to its own place. That is between 52 and 101 of them on the second copy.

With $$n$$ choices, an even spread gives each one $$1/n$$. The average of $$1/n$$ over $$n=52$$ to $$101$$ is 0.0136, so an even spread would score about 0.014.

Head 1.6 scores almost fifty times more. No layer-0 head scores above 0.01, which is expected: they have no helper below them.

Two heads, one in each layer: a **previous-token head** and an induction head. Here is what their patterns look like on a short string of 8 random tokens, repeated:

{{FIG:p6_patterns|Two attention patterns on BOS and 8 random tokens t1 to t8, repeated. Head 0.3 (left) puts weight just left of the diagonal, on the previous token. Head 1.6 (right) puts nearly all weight on BOS during the first copy, and a stripe of weight seven places back during the second copy: on the token after the earlier copy.}}

```text
  head 1.6 on the first copy (nothing to find): weight on BOS, averaged over positions 2..8: 0.95
  head 1.6 on the second copy: weight on the token after the earlier copy, averaged: 0.42
```

During the first copy head 1.6 parks 0.95 of its weight on the first token, as the paper said. During the second copy it moves to the stripe. On this short string the stripe holds 0.42 on average, less than the 0.67 of the long strings. Both are far above the even spread.

### Looking at the patterns

The paper then invites the reader to look at the attention patterns on the first paragraph of a well-known novel. It shows a special kind of pattern there.

> [!PAPER] · Analyzing a Two-Layer Model
> [![The caption explaining the value-weighted attention pattern: attention weights scaled by the norm of the value vector at the source position; heads often use some tokens as a default or resting position whose value vectors are small](/img/papers/circuits/p6-value-weighted.png)](/img/papers/circuits/p6-value-weighted.png)
>
> **What it says:** the diagram shows the **value-weighted attention pattern**: "attention weights scaled by the norm of the value vector at the source position". Heads often use some tokens as "a kind of default or resting position" when nothing matches. The value vectors there are small, so the value-weighted pattern is more informative.
>
> **What it means:**
>
> A head must spend all its weight, because each row of the pattern adds up to 1. When nothing is worth reading, the weight must go somewhere. Many heads park it on the first token.
>
> A plain pattern then shows a bright column on the first token, and that column hides the real work. If the value vector there is tiny, almost nothing moves. Multiply each weight by the size of its value vector, and the parking spot fades. What is left shows "how big a vector is moved from each position".

> [!DEFINITION] Value-weighted attention pattern
> The attention pattern with each weight $$A_{ij}$$ multiplied by the size $$\lVert v_j\rVert$$ of the value vector at the source. A large entry means that a lot of information really moves from $$j$$ to $$i$$. A head can give a large weight to a source and still move almost nothing, if that source's value vector is small.

> [!TAKEAWAYS]
> - On repeated random tokens, only looking back can help. Word statistics cannot.
> - Our two-layer model fell from 15.04 to 3.41 nats on the second copy. The one-layer model only fell from 15.52 to 14.83.
> - The drop comes within a few tokens of the start of the second copy.
> - Head 1.6 does it: 0.67 of its weight sits on the exact right token.
> - Head 0.3, one layer below, mostly looks at the token just before. It turns out to be the partner.

## Check yourself

<details>
<summary>Why is the loss on the first copy worse than an even guess?</summary>

The models are sure of words that would fit in real text. Random text punishes that. An even guess costs 10.78 nats, and the models pay about 15.

</details>

<details>
<summary>A random string of 30 tokens is repeated. How far back does an induction head look?</summary>

29 places. The token after the earlier copy is one place nearer than the copy itself.

</details>

<details>
<summary>Why multiply a pattern by the size of the value vectors?</summary>

A head may park much weight on a token whose value is tiny. Then almost nothing moves. The product shows what really moves.

</details>

**Try it yourself.** What loss do you get if the model gives the right token the probability 0.25? And what probability belongs to a loss of 3.41? ($$\ln 4\approx1.39$$, and $$e^{-3.41}\approx0.033$$.)

Next: a head can only compare a query with a key. So how can it find [the token after the copy](circuits-how-two-heads-do-it.md)?

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Function of Induction Heads" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-how-two-heads-do-it
title: "How Two Heads Find the Next Word"
description: "A coat check where each ticket hangs one hook too far to the right. That shift, made by one dull head, is the whole secret of the induction head."
covers: "How Induction Heads Work"
-->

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

{{FIG:p6_key_parts|How much each part of the stream lifts head 1.6's score at the right source, above an average source. Head 0.3 gives +4.18 and head 0.0 gives +2.24. The token embedding and the position vector give only +0.05 and +0.20, and every other layer-0 head gives less than 0.3.}}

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

<!--PAGE
slug: circuits-prove-it-from-the-weights
title: "Is the Story True? Check the Weights, Then Break It"
description: "A good story about a model is easy to tell and hard to prove. We test this one twice: with a number from the weights alone, and by switching off one head at a time."
covers: "Checking the Mechanistic Theory, Criticism of Attention as Explanation, Pointer Arithmetic with Positional Embeddings"
-->

"One head leaves a note, the next head finds it, and the word is copied." It sounds right. But a story that sounds right can still be wrong. What would prove it?

The story makes two claims about matrices, and we can check these without any text. It also makes a claim about cause: remove the first head, and the second must fail. This page tests both.

The story in short: an **induction head** completes [A][B] ... [A] → [B]. In our model it is head 1.6. It [finds the place](circuits-how-two-heads-do-it.md) through a note that head 0.3, the **previous-token head**, left at each position. Then its OV circuit copies the word it found.

## Checking the theory from the weights {§Checking the Mechanistic Theory}

> [!PAPER] · Checking the Mechanistic Theory
> [![The paragraph stating that the theory predicts two things: a copying OV circuit and a same-matching QK circuit for the Id ⊗ A^{h-1} ⊗ W term; using the eigenvalue summary statistic, all the induction heads are in an extreme right-hand corner of a 2D space of QK and OV eigenvalue positivity](/img/papers/circuits/p6-checking.png)](/img/papers/circuits/p6-checking.png)
>
> **What it says:** the theory says an induction head must have a "copying" OV circuit and a "same matching" QK term. The paper uses the eigenvalue statistic of the Detecting Copying section as "a working formalization". Placed in a 2D space of QK and OV eigenvalue positivity, "all the induction heads turn out to be in an extreme right hand corner".
>
> **What it means:**
>
> The theory makes two predictions about two different matrices. The OV circuit should copy: reading token a should raise token a. The K-composition table $$W$$ should match: token a should like a source whose previous token is a.
>
> Both are claims about a matrix being "like the identity". So the paper needs one number that says how identity-like a big matrix is. It reuses [the copy score](circuits-eigenvalues-find-copying.md) of one-layer models.

> [!DEFINITION] Eigenvalue and eigenvector
> An **eigenvector** of a square matrix $$M$$ is a vector $$v$$, not zero, that $$M$$ only stretches, without turning it: $$Mv=\lambda v$$. The stretch factor $$\lambda$$ is its **eigenvalue**. A positive $$\lambda$$ keeps the direction, and a negative one flips it. The identity has every eigenvalue equal to 1.

The statistic is

$$
\text{positivity}(M)=\frac{\sum_k \lambda_k}{\sum_k \lvert\lambda_k\rvert}
$$

The top sums the eigenvalues $$\lambda_k$$ of $$M$$, and the bottom sums their sizes. If every eigenvalue that is not zero is positive, top and bottom are equal and the score is 1. If all are negative, it is $$-1$$.

Zeros add nothing. Complex eigenvalues come [in pairs](circuits-eigenvalues-find-copying.md), and only their real parts stay in the top. A copying matrix sends each token back toward itself, so its eigenvalues are mostly positive and its score is near 1. The reverse is [not guaranteed](circuits-what-the-copy-score-says.md): a score near 1 is a strong hint, so we look at the winners too.

Three 2 × 2 matrices show the range:

```text
== C. EIGENVALUE POSITIVITY sum(lambda) / sum(|lambda|)
  copy : M = [[2.0, 0.0], [0.0, 1.0]], eigenvalues [2.0, 1.0], positivity 1.00
  swap : M = [[0.0, 1.0], [1.0, 0.0]], eigenvalues [1.0, -1.0], positivity 0.00
  mixed: M = [[2.0, 0.0], [0.0, -1.0]], eigenvalues [2.0, -1.0], positivity 0.33
```

The "copy" matrix keeps each token, so it scores 1. The "swap" matrix turns a into b and b into a, so it copies nothing and scores 0. The "mixed" one keeps one token and flips the other: $$(2-1)/(2+1)=0.33$$.

The real tables are 48,262 × 48,262, too big for eigenvalues. But a product $$AB$$ and the product in the other order, $$BA$$, have the same non-zero eigenvalues. So the eigenvalues of $$W_{\mathrm{U}}W_{\mathrm{OV}}W_{\mathrm{E}}$$ are those of the 512 × 512 matrix $$W_{\mathrm{OV}}W_{\mathrm{E}}W_{\mathrm{U}}$$. The same trick works for the K-composition term.

```text
== 5. COPYING: EIGENVALUE POSITIVITY OF THE OV CIRCUIT W_U W_OV W_E (1 = all eigenvalues positive, -1 = all negative)
  layer 1 positivity: 1.0 +0.72, 1.1 +0.11, 1.2 +0.94, 1.3 +0.57, 1.4 +0.03, 1.5 +0.71, 1.6 +1.00, 1.7 +1.00
  layer 1 share of tokens 1000..2999 whose top output is the token itself: 1.0 0.01, 1.1 0.00, 1.2 0.01, 1.3 0.01, 1.4 0.00, 1.5 0.00, 1.6 0.99, 1.7 0.26
  OV of 1.6: attend to ' Paris' -> raises [' Paris', 'Paris', ' Geneva', ' São', ' Madrid']

== 6. SAME MATCHING: EIGENVALUE POSITIVITY OF THE K-COMPOSITION TERM W_E^T W_QK^h W_OV^p W_E (p = a layer-0 head)
  with the previous-token head 0.3: 1.0 +0.10, 1.1 -0.08, 1.2 -0.24, 1.3 +0.85, 1.4 -0.36, 1.5 -0.06, 1.6 +1.00, 1.7 +0.98
  share of query tokens 1000..2999 whose best note from 0.3 names the same token: 1.0 0.00, 1.1 0.00, 1.2 0.00, 1.3 0.00, 1.4 0.00, 1.5 0.00, 1.6 0.76, 1.7 0.30
```

Head 1.6 scores +1.00 on both. Its OV circuit is a near-perfect copier: for 99% of tokens 1,000 to 2,999, the top output is the token itself. Its K-composition table with head 0.3 mostly matches. For 76% of the same tokens, the best note is the one that names the token itself. For head 1.7 it is 30%. All these numbers come from the weights only, with no text.

> [!PAPER] · Checking the Mechanistic Theory
> [![The paper's scatter plot of second-layer attention heads by OV and QK eigenvalue positivity: most heads are scattered, and all the induction heads sit at the extreme top-right corner, close to (1, 1), shown in a zoomed inset](/img/papers/circuits/p6-scatter-fig.png)](/img/papers/circuits/p6-scatter-fig.png)
>
> **What it says:** each second-layer head is a point. Across is the eigenvalue positivity of its OV circuit $$W_{\mathrm{U}}W_{\mathrm{OV}}^{h}W_{\mathrm{E}}$$. Up is the positivity of $$W$$ in the K-composition term, $${W_{\mathrm{E}}}^{\top}W_{\mathrm{QK}}^{h}W_{\mathrm{OV}}^{h_{-1}}W_{\mathrm{E}}$$. "All the induction heads are at the extreme of OV and QK positivity."
>
> **What it means:**
>
> A head in the top right corner has the signs of both matching and copying. That is the recipe of an induction head, read straight from the weights. The other heads are scattered, because they do other jobs.
>
> The inset zooms into the corner, because the induction heads sit very close to the point (1, 1). They are not just positive: they are almost perfectly positive.

Here is the same plot for our model:

{{FIG:p6_scatter|The eight layer-1 heads of attn-only-2l. Across: OV circuit positivity. Up: positivity of the K-composition term with head 0.3. Heads 1.6 and 1.7 sit in the top right corner, near (1, 1). The other six heads are spread out.}}

Two heads land in the corner: 1.6, and 1.7 at (+1.00, +0.98). Head 1.7 is a surprise, because its induction score on our sequences was only 0.03. Its weights have the recipe, but on this data it rarely acts on it. When we remove it, the loss on the second copy rises from 3.41 to 3.77, so it helps a little. These numbers do not say why it attends so weakly. Its plain QK circuit, the first line of our derivation, may pull against the match.

> [!PAPER] · Checking the Mechanistic Theory
> [![The paragraph asking whether the observation is circular: the heads were chosen for large K-composition, but there was no reason that large K-composition implies positive eigenvalues, nor that the OV circuits should be positive; that is exactly what the induction algorithm predicts](/img/papers/circuits/p6-circular.png)](/img/papers/circuits/p6-circular.png)
>
> **What it says:** "One might wonder if this observation is circular." The heads were picked because of large K-composition. But the K-composition matrix is "extremely biased towards positive eigenvalues", and nothing forced that. Nor did anything force the OV circuits to be positive.
>
> **What it means:**
>
> A fair worry: if you pick heads by one property and then measure the same property, of course you find it. The paper answers that the two measures are different. The composition score asks "how much does this head read from that one?" The positivity asks "does it read in a matching way?"
>
> A strong connection could have been strongly negative, an "avoid the same token" table. It could have been a mix. It came out almost purely positive, which is what the induction story predicts and nothing else does. The OV side was not used to pick the heads at all.

Our run adds a control. The same positivity for head 1.6, but with the **other** layer-0 heads in place of 0.3:

```text
  head 1.6 with each other layer-0 head: 0.0 +0.64, 0.1 +0.01, 0.2 -0.02, 0.4 -0.59, 0.5 +0.57, 0.6 +0.13, 0.7 -0.12
  direct term W_E^T W_QK^h W_E (no layer-0 head): 1.0 +0.69, 1.1 +0.68, 1.2 +0.75, 1.3 +0.52, 1.4 +0.87, 1.5 +0.46, 1.6 -0.64, 1.7 -0.24
```

With other heads the score falls to between -0.59 and +0.64. The next best is head 0.0, the second previous-token head. And head 1.6's direct term, present token against source token, is **negative** (-0.64). So without the note, head 1.6 tends to avoid a source that equals the present token. It matches through the shifted note.

## Breaking the circuit on purpose

The weights tell a clean story. A last test is to remove a part and see what breaks. This is our own test; the paper's [test of paths](circuits-which-terms-matter.md) uses a related idea.

> [!DEFINITION] Mean ablation
> To **ablate** a head is to switch off its contribution and watch what changes. In **mean ablation** we replace the head's result vectors with their average over all positions and sequences. The head still adds its average vector, so later layers see something typical, but the head no longer responds to the text.

```python
mean = cache['blocks.0.attn.hook_z'][:, :, 3].mean((0, 1))    # head 0.3's average result vector
def hook(z, hook):
    z[:, :, 3] = mean                                         # same vector at every position
    return z
logits = model.run_with_hooks(toks, fwd_hooks=[('blocks.0.attn.hook_z', hook)])
```

```text
== 9. ABLATIONS: REPLACE ONE HEAD'S RESULT VECTORS WITH THEIR AVERAGE OVER ALL POSITIONS AND SEQUENCES
  no ablation:            loss first 15.04, second 3.41; induction score of 1.6 0.67
  ablate 0.3 (the previous-token head): loss first 13.68, second 11.85; induction score of 1.6 0.06
  ablate 0.0 (the second most previous-token head): loss first 14.27, second 6.33; induction score of 1.6 0.38
  ablate 0.7 (the least previous-token layer-0 head): loss first 17.97, second 4.15; induction score of 1.6 0.65
  ablate 1.6 (the induction head): loss first 14.25, second 13.04; induction score of 1.6 0.67
  ablate 1.7 (the second induction-like head): loss first 15.04, second 3.77; induction score of 1.6 0.67
  ablate 1.1 (the least induction-like layer-1 head): loss first 14.86, second 3.33; induction score of 1.6 0.67
```

{{FIG:p6_ablate|Loss on the second copy after replacing one head with its average output. With no ablation it is 3.41 nats. Replacing head 0.3 raises it to 11.85, and replacing head 1.6 raises it to 13.04. Replacing head 0.0 raises it to 6.33. The other heads change it by less than 0.8.}}

Remove head 0.3, and head 1.6 loses its way: its induction score falls from 0.67 to 0.06. That is still above an even spread (0.014), and head 0.0 may be the reason. The loss on the second copy jumps from 3.41 to 11.85. Head 1.6 itself is untouched, yet it no longer finds the right source. The note it searched for is gone.

Remove head 1.6, and its pattern is unchanged (0.67), because nothing before it changed. But its output is gone, and the loss on the second copy rises to 13.04. So the two heads are both needed: one to find the place, one to copy.

The controls behave as expected. Head 0.0 is a partial helper (6.33). Heads 1.7, 1.1 and 0.7 change the second-copy loss by less than 0.8. Head 0.7 has one odd effect: the first-copy loss rises to 17.97. That copy is random text, so the change says little about induction, and we do not explain it here.

What these tests cannot show: we removed the whole output of head 0.3, not only its way into the keys of head 1.6. Also, mean ablation is only one way to remove a head. Other ways, such as setting it to zero, can give different numbers. And random tokens are not real text. They isolate induction, but they say nothing about how much the model uses it on ordinary prose.

## What attention patterns hide {§Criticism of Attention as Explanation}

Induction heads also teach a lesson about reading attention patterns. The paper makes it in its related-work section.

> [!PAPER] · Criticism of Attention as Explanation
> [![The paragraph: induction heads show how naive interpretation of attention patterns can be both very informative and misleading; the induction head's pattern is informative, but it is totally reliant on a previous token head in the prior layer; gradient attribution may miss this because the softmax is saturated](/img/papers/circuits/p6-misleading.png)](/img/papers/circuits/p6-misleading.png)
>
> **What it says:** attention patterns can "both be very informative and also misleading". The induction head's own pattern is informative. But the head is "totally reliant on a previous token head in the prior layer" to decide where to attend. Gradient-based attribution may miss this too, because "its softmax will be saturated".
>
> **What it means:**
>
> Look only at head 1.6's pattern, and you would say "it reads the earlier wick, and predicts wick". That is true, and useful. But it hides the reason it chose that position: a note written by a different head, one layer down.
>
> Look only at head 0.3's pattern, and you would say "it reads the previous token; how dull". You would miss that this dull head is half of the most important circuit in the model. Our ablation showed it: removing it raised the loss on the second copy from 3.41 to 11.85.
>
> The last sentence is about another tool. A saturated softmax gives nearly all its weight to one source, so small changes to the key barely move it. A method that measures importance by such small changes then says the key does not matter, which is wrong.

## Another way to build one {§Pointer Arithmetic with Positional Embeddings}

The paper's appendix notes that the K-composition circuit is not the only way to build an induction head. Our model has position vectors in its stream, so this note applies to it.

> [!PAPER] · Pointer Arithmetic with Positional Embeddings
> [![The bullet on pointer arithmetic: in GPT-2 an induction head was implemented by attending to a similar token, returning its positional embedding, then building another head's query with q-composition that rotates the positional embedding forward one token](/img/papers/circuits/p6-pointer.png)](/img/papers/circuits/p6-pointer.png)
>
> **What it says:** transformers can do "pointer arithmetic" on position vectors. In GPT-2, "an induction head was implemented using this approach". One head attends to an earlier copy of the token and returns its position. Then another head's query, built by Q-composition, is made by "rotating the positional embedding forward one token".
>
> **What it means:**
>
> Think of looking up a word in a book's index. The first head finds the page where the word appeared and writes down the page number. The second head adds one to that number and turns to the next page.
>
> The result is the same induction rule, built in a different way. Here the first head works on the **query** side (Q-composition), not on the key side. This needs position vectors in the stream; the paper's own small models have none, so they could only use the key-side trick.
>
> For us it is a warning. Two models can do the same thing with different circuits. A test such as the repeated random tokens finds the behaviour; only the weights show which circuit does it. In our model the weights point to the key side: head 0.3's note gives the largest lift, and removing it breaks the head.

> [!TAKEAWAYS]
> - The story predicts two matrices close to the identity: one that copies, one that matches. Head 1.6 scores +1.00 on both.
> - Without its helper's note, head 1.6 has no sign of matching: its direct score is −0.64.
> - Switch off head 0.3, and head 1.6 loses the place: its induction score falls from 0.67 to 0.06.
> - Switch off either head, and the loss on repeated text jumps from 3.41 to more than 11 nats.
> - An attention pattern alone misleads. The dull head below is half of the circuit, and other models can build the same skill in another way.

## Check yourself

<details>
<summary>Head 0.3 was switched off. Why did head 1.6 fail, although nobody touched it?</summary>

It searches for a note that head 0.3 writes. Without this note, the right place hardly stands out.

</details>

<details>
<summary>Head 1.6 was switched off, but its attention pattern stayed the same. Why?</summary>

The pattern is computed before the output. We replaced only what the head writes.

</details>

<details>
<summary>Is it circular to pick heads by strong K-composition and then find positive eigenvalues?</summary>

No. A strong link could also be negative or mixed. The first number says how much one head reads the other. The second says in which way.

</details>

**Try it yourself.** Compute the positivity score of a matrix with eigenvalues 3, 1 and −1. ($$3/5=0.6$$.) Can you now say that the head copies each word? (No. You must [look at the words](circuits-what-the-copy-score-says.md) too.)

Next: the paper left something out, the largest part of a real model. What came [after the paper](part-7-after-the-paper.md)?

<details>
<summary>Run it yourself</summary>

The script [`circuits_part6.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part6.py) runs every real-model test of these four pages. [`circuits_part6_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part6_toy.py) builds the three-token induction circuit by hand. Both run on the CPU; the first one took a few minutes while other jobs ran on the same machine.

```bash
pip install torch "transformer_lens<4"
python circuits_part6.py        # writes results/part6.json and results/part6_stdout.txt
python circuits_part6_toy.py    # writes results/part6_toy.json
```

<figure><img src="/img/papers/circuits/p6-run.png" alt="Terminal output of circuits_part6.py: the model, the loss on both copies of the repeated random tokens, the previous-token and induction scores of every head, the two patterns on a short sequence, the eigenvalue positivity of the OV circuits and of the K-composition terms, and the composition scores" loading="lazy" /><figcaption>The first part of the output of circuits_part6.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/p6-toy-run.png" alt="Terminal output of circuits_part6_toy.py: the hand-built induction circuit on the sequence a b c a, its K-composition term, and eigenvalue positivity on three 2 by 2 matrices" loading="lazy" /><figcaption>The output of circuits_part6_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Checking the Mechanistic Theory" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [the follow-up paper on induction heads](https://arxiv.org/abs/2209.11895) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

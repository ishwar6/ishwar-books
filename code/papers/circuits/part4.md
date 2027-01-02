---
title: "Three Words Make a Rule"
description: "If Ralph came earlier and the text now says R, say alph. A model with one layer is a giant pile of such cards. We read some of them from the weights, and then watch one at work."
part: 4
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

{{FIG:p4_skip|The prompt "My friend Ralph called me today", a new line, a quote mark and "R". Head 0.0 stands on the last token "R" (the destination). Its QK side reads back to " Ralph" (the source) with weight 0.59. In total, the head raises the logit of the piece "alph" (the out token) by 8.18, and 7.67 of this comes through " Ralph".}}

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

<!--PAGE
slug: circuits-heads-that-copy
title: "Most Heads Copy"
description: "Words come back. The cheapest trick for a text model is to repeat what it read, but only where it fits. We read this habit from the weights, and meet heads that care only about distance."
covers: "Copying / Primitive In-Context Learning, Primarily Positional Attention Heads"
-->

Guess a word that will come later on this page. "Head" is a safe bet, because you have just read it. Words that appeared once tend to come again.

Small models find this out by themselves. In a model with one layer, most attention heads spend most of their strength on one habit: repeat what you have read.

To see it, we need the two tables of a head. The **QK circuit** says which earlier word (the **source**) a head reads when it stands on the present word (the **destination**). The **OV circuit** says which next words (the **out** words) go up when a word is read. Together they make a [rule of three words](part-4-one-layer-models.md).

## Copying {§Copying / Primitive In-Context Learning}

The paper looks at the largest entries of the two tables. The first thing it finds is copying.

> [!PAPER] · Copying / Primitive In-Context Learning
> [![The paragraph saying that most heads in one-layer models dedicate an enormous fraction of their capacity to copying: the OV circuit makes an attended token raise its own probability, and the QK circuit only attends back to tokens which could plausibly be next](/img/papers/circuits/p4-copying.png)](/img/papers/circuits/p4-copying.png)
>
> **What it says:** "most attention heads in one layer models dedicate an enormous fraction of their capacity to copying". The OV circuit makes a token, if attended to, "increase the probability of that token", and of similar tokens. The QK circuit "only attends back to tokens which could plausibly be the next token". So tokens are copied, but "only to places where bigram-ish statistics make them seem plausible".
>
> **What it means:**
>
> Copying is the cheapest useful trick for a text model. Words repeat. If a story mentions "Ralph" once, "Ralph" will probably come again. A head that says "whatever I read, predict it again" wins often.
>
> But copying blindly would be silly. After "the", a name can come, but after "Ralph" another "Ralph" rarely follows at once. So the QK circuit adds a filter: stand only on tokens after which the copied word fits. "Bigram-ish statistics" means exactly this: is "destination, then source" a pair that often appears in text?
>
> The two cards share the work. The OV card says "repeat what you read". The QK card says "read only words that could come next here".

The paper shows examples as a table. Each row fixes one source token. It lists the destinations that attend to it most (QK) and the out tokens it raises most (OV).

> [!PAPER] · Copying / Primitive In-Context Learning
> [![The paper's table of large QK and OV entries: source perfect with destinations are, looks and out tokens perfect, super; source large with out tokens large, small; source two with out tokens two, three, four; source lambda with destinations ending in backslash; source nbsp with destinations ending in ampersand; source Great with destinations The, the](/img/papers/circuits/p4-fig-copying.png)](/img/papers/circuits/p4-fig-copying.png)
>
> **What it says:** for each source token, the table shows the top destination tokens and the top out tokens, and two example skip-trigrams. Examples: "perfect... are perfect", "large... contains small", "two... One two". `lambda... $\\lambda` seems to be the model learning LaTeX. `nbsp... >&nbsp` seems to be the model learning HTML escape codes.
>
> **What it means:**
>
> Read one row at a time, left to right. Take the row "two". Say " two" appeared earlier, and the model now stands on " One" or " has". Then the head raises " two", " three" and " four". The out column holds the copied word and its cousins.
>
> The LaTeX row is a nice surprise. In LaTeX, Greek letters are written with a backslash: `\lambda`. When the model stands on a backslash and "lambda" appeared earlier, it predicts "lambda" again. A very specific habit of a typesetting language fell out of a general copying rule.

We can make this table for our own model. For each source token, our script takes one column of each circuit of a head and lists the top entries. Positions and biases are left out.

```text
== 2. SKIP-TRIGRAMS READ FROM THE WEIGHTS: fix a source, top destinations (QK) and top out tokens (OV)
  head 0.0  source ' perfect'  dest [' looks', 'Exper', ' look', ' equally', "'),"]  out ['sembled', 'perfect', ' perfect', ' perfection', 'Perfect']
  head 0.0  source ' Ralph'    dest ['R', 'Van', ' Van', ' van', 'J']  out ['alph', ' MERCHANTABILITY', ' Ralph', ' deprec', ' deduction']
  head 0.6  source ' couldn'   dest [' they', ' we', ' technicians', ' They', ' We']  out [' couldn', ' hadn', ' wasn', ' didn', ' seemed']
  head 0.7  source ' Paris'    dest ['Sche', 'Pal', ' protector', '()`', ' Dou']  out ['Germ', ' Frankfurt', ' Amsterdam', ' Milan', ' Lyon']
```

{{FIG:p4_tables|Our version of the paper's table, for attn-only-1l. Head 0.0 reads " perfect" and raises "perfect"; it reads " Ralph" and raises "alph". Head 0.6 reads " couldn" from " they" or " we" and raises " couldn", " hadn", " wasn". Head 0.7 reads " Paris" and raises other cities, such as Frankfurt and Amsterdam.}}

Several rows look like the paper's. Head 0.0 reads " perfect" from the destination " looks" and raises " perfect": "a perfect ... looks perfect". It reads " large" and raises "large" and "small", the same pair as in the paper (that row of our output is in the full log). Head 0.6 raises " couldn" and its cousins " hadn", " wasn", " didn". Head 0.7 does not copy the word itself. It reads " Paris" and raises other European cities.

The destination columns are noisier. Some make sense (" they" and " we" before " couldn"), and some are pieces of code. There is also a warning from the paper: "QK weights aren't comparable between different query vectors". Each destination has its own softmax.

Does the copying show in the predictions of the whole model? We changed one word of a prompt and measured the probability of the next token:

```text
== 3. SKIP-TRIGRAMS AT WORK IN THE WHOLE MODEL (probability of the next token)
  'My friend Ralph called me today.\n"R'     p('alph') = 0.8278   |   'My friend Bob called me today.\n"R'     p('alph') = 0.0203
  'We visited Ralph and his dog.\n"R'        p('alph') = 0.7899   |   'We visited Tom and his dog.\n"R'        p('alph') = 0.0154
  'The perfect gift for her. It looks'       p(' perfect') = 0.0492   |   'The nice gift for her. It looks'        p(' perfect') = 0.0030
```

With "Ralph" earlier in the text, the model gives "alph" a probability of 0.83 after "R". With "Bob" instead, it gives 0.02. A single earlier word moved the guess by a factor of 40. With "perfect" earlier, " perfect" after "It looks" goes from 0.0030 to 0.0492, 16 times higher.

### Copying words that are split in two

The "Ralph" example uses a detail of tokenization that the paper explains.

> [!PAPER] · Copying / Primitive In-Context Learning
> [![The paragraphs explaining that tokenizers merge spaces onto the start of words, so a rare word like Ralph is one token with a space but splits into R and alph without one, and that some heads attend from the fragment R back to the full word and predict alph](/img/papers/circuits/p4-tokenization.png)](/img/papers/circuits/p4-tokenization.png)
>
> **What it says:** "Tokenizers typically merge spaces onto the start of words". So " Ralph" with a space is one token. Without the space, after a quote for example, "Ralph" splits into "R" and "alph". Some heads specialise in this case. On the fragment "R" they "attend back to tokens which might be the complete word with a space" and predict the rest, "alph". The paper notes that this is like a very special case of the induction heads of two-layer models.
>
> **What it means:**
>
> A tokenizer is trained on ordinary text, where most words follow a space. So it learns " Ralph" with its space as one token. Without the space, as after an opening quote, the same name is rare. The tokenizer then cuts it into pieces it knows.
>
> For the model this is a puzzle. The token "R" alone tells almost nothing. But if " Ralph" appeared earlier, the rest of the word is easy to guess. The head solves the puzzle with one skip-trigram: "[ Ralph] ... [R] → [alph]".
>
> The source and the out token are not the same token here, yet this is still copying. The head copies the rest of a word it has seen. Our head 0.0 does exactly this, with weight 0.59 on " Ralph" and a total push of 8.18 on "alph".

> [!PAPER] · Copying / Primitive In-Context Learning
> [![The paper's second table: source indy with destination C and out indy; source Pike with destination P and out ike; source Ralph with destination R and out alph; source Lloyd with destination L and out loyd; source Pixmap with destination P and Q and out ixmap and Canvas](/img/papers/circuits/p4-fig-ralph.png)](/img/papers/circuits/p4-fig-ralph.png)
>
> **What it says:** more large entries of the two circuits. "Ralph" has destination "R" and out "alph". "Lloyd" has "L" and "loyd". "Pike" has "P" and "ike". "Pixmap" has "P" and "ixmap".
>
> **What it means:**
>
> Every row has the same shape. The destination is the first letter of the source, and the out token is the rest of the word. The head has learned to finish a word that it saw earlier in full.
>
> Look at the "indy" row: its destinations are "C", "V" and "R". The head may finish "Cindy", but it raises "indy" after any of these letters. This is the first hint of [a bug](circuits-skip-trigram-bugs.md).

### A very simple kind of in-context learning

The paper sums up the copying patterns in four forms and gives them a bigger name.

> [!PAPER] · Copying / Primitive In-Context Learning
> [![The paper's four primitive in-context learning patterns, b...a → b, b...a → b prime, ab...a → b and ab...a → b prime, with examples, and the paragraph calling them a very primitive in-context learning](/img/papers/circuits/p4-patterns.png)](/img/papers/circuits/p4-patterns.png)
>
> **What it says:** four abstract patterns: [b]...[a]→[b] (the token itself, as in " two"... " One" → " two"), [b]...[a]→[b′] (a similar token, " two"... " has" → " three"), [ab]...[a]→[b] (finish a split word, "Ralph"... "R" → "alph"), and [ab]...[a]→[b′]. "All of these can be seen as a kind of very primitive in-context learning". The paper adds that two-layer models have "a much more interesting and powerful algorithm".
>
> **What it means:**
>
> The prime in $$b'$$ means "a token like $$b$$": another number, another spelling, another city. So the four patterns are: copy the word, copy a cousin of the word, finish a split word, finish it with a cousin.
>
> Why call this learning? The model's weights do not change while it reads. Yet its guess after "R" depends on a name that appeared several tokens earlier. The model uses the text it has seen to predict better. That is the meaning of "in-context".
>
> "Primitive" is fair. The head copies a token because the token appeared, not because the text before it repeats. A stronger algorithm, [the induction head](part-6-induction-heads.md), needs two layers.

> [!DEFINITION] In-context learning
> A model's ability to do better on a text because of what appeared earlier in that same text, with no change to its weights. Copying a name that was mentioned before is the simplest case. Following examples given in a prompt is a richer case.

## Heads that look at position {§Primarily Positional Attention Heads}

So far each head chose its source by content. Some heads choose by distance.

> [!PAPER] · Primarily Positional Attention Heads
> [![The paragraph saying that one-layer models tend to have a small number of attention heads that are primarily positional, strongly preferring certain relative positions, and that the head shown either attends to the present token or the previous token](/img/papers/circuits/p4-positional.png)](/img/papers/circuits/p4-positional.png)
>
> **What it says:** "the one-layer models tend to have a small number of attention heads that are primarily positional, strongly preferring certain relative positions". The example head "either attends to the present token or the previous token".
>
> **What it means:**
>
> A positional head is like a person who always reads the word just before the current one, whatever it is. Its QK circuit is mostly about positions, not tokens. So the token tables do not describe where it looks.
>
> Why would a model want such a head? A head that reads the previous token sees two tokens at once: the previous one and, through the stream, the current one. That lets the model build patterns of two tokens back, like a trigram with no gap.

> [!PAPER] · Primarily Positional Attention Heads
> [![The paper's table for primarily positional heads: source corresponding with out tokens to, for, with; source coinc with out tokens with, closely; source couldn with out tokens resist, compete, stand; source shouldn with out tokens have, be, remain](/img/papers/circuits/p4-fig-positional.png)](/img/papers/circuits/p4-fig-positional.png)
>
> **What it says:** for a positional head, the destination column just reads "Primarily Positional". The out tokens still make sense. " corresponding" → " to", " couldn" → " resist" or " stand", and " shouldn" → " have" or " be".
>
> **What it means:**
>
> Look at "couldn". The tokenizer cuts "couldn't" into two tokens, " couldn" and "'t". So the next real word comes two tokens after " couldn". Standing on "'t", a head that reads one token back sees " couldn" and can predict " resist": "couldn't resist".
>
> So a positional head acts like a short-range bigram. It extends the table of word pairs by a token or two. "coinc" is the same story: "coinc|ides" is two tokens, and the head predicts " with" after them.

We can find positional heads in our model without any text. The QK circuit has a part that comes from the position embeddings alone. Our script feeds the head only the position embeddings, with the query at position 200, and reads the attention it gives to each earlier position. We also measured the real pattern on 1,000 tokens of text, an early version of the first page of this series.

```text
  attention from the position embeddings alone (query at position 200; weight on the same token, 1 back, 2 back):
    head 0.1: [0.913, 0.087, 0.0]
    head 0.2: [0.557, 0.334, 0.071]
    head 0.5: [0.936, 0.064, 0.0]
    head 0.7: [0.88, 0.119, 0.001]
```

{{FIG:p4_positional|Attention weight by distance for the eight heads. Left: from the position embeddings alone, heads 0.1, 0.5 and 0.7 put 0.91, 0.94 and 0.88 on the token itself and the rest on the token before; head 0.2 spreads over 0, 1 and 2 back. Right: on real text, the same four heads put the most weight one token back (head 0.5: 0.26), while heads 0.0, 0.3, 0.4 and 0.6 put about 0.02 or less on each near distance.}}

Four of the eight heads lean on position, and three of them match the paper's example: "the present token or the previous token". On real text the content also counts, and the start-of-text token takes some weight. Still, head 0.5 gives 0.16 to the token itself and 0.26 to the token before, on average. The copying heads 0.0, 0.3 and 0.4 give these near tokens less than 0.03.

What do the positional heads write? Their OV circuits look like the paper's table:

```text
  OV of head 0.5, source ' corresponding' -> [' to', 'rians', ' thereto', 'ements', 'ments']
  OV of head 0.5, source ' couldn'       -> ['t', 'yon', 'pute', 'itate', 'receive']
  OV of head 0.1, source ' couldn'       -> [' thereof', ' resist', ' guessed', ' blame', 'って']
```

Head 0.5 reads " corresponding" and raises " to", the same pair as in the paper. It reads " couldn" and raises "t". With a curly apostrophe, our tokenizer cuts the word into three pieces, and "t" is the last one. Head 0.1 raises " resist" for " couldn", as in the paper, though its top entry " thereof" is noise.

> [!TAKEAWAYS]
> - Most heads of a one-layer model copy. Their OV circuit raises the word they read, or its cousins.
> - Their QK circuit is a filter: read only words that could come next here.
> - Some heads finish split words: after "R" they look for " Ralph" and say "alph".
> - This is the simplest kind of **in-context learning**: better guesses from the same text, with fixed weights.
> - A few heads choose mainly by distance. On real text, head 0.5 gives 0.42 of its weight to the present token and the one before.

## Check yourself

<details>
<summary>Blind copying would be a bad habit. What stops it?</summary>

The QK circuit. A head reads a word only from places after which this word could come.

</details>

<details>
<summary>Why does a model get better at a text while it reads, when its weights never change?</summary>

Its heads read the earlier words of this text. The rule "repeat what you read" is fixed, but what it repeats depends on the text.

</details>

<details>
<summary>Why would a model keep a head that only looks one token back?</summary>

Such a head sees the previous token and, through the stream, the present one. Together they say more than the present token alone.

</details>

**Try it yourself.** Take any page of a story and mark each name. How often does a name that appeared once come back? This is the habit that the copying heads live from.

Next: the same two tables that make copying cheap also make [some mistakes unavoidable](circuits-skip-trigram-bugs.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Copying / Primitive In-Context Learning" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-skip-trigram-bugs
title: "Keep in Bay: Bugs You Can Predict"
description: "A head that has learned keep in mind and keep at bay must also push keep in bay. We derive the mistake from one fraction, and then measure it in a real head."
covers: "Other Interesting Skip-Trigrams, Skip-Trigram Bugs"
-->

*"You need to keep this in ..."* You think: mind. But when one head of our model reads "keep", it pushes "bay" three times as strongly as "mind".

It is not badly trained. It has learned "keep at bay" and "keep in mind", and it cannot store the two without mixing them. The paper saw this from the shape of the equations, before running any text. This page follows the argument and then tests it.

The setting: a one-layer model holds rules of three words, **[source] ... [destination] → [out]**. In "keep ... in → mind", the source is "keep", the destination is "in", and the out word is "mind". A head stores such a rule in [two separate tables](part-4-one-layer-models.md). One says how much the destination reads the source. The other says what reading the source does to the out words.

## Not only copying {§Other Interesting Skip-Trigrams}

Copying is the most common pattern, but not the only one. The paper lists skip-trigrams for Python, HTML, LaTeX, URLs and English. Two of them:

> [!PAPER] · Other Interesting Skip-Trigrams
> [![Two items of the paper's list: in LaTeX, left ... backslash → right, because every left command needs a matching right command; in English, common phrases like keep ... in → mind, at → bay, under → wraps](/img/papers/circuits/p4-other.png)](/img/papers/circuits/p4-other.png)
>
> **What it says:** in LaTeX, every `\left` needs a matching `\right`, so the model predicts "left … \ → right". In English, the model learns common phrases, such as "keep … [in → mind / at → bay / under → wraps]".
>
> **What it means:**
>
> The LaTeX rule shows how much a skip-trigram can do. The head does not count brackets. It only notices that "left" appeared somewhere earlier and that the current token is a backslash. That is enough to make "right" more likely, and it is right most of the time.
>
> The "keep" phrases are idioms: "keep in mind", "keep at bay", "keep under wraps". The source " keep" can be several tokens back: "keep *these things* in mind". A plain bigram from "in" cannot know which idiom is coming, but a skip-trigram can. Hold on to these three idioms. They are the paper's main example of a bug.

Our model knows the idioms too. "You need to keep this in" gets " mind" with probability 0.64. "You need to keep the dogs at" gets " bay" with probability 0.32, and " bay" is its first choice.

## Skip-trigram bugs {§Skip-Trigram "Bugs"}

> [!PAPER] · Skip-Trigram "Bugs"
> [![The paragraph explaining that one-layer models represent skip-trigrams in a factored form, like a function f(a, b, c) = f1(a, b) f2(a, c), so a head that raises keep ... in mind and keep ... at bay must also raise keep ... in bay and keep ... at mind](/img/papers/circuits/p4-bugs.png)](/img/papers/circuits/p4-bugs.png)
>
> **What it says:** one-layer models store skip-trigrams in a "factored form" split between the QK and OV circuits, "like representing a function $$f(a,b,c)=f_1(a,b)f_2(a,c)$$". "They can't really capture the three way interactions flexibly". A head that raises "keep… in mind" and "keep… at bay" must also raise "keep… in bay" and "keep… at mind". This is a good trade on balance, but "in some sense, a bug".
>
> **What it means:**
>
> Go back to the radio station. The listener controls the volume, but the song is fixed. A head that reads " keep" plays one song: "raise *mind*, raise *bay*, raise *wraps*". It cannot play "mind" for the listener "in" and "bay" for the listener "at".
>
> The function in the paper says the same in symbols. Here $$a$$ is the source, $$b$$ the destination and $$c$$ the out token. The part $$f_1(a,b)$$ is the attention, which depends on source and destination. The part $$f_2(a,c)$$ is the OV entry, which depends on source and out token. No part depends on destination and out token together.
>
> Why accept this? A full table of all three tokens would need $$48{,}262^3$$ entries, about $$10^{14}$$. The factored form needs only two tables of size $$48{,}262^2$$, and they are stored as low-rank products. The model trades some accuracy for an enormous saving.

Let us write the product out. Let $$A^h_{b\leftarrow a}$$ be the attention weight from destination $$b$$ to source $$a$$. Let $$M^h_{c,a}$$ be the entry of the OV circuit for out token $$c$$ and source $$a$$. The push on $$c$$ is

$$
\Delta\,\text{logit}_c(b)=A^h_{b\leftarrow a}\;M^h_{c,a}
$$

Now compare two out tokens, $$c_1$$ and $$c_2$$, at the same destination. Divide one push by the other:

$$
\frac{\Delta\,\text{logit}_{c_2}(b)}{\Delta\,\text{logit}_{c_1}(b)}=\frac{A^h_{b\leftarrow a}\,M^h_{c_2,a}}{A^h_{b\leftarrow a}\,M^h_{c_1,a}}=\frac{M^h_{c_2,a}}{M^h_{c_1,a}}
$$

The attention cancels. The ratio between the two pushes depends only on the source, never on the destination. That is the bug in one line.

**A tiny example.** Let the OV column of " keep" raise " mind" by 2 and " bay" by 6. After " in", the head reads " keep" with weight 0.5. After " at", it reads " keep" with weight 0.8. Then:

{{FIG:p4_factored|Left: what the text needs. After "keep ... in", mind should be high and bay low; after "keep ... at", the other way round. Right: what one head gives with toy numbers. After "in": mind 0.5 × 2 = 1.0 and bay 0.5 × 6 = 3.0. After "at": mind 1.6 and bay 4.8. Bay is three times mind in both rows.}}

The head can change how loud it is, but not which idiom it prefers. If it is tuned for "keep at bay", it also says "bay" after "keep in".

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_volume"></div><figcaption>Two last words, two possible next words. The text needs high towers on one diagonal. One head can only make a whole row louder, so bay stays three times as high as mind in both. Switch between the two pictures.</figcaption></figure>

### Two heads can do what one cannot

Write the pushes as a small table, with one row for each destination and one column for each out word. One head gives

$$
\begin{matrix}&\text{mind}&\text{bay}\\\text{in}&1.0&3.0\\\text{at}&1.6&4.8\end{matrix}
$$

The second row is the first row times 1.6. This is always so for one head and one source: each row is the same song at another volume. Such a table has rank 1.

The text needs another kind of table: "mind" high only after "in", and "bay" high only after "at". No row is a multiple of the other, so one head cannot hold it. But two heads can. Let head A read " keep" only from " in", with weight 0.5, and raise only " mind", by 4. Let head B read " keep" only from " at", with weight 0.8, and raise only " bay", by 6. Their pushes add up:

$$
\begin{matrix}&\text{mind}&\text{bay}\\\text{in}&0.5\times4=2.0&0\\\text{at}&0&0.8\times6=4.8\end{matrix}
$$

So each exact idiom costs a head. A model has few heads and many idioms, and it prefers the cheap form with the bugs.

> [!PAPER] · Skip-Trigram "Bugs"
> [![The paper's table of bugs: source Pixmap gives the correct Pixmap and QCanvas but also the bug PCanvas; source Lloyd gives Lloyd and Catherine but also Cloyd and Latherine; source keep gives keep in mind, keep at bay and keep under wraps but also keep in bay, keep at wraps and keep under mind](/img/papers/circuits/p4-fig-bugs.png)](/img/papers/circuits/p4-fig-bugs.png)
>
> **What it says:** three sources with their "correct" and "bug" skip-trigrams. " Pixmap" gives "Pixmap" and "QCanvas", but also "PCanvas". " Lloyd" gives "Lloyd" and "Catherine", but also "Cloyd" and "Latherine". " keep" gives "in mind", "at bay" and "under wraps", but also "in bay", "at wraps" and "under mind".
>
> **What it means:**
>
> Each row is one head and one source. The middle columns are the two cards: the destinations it reads from, and the out tokens it raises. The bug column mixes them: any destination with any out token.
>
> "Latherine" is a lovely bug. The paper guesses that the text was about Catherine Lloyd Burns. The head learned to raise "loyd" after "L" and "atherine" after "C". But it cannot keep the two apart. After "L" it raises "atherine" a little too.

**On the real model.** Our head 0.2 has exactly the paper's " keep" row. Here is its OV column for " keep" and its QK column for " keep":

```text
== 5. A SKIP-TRIGRAM BUG: head 0.2 and " keep"
  OV column " keep": {' mind': 3.64, ' bay': 8.89, ' toes': 6.55, ' wraps': 2.71, ' forefront': 9.41}  (median over all tokens -0.09); top [' forefront', ' bay', '\n                   ', ' foreseeable', ' toes', ' slipping']
  QK column " keep": {' in': 1.78, ' at': 2.77, ' on': 1.74, ' under': 1.51, ' going': 3.58}  (median 0.12); top destinations [' looking', ' going', ' coming', ' searching', ' trying', ' happy']
```

The OV column is a list of idiom endings: "in the forefront", "at bay", "on your toes", "in mind", "under wraps". The typical entry is about zero, and these sit far above it. The QK column likes " in", " at", " on" and " under", and even more " going" and " looking" ("keep going", "keep looking").

Now the bug. We ran two prompts and measured what head 0.2 adds through the " keep" position alone:

```text
  'You need to keep this in': head 0.2 puts 0.27 on " keep"; through " keep" it pushes mind +1.78, bay +5.28  (ratio bay/mind 2.96); whole head: mind +3.17, bay +4.76
      whole model: p(mind) = 0.6416, p(bay) = 0.000014; top 3 [' mind', ' the', ' your']; head 0.7 pushes mind +4.45
  'You need to keep the dogs at': head 0.2 puts 0.38 on " keep"; through " keep" it pushes mind +2.43, bay +7.19  (ratio bay/mind 2.96); whole head: mind +2.49, bay +7.49
      whole model: p(mind) = 0.0000, p(bay) = 0.318783; top 3 [' bay', ' the', ' home']; head 0.7 pushes mind +2.03
```

{{FIG:p4_keep|Head 0.2's push through the source " keep". In "You need to keep this in", it reads keep with weight 0.27 and pushes mind by 1.78 and bay by 5.28. In "You need to keep the dogs at", it reads keep with weight 0.38 and pushes mind by 2.43 and bay by 7.19. The ratio bay / mind is 2.96 in both prompts.}}

This is the factored form, with real numbers. The ratio of the two pushes is 2.96 in both prompts. It must be equal: " keep" stands at the same place in both, so the head reads the same vector. (The table above gives $$8.89/3.64=2.44$$. It leaves out the position vector, which lowers the push on " mind".)

The destination changed the volume (0.27 or 0.38), but not the song. After "keep this in", the head raises the wrong idiom through " keep": " bay" by 5.28 and " mind" by only 1.78. It reads other tokens too, and in total it gives " bay" 4.76 and " mind" 3.17.

Yet the whole model gets it right: " mind" has probability 0.64 and " bay" only 0.000014. Other paths fix the bug. The bigram table knows that "in mind" is common and "in bay" is rare. Head 0.7 also pushes " mind" by 4.45. This is the "fungibility" warning in action: to judge one head, you must look at the rest of the model too.

The paper calls these bugs an early example of "using interpretability to understand model failures". The mistake was predicted from the shape of the weights, before running any text. Our run adds one detail: the bug is real in the head, but the rest of the model can hide it.

> [!TAKEAWAYS]
> - One head stores a rule as a product: $$f(a,b,c)=f_1(a,b)\,f_2(a,c)$$. Nothing in it depends on destination and out word together.
> - So the ratio of two pushes depends only on the source. The destination sets the volume, not the song.
> - Through " keep", our head 0.2 pushes " bay" 2.96 times as much as " mind", after "keep this in" and after "keep the dogs at".
> - Two heads can store two idioms cleanly. One head cannot.
> - The bug is in the head. In the whole model, other paths hide it: " mind" still gets probability 0.64.

## Check yourself

<details>
<summary>Why does the attention weight cancel in the ratio?</summary>

Both pushes come from the same source and the same destination, so both have the same weight in front.

</details>

<details>
<summary>The head is wrong after "keep this in", but the model is right. How?</summary>

Other terms add their votes. The direct path knows that "in bay" is rare, and head 0.7 pushes " mind" by 4.45.

</details>

<details>
<summary>Why does a model accept such bugs?</summary>

A table for all triples would need about $$10^{14}$$ entries. Two tables of pairs are far smaller, and they are right most of the time.

</details>

**Try it yourself.** A head's OV column for " keep" raises " mind" by 2 and " wraps" by 3. After " under" it reads " keep" with weight 0.6. Compute both pushes. Which one wins after " in", if the weight there is 0.1?

(1.2 and 1.8. " wraps" wins again, 0.3 to 0.2.)

Next: reading single entries is slow. Is there [one number that tells you whether a head copies](circuits-eigenvalues-find-copying.md)?

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Skip-Trigram Bugs" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-eigenvalues-find-copying
title: "One Number That Says This Head Copies"
description: "A table with 2.33 billion entries, and we want one number from it. Eigenvalues give it: they tell you whether what goes into a head comes back out."
covers: "Summarizing OV/QK Matrices, Detecting Copying Behavior"
-->

A head reads " cat" and says " cat" louder. That is copying, and you can see it in one column of its table. But the table has 48,262 columns, and there are eight heads. Nobody will read them all.

So the paper looks for one number for each head that says: "this one copies". It comes from an old idea of linear algebra, the eigenvalue. Here we build it from a table of two words.

The table in question is the **OV circuit** of a head: $$M=W_{\mathrm{U}} W_{\mathrm{OV}} W_{\mathrm{E}}$$. Its column for a word tells you how much each possible next word goes up [when the head reads that word](circuits-qk-and-ov-read-as-words.md).

## Making the tables smaller {§Summarizing OV/QK Matrices}

> [!PAPER] · Summarizing OV/QK Matrices
> [![The paragraph saying the expanded OV and QK matrices are enormous, with three reasons to expect better summaries: they are extremely low-rank, individual entries hint at cluster structure such as names attended from by and places from from, and copying is widespread](/img/papers/circuits/p4-summarizing.png)](/img/papers/circuits/p4-summarizing.png)
>
> **What it says:** the expanded matrices are "enormous, with easily billions of entries". Three reasons suggest that simpler summaries exist. They are "extremely low-rank": 50,000 × 50,000 but only rank $$d_\text{head}$$. Entries hint at "cluster structure": in one head, names have top queries like " by" and places have top queries like " from". And "Copying behavior is widespread in OV matrices".
>
> **What it means:**
>
> The first reason is the strongest. Each 512 × 512 matrix of a head [has rank 64](circuits-two-matrices-are-the-whole-head.md). The 48,262 × 48,262 circuit is that matrix with the embedding and the unembedding on its two sides. So its rank is still at most 64. A huge table that is really made of 64 directions should have a short description.
>
> The second reason is about groups. If all names behave alike and all places behave alike, the table has blocks. Our head 0.3 does this: on " in" it [looks back at places](circuits-qk-and-ov-read-as-words.md), and on " see" at names of people.

> [!DEFINITION] Rank
> The rank of a matrix is the number of independent directions its outputs can take. A 48,262 × 48,262 matrix of rank 64 can only produce outputs that are mixtures of 64 fixed vectors. It can be stored as two thin matrices, 48,262 × 64 and 64 × 48,262.

## Detecting copying with eigenvalues {§Detecting Copying Behavior}

> [!PAPER] · Detecting Copying Behavior
> [![The paragraphs saying copying is about mapping the same vector to itself, so it may fit a summary statistic, but that copying is a more complex concept than it first appears, as some heads copy gender, plurality or tense](/img/papers/circuits/p4-detect.png)](/img/papers/circuits/p4-detect.png)
>
> **What it says:** copying is "mapping the same vector to itself": a token raises its own probability. So it should fit some "summary statistic". But the right definition is hard to pin down. In slightly larger models, some heads copy "some mixture of gender, plurality, and tense". "So copying is actually a more complex concept than it might first appear."
>
> **What it means:**
>
> A copying head is a mirror: what goes in comes back out. For a matrix, "comes back out" has an exact meaning in linear algebra. That is why the paper hopes for a clean test.
>
> But think of a head that reads "she" and raises "her". Nothing is copied token by token. Still, the information "female" was copied. So the paper is careful: "copying" can mean the same token, a similar token, or the same property. Any one number will capture only some of these.

The exact meaning of "comes back out" is an eigenvector.

> [!DEFINITION] Eigenvector and eigenvalue
> A vector $$v$$ is an **eigenvector** of a square matrix $$M$$ if multiplying by $$M$$ only stretches it: $$Mv=\lambda v$$. The number $$\lambda$$ is its **eigenvalue**. If $$\lambda$$ is positive, $$M$$ keeps the direction of $$v$$; if negative, it flips it. Some matrices also have **complex** eigenvalues, which mean a rotation rather than a stretch.

> [!PAPER] · Detecting Copying Behavior
> [![The paragraphs proposing eigenvalues: for an OV circuit, a positive real eigenvalue means a combination of tokens that raises the logits of those same tokens; random matrices have as many positive as negative eigenvalues and many complex ones, but copying requires positive eigenvalues](/img/papers/circuits/p4-eigen.png)](/img/papers/circuits/p4-eigen.png)
>
> **What it says:** take an OV circuit $$M=W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$. An eigenvector with a positive eigenvalue is a combination of tokens "which increases the linear combination of logits of those same tokens". It is like a set of tokens which "mutually increase their own probability". A random matrix has an "equal number of positive and negative eigenvalues", and many complex ones. But "copying requires positive eigenvalues".
>
> **What it means:**
>
> An OV circuit takes tokens in and gives logits out, and both sides are indexed by the same 48,262 tokens. So it is a square matrix, and "the same vector" makes sense on both sides. An eigenvector is a group of tokens. A positive eigenvalue says: read this group, and the head raises this same group.
>
> The paper's examples of groups: all plural words, all words starting with one letter, or all spellings of one word (" Ralph", "Ralph", "RALPH"). An eigenvector can also have plus and minus parts, like "male words up, female words down". Then reading a male word raises male words and lowers female ones.
>
> Random matrices have no reason to prefer positive eigenvalues. So if a head has almost only positive ones, training made it so, and copying is the natural reason.

**A tiny example.** Take a vocabulary of two tokens, " cat" and " Cat". A head reads one of them and raises it by 2, and the other one by 1. Its OV circuit is

$$
M=\begin{bmatrix}2&1\\1&2\end{bmatrix}
$$

Try the vector $$v=(1,1)$$, "both spellings together". Then $$Mv=(2+1,\;1+2)=(3,3)=3v$$. So $$v$$ is an eigenvector with eigenvalue 3. The other eigenvector is $$(1,-1)$$ with eigenvalue 1. Both eigenvalues are positive: this head copies.

Now a head that swaps: reading " cat" raises " cats", and reading " cats" raises " cat". Its matrix is $$\begin{bmatrix}0&1\\1&0\end{bmatrix}$$, with eigenvalues $$+1$$ and $$-1$$. The vector $$(1,1)$$ is kept, but $$(1,-1)$$ is flipped. This head does not copy; it moves between two tokens. A third head, $$\begin{bmatrix}0&-1\\1&0\end{bmatrix}$$, raises token 2 when it reads token 1 and lowers token 1 when it reads token 2. Its eigenvalues are $$+i$$ and $$-i$$, complex, because the matrix turns vectors instead of stretching them.

{{FIG:rk4_eigen|The three small heads. An eigenvector keeps its line. In the copying head, the arrow comes out longer and points the same way: eigenvalue 3. In the swapping head, this arrow comes out backwards: eigenvalue −1. The turning head sends each arrow to another line, so its eigenvalues are complex.}}

> [!DEFINITION] Complex number
> A number $$x+iy$$ with two parts, where $$i$$ is a number with $$i^2=-1$$. It can be drawn as a point in a plane: $$x$$ to the right, $$y$$ up. A real number is a point on the horizontal line. The **size** $$|x+iy|$$ is the distance from the centre, $$\sqrt{x^2+y^2}$$.

### One number for each head

The paper collapses all the eigenvalues of a head into one number. Add up the eigenvalues, and divide by the sum of their sizes:

$$
\text{copy score}=\frac{\sum_i\lambda_i}{\sum_i|\lambda_i|}
$$

Read it this way. The bottom adds up the sizes of the eigenvalues. The top adds them with their signs, so positive and negative ones cancel, and complex pairs $$x\pm iy$$ lose their imaginary parts. If every eigenvalue is positive, top and bottom are equal and the score is 1. If every one is negative, the score is −1. A random mix gives about 0.

For our three small heads: the copying head has eigenvalues 3 and 1, so the score is $$(3+1)/(3+1)=1$$. The swap head has $$+1$$ and $$-1$$: $$(1-1)/(1+1)=0$$. The rotating head has $$+i$$ and $$-i$$: the top is 0, so the score is 0.

### A trick to get the eigenvalues

A real OV circuit is 48,262 × 48,262. Finding all its eigenvalues directly would take a very long time. But the circuit is a product of a tall and a wide matrix, and a fact of linear algebra makes it small:

$$
M=\underbrace{(W_{\mathrm{U}} W_{\mathrm{O}})}_{48{,}262\times64}\;\underbrace{(W_{\mathrm{V}} W_{\mathrm{E}})}_{64\times48{,}262},\qquad \text{non-zero eigenvalues of }PQ=\text{non-zero eigenvalues of }QP
$$

Here $$P=W_{\mathrm{U}} W_{\mathrm{O}}$$ and $$Q=W_{\mathrm{V}} W_{\mathrm{E}}$$. The product $$QP$$ is only 64 × 64. So the 48,262 × 48,262 circuit has 64 eigenvalues that matter, and all the others are zero.

**A tiny example.** Let $$P=(1,2,0)$$ as a column and $$Q=(1,1,1)$$ as a row. Then $$PQ$$ is a 3 × 3 matrix with rows $$(1,1,1)$$, $$(2,2,2)$$ and $$(0,0,0)$$. Its eigenvalues are 3, 0 and 0. And $$QP=1+2+0=3$$, a 1 × 1 matrix with the single eigenvalue 3. The same non-zero eigenvalue, from a much smaller matrix.

**On the real model.** Our script checks the trick on a piece of head 0.0 small enough to do both ways: 300 tokens.

```text
  check on a 300-token piece of head 0.0: 300 x 300 has 300 eigenvalues; the 64 largest match the 64 x 64 ones to 3.8e-13; the other 236 are at most 6.8e-14
```

The 64 large eigenvalues agree to 0.0000000000004, and the other 236 are zero up to rounding. So the 64 × 64 matrix gives the full answer.

> [!TAKEAWAYS]
> - The OV circuit has the same words on both sides, so we can ask: does a group of words come back out?
> - A positive eigenvalue means yes: read the group, and the same group goes up. A negative one means it goes down.
> - The **copy score** is $$\sum\lambda_i/\sum|\lambda_i|$$. It is 1 if all eigenvalues are positive, and about 0 for a random matrix.
> - The circuit is a product of a tall and a wide matrix. So a 64 × 64 matrix has all of its non-zero eigenvalues.
> - Copying has many meanings: the same word, a cousin, or a property such as plural. One number cannot show them all.

## Check yourself

<details>
<summary>What is the copy score of a head with eigenvalues 4, 1 and −5?</summary>

The top is $$4+1-5=0$$, so the score is 0.

</details>

<details>
<summary>Why do pairs like +i and −i add nothing to the top of the score?</summary>

They cancel. But their sizes count at the bottom, so turning lowers the score.

</details>

<details>
<summary>Why are at most 64 of the 48,262 eigenvalues not zero?</summary>

The whole circuit passes through the 64 numbers of the head. Its rank is at most 64.

</details>

**Try it yourself.** Take $$M=\begin{bmatrix}3&1\\1&3\end{bmatrix}$$. Multiply it by $$(1,1)$$ and by $$(1,-1)$$. What are the eigenvalues, and what is the copy score? (4 and 2, so the score is 1.)

Next: we compute the score for real heads, and find [where it can fool us](circuits-what-the-copy-score-says.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Detecting Copying Behavior" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

<!--PAGE
slug: circuits-what-the-copy-score-says
title: "What the Copy Score Says, and Where It Fools You"
description: "The paper counts ten copying heads out of twelve. We count six out of eight. Then we build a matrix with a perfect score that lowers the very word it reads."
covers: "Detecting Copying Behavior, Do We Fully Understand One-Layer Models?"
-->

Here is a small matrix with a perfect copy score of 1. Let it read word 1, and it pushes word 1 **down**. Something is wrong with the score, or with what we think it says.

The score sums up one head in one number. The head's **OV circuit** is a table: read this word, and these words go up. Its **eigenvalues** say whether groups of words come back out with the same sign. The **copy score** is $$\sum\lambda_i/\sum|\lambda_i|$$: 1 if all are positive, near 0 if they are mixed. [Another page](circuits-eigenvalues-find-copying.md) builds it step by step.

First we use the score on real heads. Then we break it. At the end we ask the larger question: do we now understand a one-layer model?

### What the paper found, and what we find

> [!PAPER] · Detecting Copying Behavior
> [![The paper's figure: eigenvalues of the OV circuits of the twelve first-layer heads in polar plots; ten of the twelve have mostly positive eigenvalues, circled on the right side; two heads have eigenvalues spread on both sides; a reference disk shows the eigenvalues of randomly initialised weights, spread evenly](/img/papers/circuits/p4-fig-eigs.png)](/img/papers/circuits/p4-fig-eigs.png)
>
> **What it says:** "10/12 of layer 1 heads have mostly positive OV eigenvalues, and appear to significantly perform copying". The plots use "a log scale to represent magnitude". For randomly initialised weights the eigenvalues spread over the whole disk, which is "very different from what we randomly expect".
>
> **What it means:**
>
> Each small circle is one head. Each dot is one eigenvalue, placed by its direction: right means positive, left means negative, up and down mean complex. The distance from the centre is the size, on a log scale, because sizes range over many powers of ten.
>
> The ten circled heads have nearly all their dots on the right. The two heads at the far left have dots everywhere. The random disk at the side is the baseline: no side is preferred. The contrast between the circled heads and the disk is the evidence.

We drew the same picture for our model `attn-only-1l`, with one random head added for comparison:

{{FIG:p4_eigs|The 64 non-zero eigenvalues of the OV circuit of each head of attn-only-1l, and of one random head. Dots on the right are positive. Heads 0.0, 0.3, 0.4, 0.6 and 0.7 have nearly all their dots on the right (copy scores +1.00, +1.00, +0.97, +0.91, +0.97); head 0.2 has most (+0.71); heads 0.1 and 0.5 lean left (−0.42, −0.37); the random head is spread evenly (about 0).}}

> [!PAPER] · Detecting Copying Behavior
> [![The paper's histogram of the twelve heads by the copy score, the sum of eigenvalues over the sum of their absolute values: nine heads near 1, one near 0.8, one near 0.15 and one near -0.25; and the sentence that 10 out of 12 heads are significantly copying](/img/papers/circuits/p4-hist.png)](/img/papers/circuits/p4-hist.png)
>
> **What it says:** the paper collapses each head to the score $$\sum_i\lambda_i/\sum_i|\lambda_i|$$ and draws a histogram. "It appears that 10 out of 12 heads are significantly copying!" This "agrees with qualitative inspection of the expanded weights".
>
> **What it means:**
>
> The histogram has one tall bar at the right end, near 1, with nine heads in it. One more head sits near 0.8. Two heads are near 0 or below. So in the paper's 12-head model, copying is the main job of most heads.
>
> "Agrees with qualitative inspection" means that reading the top entries by hand found the same copying heads. The score is cheap: one 64 × 64 calculation per head.

Here is our model, all eight heads:

```text
  head 0.0: copy score sum(l)/sum(|l|) = +0.998; 64/64 with positive real part (26 real and positive, 38 complex); trace 353,117 = sum of diagonal 353,117
  head 0.1: copy score sum(l)/sum(|l|) = -0.418; 21/64 with positive real part (3 real and positive, 54 complex); trace -26,596 = sum of diagonal -26,596
  head 0.2: copy score sum(l)/sum(|l|) = +0.707; 42/64 with positive real part (14 real and positive, 46 complex); trace 93,844 = sum of diagonal 93,844
  head 0.3: copy score sum(l)/sum(|l|) = +1.000; 64/64 with positive real part (16 real and positive, 48 complex); trace 358,507 = sum of diagonal 358,507
  head 0.4: copy score sum(l)/sum(|l|) = +0.974; 61/64 with positive real part (19 real and positive, 44 complex); trace 235,602 = sum of diagonal 235,602
  head 0.5: copy score sum(l)/sum(|l|) = -0.365; 15/64 with positive real part (5 real and positive, 52 complex); trace -19,782 = sum of diagonal -19,782
  head 0.6: copy score sum(l)/sum(|l|) = +0.915; 61/64 with positive real part (13 real and positive, 50 complex); trace 155,782 = sum of diagonal 155,782
  head 0.7: copy score sum(l)/sum(|l|) = +0.970; 57/64 with positive real part (17 real and positive, 46 complex); trace 121,358 = sum of diagonal 121,358
  20 random Gaussian heads of the same shapes: copy score from -0.035 to +0.070 (mean -0.002); positive real part 29 to 35 of 64; complex 54 to 60 of 64
```

{{FIG:p4_copyscore|The copy score of every head of attn-only-1l: 0.0 +1.00, 0.3 +1.00, 0.4 +0.97, 0.7 +0.97, 0.6 +0.91, 0.2 +0.71, 0.5 −0.37, 0.1 −0.42. The thin dashed band around zero shows 20 random heads of the same shapes, from −0.035 to +0.070.}}

Six of our eight heads score above 0.7, and four score 0.97 or more. Twenty random heads of the same shapes all score between −0.035 and +0.070. Training clearly pushed most heads towards copying, as in the paper's model.

The two heads with negative scores, 0.1 and 0.5, are [positional heads](circuits-heads-that-copy.md#heads-that-look-at-position). They do not copy: they look one token back and predict what comes next, like "couldn" → "t". This matches the paper's picture, where most heads copy and a few do something else.

Heads 0.2 and 0.7 also lean on position, but their copy scores are high. Where a head looks (QK) and what it writes (OV) are two separate questions.

### Where the score can fool you

> [!PAPER] · Detecting Copying Behavior
> [![The paragraph warning that not all matrices with positive eigenvalues are copying: eigenvectors are not necessarily orthogonal, so a matrix with all positive eigenvalues can map some tokens to lower their own logits; positive eigenvalues mean copying on average, strong evidence but not dispositive proof](/img/papers/circuits/p4-pathological.png)](/img/papers/circuits/p4-pathological.png)
>
> **What it says:** copying matrices must have positive eigenvalues, but the reverse is not certain. "A matrix's eigenvectors aren't necessarily orthogonal". So a matrix with all positive eigenvalues can "map some tokens to decreasing the logits of that same token". Positive eigenvalues mean "copying on average". They are strong evidence, but not a "dispositive proof" (a final proof).
>
> **What it means:**
>
> Eigenvectors at right angles behave nicely: each token splits cleanly into eigenvector parts. Eigenvectors at a narrow angle do not. Then a token can be a big plus of one eigenvector and a big minus of another, and the stretches can work against each other.
>
> So a score of 1 says the head copies groups of tokens on average. It does not promise that every single token is copied.

**A tiny example.** Take this OV circuit of two tokens:

$$
M=\begin{bmatrix}-1&6\\-1&4\end{bmatrix}
$$

Its eigenvalues are 2 and 1, both positive, so its copy score is 1. You can check one: $$M\,(2,1)=(-2+6,\;-2+4)=(4,2)=2\,(2,1)$$. But look at the first column: reading token 1 gives the logits $$(-1,-1)$$. Token 1 **lowers** its own logit. The two eigenvectors, $$(2,1)$$ and $$(3,1)$$, point almost the same way: the angle between them is only 8.1 degrees. That narrow angle is what lets the matrix "copy on average" while one token does the opposite.

### Other ways to measure copying

> [!PAPER] · Detecting Copying Behavior
> [![The paragraph listing other ways to formalise copying: the diagonal, how often a token raises its own probability most or among the top k, and the fact that the sum of eigenvalues equals the trace equals the sum of the diagonal; and the choice to keep the eigenvalue-based statistic](/img/papers/circuits/p4-trace.png)](/img/papers/circuits/p4-trace.png)
>
> **What it says:** one could also "look at the diagonal": how each token changes its own probability. Or ask how often a token raises itself more than any other token, or is among the top $$k$$. All these measures are linked, because "the sum of the eigenvalues is equal to the trace is equal to the sum of the diagonal". The paper keeps the "eigenvalue-based summary statistic".
>
> **What it means:**
>
> The diagonal entry $$M_{t,t}$$ answers the simplest question: if the head reads token $$t$$, does $$t$$ go up? The top-1 test is stricter: is $$t$$ the token that goes up most?
>
> The link is a classic fact of linear algebra. The **trace** of a matrix, the sum of its diagonal, always equals the sum of its eigenvalues. So the top of the copy score is just the sum of all "does $$t$$ raise itself?" numbers. The measures look at the same matrix from different sides.

The fact is easy to check. Take $$\begin{bmatrix}2&1\\1&2\end{bmatrix}$$, a small copying head. Its diagonal is $$(2,2)$$ with sum 4, and its eigenvalues are 3 and 1, also sum 4. For the tricky matrix, $$-1+4=3=2+1$$. For the real heads, the printout shows the trace of the 64 × 64 matrix. Next to it is the sum of all 48,262 diagonal entries of the full circuit.

They agree in every head: for head 0.0, both are 353,117.

Our script also computed the other measures:

| Head | Copy score | Diagonal > 0 | Top-1 self | Top-5 self |
|---|---|---|---|---|
| 0.0 | +0.998 | 0.99 | 0.37 | 0.51 |
| 0.1 | −0.418 | 0.37 | 0.00 | 0.00 |
| 0.2 | +0.707 | 0.91 | 0.00 | 0.01 |
| 0.3 | +1.000 | 0.98 | 0.34 | 0.43 |
| 0.4 | +0.974 | 0.96 | 0.26 | 0.34 |
| 0.5 | −0.365 | 0.38 | 0.00 | 0.00 |
| 0.6 | +0.915 | 0.92 | 0.12 | 0.21 |
| 0.7 | +0.970 | 0.96 | 0.00 | 0.02 |

"Diagonal > 0" is the share of all 48,262 tokens that raise their own logit. "Top-1 self" and "top-5 self" use tokens 1,000 to 2,999. They ask: is the token itself the first, or among the first five, tokens it raises?

Most measures agree, but look at head 0.7. Its copy score is 0.97, and 96% of tokens raise themselves. Yet a token is almost never its own top output: top-1 is 0.00. Here is why: on " Paris", head 0.7 raises Frankfurt, Amsterdam and Milan, not Paris. It copies the kind of token, "a city", not the token. This is exactly the paper's warning that copying "is actually a more complex concept than it might first appear".

## Do we understand one-layer models? {§Do We "Fully Understand" One-Layer Models?}

The paper ends its study of one-layer models with an honest question.

> [!PAPER] · Do We "Fully Understand" One-Layer Models?
> [![The paragraphs saying we now understand the simplified model the way one understands a giant linear regression or a large database: there is no longer any algorithmic mystery, but there is far too much there to hold the model in one's head; and that a single attention layer is mostly a generalized linear model](/img/papers/circuits/p4-fully.png)](/img/papers/circuits/p4-fully.png)
>
> **What it says:** we understand the one-layer model the way "one might look at the weights of a giant linear regression" or a large database. "There's no longer any algorithmic mystery." But "there's far too much there for one to hold the model in their head". Since one-layer networks are generalized linear models, perhaps it is not surprising that "a single attention layer is mostly one as well".
>
> **What it means:**
>
> Think of a phone book. You understand completely how it works: find the name, read the number. There is no mystery. But you do not know all the numbers in it, and you could not recite them.
>
> That is where one-layer models stand now. We know the mechanism exactly: look back with the QK table, change the logits with the OV table. We can predict its bugs from that mechanism. But the tables hold 37.3 billion numbers, and no one can keep them in mind.
>
> The last sentence lowers the drama on purpose. A regression is a weighted sum of inputs. A one-layer attention model, with the pattern held fixed, is a weighted sum of skip-trigram tables. The surprising things begin with two layers, where heads can work together.

> [!DEFINITION] Generalized linear model
> A model whose output is a fixed simple function (such as a softmax) of a weighted sum of its inputs. A linear regression and a logistic regression are examples. Its weights can be read one by one: "this input raises the output by this much". The paper's point is that a one-layer attention model is close to this kind of model.

> [!TAKEAWAYS]
> - In the paper's model, 10 of 12 heads copy. In ours, six of eight score above 0.7. Random heads stay within ±0.07.
> - Our two heads with negative scores lean on position. But two other such heads, 0.2 and 0.7, score high.
> - A perfect score means copying **on average**. With eigenvectors at a narrow angle, a single word can still lower itself.
> - Head 0.7 scores 0.97, but it is almost never the read word that goes up most. It copies "a city", not " Paris".
> - We understand one-layer models like a phone book: no mystery in how it works, far too much content to remember.

## Check yourself

<details>
<summary>Why does the sum of the diagonal equal the top of the copy score?</summary>

The sum of the diagonal is the trace, and the trace of a matrix is always the sum of its eigenvalues.

</details>

<details>
<summary>A head has a score of 0.97, and its top-1 share is 0.00. How can both be true?</summary>

Almost every word raises itself a little, but other words of the same kind go up more. Paris raises Frankfurt more than Paris.

</details>

<details>
<summary>In what sense is there "no algorithmic mystery" left?</summary>

We know each step: look back with the QK table, change the scores with the OV table. What remains is the huge content of the tables.

</details>

**Try it yourself.** Check the second eigenvector of the tricky matrix $$\begin{bmatrix}-1&6\\-1&4\end{bmatrix}$$. Multiply it by $$(3,1)$$. Which eigenvalue do you get? ($$(-3+6,\,-3+4)=(3,1)$$, so it is 1.)

Next: with a second layer, heads can [read what other heads wrote](part-5-two-layer-models.md).

<details>
<summary>Run it yourself</summary>

The two scripts behind these five pages are [`circuits_part4.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part4.py) for every real-model number and [`circuits_part4_toy.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/circuits/circuits_part4_toy.py) (the hand-sized examples). They use TransformerLens 3.x and `attn-only-1l` on the CPU. The positional measurement reads 1,000 tokens of a saved text, `results/part4_text.md`.

```bash
pip install torch "transformer_lens<4"
python circuits_part4.py        # writes results/part4.json and results/part4_stdout.txt
python circuits_part4_toy.py    # writes results/part4_toy.json
```

<figure><img src="/img/papers/circuits/p4-run.png" alt="Terminal output of circuits_part4.py: the size of the circuits, the skip-trigram tables of heads 0.0, 0.6 and 0.7, the prompts with Ralph and perfect, the positional heads, the keep bug of head 0.2, the 64 by 64 eigenvalue trick, and the copy score of every head" loading="lazy" /><figcaption>The real output of circuits_part4.py.</figcaption></figure>

<figure><img src="/img/papers/circuits/p4-toy-run.png" alt="Terminal output of circuits_part4_toy.py: the factored keep example, the eigenvalues of the copy, swap, rotation and pathological matrices, and AB versus BA" loading="lazy" /><figcaption>The real output of circuits_part4_toy.py.</figcaption></figure>

</details>

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Detecting Copying Behavior" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)

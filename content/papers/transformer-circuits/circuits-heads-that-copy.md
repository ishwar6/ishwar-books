---
title: "Most Heads Copy"
description: "Words come back. The cheapest trick for a text model is to repeat what it read, but only where it fits. We read this habit from the weights, and meet heads that care only about distance."
part: 4.2
covers: "Copying / Primitive In-Context Learning, Primarily Positional Attention Heads"
date: 2026-10-17
tags: [interpretability, transformers, skip-trigrams, copying, eigenvalues, circuits]
---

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

<figure class="fig"><svg viewBox="0 0 800 220" role="img" aria-label="A table of skip-trigrams read from the weights. head 0.0, source perfect: destinations looks, -Exper, look; out -sembled, -perfect, perfect; head 0.0, source Ralph: destinations -R, -Van, Van; out -alph, MERCHANTABILITY, Ralph; head 0.6, source couldn: destinations they, we, technicians; out couldn, hadn, wasn; head 0.7, source Paris: destinations -Sche, -Pal, protector; out -Germ, Frankfurt, Amsterdam"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">Large entries of the QK and OV circuits of attn-only-1l (from the weights only)</text><text class="t-tick t-strong" x="24.0" y="52.0" text-anchor="start">head</text><text class="t-tick t-strong" x="84.0" y="52.0" text-anchor="start">source</text><text class="t-tick t-strong" x="184.0" y="52.0" text-anchor="start">top destinations (QK)</text><text class="t-tick t-strong" x="480.0" y="52.0" text-anchor="start">top out tokens (OV)</text><line class="axis" x1="24" y1="60" x2="776" y2="60"/><text class="t-tick" x="24.0" y="84.0" text-anchor="start">0.0</text><text class="t-mono" x="84.0" y="84.0" text-anchor="start">perfect</text><text class="t-mono" x="184.0" y="84.0" text-anchor="start">looks, -Exper, look</text><text class="t-mono" x="480.0" y="84.0" text-anchor="start">-sembled, -perfect, perfect</text><text class="t-tick" x="24.0" y="118.0" text-anchor="start">0.0</text><text class="t-mono" x="84.0" y="118.0" text-anchor="start">Ralph</text><text class="t-mono" x="184.0" y="118.0" text-anchor="start">-R, -Van, Van</text><text class="t-mono" x="480.0" y="118.0" text-anchor="start">-alph, MERCHANTABILITY, Ralph</text><text class="t-tick" x="24.0" y="152.0" text-anchor="start">0.6</text><text class="t-mono" x="84.0" y="152.0" text-anchor="start">couldn</text><text class="t-mono" x="184.0" y="152.0" text-anchor="start">they, we, technicians</text><text class="t-mono" x="480.0" y="152.0" text-anchor="start">couldn, hadn, wasn</text><text class="t-tick" x="24.0" y="186.0" text-anchor="start">0.7</text><text class="t-mono" x="84.0" y="186.0" text-anchor="start">Paris</text><text class="t-mono" x="184.0" y="186.0" text-anchor="start">-Sche, -Pal, protector</text><text class="t-mono" x="480.0" y="186.0" text-anchor="start">-Germ, Frankfurt, Amsterdam</text></svg><figcaption>Our version of the paper's table, for attn-only-1l. Head 0.0 reads " perfect" and raises "perfect"; it reads " Ralph" and raises "alph". Head 0.6 reads " couldn" from " they" or " we" and raises " couldn", " hadn", " wasn". Head 0.7 reads " Paris" and raises other cities, such as Frankfurt and Amsterdam.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 800 354" role="img" aria-label="Two tables of attention weight by distance for the eight heads. From the position embeddings alone, heads 0.1, 0.5 and 0.7 put 0.91, 0.94 and 0.88 on the token itself and the rest on the token before; head 0.2 puts 0.56, 0.33 and 0.07 on distances 0, 1 and 2; the other heads spread almost evenly. On real text the same four heads put the most weight on distances 0 and 1, for example head 0.5 0.16 and 0.26."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Where each head looks, by distance (0 = the token itself, 1 = the token before)</text><text class="t-note" x="24.0" y="60.0" text-anchor="start">From positions alone (query at position 200)</text><text class="t-tick" x="117.0" y="76.0" text-anchor="middle">0</text><text class="t-tick" x="163.0" y="76.0" text-anchor="middle">1</text><text class="t-tick" x="209.0" y="76.0" text-anchor="middle">2</text><text class="t-tick" x="84.0" y="103.0" text-anchor="end">head 0.0</text><g class="mark"><title>head 0.0, 0 back: 0.064</title><rect class="cell" x="95" y="83" width="44" height="30" rx="3" style="fill-opacity:0.064"/></g><text class="t-cell" x="117.0" y="102.0" text-anchor="middle">0.06</text><g class="mark"><title>head 0.0, 1 back: 0.065</title><rect class="cell" x="141" y="83" width="44" height="30" rx="3" style="fill-opacity:0.065"/></g><text class="t-cell" x="163.0" y="102.0" text-anchor="middle">0.07</text><g class="mark"><title>head 0.0, 2 back: 0.056</title><rect class="cell" x="187" y="83" width="44" height="30" rx="3" style="fill-opacity:0.056"/></g><text class="t-cell" x="209.0" y="102.0" text-anchor="middle">0.06</text><text class="t-tick" x="84.0" y="135.0" text-anchor="end">head 0.1</text><g class="mark"><title>head 0.1, 0 back: 0.913</title><rect class="cell" x="95" y="115" width="44" height="30" rx="3" style="fill-opacity:0.913"/></g><text class="t-cell on" x="117.0" y="134.0" text-anchor="middle">0.91</text><g class="mark"><title>head 0.1, 1 back: 0.087</title><rect class="cell" x="141" y="115" width="44" height="30" rx="3" style="fill-opacity:0.087"/></g><text class="t-cell" x="163.0" y="134.0" text-anchor="middle">0.09</text><g class="mark"><title>head 0.1, 2 back: 0.000</title><rect class="cell" x="187" y="115" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="209.0" y="134.0" text-anchor="middle">0.00</text><text class="t-tick" x="84.0" y="167.0" text-anchor="end">head 0.2</text><g class="mark"><title>head 0.2, 0 back: 0.557</title><rect class="cell" x="95" y="147" width="44" height="30" rx="3" style="fill-opacity:0.557"/></g><text class="t-cell on" x="117.0" y="166.0" text-anchor="middle">0.56</text><g class="mark"><title>head 0.2, 1 back: 0.334</title><rect class="cell" x="141" y="147" width="44" height="30" rx="3" style="fill-opacity:0.334"/></g><text class="t-cell" x="163.0" y="166.0" text-anchor="middle">0.33</text><g class="mark"><title>head 0.2, 2 back: 0.071</title><rect class="cell" x="187" y="147" width="44" height="30" rx="3" style="fill-opacity:0.071"/></g><text class="t-cell" x="209.0" y="166.0" text-anchor="middle">0.07</text><text class="t-tick" x="84.0" y="199.0" text-anchor="end">head 0.3</text><g class="mark"><title>head 0.3, 0 back: 0.031</title><rect class="cell" x="95" y="179" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="117.0" y="198.0" text-anchor="middle">0.03</text><g class="mark"><title>head 0.3, 1 back: 0.032</title><rect class="cell" x="141" y="179" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="163.0" y="198.0" text-anchor="middle">0.03</text><g class="mark"><title>head 0.3, 2 back: 0.031</title><rect class="cell" x="187" y="179" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="209.0" y="198.0" text-anchor="middle">0.03</text><text class="t-tick" x="84.0" y="231.0" text-anchor="end">head 0.4</text><g class="mark"><title>head 0.4, 0 back: 0.013</title><rect class="cell" x="95" y="211" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="117.0" y="230.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.4, 1 back: 0.014</title><rect class="cell" x="141" y="211" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="163.0" y="230.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.4, 2 back: 0.014</title><rect class="cell" x="187" y="211" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="209.0" y="230.0" text-anchor="middle">0.01</text><text class="t-tick" x="84.0" y="263.0" text-anchor="end">head 0.5</text><g class="mark"><title>head 0.5, 0 back: 0.936</title><rect class="cell" x="95" y="243" width="44" height="30" rx="3" style="fill-opacity:0.936"/></g><text class="t-cell on" x="117.0" y="262.0" text-anchor="middle">0.94</text><g class="mark"><title>head 0.5, 1 back: 0.064</title><rect class="cell" x="141" y="243" width="44" height="30" rx="3" style="fill-opacity:0.064"/></g><text class="t-cell" x="163.0" y="262.0" text-anchor="middle">0.06</text><g class="mark"><title>head 0.5, 2 back: 0.000</title><rect class="cell" x="187" y="243" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="209.0" y="262.0" text-anchor="middle">0.00</text><text class="t-tick" x="84.0" y="295.0" text-anchor="end">head 0.6</text><g class="mark"><title>head 0.6, 0 back: 0.105</title><rect class="cell" x="95" y="275" width="44" height="30" rx="3" style="fill-opacity:0.105"/></g><text class="t-cell" x="117.0" y="294.0" text-anchor="middle">0.10</text><g class="mark"><title>head 0.6, 1 back: 0.097</title><rect class="cell" x="141" y="275" width="44" height="30" rx="3" style="fill-opacity:0.097"/></g><text class="t-cell" x="163.0" y="294.0" text-anchor="middle">0.10</text><g class="mark"><title>head 0.6, 2 back: 0.079</title><rect class="cell" x="187" y="275" width="44" height="30" rx="3" style="fill-opacity:0.079"/></g><text class="t-cell" x="209.0" y="294.0" text-anchor="middle">0.08</text><text class="t-tick" x="84.0" y="327.0" text-anchor="end">head 0.7</text><g class="mark"><title>head 0.7, 0 back: 0.880</title><rect class="cell" x="95" y="307" width="44" height="30" rx="3" style="fill-opacity:0.880"/></g><text class="t-cell on" x="117.0" y="326.0" text-anchor="middle">0.88</text><g class="mark"><title>head 0.7, 1 back: 0.119</title><rect class="cell" x="141" y="307" width="44" height="30" rx="3" style="fill-opacity:0.119"/></g><text class="t-cell" x="163.0" y="326.0" text-anchor="middle">0.12</text><g class="mark"><title>head 0.7, 2 back: 0.001</title><rect class="cell" x="187" y="307" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="209.0" y="326.0" text-anchor="middle">0.00</text><text class="t-note" x="420.0" y="60.0" text-anchor="start">Real text, 1,000 tokens (mean weight)</text><text class="t-tick" x="513.0" y="76.0" text-anchor="middle">0</text><text class="t-tick" x="559.0" y="76.0" text-anchor="middle">1</text><text class="t-tick" x="605.0" y="76.0" text-anchor="middle">2</text><text class="t-tick" x="651.0" y="76.0" text-anchor="middle">3</text><text class="t-tick" x="480.0" y="103.0" text-anchor="end">head 0.0</text><g class="mark"><title>head 0.0, 0 back: 0.017</title><rect class="cell" x="491" y="83" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="513.0" y="102.0" text-anchor="middle">0.02</text><g class="mark"><title>head 0.0, 1 back: 0.021</title><rect class="cell" x="537" y="83" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="559.0" y="102.0" text-anchor="middle">0.02</text><g class="mark"><title>head 0.0, 2 back: 0.019</title><rect class="cell" x="583" y="83" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="605.0" y="102.0" text-anchor="middle">0.02</text><g class="mark"><title>head 0.0, 3 back: 0.019</title><rect class="cell" x="629" y="83" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="651.0" y="102.0" text-anchor="middle">0.02</text><text class="t-tick" x="480.0" y="135.0" text-anchor="end">head 0.1</text><g class="mark"><title>head 0.1, 0 back: 0.107</title><rect class="cell" x="491" y="115" width="44" height="30" rx="3" style="fill-opacity:0.107"/></g><text class="t-cell" x="513.0" y="134.0" text-anchor="middle">0.11</text><g class="mark"><title>head 0.1, 1 back: 0.152</title><rect class="cell" x="537" y="115" width="44" height="30" rx="3" style="fill-opacity:0.152"/></g><text class="t-cell" x="559.0" y="134.0" text-anchor="middle">0.15</text><g class="mark"><title>head 0.1, 2 back: 0.072</title><rect class="cell" x="583" y="115" width="44" height="30" rx="3" style="fill-opacity:0.072"/></g><text class="t-cell" x="605.0" y="134.0" text-anchor="middle">0.07</text><g class="mark"><title>head 0.1, 3 back: 0.034</title><rect class="cell" x="629" y="115" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="651.0" y="134.0" text-anchor="middle">0.03</text><text class="t-tick" x="480.0" y="167.0" text-anchor="end">head 0.2</text><g class="mark"><title>head 0.2, 0 back: 0.056</title><rect class="cell" x="491" y="147" width="44" height="30" rx="3" style="fill-opacity:0.056"/></g><text class="t-cell" x="513.0" y="166.0" text-anchor="middle">0.06</text><g class="mark"><title>head 0.2, 1 back: 0.115</title><rect class="cell" x="537" y="147" width="44" height="30" rx="3" style="fill-opacity:0.115"/></g><text class="t-cell" x="559.0" y="166.0" text-anchor="middle">0.12</text><g class="mark"><title>head 0.2, 2 back: 0.095</title><rect class="cell" x="583" y="147" width="44" height="30" rx="3" style="fill-opacity:0.095"/></g><text class="t-cell" x="605.0" y="166.0" text-anchor="middle">0.10</text><g class="mark"><title>head 0.2, 3 back: 0.074</title><rect class="cell" x="629" y="147" width="44" height="30" rx="3" style="fill-opacity:0.074"/></g><text class="t-cell" x="651.0" y="166.0" text-anchor="middle">0.07</text><text class="t-tick" x="480.0" y="199.0" text-anchor="end">head 0.3</text><g class="mark"><title>head 0.3, 0 back: 0.009</title><rect class="cell" x="491" y="179" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="513.0" y="198.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.3, 1 back: 0.015</title><rect class="cell" x="537" y="179" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="559.0" y="198.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.3, 2 back: 0.015</title><rect class="cell" x="583" y="179" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="605.0" y="198.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.3, 3 back: 0.013</title><rect class="cell" x="629" y="179" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="651.0" y="198.0" text-anchor="middle">0.01</text><text class="t-tick" x="480.0" y="231.0" text-anchor="end">head 0.4</text><g class="mark"><title>head 0.4, 0 back: 0.007</title><rect class="cell" x="491" y="211" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="513.0" y="230.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.4, 1 back: 0.007</title><rect class="cell" x="537" y="211" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="559.0" y="230.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.4, 2 back: 0.008</title><rect class="cell" x="583" y="211" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="605.0" y="230.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.4, 3 back: 0.009</title><rect class="cell" x="629" y="211" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="651.0" y="230.0" text-anchor="middle">0.01</text><text class="t-tick" x="480.0" y="263.0" text-anchor="end">head 0.5</text><g class="mark"><title>head 0.5, 0 back: 0.157</title><rect class="cell" x="491" y="243" width="44" height="30" rx="3" style="fill-opacity:0.157"/></g><text class="t-cell" x="513.0" y="262.0" text-anchor="middle">0.16</text><g class="mark"><title>head 0.5, 1 back: 0.260</title><rect class="cell" x="537" y="243" width="44" height="30" rx="3" style="fill-opacity:0.260"/></g><text class="t-cell" x="559.0" y="262.0" text-anchor="middle">0.26</text><g class="mark"><title>head 0.5, 2 back: 0.098</title><rect class="cell" x="583" y="243" width="44" height="30" rx="3" style="fill-opacity:0.098"/></g><text class="t-cell" x="605.0" y="262.0" text-anchor="middle">0.10</text><g class="mark"><title>head 0.5, 3 back: 0.041</title><rect class="cell" x="629" y="243" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="651.0" y="262.0" text-anchor="middle">0.04</text><text class="t-tick" x="480.0" y="295.0" text-anchor="end">head 0.6</text><g class="mark"><title>head 0.6, 0 back: 0.015</title><rect class="cell" x="491" y="275" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="513.0" y="294.0" text-anchor="middle">0.01</text><g class="mark"><title>head 0.6, 1 back: 0.022</title><rect class="cell" x="537" y="275" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="559.0" y="294.0" text-anchor="middle">0.02</text><g class="mark"><title>head 0.6, 2 back: 0.021</title><rect class="cell" x="583" y="275" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="605.0" y="294.0" text-anchor="middle">0.02</text><g class="mark"><title>head 0.6, 3 back: 0.020</title><rect class="cell" x="629" y="275" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="651.0" y="294.0" text-anchor="middle">0.02</text><text class="t-tick" x="480.0" y="327.0" text-anchor="end">head 0.7</text><g class="mark"><title>head 0.7, 0 back: 0.069</title><rect class="cell" x="491" y="307" width="44" height="30" rx="3" style="fill-opacity:0.069"/></g><text class="t-cell" x="513.0" y="326.0" text-anchor="middle">0.07</text><g class="mark"><title>head 0.7, 1 back: 0.206</title><rect class="cell" x="537" y="307" width="44" height="30" rx="3" style="fill-opacity:0.206"/></g><text class="t-cell" x="559.0" y="326.0" text-anchor="middle">0.21</text><g class="mark"><title>head 0.7, 2 back: 0.105</title><rect class="cell" x="583" y="307" width="44" height="30" rx="3" style="fill-opacity:0.105"/></g><text class="t-cell" x="605.0" y="326.0" text-anchor="middle">0.10</text><g class="mark"><title>head 0.7, 3 back: 0.045</title><rect class="cell" x="629" y="307" width="44" height="30" rx="3" style="fill-opacity:0.050"/></g><text class="t-cell" x="651.0" y="326.0" text-anchor="middle">0.04</text></svg><figcaption>Attention weight by distance for the eight heads. Left: from the position embeddings alone, heads 0.1, 0.5 and 0.7 put 0.91, 0.94 and 0.88 on the token itself and the rest on the token before; head 0.2 spreads over 0, 1 and 2 back. Right: on real text, the same four heads put the most weight one token back (head 0.5: 0.26), while heads 0.0, 0.3, 0.4 and 0.6 put about 0.02 or less on each near distance.</figcaption></figure>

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


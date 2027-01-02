---
title: "Heavily Compressed Attention: One Card for 128 Tokens"
description: "The second kind of attention in DeepSeek-V4 presses so hard that a token can read every finished card. With the window, the sink and the turning trick that make both kinds work."
part: 5
covers: "§2.3.2 with equations 20 to 26, Figure 4, §2.3.3 with equation 27, §3.4.3"
date: 2027-01-01
tags: [deepseek, attention, kv-cache, positional-encoding, llm]
---

Some questions need one exact page. "Where is the key?" is such a question.

Other questions need no page at all, but a feeling for the whole year. "Was this a happy summer?" For that, Mira has a second, much smaller box. One card covers 128 pages. There are so few cards that Mira can simply read all that are finished.

This second box is Heavily Compressed Attention, or **HCA**. V4 does not choose a box for each question. Every question goes through all layers, and the kind of each layer is fixed. Only the first two layers of Flash have no box, just the newest tokens in full.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="An illustration. Left: a green card, one for every 4 pages, still has the line about the key. Right: a violet card, one for every 128 pages, has lost it."><text class="sk-t sk-c3 sk-b" x="150" y="34" font-size="22" text-anchor="middle">one card per 4 pages</text><text class="sk-t sk-c4 sk-b" x="450" y="34" font-size="22" text-anchor="middle">one card per 128 pages</text><path class="sk-l0 sk-dash" d="M298.4 13 C302 74.5, 300.6 134.7, 298.8 315 M299.6 13.9 C300.4 119.3, 301.7 224.8, 299.9 315.4"/><path class="sk-f3" d="M44 60L256 60Q264 60 264 68L264 202Q264 210 256 210L44 210Q36 210 36 202L36 68Q36 60 44 60Z"/><path class="sk-l3" d="M44.8 61.7 C85.9 57.8, 130.3 58.6, 255.7 61.1 M43.8 59.1 C123.1 58.4, 200.9 59.8, 256.3 59.1 M256 60 C263.1 58.1, 264 61.3, 264.9 66.5 M255.8 60.4 C260.1 61.2, 262.8 63.4, 265.1 69.4 M264.3 66.1 C263.4 100.5, 264.7 132.4, 262 204 M264.3 68.3 C264.3 98, 263.6 126.2, 263 201.9 M264 202 C264.7 205.4, 259.9 212.1, 254.8 209.7 M265.1 200.5 C265.3 207.6, 261 210.1, 255.9 212 M254.8 210.3 C173.8 209.2, 90.5 210.8, 45.9 211.5 M256.5 210.9 C197.9 210.2, 137.8 209.7, 44 209.9 M44 210 C40.8 209.9, 38 205.2, 37.5 200.1 M42.3 208.4 C39.6 211.3, 35.9 208.2, 34.6 200.8 M34.6 200.5 C35.4 163.5, 36.1 122.6, 36.8 69.8 M36.2 201.5 C35.5 164.1, 34.8 127.1, 35.9 67.2 M36 68 C37.1 60.5, 40.2 59.1, 42.6 59.9 M37.2 68.9 C37.4 60.8, 37.8 58.4, 44 59.5 M44 60 C44 60, 44 60, 44 60 M44 60 C44 60, 44 60, 44 60"/><text class="sk-t" x="150" y="92" font-size="20" text-anchor="middle">met Tom at the lake</text><text class="sk-t" x="150" y="125" font-size="20" text-anchor="middle">rain in the evening</text><text class="sk-t" x="150" y="158" font-size="20" text-anchor="middle">lent Tom the key</text><text class="sk-t" x="150" y="191" font-size="20" text-anchor="middle">soup for dinner</text><path class="sk-f4" d="M344 60L556 60Q564 60 564 68L564 202Q564 210 556 210L344 210Q336 210 336 202L336 68Q336 60 344 60Z"/><path class="sk-l4" d="M343.7 60.7 C387.5 59, 427.8 60.8, 556.8 59.5 M344.2 60.4 C427.1 59.6, 511 60.5, 556.8 60.8 M556 60 C561.4 62, 564.3 64.7, 565.3 67.7 M555 60.1 C561.6 57.9, 566.1 64.4, 565.6 68.7 M564.6 66.7 C566 116.6, 563.6 167.5, 564.8 204 M563 68.5 C563.1 118.4, 562.5 169.1, 563.9 200.9 M564 202 C562.3 208.2, 559.5 209.8, 554.9 211.6 M565 202.8 C562.6 209.2, 563.2 209.2, 558.1 211.3 M557.3 211.1 C510.5 211.1, 465.9 211.9, 345.9 208.1 M556 210.9 C490.7 209.2, 424.6 209.9, 343.2 210.1 M344 210 C336.9 208, 338 208, 336.4 204 M343.4 208.4 C340 210.5, 336.8 208, 336.1 203.5 M337.9 201.7 C332.7 166.8, 334.7 134.7, 337.2 65.9 M336.9 202.2 C336.5 149.7, 336.9 97.5, 335.5 68.1 M336 68 C337.5 61.1, 336.9 59.8, 344.4 61.8 M337.7 68.2 C337.2 64.7, 341.1 61.1, 342.4 62.2 M344 60 C344 60, 344 60, 344 60 M344 60 C344 60, 344 60, 344 60"/><text class="sk-t" x="450" y="104" font-size="22" text-anchor="middle">the summer</text><text class="sk-t" x="450" y="140" font-size="22" text-anchor="middle">at the lake,</text><text class="sk-t" x="450" y="176" font-size="22" text-anchor="middle">often with Tom</text><text class="sk-t" x="150" y="252" font-size="20" text-anchor="middle">where is the key?</text><path class="sk-l3 sk-thick" d="M122.4 283.6 C126.8 290.2, 132.4 293.3, 141.4 306.9 M124.6 283.6 C127.7 287.7, 132.4 292.4, 142.6 305.4"/><path class="sk-l3 sk-thick" d="M145.1 303.3 C151 296.2, 160.1 287, 180.4 258.3 M144.5 305.8 C153.6 294.5, 162.6 283.2, 180.8 258.3"/><text class="sk-t" x="450" y="252" font-size="20" text-anchor="middle">where is the key?</text><path class="sk-lbad sk-thick" d="M428.3 263.7 C434.2 271.1, 444.3 281.3, 472.5 304.6 M427.1 262.2 C439.7 274, 450.7 284.4, 472 306"/><path class="sk-lbad sk-thick" d="M471.1 262.6 C462.6 270.2, 454.7 281.6, 429.9 307.2 M471.5 261.4 C458.9 274.6, 446 285.3, 428.5 305.8"/></svg><figcaption>In this picture, the card for 4 pages keeps the key and the card for 128 pages loses it. What a real card keeps is learned.</figcaption></figure>

## Press hard, read everything {§2.3.2}

> [!PAPER] · Figure 4 · page 11
> [![The parts of HCA](/img/papers/deepseek-v4/p5-figure4.png)](/img/papers/deepseek-v4/p5-figure4.png)
>
> **What it says:** HCA "performs heavier compression". It too has "a small set of sliding window KV entries to enhance local fine-grained dependencies".
>
> **What it means:**
>
> Compare it with the picture of CSA in [Part 4](part-4-compressed-sparse-attention.md). The whole dashed box with the scorer is gone. There is one press, one window and normal attention.

<figure class="fig"><svg viewBox="0 0 720 312" role="img" aria-label="CSA has 262,144 cards, one per 4 tokens, a scorer, and reads at most 1,024 cards. HCA has 8,192 cards, one per 128 tokens, and no scorer. Its last token reads all of them. Both read the newest 128 tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">The two kinds of attention at a million tokens (V4-Pro)</text><text class="t-strong" x="20.0" y="62.0" text-anchor="start">CSA, 30 layers</text><rect class="box-1" x="20.0" y="76.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="182.0" y="97.0" text-anchor="middle">262,144 cards, one per 4 tokens</text><rect class="box-1" x="20.0" y="132.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="182.0" y="153.0" text-anchor="middle">a scorer rates all of them</text><rect class="box-1" x="20.0" y="188.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="182.0" y="209.0" text-anchor="middle">reads at most 1,024 cards</text><rect class="box" x="20.0" y="244.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="182.0" y="265.0" text-anchor="middle">and the newest 128 tokens</text><text class="t-strong" x="375.0" y="62.0" text-anchor="start">HCA, 31 layers</text><rect class="box-2" x="375.0" y="76.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="537.0" y="97.0" text-anchor="middle">8,192 cards, one per 128 tokens</text><rect class="box-2" x="375.0" y="132.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="537.0" y="153.0" text-anchor="middle">no scorer</text><rect class="box-2" x="375.0" y="188.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="537.0" y="209.0" text-anchor="middle">the last token reads all 8,192</text><rect class="box" x="375.0" y="244.0" width="325.0" height="42.0" rx="6"/><text class="t-node" x="537.0" y="265.0" text-anchor="middle">and the newest 128 tokens</text></svg><figcaption>CSA has many cards and picks. HCA has few cards and reads them all. The numbers are for the last token of a text of a million tokens.</figcaption></figure>

V4-Pro starts with two HCA layers. The other 59 layers take turns, beginning with CSA. That makes 30 CSA layers and 31 HCA layers.

A million tokens give $$1{,}048{,}576 / 128 = 8{,}192$$ cards. A token reads only the cards that are finished at its place: token 1 reads none, and the last token reads all. With the window, the last token reads 8,320 entries. That is more than in CSA, but there is no scorer that must look at 262,144 cards.

> [!PAPER] · §2.3.2 · page 12
> [![Equations 20 to 23](/img/papers/deepseek-v4/p5-eq20.png)](/img/papers/deepseek-v4/p5-eq20.png)
>
> **What it says:** HCA "first computes the original KV entries" and their weights. Then a block becomes one entry, "according to the compression weights and learnable positional biases".
>
> **What it means:**
>
> It is the press of Part 4 with two changes. A block has 128 tokens. And the blocks do not overlap, so one set of C and Z is enough.

Equations 20 and 21 make two lists of 512 numbers from each token:

$$
C = H W^{KV}, \qquad Z = H W^{Z}
$$

Equations 22 and 23 press one block. Each of the 512 numbers on the card has its own shares. For number $$r$$ on the card:

$$
S_{j,r} = \frac{e^{Z_{j,r} + B_{j,r}}}{\sum_{k=1}^{128} e^{Z_{k,r} + B_{k,r}}}, \qquad C^{\text{Comp}}_r = \sum_{j=1}^{128} S_{j,r} \, C_{j,r}
$$

| Symbol | Meaning |
|---|---|
| $$H$$ | the tokens as they enter this layer: 7,168 numbers for each token in V4-Pro |
| $$W^{KV}, W^{Z}$$ | two learned matrices, 7,168 × 512 each |
| $$C$$ | what each token offers for the card, 512 numbers |
| $$Z$$ | how loudly it speaks, for each of the 512 numbers |
| $$B$$ | a learned bias for each place in the block and each of the 512 numbers |
| $$S_{j,r}$$ | the share of token $$j$$ in number $$r$$. For each $$r$$, the 128 shares add up to 1 |

A small example: take a block of 128 tokens, and one number on its card. One token has $$e^{Z+B} = 127$$, and the other 127 tokens have 1 each. The sum is 254, so the share of the loud token is $$127 / 254 = 0.5$$. This token gives half of the weight for this one number, and the other 127 share the rest. The other 511 numbers have their own shares.

Does the model prefer the first or the last places of a block? We read the biases $$B$$ of the 20 HCA layers of V4-Flash:

[![Terminal: the weight of each place in a block of 128](/img/papers/deepseek-v4/v4_part5_bias-run.png)](/img/papers/deepseek-v4/v4_part5_bias-run.png)

On average, hardly. A place gets between 0.98 and 1.08 times an equal share, and both ends get a little more. But an average hides the single layers and numbers. In one layer, the first place gets 1.44 times an equal share.

Nine of ten single shares lie between 0.94 and 1.06 times an equal share. The smallest is 0.28, and the largest is 1.96. As in Part 4, this is the picture with $$Z = 0$$. We did not run the model, so we cannot say how much $$Z$$ changes it on real text.

> [!PAPER] · §2.3.2 · page 12
> [![Equations 24 to 26](/img/papers/deepseek-v4/p5-read.png)](/img/papers/deepseek-v4/p5-read.png)
>
> **What it says:** "HCA also employs the shared KV MQA and grouped output projection strategies as CSA does."
>
> **What it means:**
>
> The equations 24 to 26 repeat 13, 18 and 19 of Part 4. The questions are made in two steps, and a card is key and value at once. The only difference is the pile: all finished cards, not the best ones.

$$
c_t^Q = h_t W^{DQ}, \qquad q_t = c_t^Q W^{UQ}, \qquad o_{t,i} = \text{CoreAttn}(q_{t,i}, \, C^{\text{Comp}}, \, C^{\text{Comp}})
$$

Here $$h_t$$ is the asking token, one row of $$H$$. In V4-Pro, the learned matrix $$W^{DQ}$$ shrinks its 7,168 numbers to the 1,536 numbers of $$c_t^Q$$. Then $$W^{UQ}$$ widens them to 65,536. These are cut into 128 questions of 512 numbers, one for each head.

So $$q_{t,i}$$ is the question of head $$i$$, and $$o_{t,i}$$ is its answer.

## Could you do this to any model?

It is tempting. Take a finished model, average its old memory in blocks, and save the space. We tried it with Qwen2.5-0.5B. For each of 48 pieces of Wikipedia, it read 1,921 tokens. Then we changed its memory and gave it the next token.

We measured its guesses for the 64 tokens after that. It always got the true tokens before each guess. We kept the very first entry in every test, because small models often lean on it.

How did we average? For the values, directly. But a key is turned by its position (see RoPE below). So we first undid this turn, then averaged. Then we turned the average to the position of the first token in its block:

[![Terminal: the loss with four kinds of memory](/img/papers/deepseek-v4/v4_part5_pool-run.png)](/img/papers/deepseek-v4/v4_part5_pool-run.png)

<figure class="fig"><svg viewBox="0 0 720 234" role="img" aria-label="Loss 2.430 with everything. The other three always keep the first entry and the newest 128: 2.785 with averages of 4, 2.802 with averages of 128, and 2.802 with nothing more."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Loss on 64 tokens (lower is better)</text><text class="t-note" x="278.0" y="67.0" text-anchor="end">everything</text><path class="s3" d="M290,48H601.8921051025391Q605.8921051025391,48 605.8921051025391,52V74Q605.8921051025391,78 601.8921051025391,78H290Z"/><text class="t-strong" x="615.9" y="68.0" text-anchor="start">2.430</text><text class="t-note" x="278.0" y="111.0" text-anchor="end">first + newest 128 + averages of 4</text><path class="s1" d="M290,92H648.081470489502Q652.081470489502,92 652.081470489502,96V118Q652.081470489502,122 648.081470489502,122H290Z"/><text class="t-strong" x="662.1" y="112.0" text-anchor="start">2.785</text><text class="t-note" x="278.0" y="155.0" text-anchor="end">first + newest 128 + averages of 128</text><path class="s2" d="M290,136H650.1991639137268Q654.1991639137268,136 654.1991639137268,140V162Q654.1991639137268,166 650.1991639137268,166H290Z"/><text class="t-strong" x="664.2" y="156.0" text-anchor="start">2.802</text><text class="t-note" x="278.0" y="199.0" text-anchor="end">only the first + newest 128</text><path class="s4" d="M290,180H650.1985440254211Q654.1985440254211,180 654.1985440254211,184V206Q654.1985440254211,210 650.1985440254211,210H290Z"/><text class="t-strong" x="664.2" y="200.0" text-anchor="start">2.802</text></svg><figcaption>Here, averages of old entries hardly help, although we undid the turn of the keys first. Qwen was not trained with them.</figcaption></figure>

The **loss** says how surprised the model is by the real next token. Lower is better. If we keep only the first entry and the newest 128 of the old ones, the loss goes up by 0.372. The tokens that we give after this cut all stay in the memory.

Averages of 4 win back 0.0163 of that, or 4.4%, with a standard error of 0.0046. Averages of 128 change nothing that we can measure: less than 0.00001, with a standard error of 0.00016. A **standard error** says how far such an average may be off by chance.

So such an average was a poor card for this model. V4 does not use plain averages. It learns in training how to write its cards, and how to read them.

> [!WARNING] What this test does not show
> It says nothing about the quality of V4. We used a small model, one kind of text and this one way to average. We did not test learned weights or more training, so we cannot say how much they would help. The entries that we kept were also made while the model still saw the whole text.

## The newest 128 tokens {§2.3.3}

> [!PAPER] · §2.3.3 · page 13
> [![Why there is a sliding window](/img/papers/deepseek-v4/p5-window.png)](/img/papers/deepseek-v4/p5-window.png)
>
> **What it says:** a token "cannot access information from other tokens within its own compressed block". And "recent tokens usually possess greater relevance".
>
> **What it means:**
>
> Two reasons for one window. In HCA the first one is serious. A block is finished only after 128 tokens. Until then, up to 127 tokens have no card at all.
>
> More exactly, DeepSeek's code shows a card already to the token that finishes it. Tokens 1 to 127 see no card, and token 128 can read the first one.

The window holds up to 128 tokens in full, the asking token included. A block has the same size, so the unfinished block always fits into it. When a token leaves the window, its card is ready. But a card may lose details.

Let the text grow, and watch the cards and the window:

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v4_month"></div><figcaption>One HCA layer with its real block size. A card appears when a block of 128 tokens is full, and the window covers the tokens that have no card yet. Pick the token that asks.</figcaption></figure>

The second reason is DeepSeek's. Our test above does not check it, because we never compared new tokens with the same number of old ones.

## Keep the numbers calm {§2.3.3}

> [!PAPER] · §2.3.3 · page 12
> [![Normalization of questions and entries](/img/papers/deepseek-v4/p5-norm.png)](/img/papers/deepseek-v4/p5-norm.png)
>
> **What it says:** an extra RMSNorm on questions and entries "avoids exploding attention logits and may improve training stability".
>
> **What it means:**
>
> A **logit** is the raw match between a question and a card. V4's code multiplies them place by place, adds up, and divides the sum by $$\sqrt{512}$$. If the numbers in a question or a card get very large, the match can get very large too. If one match is then far above the others, its card takes almost everything. RMSNorm first brings each list to the same size.

RMSNorm divides a list by its root mean square: square the numbers, take the average, take the root. We leave out two details of the code. It adds a tiny number under the root. And for the entries, it also multiplies by learned factors, but not for the question of each head:

$$
\text{RMSNorm}(x) = \frac{x}{\sqrt{\frac{1}{n} \sum_i x_i^2}}
$$

For $$(3, 4)$$ the average square is $$(9 + 16)/2 = 12.5$$, and its root is 3.536. The result is $$(0.849, 1.131)$$. For $$(30, 40)$$ the result is the same. So only the direction is left, not the size.

## Turn, and turn back {§2.3.3}

How does attention know **where** a token stands? V4 uses RoPE, as most models do. It reads the numbers in pairs, like the hand of a clock, and turns each hand by an angle that grows with the position.

When a question meets a key, only the difference of the two angles matters. So the model feels the distance, not the absolute place. That is good.

But in V4 a card is key **and value**. So the answer, a mix of values, comes out turned as well.

> [!PAPER] · §2.3.3 · page 13
> [![Partial RoPE, and the countermeasure](/img/papers/deepseek-v4/p5-rope.png)](/img/papers/deepseek-v4/p5-rope.png)
>
> **What it says:** without a fix, the outputs "will carry absolute position embeddings". With it, they "will also carry relative position embeddings".
>
> **What it means:**
>
> The fix is simple: turn the answer back by the angle of the token that asked. Then only the distance is left in the turn.
>
> RoPE turns only the last 64 of the 512 numbers. The other 448 are not turned. They can still carry hints about the position, for example from earlier layers.

$$
\underbrace{\theta \, p_{\text{entry}}}_{\text{turned by}} - \underbrace{\theta \, p_{\text{question}}}_{\text{turned back by}} = -\theta \, (p_{\text{question}} - p_{\text{entry}})
$$

Here $$\theta$$ is the angle for one step, and $$p$$ is a position. Which position does a card have, with its 128 tokens? DeepSeek's code takes the first one. So HCA cards stand at 0, 128, 256 and so on.

For small numbers, we take an entry of the window instead. Let $$\theta = 30°$$, with the entry at position 3 and the question at position 5:

$$
30° \times 3 - 30° \times 5 = 90° - 150° = -60°
$$

<figure class="fig"><svg viewBox="0 0 720 284" role="img" aria-label="Three dials. The entry at position 3 is turned by 90 degrees. The question stands at 150 degrees. After turning back, 60 degrees are left in the negative direction: only the distance of 2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Turning with the position, and turning back</text><circle class="axis" fill="none" cx="120" cy="140" r="78"/><line class="l2" x1="120" y1="140" x2="120.0" y2="62.0"/><text class="t-note" x="120.0" y="244.0" text-anchor="middle">entry at position 3</text><text class="t-strong" x="120.0" y="268.0" text-anchor="middle">90°</text><circle class="axis" fill="none" cx="360" cy="140" r="78"/><line class="l1" x1="360" y1="140" x2="292.5" y2="101.0"/><text class="t-note" x="360.0" y="244.0" text-anchor="middle">question at position 5</text><text class="t-strong" x="360.0" y="268.0" text-anchor="middle">150°</text><circle class="axis" fill="none" cx="600" cy="140" r="78"/><line class="l3" x1="600" y1="140" x2="639.0" y2="207.5"/><text class="t-note" x="600.0" y="244.0" text-anchor="middle">after turning back</text><text class="t-strong" x="600.0" y="268.0" text-anchor="middle">−60°</text><text class="t-strong" x="240.0" y="146.0" text-anchor="middle">−</text><text class="t-strong" x="480.0" y="146.0" text-anchor="middle">→</text></svg><figcaption>The entry is turned by 90°. The question stands at 150°. What is left is −60°, two steps back.</figcaption></figure>

Now move both by 100 positions, to 103 and 105. The angles are much larger, but the difference is still −60°. So if the two lists stay the same, their match stays the same too. The whole answer can still change, because the text around them is different.

> [!NOTE]
> The paper says "position −i" for this step, but there the letter i already counts the heads. DeepSeek's code uses the position of the asking token, as we do here.

## Permission to look away {§2.3.3}

> [!PAPER] · §2.3.3 · page 13
> [![Equation 27, the attention sink](/img/papers/deepseek-v4/p5-sink.png)](/img/papers/deepseek-v4/p5-sink.png)
>
> **What it says:** the sink lets each head "adjust its total attention scores to be not equal to 1, and even to be near 0".
>
> **What it means:**
>
> In normal attention, the shares of a head always add up to 1. Even if no card fits, the head must take something. A sink is a place for the rest of the attention.

Equation 27 adds one more term under the line:

$$
s_{h,i,j} = \frac{e^{z_{h,i,j}}}{\sum_k e^{z_{h,i,k}} + e^{z'_h}}
$$

| Symbol | Meaning |
|---|---|
| $$z_{h,i,j}$$ | the logit: the match between question $$i$$ of head $$h$$ and entry $$j$$, already divided by $$\sqrt{512}$$ |
| $$z'_h$$ | the sink of head $$h$$, one learned number |
| $$s_{h,i,j}$$ | the share that entry $$j$$ gets |

Take two cards that do not fit, both with a match of 0. Without a sink, each gets $$1/(1+1) = 0.5$$. With a sink of 2, we have $$e^2 \approx 7.39$$, and each card gets $$1/(1 + 1 + 7.39) \approx 0.11$$. Together that is 0.21. The other 0.79 goes nowhere.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A head with two cards that do not fit. Without a sink each card gets 0.5. With a sink of 2 each card gets 0.11, and the sink gets 0.79."><text class="sk-t sk-b" x="150" y="34" font-size="22" text-anchor="middle">without a sink</text><text class="sk-t sk-c3 sk-b" x="450" y="34" font-size="22" text-anchor="middle">with a sink</text><path class="sk-l0 sk-dash" d="M298.4 13 C302 74.5, 300.6 134.7, 298.8 315 M299.6 13.9 C300.4 119.3, 301.7 224.8, 299.9 315.4"/><path class="sk-f0" d="M102 56L198 56Q210 56 210 68L210 90Q210 102 198 102L102 102Q90 102 90 90L90 68Q90 56 102 56Z"/><path class="sk-l0" d="M102.9 57.9 C120.6 54.4, 142.1 55.4, 197.6 57.3 M101.8 55 C138.2 54.9, 172.9 56.5, 198.4 54.9 M198 56 C207.8 54.1, 210 58.7, 210.9 66.5 M197.8 56.4 C204.8 57.2, 208.8 60.7, 211.1 69.4 M210.3 66.1 C208.5 73.8, 209.8 79, 208 92 M210.3 68.3 C210.1 73.2, 209.4 76.7, 209 89.9 M210 90 C210.7 96, 204.6 104.1, 196.8 101.7 M211.1 88.5 C211.3 98.3, 205.7 102.1, 197.9 104 M196.6 102.4 C160.9 101.5, 122.5 103.3, 104.2 103.7 M198.6 103 C172.1 102.5, 143.9 102, 102 101.9 M102 102 C96.1 101.9, 92 95.9, 91.5 88.1 M100.3 100.4 C94.9 103.3, 89.9 98.9, 88.6 88.8 M88.6 88.5 C90.1 84.4, 90.9 76.5, 90.8 69.8 M90.2 89.5 C90 83.4, 89.3 77.8, 89.9 67.2 M90 68 C91.1 57.8, 95.6 55.1, 100.6 55.9 M91.2 68.9 C91.4 58.1, 93.1 54.4, 102 55.5 M102 56 C102 56, 102 56, 102 56 M102 56 C102 56, 102 56, 102 56"/><text class="sk-t" x="150" y="85.8" font-size="20" text-anchor="middle">a question</text><path class="sk-f0" d="M402 56L498 56Q510 56 510 68L510 90Q510 102 498 102L402 102Q390 102 390 90L390 68Q390 56 402 56Z"/><path class="sk-l0" d="M401.7 56.7 C422.4 54.5, 439.3 56.7, 498.9 55.5 M402.2 56.4 C439.6 55.4, 478.2 56.4, 498.9 56.9 M498 56 C506.1 58, 510.3 62.1, 511.3 67.7 M497 56.1 C506.2 53.9, 512.1 61.7, 511.6 68.7 M510.6 66.7 C510.8 75.4, 508.4 85.1, 510.8 92 M509 68.5 C510.5 76.5, 509.9 85.4, 509.9 88.9 M510 90 C508.3 98.8, 504.2 101.8, 496.9 103.6 M511 90.8 C508.6 99.9, 507.9 101.2, 500.1 103.3 M499.5 103.3 C477.1 102, 457.1 102.9, 404.2 99.8 M498 103 C469 101.2, 439 102, 401.1 102.1 M402 102 C392.3 100, 392 98.6, 390.4 92 M401.4 100.4 C395.4 102.5, 390.8 98.7, 390.1 91.5 M391.9 89.7 C388.1 83.4, 390 80, 391.2 65.9 M390.9 90.2 C390.5 81.4, 390.8 72.9, 389.5 68.1 M390 68 C391.5 58.4, 392.2 55.8, 402.4 57.8 M391.7 68.2 C391.2 62, 396.5 57.1, 400.4 58.2 M402 56 C402 56, 402 56, 402 56 M402 56 C402 56, 402 56, 402 56"/><text class="sk-t" x="450" y="85.8" font-size="20" text-anchor="middle">a question</text><path class="sk-lbad sk-thick" d="M128.4 107.6 C120.2 124.8, 112.8 139.4, 81.9 188.1 M130.6 107.6 C120.3 123.3, 110.9 140.3, 83.1 186.6"/><path class="sk-lbad" d="M84.6 185.5 C84.1 183.7, 84.6 181.2, 83.6 173.1 M84.3 186.4 C84.3 183.3, 84.4 180.2, 83.7 173.1"/><path class="sk-lbad" d="M84.1 186.6 C85.6 184.8, 88.3 184.1, 95.6 179.3 M83.7 186.1 C87 184.7, 89.9 182.8, 95.4 179.8"/><path class="sk-lbad sk-thick" d="M169.1 108.6 C178.2 122.3, 188.4 140.5, 217.9 187.2 M169.5 107.4 C181.5 130.5, 193.6 150.6, 216.5 185.8"/><path class="sk-lbad" d="M215.2 185.8 C214.3 184.1, 210.7 184.2, 204.1 179.6 M216 186.3 C212.3 184.2, 209.3 182.4, 204.9 179.6"/><path class="sk-lbad" d="M216.3 185.4 C215.8 184, 215.9 180, 216.2 173.7 M216.1 186 C216.2 181.9, 215.7 177.5, 215.8 172.7"/><path class="sk-f0" d="M42 192L122 192Q134 192 134 204L134 230Q134 242 122 242L42 242Q30 242 30 230L30 204Q30 192 42 192Z"/><path class="sk-l0" d="M41.7 193.6 C59 192.4, 75.2 189.9, 123.4 192.3 M42.7 191.2 C69.4 192.1, 97.1 193.1, 121.7 190.9 M122 192 C131.4 190.4, 131.8 195.5, 133.6 203.1 M123.9 190.5 C130.1 191.9, 134.1 194.9, 133.7 204.3 M132.3 202.3 C132.8 210.1, 135.5 217.3, 132.2 231.8 M133.4 203.5 C132.8 210, 133.5 215.7, 133.1 230.9 M134 230 C133.1 236.3, 129.4 243.9, 121.8 243.5 M134.1 229.3 C134 236.1, 131.9 239.7, 124.3 243.5 M121.4 240.6 C90.1 244.3, 62.2 243.5, 44.1 243.3 M122.1 242.9 C93.9 243, 64.7 242.1, 40.9 243 M42 242 C36.1 244, 31.8 235.9, 30.9 228.4 M40.7 240.9 C33.3 242.1, 32.3 237.3, 29.8 230.2 M29.3 229.2 C28.3 219.4, 29.8 210.8, 29.4 205.4 M29.3 230.2 C29.2 220.9, 30 210.5, 30.9 203.6 M30 204 C30 193.9, 34.9 192.4, 41.5 193.9 M30.3 203.6 C30.2 194.8, 34.8 191.4, 44.5 193.4 M42 192 C42 192, 42 192, 42 192 M42 192 C42 192, 42 192, 42 192"/><text class="sk-t" x="82" y="223.8" font-size="20" text-anchor="middle">card 1</text><path class="sk-f0" d="M178 192L258 192Q270 192 270 204L270 230Q270 242 258 242L178 242Q166 242 166 230L166 204Q166 192 178 192Z"/><path class="sk-l0" d="M176.4 192.4 C192.4 192.3, 208.3 191, 256.4 190.5 M179.1 192.5 C206.5 192.5, 235.5 192.9, 258.1 192.9 M258 192 C265.7 189.9, 268.1 194.5, 269.9 204.3 M259 190.3 C267.5 193.6, 268.4 195.9, 270.1 203.5 M268.6 202.9 C271.2 211.4, 270.1 214, 271 231.8 M270.4 203.7 C269.8 213.8, 270.7 225.5, 270 229.9 M270 230 C271.1 239.1, 265 241.7, 257.9 241 M269.9 231.6 C272.4 237.7, 265 243.8, 257.4 242.9 M255.9 241.4 C243.8 242.5, 227.1 240.9, 180.1 243.8 M257.4 242.9 C227.4 241.7, 196.8 242.1, 178.2 243.1 M178 242 C168.2 242, 167.7 238.7, 165.7 227.9 M177.9 241 C169.7 241.3, 164.2 237.1, 167.2 227.8 M164.3 230.3 C166.6 223, 165 210.2, 165.8 205.9 M166 230.8 C165.7 223.6, 165.4 215, 166.4 204.5 M166 204 C166.5 194.5, 172 193.1, 179.3 191.4 M166.7 202.9 C166.1 193.6, 169.1 194, 178.9 191.2 M178 192 C178 192, 178 192, 178 192 M178 192 C178 192, 178 192, 178 192"/><text class="sk-t" x="218" y="223.8" font-size="20" text-anchor="middle">card 2</text><text class="sk-t sk-b" x="82" y="270" font-size="22" text-anchor="middle">0.5</text><text class="sk-t sk-b" x="218" y="270" font-size="22" text-anchor="middle">0.5</text><text class="sk-t sk-cbad" x="150" y="304" font-size="20" text-anchor="middle">noise gets in</text><path class="sk-l0" d="M421.6 107.3 C408.3 123, 396 138.5, 359.7 187.2 M419.3 107.7 C398.9 138.2, 375.4 167.9, 360.6 186.6"/><path class="sk-l0" d="M360.1 185.3 C361 182.7, 361.1 180.5, 361.8 172.9 M359.9 185.6 C360.5 183.1, 360.5 180.9, 361.9 173.2"/><path class="sk-l0" d="M359.7 186.5 C362.3 185.6, 364.4 183.9, 371.4 182 M360 186.1 C362.7 184.7, 365.8 183.8, 371.9 181.3"/><path class="sk-l0" d="M447.8 108.3 C452 124.1, 450.8 138.8, 449.3 186.3 M450.4 107.5 C448.3 126.4, 449 145.8, 449.8 185.8"/><path class="sk-l0" d="M450.3 185.7 C448.2 183.6, 447.9 181.5, 443.5 174.3 M450.3 186.3 C448.5 183.4, 446.7 180.2, 443.4 174.7"/><path class="sk-l0" d="M449.9 185.3 C451.5 183.3, 452.3 181.6, 457.4 175.3 M449.6 186 C451.9 183, 453.8 179.4, 457 174.6"/><path class="sk-l3 sk-thick" d="M478.4 109.2 C489.6 125.8, 504.5 139.9, 540.8 185.4 M479.4 107.3 C498.4 133.5, 517.2 158.2, 541 185"/><path class="sk-l3" d="M542.6 186 C539.6 185.4, 537.9 184.4, 529.9 182.2 M541.9 186.2 C538.3 184.7, 533.9 183.1, 529.6 181.8"/><path class="sk-l3" d="M542.1 185.6 C542.4 183.5, 541.2 181.2, 540.8 173.2 M542.1 186 C541.7 181.5, 540.6 176.6, 540.3 173.3"/><path class="sk-f0" d="M330 192L386 192Q398 192 398 204L398 230Q398 242 386 242L330 242Q318 242 318 230L318 204Q318 192 330 192Z"/><path class="sk-l0" d="M329.1 189.8 C340.5 191.7, 353.4 193.8, 384.4 190.5 M330.5 191.1 C350.9 192.2, 372.5 192.9, 386.4 192.4 M386 192 C394.3 193.6, 398.8 197.8, 397.4 203 M387.3 192.4 C394.7 190.7, 399.3 196.1, 397.6 206 M399.7 204.4 C399.8 214.1, 397.1 218.1, 395.9 231.6 M397.3 203.2 C397.8 213.2, 398.3 221.3, 397.6 229 M398 230 C397.2 236.1, 392.9 241.5, 387.2 242.3 M396.6 228.1 C398.8 238.7, 394.5 239.5, 387.1 241 M386 241.4 C371 243.7, 359.1 242.1, 332.1 239.9 M385.9 242.7 C367.7 242, 348.7 242.3, 329.4 242.2 M330 242 C321.2 240.3, 319.5 239.9, 319.1 231.5 M328.2 241.7 C321 243.5, 315.5 240.1, 318.2 229.5 M319.4 229 C317.1 222, 318.7 210.2, 317.2 202.1 M318.6 230.5 C317.3 220.3, 318.3 210.9, 318.6 204.4 M318 204 C318.2 195.6, 321 191.4, 331.2 192.9 M318.6 204.6 C316.6 196.9, 324.4 190.2, 330.2 193.6 M330 192 C330 192, 330 192, 330 192 M330 192 C330 192, 330 192, 330 192"/><text class="sk-t" x="358" y="223.8" font-size="20" text-anchor="middle">card 1</text><path class="sk-f0" d="M422 192L478 192Q490 192 490 204L490 230Q490 242 478 242L422 242Q410 242 410 230L410 204Q410 192 422 192Z"/><path class="sk-l0" d="M419.8 193.1 C434.4 189.9, 442.6 193.2, 477.8 193.1 M422.9 192.4 C443.5 192.4, 465.9 192.5, 478.8 192.1 M478 192 C484.7 193.1, 491.1 196.8, 489.8 204.2 M478.5 192.1 C488.1 192.4, 489.5 197.2, 490.1 205.2 M492 205 C489.7 210.9, 492.1 214.8, 490.7 231.5 M490.3 203.4 C490.8 211.9, 489.3 218.5, 490.4 230.2 M490 230 C491.2 238.9, 484.4 243.7, 479.3 244.1 M488.4 230.4 C488.1 240.3, 483.6 243.6, 476.2 240.3 M476.4 242.3 C465.3 242.1, 449.2 239.7, 424.1 240.4 M477.3 242.7 C458 242.8, 436.3 242.2, 422.6 242.3 M422 242 C413.7 242.7, 411.4 238.2, 409.9 231 M421.4 241.8 C413.4 242.7, 408.4 239.9, 411.6 232.2 M410.4 230.2 C412.2 221.1, 410.5 214.1, 409.6 202.6 M409.1 228.9 C409.9 223, 409.6 215.4, 410.1 203 M410 204 C410.6 196.2, 414 192.1, 420.6 190.4 M411 203.8 C408.5 195.7, 414.7 192.8, 420.6 191.4 M422 192 C422 192, 422 192, 422 192 M422 192 C422 192, 422 192, 422 192"/><text class="sk-t" x="450" y="223.8" font-size="20" text-anchor="middle">card 2</text><path class="sk-f3" d="M516 192L572 192Q584 192 584 204L584 230Q584 242 572 242L516 242Q504 242 504 230L504 204Q504 192 516 192Z"/><path class="sk-l3" d="M516.9 191.9 C525.8 194, 538.1 194.1, 573.1 191.3 M515.1 191.6 C529.1 191.2, 541.1 190.6, 571.1 191.8 M572 192 C581.4 192.6, 585.4 195.9, 584.2 205.3 M571.6 191.9 C578.5 194.1, 581.8 198.2, 584.5 204.4 M581.9 205.5 C586 213, 584.8 221.9, 583.1 231.5 M583.1 203.5 C583.6 210.6, 584.5 215.8, 583 229.3 M584 230 C582.8 237.2, 578 241.5, 573.4 241.6 M582.3 228.3 C584.5 236.9, 579.8 242.7, 572.4 239.6 M573.3 243.1 C557.2 242.1, 541.3 243.2, 518.1 240.9 M572.9 242.7 C561.5 241.5, 548.3 242.2, 515.6 242.4 M516 242 C508.3 240.8, 505.4 236.6, 502.7 230.5 M516.6 241.8 C507.9 241.9, 503.4 239.7, 502 229.8 M503.4 231.4 C504.1 220.3, 503.7 213.5, 504 203.1 M503.8 229.6 C504.4 220.5, 505.2 209.6, 503.7 203.9 M504 204 C505 196.7, 509 192.8, 516.3 192.4 M505.4 203.1 C502.4 194.6, 507 190.4, 518.1 194.1 M516 192 C516 192, 516 192, 516 192 M516 192 C516 192, 516 192, 516 192"/><text class="sk-t" x="544" y="223.8" font-size="20" text-anchor="middle">sink</text><text class="sk-t sk-b" x="358" y="270" font-size="22" text-anchor="middle">0.11</text><text class="sk-t sk-b" x="450" y="270" font-size="22" text-anchor="middle">0.11</text><text class="sk-t sk-c3 sk-b" x="544" y="270" font-size="22" text-anchor="middle">0.79</text><text class="sk-t sk-c3" x="450" y="304" font-size="20" text-anchor="middle">the head stays quiet</text></svg><figcaption>Two cards that do not fit, and a sink of 2. Without the sink they get everything. With it, they get little.</figcaption></figure>

Now let one card fit really well, with a match of 6, while the other stays at 0. Here $$e^6 \approx 403$$. The good card gets $$403/(403 + 1 + 7.39) \approx 98.0\%$$. Without the sink it would get 99.8%. So the sink takes only a little from a good match.

But the sink is one number against all entries. With 8,320 entries, all with a match of 0, a sink of 2 gets only 0.09%. To keep a head quiet there, the sink must be much larger, or the matches must be much lower.

## A long text on many GPUs {§3.4.3}

> [!PAPER] · §3.4.3 · page 20
> [![Two problems when a text is split between GPUs](/img/papers/deepseek-v4/p5-parallel.png)](/img/papers/deepseek-v4/p5-parallel.png)
>
> **What it says:** the entries of one block "may straddle the boundary between two neighboring CP ranks". So each rank "sends its last" m entries to the next one.
>
> **What it means:**
>
> In training, a long row of tokens lies in pieces on several GPUs. The processes that work together are numbered, and a **rank** is the number of one process. The paper also calls the process itself a rank. Each one usually has one GPU. A cut can go right through a block, and then no GPU has all the tokens for that card.

The solution has two stages. First, each GPU passes its last entries to its neighbour, 4 for CSA or 128 for HCA. In HCA, the neighbour can then finish the card. Second, all GPUs exchange their finished cards, so each has the full box.

In CSA, a card also needs the 4 tokens of the block before. Say the cut comes after token 7. Card 2 needs the tokens 1 to 8, but the neighbour has only token 8 and gets 4 to 7. The paper does not explain how the tokens 1 to 3 arrive.

The exchange needs lists of equal length, but the GPUs do not have the same number of cards. One row can hold several texts, and each text is pressed alone. Its last tokens make no card if they do not fill a block. So each GPU fills its list with empty places. After the exchange, these are moved to the end (pages 20 and 21).

> [!TAKEAWAYS]
> - HCA makes one card from 128 tokens, without overlap and without a scorer.
> - 1,048,576 tokens give 8,192 cards. Each token reads all cards that are finished at its place.
> - The window of 128 tokens covers the block that is not finished yet.
> - Answers are turned back, so that their turn shows only distances. A sink lets a head give its entries less than 100%.
> - V4 learns its press in training. In our test with Qwen, averages of 4 won back 4.4% of the increase in loss, and averages of 128 nothing measurable.

## Check yourself

<details><summary>Why does HCA need no scorer?</summary>

It has only 8,192 cards for a million tokens. That is few enough to read every finished one.

</details>

<details><summary>What would go wrong in HCA without the window?</summary>

A token could not see the tokens of its own unfinished block. That can be up to 127 tokens, itself included, and they are the nearest ones.

</details>

<details><summary>An entry of the window is at position 10 and the question at 14, with 30° for each step. What angle is left after turning back?</summary>

300° − 420° = −120°, which is four steps back.

</details>

<details><summary>When is the sink useful?</summary>

When no entry fits. If the sink is large against all entries together, the head gives only a weak answer. Then it adds less noise.

</details>

You now know both boxes of cards. Time to weigh them. [Part 6](part-6-the-memory-bill.md) counts the bytes of the cards, the headings and the window, and rebuilds the chart on the first page of the paper.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 674" role="group" aria-label="Mind map: HCA"><path class="sk-f0" d="M264 309.5L336 309.5Q352 309.5 352 325.5L352 348.5Q352 364.5 336 364.5L264 364.5Q248 364.5 248 348.5L248 325.5Q248 309.5 264 309.5Z"/><path class="sk-l0" d="M264.3 307.6 C280.5 307.6, 294.3 308.7, 337 308.9 M263.6 308.4 C279.2 308.7, 293.2 310, 337.1 309.8 M336 309.5 C347.4 310.8, 350.6 315.8, 352.7 323.8 M335.3 307.3 C346 309.5, 352 316.8, 353 323.5 M351.2 325.6 C353.4 331, 353.8 337.7, 354.1 350.3 M352.2 325.5 C350.9 331.8, 352.2 339.8, 351.4 348.7 M352 348.5 C352.7 357, 344.7 364.2, 336.2 362.9 M351.6 350.2 C354.1 357, 345 364.4, 334.7 364 M335.2 365.7 C318.4 363.5, 298.6 364.5, 266.1 362.9 M336.4 365.3 C318.3 365.9, 298.8 364.5, 264.5 363.6 M264 364.5 C252.6 365.1, 249.7 361, 249.7 349.7 M266.2 363.6 C253.9 362.2, 248.1 357.8, 247 346.6 M248.7 346.8 C249.6 340.7, 250.3 338.1, 248.6 324 M247.3 348.4 C248.1 341, 247.6 336.2, 247.6 325.5 M248 325.5 C249.3 314.4, 252.9 307.6, 264.4 308.4 M249.6 327.4 C247.8 315.1, 254.1 311.8, 261.7 309.2 M264 309.5 C264 309.5, 264 309.5, 264 309.5 M264 309.5 C264 309.5, 264 309.5, 264 309.5"/><text class="sk-t sk-b" x="300" y="343.6" font-size="19.5" text-anchor="middle">HCA</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="230.0" rx="10"/><path class="sk-l4 sk-thick" d="M248 323.3C242 323.3 242 28.5 236 28.5"/><path class="sk-l4" d="M248 324.9C242 324.9 242 30.1 236 30.1"/><path class="sk-f4" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l4" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">The heavy press</text><g class="mm-n"><path class="sk-l4" d="M7.9 54.9 C7.2 86.4, 9.5 121.6, 6.6 225.3 M6.8 52 C5.7 115.9, 4.8 180.9, 7.4 222.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">128 tokens become</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">one card</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">a million tokens:</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">8,192 cards</text><text class="sk-t" x="20" y="196" font-size="19.5" text-anchor="start">no scorer, read all</text><text class="sk-t" x="20" y="221" font-size="19.5" text-anchor="start">finished ones</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="264.0" width="234" height="171.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 337.0C242 337.0 242 284.5 236 284.5"/><path class="sk-l1" d="M248 338.6C242 338.6 242 286.1 236 286.1"/><path class="sk-f1" d="M11 264L223 264Q233 264 233 274L233 295Q233 305 223 305L11 305Q1 305 1 295L1 274Q1 264 11 264Z"/><path class="sk-l1" d="M10.7 264.7 C54.5 263, 94.8 264.8, 223.8 263.5 M11.2 264.4 C94.1 263.6, 178 264.5, 223.8 264.8 M223 264 C229.8 266, 233.3 269.4, 234.3 273.7 M222 264.1 C229.9 261.9, 235.1 269.1, 234.6 274.7 M233.6 272.7 C233.8 281, 231.4 290.4, 233.8 297 M232 274.5 C233.5 282.1, 232.9 290.6, 232.9 293.9 M233 295 C231.3 302.5, 227.8 304.8, 221.9 306.6 M234 295.8 C231.6 303.6, 231.5 304.2, 225.1 306.3 M224.3 306.1 C177.5 306.1, 132.9 306.9, 12.9 303.1 M223 305.9 C157.7 304.2, 91.6 304.9, 10.2 305.1 M11 305 C2.6 303, 3 302.3, 1.4 297 M10.4 303.4 C5.7 305.5, 1.8 302.4, 1.1 296.5 M2.9 294.7 C-0.9 288.7, 1.1 285.5, 2.2 271.9 M1.9 295.2 C1.5 286.8, 1.8 278.7, 0.5 274.1 M1 274 C2.5 265.7, 2.5 263.8, 11.4 265.8 M2.7 274.2 C2.2 269.3, 6.8 265.1, 9.4 266.2 M11 264 C11 264, 11 264, 11 264 M11 264 C11 264, 11 264, 11 264"/><text class="sk-t sk-b" x="117" y="291.1" font-size="19.5" text-anchor="middle">The window</text><g class="mm-n"><path class="sk-l1" d="M5.4 308.6 C6.7 333.2, 8.5 354.6, 4.9 423.1 M7.6 308.6 C7.4 332, 7.9 356.2, 6.1 421.6"/><text class="sk-t" x="20" y="334" font-size="19.5" text-anchor="start">the newest 128</text><text class="sk-t" x="20" y="359" font-size="19.5" text-anchor="start">tokens in full</text><text class="sk-t" x="20" y="393" font-size="19.5" text-anchor="start">fills the gap of the</text><text class="sk-t" x="20" y="418" font-size="19.5" text-anchor="start">unfinished card</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="461.0" width="234" height="205.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 350.8C242 350.8 242 481.5 236 481.5"/><path class="sk-l2" d="M248 352.4C242 352.4 242 483.1 236 483.1"/><path class="sk-f2" d="M11 461L223 461Q233 461 233 471L233 492Q233 502 223 502L11 502Q1 502 1 492L1 471Q1 461 11 461Z"/><path class="sk-l2" d="M12.4 459.6 C53.9 461.2, 97.6 461.4, 222.3 461.3 M11.8 461.9 C61.6 460.1, 111.5 459.8, 222.6 461.3 M223 461 C230.8 462, 233.8 464.4, 235 473 M224.7 460.7 C227.7 462.3, 231.6 463.1, 235.5 470.1 M234.2 470.8 C233.4 476.8, 232.5 482.1, 234.9 493.9 M234 471.8 C233.2 477, 233 483.1, 232.3 491.2 M233 492 C230.9 500.7, 231.3 501.8, 222.2 502.9 M233.7 493 C231.3 498.8, 230.8 504.4, 224.4 502 M221.6 500.8 C166.1 505.9, 114.2 505.2, 12.9 501 M223.8 502.8 C141.5 503, 61.4 502.2, 10.4 502.3 M11 502 C3.7 500.5, 2.9 500.4, -1 492.9 M12.7 500.6 C6.6 500.9, -1.3 499, -1.2 493.8 M0.9 494 C0 483.8, 0 476.6, 3 469.9 M1.2 491.2 C0.3 488.3, 0.5 483, 1.8 470.7 M1 471 C-1 463.8, 4.6 462.2, 10.5 462.2 M-0.9 469.8 C1.9 464, 3.4 462.3, 11.3 458.7 M11 461 C11 461, 11 461, 11 461 M11 461 C11 461, 11 461, 11 461"/><text class="sk-t sk-b" x="117" y="488.1" font-size="19.5" text-anchor="middle">Positions</text><g class="mm-n"><path class="sk-l2" d="M7.3 507.7 C3.1 535.2, 4.4 565.8, 7.5 650.6 M6.1 506.2 C7.8 544.2, 7.5 580.7, 7 652"/><text class="sk-t" x="20" y="531" font-size="19.5" text-anchor="start">a card is also a value</text><text class="sk-t" x="20" y="565" font-size="19.5" text-anchor="start">so the answer is</text><text class="sk-t" x="20" y="590" font-size="19.5" text-anchor="start">turned back</text><text class="sk-t" x="20" y="624" font-size="19.5" text-anchor="start">its turn shows only</text><text class="sk-t" x="20" y="649" font-size="19.5" text-anchor="start">the distance</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="14.5" width="234" height="171.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 323.3C358 323.3 358 35.0 364 35.0"/><path class="sk-l3" d="M352 324.9C358 324.9 358 36.6 364 36.6"/><path class="sk-f3" d="M377 14.5L589 14.5Q599 14.5 599 24.5L599 45.5Q599 55.5 589 55.5L377 55.5Q367 55.5 367 45.5L367 24.5Q367 14.5 377 14.5Z"/><path class="sk-l3" d="M376.2 15 C419.3 12.1, 462.5 14.4, 590.6 15.6 M376.6 14 C435.6 16, 493.8 14.7, 589.4 14.3 M589 14.5 C597.8 14.5, 600.4 15.9, 597.4 24.5 M589 13.7 C596.6 14.2, 599.2 18.6, 597.3 22.1 M600.8 25.5 C599.7 29, 600.2 34.4, 597.7 47.4 M599.8 23.5 C598.3 32.5, 598.5 40.5, 600 44.9 M599 45.5 C600.9 50.9, 596.4 55.3, 588.4 55.8 M599.5 46.7 C596.9 50.4, 596.1 56, 589.7 54.1 M588.7 55.8 C524.6 53.5, 457.6 55.1, 378.9 55.3 M588.7 56.3 C535.6 56.5, 483.8 56, 376.7 56 M377 55.5 C370.8 54.5, 368.8 50.6, 367 45.4 M376.6 54.2 C368.4 57.9, 366.5 52, 367.7 47.7 M364.9 45.5 C366.4 39.7, 368.7 32.6, 365.3 24.4 M366.4 46 C366.8 39.9, 366.8 35.4, 366.9 23.7 M367 24.5 C365.8 18.5, 368.2 12.7, 375.6 15.1 M366 26.2 C367.7 20.2, 371.1 16.1, 379.2 12.7 M377 14.5 C377 14.5, 377 14.5, 377 14.5 M377 14.5 C377 14.5, 377 14.5, 377 14.5"/><text class="sk-t sk-b" x="483" y="41.6" font-size="19.5" text-anchor="middle">The sink</text><g class="mm-n"><path class="sk-l3" d="M370.8 58.9 C373.8 80, 370.1 106.3, 371.8 170.9 M372.9 60.3 C371.8 93.4, 372.9 126.9, 374 171"/><text class="sk-t" x="386" y="84.5" font-size="19.5" text-anchor="start">entries may get less</text><text class="sk-t" x="386" y="109.5" font-size="19.5" text-anchor="start">than 100%</text><text class="sk-t" x="386" y="143.5" font-size="19.5" text-anchor="start">one more term under</text><text class="sk-t" x="386" y="168.5" font-size="19.5" text-anchor="start">the line</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="251.5" width="234" height="171.0" rx="10"/><path class="sk-lbad sk-thick" d="M352 337.0C358 337.0 358 272.0 364 272.0"/><path class="sk-lbad" d="M352 338.6C358 338.6 358 273.6 364 273.6"/><path class="sk-fbad" d="M377 251.5L589 251.5Q599 251.5 599 261.5L599 282.5Q599 292.5 589 292.5L377 292.5Q367 292.5 367 282.5L367 261.5Q367 251.5 377 251.5Z"/><path class="sk-lbad" d="M377.8 250 C418.6 255.3, 461.4 252, 589.1 253.3 M377.3 251.5 C445.5 250.5, 512.1 250, 588.3 250.8 M589 251.5 C594.4 250.5, 600.9 255.4, 598.2 259.5 M587.3 250.2 C594.4 249.6, 600.8 252.6, 598.2 262.6 M597 263.7 C599.9 269, 597.4 274.6, 598.8 284.3 M599.6 260.8 C599.6 267.3, 600.2 273, 599.5 282.2 M599 282.5 C600.5 289.1, 595.5 292.2, 588.7 292.2 M599.2 283.9 C596.6 290.7, 595.4 291.1, 589.1 294.7 M589.8 294.3 C513.2 289.4, 438.9 289.5, 378.9 293.2 M589.6 293.3 C521.4 293.4, 453.6 293.3, 376.9 293.2 M377 292.5 C371.8 292, 368.8 288.7, 369.1 281.4 M379 291.4 C369.2 293.3, 368.4 288.6, 365.4 285 M367.3 280.5 C367.3 279.1, 367.7 272.1, 366.1 262.4 M367.8 282 C367.9 277.2, 367.6 271.3, 366.1 262.4 M367 261.5 C366.6 256.6, 370.2 251.2, 379.1 251.5 M366.8 261.8 C367.4 254.8, 372.8 253.3, 376 250.2 M377 251.5 C377 251.5, 377 251.5, 377 251.5 M377 251.5 C377 251.5, 377 251.5, 377 251.5"/><text class="sk-t sk-b" x="483" y="278.6" font-size="19.5" text-anchor="middle">Our test</text><g class="mm-n"><path class="sk-lbad" d="M372.7 298.1 C373.6 319.6, 373.7 339.5, 374.4 408.8 M373.7 295.7 C372.1 334.8, 372.5 374, 372.7 407.4"/><text class="sk-t" x="386" y="321.5" font-size="19.5" text-anchor="start">averages of 4: 4.4%</text><text class="sk-t" x="386" y="346.5" font-size="19.5" text-anchor="start">of the extra loss back</text><text class="sk-t" x="386" y="380.5" font-size="19.5" text-anchor="start">averages of 128:</text><text class="sk-t" x="386" y="405.5" font-size="19.5" text-anchor="start">nothing measurable</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="488.5" width="234" height="171.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 350.8C358 350.8 358 509.0 364 509.0"/><path class="sk-l0" d="M352 352.4C358 352.4 358 510.6 364 510.6"/><path class="sk-f0" d="M377 488.5L589 488.5Q599 488.5 599 498.5L599 519.5Q599 529.5 589 529.5L377 529.5Q367 529.5 367 519.5L367 498.5Q367 488.5 377 488.5Z"/><path class="sk-l0" d="M375.6 488.9 C418 489.6, 460.4 488.5, 587.6 487.2 M377.9 489 C453.4 490, 530.4 490.3, 589.1 489.3 M589 488.5 C595.4 486.4, 597.1 490.4, 598.9 498.8 M590 486.8 C597.2 490.1, 597.4 491.7, 599.1 498 M597.6 497.4 C600.1 504.8, 599.1 506.4, 600 521.3 M599.4 498.2 C598.8 506.4, 599.7 516.1, 599 519.4 M599 519.5 C600.1 527.2, 594.6 529.2, 588.9 528.5 M598.9 521.1 C601.4 525.9, 594.7 531.3, 588.4 530.4 M587.1 529 C548 529.2, 504.9 527.8, 378.9 531.1 M588.5 530.3 C507.1 530.3, 425.2 530.6, 377.2 530.5 M377 529.5 C368.5 529.5, 368.7 526.8, 366.7 517.4 M376.9 528.5 C370.1 528.8, 365.2 525.2, 368.2 517.3 M365.3 519.8 C367.6 514.3, 366 503.2, 366.8 500.4 M367 520.3 C366.7 514.5, 366.3 507.2, 367.4 499 M367 498.5 C367.5 490.3, 372.3 489.6, 378.3 487.9 M367.7 497.4 C367.1 489.4, 369.4 490.5, 377.9 487.7 M377 488.5 C377 488.5, 377 488.5, 377 488.5 M377 488.5 C377 488.5, 377 488.5, 377 488.5"/><text class="sk-t sk-b" x="483" y="515.6" font-size="19.5" text-anchor="middle">In training</text><g class="mm-n"><path class="sk-l0" d="M374.6 532.8 C373.4 554.7, 373 577.1, 372.7 646.7 M372.3 533.2 C375.3 576.2, 374.9 618.9, 373.6 646.1"/><text class="sk-t" x="386" y="558.5" font-size="19.5" text-anchor="start">a long row lies on</text><text class="sk-t" x="386" y="583.5" font-size="19.5" text-anchor="start">many GPUs</text><text class="sk-t" x="386" y="617.5" font-size="19.5" text-anchor="start">each sends its last</text><text class="sk-t" x="386" y="642.5" font-size="19.5" text-anchor="start">entries on</text></g></g></svg><figcaption>The whole page: press so hard that you can read every finished card, and keep the newest pages in full.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's code for this section](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/inference) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)

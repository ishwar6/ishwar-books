---
title: "The Whole Machine: A Tower of 61 Floors"
description: "A walk through DeepSeek-V4 from the bottom to the top: which layer does what, how a token finds its experts, and a count of all 1.6 trillion weights."
part: 2
covers: "§2, Figure 2, §2.1, §4.2.1"
date: 2027-01-01
tags: [deepseek, mixture-of-experts, routing, transformer, llm]
---

Mira's diary has become famous, and a tall building now takes care of it. To write the next piece of text, a messenger walks up all 61 floors. A long word may need several such trips.

Each floor has two rooms. In the first, an archive, the messenger asks what the old pages say. In the second sit 384 advisers to choose from, and one more whom everybody visits. Each messenger sees only 7 of them.

V4-Pro is this building. A token is the messenger, and a floor is a **layer**. This page walks through it once, before the later parts open the single rooms.

## The plan {§2}

> [!PAPER] · Figure 2 · page 6
> [![The overall architecture: attention, experts and the mixing steps between them](/img/papers/deepseek-v4/p2-figure2.png)](/img/papers/deepseek-v4/p2-figure2.png)
>
> **What it says:** "We use hybrid CSA (Compressed Sparse Attention) and HCA (Heavily Compressed Attention) for attention layers, DeepSeekMoE for feed-forward layers".
>
> **What it means:**
>
> Read it from the bottom. Input tokens become lists of numbers ("Embedding"). Then comes the block that is repeated L times. It holds the two rooms: attention, and the experts.
>
> The mixing steps around each room are mHC, the stairs of the building. At the top, the "Prediction Head" turns the result into a guess for the next token.

{{FIG:rk2_floor|One floor. The token goes to the archive and comes back with news, then to a few advisers, and then up.}}

Attention moves information **between** tokens. An expert changes each token **by itself**, without looking at the others, even when many tokens are worked on together. In V4 the two take turns: first collect, then think.

## Which archive on which floor? {§4.2.1}

> [!PAPER] · §4.2.1 · page 25
> [![The settings of V4-Pro](/img/papers/deepseek-v4/p2-pro.png)](/img/papers/deepseek-v4/p2-pro.png)
>
> **What it says:** "We set the number of Transformer layers to 61". "For the first two layers, we use HCA." After that, CSA and HCA are "used in an interleaved manner".
>
> **What it means:**
>
> "Interleaved" means that they take turns. One floor makes a card every 4 pages, the next a card every 128. So a token gets a closer view and a wider view, again and again on its way up.

> [!PAPER] · §4.2.1 · page 24
> [![The settings of V4-Flash](/img/papers/deepseek-v4/p2-flash.png)](/img/papers/deepseek-v4/p2-flash.png)
>
> **What it says:** Flash has 43 layers. "For the first two layers, we use pure sliding window attention."
>
> **What it means:**
>
> On each of the first two floors of Flash, a token looks directly only at the last 128 tokens, itself included. These floors keep no cards at all. The paper does not say why Pro and Flash differ here.

We read the order of the layers from the two settings files:

{{FIG:layers|Each small bar is one layer. After the first two, the two kinds of attention take turns. Hover over a bar to see its number.}}

These are the main sizes. All of them are in the paper, and the settings files agree:

| Setting | V4-Flash | V4-Pro |
|---|---|---|
| Layers | 43 | 61 |
| Width: numbers for one token, inside a room | 4,096 | 7,168 |
| Experts to choose from, in each layer | 256 | 384 |
| Inner width of one expert | 2,048 | 3,072 |
| Experts for each token | 6, and 1 shared | 6, and 1 shared |
| CSA cards picked, at most | 512 | 1,024 |

Two notes. On the stairs between the rooms, a token is four such lists of numbers, not one ([Part 3](part-3-safer-shortcuts.md)). And each layer also reads up to 128 recent tokens in full, beside the cards.

## How a token chooses its advisers {§2.1}

> [!DEFINITION] Routing
> The choice of six experts for a token. In most layers, each expert gets a score for how well it fits. A small correction is added, and the six highest results win. In each of the first three layers, a fixed table chooses the six. In all layers, the scores without the correction decide how much each answer counts.

One more expert, the **shared** one, works on every token. It is not part of the choice.

> [!PAPER] · §2.1 · page 7
> [![The new function for the expert scores](/img/papers/deepseek-v4/p2-moe-score.png)](/img/papers/deepseek-v4/p2-moe-score.png)
>
> **What it says:** "we change the activation function that computes the affinity scores from Sigmoid(·) into Sqrt(Softplus(·))".
>
> **What it means:**
>
> The model first computes a raw number for the match between token and expert. It can be negative. A function then turns it into a positive score. V4 uses another function than V3.

The idea in one sentence: a great match should count clearly more than a fair one. Here are both functions:

$$
\text{Sigmoid}(x) = \frac{1}{1 + e^{-x}}
\qquad
\text{Sqrt(Softplus)}(x) = \sqrt{\ln(1 + e^{x})}
$$

| Symbol | Meaning |
|---|---|
| $$x$$ | the raw match of the token and one expert |
| $$e$$ | the number 2.718..., the base of the natural logarithm |
| $$\ln$$ | the natural logarithm |

The names come from the paper, in §2.1. The formulas are the usual definitions, and DeepSeek's published code uses the same ones.

Why do they differ? Both grow with $$x$$. For a large $$x$$, the term $$e^{-x}$$ is almost 0, so the sigmoid comes very close to 1 and has no room left. But $$\ln(1 + e^{x})$$ is then almost $$x$$ itself. So the new score is close to $$\sqrt{x}$$. That has no upper limit, although it climbs more and more slowly.

Take two experts by hand, a fair match with $$x = 2$$ and a great one with $$x = 8$$:

| | $$x = 2$$ | $$x = 8$$ | great compared with fair |
|---|---|---|---|
| Sigmoid | 0.881 | 0.9997 | 1.13 times |
| Sqrt(Softplus) | 1.458 | 2.828 | 1.94 times |

Say that both experts are among the chosen six. The model divides each of the six scores by their sum. Then it multiplies all six by one fixed number, 1.5 in Flash and 2.5 in Pro. Both steps change all six by the same factor, so the ratio of two experts stays.

So with the sigmoid, the great expert counts hardly more than the fair one. With the new function, it counts almost twice as much.

{{FIG:scores|After about 4, the sigmoid is almost flat, just below 1. The new score still rises, but slowly, because of the square root.}}

> [!NOTE]
> The paper gives no reason for this change, and shows no test of it. What we wrote is what the formulas do. That it was DeepSeek's reason is our guess.

### Keeping the advisers equally busy

If all tokens run to the same few experts, the others learn nothing, and some GPUs wait for others. V4 keeps the method of V3, for the layers that choose by score. Each expert has a small correction, which is added to its score only for the choice.

**During training**, the correction goes down a little if the expert was too busy in the last batch of texts. It goes up if the expert had too little to do. When the finished model writes, the corrections no longer change.

"Auxiliary-loss-free" in the box above is the name of this method. A second, very weak rule in training works against an extreme imbalance inside a single text. It does not make all loads equal.

## Three floors with a fixed table {§2.1}

> [!PAPER] · §2.1 · page 7
> [![Free choice of nodes, and hash routing in the first layers](/img/papers/deepseek-v4/p2-moe-nodes.png)](/img/papers/deepseek-v4/p2-moe-nodes.png)
>
> **What it says:** V4 removes "the constraint on the number of routing target nodes". The first layers use "Hash routing", which picks experts by "a predefined hash function with regard to the input token ID".
>
> **What it means:**
>
> A node is one computer with several GPUs. In V3, the experts of a token had to sit on a few nodes, to save traffic. V4 drops this rule, so a token may choose freely.
>
> The second change is for the first three layers. V3 had no experts there, only one large block for everybody. V4 has experts, but a fixed table for each layer chooses them.

{{FIG:rk2_hash|V4-Flash. In the first three layers, the number of the token decides, and each of the three has its own table. In all later layers, the six highest corrected scores win.}}

Why a table? The paper gives no reason. It is not that the text is still unknown: even in the first layer, attention comes before the experts. The table simply does not use what attention found.

The table only makes the choice. How much each of the six counts still comes from the scores, and so from the text.

Now follow one token through all layers:

{{SCENE:pp_v4_tower|A token climbs the layers. The colour of a step is the kind of attention, and the wall shows the experts of that layer. Pick a model, and watch who chooses in the first three layers.}}

The tables are part of the published model, so we can look inside. We downloaded only the three tables of V4-Flash and the tokenizer, and sent the test part of WikiText-2 through them:

[![Terminal: the experts of some tokens, and the load of the experts](/img/papers/deepseek-v4/v4_part2_hash-run.png)](/img/papers/deepseek-v4/v4_part2_hash-run.png)

Token 3077 is " key", with the space before it. In the first layer it always goes to the experts 5, 35, 55, 133, 173 and 233. It does so for a door key and for a key on a piano.

The table knows only numbers. "key" without the space is another token, 4989, and has other experts. " teapot" is three tokens, and each of them has its own six.

Now look at the load. With 256 experts, an equal share is $$1/256 = 0.39\%$$. If every token came once, each table would be nearly fair: 0.35% to 0.44%. But real text is not like that.

Our text has 287,737 tokens. Each one visits 6 chosen experts, so there are $$6 \times 287{,}737 = 1{,}726{,}422$$ visits in a layer. In the first layer, expert 50 gets 25,038 of them, or 1.45%. More than half of these, 14,002, come from the single token " the", and 6,770 from " of". The idlest expert gets 2,637 visits, or 0.15%.

{{FIG:hashload|A nearly fair table still gives an unequal load, because some tokens are so common. The busiest expert gets 3.7 times an equal share.}}

> [!WARNING] What this test does not show
> We used English Wikipedia only. Code, or a mix of many languages, would load the experts in another way. We also did not run the model. We only counted where its tables send the tokens.

## Count the weights yourself

"1.6T" is easy to read over. Let us build it from the settings. One expert has three matrices. Each one connects the 7,168 numbers that describe a token with the 3,072 numbers inside the expert:

$$
W_{\text{expert}} = 3 \times d \times w = 3 \times 7{,}168 \times 3{,}072 = 66{,}060{,}288
$$

| Symbol | Meaning | V4-Pro |
|---|---|---|
| $$d$$ | width: the numbers for one token that enter a room | 7,168 |
| $$w$$ | inner width of one expert | 3,072 |
| $$W_{\text{expert}}$$ | weights of one expert | 66 million |

Each layer has 384 experts and the shared one, and there are 61 layers:

$$
61 \times 385 \times 66{,}060{,}288 \approx 1{,}551 \text{ billion}
$$

So the experts alone are almost the whole model. And for one token, only 7 of the 385 work in each layer:

$$
61 \times 7 \times 66{,}060{,}288 \approx 28 \text{ billion}
$$

The other active weights, in billions, are 19.47 for attention and 0.93 for the table that gives the next token. Another 0.25 are for the choice of experts, the shortcuts and the norms, which keep the numbers in a good range. Together:

$$
28.21 + 19.47 + 0.93 + 0.25 \approx 48.9 \text{ billion}
$$

We count all attention weights as active. That is a tiny bit too many. A few weights of the card maker work only for one place in a group, or only when a group is full. "Sparse" attention saves something else: it reads fewer stored entries.

Our script adds up all trained weights in DeepSeek's published code, also the small ones:

[![Terminal: the weights of V4-Flash and V4-Pro, by kind](/img/papers/deepseek-v4/v4_part2_count-run.png)](/img/papers/deepseek-v4/v4_part2_count-run.png)

For Flash we get 284.3 billion, and 13.3 billion at work. The paper says 284B and 13B. For Pro we get 1,573 billion and 48.9 billion, and the paper says 1.6T and 49B. These numbers leave out the extra layer, which comes next.

We also compared our totals, for the main model and for the extra layer, with the list of contents in DeepSeek's weight files. They agree to the last weight. The numbers of active weights are not in these files, so they stay our estimate.

> [!TIP] Try it yourself
> Count the experts of V4-Flash: $$d = 4{,}096$$, $$w = 2{,}048$$, 256 experts and a shared one, 43 layers.

<details><summary>The answer</summary>

One expert: $$3 \times 4{,}096 \times 2{,}048 = 25{,}165{,}824$$. All of them: $$43 \times 257 \times 25{,}165{,}824 \approx 278$$ billion. That is about 98% of the 284.3 billion.

</details>

> [!WARNING] A common mistake
> "Only 49 billion weights work, so I need memory for only 49 billion." No. The next token may choose other experts, so all 1.6 trillion must be within reach. A mixture of experts saves work, not storage.

## One floor on the side {§2.1}

> [!PAPER] · §2.1 · page 7
> [![Multi-token prediction stays the same](/img/papers/deepseek-v4/p2-mtp.png)](/img/papers/deepseek-v4/p2-mtp.png)
>
> **What it says:** V4 uses multi-token prediction (MTP) as in V3, "without modification".
>
> **What it means:**
>
> A normal model guesses the next token. One extra layer also guesses the token after that. It takes the result of the main model, together with the next token, and predicts the one that follows. In training, the next token is known from the text. So the model has more to learn from each text.
>
> When the model writes, the extra guess can save time, if the operator wants that. The main model checks the proposed token. If it accepts the token, the text grows by two tokens in one step.

> [!TAKEAWAYS]
> - V4-Pro has 61 layers and V4-Flash 43. Each has one attention step and one expert step.
> - From the third layer on, the two kinds of attention, CSA and HCA, take turns. Before that, Pro has two HCA layers, and Flash two layers with only the recent window.
> - A token uses 6 chosen experts and 1 shared expert in each layer.
> - In each of the first three layers, a fixed table chooses the six. Later, the six highest scores win, after a small correction.
> - Without the extra layer, the experts hold 98.6% of the weights of Pro and 97.8% of Flash. Our count agrees with the paper.

## Check yourself

<details><summary>What does attention do that the experts cannot?</summary>

It moves information between tokens. An expert changes each token by itself, and never looks at its neighbours.

</details>

<details><summary>Two experts have the raw matches 6 and 12. Why can the sigmoid hardly tell them apart?</summary>

Both scores are very close to 1: 0.9975 and 0.99999. The second is higher, but the difference is tiny. Sqrt(Softplus) gives about 2.45 and 3.46.

</details>

<details><summary>Each of the first three layers has its own table, and each table is nearly fair. Why are some experts still much busier?</summary>

Each table is nearly fair if every token comes once. In real text some tokens, such as " the", come far more often than others.

</details>

<details><summary>Why are there 1.6 trillion weights, but only 49 billion active ones?</summary>

Almost all weights are in the experts, and each token uses only 7 of the 385 in a layer.

</details>

You have seen the rooms. But how does the messenger get from floor to floor without losing the news? [Part 3](part-3-safer-shortcuts.md) looks at the stairs.

## The page on one map

{{MAP:part-2-the-whole-machine}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) and [V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)

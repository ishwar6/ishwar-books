---
title: "Reading Rules from the Weights"
description: "A trained model is a pile of numbers that nobody wrote. What does it mean to read its rules back out, and why does the paper start with models that are far too small to be useful?"
part: 1.1
covers: "Introduction, Model Simplifications"
date: 2026-10-12
tags: [interpretability, transformers, residual-stream, circuits]
---

A trained language model is a big pile of numbers. Even the small two-layer model in this series has 52 million of them. Nobody chose these numbers by hand: training found them. The model uses them to predict the next word, and it does this well. But if you ask "what rule did it learn?", the numbers do not say.

In December 2021, a team at Anthropic published a long web article, [*A Mathematical Framework for Transformer Circuits*](https://transformer-circuits.pub/2021/framework/index.html). It tried to read the rules out of the numbers. It took the smallest transformers it could and wrote them in a new but exactly equal way. Then each one is a **sum of simple pieces** that you can read straight from the weights.

This page answers the first question: what does "reading the rules" mean, and which parts of a normal model must go before it works?

A few words on how to read. A teal box shows the paper's own words and what they mean. A yellow box explains one new word. All our measurements use small public models, run with the TransformerLens library on an ordinary computer.

## The paper {§Title}

> [!PAPER] · Title and authors
> [![The title, authors, affiliation (Anthropic) and date (Dec 22, 2021) of the paper](/img/papers/circuits/p1-title.png)](/img/papers/circuits/p1-title.png)
>
> **What it says:** the key word of the title is "framework". Twenty-five authors from Anthropic wrote it, and it is dated 22 December 2021.
>
> **What it means:**
>
> A framework is not a new machine. It is a new way to write an old machine down. Think of a map of the city you already live in: the streets stay the same, but now you can find your way.
>
> So the paper does not train a new kind of model. It writes the usual transformer in a different but exactly equal form, a set of equations and names that a person can read. The paper's findings are not added on top. They fall out of that new way of writing.
>
> The same vocabulary then carried a long series from the same group: induction heads, superposition, sparse autoencoders and circuit tracing. [They all build on](part-7-after-the-paper.md) the words set out here.

A **circuit** is a small part of a network that does one understandable job, such as "after the word *Barack*, predict *Obama*". The word comes from earlier work, [the Distill Circuits thread](https://distill.pub/2020/circuits/), which found such parts inside an image network.

> [!DEFINITION] Token
> One unit of text that a language model reads. A token is a word, a piece of a word, or a symbol. " Barack" (with its leading space) is one token. "Dursley" might be three: "D", "urs", "ley". The model never sees letters, only token numbers.

> [!DEFINITION] Vocabulary
> The fixed list of all tokens a model knows. Each token has a number, its index in the list. The small models in this series have a vocabulary of 48,262 tokens; GPT-2 has 50,257.

## Why reverse-engineer a model? {§Introduction}

> [!PAPER] · Introduction
> [![The introduction paragraph defining mechanistic interpretability as reverse engineering, like turning binaries into source code](/img/papers/circuits/p1-intro-reverse.png)](/img/papers/circuits/p1-intro-reverse.png)
>
> **What it says:** large language models keep surprising their own builders. New abilities and harmful behaviours are sometimes found years after training. One answer is **mechanistic interpretability**: reverse-engineering "the detailed computations performed by transformers", the way a programmer turns binaries back into source code.
>
> **What it means:**
>
> A **compiler** turns readable source code into a binary file that a computer runs but a person cannot read. If you only have the binary, you **reverse engineer** it: you work back from the bytes to what the program does.
>
> A trained transformer is in the same place. Training is the compiler, the weights are the binary, and nobody ever wrote the source code. Mechanistic interpretability tries to recover it.
>
> This sets a high goal. A rough story, such as "the model looks at *Barack*", is not enough. The goal is the exact computation, in a form a person can read.

<figure class="fig"><svg viewBox="0 0 760 372" role="img" aria-label="Two rows. Top: source code is compiled into an unreadable binary file, and reverse engineering goes back from the binary to readable code. Bottom: training turns an unknown algorithm into 52 million weights, and mechanistic interpretability tries to go back from the weights to the algorithm."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="34.0" text-anchor="start">Ordinary software</text><rect class="box-1" x="24.0" y="48.0" width="230.0" height="84.0" rx="10"/><text class="t-note" x="139.0" y="70.0" text-anchor="middle">source code</text><text class="t-code" x="40.0" y="94.0" text-anchor="start">if word == "Barack":</text><text class="t-code" x="40.0" y="112.0" text-anchor="start">    say("Obama")</text><line class="edge" x1="262.0" y1="90.0" x2="466.0" y2="90.0" marker-end="url(#ah)"/><text class="t-tick" x="364.0" y="82.0" text-anchor="middle">compiler</text><rect class="box" x="474.0" y="48.0" width="262.0" height="84.0" rx="10"/><text class="t-note" x="605.0" y="70.0" text-anchor="middle">binary file</text><text class="t-code" x="490.0" y="94.0" text-anchor="start">cf fa ed fe 0c 00 00 01</text><text class="t-code" x="490.0" y="112.0" text-anchor="start">00 00 00 00 02 00 00 00 ...</text><path class="drop" d="M605,136 C605,166 139,166 139,138" marker-end="url(#ah)"/><text class="t-note" x="372.0" y="180.0" text-anchor="middle">reverse engineering</text><text class="t-title" x="24.0" y="204.0" text-anchor="start">A trained transformer</text><rect class="box-3" x="24.0" y="218.0" width="230.0" height="84.0" rx="10"/><text class="t-note" x="139.0" y="240.0" text-anchor="middle">the algorithm</text><text class="t-tick" x="40.0" y="264.0" text-anchor="start">(unknown: this is what</text><text class="t-tick" x="40.0" y="282.0" text-anchor="start"> we want to find)</text><line class="edge" x1="262.0" y1="260.0" x2="466.0" y2="260.0" marker-end="url(#ah)"/><text class="t-tick" x="364.0" y="252.0" text-anchor="middle">training</text><rect class="box" x="474.0" y="218.0" width="262.0" height="84.0" rx="10"/><text class="t-note" x="605.0" y="240.0" text-anchor="middle">weights</text><text class="t-tick" x="490.0" y="264.0" text-anchor="start">52,094,086 numbers:</text><text class="t-tick" x="490.0" y="282.0" text-anchor="start">0.044, -0.074, -0.164 ...</text><path class="drop" d="M605,306 C605,336 139,336 139,308" marker-end="url(#ah)"/><text class="t-note" x="372.0" y="350.0" text-anchor="middle">mechanistic interpretability</text></svg><figcaption>This is the comparison the paper makes. At the top, a compiler turns readable source code into an unreadable binary (the bytes shown are the real first bytes of the Python program), and reverse engineering goes back. At the bottom, training turns an unknown algorithm into weights (the 52 million numbers of the two-layer model we use; the first three are shown), and mechanistic interpretability tries to go back.</figcaption></figure>

> [!DEFINITION] Mechanistic interpretability
> Mechanistic interpretability means explaining a neural network by finding the exact steps it computes. The steps are described with its weights and its inner signals. It is like explaining a program by reading its code. "Mechanistic" means that we describe the mechanism, not only the behaviour.

> [!DEFINITION] Weights (parameters)
> Weights are the numbers inside a network that training adjusts. A weight matrix is a table of such numbers. "Reading a rule from the weights" means finding the rule by looking at these tables, without running the model on any text.

Why want this? The paper's answer is safety. If we could read the algorithm, we could explain known problems and find new ones. Perhaps we could even foresee the problems of bigger models that do not exist yet.

### Start with the smallest models {§Introduction}

Modern models are huge, so the authors "start with the simplest possible models and work our way up": transformers with **two layers or fewer** and **only attention blocks**. The plan is to find simple patterns in these toy models, then look for them in big ones. [The follow-up paper](https://arxiv.org/abs/2209.11895) did that.

The paper's summary of results has one finding per model size:

- **Zero layers:** the model learns **bigram** statistics, readable straight from the weights ([a table of word pairs](circuits-zero-layers-a-table-of-word-pairs.md)).
- **One layer:** the model learns bigrams plus **skip-trigrams**, patterns "A … B C" where token A earlier and token B now make C more likely ([one-layer models](part-4-one-layer-models.md)).
- **Two layers:** heads combine into **induction heads**, which continue a pattern seen earlier in the text ([induction heads](part-6-induction-heads.md)).

<figure class="fig"><svg viewBox="0 0 760 460" role="img" aria-label="Three attention-only models side by side: zero layers (embed then unembed: bigram statistics, covered in Part 1), one layer of eight heads (bigrams plus skip-trigrams, Parts 2 to 4), and two layers of eight heads (heads compose into induction heads, Parts 5 and 6)."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="380.0" y="22.0" text-anchor="middle">The paper climbs a ladder of attention-only models</text><rect class="box-ghost" x="40.0" y="36.0" width="190.0" height="334.0" rx="12"/><text class="t-title" x="135.0" y="62.0" text-anchor="middle">zero layers</text><rect class="box" x="80.0" y="326.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="135.0" y="343.5" text-anchor="middle">tokens</text><line class="edge" x1="135.0" y1="324.0" x2="135.0" y2="310.0" marker-end="url(#ah)"/><rect class="box-1" x="80.0" y="280.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="135.0" y="297.5" text-anchor="middle">embed W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><line class="edge" x1="135.0" y1="280.0" x2="135.0" y2="136.0" marker-end="url(#ah)"/><rect class="box-3" x="80.0" y="108.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="135.0" y="125.5" text-anchor="middle">unembed W<tspan baseline-shift="sub" style="font-size:72%">U</tspan></text><line class="edge" x1="135.0" y1="108.0" x2="135.0" y2="96.0" marker-end="url(#ah)"/><text class="t-tick" x="135.0" y="90.0" text-anchor="middle">logits</text><text class="t-note" x="135.0" y="398.0" text-anchor="middle">bigram statistics</text><text class="t-tick" x="135.0" y="416.0" text-anchor="middle">"Barack" → "Obama"</text><text class="t-muted" x="135.0" y="446.0" text-anchor="middle">Part 1 (this part)</text><rect class="box-ghost" x="285.0" y="36.0" width="190.0" height="334.0" rx="12"/><text class="t-title" x="380.0" y="62.0" text-anchor="middle">one layer</text><rect class="box" x="325.0" y="326.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="380.0" y="343.5" text-anchor="middle">tokens</text><line class="edge" x1="380.0" y1="324.0" x2="380.0" y2="310.0" marker-end="url(#ah)"/><rect class="box-1" x="325.0" y="280.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="380.0" y="297.5" text-anchor="middle">embed W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><line class="edge" x1="380.0" y1="280.0" x2="380.0" y2="252.0" marker-end="url(#ah)"/><rect class="box-2" x="318.0" y="224.0" width="124.0" height="26.0" rx="6"/><text class="t-tick" x="380.0" y="241.5" text-anchor="middle">layer 0: 8 heads</text><circle class="node" cx="456" cy="237" r="9"/><text class="t-tick" x="456.0" y="241.5" text-anchor="middle">+</text><line class="edge" x1="380.0" y1="224.0" x2="380.0" y2="136.0" marker-end="url(#ah)"/><rect class="box-3" x="325.0" y="108.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="380.0" y="125.5" text-anchor="middle">unembed W<tspan baseline-shift="sub" style="font-size:72%">U</tspan></text><line class="edge" x1="380.0" y1="108.0" x2="380.0" y2="96.0" marker-end="url(#ah)"/><text class="t-tick" x="380.0" y="90.0" text-anchor="middle">logits</text><text class="t-note" x="380.0" y="398.0" text-anchor="middle">bigrams + skip-trigrams</text><text class="t-tick" x="380.0" y="416.0" text-anchor="middle">"A … B C", simple copying</text><text class="t-muted" x="380.0" y="446.0" text-anchor="middle">Parts 2 to 4</text><rect class="box-ghost" x="530.0" y="36.0" width="190.0" height="334.0" rx="12"/><text class="t-title" x="625.0" y="62.0" text-anchor="middle">two layers</text><rect class="box" x="570.0" y="326.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="625.0" y="343.5" text-anchor="middle">tokens</text><line class="edge" x1="625.0" y1="324.0" x2="625.0" y2="310.0" marker-end="url(#ah)"/><rect class="box-1" x="570.0" y="280.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="625.0" y="297.5" text-anchor="middle">embed W<tspan baseline-shift="sub" style="font-size:72%">E</tspan></text><line class="edge" x1="625.0" y1="280.0" x2="625.0" y2="252.0" marker-end="url(#ah)"/><rect class="box-2" x="563.0" y="224.0" width="124.0" height="26.0" rx="6"/><text class="t-tick" x="625.0" y="241.5" text-anchor="middle">layer 0: 8 heads</text><circle class="node" cx="701" cy="237" r="9"/><text class="t-tick" x="701.0" y="241.5" text-anchor="middle">+</text><line class="edge" x1="625.0" y1="224.0" x2="625.0" y2="196.0" marker-end="url(#ah)"/><rect class="box-2" x="563.0" y="168.0" width="124.0" height="26.0" rx="6"/><text class="t-tick" x="625.0" y="185.5" text-anchor="middle">layer 1: 8 heads</text><circle class="node" cx="701" cy="181" r="9"/><text class="t-tick" x="701.0" y="185.5" text-anchor="middle">+</text><line class="edge" x1="625.0" y1="168.0" x2="625.0" y2="136.0" marker-end="url(#ah)"/><rect class="box-3" x="570.0" y="108.0" width="110.0" height="26.0" rx="6"/><text class="t-tick" x="625.0" y="125.5" text-anchor="middle">unembed W<tspan baseline-shift="sub" style="font-size:72%">U</tspan></text><line class="edge" x1="625.0" y1="108.0" x2="625.0" y2="96.0" marker-end="url(#ah)"/><text class="t-tick" x="625.0" y="90.0" text-anchor="middle">logits</text><text class="t-note" x="625.0" y="398.0" text-anchor="middle">heads compose:</text><text class="t-tick" x="625.0" y="416.0" text-anchor="middle">induction heads</text><text class="t-muted" x="625.0" y="446.0" text-anchor="middle">Parts 5 and 6</text></svg><figcaption>The ladder that the paper climbs. Each model adds one layer of attention heads (eight in our models). Each step adds a new kind of rule. This series follows the same ladder.</figcaption></figure>

> [!DEFINITION] Bigram
> A pair of tokens that follow each other, such as "Hong Kong". **Bigram statistics** are the probabilities of the next token given only the current token: how often "Kong" comes after "Hong". A bigram model ignores everything earlier in the text.

> [!DEFINITION] Layer and attention head
> A transformer is a stack of **layers**. Here each layer is a group of **attention heads** running side by side. A head lets each token look at earlier tokens and copy some information from them. For now, a head is just "a box that reads a vector and adds something to it". A later page [opens one up](part-2-one-attention-head.md).

## The simplifications {§Model Simplifications}

> [!PAPER] · Model Simplifications
> [![The Model Simplifications paragraphs: attention-only transformers, no biases, no layer normalization](/img/papers/circuits/p1-simplifications.png)](/img/papers/circuits/p1-simplifications.png)
>
> **What it says:** the paper makes one big change: it removes the MLP layers. One reason is that the authors "had much less success in understanding MLP layers". It also makes two small changes, but only in the equations. It leaves out biases and layer norm, because both can be folded into the weights (layer norm only up to a scale).
>
> **What it means:**
>
> Think of a recipe with only two kinds of steps: "multiply by" and "add". You can merge and reorder such steps freely, and the dish stays the same. Without MLPs and layer norm, almost every step in the model is a matrix multiplication or an addition.
>
> That is the property the whole paper needs. It lets the model split into a sum of pieces that can each be read alone. A non-linear step in the middle would mix the pieces, and the split would fail.
>
> The three changes do not cost the same. The big one is a real loss; the two small ones cost almost nothing. We take them one at a time.

A normal transformer layer (GPT-2, for example) has layer normalization, attention heads, an MLP, and biases inside each. The paper's equations keep only the attention heads.

<figure class="fig"><svg viewBox="0 0 760 410" role="img" aria-label="Left: a standard transformer block with layer norm, attention heads with biases, an addition, another layer norm, an MLP with biases and another addition. Right: the paper's toy block keeps only the attention heads and the addition. The MLP is dropped because it was too hard to read; layer norm and biases are dropped because they can be folded into the weights."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="190.0" y="24.0" text-anchor="middle">A standard block (GPT-2 style)</text><text class="t-title" x="570.0" y="24.0" text-anchor="middle">The paper's toy block</text><line class="edge-dim" x1="380.0" y1="14.0" x2="380.0" y2="384.0"/><line class="edge" x1="60.0" y1="372.0" x2="60.0" y2="44.0" marker-end="url(#ah)"/><text class="t-math" x="52.0" y="372.0" text-anchor="end">x</text><rect class="waste" x="100.0" y="340.0" width="210.0" height="28.0" rx="6"/><text class="t-tick" x="205.0" y="358.5" text-anchor="middle">layer norm</text><line class="edge" x1="60.0" y1="354.0" x2="100.0" y2="354.0"/><rect class="box-2" x="100.0" y="288.0" width="210.0" height="28.0" rx="6"/><text class="t-tick" x="205.0" y="306.5" text-anchor="middle">attention heads + biases</text><line class="edge" x1="60.0" y1="302.0" x2="100.0" y2="302.0"/><circle class="node" cx="60" cy="250" r="10"/><text class="t-tick" x="60.0" y="254.5" text-anchor="middle">+</text><text class="t-muted" x="80.0" y="255.0" text-anchor="start">add to stream</text><rect class="waste" x="100.0" y="184.0" width="210.0" height="28.0" rx="6"/><text class="t-tick" x="205.0" y="202.5" text-anchor="middle">layer norm</text><line class="edge" x1="60.0" y1="198.0" x2="100.0" y2="198.0"/><rect class="waste" x="100.0" y="132.0" width="210.0" height="28.0" rx="6"/><text class="t-tick" x="205.0" y="150.5" text-anchor="middle">MLP (+ biases)</text><line class="edge" x1="60.0" y1="146.0" x2="100.0" y2="146.0"/><circle class="node" cx="60" cy="94" r="10"/><text class="t-tick" x="60.0" y="98.5" text-anchor="middle">+</text><text class="t-muted" x="80.0" y="99.0" text-anchor="start">add to stream</text><line class="edge" x1="440.0" y1="372.0" x2="440.0" y2="44.0" marker-end="url(#ah)"/><rect class="box-2" x="480.0" y="236.0" width="200.0" height="28.0" rx="6"/><text class="t-tick" x="580.0" y="254.5" text-anchor="middle">attention heads</text><line class="edge" x1="440.0" y1="250.0" x2="480.0" y2="250.0"/><circle class="node" cx="440" cy="196" r="10"/><text class="t-tick" x="440.0" y="200.5" text-anchor="middle">+</text><text class="t-muted" x="460.0" y="201.0" text-anchor="start">add to stream</text><rect class="waste" x="470.0" y="287.0" width="12.0" height="12.0" rx="2"/><text class="t-note" x="490.0" y="298.0" text-anchor="start">no MLP: the big change</text><text class="t-muted" x="490.0" y="315.0" text-anchor="start">MLP layers were too hard to read</text><rect class="waste" x="470.0" y="327.0" width="12.0" height="12.0" rx="2"/><text class="t-note" x="490.0" y="338.0" text-anchor="start">no layer norm</text><text class="t-muted" x="490.0" y="355.0" text-anchor="start">folded into nearby weights</text><rect class="waste" x="470.0" y="367.0" width="12.0" height="12.0" rx="2"/><text class="t-note" x="490.0" y="378.0" text-anchor="start">no biases</text><text class="t-muted" x="490.0" y="395.0" text-anchor="start">folded in with an always-1 input</text><text class="t-tick" x="560.0" y="100.0" text-anchor="middle">one equation per layer:</text><text class="t-math" x="560.0" y="126.0" text-anchor="middle">x  ←  x  +  Σ h(x)</text></svg><figcaption>On the left is a standard GPT-2 style block, with layer norm, attention heads with biases, an addition, a second layer norm, an MLP with biases and a second addition. On the right, the paper's toy block keeps only the attention heads and the addition. The dashed red parts are removed.</figcaption></figure>

### 1. No MLP layers: the big change

> [!DEFINITION] MLP layer
> MLP stands for "multi-layer perceptron". In a transformer, an MLP takes each token's vector and multiplies it by a big matrix, to about 4 times the width. Then it applies a non-linear function such as GeLU to every number. A second matrix brings the vector back to the original width. It works on each token separately.
>
> In GPT-2 small, one MLP has 2 × 768 × 3,072 = 4.7 million weights. That is twice as many as the four 768 × 768 attention matrices of the same layer.

**Why remove it.** Attention heads raise new questions, and studying them alone answers these cleanly. And, honestly, MLPs were much harder to understand. Their non-linear function breaks the "sum of pieces" picture.

**What it costs.** It costs a lot, and the paper calls it "a major weakness". These models are toys. They learn real behaviours, such as copying, but real models have MLPs. Later work [went back to them](part-7-after-the-paper.md).

### 2. No biases: a free change

> [!DEFINITION] Bias
> A bias is an extra vector added after a matrix multiplication, as in $$y=Wx+b$$. It lets a layer output something even when its input is zero.

**Why remove it.** A bias can always be turned into one more column of weights. Add an extra input number that is always 1, and put the bias in the matching column:

$$
W x+b\;=\;\begin{bmatrix}W&b\end{bmatrix}\begin{bmatrix}x\\1\end{bmatrix}
$$

Read it in words: multiplying the bigger matrix by the longer vector gives $$W x$$ (from the first columns) plus $$b\times1$$ (from the last column). Here $$W$$ is any weight matrix (say $$m\times n$$), $$x$$ is the input ($$n$$ numbers), $$b$$ is the bias ($$m$$ numbers). The new matrix $$[W\;b]$$ is $$m\times(n+1)$$.

A tiny check from our toy script, with $$W=\begin{bmatrix}2&1\\0&3\end{bmatrix}$$, $$b=(1,-1)$$ and $$x=(4,5)$$:

$$
\begin{aligned}
W x+b&=(13,15)+(1,-1)\\
&=(14,14)
\end{aligned}
$$

The bigger matrix times the longer vector gives the same answer:

$$
\begin{bmatrix}2&1&1\\0&3&-1\end{bmatrix}\begin{bmatrix}4\\5\\1\end{bmatrix}=\begin{bmatrix}14\\14\end{bmatrix}
$$

**What it costs.** It costs nothing. A model with biases is a model without biases plus one always-1 dimension. The paper adds that in attention-only models the biases mostly act like a fixed bias on the final scores. We see exactly that [in a real model](circuits-the-stream-is-a-sum.md).

### 3. No layer normalization: almost free

> [!DEFINITION] Layer normalization (layer norm)
> Layer norm is a step that rescales each token's vector before a layer uses it. It subtracts the vector's mean and divides by its size (its standard deviation). Then it multiplies by learned weights and adds a learned bias. It keeps the numbers in a steady range during training.

**Why remove it.** The learned multiply-and-add part is linear, so it can be merged into the next matrix. What is left, "divide by the size", changes a vector's scale but not its direction: layer norm folds into nearby weights "up to a variable scaling".

**What it costs.** It costs very little. TransformerLens does this folding when it loads a model. We loaded `attn-only-2l` folded and unfolded, ran both on the same 31-token prompt, and compared every output log-probability:

```text
== 2. FOLDING LAYER NORM INTO THE WEIGHTS
  prompt has 31 tokens; largest change in any log-probability after folding: 7.82e-05
```

A change of 0.00008 is rounding noise: the folded model is the same model. The division by the size cannot be folded. It is one positive number per token: it changes the length of the vector, not its direction. It still matters, because it can change the attention scores and the final probabilities. So when we split the model into pieces, we take this number from a real run and hold it fixed.

> [!TAKEAWAYS]
> - **Mechanistic interpretability** reverse-engineers the exact computation inside a network, like turning a binary back into source code.
> - The paper starts small: transformers with zero, one and two layers, and attention only.
> - Dropping the MLP layers is a real loss. The paper calls it "a major weakness".
> - Dropping biases is free, because a bias is one more column of weights for an input that is always 1.
> - Dropping layer norm is almost free. Folding it into the weights changed no log-probability by more than 0.00008.

## Check yourself

<details>
<summary>The paper does not build a new model. So what is new in it?</summary>

A new way to write the usual model. The equations give the same outputs. But in the new form the model is a sum of pieces, and a person can read each piece alone.

</details>

<details>
<summary>Why is an MLP layer a problem for this plan, when a bias is not?</summary>

A bias folds into a matrix, so the model stays a chain of multiplications and additions. An MLP applies a non-linear function to its numbers. Such a step mixes the pieces, and the sum can no longer be split.

</details>

<details>
<summary>A model finds that "Obama" follows "Barack". Which of the three model sizes is enough for this?</summary>

Zero layers. The rule uses only the current token, so it is a bigram.

</details>

**Try it yourself.** Take $$W=\begin{bmatrix}1&2\\0&1\end{bmatrix}$$, $$b=(3,0)$$ and $$x=(1,1)$$. Compute $$W x+b$$. Then fold $$b$$ into a third column, add a 1 to $$x$$, and check that you get the same vector. (Both give $$(6,1)$$.)

Next: with the extra parts gone, the whole model fits in [four short equations](circuits-the-model-in-four-equations.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Model Simplifications" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits) · [the Distill Circuits thread](https://distill.pub/2020/circuits/)


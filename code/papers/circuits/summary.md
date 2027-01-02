---
title: "The Whole Paper on One Page: Reading a Model from Its Weights"
label: Summary
order: -1
description: "A Mathematical Framework for Transformer Circuits from start to end in one sitting: the problem, six ideas with one equation each, one drawing of the whole model, the results in one table, and the limits."
covers: "The whole paper, from the introduction to the comments"
date: 2027-01-02
tags: [interpretability, transformers, circuits, induction-heads, summary]
---

*"The new teacher was Mrs Brindlewick. On Monday the class met Mrs Br..."*

You finish the name at once, and so does a tiny language model that has never seen it. We made the name up. How does the model do it? Somewhere in its 52 million numbers there must be a rule.

*A Mathematical Framework for Transformer Circuits* finds this rule. It does not only watch the model. It reads the rule from the weights. This page tells the whole story, and you need no other page to follow it.

## The paper in five sentences

1. A **language model** predicts the next piece of a text, and its rules are hidden in millions of learned numbers, the **weights**.
2. The paper studies very small models with only attention layers, because there everything can be multiplied out.
3. Such a model is a **sum of paths** from the words to the prediction, and you can read each path alone.
4. With no layer you get a table of word pairs, and with one layer you get rules over three words that mostly copy.
5. With two layers, two heads can form an **induction head**, which finds an earlier copy of the present word and says what came next.

## The problem: numbers without names

Here is a model with four words: the, cat, dog, sat. Inside, each word is a list of three numbers. To predict the next word, the model computes one score for each word. After "the", the scores are

$$
(0,\;2,\;1,\;0)\quad\text{for the, cat, dog, sat}
$$

Such a score is called a **logit**. The **softmax** turns logits into probabilities: raise $$e$$ to each score, and divide by the sum. That gives 0.083, 0.610, 0.225 and 0.083. So the model says "cat".

With four words, you can see the rule: after "the" comes an animal. A real model does the same with a **vocabulary** of 48,262 pieces of words, called **tokens**, and 512 numbers for each. Nobody can look at these numbers and see a rule.

A programmer knows this problem. A finished program is also a long row of numbers. But with patience you can work back to the source code. The paper asks: can we do the same for a model? This field is called **mechanistic interpretability**.

## Idea 1: start small, and let layers only add {§Transformer Overview}

**The problem.** A normal model has too many kinds of parts: attention, other layers called MLPs, extra constants, rescaling steps. You cannot follow all of them at once.

**The idea.** Keep only attention, with at most two layers. Then look at how the layers are joined. Each token has a running list of 512 numbers, the **residual stream**. A layer never replaces this list. It reads it, computes something, and **adds** the result:

$$
x_\text{final}=x_0+\sum_{h}h(x)
$$

$$x_0$$ is the token's own list, made by the **embedding** matrix $$W_{\mathrm{E}}$$. Each $$h(x)$$ is what one attention head added. The **unembedding** matrix $$W_{\mathrm{U}}$$ turns the final list into scores.

**A tiny example.** The word "the" starts as $$(1,0,0)$$. One head adds $$(0,0.5,0)$$, another adds $$(0.2,0,-0.3)$$. The final stream is $$(1.2,0.5,-0.3)$$. Because $$W_{\mathrm{U}}$$ is only a matrix, the scores split in the same way: a share for the word, and a share for each head.

**What it changed.** You can ask a real model who made a prediction. In our two-layer model, one prediction had a score of 20.645. A single head out of sixteen gave 9.63 of it.

There is more. If one layer writes with a matrix $$W_{\mathrm{O}}$$ and a later one reads with $$W_{\mathrm{I}}$$, the product $$W_{\mathrm{I}}W_{\mathrm{O}}$$ connects them directly. The paper calls this a **virtual weight**: it is not stored anywhere, but it is real. The stream is also crowded. In our small model, the heads compute 1,024 numbers and share 512 places.

The full part: [the stream is a sum](circuits-the-stream-is-a-sum.md) and [virtual weights](circuits-virtual-weights-and-bandwidth.md).

## Idea 2: with no layers, a model is a table of word pairs {§Zero-Layer Transformers}

**The problem.** What can a model do if it never looks back?

**The idea.** With no layers, a token goes in and scores come out. The whole model is one product:

$$
T=W_{\mathrm{U}}W_{\mathrm{E}}
$$

This is a table. Each column belongs to the present token and lists the scores of every next token. Training pushes it toward the **bigram** statistics, which say how often one word follows another. If "cat" follows "the" in two cases of three, the best score is $$\log(2/3)=-0.405$$, plus any constant.

**What it changed.** This path never goes away. In every larger model, the same product is the **direct path**, from the present word straight to the output. In our one-layer model, it puts " Obama" first after " Barack", and " States" first after " United".

The full part: [a table of word pairs](circuits-zero-layers-a-table-of-word-pairs.md).

## Idea 3: a head asks two separate questions {§Attention Heads are Independent and Additive}

**The problem.** To look back, a model needs **attention heads**. A head has four weight matrices, for queries, keys, values and outputs. What do they mean?

**The idea.** They only ever work in pairs. So a head is really two matrices:

- $$W_{\mathrm{QK}}=W_{\mathrm{Q}}^{\top}W_{\mathrm{K}}$$ says **where to look**. It gives a score to each pair of places. A place may look only at itself and at earlier places. The softmax turns the scores of a place into weights that add up to 1. These weights are the **attention pattern** $$A$$. The score is $$x_i^{\top}W_{\mathrm{QK}}\,x_j$$: place $$i$$ asks, and place $$j$$ answers.
- $$W_{\mathrm{OV}}=W_{\mathrm{O}}W_{\mathrm{V}}$$ says **what to carry** from the place that was read.

Put together, the head adds this to place $$i$$:

$$
h(x)_i=\sum_j A_{ij}\,W_{\mathrm{OV}}\,x_j
$$

$$A_{ij}$$ is how much place $$i$$ reads place $$j$$, and $$x_j$$ is the stream there.

**A tiny example.** A head has one number for each of two words: 2 and 1. The third word reads the first with weight 0.8 and the second with weight 0.2. It gets $$0.8\times2+0.2\times1=1.8$$.

Now attach the embedding at one end and the unembedding at the other. Both matrices become tables with real words on each side. The paper calls them the **QK circuit** and the **OV circuit**.

{{FIG:p2_ov_real|The OV circuit of one head of our one-layer model, read from the weights with no text at all. When the head reads "tea", it raises tea, Tea, teac and brew. It says again what it reads. (A "-" in front marks a piece with no space before it.)}}

**What it changed.** You can read a head without running the model. This one copies.

The full part: [a head is two matrices](circuits-two-matrices-are-the-whole-head.md) and [two circuits in words](circuits-qk-and-ov-read-as-words.md).

## Idea 4: multiply out, and the model is a sum of paths {§Path Expansion Trick}

**The problem.** In a real model, the head's result is mixed with everything else. How can you study one rule alone?

**The idea.** Use school algebra. Just as $$(1+a)\,b=b+ab$$, a model with one layer splits into separate terms:

$$
T=\underbrace{W_{\mathrm{U}}W_{\mathrm{E}}}_{\text{direct path}}+\sum_h \underbrace{A^h\otimes\big(W_{\mathrm{U}}W_{\mathrm{OV}}^hW_{\mathrm{E}}\big)}_{\text{one path for each head}}
$$

The sign $$\otimes$$ joins two jobs. The matrix on the left mixes places, and the one on the right acts on the list at each place.

One thing stands in the way. The pattern $$A^h$$ comes from a softmax, which is not simple multiplication. So the paper **freezes** it: run the text once, write down the patterns, and then treat them as fixed numbers. Everything that is left is linear. (Our models also have a rescaling step, and we freeze its numbers too.)

**A tiny example.** Our one-layer model reads "I like green tea, so I drink green" and must go on. The score of " tea" is a sum of paths. The direct path gives 5.501, and head 0.3 (layer 0, head 3, counted from 0) gives 5.465.

The direct path and all eight heads give 17.19. Our model also has position vectors and fixed constants, which the equation leaves out. With them, the sum is 20.128, exactly the score of the real model.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_routes"></div><figcaption>A one-layer model as a sum of routes: the direct path and one path through each head.</figcaption></figure>

**What it changed.** A whole model became a list of terms, and each term is a table of words.

The full part: [paths through the model](part-3-paths-through-the-model.md) and [freeze the attention](circuits-freeze-the-attention.md).

## Idea 5: one layer makes rules of three words, and mostly copies {§One-Layer Attention-Only Transformers}

**The problem.** So what is in these tables?

**The idea.** One path through a head is a rule over three words: the word that is read, the present word, and the next word. The paper calls it a **skip-trigram**, because any number of words may stand between the first two. The push on the next word $$c$$ is a product:

$$
\text{push}(c)=A_{\text{present}\leftarrow\text{read}}\times \text{OV}(c,\text{read})
$$

**A tiny example.** "My friend Ralph called me today", and then a quote mark and "R". One head stands on "R" and reads " Ralph" with weight 0.59. Through " Ralph" it raises "alph" by 7.67, and the model gives "alph" a probability of 0.83. Change "Ralph" to "Bob", and the probability is 0.02.

Most heads copy in this way. The paper finds it with one number for each head. Take the **eigenvalues** $$\lambda_i$$ of the OV circuit. An eigenvalue says how much a mix of words pushes that same mix: up if it is positive, down if it is negative. Then the score is

$$
\frac{\sum_i\lambda_i}{\sum_i|\lambda_i|}
$$

It is 1 if all are positive, and near 0 for a random matrix. With eigenvalues 3 and 1, it is $$4/4=1$$. In the paper's model, 10 of 12 heads show significant copying. In ours, six of eight score above 0.7. A high score is strong evidence, not proof: one of our six mostly raises related words, such as " Frankfurt" for " Paris".

**The bug.** The two tables of a head do not talk to each other. Say a head learns "keep ... in mind" and "keep ... at bay". Reading "keep" must then raise both "mind" and "bay". After "in", it also raises "bay", so "keep ... in bay" goes up too. The paper explains such strange errors from the form of the equation.

The full part: [three words make a rule](part-4-one-layer-models.md), [the bugs](circuits-skip-trigram-bugs.md) and [the copy score](circuits-eigenvalues-find-copying.md).

## Idea 6: two heads in two layers learn to repeat {§Two-Layer Attention-Only Transformers}

**The problem.** A copying head knows that a word appeared. It does not know **what came after it**. So a one-layer model cannot finish "Brindlewick". After "Br" it finds "indle" (0.82), because a copying head raises a piece that was there before. But it gives the last piece, "wick", a probability of about 0.001.

**The idea.** With a second layer, a head can read what an earlier head wrote. This is **composition**. The earlier note can change the query, the key or the value of the later head.

An induction head uses the key. In the first layer, a **previous-token head** writes a note at every place: "the token before me was ...". In the second layer, a head stands on "Br" and searches for the note "before me was Br". The note lies on "indle". So the head lands on "indle" and copies it.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_induct"></div><figcaption>The two steps of an induction head. The note moves the search one place to the right.</figcaption></figure>

Call $$W$$ the product of all matrices on the way: embedding, OV of the first head, QK of the second, and embedding again. In the equation of the score, the present token $$t_i$$ now meets the token **before** the source, $$t_{j-1}$$:

$$
s_{ij}=t_i^{\top}\,W\,t_{j-1}+\dots
$$

The **identity** matrix gives back what you put in. If $$W$$ acts like it, the term is large when the two tokens are equal. In our real head, the best match is the same token in 76 of 100 cases.

**A tiny example.** The text is a b c a, and a match scores 4. Only "b" carries the note "a", so it scores 4 and the other three places score 0. Its weight is $$e^4/(e^4+3)=0.948$$. The head copies "b".

**What it changed.** This was a rule that no single head can have, and it does not depend on the words. To use the text so far for a better guess is called **in-context learning**. Copying heads do it in a simple way, and induction heads do it much better. Our two-layer model finishes "Brindlewick" with 0.63, 0.93 and 0.98 for its three pieces.

The full part: [what an induction head does](part-6-induction-heads.md), [how two heads do it](circuits-how-two-heads-do-it.md) and [which heads talk](circuits-which-heads-talk.md).

## How it all fits together

{{FIG:rks_system|The whole two-layer model in one drawing. The stream runs from top to bottom, and the layers only add to it. Head 0.3 leaves a note, and head 1.6 uses the note as a key. Together they are the main part of the induction circuit of our model.}}

This is another model, so its head 0.3 is not the copying head 0.3 from before.

Follow "Br" through the picture. Its own list goes straight down: this is the direct path, which knows only word pairs. On the way, the first layer reads earlier words and adds notes. The second layer reads the words **and** the notes. At the end, $$W_{\mathrm{U}}$$ turns the sum into scores. Since everything was added, you can take the sum apart again and ask each path what it did.

How many paths are there? Our model has two layers of eight heads. That gives $$1+16+64=81$$: the direct path, one for each head, and one for each pair of heads. The pairs are called **virtual heads**.

An induction head is not one of these pairs. In a virtual head, the second head passes on what the first one wrote. In an induction head, the note changes **where** the second head looks. That work hides inside the frozen pattern, so it counts as a path through one head.

## The results that matter

The hardest test is text with no meaning: 50 random tokens, and then the same 50 again. Word statistics cannot help. The **loss** measures the surprise at each token, in units called nats. An even guess costs 10.78, and lower is better. A loss above 10.78 is worse than guessing: the model expects normal text, so it is sure of the wrong tokens.

{{FIG:rks_result|Our runs on the second copy of random tokens. Only the two-layer model is good at it. Switch off either head of the induction circuit, and the skill is gone.}}

| Question | Result | Whose |
|---|---|---|
| Can it repeat random tokens? | one layer 14.83, two layers 3.41 | ours |
| Is head 0.3 needed? | without it, 11.85 | ours |
| Is head 1.6 needed? | without it, 13.04 | ours |
| Do the weights say "match" and "copy"? | both scores +1.00 for head 1.6 | ours |
| How many heads copy in one layer? | 10 of 12 | paper |
| How much do paths through one head lower the loss? | 5.2 nats | paper |
| How much more do paths through two heads lower it? | 0.3 nats | paper |

The score for "match" and "copy" is the eigenvalue score of Idea 5. For "copy" it is taken of the OV circuit, and for "match" of the matrix $$W$$ of Idea 6.

**How to read this carefully.** Our models are not the paper's models: they are open ones with eight heads in a layer, and the paper's have twelve. So compare the pattern, not the digits. In our model, the paths through two heads gave 1.13 nats, more than the paper's 0.3. Most of that came from the start token, a special token that stands before every text. Through real words, it was only 0.07 to 0.23.

Such a small number does not make induction heads unimportant. It counts only virtual heads.

Also, "switched off" means that we replaced a head's output by its average. This test shows that the head is needed. It does not show that the head works alone.

The full part: [the random test](circuits-random-tokens-test.md), [proof from the weights](circuits-prove-it-from-the-weights.md) and [which paths matter](circuits-which-terms-matter.md).

## What the paper does not show {§Where Does This Leave Us?}

- **The larger part of a normal model is missing.** MLP layers hold two thirds of its weights. They bend each number with a curved function, so their paths do not split.
- **A frozen pattern is given, not explained.** To say why a head looks somewhere, you must study the QK circuit too.
- **The tables are exact but too large to read.** For a one-layer model of our size, the QK and OV tables of the eight heads hold 37.3 billion numbers.
- **One diagram had a bug.** The picture of which heads work together was corrected later. The main link stayed: induction heads read the note of a previous-token head. But two of them also use a second helper.
- **Large models are only a promise here.** The paper says that they have induction heads too. [A later paper](circuits-induction-in-large-models.md) gave evidence.

Later work went on from here. Many neurons mean several things at once, because a model [stores more features than it has neurons](circuits-superposition.md). [Sparse autoencoders](circuits-sparse-autoencoders.md) pull these features apart, and [circuit tracing](circuits-circuit-tracing.md) connects them with the same frozen patterns and virtual weights.

Left out on this page: the paper's notes on notation and the proofs of its matrix rules, and most of its related work.

> [!TAKEAWAYS] What to remember
> - Layers only **add** to a shared stream. So a prediction is a sum, and you can ask who gave what.
> - With no layers, a model is a **table of word pairs**. This direct path is part of every larger model.
> - A head is **two matrices**: QK says where to look, and OV says what to carry.
> - Freeze the attention patterns, and the model **multiplies out** into paths that you can read one by one.
> - One layer gives rules of three words. They mostly **copy**, and they have built-in bugs.
> - Two layers give **induction heads**: one head leaves a note, the next one uses it to find what came next.
> - A pattern shows where a head looks, not why. The first head of the pair looks dull, and it is half of the circuit.

## Check yourself

<details>
<summary>Why can you split the scores of a model into shares for each head?</summary>

Each head only adds to the stream, and the last step is a matrix. A matrix applied to a sum is the sum of the matrix applied to each piece.

</details>

<details>
<summary>What is the difference between the QK circuit and the OV circuit?</summary>

QK gives a score to each pair of present word and earlier word: where to look. OV says what an earlier word does to the next-word scores once it is read.

</details>

<details>
<summary>Why are the attention patterns frozen?</summary>

They come from a softmax, which does not multiply out. Once they are fixed numbers, the rest of the model is linear and splits into paths.

</details>

<details>
<summary>The text so far is "red nine hat red". What does an induction head raise, and how does it find it?</summary>

"nine". A first head wrote "before me was red" on "nine". The second head stands on "red", finds this note, and copies "nine".

</details>

<details>
<summary>Why can a one-layer model not do this?</summary>

The second head must read a note that another head wrote earlier. With one layer, there is no earlier head.

</details>

**Try it yourself.** Write the text x y z x on paper. Under each letter, write the letter before it. Now stand on the last x and look for an x in the lower row. Which letter stands above it? (y, and that is the prediction.)

## Where to go next

- What is the stream, and who wrote what? [Part 1](part-1-the-residual-stream.md).
- What is inside one head? [Part 2](part-2-one-attention-head.md).
- How do you multiply a model out? [Part 3](part-3-paths-through-the-model.md).
- What does one layer know, and where does it fail? [Part 4](part-4-one-layer-models.md).
- How do heads work together? [Part 5](part-5-two-layer-models.md).
- How do you find and prove an induction head? [Part 6](part-6-induction-heads.md).
- What about large models? [Part 7](part-7-after-the-paper.md).

Next: start slowly, with [the big idea](part-1-the-residual-stream.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)

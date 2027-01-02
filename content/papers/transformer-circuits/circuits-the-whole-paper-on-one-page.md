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

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="For six source tokens, the four output tokens whose logits head 0.3 raises most when it attends to them: tea to tea, Tea, teac, brew; green to green, -Green, greens, -green; Paris to -Paris, Paris, -France, rue; Obama to -Obama, Obama, McCain, Romney; coffee to Coffee, coffee, caffeine, Starbucks; London to -London, London, -inburgh, Thames."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="24.0" text-anchor="start">OV circuit of head 0.3: "if I read this token, I raise these logits"</text><text class="t-tick" x="24.0" y="44.0" text-anchor="start">top 4 entries of a column of W<tspan baseline-shift="sub" style="font-size:72%">U</tspan> W<tspan baseline-shift="sub" style="font-size:72%">OV</tspan> W<tspan baseline-shift="sub" style="font-size:72%">E</tspan>, computed from the weights only (no text is run)</text><rect class="box-2" x="24.0" y="64.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="83.5" text-anchor="middle">tea</text><line class="edge" x1="140.0" y1="79.0" x2="176.0" y2="79.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="83.5" text-anchor="middle">tea</text><rect class="box" x="324.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="83.5" text-anchor="middle">Tea</text><rect class="box" x="464.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="83.5" text-anchor="middle">teac</text><rect class="box" x="604.0" y="64.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="83.5" text-anchor="middle">brew</text><rect class="box-2" x="24.0" y="104.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="123.5" text-anchor="middle">green</text><line class="edge" x1="140.0" y1="119.0" x2="176.0" y2="119.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="123.5" text-anchor="middle">green</text><rect class="box" x="324.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="123.5" text-anchor="middle">-Green</text><rect class="box" x="464.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="123.5" text-anchor="middle">greens</text><rect class="box" x="604.0" y="104.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="123.5" text-anchor="middle">-green</text><rect class="box-2" x="24.0" y="144.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="163.5" text-anchor="middle">Paris</text><line class="edge" x1="140.0" y1="159.0" x2="176.0" y2="159.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="163.5" text-anchor="middle">-Paris</text><rect class="box" x="324.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="163.5" text-anchor="middle">Paris</text><rect class="box" x="464.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="163.5" text-anchor="middle">-France</text><rect class="box" x="604.0" y="144.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="163.5" text-anchor="middle">rue</text><rect class="box-2" x="24.0" y="184.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="203.5" text-anchor="middle">Obama</text><line class="edge" x1="140.0" y1="199.0" x2="176.0" y2="199.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="203.5" text-anchor="middle">-Obama</text><rect class="box" x="324.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="203.5" text-anchor="middle">Obama</text><rect class="box" x="464.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="203.5" text-anchor="middle">McCain</text><rect class="box" x="604.0" y="184.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="203.5" text-anchor="middle">Romney</text><rect class="box-2" x="24.0" y="224.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="243.5" text-anchor="middle">coffee</text><line class="edge" x1="140.0" y1="239.0" x2="176.0" y2="239.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="243.5" text-anchor="middle">Coffee</text><rect class="box" x="324.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="243.5" text-anchor="middle">coffee</text><rect class="box" x="464.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="243.5" text-anchor="middle">caffeine</text><rect class="box" x="604.0" y="224.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="243.5" text-anchor="middle">Starbucks</text><rect class="box-2" x="24.0" y="264.0" width="110.0" height="30.0" rx="6"/><text class="t-tick" x="79.0" y="283.5" text-anchor="middle">London</text><line class="edge" x1="140.0" y1="279.0" x2="176.0" y2="279.0" marker-end="url(#ah)"/><rect class="box-3" x="184.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="249.0" y="283.5" text-anchor="middle">-London</text><rect class="box" x="324.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="283.5" text-anchor="middle">London</text><rect class="box" x="464.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="529.0" y="283.5" text-anchor="middle">-inburgh</text><rect class="box" x="604.0" y="264.0" width="130.0" height="30.0" rx="6"/><text class="t-tick" x="669.0" y="283.5" text-anchor="middle">Thames</text></svg><figcaption>The OV circuit of one head of our one-layer model, read from the weights with no text at all. When the head reads "tea", it raises tea, Tea, teac and brew. It says again what it reads. (A "-" in front marks a piece with no space before it.)</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 640" role="img" aria-label="The two-layer model from top to bottom. The words enter a vertical stream. Layer 0 heads read the stream and add notes to it; one of them, head 0.3, writes: the token before me. Layer 1 heads read the stream with these notes; head 1.6 finds the note and copies the word it stands on. At the bottom the stream is turned into scores for the next word. The stream itself, straight down, is the direct path."><path class="sk-f1" d="M202 10L398 10Q410 10 410 22L410 56Q410 68 398 68L202 68Q190 68 190 56L190 22Q190 10 202 10Z"/><path class="sk-l1" d="M199.8 8.6 C243.1 11.7, 280.5 11.4, 396.3 8.6 M201.4 9.8 C269.5 12.2, 339.7 12.2, 397.9 9.2 M398 10 C405.1 8.6, 409.7 13.7, 410.5 23.7 M398.7 10.6 C408.4 9.5, 410.5 13.7, 410.7 24.2 M410 23.9 C410.6 34.4, 411.2 43.2, 409.6 58 M409.3 22.1 C409 31.6, 410.3 39.5, 410.4 56.9 M410 56 C408.6 63.7, 405.1 67.9, 396.7 70.2 M411.3 56.6 C408.9 62.7, 403.5 69, 395.7 65.7 M398.2 67.5 C327.5 70.3, 253.3 68.6, 204.2 69.3 M397 69 C351 67.2, 302.7 67.6, 203 67.8 M202 68 C195.6 69.8, 192 63.5, 188.3 54.6 M203.5 66.3 C194.5 70.1, 189 65.1, 192.3 57.2 M189.6 57.7 C192.1 43, 191.7 35.4, 190.4 23.3 M189.5 54.9 C189.4 42.7, 189.9 31.1, 190.3 22.6 M190 22 C190.7 15.7, 194.5 8.4, 203.3 8 M190.8 23.6 C191.5 13.3, 194.8 10.8, 203.6 11.7 M202 10 C202 10, 202 10, 202 10 M202 10 C202 10, 202 10, 202 10"/><text class="sk-t sk-b" x="300" y="45.8" font-size="20" text-anchor="middle">words → vectors</text><path class="sk-f0" d="M290 72L310 72Q318 72 318 80L318 544Q318 552 310 552L290 552Q282 552 282 544L282 80Q282 72 290 72Z"/><path class="sk-l0" d="M290.9 73.9 C293.4 71.1, 299.7 72, 309.6 73.3 M289.8 71 C298 71.3, 304.5 72.9, 310.4 70.9 M310 72 C317.1 70.1, 318 73.3, 318.9 78.5 M309.8 72.4 C314.1 73.2, 316.8 75.4, 319.1 81.4 M318.1 79.1 C318.9 190.8, 319.5 301.3, 317.1 544.9 M318.1 80.1 C318.4 182.8, 318.1 284.7, 317.5 544 M318 544 C318.7 547.4, 313.9 554.1, 308.8 551.7 M319.1 542.5 C319.3 549.6, 315 552.1, 309.9 554 M308.6 552.4 C302.4 551.8, 293.6 553.6, 292.2 553.7 M310.6 553 C305.1 552.7, 298 552.2, 290 551.9 M290 552 C286.8 551.9, 284 547.2, 283.5 542.1 M288.3 550.4 C285.6 553.3, 281.9 550.2, 280.6 542.8 M281.3 543.3 C280.7 408, 281.1 270.9, 282.4 80.8 M282.1 543.8 C281.2 413.9, 280.8 284.2, 281.9 79.7 M282 80 C283.1 72.5, 286.2 71.1, 288.6 71.9 M283.2 80.9 C283.4 72.8, 283.8 70.4, 290 71.5 M290 72 C290 72, 290 72, 290 72 M290 72 C290 72, 290 72, 290 72"/><text class="sk-t" x="300" y="318" font-size="20" text-anchor="middle"></text><path class="sk-f2" d="M30 130L206 130Q218 130 218 142L218 236Q218 248 206 248L30 248Q18 248 18 236L18 142Q18 130 30 130Z"/><path class="sk-l2" d="M29.7 130.7 C66.4 128.7, 99.3 130.9, 206.9 129.5 M30.2 130.4 C99 129.5, 168.9 130.5, 206.9 130.9 M206 130 C214.1 132, 218.3 136.1, 219.3 141.7 M205 130.1 C214.2 127.9, 220.1 135.7, 219.6 142.7 M218.6 140.7 C219.5 175.8, 217.2 212.1, 218.8 238 M217 142.5 C217.6 177.4, 217 213.2, 217.9 234.9 M218 236 C216.3 244.8, 212.2 247.8, 204.9 249.6 M219 236.8 C216.6 245.9, 215.9 247.2, 208.1 249.3 M207.5 249.3 C168.1 248.9, 131.2 249.8, 32.2 245.8 M206 249 C152.1 247.1, 97.1 247.9, 29.1 248.1 M30 248 C20.3 246, 20 244.6, 18.4 238 M29.4 246.4 C23.4 248.5, 18.8 244.7, 18.1 237.5 M19.9 235.7 C15.2 211, 17.2 189.2, 19.2 139.9 M18.9 236.2 C18.5 199.3, 18.9 162.7, 17.5 142.1 M18 142 C19.5 132.4, 20.2 129.8, 30.4 131.8 M19.7 142.2 C19.2 136, 24.5 131.1, 28.4 132.2 M30 130 C30 130, 30 130, 30 130 M30 130 C30 130, 30 130, 30 130"/><text class="sk-t sk-b" x="118" y="170.2" font-size="20" text-anchor="middle">head 0.3</text><text class="sk-t" x="118" y="195.8" font-size="20" text-anchor="middle">writes: “the</text><text class="sk-t" x="118" y="221.4" font-size="20" text-anchor="middle">token before me”</text><path class="sk-l2 sk-thick" d="M278.4 147.6 C267.1 149, 257.2 148, 219.9 150.1 M280.6 147.6 C266.9 146.5, 255.1 146.9, 221.1 148.6"/><path class="sk-l2" d="M222.6 147.5 C224.4 147, 227.1 145.7, 232.9 141.4 M222.3 148.4 C225 146.7, 227.6 145.1, 233 141.4"/><path class="sk-l2" d="M222.1 148.6 C223.5 149.4, 226.1 151.2, 233.3 154.2 M221.7 148.1 C225 150, 227.7 151.4, 233.2 154.7"/><path class="sk-l2 sk-thick" d="M221.1 226.6 C233.4 224.5, 246 227.2, 281.9 227.2 M221.5 225.4 C237.8 226.9, 253.2 225.4, 280.5 225.8"/><path class="sk-l2" d="M279.2 225.8 C278.3 226.7, 274.8 229.4, 268.4 232.5 M280 226.3 C276.3 228.1, 273.4 230.1, 269.2 232.5"/><path class="sk-l2" d="M280.3 225.4 C277.5 225.1, 275.4 222.5, 268.9 220 M280.1 226 C276.6 224, 272.6 221.6, 268.6 219"/><path class="sk-f3" d="M394 330L570 330Q582 330 582 342L582 448Q582 460 570 460L394 460Q382 460 382 448L382 342Q382 330 394 330Z"/><path class="sk-l3" d="M393.7 331.6 C430.2 330.1, 465.6 327.6, 571.4 330.3 M394.7 329.2 C454.2 330.2, 514.7 331.2, 569.7 328.9 M570 330 C579.4 328.4, 579.8 333.5, 581.6 341.1 M571.9 328.5 C578.1 329.9, 582.1 332.9, 581.7 342.3 M580.3 340.3 C581.1 370.2, 583.7 399.5, 580.2 449.8 M581.4 341.5 C580 367.3, 580.8 392.4, 581.1 448.9 M582 448 C581.1 454.3, 577.4 461.9, 569.8 461.5 M582.1 447.3 C582 454.1, 579.9 457.7, 572.3 461.5 M569.4 458.6 C501.8 462.9, 437.7 462.1, 396.1 461.3 M570.1 460.9 C508 461.8, 444.8 460.8, 392.9 461 M394 460 C388.1 462, 383.8 453.9, 382.9 446.4 M392.7 458.9 C385.3 460.1, 384.3 455.3, 381.8 448.2 M381.3 447.2 C380.3 406.4, 381.9 366.8, 381.4 343.4 M381.3 448.2 C381.6 410.1, 382.4 370.9, 382.9 341.6 M382 342 C382 331.9, 386.9 330.4, 393.5 331.9 M382.3 341.6 C382.2 332.8, 386.8 329.4, 396.5 331.4 M394 330 C394 330, 394 330, 394 330 M394 330 C394 330, 394 330, 394 330"/><text class="sk-t sk-b" x="482" y="376.2" font-size="20" text-anchor="middle">head 1.6</text><text class="sk-t" x="482" y="401.8" font-size="20" text-anchor="middle">finds the note,</text><text class="sk-t" x="482" y="427.4" font-size="20" text-anchor="middle">copies the word</text><path class="sk-l3 sk-thick" d="M318.4 352.4 C330 352.2, 341.5 350.9, 376.4 350.5 M321.1 352.5 C340.5 352.3, 361.5 352.7, 378.1 352.9"/><path class="sk-l3" d="M378.6 351.7 C375.9 353, 373.5 354.3, 366.7 359.1 M377.7 351.9 C374.1 354.5, 369.7 357, 367.1 358.9"/><path class="sk-l3" d="M378.1 351.3 C376.5 349.9, 374.1 349, 367.2 345.1 M377.9 351.6 C375.9 350.4, 373.3 349.5, 367.2 345.4"/><path class="sk-l3 sk-thick" d="M377.1 439.4 C366 438.7, 353.5 436.6, 317.9 440 M378 438.3 C364.6 436.9, 352.5 437.6, 319.3 438.1"/><path class="sk-l3" d="M319.2 438.1 C322.7 436.8, 324.5 435.2, 330.9 431.4 M320.1 437.8 C322.5 436.1, 325.5 434.4, 331.1 431.2"/><path class="sk-l3" d="M320.3 437.7 C321.9 439.2, 325.1 440.7, 331.4 444.2 M320.3 438.3 C323.3 440.1, 326.4 441.7, 331.2 444.5"/><path class="sk-l2 sk-dash" d="M324.6 231.9 C337.3 234.8, 378 241.7, 399.2 250.3 C420.3 258.9, 439.6 272.2, 451.4 283.6 C463.2 295, 466.9 313.1, 470.1 318.8 M323.8 231 C336.8 234, 379.2 239.9, 400.8 248.8 C422.4 257.7, 441.8 273, 453.4 284.4 C464.9 295.8, 467.6 311.6, 470.3 317.3"/><path class="sk-l2" d="M470.4 324.4 C468.6 322.9, 467.7 320.4, 461.6 314.4 M470.8 323.7 C468.1 321.2, 465.1 318.4, 461.7 314.2"/><path class="sk-l2" d="M471.6 324 C471.9 322, 473.5 319.4, 475.2 312.4 M470.9 324.2 C472.7 320, 473.8 315.8, 474.9 312"/><text class="sk-t sk-c2" x="476" y="236" font-size="20" text-anchor="middle">the note is</text><text class="sk-t sk-c2" x="476" y="262" font-size="20" text-anchor="middle">its key</text><text class="sk-t sk-b" x="118" y="110" font-size="20" text-anchor="middle">first layer</text><text class="sk-t sk-b" x="482" y="490" font-size="20" text-anchor="middle">second layer</text><text class="sk-t sk-b" x="140" y="352" font-size="20" text-anchor="middle">the stream:</text><text class="sk-t" x="140" y="380" font-size="20" text-anchor="middle">layers only add</text><path class="sk-l0" d="M218.3 363 C231.5 364.1, 240.6 364.9, 277.5 364.2 M218.1 363.9 C239.1 364, 258.4 363.1, 275.9 364.6"/><path class="sk-l0" d="M275.7 363.2 C273.5 365.1, 271.9 367.1, 264.3 370.2 M276.2 363.7 C271.7 366.5, 267.7 369.2, 265 370.8"/><path class="sk-l0" d="M275.2 364.4 C274.2 362.2, 270.9 362, 264.8 357.7 M276.3 364.2 C271.3 361.2, 266.9 358.5, 265.2 357.3"/><text class="sk-t" x="140" y="470" font-size="20" text-anchor="middle">straight down =</text><text class="sk-t" x="140" y="496" font-size="20" text-anchor="middle">the direct path</text><path class="sk-f4" d="M182 560L418 560Q430 560 430 572L430 610Q430 622 418 622L182 622Q170 622 170 610L170 572Q170 560 182 560Z"/><path class="sk-l4" d="M182.8 560 C228.1 561.9, 276.2 562, 418.9 559.4 M181.3 559.7 C234.4 558.3, 285.9 557.8, 417.2 559.8 M418 560 C427.4 560.6, 431.4 563.9, 430.2 573.3 M417.6 559.9 C424.5 562.1, 427.8 566.2, 430.5 572.4 M427.9 573.5 C432.2 585.4, 430.9 598.6, 429.1 611.5 M429.1 571.5 C429.7 581.3, 430.6 589.2, 429 609.3 M430 610 C428.8 617.2, 424 621.5, 419.4 621.6 M428.3 608.3 C430.5 616.9, 425.8 622.7, 418.4 619.6 M419.1 622.9 C351.9 623.3, 284.9 624.2, 183.8 621.1 M418.7 622.6 C370.7 621.3, 321.1 621.9, 181.7 622.4 M182 622 C174.3 620.8, 171.4 616.6, 168.7 610.5 M182.6 621.8 C173.9 621.9, 169.4 619.7, 168 609.8 M169.4 611.4 C170.2 596.8, 169.7 586.5, 170 571.1 M169.8 609.6 C170.5 595.8, 171.3 580.2, 169.7 571.9 M170 572 C171 564.7, 175 560.8, 182.3 560.4 M171.4 571.1 C168.4 562.6, 173 558.4, 184.1 562.1 M182 560 C182 560, 182 560, 182 560 M182 560 C182 560, 182 560, 182 560"/><text class="sk-t sk-b" x="300" y="597.8" font-size="20" text-anchor="middle">vector → next word</text></svg><figcaption>The whole two-layer model in one drawing. The stream runs from top to bottom, and the layers only add to it. Head 0.3 leaves a note, and head 1.6 uses the note as a key. Together they are the main part of the induction circuit of our model.</figcaption></figure>

This is another model, so its head 0.3 is not the copying head 0.3 from before.

Follow "Br" through the picture. Its own list goes straight down: this is the direct path, which knows only word pairs. On the way, the first layer reads earlier words and adds notes. The second layer reads the words **and** the notes. At the end, $$W_{\mathrm{U}}$$ turns the sum into scores. Since everything was added, you can take the sum apart again and ask each path what it did.

How many paths are there? Our model has two layers of eight heads. That gives $$1+16+64=81$$: the direct path, one for each head, and one for each pair of heads. The pairs are called **virtual heads**.

An induction head is not one of these pairs. In a virtual head, the second head passes on what the first one wrote. In an induction head, the note changes **where** the second head looks. That work hides inside the frozen pattern, so it counts as a path through one head.

## The results that matter

The hardest test is text with no meaning: 50 random tokens, and then the same 50 again. Word statistics cannot help. The **loss** measures the surprise at each token, in units called nats. An even guess costs 10.78, and lower is better. A loss above 10.78 is worse than guessing: the model expects normal text, so it is sure of the wrong tokens.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Loss on the second copy of random tokens, in nats, lower is better. one layer: 14.83. two layers: 3.41. without head 0.3: 11.85. without head 1.6: 13.04. An even guess costs 10.78."><text class="sk-t sk-b" x="300" y="30" font-size="20" text-anchor="middle">loss on the second copy (lower is better)</text><text class="sk-t" x="176" y="83" font-size="20" text-anchor="end">one layer</text><path class="sk-f2" d="M191 56L522.0878267288208 56Q527.0878267288208 56 527.0878267288208 61L527.0878267288208 89Q527.0878267288208 94 522.0878267288208 94L191 94Q186 94 186 89L186 61Q186 56 191 56Z"/><path class="sk-l2" d="M189.5 55.1 C258.5 57.8, 323.5 57.6, 520.9 55.1 M190.6 55.9 C306 58.7, 422.9 58.7, 522 55.5 M522.1 56 C524.5 54.6, 526.8 57.3, 527.6 62.7 M522.8 56.6 C527.8 55.5, 527.6 57.3, 527.7 63.2 M527 62.9 C527.7 71.5, 528.3 78.5, 526.7 91 M526.3 61.1 C526.2 69, 527.5 75.3, 527.5 89.9 M527.1 89 C525.7 92, 524.5 93.9, 520.8 96.2 M528.3 89.6 C526 91, 522.9 95, 519.8 91.7 M522.2 93.7 C401.9 96.3, 279.3 95.2, 192.5 94.9 M521.4 94.7 C442.2 93.1, 361.4 93.4, 191.7 93.9 M191 94 C189.3 95.8, 188 91.8, 184.3 87.6 M192.5 92.3 C188.2 96.1, 185 93.4, 188.3 90.2 M185.6 90.7 C188.1 78, 187.7 72.3, 186.4 62.3 M185.5 87.9 C185.4 77.9, 185.9 68.5, 186.3 61.6 M186 61 C186.7 59.4, 188.2 54.4, 192.3 54 M186.8 62.6 C187.5 57, 188.5 56.8, 192.6 57.7 M191 56 C191 56, 191 56, 191 56 M191 56 C191 56, 191 56, 191 56"/><text class="sk-t sk-b" x="537.0878267288208" y="83" font-size="20" text-anchor="start">14.83</text><text class="sk-t" x="176" y="137" font-size="20" text-anchor="end">two layers</text><path class="sk-f3" d="M191 110L259.39095306396484 110Q264.39095306396484 110 264.39095306396484 115L264.39095306396484 143Q264.39095306396484 148 259.39095306396484 148L191 148Q186 148 186 143L186 115Q186 110 191 110Z"/><path class="sk-l3" d="M191.9 111.9 C204.1 108.7, 220 109.6, 259 111.3 M190.8 109 C216.9 109.1, 241.4 110.6, 259.8 108.9 M259.4 110 C264.5 108.1, 264.4 110.3, 265.3 113.5 M259.2 110.4 C261.5 111.2, 263.2 112.4, 265.5 116.4 M264.7 113.1 C262.9 122.2, 264.2 128.9, 262.4 145 M264.6 115.3 C264.5 121.6, 263.8 126.4, 263.4 142.9 M264.4 143 C265 144.4, 261.3 150.1, 258.2 147.7 M265.5 141.5 C265.7 146.6, 262.4 148.1, 259.3 150 M258 148.4 C233 147.6, 205.4 149.4, 193.2 149.7 M260 149 C241.1 148.6, 220.6 148.1, 191 147.9 M191 148 C189.8 147.9, 188 144.2, 187.5 141.1 M189.3 146.4 C188.6 149.3, 185.9 147.2, 184.6 141.8 M184.6 141.5 C186 135.6, 186.8 125.9, 186.8 116.8 M186.2 142.5 C186 134.8, 185.3 127.5, 185.9 114.2 M186 115 C187.1 109.5, 189.2 109.1, 189.6 109.9 M187.2 115.9 C187.4 109.8, 186.8 108.4, 191 109.5 M191 110 C191 110, 191 110, 191 110 M191 110 C191 110, 191 110, 191 110"/><text class="sk-t sk-b" x="274.39095306396484" y="137" font-size="20" text-anchor="start">3.41</text><text class="sk-t" x="176" y="191" font-size="20" text-anchor="end">without head 0.3</text><path class="sk-fbad" d="M191 164L453.504 164Q458.504 164 458.504 169L458.504 197Q458.504 202 453.504 202L191 202Q186 202 186 197L186 169Q186 164 191 164Z"/><path class="sk-lbad" d="M190.8 164.6 C244.5 163.1, 295.1 164.9, 454.3 163.6 M191.1 164.3 C293.9 163.7, 397.6 164.5, 454.2 164.7 M453.5 164 C457 166, 458.8 167.7, 459.8 168.7 M452.5 164.1 C457.1 161.9, 460.6 167.4, 460.1 169.7 M459.1 167.7 C459.3 178.6, 457 190.5, 459.3 199 M457.5 169.5 C458.9 179.8, 458.4 190.8, 458.4 195.9 M458.5 197 C456.8 201.2, 455 201.8, 452.4 203.6 M459.5 197.8 C457.1 202.2, 458.7 201.2, 455.6 203.3 M454.7 203 C397.3 203.4, 342 204.2, 192.7 200.3 M453.5 202.8 C372.4 201.2, 290.6 201.8, 190.2 202 M191 202 C185.9 200, 188 201, 186.4 199 M190.4 200.4 C189 202.5, 186.8 201, 186.1 198.5 M187.9 196.7 C184 188.9, 186 183.9, 187.2 166.9 M186.9 197.2 C186.5 186, 186.8 175.2, 185.5 169.1 M186 169 C187.5 164.1, 185.9 163.8, 191.4 165.8 M187.7 169.2 C187.2 167.7, 190.1 165.1, 189.4 166.2 M191 164 C191 164, 191 164, 191 164 M191 164 C191 164, 191 164, 191 164"/><text class="sk-t sk-b" x="468.504" y="191" font-size="20" text-anchor="start">11.85</text><text class="sk-t" x="176" y="245" font-size="20" text-anchor="end">without head 1.6</text><path class="sk-fbad" d="M191 218L480.851 218Q485.851 218 485.851 223L485.851 251Q485.851 256 480.851 256L191 256Q186 256 186 251L186 223Q186 218 191 218Z"/><path class="sk-lbad" d="M189.8 217.7 C248 222.1, 307.3 221.4, 479.3 219.6 M191.4 217.7 C252.4 219.2, 314.7 219.5, 480.2 218.4 M480.9 218 C482.6 219.5, 486.4 220.8, 487.5 223.8 M479 217.9 C485.8 217.6, 486.2 217.4, 487.9 222.9 M486.7 222.2 C483.9 229.3, 486.6 240.9, 485 253 M485.9 223.6 C485.1 232.3, 486.9 241.9, 486.5 251.2 M485.9 251 C486.1 253.5, 486.3 258, 479.9 255 M486.7 249.7 C486.8 252.8, 483.2 254.2, 480 256.7 M480.8 257.6 C411.5 254.3, 344.6 254.4, 192.6 254.7 M480.4 256.7 C381.4 256.1, 280.4 256, 191.2 256.1 M191 256 C186.5 256.4, 187.9 253.3, 185.2 252.5 M191.6 254.5 C189.5 255.7, 187.8 254.8, 187.5 250.2 M186.9 251.8 C187.1 246.5, 185.9 237.5, 187.6 221.4 M185.4 251.8 C187.1 242.9, 186.2 234.1, 185 224 M186 223 C188 218.6, 186.9 218.5, 193.2 217.3 M188.1 222.5 C187.1 220.5, 188.5 216.7, 192.9 217.9 M191 218 C191 218, 191 218, 191 218 M191 218 C191 218, 191 218, 191 218"/><text class="sk-t sk-b" x="495.851" y="245" font-size="20" text-anchor="start">13.04</text><path class="sk-l0 sk-dash sk-thick" d="M435.4 44.7 C436.7 93.2, 438 139.7, 433.4 278.3 M434.8 46.8 C433.5 101.4, 433.6 155.6, 433.7 278.3"/><text class="sk-t" x="434.0411949516947" y="304" font-size="20" text-anchor="middle">an even guess: 10.78</text></svg><figcaption>Our runs on the second copy of random tokens. Only the two-layer model is good at it. Switch off either head of the induction circuit, and the skill is gone.</figcaption></figure>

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

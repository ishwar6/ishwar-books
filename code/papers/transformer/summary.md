---
title: "The Whole Paper on One Page: Attention Without a Loop"
label: Summary
order: -1
description: "Attention Is All You Need from start to end in one sitting: why reading word by word was slow, the one equation that replaced it, the whole model in one drawing, the results in one table, and the limits."
covers: "The whole paper, §1 to §7"
date: 2027-01-02
tags: [transformer, attention, machine-translation, deep-learning, summary]
---

"The dog sat on the mat because **it** was tired." Who was tired? You knew at once, and you did not read the sentence again to find out.

A German translator must know it too. "Hund" (dog) is masculine, so "it" becomes "er". "Matte" (mat) is feminine, so "it" would become "sie". How does a machine connect "it" with a word that stands six places earlier?

Attention is a way for a word to look straight at other words. Older translators used it as a bridge between two languages. This paper, from 2017, uses it inside each sentence too, which is called **self-attention**. Most large language models still do.

## The paper in five sentences

1. Before 2017, most of the best translation models read a sentence one word after the other. Each step had to wait for the step before.
2. The paper removes this loop and builds a model, the **Transformer**, in which a word can look directly at distant words.
3. The tool for looking is **attention**: compare, turn the results into shares, and mix.
4. Its bigger version scored 28.4 BLEU from English to German, over 2 points more than any earlier system. (BLEU measures how much a translation overlaps with human ones.) The training took 3.5 days on 8 graphics cards.
5. The same design also learned to write grammar trees, an early sign that it was good for more than translation.

## The problem: a chain of waiting {§1, §2}

The model does not see words. It sees **tokens**, which are words, pieces of words or punctuation marks. Each token becomes a **vector**, a list of numbers. Our sentence has 12 tokens, with the full stop and an end mark.

The older model was the **recurrent network**. It reads from left to right and keeps one vector as its memory, the state $$h$$:

$$
h_t = f(h_{t-1},\ x_t)
$$

Here $$x_t$$ is token number $$t$$, and $$h_{t-1}$$ is the memory after the token before. This small equation has two costs.

**The first cost is waiting.** State 12 needs state 11, which needs state 10. So 12 tokens take 12 steps in a row. A graphics card can do thousands of calculations at once, but it cannot do step 12 before step 11.

**The second cost is forgetting.** Take a memory of one number, and start to count at "dog". This word puts in 1, and the later words put in nothing. Each later step halves the number. After every step, $$\tanh$$ squeezes the result into the range from −1 to 1.

The first state is $$\tanh(1) = 0.7616$$, and the second is $$\tanh(0.5 \times 0.7616) = 0.3634$$. The sixth state, five steps after the first, holds only $$0.0224$$. From "dog" to "it" there are six steps, and that leaves $$0.0112$$.

Real networks used better memories, such as the LSTM, and they also used attention as a bridge between the two languages. But the chain stayed. Other models used filters that look at a few neighbours (convolutions). They need many layers before two distant words meet.

{{FIG:sk1_idea|In short: attention was a bridge between two loops. The Transformer builds both halves from attention.}}

The full story: [networks that read in a row](background-the-road-to-the-transformer.md), [the first attention](tr-the-first-attention.md), and [chain or table](tr-one-word-at-a-time.md).

## Idea 1: let every word look at every word {§3.2.1}

**The problem.** "It" needs something from "dog". How can a word find the right partner, without a walk through all the words between them?

**The idea.** Think of a library. You come with a question, each book has a label, and inside each book is its content. In our sentence, "it" comes with a question, and "dog" and "mat" have labels and contents. Each token gets these three things as vectors:

- a **query**: what am I looking for?
- a **key**: what am I about?
- a **value**: what do I give, if you choose me?

The model makes all three from the token's own vector, with three tables of numbers that it learns. Then the query of one token is compared with the keys of all tokens. This is Equation 1 of the paper:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V
$$

$$Q$$, $$K$$ and $$V$$ are tables with one query, key or value in each row. The sign $$\top$$ turns the rows of $$K$$ into columns, so that $$QK^\top$$ holds every comparison. One comparison is a **dot product**: multiply two vectors number by number and add up. $$d_k$$ is the number of entries in a key. The **softmax** turns a row of scores into positive shares that add up to 1.

Try it with one query, $$(1, 0)$$, and three keys, $$(2, 0)$$, $$(0, 2)$$ and $$(1, 1)$$. Their values are $$(10, 0)$$, $$(0, 10)$$ and $$(5, 5)$$.

1. **Score.** The dot products are 2, 0 and 1.
2. **Shrink.** Divide by $$\sqrt{2} = 1.414$$. That gives 1.414, 0 and 0.707 (we calculate on with unrounded numbers).
3. **Share.** The softmax raises $$e = 2.718$$ to each score: 4.113, 1 and 2.028. The sum is 7.141. Divide each by the sum to get 0.576, 0.140 and 0.284.
4. **Mix.** $$0.576 \times (10, 0) + 0.140 \times (0, 10) + 0.284 \times (5, 5) = (7.18, 2.82)$$.

The best key gave the most, and the others gave a little. Turn the query in the scene, and watch the answer move.

{{SCENE:pp_tf_query|The same three tokens as a map. The pink arrow is the query, and the towers are the shares of the three keys. The green ball is the answer: the mix of the values, pulled to the high towers. Choose each of the three queries.}}

**Why divide by the root?** A dot product of two random vectors is a sum of $$d_k$$ small products. Suppose the numbers are independent, with mean 0 and variance 1. Then each product has variance 1, and the variances add up to $$d_k$$. So the typical size of the sum is $$\sqrt{d_k}$$. With 64 numbers, that is 8.

Large scores usually lie far apart, and that pushes the softmax to "all for one, nothing for the rest". There its slope is almost 0, so the queries and keys hardly learn. The division brings the typical size back to 1.

**What it changed.** No score waits for another score. All of them come from one product of two tables, and a graphics card can compute many of them together. And "it" reaches "dog" in one step.

More: [Equation 1 with every matrix](part-3-attention.md) and [the square root](tr-why-divide-by-the-square-root.md).

## Idea 2: eight small looks in place of one {§3.2.2}

**The problem.** One look gives one mix. But "it" may need two things: who is meant, and which verb follows. One average blurs the two answers.

**The idea.** Look several times, side by side. Each look is a **head**, with its own learned tables for queries, keys and values. The base model has 8 heads.

Does that cost 8 times as much? No, because each head is smaller. The model's vectors have 512 numbers, and each head works with $$512 / 8 = 64$$. The eight answers are put next to each other, 512 numbers again. One last table mixes them.

$$
\text{MultiHead}(Q, K, V) = \text{Concat}(\text{head}_1, \dots, \text{head}_8)\,W^O
$$

Concat means "put side by side", and $$W^O$$ is the last table. Head $$i$$ is $$\text{Attention}(QW_i^Q,\ KW_i^K,\ VW_i^V)$$: Equation 1 after three learned tables. Each table reads all 512 numbers of a token and makes 64 new ones.

**What it changed.** In training, different heads took different jobs. The paper's appendix shows a head that links "making" with "more difficult", several words away. No rule in the model gives a head its job.

More: [eight heads, line by line](tr-multi-head-attention.md) and [what the heads look at](tr-inside-the-heads.md).

## Idea 3: tell each word its place {§3.5}

**The problem.** Attention compares everything with everything. So it does not see the order. Take "dog bites man" and "man bites dog". Without places, each word gets the same output vector in both, so nobody can tell who bites.

**The idea.** Give each place its own pattern of numbers, and add it to the word's vector. The paper builds the pattern from waves:

$$
PE_{(pos,\,2i)} = \sin\!\left(\frac{pos}{10000^{2i/512}}\right), \qquad PE_{(pos,\,2i+1)} = \cos\!\left(\frac{pos}{10000^{2i/512}}\right)
$$

$$pos$$ is the place in the sentence, and $$i$$ counts the 256 pairs of numbers in the vector, from 0 to 255. For place 1 and the first pair, the two numbers are $$\sin 1 = 0.8415$$ and $$\cos 1 = 0.5403$$.

Think of a clock with 256 hands. The first hand turns once in 6.3 places, and the last one in about 60,600. All hands together tell you the place. Each hand has its own speed. 

Take a move of 5 places. The first hand turns by 5 radians (a full turn is 6.28). Hand 65 has $$i = 64$$, so its number is $$10000^{128/512} = 10$$, and it turns by $$5/10 = 0.5$$. This is true wherever you start. So the authors hoped that the model could easily learn distances.

**What it changed.** The model got the order back without a loop. Patterns that are learned in training worked almost equally well. The authors kept the waves because they might also work for longer sentences than those in the training.

More: [word order from sines](tr-word-order-from-sines.md).

## Idea 4: stack simple blocks {§3.1, §3.3}

**The problem.** One round of looking is not enough. For example, one round may connect "it" with "dog", and a later round can use that. But deep stacks are hard to train, because signals fade on the way.

**The idea.** The model has two halves. The **encoder** reads the English sentence. The **decoder** writes the German one. Each half stacks the same simple layer six times, each time with its own weights. An encoder layer has two blocks:

- **Attention** moves information between the words.
- A **feed-forward network** then works on each word alone. It widens the 512 numbers to 2,048, sets the negative ones to 0, and comes back to 512.

A decoder layer has one block more, between the two: attention to the English side. Around each block stands the same small rule:

$$
\text{output} = \text{LayerNorm}(x + \text{Sublayer}(x))
$$

$$x$$ is the vector that goes in, and $$\text{Sublayer}(x)$$ is what the block computes. The block writes only a *change*, and the old vector is added to it. If $$x = (2, 0)$$ and the change is $$(0.5, -1)$$, the sum is $$(2.5, -1)$$. So the old vector and the learning signal both have a short path around the block. 

The layer norm then brings the numbers of each token to a normal size: subtract their mean, and divide by their standard deviation. Here the mean is 0.75 and the standard deviation is 1.75, which gives $$(1, -1)$$. A learned scale and shift follow.

{{FIG:sk2_residual|In short: the block writes only a change. The old vector takes the direct path around it, the two are added, and the layer norm resets the scale.}}

More: [the whole architecture](part-2-the-architecture.md), [add and norm](tr-residual-connections-and-layer-norm.md), and [the feed-forward network](tr-feed-forward-and-embeddings.md).

## The whole system in one drawing {§3, §3.2.3, §3.4}

The encoder gives one vector for each English token. The decoder uses them and writes one German token at a time. Follow our sentence through the drawing, from the bottom to the top.

{{FIG:trs_system|The whole model. On the left, the encoder reads all 12 English tokens together. On the right, the decoder has written "Der Hund" and computes the chances for the next token. The orange arrow between them is the second use of attention.}}

Attention has three jobs here. They differ in who asks, who answers, and what may be seen:

1. **In the encoder,** English looks at English. Here "it" can find "dog".
2. **Between the halves,** German looks at English. The queries come from the decoder, the keys and values from the encoder.
3. **In the decoder,** German looks at the German so far.

The third job needs a rule. In training, the whole German sentence is known, and the model learns all places at once. The decoder reads a start mark, "Der", "Hund", "saß", and must predict "Der", "Hund", "saß", "auf". So at place 3 it reads "Hund" and must predict "saß", but "saß" stands at place 4 of its own input. It could simply copy it.

A **mask** stops this. It sets the score of every later word to $$-\infty$$, and the softmax turns that into a share of exactly 0.

At the top, the last vector is compared with the vector of every token in the vocabulary. A softmax turns these scores into chances for the next token.

More: [three uses of attention](tr-three-uses-of-attention.md) and [train at once, write in a row](tr-teacher-forcing-and-writing.md).

## Why not another layer? {§4}

The paper asks three questions about a layer. $$n$$ is the number of tokens, and $$d$$ is the length of a vector.

| | attention | recurrent network |
|---|---|---|
| How much work? | $$n^2 \cdot d$$ | $$n \cdot d^2$$ |
| How many steps in a row? | a fixed number | grows with $$n$$ |
| How far is it between two words, at most? | 1 | about $$n$$ |

Put in our sentence, $$n = 12$$ and $$d = 512$$. By these formulas, attention needs $$12^2 \times 512 = 73{,}728$$ multiplications. The recurrent layer needs $$12 \times 512^2 = 3{,}145{,}728$$, or 43 times as many. The ratio is $$d/n$$.

The table shows only how the work grows. The mixing of the values costs as much again, and the four learned tables cost more. So for a short sentence, [a whole attention layer does about twice the work](part-4-why-self-attention.md#counting-the-work-in-code) of a simple recurrent one. It is 12,730,368 multiplications against 6,291,456. Its real strength is that the work does not have to wait.

The same formula shows the weak side. When the text is longer than 512 tokens, $$n^2$$ becomes the larger cost. The paper names a way out: look only at a window of neighbours. Then distant words need several steps again.

More: [the work](part-4-why-self-attention.md), [the waiting and the path](tr-waiting-steps-and-paths.md), and [long texts](tr-long-texts-and-convolutions.md).

## How it learned, and how it writes {§5, §6.1}

The data were about 4.5 million pairs of English and German sentences. A **batch**, the group of sentences for one step, held about 25,000 tokens on each side. Sentences of similar length went together, so little space was wasted. The base model took 100,000 steps in 12 hours, about 0.43 seconds each.

**What a step does.** The model holds millions of adjustable numbers, its **weights**. It gives a chance to every possible next token, and the **loss** is high when the right token gets a low chance. The **gradient** says how the loss changes when a weight changes a little. The model then moves its weights a little, to make the loss smaller.

**The size of a step.** The method for the moves is Adam. It keeps running averages of the gradients, and gives each weight its own step size. On top of that, the paper changes the learning rate all the time:

$$
lrate = d^{-0.5} \cdot \min\!\left(step^{-0.5},\ step \cdot 4000^{-1.5}\right)
$$

Before step 4,000, the second term is smaller, and the rate climbs in a straight line. This is the **warm-up**. Then the first term takes over, and the rate falls. At step 4,000 and $$d = 512$$, the peak is $$0.0442 \times 0.0158 = 0.0007$$. The paper does not say why it climbs first. A common reason is that Adam's averages know little at the start, so large steps are risky.

**Two guards.** **Dropout** sets each number in a block's output to 0 with a chance of 10%, so the model cannot lean on single numbers. (The big German model used 30%.) **Label smoothing** takes 10% of the target away from the right word and spreads it over the vocabulary. The model is never told to be completely sure. The paper says that this makes the model less certain but gives better translations.

**Writing a sentence.** The best first word does not always lead to the best sentence. So at each step, the model extends the beginnings that it kept, and again keeps the best 4. This is **beam search**. Long sentences get a small bonus, because each extra word makes a sentence less likely.

More: [data and batches](part-5-training.md), [Adam and the warm-up](tr-adam-and-warm-up.md), [the two guards](tr-dropout-and-label-smoothing.md), and [beam search](tr-beam-search-and-averaging.md).

## The results {§6.1, §6.2, §6.3}

**BLEU** compares a translation with human ones. It combines the shares of matching groups of 1, 2, 3 and 4 words, and it punishes a text that is too short. It goes from 0 to 100, and higher means more overlap. The cost is the paper's own estimate of all the calculations in the training.

| Model | English to German | English to French | cost (German) |
|---|---:|---:|---:|
| GNMT + RL (recurrent) | 24.6 | 39.92 | $$2.3 \cdot 10^{19}$$ |
| ConvS2S (convolutions) | 25.16 | 40.46 | $$9.6 \cdot 10^{18}$$ |
| ConvS2S, group of models | 26.36 | 41.29 | $$7.7 \cdot 10^{19}$$ |
| **Transformer, base** | 27.3 | 38.1 | $$3.3 \cdot 10^{18}$$ |
| **Transformer, big** | **28.4** | 41.0 or 41.8 | $$2.3 \cdot 10^{19}$$ |

{{FIG:trs_bleu|In short: English to German. A longer bar is a higher BLEU score, and the number on the right is the cost of the training. The bars start at 22. The group of models is the best older result.}}

Read it with care:

- **The small model is the surprise.** The base model beats all older results for German, and it has the lowest cost in the table.
- **The big model is not the cheapest.** It cost more than twice as much as the single ConvS2S model. It was cheap next to the *group* of models, whose cost was 3.3 times higher.
- **French has two numbers.** In the last arXiv version, the text says 41.0, and Table 2 says 41.8. With 41.0, the older group of models (41.29) stays ahead.
- **The costs are estimates:** training time, times the number of cards, times an assumed speed of a card.

**Which parts matter?** The authors also changed the base model, one choice at a time. They scored each version on other sentences, the development set, and without averaging saved copies. There the base model has 25.8, not 27.3. 

With 1 wide head it got 24.9, and with 32 narrow heads 25.4. With 2 layers in place of 6 it got 23.7, and without dropout 24.6. Learned places in place of waves got 25.7, almost the same.

**A second task.** The model also learned to write the **grammar tree** of a sentence: which words form a group, such as "the dog" or "on the mat". The **F1 score** is high when most groups it writes are right and few are missing. With only about 40,000 training sentences it reached 91.3 of 100. With about 17 million more, it reached 92.7. Two older parsers in the table were still better.

More: [the scores and the bill](part-6-results-and-impact.md), [one change at a time](tr-what-matters-in-the-design.md), and [the second task](tr-parsing-and-what-came-next.md).

## What the paper does not show

- **Long texts.** The tests are sentences. The cost of $$n^2$$ hardly hurts there, and in long documents it does.
- **Writing in parallel.** The encoder reads all words at once, but the decoder still writes one token after the other. The paper lists this as future work.
- **Why each choice works.** The paper tested several parts alone, but not the warm-up, the residual sum or the layer norm.
- **How sure the small differences are.** Each row of the tests has one score, with no spread between runs.
- **What the heads mean.** A picture of a head is a clue. It does not prove how the model decides.

We checked some claims on our own. A released model with the same number of layers and heads, trained later by other people, translates our sentence with "weil **er** müde war". The word "er" fits the dog. It does not tell us how the model got there. 

We also wrote the whole model in about 300 lines of Python. We fitted its details to that released model and loaded its weights. It then wrote the same five test translations as the Hugging Face library, with the most likely token at each step.

This page leaves out the comparison with each type of convolution, the code, and the details of the parsing test.

## What to remember

> [!TAKEAWAYS]
> - **The loop was the problem.** Each step waited for the one before, and distant words lost contact.
> - **Attention is compare, share, mix.** A query meets all keys, and the values are mixed by how well they fit.
> - **Divide by $$\sqrt{d_k}$$,** or long vectors can make the shares all or nothing.
> - **Several heads, one price.** Eight heads of 64 numbers cost about as much as one of 512.
> - **Order must be added,** because attention alone does not see it.
> - **Blocks write changes.** The old vector is always added back, so deep stacks can learn.
> - **Training is parallel, writing is not.** And the work grows with the square of the length.

## Check yourself

<details><summary>Why can a graphics card not work on all steps of a recurrent chain at once?</summary>

Each state needs the state before it. The card can speed up the work inside one step, but the steps must still run one after the other.

</details>

<details><summary>A query is (0, 1). The keys are (2, 0), (0, 2) and (1, 1). Which key gets the largest share?</summary>

The scores are 0, 2 and 1. So the second key wins. It is the same calculation as in the example, with the first two places exchanged: 0.140, 0.576 and 0.284.

</details>

<details><summary>What would happen in training without the mask?</summary>

The decoder could find the word it must predict one place further on in its input, and copy it. The loss would look very good. But when the model writes, the next word does not exist yet, and a model that learned to copy would translate badly.

</details>

<details><summary>Your text has 2,048 tokens, and the vectors have 512 numbers. Which layer does less work by the formula of the table?</summary>

The recurrent one. The ratio $$n/d$$ is $$2048 / 512 = 4$$, so attention needs 4 times as much. It still has no chain of waiting steps.

</details>

<details><summary>Why is "the Transformer is better and cheaper" too short?</summary>

It depends on the model and the task. The base model was better and cheaper for German, but not for French. The big model was better for German, and it cost more than some older single models.

</details>

## Where to go next

- **You want to see the equation move:** [Attention, step by step](part-3-attention.md).
- **You want to know what came before:** [Reading one word at a time](background-the-road-to-the-transformer.md).
- **You want to build it:** [The parts in Python](part-7-build-it-from-scratch.md), then [the whole model](tr-layers-and-the-whole-model.md), and then [train a small one](tr-train-a-small-transformer.md).
- **You want to judge the results:** [The grade and the bill](part-6-results-and-impact.md).
- **You want to know what grew from it:** [What came next](tr-parsing-and-what-came-next.md).

## The paper and the code

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (Vaswani et al., NeurIPS 2017) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

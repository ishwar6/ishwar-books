---
title: "Before BERT: Counting Words, Word Vectors and Memory"
label: "Background 1"
order: 1
description: "Three ways to guess a word, each with its equation and a small run: count pairs, give each word a vector, and read in order with a memory. And the weak point of each."
covers: "From n-grams to LSTMs"
date: 2026-10-21
tags: [bert, nlp, history, word2vec, transformers, pre-training]
---

A phone suggests the next word while you type. After "good" it offers "morning". It has seen this pair many times. But after "good zebra" it has nothing to offer, because nobody writes that.

Counting was the first good way to guess a word, and this is its weak point. BERT also guesses words, and it joined ideas that took decades to grow. This page shows the first three steps on that road: counts, word vectors, and networks that read in order. What did each one solve, and what was left?

<figure class="fig"><svg viewBox="0 0 720 726" role="img" aria-label="A timeline from n-gram models in 1948 through LSTM, word2vec, seq2seq, attention, the Transformer, ELMo, ULMFiT and GPT to BERT in 2018, then GPT-2, RoBERTa, T5, GPT-3, DeBERTa, ModernBERT, NeoBERT, mmBERT, LLaDA, Ettin and UltraBERT in 2026."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">From counting words to BERT, and after</text><line class="edge-dim" x1="70" y1="48" x2="70" y2="684"/><text class="t-tick" x="58.0" y="64.0" text-anchor="end">1948</text><circle class="s1" cx="70" cy="60" r="5"/><rect class="box-1" x="86.0" y="48.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="64.5" text-anchor="middle">n-grams (Shannon)</text><text class="t-tick" x="350.0" y="64.0" text-anchor="start">guess the next letter or word from counts</text><text class="t-tick" x="58.0" y="98.0" text-anchor="end">1997</text><circle class="s1" cx="70" cy="94" r="5"/><rect class="box-1" x="86.0" y="82.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="98.5" text-anchor="middle">LSTM</text><text class="t-tick" x="350.0" y="98.0" text-anchor="start">a recurrent network with gates that keep a memory</text><text class="t-tick" x="58.0" y="132.0" text-anchor="end">2003</text><circle class="s1" cx="70" cy="128" r="5"/><rect class="box-1" x="86.0" y="116.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="132.5" text-anchor="middle">Neural language model</text><text class="t-tick" x="350.0" y="132.0" text-anchor="start">learn a vector for each word while predicting</text><text class="t-tick" x="58.0" y="166.0" text-anchor="end">2013</text><circle class="s1" cx="70" cy="162" r="5"/><rect class="box-1" x="86.0" y="150.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="166.5" text-anchor="middle">word2vec</text><text class="t-tick" x="350.0" y="166.0" text-anchor="start">cheap word vectors from 1.6 billion words</text><text class="t-tick" x="58.0" y="200.0" text-anchor="end">2014</text><circle class="s1" cx="70" cy="196" r="5"/><rect class="box-1" x="86.0" y="184.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="200.5" text-anchor="middle">seq2seq</text><text class="t-tick" x="350.0" y="200.0" text-anchor="start">read a sentence into one vector, write another</text><text class="t-tick" x="58.0" y="234.0" text-anchor="end">2014</text><circle class="s1" cx="70" cy="230" r="5"/><rect class="box-1" x="86.0" y="218.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="234.5" text-anchor="middle">Attention</text><text class="t-tick" x="350.0" y="234.0" text-anchor="start">look back at every input word, not one vector</text><text class="t-tick" x="58.0" y="268.0" text-anchor="end">2017</text><circle class="s1" cx="70" cy="264" r="5"/><rect class="box-1" x="86.0" y="252.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="268.5" text-anchor="middle">Transformer</text><text class="t-tick" x="350.0" y="268.0" text-anchor="start">attention only, no recurrence</text><text class="t-tick" x="58.0" y="302.0" text-anchor="end">2018</text><circle class="s1" cx="70" cy="298" r="5"/><rect class="box-1" x="86.0" y="286.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="302.5" text-anchor="middle">ULMFiT, ELMo, GPT</text><text class="t-tick" x="350.0" y="302.0" text-anchor="start">pre-train a language model, then reuse it</text><text class="t-tick" x="58.0" y="336.0" text-anchor="end">2018</text><circle class="s1" cx="70" cy="332" r="5"/><rect class="box-1" x="86.0" y="320.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="336.5" text-anchor="middle">GLUE</text><text class="t-tick" x="350.0" y="336.0" text-anchor="start">one score over nine understanding tasks</text><text class="t-tick" x="58.0" y="370.0" text-anchor="end">2018</text><circle class="box-on" cx="70" cy="366" r="5"/><rect class="box-on" x="86.0" y="354.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="370.5" text-anchor="middle">BERT</text><text class="t-tick" x="350.0" y="370.0" text-anchor="start">deep bidirectional pre-training: fill in the blanks</text><text class="t-tick" x="58.0" y="404.0" text-anchor="end">2019</text><circle class="s2" cx="70" cy="400" r="5"/><rect class="box-2" x="86.0" y="388.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="404.5" text-anchor="middle">GPT-2, XLNet, RoBERTa, ALBERT</text><text class="t-tick" x="350.0" y="404.0" text-anchor="start">bigger, trained longer, new objectives</text><text class="t-tick" x="58.0" y="438.0" text-anchor="end">2019</text><circle class="s2" cx="70" cy="434" r="5"/><rect class="box-2" x="86.0" y="422.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="438.5" text-anchor="middle">SuperGLUE, T5</text><text class="t-tick" x="350.0" y="438.0" text-anchor="start">harder tests; every task as text-to-text</text><text class="t-tick" x="58.0" y="472.0" text-anchor="end">2020</text><circle class="s2" cx="70" cy="468" r="5"/><rect class="box-2" x="86.0" y="456.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="472.5" text-anchor="middle">Scaling laws, GPT-3</text><text class="t-tick" x="350.0" y="472.0" text-anchor="start">loss falls smoothly with size; tasks from prompts</text><text class="t-tick" x="58.0" y="506.0" text-anchor="end">2021</text><circle class="s2" cx="70" cy="502" r="5"/><rect class="box-2" x="86.0" y="490.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="506.5" text-anchor="middle">DeBERTa</text><text class="t-tick" x="350.0" y="506.0" text-anchor="start">first single model above humans on SuperGLUE</text><text class="t-tick" x="58.0" y="540.0" text-anchor="end">2024</text><circle class="s2" cx="70" cy="536" r="5"/><rect class="box-2" x="86.0" y="524.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="540.5" text-anchor="middle">ModernBERT</text><text class="t-tick" x="350.0" y="540.0" text-anchor="start">an encoder for search: 8192 tokens, 2 trillion tokens</text><text class="t-tick" x="58.0" y="574.0" text-anchor="end">2025</text><circle class="s2" cx="70" cy="570" r="5"/><rect class="box-2" x="86.0" y="558.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="574.5" text-anchor="middle">NeoBERT, mmBERT</text><text class="t-tick" x="350.0" y="574.0" text-anchor="start">deeper encoders; 1800 languages in one model</text><text class="t-tick" x="58.0" y="608.0" text-anchor="end">2025</text><circle class="s2" cx="70" cy="604" r="5"/><rect class="box-2" x="86.0" y="592.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="608.5" text-anchor="middle">LLaDA</text><text class="t-tick" x="350.0" y="608.0" text-anchor="start">fill-in-the-blanks becomes a way to write text</text><text class="t-tick" x="58.0" y="642.0" text-anchor="end">2025</text><circle class="s2" cx="70" cy="638" r="5"/><rect class="box-2" x="86.0" y="626.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="642.5" text-anchor="middle">Ettin</text><text class="t-tick" x="350.0" y="642.0" text-anchor="start">encoders and decoders trained the same way, compared</text><text class="t-tick" x="58.0" y="676.0" text-anchor="end">2026</text><circle class="s2" cx="70" cy="672" r="5"/><rect class="box-2" x="86.0" y="660.0" width="250.0" height="24.0" rx="6"/><text class="t-tick t-strong" x="211.0" y="676.5" text-anchor="middle">UltraBERT</text><text class="t-tick" x="350.0" y="676.0" text-anchor="start">two masking ratios in one encoder</text><text class="t-s1" x="86.0" y="708.0" text-anchor="start">before BERT</text><text class="t-on" x="210.0" y="708.0" text-anchor="start">BERT</text><text class="t-s2" x="280.0" y="708.0" text-anchor="start">after BERT</text></svg><figcaption>The road to BERT and beyond. Blue steps came before BERT; orange steps came after it. Many steps answered a weakness of an earlier one.</figcaption></figure>

## The one question every model answers

Every model in this story answers the same question in some form: given some words, which word fits here? A model that answers it well has learned a lot about language. To guess the word after "The capital of France is", it must know some geography. To guess the word after "She dropped the glass and it", it must know some physics.

The question can be asked in two ways, and the difference matters for BERT. A **left-to-right** model sees only the words before the gap and guesses the next word. A **fill-in-the-blank** model sees the words on both sides of the gap. BERT is the second kind. Most of the models before it, and most of the famous ones after it, are the first kind.

> [!DEFINITION] Language model
> A model that gives a probability to each possible next word, given the words so far. A good language model gives high probability to the words that really come next.

## Step 1: counting words (n-grams)

The oldest method is to count. It became the **n-gram model**, the standard tool of speech recognition and translation for decades.

The idea is simple. To guess the word after "the", look at every "the" in a large text and count the words that follow it. If "first" follows "the" 1.2% of the time, then the model says $$P(\text{first} \mid \text{the}) = 0.012$$.

$$
P(w_t \mid w_{t-1}) = \frac{\text{count}(w_{t-1}, w_t)}{\text{count}(w_{t-1})}
$$

Read it this way. The left side, $$P(w_t \mid w_{t-1})$$, is the probability of word $$w_t$$ given the word just before it. The top of the fraction counts how often the pair appears. The bottom counts how often the first word appears at all. This is a **bigram** model: it looks back one word. A trigram looks back two words, and an n-gram looks back $$n - 1$$.

A tiny example. Suppose the text is "the cat sat. the cat ran. the dog sat." The word "the" appears 3 times. It is followed by "cat" twice and by "dog" once. So $$P(\text{cat} \mid \text{the}) = 2/3$$ and $$P(\text{dog} \mid \text{the}) = 1/3$$.

We measure how good a language model is with **perplexity**:

$$
\text{perplexity} = \exp\left(-\frac{1}{N} \sum_{t=1}^{N} \log P(w_t \mid w_{t-1})\right)
$$

The sum adds the log probability that the model gave each real word of a test text, and $$N$$ is the number of words. A perplexity of 100 means that the model is, on average, as unsure as if it had to choose among 100 equally likely words. Lower is better.

> [!DEFINITION] Perplexity
> A score for a language model on a test text. It is the exponential of the average negative log probability of the real words. A model that always gives the real word probability 1/50 has perplexity 50.

We built a bigram model of WikiText-2, a collection of Wikipedia articles of about 1.7 million words. We counted on the training part and scored on the test part. A pair never seen in training would get probability 0 and an infinite perplexity, so a model needs **smoothing**. We tried two kinds:

```python
def p_bigram(prev, w):
    """Add-one smoothing: every pair gets one extra imaginary count, so no probability is zero."""
    return (bi[(prev, w)] + 1) / (uni[prev] + V)

def p_interp(prev, w, lam=0.7):
    """Interpolation: trust the pair count with weight lam, fall back on the single-word count otherwise."""
    ml = bi[(prev, w)] / uni[prev] if uni[prev] else 0.0
    return lam * ml + (1 - lam) * p_unigram(w)
```

```text
== 1. A bigram model of WikiText-2: P(w_t | w_{t-1}) = count(w_{t-1}, w_t) / count(w_{t-1})
training text: 1,694,385 words, 61,887 different words, 667,984 different word pairs
test text: 198,980 words
perplexity, unigram (no context): 2,079
perplexity, bigram with add-one smoothing: 8,342
perplexity, bigram mixed with unigram (0.7 / 0.3): 1,059
test word pairs never seen in training: 36.3%
check: the probabilities after "the" add up to 1.000000
```

<figure class="fig"><svg viewBox="0 0 720 196" role="img" aria-label="Three bars: unigram perplexity 2,079, bigram with add-one smoothing 8,342, bigram mixed with unigram 1,059."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="50.0" text-anchor="start">Perplexity on WikiText-2 test (lower is better), our run</text><text class="t-tick" x="182.0" y="81.0" text-anchor="end">unigram</text><g class="mark"><title>unigram: 2,079</title><rect class="s1" x="190.0" y="63.0" width="101.6" height="26.0" rx="3"/></g><text class="t-val" x="297.6" y="81.0" text-anchor="start">2,079</text><text class="t-tick" x="182.0" y="115.0" text-anchor="end">bigram, add-one</text><g class="mark"><title>bigram, add-one: 8,342</title><rect class="s1" x="190.0" y="97.0" width="407.8" height="26.0" rx="3"/></g><text class="t-val" x="603.8" y="115.0" text-anchor="start">8,342</text><text class="t-tick t-strong" x="182.0" y="149.0" text-anchor="end">bigram, mixed</text><g class="mark"><title>bigram, mixed: 1,059</title><rect class="s1" x="190.0" y="131.0" width="51.8" height="26.0" rx="3"/></g><text class="t-val" x="247.8" y="149.0" text-anchor="start">1,059</text><text class="t-tick" x="20.0" y="180.0" text-anchor="start">36.3% of the word pairs in the test text never appear in training.</text></svg><figcaption>Our run on WikiText-2. One word of context halves the perplexity, but only with good smoothing. Add-one smoothing gives too much probability to pairs that never occur, and does worse than no context at all.</figcaption></figure>

The result shows both the power and the weakness of counting. With one word of context and good smoothing, the perplexity falls from 2,079 to 1,059. With naive smoothing it gets worse, 8,342, because add-one gives too much probability to the 61,887 words that could follow each word.

The deeper problem is the last useful line: 36.3% of the word pairs in the test text never appear in the 1.7 million training words. Counting cannot generalise. The pair "cat sat" teaches it nothing about "dog sat", because to a counter, "cat" and "dog" are just different symbols. Longer contexts make this worse, since most triples and quadruples are never seen at all.

## Step 2: words as vectors (word2vec)

The fix is to give each word a list of numbers, a **vector**, so that similar words get similar vectors. Then "dog sat" can borrow from "cat sat", because "dog" and "cat" are close. A neural network can learn such vectors while it learns to predict the next word. An early model of 2003 showed this. It worked, but it was slow.

> [!DEFINITION] Word vector (embedding)
> A list of numbers, often 100 to 300 of them, that stands for one word. Words used in similar ways get vectors that point in similar directions. "Embedding" means the same thing.

> [!PAPER] Mikolov et al. (2013), Efficient Estimation of Word Representations in Vector Space · Abstract · page 1
> [![The abstract of the word2vec paper, with continuous vector representations of words, less than a day and 1.6 billion words highlighted](/img/papers/bert/pb-w2v-abstract.png)](/img/papers/bert/pb-w2v-abstract.png)
>
> **What it says:** two new model architectures compute "continuous vector representations of words" from very large data sets. It takes "less than a day" to learn high-quality word vectors from a "1.6 billion words" data set.
>
> **What it means:**
>
> This is the paper that made word vectors cheap. The earlier model had a large network on top of the vectors. word2vec removed almost all of it. It kept only the vectors and a dot product between them. The model became so simple that it could read a billion words in a day.
>
> The trade was deliberate. A simpler model learns less per word, but it can read many more words. That lesson, that more data can beat a cleverer model, comes back again and again in this story.

> [!PAPER] Mikolov et al. (2013), Efficient Estimation of Word Representations in Vector Space · §1.1 · page 2
> [![The passage about vector arithmetic, with simple algebraic operations and results in a vector that is closest to the vector representation of the word Queen highlighted](/img/papers/bert/pb-w2v-king.png)](/img/papers/bert/pb-w2v-king.png)
>
> **What it says:** with "simple algebraic operations" on the word vectors, vector("King") minus vector("Man") plus vector("Woman") "results in a vector that is closest to the vector representation of the word Queen".
>
> **What it means:**
>
> This result made word vectors famous. Directions in the vector space seem to carry meaning. The step from "man" to "woman" is about the same as the step from "king" to "queen". Nobody told the model about gender or royalty; it found these directions by reading text.
>
> The result needs a lot of text, as our run shows. There is also a hidden limit: each word gets exactly one vector.

The second word2vec paper gave the training objective that most people use, **skip-gram with negative sampling**. The skip-gram idea: for each word in the text, predict the words around it.

> [!PAPER] Mikolov et al. (2013), Distributed Representations of Words and Phrases · §2 · page 2
> [![The skip-gram objective, with predicting the surrounding words, maximize the average and log probability highlighted, and Equation 1](/img/papers/bert/pb-w2v-skipgram.png)](/img/papers/bert/pb-w2v-skipgram.png)
>
> **What it says:** the skip-gram model learns word vectors that are useful for "predicting the surrounding words". It must "maximize the average log probability" of every word within $$c$$ positions of each centre word.
>
> **What it means:**
>
> Take the sentence "the cat sat on the mat" and the centre word "sat". With $$c = 2$$, the model must predict "the", "cat", "on" and "the" from "sat" alone. Words that appear in similar company end up with similar vectors, because the same vectors must predict the same neighbours.

> [!PAPER] Mikolov et al. (2013), Distributed Representations of Words and Phrases · §2.2 · page 3
> [![The negative sampling objective, Equation 4, with Negative sampling highlighted](/img/papers/bert/pb-w2v-neg.png)](/img/papers/bert/pb-w2v-neg.png)
>
> **What it says:** "Negative sampling" (NEG) replaces the full probability with a simpler objective (Eq. 4): a log sigmoid for the real pair, plus $$k$$ log sigmoids for random "noise" words.
>
> **What it means:**
>
> Computing a real probability means comparing the centre word with every word of the vocabulary, which is slow. Negative sampling asks an easier question: is this pair real, or is it drawn at random? The model learns to say "yes" to the real neighbour and "no" to a few random words. That is enough to learn good vectors, and it is much faster.

Here is the objective for one centre word $$w_I$$ and one real neighbour $$w_O$$, written as a loss to make small:

$$
\mathcal{L} = -\log \sigma\left(u_{w_O}^\top v_{w_I}\right) - \sum_{i=1}^{k} \log \sigma\left(-u_{w_i}^\top v_{w_I}\right)
$$

Read it this way. $$v_{w_I}$$ is the vector of the centre word, and $$u_{w_O}$$ is the vector of the real neighbour. Each word has two vectors: one for when it is the centre, one for when it is a neighbour. The dot product $$u^\top v$$ is large when the two vectors point the same way. The sigmoid $$\sigma(z) = 1 / (1 + e^{-z})$$ turns it into a number between 0 and 1. The words $$w_1, \ldots, w_k$$ are $$k$$ random noise words.

> [!DEFINITION] Sigmoid
> The function $$\sigma(z) = 1 / (1 + e^{-z})$$. It maps any number to the range 0 to 1: large positive numbers go near 1, large negative numbers near 0, and $$\sigma(0) = 0.5$$.

A tiny example. If the real pair has dot product 2, then $$\sigma(2) = 0.88$$ and $$-\log 0.88 = 0.13$$, a small loss. If one noise word also has dot product 2, its term is $$-\log \sigma(-2) = -\log 0.12 = 2.13$$, a large loss. Training pushes the real pair together and the noise pair apart.

We trained skip-gram with negative sampling from scratch on WikiText-2 in PyTorch. Method 1 is the loss written as above. Method 2 asks PyTorch's binary cross-entropy the same yes-or-no question. Both must agree:

```python
def sgns_loss_by_hand(c, o, k):
    """Method 1, the paper's objective: -log s(u_o . v_c) - sum over k noise words of log s(-u_k . v_c)."""
    vc = v_in(c)                                            # (B, DIM)
    pos = (u_out(o) * vc).sum(-1)                           # (B,)   score of the real context word
    neg = torch.bmm(u_out(k), vc[:, :, None])[..., 0]       # (B, K) scores of the noise words
    return -(F.logsigmoid(pos) + F.logsigmoid(-neg).sum(-1)).mean()

def sgns_loss_library(c, o, k):
    """Method 2: the same as binary classification, real pair = 1, noise pair = 0, with PyTorch's BCE."""
    vc = v_in(c)
    logits = torch.cat([(u_out(o) * vc).sum(-1, keepdim=True), torch.bmm(u_out(k), vc[:, :, None])[..., 0]], 1)
    labels = torch.cat([torch.ones_like(logits[:, :1]), torch.zeros_like(logits[:, 1:])], 1)
    return F.binary_cross_entropy_with_logits(logits, labels, reduction='none').sum(-1).mean()
```

```text
== 2. word2vec (skip-gram, negative sampling) trained from scratch on WikiText-2
826,181 training words after subsampling (t = 0.0001), vocabulary of 19,963 words (seen at least 5 times); 100 dimensions, window 2, 5 negatives, 5 epochs
3,304,718 (centre, context) pairs per epoch
check on one batch: loss by hand 2.621636, library 2.621636
epoch 1: mean loss 2.7942
epoch 5: mean loss 2.0632
nearest to 'king': ragnaill 0.75, narasimha 0.75, brienne 0.73, gall 0.72, murchad 0.72, ashurbanipal 0.72
nearest to 'france': italy 0.72, spain 0.71, netherlands 0.70, austria 0.69, ukraine 0.68, russia 0.67
nearest to 'river': missouri 0.80, tributary 0.80, confluence 0.78, tributaries 0.78, pongola 0.77, platte 0.77
nearest to 'bank': waterway 0.70, loyalsock 0.68, plunketts 0.66, susquehanna 0.66, barbours 0.66, logging 0.66
king - man + woman: closest words vira, narasimha, eldest, brienne, regency; "queen" is number 445
```

The two losses agree to six decimal places. The neighbours show what word vectors learn. "France" sits among other European countries, and "river" among tributaries and confluences. "King" sits among the names of kings from the Wikipedia articles, which is not wrong: the model groups words that occur in the same places.

The famous analogy fails here: "queen" comes 445th. Our text is under 2 million words; the paper's Google News text had 6 billion. Vector arithmetic needs a lot of reading before the directions line up. This is one reason why pre-training on very large text became the rule.

Now look at "bank". Its neighbours are all about rivers: waterway, Susquehanna, Loyalsock Creek. In these Wikipedia articles, banks are mostly river banks. A money bank in a new sentence would get the same vector, because word2vec has **one vector per word**. That is the limit that ELMo and BERT remove.

> [!DEFINITION] Static and contextual vectors
> A **static** vector is fixed for a word, whatever sentence it is in (word2vec, GloVe). A **contextual** vector is computed for each use of a word from the words around it (ELMo, BERT). "Bank" in "river bank" and "bank loan" gets one static vector but two contextual ones.

## Step 3: reading in order (RNNs and LSTMs)

Word vectors give each word a meaning, but a sentence is more than a bag of words. "Dog bites man" and "man bites dog" use the same words. A **recurrent neural network**, or RNN, reads the words in order and keeps a running summary, its **hidden state**:

$$
h_t = \tanh\left(W h_{t-1} + U x_t\right)
$$

Read it this way. $$x_t$$ is the vector of word $$t$$. $$h_{t-1}$$ is the summary of everything before it. The matrices $$W$$ and $$U$$ mix the old summary with the new word, and $$\tanh$$ squeezes each number into the range −1 to 1. The new summary $$h_t$$ is passed on to the next word. One network, used again at every step, can read a sentence of any length.

> [!DEFINITION] Recurrent neural network (RNN)
> A network that reads a sequence one item at a time and updates a hidden state after each item. The same weights are used at every step. Its output at step $$t$$ depends on all items up to $$t$$.

The trouble is training. To learn that the first word matters for the last, the error signal must travel back through every step. At each step it is multiplied by $$W$$ and by the slope of $$\tanh$$. If those multiply to less than 1, the signal shrinks at every step and soon vanishes. This is the **vanishing gradient** problem.

A tiny example. If each step multiplies the signal by 0.5, then after 10 steps it is $$0.5^{10} \approx 0.001$$ of its size. After 20 steps it is about one millionth.

We measured it. We built a plain RNN with 32 numbers in its hidden state and ran it over 60 random inputs. We then asked how much the last state changes when each input changes. Method 1 walks back step by step and multiplies the slopes by hand. Method 2 asks PyTorch's autograd:

```python
# Method 1: walk back through the steps. d loss / d h_t = J_{t+1}^T ... J_T^T target, with J_t = diag(1 - h_t^2) W
g, by_hand = target.clone(), [None] * T
for t in range(T - 1, -1, -1):
    pre = (1 - hs[t] ** 2) * g                              # through the tanh of step t
    by_hand[t] = (Uin.T @ pre).norm().item()               # gradient that reaches input x_t
    g = W.T @ pre                                          # pass on to h_{t-1}
# Method 2: autograd
loss.backward()
auto = xs.grad.norm(dim=1).tolist()
```

```text
== 3. A plain RNN, h_t = tanh(W h_{t-1} + U x_t): how much does the last state feel each earlier input?
hidden size 32, 60 steps, largest stretch of W = 0.9
 distance from the end  gradient size (by hand)   autograd
                     0                 3.04e+00   3.04e+00
                     1                 1.18e+00   1.18e+00
                     2                 4.61e-01   4.61e-01
                     5                 1.40e-02   1.40e-02
                    10                 4.59e-05   4.59e-05
                    20                 2.56e-09   2.56e-09
                    40                 7.10e-19   7.10e-19
                    59                 2.43e-28   2.43e-28
largest relative difference between the two methods: 0.0e+00
```

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="On a log scale, the gradient falls in a nearly straight line from about 3 at the last word to about 1e-28 at 59 steps back."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">How much of the gradient reaches each earlier word (plain RNN, our run)</text><line class="grid" x1="70" y1="47.2" x2="690" y2="47.2"/><text class="t-tick" x="62.0" y="51.2" text-anchor="end">1</text><line class="grid" x1="70" y1="83.4" x2="690" y2="83.4"/><text class="t-tick" x="62.0" y="87.4" text-anchor="end">1e-5</text><line class="grid" x1="70" y1="119.7" x2="690" y2="119.7"/><text class="t-tick" x="62.0" y="123.7" text-anchor="end">1e-10</text><line class="grid" x1="70" y1="155.9" x2="690" y2="155.9"/><text class="t-tick" x="62.0" y="159.9" text-anchor="end">1e-15</text><line class="grid" x1="70" y1="192.1" x2="690" y2="192.1"/><text class="t-tick" x="62.0" y="196.1" text-anchor="end">1e-20</text><line class="grid" x1="70" y1="228.3" x2="690" y2="228.3"/><text class="t-tick" x="62.0" y="232.3" text-anchor="end">1e-25</text><text class="t-tick" x="70.0" y="270.0" text-anchor="middle">0</text><text class="t-tick" x="175.1" y="270.0" text-anchor="middle">10</text><text class="t-tick" x="280.2" y="270.0" text-anchor="middle">20</text><text class="t-tick" x="385.3" y="270.0" text-anchor="middle">30</text><text class="t-tick" x="490.3" y="270.0" text-anchor="middle">40</text><text class="t-tick" x="595.4" y="270.0" text-anchor="middle">50</text><text class="t-tick" x="690.0" y="270.0" text-anchor="middle">59</text><line class="axis" x1="70" y1="250" x2="690" y2="250"/><polyline class="l1" points="70.0,43.7 80.5,46.7 91.0,49.7 101.5,54.9 112.0,58.1 122.5,60.7 133.1,64.3 143.6,66.8 154.1,72.0 164.6,74.8 175.1,78.7 185.6,79.9 196.1,83.3 206.6,87.2 217.1,89.1 227.6,92.3 238.1,96.7 248.6,98.5 259.2,101.6 269.7,105.6 280.2,109.5 290.7,113.0 301.2,115.4 311.7,118.8 322.2,121.6 332.7,125.0 343.2,127.6 353.7,130.3 364.2,133.7 374.7,138.1 385.3,141.7 395.8,147.4 406.3,151.3 416.8,155.3 427.3,158.7 437.8,161.4 448.3,165.5 458.8,170.0 469.3,173.9 479.8,176.5 490.3,178.7 500.8,182.3 511.4,185.8 521.9,189.0 532.4,191.1 542.9,194.2 553.4,198.4 563.9,202.9 574.4,207.7 584.9,211.2 595.4,213.5 605.9,217.5 616.4,222.2 626.9,225.0 637.5,229.7 648.0,232.4 658.5,236.4 669.0,239.9 679.5,243.5 690.0,247.2"/><text class="t-tick" x="380.0" y="292.0" text-anchor="middle">distance from the last word (steps back)</text></svg><figcaption>Our run. The signal that reaches each earlier word falls by a nearly constant factor per step. Ten words back it is 66,000 times weaker than at the last word; fifty-nine words back it is gone.</figcaption></figure>

Both methods agree exactly. Ten words back, the signal is 66,000 times weaker than at the last word. Twenty words back it is a billion times weaker. A plain RNN cannot learn that a word at the start of a paragraph matters for a word at the end.

The **LSTM** (long short-term memory), published in 1997, fixed much of this. It adds a separate memory cell and gates that decide what comes in and what goes out. The gate that forgets was added some years later. Because the cell is updated by addition rather than repeated multiplication, a signal can pass through many steps without fading. By 2014, LSTMs were the standard tool for text.

> [!DEFINITION] LSTM
> Long short-term memory: an RNN with a memory cell and three gates (input, forget, output). The gates are small networks with outputs between 0 and 1 that scale what enters, stays in and leaves the cell.

> [!TIP] Try it yourself
> The text is "a b a b a c". What does a bigram model give for $$P(b \mid a)$$? And what does add-one smoothing give, with three different words?

<details><summary>The answer</summary>

"a" appears three times with a word after it: twice "b" and once "c". So $$P(b \mid a) = 2/3$$. With add-one smoothing it is $$(2 + 1)/(3 + 3) = 1/2$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - A **bigram** model counts pairs. In our run, one word of context halves the perplexity, from 2,079 to 1,059.
> - But 36.3% of the word pairs in the test text never occur in the training text. Counting cannot share knowledge between similar words.
> - **word2vec** gives each word one vector. Real neighbours are pushed together, random words apart.
> - One vector for each word cannot separate the two meanings of "bank".
> - An **RNN** reads in order, but the signal fades. Ten words back, it is 66,000 times weaker in our run.

## Check yourself

<details><summary>Why is a perplexity of 8,342 worse than 2,079, although that model sees one word more?</summary>

Add-one smoothing gives too much chance to pairs that never occur. So the real pairs get too little.

</details>

<details><summary>Why does negative sampling use random words?</summary>

To compare with the whole vocabulary is slow. Some random words are enough to teach "this pair is not real".

</details>

<details><summary>How does an LSTM keep a signal alive?</summary>

It updates its memory cell by adding, and not by multiplying again and again.

</details>

The network reads in order, but it must still press a sentence into one vector. Next: [attention, and then pre-training](bert-from-attention-to-pre-training.md).

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_partb.py      # about three minutes; downloads WikiText-2 and BERT-base
```

<figure><img src="/img/papers/bert/partb-run.png" alt="Terminal output of bert_partb.py: the bigram perplexities, the word2vec training and neighbours, the RNN gradient table, the bank similarities, the scaling law and the benchmark scores" loading="lazy" /><figcaption>The full output of bert_partb.py, as it ran for this page.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [word2vec](https://arxiv.org/abs/1301.3781) · [Negative sampling](https://arxiv.org/abs/1310.4546) · [LSTM](https://direct.mit.edu/neco/article/9/8/1735/6109/Long-Short-Term-Memory) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)


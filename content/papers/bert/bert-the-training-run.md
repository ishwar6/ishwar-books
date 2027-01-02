---
title: "The Training Run: Data, Steps and One Loss"
description: "How BERT was pre-trained: 3.3 billion words, a million steps, Adam with warmup and decay by hand, one loss for two tasks, and why 90% of the steps used short texts."
part: 3.4
covers: "§3.1, Appendix A.2"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

The recipe fits on a small card: 3.3 billion words, 1,000,000 steps, 4 days. Behind each number is a choice, and some choices look strange. Why did nine of ten steps use texts of only 128 tokens? Why may the sentences of the training text not be shuffled?

This page reads the data paragraph and Appendix A.2. We check every number that can be checked with a calculator or with the released code.

BERT trains on two tasks at once. In the **masked LM**, it names hidden words. In **next sentence prediction**, it says whether text B really follows text A.

## The pre-training data {§3.1}

> [!PAPER] · §3.1
> [![Pre-training data: the BooksCorpus, 800 million words, and English Wikipedia, 2,500 million words. For Wikipedia only the text passages are extracted, ignoring lists, tables and headers. It is critical to use a document-level corpus rather than a shuffled sentence-level corpus such as the Billion Word Benchmark in order to extract long contiguous sequences](/img/papers/bert/p3-data.png)](/img/papers/bert/p3-data.png)
>
> **What it says:** two sources: "the BooksCorpus (800M words)" and "English Wikipedia (2,500M words)". From Wikipedia, "only the text passages", without "lists, tables, and headers". And "it is critical to use a document-level corpus rather than a shuffled sentence-level corpus such as the Billion Word Benchmark".
>
> **What it means:**
>
> 800 million plus 2,500 million is the 3.3 billion words of the training arithmetic.
>
> The last sentence explains why the *kind* of text matters, not just the amount. Think of a novel whose pages are shuffled and mixed with pages of other books. You can still learn words from it, but not how one page leads to the next.
>
> Both pre-training tasks need that order. Next sentence prediction needs a true next sentence, and long input sequences need text that stays on one topic.

> [!DEFINITION] Corpus
> A large collection of text used for training. Plural: corpora.

> [!DEFINITION] BooksCorpus
> A collection of books put together for research by Zhu et al. (2015). OpenAI GPT was trained on it too (Appendix A.4).

What is in the BooksCorpus? Its paper (Zhu et al., 2015) describes it:

> [!PAPER] Zhu et al. (2015), Aligning Books and Movies · §3 and Table 2
> [![The BookCorpus paragraph: the learning signal of the model depends on having contiguous text, where sentences follow one another in sequence, so a natural corpus is a large collection of books](/img/papers/bert/p3-bookcorpus.png)](/img/papers/bert/p3-bookcorpus.png)
> [![Table 2 of the BookCorpus paper: 11,038 books, 74,004,228 sentences, 984,846,357 words, 1,316,420 unique words, mean 13 and median 11 words per sentence](/img/papers/bert/p3-bookcorpus-table.png)](/img/papers/bert/p3-bookcorpus-table.png)
>
> **What it says:** the BooksCorpus was first built to train skip-thought vectors. That model "depends on having contiguous text, where sentences follow one another in sequence", so "a natural corpus for training our model is thus a large collection of books". Table 2: 11,038 books, 74 million sentences, about 985 million words.
>
> **What it means:**
>
> The same reason BERT needs it: books are long, ordered text. A chapter of a novel stays on one story for thousands of words.
>
> The table counts about 985 million words; the BERT paper reports 800 million for the version it used. The counts depend on how text is split into words, so the two numbers are not a contradiction.

And the Billion Word Benchmark, which the paper rules out, says this about itself:

> [!PAPER] Chelba et al. (2013), One Billion Word Benchmark · §2 and §4
> [![From the One Billion Word Benchmark data description: sentence order was randomized, and the data was split into 100 disjoint partitions](/img/papers/bert/p3-billion-steps.png)](/img/papers/bert/p3-billion-steps.png)
> [![From the One Billion Word Benchmark: because the original data had already randomized sentence order, the benchmark is not useful for experiments with models that capture long context dependencies across sentence boundaries](/img/papers/bert/p3-billion.png)](/img/papers/bert/p3-billion.png)
>
> **What it says:** "Sentence order was randomized", so the benchmark is "not useful for experiments with models that capture long context dependencies across sentence boundaries".
>
> **What it means:**
>
> This is the benchmark BERT names as the wrong kind of corpus, and its own authors give the reason. Think of a deck of cards with one sentence on each card, shuffled. Every card is real text, but the order is gone.
>
> With shuffled sentences there is no true next sentence to learn from, and no 512-token span stays on one topic.

<figure class="fig"><svg viewBox="0 0 760 360" role="img" aria-label="Why the corpus must keep whole documents. In a document-level corpus, sentence B can really be the next sentence of A, and long spans stay on one topic. In a shuffled sentence-level corpus such as the Billion Word Benchmark, neighbouring sentences come from different documents, so next sentence prediction and long contiguous sequences are impossible."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Document-level corpus (BooksCorpus, Wikipedia)</text><text class="t-title" x="400.0" y="24.0" text-anchor="start">Shuffled sentences (Billion Word)</text><text class="t-muted" x="30.0" y="58.0" text-anchor="start">document 1</text><rect class="box-1" x="30.0" y="66.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="82.5" text-anchor="middle">sentence 1 of document 1</text><rect class="box-1" x="30.0" y="96.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="112.5" text-anchor="middle">sentence 2 of document 1</text><rect class="box-1" x="30.0" y="126.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="142.5" text-anchor="middle">sentence 3 of document 1</text><rect class="box-1" x="30.0" y="156.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="172.5" text-anchor="middle">sentence 4 of document 1</text><text class="t-muted" x="30.0" y="212.0" text-anchor="start">document 2</text><rect class="box-3" x="30.0" y="220.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="236.5" text-anchor="middle">sentence 1 of document 2</text><rect class="box-3" x="30.0" y="250.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="266.5" text-anchor="middle">sentence 2 of document 2</text><rect class="box-3" x="30.0" y="280.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="296.5" text-anchor="middle">sentence 3 of document 2</text><rect class="box-3" x="30.0" y="310.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="180.0" y="326.5" text-anchor="middle">sentence 4 of document 2</text><rect class="box-ghost" x="22.0" y="62.0" width="316.0" height="54.0" rx="8"/><text class="t-on" x="345.0" y="92.0" text-anchor="start">A, B: IsNext</text><text class="t-tick" x="30.0" y="364.0" text-anchor="start">real next sentences exist, and long spans</text><text class="t-tick" x="30.0" y="380.0" text-anchor="start">of up to 512 tokens stay on one topic</text><rect class="box-1" x="410.0" y="66.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="82.5" text-anchor="middle">sentence 2 of doc 1</text><rect class="box-3" x="410.0" y="96.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="112.5" text-anchor="middle">sentence 4 of doc 2</text><rect class="box-4" x="410.0" y="126.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="142.5" text-anchor="middle">sentence 1 of doc 7</text><rect class="box-1" x="410.0" y="156.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="172.5" text-anchor="middle">sentence 4 of doc 1</text><rect class="box-2" x="410.0" y="186.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="202.5" text-anchor="middle">sentence 3 of doc 5</text><rect class="box-3" x="410.0" y="216.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="232.5" text-anchor="middle">sentence 1 of doc 2</text><rect class="box-4" x="410.0" y="246.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="262.5" text-anchor="middle">sentence 3 of doc 7</text><rect class="box-2" x="410.0" y="276.0" width="300.0" height="24.0" rx="6"/><text class="t-tick" x="560.0" y="292.5" text-anchor="middle">sentence 1 of doc 5</text><rect class="box-ghost" x="402.0" y="62.0" width="316.0" height="58.0" rx="8"/><text class="t-bad" x="722.0" y="98.0" text-anchor="start">?</text><text class="t-tick" x="410.0" y="328.0" text-anchor="start">the "next" sentence is from another place:</text><text class="t-tick" x="410.0" y="344.0" text-anchor="start">no IsNext pairs, no long coherent spans</text></svg><figcaption>Document-level text versus shuffled sentences. In a document-level corpus, the sentence after sentence 1 really is sentence 2, so IsNext pairs and long coherent spans exist. In a shuffled corpus, the "next" sentence comes from another document.</figcaption></figure>

Why must the text be **document-level**? The Billion Word Benchmark is a big set of single sentences in **shuffled** order. In it, the sentence after "She opened the fridge." is some unrelated sentence from somewhere else. That makes next sentence prediction impossible to learn, and it stops the model from ever seeing long stretches of connected text. BERT needs sequences of up to 512 tokens that really belong together, so it needs whole documents.

## The pre-training procedure {§A.2}

Appendix A.2 gives the exact recipe. First, how one training example is built.

> [!PAPER] · Appendix A.2
> [![A.2 Pre-training Procedure: to generate each training input sequence, sample two spans of text from the corpus, called sentences even though they are typically much longer. The first receives the A embedding, the second the B embedding. 50 percent of the time B is the actual next sentence. The combined length is at most 512 tokens. The LM masking is applied after WordPiece tokenization with a uniform masking rate of 15 percent, and no special consideration given to partial word pieces](/img/papers/bert/p3-a2-data.png)](/img/papers/bert/p3-a2-data.png)
>
> **What it says:** each example has two "sentences" that are really spans of text, "typically much longer than single sentences". Together they are at most 512 tokens. Masking is done "after WordPiece tokenization", at 15%, with "no special consideration given to partial word pieces".
>
> **What it means:**
>
> A "sentence" here is a span of text, often several real sentences long. The pair is cut so that together it fills up to 512 tokens. This is the special meaning of "sentence" in this paper.
>
> The last detail means a word like "flightless" can be half-masked ("flight [MASK]"). Then the visible piece "flight" can give a strong hint about the hidden one, which can make the exercise weaker. It is like a crossword answer with half its letters already filled in.

Google noticed this too. In May 2019 the BERT repository added **Whole Word Masking** models. They always mask every piece of a word together. The released masking code has a switch for it. Its comment notes that the training itself does not change: each piece is still predicted on its own.

> [!DEFINITION] Span
> A stretch of consecutive text: a few words, a sentence or several sentences.

Next, the training run itself:

> [!PAPER] · Appendix A.2
> [![We train with batch size of 256 sequences, 256 sequences times 512 tokens equals 128,000 tokens per batch, for 1,000,000 steps, which is approximately 40](/img/papers/bert/p3-a2-train0.png)](/img/papers/bert/p3-a2-train0.png)
> [![epochs over the 3.3 billion word corpus. Adam with learning rate 1e-4, beta1 0.9, beta2 0.999, L2 weight decay of 0.01, learning rate warmup over the first 10,000 steps, and linear decay of the learning rate. Dropout probability of 0.1 on all layers. A gelu activation rather than the standard relu, following OpenAI GPT. The training loss is the sum of the mean masked LM likelihood and the mean next sentence prediction likelihood](/img/papers/bert/p3-a2-train.png)](/img/papers/bert/p3-a2-train.png)
>
> **What it says:** 256 sequences of 512 tokens per batch ("128,000 tokens/batch"), 1,000,000 steps, "approximately 40 epochs over the 3.3 billion word corpus". Adam with learning rate 1e-4, β₁ = 0.9, β₂ = 0.999, "L2 weight decay of 0.01", warmup over 10,000 steps then linear decay, dropout 0.1, GELU. The loss is "the sum of the mean masked LM likelihood and the mean next sentence prediction likelihood".
>
> **What it means:**
>
> This is the whole training recipe in a few lines. It is like the settings on an oven: how much goes in, for how long, and how hot. Each number was a choice, and we take them one at a time.
>
> Two numbers set the scale. 1,000,000 steps of about 128,000 tokens each is about 40 passes over the 3.3 billion words. The other numbers control how each step changes the weights.

> [!DEFINITION] Batch, step and epoch
> A **batch** is the group of examples the model looks at before one update of its weights. One update is a **step**. An **epoch** is one full pass over the whole training data.

### The batch and the 40 epochs

Let us check the arithmetic (real output of [`bert_part3_schedule.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part3_schedule.py)):

```text
batch: 256 sequences x 512 tokens = 131,072 tokens (the paper rounds this to 128,000)
1,000,000 steps x 128,000 tokens = 128,000,000,000 tokens
divided by the 3.3 billion words of BooksCorpus + Wikipedia = 38.8 passes  ("approximately 40 epochs")
with the exact 131,072 tokens per batch: 39.7 passes
```

So "approximately 40 epochs" checks out. Two honest caveats about this calculation, both from the paper itself. It divides **tokens** by **words**, and WordPiece makes slightly more tokens than words. And it assumes 512 tokens at every step, but 90% of the steps used sequences of 128 tokens. The paper does not say what batch size was used then. So the true number of tokens is not in the paper, and "about 40 epochs" is its own rough figure.

### Adam, warmup and decay

> [!DEFINITION] Gradient
> For one weight, the number that says how the loss changes when the weight grows a little. A positive gradient means that a larger weight makes the loss worse, so the update makes the weight smaller.

> [!DEFINITION] Adam
> The most common method for updating weights. For each weight, it keeps a running average of recent gradients, where $$\beta_1 = 0.9$$ sets how long that memory is. It keeps another one of their squares, with $$\beta_2 = 0.999$$. Both together choose a sensible step size for that weight.

> [!DEFINITION] Learning rate, warmup and decay
> The **learning rate** scales how big each update is. **Warmup** starts it at 0 and raises it slowly, because big updates on a random, untrained model can wreck it. **Decay** lowers it again towards the end, so training settles down.

The released code (`optimization.py`) computes the learning rate at step $$s$$ like this:

$$
\eta(s) = \begin{cases} \eta_{\max} \cdot \dfrac{s}{10{,}000} & \text{if } s < 10{,}000 \\[1.2ex] \eta_{\max} \cdot \left(1 - \dfrac{s}{1{,}000{,}000}\right) & \text{otherwise} \end{cases}
$$

where $$\eta$$ (the Greek letter "eta") is the learning rate, $$\eta_{\max} = 10^{-4}$$ is the peak from the paper, and $$s$$ is the step number.

<figure class="fig"><svg viewBox="0 0 760 285" role="img" aria-label="The learning-rate schedule of Appendix A.2, as the released code computes it: it climbs linearly from 0 over the first 10,000 steps, then falls linearly to 0 at step 1,000,000."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Learning rate over pre-training</text><text class="t-title" x="420.0" y="24.0" text-anchor="start">Zoom: the first 20,000 steps</text><line class="grid" x1="60" y1="214.0" x2="360" y2="214.0"/><text class="t-tick" x="52.0" y="218.0" text-anchor="end">0</text><line class="grid" x1="60" y1="171.5" x2="360" y2="171.5"/><text class="t-tick" x="52.0" y="175.5" text-anchor="end">2.5e-5</text><line class="grid" x1="60" y1="129.0" x2="360" y2="129.0"/><text class="t-tick" x="52.0" y="133.0" text-anchor="end">5.0e-5</text><line class="grid" x1="60" y1="86.5" x2="360" y2="86.5"/><text class="t-tick" x="52.0" y="90.5" text-anchor="end">7.5e-5</text><line class="grid" x1="60" y1="44.0" x2="360" y2="44.0"/><text class="t-tick" x="52.0" y="48.0" text-anchor="end">1.0e-4</text><text class="t-tick" x="60.0" y="232.0" text-anchor="middle">0k</text><text class="t-tick" x="135.0" y="232.0" text-anchor="middle">250k</text><text class="t-tick" x="210.0" y="232.0" text-anchor="middle">500k</text><text class="t-tick" x="285.0" y="232.0" text-anchor="middle">750k</text><text class="t-tick" x="360.0" y="232.0" text-anchor="middle">1,000k</text><line class="axis" x1="60" y1="214" x2="360" y2="214"/><polyline class="l1" points="60.0,214.0 60.1,205.5 60.3,197.0 60.5,188.5 60.6,180.0 60.8,171.5 60.9,163.0 61.0,154.5 61.2,146.0 61.4,137.5 61.5,129.0 61.6,120.5 61.8,112.0 62.0,103.5 62.1,95.0 62.2,86.5 62.4,78.0 62.5,69.5 62.7,61.0 62.9,52.5 63.0,45.7 63.1,45.8 63.3,45.9 63.5,46.0 63.6,46.0 63.8,46.1 63.9,46.2 64.0,46.3 64.2,46.4 64.3,46.5 64.5,46.5 64.7,46.6 64.8,46.7 65.0,46.8 65.1,46.9 65.2,47.0 65.4,47.1 65.5,47.1 65.7,47.2 65.8,47.3 66.0,47.4 67.5,48.2 69.0,49.1 70.5,50.0 72.0,50.8 73.5,51.7 75.0,52.5 76.5,53.4 78.0,54.2 79.5,55.0 81.0,55.9 82.5,56.8 84.0,57.6 85.5,58.5 87.0,59.3 88.5,60.2 90.0,61.0 91.5,61.8 93.0,62.7 94.5,63.6 96.0,64.4 97.5,65.2 99.0,66.1 100.5,66.9 102.0,67.8 103.5,68.7 105.0,69.5 106.5,70.3 108.0,71.2 109.5,72.1 111.0,72.9 112.5,73.8 114.0,74.6 115.5,75.5 117.0,76.3 118.5,77.2 120.0,78.0 121.5,78.8 123.0,79.7 124.5,80.5 126.0,81.4 127.5,82.3 129.0,83.1 130.5,83.9 132.0,84.8 133.5,85.7 135.0,86.5 136.5,87.3 138.0,88.2 139.5,89.0 141.0,89.9 142.5,90.8 144.0,91.6 145.5,92.4 147.0,93.3 148.5,94.1 150.0,95.0 151.5,95.8 153.0,96.7 154.5,97.5 156.0,98.4 157.5,99.2 159.0,100.1 160.5,100.9 162.0,101.8 163.5,102.6 165.0,103.5 166.5,104.3 168.0,105.2 169.5,106.0 171.0,106.9 172.5,107.8 174.0,108.6 175.5,109.5 177.0,110.3 178.5,111.2 180.0,112.0 181.5,112.9 183.0,113.7 184.5,114.6 186.0,115.4 187.5,116.3 189.0,117.1 190.5,118.0 192.0,118.8 193.5,119.7 195.0,120.5 196.5,121.4 198.0,122.2 199.5,123.1 201.0,123.9 202.5,124.8 204.0,125.6 205.5,126.5 207.0,127.3 208.5,128.2 210.0,129.0 211.5,129.8 213.0,130.7 214.5,131.6 216.0,132.4 217.5,133.2 219.0,134.1 220.5,134.9 222.0,135.8 223.5,136.6 225.0,137.5 226.5,138.4 228.0,139.2 229.5,140.1 231.0,140.9 232.5,141.8 234.0,142.6 235.5,143.4 237.0,144.3 238.5,145.1 240.0,146.0 241.5,146.8 243.0,147.7 244.5,148.6 246.0,149.4 247.5,150.2 249.0,151.1 250.5,151.9 252.0,152.8 253.5,153.7 255.0,154.5 256.5,155.3 258.0,156.2 259.5,157.1 261.0,157.9 262.5,158.8 264.0,159.6 265.5,160.5 267.0,161.3 268.5,162.1 270.0,163.0 271.5,163.8 273.0,164.7 274.5,165.6 276.0,166.4 277.5,167.2 279.0,168.1 280.5,168.9 282.0,169.8 283.5,170.7 285.0,171.5 286.5,172.4 288.0,173.2 289.5,174.1 291.0,174.9 292.5,175.8 294.0,176.6 295.5,177.4 297.0,178.3 298.5,179.2 300.0,180.0 301.5,180.9 303.0,181.7 304.5,182.5 306.0,183.4 307.5,184.2 309.0,185.1 310.5,185.9 312.0,186.8 313.5,187.7 315.0,188.5 316.5,189.3 318.0,190.2 319.5,191.1 321.0,191.9 322.5,192.8 324.0,193.6 325.5,194.4 327.0,195.3 328.5,196.2 330.0,197.0 331.5,197.8 333.0,198.7 334.5,199.6 336.0,200.4 337.5,201.2 339.0,202.1 340.5,203.0 342.0,203.8 343.5,204.6 345.0,205.5 346.5,206.3 348.0,207.2 349.5,208.0 351.0,208.9 352.5,209.8 354.0,210.6 355.5,211.4 357.0,212.3 358.5,213.2 360.0,214.0"/><line class="grid" x1="460" y1="214.0" x2="720" y2="214.0"/><text class="t-tick" x="452.0" y="218.0" text-anchor="end">0</text><line class="grid" x1="460" y1="171.5" x2="720" y2="171.5"/><text class="t-tick" x="452.0" y="175.5" text-anchor="end">2.5e-5</text><line class="grid" x1="460" y1="129.0" x2="720" y2="129.0"/><text class="t-tick" x="452.0" y="133.0" text-anchor="end">5.0e-5</text><line class="grid" x1="460" y1="86.5" x2="720" y2="86.5"/><text class="t-tick" x="452.0" y="90.5" text-anchor="end">7.5e-5</text><line class="grid" x1="460" y1="44.0" x2="720" y2="44.0"/><text class="t-tick" x="452.0" y="48.0" text-anchor="end">1.0e-4</text><text class="t-tick" x="460.0" y="232.0" text-anchor="middle">0k</text><text class="t-tick" x="525.0" y="232.0" text-anchor="middle">5k</text><text class="t-tick" x="590.0" y="232.0" text-anchor="middle">10k</text><text class="t-tick" x="655.0" y="232.0" text-anchor="middle">15k</text><text class="t-tick" x="720.0" y="232.0" text-anchor="middle">20k</text><line class="axis" x1="460" y1="214" x2="720" y2="214"/><polyline class="l1" points="460.0,214.0 466.5,205.5 473.0,197.0 479.5,188.5 486.0,180.0 492.5,171.5 499.0,163.0 505.5,154.5 512.0,146.0 518.5,137.5 525.0,129.0 531.5,120.5 538.0,112.0 544.5,103.5 551.0,95.0 557.5,86.5 564.0,78.0 570.5,69.5 577.0,61.0 583.5,52.5 590.0,45.7 596.5,45.8 603.0,45.9 609.5,46.0 616.0,46.0 622.5,46.1 629.0,46.2 635.5,46.3 642.0,46.4 648.5,46.5 655.0,46.5 661.5,46.6 668.0,46.7 674.5,46.8 681.0,46.9 687.5,47.0 694.0,47.1 700.5,47.1 707.0,47.2 713.5,47.3 720.0,47.4"/><text class="t-tick" x="610.0" y="150.0" text-anchor="start">warmup: 0 → 1e-4</text><text class="t-tick" x="610.0" y="166.0" text-anchor="start">over 10,000 steps</text><text class="t-tick" x="200.0" y="270.0" text-anchor="middle">step</text><text class="t-tick" x="590.0" y="270.0" text-anchor="middle">step</text></svg><figcaption>The learning-rate schedule as the released code computes it: a straight climb from 0 over the first 10,000 steps, then a straight fall to 0 at step 1,000,000.</figcaption></figure>

A small detail you only see in code: the decay is counted from step 0. So at step 10,000, when the warm-up ends, the rate is already $$10^{-4} \times 0.99 = 9.9 \times 10^{-5}$$. That is not quite the peak.

> [!DEFINITION] Weight decay
> A gentle pull of every weight towards 0 at each step, which discourages the model from relying on a few huge weights. 0.01 sets how strong the pull is.

The paper calls it "L2 weight decay". The released optimizer does not add a squared-weight penalty to the loss. A code comment explains that this interacts badly with Adam. Instead it subtracts a small fraction of each weight directly at every update, and it skips LayerNorm weights and biases. This idea is called decoupled weight decay, and it is the "W" in the name of the AdamW optimizer.

**One update by hand.** For a weight $$w$$ with the gradient $$g$$, the released code does this:

$$
m \leftarrow 0.9\, m + 0.1\, g, \qquad v \leftarrow 0.999\, v + 0.001\, g^2, \qquad w \leftarrow w - \eta \left( \frac{m}{\sqrt{v} + \epsilon} + 0.01\, w \right)
$$

Here $$m$$ is the running average of the gradients, and $$v$$ that of their squares. $$\eta$$ is the learning rate, and $$\epsilon = 10^{-6}$$ protects against a division by zero. The term $$0.01\, w$$ is the weight decay.

Take $$m = 0.03$$ and $$v = 0.0004$$ after the averaging, $$w = 0.5$$ and $$\eta = 9.9 \times 10^{-5}$$. Then $$m / \sqrt{v} = 0.03 / 0.02 = 1.5$$, and the decay adds $$0.005$$. The weight moves by $$9.9 \times 10^{-5} \times 1.505 = 0.000149$$, from 0.5 to 0.499851. One step is tiny, and there are a million of them.

BERT uses [GELU instead of ReLU](bert-inside-one-layer.md#gelu-instead-of-relu) inside the layers, which has its own section.

### One loss for both tasks

The training loss is the sum of the two tasks' average losses:

$$
\mathcal{L} = \mathcal{L}_{\text{MLM}} + \mathcal{L}_{\text{NSP}}
$$

where $$\mathcal{L}_{\text{MLM}}$$ is the mean cross-entropy over all masked positions in the batch and $$\mathcal{L}_{\text{NSP}}$$ is the mean cross-entropy over all sentence pairs. (The paper says "likelihood"; training minimises the negative log-likelihood, which is the same cross-entropy.)

We checked this on a real batch: 8 sentence pairs from Wikipedia, half IsNext and half NotNext. They were masked with the [80/10/10 rule](bert-the-80-10-10-rule.md) and sent through `BertForPreTraining`:

```text
5. pre-training loss on one real batch of 8 sentence pairs (58 masked positions)
   mean masked-LM loss       2.1302
   mean next-sentence loss   0.0001
   sum                       2.1303
   loss computed by BertForPreTraining: 2.1303
```

The two parts add up exactly to the loss the library computes. Notice how lopsided they are: 0.0001 for the next sentence and 2.1302 for the blanks. These 8 pairs were easy. On [1,000 pairs](bert-next-sentence-prediction.md), the model makes 3.6% mistakes, so its mean loss there is higher. Still, the blanks are clearly the harder task, and in this batch almost all of the loss comes from them.

The same check on the paper's own two Appendix A.1 examples, where every number can be followed:

```text
pair 1, position  5, target "the": p = 0.8087, loss 0.2123
pair 1, position 12, target "of": p = 0.9986, loss 0.0014
pair 2, position  3, target "went": p = 0.0755, loss 2.5830
pair 2, position  9, target "##s": p = 0.0032, loss 5.7557
mean MLM loss over 4 masked positions: 2.1381
NSP loss per pair: 0.000092, 0.001146; mean 0.000619
total = 2.1381 + 0.000619 = 2.1387   (BertForPreTraining: 2.1387)
```

$$
\mathcal{L}_{\text{MLM}} = \frac{0.2123 + 0.0014 + 2.5830 + 5.7557}{4} = 2.1381, \qquad \mathcal{L}_{\text{NSP}} = \frac{0.000092 + 0.001146}{2} = 0.000619
$$

(The paper does not print the hidden words in A.1; the script restores the obvious ones. "##s" is the last piece of "penguins": its probability is low because, seeing "penguin [MASK]", the model mostly expects other continuations.)

<figure class="fig"><svg viewBox="0 0 760 414" role="img" aria-label="The pre-training loss is the mean masked-LM loss plus the mean next-sentence loss. On the two Appendix A.1 examples: four hidden tokens with losses from 0.0014 to 5.7557 average to 2.1381; the two next-sentence losses average to 0.000619; the sum 2.1387 is exactly what the library computes."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">The training loss for one tiny batch (the two examples of Appendix A.1)</text><text class="t-title" x="20.0" y="50.0" text-anchor="start">masked LM: one loss per hidden token</text><text class="t-tick" x="182.0" y="79.0" text-anchor="end">pair 1: "the"</text><g class="mark"><title>pair 1: "the": 0.2123</title><rect class="s2" x="190.0" y="63.0" width="11.7" height="22.0" rx="3"/></g><text class="t-val" x="207.7" y="79.0" text-anchor="start">0.2123</text><text class="t-tick" x="182.0" y="109.0" text-anchor="end">pair 1: "of"</text><g class="mark"><title>pair 1: "of": 0.0014</title><rect class="s2" x="190.0" y="93.0" width="2.0" height="22.0" rx="3"/></g><text class="t-val" x="198.0" y="109.0" text-anchor="start">0.0014</text><text class="t-tick" x="182.0" y="139.0" text-anchor="end">pair 2: "went"</text><g class="mark"><title>pair 2: "went": 2.5830</title><rect class="s2" x="190.0" y="123.0" width="142.1" height="22.0" rx="3"/></g><text class="t-val" x="338.1" y="139.0" text-anchor="start">2.5830</text><text class="t-tick" x="182.0" y="169.0" text-anchor="end">pair 2: "##s"</text><g class="mark"><title>pair 2: "##s": 5.7557</title><rect class="s2" x="190.0" y="153.0" width="316.6" height="22.0" rx="3"/></g><text class="t-val" x="512.6" y="169.0" text-anchor="start">5.7557</text><line class="edge-dim" x1="190.0" y1="188.0" x2="560.0" y2="188.0"/><text class="t-tick t-strong" x="180.0" y="210.0" text-anchor="end">mean of 4</text><text class="t-val" x="190.0" y="210.0" text-anchor="start">2.1381</text><text class="t-title" x="20.0" y="244.0" text-anchor="start">next sentence: one loss per pair</text><text class="t-tick" x="182.0" y="273.0" text-anchor="end">pair 1: IsNext</text><g class="mark"><title>pair 1: IsNext: 0.000092</title><rect class="s3" x="190.0" y="257.0" width="2.0" height="22.0" rx="3"/></g><text class="t-val" x="198.0" y="273.0" text-anchor="start">0.000092</text><text class="t-tick" x="182.0" y="303.0" text-anchor="end">pair 2: NotNext</text><g class="mark"><title>pair 2: NotNext: 0.001146</title><rect class="s3" x="190.0" y="287.0" width="2.0" height="22.0" rx="3"/></g><text class="t-val" x="198.0" y="303.0" text-anchor="start">0.001146</text><line class="edge-dim" x1="190.0" y1="322.0" x2="560.0" y2="322.0"/><text class="t-tick t-strong" x="180.0" y="344.0" text-anchor="end">mean of 2</text><text class="t-val" x="190.0" y="344.0" text-anchor="start">0.000619</text><rect class="box-on" x="20.0" y="362.0" width="720.0" height="40.0" rx="10"/><text class="t-note" x="380.0" y="388.0" text-anchor="middle">total = 2.1381 + 0.000619 = 2.1387   (BertForPreTraining: 2.1387)</text></svg><figcaption>The pre-training loss for the two A.1 examples as one batch. Four masked-LM losses, averaged to 2.1381; two NSP losses, averaged to 0.000619; their sum, 2.1387, is exactly what BertForPreTraining reports.</figcaption></figure>

### Hardware and the two sequence lengths

> [!PAPER] · Appendix A.2
> [![Training of BERT-base was performed on 4 Cloud TPUs in Pod configuration, 16 TPU chips total; BERT-large on 16 Cloud TPUs, 64 TPU chips total. Each pre-training took 4 days. Longer sequences are disproportionately expensive because attention is quadratic to the sequence length. We pre-train with sequence length of 128 for 90 percent of the steps, then the rest 10 percent of the steps with sequence of 512 to learn the positional embeddings](/img/papers/bert/p3-a2-tpu.png)](/img/papers/bert/p3-a2-tpu.png)
>
> **What it says:** BERT-base trained on "16 TPU chips total", BERT-large on "64 TPU chips total", and "each pre-training took 4 days". Because "attention is quadratic to the sequence length", they used "sequence length of 128 for 90% of the steps", and length 512 only for the last 10%, "to learn the positional embeddings".
>
> **What it means:**
>
> Think of a driving school. Learners practise first on short, quiet roads, and take the long motorway trip only near the end. BERT trains on sequences of 128 tokens for 90% of the steps, and on 512 tokens only at the end.
>
> The reason is cost: attention compares every token with every other token, so a sequence 4 times longer needs 16 times as many attention scores. The last 10% of steps is still needed, "to learn the positional embeddings" of the far positions.
>
> Train short first, long at the end: this trick saves time.

> [!DEFINITION] TPU
> Tensor Processing Unit: a chip designed by Google to run neural-network maths fast, similar in purpose to a GPU. A "pod" links many of them together.

> [!DEFINITION] Quadratic
> Growing with the square. If the sequence is 4 times longer, attention compares every token with every other token, so there are $$4^2 = 16$$ times as many comparisons.

```text
attention scores per sequence: 128^2 = 16,384, 512^2 = 262,144 -> 16x more for a 4x longer sequence
per token: 4x more attention work at length 512
```

The other parts of the model (the feed-forward layers) cost the same per token at any length, so attention is the part that blows up. Training mostly at length 128 saves a lot. But the vectors for positions 128 to 511 learn only in the final 10% of the steps. That is the reason for this last phase.

How big is the effect for BERT-base, exactly? Count multiply-adds per layer for a sequence of $$n$$ tokens with $$H = 768$$:

$$
\underbrace{12\, n H^2}_{\text{Q, K, V, O and the feed-forward}} \;+\; \underbrace{2\, n^2 H}_{\text{scores } QK^\top \text{ and mixing } AV}
$$

where the first term grows like $$n$$ (each token does the same matrix work) and the second like $$n^2$$ (every pair of tokens).

```text
n = 128: projections + feed-forward 905,969,664; attention scores and mixing 25,165,824
         attention share of a layer's work: 2.7%; work per token 7,274,496
n = 512: projections + feed-forward 3,623,878,656; attention scores and mixing 402,653,184
         attention share of a layer's work: 10.0%; work per token 7,864,320
512 vs 128: score matrix 16x, whole-sequence work 4.32x (4x the tokens), work per token 1.08x
```

<figure class="fig"><svg viewBox="0 0 760 290" role="img" aria-label="Attention is quadratic. One head in one layer fills a 128 by 128 table of scores (16,384 numbers) at length 128, but a 512 by 512 table (262,144 numbers, 16 times more) at length 512. In BERT-base the n-squared part is 2.7% of a layer's multiply-adds at length 128 and 10.0% at length 512."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">One head, one layer: an n × n table of attention scores</text><rect class="cell" x="40" y="192" width="44" height="44" rx="3" style="fill-opacity:0.7"/><text class="t-note" x="62.0" y="256.0" text-anchor="middle">128 × 128</text><text class="t-tick" x="62.0" y="274.0" text-anchor="middle">16,384</text><rect class="cell" x="140" y="60" width="42" height="42" rx="3" style="fill-opacity:0.7"/><rect class="cell" x="184" y="60" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="228" y="60" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="272" y="60" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="140" y="104" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="184" y="104" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="228" y="104" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="272" y="104" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="140" y="148" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="184" y="148" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="228" y="148" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="272" y="148" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="140" y="192" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="184" y="192" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="228" y="192" width="42" height="42" rx="3" style="fill-opacity:0.3"/><rect class="cell" x="272" y="192" width="42" height="42" rx="3" style="fill-opacity:0.3"/><text class="t-note" x="228.0" y="256.0" text-anchor="middle">512 × 512</text><text class="t-tick" x="228.0" y="274.0" text-anchor="middle">262,144 = 16 ×</text><text class="t-title" x="380.0" y="66.0" text-anchor="start">Share of one layer's multiply-adds</text><text class="t-muted" x="380.0" y="84.0" text-anchor="start">spent on the n × n attention part (BERT-base)</text><text class="t-tick" x="440.0" y="120.0" text-anchor="end">n = 128</text><rect class="box" x="450.0" y="106.0" width="280.0" height="20.0" rx="4"/><rect class="s2" x="450" y="106" width="7.6" height="20" rx="4"/><text class="t-val" x="465.6" y="121.0" text-anchor="start">2.7%</text><text class="t-tick" x="440.0" y="164.0" text-anchor="end">n = 512</text><rect class="box" x="450.0" y="150.0" width="280.0" height="20.0" rx="4"/><rect class="s2" x="450" y="150" width="28.0" height="20" rx="4"/><text class="t-val" x="486.0" y="165.0" text-anchor="start">10.0%</text><text class="t-tick" x="380.0" y="214.0" text-anchor="start">whole sequence, 512 vs 128: 4.32× the work for 4× the tokens</text><text class="t-tick" x="380.0" y="232.0" text-anchor="start">per token: 1.08× the work</text><text class="t-tick" x="380.0" y="250.0" text-anchor="start">attention weights to store per layer: 16× as many</text></svg><figcaption>Attention cost at the two lengths. One head's score table grows from 128 × 128 = 16,384 to 512 × 512 = 262,144 entries (16 times). But for BERT-base the n² part is only 2.7% of a layer's work at length 128 and 10.0% at 512, so the work per token grows by just 1.08 times.</figcaption></figure>

So the paper's statement is true (the $$n^2$$ part does grow 16-fold), but at $$n \le 512$$ it is a modest share of the total. Long sequences also need more memory: for the backward pass, every layer stores $$n \times n$$ attention weights for each head. And with the same number of texts in a batch, 512 tokens mean 4 times as many tokens. The short-then-long schedule saves time either way:

<figure class="fig"><svg viewBox="0 0 760 310" role="img" aria-label="The pre-training schedule of Appendix A.2. The first 900,000 steps use sequences of 128 tokens; the last 100,000 steps use 512 tokens. Position embeddings 0 to 127 are trained all the time; positions 128 to 511 only appear, and so only learn, in the final 10% of steps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Pre-training schedule (Appendix A.2)</text><rect class="box-1" x="60.0" y="60.0" width="576.0" height="46.0" rx="8"/><text class="t-note" x="348.0" y="80.0" text-anchor="middle">sequences of 128 tokens</text><text class="t-tick" x="348.0" y="97.0" text-anchor="middle">900,000 steps (90%)</text><rect class="box-2" x="636.0" y="60.0" width="64.0" height="46.0" rx="8"/><text class="t-note" x="668.0" y="80.0" text-anchor="middle">512</text><text class="t-tick" x="668.0" y="97.0" text-anchor="middle">100,000</text><text class="t-tick" x="60.0" y="126.0" text-anchor="middle">0k</text><text class="t-tick" x="220.0" y="126.0" text-anchor="middle">250k</text><text class="t-tick" x="380.0" y="126.0" text-anchor="middle">500k</text><text class="t-tick" x="540.0" y="126.0" text-anchor="middle">750k</text><text class="t-tick" x="700.0" y="126.0" text-anchor="middle">1,000k</text><text class="t-muted" x="380.0" y="144.0" text-anchor="middle">training step</text><text class="t-title" x="20.0" y="190.0" text-anchor="start">Which position embeddings get trained</text><text class="t-tick" x="54.0" y="222.0" text-anchor="end">0-127</text><rect class="box-3" x="60.0" y="208.0" width="640.0" height="22.0" rx="5"/><text class="t-tick" x="380.0" y="224.0" text-anchor="middle">trained the whole time</text><text class="t-tick" x="54.0" y="254.0" text-anchor="end">128-511</text><rect class="box-ghost" x="60.0" y="240.0" width="576.0" height="22.0" rx="5"/><text class="t-muted" x="348.0" y="256.0" text-anchor="middle">never used yet: no training signal</text><rect class="box-3" x="636.0" y="240.0" width="64.0" height="22.0" rx="5"/><text class="t-muted" x="20.0" y="290.0" text-anchor="start">The paper's reason for the last phase: "to learn the positional embeddings" of positions 128 to 511.</text></svg><figcaption>The pre-training schedule of Appendix A.2. Steps 0 to 900,000 use sequences of 128 tokens; the last 100,000 steps use 512. Position embeddings 0 to 127 are trained the whole time; positions 128 to 511 only get a training signal in the last 10%.</figcaption></figure>

> [!TIP] Try it yourself
> What is the learning rate of the released code at step 5,000, and at step 500,000?

<details><summary>The answer</summary>

Step 5,000 is in the warmup: $$10^{-4} \times 5{,}000 / 10{,}000 = 5 \times 10^{-5}$$. Step 500,000 is in the decay: $$10^{-4} \times (1 - 0.5) = 5 \times 10^{-5}$$. The two are equal: once on the way up, once on the way down.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Data**: 800 million words from books and 2,500 million from Wikipedia, as whole documents. Shuffled sentences have no true next sentence.
> - **Run**: 256 texts in a batch, 1,000,000 steps, Adam at $$10^{-4}$$ with 10,000 steps of warmup, then a straight fall to 0.
> - The loss is a plain **sum**: 2.1302 for the blanks plus 0.0001 for the next sentence, in our batch.
> - 90% of the steps used 128 tokens, and the last 10% used 512. The far positions are trained only at the end.
> - It took 4 days, on 16 TPU chips for BERT-base and on 64 for BERT-large.

## Check yourself

<details><summary>A text that is 4 times longer has 16 times as many attention scores. Is the whole work 16 times larger?</summary>

No. At these lengths, most of the work is in the matrices, which grow like the length. The whole work grows 4.32 times, and the work per token 1.08 times.

</details>

<details><summary>Why is "about 40 epochs" only a rough number?</summary>

It divides tokens by words, and it takes 512 tokens for every step. Most steps used 128.

</details>

<details><summary>Why does the learning rate start at 0?</summary>

Large updates on random weights can break the model. The rate rises slowly during the first 10,000 steps.

</details>

The expensive part is over. Next: [how does one trained BERT become many tools?](part-4-fine-tuning-and-results.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part3_schedule.py    # the batch, the learning rate, GELU, the cost of attention
```

<figure><img src="/img/papers/bert/part3-schedule-run.png" alt="Terminal output of bert_part3_schedule.py: batch and epoch arithmetic, the learning rate at several steps, GELU and ReLU values and the attention cost ratio" loading="lazy" /><figcaption>The real output of bert_part3_schedule.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [BooksCorpus](https://arxiv.org/abs/1506.06724) · [Billion Word Benchmark](https://arxiv.org/abs/1312.3005) · [the optimizer of BERT](https://github.com/google-research/bert/blob/master/optimization.py) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

---
title: "From Attention to Pre-training"
label: "Background 2"
order: 2
description: "How one vector for a whole sentence became attention, attention became the Transformer, and three models of 2018 learned from plain text first. BERT stands where these roads meet."
covers: "From seq2seq to BERT"
date: 2026-10-21
tags: [bert, nlp, history, word2vec, transformers, pre-training]
---

An interpreter listens to a speech of one minute and then repeats it in French, from memory. With five words this is easy. With a hundred, something gets lost. It would help to look back at the notes for each French word.

A translation network of 2014 had the same trouble. The cure was called **attention**, and it changed everything after it. This page follows the road from there to BERT. Why did attention replace memory, and why did models begin to read plain text before they learned a task?

## Step 4: from one vector to attention (seq2seq)

In 2014 the LSTM was used for translation, and the way it was used set up the next big idea.

> [!PAPER] Sutskever et al. (2014), Sequence to Sequence Learning with Neural Networks · Abstract · page 1
> [![The seq2seq abstract, with multilayered Long Short-Term Memory, a vector of a fixed dimensionality, and decode the target sequence from the vector highlighted](/img/papers/bert/pb-seq2seq.png)](/img/papers/bert/pb-seq2seq.png)
>
> **What it says:** a "multilayered Long Short-Term Memory" reads the input sentence into "a vector of a fixed dimensionality", and another deep LSTM then "decode[s] the target sequence from the vector".
>
> **What it means:**
>
> One LSTM, the **encoder**, reads the English sentence and ends with one hidden state. A second LSTM, the **decoder**, starts from that state and writes the French sentence word by word. The whole meaning of the input must fit into that one vector.
>
> This design, **sequence to sequence** or seq2seq, worked surprisingly well. But think about what it asks. A sentence of 5 words and a sentence of 50 words must both be squeezed into the same 8,000 numbers.

> [!DEFINITION] Encoder and decoder
> An **encoder** reads an input and turns it into vectors. A **decoder** produces an output, one token at a time, from those vectors. BERT is an encoder only; GPT is a decoder only; translation models use both.

> [!PAPER] Bahdanau et al. (2014), Neural Machine Translation by Jointly Learning to Align and Translate · Abstract · page 1
> [![The abstract, with fixed-length vector is a bottleneck, (soft-)search and relevant to predicting a target word highlighted](/img/papers/bert/pb-bahdanau.png)](/img/papers/bert/pb-bahdanau.png)
>
> **What it says:** the authors "conjecture that the use of a fixed-length vector is a bottleneck". They let the model "(soft-)search" for the parts of the source sentence that are "relevant to predicting a target word".
>
> **What it means:**
>
> Instead of one vector for the whole sentence, keep the hidden state of every input word. When the decoder writes a word, it looks back over all of them and decides which ones matter right now. To write "chat", it looks mostly at "cat". To write the verb, it looks at the verb.
>
> "Soft" means that the model does not pick one word. It gives every input word a weight between 0 and 1, and the weights add up to 1. This is the first form of **attention**, the idea at the heart of BERT.

> [!PAPER] Bahdanau et al. (2014), Neural Machine Translation by Jointly Learning to Align and Translate · §3.1 · page 3
> [![Equations 5 and 6: the context vector is a weighted sum of the annotations, and the weights are a softmax, with weighted sum of these annotations highlighted](/img/papers/bert/pb-bahdanau-eq.png)](/img/papers/bert/pb-bahdanau-eq.png)
>
> **What it says:** the context vector $$c_i$$ is "a weighted sum of these annotations" $$h_j$$ (Eq. 5). The weight $$\alpha_{ij}$$ of each annotation is a softmax over scores $$e_{ij}$$ (Eq. 6).
>
> **What it means:**
>
> "Annotation" is the paper's word for the hidden state of each input word. The score $$e_{ij}$$ says how well input word $$j$$ fits the output word $$i$$ being written. The softmax turns the scores into weights. The context vector is the mix of input states with those weights, made fresh for every output word.

$$
c_i = \sum_{j=1}^{T_x} \alpha_{ij} h_j, \qquad \alpha_{ij} = \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})}
$$

A tiny example. Three input words have scores 2, 0 and 0 for the current output word. Then $$e^2 = 7.39$$ and $$e^0 = 1$$, so the weights are $$7.39 / 9.39 = 0.79$$, then $$0.11$$ and $$0.11$$. The context vector is 79% the first word's state. Change the output word, and the scores and weights change with it.

> [!DEFINITION] Softmax
> A function that turns a list of scores into weights that are positive and add up to 1: $$\text{softmax}(z)_i = e^{z_i} / \sum_k e^{z_k}$$. The largest score gets the largest weight.

## Step 5: attention only (the Transformer)

By 2017, most of the best translation models were RNNs with attention on top. The RNN still read the words one at a time, so training could not use the full parallel power of a GPU.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §1 · page 2
> [![The passage on recurrent models, with inherently sequential nature precludes parallelization and The fundamental constraint of sequential computation, however, remains highlighted](/img/papers/bert/pb-transformer.png)](/img/papers/bert/pb-transformer.png)
>
> **What it says:** recurrent models compute $$h_t$$ from $$h_{t-1}$$. This "inherently sequential nature precludes parallelization" within each example. "The fundamental constraint of sequential computation, however, remains."
>
> **What it means:**
>
> To compute the state of word 100, an RNN must first compute words 1 to 99. A GPU with thousands of cores has to wait for each step. Attention has no such chain. Every word can look at every other word in one step.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Abstract · page 1
> [![The abstract, with based solely on attention mechanisms, dispensing with recurrence and convolutions and more parallelizable highlighted](/img/papers/bert/pb-transformer-abs.png)](/img/papers/bert/pb-transformer-abs.png)
>
> **What it says:** the Transformer is "based solely on attention mechanisms, dispensing with recurrence and convolutions" entirely. It is "more parallelizable" and trains in less time.
>
> **What it means:**
>
> The authors removed the RNN and kept only attention, applied between the words of the same sentence (**self-attention**). Each word gets a query, a key and a value vector. Its new vector is a softmax-weighted mix of the values of all words, with weights from how well its query matches their keys.

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_k}}\right) V
$$

This is Bahdanau's weighted sum again, done for all words at once with matrices. $$Q$$, $$K$$ and $$V$$ hold the queries, keys and values of all words as rows, and $$d_k$$ is the length of a key. Dividing by $$\sqrt{d_k}$$ keeps the scores in a range where the softmax still learns. The [Transformer series](/papers/transformer/) works through it in full; here we need only the idea that every word reads every other word in one step.

The Transformer had two halves for translation, an encoder and a decoder. The next year, two groups took one half each. GPT took the decoder. BERT took the encoder.

## Step 6: pre-training arrives (2018)

All the models so far were trained for one task at a time, from scratch or from word vectors. In 2018, three papers showed a better way: train a language model on lots of plain text first, then reuse it.

> [!DEFINITION] Pre-training and fine-tuning
> **Pre-training** trains a model on a general task, such as predicting words, using a huge amount of unlabelled text. **Fine-tuning** then trains the same model a little more on a small labelled data set for one task.

> [!PAPER] Howard and Ruder (2018), Universal Language Model Fine-tuning for Text Classification · Abstract · page 1
> [![The ULMFiT abstract, with Fine-tuning (ULMFiT), any task in NLP and fine-tuning a language model highlighted](/img/papers/bert/pb-ulmfit.png)](/img/papers/bert/pb-ulmfit.png)
>
> **What it says:** "Universal Language Model Fine-tuning (ULMFiT)" is a transfer learning method for "any task in NLP", with techniques for "fine-tuning a language model".
>
> **What it means:**
>
> Computer vision had done this for years: train a network on millions of photos, then fine-tune it to spot tumours or tell cats from dogs. ULMFiT did the same for text. It trained an LSTM language model on Wikipedia, then fine-tuned the whole model, layer by layer, for each classification task. On film reviews, 100 labelled examples were as good as training from scratch on 10 times more data. With 50,000 unlabelled reviews added, they were as good as 100 times more.

> [!PAPER] Peters et al. (2018), Deep Contextualized Word Representations · §1 · page 1
> [![The ELMo introduction, with each token is assigned a representation that is a function of the entire input, bidirectional LSTM and language model (LM) objective highlighted](/img/papers/bert/pb-elmo.png)](/img/papers/bert/pb-elmo.png)
> [![The rest of the sentence, naming the representations ELMo](/img/papers/bert/pb-elmo-2.png)](/img/papers/bert/pb-elmo-2.png)
>
> **What it says:** unlike word type embeddings, "each token is assigned a representation that is a function of the entire input" sentence. The vectors come from a "bidirectional LSTM" trained with a "language model (LM) objective". The name is ELMo: Embeddings from Language Models.
>
> **What it means:**
>
> This is the end of one vector per word. ELMo trains two LSTM language models, one reading left to right and one right to left. To get the vector of "bank" in a sentence, it runs both and joins their states. The river bank and the money bank now get different vectors.
>
> Note the detail that BERT attacks later. The two directions are trained separately and only joined at the end. Neither LSTM sees both sides of a word while it learns.

> [!PAPER] Peters et al. (2018), Deep Contextualized Word Representations · §3.2 · page 3
> [![Equation 1 of ELMo, a task specific weighting of all biLM layers, with that phrase highlighted](/img/papers/bert/pb-elmo-eq.png)](/img/papers/bert/pb-elmo-eq.png)
>
> **What it says:** a downstream task uses a "task specific weighting of all biLM layers" (Eq. 1): a weighted sum of the layer states, with softmax weights $$s_j$$ and a scale $$\gamma$$.
>
> **What it means:**
>
> Each layer of the model knows different things. Lower layers know more about grammar; higher layers more about meaning. ELMo lets each task learn its own mix of layers. The ELMo model itself stays frozen; only the mixing weights and the task's own model are trained.

$$
\text{ELMo}_k^{task} = \gamma^{task} \sum_{j=0}^{L} s_j^{task} \, h_{k,j}^{LM}
$$

Read it this way. $$k$$ is the position of the token. $$h_{k,j}^{LM}$$ is the state of token $$k$$ in layer $$j$$ of the two-way language model; layer 0 is the plain word vector. The weights $$s_j$$ come from a softmax, so they add up to 1. $$\gamma$$ scales the whole vector. With two LSTM layers, $$L = 2$$, and a task might learn weights such as 0.2, 0.3 and 0.5 for layers 0, 1 and 2.

> [!PAPER] Radford et al. (2018), Improving Language Understanding by Generative Pre-Training · Abstract · page 1
> [![The GPT abstract, with generative pre-training of a language model, on a diverse corpus of unlabeled text and discriminative fine-tuning highlighted](/img/papers/bert/pb-gpt1.png)](/img/papers/bert/pb-gpt1.png)
>
> **What it says:** large gains come from "generative pre-training of a language model on a diverse corpus of unlabeled text", followed by "discriminative fine-tuning" on each task.
>
> **What it means:**
>
> GPT, the first of OpenAI's series, put the two new ideas together: a Transformer instead of an LSTM, and pre-training plus fine-tuning as in ULMFiT. It used the decoder half of the Transformer and trained it to predict the next word on a corpus of books. Then it fine-tuned the whole model for each task, with the input reformatted into one sequence of text.

> [!PAPER] Radford et al. (2018), Improving Language Understanding by Generative Pre-Training · §3.1 · page 3
> [![Equation 1 of GPT, the language modeling objective L1, with standard language modeling objective highlighted](/img/papers/bert/pb-gpt1-eq.png)](/img/papers/bert/pb-gpt1-eq.png)
>
> **What it says:** GPT uses "a standard language modeling objective": maximise $$L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \ldots, u_{i-1}; \Theta)$$.
>
> **What it means:**
>
> This is the [bigram model](background-before-and-after-bert.md#step-1-counting-words-n-grams), grown up. The probability of each token still depends only on the tokens before it, but now on up to $$k$$ of them. A 12-layer Transformer replaces the table of counts. The left-to-right direction is the same. That is the one thing BERT changes.

GPT's fine-tuning goal adds the language model goal as a helper, with a weight $$\lambda$$:

$$
L_3(\mathcal{C}) = L_2(\mathcal{C}) + \lambda \cdot L_1(\mathcal{C})
$$

All three are log probabilities, so training makes them **large**. With a minus sign they become losses. $$L_2$$ is the log probability of the right label. $$L_1$$ is the next-word goal on the same task text. The paper reports that this helper improved the results on new data and made training faster.

To compare all these models, the field needed one test. It arrived in the same year.

> [!PAPER] Wang et al. (2018), GLUE: A Multi-Task Benchmark and Analysis Platform · Abstract · page 1
> [![The GLUE abstract, with must be able to process language in a way, not exclusive to a single task and General Language Understanding Evaluation highlighted](/img/papers/bert/pb-glue.png)](/img/papers/bert/pb-glue.png)
>
> **What it says:** a useful language system "must be able to process language in a way that is not exclusive to a single task". The authors introduce the "General Language Understanding Evaluation" (GLUE) benchmark, a set of existing tasks.
>
> **What it means:**
>
> GLUE has nine tasks: grammar checks, sentiment, paraphrase detection, sentence similarity, and four kinds of "does sentence A imply sentence B?". The GLUE score is the average over all of them. A model that does well on one task but badly on the others gets a middling score. GLUE rewards general understanding, which is exactly what pre-training promised.

> [!DEFINITION] Benchmark
> A fixed set of test tasks with a public scoreboard (a leaderboard), so that different models can be compared on exactly the same questions.

## BERT: the meeting point

In October 2018, BERT joined the pieces. From word2vec it took the idea that vectors learned from plain text carry meaning. From ELMo it took vectors that depend on the whole sentence. From GPT it took the Transformer and pre-training with fine-tuning. Its own new step was to train a Transformer encoder that sees both sides of every word at once, in every layer.

A left-to-right model cannot simply look right too: each word would then see the very word it must predict. BERT's fix is the **masked language model**. It hides 15% of the tokens and asks the model to fill them in:

$$
\mathcal{L}_{\text{MLM}} = -\sum_{i \in M} \log P\left(x_i \mid x_{\setminus M}\right)
$$

Read it this way. $$M$$ is the set of masked positions. $$x_{\setminus M}$$ is the sentence with those positions hidden. For each hidden position $$i$$, the model gives a probability to the real token $$x_i$$, using every visible token on both sides. The loss is the sum of the negative log probabilities.

[Pre-training](part-3-pre-training.md) works through it on the real model. [The 80/10/10 rule](bert-the-80-10-10-rule.md) says what replaces a masked token.

The result was a jump. On the GLUE leaderboard, GPT had a score of 72.8. BERT-large reached 80.5, a gain of 7.7 points in four months.

Does BERT really give each use of a word its own vector? We ran the released BERT-base on four sentences with "bank". In the input table, "bank" has one vector, as in word2vec. After the twelve layers, each "bank" has its own:

```text
== 4. One vector per word (word2vec, BERT input table) against one vector per use (BERT last layer)
word2vec: "bank" has one vector for every sentence; its neighbours are waterway, loyalsock, plunketts, susquehanna
BERT input table: cosine of "bank" in sentence 1 and sentence 2: 1.000
BERT last layer, cosine similarity of "bank" between sentences:
  'he sat on the bank of the river.'           vs 'she put her money in the bank.'             0.485
  'he sat on the bank of the river.'           vs 'the bank approved my loan.'                 0.400
  'he sat on the bank of the river.'           vs 'we walked along the bank of the stream.'    0.899
  'she put her money in the bank.'             vs 'the bank approved my loan.'                 0.787
  'she put her money in the bank.'             vs 'we walked along the bank of the stream.'    0.487
  'the bank approved my loan.'                 vs 'we walked along the bank of the stream.'    0.431
```

<figure class="fig"><svg viewBox="0 0 720 388" role="img" aria-label="A four by four grid of cosine similarities. River and stream: 0.899. Money and loan: 0.787. Across the two meanings: 0.400 to 0.487."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="322.0" y="58.0" text-anchor="middle">"bank" in BERT's last layer: cosine similarity</text><text class="t-tick" x="202.0" y="102.0" text-anchor="end">bank of the river</text><g class="mark"><title>bank of the river → river: 1.00</title><rect class="cell" x="211.0" y="71.0" width="54.0" height="54.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="238.0" y="102.0" text-anchor="middle">1.00</text><g class="mark"><title>bank of the river → money: 0.49</title><rect class="cell" x="267.0" y="71.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.485"/></g><text class="t-cell" x="294.0" y="102.0" text-anchor="middle">0.49</text><g class="mark"><title>bank of the river → loan: 0.40</title><rect class="cell" x="323.0" y="71.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.400"/></g><text class="t-cell" x="350.0" y="102.0" text-anchor="middle">0.40</text><g class="mark"><title>bank of the river → stream: 0.90</title><rect class="cell" x="379.0" y="71.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.899"/></g><text class="t-cell on" x="406.0" y="102.0" text-anchor="middle">0.90</text><text class="t-tick" x="202.0" y="158.0" text-anchor="end">money in the bank</text><g class="mark"><title>money in the bank → river: 0.49</title><rect class="cell" x="211.0" y="127.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.485"/></g><text class="t-cell" x="238.0" y="158.0" text-anchor="middle">0.49</text><g class="mark"><title>money in the bank → money: 1.00</title><rect class="cell" x="267.0" y="127.0" width="54.0" height="54.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="294.0" y="158.0" text-anchor="middle">1.00</text><g class="mark"><title>money in the bank → loan: 0.79</title><rect class="cell" x="323.0" y="127.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.787"/></g><text class="t-cell on" x="350.0" y="158.0" text-anchor="middle">0.79</text><g class="mark"><title>money in the bank → stream: 0.49</title><rect class="cell" x="379.0" y="127.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.487"/></g><text class="t-cell" x="406.0" y="158.0" text-anchor="middle">0.49</text><text class="t-tick" x="202.0" y="214.0" text-anchor="end">bank approved my loan</text><g class="mark"><title>bank approved my loan → river: 0.40</title><rect class="cell" x="211.0" y="183.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.400"/></g><text class="t-cell" x="238.0" y="214.0" text-anchor="middle">0.40</text><g class="mark"><title>bank approved my loan → money: 0.79</title><rect class="cell" x="267.0" y="183.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.787"/></g><text class="t-cell on" x="294.0" y="214.0" text-anchor="middle">0.79</text><g class="mark"><title>bank approved my loan → loan: 1.00</title><rect class="cell" x="323.0" y="183.0" width="54.0" height="54.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="350.0" y="214.0" text-anchor="middle">1.00</text><g class="mark"><title>bank approved my loan → stream: 0.43</title><rect class="cell" x="379.0" y="183.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.431"/></g><text class="t-cell" x="406.0" y="214.0" text-anchor="middle">0.43</text><text class="t-tick" x="202.0" y="270.0" text-anchor="end">bank of the stream</text><g class="mark"><title>bank of the stream → river: 0.90</title><rect class="cell" x="211.0" y="239.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.899"/></g><text class="t-cell on" x="238.0" y="270.0" text-anchor="middle">0.90</text><g class="mark"><title>bank of the stream → money: 0.49</title><rect class="cell" x="267.0" y="239.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.487"/></g><text class="t-cell" x="294.0" y="270.0" text-anchor="middle">0.49</text><g class="mark"><title>bank of the stream → loan: 0.43</title><rect class="cell" x="323.0" y="239.0" width="54.0" height="54.0" rx="2" style="fill-opacity:0.431"/></g><text class="t-cell" x="350.0" y="270.0" text-anchor="middle">0.43</text><g class="mark"><title>bank of the stream → stream: 1.00</title><rect class="cell" x="379.0" y="239.0" width="54.0" height="54.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="406.0" y="270.0" text-anchor="middle">1.00</text><text class="t-tick" x="238.0" y="304.0" text-anchor="end" transform="rotate(-50 238.0 304.0)">river</text><text class="t-tick" x="294.0" y="304.0" text-anchor="end" transform="rotate(-50 294.0 304.0)">money</text><text class="t-tick" x="350.0" y="304.0" text-anchor="end" transform="rotate(-50 350.0 304.0)">loan</text><text class="t-tick" x="406.0" y="304.0" text-anchor="end" transform="rotate(-50 406.0 304.0)">stream</text><text class="t-tick" x="20.0" y="372.0" text-anchor="start">In the input table (and in word2vec) all four cells are 1.000: one vector for every use.</text></svg><figcaption>Our run with BERT-base. The two river banks are close (0.899) and the two money banks are close (0.787). Across the two meanings the similarity drops to 0.40 to 0.49.</figcaption></figure>

The river bank and the stream bank have a similarity of 0.899, though, apart from "the" and "of", the sentences share no other words. The two money banks have 0.787. Across the two meanings, the similarity falls to between 0.400 and 0.487. BERT sorted the four uses by meaning without being told that "bank" has two meanings. That solves the problem of [one vector per word](background-before-and-after-bert.md#step-2-words-as-vectors-word2vec).

> [!TIP] Try it yourself
> The scores for three input words are 1, 1 and 0. What are the weights of attention?

<details><summary>The answer</summary>

$$e^1 = 2.718$$ and $$e^0 = 1$$. The sum is $$6.437$$. So the weights are $$0.422$$, $$0.422$$ and $$0.155$$. They add up to 1, apart from rounding.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Attention** mixes all input states with weights from a softmax, new for each output word.
> - The **Transformer** keeps only attention. Every word reads every other word in one step.
> - **ULMFiT, ELMo and GPT** learned from plain text first, in 2018. Each of them read in one direction at a time.
> - **BERT** took the encoder and let each word see both sides, by hiding 15% of the tokens.
> - In our run, two river banks have a similarity of 0.899, and a river bank and a money bank 0.400 to 0.487.

## Check yourself

<details><summary>What does "soft" mean in soft search?</summary>

The model does not choose one word. It gives each word a weight, and the weights add up to 1.

</details>

<details><summary>Which half of the Transformer did GPT take, and which BERT?</summary>

GPT took the decoder, which sees only the left side. BERT took the encoder, which sees both sides.

</details>

<details><summary>What does ELMo train for a new task, and what stays frozen?</summary>

It trains the weights of the layers, the scale and the model for the task. The language model itself stays frozen.

</details>

BERT was out. What happened to the scores after that? Next: [the curve since 2018](bert-the-curve-since-2018.md).

The similarities of "bank" come from [`bert_partb.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_partb.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [seq2seq](https://arxiv.org/abs/1409.3215) · [Attention](https://arxiv.org/abs/1409.0473) · [Transformer](https://arxiv.org/abs/1706.03762) · [ULMFiT](https://arxiv.org/abs/1801.06146) · [ELMo](https://arxiv.org/abs/1802.05365) · [GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [GLUE](https://arxiv.org/abs/1804.07461) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)


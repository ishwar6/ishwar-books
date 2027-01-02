---
title: "The Big Idea: What BERT Is"
description: "The title and the abstract of the BERT paper, line by line: what pre-training and fine-tuning are, what each word of the name means, which weights move, and what the four headline scores say."
part: 1
covers: "Title, Abstract"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

A company gets 10,000 support emails a day and wants to sort them: billing, bug report, or feature request. It has a few thousand sorted examples. That is far too little text to teach a model English. So where does the English come from?

In October 2018, four researchers at Google answered with a model called **BERT**. Learn the language once, from plain text that nobody has labelled. Then teach each job with a few examples. This recipe set new best results on eleven language tasks at once. A year later, Google wrote that BERT helps its search engine with about one in ten English searches in the US.

This page reads the title and the abstract, and answers one question: what is BERT? The teal boxes show the exact lines of the paper, from its second arXiv version (May 2019).

## The title {§Title}

> [!PAPER] · Title
> [![The title of the BERT paper: BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding, by Jacob Devlin, Ming-Wei Chang, Kenton Lee and Kristina Toutanova, Google AI Language](/img/papers/bert/p1-title.png)](/img/papers/bert/p1-title.png)
>
> **What it says:** "BERT: Pre-training of Deep **Bidirectional Transformers** for Language Understanding."
>
> **What it means:**
>
> A good title works like the label on a tin: it lists what is inside. Here every word of the title is one idea of the paper. If you understand the title, you understand the paper.
>
> The words also follow the order of the work, though the authors do not say so. First comes a long training on ordinary text. The model is a deep stack that reads both ways. The goal is to read and decide, not to write.
>
> The paper was posted to arXiv in October 2018. It was published at NAACL 2019, a major conference on language technology.

Let us take the title apart, one word at a time.

- **Pre-training.** First, train a model on a huge pile of ordinary text, before it ever sees the real task. This is the expensive part, and it is done once.
- **Deep.** The model is a tall stack of layers (12 or 24 of them). Each layer refines what the layer below understood.
- **Bidirectional.** Every word looks at the words on its **left and** on its **right**. This is the key idea of the paper.
- **Transformers.** The kind of neural network used. It was introduced in 2017 in the paper *Attention Is All You Need*.
- **Language Understanding.** The goal: tasks where a model must understand text: classify it, answer questions about it, find names in it. It is not about writing new text.

> [!DEFINITION] Neural network and model
> A **neural network** is a program made of many simple maths steps whose numbers (called **weights** or **parameters**) are learned from examples. A **model** is one such network with its learned weights. BERT is a model with about 110 million weights in its smaller version.

> [!DEFINITION] Transformer
> A neural network design built around **attention**: every word computes how much it should look at every other word. Then it mixes in information from those words. If attention is new to you, the [attention series](/writings/attention-1-self-attention/) explains it from zero. For this paper you only need the idea: words look at other words.

> [!DEFINITION] Pre-training
> Training a model on a large amount of general text first, so it learns how language works. The model is later adapted to a specific job. It is like a student who reads thousands of books before taking any particular exam.

## What BERT is {§Abstract}

> [!PAPER] · Abstract
> [![The first half of the BERT abstract, with three highlights: Bidirectional Encoder Representations from Transformers; jointly conditioning on both left and right context in all layers; one additional output layer](/img/papers/bert/p1-abstract-what.png)](/img/papers/bert/p1-abstract-what.png)
>
> **What it says:** BERT stands for **B**idirectional **E**ncoder **R**epresentations from **T**ransformers. It is pre-trained on "unlabeled text by jointly conditioning on both left and right context in all layers". Afterwards it can be fine-tuned "with just one additional output layer" for many tasks, such as question answering.
>
> **What it means:**
>
> Think of a medical student. First come years of general study, then a short training in one field. BERT works the same way: one long general training on ordinary text, then a short training for each task.
>
> Each phrase carries one part of the plan. "Unlabeled text" means nobody has to write answers, so the supply of training text is almost unlimited. "Both left and right context in all layers" means each word takes its meaning from both sides, at every level. "Just one additional output layer" means the same model serves many tasks, with almost nothing new on top.
>
> So these three sentences are the whole recipe. Learn from plain text, look both ways, then add one small layer per task.

The name has four parts. You already know **bidirectional** and **transformers** from the title. The two new words are **encoder** and **representations**.

> [!DEFINITION] Representation (embedding)
> A list of numbers that stands for a piece of text. A model turns each word into such a list, for example 768 numbers. Words with similar meanings in similar contexts get similar lists. "Representation", "embedding" and "vector" are used almost interchangeably in this paper.

> [!DEFINITION] Encoder
> The part of a Transformer that **reads** text and turns every word into a representation. (The other part, a **decoder**, writes text one word at a time.) BERT is only an encoder: it understands, it does not write.

### Three claims of the abstract

The abstract makes three claims about the method. Let us translate each one.

**1. "Pre-train deep bidirectional representations from unlabeled text."** BERT learns from text that nobody has labelled: Wikipedia and a collection of books. Nobody had to mark which sentences are happy or sad. Labelled data is expensive. Plain text is almost free, and there is a lot of it.

> [!DEFINITION] Labeled and unlabeled data
> **Labeled** data has the right answer attached by a person, like a movie review marked "positive". **Unlabeled** data is just text, with no answers attached.

How can a model learn anything from text that has no answers attached? The trick is to make the answers out of the text itself. Hide a piece of the text, and the hidden piece *is* the answer.

{{FIG:p1_selfsup|Where the "labels" come from when nobody labels anything. A language model like GPT uses each next word as the answer for the words before it. BERT's masked language model hides a word in the middle and uses it as the answer, with both sides as input. Either way, every sentence ever written becomes training data.}}

> [!DEFINITION] Self-supervised learning
> Learning from data whose labels are made automatically from the data itself, for example by hiding a word and asking for it back. The BERT paper calls this "unsupervised" (no person supervises it). Today it is usually called **self-supervised**.

**2. "Jointly conditioning on both left and right context in all layers."** To build the representation of a word, BERT uses the words before it *and* the words after it. It does so at every layer, not just at the end. "Conditioning on" simply means "using as input".

**3. "Fine-tuned with just one additional output layer."** After pre-training, you take BERT, put one small new layer on top, and keep training the whole thing a little on your task. The same pre-trained BERT can become a sentiment classifier, a question-answering system or a name finder.

> [!DEFINITION] Fine-tuning
> Taking a pre-trained model and training it a bit more on a specific task with labeled examples. All the weights move a little; nothing starts from zero except the small new layer. It is much cheaper than pre-training: minutes or hours instead of days.

{{FIG:p1_two_steps|The whole BERT recipe. Pre-train once on unlabeled text (the expensive step). Then, for every task, start from a copy of the pre-trained model, add one small output layer, and fine-tune.}}

**Use case.** This is the answer for the company with the support emails. It does not need to teach a model English. It starts from pre-trained BERT and fine-tunes it on a few thousand labelled emails.

### What exactly gets trained when you fine-tune?

This is a common point of confusion, so it is worth stating carefully. The paper is explicit in its Section 3: "all of the parameters are fine-tuned". During fine-tuning, **every one of BERT's roughly 110 million weights keeps learning**. The small new output layer trains with them. It is the only part that starts from random numbers.

{{FIG:p1_what_updates|Three ways to reuse a pre-trained model. Left, feature-based (ELMo-style): the pre-trained layers are frozen and a separate task model is trained from zero. Middle, a common misreading of BERT: freeze everything and train only a new top layer. Right, what BERT actually does: all layers keep training, a little, together with the new layer.}}

> [!WARNING] A common misreading
> "Fine-tuning BERT means freezing it and training only the last layer" is **not** what the paper does. Freezing BERT and training something on top is the *feature-based* approach, which the paper tests separately in Section 5.3 ([frozen features](bert-frozen-features.md)). In fine-tuning, all weights move, but only a little, because training is short and the learning rate is small.

Computer vision had shown how well this works, as the paper says in its related work. Train a big network once on ImageNet, a large collection of labelled photos. Then reuse it for many smaller tasks. BERT and a few earlier models, such as GPT, do the same with text. Their first stage needs no labels at all.

{{FIG:p1_transfer|Transfer learning in two fields. Vision: pre-train on ImageNet's labelled photos, then fine-tune for a narrow task such as reading chest X-rays. Language: pre-train BERT on unlabeled Wikipedia and books, then fine-tune for a narrow task such as routing support emails.}}

> [!DEFINITION] Transfer learning
> Reusing what a model learned on one task (usually a big, general one) to do better on another task (usually a small, specific one). Pre-training followed by fine-tuning is transfer learning.

### Why an "understanding" model, when GPT-style models can write?

A fair question today: chat models write fluent text, so why read a paper about a model that does not write? Because writing is only one job. Many everyday language jobs are about **reading and deciding**. Is this review positive, and where are the names in this contract? Images have the same split: making a new picture is one job, and recognising what is in a photo is another.

{{FIG:p1_understand_gen|Two families of jobs. Understanding: read the whole input, then output a label, a span or a tag per word (BERT's home ground). Generation: write new text one word at a time (GPT's home ground). The same split exists for images.}}

For understanding jobs, a model that sees the whole input at once is a natural fit, and it can be small and fast. That is why BERT-style models still run inside many search, classification and retrieval systems ([BERT today](bert-todays-encoders.md) shows where).

## The results in the abstract {§Abstract}

> [!PAPER] · Abstract
> [![The second paragraph of the BERT abstract: new state-of-the-art results on eleven tasks, GLUE score 80.5 percent, MultiNLI accuracy 86.7 percent, SQuAD v1.1 Test F1 93.2 and SQuAD v2.0 Test F1 83.1](/img/papers/bert/p1-abstract-results.png)](/img/papers/bert/p1-abstract-results.png)
>
> **What it says:** BERT is "conceptually simple and empirically powerful". It sets new best results on eleven tasks, and the abstract lists four of them with how much it improved.
>
> **What it means:**
>
> Think of the world record in the 100 metres. It usually falls by a few hundredths of a second. A runner who takes off half a second at once changes the sport, not only the record.
>
> The GLUE score moved by 7.7 points at once. That is a large step for one paper.
>
> The two adjectives make two separate claims. "Conceptually simple" fits, because there is no new kind of layer: the gains come from how the model is trained. "Empirically powerful" means the measured results, and eleven tasks show that one recipe works on very different jobs.

> [!DEFINITION] State of the art (SOTA)
> The best result anyone has published so far on a task. "New state of the art" means "better than every earlier system".

> [!DEFINITION] Benchmark
> A fixed, public test that everyone uses, so results can be compared fairly. A model is given the test questions, and its answers are scored.

Here are the four results from the abstract:

| Benchmark | What it tests | BERT's score | Improvement |
|---|---|---|---|
| GLUE | nine sentence-understanding tasks, averaged | 80.5 | +7.7 points |
| MultiNLI | does sentence B follow from sentence A? | 86.7% accuracy | +4.6 points |
| SQuAD v1.1 | find the answer to a question in a paragraph | 93.2 Test F1 | +1.5 points |
| SQuAD v2.0 | the same, but some questions have no answer | 83.1 Test F1 | +5.1 points |

> [!DEFINITION] Accuracy and F1
> **Accuracy** is the share of answers that are exactly right. **F1** is a score between 0 and 100 that gives partial credit. For question answering, it measures how many words of the predicted answer overlap with the true answer. [The answer span](bert-finding-the-answer-span.md) computes it.

A note on the wording "7.7% point absolute improvement": the score went up by 7.7 **points**, here from 72.8 to 80.5. It did not go up by 7.7 percent of the old score. [Reading the GLUE table](bert-reading-the-glue-table.md) goes through the results.

> [!TIP] Try it yourself
> BERT puts 768 numbers on every token. You add one output layer that turns those 768 numbers into 3 scores: billing, bug report, feature request. How many new weights is that, with one bias per score? What share is it of 110 million?

<details><summary>The answer</summary>

$$768 \times 3 + 3 = 2{,}307$$ new weights. That is $$2{,}307 / 110{,}000{,}000 = 0.0021\%$$. Everything else starts from what BERT learned on plain text.

</details>

> [!TAKEAWAYS] Key takeaways
> - **BERT** means Bidirectional Encoder Representations from Transformers. It is a Transformer encoder that gives every word a list of numbers, built from its left and its right, in every layer.
> - **Two steps.** Pre-train once on plain text, which is expensive. Then fine-tune a copy for each task, with one small new layer.
> - The labels of pre-training are free: hide a word, and the hidden word is the answer.
> - In fine-tuning, **all** of the weights keep training, not only the new layer.
> - The results: new best scores on **eleven tasks**, with GLUE at **80.5** (+7.7 points) and SQuAD v1.1 at **93.2** Test F1.

## Check yourself

<details><summary>Nobody labelled the pre-training text. What does the model learn from?</summary>

From the text itself. A word is hidden, and the model must guess it. The hidden word is the right answer, so every sentence is training data.

</details>

<details><summary>BERT is an encoder. What can it not do well?</summary>

Write new text. It reads a whole input at once and turns it into representations. It does not produce a text one word at a time.

</details>

<details><summary>GLUE went from 72.8 to 80.5. Is that 7.7% better?</summary>

It is 7.7 **points** better. In percent of the old score it is $$7.7 / 72.8 = 10.6\%$$.

</details>

Next: models that read and were pre-trained existed before BERT. [What was wrong with reading in one direction?](bert-why-one-direction-is-not-enough.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Google on BERT in Search](https://blog.google/products/search/search-language-understanding-bert/) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-why-one-direction-is-not-enough
title: "Why One Direction Is Not Enough"
description: "The introduction of the BERT paper: two kinds of tasks, two ways to reuse a pre-trained model, the chain rule behind every language model, and a real test of GPT-2 and BERT on the same blanks."
covers: "§1"
-->

Read this and stop at the blank: "I went to the ____". A hospital? A shop? Now read on: "to deposit my paycheck". It is a bank, and the clue stood on the right.

In 2018, a leading pre-trained model, GPT, could not use that clue. It read from left to right only. Another, ELMo, read both ways, but with two separate readers. This page reads the introduction of the BERT paper and asks two questions. What did people do with pre-trained models before BERT? And how much does it cost to see only one side?

## Pre-training already worked, for two kinds of tasks {§1}

The first paragraph of the introduction sets the scene.

> [!PAPER] · §1
> [![The first paragraph of the introduction: language model pre-training has been shown to be effective for sentence-level tasks such as natural language inference and paraphrasing, and token-level tasks such as named entity recognition and question answering](/img/papers/bert/p1-intro-tasks.png)](/img/papers/bert/p1-intro-tasks.png)
>
> **What it says:** "Language model pre-training" already helps many tasks. These come in two kinds: **sentence-level tasks**, which look at whole sentences ("analyzing them holistically"), and **token-level tasks**, which need an answer for every single word ("fine-grained output at the token level").
>
> **What it means:**
>
> Think of a teacher who marks an essay. Sometimes the teacher gives one grade for the whole essay. Sometimes the teacher marks each wrong word, one by one. Sentence-level tasks are the first kind, and token-level tasks are the second kind.
>
> The two kinds need different things from a model. One grade needs a good summary of the whole text. A mark per word needs a good vector at every position, and each of those vectors must know its neighbours.
>
> BERT wants to be good at **both** kinds with the same model. Keep the two kinds in mind; the argument of the next paragraphs depends on them.

> [!DEFINITION] Token
> A small piece of text: usually a word, sometimes part of a word or a punctuation mark. Models read tokens, not letters. [From text to tokens](bert-how-text-becomes-tokens.md) shows how BERT cuts text.

The paper names four example tasks:

> [!DEFINITION] Natural language inference (NLI)
> Given two sentences, decide if the second one **follows from** the first (entailment), **contradicts** it, or is **neutral**. "A man is playing a guitar" → "A person is making music": entailment.

> [!DEFINITION] Paraphrasing
> Deciding whether two sentences mean the same thing, even with different words.

> [!DEFINITION] Named entity recognition (NER)
> Marking every word that is part of a name, and the kind of name: a person, a place, an organisation. The usual tags are **B-** (a name begins), **I-** (inside a name) and **O** (no name). So "Barack Obama" becomes B-PER I-PER.

> [!DEFINITION] Question answering (QA)
> Given a question and a paragraph, find the words in the paragraph that answer the question.

{{FIG:p1_tasks|Two kinds of tasks. A sentence-level task (here, natural language inference) gives one answer for the whole input. A token-level task (here, named entity recognition) gives an answer for every token.}}

{{FIG:p1_token_tasks|The two token-level tasks the paragraph names. Named entity recognition gives every word a tag: B-PER starts a person's name, I-PER continues it, B-LOC starts a place, O means "not a name". Question answering points at two positions in the passage: where the answer starts and where it ends.}}

## Two ways to reuse a pre-trained model {§1}

> [!PAPER] · §1
> [![The second paragraph of the introduction: there are two existing strategies, feature-based and fine-tuning. ELMo uses task-specific architectures that include the pre-trained representations as additional features. OpenAI GPT is trained by simply fine-tuning all pre-trained parameters. Both use unidirectional language models](/img/papers/bert/p1-intro-strategies.png)](/img/papers/bert/p1-intro-strategies.png)
>
> **What it says:** in 2018 there were two ways to use a pre-trained model. The **feature-based** approach (ELMo) feeds the pre-trained representations as extra inputs into a model built specially for each task. The **fine-tuning** approach (OpenAI GPT) adds very few new weights and fine-tunes "all pre-trained parameters". Both learn during pre-training with "unidirectional language models".
>
> **What it means:**
>
> Think of a hired expert. In the feature-based approach, the expert writes a report and leaves. Your own team, built for the task, uses that report as one more input. In the fine-tuning approach, the expert joins your team and keeps learning on the job.
>
> BERT picks the fine-tuning side. The reason is in the word "all": every pre-trained weight can adapt to the task, and almost nothing must be built new for each task.
>
> The last sentence names the weakness BERT attacks: both approaches pre-train in only one direction. That is a real limit, as the next paragraph of the paper says.

> [!DEFINITION] Downstream task
> The real task you care about in the end (sentiment, question answering, and so on), as opposed to the pre-training task. It sits "downstream" of pre-training.

> [!DEFINITION] ELMo
> A 2018 model by Peters et al. It reads text with two separate networks, one left to right and one right to left. Every word gets a vector that depends on its sentence. Its vectors are used as **features**: extra inputs for another model.

> [!DEFINITION] OpenAI GPT
> A 2018 model by Radford et al. at OpenAI (the first "Generative Pre-trained Transformer"). A Transformer trained to predict the next word, left to right. To use it for a task, you fine-tune the whole model with a small extra layer. BERT copies this recipe, and changes the direction.

{{FIG:p1_strategies|The two strategies. Feature-based: the pre-trained model is frozen and only supplies features to a separate task model. Fine-tuning: the whole pre-trained model keeps training on the task, and only a tiny layer is new.}}

Both approaches, the paper says, pre-train with a **language model**. That word is the key to the whole argument, so let us define it carefully.

> [!DEFINITION] Language model (LM)
> A model that gives a probability to the next word, given the words before it. Shown "I went to the", a good language model gives high probability to "store", "park" or "bank", and low probability to "elephant".

A language model reads left to right and predicts each word from the words before it. Written as an equation, the probability of a whole sentence is built up one word at a time:

$$
P(w_1, w_2, \dots, w_n) = \prod_{i=1}^{n} P(w_i \mid w_1, \dots, w_{i-1})
$$

where:

- $$w_1, \dots, w_n$$ are the words of the sentence, in order, and $$n$$ is how many there are;
- $$P(w_i \mid w_1, \dots, w_{i-1})$$ is the probability of word $$i$$ **given** (that is what the bar $$\mid$$ means) all the words before it;
- $$\prod$$ means "multiply all of these together", for $$i$$ from 1 to $$n$$.

Look at what is on the right of the bar: only earlier words. That is what **unidirectional** means. The training signal is free (the next word is always in the text), which is why language models are such a good way to pre-train. But each word only ever learns from its left.

**The chain rule with real numbers.** Here is the equation applied to "The kid smiles at the dog." by GPT-2 ([the script](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part1_math.py)). Each row is one factor of the product: the probability GPT-2 gave the real next word, seeing only the words on its left.

```text
 i  word     given (left side only)     P(word | left)    log P
 1  The      (start)                          0.037700   -3.278
 2  kid      The                              0.000040  -10.114
 3  smiles   The kid                          0.000257   -8.268
 4  at       The kid smiles                   0.087426   -2.437
 5  the      The kid smiles at                0.150418   -1.894
 6  dog      The kid smiles at the            0.002395   -6.034
 7  .        The kid smiles at the dog        0.177917   -1.726
sum of log P = -33.752
P(sentence) = exp(-33.752) = 2.196e-15
average negative log-likelihood = 4.822  (perplexity exp of that = 124.2)
```

{{FIG:p1_chain|The chain rule, one factor per word. Each bar is the probability GPT-2 gave the real next word from its left side only. Multiplying all seven gives the probability of the whole sentence, 2.2 × 10⁻¹⁵.}}

Three things to notice:

- **Multiplying tiny numbers underflows**, so in practice everyone adds logarithms instead: $$\log \prod_i p_i = \sum_i \log p_i$$. Here the seven logs add up to $$-33.752$$, and $$e^{-33.752} = 2.2 \times 10^{-15}$$, the same probability.
- **Training a language model** means making this sum as large as possible over billions of sentences. Written as a loss to make small, it is the **negative log-likelihood**:

$$
\mathcal{L}_{\text{LM}} = -\sum_{i=1}^{n} \log P(w_i \mid w_1, \dots, w_{i-1})
$$

  where $$\mathcal{L}$$ is the loss (lower is better) and the other symbols are those of the chain rule. For our sentence, $$\mathcal{L} = 33.752$$, or $$4.822$$ per word.
- **"kid" got only 0.00004.** After "The", thousands of words are possible, so no single one gets much probability. Every word is predicted from its left only; the model never got to use "smiles at the dog" to help with "kid".

> [!DEFINITION] Logarithm and log-likelihood
> The natural logarithm $$\log x$$ answers "$$e$$ to what power gives $$x$$?", with $$e \approx 2.718$$. It turns multiplication into addition, and small probabilities into manageable negative numbers ($$\log 0.00004 = -10.1$$). The **log-likelihood** of a text is the sum of the logs of the probabilities a model gave its words.

> [!DEFINITION] Perplexity
> $$e$$ raised to the average negative log-likelihood per word. It reads as "on average, the model was as unsure as if it were choosing among this many equally likely words". Here 124.2. Lower is better. [Does size help?](bert-does-size-help.md) compares BERT sizes with it.

> [!DEFINITION] Objective function (training objective)
> The score a model is trained to improve. For a language model, it is "give high probability to the real next word". Training means nudging the weights, millions of times, so this score gets better.

## The problem: reading in only one direction {§1}

> [!PAPER] · §1
> [![The third paragraph of the introduction: the major limitation is that standard language models are unidirectional. In OpenAI GPT every token can only attend to previous tokens. This is sub-optimal for sentence-level tasks and could be very harmful for token-level tasks such as question answering, where it is crucial to incorporate context from both directions](/img/papers/bert/p1-intro-limitation.png)](/img/papers/bert/p1-intro-limitation.png)
>
> **What it says:** "The major limitation is that standard language models are unidirectional." In OpenAI GPT, "every token can only attend to previous tokens". This is "sub-optimal" for sentence-level tasks and "could be very harmful" for token-level tasks like question answering, "where it is crucial to incorporate context from both directions".
>
> **What it means:**
>
> Read a mystery novel and stop halfway through. You can guess the killer, but the real clue often comes later in the book. A left-to-right model is in that place at every word: it builds each word before it sees the words after it.
>
> The authors grade the damage with care. For a whole-sentence task it is only "sub-optimal", because the last token has seen the whole sentence. For a per-word task it "could be very harmful", because the answer at each position depends on both sides.
>
> This paragraph is the problem statement of the whole paper. Everything else in the paper is the solution and the evidence.

> [!DEFINITION] Attend to
> In a Transformer, "token A attends to token B" means A looks at B and takes information from it. In GPT, a token may attend only to itself and the tokens before it. Every token to the right is blocked.

Why is one direction a problem? Because the meaning of a word often depends on what comes **after** it. Read this sentence and stop at the blank:

> I went to the ____

You cannot know the missing word. Now read the whole sentence:

> I went to the ____ to deposit my paycheck.

Now it is obviously "bank". The clue was on the right. A left-to-right model building the representation of that position has not seen "deposit my paycheck" yet, so it cannot use it.

{{FIG:p1_context|What the blank can see in three kinds of model. Left to right (GPT): only the earlier words. ELMo: a left reader and a right reader that work separately and are joined only at the very end. BERT: both sides, in every layer.}}

### Let us test it on real models

We gave the same three sentences to two real, public models:

- **GPT-2**, a left-to-right model from 2019 (the small version). It sees only the words before the blank and predicts the next word.
- **BERT** (`bert-base-uncased`, the model released with this paper). It sees the whole sentence with the blank replaced by a special `[MASK]` token, and predicts the missing word.

```python
from transformers import AutoTokenizer, BertForMaskedLM, GPT2LMHeadModel
import torch

btok = AutoTokenizer.from_pretrained("bert-base-uncased")
bert = BertForMaskedLM.from_pretrained("bert-base-uncased").eval()
gtok = AutoTokenizer.from_pretrained("openai-community/gpt2")
gpt2 = GPT2LMHeadModel.from_pretrained("openai-community/gpt2").eval()

# GPT-2: only the left side, predict the next token
ids = gtok("I went to the", return_tensors="pt").input_ids
p_gpt2 = torch.softmax(gpt2(ids).logits[0, -1], -1)

# BERT: the whole sentence, predict the [MASK]
enc = btok("i went to the [MASK] to deposit my paycheck.", return_tensors="pt")
pos = (enc.input_ids[0] == btok.mask_token_id).nonzero().item()
p_bert = torch.softmax(bert(**enc).logits[0, pos], -1)
```

These are the five most likely words of each model, with their probabilities (real output of [`bert_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part1.py)):

```text
sentence: i went to the ____ to deposit my paycheck.   (hidden word: bank)
  GPT-2, left side only: hospital 0.033, doctor 0.024, store 0.022, gym 0.018, office 0.015
  BERT, both sides:      bank 0.901, office 0.009, store 0.008, teller 0.008, atm 0.006

sentence: my neighbor's ____ barked at the mailman all morning.   (hidden word: dog)
  GPT-2, left side only: house 0.071, dog 0.037, son 0.026, car 0.024, daughter 0.023
  BERT, both sides:      dog 0.651, dogs 0.142, voice 0.020, phone 0.018, had 0.014

sentence: she picked up her ____ and started to play a song.   (hidden word: guitar)
  GPT-2, left side only: phone 0.100, bag 0.033, gun 0.018, daughter 0.014, own 0.013
  BERT, both sides:      guitar 0.677, phone 0.081, ipod 0.050, fiddle 0.017, instrument 0.013
```

{{FIG:p1_fill|The first sentence as a picture. GPT-2 cannot see "to deposit my paycheck" and spreads its guesses over places you might go. BERT sees both sides and puts 0.901 on "bank".}}

{{SCENE:pp_bt_sides|Each line is a word that the blank can read, and the tower is the chance of the best guess. With the left side only, it is 0.033. With both sides, "bank" gets 0.901. Switch the side on and off.}}

Both sides do not make every word easy, though. Take "smiles" from "The kid smiles at the dog.":

```text
GPT-2  P(smiles | "The kid")                    = 0.0003   top 5: who 0.1939, is 0.0687, in 0.0596, was 0.0550, 's 0.0507
BERT   P(smiles | "the kid [MASK] at the dog.") = 0.0008   top 5: looked 0.3233, stared 0.1029, glanced 0.0795, pointed 0.0620, glared 0.0595
```

{{FIG:p1_smiles|One hidden word, predicted with one side and with both. GPT-2, seeing "The kid", guesses words that can follow any noun (who, is, in). BERT, seeing "the kid ___ at the dog.", guesses only verbs that take "at": looked, stared, glanced. Neither gets "smiles" right, because many verbs fit.}}

BERT's probability for "smiles" is still small, because "looked at the dog" fits just as well. But look at the *kind* of guesses. With only the left side, GPT-2's guesses fit almost any noun. With both sides, every one of BERT's top five is a verb that can be followed by "at". The right side did not reveal the answer; it narrowed the space of sensible answers. This is the kind of help that the right side can give.

> [!DEFINITION] Probability
> A number from 0 to 1 that says how likely something is. 0.901 means "about 90% sure". The probabilities over all possible words add up to 1.

What this shows, and what it does not:

- With the right side hidden, the guess is a guess. GPT-2's top answer for the first sentence has a probability of only 0.033.
- With both sides visible, the right word comes first each time: "bank" has 0.901, "guitar" 0.677 and "dog" 0.651.
- This is **not** a contest between two models. GPT-2 was simply not given the words on the right, because a left-to-right model never gets them at this position. That missing information is exactly the paper's point.

**Use case.** Question answering is the paper's own example. In "Who founded the company that makes the iPhone?", the word "company" needs the words after it to know which company. A model that builds every word from both sides has that clue at every layer.

> [!TIP] Try it yourself
> A tiny language model gives a three-word sentence these chances, each from the left side only: 0.5, 0.1 and 0.2. What is the chance of the sentence, the loss per word, and the perplexity?

<details><summary>The answer</summary>

The chance is $$0.5 \times 0.1 \times 0.2 = 0.01$$. The logs add up to $$-0.693 - 2.303 - 1.609 = -4.605$$, so the loss per word is $$4.605 / 3 = 1.535$$. The perplexity is $$e^{1.535} = 4.64$$: on average, the model was as unsure as with 4.64 equal choices.

</details>

> [!TAKEAWAYS] Key takeaways
> - Tasks come in two kinds. A **sentence-level** task wants one answer for the whole text. A **token-level** task wants an answer for every word.
> - In 2018 there were two ways to reuse a pre-trained model. **Feature-based** (ELMo): frozen vectors feed a separate task model. **Fine-tuning** (GPT): the whole model trains a little more.
> - A standard **language model** predicts each word from the words on its left. So no word learns from its right side.
> - GPT-2 gave its best guess for "I went to the ____" a chance of 0.033. BERT also saw "to deposit my paycheck" and gave "bank" **0.901**.

## Check yourself

<details><summary>Why does one direction hurt a token-level task more than a sentence-level task?</summary>

At the last token, a left-to-right model has seen the whole sentence, so one answer for the whole is possible. But a token in the middle has never seen what follows it, and it needs its own answer.

</details>

<details><summary>BERT gave "smiles" a chance of only 0.0008. Was the right side useless there?</summary>

No. All of its top five guesses were verbs that go with "at". The right side removed the words that cannot fit. It could not choose between the many that can.

</details>

<details><summary>Did this test show that BERT is a better model than GPT-2?</summary>

No. GPT-2 was not given the words on the right. The test shows what those words are worth.

</details>

Next: what exactly must change inside the model so that it can see both sides? [Only one small table](bert-one-mask-apart.md).

<details>
<summary>Run it yourself</summary>

The script behind the GPT-2 and BERT comparison is [`code/papers/bert/bert_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part1.py). It runs on a CPU in under a minute and downloads `bert-base-uncased` (about 440 MB) and GPT-2 (about 550 MB) the first time.

```bash
pip install torch transformers
python bert_part1.py      # prints the table above, writes results/part1.json
```

<figure><img src="/img/papers/bert/part1-run.png" alt="Terminal output of bert_part1.py: for each of three sentences, GPT-2's top five next-word guesses from the left side only, and BERT's top five guesses for the masked word using both sides" loading="lazy" /><figcaption>The real output of bert_part1.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [ELMo](https://arxiv.org/abs/1802.05365) · [OpenAI GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-one-mask-apart
title: "BERT, GPT and ELMo: One Mask Apart"
description: "What 'bidirectional in all layers' means inside the network: the encoder and the decoder, the attention mask in numbers with a real GPT-2 head, why ELMo is shallow, and Figure 3 of the paper."
covers: "§1, Appendix A.4, Figure 3"
-->

Take three words: "the kid smiles". In BERT, the word "kid" may look at "smiles". In GPT, it may not. Both models are stacks of the same kind of layer, so where is the difference?

It is one small table of zeros and minus infinities, added inside attention. This page computes that table for three words. Then it shows why ELMo, which also reads from both sides, is still not "deeply" bidirectional.

### Encoder and decoder: the two halves of the Transformer

The Transformer comes from *Attention Is All You Need* (Vaswani et al., 2017), the paper BERT is built on. It has two halves. The **encoder** reads a text. The **decoder** writes one.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · §3, Figure 1
> [![Figure 1 of Attention Is All You Need: the Transformer, an encoder stack on the left with multi-head attention and feed-forward blocks, and a decoder stack on the right with masked multi-head attention, cross-attention and feed-forward blocks, ending in a linear layer and softmax](/img/papers/bert/p1-transformer-fig1.png)](/img/papers/bert/p1-transformer-fig1.png)
> [![Section 3.1 of Attention Is All You Need: the encoder and decoder are the left and right halves of Figure 1; the decoder's self-attention is modified to prevent positions from attending to subsequent positions, so predictions for position i depend only on outputs at positions before i](/img/papers/bert/p1-transformer-halves.png)](/img/papers/bert/p1-transformer-halves.png)
>
> **What it says:** both halves are stacks of $$N$$ identical layers. The decoder's self-attention is changed "to prevent positions from attending to subsequent positions", so "the predictions for position $$i$$ can depend only on the known outputs at positions less than $$i$$". The encoder has no such rule.
>
> **What it means:**
>
> The Transformer was built for translation. Think of a human interpreter with two jobs: first read the whole French sentence, then say the English one, word by word. The left half (the **encoder**) does the reading. The right half (the **decoder**) does the writing, one word at a time.
>
> A writer must not see words that it has not written yet. That is why the decoder has a rule against "subsequent positions". A reader has no such need, so the encoder sees the whole sentence at once.
>
> BERT is the left half. OpenAI GPT is (almost) the right half, without the cross-attention block. What separates the two in who sees whom is that rule about "subsequent positions".
>
> (**Cross-attention** is the part of the decoder that looks at the output of the encoder. GPT has no encoder, so it does not need it.)

{{FIG:p1_enc_dec|The two halves of the original Transformer. BERT keeps only the encoder (every word sees every word). GPT keeps a decoder-style stack without the cross-attention, so a word sees only itself and the words before it.}}

That rule is implemented by a **mask** inside attention. Here is attention with the mask written in. (The [attention series](/writings/attention-1-self-attention/) derives this equation step by step.)

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right) V
$$

where, for a text of $$n$$ tokens:

- $$Q$$, $$K$$, $$V$$ are the **queries**, **keys** and **values**: three $$n \times d_k$$ tables made from the token vectors. Row $$i$$ of $$Q$$ asks "what is token $$i$$ looking for?"; row $$j$$ of $$K$$ says "what does token $$j$$ offer?";
- $$QK^\top$$ is an $$n \times n$$ table of scores: entry $$(i, j)$$ says how well token $$i$$'s question matches token $$j$$;
- $$\sqrt{d_k}$$ (here $$\sqrt{64} = 8$$) keeps the scores from growing too large;
- $$M$$ is the **mask**, also $$n \times n$$: 0 where looking is allowed, $$-\infty$$ where it is blocked;
- softmax turns each row into weights that add up to 1, and $$e^{-\infty} = 0$$, so a blocked position gets weight exactly 0.

In who sees whom, the two models differ only in $$M$$:

$$
M^{\text{GPT}}_{ij} = \begin{cases} 0 & j \le i \\ -\infty & j > i \end{cases}
\qquad\qquad
M^{\text{BERT}}_{ij} = 0 \ \text{ for every } i, j
$$

In words: GPT blocks every key to the right of the query (the upper triangle of the table). BERT blocks nothing. (BERT's real code also masks padding, the empty slots that fill short texts up to a common length. It never masks real words here.)

{{FIG:p1_kid_masks|The mask for "the kid smiles". Rows are queries (the word that looks), columns are keys (the word looked at). GPT blocks the upper triangle: "kid" may read "the" and itself, but not "smiles". BERT allows every square.}}

**A worked example with real numbers.** One layer runs several attentions side by side, each with its own $$Q$$, $$K$$ and $$V$$. Each one is called a **head**, and the small GPT-2 has 12 in each layer. We took the first attention head of GPT-2's first layer and fed it "the kid smiles". Then we recomputed the attention by hand ([`bert_part1_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part1_math.py)):

```python
q, k, v = blk.attn.c_attn(blk.ln_1(x)).split(768, dim=2)      # GPT-2 layer 1: queries, keys, values
qh, kh = q[0, :, 0:64], k[0, :, 0:64]                          # head 1 uses 64 of the 768 numbers
S = (qh @ kh.T) / math.sqrt(64)                                # 3 x 3 table of scores
M = torch.triu(torch.full((3, 3), float('-inf')), diagonal=1)  # -inf over the diagonal: the future
A = torch.softmax(S + M, -1)                                   # each row adds up to 1
```

```text
scores s = q.k / sqrt(64):
  the     -0.618   -1.104   -0.860
  kid      0.770   -0.374   -0.562
  smiles   0.345   -0.316   -0.987
mask M (0 = allowed, -inf = blocked: a key to the right of the query):
  the      0.000     -inf     -inf
  kid      0.000    0.000     -inf
  smiles   0.000    0.000    0.000
weights a = softmax(s + M), row by row:
  the      1.000    0.000    0.000   (row sum 1.000)
  kid      0.758    0.242    0.000   (row sum 1.000)
  smiles   0.562    0.290    0.148   (row sum 1.000)
max difference from the library's own attention weights: 0.0e+00
```

Follow the row for "kid" by hand. Its score for "smiles" (-0.562) is replaced by $$-\infty$$, so only two scores are left:

$$
a_{\text{kid},\text{the}} = \frac{e^{0.770}}{e^{0.770} + e^{-0.374}} = \frac{2.160}{2.160 + 0.688} = 0.758,
\qquad
a_{\text{kid},\text{kid}} = \frac{0.688}{2.848} = 0.242
$$

The first row is even simpler: "the" can see only itself, so its weight on itself is 1.000 whatever its score is. Our hand computation matches the library exactly (difference 0.0).

{{FIG:p1_kid_weights|Real attention weights on the same words. Left: GPT-2, layer 1, head 1, with the blocked squares forced to 0. Right: BERT, layer 1, averaged over its 12 heads, on "[CLS] the kid smiles [SEP]" (BERT adds those two special tokens). Every square is filled, and every row still adds up to 1.}}

So when the paper says BERT is "bidirectional", this is the concrete meaning: an all-zero mask. The hard part is how to *train* such a model. The usual training game, "predict the next word", breaks when the model can see the next word.

### Shallow and deep: what ELMo does {§1}

The first contribution in the paper's list is depth in both directions. ELMo does look both ways, but in a shallow way. One network reads left to right, and another reads right to left. Their outputs are glued together ("concatenated") at the very end. Inside each network, information still flows one way only.

In BERT, every layer of one single network mixes both sides. The paper argues this is "strictly more powerful".

> [!DEFINITION] Concatenation
> Joining two lists of numbers end to end. A list of 512 numbers concatenated with another list of 512 numbers gives one list of 1,024 numbers. Nothing is mixed; the two halves just sit side by side.

To see what "shallow" means exactly, look at how ELMo is trained, in its own paper:

> [!PAPER] Peters et al. (2018a), Deep contextualized word representations (ELMo) · §3.1
> [![Section 3.1 of the ELMo paper: a forward language model predicts each token from the tokens before it, a backward language model predicts each token from the tokens after it, and the biLM maximizes the sum of both log likelihoods, with separate parameters for the LSTMs in each direction](/img/papers/bert/p1-elmo-bilm.png)](/img/papers/bert/p1-elmo-bilm.png)
>
> **What it says:** ELMo's training objective has two parts. A **forward** language model predicts each token from the tokens before it; a **backward** one predicts "the previous token given the future context". ELMo "jointly maximizes the log likelihood of the forward and backward directions", sharing only the input layer and the final softmax, while keeping "separate parameters for the LSTMs in each direction".
>
> **What it means:**
>
> Picture two people who read the same sentence. One reads from the start to the end. The other reads from the end back to the start. They never talk while they read, and at the end their notes are stapled together.
>
> That is what "separate parameters for the LSTMs in each direction" means, and it is the shallow part. Each reader is still one-directional. They meet only when their outputs are glued together at the end, so no layer ever mixes both sides.

ELMo's objective adds two ordinary language-model losses:

$$
\mathcal{L}_{\text{ELMo}} = -\sum_{k=1}^{N} \Big( \log p(t_k \mid t_1, \dots, t_{k-1}) + \log p(t_k \mid t_{k+1}, \dots, t_N) \Big)
$$

where $$t_1, \dots, t_N$$ are the tokens, the first term is the forward model (left side only) and the second the backward model (right side only). Each term on its own is an ordinary one-directional language model. No single term ever conditions on both sides at once, which is what BERT's [masked language model](bert-fill-in-the-blanks.md) does.

{{FIG:p1_layers|"In all layers", drawn. Highlighted lines show what feeds the word "kid" at the top. BERT: both neighbours, at every layer, so after two layers "kid" has mixed in everything. GPT: only "the" and itself. ELMo: the left tower sees "the", the right tower sees "smiles", and the two halves meet only in the final concatenation.}}

## Figure 3: the three designs side by side {§A.4}

The paper puts its clearest picture of this argument in Appendix A.4. It belongs here in the story.

> [!PAPER] · Appendix A.4, Figure 3
> [![Figure 3 of the BERT paper: three diagrams. BERT, a stack of Transformer blocks where every block connects to every position below. OpenAI GPT, a stack of Transformer blocks where each block connects only to positions on its left. ELMo, a left-to-right LSTM and a right-to-left LSTM whose outputs are combined. The caption says only BERT representations are jointly conditioned on both left and right context in all layers](/img/papers/bert/p1-figure3.png)](/img/papers/bert/p1-figure3.png)
>
> **What it says:** BERT uses a bidirectional Transformer; GPT a left-to-right Transformer; ELMo two separately trained LSTMs, one per direction. "Among the three, only BERT representations are jointly conditioned on both left and right context in all layers." Also, BERT and GPT are fine-tuning approaches, while ELMo is feature-based.
>
> **What it means:**
>
> The whole paper is in this one picture, and the arrows tell the story. An arrow means "this output can use that input".
>
> In the BERT panel, every block connects to *every* position in the layer below, so each output knows both sides at every layer. In the GPT panel, each block connects only to positions on its own left. In the ELMo panel, the arrows inside each LSTM chain all point one way; the two directions only meet at the top.
>
> BERT and GPT also have the **same** shape: a stack of Transformer blocks. This is deliberate. The authors made BERT's smaller version the same size as GPT, so size cannot explain its gain. Other differences remain, such as more text. Section 5.1 of the paper tests the direction alone.

The symbols in the figure:

- **E₁, E₂, …, E_N** (yellow, bottom) are the input embeddings: one vector per input token.
- **Trm** is one Transformer block (a layer). **Lstm** is one step of an LSTM, an older kind of network that reads one token at a time.
- **T₁, T₂, …, T_N** (green, top) are the output vectors, one per token.

> [!DEFINITION] LSTM
> Long short-term memory: a kind of recurrent neural network, the standard way to read text before Transformers. It reads tokens one at a time, carrying a running memory from each token to the next.

> [!TIP] Try it yourself
> A text has 128 tokens. How many squares of the 128 × 128 attention table may GPT use? How many may BERT use? What share does GPT lose?

<details><summary>The answer</summary>

In GPT, row 1 has 1 open square, row 2 has 2, and so on: $$128 \times 129 / 2 = 8{,}256$$. BERT uses all $$128^2 = 16{,}384$$. So GPT loses $$8{,}128$$ squares, which is 49.6%.

</details>

> [!TAKEAWAYS] Key takeaways
> - BERT keeps the **encoder** of the Transformer. GPT keeps a decoder-style stack, without the cross-attention.
> - The difference in who sees whom is the **mask** $$M$$. GPT puts $$-\infty$$ on every word to the right. BERT puts 0 everywhere.
> - We computed one real head of GPT-2 by hand: "kid" gives 0.758 to "the", 0.242 to itself and 0 to "smiles". It matches the library.
> - **ELMo** joins two one-way readers at the end. That is shallow: no layer mixes both sides.
> - "Among the three, only BERT" builds every word from both sides **in all layers**.

## Check yourself

<details><summary>Why is the blocked weight exactly 0, and not just small?</summary>

Because the score becomes $$-\infty$$, and $$e^{-\infty} = 0$$. The softmax then shares the whole weight among the open squares.

</details>

<details><summary>ELMo sees the left and the right of each word. Why is it called shallow?</summary>

Each of its two networks sees only one side, in all of its layers. The two results are laid side by side at the end. No single layer can combine a clue from the left with a clue from the right.

</details>

<details><summary>Why did the authors make BERT-base as large as GPT?</summary>

So that the comparison is fair. If BERT-base wins with the same size, then the size is not the reason.

</details>

Opening the table is easy. Training such a model is not: when every word is visible, [what is left to guess?](bert-fill-in-the-blanks.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [ELMo](https://arxiv.org/abs/1802.05365) · [OpenAI GPT](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-fill-in-the-blanks
title: "Fill in the Blanks: the Fix and the Three Promises"
description: "How BERT learns from both sides at once: hide a word and ask for it back. The masked language model with a small loss example, the second task, the three contributions, and the papers BERT answers."
covers: "§1"
-->

Cover a word on this page with your thumb and guess it. You read what stands before it and after it. You cannot cheat, because the answer is under your thumb.

A model that reads from both sides has a problem with the usual training game, "guess the next word": it can see the next word. This page shows the way out that the paper chose. Then it reads the three promises that the authors make, and lists the papers they answer.

## BERT's fix: fill in the blanks {§1}

If language models are one-directional by nature, how do you pre-train a two-directional model? Here is the paper's answer.

> [!PAPER] · §1
> [![The fourth paragraph of the introduction: BERT alleviates the unidirectionality constraint by using a masked language model pre-training objective, inspired by the Cloze task. The masked language model randomly masks some of the tokens from the input, and the objective is to predict the original vocabulary id of the masked word](/img/papers/bert/p1-intro-mlm.png)](/img/papers/bert/p1-intro-mlm.png)
> [![The paragraph continues on page 2: based only on its context. The MLM objective enables the representation to fuse the left and the right context. In addition, a next sentence prediction task jointly pre-trains text-pair representations](/img/papers/bert/p1-intro-mlm2.png)](/img/papers/bert/p1-intro-mlm2.png)
>
> **What it says:** BERT uses a **"masked language model" (MLM)**, "inspired by the Cloze task". It "randomly masks some of the tokens from the input", and the model must "predict the original vocabulary id of the masked word based only on its context". This lets the representation "fuse the left and the right context". A second task, **"next sentence prediction"**, teaches the model about pairs of sentences.
>
> **What it means:**
>
> Think of a school worksheet with blanks: "The cat ____ on the mat." To fill a blank, you read the words before it and after it. You cannot cheat, because the answer is not on the page.
>
> That is the reason the trick works, though the paragraph does not spell it out. A normal language model must hide the future, or the next word would give away its own answer. With masking, the answer is hidden in place, so the model may look both ways safely.
>
> So the task changes from predicting the *next* word to predicting a *hidden* word, using everything around it. This one change makes deep bidirectional pre-training possible.

> [!DEFINITION] Cloze task
> A fill-in-the-blank test: "The cat ____ on the mat." Readers fill in the missing word from the context. The paper takes the name from there.

> [!DEFINITION] Masking
> Hiding a token from the model by replacing it with the special token `[MASK]`. The model must work out what was there.

> [!DEFINITION] Vocabulary id
> Every token the model knows has a number, its **id**, in a fixed list called the **vocabulary**. BERT's vocabulary has about 30,000 tokens. "Predict the original vocabulary id" just means "say which word was hidden".

**How a blank becomes a loss.** Hide one word. The model gives every word of its vocabulary a chance. The loss is the negative logarithm of the chance that it gave to the hidden word:

$$
\text{loss} = -\ln p(\text{hidden word} \mid \text{all the other words})
$$

Here $$p$$ is a number between 0 and 1, and the bar means "given". A chance of 1 costs nothing. A small chance costs a lot.

{{FIG:rk1_blank|One blank, seen from one side and from both sides. From the left alone, many places fit. With the right side too, BERT gives "bank" a chance of 0.901.}}

Take two blanks that we gave to the real BERT. In "i went to the `[MASK]` to deposit my paycheck.", it gave "bank" 0.901, so the loss is $$-\ln 0.901 = 0.104$$. In "the kid `[MASK]` at the dog.", it gave "smiles" 0.0008, so the loss is $$-\ln 0.0008 = 7.13$$. Training moves the weights so that such losses get smaller, over billions of words.

Why can an ordinary language model not simply look both ways? Each word would see its own answer. [The page on masking](part-3-pre-training.md) shows this with a small experiment. Then [the 80/10/10 rule](bert-the-80-10-10-rule.md) gives the exact recipe, which has a few surprising details.

The paragraph ends with a second task, **next sentence prediction**. Given two pieces of text, guess whether the second really came right after the first. Many tasks are about *pairs*: does this text answer this question? Does this sentence follow from that one? Ordinary language modelling never practises that. [Next sentence prediction](bert-next-sentence-prediction.md) has its own page.

## The three contributions {§1}

> [!PAPER] · §1
> [![The contributions of the paper as three bullet points: the importance of bidirectional pre-training; pre-trained representations reduce the need for heavily-engineered task-specific architectures; BERT advances the state of the art for eleven NLP tasks. The code and models are released on GitHub](/img/papers/bert/p1-contributions.png)](/img/papers/bert/p1-contributions.png)
>
> **What it says:** the authors list what is new in their paper as three contributions. (1) Bidirectional pre-training matters, and BERT is deeply bidirectional, unlike GPT (one direction) and unlike ELMo's "shallow concatenation of independently trained left-to-right and right-to-left LMs". (2) Pre-trained representations "reduce the need for many heavily-engineered task-specific architectures". (3) BERT "advances the state of the art for eleven NLP tasks", and the code and models are public.
>
> **What it means:**
>
> A list of contributions works like a contract. The authors state their promises here, and the rest of the paper must pay each one with evidence.
>
> The first claim attacks both rivals at once: GPT for its single direction, ELMo for joining its two directions only at the end. The second claim is about cost, because many tasks still had their own network, designed by hand. The third claim is the proof that the recipe works.
>
> Each claim is tested later in the paper: claim 1 by the [ablation studies](part-5-ablations.md), claims 2 and 3 by the [experiments](part-4-fine-tuning-and-results.md).

Let us unpack each contribution.

**1. Deep, not shallow, bidirectionality.** ELMo reads a sentence with two separate networks, one from each side, and joins the results at the end. In BERT, every layer of one network mixes both sides. [One mask apart](bert-one-mask-apart.md) draws the difference.

> [!DEFINITION] Architecture
> The design of a model: which layers it has, in what order, and how they connect. A "task-specific architecture" is a design built by hand for one task.

**2. Less hand-made machinery.** Before BERT, the best question-answering systems and the best sentiment classifiers were different, carefully designed networks. With BERT, the same model plus one small output layer does both. GPT had started this, and BERT extends it, for example to tasks with an answer for each word.

**3. Eleven state-of-the-art results**, plus public code and weights. The public release is a big reason BERT spread so fast: anyone could download the model and fine-tune it on a single GPU. Our runs use that release.

> [!DEFINITION] NLP
> Natural language processing: the field of making computers work with human language (text and speech).

## Who's who: the papers BERT is talking to

The paper names a handful of earlier works again and again. Here they are in one place.

| Short name | Paper | Year | What it is, in one line | Role in the BERT paper |
|---|---|---|---|---|
| Transformer | Vaswani et al., [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762) | 2017 | the attention-only network for translation | BERT is its encoder half |
| ELMo | Peters et al. (2018a), [*Deep contextualized word representations*](https://arxiv.org/abs/1802.05365) | 2018 | two one-way LSTM language models, concatenated | the feature-based rival; "shallow" bidirectional |
| OpenAI GPT | Radford et al., [*Improving Language Understanding by Generative Pre-Training*](https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf) | 2018 | a left-to-right Transformer, fine-tuned per task | the fine-tuning rival; BERT-base copies its size |
| ULMFiT | Howard and Ruder, [*Universal Language Model Fine-tuning for Text Classification*](https://arxiv.org/abs/1801.06146) | 2018 | an LSTM language model fine-tuned per task | an earlier fine-tuning approach |
| Semi-supervised sequence learning | Dai and Le, [*Semi-supervised Sequence Learning*](https://arxiv.org/abs/1511.01432) | 2015 | pre-train an LSTM, then fine-tune it | one of the first pre-train-then-fine-tune papers |
| word2vec | Mikolov et al., [*Distributed Representations of Words and Phrases and their Compositionality*](https://arxiv.org/abs/1310.4546) | 2013 | one fixed vector per word, learned from its neighbours | the classic pre-trained word embeddings |
| GloVe | Pennington et al., [*GloVe: Global Vectors for Word Representation*](https://aclanthology.org/D14-1162/) | 2014 | word vectors from word co-occurrence counts | the other classic word embeddings |
| Skip-thought | Kiros et al., [*Skip-Thought Vectors*](https://arxiv.org/abs/1506.06726) | 2015 | a sentence vector trained to predict nearby sentences | [sentence-level pre-training](bert-word-and-sentence-vectors.md) |
| CoVe | McCann et al., [*Learned in Translation: Contextualized Word Vectors*](https://arxiv.org/abs/1708.00107) | 2017 | word vectors from a translation encoder | [transfer from a labelled task](bert-elmo-and-fine-tuning.md) |

[GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf), which our tests use, came out a few months after BERT, so the paper does not cite it. We use it because it is a free left-to-right model of similar size.

> [!TIP] Try it yourself
> A model fills three blanks. It gives the right words the chances 0.5, 0.25 and 0.01. What is the average loss? Which blank costs most?

<details><summary>The answer</summary>

The losses are $$0.693$$, $$1.386$$ and $$4.605$$. Their average is $$6.684 / 3 = 2.228$$. The last blank alone makes 69% of the sum. Training therefore works hardest on the words that the model finds least likely.

</details>

> [!TAKEAWAYS] Key takeaways
> - BERT trains with a **masked language model**: hide some words, and predict each one from both sides. The answer is not in the input, so looking both ways is safe.
> - The loss of one blank is $$-\ln p$$ of the right word: 0.104 for "bank" at 0.901, and 7.13 for "smiles" at 0.0008.
> - A second task, **next sentence prediction**, teaches the model about pairs of texts.
> - The paper makes three promises: depth in both directions matters, task machinery becomes small, and eleven tasks improve. Later sections test each one.

## Check yourself

<details><summary>Why does masking allow a model to look in both directions?</summary>

The word to guess is replaced by `[MASK]`. So no path in the network leads from the answer to the guess, whichever way the model looks.

</details>

<details><summary>What does "predict the original vocabulary id" mean?</summary>

Say which word was hidden. Every token has a number in a fixed list, and the model must choose the right number out of about 30,000.

</details>

<details><summary>Which promise needs an experiment that takes BERT apart?</summary>

The first. To show that two directions matter, one must train the same model with one direction. The paper does this in its [ablation studies](part-5-ablations.md).

</details>

Next: none of this came from nowhere. [Word and sentence vectors](bert-word-and-sentence-vectors.md) had been learned from plain text for years.

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [BERT code and weights](https://github.com/google-research/bert) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-word-and-sentence-vectors
title: "What BERT Built On: Word and Sentence Vectors"
description: "The first half of the related work: word embeddings, the negative sampling objective of word2vec with small numbers, and three ways to learn sentence vectors that come back in BERT."
covers: "§2, §2.1"
-->

Suppose you must guess the meaning of an unknown word, "zorvo". You read: "A bottle of zorvo is on the table. Everybody likes cold zorvo." You now know that it is a drink. The neighbours told you.

Long before BERT, models learned words from their neighbours in the same way, and no person had to label anything. This page reads the first half of the paper's related work. It asks: which of BERT's ideas were already there, for words and for whole sentences?

> [!PAPER] · §2
> [![The opening of Section 2, Related Work: there is a long history of pre-training general language representations, and we briefly review the most widely-used approaches in this section](/img/papers/bert/p2-related-intro.png)](/img/papers/bert/p2-related-intro.png)
>
> **What it says:** "There is a long history of pre-training general language representations." The section reviews the most used approaches, in three groups.
>
> **What it means:**
>
> No invention starts from zero. A new car still has wheels, seats and an engine, and often only one part is really new. So before the authors describe BERT, they place it in the history of the field.
>
> BERT is not one sudden invention. It combines ideas that already worked: learned word vectors, contextual vectors, fine-tuning, and transfer learning. Knowing them makes clear what is actually new.

The three groups are: **feature-based** approaches (§2.1), **fine-tuning** approaches (§2.2), and **transfer from labelled data** (§2.3). We take them one at a time.

{{FIG:p2_related_map|The related work on one timeline. Feature-based methods (word2vec, GloVe, skip-thought, ELMo) produce frozen vectors for another model. Fine-tuning methods (Collobert and Weston, Dai and Le, ULMFiT, OpenAI GPT) keep training the whole pre-trained network. Labelled transfer (ImageNet, InferSent, CoVe) pre-trains on a big labelled task. BERT takes the fine-tuning recipe and the ImageNet habit, with unlabeled text.}}

## Word embeddings {§2.1}

> [!PAPER] · §2.1
> [![Section 2.1, Unsupervised Feature-based Approaches: learning widely applicable representations of words has been an active area of research for decades. Pre-trained word embeddings are an integral part of modern NLP systems, offering significant improvements over embeddings learned from scratch](/img/papers/bert/p2-feature-words.png)](/img/papers/bert/p2-feature-words.png)
>
> **What it says:** people have learned vectors for words for decades, first without neural networks and then with them. The paper names word2vec (Mikolov et al., 2013) and GloVe (Pennington et al., 2014). "Pre-trained word embeddings" give "significant improvements over embeddings learned from scratch".
>
> **What it means:**
>
> Think of a dictionary in which every word has a fixed entry. Someone wrote the entry once, after a lot of reading, and every later reader can look it up. A pre-trained word embedding is such an entry, written as a list of numbers.
>
> This is the oldest form of pre-training: learn one vector per word from a lot of text, then reuse those vectors in other models. "Significant improvements over embeddings learned from scratch" means that the reuse pays. A small task no longer has to learn what words mean from its own few examples.

> [!DEFINITION] Word embedding
> A fixed list of numbers for each word in a vocabulary. It is learned from a large amount of text. Words used in similar ways get similar lists. Two famous methods are word2vec (2013) and GloVe (2014).

> [!DEFINITION] Learned from scratch
> Starting from random numbers and learning only from the task's own (usually small) labelled data. The opposite of starting from pre-trained numbers.

A word embedding is a **lookup table**: one row per word. The word "bank" always gets the same row, whether it is a river bank or a money bank. That is its weakness, and [ELMo](bert-elmo-and-fine-tuning.md) repairs it.

{{FIG:p2_word_reprs|Three generations of word representations. Non-neural: Brown clusters (1992) give each word a code from a tree of word groups built from counts. Neural, static: word2vec and GloVe learn one vector per word. Contextual: ELMo and BERT compute a new vector for every sentence.}}

The paragraph says word vectors were trained with left-to-right language models and with objectives that "discriminate correct from incorrect words in left and right context". The second phrase is word2vec. Here is its picture and its training objective, both from the second word2vec paper:

> [!PAPER] Mikolov et al. (2013b), Distributed Representations of Words and Phrases · Figure 1
> [![Figure 1 of the skip-gram paper: the input word w(t) is projected to a vector, which is used to predict the surrounding words w(t-2), w(t-1), w(t+1), w(t+2); the training objective is to learn word vectors that are good at predicting the nearby words](/img/papers/bert/p2-ext-skipgram-fig1.png)](/img/papers/bert/p2-ext-skipgram-fig1.png)
>
> **What it says:** in the skip-gram model, one of the two word2vec models, one word goes in, becomes a vector, and that vector is used to predict the words around it, two on each side here. The training objective is "to learn word vector representations that are good at predicting the nearby words".
>
> **What it means:**
>
> You can guess a lot about a person from the friends they keep. Skip-gram applies the same idea to words: a word's vector must be good at predicting the words that stand near it.
>
> This is "left and right context" in 2013: a small window on both sides of the word. The window is the context; there are no layers that mix it. So each word ends up with one vector, the same in every sentence.

> [!PAPER] Mikolov et al. (2013b), Distributed Representations of Words and Phrases · §2.2, Equation (4)
> [![Equation 4 of the word2vec negative sampling paper: the objective log sigma of v prime w O dot v w I plus the sum over k samples from a noise distribution of log sigma of minus v prime w i dot v w I, called negative sampling](/img/papers/bert/p2-ext-skipgram-neg.png)](/img/papers/bert/p2-ext-skipgram-neg.png)
>
> **What it says:** this is the trick that made skip-gram fast. Instead of a softmax over the whole vocabulary, the model learns to tell the real neighbour $$w_O$$ apart from $$k$$ random "noise" words. They "define Negative sampling (NEG)" by this objective.
>
> **What it means:**
>
> Think of a quiz that asks "which word really stood next to *sat*?" Checking every word in the dictionary is slow. So the quiz shows one real neighbour and a few random words, and the model only has to tell them apart.
>
> This is exactly "discriminate correct from incorrect words in left and right context", the phrase in BERT's related work. It is also the paper that BERT cites as Mikolov et al. (2013). The objective scores that yes-or-no choice.

The objective, symbol by symbol:

$$
\log \sigma\!\left(v'^{\top}_{w_O} v_{w_I}\right) + \sum_{i=1}^{k} \mathbb{E}_{w_i \sim P_n(w)}\!\left[\log \sigma\!\left(-v'^{\top}_{w_i} v_{w_I}\right)\right]
$$

where:

- $$w_I$$ is the input (centre) word and $$w_O$$ a real word from its window; $$v_{w_I}$$ and $$v'_{w_O}$$ are their vectors (word2vec keeps two vectors per word, one for each role);
- $$\sigma(x) = 1 / (1 + e^{-x})$$ is the sigmoid, which squeezes any number into a probability between 0 and 1;
- the first term is large when the real pair's dot product is large ("these two go together");
- $$w_1, \dots, w_k$$ are $$k$$ random words drawn from a noise distribution $$P_n(w)$$ (common words drawn more often). The second term is large when their dot products with the centre word are very negative ("these do not go together");
- $$\mathbb{E}$$ means "on average over the random draws". Training makes the whole expression as large as possible.

{{FIG:p2_window|The skip-gram setup on "the cat sat on the mat". The centre word "sat" has a window of two words on each side. Training pairs it with its real neighbours (target 1) and with random words such as "banana" (target 0), and learns vectors so that sigmoid of the dot product tells them apart.}}

> [!DEFINITION] Sigmoid
> The function $$\sigma(x) = 1/(1 + e^{-x})$$. It turns any number into a value between 0 and 1. Large positive numbers give almost 1, large negative ones almost 0, and 0 gives 0.5. Used whenever a model must output a single "yes" probability.

**With small numbers.** Let the vectors have two numbers each. The centre word "sat" has $$v = (1, 1)$$. Its real neighbour "cat" has $$v' = (1, 1)$$, so the dot product is 2. One random word, "banana", has $$v' = (-1, 0)$$, so the dot product is $$-1$$. Then

$$
\log \sigma(2) + \log \sigma(1) = \log 0.881 + \log 0.731 = -0.127 - 0.313 = -0.440
$$

The best possible value is 0. If "banana" moves to $$(-2, 0)$$, its term becomes $$\log \sigma(2) = -0.127$$, and the sum rises to $$-0.254$$. So training pushes real neighbours together and random words apart.

## Sentence and paragraph embeddings {§2.1}

> [!PAPER] · §2.1
> [![These approaches have been generalized to coarser granularities, such as sentence embeddings or paragraph embeddings. Prior work trained sentence representations by ranking candidate next sentences, generating the next sentence, or with denoising auto-encoder objectives](/img/papers/bert/p2-feature-sentences.png)](/img/papers/bert/p2-feature-sentences.png)
>
> **What it says:** the same idea was "generalized to coarser granularities": one vector for a whole **sentence** or **paragraph**. To learn them, earlier work ranked candidate next sentences, generated the next sentence's words, or used "denoising auto-encoder" objectives.
>
> **What it means:**
>
> Word vectors give one entry per word. The next step was one entry per sentence or paragraph, so that one whole thought could be compared with another. "Coarser granularities" simply means bigger pieces of text.
>
> Two of these ideas come back in BERT. Guessing **which sentence comes next** returns as [next sentence prediction](bert-next-sentence-prediction.md), and **repairing a damaged input** is close to masked language modelling.

> [!DEFINITION] Denoising auto-encoder
> A model that is given a damaged input (some words deleted or swapped) and is trained to rebuild the clean original. BERT's masked language model is similar, but it only has to rebuild the hidden words, not the whole input.

The paragraph packs three earlier sentence objectives into one sentence. Each one is a small idea worth seeing, because BERT borrows from two of them.

**1. Generate the neighbouring sentences (skip-thought).** Kiros et al. (2015) encode a sentence into one vector, then train two decoders to write the sentence before it and the sentence after it.

> [!PAPER] Kiros et al. (2015), Skip-Thought Vectors · §2, Figure 1
> [![Figure 1 of the skip-thought paper: given a triplet of contiguous sentences, the middle sentence I could see the cat on the steps is encoded and the model tries to reconstruct the previous sentence I got back home and the next sentence This was strange](/img/papers/bert/p2-ext-skipthought-fig1.png)](/img/papers/bert/p2-ext-skipthought-fig1.png)
>
> **What it says:** this is the model that BERT describes as "left-to-right generation of next sentence words given a representation of the previous sentence". Given three sentences in a row, "the sentence $$s_i$$ is encoded and tries to reconstruct the previous sentence $$s_{i-1}$$ and next sentence $$s_{i+1}$$".
>
> **What it means:**
>
> Think of a friend who tells you the middle of a story. If you understand that part, you can guess what happened just before and just after it. Skip-thought trains a sentence vector to do that guessing.
>
> The idea is that a sentence's meaning shows in what comes around it. BERT keeps this idea but turns it into a much cheaper yes/no question (next sentence prediction). Writing out a whole sentence word by word is slow; one yes or no is fast.

**2. Rank candidate next sentences.** Jernite et al. (2017) and Logeswaran and Lee (2018) skip the writing. They give the model a sentence and a few candidates, and train it to pick the one that really came next.

> [!PAPER] Logeswaran and Lee (2018), An efficient framework for learning sentence representations · §3, Figure 1
> [![Figure 1 of the quick-thought paper: the conventional approach encodes Spring had come and decodes the next sentence; the proposed approach encodes the sentence and several candidates and a classifier chooses the target sentence from the set of candidate sentences](/img/papers/bert/p2-ext-quickthought-fig1.png)](/img/papers/bert/p2-ext-quickthought-fig1.png)
>
> **What it says:** this is the "quick-thought" model, one of the two papers BERT cites for ranking next sentences. (a) The conventional approach decodes the next sentence word by word. (b) The proposed approach "replaces the decoder with a classifier which chooses the target sentence from a set of candidate sentences".
>
> **What it means:**
>
> A multiple-choice test is faster to mark than an essay, and it can still test the same knowledge. Quick-thought makes that trade: the model picks the true next sentence instead of writing it.
>
> Choosing beats generating: it is faster and trains the same skill. BERT's next sentence prediction is the simplest version. It shows one candidate, the real next sentence or a random one, and asks for one yes or no.

**3. Repair a damaged sentence (denoising auto-encoders).** Hill et al. (2016) corrupt a sentence and train an encoder-decoder to rebuild the original.

> [!PAPER] Hill, Cho, Korhonen (2016), Learning Distributed Representations of Sentences from Unlabelled Data · §2
> [![The sequential denoising autoencoder paragraph of Hill et al.: each word is deleted with probability p0 and each non-overlapping bigram is swapped with probability px, and an LSTM encoder-decoder is trained to predict the original sentence from the corrupted version](/img/papers/bert/p2-ext-hill-sdae.png)](/img/papers/bert/p2-ext-hill-sdae.png)
>
> **What it says:** the "sequential denoising autoencoder" (SDAE) is the model behind the phrase "denoising auto-encoder derived objectives". Each word is deleted "with (independent) probability $$p_o$$", neighbouring pairs are swapped with probability $$p_x$$, and an LSTM encoder-decoder learns to "predict (as target) the original source sentence" from the damaged one.
>
> **What it means:**
>
> Think of a page with coffee stains: some words are gone, and two words have changed places. A good reader can still say what the page said. The SDAE is trained to be that reader.
>
> This is the closest ancestor of the masked language model. BERT damages the input too, but only asks for the damaged words back, not the whole sentence (Section 3.1 says so explicitly).
>
> The difference looks small, but it changes the model. An SDAE needs a decoder that writes the whole sentence again. BERT needs only an encoder that reads.

{{FIG:p2_sentence_objectives|Learning sentence vectors from neighbouring sentences. Skip-thought writes the previous and next sentence from one sentence vector. Ranking methods score candidate sentences and pick the true next one (scores here are an illustration).}}

{{FIG:p2_denoise|Denoising, step by step. A clean sentence is damaged (a word deleted, two words swapped). An SDAE rebuilds every word of the original. BERT's masked LM hides one word and predicts only that word.}}

> [!TIP] Try it yourself
> Use the two-number vectors of this page. The random word is now "mat", with $$v' = (1, 0)$$. What are its dot product with "sat" and its term in the objective? In which direction does training move it?

<details><summary>The answer</summary>

The dot product is 1, so the term is $$\log \sigma(-1) = \log 0.269 = -1.313$$. That is a large penalty, because the model finds the pair likely. Training moves the vector of "mat" away from "sat" for this draw. If "mat" is often a real neighbour, other steps pull it back.

</details>

> [!TAKEAWAYS] Key takeaways
> - A **word embedding** is a table with one vector for each word. It is learned from neighbours, without labels.
> - word2vec learns by a yes-or-no game: a real neighbour gets a high dot product, random words get a low one.
> - Its weak point: "bank" has one vector, for the river and for the money.
> - For sentences, models **wrote** the neighbours, **ranked** candidates, or **repaired** damaged text. BERT keeps the ranking idea as a yes-or-no question, and the repair idea as a blank.

## Check yourself

<details><summary>Why does negative sampling use only a few random words?</summary>

A softmax needs a score for every word of the vocabulary, at each step. A few random words give a useful signal for a small part of that work.

</details>

<details><summary>How does BERT differ from a denoising auto-encoder?</summary>

The auto-encoder must write the whole clean sentence again, with a decoder. BERT must name only the hidden words, so it needs only an encoder.

</details>

<details><summary>Which older idea is closest to next sentence prediction?</summary>

Ranking candidate next sentences. BERT makes it as simple as possible: one candidate, and the question "is this the real next sentence?"

</details>

Next: one vector for each word is not enough for "bank". [ELMo gives each sentence its own](bert-elmo-and-fine-tuning.md).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [word2vec](https://arxiv.org/abs/1301.3781) · [negative sampling](https://arxiv.org/abs/1310.4546) · [GloVe](https://aclanthology.org/D14-1162/) · [skip-thought](https://arxiv.org/abs/1506.06726) · [quick-thought](https://arxiv.org/abs/1803.02893) · [SDAE](https://arxiv.org/abs/1602.03483) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-elmo-and-fine-tuning
title: "What BERT Built On: Context and Fine-tuning"
description: "The second half of the related work: ELMo gives a word a new vector in each sentence, GPT fine-tunes a whole network, and vision learns from ImageNet. With the word bank measured in four sentences."
covers: "§2.1, §2.2, §2.3"
-->

"He sat on the river bank." "She opened an account at the bank." A table with one vector for each word gives both banks the same numbers. A reader knows at once that they are two things.

This page reads the second half of the paper's related work. How did models learn to tell the two banks apart? And why did people stop feeding such vectors into other models, and start to train the whole network further?

## ELMo: a word's vector depends on its sentence {§2.1}

> [!PAPER] · §2.1
> [![The ELMo paragraph: ELMo extracts context-sensitive features from a left-to-right and a right-to-left language model. The contextual representation of each token is the concatenation of the left-to-right and right-to-left representations. Melamud et al. 2016 predicted a word from both sides with LSTMs, but their model is feature-based and not deeply bidirectional](/img/papers/bert/p2-elmo.png)](/img/papers/bert/p2-elmo.png)
>
> **What it says:** ELMo extracts "context-sensitive features" from a left-to-right and a right-to-left language model. Each token's vector "is the concatenation of the left-to-right and right-to-left representations". Plugged into existing task models, ELMo set new records in question answering, sentiment analysis and named entity recognition. Melamud et al. (2016, called context2vec) predicted a word from both sides with LSTMs, but, like ELMo, it is "not deeply bidirectional". Fedus et al. (2018) used the Cloze task to improve text generation.
>
> **What it means:**
>
> Remember the word "bank" in "river bank" and in "bank account". A word embedding gives both the same vector. ELMo, the best-known feature-based model of 2018, fixed this "bank" problem: the vector of a word now depends on its sentence.
>
> The fix has a limit, and the paragraph names it: "not deeply bidirectional". ELMo's two readers each go one way, and their results are only glued together at the end. BERT keeps contextual vectors, and makes the two directions mix in every layer instead of only at the end.

> [!DEFINITION] Contextual embedding
> A word vector that is computed fresh for each sentence, from the words around it. The same word in two sentences gets two different vectors. ELMo and BERT both produce contextual embeddings.

{{FIG:p2_elmo_concat|ELMo's vector for "bank", drawn. A left-to-right LSTM and a right-to-left LSTM each read the sentence on their own. The vector for "bank" is the forward state glued to the backward state. Inside each reader, information flows one way only.}}

> [!DEFINITION] Sentiment analysis
> Deciding whether a piece of text is positive or negative, for example a movie review.

We can see the difference between a static and a contextual vector in the real BERT. BERT has both kinds inside it. Its first step is a lookup table: a static embedding, one row per token. Its output is a contextual vector. We took the word "bank" in four sentences, two about rivers and two about money, and compared the vectors with **cosine similarity**.

> [!DEFINITION] Cosine similarity
> A number from -1 to 1 that says how much two vectors point the same way. 1 means the same direction; values near 0 mean unrelated. It ignores the length of the vectors and only looks at their direction.

As a formula, for two vectors $$a$$ and $$b$$ of the same length:

$$
\cos(a, b) = \frac{a \cdot b}{\lVert a \rVert \, \lVert b \rVert}, \qquad a \cdot b = \sum_i a_i b_i, \qquad \lVert a \rVert = \sqrt{\textstyle\sum_i a_i^2}
$$

where $$a \cdot b$$ is the dot product and $$\lVert a \rVert$$ the length. A tiny example: $$a = (1, 2, 2)$$ and $$b = (2, 1, 2)$$ give $$a \cdot b = 2 + 2 + 4 = 8$$, $$\lVert a \rVert = \lVert b \rVert = 3$$, so $$\cos = 8 / 9 = 0.889$$. BERT's vectors have 768 numbers instead of 3, but the formula is the same.

```python
import torch, torch.nn.functional as F
from transformers import BertModel, BertTokenizer

tok = BertTokenizer.from_pretrained("bert-base-uncased")
model = BertModel.from_pretrained("bert-base-uncased").eval()

def bank_vector(sentence):
    enc = tok(sentence, return_tensors="pt")
    pos = enc.input_ids[0].tolist().index(tok.vocab["bank"])   # where "bank" is
    return model(**enc).last_hidden_state[0, pos]              # BERT's output vector for it (768 numbers)

a = bank_vector("he sat on the river bank and watched the water.")
b = bank_vector("she opened a savings account at the bank.")
print(F.cosine_similarity(a, b, dim=0))
```

The real output, for all four sentences:

```text
the input (static) vector of "bank" is the same row of the table in every sentence: cosine 1.000
cosine similarity of BERT's output vectors for "bank":
[1] 1.000  0.747  0.477  0.432   he sat on the river bank and watched the water.
[2] 0.747  1.000  0.458  0.479   the bank of the river was covered in mud.
[3] 0.477  0.458  1.000  0.786   she opened a savings account at the bank.
[4] 0.432  0.479  0.786  1.000   the bank approved my loan yesterday.
average, same meaning (river-river, money-money): 0.766
average, different meaning (river-money):         0.462
```

{{FIG:p2_bank|Cosine similarity of BERT's output vectors for "bank". The two river sentences are close (0.747), the two money sentences are close (0.786), and every river and money pair is far apart (0.432 to 0.479). A static word embedding would give 1.000 everywhere.}}

The static row of the table cannot tell the two banks apart: it is literally the same vector. After 12 layers of looking at the neighbours, BERT's output vectors split cleanly into a "river" group and a "money" group. This is what "contextual" means, and it is what made ELMo, and then BERT, so useful.

**Use case.** A search engine that knows "bank" in "fishing spots on the river bank" is not about money will not show loan offers for that query.

## Fine-tuning approaches {§2.2}

> [!PAPER] · §2.2
> [![Section 2.2, Unsupervised Fine-tuning Approaches: the first works only pre-trained word embedding parameters. More recently, sentence or document encoders have been pre-trained from unlabeled text and fine-tuned for a supervised downstream task. The advantage is that few parameters need to be learned from scratch. OpenAI GPT achieved previously state-of-the-art results on many sentence-level tasks from the GLUE benchmark](/img/papers/bert/p2-finetune.png)](/img/papers/bert/p2-finetune.png)
> [![The paragraph continues on page 3: left-to-right language modeling and auto-encoder objectives have been used for pre-training such models](/img/papers/bert/p2-finetune2.png)](/img/papers/bert/p2-finetune2.png)
>
> **What it says:** the first works (Collobert and Weston, 2008) "only pre-trained word embedding parameters". Later, whole encoders were pre-trained on unlabeled text and "fine-tuned for a supervised downstream task" (Dai and Le, 2015; Howard and Ruder, 2018; Radford et al., 2018). The advantage: "few parameters need to be learned from scratch". This is partly why OpenAI GPT held the previous best results on many GLUE tasks. They were pre-trained with left-to-right language modelling and auto-encoder objectives.
>
> **What it means:**
>
> Think of buying a house instead of building one. The first buyers bought only bricks: early work pre-trained just the word vectors. Later work bought whole houses: the entire encoder was pre-trained, then fine-tuned for each task.
>
> This is the family BERT belongs to. BERT takes this recipe unchanged (pre-train everything, fine-tune everything) and only changes what happens during pre-training.

> [!DEFINITION] Supervised learning
> Learning from labelled examples: inputs paired with the right answers. Fine-tuning on a task is supervised. Pre-training on plain text is called **unsupervised** (or self-supervised), because the "answers" come from the text itself.

The key phrase is "**few parameters need to be learned from scratch**". With the feature-based approach, the whole task model above the features starts from random numbers and must learn from the task's small labelled set. With fine-tuning, almost every weight starts pre-trained; only a tiny output layer is new. Less to learn from scratch means less labelled data is needed. Howard and Ruder (ULMFiT, 2018) showed this for text classification with LSTMs. GPT showed it with a Transformer.

## Transfer learning from labelled data {§2.3}

> [!PAPER] · §2.3
> [![Section 2.3, Transfer Learning from Supervised Data: effective transfer from supervised tasks with large datasets, such as natural language inference and machine translation. Computer vision has shown the importance of transfer learning from large pre-trained models, where an effective recipe is to fine-tune models pre-trained with ImageNet](/img/papers/bert/p2-supervised.png)](/img/papers/bert/p2-supervised.png)
>
> **What it says:** models can also be pre-trained on a big **labelled** task and transferred: natural language inference (Conneau et al., 2017) and machine translation (McCann et al., 2017). In computer vision, "an effective recipe is to fine-tune models pre-trained with ImageNet".
>
> **What it means:**
>
> In vision, the ImageNet recipe was the model to copy. People rarely trained an image classifier from zero. They started from a network pre-trained on ImageNet. A small task, such as finding cracks in photos of roads, then needed far fewer labelled photos.
>
> Language had tried the same with labelled tasks, such as natural language inference and translation. The catch is that such datasets, though large, are far smaller than all the plain text in the world. Models such as GPT, and then BERT, used **unlabeled** text instead.

> [!DEFINITION] Transfer learning
> Reusing what a model learned on one task to do better on another task. Pre-training and fine-tuning is one form of transfer learning.

> [!DEFINITION] ImageNet
> A large collection of labelled photos (Deng et al., 2009) used to train image classifiers. A network pre-trained on ImageNet became the standard starting point for almost any vision task.

> [!DEFINITION] Machine translation (MT)
> Translating text from one language to another automatically.

{{FIG:p2_transfer|The transfer-learning recipe in vision and in language. Step 1, done once: pre-train a big network on a huge dataset (ImageNet's 1.2 million labelled photos; BERT's 3.3 billion words of unlabeled text). Step 2, done for every new task: start from a copy of those weights and fine-tune.}}

## BERT in two steps, with one architecture {§3}

Now Section 3, the description of BERT itself. It opens with the two steps. (Its main picture, Figure 1, is on [the next page](part-2-architecture-and-input.md).)

> [!PAPER] · §3
> [![The opening of Section 3: there are two steps in our framework, pre-training and fine-tuning. During pre-training the model is trained on unlabeled data over different pre-training tasks. For fine-tuning, the model is first initialized with the pre-trained parameters, and all of the parameters are fine-tuned using labeled data from the downstream tasks. Each downstream task has separate fine-tuned models](/img/papers/bert/p2-bert-intro.png)](/img/papers/bert/p2-bert-intro.png)
>
> **What it says:** "There are two steps in our framework: pre-training and fine-tuning." For fine-tuning, BERT starts from the pre-trained parameters and "all of the parameters are fine-tuned using labeled data from the downstream tasks". "Each downstream task has separate fine-tuned models", all starting from the same pre-trained parameters.
>
> **What it means:**
>
> Think of a cookery school. Every student first takes the same long general course. Then each one takes a short course for one job: bread, fish or cakes. At the end there are many cooks, each a separate copy of the same training.
>
> This fixes the vocabulary for the rest of the paper. One pre-training run, then one separate copy per task. The word "all" matters again: every parameter of the copy moves during fine-tuning, not only the new top layer.

The picture of the recipe above gives BERT's text as 3.3 billion words. That is 800 million from the books and 2,500 million from Wikipedia.

> [!TIP] Try it yourself
> Let $$a = (1, 2, 2)$$ and $$b = (2, 4, 4)$$. What is their cosine similarity? And for $$c = (2, -1, 0)$$ and $$a$$?

<details><summary>The answer</summary>

For $$a$$ and $$b$$: $$a \cdot b = 2 + 8 + 8 = 18$$, the lengths are 3 and 6, so the cosine is $$18/18 = 1$$. The vectors point the same way; the length does not count. For $$a$$ and $$c$$: $$2 - 2 + 0 = 0$$, so the cosine is 0.

</details>

> [!TAKEAWAYS] Key takeaways
> - **ELMo** computes a new vector for a word in every sentence. It lays the results of two one-way readers side by side.
> - In the real BERT, "bank" in two river sentences has a cosine of 0.747. A river bank and a money bank have 0.432 to 0.479.
> - **Fine-tuning** starts almost every weight from pre-training. Few weights must be learned from zero, so few labels are needed.
> - Vision had shown the way with ImageNet. GPT and BERT do the same for language, with text that nobody labelled.

## Check yourself

<details><summary>BERT also has a table with one row for each token. How can "bank" get different vectors?</summary>

The table is only the first step. Then 12 layers mix in the other words of the sentence. The output for "bank" depends on all of them.

</details>

<details><summary>Why does a feature-based model need more labels than a fine-tuned one?</summary>

Its task model starts from random numbers and must learn from the labels alone. In fine-tuning, only a small output layer starts from random numbers.

</details>

The history is clear now. Next we open the model: [what is BERT made of, and how large is it?](part-2-architecture-and-input.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [ELMo](https://arxiv.org/abs/1802.05365) · [ULMFiT](https://arxiv.org/abs/1801.06146) · [Semi-supervised sequence learning](https://arxiv.org/abs/1511.01432) · [CoVe](https://arxiv.org/abs/1708.00107) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

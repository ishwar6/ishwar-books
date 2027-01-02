---
title: "After BERT: Better Training and Smaller Models"
description: "The conclusion of the BERT paper, and the first answers to it: RoBERTa trains the same model longer, SpanBERT hides whole phrases, ALBERT shares its layers and DistilBERT learns from a teacher."
part: 6.1
covers: "§6 and later work"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

Somebody publishes a recipe for a very good cake, with all the amounts. Within a year, four kitchens have baked it. One simply bakes it longer. One makes it with half the ingredients. Is the new cake better because of a new idea, or because of more care?

That happened to BERT. This page first reads the short conclusion of the paper. Then it follows two of the four roads that others took: **train the same model better**, and **make it smaller**.

## The conclusion {§6}

> [!PAPER] · §6
> [![The conclusion of the BERT paper: rich, unsupervised pre-training is an integral part of many language understanding systems; these results enable even low-resource tasks to benefit from deep unidirectional architectures; our major contribution is further generalizing these findings to deep bidirectional architectures, allowing the same pre-trained model to successfully tackle a broad set of NLP tasks](/img/papers/bert/p6-conclusion.png)](/img/papers/bert/p6-conclusion.png)
>
> **What it says:** earlier work showed that "rich, unsupervised pre-training is an integral part of many language understanding systems", and that it lets "even low-resource tasks" benefit from "deep unidirectional architectures". BERT's "major contribution is further generalizing these findings to deep *bidirectional* architectures", so "the same pre-trained model" can handle "a broad set of NLP tasks".
>
> **What it means:**
>
> The authors describe their own contribution modestly. They did not invent pre-training or fine-tuning; GPT and others had already shown that both work. Their claim is narrower: they made the recipe work with a model that looks both ways, in every layer.
>
> Think of a recipe that cooks already knew was good, and one cook who changed a single ingredient. The conclusion names that ingredient: bidirectionality.

Three phrases need unpacking.

> [!DEFINITION] Transfer learning
> To learn something on one task and use it on a different task. Here, the model learns to fill in blanks, and then it judges reviews or answers questions. Pre-training followed by fine-tuning is transfer learning.

> [!DEFINITION] Low-resource task
> A task with only a few labelled examples. Collecting labels is slow and expensive, so many real tasks have only a few thousand, or even a few hundred. For example, the [RTE task](bert-the-glue-exam.md) has about 2,500 training examples.

**"Even low-resource tasks benefit from deep unidirectional architectures."** This sentence is about the work *before* BERT, mainly OpenAI GPT. GPT showed that a deep, left-to-right model, pre-trained on plain text, makes even small tasks work well. The task no longer has to teach the model language from scratch.

**"Our major contribution is further generalizing these findings to deep bidirectional architectures."** BERT keeps that recipe and changes one thing: the direction. The masked language model made it possible to pre-train a model that looks both ways in every layer. In the [paper's own tests](part-5-ablations.md), this one change brings the largest gain on four of five tasks.

**"The same pre-trained model."** One download, many tasks. This is the practical part of the conclusion, and it is why BERT spread so fast.

<figure class="fig"><svg viewBox="0 0 760 342" role="img" aria-label="A two by two grid. Columns: one direction or both directions. Rows: shallow (directions meet only at the end) or deep (every layer mixes context). ELMo is shallow and two-way, OpenAI GPT is deep and one-way, BERT is deep and two-way."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Where the conclusion puts BERT</text><text class="t-note" x="300.0" y="52.0" text-anchor="middle">one direction (left to right)</text><text class="t-note" x="580.0" y="52.0" text-anchor="middle">both directions</text><text class="t-note" x="118.0" y="132.0" text-anchor="end">shallow:</text><text class="t-muted" x="118.0" y="150.0" text-anchor="end">directions meet</text><text class="t-muted" x="118.0" y="166.0" text-anchor="end">only at the end</text><text class="t-note" x="118.0" y="262.0" text-anchor="end">deep:</text><text class="t-muted" x="118.0" y="280.0" text-anchor="end">every layer</text><text class="t-muted" x="118.0" y="296.0" text-anchor="end">mixes context</text><rect class="box" x="160.0" y="70.0" width="270.0" height="112.0" rx="12"/><text class="t-note" x="295.0" y="110.0" text-anchor="middle">a single one-way LSTM LM</text><text class="t-tick" x="295.0" y="134.0" text-anchor="middle">one direction, nothing to join</text><text class="t-tick" x="295.0" y="152.0" text-anchor="middle"></text><rect class="box-2" x="440.0" y="70.0" width="270.0" height="112.0" rx="12"/><text class="t-note" x="575.0" y="110.0" text-anchor="middle">ELMo (Peters et al., 2018a)</text><text class="t-tick" x="575.0" y="134.0" text-anchor="middle">a left LSTM + a right LSTM,</text><text class="t-tick" x="575.0" y="152.0" text-anchor="middle">outputs concatenated at the top</text><rect class="box-1" x="160.0" y="200.0" width="270.0" height="112.0" rx="12"/><text class="t-note" x="295.0" y="240.0" text-anchor="middle">OpenAI GPT (Radford et al., 2018)</text><text class="t-tick" x="295.0" y="264.0" text-anchor="middle">deep Transformer, left context only:</text><text class="t-tick" x="295.0" y="282.0" text-anchor="middle">"deep unidirectional architectures"</text><rect class="box-on" x="440.0" y="200.0" width="270.0" height="112.0" rx="12"/><text class="t-note" x="575.0" y="240.0" text-anchor="middle">BERT (this paper)</text><text class="t-tick" x="575.0" y="264.0" text-anchor="middle">deep Transformer, both sides in all</text><text class="t-tick" x="575.0" y="282.0" text-anchor="middle">layers: "deep bidirectional"</text><line class="path" x1="432.0" y1="256.0" x2="446.0" y2="256.0" marker-end="url(#ah-on)"/><text class="t-muted" x="440.0" y="330.0" text-anchor="middle">the step the conclusion calls "our major contribution"</text></svg><figcaption>Where the conclusion places BERT. Two questions: does the model read one direction or both, and do the directions meet only at the end (shallow) or in every layer (deep)? ELMo is both-directions but shallow; OpenAI GPT is deep but one-directional; BERT is the first that is deep and bidirectional, which the conclusion calls "our major contribution".</figcaption></figure>

## What happened next

The code and the weights were public within weeks, so other researchers could build on them. The years 2019 and 2020 brought a wave of follow-up models.

<figure class="fig"><svg viewBox="0 0 760 430" role="img" aria-label="A timeline from the Transformer in 2017 to ModernBERT in 2024: BERT in October 2018, then a wave of follow-up models in 2019 and 2020."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="edge-dim" x1="130.0" y1="20.0" x2="130.0" y2="396.0"/><text class="t-tick" x="112.0" y="30.0" text-anchor="end">Jun 2017</text><rect class="box" x="124.0" y="20.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="31.0" text-anchor="start">Transformer</text><text class="t-muted" x="410.0" y="31.0" text-anchor="start">the architecture BERT is built from</text><text class="t-tick" x="112.0" y="60.0" text-anchor="end">Oct 2018</text><rect class="box-on" x="124.0" y="50.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="61.0" text-anchor="start">BERT</text><text class="t-muted" x="410.0" y="61.0" text-anchor="start">this paper: deep bidirectional pre-training</text><text class="t-tick" x="112.0" y="90.0" text-anchor="end">Jun 2019</text><rect class="box-3" x="124.0" y="80.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="91.0" text-anchor="start">BERT wins NAACL best long paper</text><text class="t-muted" x="410.0" y="91.0" text-anchor="start">the conference where it was published</text><text class="t-tick" x="112.0" y="120.0" text-anchor="end">Jun 2019</text><rect class="box-1" x="124.0" y="110.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="121.0" text-anchor="start">XLNet</text><text class="t-muted" x="410.0" y="121.0" text-anchor="start">bidirectional context without [MASK]</text><text class="t-tick" x="112.0" y="150.0" text-anchor="end">Jul 2019</text><rect class="box-1" x="124.0" y="140.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="151.0" text-anchor="start">RoBERTa</text><text class="t-muted" x="410.0" y="151.0" text-anchor="start">same model, trained better; drops NSP</text><text class="t-tick" x="112.0" y="180.0" text-anchor="end">Jul 2019</text><rect class="box-1" x="124.0" y="170.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="181.0" text-anchor="start">SpanBERT</text><text class="t-muted" x="410.0" y="181.0" text-anchor="start">masks whole spans of words</text><text class="t-tick" x="112.0" y="210.0" text-anchor="end">Aug 2019</text><rect class="box-1" x="124.0" y="200.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="211.0" text-anchor="start">Sentence-BERT</text><text class="t-muted" x="410.0" y="211.0" text-anchor="start">turns BERT into a sentence-embedding model</text><text class="t-tick" x="112.0" y="240.0" text-anchor="end">Sep 2019</text><rect class="box-1" x="124.0" y="230.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="241.0" text-anchor="start">ALBERT</text><text class="t-muted" x="410.0" y="241.0" text-anchor="start">far fewer parameters; sentence order instead of NSP</text><text class="t-tick" x="112.0" y="270.0" text-anchor="end">Oct 2019</text><rect class="box-1" x="124.0" y="260.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="271.0" text-anchor="start">DistilBERT</text><text class="t-muted" x="410.0" y="271.0" text-anchor="start">40% smaller, 60% faster, keeps 97%</text><text class="t-tick" x="112.0" y="300.0" text-anchor="end">Oct 2019</text><rect class="box-3" x="124.0" y="290.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="301.0" text-anchor="start">BERT in Google Search</text><text class="t-muted" x="410.0" y="301.0" text-anchor="start">"one in 10 searches in the U.S. in English"</text><text class="t-tick" x="112.0" y="330.0" text-anchor="end">Mar 2020</text><rect class="box-1" x="124.0" y="320.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="331.0" text-anchor="start">ELECTRA</text><text class="t-muted" x="410.0" y="331.0" text-anchor="start">learns from every token, not just the masked 15%</text><text class="t-tick" x="112.0" y="360.0" text-anchor="end">Jun 2020</text><rect class="box-1" x="124.0" y="350.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="361.0" text-anchor="start">DeBERTa</text><text class="t-muted" x="410.0" y="361.0" text-anchor="start">separate vectors for content and position</text><text class="t-tick" x="112.0" y="390.0" text-anchor="end">Dec 2024</text><rect class="box-1" x="124.0" y="380.0" width="12.0" height="12.0" rx="3"/><text class="t-note" x="150.0" y="391.0" text-anchor="start">ModernBERT</text><text class="t-muted" x="410.0" y="391.0" text-anchor="start">8192-token inputs, 2 trillion training tokens</text><text class="t-muted" x="20.0" y="418.0" text-anchor="start">Dates are first arXiv versions, except the award (NAACL, June 2019) and the Search post (25 October 2019).</text></svg><figcaption>From the Transformer to ModernBERT. Most dates are the month of the first arXiv version; the award and the Search post have their own dates. The short notes name the main change.</figcaption></figure>

Two events show how quickly BERT mattered outside research:

- In June 2019 the paper won the **Best Long Paper** award at NAACL 2019, the conference where it was published.
- On 25 October 2019, Google wrote that BERT "will help Search better understand one in 10 searches in the U.S. in English". The same post says Google also applied a BERT model to improve featured snippets "in the two dozen countries where this feature is available".

> [!DEFINITION] Featured snippet
> The short answer box that a search engine sometimes shows above the normal results, quoted from a web page.

The follow-up models changed BERT in four directions. This page covers the first two: better training and smaller models. [The next one](bert-todays-encoders.md) covers better masks and new uses.

## Train the same model better: RoBERTa and SpanBERT

> [!DEFINITION] Hyperparameter
> A setting that people choose before the training. The model does not learn it. Examples are the batch size, the learning rate and the number of steps.

**RoBERTa** (Liu et al., July 2019) is a careful replication of BERT. Its abstract says plainly: "We find that BERT was significantly undertrained." The architecture is the **same**. They changed the training in four ways: "(1) training the model longer, with bigger batches, over more data; (2) removing the next sentence prediction objective; (3) training on longer sequences; and (4) dynamically changing the masking pattern applied to the training data."

They trained on over 160GB of text instead of BERT's 16GB (Wikipedia plus books, in their measurement).

> [!PAPER] Liu et al. (2019), RoBERTa · Abstract
> [![The RoBERTa abstract: a replication study of BERT pretraining that measures the impact of key hyperparameters and training data size; we find that BERT was significantly undertrained, and can match or exceed the performance of every model published after it](/img/papers/bert/p6-roberta.png)](/img/papers/bert/p6-roberta.png)
>
> **What it says:** "We find that BERT was significantly undertrained, and can match or exceed the performance of every model published after it."
>
> **What it means:**
>
> "Undertrained" means the model could have learned more, but training stopped too early. It is like judging a runner after only half of the training plan. The architecture was fine; the training recipe had room to grow.
>
> RoBERTa came from another lab (Facebook AI), nine months after BERT. With the same architecture and better training, it matched or beat every model published up to then. This is why later "BERT-style" models usually mean RoBERTa-style training.

> [!DEFINITION] Dynamic masking
> Choosing new positions to mask every time a sentence is shown to the model. The original BERT pipeline chose the masked positions once, when the training data was prepared (RoBERTa calls this "static" masking). RoBERTa notes that BERT's data was duplicated 10 times "so that each sequence is masked in 10 different ways over the 40 epochs of training", so each fixed mask was still seen several times.

The NSP result is interesting, because it seems to contradict [BERT's own Table 5](part-5-ablations.md), where removing NSP hurt. RoBERTa found that "removing the NSP loss matches or slightly improves downstream task performance". They offer a possible reason: "the original BERT implementation may only have removed the loss term while still retaining the SEGMENT-PAIR input format". In other words, BERT's "No NSP" model still trained on pairs of shorter text pieces; RoBERTa's trained on long, full blocks of text. Both results can be true, because they removed NSP in different ways.

**SpanBERT** (Joshi et al., July 2019) masks "contiguous random spans, rather than random tokens", and gains most on "span selection tasks such as question answering and coreference resolution". Its abstract reports 94.6 F1 on SQuAD 1.1 and 88.7 on SQuAD 2.0, "with the same training data and model size as BERT-large".

(In SQuAD, the model marks the answer in a text, and F1 scores the overlap with the right answer, up to 100. Coreference resolution means finding which words point to the same person or thing.)

## Make it smaller: ALBERT and DistilBERT

**ALBERT** (Lan et al., September 2019) uses "two parameter-reduction techniques":

> [!PAPER] Lan et al. (2019), ALBERT · Abstract
> [![The ALBERT abstract: two parameter-reduction techniques to lower memory consumption and increase the training speed of BERT, and a self-supervised loss that focuses on modeling inter-sentence coherence](/img/papers/bert/p6-albert.png)](/img/papers/bert/p6-albert.png)
>
> **What it says:** "two parameter-reduction techniques to lower memory consumption and increase the training speed of BERT", plus "a self-supervised loss that focuses on modeling inter-sentence coherence".
>
> **What it means:**
>
> ALBERT is a Google follow-up aimed at size. The first half of the sentence is about memory and speed: two techniques make the model much smaller.
>
> The second half is about a pre-training task. The new loss on "inter-sentence coherence" replaces NSP, the part of BERT that later work found weakest.

- **factorized embedding parameterization**: the big vocabulary table is split into two smaller matrices, so its size grows only a little when the hidden size grows;
- **cross-layer parameter sharing**: all layers share the same weights, so the size no longer grows with the depth.

ALBERT also replaces NSP with **sentence-order prediction (SOP)**, a task about "inter-sentence coherence": are these two consecutive pieces in the right order or swapped? The paper describes it as designed to address "the ineffectiveness" of NSP. Their example of the size saving: "ALBERT-large has about 18x fewer parameters compared to BERT-large, 18M versus 334M".

> [!DEFINITION] Knowledge distillation
> Training a small "student" model to copy the outputs of a big "teacher" model. The student learns from the teacher's full probability lists, not just from the right answers, which is a richer signal.

**DistilBERT** (Sanh et al., October 2019) uses distillation during pre-training. Its abstract: "it is possible to reduce the size of a BERT model by 40%, while retaining 97% of its language understanding capabilities and being 60% faster."

> [!PAPER] Sanh et al. (2019), DistilBERT · Abstract
> [![The DistilBERT abstract: knowledge distillation during the pre-training phase reduces the size of a BERT model by 40 percent while retaining 97 percent of its language understanding capabilities and being 60 percent faster](/img/papers/bert/p6-distilbert.png)](/img/papers/bert/p6-distilbert.png)
>
> **What it says:** "knowledge distillation during the pre-training phase" makes it possible "to reduce the size of a BERT model by 40%, while retaining 97% of its language understanding capabilities and being 60% faster".
>
> **What it means:**
>
> DistilBERT is a Hugging Face follow-up aimed at speed. Think of a student who learns from a teacher's full notes, not only from the answer key. The small model learns to copy the big one during pre-training.
>
> The result is a much cheaper model to run, for a small loss in quality: 40% smaller, 60% faster, and 97% of the language understanding. We check the size claim next and show what distillation trains on.

The distillation loss, for one masked position, compares the student's probabilities $$s$$ with the teacher's $$t$$ over the vocabulary:

$$
\mathcal{L}_{\text{hard}} = -\log s(y), \qquad \mathcal{L}_{\text{soft}} = -\sum_{w} t(w) \log s(w)
$$

where $$y$$ is the true word and the sum runs over every word $$w$$ of the vocabulary. The hard loss only rewards the right answer; the soft loss also rewards giving the teacher's runner-ups some probability. (DistilBERT adds the masked-LM loss and a cosine loss on the hidden vectors. Here we show only the idea.) Measured on "i went to the [MASK] to deposit my paycheck." ([`bert_part6_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part6_math.py)):

```text
encoder parameters: teacher 108,891,648 (12 layers), student 66,362,880 (6 layers), ratio 0.609
teacher top 5: bank 0.901, office 0.009, store 0.008, teller 0.008, atm 0.006
student top 5: bank 0.365, store 0.035, mall 0.025, hotel 0.022, supermarket 0.020
hard-label loss  -log s(bank)               = 1.009
soft-target loss -sum_w t(w) log s(w)       = 1.467   (teacher entropy, the smallest possible value: 0.774)
```

The student has 0.609 of the teacher's encoder weights, the "40% smaller" of the abstract. The soft loss can never go below the teacher's own **entropy** (0.774 here), reached only when the student copies the teacher exactly.

<figure class="fig"><svg viewBox="0 0 760 276" role="img" aria-label="The same blank through a teacher (BERT-base) and a student (DistilBERT). The teacher puts 0.901 on bank, the student 0.365. Distillation trains the student to match the teacher's whole list of probabilities, not only the one right word."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Distillation: the student learns from the teacher's whole probability list</text><text class="t-mono" x="20.0" y="44.0" text-anchor="start">i went to the [MASK] to deposit my paycheck.</text><text class="t-title" x="20.0" y="82.0" text-anchor="start">teacher: BERT-base (108.9M encoder weights)</text><text class="t-tick t-strong" x="92.0" y="108.0" text-anchor="end">bank</text><g class="mark"><title>bank: 0.901</title><rect class="s1" x="100.0" y="95.0" width="189.3" height="16.0" rx="3"/></g><text class="t-val" x="295.3" y="108.0" text-anchor="start">0.901</text><text class="t-tick" x="92.0" y="132.0" text-anchor="end">office</text><g class="mark"><title>office: 0.009</title><rect class="s1" x="100.0" y="119.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="132.0" text-anchor="start">0.009</text><text class="t-tick" x="92.0" y="156.0" text-anchor="end">store</text><g class="mark"><title>store: 0.008</title><rect class="s1" x="100.0" y="143.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="156.0" text-anchor="start">0.008</text><text class="t-tick" x="92.0" y="180.0" text-anchor="end">teller</text><g class="mark"><title>teller: 0.008</title><rect class="s1" x="100.0" y="167.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="180.0" text-anchor="start">0.008</text><text class="t-tick" x="92.0" y="204.0" text-anchor="end">atm</text><g class="mark"><title>atm: 0.006</title><rect class="s1" x="100.0" y="191.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="108.0" y="204.0" text-anchor="start">0.006</text><text class="t-title" x="400.0" y="82.0" text-anchor="start">student: DistilBERT (66.4M)</text><text class="t-tick t-strong" x="482.0" y="108.0" text-anchor="end">bank</text><g class="mark"><title>bank: 0.365</title><rect class="s2" x="490.0" y="95.0" width="76.6" height="16.0" rx="3"/></g><text class="t-val" x="572.6" y="108.0" text-anchor="start">0.365</text><text class="t-tick" x="482.0" y="132.0" text-anchor="end">store</text><g class="mark"><title>store: 0.035</title><rect class="s2" x="490.0" y="119.0" width="7.4" height="16.0" rx="3"/></g><text class="t-val" x="503.4" y="132.0" text-anchor="start">0.035</text><text class="t-tick" x="482.0" y="156.0" text-anchor="end">mall</text><g class="mark"><title>mall: 0.025</title><rect class="s2" x="490.0" y="143.0" width="5.2" height="16.0" rx="3"/></g><text class="t-val" x="501.2" y="156.0" text-anchor="start">0.025</text><text class="t-tick" x="482.0" y="180.0" text-anchor="end">hotel</text><g class="mark"><title>hotel: 0.022</title><rect class="s2" x="490.0" y="167.0" width="4.6" height="16.0" rx="3"/></g><text class="t-val" x="500.6" y="180.0" text-anchor="start">0.022</text><text class="t-tick" x="482.0" y="204.0" text-anchor="end">supermarket</text><g class="mark"><title>supermarket: 0.020</title><rect class="s2" x="490.0" y="191.0" width="4.2" height="16.0" rx="3"/></g><text class="t-val" x="500.2" y="204.0" text-anchor="start">0.020</text><text class="t-mono" x="20.0" y="236.0" text-anchor="start">hard label only:  −log s(bank) = 1.009</text><text class="t-mono" x="20.0" y="258.0" text-anchor="start">soft targets:     −Σ t(w) log s(w) = 1.467   (smallest possible: the teacher's entropy, 0.774)</text></svg><figcaption>Distillation on one sentence. The teacher (BERT-base) puts 0.901 on "bank" and small amounts on office, store, teller, atm. The student (DistilBERT) also picks "bank" but with 0.365. Training on the teacher's whole list (soft targets) gives the student more to learn from than the single right answer.</figcaption></figure>

> [!DEFINITION] Entropy
> How spread out a probability list is: $$-\sum_w t(w) \log t(w)$$. 0 for a list that puts everything on one word; larger when the probability is spread over many words.

**The soft loss by hand.** Take a vocabulary of three words. The teacher says $$t = (0.7, 0.2, 0.1)$$ and the student $$s = (0.5, 0.3, 0.2)$$. The first word is the right one.

- Hard loss: $$-\ln 0.5 = 0.693$$. Only the first word counts.
- Soft loss: $$-(0.7 \ln 0.5 + 0.2 \ln 0.3 + 0.1 \ln 0.2) = 0.485 + 0.241 + 0.161 = 0.887$$.
- The teacher's own entropy, the smallest possible value: $$0.802$$.

The student can still gain $$0.887 - 0.802 = 0.085$$. At that point it has copied the teacher.

> [!TIP] Try it yourself
> ALBERT splits the vocabulary table into two. Take 30,000 words, hidden size 1,024 and a small size of 128. How many numbers has the one large table? How many have the two small ones together?

<details><summary>The answer</summary>

One table: $$30{,}000 \times 1{,}024 = 30{,}720{,}000$$. Two tables: $$30{,}000 \times 128 + 128 \times 1{,}024 = 3{,}971{,}072$$. That is about 7.7 times fewer.

</details>

> [!TAKEAWAYS] Key takeaways
> - The paper claims one thing in its conclusion: pre-training also works for **deep bidirectional** models.
> - **RoBERTa** keeps the architecture and trains longer, on ten times more text, without next sentence prediction. It matched or beat every model published between BERT and itself.
> - **SpanBERT** hides whole phrases instead of single tokens.
> - **ALBERT** shares one set of weights over all layers: 18M parameters instead of 334M.
> - **DistilBERT** copies the probability lists of a teacher: 40% smaller, 60% faster, 97% of the language understanding.

## Check yourself

<details><summary>BERT's own test said that next sentence prediction helps. RoBERTa found that it does not. How can both be right?</summary>

They removed it in different ways. RoBERTa suspects that BERT still trained on pairs of short pieces, only without the loss. RoBERTa trained on full blocks of text.

</details>

<details><summary>Why does a soft target teach more than a hard one?</summary>

It says how good each wrong word would have been. A hard target says only which word was right.

</details>

<details><summary>What is dynamic masking?</summary>

New positions are hidden each time a sentence is shown. BERT chose them once, when it prepared the data.

</details>

Two roads are left: repair the masked language model, and use BERT in a new way. Next: [today's encoders](bert-todays-encoders.md).

The numbers of the teacher and the student come from [`bert_part6_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part6_math.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [RoBERTa](https://arxiv.org/abs/1907.11692) · [SpanBERT](https://arxiv.org/abs/1907.10529) · [ALBERT](https://arxiv.org/abs/1909.11942) · [DistilBERT](https://arxiv.org/abs/1910.01108) · [Distillation](https://arxiv.org/abs/1503.02531) · [Google on BERT in Search](https://blog.google/products/search/search-language-understanding-bert/) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)


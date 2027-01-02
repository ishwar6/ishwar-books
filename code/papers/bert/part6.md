---
title: "After BERT: Better Training and Smaller Models"
description: "The conclusion of the BERT paper, and the first answers to it: RoBERTa trains the same model longer, SpanBERT hides whole phrases, ALBERT shares its layers and DistilBERT learns from a teacher."
part: 6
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

{{FIG:p6_quadrant|Where the conclusion places BERT. Two questions: does the model read one direction or both, and do the directions meet only at the end (shallow) or in every layer (deep)? ELMo is both-directions but shallow; OpenAI GPT is deep but one-directional; BERT is the first that is deep and bidirectional, which the conclusion calls "our major contribution".}}

## What happened next

The code and the weights were public within weeks, so other researchers could build on them. The years 2019 and 2020 brought a wave of follow-up models.

{{FIG:p6_timeline|From the Transformer to ModernBERT. Most dates are the month of the first arXiv version; the award and the Search post have their own dates. The short notes name the main change.}}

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

{{FIG:p6_distill|Distillation on one sentence. The teacher (BERT-base) puts 0.901 on "bank" and small amounts on office, store, teller, atm. The student (DistilBERT) also picks "bank" but with 0.365. Training on the teacher's whole list (soft targets) gives the student more to learn from than the single right answer.}}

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

<!--PAGE
slug: bert-todays-encoders
title: "Today's Encoders: Repaired Masks and Sentence Vectors"
description: "XLNet, ELECTRA and DeBERTa repair the masked language model. Sentence-BERT gives each text one vector, which we test on six pairs. ModernBERT reads 8,192 tokens. And where such models work today."
covers: "later work, and §3.1, footnote 6"
-->

A help page has 10,000 questions. You want to find the two that ask the same thing. If BERT must read every pair together, it has to run about 50 million times. Is there a way to run it only 10,000 times?

There is, and it is one of several repairs that others made to BERT after 2018. This page reads three of them. Some models have a better lesson than `[MASK]`. Some give one vector for each text. And one is a modern BERT. At the end we see where such models work today.

## Fix the masked language model: XLNet, ELECTRA and DeBERTa

The masked LM has weak spots, and later papers named them directly. [BERT's limits](bert-what-it-cannot-do.md) goes through them.

**XLNet** (Yang et al., June 2019) says that "relying on corrupting the input with masks, BERT neglects dependency between the masked positions and suffers from a pretrain-finetune discrepancy". XLNet keeps bidirectional context but predicts words in many different random orders instead of using `[MASK]`.

> [!PAPER] Yang et al. (2019), XLNet · Abstract
> [![The XLNet abstract: relying on corrupting the input with masks, BERT neglects dependency between the masked positions and suffers from a pretrain-finetune discrepancy; XLNet is a generalized autoregressive pretraining method that maximizes the expected likelihood over all permutations of the factorization order](/img/papers/bert/p6-xlnet.png)](/img/papers/bert/p6-xlnet.png)
>
> **What it says:** BERT "neglects dependency between the masked positions and suffers from a pretrain-finetune discrepancy". XLNet instead maximises the likelihood "over all permutations of the factorization order".
>
> **What it means:**
>
> XLNet, from CMU and Google, names two of BERT's weaknesses in one sentence. "Neglects dependency between the masked positions" means that BERT fills two blanks without knowing what it put in the other. "Pretrain-finetune discrepancy" means that `[MASK]` appears in training but never in real use.
>
> We measure the separate blanks [on the real model](bert-what-it-cannot-do.md#limit-4-two-blanks-are-filled-separately). The BERT paper itself admits that `[MASK]` is missing in real use. XLNet's own fix is to predict the words in many random orders, so it never needs `[MASK]`.

**ELECTRA** (Clark et al., March 2020) points at a different cost: BERT only learns from the masked tokens. ELECTRA replaces some tokens with "plausible alternatives sampled from a small generator network", then trains the main model to say, for every token, whether it was replaced. This is "more efficient than MLM because the task is defined over all input tokens rather than just the small subset that was masked out". Its abstract gives an example: "we train a model on one GPU for 4 days that outperforms GPT (trained using 30x more compute) on the GLUE natural language understanding benchmark".

> [!PAPER] Clark et al. (2020), ELECTRA · Abstract
> [![The ELECTRA abstract: replaced token detection; instead of masking, corrupt the input by replacing some tokens with plausible alternatives from a small generator network, then train a discriminator that predicts whether each token was replaced; more efficient than MLM because the task is defined over all input tokens rather than just the small subset that was masked out](/img/papers/bert/p6-electra.png)](/img/papers/bert/p6-electra.png)
>
> **What it says:** "replaced token detection": a small generator fills some positions with plausible words, and the main model judges every token, original or replaced. This is efficient "because the task is defined over all input tokens rather than just the small subset that was masked out".
>
> **What it means:**
>
> Think of two kinds of reading test. In BERT's test, a few words of a page are blacked out, and the model must guess them. In ELECTRA's test, a few words were quietly swapped, and the main model must check every word.
>
> So every position gives a training signal, not only the 15% that were masked. ELECTRA comes from Stanford and Google.

{{FIG:p6_electra|ELECTRA in three steps. Mask a few tokens; a small generator fills them ("chef" guessed right, "soup" plausible but wrong); the main model labels every token as original or replaced. BERT learns from 2 of these 5 positions, ELECTRA's main model from all 5.}}

**DeBERTa** (He et al., June 2020) changes attention itself: "each word is represented using two vectors that encode its content and position", instead of one vector that adds them together [as BERT does](bert-three-vectors-in-one-out.md).

## Use it differently: Sentence-BERT, and a modern BERT

**Sentence-BERT** (Reimers and Gurevych, August 2019) fixed a problem that the BERT paper names in footnote 6. Without fine-tuning, BERT's `[CLS]` vector is not a good sentence vector. Sentence-BERT says that averaging BERT's outputs or using the `[CLS]` output "yields rather bad sentence embeddings, often worse than averaging GloVe embeddings". (GloVe is an older method with one fixed vector for each word.) It fine-tunes BERT so that sentences with similar meanings get similar vectors. We test this ourselves next.

> [!PAPER] Reimers and Gurevych (2019), Sentence-BERT · Abstract
> [![The Sentence-BERT abstract: finding the most similar pair in 10,000 sentences requires about 50 million inference computations, about 65 hours, with BERT; SBERT uses siamese and triplet networks to derive semantically meaningful sentence embeddings that can be compared using cosine-similarity, reducing this to about 5 seconds](/img/papers/bert/p6-sbert.png)](/img/papers/bert/p6-sbert.png)
>
> **What it says:** with BERT reading every pair together, finding the most similar pair among 10,000 sentences "requires about 50 million inference computations (~65 hours)". SBERT produces "semantically meaningful sentence embeddings that can be compared using cosine-similarity", which cuts this "to about 5 seconds".
>
> **What it means:**
>
> Where does 50 million come from? It is the number of pairs: $$10{,}000 \times 9{,}999 / 2 \approx 5 \times 10^7$$. If BERT must read each pair together, that is 50 million BERT runs.
>
> Sentence-BERT gives each sentence its own vector instead. That turns the job into 10,000 BERT runs plus cheap cosine comparisons. This is what made BERT useful for search and similarity.

{{FIG:p6_crossbi|Two ways to compare texts. Cross-encoder (BERT as in the paper): read the query and the passage together, one score per pair; accurate, but one BERT run for every pair. Bi-encoder (Sentence-BERT): one vector per text, compared by cosine; passage vectors can be computed once, ahead of time.}}

{{SCENE:pp_bt_pairs|Twelve texts, compared in two ways. If BERT reads every pair, each line is one run. If each text gets its own vector, 12 runs are enough. Watch the circle fill up, then switch.}}

## Does BERT have a sentence vector? {§3.1}

> [!PAPER] · §3.1, footnote 6
> [![Footnote 6: the vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP](/img/papers/bert/p6-footnote6.png)](/img/papers/bert/p6-footnote6.png)
>
> **What it says:** "The vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP."
>
> **What it means:**
>
> The `[CLS]` vector was trained for one job: to say whether sentence B follows sentence A. Nobody trained it to put similar sentences close together. So, without fine-tuning, it is not a summary of meaning.
>
> Many people still take BERT's `[CLS]` vector as "the meaning of the sentence". The paper warns against exactly that, and our measurement shows why.

> [!DEFINITION] Cosine similarity
> A score for how much two vectors point the same way: 1 means the same direction, and 0 means a right angle. A negative score means that they point away from each other. It is the standard way to compare sentence vectors.

The formula, $$\cos(a, b) = a \cdot b \,/\, (\lVert a \rVert \lVert b \rVert)$$, on one real pair of `[CLS]` vectors:

```text
a = C("A man is playing a guitar."), b = C("A person is making music."), each with 768 numbers
a . b = 199.086;  |a| = 15.498;  |b| = 15.086
cos = a . b / (|a| |b|) = 199.086 / (15.498 x 15.086) = 0.851   (torch: 0.851)
toy check in 2-D: a = (3, 4), b = (4, 3): a . b = 24, |a| = |b| = 5, cos = 24 / 25 = 0.96
```

{{FIG:p6_cosine|Cosine similarity is the angle between two vectors. Toy, in 2-D: (3, 4) and (4, 3) have cos 0.96. Real, in 768-D: the raw [CLS] vectors of "A man is playing a guitar." and "A person is making music." have cos 0.851.}}

> [!DEFINITION] Sentence embedding
> One vector for a whole sentence, built so that sentences with similar meanings get vectors that point in similar directions. Search engines and chat-with-your-documents systems compare such vectors to find related text.

We compared six sentence pairs, three related and three unrelated, with three kinds of vector:

- **raw BERT [CLS]**: the vector C of `bert-base-uncased`, as the footnote warns against;
- **raw BERT, mean of tokens**: the average of all of BERT's output vectors;
- **all-MiniLM-L6-v2**: a public model from the Sentence-BERT authors' library. It has BERT's architecture, but it is small: 6 layers, 384 numbers per token and 22.7M parameters. By its model card, it was fine-tuned on over 1 billion sentence pairs to make similar sentences close.

```text
   pair (R = related, U = unrelated)                                   raw [CLS]  raw mean  MiniLM
   R A man is playing a guitar.   | A person is making music.              0.851     0.746   0.590
   R How do I reset my password?  | I forgot my login details.             0.929     0.672   0.541
   R The weather is lovely today. | It is sunny and warm outside.          0.951     0.857   0.705
   U A man is playing a guitar.   | The stock market fell sharply.         0.776     0.584  -0.064
   U How do I reset my password?  | Penguins live in Antarctica.           0.795     0.517  -0.035
   U The weather is lovely today. | He parked the truck in the garage.     0.873     0.598   0.013
   average related / unrelated:  raw [CLS] 0.910 / 0.815,  raw mean 0.758 / 0.566,  MiniLM 0.612 / -0.029
```

{{FIG:p6_similarity|The same numbers as a picture. With raw BERT's [CLS] vector, every pair looks similar (0.776 to 0.951), and an unrelated pair (0.873) scores higher than a related one (0.851). The model fine-tuned for similarity puts all unrelated pairs near 0 and all related pairs above 0.5.}}

What the numbers say:

- **Raw [CLS] says everything is similar.** Even "the weather is lovely" and "he parked the truck in the garage" get 0.873, higher than the related guitar pair (0.851). You cannot pick a threshold that separates the two groups. The footnote is right.
- **Averaging BERT's outputs is better, but the gap is narrow**: related pairs average 0.758 and unrelated 0.566. The lowest related pair has 0.672, and the highest unrelated pair 0.598.
- **A model fine-tuned for similarity separates them clearly**: unrelated pairs score between -0.064 and 0.013, related pairs between 0.541 and 0.705.

This is only six pairs, so treat it as an illustration, not a benchmark. Sentence-BERT's paper measures the same effect on standard similarity datasets.

**ModernBERT** (Warner et al., December 2024) shows the idea is still alive. It calls encoder-only models like BERT "the workhorse of numerous production pipelines", and brings modern training to them: "Trained on 2 trillion tokens with a native 8192 sequence length". Compare that with BERT's 512 tokens.

> [!PAPER] Warner et al. (2024), ModernBERT · Abstract
> [![The ModernBERT abstract: encoder-only transformer models such as BERT are the workhorse of numerous production pipelines; ModernBERT is trained on 2 trillion tokens with a native 8192 sequence length](/img/papers/bert/p6-modernbert.png)](/img/papers/bert/p6-modernbert.png)
>
> **What it says:** encoders like BERT are "the workhorse of numerous production pipelines". ModernBERT is "Trained on 2 trillion tokens with a native 8192 sequence length".
>
> **What it means:**
>
> ModernBERT is a 2024 encoder from Answer.AI, LightOn and others. Six years after BERT, the same design is still in production use, now with modern training.
>
> The context length is the clearest change: 8,192 tokens against BERT's 512, which is 16 times more. [The limit of 512](bert-what-it-cannot-do.md#limit-1-at-most-512-tokens) shows why that matters.

{{FIG:p6_family|Which follow-up attacks which weakness. 512-token wall: ModernBERT (8,192 tokens). [MASK] mismatch: XLNet, ELECTRA. Only 15% of tokens teach: ELECTRA. Blanks filled independently: XLNet. No sentence vector: Sentence-BERT. Too big or slow: ALBERT, DistilBERT. Undertrained recipe: RoBERTa, SpanBERT.}}

## How BERT-style models are used today

Large chatbots get the headlines, but small encoders like BERT do a lot of quiet work. They are fast and cheap to run on every piece of text. ModernBERT's authors call them "the workhorse of numerous production pipelines". Typical jobs:

- **Classification**: spam or not, which team should handle this support ticket, is this review positive. This is the [GLUE recipe](part-4-fine-tuning-and-results.md): `[CLS]` vector, one layer, fine-tune.
- **Finding names and things (NER)**: people, places, products, drug names in text. Each token gets its own label.
- **Search and retrieval**: sentence-embedding models in the Sentence-BERT line turn every document into a vector once, then compare vectors at search time. This is how many "chat with your documents" systems find the right passages.
- **Reranking**: a **cross-encoder** reads the question and one candidate passage together, exactly like BERT's sentence pairs, and scores how well they match. Sentence-BERT describes BERT itself as a cross-encoder: "Two sentences are passed to the transformer network". It is accurate but slow, so it is used to re-order a short list found by the faster vector search.

> [!DEFINITION] Cross-encoder and bi-encoder
> A **cross-encoder** reads two texts together in one input (like BERT's sentence A and sentence B) and outputs one score. A **bi-encoder** turns each text into its own vector separately, so vectors can be computed ahead of time and compared quickly. Sentence-BERT made BERT into a good bi-encoder.

Here is the NER use case with a real public checkpoint, `dslim/bert-base-NER`. By its model card, it is `bert-base-cased`, fine-tuned on the CoNLL-2003 dataset. That is the NER task of the paper's Section 5.3. It has four types: person (PER), location (LOC), organisation (ORG) and miscellaneous (MISC).

```python
from transformers import pipeline
ner = pipeline("ner", model="dslim/bert-base-NER", aggregation_strategy="simple")
ner("Ada Lovelace was born in London and worked with Charles Babbage on the Analytical Engine.")
```

```text
4. Named entities with dslim/bert-base-NER (BERT-base-cased fine-tuned on CoNLL-2003)
   Ada Lovelace was born in London and worked with Charles Babbage on the Analytical Engine.
     Ada Lovelace           PER   0.999
     London                 LOC   0.999
     Charles Babbage        PER   0.932
     Analy                  ORG   0.723
     Engine                 ORG   0.781
   token by token, for "Analytical Engine":
     Ana                    B-ORG  0.901
     ##ly                   I-ORG  0.544
     Engine                 I-ORG  0.781
```

The people and the place are found with high confidence. "Analytical Engine" shows a weak point. It is a machine and not really an organisation. WordPiece split "Analytical" into `Ana`, `##ly` and `##tical`, and the last piece got no entity label. So the result is broken into "Analy" and "Engine".

The model card warns about this: the model "occassionally tags subword tokens as entities". Section 5.3 of the paper avoids the problem: it labels only the **first** sub-token of [each word](bert-frozen-features.md).

> [!TIP] Try it yourself
> Your shop has 2,000 product texts, and 500 questions come in. How many runs of BERT does a cross-encoder need to score every question with every text? How many does a bi-encoder need?

<details><summary>The answer</summary>

The cross-encoder needs $$2{,}000 \times 500 = 1{,}000{,}000$$ runs. The bi-encoder needs one run for each text and each question, so $$2{,}500$$. The comparisons of vectors come on top, but they are cheap.

</details>

> [!TAKEAWAYS] Key takeaways
> - **XLNet** predicts words in many random orders, so it needs no `[MASK]`.
> - **ELECTRA** checks every token: real or replaced? So all tokens teach, not only 15%.
> - **DeBERTa** keeps two vectors for each token: one for the content, one for the place.
> - The raw `[CLS]` vector is no sentence vector: an unrelated pair got 0.873, more than a related pair with 0.851.
> - A **cross-encoder** reads two texts together; it is more accurate, but slow. A **bi-encoder** gives each text its own vector and is fast. Search often uses both.

## Check yourself

<details><summary>Why does ELECTRA learn from more positions than BERT?</summary>

It must judge every token of the text. BERT gets a loss only at the chosen 15%.

</details>

<details><summary>Where do the 50 million runs come from?</summary>

10,000 sentences make $$10{,}000 \times 9{,}999 / 2$$ pairs, which is about 50 million.

</details>

<details><summary>Why did the name finder break the word "Analytical"?</summary>

WordPiece cut it into three pieces, and each piece got its own tag. The paper avoids this: only the first piece of a word gets a tag.

</details>

The repairs show where BERT is weak. Next, we [measure its limits one by one](bert-what-it-cannot-do.md).

The similarities and the names come from [`bert_part6.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part6.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [XLNet](https://arxiv.org/abs/1906.08237) · [ELECTRA](https://arxiv.org/abs/2003.10555) · [DeBERTa](https://arxiv.org/abs/2006.03654) · [Sentence-BERT](https://arxiv.org/abs/1908.10084) · [ModernBERT](https://arxiv.org/abs/2412.13663) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-what-it-cannot-do
title: "What BERT Cannot Do: Seven Limits, Measured"
description: "A wall at 512 tokens, a mask that real text never has, lessons from only 15% of the words, blanks that do not know each other, and more. Each limit with the paper's own words or a measurement."
covers: "§3, §3.1, Appendices A.1 and A.2"
-->

You give BERT a contract of five pages. The program stops with an error. You cut the text, and now it runs, but it has never seen the last pages. Then you hide a city name of two words, and BERT offers you "new town".

These are not accidents. They follow from how the model is built and trained. This page goes through seven limits. Where the paper names a limit, you see its own words. Where we can measure one, we use the public `bert-base-uncased` model.

## Limit 1: at most 512 tokens

> [!PAPER] · §A.2
> [![Appendix A.2: longer sequences are disproportionately expensive because attention is quadratic to the sequence length. BERT is pre-trained with sequence length 128 for 90 percent of the steps, then 512 for the last 10 percent to learn the positional embeddings](/img/papers/bert/p6-length.png)](/img/papers/bert/p6-length.png)
>
> **What it says:** "attention is quadratic to the sequence length", so long inputs are expensive. BERT trains on 128-token sequences for 90% of the steps and on 512-token sequences for the last 10%, "to learn the positional embeddings".
>
> **What it means:**
>
> The position table is like a ruler with marks only up to 511. BERT learned one position vector for each mark, and none beyond it. So 512 tokens is a hard wall, not a soft limit.
>
> Why not train on long sequences all the time? Because attention is "quadratic". The authors saved compute with short sequences for 90% of the steps and long ones only at the end.

> [!DEFINITION] Quadratic
> Growing with the square. Attention compares every token with every token. So 2 times more tokens means 2 × 2 = 4 times more comparisons, and 4 times more tokens means 16 times more.

BERT adds a [**position embedding**](bert-three-vectors-in-one-out.md) to every token. It comes from a table with one row per position. The code reads the size of that table and then tries a long input:

```python
bert = AutoModel.from_pretrained("bert-base-uncased")
print(bert.embeddings.position_embeddings.weight.shape)     # rows = positions it knows

long_text = " ".join(["BERT reads the whole input at once, so every token can look at every other token."] * 40)
print(len(tok(long_text).input_ids))                                   # all tokens
print(len(tok(long_text, truncation=True, max_length=512).input_ids))  # what is kept
bert(**tok(long_text, return_tensors="pt"))                            # try all of them
```

```text
1. The 512-token limit
   position embedding table: 512 rows x 768 numbers
   a long text has 722 tokens; with truncation it keeps 512; the rest is thrown away
   feeding all 722 tokens: RuntimeError: The size of tensor a (722) must match the size of tensor b (512) at non-singleton dimension 1
```

The table has exactly 512 rows. A 722-token text either crashes the model or loses its last 210 tokens. A few long paragraphs are already too much, so long documents have to be cut into pieces. This is the limit ModernBERT's 8192-token context attacks.

> [!DEFINITION] Truncation
> Cutting an input to a maximum length and throwing away the rest.

The usual workaround, used by the released SQuAD code, is to read a long text in **overlapping windows**. With window size $$w$$ content tokens (510, leaving room for `[CLS]` and `[SEP]`) and step $$s$$ between window starts, a text of $$N$$ tokens needs

$$
k = 1 + \left\lceil \frac{N - w}{s} \right\rceil \text{ windows}
$$

where $$\lceil \cdot \rceil$$ rounds up. We let two neighbouring windows share 128 tokens, so the step is $$s = 510 - 128 = 382$$. For $$N = 720$$ and $$w = 510$$: $$k = 1 + \lceil 210 / 382 \rceil = 2$$. Windows also keep the attention cost linear in $$N$$. Each window costs $$512^2$$ per head and layer, so all together cost $$k \times 512^2$$. One long input would cost $$(N + 2)^2$$, if the model could take it:

```text
N =    720: windows =   2; one long input (N+2)^2 =     521,284; windows k*512^2 =     524,288; ratio 0.99
N =   2000: windows =   5; one long input (N+2)^2 =   4,008,004; windows k*512^2 =   1,310,720; ratio 3.06
N =  10000: windows =  26; one long input (N+2)^2 = 100,040,004; windows k*512^2 =   6,815,744; ratio 14.68
```

{{FIG:p6_windows|Reading a 720-token text as two overlapping windows of 512. Window 1 covers tokens 0 to 509, window 2 tokens 382 to 719; the 128 tokens in between are seen by both. Below: attention entries per head and layer, one long input against windows, for 720, 2,000 and 10,000 tokens.}}

The price: a token in window 1 never sees a token in window 2. Facts that are far apart in a long document cannot be combined. That is the real cost of the 512 wall, and why later models raised it.

## Limit 2: `[MASK]` never appears after pre-training

> [!PAPER] · §3.1
> [![Section 3.1: a downside is that we are creating a mismatch between pre-training and fine-tuning, since the MASK token does not appear during fine-tuning](/img/papers/bert/p6-mismatch.png)](/img/papers/bert/p6-mismatch.png)
>
> **What it says:** "a downside is that we are creating a mismatch between pre-training and fine-tuning, since the [MASK] token does not appear during fine-tuning."
>
> **What it means:**
>
> The authors saw this limit themselves. Think of a pilot who trained in a simulator with a warning light that the real plane does not have. Any habit tied to that light is useless in real flight.
>
> Their fix, the [80/10/10 rule](bert-the-80-10-10-rule.md), softens the problem but does not remove it.

During pre-training, BERT sees `[MASK]` in about 12% of positions (80% of the 15% chosen). In real use it never sees `[MASK]` at all. [Table 8](bert-longer-training-other-masks.md) of the paper measured how much this matters. XLNet named this the "pretrain-finetune discrepancy".

## Limit 3: only 15% of tokens teach the model

> [!PAPER] · §A.1
> [![Appendix A.1: compared to standard language model training, the masked LM only makes predictions on 15 percent of tokens in each batch, which suggests that more pre-training steps may be required for the model to converge](/img/papers/bert/p6-fifteen.png)](/img/papers/bert/p6-fifteen.png)
>
> **What it says:** the masked LM "only make[s] predictions on 15% of tokens in each batch", so "more pre-training steps may be required".
>
> **What it means:**
>
> In a left-to-right model, every token is a prediction target. In BERT, only the 15% chosen tokens are, so 85% of the tokens give no training signal of their own.
>
> Think of a quiz with 100 questions where only 15 are marked. You still learn, but you need more quizzes to learn the same amount. That is the "more pre-training steps" of the sentence.

{{FIG:p6_signal|Where the learning signal comes from. In BERT's masked LM only the masked positions get a loss. In ELECTRA every position is checked as real or replaced (shown here as "fake"), so every token teaches the model something.}}

[Appendix C.1](bert-longer-training-other-masks.md) tests this. The masked model starts a little behind, but it is soon ahead. ELECTRA turned this observation into a new pre-training task.

> [!DEFINITION] Loss
> A number that measures how wrong the model's predictions are. Training changes the weights to make the loss smaller. A position "gets a loss" if its prediction is scored and used for learning.

## Limit 4: two blanks are filled separately

When BERT fills several `[MASK]`s at once, it predicts each one **on its own**. It does not know what it put in the other blank. We masked both words of a two-word city name:

```text
3. Two [MASK]s at once: each one is predicted on its own
   i flew from [MASK] [MASK] to london last week.
     mask 1: new 0.042, the 0.037, chicago 0.037, la 0.028, portland 0.019
     mask 2: town 0.068, york 0.044, beach 0.025, city 0.021, ##town 0.017
   i flew from new [MASK] to london last week.  -> york 0.979, orleans 0.012, jersey 0.003
   i flew from los [MASK] to london last week.  -> angeles 1.000, vegas 0.000, ' 0.000
   i flew from hong [MASK] to london last week. -> kong 0.999, ##kong 0.001, china 0.000
```

Taking the top guess for each blank separately gives "new town". But once the first word is filled in, the second becomes almost certain: "york" (0.979) after "new", "angeles" after "los", "kong" after "hong". The two blanks depend on each other, and BERT's masked LM cannot use that when both are hidden. This is what XLNet meant by "neglects dependency between the masked positions".

In equations, the masked LM scores the two blanks $$a$$ and $$b$$ as if they were independent, while the true probability follows the [chain rule](bert-why-one-direction-is-not-enough.md):

$$
\underbrace{p(a)\, p(b)}_{\text{what BERT's two guesses give}} \qquad \text{versus} \qquad \underbrace{p(a)\, p(b \mid a)}_{\text{the chain rule}}
$$

```text
"new town":  p(a) = 0.0424, p(b) = 0.0678, p(b | a) = 0.0000
   independent p(a) p(b) = 0.002876;  chain rule p(a) p(b | a) = 0.000000
"new york":  p(a) = 0.0424, p(b) = 0.0440, p(b | a) = 0.9794
   independent p(a) p(b) = 0.001868;  chain rule p(a) p(b | a) = 0.041548
best pair by the independent score (over 29 candidate pairs): "new town" 0.002876
best pair by the chain rule:                                  "new york" 0.041548
```

{{FIG:p6_twomask|The two-blank problem in four panels. Both blanks hidden: BERT guesses "new" for blank 1 and "town" for blank 2. Multiplying the two guesses picks "new town". Filling blank 1 first makes blank 2 "york" with 0.979. The chain rule picks "new york" by far.}}

> [!NOTE] Why "1.000" and "0.000"?
> The probabilities are rounded to three decimals. "1.000" means more than 0.9995, not exactly 1; "0.000" means less than 0.0005.

## Limit 5: no ready-made sentence vector

The vector at `[CLS]` is not a summary of the sentence. Footnote 6 of the paper says so, and [six pairs of sentences](bert-todays-encoders.md#does-bert-have-a-sentence-vector) show it. Without fine-tuning, an unrelated pair scores 0.873 and a related one 0.851.

## Limit 6: it does not write text

BERT is an encoder, and footnote 4 of the paper says what that means for writing text.

> [!PAPER] · §3, footnote 4
> [![Footnote 4 of the BERT paper: the bidirectional Transformer is often referred to as a Transformer encoder while the left-context-only version is referred to as a Transformer decoder since it can be used for text generation](/img/papers/bert/p6-footnote4.png)](/img/papers/bert/p6-footnote4.png)
>
> **What it says:** the bidirectional version "is often referred to as a 'Transformer encoder'", while the left-context-only version is a "'Transformer decoder' since it can be used for text generation".
>
> **What it means:**
>
> The paper itself draws the line. An encoder reads the whole input at once and gives back one vector per token. A decoder sees only the words to its left, so it can write text one word at a time.
>
> BERT is on the encoder side of that line by design. It has no natural way to write a long answer word by word. Chatbots are built on decoders, in the line of GPT, not on BERT.

## Limit 7: pre-training is expensive

> [!PAPER] · §A.2
> [![Appendix A.2: training of BERT-base was performed on 4 Cloud TPUs in Pod configuration, 16 TPU chips total; BERT-large on 16 Cloud TPUs, 64 TPU chips total; each pre-training took 4 days to complete](/img/papers/bert/p6-compute.png)](/img/papers/bert/p6-compute.png)
>
> **What it says:** BERT-base was trained on "4 Cloud TPUs in Pod configuration (16 TPU chips total)", BERT-large on "16 Cloud TPUs (64 TPU chips total)", and "each pre-training took 4 days to complete".
>
> **What it means:**
>
> 16 chips for 4 days is 64 chip-days for BERT-base; 64 chips for 4 days is 256 chip-days for BERT-large. In 2018, few people outside large labs had that much compute.
>
> That is why the public release of the weights mattered so much. Most people could never pre-train BERT, but anyone could download it and fine-tune it.

> [!DEFINITION] TPU
> Tensor Processing Unit: a chip designed by Google for neural network maths, similar in role to a GPU.

The good news is the paper's own: fine-tuning is cheap. Section 3.2 says every result in the paper "can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model".

> [!PAPER] · §3.2
> [![From Section 3.2: compared to pre-training, fine-tuning is relatively inexpensive; all of the results in the paper can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model](/img/papers/bert/p6-finetune-cost.png)](/img/papers/bert/p6-finetune-cost.png)
>
> **What it says:** "All of the results in the paper can be replicated in at most 1 hour on a single Cloud TPU, or a few hours on a GPU, starting from the exact same pre-trained model."
>
> **What it means:**
>
> Think of a bridge. One company pays to build it, and then everyone crosses it for a small toll. Pre-training is the bridge; fine-tuning is the toll.
>
> The expensive step is done once, by someone else. Everyone downstream pays only the cheap step: at most an hour on one Cloud TPU.

How big was the pre-training budget, in tokens? From the numbers in Appendix A.2:

```text
tokens per batch = 256 x 512 = 131,072  (the paper rounds to 128,000)
tokens seen      = 1,000,000 steps x 131,072 = 131,072,000,000  (an upper bound: 90% of steps use length 128)
with 90% of steps at length 128 and 10% at 512: 1,000,000 x 256 x (0.9 x 128 + 0.1 x 512) = 42,598,400,000
predicted tokens (15%) of that: 6,389,760,000
chip-days: BERT-base 16 chips x 4 days = 64; BERT-large 64 chips x 4 days = 256
```

One subtlety: the paper's "approximately 40 epochs over the 3.3 billion word corpus" matches the upper bound (131 billion tokens ÷ 3.3 billion words ≈ 40). If the batch stayed at 256 sequences during the length-128 phase, the model saw about 42.6 billion tokens, roughly 13 passes. The paper does not say whether the batch size changed between the two phases. So the text does not give the exact number of epochs.

> [!TIP] Try it yourself
> A text has 1,274 tokens. Windows hold 510 of them, and a new window starts every 382 tokens. How many windows do you need?

<details><summary>The answer</summary>

$$k = 1 + \lceil (1{,}274 - 510) / 382 \rceil = 1 + \lceil 2 \rceil = 3$$. The third window ends exactly at the last token.

</details>

> [!TAKEAWAYS] Key takeaways
> - **512 tokens** is a hard wall: the position table has 512 rows, and a text of 722 tokens gives an error.
> - Overlapping windows get around the wall, but facts that are far apart never meet.
> - `[MASK]` is in about 12% of the places in pre-training, and never in real use.
> - Two blanks are filled **independently**: "new town" beats "new york", although "york" has 0.979 once "new" is known.
> - BERT does not write text on its own, and its pre-training took 256 chip-days for the large model. Fine-tuning is cheap.

## Check yourself

<details><summary>Why can BERT not simply read token 600?</summary>

It has a learned position vector for each of the places 0 to 511, and none for 600.

</details>

<details><summary>What does the chain rule use that BERT's two guesses do not?</summary>

The word in the first blank. It multiplies with $$p(b \mid a)$$ instead of $$p(b)$$.

</details>

<details><summary>Which number of training passes can one not recover from the paper, and why?</summary>

The exact number of epochs. The paper does not say whether the batch size changed between the short and the long sequences.

</details>

That was the last new topic. Next: [the series in review](bert-the-series-in-review.md).

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers
python bert_part6.py      # the limits and the sentence vectors, about a minute on a CPU
python bert_part6_math.py # distillation, two blanks, windows, token counts
```

<figure><img src="/img/papers/bert/part6-run.png" alt="Terminal output of bert_part6.py: the 512-token limit, cosine similarities for six sentence pairs with three kinds of vectors, two masks predicted separately and then one at a time, and named entities found by a fine-tuned BERT-base model" loading="lazy" /><figcaption>The real output of bert_part6.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [XLNet](https://arxiv.org/abs/1906.08237) · [ELECTRA](https://arxiv.org/abs/2003.10555) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-the-series-in-review
title: "The Series in Review"
description: "Six parts in two drawings, one list of the key numbers with their place in the paper, the key words with links, and six questions over everything."
covers: "all sections"
-->

Close the other pages for a moment. Could you draw BERT on a napkin? Could you say which numbers belong to which section of the paper?

This page is for readers who have finished the parts. It has two drawings, the paper section by section with its key numbers, and a list of words with links. If you have read nothing yet, start with [the whole paper on one page](bert-the-whole-paper-on-one-page.md).

## The whole paper on one page

{{FIG:p6_napkin|BERT on a napkin. Text becomes WordPiece tokens with [CLS] and [SEP], plus segment and position embeddings. A deep bidirectional encoder is pre-trained with the masked LM and next sentence prediction. For each task, one small layer is added on top and everything is fine-tuned.}}

{{FIG:p6_pipeline|One input all the way through BERT-base. 1: WordPiece tokens with [CLS], [SEP] and a [MASK]. 2: three 768-number vectors per token (token, segment, position), added. 3: twelve identical encoder layers, every token attending to every token. 4: one output vector per token, C and T₁ to T₁₀. 5: a small head reads what the task needs: C for classification and NSP, T at [MASK] for the masked LM, every Tᵢ for tagging, Tᵢ·S and Tᵢ·E for answer spans.}}

Here is the paper, part by part, with its key numbers. Every number is from the paper, with its location.

**[The big idea](part-1-the-big-idea.md)** (Abstract, §1, §2).

- Language models read in one direction. For question answering "it is crucial to incorporate context from both directions" (§1).
- BERT pre-trains a deep bidirectional Transformer. It hides words and predicts them.
- It set new best results on eleven tasks (Abstract). GLUE: 80.5 (+7.7 points). MultiNLI: 86.7% (+4.6). SQuAD v1.1: F1 93.2 (+1.5). SQuAD v2.0: F1 83.1 (+5.1).

**[Inside BERT](part-2-architecture-and-input.md)** (§3).

- BERT is a Transformer encoder. BERT-base has L=12 layers, H=768, A=12 heads and 110M parameters. BERT-large has L=24, H=1024, A=16 and 340M.
- The feed-forward size is 4H: 3072 and 4096 (footnote 3).
- Text becomes WordPiece tokens from a vocabulary of 30,000. Each input starts with `[CLS]`, and `[SEP]` ends each sentence.
- The input of a token is the sum of a token, a segment and a position embedding (Figure 2).

**[Pre-training](part-3-pre-training.md)** (§3.1, A.1, A.2).

- Masked LM: choose 15% of the tokens. Of these, 80% become `[MASK]`, 10% a random token, and 10% stay. So random tokens are only 1.5% of all tokens (A.1).
- Next sentence prediction: half of the time, sentence B really follows A. The final model is right in 97% to 98% of the cases (footnote 5).
- Data: BooksCorpus (800M words) and English Wikipedia (2,500M words).
- Training: batches of 256 sequences for 1,000,000 steps, Adam with learning rate 1e-4, 10,000 warm-up steps, dropout 0.1, GELU. 90% of the steps have length 128 (A.2).

**[Fine-tuning and results](part-4-fine-tuning-and-results.md)** (§3.2, §4, A.3, A.5, B.1).

- For classification, the only new weights are W of size K×H. The loss is $$\log(\text{softmax}(CW^\top))$$ with a minus sign in practice (§4.1).
- On GLUE, the averages in Table 1 are 82.1 for BERT-large, 79.6 for BERT-base and 75.1 for GPT.
- For SQuAD, only a start vector S and an end vector E are new. The span from i to j scores $$S \cdot T_i + E \cdot T_j$$ with $$j \ge i$$ (§4.2).
- SWAG accuracy is 86.3, which is 27.1 points over ESIM+ELMo and 8.3 over GPT (§4.4, Table 4).
- Good settings: batch size 16 or 32, learning rate 5e-5, 3e-5 or 2e-5, and 2, 3 or 4 epochs (A.3).

**[Taking BERT apart](part-5-ablations.md)** (§5, A.4, C.1, C.2).

- Without next sentence prediction, QNLI falls from 88.4 to 84.9. If the model also reads from left to right only, MRPC has 77.5 and SQuAD 77.8 (Table 5). Against the two-way model without the second task (86.5 and 87.9), the direction costs 9.0 and 10.1 points.
- Larger models are better on all three tasks tried (Table 6).
- Frozen features from the last four layers are "only 0.3 F1 behind fine-tuning the entire model" (§5.3, Table 7).
- 1,000,000 steps instead of 500,000 add "almost 1.0%" on MNLI (C.1).

**[After BERT](part-6-impact-and-summary.md)** (§6).

- Pre-training worked before BERT for models with one direction. The paper extends it "to deep *bidirectional* architectures".

## The key words, in one list

Each link goes to the page that explains the words.

- **Language model**, **unidirectional**, **pre-training**, **fine-tuning**: [The big idea](part-1-the-big-idea.md)
- **Cloze task**, **masked language model**: [Fill in the blanks](bert-fill-in-the-blanks.md)
- **Feature-based approach**, **ELMo**: [ELMo and fine-tuning](bert-elmo-and-fine-tuning.md)
- **L, H and A**, **encoder**: [Inside BERT](part-2-architecture-and-input.md)
- **WordPiece**, **`[CLS]` and `[SEP]`**: [How text becomes tokens](bert-how-text-becomes-tokens.md)
- **Segment and position embeddings**: [Three vectors in one](bert-three-vectors-in-one-out.md)
- **80/10/10**: [The rule](bert-the-80-10-10-rule.md)
- **Next sentence prediction**: [Does B follow A?](bert-next-sentence-prediction.md)
- **Warm-up**, **Adam**, **dropout**: [The training run](bert-the-training-run.md)
- **GLUE**: [The GLUE exam](bert-the-glue-exam.md)
- **Span**, **F1 and exact match**: [Finding the answer span](bert-finding-the-answer-span.md)
- **SWAG**: [No answer, and multiple choice](bert-no-answer-and-multiple-choice.md)
- **Ablation**: [Taking BERT apart](part-5-ablations.md)
- **Perplexity**: [Does a larger BERT help?](bert-does-size-help.md)
- **Distillation**, **dynamic masking**: [After BERT](part-6-impact-and-summary.md)
- **Sentence embedding**, **cross-encoder**: [Today's encoders](bert-todays-encoders.md)

> [!TIP] Try it yourself
> Draw the napkin from memory. It needs the input with its two special tokens, the three embeddings and the encoder. Add the two pre-training tasks and the small layer on top. Then compare it with the first drawing.

<details><summary>The answer</summary>

Check five things. `[CLS]` comes first. Each token has three vectors that are **added**. Every layer sees both sides. The masked words and the question "does B follow A?" are learned together. For a new task, only one small layer is new, and then **all** weights are trained.

</details>

> [!TAKEAWAYS] Key takeaways
> - One sentence for the paper: hide some words, guess them from **both** sides, and reuse the model for many tasks.
> - In the paper's own tests, the direction matters most on four of five tasks. Next sentence prediction gives much less.
> - The same model, trained longer and on more text, became better still. That was RoBERTa.

## Check yourself

<details><summary>Why can a model that sees both sides not simply predict the next word?</summary>

It would see the very word it must predict. So BERT hides words first.

</details>

<details><summary>Why do 10% of the chosen words stay as they are?</summary>

The model does not know which words it will be asked for. So it must keep a good vector for real words too.

</details>

<details><summary>What is new in the model for SQuAD, and how many numbers is that for BERT-large?</summary>

Two vectors, S and E, with 1,024 numbers each: 2,048 in total.

</details>

<details><summary>Which test of the paper shows that the gain over GPT is not only more text?</summary>

The left-to-right model of Table 5. It has BERT's text and settings, and still scores 10.1 points less on SQuAD than the two-way model without next sentence prediction.

</details>

<details><summary>Name two limits that a longer training does not remove.</summary>

The wall at 512 tokens, and blanks that are filled independently.

</details>

<details><summary>When would you freeze BERT?</summary>

When you want to try many small models on the same texts. You run BERT once and save the vectors.

</details>

Where did all this come from, and where did it go? The background starts with [counting words](background-before-and-after-bert.md).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

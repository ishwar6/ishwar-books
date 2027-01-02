---
title: "Why One Direction Is Not Enough"
description: "The introduction of the BERT paper: two kinds of tasks, two ways to reuse a pre-trained model, the chain rule behind every language model, and a real test of GPT-2 and BERT on the same blanks."
part: 1.2
covers: "§1"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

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

<figure class="fig"><svg viewBox="0 0 760 280" role="img" aria-label="Two kinds of tasks. Sentence-level tasks give one answer per input, like whether one sentence follows from another. Token-level tasks give an answer for every token, like marking which words are names of people or places."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Sentence-level task: one answer for the whole input</text><text class="t-title" x="20.0" y="168.0" text-anchor="start">Token-level task: one answer for every token</text><rect class="box" x="20.0" y="40.0" width="330.0" height="30.0" rx="6"/><text class="t-tick" x="185.0" y="60.0" text-anchor="middle">A man is playing a guitar.</text><rect class="box" x="20.0" y="78.0" width="330.0" height="30.0" rx="6"/><text class="t-tick" x="185.0" y="98.0" text-anchor="middle">A person is making music.</text><line class="edge" x1="354.0" y1="74.0" x2="420.0" y2="74.0" marker-end="url(#ah)"/><rect class="box-3" x="424.0" y="56.0" width="150.0" height="36.0" rx="8"/><text class="t-note" x="499.0" y="79.0" text-anchor="middle">entailment</text><text class="t-muted" x="590.0" y="70.0" text-anchor="start">the second sentence</text><text class="t-muted" x="590.0" y="86.0" text-anchor="start">follows from the first</text><rect class="box" x="20.0" y="186.0" width="96.0" height="30.0" rx="6"/><text class="t-tick" x="68.0" y="205.5" text-anchor="middle">Ada</text><rect class="box" x="126.0" y="186.0" width="96.0" height="30.0" rx="6"/><text class="t-tick" x="174.0" y="205.5" text-anchor="middle">Lovelace</text><rect class="box" x="232.0" y="186.0" width="96.0" height="30.0" rx="6"/><text class="t-tick" x="280.0" y="205.5" text-anchor="middle">was</text><rect class="box" x="338.0" y="186.0" width="96.0" height="30.0" rx="6"/><text class="t-tick" x="386.0" y="205.5" text-anchor="middle">born</text><rect class="box" x="444.0" y="186.0" width="96.0" height="30.0" rx="6"/><text class="t-tick" x="492.0" y="205.5" text-anchor="middle">in</text><rect class="box" x="550.0" y="186.0" width="96.0" height="30.0" rx="6"/><text class="t-tick" x="598.0" y="205.5" text-anchor="middle">London</text><line class="edge" x1="68.0" y1="218.0" x2="68.0" y2="236.0" marker-end="url(#ah)"/><rect class="box-2" x="24.0" y="238.0" width="88.0" height="28.0" rx="6"/><text class="t-note" x="68.0" y="256.5" text-anchor="middle">PERSON</text><line class="edge" x1="174.0" y1="218.0" x2="174.0" y2="236.0" marker-end="url(#ah)"/><rect class="box-2" x="130.0" y="238.0" width="88.0" height="28.0" rx="6"/><text class="t-note" x="174.0" y="256.5" text-anchor="middle">PERSON</text><line class="edge" x1="280.0" y1="218.0" x2="280.0" y2="236.0" marker-end="url(#ah)"/><rect class="box" x="236.0" y="238.0" width="88.0" height="28.0" rx="6"/><text class="t-muted" x="280.0" y="256.5" text-anchor="middle">none</text><line class="edge" x1="386.0" y1="218.0" x2="386.0" y2="236.0" marker-end="url(#ah)"/><rect class="box" x="342.0" y="238.0" width="88.0" height="28.0" rx="6"/><text class="t-muted" x="386.0" y="256.5" text-anchor="middle">none</text><line class="edge" x1="492.0" y1="218.0" x2="492.0" y2="236.0" marker-end="url(#ah)"/><rect class="box" x="448.0" y="238.0" width="88.0" height="28.0" rx="6"/><text class="t-muted" x="492.0" y="256.5" text-anchor="middle">none</text><line class="edge" x1="598.0" y1="218.0" x2="598.0" y2="236.0" marker-end="url(#ah)"/><rect class="box-4" x="554.0" y="238.0" width="88.0" height="28.0" rx="6"/><text class="t-note" x="598.0" y="256.5" text-anchor="middle">PLACE</text></svg><figcaption>Two kinds of tasks. A sentence-level task (here, natural language inference) gives one answer for the whole input. A token-level task (here, named entity recognition) gives an answer for every token.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 760 304" role="img" aria-label="Two token-level tasks. Named entity recognition gives every token a tag: B-PER and I-PER mark the beginning and inside of a person name, B-LOC and I-LOC a place, O means outside any name. Question answering marks a start token and an end token in the passage; the answer is the span between them."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Named entity recognition: one tag per token</text><rect class="box-2" x="20.0" y="36.0" width="72.0" height="30.0" rx="6"/><text class="t-tick" x="56.0" y="55.5" text-anchor="middle">Barack</text><line class="edge" x1="56.0" y1="68.0" x2="56.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-2" x="20.0" y="86.0" width="72.0" height="24.0" rx="6"/><text class="t-tick" x="56.0" y="102.5" text-anchor="middle">B-PER</text><rect class="box-2" x="98.0" y="36.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="133.0" y="55.5" text-anchor="middle">Obama</text><line class="edge" x1="133.0" y1="68.0" x2="133.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-2" x="98.0" y="86.0" width="70.0" height="24.0" rx="6"/><text class="t-tick" x="133.0" y="102.5" text-anchor="middle">I-PER</text><rect class="box" x="174.0" y="36.0" width="46.0" height="30.0" rx="6"/><text class="t-tick" x="197.0" y="55.5" text-anchor="middle">was</text><line class="edge" x1="197.0" y1="68.0" x2="197.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-ghost" x="174.0" y="86.0" width="46.0" height="24.0" rx="6"/><text class="t-muted" x="197.0" y="102.5" text-anchor="middle">O</text><rect class="box" x="226.0" y="36.0" width="52.0" height="30.0" rx="6"/><text class="t-tick" x="252.0" y="55.5" text-anchor="middle">born</text><line class="edge" x1="252.0" y1="68.0" x2="252.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-ghost" x="226.0" y="86.0" width="52.0" height="24.0" rx="6"/><text class="t-muted" x="252.0" y="102.5" text-anchor="middle">O</text><rect class="box" x="284.0" y="36.0" width="36.0" height="30.0" rx="6"/><text class="t-tick" x="302.0" y="55.5" text-anchor="middle">in</text><line class="edge" x1="302.0" y1="68.0" x2="302.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-ghost" x="284.0" y="86.0" width="36.0" height="24.0" rx="6"/><text class="t-muted" x="302.0" y="102.5" text-anchor="middle">O</text><rect class="box-3" x="326.0" y="36.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="361.0" y="55.5" text-anchor="middle">Hawaii</text><line class="edge" x1="361.0" y1="68.0" x2="361.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-3" x="326.0" y="86.0" width="70.0" height="24.0" rx="6"/><text class="t-tick" x="361.0" y="102.5" text-anchor="middle">B-LOC</text><rect class="box" x="402.0" y="36.0" width="26.0" height="30.0" rx="6"/><text class="t-tick" x="415.0" y="55.5" text-anchor="middle">,</text><line class="edge" x1="415.0" y1="68.0" x2="415.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-ghost" x="402.0" y="86.0" width="26.0" height="24.0" rx="6"/><text class="t-muted" x="415.0" y="102.5" text-anchor="middle">O</text><rect class="box-3" x="434.0" y="36.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="469.0" y="55.5" text-anchor="middle">United</text><line class="edge" x1="469.0" y1="68.0" x2="469.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-3" x="434.0" y="86.0" width="70.0" height="24.0" rx="6"/><text class="t-tick" x="469.0" y="102.5" text-anchor="middle">B-LOC</text><rect class="box-3" x="510.0" y="36.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="545.0" y="55.5" text-anchor="middle">States</text><line class="edge" x1="545.0" y1="68.0" x2="545.0" y2="84.0" marker-end="url(#ah)"/><rect class="box-3" x="510.0" y="86.0" width="70.0" height="24.0" rx="6"/><text class="t-tick" x="545.0" y="102.5" text-anchor="middle">I-LOC</text><path class="edge-2" d="M20.0,116.0 L20.0,124.0 L162.0,124.0 L162.0,116.0"/><text class="t-tick" x="91.0" y="142.0" text-anchor="middle">a person</text><path class="edge-3" d="M368.0,116.0 L368.0,124.0 L440.0,124.0 L440.0,116.0"/><text class="t-tick" x="404.0" y="142.0" text-anchor="middle">a place</text><path class="edge-3" d="M476.0,116.0 L476.0,124.0 L622.0,124.0 L622.0,116.0"/><text class="t-tick" x="549.0" y="142.0" text-anchor="middle">a place</text><text class="t-title" x="20.0" y="182.0" text-anchor="start">Question answering: point at the answer inside the passage</text><rect class="box-1" x="20.0" y="196.0" width="330.0" height="30.0" rx="6"/><text class="t-tick" x="185.0" y="215.5" text-anchor="middle">Q: Where was Barack Obama born?</text><rect class="box" x="20.0" y="240.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="52.0" y="259.5" text-anchor="middle">Barack</text><rect class="box" x="90.0" y="240.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="121.0" y="259.5" text-anchor="middle">Obama</text><rect class="box" x="158.0" y="240.0" width="40.0" height="30.0" rx="6"/><text class="t-tick" x="178.0" y="259.5" text-anchor="middle">was</text><rect class="box" x="204.0" y="240.0" width="46.0" height="30.0" rx="6"/><text class="t-tick" x="227.0" y="259.5" text-anchor="middle">born</text><rect class="box" x="256.0" y="240.0" width="30.0" height="30.0" rx="6"/><text class="t-tick" x="271.0" y="259.5" text-anchor="middle">in</text><rect class="box-on" x="292.0" y="240.0" width="80.0" height="30.0" rx="6"/><text class="t-tick" x="332.0" y="259.5" text-anchor="middle">Honolulu</text><rect class="box-on" x="378.0" y="240.0" width="22.0" height="30.0" rx="6"/><text class="t-tick" x="389.0" y="259.5" text-anchor="middle">,</text><rect class="box-on" x="406.0" y="240.0" width="64.0" height="30.0" rx="6"/><text class="t-tick" x="438.0" y="259.5" text-anchor="middle">Hawaii</text><rect class="box" x="476.0" y="240.0" width="22.0" height="30.0" rx="6"/><text class="t-tick" x="487.0" y="259.5" text-anchor="middle">.</text><text class="t-on" x="294.0" y="290.0" text-anchor="start">▲ start</text><text class="t-on" x="468.0" y="290.0" text-anchor="end">end ▲</text><text class="t-tick" x="500.0" y="260.0" text-anchor="start">answer = the span</text><text class="t-note" x="500.0" y="276.0" text-anchor="start">"Honolulu, Hawaii"</text></svg><figcaption>The two token-level tasks the paragraph names. Named entity recognition gives every word a tag: B-PER starts a person's name, I-PER continues it, B-LOC starts a place, O means "not a name". Question answering points at two positions in the passage: where the answer starts and where it ends.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 236" role="img" aria-label="Two ways to reuse a pre-trained model. Feature-based: the model is frozen and only produces input features for a separate task model. Fine-tuning: the whole model keeps training on the task, with one tiny new layer."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="190.0" y="24.0" text-anchor="middle">Feature-based (ELMo)</text><text class="t-title" x="570.0" y="24.0" text-anchor="middle">Fine-tuning (OpenAI GPT, BERT)</text><rect class="box" x="60.0" y="190.0" width="260.0" height="30.0" rx="6"/><text class="t-tick" x="190.0" y="210.0" text-anchor="middle">your sentence</text><line class="edge" x1="190.0" y1="188.0" x2="190.0" y2="164.0" marker-end="url(#ah)"/><rect class="box-ghost" x="60.0" y="116.0" width="260.0" height="46.0" rx="10"/><rect class="box-1" x="60.0" y="116.0" width="260.0" height="46.0" rx="10"/><text class="t-note" x="190.0" y="137.0" text-anchor="middle">pre-trained model</text><text class="t-muted" x="190.0" y="154.0" text-anchor="middle">frozen: its weights never change</text><line class="edge" x1="190.0" y1="114.0" x2="190.0" y2="92.0" marker-end="url(#ah)"/><text class="t-muted" x="200.0" y="104.0" text-anchor="start">features (vectors)</text><rect class="box-2" x="60.0" y="44.0" width="260.0" height="46.0" rx="10"/><text class="t-note" x="190.0" y="65.0" text-anchor="middle">task-specific model</text><text class="t-muted" x="190.0" y="82.0" text-anchor="middle">designed by hand, trained from zero</text><rect class="box" x="440.0" y="190.0" width="260.0" height="30.0" rx="6"/><text class="t-tick" x="570.0" y="210.0" text-anchor="middle">your sentence</text><line class="edge" x1="570.0" y1="188.0" x2="570.0" y2="164.0" marker-end="url(#ah)"/><rect class="box-1" x="440.0" y="98.0" width="260.0" height="64.0" rx="10"/><text class="t-note" x="570.0" y="124.0" text-anchor="middle">pre-trained model</text><text class="t-muted" x="570.0" y="143.0" text-anchor="middle">every weight is updated a little</text><line class="edge" x1="570.0" y1="96.0" x2="570.0" y2="80.0" marker-end="url(#ah)"/><rect class="box-3" x="520.0" y="50.0" width="100.0" height="28.0" rx="8"/><text class="t-tick" x="570.0" y="69.0" text-anchor="middle">tiny layer</text><text class="t-muted" x="570.0" y="40.0" text-anchor="middle">the only new part</text><line class="edge-dim" x1="380.0" y1="40.0" x2="380.0" y2="222.0"/></svg><figcaption>The two strategies. Feature-based: the pre-trained model is frozen and only supplies features to a separate task model. Fine-tuning: the whole pre-trained model keeps training on the task, and only a tiny layer is new.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 346" role="img" aria-label="The chain rule on a real model. GPT-2 gives each token a probability given only the tokens on its left. Multiplying the seven probabilities gives the probability of the whole sentence, about 2.2 in a million billion; adding their logarithms gives the same information as -33.752."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">P("The kid smiles at the dog.") built one word at a time, left side only (GPT-2)</text><text class="t-muted" x="20.0" y="64.0" text-anchor="start">(start)</text><line class="edge" x1="196.0" y1="59.0" x2="216.0" y2="59.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="44.0" width="74.0" height="28.0" rx="6"/><text class="t-note" x="257.0" y="62.5" text-anchor="middle">The</text><g class="mark"><title>P(The | (start)) = 0.0377</title><rect class="s2" x="310" y="50" width="210.6" height="16" rx="3" style="fill-opacity:0.8"/></g><text class="t-val" x="526.6" y="63.0" text-anchor="start">0.0377</text><text class="t-muted" x="20.0" y="98.0" text-anchor="start">The</text><line class="edge" x1="196.0" y1="93.0" x2="216.0" y2="93.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="78.0" width="74.0" height="28.0" rx="6"/><text class="t-note" x="257.0" y="96.5" text-anchor="middle">kid</text><g class="mark"><title>P(kid | The) = 4e-05</title><rect class="s2" x="310" y="84" width="24.2" height="16" rx="3" style="fill-opacity:0.8"/></g><text class="t-val" x="340.2" y="97.0" text-anchor="start">0.00004</text><text class="t-muted" x="20.0" y="132.0" text-anchor="start">The kid</text><line class="edge" x1="196.0" y1="127.0" x2="216.0" y2="127.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="112.0" width="74.0" height="28.0" rx="6"/><text class="t-note" x="257.0" y="130.5" text-anchor="middle">smiles</text><g class="mark"><title>P(smiles | The kid) = 0.000257</title><rect class="s2" x="310" y="118" width="74.5" height="16" rx="3" style="fill-opacity:0.8"/></g><text class="t-val" x="390.5" y="131.0" text-anchor="start">0.000257</text><text class="t-muted" x="20.0" y="166.0" text-anchor="start">The kid smiles</text><line class="edge" x1="196.0" y1="161.0" x2="216.0" y2="161.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="146.0" width="74.0" height="28.0" rx="6"/><text class="t-note" x="257.0" y="164.5" text-anchor="middle">at</text><g class="mark"><title>P(at | The kid smiles) = 0.087426</title><rect class="s2" x="310" y="152" width="233.5" height="16" rx="3" style="fill-opacity:0.8"/></g><text class="t-val" x="549.5" y="165.0" text-anchor="start">0.0874</text><text class="t-muted" x="20.0" y="200.0" text-anchor="start">The kid smiles at</text><line class="edge" x1="196.0" y1="195.0" x2="216.0" y2="195.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="180.0" width="74.0" height="28.0" rx="6"/><text class="t-note" x="257.0" y="198.5" text-anchor="middle">the</text><g class="mark"><title>P(the | The kid smiles at) = 0.150418</title><rect class="s2" x="310" y="186" width="248.3" height="16" rx="3" style="fill-opacity:0.8"/></g><text class="t-val" x="564.3" y="199.0" text-anchor="start">0.1504</text><text class="t-muted" x="20.0" y="234.0" text-anchor="start">The kid smiles at the</text><line class="edge" x1="196.0" y1="229.0" x2="216.0" y2="229.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="214.0" width="74.0" height="28.0" rx="6"/><text class="t-note" x="257.0" y="232.5" text-anchor="middle">dog</text><g class="mark"><title>P(dog | The kid smiles at the) = 0.002395</title><rect class="s2" x="310" y="220" width="135.4" height="16" rx="3" style="fill-opacity:0.8"/></g><text class="t-val" x="451.4" y="233.0" text-anchor="start">0.0024</text><text class="t-muted" x="20.0" y="268.0" text-anchor="start">The kid smiles at the dog</text><line class="edge" x1="196.0" y1="263.0" x2="216.0" y2="263.0" marker-end="url(#ah)"/><rect class="box-2" x="220.0" y="248.0" width="74.0" height="28.0" rx="6"/><text class="t-note" x="257.0" y="266.5" text-anchor="middle">.</text><g class="mark"><title>P(. | The kid smiles at the dog) = 0.177917</title><rect class="s2" x="310" y="254" width="252.9" height="16" rx="3" style="fill-opacity:0.8"/></g><text class="t-val" x="568.9" y="267.0" text-anchor="start">0.1779</text><line class="edge-dim" x1="20.0" y1="290.0" x2="740.0" y2="290.0"/><text class="t-note" x="20.0" y="312.0" text-anchor="start">multiply the seven:  P(sentence) = 2.20e-15</text><text class="t-tick" x="20.0" y="332.0" text-anchor="start">add the logs:  sum of log P = -33.752   (the same number, safe from underflow)</text><text class="t-muted" x="310.0" y="36.0" text-anchor="start">bar length = log P (longer = more likely)</text></svg><figcaption>The chain rule, one factor per word. Each bar is the probability GPT-2 gave the real next word from its left side only. Multiplying all seven gives the probability of the whole sentence, 2.2 × 10⁻¹⁵.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 470" role="img" aria-label="What the blank can see. A left-to-right model sees only the earlier words. ELMo runs a left reader and a right reader separately and joins their outputs at the end. BERT lets every layer look at both sides."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Left-to-right (OpenAI GPT)</text><text class="t-tick" x="20.0" y="44.0" text-anchor="start">the blank sees only the words before it</text><rect class="box-on" x="440.0" y="66.0" width="62.0" height="24.0" rx="6"/><text class="t-muted" x="471.0" y="82.0" text-anchor="middle">layer</text><line class="edge-1" x1="261.0" y1="114.0" x2="439.5" y2="90.0"/><line class="edge-1" x1="331.0" y1="114.0" x2="450.0" y2="90.0"/><line class="edge-1" x1="401.0" y1="114.0" x2="460.5" y2="90.0"/><line class="edge-1" x1="471.0" y1="114.0" x2="471.0" y2="90.0"/><text class="t-muted" x="541.0" y="162.0" text-anchor="middle">hidden</text><text class="t-muted" x="611.0" y="162.0" text-anchor="middle">hidden</text><text class="t-muted" x="681.0" y="162.0" text-anchor="middle">hidden</text><rect class="box" x="230.0" y="116.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="261.0" y="135.5" text-anchor="middle">went</text><rect class="box" x="300.0" y="116.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="331.0" y="135.5" text-anchor="middle">to</text><rect class="box" x="370.0" y="116.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="401.0" y="135.5" text-anchor="middle">the</text><rect class="box-mask" x="440.0" y="116.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="471.0" y="135.5" text-anchor="middle">?</text><rect class="box" x="510.0" y="116.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="541.0" y="135.5" text-anchor="middle">to</text><rect class="box" x="580.0" y="116.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="611.0" y="135.5" text-anchor="middle">deposit</text><rect class="box" x="650.0" y="116.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="681.0" y="135.5" text-anchor="middle">my</text><text class="t-title" x="20.0" y="176.0" text-anchor="start">Two one-way readers, joined (ELMo)</text><text class="t-tick" x="20.0" y="194.0" text-anchor="start">each reader sees one side; they meet only at the end</text><rect class="box-1" x="306.0" y="220.0" width="120.0" height="24.0" rx="6"/><text class="t-tick" x="366.0" y="236.0" text-anchor="middle">left reader</text><rect class="box-2" x="516.0" y="220.0" width="120.0" height="24.0" rx="6"/><text class="t-tick" x="576.0" y="236.0" text-anchor="middle">right reader</text><rect class="box-on" x="440.0" y="182.0" width="62.0" height="24.0" rx="6"/><text class="t-muted" x="471.0" y="198.0" text-anchor="middle">join</text><line class="edge-1" x1="406.0" y1="220.0" x2="459.0" y2="206.0"/><line class="edge-2" x1="536.0" y1="220.0" x2="483.0" y2="206.0"/><line class="edge-1" x1="261.0" y1="264.0" x2="313.5" y2="244.0"/><line class="edge-1" x1="331.0" y1="264.0" x2="348.5" y2="244.0"/><line class="edge-1" x1="401.0" y1="264.0" x2="383.5" y2="244.0"/><line class="edge-1" x1="471.0" y1="264.0" x2="418.5" y2="244.0"/><line class="edge-2" x1="471.0" y1="264.0" x2="523.5" y2="244.0"/><line class="edge-2" x1="541.0" y1="264.0" x2="558.5" y2="244.0"/><line class="edge-2" x1="611.0" y1="264.0" x2="593.5" y2="244.0"/><line class="edge-2" x1="681.0" y1="264.0" x2="628.5" y2="244.0"/><rect class="box" x="230.0" y="266.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="261.0" y="285.5" text-anchor="middle">went</text><rect class="box" x="300.0" y="266.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="331.0" y="285.5" text-anchor="middle">to</text><rect class="box" x="370.0" y="266.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="401.0" y="285.5" text-anchor="middle">the</text><rect class="box-mask" x="440.0" y="266.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="471.0" y="285.5" text-anchor="middle">?</text><rect class="box" x="510.0" y="266.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="541.0" y="285.5" text-anchor="middle">to</text><rect class="box" x="580.0" y="266.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="611.0" y="285.5" text-anchor="middle">deposit</text><rect class="box" x="650.0" y="266.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="681.0" y="285.5" text-anchor="middle">my</text><text class="t-title" x="20.0" y="326.0" text-anchor="start">Deeply bidirectional (BERT)</text><text class="t-tick" x="20.0" y="344.0" text-anchor="start">the blank sees both sides, in every layer</text><rect class="box-on" x="440.0" y="366.0" width="62.0" height="24.0" rx="6"/><text class="t-muted" x="471.0" y="382.0" text-anchor="middle">layer</text><text class="t-muted" x="515.0" y="382.0" text-anchor="start">the same in all 12 layers</text><line class="edge-on" x1="261.0" y1="414.0" x2="439.5" y2="390.0"/><line class="edge-on" x1="331.0" y1="414.0" x2="450.0" y2="390.0"/><line class="edge-on" x1="401.0" y1="414.0" x2="460.5" y2="390.0"/><line class="edge-on" x1="471.0" y1="414.0" x2="471.0" y2="390.0"/><line class="edge-on" x1="541.0" y1="414.0" x2="481.5" y2="390.0"/><line class="edge-on" x1="611.0" y1="414.0" x2="492.0" y2="390.0"/><line class="edge-on" x1="681.0" y1="414.0" x2="502.5" y2="390.0"/><rect class="box" x="230.0" y="416.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="261.0" y="435.5" text-anchor="middle">went</text><rect class="box" x="300.0" y="416.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="331.0" y="435.5" text-anchor="middle">to</text><rect class="box" x="370.0" y="416.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="401.0" y="435.5" text-anchor="middle">the</text><rect class="box-mask" x="440.0" y="416.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="471.0" y="435.5" text-anchor="middle">?</text><rect class="box" x="510.0" y="416.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="541.0" y="435.5" text-anchor="middle">to</text><rect class="box" x="580.0" y="416.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="611.0" y="435.5" text-anchor="middle">deposit</text><rect class="box" x="650.0" y="416.0" width="62.0" height="30.0" rx="6"/><text class="t-tick" x="681.0" y="435.5" text-anchor="middle">my</text></svg><figcaption>What the blank can see in three kinds of model. Left to right (GPT): only the earlier words. ELMo: a left reader and a right reader that work separately and are joined only at the very end. BERT: both sides, in every layer.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 200" role="img" aria-label="Top five guesses for the blank. GPT-2, reading left to right, has no way to know about the paycheck and spreads its guesses. BERT sees "to deposit my paycheck" and puts 0.901 on "bank"."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">I went to the ____ to deposit my paycheck.</text><text class="t-title" x="20.0" y="56.0" text-anchor="start">GPT-2 (sees "I went to the")</text><text class="t-tick" x="92.0" y="82.0" text-anchor="end">hospital</text><g class="mark"><title>hospital: 0.033</title><rect class="s2" x="100.0" y="69.0" width="7.6" height="16.0" rx="3"/></g><text class="t-val" x="113.6" y="82.0" text-anchor="start">0.033</text><text class="t-tick" x="92.0" y="106.0" text-anchor="end">doctor</text><g class="mark"><title>doctor: 0.024</title><rect class="s2" x="100.0" y="93.0" width="5.5" height="16.0" rx="3"/></g><text class="t-val" x="111.5" y="106.0" text-anchor="start">0.024</text><text class="t-tick" x="92.0" y="130.0" text-anchor="end">store</text><g class="mark"><title>store: 0.022</title><rect class="s2" x="100.0" y="117.0" width="5.1" height="16.0" rx="3"/></g><text class="t-val" x="111.1" y="130.0" text-anchor="start">0.022</text><text class="t-tick" x="92.0" y="154.0" text-anchor="end">gym</text><g class="mark"><title>gym: 0.018</title><rect class="s2" x="100.0" y="141.0" width="4.1" height="16.0" rx="3"/></g><text class="t-val" x="110.1" y="154.0" text-anchor="start">0.018</text><text class="t-tick" x="92.0" y="178.0" text-anchor="end">office</text><g class="mark"><title>office: 0.015</title><rect class="s2" x="100.0" y="165.0" width="3.4" height="16.0" rx="3"/></g><text class="t-val" x="109.5" y="178.0" text-anchor="start">0.015</text><text class="t-title" x="400.0" y="56.0" text-anchor="start">BERT (sees both sides)</text><text class="t-tick t-strong" x="462.0" y="82.0" text-anchor="end">bank</text><g class="mark"><title>bank: 0.901</title><rect class="s1" x="470.0" y="69.0" width="207.2" height="16.0" rx="3"/></g><text class="t-val" x="683.2" y="82.0" text-anchor="start">0.901</text><text class="t-tick" x="462.0" y="106.0" text-anchor="end">office</text><g class="mark"><title>office: 0.009</title><rect class="s1" x="470.0" y="93.0" width="2.1" height="16.0" rx="3"/></g><text class="t-val" x="478.1" y="106.0" text-anchor="start">0.009</text><text class="t-tick" x="462.0" y="130.0" text-anchor="end">store</text><g class="mark"><title>store: 0.008</title><rect class="s1" x="470.0" y="117.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="478.0" y="130.0" text-anchor="start">0.008</text><text class="t-tick" x="462.0" y="154.0" text-anchor="end">teller</text><g class="mark"><title>teller: 0.008</title><rect class="s1" x="470.0" y="141.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="478.0" y="154.0" text-anchor="start">0.008</text><text class="t-tick" x="462.0" y="178.0" text-anchor="end">atm</text><g class="mark"><title>atm: 0.006</title><rect class="s1" x="470.0" y="165.0" width="2.0" height="16.0" rx="3"/></g><text class="t-val" x="478.0" y="178.0" text-anchor="start">0.006</text></svg><figcaption>The first sentence as a picture. GPT-2 cannot see "to deposit my paycheck" and spreads its guesses over places you might go. BERT sees both sides and puts 0.901 on "bank".</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_bt_sides"></div><figcaption>Each line is a word that the blank can read, and the tower is the chance of the best guess. With the left side only, it is 0.033. With both sides, "bank" gets 0.901. Switch the side on and off.</figcaption></figure>

Both sides do not make every word easy, though. Take "smiles" from "The kid smiles at the dog.":

```text
GPT-2  P(smiles | "The kid")                    = 0.0003   top 5: who 0.1939, is 0.0687, in 0.0596, was 0.0550, 's 0.0507
BERT   P(smiles | "the kid [MASK] at the dog.") = 0.0008   top 5: looked 0.3233, stared 0.1029, glanced 0.0795, pointed 0.0620, glared 0.0595
```

<figure class="fig"><svg viewBox="0 0 760 276" role="img" aria-label="The same position predicted two ways. GPT-2 sees only "The kid" and guesses words like who, is and was. BERT sees "at the dog" on the right and guesses verbs that take "at": looked, stared, glanced, pointed, glared."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Predicting "smiles" with one side versus with both sides</text><rect class="box-2" x="20.0" y="40.0" width="340.0" height="30.0" rx="6"/><text class="t-tick" x="190.0" y="59.5" text-anchor="middle">GPT-2 sees:  The kid ____</text><rect class="box-1" x="400.0" y="40.0" width="340.0" height="30.0" rx="6"/><text class="t-tick" x="570.0" y="59.5" text-anchor="middle">BERT sees:  the kid [MASK] at the dog.</text><text class="t-tick" x="82.0" y="116.0" text-anchor="end">who</text><g class="mark"><title>who: 0.194</title><rect class="s2" x="90.0" y="103.0" width="121.9" height="16.0" rx="3"/></g><text class="t-val" x="217.9" y="116.0" text-anchor="start">0.194</text><text class="t-tick" x="82.0" y="140.0" text-anchor="end">is</text><g class="mark"><title>is: 0.069</title><rect class="s2" x="90.0" y="127.0" width="43.2" height="16.0" rx="3"/></g><text class="t-val" x="139.2" y="140.0" text-anchor="start">0.069</text><text class="t-tick" x="82.0" y="164.0" text-anchor="end">in</text><g class="mark"><title>in: 0.060</title><rect class="s2" x="90.0" y="151.0" width="37.5" height="16.0" rx="3"/></g><text class="t-val" x="133.5" y="164.0" text-anchor="start">0.060</text><text class="t-tick" x="82.0" y="188.0" text-anchor="end">was</text><g class="mark"><title>was: 0.055</title><rect class="s2" x="90.0" y="175.0" width="34.6" height="16.0" rx="3"/></g><text class="t-val" x="130.6" y="188.0" text-anchor="start">0.055</text><text class="t-tick" x="82.0" y="212.0" text-anchor="end">'s</text><g class="mark"><title>'s: 0.051</title><rect class="s2" x="90.0" y="199.0" width="31.9" height="16.0" rx="3"/></g><text class="t-val" x="127.9" y="212.0" text-anchor="start">0.051</text><text class="t-tick" x="462.0" y="116.0" text-anchor="end">looked</text><g class="mark"><title>looked: 0.323</title><rect class="s1" x="470.0" y="103.0" width="203.2" height="16.0" rx="3"/></g><text class="t-val" x="679.2" y="116.0" text-anchor="start">0.323</text><text class="t-tick" x="462.0" y="140.0" text-anchor="end">stared</text><g class="mark"><title>stared: 0.103</title><rect class="s1" x="470.0" y="127.0" width="64.7" height="16.0" rx="3"/></g><text class="t-val" x="540.7" y="140.0" text-anchor="start">0.103</text><text class="t-tick" x="462.0" y="164.0" text-anchor="end">glanced</text><g class="mark"><title>glanced: 0.080</title><rect class="s1" x="470.0" y="151.0" width="50.0" height="16.0" rx="3"/></g><text class="t-val" x="526.0" y="164.0" text-anchor="start">0.080</text><text class="t-tick" x="462.0" y="188.0" text-anchor="end">pointed</text><g class="mark"><title>pointed: 0.062</title><rect class="s1" x="470.0" y="175.0" width="39.0" height="16.0" rx="3"/></g><text class="t-val" x="515.0" y="188.0" text-anchor="start">0.062</text><text class="t-tick" x="462.0" y="212.0" text-anchor="end">glared</text><g class="mark"><title>glared: 0.059</title><rect class="s1" x="470.0" y="199.0" width="37.4" height="16.0" rx="3"/></g><text class="t-val" x="513.4" y="212.0" text-anchor="start">0.059</text><text class="t-muted" x="20.0" y="92.0" text-anchor="start">top 5 guesses</text><text class="t-muted" x="400.0" y="92.0" text-anchor="start">top 5 guesses</text><text class="t-tick" x="20.0" y="238.0" text-anchor="start">P(smiles) = 0.0003</text><text class="t-tick" x="400.0" y="238.0" text-anchor="start">P(smiles) = 0.0008</text><text class="t-muted" x="20.0" y="260.0" text-anchor="start">guesses fit "The kid ..." (who, is, was)</text><text class="t-muted" x="400.0" y="260.0" text-anchor="start">every guess fits "___ at the dog" (a verb + at)</text></svg><figcaption>One hidden word, predicted with one side and with both. GPT-2, seeing "The kid", guesses words that can follow any noun (who, is, in). BERT, seeing "the kid ___ at the dog.", guesses only verbs that take "at": looked, stared, glanced. Neither gets "smiles" right, because many verbs fit.</figcaption></figure>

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


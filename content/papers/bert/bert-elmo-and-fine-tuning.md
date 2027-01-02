---
title: "What BERT Built On: Context and Fine-tuning"
description: "The second half of the related work: ELMo gives a word a new vector in each sentence, GPT fine-tunes a whole network, and vision learns from ImageNet. With the word bank measured in four sentences."
part: 1.6
covers: "§2.1, §2.2, §2.3"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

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

<figure class="fig"><svg viewBox="0 0 800 286" role="img" aria-label="ELMo runs a left-to-right LSTM and a right-to-left LSTM over the sentence. The vector for bank is the forward state glued to the backward state. Inside each reader, information flows only one way; the two directions meet only in this final concatenation."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">ELMo: two one-way readers, glued together at the end</text><rect class="box" x="150.0" y="220.0" width="76.0" height="30.0" rx="6"/><text class="t-tick" x="188.0" y="239.5" text-anchor="middle">he</text><rect class="box" x="238.0" y="220.0" width="76.0" height="30.0" rx="6"/><text class="t-tick" x="276.0" y="239.5" text-anchor="middle">sat</text><rect class="box" x="326.0" y="220.0" width="76.0" height="30.0" rx="6"/><text class="t-tick" x="364.0" y="239.5" text-anchor="middle">on</text><rect class="box" x="414.0" y="220.0" width="76.0" height="30.0" rx="6"/><text class="t-tick" x="452.0" y="239.5" text-anchor="middle">the</text><rect class="box" x="502.0" y="220.0" width="76.0" height="30.0" rx="6"/><text class="t-tick" x="540.0" y="239.5" text-anchor="middle">bank</text><rect class="box-1" x="158.0" y="150.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="188.0" y="170.0" text-anchor="middle">LSTM →</text><rect class="box-2" x="158.0" y="80.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="188.0" y="100.0" text-anchor="middle">← LSTM</text><line class="edge" x1="188.0" y1="218.0" x2="188.0" y2="182.0" marker-end="url(#ah)"/><line class="edge" x1="218.0" y1="165.0" x2="244.0" y2="165.0" marker-end="url(#ah)"/><line class="edge" x1="246.0" y1="95.0" x2="220.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-1" x="246.0" y="150.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="276.0" y="170.0" text-anchor="middle">LSTM →</text><rect class="box-2" x="246.0" y="80.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="276.0" y="100.0" text-anchor="middle">← LSTM</text><line class="edge" x1="276.0" y1="218.0" x2="276.0" y2="182.0" marker-end="url(#ah)"/><line class="edge" x1="306.0" y1="165.0" x2="332.0" y2="165.0" marker-end="url(#ah)"/><line class="edge" x1="334.0" y1="95.0" x2="308.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-1" x="334.0" y="150.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="364.0" y="170.0" text-anchor="middle">LSTM →</text><rect class="box-2" x="334.0" y="80.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="364.0" y="100.0" text-anchor="middle">← LSTM</text><line class="edge" x1="364.0" y1="218.0" x2="364.0" y2="182.0" marker-end="url(#ah)"/><line class="edge" x1="394.0" y1="165.0" x2="420.0" y2="165.0" marker-end="url(#ah)"/><line class="edge" x1="422.0" y1="95.0" x2="396.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-1" x="422.0" y="150.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="452.0" y="170.0" text-anchor="middle">LSTM →</text><rect class="box-2" x="422.0" y="80.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="452.0" y="100.0" text-anchor="middle">← LSTM</text><line class="edge" x1="452.0" y1="218.0" x2="452.0" y2="182.0" marker-end="url(#ah)"/><line class="edge" x1="482.0" y1="165.0" x2="508.0" y2="165.0" marker-end="url(#ah)"/><line class="edge" x1="510.0" y1="95.0" x2="484.0" y2="95.0" marker-end="url(#ah)"/><rect class="box-1" x="510.0" y="150.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="540.0" y="170.0" text-anchor="middle">LSTM →</text><rect class="box-2" x="510.0" y="80.0" width="60.0" height="30.0" rx="6"/><text class="t-tick" x="540.0" y="100.0" text-anchor="middle">← LSTM</text><line class="edge" x1="540.0" y1="218.0" x2="540.0" y2="182.0" marker-end="url(#ah)"/><line class="edge-dim" x1="540.0" y1="150.0" x2="540.0" y2="112.0"/><text class="t-s1" x="140.0" y="170.0" text-anchor="end">left to right</text><text class="t-s2" x="140.0" y="100.0" text-anchor="end">right to left</text><text class="t-note" x="590.0" y="60.0" text-anchor="start">vector for "bank"</text><rect class="box-ghost" x="587.0" y="73.0" width="68.0" height="20.0" rx="4"/><g class="mark"><rect class="s2" x="590.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.61"/></g><g class="mark"><rect class="s2" x="606.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.86"/></g><g class="mark"><rect class="s2" x="622.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.44"/></g><g class="mark"><rect class="s2" x="638.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.95"/></g><rect class="box-ghost" x="653.0" y="73.0" width="68.0" height="20.0" rx="4"/><g class="mark"><rect class="s1" x="656.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.95"/></g><g class="mark"><rect class="s1" x="672.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.40"/></g><g class="mark"><rect class="s1" x="688.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.84"/></g><g class="mark"><rect class="s1" x="704.0" y="76.0" width="14" height="14" rx="2" style="fill-opacity:0.62"/></g><text class="t-muted" x="590.0" y="112.0" text-anchor="start">← half  +  → half</text><text class="t-muted" x="20.0" y="272.0" text-anchor="start">Concatenated, not mixed: inside each reader, information flows only one way.</text><line class="edge-2" x1="570.0" y1="95.0" x2="586.0" y2="84.0"/><line class="edge-1" x1="570.0" y1="165.0" x2="686.0" y2="92.0"/></svg><figcaption>ELMo's vector for "bank", drawn. A left-to-right LSTM and a right-to-left LSTM each read the sentence on their own. The vector for "bank" is the forward state glued to the backward state. Inside each reader, information flows one way only.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 380" role="img" aria-label="Cosine similarity between BERT output vectors for the word bank in four sentences. The two river sentences are close to each other, the two money sentences are close to each other, and river versus money pairs are much less similar."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="386.0" y="28.0" text-anchor="middle">cosine similarity of the output vectors of "bank"</text><text class="t-tick" x="262.0" y="73.0" text-anchor="end">[1] river bank</text><g class="mark"><title>[1] river bank → [1] river bank: 1.00</title><rect class="cell" x="271.0" y="41.0" width="56.0" height="56.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="299.0" y="73.0" text-anchor="middle">1.00</text><g class="mark"><title>[1] river bank → [2] bank of river: 0.75</title><rect class="cell" x="329.0" y="41.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.747"/></g><text class="t-cell on" x="357.0" y="73.0" text-anchor="middle">0.75</text><g class="mark"><title>[1] river bank → [3] savings bank: 0.48</title><rect class="cell" x="387.0" y="41.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.477"/></g><text class="t-cell" x="415.0" y="73.0" text-anchor="middle">0.48</text><g class="mark"><title>[1] river bank → [4] bank loan: 0.43</title><rect class="cell" x="445.0" y="41.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.432"/></g><text class="t-cell" x="473.0" y="73.0" text-anchor="middle">0.43</text><text class="t-tick" x="262.0" y="131.0" text-anchor="end">[2] bank of river</text><g class="mark"><title>[2] bank of river → [1] river bank: 0.75</title><rect class="cell" x="271.0" y="99.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.747"/></g><text class="t-cell on" x="299.0" y="131.0" text-anchor="middle">0.75</text><g class="mark"><title>[2] bank of river → [2] bank of river: 1.00</title><rect class="cell" x="329.0" y="99.0" width="56.0" height="56.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="357.0" y="131.0" text-anchor="middle">1.00</text><g class="mark"><title>[2] bank of river → [3] savings bank: 0.46</title><rect class="cell" x="387.0" y="99.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.458"/></g><text class="t-cell" x="415.0" y="131.0" text-anchor="middle">0.46</text><g class="mark"><title>[2] bank of river → [4] bank loan: 0.48</title><rect class="cell" x="445.0" y="99.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.479"/></g><text class="t-cell" x="473.0" y="131.0" text-anchor="middle">0.48</text><text class="t-tick" x="262.0" y="189.0" text-anchor="end">[3] savings bank</text><g class="mark"><title>[3] savings bank → [1] river bank: 0.48</title><rect class="cell" x="271.0" y="157.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.477"/></g><text class="t-cell" x="299.0" y="189.0" text-anchor="middle">0.48</text><g class="mark"><title>[3] savings bank → [2] bank of river: 0.46</title><rect class="cell" x="329.0" y="157.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.458"/></g><text class="t-cell" x="357.0" y="189.0" text-anchor="middle">0.46</text><g class="mark"><title>[3] savings bank → [3] savings bank: 1.00</title><rect class="cell" x="387.0" y="157.0" width="56.0" height="56.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="415.0" y="189.0" text-anchor="middle">1.00</text><g class="mark"><title>[3] savings bank → [4] bank loan: 0.79</title><rect class="cell" x="445.0" y="157.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.786"/></g><text class="t-cell on" x="473.0" y="189.0" text-anchor="middle">0.79</text><text class="t-tick" x="262.0" y="247.0" text-anchor="end">[4] bank loan</text><g class="mark"><title>[4] bank loan → [1] river bank: 0.43</title><rect class="cell" x="271.0" y="215.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.432"/></g><text class="t-cell" x="299.0" y="247.0" text-anchor="middle">0.43</text><g class="mark"><title>[4] bank loan → [2] bank of river: 0.48</title><rect class="cell" x="329.0" y="215.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.479"/></g><text class="t-cell" x="357.0" y="247.0" text-anchor="middle">0.48</text><g class="mark"><title>[4] bank loan → [3] savings bank: 0.79</title><rect class="cell" x="387.0" y="215.0" width="56.0" height="56.0" rx="2" style="fill-opacity:0.786"/></g><text class="t-cell on" x="415.0" y="247.0" text-anchor="middle">0.79</text><g class="mark"><title>[4] bank loan → [4] bank loan: 1.00</title><rect class="cell" x="445.0" y="215.0" width="56.0" height="56.0" rx="2" style="fill-opacity:1.000"/></g><text class="t-cell on" x="473.0" y="247.0" text-anchor="middle">1.00</text><text class="t-tick" x="299.0" y="282.0" text-anchor="end" transform="rotate(-50 299.0 282.0)">[1] river bank</text><text class="t-tick" x="357.0" y="282.0" text-anchor="end" transform="rotate(-50 357.0 282.0)">[2] bank of river</text><text class="t-tick" x="415.0" y="282.0" text-anchor="end" transform="rotate(-50 415.0 282.0)">[3] savings bank</text><text class="t-tick" x="473.0" y="282.0" text-anchor="end" transform="rotate(-50 473.0 282.0)">[4] bank loan</text><text class="t-tick" x="530.0" y="70.0" text-anchor="start">river vs river: 0.747</text><text class="t-tick" x="530.0" y="92.0" text-anchor="start">money vs money: 0.786</text><text class="t-tick" x="530.0" y="114.0" text-anchor="start">river vs money: 0.432 to 0.479</text><text class="t-note" x="530.0" y="160.0" text-anchor="start">The input (static) vector</text><text class="t-note" x="530.0" y="180.0" text-anchor="start">of "bank" is one fixed row</text><text class="t-note" x="530.0" y="200.0" text-anchor="start">of the table: similarity</text><text class="t-note" x="530.0" y="220.0" text-anchor="start">1.000 for every pair.</text></svg><figcaption>Cosine similarity of BERT's output vectors for "bank". The two river sentences are close (0.747), the two money sentences are close (0.786), and every river and money pair is far apart (0.432 to 0.479). A static word embedding would give 1.000 everywhere.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 760 312" role="img" aria-label="Transfer learning. In vision, a network is pre-trained once on ImageNet labels and then fine-tuned for many other image tasks. BERT does the same for language, but its pre-training data is unlabelled text."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The transfer-learning recipe, in vision and in language</text><text class="t-note" x="20.0" y="60.0" text-anchor="start">vision</text><rect class="box" x="20.0" y="74.0" width="150.0" height="64.0" rx="10"/><text class="t-tick" x="95.0" y="100.0" text-anchor="middle">millions of labelled photos</text><text class="t-muted" x="95.0" y="118.0" text-anchor="middle">ImageNet classes</text><line class="edge" x1="174.0" y1="106.0" x2="214.0" y2="106.0" marker-end="url(#ah)"/><rect class="box-2" x="218.0" y="82.0" width="110.0" height="48.0" rx="12"/><text class="t-big" x="273.0" y="104.0" text-anchor="middle">CNN</text><text class="t-muted" x="273.0" y="122.0" text-anchor="middle">pre-trained</text><line class="edge" x1="330.0" y1="106.0" x2="398.0" y2="78.0" marker-end="url(#ah)"/><rect class="box-2" x="402.0" y="66.0" width="88.0" height="24.0" rx="6"/><text class="t-tick" x="446.0" y="82.0" text-anchor="middle">copy</text><line class="edge" x1="492.0" y1="78.0" x2="512.0" y2="78.0" marker-end="url(#ah)"/><text class="t-tick" x="518.0" y="82.0" text-anchor="start">fine-tune: spot tumours</text><line class="edge" x1="330.0" y1="106.0" x2="398.0" y2="108.0" marker-end="url(#ah)"/><rect class="box-2" x="402.0" y="96.0" width="88.0" height="24.0" rx="6"/><text class="t-tick" x="446.0" y="112.0" text-anchor="middle">copy</text><line class="edge" x1="492.0" y1="108.0" x2="512.0" y2="108.0" marker-end="url(#ah)"/><text class="t-tick" x="518.0" y="112.0" text-anchor="start">fine-tune: find cars</text><line class="edge" x1="330.0" y1="106.0" x2="398.0" y2="138.0" marker-end="url(#ah)"/><rect class="box-2" x="402.0" y="126.0" width="88.0" height="24.0" rx="6"/><text class="t-tick" x="446.0" y="142.0" text-anchor="middle">copy</text><line class="edge" x1="492.0" y1="138.0" x2="512.0" y2="138.0" marker-end="url(#ah)"/><text class="t-tick" x="518.0" y="142.0" text-anchor="start">fine-tune: sort plants</text><text class="t-note" x="20.0" y="180.0" text-anchor="start">language (BERT)</text><rect class="box" x="20.0" y="194.0" width="150.0" height="64.0" rx="10"/><text class="t-tick" x="95.0" y="220.0" text-anchor="middle">3.3B words, no labels</text><text class="t-muted" x="95.0" y="238.0" text-anchor="middle">masked LM + NSP</text><line class="edge" x1="174.0" y1="226.0" x2="214.0" y2="226.0" marker-end="url(#ah)"/><rect class="box-1" x="218.0" y="202.0" width="110.0" height="48.0" rx="12"/><text class="t-big" x="273.0" y="224.0" text-anchor="middle">BERT</text><text class="t-muted" x="273.0" y="242.0" text-anchor="middle">pre-trained</text><line class="edge" x1="330.0" y1="226.0" x2="398.0" y2="198.0" marker-end="url(#ah)"/><rect class="box-1" x="402.0" y="186.0" width="88.0" height="24.0" rx="6"/><text class="t-tick" x="446.0" y="202.0" text-anchor="middle">copy</text><line class="edge" x1="492.0" y1="198.0" x2="512.0" y2="198.0" marker-end="url(#ah)"/><text class="t-tick" x="518.0" y="202.0" text-anchor="start">fine-tune: sentiment</text><line class="edge" x1="330.0" y1="226.0" x2="398.0" y2="228.0" marker-end="url(#ah)"/><rect class="box-1" x="402.0" y="216.0" width="88.0" height="24.0" rx="6"/><text class="t-tick" x="446.0" y="232.0" text-anchor="middle">copy</text><line class="edge" x1="492.0" y1="228.0" x2="512.0" y2="228.0" marker-end="url(#ah)"/><text class="t-tick" x="518.0" y="232.0" text-anchor="start">fine-tune: answer questions</text><line class="edge" x1="330.0" y1="226.0" x2="398.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="402.0" y="246.0" width="88.0" height="24.0" rx="6"/><text class="t-tick" x="446.0" y="262.0" text-anchor="middle">copy</text><line class="edge" x1="492.0" y1="258.0" x2="512.0" y2="258.0" marker-end="url(#ah)"/><text class="t-tick" x="518.0" y="262.0" text-anchor="start">fine-tune: find names</text><text class="t-muted" x="20.0" y="300.0" text-anchor="start">Step 1 is done once on a huge dataset; step 2 starts every new task from those weights instead of from random numbers.</text></svg><figcaption>The transfer-learning recipe in vision and in language. Step 1, done once: pre-train a big network on a huge dataset (ImageNet's 1.2 million labelled photos; BERT's 3.3 billion words of unlabeled text). Step 2, done for every new task: start from a copy of those weights and fine-tune.</figcaption></figure>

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

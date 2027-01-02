---
title: "Inside BERT: One Stack, Two Sizes"
description: "Section 3 of the BERT paper, line by line: the two steps, Figure 1, the stack of Transformer layers, what L, H and A mean, and why one blocked triangle makes a decoder out of an encoder."
part: 2.1
covers: "§3, Figure 1, footnotes 1 to 4"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

You download BERT. It is one file with 110 million numbers in it. The same file can sort reviews, find names and answer questions, after a short training for each. What is this thing made of, and why does one design fit all these jobs?

This page opens the box from the outside. It reads the first half of Section 3 of the paper: the two steps, the main picture, the stack of layers and the two sizes. Whatever can be checked, we check on the released model, `bert-base-uncased`.

BERT is made in two steps. In **pre-training**, the model learns from a huge amount of plain text, without labels. In **fine-tuning**, a copy of it is trained a little more, on labelled examples of one task. The paper says that the copies are "initialized with the same pre-trained parameters".

> [!DEFINITION] Initialized with
> The numbers a model starts from before training. "Initialized with the pre-trained parameters" means the copy starts as an exact clone of pre-trained BERT, not from random numbers.

> [!PAPER] · §3, Figure 1
> [![Figure 1 of the BERT paper. Left, pre-training: an unlabeled sentence A and B pair goes in as [CLS], the tokens of masked sentence A, [SEP], and the tokens of masked sentence B. BERT turns input embeddings E into outputs C and T; C feeds NSP and the T vectors feed Mask LM. Right, fine-tuning: the same BERT is copied for MNLI, NER and SQuAD; for SQuAD a question and a paragraph go in and start and end span outputs come out](/img/papers/bert/p2-figure1.png)](/img/papers/bert/p2-figure1.png)
>
> **What it says:** "Apart from output layers, the same architectures are used in both pre-training and fine-tuning." "During fine-tuning, all parameters are fine-tuned." `[CLS]` is added in front of every input, and `[SEP]` separates two pieces of text, such as a question and its answer.
>
> **What it means:**
>
> This one picture shows the whole system. The left side is the long general course; the right side is the short course for each task. The big box in the middle is the same on both sides.
>
> The question-answering example on the right is the paper's running example for Section 3. A question and a paragraph go in together, separated by `[SEP]`, and the model points at the answer in the paragraph.
>
> Learn to read this figure and the rest of the paper is easy to follow. Our list reads it from bottom to top.

How to read Figure 1, from bottom to top:

- **Bottom (pink):** the input tokens. `[CLS]`, then the tokens of sentence A (Tok 1 to Tok N), then `[SEP]`, then the tokens of sentence B (Tok 1 to Tok M).
- **Yellow:** **E**, the input embedding of each token. We build one by hand in [three vectors in](bert-three-vectors-in-one-out.md).
- **Blue box:** BERT itself, the stack of layers. Every position is connected to every other (the faint lines).
- **Green (top):** the outputs. **C** is the output for `[CLS]`. **T₁, …, T_N** and **T₁′, …, T_M′** are the outputs for the other tokens.
- **Red arrows (top):** the output layers. In pre-training, C feeds **NSP** (next sentence prediction: does B really follow A?). The T vectors at the hidden places feed **Mask LM** (which word was hidden?). In fine-tuning, the output layer depends on the task. For **SQuAD** (question answering), the T vectors of the paragraph say where the answer starts and ends.

<figure class="fig"><svg viewBox="0 0 760 360" role="img" aria-label="Figure 1 redrawn. Left, pre-training: a masked sentence pair goes in; C feeds next sentence prediction and the T vectors at masked positions feed the masked language model. Right, fine-tuning for SQuAD: the same encoder with the same starting weights reads a question and a paragraph, and only the output layer changes: start and end scores over the paragraph tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="190.0" y="24.0" text-anchor="middle">Pre-training</text><rect class="box-on" x="12.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="35.0" y="318.5" text-anchor="middle">[CLS]</text><rect class="box-1" x="64.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="87.0" y="318.5" text-anchor="middle">my</text><rect class="box-mask" x="116.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="139.0" y="318.5" text-anchor="middle">[MASK]</text><rect class="box" x="168.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="191.0" y="318.5" text-anchor="middle">[SEP]</text><rect class="box-2" x="220.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="243.0" y="318.5" text-anchor="middle">he</text><rect class="box-mask" x="272.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="295.0" y="318.5" text-anchor="middle">[MASK]</text><rect class="box" x="324.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="347.0" y="318.5" text-anchor="middle">[SEP]</text><text class="t-muted" x="190.0" y="346.0" text-anchor="middle">sentence A, sentence B (masked)</text><line class="edge" x1="35.0" y1="298.0" x2="35.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="87.0" y1="298.0" x2="87.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="139.0" y1="298.0" x2="139.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="191.0" y1="298.0" x2="191.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="243.0" y1="298.0" x2="243.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="295.0" y1="298.0" x2="295.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="347.0" y1="298.0" x2="347.0" y2="280.0" marker-end="url(#ah)"/><rect class="box-4" x="12.0" y="250.0" width="360.0" height="28.0" rx="6"/><text class="t-tick" x="192.0" y="269.0" text-anchor="middle">E: input embeddings</text><rect class="box-1" x="12.0" y="166.0" width="360.0" height="72.0" rx="12"/><text class="t-big" x="192.0" y="198.0" text-anchor="middle">BERT</text><text class="t-muted" x="192.0" y="218.0" text-anchor="middle">same encoder, same starting weights</text><line class="edge" x1="192.0" y1="248.0" x2="192.0" y2="240.0" marker-end="url(#ah)"/><rect class="box-on" x="12.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="35.0" y="130.5" text-anchor="middle">C</text><rect class="box-3" x="64.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="87.0" y="130.5" text-anchor="middle">T₁</text><rect class="box-3" x="116.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="139.0" y="130.5" text-anchor="middle">T₂</text><rect class="box-3" x="168.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="191.0" y="130.5" text-anchor="middle">T</text><rect class="box-3" x="220.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="243.0" y="130.5" text-anchor="middle">T₁′</text><rect class="box-3" x="272.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="295.0" y="130.5" text-anchor="middle">T₂′</text><rect class="box-3" x="324.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="347.0" y="130.5" text-anchor="middle">T</text><line class="edge" x1="35.0" y1="164.0" x2="35.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="87.0" y1="164.0" x2="87.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="139.0" y1="164.0" x2="139.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="191.0" y1="164.0" x2="191.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="243.0" y1="164.0" x2="243.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="295.0" y1="164.0" x2="295.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="347.0" y1="164.0" x2="347.0" y2="142.0" marker-end="url(#ah)"/><line class="edge-on" x1="35.0" y1="110.0" x2="35.0" y2="74.0"/><rect class="box-on" x="12.0" y="44.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="35.0" y="63.0" text-anchor="middle">NSP</text><text class="t-muted" x="35.0" y="38.0" text-anchor="middle">IsNext?</text><line class="edge-1" x1="139.0" y1="110.0" x2="139.0" y2="74.0"/><rect class="box-mask" x="109.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-tick" x="139.0" y="63.0" text-anchor="middle">Mask LM</text><line class="edge-1" x1="295.0" y1="110.0" x2="295.0" y2="74.0"/><rect class="box-mask" x="265.0" y="44.0" width="60.0" height="28.0" rx="6"/><text class="t-tick" x="295.0" y="63.0" text-anchor="middle">Mask LM</text><text class="t-muted" x="139.0" y="38.0" text-anchor="middle">"dog"</text><text class="t-muted" x="295.0" y="38.0" text-anchor="middle">"likes"</text><text class="t-title" x="570.0" y="24.0" text-anchor="middle">Fine-tuning (SQuAD)</text><rect class="box-on" x="392.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="415.0" y="318.5" text-anchor="middle">[CLS]</text><rect class="box-1" x="444.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="467.0" y="318.5" text-anchor="middle">who</text><rect class="box-1" x="496.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="519.0" y="318.5" text-anchor="middle">won</text><rect class="box" x="548.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="571.0" y="318.5" text-anchor="middle">[SEP]</text><rect class="box-2" x="600.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="623.0" y="318.5" text-anchor="middle">Ada</text><rect class="box-2" x="652.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="675.0" y="318.5" text-anchor="middle">won</text><rect class="box" x="704.0" y="300.0" width="46.0" height="28.0" rx="6"/><text class="t-muted" x="727.0" y="318.5" text-anchor="middle">[SEP]</text><text class="t-muted" x="570.0" y="346.0" text-anchor="middle">question, paragraph</text><line class="edge" x1="415.0" y1="298.0" x2="415.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="467.0" y1="298.0" x2="467.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="519.0" y1="298.0" x2="519.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="571.0" y1="298.0" x2="571.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="623.0" y1="298.0" x2="623.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="675.0" y1="298.0" x2="675.0" y2="280.0" marker-end="url(#ah)"/><line class="edge" x1="727.0" y1="298.0" x2="727.0" y2="280.0" marker-end="url(#ah)"/><rect class="box-4" x="392.0" y="250.0" width="360.0" height="28.0" rx="6"/><text class="t-tick" x="572.0" y="269.0" text-anchor="middle">E: input embeddings</text><rect class="box-1" x="392.0" y="166.0" width="360.0" height="72.0" rx="12"/><text class="t-big" x="572.0" y="198.0" text-anchor="middle">BERT</text><text class="t-muted" x="572.0" y="218.0" text-anchor="middle">same encoder, same starting weights</text><line class="edge" x1="572.0" y1="248.0" x2="572.0" y2="240.0" marker-end="url(#ah)"/><rect class="box-on" x="392.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="415.0" y="130.5" text-anchor="middle">C</text><rect class="box-3" x="444.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="467.0" y="130.5" text-anchor="middle">T₁</text><rect class="box-3" x="496.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="519.0" y="130.5" text-anchor="middle">T₂</text><rect class="box-3" x="548.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="571.0" y="130.5" text-anchor="middle">T</text><rect class="box-3" x="600.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="623.0" y="130.5" text-anchor="middle">T₁′</text><rect class="box-3" x="652.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="675.0" y="130.5" text-anchor="middle">T₂′</text><rect class="box-3" x="704.0" y="112.0" width="46.0" height="28.0" rx="6"/><text class="t-tick" x="727.0" y="130.5" text-anchor="middle">T</text><line class="edge" x1="415.0" y1="164.0" x2="415.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="467.0" y1="164.0" x2="467.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="519.0" y1="164.0" x2="519.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="571.0" y1="164.0" x2="571.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="623.0" y1="164.0" x2="623.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="675.0" y1="164.0" x2="675.0" y2="142.0" marker-end="url(#ah)"/><line class="edge" x1="727.0" y1="164.0" x2="727.0" y2="142.0" marker-end="url(#ah)"/><line class="edge-1" x1="623.0" y1="110.0" x2="623.0" y2="74.0"/><rect class="box-3" x="597.0" y="44.0" width="52.0" height="28.0" rx="6"/><text class="t-tick" x="623.0" y="63.0" text-anchor="middle">start</text><line class="edge-1" x1="623.0" y1="110.0" x2="675.0" y2="74.0"/><rect class="box-3" x="673.0" y="44.0" width="52.0" height="28.0" rx="6"/><text class="t-tick" x="699.0" y="63.0" text-anchor="middle">end</text><text class="t-muted" x="635.0" y="38.0" text-anchor="middle">answer span: "Ada"</text><text class="t-muted" x="415.0" y="98.0" text-anchor="middle">C unused</text><line class="edge-dim" x1="378.0" y1="40.0" x2="378.0" y2="340.0"/></svg><figcaption>Figure 1 redrawn with real words. Left, pre-training: "[CLS] my [MASK] [SEP] he [MASK] [SEP]"; C feeds the IsNext question, the T vectors at the masked positions predict "dog" and "likes". Right, fine-tuning on SQuAD: a question and a paragraph go through the same encoder, starting from the same weights, and the paragraph's T vectors predict where the answer "Ada" starts and ends. C is unused there.</figcaption></figure>

> [!DEFINITION] MNLI, NER, SQuAD
> Three of the downstream tasks in Figure 1. **MNLI** (MultiNLI): natural language inference on sentence pairs. **NER**: named entity recognition, a label for every token. **SQuAD**: question answering, find the answer span in a paragraph. They come back in [fine-tuning](part-4-fine-tuning-and-results.md).

> [!PAPER] · §3
> [![A distinctive feature of BERT is its unified architecture across different tasks](/img/papers/bert/p2-unified.png)](/img/papers/bert/p2-unified.png)
> [![There is minimal difference between the pre-trained architecture and the final downstream architecture. Then the Model Architecture paragraph: a multi-layer bidirectional Transformer encoder based on the original implementation of Vaswani et al. 2017, almost identical to the original](/img/papers/bert/p2-architecture.png)](/img/papers/bert/p2-architecture.png)
>
> **What it says:** "A distinctive feature of BERT is its unified architecture across different tasks." There is "minimal difference between the pre-trained architecture and the final downstream architecture". The model is "a multi-layer bidirectional Transformer encoder" based on Vaswani et al. (2017), released in the `tensor2tensor` library, and "almost identical to the original".
>
> **What it means:**
>
> Think of one engine that goes into a car, a boat and a generator. Only the parts attached to it change. BERT's encoder is that engine, and only the output layer changes from task to task.
>
> The "Model Architecture" paragraph then says where the engine comes from. BERT invents no new kind of layer. The architecture is the standard 2017 Transformer encoder. Everything new is in how it is trained.

## The model: a stack of Transformer encoder layers {§3}

The paper skips the details of the Transformer and points to Vaswani et al. (2017) and the guide "The Annotated Transformer". Here is the short version, enough to follow the rest of the paper.

> [!DEFINITION] Layer (Transformer block)
> One repeated unit of the model. Each layer takes one vector per token and returns one improved vector per token, of the same size. BERT stacks 12 or 24 identical layers, each with its own weights.

> [!DEFINITION] Hidden size
> How many numbers are in each token's vector inside the model. BERT-base uses 768. It stays the same from the first layer to the last.

> [!DEFINITION] Self-attention head
> One attention calculation: every token compares itself with every other token, decides how much to look at each, and mixes in their information. A layer runs several heads side by side; each can learn a different pattern. One may follow the previous word, another may link a pronoun to its noun. See the [attention series](/writings/attention-1-self-attention/) for the full story.

Every BERT layer has the same two parts:

1. **Self-attention** with A heads: each token gathers information from the other tokens.
2. **A feed-forward network**: each token's vector is processed on its own by two matrix multiplications with a non-linear step between them.

After each part there is an **add-and-normalise** step. The part's output is added to its input (a "residual connection"). Then the sum is normalised with **LayerNorm**. Written as equations, for the vectors $$h$$ of all tokens entering a layer:

$$
h' = \text{LayerNorm}\big(h + \text{MultiHeadAttention}(h)\big)
$$

$$
\text{output} = \text{LayerNorm}\big(h' + \text{FFN}(h')\big), \qquad \text{FFN}(x) = \text{GELU}(x W_1 + b_1)\, W_2 + b_2
$$

where:

- $$h$$ holds one $$H$$-number vector per token (the input of the layer), and $$h'$$ is the result after attention;
- $$\text{MultiHeadAttention}$$ runs $$A$$ attention heads in parallel and joins their results;
- $$W_1$$ is an $$H \times 4H$$ matrix and $$W_2$$ a $$4H \times H$$ matrix, with bias vectors $$b_1$$ and $$b_2$$. The feed-forward network makes each vector four times wider, then narrows it back;
- $$\text{GELU}$$ is a smooth version of "keep positive numbers, set negative ones to zero" ([its shape](bert-inside-one-layer.md#gelu-instead-of-relu));
- $$\text{LayerNorm}$$ rescales each vector to have mean 0 and spread 1, then applies a learned scale and shift.

> [!DEFINITION] Residual connection
> Adding a block's input to its output: output = input + block(input). The block only has to learn a correction. This keeps deep stacks of layers trainable.

> [!DEFINITION] LayerNorm (layer normalisation)
> A step that rescales each token's vector so its numbers have average 0 and spread 1, then multiplies and shifts them by two learned vectors. It keeps the numbers in a stable range from layer to layer.

The paper hands the details to Vaswani et al. and to "The Annotated Transformer" in two footnotes:

> [!PAPER] · §3, footnotes 1 and 2
> [![Footnotes 1 and 2 of the BERT paper: the tensor2tensor library on GitHub, and The Annotated Transformer at nlp.seas.harvard.edu](/img/papers/bert/p2-footnotes12.png)](/img/papers/bert/p2-footnotes12.png)
>
> **What it says:** these are the two links behind "the tensor2tensor library" and "excellent guides such as The Annotated Transformer". Footnote 1 is Google's [tensor2tensor](https://github.com/tensorflow/tensor2tensor) code; footnote 2 is [The Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html), a line-by-line code walk-through of Vaswani et al. by Harvard NLP.
>
> **What it means:**
>
> Footnotes like these tell you where to look instead of repeating the text. The authors skip the Transformer's details on purpose, because the code and a good guide already exist.
>
> BERT's code started from that Transformer code, so its layer is the 2017 one, with a different activation function.

<figure class="fig"><svg viewBox="0 0 760 410" role="img" aria-label="The BERT-base encoder. Tokens become input embeddings, pass up through 12 identical layers of self-attention and feed-forward, and come out as one 768-number vector per token: C for [CLS] and T for the others."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><g transform="translate(-60,0)"><rect class="box-2" x="150.0" y="360.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="185.0" y="379.5" text-anchor="middle">[CLS]</text><rect class="box" x="230.0" y="360.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="265.0" y="379.5" text-anchor="middle">my</text><rect class="box" x="310.0" y="360.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="345.0" y="379.5" text-anchor="middle">dog</text><rect class="box" x="390.0" y="360.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="425.0" y="379.5" text-anchor="middle">is</text><rect class="box" x="470.0" y="360.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="505.0" y="379.5" text-anchor="middle">cute</text><rect class="box-2" x="550.0" y="360.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="585.0" y="379.5" text-anchor="middle">[SEP]</text><text class="t-muted" x="140.0" y="380.0" text-anchor="end">tokens</text><rect class="box-4" x="140.0" y="300.0" width="490.0" height="34.0" rx="8"/><text class="t-tick" x="385.0" y="322.0" text-anchor="middle">input embeddings: token + segment + position (768 numbers each)</text><line class="edge" x1="185.0" y1="358.0" x2="185.0" y2="336.0" marker-end="url(#ah)"/><line class="edge" x1="265.0" y1="358.0" x2="265.0" y2="336.0" marker-end="url(#ah)"/><line class="edge" x1="345.0" y1="358.0" x2="345.0" y2="336.0" marker-end="url(#ah)"/><line class="edge" x1="425.0" y1="358.0" x2="425.0" y2="336.0" marker-end="url(#ah)"/><line class="edge" x1="505.0" y1="358.0" x2="505.0" y2="336.0" marker-end="url(#ah)"/><line class="edge" x1="585.0" y1="358.0" x2="585.0" y2="336.0" marker-end="url(#ah)"/><rect class="box-1" x="140.0" y="236.0" width="490.0" height="44.0" rx="10"/><text class="t-note" x="150.0" y="254.0" text-anchor="start">layer 1</text><rect class="box" x="240.0" y="244.0" width="180.0" height="28.0" rx="6"/><text class="t-tick" x="330.0" y="262.0" text-anchor="middle">self-attention, 12 heads</text><rect class="box" x="432.0" y="244.0" width="188.0" height="28.0" rx="6"/><text class="t-tick" x="526.0" y="262.0" text-anchor="middle">feed-forward 768→3072→768</text><rect class="box-1" x="140.0" y="176.0" width="490.0" height="44.0" rx="10"/><text class="t-note" x="150.0" y="194.0" text-anchor="start">layer 2</text><rect class="box" x="240.0" y="184.0" width="180.0" height="28.0" rx="6"/><text class="t-tick" x="330.0" y="202.0" text-anchor="middle">self-attention, 12 heads</text><rect class="box" x="432.0" y="184.0" width="188.0" height="28.0" rx="6"/><text class="t-tick" x="526.0" y="202.0" text-anchor="middle">feed-forward 768→3072→768</text><rect class="box-1" x="140.0" y="116.0" width="490.0" height="44.0" rx="10"/><text class="t-note" x="150.0" y="134.0" text-anchor="start">layer 12</text><rect class="box" x="240.0" y="124.0" width="180.0" height="28.0" rx="6"/><text class="t-tick" x="330.0" y="142.0" text-anchor="middle">self-attention, 12 heads</text><rect class="box" x="432.0" y="124.0" width="188.0" height="28.0" rx="6"/><text class="t-tick" x="526.0" y="142.0" text-anchor="middle">feed-forward 768→3072→768</text><line class="edge" x1="385.0" y1="298.0" x2="385.0" y2="282.0" marker-end="url(#ah)"/><line class="edge" x1="385.0" y1="234.0" x2="385.0" y2="222.0" marker-end="url(#ah)"/><text class="t-muted" x="150.0" y="172.5" text-anchor="start">(9 more layers in between)</text><rect class="box-3" x="150.0" y="66.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="185.0" y="85.5" text-anchor="middle">C</text><rect class="box-3" x="230.0" y="66.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="265.0" y="85.5" text-anchor="middle">T₁</text><rect class="box-3" x="310.0" y="66.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="345.0" y="85.5" text-anchor="middle">T₂</text><rect class="box-3" x="390.0" y="66.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="425.0" y="85.5" text-anchor="middle">T₃</text><rect class="box-3" x="470.0" y="66.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="505.0" y="85.5" text-anchor="middle">T₄</text><rect class="box-3" x="550.0" y="66.0" width="70.0" height="30.0" rx="6"/><text class="t-tick" x="585.0" y="85.5" text-anchor="middle">T₅</text><text class="t-muted" x="140.0" y="86.0" text-anchor="end">outputs</text><line class="edge" x1="185.0" y1="114.0" x2="185.0" y2="98.0" marker-end="url(#ah)"/><line class="edge" x1="265.0" y1="114.0" x2="265.0" y2="98.0" marker-end="url(#ah)"/><line class="edge" x1="345.0" y1="114.0" x2="345.0" y2="98.0" marker-end="url(#ah)"/><line class="edge" x1="425.0" y1="114.0" x2="425.0" y2="98.0" marker-end="url(#ah)"/><line class="edge" x1="505.0" y1="114.0" x2="505.0" y2="98.0" marker-end="url(#ah)"/><line class="edge" x1="585.0" y1="114.0" x2="585.0" y2="98.0" marker-end="url(#ah)"/></g><text class="t-note" x="590.0" y="84.0" text-anchor="start">H = 768</text><text class="t-tick" x="590.0" y="102.0" text-anchor="start">numbers per token</text><text class="t-tick" x="590.0" y="120.0" text-anchor="start">at every level</text><text class="t-note" x="590.0" y="186.0" text-anchor="start">L = 12 layers</text><text class="t-tick" x="590.0" y="204.0" text-anchor="start">stacked</text><text class="t-note" x="590.0" y="250.0" text-anchor="start">A = 12 heads</text><text class="t-tick" x="590.0" y="268.0" text-anchor="start">in every layer</text><text class="t-title" x="20.0" y="30.0" text-anchor="start">BERT-base: L = 12, H = 768, A = 12</text></svg><figcaption>The BERT-base encoder. Tokens become input embeddings, go up through 12 identical layers (each with 12-head self-attention and a feed-forward network), and come out as one 768-number vector per token: C for [CLS] and T for every other token.</figcaption></figure>

## Two model sizes: L, H and A {§3}

> [!PAPER] · §3
> [![We denote the number of layers as L, the hidden size as H, and the number of self-attention heads as A. BERT-BASE: L=12, H=768, A=12, Total Parameters=110M. BERT-LARGE: L=24, H=1024, A=16, Total Parameters=340M. BERT-BASE was chosen to have the same model size as OpenAI GPT. BERT uses bidirectional self-attention, while the GPT Transformer uses constrained self-attention where every token can only attend to context to its left](/img/papers/bert/p2-sizes.png)](/img/papers/bert/p2-sizes.png)
>
> **What it says:** **L** is the number of layers, **H** the hidden size, **A** the number of attention heads. Two sizes: **BERT-base** (L=12, H=768, A=12, 110M parameters) and **BERT-large** (L=24, H=1024, A=16, 340M parameters). BERT-base "was chosen to have the same model size as OpenAI GPT for comparison purposes". The one critical difference: "bidirectional self-attention" in BERT versus "constrained self-attention where every token can only attend to context to its left" in GPT.
>
> **What it means:**
>
> To compare two cooks fairly, give them the same kitchen and the same food. BERT-base was made the same size as GPT for this reason. So when BERT-base wins, the size is not the reason.
>
> The main difference in the design is the direction of attention. The training differs too: BERT has other tasks, more text and larger batches (Appendix A.4). [Taking BERT apart](part-5-ablations.md) tests the direction alone. BERT-large then asks a second question: what happens when the same design gets bigger? [Does size help?](bert-does-size-help.md) gives the answer.

| | Layers L | Hidden size H | Heads A | Numbers per head H/A | Feed-forward size 4H | Parameters (paper) |
|---|---|---|---|---|---|---|
| BERT-base | 12 | 768 | 12 | 64 | 3,072 | 110M |
| BERT-large | 24 | 1,024 | 16 | 64 | 4,096 | 340M |

> [!DEFINITION] Parameter
> One learned number inside the model (a weight or a bias). "110M parameters" means about 110 million such numbers, all set by training.

The feed-forward size comes from a footnote:

> [!PAPER] · §3, footnote 3
> [![Footnote 3: In all cases we set the feed-forward/filter size to be 4H, i.e., 3072 for the H = 768 and 4096 for the H = 1024](/img/papers/bert/p2-footnote3.png)](/img/papers/bert/p2-footnote3.png)
>
> **What it says:** the feed-forward ("filter") size is always 4H: 3,072 for BERT-base and 4,096 for BERT-large.
>
> **What it means:**
>
> One rule, "always 4H", fixes a whole part of the model. Once you know H, you know the size of the feed-forward network, so the paper needs no extra table for it.
>
> With this number we can [compute the exact parameter count](bert-inside-one-layer.md#where-110-million-comes-from) ourselves.

And footnote 4 explains two names you will see everywhere:

> [!PAPER] · §3, footnote 4
> [![Footnote 4, first line: We note that in the literature the bidirectional Trans-](/img/papers/bert/p2-footnote4a.png)](/img/papers/bert/p2-footnote4a.png)
> [![Footnote 4, continued on page 4: former is often referred to as a Transformer encoder while the left-context-only version is referred to as a Transformer decoder since it can be used for text generation](/img/papers/bert/p2-footnote4.png)](/img/papers/bert/p2-footnote4.png)
>
> **What it says:** the bidirectional Transformer "is often referred to as a **Transformer encoder**", and the left-context-only version "as a **Transformer decoder** since it can be used for text generation".
>
> **What it means:**
>
> The names come from what each version can do. A model that can only look left can **write** text one token at a time, because it never needs the future. People call it a decoder. A model that looks both ways has more to go on when it **reads**, but it cannot simply write the next word. People call it an encoder.
>
> This is why BERT is called an *encoder* model and GPT a *decoder* model. The layers are almost the same; the difference is the attention mask. The trade-off between writing and understanding is why BERT is used for understanding tasks and GPT-style models for generation.

The mask is easiest to see as a grid. Each row is a token doing the looking; each column a token being looked at.

<figure class="fig"><svg viewBox="0 0 760 362" role="img" aria-label="Attention masks. In BERT every row is full: each token may attend to all tokens. In GPT the upper triangle is blocked, so each token attends only to itself and tokens on its left."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="245.0" y="26.0" text-anchor="middle">BERT: every token sees every token</text><text class="t-tick" x="120.0" y="84.0" text-anchor="end">[CLS]</text><rect class="box-1" x="126.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="166.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="206.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="246.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="286.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="326.0" y="60.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="120.0" y="124.0" text-anchor="end">my</text><rect class="box-1" x="126.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="166.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="206.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="246.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="286.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="326.0" y="100.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="120.0" y="164.0" text-anchor="end">dog</text><rect class="box-1" x="126.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="166.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="206.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="246.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="286.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="326.0" y="140.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="120.0" y="204.0" text-anchor="end">is</text><rect class="box-1" x="126.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="166.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="206.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="246.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="286.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="326.0" y="180.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="120.0" y="244.0" text-anchor="end">cute</text><rect class="box-1" x="126.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="166.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="206.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="246.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="286.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="326.0" y="220.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="120.0" y="284.0" text-anchor="end">[SEP]</text><rect class="box-1" x="126.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="166.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="206.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="246.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="286.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="326.0" y="260.0" width="36.0" height="36.0" rx="4"/><text class="t-muted" x="246.0" y="322.0" text-anchor="middle">columns: the token being looked at</text><text class="t-title" x="615.0" y="26.0" text-anchor="middle">GPT: each token sees only its left</text><text class="t-tick" x="490.0" y="84.0" text-anchor="end">[CLS]</text><rect class="box-1" x="496.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="536.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="576.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="616.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="656.0" y="60.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="696.0" y="60.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="490.0" y="124.0" text-anchor="end">my</text><rect class="box-1" x="496.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="536.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="576.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="616.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="656.0" y="100.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="696.0" y="100.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="490.0" y="164.0" text-anchor="end">dog</text><rect class="box-1" x="496.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="536.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="576.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="616.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="656.0" y="140.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="696.0" y="140.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="490.0" y="204.0" text-anchor="end">is</text><rect class="box-1" x="496.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="536.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="576.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="616.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="656.0" y="180.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="696.0" y="180.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="490.0" y="244.0" text-anchor="end">cute</text><rect class="box-1" x="496.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="536.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="576.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="616.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="656.0" y="220.0" width="36.0" height="36.0" rx="4"/><rect class="box-ghost" x="696.0" y="220.0" width="36.0" height="36.0" rx="4"/><text class="t-tick" x="490.0" y="284.0" text-anchor="end">[SEP]</text><rect class="box-1" x="496.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="536.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="576.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="616.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="656.0" y="260.0" width="36.0" height="36.0" rx="4"/><rect class="box-1" x="696.0" y="260.0" width="36.0" height="36.0" rx="4"/><text class="t-muted" x="616.0" y="322.0" text-anchor="middle">columns: the token being looked at</text><text class="t-tick" x="20.0" y="348.0" text-anchor="start">Rows: the token doing the looking. Filled square: allowed. Dashed square: blocked by the mask.</text></svg><figcaption>Attention masks. In BERT (left) every square is allowed: every token can attend to every token. In GPT (right) the upper triangle is blocked, so each token attends only to itself and to the tokens on its left. That one triangle is the difference between an encoder and a decoder.</figcaption></figure>

> [!TIP] Try it yourself
> You design a smaller BERT with 6 layers, a hidden size of 512 and 8 heads, and you follow the rules of the paper. How many numbers does each head get? How wide is the feed-forward network inside?

<details><summary>The answer</summary>

Each head gets $$H / A = 512 / 8 = 64$$ numbers, as in both BERTs. The feed-forward size is $$4H = 2{,}048$$. A hidden size of 500 would not work with 8 heads, because $$500 / 8$$ is not a whole number.

</details>

> [!TAKEAWAYS] Key takeaways
> - BERT has **two steps** and **one body**. Pre-training and fine-tuning use the same stack of layers. Only the output layer changes.
> - The body is the **standard Transformer encoder**: self-attention, then a feed-forward network, each followed by add and LayerNorm.
> - **BERT-base**: $$L = 12$$, $$H = 768$$, $$A = 12$$. **BERT-large**: $$L = 24$$, $$H = 1{,}024$$, $$A = 16$$. The feed-forward size is always $$4H$$.
> - BERT-base has the size of OpenAI GPT on purpose. The mask separates them: an **encoder** sees both sides, a **decoder** only the left.

## Check yourself

<details><summary>Which vectors feed which output in Figure 1?</summary>

$$C$$, the output for `[CLS]`, feeds next sentence prediction. The vectors $$T_i$$ at the hidden places feed the masked language model. In SQuAD, the $$T_i$$ of the paragraph predict where the answer starts and ends.

</details>

<details><summary>Why does each layer add its input to its output?</summary>

The layer then only has to learn a correction. This keeps deep stacks trainable.

</details>

<details><summary>What is new in the architecture of BERT?</summary>

Nearly nothing, and the paper says so: "almost identical to the original". What is new is the training.

</details>

Next we open one layer and compute it by hand: [attention, the feed-forward network, and where 110 million comes from](bert-inside-one-layer.md).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [The Annotated Transformer](http://nlp.seas.harvard.edu/2018/04/03/attention.html) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)


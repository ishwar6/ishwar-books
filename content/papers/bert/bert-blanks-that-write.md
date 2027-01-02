---
title: "Blanks That Write: Masked Diffusion"
label: "Background 5"
order: 5
description: "A model that fills blanks can write a text if it starts with blanks only. The loss of LLaDA by hand and on BERT, eight blanks filled by plain BERT, and how much each model hides."
covers: "From LLaDA to UltraBERT"
date: 2026-10-21
tags: [bert, nlp, history, word2vec, transformers, pre-training]
---

Write a sentence, but not from left to right. Start with the word you are surest about, wherever it is. Then take the next one. Perhaps you begin with the full stop.

It sounds strange, but it is how a model like BERT can write. **Masked diffusion** is the name of this method. This page shows the one change to BERT's loss that it needs. Then we let plain BERT write a sentence, with no extra training.

## BERT learns to write

BERT can fill blanks, but it cannot write a paragraph. Or can it? Start with a row of blanks, fill the one you are surest about, and repeat. Image models such as Stable Diffusion work in a similar way: they start from noise and remove a little of it at each step. For text, the "noise" is the [MASK] token.

> [!PAPER] Nie et al. (2025), Large Language Diffusion Models · Abstract · page 1
> [![The LLaDA abstract, with forward data masking process and a reverse generation process, predict masked tokens and LLaDA 8B is competitive with strong LLMs like LLaMA3 8B highlighted](/img/papers/bert/pb-llada.png)](/img/papers/bert/pb-llada.png)
>
> **What it says:** LLaDA uses "a forward data masking process and a reverse generation process", with a Transformer trained to "predict masked tokens". The authors report that "LLaDA 8B is competitive with strong LLMs like LLaMA3 8B" in in-context learning.
>
> **What it means:**
>
> The forward process is how training data is made: take a sentence and hide a random share of it. The reverse process is how text is written: start with everything hidden and uncover it step by step. The model in the middle is a mask predictor, which is the job BERT was trained for in 2018. LLaDA trains this predictor at the scale of a modern chat model, 8 billion parameters, and it can follow instructions after fine-tuning.

> [!DEFINITION] Diffusion model
> A model that learns to undo damage. In training, data is damaged a little or a lot (noise for images, masks for text) and the model learns to repair it. To make something new, it starts from total damage and repairs it in many small steps.

> [!PAPER] Nie et al. (2025), LLaDA · §2.1 · page 3
> [![The LLaDA training loss, Equation 3, with cross-entropy loss computed only on the masked tokens highlighted](/img/papers/bert/pb-llada-eq.png)](/img/papers/bert/pb-llada-eq.png)
>
> **What it says:** The mask predictor is trained "using a cross-entropy loss computed only on the masked tokens", Equation 3.
>
> **What it means:**
>
> Here is the equation:
>
> $$\mathcal{L}(\theta) = -\,\mathbb{E}_{t,\,x_0,\,x_t}\left[\frac{1}{t}\sum_{i=1}^{L} \mathbf{1}[x_t^i = \text{M}]\,\log p_\theta(x_0^i \mid x_t)\right]$$
>
> Read it from the inside out. $$x_0$$ is a real sentence of $$L$$ tokens. A number $$t$$ is drawn at random between 0 and 1, and each token is hidden with probability $$t$$, which gives the damaged sentence $$x_t$$. The indicator $$\mathbf{1}[x_t^i = \text{M}]$$ is 1 when place $$i$$ is hidden and 0 otherwise, so only hidden places count. At each one, $$\log p_\theta(x_0^i \mid x_t)$$ is the log-probability the model gives to the true token. The sum is multiplied by $$1/t$$, and $$\mathbb{E}$$ means the average over many sentences and many values of $$t$$.
>
> A tiny example. Take a sentence of 10 tokens and $$t = 0.5$$, so about 5 are hidden. If the model gives each true token a probability of 0.5, each term is $$-\log 0.5 = 0.693$$. The sum is $$5 \times 0.693 = 3.47$$, and the $$1/t$$ weight doubles it to 6.93.
>
> With $$t = 0.1$$, about one token is hidden and the weight is 10. The weight keeps light and heavy masking on the same scale. The paper shows that with it, the loss is an upper bound on the negative log-likelihood, the quantity a language model wants to make small.
>
> Compare it with BERT's loss. It is the same sum of log-probabilities over the hidden tokens. Two things are new: $$t$$ changes for every sentence, and the $$1/t$$ weight.

We computed the loss two ways on BERT's own predictions, once by hand and once with PyTorch's cross-entropy, at three masking levels:

```python
    m = inner[torch.rand(len(inner), generator=g) < t]     # forward process: each token masked with probability t
    xt = x0.clone()
    xt[m] = tok[k].mask_token_id
    with torch.no_grad():
        logits = mlm[k](input_ids=xt[None]).logits[0].double()   # float64, so the two methods can agree closely
    # Method 1: by hand. log-softmax of the true token at every masked place, summed, times 1/t
    logp = logits[m] - logits[m].logsumexp(-1, keepdim=True)
    hand = -(1 / t) * logp.gather(1, x0[m][:, None]).sum()
    # Method 2: the library. cross-entropy summed over masked places, then the same 1/t weight
    lib = (1 / t) * F.cross_entropy(logits[m], x0[m], reduction='sum')
```

```text
== 9. LLaDA (2025): L = -E_t [ (1/t) * sum over masked tokens of log p(x_i | x_t) ], t ~ U(0, 1)
t = 0.15:  1 of 16 tokens masked; loss by hand 1.3920, library 1.3920; per masked token 0.209 nats
t = 0.50:  7 of 16 tokens masked; loss by hand 38.7060, library 38.7060; per masked token 2.765 nats
t = 0.90: 14 of 16 tokens masked; loss by hand 94.4002, library 94.4002; per masked token 6.069 nats
BERT itself is the t = 0.15 case without the 1/t weight: one fixed masking ratio
```

The two methods agree. (A **nat** is the unit of a loss made with the natural logarithm. A loss of 0.209 means a chance of about $$e^{-0.209} = 0.81$$ for the true token, and 6.069 means about 0.002.)

Look at the loss per hidden token: 0.209 when BERT sees most of the sentence, 6.069 when almost all of it is hidden. BERT was trained only at 15%, so it never practised with a nearly empty sentence. A writing model must start from an empty one, and that is why LLaDA trains at every masking level.

> [!PAPER] Nie et al. (2025), LLaDA · §2.1 · page 3
> [![A line of the LLaDA paper, with masking ratio that varies randomly between 0 and 1 while BERT uses a fixed ratio highlighted](/img/papers/bert/pb-llada-bert.png)](/img/papers/bert/pb-llada-bert.png)
>
> **What it says:** "LLaDA employs a masking ratio that varies randomly between 0 and 1 while BERT [22] uses a fixed ratio."
>
> **What it means:**
>
> This one line connects the two models. BERT is the special case with one fixed ratio and no $$1/t$$ weight. LLaDA is the general case. The authors write that this "subtle" difference matters at scale: it turns a model that only repairs text into a proper generative model.

So can plain BERT write, with no extra training? We gave bert-base-uncased a prompt and eight blanks. At each step, it fills the one blank it is surest about:

<figure class="fig"><svg viewBox="0 0 720 310" role="img" aria-label="Eight rows. Each row fills one more blank: first the full stop, then not, to, a, for, while, be and alone, ending with: not to be alone for a while."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">BERT fills 8 blanks after "the best thing about a quiet morning is" (our run)</text><text class="t-muted" x="20.0" y="67.0" text-anchor="start">step 1</text><rect class="box-2" x="90.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="65.5" text-anchor="middle"></text><rect class="box-2" x="160.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="65.5" text-anchor="middle"></text><rect class="box-2" x="230.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="65.5" text-anchor="middle"></text><rect class="box-2" x="300.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="65.5" text-anchor="middle"></text><rect class="box-2" x="370.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="65.5" text-anchor="middle"></text><rect class="box-2" x="440.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="65.5" text-anchor="middle"></text><rect class="box-2" x="510.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="65.5" text-anchor="middle"></text><rect class="box-on" x="580.0" y="50.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="65.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="67.0" text-anchor="start">p = 0.98</text><text class="t-muted" x="20.0" y="97.0" text-anchor="start">step 2</text><rect class="box-on" x="90.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="95.5" text-anchor="middle">not</text><rect class="box-2" x="160.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="95.5" text-anchor="middle"></text><rect class="box-2" x="230.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="95.5" text-anchor="middle"></text><rect class="box-2" x="300.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="95.5" text-anchor="middle"></text><rect class="box-2" x="370.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="95.5" text-anchor="middle"></text><rect class="box-2" x="440.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="95.5" text-anchor="middle"></text><rect class="box-2" x="510.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="95.5" text-anchor="middle"></text><rect class="box-1" x="580.0" y="80.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="95.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="97.0" text-anchor="start">p = 0.54</text><text class="t-muted" x="20.0" y="127.0" text-anchor="start">step 3</text><rect class="box-1" x="90.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="125.5" text-anchor="middle">not</text><rect class="box-on" x="160.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="125.5" text-anchor="middle">to</text><rect class="box-2" x="230.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="125.5" text-anchor="middle"></text><rect class="box-2" x="300.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="125.5" text-anchor="middle"></text><rect class="box-2" x="370.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="125.5" text-anchor="middle"></text><rect class="box-2" x="440.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="125.5" text-anchor="middle"></text><rect class="box-2" x="510.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="125.5" text-anchor="middle"></text><rect class="box-1" x="580.0" y="110.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="125.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="127.0" text-anchor="start">p = 0.41</text><text class="t-muted" x="20.0" y="157.0" text-anchor="start">step 4</text><rect class="box-1" x="90.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="155.5" text-anchor="middle">not</text><rect class="box-1" x="160.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="155.5" text-anchor="middle">to</text><rect class="box-2" x="230.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="155.5" text-anchor="middle"></text><rect class="box-2" x="300.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="155.5" text-anchor="middle"></text><rect class="box-2" x="370.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="155.5" text-anchor="middle"></text><rect class="box-on" x="440.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="155.5" text-anchor="middle">a</text><rect class="box-2" x="510.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="155.5" text-anchor="middle"></text><rect class="box-1" x="580.0" y="140.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="155.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="157.0" text-anchor="start">p = 0.15</text><text class="t-muted" x="20.0" y="187.0" text-anchor="start">step 5</text><rect class="box-1" x="90.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="185.5" text-anchor="middle">not</text><rect class="box-1" x="160.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="185.5" text-anchor="middle">to</text><rect class="box-2" x="230.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="185.5" text-anchor="middle"></text><rect class="box-2" x="300.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="185.5" text-anchor="middle"></text><rect class="box-on" x="370.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="185.5" text-anchor="middle">for</text><rect class="box-1" x="440.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="185.5" text-anchor="middle">a</text><rect class="box-2" x="510.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="185.5" text-anchor="middle"></text><rect class="box-1" x="580.0" y="170.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="185.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="187.0" text-anchor="start">p = 0.30</text><text class="t-muted" x="20.0" y="217.0" text-anchor="start">step 6</text><rect class="box-1" x="90.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="215.5" text-anchor="middle">not</text><rect class="box-1" x="160.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="215.5" text-anchor="middle">to</text><rect class="box-2" x="230.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="215.5" text-anchor="middle"></text><rect class="box-2" x="300.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="215.5" text-anchor="middle"></text><rect class="box-1" x="370.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="215.5" text-anchor="middle">for</text><rect class="box-1" x="440.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="215.5" text-anchor="middle">a</text><rect class="box-on" x="510.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="215.5" text-anchor="middle">while</text><rect class="box-1" x="580.0" y="200.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="215.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="217.0" text-anchor="start">p = 0.50</text><text class="t-muted" x="20.0" y="247.0" text-anchor="start">step 7</text><rect class="box-1" x="90.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="245.5" text-anchor="middle">not</text><rect class="box-1" x="160.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="245.5" text-anchor="middle">to</text><rect class="box-on" x="230.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="245.5" text-anchor="middle">be</text><rect class="box-2" x="300.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="245.5" text-anchor="middle"></text><rect class="box-1" x="370.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="245.5" text-anchor="middle">for</text><rect class="box-1" x="440.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="245.5" text-anchor="middle">a</text><rect class="box-1" x="510.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="245.5" text-anchor="middle">while</text><rect class="box-1" x="580.0" y="230.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="245.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="247.0" text-anchor="start">p = 0.53</text><text class="t-muted" x="20.0" y="277.0" text-anchor="start">step 8</text><rect class="box-1" x="90.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="122.0" y="275.5" text-anchor="middle">not</text><rect class="box-1" x="160.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="192.0" y="275.5" text-anchor="middle">to</text><rect class="box-1" x="230.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="262.0" y="275.5" text-anchor="middle">be</text><rect class="box-on" x="300.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="332.0" y="275.5" text-anchor="middle">alone</text><rect class="box-1" x="370.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="402.0" y="275.5" text-anchor="middle">for</text><rect class="box-1" x="440.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="472.0" y="275.5" text-anchor="middle">a</text><rect class="box-1" x="510.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="542.0" y="275.5" text-anchor="middle">while</text><rect class="box-1" x="580.0" y="260.0" width="64.0" height="22.0" rx="6"/><text class="t-tick t-strong" x="612.0" y="275.5" text-anchor="middle">.</text><text class="t-tick" x="656.0" y="277.0" text-anchor="start">p = 0.49</text></svg><figcaption>Writing with BERT, one blank per step (our run, bert-base-uncased, no extra training). The teal token is the one filled at that step, orange boxes are still blank, and p is BERT's probability for the new token.</figcaption></figure>

```text
== 10. Writing with BERT: start from [MASK] x 8, unmask the most confident blank each step
step 1: fills "." (p = 0.98)   the best thing about a quiet morning is _ _ _ _ _ _ _ .
step 2: fills "not" (p = 0.54)   the best thing about a quiet morning is not _ _ _ _ _ _ .
step 3: fills "to" (p = 0.41)   the best thing about a quiet morning is not to _ _ _ _ _ .
step 4: fills "a" (p = 0.15)   the best thing about a quiet morning is not to _ _ _ a _ .
step 5: fills "for" (p = 0.30)   the best thing about a quiet morning is not to _ _ for a _ .
step 6: fills "while" (p = 0.50)   the best thing about a quiet morning is not to _ _ for a while .
step 7: fills "be" (p = 0.53)   the best thing about a quiet morning is not to be _ for a while .
step 8: fills "alone" (p = 0.49)   the best thing about a quiet morning is not to be alone for a while .
```

BERT writes a correct sentence: "the best thing about a quiet morning is not to be alone for a while".

Look at the order. It fills the full stop first, at 0.98, because it is sure the sentence ends there. Then it writes from both ends: "a" near the end comes before "be" in the middle. A left-to-right model cannot do this. The weak point is also visible: "a" got only 0.15, a guess made with almost nothing around it. Training at every masking level, as LLaDA does, is what makes those early steps reliable.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_bt_fill"></div><figcaption>BERT fills eight blanks, one at a time, and the height of a tower is how sure it was. Watch the order: the end, then the start, then the middle. Then compare it with the only order that a left-to-right model has.</figcaption></figure>

## How much to hide?

> [!PAPER] Park et al. (2026), UltraBERT: Beyond the Limit of BERT Pre-training · Abstract · page 1
> [![The UltraBERT abstract, with Encoders saturate on downstream tasks beyond a few trillion tokens, lower masking ratios benefit classification while higher ones benefit retrieval, separate LM heads to low and high masking ratios and 91.0 on GLUE and 47.7 on BEIR highlighted](/img/papers/bert/pb-ultrabert.png)](/img/papers/bert/pb-ultrabert.png)
>
> **What it says:** Three findings. "Encoders saturate on downstream tasks beyond a few trillion tokens". "lower masking ratios benefit classification while higher ones benefit retrieval". And distillation helps only at the low ratio. UltraBERT gives "separate LM heads to low and high masking ratios" and reports "91.0 on GLUE and 47.7 on BEIR". GLUE tests classification and BEIR tests search. An LM head is the output layer that turns a vector into word probabilities.
>
> **What it means:**
>
> The first finding is a surprise after the [scaling curve](bert-the-curve-since-2018.md#bigger-and-bigger-the-scaling-curve). The authors trained encoders on up to 8.8 trillion tokens. Task scores stopped rising at about 1 to 2 trillion tokens, even though the training loss kept falling. The paper contrasts this with decoders, which keep improving. So more data stops to help an encoder at some point.
>
> The second finding says that no single ratio is best for both jobs. Few blanks (5%) helped classification, and many blanks (50%) helped search. The paper does not settle why. UltraBERT does both: every batch mixes 5% and 50% masking at a ratio of 4 to 1, and each ratio gets its own output layer. The models have 150 million and 380 million parameters and read up to 32K tokens. They are pruned and distilled from a 1.3-billion-parameter teacher.
>
> This paper is a preprint of October 2026, under review. Its results are the authors' own and are not yet checked by peer review or by other groups.

> [!DEFINITION] Distillation
> Training a small "student" model to copy the outputs of a large "teacher" model, not only the correct answers. The student learns which wrong answers the teacher found nearly right, and that carries extra information.

The masking ratio started as one number in the BERT paper. Eight years later, it is one of the main design choices of the encoder branch:

<figure class="fig"><svg viewBox="0 0 720 338" role="img" aria-label="Masking ratio by model: BERT 15%, RoBERTa 15%, ModernBERT 30%, NeoBERT 20%, mmBERT 30% then 15% then 5%, LLaDA any share from 0 to 100%, UltraBERT both 5% and 50%."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">How much of the text is hidden during training</text><line class="grid" x1="150.0" y1="44" x2="150.0" y2="288"/><text class="t-tick" x="150.0" y="306.0" text-anchor="middle">0%</text><line class="grid" x1="229.5" y1="44" x2="229.5" y2="288"/><text class="t-tick" x="229.5" y="306.0" text-anchor="middle">15%</text><line class="grid" x1="309.0" y1="44" x2="309.0" y2="288"/><text class="t-tick" x="309.0" y="306.0" text-anchor="middle">30%</text><line class="grid" x1="415.0" y1="44" x2="415.0" y2="288"/><text class="t-tick" x="415.0" y="306.0" text-anchor="middle">50%</text><line class="grid" x1="680.0" y1="44" x2="680.0" y2="288"/><text class="t-tick" x="680.0" y="306.0" text-anchor="middle">100%</text><text class="t-tick t-strong" x="90.0" y="68.0" text-anchor="end">BERT</text><text class="t-muted" x="138.0" y="68.0" text-anchor="end">2018</text><circle class="box-on" cx="229.5" cy="64" r="6"/><text class="t-tick" x="241.5" y="68.0" text-anchor="start">15%</text><text class="t-tick t-strong" x="90.0" y="102.0" text-anchor="end">RoBERTa</text><text class="t-muted" x="138.0" y="102.0" text-anchor="end">2019</text><circle class="s1" cx="229.5" cy="98" r="6"/><text class="t-tick" x="241.5" y="102.0" text-anchor="start">15%</text><text class="t-tick t-strong" x="90.0" y="136.0" text-anchor="end">ModernBERT</text><text class="t-muted" x="138.0" y="136.0" text-anchor="end">2024</text><circle class="s1" cx="309.0" cy="132" r="6"/><text class="t-tick" x="321.0" y="136.0" text-anchor="start">30%</text><text class="t-tick t-strong" x="90.0" y="170.0" text-anchor="end">NeoBERT</text><text class="t-muted" x="138.0" y="170.0" text-anchor="end">2025</text><circle class="s1" cx="256.0" cy="166" r="6"/><text class="t-tick" x="268.0" y="170.0" text-anchor="start">20%</text><text class="t-tick t-strong" x="90.0" y="204.0" text-anchor="end">mmBERT</text><text class="t-muted" x="138.0" y="204.0" text-anchor="end">2025</text><line class="l1" x1="309.0" y1="200" x2="176.5" y2="200"/><circle class="s1" cx="309.0" cy="200" r="6"/><circle class="s1" cx="229.5" cy="200" r="6"/><circle class="s1" cx="176.5" cy="200" r="6"/><text class="t-tick" x="321.0" y="204.0" text-anchor="start">30%, then 15%, then 5% (one stage each)</text><text class="t-tick t-strong" x="90.0" y="238.0" text-anchor="end">LLaDA</text><text class="t-muted" x="138.0" y="238.0" text-anchor="end">2025</text><line class="l2" x1="150.0" y1="234" x2="680.0" y2="234" stroke-width="6"/><text class="t-tick" x="415.0" y="226.0" text-anchor="middle">a new random share for every sequence</text><text class="t-tick t-strong" x="90.0" y="272.0" text-anchor="end">UltraBERT</text><text class="t-muted" x="138.0" y="272.0" text-anchor="end">2026</text><circle class="s2" cx="176.5" cy="268" r="6"/><text class="t-tick" x="188.5" y="272.0" text-anchor="start">5%</text><circle class="s2" cx="415.0" cy="268" r="6"/><text class="t-tick" x="427.0" y="272.0" text-anchor="start">50%</text><text class="t-tick" x="465.0" y="272.0" text-anchor="start">both in every batch, one output layer each</text></svg><figcaption>How much of the text each model hides during training, from the papers named. BERT and RoBERTa used 15%; ModernBERT doubled it; mmBERT lowers it stage by stage; LLaDA draws a new share for every sequence; UltraBERT uses 5% and 50% together.</figcaption></figure>

## The story in one table

| Step | Year | Main idea | Key equation | What it could not do |
|---|---|---|---|---|
| n-grams | 1948 on | count what follows | $$\frac{\text{count}(w_{t-1}, w_t)}{\text{count}(w_{t-1})}$$ | share knowledge between similar words |
| word2vec | 2013 | one vector per word | $$-\log\sigma(u_o^\top v_c) - \sum \log\sigma(-u_k^\top v_c)$$ | tell two meanings of a word apart |
| RNN, LSTM | 1997 to 2014 | read in order, keep a state | $$h_t = \tanh(W h_{t-1} + U x_t)$$ | remember far back (RNN); run in parallel |
| seq2seq + attention | 2014 | look back at every input word | $$c_i = \sum_j \alpha_{ij} h_j$$ | drop the slow RNN |
| Transformer | 2017 | attention only | $$\text{softmax}(QK^\top / \sqrt{d_k}) V$$ | learn from plain text alone (needs labels) |
| ELMo, ULMFiT, GPT | 2018 | pre-train, then reuse | $$\sum_i \log P(u_i \mid u_{<i})$$ | see both sides of a word in every layer |
| **BERT** | **2018** | **fill in the blanks, both sides** | $$-\sum_{i \in M} \log P(x_i \mid x_{\setminus M})$$ | write text; read more than 512 tokens |
| RoBERTa to DeBERTa | 2019 to 2021 | train BERT better | same as BERT, refined | write text |
| T5 | 2019 | every task as text to text | span corruption | stay small |
| GPT-3 | 2020 | scale, then prompt | $$L(N) = (N_c / N)^{\alpha_N}$$ | stay cheap |
| ModernBERT, NeoBERT, mmBERT | 2024 to 2025 | BERT with decoder-era parts | BERT's loss, 20 to 30% masked | write text |
| LLaDA | 2025 | fill the blanks to write | $$-\mathbb{E}\big[\tfrac{1}{t}\sum_{i \in M} \log p(x_i \mid x_t)\big]$$ | write as fast as it reads |
| UltraBERT | 2026 | two masking ratios at once | BERT's loss at 5% and 50% | (a preprint; too early to say) |

Many rows answer a weakness from an earlier row, but not always from the row just above. The field did not move in one leap. It moved in many repairs, and some ran side by side.

## What our small runs cannot show

The runs in this background used small data and small models on a laptop. The bigram model and our word2vec saw 1.7 million words of Wikipedia; the real systems saw billions, and our analogy test failed for that reason. Our RNN had random weights and was never trained; it shows how the signal fades, not how a trained LSTM behaves. The scaling numbers are the law's predictions, not measured losses. The benchmark scores are copied from the papers, with their tables named above, and we did not rerun any of those systems.

Our writing test used plain BERT, which was never trained to start from an empty sentence; it shows the idea of LLaDA, not its quality. The results of UltraBERT come from a preprint that is still under review.

> [!TIP] Try it yourself
> A sentence has 20 tokens, and $$t = 0.25$$. Exactly 5 tokens are hidden, and the model gives each true token the probability 0.8. What is the loss?

<details><summary>The answer</summary>

Each term is $$-\ln 0.8 = 0.223$$. Five of them are $$1.116$$. The weight is $$1/0.25 = 4$$, so the loss is $$4.46$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - To write, a model starts with blanks only and fills the one it is surest about, step by step.
> - **LLaDA** draws a new share $$t$$ for each text, from 0 to 1, and weights the loss with $$1/t$$. BERT has one fixed share.
> - BERT's loss for each hidden token rises from 0.209 to 6.069 in our run as more of the text is hidden. It never practised that.
> - Plain BERT still completed a correct sentence. It filled eight blanks: seven words, and the full stop, which came first.
> - **UltraBERT** reports that 5% hidden tokens help classification and 50% help search. It is a preprint.

## Check yourself

<details><summary>Why must LLaDA train with nearly empty sentences?</summary>

Writing starts with an empty sentence. A model that never saw one guesses badly in the first steps.

</details>

<details><summary>What does the weight 1/<em>t</em> do?</summary>

It keeps light and heavy masking on the same scale. With few hidden tokens, each counts more.

</details>

<details><summary>In which order did BERT write?</summary>

From both ends: first the full stop, then the start, then the words in between.

</details>

That is the whole background. The paper itself begins with [the big idea](part-1-the-big-idea.md).

The loss, the sentence and the table of shares come from [`bert_partb_after.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_partb_after.py).

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [LLaDA](https://arxiv.org/abs/2502.09992) · [UltraBERT](https://arxiv.org/abs/2610.15028) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

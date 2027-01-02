---
title: "Hide the Words You Predict"
description: "Section 3.1 of the BERT paper: why a deep model that looks both ways can cheat, shown with three small models that we trained, and how the masked language model takes the answer out of the input. With the loss computed by hand."
part: 3
covers: "§3.1, Task 1"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

Here is an exam with one question: write down the hidden word. The word is printed on your neighbour's sheet, and you may look at it. How much will you learn?

A model that reads from both sides is in this exam. A new BERT has millions of random weights, and it must learn language from plain text. The old training game, "guess the next word", stops working when the next word is in view. This page shows the leak in a real experiment, and then the fix: take the word out of the input.

## Not a normal language model {§3.1}

> [!PAPER] · §3.1
> [![The opening of Section 3.1, Pre-training BERT: unlike Peters et al. and Radford et al., we do not use traditional left-to-right or right-to-left language models to pre-train BERT. Instead, we pre-train BERT using two unsupervised tasks, presented in the left part of Figure 1](/img/papers/bert/p3-intro.png)](/img/papers/bert/p3-intro.png)
>
> **What it says:** ELMo (Peters et al.) and OpenAI GPT (Radford et al.) were pre-trained as normal language models, reading left to right or right to left. BERT is not. It uses "two unsupervised tasks" instead.
>
> **What it means:**
>
> Until BERT, pre-training a language model meant one game: predict the next word. ELMo and GPT both played it, in one direction or the other. BERT steps out of that game and plays two others. Both have older roots, but BERT uses them to train a deep model that looks both ways.
>
> This is where BERT breaks from the usual recipe. The model and its input follow known designs. So nearly everything new in BERT is in these two tasks.

> [!DEFINITION] Unsupervised task
> A training task whose answers come from the text itself, so no person has to label anything. "Predict the hidden word" is unsupervised: the hidden word is the answer. (Some people call this **self-supervised**.)

## Why not just look both ways? {§3.1}

> [!PAPER] · §3.1, Task #1
> [![Task 1, Masked LM: a deep bidirectional model is strictly more powerful than a left-to-right model or a shallow concatenation. Unfortunately, standard conditional language models can only be trained left-to-right or right-to-left, since bidirectional conditioning would allow each word to indirectly see itself, and the model could trivially predict the target word in a multi-layered context](/img/papers/bert/p3-mlm-why.png)](/img/papers/bert/p3-mlm-why.png)
>
> **What it says:** a deep bidirectional model is "strictly more powerful". But a standard language model cannot be trained that way, because "bidirectional conditioning would allow each word to indirectly 'see itself'", and then the model "could trivially predict the target word in a multi-layered context".
>
> **What it means:**
>
> [Both directions help](bert-why-one-direction-is-not-enough.md). So why not simply switch both on? Think of a game in which each player must guess their own secret word, but may ask the neighbours. If a neighbour already saw the word, the player only has to ask.
>
> That is what "indirectly see itself" means: the answer leaks back through a neighbour. A model that can read its own answer learns to copy, not to understand.
>
> This one sentence is the reason the masked language model exists. So we show the leak in a drawing and in a real experiment.

> [!DEFINITION] Conditional language model
> A model that predicts a word **given** (conditioned on) some other words. A left-to-right model conditions on the words to the left. "Bidirectional conditioning" would mean predicting each word from the words on both sides.

Here is the problem. Say we want every position to predict its own word from all the *other* words. In one layer, that is fine: we can simply forbid each position from looking at itself. But BERT has 12 layers, and information moves sideways at every layer.

{{FIG:p3_see_itself|How a word sees itself through two layers. Position 2 must predict "cat" and never looks at "cat" directly. But in layer 1, the neighbour "sat" reads "cat". In layer 2, position 2 reads "sat", and the answer comes back in.}}

So with two or more layers, every word can find its own answer by going through a neighbour. Training would then learn to copy, not to understand. That is what "trivially predict the target word in a multi-layered context" means.

### A real experiment: watch a model cheat

We trained three tiny Transformers on the same real text, WikiText-2, a public set of Wikipedia articles. Then we measured how well each predicts words. Each has 128 numbers per token and 4 attention heads. It trains for 3,000 steps on the GPU of a laptop.

- **A. Left-to-right, 2 layers.** A normal language model: predict the next token from the tokens before it.
- **B. Both sides, 1 layer.** Predict each token from every **other** token. Position $$t$$ never sees token $$t$$.
- **C. Both sides, 2 layers.** Exactly like B, with one more layer.

> [!DEFINITION] Loss
> A number that measures how wrong the model's predictions are; training pushes it down. For word prediction, a loss of 0 means "always 100% sure of the right word". With 8,192 possible tokens, guessing evenly gives $$\ln 8192 = 9.01$$.

```python
# simplified from bert_part3_seeitself.py
# B and C: position t may look at every position except itself
not_self = torch.arange(T)[None, :] != torch.arange(T)[:, None]
# in layer 1, the query at position t is built from "position t" only, never from token t
x = blocks[0](x, not_self, query_from=position_embedding, residual=False)
for block in blocks[1:]:          # model C has one more layer here
    x = block(x, not_self)
```

The real output of [`bert_part3_seeitself.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part3_seeitself.py):

```text
A: left-to-right, 2 layers   training loss: step 1 9.30 -> step 3000 4.65   validation loss 5.05 (perplexity 156.1)
B: both sides, 1 layer       training loss: step 1 9.20 -> step 3000 3.95   validation loss 4.37 (perplexity 79.1)
C: both sides, 2 layers      training loss: step 1 9.17 -> step 3000 0.87   validation loss 0.90 (perplexity 2.5)
```

{{FIG:p3_see_chart|Training loss of the three tiny models. A and B learn slowly and honestly. C's loss drops far lower, and stays low on text it never trained on, because it reads its own answer back through a neighbour.}}

> [!DEFINITION] Validation loss and perplexity
> **Validation loss** is the loss on text the model never trained on. It shows whether a model really learned or only memorised. **Perplexity** is $$e^{\text{loss}}$$: roughly, "how many words the model is still choosing between". Lower is better.

Three things to notice:

- **C is cheating.** Its loss on unseen text is 0.90 (perplexity 2.5). No two-layer model with 128 numbers per token can predict real Wikipedia text that well. It is reading the answer.
- **B is honest, and it beats A** (4.37 against 5.05 on unseen text). With one layer there is no way back to the answer, so B really predicts from both sides. Seeing both sides genuinely helps, which is the paper's main point.
- **The problem appears exactly at the second layer.** That is the "multi-layered context" of the paper. BERT has 12 layers, so it needs another way.

{{SCENE:pp_bt_leak|The middle place must guess "cat" and may not read it. With one layer there is no way around this rule. With two, the answer comes back through "sat". The third button shows the way out: take the word out of the input.}}

## The fix: hide the words you predict {§3.1}

> [!PAPER] · §3.1, Task #1
> [![To train a deep bidirectional representation, we simply mask some percentage of the input tokens at random, and then predict those masked tokens: a masked LM, also called a Cloze task. The final hidden vectors of the mask tokens are fed into an output softmax over the vocabulary. We mask 15 percent of all WordPiece tokens in each sequence at random. Unlike denoising auto-encoders, we only predict the masked words rather than reconstructing the entire input](/img/papers/bert/p3-mlm-how.png)](/img/papers/bert/p3-mlm-how.png)
>
> **What it says:** "we simply mask some percentage of the input tokens at random, and then predict those masked tokens." The final vectors at the masked positions go into "an output softmax over the vocabulary". They mask "15% of all WordPiece tokens in each sequence at random", and "only predict the masked words rather than reconstructing the entire input".
>
> **What it means:**
>
> The fix is to take the answer out of the input. If a word is replaced by `[MASK]` in the input, it is not in the input at all. Then no path through any number of layers can bring it back. (This is the basic idea. In practice, BERT leaves a few chosen words visible on purpose: see [the 80/10/10 rule](bert-the-80-10-10-rule.md).)
>
> Now every layer can look both ways safely. The price is that only the hidden positions give a lesson. The other 85% of tokens are only context, and they add nothing to the loss.

> [!DEFINITION] Softmax over the vocabulary
> For a masked position, the model outputs one score for every token in its vocabulary (30,522 scores for `bert-base-uncased`). **Softmax** turns these scores into probabilities that add up to 1. The highest probability is the model's guess.

{{FIG:p3_mlm|The masked language model. The whole sentence goes in, with the chosen token hidden. Only the output vector of the hidden position (here T₄) goes through a softmax over the vocabulary and counts in the loss.}}

The model is trained with **cross-entropy loss** on the masked positions only:

$$
\mathcal{L}_{\text{MLM}} = -\frac{1}{|M|} \sum_{i \in M} \log P(x_i \mid \tilde{x})
$$

where:

- $$x$$ is the original sequence of tokens, and $$\tilde{x}$$ (read "x tilde") is the same sequence after masking;
- $$M$$ is the set of positions chosen for prediction, and $$|M|$$ is how many there are;
- $$x_i$$ is the original token at position $$i$$, the answer;
- $$P(x_i \mid \tilde{x})$$ is the probability the model gives to that answer, from the softmax at position $$i$$, having seen only $$\tilde{x}$$;
- $$\log$$ is the natural logarithm. If the model is sure and right, $$P = 1$$ and $$-\log P = 0$$. If it gives the answer a probability of 0.01, $$-\log P = 4.6$$.

> [!DEFINITION] Cross-entropy loss
> The standard loss for picking one answer out of many: minus the log of the probability given to the right answer, averaged over all predictions. It punishes confident wrong answers very hard.

How is $$P$$ computed from the final vector $$T_i$$? The paper only says "an output softmax over the vocabulary, as in a standard LM". In the released model it is a small head. First comes one more dense layer with GELU and LayerNorm. Then the result is multiplied by the token embedding matrix, the same one as at the input, and a bias is added. Softmax comes last.

Here is that head as equations, for one masked position $$i$$:

$$
h_i = \text{LayerNorm}\big(\text{GELU}(T_i W_t + b_t)\big), \qquad z = h_i\, E^\top + b_o, \qquad P(v \mid \tilde{x}) = \frac{e^{z_v}}{\sum_{u=1}^{V} e^{z_u}}
$$

where:

- $$T_i$$ is BERT's final 768-number vector at position $$i$$;
- $$W_t$$ ($$768 \times 768$$) and $$b_t$$ are the head's own small "transform" layer;
- $$E$$ is the **token embedding table** from the input, $$V \times 768$$ with $$V = 30{,}522$$, reused here; $$h_i E^\top$$ is the dot product of $$h_i$$ with every token's input vector;
- $$b_o$$ holds one extra learned number per vocabulary token;
- $$z$$ is the list of $$V$$ scores (often called **logits**), and $$P(v \mid \tilde{x})$$ is the softmax probability of token $$v$$.

> [!DEFINITION] Logits
> The raw scores a model outputs before softmax. They can be any number, positive or negative. Softmax turns them into probabilities; a logit 1 higher means $$e \approx 2.7$$ times more likely.

> [!DEFINITION] Tied (shared) weights
> Using the same matrix in two places. BERT's output layer reuses the input token table $$E$$, so a token's input vector also serves as its "answer detector" at the output. This saves 23 million parameters and is standard practice.

{{FIG:p3_mlm_head|From Tᵢ to a probability for every token of the vocabulary. Tᵢ (768 numbers) goes through a dense layer, GELU and LayerNorm to give h. h is multiplied by the transposed token table Eᵀ (768 × 30,522) and a bias is added, giving 30,522 scores z. Softmax turns them into probabilities; the loss is minus the log of the right token's probability.}}

**The whole computation on one real example** ([`bert_part3_math.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part3_math.py)). We take a sentence made from the example in Appendix A.1: "the man went to the store to buy a gallon of milk", with "store" masked:

```text
the masked-LM head of bert-base-uncased
  transform: dense (768, 768) + GELU + LayerNorm(768)
  decoder weight (30522, 768), bias (30522,)
  decoder weight is the input token-embedding matrix (same memory): True

sentence: [CLS] the man went to the [MASK] to buy a gallon of milk . [SEP]   (masked position i = 6, original word "store")
T_i: (768,), first 4 numbers: +0.388, +0.178, -0.210, +0.139
scores z = h E^T + b: (30522,); largest score 12.814; smallest -12.503
top 5 scores and their probabilities:
  store        z =  12.814   exp(z - max) = 1.0000   p = 0.4743
  refrigerator z =  10.991   exp(z - max) = 0.1615   p = 0.0766
  fridge       z =  10.915   exp(z - max) = 0.1496   p = 0.0710
  kitchen      z =  10.707   exp(z - max) = 0.1215   p = 0.0576
  counter      z =  10.278   exp(z - max) = 0.0792   p = 0.0375
log of the softmax denominator, log sum_v exp(z_v) = 13.5602
p("store") = exp(12.814 - 13.560) = 0.4743
cross-entropy = -log p("store") = 0.7459   (library: 0.7459)
for scale: a uniform guess over 30,522 tokens gives -log(1/30522) = 10.3262
```

Follow it by hand. The softmax needs $$\sum_v e^{z_v}$$ over all 30,522 scores, and its log is 13.5602. So

$$
P(\text{store}) = e^{12.814 - 13.560} = e^{-0.746} = 0.474, \qquad \mathcal{L} = -\log 0.474 = 0.746
$$

Two useful reference points: a model that guessed uniformly would get $$-\log(1/30{,}522) = 10.33$$, and a perfect model 0. Notice that refrigerator, fridge and kitchen also score high: places where milk lives. The model knows the scene, not just the word.

{{FIG:p3_ce_curve|Cross-entropy as a function of the probability the model gave the right word: loss = −log p. A uniform guess (p = 3.3 × 10⁻⁵) costs 10.33; real examples sit along the curve, from "##s" in "penguins" (p = 0.003, loss 5.76) to "of" (p = 0.9986, loss 0.0014).}}

The paper's contrast with denoising auto-encoders (Vincent et al., 2008) is about *where the loss is computed*:

{{FIG:p3_dae_vs_mlm|Where the loss is. A denoising auto-encoder (Vincent et al., 2008) rebuilds the whole input, so every position has a loss. BERT's masked LM puts a loss only on the hidden position; the other positions produce no loss.}}

> [!DEFINITION] Denoising auto-encoder
> A model that gets a damaged input and must rebuild the **whole** clean input. BERT differs: it only predicts the damaged positions. The other 85% of positions produce no loss at all.

**Use case.** The masked-LM head is still a quick way to probe what a model knows: give it "The capital of France is [MASK]." and read its guesses.

> [!TIP] Try it yourself
> A toy vocabulary has three words, and the model gives them the scores $$z = (2, 1, 0)$$ at a hidden place. The right word is the first one. What are its probability and the loss?

<details><summary>The answer</summary>

The exponentials are $$7.389$$, $$2.718$$ and $$1$$, with the sum $$11.107$$. So $$p = 7.389 / 11.107 = 0.665$$, and the loss is $$-\ln 0.665 = 0.408$$. An even guess over three words would cost $$\ln 3 = 1.099$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - With two or more layers that look both ways, a word can **see itself** through a neighbour. Our two-layer model cheated its way to a loss of 0.90 on new text. The honest one-layer model got 4.37.
> - **Masked LM**: replace some tokens with `[MASK]` and predict only those. A hidden answer is not in the input, so no path can leak it.
> - The loss is the average of $$-\ln P$$ over the hidden places. For "store" in our example it is 0.746.
> - The output layer uses the **token table** of the input again. This saves 23 million parameters.

## Check yourself

<details><summary>Why was the one-layer model in our test honest?</summary>

Each place could not read its own token, and there was no second layer that could bring it back through a neighbour.

</details>

<details><summary>Why does only part of the text give a lesson?</summary>

A visible word is usually no puzzle. Only the chosen 15% of the tokens have a loss.

</details>

<details><summary>What does a loss of 10.33 mean here?</summary>

The model guesses evenly over all 30,522 tokens. It has learned nothing yet.

</details>

Real text contains no `[MASK]` sign. So what happens when the trained model meets real text? Next: [the 80/10/10 rule](bert-the-80-10-10-rule.md).

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part3_seeitself.py   # the three small models, about 6 minutes each on the M5 Pro
python bert_part3_math.py        # the masked-LM head by hand
```

<figure><img src="/img/papers/bert/part3-seeitself-run.png" alt="Terminal output of bert_part3_seeitself.py: training and validation losses of the left-to-right model, the one-layer both-sides model and the two-layer both-sides model" loading="lazy" /><figcaption>The real output of bert_part3_seeitself.py. The run times depend on what else the GPU is doing.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Denoising auto-encoders](https://dl.acm.org/doi/10.1145/1390156.1390294) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-the-80-10-10-rule
title: "The 80/10/10 Rule"
description: "Why BERT does not always hide a chosen word: 80% [MASK], 10% a random word, 10% unchanged. The rule in code, measured on 261,324 tokens, and tested on the real model."
covers: "§3.1, Appendix A.1"
-->

"My dog is apple." BERT was trained on sentences like this, on purpose.

BERT learns from plain text with a fill-in game. 15% of the tokens are chosen, most of them are replaced by the sign `[MASK]`, and the model must name the originals. This long first training is called **pre-training**. A short second one on a real task, called **fine-tuning**, comes later.

During pre-training, the model meets the sign `[MASK]` all the time. Later it must judge a film review, and there is no `[MASK]` in it. Training and real use do not look the same. This page asks: how did the authors soften that gap, what exactly does their rule do, and does the real model behave as they say?

## The [MASK] problem and the 80/10/10 rule {§3.1}

> [!PAPER] · §3.1, Task #1
> [![A downside is a mismatch between pre-training and fine-tuning, since the MASK token does not appear during fine-tuning. The training data generator chooses 15 percent of the token positions at random for prediction. If the i-th token is chosen, it is replaced by the MASK token 80 percent of the time, a random token 10 percent of the time, and the unchanged i-th token 10 percent of the time. Then T_i is used to predict the original token with cross entropy loss](/img/papers/bert/p3-mlm-8010.png)](/img/papers/bert/p3-mlm-8010.png)
>
> **What it says:** "the [MASK] token does not appear during fine-tuning", so there is "a mismatch between pre-training and fine-tuning". To soften it, the chosen 15% of positions are not always masked: "(1) the [MASK] token 80% of the time (2) a random token 10% of the time (3) the unchanged i-th token 10% of the time". In every case, $$T_i$$ must predict the original token.
>
> **What it means:**
>
> Think of a pilot who trains only in a simulator with a red warning light. On a real flight there is no red light, and the habits may not fit. `[MASK]` is that red light: it appears in pre-training but never in fine-tuning.
>
> So the authors do not always show the `[MASK]`. Sometimes the chosen word is swapped for a random word, and sometimes it stays as it is. The model must give the original word in every case, so it cannot rely on the `[MASK]` sign.
>
> This small rule is one of the most copied details in the paper. [Longer training, other masks](bert-longer-training-other-masks.md) shows the paper's own test of other ratios (Table 8).

> [!DEFINITION] Pre-train/fine-tune mismatch
> When the input during pre-training looks different from the input during real use. BERT pre-trains with `[MASK]` tokens everywhere, but a sentiment classifier never sees `[MASK]`. A model that only learned "work hard at [MASK] positions" might put less effort into normal words.

Appendix A.1 walks through the rule on one sentence, and explains the reasons.

> [!PAPER] · Appendix A.1
> [![Appendix A.1, Masked LM and the Masking Procedure: assuming the sentence is my dog is hairy and the 4th token is chosen: 80 percent of the time replace it with MASK, giving my dog is MASK; 10 percent of the time replace it with a random word, giving my dog is apple; 10 percent of the time keep it unchanged, my dog is hairy. The purpose of this is to bias the representation towards the actual observed word](/img/papers/bert/p3-a1-mlm.png)](/img/papers/bert/p3-a1-mlm.png)
>
> **What it says:** with "my dog is hairy" and the 4th token chosen: 80% of the time "my dog is [MASK]", 10% "my dog is apple", 10% "my dog is hairy". Keeping the word unchanged is meant "to bias the representation towards the actual observed word".
>
> **What it means:**
>
> One sentence, three versions. The model sees one of them, and it must always answer "hairy". When it sees a normal word there, it cannot tell whether the word is real or swapped, or whether it will be tested.
>
> Each case does its own job. The `[MASK]` version (80%) is the main exercise: fill in a blank from both sides. The random word (10%) teaches that a visible word might be wrong, so the model must check every word against its context. The unchanged word (10%) teaches that a visible word is usually right. So the model's vector for a normal word should stay close to that word.
>
> The last case keeps the model useful when there are no `[MASK]` tokens at all, as in fine-tuning.

> [!PAPER] · Appendix A.1
> [![The advantage of this procedure is that the Transformer encoder does not know which words it will be asked to predict or which have been replaced by random words, so it is forced to keep a distributional contextual representation of every input token. Because random replacement only occurs for 1.5 percent of all tokens, 10 percent of 15 percent, this does not seem to harm the model's language understanding capability](/img/papers/bert/p3-a1-why.png)](/img/papers/bert/p3-a1-why.png)
>
> **What it says:** the encoder "does not know which words it will be asked to predict or which have been replaced by random words", so it must keep "a distributional contextual representation of every input token". And random replacement happens to only "1.5% of all tokens (i.e., 10% of 15%)", too rarely to hurt.
>
> **What it means:**
>
> Think of a teacher who might test any student at any moment, with no warning. No student can relax. The encoder is in the same place: it does not know which tokens will be tested, or which ones are false.
>
> So it must keep a good vector for every token, not only for the `[MASK]` ones. This is a second benefit of the rule: any visible token might be a test. The main purpose, says Appendix C.2, is "to reduce the mismatch between pre-training and fine-tuning".
>
> The cost is small. Random words make up only 1.5% of all tokens, so the text the model reads stays almost clean.

{{FIG:p3_8010|The 80/10/10 rule. Each chosen token becomes [MASK] 80% of the time, a random word 10% of the time, and stays itself 10% of the time. The target is always the original word.}}

**What share of all tokens ends up in each state?** Combine the two random choices. A token is first chosen with probability 0.15. A chosen token is then masked with probability 0.8, replaced with 0.1, or kept with 0.1:

$$
P(\text{[MASK]}) = 0.15 \times 0.8 = 0.12, \qquad P(\text{random}) = 0.15 \times 0.1 = 0.015, \qquad P(\text{same, predicted}) = 0.15 \times 0.1 = 0.015
$$

and the other $$1 - 0.15 = 0.85$$ are untouched and not predicted. So in a typical batch, 12% of tokens are `[MASK]` and 1.5% are wrong words. Another 1.5% are unchanged but still predicted, and 85% are plain context. The model sees $$85\% + 1.5\% = 86.5\%$$ of tokens exactly as they were written. For one 512-token sequence that is about 76.8 predictions: 61.4 masks, 7.7 random and 7.7 unchanged.

{{FIG:p3_budget|Every 200 tokens of training text, on average. 170 untouched (no loss), 24 [MASK], 3 random words and 3 unchanged-but-predicted. A loss on 12 + 1.5 + 1.5 = 15%; 85 + 1.5 = 86.5% look like the original text.}}

{{FIG:p3_pipeline|The procedure on two real sentences, step by step. Choose 15% of positions (here "store", "milk" and "bag"). Of the chosen ones, one becomes [MASK], one becomes a random word ("piano"), and one stays the same. The model must predict all three originals; the other 17 tokens carry no loss.}}

### The procedure in code, measured on real text

Here is the rule exactly as Section 3.1 states it:

```python
def mask_tokens(ids, rng, rate=0.15):
    """Choose 15% of the positions. Each chosen one: 80% [MASK], 10% random token, 10% unchanged."""
    cand = [i for i, t in enumerate(ids) if t not in SPECIAL]     # never [CLS], [SEP] or padding
    chosen = sorted(rng.sample(cand, max(1, round(len(cand) * rate))))
    out, case = list(ids), {}
    for i in chosen:
        r = rng.random()
        if r < 0.8:
            out[i], case[i] = tok.mask_token_id, "mask"
        elif r < 0.9:
            out[i], case[i] = rng.randrange(VOCAB_SIZE), "random"   # any id in the vocabulary
        else:
            case[i] = "same"                                        # left as it is, but still predicted
    return out, chosen, case
```

We ran it over the whole test split of WikiText-103, which has 62 Wikipedia articles. They were cut into sequences of 128 WordPiece tokens, with a fixed random seed:

```text
1. the masking procedure (paper version), seed 0
   word-piece tokens (not counting [CLS]/[SEP]): 261,324
   chosen for prediction: 39,406 = 15.08% of tokens
   of the chosen: [MASK] 31,548 (80.06%), random 3,933 (9.98%), unchanged 3,925 (9.96%)
   random replacements as a share of ALL tokens: 1.51%   (paper: 10% of 15% = 1.5%)
```

{{FIG:p3_stats|The procedure, measured. Every share lands within 0.1 points of the paper's numbers (the dashed lines): 15% chosen; of those 80% [MASK], 10% random and 10% unchanged; 1.5% of all tokens replaced at random.}}

How does this compare with Google's released code (`create_pretraining_data.py` in the BERT repository)? We read it line by line. It does the same thing, with three small differences that the paper does not mention:

- It picks an **exact count** per sequence, $$\text{round}(0.15 \times \text{length})$$, which for 128 tokens is 19. Its logic on the same text also chose 39,406 tokens.
- It has a **cap**, `max_predictions_per_seq` (20 in the README's example for length 128). The README says to set it to about length × 15%, so the cap and the rate agree.
- It **never** masks `[CLS]` or `[SEP]`, and the random replacement is drawn from the **whole** vocabulary file, special tokens included.

### "my dog is hairy" on the real model

Now the three cases of Appendix A.1, on the real `bert-base-uncased`. One honest change: the paper writes the sentence without a full stop. Without it, the model spends its guess at position 4 on the missing full stop. So we added one.

```text
3. "my dog is hairy." with token 4 chosen (Appendix A.1). What the model predicts at position 4:
   input: [CLS] my dog is [MASK] . [SEP]
     P(hairy) = 1.7e-05   P(apple) = 1.5e-06   top 5: dead 0.131, here 0.096, fine 0.080, gone 0.069, missing 0.036
   input: [CLS] my dog is apple . [SEP]
     P(hairy) = 2.3e-10   P(apple) = 0.9997   top 5: apple 1.000, apples 0.000, oak 0.000, orchard 0.000, orange 0.000
   input: [CLS] my dog is hairy . [SEP]
     P(hairy) = 0.9999   P(apple) = 9.0e-10   top 5: hairy 1.000, furry 0.000, shaggy 0.000, ugly 0.000, covered 0.000
```

This short example teaches more than it seems:

- **[MASK]:** "hairy" gets a probability of only 0.000017. That is correct behaviour: nothing in "my dog is ___." points to "hairy". The model offers sensible guesses ("dead", "here", "fine").
- **Random word:** the model believes "apple" (0.9997). A four-word sentence has little context to overrule it. And in pre-training only 1.5% of all tokens were random, so a visible word is almost always the real one.
- **Unchanged:** "hairy" gets 0.9999. This is the "bias towards the actual observed word" that the appendix describes.

### How often does BERT recover the original word?

On a short sentence the model has little to go on. On real paragraphs it has a lot. We masked 400 of the 128-token sequences with the same procedure and checked how often the real model's top guess is the original token:

```text
4. top-1 accuracy of bert-base-uncased on the chosen positions of 400 sequences (7,600 predictions)
   all chosen positions: 61.1%
   [MASK]        58.3%  (3,555 of 6,095)
   random token  47.7%  (368 of 771)
   unchanged     97.7%  (717 of 734)
```

{{FIG:p3_accuracy|Top-1 accuracy of the real model on 7,600 chosen positions, split by what the position showed.}}

With a whole paragraph of context, BERT finds the hidden word 58.3% of the time, out of 30,522 possible tokens. And it corrects almost half of the random replacements (47.7%), which is the skill that the 10% random case trains. One caution: BERT was pre-trained on Wikipedia, so the model may have seen some of this text. These numbers show the mechanism, not a clean test score.

### The cost: only 15% of tokens teach anything

> [!PAPER] · Appendix A.1
> [![Compared to standard language model training, the masked LM only makes predictions on 15 percent of tokens in each batch, which suggests that more pre-training steps may be required for the model to converge](/img/papers/bert/p3-a1-cost.png)](/img/papers/bert/p3-a1-cost.png)
> [![In Section C.1 we demonstrate that MLM does converge marginally slower than a left-to-right model, which predicts every token, but the empirical improvements of the MLM model far outweigh the increased training cost](/img/papers/bert/p3-a1-cost2.png)](/img/papers/bert/p3-a1-cost2.png)
>
> **What it says:** a normal language model learns from every token; the masked LM "only make[s] predictions on 15% of tokens in each batch", so it may need more training. It does "converge marginally slower", but "the empirical improvements of the MLM model far outweigh the increased training cost".
>
> **What it means:**
>
> A left-to-right model gets a lesson at every token. The masked LM gets a lesson at only 15% of them, like a student who checks only about one answer in seven. So it may need more practice to reach the same level.
>
> The authors say the extra cost is small and worth paying. This is the price of bidirectionality. [Figure 5 of the paper](bert-longer-training-other-masks.md) has the measurement. A later model, [ELECTRA](bert-todays-encoders.md), attacked exactly this waste.

> [!DEFINITION] Converge
> A model has converged when more training stops improving it much. "Converges slower" means it needs more steps to reach the same quality.

> [!TIP] Try it yourself
> A text has 126 normal tokens plus `[CLS]` and `[SEP]`. How many tokens does the rule choose? On average, how many become `[MASK]`, how many a random token, and how many stay?

<details><summary>The answer</summary>

It chooses $$0.15 \times 126 = 18.9$$, so 19 tokens. On average $$19 \times 0.8 = 15.2$$ become `[MASK]`, $$1.9$$ become random and $$1.9$$ stay. All 19 have a loss.

</details>

> [!TAKEAWAYS] Key takeaways
> - 15% of the tokens are chosen. Of these, 80% become `[MASK]`, 10% a **random** token, and 10% **stay**. The model must predict the original word in each case.
> - Of all tokens: 12% `[MASK]`, 1.5% wrong, 1.5% unchanged with a loss, and 85% untouched.
> - So the model cannot know which visible words are tested. It must keep a good vector for every token.
> - On Wikipedia text, the real model found 58.3% of the hidden words and repaired 47.7% of the random ones.
> - The price: only 15% of the tokens give a lesson.

## Check yourself

<details><summary>What would go wrong if the chosen word were always `[MASK]`?</summary>

The model could learn to work only at that sign. In fine-tuning the sign never appears. The paper calls this a mismatch.

</details>

<details><summary>Why keep 10% of the chosen words unchanged?</summary>

To push the vector of a normal word towards the word that stands there. This is the usual case in real text.

</details>

<details><summary>In "my dog is apple.", the model believes "apple" with 0.9997. Is that a failure?</summary>

No. Almost every visible word in training was right, and four words give little reason for doubt. In long paragraphs it does repair many wrong words.

</details>

A blank teaches about words inside one text. Many jobs are about two texts. Next: [does B really follow A?](bert-next-sentence-prediction.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part3_mlm.py         # the masking counts, "my dog is hairy", the accuracy
```

<figure><img src="/img/papers/bert/part3-mlm-run.png" alt="Terminal output of bert_part3_mlm.py: masking statistics, the released code comparison, the three my dog is hairy cases, top-1 accuracy by case and the two parts of the pre-training loss" loading="lazy" /><figcaption>The real output of bert_part3_mlm.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [the masking code of BERT](https://github.com/google-research/bert/blob/master/create_pretraining_data.py) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-next-sentence-prediction
title: "Next Sentence Prediction"
description: "The second training task of BERT: is B the real next sentence after A? The loss by hand, the released head on real pairs, 1,000 pairs from Wikipedia, and why raw C is not a sentence vector."
covers: "§3.1, Task 2, Appendix A.1, footnotes 5 and 6"
-->

"The man went to the store." What comes next: "He bought a gallon of milk", or "Penguins are flightless birds"? You need no grammar for this. You need to see that two sentences belong together.

Many jobs are of this kind: does this passage answer that question, does this claim follow from that text? Filling in blanks does not train it. So BERT got a second game. How does it work, how good is BERT at it, and what does it leave in the vector of `[CLS]`?

## Task 2: next sentence prediction {§3.1}

> [!PAPER] · §3.1, Task #2
> [![Task 2, Next Sentence Prediction: question answering and natural language inference are based on understanding the relationship between two sentences, which is not directly captured by language modeling. When choosing sentences A and B, 50 percent of the time B is the actual next sentence that follows A, labeled IsNext, and 50 percent of the time it is a random sentence from the corpus, labeled NotNext. C is used for next sentence prediction](/img/papers/bert/p3-nsp.png)](/img/papers/bert/p3-nsp.png)
>
> **What it says:** many tasks, like question answering and natural language inference, depend on "the relationship between two sentences", which language modelling does not teach. So BERT also learns a yes/no task: "50% of the time B is the actual next sentence that follows A (labeled as IsNext), and 50% of the time it is a random sentence from the corpus (labeled as NotNext)". The vector $$C$$ makes the decision.
>
> **What it means:**
>
> Fill-in-the-blank teaches the words inside one text. It does not teach how two texts relate: does this passage answer that question? So the authors add a second game: is B really the sentence after A?
>
> The game has two side effects. It gives the `[CLS]` position a job during pre-training, because its vector $$C$$ makes the decision. And it practises the "two pieces of text" format that many tasks use.

> [!DEFINITION] Binary classification
> Picking one of two answers. The paper calls NSP "binarized": IsNext or NotNext.

> [!DEFINITION] The vector C
> The final output vector of the `[CLS]` token, the first token of every input. BERT uses it as a summary of the whole input for classification.

{{FIG:p3_nsp|How one next-sentence example is made. Sentence A comes from a document. Half of the time B is the real next sentence (IsNext); half of the time it is a sentence from a random document (NotNext). The vector C of the [CLS] token makes the two-way decision.}}

Here is where NSP lives in the paper's Figure 1: the left-most output, $$C$$, feeds the box marked NSP.

> [!PAPER] · §3, Figure 1
> [![Figure 1 of the BERT paper: in pre-training, the output C of the [CLS] token feeds the NSP head and the output vectors at masked positions feed the Mask LM heads; the caption says the same architectures are used in both pre-training and fine-tuning](/img/papers/bert/p3-figure1.png)](/img/papers/bert/p3-figure1.png)
>
> **What it says:** on the left (pre-training), two kinds of red arrow leave BERT: "NSP" from $$C$$, and "Mask LM" from the output vectors of the masked positions. "The same architectures are used in both pre-training and fine-tuning."
>
> **What it means:**
>
> Think of one camera with two small lenses that clip on top. The camera does almost all the work, and each lens only shapes the result for one job.
>
> Both tasks share one encoder and one forward pass. Only the tiny heads on top differ, and their output layers are replaced at fine-tuning time. (The released code keeps the small pooler on top of $$C$$.) What the encoder learned for them stays.

The NSP loss is cross-entropy over two classes:

$$
\mathcal{L}_{\text{NSP}} = -\log P(y \mid C), \qquad P(\cdot \mid C) = \operatorname{softmax}(W_{\text{NSP}}\, C)
$$

where:

- $$y$$ is the true label, IsNext or NotNext;
- $$C$$ is the final vector of `[CLS]`, with 768 numbers in BERT-base;
- $$W_{\text{NSP}}$$ is a small learned matrix with 2 rows (one score per class) and 768 columns.

Appendix A.1 shows two examples:

> [!PAPER] · Appendix A.1
> [![Two next sentence prediction examples. Input: CLS the man went to MASK store SEP he bought a gallon MASK milk SEP, Label IsNext. Input: CLS the man MASK to the store SEP penguin MASK are flight less birds SEP, Label NotNext](/img/papers/bert/p3-a1-nsp.png)](/img/papers/bert/p3-a1-nsp.png)
>
> **What it says:** "the man went to [MASK] store" followed by "he bought a gallon [MASK] milk" is IsNext. "the man [MASK] to the store" followed by "penguin [MASK] are flight ##less birds" is NotNext.
>
> **What it means:**
>
> The first pair tells a small story: a man goes to the store and buys milk. The second pair jumps from a man at the store to penguins. A reader sees at once which pair belongs together.
>
> Notice that both tasks run on the same input at the same time: the sentences are already masked. `##less` is a [WordPiece fragment](bert-how-text-becomes-tokens.md): "flightless" was split into "flight" and "##less".

### The real NSP head

The released `bert-base-uncased` still contains its trained NSP layer, so we can ask it. Here are the paper's two examples and four pairs of our own:

```text
1. the pre-trained NSP head on single pairs: probability of IsNext
    0.9999  [paper A.1, labelled IsNext]  A: the man went to [MASK] store  |  B: he bought a gallon [MASK] milk
    0.0011  [paper A.1, labelled NotNext]  A: the man [MASK] to the store  |  B: penguin [MASK] are flight ##less birds
    1.0000  [ours, true next]  A: she opened the fridge.  |  B: there was nothing left but an old lemon.
   3.5e-06  [ours, random]  A: she opened the fridge.  |  B: the treaty was signed in 1648 by both parties.
    1.0000  [ours, true next]  A: the match was delayed by rain.  |  B: play finally started two hours late.
   1.1e-05  [ours, random]  A: the match was delayed by rain.  |  B: photosynthesis turns light into chemical energy.
```

All six are right, and very confident. The paper reports how good the final model is in a footnote:

> [!PAPER] · §3.1, footnotes 5 and 6
> [![Footnote 5: the final model achieves 97 to 98 percent accuracy on NSP. Footnote 6: the vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP](/img/papers/bert/p3-footnotes.png)](/img/papers/bert/p3-footnotes.png)
>
> **What it says:** footnote 5: "The final model achieves 97%-98% accuracy on NSP." Footnote 6: "The vector C is not a meaningful sentence representation without fine-tuning, since it was trained with NSP."
>
> **What it means:**
>
> Footnote 5 says the task is easy for the model: 97% to 98% right. An easy game may teach less than it seems. [The ablation studies](part-5-ablations.md) test how much NSP really helps.
>
> Footnote 6 is a warning that many people later ignored: do not use raw $$C$$ as a sentence embedding. $$C$$ was trained to answer one yes/no question, not to describe meaning. We test both footnotes on the real model.

**The NSP head, worked by hand.** In the released model, $$C$$ first passes through the **pooler**, a small dense layer on top of `[CLS]`, then a two-way linear classifier:

$$
c = \tanh(C\, W_p + b_p), \qquad s = c\, W^\top + b, \qquad P(\text{IsNext}) = \frac{e^{s_0}}{e^{s_0} + e^{s_1}}
$$

Here $$W_p$$ is $$768 \times 768$$ and $$W$$ is $$2 \times 768$$. Row 0 of $$W$$ is IsNext and row 1 is NotNext. $$s = (s_0, s_1)$$ are the two scores, and $$\tanh$$ squeezes every number into the range -1 to 1. The loss is $$-\log$$ of the right class's probability. On the paper's two Appendix A.1 examples:

```text
A: the man went to [MASK] store | B: he bought a gallon [MASK] milk | label IsNext
  scores W C + b = [5.111, -4.188]   (library: [5.111, -4.188])
  softmax: P(IsNext) = 0.999908, P(NotNext) = 0.000092; loss -log P(IsNext) = 0.000092
A: the man [MASK] to the store | B: penguin [MASK] are flightless birds | label NotNext
  scores W C + b = [-2.080, 4.691]   (library: [-2.080, 4.691])
  softmax: P(IsNext) = 0.001145, P(NotNext) = 0.998855; loss -log P(NotNext) = 0.001146
```

For the first pair, the gap between the two scores is $$5.111 - (-4.188) = 9.299$$, so

$$
P(\text{IsNext}) = \frac{1}{1 + e^{-9.299}} = \frac{1}{1 + 0.000092} = 0.999908
$$

(A two-way softmax only depends on the difference of the two scores, which is why it can be written with a single exponential.)

{{FIG:p3_nsp_head|Next sentence prediction reads one vector, C, and makes two scores. C goes through the pooler, then W (2 × 768) and a bias. Softmax over the two scores gives IsNext 0.99991 for the first A.1 example and NotNext 0.99885 for the second, exactly as the library computes them.}}

**Checking footnote 5.** We built 1,000 pairs from real Wikipedia text. In 500 of them, B is the true next sentence. In the other 500, B is a random sentence from a different article. Each side has one sentence, and nothing is masked.

```text
2. NSP accuracy on 1000 real sentence pairs from 61 WikiText-103 test articles (one sentence each side, no masks)
   IsNext pairs:  486 of 500 right (97.2%)
   NotNext pairs: 478 of 500 right (95.6%)
   overall:       96.4%
```

96.4% is close to the paper's 97% to 98%, but the two numbers are not the same test. The paper does not say which data its figure comes from. Its "sentences" are also long spans of text, while ours are single sentences. So the two numbers are only roughly alike. Note also that a random sentence from another article is usually about a different topic, which makes NotNext easy to spot. [ALBERT](part-6-impact-and-summary.md) later changed exactly this.

**Checking footnote 6.** If $$C$$ were a good summary of a sentence's meaning, similar sentences would get similar vectors. We compared the raw $$C$$ vectors with **cosine similarity**:

> [!DEFINITION] Cosine similarity
> A number between -1 and 1 that says how much two vectors point the same way. 1 means the same direction. It is the standard way to compare sentence embeddings.

```text
3. cosine similarity of the raw final [CLS] vectors (no fine-tuning)
   0.923  related    A man is playing a guitar on stage.  |  A musician performs a song for the crowd.
   0.909  related    The stock market fell sharply today.  |  Share prices dropped a lot this afternoon.
   0.766  unrelated  A man is playing a guitar on stage.  |  The stock market fell sharply today.
   0.807  unrelated  Penguins cannot fly.  |  The invoice is due next Monday.
   0.977  opposite   I loved this movie.  |  I hated this movie.
```

{{FIG:p3_cls_cos|Footnote 6, tested on five pairs. All raw [CLS] vectors are fairly similar, even for unrelated sentences. "I loved this movie" and "I hated this movie" get the highest similarity of all.}}

Every pair scores above 0.76, and the two sentences with **opposite** meanings score highest of all (0.977). Related pairs do score higher than unrelated ones here: above 0.90 against about 0.8. But the score cannot tell "the same meaning" from "the opposite meaning". Five pairs are an illustration, not a proof. They fit footnote 6: without fine-tuning, $$C$$ is not a meaning vector. ([Sentence-BERT](bert-todays-encoders.md) is fine-tuned specially to fix this.)

### NSP and earlier work {§3.1}

> [!PAPER] · §3.1
> [![The NSP task is closely related to representation-learning objectives used in Jernite et al. 2017 and Logeswaran and Lee 2018. However, in prior work, only sentence embeddings are transferred to down-stream tasks, where BERT transfers all parameters to initialize end-task model parameters](/img/papers/bert/p3-nsp-prior.png)](/img/papers/bert/p3-nsp-prior.png)
>
> **What it says:** the idea of learning from the order of sentences is not new (Jernite et al., 2017; Logeswaran and Lee, 2018). The difference: earlier work transferred "only sentence embeddings" to new tasks, while "BERT transfers all parameters".
>
> **What it means:**
>
> Think of two schools that teach the same skill. One sends out a single certificate for each student. The other sends out the whole student. Earlier work kept only one vector per sentence; BERT keeps the whole network.
>
> This is the fine-tuning idea again. The whole network is reused.

The two cited papers, in their own words:

> [!PAPER] Jernite, Bowman, Sontag (2017), Discourse-Based Objectives · §3
> [![The NEXT task of Jernite et al.: two adjacent sentences will generally be more coherent than two more distant ones, so given the first three sentences of a paragraph and five candidates from later in the paragraph, the model must decide which candidate immediately follows the initial three](/img/papers/bert/p3-jernite.png)](/img/papers/bert/p3-jernite.png)
>
> **What it says:** this is one of three "discourse" training tasks in that paper. Its idea: "two adjacent sentences will generally be more coherent than two more distant ones". So the model must "decide which candidate immediately follows the initial three" sentences, out of five.
>
> **What it means:**
>
> The same intuition as NSP, with harder negatives: the wrong candidates come from the same paragraph, not from a random document.
>
> That makes the test harder in a useful way. A wrong sentence from the same paragraph is on the same topic, so the model cannot win by spotting a change of topic. BERT's random sentences are easier to reject.

> [!PAPER] Logeswaran and Lee (2018), An efficient framework for learning sentence representations · Abstract
> [![The quick-thought abstract: reformulate the problem of predicting the context in which a sentence appears as a classification problem; given a sentence and its context, a classifier distinguishes context sentences from other contrastive sentences based on their vector representations](/img/papers/bert/p3-logeswaran.png)](/img/papers/bert/p3-logeswaran.png)
>
> **What it says:** this is the quick-thought paper. They "reformulate the problem of predicting the context in which a sentence appears as a classification problem": a classifier "distinguishes context sentences from other contrastive sentences".
>
> **What it means:**
>
> NSP is this classification in its simplest form. Quick-thought picks the true neighbour out of many sentences; NSP only asks yes or no about one.
>
> The difference, as the BERT paragraph says, is what gets reused afterwards: one sentence vector there, the whole network here.

> [!TIP] Try it yourself
> The two scores of a pair are $$s_0 = 1.0$$ for IsNext and $$s_1 = -1.0$$ for NotNext. What is the probability of IsNext? What is the loss if the true label is NotNext?

<details><summary>The answer</summary>

The gap is 2, so $$P(\text{IsNext}) = 1 / (1 + e^{-2}) = 1 / 1.135 = 0.881$$. NotNext gets $$0.119$$, and the loss is $$-\ln 0.119 = 2.127$$.

</details>

> [!TAKEAWAYS] Key takeaways
> - **Next sentence prediction**: in half of the pairs, B really follows A. In the other half, B is random. The vector $$C$$ decides.
> - The released model was right on **96.4%** of our 1,000 pairs. The paper says 97% to 98%, on a test that it does not describe.
> - Random sentences are easy to spot, because the topic changes.
> - Raw $$C$$ is **not** a sentence vector. "I loved this movie" and "I hated this movie" have a cosine of 0.977.

## Check yourself

<details><summary>What does this task give to the `[CLS]` token?</summary>

A job during pre-training. Without it, no loss of pre-training would use the output at `[CLS]` directly.

</details>

<details><summary>How does BERT differ from earlier work that also predicted neighbours?</summary>

Earlier work passed on one vector for each sentence. BERT passes on all of its weights.

</details>

<details><summary>Why is a wrong sentence from the same paragraph a harder test?</summary>

It has the same topic. The model must then look at order and logic, not only at the subject.

</details>

Two games are ready. Next: [on which text, for how long, and at what speed?](bert-the-training-run.md)

<details>
<summary>Run it yourself</summary>

```bash
pip install torch transformers datasets
python bert_part3_nsp.py         # the NSP head, 1,000 real pairs, raw [CLS] similarities
```

<figure><img src="/img/papers/bert/part3-nsp-run.png" alt="Terminal output of bert_part3_nsp.py: IsNext probabilities for six pairs, accuracy on 1,000 real pairs, and cosine similarities of raw CLS vectors" loading="lazy" /><figcaption>The real output of bert_part3_nsp.py.</figcaption></figure>

</details>

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [Jernite et al.](https://arxiv.org/abs/1705.00557) · [quick-thought](https://arxiv.org/abs/1803.02893) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)

<!--PAGE
slug: bert-the-training-run
title: "The Training Run: Data, Steps and One Loss"
description: "How BERT was pre-trained: 3.3 billion words, a million steps, Adam with warmup and decay by hand, one loss for two tasks, and why 90% of the steps used short texts."
covers: "§3.1, Appendix A.2"
-->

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

{{FIG:p3_doc_vs_shuffled|Document-level text versus shuffled sentences. In a document-level corpus, the sentence after sentence 1 really is sentence 2, so IsNext pairs and long coherent spans exist. In a shuffled corpus, the "next" sentence comes from another document.}}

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

{{FIG:p3_lr|The learning-rate schedule as the released code computes it: a straight climb from 0 over the first 10,000 steps, then a straight fall to 0 at step 1,000,000.}}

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

{{FIG:p3_loss_sum|The pre-training loss for the two A.1 examples as one batch. Four masked-LM losses, averaged to 2.1381; two NSP losses, averaged to 0.000619; their sum, 2.1387, is exactly what BertForPreTraining reports.}}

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

{{FIG:p3_attn_cost|Attention cost at the two lengths. One head's score table grows from 128 × 128 = 16,384 to 512 × 512 = 262,144 entries (16 times). But for BERT-base the n² part is only 2.7% of a layer's work at length 128 and 10.0% at 512, so the work per token grows by just 1.08 times.}}

So the paper's statement is true (the $$n^2$$ part does grow 16-fold), but at $$n \le 512$$ it is a modest share of the total. Long sequences also need more memory: for the backward pass, every layer stores $$n \times n$$ attention weights for each head. And with the same number of texts in a batch, 512 tokens mean 4 times as many tokens. The short-then-long schedule saves time either way:

{{FIG:p3_schedule|The pre-training schedule of Appendix A.2. Steps 0 to 900,000 use sequences of 128 tokens; the last 100,000 steps use 512. Position embeddings 0 to 127 are trained the whole time; positions 128 to 511 only get a training signal in the last 10%.}}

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

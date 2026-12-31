---
title: "Speculative Decoding: Several Tokens per Step, Not One Word Changed"
description: "How a small model can guess ahead and a big model can check all the guesses at once, why the output stays exactly the same, and what it really buys on real hardware: speculative decoding built from scratch and measured, from 1.16x on prose to 1.89x on code and 3.49x when the answer copies the prompt."
date: 2026-09-28
tags: [inference, speculative-decoding, llm]
series: "LLM Inference from the Ground Up"
series_part: 4
motif: waves
accent: "#f5b942"
---

[Part 1](llm-inference-1-prefill-and-decode.md) ended with a strange fact. On our test machine, pushing **16 tokens** through a model in one pass took **10.8 ms**. Pushing **one** token through took **10.0 ms**. That is sixteen times the work, for almost the same time.

This is the big inefficiency of decode. At every step, the GPU reads all of the model's weights from memory, which is the expensive part. Then it does a tiny amount of arithmetic with them, which is the cheap part. The compute sits mostly idle.

**Speculative decoding** puts that idle compute to work. The model produces **several tokens per step instead of one**, and not a single word of the output changes. We build it from scratch below and measure where it pays off. It reaches **3.49x** when the answer copies the prompt, and gains very little on an original story.

> [!TIP] The idea in one minute
> A **small, fast model** guesses the next few tokens. The **big model** then checks all of those guesses **in one pass**, which costs about the same as producing one token. It keeps every guess before the first one it disagrees with, and replaces that one with its own choice. Good guesses give several tokens per step. Bad guesses cost a little time, never correctness.

## First: checking is cheap, writing is not

Why would checking guesses be cheaper than writing? Go back to the France example from Part 1. Writing "The capital is Paris." took four decode steps, one token each, because each word depended on the one before.

Now suppose someone **hands** you the finished sentence and asks, "is this what you would have written?" Every word is known. The model can read the whole sentence at once, exactly like a prefill. At every position it asks itself whether this is the word it would have picked, given everything before it. One pass answers that question for all the words.

**Producing** tokens is sequential. **Checking** tokens is parallel. The whole method rests on that difference.

Here is the cost of checking, measured on Qwen2.5-3B-Instruct. This is the big model of this article, also called the **target model**.

{{FIG:pass_cost|Time for one pass of the 3B model as it checks more tokens at once. Checking 17 tokens costs barely more than producing one.}}

| Tokens checked in one pass | Time |
|---|---|
| 1 | 30.9 ms |
| 5 | 33.7 ms |
| 9 | 34.4 ms |
| 17 | 38.2 ms |

Checking 17 tokens takes only about 1.2 times as long as producing one. The weights are read once either way.

## Draft, then verify

So someone has to make the guesses. The classic choice is a **draft model**: a much smaller model from the same family. It must use exactly the same vocabulary, because the tokens of the two models are compared one by one. Here it is Qwen2.5-0.5B-Instruct, six times smaller than the 3B target. It is not as smart, but on easy stretches of text it usually guesses what the big model would say.

Each round of speculative decoding has three steps:

1. **Draft.** The small model writes the next K tokens the normal way, one at a time. Because the model is small, each of those steps is quick.
2. **Verify.** The big model takes all K guesses and runs **one** pass over them, computing at every position which token it would have chosen.
3. **Accept.** Walk along the guesses. Keep each one that matches what the big model would have picked. Stop at the first mismatch. Throw away that guess and everything after it, and use the big model's choice instead.

{{SK:s4_round|In short: a quick junior guesses four words and a careful editor reads them once. The editor keeps the words before the first mistake and corrects that one, so this single pass gives three words.}}

Step 3 always produces at least one token. Even if the very first guess is wrong, the big model has already computed the right token, so the round still moves forward by one. **Speculative decoding never produces fewer tokens per big-model pass than plain decoding.** It can only waste the draft model's time.

### A real round, from our run

Here are the first eight rounds of an actual run, with K = 4 guesses per round. The prompt was "Explain how a refrigerator keeps food cold". The sketch above shows round 2.

| Round | Draft guessed | Kept | Big model adds | Tokens this round |
|---|---|---|---|---|
| 1 | `refrigerator` `works` `by` `utilizing` | 1 of 4 | `keeps` | 2 |
| 2 | `food` `cold` `by` `utilizing` | 2 of 4 | `through` | 3 |
| 3 | `a` `process` `called` `refriger` | 4 of 4 | `ation` | 5 |
| 4 | `.` `Here` `'s` `a` | 1 of 4 | `It` | 2 |
| 5 | `works` `by` `using` `a` | 4 of 4 | `cycle` | 5 |
| 6 | `of` `heat` `and` `cold` | 1 of 4 | `heating` | 2 |
| 7 | `and` `cooling` `to` `transfer` | 2 of 4 | `.` | 3 |
| 8 | `When` `food` `is` `placed` | 0 of 4 | `The` | 1 |

Round 3 is the best case. The draft guessed `a process called refriger`, the big model agreed with all four tokens, and it added `ation` itself. That is five tokens for one pass.

Round 8 is the worst case. The first guess was wrong, so the round produced only the big model's own token. Plain decoding would have produced exactly the same token, and only the draft's time was lost.

## Why the output does not change at all

Speculative decoding is not an approximation. Done right, the text that comes out is **exactly** what the big model would have produced on its own.

**With greedy decoding** (always pick the most likely token), the reason is short. We only keep a guess if it is *the same token* the big model would have picked at that position. And when a guess is wrong, we take the big model's own pick. Every token that reaches the output is a token the big model chose. The draft model only decides how many of them we get per pass.

{{SK:s4_same|In short: a guess enters the text only if it is also the big model's choice. If it is not, the big model's own word goes in.}}

**With sampling**, the model picks randomly according to its probabilities, which is how most chatbots run. This needs one more idea. It comes from the two papers that introduced the method, Leviathan et al. and Chen et al. (both 2023). Let $$p(x)$$ be the big model's probability for token $$x$$, and $$q(x)$$ the draft model's. The draft proposes $$x$$. Then:

- keep it with probability $$\min\left(1, \frac{p(x)}{q(x)}\right)$$;
- if it is rejected, draw a replacement from what the draft **under-weighted**: the distribution proportional to $$\max(0,\ p(x) - q(x))$$.

If the big model likes a token at least as much as the draft did, it is always kept. If the draft was too eager about a token, the token is kept only some of the time. The replacement step then adds back exactly the probability that the draft missed. The two steps together rebuild $$p$$ exactly.

We can check that with a simulation of one million tokens. The draft in it is badly miscalibrated: it thinks "a" is the most likely word, but the big model prefers "the".

{{FIG:guesses|The draft's guesses (orange) look nothing like what the big model wants (blue). After the accept-or-resample rule, the output (green) matches the big model to within 0.0006 on every word.}}

The share of guesses that were kept came out at **72.0%**. The theory predicts $$\sum_x \min(p(x), q(x)) = 0.72$$, so the two agree. A worse draft does not make the output wrong. It only makes the process slower.

> [!NOTE] The limit of "exactly the same"
> The output is the same up to the limits of computer arithmetic. Checking five tokens in one pass uses slightly different floating-point operations than producing them one at a time. In 16-bit precision, two almost-tied words can therefore swap now and then.
>
> We saw exactly this. In 16-bit precision, a few of our speculative outputs drifted from plain decoding after more than a hundred tokens, each time at a near-tie. The first one came at token 142, where the two top choices were 0.125 apart in score, about one rounding step.
>
> We then repeated all 8 speculative runs in full 32-bit precision. They cover four tasks, each with the draft model and with the prompt lookup described below. All of them were identical to plain decoding, token for token. vLLM's documentation describes the same limit: lossless "up to the precision limits of hardware numerics."

## The economics: how many tokens per pass?

The speed depends on one number above all: the **acceptance rate** $$\alpha$$, the chance that a given guess is right. Acceptance compounds, because guess 3 only counts if guesses 1 and 2 were right too. At 70% acceptance, one guess gives $$1 + 0.7 = 1.7$$ tokens per pass on average. A second guess adds only $$0.7 \times 0.7 = 0.49$$ more.

In general, let each guess be right with probability $$\alpha$$, independently of the others, and make $$K$$ guesses. The expected number of tokens per big-model pass is then

$$
\frac{1 - \alpha^{K+1}}{1 - \alpha}
$$

(Leviathan et al., 2023). The curve flattens quickly:

{{FIG:expected|Expected tokens per big-model pass as the number of guesses grows. With 70% acceptance, going past 4 or 5 guesses adds almost nothing.}}

The curve shows two things:

- **Acceptance matters more than anything.** At 90%, eight guesses give about 6 tokens per pass. At 50%, you never get past 2, no matter how many guesses you make.
- **Each further guess adds less**, and it still costs a draft step. So there is a best K, and it depends on how predictable the text is.

The full cost of a round is K draft steps plus one verify pass. Speculative decoding wins only if the tokens you gain are worth more than the draft steps you spend.

## Measured: what it really buys

I implemented speculative decoding from scratch; the code is at the end. The big model is Qwen2.5-3B-Instruct and the draft is Qwen2.5-0.5B-Instruct. Every answer has 200 tokens, with greedy decoding, on an Apple M5 Pro GPU. Plain decoding with the 3B model ran at about 31 tokens per second. One draft step cost 9.9 ms and one target pass 30.9 ms.

{{FIG:speedup|Speedup against plain decoding as the number of guesses per round grows, for four kinds of task. Hover a point for the share of guesses kept.}}

| Task | Best K | Speedup | Guesses kept | Tokens per big-model pass |
|---|---|---|---|---|
| rewrite a paragraph (copy with small edits) | 8 | **1.86x** | 79% | 6.7 |
| write a Python function | 8 | **1.89x** | 81% | 7.1 |
| explain how a fridge works | 2 | **1.16x** | 58% | 2.1 |
| write an original story | 1 | **1.14x** | 67% | 1.7 |

The pattern follows the formula:

- **Predictable text wins big.** Code and the rewrite task kept **about 80 to 98%** of the draft's guesses. On the code task, more guesses kept paying off all the way to K = 8. There the big model produced **7.1 tokens per pass**, for a **1.89x** speedup.
- **Open-ended text barely wins.** The explanation and the story kept only about 25 to 65% of guesses. The best result was one or two guesses per round, for about **1.15x**. With more guesses it became **slower than plain decoding**. At K = 8 the story ran at **0.72x**, because most guesses were thrown away and each one still cost a draft step.
- **The drafter is expensive here.** One step of the 0.5B draft took 9.9 ms, about a third of a 3B pass (30.9 ms). On this machine, fixed overhead dominates a small model's step, not the model's size. This expensive drafter is the main reason the speedup stays under 2x.

A data-centre GPU that serves a 70B model is a different case. There the big model's step costs far more than the drafter's, so the same method has much more room. That is where the published 2x to 3x results come from.

Every run was also checked against plain decoding, token by token. The note above gives the result.

## A drafter that costs nothing: prompt lookup

A draft model is not the only way to guess. In a lot of real work the answer **copies from the prompt**: summarising a document, answering questions about it, editing code, rewriting text. There, one guess for the next word is often right: the word that followed the last time this phrase appeared.

**Prompt lookup decoding** (Saxena, 2023) does exactly that. It takes the last few tokens written and searches the prompt and the answer so far for the same sequence. Then it proposes whatever followed. There is no second model and no extra memory, and the search takes microseconds.

In the rewrite task, the answer is the prompt's paragraph with a few words changed. There, prompt lookup was the **fastest method in this whole article**: **3.49x** with 8 guesses per round, and 2.70x with 4. It beat the draft model (1.86x) because its guesses cost nothing.

On everything else it did little or nothing. It gave 1.23x on code. On the explanation and the story it was slightly **slower** than plain decoding (0.93x and 0.97x). There is almost nothing to copy there, and each failed lookup still means an extra check. Use it when the output copies the input, and not otherwise.

## Better drafters

Most of the research since 2023 has been about getting better guesses more cheaply:

- **Medusa** (Cai et al., 2024) skips the separate draft model. It adds a few extra prediction "heads" to the big model itself, and each head guesses a different position ahead. It then checks several candidate continuations at once with a tree-shaped attention pattern. The paper reports over 2.2x speedup with the original model frozen.
- **EAGLE** (Li et al., 2024) trains a very small network that works on the big model's own internal features, not on raw tokens. This makes its guesses far more accurate. The paper reports 2.7x to 3.5x lower latency on LLaMA2-Chat 70B. **EAGLE-3** (2025) reports up to 6.5x.
- **Multi-token prediction** trains the model to predict several future tokens from the start, which gives it a built-in drafter.

vLLM supports all of these. A draft model looks like this:

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --speculative-config '{"method": "draft_model", "model": "Qwen/Qwen2.5-0.5B-Instruct", "num_speculative_tokens": 4}'
```

and prompt lookup like this:

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct \
  --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_min": 2, "prompt_lookup_max": 3}'
```

## When it helps, and when it hurts

Speculative decoding spends **idle compute** to save **sequential steps**. So it helps when there is idle compute and the guesses are good. It stops helping when either one is missing.

| It helps when | It hurts or does nothing when |
|---|---|
| the text is predictable (code, structured output, copying from the input) | the text is open-ended and creative, so acceptance is low |
| the GPU is lightly loaded, so each step is memory-bound with compute to spare | the GPU is already busy with a large batch (Part 1): the "spare" compute is no longer spare |
| the big model is slow relative to the drafter | the drafter is expensive relative to the big model |
| you care about latency for one user | you care only about total throughput at high load |

{{SK:s4_when|In short: it needs easy text, spare compute and a cheap drafter. The speedups are the measured ones from above, with 8 guesses per round from the draft model.}}

vLLM's documentation says the same: it lists the biggest gains at **low load** ("latency focused"). As load grows, serving systems adjust speculation or switch it off, and vLLM's documentation lists a dynamic speculative decoding option for this. Speculative decoding makes one user's answer arrive faster. It is not a free throughput boost.

## Summary

- Decode leaves the GPU's compute mostly idle. **Checking** tokens is parallel and costs about the same as producing one. Our 3B model took 38.2 ms to check 17 tokens and 30.9 ms for one.
- **Speculative decoding**: a cheap drafter guesses K tokens and the big model checks them in one pass. It keeps the correct ones from the start and adds its own next token. A pass never gives fewer than one token.
- **It is exact.** With greedy decoding, every kept token is the big model's own choice. With sampling, a guess is kept with probability $$\min(1, p/q)$$, and a rejected one is drawn again from $$\max(0, p - q)$$. This reproduces the big model's distribution, here to within 0.0006.
- The payoff depends on the **acceptance rate**: expected tokens per pass $$= (1 - \alpha^{K+1}) / (1 - \alpha)$$.
- Measured: our implementation reached **1.89x** on code, and **3.49x** with prompt lookup on a rewrite task. On open-ended prose it reached only about **1.15x**, and with too many guesses it was slower than plain decoding.
- It is a **latency** tool: best at low load, on predictable text, with a cheap drafter.

<details>
<summary>Speculative decoding from scratch (greedy)</summary>

```python
"""Greedy speculative decoding with a draft model, from scratch.
target: the big model, draft: a small model with the same tokenizer (e.g. Qwen2.5-3B and 0.5B)."""
import torch
from transformers import DynamicCache

@torch.inference_mode()
def run(model, ids, cache):
    return model(input_ids=torch.tensor([ids], device=model.device), past_key_values=cache).logits[0]

@torch.inference_mode()
def speculative(target, draft, prompt, k=4, max_new=200, eos=None):
    tcache, dcache = DynamicCache(), DynamicCache()
    out = [int(run(target, prompt, tcache)[-1].argmax())]    # prefill: the first token is the target's
    run(draft, prompt, dcache)
    while len(out) < max_new and out[-1] != eos:
        committed = prompt + out                              # out[-1] is not in the target's cache yet
        # 1. the draft guesses k tokens, one at a time
        guesses, x = [], committed[dcache.get_seq_length():]
        for _ in range(k):
            g = int(run(draft, x, dcache)[-1].argmax())
            guesses.append(g)
            x = [g]
        # 2. the target checks every guess in ONE pass: preds[i] is its choice after position i
        preds = run(target, [out[-1]] + guesses, tcache).argmax(-1).tolist()
        # 3. keep guesses while they match, then take the target's own token
        n = 0
        while n < k and guesses[n] == preds[n]:
            n += 1
        keep = len(prompt) + len(out) + n                     # roll both caches back past rejected guesses
        tcache.crop(keep)
        if dcache.get_seq_length() > keep:
            dcache.crop(keep)
        out += guesses[:n] + [preds[n]]
    return out[:max_new]
```

Plain greedy decoding with the target alone produces exactly the same tokens (up to floating-point ties), one per pass. Only the number of target passes differs.

</details>

## References

1. Y. Leviathan, M. Kalman, Y. Matias. [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192). ICML 2023. (2x to 3x on T5-XXL "with identical outputs.")
2. C. Chen et al. [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318). 2023. (2x to 2.5x on Chinchilla 70B, preserving the target distribution "within hardware numerics.")
3. T. Cai et al. [*Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads*](https://arxiv.org/abs/2401.10774). 2024.
4. Y. Li et al. [*EAGLE: Speculative Sampling Requires Rethinking Feature Uncertainty*](https://arxiv.org/abs/2401.15077). 2024.
5. Y. Li et al. [*EAGLE-3: Scaling up Inference Acceleration of Large Language Models via Training-Time Test*](https://arxiv.org/abs/2503.01840). 2025.
6. A. Saxena. [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding). 2023.
7. vLLM documentation: [Speculative decoding](https://docs.vllm.ai/en/latest/features/speculative_decoding/).

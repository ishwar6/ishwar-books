---
title: "The Road to V3.2"
label: Background
order: 0
description: "How DeepSeek went from V3 to V3.2 in a year: the main releases and price changes, what open models were missing, and what other engineers and testers found."
covers: "§1, and the releases before and after the paper"
date: 2027-01-01
tags: [deepseek, sparse-attention, history, inference, llm]
---

On 29 September 2025, DeepSeek cut its prices. In our worked example, one day of an agent fell from $4.06 to $1.48.

The new model scored about the same as the old one. In its published settings file, only three size numbers were new. What did those numbers do, and how did they get there?

The little maths here is school maths.

Five words will help you:

- A **token** is a piece of text, often a word or a part of one.
- The **context** is all the text that the model can see at one moment.
- An **agent** is a model that works in steps. It calls a tool, reads the result, and decides what to do next.
- The **weights** are the numbers that a model learned in training. An **open model** is one whose weights anyone can download. The weights of a closed model stay private.

## What was wrong with open models {§1}

> [!PAPER] · §1 · page 2
> [![The performance gap appears to be widening](/img/papers/deepseek-v32/pb-widening.png)](/img/papers/deepseek-v32/pb-widening.png)
>
> **What it says:** "the performance gap between closed-source and open-source models appears to be widening".
>
> **What it means:**
>
> Open models were getting better. But the authors think that the closed models were getting better faster, above all on hard tasks. The paper gives no measurement at this point.

Did others see the same? Partly.

- The research group Epoch AI compared open and closed models on many tests together. Up to October 2025 the best open models were [about 3 months behind on average](https://epoch.ai/data-insights/open-weights-vs-closed-weights-models).
- Epoch's [later count](https://epoch.ai/data-insights/open-closed-eci-gap), for January to May 2026, gives 4 months.
- A United States government centre, CAISI, tested R1 and V3.1 in [September 2025](https://www.nist.gov/news-events/news/2025/09/caisi-evaluation-deepseek-ai-models-finds-shortcomings-and-risks). It found that the best US model solved over 20% more of its software and security tasks.

These studies found a gap on the tests that they used. They do not show whether it was growing.

> [!PAPER] · §1 · page 2
> [![Three critical deficiencies of open models](/img/papers/deepseek-v32/pb-deficiencies.png)](/img/papers/deepseek-v32/pb-deficiencies.png)
>
> **What it says:** there are "three critical deficiencies that limit the capability of open-source models in complex tasks".
>
> **What it means:**
>
> Take an agent that plans a trip with a strict budget. It must look up hotels, compare prices, and remember every rule. Each of the three faults hurts it in another way.

| The fault | What happens to the trip planner | The paper's answer | Where |
|---|---|---|---|
| Reading long text costs too much | it reads all earlier search results again and again | sparse attention | Parts [1](part-1-the-big-idea.md), [2](part-2-the-lightning-indexer.md) and [5](part-5-quality-and-cost.md), and [our page on training the scorer](/writings/deepseek-sparse-attention-measured-and-trained#teaching-the-indexer-two-stages-of-continued-training) |
| Too little practice after the first training | it has solved few hard plans | much more **reinforcement learning**: try, get a score, improve | Parts [6](part-6-grpo-and-the-kl-fix.md) and [7](part-7-keeping-rl-stable.md) |
| Weak as agents: new tasks, exact instructions | it breaks a rule, or fails on a new kind of trip | practice with real tools and in made-up worlds | Parts [8](part-8-thinking-with-tools.md) and [9](part-9-practice-tasks-for-agents.md) |

## The road, stop by stop

{{FIG:rkb_timeline|Six stops in sixteen months. Each date comes from DeepSeek's own release note.}}

**V3, 26 December 2024.** [V3](https://api-docs.deepseek.com/news/news1226) is the base design for DeepSeek's main models up to V3.2. It has 671 billion weights, but it uses only 37 billion of them for each token. Different tokens use different groups of weights. This design is called a mixture of experts.

**V3.1, 21 August 2025.** DeepSeek called [V3.1](https://api-docs.deepseek.com/news/news250821) "our first step toward the agent era". One model could now think first or answer at once. Before that you chose between two models, V3 and [R1](/papers/deepseek-r1).

**V3.1-Terminus, 22 September 2025.** [Terminus](https://api-docs.deepseek.com/news/news250922) repaired what users had complained about. It mixed Chinese and English less often, and its code and search agents worked better.

**V3.2-Exp, 29 September 2025.** One week later came [V3.2-Exp](https://api-docs.deepseek.com/news/news250929). "Exp" stands for experimental. It was Terminus with one new part, DeepSeek Sparse Attention, or **DSA**.

The model works in layers, one after the other. In each layer, and for each token that it processes, DSA gives every token so far a quick score. Then the main reading for that one token uses only its best 2,048.

**V3.2 and V3.2-Speciale, 1 December 2025.** [The final release](https://api-docs.deepseek.com/news/news251201) kept that design and changed the training. It brought the paper that this series reads. Speciale is a sister model that thinks longer; [Part 11](part-11-speciale-long-searches-and-limits.md) is about it.

> [!PAPER] · §2 · page 3
> [![V3.2 starts from the base of V3.1-Terminus](/img/papers/deepseek-v32/pb-base.png)](/img/papers/deepseek-v32/pb-base.png)
>
> **What it says:** "Starting from a base checkpoint of DeepSeek-V3.1-Terminus, whose context length has been extended to 128K".
>
> **What it means:**
>
> A checkpoint is a saved copy of a model. They took the saved Terminus base, which could already handle about 128,000 tokens, and went on training.

### We compared the five settings files

Each of these five releases has a small file, `config.json`, that lists its sizes. We downloaded and compared them. In the second step we left out three references to Python classes, and the removal of an empty list.

[![Terminal: the settings that differ between V3.1, V3.1-Terminus, V3.2-Exp, V3.2 and Speciale](/img/papers/deepseek-v32/v32_partb_configs-run.png)](/img/papers/deepseek-v32/v32_partb_configs-run.png)

In the second step, three lines are the new part:

| Number | What it controls |
|---|---|
| 64 | how many scoring **heads** judge each token so far; each result gets a weight, and the sum is the score |
| 128 | how many numbers each head compares for one pair of tokens |
| 2,048 | how many tokens, at most, get the full reading |

From V3.2-Exp to V3.2, and then to Speciale, the settings do not change at all. Settings describe how a model is built. Training changes the values of its weights. V3.2 also got [a new format](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) for messages and tool calls.

> [!WARNING] A common mistake
> "V3.2-Exp and V3.2 are the same model." No. Same settings, different weights. Results measured on V3.2-Exp are not results of V3.2.

## What happened to the price

Our agent sends the whole conversation again at every step, because [this service keeps no memory of it](https://api-docs.deepseek.com/guides/multi_round_chat/). The service often still has the work for the repeated start of that text in a **cache**, and then it charges less. A hit is not guaranteed. That gives three prices: for cached input, for input not in the cache, and for output. The bill is a simple sum:

$$
B = h \, p_h + m \, p_m + o \, p_o
$$

| Symbol | Meaning | Our example day |
|---|---|---|
| $$h$$ | millions of cached input tokens | 18 |
| $$m$$ | millions of input tokens that were not in the cache | 2 |
| $$o$$ | millions of output tokens | 1 |
| $$p_h, p_m, p_o$$ | the three prices, in dollars for a million tokens | see the picture below |
| $$B$$ | the bill, in dollars | |

The rule is from DeepSeek's [price page](https://api-docs.deepseek.com/quick_start/pricing): tokens times price. The day is our invention, and it assumes that 90% of the input is cached.

Take [the prices of V3.1](https://web.archive.org/web/20250906202357/https://api-docs.deepseek.com/quick_start/pricing), from 5 September 2025, and [those of V3.2-Exp](https://web.archive.org/web/20251004112357/https://api-docs.deepseek.com/quick_start/pricing), from 29 September:

| Part of the bill | V3.1 | V3.2-Exp |
|---|---|---|
| cached input | 18 × $0.07 = $1.26 | 18 × $0.028 = $0.504 |
| new input | 2 × $0.56 = $1.12 | 2 × $0.28 = $0.56 |
| output | 1 × $1.68 = $1.68 | 1 × $0.42 = $0.42 |
| **the day** | **$4.06** | **$1.484** |

The price of an output token fell by 75%. Our example bill fell by 63%. DeepSeek's note said "API prices cut by 50%+". These are prices, and DeepSeek chooses them. They do not tell you how much computing work was saved. [Part 5](part-5-quality-and-cost.md) looks at that.

{{FIG:prices|The same day of work at five of DeepSeek's prices. The bill fell most when sparse attention arrived. We left out some prices between these dates.}}

[![Terminal: the three prices of five models, and the cost of our example day](/img/papers/deepseek-v32/v32_partb_prices-run.png)](/img/papers/deepseek-v32/v32_partb_prices-run.png)

The bar for V4.1-Flash is the peak price. Outside peak hours it is half. Our page on [DeepSeek's API](/writings/deepseek-open-code-data-and-api) lists every price change we found.

> [!PAPER] · §1 · page 2
> [![V3.2 as a cost-efficient alternative](/img/papers/deepseek-v32/pb-cost-claim.png)](/img/papers/deepseek-v32/pb-cost-claim.png)
>
> **What it says:** V3.2 is a "highly cost-efficient alternative in agent scenarios".
>
> **What it means:**
>
> The authors say that V3.2 comes closer to the leading closed models, at a much lower cost. Our bill above compares something else: two price lists of DeepSeek.

> [!TIP] Try it yourself
> Change the day. Take a chat user with 1 million new tokens, 1 million of output and no cache. Work out the bill at both prices. Which part costs more, reading or writing?

<details><summary>The answer</summary>

$2.24 before and $0.70 after. Writing costs more in both cases: $1.68 of the first bill and $0.42 of the second.

</details>

## Did sparse attention hurt the scores?

The [V3.2-Exp repository](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) compares the model with Terminus. Here are six of its rows. Compare the two numbers in one row only, because each test has its own scale.

| Test (percent, if not marked) | V3.1-Terminus | V3.2-Exp |
|---|---|---|
| GPQA Diamond (hard science) | 80.7 | 79.9 |
| Humanity's Last Exam | 21.7 | 19.8 |
| HMMT 2025 (harder maths contest) | 86.1 | 83.6 |
| Codeforces (programming, a rating) | 2046 | 2121 |
| BrowseComp (long web search, with tools) | 38.5 | 40.1 |
| SWE Verified (repairs to real code, with tools) | 68.4 | 67.8 |

These are DeepSeek's own measurements. [Part 5](part-5-quality-and-cost.md) asks how far you can trust them.

## How the engines learned to skip

An **inference engine** loads a model and answers many users at once. Three big engines had to add DSA: vLLM, SGLang and TensorRT-LLM.

An engine has a cache of its own. It is not the price discount from above, but the working memory behind it. Ordinary attention stores a **key** for each token, which says what it is about, and a **value**, the information to pass on. DeepSeek packs both into one shorter list for all heads, and adds a few numbers for the position. This is its KV cache, and it is stored in blocks. DSA adds three new jobs.

{{FIG:rkb_engine|What one new token needs. The blue box, the scorer and the picker did not exist before. The reader changed: it must now jump to single tokens.}}

**A second cache.** The scorer needs its own small key for every earlier token. [vLLM](https://vllm.ai/blog/deepseek-v3-2) had to store it next to the main cache. At first it could support only blocks of 64 tokens. When one machine reads the prompt and another writes the answer, both caches must travel.

**Reading single tokens.** Engines like to read whole blocks. DSA may want token 5, then token 90,000. [SGLang](https://www.lmsys.org/blog/2025-09-29-deepseek-V32/) handles pages of 64 tokens for the scorer, and single tokens for the main reading.

**Picking the best 2,048.** This step sounds small, but it can eat up the gain. NVIDIA's [TensorRT-LLM team](https://github.com/NVIDIA/TensorRT-LLM/blob/main/docs/source/blogs/tech_blog/blog15_Optimizing_DeepSeek_V32_on_NVIDIA_Blackwell_GPUs.md) wrote that "realizing actual speedup from attention sparsity is still challenging". In its test, its own picking program took 14.3 millionths of a second, against 106.1 for the standard one. That is about 7.4 times faster for this one step, not for the whole model.

The report also shows when DSA matters. With a context of 2,048 tokens or fewer, there is nothing to skip. If that holds for all requests it is working on, the engine takes a shortcut and reads everything.

## The code ran, but the pairs were wrong

On 17 November 2025, DeepSeek added [a note to the V3.2-Exp repository](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp). Its demo code had "an implementation discrepancy" in the scorer, "potentially leading to degraded model performance". So what was wrong?

The model must know where each token stands. It uses a method called [RoPE](/writings/attention-rope) ([Su et al., 2021](https://arxiv.org/abs/2104.09864)). RoPE takes a list of numbers two at a time, and turns each pair like the hand of a clock. Later positions turn further.

The current token makes a list too, its **query**: what it is looking for. The scorer compares that query with the key of each token so far. Say a pair turns by 5 radians in the query and by 3 in the key. The comparison then uses the numbers themselves and the difference, 2. So the model sees how far apart two tokens are. In the scorer, each query and each key has 128 numbers, and 64 of them turn.

But which two numbers make a pair? There are two habits.

{{FIG:rkb_pairs|Both habits are fine, if training and use agree. V3.2 uses the first in its main attention and the second in its scorer. The demo code used the wrong one for the scorer.}}

Now take the list (1, 0, 0, 0) at position 1. RoPE turns the first pair by 1 radian, about 57 degrees. So its 1 becomes two numbers: $$\cos 1 \approx 0.54$$ and $$\sin 1 \approx 0.84$$.

- Neighbours are a pair: the result is (0.54, **0.84**, 0, 0).
- First half with second half: the result is (0.54, 0, **0.84**, 0).

Watch the hand turn:

{{SCENE:ds_v32_pairs|RoPE turns a pair of numbers like the hand of a clock. Here the hand of pair 1 turns by 1 radian, and its 1 becomes 0.54 and 0.84. Change the habit: the numbers stay the same, but the 0.84 lands in place 3 and not in place 2.}}

The same number lands in another place. A scorer that was trained with one habit then compares the wrong numbers.

<details><summary>The formula for one turn, and where it comes from</summary>

For one pair $$(a, b)$$ and an angle $$\theta$$:

$$
a' = a\cos\theta - b\sin\theta, \qquad b' = a\sin\theta + b\cos\theta
$$

Here $$a', b'$$ is the pair after the turn. For the first pair, $$\theta$$ is the position in radians. Later pairs turn more slowly.

It is the school formula for turning a point around the centre. The point $$(1, 0)$$ goes to $$(\cos\theta, \sin\theta)$$, and $$(0, 1)$$ goes to $$(-\sin\theta, \cos\theta)$$. Add $$a$$ times the first and $$b$$ times the second, and you have both lines.

</details>

[![Terminal: the two layouts on a list of four numbers, and how rarely their picks agree](/img/papers/deepseek-v32/v32_partb_rope-run.png)](/img/papers/deepseek-v32/v32_partb_rope-run.png)

In our small test, a scorer picks 128 of 4,096 random tokens. The two layouts agreed on only 5.0% of the picks. Two blind choices would agree on $$128 / 4{,}096 \approx 3.1\%$$. So the layout changes nearly every pick. Random numbers have no right answer, so this cannot show harm.

The harm was measured by others. Engineers at Baidu had [found the problem](https://developer.baidu.com/article/detail.html?id=5285113) in their own service:

| Baidu's test of V3.2-Exp | Wrong pairs | Right pairs |
|---|---|---|
| SWE Verified, with a small agent | 47.8 | 59.6 |
| one search task of the RULER test (`niah_multikey_3`), 128K tokens | 12.5% | 100% |

For V3.1-Terminus they measured 59.2 on the first test. So the sparse model looked much worse than it was.

## What came after

### DeepSeek's next models

> [!PAPER] DeepSeek-V4 (2026) · abstract · page 1
> [![V4-Pro needs 27% of the work and 10% of the cache of V3.2](/img/papers/deepseek-v32/pb-v4-efficient.png)](/img/papers/deepseek-v32/pb-v4-efficient.png)
>
> **What it says:** V4-Pro "requires only 27% of single-token inference FLOPs and 10% of KV cache compared with DeepSeek-V3.2".
>
> **What it means:**
>
> FLOPs count the arithmetic, and the KV cache is the working memory of the section above. Both numbers are estimates for one million tokens. V3.2 cannot hold that much, only about an eighth of it. So this compares two designs on paper, not two test runs.

[V4](https://api-docs.deepseek.com/news/news260424) came on 24 April 2026. It mixes two kinds of attention. One first presses several tokens into one, and then picks as DSA does. The other presses many more together and reads all of them, without a picking step. Both also read the newest tokens unpressed.

V4.1-Flash followed on [10 September 2026](https://api-docs.deepseek.com/news/news260910). Our pages on [V4](/writings/deepseek-6-v4-and-v4-1) and [V4.1-Flash](/writings/deepseek-one-cache-for-many-layers) explain both.

### Papers that attack the scorer

DSA made the reading cheap. But the scorer still looks at every earlier token, in every layer. Twice the prompt means about four times as many pairs to score. With a long context, that becomes the slow part.

> [!PAPER] IndexCache (2026) · abstract · page 1
> [![IndexCache: picks are highly similar across layers](/img/papers/deepseek-v32/pb-indexcache.png)](/img/papers/deepseek-v32/pb-indexcache.png)
>
> **What it says:** the indexer "must run independently at every layer", although its picks are "highly similar across consecutive layers".
>
> **What it means:**
>
> If layer 11 wants nearly the same tokens as layer 10, why score again? Let a few layers score, and let the others copy.

| Paper | Its idea | What its authors report |
|---|---|---|
| [IndexCache](https://arxiv.org/abs/2603.12201), March 2026 | most layers copy the picks of an earlier layer | 75% of the scoring removed; reading a prompt up to 1.82 times faster, on a model of 30 billion weights and 200K tokens |
| [LatentIndex](https://arxiv.org/abs/2610.04635), October 2026 | make the scorer's cache smaller | 61.1% less scorer cache on V3.2; the main cache stays |
| [Multi-layer Indexer](https://arxiv.org/abs/2611.03768), November 2026 | a scoring layer reads with the picks of the scoring layer before it, so scoring and reading run at the same time | added to IndexCache, writing is up to 14.5% faster on V3.2 |
| [Linear Indexer](https://arxiv.org/abs/2612.38694), December 2026 | fold the 64 heads into one, with no new training | first token 1.73 times sooner on V3.2 with 128K tokens |

The last idea looks odd, because a step called ReLU stops this. Inside each head, it turns a negative comparison into 0. Without it, 64 heads do the work of one, as [Part 2](part-2-the-lightning-indexer.md) shows. This paper removes the step on purpose, in a model that is already trained. Its authors then check that most picks stay the same. We did not repeat these four results.

## Could outsiders repeat the maths scores?

[MathArena](https://matharena.ai/models/deepseek_deepseek_v32_dec) is a site that tests models on recent maths contests. This is now the final V3.2, with thinking on:

| Contest | MathArena | The paper |
|---|---|---|
| AIME 2025 | 94.17 | 93.1 |
| HMMT February 2025 | 92.50 | 92.5 |
| HMMT November 2025 | 90.00 | 90.2 |

The results lie within about one point. MathArena gives its own numbers an uncertainty of 4 to 5 points, so they agree. The contests are older than the model, so this cannot rule out that it saw the questions in training. It also tells you nothing about the agent scores, which depend on the tools around the model.

CAISI tested the next model, V4-Pro, in April 2026, and [put it about 8 months behind](https://www.nist.gov/news-events/news/2026/05/caisi-evaluation-deepseek-v4-pro) the best US models. Epoch's 4 months are about the best open models of each day, with other tests. We found no CAISI report on V3.2 itself.

> [!TAKEAWAYS]
> - The paper names three faults of open models: slow reading, too little practice, and weakness on new agent tasks and exact instructions.
> - V3.2-Exp added a scorer: 64 heads, each comparing 128 numbers. For each token it scores every token so far, and the main reading uses the best 2,048.
> - Our example day of an agent fell from $4.06 to $1.48, and most scores stayed close.
> - V3.2 kept that design and changed the training.
> - The scorer still looks at everything. Later papers attack exactly that.

## Check yourself

<details><summary>What is the difference between V3.2-Exp and V3.2?</summary>

The training, and with it the weights. Their settings files are equal, so the design is the same. V3.2 had more practice with reasoning and tools.

</details>

<details><summary>Why does a cheaper cached token matter so much for an agent?</summary>

Our agent sends the conversation again at each step. In our day, 18 of the 20 million input tokens came from the cache.

</details>

<details><summary>My latest question has 500 tokens. Is there nothing for sparse attention to skip?</summary>

It depends on the whole conversation. Earlier messages and tool results count too. Only if everything together fits in 2,048 tokens is there nothing to skip.

</details>

[Part 1](part-1-the-big-idea.md) opens the paper, and starts with the first fault: why does reading long text cost so much?

## The page on one map

{{MAP:background-the-road-to-v32}}

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the V3.2-Exp repository](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

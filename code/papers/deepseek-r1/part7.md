---
title: "How R1 Is Scored: Pass@1, Sampling and Error Bars"
description: "Which tests R1 takes, why it is asked many times, what pass@1 means, how far a score can be trusted, and our own test of greedy decoding."
part: 7
covers: "§3"
date: 2026-11-21
tags: [deepseek, reasoning, evaluation, pass-at-k, mcts, llm]
---

A score of 79.8 on a maths test sounds like one clean number. Behind it are choices: which test, which prompt, how many tries, how hot the sampling, and what counts as right. This page reads those choices. The next two read the results, the two ideas that failed, and the limits.

{{FIG:p7_eval|Where this part sits, and how §3 scores one question. R1 writes several answers with sampling. pass@1 is the share of right answers; cons@k grades only the most common answer.}}

## Benchmarks {§3}

> [!PAPER] · §3 · page 11
> [![The first lines of the Benchmarks paragraph of Section 3, with MMLU, GPQA Diamond, SimpleQA and SWE-Bench Verified highlighted](/img/papers/deepseek-r1/p7-benchmarks.png)](/img/papers/deepseek-r1/p7-benchmarks.png)
>
> **What it says:** in our words: the models take MMLU, MMLU-Redux, MMLU-Pro, C-Eval, CMMLU, IFEval, FRAMES, GPQA Diamond, SimpleQA, C-SimpleQA, SWE-Bench Verified and more. The paper cites a source for each one.
>
> **What it means:**
>
> A benchmark is a fixed set of tasks with a fixed way to score them, so two models can sit the same exam. The list is long because no single exam tests everything. A model can be strong at contest maths and weak at facts, and the paper wants to show both sides.
>
> One danger no error bar shows is **contamination**: a test question, or its solution, may sit in the training text. The later version of the paper describes a filter for this. It removed texts that share a run of 10 tokens with a test question or its reference solution. For maths alone, that was about six million possible pre-training texts.
>
> The names look like a random pile, but they fall into a few groups. Each group asks a different question about the model. Table 4 of the paper has four groups: English, Code, Math and Chinese. The table below sorts them more finely, by the skill they test.

| Group | Benchmarks | What a question looks like |
|---|---|---|
| Knowledge | MMLU, MMLU-Redux, MMLU-Pro, GPQA Diamond | A multiple-choice question from school or university subjects. GPQA Diamond is graduate-level science, written so that a web search does not help. |
| Facts | SimpleQA, C-SimpleQA (Chinese) | A short question with one fact as the answer, such as a date or a name. |
| Reading | DROP, FRAMES | DROP: read a passage, then count or compute. FRAMES: combine facts from several documents. |
| Following instructions | IF-Eval | "Write 3 paragraphs, no commas." A program checks the format. |
| Open-ended requests | AlpacaEval 2.0, ArenaHard | A free request, like "plan a trip" or "write this program". Another model judges the answer. |
| Code | LiveCodeBench, Codeforces, SWE Verified, Aider-Polyglot | Contest problems with hidden tests, or a real bug to fix in a real repository. |
| Maths | AIME 2024, MATH-500, CNMO 2024 | A competition problem with one exact answer. |
| Chinese | CLUEWSC, C-Eval, C-SimpleQA | Chinese versions of reading, knowledge and facts. |

> [!PAPER] · §3 · page 12
> [![The rest of the Benchmarks paragraph, with LiveCodeBench, Codeforces, AIME 2024, using LLMs as judges and we only feed the final summary to evaluation to avoid the length bias highlighted](/img/papers/deepseek-r1/p7-judges.png)](/img/papers/deepseek-r1/p7-judges.png)
>
> **What it says:** "we also evaluate our models on open-ended generation tasks using LLMs as judges [...] Here, we only feed the final summary to evaluation to avoid the length bias."
>
> **What it means:**
>
> Maths has one right answer, so a program can grade it. "Plan a trip to Kyoto" has no single right answer. AlpacaEval 2.0 and ArenaHard solve this with a referee: a strong model reads two answers and says which one is better. Here the referee is GPT-4-Turbo-1106.
>
> Model referees have a known weakness: they tend to prefer the longer answer, even when it is not better. R1 makes this worse, because its full output contains thousands of tokens of thinking. If the referee saw all of it, R1 could win on length alone. So the authors show the referee only the final summary, the part a user reads after the thinking. The last RL stage (§2.3.4, [Part 5](r1-data-mix-and-the-last-rl-stage.md)) also judged helpfulness on the summary only.

> [!DEFINITION] LLM as a judge, and length bias
> An **LLM judge** is a language model that grades the answers of another model, usually by comparing two answers to the same request. **Length bias** is its habit of preferring the longer answer. AlpacaEval 2.0 reports a "length-controlled" win rate (LC-winrate) that corrects for it.

## Evaluation prompts {§3}

> [!PAPER] · §3 · page 12
> [![The Evaluation Prompts paragraph, with in a zero-shot setting, we slightly modify the prompt to the zero-shot setting and The CoT in few-shot may hurt the performance of DeepSeek-R1 highlighted](/img/papers/deepseek-r1/p7-prompts.png)](/img/papers/deepseek-r1/p7-prompts.png)
>
> **What it says:** "since the original prompts are few-shot, we slightly modify the prompt to the zero-shot setting. The CoT in few-shot may hurt the performance of DeepSeek-R1."
>
> **What it means:**
>
> A **few-shot** prompt shows the model a few solved examples before the real question. A **zero-shot** prompt asks the question with no examples. For older models, a few examples helped a lot: they showed the format and the style of the answer. Many benchmarks were built in that time, so their official prompts are few-shot.
>
> For R1, the authors report that worked examples may hurt. They do not say why. One possible reason: R1 was trained to write long reasoning, and it may copy the short style of the examples. So the authors rewrite those prompts as zero-shot. They come back to this in §5 as a limit, and we test it on the small model there.

> [!PAPER] · §3 · page 12
> [![The rest of the Evaluation Prompts paragraph, with 10 Div.2 contests, expected ratings and percentages of competitors, agentless framework and capped at a maximum of 32,768 tokens highlighted](/img/papers/deepseek-r1/p7-code-setup.png)](/img/papers/deepseek-r1/p7-code-setup.png)
>
> **What it says:** Codeforces uses "problems from 10 Div.2 contests", SWE-Bench Verified uses "the agentless framework", and "DeepSeek-R1 outputs are capped at a maximum of 32,768 tokens for each benchmark."
>
> **What it means:**
>
> Each code benchmark has its own rules. For Codeforces, the model solves the problems of ten past contests, and expert-written tests check its code. From the problems it solves, the authors compute the rating and the percentile it would have earned. Part 1 explained the [percentile](part-1-the-big-idea.md#figure-1) and the [rating](part-1-the-big-idea.md#summary-of-evaluation-results).
>
> SWE-Bench Verified gives the model a real bug in a real Python project. "Agentless" means a fixed pipeline: find the file, write a patch, run the tests. The model does not explore the repository on its own. Aider asks for edits in a "diff" format: the model writes only the changes, not the whole file.
>
> The last sentence matters most for a reasoning model. 32,768 tokens is the budget for thinking plus the answer. An answer that has not finished at that point is cut. The paper does not say how it grades a cut answer. In our own run below, we grade only the text after the thinking.

## Baselines {§3}

> [!PAPER] · §3 · page 12
> [![The Baselines paragraph, with challenging in mainland China and based on official reports highlighted](/img/papers/deepseek-r1/p7-baselines.png)](/img/papers/deepseek-r1/p7-baselines.png)
>
> **What it says:** "Since accessing the OpenAI-o1-1217 API is challenging in mainland China, we report its performance based on official reports."
>
> **What it means:**
>
> Five models stand next to R1: DeepSeek-V3 (the chat model from the same base), Anthropic's Sonnet 3.5, GPT-4o, o1-mini and o1-1217. The authors say that o1-1217 was hard to access from China, so they took its numbers from "official reports".
>
> This has two consequences for Table 4. First, o1-1217 has a "-" where the authors had no reported number. Second, its prompts, sampling and grading may differ from those used for R1. When the two differ by one point, the setups may explain the gap as well as the models.

## Evaluation setup {§3}

> [!PAPER] · §3 · page 12
> [![The Evaluation Setup paragraph, with greedy decoding to evaluate long-output reasoning models results in higher repetition rates and significant variability across different checkpoints, sampling temperature of 0.6 and typically between 4 and 64 highlighted](/img/papers/deepseek-r1/p7-setup.png)](/img/papers/deepseek-r1/p7-setup.png)
>
> **What it says:** "using greedy decoding to evaluate long-output reasoning models results in higher repetition rates and significant variability across different checkpoints. Therefore, we default to pass@k evaluation [...] we use a sampling temperature of 0.6 and a top-p value of 0.95 to generate k responses (typically between 4 and 64, depending on the test set size) for each question."
>
> **What it means:**
>
> A model gives a probability for every possible next token. **Greedy decoding** always takes the most likely one. It is simple and gives the same answer every time. For a reasoning model it has two problems, and the paper names both.
>
> The first is repetition. Greedy decoding has no randomness that could break a cycle, and each repetition makes the next one more likely. Suppose the model writes "Let me check again." and the most likely next words lead back to the same sentence. Then it writes that sentence again, and again, until the token limit cuts it. A long output gives more chances to fall into such a cycle.
>
> The second is variance across checkpoints. Greedy decoding is not random: for a fixed model and question it gives the same answer every time. But it hangs on one path, the most likely token at every step. A small change to the weights can flip one early token and send the whole answer down a different path. So two checkpoints that are about equally good can get quite different greedy scores.
>
> Sampling several answers and averaging them measures something smoother: how often the model is right under temperature 0.6 and top-p 0.95. That number moves less when one token flips.

{{FIG:rk7_fork|In short: greedy decoding follows one path. Two checkpoints that are about equally good can part at one early token, and one gets a 1 where the other gets a 0.}}

> [!DEFINITION] Temperature and top-p
> Two settings for sampling the next token. **Temperature** $$T$$ divides the model's scores (logits) before the softmax. $$T < 1$$ makes the likely tokens more likely, $$T = 1$$ keeps the model's own probabilities, and $$T \to 0$$ is greedy decoding. **Top-p** (nucleus sampling) keeps the smallest set of most likely tokens whose probabilities add up to at least $$p$$, and samples among them. That set is the **nucleus**. With $$p = 0.95$$, the rare tail, which holds at most 5% of the probability, is never picked.
>
> Both are worked by hand in [Part 1](part-1-the-big-idea.md#one-decoding-step-by-hand).

> [!PAPER] · §3 · page 12
> [![The pass@1 formula and the next lines, with correctness of the i-th response and cons@64 highlighted](/img/papers/deepseek-r1/p7-pass1.png)](/img/papers/deepseek-r1/p7-pass1.png)
>
> **What it says:** "$$\text{pass@1} = \frac{1}{k}\sum_{i=1}^{k} p_i$$, where $$p_i$$ denotes the correctness of the i-th response. [...] For AIME 2024, we also report consensus (majority vote) results (Wang et al., 2022) using 64 samples, denoted as cons@64."
>
> **What it means:**
>
> pass@1 asks: if you ask the model once, how likely is a right answer? The paper estimates this by asking $$k$$ times and counting. Each answer gets $$p_i = 1$$ if it is right and $$p_i = 0$$ if it is wrong. The mean of these is the share of right answers. The benchmark score is that share, averaged over all questions.
>
> cons@64 asks a different question: if the model may think 64 times and then vote, is the vote right? [Part 1](part-1-the-big-idea.md) defined majority voting. It needs only the most common answer to be right, not most of the answers.

$$
\text{pass@1} = \frac{1}{k}\sum_{i=1}^{k} p_i
$$

Read it from left to right. $$k$$ is the number of sampled answers to one question. $$p_i$$ is 1 or 0 for the $$i$$-th answer. The sum counts the right answers, and $$\frac{1}{k}$$ turns the count into a share. A tiny example: the model answers one question 8 times and gets $$p = (1, 0, 1, 1, 0, 1, 1, 0)$$. Five are right, so pass@1 is $$5/8 = 0.625$$.

Why is this better than one greedy answer? First, the two measure different things. Greedy accuracy scores one fixed rule: always take the most likely token. Sampled pass@1 scores the chance that one answer, sampled at temperature 0.6 and top-p 0.95, is right. The two numbers need not be equal.

Second, the sampled score can be measured precisely. For one question, one sample can only say 0 or 1; eight samples can say 0.625, and 64 samples can say it more precisely still. The paper picks $$k$$ "depending on the test set size". That fits a small test such as AIME, where each question moves the score a lot.

### Error bars: how far can you trust 79.8?

R1 gets 79.8 on AIME 2024 and o1-1217 gets 79.2. Is R1 better? AIME 2024 has 30 problems. If you had drawn 30 other problems of the same kind, both numbers would be different. An **error bar** says by how much.

Start with one question, asked once. The score is 1 with chance $$p$$ and 0 with chance $$1 - p$$, so its mean is $$p$$. The **variance** is the mean squared distance from that mean. A 1 lies $$1 - p$$ away and comes with chance $$p$$. A 0 lies $$p$$ away and comes with chance $$1 - p$$:

$$
\text{Var} = p\,(1 - p)^2 + (1 - p)\,p^2 = p\,(1 - p)
$$

The last step takes out the common factor $$p(1-p)$$; what is left is $$(1 - p) + p = 1$$. Now take $$n$$ separate questions. Variances of independent scores add up, so the sum has the variance $$n\,p(1-p)$$. The mean is the sum divided by $$n$$. Dividing a number by $$n$$ divides its squared distances by $$n^2$$, so $$p(1-p)/n$$ is left. The square root brings us back to the unit of the score:

$$
\text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}
$$

This is the **standard error**, Equation 2 of [Miller (2024)](https://arxiv.org/abs/2411.00640), a paper about error bars for language models. For many questions, about 95% of such measurements land within 1.96 standard errors of the truth. With only 30 questions, read that range as a rough one.

For R1 on AIME: $$\sqrt{0.798 \times 0.202 / 30} = 0.073$$, or 7.3 points. The 95% range is then about 14 points on each side. This is the careful, widest version: it treats each question as asked once. The next step shows what more samples change.

**Do 64 samples for each question shrink this?** Only in part. There are two kinds of luck: which questions are on the test, and which answers the model happened to write.

Let $$x$$ be the model's true chance on one question. Some questions have a high $$x$$, others a low one. For one question, take the $$k$$ answers as independent draws. The two kinds of variance then add up, and more samples divide only the second:

$$
\text{SE}^2 = \frac{1}{n}\left[\text{Var}(x) + \frac{\text{mean of } x(1 - x)}{k}\right]
$$

This is §3.1 of the same paper, in our notation. $$\text{Var}(x)$$ is how much the questions differ, and $$k$$ is the number of answers to each question. The rule behind it, the law of total variance, says: total spread is the spread between groups plus the mean spread inside a group.

Two extreme models with the same score of 0.8 show the point. Model A has a chance of 0.8 on every question, so $$\text{Var}(x) = 0$$. With $$k = 64$$ its standard error is $$\sqrt{0.8 \times 0.2 / 64 / 30} = 0.009$$, or 0.9 points.

Model B always solves 24 of the questions and never solves the other 6. Then $$x(1-x)$$ is 0 everywhere, and $$\text{Var}(x) = 0.16$$. Its standard error is $$\sqrt{0.16 / 30} = 0.073$$, or 7.3 points, for every $$k$$. Sixty-four samples do not help at all, because the luck is in the questions.

{{SCENE:ds_r7_luck|The chance of each score on an exam of 30 new questions, for two models with a true score of 80%. With one answer to each question, models A and B look the same. With 64 answers, the row of A shrinks to a narrow peak. The row of B does not change, because its luck is in the questions.}}

{{FIG:rk7_two|In short: two models with the same score of 0.8 on 30 questions, 64 answers each. Model A has a chance of 0.8 on every question, and its error is 0.9 points. Model B solves 24 and never solves 6, and its error is 7.3 points.}}

With $$k = 1$$ the two parts always add up to $$p(1-p)$$, for any mix of questions. More samples can only lower that. So $$\sqrt{p(1-p)/n}$$ is the largest the error can be for a model whose true score is $$p$$. We do not know $$p$$, so we put the measured score in its place. The result is a careful estimate, not a strict limit. The paper gives no error bars.

For the difference between two scores, square the two errors, add them, and take the root:

$$
\text{SE}_{A - B} = \sqrt{\text{SE}_A^2 + \text{SE}_B^2}
$$

This is §4.1 of the same paper. It holds for two independent measurements, by the same rule that variances add up. Models that sit the same exam usually find the same questions hard, and then the true error of the difference is smaller. If they failed on different questions, it would be a little larger. Only the scores of each question could tell, and the paper does not print them.

| AIME 2024 | gap in points | estimated standard error, if independent | gap / error |
|---|---|---|---|
| R1 against o1-1217 | 0.6 | 10.4 | 0.06 |
| R1 against DeepSeek-V3 | 40.6 | 11.5 | 3.5 |

So these scores do not show that R1 is better than o1-1217, or worse. They also do not prove that the two are equal: a real gap of several points could hide here. The paper says "on par". The jump from V3 to R1 is 3.5 estimated standard errors, if the two measurements were independent. The true errors need the score of each question.

### Greedy against sampling, on the 1.5B model

The paper's claim about greedy decoding is easy to test on the small model. We took the first 8 problems of MATH-500 that have no drawing. For each one, the released DeepSeek-R1-Distill-Qwen-1.5B wrote one greedy answer and 4 sampled answers at $$T = 0.6$$ and top-p 0.95, as in the paper. The prompt is the one the model card recommends. It is the problem, then "Please reason step by step, and put your final answer within \boxed{}". The run used a Mac (mps, bfloat16) and a limit of 2,048 new tokens per answer, not the paper's 32,768.

One setting came from the library. We did not set top-k, so Transformers used its default: keep the 50 most likely tokens, then apply top-p.

The only difference between the two modes is one line:

```python
    kw = dict(do_sample=True, temperature=TEMP, top_p=TOP_P) if sample else dict(do_sample=False, temperature=None, top_p=None)
```

math-verify grades only the text after `</think>`, the summary. By its own rules it picks one result there, a boxed one first, and compares it with the right answer. An answer that never closes its thinking has no summary and counts as wrong. In this run, every summary that the limit cut scored 0, and every accepted summary held a right box.

We measure repetition three ways. The repeated 4-gram rate is the share of 4-token windows that already appeared earlier in the same answer. A loop is a tail of 512 tokens that repeats with a fixed period. The last measure is the longest block of tokens that an answer writes twice.

```python
def rep_rate(ids, n=4):
    """Repeated n-gram rate: share of the n-token windows that already appeared earlier in the same answer."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def loop_period(ids, tail=512, need=0.95):
    """Smallest p <= 256 such that the last `tail` tokens repeat with period p (95% of positions agree)."""
    t = ids[-tail:]
    if len(t) < tail:
        return None
    for p in range(1, 257):
        same = sum(t[i] == t[i - p] for i in range(p, len(t))) / (len(t) - p)
        if same >= need:
            return p
    return None
```

The output, with the few-shot rows left for [§5](r1-failed-ideas-and-limits.md#conclusion-limitations-and-future-work). The lines on pass@2, pass@4 and cons@4 use formulas of the [next page](r1-pass-at-k-voting-and-table-4.md). In the rows for one problem, "tokens" is the length of the first answer only; the other columns use all its answers:

```text
model deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B, device mps, bfloat16
8 MATH-500 problems (the first 8 without a drawing), max_new_tokens 2048
greedy: 1 answer each; sampling: 4 answers each at T=0.6, top-p=0.95, top-k=50 (the default of the library)

== greedy
  problem              lvl  gold            tokens  hit-limit  rep4   tail-rep4  loop  correct
  test/precalculus/807   2  \left( 3, \f...   850    0/1      0.13   0.11       0/1   1/1
  test/intermediate_al   5  p - q            2048    1/1      0.43   0.28       0/1   0/1
  test/algebra/2584.js   3  \frac{14}{3}     1444    0/1      0.32   0.35       0/1   1/1
  test/number_theory/5   3  9                1874    0/1      0.23   0.11       0/1   1/1
  test/prealgebra/1622   2  42                891    0/1      0.22   0.16       0/1   1/1
  test/number_theory/5   3  27               2048    1/1      0.34   0.18       0/1   0/1
  test/precalculus/927   4  90^\circ         2048    1/1      0.35   0.15       0/1   0/1
  test/algebra/2036.js   3  3\sqrt{13}       1059    0/1      0.15   0.14       0/1   1/1
  total: 8 answers, correct 5/8 = 0.625, hit the 2048-token limit 3/8, loop at the end 0/8, mean tokens 1533
  mean repeated 4-gram rate 0.272, in the last 512 tokens 0.183; correct among finished answers 5/5

== sample
  problem              lvl  gold            tokens  hit-limit  rep4   tail-rep4  loop  correct
  test/precalculus/807   2  \left( 3, \f...   869    0/4      0.15   0.12       0/4   4/4
  test/intermediate_al   5  p - q            2048    4/4      0.42   0.33       0/4   0/4
  test/algebra/2584.js   3  \frac{14}{3}     1635    1/4      0.33   0.28       0/4   3/4
  test/number_theory/5   3  9                1639    0/4      0.21   0.16       0/4   4/4
  test/prealgebra/1622   2  42                914    0/4      0.25   0.19       0/4   4/4
  test/number_theory/5   3  27               2048    4/4      0.30   0.17       0/4   0/4
  test/precalculus/927   4  90^\circ         2048    2/4      0.26   0.15       0/4   2/4
  test/algebra/2036.js   3  3\sqrt{13}       1841    0/4      0.17   0.14       0/4   4/4
  total: 32 answers, correct 21/32 = 0.656, hit the 2048-token limit 11/32, loop at the end 0/32, mean tokens 1608
  mean repeated 4-gram rate 0.261, in the last 512 tokens 0.192; correct among finished answers 21/21

== sampled answers: pass@1, pass@k (unbiased, n = 4) and cons@4 (fraction credit on ties)
  sample   pass@1 0.656  pass@2 0.729  pass@4 0.750  cons@4 0.750
  fewshot  pass@1 0.469  pass@2 0.583  pass@4 0.625  cons@4 0.625
  greedy   accuracy 0.625 (one answer per problem)

== longest block of tokens written twice in one answer
  greedy   mean   29.4 tokens, max   52, answers with a block of 50+ tokens repeated: 1/8
  sample   mean   23.9 tokens, max   48, answers with a block of 50+ tokens repeated: 0/32
  fewshot  mean   22.7 tokens, max   52, answers with a block of 50+ tokens repeated: 1/32
  greedy, problem test/precalculus/927.json: a block of 52 tokens at token 811 comes again at token 912:
  | - \(12 \times \frac{1}{6} = 2\)
  | - \(12 \times (-1) = -12\)
  | - \(12 \times (-\frac{1}{4}) = -3\)
```

{{FIG:p7_greedy|Our run on 8 MATH-500 problems with a 2,048-token limit. Greedy and zero-shot sampling score about the same, and every wrong answer was one cut by the limit. The few-shot prompt is tested where the paper comes to it, in §5.}}

The honest result first: **our run is too small to confirm the repetition the paper describes.** No greedy answer ended in a loop. The repeated 4-gram rate is 0.272 for greedy and 0.261 for sampling. In the last 512 tokens the order turns round: 0.183 against 0.192.

The longest block written twice is 52 tokens, and it is not a loop. The model recomputes a short list of products while it checks its work.

Our test is small. The paper's claim is about outputs of up to 32,768 tokens from a far larger model. The paper also does not say how it measures repetition. We cannot know what our answers would do after 2,048 tokens.

What we did see is the cut itself. Greedy hit the limit on 3 of 8 problems, sampling on 11 of 32 answers. Every answer that finished was right: 5 of 5 for greedy, 21 of 21 for sampling. So every wrong answer here is an unfinished one.

Some of these had the result already. Of the 14 cut answers, 3 hold the right answer in a box inside the thinking, but the cut came before the summary gave it. Our grader does not read the thinking. We cannot say how many of the others would have ended right with more tokens.

Twenty-one of 21 does not mean "always right". Take 21 independent tries with a chance of 86.7% each. All of them succeed about once in 20 times, because $$0.867^{21} = 0.05$$. Our 21 answers are not independent tries of that kind: they come from only six problems, and answers to one problem share its difficulty.

We had only one checkpoint, so we could not test the claim about checkpoints. But we did see how coarse a greedy score is. On the problem with gold answer $$90^\circ$$, greedy gives 0, but 2 of 4 samples are right, so pass@1 for that problem is 0.5. On the $$\frac{14}{3}$$ problem, greedy gives 1 and sampling gives 3 of 4. Greedy decoding gives one answer, which scores 0 or 1. Sampling estimates the share of answers that are right.

Over 8 problems, greedy scores 0.625 and the sampled pass@1 is 0.656. Compare the two problem by problem, sampling minus greedy. The gaps are $$-0.25$$ on one problem, $$0.5$$ on another, and 0 on the other six.

Their mean is $$0.25/8 = 0.031$$, or 3.1 points. For the error, take the sample standard deviation of the eight gaps. Their squared distances from the mean add up to 0.3047. Divide by $$8 - 1 = 7$$ and take the root: 0.209. Divide that by $$\sqrt{8}$$, and you get 0.074, or 7.4 points. The gap is smaller than its error, so this run cannot say which mode scores better.

> [!TAKEAWAYS]
> - **Scores depend on the setup.** R1 is scored mostly zero-shot (DROP stays 3-shot), with up to 32,768 tokens. The default is 4 to 64 sampled answers at temperature 0.6 and top-p 0.95. An LLM judge sees only the final summary.
> - **pass@1 is the share of right answers**, averaged over the questions. It estimates the chance that one sampled answer is right.
> - **A score has an error bar.** With $$n$$ independent questions, a careful estimate of the standard error is $$\sqrt{p(1-p)/n}$$. For R1 on the 30 problems of AIME that is 7.3 points.
> - **More samples remove only one kind of luck.** They cannot remove the luck of which questions are on the test.
> - **AIME cannot separate R1 and o1-1217.** The published scores differ by 0.6 points. They prove neither that one model is better nor that the two are equal. The gap of 40.6 points between R1 and V3 is 3.5 estimated standard errors, if the two measurements were independent.
> - **Our small run settles nothing about greedy decoding.** On 8 problems with 2,048 tokens, greedy scored 0.625 and sampling 0.656. No answer ended in a loop, and every wrong answer was cut by the token limit.

**Next:** [Pass@k, majority vote and Table 4](r1-pass-at-k-voting-and-table-4.md): what many tries and a vote are worth, and then R1's full results.

<!--PAGE
slug: r1-pass-at-k-voting-and-table-4
title: "Pass@k, Majority Vote, and Table 4"
description: "What many tries and a vote are worth, with each formula derived. Then R1's full results: where it wins, where it loses, and how to read a rating."
covers: "§3, §3.1, Table 4"
-->

[The page before](part-7-results-failures-and-limits.md) explained pass@1, the share of right answers, and its error bar. This page takes the two scores that use many answers at once: "is any of them right?" and "is the most common one right?". Then it reads Table 4, the main results of the paper.

## Many answers to one question {§3}

### pass@k, the general form

The paper reports only pass@1, but it cites pass@k from Chen et al. (2021). With $$k$$ tries, how likely is at least one right answer? That chance is pass@k. This is the natural score for code, where you can run the tests and keep any answer that passes.

> [!PAPER] Chen et al. (2021), Evaluating Large Language Models Trained on Code · §2.1 · page 3
> [![The pass@k definition in Chen et al. 2021, with count the number of correct, unbiased estimator and it is biased highlighted, and Equation 1](/img/papers/deepseek-r1/p7-chen.png)](/img/papers/deepseek-r1/p7-chen.png)
>
> **What it says:** "we generate $$n \ge k$$ samples per task [...] count the number of correct samples $$c \le n$$ which pass unit tests, and calculate the unbiased estimator" $$\text{pass@}k := \mathbb{E}_{\text{Problems}}\left[1 - \binom{n-c}{k} / \binom{n}{k}\right]$$. The shortcut $$1 - (1 - \hat{p})^k$$ "is biased".
>
> **What it means:**
>
> The direct way to measure pass@10 is to take 10 samples and check if any is right. That one check is again a coin flip, so the score jumps around. Chen et al. take more samples than they need, say $$n = 200$$, and ask a smarter question.
>
> Among the 200 samples, $$c$$ are right. Imagine you pick $$k$$ of the 200 at random. What is the chance that every one you picked is wrong? Count the ways to pick $$k$$ from the $$n - c$$ wrong ones. Divide by the ways to pick $$k$$ from all $$n$$.
>
> One minus that is the chance of at least one right answer. The formula averages over every possible pick at once, so it uses all 200 samples and has far less noise.
>
> The tempting shortcut is to estimate the chance of a right answer as $$\hat{p} = c/n$$, then compute $$1 - (1 - \hat{p})^k$$. The paper warns that this is biased: on average it does not give the true pass@k. We check that with a simulation below.

> [!DEFINITION] pass@k
> The chance that at least one of $$k$$ answers to a question is right. The benchmark score averages it over all questions. pass@1 is the special case $$k = 1$$: the chance that a single answer is right. More tries never lower the score, so pass@k grows with $$k$$.

$$
\widehat{\text{pass@}k} = 1 - \frac{\binom{n-c}{k}}{\binom{n}{k}}
$$

Read it for one question. The hat means "an estimate": the true pass@k is about new answers, and we only have the ones we drew. $$n$$ is the number of samples we drew, $$c$$ how many of them are right, and $$k$$ the number of tries we allow. $$\binom{n}{k}$$, read "n choose k", is the number of ways to pick $$k$$ items from $$n$$. The fraction is the share of picks that hold only wrong answers.

The score of a benchmark is the mean of this over all questions.

A tiny example you can check by hand: $$n = 5$$ samples, $$c = 2$$ right, $$k = 2$$ tries. Call the right samples A and B and the wrong ones x, y and z. There are $$\binom{5}{2} = 10$$ pairs. The pairs with no right sample are x-y, x-z and y-z: $$\binom{3}{2} = 3$$ of them. So the estimate of pass@2 is $$1 - 3/10 = 0.7$$. Seven of the ten pairs hold a right answer.

Watch the count go through all picks:

{{SCENE:ds_r7_picks|Five answers, two right (green) and three wrong (pink). The scene lifts every possible pick of k answers, one after another, and puts it on a pile. For k = 1, 2 of 5 picks hold a right answer. For k = 2 it is 7 of 10, and for k = 3 it is 9 of 10. That share is the estimate of pass@k.}}

{{FIG:sk7_pairs|In short: 5 answers, 2 of them right, give 10 possible pairs. Only 3 pairs hold no right answer, so 7 of 10 do, and the estimate of pass@2 is 0.7.}}

With $$k = 1$$ the formula becomes $$1 - \frac{n-c}{n} = \frac{c}{n}$$, the share of right samples. That is exactly the paper's pass@1. So the paper's formula is the $$k = 1$$ case of Chen et al.'s.

**Why it is unbiased.** "Unbiased" means: right on average, over many repeats of the measurement. Let $$q$$ be the true chance that one sample is right.

Take one fixed pick of $$k$$ samples, each drawn independently. All of them are wrong with chance $$(1 - q)^k$$. That is true for every pick, so it is also true for the mean over all picks. That mean is the fraction in the formula. So on average the formula gives $$1 - (1 - q)^k$$, the true pass@k.

**Why the shortcut is biased.** The shortcut puts the measured share $$\hat{p} = c/n$$ into $$1 - (1 - \hat{p})^k$$. That curve is bent: it rises fast at first and then goes flat. A measured share that is too low by luck costs more than a share that is too high wins back. So the average comes out too low.

Check it with $$n = 2$$, $$k = 2$$ and $$q = 0.5$$. The true pass@2 is $$1 - 0.5^2 = 0.75$$. The count $$c$$ is 0, 1 or 2 with chances 0.25, 0.5 and 0.25. The shortcut gives 0, 0.75 and 1, on average $$0.375 + 0.25 = 0.625$$. The unbiased formula gives 0, 1 and 1, on average $$0.5 + 0.25 = 0.75$$. (With independent answers and a known $$q$$, $$1 - (1-q)^k$$ itself is right: [the maths page](/writings/deepseek-the-maths-of-the-grpo-objective#rung-15-passk-and-majority-voting) uses it so.)

The binomials get huge fast. $$\binom{200}{100}$$ has 59 digits. Chen et al. avoid them with a product. To find it, turn the question round. The $$k$$ picks are fixed, and we place the $$c$$ right samples one after another on the $$n$$ places. All picks are wrong if every right sample misses the $$k$$ picked places.

The first right sample has $$n$$ places to go, and $$k$$ of them are picked, so it misses with chance $$1 - k/n$$. The second has $$n - 1$$ places left, and all $$k$$ picked ones are still free, so it misses with chance $$1 - k/(n-1)$$. The last of the $$c$$ samples has $$n - c + 1$$ places left. Multiply the $$c$$ chances:

$$
\frac{\binom{n-c}{k}}{\binom{n}{k}} = \prod_{i=n-c+1}^{n} \left(1 - \frac{k}{i}\right)
$$

The product has $$c$$ factors, one per right sample. As long as at least $$k$$ samples are wrong, each factor is a number between 0 and 1. (With fewer than $$k$$ wrong samples, every pick holds a right one, and the estimate of pass@k is 1.) No big numbers appear. For the tiny example, $$n = 5$$ and $$c = 2$$ give the factors $$i = 4$$ and $$i = 5$$: $$(1 - 2/4)(1 - 2/5) = 0.5 \times 0.6 = 0.3$$. One minus 0.3 is 0.7 again.

### pass@k in code

**Method 1: our own estimator, the product form.** One loop over the $$c$$ factors.

```python
def pass_at_k_product(n, c, k):
    """Method 1, our own. n samples, c correct, budget k.
    P(all k picks wrong) = C(n-c, k) / C(n, k) = prod_{i=n-c+1}^{n} (1 - k/i)  (no big numbers)."""
    if n - c < k:                               # fewer than k wrong answers: every k-subset holds a correct one
        return 1.0
    all_wrong = 1.0
    for i in range(n - c + 1, n + 1):           # c factors, one per correct sample
        all_wrong *= 1 - k / i
    return 1 - all_wrong
```

The first test handles a corner case. If there are fewer than $$k$$ wrong samples, you cannot pick $$k$$ wrong ones, so the estimate is 1. Then the loop multiplies the $$c$$ factors $$(1 - k/i)$$, which is the chance that all $$k$$ picks are wrong.

**Method 2: the formula as written, with exact integers**, and the numpy one-liner that Chen et al. print in their Figure 3. A brute-force check lists every subset.

```python
import itertools
import math
import numpy as np


def pass_at_k_comb(n, c, k):
    """Method 2a: the formula as written, with exact integers from math.comb."""
    return 1 - math.comb(n - c, k) / math.comb(n, k)   # math.comb(a, b) = 0 when b > a


def pass_at_k_numpy(n, c, k):
    """Method 2b: the numpy script of Chen et al., Figure 3."""
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def pass_at_k_brute(n, c, k):
    """Check: list every way to pick k of the n samples and count the picks that hold a correct one."""
    samples = [1] * c + [0] * (n - c)
    picks = list(itertools.combinations(range(n), k))
    good = sum(any(samples[j] for j in pick) for pick in picks)
    return good / len(picks), good, len(picks)
```

> [!PAPER] Chen et al. (2021), Evaluating Large Language Models Trained on Code · Figure 3 · page 3
> [![The numpy function pass_at_k from Figure 3 of Chen et al. 2021, with the line if n minus c is less than k return 1.0 and unbiased estimate of pass@k highlighted](/img/papers/deepseek-r1/p7-chen-code.png)](/img/papers/deepseek-r1/p7-chen-code.png)
>
> **What it says:** "A numerically stable script for calculating an unbiased estimate of pass@k."
>
> **What it means:**
>
> This is the same product as our Method 1, written in one line of numpy. `np.arange(n - c + 1, n + 1)` makes the $$c$$ values of $$i$$, `1.0 - k / ...` makes the factors, and `np.prod` multiplies them. "Numerically stable" means that no step makes a number so large or so small that the computer loses its digits.

We ran the three formulas on every $$n$$ up to 40, every $$c$$ and every $$k$$, and the brute force up to $$n = 10$$:

```text
== 2. the unbiased pass@k estimator (Chen et al. 2021)
worked example: n=5 samples, c=2 correct, k=2
  all 10 pairs listed, 7 hold a correct answer  ->  7/10 = 0.700
  formula 1 - C(3,2)/C(5,2) = 1 - 3/10 = 0.700
  product 1 - (1-2/4)(1-2/5) = 1 - 0.50*0.60 = 0.700
all n <= 40, every c and k: max |product - comb| or |product - numpy| = 2.2e-16 (brute force for n <= 10)
Chen et al. use n=200: C(200,100) has 59 digits; pass@100 with c=3: comb 0.876884, product 0.876884

n = 16 samples per question, c correct: pass@k
   c | pass@1   pass@2   pass@4   pass@8   pass@16 
   0 |    0.000    0.000    0.000    0.000    0.000
   1 |    0.062    0.125    0.250    0.500    1.000
   2 |    0.125    0.242    0.450    0.767    1.000
   4 |    0.250    0.450    0.728    0.962    1.000
   8 |    0.500    0.767    0.962    1.000    1.000
  12 |    0.750    0.950    0.999    1.000    1.000
  16 |    1.000    1.000    1.000    1.000    1.000

== 3. the shortcut 1 - (1 - c/n)^k is biased: simulation
true success rate per sample q = 0.1, n = 16, k = 8, 200,000 simulated questions
  true pass@8 = 1 - (1-q)^8 = 0.5695
  mean of unbiased estimator     = 0.5685
  mean of 1 - (1 - c/n)^k        = 0.4898

== 4. cons@k: majority vote over k sampled answers
  plurality right        pass@1 0.500  cons (tie=fraction) 1.00  cons (tie=first) 1   own == lib: True
  plurality wrong        pass@1 0.250  cons (tie=fraction) 0.00  cons (tie=first) 0   own == lib: True
  right but only 3 of 8  pass@1 0.375  cons (tie=fraction) 1.00  cons (tie=first) 1   own == lib: True
  tie 2-2                pass@1 0.500  cons (tie=fraction) 0.50  cons (tie=first) 1   own == lib: True
  tie 2-2, wrong first   pass@1 0.500  cons (tie=fraction) 0.50  cons (tie=first) 0   own == lib: True
  unfinished answers     pass@1 0.250  cons (tie=fraction) 1.00  cons (tie=first) 1   own == lib: True
```

The ten pairs of the tiny example give 0.700 by listing, by the formula and by the product. Over all the cases, the methods differ by at most $$2.2 \cdot 10^{-16}$$, the rounding error of a float. The table is the useful part. With 16 samples of which only 2 are right, the estimate of pass@1 is 0.125, but that of pass@8 is already 0.767.

One warning about its edge. At $$k = n$$, a single right sample gives an estimate of 1, which says little about new answers. If the true chance is 1 in 16, then 8 new tries succeed with chance $$1 - (15/16)^8 = 0.403$$.

{{FIG:p7_passk|pass@k from our estimator, for 16 samples of which c are right. One right sample in 16 already gives an estimate of 0.5 for pass@8. Each curve is an estimate from the samples drawn, so its right end says little about new answers.}}

The third block of the output tests the shortcut. The simulation gives each of 200,000 questions a true success rate of 0.1 per sample, draws 16 samples, and estimates pass@8. The true pass@8 is $$1 - 0.9^8 = 0.5695$$. Our estimator averages 0.5685, close to the truth. The shortcut $$1 - (1 - c/n)^k$$ averages 0.4898, far below. This is the bias Chen et al. warn about.

The last block is about majority voting, the next topic.

### The majority vote {§3}

The vote comes from [Wang et al. (2022)](https://arxiv.org/abs/2203.11171), who call it self-consistency (their §2). Give each answer one vote, and take the answer with the most votes:

$$
\hat{a} = \arg\max_{a} \sum_{i=1}^{k} \mathbf{1}(a_i = a)
$$

$$a_i$$ is the final answer of sample $$i$$. The sign $$\mathbf{1}(\cdot)$$ is 1 if the statement in the brackets is true and 0 if not. So the sum counts how often the answer $$a$$ came up. $$\arg\max$$ means "the $$a$$ that makes this largest". cons@k is 1 for a question if $$\hat{a}$$ is the right answer, and 0 if not.

The paper does not say how it breaks a tie, so we wrote two rules. "Fraction" gives half a point when the right answer ties with one wrong answer. "First" lets the answer seen first win.

```python
def cons_at_k_own(answers, gold, ties='fraction'):
    """Method 1, our own. answers: k final answers (None = no answer). Count each answer, take the most frequent.
    ties='fraction': a tie between t answers gives 1/t credit if gold is among them; 'first': the earliest wins."""
    counts, first_seen = {}, {}
    for i, a in enumerate(answers):
        if a is None:
            continue                            # an answer with no result does not vote
        counts[a] = counts.get(a, 0) + 1
        first_seen.setdefault(a, i)
    if not counts:
        return 0.0
    top = max(counts.values())
    winners = [a for a in counts if counts[a] == top]
    if ties == 'first':
        return float(min(winners, key=lambda a: first_seen[a]) == gold)
    return (gold in winners) / len(winners)
```

Method 2 does the same with `collections.Counter(votes).most_common(1)` for the "first" rule, and `numpy.unique(..., return_counts=True)` for the "fraction" rule. The two methods agreed on all six cases.

The code compares strings. Real maths answers need one more step first: $$90$$ and $$90^\circ$$ are the same answer here. So in our real runs, math-verify first puts equal answers into one group, and the groups get the votes. Each answer has at most one vote, for the one result that math-verify picks after `</think>`. A cut answer can vote too. Five cut few-shot answers voted with a number or expression from a half-written summary, and this did not change cons@4.

The third case in the output shows the reason cons@64 can beat pass@1 by a lot. The right answer "12" appears in only 3 of 8 samples, so pass@1 is 0.375. But the wrong answers are all different, so "12" still wins the vote and cons@8 is 1.

**When does a vote help?** Say every answer $$a$$ comes up with a fixed chance. Say also that the answers are drawn independently, and that one answer is the most likely. As $$k$$ grows, the share of votes for each answer settles at its own chance. So a long enough vote almost surely finds the most likely answer. If that is the right one, the vote goes to 1; if a wrong answer is more likely, the vote goes to 0.

One case by hand: 0.4 for the right answer, 0.6 for one wrong answer, and $$k = 8$$. The right answer wins with 5 or more votes, which has the chance 0.174. It ties with 4 votes, chance 0.232, and a tie counts half. So the vote is right with chance $$0.174 + 0.116 = 0.290$$. We added up the other cases in the same way, over all possible vote counts:

| chance of one right answer | wrong answers | k = 1 | k = 8 | k = 64 |
|---|---|---|---|---|
| 0.4 | three, 0.2 each | 0.400 | 0.580 | 0.957 |
| 0.3 | ten, 0.07 each | 0.300 | 0.573 | 0.996 |
| 0.4 | one, 0.6 | 0.400 | 0.290 | 0.054 |

{{FIG:rk7_vote|In short: a model is right 40% of the time. If its wrong answers spread evenly over three values, a vote of 64 is right 95.7% of the time. If they all agree on one wrong value, the vote is right only 5.4% of the time.}}

The same pass@1 of 0.4 can become 0.957 or 0.054. Three wrong values are not enough by themselves. With chances of 0.5, 0.05 and 0.05, a vote of 64 is right only 19.9% of the time. So cons@64 measures something that pass@1 does not see: is one mistake more common than the right answer? This matters for a user too. A vote costs 64 answers, and it can make a common mistake look certain.

In version 1 of the paper, R1-Zero went from 71.0 pass@1 to 86.7 cons@64 on AIME ([Part 4](part-4-r1-zero-and-the-aha-moment.md)). The later version gives 77.9 and the same 86.7. So on many problems the right answer was the most common one. The paper does not show the wrong answers, so we cannot say how much they scattered.

<figure><img src="/img/papers/deepseek-r1/r1_part7_passk-run.png" alt="Terminal output of r1_part7_passk.py: pass@1 of eight answers, the worked pass@k example, the agreement check, the table for 16 samples, the bias simulation and six majority-vote cases" loading="lazy" /><figcaption>The output of r1_part7_passk.py, as it ran for this article.</figcaption></figure>

## DeepSeek-R1 evaluation {§3.1}

> [!PAPER] · Table 4 · page 13
> [![Table 4 of the paper: English, code, maths and Chinese benchmarks for Anthropic's Sonnet 3.5, GPT-4o, DeepSeek-V3, o1-mini, o1-1217 and DeepSeek-R1, with IF-Eval, SimpleQA, Aider-Polyglot and C-SimpleQA highlighted](/img/papers/deepseek-r1/p7-table4.png)](/img/papers/deepseek-r1/p7-table4.png)
>
> **What it says:** "Comparison between DeepSeek-R1 and other representative models." Bold marks the best score in each row.
>
> **What it means:**
>
> Read the table one column pair at a time. R1 against V3 is the cleanest comparison, because both come from the same base model, DeepSeek-V3-Base, and both have 37B active of 671B total parameters. So the gaps come mostly from post-training: R1's long reasoning RL against V3's shorter chat training, which had some RL too. It is not a perfect experiment, because other steps and settings may differ as well.
>
> R1 against o1-1217 is the headline comparison, but it is less clean. Many o1-1217 cells are "-", and its numbers come from official reports, not from the authors' runs. On the rows from 0 to 100 that both have, R1 is within about four points of o1-1217, except on SimpleQA and Aider.
>
> The four highlighted rows are where R1 loses to a model it should beat. They teach the most, so we read them below with the paragraphs that explain them.

{{FIG:p7_table4|Table 4 of the paper as a dot chart, by group. Each row joins the lowest and highest of the three scores. R1 (blue) is far right of V3 (green) on maths and competition code, and close to o1-1217 (orange) where both are reported. Bold names are the rows where R1 is behind.}}

The dot chart shows the pattern at a glance. The longest lines are in maths and code. AIME goes from 39.2 for V3 to 79.8 for R1, and CNMO from 43.2 to 78.8. The Codeforces percentile goes from 58.7 to 96.3.

These are the kinds of tasks that reasoning RL trained on, with rewards a program can check. The rows about facts move less: MMLU goes from 88.5 to 90.8, and SimpleQA from 24.9 to 30.1. Knowledge tests that also need steps move more: MMLU-Pro from 75.9 to 84.0, and GPQA Diamond from 59.1 to 71.5.

> [!PAPER] · §3.1 · page 13
> [![The paragraph after Table 4, with enhanced accuracy in STEM-related questions, excels on FRAMES, its tendency to refuse answering certain queries after safety RL and accuracy of over 70% highlighted](/img/papers/deepseek-r1/p7-knowledge.png)](/img/papers/deepseek-r1/p7-knowledge.png)
>
> **What it says:** the gains on MMLU, MMLU-Pro and GPQA Diamond come from "enhanced accuracy in STEM-related questions". On Chinese SimpleQA, R1 is worse than V3 "primarily due to its tendency to refuse answering certain queries after safety RL. Without safety RL, DeepSeek-R1 could achieve an accuracy of over 70%."
>
> **What it means:**
>
> Knowledge tests mix subjects. A history question needs a fact; a physics question needs a fact and a few steps of computation. The authors say that most of the gain comes from STEM questions: science, technology, engineering and maths. That fits the training, which had many such tasks. But these scores cannot separate better steps from better facts.
>
> SimpleQA tests facts alone, and here R1 (30.1) beats V3 (24.9) but stays far below o1-1217 (47.0). Reasoning cannot invent a fact the model never stored. The paper does not explain the gap to o1-1217.
>
> C-SimpleQA is the odd one: R1 gets 63.7 and V3 gets 68.0. The reason is not knowledge but refusals. The last RL stage ([Part 5](r1-data-mix-and-the-last-rl-stage.md)) trained R1 to be harmless, and it learned to refuse some questions. A refusal scores zero on a fact test. The authors say that without safety RL the score would pass 70. This is a common trade: safety training costs some points on benchmarks that never needed safety.

> [!PAPER] · §3.1 · pages 13-14
> [![The IF-Eval and open-ended paragraph, with instruction-following data during the final stages, generalization benefits of large-scale and average of 689 tokens on ArenaHard and 2,218 characters on AlpacaEval 2.0 highlighted](/img/papers/deepseek-r1/p7-ifeval.png)](/img/papers/deepseek-r1/p7-ifeval.png)
>
> **What it says:** "DeepSeek-R1 also delivers impressive results on IF-Eval [...] the summary lengths generated by DeepSeek-R1 are concise, with an average of 689 tokens on ArenaHard and 2,218 characters on AlpacaEval 2.0. This indicates that DeepSeek-R1 avoids introducing length bias during GPT-based evaluations".
>
> **What it means:**
>
> Read the text next to the table. The text calls IF-Eval "impressive", but Table 4 gives R1 83.3, below V3 (86.1) and Sonnet 3.5 (86.5). So R1 is good at following format rules, but it is not the best in the table. The text credits the instruction-following data added in the last SFT and RL stages. In the Nature version, R1-Zero, which never saw such data, scored only 46.6 on IF-Eval.
>
> The open-ended rows are R1's biggest surprise. AlpacaEval 2.0 jumps from 70.0 for V3 to 87.6, and ArenaHard from 85.5 to 92.3. These are open requests: writing and questions, but ArenaHard also has maths and programming. The authors read it as a sign that large-scale RL helps beyond the tasks it trained on.
>
> Then they answer the obvious doubt: did R1 win by writing longer? The judge saw only the summary, and those summaries are short: 689 tokens on average on ArenaHard, 2,218 characters on AlpacaEval 2.0. The paper does not give the lengths of the other models, so this is evidence against length bias, not proof.

AlpacaEval 2.0 also takes the length out by calculation. [Dubois et al. (2024)](https://arxiv.org/abs/2404.04475) fit the judge's choices with their Equation 1. We leave out its third part, the difficulty of each request:

$$
P(\text{win}) = \text{logistic}\Big( \theta + \phi \, \tanh(\ell) \Big), \qquad \text{logistic}(u) = \frac{1}{1 + e^{-u}}
$$

$$\theta$$ says how much better the model is than the fixed reference model. $$\ell$$ is how much longer its answer is, in units of the usual spread. $$\phi$$ is how much the judge likes length. The tanh lets very long answers stop counting: it never passes 1. The logistic function turns any number into a chance between 0 and 1.

The form is a choice. It has two good properties: a model against itself gets exactly 0.5, and swapping the two models turns $$P$$ into $$1 - P$$.

After the fit, they set $$\ell = 0$$ and read off the win rate that is left. Take $$\theta = 0.5$$, $$\phi = 1$$ and $$\ell = 1$$. The judge picks the model with chance $$\text{logistic}(1.262) = 0.779$$. Without the length it is $$\text{logistic}(0.5) = 0.622$$. The fit gives the other 0.157 to length. The benchmark then averages this win rate over all its requests.

> [!PAPER] · §3.1 · page 14
> [![The maths and code paragraph, with outperforms DeepSeek-R1 on Aider but achieves comparable performance on SWE Verified and related RL training data currently remains very limited highlighted](/img/papers/deepseek-r1/p7-math-code.png)](/img/papers/deepseek-r1/p7-math-code.png)
>
> **What it says:** "On engineering-oriented coding tasks, OpenAI-o1-1217 outperforms DeepSeek-R1 on Aider but achieves comparable performance on SWE Verified. We believe the engineering performance of DeepSeek-R1 will improve in the next version, as the amount of related RL training data currently remains very limited."
>
> **What it means:**
>
> The code rows split in two. Contest code (LiveCodeBench, Codeforces) is short programs for puzzle-like problems with hidden tests. That is close to maths, and R1 is at o1's level: 65.9 against 63.4 on LiveCodeBench. Engineering code is different. SWE Verified asks for a fix in a real project, and Aider asks for edits to files of small exercises. There R1 gets 49.2 on SWE Verified, only 7.2 points above V3, and 53.3 on Aider against o1-1217's 61.7.
>
> The reason is the cost of a reward. A contest answer is checked in seconds. A repository patch needs a working copy of the project and its tests, which is much slower. RL needs millions of such checks, so the authors trained very little on this kind of task. §5 lists it as a limit.

The Codeforces rows show a second effect: a rating and a percentile measure the same skill on different scales. R1's rating is 2,029 and o1-1217's is 2,061, a gap of 32 points. Their percentiles are 96.3 and 96.6, a gap of only 0.3. V3's rating of 1,134 gives 58.7. Few human players have high ratings, so near the top a large step in rating moves the percentile only a little. Compare ratings when two strong models are close; the percentile hides their gap.

**What a rating gap means.** Ratings of this kind go back to chess, to Arpad Elo. The idea behind them: every player has a hidden strength $$s$$, and A beats B with chance $$s_A / (s_A + s_B)$$. A player twice as strong wins two games of three. This is the Bradley-Terry model, Equation 2 of the [Chatbot Arena paper](https://arxiv.org/abs/2403.04132), which writes the strength as $$e^{\xi}$$.

Strengths differ by huge factors, so chess uses a logarithm: $$s = 10^{R/400}$$. The 400 is a convention. Put this in, and divide the top and the bottom by $$s_A$$:

$$
P(\text{A beats B}) = \frac{10^{R_A/400}}{10^{R_A/400} + 10^{R_B/400}} = \frac{1}{1 + 10^{(R_B - R_A)/400}}
$$

$$R_A$$ and $$R_B$$ are the two ratings. Only their difference counts. A gap of 0 gives one half. A gap of 400 gives $$1/(1 + 10) = 0.09$$ for the weaker player: ten to one.

Now read the numbers of Table 4 as ratings on this scale. The rating of o1-1217 is 32 points above R1, so R1 would win with chance $$1/(1 + 10^{0.08}) = 0.454$$, almost a fair coin. V3 is 895 points below R1, and it would win about 1 time in 174. The paper does not say how it computed its "expected ratings", so take this as a feeling for the scale, not as a prediction.

{{FIG:sk7_v3r1|In short: DeepSeek-V3 and DeepSeek-R1 come from the same base model. R1 gains most on maths and contest code, a little on knowledge, and loses a few points on Chinese facts.}}

> [!TAKEAWAYS]
> - **pass@k is the chance that at least one of k answers is right.** Chen et al. estimate it without bias by $$1 - \binom{n-c}{k} / \binom{n}{k}$$. Our product form, math.comb and numpy agree to $$2.2 \cdot 10^{-16}$$.
> - **The shortcut is biased.** With a true rate of 0.1 per sample, the true pass@8 is 0.5695. The unbiased estimator averages 0.5685; $$1 - (1 - c/n)^k$$ averages 0.4898.
> - **A vote finds the most likely answer.** Take a pass@1 of 0.4 and 64 votes. With three equally common mistakes the vote is right 95.7% of the time; if all mistakes agree, 5.4%.
> - **R1 gains most where a program can check the answer.** AIME rises from 39.2 (V3) to 79.8, CNMO from 43.2 to 78.8, Codeforces from the 58.7th to the 96.3rd percentile.
> - **Four losses teach the most.** IF-Eval (83.3 against V3's 86.1), SimpleQA (30.1 against o1-1217's 47.0), C-SimpleQA (63.7 against 68.0, from safety refusals) and Aider (53.3 against 61.7).
> - **A rating gap can be read as a win chance, if the chess model holds.** Then 400 points mean ten to one, and the 32 points between o1-1217 and R1 mean 0.454.

**Next:** [Two failed ideas, and the limits of R1](r1-failed-ideas-and-limits.md): why process rewards and tree search did not work, and what R1 still cannot do.

<!--PAGE
slug: r1-failed-ideas-and-limits
title: "Two Failed Ideas, and the Limits of R1"
description: "Why step-by-step rewards and tree search did not work for R1, with the maths of both, then the four limits the authors list and what came after."
covers: "§4.2, §5"
-->

[The page before](r1-pass-at-k-voting-and-table-4.md) read R1's results. This page reads what the authors tried and dropped, and what R1 still cannot do. Both failed ideas need the same thing: someone who can judge half a solution.

## Unsuccessful attempts {§4.2}

> [!PAPER] · §4.2 · page 15
> [![The opening of Section 4.2, with this does not imply that these approaches are incapable highlighted](/img/papers/deepseek-r1/p7-unsuccessful.png)](/img/papers/deepseek-r1/p7-unsuccessful.png)
>
> **What it says:** "We share our failure experiences here to provide insights, but this does not imply that these approaches are incapable of developing effective reasoning models."
>
> **What it means:**
>
> Few papers report what did not work, and this section is short. The authors tried two known ideas for better reasoning: rewards for each step, and tree search. Their verdict: at our scale, they did not pay off.
>
> Note the careful wording. "Did not work for us, in our setup" is a weaker claim than "cannot work". Both ideas are still used for other jobs, as the paragraphs themselves say.

### Process reward models

> [!DEFINITION] Process reward model (PRM)
> A neural network that scores each step of a solution, not only the final answer. It is trained on solutions where people (or models) marked each step, for example as good, bad or neutral. An **outcome reward** scores only the end result. Lightman et al. (2023) trained a PRM on 800,000 step labels and found it picked good solutions better than an outcome model.

A PRM is an attractive idea. With an outcome reward, a long solution that goes wrong in step 9 of 10 gets the same zero as nonsense. A teacher who marks each step can say "the first eight steps were good". That is a richer signal, and it should make learning faster.

**From step scores to one score.** To compare whole solutions, a PRM must turn many step scores into one. Lightman et al. (their §2.6) ask for the chance that every step is right, and multiply. A neutral step counts as right:

$$
\text{score} = \prod_{t=1}^{m} r_t
$$

$$m$$ is the number of steps. $$r_t$$ is the chance that step $$t$$ is right, as the model sees it after reading the steps before. The $$\prod$$ sign means "multiply all of them". The product comes from the rule for "and". Two steps are both right with the chance of step 1, times the chance of step 2 when step 1 is right. Repeat this for every step.

This is a choice, not a law. The rule needs each $$r_t$$ to be the chance given that all steps before are right, and the network only reads their text. The authors also tried the smallest step score instead of the product, with a minor difference.

By hand: ten steps at 0.95 each give $$0.95^{10} = 0.599$$. Now let one step look bad, at 0.1. The score falls to $$0.95^{9} \times 0.1 = 0.063$$. One bad step sinks the solution, and that is what we want.

But look at long answers. Three hundred good steps at 0.99 each give $$0.99^{300} = 0.049$$. That is worse than the short solution with the bad step. The authors note this "slight bias against solutions with a larger number of steps" in their Appendix F. For school-length solutions it is slight. For an answer with thousands of tokens of thinking, it would punish exactly the long checking that makes R1 good.

This is our reading; the R1 paper gives the three reasons below.

{{FIG:rk7_chain|In short: Lightman et al. multiply the step scores of a solution. Ten good steps give 0.599, one bad step pulls that down to 0.063, and 300 very good steps end even lower, at 0.049.}}

> [!PAPER] · §4.2 · page 15
> [![The PRM paragraph, with define a fine-grain step in general reasoning, determining whether the current intermediate step is correct, inevitably leads to reward and rerank the top-N responses highlighted](/img/papers/deepseek-r1/p7-prm.png)](/img/papers/deepseek-r1/p7-prm.png)
>
> **What it says:** PRM has "three main limitations". "First, it is challenging to explicitly define a fine-grain step in general reasoning. Second, determining whether the current intermediate step is correct is a challenging task. [...] Third, once a model-based PRM is introduced, it inevitably leads to reward hacking".
>
> **What it means:**
>
> **What is a step?** In a school proof, a step is a line. In R1's thinking, the text runs on: "so x is 3, wait, that ignores the negative root, let me redo the square". Is that one step or three? A PRM needs the text cut into steps before it can score them, and no rule cuts free reasoning cleanly.
>
> **Is the step right?** Some steps are wrong but useful. "Assume x is positive" may be a guess the model later drops. A step can also be right but useless. Labelling needs a judge who understands the whole solution. Labels from a model are not reliable enough, and labels from people do not scale to millions of RL samples.
>
> **Reward hacking.** A PRM is a neural network, and RL is very good at finding the inputs where a network gives a high score by mistake. [Part 3](part-3-rewards-and-the-template.md#why-not-a-neural-reward-model) explained why the authors avoided neural rewards for R1-Zero for this reason. A reliable rule that compares the boxed answer with the true one lowers this risk. Errors in reading or comparing answers can still pay for a wrong output.
>
> The authors still grant PRMs two uses: reranking the top N answers a model wrote, and assisting guided search, as in Snell et al. (2024). Their negative verdict is narrower: in their large-scale RL experiments, the gain was small for the extra compute.

### Monte Carlo Tree Search

The second failed idea comes from game-playing programs. To see why it was tempting and why it failed, we need the background first.

**Where it comes from.** In October 2015, DeepMind's AlphaGo beat the European Go champion by 5 games to 0. It was the first win of a program over a human professional on a full board without a handicap. The paper appeared in 2016.

Go was the hard case of board games, because the number of possible games is far too large to search. AlphaGo combined two neural networks with a search method called Monte Carlo Tree Search (MCTS). A **policy network** suggests promising moves. A **value network** looks at a board and estimates who will win.

AlphaZero (2017) then learned chess, shogi and Go from self-play alone, with no human games.

**How MCTS works.** Picture a tree. The root is the current board, each branch is a move, and each node is the board after that move. The program cannot grow the whole tree, so it grows it where it looks promising. Each round has four steps, shown below. After many rounds, the move from the root with the most visits is played.

{{FIG:p7_mcts|One round of Monte Carlo Tree Search. Select walks down the tree along promising children; expand adds one new position; the value model scores it; back-up adds the score to every node on the path, so good branches get more visits next round.}}

**Which branch next?** The first step, "select", needs a rule. Always taking the best branch so far would never test the others. Taking them in turn would waste most of the work. AlphaGo scores each branch with two parts and takes the largest sum. This is the form of [AlphaGo Zero](https://doi.org/10.1038/nature24270) (Methods, "Select"); the R1 paper does not print its own rule:

$$
a^{*} = \arg\max_a \big[\, Q(a) + U(a) \,\big], \qquad U(a) = c \, P(a) \, \frac{\sqrt{\sum_b N(b)}}{1 + N(a)}
$$

$$a$$ is a branch at the current node. $$N(a)$$ counts how often the search went there, and $$\sum_b N(b)$$ counts the visits of all branches of the node. $$P(a)$$ is the policy's first guess for the branch. $$c$$ sets how curious the search is. $$Q(a)$$ is the mean of all values found below the branch:

$$
Q(a) = \frac{W(a)}{N(a)}
$$

$$W(a)$$ is the sum of those values. The back-up step adds each new value to $$W$$ and 1 to $$N$$, for every branch on the path. A branch with no visits has $$Q = 0$$ here. (In a game of two players, the value runs from -1, a loss, to +1, a win. It changes its sign at every move, because my win is your loss. Text has one player.)

The rule is a design choice, and its shape does a job. $$Q$$ says "this went well". $$U$$ says "this looks promising and we hardly looked".

Each visit to a branch makes the bottom of its $$U$$ larger, so its bonus shrinks. Each visit elsewhere makes the top larger, so the bonus of a neglected branch slowly grows. If every branch has $$P(a) > 0$$ and the search keeps coming back, no branch is forgotten for ever. In a long search $$Q$$ decides.

By hand, with $$c = 1$$ and three branches. The policy gives 0.5, 0.3 and 0.2. The visits so far are 4, 1 and 0, and the mean values are 0.2, 0.8 and 0. The root of all visits is $$\sqrt{5} = 2.236$$.

| branch | $$Q$$ | $$U$$ | sum |
|---|---|---|---|
| 1 | 0.2 | $$0.5 \times 2.236 / 5 = 0.224$$ | 0.424 |
| 2 | 0.8 | $$0.3 \times 2.236 / 2 = 0.335$$ | **1.135** |
| 3 | 0 | $$0.2 \times 2.236 / 1 = 0.447$$ | 0.447 |

Branch 2 is next. Branch 3 was never tried and has no value yet, but it already stands above branch 1.

{{FIG:rk7_puct|In short: the search adds what it found (Q) and a bonus for what it hardly tried (U). Branch 2 wins with 1.135. Branch 3 has found nothing yet, but its bonus alone puts it above branch 1.}}

> [!DEFINITION] Value model
> A network that looks at a partial state, such as a board or the first half of a solution. It predicts the final outcome: the chance to win, or the chance that the finished solution will be right. In MCTS it judges a position without playing it to the end. AlphaGo mixed this with one fast simulated game; AlphaGo Zero dropped the simulated game.

The appeal for language models is clear. Treat the reasoning as a game. A node is a partial solution, a move is the next piece of text, and a win is a right final answer. Search the tree at answer time, and use the best paths found by search as training data. The model then gets better, its search gets better, and the loop repeats, as in AlphaZero.

> [!PAPER] · §4.2 · pages 15-16
> [![The first MCTS paragraph, with breaking answers into smaller parts, multiple tags, guided by a pre-trained value and unlike chess, where the search space is relatively well-defined highlighted](/img/papers/deepseek-r1/p7-mcts-a.png)](/img/papers/deepseek-r1/p7-mcts-a.png)
>
> **What it says:** "This approach involves breaking answers into smaller parts to allow the model to explore the solution space systematically. [...] we first use collected prompts to find answers via MCTS guided by a pre-trained value model. Subsequently, we use the resulting question-answer pairs to train both the actor model and the value model". "First, unlike chess, where the search space is relatively well-defined, token generation presents an exponentially larger search space."
>
> **What it means:**
>
> The authors took their idea from AlphaGo and AlphaZero. The model marks its reasoning steps with tags, so that each step is a move. MCTS, guided by a value model, searches for good answers. The answers then train both the model that writes (the "actor") and the value model, and the loop repeats.
>
> The first problem is the size of the tree. On a Go board the moves are fixed by the rules. In text, the next piece can be almost anything. We count how big that gets below.

> [!PAPER] Silver et al. (2016), AlphaGo · page 484
> [![A passage from the AlphaGo paper, with chess (b about 35, d about 80), Go (b about 250, d about 150) and exhaustive search is highlighted](/img/papers/deepseek-r1/p7-alphago.png)](/img/papers/deepseek-r1/p7-alphago.png)
>
> **What it says:** a game tree holds about $$b^d$$ sequences of moves, "where b is the game's breadth (number of legal moves per position) and d is its depth (game length). In large games, such as chess (b≈35, d≈80) and especially Go (b≈250, d≈150), exhaustive search is infeasible".
>
> **What it means:**
>
> $$b^d$$ is the number of different games: $$b$$ choices at each of $$d$$ moves. For Go, $$250^{150}$$ is a number with 360 digits. Nobody can search that. MCTS works anyway. The policy network sends most visits to a few good moves at each node. The value network judges a position long before the end of the game, and AlphaGo mixed that with the result of a fast simulated game.
>
> Now replace the board with text. A model with a vocabulary of 151,665 tokens has 151,665 legal "moves" at every step. A reasoning answer is not 150 moves long but thousands of tokens. Even if a good policy keeps only a few tokens per step, the tree is far too large to search. We measure its size below.

How large is the tree for a real model? A full vocabulary is the wrong count, because no policy considers every token. A better count asks the model itself. At each step of an answer, how many tokens does top-p sampling at the paper's settings allow? We count this without the library's top-k of 50, which was on when the answers were written. That gives the branching factor at each step of the one path the model actually took.

We ran one forward pass over each of the 32 zero-shot sampled answers. At every step we sort the next-token probabilities and count how many tokens it takes to reach 0.95:

```python
                    for T, store in ((TEMP, s_a), (1.0, s1_a)):
                        pr = torch.softmax(logits / T, -1)
                        srt = pr.sort(-1, descending=True).values.cumsum(-1)
                        store += ((srt < TOP_P).sum(-1) + 1).clamp(max=pr.shape[-1]).tolist()   # tokens to reach 0.95
```

Then we multiply the nucleus sizes along one answer, two ways. Method 1 adds their base-10 logarithms. Method 2 multiplies them as exact Python integers and counts the digits:

```python
m1 = sum(math.log10(s) for s in one['sizes'])
prod = 1
for s in one['sizes']:
    prod *= s
digits = str(prod)
```

```text
== branching factor of a search over tokens (51,452 steps of 32 sampled answers)
  vocabulary: 151,665 tokens in the tokenizer (151,936 rows in the output layer)
  top-p 0.95 nucleus at T=0.6: median 1, mean 1.59, 90th pct 3, 99th pct 7, max 22, size 1 at 71.9% of steps
  top-p 0.95 nucleus at T=1.0: median 1, mean 2.64, 90th pct 6, 99th pct 21, max 78, size 1 at 60.9% of steps
  mean entropy at T=0.6: 0.233 nats

== how many different answers could top-p sampling write? one answer (test/precalculus/927.json), 1997 tokens
  Method 1 (sum of log10 of nucleus sizes):  10^182.1
  Method 2 (exact product, count the digits): 183 digits = 10^182.1
  Go, b = 250, d = 150:   250^150 = 10^359.7  (exact: 360 digits)
  chess, b = 35, d = 80:  35^80 = 10^123.5  (exact: 124 digits)
  whole vocabulary, 1997 tokens: 151,665^1997 = 10^10346
  a tree of depth 150 with our median nucleus at T=0.6: 1^150 = 10^0.0
```

{{FIG:p7_nucleus|Nucleus sizes at the 51,452 token positions of our sampled answers, without top-k. At the paper's temperature of 0.6, 71.9% of positions have only one token in the nucleus. The others have a few, and the largest nucleus we saw had 22 tokens.}}

The numbers hold a surprise. At $$T = 0.6$$ the median nucleus has one token, and at 71.9% of the token positions there is no other. The model is sure of most tokens: the end of a word, the next symbol of an equation. Choices appear at a few places, like which method to try or whether to write "Wait". So the paths we sampled are narrow, token by token.

A search over reasoning steps is another matter. One step holds many tokens, so a few small choices inside it can make very many different steps. We did not measure how many steps DeepSeek's search could choose from at a node.

It is also deep. Take one finished answer of 1,997 tokens and multiply its nucleus sizes. The product is $$10^{182.1}$$, and both methods agree to the digit count of 183. Read this number with care.

It is the size of a hypothetical tree in which every branch copies the branching schedule of this one answer. Step 1 is as wide as our step 1, step 2 as wide as our step 2, and so on. It is not a count of the real tree. A different early token changes every later distribution. So the other branches have their own nucleus sizes and their own lengths. The script's heading ("how many different answers could top-p sampling write?") is only a rough guide to that question.

As an order of magnitude, the number still makes the point. A tree with this schedule is smaller than Go's $$10^{359.7}$$, but no computer can search $$10^{182}$$ paths either. The unrestricted space, all 151,665 tokens at all 1,997 steps, has $$10^{10346}$$ paths. That is the "exponentially larger search space" of the paper.

{{FIG:p7_tree|The size of four search trees, as the number of digits. Chess and Go come from the AlphaGo paper. The two blue bars are for one of our 1,997-token answers: a hypothetical tree that repeats this answer's nucleus size at every step, and the paths through the whole vocabulary.}}

The count also shows the deeper trouble. In Go, every move is a real decision. In text, the decisions hide among long stretches of forced tokens, and nothing marks where one step ends. The authors had the model write tags for its reasoning steps, and they capped the children of each node. The search still needs a value model that can judge half a solution, and that is the second problem below.

> [!PAPER] · §4.2 · page 16
> [![The second MCTS paragraph, with maximum extension limit for each, stuck in local optima, Training a fine-grained value model is inherently difficult and iteratively boosting model performance through self-search remains a highlighted](/img/papers/deepseek-r1/p7-mcts-b.png)](/img/papers/deepseek-r1/p7-mcts-b.png)
>
> **What it says:** "we set a maximum extension limit for each node, but this can lead to the model getting stuck in local optima. Second, the value model directly influences the quality of generation [...] Training a fine-grained value model is inherently difficult". "while MCTS can improve performance during inference when paired with a pre-trained value model, iteratively boosting model performance through self-search remains a significant challenge."
>
> **What it means:**
>
> To keep the tree small, the authors let each node grow only a few children. That is a cap on exploration. If the right idea is not among the first few continuations of a step, the search never sees it. It then keeps improving inside a poor region of the tree: a local optimum.
>
> The second problem is deeper. In Go, the value network learns from millions of finished games, and every game ends in a clear win or loss. A value model for text must look at half a solution and guess whether it will end right.
>
> Half a proof often looks fine until the last line. A weak value model sends the search the wrong way, the search produces poor training data, and the loop cannot lift itself.
>
> Compare this with what worked. GRPO ([Part 2](part-2-grpo.md)) needs no value model and no tree. It samples whole answers and compares their scores within a group. R1-Zero used rules for the result and the format. R1's reasoning RL added up a score for the result and one for keeping to the language of the question. The authors' verdict is that MCTS helps at answer time with a good value model, but not as a training loop.

**Both problems on a small tree.** We wrote this search for a tree with three steps and three choices at each, so 27 answers, and only one is right. The policy prefers the wrong first step, with 0.5 against 0.3. Count the branches from 1: the right path is branch 2, then 3, then 2.

A finished answer is checked by a rule. An unfinished one is judged by a value model that we invent: 0.8 on the right path and 0.2 off it. Ties go to the first branch. At a node with no visits below it, every bonus would be 0, so the code takes $$\sqrt{\max(1, \sum_b N(b))}$$ there.

{{SCENE:ds_r7_search|A search tree with 27 answers, one of them right (green). A thicker branch was visited more often in 60 rounds. With a judge that can tell a good half solution, the search reaches the right answer in round 19 and visits it 39 times. With a blind judge that always says 0.5 for a half solution, it takes 34 rounds. With only two children allowed at each node, the right answer is not in the tree, and the search never finds it.}}

With a good judge, 50 of 60 rounds go into the right first step. A blind judge still gets there, because this tree is tiny and the rule catches the right answer once it is written. In a tree of $$10^{182}$$ paths that luck is gone.

The cap of two children copies the authors' "maximum extension limit". It keeps branches 1 and 2 of each node, so the middle step, branch 3, can never be taken. That is the local optimum of the paper. Our tree shows how the search behaves; it saves no work, since 27 answers could simply be checked one by one.

{{FIG:sk7_loop|In short: the loop the authors built. Search finds answers, the answers train the writer and the value model, and the value model guides the next search. A value model that cannot judge half a solution breaks the loop.}}

## Conclusion, limitations, and future work {§5}

> [!PAPER] · §5 · page 16
> [![The first two paragraphs of Section 5, with comparable to OpenAI-o1-1217 on a range of tasks, 800K training samples and 28.9% on AIME and 83.9% on MATH highlighted](/img/papers/deepseek-r1/p7-conclusion.png)](/img/papers/deepseek-r1/p7-conclusion.png)
>
> **What it says:** "DeepSeek-R1 achieves performance comparable to OpenAI-o1-1217 on a range of tasks." The distilled 1.5B model "outperforms GPT-4o and [Anthropic's Sonnet 3.5] on math benchmarks with 28.9% on AIME and 83.9% on MATH."
>
> **What it means:**
>
> The summary keeps the claim modest: "comparable on a range of tasks", not "better". Table 4 supports that. R1 leads on maths and some code, and trails on facts, Aider and some knowledge tests.
>
> The second paragraph repeats the result of [Part 6](part-6-distillation.md): 800,000 samples from R1's pipeline turn small open models into strong reasoners. The 1.5B model we run in this series is one of them. Its 83.9 on MATH-500 is for the full test set with long outputs; our 8-problem run with 2,048 tokens is a much rougher check.

> [!PAPER] · §5 · page 16
> [![The first two limits of Section 5, with function calling, multi-turn, complex role-playing, and JSON output, optimized for Chinese and English and might use English for reasoning and responses highlighted](/img/papers/deepseek-r1/p7-limits-a.png)](/img/papers/deepseek-r1/p7-limits-a.png)
>
> **What it says:** "the capabilities of DeepSeek-R1 fall short of DeepSeek-V3 in tasks such as function calling, multi-turn, complex role-playing, and JSON output." And: "DeepSeek-R1 is currently optimized for Chinese and English [...] DeepSeek-R1 might use English for reasoning and responses, even if the query is in a language other than English or Chinese."
>
> **What it means:**
>
> **General capability.** Function calling and JSON output need a strict format that a program will read. A long, free chain of thought does not help there, and it can hurt: the model may think its way out of the required shape. Multi-turn chats and role-play need the model to keep a persona and a history. R1's training data was mostly single questions with checkable answers, so these skills got less practice than in V3.
>
> **Language mixing.** [Part 5](r1-reasoning-rl-and-rejection-sampling.md#the-language-consistency-reward) added a reward for writing the thinking in the language of the question: the share of target-language words. It reduced the mixing of Chinese and English. It does not make the model fluent in other languages. Ask in French or Hindi, and R1 may reason, and even answer, in English. The Nature version adds a likely cause: the base model, DeepSeek-V3-Base, saw mainly Chinese and English.

> [!PAPER] · §5 · page 16
> [![The last two limits of Section 5, with Few-shot prompting consistently degrades its performance, zero-shot setting, long evaluation times, rejection sampling on software engineering data and asynchronous evaluations highlighted](/img/papers/deepseek-r1/p7-limits-b.png)](/img/papers/deepseek-r1/p7-limits-b.png)
>
> **What it says:** "we observe that it is sensitive to prompts. Few-shot prompting consistently degrades its performance. Therefore, we recommend users directly describe the problem and specify the output format using a zero-shot setting". For software engineering, "Due to the long evaluation times, which impact the efficiency of the RL process, large-scale RL has not been applied extensively".
>
> **What it means:**
>
> **Prompt sensitivity.** This is the claim of the evaluation-prompts paragraph, now stated as advice for users. Do not show R1 examples. State the problem and the format you want, and let it reason. We tested this on the 1.5B model; the result is below.
>
> **Software engineering.** This is the reason behind the weak Aider and SWE rows. RL learns from many tries. If each try needs a long test run, the GPUs that generate answers sit idle while the tests run. The authors name two fixes.
>
> Rejection sampling keeps only good patches as fine-tuning data, so it needs no tests during RL. Asynchronous evaluation lets generation continue while earlier answers are still being tested.

We tested the advice on the same 8 problems. The few-shot prompt puts two short solved examples before the problem: the sum of the first 10 integers, and a linear equation. It also adds a line: "Now solve this problem in the same way." Two line breaks, not a space, now stand before the final instruction. The sampling stays the same: 4 samples per problem at $$T = 0.6$$, top-p 0.95, 2,048 new tokens.

```text
== fewshot
  problem              lvl  gold            tokens  hit-limit  rep4   tail-rep4  loop  correct
  test/precalculus/807   2  \left( 3, \f...   884    0/4      0.13   0.11       0/4   4/4
  test/intermediate_al   5  p - q            2048    4/4      0.37   0.34       0/4   0/4
  test/algebra/2584.js   3  \frac{14}{3}     2048    2/4      0.35   0.25       0/4   2/4
  test/number_theory/5   3  9                1376    2/4      0.24   0.19       0/4   2/4
  test/prealgebra/1622   2  42                946    1/4      0.25   0.20       0/4   3/4
  test/number_theory/5   3  27               2048    4/4      0.29   0.16       0/4   0/4
  test/precalculus/927   4  90^\circ         2048    4/4      0.27   0.15       0/4   0/4
  test/algebra/2036.js   3  3\sqrt{13}       1227    0/4      0.17   0.11       0/4   4/4
  total: 32 answers, correct 15/32 = 0.469, hit the 2048-token limit 17/32, loop at the end 0/32, mean tokens 1649
  mean repeated 4-gram rate 0.259, in the last 512 tokens 0.188; correct among finished answers 15/15

== sampled answers: pass@1, pass@k (unbiased, n = 4) and cons@4 (fraction credit on ties)
  sample   pass@1 0.656  pass@2 0.729  pass@4 0.750  cons@4 0.750
  fewshot  pass@1 0.469  pass@2 0.583  pass@4 0.625  cons@4 0.625
  greedy   accuracy 0.625 (one answer per problem)
```

The few-shot prompt lowered pass@1 from 0.656 to 0.469 and cons@4 from 0.750 to 0.625. The direction matches the paper's "consistently degrades". The size of the drop means little: it is 6 answers out of 32 on 8 problems.

Look at where the drop comes from. Every finished few-shot answer was right too, 15 of 15. The few-shot answers hit the limit more often, 17 of 32 against 11 of 32.

The grading rule matters here. We graded the same saved answers again with a looser rule: a right box anywhere counts, also inside the thinking.

```text
== 5. the saved answers of r1_part7_gen.py, graded again: a right box anywhere in the answer counts
  greedy    accepted after </think> 5/8 (with a right box there 5/8), right box anywhere 7/8;   cut answers 3, with a right box in the thinking 2
  sample    accepted after </think> 21/32 (with a right box there 21/32), right box anywhere 22/32;   cut answers 11, with a right box in the thinking 1
  fewshot   accepted after </think> 15/32 (with a right box there 15/32), right box anywhere 21/32;   cut answers 17, with a right box in the thinking 6
```

Now the two prompts are almost level, 22 and 21 of 32. So with the few-shot prompt, fewer answers completed a right summary within 2,048 tokens. The run does not show that the model reasoned worse. It also cannot separate the examples, the added line and the token limit.

<figure><img src="/img/papers/deepseek-r1/r1_part7_gen-run.png" alt="Terminal output of r1_part7_gen.py: greedy, zero-shot and few-shot runs on 8 MATH-500 problems, pass@k and cons@4, the longest repeated blocks, nucleus sizes and the size of the search tree" loading="lazy" /><figcaption>The output of r1_part7_gen.py, as it ran for this article (the first 60 lines).</figcaption></figure>

## What came after

The paper was later revised and published in Nature, received on 14 February 2025 and published online on 17 September 2025. That version keeps the method and the main tables, and adds detail. Its Table 2 scores every stage of the pipeline.

For example, IF-Eval is 46.6 for R1-Zero and 83.3 for R1, and AlpacaEval 2.0 is 24.7 and 87.6. The model with only the cold start of [Part 5](part-5-the-r1-pipeline.md), called Dev1, scores 71.7 on IF-Eval. Dev1 and R1-Zero are two separate children of V3-Base, so this is a hint and not a proof. It suggests that the later stages of the pipeline helped R1 to follow instructions.

Its supplement gives the cost of R1-Zero, the SFT data and R1: 147,000 H800 GPU hours. The training of the base model, DeepSeek-V3-Base, is not in this number. At an assumed rental price of 2 US dollars per GPU hour, that is 294,000 US dollars.

> [!PAPER] Nature version (2025), DeepSeek-R1 incentivizes reasoning in LLMs through reinforcement learning · page 636
> [![The Nature version's limits on structure output and tool use and on token efficiency, with cannot make use of tools, Token efficiency and overthinking highlighted](/img/papers/deepseek-r1/p7-nature-limits.png)](/img/papers/deepseek-r1/p7-nature-limits.png)
>
> **What it says:** "DeepSeek-R1 cannot make use of tools, such as search engines and calculators". And under "Token efficiency": there are still "instances of excessive reasoning", which the authors call "overthinking", "in response to simpler questions."
>
> **What it means:**
>
> The list of limits grew. Two new ones are about how R1 thinks, not what it knows. It cannot call a calculator or a search engine while it thinks. So it must work with what it has learned, what the prompt tells it, and what it works out while it writes. It also sometimes thinks for thousands of tokens about a question that needs one line.
>
> The Nature version also names reward hacking as a limit of the whole method. For tasks such as writing, no rule can check the answer, so pure RL is hard to scale there.

The rest of the story is in [Distilling R1, Its Cost, and What Came After](/writings/deepseek-distilling-r1-its-cost-and-what-came-after/), Part 15 of our DeepSeek series. It follows the line from R1 to R1-0528, V3.1 with its thinking and non-thinking modes, V3.2, which trained agents that call tools, and V4. Several limits of §5 became the goals of these later models.

> [!TAKEAWAYS]
> - **Two ideas failed at scale.** A process reward model needs clear steps, reliable step labels and a judge that RL cannot fool. MCTS needs a value model that can judge half a solution.
> - **A product of step scores punishes length.** This is our own added concern, not one of the three reasons of the paper. Ten steps at 0.95 give 0.599, but 300 steps at 0.99 give 0.049.
> - **Tree search adds two numbers for each branch:** the mean value found there, and a bonus for branches it hardly tried.
> - **The token paths we sampled are narrow but deep.** At $$T = 0.6$$ and without top-k, 71.9% of token positions have a nucleus of one token. DeepSeek searched over whole reasoning steps, which this does not measure. Yet a hypothetical tree with the branching schedule of one 1,997-token answer still has $$10^{182.1}$$ paths.
> - **Capping the children can hide the answer.** In our toy tree the right answer was never found with two children for each node.
> - **Few-shot hurt here too.** pass@1 fell from 0.656 to 0.469 with two worked examples, because more answers hit the limit. With a looser grading rule the two prompts are almost level. The paper advises a zero-shot prompt.
> - **The authors list four limits:** general skills such as tools and JSON, languages other than Chinese and English, sensitivity to prompts, and software engineering.

**Next:** [Part 8](part-8-train-a-reasoner-from-scratch.md) writes GRPO from scratch and uses it on small pretrained Qwen models.

## The paper and the code

[The paper, version 1 (January 2025)](https://arxiv.org/abs/2501.12948v1) · [the Nature version](https://doi.org/10.1038/s41586-025-09422-z) · [official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)

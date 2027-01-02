---
title: "R1-Zero: What Pure RL Achieved"
description: "How R1-Zero is scored, what a vote of 64 answers adds, and what the training curve shows. With our own run of a small R1 model."
part: 4
covers: "§2.2.4, §3 (evaluation setup), Table 2, Figure 2"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, grpo, aha-moment]
---

Parts 2 and 3 built the machine: GRPO, two rule-based rewards and a one-paragraph template. This part switches it on. Out comes a model that scores close to OpenAI's o1. On this page we read its scores, and we learn how much one score can be trusted. The next two pages show how its answers grew, and the day it stopped in its algebra to write "Wait, wait. Wait."

{{FIG:p4_pipeline|Where this part sits. DeepSeek-V3-Base goes through RL with GRPO, the two rule-based rewards and the template of Parts 2 and 3. What comes out is DeepSeek-R1-Zero. Its problems with readability lead to DeepSeek-R1 in Part 5.}}

## Performance of DeepSeek-R1-Zero {§2.2.4}

> [!PAPER] · §2.2.4 · page 6
> [![The first paragraph of Performance of DeepSeek-R1-Zero, with steady and consistent enhancement, from an initial 15.6% to an impressive 71.0% and comparable to OpenAI-o1-0912 highlighted](/img/papers/deepseek-r1/p4-performance.png)](/img/papers/deepseek-r1/p4-performance.png)
>
> **What it says:** on AIME 2024, R1-Zero shows "a steady and consistent enhancement in performance". The average pass@1 score goes "from an initial 15.6% to an impressive 71.0%", "comparable to OpenAI-o1-0912".
>
> **What it means:**
>
> Pass@1 is the chance that one sampled answer is right. The next section shows how the paper counts it.
>
> The first number is the starting point. Very early in RL, the model already solves 15.6% of the AIME problems. AIME 2024 has 30 problems, so that is between 4 and 5 problems ([Part 1](part-1-the-big-idea.md) introduced the benchmarks).
>
> In Figure 2 this value is the first point of the curve, at step 200, so 200 small updates have already happened. The paper gives no score for step 0. So we cannot tell how much of the 15.6% was there before RL. The base model is not empty: it has read a great deal of mathematics during pre-training.
>
> The second number is the end point: 71.0%, about 21 of the 30 problems. Between the two points there is only RL. Nobody showed the model a worked solution. The only signal was a 1 or a 0 for each final answer, plus the format check.
>
> The comparison is with o1-0912, the September 2024 version of OpenAI's reasoning model (the 0912 in its name). Table 2 gives it 74.4%. So "comparable" here means 3.4 points below it with one answer, as we see in a moment.

### How the scores are counted {§3}

The 71.0% is not one run of the model. It is an average over many answers. The rule is in the evaluation section of the paper.

> [!PAPER] · §3 · page 12
> [![The Evaluation Setup paragraph, with greedy decoding, higher repetition rates, sampling temperature of 0.6, correctness of the i-th response and cons@64 highlighted](/img/papers/deepseek-r1/p4-eval-setup.png)](/img/papers/deepseek-r1/p4-eval-setup.png)
>
> **What it says:** "using greedy decoding to evaluate long-output reasoning models results in higher repetition rates". So the authors sample with "a sampling temperature of 0.6 and a top-p value of 0.95", generate $$k$$ answers per question, and report $$\text{pass@1} = \frac{1}{k}\sum_{i=1}^{k} p_i$$, where $$p_i$$ is "the correctness of the $$i$$-th response". For AIME they also report a majority vote over 64 samples, "cons@64".
>
> **What it means:**
>
> Greedy decoding always picks the most likely next token. For a short answer that is fine. For an answer of thousands of tokens it often falls into a loop: the same sentence comes back again and again. One repeat makes the next repeat more likely. So the authors sample, with a little randomness.
>
> Sampling has a price. Run the same question twice and you can get one right answer and one wrong one. A single run is a coin toss. The fix is to ask $$k$$ times and take the mean of the 1s and 0s. That mean is an estimate of the chance that one answer is right, which is what "pass@1" means here.
>
> The vote is a different number. It asks: if we sample many answers and keep the most common final answer, is that one right? [Part 1](part-1-the-big-idea.md) gave both definitions. Here we compute them.

Here is the formula on its own line. It is an unnumbered equation in §3 of the paper. It is the $$k = 1$$ case of the "pass@k" score of [Chen et al. (2021)](https://arxiv.org/abs/2107.03374), and [Part 7](part-7-results-failures-and-limits.md#passk-the-general-form) derives the general one.

$$
\text{pass@1} = \frac{1}{k}\sum_{i=1}^{k} p_i
$$

$$k$$ is the number of answers we sample for one question. $$p_i$$ is the grade of answer number $$i$$: 1 if it is right and 0 if it is wrong. So $$p_i$$ is a grade, not a probability, although the letter suggests one. The sum counts the right answers, and dividing by $$k$$ turns the count into a share.

Why is this share a fair estimate? Say the model has a true rate $$q$$ of getting this question right. One grade is 1 with chance $$q$$ and 0 with chance $$1 - q$$, so its average value is $$1 \cdot q + 0 \cdot (1 - q) = q$$. The average of $$k$$ such grades has the same average value, $$q$$. More answers do not move the target. They only make the estimate less shaky, and we compute how much less below, at Figure 2.

A tiny example with two questions and $$k = 4$$ answers each makes the two numbers concrete.

| question | right answer | the 4 final answers | $$p_1 \dots p_4$$ | pass@1 | vote | vote right? |
|---|---|---|---|---|---|---|
| A | 42 | 42, 42, 17, 42 | 1, 1, 0, 1 | 3/4 = 0.75 | 42 | yes |
| B | 5 | 5, 7, 9, 7 | 1, 0, 0, 0 | 1/4 = 0.25 | 7 | no |
| mean | | | | 0.50 | | 1/2 = 0.50 |

Question B shows that a vote can also lose. The model found the right answer once, but its wrong answers agreed with each other, and the wrong value won. A vote wins when the right answer is the most common one, even if fewer than half of the answers are right. The next section turns this into a formula.

{{FIG:sk4_vote|In short: question B has the right answer 5, and the four sampled answers are 5, 7, 9 and 7. Pass@1 is 1/4 = 0.25. The vote picks 7, the most common answer, and it is wrong.}}

> [!IMPORTANT] What our run can show, and what it cannot
> We cannot run R1-Zero. It is a 671-billion-parameter model, and its training run is not public. We run the released **DeepSeek-R1-Distill-Qwen-1.5B**, a small model fine-tuned on the 800k examples of R1's third stage ([Part 6](part-6-distillation.md)). Next to it we run its base model **Qwen2.5-Math-1.5B**, prompted with R1-Zero's template from Table 1. The distill gets its own chat format. Both are also told to reason step by step and to put the answer in a box.
>
> Only the base model also stops when it writes `</answer>`. The base model is our picture of "step 0", and the distill our picture of a model that reasons at length.
>
> Neither is R1-Zero, and we train nothing here. So our run shows the behaviour, not the training curve. Our limits on a laptop (Apple M-series GPU): 20 MATH-500 problems picked at random (seed 0) and 8 samples each. The saved run set `K=8` and `BATCH=80`; the script's defaults are 4 and 40.
>
> We sample with temperature 0.6 and top-p 0.95 as in the paper. The library also keeps only the 50 most likely tokens (top-k 50, its default). Each answer gets at most 2,048 new tokens, where the paper allows 32,768.

**Method 1: from scratch.** The paper's formula, written as a loop, and a vote over our own normalised answer strings:

```python
def pass_at_1_m1(groups):
    """The paper's formula, page 12: pass@1 = (1/k) * sum_i p_i for each question, then the mean over questions."""
    per_q = []
    for g in groups:                              # g: the k correctness values (0 or 1) of one question
        per_q.append(sum(g) / len(g))
    return sum(per_q) / len(per_q)


def cons_m1(answers, gold):
    """Majority vote: the most common normalised answer wins (ties: the one seen first). None votes do not count."""
    votes = [normalise(a) for a in answers if a is not None]
    if not votes:
        return False, None
    counts = {}
    for v in votes:
        counts[v] = counts.get(v, 0) + 1
    best = max(counts, key=lambda v: (counts[v], -votes.index(v)))
    return best == normalise(gold), best
```

`pass_at_1_m1` takes, for each question, the list of $$k$$ correctness values and averages it. Then it averages over the questions. `cons_m1` counts how often each final answer occurs and keeps the most common one. `normalise` removes spaces, `\left`, `\dfrac` and similar, so that `\dfrac{1}{4}` and `\frac14` count as one answer.

**Method 2: with libraries.** NumPy does the mean in one line. For the vote, two answers join one class when the **math-verify** library says they are equal as mathematics. It parses LaTeX with SymPy, so `0.25` and `\frac{1}{4}` vote together. The library does not promise the same verdict in both directions, so we always compare the first answer of a class with the new one:

```python
def pass_at_1_m2(groups):
    return float(np.mean(np.array(groups, dtype=float)))      # [questions, k] -> one number


def cons_m2(answers, gold):
    """Majority vote where two answers are one class if math-verify says they are equal."""
    classes = []                                  # [representative, count]
    for a in answers:
        if a is None:
            continue
        for c in classes:
            if same_m2(c[0], a):
                c[1] += 1
                break
        else:
            classes.append([a, 1])
    if not classes:
        return False, None
    best = max(classes, key=lambda c: c[1])[0]     # max keeps the first class on a tie
    return correct_m2(best, gold), best
```

The grading of each answer is also done twice: our own string compare, and math-verify. One policy decides what we grade. [Part 6](r1-distilled-models-tested.md) also rejects cut-off answers and leaves out the distill's thinking. Two things differ there. For the base model it keeps the whole answer, while here we drop any text up to the last `</think>`. And math-verify finds the final answer itself, in a box or not.

By our rule, an answer that hits the 2,048-token limit counts as wrong and casts no vote, even if it already stated a result. For the distill, we grade only the text after `</think>`: the summary it writes once it has finished thinking. A distill answer that never closes `</think>` counts as wrong. In a finished answer, we take the last `\boxed{}`, or the text inside `<answer>` if there is no box. Here is what the run printed (the full log is `results/r1_part4_stdout.txt`):

```text
20 MATH-500 problems x 8 samples, temperature 0.6, top-p 0.95, max_new_tokens 2048

== Qwen2.5-Math-1.5B (base, R1-Zero template): 160 answers
grading: ours and math-verify agree on 153/160; ours says 94 correct, math-verify 101 (we use math-verify)
   differ: problem 388 gold '\\frac{11}{2}' pred '5.5' ours False math-verify True
   differ: problem 388 gold '\\frac{11}{2}' pred '5.5' ours False math-verify True
   differ: problem 388 gold '\\frac{11}{2}' pred '5.5' ours False math-verify True
   differ: problem 388 gold '\\frac{11}{2}' pred '5.5' ours False math-verify True
   differ: problem 388 gold '\\frac{11}{2}' pred '5.5' ours False math-verify True
   differ: problem 456 gold '-2,1' pred '1, -2' ours False math-verify True
   differ: problem 456 gold '-2,1' pred '1, -2' ours False math-verify True
truncated at 2048 tokens: 12/160 (scored as wrong); finished but no final answer found: 11/160
answers that finished inside 2048 tokens: 148/160, of which correct: 101/148 = 0.682
pass@1 (mean of 8 samples per problem): Method 1 0.6312, Method 2 numpy 0.6312, agree: True
cons@8 (majority vote): Method 1 0.7000 (14/20), Method 2 0.7500 (15/20)
pass@8 (at least one of 8 correct): 0.8000 (16/20)
correct answers out of 8, per problem: 8 6 8 6 6 7 6 7 1 8 6 6 0 7 0 8 5 0 0 6

== DeepSeek-R1-Distill-Qwen-1.5B: 160 answers
grading: ours and math-verify agree on 160/160; ours says 61 correct, math-verify 61 (we use math-verify)
truncated at 2048 tokens: 96/160 (scored as wrong); finished but no final answer found: 0/160
answers that finished inside 2048 tokens: 64/160, of which correct: 61/64 = 0.953
pass@1 (mean of 8 samples per problem): Method 1 0.3812, Method 2 numpy 0.3812, agree: True
cons@8 (majority vote): Method 1 0.6000 (12/20), Method 2 0.6000 (12/20)
pass@8 (at least one of 8 correct): 0.6000 (12/20)
correct answers out of 8, per problem: 5 7 3 0 0 8 3 2 0 8 2 6 0 8 0 5 0 0 0 4
```

![Terminal output of r1_part4_analyze.py with the grading, pass@1 and vote lines of both models](/img/papers/deepseek-r1/r1_part4-run.png)

Start with the checks. Pass@1 from the loop and from NumPy agree to the last digit for both models. The two graders agree on 153 of 160 base answers and on all 160 distill answers.

Every difference is a case our strings miss and math-verify gets right: `5.5` against the reference `\frac{11}{2}`, and `1, -2` against `-2,1`. The same split explains why the two votes differ for the base model (14 against 15 problems). On problem 388, `5.5` wins both votes. But our string grader compares it with the reference `\frac{11}{2}` and calls it wrong. We keep the math-verify grades.

Now the surprise. The base model scores 0.631 and the reasoning model only 0.381. The main suspect is our length limit. The distill hit 2,048 tokens on 96 of its 160 answers, and our rule counts every cut-off answer as wrong. Of the 64 distill answers that did finish, our grader accepted 61. The base model writes short answers (median 518 tokens) and finished 148 of 160.

The three rejected answers are a lesson about graders. All three solve problem 456, whose roots are 1 and -2, and all three find both roots. But they write them in two boxes, and our rule reads only the last box. The rule of Part 6 accepts them: then all 64 finished answers are right, and pass@1 is 0.400. For the base model that rule accepts 107 answers, not 101 (`results/r1_part4_cov_stdout.txt`). So read "wrong" in our tables as "not accepted by our grader".

The paper gives this same distill 83.9% pass@1 on MATH-500 (Table 5, page 14), with a limit of 32,768 tokens. So our low number says little about the model. Only a run with a longer limit could show how many of the 96 cut-off answers would end right. The lesson is that reasoning models need room to think. Cutting one off at 2,048 tokens is like taking the exam paper away halfway through. It is also why the paper sets its limit so high.

The vote helps both models. For the distill, pass@1 is 0.381 but the vote over 8 answers is right on 12 of 20 problems (0.600). Look closer, though: on all 12 of these problems, no finished wrong answer stands against the right one. The cut-off answers have no vote. So this gain comes from trying 8 times and dropping the unfinished tries, not from settling a disagreement. Keep the sample size in mind: with 20 problems, one problem moves a score by 5 points.

### Table 2, column by column {§Table 2}

> [!PAPER] · Table 2 · page 7
> [![Table 2 of the paper: AIME 2024 pass@1 and cons@64, MATH-500, GPQA Diamond, LiveCodeBench and Codeforces rating for OpenAI-o1-mini, OpenAI-o1-0912 and DeepSeek-R1-Zero, with the R1-Zero row highlighted](/img/papers/deepseek-r1/p4-table2.png)](/img/papers/deepseek-r1/p4-table2.png)
>
> **What it says:** "Comparison of DeepSeek-R1-Zero and OpenAI o1 models on reasoning-related benchmarks." R1-Zero: 71.0, 86.7, 95.9, 73.3, 50.0 and a rating of 1444.
>
> **What it means:**
>
> Read the table one column at a time, and always against the o1-0912 row, the stronger of the two OpenAI models. R1-Zero wins two columns and loses four. Both wins are mathematics. The two large losses are both programming.
>
> This is a fair summary of what pure RL bought. It is not a model that beats o1 everywhere. It is a model that got close to o1 on reasoning, from a base model, with no fine-tuning on examples of reasoning.

{{FIG:p4_table2|Table 2 redrawn as bars. R1-Zero (blue) is best in two panels: AIME with a vote of 64 (86.7) and MATH-500 (95.9). It is a little below o1-0912 on AIME pass@1 and GPQA Diamond, and far below both o1 models on LiveCodeBench (50.0) and the Codeforces rating (1444).}}

Two of the columns are about programming. Part 1 met both tests, [LiveCodeBench](part-1-the-big-idea.md#contributions) and [Codeforces](part-1-the-big-idea.md). Here is what they measure.

> [!DEFINITION] LiveCodeBench and the Codeforces rating
> **LiveCodeBench** is a set of programming problems collected from contests over time. The paper uses problems from August 2024 to January 2025, so they are newer than most training data. A program counts as right only if it passes the hidden tests. The **Codeforces rating** is the score system of the Codeforces contest site. After a contest, the site compares each player's rank with the rank that the ratings predict. That gives a first rating change, which it then corrects across the whole field.
>
> The paper estimates the model's rating from 10 contests of the second division ("Div. 2"), with test cases written by experts.

Now the six columns, against o1-0912:

- **AIME pass@1: 71.0 against 74.4.** R1-Zero is 3.4 points below. It is above o1-mini (63.6).
- **AIME cons@64: 86.7 against 83.3.** With a vote over 64 answers, R1-Zero is 3.4 points above. Both models use the same vote here. But 86.7% of 30 problems is 26 problems, and 83.3% is 25. The whole gap is worth one problem.
- **MATH-500: 95.9 against 94.8.** A small win, on easier problems where both models are close to the top.
- **GPQA Diamond: 73.3 against 77.3.** Science questions that need knowledge as well as reasoning. R1-Zero is 4.0 points below, but far above o1-mini (60.0).
- **LiveCodeBench: 50.0 against 63.4.** The largest gap: 13.4 points. R1-Zero is also below o1-mini (53.8).
- **Codeforces: 1444 against 1843.** About 400 rating points below, and 376 below o1-mini (1820).

The v1 paper does not explain the weak code scores of R1-Zero, but we can point to two facts. The finished DeepSeek-R1 does much better on the same two tests: 65.9 on LiveCodeBench and a rating of 2029 (Table 4, page 13).

And the long version splits LiveCodeBench by difficulty (its Table 14). There R1-Zero solves 98.07% of the easy problems, 58.78% of the medium ones and only 17.09% of the hard ones. So easy programs are no problem, but medium and hard ones are. The finished R1 gains most on the medium ones, where it reaches 83.45%; on the hard ones it reaches 34.44%.

> [!PAPER] · §2.2.4 · page 7
> [![The paragraph after Table 2, with without the need for any supervised fine-tuning data, majority voting and from 71.0% to 86.7% highlighted](/img/papers/deepseek-r1/p4-majority.png)](/img/papers/deepseek-r1/p4-majority.png)
>
> **What it says:** RL gives R1-Zero "robust reasoning capabilities without the need for any supervised fine-tuning data". With "majority voting" on AIME, its score "escalates from 71.0% to 86.7%, thereby exceeding the performance of OpenAI-o1-0912".
>
> **What it means:**
>
> The first sentence is the real claim of the paper. Section 2.1 says that previous work has "heavily relied on large amounts of supervised data": worked solutions for the model to copy. R1-Zero skips that step. The accuracy reward only says "right" or "wrong" at the end, and the format reward checks the tags.
>
> The second sentence needs care. A vote of 64 answers means writing 64 answers, so about 64 times the work of one. On most AIME problems the vote is right, even when a single sample is not. But that is not the same as being right in one try.

### When a vote beats one answer

Why does the vote help so much here, from 71.0 to 86.7? AIME answers are whole numbers from 0 to 999. A wrong answer can be almost any of a thousand values, so wrong answers often scatter. A right answer is one value. The paper gives no formula for this, so we work it out ourselves.

Take one question. One sampled answer is right with chance $$p$$. One particular wrong value, the most popular one, comes with chance $$w$$. Walk through the $$k$$ answers and keep a running lead, $$D$$.

A right answer adds 1. The popular wrong value takes 1 away. Any other wrong value changes nothing. The right value beats this rival exactly when $$D$$ ends above 0.

First, the average. One answer changes the lead by $$(+1) \cdot p + (-1) \cdot w = p - w$$ on average, and there are $$k$$ answers.

Next, the spread. The square of one change is 1 with chance $$p + w$$ and 0 otherwise. The variance is the average of the square minus the square of the average, so it is $$p + w - (p - w)^2$$. The answers are independent, so their variances add:

$$
\mathbb{E}[D] = k\,(p - w), \qquad \operatorname{Var}[D] = k\,\big(p + w - (p - w)^2\big) .
$$

$$\mathbb{E}[D]$$ is the average final lead, and the square root of $$\operatorname{Var}[D]$$ is its typical wobble. The lead grows like $$k$$, but the wobble grows only like $$\sqrt{k}$$. So with enough answers the sign of $$p - w$$ decides the vote:

$$
\lim_{k \to \infty} P(\text{the vote is right}) = \begin{cases} 1 & \text{if } p > \max_j w_j \\ 0 & \text{if } p < \max_j w_j \end{cases}
$$

Here $$w_j$$ is the chance of wrong value number $$j$$. The right value must beat every single wrong value. It does not have to beat all of them together. This is a statement about very many answers; with 64, luck still has a say.

**Wrong answers that scatter.** Let $$p = 0.40$$, and let 20 wrong values share the other 0.60, so $$w = 0.03$$ each. With $$k = 64$$ the average lead is $$64 \times 0.37 = 23.7$$ votes, and the wobble is $$\sqrt{64 \times (0.43 - 0.37^2)} = 4.3$$ votes. A tie is more than five wobbles away. The exact chance that the vote is right is above 0.999, while one answer is right only 40% of the time.

How do we get an exact chance? Say the right value gets $$a$$ votes. Then the other $$64 - a$$ votes must fall so that each wrong value gets fewer than $$a$$. We add up the probability of every such outcome, and then we add over all $$a$$ from 1 to 64. The script `r1_part4_vote.py` does this sum without listing each outcome.

**Wrong answers that agree.** Keep $$p = 0.40$$, but let one tempting wrong value have $$w = 0.45$$. Five other values share the last 0.15.

Now the average lead is $$64 \times (-0.05) = -3.2$$ votes. The exact chance that the right value gets the most votes is 0.308, with a tie counted as a loss. That is lower than the 0.40 of one answer. This is question B again, at a larger size.

{{FIG:rk4_votes|In short: 64 answers, and 26 of them are right in both rows. When 38 wrong answers scatter over 20 values, the right value wins easily. When 29 wrong answers agree on one value, that value wins, 29 to 26.}}

{{SCENE:ds_r4_vote|64 sampled answers fall on a board with one square for each possible AIME answer, 000 to 999. The right answer gets 26 votes, about 40% of 64. If the wrong answers scatter, the green tower is the tallest by far. If 29 wrong answers land on one square, that tower wins and the vote is wrong. The counts are the expected counts of our worked example, rounded to whole votes, not a run of R1-Zero.}}

What does the jump from 71.0 to 86.7 tell us about R1-Zero? If the score is one vote on each problem, 26 of the 30 votes were right and 4 were wrong. The paper does not give the vote counts, or say what it does with a tie.

It may also average several votes. Table 5 gives the 1.5B distill 52.7% for cons@64, which would be 15.8 problems of 30. One vote for each problem cannot give that.

### Figure 2: the training curve {§Figure 2}

> [!PAPER] · Figure 2 · page 7
> [![Figure 2: AIME accuracy of DeepSeek-R1-Zero during training, a blue pass@1 curve and a red cons@16 curve over about 8,000 steps, with dashed lines for o1-0912 pass@1 and cons@64. The caption phrase about 16 responses is highlighted](/img/papers/deepseek-r1/p4-figure2.png)](/img/papers/deepseek-r1/p4-figure2.png)
>
> **What it says:** "AIME accuracy of DeepSeek-R1-Zero during training. For each question, we sample 16 responses and calculate the overall average accuracy to ensure a stable evaluation."
>
> **What it means:**
>
> The horizontal axis is RL steps; one step is one update of the model. At many points along the run, the authors sample 16 answers to each of the 30 AIME problems and score them. The blue curve is pass@1, the mean over all 16 answers. The red curve is the vote over the same 16 answers (cons@16). The two dashed lines are o1-0912's scores from Table 2.
>
> Look at the legend. The red curve is a vote of 16, not 64. The 86.7% of Table 2 is a vote of 64. The red curve ends at the same height, but the two numbers come from different votes.
>
> One thing does not fit. A single vote on each of 30 problems can only give steps of 3.33 points, such as 23.3 or 26.7. The red curve starts at 25.3, and 18 of its 35 points lie between such steps. So the authors averaged in some way that the paper does not describe.
>
> The blue curve rises fast in the first 3,000 steps and then more slowly. It also goes down at times. "Steady and consistent" describes the trend, not every point.

**How we read the plot.** The paper prints only the first and the last value of the blue curve. Every other value on this page we read off its plots. In v1 the figure is a picture, so our script finds the centre of each round marker in the pixels. In the later long version the figure is a vector drawing, so the PDF file holds the coordinates of each point.

The two readings of the same run agree within 3 steps and 0.1 points, so that is our reading error. The table of all points is in `results/r1_part4_plots_stdout.txt`. The first point is step 200, with 15.6%. The last point of v1 is step 8,400, with 71.0%.

### How noisy is one score?

Why 16 answers per problem? With 30 problems, one answer per problem gives a very noisy score. Our script prints how noisy:

```text
AIME decoding noise on 30 fixed questions (each question p(1-p) <= 0.25): 1 sample per question, standard error at most 9.1 points; 16 independent samples per question, at most 2.3 points (an upper bound; it leaves out the noise of which 30 questions were chosen)
```

A score with a standard error of 9 points cannot show a curve well. The paper only says that 16 answers "ensure a stable evaluation". The calculation below is ours, and it uses nothing but the rules for averages.

**Step 1: one grade.** A grade $$X$$ is 1 with chance $$p$$ and 0 otherwise. Its average is $$p$$. Its square is the same number, because $$1^2 = 1$$ and $$0^2 = 0$$, so the average of the square is also $$p$$. The variance is the average of the square minus the square of the average:

$$
\operatorname{Var}[X] = p - p^2 = p(1 - p) = \tfrac{1}{4} - \left(p - \tfrac{1}{2}\right)^2 \le \tfrac{1}{4} .
$$

The last form shows the limit. A square is never negative, so the variance is never more than 0.25. It reaches 0.25 only at $$p = 0.5$$, a fair coin. A question that the model gets right 90% of the time has only $$0.9 \times 0.1 = 0.09$$.

**Step 2: the whole score.** The score $$S$$ is the mean of $$n = 30 \times m$$ grades: 30 fixed questions, with $$m$$ independent answers each. Variances of independent grades add up. Dividing a sum by $$n$$ divides its variance by $$n^2$$. So the variance of the score is at most $$n \times 0.25 / n^2$$. The **standard error** is the square root of that, in the same unit as the score:

$$
\operatorname{SE}(S) = \frac{1}{30}\sqrt{\sum_{j=1}^{30} \frac{p_j(1 - p_j)}{m}} \;\le\; \sqrt{\frac{0.25}{30\,m}} .
$$

Here $$p_j$$ is the model's true rate on question $$j$$. Put in $$m = 1$$ and $$m = 16$$:

$$
\sqrt{\frac{0.25}{30}} = 0.091 , \qquad \sqrt{\frac{0.25}{30 \times 16}} = 0.023 .
$$

So the standard error from sampling falls from at most 9.1 points to at most 2.3 points. That is four times less, because $$\sqrt{16} = 4$$. A standard error is a typical miss, not the largest one: a miss of twice the size still happens now and then.

The same rule explains the bumps of the blue curve. The difference between two points has the noise of both, so its standard error is up to $$\sqrt{2} \times 2.3 = 3.2$$ points. Steps of 2 or 3 points up and down can be chance alone.

{{FIG:rk4_noise|In short: with 1 answer to each of 30 problems, one standard error of the score is at most 9.1 points. With 16 answers to each, it is at most 2.3 points. Four times narrower, because the square root of 16 is 4.}}

This number covers only the dice rolls of decoding. It says nothing about a second kind of noise: a different set of 30 questions would give a different score. More answers per question do not reduce that noise.

{{FIG:p4_fig2_sketch|The same run, redrawn from the coordinates in the PDF of the later version. Blue is pass@1 and orange is the vote of 16. Pass@1 is 15.6% at step 200 and 71.0% at step 8,400, where the v1 figure ends. At step 10,000 it is 77.3%. The vote stays at 86.7% from step 8,400 on.}}

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, later long version · §2.3 · pages 4 and 5
> [![Figure 1 of the later long version: on the left the AIME accuracy curve continued to 10,000 steps with a human participants line, on the right the response length curve rising to about 13,000 tokens with a jump after step 8,000](/img/papers/deepseek-r1/p4-later-fig1.png)](/img/papers/deepseek-r1/p4-later-fig1.png)
> [![The sentence of the later version: pass@1 on AIME 2024 jumping from an initial 15.6% to 77.9%](/img/papers/deepseek-r1/p4-later-779.png)](/img/papers/deepseek-r1/p4-later-779.png)
>
> **What it says:** in the later version ([arXiv v2](https://arxiv.org/abs/2501.12948v2), January 2026), training runs for 10,400 steps, and pass@1 goes "from an initial 15.6% to 77.9%". With the vote, "the model's performance can be further improved, achieving an accuracy of 86.7%".
>
> **What it means:**
>
> The v1 paper stops its curve at step 8,400, at 71.0%. The later version shows the same run continued for 2,000 more steps. The text gives 77.9% as the end, above o1-0912's 74.4%, and the Nature article gives the same 77.9%. The last point in the plot is step 10,000, with 77.3%. So the 77.9% most likely belongs to the final model at step 10,400.
>
> The dashed line is also new: the average score of human AIME participants, at 37.8%. R1-Zero crosses it for the first time at step 1,400, and stays above it from step 2,000. So the 71.0% of v1 was a point on a curve that was still going up, not a ceiling. The later version changes one more score of R1-Zero: GPQA Diamond is 75.8 there, not 73.3.
>
> The vote was different. It already stood at 86.7% at step 8,400, and it never got higher.

> [!TAKEAWAYS]
> - Pure RL took the model from 15.6% (step 200) to 71.0% (step 8,400) pass@1 on AIME 2024, with no supervised examples of reasoning. The later version trains to step 10,400 and reports 77.9%.
> - Pass@1 here is the mean grade of $$k$$ sampled answers (temperature 0.6, top-p 0.95), because greedy decoding of long answers repeats itself.
> - A vote of very many answers is right when the right value is more likely than every single wrong value. With 64 answers R1-Zero gets 86.7%, the value of 26 right votes on 30 problems. That is one more than o1-0912.
> - In Table 2, R1-Zero beats o1-0912 on AIME cons@64 and MATH-500 and is a little below on AIME pass@1 and GPQA Diamond. It is far below on LiveCodeBench (50.0 against 63.4) and Codeforces (1444 against 1843).
> - With 30 problems, the standard error of a score is up to 9.1 points for one answer each. For 16 answers each it is up to 2.3 points.
> - On our laptop run, a limit of 2,048 tokens cut off 96 of the distill's 160 answers. Its pass@1 (0.381) fell below the base model's (0.631). But our grader accepted 61 of its 64 finished answers, and the other three had the right roots in two boxes.

**Next:** [why the answers grew longer](r1-zero-longer-answers.md#the-self-evolution-process). Nobody asked the model for long answers, and still they grew more than tenfold.

<!--PAGE
slug: r1-zero-longer-answers
title: "R1-Zero: Why the Answers Grew Longer"
description: "No reward asked for length, yet answers grew from about 500 to over 10,000 tokens. The reasons, one equation for the drift, and the reflection words."
covers: "§2.2.4, Figure 3"
-->

The [page before this one](part-4-r1-zero-and-the-aha-moment.md) read the scores of R1-Zero, the model that DeepSeek trained from the base model with RL alone. This page reads what changed inside its answers. They grew much longer, and they started to doubt themselves. We ask what pushed them, and how much of the push came from thinking better.

## The self-evolution process {§2.2.4}

> [!PAPER] · §2.2.4 · page 7
> [![The Self-evolution Process paragraph, with initiating RL directly from the base model and without the influence of the supervised fine-tuning stage highlighted](/img/papers/deepseek-r1/p4-self-evolution.png)](/img/papers/deepseek-r1/p4-self-evolution.png)
>
> **What it says:** "By initiating RL directly from the base model, we can closely monitor the model's progression without the influence of the supervised fine-tuning stage."
>
> **What it means:**
>
> This is the scientific reason for R1-Zero. If you fine-tune on worked solutions first, the model copies their style: their length, their habits, their phrases. Then you cannot tell what RL added and what the examples added. Starting from the base model removes the examples, so they cannot explain a new habit.
>
> That does not leave the reward as the only cause. The form of the objective and the length limit also shape the answers, as we see below.
>
> There is one more possible source, and the next page comes back to it. The base model was pre-trained on a large part of the internet. A habit can appear during RL because RL made it more frequent, not because RL invented it.

> [!PAPER] · Figure 3 · page 8
> [![Figure 3: the average response length of DeepSeek-R1-Zero on the training set, rising from a few hundred tokens at step 0 to almost 10,000 tokens after 8,000 steps, with a pale band around the curve. The caption phrase naturally learns to solve reasoning tasks with more thinking time is highlighted](/img/papers/deepseek-r1/p4-figure3.png)](/img/papers/deepseek-r1/p4-figure3.png)
>
> **What it says:** "The average response length of DeepSeek-R1-Zero on the training set during the RL process. DeepSeek-R1-Zero naturally learns to solve reasoning tasks with more thinking time."
>
> **What it means:**
>
> This is the most famous curve of the paper. The vertical axis is the mean number of tokens in an answer, on the training questions. At the start the answers are about 530 tokens long. Near step 8,000 the mean is about 9,000. The pale band shows how much the length moves from step to step.
>
> The trend is close to a straight line, almost one more token for each step. It is not smooth. Averages taken every 500 steps stay between 5,000 and 6,000 tokens from step 4,500 to step 6,500. The drawn curve itself swings from about 3,650 to about 6,600 there.
>
> Nothing in the reward asks for length. The template asks for reasoning first and then an answer, each in its own tags. It does not say how to reason or how long.

> [!PAPER] · §2.2.4 · page 8
> [![The sentences after Figure 3, with not the result of external adjustments and hundreds to thousands of reasoning tokens highlighted](/img/papers/deepseek-r1/p4-thinking-time.png)](/img/papers/deepseek-r1/p4-thinking-time.png)
>
> **What it says:** the growth of thinking time "is not the result of external adjustments but rather an intrinsic development within the model". The computation "ranges from generating hundreds to thousands of reasoning tokens".
>
> **What it means:**
>
> "External adjustments" would be things like a reward for long answers, a rule "think for at least 2,000 tokens", or examples of long solutions. The authors used none. The model was free to write 50 tokens or 5,000 tokens. It chose to write more, step after step.
>
> "Test-time computation" (the words in the paper) is the compute spent while answering, as opposed to training. Normally the network runs once for each new token. (A trick called speculative decoding can accept several tokens in one run.) So a longer answer means more computing spent on the problem.

We read these lengths from the coordinates in the PDF of the later version, which draws the same run. The curve itself is smoothed by the authors. For the values every 500 steps, we average the points within 60 steps on each side. Around the change of the limit we use 50 steps on each side, so step 8,000 appears with two slightly different values:

```text
long version, Figure 1b: the smoothed length curve, mean of the points within 60 steps
  0: 529, 500: 1016, 1000: 1373, 1500: 1876, 2000: 2085, 2500: 3022, 3000: 3128, 3500: 3512, 4000: 4014, 4500: 5058, 5000: 5196, 5500: 5157, 6000: 5858, 6500: 5683, 7000: 7880, 7500: 8177, 8000: 8941, 8500: 11612, 9000: 12439, 9500: 13927, 10000: 12946
  around the change of the limit: 8000: 9040, 8100: 8343, 8200: 9218, 8300: 9533, 8400: 10851, 8500: 11610, 8600: 11354, 8700: 12597, 8800: 13249, 8900: 12730
  last point: step 10200, 13648 tokens
  steps 4,500 to 6,500, the drawn curve itself: lowest 3655 near step 4756, highest 6598 near step 5156
  straight-line fit up to step 8,200: 382 + 0.95 tokens per step
```

The reading error of the coordinates is far smaller than the wobble of the curve. That wobble is several hundred tokens within 100 steps, so take each value as "about".

{{FIG:p4_fig3_sketch|The average answer length, redrawn from the coordinates in the PDF of the later version, one point for every 500 steps. It goes from 529 tokens to about 8,900 near step 8,000. Then the length limit doubles, and the mean rises to about 11,600 near step 8,500.}}

### Why a correctness reward makes answers longer

Nobody rewarded length, yet length grew. Why? Think of a student whose tests are graded only on the final answer, with no marks for working. One week she checks her sums before she hands in. Her grades go up. Nobody told her to write more, but checking is now a habit, and her papers get longer.

RL may do the same thing, with numbers. GRPO samples a group of answers to each question ([Part 2](part-2-grpo.md)). Some answers check a step or try a second method, and that takes more tokens. One possible explanation of the growth is that such checks sometimes improve an answer. Our measurements cannot show how often checking helps, or whether it explains the growth.

GRPO gives each answer an advantage. That is its reward minus the group mean, divided by the group's standard deviation ([Equation 3 of the paper](part-2-grpo.md#equation-3-the-group-is-the-baseline)). If all rewards in a group are equal, the formula is 0/0. Code adds a tiny number to the bottom, so each advantage is 0 and the reward gives no push. The KL term of the objective can still change the model.

{{FIG:p4_group|One question, four sampled answers with made-up lengths. The two short answers are wrong (reward 0) and the two long ones are right (reward 1). The mean reward is 0.5 and the standard deviation 0.5 (dividing by G), so the advantages are -1, -1, +1, +1. The code in Part 2 divides by G-1, as PyTorch does by default, which gives -0.866 and +0.866; the direction of the update is the same. The update makes the two long answers more likely and the two short ones less likely.}}

Work the tiny example by hand. The rewards are 0, 0, 1, 1, with mean 0.5. Each reward is 0.5 away from the mean, so the standard deviation is 0.5.

The advantages are $$(0 - 0.5)/0.5 = -1$$ for the two wrong answers and $$(1 - 0.5)/0.5 = +1$$ for the two right ones. The update pushes up the probability of the tokens of the two right answers. If one of them holds the words "let me verify this", those tokens get an upward push too. It pushes down the tokens of the two wrong answers.

One step changes the model very little. But in this example the change has a direction: toward the longer answers. If longer answers keep winning, many small steps can add up. The reward has no cost per token, so nothing in it pushes back. The KL term keeps the model from moving too far from the reference policy, and the maximum length of an answer sets a hard limit.

### One equation for the drift

Can we say exactly when RL makes answers longer? Yes, for a small model of the process. This derivation is ours, not the paper's. It pretends that each whole answer has its own score, while a real update changes weights that all answers share.

Pretend that the model can write only a few whole answers. Answer $$i$$ has length $$L_i$$, advantage $$A_i$$ and chance $$p_i$$. An update of strength $$\eta$$ multiplies each chance by $$e^{\eta A_i}$$. Then it divides by the total $$Z$$, so that the chances add up to 1 again:

$$
p_i' = \frac{p_i\, e^{\eta A_i}}{Z}, \qquad Z = \sum_j p_j\, e^{\eta A_j} .
$$

This is what a small step does to a softmax when it raises the score of answer $$i$$ by $$\eta A_i$$. Now follow the mean length, in three moves.

1. For a small step, $$e^{\eta A_i} \approx 1 + \eta A_i$$. The total becomes $$Z \approx 1 + \eta\,\mathbb{E}[A]$$, where $$\mathbb{E}$$ is the average with the old chances.
2. The new mean length is $$\sum_i p_i' L_i \approx \big(\mathbb{E}[L] + \eta\,\mathbb{E}[A L]\big) / \big(1 + \eta\,\mathbb{E}[A]\big)$$.
3. For a small $$\eta$$, dividing by $$1 + \eta\,\mathbb{E}[A]$$ is the same as multiplying by $$1 - \eta\,\mathbb{E}[A]$$. Multiply out and drop the terms with $$\eta^2$$.

What is left is the covariance of advantage and length:

$$
\Delta\,\mathbb{E}[L] \;\approx\; \eta\,\big(\mathbb{E}[A L] - \mathbb{E}[A]\,\mathbb{E}[L]\big) = \eta\,\operatorname{Cov}(A, L) .
$$

The covariance is positive when long answers tend to have high advantages. So in this small model the rule is short. **Answers grow when the longer answers in a group win more often, and they shrink when the shorter ones do.** It is a first-order rule, and real GRPO updates need not follow it. The reward never mentions length. Length is carried along by whatever wins.

Check it on the four answers of the figure, with 300, 450, 1,200 and 1,500 tokens. Each has chance 1/4, so the mean length is 862.5 and the mean advantage is 0. Then $$\mathbb{E}[A L] = (-300 - 450 + 1200 + 1500)/4 = 487.5$$. With $$\eta = 0.1$$ the rule predicts 48.75 more tokens. The exact update gives 48.6 more.

Repeat this update, and the mean length keeps moving:

{{SCENE:ds_r4_drift|Four answers as blocks: the width is the chance, the height is the length. The glass plate is the mean length. At the start it lies at 862.5 tokens. One update lifts it by 48.6. After ten, the two long right answers take 88% of the width. Turn the rewards round, and the same rule makes the answers shorter.}}

Three honest notes complete the picture. The first one comes from DeepSeek itself.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, later long version · §2.1 · page 3
> [![The training details of R1-Zero in the later version, with sample 16 outputs with a maximum length of 32,768 tokens, before the 8.2k step and 65,536 tokens afterward, exhibit a significant jump at the 8.2k step and 10,400 steps highlighted](/img/papers/deepseek-r1/p4-later-limits.png)](/img/papers/deepseek-r1/p4-later-limits.png)
>
> **What it says:** for each question R1-Zero sampled "16 outputs with a maximum length of 32,768 tokens before the 8.2k step and 65,536 tokens afterward. As a result, both the performance and response length of DeepSeek-R1-Zero exhibit a significant jump at the 8.2k step". Training ran for "10,400 steps".
>
> **What it means:**
>
> The v1 paper does not give these settings; the later version does. They matter for Figure 3. An answer can only grow up to the length limit. At step 8,200 the authors doubled the limit for training answers, and they link the later rise to it.
>
> So one external adjustment did happen: the room to think was made larger. The steady climb before step 8,200 is the model's own. The rise after it may be partly the new room.
>
> In the plot this "jump" takes a few hundred steps. Pass@1 is 68.7% at step 8,000 and 67.7% at step 8,200. Then it is 71.0% at step 8,400 and 73.8% at step 8,600. The v1 figure ends at step 8,400, so its 71.0% was also measured after the limit doubled.

The second note is about the optimizer. In the GRPO of DeepSeekMath, the loss of each answer is averaged over its own tokens. A later study found that this average has a side effect.

> [!PAPER] Liu et al. (2025), Understanding R1-Zero-Like Training · §3.1 · page 6
> [![The response-level length bias bullet, with longer responses are penalized less due to their larger |o_i| and lengthier responses highlighted](/img/papers/deepseek-r1/p4-liu-length.png)](/img/papers/deepseek-r1/p4-liu-length.png)
>
> **What it says:** dividing the loss by the answer length $$|o_i|$$ creates a "response-level length bias". For a wrong answer (negative advantage), "longer responses are penalized less due to their larger $$|o_i|$$, causing the policy to prefer lengthier responses among incorrect ones."
>
> **What it means:**
>
> The penalty of a wrong answer is spread over its own tokens. A long answer has more tokens, so each of them feels less of it. Over many steps, this lets long wrong answers survive better than short wrong ones. For right answers it works the other way: a short right answer gets the stronger push per token.
>
> Liu et al. remove the division by $$|o_i|$$, and also the division by the standard deviation, and call the result Dr. GRPO. In their runs on a 1.5B model, the wrong answers became much shorter and the average benchmark score was similar. An appendix trains the same 1.5B base model on other data, a mix of 3,000 questions from ASDiv, MATH and older AIME exams. There, over three separate runs, Dr. GRPO also has better final accuracy.

The size of the effect follows from the objective in one move. In [DeepSeekMath, Equation 3](https://arxiv.org/abs/2402.03300), the reward part for answer $$i$$ is $$\frac{1}{G}\frac{1}{|o_i|}\sum_t \rho_{i,t} A_i$$. $$G$$ is the group size, and $$\rho_{i,t} = e^{\ell_{i,t} - \ell_{i,t}^{\text{old}}}$$ is the ratio of new to old probability of token $$t$$. We write $$\ell_{i,t}$$ for the log-probability $$\log \pi_\theta(o_{i,t} \mid q, o_{i,<t})$$ of that token.

Call this part $$J_{\text{reward}}$$; the full objective also has the KL term of Part 2, which we leave out here. How hard does this part push on one token? Take the slope with respect to $$\ell_{i,t}$$. The slope of an exponential is the exponential itself, so $$\rho_{i,t}$$ stays. At the first step on a new batch, the new and the old model are equal, so $$\rho_{i,t} = 1$$ and the clip is not active:

$$
\frac{\partial J_{\text{reward}}}{\partial \ell_{i,t}} = \frac{A_i\, \rho_{i,t}}{G\,|o_i|} = \frac{A_i}{G\,|o_i|} .
$$

Take two wrong answers with advantage $$-1$$ in a group of $$G = 16$$. One has 100 tokens and the other has 1,000. Each token of the short one is pushed with $$-1/1600 = -0.000625$$. Each token of the long one is pushed with $$-1/16000 = -0.0000625$$, ten times more gently. Added over all its tokens, each answer gets the same total, $$-0.0625$$. So the factor of ten is about one token, not about the chance of the whole answer.

{{FIG:rk4_spread|In short: two wrong answers get the same total penalty. In the answer of 100 tokens, each token gets 1/100 of it. In the answer of 1,000 tokens, each token gets only 1/1,000, so each of its tokens is pushed down ten times more gently.}}

So part of the growth in Figure 3 may come from this bias, and not only from "thinking more helps". We cannot say how large that part is. Equation 1 of the R1 paper is written for whole answers, and the paper does not say whether its training code divides by the length.

The third note is our own data. We can ask the question of the tiny example on real answers. Are the right answers longer or shorter than the wrong ones? In this section, "right" means accepted by our last-box grader.

```text
== Qwen2.5-Math-1.5B (base, R1-Zero template)
length (new tokens): mean 687, median 518; correct answers mean 502 (n=101), wrong answers mean 1005 (n=59), wrong and finished mean 739 (n=47)
length histogram, bins of 256 tokens: correct [23, 38, 18, 14, 7, 1, 0, 0], wrong [8, 11, 7, 9, 5, 4, 0, 15]; numpy agrees: True
GRPO view, groups with mixed results: positive-advantage answers mean length 609 (n=69), negative-advantage answers 785 (n=27)

== DeepSeek-R1-Distill-Qwen-1.5B
length (new tokens): mean 1834, median 2048; correct answers mean 1497 (n=61), wrong answers mean 2042 (n=99), wrong and finished mean 1865 (n=3)
length histogram, bins of 256 tokens: correct [0, 0, 0, 3, 13, 20, 10, 15], wrong [0, 0, 0, 0, 0, 0, 1, 98]; numpy agrees: True
GRPO view, groups with mixed results: positive-advantage answers mean length 1605 (n=37), negative-advantage answers 2048 (n=35)
```

At first sight both models say "shorter is better". The right answers are shorter on average: 502 against 1,005 tokens for the base model, and 1,497 against 2,042 for the distill. But these averages mix easy and hard problems. Easy problems have short answers that are mostly right, and hard ones have long answers that are mostly wrong.

GRPO never compares answers to two different problems. So we must take the covariance inside each group of 8, and then look at the groups. This changes the picture (`results/r1_part4_cov_stdout.txt`):

| model | groups with mixed results | right answers are longer in | mean covariance, in tokens |
|---|---|---|---|
| base model | 12 | 10 | +56.8 |
| distill | 9 | 0 | -178.1 |

Check one group by hand. On problem 132 the base model is right 6 times of 8. Its right answers have 336 tokens on average and its two wrong ones only 71. Let $$R$$ be the reward, 0 or 1, and $$p$$ the share of right answers. The covariance of $$R$$ with the length is $$p(1-p)$$ times the difference of the two means.

The advantage is $$A = (R - p)/\sqrt{p(1-p)}$$, so we divide by $$\sqrt{p(1-p)}$$. What is left is $$\operatorname{Cov}(A, L) = \sqrt{p(1-p)}$$ times the difference. That is $$\sqrt{0.75 \times 0.25} \times (335.7 - 71) = 114.6$$ tokens.

So for the base model, our "step 0", the accepted answers are longer on average in 10 of 12 mixed groups. In our simple model of the update, such groups push toward longer answers.

The grader matters here too. In these groups, 27 answers were graded wrong, and eight of them had no box and no `<answer>` tag. Six of those eight give the right result in plain words, and one of the six then goes on to code that fails. Another one of them is on problem 132, so 7 of its 8 answers were really right. Without those eight and the cut-off ones, 8 mixed groups are left, and the accepted answers are longer in all 8. With the rule of Part 6, they are longer in 9 of 10.

The distill shows the opposite, and for a dull reason. In its 9 mixed groups, every wrong answer is one that our limit cut off at 2,048 tokens. A cut-off answer is always the longest one and always graded wrong. A length limit therefore pushes toward shorter answers, which is why the limit of 32,768 tokens matters.

This is a snapshot of 20 problems and two fixed models, so it cannot prove how R1-Zero trained. Real training also changes shared weights, and then one answer's update can move another.

We also measured length, not checking. A longer answer can hold more steps, more formatting or plain repetition. So the base model's result fits the story "checking pays, and checking takes tokens", but it does not prove it.

{{FIG:p4_len_distill|Lengths of the distill's 160 answers in bins of 256 tokens. Of the 99 answers graded wrong, 98 sit in the last bin. Our 2,048-token limit cut off 96 of them, and the other three have both right roots, in two boxes. The 61 right answers spread from 768 tokens to the limit.}}

{{FIG:p4_len_base|Lengths of the base model's 160 answers with the R1-Zero template. 61 of the 101 right answers are shorter than 512 tokens. The 15 wrong answers in the last bin include the 12 that our limit cut off.}}

## Reflection and new approaches {§2.2.4}

> [!PAPER] · §2.2.4 · page 8
> [![The paragraph on sophisticated behaviors, with revisits and reevaluates its previous steps, exploration of alternative approaches and not explicitly programmed highlighted](/img/papers/deepseek-r1/p4-reflection.png)](/img/papers/deepseek-r1/p4-reflection.png)
>
> **What it says:** behaviours such as reflection, "where the model revisits and reevaluates its previous steps", and "the exploration of alternative approaches to problem-solving arise spontaneously". They are "not explicitly programmed".
>
> **What it means:**
>
> Reflection is the model reading its own work and asking whether it is right. In text it looks like "Wait, let me check that step" or "That gives a negative length, which is impossible". Exploring an alternative looks like "Alternatively, we could use the quadratic formula". Both are what a good student does on an exam.
>
> "Not explicitly programmed" is true in a narrow sense: the template of Table 1 does not ask for them, and no reward counts them ([Part 3](part-3-rewards-and-the-template.md#training-template)). The paper's earlier sentence says the authors avoided "mandating reflective reasoning" on purpose, so that they could watch what appears.

The v1 paper describes these behaviours but does not count them. The later version does.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-R1, later long version · Appendix C.2 · pages 38 and 39
> [![The paragraphs of Appendix C.2, with rises 5- to 7-fold, nearly absent during early training and significant spikes after step 8000 highlighted](/img/papers/deepseek-r1/p4-later-reflection.png)](/img/papers/deepseek-r1/p4-later-reflection.png)
> [![Figure 9 of the later version: on the left the frequency of reflection words rising from about 1,500 to between 5,000 and 14,000 over 10,000 steps; on the right the frequency of the word wait, near zero until step 4,000 and spiking above 1,400 after step 8,000](/img/papers/deepseek-r1/p4-later-fig9.png)](/img/papers/deepseek-r1/p4-later-fig9.png)
>
> **What it says:** the authors counted ten reflective words chosen by three people ("wait", "mistake", "however", "but", "retry", "error", "verify", "wrong", "evaluate", "check"). Their count "rises 5- to 7-fold compared to the start of training". The word "wait" "was nearly absent during early training, showed occasional usage between steps 4000-7000, and then exhibited significant spikes after step 8000."
>
> **What it means:**
>
> This is the evidence that the v1 paper lacked. The count was not zero at the start: the first point of the left plot, at step 200, is 1,480 words. During RL it rose 5 to 7 times.
>
> But a word is not yet a reflection. "But" and "however" stand in many sentences that check nothing. So the early points show that the words were there, not that the model checked its work. The next page has a stricter test.
>
> The word "wait" is a sharper story. It is almost never used for 4,000 steps, then rarely, then often after step 8,000. The highest point is 1,500, at step 8,600. Note that step 8,200 is also where the length limit doubled. The published curves cannot separate the two events.

There is a catch in the 5- to 7-fold rise, and the length curve shows it. We averaged the points of both plots, early and late. The reflection words go from 1,387 (steps 200 to 1,000) to 8,520 (after step 8,300), which is 6.1 times more. The answer length goes from 973 to 12,731 tokens, which is 13.1 times more.

The paper does not say what one point of the word plot counts. Suppose that each point counts the same number of answers, and that their lengths follow the length curve. Then there are about half as many reflection words **per token** at the end. The published data do not give the real rate.

A longer answer has more room for every word. So the raw count alone cannot show that the model reflects more densely. The late rise of "wait", from 0 to hundreds, is too large for this objection.

{{FIG:rk4_time|In short: the run of the later version on one line. Pass@1 is 15.6% at step 200, the first point. The word "wait" shows up between steps 4,000 and 7,000. At step 8,200 the length limit doubles from 32,768 to 65,536 tokens. The v1 curve ends at step 8,400, with 71.0%. Training ends at step 10,400, and the paper reports 77.9%.}}

Our run counts four phrases in every answer of both small models. Method 1 uses regular expressions; Method 2 splits the text into words and counts them with `collections.Counter`:

```python
REFLECT = {                                   # the four phrases we count; lower case, word boundaries
    'wait': r'\bwait\b',
    'let me check': r'\blet me check\b',
    'alternatively': r'\balternatively\b',
    're-evaluate': r'\bre-?evaluat\w*',
}


def reflect_m1(text):
    t = text.lower()
    return {k: len(re.findall(p, t)) for k, p in REFLECT.items()}


def reflect_m2(text):
    """Split into lower-case word tokens and count with Counter; the three-word phrase from runs of three tokens."""
    toks = re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower())
    c1 = Counter(toks)
    c2 = Counter(zip(toks, toks[1:], toks[2:]))
    return {'wait': c1['wait'], 'let me check': c2[('let', 'me', 'check')], 'alternatively': c1['alternatively'],
            're-evaluate': sum(n for w, n in c1.items() if w.startswith(('reevaluat', 're-evaluat')))}
```

`\b` in a regular expression means "word boundary", so `\bwait\b` counts "Wait," and "wait." but not "awaiting". Method 2 gets the same effect a different way: it cuts the text into words first, so "awaiting" is one word and never equals "wait". The two would differ on rare cases such as "wait-and-see", so we compare their totals.

```text
== Qwen2.5-Math-1.5B (base, R1-Zero template)
reflection words, total over 160 answers: Method 1 {'wait': 0, 'let me check': 0, 'alternatively': 0, 're-evaluate': 0}
                                              Method 2 {'wait': 0, 'let me check': 0, 'alternatively': 0, 're-evaluate': 0}, agree: True
per answer: wait 0.00, let me check 0.00, alternatively 0.00, re-evaluate 0.00
per 1,000 tokens: wait 0.00, let me check 0.00, alternatively 0.00, re-evaluate 0.00
answers with at least one "wait": 0/160
"wait" per answer: correct answers 0.00, wrong answers 0.00

== DeepSeek-R1-Distill-Qwen-1.5B
reflection words, total over 160 answers: Method 1 {'wait': 719, 'let me check': 77, 'alternatively': 208, 're-evaluate': 0}
                                              Method 2 {'wait': 719, 'let me check': 77, 'alternatively': 208, 're-evaluate': 0}, agree: True
per answer: wait 4.49, let me check 0.48, alternatively 1.30, re-evaluate 0.00
per 1,000 tokens: wait 2.45, let me check 0.26, alternatively 0.71, re-evaluate 0.00
answers with at least one "wait": 159/160
"wait" per answer: correct answers 3.00, wrong answers 5.41
```

{{FIG:p4_reflect|Reflection phrases per answer on the same 20 problems, 8 samples each. Each model got the prompt format that fits it. The base model with the R1-Zero template wrote none of the four phrases. The distill wrote "wait" 4.49 times per answer and "alternatively" 1.30 times. Neither model wrote "re-evaluate".}}

The two methods agree on every total. The contrast is total. In 160 answers, the base model never wrote "wait", "let me check" or "alternatively". The distill wrote "wait" 719 times, and 159 of its 160 answers contain at least one. Per 1,000 tokens that is 2.45 "wait"s, so the count is not only a side effect of longer answers.

The distill was trained on the 800k examples of R1's third stage, so it most likely copied the habit from them. An earlier checkpoint, Dev-2, wrote their reasoning. Where Dev-2 got the habit is less clear. Its first examples were written to contain reflection and checking, by the later version of the paper ([Part 5](part-5-the-r1-pipeline.md)). So the "wait" of this small model looks like the one in Table 3, but our run cannot trace it back to R1-Zero.

One more line is worth a look. The distill's answers graded wrong contain more "wait"s than its right ones: 5.41 against 3.00 per answer. But 96 of these 99 are long ones that our limit cut off, and they hold 532 of the 536 "wait"s.

Length explains only a part of the gap. Per 1,000 tokens it is still 2.65 against 2.00. And a cut-off answer is unfinished, not proven wrong, so this is no clean comparison of good and bad reasoning. Liu et al., on the next page, compare answers to the same question, which is the better test.

> [!TAKEAWAYS]
> - The mean answer grew from about 530 tokens to about 9,000 near step 8,000, with no length reward. The template asks for reasoning and then an answer, in tags, and sets no length.
> - In our small model of the update, the mean length changes by about the step size times the covariance of advantage and length. So answers grow there when longer answers win more often. Real GRPO updates need not follow this.
> - One outside change did happen: at step 8,200 the length limit doubled from 32,768 to 65,536 tokens. In the next few hundred steps, length and score both rose.
> - If the loss is averaged over each answer's own tokens, a long wrong answer is punished less per token (Liu et al.). The paper does not say whether R1-Zero's code does this.
> - In our run, the base model's accepted answers were longer than its rejected ones in 10 of 12 mixed groups. Averages over all problems hide this, because hard problems have long answers.
> - Reflection words rose 5 to 7 times during training, but the answers grew even more. The word "wait" appeared late.
> - The released 1.5B distill wrote "wait" in 159 of 160 answers, and its base model in none.

**Next:** [the aha moment](r1-zero-aha-moment.md#the-aha-moment). One answer of R1-Zero became famous. We read it line by line and solve its problem ourselves.

<!--PAGE
slug: r1-zero-aha-moment
title: "The Aha Moment, Solved by Hand"
description: "R1-Zero wrote Wait in the middle of its algebra. We solve the same problem step by step, find the trap, and ask if the aha moment was new."
covers: "§2.2.4, Table 3"
-->

R1-Zero learned from two simple rewards: a right answer and the right format. Still, [its answers grew long and full of second thoughts](r1-zero-longer-answers.md#reflection-and-new-approaches). This page looks at the most famous of these second thoughts. It also reads the two problems that pure RL left behind, the reason DeepSeek went on to build R1.

## The aha moment {§2.2.4, Table 3}

> [!PAPER] · §2.2.4 · page 8
> [![The Aha Moment paragraph, with intermediate version of the model and allocate more thinking time to a problem by reevaluating its initial approach highlighted](/img/papers/deepseek-r1/p4-aha.png)](/img/papers/deepseek-r1/p4-aha.png)
>
> **What it says:** an "aha moment" occurs in "an intermediate version of the model". In this phase, R1-Zero "learns to allocate more thinking time to a problem by reevaluating its initial approach".
>
> **What it means:**
>
> "Intermediate version" means a checkpoint from the middle of training, not the final model. The authors read its answers and found one where the model stops, says it has found a problem, and starts again.
>
> The key words are "reevaluating its initial approach". Many answers check a number. This one doubts its whole plan. Here is the answer itself.

> [!PAPER] · Table 3 · page 9
> [![Table 3: the question If a > 1, then the sum of the real solutions of sqrt(a - sqrt(a + x)) = x is equal to, and the response that squares both sides, reaches a quartic, then writes Wait, wait. Wait. That's an aha moment I can flag here, and restarts step by step. The aha sentence and reevaluate this step-by-step are highlighted](/img/papers/deepseek-r1/p4-table3.png)](/img/papers/deepseek-r1/p4-table3.png)
>
> **What it says:** the question is "If $$a > 1$$, then the sum of the real solutions of $$\sqrt{a - \sqrt{a + x}} = x$$ is equal to". The model squares twice and reaches $$x^4 - 2ax^2 - x + (a^2 - a) = 0$$. Then: "Wait, wait. Wait. That's an aha moment I can flag here. Let's reevaluate this step-by-step to identify if the correct sum can be ..."
>
> **What it means:**
>
> Read the response as a story. The model starts with the standard move: square both sides to remove a square root. It moves the inner root to one side and squares again. Now it has a polynomial of degree four, a quartic. The dots hide some lines. Then it stops, and the tone changes: "Wait, wait. Wait." It even names what is happening, in words a person would use.
>
> The caption calls this "an anthropomorphic tone": the model talks like a person. Nobody wrote "Wait" into a training example for R1-Zero; it had no supervised reasoning fine-tuning before RL. Its pretraining text surely held some written-out maths, but no one fine-tuned it on reasoning traces. The natural reading is that such tokens led to right answers often enough, and the reward made them more likely. The paper does not test this for the word itself.
>
> The table cuts the answer with "..." at the most interesting moment. It never shows the final answer. So, what was the model working on, and what is the right answer? We can solve it ourselves.

### Solve it yourself

The model's first path hides a trap, and it helps to see it. Here are the steps, with the reason for each.

{{FIG:p4_aha_steps|The six steps: square, square again, get a quartic with no x-cubed term, factor it into two quadratics, test the four candidates in the first equation, and keep the one that works: x = (sqrt(4a - 3) - 1) / 2.}}

**Step 1: square once.** A square root is never negative, so the right side $$x$$ must be at least 0. Squaring gives

$$
a - \sqrt{a + x} = x^2 \quad\Longrightarrow\quad \sqrt{a + x} = a - x^2 .
$$

The left side is again a square root, so we also need $$a - x^2 \ge 0$$.

**Step 2: square again.**

$$
a + x = (a - x^2)^2 = a^2 - 2a x^2 + x^4 \quad\Longrightarrow\quad x^4 - 2a x^2 - x + (a^2 - a) = 0 .
$$

This is the quartic of Table 3. The model got this far.

**Step 3: the trap.** The quartic has no $$x^3$$ term. By Vieta's rule, the four roots of $$x^4 + c_3 x^3 + \dots = 0$$ add up to $$-c_3$$.

The rule comes from multiplying out. A quartic with the roots $$r_1, r_2, r_3, r_4$$ is a product of four brackets. To get an $$x^3$$, take $$x$$ from three brackets and $$-r$$ from the fourth, and do this once for each root:

$$
(x - r_1)(x - r_2)(x - r_3)(x - r_4) = x^4 - (r_1 + r_2 + r_3 + r_4)\,x^3 + \dots
$$

Here $$c_3 = 0$$, so the four roots add up to 0. A hurried solver writes "the sum is 0" and stops. That answer is wrong, because squaring adds false roots.

> [!DEFINITION] Extraneous root
> A value that solves an equation you got by squaring, but not the equation you started with. Squaring forgets signs: $$x = -2$$ does not solve $$x = 2$$, but it solves $$x^2 = 4$$. Every root found after squaring must be checked in the first equation.

**Step 4: factor.** The unknown $$x$$ appears with the powers 4, 2 and 1, which is hard. The letter $$a$$ appears only with the powers 2 and 1, which is easy. So read the quartic as a quadratic in $$a$$, and collect its terms:

$$
a^2 - (2x^2 + 1)\,a + (x^4 - x) = 0 .
$$

The quadratic formula needs the discriminant, the part under its square root. It is $$(2x^2 + 1)^2 - 4(x^4 - x) = 4x^4 + 4x^2 + 1 - 4x^4 + 4x = (2x + 1)^2$$, a perfect square. So the root disappears:

$$
a = \frac{(2x^2 + 1) \pm (2x + 1)}{2} \quad\Longrightarrow\quad a = x^2 + x + 1 \ \text{ or } \ a = x^2 - x .
$$

Move everything to one side in each case, and the quartic splits into two quadratics in $$x$$:

$$
(x^2 + x + 1 - a)\,(x^2 - x - a) = 0 .
$$

**Step 5: check the four candidates.** The second factor gives $$x^2 = x + a$$, so $$a - x^2 = -x$$. Step 1 needs $$a - x^2 \ge 0$$, so $$x \le 0$$, and also $$x \ge 0$$. Only $$x = 0$$ is left, and then $$a = 0$$, which breaks $$a > 1$$. Both roots of the second factor are false.

The first factor gives $$x = \frac{-1 \pm \sqrt{4a - 3}}{2}$$. The minus sign gives a negative $$x$$, which is false. The plus sign gives a positive $$x$$, because $$4a - 3 > 1$$ when $$a > 1$$. It also passes the second condition of Step 1: here $$x^2 = a - x - 1$$, so $$a - x^2 = x + 1$$, which is positive.

**Step 6: the answer.** There is exactly one real solution, so the "sum" is that one root:

$$
x = \frac{\sqrt{4a - 3} - 1}{2} .
$$

Check it with $$a = 3$$: $$x = (\sqrt{9} - 1)/2 = 1$$, and $$\sqrt{3 - \sqrt{3 + 1}} = \sqrt{3 - 2} = 1$$. It works.

Now put all four candidates for $$a = 3$$ into the left side of the first equation. This shows what squaring did to each one:

| candidate $$x$$ | $$\sqrt{3 + x}$$ | left side $$\sqrt{3 - \sqrt{3 + x}}$$ | equal to $$x$$? |
|---|---|---|---|
| 1 | 2 | 1 | yes |
| -2 | 1 | 1.4142 | no |
| 2.3028 | 2.3028 | 0.8350 | no |
| -1.3028 | 1.3028 | 1.3028 | no, only the sign is wrong |

The last row is the clearest one. The left side is 1.3028 and $$x$$ is -1.3028. Their squares are equal, so squaring made a false statement true.

The scene shows the same four candidates before and after each squaring:

{{SCENE:ds_r4_roots|The two sides of the equation for a = 3, as a pair of posts for each candidate. Green pairs are equal. In the first equation only x = 1 works. Squaring once also makes the pair of -1.3028 equal, because the sign is lost. Squaring twice makes all four pairs equal, so the quartic has three false roots.}}

**A second way to see that there is one solution.** Look at the two sides as curves. When $$x$$ grows, the right side $$x$$ goes up. The left side goes down, because a larger $$x$$ makes the inner root larger, and we subtract it. A falling curve and a rising line can meet at most once.

They do meet. At $$x = 0$$ the left side is $$\sqrt{a - \sqrt{a}}$$, which is above 0 when $$a > 1$$. At $$x = a^2 - a$$ the inner root is $$a$$, so the left side is 0, and the right side is above it. So there is exactly one crossing. This is also why the question says $$a > 1$$.

**Method 1: by hand in Python.** Build the four candidates from the two quadratics, then keep only those that pass the first equation:

```python
def candidates(a):
    """The quartic is a quadratic in a:  a^2 - (2x^2 + 1) a + (x^4 - x) = 0.
    Its discriminant is (2x^2 + 1)^2 - 4(x^4 - x) = 4x^2 + 4x + 1 = (2x + 1)^2, a perfect square, so
    a = x^2 + x + 1  or  a = x^2 - x.  Each one is a quadratic in x with two roots: four candidates in all."""
    out = []
    d1 = 4 * a - 3                                   # x^2 + x + (1 - a) = 0
    if d1 >= 0:
        out += [(-1 + math.sqrt(d1)) / 2, (-1 - math.sqrt(d1)) / 2]
    d2 = 4 * a + 1                                   # x^2 - x - a = 0
    if d2 >= 0:
        out += [(1 + math.sqrt(d2)) / 2, (1 - math.sqrt(d2)) / 2]
    return out


def satisfies_original(a, x):
    """x is a root of the quartic. It solves sqrt(a - sqrt(a + x)) = x if both squarings can be undone:
    x >= 0 undoes the first one, and a - x^2 >= 0 undoes the second."""
    return x >= 0 and a - x * x >= 0
```

Every candidate already solves the quartic, so only the signs are left to check. Each condition undoes one squaring. We do not put $$x$$ into the first equation with rounded numbers. For $$a$$ just above 1, such as 1.00000001, rounding would throw the true root away.

**Method 2: with SymPy and NumPy.** SymPy expands and factors the quartic for any $$a$$, and solves the first equation for $$a = 3$$. `numpy.roots` finds the four roots of the quartic numerically. Then SymPy checks the answer for every $$a > 1$$ by substitution. We write $$a$$ through $$u = \sqrt{4a - 3} - 1 > 0$$, so that every square root becomes a plain expression.

```text
equation: sqrt(a - sqrt(a + x)) = x, with a > 1
after squaring twice (sympy): Eq(a**2 - 2*a*x**2 - a + x**4 - x, 0)
factored (sympy):             Eq((-a + x**2 - x)*(-a + x**2 + x + 1), 0)
sum of the 4 quartic roots (Vieta, minus the x^3 coefficient): 0  <- the tempting wrong answer
a = 3: Method 1 candidates [1.0, -2.0, 2.3028, -1.3028], kept [1.0]
        numpy.roots [2.3028, 1.0, -1.3028, -2.0], sum +0.0000; formula (sqrt(4a-3)-1)/2 = 1.0000
a = 7: Method 1 candidates [2.0, -3.0, 3.1926, -2.1926], kept [2.0]
        numpy.roots [3.1926, 2.0, -2.1926, -3.0], sum -0.0000; formula (sqrt(4a-3)-1)/2 = 2.0000
a = 13: Method 1 candidates [3.0, -4.0, 4.1401, -3.1401], kept [3.0]
        numpy.roots [4.1401, 3.0, -3.1401, -4.0], sum +0.0000; formula (sqrt(4a-3)-1)/2 = 3.0000
a = 2.5: Method 1 candidates [0.8229, -1.8229, 2.1583, -1.1583], kept [0.8229]
        numpy.roots [2.1583, 0.8229, -1.1583, -1.8229], sum -0.0000; formula (sqrt(4a-3)-1)/2 = 0.8229
sympy solve for a = 3: [1]
sympy: a + X = (u + 2)**2/4  so sqrt(a + X) = u/2 + 1 ; a - sqrt(a + X) = u**2/4  so the left side = u/2  and X = u/2
sympy check: left side - X = 0  for every a > 1
answer: the only real solution is x = (sqrt(4a - 3) - 1)/2, so the sum is (sqrt(4a - 3) - 1)/2
```

![Terminal output of r1_part4_aha_math.py: the quartic, its factors, the candidates and the one kept root](/img/papers/deepseek-r1/r1_part4_aha_math-run.png)

Read the lines for $$a = 3$$. The quartic has four real roots: 2.3028, 1, -1.3028 and -2. NumPy says they add up to 0, exactly as Vieta says. Only 1 passes the first equation. The same happens for $$a = 7$$ (kept: 2) and $$a = 13$$ (kept: 3), as the formula says.

{{FIG:sk4_roots|In short: for a = 3 the quartic has four roots, 2.3028, 1, -1.3028 and -2. They sum to 0. Only 1 passes the test in the first equation, so the sum of the real solutions is 1.}}

The last SymPy line shows that the left side minus our answer is 0 for every $$a > 1$$. So the right answer is $$\frac{\sqrt{4a - 3} - 1}{2}$$, and "0" was the trap.

Was this trap the reason for the "Wait"? The paper does not say so. After the quartic come dots, and then the "Wait". The model starts again from the first equation, squares once and isolates the inner root. The excerpt ends as it thinks about squaring again.

It does not show the model using Vieta, writing a sum of 0, or finding the false roots. All we can say is this: squaring leads to a tidy quartic with an easy wrong sum. Some lines after it, the model chose to go back to the start.

We do not know how the answer ended, because the table cuts it. Doubt at that point was a good idea.

### A real "Wait" from our run

Here is one real "Wait" from the distill on our MATH-500 problems, copied from its output:

```text
== a real "Wait" (distill, problem 20: 'Evaluate $(1+2i)6-3i$.', sample 2, 1579 tokens, final answer '6 + 9i', correct True)
Another thought: if I were to write this out in terms of real and imaginary parts, the expression is (1*6 - 2i*6) - 3i, which is (6 - 12i) - 3i. Wait, hold on, that's a different approach. Is that correct?

Wait, no, that's not right. Because when you have (1 + 2i)*6, it's 6*(1) + 6*(2i) = 6 + 12i. Then subtracting 3i, so 6 + 12i - 3i. So, that's 6 + (12i - 3i) = 6 + 9i. But if I distribute the multiplication first, maybe I can see another way. Let's think about it: 1*6 is 6, 2i*6 is 12i, so that's 6 + 12i. Then subtract 3i, so 6 + 12i - 3i is 6 + 9i.
```

The problem is one line: evaluate $$(1+2i)6 - 3i$$. The model already had the right answer, $$6 + 9i$$, a few paragraphs earlier. Here it tries "another thought" and makes a sign error: it writes $$(1 \cdot 6 - 2i \cdot 6)$$ where a plus belongs. The next sentence doubts the step. The one after rejects it ("that's not right") and redoes the product.

That is reflection in miniature: an error, a doubt, a repair. It also shows the cost. This answer used 1,579 tokens for a sum a person does in one line. Here the habit also ran on an easy problem.

{{FIG:rk4_loop|In short: reflection as a loop, with the real lines of our run. The model writes a step with a wrong sign, doubts it, rejects it, and does the product again. The answer 6 + 9i comes out right, after 1,579 tokens.}}

> [!PAPER] · §2.2.4 · page 8
> [![The second Aha Moment paragraph, with we simply provide it with the right incentives highlighted](/img/papers/deepseek-r1/p4-aha-incentives.png)](/img/papers/deepseek-r1/p4-aha-incentives.png)
>
> **What it says:** "rather than explicitly teaching the model on how to solve a problem, we simply provide it with the right incentives, and it autonomously develops advanced problem-solving strategies."
>
> **What it means:**
>
> This is the lesson the authors draw. Supervised learning tells the model what to write. R1-Zero gets rewards for a right answer and for the format. Neither reward says how to solve the problem. If a habit helps, the habit can grow.
>
> The sentence is strong, and the next section asks how strong. "Develops" can mean two things. It can mean the model invented the habit. Or it can mean the habit was already there, rarely used, and the reward made it common. The evidence after the paper points more to the second.

### Was the aha moment new?

In the months after the paper, several groups studied R1-Zero-style training in the open. The most direct test came from Sea AI Lab.

> [!PAPER] Liu et al. (2025), Understanding R1-Zero-Like Training · §2.3 · page 4
> [![Section 2.3 of Liu et al., Aha Moment Already Appears in Base Models Including DeepSeek-V3-Base, with already exhibit self-reflection keywords, DeepSeek-V3-Base also generates a decent amount of self-reflections and not positively correlated with higher accuracy highlighted](/img/papers/deepseek-r1/p4-liu-aha.png)](/img/papers/deepseek-r1/p4-liu-aha.png)
>
> **What it says:** earlier studies suggested "there may not be Aha moment" in open replications, because the base models "already exhibit self-reflection keywords". Liu et al. ran DeepSeek-V3-Base itself on the 500 MATH questions with the R1 template: "DeepSeek-V3-Base also generates a decent amount of self-reflections". In R1-Zero, self-reflection is more frequent, but "not positively correlated with higher accuracy".
>
> **What it means:**
>
> This is the base model of R1-Zero, before any RL. It already writes "wait" and even "aha" sometimes. So RL did not invent reflection. It found it in the base model and made it more common.
>
> Liu et al. count with strict phrases such as "double-check" and a language-model check. They leave out "wait", because it gives many false hits. So their counts and DeepSeek's 5- to 7-fold rise do not measure the same thing.
>
> The second finding is more surprising. In R1-Zero's answers, reflection did not reliably mean more right answers. Is that only because hard problems cause more reflection? No: Liu et al. sampled 100 answers to each chosen question. Then they compared answers with and without reflection to the same question (their Appendix F).
>
> In nearly half of the comparisons, reflection did not go with higher accuracy. This still shows no cause. A try that is going badly may be the one that starts to doubt itself.
>
> So the fair statement is this. Pure RL with rewards for the answer and the format made reflection and long thinking common, and the scores rose with them. Whether RL created the ability, or only brought out an ability the base model had, is not settled by the paper. The evidence so far points to the second.

Our small run adds one data point. With the R1-Zero template, temperature 0.6 and 2,048 tokens, the base model Qwen2.5-Math-1.5B wrote "wait" in none of 160 answers. The distill wrote it in 159. Liu et al. report some self-reflection for Qwen2.5-Math-1.5B too, counted over 500 questions and several temperatures, with keywords and a language-model check.

And our base model did check its work at times without these words. On problem 244, one answer writes "Verify the solution" and works out the missing angle. So these counts show who uses the word "wait", not how often a model really reflects.

## Drawback of DeepSeek-R1-Zero {§2.2.4}

> [!PAPER] · §2.2.4 · page 9
> [![The Drawback of DeepSeek-R1-Zero paragraph, with poor readability and language mixing highlighted](/img/papers/deepseek-r1/p4-drawback.png)](/img/papers/deepseek-r1/p4-drawback.png)
>
> **What it says:** R1-Zero "struggles with challenges like poor readability, and language mixing". To make the reasoning readable, the authors build DeepSeek-R1, which uses "RL with human-friendly cold-start data".
>
> **What it means:**
>
> The reward checks two things: the final answer and the tags. It does not read the thinking in between. So the thinking can be messy and still earn full reward. Nothing pushes it to be clear, short or in one language.
>
> Think of scratch paper in an exam. Nobody grades it, so you write half sentences, arrows and crossed-out sums. R1-Zero's thinking is scratch paper written by a model that saw Chinese and English in pre-training. If a Chinese word is the likely next token in the middle of an English sentence, nothing stops it.

> [!DEFINITION] Language mixing
> Switching between languages inside one answer, for example an English question and a chain of thought that moves between English and Chinese. The final answer can still be right. The problem is for the person who reads the thinking.

> [!PAPER] · §2.3.1 · page 10
> [![The Readability bullet of section 2.3.1, with often not suitable, mix multiple languages and lack markdown formatting highlighted](/img/papers/deepseek-r1/p4-readability.png)](/img/papers/deepseek-r1/p4-readability.png)
>
> **What it says:** "A key limitation of DeepSeek-R1-Zero is that its content is often not suitable for reading. Responses may mix multiple languages or lack markdown formatting to highlight answers for users."
>
> **What it means:**
>
> Readability is the reason DeepSeek-R1 exists. A model that thinks well but cannot be read is a research result, not a product. Users want to follow the reasoning, check it and trust it.
>
> The fix comes in two parts, both in [Part 5](part-5-the-r1-pipeline.md). First, a few thousand readable long answers are used to fine-tune the base model before RL (the "cold start"). Second, a language consistency reward is added during RL: the share of words in the target language.

We looked for language mixing in our run: 0 of 160 answers from either model contain a Chinese, Japanese or Korean character. This check would miss a mix of two languages with the same alphabet. The result is no surprise. The distill learned from the 800k examples, and for those the authors "filtered out chain-of-thought with mixed languages" (page 10). The base model had no RL, and it was given English questions.

Why did R1-Zero mix? Two causes are likely: its base model learned several languages, and no reward checked the language of the thinking. In a later test on a 7B model, DeepSeek added such a reward, and the language stayed consistent ([Part 5](r1-reasoning-rl-and-rejection-sampling.md)). Our run cannot reproduce the mixing.

> [!TAKEAWAYS]
> - The "aha moment" is one answer from a checkpoint in the middle of training. The model reaches a quartic, writes "Wait, wait. Wait.", and starts again. The table cuts the answer before its end.
> - The question holds a real trap, though the excerpt does not show the model falling into it. The quartic's four roots sum to 0, but only one root, $$(\sqrt{4a - 3} - 1)/2$$, solves the first equation.
> - Squaring forgets signs. Every root found after squaring must be checked in the first equation.
> - In our run, one "Wait" repaired a sign error, at a cost of 1,579 tokens for a one-line sum.
> - The base model already reflected sometimes, before any RL (Liu et al.). RL made the habit common; the paper does not show that RL created it.
> - R1-Zero's thinking can be hard to read and can mix languages. Its base model knows several languages, and no reward checked the language or the style of the thinking.

**Next:** [Part 5, the R1 pipeline](part-5-the-r1-pipeline.md). Four stages aim to keep the skill of R1-Zero and to make its thinking more readable.

## The paper and the code

[Paper, v1 of January 2025](https://arxiv.org/abs/2501.12948v1) · [Long version, v2](https://arxiv.org/abs/2501.12948v2) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)

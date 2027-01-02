---
title: "Optimizers Before Meta-Harness, and What They See"
label: "Background 3"
order: 3
description: "OPRO reads scores, TextGrad reads criticism, GEPA reads traces, AlphaEvolve changes code. Six methods that let a language model improve prompts and programs, compared by one question: what does the optimizer see?"
covers: "OPRO (2023), TextGrad (2024), GEPA (2025), AlphaEvolve (2025), TTT-Discover (2026); Meta-Harness §4.1, Table 1, Appendix E"
date: 2026-10-18
tags: [meta-harness, harness, agents, react, prompt-optimization, dspy, history]
---

Your prompt scores 75%. You ask a language model to write a better one. What do you show it: only the score, the wrong answers, or every line of every run?

Several methods answer this question in different ways. They all use a language model as an **optimizer**: it writes a candidate, a program scores the candidate, and the model writes the next one. This page walks through them in order, because Meta-Harness is built against them. For small experiments we reuse the three harnesses from [What a Harness Is](background-what-a-harness-is.md). They label 60 bank questions with zero-shot, few-shot and retrieval prompts.

<figure class="fig"><svg viewBox="0 0 790 204" role="img" aria-label="Timeline: ReAct 2022, OPRO and DSPy 2023, TextGrad 2024, GEPA, AlphaEvolve and ACE 2025, TTT-Discover and Meta-Harness 2026."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="axis" x1="30.0" y1="96.0" x2="770.0" y2="96.0" marker-end="url(#ah)"/><circle class="s1" cx="62" cy="96" r="8"/><text class="t-title" x="62.0" y="40.0" text-anchor="middle">2022</text><text class="t-note" x="62.0" y="64.0" text-anchor="middle">ReAct</text><text class="t-muted" x="62.0" y="124.0" text-anchor="middle">think, act,</text><text class="t-muted" x="62.0" y="141.0" text-anchor="middle">observe, repeat</text><circle class="s2" cx="172" cy="96" r="8"/><text class="t-title" x="172.0" y="40.0" text-anchor="middle">2023</text><text class="t-note" x="172.0" y="64.0" text-anchor="middle">OPRO, DSPy</text><text class="t-muted" x="172.0" y="124.0" text-anchor="middle">an LLM rewrites</text><text class="t-muted" x="172.0" y="141.0" text-anchor="middle">the prompt</text><circle class="s2" cx="282" cy="96" r="8"/><text class="t-title" x="282.0" y="40.0" text-anchor="middle">2024</text><text class="t-note" x="282.0" y="64.0" text-anchor="middle">TextGrad</text><text class="t-muted" x="282.0" y="124.0" text-anchor="middle">feedback as a</text><text class="t-muted" x="282.0" y="141.0" text-anchor="middle">"gradient" in words</text><circle class="s2" cx="392" cy="96" r="8"/><text class="t-title" x="392.0" y="40.0" text-anchor="middle">2025</text><text class="t-note" x="392.0" y="64.0" text-anchor="middle">GEPA, AlphaEvolve</text><text class="t-muted" x="392.0" y="124.0" text-anchor="middle">reflect on traces;</text><text class="t-muted" x="392.0" y="141.0" text-anchor="middle">evolve code</text><circle class="s1" cx="502" cy="96" r="8"/><text class="t-title" x="502.0" y="40.0" text-anchor="middle">2025</text><text class="t-note" x="502.0" y="64.0" text-anchor="middle">ACE</text><text class="t-muted" x="502.0" y="124.0" text-anchor="middle">a context that</text><text class="t-muted" x="502.0" y="141.0" text-anchor="middle">grows and is curated</text><circle class="s2" cx="612" cy="96" r="8"/><text class="t-title" x="612.0" y="40.0" text-anchor="middle">2026</text><text class="t-note" x="612.0" y="64.0" text-anchor="middle">TTT-Discover</text><text class="t-muted" x="612.0" y="124.0" text-anchor="middle">train the model</text><text class="t-muted" x="612.0" y="141.0" text-anchor="middle">during the search</text><circle class="s3" cx="722" cy="96" r="8"/><text class="t-title" x="722.0" y="40.0" text-anchor="middle">2026</text><text class="t-note" x="722.0" y="64.0" text-anchor="middle">Meta-Harness</text><text class="t-muted" x="722.0" y="124.0" text-anchor="middle">search over the</text><text class="t-muted" x="722.0" y="141.0" text-anchor="middle">whole harness code</text><rect class="s1" x="30" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="46.0" y="190.0" text-anchor="start">harnesses built by hand</text><rect class="s2" x="233.6" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="249.6" y="190.0" text-anchor="start">optimizers that search</text><rect class="s3" x="430.0" y="181" width="10" height="10" rx="2"/><text class="t-tick" x="446.0" y="190.0" text-anchor="start">the paper</text></svg><figcaption>From 2022 to 2026. ReAct (2022) and ACE (2025) are harnesses that people designed. OPRO, DSPy, TextGrad, GEPA, AlphaEvolve and TTT-Discover search for better prompts or programs. Meta-Harness (2026) searches over the whole harness program.</figcaption></figure>

## Optimizers that rewrite text

The first three methods improve text, such as a prompt.

### OPRO: a list of past tries and their scores

> [!PAPER] Yang et al. (2023), OPRO · Abstract
> [![The OPRO abstract: the LLM generates new solutions from a prompt that contains earlier solutions with their values; new solutions are scored and added](/img/papers/meta-harness/pb-opro-abstract.png)](/img/papers/meta-harness/pb-opro-abstract.png)
>
> **What it says:** "In each optimization step, the LLM generates new solutions from the prompt that contains previously generated solutions with their values, then the new solutions are evaluated and added to the prompt for the next optimization step."
>
> **What it means:**
>
> Imagine a student who must guess a number and hears only "warmer" or "colder". After a few guesses, a list of guesses and answers is enough to aim better. OPRO gives a language model such a list: earlier prompts and their accuracies. The model sees which prompts scored well and writes a new one in their style.
>
> No gradient is computed. The optimizer sees the best 20 prompts with their scores, and three random training examples. It does not see which answers were wrong, or why.

> [!PAPER] Yang et al. (2023), OPRO · §2.2
> [![OPRO's optimization trajectory: past solutions and their scores sorted in ascending order inside the meta-prompt](/img/papers/meta-harness/pb-opro-trajectory.png)](/img/papers/meta-harness/pb-opro-trajectory.png)
>
> **What it says:** The meta-prompt holds the "optimization trajectory", which "includes past solutions and their optimization scores, sorted in the ascending order".
>
> **What it means:**
>
> The **meta-prompt** is the prompt for the optimizer model, not for the task model. Sorting from worst to best puts the best tries last, nearest to where the model starts writing. The order also shows a direction: further down means better.
>
> Here is such a meta-prompt, built from our own three harnesses. Each "instruction" is a short description of one harness, and the number is its real accuracy on the 1.5B model. We left out the training examples. We also reuse our test scores here, only to show the format; a real search must use a separate search set:

```text
== 3. An OPRO-style meta-prompt built from our three harnesses (sorted from low to high score)
  | Here are earlier instructions with their accuracy. Higher is better.
  | 
  | Instruction: Show only the list of labels.
  | Accuracy: 73.3
  | 
  | Instruction: Show one fixed example question for each label.
  | Accuracy: 75.0
  | 
  | Instruction: Show the 6 most similar labelled questions from memory.
  | Accuracy: 78.3
  | 
  | Write a new instruction that is different from all of the above and has a higher accuracy.
```

An optimizer model would now write a fourth instruction. Look at what it cannot know from this text. It cannot see which 13 questions retrieval still gets wrong, or that TF-IDF brought in "freeze my card" for an activation question. The score is one number for 60 questions. This is what the Meta-Harness paper means when it says that earlier optimizers "compress feedback too aggressively".

### TextGrad: criticism as a gradient

> [!PAPER] Yuksekgonul et al. (2024), TextGrad · §2
> [![TextGrad's Textual Gradient Descent: like gradient descent, but the update is an LLM call that incorporates written criticisms into a new variable](/img/papers/meta-harness/pb-textgrad-tgd.png)](/img/papers/meta-harness/pb-textgrad-tgd.png)
>
> **What it says:** Gradient descent subtracts the gradient, $$\theta_{\text{new}} = \theta - \partial \mathcal{L} / \partial \theta$$. TextGrad uses "Textual Gradient Descent (TGD)": an LLM gets the criticisms of a variable $$x$$ and is asked to "Incorporate the criticisms, and produce a new variable."
>
> **What it means:**
>
> In normal training, a **gradient** tells each weight in which direction to move to reduce the error. TextGrad keeps the shape of this idea but uses words. The "loss" is a written judgement, such as "the answer forgot the units". The "gradient" is a written criticism of the prompt, such as "ask the model to state the units". The "step" is an LLM call that rewrites the prompt with that criticism.
>
> Put the two updates next to each other:
>
> $$\theta_{\text{new}} = \theta - \frac{\partial \mathcal{L}}{\partial \theta} \qquad \text{versus} \qquad x_{\text{new}} = \text{LLM}\!\left(x, \text{criticism of } x\right)$$
>
> On the left, $$\theta$$ is a vector of numbers and the step is subtraction. On the right, $$x$$ is text, and the step is a model call. TextGrad can also pass criticisms back through a chain of calls, the way backpropagation passes gradients through layers. The simple form on the left leaves out the step size, a small number that multiplies the gradient. The minus sign means "go against the slope, so that the error falls".
>
> A tiny example. Let $$\theta = 2$$ with gradient 0.5: the new value is 1.5. Let $$x$$ be "Name the fee." with the criticism "the answer forgot the currency". The new $$x$$ could be "Name the fee and its currency."
>
> The basic step sees only the current version of $$x$$ and its newest criticism, so Table 1 of the paper lists its history as "Last". TextGrad can also join several criticisms, or show older versions.

### GEPA: reflect on traces, keep a Pareto front

> [!PAPER] Agrawal et al. (2025), GEPA · Abstract
> [![The GEPA abstract: it samples trajectories, reflects on them in natural language to diagnose problems, and combines lessons from the Pareto frontier of its attempts](/img/papers/meta-harness/pb-gepa-abstract.png)](/img/papers/meta-harness/pb-gepa-abstract.png)
>
> **What it says:** GEPA "samples trajectories (e.g., reasoning, tool calls, and tool outputs)", "reflects on them in natural language to diagnose problems", and can "combine complementary lessons from the Pareto frontier of its own attempts".
>
> **What it means:**
>
> GEPA moves closer to what a person does. It does not look only at scores. It reads the actual runs, the trajectories, and writes a diagnosis such as "the model skipped the second search because the prompt did not ask for it". Then it rewrites the prompt to fix that.
>
> The second idea is the **Pareto frontier**. GEPA does not keep only the single best prompt. It keeps the prompts that are best on at least one task example, and drops those that another prompt beats or equals everywhere. A prompt with a low average may still be the only one that solves a hard example, and its lesson may be worth keeping.

> [!DEFINITION] Pareto frontier
> Candidate B **dominates** candidate A if B is at least as good as A everywhere and better somewhere. The Pareto frontier is the set of candidates that no other candidate dominates. "Everywhere" can mean every task example (as in GEPA) or every goal, such as accuracy and prompt length (as in Meta-Harness).

We can run GEPA's rule on our own three harnesses. Each harness has 60 scores, one per question. Method 1 is GEPA's pool rule: collect the harnesses that are best on at least one question, then drop the dominated ones. Method 2 is the definition itself:

```python
def gepa_pool(score):
    """Method 1 (GEPA-style): for each question, collect the candidates with the best score on it;
    then drop any collected candidate that another collected candidate dominates."""
    pool = {h for q in questions for h in score if score[h][q] == max(score[o][q] for o in score)}
    return sorted(h for h in pool if not any(dominated(h, o) for o in pool if o != h))


def dominated(a, b):
    """b dominates a if b is at least as good on every question and better on at least one."""
    va, vb = [score[a][q] for q in questions], [score[b][q] for q in questions]
    return all(y >= x for x, y in zip(va, vb)) and any(y > x for x, y in zip(va, vb))


def pareto_front(score):
    """Method 2: the definition itself, the candidates that no other candidate dominates."""
    return sorted(h for h in score if not any(dominated(h, o) for o in score if o != h))


m1, m2 = gepa_pool(score), pareto_front(score)
```

```text
== 1. Pareto selection over our harnesses (Qwen2.5-1.5B-Instruct, 60 questions)
  zero-shot  right on 44 of 60
  few-shot   right on 45 of 60
  retrieval  right on 47 of 60
  zero-shot  the only harness that is right on  2 questions
  few-shot   the only harness that is right on  2 questions
  retrieval  the only harness that is right on  5 questions
  Method 1 (GEPA-style pool):  ['few-shot', 'retrieval', 'zero-shot']
  Method 2 (not dominated):    ['few-shot', 'retrieval', 'zero-shot']
  same: True
  only zero-shot gets this one right: 'I ordered a card but it has not arrived. Help please!'
  only few-shot gets this one right: 'I need my card now!'
  only retrieval gets this one right: 'Do you know if there is a tracking number for the new card you sent me?'
```

The two methods agree: all three harnesses stay. Retrieval has the best average, but zero-shot is the only one that is right on 2 questions, and few-shot on 2 others. For example, only zero-shot labels "I ordered a card but it has not arrived. Help please!" correctly. A method that keeps only the best average would throw those lessons away.

The two methods agree here, but not always. Let three prompts score $$(1, 0)$$, $$(0, 1)$$ and $$(0.6, 0.6)$$ on two questions. Nobody beats the third one, but it is never the best. So GEPA's pool leaves it out.

GEPA would now draw one of the kept prompts by chance. A prompt that leads on more examples is drawn more often. Then it reads traces and rewrites one part of that prompt. Our run only shows the selection step. The idea to remember is the frontier: a set of different good answers, not a single winner.

> [!PAPER] · Appendix E
> [![Meta-Harness on GEPA: the closest text optimizer in feedback richness, but it works on one candidate at a time, while Meta-Harness lets the agent decide what to examine](/img/papers/meta-harness/pb-gepa-mh.png)](/img/papers/meta-harness/pb-gepa-mh.png)
>
> **What it says:** GEPA is "the closest text optimizer in terms of feedback richness". But "GEPA operates on one candidate at a time", with a fixed critique format. Meta-Harness gives access to all prior candidates and "lets the agent decide what to examine".
>
> **What it means:**
>
> GEPA already reads traces, so the difference is subtle. GEPA reflects on one candidate's runs, in a format that someone fixed in advance. The authors argue that a harness needs comparisons across candidates: why retrieval rule A works for one kind of question and rule B for another.
>
> In our own run, that would mean reading the traces of all three harnesses side by side, question by question. Our script did that for two of them when it listed [which questions changed](background-what-a-harness-is.md#a-harness-in-code-three-ways-to-fill-the-prompt). Meta-Harness gives that job to an agent, with no fixed format for what to read.

## Optimizers that rewrite code: AlphaEvolve and OpenEvolve {§Appendix E}

> [!DEFINITION] Evolutionary search
> A search that keeps a population of candidates. It makes new ones by small random changes (**mutations**) or by mixing two (**crossover**), scores them, and keeps the better ones. In **tournament selection**, a few candidates are drawn at random and the best of them becomes the parent of the next one.

> [!PAPER] Novikov et al. (2025), AlphaEvolve · Abstract
> [![The AlphaEvolve abstract: a pipeline of LLMs improves an algorithm by making direct changes to the code, with an evolutionary approach and feedback from evaluators](/img/papers/meta-harness/pb-alphaevolve-abstract.png)](/img/papers/meta-harness/pb-alphaevolve-abstract.png)
>
> **What it says:** AlphaEvolve uses LLMs to "improve an algorithm by making direct changes to the code", with an "evolutionary approach, continuously receiving feedback from one or more evaluators".
>
> **What it means:**
>
> Here the candidate is code, not a prompt. A language model plays the role of mutation: it reads a program and writes a changed version. An **evaluator** runs the program and returns a score, such as the speed of a kernel or the size of a mathematical construction. Good programs become parents of new ones.
>
> The setting matters. Meta-Harness describes this work as the search for a single function without memory. AlphaEvolve itself is wider: it can change several functions, use several scores, and put results of the run into the prompt. But a computer must be able to check the scores. **OpenEvolve** is an open-source version of the same loop, and the paper uses it as a direct competitor.

> [!PAPER] · Appendix E
> [![Meta-Harness on AlphaEvolve and OpenEvolve: a program database with scalar scores, fixed mutations on tournament-selected parents, for a single stateless function; harnesses are stateful programs](/img/papers/meta-harness/pb-alphaevolve-mh.png)](/img/papers/meta-harness/pb-alphaevolve-mh.png)
>
> **What it says:** The proposer gets "a program database with scalar scores" and applies fixed mutations "to tournament-selected parents". The target is a "single stateless function with a clean scalar objective", but "harnesses are stateful programs" in which one choice "can cascade through an entire evaluation sequence".
>
> **What it means:**
>
> A **scalar** is a single number. An evolutionary loop sees, for each program, its code and one number. That is enough when you search for a fast sorting function: run it, time it, done.
>
> A harness is different because it is **stateful**. Suppose a classification harness stores every labelled example in memory. A bad storage rule on example 3 does no harm on example 3, but it poisons the retrieval for example 300. One final score cannot say where the damage started. The trace can.

## Training during the search: TTT-Discover

> [!PAPER] Yuksekgonul et al. (2026), TTT-Discover · Abstract
> [![The TTT-Discover abstract: prior work like AlphaEvolve searches by prompting a frozen LLM; TTT-Discover does reinforcement learning at test time so the LLM continues to train](/img/papers/meta-harness/pb-ttt-abstract.png)](/img/papers/meta-harness/pb-ttt-abstract.png)
>
> **What it says:** Methods such as AlphaEvolve perform "search by prompting a frozen LLM". TTT-Discover performs "reinforcement learning at test time, so the LLM can continue to train" on one problem.
>
> **What it means:**
>
> The other methods here keep the optimizer model frozen. TTT-Discover lets the optimizer model learn from its own tries on one problem, with **reinforcement learning**. Tries with a high reward make similar tries more likely. Its goal is one excellent solution to this one problem, not a model that is good on average.
>
> The Meta-Harness paper does not use the training part. It uses only TTT-Discover's rule for choosing which earlier solution to build on next, the PUCT rule.

> [!PAPER] Yuksekgonul et al. (2026), TTT-Discover · §3.2
> [![The PUCT rule of TTT-Discover: each state s is scored by Q(s) plus c times P(s) times the square root of 1 plus T, divided by 1 plus n(s)](/img/papers/meta-harness/pb-ttt-puct.png)](/img/papers/meta-harness/pb-ttt-puct.png)
>
> **What it says:** Each earlier solution $$s$$ is scored by $$Q(s) + c \cdot P(s) \cdot \sqrt{1 + T} / (1 + n(s))$$. $$Q(s)$$ is the best reward reached from $$s$$, $$P(s)$$ grows with $$s$$'s rank by reward, $$n(s)$$ counts how often $$s$$ or its descendants were expanded, $$T$$ is the total number of expansions, and $$c$$ is the exploration coefficient.
>
> **What it means:**
>
> This is the tension between exploiting and exploring. A restaurant you love is a safe choice. A restaurant you tried once and liked might be even better, but you know less about it. The score adds a bonus for "known to be good" and a bonus for "not tried much yet".
>
> Read the formula in two parts. $$Q(s)$$ is the exploit part: the best result so far from this solution. The second part is the explore bonus. It is large when $$n(s)$$ is small compared with $$T$$, so a solution that was rarely built on gets a push. $$P(s)$$ scales the bonus, so a solution with a high rank gets more of it.
>
> The 1 under the line avoids a division by zero for a solution that was never expanded. The 1 in the root keeps a bonus alive when $$T = 0$$.

Two details of the real rule are left out of our example. The $$P(s)$$ of all solutions add up to 1. And the bonus is multiplied by the difference between the best and the worst reward. We use three simple weights instead.

Here is the rule in Python, on three made-up solutions after 8 expansions:

```python
def puct(Q, P, n, T, c=1.0):
    """TTT-Discover's reuse rule: exploit a high reward Q, trust a high prior P, explore what was rarely expanded."""
    return Q + c * P * math.sqrt(1 + T) / (1 + n)
```

```text
== 2. The PUCT score: which earlier solution to build on next (c = 1, T = 8 expansions so far)
  A: best reward, built on 7 times   Q=0.90 P=0.6 n=7   score = 0.90 + 0.6 * sqrt(1 + 8) / 8 = 1.125
  B: good reward, built on once      Q=0.80 P=0.5 n=1   score = 0.80 + 0.5 * sqrt(1 + 8) / 2 = 1.550
  C: weak reward, never built on     Q=0.40 P=0.2 n=0   score = 0.40 + 0.2 * sqrt(1 + 8) / 1 = 1.000
  picked: B: good reward, built on once
```

Solution A has the best reward, 0.90, but it was built on 7 times already, so its bonus is small: $$0.6 \times \sqrt{1 + 8} / 8 = 0.225$$. Solution B has a lower reward, 0.80, but it was built on only once: $$0.5 \times \sqrt{1 + 8} / 2 = 0.75$$. B wins with 1.55 against 1.125. Solution C was never built on, but its reward and rank are so low that it scores only 1.000.

So PUCT does not always build on the best solution so far. It spreads the search a little, which helps when the best solution is a dead end. Note what PUCT reads: rewards, ranks and counts. It never reads a trace.

> [!PAPER] · §4.1
> [![The text optimizers compared in the paper: Best-of-N, OpenEvolve with LLM mutation, and the text-optimization part of TTT-Discover with the PUCT reuse rule](/img/papers/meta-harness/pb-compared.png)](/img/papers/meta-harness/pb-compared.png)
>
> **What it says:** The paper compares against Best-of-N, OpenEvolve ("evolutionary search over programs with LLM mutation") and TTT-Discover, of which "we use only the text-optimization component", "proposal selection via the PUCT reuse rule".
>
> **What it means:**
>
> **Best-of-N** is the control: write N independent candidates from the same start, score all, keep the best. It has no memory of earlier tries at all. If a clever search cannot beat Best-of-N, the cleverness does not help.
>
> The comparison is fair in one important way: all methods use the same proposer model and the same budget of harness evaluations. Only the search procedure and what the proposer sees change. The results are on [Against Other Optimizers](harness-against-other-optimizers.md).

## What each optimizer sees {§Table 1}

> [!PAPER] · Table 1
> [![Table 1: each text optimizer's history, log content and context per iteration, from OPRO's past solution and score pairs at 0.002 million tokens to Meta-Harness's full logs at 10 million](/img/papers/meta-harness/pb-table1.png)](/img/papers/meta-harness/pb-table1.png)
>
> **What it says:** For each method, Table 1 gives its history ("Window", "Last", "Summary" or "Full"), its log content, and "MTok/iter", the authors' "best estimate of the full context generated from one evaluation of a text artifact". OPRO sees "past (solution, score) pairs"; Meta-Harness sees "all logs and scores".
>
> **What it means:**
>
> Read the History column. "Window" keeps a limited number of items. "Last" keeps only the current candidate. "Summary" keeps a written summary. "Full" keeps everything. Every earlier method in the table drops a part of the information before the optimizer sees it.
>
> The last column says how much information one evaluation produces. MTok means a million tokens. For OPRO it is 0.002 MTok, or 2,000 tokens. For Meta-Harness it is 10 MTok, or 10,000,000 tokens: hundreds of times the largest earlier value, 26,000 tokens for TTT-Discover. 
>
> These numbers say how much one evaluation produces, not how much the optimizer really reads. Ten million tokens are far more than the paper's proposer, Opus 4.6, can read as one prompt. It must search them, as a retrieval harness searches its memory.

<figure class="fig"><svg viewBox="0 0 760 286" role="img" aria-label="Table 1 of the paper as bars on a log scale: the context one evaluation produces for each optimizer, from 2,000 tokens for OPRO to 26,000 for TTT-Discover, and 10,000,000 for Meta-Harness."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Context from one evaluation, in tokens (log scale)</text><text class="t-tick" x="162.0" y="59.0" text-anchor="end">OPRO</text><g class="mark"><title>OPRO: 0.002 MTok</title><rect class="s2" x="170" y="44" width="34.6" height="21" rx="3"/></g><text class="t-val" x="210.6" y="59.0" text-anchor="start">2,000</text><text class="t-tick" x="162.0" y="89.0" text-anchor="end">GEPA</text><g class="mark"><title>GEPA: 0.008 MTok</title><rect class="s2" x="170" y="74" width="103.9" height="21" rx="3"/></g><text class="t-val" x="279.9" y="89.0" text-anchor="start">8,000</text><text class="t-tick" x="162.0" y="119.0" text-anchor="end">Feedback Descent</text><g class="mark"><title>Feedback Descent: 0.012 MTok</title><rect class="s2" x="170" y="104" width="124.1" height="21" rx="3"/></g><text class="t-val" x="300.1" y="119.0" text-anchor="start">12,000</text><text class="t-tick" x="162.0" y="149.0" text-anchor="end">TextGrad</text><g class="mark"><title>TextGrad: 0.015 MTok</title><rect class="s2" x="170" y="134" width="135.3" height="21" rx="3"/></g><text class="t-val" x="311.3" y="149.0" text-anchor="start">15,000</text><text class="t-tick" x="162.0" y="179.0" text-anchor="end">AlphaEvolve</text><g class="mark"><title>AlphaEvolve: 0.022 MTok</title><rect class="s2" x="170" y="164" width="154.4" height="21" rx="3"/></g><text class="t-val" x="330.4" y="179.0" text-anchor="start">22,000</text><text class="t-tick" x="162.0" y="209.0" text-anchor="end">TTT-Discover</text><g class="mark"><title>TTT-Discover: 0.026 MTok</title><rect class="s2" x="170" y="194" width="162.7" height="21" rx="3"/></g><text class="t-val" x="338.7" y="209.0" text-anchor="start">26,000</text><text class="t-tick" x="162.0" y="239.0" text-anchor="end">Meta-Harness</text><g class="mark"><title>Meta-Harness: 10.0 MTok</title><rect class="s3" x="170" y="224" width="460.0" height="21" rx="3"/></g><text class="t-val" x="636.0" y="239.0" text-anchor="start">10,000,000</text><line class="axis" x1="170.0" y1="256.0" x2="630.0" y2="256.0"/><line class="axis" x1="170.0" y1="256.0" x2="170.0" y2="261.0"/><text class="t-tick" x="170.0" y="274.0" text-anchor="middle">1K</text><line class="axis" x1="285.0" y1="256.0" x2="285.0" y2="261.0"/><text class="t-tick" x="285.0" y="274.0" text-anchor="middle">10K</text><line class="axis" x1="400.0" y1="256.0" x2="400.0" y2="261.0"/><text class="t-tick" x="400.0" y="274.0" text-anchor="middle">100K</text><line class="axis" x1="515.0" y1="256.0" x2="515.0" y2="261.0"/><text class="t-tick" x="515.0" y="274.0" text-anchor="middle">1M</text><line class="axis" x1="630.0" y1="256.0" x2="630.0" y2="261.0"/><text class="t-tick" x="630.0" y="274.0" text-anchor="middle">10M</text></svg><figcaption>Table 1 as bars on a log scale. In the earlier papers, one evaluation produces 2,000 to 26,000 tokens of context. In the Meta-Harness settings it produces up to 10,000,000 tokens, and the proposer reads it through a filesystem.</figcaption></figure>

> [!TAKEAWAYS] Key takeaways
> - **OPRO** sees pairs of prompt and score. **TextGrad** sees criticism of the current prompt. **GEPA** reflects on one candidate's traces and keeps a Pareto front.
> - **AlphaEvolve and OpenEvolve** evolve code, and the paper says they suit a single stateless function with one clean score. Harnesses are stateful, so one early choice can hurt many later steps.
> - **TTT-Discover's PUCT rule** balances "best so far" against "rarely tried". It reads rewards, ranks and counts, never a trace.
> - **Table 1:** one evaluation gives earlier optimizers 2,000 to 26,000 tokens. The paper's settings give up to 10,000,000, so the proposer must search its history.

## Check yourself

<details><summary>Zero-shot has the lowest average of our three harnesses. Why does the Pareto front keep it?</summary>

It is the only one that is right on 2 of the 60 questions. So no other harness is at least as good on every question, and nothing dominates it.

</details>

<details><summary>In the PUCT example, B wins with a lower reward than A. Why?</summary>

A was built on 7 times, so its bonus is only 0.225. B was built on once, so its bonus is 0.75. The sums are 1.125 and 1.55.

</details>

**Try it yourself.** Expand B two more times without a better reward, so that $$n = 3$$ and $$T = 10$$. Its score becomes $$0.80 + 0.5 \times \sqrt{11} / 4 = 1.215$$. Compute A again with $$T = 10$$. (Answer: $$0.90 + 0.6 \times \sqrt{11} / 8 = 1.149$$, so B still wins, but only just.)

Next: [Part 1](part-1-the-big-idea.md) opens the paper and its central claim.

## The paper and the code

[Paper (arXiv 2603.28052)](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our scripts](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)

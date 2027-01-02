---
title: "The Goal as One Formula, and the Search Loop"
description: "How Meta-Harness searches for better harness code: the goal written as one formula and computed by hand, what to do with two goals, and the loop of Figure 2 and Algorithm 1."
part: 2.1
covers: "§3, Figure 2, Algorithm 1"
date: 2026-10-18
tags: [meta-harness, harness-engineering, agents, optimization, llm]
---

You have two versions of the code around a language model. Version A is right 90% of the time on one kind of task and 50% on another. Version B has 70% and 80%. Which one is better? And how do you find a version C that beats both?

The first question needs a clear goal. The second needs a search. This page reads how Meta-Harness writes the goal as one formula, and how its loop looks for a better harness.

> [!DEFINITION] Harness
> The code around a language model that decides what the model sees. It builds the prompt, picks examples, keeps a memory, and reads the answer. The model itself does not change. [What a Harness Is](background-what-a-harness-is.md) builds three of them.

## A harness for optimizing harnesses {§3}

> [!PAPER] · §3
> [![The first two paragraphs of Section 3, with selectively inspect prior code and execution traces via filesystem access and Meta-Harness is itself a harness highlighted](/img/papers/meta-harness/p2-section3-intro.png)](/img/papers/meta-harness/p2-section3-intro.png)
>
> **What it says:** the method lets a proposer "selectively inspect prior code and execution traces via filesystem access", in place of lossy summaries or a hand-designed search structure. It repeatedly proposes, evaluates and logs new harnesses. "Meta-Harness is itself a harness", because it decides what the proposer model sees.
>
> **What it means:**
>
> The name has a real point. A harness decides what a model sees. Meta-Harness decides what the proposer sees: it hands the proposer a folder and tools to search it. So Meta-Harness is a harness too, one level up.
>
> There are two models here, so keep them apart. The **task model** $$M$$ does the task, for example "label this review". It never changes. The **proposer** $$P$$ writes harness code for $$M$$. In the paper, $$P$$ is a strong coding agent. From here on, "harness" means the task harness that $$P$$ writes.

## The objective {§3}

> [!PAPER] · §3
> [![The Objective paragraph of Section 3 and its equation, with stateful program that wraps a language model, task distribution, fixed language model, rollout trajectory, reward function and maximizes the expected final reward highlighted, and the equation in a yellow box](/img/papers/meta-harness/p2-objective.png)](/img/papers/meta-harness/p2-objective.png)
>
> **What it says:** a harness is a "stateful program that wraps a language model". Let $$M$$ be a "fixed language model" and $$\mathcal{X}$$ a "task distribution". For a harness $$H$$ and a task $$x \sim \mathcal{X}$$, we run a "rollout trajectory" $$\tau \sim p_M(H, x)$$. A "reward function" $$r(\tau, x)$$ scores it. The goal is the harness that "maximizes the expected final reward".
>
> **What it means:**
>
> Picture a cooking contest. The cook is fixed: that is the model. You may only change the recipe card: that is the harness. The judges taste many dishes, from many requests, on many days. You want the card with the best average score.
>
> The formula has an average over tasks, because one task proves little. It also has an average over runs, because a language model can answer differently each time. The section below reads the formula symbol by symbol and computes it by hand.

### The equation, symbol by symbol

$$
H^{*} = \arg\max_{H} \; \mathbb{E}_{x \sim \mathcal{X},\; \tau \sim p_M(H, x)} \; r(\tau, x)
$$

Read it from the inside out.

- $$r(\tau, x)$$ is the **reward**: one number that says how well the run $$\tau$$ did on the task $$x$$. For a classification task it is 1 for the right label and 0 for a wrong one.
- $$\tau$$ is the **rollout trajectory**: everything that happened in one run. The harness builds a prompt, the model answers, the harness updates its state, and so on.
- $$\tau \sim p_M(H, x)$$ says that the run is random. The same harness $$H$$ and task $$x$$ can give different runs, because the model $$M$$ can sample different words. $$p_M$$ is the chance of each run.
- $$x \sim \mathcal{X}$$ says that the task is drawn from a distribution $$\mathcal{X}$$: the kind of tasks we care about, such as "movie reviews to label".
- $$\mathbb{E}$$ is the **expected value**: the average reward over both kinds of chance, the task and the run.
- $$\arg\max_H$$ means "the $$H$$ that makes the average largest". $$H^{*}$$ is that best harness. Note what is missing: $$M$$ does not appear under the $$\arg\max$$. The model is fixed; only $$H$$ may change.

> [!DEFINITION] Expected value
> The long-run average of a random number. If a coin gives 1 for heads and 0 for tails, its expected value is $$0.5 \times 1 + 0.5 \times 0 = 0.5$$. Each outcome is weighted by its chance.

> [!DEFINITION] Distribution
> A rule that says how likely each outcome is. A task distribution says how often each kind of task occurs. In practice we never know it exactly; we only have a sample of tasks drawn from it.

**A worked example.** Take two tasks, $$x_1$$ and $$x_2$$, each with a chance of 0.5. Take two harnesses. With harness $$H_A$$ the model gets $$x_1$$ right 90% of the time and $$x_2$$ right 50% of the time. With $$H_B$$ the numbers are 70% and 80%. The reward is 1 for right and 0 for wrong.

$$
\mathbb{E}[r \mid H_A] = 0.5 \times 0.9 + 0.5 \times 0.5 = 0.70, \qquad \mathbb{E}[r \mid H_B] = 0.5 \times 0.7 + 0.5 \times 0.8 = 0.75
$$

So $$H^{*} = H_B$$. Note that $$H_A$$ is the better harness on $$x_1$$. It still loses, because the objective averages over all tasks. A harness that shines on one example and fails on others does not win.

### Method 1 and Method 2: the exact sum and the sampled average

Method 1 follows the definition: a sum over tasks and runs, each weighted by its chance. Method 2 does what an evaluation really does: draw tasks, run them, and average the rewards. The second way uses NumPy, the standard Python library for arrays of numbers.

```python
P_TASK = {'x1': 0.5, 'x2': 0.5}
P_RIGHT = {'H_A': {'x1': 0.9, 'x2': 0.5}, 'H_B': {'x1': 0.7, 'x2': 0.8}}


def expected_reward_exact(h):
    """Method 1: the definition. Sum over tasks of p(x) times the sum over rollouts of p(tau) r(tau, x)."""
    total = 0.0
    for x, px in P_TASK.items():
        p = P_RIGHT[h][x]
        total += px * (p * 1.0 + (1 - p) * 0.0)        # two rollouts: right (reward 1) or wrong (reward 0)
    return total


def expected_reward_sampled(h, n=100_000, seed=0):
    """Method 2: Monte Carlo. Draw a task, draw a rollout, average the rewards (what evaluation really does)."""
    rng = np.random.default_rng(seed)
    xs = rng.choice(list(P_TASK), size=n, p=list(P_TASK.values()))           # x ~ X
    p = np.array([P_RIGHT[h][x] for x in xs])
    r = (rng.random(n) < p).astype(float)                                      # tau ~ p_M(H, x), r(tau, x) in {0, 1}
    return r.mean(), r.std() / np.sqrt(n)
```

```text
== 2. The objective: E over tasks x and rollouts tau of r(tau, x)
  H_A: exact 0.7000   Monte Carlo 0.7011 (+/- 0.0014)   difference 0.0011
  H_B: exact 0.7500   Monte Carlo 0.7513 (+/- 0.0014)   difference 0.0013
  argmax over the two harnesses: H_B
```

The two methods agree to about 0.001. The sampled average is never exact: the "+/-" is its standard error, the typical size of its mistake. With 100,000 draws it is 0.0014. A real evaluation has far fewer draws, and the next run shows what that means.

> [!DEFINITION] Monte Carlo estimate
> Estimating an average by drawing random samples and averaging them. With $$n$$ samples, the typical error shrinks like $$1 / \sqrt{n}$$: four times the samples halves the error.

### The objective with a real model

Now with a real language model. The task model $$M$$ is Qwen2.5-0.5B-Instruct, a small open model, run locally. The task is SST-2, a public set of movie-review sentences labelled positive or negative. We estimate the expected reward of two harnesses on 24 reviews. Twelve of them are reviews that the greedy zero-shot harness got wrong, and twelve are reviews that it got right.

The first harness is **zero-shot**: it asks for the label and shows no examples. The second is **few-shot**: it shows a few solved examples first. Each harness runs three times with random sampling (temperature 1.0), and once in greedy mode, which always picks the word with the highest score. The sampled runs draw from the 20 most likely tokens, the model's default.

```text
== 2b. E[r] with Qwen2.5-0.5B-Instruct on the 24 search reviews
  zero_shot   sampled (T=1.0) runs [0.708, 0.458, 0.583] -> mean 0.583;  greedy 0.500
  few_shot_4  sampled (T=1.0) runs [0.125, 0.208, 0.208] -> mean 0.181;  greedy 0.167
  argmax of the sampled estimate: zero_shot
```

Look at the three sampled runs of zero-shot: 0.708, 0.458 and 0.583. Same harness, same 24 reviews, same model, and the score moves by 0.25. That is $$\tau \sim p_M(H, x)$$ at work. One run is a noisy guess of the expected reward; the mean of three runs, 0.583, is a better one.

On this search set, the zero-shot harness wins clearly over the few-shot harness (0.583 against 0.181). That looks odd, since examples usually help. [The run on the next page](harness-algorithm-1-in-python.md) finds the reason in the traces. Note also that the greedy score of zero-shot is exactly 0.500. That is by design, because we chose 12 reviews that it got wrong and 12 that it got right.

> [!DEFINITION] Temperature and greedy decoding
> A language model gives a chance to every possible next token. **Greedy** decoding always takes the most likely one, so the same prompt gives the same answer. Sampling with **temperature** 1.0 draws tokens at random by those chances, so answers can differ from run to run.

### When there is more than one goal

> [!PAPER] · §3
> [![The paragraph after the equation, with Pareto dominance and report the resulting frontier highlighted](/img/papers/meta-harness/p2-pareto.png)](/img/papers/meta-harness/p2-pareto.png)
>
> **What it says:** "When multiple objectives are relevant (e.g., accuracy and context cost), we evaluate candidates under Pareto dominance and report the resulting frontier." Until now, people did this search by hand.
>
> **What it means:**
>
> The formula above has one number to maximize. Real systems care about two or more: accuracy, but also how many tokens each call costs. A harness that is 1 point more accurate but sends five times more text is not clearly better.
>
> So the paper does not force the two numbers into one. It drops a harness when another is at least as good on both and better on one. What is left is the **Pareto frontier**. A user can then pick a point on it: cheap and good, or expensive and best.

> [!DEFINITION] Pareto dominance and the Pareto frontier
> Harness A **dominates** harness B when A is at least as good on every goal and strictly better on at least one. Here: accuracy at least as high, context at most as large, and one of them strictly better. The **Pareto frontier** is the set of harnesses that no other harness dominates.

Here is Pareto dominance in code. We use the numbers of the paper's Table 2: accuracy in %, and extra context in thousands of tokens. ([The text classification page](part-3-text-classification.md) explains that table.) Method 1 checks every pair. Method 2 is faster: sort by context, then walk along and keep each point that beats the best accuracy so far.

```python
def dominates(a, b):
    """a = (accuracy, context). a dominates b if it is no worse on both and strictly better on one."""
    return a[0] >= b[0] and a[1] <= b[1] and (a[0] > b[0] or a[1] < b[1])


def pareto_brute(points):
    """Method 1: keep every point that no other point dominates (compare all pairs)."""
    return sorted(k for k, p in points.items() if not any(dominates(q, p) for j, q in points.items() if j != k))


def pareto_sweep(points):
    """Method 2: sort by context (then by accuracy, high first); keep a point if it beats the best accuracy so far."""
    out, best = [], -float('inf')
    for k, (acc, ctx) in sorted(points.items(), key=lambda kv: (kv[1][1], -kv[1][0])):
        if acc > best:
            out.append(k)
            best = acc
    return sorted(out)
```

```text
== 3. Pareto dominance: higher accuracy and lower context are both better
  brute force: ['Few-Shot (32)', 'Few-Shot (8)', 'Meta-Harness', 'Zero-Shot']
  sweep      : ['Few-Shot (32)', 'Few-Shot (8)', 'Meta-Harness', 'Zero-Shot']
  same frontier: True
  Few-Shot (all) is dominated by ['Meta-Harness']
  MCE is dominated by ['Few-Shot (all)', 'Meta-Harness']
  ACE is dominated by ['Meta-Harness']
```

Both methods find the same four points. Few-Shot (all) has 40.8% at 12.3K tokens, but Meta-Harness has 48.6% at 11.4K: better on both, so Few-Shot (all) drops out. ACE has 40.9% at 50.8K, and Meta-Harness beats it on both too. Zero-Shot stays on the frontier even with the lowest accuracy, because nothing uses less context than zero.

<figure class="fig"><svg viewBox="0 0 720 380" role="img" aria-label="A scatter plot of Table 2: accuracy against extra context in thousands of tokens. The frontier joins Zero-Shot, Few-Shot (8), Few-Shot (32) and Meta-Harness. Few-Shot (all), MCE and ACE lie below and to the right of it, so each is dominated."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Table 2 as points: the line joins the Pareto frontier</text><line class="grid" x1="64" y1="332.0" x2="690" y2="332.0"/><text class="t-tick" x="56.0" y="336.0" text-anchor="end">25</text><line class="grid" x1="64" y1="278.7" x2="690" y2="278.7"/><text class="t-tick" x="56.0" y="282.7" text-anchor="end">30</text><line class="grid" x1="64" y1="225.3" x2="690" y2="225.3"/><text class="t-tick" x="56.0" y="229.3" text-anchor="end">35</text><line class="grid" x1="64" y1="172.0" x2="690" y2="172.0"/><text class="t-tick" x="56.0" y="176.0" text-anchor="end">40</text><line class="grid" x1="64" y1="118.7" x2="690" y2="118.7"/><text class="t-tick" x="56.0" y="122.7" text-anchor="end">45</text><line class="grid" x1="64" y1="65.3" x2="690" y2="65.3"/><text class="t-tick" x="56.0" y="69.3" text-anchor="end">50</text><text class="t-tick" x="64.0" y="350.0" text-anchor="middle">0</text><text class="t-tick" x="175.8" y="350.0" text-anchor="middle">10</text><text class="t-tick" x="287.6" y="350.0" text-anchor="middle">20</text><text class="t-tick" x="399.4" y="350.0" text-anchor="middle">30</text><text class="t-tick" x="511.1" y="350.0" text-anchor="middle">40</text><text class="t-tick" x="622.9" y="350.0" text-anchor="middle">50</text><line class="axis" x1="64" y1="332" x2="690" y2="332"/><polyline class="l2" points="64.0,306.4 86.4,232.8 152.3,221.1 191.4,80.3"/><g class="mark"><title>Zero-Shot: accuracy 27.4, context 0</title><circle class="s2 ring" cx="64.0" cy="306.4" r="6"/></g><text class="t-tick t-strong" x="73.0" y="299.4" text-anchor="start">Zero-Shot</text><g class="mark"><title>Few-Shot (8): accuracy 34.3, context 2</title><circle class="s2 ring" cx="86.4" cy="232.8" r="6"/></g><text class="t-tick t-strong" x="95.4" y="249.8" text-anchor="start">Few-Shot (8)</text><g class="mark"><title>Few-Shot (32): accuracy 35.4, context 7.9</title><circle class="s2 ring" cx="152.3" cy="221.1" r="6"/></g><text class="t-tick t-strong" x="161.3" y="214.1" text-anchor="start">Few-Shot (32)</text><g class="mark"><title>Few-Shot (all): accuracy 40.8, context 12.3</title><circle class="s1 ring" cx="201.5" cy="163.5" r="5"/></g><text class="t-tick" x="210.5" y="156.5" text-anchor="start">Few-Shot (all)</text><g class="mark"><title>MCE: accuracy 40, context 28.5</title><circle class="s1 ring" cx="382.6" cy="172.0" r="5"/></g><text class="t-tick" x="391.6" y="165.0" text-anchor="start">MCE</text><g class="mark"><title>ACE: accuracy 40.9, context 50.8</title><circle class="s1 ring" cx="631.9" cy="162.4" r="5"/></g><text class="t-tick" x="640.9" y="155.4" text-anchor="start">ACE</text><g class="mark"><title>Meta-Harness: accuracy 48.6, context 11.4</title><circle class="s2 ring" cx="191.4" cy="80.3" r="6"/></g><text class="t-tick t-strong" x="200.4" y="73.3" text-anchor="start">Meta-Harness</text><text class="t-tick" x="377.0" y="372.0" text-anchor="middle">extra context (thousands of tokens, lower is better)</text><text class="t-tick" x="14.0" y="34.0" text-anchor="start">accuracy % (higher is better)</text></svg><figcaption>The numbers of Table 2 as points. Up is more accurate and left is cheaper. The line joins the four points of the Pareto frontier. Every point off the line has a point on the line that is both higher and further left.</figcaption></figure>

## The search loop {§3, Figure 2}

> [!PAPER] · Figure 2
> [![Figure 2 of the paper: a filesystem with all experience on the left, an agent that proposes harness code, a harness wrapped around a frozen model that is evaluated on tasks, and an arrow that stores all logs back into the filesystem](/img/papers/meta-harness/p2-figure2.png)](/img/papers/meta-harness/p2-figure2.png)
>
> **What it says:** "(1) An agent reads a filesystem containing all prior candidates' source code, execution traces, and scores, and proposes a new harness. (2) We evaluate the proposed harness on evaluation tasks. (3) All logs (proposed code, reasoning traces, evaluation scores) are stored in the filesystem in a new directory, and the loop repeats."
>
> **What it means:**
>
> Follow the three numbers. At (1), the small robot is the proposer. It reads the folder on the left, which holds one sub-folder per earlier harness. It writes new harness code. At (2), the new harness wraps the frozen model (the snowflake means "frozen") and runs on the tasks. At (3), everything from that run goes into a new sub-folder.
>
> The word to notice is "all". Nothing is thrown away, and nothing is shortened into a summary. The folder only grows. The proposer never sees all of it at once; it chooses what to read.

> [!PAPER] · §3
> [![The paragraph Meta-Harness search loop, with single coding-agent proposer, growing filesystem D, decides which prior artifacts to inspect, far larger than the proposer's context window, and grep and cat highlighted](/img/papers/meta-harness/p2-search-loop.png)](/img/papers/meta-harness/p2-search-loop.png)
> [![Footnote 1 of page 4, with only became practical recently highlighted](/img/papers/meta-harness/p2-footnote.png)](/img/papers/meta-harness/p2-footnote.png)
>
> **What it says:** Meta-Harness uses a "single coding-agent proposer" with a "growing filesystem $$\mathcal{D}$$" as its feedback channel. The agent "decides which prior artifacts to inspect", which failures to fix, and how big an edit to make. The filesystem is "far larger than the proposer's context window", so the agent queries it with "grep and cat". The footnote adds that this "only became practical recently", after coding agents improved.
>
> **What it means:**
>
> Older optimizers build one prompt for the model: "here are the last five attempts and their scores, write a better one". The outer loop decides what goes into that prompt. Meta-Harness turns this around. The outer loop decides almost nothing. The agent looks around like a programmer on a new codebase: it lists folders, greps for errors, opens a trace, compares two versions.
>
> This is why the proposer must be an agent and not a bare model. A bare model reads one fixed prompt and writes one answer. An agent can run tools many times, read the results, and decide what to look at next. The footnote is honest about the cost of this design: it needs a strong agent.

> [!DEFINITION] Coding agent
> A language model inside a loop that lets it use developer tools: list files, read them, search them, run commands, and edit code. It decides which tool to call next from what it has seen so far. The paper's proposer is Anthropic's coding agent, running Opus 4.6.

> [!DEFINITION] Context window
> The largest amount of text a model can read in one call, counted in tokens. Anything beyond it must be left out, cut down, or fetched in pieces.

> [!DEFINITION] grep and cat
> Two standard command-line tools. `cat file` prints a file. `grep pattern files` prints the lines (or, with `-l`, the files) that contain a pattern. Together they let an agent find and read the few files it needs in a large folder.

> [!PAPER] · §3
> [![The paragraph that starts Meta-Harness maintains a population, with imposes no parent-selection rule, final test-set evaluation on the Pareto frontier, never sees test-set results and the search set highlighted](/img/papers/meta-harness/p2-population.png)](/img/papers/meta-harness/p2-population.png)
>
> **What it says:** Meta-Harness keeps a population and a Pareto frontier, but "imposes no parent-selection rule". It runs for a fixed number of iterations and does a "final test-set evaluation on the Pareto frontier". The proposer "never sees test-set results"; its only feedback comes from "the search set" and the traces logged on it.
>
> **What it means:**
>
> In evolutionary search, a rule picks which programs get changed next: often the best few. Meta-Harness has no such rule. The proposer may start from the best harness, from an old failure with one good idea, or from two harnesses at once. In practice it often starts from a strong one, but that is its own choice.
>
> The second half of the paragraph is about honesty. The tasks are split in two.
>
> The **search set** is what every candidate is scored on during the search; the proposer reads those scores and traces. The **test set** is locked away until the end. Only the final frontier runs on it, once. (The exception is [TerminalBench-2](harness-terminalbench-2.md): it searches and reports on the same 89 tasks.) This is the same rule as "do not train on the exam". A harness tuned on the search set may be good only on those examples. The test set shows whether it is.

> [!DEFINITION] Search set and test set
> Two separate groups of tasks. The **search set** gives the scores and traces that guide the search. The **test set** is used once, after the search, to measure how well the chosen harnesses do on tasks the search never saw. A large gap between the two scores is a sign of overfitting.

## Algorithm 1: the outer loop {§Algorithm 1}

> [!PAPER] · Algorithm 1
> [![Algorithm 1 of the paper, Meta-Harness outer loop over harnesses, thirteen lines, with Proposer P queries filesystem D, if H passes interface validation then, and return Pareto frontier of harnesses stored in D highlighted](/img/papers/meta-harness/p2-algorithm1.png)](/img/papers/meta-harness/p2-algorithm1.png)
>
> **What it says:** the inputs are tasks $$\mathcal{X}$$, a model $$M$$, a proposer $$P$$ and a number of iterations $$N$$. Evaluate each harness of the starting population and store it in $$\mathcal{D}$$. Then, $$N$$ times: the "Proposer P queries filesystem D", proposes $$k$$ new harnesses, and each one that passes "interface validation" is evaluated and stored. At the end, "return Pareto frontier of harnesses stored in D".
>
> **What it means:**
>
> The algorithm is short on purpose, and each line has one job.
>
> 1. Lines 1 to 3 set up. The **population** $$\mathcal{H}$$ holds only the starting harnesses: the usual baselines of the task, such as zero-shot and few-shot prompting. $$\mathcal{D}$$ starts empty; every later candidate is stored there.
> 2. Lines 4 to 6 score every starting harness and store it. $$E_H$$ is the result of the evaluation: the scores and the traces.
> 3. Line 8 is the whole intelligence of the method, and it is one line: the proposer reads whatever it wants from $$\mathcal{D}$$.
> 4. Line 9 writes $$k$$ new harness files. In the text-classification run, $$k = 2$$.
> 5. Line 11 is a cheap gate. A harness that does not even load, or has the wrong function names, is dropped before it costs a full evaluation.
> 6. Line 12 is the same as line 6: evaluate and store. The folder only grows.
> 7. Line 13 returns the Pareto frontier. The test set is not in the algorithm at all; it comes after.

> [!DEFINITION] Population
> The set of candidate solutions a search works with. In Algorithm 1, $$\mathcal{H}$$ names only the starting harnesses. Every harness evaluated so far stays in $$\mathcal{D}$$, and the proposer may build on any of them.

<figure class="fig"><svg viewBox="0 0 720 420" role="img" aria-label="A diagram of the loop. On the left, the filesystem D holds one folder per evaluated harness. The proposer reads it and writes new harness files. Each file goes through an interface check, then is evaluated on the search set with the frozen model, and the result is stored as a new folder. After the loop, the Pareto frontier is run once on the test set, and those results stay outside D."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Algorithm 1, with the folders of our run</text><rect class="box-1" x="20.0" y="50.0" width="250.0" height="250.0" rx="10"/><text class="t-label" x="34.0" y="74.0" text-anchor="start">filesystem D (part2_fs/)</text><text class="t-mono" x="44.0" y="102.0" text-anchor="start">000_zero_shot/</text><text class="t-mono" x="44.0" y="124.0" text-anchor="start">001_few_shot_4/</text><text class="t-mono" x="44.0" y="146.0" text-anchor="start">002_one_word_answer/</text><text class="t-mono" x="44.0" y="168.0" text-anchor="start">...</text><text class="t-mono" x="44.0" y="190.0" text-anchor="start">rejected.jsonl</text><text class="t-mono" x="44.0" y="212.0" text-anchor="start">frontier.json</text><text class="t-note" x="44.0" y="250.0" text-anchor="start">each folder: harness.py, scores.json,</text><text class="t-note" x="44.0" y="268.0" text-anchor="start">traces.jsonl, proposal.md</text><rect class="box-on" x="330.0" y="60.0" width="170.0" height="44.0" rx="6"/><text class="t-label" x="415.0" y="86.5" text-anchor="middle">proposer P</text><text class="t-note" x="415.0" y="122.0" text-anchor="middle">reads files (grep, cat)</text><text class="t-note" x="415.0" y="140.0" text-anchor="middle">writes k new harness files</text><line class="path" x1="272.0" y1="82.0" x2="328.0" y2="82.0" marker-end="url(#ah-on)"/><rect class="box" x="330.0" y="170.0" width="170.0" height="40.0" rx="6"/><text class="t-label" x="415.0" y="194.5" text-anchor="middle">interface check</text><line class="edge" x1="415.0" y1="146.0" x2="415.0" y2="168.0" marker-end="url(#ah)"/><text class="t-note" x="510.0" y="194.0" text-anchor="start">fails: one line in rejected.jsonl</text><rect class="box" x="330.0" y="250.0" width="170.0" height="40.0" rx="6"/><text class="t-label" x="415.0" y="274.5" text-anchor="middle">Evaluate(H, M, search)</text><line class="edge" x1="415.0" y1="212.0" x2="415.0" y2="248.0" marker-end="url(#ah)"/><text class="t-note" x="510.0" y="266.0" text-anchor="start">frozen model M</text><text class="t-note" x="510.0" y="284.0" text-anchor="start">24 search reviews</text><line class="path" x1="330.0" y1="270.0" x2="272.0" y2="230.0" marker-end="url(#ah-on)"/><text class="t-note" x="282.0" y="312.0" text-anchor="start">store: new folder</text><rect class="box-ghost" x="20.0" y="334.0" width="680.0" height="70.0" rx="10"/><text class="t-label" x="34.0" y="358.0" text-anchor="start">After N iterations (line 13): the Pareto frontier of D.</text><text class="t-note" x="34.0" y="382.0" text-anchor="start">Only then is the frontier run once on the 48 test reviews. Those results are written outside D.</text></svg><figcaption>Algorithm 1 with the folders of our own run. The proposer reads the filesystem and writes new harness files. Each file passes an interface check, runs on the search set with the frozen model, and becomes a new folder. The test set is used only after the loop.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_search"></div><figcaption>One round of Algorithm 1. The proposer reads the folders it wants, writes two new harnesses, and both are tested with the frozen model. Then they go on the pile with their scores and traces. Press the four steps in order.</figcaption></figure>

> [!TAKEAWAYS] Key takeaways
> - **The goal** is $$H^{*} = \arg\max_H \mathbb{E}_{x \sim \mathcal{X}, \tau \sim p_M(H,x)} r(\tau, x)$$: the harness with the best average reward over tasks and random runs, for a fixed model.
> - **With two goals,** such as accuracy and context cost, the paper keeps the Pareto frontier. A harness is out when another is at least as good on both and better on one.
> - **The loop:** a coding agent reads a growing folder of code, scores and traces. It writes new harnesses, and each one is checked, evaluated and stored.
> - **There is no parent-selection rule** and no summary step. The proposer decides what to read and what to change.
> - **The proposer sees only the search set.** A separate test set runs once, on the final frontier.

## Check yourself

<details><summary>Why does the model M not stand under the arg max?</summary>

Because the model is fixed. The search changes only the harness $$H$$, and the best $$H$$ is the best one for this model.

</details>

<details><summary>Zero-Shot has the lowest accuracy in Table 2. Why is it on the Pareto frontier?</summary>

It uses no extra context at all. Nothing can use less, so no other harness is at least as good on both goals.

</details>

<details><summary>What is the job of line 11 in Algorithm 1?</summary>

It checks that a new harness loads and has the right functions. A broken file is dropped in seconds and never costs a full evaluation.

</details>

**Try it yourself.** In the worked example, suppose that the first kind of task comes 90% of the time and the second 10%. Which harness wins now? (Answer: $$0.9 \times 0.9 + 0.1 \times 0.5 = 0.86$$ for $$H_A$$, and $$0.9 \times 0.7 + 0.1 \times 0.8 = 0.71$$ for $$H_B$$. The best harness depends on the tasks you care about.)

Next: [thirteen lines of pseudocode become a running loop](harness-algorithm-1-in-python.md), on a laptop.


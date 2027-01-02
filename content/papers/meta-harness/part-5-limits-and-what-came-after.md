---
title: "Does the Search Fool Itself?"
description: "The best of many tries always looks a little better than it is. We measure this luck with a simulation and a small model, and ask how much it matters for the results of Meta-Harness."
part: 5.1
covers: "§5, §4.3, Figure 7, Appendix D"
date: 2026-10-18
tags: [agents, harness-engineering, overfitting, evaluation, self-improvement]
---

Forty students know exactly the same amount. Each takes a test of 100 questions, and you give the prize to the highest score. The winner looks special. They were only lucky.

A search that tries 40 versions of a **harness**, the code around a language model, and keeps the best one is in the same danger. This page asks how large the luck can be, where the paper is safe from it, and where it is not.

## What the authors claim in the Discussion {§5}

> [!PAPER] · §5
> [![The first lines of Section 5, with generalize to out-of-distribution classification datasets, unseen base models in the math setting, a few hours and readable, transferable strategies highlighted](/img/papers/meta-harness/p5-discussion.png)](/img/papers/meta-harness/p5-discussion.png)
>
> **What it says:** the discovered harnesses "generalize to out-of-distribution classification datasets" (Table 5) and "to unseen base models in the math setting" (Table 6). A search run "completes in a few hours of wall-clock time" and produces "readable, transferable strategies".
>
> **What it means:**
>
> The authors make three claims here. The harnesses work on data the search never saw. They work with models the search never used. And a person can read them, because they are short Python programs, not a list of numbers.
>
> Each claim has a limit. "Generalize" was tested on text classification and math, but not on TerminalBench-2, where the search and the final score used the same tasks. "A few hours" is wall-clock time; it does not count the computation. "Readable" helps a human find overfitting, but someone must still do the reading.

> [!DEFINITION] Overfitting
> A result that is good on the data used to choose it, and worse on new data. A student who learns the answers to last year's exam by heart can score 100 on that exam and fail a new one. In harness search, the "exam" is the set of tasks that scores each candidate.

## Overfitting in code space {§5, Figure 7}

> [!PAPER] · §5
> [![Lines of Section 5, with overfitting in code space is also more inspectable, brittle if-chains or hard-coded class mappings, and weight-space overfitting is not highlighted](/img/papers/meta-harness/p5-overfit-code.png)](/img/papers/meta-harness/p5-overfit-code.png)
>
> **What it says:** "Overfitting in code space is also more inspectable: brittle if-chains or hard-coded class mappings are visible on inspection in a way that weight-space overfitting is not."
>
> **What it means:**
>
> When a neural network overfits, the damage hides in millions of weights. Nobody can point at one weight and say "this one memorised question 17". A harness is different. If the proposer writes `if "chess" in task: install_stockfish()`, a person can see that line. Then they can ask: is it a general rule, or a trick for one known task?
>
> Note the word "inspectable". It means overfitting can be found, not that it cannot happen. The search still picks the candidate with the best score on a fixed set of tasks. Any choice of "best of many" on a fixed set can reward luck. The next experiments show how large that effect is.

> [!DEFINITION] Search set and test set
> The **search set** is the set of tasks that scores each candidate harness during the search. The proposer sees these scores and traces. The **test set** is a separate set of tasks that is used once, at the end, to report the result. [The method page](part-2-the-method.md#the-search-loop) shows where each one enters the loop.

> [!PAPER] · Figure 7
> [![Figure 7 of the paper: three scatter plots for LawBench, Symptom2Disease and USPTO. Each pink dot is a discovered harness, placed by its search-set accuracy on the horizontal axis and its test accuracy on the vertical axis. Baselines such as zero-shot, few-shot and ACE are labelled. A dashed diagonal shows y equal to x](/img/papers/meta-harness/p5-figure7.png)](/img/papers/meta-harness/p5-figure7.png)
>
> **What it says:** "Search-set vs. test accuracy per dataset for discovered text-classification strategies. Each pink dot is a discovered strategy; baselines are labeled. The dashed diagonal is $$y=x$$."
>
> **What it means:**
>
> Each dot is one harness. Its place left to right is its score on the search set. Its place bottom to top is its score on the test set. A dot on the dashed line scored the same on both. A dot below the line did worse on the test set than on the search set, which is what overfitting looks like.
>
> Read the three panels by eye, because the paper gives no numbers for this figure. On LawBench the dots climb with the line: a better search score mostly means a better test score. On Symptom2Disease most dots sit above the line, in a flat band near 85 to 90 percent test accuracy. On USPTO the dots with the best search scores, near 30 percent, have test scores of only about 16 to 19 percent.
>
> Two cautions help here. First, Appendix D says the search set should be hard for the baseline, so search scores can sit lower than test scores for every harness. What matters is the order: does a higher search score predict a higher test score? Second, the selected harness has 48.6 percent average test accuracy (Table 2), and the best search-set accuracy is 56.7 (Table 4). The paper does not say these two numbers belong to one harness, so their difference is not a measured overfitting gap.

> [!PAPER] · Appendix D
> [![A bullet of Appendix D, with filtering for examples that the baseline gets wrong, the search has little to optimize if the baseline already saturates the evaluation, and roughly 50 full evaluations per run highlighted](/img/papers/meta-harness/p5-appd-set-a.png)](/img/papers/meta-harness/p5-appd-set-a.png)
> [![The continuation on the next page, with 88 problems for math retrieval and a fast, discriminative eval is more valuable than a large one highlighted](/img/papers/meta-harness/p5-appd-set-b.png)](/img/papers/meta-harness/p5-appd-set-b.png)
>
> **What it says:** build the search set by "filtering for examples that the baseline gets wrong" or by picking difficult ones. Keep it small, "for roughly 50 full evaluations per run (50–100 examples in our classification experiments, 88 problems for math retrieval)". "A fast, discriminative eval is more valuable than a large one."
>
> **What it means:**
>
> This is good engineering advice, and it also explains Figure 7. If the search set holds the cases the baseline fails, most harnesses will score lower there than on a normal test set. Take ten cases that the baseline got wrong: its search score is 0 by construction. So a dot above the diagonal is no surprise, and a gap alone does not prove overfitting.
>
> The advice has a price. A search set of 50 to 100 examples is small, and the loop compares dozens of candidates on it. The smaller the set, the more one lucky example moves a score. We measure that effect next.

## How much luck can a search buy? (code)

Take the 40 students again, and let each one know exactly 40 percent of the material. Their scores will not all be 40, because some get lucky questions. The top score is high mostly by luck. Statisticians call this the **winner's curse**.

> [!DEFINITION] Winner's curse
> When you choose the best of many noisy scores, the chosen score is too high on average. The reason is the choice itself: the winner is often the candidate whose noise happened to be largest. A new, independent measurement of the winner falls back towards its true value.

Here is the same idea as code. **Method 1** simulates it: 40 candidates, each truly 40 percent accurate, each scored on 100 random examples, and we keep the best score. We repeat this 2,000 times and average.

```python
def best_of_n_sim(true_acc, n_cand, n_search, trials, seed=0):
    """Method 1: simulate. Every candidate has the same true accuracy; we keep the best search score."""
    rng = random.Random(seed)
    best = []
    for _ in range(trials):
        scores = [sum(rng.random() < true_acc for _ in range(n_search)) for _ in range(n_cand)]
        best.append(max(scores) / n_search)
    return 100 * sum(best) / trials
```

**Method 2** gets the exact answer with the binomial distribution of the `scipy` library. One candidate's number of correct answers out of $$n$$ follows a binomial distribution with cumulative probability $$F(k)$$. We assume that the candidates make their mistakes independently. Then we may multiply their chances, and all $$N$$ of them are at most $$k$$ with probability $$F(k)^N$$.

The expected best score is the sum of the chances that it reaches each value. It counts right answers; times $$100/n$$ it is a percentage:

$$
\mathbb{E}[\max] = \sum_{k=1}^{n} P(\max \ge k) = \sum_{k=1}^{n} \left(1 - F(k-1)^N\right)
$$

Read it from left to right. $$\mathbb{E}[\max]$$ is the average best number of correct answers. $$P(\max \ge k)$$ is the chance that the best candidate gets at least $$k$$ right. $$F(k-1)^N$$ is the chance that all $$N$$ candidates get $$k-1$$ or fewer right. The minus sign turns "nobody reaches $$k$$" into "at least one reaches $$k$$".

Why may we add up chances? A best score of 3 counts once in "at least 1", once in "at least 2" and once in "at least 3". That makes 3 in total, so the sum of these chances is the average.

A tiny example: one question ($$n = 1$$), chance 0.5, two candidates ($$N = 2$$). Then $$F(0) = 0.5$$, and the sum is $$1 - 0.5^2 = 0.75$$. One candidate alone would average 0.5. The choice of the better one added 0.25 from luck alone. With $$N = 1$$ the formula gives the plain average $$n p$$.

```python
def best_of_n_exact(true_acc, n_cand, n_search):
    """Method 2: exact. P(max >= k) = 1 - F(k-1)^N, and E[max] = sum over k of P(max >= k)."""
    F = stats.binom(n_search, true_acc).cdf(np.arange(n_search))      # F(0) ... F(n-1)
    return 100 * np.sum(1 - F ** n_cand) / n_search
```

The two methods agree, and the answer is large:

```text
40 candidates, all truly 40% accurate, search set of 100 examples
expected best search score: simulation 50.70%, exact 50.68%, agree within 0.3: True
the winner looks 10.7 points better than it is
inflation of the best search score (points), exact:
  candidates  n=50     n=88     n=100    n=250    
           1  0.0      0.0      0.0      0.0      
           4  7.1      5.4      5.1      3.2      
          10  10.7     8.1      7.6      4.8      
          40  15.1     11.4     10.7     6.7      
         109  17.8     13.4     12.6     7.9      
```

The sizes in the table come from the paper. Text classification had 40 candidates and math retrieval 109. The search sets held 50 to 100 examples for classification. For math, §4.2 says 250 and Appendix D says 88, so we show both.

With 40 equal candidates and 100 examples, the winner looks 10.7 points better than it is. More candidates make the effect larger. A larger search set makes it smaller.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_luck"></div><figcaption>All candidates are equally good: 40%, the amber level. Their scores on 100 questions still differ by luck. Go from 1 to 40 candidates and watch the highest tower. It is chosen because it is the highest, and it looks 10.7 points too good.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 640 340" role="img" aria-label="Inflation of the best search score against the number of candidates, for four search-set sizes"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="290.0" x2="450" y2="290.0"/><text class="t-tick" x="56.0" y="294.0" text-anchor="end">0</text><line class="grid" x1="64" y1="225.0" x2="450" y2="225.0"/><text class="t-tick" x="56.0" y="229.0" text-anchor="end">5</text><line class="grid" x1="64" y1="160.0" x2="450" y2="160.0"/><text class="t-tick" x="56.0" y="164.0" text-anchor="end">10</text><line class="grid" x1="64" y1="95.0" x2="450" y2="95.0"/><text class="t-tick" x="56.0" y="99.0" text-anchor="end">15</text><line class="grid" x1="64" y1="30.0" x2="450" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">20</text><text class="t-tick" x="64.0" y="310.0" text-anchor="middle">1</text><text class="t-tick" x="178.1" y="310.0" text-anchor="middle">4</text><text class="t-tick" x="253.5" y="310.0" text-anchor="middle">10</text><text class="t-tick" x="367.5" y="310.0" text-anchor="middle">40</text><text class="t-tick" x="450.0" y="310.0" text-anchor="middle">109</text><line class="axis" x1="64" y1="290" x2="450" y2="290"/><polyline class="l1" points="64.0,290.0 178.1,197.1 253.5,150.5 367.5,93.5 450.0,58.8"/><g class="mark"><title>search set 50, 1: 0.0</title><circle class="s1 ring" cx="64.0" cy="290.0" r="5"/></g><g class="mark"><title>search set 50, 4: 7.1</title><circle class="s1 ring" cx="178.1" cy="197.1" r="5"/></g><g class="mark"><title>search set 50, 10: 10.7</title><circle class="s1 ring" cx="253.5" cy="150.5" r="5"/></g><g class="mark"><title>search set 50, 40: 15.1</title><circle class="s1 ring" cx="367.5" cy="93.5" r="5"/></g><g class="mark"><title>search set 50, 109: 17.8</title><circle class="s1 ring" cx="450.0" cy="58.8" r="5"/></g><polyline class="l2" points="64.0,290.0 178.1,220.0 253.5,184.9 367.5,142.0 450.0,115.9"/><g class="mark"><title>search set 88, 1: 0.0</title><circle class="s2 ring" cx="64.0" cy="290.0" r="5"/></g><g class="mark"><title>search set 88, 4: 5.4</title><circle class="s2 ring" cx="178.1" cy="220.0" r="5"/></g><g class="mark"><title>search set 88, 10: 8.1</title><circle class="s2 ring" cx="253.5" cy="184.9" r="5"/></g><g class="mark"><title>search set 88, 40: 11.4</title><circle class="s2 ring" cx="367.5" cy="142.0" r="5"/></g><g class="mark"><title>search set 88, 109: 13.4</title><circle class="s2 ring" cx="450.0" cy="115.9" r="5"/></g><polyline class="l3" points="64.0,290.0 178.1,224.3 253.5,191.5 367.5,151.2 450.0,126.7"/><g class="mark"><title>search set 100, 1: 0.0</title><circle class="s3 ring" cx="64.0" cy="290.0" r="5"/></g><g class="mark"><title>search set 100, 4: 5.1</title><circle class="s3 ring" cx="178.1" cy="224.3" r="5"/></g><g class="mark"><title>search set 100, 10: 7.6</title><circle class="s3 ring" cx="253.5" cy="191.5" r="5"/></g><g class="mark"><title>search set 100, 40: 10.7</title><circle class="s3 ring" cx="367.5" cy="151.2" r="5"/></g><g class="mark"><title>search set 100, 109: 12.6</title><circle class="s3 ring" cx="450.0" cy="126.7" r="5"/></g><polyline class="l4" points="64.0,290.0 178.1,248.5 253.5,227.8 367.5,202.4 450.0,187.0"/><g class="mark"><title>search set 250, 1: 0.0</title><circle class="s4 ring" cx="64.0" cy="290.0" r="5"/></g><g class="mark"><title>search set 250, 4: 3.2</title><circle class="s4 ring" cx="178.1" cy="248.5" r="5"/></g><g class="mark"><title>search set 250, 10: 4.8</title><circle class="s4 ring" cx="253.5" cy="227.8" r="5"/></g><g class="mark"><title>search set 250, 40: 6.7</title><circle class="s4 ring" cx="367.5" cy="202.4" r="5"/></g><g class="mark"><title>search set 250, 109: 7.9</title><circle class="s4 ring" cx="450.0" cy="187.0" r="5"/></g><line class="grid" x1="456.0" y1="58.8" x2="466.0" y2="58.8"/><rect class="s1" x="470.0" y="53.8" width="10" height="10" rx="2"/><text class="t-note" x="486.0" y="62.8" text-anchor="start">search set 50: 17.8</text><line class="grid" x1="456.0" y1="115.9" x2="466.0" y2="115.9"/><rect class="s2" x="470.0" y="110.9" width="10" height="10" rx="2"/><text class="t-note" x="486.0" y="119.9" text-anchor="start">search set 88: 13.4</text><line class="grid" x1="456.0" y1="126.7" x2="466.0" y2="132.9"/><rect class="s3" x="470.0" y="127.9" width="10" height="10" rx="2"/><text class="t-note" x="486.0" y="136.9" text-anchor="start">search set 100: 12.6</text><line class="grid" x1="456.0" y1="187.0" x2="466.0" y2="187.0"/><rect class="s4" x="470.0" y="182.0" width="10" height="10" rx="2"/><text class="t-note" x="486.0" y="191.0" text-anchor="start">search set 250: 7.9</text><text class="t-tick" x="257.0" y="330.0" text-anchor="middle">number of candidates (log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">points above the true 40%</text></svg><figcaption>How many points the best search score is above the true 40 percent, when every candidate is equally good. Each line is one search-set size. The effect grows with the number of candidates and shrinks as the search set grows. Exact values from the binomial distribution.</figcaption></figure>

Two things are different in a real search. First, harnesses around one model often fail on the same questions. Then their scores move together, and the luck is smaller. If all 40 made the same mistakes, there would be none.

Second, real harnesses are not equally good. But luck can still hide the best one. Let one harness be right in 50% and the other 39 in 40%, with 100 examples each. The best one then wins only about 46% of the time, if ties are broken by chance.

## Our own small Figure 7 (code)

Let us make the same picture with a real model. Our task model is Qwen2.5-0.5B-Instruct, a small open model that runs on a laptop. The task is SST-2: decide whether a short movie review is positive or negative. We split 420 reviews into three disjoint sets: 60 for search, 60 held out, and 300 for the test.

A "harness" here is the smallest thing that deserves the name: a function that turns a review into a prompt. Two templates, each with no examples or with four examples drawn by one of five seeds, give 12 harnesses.

Template A ends with `Review: ...` and `Sentiment:`. Template B ends with `Text: ...` and `Is this text positive or negative? Answer:`. The four examples are two positive and two negative ones. Shorter prompts are filled up on the left, so the last position is always the end of the prompt.

```python
def make_harness(template, seed):
    """A 'harness' here is a function from an input sentence to a prompt: a template plus 0 or 4 examples."""
    ex = [] if seed is None else shots(seed)
    head = ''.join(TEMPLATES[template].format(s=r['sentence'].strip()) + LABELS[r['label']] + '\n\n' for r in ex)
    return lambda s: head + TEMPLATES[template].format(s=s.strip())
```

To score a prompt, we ask the model which word is more likely next: " positive" or " negative". **Method 1** reads that from one forward pass: the log-probability of each label's token at the last position. **Method 2** asks the `transformers` library instead. When we give the model the label token as a training target, its built-in loss is minus the log-probability of that label.

```python
@torch.no_grad()
def scores_method1(prompts, bs=16):
    """Method 1: one forward pass; the log-probability of each label's token at the last position."""
    res = []
    for i in range(0, len(prompts), bs):
        enc = tok(prompts[i:i + bs], return_tensors='pt', padding=True).to(dev)
        logits = model(**enc).logits[:, -1, :]                         # (batch, vocab)
        logp = torch.log_softmax(logits.float(), dim=-1)[:, LABEL_IDS]  # (batch, 2)
        res.append(logp.cpu())
    return torch.cat(res)


@torch.no_grad()
def logprob_method2(prompt, label_word):
    """Method 2: the library's own loss. With labels on the label token only, loss = -log P(label | prompt)."""
    ids_p = tok(prompt, return_tensors='pt').input_ids
    ids_l = tok(label_word, return_tensors='pt').input_ids
    ids = torch.cat([ids_p, ids_l], dim=1).to(dev)
    labels = ids.clone()
    labels[:, :ids_p.shape[1]] = -100                                  # ignore the prompt positions
    return -model(input_ids=ids, labels=labels).loss.item()
```

The two scorers agree to about three parts in a hundred thousand. Then every harness is scored on all three sets:

```text
label scoring check on 5 prompts: max difference ours vs library loss = 2.96e-05, agree: True
harness         search  held-out   test
A-zero           83.3%     86.7%  87.3%
A-4shot-s1       91.7%     95.0%  91.3%
A-4shot-s2       90.0%     95.0%  92.0%
A-4shot-s3       90.0%     85.0%  90.0%
A-4shot-s4       88.3%     90.0%  89.7%
A-4shot-s5       93.3%     93.3%  90.0%
B-zero           66.7%     68.3%  72.7%
B-4shot-s1       80.0%     86.7%  84.3%
B-4shot-s2       80.0%     81.7%  81.7%
B-4shot-s3       83.3%     85.0%  86.0%
B-4shot-s4       83.3%     78.3%  79.3%
B-4shot-s5       76.7%     73.3%  73.7%
chosen by search score: A-4shot-s5: search 93.3%, test 90.0%, gap +3.3 points
best on test (unknown during search): A-4shot-s2 at 92.0%; mean test of all 12: 84.8%
rank correlation of search and test over 12 harnesses: ours 0.912, scipy 0.912, agree: True
standard error of one accuracy on 60 examples near 93%: 3.2 points
```

<figure class="fig"><svg viewBox="0 0 640 430" role="img" aria-label="Search-set accuracy against test accuracy for 12 prompt harnesses on SST-2, with the line y = x"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="70" y1="374.0" x2="450" y2="374.0"/><line class="grid" x1="70.0" y1="30" x2="70.0" y2="374"/><text class="t-tick" x="62.0" y="378.0" text-anchor="end">60%</text><text class="t-tick" x="70.0" y="394.0" text-anchor="middle">60%</text><line class="grid" x1="70" y1="288.0" x2="450" y2="288.0"/><line class="grid" x1="165.0" y1="30" x2="165.0" y2="374"/><text class="t-tick" x="62.0" y="292.0" text-anchor="end">70%</text><text class="t-tick" x="165.0" y="394.0" text-anchor="middle">70%</text><line class="grid" x1="70" y1="202.0" x2="450" y2="202.0"/><line class="grid" x1="260.0" y1="30" x2="260.0" y2="374"/><text class="t-tick" x="62.0" y="206.0" text-anchor="end">80%</text><text class="t-tick" x="260.0" y="394.0" text-anchor="middle">80%</text><line class="grid" x1="70" y1="116.0" x2="450" y2="116.0"/><line class="grid" x1="355.0" y1="30" x2="355.0" y2="374"/><text class="t-tick" x="62.0" y="120.0" text-anchor="end">90%</text><text class="t-tick" x="355.0" y="394.0" text-anchor="middle">90%</text><line class="grid" x1="70" y1="30.0" x2="450" y2="30.0"/><line class="grid" x1="450.0" y1="30" x2="450.0" y2="374"/><text class="t-tick" x="62.0" y="34.0" text-anchor="end">100%</text><text class="t-tick" x="450.0" y="394.0" text-anchor="middle">100%</text><line class="axis" x1="70.0" y1="374.0" x2="450.0" y2="30.0" style="stroke-dasharray:5 5"/><text class="t-muted" x="446.0" y="46.0" text-anchor="end">y = x</text><g class="mark"><title>A-zero: search 83.3%, test 87.3%</title><circle class="s1 ring" cx="291.7" cy="138.9" r="6"/></g><g class="mark"><title>A-4shot-s1: search 91.7%, test 91.3%</title><circle class="s1 ring" cx="370.8" cy="104.5" r="6"/></g><g class="mark"><title>A-4shot-s2: search 90.0%, test 92.0%</title><circle class="s1 ring" cx="355.0" cy="98.8" r="6"/></g><g class="mark"><title>A-4shot-s3: search 90.0%, test 90.0%</title><circle class="s1 ring" cx="355.0" cy="116.0" r="6"/></g><g class="mark"><title>A-4shot-s4: search 88.3%, test 89.7%</title><circle class="s1 ring" cx="339.2" cy="118.9" r="6"/></g><g class="mark"><title>A-4shot-s5: search 93.3%, test 90.0%</title><circle class="s1 ring" cx="386.7" cy="116.0" r="6"/></g><g class="mark"><title>B-zero: search 66.7%, test 72.7%</title><circle class="s2 ring" cx="133.3" cy="265.1" r="6"/></g><g class="mark"><title>B-4shot-s1: search 80.0%, test 84.3%</title><circle class="s2 ring" cx="260.0" cy="164.7" r="6"/></g><g class="mark"><title>B-4shot-s2: search 80.0%, test 81.7%</title><circle class="s2 ring" cx="260.0" cy="187.7" r="6"/></g><g class="mark"><title>B-4shot-s3: search 83.3%, test 86.0%</title><circle class="s2 ring" cx="291.7" cy="150.4" r="6"/></g><g class="mark"><title>B-4shot-s4: search 83.3%, test 79.3%</title><circle class="s2 ring" cx="291.7" cy="207.7" r="6"/></g><g class="mark"><title>B-4shot-s5: search 76.7%, test 73.7%</title><circle class="s2 ring" cx="228.3" cy="256.5" r="6"/></g><circle class="axis" cx="386.7" cy="116.0" r="11" style="fill:none;stroke-width:2"/><text class="t-note" x="372.7" y="102.0" text-anchor="end">chosen by search score: A-4shot-s5</text><circle class="axis" cx="355.0" cy="98.8" r="11" style="fill:none;stroke-width:2"/><text class="t-note" x="341.0" y="120.8" text-anchor="end">best on test: A-4shot-s2</text><rect class="s1" x="472" y="40" width="10" height="10" rx="2"/><text class="t-note" x="488.0" y="49.0" text-anchor="start">template A (Review: ...)</text><rect class="s2" x="472" y="62" width="10" height="10" rx="2"/><text class="t-note" x="488.0" y="71.0" text-anchor="start">template B (Text: ...)</text><text class="t-muted" x="472.0" y="100.0" text-anchor="start">Each dot is one prompt</text><text class="t-muted" x="472.0" y="116.0" text-anchor="start">harness around</text><text class="t-muted" x="472.0" y="132.0" text-anchor="start">Qwen2.5-0.5B-Instruct.</text><text class="t-muted" x="472.0" y="156.0" text-anchor="start">Dots above the line did</text><text class="t-muted" x="472.0" y="172.0" text-anchor="start">better on the test set</text><text class="t-muted" x="472.0" y="188.0" text-anchor="start">than on the search set.</text><text class="t-tick" x="260.0" y="418.0" text-anchor="middle">search-set accuracy (60 examples)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">test accuracy (300 examples)</text></svg><figcaption>Our 12 prompt harnesses around Qwen2.5-0.5B-Instruct on SST-2. Left to right is the accuracy on 60 search reviews, bottom to top the accuracy on 300 test reviews. The dashed line is y = x. The harness with the best search score (93.3 percent) gets 90.0 percent on the test set; a different harness is best on the test set at 92.0 percent.</figcaption></figure>

Both lessons of Figure 7 show up. The search worked: it chose a good harness, and the search order and the test order agree well. The **rank correlation** is 0.912. But the chosen harness scored 3.3 points lower on the test, and it was not the best one there.

With only 60 search reviews, one review is 1.7 points, and the standard error of one score is about 3 points. The winner had 56 right answers and the next one 55. A lead of one review is well within that noise.

> [!DEFINITION] Rank correlation (Spearman)
> Sort the harnesses by search score and give them ranks 1, 2, 3 and so on. Equal scores share the average rank: places 3 and 4 both get 3.5. Do the same by test score. 
>
> Spearman says how well the two lists of ranks move together. It is 1 for the same order, near 0 for no common trend, and -1 for the reverse order.

We wrote the rank correlation from scratch (`spearman` in the script: rank, then Pearson correlation) and checked it against `scipy.stats.spearmanr`. Both give 0.912.

What our run cannot show: our harnesses are 12 fixed prompts, not programs that a proposer wrote after reading traces. Our task model has 0.5 billion parameters, while the paper's classifier is GPT-OSS-120B. So our numbers show the selection effect, not the size of the paper's gains. [Our own search](harness-the-scripted-search.md#the-test-set-at-last) measures the same gap in a full loop: its winner falls from 58% to 50%.

## TerminalBench-2: search and test on the same tasks {§4.3}

> [!PAPER] · §4.3
> [![A paragraph of Section 4.3, with we perform search and final evaluation on the same 89-task benchmark, discovery problem, and regex-based audits for task-specific string leakage highlighted](/img/papers/meta-harness/p5-tbench-same.png)](/img/papers/meta-harness/p5-tbench-same.png)
>
> **What it says:** "we perform search and final evaluation on the same 89-task benchmark". The authors treat it as a "discovery problem". They say this is common practice, and that a separate split "would materially weaken the search signal". They check for overfitting "by manual inspection and regex-based audits for task-specific string leakage".
>
> **What it means:**
>
> On text classification and math, the search set and the test set are different. On TerminalBench-2 they are the same 89 tasks. So the scores in Table 7 (76.4 percent with Opus 4.6, 37.6 with Haiku 4.5) come from the exam the search practised on. The winner's curse applies to them too.
>
> The authors are open about this, and their reasons are real. The benchmark is small, each run is expensive, and other teams also tune their agents on the same public tasks. A "discovery problem" means the goal is to find one good configuration for this benchmark, not to predict how it does on new tasks.
>
> The audits catch one kind of overfitting: a harness that mentions a task by name. They cannot catch the quieter kind, where a general-looking change happens to help these 89 tasks more than others. [Later work](harness-what-came-after.md#rethinking-the-evaluation-of-harness-evolution-july-2026) tested a question like this for another harness search.

> [!DEFINITION] Pass rate (pass@1)
> The share of tasks an agent solves in one attempt each. On TerminalBench-2 a task passes when its own tests pass. A pass rate of 37.6 percent on 89 tasks is about 33 to 34 tasks, depending on how many runs are averaged.

## One task is 1.12 points (code)

A benchmark with 89 tasks moves in steps of 100 / 89 = 1.12 points. The **standard error** tells us how far one measured pass rate typically is from the true one, when only luck is at work.

> [!DEFINITION] Standard error
> The typical size of the random error in a measured average. For a pass rate $$p$$ on $$n$$ independent tasks it is $$\sqrt{p(1-p)/n}$$. A rough 95 percent range is the measured value plus or minus 1.96 standard errors.

Where does the formula come from? One task gives 1 with chance $$p$$ and 0 otherwise. Its variance, the average squared distance from $$p$$, is $$p(1-p)^2 + (1-p)p^2 = p(1-p)$$. The average of $$n$$ independent tasks has a variance $$n$$ times smaller. The square root brings it back to the unit of the score.

The formula treats the tasks as equal draws. In a real benchmark some tasks are always easy or always hard, so two runs of one harness differ a little less than this.

For $$p = 0.644$$ and $$n = 89$$: $$0.644 \times 0.356 = 0.229$$, divided by 89 is 0.00258, and the square root is 0.0508, or 5.08 points. **Method 1** is that formula; **Method 2** asks `scipy` for the spread of the binomial distribution.

```python
def pass_rate_se(p, n):
    """Method 1: standard error of a pass rate p measured on n independent tasks, in points."""
    return 100 * math.sqrt(p * (1 - p) / n)


p0 = 0.644                                         # the Terminus-KIRA baseline in the Appendix A.2 search log
se1 = pass_rate_se(p0, N_TASKS)
se2 = 100 * stats.binom(N_TASKS, p0).std() / N_TASKS   # Method 2: the binomial distribution of scipy
```

```text
one task = 100 / 89 = 1.12 points
standard error at 64.4% on 89 tasks: from scratch 5.08 points, scipy 5.08 points, same: True
rough 95% range for one run: 64.4 +- 9.9 points
  evo_marker_fix       -5.6 points = -5.0 tasks if each task ran once
  evo_single_confirm   -6.7 points = -6.0 tasks if each task ran once
  evo_strip_only       -1.1 points = -1.0 tasks if each task ran once
runs per task (1 to 10) that fit 64.4, 58.9, 57.8 and 63.3 exactly: [9, 10]
```

These numbers help to read [the log of a real search](harness-inside-a-search-run.md). A drop of 1.1 points is one task. To compare two scores we need the error of their difference. For two independent runs it is $$\sqrt{2}$$ times larger, $$1.414 \times 5.08 = 7.18$$ points. If each task ran once, even the drops of 5.6 and 6.7 points are smaller than that.

The last line of the output is a small puzzle. With 1 to 8 runs per task, the four percentages of the log are never whole numbers of passes. With 9 or 10 runs the steps are so small, about 0.1 points, that almost any number fits. So we cannot tell how many runs stand behind the log, and the paper does not say. The final score of 76.4% is different: the released code says that it uses five runs per task.

> [!TAKEAWAYS] Key takeaways
> - **The best of many looks too good.** With 40 equal, independent candidates and 100 examples, the winner looks 10.7 points better than it is.
> - **More candidates make it worse, more examples make it better.** A new test set gives the honest score.
> - **Text classification and math have separate test data.** TerminalBench-2 has not: search and final score use the same 89 tasks.
> - **On 89 tasks,** one task is 1.12 points, and the standard error near 64% is about 5 points.
> - **Code is easier to inspect than weights.** Overfitting can be found by reading, but somebody must read.

## Check yourself

<details><summary>In our SST-2 run, the chosen harness has 93.3% on search and 90.0% on test. Did the search fail?</summary>

No. It chose a good harness, and the two orders agree well (rank correlation 0.912). But it scored 3.3 points lower on new reviews. Luck in the choice can explain such a gap, and one run cannot say how much of it.

</details>

<details><summary>A search goes from 40 to 109 candidates, with 100 examples. What happens to the luck of the winner?</summary>

It grows from 10.7 to 12.6 points, if all candidates are equally good. To hold it down you need more examples.

</details>

**Try it yourself.** Three candidates answer one question, each with a chance of 0.5. What is the expected best score? (Answer: $$1 - 0.5^3 = 0.875$$.)

Next: [a look inside one real search run](harness-inside-a-search-run.md), with its failures.


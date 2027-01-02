---
title: "Against Other Optimizers: Is It the Traces?"
description: "Four rivals get the same proposer and the same budget. Then the paper takes the traces away, and the search gets much worse. And a first look at overfitting: search score against test score."
part: 3.2
covers: "§4.1, Tables 3 and 4, Figures 4 and 7"
date: 2026-10-18
tags: [meta-harness, harness-engineering, text-classification, retrieval, llm, pareto]
---

Give the same strong model 40 tries to write a better harness, the code around a language model. In one case it sees only the code and the score of each try. In another case it may open every prompt and every answer. Does the second one find better code?

The paper tests this in two ways. First it races Meta-Harness against other optimizers. Then it removes one source of information at a time. The task is the same each time: [label short texts](part-3-text-classification.md) with a frozen model.

## Against other optimizers {§4.1, Table 4, Figure 4}

> [!PAPER] · §4.1
> [![The paragraph Comparison vs text optimizers and its three bullets, with same proposer configuration, select candidates solely based on search-set performance, the same budget, independent samples from the seed, evolutionary search over programs with LLM mutation and proposal selection via the PUCT reuse rule highlighted](/img/papers/meta-harness/p3-optimizers.png)](/img/papers/meta-harness/p3-optimizers.png)
>
> **What it says:** for a fair test, every method uses the "same proposer configuration", they "select candidates solely based on search-set performance", and each gets "the same budget of proposal harness evaluations". The rivals are Best-of-N ("independent samples from the seed"), OpenEvolve ("evolutionary search over programs with LLM mutation") and TTT-Discover ("proposal selection via the PUCT reuse rule").
>
> **What it means:**
>
> This is a race with the same car and the same fuel. Every method uses the same strong model to write harnesses. Every method gets the same number of evaluations, because running a harness on the data is the slow and expensive step. Only the loop around the proposer changes: what it sees, and which earlier harness it starts from.
>
> Best-of-N is the control. It asks the proposer N times, each time from the same starting harness, and keeps the best. If a clever search cannot beat this, the search adds nothing. OpenEvolve keeps a database of programs and asks the model to mutate good ones. TTT-Discover uses a rule called PUCT to choose which earlier candidate to build on next. GEPA, the fourth rival in the results, improves a text by letting a model reflect on the traces of a few runs.

> [!DEFINITION] Evolutionary search
> A search that keeps a population of candidates, picks good ones as parents, and makes children by changing them (mutation) or mixing them. In OpenEvolve and AlphaEvolve, a language model writes the changes to a parent program.

> [!DEFINITION] PUCT
> A selection rule from game-playing tree search, used in AlphaGo and AlphaZero. It gives each candidate a value: its score, plus a bonus that is large when the candidate has been tried few times. The next step builds on the candidate with the largest value, so the search balances "use what works" with "try what is new".

> [!PAPER] · §4.1, Figure 4
> [![The paragraph that says Meta-Harness matches the best prior text optimizers in 0.1 times the evaluations, with surpasses theirs by more than 10 points, full experience history using a filesystem and smallest-context setting we study highlighted](/img/papers/meta-harness/p3-10x.png)](/img/papers/meta-harness/p3-10x.png)
> [![Figure 4: best search-set accuracy against the number of harness evaluations, 0 to 40, for Meta-Harness, TTT-Discover, Best-of-N, OpenEvolve and GEPA, with ACE, few-shot and zero-shot as dashed lines. The Meta-Harness line rises past 50% within 8 evaluations and ends near 57%](/img/papers/meta-harness/p3-figure4.png)](/img/papers/meta-harness/p3-figure4.png)
>
> **What it says:** Meta-Harness "matches the best prior text optimizers (OpenEvolve, TTT-Discover) in 0.1× the evaluations, and its final accuracy surpasses theirs by more than 10 points". The authors credit "full experience history using a filesystem". They also note that this is the "smallest-context setting we study". In Figure 4, "lines track the best-so-far", and Meta-Harness reaches the others' final accuracy "within the first 4 evaluations".
>
> **What it means:**
>
> Figure 4 is a race chart. The x axis counts harness evaluations, from 0 to 40. Each dot is one candidate's search-set accuracy. Each line is the best score found so far, so a line can only go up or stay flat. All lines start near 33%, close to the zero-shot score.
>
> The red line climbs fast. The paper says that it reaches the final level of OpenEvolve and TTT-Discover within 4 of the 40 evaluations. That is the "0.1×" claim: $$4 / 40 = 0.1$$. In the plot, the line passes that level at about the fifth.
>
> The introduction of the paper says "60 proposals" for the same comparison; the figure and §4.1 show 40. The red line keeps climbing to 56.7%, while the best rival, TTT-Discover, ends at 45.6%. These are search-set scores; the 48.6% of the selected harness is a test-set score.
>
> Best-of-N, the control with no search at all, ends at 44.2%, above OpenEvolve (43.3%) and GEPA (40.2%). That says something uncomfortable about the older methods: in this setting, their best result was hardly better than asking many times. Their typical candidate can be better: the median is 39.1% for OpenEvolve and 34.0% for Best-of-N.
>
> The last sentence of the paragraph is a prediction, not a result. Text classification has the shortest traces of the three domains. If the gap is already this large here, the authors expect it to grow on tasks with longer traces.

Table 4 of the paper gives the same race as numbers, on the search set: the median and best harness of each optimizer. Meta-Harness has a median of 50.0 and a best of 56.7. The best rival is TTT-Discover with a best of 45.6, and GEPA is lowest with 40.2.

> [!DEFINITION] Median
> The middle value when you sort a list. For the scores 30, 34, 50, 52 and 57, the median is 50. Half of the candidates are better and half are worse. So the median shows a typical candidate, not only the lucky best one.

## What the proposer must see: Table 3 {§4.1, Table 3}

> [!PAPER] · §4.1
> [![The paragraph that starts To isolate which parts of the proposer interface matter most, with a scores-only condition, LLM-generated summaries but no raw traces and access to execution traces highlighted](/img/papers/meta-harness/p3-ablation.png)](/img/papers/meta-harness/p3-ablation.png)
> [![The rest of the paragraph on page 7, with even its median candidate outperforms the best candidate found under either ablation and summaries do not recover the missing signal highlighted](/img/papers/meta-harness/p3-ablation-2.png)](/img/papers/meta-harness/p3-ablation-2.png)
>
> **What it says:** three proposers see different things: "a scores-only condition", a condition with "LLM-generated summaries but no raw traces", and the full interface "with access to execution traces". With full access, "even its median candidate outperforms the best candidate found under either ablation". The authors conclude that "summaries do not recover the missing signal".
>
> **What it means:**
>
> Imagine you fix cars, and a customer says only "it scored 6 out of 10 on the test drive". That is the scores-only proposer. Now a helper adds a short note, "it seemed slow on hills": that is the summary. Then you get the full recording of the drive, with every gear change and warning light: that is the execution trace. Only the last one lets you find the loose cable.
>
> The result is not close. Scores only gives a median of 34.6 and a best of 41.3. Scores plus summaries gives 34.9 and 38.7, so the summaries did not help, and the best even went down. The full interface gives 50.0 and 56.7. A typical full-access candidate beats the luckiest candidate of the other two.
>
> Why would a summary not help? A summary is a guess, made in advance, about which details matter. In harness search, the useful detail is often small: one wrong label that keeps coming back, or one retrieved example from the wrong class. A summary writer does not know which detail the proposer will need, so it can drop the very thing that would explain the failure.

> [!DEFINITION] Ablation
> An experiment that removes one part of a system and measures the change. If the score drops a lot, that part mattered.

> [!DEFINITION] Execution trace
> The full record of a harness run. For each example, it holds the exact prompt, the model's raw answer, the parsed label, the right label and the retrieved examples. Meta-Harness stores one trace per evaluated harness in its filesystem.

> [!PAPER] · Table 3
> [![Table 3: Scores Only, Scores + Summary and Meta-Harness full, with columns for scores, code, summaries and traces, median and best accuracy, and runs above zero-shot: 26, 23 and 39, with the meaning of > ZS highlighted](/img/papers/meta-harness/p3-table3.png)](/img/papers/meta-harness/p3-table3.png)
>
> **What it says:** all three conditions see scores and code; only the full one sees traces. The last column, "> ZS", is the "number of runs whose accuracy exceeded the zero-shot baseline": 26, 23 and 39.
>
> **What it means:**
>
> The last column is a second view of the same story. A candidate that cannot beat zero-shot is worse than doing nothing clever at all. With traces, 39 runs beat zero-shot; without them, only 26 and 23. Traces make the proposer fail less often, not only win bigger.
>
> Look at which boxes are ticked. Every row has the code of the earlier harnesses. So seeing the code is not enough; the gain comes with seeing what the code did on each example. That is the core design choice of the paper, and this table is its most direct test.

## Search set against test set: Figure 7 {§Appendix B.1, Figure 7}

> [!PAPER] · Figure 7
> [![Figure 7: three scatter plots, LawBench, Symptom2Disease and USPTO, of test accuracy against search-set accuracy, with pink dots for discovered strategies, labeled baselines and a dashed diagonal y = x](/img/papers/meta-harness/p3-figure7.png)](/img/papers/meta-harness/p3-figure7.png)
>
> **What it says:** "Search-set vs. test accuracy per dataset for discovered text-classification strategies. Each pink dot is a discovered strategy; baselines are labeled. The dashed diagonal is y=x."
>
> **What it means:**
>
> Each dot is one harness, placed by two scores: search-set accuracy across, test accuracy up. A dot on the diagonal scores the same on both. A dot far below the diagonal did well on the search set but not on new data: that is the picture of overfitting.
>
> In the middle panel, Symptom2Disease, most pink dots sit above the diagonal. Most found harnesses score between about 75 and 90 on the search set and between about 85 and 90 on the test set. They did not lose accuracy on new data. In LawBench, the dots spread more widely on both sides of the line. In USPTO, the harnesses with the best search scores, about 20 to 30, get only about 15 to 19 on the test.
>
> The trend matters as much as the place. In LawBench, the cloud of dots climbs along the diagonal: a better search score mostly means a better test score. That is what makes search possible at all. If the two scores did not move together, picking by search score would be picking at random. [Does the Search Fool Itself?](part-5-limits-and-what-came-after.md) looks at overfitting in code space.

<figure class="fig"><svg viewBox="0 0 680 380" role="img" aria-label="Search-set accuracy against test accuracy for our five harnesses. Points on the dashed line y = x score the same on both sets."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="326.0" x2="650" y2="326.0"/><text class="t-tick" x="56.0" y="330.0" text-anchor="end">30</text><line class="grid" x1="64" y1="282.9" x2="650" y2="282.9"/><text class="t-tick" x="56.0" y="286.9" text-anchor="end">40</text><line class="grid" x1="64" y1="239.7" x2="650" y2="239.7"/><text class="t-tick" x="56.0" y="243.7" text-anchor="end">50</text><line class="grid" x1="64" y1="196.6" x2="650" y2="196.6"/><text class="t-tick" x="56.0" y="200.6" text-anchor="end">60</text><line class="grid" x1="64" y1="153.4" x2="650" y2="153.4"/><text class="t-tick" x="56.0" y="157.4" text-anchor="end">70</text><line class="grid" x1="64" y1="110.3" x2="650" y2="110.3"/><text class="t-tick" x="56.0" y="114.3" text-anchor="end">80</text><line class="grid" x1="64" y1="67.1" x2="650" y2="67.1"/><text class="t-tick" x="56.0" y="71.1" text-anchor="end">90</text><line class="grid" x1="64" y1="24.0" x2="650" y2="24.0"/><text class="t-tick" x="56.0" y="28.0" text-anchor="end">100</text><text class="t-tick" x="64.0" y="346.0" text-anchor="middle">30</text><text class="t-tick" x="147.7" y="346.0" text-anchor="middle">40</text><text class="t-tick" x="231.4" y="346.0" text-anchor="middle">50</text><text class="t-tick" x="315.1" y="346.0" text-anchor="middle">60</text><text class="t-tick" x="398.9" y="346.0" text-anchor="middle">70</text><text class="t-tick" x="482.6" y="346.0" text-anchor="middle">80</text><text class="t-tick" x="566.3" y="346.0" text-anchor="middle">90</text><text class="t-tick" x="650.0" y="346.0" text-anchor="middle">100</text><line class="axis" x1="64" y1="326" x2="650" y2="326"/><line class="base-line" x1="64.0" y1="326.0" x2="650.0" y2="24.0"/><text class="t-tick" x="644.0" y="40.0" text-anchor="end">y = x</text><g class="mark"><title>zero-shot: 36, 40.6</title><circle class="s1 ring" cx="114.2" cy="280.4" r="7"/></g><text class="t-note" x="126.2" y="272.4" text-anchor="start">zero-shot (40.6)</text><g class="mark"><title>few-shot (8): 34, 40.1</title><circle class="s1 ring" cx="97.5" cy="282.5" r="7"/></g><text class="t-note" x="109.5" y="300.5" text-anchor="start">few-shot (8) (40.1)</text><g class="mark"><title>draft-verification: 84, 86.8</title><circle class="s1 ring" cx="516.1" cy="81.0" r="7"/></g><text class="t-note" x="504.1" y="85.0" text-anchor="end">draft-verification (86.8)</text><g class="mark"><title>label-primed query: 76, 79.7</title><circle class="s1 ring" cx="449.1" cy="111.5" r="7"/></g><text class="t-note" x="437.1" y="103.5" text-anchor="end">label-primed query (79.7)</text><g class="mark"><title>5-NN vote, no model: 90, 89.6</title><circle class="s2 ring" cx="566.3" cy="68.8" r="7"/></g><text class="t-note" x="554.3" y="56.8" text-anchor="end">5-NN vote, no model (89.6)</text><text class="t-tick" x="357.0" y="368.0" text-anchor="middle">search accuracy (%), 100 held-out training examples</text><text class="t-tick" x="14.0" y="16.0" text-anchor="start">test accuracy (%), 212 test examples</text></svg><figcaption>Our five harnesses: search accuracy (100 held-out training examples) across, test accuracy (212 test examples) up. The dashed line is y = x.</figcaption></figure>

We can draw the same picture for [five harnesses that we ran ourselves](harness-the-found-harnesses-tested.md) on Symptom2Disease with a small model.

They sit on or near the diagonal. Each scores about the same, or a little better, on the test split than on the search split. The order is also the same on both splits: 5-NN vote, then draft-verification, label-primed query, zero-shot and few-shot. That is the property a search needs, because the search set then gives a fair preview of the test set. We did not search, so we could not overfit; in a real search, the gap between the two scores is the first thing to watch.

> [!TAKEAWAYS] Key takeaways
> - **The race is fair in one way:** same proposer, same number of evaluations. Only the search loop and what the proposer sees change.
> - **Meta-Harness ends at 56.7%** on the search set. The best rival, TTT-Discover, ends at 45.6%, and plain Best-of-N at 44.2%.
> - **Traces are the key input.** With only scores or summaries, the best candidate (41.3, 38.7) is worse than the median candidate with full access (50.0).
> - **A search score is useful only if it moves with the test score.** Figure 7 shows this most clearly on LawBench. On USPTO, the best search scores shrink on the test.

## Check yourself

<details><summary>Why is Best-of-N the right control for a clever search?</summary>

It spends the same number of evaluations with no memory of earlier tries. If a search cannot beat it, the search rule adds nothing. Here OpenEvolve (43.3%) and GEPA (40.2%) end below it.

</details>

<details><summary>All three rows of Table 3 see the code of earlier harnesses. What does only the full row see?</summary>

The execution traces: for each example, the prompt, the answer and the right label.

</details>

**Try it yourself.** In Table 3, compare the median with full access (50.0) to the median with scores only (34.6). The gain is 15.4 points. Now compare the best ones, 56.7 and 41.3. What do the two gains tell you together? (Answer: both are 15.4 points, so the typical candidate improves as much as the luckiest one.)

Next: what do [the found harnesses](harness-two-found-harnesses.md) look like inside?


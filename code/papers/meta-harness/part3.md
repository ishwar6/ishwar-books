---
title: "Text Classification: the Task, the Score and the Cost"
description: "The first test of Meta-Harness: a model sorts short texts into classes, and the search writes the code that picks its examples. What Table 2, the Pareto frontier and nine new datasets show."
part: 3
covers: "§4.1, Tables 2, 5 and 9, Figure 3"
date: 2026-10-18
tags: [meta-harness, harness-engineering, text-classification, retrieval, llm, pareto]
---

A patient writes "I have a burning sensation in my stomach, and it is worse when I lie down". Which disease is it? A language model can guess, but its guess depends a lot on the solved cases that you show it first. Show too few, and it misses the pattern. Show too many, and the prompt is long and the model may lose the thread.

The code that picks those cases is a **harness**: the program around a model that decides what the model sees. Section 4.1 of the paper lets Meta-Harness write it. This page asks: how good is the harness that it found, and what does it cost in context?

## The task: online text classification {§4.1}

> [!PAPER] · §4.1
> [![The start of Section 4 and of Section 4.1, with Human-designed strategies, Program-search methods, receives labeled examples one at a time, updates its memory and GPT-OSS-120B highlighted](/img/papers/meta-harness/p3-setup.png)](/img/papers/meta-harness/p3-setup.png)
>
> **What it says:** each domain compares two kinds of rivals: "Human-designed strategies" and "Program-search methods". In text classification, "an LLM receives labeled examples one at a time, updates its memory, and is evaluated on a held-out test set". The classifier is "GPT-OSS-120B".
>
> **What it means:**
>
> Think of a new nurse at a clinic. Each day a few patients arrive, and a senior doctor gives the right diagnosis for each one. The nurse keeps a notebook of these cases. Later the nurse must name the disease for new patients alone, and may look in the notebook. That is the task here. The model is the nurse, and the harness is the way of using the notebook.
>
> The model itself never changes. GPT-OSS-120B is an open-weight model with about 120 billion parameters, and its weights stay frozen. Only the harness changes. It decides what goes into the notebook, which cases come out for a new patient, and how the prompt puts them together.
>
> The two kinds of rivals answer two different questions. The human-designed harnesses ask "is the search better than the best people?". The program-search methods ask "is this search better than other searches?". This page takes the first question; [the next one](harness-against-other-optimizers.md) takes the second.

> [!DEFINITION] Text classification
> A task where a model reads a piece of text and picks one name from a fixed list. Each name is a **class**, and the right class of a text is its **label**. Sorting e-mails into "spam" and "not spam" is text classification with two classes.

> [!DEFINITION] Online classification
> The labeled examples do not come as one big set before the test. They arrive one at a time, and the system may store each one in a **memory** before the next one arrives. The model is not trained on them; the harness only keeps them and shows some of them to the model later.

{{FIG:p3_online|The online setup. Labeled examples go into a memory. For a new description, the harness chooses what to take from the memory and what prompt to send. The model stays frozen; the search changes only the harness.}}

> [!PAPER] · §4.1
> [![The paragraph about the three datasets, with LawBench, Symptom2Disease, USPTO-50k, the class counts, zero-shot, few-shot, ACE, and MCE and producing 40 candidate harnesses highlighted](/img/papers/meta-harness/p3-datasets.png)](/img/papers/meta-harness/p3-datasets.png)
>
> **What it says:** three datasets, "chosen for difficulty and domain diversity": LawBench (criminal charges from case descriptions, 215 classes), Symptom2Disease (diseases from symptom descriptions, 22 classes) and USPTO-50k (precursor reactants from product molecules, 180 classes). The search starts from "zero-shot, few-shot, ACE, and MCE", and runs 20 iterations with two candidates each, "producing 40 candidate harnesses".
>
> **What it means:**
>
> The three datasets are far apart on purpose. LawBench is Chinese legal text with 215 possible charges. Symptom2Disease is short English text from patients, with 22 diseases. USPTO-50k is chemistry: the input is a molecule written as a string, and the label is the set of molecules that make it. A harness trick that only works on one kind of text will not help on all three.
>
> The search does not start from nothing. Its first population is four known harnesses, so the proposer can read their code and their failures before it writes anything new. Then it runs 20 rounds, and each round proposes two harnesses: 40 new candidates in total. [Part 2](part-2-the-method.md) shows this loop as Algorithm 1.
>
> We use the middle dataset, Symptom2Disease, for [our own runs](harness-the-found-harnesses-tested.md). It is public on Hugging Face, it has short texts, and its 22 classes fit in one prompt for a small model.

> [!DEFINITION] Search set and test set
> The **search set** is the data that scores each candidate during the search; the proposer sees these scores and traces. The **test set** is kept apart and is used only once, at the end, to report results. A harness that is good only on the search set has **overfit** to it.

## The baselines and Table 2 {§4.1}

> [!PAPER] · §4.1, Table 4
> [![The paragraph that compares Meta-Harness with ACE and MCE, next to Table 4, with reflective memory curation, a library of natural-language skills, reaches 48.6% accuracy, the context token counts and search set highlighted](/img/papers/meta-harness/p3-sota.png)](/img/papers/meta-harness/p3-sota.png)
> [![Footnote 2, with denotes the best discovered harness highlighted](/img/papers/meta-harness/p3-footnote2.png)](/img/papers/meta-harness/p3-footnote2.png)
>
> **What it says:** ACE "uses reflective memory curation to build context over time"; MCE "maintains and evolves a library of natural-language skills". The paper also runs zero-shot and few-shot prompts with 4 to all examples. The selected harness "reaches 48.6% accuracy, outperforming ACE by 7.7 points and MCE by 8.6 points", and "uses only 11.4K context tokens, versus 50.8K for ACE and 28.5K for MCE". The footnote says that in tables, the name Meta-Harness "denotes the best discovered harness".
>
> **What it means:**
>
> The two hand-built rivals are strong recent systems. ACE (Agentic Context Engineering) keeps a "playbook" of lessons: after each example, the model reflects on what went right or wrong and edits the playbook. MCE (Meta Context Engineering) keeps a library of written skills and improves that library over time. Both put a lot of text in front of the model. [Harnesses That People Write](harness-the-agent-loop.md) says more about ACE.
>
> The headline is two numbers together. The best found harness is 7.7 points more accurate than ACE, and it shows the model less than a quarter of ACE's extra text. A better score that costs more text would be a weaker claim; this one costs less.
>
> The footnote matters when you read the tables. "Meta-Harness" in a table row is not the search; it is the one harness file that the search picked. Here, that file is the one Appendix B.1 calls "Label-Primed Query".

> [!DEFINITION] Zero-shot and few-shot
> A **zero-shot** prompt gives the model the task and the input, and no solved examples. A **few-shot** prompt also gives some solved examples (input and right label). "Few-shot (8)" means 8 examples in the prompt.

> [!DEFINITION] Token and context
> A **token** is a piece of text that the model reads as one unit, often a word or part of a word. In English, one token is about four characters. The **context** is all the text in the prompt. The tables count the extra context a harness adds: zero-shot adds none.

> [!PAPER] · Table 2
> [![Table 2 and Figure 3 side by side. Table 2 lists USPTO, S2D and Law accuracy, average accuracy and context for Zero-Shot, Few-Shot (8), Few-Shot (32), Few-Shot (all), MCE, ACE and Meta-Harness, with the definition of Ctx highlighted](/img/papers/meta-harness/p3-table2.png)](/img/papers/meta-harness/p3-table2.png)
>
> **What it says:** "Test-set metrics for all harnesses on the three datasets. Ctx denotes additional input tokens in context (thousands)." Meta-Harness: 14.0 on USPTO, 86.8 on S2D, 45.0 on Law, 48.6 on average, with 11.4 thousand context tokens.
>
> **What it means:**
>
> Read the table one row at a time, from top to bottom. Each row adds more help to the same frozen model. Zero-shot gets 27.4% on average. Few-shot with all examples gets 40.8%, at 12.3 thousand extra tokens. ACE gets 40.9%, but needs 50.8 thousand. Meta-Harness gets 48.6% at 11.4 thousand: more accuracy than any row, and less context than Few-Shot (all).
>
> Now read the columns. On Symptom2Disease, accuracy goes from 63.2% (zero-shot) to 86.8%. On LawBench, it goes from 7.0% to 45.0%, more than six times higher ($$45.0 / 7.0 = 6.4$$). USPTO stays hard for everyone: the best row is ACE at 16.0%, and Meta-Harness gets 14.0%. The found harness does not win every column; it wins the average.
>
> One detail is easy to miss. The model is the same in every row. So all of these differences come from the code around the model, which is the paper's whole claim in one table.

## Two goals at once: the Pareto frontier {§4.1, Figure 3}

Before Figure 3, we need one idea. It answers the question "which of these options is best?" when two goals pull in different directions.

> [!DEFINITION] Pareto frontier
> Option A **dominates** option B if A is at least as good as B on every goal, and better on at least one. The **Pareto frontier** is the set of options that no other option dominates. For a harness, the goals are high accuracy and little context.

A small example makes it concrete. Take four harnesses, each written as (extra context, accuracy): A = (0, 30%), B = (2,000, 35%), C = (3,000, 33%), D = (5,000, 45%). C costs more than B and is less accurate, so B dominates C, and C is off the frontier. A, B and D each win on something: A is the cheapest, D is the most accurate, and B sits between them. So the frontier is A, B and D. No single winner exists; the frontier is the menu of good trade-offs, and the user picks from it.

> [!PAPER] · Figure 3, §4.1
> [![Figure 3: a scatter plot of test accuracy against additional context in characters. Red stars for the Pareto-optimal Meta-Harness harnesses form a curve above the purple few-shot points, the zero-shot cross and the MCE and ACE points far to the right](/img/papers/meta-harness/p3-figure3.png)](/img/papers/meta-harness/p3-figure3.png)
> [![The Accuracy-Context Tradeoffs paragraph, with joint preference for both accuracy and context cost and smooth accuracy-context Pareto curve in Figure 3 highlighted](/img/papers/meta-harness/p3-tradeoff.png)](/img/papers/meta-harness/p3-tradeoff.png)
>
> **What it says:** Figure 3 is the "Pareto frontier of accuracy vs. context tokens". Because the search writes free-form code, the authors "can express a joint preference for both accuracy and context cost", and the proposer finds harnesses "across a broad range of the frontier, yielding a smooth accuracy–context Pareto curve in Figure 3".
>
> **What it means:**
>
> In the plot, up is better and left is cheaper. The red stars are found harnesses on the frontier, joined by a dashed line. The purple dots are few-shot prompts with more and more examples. The red curve runs above the purple points: for a similar cost, the found harnesses are more accurate.
>
> Look at the right edge. MCE and ACE sit at about 115 thousand and 200 thousand characters, past a break in the axis. They are both more expensive and less accurate than the top red stars, so they are dominated.
>
> The paragraph says how this happened. Most optimizers need one number to maximize, so a person must first decide how much one point of accuracy is worth in tokens. Here the proposer gets the scores and a sentence that says both goals matter. It then writes some cheap harnesses and some expensive ones, and the frontier fills in.

> [!PAPER] · Table 9
> [![Table 9: eight Pareto-optimal discovered variants from Draft Verification at 5.4 thousand characters and 40.1% average to Label-Primed Query at 45.5 thousand characters and 48.6%, with the definition of Ctx in characters highlighted](/img/papers/meta-harness/p3-table9.png)](/img/papers/meta-harness/p3-table9.png)
>
> **What it says:** "Pareto-optimal discovered variants from the main text-classification search". The cheapest, Draft Verification, gets 40.1% on average with 5.4 thousand characters. The most accurate, Label-Primed Query, gets 48.6% with 45.5 thousand. "Ctx denotes average additional characters in input context (thousands)."
>
> **What it means:**
>
> These are the red stars of Figure 3, with names. Read down the "Avg" column and the "Ctx" column together: both go up on every row. That is what a frontier looks like as a table. Each step buys some accuracy with more context.
>
> The units changed. Table 2 counts tokens, and Table 9 counts characters. Label-Primed Query has 45.5 thousand characters here and 11.4 thousand tokens in Table 2. That is $$45.5 / 11.4 = 3.99$$ characters per token, close to the usual rate for English text, so the two tables agree.
>
> The names are worth reading too. "Contrastive", "Cluster Coverage", "Cascade Retrieval" and "Error-Annotated" sound like ways to choose which past examples go into the prompt. The paper explains only two of the eight, so for the others we have just the name. The frontier shows what each one costs in context.

## New datasets: Table 5 {§4.1, Table 5}

> [!PAPER] · §4.1, Table 5
> [![The out-of-distribution paragraph, with entirely new datasets unseen during search, 73.1%, ACE 70.2%, beyond 32 hurts performance in 7/9 tasks and 6/9 datasets highlighted](/img/papers/meta-harness/p3-ood.png)](/img/papers/meta-harness/p3-ood.png)
> [![Table 5: accuracy of zero-shot, few-shot with 8, 32 and all examples, ACE and Meta-Harness on nine new datasets, SciCite, FiNER, Amazon, FPB, GoEmotions, Banking77, AG News, SciTail and TweetEval Hate, with averages 67.0, 68.9, 69.6, 68.2, 70.2 and 73.1](/img/papers/meta-harness/p3-table5.png)](/img/papers/meta-harness/p3-table5.png)
>
> **What it says:** the selected harness is run on nine "entirely new datasets unseen during search". It gets the best average accuracy "(73.1%)", ahead of "ACE (70.2%)". More few-shot examples "beyond 32 hurts performance in 7/9 tasks". Meta-Harness is best on "6/9 datasets". It "outperforms the next best method by 2.9 points".
>
> **What it means:**
>
> This is the overfitting test. The harness was chosen on three datasets. If it only learned tricks for chemistry, law and symptoms, it would fail on bank questions or tweets. It does not fail: it wins on average. It is alone at the top on five of the nine datasets and ties on a sixth (SciTail, 91.3%). It does this with 7.3 thousand extra tokens, less than ACE's 11.7 thousand.
>
> The few-shot rows hide a useful lesson. Few-shot (32) has an average of 69.6%, and Few-shot (all) drops to 68.2%. More examples in the prompt is not always better: past some point, extra text can hurt. A likely reason is that it distracts the model. A good harness must choose examples, not only add them.
>
> The gains are not even. On SciCite, accuracy goes from 40.7% (ACE) to 53.3%. On three datasets another method is better: ACE on FiNER (74.0% against 67.0%) and on FPB (96.7% against 94.0%). Few-shot (32) is better on Banking77 (86.0% against 82.7%). A general strategy helps on average; it does not win every dataset.

> [!DEFINITION] Out-of-distribution (OOD)
> Data that differs from the data a system was built or tuned on: a new topic, a new style or a new set of classes. A method that does well out of distribution has learned something general, not a trick for one dataset.

> [!TAKEAWAYS] Key takeaways
> - **The task:** labeled examples arrive one at a time, a harness stores them, and a frozen model labels new texts. Only the harness changes.
> - **The score:** the selected harness gets 48.6% on average over three datasets, 7.7 points above ACE.
> - **The cost:** 11.4 thousand context tokens against 50.8 thousand for ACE.
> - **With two goals there is no single best harness.** The Pareto frontier drops a harness only if another is at least as good on both accuracy and context, and better on one.
> - **On nine new datasets** it gets 73.1% on average, against 70.2% for ACE. It is best on six of the nine, counting one tie, not on all.

## Check yourself

<details><summary>Meta-Harness loses to ACE on USPTO (14.0 against 16.0). Is the claim of the paper wrong?</summary>

No. The claim is about the average over the three datasets, and there it wins by 7.7 points. It does mean that the harness is not the best one for every kind of text.

</details>

<details><summary>Why test the chosen harness on nine more datasets?</summary>

The search chose it on three datasets. It could have learned tricks that work only there. New datasets show whether its way of using examples is general.

</details>

**Try it yourself.** Add a harness E = (4,000, 45%) to the small example with A, B, C and D. Which points are on the frontier now? (Answer: A, B and E. E is as accurate as D with less context, so it dominates D.)

Next: could [another optimizer](harness-against-other-optimizers.md) have found a harness this good?

<!--PAGE
slug: harness-against-other-optimizers
title: "Against Other Optimizers: Is It the Traces?"
description: "Four rivals get the same proposer and the same budget. Then the paper takes the traces away, and the search gets much worse. And a first look at overfitting: search score against test score."
covers: "§4.1, Tables 3 and 4, Figures 4 and 7"
-->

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

{{FIG:p3_search_test|Our five harnesses: search accuracy (100 held-out training examples) across, test accuracy (212 test examples) up. The dashed line is y = x.}}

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

<!--PAGE
slug: harness-two-found-harnesses
title: "Two Harnesses That the Search Found"
description: "One harness guesses first and then looks for evidence against its guess. The other shows every label and pairs of near twins. Both built in Python, with TF-IDF retrieval from scratch."
covers: "§4.1, Appendix B.1, Figures 5 and 6"
-->

A careful doctor has a first guess: acid reflux. Before writing it down, the doctor asks for two piles of old cases. One pile really was acid reflux. The other pile looked the same but was something else. Only then comes the answer.

No person told the search to work like this. Meta-Harness, which lets an agent write the code around a language model, found it. This page opens two harnesses that it found for [labeling texts](part-3-text-classification.md), and builds both. The question is: what does each one put in front of the model, and why?

## The two harnesses it found {§Appendix B.1}

> [!PAPER] · Appendix B.1
> [![The start of Appendix B.1, with a family of memory-based harnesses, the lowest-context frontier point, the highest-accuracy frontier point and What differs is the control flow highlighted](/img/papers/meta-harness/p3-b1.png)](/img/papers/meta-harness/p3-b1.png)
>
> **What it says:** the search finds "a family of memory-based harnesses". Two are described: Draft Verification, "the lowest-context frontier point", and Label-Primed Query, "the highest-accuracy frontier point". Both keep a memory of past labeled examples; "What differs is the control flow".
>
> **What it means:**
>
> Both harnesses start from the same notebook of solved cases. They differ in how they use it. Draft Verification asks the model twice, with a short prompt each time. Label-Primed Query asks once, with a long, carefully built prompt.
>
> "Control flow" is a programmer's word for the order of steps and the decisions between them: which call comes first, what the second call depends on. The paper's point is that the search changed the program, not only the words of the prompt. A prompt optimizer can rewrite text; it cannot add a second model call that depends on the first answer.

## Retrieval: finding the closest solved cases

Both harnesses need one tool: given a new description, find the most similar descriptions in the memory. The paper's Label-Primed Query uses TF-IDF for this, so we use TF-IDF in both.

> [!DEFINITION] TF-IDF
> A way to turn a text into a list of numbers, one per word. Each number is how often the word occurs in the text, times a weight that is large for rare words. [What a Harness Is](background-what-a-harness-is.md#a-harness-in-code-three-ways-to-fill-the-prompt) explains the formula step by step.

> [!DEFINITION] Cosine similarity
> A score for how much two lists of numbers point in the same direction: 1 for the same direction, 0 for nothing in common. For TF-IDF vectors of length 1, it is the dot product: multiply the two lists number by number and add.

The IDF of a word is

$$
\text{idf}(w) = \ln\frac{1 + n}{1 + \text{df}(w)} + 1
$$

Here $$n$$ is the number of texts in the memory, and $$\text{df}(w)$$ is the number of texts that contain the word $$w$$. The fraction is large when few texts contain the word. The logarithm $$\ln$$ shrinks large ratios, and the $$+1$$ terms avoid a division by zero and keep every weight above zero.

A tiny example: with $$n = 751$$ texts, a word in 1 text gets $$\ln(752 / 2) + 1 = 6.93$$. A word in all 751 texts gets $$\ln(752 / 752) + 1 = 1$$. Our real memory has 751 solved cases of Symptom2Disease.

There "and" is in 728 texts and gets a weight of 1.031. "heartburn" is in 20 texts and gets 4.578, more than four times as much. So two descriptions that share "heartburn" count as much more similar than two that share "and".

**Method 1, from scratch.** The functions below build the vocabulary, count document frequencies, compute the IDF, and make one unit-length row per text. `Memory.top` returns the indices of the `k` most similar memory texts; its `keep` argument lets a harness ask for "the closest texts with this label" or "with any other label".

```python
def tokenize(text):
    return TOKEN.findall(text.lower())


def tfidf_fit(docs):
    """Method 1: TF-IDF from scratch. Returns the vocabulary, the idf weights and the document matrix."""
    vocab = {w: i for i, w in enumerate(sorted({w for d in docs for w in tokenize(d)}))}
    df = np.zeros(len(vocab))                               # in how many documents each word appears
    for d in docs:
        for w in set(tokenize(d)):
            df[vocab[w]] += 1
    n = len(docs)
    idf = np.log((1 + n) / (1 + df)) + 1                    # rare words get a large weight, common words a small one
    return vocab, idf, tfidf_transform(docs, vocab, idf)


def tfidf_transform(docs, vocab, idf):
    X = np.zeros((len(docs), len(vocab)))                  # one row per document, one column per word
    for r, d in enumerate(docs):
        for w in tokenize(d):
            if w in vocab:
                X[r, vocab[w]] += 1                        # tf: how often the word appears in this document
    X *= idf                                               # tf x idf
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.where(norms == 0, 1, norms)


class Memory:
    """The labeled examples a harness has seen, with TF-IDF retrieval over their texts."""
    def __init__(self, examples):
        self.texts = [t for t, _ in examples]
        self.labels = [y for _, y in examples]
        self.vocab, self.idf, self.X = tfidf_fit(self.texts)

    def sims(self, query):
        q = tfidf_transform([query], self.vocab, self.idf)[0]
        return self.X @ q                                  # cosine similarity of the query with every memory text

    def top(self, query, k, keep=lambda i: True):
        order = np.argsort(-self.sims(query), kind='stable')
        return [int(i) for i in order if keep(i)][:k]
```

**Method 2, the library.** scikit-learn's `TfidfVectorizer` does the same in one line. The script fits both on the 751 memory texts, compares the two matrices, and checks that every test query gets the same five neighbours:

```python
T = Log('part3_tfidf')
vec = TfidfVectorizer()
Xs = vec.fit_transform(mem.texts).toarray()                     # Method 2: the library
cols = [vec.vocabulary_[w] for w in sorted(mem.vocab, key=mem.vocab.get)]
T(f'vocabulary: ours {len(mem.vocab)} words, scikit-learn {len(vec.vocabulary_)} words')
T(f'largest difference between the two matrices: {np.abs(mem.X - Xs[:, cols]).max():.2e}')
for w in ['and', 'stomach', 'burning', 'heartburn']:
    df = sum(w in set(tokenize(t)) for t in mem.texts)
    T(f'  word {w!r:<12} in {df:>3} of {len(mem.texts)} texts, idf = {mem.idf[mem.vocab[w]]:.3f}')
agree = 0
for q, _ in test:
    ours = mem.top(q, 5)
    lib = list(np.argsort(-(Xs @ vec.transform([q]).toarray()[0]), kind='stable')[:5])
    agree += ours == [int(i) for i in lib]
T(f'test queries with the same top-5 neighbours: {agree} of {len(test)}')
```

```text
vocabulary: ours 988 words, scikit-learn 988 words
largest difference between the two matrices: 1.11e-16
  word 'and'        in 728 of 751 texts, idf = 1.031
  word 'stomach'    in  69 of 751 texts, idf = 3.374
  word 'burning'    in  25 of 751 texts, idf = 4.365
  word 'heartburn'  in  20 of 751 texts, idf = 4.578
test queries with the same top-5 neighbours: 212 of 212
query: "I have a burning sensation in my stomach that comes and goes. It's worse when I eat and wh..."
  0.673  peptic ulcer disease     "I have a burning sensation in my upper stomach that comes an..."
  0.566  peptic ulcer disease     "I have a burning feeling in my stomach. It's worse when I ea..."
  0.561  gastroesophageal reflux disease "I have a burning sensation in my chest and throat. It feels ..."
  0.505  gastroesophageal reflux disease "I have a burning sensation in my throat that comes and goes,..."
  0.498  gastroesophageal reflux disease "I get heartburn and indigestion a lot. It's worse when I eat..."
```

The two matrices agree to $$10^{-16}$$, the size of a rounding error, and all 212 test queries get the same top 5. The last lines show the retrieval for our first test description. Its two nearest cases are peptic ulcer, the right answer. The next three are acid reflux (gastroesophageal reflux disease), which has very similar symptoms. A majority vote of the five would pick the wrong disease, three to two. Keep this example in mind.

## Draft Verification

> [!PAPER] · Figure 5, Appendix B.1
> [![Figure 5: a flowchart. Query plus memory goes to Retrieve top-5 similar examples, then Draft call initial label D. D goes to Retrieve confirmers equal to D and challengers not equal to D, then Verification call keep or revise D, then Final label](/img/papers/meta-harness/p3-figure5.png)](/img/papers/meta-harness/p3-figure5.png)
> [![The Draft Verification paragraph and its four bullets, with 5 confirmers with the same label, 5 challengers with different labels, depends on both the query and the draft prediction and falls back to a standard single-call few-shot prompt highlighted](/img/papers/meta-harness/p3-dv.png)](/img/papers/meta-harness/p3-dv.png)
>
> **What it says:** the first call makes a draft label from the 5 most similar examples. The second retrieval fetches "5 confirmers with the same label" and "5 challengers with different labels", and asks the model to keep or revise. "The key discovered behavior is that the second retrieval depends on both the query and the draft prediction". With too few examples, it "falls back to a standard single-call few-shot prompt".
>
> **What it means:**
>
> This is what a careful doctor does. First a quick guess: "it looks like acid reflux". Then a check: "show me the closest cases that really were acid reflux, and the closest cases that were something else". If a case from the second group looks more like this patient, change the guess.
>
> The clever part is the second search. A normal few-shot harness retrieves once, using only the patient's text. Here the second retrieval also uses the draft. The challengers are the cases that are most likely to prove the draft wrong. The model gets exactly the evidence it needs to catch its own mistake.
>
> It is cheap because both prompts are short: 5 examples, then 10. In Table 9 it is the cheapest frontier point, at 5.4 thousand characters. The cold-start rule is a sign of real code. With fewer than 5 examples in memory, the program cannot fill even the first prompt, so it uses a plain few-shot prompt.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_draft"></div><figcaption>Solved cases as dots, with similar ones close together. The first call reads the 5 nearest and writes a draft. The second call searches again with the draft in hand: 5 cases for it and 5 against it. Switch between the two calls.</figcaption></figure>

The authors' public repository ([stanford-iris-lab/meta-harness](https://github.com/stanford-iris-lab/meta-harness), folder `reference_examples/text_classification`) has the task, the data and some baseline harnesses. Every harness there is a class with two methods: `predict(input)` makes a label before the right answer is known, and `learn_from_batch(batch_results)` updates the memory afterwards. The two discovered files, `draft_verification.py` and `label_primed_query_anchored.py`, are not in it.

So our version follows the description above and Figure 5, and our prompts and exact retrieval are our own reading. `call` is the model call: it takes a prompt and returns a parsed label.

Four small helpers are in the full script. `TOKEN` is the pattern that splits a text into words, and `label_list` joins the valid labels with commas. `ASK` is the sentence that asks for the label only, and `few_shot` is the plain few-shot harness.

```python
def shots(mem, idx):
    return '\n\n'.join(f'Description: {mem.texts[i]}\nDisease: {mem.labels[i]}' for i in idx)


def draft_verification(q, mem, labels, call, k=5):
    """Figure 5. Call 1 drafts a label from the 5 nearest examples. Call 2 shows 5 examples that agree with the draft
    (confirmers) and 5 that do not (challengers), and keeps or revises the draft."""
    if len(mem.texts) < k:                                          # cold start: a single few-shot call
        return few_shot(q, mem, labels, call, n=len(mem.texts))
    near = mem.top(q, k)
    p1 = (f'Classify the patient description as one of these diseases: {label_list(labels)}.\n\n'
          f'Similar solved cases:\n\n{shots(mem, near)}\n\nDescription: {q}\n{ASK}')
    draft = call(p1)
    if draft is None:
        return None, [p1]
    confirm = mem.top(q, k, keep=lambda i: mem.labels[i] == draft)  # the second retrieval depends on the draft
    challenge = mem.top(q, k, keep=lambda i: mem.labels[i] != draft)
    p2 = (f'Classify the patient description as one of these diseases: {label_list(labels)}.\n\n'
          f'A first guess was: {draft}.\n\nCases WITH the label {draft}:\n\n{shots(mem, confirm)}\n\n'
          f'Similar cases with OTHER labels:\n\n{shots(mem, challenge)}\n\n'
          f'Description: {q}\nKeep the first guess or change it. {ASK}')
    return call(p2), [p1, p2]
```

The line with `confirm = mem.top(q, k, keep=lambda i: mem.labels[i] == draft)` is the "key discovered behavior": the second retrieval depends on the draft. Here is the second prompt for our first test description, as the script printed it. The draft was acid reflux, which is wrong:

```text
Classify the patient description as one of these diseases: allergy, arthritis, bronchial asthma, cervical spondylosis, chicken pox, common cold, dengue, diabetes, drug reaction, fungal infection, gastroesophageal reflux disease, hypertension, impetigo, jaundice, malaria, migraine, peptic ulcer disease, pneumonia, psoriasis, typhoid, urinary tract infection, varicose veins.

A first guess was: gastroesophageal reflux disease.

Cases WITH the label gastroesophageal reflux disease:

Description: I have a burning sensation in my chest and throat. It feels like acid or food is coming up into my throat. It's worse when I lie down. I also have heartburn and indigestion after I eat, and I sometimes throw up.
Disease: gastroesophageal reflux disease

Description: I have a burning sensation in my throat that comes and goes, and it's worse after I eat. I also have a bitter or sour aftertaste in my mouth sometimes.
Disease: gastroesophageal reflux disease

[... 3 more cases with this label ...]

Similar cases with OTHER labels:

Description: I have a burning sensation in my upper stomach that comes and goes. I also have heartburn, indigestion, and nausea.
Disease: peptic ulcer disease

Description: I have a burning feeling in my stomach. It's worse when I eat or drink. I also get heartburn, indigestion, and nausea.
Disease: peptic ulcer disease

[... 3 more cases with other labels ...]

Description: I have a burning sensation in my stomach that comes and goes. It's worse when I eat and when I lie down. I also have heartburn and indigestion.
Keep the first guess or change it. Answer with the disease name only.
----- model answer: 'gastroesophageal reflux disease'
```

## Label-Primed Query

> [!PAPER] · Figure 6, Appendix B.1
> [![Figure 6: a flowchart. Query plus memory goes to Label primer all valid labels and to TF-IDF retrieval query-anchored pairing. Retrieval feeds a Coverage block best example per label and Contrastive pairs similar examples different labels. All three go into Assemble one prompt, then Final label](/img/papers/meta-harness/p3-figure6.png)](/img/papers/meta-harness/p3-figure6.png)
> [![The Label-Primed Query paragraph and its four bullets, with a label primer listing the valid output labels, one query-relevant example per label, place highly similar examples with different labels side by side and TF-IDF retrieval highlighted](/img/papers/meta-harness/p3-lpq.png)](/img/papers/meta-harness/p3-lpq.png)
>
> **What it says:** one larger call built from three parts: "a label primer listing the valid output labels", a coverage section "with one query-relevant example per label", and contrastive pairs that "place highly similar examples with different labels side by side". Retrieval uses TF-IDF and "a query-anchored pairing rule".
>
> **What it means:**
>
> Think of a student before a multiple-choice exam. First they read all the possible answers: that is the label primer. Then they look at one solved question for every answer, close to the new one: that is the coverage block. Last, they study pairs of questions that look almost the same but have different answers: those are the contrastive pairs. The pairs show where the line between two answers is.
>
> Each block targets a different failure. Without the primer, the model may answer with a name that is not on the list. Without coverage, a rare class never shows up in the prompt, so the model forgets it exists. Without pairs, the model sees many similar cases but never the small detail that separates two close classes.
>
> This is the harness of the main text, the 48.6% row of Table 2. It is the most expensive frontier point in Table 9, at 45.5 thousand characters. The paper says only "query-anchored pairing rule that chooses contrasting examples from the same local neighborhood", so our pairing rule below is one reading of that sentence.

```python
def label_primed_query(q, mem, labels, call, n_pairs=4, pool=20):
    """Figure 6. One prompt in three blocks: the label primer, one query-relevant example per label (coverage),
    and pairs of close examples with different labels taken from the query's neighbourhood (contrastive pairs)."""
    s = mem.sims(q)
    coverage = []
    for lab in labels:                                              # the best example of every label
        own = [i for i in range(len(mem.texts)) if mem.labels[i] == lab]
        coverage.append(max(own, key=lambda i: s[i]))
    near = [int(i) for i in np.argsort(-s, kind='stable')[:pool]]  # the query's neighbourhood
    pairs, used = [], set()
    for a in near:                                                 # pair each close example with the closest one
        if a in used:                                              # that carries a different label
            continue
        b = next((j for j in near if j not in used and j != a and mem.labels[j] != mem.labels[a]), None)
        if b is not None:
            pairs.append((a, b)); used |= {a, b}
        if len(pairs) == n_pairs:
            break
    pair_text = '\n\n'.join(f'Pair {n + 1}:\n{shots(mem, [a])}\n{shots(mem, [b])}' for n, (a, b) in enumerate(pairs))
    p = (f'Valid labels: {label_list(labels)}.\n\n'
         f'One example for each label:\n\n{shots(mem, coverage)}\n\n'
         f'Close cases with different labels:\n\n{pair_text}\n\n'
         f'Description: {q}\nClassify the description as one of the valid labels. {ASK}')
    return call(p), [p]
```

The coverage loop picks, for every label, the memory example closest to the query. The pairing loop walks down the 20 nearest examples and pairs each with the next close example that has a different label. Here is the prompt for our first test description, cut to its three blocks (the full prompt is 22 coverage examples and 4 pairs):

```text
Valid labels: allergy, arthritis, bronchial asthma, cervical spondylosis, chicken pox, common cold, dengue, diabetes, drug reaction, fungal infection, gastroesophageal reflux disease, hypertension, impetigo, jaundice, malaria, migraine, peptic ulcer disease, pneumonia, psoriasis, typhoid, urinary tract infection, varicose veins.

One example for each label:

Description: I have a sore throat and a lot of sneezing. There are times when the skin around my eyes and my lips swell. I find that once I start, I just cannot stop.
Disease: allergy

Description: I have a lot of pain in my neck and my muscles feel weak. My joints are swollen and I have a lot of stiffness when I walk. Walking is also very uncomfortable.
Disease: arthritis

Description: I have a bad cough and I'm really tired. I have a high fever and my breathing is shallow. When I cough, a lot of saliva comes out.
Disease: bronchial asthma

[... 19 more examples, one per label ...]

Close cases with different labels:

Pair 1:
Description: I have a burning sensation in my upper stomach that comes and goes. I also have heartburn, indigestion, and nausea.
Disease: peptic ulcer disease
Description: I have a burning sensation in my chest and throat. It feels like acid or food is coming up into my throat. It's worse when I lie down. I also have heartburn and indigestion after I eat, and I sometimes throw up.
Disease: gastroesophageal reflux disease

Pair 2:
Description: I have a burning feeling in my stomach. It's worse when I eat or drink. I also get heartburn, indigestion, and nausea.
Disease: peptic ulcer disease
Description: I have a burning sensation in my throat that comes and goes, and it's worse after I eat. I also have a bitter or sour aftertaste in my mouth sometimes.
Disease: gastroesophageal reflux disease

[... 2 more pairs ...]

Description: I have a burning sensation in my stomach that comes and goes. It's worse when I eat and when I lie down. I also have heartburn and indigestion.
Classify the description as one of the valid labels. Answer with the disease name only.
----- model answer: 'gastroesophageal reflux disease'
```

> [!TAKEAWAYS] Key takeaways
> - **Both harnesses use one memory of solved cases.** They differ in the control flow: which calls come, in which order, and what each one depends on.
> - **Draft Verification** makes a first guess from 5 close cases. Then it fetches 5 cases that agree with the guess and 5 that do not.
> - **Label-Primed Query** makes one call with three blocks: all labels, one close example for each label, and pairs of close cases with different labels.
> - **TF-IDF finds the close cases.** Our version from scratch matches scikit-learn to $$10^{-16}$$.
> - **A prompt optimizer could not find the first one,** because a second call that depends on the first answer is a change of the program.

## Check yourself

<details><summary>What does the second retrieval of Draft Verification depend on, and why does that help?</summary>

On the new text and on the draft label. So the challengers are the closest cases with another label, which is the evidence most likely to show that the draft is wrong.

</details>

<details><summary>Why does Label-Primed Query show one example for every label, even for unlikely ones?</summary>

Without that, a rare label never shows up among the examples, and the model may not think of it.

</details>

**Try it yourself.** The five nearest cases of our test patient are ulcer, ulcer, reflux, reflux, reflux, and the right answer is ulcer. What does a simple vote say? What would a vote say that counts the similarities 0.673, 0.566, 0.561, 0.505 and 0.498? (Answer: both say reflux, 3 to 2 and 1.564 to 1.239. Retrieval alone is not enough here.)

Next: [how well do they work](harness-the-found-harnesses-tested.md) with a model that is 80 times smaller?

<!--PAGE
slug: harness-the-found-harnesses-tested
title: "The Found Harnesses on a Small Model"
description: "We run both discovered harnesses on 212 medical descriptions with a 1.5B model. They score about twice as high as zero-shot, but a vote with no model at all does at least as well, and the verification step does nothing."
covers: "Our own run, compared with §4.1 and Table 9"
-->

A design that helps a large model may do nothing for a small one. The paper found its two harnesses with GPT-OSS-120B. We have a model with 1.5 billion parameters, about 80 times fewer.

[The two harnesses](harness-two-found-harnesses.md) decide which solved cases the model sees. **Draft Verification** asks twice: a guess, then a check against cases for and against it. **Label-Primed Query** asks once, with a close example for every label. This page asks what is left of their gains on a laptop.

## Our run: the two harnesses on a small model

Now we run everything. The task model is Qwen2.5-1.5B-Instruct, an open model with 1.5 billion parameters, on the laptop's Apple GPU. It stays frozen, as in the paper. The data is Symptom2Disease from Hugging Face (`gretelai/symptom_to_diagnosis`):

```text
Symptom2Disease (gretelai/symptom_to_diagnosis): 22 labels
memory: 751 labeled examples the harness may read
search: 100 held-out training examples (to pick a harness)
test:   212 examples of the official test split, never used to choose anything
training texts dropped because the same text is in the test split: 2
labels: allergy, arthritis, bronchial asthma, cervical spondylosis, chicken pox, common cold, dengue, diabetes, drug reaction, fungal infection, gastroesophageal reflux disease, hypertension, impetigo, jaundice, malaria, migraine, peptic ulcer disease, pneumonia, psoriasis, typhoid, urinary tract infection, varicose veins
example: "I have a burning sensation in my stomach that comes and goes. It's worse when I eat and when I lie down. I also have heartburn and indigestion." -> peptic ulcer disease
```

The memory is a list of 751 solved cases that every harness may read. We fill it before the test, which is where the paper's online memory ends up after the last labeled example arrives. The search split is 100 more training cases that play the role of the search set. The test split is never used to choose anything. We do not run a search here (that is [Part 6](part-6-build-it-from-scratch.md)); we only compare fixed harnesses on both splits.

All our harnesses give the model the list of 22 diseases, even zero-shot. A model that does not know the names cannot match them. Even with the list, zero-shot gives 20 answers that match no label. Because every harness has the list, it is not counted as extra context.

## One model call, two ways

> [!DEFINITION] Greedy decoding
> The model gives a score to every possible next token. Greedy decoding takes the highest-scoring token, adds it to the text, and repeats. It has no randomness, so the same prompt always gives the same answer.

**Method 1** is our own loop: run the model, take the top token, feed it back, and stop at the end-of-turn token. It keeps the past keys and values (`past_key_values`), so each new step reads only one new token. **Method 2** is the library's `model.generate` with sampling turned off. `parse` then maps the answer to one of the 22 labels.

```python
class Model:
    def __init__(self, name=MODEL, dtype='bfloat16'):   # 16-bit numbers: half the memory of float32
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.dev = 'mps' if torch.backends.mps.is_available() else 'cpu'
        self.tok = AutoTokenizer.from_pretrained(name)
        self.lm = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(self.dev).eval()

    def ids(self, user):
        msgs = [{'role': 'user', 'content': user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return self.tok(text, return_tensors='pt').input_ids.to(self.dev)

    def greedy(self, user, max_new=16):
        """Method 1: our own greedy decoding loop. Run the model, take the most likely next token, append, repeat."""
        torch = self.torch
        ids = self.ids(user)
        out, past = [], None
        with torch.no_grad():
            x = ids
            for _ in range(max_new):
                r = self.lm(input_ids=x, past_key_values=past, use_cache=True)
                past = r.past_key_values                   # keep the keys and values, so each step reads one token
                nxt = int(r.logits[0, -1].argmax())        # the most likely next token
                if nxt == self.tok.eos_token_id or nxt == self.tok.convert_tokens_to_ids('<|im_end|>'):
                    break
                out.append(nxt)
                x = torch.tensor([[nxt]], device=self.dev)
        return self.tok.decode(out, skip_special_tokens=True)

    def generate(self, user, max_new=16, repetition_penalty=1.0):
        """Method 2: the library way, model.generate with sampling turned off.
        Qwen's generation_config.json also sets repetition_penalty=1.1; 1.0 turns it off, as in our loop."""
        ids = self.ids(user)
        with self.torch.no_grad():
            g = self.lm.generate(ids, max_new_tokens=max_new, do_sample=False, top_p=None, top_k=None,
                                 temperature=None, repetition_penalty=repetition_penalty,
                                 pad_token_id=self.tok.eos_token_id)
        return self.tok.decode(g[0, ids.shape[1]:], skip_special_tokens=True)


def parse(answer, labels):
    """Map the model's text to one valid label: an exact label inside the answer, else the closest spelling."""
    a = answer.lower().strip()
    hits = [l for l in labels if l in a]
    if hits:
        return max(hits, key=len)
    close = difflib.get_close_matches(a.split('\n')[0], labels, n=1, cutoff=0.6)
    return close[0] if close else None
```

```text
--- model.generate with repetition_penalty=1.1
ours: 'Gastroesophageal reflux disease (GERD)'   generate: 'Gastroesophageal Reflux Disease (GERD)'
ours: 'Gastroesophageal reflux disease (GERD)'   generate: 'Gastroesophageal Reflux Disease (GERD)'
ours: 'Migraine'                                 generate: 'Migraine'
ours: 'Pneumonia'                                generate: 'Pneumonia'
ours: 'psoriasis'                                generate: 'psoriasis'
same text: 3 of 5, same label after parse(): 5 of 5
--- model.generate with repetition_penalty=1.0
ours: 'Gastroesophageal reflux disease (GERD)'   generate: 'Gastroesophageal reflux disease (GERD)'
ours: 'Gastroesophageal reflux disease (GERD)'   generate: 'Gastroesophageal reflux disease (GERD)'
ours: 'Migraine'                                 generate: 'Migraine'
ours: 'Pneumonia'                                generate: 'Pneumonia'
ours: 'psoriasis'                                generate: 'psoriasis'
same text: 5 of 5, same label after parse(): 5 of 5
```

The first block is a surprise: with the library's defaults, two of five answers differ, "reflux disease" against "Reflux Disease". Both methods are greedy, so where does the difference come from? `model.generate` reads Qwen's `generation_config.json`, and that file sets `repetition_penalty` to 1.1. The penalty lowers the score of every token that is already in the text. "reflux disease" in lower case is already in the prompt, so the penalty pushes the model towards capital letters.

With the penalty set to 1.0, both methods give the same text on all five prompts. The lesson is useful for any harness: a library call can carry settings that you never wrote. Note also that the model answers "Gastroesophageal reflux disease (GERD)", which is not exactly a label. `parse` maps it to "gastroesophageal reflux disease"; an answer that matches no label counts as wrong.

## The results

`run` (in the script) sends every example of a split through a harness. It stores the raw answers and the parsed label, and counts the characters of every prompt. "Extra chars" is the length of all prompts for one description, minus the length of one zero-shot prompt, as in the paper's Ctx column. The last row uses no model at all: it takes the most common label among the 5 nearest memory examples.

```text
model: Qwen/Qwen2.5-1.5B-Instruct, greedy decoding, device mps
harness                        search acc  test acc  calls  extra chars  no label
zero-shot                           36.0%     40.6%      1            0        20
few-shot (8)                        34.0%     40.1%      1        1,336         4
draft-verification                  84.0%     86.8%      2        3,553         0
label-primed query                  76.0%     79.7%      1        5,504         0
TF-IDF 5-NN vote (no model)         90.0%     89.6%      0            0         0
check with scikit-learn accuracy_score (label-primed query, test): 79.7%
one standard error of a test accuracy near 80% on 212 examples: about 2.8 points
```

Read the test column first. Zero-shot gets 40.6%, and 20 of its 212 answers match no label at all. Few-shot with 8 random examples gets 40.1%, no better. Eight random examples show at most 8 of the 22 diseases, and they are rarely close to the patient. The two discovered designs score about twice as high: 86.8% for draft-verification and 79.7% for label-primed query. Both retrieve close cases from the memory, and that is the step that matters here.

How large is the noise? With 212 test examples, one standard error is about 2.8 points. Both harnesses answer the same cases, so we can compare them case by case. Draft-verification is right and label-primed query wrong on 25 cases; the reverse happens on 10. Pure chance gives a split this uneven about 1.7% of the time, so the 7.1-point gap is probably real. The 0.5-point gap between zero-shot and few-shot is one case, so it says nothing.

The last row is the honest surprise. A vote of the 5 nearest cases, with no model at all, gets 89.6% on test and 90.0% on search. It is the highest score in the table. Its lead over label-primed query is clear: 29 cases against 8. Its lead over draft-verification is not: 13 cases against 7, which chance gives about 26% of the time.

On this dataset, the words of a description almost give away the disease, so close cases nearly always share its label. Our reading is that the small model mostly copies its retrieved neighbours, and sometimes copies them badly. The paper does not report a no-model retrieval baseline, so we cannot say whether the same holds for GPT-OSS-120B.

The ranking of the two discovered harnesses is the opposite of the paper's. In Table 9, Label-Primed Query is the better of the two on Symptom2Disease (86.8 against 85.4). Our guess, which we did not test: a 1.5B model cannot use a prompt of 30 examples as well as a 120B model can. Our 86.8% for draft-verification equals the paper's Label-Primed Query number only by chance: the model, the split and the harness are all different.

The per-disease picture shows where retrieval helps. Zero-shot gets 0% on six diseases, among them malaria, peptic ulcer and dengue; label-primed query gets 50% or more on all six. Only bronchial asthma drops, from 90% to 70%.

```text
disease                           n  zero-shot  label-primed
malaria                          10         0%          100%
peptic ulcer disease             10         0%           90%
drug reaction                     8         0%           75%
jaundice                          7        14%           86%
allergy                          10        30%           90%
diabetes                         10        20%           80%
hypertension                     10         0%           60%
fungal infection                  9         0%           56%
dengue                           10         0%           50%
arthritis                        10        60%          100%
pneumonia                        10        50%           90%
varicose veins                   10        60%          100%
typhoid                           9        11%           44%
chicken pox                      10        20%           50%
common cold                      10        60%           80%
psoriasis                        10        80%          100%
urinary tract infection           9        67%           78%
cervical spondylosis             10        70%           80%
gastroesophageal reflux disease  10        80%           90%
impetigo                         10        80%           90%
migraine                         10        80%           90%
bronchial asthma                 10        90%           70%
```

{{FIG:p3_per_label|Test accuracy for each disease, zero-shot (grey) against label-primed query (teal), sorted by the gain. Our run, Qwen2.5-1.5B-Instruct, 212 test examples, about 10 per disease.}}

## What the verification call changed

```text
search: draft accuracy 85.0%, final 84.0%; kept 99 of 100, changed 1: fixed 0, broke 1
test: draft accuracy 87.7%, final 86.8%; kept 210 of 212, changed 2: fixed 0, broke 2
broke: "I've been scratching myself a lot lately, and my skin is covered in rashy places. I also have a few ..."
  draft: fungal infection   final: psoriasis   true: fungal infection
```

The verification call almost never changes anything. On the test split it kept the draft 210 times of 212. Both changes went from a right answer to a wrong one, so the draft alone (87.7%) is better than the final answer (86.8%). The search split shows the same: one change, from right to wrong.

One prompt shows why this looks like a model problem, not a retrieval problem. For the patient with the burning stomach, the draft was acid reflux, which is wrong.

The challengers are exactly the right evidence: the closest cases with another label are peptic ulcer cases, and peptic ulcer is the right answer. A model that weighs the evidence well could switch. Our 1.5B model repeats its first answer. Draft-verification is a design for a model that can check its own work. A small model does not get that benefit, but still pays for a second call.

## Our Pareto frontier, two ways

**Method 1** sorts the harnesses by context, cheapest first, and keeps a harness only if it is more accurate than every cheaper one. **Method 2** is the definition itself: drop a harness if another one is at least as good on both goals and better on one. Both must give the same frontier.

```python
def pareto_sweep(points):
    """Method 1: sort by context (small first); a point is on the frontier if it beats every cheaper point."""
    best, front = -1.0, []
    for name, ctx, acc in sorted(points, key=lambda p: (p[1], -p[2])):
        if acc > best:
            front.append(name); best = acc
    return front


def pareto_brute(points):
    """Method 2: the definition itself. Drop a point if another point is at least as good on both and better on one."""
    def dominates(p, q):
        return p[1] <= q[1] and p[2] >= q[2] and (p[1] < q[1] or p[2] > q[2])
    return [q[0] for q in points if not any(dominates(p, q) for p in points)]
```

```text
zero-shot              extra context       0 chars   test accuracy 40.6%
few-shot (8)           extra context   1,336 chars   test accuracy 40.1%
draft-verification     extra context   3,553 chars   test accuracy 86.8%
label-primed query     extra context   5,504 chars   test accuracy 79.7%
Method 1 (sweep):       frontier = ['zero-shot', 'draft-verification']
Method 2 (definition):  frontier = ['zero-shot', 'draft-verification']
same frontier: True
```

{{FIG:p3_pareto|Our four model harnesses on the Symptom2Disease test split. Right means more extra prompt characters; up means higher test accuracy. The dashed line joins the Pareto frontier.}}

Both methods give the same frontier: zero-shot and draft-verification. Draft-verification dominates label-primed query: it uses less context and is more accurate. Zero-shot dominates few-shot (8), although the 0.5-point gap is inside the noise. The 5-NN vote is left out because it never calls the model. With no extra prompt and 89.6%, it would dominate every point on this chart.

[![Terminal output of mh_part3.py: the evaluation table of the five harnesses on the search and test splits](/img/papers/meta-harness/part3_eval-run.png)](/img/papers/meta-harness/part3_eval-run.png)

## What a small model cannot show

Our run checks the two harness designs, not the paper's claims. Several things are out of its reach:

- **The model.** Qwen2.5-1.5B is about 80 times smaller than GPT-OSS-120B. The verification step needs a model that can change its mind on evidence, and ours does not.
- **The data.** We use one of the three datasets, from a public copy on Hugging Face. The authors' repository ships its own split, which we did not use. LawBench and USPTO are much harder and have 180 to 215 classes.
- **The search.** We wrote both harnesses by hand from the paper's description. No proposer read traces, so Table 3 (traces against summaries) and Table 4 (other optimizers) cannot be tested here. [Part 6](part-6-build-it-from-scratch.md) builds a small search loop.
- **The online memory.** Our memory is full before the test. In the paper, the memory grows as examples arrive, so a harness must also work when it holds few. We did not test a small memory.
- **The noise.** 212 test examples give a standard error of about 2.8 points, so small gaps can be chance. Comparing two harnesses case by case is the sharper test.

> [!TAKEAWAYS] Key takeaways
> - **Retrieved cases help a lot.** Draft Verification gets 86.8% and Label-Primed Query 79.7% on 212 test cases, against 40.6% for zero-shot.
> - **A simple baseline is at least as good.** A vote of the 5 nearest cases, with no model, gets 89.6%. Always test the cheap thing first.
> - **The verification step did not help here:** it kept the draft in 210 of 212 cases, and both changes were wrong.
> - **Library defaults are part of the harness.** Our greedy loop matched `model.generate` only after we turned off a repetition penalty of 1.1.

## Check yourself

<details><summary>Draft Verification scores 86.8%. How much of that comes from its second call?</summary>

Nothing. The draft alone is right in 87.7% of the cases. The second call changed 2 answers, and both were right before.

</details>

<details><summary>The gap between the two found harnesses is 7.1 points. Why do we trust it more than the gap of 0.5 points between zero-shot and few-shot?</summary>

Case by case, the first gap is a split of 25 against 10, which chance alone rarely gives. The second gap is one case of 212.

</details>

**Try it yourself.** Compute the standard error for an accuracy of 80% on 212 cases: $$\sqrt{0.8 \times 0.2 / 212} = 0.0275$$. How many cases do you need to halve it? (Answer: four times as many, 848.)

Next: [Part 4](part-4-math-and-terminalbench.md) gives the search a harder job, olympiad mathematics.

## The paper and the code

[Paper (arXiv 2603.28052)](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our scripts](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)

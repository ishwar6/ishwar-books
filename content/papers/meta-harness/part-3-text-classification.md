---
title: "Text Classification: the Task, the Score and the Cost"
description: "The first test of Meta-Harness: a model sorts short texts into classes, and the search writes the code that picks its examples. What Table 2, the Pareto frontier and nine new datasets show."
part: 3.1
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

<figure class="fig"><svg viewBox="0 0 660 375" role="img" aria-label="Online text classification. Labeled examples arrive one at a time and go into a memory. For a new description, the harness decides what to take from the memory and what prompt to send to a frozen model, which returns one label."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">labeled examples arrive one at a time</text><rect class="box-2" x="20.0" y="40.0" width="175.0" height="50.0" rx="10"/><text class="t-tick" x="30.0" y="60.0" text-anchor="start">"burning in my stomach..."</text><text class="t-note" x="30.0" y="80.0" text-anchor="start">-&gt; peptic ulcer</text><rect class="box-2" x="210.0" y="40.0" width="175.0" height="50.0" rx="10"/><text class="t-tick" x="220.0" y="60.0" text-anchor="start">"itchy red rash..."</text><text class="t-note" x="220.0" y="80.0" text-anchor="start">-&gt; fungal infection</text><rect class="box-2" x="400.0" y="40.0" width="175.0" height="50.0" rx="10"/><text class="t-tick" x="410.0" y="60.0" text-anchor="start">"high fever, chills..."</text><text class="t-note" x="410.0" y="80.0" text-anchor="start">-&gt; malaria</text><line class="edge" x1="300.0" y1="92.0" x2="300.0" y2="128.0" marker-end="url(#ah)"/><rect class="box" x="150.0" y="130.0" width="300.0" height="46.0" rx="10"/><text class="t-note" x="300.0" y="158.0" text-anchor="middle">memory: every labeled example so far</text><rect class="box-3" x="20.0" y="220.0" width="170.0" height="60.0" rx="10"/><text class="t-note" x="105.0" y="245.0" text-anchor="middle">new description</text><text class="t-tick" x="105.0" y="265.0" text-anchor="middle">(no label)</text><rect class="box-1" x="240.0" y="210.0" width="220.0" height="80.0" rx="10"/><text class="t-title" x="350.0" y="238.0" text-anchor="middle">HARNESS (the code)</text><text class="t-tick" x="350.0" y="258.0" text-anchor="middle">what to retrieve, what to show,</text><text class="t-tick" x="350.0" y="276.0" text-anchor="middle">how many calls</text><line class="edge" x1="190.0" y1="250.0" x2="238.0" y2="250.0" marker-end="url(#ah)"/><line class="edge" x1="320.0" y1="178.0" x2="320.0" y2="208.0" marker-end="url(#ah)"/><rect class="box" x="510.0" y="220.0" width="130.0" height="60.0" rx="10"/><text class="t-note" x="575.0" y="245.0" text-anchor="middle">frozen model</text><text class="t-tick" x="575.0" y="265.0" text-anchor="middle">GPT-OSS-120B</text><line class="edge" x1="462.0" y1="240.0" x2="508.0" y2="240.0" marker-end="url(#ah)"/><line class="edge" x1="508.0" y1="262.0" x2="462.0" y2="262.0" marker-end="url(#ah)"/><rect class="box-2" x="510.0" y="320.0" width="130.0" height="40.0" rx="10"/><text class="t-note" x="575.0" y="345.0" text-anchor="middle">one label</text><line class="edge" x1="400.0" y1="292.0" x2="520.0" y2="318.0" marker-end="url(#ah)"/><text class="t-note" x="20.0" y="330.0" text-anchor="start">Meta-Harness rewrites only the HARNESS box.</text><text class="t-tick" x="20.0" y="350.0" text-anchor="start">The model and the data stay the same.</text></svg><figcaption>The online setup. Labeled examples go into a memory. For a new description, the harness chooses what to take from the memory and what prompt to send. The model stays frozen; the search changes only the harness.</figcaption></figure>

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


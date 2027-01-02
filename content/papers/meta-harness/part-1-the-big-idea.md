---
title: "The Big Idea: Let an Agent Write the Harness"
description: "Why the code around a language model can matter as much as the model, and the paper's proposal: a coding agent that can open every earlier attempt and writes a better one. The title, Figure 1, the abstract, and the headline numbers checked."
part: 1.1
covers: "Title, Figure 1, Abstract, §1 (results)"
date: 2026-10-18
tags: [harness-engineering, agents, llm, optimization, coding-agents]
---

Two teams buy the same language model. One team's product solves 38 of 100 jobs, the other team's solves 28. The model is the same, so the difference is in the code around it. This code decides what to store, what to look up, and what to show to the model. It is called the **harness**.

People write harnesses by hand, one idea after another. This paper gives the job to a coding agent: a language model that can read and write files. The agent can open every earlier attempt, with its code, score and full record, and it chooses what to read. So there are two models. One answers the questions, and the other writes the code around it. This page reads the title, Figure 1, the abstract and the results, and asks: what exactly does the paper claim?

> [!DEFINITION] Definition boxes
> A yellow box like this explains one technical word, the first time that the word occurs. If you know the word, skip the box.

## The title {§Title}

> [!PAPER] · Title
> [![The title of the paper: Meta-Harness, End-to-End Optimization of Model Harnesses](/img/papers/meta-harness/p1-title.png)](/img/papers/meta-harness/p1-title.png)
>
> **What it says:** "Meta-Harness: End-to-End Optimization of Model Harnesses."
>
> **What it means:**
>
> A harness is the code between the task and the model. Suppose that a model answers "Urinary tract infection (UTI)". A program that wants the exact name of a disease rejects this answer. Another program looks for the name inside the text and accepts it. The model is the same, and only the harness differs.
>
> "Optimization of model harnesses" says what the paper improves. It does not train the model. The model weights stay frozen for the whole paper. Only the code around the model changes.
>
> "End-to-end" says how much of that code is open to change. Earlier methods change one part, such as the text of a prompt. Meta-Harness lets the optimizer rewrite the whole program. That covers what it stores, what it looks up, how it builds the prompt and how it reads the answer. "Meta" says that the optimizer is itself a harness, one level up: it is code around a model that writes code around a model.

> [!DEFINITION] Language model (LLM)
> A neural network that reads text and writes the next words. A large language model (LLM) has billions of numbers inside it, its **weights**. The paper never changes the weights. It treats each model as a fixed box: text in, text out.

> [!DEFINITION] Harness
> The program around a language model that decides what the model sees and what happens with its answer. It can keep a memory of past cases and look up related ones. It builds the prompt, calls tools, and turns the model's text into a final answer. The paper's words: "the code that determines what to store, retrieve, and show to the model".

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="A cycle of five boxes. Store, retrieve and present are code that builds the prompt. The prompt goes into box 4, the model with frozen weights. Its text goes to the read step, which turns it into an answer, and the answer can be stored for later cases."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="10.0" y="10.0" width="700.0" height="280.0" rx="14"/><text class="t-title" x="30.0" y="38.0" text-anchor="start">The harness: the code around the model</text><rect class="box-1" x="40.0" y="62.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="130.0" y="86.0" text-anchor="middle">1. Store</text><text class="t-tick" x="130.0" y="106.0" text-anchor="middle">keep past cases</text><rect class="box-1" x="270.0" y="62.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="360.0" y="86.0" text-anchor="middle">2. Retrieve</text><text class="t-tick" x="360.0" y="106.0" text-anchor="middle">find related ones</text><rect class="box-1" x="500.0" y="62.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="590.0" y="86.0" text-anchor="middle">3. Present</text><text class="t-tick" x="590.0" y="106.0" text-anchor="middle">build the prompt</text><rect class="box-on" x="500.0" y="178.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="590.0" y="202.0" text-anchor="middle">4. The model</text><text class="t-tick" x="590.0" y="222.0" text-anchor="middle">frozen weights</text><rect class="box-1" x="270.0" y="178.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="360.0" y="202.0" text-anchor="middle">5. Read</text><text class="t-tick" x="360.0" y="222.0" text-anchor="middle">text to an answer</text><line class="edge" x1="220.0" y1="91.0" x2="266.0" y2="91.0" marker-end="url(#ah)"/><line class="edge" x1="450.0" y1="91.0" x2="496.0" y2="91.0" marker-end="url(#ah)"/><line class="path" x1="590.0" y1="120.0" x2="590.0" y2="174.0" marker-end="url(#ah-on)"/><line class="path" x1="500.0" y1="207.0" x2="454.0" y2="207.0" marker-end="url(#ah-on)"/><line class="edge" x1="270.0" y1="207.0" x2="132.0" y2="207.0" marker-end="url(#ah)"/><line class="edge" x1="130.0" y1="207.0" x2="130.0" y2="124.0" marker-end="url(#ah)"/><text class="t-tick" x="40.0" y="268.0" text-anchor="start">Only box 4 is the model. Boxes 1, 2, 3 and 5 are code: change them, and the score changes.</text></svg><figcaption>A harness as five steps. Four of them are code that you can change. Only step 4 is the model, and the paper keeps it frozen.</figcaption></figure>

## Figure 1: the results at a glance {§Figure 1}

> [!PAPER] · Figure 1
> [![Figure 1 of the paper: left, the best accuracy so far against the number of harness evaluations for Meta-Harness, TTT-Discover, OpenEvolve, ACE, few-shot and zero-shot; right, TerminalBench-2 pass rates of six harnesses, with Meta-Harness first at 37.6](/img/papers/meta-harness/p1-figure1.png)](/img/papers/meta-harness/p1-figure1.png)
>
> **What it says:** on text classification, Meta-Harness beats the best hand-designed harness (ACE) and the text optimizers TTT-Discover and OpenEvolve, "matching the next-best method's final accuracy after just 4 evaluations". On TerminalBench-2, it "outperforms all reported" harnesses for the model Haiku 4.5.
>
> **What it means:**
>
> The left chart is a race between optimizers. Each one proposes harnesses, and each proposal is run and scored once. That run is one **evaluation**. The line shows the best score found so far. The orange-red line of Meta-Harness passes the final level of TTT-Discover and OpenEvolve just after evaluation 4.
>
> It then keeps going up to about 57%. This is a score on the examples that guide the search. On new test examples the chosen harness gets 48.6%.
>
> The flat dashed lines are fixed harnesses that nobody optimizes: zero-shot, few-shot and ACE.
>
> Evaluations are the right unit for the race. Each one means running a language model on many tasks, which takes time and computing power. An optimizer that needs fewer evaluations is cheaper to use. The left chart shows the accuracy on the tasks that the optimizer uses during its search. The appendix draws the same curves as Figure 4, and [Against Other Optimizers](harness-against-other-optimizers.md) reads them closely.
>
> The right chart is a different task: an agent works in a computer terminal to finish real jobs. Every bar uses the same model, Haiku 4.5. Five bars are harnesses that people wrote, from 27.5% to 35.5%. The orange-red bar is the harness that Meta-Harness found, at 37.6%.
>
> Look at the axis too. It starts at 20, not at 0, so the bars look more different than they are.
>
> The gain over the best human-written bar is $$37.6 - 35.5 = 2.1$$ points. The gain over the lowest bar shown is $$37.6 - 27.5 = 10.1$$ points.

> [!DEFINITION] Evaluation
> One complete test of one harness: run it on a fixed set of tasks and compute its score. In this paper, the evaluation is the expensive step, so the paper counts cost in evaluations.

> [!DEFINITION] TerminalBench-2 and pass rate
> A benchmark of 89 hard tasks that an agent must finish on its own in a command-line terminal. Examples are configuring a git web server or assembling a protein sequence. The **pass rate** is the percentage of tasks that the agent finishes correctly. [Its own page](harness-terminalbench-2.md) covers it.

> [!DEFINITION] Zero-shot and few-shot
> Two basic harnesses. **Zero-shot** shows the model only the question. **Few-shot** also shows a few solved examples first, so the model can copy their form. The [Background page](background-what-a-harness-is.md) builds both.

## The abstract {§Abstract}

> [!PAPER] · Abstract
> [![The first sentence of the abstract, with not only on model weights, but also on their harness and what information to store, retrieve, and present to the model highlighted](/img/papers/meta-harness/p1-abstract-1.png)](/img/papers/meta-harness/p1-abstract-1.png)
>
> **What it says:** the performance of LLM systems depends "not only on model weights, but also on their harness": the code that determines "what information to store, retrieve, and present to the model".
>
> **What it means:**
>
> Most work on language models is about weights: a bigger model, or a model trained on more data. This sentence points at the other half of every product. When you ask a chatbot a question, the model does not see only your question. It also sees a system message, maybe some earlier messages, maybe some search results. Code chose all of it.
>
> The three verbs name three jobs. "Store" decides what the system keeps from earlier cases. "Retrieve" decides which stored things to bring back for the case at hand. "Present" decides how to put them into the prompt, and in which order. Each job is a design choice, and each choice changes the answer.

> [!PAPER] · Abstract
> [![The second and third sentences of the abstract, with designed largely by hand, compress feedback too aggressively, they are memoryless, condition only on scalar scores, and short templates or summaries highlighted](/img/papers/meta-harness/p1-abstract-2.png)](/img/papers/meta-harness/p1-abstract-2.png)
>
> **What it says:** harnesses are "designed largely by hand", and existing text optimizers "compress feedback too aggressively: they are memoryless, condition only on scalar scores, or restrict feedback to short templates or summaries".
>
> **What it means:**
>
> Take the rejected answer "Urinary tract infection (UTI)" again. A score of 0 says that something failed. It does not say if the model was wrong or the program that read its answer. The saved answer shows it at once. And with the records of all earlier harnesses, you can see which kind of failure comes back.
>
> The paper names three ways in which earlier optimizers act like the first teacher. A **memoryless** optimizer sees only the current attempt and forgets the ones before it. An optimizer that sees only **scalar scores** gets one number per attempt. An optimizer that sees **summaries** gets a short text that someone, or some model, wrote about the attempt. In each case, most of what happened during the run is lost before the optimizer can look at it.

> [!DEFINITION] Text optimizer
> A program that improves a piece of text, such as a prompt, by trial and error. It proposes a new version, scores it, and uses the result to propose the next version. Usually a language model writes the proposals. [Optimizers Before Meta-Harness](harness-optimizers-before.md) describes the main ones.

> [!DEFINITION] Feedback
> What the optimizer learns about an attempt, which it uses for the next attempt. It can be one number (a score), a short text (a summary), or the full record of the run.

> [!PAPER] · Abstract
> [![The fourth and fifth sentences of the abstract, with outer-loop, searches over harness code, agentic proposer, source code, scores, and execution traces and through a filesystem highlighted](/img/papers/meta-harness/p1-abstract-3.png)](/img/papers/meta-harness/p1-abstract-3.png)
>
> **What it says:** Meta-Harness is "an outer-loop system that searches over harness code". It uses "an agentic proposer that accesses the source code, scores, and execution traces of all prior candidates through a filesystem".
>
> **What it means:**
>
> This is the whole method in two sentences. There are two loops. The **inner loop** is the harness at work: it reads a task, calls the model, and gives an answer. The **outer loop** improves the harness: it proposes a new harness, runs it, and keeps the result. Meta-Harness is the outer loop.
>
> The new part is what the proposer can read. It is not given one number or one summary. It gets a folder that holds, for every earlier harness, the code, the score and the full trace of the run. The proposer is an agent, so it decides which files to open. It can open ten traces of one failed harness, or compare the code of two harnesses line by line.

> [!DEFINITION] Execution trace
> The full record of one run of a harness. It holds every prompt that the harness built, every model answer, every tool call and every change to its memory. A trace shows *how* a harness got its score, not only the score.

> [!DEFINITION] Proposer
> The part of an optimizer that writes the next candidate. In Meta-Harness, the proposer is a **coding agent**: a model that can run developer tools, read files and edit code in a loop. The paper's proposer is Anthropic's coding agent running the model Opus 4.6.

<figure class="fig"><svg viewBox="0 0 720 210" role="img" aria-label="A loop of three boxes. The proposer agent reads the filesystem and writes a new harness. The harness is evaluated on search tasks, and its code, scores and traces go into a new folder of the filesystem. Then the loop repeats."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">The Meta-Harness loop, in one picture</text><rect class="box-1" x="30.0" y="50.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="120.0" y="74.0" text-anchor="middle">Proposer agent</text><text class="t-tick" x="120.0" y="94.0" text-anchor="middle">reads any files it wants</text><rect class="box-1" x="270.0" y="50.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="360.0" y="74.0" text-anchor="middle">New harness</text><text class="t-tick" x="360.0" y="94.0" text-anchor="middle">one Python file</text><rect class="box-1" x="510.0" y="50.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="600.0" y="74.0" text-anchor="middle">Evaluate</text><text class="t-tick" x="600.0" y="94.0" text-anchor="middle">run it on search tasks</text><line class="path" x1="210.0" y1="79.0" x2="266.0" y2="79.0" marker-end="url(#ah-on)"/><line class="path" x1="450.0" y1="79.0" x2="506.0" y2="79.0" marker-end="url(#ah-on)"/><rect class="box-on" x="150.0" y="140.0" width="420.0" height="50.0" rx="8"/><text class="t-tick t-strong" x="360.0" y="162.0" text-anchor="middle">Filesystem: one folder per harness</text><text class="t-tick" x="360.0" y="181.0" text-anchor="middle">its code, its scores, its full execution traces</text><line class="path" x1="600.0" y1="108.0" x2="520.0" y2="138.0" marker-end="url(#ah-on)"/><line class="path" x1="200.0" y1="138.0" x2="120.0" y2="110.0" marker-end="url(#ah-on)"/></svg><figcaption>The outer loop of Meta-Harness. The proposer reads the filesystem, writes a harness, the harness is scored on search tasks, and everything goes into a new folder. [Part 2](part-2-the-method.md) reads the paper's own picture of it, Figure 2.</figcaption></figure>

> [!PAPER] · Abstract
> [![The results sentences of the abstract, with by 7.7 points while using 4× fewer context tokens, by 4.7 points on average across five held-out models, surpass the best hand-engineered, and richer access to prior experience highlighted](/img/papers/meta-harness/p1-abstract-4.png)](/img/papers/meta-harness/p1-abstract-4.png)
>
> **What it says:** on text classification, Meta-Harness beats a state-of-the-art system "by 7.7 points while using 4× fewer context tokens". On math, one discovered harness improves accuracy on 200 hard problems "by 4.7 points on average across five held-out models". On TerminalBench-2, discovered harnesses "surpass the best hand-engineered baselines". So "richer access to prior experience can enable automated harness engineering".
>
> **What it means:**
>
> Three tasks, and they are very different. Text classification puts each text into one class. Math needs long reasoning, helped by solved problems that the harness looks up. TerminalBench-2 needs an agent that acts in a terminal for many steps. A method that helps on all three is not a trick for one task.
>
> Two details make the claims stronger. On text classification, the better harness uses *less* context, so the gain does not come from a bigger prompt. On math, the harness was found with one model and then tested on five models, four of which the search never used. A harness that helps models it never saw has learned something general about the task.
>
> The last sentence is the thesis of the paper. The authors do not credit a cleverer search rule. They credit what the proposer can read.

> [!DEFINITION] Points
> Short for **percentage points**: the plain difference between two percentages. From 40.9% to 48.6% is a gain of 7.7 points. In relative terms it is $$7.7 / 40.9 = 18.8\%$$ more, but the paper reports points.

> [!DEFINITION] Context tokens
> The tokens that a harness puts into the prompt besides the question itself, such as examples and notes. A **token** is a piece of text, often a word or part of a word. More context makes every model call slower and heavier.

> [!DEFINITION] Held-out model
> A model that was not used to build the thing under test. Testing a harness on held-out models checks that it was not fitted to one model. In §4.2, the math harness was selected with GPT-OSS-20B. The paper still counts it among the five "held-out" models. The other four were never used in the search.

## The results, in one paragraph {§1}

> [!PAPER] · §1
> [![The results paragraph of the introduction, with by 7.7 points while using 4× fewer, after 60 proposals, with only four, 4.7 points, and ranks #1 among all Haiku 4.5 agents highlighted](/img/papers/meta-harness/p1-intro-results.png)](/img/papers/meta-harness/p1-intro-results.png)
>
> **What it says:** on text classification, discovered harnesses improve over Agentic Context Engineering (ACE) "by 7.7 points while using 4× fewer" context tokens. They match the next-best text optimizer's final performance "after 60 proposals with only four". On math, one harness gains "4.7 points" on 200 IMO-level problems. On TerminalBench-2, the harness surpasses Terminus-KIRA and "ranks #1 among all Haiku 4.5 agents".
>
> **What it means:**
>
> ACE is the strongest hand-designed harness in this test. It builds up notes about the task as it sees labeled examples. Meta-Harness found a harness that is more accurate and also uses a smaller prompt. That is a win on both axes at once.
>
> "After 60 proposals with only four" is the speed claim of Figure 1. It compares the final level of the next-best optimizer with the first tries of Meta-Harness. Take the count with care. Figure 1 stops at 40 evaluations, not 60, and in it TTT-Discover reaches its final level near evaluation 20. [Against Other Optimizers](harness-against-other-optimizers.md) reads the exact budgets.
>
> IMO-level problems are at the level of the International Mathematical Olympiad, a very hard contest for school students. Terminus-KIRA is a strong harness that people built for TerminalBench. Beating it, and placing first among all published Haiku 4.5 agents, means beating harnesses that people built with care. The paper also says that its search ran on this same benchmark, a limit that [the TerminalBench-2 page](harness-terminalbench-2.md) explains.

> [!DEFINITION] ACE (Agentic Context Engineering)
> A hand-designed harness from 2025. The paper describes it as using "reflective memory curation to build context over time": as it sees labeled examples, it keeps and edits notes that go into the prompt. It is the paper's main baseline for text classification.

### The headline numbers, checked

The arithmetic behind the claims is short, so our script checks it:

```text
== 6. The paper's headline numbers, checked
text classification: Meta-Harness 48.6 vs ACE 40.9 (points)        7.7
context: ACE 50.8K vs Meta-Harness 11.4K tokens (times fewer)      4.46
TerminalBench-2, Opus 4.6: 76.4 vs Terminus-KIRA 74.7 (points)     1.7
TerminalBench-2, Haiku 4.5: 37.6 vs Goose 35.5 (points)            2.1
the 6x source: same model, 12% vs 2% of 50 tasks (ratio)           6.0
12% and 2% of 50 tasks, as task counts                             (6.0, 1.0)
```

The accuracies and context sizes come from the paper's Table 2 and Table 7. "4× fewer" is 4.46 when you divide, so the paper rounds down. On TerminalBench-2, the gains are smaller in points: 1.7 on Opus 4.6 and 2.1 on Haiku 4.5.

The 1.7 is the lead over Terminus-KIRA, the harness that the search started from. It is not first place: Table 7 lists ForgeCode with 81.8% on Opus 4.6. The authors could not reproduce that score from the public code. On Haiku 4.5, Meta-Harness is first.

On math, the five models have 34.1% on average without help and 38.8% with the found harness: $$38.8 - 34.1 = 4.7$$ points. One of the five was used in the search. On a benchmark of 89 tasks, one task is worth about 1.1 points, so each of these gains is worth one or two tasks. The pages on [math](part-4-math-and-terminalbench.md) and [TerminalBench-2](harness-terminalbench-2.md) read the results in full.

> [!TAKEAWAYS] Key takeaways
> - **A harness** is the code around a model: what to store, retrieve and present, and how to read the answer. The paper never changes the model's weights, only this code.
> - **Meta-Harness is an outer loop.** A coding agent can open the code, scores and full traces of all earlier harnesses. It reads what it needs and writes the next one.
> - **Text classification:** +7.7 points over ACE, with 4.46 times fewer context tokens. **Math:** +4.7 points on 200 hard problems, on average over five models.
> - **TerminalBench-2:** first among the Haiku 4.5 agents at 37.6%, which is 2.1 points above the next one. That is about two tasks of 89.

## Check yourself

<details><summary>What is the difference between the inner loop and the outer loop?</summary>

The inner loop is a harness at work: it reads a task, calls the model and answers. The outer loop improves the harness: it proposes a new one, runs it and keeps the result.

</details>

<details><summary>Why is "less context and a higher score" a stronger result than a higher score alone?</summary>

A bigger prompt could explain a higher score. Here the added context got smaller, from 50.8K to 11.4K tokens, so more text is not the reason. The comparison does not say which choice in the harness made the difference.

</details>

**Try it yourself.** One task of TerminalBench-2 is worth $$100 / 89 = 1.12$$ points. How many tasks is the gain on Opus 4.6, from 74.7 to 76.4? (Answer: $$1.7 / 1.12$$, about one and a half tasks. The score is an average over repeated runs, so it need not be a whole number.)

Next: can we see [one frozen model with very different scores](harness-same-model-different-score.md) on a laptop?


---
title: "The Big Idea: Let an Agent Write the Harness"
description: "Why the code around a language model can matter as much as the model, and the paper's proposal: a coding agent that can open every earlier attempt and writes a better one. The title, Figure 1, the abstract, and the headline numbers checked."
part: 1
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

{{FIG:p1_harness|A harness as five steps. Four of them are code that you can change. Only step 4 is the model, and the paper keeps it frozen.}}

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

{{FIG:p1_loop|The outer loop of Meta-Harness. The proposer reads the filesystem, writes a harness, the harness is scored on search tasks, and everything goes into a new folder. [Part 2](part-2-the-method.md) reads the paper's own picture of it, Figure 2.}}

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

<!--PAGE
slug: harness-same-model-different-score
title: "One Frozen Model, Four Scores"
description: "The paper says that the harness alone can change a score by a factor of six. We follow that number to its source, and then run one small model on 60 medical cases with four harnesses."
covers: "§1 (the 6× gap, harness engineering), SWE-Bench Mobile §3.2"
-->

A small model reads a patient's message and must name one of 22 diseases. With one version of our code it is right on 0 of 60 cases. With another version it is right on 46. The model is the same file on the same laptop.

The paper opens with a claim of this kind: the code around the model, its **harness**, can make a six-fold difference. This page asks where that number comes from, and what exactly in the code makes the difference.

## The 6× gap {§1}

> [!PAPER] · §1
> [![The first lines of the introduction, with 6×, performance gap on the same benchmark [47], often matters as much as the model itself, and harness engineering highlighted](/img/papers/meta-harness/p1-intro-6x.png)](/img/papers/meta-harness/p1-intro-6x.png)
>
> **What it says:** "Changing the harness around a fixed large language model (LLM) can produce a 6× performance gap on the same benchmark [47]." The harness "often matters as much as the model itself". This has led to interest in "harness engineering", the practice of refining the code around an LLM.
>
> **What it means:**
>
> The paper opens with its strongest reason to care. Keep the model fixed. Keep the test fixed. Change only the harness, and one version can score six times higher than another. Few model upgrades give a factor of six.
>
> "Harness engineering" is the name for the work on this code. Somebody decides which documents to retrieve, how to format tool output, and when to stop.
>
> The number 6× comes from another paper, reference [47]. A claim this strong is worth a look at its source, so the next box opens it.

> [!DEFINITION] Benchmark
> A fixed set of tasks with a fixed way to score answers. Everybody who reports on the same benchmark is measured on the same tasks, so their numbers can be compared.

> [!PAPER] Tian et al. (2026), SWE-Bench Mobile · §3.2
> [![A passage of SWE-Bench Mobile, with achieves 12% on Cursor but only 2% on OpenCode and 6× difference highlighted](/img/papers/meta-harness/p1-swebm-6x.png)](/img/papers/meta-harness/p1-swebm-6x.png)
>
> **What it says:** "the same model (Opus 4.5) achieves 12% on Cursor but only 2% on OpenCode, a 6× difference".
>
> **What it means:**
>
> SWE-Bench Mobile (arXiv 2602.09540) tests coding agents on real tasks from the code of an iPhone app. Cursor and OpenCode are two coding agents, which are two harnesses. Both ran the same model, Opus 4.5. One solved 12% of the tasks and the other solved 2%.
>
> The source also says how many tasks there are: a "fixed denominator of 50 tasks". So 12% is 6 tasks and 2% is 1 task. The ratio is six, but it rests on small counts, and one more task solved by OpenCode would make it three. The same table shows smaller gaps for other models: 3× for Sonnet 4.5 and 1.5× for GLM-4.6. The direction of the claim is solid. The exact factor is the extreme case.

## The same gap, on a laptop

We can see this effect ourselves with a small open model. The model is Qwen2.5-1.5B-Instruct, and its weights never change. The task is Symptom2Disease, one of the paper's three text-classification datasets: read a patient's description of symptoms and name one of 22 diseases. We score 60 fixed cases from its test split.

There is one function that calls the model. Every harness goes through it, so the only thing that can change is what the harness puts in and how it reads what comes out:

```python
def call_model(messages, max_new_tokens=12):
    """The only place where the model runs. A harness decides what goes into `messages`."""
    prompt = tok.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    ids = tok(prompt, return_tensors='pt')['input_ids'].to(DEV)
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.eos_token_id)
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True).strip(), ids.shape[1]
```

`do_sample=False` means greedy decoding: the model always takes its most likely next token, so a run gives the same output each time. The four harnesses are four small functions. Each returns the messages for the model and the function that reads the answer:

```python
def parse_strict(output):
    """Accept the answer only if the whole output is exactly one label."""
    return norm(output) if norm(output) in LABELS else None


def parse_lenient(output):
    """Accept the first label that occurs anywhere in the output (longest labels first)."""
    o = norm(output)
    for lab in sorted(LABELS, key=len, reverse=True):
        if lab in o:
            return lab
    return None
```

```python
def h_bare(text):
    return [{'role': 'user', 'content': f'Patient: {text}\nWhat is the diagnosis?'}], parse_strict


def h_labels(text):
    return [{'role': 'system', 'content': LABEL_LIST + ' Answer with one diagnosis from the list only.'},
            {'role': 'user', 'content': f'Patient: {text}\nDiagnosis:'}], parse_strict


def h_labels_lenient(text):
    msgs, _ = h_labels(text)
    return msgs, parse_lenient


def h_retrieval(text):
    shots = ''.join(f'Patient: {t}\nDiagnosis: {y}\n\n' for t, y in retrieve(text, K_SHOTS))
    return [{'role': 'system', 'content': LABEL_LIST + ' Answer with one diagnosis from the list only.'},
            {'role': 'user', 'content': f'{shots}Patient: {text}\nDiagnosis:'}], parse_lenient
```

Harness A asks the bare question. Harness B also lists the 22 diseases and asks for one of them. Harness C has the same prompt as B, but its reader accepts a disease name inside a longer answer. Harness D adds the 5 most similar solved cases from the 853 training cases. This is **retrieval**: look up related cases and show them. To find them it uses **TF-IDF**, which counts shared words and gives rare words more weight.

An example: case 0 speaks of irritated skin in the crevices and of cuts that heal slowly. Three of the five cases found have almost the same words and the label diabetes. Harness C says psoriasis, and D says diabetes, which is right.

Both readers first make the answer lowercase and keep only letters and spaces. The strict reader wants the whole answer to be one label. The lenient one takes the longest label that it finds anywhere. The results:

```text
== 1. One frozen model, one task, four harnesses
model: Qwen/Qwen2.5-1.5B-Instruct on mps, greedy decoding, weights never change
task: Symptom2Disease, 22 labels, memory 853 labeled examples, eval 60 test examples
harness               accuracy  right  input tokens
A_bare                   0.000   0/60          72.4
B_labels                 0.433  26/60         145.4
C_labels_lenient         0.517  31/60         145.4
D_labels_retrieval       0.767  46/60         368.0
time for 4 x 60 model calls: 350 s
the first outputs of harness A (12 new tokens at most):
  'Based on your symptoms of skin irritations, rashes,'
  'Based on your symptoms of frequent coughing, difficulty breathing,'
best 0.767, worst 0.000, gap 76.7 points, ratio undefined (worst is 0)
```

{{FIG:p1_gap|Our run: one frozen model, four harnesses, 60 test cases. The accuracy goes from 0% to 76.7%, and the weights never changed.}}

Harness A scores zero, and the outputs show why. The model starts politely, "Based on your symptoms of...", and the 12-token limit cuts off all 60 answers. In 59 of them no label appears. One answer did contain the right word, psoriasis, but the strict reader wants nothing else around it. So the limit and the reader both play a part. The ratio of best to worst is not even defined, because the worst is 0.

Harness B changes the prompt: it shows the labels, and it asks for exactly one. That gives 26 right. The lenient reader (C) accepts "Urinary tract infection (UTI)" as "urinary tract infection": 31 right. Five retrieved cases (D) show the model how similar descriptions were labeled: 46 right. D repairs 19 answers of C and breaks 4, so it gains 15.

D has one unfair help. One of our 60 test cases also stands in the training data, twice, so D sees its exact answer. Without this case D has 45 of 59, or 76.3%. D uses about 2.5 times the input tokens of B ($$368.0 / 145.4 = 2.53$$), because the examples take space.

This is the 6× claim at toy scale, and it has the same lesson. Nothing about the model changed. Small code choices, such as an output limit and a reader, decided between 0% and 77%. Be careful with the size of these numbers: 60 cases is a small sample, and one case is 1.7 points.

## What the model really sees, two ways

A harness builds messages, but the model reads one long string. Our first method writes that string by hand in Qwen's chat format. The second method asks the tokenizer's own chat template, which is the library's way. If our understanding is right, the two strings are equal, character for character:

```python
def chatml_by_hand(messages):
    """Qwen2.5's chat format: each turn is <|im_start|>role, newline, text, <|im_end|>, newline."""
    s = ''
    if messages[0]['role'] != 'system':                                  # Qwen adds its default system turn
        s += '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n'
    for m in messages:
        s += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
    return s + '<|im_start|>assistant\n'                                  # the model writes from here


ours = chatml_by_hand(msgs)
lib = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
log(f'Method 1 length {len(ours)} chars, Method 2 length {len(lib)} chars, identical: {ours == lib}')
```

```text
== 2. The prompt the model sees: built by hand (Method 1) and by the chat template (Method 2)
Method 1 length 611 chars, Method 2 length 611 chars, identical: True
harness A (no system turn): identical: True
the start of the prompt of harness B, as the model reads it:
  | <|im_start|>system
  | Possible diagnoses: allergy, arthritis, bronchial asthma, cervical spondylosis, chicken pox, common cold, deng ...
  | <|im_start|>user
```

Both methods give the same 611 characters. One detail is a harness choice that nobody wrote: when harness A sends no system message, the template adds Qwen's default one. A harness can put text in front of the model that its author never typed. Only a full trace of the prompt shows it.

We also count the accuracy in two ways, by hand and with scikit-learn's `accuracy_score`. They agree for all four harnesses:

```text
== 3. Accuracy counted by hand (Method 1) and by scikit-learn (Method 2)
A_bare               ours 0.0000  sklearn 0.0000  agree: True
B_labels             ours 0.4333  sklearn 0.4333  agree: True
C_labels_lenient     ours 0.5167  sklearn 0.5167  agree: True
D_labels_retrieval   ours 0.7667  sklearn 0.7667  agree: True
```

## Harness engineering is done by hand {§1}

> [!PAPER] · §1
> [![The end of the first paragraph of the introduction, with adjust heuristics, and iterate on a small number of designs, and whether this process itself can be automated highlighted](/img/papers/meta-harness/p1-intro-manual.png)](/img/papers/meta-harness/p1-intro-manual.png)
>
> **What it says:** harness engineering "remains largely manual": practitioners inspect failures, "adjust heuristics, and iterate on a small number of designs". The paper asks "whether this process itself can be automated".
>
> **What it means:**
>
> Our four harnesses are a small picture of this manual process. We looked at the failures of A, saw cut-off sentences, and added a label list. We looked at the failures of B, saw names with an abbreviation in brackets, and made the reader lenient. Each step was: read the failures, guess the cause, change the code, run again.
>
> A person can do this for a few designs before time runs out. Note what the person reads at each step: the failed cases themselves, not only the score. The question of the paper is whether an agent can take the place of the person in this loop, and do many more rounds.

> [!DEFINITION] Heuristic
> A rule of thumb in code that usually works but has no proof, such as "show 5 examples" or "stop after 30 steps". A harness is full of heuristics, and each one is a choice that an optimizer could change.

## What our small run cannot show

Our run shows that a harness can move the score of a frozen model a lot. It does not show Meta-Harness itself, because a person wrote the four harnesses. The paper's proposer is Anthropic's coding agent with the model Opus 4.6, on far larger tasks. We did not run that proposer.

Our task is also easy for retrieval: many Symptom2Disease cases use similar words for the same disease. And our 76.7% is on 60 cases of one dataset. The paper's 48.6% is an average over three datasets with a much larger model, so the two are not comparable. [Part 6](part-6-build-it-from-scratch.md) builds a small loop that does propose harnesses.

> [!TAKEAWAYS] Key takeaways
> - **The 6× claim** comes from SWE-Bench Mobile. Opus 4.5 solved 12% of 50 tasks in one agent and 2% in another: 6 tasks against 1.
> - **In our run,** one frozen model scored 0%, 43.3%, 51.7% and 76.7% on the same 60 cases with four harnesses.
> - **Small code choices decide:** an output limit, a label list, a lenient reader, five retrieved cases.
> - **The prompt can hold text that nobody typed,** such as a default system message. Only the full prompt shows it.

## Check yourself

<details><summary>Harnesses B and C send the same prompt. Why does C score higher?</summary>

C reads the answer in a more lenient way. It accepts a disease name inside a longer answer, such as "Urinary tract infection (UTI)". That gives 31 right answers and not 26.

</details>

<details><summary>Why is the factor of six from SWE-Bench Mobile a weak number, although the direction is clear?</summary>

It compares 6 solved tasks with 1. If the weaker agent had solved one more, the factor would be 3.

</details>

**Try it yourself.** Harness A failed because 12 tokens were too few. Suppose you give it 200 tokens but keep the strict reader. Would it score well? (Hint: the strict reader accepts only an output that is exactly one label. A polite sentence is never that.)

Next: a person found these fixes by reading the failures. [What must an optimizer see](harness-feedback-as-files.md) to do the same?

<!--PAGE
slug: harness-feedback-as-files
title: "Why the Optimizer Needs the Whole Record"
description: "Earlier optimizers see a score or a summary. We measure how much that hides in our own run, and read the paper's answer: a coding agent that searches a folder with every trace."
covers: "§1 (feedback, horizons, filesystem), footnote 1"
-->

At case 80, a harness gives a wrong answer. The cause is at case 12, where it stored a wrong label. The final score tells you that something is worse. It does not tell you to look at case 12.

An optimizer that should improve a **harness**, the code around a language model, has the same problem. This page asks what it must see to find the cause, and how it can see that much.

## Why earlier optimizers are a poor fit {§1}

> [!PAPER] · §1
> [![The second paragraph of the introduction, with condition only on the current candidate, rely primarily on scalar scores, short templates or LLM-generated summaries, and pragmatic scalability choice highlighted](/img/papers/meta-harness/p1-intro-textopt.png)](/img/papers/meta-harness/p1-intro-textopt.png)
>
> **What it says:** text optimizers are a natural start, but they use "short-horizon or heavily compressed feedback": some "condition only on the current candidate", others "rely primarily on scalar scores", and others restrict feedback to "short templates or LLM-generated summaries". The paper calls this "a pragmatic scalability choice, not evidence that longer-range dependencies are uninformative".
>
> **What it means:**
>
> These are three ways to lose information. The references show which methods the authors mean. Self-Refine and TextGrad mostly look at the current attempt. The sentence puts OPRO there too, but OPRO shows earlier prompts with their scores, as Table 1 of the paper says.
>
> AlphaEvolve and AdaEvolve mostly use scores. GEPA and Feedback Descent use templates or summaries. [Optimizers Before Meta-Harness](harness-optimizers-before.md) explains the main ones.
>
> The last sentence is fair to these methods. They compress the feedback because a model can read only so much text at once, not because the full record is useless. The designers had a good reason. The paper's claim is that this reason no longer holds when the proposer is an agent that reads files one at a time.

> [!DEFINITION] Context window
> The largest amount of text that a model can read in one call, counted in tokens. Text beyond it does not fit. A feedback record larger than the context window cannot go into one prompt, so older methods had to shorten it.

> [!PAPER] · §1
> [![The third paragraph of the introduction, with affect behavior many reasoning steps later, trace downstream failures to earlier harness decisions, ranges from only 100 to 30,000 tokens, and accessed adaptively highlighted](/img/papers/meta-harness/p1-intro-horizon.png)](/img/papers/meta-harness/p1-intro-horizon.png)
>
> **What it says:** "Harnesses act over long horizons": one choice about what to store or retrieve "can affect behavior many reasoning steps later". Compressed feedback removes the information needed to "trace downstream failures to earlier harness decisions". The context per optimization step of earlier optimizers "ranges from only 100 to 30,000 tokens". Useful context should often be "accessed adaptively" instead of packed into one prompt.
>
> **What it means:**
>
> A harness failure often shows up far from its cause. Suppose that a harness stores a wrong label for case 12. Nothing goes wrong at case 12. At case 80, the harness retrieves that stored case as an example, and the model copies the wrong label. The score drops at case 80, but the cause is the storage rule that ran at case 12. 
>
> A trace that holds both moments lets you connect them. Open case 80 and see that it used case 12. Then open case 12 and compare the stored label with the true one.
>
> The numbers show the size of the problem. The paper gives earlier optimizers 100 to 30,000 tokens per step. Its Table 1 estimates how much one evaluation writes in the earlier papers: 2,000 to 26,000 tokens. A harness run on many tasks can write far more than that. So the old methods must throw most of the record away. The link from case 80 back to case 12 is one of the things that gets lost.
>
> The last sentence names the way out. Do not pack everything into one prompt. Leave the record outside and let the reader fetch the parts it needs, as a search engine or a database does. "Adaptively" means that the next thing to read depends on what the reader found so far.

## Feedback three ways, in our run

Our own run can measure this compression. We had [four harnesses around one small model](harness-same-model-different-score.md), which name a disease for 60 patient messages. Harness B shows the list of diseases and accepts only an answer that is exactly one of them. It scored 26 of 60. Take B and write its feedback in three forms: a score, a short summary, and the full traces. Then count the tokens of each with the model's own tokenizer:

```text
== 4. Feedback about harness B, three ways
a score:               10 tokens  -> B_labels: accuracy 0.433
a short summary:       32 tokens
the full traces:    11729 tokens  (60 prompts, outputs and verdicts)
traces / score = 1173x
what only the traces show: 34 wrong answers, and 13 of them are outputs that match no label
  output 'gastroesophageal reflux disease (GERD)' gold 'gastroesophageal reflux disease'
  output 'gastroesophageal reflux disease (GERD)' gold 'gastroesophageal reflux disease'
  output 'Urinary tract infection (UTI)'    gold 'urinary tract infection'
5 of the 13 rejected outputs name the right disease inside a longer answer
```

The traces are 1,173 times longer than the score, for only 60 short cases. They also hold the one fact that tells you what to fix. Five answers were right but had an abbreviation in brackets, and the strict reader threw them away. The score cannot say this. Our summary, "The model often gives answers that do not match a label", comes close, but it does not say which answers or in what form.

The fix that the traces suggest is a more lenient reader, and that is exactly our harness C. It went from 26 to 31 right answers, a gain of 5. This is the paper's argument on a small scale: the diagnosis was in the raw record, and our short summary had dropped it. A better summary could have kept it. But the person who writes a summary must guess what will matter later.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_trace"></div><figcaption>Eighty cases, one after the other. A score only says that the run got worse. The full traces let you walk back from the wrong answer at case 80 to its cause at case 12. Compare the two kinds of feedback.</figcaption></figure>

{{FIG:p1_feedback|Feedback sizes on a log scale. Our three forms of feedback for one harness, and the two sizes that §1 of the paper gives: at most about 30,000 tokens per step for earlier optimizers, and up to 10,000,000 tokens for one Meta-Harness evaluation.}}

## The answer: a coding agent and a filesystem {§1}

> [!PAPER] · §1
> [![The fourth paragraph of the introduction, with coding agent, the amount of experience quickly exceeds context limits, expose full history through a filesystem, and grep and cat highlighted](/img/papers/meta-harness/p1-intro-agent.png)](/img/papers/meta-harness/p1-intro-agent.png)
>
> **What it says:** the proposer of Meta-Harness is a "coding agent", a system built on a language model "that can invoke developer tools and modify code". This matters because "the amount of experience quickly exceeds context limits". The key design choice is to "expose full history through a filesystem", which the proposer reads with "grep and cat".
>
> **What it means:**
>
> A plain language model gets one prompt and writes one answer. If the history does not fit in the prompt, the model never sees it. A coding agent works in steps. It can list a folder, search the files for a word, open one file, and then decide what to open next. A person who debugs a large codebase works the same way: nobody reads all of it, but anyone can find the right part.
>
> The filesystem is the store of experience. Each earlier harness has a folder with its code, its scores and its traces. The proposer uses ordinary tools on it. `grep` finds lines that contain a pattern, in many files at once. `cat` prints one file. With these two tools, a history of millions of tokens is no problem, because the agent reads only the parts it chooses.
>
> The method needs an agent that is good at exactly this: searching a codebase, forming a theory, and editing code. In a footnote of §3, the authors say they think this workflow became practical only recently, after coding agents improved.

> [!DEFINITION] Coding agent
> A system built on a language model that can run developer tools in a loop. It can list, read and search files, run programs and edit code. After each tool call it sees the result and decides the next step.

> [!DEFINITION] Filesystem
> The folders and files on a computer's disk. Here it is the store of experience: one folder per harness, with its code, scores and traces as ordinary files.

> [!PAPER] · §1
> [![An excerpt of the introduction, with median of 82 files per iteration and over 20 prior candidates per step highlighted](/img/papers/meta-harness/p1-intro-82.png)](/img/papers/meta-harness/p1-intro-82.png)
> [![The next lines of the introduction, with up to 10,000,000 tokens of diagnostic information and roughly three orders of magnitude highlighted](/img/papers/meta-harness/p1-intro-10m.png)](/img/papers/meta-harness/p1-intro-10m.png)
>
> **What it says:** the proposer reads "a median of 82 files per iteration" in the most demanding setting, "referencing over 20 prior candidates per step". One evaluation can produce "up to 10,000,000 tokens of diagnostic information", "roughly three orders of magnitude" beyond the largest feedback budgets of earlier text optimizers.
>
> **What it means:**
>
> These numbers show that the proposer really uses the history. It does not read only the last harness and tweak it. In each round it opens about 82 files and looks at more than 20 earlier harnesses. Appendix A gives the split: about as many files of harness code as files of traces.
>
> "Three orders of magnitude" means a factor of about 1,000. Ten million tokens against at most 30,000 tokens is a factor of about 330, and against the typical budgets the gap is larger. Ten million tokens are far more than Opus 4.6, the model of the paper's agent, can read in one prompt. So the agent searches the record and reads parts. [Inside a Search Run](harness-inside-a-search-run.md) shows the proposer's own notes from such a search.

## grep, two ways

Our run wrote its own small filesystem: one folder per harness, with `scores.json` and `traces.jsonl`. A proposer would search it. Here we count the wrong answers in each folder in two ways. Method 1 is our own Python. Method 2 is the real `grep` program that a coding agent would run:

```python
def grep_count(root, pattern):
    """Count matching lines in every traces.jsonl under root, like grep -rc."""
    counts = {}
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if fn == 'traces.jsonl':
                p = os.path.join(dirpath, fn)
                counts[os.path.relpath(p, root)] = sum(pattern in line for line in open(p))
    return dict(sorted(counts.items()))


ours = grep_count(FS, PATTERN)
out = subprocess.run(['grep', '-rc', '--include=traces.jsonl', PATTERN, '.'], cwd=FS, capture_output=True, text=True).stdout
```

```text
== 5. Search the trace files: our Python (Method 1) and grep (Method 2)
A_bare/traces.jsonl              Method 1  60   grep  60
B_labels/traces.jsonl            Method 1  34   grep  34
C_labels_lenient/traces.jsonl    Method 1  29   grep  29
D_labels_retrieval/traces.jsonl  Method 1  14   grep  14
Method 1 and grep agree: True
```

The pattern is `"correct": false`, so each count is the number of wrong answers of one harness. They match the accuracies: 60 minus 26 right is 34 wrong for B. One command answers a question about every harness at once, and its output is a few lines, not 11,729 tokens. That is why an agent with `grep` can work with a history far larger than its context window.

> [!TAKEAWAYS] Key takeaways
> - **Harness failures travel.** A bad storage rule at case 12 can show up at case 80. Only a trace that holds both moments links them.
> - **Earlier optimizers compress feedback** to 100 to 30,000 tokens per step, because a model can read only so much at once.
> - **In our run,** the full traces were 1,173 times longer than the score. They showed 5 right answers that a strict reader rejected.
> - **Meta-Harness** leaves the record in a filesystem. A coding agent opens what it needs with tools like `grep` and `cat`: a median of 82 files per round.

## Check yourself

<details><summary>Why not simply paste all traces into one big prompt?</summary>

One evaluation can write up to 10,000,000 tokens, more than a context window holds. So the agent searches the record and reads only parts.

</details>

<details><summary>Our summary said that the model "often gives answers that do not match a label". What was missing in it?</summary>

Which answers, and in what form. The traces show "Urinary tract infection (UTI)": a right answer with an abbreviation in brackets. That detail is the fix.

</details>

**Try it yourself.** In our traces, 13 of B's outputs match no label, and 5 of those name the right disease. What should you look at next: the other 8 of these outputs, or the $$34 - 13 = 21$$ answers that are a valid but wrong label? Each group needs another kind of fix.

Next: [The Goal as One Formula](part-2-the-method.md) says exactly what the search looks for. Then [a running loop in Python](harness-algorithm-1-in-python.md) shows it at work.

<details>
<summary>Run it yourself</summary>

The script behind the three pages of Part 1 is [`code/papers/meta-harness/mh_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/meta-harness/mh_part1.py). It loads Qwen2.5-1.5B-Instruct and Symptom2Disease, runs the four harnesses on 60 test cases, and writes one folder per harness to `results/part1_fs/`. It then checks the prompt and the accuracy two ways, counts the feedback tokens, and runs `grep` on the folders. The main numbers are in `results/part1.json`, and the full output is in `results/part1_stdout.txt`. A new run replaces these files. On an Apple M-series laptop it takes a few minutes.

```bash
pip install torch transformers datasets scikit-learn
python mh_part1.py   # downloads Qwen/Qwen2.5-1.5B-Instruct (about 3 GB) and gretelai/symptom_to_diagnosis
```

<figure><img src="/img/papers/meta-harness/part1-run.png" alt="Terminal output of mh_part1.py: the accuracy table of the four harnesses, the prompt check, the accuracy check, the feedback sizes, the grep check and the paper's numbers" loading="lazy" /><figcaption>The full output of mh_part1.py, as it ran for this article.</figcaption></figure>

</details>

> [!TIP] Try it
> Open a real harness search in your browser, with every candidate's code, scores and traces: [the interactive demo](/papers/meta-harness/demo).

## The paper and the code

[Meta-Harness on arXiv](https://arxiv.org/abs/2603.28052) · [project page](https://yoonholee.com/meta-harness/) · [our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)

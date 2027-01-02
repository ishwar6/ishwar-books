---
title: "Build the Loop: Files, Checks and a Folder"
description: "We build the Meta-Harness loop in about a thousand lines of Python. This page writes the fixed parts: the task, the harness file, the check, the evaluator that logs every prompt, and the outer loop."
part: 6.1
covers: "Figure 2, §1, §3, §4.1, Algorithm 1, Appendix C.1, Appendix D"
date: 2026-10-18
tags: [meta-harness, harness-engineering, from-scratch, python, llm, agents]
---

In Meta-Harness, an agent reads old attempts and writes new code around a language model, and a loop scores it. The code around the model is called a **harness**, and the agent is the **proposer**. Which parts of this loop are easy to build, and where is the hard part?

In this part we build the loop and run it on a laptop, on local models only. The model that answers is Qwen2.5-0.5B-Instruct. This first page writes everything except the agent. The question is: what must the loop itself guarantee, so that its scores can be trusted?

## The plan: Figure 2 as files {§3}

> [!PAPER] · Figure 2
> [![Figure 2 of the paper: a filesystem of all experience on the left, an agent that proposes harness code, the harness with the language model, an evaluation on tasks, and an arrow that stores all logs back into a new folder of the filesystem](/img/papers/meta-harness/p6-figure2.png)](/img/papers/meta-harness/p6-figure2.png)
>
> **What it says:** an agent "reads a filesystem containing all prior candidates" (their code, traces and scores) and proposes a new harness. The loop evaluates it, and all its logs are "stored in the filesystem in a new directory". Then the loop repeats.
>
> **What it means:**
>
> Figure 2 has three arrows, and each arrow is a piece of code we must write. Arrow 1 is the proposer: it reads old folders and writes a new harness file. Arrow 2 is the evaluator: it runs the harness with the model on some tasks. Arrow 3 is the store: it saves everything in a new folder.
>
> The figure also hides two pieces that the text names. A check rejects broken harness files before any evaluation. And a test set stays outside the loop, so the final score is honest. [The method page](part-2-the-method.md#the-search-loop) explains the loop in depth. Here we only build it.

> [!DEFINITION] Harness
> The code around a language model that decides what the model sees: which instructions, which examples, which memory. The model's weights do not change. In our build, a harness is one Python file.

> [!DEFINITION] Proposer
> The part of the loop that writes new harnesses. In the paper it is a coding agent: a language model that can read files, run commands and edit code. In our build, it is either fixed rules or a small local model.

Our package is in [code/papers/meta-harness/scratch](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness/scratch). The next picture puts our file names on the pieces of Figure 2.

<figure class="fig"><svg viewBox="0 0 820 390" role="img" aria-label="The search loop of the paper, with the files of our package"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-1" x="20.0" y="20.0" width="220.0" height="104.0" rx="10"/><text class="t-title" x="130.0" y="44.0" text-anchor="middle">Filesystem D</text><text class="t-tick" x="130.0" y="64.0" text-anchor="middle">runs/&lt;run&gt;/candidates/</text><text class="t-tick" x="130.0" y="81.0" text-anchor="middle">harness.py, scores.json,</text><text class="t-tick" x="130.0" y="98.0" text-anchor="middle">traces.jsonl, proposal.md</text><rect class="box-2" x="300.0" y="20.0" width="220.0" height="104.0" rx="10"/><text class="t-title" x="410.0" y="44.0" text-anchor="middle">Proposer P</text><text class="t-tick" x="410.0" y="64.0" text-anchor="middle">proposers.py: scripted rules,</text><text class="t-tick" x="410.0" y="81.0" text-anchor="middle">or Qwen2.5-1.5B writing code</text><text class="t-tick" x="410.0" y="98.0" text-anchor="middle">(an API or agent: not run)</text><rect class="box" x="580.0" y="20.0" width="220.0" height="104.0" rx="10"/><text class="t-title" x="690.0" y="44.0" text-anchor="middle">New harness H</text><text class="t-tick" x="690.0" y="64.0" text-anchor="middle">one .py file:</text><text class="t-tick" x="690.0" y="81.0" text-anchor="middle">class Harness</text><text class="t-tick" x="690.0" y="98.0" text-anchor="middle">update(), predict()</text><rect class="box" x="580.0" y="190.0" width="220.0" height="104.0" rx="10"/><text class="t-title" x="690.0" y="214.0" text-anchor="middle">validate()</text><text class="t-tick" x="690.0" y="234.0" text-anchor="middle">harness_api.py</text><text class="t-tick" x="690.0" y="251.0" text-anchor="middle">import, run on a fake model,</text><text class="t-tick" x="690.0" y="268.0" text-anchor="middle">reject broken files</text><rect class="box-3" x="300.0" y="190.0" width="220.0" height="104.0" rx="10"/><text class="t-title" x="410.0" y="214.0" text-anchor="middle">evaluate()</text><text class="t-tick" x="410.0" y="234.0" text-anchor="middle">evaluate.py, frozen model M</text><text class="t-tick" x="410.0" y="251.0" text-anchor="middle">Qwen2.5-0.5B-Instruct</text><text class="t-tick" x="410.0" y="268.0" text-anchor="middle">memory 60, search set 50</text><line class="path" x1="240.0" y1="60.0" x2="296.0" y2="60.0" marker-end="url(#ah-on)"/><text class="t-tick" x="268.0" y="50.0" text-anchor="middle">reads</text><line class="path" x1="520.0" y1="60.0" x2="576.0" y2="60.0" marker-end="url(#ah-on)"/><text class="t-tick" x="548.0" y="50.0" text-anchor="middle">writes</text><line class="path" x1="690.0" y1="124.0" x2="690.0" y2="186.0" marker-end="url(#ah-on)"/><line class="path" x1="580.0" y1="242.0" x2="524.0" y2="242.0" marker-end="url(#ah-on)"/><text class="t-tick" x="552.0" y="232.0" text-anchor="middle">passed</text><line class="edge" x1="300.0" y1="242.0" x2="130.0" y2="242.0" marker-end="url(#ah)"/><line class="edge" x1="130.0" y1="242.0" x2="130.0" y2="128.0" marker-end="url(#ah)"/><text class="t-tick" x="215.0" y="232.0" text-anchor="middle">new folder</text><rect class="box-ghost" x="20.0" y="330.0" width="500.0" height="50.0" rx="10"/><text class="t-tick" x="270.0" y="352.0" text-anchor="middle">heldout/: the test set (100 messages)</text><text class="t-muted" x="270.0" y="370.0" text-anchor="middle">scored once, after the search; no proposer reads it</text></svg><figcaption>The loop of Figure 2 with our files. The proposer reads the folders of earlier candidates and writes a new harness file. validate() rejects broken files. evaluate() runs the frozen model on the search set and writes a new folder. The test set sits outside the loop and gets used once, at the end.</figcaption></figure>

| File | Piece of the paper | What it does |
|---|---|---|
| `task.py` | the tasks $$\mathcal{X}$$ | 10 Banking77 intents; memory 60, search set 50, test set 100 |
| `llm.py` | the frozen model $$M$$ | Qwen2.5-0.5B-Instruct, greedy decoding |
| `harness_api.py` | interface validation | the `Harness` interface and `validate()` |
| `design_space.py` | the seeds | a harness template with seven knobs |
| `evaluate.py` | Evaluate($$H, M, \mathcal{X}$$) | runs a harness and records every prompt and reply |
| `store.py` | the filesystem $$\mathcal{D}$$ | one folder per candidate, and the Pareto frontier |
| `proposers.py` | the proposer $$P$$ | scripted rules, a local LLM, and two that need a key |
| `loop.py` | Algorithm 1 | the outer loop, line by line |
| `run.py`, `mh.py` | | one full run; a small command-line tool over a run folder |

## The task {§4.1}

> [!PAPER] · §4.1
> [![Section 4.1: the online text classification setup, where an LLM receives labeled examples one at a time, updates its memory, and is evaluated on a held-out test set](/img/papers/meta-harness/p6-online.png)](/img/papers/meta-harness/p6-online.png)
>
> **What it says:** in online text classification, "an LLM receives labeled examples one at a time, updates its memory, and is evaluated on a held-out test set".
>
> **What it means:**
>
> Picture a new employee at a bank's help desk. A senior colleague shows them old customer messages, one at a time, each with the right category. The employee keeps notes. Then real messages arrive, and the employee must label each one alone.
>
> The model is the employee, and it never learns in the usual sense: its weights stay fixed. The harness is the notebook and the habits. It decides what to write down from each example, and what to look up before it answers. Two harnesses with the same model can give very different scores.

We use the same setup. Our harness gets 60 labeled messages through a method `update(text, label)`, one at a time. Then it must label new messages through `predict(text)`.

> [!PAPER] · Appendix C.1
> [![Appendix C.1: Banking77 is a fine-grained intent classification benchmark with online banking user utterances labeled with 77 intents](/img/papers/meta-harness/p6-banking77.png)](/img/papers/meta-harness/p6-banking77.png)
>
> **What it says:** Banking77 contains "online banking user utterances labeled with 77 intents". It tests intent detection "with a large label space".
>
> **What it means:**
>
> Banking77 is one of the nine datasets that the paper uses to test its discovered harness on new tasks (Table 5). Each message is a short question from a bank customer, and the label is what the customer wants.
>
> We keep only 10 of the 77 intents, all about cards. They are close to each other on purpose: "my card has not arrived" and "my card payment is still pending" share many words. A small model makes many mistakes here, so a better harness has room to help.

> [!DEFINITION] Intent
> What a customer wants, as one fixed label. "When will my card come?" has the intent `card_delivery_estimate`. The task is to pick the right intent from a fixed list.

> [!PAPER] · Appendix D
> [![Appendix D: start with a baseline harness and a search set that is hard for it; the search has little to optimize if the baseline already saturates the evaluation; keep the search set small enough for roughly 50 full evaluations per run](/img/papers/meta-harness/p6-search-set.png)](/img/papers/meta-harness/p6-search-set.png)
>
> **What it says:** start with a baseline and "a search set that is hard for it", because "the search has little to optimize if the baseline already saturates the evaluation". Keep the search set small enough for "roughly 50 full evaluations per run".
>
> **What it means:**
>
> A search set is the exam that the loop uses to grade each new harness. If the first harness already gets 98%, no new idea can show itself. So the authors pick hard examples. They also keep the exam short, because the loop sits the exam many times.

> [!DEFINITION] Search set and test set
> The **search set** scores each candidate during the search, and the proposer sees those scores. The **test set** is a separate group of tasks. It gets used once, after the search, and the proposer never sees it. A large gap between the two scores can mean that the search fitted its own exam. Luck and a harder set can also cause a gap.

`task.py` follows this advice. It takes 6 memory messages and 5 search messages per intent from Banking77's training file, and 10 test messages per intent from its test file. The first section of our check script prints the sizes:

```text
== 1. The task
10 labels: activate_my_card, card_arrival, card_delivery_estimate, card_not_working, ...
memory 60 (labeled stream), search 50, test 100
example: 'I made a purchase with my card and I was charged a fee for using it' -> card_payment_fee_charged
```

Our first harness, zero-shot, scores 32.0% on the search set, against 10% for a random guess. So the search set is hard for the baseline, and there is room to improve.

## The frozen model {§3}

The model is the part that the search never changes. `llm.py` wraps Qwen2.5-0.5B-Instruct behind one call: `llm(prompt)` returns the reply. It decodes greedily: at each step, it takes the most likely next token. So there is no dice roll in the choice of a token. On the same computer, the same prompt should give the same reply, and two scores then differ because two harnesses differ.

> [!DEFINITION] Greedy decoding
> A way to make a model write text. At each step the model gives a score to every possible next token, and we take the token with the highest score. We repeat until the model writes its end token.

The library does this inside `model.generate()`. To see what it does, `llm.py` also writes the loop out by hand (Method 1). The library way is `LocalLLM.__call__` (Method 2):

```python
@torch.no_grad()
def greedy_from_scratch(llm, prompt, max_new_tokens=16):
    """Method 1: greedy decoding written out. No KV cache, so it is slower, but every step is visible."""
    ids = llm.chat_ids(prompt)                                   # (1, n) the prompt tokens
    start = ids.shape[1]
    for _ in range(max_new_tokens):
        logits = llm.model(ids).logits                           # (1, n, vocab): a score for every next token
        next_id = logits[0, -1].argmax()                         # the most likely token after the last position
        if next_id.item() == llm.tok.eos_token_id or next_id.item() in llm.tok.all_special_ids:
            break                                                # the model says "I am done"
        ids = torch.cat([ids, next_id.view(1, 1)], dim=1)        # (1, n + 1): append and go again
    return llm.tok.decode(ids[0, start:], skip_special_tokens=True).strip()
```

The check sends three zero-shot prompts both ways:

```text
== 2. The frozen model: greedy decoding two ways
from scratch: 'card_payment_not_recognised'  generate(): 'card_payment_not_recognised'  gold: card_payment_fee_charged
from scratch: 'pending_card_payment'         generate(): 'pending_card_payment'         gold: card_payment_not_recognised
from scratch: 'declined_card_payment'        generate(): 'declined_card_payment'        gold: card_payment_fee_charged
same reply in 3 of 3 prompts
```

The two ways agree on all three replies. All three replies are also wrong. These prompts are **zero-shot**: an instruction, the list of labels and the message, but no solved examples.

## A harness is one Python file {§3}

> [!PAPER] · §3
> [![The Practical implementation paragraph of Section 3: each harness is a single-file Python program, the proposer is guided by a minimal domain-specific skill, the base model is always frozen, and a typical run evaluates roughly 60 harnesses over 20 iterations](/img/papers/meta-harness/p6-practical.png)](/img/papers/meta-harness/p6-practical.png)
>
> **What it says:** each harness is "a single-file Python program" that changes prompting, retrieval, memory and orchestration. The proposer is Anthropic's coding agent with Opus 4.6, guided by "a minimal domain-specific skill". The base model is "always frozen". A typical run evaluates "roughly 60 harnesses over 20 iterations".
>
> **What it means:**
>
> One file per harness makes the search space concrete. A candidate is not a vague idea; it is a file you can open, run, compare and copy. Every tool that works on code now works on harnesses: `diff`, `grep`, a test.
>
> The last number sets the scale. A typical run in the paper tests about 60 harnesses. Its text classification search made 40 new ones. Ours, with a shared laptop GPU, makes 10, plus 3 to start from. The shape of the loop is the same.

Every harness must follow one interface. Here is the smallest useful harness, from the package's README:

```python
from hlib import TfIdf, parse_label

class Harness:
    def __init__(self, llm, labels):
        self.llm, self.labels, self.memory = llm, labels, []

    def update(self, text, label):
        self.memory.append((text, label))

    def predict(self, text):
        index = TfIdf([t for t, _ in self.memory])
        shots = [self.memory[i] for i in index.top(text, 4)]
        prompt = 'Labels: ' + ', '.join(self.labels) + '\n\n'
        prompt += ''.join(f'Message: {t}\nLabel: {l}\n\n' for t, l in shots)
        prompt += f'Message: {text}\nLabel:'
        return parse_label(self.llm(prompt), self.labels) or self.labels[0]
```

`update()` writes the example into memory. `predict()` finds the 4 stored messages most similar to the new one, shows them with their labels, and asks the model. `parse_label()` turns a reply like "Label: card arrival." into a valid label.

One rule matters for honesty: a harness may not open files, import `os`, run programs or use the network. Without the rule, a harness could read the test set from disk. With it, everything the harness knows comes from `update()` and from the model. Our check looks for forbidden words in the code, so it catches honest mistakes. It is not a safe wall: code that you do not trust must run in a separate, closed environment.

## Interface validation {§Algorithm 1}

> [!PAPER] · Appendix D
> [![Appendix D: lightweight validation before expensive benchmarks, a test that imports the module, instantiates the class, and calls both methods; and automate evaluation outside the proposer](/img/papers/meta-harness/p6-validation.png)](/img/papers/meta-harness/p6-validation.png)
>
> **What it says:** write a small test that "imports the module, instantiates the class, and calls both methods" on a few examples. It catches most broken candidates "in seconds". And "Automate evaluation outside the proposer".
>
> **What it means:**
>
> A full evaluation costs real time: in our run, from 37 to 157 seconds per candidate. A harness that breaks late would waste much of it. A test that takes a fraction of a second throws such a file away first.
>
> The second tip splits the work. The proposer only writes files. A separate program scores them and writes the results. So the proposer does not run the exam itself or write the scores.

`validate()` in `harness_api.py` does exactly the three steps of the tip. It loads the file, makes a `Harness` with a fake model that always answers with the first label, calls `update()` six times and `predict()` twice. It also searches the source for the forbidden patterns. The check feeds it four files:

```text
== 4. Interface validation (Algorithm 1, line 11)
the README harness         passed in 2.3 ms  
reads a file               rejected in 0.0 ms  forbidden pattern '\\bopen\\s*\\(': a harness may not touch files, pro
returns a made-up label    rejected in 0.9 ms  predict() returned 'other', which is not one of the labels
has no Harness class       rejected in 1.0 ms  no class named Harness
```

The checks we timed took 2.3 milliseconds or less. A full evaluation in this run took at least 37 seconds, more than ten thousand times longer. [A small model as the proposer](harness-a-small-model-as-proposer.md) gives this check real work.

## Evaluate, and keep everything {§3}

> [!PAPER] · §3
> [![Section 3: each evaluated harness contributes a directory containing its source code, scores, and execution traces; the proposer queries it through terminal tools such as grep and cat](/img/papers/meta-harness/p6-directory.png)](/img/papers/meta-harness/p6-directory.png)
>
> **What it says:** each evaluated harness "contributes a directory containing its source code, scores, and execution traces". The proposer queries this folder "through terminal tools such as grep and cat".
>
> **What it means:**
>
> A score says that a harness failed. A trace says why. The trace is the record of the run: each prompt the harness built, each reply the model gave, and the final answer. With the trace, you can open one wrong answer and see what the model was shown.
>
> This is the heart of [the paper's ablation](harness-against-other-optimizers.md#what-the-proposer-must-see-table-3) (Table 3). When the proposer saw only code and scores, its best harness reached 41.3% on the search set. With full traces, it reached 56.7%. So our evaluator must save traces, not only numbers.

> [!DEFINITION] Execution trace
> A complete record of one run of a harness on one task. It holds every prompt sent to the model, every reply, and the final answer next to the right one. In our build, a trace is one line of JSON.

`evaluate.py` wraps the model in a small recorder, `TracingLLM`. Each call to the model appends the prompt and the reply to a list. The evaluator first feeds the memory stream, then predicts each message of the set. This is the main part; the full function then computes the averages and returns the scores and the traces:

```python
def evaluate(harness_path, llm, labels, memory, eval_set):
    """Return (scores, traces). Accuracy is the share of messages whose predicted label equals the gold label."""
    t0 = time.time()
    tracer = TracingLLM(llm)
    harness = load_module(harness_path).Harness(tracer, list(labels))
    for ex in memory:
        harness.update(ex['text'], ex['label'])
    traces, correct, invalid, errors = [], 0, 0, 0
    per_label = collections.defaultdict(lambda: [0, 0])
    confusions = collections.Counter()
    for i, ex in enumerate(eval_set):
        tracer.calls = []
        try:
            pred = harness.predict(ex['text'])
            err = None
        except Exception as e:                                  # a crash on one message counts as a wrong answer
            pred, err = None, f'{type(e).__name__}: {e}'
            errors += 1
        if pred not in labels:
            invalid += 1
        ok = pred == ex['label']
        correct += ok
        per_label[ex['label']][0] += ok
        per_label[ex['label']][1] += 1
        if not ok:
            confusions[f"{ex['label']} -> {pred}"] += 1
        traces.append({'id': i, 'text': ex['text'], 'gold': ex['label'], 'pred': pred, 'correct': ok,
                       'calls': tracer.calls, 'prompt_chars': sum(len(c['prompt']) for c in tracer.calls),
                       **({'error': err} if err else {})})
```

The score is the accuracy on the search set. This is the paper's objective in its most basic form. The reward $$r$$ of one message is 1 if the label is right and 0 if not. The expectation in the objective becomes a mean over the 50 messages. [The equation, symbol by symbol](part-2-the-method.md#the-equation-symbol-by-symbol) has the details. The check confirms the mean on one saved candidate:

```text
== 5. The objective: the mean reward over the search set
tiny example: rewards [1, 0, 1, 1, 0] -> mean 0.60
012_60_tfidf_examples_verify: 29 rewards of 1 out of 50 -> 58.0%  (scores.json: 58.0%)
```

Next to the accuracy, `scores.json` stores the prompt size (characters per message), the accuracy per label, and the five most common confusions. Each candidate gets a folder like this one:

```text
runs/scripted-1/candidates/006_8_tfidf_examples_verify/
    harness.py      the code
    scores.json     accuracy 56.0, ctx_chars 2318, calls 2.0, accuracy by label, top confusions
    traces.jsonl    50 lines: the text, gold, pred, and every prompt and reply
    proposal.md     the parent, the diagnosis, the edit and the reason
```

The first trace line of that folder shows why traces matter. The message is "I was charged for using my card?", and the right label is `card_payment_fee_charged`. The first call replied `declined_card_payment`, a wrong draft. The second call showed confirmers and challengers, and the final answer was right. Only the trace shows that the second call fixed the first.

> [!PAPER] · Appendix D
> [![Appendix D: log everything in a format that is easy to navigate, using machine-readable formats such as JSON; and make logs queryable through a small CLI that lists the Pareto frontier, shows top-k harnesses, and diffs code and results](/img/papers/meta-harness/p6-logs.png)](/img/papers/meta-harness/p6-logs.png)
>
> **What it says:** log code, scores and traces in "machine-readable formats such as JSON", with consistent names. A small command-line tool that "lists the Pareto frontier, shows top-k harnesses, and diffs" code saves the proposer effort.
>
> **What it means:**
>
> A proposer reads the folder the way you read a codebase you do not know. Clear names and JSON make `grep` work. A summary command answers the first question ("which harnesses are best?") without opening 50 files.
>
> Our `mh.py` has five commands: `list`, `frontier`, `errors`, `diff` and `test`. The `test` command only works after the search ends.

## The outer loop {§Algorithm 1}

> [!PAPER] · Algorithm 1
> [![Algorithm 1: initialize a population of harnesses and an empty filesystem, evaluate each seed, then for N iterations let the proposer query the filesystem and propose k new harnesses, evaluate each one that passes interface validation, and return the Pareto frontier](/img/papers/meta-harness/p6-alg1.png)](/img/papers/meta-harness/p6-alg1.png)
>
> **What it says:** evaluate the seed harnesses and store them. Then, for $$N$$ iterations, the proposer queries the filesystem and proposes $$k$$ new harnesses. Each one that "passes interface validation" gets evaluated and stored. At the end, "return Pareto frontier of harnesses stored in D".
>
> **What it means:**
>
> The algorithm is short because the proposer does the hard part. The loop does not choose a parent, does not mutate code and does not rank ideas. It only keeps the books: evaluate, store, repeat.
>
> So once the pieces exist, the loop is about 25 lines. Each comment below names the line of Algorithm 1 that the code implements.

```python
def meta_harness(run_dir, seeds, proposer, llm, labels, memory, search, iterations, k, log=print):
    store = Store(run_dir)                                                   # line 3: D <- empty
    log(f'== seeds ({len(seeds)})')
    for name, source, proposal in seeds:                                     # lines 4 to 6
        evaluate_into(store, name, source, proposal, llm, labels, memory, search, log)
    stats = {'proposed': 0, 'rejected': 0, 'duplicates': 0, 'evaluated': 0}
    for t in range(1, iterations + 1):                                       # line 7
        t0 = time.time()
        proposals = proposer.propose(store, t, k)                            # lines 8 and 9
        log(f'== iteration {t}: {len(proposals)} proposals ({time.time() - t0:.0f}s to propose)')
        seen = {normalise(c['source']): c['folder'] for c in store.candidates()}
        for p in proposals:                                                  # line 10
            stats['proposed'] += 1
            ok, err = validate(p['source'], labels, memory)                  # line 11
            if ok and normalise(p['source']) in seen:
                ok, err = False, f"duplicate: same code as {seen[normalise(p['source'])]}"
                stats['duplicates'] += 1
            if not ok:
                stats['rejected'] += 1
                d = store.reject(p['name'], p['source'], err, p['proposal'])
                log(f'  x {os.path.basename(d):44s} rejected: {err[:90]}')
                continue
            folder, _ = evaluate_into(store, p['name'], p['source'], p['proposal'], llm, labels, memory, search, log)
            seen[normalise(p['source'])] = folder
            stats['evaluated'] += 1
    return store, store.frontier(), stats                                    # line 13
```

We add one thing that the algorithm does not list: a duplicate check. If a proposal has the same code as an earlier candidate (ignoring spaces and comments), the loop rejects it. Our deterministic evaluator would only give the same score again.

> [!TAKEAWAYS] Key takeaways
> - **The fixed parts are small:** a task, a frozen model, a harness interface, a check, an evaluator, a store and about 25 lines of loop.
> - **A harness is one file** with `update()` and `predict()`. It may not touch files or the network, because it could then read the test set.
> - **The check saves the evaluation.** It took at most 2.3 milliseconds here; an evaluation took at least 37 seconds.
> - **The evaluator writes traces,** not only scores. A trace shows which call fixed which mistake.
> - **The loop makes no clever choice.** All the intelligence sits in the proposer.

## Check yourself

<details><summary>Why may a harness not open files?</summary>

It could read the test answers from the disk. With the rule, all it knows comes from `update()` and from the model.

</details>

<details><summary>Why is greedy decoding useful in this loop?</summary>

No token is drawn by chance. On one computer, the same prompt should then give the same answer, and two scores differ because the two harnesses differ. It also makes a second run of the same code useless, so the loop rejects duplicates.

</details>

**Try it yourself.** A candidate takes 60 seconds to evaluate, and every third proposal is broken. How much time does the check save in a run with 30 proposals? (Answer: up to $$10 \times 60 = 600$$ seconds, or 10 minutes.)

Next: we give the loop [a proposer made of fixed rules](harness-the-scripted-search.md), and let it search.


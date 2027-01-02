---
title: "One Frozen Model, Four Scores"
description: "The paper says that the harness alone can change a score by a factor of six. We follow that number to its source, and then run one small model on 60 medical cases with four harnesses."
part: 1.2
covers: "§1 (the 6× gap, harness engineering), SWE-Bench Mobile §3.2"
date: 2026-10-18
tags: [harness-engineering, agents, llm, optimization, coding-agents]
---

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

<figure class="fig"><svg viewBox="0 0 720 226" role="img" aria-label="Horizontal bars of accuracy for four harnesses around the same frozen model: A: bare question 0.0 percent, B: + label list 43.3 percent, C: + lenient reader 51.7 percent, D: + 5 retrieved cases 76.7 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="40.0" text-anchor="start">Same model, same 60 test cases, four harnesses</text><text class="t-tick" x="212.0" y="71.0" text-anchor="end">A: bare question</text><g class="mark"><title>A: bare question: 0.0%</title><rect class="s1" x="220.0" y="53.0" width="2.0" height="26.0" rx="3"/></g><text class="t-val" x="228.0" y="71.0" text-anchor="start">0.0%</text><text class="t-tick" x="212.0" y="105.0" text-anchor="end">B: + label list</text><g class="mark"><title>B: + label list: 43.3%</title><rect class="s1" x="220.0" y="87.0" width="164.7" height="26.0" rx="3"/></g><text class="t-val" x="390.7" y="105.0" text-anchor="start">43.3%</text><text class="t-tick" x="212.0" y="139.0" text-anchor="end">C: + lenient reader</text><g class="mark"><title>C: + lenient reader: 51.7%</title><rect class="s1" x="220.0" y="121.0" width="196.3" height="26.0" rx="3"/></g><text class="t-val" x="422.3" y="139.0" text-anchor="start">51.7%</text><text class="t-tick t-strong" x="212.0" y="173.0" text-anchor="end">D: + 5 retrieved cases</text><g class="mark"><title>D: + 5 retrieved cases: 76.7%</title><rect class="s1" x="220.0" y="155.0" width="291.3" height="26.0" rx="3"/></g><text class="t-val" x="517.3" y="173.0" text-anchor="start">76.7%</text><text class="t-note" x="20.0" y="210.0" text-anchor="start">Qwen2.5-1.5B-Instruct on Symptom2Disease (22 diseases). Accuracy on 60 fixed test cases.</text></svg><figcaption>Our run: one frozen model, four harnesses, 60 test cases. The accuracy goes from 0% to 76.7%, and the weights never changed.</figcaption></figure>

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


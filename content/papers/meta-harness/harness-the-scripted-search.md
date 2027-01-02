---
title: "The First Search: Fixed Rules and a Lucky Winner"
description: "A proposer made of if-then rules climbs from 42% to 58% on the search set. Then the test set arrives, and the winner falls by 8 points."
part: 6.2
covers: "§3, §4.1, Appendix B.1, Figure 7"
date: 2026-10-18
tags: [meta-harness, harness-engineering, from-scratch, python, llm, agents]
---

Thirteen versions of the same small program sort bank messages. One gets 58% on the practice exam, another gets 56%. You would take the first. On the real exam, the first gets 50% and the second 55%.

This page runs a complete search with [our small Meta-Harness loop](part-6-build-it-from-scratch.md). A frozen 0.5B model labels 50 messages for the search and 100 others for the test, with one of 10 intents. Each candidate is a **harness**: code that decides which examples the model sees. The question is which changes help, and whether the winner is real.

## Retrieval inside a harness: TF-IDF two ways {§Appendix B.1}

> [!PAPER] · Appendix B.1
> [![Appendix B.1: the label-primed query-anchored harness, with a label primer, one query-relevant example per label, query-anchored contrastive pairs, and TF-IDF retrieval over past labeled examples](/img/papers/meta-harness/p6-tfidf.png)](/img/papers/meta-harness/p6-tfidf.png)
>
> **What it says:** the strongest discovered harness shows the labels, then "one query-relevant example per label", then "query-anchored contrastive pairs". In code, it uses "TF-IDF retrieval over past labeled examples".
>
> **What it means:**
>
> The best harness of the paper's text classification search does not use a neural search engine. It uses TF-IDF, a method that counts words. What the search discovered is not a new tool. It is a good way to use an old tool: which examples to fetch, and in which order to show them.
>
> So our harnesses need TF-IDF too. We write it ourselves in `hlib.py`, and we check it against scikit-learn.

TF-IDF gives each word a weight: how often it occurs in the text, times an idf that is large for rare words,

$$
\text{idf}(w) = \ln\frac{1 + N}{1 + \text{df}(w)} + 1
$$

Here $$N$$ is the number of stored texts, and $$\text{df}(w)$$ counts the texts that contain the word. With $$N = 3$$, a word in all three texts gets $$\ln(4/4) + 1 = 1$$, and a word in one text gets $$\ln(4/2) + 1 = 1.69$$. 

Now compare "activate card" with "card", when only the first message has the word "activate". In the order (activate, card), the weights are $$(1.69, 1)$$ and $$(0, 1)$$. Multiply the pairs and add: $$1.69 \times 0 + 1 \times 1 = 1$$. Divide by both lengths, $$\sqrt{1.69^2 + 1} = 1.96$$ and 1. The result, $$1 / 1.96 = 0.51$$, is the **cosine**: 1 for the same direction, 0 for no shared words. [What a Harness Is](background-what-a-harness-is.md#a-harness-in-code-three-ways-to-fill-the-prompt) explains each step.

```python
class TfIdf:
    def __init__(self, docs):
        self.docs = list(docs)
        self.n = len(self.docs)
        df = Counter(w for d in self.docs for w in set(words(d)))
        self.idf = {w: math.log((1 + self.n) / (1 + c)) + 1 for w, c in df.items()}
        self.vecs = [self.vector(d) for d in self.docs]

    def vector(self, text):
        tf = Counter(w for w in words(text) if w in self.idf)        # words never seen in memory are dropped
        v = {w: c * self.idf[w] for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def scores(self, text):
        q = self.vector(text)
        return [sum(q[w] * dv.get(w, 0.0) for w in q) for dv in self.vecs]   # cosine with every document

    def top(self, text, k):
        """Indices of the k most similar documents, best first."""
        s = self.scores(text)
        return sorted(range(self.n), key=lambda i: -s[i])[:k]
```

Method 2 is scikit-learn's `TfidfVectorizer`, given the same word splitter. Its default settings use the same IDF formula and the same length division:

```python
sk = TfidfVectorizer(tokenizer=hlib.words, lowercase=False, token_pattern=None)   # same words as ours
D = sk.fit_transform(docs)
```

```text
== 3. TF-IDF retrieval two ways
vocabulary: ours 198 words, sklearn 198 words
largest difference in cosine scores over 5 queries x 60 documents: 1.7e-16
same top-5 neighbours in 5 of 5 queries
query: 'I made a purchase with my card and I was charged a fee for using it'
  0.531  card_payment_fee_charged   'What is the fee charged for using my card?'
  0.357  card_payment_fee_charged   'Am I getting charged for making a payment?'
  0.299  card_payment_fee_charged   'I paid with a card and there is an extra charge. Why?'
```

The two methods agree to $$1.7 \times 10^{-16}$$, the rounding limit of the computer. The three nearest stored messages for a "fee" question all carry the right label. That is why retrieval helps: the model sees the right answer next to a similar question.

## The design space and the seeds {§Appendix B.1}

> [!PAPER] · Appendix B.1
> [![Appendix B.1: the draft verification harness retrieves the 5 most similar examples for a draft, then 5 confirmers with the same label and 5 challengers with different labels, and falls back to a single-call few-shot prompt when memory is small](/img/papers/meta-harness/p6-draft-verify.png)](/img/papers/meta-harness/p6-draft-verify.png)
>
> **What it says:** the draft-verification harness makes two calls. The first gives a draft label. The second shows "5 confirmers with the same label and 5 challengers with different labels" and asks whether to keep the draft. With too little memory, it "falls back to a standard single-call few-shot prompt".
>
> **What it means:**
>
> This is how a careful person checks an answer. First a quick guess. Then two questions: what do real examples of my guess look like, and what do the close alternatives look like? If the message looks more like a challenger, change the answer.
>
> The fallback matters too. A harness must work at the start of the stream, when memory is almost empty. Real code needs such edge cases, and a code search finds them where a prompt search cannot.

`design_space.py` turns the strategies of Appendix B.1 into one harness template with seven knobs:

| Knob | Values | From the paper |
|---|---|---|
| `shots` | 0, 4, 8, 16, 60 | zero-shot and few-shot baselines |
| `select` | first, random, tfidf | TF-IDF retrieval |
| `coverage` | off, on | one example per label |
| `contrastive` | off, on | close examples with different labels |
| `verify` | off, on | draft verification (2 calls; we show 3 confirmers and 3 challengers, the paper 5 and 5) |
| `label_style` | `card_arrival`, `card arrival` | |
| `instruction` | short, careful | |

Each point of the space renders as a complete Python file with a `CONFIG` dict at the top. The three seeds are points too: zero-shot, 8 random examples (few-shot), and all 60 examples. These are the paper's own kinds of baseline (Table 2).

## Proposer 1: fixed rules {§3}

A proposer needs to read traces and turn them into an edit. The paper hands this job to a strong coding agent. We start with something we can fully understand: hand-written rules. This is the honest baseline. If a smart proposer cannot beat fixed rules, it adds nothing.

`ScriptedProposer` starts from the best candidate on the search set. It reads that candidate's traces and counts three things. The first is empty predictions. The second is wrong answers whose prompt showed no example of the right label. The third is the most common confusion. Note a gap: our template replaces an unknown reply by a fallback label, so the first count misses some bad replies.

Then fixed if-then rules turn the counts into edits. This is a slice of them:

```python
        if cfg['shots'] > 0 and cfg['select'] != 'tfidf':
            out.append(({'select': 'tfidf'},
                        f"{d['gold_not_shown']} of {d['wrong']} wrong answers had no example of the gold label in the "
                        'prompt; pick the examples by similarity to the message'))
        if d['gold_not_shown'] > 0.3 * w and not cfg['coverage']:
            out.append(({'coverage': True},
                        f"{d['gold_not_shown']} of {d['wrong']} wrong answers never saw the gold label in an example; "
                        'add one example of every label'))
        if d['top_pair_count'] >= 2 and not cfg['contrastive']:
            g, p = d['top_pair']
            out.append(({'contrastive': True},
                        f"the most common mistake is {g} -> {p} ({d['top_pair_count']} times); show close examples "
                        'with different labels side by side'))
```

Each proposal writes its reasons to `proposal.md`. One more rule is not in the slice: if the same confusion occurs at least twice, add a second call that checks the first answer. It gave candidate 006:

```text
Parent: 003_8_tfidf_examples (search accuracy 54.0%, 1177 prompt characters)

Diagnosis from the parent's traces: {"n": 50, "wrong": 23, "invalid": 0, "gold_not_shown": 4, "top_pair": ["card_arrival", "pending_card_payment"], "top_pair_count": 4, "ctx_chars": 1177}

Edit: mistakes repeat between the same labels; check the first answer against confirmers and challengers
```

The rules are the weak point, and we know it. They can only find what we thought of in advance. They cannot invent a new strategy, and they cannot notice a bug in their own code. Keep that in mind for the results.

## Run 1: the scripted proposer

To repeat it, you need Python with PyTorch and Transformers:

```bash
cd code/papers/meta-harness/scratch
python run.py --proposer scripted --iters 5 --k 2 --test all
```

The run has 3 seeds, the harnesses that we give it at the start, and 5 iterations of 2 proposals. So it has 13 candidates. It ran on an Apple laptop GPU (`mps`) that other jobs shared, so the times are slower than an idle machine would give.

```text
run scripted-1: proposer scripted, 5 iterations x 2 proposals
task model Qwen/Qwen2.5-0.5B-Instruct on mps; 10 labels; memory 60, search 50, test 100 (test is never shown to the proposer)
== seeds (3)
  + 000_zero_shot                                search acc  32.0%   ctx   402 chars   calls 1.0   (37.3s)
  + 001_few_shot_8                               search acc  42.0%   ctx  1139 chars   calls 1.0   (47.3s)
  + 002_few_shot_all                             search acc  26.0%   ctx  5803 chars   calls 1.0   (42.7s)
== iteration 1: 2 proposals (0s to propose)
  + 003_8_tfidf_examples                         search acc  54.0%   ctx  1177 chars   calls 1.0   (37.0s)
  + 004_8_random_examples_coverage               search acc  34.0%   ctx  2022 chars   calls 1.0   (43.0s)
== iteration 2: 2 proposals (0s to propose)
  + 005_8_tfidf_examples_contrastive             search acc  54.0%   ctx  1177 chars   calls 1.0   (60.4s)
  + 006_8_tfidf_examples_verify                  search acc  56.0%   ctx  2318 chars   calls 2.0   (127.2s)
== iteration 3: 2 proposals (0s to propose)
  + 007_8_tfidf_examples_contrastive_verify      search acc  56.0%   ctx  2318 chars   calls 2.0   (122.3s)
  + 008_16_tfidf_examples_verify                 search acc  50.0%   ctx  3093 chars   calls 2.0   (157.1s)
== iteration 4: 2 proposals (0s to propose)
  + 009_4_tfidf_examples_verify                  search acc  50.0%   ctx  1923 chars   calls 2.0   (95.7s)
  + 010_8_tfidf_examples_verify_careful_instruct search acc  56.0%   ctx  2480 chars   calls 2.0   (81.8s)
== iteration 5: 2 proposals (0s to propose)
  + 011_8_first_examples_verify                  search acc  54.0%   ctx  2342 chars   calls 2.0   (70.2s)
  + 012_60_tfidf_examples_verify                 search acc  58.0%   ctx  6956 chars   calls 2.0   (72.0s)
== search done in 16.8 min: {'proposed': 10, 'rejected': 0, 'duplicates': 0, 'evaluated': 10}
```

Read it from the top. Zero-shot gets 32.0%. Eight random examples get 42.0%. All 60 examples get only 26.0%: the 0.5B model gets lost in a 5,803-character prompt. More context is not always better, and the paper saw the same thing: past 32 examples, few-shot hurt on 7 of its 9 new datasets.

The first rule gives the largest jump. Choosing the 8 examples by TF-IDF instead of at random takes the score from 42.0% to 54.0%, at almost the same prompt size. Draft verification adds 2 points (56.0%) but doubles the calls: it repaired 5 wrong drafts and spoiled 4 right ones. The last explore step, all 60 examples ranked by TF-IDF with verification, reaches 58.0%.

Candidate 005 is a lesson in itself. The contrastive knob changed the code, but not one prompt: the same 1,177 characters and the same 54.0%. Its block takes the nearest example of each label among the 8 nearest messages, and the 8 TF-IDF examples already contain them. A score alone hides this. The traces show it at once, because the prompts are the same.

<figure class="fig"><svg viewBox="0 0 820 380" role="img" aria-label="Best search accuracy so far after each evaluated candidate, for the two proposers"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="294.0" x2="624" y2="294.0"/><text class="t-tick" x="56.0" y="298.0" text-anchor="end">20</text><line class="grid" x1="64" y1="229.0" x2="624" y2="229.0"/><text class="t-tick" x="56.0" y="233.0" text-anchor="end">30</text><line class="grid" x1="64" y1="164.0" x2="624" y2="164.0"/><text class="t-tick" x="56.0" y="168.0" text-anchor="end">40</text><line class="grid" x1="64" y1="99.0" x2="624" y2="99.0"/><text class="t-tick" x="56.0" y="103.0" text-anchor="end">50</text><line class="grid" x1="64" y1="34.0" x2="624" y2="34.0"/><text class="t-tick" x="56.0" y="38.0" text-anchor="end">60</text><text class="t-tick" x="85.5" y="314.0" text-anchor="middle">1</text><text class="t-tick" x="128.6" y="314.0" text-anchor="middle">2</text><text class="t-tick" x="171.7" y="314.0" text-anchor="middle">3</text><text class="t-tick" x="214.8" y="314.0" text-anchor="middle">4</text><text class="t-tick" x="257.8" y="314.0" text-anchor="middle">5</text><text class="t-tick" x="300.9" y="314.0" text-anchor="middle">6</text><text class="t-tick" x="344.0" y="314.0" text-anchor="middle">7</text><text class="t-tick" x="387.1" y="314.0" text-anchor="middle">8</text><text class="t-tick" x="430.2" y="314.0" text-anchor="middle">9</text><text class="t-tick" x="473.2" y="314.0" text-anchor="middle">10</text><text class="t-tick" x="516.3" y="314.0" text-anchor="middle">11</text><text class="t-tick" x="559.4" y="314.0" text-anchor="middle">12</text><text class="t-tick" x="602.5" y="314.0" text-anchor="middle">13</text><line class="axis" x1="64" y1="294" x2="624" y2="294"/><text class="t-tick" x="344.0" y="338.0" text-anchor="middle">evaluated candidate (the first three are the seeds)</text><text class="t-tick" x="14.0" y="22.0" text-anchor="start">search accuracy (%)</text><g class="mark"><title>scripted: 000_zero_shot, 32.0%</title><circle class="s1" cx="85.5" cy="216.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 001_few_shot_8, 42.0%</title><circle class="s1" cx="128.6" cy="151.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 002_few_shot_all, 26.0%</title><circle class="s1" cx="171.7" cy="255.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 003_8_tfidf_examples, 54.0%</title><circle class="s1" cx="214.8" cy="73.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 004_8_random_examples_coverage, 34.0%</title><circle class="s1" cx="257.8" cy="203.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 005_8_tfidf_examples_contrastive, 54.0%</title><circle class="s1" cx="300.9" cy="73.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 006_8_tfidf_examples_verify, 56.0%</title><circle class="s1" cx="344.0" cy="60.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 007_8_tfidf_examples_contrastive_verify, 56.0%</title><circle class="s1" cx="387.1" cy="60.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 008_16_tfidf_examples_verify, 50.0%</title><circle class="s1" cx="430.2" cy="99.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 009_4_tfidf_examples_verify, 50.0%</title><circle class="s1" cx="473.2" cy="99.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 010_8_tfidf_examples_verify_careful_instruct, 56.0%</title><circle class="s1" cx="516.3" cy="60.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 011_8_first_examples_verify, 54.0%</title><circle class="s1" cx="559.4" cy="73.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>scripted: 012_60_tfidf_examples_verify, 58.0%</title><circle class="s1" cx="602.5" cy="47.0" r="4" fill-opacity="0.45"/></g><polyline class="l1" points="85.5,216.0 128.6,151.0 171.7,151.0 214.8,73.0 257.8,73.0 300.9,73.0 344.0,60.0 387.1,60.0 430.2,60.0 473.2,60.0 516.3,60.0 559.4,60.0 602.5,47.0"/><g class="mark"><title>local LLM: 000_zero_shot, 32.0%</title><circle class="s2" cx="85.5" cy="216.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>local LLM: 001_few_shot_8, 42.0%</title><circle class="s2" cx="128.6" cy="151.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>local LLM: 002_few_shot_all, 26.0%</title><circle class="s2" cx="171.7" cy="255.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>local LLM: 004_llm_t1_1, 48.0%</title><circle class="s2" cx="214.8" cy="112.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>local LLM: 005_llm_t2_0, 36.0%</title><circle class="s2" cx="257.8" cy="190.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>local LLM: 006_llm_t2_1, 48.0%</title><circle class="s2" cx="300.9" cy="112.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>local LLM: 010_llm_t4_1, 48.0%</title><circle class="s2" cx="344.0" cy="112.0" r="4" fill-opacity="0.45"/></g><g class="mark"><title>local LLM: 012_llm_t5_1, 48.0%</title><circle class="s2" cx="387.1" cy="112.0" r="4" fill-opacity="0.45"/></g><polyline class="l2" points="85.5,216.0 128.6,151.0 171.7,151.0 214.8,112.0 257.8,112.0 300.9,112.0 344.0,112.0 387.1,112.0"/><rect class="s1" x="638" y="42.0" width="10" height="10" rx="2"/><text class="t-note" x="654.0" y="51.0" text-anchor="start">scripted: best 58.0%</text><rect class="s2" x="638" y="107.0" width="10" height="10" rx="2"/><text class="t-note" x="654.0" y="116.0" text-anchor="start">local LLM: best 48.0%</text><text class="t-muted" x="638.0" y="288.0" text-anchor="start">dots: each candidate</text><text class="t-muted" x="638.0" y="306.0" text-anchor="start">line: best so far</text></svg><figcaption>Search accuracy of each candidate (dots) and the best so far (line), for the two proposers. The first three candidates are the same seeds in both runs. The scripted proposer climbs to 58.0%. The local LLM proposer stops at 48.0%.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 820 380" role="img" aria-label="Search accuracy against prompt size for every candidate, with the Pareto frontier"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="294.0" x2="664" y2="294.0"/><text class="t-tick" x="56.0" y="298.0" text-anchor="end">20</text><line class="grid" x1="64" y1="229.0" x2="664" y2="229.0"/><text class="t-tick" x="56.0" y="233.0" text-anchor="end">30</text><line class="grid" x1="64" y1="164.0" x2="664" y2="164.0"/><text class="t-tick" x="56.0" y="168.0" text-anchor="end">40</text><line class="grid" x1="64" y1="99.0" x2="664" y2="99.0"/><text class="t-tick" x="56.0" y="103.0" text-anchor="end">50</text><line class="grid" x1="64" y1="34.0" x2="664" y2="34.0"/><text class="t-tick" x="56.0" y="38.0" text-anchor="end">60</text><text class="t-tick" x="64.0" y="314.0" text-anchor="middle">0</text><text class="t-tick" x="149.7" y="314.0" text-anchor="middle">1,000</text><text class="t-tick" x="235.4" y="314.0" text-anchor="middle">2,000</text><text class="t-tick" x="321.1" y="314.0" text-anchor="middle">3,000</text><text class="t-tick" x="406.9" y="314.0" text-anchor="middle">4,000</text><text class="t-tick" x="492.6" y="314.0" text-anchor="middle">5,000</text><text class="t-tick" x="578.3" y="314.0" text-anchor="middle">6,000</text><text class="t-tick" x="664.0" y="314.0" text-anchor="middle">7,000</text><line class="axis" x1="64" y1="294" x2="664" y2="294"/><text class="t-tick" x="364.0" y="338.0" text-anchor="middle">prompt characters per message (lower is cheaper)</text><text class="t-tick" x="14.0" y="22.0" text-anchor="start">search accuracy (%)</text><polyline class="l2" points="98.5,216.0 161.6,216.0 161.6,151.0 164.9,151.0 164.9,73.0 164.9,73.0 164.9,73.0 262.7,73.0 262.7,60.0 262.7,60.0 262.7,60.0 660.2,60.0 660.2,47.0 664.0,47.0"/><g class="mark"><title>000_zero_shot: 32.0%, 402 characters</title><circle class="s2 ring" cx="98.5" cy="216.0" r="6"/></g><g class="mark"><title>001_few_shot_8: 42.0%, 1,139 characters</title><circle class="s2 ring" cx="161.6" cy="151.0" r="6"/></g><g class="mark"><title>002_few_shot_all: 26.0%, 5,803 characters</title><circle class="s1 ring" cx="561.4" cy="255.0" r="4.5"/></g><g class="mark"><title>003_8_tfidf_examples: 54.0%, 1,177 characters</title><circle class="s2 ring" cx="164.9" cy="73.0" r="6"/></g><g class="mark"><title>004_8_random_examples_coverage: 34.0%, 2,022 characters</title><circle class="s1 ring" cx="237.3" cy="203.0" r="4.5"/></g><g class="mark"><title>005_8_tfidf_examples_contrastive: 54.0%, 1,177 characters</title><circle class="s2 ring" cx="164.9" cy="73.0" r="6"/></g><g class="mark"><title>006_8_tfidf_examples_verify: 56.0%, 2,318 characters</title><circle class="s2 ring" cx="262.7" cy="60.0" r="6"/></g><g class="mark"><title>007_8_tfidf_examples_contrastive_verify: 56.0%, 2,318 characters</title><circle class="s2 ring" cx="262.7" cy="60.0" r="6"/></g><g class="mark"><title>008_16_tfidf_examples_verify: 50.0%, 3,093 characters</title><circle class="s1 ring" cx="329.1" cy="99.0" r="4.5"/></g><g class="mark"><title>009_4_tfidf_examples_verify: 50.0%, 1,923 characters</title><circle class="s1 ring" cx="228.8" cy="99.0" r="4.5"/></g><g class="mark"><title>010_8_tfidf_examples_verify_careful_instruct: 56.0%, 2,480 characters</title><circle class="s1 ring" cx="276.6" cy="60.0" r="4.5"/></g><g class="mark"><title>011_8_first_examples_verify: 54.0%, 2,342 characters</title><circle class="s1 ring" cx="264.7" cy="73.0" r="4.5"/></g><g class="mark"><title>012_60_tfidf_examples_verify: 58.0%, 6,956 characters</title><circle class="s2 ring" cx="660.2" cy="47.0" r="6"/></g><text class="t-tick" x="107.5" y="207.0" text-anchor="start">zero shot</text><text class="t-tick" x="170.6" y="142.0" text-anchor="start">few shot 8</text><text class="t-tick" x="570.4" y="246.0" text-anchor="start">few shot all</text><text class="t-tick" x="173.9" y="64.0" text-anchor="start">003 and 005</text><text class="t-tick" x="271.7" y="51.0" text-anchor="start">006 and 007</text><text class="t-tick" x="669.2" y="38.0" text-anchor="start">012</text></svg><figcaption>Each candidate of the scripted run as a dot: prompt size against search accuracy. The orange step line is the Pareto frontier. Moving right along it buys a few points of accuracy with a much longer prompt: from 1,177 characters at 54.0% to 6,956 characters at 58.0%.</figcaption></figure>

## The Pareto frontier {§3}

> [!PAPER] · §3
> [![Section 3: when multiple objectives are relevant, such as accuracy and context cost, candidates are evaluated under Pareto dominance and the resulting frontier is reported](/img/papers/meta-harness/p6-pareto.png)](/img/papers/meta-harness/p6-pareto.png)
>
> **What it says:** when there is more than one goal, such as accuracy and context cost, the paper evaluates candidates "under Pareto dominance" and reports "the resulting frontier".
>
> **What it means:**
>
> A longer prompt often gives a better answer, but it takes more work on every call. So "the best harness" has no single meaning. Compare 006 and 010: both score 56.0%, but 006 uses 2,318 characters and 010 uses 2,480. So nobody needs 010.
>
> The frontier is the list of candidates that are still worth a look. Algorithm 1 returns it, and the paper shows its frontier in Figure 3.

> [!DEFINITION] Pareto frontier
> Candidate A **dominates** B when A is at least as good on every goal and strictly better on one. The Pareto frontier is the set of candidates that no other candidate dominates. Here the goals are high accuracy and a short prompt.

`store.py` computes the frontier two ways. Method 1 follows the definition: compare each candidate with every other one. Method 2 sorts by prompt size, cheapest first, and keeps each candidate that beats the best accuracy so far:

```python
def pareto_front(points):
    """Method 1, from the definition. points: list of (accuracy, context). Higher accuracy and lower context are better.
    A point is on the frontier if no other point is at least as good on both and strictly better on one."""
    front = []
    for i, (a, c) in enumerate(points):
        dominated = any((a2 >= a and c2 <= c) and (a2 > a or c2 < c) for j, (a2, c2) in enumerate(points) if j != i)
        if not dominated:
            front.append(i)
    return front


def pareto_front_sweep(points):
    """Method 2, the usual fast way: sort by context (cheapest first), keep each point that beats the best accuracy so far."""
    order = sorted(range(len(points)), key=lambda i: (points[i][1], -points[i][0]))
    front, best = [], float('-inf')
    for i in order:
        if points[i][0] > best:
            front.append(i)
            best = points[i][0]
        elif front and points[i] == points[front[-1]]:      # an exact tie with a kept point: neither dominates
            front.append(i)
    return sorted(front)
```

The first version of the sweep had no tie rule, and the check caught it: the sweep dropped two candidates that the definition kept. Two candidates with exactly the same accuracy and the same prompt size do not dominate each other, so both belong on the frontier. After the fix, the two methods agree on the 13 candidates of our scripted run:

```text
== 6. The Pareto frontier two ways
13 candidates; by definition: [0, 1, 3, 5, 6, 7, 12]; by sort and sweep: [0, 1, 3, 5, 6, 7, 12]; same: True
  000_zero_shot                                 32.0%    402 chars
  001_few_shot_8                                42.0%   1139 chars
  003_8_tfidf_examples                          54.0%   1177 chars
  005_8_tfidf_examples_contrastive              54.0%   1177 chars
  006_8_tfidf_examples_verify                   56.0%   2318 chars
  007_8_tfidf_examples_contrastive_verify       56.0%   2318 chars
  012_60_tfidf_examples_verify                  58.0%   6956 chars
```

[![The terminal output of mh_part6.py: the six checks, from the task sizes to the Pareto frontier](/img/papers/meta-harness/part6_checks-run.png)](/img/papers/meta-harness/part6_checks-run.png)

## The test set, at last {§3}

> [!PAPER] · §3
> [![Section 3: the proposer never sees test-set results; its only feedback comes from the search set and from execution traces logged during those search runs](/img/papers/meta-harness/p6-never-sees.png)](/img/papers/meta-harness/p6-never-sees.png)
>
> **What it says:** "The proposer never sees test-set results". Its only feedback comes from the "search set" and from the traces of the search runs.
>
> **What it means:**
>
> A student who practises on last year's exam can learn the answers by heart instead of the subject. The only fair grade is a new exam. The search set is the practice exam, and the test set is the new one.
>
> In our package the rule is a matter of folders. Proposers read only `candidates/`. Test results go to `heldout/`, and `run.py` writes them only after the last iteration.

After the search, `run.py` scores every candidate of the scripted run on the 100 test messages:

```text
== test set (100 messages) for 13 candidates
  000_zero_shot                                search  32.0%  test  38.0%  gap  -6.0   (frontier)
  001_few_shot_8                               search  42.0%  test  42.0%  gap  +0.0   (frontier)
  002_few_shot_all                             search  26.0%  test  29.0%  gap  -3.0
  003_8_tfidf_examples                         search  54.0%  test  53.0%  gap  +1.0   (frontier)
  004_8_random_examples_coverage               search  34.0%  test  36.0%  gap  -2.0
  005_8_tfidf_examples_contrastive             search  54.0%  test  53.0%  gap  +1.0   (frontier)
  006_8_tfidf_examples_verify                  search  56.0%  test  55.0%  gap  +1.0   (frontier)
  007_8_tfidf_examples_contrastive_verify      search  56.0%  test  55.0%  gap  +1.0   (frontier)
  008_16_tfidf_examples_verify                 search  50.0%  test  52.0%  gap  -2.0
  009_4_tfidf_examples_verify                  search  50.0%  test  52.0%  gap  -2.0
  010_8_tfidf_examples_verify_careful_instruct search  56.0%  test  53.0%  gap  +3.0
  011_8_first_examples_verify                  search  54.0%  test  50.0%  gap  +4.0
  012_60_tfidf_examples_verify                 search  58.0%  test  50.0%  gap  +8.0   (frontier)
selected by search accuracy: 012_60_tfidf_examples_verify search 58.0% test 50.0%
total 35.2 min, 3000 task-model calls
```

The candidate with the best search score, 012, is not the best on the test set. It drops from 58.0% to 50.0%, a gap of 8 points. Candidate 006 scores 2 points lower on the search set, and it holds up: 56.0% on search, 55.0% on test.

Why? One step on our search set is one message, so 2 points are one message. The difference between 006 and 012 is one more right answer out of 50. With so few messages, a lucky candidate can rise to the top, and 012 looks like such a case.

We could see that 006 is better only after the test, so we may not choose it for that reason. The fix is not a cleverer proposer. It is a larger search set, or a rule that prefers the cheaper candidate when two scores are within noise.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_exam"></div><figcaption>The 13 candidates, sorted by score. Press "Test set" and watch them change places: the pink winner of the search falls from 58% to 50%, and the green one, 006, holds its level.</figcaption></figure>

> [!PAPER] · Figure 7
> [![Figure 7 of the paper: search-set accuracy against test accuracy for discovered strategies on LawBench, Symptom2Disease and USPTO, with the dashed diagonal y=x](/img/papers/meta-harness/p6-figure7.png)](/img/papers/meta-harness/p6-figure7.png)
>
> **What it says:** each pink dot is one discovered strategy, with its search accuracy across and its test accuracy up. "The dashed diagonal is y=x".
>
> **What it means:**
>
> A dot on the diagonal scores the same on both sets. A dot below it did better on the search set than on the test set: it fitted the practice exam. In the paper, the picture depends on the dataset. On LawBench a better search score mostly means a better test score. On USPTO, high search scores often come with much lower test scores.
>
> Our run gives the same kind of picture at a smaller scale. Most of our dots sit near the line. The best search candidate sits clearly below it.

<figure class="fig"><svg viewBox="0 0 820 410" role="img" aria-label="Search accuracy against test accuracy for every candidate of the scripted run"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="334.0" x2="444" y2="334.0"/><text class="t-tick" x="56.0" y="338.0" text-anchor="end">20</text><line class="grid" x1="64" y1="259.0" x2="444" y2="259.0"/><text class="t-tick" x="56.0" y="263.0" text-anchor="end">30</text><line class="grid" x1="64" y1="184.0" x2="444" y2="184.0"/><text class="t-tick" x="56.0" y="188.0" text-anchor="end">40</text><line class="grid" x1="64" y1="109.0" x2="444" y2="109.0"/><text class="t-tick" x="56.0" y="113.0" text-anchor="end">50</text><line class="grid" x1="64" y1="34.0" x2="444" y2="34.0"/><text class="t-tick" x="56.0" y="38.0" text-anchor="end">60</text><text class="t-tick" x="64.0" y="354.0" text-anchor="middle">20</text><text class="t-tick" x="159.0" y="354.0" text-anchor="middle">30</text><text class="t-tick" x="254.0" y="354.0" text-anchor="middle">40</text><text class="t-tick" x="349.0" y="354.0" text-anchor="middle">50</text><text class="t-tick" x="444.0" y="354.0" text-anchor="middle">60</text><line class="axis" x1="64" y1="334" x2="444" y2="334"/><text class="t-tick" x="254.0" y="378.0" text-anchor="middle">search accuracy (%)</text><text class="t-tick" x="14.0" y="22.0" text-anchor="start">test accuracy (%)</text><line class="base-line" x1="64.0" y1="334.0" x2="444.0" y2="34.0"/><text class="t-muted" x="440.0" y="68.0" text-anchor="start">y = x</text><g class="mark"><title>000_zero_shot: search 32.0%, test 38.0%</title><circle class="s3 ring" cx="178.0" cy="199.0" r="5.5"/></g><g class="mark"><title>001_few_shot_8: search 42.0%, test 42.0%</title><circle class="s3 ring" cx="273.0" cy="169.0" r="5.5"/></g><g class="mark"><title>002_few_shot_all: search 26.0%, test 29.0%</title><circle class="s3 ring" cx="121.0" cy="266.5" r="5.5"/></g><g class="mark"><title>003_8_tfidf_examples: search 54.0%, test 53.0%</title><circle class="s2 ring" cx="387.0" cy="86.5" r="5.5"/></g><g class="mark"><title>004_8_random_examples_coverage: search 34.0%, test 36.0%</title><circle class="s1 ring" cx="197.0" cy="214.0" r="5.5"/></g><g class="mark"><title>005_8_tfidf_examples_contrastive: search 54.0%, test 53.0%</title><circle class="s2 ring" cx="387.0" cy="86.5" r="5.5"/></g><g class="mark"><title>006_8_tfidf_examples_verify: search 56.0%, test 55.0%</title><circle class="s2 ring" cx="406.0" cy="71.5" r="5.5"/></g><g class="mark"><title>007_8_tfidf_examples_contrastive_verify: search 56.0%, test 55.0%</title><circle class="s2 ring" cx="406.0" cy="71.5" r="5.5"/></g><g class="mark"><title>008_16_tfidf_examples_verify: search 50.0%, test 52.0%</title><circle class="s1 ring" cx="349.0" cy="94.0" r="5.5"/></g><g class="mark"><title>009_4_tfidf_examples_verify: search 50.0%, test 52.0%</title><circle class="s1 ring" cx="349.0" cy="94.0" r="5.5"/></g><g class="mark"><title>010_8_tfidf_examples_verify_careful_instruct: search 56.0%, test 53.0%</title><circle class="s1 ring" cx="406.0" cy="86.5" r="5.5"/></g><g class="mark"><title>011_8_first_examples_verify: search 54.0%, test 50.0%</title><circle class="s1 ring" cx="387.0" cy="109.0" r="5.5"/></g><g class="mark"><title>012_60_tfidf_examples_verify: search 58.0%, test 50.0%</title><circle class="s2 ring" cx="425.0" cy="109.0" r="5.5"/></g><circle class="s3" cx="489" cy="54" r="5.5"/><text class="t-note" x="502.0" y="59.0" text-anchor="start">seed</text><circle class="s2" cx="489" cy="78" r="5.5"/><text class="t-note" x="502.0" y="83.0" text-anchor="start">proposed, on the search frontier</text><circle class="s1" cx="489" cy="102" r="5.5"/><text class="t-note" x="502.0" y="107.0" text-anchor="start">proposed, other</text><text class="t-muted" x="484.0" y="144.0" text-anchor="start">Above the line: better on the test set</text><text class="t-muted" x="484.0" y="162.0" text-anchor="start">than on the search set. Below: worse.</text></svg><figcaption>Search accuracy against test accuracy for all 13 candidates of the scripted run, drawn like the paper's Figure 7. The seeds (green) sit on or above the line. The candidate with the highest search score (orange, far right) sits 8 points below it.</figcaption></figure>

> [!TAKEAWAYS] Key takeaways
> - **Retrieval gives the largest jump:** 8 examples chosen by TF-IDF score 54.0%, and 8 random ones 42.0%.
> - **More context can hurt.** All 60 examples in one prompt score 26.0%, below zero-shot with 32.0%.
> - **The search winner was probably lucky.** It falls from 58.0% to 50.0% on the test set; candidate 006 goes from 56.0% to 55.0%.
> - **Traces explain silent edits.** Candidate 005 changed the code and not one prompt.
> - **A second method finds bugs.** Our fast Pareto code dropped ties until we compared it with the definition.

## Check yourself

<details><summary>Candidates 003 and 005 have the same score and the same prompt size. Why are both on the frontier?</summary>

To dominate, a candidate must be strictly better on one goal. Two equal candidates do not beat each other, and no other one beats them, so both stay.

</details>

<details><summary>The winner has one more right answer than the runner-up. How many points is that on the search set, and on the test set?</summary>

On 50 search messages one answer is 2 points. On 100 test messages it is 1 point. So a lead of 2 points here is the smallest lead possible.

</details>

**Try it yourself.** The error of a difference joins both errors: $$\sqrt{0.58 \times 0.42 / 50 + 0.50 \times 0.50 / 100}$$. Compute it. Is the fall of 8 points then a surprise? (Answer: it is 0.0859, or 8.6 points. So the fall is less than one standard error, and we had also picked the highest of 13.)

Next: can [a small language model](harness-a-small-model-as-proposer.md) write better harnesses than our rules?


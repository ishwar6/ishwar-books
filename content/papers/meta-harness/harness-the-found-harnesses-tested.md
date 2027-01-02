---
title: "The Found Harnesses on a Small Model"
description: "We run both discovered harnesses on 212 medical descriptions with a 1.5B model. They score about twice as high as zero-shot, but a vote with no model at all does at least as well, and the verification step does nothing."
part: 3.4
covers: "Our own run, compared with §4.1 and Table 9"
date: 2026-10-18
tags: [meta-harness, harness-engineering, text-classification, retrieval, llm, pareto]
---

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

<figure class="fig"><svg viewBox="0 0 610 564" role="img" aria-label="Test accuracy for each of the 22 diseases, zero-shot against label-primed query, sorted by the gain."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">test accuracy per disease (%)</text><rect class="s3" x="360" y="12" width="12" height="12" rx="2"/><text class="t-tick" x="378.0" y="22.0" text-anchor="start">zero-shot</text><rect class="s1" x="450" y="12" width="12" height="12" rx="2"/><text class="t-tick" x="468.0" y="22.0" text-anchor="start">label-primed query</text><line class="grid" x1="210.0" y1="38" x2="210.0" y2="538"/><text class="t-tick" x="210.0" y="554.0" text-anchor="middle">0</text><line class="grid" x1="390.0" y1="38" x2="390.0" y2="538"/><text class="t-tick" x="390.0" y="554.0" text-anchor="middle">50</text><line class="grid" x1="570.0" y1="38" x2="570.0" y2="538"/><text class="t-tick" x="570.0" y="554.0" text-anchor="middle">100</text><text class="t-tick" x="202.0" y="55.0" text-anchor="end">malaria</text><g class="mark"><title>malaria: zero-shot 0%, label-primed query 100%</title><rect class="s3" x="210" y="44.0" width="0.0" height="8" rx="2"/><rect class="s1" x="210" y="53.0" width="360.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="77.0" text-anchor="end">peptic ulcer disease</text><g class="mark"><title>peptic ulcer disease: zero-shot 0%, label-primed query 90%</title><rect class="s3" x="210" y="66.0" width="0.0" height="8" rx="2"/><rect class="s1" x="210" y="75.0" width="324.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="99.0" text-anchor="end">drug reaction</text><g class="mark"><title>drug reaction: zero-shot 0%, label-primed query 75%</title><rect class="s3" x="210" y="88.0" width="0.0" height="8" rx="2"/><rect class="s1" x="210" y="97.0" width="270.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="121.0" text-anchor="end">jaundice</text><g class="mark"><title>jaundice: zero-shot 14%, label-primed query 86%</title><rect class="s3" x="210" y="110.0" width="51.4" height="8" rx="2"/><rect class="s1" x="210" y="119.0" width="308.6" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="143.0" text-anchor="end">diabetes</text><g class="mark"><title>diabetes: zero-shot 20%, label-primed query 80%</title><rect class="s3" x="210" y="132.0" width="72.0" height="8" rx="2"/><rect class="s1" x="210" y="141.0" width="288.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="165.0" text-anchor="end">hypertension</text><g class="mark"><title>hypertension: zero-shot 0%, label-primed query 60%</title><rect class="s3" x="210" y="154.0" width="0.0" height="8" rx="2"/><rect class="s1" x="210" y="163.0" width="216.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="187.0" text-anchor="end">allergy</text><g class="mark"><title>allergy: zero-shot 30%, label-primed query 90%</title><rect class="s3" x="210" y="176.0" width="108.0" height="8" rx="2"/><rect class="s1" x="210" y="185.0" width="324.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="209.0" text-anchor="end">fungal infection</text><g class="mark"><title>fungal infection: zero-shot 0%, label-primed query 56%</title><rect class="s3" x="210" y="198.0" width="0.0" height="8" rx="2"/><rect class="s1" x="210" y="207.0" width="200.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="231.0" text-anchor="end">dengue</text><g class="mark"><title>dengue: zero-shot 0%, label-primed query 50%</title><rect class="s3" x="210" y="220.0" width="0.0" height="8" rx="2"/><rect class="s1" x="210" y="229.0" width="180.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="253.0" text-anchor="end">pneumonia</text><g class="mark"><title>pneumonia: zero-shot 50%, label-primed query 90%</title><rect class="s3" x="210" y="242.0" width="180.0" height="8" rx="2"/><rect class="s1" x="210" y="251.0" width="324.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="275.0" text-anchor="end">arthritis</text><g class="mark"><title>arthritis: zero-shot 60%, label-primed query 100%</title><rect class="s3" x="210" y="264.0" width="216.0" height="8" rx="2"/><rect class="s1" x="210" y="273.0" width="360.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="297.0" text-anchor="end">varicose veins</text><g class="mark"><title>varicose veins: zero-shot 60%, label-primed query 100%</title><rect class="s3" x="210" y="286.0" width="216.0" height="8" rx="2"/><rect class="s1" x="210" y="295.0" width="360.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="319.0" text-anchor="end">typhoid</text><g class="mark"><title>typhoid: zero-shot 11%, label-primed query 44%</title><rect class="s3" x="210" y="308.0" width="40.0" height="8" rx="2"/><rect class="s1" x="210" y="317.0" width="160.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="341.0" text-anchor="end">chicken pox</text><g class="mark"><title>chicken pox: zero-shot 20%, label-primed query 50%</title><rect class="s3" x="210" y="330.0" width="72.0" height="8" rx="2"/><rect class="s1" x="210" y="339.0" width="180.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="363.0" text-anchor="end">psoriasis</text><g class="mark"><title>psoriasis: zero-shot 80%, label-primed query 100%</title><rect class="s3" x="210" y="352.0" width="288.0" height="8" rx="2"/><rect class="s1" x="210" y="361.0" width="360.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="385.0" text-anchor="end">common cold</text><g class="mark"><title>common cold: zero-shot 60%, label-primed query 80%</title><rect class="s3" x="210" y="374.0" width="216.0" height="8" rx="2"/><rect class="s1" x="210" y="383.0" width="288.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="407.0" text-anchor="end">urinary tract infection</text><g class="mark"><title>urinary tract infection: zero-shot 67%, label-primed query 78%</title><rect class="s3" x="210" y="396.0" width="240.0" height="8" rx="2"/><rect class="s1" x="210" y="405.0" width="280.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="429.0" text-anchor="end">cervical spondylosis</text><g class="mark"><title>cervical spondylosis: zero-shot 70%, label-primed query 80%</title><rect class="s3" x="210" y="418.0" width="252.0" height="8" rx="2"/><rect class="s1" x="210" y="427.0" width="288.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="451.0" text-anchor="end">gastroesophageal reflux disease</text><g class="mark"><title>gastroesophageal reflux disease: zero-shot 80%, label-primed query 90%</title><rect class="s3" x="210" y="440.0" width="288.0" height="8" rx="2"/><rect class="s1" x="210" y="449.0" width="324.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="473.0" text-anchor="end">migraine</text><g class="mark"><title>migraine: zero-shot 80%, label-primed query 90%</title><rect class="s3" x="210" y="462.0" width="288.0" height="8" rx="2"/><rect class="s1" x="210" y="471.0" width="324.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="495.0" text-anchor="end">impetigo</text><g class="mark"><title>impetigo: zero-shot 80%, label-primed query 90%</title><rect class="s3" x="210" y="484.0" width="288.0" height="8" rx="2"/><rect class="s1" x="210" y="493.0" width="324.0" height="8" rx="2"/></g><text class="t-tick" x="202.0" y="517.0" text-anchor="end">bronchial asthma</text><g class="mark"><title>bronchial asthma: zero-shot 90%, label-primed query 70%</title><rect class="s3" x="210" y="506.0" width="324.0" height="8" rx="2"/><rect class="s1" x="210" y="515.0" width="252.0" height="8" rx="2"/></g></svg><figcaption>Test accuracy for each disease, zero-shot (grey) against label-primed query (teal), sorted by the gain. Our run, Qwen2.5-1.5B-Instruct, 212 test examples, about 10 per disease.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 680 380" role="img" aria-label="Our four harnesses on the Symptom2Disease test split: extra prompt characters on the x axis, test accuracy on the y axis. The dashed line joins the points on the Pareto frontier."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="326.0" x2="650" y2="326.0"/><text class="t-tick" x="56.0" y="330.0" text-anchor="end">30</text><line class="grid" x1="64" y1="275.7" x2="650" y2="275.7"/><text class="t-tick" x="56.0" y="279.7" text-anchor="end">40</text><line class="grid" x1="64" y1="225.3" x2="650" y2="225.3"/><text class="t-tick" x="56.0" y="229.3" text-anchor="end">50</text><line class="grid" x1="64" y1="175.0" x2="650" y2="175.0"/><text class="t-tick" x="56.0" y="179.0" text-anchor="end">60</text><line class="grid" x1="64" y1="124.7" x2="650" y2="124.7"/><text class="t-tick" x="56.0" y="128.7" text-anchor="end">70</text><line class="grid" x1="64" y1="74.3" x2="650" y2="74.3"/><text class="t-tick" x="56.0" y="78.3" text-anchor="end">80</text><line class="grid" x1="64" y1="24.0" x2="650" y2="24.0"/><text class="t-tick" x="56.0" y="28.0" text-anchor="end">90</text><text class="t-tick" x="64.0" y="346.0" text-anchor="middle">0</text><text class="t-tick" x="161.7" y="346.0" text-anchor="middle">1,000</text><text class="t-tick" x="259.3" y="346.0" text-anchor="middle">2,000</text><text class="t-tick" x="357.0" y="346.0" text-anchor="middle">3,000</text><text class="t-tick" x="454.7" y="346.0" text-anchor="middle">4,000</text><text class="t-tick" x="552.3" y="346.0" text-anchor="middle">5,000</text><text class="t-tick" x="650.0" y="346.0" text-anchor="middle">6,000</text><line class="axis" x1="64" y1="326" x2="650" y2="326"/><polyline class="l1" points="64.0,272.8 411.0,40.1" style="stroke-dasharray:6 4"/><g class="mark"><title>zero-shot: 0.0, 40.6</title><circle class="s1 ring" cx="64.0" cy="272.8" r="7"/></g><text class="t-note" x="76.0" y="262.8" text-anchor="start">zero-shot (40.6)</text><g class="mark"><title>few-shot (8): 1,336.0, 40.1</title><circle class="s3 ring" cx="194.5" cy="275.2" r="7"/></g><text class="t-note" x="204.5" y="297.2" text-anchor="start">few-shot (8) (40.1)</text><g class="mark"><title>draft-verification: 3,552.7, 86.8</title><circle class="s1 ring" cx="411.0" cy="40.1" r="7"/></g><text class="t-note" x="411.0" y="26.1" text-anchor="middle">draft-verification (86.8)</text><g class="mark"><title>label-primed query: 5,503.6, 79.7</title><circle class="s3 ring" cx="601.5" cy="75.8" r="7"/></g><text class="t-note" x="591.5" y="99.8" text-anchor="end">label-primed query (79.7)</text><text class="t-tick" x="357.0" y="368.0" text-anchor="middle">extra characters in the prompt, compared with zero-shot (average per test example)</text><text class="t-tick" x="14.0" y="16.0" text-anchor="start">test accuracy (%)</text></svg><figcaption>Our four model harnesses on the Symptom2Disease test split. Right means more extra prompt characters; up means higher test accuracy. The dashed line joins the Pareto frontier.</figcaption></figure>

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

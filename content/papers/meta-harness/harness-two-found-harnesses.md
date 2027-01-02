---
title: "Two Harnesses That the Search Found"
description: "One harness guesses first and then looks for evidence against its guess. The other shows every label and pairs of near twins. Both built in Python, with TF-IDF retrieval from scratch."
part: 3.3
covers: "§4.1, Appendix B.1, Figures 5 and 6"
date: 2026-10-18
tags: [meta-harness, harness-engineering, text-classification, retrieval, llm, pareto]
---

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


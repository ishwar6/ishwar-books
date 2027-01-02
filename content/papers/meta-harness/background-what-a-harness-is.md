---
title: "What a Harness Is"
label: "Background 1"
order: 1
description: "The code around a language model decides what it remembers, looks up and sees. Three small harnesses around one frozen model show how much that code can move a score."
covers: "Meta-Harness §2, §3; TF-IDF retrieval and few-shot prompts on Banking77"
date: 2026-10-18
tags: [meta-harness, harness, agents, react, prompt-optimization, dspy, history]
---

A bank gets this message: "How long will it take to activate my new card?" You ask a small language model what the customer wants. It invents a label that is not on your list. You may not change the model. What can you still change?

You can change the code around it: which examples it sees, what is kept from the last call, and when it is called again. The Meta-Harness paper calls that code the **harness**, and its method tries to write it automatically. This page asks what a harness is, and how much one can change a score. We build three and measure them.

## One model call

> [!DEFINITION] Language model (LLM)
> A neural network that reads a sequence of tokens and gives the probability of each possible next token. A **token** is a short piece of text, often a word or part of a word. A large language model (LLM) writes an answer by picking one token, adding it to the text, and repeating.

> [!DEFINITION] Prompt
> All the text that the model reads before it writes. It can hold instructions, examples, earlier messages and documents. The model combines it with what it learned in training. It knows nothing about earlier calls, private files or tool results, unless they are in the prompt.

One call to a model is one line of maths. The model $$M$$ reads a prompt and gives a probability for each possible answer $$y$$:

$$
y \sim p_M(\,\cdot \mid \text{prompt})
$$

Read it as "the answer $$y$$ is drawn from the model's distribution, given the prompt". The sign $$\sim$$ means "is a sample from". If you always take the most likely token, the call is deterministic: the same prompt gives the same answer.

> [!DEFINITION] Frozen model
> A model whose weights do not change. Meta-Harness keeps the model that does the task frozen. It changes only the code that decides what this model reads, and when.

Look at what this line does not contain. There is no memory of the last call, no list of examples, no search, no calculator. If you want any of them, you must write code that puts them into the prompt. That code is the harness.

## The harness: everything around the call {§3}

> [!PAPER] · §3
> [![The definition of a harness: a stateful program that wraps a language model and decides what context it sees at each step](/img/papers/meta-harness/pb-harness-def.png)](/img/papers/meta-harness/pb-harness-def.png)
>
> **What it says:** "A harness is a stateful program that wraps a language model and determines what context the model sees at each step." In each rollout, "the harness constructs prompts for M, the model responds, and the harness updates its state after each interaction."
>
> **What it means:**
>
> Think of a lawyer and a very good expert witness. The witness knows a lot, but answers only the questions asked, with the papers put in front of them. The lawyer chooses the questions, the order and the papers. Two lawyers with the same witness can win or lose the same case. The model is the witness; the harness is the lawyer.
>
> "Stateful" is the key word. The harness keeps something between calls: past examples, notes, the history of an agent's actions. "What context the model sees" is the harness's only output to the model. So the harness never changes the model. It changes the model's view of the world.
>
> The paper's other words name the parts. A **rollout** is one full run of the harness on one task, from the input to the final answer, with every model call in between. The harness builds a prompt, the model answers, the harness updates its state, and this can repeat many times.

> [!DEFINITION] Context
> The prompt at one step, seen as a limited space. The model's **context window** is the largest number of tokens it can read at once. Everything a harness wants the model to know must fit in this window.

We can write the paper's sentence as three lines. The harness has a state $$s_t$$ at step $$t$$, for example a list of stored examples. For a task input $$x$$:

$$
\text{prompt}_t = \text{build}(x, s_t), \qquad
y_t \sim p_M(\,\cdot \mid \text{prompt}_t), \qquad
s_{t+1} = \text{update}(s_t, x, y_t)
$$

The model appears in the middle line only, and it is the same in every harness. The functions $$\text{build}$$ and $$\text{update}$$ are the harness. The small $$t$$ counts the steps. The last line moves the time forward: the new state $$s_{t+1}$$ is made from the old state, the input and the answer.

A tiny example. An agent must answer "What is 3 times 47.85?" with a calculator. At step 1 the state is an empty list, so the prompt is only the question. The model asks for the calculator. The update runs it and stores the result, 143.55, so $$s_2$$ holds one line. At step 2 the question is the same, but the prompt now shows that line too, and the model can answer.

In a stream of labelled examples, a new text $$x_t$$ and its true label arrive at each step. Then the update stores this pair, and a later question can use it.

A harness that answers in one call has one step. An agent that uses tools runs many steps on one task.

<figure class="fig"><svg viewBox="0 0 790 400" role="img" aria-label="Top: one model call, a prompt in and an answer out. Bottom: a harness wraps the same model. It keeps memory, retrieves examples, builds the prompt, calls the model, and updates its state or calls a tool."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">One model call</text><rect class="box-1" x="20.0" y="60.0" width="110.0" height="36.0" rx="6"/><text class="t-note" x="75.0" y="82.5" text-anchor="middle">prompt</text><rect class="box-2" x="170.0" y="60.0" width="110.0" height="36.0" rx="6"/><text class="t-note" x="225.0" y="82.5" text-anchor="middle">model</text><rect class="box-1" x="320.0" y="60.0" width="110.0" height="36.0" rx="6"/><text class="t-note" x="375.0" y="82.5" text-anchor="middle">answer</text><line class="edge" x1="132.0" y1="78.0" x2="168.0" y2="78.0" marker-end="url(#ah)"/><line class="edge" x1="282.0" y1="78.0" x2="318.0" y2="78.0" marker-end="url(#ah)"/><text class="t-muted" x="20.0" y="124.0" text-anchor="start">You write the prompt. The model writes the answer. Nothing is kept.</text><text class="t-title" x="20.0" y="166.0" text-anchor="start">A harness: the program around the call</text><rect class="box" x="14.0" y="182.0" width="760.0" height="210.0" rx="14"/><rect class="box-1" x="36.0" y="208.0" width="120.0" height="34.0" rx="6"/><text class="t-note" x="96.0" y="229.5" text-anchor="middle">task input x</text><rect class="box-1" x="36.0" y="280.0" width="120.0" height="34.0" rx="6"/><text class="t-note" x="96.0" y="301.5" text-anchor="middle">memory</text><rect class="box-1" x="36.0" y="336.0" width="120.0" height="34.0" rx="6"/><text class="t-note" x="96.0" y="357.5" text-anchor="middle">tools</text><rect class="box-on" x="206.0" y="244.0" width="150.0" height="34.0" rx="6"/><text class="t-note" x="281.0" y="265.5" text-anchor="middle">retrieve + choose</text><rect class="box-on" x="396.0" y="244.0" width="130.0" height="34.0" rx="6"/><text class="t-note" x="461.0" y="265.5" text-anchor="middle">build prompt</text><rect class="box-2" x="566.0" y="244.0" width="90.0" height="34.0" rx="6"/><text class="t-note" x="611.0" y="265.5" text-anchor="middle">model</text><rect class="box-1" x="680.0" y="244.0" width="80.0" height="34.0" rx="6"/><text class="t-note" x="720.0" y="265.5" text-anchor="middle">output</text><line class="edge" x1="158.0" y1="225.0" x2="204.0" y2="255.0" marker-end="url(#ah)"/><line class="edge" x1="158.0" y1="297.0" x2="204.0" y2="266.0" marker-end="url(#ah)"/><line class="edge" x1="358.0" y1="261.0" x2="394.0" y2="261.0" marker-end="url(#ah)"/><line class="edge" x1="528.0" y1="261.0" x2="564.0" y2="261.0" marker-end="url(#ah)"/><line class="edge" x1="658.0" y1="261.0" x2="678.0" y2="261.0" marker-end="url(#ah)"/><path class="edge" d="M720,280 V365 H158" marker-end="url(#ah)" fill="none"/><text class="t-muted" x="440.0" y="358.0" text-anchor="middle">update memory, or call a tool and loop again</text><text class="t-tick" x="206.0" y="218.0" text-anchor="start">the harness decides what the model sees</text></svg><figcaption>Top: one model call. Bottom: a harness wraps the same model. It keeps a memory, retrieves examples, builds the prompt, calls the model, and then updates its memory or calls a tool and loops again.</figcaption></figure>

> [!PAPER] · §2
> [![Related work on external memory: a model can access large sources adaptively, through retrieval-augmented generation or memory-based agents](/img/papers/meta-harness/pb-memory.png)](/img/papers/meta-harness/pb-memory.png)
>
> **What it says:** Earlier work treats large knowledge sources "as external resources that a language model accesses adaptively, rather than consuming them in a single pass", for example "retrieval-augmented generation" and "memory-based agents".
>
> **What it means:**
>
> A context window is like a small desk. A library does not fit on it. So you keep the library on shelves, and you bring only the right books to the desk for each question. That is **retrieval**: the harness searches a large store and puts only the best pieces into the prompt.
>
> "Adaptively" means that the choice depends on the question. A fixed prompt gives every question the same examples. A retrieval harness gives each question its own. The paper uses this same idea one level higher. Its proposer agent searches a large store of old harnesses and their logs, and reads only the files that it needs.

> [!DEFINITION] Retrieval-augmented generation (RAG)
> A harness that first searches a store of documents for the pieces most similar to the question. It puts them into the prompt before the model answers. The model does not change; its prompt gets better evidence.

## A harness in code: three ways to fill the prompt

Now we build three harnesses around one frozen model and measure them. The task is **intent classification**: read a customer's message to a bank and name what the customer wants. We use six card intents from **Banking77**, a public dataset of real bank questions with 77 intents. The six are `activate_my_card`, `card_arrival`, `card_delivery_estimate`, `card_not_working`, `declined_card_payment` and `lost_or_stolen_card`. The Meta-Harness paper uses the full Banking77 as one of its [nine unseen test tasks](part-3-text-classification.md).

> [!DEFINITION] Zero-shot and few-shot
> A **zero-shot** prompt gives the model only the instruction and the question. A **few-shot** prompt also shows some solved examples, so the model can copy the pattern. The examples sit in the prompt; the model's weights do not change.

The three harnesses differ only in which solved examples they put in the prompt:

1. **Zero-shot:** the list of six labels, then the question. No examples.
2. **Few-shot:** the same, plus one fixed example question for each label. Every question gets the same six examples.
3. **Retrieval:** the same, plus the six training questions that are most similar to this question. Each question gets its own six examples.

The memory is the 771 labelled training questions of these six intents. The test set is 60 other questions, 10 for each intent.

**How "most similar" is measured.** We use **TF-IDF**, a simple way to compare texts by their words. Each text becomes a vector with one number per word. A word gets a large number when it occurs in this text but in few other texts.

> [!DEFINITION] TF-IDF
> Term frequency times inverse document frequency. The term frequency is how many times a word occurs in a text. The inverse document frequency is large for rare words and small for common words. Their product gives each word a weight, so "activate" counts for more than "my".

$$
\text{idf}(w) = \ln\frac{1 + n}{1 + \text{df}(w)} + 1, \qquad
v_w = \text{count}(w) \cdot \text{idf}(w), \qquad
\text{sim}(a, b) = \frac{v_a \cdot v_b}{\lVert v_a \rVert \, \lVert v_b \rVert}
$$

Read it from the left. $$n$$ is the number of texts in the memory, and $$\text{df}(w)$$ is how many of them contain the word $$w$$. The weight $$v_w$$ is the count of $$w$$ in one text times its idf. All weights of one text, in a fixed order of the words, form a list. Such a list is a **vector**.

To compare two texts, multiply the weights of each word and add the products. Then divide by the lengths of both vectors, so that a long text gets no advantage. This is the **cosine** of the angle between them: 1 for the same direction, 0 for no shared words.

Why this shape? A word that is in every text tells you nothing, so its weight should be small. A word in few texts should count more, so $$\text{df}(w)$$ stands under the line. The logarithm keeps very rare words from ruling the whole sum. The two 1s in the fraction avoid a division by zero. The last $$+1$$ keeps a small weight for a word that occurs in every text.

A tiny example. Take a memory of $$n = 3$$ texts, where "card" occurs in all 3 and "activate" in only 1. Then $$\text{idf}(\text{card}) = \ln(4/4) + 1 = 1$$, and $$\text{idf}(\text{activate}) = \ln(4/2) + 1 = 1.693$$. So "activate" weighs 1.693 and "card" weighs 1.

Now compare the texts "activate card" and "card". Their vectors are $$(1.693, 1)$$ and $$(0, 1)$$. The dot product is $$1.693 \times 0 + 1 \times 1 = 1$$. The lengths are $$\sqrt{1.693^2 + 1^2} = 1.966$$ and 1. The similarity is $$1 / 1.966 = 0.509$$. The texts share a word, but the missing "activate" costs them half.

Our **Method 1** is TF-IDF from scratch, in about twenty lines of Python:

```python
def tokens(text):
    """Lower-case words of 2+ letters or digits: the same rule as scikit-learn's default token_pattern."""
    return re.findall(r'(?u)\b\w\w+\b', text.lower())


class TfidfMemory:
    """Method 1: TF-IDF from scratch. idf(w) = ln((1 + n) / (1 + df(w))) + 1, then each vector is scaled to length 1."""
    def __init__(self, texts):
        self.n = len(texts)
        df = Counter(w for t in texts for w in set(tokens(t)))          # in how many questions each word appears
        self.idf = {w: math.log((1 + self.n) / (1 + d)) + 1 for w, d in df.items()}
        self.vecs = [self.vec(t) for t in texts]                        # one sparse vector (a dict) per question

    def vec(self, text):
        tf = Counter(w for w in tokens(text) if w in self.idf)          # raw counts; unknown words are dropped
        v = {w: c * self.idf[w] for w, c in tf.items()}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    def scores(self, query):
        q = self.vec(query)                                             # cosine = dot product of unit vectors
        return [sum(q[w] * d.get(w, 0.0) for w in q) for d in self.vecs]

    def top(self, query, k):
        s = self.scores(query)
        return sorted(range(self.n), key=lambda i: -s[i])[:k]
```

Each vector is a Python dictionary from word to weight, because most words do not occur in a given text. We divide each vector by its length once, so later the cosine is only a dot product. **Method 2** is scikit-learn's `TfidfVectorizer`, which uses the same formula by default. We compare the two on every pair of test question and memory question:

```python
from sklearn.feature_extraction.text import TfidfVectorizer          # Method 2: the library
mem_texts = [t for t, _ in train]
ours = TfidfMemory(mem_texts)
lib = TfidfVectorizer().fit(mem_texts)
M = lib.transform(mem_texts)
max_diff, same_top = 0.0, 0
for q, _ in test:
    s1 = torch.tensor(ours.scores(q))
    s2 = torch.tensor((M @ lib.transform([q]).T).toarray().ravel())
    max_diff = max(max_diff, (s1 - s2).abs().max().item())
    same_top += sorted(range(len(s1)), key=lambda i: -s1[i])[:K] == sorted(range(len(s2)), key=lambda i: -s2[i])[:K]
```

```text
== 2. TF-IDF retrieval: our code against scikit-learn TfidfVectorizer
  vocabulary: ours 563 words, sklearn 563 words
  max |ours - sklearn| over 60 x 771 cosine scores: 3.0e-08
  same top-6 list for 60 of 60 test questions
  nearest to 'Could you please activate my card':
    0.753  'Could you please tell me how to activate my new card?' -> activate_my_card
    0.600  'Could you please freeze my card immediately?' -> lost_or_stolen_card
    0.585  "Could you please tell me why my card payment didn't work?" -> declined_card_payment
```

The two methods agree. Both find 563 different words, and the largest difference among 46,260 scores is $$3 \times 10^{-8}$$. That is the rounding of 32-bit numbers in our comparison, not a difference in the method. For all 60 questions, both pick the same six neighbours.

Look at the three neighbours of "Could you please activate my card". The first is right. The second and third share the words "could you please" and "card", but they have other intents. TF-IDF compares words, not meaning. So retrieval helps, but it also brings in near misses, and the model must still decide.

**Assembling the prompt.** The harness now writes the prompt. The chat model expects a fixed format with special markers for the system, the user and the assistant. Method 1 writes that format by hand; Method 2 lets the tokenizer's own chat template write it.

```python
def user_text(query, examples):
    """The harness decides what the model sees: the label list, some examples, then the question."""
    parts = [LABELS]
    if examples:
        parts.append('Examples:\n' + '\n'.join(f'Question: {t}\nLabel: {lab}' for t, lab in examples))
    parts.append(f'Question: {query}\nLabel:')
    return '\n\n'.join(parts)


def chat_string(system, user):
    """Method 1: the Qwen2.5 chat format written by hand."""
    return (f'<|im_start|>system\n{system}<|im_end|>\n'
            f'<|im_start|>user\n{user}<|im_end|>\n'
            f'<|im_start|>assistant\n')


HARNESSES = {
    'zero-shot': lambda q: [],
    'few-shot': lambda q: FEWSHOT,
    'retrieval': lambda q: [train[i] for i in ours.top(q, K)][::-1],   # the most similar question goes last
}
```

```text
== 3. Prompt assembly: our chat string against tokenizer.apply_chat_template
  identical strings: True   (179 tokens)
```

The strings are identical, character for character. So the "chat format" is not magic: it is a template of plain text with markers. Note the three harnesses in the dictionary. Each one is a single small function that returns the examples for a question. Everything else, the model included, is shared.

**The result.** We run each harness on the 60 test questions with two sizes of Qwen2.5, on the laptop's GPU. They have about 0.5 and 1.5 billion weights. **Greedy decoding** always takes the most likely next token. An answer without an allowed label is `invalid` and counts as wrong.

```text
== 4. Three harnesses around the same frozen model (greedy decoding, mps)
  Qwen2.5-0.5B-Instruct  zero-shot  accuracy 25/60 =  41.7%   invalid  3   prompt tokens    74   46.2 s
  Qwen2.5-0.5B-Instruct  few-shot   accuracy 31/60 =  51.7%   invalid  3   prompt tokens   190   41.0 s
  Qwen2.5-0.5B-Instruct  retrieval  accuracy 50/60 =  83.3%   invalid  1   prompt tokens   192   38.3 s
  Qwen2.5-1.5B-Instruct  zero-shot  accuracy 44/60 =  73.3%   invalid  1   prompt tokens    74   43.9 s
  Qwen2.5-1.5B-Instruct  few-shot   accuracy 45/60 =  75.0%   invalid  0   prompt tokens   190   46.4 s
  Qwen2.5-1.5B-Instruct  retrieval  accuracy 47/60 =  78.3%   invalid  0   prompt tokens   192   47.8 s
```

<figure class="fig"><svg viewBox="0 0 760 290" role="img" aria-label="Accuracy of three harnesses around the same frozen model, on 60 Banking77 questions of six card intents. Qwen2.5-0.5B goes from 41.7 to 83.3 percent; Qwen2.5-1.5B from 73.3 to 78.3 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="30.0" text-anchor="start">Qwen2.5-0.5B</text><text class="t-tick" x="122.0" y="58.0" text-anchor="end">zero-shot</text><g class="mark"><title>zero-shot: 41.7%</title><rect class="s1" x="130.0" y="43.0" width="175.0" height="20.0" rx="3"/></g><text class="t-val" x="311.0" y="58.0" text-anchor="start">41.7%</text><text class="t-tick" x="122.0" y="86.0" text-anchor="end">few-shot</text><g class="mark"><title>few-shot: 51.7%</title><rect class="s1" x="130.0" y="71.0" width="217.0" height="20.0" rx="3"/></g><text class="t-val" x="353.0" y="86.0" text-anchor="start">51.7%</text><text class="t-tick" x="122.0" y="114.0" text-anchor="end">retrieval</text><g class="mark"><title>retrieval: 83.3%</title><rect class="s1" x="130.0" y="99.0" width="350.0" height="20.0" rx="3"/></g><text class="t-val" x="486.0" y="114.0" text-anchor="start">83.3%</text><text class="t-muted" x="650.0" y="58.0" text-anchor="start">74 tokens</text><text class="t-muted" x="650.0" y="86.0" text-anchor="start">190 tokens</text><text class="t-muted" x="650.0" y="114.0" text-anchor="start">192 tokens</text><text class="t-title" x="20.0" y="150.0" text-anchor="start">Qwen2.5-1.5B</text><text class="t-tick" x="122.0" y="178.0" text-anchor="end">zero-shot</text><g class="mark"><title>zero-shot: 73.3%</title><rect class="s2" x="130.0" y="163.0" width="308.0" height="20.0" rx="3"/></g><text class="t-val" x="444.0" y="178.0" text-anchor="start">73.3%</text><text class="t-tick" x="122.0" y="206.0" text-anchor="end">few-shot</text><g class="mark"><title>few-shot: 75.0%</title><rect class="s2" x="130.0" y="191.0" width="315.0" height="20.0" rx="3"/></g><text class="t-val" x="451.0" y="206.0" text-anchor="start">75.0%</text><text class="t-tick" x="122.0" y="234.0" text-anchor="end">retrieval</text><g class="mark"><title>retrieval: 78.3%</title><rect class="s2" x="130.0" y="219.0" width="329.0" height="20.0" rx="3"/></g><text class="t-val" x="465.0" y="234.0" text-anchor="start">78.3%</text><text class="t-muted" x="650.0" y="178.0" text-anchor="start">74 tokens</text><text class="t-muted" x="650.0" y="206.0" text-anchor="start">190 tokens</text><text class="t-muted" x="650.0" y="234.0" text-anchor="start">192 tokens</text><text class="t-tick" x="650.0" y="22.0" text-anchor="start">prompt length</text></svg><figcaption>Accuracy of three harnesses around the same frozen model on 60 Banking77 questions of six card intents. The prompt lengths are on the right. Only the examples in the prompt change.</figcaption></figure>

Read the 0.5B model's rows first. With the same weights, accuracy goes from 41.7% (zero-shot) to 51.7% (fixed examples) to 83.3% (retrieved examples). The retrieval prompt is only 2 tokens longer than the few-shot prompt on average. So the gain does not come from a longer prompt; the choice of the examples matters.

The 1.5B model gains less, from 73.3% to 78.3%. It starts higher, so there is less to gain. This test does not show why. On these 60 questions the small model with a good harness beats the larger model with any of our harnesses. With only 60 questions, one question is 1.7 points, so the gap between 83.3% and 78.3% is three questions. Do not read more into it than that.

Which questions change? The script compares zero-shot and retrieval on the 1.5B model, question by question:

```text
== 4b. Which questions change between zero-shot and retrieval (Qwen2.5-1.5B-Instruct)
  wrong -> right: 8   right -> wrong: 5
  'Do you know if there is a tracking number for the new card you sent me?'  (gold card_arrival)
     zero-shot said card_delivery_estimate; retrieval said card_arrival
     labels of the 6 retrieved questions: ['card_arrival', 'card_arrival', 'card_arrival', 'card_arrival', 'card_arrival', 'card_arrival']
  'still waiting on that card'  (gold card_arrival)
     zero-shot said card_delivery_estimate; retrieval said card_arrival
     labels of the 6 retrieved questions: ['card_arrival', 'card_arrival', 'card_arrival', 'card_arrival', 'card_arrival', 'card_arrival']
```

The net gain is three questions, 47 against 44, but the change is larger: retrieval fixes 8 questions and breaks 5 others. In both examples, the zero-shot model confused "card_arrival" (where is my card?) with "card_delivery_estimate" (how long does delivery take?). Six retrieved neighbours, all labelled card_arrival, settled it.

This is what a **trace** gives you. A score says "78.3%". A trace says which questions moved and what the model wrote. Our small file keeps the question, both labels, the raw answer and the length of the prompt. The paper keeps the full prompts too, so its traces also show which examples the model saw. That is the information a person, or an agent, needs to improve a harness.

> [!DEFINITION] Trace
> The full record of one rollout: every prompt that the harness built, every model output, every tool call and its result, and the final score. Our script writes one line of JSON per question to `results/partb_traces.jsonl`. The paper calls these **execution traces**.

What our run cannot show: the paper's text classifier is GPT-OSS-120B, about 80 times larger than our 1.5B model. Its tasks have up to 215 labels. Our six labels and 60 questions only show the mechanism: the same frozen model, a different harness, a different score.

> [!TAKEAWAYS] Key takeaways
> - **A model call is one line:** $$y \sim p_M(\cdot \mid \text{prompt})$$. Memory, retrieval, examples, tools and loops are all harness.
> - **The paper's definition:** a harness is "a stateful program that wraps a language model and determines what context the model sees at each step". The model stays frozen.
> - **The harness alone moves the score.** With the same Qwen2.5-0.5B weights, our test went from 41.7% (zero-shot) to 51.7% (fixed examples) to 83.3% (retrieved examples).
> - **The right context matters more than more context.** The retrieval prompt was only 2 tokens longer than the few-shot prompt.
> - **A trace says what a score cannot:** which questions moved, and what the model saw.

## Check yourself

<details><summary>A harness gives every question the same six examples. Is it stateful? And what does retrieval change?</summary>

Its examples never change, so it has nothing useful to update. Retrieval picks other examples for each question. Our retrieval memory is fixed too; it becomes a changing state only when the harness adds new pairs to it.

</details>

<details><summary>Retrieval fixed 8 questions on the 1.5B model. Why did the score rise by only 3?</summary>

It also broke 5 questions that were right before. The net change is $$8 - 5 = 3$$, from 44 to 47 of 60.

</details>

**Try it yourself.** Take a memory of 3 texts in which "freeze" occurs in 2. What is its idf? (Answer: $$\ln(4/3) + 1 = 1.288$$, between "card" with 1 and "activate" with 1.693.)

Next: what happens when the model may [ask for a tool and be called again](harness-the-agent-loop.md)?


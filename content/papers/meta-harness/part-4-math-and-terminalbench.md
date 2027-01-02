---
title: "Math: Which Solved Problems Should the Model See?"
description: "Meta-Harness searches for a way to look up solved problems before a model attacks an olympiad problem. The corpus, how it was cleaned, the rules of the test, and what Table 6 shows."
part: 4.1
covers: "§4.2, Tables 6, 10 and 11, Appendix C.2"
date: 2026-10-18
tags: [meta-harness, retrieval, bm25, agents, terminal-bench]
---

A student meets a hard olympiad problem. Next to them is a shelf with half a million solved problems. Three of these may lie on the desk. Which three?

A wrong choice costs attention and helps nobody. The same is true for a language model. The code that chooses is its **harness**, the program around the model that decides what it sees. In §4.2 of the paper, Meta-Harness searches for that code. This page asks how the test was made fair, and whether the found choice really helps.

## Why look up solved problems for olympiad math {§4.2}

> [!PAPER] · §4.2
> [![The first lines of Section 4.2, with augmenting the model with the ability to retrieve examples from a large corpus and reusable proof patterns highlighted](/img/papers/meta-harness/p4-why-retrieval-1.png)](/img/papers/meta-harness/p4-why-retrieval-1.png)
> [![The next lines on the following page, with naive retrieval rarely surfaces the right traces in the right form, discovering the right retrieval policy, and allow the retrieval behavior itself to emerge from search highlighted](/img/papers/meta-harness/p4-why-retrieval-2.png)](/img/papers/meta-harness/p4-why-retrieval-2.png)
>
> **What it says:** the authors augment the model "with the ability to retrieve examples from a large corpus". Solutions often share "reusable proof patterns". But "naive retrieval rarely surfaces the right traces in the right form", so success depends on "discovering the right retrieval policy". They let that policy "emerge from search".
>
> **What it means:**
>
> A student who prepares for a math olympiad does not only learn facts. They solve hundreds of old problems, and they see the same tricks again and again. Count the complement. Look at the problem modulo 3. Draw the circle through three points. When a new problem looks like an old one, the old solution shows the way.
>
> The idea here is to give a model the same help. Before the model sees a new problem, a program searches a large collection of solved problems and puts a few of them into the prompt. The model can then copy a method, not an answer.
>
> The authors admit that this has rarely worked for hard math. A search that matches words can bring back a problem that looks similar but needs a different idea. Too many examples can also bury the real question. So the hard part is the **policy**: which problems to fetch, how many, and in what order. The paper does not design that policy by hand. It lets Meta-Harness write it.

> [!DEFINITION] Retrieval and corpus
> **Retrieval** means finding the items in a large collection that best match a query, the way a search engine finds web pages. The collection is the **corpus**. Here the query is a new math problem, and the corpus holds solved problems with their solutions.

> [!DEFINITION] Retrieval policy
> The rules a program follows to retrieve: which search method, how many results, how to sort them, and which ones to drop. In this section, the retrieval policy is the harness that Meta-Harness searches over.

## The corpus, and how it was cleaned {§4.2, Appendix C.2}

> [!PAPER] · §4.2
> [![The paragraph on the corpus, with 500,000 solved problems from eight open-source datasets and deduplicated and decontaminated highlighted](/img/papers/meta-harness/p4-corpus.png)](/img/papers/meta-harness/p4-corpus.png)
>
> **What it says:** the corpus "contains ≥500,000 solved problems from eight open-source datasets". The authors "deduplicated and decontaminated" it against the test problems and the search set, checked for exact prefix matches, and looked at the top BM25 results for held-out problems by hand.
>
> **What it means:**
>
> A corpus of solved problems has a trap. If a test problem, or a close copy of it, sits in the corpus, retrieval hands the model the answer. The score then measures copying, not reasoning. So the authors remove every corpus problem that matches a test problem, and every problem that is a repeat of another.
>
> They also open the search results and read them. That step can catch what a filter misses, such as the same problem with new numbers.

> [!DEFINITION] Deduplication and decontamination
> **Deduplication** removes repeated items from a collection. **Decontamination** removes items from the training or retrieval data that also occur in the test data. Without it, a test score can be high only because the answers leaked in.

> [!PAPER] · Table 10
> [![Table 10 of the paper: OpenMathReasoning 281,743 problems, DeepMath-103K 103,021, NuminaMath-1.5 129,520, PolyMath 11,083, Omni-MATH 4,289, FineProofs-SFT 4,275, AIME 1983 to 2024 933, Putnam-AXIOM 492, total 535,356, with 22 percent proof problems](/img/papers/meta-harness/p4-table10.png)](/img/papers/meta-harness/p4-table10.png)
>
> **What it says:** "Datasets in the math retrieval corpus (535K problems total)". The table gives the problem count, the median solution length and the share of proof problems for each of the eight sources.
>
> **What it means:**
>
> Two sources make up most of the corpus: OpenMathReasoning (281,743 problems) and NuminaMath-1.5 (129,520). Two small sources are contest sets: 933 old AIME problems and 492 Putnam problems.
>
> The "Proof" column matters. A proof problem asks "show that ...", and its solution is an argument, not a number. In total 22% of the corpus are proof problems. Solutions from OpenMathReasoning and DeepMath are cut at 5,000 characters. A second cut, at 3,000 characters, sets the size of each example in the prompt.

> [!PAPER] · Appendix C.2
> [![Appendix C.2 of the paper, with exact prefix matching followed by fuzzy Jaccard similarity threshold 0.8, truncated again to 3,000 characters, and difficulty greater than 6 highlighted](/img/papers/meta-harness/p4-c2.png)](/img/papers/meta-harness/p4-c2.png)
>
> **What it says:** the corpus was decontaminated "using exact prefix matching followed by fuzzy Jaccard similarity (threshold 0.8)". At run time the harness keeps solutions shorter than 4,000 characters, and inserts each one "truncated again to 3,000 characters". The geometry route has its own index of NuminaMath problems "with difficulty greater than 6".
>
> **What it means:**
>
> Two tests decide if a corpus problem is too close to a test problem. The first is exact: do the two texts start with the same characters? The second is fuzzy: do the two problems use almost the same set of words? The fuzzy test is the **Jaccard similarity** of the two word sets, and 0.8 is the cut-off.
>
> The last sentence is a detail that matters for [the found harness](harness-the-discovered-retriever.md). It keeps a second, small index with only hard geometry problems. One route of the discovered harness always takes one example from it.

> [!DEFINITION] Jaccard similarity
> For two sets $$A$$ and $$B$$, the size of what they share divided by the size of everything in either: $$J(A, B) = |A \cap B| \, / \, |A \cup B|$$. Two identical sets give 1. Two sets with nothing in common give 0.

Here is the Jaccard test on a tiny pair. "find x if 2x = 10" has the word set {find, x, if, 2x, 10}. "find x if 2x = 12" has {find, x, if, 2x, 12}. They share 4 words, and together they have 6, so $$J = 4/6 = 0.67$$.

That is below 0.8, so the filter keeps the second problem. A short problem with one new number can pass the filter. A check by hand, as the authors also did, can find it.

### Decontamination in code

We cannot download the paper's corpus and test set at laptop scale, so we use a smaller public set with the same shape. **MATH** has 12,500 competition problems with full solutions. Each has a subject label (Algebra, Geometry, Number Theory and four more) and a difficulty level from 1 to 5. Its 7,500 training problems are our corpus, and its 5,000 test problems are our queries.

Our filter does both of the paper's tests. Exact prefix: the first 60 characters, in lower case. Fuzzy: the Jaccard similarity of the word sets, with the same 0.8 cut-off.

```python
def words(text):
    return set(re.findall(r'\w+', text.lower()))


def jaccard(a, b):
    return len(a & b) / max(1, len(a | b))


def contaminated(query, corpus_words, word_postings, corpus_prefixes, n_prefix=60, thresh=0.8):
    """True if a corpus problem starts with the same 60 characters, or shares >= 80% of its word set.
    word_postings maps a word to the corpus problems that contain it, so we count shared words in one pass."""
    if query[:n_prefix].strip().lower() in corpus_prefixes:
        return True
    q = words(query)
    shared = Counter(chain.from_iterable(word_postings.get(w, ()) for w in q))   # doc id -> |q & doc|
    return any(n / (len(q) + len(corpus_words[d]) - n) >= thresh for d, n in shared.items())
```

The last line uses a fact about sets: the size of the union is $$|A| + |B| - |A \cap B|$$. So once we count the shared words, we get the Jaccard similarity of every corpus problem without building a single union.

```text
== 4. Decontamination (Appendix C.2): prefix match or word Jaccard >= 0.8
491 of 5000 test problems match a corpus problem (49 s)
  e.g. If $2^8=4^x$, what is the value of $x$?
  e.g. What is the number of units in the distance from the origin to the point $(-8,6)$ in a coo
```

This surprised us. Almost one test problem in ten has a near copy in the training half of MATH. Most of these matches have other numbers, so their answers differ; only about 40 of the 491 share the final answer. Still, a near copy shows the exact method, so we remove all 491. All our math experiments use only the 4,509 clean test problems.

## The search and the test {§4.2}

> [!PAPER] · §4.2
> [![The paragraph on the search, with 40 iterations over a 250-problem search set, 109 candidate retrieval harnesses, select a single harness based on search-set performance using GPT-OSS-20B, 200 previously unseen IMO-level problems, four models not seen during search, and report accuracy averaged over three samples per problem highlighted](/img/papers/meta-harness/p4-search.png)](/img/papers/meta-harness/p4-search.png)
>
> **What it says:** Meta-Harness ran "40 iterations over a 250-problem search set" and produced "109 candidate retrieval harnesses". The authors "select a single harness based on search-set performance using GPT-OSS-20B". They test it on "200 previously unseen IMO-level problems" and on "four models not seen during search", and "report accuracy averaged over three samples per problem".
>
> **What it means:**
>
> Read this as an exam with strict rules. During the search, the proposer (the coding agent that writes new harnesses) sees only the 250 search problems. One model, GPT-OSS-20B, solves them with each candidate harness. The best candidate on those 250 problems is the one harness that goes forward. (Appendix D of the paper speaks of 88 problems for math retrieval. The paper does not explain the difference, so we use the number of §4.2.)
>
> Then the authors change two things at once. The test problems are new and come from other sources. They are at the level of the IMO, the International Mathematical Olympiad; the search problems were olympiad problems too. And four of the five test models were never used during the search. If the harness still helps, it helps because its policy is good, not because it was tuned to one model.
>
> The last phrase is about noise. A model that samples its answer can solve a problem on one try and fail on the next. So each problem gets three tries, and the score is the average.

> [!DEFINITION] Search set and test set
> The **search set** is the data the search loop may score candidates on. The **test set** is kept apart and used once, at the end. A harness that wins on the search set and also wins on the test set has learned something that carries over.

> [!DEFINITION] Pass@1
> The share of problems a model solves with one answer per problem. "pass@1 averaged over three samples" means: draw three answers per problem, find the share correct for each draw, and average the three shares.

> [!PAPER] · Table 11
> [![Table 11 of the paper: IMO-AnswerBench 100 problems, IMO-ProofBench 60, ArXivMath December 2025 17, ArXivMath January 2026 23, total 200](/img/papers/meta-harness/p4-table11.png)](/img/papers/meta-harness/p4-table11.png)
>
> **What it says:** the "200-problem IMO-level evaluation set" has 100 IMO-AnswerBench problems, 60 IMO-ProofBench problems, and 17 plus 23 ArXivMath problems from December 2025 and January 2026.
>
> **What it means:**
>
> The mix is deliberate. IMO-AnswerBench problems have a short final answer. IMO-ProofBench problems need a proof. The ArXivMath problems are dated December 2025 and January 2026. They are so new that they are unlikely to be in the corpus, so they test the harness on unseen material.

## The results {§4.2, Table 6}

> [!PAPER] · Table 6
> [![Table 6 of the paper: pass at 1 of five models, GPT-5.4 nano, GPT-5.4 mini, Gemini 3.1 Flash-Lite, Gemini 3 Flash and GPT-OSS-20B, for no retriever, dense retrieval with k equal 1 and 5, random few-shot, BM25 retrieval and Meta-Harness. The averages are 34.1, 34.4, 38.1, 32.2, 37.5 and 38.8](/img/papers/meta-harness/p4-table6.png)](/img/papers/meta-harness/p4-table6.png)
>
> **What it says:** on 200 IMO-level problems, with "pass@1 averaged over three samples per problem", the discovered harness improves every one of the five test models, "with a 4.7-point average gain over no retriever". (The paper calls all five "held-out", but GPT-OSS-20B helped to select the harness.)
>
> **What it means:**
>
> Read the table one row at a time. Without any retrieval, the five models average 34.1%. Random few-shot (randomly chosen solved problems in the prompt) makes things worse: 32.2%. The paper does not say how many it used.
>
> So examples alone do not help; they can also hurt. The paper does not say why; a likely reason is that they take the model's attention.
>
> In the table, k is the number of examples in the prompt. Dense retrieval with one example (k=1) barely moves the average (34.4%); with five (k=5) it reaches 38.1%. But look at the red numbers: dense retrieval hurts GPT-5.4 mini and GPT-OSS-20B.
>
> BM25, a search by shared words, reaches 37.5%. The discovered harness reaches 38.8%, and it has no red number in its row. Every one of the five models gets better with it. The BM25 row has no red number either.
>
> The gains are modest. On the weakest model, GPT-5.4 nano, it adds 8.7 points. On GPT-5.4 mini it adds only 1.6. A gain of 4.7 points is about 9 of 200 problems. It does not turn a weak model into an olympiad medalist.

> [!DEFINITION] Dense retrieval and embedding
> An **embedding** is a list of numbers that a neural network computes for a text, so that texts with similar meaning get similar lists. **Dense retrieval** compares those lists, not the words. It can match "prime" with "divisible", but it needs a second model; here, text-embedding-3-small.

<figure class="fig"><svg viewBox="0 0 680 240" role="img" aria-label="Bar chart of the average column of Table 6: no retriever 34.1, dense k=1 34.4, dense k=5 38.1, random few-shot 32.2, BM25 37.5, Meta-Harness 38.8 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="30.0" text-anchor="start">Table 6: average pass@1 over the five test models</text><text class="t-tick" x="162.0" y="59.0" text-anchor="end">No retriever</text><g class="mark"><title>No retriever: 34.1%</title><rect class="s1" x="170.0" y="43.0" width="318.3" height="22.0" rx="3"/></g><text class="t-val" x="494.3" y="59.0" text-anchor="start">34.1%</text><text class="t-tick" x="162.0" y="89.0" text-anchor="end">Dense, k=1</text><g class="mark"><title>Dense, k=1: 34.4%</title><rect class="s1" x="170.0" y="73.0" width="321.1" height="22.0" rx="3"/></g><text class="t-val" x="497.1" y="89.0" text-anchor="start">34.4%</text><text class="t-tick" x="162.0" y="119.0" text-anchor="end">Dense, k=5</text><g class="mark"><title>Dense, k=5: 38.1%</title><rect class="s1" x="170.0" y="103.0" width="355.6" height="22.0" rx="3"/></g><text class="t-val" x="531.6" y="119.0" text-anchor="start">38.1%</text><text class="t-tick" x="162.0" y="149.0" text-anchor="end">Random few-shot</text><g class="mark"><title>Random few-shot: 32.2%</title><rect class="s1" x="170.0" y="133.0" width="300.5" height="22.0" rx="3"/></g><text class="t-val" x="476.5" y="149.0" text-anchor="start">32.2%</text><text class="t-tick" x="162.0" y="179.0" text-anchor="end">BM25</text><g class="mark"><title>BM25: 37.5%</title><rect class="s1" x="170.0" y="163.0" width="350.0" height="22.0" rx="3"/></g><text class="t-val" x="526.0" y="179.0" text-anchor="start">37.5%</text><text class="t-tick t-strong" x="162.0" y="209.0" text-anchor="end">Meta-Harness</text><g class="mark"><title>Meta-Harness: 38.8%</title><rect class="s1" x="170.0" y="193.0" width="362.1" height="22.0" rx="3"/></g><text class="t-val" x="538.1" y="209.0" text-anchor="start">38.8%</text></svg><figcaption>The average column of Table 6, from the paper. Random few-shot falls below no retrieval. BM25 and five dense examples both help. The discovered harness has the highest average, 38.8%, 1.3 points above plain BM25.</figcaption></figure>

> [!PAPER] · §4.2
> [![The Results paragraph of Section 4.2, with same BM25-based lexical retrieval stack as the sparse baseline, average gain of 4.7 points, outperforming BM25 retrieval by 1.3 and avoiding the regressions highlighted](/img/papers/meta-harness/p4-results.png)](/img/papers/meta-harness/p4-results.png)
>
> **What it says:** Meta-Harness works "on top of the same BM25-based lexical retrieval stack as the sparse baseline". It beats no retrieval on all five models, "outperforming BM25 retrieval by 1.3 points overall", while "avoiding the regressions" of dense retrieval and random few-shot.
>
> **What it means:**
>
> This is the fair comparison. **BM25** is a formula that scores a document by the words it shares with the query; [the next page](harness-bm25.md) builds it. BM25 Retrieval and Meta-Harness use the same search formula. The main difference is the policy around it: the router, the dedup, the rerank, the hard geometry index and the number of examples. The policy adds 1.3 points, or about 3 of 200 problems. The paper gives no error bars, so part of this may be chance.
>
> The second claim is about safety. A method that helps on average but hurts two models out of five is risky to deploy. You do not know in advance which kind your model is. The discovered policy helped all five, including four it never saw during the search. Plain BM25 also helped all five. On the two Gemini models another method scored higher, so the found policy wins on average, not everywhere.

> [!TAKEAWAYS] Key takeaways
> - **The search is over a retrieval policy:** which solved problems go into the prompt, how many, and in what order.
> - **The corpus** has 535,356 solved problems. It was cleaned with prefix matches and a word overlap (Jaccard) of 0.8.
> - **Cleaning matters.** In the public MATH set, 491 of 5,000 test problems had a near copy in the training half.
> - **The test is strict:** one harness, chosen with one model on the search problems, then 200 new problems and five models. Four of them were never used in the search.
> - **The result:** 38.8% against 34.1% with no retrieval (+4.7), and 37.5% for plain BM25 (+1.3). All five models got better.

## Check yourself

<details><summary>Random examples lower the average from 34.1% to 32.2%. What does this tell you?</summary>

More text in the prompt is not help by itself. The choice of the examples must carry the gain.

</details>

<details><summary>Dense retrieval with five examples averages 38.1%, close to the 38.8% of the found harness. Why do the authors still prefer theirs?</summary>

Dense retrieval made two of the five models worse. The found harness made none worse, and it needs no second model for embeddings.

</details>

**Try it yourself.** Compute the Jaccard similarity of "what is 3 + 4" and "what is 3 + 5", with the signs left out. (Answer: they share {what, is, 3}, and together they have 5 words, so $$J = 3/5 = 0.6$$. A filter at 0.8 keeps both.)

Next: all of this stands on one search formula. [How does BM25 work](harness-bm25.md)?


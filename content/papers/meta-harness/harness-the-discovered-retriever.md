---
title: "The Discovered Retriever: a Router and Four Recipes"
description: "A few keywords send each problem to one of four recipes. We read the harness that the search found, rebuild it in Python, grade its router, and test it with a small model."
part: 4.3
covers: "§4.2, Appendix B.2, Figure 8"
date: 2026-10-18
tags: [meta-harness, retrieval, bm25, agents, terminal-bench]
---

"How many ways can 4 books stand on a shelf?" and "Find the angle at C" are both math problems. Should a program look for help in the same way for both?

The search of Meta-Harness said no. It looked for code that picks [solved problems for a model to read](part-4-math-and-terminalbench.md). It ended with four recipes and a small switch in front of them. This page asks what each recipe does, and rebuilds the whole thing. All recipes use [BM25](harness-bm25.md), a formula that scores texts by the words they share with the query.

## The discovered harness: a router and four policies {§Appendix B.2}

> [!PAPER] · Appendix B.2
> [![The first lines of Appendix B.2, with compact four-route BM25 program and selected by the outer loop across 40 iterations highlighted](/img/papers/meta-harness/p4-b2-intro.png)](/img/papers/meta-harness/p4-b2-intro.png)
>
> **What it says:** the final harness is "a compact four-route BM25 program". The routing rules, the reranking terms, the deduplication thresholds and the number of examples per route "were selected by the outer loop across 40 iterations of evolution".
>
> **What it means:**
>
> The authors want to be clear about who designed what. No person wrote these rules and then called them a discovery. The structure came out of the search loop, and the appendix only describes the program that won.

> [!PAPER] · Appendix B.2
> [![The Overview paragraph of Appendix B.2, with exactly one of four routes, lightweight lexical predicates, math-aware tokenizer and merge of two successful search lineages highlighted](/img/papers/meta-harness/p4-b2-overview.png)](/img/papers/meta-harness/p4-b2-overview.png)
>
> **What it says:** the harness sends each problem to "exactly one of four routes": combinatorics, geometry, number theory, or a default route for algebra and the rest. The gates are "lightweight lexical predicates": keyword sets and a few regex features for geometry notation. All routes use BM25. The final harness is a "merge of two successful search lineages": one gave a better geometry route, the other a better combinatorics route.
>
> **What it means:**
>
> Think of the front desk of a hospital. The nurse reads a few words on your form and sends you to one department. Each department then works in its own way. Here, the "form" is the problem text, and the nurse is a few lines of code that look for words such as "probability" or "remainder".
>
> The last sentence is the most interesting one. In the search, two families of harnesses grew apart. One got good at geometry, the other at combinatorics. The proposer read both, saw which route each did best, and wrote one program that takes the best route from each. A person does this when they merge two branches of code. An optimizer that sees only one score per program can hardly do it, because the score does not say which part earned it.

> [!DEFINITION] Router and predicate
> A **router** is code that sends each input to one of several paths. A **predicate** is a test that answers yes or no, such as "does the problem contain the word *probability*?". A **lexical** predicate looks only at the words.

> [!DEFINITION] Regex
> A regular expression: a short pattern that matches text. For example, `\b[A-Z]{3}\b` matches three capital letters on their own, such as the ABC in "triangle ABC".

> [!PAPER] · Appendix B.2
> [![The four route bullets of Appendix B.2, with fetch 20 BM25 candidates deduplicate to 8 rerank by lexical score and difficulty, return 1 hard NuminaMath reference together with 2 raw BM25 neighbors, small bonus for solutions that state a technique early, and adaptive number of examples highlighted](/img/papers/meta-harness/p4-b2-routes.png)](/img/papers/meta-harness/p4-b2-routes.png)
>
> **What it says:** Combinatorics: "fetch 20 BM25 candidates, deduplicate to 8, rerank by lexical score and difficulty", then keep 3. Geometry: "return 1 hard NuminaMath reference together with 2 raw BM25 neighbors". Number theory: fetch 12 and rerank with "a small bonus for solutions that state a technique early". Default: fetch 10, rerank, and pick an "adaptive number of examples".
>
> **What it means:**
>
> Each route encodes a guess about its subject, and most of them are easy to follow. For combinatorics, the paper says only that the route trades diversity against hard problems. Our guess: counting problems often repeat with small changes, so removing close copies makes room for other ideas. A short problem with one new number can still pass a 0.8 filter.
>
> Geometry problems look alike on the surface (a triangle, a circle) but need different ideas. Here the search kept the raw BM25 order, because it "consistently prefers raw structural matches". It also adds one hard reference problem, as a model of a careful solution.
>
> Number theory rewards a solution that names its method early, such as "work modulo 9". A model can copy a method only when the example states it. The default route decides how many examples to show. The number depends on how concentrated the top scores are, and the paper does not give the rule. Our version shows one example if the top match stands far above the rest.

> [!DEFINITION] Rerank
> Retrieve a list of candidates with a fast score, then sort that short list again with a better score. Here the new score mixes the BM25 score with the difficulty of the problem, and sometimes with a bonus for a named technique.

> [!PAPER] · Figure 8
> [![Figure 8 of the paper: a Query box goes to a Lexical router with keyword and regex cues. Four arrows go to Combinatorics (BM25 at 20, dedup to 8, rerank, keep 3), Geometry (1 fixed ref plus 2 BM25, no rerank), Number theory (BM25 at 12, rerank, keep 3) and Algebra or Other (BM25 at 10, rerank, adaptive K). All four go to Build final prompt](/img/papers/meta-harness/p4-figure8.png)](/img/papers/meta-harness/p4-figure8.png)
>
> **What it says:** "A lexical router assigns each query to one of four subject-specific retrieval policies. The selected policy retrieves examples, which are inserted into the final prompt."
>
> **What it means:**
>
> Read the figure from the top. One query comes in. The router picks exactly one of the four boxes, so the other three do nothing for this query. The chosen box runs its own recipe, and its examples go into the prompt.
>
> "BM25@20" means "the top 20 BM25 results". "Adaptive K" means the number of examples is decided per query. Note what is absent: there is no second model, no learned embedding, and no voting between routes. The whole discovered harness is ordinary code over BM25 search.

## Our router, from scratch

The paper does not print its keyword lists, so we wrote our own: about 20 keywords per route and six regex cues for geometry notation. The full lists are in `mh_part4.py`. The router counts the cues of each route, and the route with the most cues wins.

```python
GEOMETRY_REGEX = [r'\\angle', r'\\triangle', r'\\overline\{[A-Z]{2}\}', r'\\pi r', r'\b[A-Z]{3}\b',
                  r'\b[A-Z]{2}\s*=\s*\d']        # notation such as triangle ABC, AB = 5


def route(problem):
    """Count the cues of each route; the route with the most cues wins. No cue at all: the default route."""
    text = problem.lower()
    hits = {r: sum(text.count(k) for k in ks) for r, ks in KEYWORDS.items()}
    hits['geometry'] += sum(len(re.findall(p, problem)) for p in GEOMETRY_REGEX)
    best = max(hits, key=hits.get)
    return best if hits[best] > 0 else 'default'
```

We use MATH, a public set of 12,500 school competition problems with solutions. Its 7,500 training problems are our corpus. The questions come from its test half, without the 491 near copies; we call the rest clean. Every problem has a subject label, so we can grade the router. Counting & Probability should go to combinatorics, Geometry to geometry, Number Theory to number theory, and the other four subjects to default.

```text
== 5. The lexical router, scored against the dataset's subject labels
train: 7500 problems, router accuracy 76.4%
test: 4509 problems, router accuracy 77.6%
    true route | combinat geometry number_t  default | correct
 combinatorics |      257       45       43       80 |  60.5%
      geometry |        6      369        5       63 |  83.3%
 number_theory |       12       17      415       70 |  80.7%
       default |       78      385      206     2458 |  78.6%
  route('How many ways can 4 books be arranged on a shelf?') = combinatorics
  route('What is the remainder when $2^{100}$ is divided by 7?') = number_theory
  route('In triangle $ABC$, $AB = 5$ and $\\angle C = 90^\\circ$. Find $BC$.') = geometry
  route('Solve for $x$: $3x + 7 = 22$.') = default
```

<figure class="fig"><svg viewBox="0 0 460 440" role="img" aria-label="Confusion table of our lexical router on 4,509 MATH test problems. Each row is a true route and adds up to 1. The diagonal holds 0.61, 0.83, 0.81 and 0.79."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="132.0" y="89.0" text-anchor="end">combinatorics</text><g class="mark"><title>combinatorics → combinatorics: 0.60</title><rect class="cell" x="141.0" y="51.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.605"/></g><text class="t-cell on" x="175.0" y="89.0" text-anchor="middle">0.60</text><g class="mark"><title>combinatorics → geometry: 0.11</title><rect class="cell" x="211.0" y="51.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.106"/></g><text class="t-cell" x="245.0" y="89.0" text-anchor="middle">0.11</text><g class="mark"><title>combinatorics → number theory: 0.10</title><rect class="cell" x="281.0" y="51.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.101"/></g><text class="t-cell" x="315.0" y="89.0" text-anchor="middle">0.10</text><g class="mark"><title>combinatorics → default: 0.19</title><rect class="cell" x="351.0" y="51.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.188"/></g><text class="t-cell" x="385.0" y="89.0" text-anchor="middle">0.19</text><text class="t-tick" x="132.0" y="159.0" text-anchor="end">geometry</text><g class="mark"><title>geometry → combinatorics: 0.01</title><rect class="cell" x="141.0" y="121.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="175.0" y="159.0" text-anchor="middle">0.01</text><g class="mark"><title>geometry → geometry: 0.83</title><rect class="cell" x="211.0" y="121.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.833"/></g><text class="t-cell on" x="245.0" y="159.0" text-anchor="middle">0.83</text><g class="mark"><title>geometry → number theory: 0.01</title><rect class="cell" x="281.0" y="121.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="315.0" y="159.0" text-anchor="middle">0.01</text><g class="mark"><title>geometry → default: 0.14</title><rect class="cell" x="351.0" y="121.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.142"/></g><text class="t-cell" x="385.0" y="159.0" text-anchor="middle">0.14</text><text class="t-tick" x="132.0" y="229.0" text-anchor="end">number theory</text><g class="mark"><title>number theory → combinatorics: 0.02</title><rect class="cell" x="141.0" y="191.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="175.0" y="229.0" text-anchor="middle">0.02</text><g class="mark"><title>number theory → geometry: 0.03</title><rect class="cell" x="211.0" y="191.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="245.0" y="229.0" text-anchor="middle">0.03</text><g class="mark"><title>number theory → number theory: 0.81</title><rect class="cell" x="281.0" y="191.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.807"/></g><text class="t-cell on" x="315.0" y="229.0" text-anchor="middle">0.81</text><g class="mark"><title>number theory → default: 0.14</title><rect class="cell" x="351.0" y="191.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.136"/></g><text class="t-cell" x="385.0" y="229.0" text-anchor="middle">0.14</text><text class="t-tick" x="132.0" y="299.0" text-anchor="end">default</text><g class="mark"><title>default → combinatorics: 0.02</title><rect class="cell" x="141.0" y="261.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.040"/></g><text class="t-cell" x="175.0" y="299.0" text-anchor="middle">0.02</text><g class="mark"><title>default → geometry: 0.12</title><rect class="cell" x="211.0" y="261.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.123"/></g><text class="t-cell" x="245.0" y="299.0" text-anchor="middle">0.12</text><g class="mark"><title>default → number theory: 0.07</title><rect class="cell" x="281.0" y="261.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.066"/></g><text class="t-cell" x="315.0" y="299.0" text-anchor="middle">0.07</text><g class="mark"><title>default → default: 0.79</title><rect class="cell" x="351.0" y="261.0" width="68.0" height="68.0" rx="2" style="fill-opacity:0.786"/></g><text class="t-cell on" x="385.0" y="299.0" text-anchor="middle">0.79</text><text class="t-tick" x="175.0" y="340.0" text-anchor="end" transform="rotate(-50 175.0 340.0)">combinatorics</text><text class="t-tick" x="245.0" y="340.0" text-anchor="end" transform="rotate(-50 245.0 340.0)">geometry</text><text class="t-tick" x="315.0" y="340.0" text-anchor="end" transform="rotate(-50 315.0 340.0)">number theory</text><text class="t-tick" x="385.0" y="340.0" text-anchor="end" transform="rotate(-50 385.0 340.0)">default</text><text class="t-muted" x="280.0" y="30.0" text-anchor="middle">route chosen by the router</text><text class="t-muted" x="132.0" y="40.0" text-anchor="end">true route</text></svg><figcaption>The confusion table of our router on 4,509 clean MATH test problems. Each row is the true route and adds up to 1; each column is the route the router chose. The diagonal is the share it got right. The largest error is in the bottom row: 385 algebra, precalculus and other problems went to geometry.</figcaption></figure>

The router gets 77.6% right. Always choosing default would already give 69.4%, because most problems belong there. Of the 385 default problems sent to geometry, 157 are Prealgebra and 128 are Precalculus. A counting problem without any of our keywords falls to default.

A wrong route is not a disaster here, because every route still runs BM25 on the whole corpus. It changes how many examples come back and how they are sorted. The geometry route also forces in one hard geometry problem, even when the question is not geometry.

## The four policies in code

The four recipes of Figure 8 fit in one function. The paper does not give its weights or thresholds, so ours are our own choice. The new score is the BM25 score divided by the best one, plus a bonus. The rerank adds up to 0.15 for difficulty: 0.03 for level 1 and 0.15 for level 5. In the number theory route it also adds 0.1 for a named technique. MATH's level (1 to 5) stands in for difficulty, and our hard geometry index holds the 421 level-5 geometry problems.

Here is the rerank on the alphabet question below. The match at rank 2 has level 2 and gets $$44.65 / 48.88 + 0.06 = 0.97$$. The match at rank 5 has level 5 and gets $$43.13 / 48.88 + 0.15 = 1.03$$, so it moves ahead. For adaptive K, we show one example if the top score is at least 1.5 times the second. We show two if it is at least 1.2 times the third, and three otherwise.

One difference to the figure: it says "1 fixed ref", while our code takes the hard problem that matches the query best.

```python
def retrieve(problem, ix, corpus, hard_geometry, tokenize=tokenize_math):
    """The routed harness: pick a route, then run that route's retrieval policy. Returns (route, doc ids)."""
    r = route(problem)
    scores = bm25_scores(ix, tokenize(problem))
    if r == 'combinatorics':                                      # BM25@20, dedup to 8, rerank, keep 3
        cands = dedup(top_k(scores, 20), corpus, keep=8)
        return r, rerank(cands, scores, corpus)[:3]
    if r == 'geometry':                                           # 1 hard reference + 2 raw BM25 neighbours
        hard = max(hard_geometry, key=lambda i: scores[i])
        return r, [hard] + [i for i in top_k(scores, 3) if i != hard][:2]
    if r == 'number_theory':                                      # BM25@12, rerank with a technique bonus, keep 3
        return r, rerank(top_k(scores, 12), scores, corpus, w_tech=0.1)[:3]
    cands = rerank(top_k(scores, 10), scores, corpus)             # default: BM25@10, rerank, adaptive K
    return r, cands[:adaptive_k(cands, scores)]
```

Here it is on one test problem of each route:

```text
== 6. The routed harness on one test problem per route
hard geometry index: 421 level-5 geometry problems
[combinatorics] query: 'In how many ways can we choose 3 distinct letters of the alphabet, without regar'
    -> Prealgebra, level 5: 'Acme Corporation has released an alphabet soup in which each'
    -> Prealgebra, level 5: 'In how many ways can a president and a 2-person committee be'
    -> Counting & Probability, level 5: 'I have a bag with $6$ marbles numbered from $1$ to $6.$ Math'
[default] query: 'Evaluate $\\log_{5^2}5^4$.'
    -> Algebra, level 3: 'Evaluate $\\log_{3}{81}-\\log_{3}{\\frac{1}{9}}$.'
    -> Algebra, level 3: 'Evaluate $\\log_432$.'
    -> Algebra, level 2: 'Evaluate $\\log_5625$.'
[number_theory] query: 'What is the last nonzero digit to the right of the decimal point in the decimal '
    -> Number Theory, level 3: 'What is the last digit of the decimal expansion of $\\frac{1}'
    -> Number Theory, level 2: 'What is the first nonzero digit to the right of the decimal '
    -> Prealgebra, level 3: 'What is the 100th digit to the right of the decimal point in'
[geometry] query: 'In the diagram, what is the perimeter of the sector of the circle with radius 12'
    -> Geometry, level 5: 'The base of a triangular piece of paper $ABC$ is $12\\text{ c'
    -> Geometry, level 4: 'In the diagram, $AOB$ is a sector of a circle with $\\angle A'
    -> Geometry, level 2: 'Two sectors of a circle of radius $12$ are placed side by si'
```

The examples are close in method. The logarithm question gets three logarithm questions. The decimal-digit question gets two problems about digits of a decimal expansion. All three combinatorics examples are level 5. The first was already the best BM25 match. The difficulty bonus lifted the matches at ranks 5 and 6 to places 2 and 3.

One more test: how often do the retrieved examples come from the query's own subject? We ask this for 400 clean test problems.

```text
== 7. Do the retrieved examples share the query's subject? (400 test problems)
 bm25 top-3 (naive tokens): 62.0% of retrieved examples share the subject
  bm25 top-3 (math tokens): 62.6% of retrieved examples share the subject
            routed harness: 62.8% of retrieved examples share the subject
routed harness: 2.83 examples per problem on average (76 s for 400 queries x 3 methods)
```

The three numbers are almost the same. That is an honest result, and it teaches something. Plain BM25 already finds problems of the same subject most of the time, because the words give the subject away. The router changes which near neighbours are shown, how hard they are, and how many. Only the geometry route also draws from a second index. Whether that helps can only be measured by a model that reads them, as [Table 6 of the paper](part-4-math-and-terminalbench.md#the-results) does.

[![Terminal output of mh_part4.py with the retrieval results](/img/papers/meta-harness/part4-run.png)](/img/papers/meta-harness/part4-run.png)

## A tiny version of Table 6 on a laptop

We cannot run GPT-5.4 or Gemini, and IMO problems are far beyond a small local model. So we built the smallest honest copy of the experiment. The frozen model is Qwen2.5-1.5B-Instruct, with greedy decoding: it always takes its most likely next token. The problems are 24 clean MATH test problems of levels 1 to 3, six from each route. Four harnesses fill the prompt: no retrieval, three random examples, BM25 top 3, and our routed harness.

The harness decides only what goes above the problem:

```python
def build_prompt(problem, examples):
    """The harness's only job here: decide which solved examples go above the problem."""
    parts = []
    if examples:
        parts.append('Here are some solved problems that may help.\n')
        for ex in examples:
            parts.append(f'Problem: {ex["problem"]}\nSolution: {ex["solution"][:SOL_CHARS]}\n')
        parts.append('Now solve this problem.\n')
    parts.append(f'Problem: {problem}')
    return '\n'.join(parts)
```

```text
24 decontaminated MATH test problems, levels 1-3: {'default': 6, 'number_theory': 6, 'combinatorics': 6, 'geometry': 6}
model Qwen/Qwen2.5-1.5B-Instruct on mps, greedy, max 512 new tokens, solutions cut at 1200 chars
    no retrieval: 14/24 =  58.3%   combin 3/6  defaul 3/6  geomet 4/6  number 4/6   prompt    91 tokens    234 s
   (no \boxed answer in 3 outputs)
 random few-shot: 11/24 =  45.8%   combin 2/6  defaul 4/6  geomet 3/6  number 2/6   prompt  1036 tokens    299 s
      BM25 top-3: 12/24 =  50.0%   combin 2/6  defaul 3/6  geomet 4/6  number 3/6   prompt   849 tokens    276 s
  routed harness: 13/24 =  54.2%   combin 2/6  defaul 3/6  geomet 4/6  number 4/6   prompt   923 tokens    181 s
random few-shot vs no retrieval: fixes 1, breaks 4
BM25 top-3 vs no retrieval: fixes 1, breaks 3
routed harness vs no retrieval: fixes 1, breaks 2
```

[![Terminal output of mh_part4_llm.py with the four harnesses](/img/papers/meta-harness/part4_llm-run.png)](/img/papers/meta-harness/part4_llm-run.png)

<figure class="fig"><svg viewBox="0 0 680 180" role="img" aria-label="Bar chart of our accuracy with four harnesses: no retrieval 58.3 percent, random few-shot 45.8 percent, BM25 top-3 50.0 percent, routed harness 54.2 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="30.0" text-anchor="start">Our run: Qwen2.5-1.5B-Instruct, 24 MATH test problems</text><text class="t-tick" x="162.0" y="59.0" text-anchor="end">no retrieval</text><g class="mark"><title>no retrieval: 58.3%</title><rect class="s1" x="170.0" y="43.0" width="233.3" height="22.0" rx="3"/></g><text class="t-val" x="409.3" y="59.0" text-anchor="start">58.3%</text><text class="t-tick" x="162.0" y="89.0" text-anchor="end">random few-shot</text><g class="mark"><title>random few-shot: 45.8%</title><rect class="s1" x="170.0" y="73.0" width="183.3" height="22.0" rx="3"/></g><text class="t-val" x="359.3" y="89.0" text-anchor="start">45.8%</text><text class="t-tick" x="162.0" y="119.0" text-anchor="end">BM25 top-3</text><g class="mark"><title>BM25 top-3: 50.0%</title><rect class="s1" x="170.0" y="103.0" width="200.0" height="22.0" rx="3"/></g><text class="t-val" x="376.0" y="119.0" text-anchor="start">50.0%</text><text class="t-tick" x="162.0" y="149.0" text-anchor="end">routed harness</text><g class="mark"><title>routed harness: 54.2%</title><rect class="s1" x="170.0" y="133.0" width="216.7" height="22.0" rx="3"/></g><text class="t-val" x="392.7" y="149.0" text-anchor="start">54.2%</text></svg><figcaption>Our tiny copy of Table 6: accuracy of Qwen2.5-1.5B-Instruct on 24 clean MATH test problems with four harnesses. With so few problems, one problem is 4.2 points, so small differences are noise.</figcaption></figure>

On our laptop, no harness beat the bare model. No retrieval solved 14 of 24 problems. Random examples solved 11, BM25 top 3 solved 12, and our routed harness solved 13. The last three lines count single problems. The routed harness fixed 1 problem and broke 2. BM25 fixed 1 and broke 3, and random examples fixed 1 and broke 4.

Two things are worth noticing, but 24 problems prove neither. The first fits the paper: among the three ways to retrieve, the order is the same as in Table 6. Random examples hurt most, plain BM25 hurts less, and the routed policy hurts least. The second is a warning. A 1.5-billion-parameter model read about 900 tokens of other solutions, and it did not solve more problems with them. The paper's models are much larger, and they did get better with good examples.

With 24 problems, one problem is 4.2 points, and a gap of one or two problems is within noise. We do not claim that our routed harness is better than BM25. We only show the machinery. The run is too small to say whether retrieval helps or hurts this model. This is a good reason to test on several models, as the paper does. A policy is only useful if it does not hurt the model you happen to use.

## What our small runs cannot show

Our math experiment has the shape of the paper's, but almost every number is smaller. Our corpus has 7,500 problems, not 535,356, and our questions are school competition problems, not IMO problems. Our model has 1.5 billion parameters, and the paper's models are far larger. Our policy was written by us from the paper's description, while the paper's was selected from 109 candidates by a 40-iteration search. Our results can show how each piece works. They cannot confirm or refute the 4.7-point gain.

> [!TAKEAWAYS] Key takeaways
> - **The found harness is a router plus four recipes** over BM25. Exactly one recipe runs for each problem.
> - **Each recipe fits its subject.** Combinatorics: remove repeats and sort again. Geometry: one hard reference and two raw matches. Number theory: a bonus for a named technique. The rest: an adaptive number of examples.
> - **The proposer merged two lines of the search,** one good at geometry and one good at combinatorics.
> - **Our keyword router** sent 77.6% of clean test problems to the right route. The routed examples share the subject as often as plain BM25 (about 62%).
> - **With our small model no harness beat the bare model** (14 of 24). With 24 problems this gap can be chance, so it does not show that retrieval harms small models.

## Check yourself

<details><summary>Why does the combinatorics recipe remove near copies before it keeps three examples?</summary>

It buys diversity: without this step, the model could see one idea three times. That such copies are common among counting problems is our guess, not a result of the paper.

</details>

<details><summary>A precalculus problem about angles goes to the geometry route. How bad is that?</summary>

It can cost one of the three examples. The geometry route always adds a hard geometry problem. The others are still the best BM25 matches.

</details>

**Try it yourself.** In our confusion table, 257 of 425 combinatorics problems went to the right route. Where did the largest group of the others go, and which keywords would you add? (Answer: 80 of 168 went to default, so the router found no cue in them.)

Next: [an agent at a terminal](harness-terminalbench-2.md), where the winning idea fits in one shell command.


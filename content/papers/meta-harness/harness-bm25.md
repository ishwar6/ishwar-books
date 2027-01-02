---
title: "BM25, the Search Engine Under Every Route"
description: "One rare word beats three common ones. The BM25 formula term by term, a worked example by hand, and the same scores from our code and from a library."
part: 4.2
covers: "The BM25 retrieval of §4.2 and Appendix B.2"
date: 2026-10-18
tags: [meta-harness, retrieval, bm25, agents, terminal-bench]
---

You search five short texts for "prime remainder". One text says "prime" three times. Another says "remainder" once. Which one should come first?

[The math harnesses of the paper](part-4-math-and-terminalbench.md) must answer such questions over a very large collection of solved problems. Two of them, the plain baseline and the discovered harness, use the same scoring formula, **BM25**. This page asks why it has the shape that it has, and computes it by hand.

## BM25: the search engine under every route

The plain BM25 baseline and the discovered harness both stand on this one search method. It is a good first thing to try when you search text by its words.

> [!DEFINITION] Lexical retrieval and BM25
> **Lexical retrieval** scores a document by the words it shares with the query. It does not know that "prime" and "divisible" are related; it only sees matching words. **BM25** ("Best Match 25") is the standard lexical scoring formula.

> [!DEFINITION] Token
> One unit of text that the search engine compares: a word, a number or a LaTeX command. Splitting text into tokens is called tokenizing.

BM25 follows three common-sense rules. A rare word is better evidence than a common one: "remainder" tells you more than "the". A word that occurs more often in a document is better evidence, but the tenth time adds much less than the first. And a hit in a short document counts more than a hit in a long one, because a long document has many words by chance.

$$
\text{score}(D, Q) = \sum_{q \in Q} \text{idf}(q) \cdot \frac{f(q, D)\,(k_1 + 1)}{f(q, D) + k_1 \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}
\qquad
\text{idf}(q) = \ln \frac{N - n(q) + 0.5}{n(q) + 0.5}
$$

Read it from left to right:

- $$D$$ is one document and $$Q$$ is the query, a list of tokens. The score is a sum with one term for each query token $$q$$.
- $$\text{idf}(q)$$ is the **inverse document frequency**: how rare the token is. $$N$$ is the number of documents, and $$n(q)$$ is the number that contain $$q$$. A token in few documents gets a large idf.
- $$f(q, D)$$ is how many times $$q$$ occurs in $$D$$, the **term frequency**.
- $$|D|$$ is the length of $$D$$ in tokens, and $$\text{avgdl}$$ is the average length over the corpus.
- $$k_1$$ controls how fast extra hits stop helping. $$b$$ controls how much length matters. Common values are $$k_1 = 1.5$$ and $$b = 0.75$$, and we use them. The paper does not say which values it used.

Three small steps show why the fraction looks like this. Call the length part $$L = k_1 (1 - b + b \cdot |D| / \text{avgdl})$$.

1. Start with $$f / (f + L)$$. For $$f = 0$$ it is 0. As $$f$$ grows, it climbs towards 1 and never passes it. So the tenth hit adds less than the first.
2. Multiply by $$k_1 + 1$$. In a document of average length, $$L = k_1$$, so one hit gives $$(k_1 + 1) / (1 + k_1) = 1$$. That makes one normal hit worth exactly one idf. The ceiling is now $$k_1 + 1 = 2.5$$.
3. $$L$$ grows with the length of the document, and it stands under the line. So a long document gets less for the same hits. With $$b = 0$$ the length would not matter; with $$b = 1$$ it would count in full.

The idf compares two groups. $$N - n(q)$$ documents lack the word and $$n(q)$$ have it. Their ratio is large for a rare word. The logarithm keeps it from growing too fast, and the two 0.5s avoid a zero.

When a token is in more than half the documents, the idf formula gives a negative number. The common library version then puts a small positive floor in its place: a quarter of the average idf. Our code does the same, so the two agree.

## A worked example by hand

Take five tiny documents and the query "prime remainder":

1. "find the remainder when 100 is divided by 7" (9 tokens)
2. "the prime 7 and the prime 11 and the prime 13" (11 tokens)
3. "the radius of the circle is 6" (7 tokens)
4. "is 91 a prime" (4 tokens)
5. "the area of the square is 36" (7 tokens)

The average length is $$38 / 5 = 7.6$$. "prime" is in 2 of the 5 documents, so $$\text{idf} = \ln(3.5 / 2.5) = 0.3365$$. "remainder" is in only 1, so $$\text{idf} = \ln(4.5 / 1.5) = 1.0986$$. The rare word is worth about three times as much.

Document 1 has "remainder" once and 9 tokens. The length part is $$1.5 \times (0.25 + 0.75 \times 9 / 7.6) = 1.7072$$. The term part is $$2.5 / (1 + 1.7072) = 0.9235$$, and the score is $$1.0986 \times 0.9235 = 1.0145$$.

Document 2 says "prime" three times, in 11 tokens. Its length part is $$1.5 \times (0.25 + 0.75 \times 11 / 7.6) = 2.0033$$, and its term part is $$3 \times 2.5 / (3 + 2.0033) = 1.4990$$. Document 4 says "prime" once, in only 4 tokens. Its length part is $$1.5 \times (0.25 + 0.75 \times 4 / 7.6) = 0.9671$$, and its term part is $$2.5 / (1 + 0.9671) = 1.2709$$.

 Three hits beat one hit by only 18%. The score of document 2 is $$0.3365 \times 1.4990 = 0.5044$$, and document 4 gets 0.4276. Document 1 wins: one rare word beats three common ones.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_hill"></div><figcaption>The term part of BM25 as a surface. To the right a word occurs more often, and to the back the document is longer. Choose a document and read its place. Document 1 is the lowest, but its word is so rare that it wins.</figcaption></figure>

## Method 1: BM25 from scratch

The code builds an **inverted index**: for each token, the list of documents that contain it and how often. A query then only touches the documents that share a token with it, which is how real search engines stay fast.

```python
def bm25_index(docs, k1=1.5, b=0.75, eps=0.25):
    """docs: a list of token lists. Builds what BM25 needs: idf per word, and postings (doc id, count) per word."""
    N = len(docs)
    dl = [len(d) for d in docs]                       # document length in tokens
    avgdl = sum(dl) / N                               # average document length
    postings = defaultdict(list)                      # word -> [(doc id, term frequency in that doc)]
    for i, d in enumerate(docs):
        for w, f in Counter(d).items():
            postings[w].append((i, f))
    idf = {w: math.log((N - len(p) + 0.5) / (len(p) + 0.5)) for w, p in postings.items()}
    floor = eps * sum(idf.values()) / len(idf)        # words in more than half the docs get a small positive idf
    idf = {w: (v if v >= 0 else floor) for w, v in idf.items()}
    return dict(N=N, dl=dl, avgdl=avgdl, postings=postings, idf=idf, k1=k1, b=b)


def bm25_scores(ix, query):
    """BM25 score of every document for a query (a token list). Only docs that contain a query word get work."""
    k1, b = ix['k1'], ix['b']
    scores = [0.0] * ix['N']
    for q in query:                                   # a word repeated in the query counts each time
        for d, f in ix['postings'].get(q, []):
            norm = k1 * (1 - b + b * ix['dl'][d] / ix['avgdl'])     # long documents need more hits
            scores[d] += ix['idf'][q] * f * (k1 + 1) / (f + norm)  # saturates: the 10th hit adds little
    return scores
```

## Method 2: the rank_bm25 library, and the check

`rank_bm25` is a small, widely used Python package with the same formula in its class `BM25Okapi`. We give both methods the same five documents:

```python
    from rank_bm25 import BM25Okapi
    lib = BM25Okapi(toks)
    s2 = lib.get_scores(['prime', 'remainder'])
```

```text
== 1. BM25 by hand: five tiny documents, query "prime remainder"
N = 5, lengths = [9, 11, 7, 4, 7], avgdl = 7.600
idf(prime) = 0.3365   (in 2 of 5 docs)
idf(remainder) = 1.0986   (in 1 of 5 docs)
idf(the) = 0.1987   (in 4 of 5 docs)
doc 2: tf(prime) = 3, length 11, k1 * (1 - b + b * dl/avgdl) = 2.0033, tf part = 1.4990
doc 4: tf(prime) = 1, length 4, k1 * (1 - b + b * dl/avgdl) = 0.9671, tf part = 1.2709
tf part, dl = 0.5 x avgdl, tf = 1..10: [1.29, 1.7, 1.9, 2.03, 2.11, 2.16, 2.2, 2.24, 2.26, 2.29]
tf part, dl = 1.0 x avgdl, tf = 1..10: [1.0, 1.43, 1.67, 1.82, 1.92, 2.0, 2.06, 2.11, 2.14, 2.17]
tf part, dl = 2.0 x avgdl, tf = 1..10: [0.69, 1.08, 1.33, 1.51, 1.64, 1.74, 1.82, 1.88, 1.94, 1.98]
scores: [1.0145, 0.5044, 0.0, 0.4276, 0.0]
rank_bm25: [1.0145, 0.5044, 0.0, 0.4276, 0.0] max diff 1.1e-16
```

The scores are the ones we found by hand, and the library agrees to $$10^{-16}$$. "the" is in 4 of 5 documents, so its raw idf is negative and it gets the floor, 0.1987. The three "tf part" lines are the saturation rule in numbers; the chart shows them.

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="The term-frequency part of BM25 with k1 = 1.5 and b = 0.75, for 1 to 10 hits of one word. It grows fast at first and then flattens toward 2.5. A short document gets more credit per hit than a long one."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="250.0" x2="500" y2="250.0"/><text class="t-tick" x="56.0" y="254.0" text-anchor="end">0.00</text><line class="grid" x1="64" y1="206.0" x2="500" y2="206.0"/><text class="t-tick" x="56.0" y="210.0" text-anchor="end">0.50</text><line class="grid" x1="64" y1="162.0" x2="500" y2="162.0"/><text class="t-tick" x="56.0" y="166.0" text-anchor="end">1.00</text><line class="grid" x1="64" y1="118.0" x2="500" y2="118.0"/><text class="t-tick" x="56.0" y="122.0" text-anchor="end">1.50</text><line class="grid" x1="64" y1="74.0" x2="500" y2="74.0"/><text class="t-tick" x="56.0" y="78.0" text-anchor="end">2.00</text><line class="grid" x1="64" y1="30.0" x2="500" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">2.50</text><text class="t-tick" x="64.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="112.4" y="270.0" text-anchor="middle">2</text><text class="t-tick" x="160.9" y="270.0" text-anchor="middle">3</text><text class="t-tick" x="209.3" y="270.0" text-anchor="middle">4</text><text class="t-tick" x="257.8" y="270.0" text-anchor="middle">5</text><text class="t-tick" x="306.2" y="270.0" text-anchor="middle">6</text><text class="t-tick" x="354.7" y="270.0" text-anchor="middle">7</text><text class="t-tick" x="403.1" y="270.0" text-anchor="middle">8</text><text class="t-tick" x="451.6" y="270.0" text-anchor="middle">9</text><text class="t-tick" x="500.0" y="270.0" text-anchor="middle">10</text><line class="axis" x1="64" y1="250" x2="500" y2="250"/><polyline class="l1" points="64.0,136.5 112.4,100.2 160.9,82.4 209.3,71.8 257.8,64.7 306.2,59.7 354.7,56.0 403.1,53.1 451.6,50.8 500.0,48.9"/><g class="mark"><title>short doc (half the average), 1: 1.29</title><circle class="s1 ring" cx="64.0" cy="136.5" r="5"/></g><g class="mark"><title>short doc (half the average), 2: 1.70</title><circle class="s1 ring" cx="112.4" cy="100.2" r="5"/></g><g class="mark"><title>short doc (half the average), 3: 1.90</title><circle class="s1 ring" cx="160.9" cy="82.4" r="5"/></g><g class="mark"><title>short doc (half the average), 4: 2.03</title><circle class="s1 ring" cx="209.3" cy="71.8" r="5"/></g><g class="mark"><title>short doc (half the average), 5: 2.11</title><circle class="s1 ring" cx="257.8" cy="64.7" r="5"/></g><g class="mark"><title>short doc (half the average), 6: 2.16</title><circle class="s1 ring" cx="306.2" cy="59.7" r="5"/></g><g class="mark"><title>short doc (half the average), 7: 2.20</title><circle class="s1 ring" cx="354.7" cy="56.0" r="5"/></g><g class="mark"><title>short doc (half the average), 8: 2.24</title><circle class="s1 ring" cx="403.1" cy="53.1" r="5"/></g><g class="mark"><title>short doc (half the average), 9: 2.26</title><circle class="s1 ring" cx="451.6" cy="50.8" r="5"/></g><g class="mark"><title>short doc (half the average), 10: 2.29</title><circle class="s1 ring" cx="500.0" cy="48.9" r="5"/></g><polyline class="l2" points="64.0,162.0 112.4,124.3 160.9,103.3 209.3,90.0 257.8,80.8 306.2,74.0 354.7,68.8 403.1,64.7 451.6,61.4 500.0,58.7"/><g class="mark"><title>average-length doc, 1: 1.00</title><circle class="s2 ring" cx="64.0" cy="162.0" r="5"/></g><g class="mark"><title>average-length doc, 2: 1.43</title><circle class="s2 ring" cx="112.4" cy="124.3" r="5"/></g><g class="mark"><title>average-length doc, 3: 1.67</title><circle class="s2 ring" cx="160.9" cy="103.3" r="5"/></g><g class="mark"><title>average-length doc, 4: 1.82</title><circle class="s2 ring" cx="209.3" cy="90.0" r="5"/></g><g class="mark"><title>average-length doc, 5: 1.92</title><circle class="s2 ring" cx="257.8" cy="80.8" r="5"/></g><g class="mark"><title>average-length doc, 6: 2.00</title><circle class="s2 ring" cx="306.2" cy="74.0" r="5"/></g><g class="mark"><title>average-length doc, 7: 2.06</title><circle class="s2 ring" cx="354.7" cy="68.8" r="5"/></g><g class="mark"><title>average-length doc, 8: 2.11</title><circle class="s2 ring" cx="403.1" cy="64.7" r="5"/></g><g class="mark"><title>average-length doc, 9: 2.14</title><circle class="s2 ring" cx="451.6" cy="61.4" r="5"/></g><g class="mark"><title>average-length doc, 10: 2.17</title><circle class="s2 ring" cx="500.0" cy="58.7" r="5"/></g><polyline class="l3" points="64.0,189.3 112.4,154.9 160.9,132.7 209.3,117.2 257.8,105.7 306.2,97.0 354.7,90.0 403.1,84.4 451.6,79.7 500.0,75.7"/><g class="mark"><title>long doc (twice the average), 1: 0.69</title><circle class="s3 ring" cx="64.0" cy="189.3" r="5"/></g><g class="mark"><title>long doc (twice the average), 2: 1.08</title><circle class="s3 ring" cx="112.4" cy="154.9" r="5"/></g><g class="mark"><title>long doc (twice the average), 3: 1.33</title><circle class="s3 ring" cx="160.9" cy="132.7" r="5"/></g><g class="mark"><title>long doc (twice the average), 4: 1.51</title><circle class="s3 ring" cx="209.3" cy="117.2" r="5"/></g><g class="mark"><title>long doc (twice the average), 5: 1.64</title><circle class="s3 ring" cx="257.8" cy="105.7" r="5"/></g><g class="mark"><title>long doc (twice the average), 6: 1.74</title><circle class="s3 ring" cx="306.2" cy="97.0" r="5"/></g><g class="mark"><title>long doc (twice the average), 7: 1.82</title><circle class="s3 ring" cx="354.7" cy="90.0" r="5"/></g><g class="mark"><title>long doc (twice the average), 8: 1.88</title><circle class="s3 ring" cx="403.1" cy="84.4" r="5"/></g><g class="mark"><title>long doc (twice the average), 9: 1.94</title><circle class="s3 ring" cx="451.6" cy="79.7" r="5"/></g><g class="mark"><title>long doc (twice the average), 10: 1.98</title><circle class="s3 ring" cx="500.0" cy="75.7" r="5"/></g><line class="grid" x1="506.0" y1="48.9" x2="516.0" y2="48.9"/><rect class="s1" x="520.0" y="43.9" width="10" height="10" rx="2"/><text class="t-note" x="536.0" y="52.9" text-anchor="start">short doc (half the average): 2.29</text><line class="grid" x1="506.0" y1="58.7" x2="516.0" y2="65.9"/><rect class="s2" x="520.0" y="60.9" width="10" height="10" rx="2"/><text class="t-note" x="536.0" y="69.9" text-anchor="start">average-length doc: 2.17</text><line class="grid" x1="506.0" y1="75.7" x2="516.0" y2="82.9"/><rect class="s3" x="520.0" y="77.9" width="10" height="10" rx="2"/><text class="t-note" x="536.0" y="86.9" text-anchor="start">long doc (twice the average): 1.98</text><text class="t-tick" x="282.0" y="290.0" text-anchor="middle">times the word occurs in the document (tf)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">tf part of the score</text></svg><figcaption>The term-frequency part of BM25 for 1 to 10 hits of one word, for a short, an average and a long document. The first hit adds the most. After about five hits the curve is almost flat, and it never goes above 2.5. At equal hits, the short document always scores higher.</figcaption></figure>

On the full MATH corpus, the two methods also agree:

```text
== 3. The corpus: MATH train = corpus, MATH test = queries
corpus 7500 problems, test 5000 problems (23.8 s to load)
test subjects: {'Algebra': 1187, 'Counting & Probability': 474, 'Geometry': 479, 'Intermediate Algebra': 903, 'Number Theory': 540, 'Prealgebra': 871, 'Precalculus': 546}
Method 1 (ours): indexed in 1.2 s, 7501 distinct tokens, avgdl 42.2
Method 2 (rank_bm25): indexed in 0.8 s
20 queries: largest score difference 3.6e-12; same top-5 list for 20 of 20
```

## Tokens for math

The paper says its BM25 index "uses a math-aware tokenizer that preserves LaTeX tokens (e.g., \frac, ^{2}) as atomic units". The reason is easy to see in code. A naive tokenizer keeps only letters and digits. The LaTeX command `\frac` becomes the word "frac", and the square in `x^{2}` becomes a lone "2" that looks like any other 2.

```python
MATH_TOKEN = re.compile(r'\\[A-Za-z]+'          # a LaTeX command: \frac, \sqrt, \angle
                        r'|[\^_]\{[^{}]*\}'      # a superscript or subscript group: ^{2}, _{10}
                        r'|[\^_]\w'              # a short one: ^2, _7
                        r'|\d+'                  # a number
                        r'|[A-Za-z]+')           # a word


def tokenize_math(text):
    """Math-aware tokens: every LaTeX command and every ^{...} or _{...} group stays one token."""
    return [t if t.startswith(('\\', '^', '_')) else t.lower() for t in MATH_TOKEN.findall(text)]
```

```text
== 2. Tokenizers on one problem
text: Compute $\frac{1}{2}+x^{2}$ where $x^2 = 9$ and $\angle ABC = 90^\circ$.
naive: ['compute', 'frac', '1', '2', 'x', '2', 'where', 'x', '2', '9', 'and', 'angle', 'abc', '90', 'circ']
math : ['compute', '\\frac', '1', '2', 'x', '^{2}', 'where', 'x', '^2', '9', 'and', '\\angle', 'abc', '90', '\\circ']
```

With the math tokens, a square is no longer a lone "2", and `\angle` is not confused with the English word "angle". Our simple version still has a gap: `^{2}` and `^2` mean the same but become different tokens.

On MATH the difference is too small to count as a gain: [our comparison](harness-the-discovered-retriever.md#the-four-policies-in-code) finds 62.6% against 62.0% examples of the same subject. The harness that the paper's search found uses such a tokenizer.

> [!TAKEAWAYS] Key takeaways
> - **A rare word counts more.** In our example, "remainder" has an idf of 1.0986 and "prime" has 0.3365.
> - **Extra hits saturate.** Three hits beat one hit in a shorter text by only 18%, and the term part never passes 2.5.
> - **Short documents are favoured** at equal hits, because a long document has many words by chance.
> - **BM25 sees words, not meaning.** So the way a text is cut into tokens matters, above all for LaTeX.

## Check yourself

<details><summary>Why does document 1 win, although it has only one matching word?</summary>

Its word, "remainder", is rare. The score is $$1.0986 \times 0.9235 = 1.0145$$. Document 2 has three hits of a common word and gets 0.5044.

</details>

<details><summary>What happens to the score if you set b = 0?</summary>

The length part becomes $$k_1$$ for every document. Long and short documents then get the same value for the same number of hits.

</details>

**Try it yourself.** Compute the term part for two hits in a document of average length. (Answer: $$2 \times 2.5 / (2 + 1.5) = 1.43$$, the second number in the middle line of the output.)

Next: [what the search built on top of BM25](harness-the-discovered-retriever.md).


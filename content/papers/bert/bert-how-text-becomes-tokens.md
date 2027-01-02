---
title: "How Text Becomes Tokens"
description: "The input of BERT: what the paper calls a sentence, how WordPiece cuts words with a greedy rule, what the 30,522 entries of the vocabulary are, and what [CLS] and [SEP] do."
part: 2.3
covers: "§3, Input/Output Representations"
date: 2026-10-04
tags: [bert, nlp, transformers]
---

BERT has never seen the word "embeddings" as one piece. It reads `em`, `##bed`, `##ding`, `##s`. And it reads "playing" as one piece, although the paper draws it as two.

A model can read only entries of a fixed list. So every text must first be cut into pieces of that list. Which pieces, who decides, and what are the odd signs `[CLS]` and `[SEP]` for?

## Input: sentences and sequences {§3}

> [!PAPER] · §3, Input/Output Representations
> [![Input/Output Representations: the input representation can unambiguously represent both a single sentence and a pair of sentences in one token sequence. A sentence can be an arbitrary span of contiguous text, rather than an actual linguistic sentence. A sequence refers to the input token sequence to BERT, which may be a single sentence or two sentences packed together](/img/papers/bert/p2-input.png)](/img/papers/bert/p2-input.png)
>
> **What it says:** one input format must handle both a single sentence and a pair, such as ⟨Question, Answer⟩. In this paper, "a 'sentence' can be an arbitrary span of contiguous text, rather than an actual linguistic sentence". A "sequence" is the whole input: one sentence, or two packed together.
>
> **What it means:**
>
> In everyday speech, a sentence ends with a full stop. In this paper, a "sentence" is any piece of text cut out in one go, and it may be a whole paragraph. A "sequence" is what BERT actually reads: one such piece, or two packed together.
>
> The authors need these words because many tasks come in pairs, such as a question and a passage. One input format handles both cases, so no task needs a second design.

> [!DEFINITION] Contiguous
> Next to each other, without gaps. A contiguous span of text is a piece cut out in one go, from some word to some later word.

## WordPiece: how text becomes tokens {§3}

> [!PAPER] · §3, Input/Output Representations
> [![We use WordPiece embeddings with a 30,000 token vocabulary. The first token of every sequence is always a special classification token [CLS], whose final hidden state is used as the aggregate sequence representation for classification tasks. Sentence pairs are separated with a special token [SEP], and a learned embedding is added to every token indicating whether it belongs to sentence A or sentence B. The input embedding is E, the final hidden vector of [CLS] is C in R to the H, and the final hidden vector of the i-th token is T i in R to the H](/img/papers/bert/p2-wordpiece.png)](/img/papers/bert/p2-wordpiece.png)
>
> **What it says:** (1) "WordPiece embeddings (Wu et al., 2016) with a 30,000 token vocabulary". (2) Every sequence starts with `[CLS]`, whose final vector is "the aggregate sequence representation for classification tasks". (3) Two sentences are separated by `[SEP]`. (4) A "learned embedding" on every token says whether it belongs to sentence A or B. (5) Names: **E** for input embeddings, $$C \in \mathbb{R}^H$$ for the final vector of `[CLS]`, $$T_i \in \mathbb{R}^H$$ for the final vector of token $$i$$.
>
> **What it means:**
>
> This paragraph is short but dense: five ideas in one paragraph. It works like the key on a map. Each symbol is introduced once, and the rest of the paper uses it without explanation.
>
> These are the symbols used in every formula from here to the end of the paper. $$C$$ is the one vector that speaks for the whole input, and each $$T_i$$ speaks for one token. Sentence-level tasks read $$C$$, and token-level tasks read the $$T_i$$.

We take the five ideas one at a time, starting with WordPiece.

> [!DEFINITION] Vocabulary
> The fixed list of all tokens a model knows, each with an id number. Any text must be cut into pieces from this list before the model can read it.

> [!DEFINITION] WordPiece
> A way to cut words into pieces from a fixed vocabulary of about 30,000 entries (Wu et al., 2016, from Google's translation system). Common words are one piece. Rare words are split into smaller pieces; a piece that continues a word starts with `##`. "embeddings" becomes `em ##bed ##ding ##s`. No word is ever "unknown" as long as its characters are in the vocabulary.

Why not just use whole words? Because there are too many: names, typos, technical terms, word forms. A whole-word vocabulary would either be enormous or would map many words to "unknown". Why not single letters? Because sequences would get very long. WordPiece is the middle path: about 30,000 pieces cover everything.

The released tokenizer cuts each word with a simple rule. Its code comment calls it "a greedy longest-match-first algorithm". Take the longest piece at the start of the word that is in the vocabulary. Then repeat on the rest, with `##` in front. Here it is in a few lines of Python:

```python
def wordpiece(word, vocab, unk="[UNK]"):
    pieces, start = [], 0
    while start < len(word):
        end = len(word)
        while end > start:                       # try the longest piece first
            piece = ("##" if start > 0 else "") + word[start:end]
            if piece in vocab:
                break
            end -= 1
        if end == start:                         # not even one character matched
            return [unk]
        pieces.append(piece)
        start = end
    return pieces
```

Before this step, the real tokenizer makes the text lower case, because this is the "uncased" model. It also removes accents, and it splits on spaces and punctuation. We ran our function on every word of pages 1 to 9 of the BERT paper and compared with the real tokenizer:

```text
our WordPiece function vs the real tokenizer, pages 1-9 of the BERT paper:
  8,525 words -> 9,878 pieces (ours), 9,878 pieces (real); identical: True
  distinct words that needed more than one piece: 416
```

Identical, piece for piece. (One detail: the paper's text contains the literal strings `[CLS]`, `[SEP]` and `[MASK]`, which the real tokenizer keeps as special tokens before WordPiece runs. The script removes their brackets so that only the WordPiece step is compared.)

Some real splits:

```text
  playing         -> playing
  likes           -> likes
  embeddings      -> em ##bed ##ding ##s
  unaffable       -> una ##ffa ##ble
  tokenization    -> token ##ization
  bidirectional   -> bid ##ire ##ction ##al
```

Two honest notes. First, the pieces are chosen by frequency, not by meaning: "bidirectional" becomes `bid ##ire ##ction ##al`, which a person would never choose. Second, Figure 2 of the paper shows "playing" split into `play ##ing`, but in the released uncased vocabulary "playing" is a single token. The figure illustrates the idea; it is not the output of the real tokenizer. Even the example in the code comment of the tokenizer differs. It says `un ##aff ##able`, and the released vocabulary gives `una ##ffa ##ble`.

The paper cites Wu et al. (2016) for WordPiece. Their own example shows the idea:

> [!PAPER] Wu et al. (2016), Google's Neural Machine Translation System · §4
> [![The WordPiece example from the Google neural machine translation paper: Jet makers feud over seat width with big orders at stake becomes _J et _makers _fe ud _over _seat _width _with _big _orders _at _stake, where the underscore is a special character added to mark the beginning of a word](/img/papers/bert/p2-ext-wu-wordpiece.png)](/img/papers/bert/p2-ext-wu-wordpiece.png)
>
> **What it says:** in the WordPiece model, built for Google's translation system, "Jet" becomes two pieces, `_J` and `et`, and "feud" becomes `_fe` and `ud`; the other words stay whole. "_" "is a special character added to mark the beginning of a word".
>
> **What it means:**
>
> Think of a box of toy bricks. A few thousand standard bricks can build any shape. WordPiece keeps common words as single bricks and builds rare words from smaller ones.
>
> BERT uses the same idea with the opposite marker: it marks the pieces that *continue* a word (`##`) instead of the ones that start one.

Here is the greedy rule on "embeddings", with the lookups it makes:

```text
18 lookups, 4 pieces: em ##bed ##ding ##s
  embeddings     not in the vocabulary
  embedding      not in the vocabulary
  ...            (6 more misses)
  em             in the vocabulary -> keep
  ##beddings     not in the vocabulary
  ...            (4 more misses)
  ##bed          in the vocabulary -> keep
  ##dings        not in the vocabulary
  ##ding         in the vocabulary -> keep
  ##s            in the vocabulary -> keep
```

<figure class="fig"><svg viewBox="0 0 760 328" role="img" aria-label="WordPiece on the word embeddings, step by step. Each frame tries the longest remaining piece first and shortens it until it is in the vocabulary. It takes 18 lookups to find the four pieces em, ##bed, ##ding and ##s."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Greedy longest-match-first on "embeddings": 18 lookups, 4 pieces</text><rect class="box" x="20.0" y="44.0" width="720.0" height="62.0" rx="12"/><circle class="node on" cx="38.0" cy="62.0" r="11"/><text class="t-note" x="38.0" y="66.5" text-anchor="middle">1</text><text class="t-title" x="56.0" y="67.0" text-anchor="start">try 9 pieces, longest first</text><rect class="box" x="300.0" y="56.0" width="90.0" height="28.0" rx="6"/><text class="t-muted" x="345.0" y="74.5" text-anchor="middle">embeddings</text><line class="bad-line" x1="304.0" y1="70.0" x2="386.0" y2="70.0"/><rect class="box" x="398.0" y="56.0" width="82.4" height="28.0" rx="6"/><text class="t-muted" x="439.2" y="74.5" text-anchor="middle">embedding</text><line class="bad-line" x1="402.0" y1="70.0" x2="476.4" y2="70.0"/><rect class="box-ghost" x="488.4" y="56.0" width="21.6" height="28.0" rx="6"/><text class="t-muted" x="499.2" y="74.5" text-anchor="middle">…</text><rect class="box-3" x="518.0" y="56.0" width="29.2" height="28.0" rx="6"/><text class="t-mono" x="532.6" y="74.5" text-anchor="middle">em</text><text class="t-tick" x="36.0" y="94.0" text-anchor="start">kept so far: em</text><rect class="box" x="20.0" y="114.0" width="720.0" height="62.0" rx="12"/><circle class="node on" cx="38.0" cy="132.0" r="11"/><text class="t-note" x="38.0" y="136.5" text-anchor="middle">2</text><text class="t-title" x="56.0" y="137.0" text-anchor="start">try 6 pieces, longest first</text><rect class="box" x="300.0" y="126.0" width="90.0" height="28.0" rx="6"/><text class="t-muted" x="345.0" y="144.5" text-anchor="middle">##beddings</text><line class="bad-line" x1="304.0" y1="140.0" x2="386.0" y2="140.0"/><rect class="box" x="398.0" y="126.0" width="82.4" height="28.0" rx="6"/><text class="t-muted" x="439.2" y="144.5" text-anchor="middle">##bedding</text><line class="bad-line" x1="402.0" y1="140.0" x2="476.4" y2="140.0"/><rect class="box-ghost" x="488.4" y="126.0" width="21.6" height="28.0" rx="6"/><text class="t-muted" x="499.2" y="144.5" text-anchor="middle">…</text><rect class="box-3" x="518.0" y="126.0" width="52.0" height="28.0" rx="6"/><text class="t-mono" x="544.0" y="144.5" text-anchor="middle">##bed</text><text class="t-tick" x="36.0" y="164.0" text-anchor="start">kept so far: em ##bed</text><rect class="box" x="20.0" y="184.0" width="720.0" height="62.0" rx="12"/><circle class="node on" cx="38.0" cy="202.0" r="11"/><text class="t-note" x="38.0" y="206.5" text-anchor="middle">3</text><text class="t-title" x="56.0" y="207.0" text-anchor="start">try 2 pieces, longest first</text><rect class="box" x="300.0" y="196.0" width="67.2" height="28.0" rx="6"/><text class="t-muted" x="333.6" y="214.5" text-anchor="middle">##dings</text><line class="bad-line" x1="304.0" y1="210.0" x2="363.2" y2="210.0"/><rect class="box-3" x="375.2" y="196.0" width="59.6" height="28.0" rx="6"/><text class="t-mono" x="405.0" y="214.5" text-anchor="middle">##ding</text><text class="t-tick" x="36.0" y="234.0" text-anchor="start">kept so far: em ##bed ##ding</text><rect class="box" x="20.0" y="254.0" width="720.0" height="62.0" rx="12"/><circle class="node on" cx="38.0" cy="272.0" r="11"/><text class="t-note" x="38.0" y="276.5" text-anchor="middle">4</text><text class="t-title" x="56.0" y="277.0" text-anchor="start">try 1 piece, longest first</text><rect class="box-3" x="300.0" y="266.0" width="36.8" height="28.0" rx="6"/><text class="t-mono" x="318.4" y="284.5" text-anchor="middle">##s</text><text class="t-tick" x="36.0" y="304.0" text-anchor="start">kept so far: em ##bed ##ding ##s</text></svg><figcaption>Greedy longest-match-first on "embeddings", in four rounds. Each round tries the longest remaining piece first and shortens it one letter at a time until a piece is in the vocabulary: em, then ##bed, then ##ding, then ##s.</figcaption></figure>

Interesting detail: "embedding" (singular) is not in the vocabulary either, so the plural is not simply `embedding ##s`. The rule is greedy: it never goes back to try a different split, even if a nicer one exists.

## The vocabulary: "30,000" is 30,522 {§3}

The paper says "a 30,000 token vocabulary". The released `vocab.txt` of `bert-base-uncased` has **30,522** lines. We sorted every entry into groups:

| Group | Entries | Examples |
|---|---|---|
| special tokens | 5 | `[PAD]` `[UNK]` `[CLS]` `[SEP]` `[MASK]` |
| unused placeholders | 994 | `[unused0]` `[unused1]` … |
| single characters | 997 | `!` `"` `#` `a` … |
| `##` + one character | 997 | `##s` `##a` `##e` … |
| `##` pieces, longer | 4,831 | `##ing` `##ed` `##er` `##ly` … |
| whole tokens of 2+ characters | 22,698 | `the` `of` `and` `in` … |
| **total** | **30,522** | |

So "30,000" is a round number. 994 entries are empty placeholder slots (`[unused0]` to `[unused993]`) that the paper does not mention, and 5 are special tokens. The special tokens have fixed ids: `[PAD]`=0, `[UNK]`=100, `[CLS]`=101, `[SEP]`=102, `[MASK]`=103.

> [!DEFINITION] [PAD] and [UNK]
> `[PAD]` fills the empty places when several sequences of different lengths are put in one batch. `[UNK]` ("unknown") stands for a piece of text that cannot be built from the vocabulary at all. An example is a character that the vocabulary does not contain.

## [CLS], [SEP] and the two segments {§3}

Back to the paragraph. Two special tokens and one added vector shape every input:

> [!DEFINITION] [CLS]
> "Classification" token. Always the first token of every sequence. It is not a word, so it has no meaning of its own. Through self-attention it can gather information from the whole sequence. Its final vector, **C**, is used for whole-sequence tasks like sentiment or next sentence prediction.

> [!DEFINITION] [SEP]
> "Separator" token. Marks the end of sentence A, and the end of sentence B if there is one.

> [!DEFINITION] Segment embedding
> A learned vector added to every token to say which sentence it belongs to. Tokens of sentence A get the vector $$E_A$$, also `[CLS]` and the first `[SEP]`. Tokens of sentence B get $$E_B$$. There are only two of these vectors in the whole model.

> [!DEFINITION] R to the H
> $$\mathbb{R}^H$$ is the set of all lists of $$H$$ real numbers. $$C \in \mathbb{R}^H$$ just says C is a vector of $$H$$ numbers (768 for BERT-base).

Here is what the real tokenizer makes of the pair from Figure 2, `my dog is cute` and `he likes playing`:

```text
Figure 2 pair ("my dog is cute", "he likes playing"):
  tokens:     [CLS]      my     dog      is    cute   [SEP]      he   likes playing   [SEP]
  ids:          101    2026    3899    2003   10140     102    2002    7777    2652     102
  segment:        A       A       A       A       A       A       B       B       B       B
  position:       0       1       2       3       4       5       6       7       8       9
```

Two things tell the sentences apart, as the paper says. One is the `[SEP]` token between them. The other is the segment row: A for the first six tokens, B for the last four.

<details>
<summary>Run it yourself</summary>

The numbers of this page and of the other pages on the model come from [`bert_part2.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/bert/bert_part2.py). It runs on a CPU in under a minute. It downloads `bert-base-uncased` (about 440 MB) and only the configuration file of `bert-large-uncased`. The WordPiece check reads the BERT paper PDF from `~/.cache/papers/1810.04805.pdf`, which `paper_shots.py` downloads.

```bash
pip install torch transformers pymupdf
python bert_part2.py      # prints the numbers, writes results/part2.json
```

<figure><img src="/img/papers/bert/part2-run.png" alt="Terminal output of bert_part2.py: parameter counts by formula and by the real models, the vocabulary groups, WordPiece splits and the check against the real tokenizer, the Figure 2 pair with ids, segments and positions, the embedding check, the bank cosine similarities, the pooler check and the hand-computed layer" loading="lazy" /><figcaption>The real output of bert_part2.py.</figcaption></figure>

</details>

> [!TIP] Try it yourself
> A toy vocabulary holds `un`, `##h`, `##happ`, `##happi`, `##i`, `##ness` and `##n`. Cut "unhappiness" with the greedy rule. What happens if `##ness` is missing?

<details><summary>The answer</summary>

The longest piece at the start is `un`. Of "happiness", the longest continuing piece is `##happi`. The rest is `##ness`. So the result is `un ##happi ##ness`. Without `##ness`, the rule takes `##n` and then finds nothing for "ess". It never goes back, so the whole word becomes `[UNK]`.

</details>

> [!TAKEAWAYS] Key takeaways
> - **WordPiece** cuts a word with a greedy rule: take the longest piece in the list, then repeat on the rest, with `##` in front.
> - Our few lines of Python gave the same 9,878 pieces as the real tokenizer on pages 1 to 9 of the paper.
> - The paper's "30,000" is a list of **30,522** entries. 994 of them are empty places.
> - Every input starts with `[CLS]`. `[SEP]` closes each text. A segment letter says which of the two texts a token belongs to.

## Check yourself

<details><summary>Why not one entry for each whole word?</summary>

There are too many words: names, typing errors, technical terms. Each missing word would become "unknown". Pieces can build nearly every word.

</details>

<details><summary>What does a "sentence" mean in the paper?</summary>

Any piece of text cut out in one go. It can be a whole paragraph. A "sequence" is what the model reads: one such piece, or two together.

</details>

<details><summary>What is the job of `[CLS]`?</summary>

It stands for no word. Through attention it can collect information from the whole input. Its output vector $$C$$ is used for decisions about the whole input.

</details>

A token is still only an id number. Next: [how do 3899, "sentence A" and "place 2" become one vector?](bert-three-vectors-in-one-out.md)

## The paper and the code

[The BERT paper](https://arxiv.org/abs/1810.04805) · [WordPiece in Google's translation system](https://arxiv.org/abs/1609.08144) · [BERT tokenizer code](https://github.com/google-research/bert/blob/master/tokenization.py) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/bert)


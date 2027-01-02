---
title: "Keep in Bay: Bugs You Can Predict"
description: "A head that has learned keep in mind and keep at bay must also push keep in bay. We derive the mistake from one fraction, and then measure it in a real head."
part: 4.3
covers: "Other Interesting Skip-Trigrams, Skip-Trigram Bugs"
date: 2026-10-17
tags: [interpretability, transformers, skip-trigrams, copying, eigenvalues, circuits]
---

*"You need to keep this in ..."* You think: mind. But when one head of our model reads "keep", it pushes "bay" three times as strongly as "mind".

It is not badly trained. It has learned "keep at bay" and "keep in mind", and it cannot store the two without mixing them. The paper saw this from the shape of the equations, before running any text. This page follows the argument and then tests it.

The setting: a one-layer model holds rules of three words, **[source] ... [destination] → [out]**. In "keep ... in → mind", the source is "keep", the destination is "in", and the out word is "mind". A head stores such a rule in [two separate tables](part-4-one-layer-models.md). One says how much the destination reads the source. The other says what reading the source does to the out words.

## Not only copying {§Other Interesting Skip-Trigrams}

Copying is the most common pattern, but not the only one. The paper lists skip-trigrams for Python, HTML, LaTeX, URLs and English. Two of them:

> [!PAPER] · Other Interesting Skip-Trigrams
> [![Two items of the paper's list: in LaTeX, left ... backslash → right, because every left command needs a matching right command; in English, common phrases like keep ... in → mind, at → bay, under → wraps](/img/papers/circuits/p4-other.png)](/img/papers/circuits/p4-other.png)
>
> **What it says:** in LaTeX, every `\left` needs a matching `\right`, so the model predicts "left … \ → right". In English, the model learns common phrases, such as "keep … [in → mind / at → bay / under → wraps]".
>
> **What it means:**
>
> The LaTeX rule shows how much a skip-trigram can do. The head does not count brackets. It only notices that "left" appeared somewhere earlier and that the current token is a backslash. That is enough to make "right" more likely, and it is right most of the time.
>
> The "keep" phrases are idioms: "keep in mind", "keep at bay", "keep under wraps". The source " keep" can be several tokens back: "keep *these things* in mind". A plain bigram from "in" cannot know which idiom is coming, but a skip-trigram can. Hold on to these three idioms. They are the paper's main example of a bug.

Our model knows the idioms too. "You need to keep this in" gets " mind" with probability 0.64. "You need to keep the dogs at" gets " bay" with probability 0.32, and " bay" is its first choice.

## Skip-trigram bugs {§Skip-Trigram "Bugs"}

> [!PAPER] · Skip-Trigram "Bugs"
> [![The paragraph explaining that one-layer models represent skip-trigrams in a factored form, like a function f(a, b, c) = f1(a, b) f2(a, c), so a head that raises keep ... in mind and keep ... at bay must also raise keep ... in bay and keep ... at mind](/img/papers/circuits/p4-bugs.png)](/img/papers/circuits/p4-bugs.png)
>
> **What it says:** one-layer models store skip-trigrams in a "factored form" split between the QK and OV circuits, "like representing a function $$f(a,b,c)=f_1(a,b)f_2(a,c)$$". "They can't really capture the three way interactions flexibly". A head that raises "keep… in mind" and "keep… at bay" must also raise "keep… in bay" and "keep… at mind". This is a good trade on balance, but "in some sense, a bug".
>
> **What it means:**
>
> Go back to the radio station. The listener controls the volume, but the song is fixed. A head that reads " keep" plays one song: "raise *mind*, raise *bay*, raise *wraps*". It cannot play "mind" for the listener "in" and "bay" for the listener "at".
>
> The function in the paper says the same in symbols. Here $$a$$ is the source, $$b$$ the destination and $$c$$ the out token. The part $$f_1(a,b)$$ is the attention, which depends on source and destination. The part $$f_2(a,c)$$ is the OV entry, which depends on source and out token. No part depends on destination and out token together.
>
> Why accept this? A full table of all three tokens would need $$48{,}262^3$$ entries, about $$10^{14}$$. The factored form needs only two tables of size $$48{,}262^2$$, and they are stored as low-rank products. The model trades some accuracy for an enormous saving.

Let us write the product out. Let $$A^h_{b\leftarrow a}$$ be the attention weight from destination $$b$$ to source $$a$$. Let $$M^h_{c,a}$$ be the entry of the OV circuit for out token $$c$$ and source $$a$$. The push on $$c$$ is

$$
\Delta\,\text{logit}_c(b)=A^h_{b\leftarrow a}\;M^h_{c,a}
$$

Now compare two out tokens, $$c_1$$ and $$c_2$$, at the same destination. Divide one push by the other:

$$
\frac{\Delta\,\text{logit}_{c_2}(b)}{\Delta\,\text{logit}_{c_1}(b)}=\frac{A^h_{b\leftarrow a}\,M^h_{c_2,a}}{A^h_{b\leftarrow a}\,M^h_{c_1,a}}=\frac{M^h_{c_2,a}}{M^h_{c_1,a}}
$$

The attention cancels. The ratio between the two pushes depends only on the source, never on the destination. That is the bug in one line.

**A tiny example.** Let the OV column of " keep" raise " mind" by 2 and " bay" by 6. After " in", the head reads " keep" with weight 0.5. After " at", it reads " keep" with weight 0.8. Then:

<figure class="fig"><svg viewBox="0 0 800 220" role="img" aria-label="Two 2 by 2 tables. On the left, what the text needs: keep in should raise mind, keep at should raise bay. On the right, what one head can give with toy numbers: after in, mind 1.0 and bay 3.0; after at, mind 1.6 and bay 4.8. The ratio of bay to mind is 3.0 in both rows, so the head raises bay after in as well."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">One head = (attention on " keep") × (OV column of " keep")</text><text class="t-note" x="24.0" y="56.0" text-anchor="start">What the text needs</text><text class="t-tick" x="154.0" y="76.0" text-anchor="middle">mind</text><text class="t-tick" x="244.0" y="76.0" text-anchor="middle">bay</text><text class="t-tick" x="94.0" y="112.0" text-anchor="end">keep … in</text><rect class="s1" x="114" y="86" width="80" height="38" rx="5" style="fill-opacity:0.64"/><text class="t-val" x="154.0" y="110.0" text-anchor="middle">high</text><rect class="s2" x="204" y="86" width="80" height="38" rx="5" style="fill-opacity:0.12"/><text class="t-val" x="244.0" y="110.0" text-anchor="middle">low</text><text class="t-tick" x="94.0" y="156.0" text-anchor="end">keep … at</text><rect class="s1" x="114" y="130" width="80" height="38" rx="5" style="fill-opacity:0.12"/><text class="t-val" x="154.0" y="154.0" text-anchor="middle">low</text><rect class="s2" x="204" y="130" width="80" height="38" rx="5" style="fill-opacity:0.64"/><text class="t-val" x="244.0" y="154.0" text-anchor="middle">high</text><text class="t-note" x="420.0" y="56.0" text-anchor="start">What one head can give (toy numbers)</text><text class="t-tick" x="550.0" y="76.0" text-anchor="middle">mind</text><text class="t-tick" x="640.0" y="76.0" text-anchor="middle">bay</text><text class="t-tick" x="490.0" y="112.0" text-anchor="end">keep … in</text><rect class="s1" x="510" y="86" width="80" height="38" rx="5" style="fill-opacity:0.25"/><text class="t-val" x="550.0" y="110.0" text-anchor="middle">1.0</text><rect class="s2" x="600" y="86" width="80" height="38" rx="5" style="fill-opacity:0.51"/><text class="t-val" x="640.0" y="110.0" text-anchor="middle">3.0</text><text class="t-tick" x="490.0" y="156.0" text-anchor="end">keep … at</text><rect class="s1" x="510" y="130" width="80" height="38" rx="5" style="fill-opacity:0.33"/><text class="t-val" x="550.0" y="154.0" text-anchor="middle">1.6</text><rect class="s2" x="600" y="130" width="80" height="38" rx="5" style="fill-opacity:0.74"/><text class="t-val" x="640.0" y="154.0" text-anchor="middle">4.8</text><text class="t-muted" x="420.0" y="186.0" text-anchor="start">attention on keep: in 0.5, at 0.8;  OV: mind 2, bay 6</text><text class="t-muted" x="420.0" y="206.0" text-anchor="start">bay / mind = 3.0 in both rows: bay wins after "in" too</text></svg><figcaption>Left: what the text needs. After "keep ... in", mind should be high and bay low; after "keep ... at", the other way round. Right: what one head gives with toy numbers. After "in": mind 0.5 × 2 = 1.0 and bay 0.5 × 6 = 3.0. After "at": mind 1.6 and bay 4.8. Bay is three times mind in both rows.</figcaption></figure>

The head can change how loud it is, but not which idiom it prefers. If it is tuned for "keep at bay", it also says "bay" after "keep in".

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tc_volume"></div><figcaption>Two last words, two possible next words. The text needs high towers on one diagonal. One head can only make a whole row louder, so bay stays three times as high as mind in both. Switch between the two pictures.</figcaption></figure>

### Two heads can do what one cannot

Write the pushes as a small table, with one row for each destination and one column for each out word. One head gives

$$
\begin{matrix}&\text{mind}&\text{bay}\\\text{in}&1.0&3.0\\\text{at}&1.6&4.8\end{matrix}
$$

The second row is the first row times 1.6. This is always so for one head and one source: each row is the same song at another volume. Such a table has rank 1.

The text needs another kind of table: "mind" high only after "in", and "bay" high only after "at". No row is a multiple of the other, so one head cannot hold it. But two heads can. Let head A read " keep" only from " in", with weight 0.5, and raise only " mind", by 4. Let head B read " keep" only from " at", with weight 0.8, and raise only " bay", by 6. Their pushes add up:

$$
\begin{matrix}&\text{mind}&\text{bay}\\\text{in}&0.5\times4=2.0&0\\\text{at}&0&0.8\times6=4.8\end{matrix}
$$

So each exact idiom costs a head. A model has few heads and many idioms, and it prefers the cheap form with the bugs.

> [!PAPER] · Skip-Trigram "Bugs"
> [![The paper's table of bugs: source Pixmap gives the correct Pixmap and QCanvas but also the bug PCanvas; source Lloyd gives Lloyd and Catherine but also Cloyd and Latherine; source keep gives keep in mind, keep at bay and keep under wraps but also keep in bay, keep at wraps and keep under mind](/img/papers/circuits/p4-fig-bugs.png)](/img/papers/circuits/p4-fig-bugs.png)
>
> **What it says:** three sources with their "correct" and "bug" skip-trigrams. " Pixmap" gives "Pixmap" and "QCanvas", but also "PCanvas". " Lloyd" gives "Lloyd" and "Catherine", but also "Cloyd" and "Latherine". " keep" gives "in mind", "at bay" and "under wraps", but also "in bay", "at wraps" and "under mind".
>
> **What it means:**
>
> Each row is one head and one source. The middle columns are the two cards: the destinations it reads from, and the out tokens it raises. The bug column mixes them: any destination with any out token.
>
> "Latherine" is a lovely bug. The paper guesses that the text was about Catherine Lloyd Burns. The head learned to raise "loyd" after "L" and "atherine" after "C". But it cannot keep the two apart. After "L" it raises "atherine" a little too.

**On the real model.** Our head 0.2 has exactly the paper's " keep" row. Here is its OV column for " keep" and its QK column for " keep":

```text
== 5. A SKIP-TRIGRAM BUG: head 0.2 and " keep"
  OV column " keep": {' mind': 3.64, ' bay': 8.89, ' toes': 6.55, ' wraps': 2.71, ' forefront': 9.41}  (median over all tokens -0.09); top [' forefront', ' bay', '\n                   ', ' foreseeable', ' toes', ' slipping']
  QK column " keep": {' in': 1.78, ' at': 2.77, ' on': 1.74, ' under': 1.51, ' going': 3.58}  (median 0.12); top destinations [' looking', ' going', ' coming', ' searching', ' trying', ' happy']
```

The OV column is a list of idiom endings: "in the forefront", "at bay", "on your toes", "in mind", "under wraps". The typical entry is about zero, and these sit far above it. The QK column likes " in", " at", " on" and " under", and even more " going" and " looking" ("keep going", "keep looking").

Now the bug. We ran two prompts and measured what head 0.2 adds through the " keep" position alone:

```text
  'You need to keep this in': head 0.2 puts 0.27 on " keep"; through " keep" it pushes mind +1.78, bay +5.28  (ratio bay/mind 2.96); whole head: mind +3.17, bay +4.76
      whole model: p(mind) = 0.6416, p(bay) = 0.000014; top 3 [' mind', ' the', ' your']; head 0.7 pushes mind +4.45
  'You need to keep the dogs at': head 0.2 puts 0.38 on " keep"; through " keep" it pushes mind +2.43, bay +7.19  (ratio bay/mind 2.96); whole head: mind +2.49, bay +7.49
      whole model: p(mind) = 0.0000, p(bay) = 0.318783; top 3 [' bay', ' the', ' home']; head 0.7 pushes mind +2.03
```

<figure class="fig"><svg viewBox="0 0 800 252" role="img" aria-label="Bars for two prompts. In You need to keep this in, head 0.2 reads keep with weight 0.27 and pushes mind by 1.78 and bay by 5.28. In You need to keep the dogs at, it reads keep with weight 0.38 and pushes mind by 2.43 and bay by 7.19. The ratio of bay to mind is 2.96 in both."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="24.0" y="26.0" text-anchor="start">Head 0.2, through the source " keep": push on the logits of " mind" and " bay"</text><text class="t-note" x="24.0" y="60.0" text-anchor="start">"You need to keep this in"  (head 0.2 puts 0.27 of its attention on " keep")</text><text class="t-tick" x="100.0" y="89.0" text-anchor="end">mind</text><g class="mark"><title> mind: +1.78</title><rect class="s1" x="110" y="75" width="124.0" height="20" rx="3"/></g><text class="t-val" x="240.0" y="90.0" text-anchor="start">+1.78</text><text class="t-tick" x="100.0" y="119.0" text-anchor="end">bay</text><g class="mark"><title> bay: +5.28</title><rect class="s2" x="110" y="105" width="367.0" height="20" rx="3"/></g><text class="t-val" x="483.0" y="120.0" text-anchor="start">+5.28</text><text class="t-note" x="700.0" y="102.0" text-anchor="middle">bay / mind = 2.96</text><text class="t-note" x="24.0" y="156.0" text-anchor="start">"You need to keep the dogs at"  (head 0.2 puts 0.38 of its attention on " keep")</text><text class="t-tick" x="100.0" y="185.0" text-anchor="end">mind</text><g class="mark"><title> mind: +2.43</title><rect class="s1" x="110" y="171" width="168.9" height="20" rx="3"/></g><text class="t-val" x="284.9" y="186.0" text-anchor="start">+2.43</text><text class="t-tick" x="100.0" y="215.0" text-anchor="end">bay</text><g class="mark"><title> bay: +7.19</title><rect class="s2" x="110" y="201" width="500.0" height="20" rx="3"/></g><text class="t-val" x="616.0" y="216.0" text-anchor="start">+7.19</text><text class="t-note" x="700.0" y="198.0" text-anchor="middle">bay / mind = 2.96</text></svg><figcaption>Head 0.2's push through the source " keep". In "You need to keep this in", it reads keep with weight 0.27 and pushes mind by 1.78 and bay by 5.28. In "You need to keep the dogs at", it reads keep with weight 0.38 and pushes mind by 2.43 and bay by 7.19. The ratio bay / mind is 2.96 in both prompts.</figcaption></figure>

This is the factored form, with real numbers. The ratio of the two pushes is 2.96 in both prompts. It must be equal: " keep" stands at the same place in both, so the head reads the same vector. (The table above gives $$8.89/3.64=2.44$$. It leaves out the position vector, which lowers the push on " mind".)

The destination changed the volume (0.27 or 0.38), but not the song. After "keep this in", the head raises the wrong idiom through " keep": " bay" by 5.28 and " mind" by only 1.78. It reads other tokens too, and in total it gives " bay" 4.76 and " mind" 3.17.

Yet the whole model gets it right: " mind" has probability 0.64 and " bay" only 0.000014. Other paths fix the bug. The bigram table knows that "in mind" is common and "in bay" is rare. Head 0.7 also pushes " mind" by 4.45. This is the "fungibility" warning in action: to judge one head, you must look at the rest of the model too.

The paper calls these bugs an early example of "using interpretability to understand model failures". The mistake was predicted from the shape of the weights, before running any text. Our run adds one detail: the bug is real in the head, but the rest of the model can hide it.

> [!TAKEAWAYS]
> - One head stores a rule as a product: $$f(a,b,c)=f_1(a,b)\,f_2(a,c)$$. Nothing in it depends on destination and out word together.
> - So the ratio of two pushes depends only on the source. The destination sets the volume, not the song.
> - Through " keep", our head 0.2 pushes " bay" 2.96 times as much as " mind", after "keep this in" and after "keep the dogs at".
> - Two heads can store two idioms cleanly. One head cannot.
> - The bug is in the head. In the whole model, other paths hide it: " mind" still gets probability 0.64.

## Check yourself

<details>
<summary>Why does the attention weight cancel in the ratio?</summary>

Both pushes come from the same source and the same destination, so both have the same weight in front.

</details>

<details>
<summary>The head is wrong after "keep this in", but the model is right. How?</summary>

Other terms add their votes. The direct path knows that "in bay" is rare, and head 0.7 pushes " mind" by 4.45.

</details>

<details>
<summary>Why does a model accept such bugs?</summary>

A table for all triples would need about $$10^{14}$$ entries. Two tables of pairs are far smaller, and they are right most of the time.

</details>

**Try it yourself.** A head's OV column for " keep" raises " mind" by 2 and " wraps" by 3. After " under" it reads " keep" with weight 0.6. Compute both pushes. Which one wins after " in", if the weight there is 0.1?

(1.2 and 1.8. " wraps" wins again, 0.3 to 0.2.)

Next: reading single entries is slow. Is there [one number that tells you whether a head copies](circuits-eigenvalues-find-copying.md)?

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Skip-Trigram Bugs" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)


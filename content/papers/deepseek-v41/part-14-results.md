---
title: "Results: Strong Hands, Fewer Facts"
description: "We read each results table of the paper and count for ourselves. A smaller model that works better with tools, knows fewer facts, and depends on the program around it."
part: 14
covers: "§4.3, §5.3.1, §5.3.2, §5.3.4, Tables 1, 3, 4 and 5, Figure 6, Appendix B.1"
date: 2027-01-02
tags: [deepseek, evaluation, benchmarks, agents, llm]
---

Imagine a school report with only one line: "A very good student."

You would be pleased, and you would know nothing. Good at what? Compared with whom? In which room, with which helpers?

The results of a model are often told like this one line. The tables behind them are much more interesting. Let us read them as a careful parent reads a report.

## Three questions first

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="Three questions to ask about each table: who made the test, what stood around the model, and how many tries."><path class="sk-f2" d="M32 40L178 40Q190 40 190 52L190 138Q190 150 178 150L32 150Q20 150 20 138L20 52Q20 40 32 40Z"/><path class="sk-l2" d="M29.8 38.6 C63.1 41.3, 90.5 41, 176.3 38.6 M31.4 39.8 C82 41.6, 134.7 41.6, 177.9 39.2 M178 40 C185.1 38.6, 189.7 43.7, 190.5 53.7 M178.7 40.6 C188.4 39.5, 190.5 43.7, 190.7 54.2 M190 53.9 C190.9 80.4, 191.5 105.3, 189.6 140 M189.3 52.1 C188.5 75.6, 189.8 97.4, 190.4 138.9 M190 138 C188.6 145.7, 185.1 149.9, 176.7 152.2 M191.3 138.6 C188.9 144.7, 183.5 151, 175.7 147.7 M178.2 149.5 C125.7 151.9, 69.8 150.2, 34.2 151.3 M177 151 C143.1 149.4, 106.9 149.8, 33 149.8 M32 150 C25.6 151.8, 22 145.5, 18.3 136.6 M33.5 148.3 C24.5 152.1, 19 147.1, 22.3 139.2 M19.6 139.7 C22.1 107.7, 21.7 82.8, 20.4 53.3 M19.5 136.9 C18.9 105.4, 19.4 74.6, 20.3 52.6 M20 52 C20.7 45.7, 24.5 38.4, 33.3 38 M20.8 53.6 C21.5 43.3, 24.8 40.8, 33.6 41.7 M32 40 C32 40, 32 40, 32 40 M32 40 C32 40, 32 40, 32 40"/><text class="sk-t sk-b" x="105" y="76.2" font-size="20" text-anchor="middle">who?</text><text class="sk-t" x="105" y="101.8" font-size="20" text-anchor="middle">own test or</text><text class="sk-t" x="105" y="127.4" font-size="20" text-anchor="middle">outside test</text><path class="sk-f1" d="M227 40L373 40Q385 40 385 52L385 138Q385 150 373 150L227 150Q215 150 215 138L215 52Q215 40 227 40Z"/><path class="sk-l1" d="M227.9 41.9 C255.6 38, 287.1 39, 372.6 41.3 M226.8 39 C281.7 38.6, 334.9 40.2, 373.4 38.9 M373 40 C382.8 38.1, 385 42.7, 385.9 50.5 M372.8 40.4 C379.8 41.2, 383.8 44.7, 386.1 53.4 M385.3 50.1 C384 73, 385.3 93.5, 383 140 M385.3 52.3 C385.2 71.4, 384.5 89, 384 137.9 M385 138 C385.7 144, 379.6 152.1, 371.8 149.7 M386.1 136.5 C386.3 146.3, 380.7 150.1, 372.9 152 M371.6 150.4 C316.5 149.3, 258.7 151.1, 229.2 151.7 M373.6 151 C333.2 150.4, 291.3 149.9, 227 149.9 M227 150 C221.1 149.9, 217 143.9, 216.5 136.1 M225.3 148.4 C219.9 151.3, 214.9 146.9, 213.6 136.8 M213.6 136.5 C214.7 113.6, 215.5 86.8, 215.8 53.8 M215.2 137.5 C214.7 113.5, 214 90, 214.9 51.2 M215 52 C216.1 41.8, 220.6 39.1, 225.6 39.9 M216.2 52.9 C216.4 42.1, 218.1 38.4, 227 39.5 M227 40 C227 40, 227 40, 227 40 M227 40 C227 40, 227 40, 227 40"/><text class="sk-t sk-b" x="300" y="76.2" font-size="20" text-anchor="middle">with what?</text><text class="sk-t" x="300" y="101.8" font-size="20" text-anchor="middle">the program</text><text class="sk-t" x="300" y="127.4" font-size="20" text-anchor="middle">around it</text><path class="sk-f3" d="M422 40L568 40Q580 40 580 52L580 138Q580 150 568 150L422 150Q410 150 410 138L410 52Q410 40 422 40Z"/><path class="sk-l3" d="M421.7 40.7 C452.4 38.7, 479.3 40.8, 568.9 39.5 M422.2 40.4 C479.2 39.5, 537.4 40.4, 568.9 40.9 M568 40 C576.1 42, 580.3 46.1, 581.3 51.7 M567 40.1 C576.2 37.9, 582.1 45.7, 581.6 52.7 M580.6 50.7 C581.5 82.9, 579.1 116.2, 580.8 140 M579 52.5 C579.7 84.4, 579.1 117.2, 579.9 136.9 M580 138 C578.3 146.8, 574.2 149.8, 566.9 151.6 M581 138.8 C578.6 147.9, 577.9 149.2, 570.1 151.3 M569.5 151.3 C536.4 150.5, 505.9 151.5, 424.2 147.8 M568 151 C523.4 149.1, 477.8 150, 421.1 150.1 M422 150 C412.3 148, 412 146.6, 410.4 140 M421.4 148.4 C415.4 150.5, 410.8 146.7, 410.1 139.5 M411.9 137.7 C407.3 115.1, 409.3 95.3, 411.2 49.9 M410.9 138.2 C410.5 104.4, 410.8 71, 409.5 52.1 M410 52 C411.5 42.4, 412.2 39.8, 422.4 41.8 M411.7 52.2 C411.2 46, 416.5 41.1, 420.4 42.2 M422 40 C422 40, 422 40, 422 40 M422 40 C422 40, 422 40, 422 40"/><text class="sk-t sk-b" x="495" y="76.2" font-size="20" text-anchor="middle">how often?</text><text class="sk-t" x="495" y="101.8" font-size="20" text-anchor="middle">chance makes</text><text class="sk-t" x="495" y="127.4" font-size="20" text-anchor="middle">scores shake</text><text class="sk-t" x="300" y="214" font-size="23" text-anchor="middle">three questions for each table</text><text class="sk-t" x="300" y="252" font-size="20" text-anchor="middle">then look for the largest number</text></svg><figcaption>Ask these before you look for the largest number.</figcaption></figure>

1. **Who made the test?** If the makers of a model test it themselves, can others get the same questions and repeat the test?
2. **What stood around the model?** An agent needs a program that gives it tools.
3. **How many tries?** A score is a sample, and samples shake.

## Before the practice {§4.3}

A **base model** has learned mainly by predicting the next token of texts. The special practice in answering questions and using tools comes later and is called **post-training**. First we look at the scores before it.

> [!PAPER] · Table 1 · page 24
> [![Table 1: three base models on 20 tests](/img/papers/deepseek-v41/p14-table1.png)](/img/papers/deepseek-v41/p14-table1.png)
>
> **What it says:** all three were tested in "our internal framework". Scores with a gap "not exceeding 0.3 are considered to be at the same level".
>
> **What it means:**
>
> The top lines matter. V4-Pro uses 49 billion weights for each token. V4.1-Flash uses 8 billion while it reads and 16 billion while it writes. So this is a small model against a large one.

We counted the 16 text tests with the rule of the paper:

| V4.1-Flash against | higher | same | lower |
|---|---|---|---|
| V4-Flash | 11 | 1 | 4 |
| V4-Pro | 4 | 0 | 12 |

<figure class="fig"><svg viewBox="0 0 640 390" role="img" aria-label="Four tests are higher for V4.1-Flash, by 0.4 to 2.6 points. Twelve are lower, from 0.8 to 12.9 points. The largest gap is SimpleQA."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">V4.1-Flash against V4-Pro before post-training, in points</text><line class="axis" x1="480" x2="480" y1="36" y2="380"/><text class="t-tick" x="20.0" y="56.0" text-anchor="start">HumanEval</text><g class="mark"><title>HumanEval: +2.6</title><rect class="s1" x="480.0" y="44" width="62.4" height="15" rx="2"/></g><text class="t-tick" x="547.4" y="56.0" text-anchor="start">+2.6</text><text class="t-tick" x="20.0" y="77.0" text-anchor="start">BigCodeBench</text><g class="mark"><title>BigCodeBench: +1.4</title><rect class="s1" x="480.0" y="65" width="33.6" height="15" rx="2"/></g><text class="t-tick" x="518.6" y="77.0" text-anchor="start">+1.4</text><text class="t-tick" x="20.0" y="98.0" text-anchor="start">MMLU-Pro</text><g class="mark"><title>MMLU-Pro: +0.6</title><rect class="s1" x="480.0" y="86" width="14.4" height="15" rx="2"/></g><text class="t-tick" x="499.4" y="98.0" text-anchor="start">+0.6</text><text class="t-tick" x="20.0" y="119.0" text-anchor="start">GSM8K</text><g class="mark"><title>GSM8K: +0.4</title><rect class="s1" x="480.0" y="107" width="9.6" height="15" rx="2"/></g><text class="t-tick" x="494.6" y="119.0" text-anchor="start">+0.4</text><text class="t-tick" x="20.0" y="140.0" text-anchor="start">SuperGPQA</text><g class="mark"><title>SuperGPQA: -0.8</title><rect class="s2" x="460.8" y="128" width="19.2" height="15" rx="2"/></g><text class="t-tick" x="455.8" y="140.0" text-anchor="end">-0.8</text><text class="t-tick" x="20.0" y="161.0" text-anchor="start">HellaSwag</text><g class="mark"><title>HellaSwag: -0.8</title><rect class="s2" x="460.8" y="149" width="19.2" height="15" rx="2"/></g><text class="t-tick" x="455.8" y="161.0" text-anchor="end">-0.8</text><text class="t-tick" x="20.0" y="182.0" text-anchor="start">DROP</text><g class="mark"><title>DROP: -0.8</title><rect class="s2" x="460.8" y="170" width="19.2" height="15" rx="2"/></g><text class="t-tick" x="455.8" y="182.0" text-anchor="end">-0.8</text><text class="t-tick" x="20.0" y="203.0" text-anchor="start">C-Eval</text><g class="mark"><title>C-Eval: -1.0</title><rect class="s2" x="456.0" y="191" width="24.0" height="15" rx="2"/></g><text class="t-tick" x="451.0" y="203.0" text-anchor="end">-1.0</text><text class="t-tick" x="20.0" y="224.0" text-anchor="start">AGIEval</text><g class="mark"><title>AGIEval: -1.0</title><rect class="s2" x="456.0" y="212" width="24.0" height="15" rx="2"/></g><text class="t-tick" x="451.0" y="224.0" text-anchor="end">-1.0</text><text class="t-tick" x="20.0" y="245.0" text-anchor="start">BBH</text><g class="mark"><title>BBH: -1.4</title><rect class="s2" x="446.4" y="233" width="33.6" height="15" rx="2"/></g><text class="t-tick" x="441.4" y="245.0" text-anchor="end">-1.4</text><text class="t-tick" x="20.0" y="266.0" text-anchor="start">BBEH</text><g class="mark"><title>BBEH: -2.6</title><rect class="s2" x="417.6" y="254" width="62.4" height="15" rx="2"/></g><text class="t-tick" x="412.6" y="266.0" text-anchor="end">-2.6</text><text class="t-tick" x="20.0" y="287.0" text-anchor="start">MATH</text><g class="mark"><title>MATH: -3.4</title><rect class="s2" x="398.4" y="275" width="81.6" height="15" rx="2"/></g><text class="t-tick" x="393.4" y="287.0" text-anchor="end">-3.4</text><text class="t-tick" x="20.0" y="308.0" text-anchor="start">MGSM</text><g class="mark"><title>MGSM: -4.2</title><rect class="s2" x="379.2" y="296" width="100.8" height="15" rx="2"/></g><text class="t-tick" x="374.2" y="308.0" text-anchor="end">-4.2</text><text class="t-tick" x="20.0" y="329.0" text-anchor="start">MultiLoKo</text><g class="mark"><title>MultiLoKo: -5.4</title><rect class="s2" x="350.4" y="317" width="129.6" height="15" rx="2"/></g><text class="t-tick" x="345.4" y="329.0" text-anchor="end">-5.4</text><text class="t-tick" x="20.0" y="350.0" text-anchor="start">LongBench-V2</text><g class="mark"><title>LongBench-V2: -6.3</title><rect class="s2" x="328.8" y="338" width="151.2" height="15" rx="2"/></g><text class="t-tick" x="323.8" y="350.0" text-anchor="end">-6.3</text><text class="t-tick" x="20.0" y="371.0" text-anchor="start">Simple-QA verified</text><g class="mark"><title>Simple-QA verified: -12.9</title><rect class="s2" x="170.4" y="359" width="309.6" height="15" rx="2"/></g><text class="t-tick" x="165.4" y="371.0" text-anchor="end">-12.9</text></svg><figcaption>Each bar is one test. To the right, the small new model is better. To the left, the large old one.</figcaption></figure>

The text of the paper calls the new model "fully on par with its predecessors". The table says it more exactly. Against the older small model, it is mostly better. Against the large one, it is ahead in code, close in many tests, and far behind in SimpleQA Verified: 42.3 against 55.2.

SimpleQA Verified asks for facts. Facts must be stored in weights, and the main part of V4-Pro has about three times as many: 1,600 billion against 552 billion. That may be the reason, but the table does not prove it. The lookup tables of [Part 8](part-8-look-up-and-guess-ahead.md), with 196 billion more, did not close this gap.

## How surprising is a text? {§4.3.2}

> [!PAPER] · §4.3.2 · page 24
> [![A test on internal texts](/img/papers/deepseek-v41/p14-base.png)](/img/papers/deepseek-v41/p14-base.png)
>
> **What it says:** the authors ran "perplexity tests on dedicated internal corpora": internal documents, "proprietary code repositories" and academic texts. They count bits for each byte, "with lower values indicating better performance".
>
> **What it means:**
>
> There are no questions in this test. The model reads a text, and at each place we look at how surprised it is by what really comes next. Texts that were kept apart are good for this, since the model should not have seen them.

The unit needs a word of explanation. A model's surprise is the negative logarithm of the chance that it gave to the right token. To compare models with different tokens, divide by the number of bytes. Dividing by $$\ln 2$$ turns the natural logarithm into bits:

$$
\text{BPB} = \frac{\text{total surprise}}{\ln 2 \times \text{number of bytes}}
$$

Here is an example from this series. The tiny model of [Part 4](part-4-one-memory-for-many-layers.md) reads single bytes. In one of its runs, the average surprise is 1.428. So it needs $$1.428 / 0.693 = 2.06$$ bits for each byte. The models in the paper need between 0.14 and 0.62, though on other texts.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="Bits for each byte. The model reads a text and must be told each next letter. A good guesser needs little help."><text class="sk-t sk-b" x="300" y="34" font-size="26" text-anchor="middle">the archive is op_</text><path class="sk-f3" d="M52 70L268 70Q280 70 280 82L280 148Q280 160 268 160L52 160Q40 160 40 148L40 82Q40 70 52 70Z"/><path class="sk-l3" d="M50.1 68.8 C96.9 71.6, 138.5 71.3, 266.5 68.8 M51.5 69.9 C126.6 72.1, 203.5 72.2, 267.9 69.3 M268 70 C275.1 68.6, 279.7 73.7, 280.5 83.7 M268.7 70.6 C278.4 69.5, 280.5 73.7, 280.7 84.2 M280 83.9 C280.8 104.2, 281.4 122.9, 279.6 150 M279.3 82.1 C278.7 100.2, 280 116.7, 280.4 148.9 M280 148 C278.6 155.7, 275.1 159.9, 266.7 162.2 M281.3 148.6 C278.9 154.7, 273.5 161, 265.7 157.7 M268.1 159.6 C190 162.2, 108.9 160.7, 53.9 161.1 M267.1 160.9 C216.1 159.2, 163 159.6, 52.9 159.8 M52 160 C45.6 161.8, 42 155.5, 38.3 146.6 M53.5 158.3 C44.5 162.1, 39 157.1, 42.3 149.2 M39.6 149.7 C42.1 124.3, 41.7 106.1, 40.4 83.3 M39.5 146.9 C39.1 122.8, 39.6 99.4, 40.3 82.6 M40 82 C40.7 75.7, 44.5 68.4, 53.3 68 M40.8 83.6 C41.5 73.3, 44.8 70.8, 53.6 71.7 M52 70 C52 70, 52 70, 52 70 M52 70 C52 70, 52 70, 52 70"/><text class="sk-t sk-b" x="160" y="109" font-size="20" text-anchor="middle">good guesser</text><text class="sk-t" x="160" y="134.6" font-size="20" text-anchor="middle">e! (nearly sure)</text><path class="sk-f2" d="M332 70L548 70Q560 70 560 82L560 148Q560 160 548 160L332 160Q320 160 320 148L320 82Q320 70 332 70Z"/><path class="sk-l2" d="M332.8 71.6 C374.7 67.8, 419.9 68.6, 547.7 71.1 M331.8 69.2 C412.6 68.4, 491.9 69.8, 548.3 69.1 M548 70 C557.8 68.1, 560 72.7, 560.9 80.5 M547.8 70.4 C554.8 71.2, 558.8 74.7, 561.1 83.4 M560.3 80.1 C558.8 98.3, 560.1 114, 558 150 M560.3 82.3 C560.2 97, 559.5 110.2, 559 147.9 M560 148 C560.7 154, 554.6 162.1, 546.8 159.7 M561.1 146.5 C561.3 156.3, 555.7 160.1, 547.9 162 M546.8 160.3 C464.2 159.2, 379.4 160.7, 333.9 161.5 M548.5 160.9 C488.8 160.2, 427.6 159.7, 332 159.9 M332 160 C326.1 159.9, 322 153.9, 321.5 146.1 M330.3 158.4 C324.9 161.3, 319.9 156.9, 318.6 146.8 M318.6 146.5 C319.8 129.5, 320.6 108.6, 320.8 83.8 M320.2 147.5 C319.8 129.1, 319.1 111.2, 319.9 81.2 M320 82 C321.1 71.8, 325.6 69.1, 330.6 69.9 M321.2 82.9 C321.4 72.1, 323.1 68.4, 332 69.5 M332 70 C332 70, 332 70, 332 70 M332 70 C332 70, 332 70, 332 70"/><text class="sk-t sk-b" x="440" y="109" font-size="20" text-anchor="middle">poor guesser</text><text class="sk-t" x="440" y="134.6" font-size="20" text-anchor="middle">e? i? a? (no idea)</text><text class="sk-t sk-c3" x="160" y="194" font-size="22" text-anchor="middle">needs 0.4 bits</text><text class="sk-t sk-c2" x="440" y="194" font-size="22" text-anchor="middle">needs 2 bits</text><text class="sk-t" x="300" y="258" font-size="21" text-anchor="middle">fewer bits: the text is less of a surprise</text></svg><figcaption>The next letter is e. Who gave it a chance of 25%, one in four, needs 2 bits. Who gave it 76% needs only 0.4.</figcaption></figure>

> [!PAPER] · Figure 6 · page 25
> [![Figure 6: bits for each byte on three kinds of text](/img/papers/deepseek-v41/p14-figure6.png)](/img/papers/deepseek-v41/p14-figure6.png)
>
> **What it says:** the new base model has the "lowest BPB on all tasks".
>
> **What it means:**
>
> Here the small model beats the large one, in all three groups. Code needs few bits because it is regular.

In percent, from the numbers on the bars:

$$
\frac{0.564}{0.59} - 1 = -4.4\%
$$

| Texts | against V4-Flash | against V4-Pro |
|---|---|---|
| internal documents | −8.6% | −4.4% |
| internal code | −7.6% | −3.4% |
| academic texts | −12.7% | −8.0% |

The introduction of the paper compares with V4-Pro and speaks of improvements of 5% to 10%. The bars give a somewhat lower range there: 3.4% to 8.0%. Against V4-Flash it is 7.6% to 12.7%. And nobody outside can repeat this test, because the texts are internal.

## After the practice {§5.3.2}

> [!PAPER] · Table 3 · page 33
> [![Table 3: seven models on 19 tests](/img/papers/deepseek-v41/p14-table3.png)](/img/papers/deepseek-v41/p14-table3.png)
>
> **What it says:** V4.1-Flash at its largest effort, against four models of other makers and its two predecessors. Bold is the best in a row, "the second-best results are underlined".
>
> **What it means:**
>
> The first two columns are closed models: nobody can download them. The next two are open models of other makers. A dash means that there is no value.

We counted again. This time the highest printed score wins the row, however small the lead:

[![Terminal: who wins in which table](/img/papers/deepseek-v41/v41_part14_tables-run.png)](/img/papers/deepseek-v41/v41_part14_tables-run.png)

- V4.1-Flash has the best value in the table in 8 of 19 rows. One of these is a tie, and in some rows other makers have no value.
- It has the best value of the open models in 16 of 19, again with one tie.
- V4-Pro has a value in 16 rows. V4.1-Flash is higher in 14 of them and lower in 2: GPQA Diamond, and the questions of HLE that have only text (39.1 against 42.7). Both ask hard questions from science.

So the large model keeps a lead in a few tests with questions. In the tests with work to do, the well-trained small one wins.

> [!PAPER] · §5.3.2 · page 33
> [![The jump on agent tests](/img/papers/deepseek-v41/p14-gain.png)](/img/papers/deepseek-v41/p14-gain.png)
>
> **What it says:** on DeepSWE, the model "reaches 74.2% pass rate", from 54.4% for V4-Flash. It is "substantially closing the gap with frontier closed-source models".
>
> **What it means:**
>
> Twenty points in one generation are a lot. But the gap is not closed everywhere. On Terminal-Bench 4.0, the best closed model has 51.8 and V4.1-Flash 31.2. On NL2Repo-Bench it is 75.3 against 65.4.

## Is 74.2 more than 74.0?

DeepSWE gives an agent new tasks in real software projects. If 3 of 8 tries solve a task, the task counts 37.5%, and the score is the average of all tasks. The best closed model has 74.0%. Is V4.1-Flash better? Let us ask how much such a number shakes.

A score is a share of successes. If the true share is $$p$$ and we make $$n$$ independent tries, the usual error is

$$
\sqrt{\frac{p(1-p)}{n}}
$$

Suppose there were 800 tries. Then, for $$p = 0.742$$:

$$
\sqrt{\frac{0.742 \times 0.258}{800}} = 0.0155
$$

So about 1.5 points. In 95 of 100 cases, the measured value lies within two such errors. We also let a program make this test 100,000 times, with a true share of 74.2%. In 95 of 100 cases, the score was between 71.1% and 77.2%.

For the difference of two independent scores, the error is $$\sqrt{1.55^2 + 1.55^2} \approx 2.2$$ points. So with 800 tries, a lead of 0.2 points says nothing. A lead of 20 points does.

The 800 is our assumption. The paper tells how many samples it takes for each task, which is 8 on this test, but not how many tasks there are. And tries at the same task are alike. For a statement about new tasks, the true error is then larger.

## The same model in other clothes {§5.3.4}

> [!PAPER] · §5.3.4 · page 34
> [![Only the framework changes](/img/papers/deepseek-v41/p14-robust.png)](/img/papers/deepseek-v41/p14-robust.png)
>
> **What it says:** a model "may degrade substantially when placed in another" framework. So the authors keep everything the same, and "only the surrounding harness" is changed.

> [!PAPER] · Table 4 · page 35
> [![Table 4: one model in eight frameworks](/img/papers/deepseek-v41/p14-table4.png)](/img/papers/deepseek-v41/p14-table4.png)
>
> **What it says:** the two tests "across agent scaffolds", at the largest effort.
>
> **What it means:**
>
> A **scaffold** or **harness** is the program around the model. It shows files, runs commands and keeps the history. Here one and the same model sits in eight of them. Three are versions of DeepSeek's own.

On DeepSWE, the results go from 65.5% to 74.2%. That is 8.7 points, from the program around the model and a little chance.

<figure class="fig"><svg viewBox="0 0 700 220" role="img" aria-label="The eight frameworks spread from 65.5 to 74.2 percent. The seven models spread from 54.4 to 74.2, and five of them lie between 66.9 and 74.2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">DeepSWE: one model in eight frameworks, and seven models in one table</text><line class="grid" x1="60" x2="60" y1="48" y2="190"/><text class="t-tick" x="60.0" y="208.0" text-anchor="middle">50%</text><line class="grid" x1="160" x2="160" y1="48" y2="190"/><text class="t-tick" x="160.0" y="208.0" text-anchor="middle">55%</text><line class="grid" x1="260" x2="260" y1="48" y2="190"/><text class="t-tick" x="260.0" y="208.0" text-anchor="middle">60%</text><line class="grid" x1="360" x2="360" y1="48" y2="190"/><text class="t-tick" x="360.0" y="208.0" text-anchor="middle">65%</text><line class="grid" x1="460" x2="460" y1="48" y2="190"/><text class="t-tick" x="460.0" y="208.0" text-anchor="middle">70%</text><line class="grid" x1="560" x2="560" y1="48" y2="190"/><text class="t-tick" x="560.0" y="208.0" text-anchor="middle">75%</text><line class="grid" x1="660" x2="660" y1="48" y2="190"/><text class="t-tick" x="660.0" y="208.0" text-anchor="middle">80%</text><text class="t-note" x="60.0" y="66.0" text-anchor="start">V4.1-Flash with eight frameworks (Table 4)</text><text class="t-note" x="60.0" y="138.0" text-anchor="start">seven models, each with the framework of Table 3</text><circle class="s1 ring" cx="456.0" cy="90" r="7"><title>69.8%</title></circle><circle class="s1 ring" cx="372.0" cy="90" r="7"><title>65.6%</title></circle><circle class="s1 ring" cx="370.0" cy="90" r="7"><title>65.5%</title></circle><circle class="s1 ring" cx="384.0" cy="90" r="7"><title>66.2%</title></circle><circle class="s1 ring" cx="544.0" cy="90" r="7"><title>74.2%</title></circle><circle class="s1 ring" cx="512.0" cy="90" r="7"><title>72.6%</title></circle><circle class="s1 ring" cx="470.0" cy="90" r="7"><title>70.5%</title></circle><circle class="s1 ring" cx="412.0" cy="90" r="7"><title>67.6%</title></circle><circle class="s2 ring" cx="540.0" cy="162" r="7"><title>74.0%</title></circle><circle class="s2 ring" cx="520.0" cy="162" r="7"><title>73.0%</title></circle><circle class="s2 ring" cx="410.0" cy="162" r="7"><title>67.5%</title></circle><circle class="s2 ring" cx="398.0" cy="162" r="7"><title>66.9%</title></circle><circle class="s2 ring" cx="314.0" cy="162" r="7"><title>62.7%</title></circle><circle class="s2 ring" cx="148.0" cy="162" r="7"><title>54.4%</title></circle><circle class="s1 ring" cx="544.0" cy="162" r="7"><title>74.2%</title></circle></svg><figcaption>The upper row is one single model. Five of the seven different models below lie within the same range.</figcaption></figure>

The authors conclude that their model is robust. You can also read the table in another way. If someone shows you two models that are 5 points apart, ask first: in which framework?

The simplest frameworks win here. The best two values of each row come from programs that give the model nothing but a command line.

> [!PAPER] · Table 5 · page 48
> [![Table 5: four versions of one framework](/img/papers/deepseek-v41/p14-table5.png)](/img/papers/deepseek-v41/p14-table5.png)
>
> **What it says:** four versions of the same framework, with an average from "the unrounded Pass@1 scores".
>
> **What it means:**
>
> Between versions, the results differ by 1.4 points on DeepSWE and 1.1 on Terminal-Bench. With so small differences, we cannot tell versions from chance. The appendix also lists the settings of each framework, and says that no experimental system prompt was added.

## When the student finds the answer sheet {§5.3.1}

> [!PAPER] · §5.3.1 · page 32
> [![Measures against cheating](/img/papers/deepseek-v41/p14-setup.png)](/img/papers/deepseek-v41/p14-setup.png)
>
> **What it says:** to prevent cheating in tests, the authors "restrict internet access and strip Git histories", and delete stored packages. Still, "we still observe instances of exploit-seeking behavior".
>
> **What it means:**
>
> In many tests, a task is a real bug from a real project, and the solution exists somewhere. The history of the project may contain it. So may a stored copy of a package. A strong agent looks everywhere, and it may find it. [Part 11](part-11-worlds-to-practise-in.md) showed the same problem in training.

> [!WARNING] What these results do not show
> All numbers come from the makers of the model. For the other models, the paper does not say who measured each value. Our counts treat each row as equal, and a row with 0.1 points difference counts as much as one with 20. And the introduction says that the model can do "over 95% of real-world tasks". The paper gives no test behind this sentence, so we leave it out.

> [!TIP] Try it yourself
> Two models get 62% and 65% on a test with 400 tries each. Is the second one better?

<details><summary>The answer</summary>

The error of one score is $$\sqrt{0.62 \times 0.38 / 400} = 0.024$$, so 2.4 points. The other is nearly the same. If the tries of the two models are independent, the error of the difference is larger by $$\sqrt 2$$, so 3.4 points. A difference of 3 is smaller than one such error. You cannot tell. If both had the same questions, compare them question by question: that tells more.

</details>

> [!TAKEAWAYS]
> - Before the practice, V4.1-Flash is mostly ahead of V4-Flash, and mostly behind the much larger V4-Pro.
> - Against V4-Pro, the largest gap is in SimpleQA Verified, a test of facts.
> - On internal texts it predicts better than both, by 3.4% to 12.7%.
> - After the practice, it has the best open value in 16 of 19 rows, and the best of all in 8, ties included.
> - The program around the model moves a score by up to 8.7 points.
> - Before you believe a small difference, ask how many tries stand behind it.

## Check yourself

<details><summary>Why must the texts of a surprise test be kept out of the training?</summary>

Otherwise the model remembers instead of guessing, and the result is too good.

</details>

<details><summary>Why can a smaller model win on agent tests and lose on facts?</summary>

Work with tools is a skill, and skills come from practice. Facts must be stored in weights, and a smaller model has fewer. An agent can also look things up.

</details>

<details><summary>What would you need to compare two models fairly on DeepSWE?</summary>

The same framework, the same tasks, enough tries, and the same limits for time and tokens. If each model gets the framework that suits it best, you compare two whole systems. That is fair too, but it answers another question.

</details>

One model works well. What if several copies of it work together? And what do the authors themselves worry about? [Part 15](part-15-teams-and-limits.md) ends the series.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 506" role="group" aria-label="Mind map: Results"><path class="sk-f0" d="M264 225.5L336 225.5Q352 225.5 352 241.5L352 264.5Q352 280.5 336 280.5L264 280.5Q248 280.5 248 264.5L248 241.5Q248 225.5 264 225.5Z"/><path class="sk-l0" d="M262.4 225.9 C276.8 225.8, 291.1 224.5, 334.4 224 M265.1 226 C289.6 225.9, 315.7 226.3, 336.1 226.4 M336 225.5 C346.4 223.4, 350.1 229.4, 351.9 241.8 M337 223.8 C348.2 227.1, 350.4 230.7, 352.1 241 M350.6 240.4 C353.1 248.3, 352.1 250.2, 353 266.3 M352.4 241.2 C351.8 250.2, 352.7 260.7, 352 264.4 M352 264.5 C353.1 276.2, 345.6 280.2, 335.9 279.5 M351.9 266.1 C354.4 274.9, 345.7 282.3, 335.4 281.4 M333.9 279.9 C323.4 281.1, 308.3 279.4, 266.1 282.3 M335.4 281.4 C308.5 280.1, 281.1 280.5, 264.2 281.6 M264 280.5 C251.5 280.5, 249.7 275.8, 247.7 262.4 M263.9 279.5 C253.1 279.8, 246.2 274.2, 249.2 262.3 M246.3 264.8 C248.6 258.6, 247 246.8, 247.8 243.4 M248 265.3 C247.7 259, 247.3 251.2, 248.4 242 M248 241.5 C248.5 229.3, 255.3 226.6, 265.3 224.9 M248.7 240.4 C248.1 228.4, 252.4 227.5, 264.9 224.7 M264 225.5 C264 225.5, 264 225.5, 264 225.5 M264 225.5 C264 225.5, 264 225.5, 264 225.5"/><text class="sk-t sk-b" x="300" y="259.6" font-size="19.5" text-anchor="middle">Results</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="121.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 239.3C242 239.3 242 28.5 236 28.5"/><path class="sk-l2" d="M248 240.8C242 240.8 242 30.1 236 30.1"/><path class="sk-f2" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l2" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">Before the practice</text><g class="mm-n"><path class="sk-l2" d="M7.9 54.9 C6.7 64.6, 9 78, 6.6 116.3 M6.8 52 C6.9 75.5, 6 100, 7.4 113.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">facts: behind V4-Pro</text><text class="sk-t" x="20" y="112" font-size="19.5" text-anchor="start">code: a little ahead</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="155.0" width="234" height="171.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 253.0C242 253.0 242 175.5 236 175.5"/><path class="sk-l3" d="M248 254.6C242 254.6 242 177.1 236 177.1"/><path class="sk-f3" d="M11 155L223 155Q233 155 233 165L233 186Q233 196 223 196L11 196Q1 196 1 186L1 165Q1 155 11 155Z"/><path class="sk-l3" d="M10.7 155.7 C54.5 154, 94.8 155.8, 223.8 154.5 M11.2 155.4 C94.1 154.6, 178 155.5, 223.8 155.8 M223 155 C229.8 157, 233.3 160.4, 234.3 164.7 M222 155.1 C229.9 152.9, 235.1 160.1, 234.6 165.7 M233.6 163.7 C233.8 172, 231.4 181.4, 233.8 188 M232 165.5 C233.5 173.1, 232.9 181.6, 232.9 184.9 M233 186 C231.3 193.5, 227.8 195.8, 221.9 197.6 M234 186.8 C231.6 194.6, 231.5 195.2, 225.1 197.3 M224.3 197.1 C177.5 197.1, 132.9 197.9, 12.9 194.1 M223 196.9 C157.7 195.2, 91.6 195.9, 10.2 196.1 M11 196 C2.6 194, 3 193.3, 1.4 188 M10.4 194.4 C5.7 196.5, 1.8 193.4, 1.1 187.5 M2.9 185.7 C-0.9 179.7, 1.1 176.5, 2.2 162.9 M1.9 186.2 C1.5 177.8, 1.8 169.7, 0.5 165.1 M1 165 C2.5 156.7, 2.5 154.8, 11.4 156.8 M2.7 165.2 C2.2 160.3, 6.8 156.1, 9.4 157.2 M11 155 C11 155, 11 155, 11 155 M11 155 C11 155, 11 155, 11 155"/><text class="sk-t sk-b" x="117" y="182.1" font-size="19.5" text-anchor="middle">Bits for each byte</text><g class="mm-n"><path class="sk-l3" d="M5.4 199.6 C6.7 224.2, 8.5 245.6, 4.9 314.1 M7.6 199.6 C7.4 223, 7.9 247.2, 6.1 312.6"/><text class="sk-t" x="20" y="225" font-size="19.5" text-anchor="start">how surprising is a</text><text class="sk-t" x="20" y="250" font-size="19.5" text-anchor="start">text?</text><text class="sk-t" x="20" y="284" font-size="19.5" text-anchor="start">3% to 8% better than</text><text class="sk-t" x="20" y="309" font-size="19.5" text-anchor="start">Pro</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="352.0" width="234" height="146.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 266.8C242 266.8 242 372.5 236 372.5"/><path class="sk-l1" d="M248 268.4C242 268.4 242 374.1 236 374.1"/><path class="sk-f1" d="M11 352L223 352Q233 352 233 362L233 383Q233 393 223 393L11 393Q1 393 1 383L1 362Q1 352 11 352Z"/><path class="sk-l1" d="M12.4 350.6 C53.9 352.2, 97.6 352.4, 222.3 352.3 M11.8 352.9 C61.6 351.1, 111.5 350.8, 222.6 352.3 M223 352 C230.8 353, 233.8 355.4, 235 364 M224.7 351.7 C227.7 353.3, 231.6 354.1, 235.5 361.1 M234.2 361.8 C233.4 367.8, 232.5 373.1, 234.9 384.9 M234 362.8 C233.2 368, 233 374.1, 232.3 382.2 M233 383 C230.9 391.7, 231.3 392.8, 222.2 393.9 M233.7 384 C231.3 389.8, 230.8 395.4, 224.4 393 M221.6 391.8 C166.1 396.9, 114.2 396.2, 12.9 392 M223.8 393.8 C141.5 394, 61.4 393.2, 10.4 393.3 M11 393 C3.7 391.5, 2.9 391.4, -1 383.9 M12.7 391.6 C6.6 391.9, -1.3 390, -1.2 384.8 M0.9 385 C0 374.8, 0 367.6, 3 360.9 M1.2 382.2 C0.3 379.3, 0.5 374, 1.8 361.7 M1 362 C-1 354.8, 4.6 353.2, 10.5 353.2 M-0.9 360.8 C1.9 355, 3.4 353.3, 11.3 349.7 M11 352 C11 352, 11 352, 11 352 M11 352 C11 352, 11 352, 11 352"/><text class="sk-t sk-b" x="117" y="379.1" font-size="19.5" text-anchor="middle">After the practice</text><g class="mm-n"><path class="sk-l1" d="M7.3 398.7 C3.9 414.4, 5.1 433.2, 7.5 482.6 M6.1 397.2 C7.6 420.1, 7.3 441.5, 7 484"/><text class="sk-t" x="20" y="422" font-size="19.5" text-anchor="start">best open model in 16</text><text class="sk-t" x="20" y="447" font-size="19.5" text-anchor="start">of 19</text><text class="sk-t" x="20" y="481" font-size="19.5" text-anchor="start">best of all in 8</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="91.0" width="234" height="112.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 246.1C358 246.1 358 111.5 364 111.5"/><path class="sk-l4" d="M352 247.7C358 247.7 358 113.1 364 113.1"/><path class="sk-f4" d="M377 91L589 91Q599 91 599 101L599 122Q599 132 589 132L377 132Q367 132 367 122L367 101Q367 91 377 91Z"/><path class="sk-l4" d="M376.2 91.5 C419.3 88.6, 462.5 90.9, 590.6 92.1 M376.6 90.5 C435.6 92.5, 493.8 91.2, 589.4 90.8 M589 91 C597.8 91, 600.4 92.4, 597.4 101 M589 90.2 C596.6 90.7, 599.2 95.1, 597.3 98.6 M600.8 102 C599.7 105.5, 600.2 110.9, 597.7 123.9 M599.8 100 C598.3 109, 598.5 117, 600 121.4 M599 122 C600.9 127.4, 596.4 131.8, 588.4 132.3 M599.5 123.2 C596.9 126.9, 596.1 132.5, 589.7 130.6 M588.7 132.3 C524.6 130, 457.6 131.6, 378.9 131.8 M588.7 132.8 C535.6 133, 483.8 132.5, 376.7 132.5 M377 132 C370.8 131, 368.8 127.1, 367 121.9 M376.6 130.7 C368.4 134.4, 366.5 128.5, 367.7 124.2 M364.9 122 C366.4 116.2, 368.7 109.1, 365.3 100.9 M366.4 122.5 C366.8 116.4, 366.8 111.9, 366.9 100.2 M367 101 C365.8 95, 368.2 89.2, 375.6 91.6 M366 102.7 C367.7 96.7, 371.1 92.6, 379.2 89.2 M377 91 C377 91, 377 91, 377 91 M377 91 C377 91, 377 91, 377 91"/><text class="sk-t sk-b" x="483" y="118.1" font-size="19.5" text-anchor="middle">The framework</text><g class="mm-n"><path class="sk-l4" d="M370.8 135.4 C374.2 144.7, 370.5 159.2, 371.8 188.4 M372.9 136.8 C371.9 152.3, 373.1 168.1, 374 188.5"/><text class="sk-t" x="386" y="161" font-size="19.5" text-anchor="start">same model, 8.7</text><text class="sk-t" x="386" y="186" font-size="19.5" text-anchor="start">points apart</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="269.0" width="234" height="146.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 259.9C358 259.9 358 289.5 364 289.5"/><path class="sk-l0" d="M352 261.5C358 261.5 358 291.1 364 291.1"/><path class="sk-f0" d="M377 269L589 269Q599 269 599 279L599 300Q599 310 589 310L377 310Q367 310 367 300L367 279Q367 269 377 269Z"/><path class="sk-l0" d="M377.8 267.5 C418.6 272.8, 461.4 269.5, 589.1 270.8 M377.3 269 C445.5 268, 512.1 267.5, 588.3 268.3 M589 269 C594.4 268, 600.9 272.9, 598.2 277 M587.3 267.7 C594.4 267.1, 600.8 270.1, 598.2 280.1 M597 281.2 C599.9 286.5, 597.4 292.1, 598.8 301.8 M599.6 278.3 C599.6 284.8, 600.2 290.5, 599.5 299.7 M599 300 C600.5 306.6, 595.5 309.7, 588.7 309.7 M599.2 301.4 C596.6 308.2, 595.4 308.6, 589.1 312.2 M589.8 311.8 C513.2 306.9, 438.9 307, 378.9 310.7 M589.6 310.8 C521.4 310.9, 453.6 310.8, 376.9 310.7 M377 310 C371.8 309.5, 368.8 306.2, 369.1 298.9 M379 308.9 C369.2 310.8, 368.4 306.1, 365.4 302.5 M367.3 298 C367.3 296.6, 367.7 289.6, 366.1 279.9 M367.8 299.5 C367.9 294.7, 367.6 288.8, 366.1 279.9 M367 279 C366.6 274.1, 370.2 268.7, 379.1 269 M366.8 279.3 C367.4 272.3, 372.8 270.8, 376 267.7 M377 269 C377 269, 377 269, 377 269 M377 269 C377 269, 377 269, 377 269"/><text class="sk-t sk-b" x="483" y="296.1" font-size="19.5" text-anchor="middle">Chance</text><g class="mm-n"><path class="sk-l0" d="M372.7 315.6 C373.7 332.1, 373.8 347, 374.4 401.3 M373.7 313.2 C372.3 343.7, 372.7 374.4, 372.7 399.9"/><text class="sk-t" x="386" y="339" font-size="19.5" text-anchor="start">0.2 points mean</text><text class="sk-t" x="386" y="364" font-size="19.5" text-anchor="start">nothing</text><text class="sk-t" x="386" y="398" font-size="19.5" text-anchor="start">ask how many tries</text></g></g></svg><figcaption>The whole page: V4.1-Flash is strong at working with tools and weaker at knowing facts, and the program around it matters as much as the rival.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)

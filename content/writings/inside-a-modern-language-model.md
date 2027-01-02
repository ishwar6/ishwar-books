---
title: "Inside a Modern Language Model: One Loss and the Laws of Scale"
description: "From Markov counting vowels in 1913 to the scaling laws of 2020 and 2022: what a language model learns, and how labs decide how large to build it."
date: 2026-10-22
tags: [history, llm, deep-learning]
series: "How AI Got Here"
series_part: 23
motif: blocks
accent: "#f27aa0"
---

On 23 January 1913, in Saint Petersburg, the mathematician Andrey Markov gave a lecture about a poem. He had taken the first 20,000 letters of Pushkin's *Eugene Onegin*. Then he had marked each letter as a vowel or a consonant, and counted which kind follows which.

Markov wanted a real example of events that depend on each other. But he had asked a question that the largest computers now work on day and night: given the text so far, what comes next?

In 2024, Meta trained a model with 405 billion weights on 15.6 trillion pieces of text, to answer the same question. This page tells how the question became a goal for a machine. It also tells how people learned to say in advance how good a larger machine will be.

> [!TIP] The whole idea in one minute
> A language model learns one thing: to predict the next piece of text. Its mark is how surprised it is by the real text. In 1951 Claude Shannon estimated how surprising English is to people.
>
> In 2020 a team at OpenAI found that the surprise falls along straight lines as a model grows. Those lines are the **scaling laws**. In 2022, DeepMind showed that model and data should grow together. Today labs often train small models for much longer than that rule says, because a small model is cheaper to use.

## 1913 to 1951: how predictable is a language?

### Shannon asks people to guess

<figure class="narrow"><img src="/img/writings/history/img-h7-shannon.jpg" alt="Black and white portrait of a man in a dark suit who looks at the camera" loading="lazy" /><figcaption>Claude Shannon, about 1956. Photo: Bell Telephone Laboratories, photographer unknown. Public domain, via Wikimedia Commons (Tekniska museet).</figcaption></figure>

Claude Shannon worked at Bell Telephone Laboratories. In 1948 he had shown how to measure information in **bits**: one bit is the answer to one fair yes-or-no question. A letter that you can guess carries little information, and a surprising letter carries a lot. So how much does one letter of English carry?

Counting, as Markov did, works only for short stretches. There are far too many different stretches of 100 letters. In January 1951, Shannon published a way around that. He used the people who already know the language:

> "anyone speaking a language possesses, implicitly, an enormous knowledge of the statistics of the language"
>
> Claude Shannon, [Prediction and Entropy of Printed English](https://sites.socsci.uci.edu/~rfutrell/teaching/itl-davis/readings/shannon1951prediction.pdf), 1951

He showed a person some text from a book about Thomas Jefferson and asked for the next letter. If the guess was wrong, the person guessed again. He wrote down how many guesses each letter took.

> [!PAPER] Shannon (1951), Prediction and Entropy of Printed English · Table I · page 57
> [![A table from 1951 with columns for the number of known letters and rows for the number of the guess; the first row, right at the first guess, is highlighted: it rises from 18.2 with no letters to 80 with 100 letters](/img/writings/history/h7-shannon-table.png)](/img/writings/history/h7-shannon-table.png)
>
> **What it says:** the highlighted row counts how often, in 100 samples, the first guess was right. The column number is the known letters plus one; the last column is a test with 100 known letters. Shannon worked out the first two columns from letter counts, without a person.
>
> **What it means:**
>
> With no context, the best guess is a space, right 18.2 times in 100. With 100 letters of context, the first guess was right 80 times. Context makes language predictable. From the whole table, the wrong guesses too, Shannon worked out a range for the cost of one more letter: 0.6 to 1.3 bits.

### We ask the question again

We asked a counting machine and a small language model the same thing. The machine counted 11 million letters of Wikipedia text. The model is GPT-2, in the smallest version that OpenAI published in 2019. Both had to predict text that the counter had not seen, with Shannon's 27 signs: the letters and the space.

<figure class="fig"><svg viewBox="0 0 720 334" role="img" aria-label="Bits for each letter fall from 4.12 with no context to 1.89 with six letters. GPT-2 needs 1.17. Shannon estimated 0.6 to 1.3 for a person."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="s3" opacity="0.25" x="56" y="221.0" width="570" height="35.0"/><line class="grid" x1="56" y1="286.0" x2="456" y2="286.0"/><text class="t-tick" x="48.0" y="290.0" text-anchor="end">0</text><line class="grid" x1="56" y1="236.0" x2="456" y2="236.0"/><text class="t-tick" x="48.0" y="240.0" text-anchor="end">1</text><line class="grid" x1="56" y1="186.0" x2="456" y2="186.0"/><text class="t-tick" x="48.0" y="190.0" text-anchor="end">2</text><line class="grid" x1="56" y1="136.0" x2="456" y2="136.0"/><text class="t-tick" x="48.0" y="140.0" text-anchor="end">3</text><line class="grid" x1="56" y1="86.0" x2="456" y2="86.0"/><text class="t-tick" x="48.0" y="90.0" text-anchor="end">4</text><line class="grid" x1="56" y1="36.0" x2="456" y2="36.0"/><text class="t-tick" x="48.0" y="40.0" text-anchor="end">5</text><text class="t-tick" x="56.0" y="306.0" text-anchor="middle">0</text><text class="t-tick" x="122.7" y="306.0" text-anchor="middle">1</text><text class="t-tick" x="189.3" y="306.0" text-anchor="middle">2</text><text class="t-tick" x="256.0" y="306.0" text-anchor="middle">3</text><text class="t-tick" x="322.7" y="306.0" text-anchor="middle">4</text><text class="t-tick" x="389.3" y="306.0" text-anchor="middle">5</text><text class="t-tick" x="456.0" y="306.0" text-anchor="middle">6</text><line class="axis" x1="56" y1="286" x2="456" y2="286"/><text class="t-tick" x="256.0" y="328.0" text-anchor="middle">letters that the counting table sees</text><text class="t-tick" x="8.0" y="24.0" text-anchor="start">bits for one more letter</text><polyline class="l1" points="56.0,80.0 122.7,114.4 189.3,142.0 256.0,167.6 322.7,184.1 389.3,190.2 456.0,191.4"/><g class="mark"><title>0 letters before: 4.12 bits</title><circle class="s1 ring" cx="56.0" cy="80.0" r="5"/></g><g class="mark"><title>1 letters before: 3.43 bits</title><circle class="s1 ring" cx="122.7" cy="114.4" r="5"/></g><g class="mark"><title>2 letters before: 2.88 bits</title><circle class="s1 ring" cx="189.3" cy="142.0" r="5"/></g><g class="mark"><title>3 letters before: 2.37 bits</title><circle class="s1 ring" cx="256.0" cy="167.6" r="5"/></g><g class="mark"><title>4 letters before: 2.04 bits</title><circle class="s1 ring" cx="322.7" cy="184.1" r="5"/></g><g class="mark"><title>5 letters before: 1.92 bits</title><circle class="s1 ring" cx="389.3" cy="190.2" r="5"/></g><g class="mark"><title>6 letters before: 1.89 bits</title><circle class="s1 ring" cx="456.0" cy="191.4" r="5"/></g><line class="l2" x1="56" y1="227.6" x2="626" y2="227.6"/><text class="t-note" x="468.0" y="183.4" text-anchor="start">counting: 1.89</text><text class="t-note" x="468.0" y="219.6" text-anchor="start">GPT-2: 1.17</text><text class="t-note" x="468.0" y="276.0" text-anchor="start">people, 1951: 0.6 to 1.3</text></svg><figcaption>Lower is better. Our run on 60,000 letters of Wikipedia. Shannon's range comes from another text and from the guesses of people, so compare it only roughly.</figcaption></figure>

<figure><a href="/img/writings/history/h7_letters-run.png"><img src="/img/writings/history/h7_letters-run.png" alt="Terminal output of h7_letters.py: bits for each letter for counting tables of 0 to 6 letters and for GPT-2" loading="lazy" /></a><figcaption>Real output of our script. The test text was not used for the counts.</figcaption></figure>

With no context, a letter costs 4.12 bits. Six letters of context bring that to 1.89. The gain of each further letter gets small, because most longer stretches never occurred before. GPT-2 reads much further back and needs 1.17 bits. It predicts tokens, not letters. So we added up its surprise over the whole text and divided by the number of letters.

That is inside the range that Shannon gave for people. One warning: GPT-2 may have seen some of these Wikipedia pages in training.

## What pre-training optimises

### One loss, read off every token

A modern model does not predict letters. It predicts **tokens**: short pieces of text, often a whole word. The next page shows how they are made. The long first phase, where a model reads a huge amount of text, is called **pre-training**. Its goal is the game of 1951.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A guessing game. The text so far is: the cat sat on the. The model gives mat 60 percent, floor 25 percent and moon 1 percent. Then the real word, mat, is shown and the model is corrected."><text class="sk-t sk-b" x="20" y="44" font-size="26" text-anchor="start">the cat sat on the</text><path class="sk-f2" d="M282 14L338 14Q350 14 350 26L350 46Q350 58 338 58L282 58Q270 58 270 46L270 26Q270 14 282 14Z"/><path class="sk-l2 sk-dash" d="M279.8 12.6 C295.1 14.6, 304.5 14.3, 336.3 12.6 M281.4 13.8 C300.6 14.4, 321.8 14.4, 337.9 13.2 M338 14 C345.1 12.6, 349.7 17.7, 350.5 27.7 M338.7 14.6 C348.4 13.5, 350.5 17.7, 350.7 28.2 M350 27.9 C350.5 34, 351.1 38.5, 349.6 48 M349.3 26.1 C349.2 31.8, 350.4 36, 350.4 46.9 M350 46 C348.6 53.7, 345.1 57.9, 336.7 60.2 M351.3 46.6 C348.9 52.7, 343.5 59, 335.7 55.7 M338.2 57.5 C318.6 59.1, 295.6 57.4, 284.2 59.3 M337 59 C324.9 57.7, 310.5 58.1, 283 57.8 M282 58 C275.6 59.8, 272 53.5, 268.3 44.6 M283.5 56.3 C274.5 60.1, 269 55.1, 272.3 47.2 M269.6 47.7 C272.1 37.6, 271.7 34.7, 270.4 27.3 M269.5 44.9 C269.5 37.8, 270 31.5, 270.3 26.6 M270 26 C270.7 19.7, 274.5 12.4, 283.3 12 M270.8 27.6 C271.5 17.3, 274.8 14.8, 283.6 15.7 M282 14 C282 14, 282 14, 282 14 M282 14 C282 14, 282 14, 282 14"/><text class="sk-t sk-b" x="310" y="42.8" font-size="20" text-anchor="middle">?</text><text class="sk-t sk-c1" x="20" y="96" font-size="21" text-anchor="start">the model bets:</text><text class="sk-t" x="92" y="141" font-size="21" text-anchor="end">mat</text><path class="sk-f1" d="M108 114L286 114Q290 114 290 118L290 148Q290 152 286 152L108 152Q104 152 104 148L104 118Q104 114 108 114Z"/><path class="sk-l1" d="M108.9 115.9 C143 111.8, 180.9 112.7, 285.6 115.3 M107.8 113 C174.6 112.4, 239.7 114, 286.4 112.9 M286 114 C290.5 112.1, 290 114, 290.9 116.5 M285.8 114.4 C287.5 115.2, 288.8 116, 291.1 119.4 M290.3 116.1 C288.5 125.7, 289.8 132.8, 288 150 M290.3 118.3 C290.1 125, 289.4 130.2, 289 147.9 M290 148 C290.7 148.7, 287.3 154.1, 284.8 151.7 M291.1 146.5 C291.3 151, 288.3 152.1, 285.9 154 M284.6 152.4 C217 151.2, 146.8 153, 110.2 153.7 M286.6 153 C237.4 152.3, 186.5 151.8, 108 151.9 M108 152 C107.5 151.9, 106 148.5, 105.5 146.1 M106.3 150.4 C106.3 153.3, 103.9 151.6, 102.6 146.8 M102.6 146.5 C104 140, 104.8 129.8, 104.8 119.8 M104.2 147.5 C104 139.2, 103.3 131.3, 103.9 117.2 M104 118 C105.1 113.2, 106.9 113.1, 106.6 113.9 M105.2 118.9 C105.4 113.5, 104.4 112.4, 108 113.5 M108 114 C108 114, 108 114, 108 114 M108 114 C108 114, 108 114, 108 114"/><text class="sk-t" x="302" y="141" font-size="20" text-anchor="start">60%</text><text class="sk-t" x="92" y="193" font-size="21" text-anchor="end">floor</text><path class="sk-f0" d="M108 166L177.5 166Q181.5 166 181.5 170L181.5 200Q181.5 204 177.5 204L108 204Q104 204 104 200L104 170Q104 166 108 166Z"/><path class="sk-l0" d="M107.7 166.7 C123.1 164.5, 134.7 166.6, 178.4 165.5 M108.2 166.4 C135.2 165.4, 163.4 166.3, 178.4 166.9 M177.5 166 C180.3 168, 181.8 169.4, 182.8 169.7 M176.5 166.1 C180.4 163.9, 183.6 169.1, 183.1 170.7 M182.1 168.7 C182.4 180.3, 180 193, 182.3 202 M180.5 170.5 C181.9 181.5, 181.3 193.3, 181.4 198.9 M181.5 200 C179.8 203.5, 178.3 203.8, 176.4 205.6 M182.5 200.8 C180.1 204.6, 182 203.2, 179.6 205.3 M179 205.3 C162.2 203.7, 147.9 204.7, 110.2 201.8 M177.5 205 C156.7 203.2, 135 204.1, 107.1 204.1 M108 204 C103.6 202, 106 203.3, 104.4 202 M107.4 202.4 C106.7 204.5, 104.8 203.4, 104.1 201.5 M105.9 199.7 C102 191.4, 103.9 185.9, 105.2 167.9 M104.9 200.2 C104.5 188.3, 104.8 176.6, 103.5 170.1 M104 170 C105.5 165.7, 103.5 165.8, 108.4 167.8 M105.7 170.2 C105.2 169.3, 107.8 167.1, 106.4 168.2 M108 166 C108 166, 108 166, 108 166 M108 166 C108 166, 108 166, 108 166"/><text class="sk-t" x="193.5" y="193" font-size="20" text-anchor="start">25%</text><text class="sk-t" x="92" y="245" font-size="21" text-anchor="end">moon</text><path class="sk-f0" d="M108 218L108 218Q112 218 112 222L112 252Q112 256 108 256L108 256Q104 256 104 252L104 222Q104 218 108 218Z"/><path class="sk-l0" d="M108 218 C108 218, 108 218, 108 218 M108 218 C108 218, 108 218, 108 218 M108 218 C109.1 219.5, 112.6 220.4, 113.7 222.8 M106.1 217.9 C112.3 217.6, 112.4 217, 114 221.9 M112.9 221.2 C110 228.9, 112.8 241.1, 111.1 254 M112 222.6 C111.2 232, 113.1 242.2, 112.7 252.2 M112 252 C112.3 253.9, 112.8 258, 107 255 M112.9 250.7 C112.9 253.1, 109.6 254.2, 107.2 256.7 M108 256 C108 256, 108 256, 108 256 M108 256 C108 256, 108 256, 108 256 M108 256 C104.1 256.4, 105.9 253.6, 103.2 253.5 M108.6 254.5 C107.1 255.7, 105.8 255.2, 105.5 251.2 M104.9 252.8 C105.1 247.1, 103.9 237.6, 105.6 220.4 M103.4 252.8 C105.1 243.3, 104.2 233.9, 103 223 M104 222 C106 218.3, 104.5 218.5, 110.2 217.3 M106.1 221.5 C105.1 220.1, 106.1 216.7, 109.9 217.9 M108 218 C108 218, 108 218, 108 218 M108 218 C108 218, 108 218, 108 218"/><text class="sk-t" x="124" y="245" font-size="20" text-anchor="start">1%</text><path class="sk-l3" d="M312.2 60.7 C325.6 59.2, 368.5 44.1, 391.5 52.1 C414.5 60.1, 440.5 99.6, 450.4 108.9 M311.2 60.2 C325 58.9, 370.1 42.7, 393.3 50.6 C416.4 58.5, 440.4 97.9, 450 107.5"/><path class="sk-l3" d="M450.1 108.6 C447 106.7, 445.1 106, 438.6 101.5 M449.7 108.1 C447.1 106.8, 444.1 104.9, 438.5 102"/><path class="sk-l3" d="M449.7 108.2 C450 105.1, 450.3 103.4, 450.5 95.4 M449.8 107.8 C449.9 104.6, 449.7 100.5, 450.1 94.9"/><path class="sk-f3" d="M412 116L570 116Q582 116 582 128L582 178Q582 190 570 190L412 190Q400 190 400 178L400 128Q400 116 412 116Z"/><path class="sk-l3" d="M409.8 115.4 C445.3 114.5, 473.2 118.3, 568.8 115.4 M411.9 116.8 C458.3 118.4, 506.7 118.5, 571 115.5 M570 116 C578.4 115.5, 583.7 121.5, 580.8 129.2 M569.1 115 C580.3 117.5, 580.5 121.8, 580.8 129.9 M584.1 129.6 C580.5 140.4, 581.7 147.9, 583.4 179.9 M581.6 127.1 C581.5 144.7, 581.9 161.3, 581.6 178.7 M582 178 C581.5 187.5, 578.3 192, 569.5 192.2 M582.3 177.1 C582.3 185.9, 575.5 189.6, 567.9 187.9 M568.1 191.2 C517.7 189.7, 464.8 190.7, 414.1 190.3 M569.1 190.9 C524.8 191.9, 480.5 190.5, 412.9 190.7 M412 190 C405 191.5, 401.8 187.2, 398.9 177.4 M412.8 188.8 C402.5 191.6, 400.5 185.7, 402.1 177.8 M401.3 179.2 C402.6 163.5, 401.8 153.2, 398.7 128.4 M400.1 176.9 C400.2 160.6, 399 143.4, 399.5 128.1 M400 128 C399.2 121.2, 402.9 115, 412.4 114.1 M399.4 129 C400.5 121.1, 403.1 115.2, 412.6 116.9 M412 116 C412 116, 412 116, 412 116 M412 116 C412 116, 412 116, 412 116"/><text class="sk-t sk-b" x="491" y="147" font-size="20" text-anchor="middle">the book says:</text><text class="sk-t" x="491" y="172.6" font-size="20" text-anchor="middle">mat</text><text class="sk-t sk-b" x="300" y="306" font-size="21" text-anchor="middle">loss = how surprised the model is by the real word</text></svg><figcaption>At every position the model bets on all possible next tokens. Then it sees the real one, and the loss says how good the bet was. After a whole batch of text, the weights are changed a little.</figcaption></figure>

> [!DEFINITION] Cross-entropy loss
> The average, over all positions, of $$-\log p$$. Here $$p$$ is the probability that the model gave to the true next token. Lower is better. With the natural logarithm the unit is the **nat**; one nat is about 1.44 bits.

In the sketch the model gave "mat" a probability of 0.60, and the book says "mat". The cost is $$-\ln 0.60 = 0.511$$. If the book had said "moon", with 0.01, the cost would be 4.605. With 0.9 on the right word it is only $$-\ln 0.9 = 0.105$$. So a model that is sure and wrong pays a high price.

A loss is hard to feel, so people turn it into **perplexity**. Frederick Jelinek and three colleagues at IBM proposed that measure in 1977, for speech recognition.

$$
\text{PPL} = \exp\!\Big( -\frac{1}{T} \sum_{t=1}^{T} \log p_\theta(x_t \mid x_{<t}) \Big) = e^{L}
$$

$$T$$ is the number of tokens, $$x_t$$ is token number $$t$$, and $$x_{<t}$$ are the tokens before it. $$p_\theta$$ is the model with its weights $$\theta$$. The bracket is the average loss $$L$$. So perplexity is $$e$$ to the power of the loss.

Read it as a count of equal choices. A loss of 2.0 is a perplexity of 7.39: the model is as unsure as a person who must choose between about seven equal cards. A new model that guesses at random among 128,000 tokens has a loss of $$\ln 128{,}000 = 11.76$$ and a perplexity of 128,000.

> [!WARNING] Loss is not ability
> Two losses for each token can be compared only on the same test text with the same tokens. With other tokens, divide by the number of letters, as we did above. Longer tokens make each prediction harder, so the loss for each token rises even if the model is better. Labs use the loss to plan, and tests to measure ability.

## 2020: the laws of scale

### First, count the work

To compare training runs, we need one unit of work. A **FLOP** is one operation on two real numbers, such as one multiplication. There is a famous short rule for the FLOPs of a whole run:

$$
C \approx 6 N D
$$

$$C$$ is the total number of FLOPs, $$N$$ is the number of weights and $$D$$ is the number of training tokens. For each token, each weight that works takes part in one multiplication and one addition: 2 FLOPs. Going back through the network to find the corrections costs about twice as much: 4 more. That gives 6.

By hand: a model with 1 billion weights that reads 20 billion tokens costs $$6 \times 10^9 \times 2 \times 10^{10} = 1.2 \times 10^{20}$$ FLOPs. It is a rule of thumb. It leaves out the attention scores, which grow important when the text is long compared with the width of the model.

| Model | Weights $$N$$ | Tokens $$D$$ | $$6ND$$ (FLOPs) | Tokens for each weight |
|---|---|---|---|---|
| GPT-3 (2020) | 175B | 300B | $$3.15 \times 10^{23}$$ | 1.7 |
| Gopher (2021) | 280B | 300B | $$5.04 \times 10^{23}$$ | 1.1 |
| Chinchilla (2022) | 70B | 1.4T | $$5.88 \times 10^{23}$$ | 20 |
| Llama 3 8B (2024) | 8B | 15T | $$7.2 \times 10^{23}$$ | 1,875 |
| Llama 3 405B (2024) | 405B | 15.6T | $$3.79 \times 10^{25}$$ | 38.5 |
| DeepSeek-V3 (2024) | 37B active | 14.8T | $$3.29 \times 10^{24}$$ | 400 |
| DeepSeek-V4-Pro (2026) | 49B active | 33T | $$9.70 \times 10^{24}$$ | 673 |

Meta's own count for the 405B model is $$3.8 \times 10^{25}$$, so the short rule agrees. "Active" means the weights that work for one token; [the page on experts](history-experts-and-many-senses.md) explains that.

### A physicist's simple question

<figure class="narrow"><img src="/img/writings/history/img-h7-kaplan.jpg" alt="A man with glasses and a beard, in a green T-shirt, speaks on a stage with a paper cup in his hand" loading="lazy" /><figcaption>Jared Kaplan in June 2025. Photo: TechCrunch, CC BY 2.0, via Wikimedia Commons.</figcaption></figure>

Jared Kaplan was a theoretical physicist before he worked on AI. In a talk in 2025 he told how the scaling laws started:

> "And this was something that came about because I was just sort of asking the dumbest possible question. As a physicist, that's what you're trained to do. You sort of look at the big picture and you ask really dumb things."
>
> Jared Kaplan, [talk at Y Combinator](https://rosetta.to/u/ycombinator/scaling-and-the-road-to-human-level-ai-anthropic-co-founder-jared-kaplan) (transcript), 2025

The question was how large the data should be, and how much more data helps. He and his colleagues at OpenAI trained many small models and measured. In January 2020 they published the picture below.

The idea had earlier roots. In 2017 Joel Hestness and colleagues at Baidu had measured such straight lines for translation, language, images and speech. They cite work on learning curves from the early 1990s. The OpenAI paper did it for Transformers.

> [!PAPER] Kaplan et al. (2020), Scaling Laws for Neural Language Models · Figure 1 · page 3
> [![Figure 1 of the Kaplan scaling-law paper: three log-log plots of test loss against compute, dataset size and parameters, each a straight line, with fitted power laws of exponent 0.050, 0.095 and 0.076](/img/writings/history/h-kaplan-fig.png)](/img/writings/history/h-kaplan-fig.png)
>
> **What it says:** "Language modeling performance improves smoothly as we increase the model size, datasetset size, and amount of compute used for training. For optimal performance all three factors must be scaled up in tandem."
>
> **What it means:**
>
> On these axes each step is a multiplication, and a straight line there is a **power law**. A lab can train small models for a few days, draw the line, and read off the loss of a much larger one. The exponent for size is small, 0.076. Ten times more weights cut the loss by about 16%, because $$10^{-0.076} = 0.84$$.

### A scaling law on a laptop

You can see the line at home. We trained five tiny Transformers to predict the next letter of Wikipedia text. Each read the same 12.3 million letters. Only the width changed.

<figure class="fig"><svg viewBox="0 0 720 334" role="img" aria-label="Test loss of five small Transformers against the number of parameters, on two log axes, with the straight line through the four smaller ones. It guesses 1.23 for the largest; measured was 1.39."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="62" y1="280.0" x2="532" y2="280.0"/><text class="t-tick" x="54.0" y="284.0" text-anchor="end">1.2</text><line class="grid" x1="62" y1="228.8" x2="532" y2="228.8"/><text class="t-tick" x="54.0" y="232.8" text-anchor="end">1.4</text><line class="grid" x1="62" y1="184.5" x2="532" y2="184.5"/><text class="t-tick" x="54.0" y="188.5" text-anchor="end">1.6</text><line class="grid" x1="62" y1="145.3" x2="532" y2="145.3"/><text class="t-tick" x="54.0" y="149.3" text-anchor="end">1.8</text><line class="grid" x1="62" y1="110.4" x2="532" y2="110.4"/><text class="t-tick" x="54.0" y="114.4" text-anchor="end">2.0</text><line class="grid" x1="62" y1="78.7" x2="532" y2="78.7"/><text class="t-tick" x="54.0" y="82.7" text-anchor="end">2.2</text><line class="grid" x1="62" y1="49.8" x2="532" y2="49.8"/><text class="t-tick" x="54.0" y="53.8" text-anchor="end">2.4</text><text class="t-tick" x="140.6" y="306.0" text-anchor="middle">10,000</text><text class="t-tick" x="291.0" y="306.0" text-anchor="middle">100,000</text><text class="t-tick" x="441.4" y="306.0" text-anchor="middle">1,000,000</text><line class="axis" x1="62" y1="286" x2="532" y2="286"/><text class="t-tick" x="297.0" y="328.0" text-anchor="middle">parameters (each step to the right is ten times more)</text><text class="t-tick" x="8.0" y="24.0" text-anchor="start">test loss, nats for each letter</text><line class="l2" stroke-dasharray="6 5" x1="133.5" y1="44.8" x2="499.1" y2="272.4"/><circle class="l2" fill="none" cx="499.1" cy="272.4" r="6"/><text class="t-note" x="511.1" y="277.4" text-anchor="start">guess: 1.23</text><g class="mark"><title>width 16, 12,811 parameters: loss 2.338</title><circle class="s1 ring" cx="156.8" cy="58.5" r="5"/></g><text class="t-note" x="168.8" y="52.5" text-anchor="start">2.34</text><g class="mark"><title>width 32, 44,027 parameters: loss 2.026</title><circle class="s1 ring" cx="237.5" cy="106.1" r="5"/></g><text class="t-note" x="249.5" y="100.1" text-anchor="start">2.03</text><g class="mark"><title>width 64, 161,755 parameters: loss 1.663</title><circle class="s1 ring" cx="322.5" cy="171.6" r="5"/></g><text class="t-note" x="334.5" y="165.6" text-anchor="start">1.66</text><g class="mark"><title>width 128, 618,395 parameters: loss 1.472</title><circle class="s1 ring" cx="410.1" cy="212.1" r="5"/></g><text class="t-note" x="422.1" y="206.1" text-anchor="start">1.47</text><g class="mark"><title>width 256, 2,416,411 parameters: loss 1.391</title><circle class="s1 ring" cx="499.1" cy="230.9" r="5"/></g><text class="t-note" x="511.1" y="224.9" text-anchor="start">measured: 1.39</text></svg><figcaption>Five models from our own run. The dashed line is a power law fitted to the four smaller ones only. The open ring is its guess for the largest, and the last dot is what we measured.</figcaption></figure>

<figure><a href="/img/writings/history/h7_scaling-run.png"><img src="/img/writings/history/h7_scaling-run.png" alt="Terminal output of h7_scaling.py: five models, their number of parameters, loss and perplexity, and the fitted line" loading="lazy" /></a><figcaption>Real output on the GPU of one laptop.</figcaption></figure>

Fitted to all five points, the loss falls with a power of -0.103, and that line is within 5.3% of each. But look at the right end of the picture. The four smaller models guessed 1.228 for the largest, and it really was 1.391.

So the points bend away from the line. One likely cause is the data: all models read the same short text, and a large model may need more. We did not test that, so it is a guess. Keep it in mind for 2022.

 This is a toy: one start for each size, one short run and 27 signs. It shows the method, not the exponents of a real model.

## 2022: the balance was wrong

Kaplan's team also asked how to split a growing budget between size and data. Their answer was to put most of it into size: the best model grows as $$N \propto C^{0.73}$$. The very large models of 2020 and 2021 read only about 300 billion tokens.

In March 2022, Jordan Hoffmann and colleagues at DeepMind asked again. They trained over 400 models, from 70 million to more than 16 billion weights.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="One budget can buy three things: a large model that reads little, a small model that reads a lot, or a balance. The test loss has its lowest point near the balance."><path class="sk-l0" d="M59.1 329.4 C162.8 331.6, 264.1 331.5, 569.3 329.4 M59.8 329.9 C237.8 332.5, 416.7 332.5, 570 329.7"/><path class="sk-l0" d="M60.7 331.4 C58.5 271.4, 60.2 214.1, 59.7 40.9 M59.8 329.3 C62.8 222.1, 62.1 115.7, 60.3 39.2"/><text class="sk-t" x="20" y="30" font-size="20" text-anchor="start">test loss</text><path class="sk-l1 sk-thick" d="M89.8 83.9 C100 99.2, 127.1 148.9, 150.3 176.5 C173.6 204.1, 201.8 233.9, 229.3 249.5 C256.8 265.2, 286.8 270.2, 315.2 270.4 C343.6 270.6, 372.3 266.6, 399.8 250.9 C427.2 235.1, 455.7 204.6, 479.9 175.9 C504.2 147.1, 534.3 94.8, 545.2 78.4 M88.6 83 C98.8 98, 126 147.3, 149.7 175.2 C173.5 203, 203.5 234.7, 231.2 250.3 C258.8 265.9, 287.1 268.9, 315.5 268.6 C343.9 268.4, 373.8 264.4, 401.4 248.8 C428.9 233.2, 457 203.6, 481 175 C505.1 146.5, 535.2 93.9, 545.7 77.5"/><circle class="sk-f3" cx="315" cy="270" r="12"/><path class="sk-l3" d="M314.1 258 C316.3 257.6, 318.5 259.2, 320.3 260.8 C322.1 262.3, 324.3 264.9, 325 267.4 C325.7 269.9, 325.5 273.5, 324.6 275.7 C323.7 277.9, 321.7 279.5, 319.5 280.6 C317.3 281.6, 313.6 282.6, 311.2 281.9 C308.9 281.2, 306.3 278.4, 305.2 276.4 C304 274.4, 303.9 272.5, 304.3 269.9 C304.6 267.2, 305.5 262.5, 307.3 260.5 C309.1 258.5, 313.9 258.4, 315.3 257.8 C316.7 257.2, 315.8 256.5, 315.7 256.9 M314.9 256 C317.1 255.6, 320.3 256.6, 322 258.6 C323.7 260.6, 324.8 265.5, 325.2 268.2 C325.6 270.9, 325.7 272.4, 324.4 274.7 C323.1 277.1, 319.6 281.4, 317.6 282.5 C315.6 283.5, 314.1 282.1, 312.3 281.2 C310.5 280.3, 308.2 279.1, 306.8 276.9 C305.4 274.8, 303.5 271, 303.7 268.4 C303.8 265.9, 305.9 263.4, 307.5 261.6 C309.2 259.9, 312.1 258.3, 313.6 257.8 C315 257.4, 316 258.6, 316.3 258.8"/><text class="sk-t sk-c3 sk-b" x="315" y="312" font-size="20" text-anchor="middle">the best split</text><path class="sk-f2" d="M116 46L270 46Q282 46 282 58L282 98Q282 110 270 110L116 110Q104 110 104 98L104 58Q104 46 116 46Z"/><path class="sk-l2" d="M117.6 44.5 C147.3 46.4, 179.6 46.6, 269.2 46.3 M117 47 C153.1 45.5, 189.4 45.2, 269.6 46.3 M270 46 C279.1 47, 282.8 50.1, 284 60 M271.7 45.7 C276 47.3, 280.6 48.7, 284.5 57.1 M283.2 57.8 C282.2 68.1, 281.3 77.8, 283.9 99.9 M283 58.8 C282.4 69.3, 282.2 80.7, 281.3 97.2 M282 98 C279.9 108, 279.7 109.8, 269.2 110.9 M282.7 99 C280.3 106.1, 279.1 112.4, 271.4 110 M268.4 108.6 C227.9 113.7, 191.4 112.9, 118.2 108.8 M270.9 111 C210.5 111.1, 152.5 110.1, 115.3 110.3 M116 110 C107.4 108.5, 105.9 107.7, 102 98.9 M117.7 108.6 C110.2 108.9, 101.7 106.3, 101.8 99.8 M103.9 100 C103 82.6, 103 68.2, 106 56.9 M104.2 97.2 C103.5 90.3, 103.7 81, 104.8 57.7 M104 58 C102 49.5, 108.2 47.2, 115.5 47.2 M102.1 56.8 C104.9 49.6, 107.1 47.3, 116.3 43.7 M116 46 C116 46, 116 46, 116 46 M116 46 C116 46, 116 46, 116 46"/><text class="sk-t" x="193" y="72" font-size="20" text-anchor="middle">small model</text><text class="sk-t" x="193" y="97.6" font-size="20" text-anchor="middle">reads a lot</text><path class="sk-f4" d="M364 46L490 46Q502 46 502 58L502 98Q502 110 490 110L364 110Q352 110 352 98L352 58Q352 46 364 46Z"/><path class="sk-l4" d="M364.3 47.7 C387.2 46.9, 413.6 48.3, 490.5 44.6 M363.1 46.2 C396.6 46.5, 428.6 45.6, 490 46 M490 46 C497.4 46.5, 503.1 49.1, 500 56.8 M490.8 45.4 C497.5 44, 504 49.8, 499.9 56.3 M503.5 58.4 C500.2 72, 500 88.5, 502.3 99.9 M501.8 59 C502.5 67.3, 502.5 76.7, 502.2 98.4 M502 98 C501.9 106.4, 499.2 112, 489.3 108.4 M502.6 96.9 C502.6 107.7, 496.3 111.4, 488.5 109.3 M491.2 109.5 C455.8 111, 420.7 109.3, 366.2 109.3 M490.3 110.9 C462.2 109.8, 435 110.2, 364.6 110.4 M364 110 C355.9 110.9, 353.9 106.1, 353.2 98.4 M362.5 108.6 C353.6 108.1, 350.6 106.1, 351.2 97.5 M350.9 96.8 C353.3 82.3, 350.1 68.7, 349.9 57.4 M352.9 97.9 C351.1 86.3, 352.2 72.1, 352.4 58.5 M352 58 C350.4 50.1, 357.3 47.9, 365.3 44.7 M350.6 56 C352.8 48.4, 358.5 44.9, 362.7 46.4 M364 46 C364 46, 364 46, 364 46 M364 46 C364 46, 364 46, 364 46"/><text class="sk-t" x="427" y="72" font-size="20" text-anchor="middle">large model</text><text class="sk-t" x="427" y="97.6" font-size="20" text-anchor="middle">reads little</text><path class="sk-l0" d="M149.4 356.4 C219.9 353.5, 290.6 355.2, 501.2 356.8 M149.7 355.6 C246.9 357.6, 343.7 356.6, 500.3 355.8"/><path class="sk-l0" d="M499.2 355.8 C498.3 356.7, 494.8 359.4, 488.4 362.5 M500 356.3 C496.3 358.1, 493.4 360.1, 489.2 362.5"/><path class="sk-l0" d="M500.3 355.4 C497.5 355.1, 495.4 352.5, 488.9 350 M500.1 356 C496.6 354, 492.6 351.6, 488.6 349"/><text class="sk-t" x="325" y="388" font-size="20" text-anchor="middle">more weights, and so fewer tokens, for the same cost</text></svg><figcaption>The same money can buy size or reading. Both ends are bad. The best split is at the bottom of the curve.</figcaption></figure>

> [!PAPER] Hoffmann et al. (2022), Training Compute-Optimal Large Language Models · Abstract · page 1
> [![The Chinchilla abstract, with current large language models are significantly undertrained, the model size and the number of training tokens should be scaled equally, with 70B parameters and 4x more more data highlighted](/img/writings/history/h-chinchilla-abs.png)](/img/writings/history/h-chinchilla-abs.png)
>
> **What it says:** "for every doubling of model size the number of training tokens should also be doubled". Their model Chinchilla used "the same compute budget as Gopher but with 70B parameters and 4× more more data".
>
> **What it means:**
>
> Gopher had 280 billion weights and read about one token for each of them. Chinchilla was four times smaller, read 1.4 trillion tokens, and did better on most tests. A smaller model is also cheaper for every user. (The doubled "more more" is in the original.)

They put all their runs into one formula with three parts:

$$
L(N, D) = E + \frac{A}{N^{\alpha}} + \frac{B}{D^{\beta}}
$$

$$E$$ is the loss that no model can remove: nobody can predict a coin toss in a story. The second part is the cost of a model that is too small, and the third is the cost of too little reading. The fitted values are $$E = 1.69$$, $$A = 406.4$$, $$B = 410.7$$, $$\alpha = 0.34$$ and $$\beta = 0.28$$.

Put in Gopher, with $$N = 280 \times 10^9$$ and $$D = 300 \times 10^9$$. The size part is 0.0521 and the data part is 0.2511, so $$L = 1.9933$$. For Chinchilla the parts are 0.0835 and 0.1632, so $$L = 1.9366$$. Gopher's problem was data, not size.

<figure class="fig"><svg viewBox="0 0 720 352" role="img" aria-label="Four U-shaped curves of loss against model size, one per compute budget from 10 to the 21 to 5.76 times 10 to the 23 FLOPs. The minimum moves to larger models as the budget grows: 1.84 billion, 5.2 billion, 14.7 billion and 32.2 billion parameters."><text class="t-title" x="10" y="22">Iso-FLOP curves from the Chinchilla fit: each budget has a best model size</text><line class="grid" x1="70" y1="285.8" x2="690" y2="285.8"/><text class="t-tick" x="62" y="289.778" text-anchor="end">1.9</text><line class="grid" x1="70" y1="228.9" x2="690" y2="228.9"/><text class="t-tick" x="62" y="232.889" text-anchor="end">2.1</text><line class="grid" x1="70" y1="172.0" x2="690" y2="172.0"/><text class="t-tick" x="62" y="176" text-anchor="end">2.3</text><line class="grid" x1="70" y1="115.1" x2="690" y2="115.1"/><text class="t-tick" x="62" y="119.111" text-anchor="end">2.5</text><line class="grid" x1="70" y1="58.2" x2="690" y2="58.2"/><text class="t-tick" x="62" y="62.2222" text-anchor="end">2.7</text><line class="grid" x1="138.9" y1="44" x2="138.9" y2="300"/><text class="t-tick" x="138.889" y="318" text-anchor="middle">100M</text><line class="grid" x1="276.7" y1="44" x2="276.7" y2="300"/><text class="t-tick" x="276.667" y="318" text-anchor="middle">1B</text><line class="grid" x1="414.4" y1="44" x2="414.4" y2="300"/><text class="t-tick" x="414.444" y="318" text-anchor="middle">10B</text><line class="grid" x1="552.2" y1="44" x2="552.2" y2="300"/><text class="t-tick" x="552.222" y="318" text-anchor="middle">100B</text><line class="grid" x1="690.0" y1="44" x2="690.0" y2="300"/><text class="t-tick" x="690" y="318" text-anchor="middle">1T</text><line class="axis" x1="70" y1="300" x2="690" y2="300"/><line class="axis" x1="70" y1="44" x2="70" y2="300"/><text class="t-muted" x="690" y="338" text-anchor="end">parameters N (log scale); tokens D = C / (6N)</text><text class="t-muted" x="14" y="38">loss</text><polyline class="l3" points="110.5,48.0 113.6,52.0 116.7,55.8 119.8,59.6 123.0,63.4 126.1,67.0 129.2,70.5 132.3,74.0 135.4,77.4 138.5,80.7 141.7,83.9 144.8,87.1 147.9,90.1 151.0,93.1 154.1,96.0 157.2,98.9 160.4,101.7 163.5,104.4 166.6,107.0 169.7,109.6 172.8,112.1 175.9,114.5 179.0,116.8 182.2,119.1 185.3,121.4 188.4,123.5 191.5,125.6 194.6,127.7 197.7,129.6 200.9,131.6 204.0,133.4 207.1,135.2 210.2,136.9 213.3,138.6 216.4,140.2 219.5,141.8 222.7,143.3 225.8,144.7 228.9,146.1 232.0,147.4 235.1,148.7 238.2,149.9 241.4,151.1 244.5,152.2 247.6,153.2 250.7,154.2 253.8,155.2 256.9,156.1 260.1,156.9 263.2,157.7 266.3,158.5 269.4,159.2 272.5,159.8 275.6,160.4 278.7,161.0 281.9,161.5 285.0,161.9 288.1,162.3 291.2,162.7 294.3,163.0 297.4,163.2 300.6,163.4 303.7,163.6 306.8,163.7 309.9,163.8 313.0,163.8 316.1,163.8 319.2,163.7 322.4,163.6 325.5,163.4 328.6,163.2 331.7,162.9 334.8,162.6 337.9,162.2 341.1,161.8 344.2,161.4 347.3,160.9 350.4,160.4 353.5,159.8 356.6,159.2 359.7,158.5 362.9,157.8 366.0,157.0 369.1,156.2 372.2,155.3 375.3,154.4 378.4,153.5 381.6,152.5 384.7,151.4 387.8,150.3 390.9,149.2 394.0,148.0 397.1,146.7 400.3,145.5 403.4,144.1 406.5,142.8 409.6,141.3 412.7,139.9 415.8,138.3 418.9,136.8 422.1,135.1 425.2,133.5 428.3,131.8 431.4,130.0 434.5,128.2 437.6,126.3 440.8,124.4 443.9,122.4 447.0,120.4 450.1,118.3 453.2,116.2 456.3,114.0 459.4,111.8 462.6,109.5 465.7,107.2 468.8,104.8 471.9,102.3 475.0,99.8 478.1,97.3 481.3,94.7 484.4,92.0 487.5,89.3 490.6,86.5 493.7,83.6 496.8,80.7 499.9,77.8 503.1,74.8 506.2,71.7 509.3,68.5 512.4,65.3 515.5,62.1 518.6,58.7 521.8,55.3 524.9,51.9 528.0,48.4 531.1,44.8"/><circle class="s3" cx="313.0" cy="163.8" r="5"/><text class="t-s3" x="321.015" y="181.784">10²¹ FLOPs</text><polyline class="l1" points="98.0,48.5 101.2,53.1 104.3,57.6 107.4,62.0 110.5,66.4 113.6,70.6 116.7,74.8 119.8,78.9 123.0,82.9 126.1,86.8 129.2,90.6 132.3,94.4 135.4,98.0 138.5,101.7 141.7,105.2 144.8,108.6 147.9,112.0 151.0,115.3 154.1,118.6 157.2,121.8 160.4,124.9 163.5,127.9 166.6,130.9 169.7,133.8 172.8,136.7 175.9,139.5 179.0,142.2 182.2,144.9 185.3,147.5 188.4,150.0 191.5,152.5 194.6,154.9 197.7,157.3 200.9,159.6 204.0,161.9 207.1,164.1 210.2,166.2 213.3,168.3 216.4,170.4 219.5,172.4 222.7,174.3 225.8,176.2 228.9,178.1 232.0,179.9 235.1,181.6 238.2,183.3 241.4,185.0 244.5,186.6 247.6,188.2 250.7,189.7 253.8,191.2 256.9,192.6 260.1,194.0 263.2,195.3 266.3,196.6 269.4,197.9 272.5,199.1 275.6,200.2 278.7,201.4 281.9,202.5 285.0,203.5 288.1,204.5 291.2,205.5 294.3,206.4 297.4,207.3 300.6,208.2 303.7,209.0 306.8,209.8 309.9,210.5 313.0,211.2 316.1,211.9 319.2,212.5 322.4,213.1 325.5,213.7 328.6,214.2 331.7,214.7 334.8,215.1 337.9,215.6 341.1,215.9 344.2,216.3 347.3,216.6 350.4,216.9 353.5,217.1 356.6,217.3 359.7,217.5 362.9,217.7 366.0,217.8 369.1,217.8 372.2,217.9 375.3,217.9 378.4,217.9 381.6,217.8 384.7,217.7 387.8,217.6 390.9,217.5 394.0,217.3 397.1,217.1 400.3,216.8 403.4,216.5 406.5,216.2 409.6,215.9 412.7,215.5 415.8,215.1 418.9,214.6 422.1,214.2 425.2,213.7 428.3,213.1 431.4,212.5 434.5,211.9 437.6,211.3 440.8,210.6 443.9,209.9 447.0,209.2 450.1,208.4 453.2,207.6 456.3,206.8 459.4,205.9 462.6,205.0 465.7,204.1 468.8,203.1 471.9,202.1 475.0,201.1 478.1,200.0 481.3,198.9 484.4,197.8 487.5,196.6 490.6,195.4 493.7,194.1 496.8,192.9 499.9,191.5 503.1,190.2 506.2,188.8 509.3,187.4 512.4,185.9 515.5,184.4 518.6,182.9 521.8,181.3 524.9,179.7 528.0,178.1 531.1,176.4 534.2,174.7 537.3,172.9 540.5,171.1 543.6,169.3 546.7,167.4 549.8,165.5 552.9,163.6 556.0,161.6 559.1,159.5 562.3,157.4 565.4,155.3 568.5,153.2 571.6,151.0 574.7,148.7 577.8,146.4 581.0,144.1 584.1,141.7 587.2,139.3 590.3,136.8 593.4,134.3 596.5,131.7 599.6,129.1 602.8,126.4 605.9,123.7 609.0,121.0 612.1,118.2 615.2,115.3 618.3,112.4 621.5,109.4 624.6,106.4 627.7,103.4 630.8,100.3 633.9,97.1 637.0,93.9 640.2,90.6 643.3,87.3 646.4,83.9 649.5,80.4 652.6,76.9 655.7,73.4 658.8,69.7 662.0,66.1 665.1,62.3 668.2,58.5 671.3,54.7 674.4,50.7 677.5,46.7"/><circle class="s1" cx="375.3" cy="217.9" r="5"/><text class="t-s1" x="383.327" y="235.905">10²²</text><polyline class="l4" points="91.8,47.9 94.9,52.8 98.0,57.6 101.2,62.4 104.3,67.0 107.4,71.6 110.5,76.0 113.6,80.4 116.7,84.7 119.8,88.9 123.0,93.1 126.1,97.1 129.2,101.1 132.3,105.1 135.4,108.9 138.5,112.7 141.7,116.4 144.8,120.0 147.9,123.5 151.0,127.0 154.1,130.4 157.2,133.8 160.4,137.1 163.5,140.3 166.6,143.5 169.7,146.6 172.8,149.6 175.9,152.6 179.0,155.5 182.2,158.4 185.3,161.2 188.4,163.9 191.5,166.6 194.6,169.2 197.7,171.8 200.9,174.3 204.0,176.8 207.1,179.3 210.2,181.6 213.3,184.0 216.4,186.2 219.5,188.5 222.7,190.7 225.8,192.8 228.9,194.9 232.0,196.9 235.1,198.9 238.2,200.9 241.4,202.8 244.5,204.7 247.6,206.5 250.7,208.3 253.8,210.0 256.9,211.7 260.1,213.4 263.2,215.0 266.3,216.6 269.4,218.2 272.5,219.7 275.6,221.2 278.7,222.6 281.9,224.0 285.0,225.4 288.1,226.7 291.2,228.0 294.3,229.2 297.4,230.5 300.6,231.7 303.7,232.8 306.8,234.0 309.9,235.1 313.0,236.1 316.1,237.2 319.2,238.2 322.4,239.1 325.5,240.1 328.6,241.0 331.7,241.9 334.8,242.7 337.9,243.5 341.1,244.3 344.2,245.1 347.3,245.8 350.4,246.5 353.5,247.2 356.6,247.9 359.7,248.5 362.9,249.1 366.0,249.7 369.1,250.2 372.2,250.7 375.3,251.2 378.4,251.7 381.6,252.1 384.7,252.6 387.8,252.9 390.9,253.3 394.0,253.7 397.1,254.0 400.3,254.3 403.4,254.5 406.5,254.8 409.6,255.0 412.7,255.2 415.8,255.4 418.9,255.5 422.1,255.6 425.2,255.7 428.3,255.8 431.4,255.9 434.5,255.9 437.6,255.9 440.8,255.9 443.9,255.9 447.0,255.8 450.1,255.7 453.2,255.6 456.3,255.5 459.4,255.3 462.6,255.1 465.7,254.9 468.8,254.7 471.9,254.5 475.0,254.2 478.1,253.9 481.3,253.6 484.4,253.3 487.5,252.9 490.6,252.5 493.7,252.1 496.8,251.7 499.9,251.3 503.1,250.8 506.2,250.3 509.3,249.8 512.4,249.2 515.5,248.7 518.6,248.1 521.8,247.5 524.9,246.8 528.0,246.2 531.1,245.5 534.2,244.8 537.3,244.1 540.5,243.3 543.6,242.5 546.7,241.7 549.8,240.9 552.9,240.1 556.0,239.2 559.1,238.3 562.3,237.4 565.4,236.4 568.5,235.5 571.6,234.5 574.7,233.4 577.8,232.4 581.0,231.3 584.1,230.2 587.2,229.1 590.3,227.9 593.4,226.7 596.5,225.5 599.6,224.3 602.8,223.0 605.9,221.7 609.0,220.4 612.1,219.1 615.2,217.7 618.3,216.3 621.5,214.9 624.6,213.4 627.7,211.9 630.8,210.4 633.9,208.9 637.0,207.3 640.2,205.7 643.3,204.0 646.4,202.3 649.5,200.6 652.6,198.9 655.7,197.1 658.8,195.3 662.0,193.5 665.1,191.6 668.2,189.7 671.3,187.8 674.4,185.8 677.5,183.8 680.7,181.8 683.8,179.7 686.9,177.6 690.0,175.4"/><circle class="s4" cx="437.6" cy="255.9" r="5"/><text class="t-s4" x="445.638" y="273.908">10²³</text><polyline class="key-line" points="88.7,46.6 91.8,51.7 94.9,56.7 98.0,61.5 101.2,66.3 104.3,71.0 107.4,75.6 110.5,80.2 113.6,84.6 116.7,89.0 119.8,93.3 123.0,97.5 126.1,101.6 129.2,105.6 132.3,109.6 135.4,113.5 138.5,117.4 141.7,121.1 144.8,124.8 147.9,128.4 151.0,132.0 154.1,135.5 157.2,138.9 160.4,142.3 163.5,145.6 166.6,148.8 169.7,152.0 172.8,155.1 175.9,158.2 179.0,161.2 182.2,164.1 185.3,167.0 188.4,169.9 191.5,172.6 194.6,175.4 197.7,178.0 200.9,180.7 204.0,183.2 207.1,185.7 210.2,188.2 213.3,190.6 216.4,193.0 219.5,195.4 222.7,197.6 225.8,199.9 228.9,202.1 232.0,204.2 235.1,206.3 238.2,208.4 241.4,210.4 244.5,212.4 247.6,214.3 250.7,216.2 253.8,218.1 256.9,219.9 260.1,221.7 263.2,223.5 266.3,225.2 269.4,226.9 272.5,228.5 275.6,230.1 278.7,231.7 281.9,233.2 285.0,234.7 288.1,236.2 291.2,237.6 294.3,239.0 297.4,240.4 300.6,241.7 303.7,243.0 306.8,244.3 309.9,245.6 313.0,246.8 316.1,248.0 319.2,249.1 322.4,250.3 325.5,251.4 328.6,252.4 331.7,253.5 334.8,254.5 337.9,255.5 341.1,256.5 344.2,257.4 347.3,258.3 350.4,259.2 353.5,260.1 356.6,260.9 359.7,261.8 362.9,262.6 366.0,263.3 369.1,264.1 372.2,264.8 375.3,265.5 378.4,266.2 381.6,266.8 384.7,267.5 387.8,268.1 390.9,268.7 394.0,269.2 397.1,269.8 400.3,270.3 403.4,270.8 406.5,271.3 409.6,271.7 412.7,272.2 415.8,272.6 418.9,273.0 422.1,273.4 425.2,273.7 428.3,274.1 431.4,274.4 434.5,274.7 437.6,275.0 440.8,275.3 443.9,275.5 447.0,275.7 450.1,275.9 453.2,276.1 456.3,276.3 459.4,276.5 462.6,276.6 465.7,276.7 468.8,276.8 471.9,276.9 475.0,277.0 478.1,277.0 481.3,277.0 484.4,277.0 487.5,277.0 490.6,277.0 493.7,277.0 496.8,276.9 499.9,276.8 503.1,276.7 506.2,276.6 509.3,276.5 512.4,276.3 515.5,276.2 518.6,276.0 521.8,275.8 524.9,275.6 528.0,275.3 531.1,275.1 534.2,274.8 537.3,274.5 540.5,274.2 543.6,273.9 546.7,273.5 549.8,273.2 552.9,272.8 556.0,272.4 559.1,272.0 562.3,271.6 565.4,271.1 568.5,270.7 571.6,270.2 574.7,269.7 577.8,269.2 581.0,268.6 584.1,268.1 587.2,267.5 590.3,266.9 593.4,266.3 596.5,265.7 599.6,265.0 602.8,264.4 605.9,263.7 609.0,263.0 612.1,262.3 615.2,261.5 618.3,260.8 621.5,260.0 624.6,259.2 627.7,258.4 630.8,257.5 633.9,256.7 637.0,255.8 640.2,254.9 643.3,254.0 646.4,253.1 649.5,252.1 652.6,251.1 655.7,250.1 658.8,249.1 662.0,248.0 665.1,247.0 668.2,245.9 671.3,244.8 674.4,243.6 677.5,242.5 680.7,241.3 683.8,240.1 686.9,238.9 690.0,237.6"/><circle class="s2" cx="484.4" cy="277.0" r="5"/><text class="t-s2" x="492.372" y="295.032">5.76 × 10²³ (Gopher, Chinchilla)</text><text class="t-muted" x="80" y="288">dot = lowest loss for that budget</text></svg><figcaption>Drawn from the paper's fitted formula, not from its measured runs. Each budget has its own best size.</figcaption></figure>

<details><summary>Where is the bottom of each curve?</summary>

Put $$D = C / (6N)$$ into the formula and look for the $$N$$ where a small change no longer helps:

$$
N_{\text{opt}}(C) = G \left( \frac{C}{6} \right)^{\frac{\beta}{\alpha + \beta}}, \qquad D_{\text{opt}}(C) = \frac{C}{6 \, N_{\text{opt}}(C)}, \qquad G = \left( \frac{\alpha A}{\beta B} \right)^{\frac{1}{\alpha + \beta}}
$$

With the fitted values, the exponent is 0.452 for size and 0.548 for data. The two grow at almost the same speed. That is the main result, and it is far from Kaplan's 0.73.

</details>

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h7_budget"></div><figcaption>The fitted loss as a landscape. It falls toward larger models and toward more reading. The orange road joins all points of one budget. Gopher stands high on it and Chinchilla lower. Press "Lowest" for the best point by this formula.</figcaption></figure>

> [!WARNING] The famous "20 tokens for each weight"
> Keep 20 as a rough guide, not as a law. It comes from the paper's Table 3: 67B weights and 1.5 trillion tokens for Gopher's budget, which the paper counts as $$5.76 \times 10^{23}$$ FLOPs. The fitted formula above gives something else: 32.2B weights and about 93 tokens for each.
>
> In 2024, Tamay Besiroglu and colleagues at Epoch AI [looked into it](https://arxiv.org/abs/2404.10102). Part of the gap is rounding. With more digits, the same fit gives 40.3B weights and 59 tokens for each. Then they fitted the formula again. Their values give 18.4, which agrees with the rule of 20.

Why did two careful teams disagree? Chinchilla's authors pointed to the learning-rate schedule, which they matched to the length of each run. In 2024, Tim Pearce and Jinyeop Song looked again. In [their analysis](https://arxiv.org/abs/2406.12907), most of the gap comes from how Kaplan's team counted weights, and from the small size of their models. So be careful with a line that is drawn far past its points.

## 2023: too much training, on purpose

Chinchilla answers one question: the lowest loss for a training budget. But a model is trained once and used millions of times. In February 2023, Meta's LLaMA paper said it in one sentence:

> "the preferred model is not the fastest to train but the fastest at inference"
>
> Hugo Touvron and colleagues, [LLaMA: Open and Efficient Foundation Language Models](https://arxiv.org/abs/2302.13971), 2023

**Inference** means using the finished model. If many people will use it, build a smaller one and train it longer than the "best" length.

> [!PAPER] Llama Team, Meta (2024), The Llama 3 Herd of Models · §1 · pages 1 and 2
> [![Two passages from the Llama 3 paper: the flagship model was pre-trained using 3.8 x 10^25 FLOPs with 405B trainable parameters on 15.6T text tokens; and we also train our smaller models for much longer than is compute-optimal, and they perform better than compute-optimal models at the same inference budget](/img/writings/history/h-llama3-scale.png)](/img/writings/history/h-llama3-scale.png)
>
> **What it says:** the largest model is "approximately compute-optimal", but "we also train our smaller models for much longer than is compute-optimal".
>
> **What it means:**
>
> The 8B model read about 15 trillion tokens: almost two thousand for each weight, far beyond 20. Meta broke the rule on purpose for the models that most people would run.

With the Chinchilla formula as a rough guide, we can price that choice. The 8B model on 15T tokens gets a loss of 1.9485. The best split of the same budget has 35.6B weights and a loss of 1.9226. So the small model is only 0.0259 worse, and it needs about 4.5 times less arithmetic for each token it writes. This is only a sketch.

## What came of it, and what may come next

The laws of scale changed who builds models and how. A training run became something you can plan, and large budgets followed. They also showed the next limit: text.

Epoch AI estimated in 2024 that the stock of public human text is worth about 300 trillion tokens, after a correction for quality and repeats. The range is wide: 100 to 1,000 trillion. If the trend goes on, they expect the largest runs to use all of it "between 2026 and 2032". That point is often called the **data wall**.

Labs use three ways around it. Models read pictures, sound and video too. Models write some of their own training text. And a model can [think longer before it answers](how-models-are-trained-today.md).

For years, no theory could give the exponents from first principles. In February 2026, Francesco Cagnetta and colleagues published [a first one](https://arxiv.org/abs/2602.07488) for the case where data is the limit. It starts from the statistics of language, as Shannon did. A theory for all cases is still missing.

Kaplan's paper compares the laws with the laws of gases, which were measured long before anyone could explain them with atoms.

> [!NOTE] A thought
> I like that this story starts with a man who counted vowels by hand. The goal of today's largest machines is still his small, plain question. To me the surprise is not that the line is straight. It is how much useful ability appears when one dull number goes down.

> [!TAKEAWAYS]
> - Pre-training lowers one number: the surprise at the real next token. Perplexity turns it into a count of equal choices.
> - Shannon measured it on people in 1951: about 0.6 to 1.3 bits for each letter.
> - Training work is about $$6ND$$ FLOPs.
> - Kaplan's team showed in 2020 that the loss follows power laws. Chinchilla showed in 2022 that size and data should grow together.
> - Small models are now trained far past that point, because they are cheaper to use.

## Check yourself

<details><summary>A model gives the true next token a probability of 0.5 every time. What are its loss and its perplexity?</summary>

The loss is $$-\ln 0.5 = 0.693$$ nats, which is exactly 1 bit. The perplexity is 2: each step is like a fair coin.

</details>

<details><summary>You double both the weights and the tokens. How much more work is the training?</summary>

Four times more, because the work is about $$6ND$$.

</details>

<details><summary>Why did Chinchilla win against Gopher with four times fewer weights?</summary>

Gopher had read too little. Of the loss that could still be removed, 83% came from the data part of the formula. Chinchilla used the same budget for more reading.

</details>

<details><summary>Why would a lab train a small model on 1,875 tokens for each weight?</summary>

Training happens once, but every answer costs work in proportion to the size. For a model with many users, the smaller one is cheaper in total.

</details>

Next: [Where the Words Come From: Web Data and the Tokenizer](history-web-data-and-the-tokenizer.md), on what a model reads and how the text is cut into tokens.


---
title: "Inside a Modern Language Model: One Loss and the Laws of Scale"
description: "From Markov counting vowels in 1913 to the scaling laws of 2020 and 2022: what a language model learns, and how labs decide how large to build it."
date: 2026-10-22
tags: [history, llm, deep-learning]
series: "How AI Got Here"
series_part: 5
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

{{FIG:h7_letters|Lower is better. Our run on 60,000 letters of Wikipedia. Shannon's range comes from another text and from the guesses of people, so compare it only roughly.}}

<figure><a href="/img/writings/history/h7_letters-run.png"><img src="/img/writings/history/h7_letters-run.png" alt="Terminal output of h7_letters.py: bits for each letter for counting tables of 0 to 6 letters and for GPT-2" loading="lazy" /></a><figcaption>Real output of our script. The test text was not used for the counts.</figcaption></figure>

With no context, a letter costs 4.12 bits. Six letters of context bring that to 1.89. The gain of each further letter gets small, because most longer stretches never occurred before. GPT-2 reads much further back and needs 1.17 bits. It predicts tokens, not letters. So we added up its surprise over the whole text and divided by the number of letters.

That is inside the range that Shannon gave for people. One warning: GPT-2 may have seen some of these Wikipedia pages in training.

## What pre-training optimises

### One loss, read off every token

A modern model does not predict letters. It predicts **tokens**: short pieces of text, often a whole word. The next page shows how they are made. The long first phase, where a model reads a huge amount of text, is called **pre-training**. Its goal is the game of 1951.

{{SK:h7_game|At every position the model bets on all possible next tokens. Then it sees the real one, and the loss says how good the bet was. After a whole batch of text, the weights are changed a little.}}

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

{{FIG:h7_scaling|Five models from our own run. The dashed line is a power law fitted to the four smaller ones only. The open ring is its guess for the largest, and the last dot is what we measured.}}

<figure><a href="/img/writings/history/h7_scaling-run.png"><img src="/img/writings/history/h7_scaling-run.png" alt="Terminal output of h7_scaling.py: five models, their number of parameters, loss and perplexity, and the fitted line" loading="lazy" /></a><figcaption>Real output on the GPU of one laptop.</figcaption></figure>

Fitted to all five points, the loss falls with a power of -0.103, and that line is within 5.3% of each. But look at the right end of the picture. The four smaller models guessed 1.228 for the largest, and it really was 1.391.

So the points bend away from the line. One likely cause is the data: all models read the same short text, and a large model may need more. We did not test that, so it is a guess. Keep it in mind for 2022.

 This is a toy: one start for each size, one short run and 27 signs. It shows the method, not the exponents of a real model.

## 2022: the balance was wrong

Kaplan's team also asked how to split a growing budget between size and data. Their answer was to put most of it into size: the best model grows as $$N \propto C^{0.73}$$. The very large models of 2020 and 2021 read only about 300 billion tokens.

In March 2022, Jordan Hoffmann and colleagues at DeepMind asked again. They trained over 400 models, from 70 million to more than 16 billion weights.

{{SK:h7_budget|The same money can buy size or reading. Both ends are bad. The best split is at the bottom of the curve.}}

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

{{FIG:old7_2|Drawn from the paper's fitted formula, not from its measured runs. Each budget has its own best size.}}

<details><summary>Where is the bottom of each curve?</summary>

Put $$D = C / (6N)$$ into the formula and look for the $$N$$ where a small change no longer helps:

$$
N_{\text{opt}}(C) = G \left( \frac{C}{6} \right)^{\frac{\beta}{\alpha + \beta}}, \qquad D_{\text{opt}}(C) = \frac{C}{6 \, N_{\text{opt}}(C)}, \qquad G = \left( \frac{\alpha A}{\beta B} \right)^{\frac{1}{\alpha + \beta}}
$$

With the fitted values, the exponent is 0.452 for size and 0.548 for data. The two grow at almost the same speed. That is the main result, and it is far from Kaplan's 0.73.

</details>

{{SCENE:ds_h7_budget|The fitted loss as a landscape. It falls toward larger models and toward more reading. The orange road joins all points of one budget. Gopher stands high on it and Chinchilla lower. Press "Lowest" for the best point by this formula.}}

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

<!--PAGE
slug: history-web-data-and-the-tokenizer
title: "Where the Words Come From: Web Data and the Tokenizer"
description: "How billions of messy web pages become training text, from Common Crawl to FineWeb, and how a data-compression trick of 1994 became the alphabet of language models."
-->

In 2021, Katherine Lee and colleagues found the same English sentence of 61 words more than 60,000 times in one place. The place was C4, a famous set of cleaned web text. Every model that learned from C4 had read it again and again.

That is what the web is like. It is the largest library that people ever made, and most of its shelves hold menus, adverts and copies. This page tells how people learned to clean it. Then it tells how a small trick from a programmers' magazine came to decide what a "word" is for a machine.

> [!TIP] The whole idea in one minute
> Most training text starts as a **crawl**: a copy of public web pages. Programs remove code and menus, guess the language, drop copies, and keep the pages that teach something. The clean text is mixed with code, maths, books and text written by other models.
>
> Our small models of the last page read letters. Large models read **tokens**, pieces that are often whole words. A **tokenizer** cuts text into pieces from a fixed list. The list is built with **byte-pair encoding**: join the two neighbours that occur together most often, and repeat.

## 2007: a copy of the web for everyone

In 2007, Gil Elbaz founded a non-profit called Common Crawl. Its idea was that a copy of the web should not belong only to the large search companies. It has collected pages since 2008 and gives them away.

By its own count, the archive now holds over 300 billion pages from 19 years. It grows by three to five billion pages a month. More than 12,000 research papers cite it. Most open training sets start from it.

<figure class="narrow"><img src="/img/writings/history/img-h7-petabox.jpg" alt="A tall black rack full of computers in a plain room with a window" loading="lazy" /><figcaption>A rack of the Internet Archive, another non-profit that keeps copies of the web, in 2010. Photo: roens, CC BY-SA 2.0, via Wikimedia Commons.</figcaption></figure>

A crawl is raw: code, menus, cookie notices, spam and pages in hundreds of languages. The skill is to throw away the bad without the good.

{{SK:h7_sieve|Each sieve holds something back. The order can change, but almost every pipeline has these steps.}}

The first steps are simple rules. C4 was built at Google for the T5 model of 2019. It kept only lines that end with a punctuation mark and have at least five words, and only pages with at least three sentences. A menu does not survive that.

## 1997: how to find a copy

### A problem of a search engine

Copies are harder. In the 1990s Andrei Broder worked at a research lab of Digital in Palo Alto, near the search engine AltaVista. The young web was already full of pages that are almost the same. He wrote that we need a way to say that two documents are "roughly the same".

His answer starts with a measure from botany. In 1901 Paul Jaccard, a Swiss professor, compared the plants of different places in the Alps and the Jura. He asked what share of the species two places have in common.

<figure class="narrow"><img src="/img/writings/history/img-h7-jaccard.jpg" alt="First page of a French scientific article from 1901 with the title Étude comparative de la distribution florale dans une portion des Alpes et du Jura" loading="lazy" /><figcaption>Jaccard's comparison of mountain plants, 1901. Public domain, via Wikimedia Commons.</figcaption></figure>

Replace plants with short runs of words, called **shingles**:

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}
$$

$$A$$ and $$B$$ are the sets of shingles of two documents. The top counts the shingles that both have. The bottom counts all different shingles of the two together. $$J$$ is 1 for equal sets and 0 for nothing in common.

Take "the cat sat on the mat and looked out of the window", and the same sentence with "door" at the end. With runs of three words, each has 10 shingles. They share 9, and there are 11 in all, so $$J = 9/11 = 0.818$$.

### The trick: compare small signatures

You cannot compare billions of pages with each other. Broder's method gives each page a short **signature**.

Think of cards. Write the 11 different shingles of our two sentences on 11 cards and shuffle them. For each page, take the first card that belongs to it. Both pages take the same card if the very first one belongs to both, and 9 of the 11 cards do. So the chance is $$9/11$$, which is $$J$$.

A computer shuffles by turning each shingle into a random-looking number. The smallest number is the first card. Do that many times with different random rules, and you have a signature. The method is called **MinHash**.

Then cut the signature into groups. FineWeb, a public data set of 2024, uses 112 numbers in 14 groups of 8. Two pages count as copies if all 8 numbers agree in any one group:

$$
P(\text{copy}) = 1 - \big( 1 - J^8 \big)^{14}
$$

$$J^8$$ is the chance that one whole group agrees. One minus that is the chance that it does not, and the power 14 says that no group agrees. At $$J = 0.75$$: $$J^8 = 0.100$$, and $$1 - 0.900^{14} = 0.77$$.

We built it and tested it on pairs with a known overlap:

{{FIG:h7_minhash|The line is the formula; the dots are our test. Pages that share half of their shingles mostly stay. Pages that share 90% are almost always found.}}

Did removing copies help? Lee and colleagues trained models on cleaned and uncleaned text. Without cleaning, over 1% of what a model wrote by itself was copied word for word from its training data. After cleaning, it copied about ten times less.

## 2024: the recipe becomes public

For years, the weights of open models were public, but their data recipes were not. In 2024 a team at Hugging Face built a full pipeline in the open. They tested each step: clean the data one way, train a small model, and measure.

> [!PAPER] Penedo et al. (2024), The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale · Abstract · page 1
> [![The FineWeb abstract, with 15-trillion token dataset derived from 96 Common Crawl snapshots and 1.3-trillion token collection of educational text highlighted](/img/writings/history/h-fineweb-abs.png)](/img/writings/history/h-fineweb-abs.png)
>
> **What it says:** FineWeb is "a 15-trillion token dataset derived from 96 Common Crawl snapshots". FineWeb-Edu is "a 1.3-trillion token collection of educational text filtered from FineWeb".
>
> **What it means:**
>
> A snapshot is one crawl, so 96 of them cover many years. More than nine tenths of the clean text was still dropped to make the "Edu" part. Good data is mostly a matter of saying no.

{{FIG:old7_3|The common order of the steps. Each step throws something away.}}

One result surprised the authors. At first they removed copies across all 96 snapshots at once.

> [!PAPER] Penedo et al. (2024), The FineWeb Datasets · §3.4 · page 5
> [![A passage of the FineWeb paper: for an older crawl the data that was kept, 10% of the original, was actually of worse quality than the 90% that was removed; individually deduplicating each snapshot matched RefinedWeb](/img/writings/history/h-fineweb-dedup.png)](/img/writings/history/h-fineweb-dedup.png)
>
> **What it says:** for an older crawl, the data "that was kept (10% of the original data) was actually of worse quality than the 90% of data that was removed".
>
> **What it means:**
>
> Good pages stay online and are crawled again every year. So the global rule took them out of the old snapshots and left what nobody kept: adverts and lists of words. Cleaning each snapshot alone worked better. A step that sounds right must still be tested.

### A model that chooses what teaches

Rules cannot tell a clear lesson from a dull page. So labs train a **quality classifier**: a small, fast model that gives each page a mark.

For FineWeb-Edu, a large model, Llama-3-70B-Instruct, marked 460,000 pages from 0 to 5: how useful is this page for teaching? A small classifier learned those marks and then read all 15 trillion tokens. That took 6,000 GPU hours. Pages with a mark of 3 or more stayed.

That classifier is public, so we ran it on six short texts that we wrote ourselves:

<figure><a href="/img/writings/history/h7_clean-run.png"><img src="/img/writings/history/h7_clean-run.png" alt="Terminal output of h7_clean.py: measured and predicted chances for MinHash, then marks for six short texts: a lesson 3.16, a maths example 3.47, a news item 0.41, a diary minus 0.41, a shop page minus 0.06 and a menu bar 0.00" loading="lazy" /></a><figcaption>Real output. A mark is rounded, and 3 or more means keep. The small model only estimates a mark from 0 to 5, so it can land a little below 0.</figcaption></figure>

The lesson and the maths example stay. The news item, the diary, the shop page and the menu go. Look at what that means: the news item is good English, and it is still thrown away. This filter wants teaching text, and the model inherits that choice. Six texts are a demonstration, not a test.

The effect is real. In the paper, one model read 38 billion tokens of FineWeb-Edu. It reached the same mark on an exam-style test as a rival set did with 300 billion. In the same month, the DataComp-LM project made a contest of it: a shared pool of 240 trillion tokens and fixed training code. There too, a small classifier was the best filter.

## 2023: text written by machines

In June 2023, a team at Microsoft published a paper with the title "Textbooks Are All You Need". Their model phi-1 had only 1.3 billion weights. It learned to program from 6 billion tokens of filtered code and 1 billion tokens of textbooks that GPT-3.5 had written. It read them about 8 times, and then a small set of exercises. It solved 50.6% of a well-known set of small programming tasks. Few models did better at the time, and those were far larger.

> [!DEFINITION] Synthetic data
> Training text that a model wrote: web pages in new words, lessons, or exercises with answers. It can fill gaps in the web. It can also copy the mistakes of the model that wrote it.

Is it safe to learn from machine text? One [study of 2024](https://arxiv.org/abs/2404.01413) compared two cases. If each new model learns only from the text of the last one, quality falls step by step. If the machine text is added to the human text, that fall did not happen in their tests. Kimi K2, a large open model of 2025, used a model to say good web text again in other words.

The **mixture** matters as much as the amount. Llama 3 used about 50% general text, 25% maths and reasoning, 17% code and 8% other languages. At the very end of training, the learning rate goes down to zero and the best data is shown more often. That last part is called **annealing**. In newer models it has become a stage of its own, **mid-training**.

## 1994: an alphabet made by counting

### From saving memory to translating words

Now the text is clean, but a model works with numbers. What should one number stand for? Whole words make an endless list, and new words appear every day. Single letters make every text very long. The answer came from a place where nobody looked for it.

In February 1994, Philip Gage, a software engineer in Colorado Springs, wrote an article for the *C Users Journal*. He wanted to make files small on computers with little memory. His whole method fits in one sentence:

> "The algorithm compresses data by finding the most frequently occurring pairs of adjacent bytes in the data and replacing all instances of the pair with a byte that was not in the original data."
>
> Philip Gage, [A New Algorithm for Data Compression](https://jacobfilipp.com/DrDobbs/articles/CUJ/1994/9402/gage/gage.htm), C Users Journal, 1994

Twenty-one years later, Rico Sennrich, Barry Haddow and Alexandra Birch in Edinburgh had another problem. Their translation system knew a fixed list of words, and it failed on rare ones. But people can often translate a new word from its parts. So they took Gage's method and used it on letters, to find good parts.

> [!PAPER] Sennrich, Haddow and Birch (2016), Neural Machine Translation of Rare Words with Subword Units · Algorithm 1 · page 4
> [![Algorithm 1 of the BPE paper: about twenty lines of Python that count symbol pairs over a word list, merge the most frequent pair, and repeat ten times; the line best = max(pairs, key=pairs.get) is highlighted](/img/writings/history/h-bpe-alg.png)](/img/writings/history/h-bpe-alg.png)
>
> **What it says:** "Algorithm 1 Learn BPE operations". The toy text has the words low (5 times), lower (2), newest (6) and widest (3).
>
> **What it means:**
>
> The marked line is the whole idea: take the most frequent pair. The sign `</w>` marks the end of a word, so that "est" at the end of a word can become its own piece.

There are two steps. First the program learns a list of joins from the text and keeps their order. Later it uses the same joins, in the same order, on any new word.

{{SK:h7_tiles|Using the list. The word "lowest" was never in the toy text, but its parts were.}}

### Run it

We ran the toy of 2016, and then the same method on two million characters of Wikipedia.

<figure><a href="/img/writings/history/h7_tokens-run.png"><img src="/img/writings/history/h7_tokens-run.png" alt="Terminal output of h7_tokens.py: the ten merges of the toy, the word lowest cut into low and est, then 1,000 merges on Wikipedia text, and token counts for one sentence in four languages" loading="lazy" /></a><figcaption>Real output: the toy, the merges on Wikipedia text, and one sentence in four languages.</figcaption></figure>

The first merge is "e" + "s", seen 9 times: 6 from "newest" and 3 from "widest". After ten merges the new word "lowest" becomes two pieces, "low" and "est". On real text, the first pieces are word endings and "th". After 1,000 merges, one token holds 2.47 letters on average. Real lists are far longer, so their pieces are longer too.

Watch the ten merges one by one.

{{SCENE:ds_h7_tiles|The toy text as rows of letter tiles; a deeper row is a more frequent word. At each step the most frequent pair of tiles becomes one tile. Press "Cut lowest" to use the same joins on a word that was never in the text.}}

{{FIG:old7_4|The merges of the toy, step by step.}}

### A list for every language

OpenAI's GPT-2 used the method on **bytes**, the numbers from 0 to 255 that computers use to store any text. So every language and every sign can be written, and nothing is unknown. Its list had 50,257 entries. But the list is made by counting, and the text was mostly English. Languages that were rare in it pay for that:

{{FIG:h7_tokens|The same short sentence, "The cat is sleeping under the table.", in four languages. More tokens mean more cost and less room. The translations are ours.}}

With GPT-2's list, the Tamil sentence takes 85 tokens, and the English one takes 8. With Qwen3's list of 2025, which has about three times more entries, Tamil takes 38. That is better, and still not equal. One sentence is only an example, but [a study of 2023](https://arxiv.org/abs/2305.15425) found the same in many languages.

| Model | Year | Entries in the list |
|---|---|---|
| GPT-2 | 2019 | 50,257 |
| Llama 2 | 2023 | 32,000 |
| Llama 3 | 2024 | 128,000 |
| DeepSeek-V3 | 2024 | 128,000 |
| Gemma 4 | 2026 | 262,000 |

Why do the lists grow? A longer list means fewer tokens for the same text, so the model reads more for the same work. Meta says that its new list raised the average from 3.17 to 3.94 characters for each token. The price is a larger first and last layer, and rare entries that the model hardly ever sees.

## What came of it, and what may come next

Data work was once the part that nobody wrote about. Now it is a large part of a lab's work, and the open sets made it a science that others can check. The same cleaning also carries choices about whose language and whose knowledge count, and a mark from 0 to 5 hides them well.

Two things may change next. Some researchers want to drop the tokenizer and let models read bytes directly. Then no list has to be chosen. But it makes texts longer, and the same study found that some languages still need four times more bytes than others. And as good human text runs short, more training text will be written, or chosen, by other models.

> [!NOTE] A thought
> We speak about what a model "knows", but much of that was decided by a filter, before the first step of training. If I could ask a lab one question, I would not ask for the number of weights. I would ask to see one hundred pages that they threw away.

> [!TAKEAWAYS]
> - Most training text starts as a web crawl, and most of the crawl is thrown away.
> - MinHash finds near copies from short signatures; the overlap measure comes from botany.
> - Small classifiers keep pages that teach. They helped more than most clever rules.
> - Too much cleaning can hurt: FineWeb got better when each snapshot was cleaned alone.
> - Byte-pair encoding was made to shrink files in 1994. Since 2016 it cuts text for language models, and it is not equally kind to all languages.

## Check yourself

<details><summary>Two pages share 3 shingles and have 12 different shingles in all. What is their Jaccard overlap, and will FineWeb's rule call them copies?</summary>

$$J = 3/12 = 0.25$$. Then $$J^8$$ is about 0.000015, so the chance of a match is about 0.02%. Almost surely they are not called copies of each other.

</details>

<details><summary>Why did removing copies across all years make the old crawls worse?</summary>

Good pages stay online and occur in many crawls, so they were removed as copies. What was left in the old crawls was mostly junk that occurred once.

</details>

<details><summary>In the toy text, why is "e" + "s" the first merge?</summary>

It occurs 6 times in "newest" and 3 times in "widest", 9 in total. No pair occurs more often. "s" + "t" also has 9, and the program takes the first one it counted.

</details>

<details><summary>Why can a Tamil user pay more than an English user for the same sentence?</summary>

Many services charge for each token. The list of pieces was learned mostly from English, so Tamil text is cut into more and smaller pieces.

</details>

Next: [The Layer of 2026: What Changed Since the Transformer](history-the-layer-of-2026.md), on what happens to those tokens inside the model.

<!--PAGE
slug: history-the-layer-of-2026
title: "The Layer of 2026: What Changed Since the Transformer"
description: "Pre-norm, RMSNorm, SwiGLU, RoPE, FlashAttention and shared keys: who replaced each part of the 2017 Transformer, when and why, with a small model changed step by step."
-->

In February 2020, Noam Shazeer of Google ended a paper of a few pages with one of the most honest lines in the field. His small change to a part of the Transformer worked better, and he did not know why:

> "We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence."
>
> Noam Shazeer, [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202), 2020

It is a joke, and it is also true. The Transformer of 2017 is still the base of almost every language model. But if you open one layer of 2026, nearly every part has been exchanged. Each part has its own small story, its own people and its own reason.

> [!TIP] The whole idea in one minute
> A language model is a stack of equal layers. Each layer has **attention**, where tokens look at each other, and a **feed-forward network**, where each token is worked on alone.
>
> Since 2017 the skeleton stayed. The **norm** moved and became simpler. The feed-forward network got a **gate**. Positions became **rotations**. And attention learned to respect the slow memory of the chip, first in training and then in use. Most changes make the same model cheaper, not cleverer.

## The old layer and the new one

{{FIG:h7_layers|The layer of 2017 and a typical layer of 2026. The same skeleton, other parts.}}

We will go through the parts in the order of time. Other pages of this site explain several of them in full, so this page tells the story and gives the links.

## 2018 and 2019: the norm moves, then gets simpler

### From the main road to the side road

A token travels through the layers as a vector, a long list of numbers. That is the main road. Each block reads the vector, works on a side road, and *adds* its result back to it.

A deep network multiplies numbers again and again. They can grow without limit or shrink to nothing. A **normalisation layer** brings each vector back to a standard size.

The Transformer of 2017 did that on the main road: add the result of a block, then normalise everything ("post-norm"). GPT-2, in 2019, moved the norm to the input of each block ("pre-norm"). Its paper says this was similar to an earlier network for images.

{{SK:h7_road|With the norm on the side road, a clear path runs from the last layer to the first. Corrections can travel along it without being rescaled at every layer.}}

Why does it help? In 2020, Ruibin Xiong and colleagues worked it out. With the norm on the main road, the corrections near the last layers are very large at the start of training. So training must start with very small steps, a phase called **warm-up**. With pre-norm the corrections have a normal size from the start.

### Leave out the mean

In 2019, Biao Zhang and Rico Sennrich asked which half of the usual norm is needed. LayerNorm does two things: it moves the average to zero, and it fixes the size. They wrote that "re-centering" may be "dispensable". So they left it out:

$$
\text{RMSNorm}(x)_i = \frac{x_i}{\sqrt{\frac{1}{d} \sum_{j=1}^{d} x_j^2 + \epsilon}} \; g_i
$$

$$x$$ is the vector of one token, with $$d$$ numbers. The root is the **root mean square**: square each number, take the average, take the root. $$\epsilon$$ is a tiny number that prevents a division by zero. $$g_i$$ is a learned scale.

Take $$x = [1, 2, 3, 4]$$ and $$g = 1$$. The average of the squares is $$30/4 = 7.5$$, and its root is 2.739. The result is $$[0.365, 0.730, 1.095, 1.461]$$. The direction of the vector is the same; only its length changed. In their tests the quality was about the same, and the running time was 7% to 64% lower. The largest gain came from a version that reads only a part of the vector.

## 2020: a gate in the feed-forward network

Most weights of a simple model are in its feed-forward networks. In 2017 that was: make the vector wider, set negative numbers to zero, make it narrow again. In 2016, Yann Dauphin and colleagues at Facebook had used another design in networks for language: a **gate**. Shazeer tried that idea inside the Transformer, in several versions. The winner that spread is **SwiGLU**:

$$
\text{FFN}(x) = \big( \text{SiLU}(x W) \odot x V \big) W_2, \qquad \text{SiLU}(z) = \frac{z}{1 + e^{-z}}
$$

$$W$$ and $$V$$ are two matrices that make the vector $$x$$ wider, and $$W_2$$ makes it narrow again. The sign $$\odot$$ means: multiply number by number. One path carries the content. The other path decides how much of it passes, like a tap. **SiLU** is a smooth curve: large numbers pass, very negative ones become almost zero.

Take one place where $$xW = 2$$ and $$xV = 3$$. SiLU(2) is 1.7616, so $$1.7616 \times 3 = 5.285$$ goes on. If $$xV$$ were 0, nothing would pass.

Three matrices instead of two would cost more. So the inner width is made smaller, about $$\frac{8}{3}d$$ and not $$4d$$. Then both designs have $$8d^2$$ weights, and the comparison is fair.

> [!PAPER] Shazeer (2020), GLU Variants Improve Transformer · §4 Conclusions · page 3
> [![The conclusion of the GLU variants paper, with We offer no explanation as to why these architectures seem to work; we attribute their success, as all else, to divine benevolence highlighted](/img/writings/history/h-swiglu.png)](/img/writings/history/h-swiglu.png)
>
> **What it says:** the new versions give better results, are "simple to implement, and have no apparent computational drawbacks".
>
> **What it means:**
>
> Much of a modern layer was found in this way: try some versions and keep the one with the lower loss. SwiGLU is now in Llama, Qwen, DeepSeek and Mistral models. The explanation is still incomplete.

It is not the last word. Kimi K3, from 2026, uses a changed version called SiTU-GLU, because its makers saw numbers grow too large in a very large model.

## 2021: positions become rotations

In attention, each token makes three vectors: a **query** $$q$$, a **key** $$k$$ and a **value** $$v$$. The query of token $$i$$ is compared with the keys of all tokens $$j$$ up to $$i$$:

$$
a_{ij} = \frac{\exp(q_i \cdot k_j / \sqrt{d_h})}{\sum_{r \le i} \exp(q_i \cdot k_r / \sqrt{d_h})}, \qquad y_i = \sum_{j \le i} a_{ij} v_j
$$

$$d_h$$ is the length of these vectors. The fraction is a **softmax**: it turns scores into shares that add up to 1. With scores 0 and $$\ln 3$$ the shares are $$\frac14$$ and $$\frac34$$. If the values are 2 and 6, the output is $$0.5 + 4.5 = 5$$.

Nothing in this formula knows the order of words. The Transformer of 2017 added a pattern of waves to each token at the input. [The page on positions before RoPE](attention-position-before-rope.md) tells about the many attempts that followed.

In early 2021, Jianlin Su, of Zhuiyi Technology in Shenzhen, described another way in a series of blog posts in Chinese. In April of that year his paper appeared. In the same days, the open group EleutherAI wrote [an English article](https://blog.eleuther.ai/rotary-embeddings/) about it and tested it in their own models. That is how the idea travelled.

The idea is a clock hand. Take two numbers of a token's vector as the tip of a hand. Turn the hand a little for each position in the text.

{{SK:h7_hands|Attention compares directions. The turning changes the angle between two hands only by how far apart the words are.}}

This is **rotary position embedding**, or RoPE. Its key fact fits in one line:

$$
\big( R(m\theta)\, q \big)^{\top} \big( R(n\theta)\, k \big) = q^{\top} R\big( (n - m)\theta \big)\, k
$$

$$q$$ and $$k$$ are two numbers each. They come from the query of one token, which says what it looks for, and the key of another, which says what that one offers. $$R$$ turns a pair by an angle. $$m$$ and $$n$$ are the two positions, and $$\theta$$ is the angle for one step. On the right side, only the distance $$n - m$$ is left.

Check it with $$q = (1, 0.5)$$, $$k = (0.8, -0.2)$$ and $$\theta = 0.3$$. At positions 3 and 1 the score is 0.2389. At positions 102 and 100 it is again 0.2389. At positions 5 and 1, four apart, it is $$-0.3056$$.

Turn the hands yourself.

{{SCENE:ds_h7_hands|The two hands of the example. Each turns by 0.3 for every position, and the middle dial compares them. Positions 3 and 1 and positions 102 and 100 give the same angle. Press "5 and 1": another distance, another angle.}}

> [!PAPER] Su et al. (2021), RoFormer: Enhanced Transformer with Rotary Position Embedding · Figure 1 · page 5
> [![Figure 1 of the RoFormer paper: a query or key pair x1, x2 at position m is rotated by m theta to give the position-encoded pair; below, each pair of the vector gets its own theta, for positions 1 to 6](/img/writings/history/h-rope-fig.png)](/img/writings/history/h-rope-fig.png)
>
> **What it says:** "Implementation of Rotary Position Embedding (RoPE)."
>
> **What it means:**
>
> The top box is the clock hand. The lower box is a whole vector, cut into pairs. Each pair turns at its own speed: fast pairs see near words, slow pairs see far ones. Nothing is added to the vector, and nothing new is learned.

{{FIG:old7_6|The same query and key at two places in a text. The angle between them is equal.}}

[The page on RoPE](attention-rope.md) explains the speeds and the base. Long texts need slower hands, and [reading more than it was trained on](attention-longer-than-trained.md) covers the methods. Llama 3, for example, went from 8K to 128K tokens in six steps.

## Change one part at a time

Do these parts really help? We took a small Transformer of six layers that predicts the next letter, and changed one part at a time.

{{FIG:h7_layer|Each row keeps all changes of the rows above it. So the last row shows what RoPE adds to all the others, not RoPE alone. Our own run, two starts for each version.}}

<figure><a href="/img/writings/history/h7_layer-run.png"><img src="/img/writings/history/h7_layer-run.png" alt="Terminal output of h7_layer.py: five versions of a small Transformer with their weights and test losses for two seeds" loading="lazy" /></a><figcaption>Real output: five versions, two starts each.</figcaption></figure>

From the first row to the last, the loss fell from 1.482 to 1.404, with about the same number of weights. But not every step helped. Moving the norm made this small model a little worse, from 1.482 to 1.509. Leaving out the mean changed almost nothing. The gate and the rotations brought the gain.

That fits the story. The norm moved to make *deep* networks easy to start, and six layers with a warm-up have no such problem. RMSNorm was made to save time, not to lower the loss.

Do not read more into it than that. The model is tiny, the runs are short, and the settings were not tuned for each version. Another size could give another order.

## 2022: attention meets the memory

### The slow part was not the arithmetic

Every token looks at itself and at all tokens before it. The later ones are hidden, because the model must learn to predict them. For $$n$$ tokens that is a table of $$n \times n$$ scores. At 8,192 tokens, one table in 16-bit numbers takes 128 MiB, for one head of one layer. At 131,072 tokens it takes 32 GiB.

For years, people tried to compute only a part of the table. Tri Dao, then a student at Stanford, saw something odd. Those methods did fewer calculations, but they were often not faster. The time was lost in moving numbers between the chip's large, slow memory and its small, fast one. He later said where he learned to see that:

> "I learned a ton from just talking to systems people because they kind of figured this stuff out a while ago."
>
> Tri Dao, [Latent Space podcast](https://www.latent.space/p/flashattention), 2023

> [!PAPER] Dao et al. (2022), FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness · Figure 1 · page 2
> [![Figure 1 of FlashAttention: left, the GPU memory pyramid of SRAM at 19 TB/s and 20 MB, HBM at 1.5 TB/s and 40 GB and CPU DRAM; middle, blocks of K, V and Q copied to SRAM in an outer and inner loop; right, attention on GPT-2 taking about 15 ms in PyTorch and about 2 ms as one fused kernel](/img/writings/history/h-flash-fig.png)](/img/writings/history/h-flash-fig.png)
>
> **What it says:** FlashAttention "uses tiling to prevent materialization of the large $$N \times N$$ attention matrix". On GPT-2 it gives "a 7.6× speedup on the attention computation".
>
> **What it means:**
>
> Cut the table into tiles that fit in the fast memory. Finish one tile, update a running result, and forget the tile. The running result also keeps the largest score and the sum so far. With them, the earlier part can be scaled again when a new tile comes. So the shares of a whole row still add up to 1. The full table never exists, and the answer is exact.

[The cost of attention, and FlashAttention](attention-the-cost-and-flashattention.md) shows how the tiles work. The arithmetic still grows with $$n^2$$; it is the traffic that falls.

## 2019 to 2024: attention meets the user

When a model writes, it keeps the **keys** and **values** of all earlier tokens, so that it does not compute them again. That store is the [KV cache](llm-inference-2-kv-cache.md). For a long chat it can be larger than the model's share of the chip. Its size for one token is:

$$
\text{bytes} = 2 \times L \times H_{kv} \times d_h \times b
$$

The 2 is for keys and values. $$L$$ is the number of layers, $$H_{kv}$$ the number of key-value heads, $$d_h$$ the size of a head and $$b$$ the bytes for each number. A model in the shape of Llama 3 70B has 80 layers and 64 heads of size 128. With full attention it needs $$2 \times 80 \times 64 \times 128 \times 2 = 2{,}621{,}440$$ bytes for each token. A chat of 128K tokens would need 320 GiB.

Three answers followed, and each came from the same pain:

| Year | Who | Idea | Same shape, for each token |
|---|---|---|---|
| 2019 | Noam Shazeer, Google | **MQA**: all heads share one key and one value | 40 KiB |
| 2023 | Joshua Ainslie and colleagues, Google | **GQA**: small groups of heads share | 320 KiB with 8 groups |
| 2024 | DeepSeek | **MLA**: store one small summary and a short key for the position | not used in this shape |

Shazeer's paper of 2019 already says it: when a model writes token by token, the speed is limited by reading keys and values from memory. Full sharing saves most and can cost quality. Groups are the middle way, and Llama 3 uses them.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model · Figure 3 · page 7
> [![Figure 3 of DeepSeek-V2: four panels comparing multi-head, grouped-query, multi-query and multi-head latent attention; striped boxes mark what is cached during inference; in MLA only one compressed latent KV vector is cached and projected into keys and values](/img/writings/history/h-mla-fig.png)](/img/writings/history/h-mla-fig.png)
>
> **What it says:** "Through jointly compressing the keys and values into a latent vector, MLA significantly reduces the KV cache during inference."
>
> **What it means:**
>
> The striped boxes are what stays in memory. In the last panel, one small vector stays, and every head still gets its own keys and values from it. The figure leaves out one thing: a short extra key for the position is stored too.

{{FIG:old7_7|The store for one token in two model shapes. DeepSeek-V3 keeps 576 numbers in each of 61 layers, 512 for the summary and 64 for the position: 70,272 bytes, which is 57 times less than full attention in the same shape.}}

[GQA](attention-gqa.md) and [MLA](attention-mla.md) have their own pages.

## What came of it, and what may come next

In 2026 the parts are no longer the same everywhere. Norms, gates and rotations are almost common ground. Attention is where labs differ. Several large models of 2026, from Qwen and Kimi among others, use cheap **linear attention** in most layers and full attention in every fourth one. Others, such as DeepSeek-V3.2 and Mistral Large 4, let each token look only at the 2,048 most useful earlier ones. [What the models of 2026 use](attention-what-models-use-now.md) keeps the full table.

What may come next? One line of work changes the main road itself: Kimi K3 lets a layer choose among the results of earlier blocks of layers. Another asks a model to search for better layers by itself. Nobody knows yet whether the next part will be found by a theory or by another lucky try.

> [!NOTE] A thought
> When I put the dates side by side, I see two kinds of progress. Some parts came from asking what is really needed, like RMSNorm. Others came from looking at where the time goes, like FlashAttention. Both are open to a person with one good question, and neither needed the largest computer in the world.

> [!TAKEAWAYS]
> - The skeleton of 2017 is alive: attention, feed-forward network, and a main road through all layers.
> - The norm moved to the side road and lost its mean (RMSNorm). The feed-forward network got a gate (SwiGLU).
> - RoPE turns pairs of numbers, so that attention sees distances and not places.
> - FlashAttention gives the same answer with far less memory traffic.
> - MQA, GQA and MLA make the store of keys and values small, so that a model can serve long chats.

## Check yourself

<details><summary>RMSNorm of the vector [3, 4], with a scale of 1: what is it?</summary>

The average of the squares is $$(9 + 16)/2 = 12.5$$, and its root is 3.536. The result is $$[0.849, 1.131]$$.

</details>

<details><summary>With RoPE, the word "not" stands two places before "good". Does their score depend on where they are in the text?</summary>

The turning adds nothing for the place. Later in the text both are turned more, but the angle between them stays the same. So for the same two vectors only the distance counts. The vectors themselves can still change with the words around them.

</details>

<details><summary>FlashAttention gives the same answer and does not skip any scores. How can it be faster?</summary>

Most of the time went into moving the large table to slow memory and back. The tiles stay in fast memory, so most of that traffic disappears.

</details>

<details><summary>A model has 64 heads and changes from one key-value head for each to 8 shared ones. How much smaller is its cache?</summary>

Eight times smaller, because the size is proportional to the number of key-value heads.

</details>

Next: [A Team of Experts, and Many Senses](history-experts-and-many-senses.md), on models that use only a few of their weights at a time.

<!--PAGE
slug: history-experts-and-many-senses
title: "A Team of Experts, and Many Senses"
description: "How an idea about competing small networks from 1991 became the design of the largest models of 2026, and how pictures and sound joined words in one row of tokens."
-->

Kimi K3, a model of 2026, has 2.8 trillion weights. To write one word, it uses 104 billion of them. The other 96% do nothing for that word. They wait.

That sounds like waste, but it is one of the best ideas in the field. It is also an old one. It was worked out in 1991, for networks so small that they could learn a few vowels.

> [!TIP] The whole idea in one minute
> A **mixture of experts** replaces one large network in a layer by many smaller ones. A **router** sends each token to only a few. So the model can know a lot, and each token still costs little.
>
> The hard part is to keep all experts busy. Three methods followed: blend less and compete more (1991), a penalty for crowding (2017 to 2021), and a moving bias (2024).
>
> The second half of the page is about **many senses**. Cut a picture or a sound into pieces, turn each into a vector, and one model can read them like words.

## 1991: let them compete

### The problem of one network for everything

Robert Jacobs and Michael Jordan at MIT worked with Steven Nowlan and Geoffrey Hinton in Toronto. They had seen that one network learns badly when its task is really several tasks:

> "If backpropagation is used to train a single, multilayer network to perform different subtasks on different occasions, there will generally be strong interference effects that lead to slow learning and poor generalization."
>
> Robert Jacobs, Michael Jordan, Steven Nowlan and Geoffrey Hinton, [Adaptive Mixtures of Local Experts](https://www.cs.toronto.edu/~fritz/absps/jjnh91.pdf), 1991

**Interference** means that a lesson about one thing damages what was learned about another. So use several small networks, the experts, and one more that decides who works on which case. A note in the paper says that Jacobs and Hinton first showed the idea at a summer school in Pittsburgh in 1988. John Hampshire and Alex Waibel had built a related system for speech in 1989.

### One small change in the error

The first versions had a fault, and it was in the error function. They compared the right answer with a *blend* of all the experts:

$$
E_{\text{blend}} = \Big\| d - \sum_i p_i\, o_i \Big\|^2 \qquad\qquad E_{\text{compete}} = \sum_i p_i\, \big\| d - o_i \big\|^2
$$

$$d$$ is the right answer, $$o_i$$ is the answer of expert $$i$$, and $$p_i$$ is the share that the deciding network gives to it. The signs $$\| \cdot \|^2$$ mean the squared distance. On the left, all experts together must hit the target. On the right, each expert is marked alone.

Try it with a target of 10 and two experts with equal shares. One says 6 and the other says 14. The blend is 10, so the left error is 0: a perfect team in which both are wrong. The right error is $$0.5 \times 16 + 0.5 \times 16 = 16$$. Now each expert has a reason to be right by itself.

Here the two are equally wrong. On another case one of them will be nearer, and it will get more of that kind of work.

{{SK:h7_team|In a blend, everybody is corrected for every case. In a contest, the deciding network learns to prefer the expert that does a case best. So that expert gets most of the lesson and becomes a specialist.}}

> [!PAPER] Jacobs, Jordan, Nowlan and Hinton (1991), Adaptive Mixtures of Local Experts · page 80
> [![A passage of the 1991 paper with two highlighted sentences: the strong coupling causes the experts to cooperate nicely but tends to lead to solutions in which many experts are used for each case; a simpler remedy is to redefine the error function so that the local experts are encouraged to compete rather than cooperate; equation 1.2 follows](/img/writings/history/h7-jacobs.png)](/img/writings/history/h7-jacobs.png)
>
> **What it says:** blending makes the experts "cooperate nicely", but many experts are then used for each case. The remedy is an error that makes them "compete rather than cooperate".
>
> **What it means:**
>
> The fix is one line of mathematics, and it turns a mixed group into specialists. In the end the authors used a third error, close to this one, that gives the best expert an even larger share of the lesson.

## 2017: outrageously large

For many years the idea stayed small. Then text became plentiful, and models were limited by the cost of each token. In January 2017, Noam Shazeer and colleagues at Google, with Hinton and Jeff Dean among them, published "Outrageously Large Neural Networks".

<figure class="narrow"><img src="/img/writings/history/img-h7-dean.jpg" alt="Portrait of a man with short grey hair in a black shirt, arms crossed, against a dark background" loading="lazy" /><figcaption>Jeff Dean in 2025, one of the seven authors of the 2017 paper. Photo: Cmichel67 (Christopher Michel), CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

Their new step was to be strict. Only the best few experts run at all. The others are not computed, so they cost nothing. They tried up to 131,072 experts and 137 billion weights, between layers of an LSTM, the kind of network that came before the Transformer.

$$
p = \text{softmax}(x W_r), \qquad y = \sum_{i \in \text{TopK}(p)} \frac{p_i}{\sum_{j \in \text{TopK}(p)} p_j} \, E_i(x)
$$

$$x$$ is the vector of a token. The router's matrix $$W_r$$ gives one score for each expert, and softmax turns the scores into shares $$p$$ that add up to 1. TopK keeps the $$k$$ largest. $$E_i(x)$$ is the work of expert $$i$$. The fraction makes the kept shares add up to 1 again.

By hand: of 8 experts, the best two have shares 0.4528 and 0.1666. Together that is 0.6194. Their new shares are $$0.4528/0.6194 = 0.731$$ and 0.269. The other six do nothing.

{{FIG:old7_8|One token and its router, with 8 experts and the best 2, as in Mixtral.}}

Think of a hospital. It has many specialists, but one patient sees two of them, chosen at the front desk. The hospital knows a lot, and the visit stays short.

## 2020 to 2024: keep everybody busy

### The rich get richer

A router left alone has a bad habit. An expert that is a little better at the start gets more tokens. So it learns more, and then it gets even more tokens. The others learn nothing. There is also a practical cost: experts live on different chips, and everybody waits for the busiest one.

Google's Switch Transformer of 2021 sent each token to just one expert. With one expert, the fraction above would always be 1, and the router would learn nothing from it. So Switch multiplies the answer by the plain share $$p_i$$. It also added a small penalty for crowding:

$$
\mathcal{L}_{\text{aux}} = \alpha \, N \sum_{i=1}^{N} f_i \, P_i
$$

$$N$$ is the number of experts. $$f_i$$ is the share of tokens that expert $$i$$ really got, and $$P_i$$ is the average share that the router wanted to give it. $$\alpha$$ is a small weight, 0.01 in the paper. With 8 experts and perfect balance, $$N$$ times the sum is $$8 \times 8 \times \frac{1}{8} \times \frac{1}{8} = 1$$, so the penalty is 0.01. If one expert gets all tokens and the router is certain each time, it is 8 times larger, 0.08.

> [!PAPER] Fedus, Zoph and Shazeer (2021), Switch Transformers · Figure 2 · page 5
> [![Figure 2 of the Switch Transformer paper: the dense feed-forward layer of a Transformer block is replaced by a switching layer of four experts; two tokens, More and Parameters, each go through a router that picks one expert, FFN 2 with probability 0.65 and FFN 1 with probability 0.8](/img/writings/history/h-switch-fig.png)](/img/writings/history/h-switch-fig.png)
>
> **What it says:** the router "independently routes each token", and the output of the chosen expert is "multiplied by the router gate value".
>
> **What it means:**
>
> Two tokens of one sentence go to different experts in the same layer. Against a dense model with the same work for each token, training was up to 7 times faster. The team also built models with more than a trillion weights.

The penalty has a price: it pulls against the real goal, good text. In 2024 a team at DeepSeek found a way with almost no penalty. Give each expert a **bias** that is added to its score only when the best ones are chosen. After each step, lower it a little for a busy expert and raise it a little for an idle one. [Keeping the experts busy](deepseek-keeping-the-experts-busy.md) explains it in full.

### Our own small team

We built both parts of the story: the contest of 1991, and a router with two favourites.

<figure><a href="/img/writings/history/h7_experts-run.png"><img src="/img/writings/history/h7_experts-run.png" alt="Terminal output of h7_experts.py: error and sharing for blended and competing experts, and the share of tokens for eight experts with no help, with the balance loss and with a moving bias" loading="lazy" /></a><figcaption>Real output of both tests.</figcaption></figure>

In the first test, four kinds of points each follow their own rule, and there are eight small experts. The two errors learn the task about equally well: 0.484 for the blend and 0.526 for the contest. But the blend uses 1.36 experts for a case on average, and the contest 1.06. We count with the entropy $$H$$ of the shares in bits, as $$2^H$$. Two equal shares give 2, and one full share gives 1.

That is the effect the paper describes: competition makes specialists. It did not make our small system more exact.

{{FIG:h7_router|Our second test. Each token goes to one expert, and two of the eight start with an advantage.}}

In the second test, the busiest expert got 31.7% of the tokens without help, and the idlest 1.2%. With the moving bias the range was 16.6% to 8.2%. The error did not fall; it even rose a little, from 6.02 to 6.43. Balance is not free in this toy. At scale it pays in another way, because the chips wait less for each other.

Here are the shares of that test, one ball for each 1%.

{{SCENE:ds_h7_crowd|The second test as 100 balls and eight experts. Without help the first tower takes about a third of them, and the last expert gets one. Press "Moving bias" and the towers are almost equal.}}

## 2023 to 2026: the design of the largest models

In December 2023, Mistral AI gave away the weights of Mixtral, and many people ran such a model for the first time.

> [!PAPER] Jiang et al. (2024), Mixtral of Experts · Figure 1 · page 2
> [![Figure 1 of the Mixtral paper: inputs go to a router, which sends them to two of several expert boxes; the experts' outputs are summed with the gating weights](/img/writings/history/h-mixtral-fig.png)](/img/writings/history/h-mixtral-fig.png)
>
> **What it says:** "Each input vector is assigned to 2 of the 8 experts by a router."
>
> **What it means:**
>
> Each token has 47 billion weights to choose from and uses 13 billion. Attention is shared by all tokens; only the feed-forward part is split.

DeepSeek went for many small experts, plus one **shared expert** that sees every token and learns what all of them need. DeepSeek-V3 has 256 experts in a layer and uses 8 of them for a token, plus the shared one.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Figure 2 · page 7
> [![Figure 2 of the DeepSeek-V3 report: a Transformer block of RMSNorm, attention, RMSNorm and feed-forward, repeated L times; the feed-forward is DeepSeekMoE, with shared experts and routed experts chosen by a top-K router; the attention is multi-head latent attention, with a cached latent for keys and values and RoPE applied to separate parts](/img/writings/history/h-dsv3-fig.png)](/img/writings/history/h-dsv3-fig.png)
>
> **What it says:** "Following DeepSeek-V2, we adopt MLA and DeepSeekMoE for efficient inference and economical training."
>
> **What it means:**
>
> The left column is the layer of [the page before](history-the-layer-of-2026.md). The top box is the team of experts. [The V3 architecture](deepseek-2-the-v3-architecture.md) goes through the whole picture.

{{FIG:h7_moe|From each lab's own report or model card. The orange bar is the whole model; the blue bar is what works for one token.}}

The direction is clear. The whole model grew 60 times from Mixtral to Kimi K3, and the working part only 8 times. Kimi K3 uses 16 of 896 experts for a token.

The closed labs say less. Google is the most open of them. Its card for [Gemini 4 Argon](https://deepmind.google/models/model-cards/gemini-4-argon/), of October 2026, calls it "a large scale sparse mixture-of-experts (MoE)" model "with native multimodal support for text, vision, and audio inputs". OpenAI released an open model with experts in 2025, gpt-oss. For their main models, OpenAI and Anthropic do not publish the design. Numbers in the press are not from the labs, so they are not on this page.

Not every new model works this way. Small models for phones and laptops are often dense, because there the memory is the limit, not the work.

## 2020 to 2026: pictures and sound join the row

### A picture is a row of patches

So far we changed which weights work on a token. But what may a token be? Any vector will do, and it does not have to come from a word.

In 2020 a team at Google asked whether a Transformer could see with almost no change. [The story of the CNN](history-the-story-of-the-cnn.md) tells what came before. Their answer was to cut the picture into squares.

> [!PAPER] Dosovitskiy et al. (2020), An Image is Worth 16x16 Words · Figure 1 · page 3
> [![Figure 1 of the ViT paper: an image is split into nine patches, each flattened and linearly projected, given a position embedding and fed with an extra class token into a Transformer encoder of norm, multi-head attention and MLP blocks, with an MLP head that outputs the class](/img/writings/history/h-vit-fig.png)](/img/writings/history/h-vit-fig.png)
>
> **What it says:** "We split an image into fixed-size patches, linearly embed each of them, add position embeddings, and feed the resulting sequence of vectors to a standard Transformer encoder."
>
> **What it means:**
>
> After that, a patch is a vector like any word. A picture of 224 by 224 points with patches of 16 by 16 gives $$14 \times 14 = 196$$ tokens.

A picture of 1,024 by 1,024 points gives 4,096 tokens, as many as several pages of text. So most models press neighbouring patches together.

{{SK:h7_senses|Everything becomes vectors in one row. For the decoder there is no difference in kind, only in what the vectors mean.}}

### Later, or from the first day

Early open models joined the senses late: take a finished language model and a finished picture network, and train a small bridge between them. The other way is to train on text, pictures and sound from the first day. This is called **native multimodality**.

Google's first Gemini report of December 2023 described its models that way. Meta's Chameleon followed in 2024 and Llama 4 in 2025. In 2026 it is normal for large open models: MiniMax-M4 is "jointly trained on text, images, and videos from the outset of pretraining". There are steps between the two. Mistral Large 4 reads pictures during pre-training, but its picture network was trained before and does not change.

Google's Gemma 4 goes one step further in its 12-billion model. It has no separate networks for seeing and hearing. Raw patches and raw sound go straight into the one model.

{{FIG:old7_9|Pictures, sound and text on their way into one row.}}

Long rows make this useful. Google's Gemini 1.5 report of 2024 tested a search in up to 9.7 million sound tokens, which is 107 hours of audio.

## What came of it, and what may come next

Experts changed the meaning of "how large is this model?". Now there are two answers: how much it holds, and how much it uses. The first needs memory, the second needs work. That is why a model with a trillion weights can answer quickly in a data centre and still not fit on your desk.

What is still open? Nobody can choose the best number of experts without trying. When people look at which tokens an expert gets, they often find patterns of grammar or form, not "the chemistry expert". And the senses are still uneven: most models read pictures and sound better than they make them. Touch, smell and the body of a robot are only at the start.

> [!NOTE] A thought
> The paper of 1991 and the models of 2026 share a thought that I find true for people too. If a whole group is praised or blamed for a result, nobody has to be right alone. Give each one a clear part, and they become good at it. The hard work is then the job of the router: to know whom to ask.

> [!TAKEAWAYS]
> - In a mixture of experts, each token uses only a few of many small networks.
> - The idea of 1991: mark each expert alone, so that they compete and specialise.
> - In 2017 the unused experts were switched off, and size came apart from cost.
> - A router must be kept in balance: by a penalty, or by a bias that moves.
> - Patches of pictures and slices of sound become tokens, and newer models learn from all of them from the start.

## Check yourself

<details><summary>A target is 4. Two experts with equal shares say 2 and 6. What are the blend error and the contest error?</summary>

The blend is 4, so the blend error is 0. The contest error is $$0.5 \times 4 + 0.5 \times 4 = 4$$.

</details>

<details><summary>A model has 671 billion weights and uses 37 billion for a token. What share is that, and what do the others cost?</summary>

About 5.5%. The others cost no work for that token, but they must be in memory, because the next token may need them.

</details>

<details><summary>Why is a router without balance a problem for speed?</summary>

Experts are on different chips. The step ends only when the busiest expert is finished, so all the others wait.

</details>

<details><summary>How many tokens does a 448 by 448 picture give with patches of 16 by 16?</summary>

$$448/16 = 28$$, and $$28 \times 28 = 784$$.

</details>

Next: [Ten Thousand Chips and One Model](history-ten-thousand-chips-and-one-model.md), on how such a model is trained without falling apart.

<!--PAGE
slug: history-ten-thousand-chips-and-one-model
title: "Ten Thousand Chips and One Model"
description: "Why Google built its own chip in 15 months, how one model is cut across thousands of chips, and how a training run survives a failure every few hours."
-->

In 2013, people at Google made a small calculation. Suppose that everybody used voice search for three minutes a day. The new speech networks would need so much work that Google would have to double its data centres.

Nobody wanted to pay for that. So the company started a hurried project: a chip that could do one thing well, the arithmetic of neural networks. Fifteen months later it was running.

This page is about that machine and the ones that followed. It is also about a less famous problem. When ten thousand chips work on one model for weeks, some of them will break. The run must go on.

> [!TIP] The whole idea in one minute
> A large model does not fit on one chip, and one chip would need far too long. So the work is cut in several ways: the data, the matrices, and the stack of layers.
>
> Shorter numbers save time and memory. An **optimizer** decides how each weight moves, and a **schedule** decides how large the steps are. And because something always breaks, the run is saved again and again. A formula of 1974 says how often.

## 2013: a chip for one job

> [!PAPER] Jouppi et al. (2017), In-Datacenter Performance Analysis of a Tensor Processing Unit · §2 · page 2
> [![A passage of the TPU paper; the highlighted words say that people use voice search for 3 minutes a day and that this would require our datacenters to double](/img/writings/history/h7-tpu.png)](/img/writings/history/h7-tpu.png)
>
> **What it says:** the projection "would require our datacenters to double". The chip "was designed, verified, built, and deployed in datacenters in just 15 months".
>
> **What it means:**
>
> Google had looked at special chips before and found them not worth it, because it had spare computers. A forecast changed that. The first TPU could only *use* finished networks. Training came with the next versions.

A **TPU** is a tensor processing unit. It and the GPU are both **accelerators**: chips that do many multiplications at the same time. The GPU came from computer games; [this page](nvidia-gpus-every-architecture-and-product.md) lists its families.

<figure><img src="/img/writings/history/img-tpu3.jpg" alt="A blue circuit board with four large chips under copper cold plates, joined by grey liquid-cooling tubes" loading="lazy" /><figcaption>A TPU v3 board with four chips, cooled by liquid. Photo: Zinskauf, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

One chip is never enough, so the chips are joined into **pods**:

| Chip | Year | Chips in one pod | Peak for each chip |
|---|---|---|---|
| TPU v4 | in use since 2020 | 4,096 | 275 trillion operations a second (16-bit) |
| TPU v5p | trained Gemini 2.5 (2025) | 8,960 | 459 trillion (16-bit) |
| Ironwood | announced April 2025 | 9,216 | 4,614 trillion (8-bit) |
| TPU 8t | announced April 2026 | 9,600 | 12,600 trillion (4-bit) |

Be careful with the last column. The numbers get shorter from row to row, from 16 to 4 bits. So part of the growth is a change of the unit. The newest generation also has two kinds of chip, one for training (8t) and one for answering (8i).

<figure><img src="/img/writings/history/img-h7-dalles.jpg" alt="Power lines and a fenced electrical station in front of low buildings with white cooling towers" loading="lazy" /><figcaption>Google's data centre in The Dalles, Oregon, in 2011, with its own power station in front. Photo: Visitor7, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

No run reaches the peak. Meta trained Llama 3 405B on up to 16,384 NVIDIA H100 chips. At that size, 38% to 41% of their peak went into useful work. If the whole run had gone at that rate, we estimate 67 to 71 days of pure training. Mistral Large 4, in 2026, used 3,840 chips near Paris for 45 days, with a share of 36%.

## 2018 to 2020: three ways to cut a model

{{SK:h7_cuts|The same four layers and two machines. Real runs use all three cuts together.}}

**Share the data.** Every machine has the whole model and reads different examples. Then all average their corrections. This is the oldest way, and the result is the same as on one large machine.

**Cut the matrices.** In 2019 a team at NVIDIA published Megatron-LM. Each layer lives on several chips. They must exchange results inside every layer, so they need fast links, usually inside one box.

> [!PAPER] Shoeybi et al. (2019), Megatron-LM · Figure 3 · page 4
> [![Figure 3 of Megatron-LM: (a) the MLP block with the first weight matrix A split by columns into A1 and A2 and the second matrix B split by rows, with operators f and g at the ends; (b) self-attention with the heads split across two GPUs in the same way](/img/writings/history/h-megatron-fig.png)](/img/writings/history/h-megatron-fig.png)
>
> **What it says:** "Blocks of Transformer with Model Parallelism."
>
> **What it means:**
>
> Cut the first matrix by columns and the second by rows. Then each chip can do its half alone, and the halves are added once at the end. The team trained a model with 8.3 billion weights on 512 GPUs.

**Cut the stack.** In 2018 Google's GPipe gave each machine some of the layers, like stations on an assembly line. At the start and the end of each batch, some stations have nothing to do. If a batch is cut into $$m$$ small parts and there are $$p$$ stations, the idle share is:

$$
\text{idle} = \frac{p - 1}{m + p - 1}
$$

With 4 stations and 4 parts, $$3/7 = 43\%$$ of the time is lost. With 32 parts it is $$3/35 = 8.6\%$$.

{{FIG:old7_10|The three cuts in more detail, with the idle time of the pipeline.}}

Models with experts add a fourth cut: different experts on different chips. [DualPipe and the training cluster](deepseek-dualpipe-and-the-training-cluster.md) shows how DeepSeek overlapped all this work.

Try the first three cuts on a small block.

{{SCENE:ds_h7_split|A model of four layers on two machines. Share the data, and each machine has a full copy. Cut the matrices, and every layer is split. Cut the stack, and each machine has two layers. The green bars show where they must talk.}}

### Where does the memory go?

Training needs far more memory than the weights. With the usual optimizer, each weight needs 16 bytes. That is 2 for itself, 2 for its correction, and 12 for a precise copy and two running averages. For 70 billion weights that is 1,120 GB, the full memory of 14 chips with 80 GB each. The results inside the network, kept for the way back, come on top.

In 2019, Samyam Rajbhandari and colleagues at Microsoft saw that machines that share data all keep the same 12 bytes. That is a waste. Let each keep only its part, and fetch the rest when it is needed. The method is called **ZeRO**, and it has three stages.

Their example has 7.5 billion weights, so 120 GB at 16 bytes each, and 64 chips. With the 12 bytes shared out, each chip holds 31.4 GB. With the corrections shared out too, it is 16.6 GB. With the weights as well, it is $$120/64 = 1.9$$ GB.

## 2017 to 2026: shorter numbers

A number with half the bits needs half the room and half the traffic. A chip can also work on about twice as many at once. In 2017, Paulius Micikevicius and colleagues at NVIDIA and Baidu showed that networks can learn with 16-bit numbers. Their recipe keeps one precise 32-bit copy of the weights, so that tiny steps are not lost.

DeepSeek-V3 went down to 8 bits for most of its work in 2024. Its report says it was the first to show that this works "on an extremely large-scale model". The sensitive parts keep more bits. [Training in FP8](deepseek-fp8-training.md) explains the trick: every small block of numbers gets its own scale.

## How large a step?

### From Adam to Muon

The slope of the loss says in which direction each weight should move. The **optimizer** turns that into a real step. For years the standard was **AdamW**, from Ilya Loshchilov and Frank Hutter in 2017, built on Adam of 2014. It keeps two running averages: of the slope, and of the squared slope.

$$
w_t = w_{t-1} - \eta \left( \frac{\hat m_t}{\sqrt{\hat v_t} + \epsilon} + \lambda w_{t-1} \right)
$$

$$w$$ is a weight, and $$\eta$$ is the **learning rate**, the size of a step. $$\hat m_t$$ is the average slope and $$\hat v_t$$ the average squared slope. The hat means: corrected, because both averages start at zero and are too small at first. $$\lambda$$ pulls each weight a little toward zero, and $$\epsilon$$ prevents a division by zero.

<details><summary>How are the two averages computed?</summary>

With the slope $$g_t$$ and the usual values $$\beta_1 = 0.9$$ and $$\beta_2 = 0.999$$:

$$
m_t = \beta_1 m_{t-1} + (1 - \beta_1) g_t, \qquad v_t = \beta_2 v_{t-1} + (1 - \beta_2) g_t^2, \qquad \hat m_t = \frac{m_t}{1 - \beta_1^t}, \qquad \hat v_t = \frac{v_t}{1 - \beta_2^t}
$$

First step with a slope of 0.5: $$m_1 = 0.1 \times 0.5 = 0.05$$ and $$v_1 = 0.001 \times 0.25 = 0.00025$$. The correction gives $$0.05/0.1 = 0.5$$ and $$0.00025/0.001 = 0.25$$.

</details>

On the very first step, $$\hat m$$ is the slope itself and $$\sqrt{\hat v}$$ is its size. With a weight of 1.0, a slope of 0.5, $$\eta = 0.001$$ and $$\lambda = 0.1$$, the weight becomes $$1 - 0.001 \times (1 + 0.1) = 0.9989$$. With a slope of 50 it is again 0.9989. So one wild slope cannot throw the model far.

Then something changed. In December 2024, Keller Jordan wrote a blog post about **Muon**. AdamW treats each weight alone. Muon looks at a whole matrix, and makes its correction act about equally in all directions.

It first won races for training a small model fast. By 2026, Kimi K2 and K3, MiniMax-M4 and DeepSeek-V4 used it or a version of it for most of their weights. Mistral Large 4 stayed with AdamW. [Racing AdamW on a laptop](racing-adamw-on-a-laptop.md) lets you try the two.

### Warm up, then slow down

The learning rate changes during the run. It starts near zero, climbs for a short time, and then falls along a smooth curve. Llama 3 405B climbed for 8,000 steps to $$8 \times 10^{-5}$$, and then fell to a hundredth of that at step 1,200,000.

{{FIG:old7_11|The schedule of Llama 3 405B, drawn from the numbers in its report.}}

## When things break

### The loss jumps

In 2022, Google's PaLM paper was unusually open. During its largest run, the loss "spiked" about 20 times. The team went back to a copy from about 100 steps earlier and skipped 200 to 500 batches of data. The same batches did no harm to an earlier copy of the model. So the data alone was not the cause.

Later reports are calmer. DeepSeek-V3 had no spike that could not be repaired and never went back. Kimi K2 read 15.5 trillion tokens "with zero loss spike".

### The chips fail

<figure class="narrow"><img src="/img/writings/history/img-h7-lamport.jpg" alt="A man with grey hair, a beard and glasses, in a light blue T-shirt, in front of green leaves" loading="lazy" /><figcaption>Leslie Lamport. Photo: Leslie Lamport, free use, via Wikimedia Commons.</figcaption></figure>

Leslie Lamport received the Turing Award for 2013, the highest prize in computing, for work on systems of many computers. In May 1987, he wrote a message to the other people in his lab:

> "A distributed system is one in which the failure of a computer you didn't even know existed can render your own computer unusable."
>
> Leslie Lamport, [e-mail of 28 May 1987](https://www.microsoft.com/en-us/research/publication/distribution/)

A training run is such a system. In one stretch of 54 days, the run of Llama 3 405B stopped 466 times. Of these stops, 419 were not planned, and about 78% of those came from the hardware. That is a stop every 2.8 hours.

> [!PAPER] Gemini Team, Google (2025), Gemini 2.5 · §2.3 · page 4
> [![Section 2.3 of the Gemini 2.5 report, with multiple 8960-chip pods of Google's TPUv5p accelerators and interruptions from hardware failures multiple times per hour highlighted](/img/writings/history/h-gemini25-tpu.png)](/img/writings/history/h-gemini25-tpu.png)
>
> **What it says:** "At the scale of this training run we see interruptions from hardware failures multiple times per hour."
>
> **What it means:**
>
> Google's answer is to go on with fewer chips while a broken group is replaced, at about 97% of the speed. In the end, the chips were computing 93.4% of the time. About 4.5% of those steps were repeats, after the team went back to look for a fault.

### How often should you save?

The cure is an old one: save a copy, a **checkpoint**, and after a failure start again from there.

{{SK:h7_saves|The red part of the work must be done twice. More saves make it shorter, but each save costs time too.}}

In 1974, John Young published a formula for the best time between two saves. Computers were slow then, and long jobs died often:

$$
T \approx \sqrt{2 \, T_s \, T_f}
$$

$$T_s$$ is the time that one save takes, and $$T_f$$ is the average time between failures. The product says: if saving is cheap, save often; if failures are rare, save rarely.

Count all stops of Llama 3, the planned ones too. Then $$T_f = 54 \times 24 / 466 = 2.78$$ hours, or 167 minutes. (With only the 419 surprises it is 186 minutes, and the rule below gives 19.3.) Suppose that a save takes one minute. Then $$T = \sqrt{2 \times 1 \times 167} = 18.3$$ minutes. We let a program live through those 54 days 200 times:

<figure><a href="/img/writings/history/h7_failures-run.png"><img src="/img/writings/history/h7_failures-run.png" alt="Terminal output of h7_failures.py: the same training step on one machine and on four, then the share of useful time for saves every 2 to 240 minutes" loading="lazy" /></a><figcaption>Real output. Each line is the mean of 200 simulated runs.</figcaption></figure>

{{FIG:h7_saves|Our simulation: a save costs 1 minute and a restart 10. The top is where the formula of 1974 says it should be.}}

With a save every 18 minutes, 84.4% of the time is useful. With one every four hours, it is 41.9%. The one minute for a save and ten minutes for a restart are our guesses, not Meta's numbers. The first lines of the output check the cuts: four machines give the same correction as one, up to rounding.

Mistral gives a real number for 2026:

> [!PAPER] Mistral AI (2026), Mistral Large 4 · page 2
> [![A passage of the Mistral Large 4 report; pretraining took 45 days and a goodput of 94.1% are highlighted](/img/writings/history/h7-mistral.png)](/img/writings/history/h7-mistral.png)
>
> **What it says:** "Pretraining took 45 days, or about 4.15 million GPU-hours", with "a goodput of 94.1%".
>
> **What it means:**
>
> **Goodput** is the share of time that really moves the training forward. Less than 6% was lost to failures, saves and repeats.

## What does it cost?

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · Table 1 and §1 · page 5
> [![Table 1 of the DeepSeek-V3 report: training costs of 2664K H800 GPU hours for pre-training, 119K for context extension and 5K for post-training, 2788K in total, or 5.576 million US dollars at 2 dollars per GPU hour; with the passage that the costs exclude prior research and ablation experiments highlighted](/img/writings/history/h-dsv3-cost.png)](/img/writings/history/h-dsv3-cost.png)
>
> **What it says:** 2,788K GPU hours, or "$5.576M" at "$2 per GPU hour". The costs cover "only the official training".
>
> **What it means:**
>
> This is the rent for the final run at an assumed price. It leaves out the people, the chips and all the earlier tests. It is often quoted as the cost of the whole model, and that is wrong. [Training V3](deepseek-3-training-v3.md) checks the numbers.

Closed labs do not publish what their training runs cost.

## What came of it, and what may come next

These methods made size an engineering question. If you can cut a model, you can buy your way to a larger one. That also decides who can take part: few groups in the world own ten thousand such chips.

The limits are moving again. Electricity and cooling now decide where a data centre can stand. Training is spread over several buildings, and even several cities may work on one model. Chips will use still shorter numbers. Failures will not go away: with more parts, something is always broken.

> [!NOTE] A thought
> I find the simulation comforting. A system can lose a part every three hours and still do useful work most of the time. It only has to expect failure and save what it has. The people who wrote about that in the 1970s and 1980s never saw a language model. Their work is inside every one of them.

> [!TAKEAWAYS]
> - Google's TPU began with a forecast about voice search in 2013 and was ready in 15 months.
> - A model is cut by data, by matrix and by layer, and usually by all three.
> - ZeRO removes the copies of the optimizer's memory; shorter numbers save time and traffic.
> - AdamW was the standard for years. Since 2025 several large models use Muon.
> - Large runs fail every few hours or more often. Save at about $$\sqrt{2 \, T_s \, T_f}$$.

## Check yourself

<details><summary>A pipeline has 8 stations and 56 small parts in a batch. What share of the time is idle?</summary>

$$(8 - 1)/(56 + 8 - 1) = 7/63 = 11\%$$.

</details>

<details><summary>A save takes 2 minutes, and a failure comes every 400 minutes on average. How often should you save?</summary>

$$\sqrt{2 \times 2 \times 400} = \sqrt{1600} = 40$$ minutes.

</details>

<details><summary>Why does cutting a matrix need faster links than sharing the data?</summary>

Chips that share a matrix exchange results inside every layer. Chips that share data only have to add up their corrections, and they can do that while the backward pass still runs.

</details>

<details><summary>Why is "$5.576 million" not the cost of making DeepSeek-V3?</summary>

It is only the rent of the chips for the final run, at an assumed price. Research, failed tests, staff and the chips themselves are not in it.

</details>

Next: [Built to Be Used, and What Is Still Open](history-built-to-be-used-and-what-is-open.md), the last page of this section.

<!--PAGE
slug: history-built-to-be-used-and-what-is-open
title: "Built to Be Used, and What Is Still Open"
description: "Drafts, short numbers and students of large models: how a finished model answers millions of people. Then the whole history on one road, and the questions nobody has answered."
-->

In 2015, Geoffrey Hinton, Oriol Vinyals and Jeff Dean began a paper about neural networks with insects:

> "Many insects have a larval form that is optimized for extracting energy and nutrients from the environment and a completely different adult form that is optimized for the very different requirements of traveling and reproduction."
>
> Geoffrey Hinton, Oriol Vinyals and Jeff Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015

A caterpillar eats, and a butterfly flies. Why, they asked, do we use the same form of a model for learning and for working? Training is slow, and it can use a huge machine. An answer must come in a moment, for millions of people, at a price that somebody can pay.

This is the last page of the section. It tells how a finished model is made light enough to work. Then it looks back over the whole road, and forward.

> [!TIP] The whole idea in one minute
> Three tricks make a large model cheaper to use. **Distillation**: a small model learns from a large one. **Speculative decoding**: a small model writes ahead, and the large one checks. **Quantisation**: store each weight in fewer bits.
>
> Behind them is a history of more than 200 years, from a line through dots to machines that write and reason. Each step solved one limit and met the next. Several large questions are still open.

## 2015: the student and the teacher

### The idea

Rich Caruana and his colleagues had already shown that the knowledge of a large group of models can be pressed into one small one. Hinton's team found a clear way to say what is passed on.

A label says: this is a 2. A good teacher says more: this is a 2, but it looks a little like a 3, and not at all like a 4. Those small shares hold much of what the teacher knows about the world. The authors made them larger with a **temperature**:

$$
q_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}
$$

$$z_i$$ is the teacher's score for answer $$i$$, and $$T$$ is the temperature. $$q_i$$ is the share that the student must copy. Its loss is the usual one, $$-\sum_i q_i \ln s_i$$, where $$s_i$$ is the student's own share at the same temperature. If the true labels are used too, the paper adds their normal loss and multiplies the soft one by $$T^2$$.

With $$T = 1$$ this is the normal softmax. A larger $$T$$ makes the shares more equal, so that the small ones can be seen.

Take scores of 6, 2 and 0. With $$T = 1$$ the shares are 0.980, 0.018 and 0.002. With $$T = 4$$ they are 0.63, 0.23 and 0.14. Now the student can learn that the second answer is nearer to the truth than the third.

> [!PAPER] Hinton, Vinyals and Dean (2015), Distilling the Knowledge in a Neural Network · §3 · page 4
> [![A passage of the distillation paper; the highlighted words say that 3 is a mythical digit that it has never seen, and that the distilled model makes 109 errors of which 14 are on 3s](/img/writings/history/h7-threes.png)](/img/writings/history/h7-threes.png)
>
> **What it says:** for a student that learned from no picture of a 3, "3 is a mythical digit that it has never seen". It missed 133 of the 1,010 test 3s. After one correction it got 98.6% of them right. That correction was chosen on the test set itself, so the number is a best case.
>
> **What it means:**
>
> The student learned what a 3 looks like from the teacher's doubts about other digits. A "2 that is a bit like a 3" teaches something about 3s.

### We tried the missing digit

That result sounds like magic, so we repeated it in small. The student has a hundredth of the teacher's weights. Both read pictures of handwritten digits.

<figure><a href="/img/writings/history/h7_distill-run.png"><img src="/img/writings/history/h7_distill-run.png" alt="Terminal output of h7_distill.py: right answers of the teacher, of a student that learned from labels, of one that learned from the teacher, and of one that never saw a 3" loading="lazy" /></a><figcaption>Real output: the teacher, and the students.</figcaption></figure>

{{FIG:h7_distill|Right answers over all ten digits. Our run, mean of three starts. The green student was never shown a 3, and its bias for the 3 is already raised here.}}

The teacher gets 98.2% of the test digits. Look first at the student that never saw a 3, with all the other pictures. This is in the terminal output; the chart counts all ten digits. At the start it names 36.6% of the 3s. It thinks that a 3 is very rare. 

Then we raise one number, its bias for the 3, until the 3 gets the share that the teacher gives it on the training pictures. Now it names 80.1% of them. It knew the shape of a digit that nobody had shown it.

The other result is less pretty. Our normal student learned no more from the teacher than from the labels: 96.4% against 96.7% with all pictures. In the paper the teacher helped, with larger students and other settings. So a teacher is not a promise; it has to be set up well.

### In the families of today

The same idea now builds whole families of models:

> [!PAPER] Gemini Team, Google (2025), Gemini 2.5 · §2.1 · page 3
> [![A passage of the Gemini 2.5 report: the smaller models in the Gemini 2.5 series, Flash size and below, use distillation; the teacher's next token prediction distribution is approximated with a k-sparse distribution over the vocabulary](/img/writings/history/h-gemini25-distill.png)](/img/writings/history/h-gemini25-distill.png)
>
> **What it says:** the smaller models, "Flash size and below", use distillation. The teacher's next-token shares are stored as "a k-sparse distribution over the vocabulary".
>
> **What it means:**
>
> For each position, only $$k$$ tokens and their shares are kept. The student reads the same text, but at every word it also sees what the teacher thought possible.

Google's open Gemma 3 models learned in this way too: for each token, 256 possible next tokens were drawn by the teacher's shares. For many labs, one job of the largest model is to teach the small ones that people use.

## 2022: write ahead, then check

A model writes one token at a time, and for each token the chip must read all the working weights. Most of its arithmetic units wait. But checking five given tokens takes about as long as writing one, as long as the chip has work units to spare.

In November 2022, Yaniv Leviathan, Matan Kalman and Yossi Matias at Google used that. A small model writes a few tokens ahead. The large model checks them together, keeps the good ones and repairs the first bad one. A team at DeepMind published the same idea soon after. The method is called **speculative decoding**.

{{SK:h7_draft|The large model still decides every word. It only spends less time on the easy ones.}}

In the sketch, "mat" was a guess for the text after "old". Once "old" is replaced, that guess has lost its ground and is thrown away. If all guesses pass, the same check also gives one more word for free.

Play the sketch step by step.

{{SCENE:ds_h7_ahead|A small model writes four words ahead, and the large model checks them in one pass. Two stay, one is repaired, and the last is thrown away. Press "Word by word" to see the same three words with one pass for each.}}

The rule for keeping a guess makes this exact. Say the large model gives a token the share $$p$$ and the small one $$q$$. Keep the guess with probability $$p/q$$, or always if $$p$$ is larger. After a "no", draw from what is left of the large model's shares. That is $$p - q$$ where it is positive, scaled to add up to 1.

An example: $$p = 0.6$$ and $$q = 0.8$$ for the word "yes". It is proposed 80% of the time and kept $$0.6/0.8 = 75\%$$ of those times. That gives $$0.8 \times 0.75 = 0.6$$, just what the large model wanted.

How much does it save? Suppose that each guess is kept with the same probability $$a$$, and the small model writes $$\gamma$$ tokens ahead:

$$
\text{tokens for one check} = \frac{1 - a^{\gamma + 1}}{1 - a}
$$

With $$a = 0.8$$ and $$\gamma = 4$$: $$(1 - 0.8^5)/0.2 = 3.36$$ tokens. The drafts cost time too. If one draft step takes a tenth of a large step, the gain is $$3.36/(1 + 4 \times 0.1) = 2.4$$ times. On a chip that is already full with many users, the check costs more and the gain shrinks. Google measured two to three times more speed on its T5-XXL model.

In 2024, Fabian Gloeckle and colleagues at Meta trained models to predict several tokens at once. DeepSeek-V3 joined the two ideas: it learns to predict one extra token, and uses that guess as the draft. The guess is accepted 85% to 90% of the time. The formula gives 1.85 to 1.90 tokens, and the report says 1.8 times faster. Read more in [speculative decoding](llm-inference-4-speculative-decoding.md) and [multi-token prediction](deepseek-multi-token-prediction-and-the-count.md).

## Fewer bits

The third trick is the plainest: round the weights. A model with 70 billion weights needs 140 GB in 16 bits, 70 GB in 8 and 35 GB in 4. For a long time this was done after training, and some quality was lost. Newer models learn with it. Kimi K3 practised with 4-bit weights during the last stages of its training, so the short form is the real one. [Four-bit weights](deepseek-mhc-and-four-bit-weights.md) shows how DeepSeek does it.

Add the experts and the small caches of the earlier pages, and even a model of a trillion weights can answer quickly. [The inference section](llm-inference-1-prefill-and-decode.md) begins with what happens when you press Enter.

## What labs tell, and what they do not

Everything on these pages comes from papers, reports and model cards. They differ a lot in how much they say. In 2023, OpenAI's report on GPT-4 said that it "contains no further details about the architecture (including model size), hardware, training compute, dataset construction, training method, or similar".

| Question, for the models of 2025 and 2026 | Labs that share their weights | Closed labs |
|---|---|---|
| Design of a layer | Nearly complete | Google: "sparse mixture-of-experts"; others: nothing |
| Number of weights | Exact | Not published |
| Training tokens | Often exact | Not published |
| Training data | Described; the Olmo models also share it | Kinds of data only |
| Chips | Type and number | Google names its TPUs |
| Cost | DeepSeek: chip hours of the final run | Not published |

So when you read a number about a closed model, ask where it comes from. If it is not in the lab's own text, it is a guess, however often it is repeated.

## The whole road

{{SK:h7_whole|Eight stops on a road of more than 200 years. Between each two stops were many people whose names are not on the map.}}

Put the pages of this section side by side, and you see one story.

It starts before computers. In 1805 [Legendre](classical-machine-learning.md) published a way to put a line through dots, with the distance as an error. Every model since then does that: it makes an error small. In 1943, [McCulloch and Pitts](from-neuron-to-opus.md) drew a neuron as logic. In 1986, a way to send the error backwards through many layers became widely known.

For years the networks were too small and the data too few. In 2012, [a deep network learned to see](history-the-story-of-the-cnn.md) on two gaming cards.

Then words became [numbers](history-words-and-attention.md), and attention let them look at each other. In 2017, the Transformer dropped the step-by-step reading and was built around attention. In 2020, the loss fell on straight lines, and size became a plan.

Another road, [learning from reward](reinforcement-learning-history.md), came from animals and games. It joined the first when [people began to teach the models](how-models-are-trained-today.md) what a good answer is. Since 2024, large models also learn from answers that can be checked, and they think before they speak. Both ideas are older; what changed is how much they are used.

{{FIG:old7_12|The steps to a model of today, put together from the reports of Llama 3, DeepSeek-V3, Gemini 2.5 and Olmo 3.}}

Three things come back in every chapter.

**Old ideas wait for their time.** Experts waited 26 years, from 1991 to 2017. The trick for tokens waited 21. What was missing was never only the idea. It was data, or a faster chip, or someone who tried again.

**The limit moves.** First it was computing. Then it was data, then memory, then the cost of every answer. Each solution shows the next problem.

**A good number is not the goal.** A low loss is not ability. A high reward is not a good answer. People keep finding that a measure stops being useful when it becomes the target.

## What is still open

**Will the text run out?** Good human text is limited. Models can learn from text that models wrote, if the human text stays in the mix. How far that goes is not known.

**Why does it work?** The laws of scale were measured first, and only parts of them are explained. The gate in the layer works, and nobody fully knows why. We have built something before we understand it. That is not new: steam engines came before the science of heat.

**Can it learn while it works?** Most models of today stop learning when their training ends. They can keep notes, but their weights stay the same. A child does not work like that.

Research systems do change their weights while they read, such as [one of late 2025](https://arxiv.org/abs/2512.23675). Doing it safely, and for good, is open.

**Is it reasoning?** When he received the Nobel Prize in Physics in 2024, Hinton spoke at the banquet about what these networks do well:

<figure><img src="/img/writings/history/img-h7-hinton.jpg" alt="An elderly man in a dark suit speaks at a wooden lectern of the Royal Swedish Academy of Sciences" loading="lazy" /><figcaption>Geoffrey Hinton at the Nobel lectures in Stockholm, December 2024. Photo: Jay Dixit, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

> "This new form of AI excels at modeling human intuition rather than human reasoning"
>
> Geoffrey Hinton, [Nobel Prize banquet speech](https://www.nobelprize.org/prizes/physics/2024/hinton/speech/), 2024

Two years later, models solve hard problems step by step. Whether that is reasoning as people do it, or very good intuition used many times, is still argued about.

**Who gets the gain, and who keeps control?** In the same speech he said both things. If the gains are shared equally, AI will be "a wonderful advance for all humanity". And we "urgently need research" on how to keep such systems from wanting to take control.

Those questions are not about layers and chips, and no graph on this page answers them.

> [!NOTE] A thought
> After all these pages, what stays with me is how small most of the steps were. A lecture about a poem, a path for a lost planet, a programmer who wanted smaller files. None of them could see where the road was going, and neither can we. But every one of them wrote down clearly what they had tried. That is the part that we can copy.

> [!TAKEAWAYS]
> - Distillation: a small model learns from the full opinion of a large one, not only from the right answer.
> - Speculative decoding: a small model writes ahead, and the large one checks. The text is as good as before.
> - Quantisation: fewer bits for each weight, now often practised during training.
> - Labs with open weights publish most of their design. Numbers about closed models need a source.
> - The history is a chain of limits: computing, data, memory, and the cost of an answer. Why it works so well is still open.

## Check yourself

<details><summary>Why does a student learn more from "2: 90%, 3: 8%, 7: 2%" than from "this is a 2"?</summary>

The shares say how similar the other digits are. That is knowledge about 3 and 7 too, from a picture of a 2.

</details>

<details><summary>A draft model guesses 2 tokens ahead and each guess is right with probability 0.5. How many tokens does one check give on average?</summary>

$$(1 - 0.5^3)/(1 - 0.5) = 0.875/0.5 = 1.75$$.

</details>

<details><summary>Somebody tells you the exact number of weights of a closed model. What do you ask?</summary>

Where the number comes from. If it is not in the lab's own paper or model card, it is a guess or a leak.

</details>

<details><summary>Name two ideas in this section that waited for more than twenty years.</summary>

Mixtures of experts, from 1991 to 2017, and byte-pair encoding, from 1994 to 2015. There are more on the other pages.

</details>

This is the end of the road for now. To walk it again from the first step, go back to [From One Neuron to Opus](from-neuron-to-opus.md). To go deeper, continue with [attention](attention-all-words-at-once.md), [how a model answers](llm-inference-1-prefill-and-decode.md) or [DeepSeek](deepseek-1-every-model-and-what-is-open.md).

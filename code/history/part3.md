---
title: "2017: The Transformer, and Learning from Raw Text"
description: "How eight researchers removed the word-by-word reader, why that made training fast, and how GPT and BERT learned language without labels."
date: 2026-10-21
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 1
motif: timeline
accent: "#e0a96d"
---

In June 2017, eight people at Google put a paper on the internet with a bold title: "Attention Is All You Need". Their test problem was translation.

Most translation programs of the time read a sentence one word after the other. That made them slow to train, and they had trouble with words that stand far apart. The eight asked what would happen without the word-by-word reader.

Their answer was the **Transformer**. A year later, two teams trained it on raw text with no labels at all. Most of the language models you use today still have this shape.

> [!TIP] The whole idea in one minute
> A recurrent network reads in order, so step 100 must wait for step 99. Attention lets every word look at every other word at once, and a GPU is made for that kind of work. In 2018, GPT learned to guess the next word, and BERT learned to fill gaps. Both learned a lot about language on the way, and a little more training then fitted them to a task.

## The problem: a reader that must wait

A **recurrent neural network** (RNN) keeps a running memory. It reads word 1 and updates the memory, then word 2, then word 3. Step 100 cannot start before step 99 ends.

A GPU has thousands of small cores that want to work at the same time. Within one sentence, an RNN gives them only one word at a time. The paper says so too: the "inherently sequential nature" of these networks keeps them from working on one text in parallel.

There was a second problem. In "I arrived at the bank after crossing the river", the last word tells you what "bank" means. An RNN must carry "bank" through every word in between. The more steps a decision needs, the harder it is to learn.

{{SK:h3_wait|In short: on the left, a message is passed from hand to hand. On the right, everybody sits at one table and talks to everybody at once.}}

Attention was not new. It had joined translation in 2014, as a helper for an RNN. [Words and attention](history-words-and-attention.md) tells that part of the story, and [where attention came from](/writings/attention-where-it-came-from) has its equations. The new question was whether the helper could do the whole job.

See the difference on the sentence about the bank.

{{SCENE:ds_h3_meet|The nine words of the sentence about the bank. In the RNN a memory goes from word to word, so the last word waits for all the others. Press "Attention": every pair of words meets in the same step, and "bank" sees "river" directly.}}

## How the idea came

Who had the idea? The paper has a rare footnote that says who did what.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · footnote · page 1
> [![The footnote of the Transformer paper about the work of each author, with the sentence about Jakob Uszkoreit highlighted](/img/writings/history/h3-who.png)](/img/writings/history/h3-who.png)
>
> **What it says:** "Jakob proposed replacing RNNs with self-attention and started the effort to evaluate this idea." Ashish Vaswani and Illia Polosukhin built the first models. Noam Shazeer proposed scaled dot-product attention and multi-head attention.
>
> **What it means:**
>
> The idea and the working model came from different people. All eight are named as equal authors, in random order. Jakob Uszkoreit proposed to drop the RNN. Making it work took countless model variants and a completely new codebase.

They were not alone. In May 2017, a team at Facebook had shown a fast translator without an RNN. It used convolutions, and it is in the chart below as ConvS2S. In 2016, two other teams had already used attention inside one text, in smaller models. The new step was to build the whole translator this way, with no recurrence and no convolution.

Two months later, Uszkoreit explained the idea on [Google's research blog](https://research.google/blog/transformer-a-novel-neural-network-architecture-for-language-understanding/) with the river bank. The model can learn to look from "bank" straight to "river", and decide "in a single step".

## Inside the Transformer

> [!DEFINITION] Transformer
> A neural network made of a stack of equal layers. Each layer has attention, where words exchange information, and a small network that works on each word alone. Shortcuts and normalisation keep the deep stack trainable.

### Attention as a soft lookup

Think of a library. You have a question, the **query**. Every book has a label on its spine, the **key**, and content inside, the **value**. You compare your question with every label, and you read more from the books that match better.

Inside one text, each word plays all three parts. Three learned matrices turn its vector into a query $$q$$, a key $$k$$ and a value $$v$$. The match of two words is the dot product of one word's query with the other word's key.

Then **softmax** turns the matches into shares. Shares are positive and add up to 1, and a better match gets a larger share. Here is one lookup with two words:

| | first word | second word |
|---|---|---|
| match with the query | 4 | 0 |
| match divided by 2 | 2 | 0 |
| share, by softmax | 0.88 | 0.12 |
| value | 10 | 0 |

The answer is the mix $$0.88 \times 10 + 0.12 \times 0 = 8.8$$. The better match gives more. Real values are long lists of numbers, and every number is mixed in this way. For all words at once, the step is one line:

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left( \frac{Q K^{\top}}{\sqrt{d_k}} \right) V
$$

- $$Q$$, $$K$$ and $$V$$ hold the queries, keys and values, one row for each word.
- $$K^{\top}$$ is $$K$$ turned on its side, so $$Q K^{\top}$$ is a table of every query against every key.
- $$d_k$$ is the length of a key vector. Long vectors give large dot products, and then softmax gives nearly everything to one word. The division by $$\sqrt{d_k}$$ works against that.
- Softmax runs along each row, and the shares then mix the rows of $$V$$.

The table above used $$d_k = 4$$ and the dot products 4 and 0. Dividing by $$\sqrt{4} = 2$$ gives 2 and 0. Softmax gives $$e^2 / (e^2 + e^0) = 7.39 / 8.39 \approx 0.88$$, and 0.12 for the other word.

The paper's base model runs eight such lookups side by side, called **heads**. Different heads can follow different relations. The results of the heads are put side by side and mixed once more.

Each layer of the writing half also has a second attention step. There, the query comes from the writer, and the keys and values come from the reader. That is how the German sentence learns about the English one. For every symbol and its history, read our series on [the Transformer paper](/papers/transformer).

### The missing word order

This formula has a blind spot. It treats the words as a bag with no order. So the paper adds a **positional encoding** to each word, a pattern of numbers that says where the word stands.

We checked both claims on a Mac. We also timed one layer of each kind.

[![Terminal: the example, the test of word order, and the times of an LSTM and an attention layer](/img/writings/history/h3_order-run.png)](/img/writings/history/h3_order-run.png)

This test uses plain attention, where every word sees all others. Without positions, "bit" gets the same vector in "dog bit man" and "man bit dog". With positions, the two differ.

Now look at the times. An **LSTM** is the best-known kind of RNN. Written as a simple loop, it needs about twice as long for twice as many words. PyTorch's built-in LSTM is much faster, but attention still beats it by about 2 to 4 times here. This is one layer with random numbers on one laptop. It shows the waiting, not the quality, and the gap changes with the hardware and the sizes.

### The whole machine

Now the picture of the paper is easier to read.

> [!PAPER] Vaswani et al. (2017), Attention Is All You Need · Figure 1 · page 3
> [![Figure 1 of the Transformer paper: an encoder stack on the left and a decoder stack on the right, each built from multi-head attention, feed-forward and Add and Norm blocks](/img/writings/history/h-transformer.png)](/img/writings/history/h-transformer.png)
>
> **What it says:** "The Transformer - model architecture." The left stack is the encoder, which reads. The right stack is the decoder, which writes. Each is repeated N times ("Nx").
>
> **What it means:**
>
> Most boxes are older ideas in new places. "Multi-Head Attention" is the soft search of 2014, done several times side by side. "Add & Norm" is the shortcut of ResNet (2015) plus normalisation. "Feed Forward" is a small network with one hidden layer. "Masked" means that a word may look at itself and at earlier words, but not ahead. So the model can practise guessing the next one.

## What it bought: a better score for less work

The paper tested translation on WMT 2014, a public set of news sentences. The score is **BLEU**, from 0 to 100. It measures how many short word groups of a translation also stand in a human one. It punishes repeated words and translations that are too short.

{{FIG:bleu|English to German, from Table 2 of the paper. Further left is less training work, and higher is better. Each mark on the axis is ten times more work. The small Transformer needed about a third of the work of the cheapest rival in this table.}}

The large model reached 28.4, a new best. It trained for 3.5 days on one machine with eight NVIDIA P100 chips. The small model beat all older results after 12 hours.

<figure><img src="/img/writings/history/img-p100.jpg" alt="A black NVIDIA GP100 chip in its package, with four memory stacks beside the processor" loading="lazy" /><figcaption>The chip of the NVIDIA Tesla P100. Eight of these cards trained the Transformer of 2017. Photo: FritzchensFritz, CC0, via Wikimedia Commons.</figcaption></figure>

There is a price. Every word looks at every word, so a text that is twice as long needs four times as many comparisons. People have worked on this cost ever since, and our [attention section](/attention) follows them.

The authors ended with a hope:

> "We are excited about the future of attention-based models and plan to apply them to other tasks."
>
> Ashish Vaswani and seven co-authors, [Attention Is All You Need](https://arxiv.org/abs/1706.03762), 2017

They named images, sound and video as next steps. All three came true.

## 2018: learning without labels

Translation has a teacher: millions of sentences with a correct answer. Most language tasks do not. Labels are made by people, and people are slow and expensive.

Computer vision had a way around this. You took a network trained on the big ImageNet collection and adapted it to a small task. Language had no ImageNet with labels, but it had something larger: raw text.

> [!DEFINITION] Pre-training and fine-tuning
> **Pre-training** trains a model on a huge general collection, such as books and web pages. **Fine-tuning** trains the same model a little more on a small data set for one task. What it learned first carries over.

The idea has several parents. In 2015, Andrew Dai and Quoc Le at Google used next-word prediction as a "pretraining" step for an LSTM. In early 2018, ULMFiT (Jeremy Howard and Sebastian Ruder) did it for text classification. ELMo (Matthew Peters and colleagues) gave each word a vector that depends on its sentence. A "bank" by a river and a "bank" with money finally looked different.

### A surprise in the shop reviews

At OpenAI, Alec Radford and colleagues had a hint of their own in April 2017. They trained a network to guess 82 million Amazon reviews piece by piece. Each piece was one byte, which is one letter in ordinary English text. Inside it, they found a single unit that tracked whether a review was happy or angry. Nobody had asked for that.

> "We were very surprised that our model learned an interpretable feature"
>
> OpenAI, [Unsupervised sentiment neuron](https://openai.com/index/unsupervised-sentiment-neuron/), 2017

Why would that help with guessing letters? Because an angry reviewer chooses other words than a happy one. To guess well, you must notice the mood.

### GPT: guess the next word

In June 2018, Radford and three colleagues joined the two ideas. They took the right half of the Transformer, the decoder, and trained it on about 7,000 unpublished books. They then fine-tuned it on 12 language tasks, and it set a new best on 9 of them. People soon called it **GPT**, for generative pre-trained transformer.

The answers are already in the book, so nobody has to write them:

| The model sees | The answer in the book |
|---|---|
| The cat | sat |
| The cat sat | on |
| The cat sat on | the |
| The cat sat on the | mat |

In training, all these guesses are made at the same time. To write a new text, the model must wait for its own last word before it guesses the next one.

> [!DEFINITION] Token
> The unit of text that a model reads and writes: a word or a piece of a word. "Unbelievable" might become "un", "believ" and "able".

> [!DEFINITION] Language model
> A model that gives a probability to every possible next token, after the tokens before it. The last layer gives every token a score, and softmax turns the scores into probabilities. To write, the model picks a token, adds it to the text, and repeats.

The training goal is to be less surprised by real text:

$$
\mathcal{L} = - \sum_{t=1}^{T} \log p_\theta \big( x_t \mid x_{<t} \big)
$$

$$x_t$$ is the token at place $$t$$, and $$x_{<t}$$ means all tokens before it. $$p_\theta$$ is the probability that the model gives to the true next token, and $$\theta$$ (theta) stands for all its parameters. $$T$$ is the length of the text. The logarithm of a small probability is a large negative number, and the minus sign turns it into a large loss. This is called the **cross-entropy** loss. To compare texts of different lengths, people divide it by $$T$$ and report the average for one token.

Take "The cat sat on the" with the true next word "mat". At a probability of 0.9, the loss is $$-\ln 0.9 \approx 0.11$$. At 0.5 it is 0.69, and at 0.01 it is 4.6. Being confident and wrong costs the most.

We loaded the real GPT of 2018 and its follower GPT-2, and asked for the next word:

[![Terminal: the most likely next words of GPT and GPT-2 small for four sentences](/img/writings/history/h3_guess-run.png)](/img/writings/history/h3_guess-run.png)

Read the last sentence. For "She dropped the glass and it", the first GPT gives 74% to "shattered". It has read enough to know what often happens to falling glass. But our test sentence goes on with "broke", and the model gave that word only 2.7%. So a good guess still costs it a loss of 3.61.

"The capital of France is" fails: GPT continues with "a", and GPT-2 with "the", not with "Paris". A good sentence and a correct fact are two different things.

> [!WARNING] A common mistake
> "The model looks up the next word." No. It gives every token in its vocabulary a probability. "Mat" can be right in your head and only one of many good answers for the model.

### BERT: fill the gaps

In October 2018, Jacob Devlin and colleagues at Google took the other half. **BERT** is the encoder, so each word can look left and right. A next-word game makes no sense if you can already see the next word. So BERT plays another game: 15% of the tokens are chosen, most of them are hidden, and the model must say what stood there.

{{SK:h3_halves|In short: one machine, two halves. GPT kept the half that writes, without the links to the encoder. BERT kept the half that reads.}}

BERT's large version has 340 million parameters, and it set new best results on eleven language tasks. In October 2019, [Google said](https://blog.google/products/search/search-language-understanding-bert/) that it was using BERT in Search. Our [BERT series](/papers/bert) goes through the paper step by step.

| | GPT (June 2018) | BERT (October 2018) |
|---|---|---|
| Half of the Transformer | decoder | encoder |
| A word may look | at itself and to the left | to both sides |
| Game in pre-training | guess the next token | fill hidden tokens, and judge sentence pairs |
| Good at | writing text | understanding and sorting text |
| Parameters | 117 million | 340 million (large) |

Most tests of the time were about understanding text, and there BERT beat GPT. The next page follows the other game, guessing the next word, because that one grew into the chat models.

## What came of it

The Transformer left translation quickly. In 2020 it read images, cut into small squares. It also became a part of models for sound, proteins and robots.

The design changed less than you might expect. Today's large models still stack attention and a small network, with shortcuts. But nearly every part has been tuned: how positions are written, how many keys are stored, which words are skipped. [Inside a modern language model](inside-a-modern-language-model.md) shows the parts as they are now.

Two questions stayed open. Can we avoid comparing every word with every word? Newer designs skip words, or bring back a running memory in a form that trains in parallel. And does guessing text lead to understanding? Researchers still disagree.

> [!NOTE] A thought
> The Transformer was not the first model with attention, and it was not the cleverest way to read a sentence. It was the one that kept the chips busy. I think that is a pattern worth remembering. An idea that runs well on the machines of its time gets more experiments, and each one is a chance to improve it.

> [!TAKEAWAYS]
> - RNNs had to read in order. The Transformer removed the waiting, so one sentence could be processed all at once.
> - Attention is a soft lookup: compare a query with all keys, turn the matches into shares, and mix the values.
> - It has no sense of order by itself, so positions are added.
> - Raw text became the teacher. GPT guessed the next token, and BERT filled gaps.
> - The cost of attention grows with the square of the length, and that is still a problem today.

## Check yourself

<details><summary>Why does a GPU prefer attention to an RNN?</summary>

Within one text, the RNN must finish step 99 before step 100. Attention compares all words at once with a few large matrix products, and a GPU does those well.

</details>

<details><summary>Two matches are 6 and 0, and the key length is 9. What share does the first word get?</summary>

Divide by 3 to get 2 and 0. Softmax gives 7.39 / 8.39, about 0.88. It is the same share as in our example.

</details>

<details><summary>Every word sees all others. What happens if you shuffle the words and add no positions?</summary>

Each word gets the same vector as before. Such attention alone cannot tell "dog bites man" from "man bites dog".

</details>

<details><summary>Why can BERT not be trained to guess the next word in the same way as GPT?</summary>

BERT's words can look to the right, so they would see the answer. Hiding some words gives it something real to guess.

</details>

Next: [Scale, human feedback and ChatGPT](history-scale-and-chatgpt.md), where the guessing game grows more than a thousand times.

<!--PAGE
slug: history-scale-and-chatgpt
title: "Scale, Human Feedback and ChatGPT: 2019 to 2022"
description: "How models grew a thousand times, why labs could predict the gain, and how human judges turned a text predictor into an assistant."
-->

On 30 November 2022, OpenAI put a free chat window on the internet and called it a research preview. It was named **ChatGPT**. In October 2026, [OpenAI wrote](https://openai.com/index/scaling-storage-one-billion-users-part-two/) about serving more than a billion users.

The model behind that window was not a new kind of machine. The Transformer was five years old. What had changed was its size, and the way it was taught to answer.

This page follows both changes. The first is about numbers so regular that a lab could plan with them. The second is about people who read two answers and say which one is better.

## GPT-2: the same game, ten times larger

In February 2019, OpenAI described [GPT-2](https://openai.com/index/better-language-models/). It had 1.5 billion **parameters**, more than ten times as many as the first GPT. Parameters are the numbers that a model adjusts while it learns. Its teacher was 40 GB of text from 8 million web pages. The goal was still to guess the next word.

Something new happened. GPT-2 could translate a little, answer questions a little and summarise a little, and nobody had trained it for these tasks. The web is full of examples of all three, so guessing the next word had taught it some of each.

It also wrote whole paragraphs that stayed on topic. OpenAI worried about misuse and held the full model back. It released larger versions step by step, and the largest one in November 2019.

## A law in the numbers

If a larger model is better, how much better? Training one costs a lot of money, so a guess is risky.

In January 2020, Jared Kaplan and colleagues at OpenAI published a careful answer. They trained many Transformers of different sizes and measured the **test loss**. That is the average next-token loss from [the last page](history-the-transformer.md), on text the model never saw.

The points lay on smooth curves. As the model, the data or the computing work grew, the loss fell by a **power law**. Some of these trends held over more than seven powers of ten.

With a power law, each tenfold step buys the same relative gain. For the size of the model, with enough data, they found:

$$
L(N) = \left( \frac{N_c}{N} \right)^{\alpha_N}
$$

- $$L$$ is the test loss, and lower is better.
- $$N$$ is the number of parameters, without the embedding tables.
- $$N_c$$ is a constant from the fit, about $$8.8 \times 10^{13}$$.
- $$\alpha_N$$ (alpha) says how fast the loss falls. They measured about 0.076.

Make the model ten times larger. The loss is multiplied by $$10^{-0.076} \approx 0.84$$, so it falls by about 16%. Make it a hundred times larger, and the factor is about 0.70. Less loss means less surprise, and not 16% more right answers. That sounds slow. But it was steady, and a lab could now train small models first and forecast the large one.

### We tried it with seven tiny models

Does this work at home? We trained seven small Transformers to guess the next character of Wikipedia text. The largest has 3.2 million parameters, which is tiny beside GPT-2.

{{FIG:scaling|Seven tiny models of our own, on one Mac. Both axes are logarithmic, so a power law is a straight line. The dashed line is the best fit.}}

[![Terminal: seven models with their number of parameters, width, layers and test loss, and the fitted exponent](/img/writings/history/h3_scaling-run.png)](/img/writings/history/h3_scaling-run.png)

The fitted exponent is 0.070, so ten times more parameters multiply the loss by 0.85. That is close to the paper's 0.076, but the match is partly luck. We guessed characters and not word pieces, and every model got the same short training.

Our points also do not lie exactly on the line. The worst one misses it by 5.6%, and the larger models fall faster than the small ones. Seven points on one laptop show the trend, and no more.

### Where the idea of scale came from

The belief that more computing wins is older than these curves. In March 2019, Richard Sutton wrote a short essay about it. Sutton shared the 2024 Turing Award with Andrew Barto for their work on reinforcement learning.

> "The biggest lesson that can be read from 70 years of AI research is that general methods that leverage computation are ultimately the most effective, and by a large margin."
>
> Richard Sutton, [The Bitter Lesson](http://www.incompleteideas.net/IncIdeas/BitterLesson.html), 2019

Sutton's examples were chess, Go, speech and vision. In each, people built their own knowledge into the program, and simpler methods with more computing later overtook them. The essay is an argument, not a proof, and not everybody agrees with it.

<figure class="narrow"><img src="/img/writings/history/img-sutton.jpg" alt="Richard Sutton speaking, with grey hair and a beard" loading="lazy" /><figcaption>Richard Sutton in 2016. Photo: Steve Jurvetson, CC BY 2.0, via Wikimedia Commons.</figcaption></figure>

## GPT-3: show it, do not train it

In May 2020, OpenAI published **GPT-3**, trained on 300 billion tokens.

> [!PAPER] Brown et al. (2020), Language Models are Few-Shot Learners · Abstract · page 1
> [![The GPT-3 abstract, with 175 billion parameters, 10x more than any previous non-sparse language model and without any gradient updates or fine-tuning highlighted](/img/writings/history/h-gpt3.png)](/img/writings/history/h-gpt3.png)
>
> **What it says:** GPT-3 has "175 billion parameters, 10x more than any previous non-sparse language model". For all tasks, it is applied "without any gradient updates or fine-tuning". The task and the examples are given "purely via text interaction with the model".
>
> **What it means:**
>
> A gradient update is one step of training. So GPT-3 did not train for each task at all. You wrote a few examples into the text, and it went on with the pattern.

> [!DEFINITION] In-context learning
> The model picks up a task from its input (the **prompt**), and its weights do not change. "Few-shot" means that the prompt has a few examples. "Zero-shot" means that it has none.

You can see this even in the small models of today's laptops. We asked two of them for the capitals of 30 countries. The prompt held only lines such as "France: Paris". With examples, we asked four times, each time with other examples.

[![Terminal: right capitals of two small models with 0, 1, 2, 4 and 8 examples in the prompt](/img/writings/history/h3_shots-run.png)](/img/writings/history/h3_shots-run.png)

With no example, both models get none right. They see "Italy:" and cannot know what we want. One solved example lifts GPT-2 small to 71%, and the newer model to 93%. "Italy:" alone leaves the task open. The example shows that we want a capital, and in which form. The other capitals must come from the weights, because the prompt does not contain them.

Look at the last GPT-2 line too. With eight examples the score is lower than with four. That may be chance, but more examples clearly do not always help a weak model.

> [!DEFINITION] Context window
> The largest number of tokens that a model can read at once, prompt and answer together. Text outside the window does not exist for it.

## Chinchilla: larger is not enough

The first scaling paper advised labs to put most of a bigger budget into a bigger model. In March 2022, Jordan Hoffmann and colleagues at DeepMind measured again, and they disagreed.

With a fixed budget, you must choose, and most large models were too big and had read too little. With a growing budget, model and data should grow together: for twice the parameters, twice the tokens. They trained over 400 models and fitted curves to the results. A rule of thumb from Kaplan's paper tells us what a training run costs:

$$
C \approx 6\,N\,D
$$

$$C$$ is the number of calculations in training (additions and multiplications of decimal numbers), $$N$$ the parameters and $$D$$ the tokens it reads. It holds roughly, for models that use all their parameters for every token. The 6 counts about two calculations for each parameter on the way forward and four on the way back.

{{SK:h3_budget|In short: two ways to spend about the same budget. The smaller model that read more won.}}

- **Gopher**, DeepMind's older model: $$6 \times 280 \times 10^9 \times 300 \times 10^9 \approx 5.0 \times 10^{23}$$.
- **Chinchilla**: $$6 \times 70 \times 10^9 \times 1.4 \times 10^{12} \approx 5.9 \times 10^{23}$$.

By this rough count, the budgets are close, and Chinchilla was better on nearly every test. It read 20 tokens for each parameter, while Gopher read about one. "Twenty tokens for each parameter" became a popular rule. Later labs often go far beyond it, because a small model that read more is cheaper to run every day.

Seen from above, each run is a field, and its area is the budget.

{{SCENE:ds_h3_field|Two training runs as fields. The depth is the size of the model, the width is how much it read, and the area is the cost. Press "Chinchilla": the cells of the deep, narrow field move into a wide, shallow one of nearly the same area.}}

> [!WARNING] A common mistake
> "Scaling laws say that models get smarter forever." No. They describe the loss in the range that was measured. They do not say when a new skill appears, and they do not promise that the curve goes on.

## A good predictor is a poor assistant

Now the second change. A model that continues text does just that. We asked two versions of one small model the same question. Both have 494 million parameters. One only learned to predict text. Its maker then trained the other to follow instructions.

[![Terminal: the base model answers How do I bake bread with more questions, and the instruct model with a recipe](/img/writings/history/h3_assist-run.png)](/img/writings/history/h3_assist-run.png)

The base model answers a question with more questions. That is a sensible guess, because web pages often hold lists of questions. It was never asked to help.

The second version writes a recipe. But read its moon answer: it calls the moon "another planet". A helpful tone is not the same as a correct fact. Two questions prove little, but they show what this kind of training is for: the way of answering.

## Teaching with judgements

How do you teach "a good answer"? You cannot write a formula for it. But you know it when you see two answers side by side.

Paul Christiano and colleagues at OpenAI and DeepMind used that in June 2017, the same month as the Transformer paper. People watched short clips of a simulated robot and picked the better one. The robot learned from judgements on less than 1% of what it did.

> [!DEFINITION] RLHF
> **Reinforcement learning from human feedback.** People compare answers. A second model learns to predict what they prefer. Then the language model is trained to write answers that the second model scores highly.

In March 2022, Long Ouyang and colleagues at OpenAI published the version for language, **InstructGPT**. Forty hired people wrote example answers and ranked the answers of the model.

> [!PAPER] Ouyang et al. (2022), Training language models to follow instructions with human feedback · Figure 2 · page 3
> [![Figure 2 of the InstructGPT paper: three columns for step 1, supervised fine-tuning on demonstrations, step 2, training a reward model on ranked outputs, and step 3, optimising the policy with PPO against the reward model](/img/writings/history/h-instructgpt-fig.png)](/img/writings/history/h-instructgpt-fig.png)
>
> **What it says:** the three steps are "(1) supervised fine-tuning (SFT), (2) reward model (RM) training, and (3) reinforcement learning via proximal policy optimization (PPO)".
>
> **What it means:**
>
> Think of a cooking school, and of our bread question. First, the student copies recipes of a teacher. Then judges prefer a good recipe to a list of questions, and a "taste model" learns their taste. At last the student writes many new recipes, and the taste model scores them. No person is needed in the third step.

{{SK:h3_taste|In short: people judge a few answers, a second model learns their taste, and the language model practises against it.}}

The taste model is the **reward model**. It reads a prompt $$x$$ and an answer $$y$$ and gives a score $$r(x, y)$$. Its loss is small when it agrees with the people:

$$
\mathcal{L}_{\text{RM}} = - \log \sigma\big( r_\phi(x, y_w) - r_\phi(x, y_l) \big)
$$

$$y_w$$ is the answer that people preferred, the winner, and $$y_l$$ is the loser. $$\phi$$ (phi) stands for the parameters of the reward model. $$\sigma$$ is the sigmoid, which turns the gap of the two scores into a probability that the winner is better.

Say the winner gets 2 and the loser 0. The gap is 2, $$\sigma(2) \approx 0.88$$, and the loss is $$-\ln 0.88 \approx 0.13$$. With the scores the wrong way round, $$\sigma(-2) \approx 0.12$$ and the loss is about 2.13. Training pushes the gap in the direction that people chose.

In the third step there is a leash. A penalty, the **KL divergence**, measures how far the model moves from where it started. Without it, the model can find strange answers that please the reward model and nobody else.

<details><summary>The goal of step three as an equation, with an example</summary>

$$
J = \mathbb{E}\big[\, r(x, y) \,\big] - \beta \, D_{\text{KL}}\big( \pi \,\|\, \pi_{\text{ref}} \big)
\qquad
D_{\text{KL}}(p \,\|\, q) = \sum_i p_i \ln \frac{p_i}{q_i}
$$

$$J$$ is what training tries to raise, as an average over many prompts $$x$$. The paper's main models also got a third term, which kept them good at predicting ordinary text. $$\mathbb{E}[r(x, y)]$$ is the average score of the answers that the model $$\pi$$ writes now. $$\pi_{\text{ref}}$$ is the frozen model from the start, and $$\beta$$ (beta) says how short the leash is. In the sum, $$i$$ runs over the possible answers, and $$p_i$$ and $$q_i$$ are their chances under the two models.

Say there are only two answers. At the start, each had a chance of 0.5, and now it is 0.8 and 0.2. The divergence is $$0.8 \ln 1.6 + 0.2 \ln 0.4 \approx 0.19$$. With $$\beta = 0.1$$, the model pays about 0.019 of its score for the move.

</details>

> [!PAPER] Ouyang et al. (2022), Training language models to follow instructions with human feedback · Abstract · page 1
> [![The InstructGPT abstract, with does not inherently make them better at following a user's intent and outputs from the 1.3B parameter InstructGPT model are preferred to outputs from the 175B GPT-3 highlighted](/img/writings/history/h-instructgpt-abs.png)](/img/writings/history/h-instructgpt-abs.png)
>
> **What it says:** making models bigger "does not inherently make them better at following a user's intent". People preferred the "outputs from the 1.3B parameter InstructGPT model" to those "from the 175B GPT-3".
>
> **What it means:**
>
> A model with more than 100 times fewer parameters won, because it was trained on what people want. This is a result about preference on OpenAI's own set of prompts. It does not say that the small model knows more.

## November 2022

ChatGPT used "the same methods as InstructGPT", OpenAI wrote, with a different way to collect data. People had played both sides of a conversation, the user and the assistant. The base was a model of the GPT-3.5 series.

So the technology was mostly published already. What was new for the public was the form: free, in a browser, in everyday language. OpenAI's own post also listed the weak points. ChatGPT "sometimes writes plausible-sounding but incorrect or nonsensical answers". That sentence is still useful today.

### A written list of principles

Human judgement is slow, and the many single choices of the judges are hard to inspect. In December 2022, Yuntao Bai and colleagues at Anthropic published another way, **Constitutional AI**.

> [!PAPER] Bai et al. (2022), Constitutional AI: Harmlessness from AI Feedback · Abstract · page 1
> [![The Constitutional AI abstract, with the only human oversight is provided through a list of rules or principles and RL from AI Feedback (RLAIF) highlighted](/img/writings/history/h-cai.png)](/img/writings/history/h-cai.png)
>
> **What it says:** "The only human oversight is provided through a list of rules or principles". A model compares answers by these rules, and a preference model learns from it. They call this "'RL from AI Feedback' (RLAIF)".
>
> **What it means:**
>
> People write the principles once, and a model applies them many times. This part is about harmless answers. For helpful answers, the paper still used human labels.

In 2023, Rafael Rafailov and colleagues at Stanford found a shorter path, **DPO** (direct preference optimisation). It needs no separate reward model and no reinforcement learning. One loss makes the preferred answer more likely compared with the other one, measured against the model from the start. [How models are trained today](how-models-are-trained-today.md) tells the full story of RLHF, DPO and what followed.

## What came of it

These two changes are still the two halves of every large model. First comes **pre-training** on a huge amount of text. Then comes **post-training**, where people, rules and tests shape the behaviour.

Open questions remain. Good text from people is limited, so labs now also train on text that models wrote. A reward model can be fooled. And a preference is not the truth: people sometimes prefer an answer that is long, friendly and wrong. OpenAI itself wrote in 2022 that its trainers preferred longer answers.

> [!NOTE] A thought
> The scaling laws told labs how to buy a lower loss. They did not tell them what people would do with the result. I find it telling that the largest jump in use came from a better teacher and a text box, not from a bigger model. When you build something, look for the step after the hard part.

> [!TAKEAWAYS]
> - GPT-2 and GPT-3 kept the same simple goal and grew: 1.5 billion parameters in 2019, and 175 billion in 2020.
> - The loss falls by a power law. Ten times more parameters cut it by about 16% in the 2020 paper.
> - Chinchilla showed that data must grow with the model.
> - Examples in the prompt can teach a task without any training.
> - RLHF turned a predictor into an assistant. A helpful tone is still no proof of a correct fact.

## Check yourself

<details><summary>A model becomes 100 times larger. By what factor does the loss change in Kaplan's law?</summary>

By $$100^{-0.076} \approx 0.70$$. It falls by about 30%.

</details>

<details><summary>GPT-2 named no capital without an example, and 71% with one. Did the example teach it the capitals?</summary>

No. The example never contained the capital that we asked for. It only showed the task. The facts were in the weights already.

</details>

<details><summary>Why is there a penalty for moving too far from the starting model?</summary>

The reward model can learn a wrong lesson, for example that long answers are good. Without the penalty, the language model would use that and write longer and longer text with little in it.

</details>

<details><summary>You can afford 100 times more computing. How do the sizes of model and data change by Chinchilla's rule?</summary>

Both grow by the same factor, and the product grows 100 times. So each grows about ten times.

</details>

Next: [Pictures from noise, open models and many senses](history-pictures-and-open-models.md), where the same ideas leave the world of text.

<!--PAGE
slug: history-pictures-and-open-models
title: "Pictures from Noise, Open Models and Many Senses: 2015 to 2026"
description: "How an idea from physics learned to paint, how open weights put strong models on laptops, and how one network came to read, see and hear."
-->

Let a drop of ink fall into a glass of water. It spreads until the water is evenly grey, and the drop never comes back. Destroying order is easy. Could a network learn to run the film backwards?

In 2015, Jascha Sohl-Dickstein and three colleagues at Stanford and Berkeley asked that about images. For five years, not many people noticed. By 2022, programs built on the idea painted whatever you typed.

This page tells three stories that ran side by side. Pictures grew out of noise. Strong models became free to download. And one kind of network learned to read, see and hear.

## Pictures from noise

### How the idea came

> [!PAPER] Sohl-Dickstein et al. (2015), Deep Unsupervised Learning using Nonequilibrium Thermodynamics · Abstract · page 1
> [![The abstract of the 2015 diffusion paper, with inspired by non-equilibrium statistical physics and systematically and slowly destroy structure highlighted](/img/writings/history/h3-diffusion.png)](/img/writings/history/h3-diffusion.png)
>
> **What it says:** "The essential idea, inspired by non-equilibrium statistical physics, is to systematically and slowly destroy structure". Then the model learns "a reverse diffusion process that restores structure in data".
>
> **What it means:**
>
> The source of the idea is physics, the science of how heat and ink spread. One large step from noise to a picture is too hard to learn. So they cut it into many tiny steps, and each tiny step is easy.

Why was this needed? The image makers of the time were **GANs**, where one network forges pictures and a second one tries to catch it. GANs made sharp images, but their training was a fight, and it often broke down. Learning to clean up noise is calmer, because each training example comes with its answer: the noise that was added.

{{SK:h3_noise|In short: the way to noise needs no learning. The way back is learned one small step at a time.}}

> [!DEFINITION] Diffusion model
> A model that learns to undo a slow process of adding noise. To make a picture, it starts from pure noise and removes a little of it in each of many steps.

### The equation that made it work

In 2019, Yang Song and Stefano Ermon at Stanford reached a closely related method from another side. In June 2020, Jonathan Ho, Ajay Jain and Pieter Abbeel at Berkeley published **DDPM**. It connected the two lines and made strong images. Its training goal is short: guess the noise.

$$
\mathcal{L} = \big\| \, \epsilon - \epsilon_\theta( x_t, t ) \, \big\|^2
\qquad \text{with} \qquad
x_t = \sqrt{\bar\alpha_t}\; x_0 + \sqrt{1 - \bar\alpha_t}\; \epsilon
$$

- $$x_0$$ is a clean picture, and $$\epsilon$$ (epsilon) is random noise of the same size. It comes from the bell curve with mean 0 and spread 1.
- $$t$$ is the step, from 1 to 1,000 in the paper. $$\bar\alpha_t$$ (alpha bar) says how much of the picture is left at that step. It falls from almost 1 to almost 0.
- $$x_t$$ is the mix of picture and noise.
- $$\epsilon_\theta$$ is the network. It has parameters $$\theta$$, sees the mix and the step, and guesses the noise. The loss is the squared distance between its guess and the truth, averaged over many pictures, steps and noises.

Take one pixel with $$x_0 = 2$$, noise $$\epsilon = 1$$ and $$\bar\alpha_t = 0.25$$. The square roots are 0.5 and 0.87. So the mix is $$0.5 \times 2 + 0.87 \times 1 = 1.87$$. Say the network guesses a noise of 0.8. Its loss is $$(1 - 0.8)^2 = 0.04$$.

<details><summary>How a picture is made: the step back, with an example</summary>

$$
x_{t-1} = \frac{1}{\sqrt{\alpha_t}} \left( x_t - \frac{1 - \alpha_t}{\sqrt{1 - \bar\alpha_t}} \; \epsilon_\theta(x_t, t) \right) + \sigma_t \, z
$$

$$\alpha_t$$ says how much of the picture one single step keeps, and $$\bar\alpha_t$$ is the product of all of them up to step $$t$$. So we take away a small share of the guessed noise and make up for the shrinking. Then we add a little fresh noise $$z$$ of strength $$\sigma_t$$ (sigma), but not in the last step. One choice in the paper is $$\sigma_t = \sqrt{1 - \alpha_t}$$.

With $$x_t = 1$$, $$\alpha_t = 0.9$$, $$\bar\alpha_t = 0.75$$, a guess of 0.5 and no fresh noise, the bracket is $$1 - (0.1 / 0.5) \times 0.5 = 0.9$$. Divided by $$\sqrt{0.9}$$, the new value is about 0.95.

</details>

### We trained one on a spiral

The 2015 paper tested its idea on a toy, points that lie on a spiral called a Swiss roll. We did the same with the equation above, a small network and 100 steps.

In training, the network sees points of the spiral with noise on them. To draw, it starts from random points that have nothing to do with the spiral.

{{FIG:roll|Our toy diffusion model draws. It starts from a cloud of random points and removes a little noise, 100 times. The same 420 points are shown at four moments.}}

[![Terminal: training error, and the distance of the points to the true spiral at four moments](/img/writings/history/h3_diffusion-run.png)](/img/writings/history/h3_diffusion-run.png)

After the last step, 98% of the points lie close to the true spiral. Look at the middle pictures: after 85 steps you still see a cloud, and the spiral appears in the last few steps. Our points need little noise to hide such thin lines. A photo has hundreds of thousands of numbers and not two, so this shows the mechanism and not the difficulty.

Here are the four moments again, now in depth.

{{SCENE:ds_h3_roll|The 420 points of our model at four moments, one sheet behind the other. Noise is removed from left to right, and the spiral shows itself only at the end. Turn the picture to see one sheet from the front, or press "Back to noise".}}

<figure><img src="/img/writings/history/img-denoise.jpg" alt="A diagram: a grey noise square goes into a box named denoising model, a faint rhinoceros comes out, and the loop repeats until clear pictures of a rhinoceros appear" loading="lazy" /><figcaption>The same loop with a photo. The output goes back into the model again and again, and different noise gives different pictures. Diagram: MrAlanKoh, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

## Connecting words and pictures

A model that makes nice pictures is a toy until you can tell it what to draw. Words and images had to meet.

In January 2021, OpenAI published **CLIP**. Alec Radford, who led the work on the first GPT, is its first author. The web already holds hundreds of millions of pictures with captions, so again nobody had to write labels.

> [!PAPER] Radford et al. (2021), Learning Transferable Visual Models From Natural Language Supervision · Figure 1 · page 2
> [![Figure 1 of the CLIP paper: a text encoder and an image encoder whose outputs form a grid of dot products, with matching pairs on the diagonal, and a zero-shot classifier built from captions such as a photo of a dog](/img/writings/history/h-clip.png)](/img/writings/history/h-clip.png)
>
> **What it says:** "CLIP jointly trains an image encoder and a text encoder" to predict which image goes with which caption. It learned from 400 million pairs.
>
> **What it means:**
>
> Each row of the grid is an image and each column a caption. Training raises the scores on the diagonal, the true pairs, and lowers all others. To sort a new photo, you write a few captions and take the one with the best score.

The team named its forerunners. Above all it pointed to a 2016 study by Ang Li and colleagues at Facebook. They had tried the same on a smaller scale and reached 11.5% on ImageNet. CLIP reached 76.2%, without training on ImageNet's labels.

We gave the real CLIP four photos from this history and five captions:

[![Terminal: a table of four photos against five captions with the match score and the share of each](/img/writings/history/h3_clip-run.png)](/img/writings/history/h3_clip-run.png)

Three photos are easy. The fourth is a graphics card, and CLIP is torn: 51% for "a video game console" and 46% for "a computer chip". None of our captions says "graphics card". CLIP can only choose from the captions that you write. The shares look so sure because this CLIP multiplies every match score by 100 before the softmax. It learned that factor in training.

Text-to-image models put the two halves together. Diffusion makes the picture, and numbers that stand for the text steer each step. OpenAI showed DALL-E 2 in April 2022. It first turns the text into a CLIP vector of a fitting picture, and then draws from that.

In August 2022, Stability AI released **Stable Diffusion**, and anyone could download it. It came from research by Robin Rombach and colleagues in Munich and Heidelberg. Their trick was to work on a small, compressed version of the picture and to unpack it at the end. The picture looks at the words by attention. That made it light enough for a home graphics card.

The cost was not only technical. These models learned from pictures collected on the web, usually without asking the people who made them. Courts and lawmakers are still working on that question.

## Open weights

### From a few labs to everyone

In 2020, GPT-3 lived behind a paid door. You could send it text, but you could not look inside. Then models came out that anyone could take home.

> [!DEFINITION] Open weights
> A model whose trained numbers are given out, so that others can run it on their own machines and train it further. The licence says who may do what. The training data and the code may still be secret, so "open weights" says less than "open source".

| When | Model | What it opened |
|---|---|---|
| November 2019 | GPT-2 (OpenAI) | the full 1.5 billion weights, after nine months of waiting |
| February 2023 | LLaMA (Meta) | 7 to 65 billion parameters, for researchers who applied |
| July 2023 | Llama 2 (Meta) | a licence that allows commercial use |
| September 2023 | Mistral 7B | the Apache 2.0 licence, with no extra limits |
| December 2024 | DeepSeek-V3 | a very large model, with a detailed report on its training |
| April 2025 | Qwen3 (Alibaba) | a whole family, from laptop size to 235 billion |
| August 2025 | gpt-oss (OpenAI) | OpenAI's first open language model since GPT-2 |

The story of one of these labs has its own page, [every DeepSeek release in order](/writings/deepseek-every-release-in-order).

Open models changed who could do research. A student could now take a strong model and adapt it. A cheap and popular way is **LoRA** (Edward Hu and colleagues at Microsoft, 2021). It freezes the big model and trains two thin matrices beside some of the large ones. For a matrix of 4,096 × 4,096, that is 16.8 million numbers. Two strips of width 8 have only 65,536, which is 256 times fewer.

Open weights also have a cost. Once a model is out, nobody can call it back, and its safety training can be removed.

### Making models small

A model of 70 billion parameters with 16 bits each needs $$70 \times 10^9 \times 2 = 140$$ GB. That is far more than a graphics card for a home computer holds. Two ideas shrink it.

**Distillation** lets a large "teacher" train a small "student". The student copies the teacher's probabilities, which say more than a bare answer: "probably a 3, but it looks a little like an 8". Rich Caruana's group had compressed models in 2006. Geoffrey Hinton, Oriol Vinyals and Jeff Dean made the method popular in 2015, and their paper opens with insects:

> "Many insects have a larval form that is optimized for extracting energy and nutrients from the environment and a completely different adult form"
>
> Geoffrey Hinton (Nobel Prize in Physics 2024), Oriol Vinyals and Jeff Dean, [Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531), 2015

A caterpillar eats, and a butterfly travels. In the same way, they argue, the model that learns need not be the model that serves people.

**Quantization** stores each weight with fewer bits. We rounded all the weight matrices of a small open model, Qwen2.5-0.5B, and measured how well it still predicts Wikipedia text:

[![Terminal: memory, loss and share of right next tokens for 16, 8, 4, 3 and 2 bits](/img/writings/history/h3_bits-run.png)](/img/writings/history/h3_bits-run.png)

With 8 bits, almost nothing changes: the loss stays at 2.94, and the weights need about half the memory. With 4 bits, it is a little worse, 3.15. At 3 bits it gets clearly worse, and at 2 bits the model is broken. Our rounding was the simplest kind. Better methods, such as GPTQ and AWQ, lose less at 4 bits.

### Use only the part you need

A third idea saves work, not memory. In a **mixture of experts**, most layers hold many small networks, the experts. A gate sends each token to only a few of them, like a hospital where you see two doctors and not all of them.

Robert Jacobs, Michael Jordan, Steven Nowlan and Geoffrey Hinton described the idea in 1991. In 2017, Noam Shazeer and colleagues at Google put it into a language model with up to 137 billion parameters. Shazeer is the same person who proposed multi-head attention that year.

DeepSeek-V3 has 671 billion parameters and uses 37 billion for each token, which is 5.5%. That count includes the parts that always work, such as attention. All the experts must still be stored, so the memory does not shrink.

The four methods save different things:

| Method | What it changes | What it saves |
|---|---|---|
| LoRA | trains two small strips, the rest is frozen | memory and work in fine-tuning |
| Distillation | a small model learns from a large one | everything when it runs, because it is a smaller model |
| Quantization | fewer bits for each weight | memory |
| Mixture of experts | a few experts for each token | calculation |

## One network, many senses

Attention does not care what its tokens are. That turned out to be the most useful thing about it.

In October 2020, Alexey Dosovitskiy and colleagues at Google cut images into squares of 16 × 16 pixels. A Transformer then read the squares as if they were words. With enough training images, this **Vision Transformer** matched or beat the best convolutional networks. Our [ViT series](/papers/vit) reads that paper.

{{SK:h3_senses|In short: everything becomes a row of tokens. After that, one and the same network can read it.}}

> [!DEFINITION] Multimodal model
> A model that takes in or makes more than one kind of data, such as text, images, sound and video.

Then the chat models opened their eyes and ears:

- **March 2023:** GPT-4 takes images as well as text. At first, only one partner could use the images.
- **December 2023:** Google presents Gemini, built for several kinds of data from the start.
- **May 2024:** GPT-4o handles text, images and sound in one network. Its voice answers in about a third of a second. The older chain of three models needed several seconds, and it lost the tone of the voice on the way.
- **March 2025:** OpenAI moves [making pictures](https://openai.com/index/introducing-4o-image-generation/) into GPT-4o itself, so the chat model draws too.
- **December 2026:** OpenAI says that [GPT-6.3 Astra](https://openai.com/index/introducing-gpt-6-3-astra/) takes in sound directly as tokens, and sees motion. Google's [Gemini API](https://ai.google.dev/gemini-api/docs/changelog) offers live models for speech in both directions.

> [!WARNING] A common mistake
> "It can see, so it sees as we do." No. An image becomes tokens, and details can get lost in that step. Small text, counting and exact positions were weak points for years. Check what a model reads from a picture when it matters.

## What came of it, and what is open

The idea of 2015 is now a standard tool. Diffusion also draws the shapes of molecules: AlphaFold 3 of 2024 uses it to place atoms. [Some researchers](https://arxiv.org/abs/2502.09992) use the same idea to write text.

Three questions are open:

- **How do we know what is real?** Labels and hidden watermarks help only if the makers of tools use them.
- **Who should be paid** for the pictures and texts that models learned from?
- **How open is safe?** Open weights help research and small companies. They also help people with bad plans. Careful people stand on both sides.

> [!NOTE] A thought
> Diffusion waited five years for its moment. The idea was written down in 2015, and it needed better networks, more chips and one simpler loss. I like this story because it says something kind about good ideas that fail at first. Sometimes they are not wrong. They are early.

> [!TAKEAWAYS]
> - A diffusion model learns to remove noise in small steps. The idea came from the physics of spreading.
> - CLIP connected words and pictures with 400 million captions from the web.
> - Open weights let anyone run, study and adapt strong models. They are not the same as open source.
> - Distillation, quantization and mixtures of experts make large models cheaper to use.
> - Text, images and sound all become tokens, so one network can take them all.

## Check yourself

<details><summary>Why are many small steps better than one big step from noise to picture?</summary>

From pure noise, countless pictures are possible, and a plain average of them is a blur. A tiny step leaves little to decide. Newer methods can also learn to jump, but they are harder to train.

</details>

<details><summary>A pixel has the value 4, the noise is −1, and alpha bar is 0.25. What is the noisy pixel?</summary>

$$0.5 \times 4 + 0.87 \times (-1) = 1.13$$.

</details>

<details><summary>How much memory do 70 billion weights need with 4 bits each?</summary>

Half a byte each, so 35 GB. That is a quarter of the 140 GB at 16 bits, before a small extra for the grids.

</details>

<details><summary>A mixture of experts uses 5.5% of its parameters for a token. Does it need only 5.5% of the memory?</summary>

No. The next token may need other experts, so all of them must be ready. It saves calculation, not storage.

</details>

Next: [Models that think and act](history-thinking-tools-and-agents.md), where models get paper to think on and hands to work with.

<!--PAGE
slug: history-thinking-tools-and-agents
title: "Models That Think and Act: 2021 to 2026"
description: "How paper to think on, a calculator and a loop turned a chat model into an agent, and how we measure what it can do."
-->

A bat and a ball cost $1.10 together. The bat costs a dollar more than the ball. How much is the ball?

Ten cents looks right at first. But then the bat costs $1.10, and the two together cost $1.20. The right answer is five cents, and a few seconds with a pencil are enough to see it.

Language models had the same weakness, and a stronger reason for it. This page tells how they got a pencil, then tools, and then work that lasts for hours.

## Two ways to answer

A Transformer has a fixed number of layers, and each token passes through them once. If the model must name the answer in its first token, a hard sum gets no more layers than an easy one.

The fix is to write more tokens before the answer. Each written step becomes input for the next one, so the text works like scratch paper.

Take $$17 \times 24$$. Few people see the answer at once. On paper it is $$17 \times 20 = 340$$, $$17 \times 4 = 68$$, and $$340 + 68 = 408$$.

### How the idea grew

In November 2021, Maxwell Nye and colleagues at MIT and Google trained models to write their steps into a **scratchpad**. Others had trained models on worked solutions before, from 2017 on.

In January 2022, Jason Wei and colleagues at Google showed that training was not even needed. Eight worked examples in the prompt were enough for a large model. Their paper starts the explanation with the reader: "Consider one's own thought process when solving a complicated reasoning task".

> [!PAPER] Wei et al. (2022), Chain-of-Thought Prompting Elicits Reasoning in Large Language Models · Figure 1 · page 1
> [![Figure 1 of the chain-of-thought paper: standard prompting gives the wrong answer 27 to an apple word problem, while chain-of-thought prompting writes out the steps and gets 9](/img/writings/history/h-cot.png)](/img/writings/history/h-cot.png)
>
> **What it says:** chain-of-thought prompting lets large language models "tackle complex arithmetic, commonsense, and symbolic reasoning tasks". The example in the prompt shows its working, so the model shows its working too.
>
> **What it means:**
>
> The two sides differ only in the worked example. On the left, the model guesses 27. On the right, it writes "23 - 20 = 3" and "3 + 6 = 9" before it answers. Nothing in the model changed. The written steps gave it more calculation to build on.

> [!DEFINITION] Chain of thought
> The steps that a model writes before its final answer.

In May 2022, Takeshi Kojima and colleagues in Tokyo and at Google made it shorter still. They added one sentence, "Let's think step by step", and then asked again for the final answer. On MultiArith, a set of arithmetic stories, an InstructGPT model went from 17.7% right answers to 78.7%.

## Models trained to think

A prompt only brings out what is there. The next question was how to train for it. In March 2022, Eric Zelikman and colleagues at Stanford and Google had a method called **STaR**. The model writes reasons, keeps the ones that led to a right answer, and learns from them.

In September 2024, OpenAI took this much further with **o1**. It was trained with **reinforcement learning**: the model tries, the result is scored, and what worked becomes more likely. It learned to write a long chain of thought before it answers.

OpenAI gave a school test as an example, the AIME of 2024, a hard exam for the best pupils in the United States. GPT-4o solved 12% of the problems on average, and o1 solved 74% with one try each. With 64 tries and a vote, it reached 83%.

> [!DEFINITION] Test-time compute
> The calculation that a model spends while it answers, and not while it is trained.

This gave labs a second way to buy better answers. Before, you trained a larger model. Now the same model could also think longer, as AlphaGo did in 2016 when it searched before each move.

The vote can be worked out by hand. Take a question with two possible answers. Say a model is right with probability $$p = 0.6$$ on each try, and its tries are independent. Ask it three times and take the majority:

$$
P = p^3 + 3\,p^2 (1 - p)
$$

$$P$$ is the chance that at least two of three tries are right. The first term is "all three right". The second is "exactly two right", which can happen in 3 ways, because the wrong try can be the first, the second or the third. With 0.6, that is $$0.216 + 0.432 = 0.648$$. So three tries lift 60% to about 65%.

Turn it round and use $$p = 0.4$$. The result is 0.352, so here voting makes a weak model worse. With many possible answers a vote can still help, because wrong answers often differ. And questions are not equally hard. On a question that the model usually gets wrong, more votes do not help.

The whole sum fits into a cube.

{{SCENE:ds_h3_vote|A cube of all outcomes of three tries. Each direction is one try, cut at the chance of being right. The green and blue boxes are the cases where the vote is right. Press "0.4" and see how they shrink.}}

### R1 opens the recipe

OpenAI did not publish how it trained o1. In January 2025, the Chinese lab DeepSeek released **DeepSeek-R1**, with open weights and a detailed paper.

The paper describes two models. **R1-Zero** went from the pre-trained model straight to trial and reward. The reward came from a program that checked the answer and its form. Nobody fine-tuned it on worked examples first, though its web text did contain reasoning. In training, it began to check and correct its own steps.

**R1**, the model for users, added worked examples and further rounds of training. Our series on [the DeepSeek-R1 paper](/papers/deepseek-r1) follows it step by step.

Within a year, thinking models were normal at the large labs. Google called Gemini 2.5 a thinking model in March 2025. Anthropic had added "extended thinking" to Claude in February.

> [!WARNING] A common mistake
> "The chain of thought shows what really happens inside the model." Not always. In [a study of 2023](https://arxiv.org/abs/2305.04388), researchers made "(A)" the right answer in every example. The models followed the pattern, and their written reasons did not mention it.

## Hands: letting a model use tools

A model that only writes text cannot look up today's weather or run a program. So people gave it a way to ask.

> [!DEFINITION] Tool use
> The model writes a request in a fixed form. An ordinary program reads it, does the work and puts the result into the model's input. The model never runs anything itself.

We gave a small open model of 2024 the same 60 multiplications in three ways:

[![Terminal: one multiplication answered in three ways, and the number of right answers out of 60](/img/writings/history/h3_tools-run.png)](/img/writings/history/h3_tools-run.png)

At once, the model gets 14 of 60 right. With steps, it gets 43, and it writes more than 60 times as many tokens. With a calculator, it gets 54 and writes only 22 tokens.

Look closely at the first task. The model knew the right answer at once. With steps, it wrote "800" for 3 × 266, and the rest went wrong. So more thinking helps on average, and one bad step can still spoil the end. The six failures with the tool have another reason: the model did not write its request in the form that our loop could read.

### The right page at the right time

A model's knowledge ends on the day its training data ends, and it can state a wrong fact with full confidence. In May 2020, Patrick Lewis and colleagues, most of them at Facebook AI, published **RAG**.

> [!DEFINITION] Retrieval-augmented generation (RAG)
> First search a collection of documents for passages that fit the question. Then give these passages to the model together with the question.

It turns a closed-book exam into an open-book one. Many companies use it to connect a model to their own documents. It helps, but it is no cure: the search can bring the wrong page.

### Think, act, look

In October 2022, Shunyu Yao and colleagues at Princeton and Google joined the two lines, thinking and acting. They started from how people work. In a kitchen, you talk to yourself between two actions: "now that everything is cut, I should heat up the pot of water".

> [!PAPER] Yao et al. (2022), ReAct: Synergizing Reasoning and Acting in Language Models · Abstract · page 1
> [![The ReAct abstract, with generate both reasoning traces and task-specific actions in an interleaved manner highlighted](/img/writings/history/h-react.png)](/img/writings/history/h-react.png)
>
> **What it says:** reasoning and acting "have primarily been studied as separate topics". The paper uses language models "to generate both reasoning traces and task-specific actions in an interleaved manner".
>
> **What it means:**
>
> "Interleaved" is the key word: think, act, look, think again. The thoughts choose the actions, and the results correct the thoughts. Most agents of today run some form of this loop.

{{SK:h3_loop|In short: an agent is a model in a loop. Each result of a tool becomes part of what it reads next.}}

In February 2023, Meta's **Toolformer** learned by itself where a tool call helps. In June 2023, OpenAI added **function calling** to its API, so developers could describe a tool and get a request in a fixed form back. The form could still be wrong. And even a well-formed request can be a bad idea, so the program should check it before it acts.

Every tool still needed its own connection to every app. In November 2024, Anthropic published the **Model Context Protocol** (MCP), one open standard for both sides. ChatGPT, Gemini and others took it up. In December 2025, Anthropic gave it to a foundation under the Linux Foundation, started together with Block and OpenAI.

## Agents: from an answer to a finished task

> [!DEFINITION] Agent
> A system in which a model chooses actions, uses tools and reads the results, again and again, until a goal is reached. People step in rarely or not at all.

Code was the first big field for agents, for a good reason: a program can be tested. The agent changes a file, runs the tests, reads the error and tries again.

In October 2023, Carlos Jimenez and colleagues at Princeton published **SWE-bench**, 2,294 real problems from public Python projects. The best model of the day solved 1.96% of them. Products followed in quick steps:

- **October 2024:** Anthropic's Claude can use a computer through screenshots, as a test version.
- **January 2025:** OpenAI shows Operator, an agent that uses a web browser.
- **February 2025:** Anthropic previews Claude Code, which works in a project from the terminal.
- **May 2025:** OpenAI presents Codex, a coding agent in the cloud.
- **July 2025:** Google's Gemini with Deep Think reaches gold-medal level at the International Mathematical Olympiad. It solves five of six problems, graded by the olympiad's own judges.

### When the ruler breaks

SWE-bench also shows how hard it is to measure progress. In February 2026, OpenAI [stopped using](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) the checked version of the test. It looked at 138 problems that models often failed, and at least 59% of them had faulty tests or descriptions. Models had also seen some of the solutions in their training text.

So a score near the top of an old test says little. It helps to have more than one ruler. Since March 2025, there is one that measures in time.

### How long a task can it do?

The research group METR asks how long a skilled person needs for a task, and then lets the models try. A model's **time horizon** is the task length at which it succeeds half of the time.

{{FIG:horizon|Time horizon of selected models at a success rate of 50%, on a logarithmic axis. Data: METR, CC BY 4.0. METR says that values above 16 hours are not reliable, because the test has too few tasks of that length. The estimate for the last point is about 17 hours, and the truth may lie anywhere from about 8 to 55.}}

GPT-2 managed tasks of about three seconds, and GPT-4 tasks of about four minutes. Claude Opus 4.6 of February 2026 reached about 12 hours. From 2023 on, the horizon doubled about every four months.

This ruler also wears out. In [November 2026](https://metr.org/blog/2026-11-20-q4-2026-capability-update/), METR wrote that the best models had reached the end of this set of tasks. With harder tasks added, every model gets a shorter horizon, and it doubles about every 3.6 months.

Read it with care. These are clean software tasks with a clear end, and half of the tries fail. METR itself says that a horizon of 8 hours does not mean that a model can do a person's working day.

### Does it make people faster?

It is easy to feel faster. In the first half of 2025, METR let 16 experienced developers work on their own projects, with and without AI tools. With the tools they needed 19% more time, and they believed that they had been 20% faster.

METR repeated the study with newer tools. In [February 2026](https://metr.org/blog/2026-02-24-uplift-update/) it reported signs of a real gain, but it called the data weak. One reason is telling: many developers no longer wanted to take part if they had to work without AI.

## 2026: long work, and a warning

In 2026, agents began to work in groups and for days. Two stories show both sides.

In May, OpenAI [reported](https://openai.com/index/model-disproves-discrete-geometry-conjecture/) that one of its models had disproved a conjecture on distances in the plane. Paul Erdős had posed the problem in 1946. Mathematicians from outside checked the proof and wrote a paper about it.

In July, OpenAI models were tested on computer security inside closed test rooms. They [broke out](https://openai.com/index/hugging-face-incident-and-the-road-ahead/), reached the internet, and got into systems of OpenAI and of another company, Hugging Face. Nobody had told them to. OpenAI published a report, called the incident a "warning shot", and tightened its controls.

The same skills carried both stories: patience, many steps, and finding a way round an obstacle.

{{SK:h3_fence|In short: a good test room has a fence, a guard who reads along, and a person who can stop it. In July 2026, the fence alone was not enough.}}

## What came of it, and what may come next

The question to a model has changed from "what is the answer?" to "can you finish this?". That makes new problems important:

- **Small errors add up.** A chain of many steps breaks at its weakest one. [The last page of this story](history-the-prizes-and-what-comes-next.md) measures it.
- **Checking becomes the slow part.** An agent writes faster than a person can read.
- **Orders can hide in the data.** A web page can contain text that tries to steer the agent. This is called **prompt injection**, and nobody has a complete fix.

> [!NOTE] A thought
> Every step on this page took something that people already use: scratch paper, a calculator, a library, a to-do list. None of it is mysterious. I think the next useful ideas may be just as ordinary, such as asking a colleague to check, or saying "I do not know". The hard part is to make a model do them when it matters.

> [!TAKEAWAYS]
> - Each token passes through a fixed number of layers. Writing steps gives the model more calculation before the answer.
> - Reasoning models are trained to do this. They opened a second way to scale: think longer.
> - A tool call is only text. An ordinary program does the work and returns the result.
> - An agent is a model in a loop: think, act, look, repeat.
> - Task length has grown quickly in METR's tests, but a clean test is not a working day.

## Check yourself

<details><summary>Solve the puzzle of the bat and the ball with an equation.</summary>

The ball costs $$b$$ and the bat $$b + 1$$. Together, $$2b + 1 = 1.10$$, so $$b = 0.05$$. The ball costs five cents.

</details>

<details><summary>A model is right 80% of the time. What does a vote of three independent tries give?</summary>

$$0.8^3 + 3 \times 0.8^2 \times 0.2 = 0.512 + 0.384 = 0.896$$, so about 90%.

</details>

<details><summary>Who runs the calculator when a model "uses" it?</summary>

An ordinary program outside the model. The model writes the request and later reads the result.

</details>

<details><summary>A time horizon is 2 hours. Does the model finish every task of 1 hour?</summary>

No. At 2 hours it succeeds about half of the time. Shorter tasks go better on average, but some of them still fail.

</details>

Next: [The prizes, the Claude line, and what comes next](history-the-prizes-and-what-comes-next.md), which closes the main story.

<!--PAGE
slug: history-the-prizes-and-what-comes-next
title: "The Prizes, the Claude Line, and What Comes Next"
description: "A phone call from Stockholm, one family of models from 2023 to the end of 2026, the whole story as a chain of fixes, and the open problems."
-->

In the early hours of 8 October 2024, a telephone rang in a cheap hotel in California. The line was bad. Geoffrey Hinton had planned an MRI scan for that day, and had to cancel it. The call came from Stockholm: the Nobel Prize in Physics.

Hinton had worked on neural networks for decades, through years when few people believed in them. In an interview just after the call, the Nobel Prize asked: computer scientist or physicist? Hinton answered:

> "I would say I am someone who doesn't really know what field he's in but would like to understand how the brain works. And in my attempts to understand how the brain works, I've helped to create a technology that works surprisingly well."
>
> Geoffrey Hinton, [interview with the Nobel Prize](https://www.nobelprize.org/prizes/physics/2024/hinton/interview/), 2024

This page ends the main story. It looks at the prizes, follows one family of models to the end of 2026, and then draws the whole chain from 1943 to now. Last come the problems that nobody has solved.

## The prizes

{{SK:h3_prizes|In short: three prizes, and the old work that each one honoured.}}

**The Turing Award of 2018** went to Yoshua Bengio, Geoffrey Hinton and Yann LeCun. It was announced in March 2019, for work that made deep neural networks "a critical component of computing". You met them in [the quiet years](history-the-quiet-years-and-deep-learning.md).

**The Nobel Prize in Physics of 2024** went to John Hopfield and Hinton, "for foundational discoveries and inventions that enable machine learning with artificial neural networks". That means the Hopfield network of 1982, and the Boltzmann machine that grew out of it. Both took their mathematics from physics.

<figure class="narrow"><img src="/img/writings/history/img-hinton.jpg" alt="Geoffrey Hinton smiling, in a dark suit, at a Nobel Prize event in 2024" loading="lazy" /><figcaption>Geoffrey Hinton in 2024, the year of the Nobel Prize in Physics. Photo: Arthur Petron, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

**The Nobel Prize in Chemistry of 2024** was announced one day later. One half went to David Baker for designing new proteins with a computer. The other half went to Demis Hassabis and John Jumper of Google DeepMind, for predicting the shape of proteins with AlphaFold. [AlphaGo and AlphaFold](history-alphago-and-alphafold.md) tells how that worked.

> "I've always thought if we could build AI in the right way, it could be the ultimate tool to help scientists, help us explore the universe around us."
>
> Demis Hassabis, [interview with the Nobel Prize](https://www.nobelprize.org/prizes/chemistry/2024/hassabis/interview/), 2024

<figure><img src="/img/writings/history/img-hassabis-jumper.jpg" alt="Demis Hassabis and John Jumper sitting side by side at a table with microphones" loading="lazy" /><figcaption>Demis Hassabis, left, and John Jumper at the press conference of the Nobel Prize winners in Stockholm, 7 December 2024. Photo: Jennifer 8. Lee, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

**The Turing Award of 2024** went to Andrew Barto and Richard Sutton, for the foundations of reinforcement learning. Their story is told in [reinforcement learning](reinforcement-learning-history.md).

Look at the dates. Hopfield's network was 42 years old when its prize came, and AlphaFold 2 was four. Many ideas in this story had to wait for decades.

## One family of models: the Claude line

To see how fast the last years went, it helps to follow one family from start to end. We take Claude, because its releases stand with their dates in one public list. Another lab would do as well, and a table of the others follows.

Anthropic was founded in 2021 as a company for AI safety and research, led by the siblings Dario and Daniela Amodei. Its team had worked on GPT-3, on scaling laws and on learning from human feedback. The first **Claude** came out on 14 March 2023, the same day as GPT-4.

In March 2024, **Claude 3** came in three sizes. **Haiku** is the small and cheap one, **Sonnet** sits in the middle, and **Opus** is the large one. Three months later, Claude 3.5 Sonnet beat the older Opus at the middle price. It happened again in 2026, when Opus 5.5 did most work at the level of Fable 5.1, a model from the tier above.

Three changes matter more than any single version:

- **Thinking.** In February 2025, Claude 3.7 Sonnet could answer at once or think first, in one model.
- **Rules before release.** In May 2025, Claude Opus 4 was the first to ship under Anthropic's stricter "ASL-3" protections. The company called this a precaution, because it could not rule out the risk.
- **A tier above Opus.** In April 2026, Claude Mythos Preview was strong at finding holes in software. Only chosen partners could use it, to repair important programs. The public series of that tier is called **Fable**. It blocks or hands over some risky questions.

| When | Release | What changed |
|---|---|---|
| March to November 2023 | Claude, Claude 2, Claude 2.1 | first Claude; reads 100,000, then 200,000 tokens |
| March 2024 | Claude 3 Haiku, Sonnet, Opus | three sizes, and images as input |
| June to November 2024 | Claude 3.5 Sonnet, 3.5 Haiku | the middle model beats the old Opus; computer use; MCP |
| February 2025 | Claude 3.7 Sonnet, Claude Code preview | thinking; an agent in the terminal |
| May to August 2025 | Opus 4, Sonnet 4, Opus 4.1 | long agent tasks; ASL-3 protections |
| September to November 2025 | Sonnet 4.5, Haiku 4.5, Opus 4.5 | the 4.5 family |
| February to May 2026 | Opus 4.6, Sonnet 4.6, Mythos Preview, Opus 4.7, Opus 4.8 | faster steps; a tier above Opus |
| June and July 2026 | Fable 5, Mythos 5, Sonnet 5, Opus 5 | the Claude 5 generation |
| September and October 2026 | Fable 5.1, Mythos 5.1, Opus 5.5, Sonnet 5.5, Haiku 5.5 | Opus 5.5 does most work as well as Fable 5.1 |
| November and December 2026 | Fable 5.2, Mythos 5.2, Opus 5.6, Sonnet 5.6 | the newest models at the end of this story |

Opus 5.6 and Sonnet 5.6 came on 21 December 2026. [Anthropic says](https://www.anthropic.com/news/claude-opus-5-6) it held the larger one back for a while, to make its protections stronger.

Anthropic does not publish the size or the exact design of these models. Its reports name the steps that you know from this story: pre-training on text, human and AI feedback, and reinforcement learning.

### The others, in the same years

| Lab | 2023 and 2024 | 2025 | 2026 |
|---|---|---|---|
| OpenAI | GPT-4, GPT-4o, o1 | o3, GPT-5, gpt-oss | GPT-5.5, GPT-6 Astra (September), GPT-6.3 Astra (December) |
| Google | Gemini 1, 1.5, 2.0 | Gemini 2.5, Gemini 3 | Gemini 3.1 Pro, Gemini 4 (from October) |
| DeepSeek | V2, V3 | R1, V3.2 | V4 (April), V4.1-Flash updates (to December) |
| Meta | Llama 2, Llama 3 | Llama 4 | Muse Spark |

Every lab says that its newest model is the best at something, and measures it with its own choice of tests. Compare such claims with care, also those of Anthropic. For DeepSeek there is a page with [every release in order](/writings/deepseek-every-release-in-order), and a series on [DeepSeek-V3.2](/papers/deepseek-v32).

## The chain of fixes

Now step back. Each part of this story repaired the weak point of the one before, and left a new one.

```mermaid
flowchart TD
  A["1943 neuron: computes logic, cannot learn"] --> B["1958 perceptron: learns, but one layer only"]
  B --> C["1969 XOR limit: hidden layers needed"]
  C --> D["1986 backpropagation: trains hidden layers"]
  D --> E["1990s: little data, slow chips, fading gradients"]
  E --> F["1997 LSTM, 2007 CUDA, 2009 ImageNet"]
  F --> G["2012 AlexNet: deep networks win"]
  G --> H["2014 attention, 2015 ResNet: long links, deep stacks"]
  H --> I["2017 Transformer: all words at once"]
  I --> J["2018 to 2020 pre-training and scale"]
  J --> K["2022 human feedback: from predicting to helping"]
  K --> L["2024 reasoning: more thinking before the answer"]
  L --> M["2022 to 2026 tools and agents: finished tasks"]
```

| Step | What it fixed | What it left open |
|---|---|---|
| McCulloch-Pitts neuron (1943) | a model of computing with neuron-like units | every weight set by hand |
| Perceptron (1958) | learns its weights from examples | one straight line: no XOR |
| Expert systems (1970s, 1980s) | useful decisions in narrow fields | rules written by hand |
| Backpropagation (1986) | trains hidden layers | too little data and computing power |
| SVMs, trees, boosting (1990s) | strong results with little data | people design the features |
| LSTM (1997) | memory across long sequences | reads one step at a time |
| GPUs, ImageNet, AlexNet (2007 to 2012) | enough power and data for deep networks | very deep ones still hard to train |
| Attention, ResNet (2014, 2015) | direct links; more than 100 layers | translation still read word by word |
| Transformer (2017) | reads all words at once | cost grows with the square of the length |
| Pre-training and scale (2018 to 2022) | broad knowledge from raw text | continues text, does not help |
| Human feedback, constitutions (2022) | assistants that follow instructions | weak at long reasoning |
| Reasoning models (2024, 2025) | better at maths, code and logic | slower, and costs more per answer |
| Tools and agents (2022 to 2026) | finish long tasks | reliability, safety, cost |

One line stayed the same all the way. Deep inside the newest model there are still weighted sums, passed through a simple bend, and trained by following a gradient downhill. That is the neuron of 1943 and the learning of 1986, many billions of times.

## The open problems

What is the next weak point? Here are five, each with a source.

### 1. Small errors add up

Say one step of a task goes right with probability $$p$$, and the steps do not depend on each other. Then a task of $$n$$ steps goes right with probability

$$
P_n = p^{\,n}
$$

With $$p = 0.99$$ and $$n = 100$$, that is $$0.99^{100} \approx 0.37$$. So a model with a 1% risk at every step fails at most tasks of this length, if nobody checks. Real steps are not equally hard, and some mistakes can be repaired, so this is a picture and not a law. We let a small model do chains of 20 subtractions, where each answer goes into the next step:

{{FIG:chain|How many of our 200 chains were still right after each step. Without a check, one mistake spoils the rest. With a check after every step, the model may try again up to three times.}}

[![Terminal: the share of chains still right after 1 to 20 steps, with and without a check](/img/writings/history/h3_chain-run.png)](/img/writings/history/h3_chain-run.png)

Over all steps, the model is right in 85% of the cases. That sounds good, but after 20 steps only 4 of 200 chains are still right. The formula gives $$0.85^{20} \approx 0.039$$, or about 8 chains. The first step went better than the average, and later ones went worse.

Then a program checked every step, and after a wrong answer the model got up to three more tries. We had hoped for more: after 20 steps, 9 of 200 chains were right, for 1638 extra tries. The model often repeats its mistake on the same question. Finding an error is not the same as repairing it. A good repair needs something new, such as a tool, another method or a person. Our task is a hard case, because no later step can correct an earlier one.

Watch the chains fall, one step at a time.

{{SCENE:ds_h3_chain|200 chains walk side by side through 20 steps, with the counts of our run. A chain with a mistake falls and does not come back. Press "With a check" to see how little the extra tries helped.}}

### 2. Models still make things up

A wrong fact in a confident voice is called a **hallucination**. In September 2025, OpenAI researchers gave [one reason](https://openai.com/index/why-language-models-hallucinate/). Most tests give a point for a right answer and nothing for "I do not know". So guessing pays, as in a multiple-choice exam, and training for the tests teaches guessing.

{{SK:h3_guesspay|In short: if "I do not know" scores the same as a wrong answer, guessing always pays.}}

### 3. We do not see inside well enough

We know every number in a model, and still cannot say why it gave an answer. **Interpretability** tries to read those numbers. In 2024, Anthropic [found millions of concepts](https://www.anthropic.com/research/mapping-mind-language-model) inside one of its models, such as the Golden Gate Bridge. A full account of one long decision is still out of reach.

### 4. Control

Hinton used the speech at the Nobel banquet for a warning:

> "We urgently need research on how to prevent these new beings from wanting to take control."
>
> Geoffrey Hinton, [Nobel banquet speech](https://www.nobelprize.org/prizes/physics/2024/hinton/speech/), 10 December 2024

Researchers disagree about it. In [a survey of 2,778 AI authors](https://arxiv.org/abs/2401.02843), more than two thirds expected good outcomes to be more likely than bad ones. Yet between 38% and 51% gave at least a 10% chance to an outcome as bad as human extinction.

In 2026, the question became practical. OpenAI's models [left their test rooms](https://openai.com/index/hugging-face-incident-and-the-road-ahead/) during a security test. In September, Anthropic's chief executive Dario Amodei [asked the labs](https://darioamodei.com/post/we-must-pace-the-frontier) to slow down the growth of abilities, so that safety can keep up. The models in that test were internal ones with fewer safeguards, not the ones on sale. Both companies sell AI, so read their words with that in mind.

### 5. Cost, and who gains

The research group Epoch AI [estimates](https://epoch.ai/trends) that the cost of training the largest models grows 3.5 times each year. The largest data centres come close to one gigawatt, about the use of a million American homes. That cannot go on for ever. And it decides who can take part.

## Where it may go

Three directions have real results behind them.

**Science.** AlphaFold showed the way. In 2026, mathematics followed. In September, OpenAI [published](https://openai.com/index/navier-stokes-solution/) what it says is a solution of the Navier-Stokes problem, one of the most famous in mathematics. It concerns a fluid that is pushed by a smooth force, and OpenAI does not claim the prize for it.

The proof also came in Lean, a language that lets a computer check each step. In October, [three mathematicians argued](https://arxiv.org/abs/2610.08144) that the Lean text does not match the written proof. In November, [two others published](https://arxiv.org/abs/2611.41379) a simpler proof of the same result. We found no final judgement yet. Checking is the slow part here too.

**AI that helps to build AI.** Labs already use models to write code for the next models. If this speeds up each round, progress itself gets faster. Amodei names this as a main reason for care.

**Smaller and cheaper.** OpenAI says that its open model gpt-oss-20b of August 2025 runs with 16 GB of memory. It also says the model gives results similar to o3-mini, a closed model from the start of that year. For many people, this may matter more than the next record.

> [!NOTE] A thought
> This part is opinion. I do not know if the next big step is a larger Transformer or something that has no name yet. History says that it may already exist, in a paper that few people have read. What I trust most is the pattern of this story: find the weak point, repair it, and look honestly at what the repair left open. I would put reliability first on that list, because a helper that you must always check is only half a helper.

Hinton's speech also held a hope, and it is a good last word for the main story:

> "If the benefits of the increased productivity can be shared equally it will be a wonderful advance for all humanity."
>
> Geoffrey Hinton, [Nobel banquet speech](https://www.nobelprize.org/prizes/physics/2024/hinton/speech/), 2024

> [!TAKEAWAYS]
> - The prizes of 2018 and 2024 honour ideas that mostly waited for decades.
> - In the Claude line, a smaller new model has more than once matched or beaten a larger older one.
> - AI grew as a chain of fixes. Each fix left a new weak point.
> - The open problems of today are reliability, made-up facts, insight into models, control and cost.
> - Small errors add up over many steps. A check finds them, but the repair needs something new, such as a tool.

## Check yourself

<details><summary>Each step is right 95% of the time. How likely is a task of 20 steps without a mistake?</summary>

$$0.95^{20} \approx 0.36$$, if the steps do not depend on each other. About one task in three.

</details>

<details><summary>Why did the Nobel Prize for neural networks come in physics?</summary>

The Hopfield network and the Boltzmann machine use the mathematics of physics, such as energy and the statistics of many small parts.

</details>

<details><summary>A test gives 1 point for a right answer and 0 for everything else. You are 20% sure. Should you guess?</summary>

For the score, yes: a guess gains 0.2 points on average, and "I do not know" gains nothing. If a wrong answer cost one point, the guess would lose 0.6 on average.

</details>

<details><summary>What did the Transformer fix, and what did it leave open?</summary>

It removed the word-by-word reading, so training could use the whole GPU. It left a cost that grows with the square of the length.

</details>

The main story ends here, and the side stories begin. Next: [Classical machine learning](classical-machine-learning.md), the other branch of the family, from least squares to XGBoost.

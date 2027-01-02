---
title: "2017: The Transformer, and Learning from Raw Text"
description: "How eight researchers removed the word-by-word reader, why that made training fast, and how GPT and BERT learned language without labels."
date: 2027-01-01
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 10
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

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="On the left, four people in a row pass a note from hand to hand, and each one waits. On the right, four people sit around a table and everybody talks to everybody at once."><text class="sk-t sk-cbad sk-b" x="150" y="32" font-size="22" text-anchor="middle">RNN: pass it on</text><text class="sk-t sk-c3 sk-b" x="450" y="32" font-size="22" text-anchor="middle">attention: one table</text><path class="sk-l0 sk-dash" d="M298.5 15.1 C301.8 84.9, 300.6 153.5, 298.9 359.1 M299.6 15.9 C300.5 136, 301.6 256.2, 300 359.5"/><circle class="sk-f2" cx="48" cy="180" r="25"/><path class="sk-l2" d="M59.5 157.4 C64 159.6, 67.6 165.8, 69.5 170.6 C71.5 175.5, 72.7 181.4, 71.4 186.5 C70 191.6, 65.9 197.9, 61.4 201.2 C56.8 204.4, 49.4 206.6, 44.2 205.9 C39 205.2, 33.3 201.1, 30.2 197.1 C27.1 193, 25.8 187.1, 25.5 181.7 C25.1 176.4, 25.3 169.4, 28 165.1 C30.8 160.8, 36.1 156.7, 41.9 156.1 C47.8 155.4, 58.9 159.5, 63.1 161.3 C67.4 163.2, 67.2 166.6, 67.2 167 M54.4 156.2 C59 157.5, 63.9 162.8, 67 167.4 C70 172, 73.7 178.6, 73 183.6 C72.2 188.7, 66.4 194, 62.5 197.6 C58.5 201.2, 54.1 205, 49.4 205.2 C44.6 205.4, 37.8 202.2, 34 198.7 C30.1 195.2, 27.5 189.5, 26.4 184.1 C25.3 178.8, 25.2 171.2, 27.3 166.7 C29.5 162.1, 34.8 158.6, 39.4 156.8 C44.1 155.1, 52.8 156.6, 55.3 156.3 C57.7 155.9, 54.4 154.4, 54 154.7"/><text class="sk-t sk-b" x="48" y="186.8" font-size="20" text-anchor="middle">I</text><path class="sk-lbad" d="M74.8 180.5 C78.7 178.9, 79.8 180.4, 89.7 179.6 M75.1 180.3 C80.5 179.5, 86.6 180.2, 89.6 180.6"/><path class="sk-lbad" d="M88.4 179.9 C86.3 181.9, 84.7 182.9, 77.1 187.5 M89.2 179.9 C86.4 181, 84.2 182.6, 77.5 186.9"/><path class="sk-lbad" d="M89.6 179.5 C86.9 179, 85.2 177.7, 77.6 173.4 M89.3 180.4 C86.7 178.9, 84.2 177.2, 77.7 173.4"/><circle class="sk-f2" cx="116" cy="180" r="25"/><path class="sk-l2" d="M125.5 159.2 C130.2 160.8, 135.5 164.6, 137.6 169.2 C139.8 173.7, 139.7 181.4, 138.4 186.3 C137.1 191.2, 133.9 195.5, 129.9 198.5 C125.8 201.4, 119.2 204.2, 114.3 203.9 C109.3 203.6, 103.9 200.5, 100.2 196.9 C96.6 193.3, 93 187.5, 92.4 182.2 C91.8 177, 93.8 169.8, 96.6 165.5 C99.4 161.3, 103.8 157.7, 109.2 156.9 C114.6 156.1, 125.5 159.7, 129.1 160.7 C132.7 161.7, 131.1 162.9, 130.8 163 M108.9 157.7 C113.5 155.8, 120.2 154.8, 124.8 156.7 C129.3 158.6, 133.7 164.7, 136.2 169 C138.6 173.4, 140.4 178.1, 139.6 182.7 C138.8 187.3, 134.9 193.1, 131.2 196.7 C127.6 200.2, 122.5 203.8, 117.7 203.9 C112.9 204, 106.7 200.7, 102.5 197.2 C98.2 193.7, 93.5 187.6, 92.3 183 C91.1 178.5, 92.4 174.1, 95.1 169.9 C97.9 165.7, 106.3 159.8, 108.6 157.9 C110.9 156, 108.8 158, 108.8 158.5"/><text class="sk-t sk-b" x="116" y="186.8" font-size="20" text-anchor="middle">sat</text><path class="sk-lbad" d="M142.3 180.4 C145.7 179.2, 149.2 181, 158.3 180.8 M142.7 179.6 C146.7 180.5, 150.1 179.4, 157.4 179.8"/><path class="sk-lbad" d="M156.2 179.8 C155.3 180.7, 151.8 183.4, 145.4 186.5 M157 180.3 C153.3 182.1, 150.4 184.1, 146.2 186.5"/><path class="sk-lbad" d="M157.3 179.4 C154.5 179.1, 152.4 176.5, 145.9 174 M157.1 180 C153.6 178, 149.6 175.6, 145.6 173"/><circle class="sk-f2" cx="184" cy="180" r="25"/><path class="sk-l2" d="M193.6 156.3 C198.2 157.9, 203.3 164, 205.7 168.8 C208 173.5, 208.8 179.3, 207.5 184.6 C206.3 189.8, 202.5 196.8, 198.3 200.2 C194.1 203.5, 187.2 204.9, 182.2 204.6 C177.1 204.4, 171.5 202.2, 168.1 198.6 C164.7 195, 162.4 188.3, 161.6 182.9 C160.7 177.6, 160.5 170.9, 163 166.6 C165.5 162.3, 171 158.7, 176.4 157.2 C181.9 155.8, 191.9 157, 195.6 158 C199.4 158.9, 199.2 162.2, 199 162.7 M185.7 154.7 C190.4 154.8, 196.1 159, 200 162.6 C203.9 166.2, 208.5 171.1, 208.9 176.1 C209.3 181.2, 205.6 188, 202.4 192.8 C199.2 197.6, 194.5 203.3, 189.7 204.7 C184.9 206.1, 177.9 203.6, 173.6 201.1 C169.3 198.7, 166.4 194.6, 164.1 189.9 C161.9 185.1, 159.1 177.9, 159.9 172.8 C160.7 167.7, 165.1 162.3, 169.2 159.3 C173.2 156.3, 181.5 155.7, 184.1 154.9 C186.8 154.1, 185.2 153.8, 185.2 154.5"/><text class="sk-t sk-b" x="184" y="186.8" font-size="20" text-anchor="middle">by</text><path class="sk-lbad" d="M209.9 180.3 C212.7 179.9, 215.4 179, 223.9 179 M211.7 180.4 C215.7 180, 220.8 180.2, 225.1 180.6"/><path class="sk-lbad" d="M225.6 179.7 C222.9 181, 220.5 182.3, 213.7 187.1 M224.7 179.9 C221.1 182.5, 216.7 185, 214.1 186.9"/><path class="sk-lbad" d="M225.1 179.3 C223.5 177.9, 221.1 177, 214.2 173.1 M224.9 179.6 C222.9 178.4, 220.3 177.5, 214.2 173.4"/><circle class="sk-f2" cx="252" cy="180" r="25"/><path class="sk-l2" d="M259.5 155.7 C264 157.2, 269 163.4, 271.5 168.3 C274 173.2, 275.2 179.7, 274.5 185 C273.7 190.2, 270.4 196.2, 266.7 199.6 C263 203, 257.4 205.2, 252.3 205.3 C247.1 205.4, 239.9 203.9, 236 200.3 C232 196.7, 229.3 189.1, 228.6 183.7 C227.9 178.3, 229.1 172.4, 231.6 167.7 C234.1 163, 238.6 157.4, 243.7 155.5 C248.8 153.6, 259 155.9, 262.2 156.2 C265.5 156.5, 263.3 156.8, 263.2 157.3 M262.1 156.2 C266.7 157.9, 273.6 163.8, 275.6 169 C277.6 174.3, 275.9 182.5, 274.1 187.8 C272.4 193.1, 269.4 198.1, 264.8 201 C260.3 204, 252.1 206, 247.1 205.3 C242 204.7, 237.4 201.5, 234.5 197.3 C231.6 193, 229.6 185.6, 229.7 179.9 C229.7 174.1, 232.3 167, 234.9 162.9 C237.6 158.8, 241.1 156.3, 245.8 155.2 C250.4 154.2, 259.5 156, 262.7 156.5 C265.8 157, 264.7 157.9, 264.7 158.3"/><text class="sk-t sk-b" x="252" y="186.8" font-size="20" text-anchor="middle">it</text><text class="sk-t" x="150" y="262" font-size="20" text-anchor="middle">word 4 waits for</text><text class="sk-t" x="150" y="287.6" font-size="20" text-anchor="middle">words 1, 2 and 3</text><text class="sk-t sk-cbad sk-b" x="150" y="344" font-size="20" text-anchor="middle">4 steps</text><path class="sk-l3" d="M468.7 110.9 C482.3 119.5, 490.8 127.2, 518.3 153.7 M471.3 110.1 C481.6 120.8, 494.2 131.5, 518.9 153.2"/><path class="sk-l3" d="M450.9 119.1 C449.9 140.4, 452.9 161.6, 450.6 222.5 M450.8 120.9 C450.7 149, 451 176.5, 450.3 223.5"/><path class="sk-l3" d="M428.8 108.6 C420.7 118.2, 409.3 128.4, 382.8 154.5 M428.1 110.7 C415.6 123.8, 401.5 135, 381.6 152.6"/><path class="sk-l3" d="M517.5 191.8 C507.1 201.2, 499.9 208.2, 469.8 232.8 M518.4 189.9 C503.3 204.1, 487.7 217.9, 469.9 232.4"/><path class="sk-l3" d="M513.6 172.1 C487.2 171.7, 464.6 171.3, 388.2 174 M511.8 172.7 C471.7 173.7, 429.4 173.4, 387.4 172.9"/><path class="sk-l3" d="M429.4 232.4 C421.6 225.3, 409.5 217.6, 382.4 190.8 M429.2 233.3 C413 218.5, 394.6 202.4, 380.8 191.2"/><circle class="sk-f3" cx="450" cy="92" r="25"/><path class="sk-l3" d="M438.3 71.8 C442.2 68.9, 447.8 66.4, 452.9 67.1 C457.9 67.7, 465.2 71.6, 468.6 75.7 C472 79.9, 473.4 86.8, 473.2 92.1 C473 97.3, 470.6 103.1, 467.5 107.2 C464.3 111.2, 459.2 115.3, 454.5 116.3 C449.8 117.4, 443.6 116.4, 439.2 113.8 C434.9 111.1, 430.3 105.4, 428.3 100.5 C426.3 95.6, 425.1 89.3, 427.1 84.3 C429.2 79.3, 437.9 72.8, 440.5 70.4 C443.2 68.1, 442.8 70, 442.8 70.2 M460.6 69.8 C465 71.8, 469.2 77.2, 471.4 82.1 C473.6 87, 475 94.2, 473.8 99.3 C472.6 104.5, 468 110.4, 464.1 113.1 C460.1 115.8, 455.1 116.4, 449.8 115.6 C444.5 114.7, 435.9 111.4, 432.2 107.9 C428.5 104.4, 428.2 99.7, 427.7 94.8 C427.1 89.8, 426.5 82.6, 429 78.1 C431.5 73.5, 437.5 68.4, 442.6 67.3 C447.8 66.1, 456.9 70.4, 459.8 71 C462.8 71.7, 460.7 71.1, 460.5 71"/><text class="sk-t sk-b" x="450" y="98.8" font-size="20" text-anchor="middle">I</text><circle class="sk-f3" cx="540" cy="172" r="25"/><path class="sk-l3" d="M545.4 149.1 C550 150.4, 556.2 154.3, 559.4 158.6 C562.6 162.9, 565.2 169.7, 564.6 175.1 C564 180.4, 559.3 187.1, 555.5 190.5 C551.8 194, 547.2 195.7, 542.3 195.8 C537.4 196, 530.2 194.2, 526 191.4 C521.8 188.6, 518.1 184, 516.9 179 C515.7 173.9, 516.5 166.3, 518.8 161.2 C521 156.2, 525.5 150.9, 530.3 148.9 C535.1 146.8, 544.8 149, 547.8 149.1 C550.8 149.2, 548.5 149.2, 548.3 149.5 M545.7 148.9 C550 150, 555.3 154.3, 558.2 158.8 C561.1 163.2, 563.3 170.5, 563.2 175.6 C563.1 180.6, 560.9 185.2, 557.5 189 C554.1 192.7, 548.1 197.4, 542.8 198 C537.5 198.6, 529.6 196.1, 525.5 192.8 C521.5 189.5, 519.5 183.4, 518.4 178.1 C517.2 172.7, 516.6 165.6, 518.6 160.7 C520.6 155.8, 525.6 150.6, 530.4 148.7 C535.2 146.8, 544.7 149.3, 547.1 149.3 C549.5 149.4, 545 148.8, 544.8 149"/><text class="sk-t sk-b" x="540" y="178.8" font-size="20" text-anchor="middle">sat</text><circle class="sk-f3" cx="450" cy="252" r="25"/><path class="sk-l3" d="M449.6 228.1 C454.6 227.5, 461.7 229.3, 465.5 232.4 C469.3 235.5, 471.4 241.5, 472.3 246.7 C473.3 251.8, 473.6 258.4, 471.2 263.3 C468.8 268.2, 462.9 274, 458 276.1 C453.1 278.2, 446.7 278.1, 441.8 276.1 C436.9 274, 431.2 268.5, 428.7 263.8 C426.1 259.2, 425.4 253.1, 426.5 248.1 C427.6 243.1, 430.5 237.1, 435.2 233.8 C440 230.5, 451 229, 455 228.3 C458.9 227.5, 459.3 229.1, 459.1 229.4 M450.7 228.6 C455.8 228.8, 464.2 232.5, 467.8 235.8 C471.3 239.1, 471.5 243, 471.9 248.3 C472.4 253.6, 473.2 263, 470.5 267.6 C467.8 272.3, 460.9 275.4, 455.7 276.4 C450.5 277.5, 443.6 276.4, 439.2 273.8 C434.9 271.3, 431.5 265.7, 429.7 261.3 C427.9 256.8, 427.8 252.1, 428.7 247.1 C429.6 242, 431.5 234, 435.2 230.9 C438.9 227.7, 448.1 228.8, 451 228.2 C453.8 227.7, 452.4 227.7, 452.3 227.7"/><text class="sk-t sk-b" x="450" y="258.8" font-size="20" text-anchor="middle">by</text><circle class="sk-f3" cx="360" cy="172" r="25"/><path class="sk-l3" d="M353.7 146.9 C358 145.2, 363.8 147.5, 368.2 149.8 C372.7 152.1, 377.9 156.2, 380.4 160.7 C382.8 165.3, 383.8 171.9, 383 177.1 C382.1 182.4, 379.4 189, 375.3 192.3 C371.1 195.5, 363.3 197, 358.1 196.7 C353 196.3, 347.9 193.5, 344.3 190 C340.6 186.4, 336.9 180.7, 336.1 175.4 C335.3 170.1, 336 162.7, 339.2 158.2 C342.4 153.6, 352.4 150.1, 355.4 148.2 C358.4 146.3, 357.1 146.5, 357.1 146.9 M358.9 145.7 C363.7 144.9, 369.5 146.8, 373.6 149.9 C377.7 153, 381.8 159, 383.3 164.4 C384.9 169.8, 385.4 177.6, 382.9 182.5 C380.4 187.5, 373.4 191.7, 368.5 194.2 C363.5 196.7, 357.7 198.7, 353.2 197.6 C348.7 196.5, 344.5 192.1, 341.6 187.5 C338.8 183, 335.8 176, 336.2 170.3 C336.5 164.7, 340 157.4, 343.6 153.6 C347.3 149.9, 355.4 148.9, 358.1 147.8 C360.8 146.7, 359.7 146.7, 359.8 147.1"/><text class="sk-t sk-b" x="360" y="178.8" font-size="20" text-anchor="middle">it</text><text class="sk-t" x="450" y="312" font-size="20" text-anchor="middle">all at the same time</text><text class="sk-t sk-c3 sk-b" x="450" y="344" font-size="20" text-anchor="middle">1 attention step</text></svg><figcaption>In short: on the left, a message is passed from hand to hand. On the right, everybody sits at one table and talks to everybody at once.</figcaption></figure>

Attention was not new. It had joined translation in 2014, as a helper for an RNN. [Words and attention](history-words-and-attention.md) tells that part of the story, and [where attention came from](/writings/attention-where-it-came-from) has its equations. The new question was whether the helper could do the whole job.

See the difference on the sentence about the bank.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h3_meet"></div><figcaption>The nine words of the sentence about the bank. In the RNN a memory goes from word to word, so the last word waits for all the others. Press "Attention": every pair of words meets in the same step, and "bank" sees "river" directly.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 344" role="img" aria-label="BLEU for English to German against training work. GNMT + RL: 24.6, 2.3e+19. ConvS2S: 25.16, 9.6e+18. MoE: 26.03, 2.0e+19. GNMT + RL, ensemble: 26.3, 1.8e+20. ConvS2S, ensemble: 26.36, 7.7e+19. Transformer (base): 27.3, 3.3e+18. Transformer (big): 28.4, 2.3e+19."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="50" y1="296.0" x2="680" y2="296.0"/><text class="t-tick" x="42.0" y="300.0" text-anchor="end">24</text><line class="grid" x1="50" y1="244.0" x2="680" y2="244.0"/><text class="t-tick" x="42.0" y="248.0" text-anchor="end">25</text><line class="grid" x1="50" y1="192.0" x2="680" y2="192.0"/><text class="t-tick" x="42.0" y="196.0" text-anchor="end">26</text><line class="grid" x1="50" y1="140.0" x2="680" y2="140.0"/><text class="t-tick" x="42.0" y="144.0" text-anchor="end">27</text><line class="grid" x1="50" y1="88.0" x2="680" y2="88.0"/><text class="t-tick" x="42.0" y="92.0" text-anchor="end">28</text><line class="grid" x1="50" y1="36.0" x2="680" y2="36.0"/><text class="t-tick" x="42.0" y="40.0" text-anchor="end">29</text><text class="t-tick" x="260.0" y="316.0" text-anchor="middle">10¹⁹</text><text class="t-tick" x="522.5" y="316.0" text-anchor="middle">10²⁰</text><line class="axis" x1="50" y1="296" x2="680" y2="296"/><text class="t-tick" x="365.0" y="338.0" text-anchor="middle">calculations in training (each mark is ten times more)</text><text class="t-tick" x="8.0" y="22.0" text-anchor="start">BLEU, higher is better</text><g class="mark"><title>GNMT + RL: BLEU 24.6, 2.3e+19 operations</title><circle class="s2 ring" cx="355.0" cy="264.8" r="6"/></g><text class="t-note" x="366.0" y="269.8" text-anchor="start">GNMT + RL, 24.6</text><g class="mark"><title>ConvS2S: BLEU 25.16, 9.6e+18 operations</title><circle class="s2 ring" cx="255.3" cy="235.7" r="6"/></g><text class="t-note" x="266.3" y="240.7" text-anchor="start">ConvS2S, 25.16</text><g class="mark"><title>MoE: BLEU 26.03, 2.0e+19 operations</title><circle class="s2 ring" cx="339.0" cy="190.4" r="6"/></g><text class="t-note" x="328.0" y="195.4" text-anchor="end">MoE, 26.03</text><g class="mark"><title>GNMT + RL, ensemble: BLEU 26.3, 1.8e+20 operations</title><circle class="s2 ring" cx="589.5" cy="176.4" r="6"/></g><text class="t-note" x="578.5" y="198.4" text-anchor="end">GNMT + RL, ensemble, 26.3</text><g class="mark"><title>ConvS2S, ensemble: BLEU 26.36, 7.7e+19 operations</title><circle class="s2 ring" cx="492.7" cy="173.3" r="6"/></g><text class="t-note" x="481.7" y="165.3" text-anchor="end">ConvS2S, ensemble, 26.36</text><g class="mark"><title>Transformer (base): BLEU 27.3, 3.3e+18 operations</title><circle class="s1 ring" cx="133.6" cy="124.4" r="6"/></g><text class="t-note" x="144.6" y="129.4" text-anchor="start">Transformer (base), 27.3</text><g class="mark"><title>Transformer (big): BLEU 28.4, 2.3e+19 operations</title><circle class="s1 ring" cx="355.0" cy="67.2" r="6"/></g><text class="t-note" x="366.0" y="72.2" text-anchor="start">Transformer (big), 28.4</text></svg><figcaption>English to German, from Table 2 of the paper. Further left is less training work, and higher is better. Each mark on the axis is ten times more work. The small Transformer needed about a third of the work of the cheapest rival in this table.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="The Transformer has an encoder that reads and a decoder that writes. BERT took the encoder and fills gaps. GPT took the decoder and guesses the next word."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">the Transformer, 2017</text><path class="sk-f1" d="M102 48L268 48Q280 48 280 60L280 114Q280 126 268 126L102 126Q90 126 90 114L90 60Q90 48 102 48Z"/><path class="sk-l1" d="M99.8 46.6 C137.1 49.4, 168.5 49.2, 266.3 46.6 M101.4 47.8 C159 49.8, 218.7 49.8, 267.9 47.2 M268 48 C275.1 46.6, 279.7 51.7, 280.5 61.7 M268.7 48.6 C278.4 47.5, 280.5 51.7, 280.7 62.2 M280 61.9 C280.7 78.5, 281.3 93.5, 279.6 116 M279.3 60.1 C278.8 75, 280.1 88.2, 280.4 114.9 M280 114 C278.6 121.7, 275.1 125.9, 266.7 128.2 M281.3 114.6 C278.9 120.7, 273.5 127, 265.7 123.7 M268.2 125.5 C208.4 128.1, 145.2 126.3, 104.2 127.3 M267 127 C228.2 125.3, 187.2 125.7, 103 125.8 M102 126 C95.6 127.8, 92 121.5, 88.3 112.6 M103.5 124.3 C94.5 128.1, 89 123.1, 92.3 115.2 M89.6 115.7 C92.1 94.3, 91.7 80.1, 90.4 61.3 M89.5 112.9 C89.2 93.3, 89.7 74.3, 90.3 60.6 M90 60 C90.7 53.7, 94.5 46.4, 103.3 46 M90.8 61.6 C91.5 51.3, 94.8 48.8, 103.6 49.7 M102 48 C102 48, 102 48, 102 48 M102 48 C102 48, 102 48, 102 48"/><text class="sk-t sk-b" x="185" y="81" font-size="20" text-anchor="middle">encoder</text><text class="sk-t" x="185" y="106.6" font-size="20" text-anchor="middle">reads</text><path class="sk-f2" d="M332 48L498 48Q510 48 510 60L510 114Q510 126 498 126L332 126Q320 126 320 114L320 60Q320 48 332 48Z"/><path class="sk-l2" d="M332.9 49.9 C364.6 45.9, 400.1 46.8, 497.6 49.3 M331.8 47 C394.1 46.5, 454.8 48.1, 498.4 46.9 M498 48 C507.8 46.1, 510 50.7, 510.9 58.5 M497.8 48.4 C504.8 49.2, 508.8 52.7, 511.1 61.4 M510.3 58.1 C508.7 73.4, 510 86.3, 508 116 M510.3 60.3 C510.2 72.3, 509.4 82.9, 509 113.9 M510 114 C510.7 120, 504.6 128.1, 496.8 125.7 M511.1 112.5 C511.3 122.3, 505.7 126.1, 497.9 128 M496.6 126.4 C433.7 125.2, 368.1 127, 334.2 127.7 M498.6 127 C452.7 126.3, 405.2 125.8, 332 125.9 M332 126 C326.1 125.9, 322 119.9, 321.5 112.1 M330.3 124.4 C324.9 127.3, 319.9 122.9, 318.6 112.8 M318.6 112.5 C319.9 99, 320.7 81.6, 320.8 61.8 M320.2 113.5 C319.9 98.5, 319.2 83.9, 319.9 59.2 M320 60 C321.1 49.8, 325.6 47.1, 330.6 47.9 M321.2 60.9 C321.4 50.1, 323.1 46.4, 332 47.5 M332 48 C332 48, 332 48, 332 48 M332 48 C332 48, 332 48, 332 48"/><text class="sk-t sk-b" x="415" y="81" font-size="20" text-anchor="middle">decoder</text><text class="sk-t" x="415" y="106.6" font-size="20" text-anchor="middle">writes</text><path class="sk-l0" d="M283.7 87.7 C291.6 85.4, 295.7 87.5, 316.9 86.5 M284.2 87.4 C296.5 86.3, 310 87.3, 316.9 87.9"/><path class="sk-l0" d="M315.4 86.9 C313.3 88.9, 311.7 89.9, 304.1 94.5 M316.2 86.9 C313.4 88, 311.2 89.6, 304.5 93.9"/><path class="sk-l0" d="M316.6 86.5 C313.9 86, 312.2 84.7, 304.6 80.4 M316.3 87.4 C313.7 85.9, 311.2 84.2, 304.7 80.4"/><path class="sk-l1 sk-thick" d="M185.3 133.7 C178.3 142.2, 175.5 154, 165.5 182.6 M184.1 132.2 C180.4 146.2, 175 158.6, 165 184"/><path class="sk-l1" d="M164.7 184.2 C164.6 181.1, 164.5 179.5, 163.4 171.6 M164.8 183.8 C164.4 180.7, 163.5 176.6, 162.9 171.1"/><path class="sk-l1" d="M164.2 183.8 C167.7 181.7, 168.4 181.5, 174.8 175.8 M165 184.3 C167.7 181.8, 171.2 179.5, 175.6 175.8"/><path class="sk-l2 sk-thick" d="M415.9 130.3 C417.8 144.2, 422.3 150.9, 435.1 186.1 M415.3 132 C422.5 148.8, 427.4 164.8, 434.2 183.2"/><path class="sk-l2" d="M434.9 184.6 C433.3 182.7, 431.3 180.2, 425.3 176.1 M435.2 183.7 C431.5 181.3, 428.2 178.9, 424.6 175.6"/><path class="sk-l2" d="M434.4 184.2 C434.9 181.4, 435.3 178.3, 436.7 170.7 M435.4 184.2 C435.6 179.3, 436.4 174.8, 437.3 171.5"/><path class="sk-f1" d="M52 190L278 190Q290 190 290 202L290 236Q290 248 278 248L52 248Q40 248 40 236L40 202Q40 190 52 190Z"/><path class="sk-l1" d="M53.3 189.4 C97.4 187.3, 142.4 187.3, 277.7 191 M51.4 189.8 C139.7 187.7, 226.2 187.5, 278.5 190.5 M278 190 C284 191.8, 288.4 196, 290.3 203.5 M278.2 188.1 C283.9 188.3, 291.7 194.9, 290.6 200.8 M288.9 201.5 C289.2 214.1, 288.8 224.4, 289.3 237.8 M289.2 201.8 C290 213.3, 288.9 226.4, 290.8 235 M290 236 C288.7 243.4, 284.5 249.9, 278 248.9 M289.8 235.5 C289.7 245.3, 287.2 248.9, 279.6 248.2 M278.6 248.3 C228.2 249.7, 178.2 251.3, 53.8 246.2 M278.9 248.7 C228.2 249.8, 177.6 249.4, 51.3 247.2 M52 248 C42.7 246.1, 41.7 243, 38.5 237.7 M53 247.1 C44.2 246.5, 39.2 242.9, 37.6 236.5 M41.7 237.5 C38.5 225.7, 38 215.1, 40.2 200 M40.7 235.2 C39.5 224.1, 40.1 209.1, 40 201.1 M40 202 C40.9 193, 42.6 191.8, 50.6 191.4 M41.1 200.2 C39.9 195.5, 46.4 189.6, 51.3 191.9 M52 190 C52 190, 52 190, 52 190 M52 190 C52 190, 52 190, 52 190"/><text class="sk-t sk-b" x="165" y="225.8" font-size="20" text-anchor="middle">BERT: fill the gap</text><path class="sk-f2" d="M322 190L548 190Q560 190 560 202L560 236Q560 248 548 248L322 248Q310 248 310 236L310 202Q310 190 322 190Z"/><path class="sk-l2" d="M322.3 188.4 C369 188.6, 413.7 189.6, 548.9 189.5 M321.7 189.1 C368.8 189, 414.6 190.1, 548.9 190.3 M548 190 C556.7 191.3, 558.6 195, 560.7 200.3 M547.3 187.8 C555.3 190, 560 196, 561 200 M559.2 202.1 C561.5 210.4, 561.9 220, 562.1 237.8 M560.2 202 C558.9 211.6, 560.2 222.9, 559.4 236.2 M560 236 C560.7 241.8, 554.1 247.7, 548.2 246.4 M559.6 237.7 C562.1 241.9, 554.3 247.9, 546.7 247.5 M547.3 249 C492.2 246.7, 434.4 247.5, 323.8 246.6 M548.4 248.7 C490.6 250.8, 431.5 249.5, 322.4 247.3 M322 248 C313.3 248.6, 311.7 245.8, 311.7 237.2 M324.2 247.1 C314.6 245.7, 310.1 242.7, 309 234.1 M310.7 234.3 C311.7 225.2, 312.5 219.6, 310.6 200.5 M309.3 235.9 C310.1 225.3, 309.5 217.3, 309.6 202 M310 202 C311.3 193.6, 313.6 188.1, 322.4 188.9 M311.6 203.9 C309.8 194.3, 314.7 192.3, 319.7 189.7 M322 190 C322 190, 322 190, 322 190 M322 190 C322 190, 322 190, 322 190"/><text class="sk-t sk-b" x="435" y="225.8" font-size="20" text-anchor="middle">GPT: guess the next</text><text class="sk-t" x="165" y="292" font-size="20" text-anchor="middle">the cat [?] on the mat</text><text class="sk-t" x="435" y="292" font-size="20" text-anchor="middle">the cat sat on the [?]</text><path class="sk-l1" d="M69.1 323.4 C83.2 324.2, 95.9 322.2, 135.9 324 M70 322.3 C85.2 321.5, 101.7 322.2, 137.3 322.1"/><path class="sk-l1" d="M137.2 322.1 C136.3 323.5, 133.7 324.6, 126.6 328.8 M138.1 321.8 C134.9 323.2, 132.4 324.9, 126.8 328.6"/><path class="sk-l1" d="M138.3 321.7 C135.3 320.5, 134.2 319.2, 127.1 314.8 M138.3 322.3 C135.3 320.6, 132.3 318.6, 127 315.1"/><path class="sk-l1" d="M259.7 320 C247.1 321.2, 231.8 322.8, 193.9 323.1 M259 322.1 C240.3 322.7, 220.4 321.5, 192.7 321.2"/><path class="sk-l1" d="M191.4 322.4 C193.6 321.4, 196.7 319.5, 202.7 315.1 M191.8 321.7 C195.3 320.2, 198.6 318.2, 202.8 314.9"/><path class="sk-l1" d="M192.6 322 C194.2 323.8, 197.2 325, 203.2 329.4 M191.9 322.2 C196.1 324.3, 199.5 326.4, 202.9 329"/><text class="sk-t sk-c1" x="165" y="360" font-size="20" text-anchor="middle">looks to both sides</text><path class="sk-l2" d="M345.3 321 C382.9 321.6, 416.4 322.5, 526.5 322.2 M345.1 321.9 C409.4 321.6, 472 320.7, 524.9 322.6"/><path class="sk-l2" d="M524.7 321.2 C522.5 323.1, 520.9 325.1, 513.3 328.2 M525.2 321.7 C520.7 324.5, 516.7 327.2, 514 328.8"/><path class="sk-l2" d="M524.2 322.4 C523.2 320.2, 519.9 320, 513.8 315.7 M525.3 322.2 C520.3 319.2, 515.9 316.5, 514.2 315.3"/><text class="sk-t sk-c2" x="435" y="360" font-size="20" text-anchor="middle">looks only back</text></svg><figcaption>In short: one machine, two halves. GPT kept the half that writes, without the links to the encoder. BERT kept the half that reads.</figcaption></figure>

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


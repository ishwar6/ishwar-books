---
title: "A Second Task, the Conclusion and What Came Next"
description: "The same network writes grammar trees as if they were a foreign language. Then the paper ends with a plan, and we look at what became of it."
part: 6.4
covers: "§6.3, Table 4, §7"
date: 2026-10-18
tags: [transformer, attention, machine-translation, bleu, nlp]
---

A key that opens one door may be a lucky fit. If it opens a second door, in another house, you start to think that it is a good key.

The first door was translation. For the second one, the authors chose grammar. The model reads a sentence and must write its tree: which words belong together, and what each group is. This page reads that test, then the conclusion of the paper, and then what other people built from it. The model is a **Transformer**, with an encoder that reads and a decoder that writes.

## A second task: parsing {§6.3}

Translation is the task the Transformer was designed for. To show that the design is general, the authors try a task with a very different output.

> [!DEFINITION] Constituency parsing
> Splitting a sentence into nested phrases and naming each phrase. For "The cat sat", the parse is a tree: a sentence (S) made of a noun phrase (NP) "The cat" and a verb phrase (VP) "sat". It can be written as a bracketed string: (S (NP The cat) (VP sat)).

> [!PAPER] · §6.3
> [![The first two paragraphs of Section 6.3, with strong structural, significantly longer than the input, 4-layer transformer with d_model = 1024, about 40K training sentences and approximately 17M sentences highlighted](/img/papers/transformer/p6-parsing.png)](/img/papers/transformer/p6-parsing.png)
>
> **What it says:** in parsing, "the output is subject to strong structural constraints and is significantly longer than the input". The authors train "a 4-layer transformer with $$d_{model} = 1024$$" on "about 40K training sentences", and also in a setting with about 17 million sentences.
>
> **What it means:**
>
> The trick is to treat the tree as a sentence in a foreign language. The input is "The cat sat"; the output is "(S (NP The cat) (VP sat))". The same encoder and decoder that translate English to German now translate English to brackets.
>
> This is harder than it looks, for two reasons. First, the output must be well formed: every opened bracket must close, in the right order. One missing bracket breaks the whole tree. Second, the output is much longer than the input. Our three words became 12 symbols if you count each bracket, label and word. The decoder must keep track of deep nesting over long distances.
>
> The data is also small. 40,000 sentences is about 1% of the German translation data. Earlier RNN translation models had stayed behind the best parsers in this small-data setting.

> [!DEFINITION] F1 score
> One number that combines two: **precision** (what fraction of the predicted phrases are correct) and **recall** (what fraction of the true phrases were found). F1 is their harmonic mean, $$F_1 = 2PR / (P + R)$$. It is high only when both are high.

A tiny example. The true tree of a sentence has 10 phrases. A parser predicts 8 phrases, and 7 of them are correct. Then $$P = 7/8 = 0.875$$ and $$R = 7/10 = 0.700$$. The F1 score is $$2 \times 0.875 \times 0.700 / (0.875 + 0.700) = 1.225 / 1.575 = 0.778$$, or 77.8 in the units of Table 4.

> [!PAPER] · Table 4
> [![Table 4 of the paper: F1 scores on Section 23 of the Wall Street Journal for twelve parsers, with the two Transformer rows highlighted: 91.3 when trained on WSJ only and 92.7 in the semi-supervised setting](/img/papers/transformer/p6-table4.png)](/img/papers/transformer/p6-table4.png)
>
> **What it says:** "The Transformer generalizes well to English constituency parsing." It gets 91.3 F1 with the WSJ data only, and 92.7 in the semi-supervised setting.
>
> **What it means:**
>
> WSJ is the Wall Street Journal, a newspaper. People drew the trees for about 40,000 of its sentences. A predicted phrase counts as correct if it has the right words and the right name. "cat" alone is not correct when the tree says "The cat".
>
> The table has three groups, by training data. In the first group, with only the 40,000 WSJ sentences, the Transformer gets 91.3. Only one parser there scores higher: Dyer et al. with 91.7, a model built for parsing. The RNN translation model of Vinyals and Kaiser gets 88.3 on the same data, 3 points lower.
>
> In the second group, the training also used millions of sentences whose trees came from other parsers. This is called **semi-supervised**. Here the Transformer gets 92.7, the best of its group. Two parsers in the last rows score higher. One learned several tasks at once (Luong et al., 93.0). The other is a model that generates sentence and tree together (Dyer et al., 93.3).
>
> Here the text and the table do not agree. The text of §6.3 names only one better model, the Recurrent Neural Network Grammar. That is the parser of Dyer and colleagues. But Table 4 also lists the 93.0 of Luong et al.

> [!PAPER] · §6.3
> [![The result paragraphs of Section 6.3, with despite the lack of task-specific tuning and even when training only on the WSJ training set of 40K sentences highlighted](/img/papers/transformer/p6-parsing-result.png)](/img/papers/transformer/p6-parsing-result.png)
>
> **What it says:** "despite the lack of task-specific tuning our model performs surprisingly well". Unlike RNN sequence-to-sequence models, "the Transformer outperforms the BerkeleyParser even when training only on the WSJ training set of 40K sentences."
>
> **What it means:**
>
> The key phrase is "lack of task-specific tuning". The authors tried only a few settings: dropout, learning rate and beam size. They write that all other parameters stayed as in the English-to-German base model.
>
> Some numbers do differ. The parser has 4 layers and vectors of 1,024 numbers, in place of 6 and 512. The vocabulary has 16,000 tokens in the small setting and 32,000 in the large one. The output may be 300 tokens longer than the input, because trees are long. The beam has 21 sentences, and the length penalty is $$\alpha = 0.3$$. A network designed for translation, moved almost unchanged to a new task, came close to the best special-purpose parsers.
>
> This is an early sign of an idea that became important in the next years: one architecture for many tasks. The authors do not say it in these words. But a model that translates and parses with the same parts is a general tool, not a translation trick.

## The conclusion {§7}

> [!PAPER] · §7
> [![Section 7 of the paper, with the first sequence transduction model based entirely on attention, trained significantly faster, other than text, images, audio and video, and Making generation less sequential highlighted](/img/papers/transformer/p6-conclusion.png)](/img/papers/transformer/p6-conclusion.png)
>
> **What it says:** the Transformer is "the first sequence transduction model based entirely on attention". It "can be trained significantly faster" than recurrent or convolutional models. The authors plan to apply it to "modalities other than text", such as "images, audio and video", to study local, restricted attention for large inputs, and to make "generation less sequential".
>
> **What it means:**
>
> The first paragraph repeats the claim of the title: no recurrence, only attention. The second gives the evidence in two words: faster and better. [The missing chain of waiting steps](tr-waiting-steps-and-paths.md) explains why it is faster. Every position of a sentence is computed at the same time, so the graphics cards stay busy.
>
> The third paragraph is a plan, and later work took up most of it. "Images" became the Vision Transformer. "Local, restricted attention" became the windowed attention of later image models. "Audio" became speech models that are Transformers. "Less sequential generation" is the one item that stayed hard: most decoders still [write one token at a time](tr-teacher-forcing-and-writing.md).

## The series in one page

Here is the whole story in a few lines. [The older models](background-the-road-to-the-transformer.md) read a sentence one word at a time, and attention was only a helper. [Part 1](part-1-the-big-idea.md) gave the idea: drop the recurrence and keep only attention.

Part 2 built [the stacks](part-2-the-architecture.md), [the feed-forward networks and embeddings](tr-feed-forward-and-embeddings.md) and [the positions](tr-word-order-from-sines.md). Part 3 opened [the attention equation](part-3-attention.md) and [its heads](tr-multi-head-attention.md). Part 4 counted [the work](part-4-why-self-attention.md), [the waiting and the path](tr-waiting-steps-and-paths.md).

[Part 5](part-5-training.md) trained the model in 12 hours. [Part 6](part-6-results-and-impact.md) measured the scores and the cost.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="What came after. BERT kept the encoder and reads text. GPT kept the decoder and writes text. The Vision Transformer treats patches of an image as words."><path class="sk-f1" d="M162 14L438 14Q450 14 450 26L450 94Q450 106 438 106L162 106Q150 106 150 94L150 26Q150 14 162 14Z"/><path class="sk-l1 sk-hatch" d="M153.3 16.7 C153.3 16.7, 153.3 16.7, 153.3 16.7 M153.3 16.7 C153.3 16.7, 153.3 16.7, 153.3 16.7 M151.3 32.4 C157.8 27.3, 160.5 24.5, 166 17.3 M152.2 31 C156.3 27.7, 159.6 24.6, 163.8 17.6 M153.9 45.9 C163.3 35.8, 172.1 23.5, 177.4 17.9 M152.3 45 C158.6 36.5, 166.1 28.7, 176.8 17.1 M150.8 57.9 C163.8 47, 177 33.1, 187.3 15.3 M151.8 59.1 C163.2 45.9, 174.4 35.1, 188.8 16.6 M153.3 70.7 C163.6 58.2, 172.1 46, 200.1 18.7 M153.9 71 C171 53.2, 188.7 32.6, 200.5 17.7 M153.9 84 C168.2 67.7, 185 50.3, 210.8 16.1 M153.6 85.3 C173 61.6, 193.1 39.3, 213.1 17.5 M153.1 99.2 C172.7 72.6, 194.5 46, 223.6 16 M152.7 100.3 C170 79.9, 185.8 60.6, 223.5 16.6 M162 103.6 C174.8 84.9, 194.4 66.6, 234.9 19.3 M160.8 102.4 C180.1 81.1, 197.4 59.5, 236.7 18.1 M174.8 102.5 C189.3 82.8, 207 63.2, 248.5 16.1 M173.2 102.4 C200.3 72.4, 225.6 41.7, 249.3 16.7 M183.7 103 C209.9 79.7, 228.4 51.9, 258.7 15.3 M186.3 102.1 C203.3 83, 219.2 64, 261.2 17.2 M195 103.1 C220.8 75.2, 247 46.1, 273.1 15.2 M197.5 103.7 C222 75.3, 245.9 47.4, 271.8 17.9 M207.5 101.4 C238 70.4, 267 37.6, 284.5 18.6 M208.4 103 C236.8 69.3, 268.1 36.5, 284.3 16.8 M220.6 104.3 C238.5 84.2, 258 65.8, 297.7 16.7 M220.2 104.1 C247.5 72.1, 276.1 41.6, 295.5 17.3 M232.9 105.3 C258.4 74, 286.1 44.1, 308.8 18.9 M234 103.3 C248.3 84.8, 266 66.9, 307.3 17.6 M245.2 101.3 C275.7 69.5, 303.9 34.4, 319.9 18.2 M245.2 102.8 C267.2 79.2, 286.9 55.4, 319.4 17.9 M256.1 102.7 C275.8 83.3, 295.4 59.2, 331.2 16.9 M257.6 102.8 C281.1 76, 306.2 48.2, 332 17 M267.8 101.7 C291.4 77.6, 317.4 48.6, 346 18.4 M268.1 102.6 C288.6 81, 308.7 56.5, 344.3 17.7 M278.4 103.7 C308.4 70.9, 333.4 42.2, 356.3 17.1 M280.1 102.7 C299.5 83, 316.6 62.2, 357 17.5 M292.4 104.4 C315.5 73.8, 341.1 45.1, 369.1 16.4 M292.3 104.3 C314 77.4, 335.4 53.2, 368 18.3 M303 104 C323.8 83.1, 346.1 57.2, 381.4 15.2 M304 103 C325 79.7, 344.7 57.1, 379.7 16.5 M317.4 101.1 C345.9 71.6, 371.6 39.8, 390.4 16.7 M317.4 103.9 C341.7 73.3, 368.5 44.8, 391.9 16.5 M326.3 102.1 C345.7 85.6, 361.2 64.1, 403.8 15 M327.1 103.4 C346.4 83.4, 364 63.1, 402.6 16.1 M340.1 103.2 C357.1 83.1, 377.2 58.6, 413.4 17.9 M340.2 104.5 C366.2 70.2, 394.5 40.9, 414.5 16.7 M350.9 103.9 C368.5 89.2, 381.3 71.2, 428.3 19 M352.1 102.6 C374.9 77.6, 398.5 50.4, 426.4 16.5 M364.6 101.9 C382.2 86.3, 397.6 66.5, 439.1 17.3 M364.1 103.7 C387.3 76.2, 410 48.4, 438.5 16.8 M374.8 102.9 C393.4 85.9, 408.4 65.6, 448 19.5 M375.5 103.5 C401.6 74.2, 427.1 44.2, 447.3 21.8 M387.8 101.2 C403.9 83.3, 423.5 63.1, 445.7 33.1 M387.8 102.2 C406.5 82.1, 425.4 59.5, 446.8 35.7 M400.6 102.2 C411.8 92.3, 421.2 78.8, 446.9 47.4 M399 103.5 C412.9 88, 427.3 72.2, 447.7 50 M411.4 104.9 C419.2 91.4, 430.1 81.9, 447.6 62.6 M412.5 104.2 C422.6 90.3, 434.2 78.9, 448.1 63.7 M425.4 101.4 C428.4 97.5, 435.8 88.9, 445.7 74 M423.9 103.9 C429.2 97.6, 435.7 91.1, 447.1 75.8 M434 103.3 C439.8 100.1, 445.7 94.1, 447.6 92.2 M436.2 103.3 C440.5 97.7, 444.2 93.6, 447.1 90"/><path class="sk-l1" d="M162.7 15.5 C216.7 11.7, 273.7 12.4, 437.7 15 M161.8 13.2 C264.8 12.3, 366.4 13.5, 438.3 13.2 M438 14 C447.8 12.1, 450 16.7, 450.9 24.5 M437.8 14.4 C444.8 15.2, 448.8 18.7, 451.1 27.4 M450.3 24.1 C448.8 42.8, 450.1 58.9, 448 96 M450.3 26.3 C450.2 41.4, 449.5 55.1, 449 93.9 M450 94 C450.7 100, 444.6 108.1, 436.8 105.7 M451.1 92.5 C451.3 102.3, 445.7 106.1, 437.9 108 M436.9 106.3 C330.9 105.1, 222.8 106.5, 163.7 107.4 M438.4 106.8 C362.1 106, 284.5 105.6, 162 105.9 M162 106 C156.1 105.9, 152 99.9, 151.5 92.1 M160.3 104.4 C154.9 107.3, 149.9 102.9, 148.6 92.8 M148.6 92.5 C149.8 74.9, 150.6 53.4, 150.8 27.8 M150.2 93.5 C149.8 74.6, 149.1 56.1, 149.9 25.2 M150 26 C151.1 15.8, 155.6 13.1, 160.6 13.9 M151.2 26.9 C151.4 16.1, 153.1 12.4, 162 13.5 M162 14 C162 14, 162 14, 162 14 M162 14 C162 14, 162 14, 162 14"/><text class="sk-t sk-b" x="300" y="53.4" font-size="22" text-anchor="middle">the Transformer</text><text class="sk-t sk-cq" x="300" y="81.6" font-size="19.5" text-anchor="middle">2017: encoder + decoder</text><path class="sk-l3 sk-thick" d="M209.7 112.7 C190.6 125.3, 167 142.6, 104.9 187.5 M210.2 112.4 C168.3 140.9, 127.7 171.7, 104.9 188.9"/><path class="sk-l3" d="M103.4 187.9 C104.5 186.3, 106.2 183.5, 108.4 176.8 M104.2 187.9 C104.8 185.1, 106.1 182.7, 108.8 176.3"/><path class="sk-l3" d="M104.6 187.5 C106.8 188.1, 109.9 187.9, 116.7 187.1 M104.3 188.4 C107.4 188.1, 110.5 187.7, 116.8 187.1"/><path class="sk-f3" d="M26 194L182 194Q194 194 194 206L194 390Q194 402 182 402L26 402Q14 402 14 390L14 206Q14 194 26 194Z"/><path class="sk-l3" d="M26.3 195.7 C55.2 195.1, 87.6 196.5, 182.5 192.6 M25.1 194.2 C66.3 194.5, 106 193.5, 182 194 M182 194 C189.4 194.5, 195.1 197.1, 192 204.8 M182.8 193.4 C189.5 192, 196 197.8, 191.9 204.3 M195.5 206.4 C191.1 271.5, 190.9 339.4, 194.3 391.9 M193.8 207 C194 248.6, 194 291.4, 194.2 390.4 M194 390 C193.9 398.4, 191.2 404, 181.3 400.4 M194.6 388.9 C194.6 399.7, 188.3 403.4, 180.5 401.3 M183.2 401.5 C139.3 403, 95.8 401.3, 28.2 401.3 M182.3 402.9 C147.8 401.9, 114 402.3, 26.6 402.4 M26 402 C17.9 402.9, 15.9 398.1, 15.2 390.4 M24.5 400.6 C15.6 400.1, 12.6 398.1, 13.2 389.5 M12.9 388.8 C14.9 325.3, 11.6 262.5, 11.9 205.4 M14.9 389.9 C11.2 332.2, 12.4 271.9, 14.4 206.5 M14 206 C12.4 198.1, 19.3 195.9, 27.3 192.7 M12.6 204 C14.8 196.4, 20.5 192.9, 24.7 194.4 M26 194 C26 194, 26 194, 26 194 M26 194 C26 194, 26 194, 26 194"/><text class="sk-t sk-b" x="104" y="228" font-size="20" text-anchor="middle">encoder only</text><text class="sk-t sk-c3 sk-b" x="104" y="278" font-size="32" text-anchor="middle">BERT</text><text class="sk-t sk-cq" x="104" y="306" font-size="19.5" text-anchor="middle">2018</text><text class="sk-t" x="104" y="350" font-size="20" text-anchor="middle">fills in</text><text class="sk-t" x="104" y="376" font-size="20" text-anchor="middle">hidden words</text><path class="sk-l2 sk-thick" d="M299.1 112.6 C299 126.2, 300 144.1, 301.9 189.2 M299.5 111.4 C298.7 133.7, 298.1 153.3, 300.5 187.8"/><path class="sk-l2" d="M299.2 187.8 C299.3 185.1, 296.6 184.2, 292.9 176.7 M300 188.3 C297.7 184.8, 296.1 181.5, 293.6 176.7"/><path class="sk-l2" d="M300.3 187.4 C301.1 186.4, 302.6 182.8, 306.7 177.6 M300.1 188 C302.3 184.5, 304 180.7, 306.4 176.6"/><path class="sk-f2" d="M222 194L378 194Q390 194 390 206L390 390Q390 402 378 402L222 402Q210 402 210 390L210 206Q210 194 222 194Z"/><path class="sk-l2" d="M221.7 195.6 C254.2 194.2, 285.6 191.6, 379.4 194.3 M222.7 193.2 C275.3 194.2, 329 195.2, 377.7 192.9 M378 194 C387.4 192.4, 387.8 197.5, 389.6 205.1 M379.9 192.5 C386.1 193.9, 390.1 196.9, 389.7 206.3 M388.3 204.3 C389.3 255.8, 391.9 306.6, 388.2 391.8 M389.4 205.5 C387.3 250.2, 388 294.2, 389.1 390.9 M390 390 C389.1 396.3, 385.4 403.9, 377.8 403.5 M390.1 389.3 C390 396.1, 387.9 399.7, 380.3 403.5 M377.4 400.6 C317.4 404.8, 260.8 404, 224.1 403.3 M378.1 402.9 C323 403.6, 266.9 402.7, 220.9 403 M222 402 C216.1 404, 211.8 395.9, 210.9 388.4 M220.7 400.9 C213.3 402.1, 212.3 397.3, 209.8 390.2 M209.3 389.2 C208.3 318.1, 209.9 248.2, 209.4 207.4 M209.3 390.2 C210 324.1, 210.8 256.7, 210.9 205.6 M210 206 C210 195.9, 214.9 194.4, 221.5 195.9 M210.3 205.6 C210.2 196.8, 214.8 193.4, 224.5 195.4 M222 194 C222 194, 222 194, 222 194 M222 194 C222 194, 222 194, 222 194"/><text class="sk-t sk-b" x="300" y="228" font-size="20" text-anchor="middle">decoder only</text><text class="sk-t sk-c2 sk-b" x="300" y="278" font-size="32" text-anchor="middle">GPT</text><text class="sk-t sk-cq" x="300" y="306" font-size="19.5" text-anchor="middle">2018</text><text class="sk-t" x="300" y="350" font-size="20" text-anchor="middle">predicts the</text><text class="sk-t" x="300" y="376" font-size="20" text-anchor="middle">next word</text><path class="sk-l4 sk-thick" d="M388.4 112.4 C409.5 127.7, 430.6 141.6, 494.4 186.5 M391.1 112.5 C428 140.3, 466.5 168.3, 496.1 188.9"/><path class="sk-l4" d="M496.6 187.7 C493.5 187.4, 490.8 187.2, 482.9 187.4 M495.7 187.9 C491.4 187.5, 486.2 187, 483.3 187.2"/><path class="sk-l4" d="M496.1 187.3 C495.7 184.9, 494.4 182.9, 491.2 175.9 M495.9 187.6 C495.1 185.3, 493.8 183.3, 491.2 176.2"/><path class="sk-f4" d="M418 194L574 194Q586 194 586 206L586 390Q586 402 574 402L418 402Q406 402 406 390L406 206Q406 194 418 194Z"/><path class="sk-l4" d="M417.1 195.4 C448.8 197.3, 479.1 195.3, 571.9 196 M418 194.3 C453.2 194, 489.6 194.6, 573.3 194.1 M574 194 C581 194.8, 584.9 198, 587.1 205.5 M572.5 196 C582.8 195.7, 584.2 195.9, 587.5 208.3 M585.6 206.7 C582.6 276.8, 583.7 351.8, 586.5 391.7 M585 206.2 C587.7 251.8, 589.2 299.2, 586.3 389.2 M586 390 C584.3 398.6, 584 403.9, 574.3 402.3 M585.5 389.6 C585.4 397.5, 582.5 401, 574.9 400.8 M576 404.1 C531.1 402.1, 488.3 402.2, 420.1 400.9 M573.8 402.8 C529.5 403.2, 482.3 403.1, 417.5 401.3 M418 402 C409.8 400.6, 407.7 398.2, 406.6 390.7 M416.9 401.2 C411 404, 407 396.5, 406.4 390.8 M405.7 389.5 C406.1 347.8, 408.1 303.2, 407 205 M406 390.5 C406.1 316, 404.3 243.7, 405.1 206.9 M406 206 C407.7 198.1, 410.6 192.8, 420.1 194.8 M408 207.1 C405.7 197.1, 409.1 193.9, 419.2 196.4 M418 194 C418 194, 418 194, 418 194 M418 194 C418 194, 418 194, 418 194"/><text class="sk-t sk-b" x="496" y="228" font-size="20" text-anchor="middle">image patches</text><text class="sk-t sk-c4 sk-b" x="496" y="278" font-size="32" text-anchor="middle">ViT</text><text class="sk-t sk-cq" x="496" y="306" font-size="19.5" text-anchor="middle">2020</text><text class="sk-t" x="496" y="350" font-size="20" text-anchor="middle">reads a picture</text><text class="sk-t" x="496" y="376" font-size="20" text-anchor="middle">as words</text></svg><figcaption>In short: three families of models that grew from this paper.</figcaption></figure>

### What came after

The effect went far beyond translation. Some later models kept only one half, and some changed the input:

- **Encoder only.** BERT (2018) kept only the encoder stack and trained it to fill in hidden words. It became the standard model for understanding text. The [BERT series](/papers/bert/) explains it.
- **Decoder only.** GPT (2018) kept only the decoder stack with its causal mask, without the attention to an encoder, and trained it to predict the next token. Most of today's large language models have this form. They still use the same kinds of blocks: attention, feed-forward network, residual connections and layer norm.
- **Other inputs.** The Vision Transformer (2020) cut images into patches, treated each patch as a word and read them with an encoder. Images were on the list of §7. The [ViT series](/papers/vit/) explains it. The [SAM series](/papers/sam/) shows a large image model built on it, with the "local, restricted attention" of §7 in the form of windows.
- **Bigger.** Rows (C) of Table 3 said "bigger models are better". Later work turned that remark into a rule: scale the weights, the data and the compute together, and the loss falls in a predictable way.

The base model of this paper has 65 million weights. Its block design is still at the core of today's large language models, which are many times bigger.

> [!TIP] Try it yourself
> A parser predicts 12 phrases, and 9 of them are right. The true tree has 15. Compute precision, recall and F1.
>
> <details><summary>Show the answer</summary>
>
> $$P = 9/12 = 0.75$$ and $$R = 9/15 = 0.60$$. $$F_1 = 2 \times 0.75 \times 0.60 / 1.35 = 0.667$$, or 66.7.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **A tree can be written as a line of brackets.** So the same encoder and decoder can learn it.
> - **With only 40,000 sentences** the model got 91.3 F1, and 92.7 with about 17 million extra ones.
> - **It was not the best of all.** Table 4 lists 93.3 and 93.0 for two other parsers.
> - **What came next:** models with only the encoder, models with only the decoder, and the same blocks for other inputs, such as images.

## Check yourself

<details><summary>Why is parsing hard for a model that writes one token after the other?</summary>

Every bracket must close in the right order, and the output is much longer than the input.

</details>

<details><summary>What does "semi-supervised" mean here?</summary>

The training also used about 17 million sentences whose trees came from other parsers, not from people.

</details>

<details><summary>Which plan of the conclusion is still hard?</summary>

Writing less sequentially. Most decoders still write one token at a time.

</details>

**Next:** the appendix of the paper shows pictures of [what single heads look at](tr-inside-the-heads.md).

## The paper and the code

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.3, Table 4 and §7 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


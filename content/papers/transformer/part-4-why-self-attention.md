---
title: "Why Self-Attention? The Work"
description: "Three kinds of layers and three questions. We read Table 1 of the paper, derive the cost of each layer and check it against the counter of PyTorch."
part: 4.1
covers: "§4, Table 1 (column 1)"
date: 2026-10-18
tags: [transformer, attention, complexity, rnn, deep-learning]
---

You can cross a city on foot, by bus or by train. Which one is best depends on what you ask: how much does it cost, how long do you wait, how many changes are there?

Section 4 of the paper asks the same of three kinds of layers. A recurrent layer reads one word after the other. A convolutional layer looks at a small window of neighbours. A self-attention layer lets every word look at every other word. Why choose [attention](part-3-attention.md)? This page sets up the comparison and answers the first question, the cost.

## Three measures for a layer {§4}

> [!PAPER] · §4
> [![The first paragraph of Section 4, with recurrent and convolutional layers, one variable-length sequence of symbol representations and three desiderata highlighted](/img/papers/transformer/p4-intro.png)](/img/papers/transformer/p4-intro.png)
>
> **What it says:** the section compares "self-attention layers to the recurrent and convolutional layers commonly used for mapping one variable-length sequence of symbol representations $$(x_1, ..., x_n)$$ to another sequence of equal length $$(z_1, ..., z_n)$$". To motivate self-attention, the authors "consider three desiderata".
>
> **What it means:**
>
> Think of one layer as a machine on a conveyor belt. A row of $$n$$ vectors comes in, one vector for each word. A row of $$n$$ new vectors goes out, again one for each word. Each vector has $$d$$ numbers. In the base Transformer, $$d = 512$$. All three kinds of layer do this same job, so we can compare them fairly.
>
> The three candidates are three common ways to let words share information. A recurrent layer reads the words one by one and carries a memory. A convolutional layer looks at a small window of neighbours. A self-attention layer lets every word look at every other word at once.
>
> "Desiderata" is Latin for "things we want". The paper wants a layer that is cheap, that a computer can run in parallel, and that lets distant words affect each other easily. The rest of the section scores each layer on these three wishes.

> [!DEFINITION] Representation dimension $$d$$
> The number of values in the vector that stands for one word inside a layer. The base Transformer uses $$d = 512$$, so each word is a list of 512 decimal numbers. The paper also writes $$d_{\text{model}}$$ for it.

> [!DEFINITION] Sequence length $$n$$
> The number of tokens in the input. A token is one word or one piece of a word. The sentence "The cat sat on the mat." is 8 tokens for the tokenizer of the translation model that we use on this page.

> [!PAPER] · §4
> [![The first sentence of Section 4, with another sequence of equal length (z1, ..., zn), xi and zi in R to the d, and hidden layer in a typical sequence transduction encoder or decoder highlighted](/img/papers/transformer/p4-shapes.png)](/img/papers/transformer/p4-shapes.png)
>
> **What it says:** each layer maps $$(x_1, ..., x_n)$$ to "another sequence of equal length $$(z_1, ..., z_n)$$", with $$x_i, z_i \in \mathbb{R}^d$$, "such as a hidden layer in a typical sequence transduction encoder or decoder".
>
> **What it means:**
>
> $$x_i \in \mathbb{R}^d$$ says that each input is a list of $$d$$ real numbers. The same is true of each output. So in code, all three layers take a tensor of shape $$(n, d)$$ and give back a tensor of shape $$(n, d)$$. You could take one layer out of a network and put another kind in its place, and the layers around it would not notice.
>
> This is what makes the comparison fair. The layers differ only in how the $$n$$ positions share information inside. "A hidden layer in a typical ... encoder or decoder" says where such a layer lives: in the middle of a stack, like [one block of the Transformer](part-2-the-architecture.md). The paper compares one layer of each kind here, not whole models.

> [!PAPER] · §4
> [![The paragraphs of Section 4 that name the three measures: total computational complexity per layer, minimum number of sequential operations required, and the path length between long-range dependencies](/img/papers/transformer/p4-desiderata.png)](/img/papers/transformer/p4-desiderata.png)
>
> **What it says:** the three measures are "the total computational complexity per layer", the amount of parallel work "as measured by the minimum number of sequential operations required", and "the path length between long-range dependencies in the network". The authors add: "The shorter these paths ... the easier it is to learn long-range dependencies."
>
> **What it means:**
>
> The first measure is plain cost: how many multiplications one layer needs. The second is about waiting. Some steps must wait for the result of an earlier step, and no number of processors can make them go faster. A GPU has thousands of small cores, so a layer with few waiting steps uses the hardware well.
>
> The third measure is the most subtle. Take the sentence "The keys that the man left on the table are lost". The verb "are" must agree with "keys", eight words back. To learn this, the training signal must travel from "are" back to "keys" through the network. Each hop on the way can weaken the signal or add noise. A short path means a strong, clean signal.
>
> The last sentence cites earlier work on recurrent networks (reference [12]). It showed that gradients in long chains tend to vanish. We [test this claim ourselves](tr-waiting-steps-and-paths.md#the-path-between-two-words).

> [!DEFINITION] Sequential operation
> A step that cannot start before an earlier step ends. A recurrent network must compute the memory of word 1 before word 2, and word 2 before word 3. Such steps form a chain. The length of the chain sets a floor on the time, however many processors you have.

> [!DEFINITION] Path length
> The number of layers or steps that a signal crosses to go from one input position to one output position. For each pair, we take the shortest route. The paper then uses the longest of these routes over all pairs, the **maximum path length**.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="The three questions of Section 4: how much work, how much waiting, and how far apart two words are."><path class="sk-f1" d="M26 56L182 56Q194 56 194 68L194 302Q194 314 182 314L26 314Q14 314 14 302L14 68Q14 56 26 56Z"/><path class="sk-l1" d="M23.8 54.6 C59.1 57.4, 88.5 57.1, 180.3 54.6 M25.4 55.8 C79.5 57.7, 135.7 57.7, 181.9 55.2 M182 56 C189.1 54.6, 193.7 59.7, 194.5 69.7 M182.7 56.6 C192.4 55.5, 194.5 59.7, 194.7 70.2 M194 69.6 C195.4 141.7, 195.9 212.5, 193.7 303.7 M193.4 68.1 C191.5 131.2, 192.6 193, 194.3 302.7 M194 302 C192.6 309.7, 189.1 313.9, 180.7 316.2 M195.3 302.6 C192.9 308.7, 187.5 315, 179.7 311.7 M182.2 313.5 C126.1 316, 66.5 314.3, 28.2 315.3 M181 315 C144.6 313.3, 106 313.7, 27 313.8 M26 314 C19.6 315.8, 16 309.5, 12.3 300.6 M27.5 312.3 C18.5 316.1, 13 311.1, 16.3 303.2 M13.6 303.4 C15.6 222.8, 15.3 148.2, 14.4 69.1 M13.6 301.1 C12 214.8, 12.4 129.1, 14.3 68.5 M14 68 C14.7 61.7, 18.5 54.4, 27.3 54 M14.8 69.6 C15.5 59.3, 18.8 56.8, 27.6 57.7 M26 56 C26 56, 26 56, 26 56 M26 56 C26 56, 26 56, 26 56"/><text class="sk-t sk-c1 sk-b" x="104" y="92" font-size="23" text-anchor="middle">work</text><text class="sk-t" x="104" y="268" font-size="19.5" text-anchor="middle">How many</text><text class="sk-t" x="104" y="292" font-size="19.5" text-anchor="middle">multiplications?</text><path class="sk-f2" d="M222 56L378 56Q390 56 390 68L390 302Q390 314 378 314L222 314Q210 314 210 302L210 68Q210 56 222 56Z"/><path class="sk-l2" d="M222.9 57.9 C252.6 54, 286.1 54.9, 377.6 57.3 M221.8 55 C280.4 54.5, 337.4 56.1, 378.4 54.9 M378 56 C387.8 54.1, 390 58.7, 390.9 66.5 M377.8 56.4 C384.8 57.2, 388.8 60.7, 391.1 69.4 M390.2 66.4 C390.1 124.2, 391.2 179.9, 388.3 303.7 M390.2 68.2 C390.4 120.1, 389.8 170.6, 389.2 301.9 M390 302 C390.7 308, 384.6 316.1, 376.8 313.7 M391.1 300.5 C391.3 310.3, 385.7 314.1, 377.9 316 M376.6 314.4 C317.6 313.3, 255.9 315.1, 224.2 315.7 M378.6 315 C335.5 314.3, 290.7 313.8, 222 313.9 M222 314 C216.1 313.9, 212 307.9, 211.5 300.1 M220.3 312.4 C214.9 315.3, 209.9 310.9, 208.6 300.8 M208.8 300.7 C208.9 233.9, 209.6 163.9, 210.7 69.5 M210.2 301.6 C209.3 236.1, 208.7 171.1, 209.9 67.4 M210 68 C211.1 57.8, 215.6 55.1, 220.6 55.9 M211.2 68.9 C211.4 58.1, 213.1 54.4, 222 55.5 M222 56 C222 56, 222 56, 222 56 M222 56 C222 56, 222 56, 222 56"/><text class="sk-t sk-c2 sk-b" x="300" y="92" font-size="23" text-anchor="middle">waiting</text><text class="sk-t" x="300" y="268" font-size="19.5" text-anchor="middle">How many steps</text><text class="sk-t" x="300" y="292" font-size="19.5" text-anchor="middle">must wait?</text><path class="sk-f3" d="M418 56L574 56Q586 56 586 68L586 302Q586 314 574 314L418 314Q406 314 406 302L406 68Q406 56 418 56Z"/><path class="sk-l3" d="M417.7 56.7 C450.4 54.7, 479.3 56.8, 574.9 55.5 M418.2 56.4 C479.1 55.5, 541.2 56.5, 574.9 56.9 M574 56 C582.1 58, 586.3 62.1, 587.3 67.7 M573 56.1 C582.2 53.9, 588.1 61.7, 587.6 68.7 M586.5 66.9 C588.6 153.5, 586.6 240.9, 586.6 303.7 M585.2 68.4 C584.1 155.7, 583.7 243.7, 585.9 301.1 M586 302 C584.3 310.8, 580.2 313.8, 572.9 315.6 M587 302.8 C584.6 311.9, 583.9 313.2, 576.1 315.3 M575.5 315.3 C540.3 314.6, 507.7 315.6, 420.2 311.8 M574 315 C526.3 313.1, 477.6 313.9, 417.1 314.1 M418 314 C408.3 312, 408 310.6, 406.4 304 M417.4 312.4 C411.4 314.5, 406.8 310.7, 406.1 303.5 M407.6 301.7 C402.2 241.4, 403.9 183.4, 407 66.2 M406.8 302.1 C406.5 210.7, 406.8 119.5, 405.5 68.1 M406 68 C407.5 58.4, 408.2 55.8, 418.4 57.8 M407.7 68.2 C407.2 62, 412.5 57.1, 416.4 58.2 M418 56 C418 56, 418 56, 418 56 M418 56 C418 56, 418 56, 418 56"/><text class="sk-t sk-c3 sk-b" x="496" y="92" font-size="23" text-anchor="middle">distance</text><text class="sk-t" x="496" y="268" font-size="19.5" text-anchor="middle">How many hops</text><text class="sk-t" x="496" y="292" font-size="19.5" text-anchor="middle">between words?</text><path class="sk-f1" d="M53 122L69 122Q72 122 72 125L72 141Q72 144 69 144L53 144Q50 144 50 141L50 125Q50 122 53 122Z"/><path class="sk-l1" d="M51.7 121.7 C55.1 123.6, 59.8 122.8, 67.3 123.7 M53.5 121.7 C55.9 121.4, 59.7 121.7, 68.3 122.5 M69 122 C69.4 123.5, 72.6 124.1, 73.7 125.8 M67.1 121.9 C72.7 121.6, 72.4 120.7, 74 124.9 M72.7 124.4 C70.5 128.1, 72.7 135.5, 71.3 142.6 M72 125.5 C71.4 130.4, 72.9 136, 72.6 141.1 M72 141 C72.3 142.2, 73.1 146, 68 143 M72.9 139.7 C72.9 141.5, 70 142.2, 68.2 144.7 M68.9 145.7 C64.1 142.5, 61.9 142.5, 54.7 142.7 M68.5 144.8 C64.3 144.1, 58.1 144, 53.2 144.1 M53 144 C49.8 144.4, 51.9 142, 49.2 142.5 M53.6 142.5 C52.8 143.7, 51.8 143.5, 51.5 140.2 M50.8 141.7 C50.8 138.8, 49.8 133, 51.3 123.7 M49.6 141.6 C50.8 136.5, 50.1 131.3, 49.2 125.8 M50 125 C52 122, 50.2 122.5, 55.2 121.3 M52.1 124.5 C51.1 123.8, 51.8 120.7, 54.9 121.9 M53 122 C53 122, 53 122, 53 122 M53 122 C53 122, 53 122, 53 122"/><path class="sk-f1" d="M81 122L97 122Q100 122 100 125L100 141Q100 144 97 144L81 144Q78 144 78 141L78 125Q78 122 81 122Z"/><path class="sk-l1" d="M82.3 120.8 C84.6 122.7, 89 122.8, 96.4 122.3 M81.8 122.8 C85.5 122.7, 89.4 122.4, 96.7 122.2 M97 122 C100.1 123, 100.8 123.1, 102 127 M98.7 121.7 C97 123.3, 98.6 121.7, 102.5 124.1 M100.9 124.9 C100.4 129.5, 99.6 133.6, 101.5 142.6 M100.8 125.7 C100.1 129.6, 100 134.2, 99.5 140.3 M100 141 C97.9 145, 100.7 143.8, 96.2 144.9 M100.7 142 C98.3 143.1, 100.1 146.4, 98.4 144 M95.7 142.9 C91.1 145.6, 89.8 144.9, 82.7 143.1 M97.7 144.8 C90.2 144.7, 84.6 144, 80.5 144.3 M81 144 C78.4 142.5, 79.9 144.7, 76 141.9 M82.7 142.6 C81.2 142.9, 75.7 143.3, 75.8 142.8 M78 142.6 C77.2 134.8, 77.2 129.3, 79.6 124.1 M78.1 140.4 C77.5 138.2, 77.6 134.1, 78.6 124.7 M78 125 C76 122.5, 79.2 123.2, 80.5 123.2 M76.1 123.8 C78.9 122.6, 78.1 123.3, 81.3 119.7 M81 122 C81 122, 81 122, 81 122 M81 122 C81 122, 81 122, 81 122"/><path class="sk-f1" d="M109 122L125 122Q128 122 128 125L128 141Q128 144 125 144L109 144Q106 144 106 141L106 125Q106 122 109 122Z"/><path class="sk-l1" d="M109.3 123.4 C110.6 122.1, 114.8 123.2, 125.4 120.9 M108.3 122.2 C113.3 122.6, 117.2 121.9, 125 122 M125 122 C126.4 122.5, 129.1 122.1, 126 123.8 M125.8 121.4 C126.5 120, 130 122.8, 125.9 123.3 M129.2 125.3 C126.7 130.5, 126.5 138, 128.2 142.5 M127.9 125.8 C128.5 128.7, 128.5 132.5, 128.1 141.3 M128 141 C127.9 143.4, 128.2 146, 124.3 142.4 M128.6 139.9 C128.6 144.7, 125.3 145.4, 123.5 143.3 M126 143.6 C121.6 144.7, 117.6 143.3, 110.7 143.5 M125.3 144.8 C121 143.6, 117.5 143.9, 109.5 144.4 M109 144 C106.9 144.9, 107.9 143.1, 107.2 141.4 M107.5 142.6 C104.6 142.1, 104.6 143.1, 105.2 140.5 M105.1 140.1 C107.1 133.9, 104.5 128.5, 104.3 124.5 M106.7 140.9 C105.5 136.7, 106.4 130.5, 106.3 125.4 M106 125 C104.4 123.1, 108.3 123.9, 110.3 120.7 M104.6 123 C106.8 121.4, 109.5 120.9, 107.7 122.4 M109 122 C109 122, 109 122, 109 122 M109 122 C109 122, 109 122, 109 122"/><path class="sk-f1" d="M137 122L153 122Q156 122 156 125L156 141Q156 144 153 144L137 144Q134 144 134 141L134 125Q134 122 137 122Z"/><path class="sk-l1" d="M136.2 122.5 C140.1 121.1, 144 123.2, 154.5 123 M136.6 121.5 C141.2 122.6, 145.1 121.4, 153.4 121.8 M153 122 C157.1 122, 157.4 121.1, 154.4 125 M153 121.2 C155.9 121.7, 156.2 123.8, 154.3 122.6 M157.4 125.8 C156.5 128.3, 156.9 132.5, 154.9 142.5 M156.7 124.2 C155.4 131.1, 155.6 137.2, 156.8 140.5 M156 141 C157.9 141.7, 155.8 143.8, 152.4 144.3 M156.5 142.2 C153.9 141.3, 155.4 144.5, 153.7 142.6 M152.7 144.3 C148.6 143.8, 141.9 145.3, 138.7 143.9 M152.8 144.7 C148.6 144.3, 145.7 143.9, 136.7 144.5 M137 144 C135.4 143, 135.8 141.5, 134 140.9 M136.6 142.7 C133 146.4, 133.5 142.9, 134.7 143.2 M132.3 141 C133.5 136.6, 135.4 131.2, 132.6 124.9 M133.5 141.4 C133.9 136.7, 133.8 133.3, 134 124.4 M134 125 C132.8 123.6, 132.9 120.2, 135.6 122.6 M133 126.7 C134.7 125.3, 135.8 123.6, 139.2 120.2 M137 122 C137 122, 137 122, 137 122 M137 122 C137 122, 137 122, 137 122"/><path class="sk-f1" d="M53 150L69 150Q72 150 72 153L72 169Q72 172 69 172L53 172Q50 172 50 169L50 153Q50 150 53 150Z"/><path class="sk-l1" d="M51.2 149.6 C57.5 148.5, 57.8 151.6, 68 149.6 M52.9 150.6 C57 150.5, 62.8 150.6, 69.8 149.6 M69 150 C71.4 149.5, 73.7 152.5, 70.8 154.2 M68.1 149 C73.3 151.5, 70.5 152.8, 70.8 154.9 M73.7 154.3 C70.9 157.7, 71.8 158.5, 73.2 170.5 M71.7 152.3 C71.8 158.3, 72 163.5, 71.7 169.5 M72 169 C71.5 172.5, 71.3 174, 68.5 174.2 M72.3 168.1 C72.3 170.9, 68.5 171.6, 66.9 169.9 M67.5 173 C63.6 171.4, 57.7 172.1, 54.7 172.2 M68.3 172.7 C64.3 172.9, 60.2 171.8, 53.7 172.6 M53 172 C52 173.5, 51.8 172.2, 48.9 168.4 M53.8 170.8 C49.5 173.6, 50.5 170.7, 52.1 168.8 M51.1 169.9 C51.8 163.8, 51.2 161.9, 48.9 153.3 M50.1 168.1 C50.3 163.2, 49.3 157.7, 49.6 153 M50 153 C49.2 152.2, 49.9 149, 53.4 148.1 M49.4 154 C50.5 152.1, 50.1 149.2, 53.6 150.9 M53 150 C53 150, 53 150, 53 150 M53 150 C53 150, 53 150, 53 150"/><path class="sk-f1" d="M81 150L97 150Q100 150 100 153L100 169Q100 172 97 172L81 172Q78 172 78 169L78 153Q78 150 81 150Z"/><path class="sk-l1" d="M81.8 148.6 C83.5 151.5, 87 148.5, 97.1 151.7 M81.2 150 C86.6 150.1, 90.6 149.6, 96.4 149.4 M97 150 C97.7 149, 101.9 151.5, 99.2 151 M95.3 148.7 C97.7 148.1, 101.8 148.8, 99.2 154.1 M98.4 154.7 C100.7 158.7, 98.7 162.9, 99.9 170.5 M100.5 152.4 C100.5 157.4, 100.9 161.7, 100.4 168.8 M100 169 C101.5 170.9, 98.9 171.7, 96.7 171.7 M100.2 170.4 C97.6 172.5, 98.7 170.6, 97.1 174.2 M97.8 173.7 C90.6 170.5, 85.5 170.6, 82.7 172.6 M97.5 172.7 C91.9 171.8, 86.6 171.7, 80.9 172.7 M81 172 C80.5 171.5, 79.8 170.6, 80.1 167.9 M83 170.9 C77.9 172.8, 79.4 170.5, 76.4 171.5 M78.3 167.4 C78.2 166.4, 78.5 161.1, 77.3 153.7 M78.6 168.6 C78.7 165, 78.5 160.5, 77.3 153.7 M78 153 C77.6 152.7, 78.9 149.7, 83.1 150 M77.8 153.3 C78.4 151, 81.5 151.8, 80 148.7 M81 150 C81 150, 81 150, 81 150 M81 150 C81 150, 81 150, 81 150"/><path class="sk-f1" d="M109 150L125 150Q128 150 128 153L128 169Q128 172 125 172L109 172Q106 172 106 169L106 153Q106 150 109 150Z"/><path class="sk-l1" d="M108.8 151.3 C113 150.5, 116.3 148.5, 126.1 150.2 M109.5 149.3 C114.5 150, 120.3 150.8, 124.7 149.2 M125 150 C128.4 148.4, 125.8 150.5, 127.6 152.1 M126.9 148.5 C127.1 149.9, 128.1 149.9, 127.7 153.3 M126.7 151.7 C127.1 156.6, 129.2 161, 126.6 170.5 M127.5 152.6 C127.1 156.6, 127.6 160, 127.3 169.7 M128 169 C127.1 169.3, 126.4 173.9, 124.8 173.5 M128.1 168.3 C128 169.1, 128.9 169.7, 127.3 173.5 M124.5 170.9 C117.6 173.6, 113.3 173, 110.7 173 M125 172.7 C119.5 172.5, 113.1 171.7, 108.1 172.8 M109 172 C109.1 174, 107.8 168.9, 106.9 167.4 M107.7 170.9 C106.3 172.1, 108.3 170.3, 105.8 169.2 M105.4 168.3 C104.6 162.4, 105.9 157.4, 105.6 154.1 M105.5 169.1 C105.3 163.5, 106 156.8, 106.7 152.7 M106 153 C106 148.9, 107.9 150.4, 108.5 151.9 M106.3 152.6 C106.2 149.8, 107.8 149.4, 111.5 151.4 M109 150 C109 150, 109 150, 109 150 M109 150 C109 150, 109 150, 109 150"/><path class="sk-f1" d="M137 150L153 150Q156 150 156 153L156 169Q156 172 153 172L137 172Q134 172 134 169L134 153Q134 150 137 150Z"/><path class="sk-l1" d="M135.7 150.3 C138.9 149.9, 142.1 148.9, 151.7 148.8 M137.9 150.4 C142.3 150, 148.1 150.3, 153.1 150.7 M153 150 C154.7 147.9, 154.1 149.5, 155.9 153.3 M154 148.3 C156.5 151.6, 154.4 150.9, 156.1 152.5 M154.9 152.1 C156.9 157.9, 156.1 159, 156.8 170.4 M156.3 152.7 C155.8 159, 156.5 166.4, 156 169 M156 169 C157.1 172.1, 154 171.7, 152.9 171 M155.9 170.6 C158.4 170.7, 154 173.8, 152.4 172.9 M151.3 171.6 C151.3 172.7, 147.6 171.4, 138.7 173.4 M152.6 172.7 C147.1 171.3, 141.4 171.6, 137.1 172.9 M137 172 C133.2 172, 135.7 171.7, 133.7 166.9 M136.9 171 C134.7 171.3, 132.2 170.1, 135.2 166.8 M132.6 169.3 C134.5 165.1, 133.2 156.6, 133.9 154.5 M134 169.6 C133.7 165.2, 133.4 159.6, 134.3 153.4 M134 153 C134.5 149.5, 137 151.1, 138.3 149.4 M134.7 151.9 C134.1 148.6, 134.1 152, 137.9 149.2 M137 150 C137 150, 137 150, 137 150 M137 150 C137 150, 137 150, 137 150"/><path class="sk-f1" d="M53 178L69 178Q72 178 72 181L72 197Q72 200 69 200L53 200Q50 200 50 197L50 181Q50 178 53 178Z"/><path class="sk-l1" d="M54.3 177.4 C56.4 176.9, 59.3 176.9, 68.7 178.9 M52.4 177.8 C60 177.5, 65.8 177.3, 69.5 178.5 M69 178 C69 179.8, 70.4 181, 72.3 182.5 M69.2 176.1 C68.9 176.3, 73.7 179.9, 72.6 179.8 M71.2 180.6 C71.2 186.9, 71 191.4, 71.5 198.4 M71.4 180.9 C72.1 186.1, 71.2 192.7, 72.6 196.2 M72 197 C70.7 198.4, 69.5 201.9, 69 200.9 M71.8 196.5 C71.7 200.3, 72.2 200.9, 70.6 200.2 M69.6 200.3 C66.2 200.3, 63.4 201.8, 54.7 198.3 M69.8 200.7 C66 200, 62.2 199.6, 52.4 199.2 M53 200 C49.7 198.1, 51.7 198, 48.5 198.7 M54 199.1 C51.2 198.5, 49.2 197.9, 47.6 197.5 M51.4 198.2 C48.9 192.2, 48.6 187.3, 50.2 179.4 M50.6 196.4 C49.7 191.7, 50.2 184, 50 180.3 M50 181 C50.9 178, 49.6 179.8, 51.6 179.4 M51.1 179.2 C49.9 180.5, 53.4 177.6, 52.3 179.9 M53 178 C53 178, 53 178, 53 178 M53 178 C53 178, 53 178, 53 178"/><path class="sk-f1" d="M81 178L97 178Q100 178 100 181L100 197Q100 200 97 200L81 200Q78 200 78 197L78 181Q78 178 81 178Z"/><path class="sk-l1" d="M81.3 176.5 C85.9 176.4, 88.6 177.3, 97.8 177.5 M80.7 177.1 C84.6 177.5, 87.3 178.5, 97.9 178.3 M97 178 C99.7 179.3, 98.6 180, 100.7 179.3 M96.3 175.8 C98.3 178, 100 181, 101 179 M99.4 181.1 C101.1 184.8, 101.4 189.5, 101.7 198.4 M100.1 181 C99.1 185.3, 100.1 191, 99.6 197.2 M100 197 C100.7 196.8, 97.1 199.7, 97.2 198.4 M99.6 198.7 C102.1 196.9, 97.3 199.9, 95.7 199.5 M96.3 201 C93.2 199.4, 87.7 200.2, 82.7 198.7 M97.3 200.7 C93.6 200.6, 88.7 199.5, 81.4 199.3 M81 200 C78.3 200.6, 79.7 200.8, 79.7 198.2 M83.2 199.1 C79.6 197.7, 78.1 197.7, 77 195.1 M78.6 195.6 C79.2 191.4, 79.9 190, 78.5 179.8 M77.4 196.9 C78.1 191.7, 77.7 188.6, 77.7 181 M78 181 C79.3 178.6, 78.6 176.1, 81.4 176.9 M79.6 182.9 C77.8 179.3, 79.7 180.3, 78.7 177.7 M81 178 C81 178, 81 178, 81 178 M81 178 C81 178, 81 178, 81 178"/><path class="sk-f1" d="M109 178L125 178Q128 178 128 181L128 197Q128 200 125 200L109 200Q106 200 106 197L106 181Q106 178 109 178Z"/><path class="sk-l1" d="M108.2 179.1 C111.9 179.3, 114.3 177.7, 123.4 179.6 M109 178.3 C112.4 177.4, 116.9 178, 124.5 178 M125 178 C126 178.8, 126.9 179, 129.1 180.5 M123.5 180 C127.8 179.7, 126.2 176.9, 129.5 183.3 M127.6 181.5 C127 185.8, 127.9 193.9, 128.4 198.4 M127.2 181.1 C127.9 184.5, 129 189.3, 128.2 196.4 M128 197 C126.3 199.6, 129 201.9, 125.3 200.3 M127.5 196.6 C127.4 198.5, 127.5 199, 125.9 198.8 M126.6 201.7 C120.2 198.9, 115.5 199, 110.7 199.1 M124.8 200.7 C121.2 199.5, 115.2 199.4, 108.6 199.4 M109 200 C106.8 198.6, 107.7 199.2, 106.6 197.7 M107.9 199.2 C108 202, 107 197.5, 106.4 197.8 M105.8 196.6 C105.6 194.1, 107.2 189.1, 106.8 180.2 M106 197.4 C106.5 190.2, 105.2 184.9, 105.3 181.7 M106 181 C107.7 179.1, 107.6 176.8, 111.1 178.8 M108 182.1 C105.7 178.1, 106.1 177.9, 110.2 180.4 M109 178 C109 178, 109 178, 109 178 M109 178 C109 178, 109 178, 109 178"/><path class="sk-f1" d="M137 178L153 178Q156 178 156 181L156 197Q156 200 153 200L137 200Q134 200 134 197L134 181Q134 178 137 178Z"/><path class="sk-l1" d="M135.2 178.2 C141.3 178.3, 143.6 177.7, 152.4 178.2 M137.3 177.6 C140.3 177.4, 144.8 177.4, 152.8 177.8 M153 178 C156.7 178.3, 155.2 178, 157.5 181.7 M155 179.8 C157.2 176.4, 157.5 178, 158 182.5 M155.9 182 C156.8 187.2, 154.8 191.9, 155.1 198.4 M156 181.3 C156.2 183.7, 155.7 187.5, 155.1 197.4 M156 197 C156.3 198, 156.6 199.6, 153.4 202.2 M155.4 198.9 C157.7 200.1, 152.6 198.1, 151.1 198.1 M153.4 198.8 C147.2 201.6, 143.3 201, 138.7 199.5 M152.3 200.7 C147.1 199.7, 143.4 198.9, 137.6 199.5 M137 200 C135.4 201.1, 135.6 197.5, 133.4 197.2 M137.1 199.3 C136.5 201.2, 136 197.3, 135.8 195.5 M132.9 197.5 C135.5 190, 134.6 185.4, 135.1 180.6 M134.6 196.1 C133.2 192, 134.4 187.7, 134.7 180.6 M134 181 C136.1 179.7, 136.6 177.5, 136.5 176.3 M132 181.4 C133.5 176.9, 137.4 175.5, 136.6 178.1 M137 178 C137 178, 137 178, 137 178 M137 178 C137 178, 137 178, 137 178"/><path class="sk-f1" d="M53 206L69 206Q72 206 72 209L72 225Q72 228 69 228L53 228Q50 228 50 225L50 209Q50 206 53 206Z"/><path class="sk-l1" d="M53.8 205.3 C55.3 205.8, 60.9 206.1, 69.5 204.8 M53.6 206.7 C57.9 206.7, 62.4 206.2, 69.2 205.6 M69 206 C71 205.8, 71.5 205, 73.9 210.9 M70.2 207.5 C69.6 206.1, 71.8 207, 74.4 209.7 M72.1 210.5 C71.2 213, 73.2 217.9, 73.3 226.3 M72.8 209.4 C72.9 214, 72.6 220.2, 71.8 224.6 M72 225 C69.9 228.8, 72.1 229.8, 69.5 227.6 M71.2 224.8 C71 224.7, 70.8 230.2, 69.2 230.4 M68.1 227.5 C62.2 229.1, 59.2 227.8, 54.7 227.9 M69.6 228.6 C62.7 228.4, 57.9 228.6, 52.8 227.6 M53 228 C51.9 227.1, 51.6 228.3, 48.2 224.7 M54.3 227.4 C52.9 228.4, 47.9 225, 48.2 226.2 M51.7 226.5 C49.9 220.7, 49.9 212.6, 51.4 209 M49.4 224.6 C49.6 221.7, 49.8 218.5, 50.4 209.3 M50 209 C48.1 208.2, 49.3 206.2, 54.2 206.2 M48.4 208.7 C49.4 208.8, 51.7 206.1, 51 203.9 M53 206 C53 206, 53 206, 53 206 M53 206 C53 206, 53 206, 53 206"/><path class="sk-f1" d="M81 206L97 206Q100 206 100 209L100 225Q100 228 97 228L81 228Q78 228 78 225L78 209Q78 206 81 206Z"/><path class="sk-l1" d="M80.8 204.4 C84.8 204.8, 86.6 206, 98.5 206.9 M80.2 206.1 C85.8 206.6, 90.3 205.7, 97.6 205.4 M97 206 C97.3 205.3, 99.7 208.4, 97.9 207.6 M97.3 207.3 C99 207.8, 98.1 208, 97.8 209 M100.4 207.4 C101 214, 100.1 222.4, 100 226.3 M99.8 209.6 C99.5 213.2, 99.3 218.5, 100.5 225.6 M100 225 C100 227.1, 99.7 227.6, 97.7 229.5 M99.1 227.1 C101.4 226.3, 100.9 229.3, 99.4 229.8 M98.4 228.2 C92.7 228.3, 87 226.3, 82.7 228.3 M97.1 228.6 C90.3 227.3, 84.4 228.6, 81.8 227.7 M81 228 C80.4 229.6, 79.6 226.6, 79.4 224.2 M79 227.4 C81.3 227.6, 76.8 224.8, 77.6 223.8 M78.9 223.9 C76.7 219.9, 77.7 215.3, 79.7 209.4 M77.9 225.1 C78 220.2, 77.3 214.9, 78.1 208.3 M78 209 C76.5 208.8, 78.3 206.9, 79.6 208.1 M76.9 208 C77.2 207.6, 78 203.7, 82.5 206.6 M81 206 C81 206, 81 206, 81 206 M81 206 C81 206, 81 206, 81 206"/><path class="sk-f1" d="M109 206L125 206Q128 206 128 209L128 225Q128 228 125 228L109 228Q106 228 106 225L106 209Q106 206 109 206Z"/><path class="sk-l1" d="M107.7 207 C110.7 207.7, 115.9 206.4, 124.1 205.5 M108.5 205.4 C113.6 206.6, 118.2 206.9, 124.2 205.2 M125 206 C128 204.8, 128 207.4, 126.2 208.8 M124.5 207.1 C128.4 204.5, 129.4 209.1, 126.3 208.2 M128.6 207.9 C127.4 215.4, 127 220.4, 126.7 226.3 M128.6 209.7 C128.2 212.4, 128.2 216.7, 127.4 224.8 M128 225 C130 225.5, 127.2 229.8, 125.8 227 M127 225 C126.7 227.9, 126 228.3, 124.6 229.1 M125.2 228.9 C119.7 227.4, 114.8 228.2, 110.7 228.7 M124.6 228.6 C121.1 227.9, 117.2 228.5, 109 227.8 M109 228 C109 227.7, 107.5 225, 106.2 223.7 M108.2 227.5 C104.7 226.8, 105.7 224.6, 107 226.5 M106.1 224.9 C106.6 219, 105 214.5, 104.5 209.8 M106.5 225.6 C106 222, 106.1 217.7, 105.7 209 M106 209 C105 204.9, 107.3 207.7, 109.3 205.6 M105.3 207.3 C105.1 206.4, 109.4 206.4, 108.9 204.4 M109 206 C109 206, 109 206, 109 206 M109 206 C109 206, 109 206, 109 206"/><path class="sk-f1" d="M137 206L153 206Q156 206 156 209L156 225Q156 228 153 228L137 228Q134 228 134 225L134 209Q134 206 137 206Z"/><path class="sk-l1" d="M138.3 206.1 C140.2 207.1, 145.2 206.9, 153.1 207.6 M136.8 206.5 C143.2 206.1, 147.8 205.9, 152.6 206.7 M153 206 C154.3 204.3, 156.3 206.4, 154.6 210 M151.6 206.8 C152.8 206.3, 155.7 205, 154.7 207.4 M156.9 208.4 C157.2 213.2, 157.4 218.4, 156.9 226.3 M155.6 209.8 C156.6 213.3, 156.7 216.8, 156.1 225.8 M156 225 C155.6 228.3, 154.8 227.6, 153.9 228.9 M154.8 222.9 C157.1 229.5, 156.2 227.4, 154.8 228.4 M151.9 229.6 C146.7 227, 139.1 227.1, 138.7 229.1 M152.1 228.6 C148.8 228.6, 143.7 228.5, 136.3 227.9 M137 228 C133.1 230.1, 135.5 227.7, 133.1 223.1 M137.3 227.6 C133.1 226, 134.7 229.5, 136.4 224.1 M133.2 225.8 C133 221.7, 132.4 217.2, 132.8 210.2 M133.3 224.4 C134.4 218.7, 133.5 214.1, 133.4 209.7 M134 209 C133.4 205.5, 136.3 204, 139.1 207.5 M133.7 211 C132.9 205.2, 135.7 204, 135.3 207.1 M137 206 C137 206, 137 206, 137 206 M137 206 C137 206, 137 206, 137 206"/><path class="sk-f2" d="M236 200L262 200Q268 200 268 206L268 232Q268 238 262 238L236 238Q230 238 230 232L230 206Q230 200 236 200Z"/><path class="sk-l2" d="M236.3 199 C243.1 200.2, 245.8 201, 263.5 200.2 M236.1 199.9 C245.7 200.1, 253.6 199.2, 261.9 200.6 M262 200 C268 202.1, 268.6 200.4, 267 208.2 M264.2 200.6 C265.2 202, 265.9 201.1, 267.2 203.7 M269.4 205.8 C267.4 214.8, 268.4 223.4, 267.5 233.6 M268.5 205 C267.4 216.5, 267.8 226, 268.9 232 M268 232 C269.6 235.7, 265.3 239.8, 263 236.4 M266.7 232.2 C266.4 235.1, 264.3 236.5, 260.9 237.7 M263.5 236.5 C255.5 240, 249.9 239.2, 238.1 239.8 M262.5 238.8 C254.4 237.3, 247.1 238.5, 236.3 238 M236 238 C230.7 238.2, 231.5 235.1, 227.9 234 M237.5 237.6 C230.6 240.3, 231.6 238.3, 228.8 233.8 M228.1 229.8 C231.2 225.6, 231.5 223.2, 228.8 208 M229.9 231.9 C231 224.8, 230.9 218.7, 231 205.5 M230 206 C229.8 201.1, 229.9 198.7, 235.5 199 M230.2 207.3 C228.8 204.1, 231 200.6, 237.8 198.9 M236 200 C236 200, 236 200, 236 200 M236 200 C236 200, 236 200, 236 200"/><text class="sk-t sk-b" x="249" y="225.8" font-size="20" text-anchor="middle">1</text><path class="sk-f2" d="M286 168L312 168Q318 168 318 174L318 200Q318 206 312 206L286 206Q280 206 280 200L280 174Q280 168 286 168Z"/><path class="sk-l2" d="M285.1 165.8 C290.5 167.5, 297.4 169.6, 310.4 166.5 M286.5 167.1 C295.6 168.1, 305.9 168.8, 312.4 168.4 M312 168 C316.3 169.6, 318.8 171.8, 317.4 173 M313.3 168.4 C316.7 166.7, 319.3 170.1, 317.6 176 M319.7 174.4 C319.8 184.1, 317.1 188.1, 315.9 201.6 M317.3 173.2 C317.8 183.2, 318.3 191.3, 317.6 199 M318 200 C317.2 202.1, 314.9 205.5, 313.2 206.3 M316.6 198.1 C318.8 204.7, 316.5 203.5, 313.1 205 M312 205.4 C304.1 207.5, 299.3 205.9, 288.1 203.9 M311.9 206.7 C303.7 206.1, 294.7 206.4, 285.4 206.2 M286 206 C281.2 204.3, 281.5 205.9, 281.1 201.5 M284.2 205.7 C281 207.5, 277.5 206.1, 280.2 199.5 M281.4 199 C279.1 192, 280.7 180.2, 279.2 172.1 M280.6 200.5 C279.3 190.3, 280.3 180.9, 280.6 174.4 M280 174 C280.2 169.6, 281 167.4, 287.2 168.9 M280.6 174.6 C278.6 170.9, 284.4 166.2, 286.2 169.6 M286 168 C286 168, 286 168, 286 168 M286 168 C286 168, 286 168, 286 168"/><text class="sk-t sk-b" x="299" y="193.8" font-size="20" text-anchor="middle">2</text><path class="sk-f2" d="M336 136L362 136Q368 136 368 142L368 168Q368 174 362 174L336 174Q330 174 330 168L330 142Q330 136 336 136Z"/><path class="sk-l2" d="M333.8 137.1 C342.4 134.2, 344.6 137.5, 361.8 137.1 M336.9 136.4 C345.6 136.1, 356 136.1, 362.8 136.1 M362 136 C364.7 137.1, 369.1 138.8, 367.8 142.2 M362.5 136.1 C368.1 136.4, 367.5 139.2, 368.1 143.2 M370 143 C367.7 148.9, 370.1 152.8, 368.7 169.5 M368.3 141.4 C368.8 149.9, 367.3 156.5, 368.4 168.2 M368 168 C369.2 172.9, 364.4 175.7, 363.3 176.1 M366.4 168.4 C366.1 174.3, 363.6 175.6, 360.2 172.3 M360.4 174.3 C357.1 174.3, 348.8 171.9, 338.1 172.4 M361.3 174.7 C353.1 174.9, 342.4 174.3, 336.6 174.3 M336 174 C331.7 174.7, 331.4 172.2, 329.9 169 M335.4 173.8 C331.4 174.7, 328.4 173.9, 331.6 170.2 M330.4 168.2 C332.2 159.1, 330.5 152.1, 329.6 140.6 M329.1 166.9 C329.9 161, 329.6 153.4, 330.1 141 M330 142 C330.6 138.2, 332 136.1, 334.6 134.4 M331 141.8 C328.5 137.7, 332.7 136.8, 334.6 135.4 M336 136 C336 136, 336 136, 336 136 M336 136 C336 136, 336 136, 336 136"/><text class="sk-t sk-b" x="349" y="161.8" font-size="20" text-anchor="middle">3</text><circle class="sk-f3" cx="436" cy="208" r="12"/><path class="sk-l3" d="M435.7 197 C438.2 196.6, 442 197.1, 443.7 198.4 C445.5 199.7, 445.8 202.7, 446.3 205.1 C446.7 207.5, 447.6 210.5, 446.5 212.9 C445.4 215.4, 442.1 218.8, 439.7 220 C437.2 221.1, 434.2 221, 431.8 219.8 C429.4 218.7, 426.4 215.5, 425.2 213.2 C424 210.9, 423.9 208.4, 424.6 206.2 C425.3 203.9, 426.9 201.2, 429.3 199.6 C431.6 198.1, 436.7 197.4, 438.5 197 C440.4 196.6, 440.4 197, 440.4 197.1 M435.6 197.5 C438.2 197.6, 443.4 199.6, 445.1 200.9 C446.8 202.2, 445.5 202.9, 445.7 205.4 C445.9 208, 447.6 213.8, 446.4 216.2 C445.2 218.6, 441.2 219.6, 438.6 219.9 C435.9 220.2, 432.4 219.5, 430.4 218.1 C428.5 216.8, 427.5 213.8, 426.8 211.8 C426.2 209.9, 426.3 208.8, 426.5 206.4 C426.8 204, 426.6 199.1, 428.2 197.5 C429.8 196, 434.4 197.3, 435.9 197.1 C437.4 196.9, 437.3 196.5, 437.2 196.4"/><circle class="sk-f3" cx="556" cy="208" r="12"/><path class="sk-l3" d="M553.3 195.4 C555.3 194.6, 557.4 196.6, 559.4 197.9 C561.4 199.1, 564.2 200.6, 565.4 202.7 C566.7 204.7, 567.3 207.7, 567 210.2 C566.7 212.7, 565.9 216.3, 563.9 217.8 C561.8 219.4, 557.3 219.8, 554.8 219.6 C552.2 219.4, 550.4 218, 548.6 216.4 C546.9 214.7, 544.8 212.3, 544.3 209.8 C543.8 207.2, 544 203.4, 545.5 201.3 C547.1 199.1, 552.3 197.9, 553.8 197 C555.3 196.1, 554.3 195.5, 554.3 195.6 M555.8 194.8 C558.1 194.3, 560.5 195.1, 562.5 196.6 C564.4 198, 566.5 200.9, 567.4 203.7 C568.3 206.4, 569.2 210.5, 567.8 212.9 C566.5 215.3, 561.9 216.9, 559.4 218.3 C556.8 219.6, 554.4 221.4, 552.5 221 C550.5 220.6, 549.1 218.4, 547.8 216.1 C546.4 213.9, 544.3 210.5, 544.4 207.6 C544.5 204.7, 546.5 200.8, 548.2 199 C550 197.2, 553.6 197.4, 555 196.9 C556.4 196.3, 556.7 195.7, 556.7 195.8"/><path class="sk-l3 sk-thick" d="M440.3 191.3 C449.6 182.3, 476.6 138.4, 494.9 138.1 C513.2 137.8, 541 180.8, 550 189.4 M439.3 193 C448.6 184, 476.3 139.3, 494.7 138.8 C513 138.4, 540.4 181.5, 549.5 190.1"/><path class="sk-l3" d="M550.6 190.3 C547.5 188.5, 545.3 187.2, 538.5 183.8 M550.1 189.8 C546.3 188.1, 543.3 187.2, 538.4 184"/><path class="sk-l3" d="M550.1 189.9 C550.4 186.8, 550.3 184.4, 550.2 177.4 M550.2 190.3 C550 186.4, 550 182.1, 549.8 177.3"/><text class="sk-t sk-b" x="300" y="32" font-size="22" text-anchor="middle">three questions for every kind of layer</text></svg><figcaption>In short: Section 4 asks the same three questions about each kind of layer. A smaller answer is better each time.</figcaption></figure>

## Table 1, cell by cell {§Table 1}

> [!PAPER] · Table 1
> [![Table 1 of the paper: maximum path lengths, per-layer complexity and minimum number of sequential operations for self-attention, recurrent, convolutional and restricted self-attention layers](/img/papers/transformer/p4-table1.png)](/img/papers/transformer/p4-table1.png)
>
> **What it says:** "n is the sequence length, d is the representation dimension, k is the kernel size of convolutions and r the size of the neighborhood in restricted self-attention." Self-attention costs $$O(n^2 \cdot d)$$ with $$O(1)$$ sequential operations and path length $$O(1)$$. A recurrent layer costs $$O(n \cdot d^2)$$ with $$O(n)$$ and $$O(n)$$.
>
> **What it means:**
>
> Read the table as a scorecard with three columns. In the two right columns, self-attention gets the best possible score: a constant. It does not matter if the sentence has 10 words or 1,000. All words are handled in one parallel step, and any word reaches any other word in one hop. (In a decoder, a mask hides the later words, so there the rule holds for earlier words only.)
>
> The recurrent layer gets the worst score in both columns: both grow with $$n$$. Its only win is in the first column, and only when sentences are long. The convolutional layer sits in between: no waiting, but a path that still grows with $$n$$.
>
> The last row is a variant that the paper proposes but does not use: attention restricted to $$r$$ neighbours. It trades a longer path for a lower cost, and [it gets its own section](tr-long-texts-and-convolutions.md).

> [!DEFINITION] Big-O notation
> A way to say how a cost grows, without the exact count. $$O(n^2 \cdot d)$$ means "about a fixed number times $$n^2 \cdot d$$". If $$n$$ doubles, the cost becomes about four times larger. $$O(1)$$ means the cost does not grow with $$n$$ at all.

### The first column: work per layer

Where do the two formulas come from? Count the multiplications.

A recurrent layer updates its memory once for each word. Each update multiplies a vector of $$d$$ numbers by a $$d \times d$$ matrix, which is $$d^2$$ multiplications. With $$n$$ words, that is $$n \cdot d^2$$.

In self-attention, each word has a **query** (what it looks for), a **key** (what it offers) and a **value** (what it hands over). Each query is compared with each key. That is $$n \times n$$ pairs. Each comparison is a dot product of two vectors of $$d$$ numbers, so it costs $$d$$ multiplications.

The mix of the values costs the same again: each of the $$n \times d$$ output numbers combines $$n$$ values. So the core of attention costs $$2 n^2 d$$. Table 1 drops the constant 2 and writes $$n^2 \cdot d$$.

$$
\text{self-attention: } n^2 \cdot d \qquad \text{recurrent: } n \cdot d^2 \qquad \frac{n^2 \cdot d}{n \cdot d^2} = \frac{n}{d}
$$

Read the ratio on the right. The two costs share a factor $$n \cdot d$$, so it cancels. What is left is $$n / d$$: sentence length over vector size. When $$n$$ is smaller than $$d$$, attention does less work. When $$n$$ is larger, the recurrent layer does less.

A tiny example you can check by hand. Take $$n = 4$$ words and vectors of $$d = 3$$ numbers. The attention scores are a $$4 \times 4$$ grid of 16 dot products, each with 3 multiplications: 48 in all. The recurrent layer does 4 updates of $$3 \times 3 = 9$$ multiplications: 36 in all. The ratio is $$48 / 36 = 4 / 3$$, which is exactly $$n / d$$. The mix needs another $$4 \times 3 \times 4 = 48$$, so the whole core needs 96.

Now the real sizes, with $$d = 512$$ as in the base model. Our script `tx_part4.py` prints the counts:

| $$n$$ | self-attention $$n^2 d$$ | recurrent $$n d^2$$ | convolution $$k n d^2$$, $$k=3$$ | restricted $$r n d$$, $$r=16$$ | ratio $$n/d$$ |
|---:|---:|---:|---:|---:|---:|
| 10 | 51,200 | 2,621,440 | 7,864,320 | 81,920 | 0.020 |
| 27 | 373,248 | 7,077,888 | 21,233,664 | 221,184 | 0.053 |
| 100 | 5,120,000 | 26,214,400 | 78,643,200 | 819,200 | 0.195 |
| 512 | 134,217,728 | 134,217,728 | 402,653,184 | 4,194,304 | 1.000 |
| 2,048 | 2,147,483,648 | 536,870,912 | 1,610,612,736 | 16,777,216 | 4.000 |
| 8,192 | 34,359,738,368 | 2,147,483,648 | 6,442,450,944 | 67,108,864 | 16.000 |

With these terms, attention needs about 19 times less work than a recurrent layer for 27 tokens. The two meet at $$n = 512 = d$$. At 8,192 tokens, attention needs 16 times more.

These are the terms of Table 1, without constants. Count the mix too, and the ratio is $$2n/d$$. Then attention needs 9.5 times less work at 27 tokens, the two meet at 256 tokens, and at 8,192 attention needs 32 times more. The shape of the story stays the same.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Attention does less work while the sentence is shorter than the vector size of 512. At 27 tokens it needs 19 times less, at 8,192 tokens 16 times more."><path class="sk-f3" d="M26 52L282 52Q294 52 294 64L294 168Q294 180 282 180L26 180Q14 180 14 168L14 64Q14 52 26 52Z"/><path class="sk-l3 sk-hatch" d="M17.2 54.7 C17.2 54.7, 17.2 54.7, 17.2 54.7 M17.2 54.7 C17.2 54.7, 17.2 54.7, 17.2 54.7 M15.3 70.5 C21.7 65.4, 24.5 62.6, 29.9 55.4 M16.1 69.1 C20.2 65.8, 23.5 62.7, 27.7 55.7 M17.8 84 C27.2 73.9, 36.1 61.5, 41.4 56 M16.3 83.1 C22.5 74.6, 30.1 66.8, 40.7 55.1 M15.4 95.2 C28.2 84.5, 41.2 70.9, 51.3 53.4 M16.4 96.5 C27.6 83.4, 38.6 72.9, 52.7 54.7 M17.2 108.8 C27.6 96.3, 36.1 84.1, 64 56.7 M17.8 109.1 C34.9 91.3, 52.7 70.6, 64.5 55.8 M17.8 122 C32.2 105.8, 49 88.4, 74.7 54.2 M17.5 123.4 C36.9 99.7, 57 77.4, 77 55.5 M17.6 136.5 C37.3 110, 59.1 83.3, 88.2 53.3 M17.3 137.6 C34.5 117.2, 50.4 97.9, 88.1 53.9 M17.4 151.5 C32 130.8, 53.4 110.4, 98.9 57.4 M16.2 150.2 C37.6 126.5, 57 102.5, 100.6 56.2 M18.4 164 C37.3 139.3, 59.6 114.3, 112.4 54.2 M16.8 163.9 C51 125.6, 83.5 86.5, 113.2 54.8 M16.2 177.3 C51.7 143.4, 79.6 104.8, 122.6 53.4 M18.7 176.4 C42.9 149.1, 65.7 122.1, 125.1 55.3 M27.5 177.4 C63.4 137.9, 99.6 97.2, 137 53.2 M30 178 C64.5 137.9, 98.5 98.4, 135.7 55.9 M40 175.7 C82.4 130.9, 123.2 84.5, 148.4 56.6 M40.8 177.3 C81.3 129.7, 124.9 82.7, 148.2 54.9 M53 178.6 C78.8 150.1, 105.7 123.1, 162.3 54 M52.7 178.4 C91.8 133, 132.1 89, 160.1 54.7 M65.3 179.6 C101.7 135.2, 140.4 92.6, 172.8 57 M66.5 177.6 C87.5 151.7, 112 125.9, 171.3 55.7 M77.6 175.6 C120.6 129.2, 161.3 79.8, 183.8 56.3 M77.7 177.1 C108.6 143.5, 137.2 109.6, 183.3 56 M89.2 176.2 C116.4 148.1, 143.7 115.1, 195.1 54.9 M90.7 176.4 C124.2 138.5, 159.2 99.3, 195.9 55.1 M100.2 176 C134.1 140.1, 170.4 99.4, 210 56.5 M100.6 176.9 C129.2 145.6, 157.8 111.4, 208.3 55.8 M110.9 178 C151.7 132.5, 187.8 90.9, 220.3 55.2 M112.6 177 C139.8 148.4, 164.3 119.1, 221 55.6 M124.8 178.7 C157.7 136.1, 193.5 95.7, 233 54.5 M124.8 178.6 C155.4 140.8, 186 106, 231.9 56.4 M135.4 178.3 C164.9 148.3, 195.5 112.9, 245.3 53.2 M136.5 177.3 C165.9 144.1, 194.3 111.6, 243.6 54.6 M149.9 175.4 C190.5 132.5, 227.9 87.2, 254.3 54.8 M149.9 178.2 C184.7 135.2, 222.4 94.1, 255.9 54.6 M158.7 176.4 C185.1 151.8, 207.5 122.4, 267.8 53.1 M159.5 177.7 C186.1 149.3, 211.1 120.6, 266.5 54.2 M172.5 177.5 C197.5 148.3, 225.4 114.8, 277.3 56 M172.6 178.8 C209.7 131, 249.4 88.6, 278.5 54.8 M183.3 178.2 C207.7 156.6, 226.8 131.3, 292.2 57.1 M184.5 176.9 C216.9 141.1, 250.1 102.9, 290.3 54.6 M197.1 176.2 C218.8 155.9, 238.4 131.3, 291.2 68.9 M196.6 178 C225.8 143.3, 254.7 108.5, 290.6 68.4 M207.3 177.2 C228.4 157.3, 246 133.9, 292.2 80.3 M207.9 177.8 C238.2 143.6, 268.1 108.7, 291.6 82.5 M220.2 175.5 C239.6 153.6, 262.6 129.5, 289.3 94.6 M220.3 176.5 C242.3 152.4, 264.7 125.8, 290.4 97.1 M233 176.5 C246.9 163.3, 259.1 146.6, 291.1 108.2 M231.4 177.8 C248.7 158.4, 266.6 138.6, 291.9 110.7 M243.9 179.2 C254.6 162.2, 268.5 149.3, 291.9 123.3 M245 178.5 C258.7 160.4, 274 144.9, 292.4 124.4 M257.8 175.7 C263.6 168.9, 273.5 157.3, 289.3 135.5 M256.3 178.2 C264.2 168.9, 273.4 159.3, 290.7 137.2 M266.1 177.6 C276.8 169.5, 287.6 158, 292 153.2 M268.8 177.6 C277.7 166.4, 285.9 157.2, 291.3 150.7 M281.3 177.2 C285.9 172.7, 288.5 169, 292.1 165.3 M280.7 177.3 C283.2 172.1, 288.7 167.5, 291.8 163.9"/><path class="sk-l3" d="M26.8 53.5 C76.7 49.7, 129.8 50.4, 281.7 53 M25.8 51.2 C121.4 50.3, 215.6 51.6, 282.3 51.1 M282 52 C291.8 50.1, 294 54.7, 294.9 62.5 M281.8 52.4 C288.8 53.2, 292.8 56.7, 295.1 65.4 M294.3 62.1 C293.1 89.3, 294.4 114.1, 292 170 M294.3 64.3 C294.3 87.4, 293.5 109, 293 167.9 M294 168 C294.7 174, 288.6 182.1, 280.8 179.7 M295.1 166.5 C295.3 176.3, 289.7 180.1, 281.9 182 M280.9 180.3 C182.7 179.1, 82.3 180.6, 27.7 181.4 M282.5 180.8 C211.7 180.1, 139.5 179.7, 26 179.9 M26 180 C20.1 179.9, 16 173.9, 15.5 166.1 M24.3 178.4 C18.9 181.3, 13.9 176.9, 12.6 166.8 M12.6 166.5 C13.6 138.3, 14.3 106.3, 14.8 65.8 M14.2 167.5 C13.7 138.5, 13 109.9, 13.9 63.2 M14 64 C15.1 53.8, 19.6 51.1, 24.6 51.9 M15.2 64.9 C15.4 54.1, 17.1 50.4, 26 51.5 M26 52 C26 52, 26 52, 26 52 M26 52 C26 52, 26 52, 26 52"/><text class="sk-t sk-b" x="154" y="97.2" font-size="20" text-anchor="middle">attention is cheaper</text><text class="sk-t" x="154" y="122.8" font-size="20" text-anchor="middle">27 tokens:</text><text class="sk-t" x="154" y="148.4" font-size="20" text-anchor="middle">19 times less work</text><path class="sk-fbad" d="M318 52L574 52Q586 52 586 64L586 168Q586 180 574 180L318 180Q306 180 306 168L306 64Q306 52 318 52Z"/><path class="sk-lbad" d="M317.7 52.6 C370.2 51.1, 419.5 52.9, 574.8 51.6 M318.1 52.3 C418.4 51.7, 519.5 52.5, 574.7 52.7 M574 52 C582.1 54, 586.3 58.1, 587.3 63.7 M573 52.1 C582.2 49.9, 588.1 57.7, 587.6 64.7 M586.6 62.7 C587.6 101.5, 585.3 141.4, 586.8 170 M585 64.5 C585.4 103.2, 584.9 142.7, 585.9 166.9 M586 168 C584.3 176.8, 580.2 179.8, 572.9 181.6 M587 168.8 C584.6 177.9, 583.9 179.2, 576.1 181.3 M575.2 181 C519.2 181.4, 465.2 182.1, 319.7 178.3 M574 180.8 C495 179.2, 415.2 179.8, 317.2 180 M318 180 C308.3 178, 308 176.6, 306.4 170 M317.4 178.4 C311.4 180.5, 306.8 176.7, 306.1 169.5 M307.9 167.7 C303.1 140.4, 305 116.1, 307.2 61.9 M306.9 168.2 C306.5 127.4, 306.9 86.9, 305.5 64.1 M306 64 C307.5 54.4, 308.2 51.8, 318.4 53.8 M307.7 64.2 C307.2 58, 312.5 53.1, 316.4 54.2 M318 52 C318 52, 318 52, 318 52 M318 52 C318 52, 318 52, 318 52"/><text class="sk-t sk-b" x="446" y="97.2" font-size="20" text-anchor="middle">the loop is cheaper</text><text class="sk-t" x="446" y="122.8" font-size="20" text-anchor="middle">8,192 tokens:</text><text class="sk-t" x="446" y="148.4" font-size="20" text-anchor="middle">16 times more work</text><path class="sk-l0 sk-thick" d="M19.4 231.8 C129.5 235.5, 240.2 235.1, 569.1 232.8 M20.2 231.8 C137.2 233.6, 254.8 233.7, 569.6 232.2"/><path class="sk-l0" d="M582.6 231.5 C580 233.7, 578.3 235.1, 570.6 238.8 M582.3 232.4 C579.7 234, 577.1 235.5, 570.7 238.8"/><path class="sk-l0" d="M582.1 232.6 C579.1 230.6, 577.3 229.8, 571 224.8 M581.7 232.1 C579.2 230.6, 576.3 228.6, 570.9 225.3"/><path class="sk-l2 sk-thick" d="M299.1 196.6 C299.2 206.2, 300.2 220.1, 301.9 253.2 M299.5 195.4 C299 212.2, 298.3 226.2, 300.5 251.8"/><text class="sk-t" x="150" y="266" font-size="20" text-anchor="middle">n &lt; d</text><text class="sk-t sk-c2 sk-b" x="300" y="280" font-size="20" text-anchor="middle">n = d = 512</text><text class="sk-t" x="462" y="266" font-size="20" text-anchor="middle">n &gt; d</text><text class="sk-t sk-cq" x="300" y="316" font-size="19.5" text-anchor="middle">length of the sentence, n (in tokens)</text><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">work: n² · d against n · d²</text></svg><figcaption>In short: attention is the cheaper layer until the sentence has as many tokens as the vector has numbers.</figcaption></figure>

One honest note. Table 1 counts only the part that differs between the layers. A real attention layer also multiplies every vector by the matrices $$W^Q$$, $$W^K$$, $$W^V$$ and $$W^O$$ of [multi-head attention](tr-multi-head-attention.md). That adds about $$4 \cdot n \cdot d^2$$, the same size as a recurrent layer. A real recurrent layer, such as an LSTM, also has several matrices.

So the table compares the parts that grow differently. The paper does not say which operations it leaves out. [The count in code](#counting-the-work-in-code) shows how much that matters.

### Counting the work in code

The counts in the table came from formulas. Now we count them from code, in two ways. Method 1 reads the shapes and multiplies, with one comment for each term. Method 2 runs the real layers under `FlopCounterMode`, a tool of PyTorch that watches every matrix product and adds up its cost.

```python
def count_self_attention(n, d):
    """Multiply-adds of one self-attention layer, from the shapes (one head, as in Table 1)."""
    scores = n * n * d          # Q K^T: n x n dot products, d multiply-adds each
    mix = n * n * d             # weights V: n output rows, each a sum of n value vectors of d numbers
    proj = 4 * n * d * d        # x W_Q, x W_K, x W_V and the output W_O: n vectors times a d x d matrix, four times
    return scores + mix, proj

def count_recurrent(n, d):
    """Multiply-adds of one recurrent layer h_t = tanh(x_t W + h_{t-1} U)."""
    chain = n * d * d           # h_{t-1} U: one d x d product per position, one after another
    inp = n * d * d             # x_t W: the input part, also d x d per position
    return chain, inp

def count_conv(n, d, k):
    """Multiply-adds of one convolution with kernel width k, d channels in and out."""
    return k * n * d * d        # each of n outputs mixes k input vectors, each with a d x d matrix

def count_separable(n, d, k):
    """Multiply-adds of a depthwise separable convolution: a per-channel window, then a d x d mix."""
    depthwise = k * n * d       # each channel has its own k numbers: no mixing across channels
    pointwise = n * d * d       # a 1 x 1 convolution mixes the d channels at each position
    return depthwise + pointwise

def flops(fn, *args):
    """FLOPs that PyTorch's own counter sees (it counts 2 FLOPs per multiply-add)."""
    with FlopCounterMode(display=False) as fc:
        fn(*args)
    return fc.get_total_flops()
```

> [!DEFINITION] FLOP and multiply-add
> A **FLOP** is one floating-point operation: one addition or one multiplication of two decimal numbers. A dot product of two vectors of $$d$$ numbers needs $$d$$ multiplications and about $$d$$ additions: about $$2d$$ FLOPs, or $$d$$ **multiply-adds**. PyTorch's counter reports FLOPs, so we divide its result by 2.

> [!DEFINITION] Separable convolution
> A convolution split into two steps. In the depthwise step, each of the $$d$$ channels slides its own window of $$k$$ numbers along the sentence. In the pointwise step, a $$d \times d$$ matrix at each position mixes the channels. The two steps cost $$k \cdot n \cdot d$$ and $$n \cdot d^2$$.

The layers themselves are short functions. `attention_core` is the part of self-attention that Table 1 counts. `recurrent_chain` is the part of a recurrent layer that must wait. The convolutions come from PyTorch.

```python
def attention_core(q, k, v):
    """The part of self-attention that Table 1 counts: the scores and the mix. q, k, v: (n, d)."""
    return torch.softmax(q @ k.T / math.sqrt(q.shape[1]), dim=-1) @ v       # (n, d)

def recurrent_chain(xw, U):
    """The part of a recurrent layer that must wait: h_t = tanh(xw_t + h_(t-1) U), one position after another."""
    h = torch.zeros(xw.shape[1])
    for t in range(xw.shape[0]):        # h_t needs h_(t-1): no way to compute the steps at the same time
        h = torch.tanh(xw[t] + h @ U)
    return h                             # the last memory (d,)

n, d, k = 27, 512, 3                                                       # 27 tokens, the base model's d
x = torch.randn(n, d)                                                      # the input: n vectors of d numbers
Wq, Wk, Wv, Wo, W, U = (torch.randn(d, d) / math.sqrt(d) for _ in range(6))
conv = torch.nn.Conv1d(d, d, k, padding=1, bias=False)                     # contiguous kernel of width 3
depthwise = torch.nn.Conv1d(d, d, k, padding=1, groups=d, bias=False)      # one small window per channel
pointwise = torch.nn.Conv1d(d, d, 1, bias=False)                           # mixes the channels
xc = x.T.unsqueeze(0)                                                      # Conv1d wants (batch, channels d, length n)
```

Then we count each part both ways, with $$n = 27$$ tokens and $$d = 512$$:

```python
core, proj = count_self_attention(n, d)
chain, inp = count_recurrent(n, d)
with torch.no_grad():
    q, kk, v = x @ Wq, x @ Wk, x @ Wv
    rows = [  # (part of the layer, Method 1: our count, Method 2: what PyTorch's counter sees)
        ('self-attention core (QK^T and weights V)', core, flops(attention_core, q, kk, v)),
        ('self-attention projections W_Q W_K W_V W_O', proj, flops(lambda: (x @ Wq, x @ Wk, x @ Wv, x @ Wo))),
        ('recurrent chain h U (n steps)', chain, flops(recurrent_chain, x @ W, U)),
        ('recurrent input x W', inp, flops(lambda: x @ W)),
        ('convolution, k = 3', count_conv(n, d, k), flops(conv, xc)),
        ('separable convolution, k = 3', count_separable(n, d, k), flops(lambda: pointwise(depthwise(xc)))),
    ]
```

```text
part of the layer                               our count  counter / 2  equal
self-attention core (QK^T and weights V)          746,496      746,496  True
self-attention projections W_Q W_K W_V W_O     28,311,552   28,311,552  True
recurrent chain h U (n steps)                   7,077,888    7,077,888  True
recurrent input x W                             7,077,888    7,077,888  True
convolution, k = 3                             21,233,664   21,233,664  True
separable convolution, k = 3                    7,119,360    7,119,360  True
Table 1 terms: n^2 d = 373,248, n d^2 = 7,077,888, k n d^2 = 21,233,664, k n d + n d^2 = 7,119,360
```

Every row agrees to the last digit. So our formulas are exact counts for these layers. Table 1 says less: it gives only how the work grows, without constant factors. One of those factors is worth seeing. The attention core costs $$2 n^2 d = 746{,}496$$, not $$n^2 d = 373{,}248$$, because it has two products of that size: the scores and the mix. Big-O notation drops the 2.

The second lesson is the honest note about the projections, now in numbers. The four projections of attention cost 28,311,552 multiply-adds, the attention core only 746,496. For a short sentence, the projections are most of the cost of a real attention layer, and the $$n^2$$ term is small. A recurrent layer has the same kind of term, but only once: the input product $$x W$$, the row with 7,077,888.

Now add everything up. Our whole attention layer needs $$28{,}311{,}552 + 746{,}496 = 29{,}058{,}048$$ multiply-adds. Our simple recurrent layer needs $$2 \times 7{,}077{,}888 = 14{,}155{,}776$$. So for a short sentence, the whole attention layer does about twice the work. It can still be faster, because [almost none of its work has to wait](tr-waiting-steps-and-paths.md).

(The code multiplies `x` by `Wo` only to count that product. In a real layer, $$W^O$$ multiplies the output of the attention core.)

[![Terminal output of tx_part4b.py, the code walkthroughs of these pages](/img/papers/transformer/part4b-run.png)](/img/papers/transformer/part4b-run.png)

### Are real sentences short enough? {§4}

> [!PAPER] · §4
> [![The lines of Section 4 that end the sentence: the sequence length n is smaller than the representation dimensionality d, which is most often the case, with word-piece and byte-pair representations](/img/papers/transformer/p4-n-smaller-d.png)](/img/papers/transformer/p4-n-smaller-d.png)
>
> **What it says:** self-attention is faster "when the sequence length n is smaller than the representation dimensionality d, which is most often the case with sentence representations used by state-of-the-art models in machine translations, such as word-piece [38] and byte-pair [31] representations."
>
> **What it means:**
>
> This is the $$n / d$$ ratio in words. The claim depends on one fact about the data: real sentences are short compared to 512. Word-piece and byte-pair are two ways to cut text into tokens. Common words stay whole, and rare words break into pieces. So the number of tokens is a little larger than the number of words, but not by much.
>
> We can check the claim. The released translation model of these pages, Helsinki-NLP/opus-mt-en-de, has $$d = 512$$ like the base Transformer. Its tokenizer is SentencePiece, which also cuts rare words into pieces. It adds one token for the full stop and one for the end, so six words become eight tokens. We gave it six English sentences, from 5 to 32 words long.

> [!DEFINITION] Subword token (word-piece, byte-pair)
> A piece of text that the model treats as one unit. A tokenizer learns a vocabulary of frequent pieces from data. "dimensionality" becomes the two tokens "▁dimension" and "ality". The mark "▁" shows the start of a word.

The tokenizer gives these lengths:

```text
2. Real sentence lengths (Marian en-de tokenizer, d_model = 512)
  n =   8  words =  6  n/d = 0.016  The cat sat on the mat.
  n =   7  words =  5  n/d = 0.014  Attention is all you need.
  n =  13  words = 12  n/d = 0.025  The agreement on the European Economic Area was signed in Au...
  n =  23  words = 17  n/d = 0.045  Self-attention layers are faster than recurrent layers when ...
  n =  33  words = 26  n/d = 0.064  Learning long-range dependencies is a key challenge in many ...
  n =  39  words = 32  n/d = 0.076  The Transformer allows for significantly more parallelizatio...
  tokens of sentence 4: ▁Self - at tention ▁layers ▁are ▁faster ▁than ▁recurrent ▁layers ▁when ▁the ▁sequence ▁length ▁is ▁smaller ▁than ▁the ▁representation ▁dimension ality . </s>
```

Even the longest sentence, at 39 tokens, has $$n / d = 0.076$$. So by the terms of Table 1, attention does about 13 times less work here than a recurrent layer of the same width. With both products counted, it is about 6.6 times. Each count includes the end-of-sentence token `</s>`. These six sentences are our own choice, not the paper's test set. They show the order of size, not an average over a corpus.

> [!TIP] Try it yourself
> A text has 1,024 tokens and the vectors have 256 numbers. Which layer does less work by the terms of Table 1, and by how much?
>
> <details><summary>Show the answer</summary>
>
> The ratio is $$n/d = 1024/256 = 4$$. The recurrent layer does 4 times less work.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Three questions for every layer:** how much work, how many steps that must wait, and how long the path between two words.
> - **Self-attention costs about $$n^2 \cdot d$$, a recurrent layer $$n \cdot d^2$$.** The ratio is $$n/d$$: sentence length over vector size.
> - **For real sentences, the core of attention is the cheaper one.** Our six test sentences had 7 to 39 tokens, far below 512.
> - **The table does not show everything.** For 27 tokens, the projections of a real attention layer cost 28,311,552 multiply-adds, and its core only 746,496. The whole layer does about twice the work of our simple recurrent one.

## Check yourself

<details><summary>Where does <i>n</i><sup>2</sup> · <i>d</i> come from?</summary>

There are $$n \times n$$ pairs of words, and each pair needs a dot product of $$d$$ multiplications.

</details>

<details><summary>The sentence doubles in length. What happens to the two costs?</summary>

The cost of the attention core becomes four times larger. The cost of the recurrent layer doubles.

</details>

<details><summary>Why does PyTorch count 746,496 for the core, and not 373,248?</summary>

There are two products of that size: the scores and the mix. Big-O notation drops the 2.

</details>

**Next:** the work is only one part, so next we count [the steps that must wait and the path between two words](tr-waiting-steps-and-paths.md).

## The paper and the code

`tx_part4.py` prints the table. `tx_part4b.py` counts the work in code.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), §4 and Table 1 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


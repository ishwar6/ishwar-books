---
title: "Neural Networks Learn Again"
description: "1986 to 1989: an old rule of calculus finally trains the hidden layers, XOR falls, and a network reads handwritten digits from real mail."
date: 2027-01-01
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 4
motif: timeline
accent: "#e0a96d"
---

In early 1982, three people in San Diego worked on a stubborn question. A network gives a wrong answer. Which of the neurons in the middle should change, and by how much?

They were David Rumelhart, Geoffrey Hinton and Ronald Williams. Their answer was published in *Nature* on 9 October 1986. It is the method that trains almost every large model today. It was also not new, and that is part of the story.

[The perceptron](history-a-limit-and-two-winters.md) could only correct the weights that touch the answer. [Hopfield's network](history-memories-in-a-landscape.md) could store, but it did not learn a task. This page shows how the hidden layers learned.

## The loss and the step downhill

First we need two ideas that every later model in this series uses.

> [!DEFINITION] Loss
> A number that measures how wrong a model is on its data. An example is the squared difference between its answer and the true answer. To train a model is to make its loss small.

> [!DEFINITION] Gradient descent
> A way to make the loss small, step by step. Find the direction in which the loss rises fastest. This direction is the **gradient**. Take a small step the other way, and repeat.

It is like walking down a hill in thick fog. You cannot see the valley, but you feel the slope under your feet. This is a different landscape from Hopfield's:

| | Hopfield's recall | Gradient descent |
|---|---|---|
| What moves | the neurons | the weights |
| What should fall | the energy | the loss |
| What you get | an old memory | a better model |

$$
w \leftarrow w - \eta \, \frac{\partial L}{\partial w}
$$

$$L$$ is the loss, and $$\eta$$ sets the size of the step. The **derivative** $$\frac{\partial L}{\partial w}$$ says how much the loss changes when $$w$$ changes a tiny bit. Suppose somebody tells you that the derivative is 6. If $$w = 2$$ and $$\eta = 0.05$$, the new weight is $$2 - 0.05 \times 6 = 1.7$$.

One more change was needed. The hard switch of 1943 has no slope: it is flat, then it jumps. The networks of the 1980s used the **sigmoid**, a smooth S-curve that turns any number into a value between 0 and 1. Such a curve is called an **activation function**.

Now a tiny change of a weight gives a tiny change of the answer, and we can measure it. (Later networks use curves with a corner. That works too, as long as there is a useful slope.)

## The chain rule, one link at a time

How much did a weight deep inside the network add to the mistake? Think of gears. One turn of A makes 2 turns of B, and one turn of B makes 3 turns of C. So one turn of A makes 6 turns of C. To see how the first affects the last, multiply the links on the way.

<figure class="fig sketch"><svg viewBox="0 0 600 340" role="img" aria-label="Three gears in a row. The first turns the second 2 times as fast, the second turns the third 3 times as fast, so the first turns the third 6 times as fast."><circle class="sk-f1" cx="130" cy="150" r="90"/><path class="sk-l1" d="M101.3 64.3 C110.3 59.2, 122.3 57.8, 133.2 58.5 C144.2 59.1, 157.1 63.2, 166.8 68.2 C176.6 73.2, 184.7 79.9, 191.9 88.3 C199.1 96.6, 206.1 107.1, 209.9 118.3 C213.7 129.4, 215.2 143.3, 214.6 155 C214.1 166.8, 211.3 178.3, 206.6 188.7 C201.9 199.2, 194.2 209.8, 186.4 217.6 C178.5 225.3, 169.8 231.3, 159.6 235.2 C149.4 239, 136.2 241.1, 125.2 240.7 C114.2 240.3, 103.2 237.5, 93.5 232.6 C83.9 227.7, 74.4 219.9, 67.3 211.4 C60.2 202.9, 54.7 192.7, 50.9 181.8 C47.1 170.8, 44.5 157.6, 44.8 145.8 C45.2 134.1, 48.2 121.9, 52.9 111.3 C57.7 100.7, 64.9 90.1, 73.3 82.3 C81.6 74.6, 97.6 67.5, 103 64.7 C108.4 62, 104.9 64.5, 105.5 65.8 M120.7 58.8 C130.4 56.5, 143.4 59.6, 153.9 63.2 C164.3 66.9, 174.5 73.4, 183.2 80.6 C191.9 87.8, 200.8 95.9, 206.1 106.3 C211.5 116.6, 214.5 130.7, 215.2 142.7 C215.9 154.7, 213.8 167.5, 210.3 178.3 C206.9 189.2, 201.4 199, 194.5 207.7 C187.7 216.3, 178.4 224.7, 169.1 230.3 C159.9 235.8, 149.9 240.2, 139 241 C128 241.9, 114.1 239, 103.5 235.4 C92.9 231.8, 83.5 226.3, 75.1 219.2 C66.7 212.2, 58 203.3, 53.2 193.3 C48.4 183.3, 47 170.8, 46.4 159.2 C45.8 147.5, 46.8 134.5, 49.7 123.4 C52.7 112.4, 57.3 102, 64.1 92.8 C70.9 83.7, 81.2 73.8, 90.7 68.5 C100.2 63.2, 115.8 62.5, 121.2 61.1 C126.6 59.7, 122.8 59.2, 123.1 60.3"/><text class="sk-t sk-b" x="130" y="160.2" font-size="30" text-anchor="middle">A</text><circle class="sk-f2" cx="266" cy="150" r="45"/><path class="sk-l2" d="M286.1 109.2 C292.9 112.3, 298.7 120.5, 302.5 127.5 C306.4 134.4, 309.5 142.9, 309.3 151 C309.1 159.1, 306 169.2, 301.3 176.2 C296.6 183.2, 288.3 190, 281 193.1 C273.8 196.2, 264.8 196.3, 257.6 194.8 C250.4 193.2, 243.5 189.3, 237.9 183.8 C232.2 178.2, 225.8 169.4, 223.7 161.5 C221.5 153.6, 222.5 144, 225 136.1 C227.5 128.2, 232.6 119.4, 238.6 114.1 C244.6 108.8, 251.9 104, 261.1 104.3 C270.2 104.5, 287 112.3, 293.5 115.3 C300 118.4, 300.3 122, 299.9 122.5 M273.9 104.8 C281.1 105, 287.1 108.9, 292.6 114.2 C298.2 119.6, 304.9 129.2, 307.3 137.1 C309.7 145, 309.2 154, 307.1 161.7 C305.1 169.5, 301 178.2, 295.1 183.6 C289.3 189, 279.8 192.6, 272 194 C264.2 195.4, 255.4 195.2, 248.4 192 C241.5 188.9, 234.5 182.4, 230.1 175.1 C225.8 167.8, 222.7 156.5, 222.5 148.1 C222.3 139.8, 224.7 131.5, 228.9 124.8 C233.1 118.1, 240.4 111.5, 247.7 107.9 C255 104.3, 268.9 103.3, 272.8 103.2 C276.8 103, 271.2 106.3, 271.2 107.1"/><text class="sk-t sk-b" x="266" y="159.52" font-size="28" text-anchor="middle">B</text><circle class="sk-f3" cx="327" cy="150" r="15"/><path class="sk-l3" d="M329 135.1 C331.9 135.5, 336.2 137.4, 338.4 140 C340.6 142.5, 342.3 146.7, 342.2 150.1 C342.1 153.5, 339.7 157.7, 337.6 160.2 C335.6 162.7, 332.8 164.5, 329.7 165.2 C326.6 165.8, 321.7 165.7, 319 164.1 C316.4 162.6, 314.6 159.1, 313.8 156 C313.1 152.8, 313.6 148.4, 314.6 145.2 C315.6 142, 316.9 138.2, 319.9 136.6 C322.9 135, 330.1 135.6, 332.5 135.5 C334.9 135.4, 334.5 135.6, 334.3 136 M330.4 135.8 C333.4 136.5, 336.8 138.7, 338.7 141 C340.5 143.4, 341.7 146.8, 341.5 149.9 C341.2 153.1, 339.2 157.6, 337.1 159.9 C335.1 162.2, 332.1 163, 329.4 163.7 C326.7 164.4, 323.3 165.3, 321 164.2 C318.7 163.1, 316.8 160, 315.3 157 C313.8 154, 311.5 149.5, 311.9 146.3 C312.4 143, 315 139.4, 318.1 137.6 C321.1 135.7, 328.3 135.4, 330.1 135.2 C332 135, 329.5 136.5, 329.3 136.4"/><text class="sk-t sk-c3 sk-b" x="327" y="124" font-size="28" text-anchor="middle">C</text><path class="sk-l1 sk-thick" d="M87.1 45.3 C94.2 41.5, 115.6 23.3, 129.8 23.4 C144.1 23.6, 165.7 42.6, 172.8 46.2 M88.3 47 C95.4 43.2, 115 24.3, 129 24.3 C143.1 24.4, 165.3 43.8, 172.6 47.3"/><path class="sk-l1" d="M172.6 45.5 C169.6 45.8, 167.6 45.4, 159 43.7 M172.3 46.4 C169.3 45.9, 166.4 45.2, 159.1 43.6"/><path class="sk-l1" d="M172.1 46.6 C170.6 43.5, 170.3 41.5, 168.4 33.1 M171.7 46.1 C171.1 43.1, 170 39.6, 168.2 33.6"/><text class="sk-t sk-b" x="470" y="104" font-size="21" text-anchor="middle">A turns once:</text><text class="sk-t" x="470" y="138" font-size="21" text-anchor="middle">B turns 2 times,</text><text class="sk-t" x="470" y="168" font-size="21" text-anchor="middle">C turns 6 times</text><text class="sk-t" x="300" y="290" font-size="22" text-anchor="middle">A to B × 2, then B to C × 3</text><text class="sk-t sk-c3 sk-b" x="300" y="324" font-size="24" text-anchor="middle">A to C: 2 × 3 = 6</text></svg><figcaption>The chain rule is a row of gears. Each link has its own number, and the numbers multiply.</figcaption></figure>

Take the smallest network with something in the middle. We leave out the sigmoid here, so that the chain is easy to see.

The input $$x$$ makes a hidden value $$h = w_1 x$$. That makes the output $$y = w_2 h$$. The loss is $$L = (y - t)^2$$, where $$t$$ is the true answer. For the first weight we multiply three links:

$$
\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial y} \cdot \frac{\partial y}{\partial h} \cdot \frac{\partial h}{\partial w_1} = 2(y - t) \cdot w_2 \cdot x
$$

The first factor says how the loss reacts to the output. The slope of a square $$u^2$$ is $$2u$$, and here $$u = y - t$$. The second says how the output reacts to the hidden value. The third says how the hidden value reacts to the weight.

Now with numbers. Let $$x = 1$$, $$w_1 = 2$$, $$w_2 = 3$$ and $$t = 5$$.

| Step | Calculation | What it says |
|---|---|---|
| Forward | $$h = 2 \cdot 1 = 2$$, then $$y = 3 \cdot 2 = 6$$ | the answer |
| Loss | $$(6 - 5)^2 = 1$$ | how wrong it is |
| Slope at the output | $$2 \cdot (6 - 5) = 2$$ | more output, more loss |
| Slope for $$w_1$$ | $$2 \cdot 3 \cdot 1 = 6$$ | the three links |
| Slope for $$w_2$$ | $$2 \cdot h = 2 \cdot 2 = 4$$ | a shorter chain |

With $$\eta = 0.05$$ the weights become $$1.7$$ and $$2.8$$. The new output is $$1.7 \times 2.8 = 4.76$$, and the loss falls from 1 to about 0.06.

Real networks differ in two ways. A hidden value usually feeds several neurons, so there are several ways to the loss. Multiply along each way, then **add** the results. And each neuron has its curve, which adds one more link.

<details><summary>The same example with a sigmoid in the middle</summary>

The sigmoid is $$\sigma(z) = \frac{1}{1 + e^{-z}}$$, and its slope is $$\sigma(z)(1 - \sigma(z))$$. Now $$h = \sigma(w_1 x)$$, and the chain gets that slope as an extra factor:

$$
\frac{\partial L}{\partial w_1} = 2(y - t) \cdot w_2 \cdot h(1 - h) \cdot x
$$

Take $$x = 1$$, $$w_1 = 0$$, $$w_2 = 3$$ and $$t = 1$$. Then $$h = 0.5$$ and $$y = 1.5$$. The derivative is $$2 \cdot 0.5 \cdot 3 \cdot 0.25 \cdot 1 = 0.75$$. Without such a curve, two layers are no stronger than one: $$w_2 w_1 x$$ is still a straight line.
</details>

The saving is in the reuse. The term $$2(y - t)$$ is worked out once and passed to every weight behind it. So one trip backward costs about as much as a few trips forward, even with millions of weights. This is **backpropagation**. It finds the slopes. Gradient descent then uses them to change the weights.

## How the idea came, more than once

Hinton has told the story [in an interview](https://learn.deeplearning.ai/specializations/deep-learning/lesson/yeck9/geoffrey-hinton-interview). The idea of 1982 was "mainly" Rumelhart's. Hinton then left it for the Boltzmann machine. In 1984 he tried it again, to compare the two, and it worked much better. He told this to Martin Ford for the book *Architects of Intelligence* (2018). Later he learned that others had been there before.

> "[U]sing the chain rule to get derivatives was not a novel idea."
>
> Geoffrey Hinton, Nobel Prize in Physics 2024, [interview with Andrew Ng](https://learn.deeplearning.ai/specializations/deep-learning/lesson/yeck9/geoffrey-hinton-interview)

He is right, and the list is worth knowing. Seppo Linnainmaa described the efficient backward method in his [master's thesis of 1970](https://people.idsia.ch/~juergen/linnainmaa1970thesis.pdf) in Helsinki, to study rounding errors. Paul Werbos worked on a related method in his thesis of 1974, and [applied it to neural networks in 1982](https://people.idsia.ch/~juergen/who-invented-backpropagation.html). Historians still argue about the shares. Two of these links lead to pages by Jürgen Schmidhuber, who takes part in that debate.

So what was new in 1986? The proof that it is useful. The paper in *Nature* gave a network facts about two families, for example that Colin has an aunt, Jennifer. It saw 100 of the 104 facts, and never anything about what the names mean. Inside, its hidden neurons had come to stand for things like a person's generation and branch of the family. Nobody had told it that such things exist.

[![Figure 2 of the 1986 paper: an English and an Italian family tree with the same shape](/img/writings/history/h1-family.png)](/img/writings/history/h1-family.png)

> [!PAPER] Rumelhart, Hinton and Williams (1986), Learning representations by back-propagating errors · page 1
> [![The title and abstract of the Nature paper, with the sentence about internal hidden units that come to represent important features marked](/img/writings/history/h1-backprop.png)](/img/writings/history/h1-backprop.png)
>
> **What it says:** hidden units "which are not part of the input or output come to represent important features of the task domain".
>
> **What it means:**
>
> The hidden layer invents its own words for the problem. This is the answer to the question that was open in 1969. Hinton thinks that the family example is what convinced one of the referees. The paper is honest about limits too. It says that the method may stop in a valley that is not the deepest. And in this form, it says, the method is not a plausible model of learning in brains.

## Run it: XOR falls

Two hidden neurons, nine numbers to learn, and the table that stopped the perceptron.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="A network for XOR. Two inputs feed two hidden neurons. One fires when only the first input is on, the other when only the second is on. The output fires when either of them fires."><circle class="sk-f0" cx="70" cy="110" r="31"/><path class="sk-l0" d="M60.1 80.5 C65.3 77.8, 73.3 77.5, 79.3 79.9 C85.3 82.3, 92.9 89.1, 96 94.9 C99.1 100.7, 99 108.6, 97.8 115 C96.5 121.3, 93.3 128.6, 88.6 133.1 C83.9 137.6, 75.8 141.9, 69.5 142 C63.2 142.1, 55.6 138.2, 50.7 133.8 C45.9 129.4, 41.2 122.2, 40.3 115.5 C39.5 108.9, 42.2 99.7, 45.5 93.8 C48.9 87.8, 57.7 82.2, 60.5 80 C63.3 77.8, 61.9 80.2, 62.2 80.7 M83.8 81.9 C89 84.7, 94.9 92.4, 97.2 98.6 C99.4 104.8, 99.1 112.9, 97.5 119.3 C95.8 125.6, 92.2 132.9, 87.2 136.7 C82.3 140.4, 74.1 142.8, 67.7 141.8 C61.2 140.9, 52.9 136.1, 48.6 131 C44.4 125.8, 42.8 117.7, 42.3 110.9 C41.7 104.2, 42.1 95.6, 45.5 90.4 C48.8 85.1, 56.3 80.9, 62.5 79.6 C68.6 78.4, 78.9 82.5, 82.5 82.9 C86.1 83.2, 84.1 81, 84.1 81.6"/><text class="sk-t sk-b" x="70" y="116.8" font-size="20" text-anchor="middle">1st</text><circle class="sk-f0" cx="70" cy="250" r="31"/><path class="sk-l0" d="M84.1 221.9 C89.6 224.6, 94.3 232.2, 96.8 238.3 C99.2 244.3, 100.5 252, 98.8 258.3 C97.1 264.7, 92 272.4, 86.5 276.3 C80.9 280.2, 71.9 282.8, 65.5 281.9 C59.1 281.1, 52 276.2, 48 271.2 C44.1 266.3, 42.2 258.7, 41.8 252.1 C41.4 245.4, 42 236.8, 45.5 231.4 C49 226.1, 55.4 220.9, 62.6 220.1 C69.9 219.3, 83.8 224.6, 89 226.8 C94.2 229.1, 94.1 233.4, 93.9 233.9 M78.1 220.3 C83.9 221.9, 90 228.4, 93.7 234.1 C97.5 239.8, 101.5 248.1, 100.6 254.4 C99.7 260.8, 93.1 267.6, 88.3 272.1 C83.4 276.6, 77.5 281.1, 71.6 281.3 C65.6 281.5, 57.3 277.8, 52.5 273.5 C47.7 269.2, 44.2 262, 42.9 255.4 C41.5 248.8, 41.6 239.6, 44.3 233.8 C47 228.1, 53.5 223.4, 59.3 221.2 C65 219, 75.9 220.8, 79 220.5 C82.1 220.1, 78.1 218.6, 77.7 219"/><text class="sk-t sk-b" x="70" y="256.8" font-size="20" text-anchor="middle">2nd</text><path class="sk-l3 sk-thick" d="M105.7 110.7 C125.2 108.5, 140.9 110.7, 196.9 109.5 M106.2 110.4 C141.2 109.4, 177.4 110.4, 196.9 110.9"/><path class="sk-l3" d="M195.4 109.9 C193.3 111.9, 191.7 112.9, 184.1 117.5 M196.2 109.9 C193.4 111, 191.2 112.6, 184.5 116.9"/><path class="sk-l3" d="M196.6 109.5 C193.9 109, 192.2 107.7, 184.6 103.4 M196.3 110.4 C193.7 108.9, 191.2 107.2, 184.7 103.4"/><path class="sk-l3 sk-thick" d="M106.3 251.7 C122 250.6, 141.2 252, 196.5 248.6 M105.1 250.2 C129.4 250.6, 152.2 249.7, 196 250"/><path class="sk-l3" d="M195.7 250.2 C193.7 251, 191.8 253.3, 185.5 257.1 M195.8 249.8 C192.7 252.1, 189.4 253.4, 185 256.6"/><path class="sk-l3" d="M195.2 249.8 C194.4 248, 190.9 248, 184.4 243.1 M196 250.3 C192.3 248.1, 189.4 246.1, 185.2 243.1"/><path class="sk-lbad" d="M100.9 130.3 C117.8 153.2, 137.4 167.9, 196.1 226.1 M100.3 132 C132.1 161.1, 161.4 190, 195.2 223.2"/><path class="sk-lbad" d="M195.9 224.6 C193.8 223.7, 191.3 222.2, 183.8 221.2 M196.2 223.7 C191.7 223, 187.5 222.4, 183.2 220.8"/><path class="sk-lbad" d="M195.4 224.2 C194.8 221.4, 194.1 218.4, 192 210.9 M196.4 224.2 C194.5 219.4, 193.3 214.9, 192.6 211.8"/><path class="sk-lbad" d="M101.6 227.3 C119.4 207.6, 138.3 189.1, 195.7 137.2 M99.3 227.7 C136.8 191.3, 173.3 155.6, 196.6 136.6"/><path class="sk-lbad" d="M196.1 135.3 C196.1 137.8, 195.2 140.7, 193 148.3 M195.9 135.6 C195.4 138.4, 194.4 141.4, 193 148.7"/><path class="sk-lbad" d="M195.7 136.5 C193.3 137, 190.5 136.8, 182.6 139.6 M196 136.1 C193 136.3, 190.5 137.2, 183.1 138.9"/><path class="sk-f1" d="M214 70L350 70Q362 70 362 82L362 138Q362 150 350 150L214 150Q202 150 202 138L202 82Q202 70 214 70Z"/><path class="sk-l1" d="M211.8 70.3 C242.6 70, 268.7 69.2, 349.3 70.3 M214.4 69.5 C246.9 70.7, 281.4 70.7, 349.8 69.8 M350 70 C359.7 70.3, 361.2 73, 363.5 82.7 M352 71.8 C360.2 68.4, 363.5 73, 364 83.5 M361.9 83.3 C362.7 101.4, 360.1 119.1, 360.9 139.7 M362 82.4 C362.1 92.7, 361.6 104.9, 360.9 138.4 M362 138 C362.3 145, 359.6 149.6, 350.4 152.2 M361.4 139.9 C363.7 147.1, 355.6 148.1, 348.1 148.1 M350.5 148.5 C308.5 151.8, 269.4 151.1, 216.1 149.4 M349.2 150.8 C304.7 148.3, 262.2 147.3, 214.7 149.4 M214 150 C206.4 151.1, 203.6 144.5, 201.4 138.2 M214.1 149.3 C207.5 151.2, 204 144.3, 203.8 136.5 M200.7 138.7 C203.8 115, 202.6 95, 203.3 81.5 M202.7 136.9 C201 120.6, 202.5 104.1, 202.9 81.5 M202 82 C204.1 74.7, 207.6 69.5, 213.5 68.3 M200 82.4 C201.5 71.9, 208.4 67.5, 213.6 70.1 M214 70 C214 70, 214 70, 214 70 M214 70 C214 70, 214 70, 214 70"/><text class="sk-t sk-b" x="282" y="104" font-size="20" text-anchor="middle">only the 1st</text><text class="sk-t" x="282" y="129.6" font-size="20" text-anchor="middle">is on</text><path class="sk-f1" d="M214 210L350 210Q362 210 362 222L362 278Q362 290 350 290L214 290Q202 290 202 278L202 222Q202 210 214 210Z"/><path class="sk-l1" d="M214.9 209.1 C240.1 210.5, 270.3 210.9, 350.6 208.5 M214.8 210.9 C251.4 210.1, 288.4 209.5, 350.3 209.5 M350 210 C358 209.8, 361.5 212, 363.9 223.9 M351.2 211.5 C356.6 210.1, 361.8 214, 364.4 222.7 M362.2 223.9 C360.7 236.2, 363.2 251.5, 363.6 279.7 M363 222.5 C363.5 241.2, 363.1 261.8, 361.8 277.5 M362 278 C359.9 287.8, 359.1 291.8, 350.5 289.6 M361.2 277.8 C361 283.7, 357.8 292.2, 350.2 292.4 M348.9 289.4 C304.5 292.9, 263.7 291.3, 216.1 289.9 M350.8 290.8 C300.2 289.2, 252.3 289.6, 213.8 289.5 M214 290 C206.9 289.1, 203.6 287.3, 200.2 277.7 M215.3 289.4 C207.9 290.4, 199.9 284, 200.2 279.2 M204.1 279.9 C201.6 259.7, 201.6 236.7, 203.7 222 M201.2 277.5 C201.7 266, 202 254, 202.5 222.4 M202 222 C200.1 215.2, 204.3 210.2, 215.2 210.2 M200.4 221.7 C201.4 215.8, 206.7 210.1, 212 207.9 M214 210 C214 210, 214 210, 214 210 M214 210 C214 210, 214 210, 214 210"/><text class="sk-t sk-b" x="282" y="244" font-size="20" text-anchor="middle">only the 2nd</text><text class="sk-t" x="282" y="269.6" font-size="20" text-anchor="middle">is on</text><path class="sk-l3 sk-thick" d="M365.7 114 C382 122.8, 395.2 133.2, 441.9 161.1 M365 116.1 C388.1 129.7, 409.5 141.3, 440.7 159.2"/><path class="sk-l3" d="M439.4 160.4 C436.7 160.7, 435 160.2, 426.6 159.8 M439.8 159.7 C435.8 160.2, 431.5 160.3, 426.6 159.7"/><path class="sk-l3" d="M440.6 160 C438.8 158.1, 438.4 155.7, 433.9 149.3 M439.9 160.2 C438.3 156.3, 435.9 152.4, 433.7 148.9"/><path class="sk-l3 sk-thick" d="M366.3 243 C383 235.2, 395.3 227.2, 441.5 200.2 M366.1 243.9 C393.3 228.3, 418.3 211.8, 439.9 200.6"/><path class="sk-l3" d="M439.7 199.2 C438.5 202, 437.8 205.1, 433.3 210.9 M440.2 199.7 C437.6 204.3, 435.5 208.8, 434 211.6"/><path class="sk-l3" d="M439.2 200.4 C437.8 199.5, 434.1 200.6, 426.9 200.3 M440.3 200.2 C434.6 199.8, 429.4 199.8, 427.3 200"/><path class="sk-f2" d="M458 140L564 140Q576 140 576 152L576 208Q576 220 564 220L458 220Q446 220 446 208L446 152Q446 140 458 140Z"/><path class="sk-l2" d="M458.9 139.9 C477.8 142.1, 500.2 142.2, 565.1 139.3 M457.1 139.6 C482.1 138.8, 505 138.3, 563.1 139.8 M564 140 C573.4 140.6, 577.4 143.9, 576.2 153.3 M563.6 139.9 C570.5 142.1, 573.8 146.2, 576.5 152.4 M573.9 153.5 C578.3 171.9, 577.1 191.7, 575.1 209.5 M575.1 151.5 C575.9 165.4, 576.8 177.4, 575 207.3 M576 208 C574.8 215.2, 570 219.5, 565.4 219.6 M574.3 206.3 C576.5 214.9, 571.8 220.7, 564.4 217.6 M565.3 221.1 C535 220.5, 504.9 221.6, 460.1 218.9 M564.9 220.7 C543.3 219.4, 519.9 220.1, 457.6 220.4 M458 220 C450.3 218.8, 447.4 214.6, 444.7 208.5 M458.6 219.8 C449.9 219.9, 445.4 217.7, 444 207.8 M445.4 209.4 C446.2 189.6, 445.8 174.1, 446 151.1 M445.8 207.6 C446.7 186.8, 447.5 164.2, 445.7 151.9 M446 152 C447 144.7, 451 140.8, 458.3 140.4 M447.4 151.1 C444.4 142.6, 449 138.4, 460.1 142.1 M458 140 C458 140, 458 140, 458 140 M458 140 C458 140, 458 140, 458 140"/><text class="sk-t sk-b" x="511" y="174" font-size="20" text-anchor="middle">either</text><text class="sk-t" x="511" y="199.6" font-size="20" text-anchor="middle">of them</text><text class="sk-t" x="70" y="50" font-size="21" text-anchor="middle">inputs</text><text class="sk-t" x="282" y="50" font-size="21" text-anchor="middle">hidden layer</text><text class="sk-t" x="511" y="120" font-size="21" text-anchor="middle">output</text><text class="sk-t" x="300" y="352" font-size="20" text-anchor="middle">green: push up     red: hold down</text></svg><figcaption>What a hidden layer can do for XOR. Each hidden neuron draws one line. The output neuron joins their answers with OR.</figcaption></figure>

[![Terminal: the worked example, then a small network that learns XOR. 78 of 100 random starts succeed](/img/writings/history/h1_backprop-run.png)](/img/writings/history/h1_backprop-run.png)

Look at the two hidden columns. One neuron has learned "only the second input is on", the other "only the first". That is the plan in the drawing, but nobody gave the network this plan.

You can see the plan grow in the answers of the network.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h1_fold"></div><figcaption>What the small network answers at every point of the square, from the first step to the last. A flat sheet bends until two opposite corners are high. Press "Hidden 1" and "Hidden 2" to see the two simple slopes that it is made of.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 720 330" role="img" aria-label="Loss of the XOR network against training steps: 0.263 at the start, 0.247 after 100 steps, 0.041 after 200, 0.002 after 500."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="280.0" x2="590" y2="280.0"/><text class="t-tick" x="56.0" y="284.0" text-anchor="end">0</text><line class="grid" x1="64" y1="196.7" x2="590" y2="196.7"/><text class="t-tick" x="56.0" y="200.7" text-anchor="end">0.1</text><line class="grid" x1="64" y1="113.3" x2="590" y2="113.3"/><text class="t-tick" x="56.0" y="117.3" text-anchor="end">0.2</text><line class="grid" x1="64" y1="30.0" x2="590" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">0.3</text><text class="t-tick" x="64.0" y="300.0" text-anchor="middle">0</text><text class="t-tick" x="169.2" y="300.0" text-anchor="middle">200</text><text class="t-tick" x="274.4" y="300.0" text-anchor="middle">400</text><text class="t-tick" x="379.6" y="300.0" text-anchor="middle">600</text><text class="t-tick" x="484.8" y="300.0" text-anchor="middle">800</text><text class="t-tick" x="590.0" y="300.0" text-anchor="middle">1,000</text><line class="axis" x1="64" y1="280" x2="590" y2="280"/><polyline class="l1" points="64.0,60.6 90.3,71.8 116.6,74.1 142.9,110.9 169.2,246.0 195.5,270.4 221.8,274.9 248.1,276.6 274.4,277.5 300.7,278.0 327.0,278.4 353.3,278.6 379.6,278.8 405.9,278.9 432.2,279.0 458.5,279.1 484.8,279.2 511.1,279.3 537.4,279.3 563.7,279.4 590.0,279.4"/><g class="mark"><title>loss, 0: 0.263</title><circle class="s1 ring" cx="64.0" cy="60.6" r="5"/></g><g class="mark"><title>loss, 50: 0.250</title><circle class="s1 ring" cx="90.3" cy="71.8" r="5"/></g><g class="mark"><title>loss, 100: 0.247</title><circle class="s1 ring" cx="116.6" cy="74.1" r="5"/></g><g class="mark"><title>loss, 150: 0.203</title><circle class="s1 ring" cx="142.9" cy="110.9" r="5"/></g><g class="mark"><title>loss, 200: 0.041</title><circle class="s1 ring" cx="169.2" cy="246.0" r="5"/></g><g class="mark"><title>loss, 250: 0.011</title><circle class="s1 ring" cx="195.5" cy="270.4" r="5"/></g><g class="mark"><title>loss, 300: 0.006</title><circle class="s1 ring" cx="221.8" cy="274.9" r="5"/></g><g class="mark"><title>loss, 350: 0.004</title><circle class="s1 ring" cx="248.1" cy="276.6" r="5"/></g><g class="mark"><title>loss, 400: 0.003</title><circle class="s1 ring" cx="274.4" cy="277.5" r="5"/></g><g class="mark"><title>loss, 450: 0.002</title><circle class="s1 ring" cx="300.7" cy="278.0" r="5"/></g><g class="mark"><title>loss, 500: 0.002</title><circle class="s1 ring" cx="327.0" cy="278.4" r="5"/></g><g class="mark"><title>loss, 550: 0.002</title><circle class="s1 ring" cx="353.3" cy="278.6" r="5"/></g><g class="mark"><title>loss, 600: 0.001</title><circle class="s1 ring" cx="379.6" cy="278.8" r="5"/></g><g class="mark"><title>loss, 650: 0.001</title><circle class="s1 ring" cx="405.9" cy="278.9" r="5"/></g><g class="mark"><title>loss, 700: 0.001</title><circle class="s1 ring" cx="432.2" cy="279.0" r="5"/></g><g class="mark"><title>loss, 750: 0.001</title><circle class="s1 ring" cx="458.5" cy="279.1" r="5"/></g><g class="mark"><title>loss, 800: 0.001</title><circle class="s1 ring" cx="484.8" cy="279.2" r="5"/></g><g class="mark"><title>loss, 850: 0.001</title><circle class="s1 ring" cx="511.1" cy="279.3" r="5"/></g><g class="mark"><title>loss, 900: 0.001</title><circle class="s1 ring" cx="537.4" cy="279.3" r="5"/></g><g class="mark"><title>loss, 950: 0.001</title><circle class="s1 ring" cx="563.7" cy="279.4" r="5"/></g><g class="mark"><title>loss, 1,000: 0.001</title><circle class="s1 ring" cx="590.0" cy="279.4" r="5"/></g><line class="grid" x1="596.0" y1="279.4" x2="606.0" y2="279.4"/><rect class="s1" x="610.0" y="274.4" width="10" height="10" rx="2"/><text class="t-note" x="626.0" y="283.4" text-anchor="start">loss: 0.001</text><text class="t-tick" x="327.0" y="320.0" text-anchor="middle">training steps</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">loss</text></svg><figcaption>The loss of the run in the picture. For about 100 steps almost nothing seems to happen. Then the hidden neurons find their jobs, and the loss falls fast.</figcaption></figure>

Look at the last line as well. The start must be random, because two equal hidden neurons would get equal gradients and stay equal for ever. Our start weights are random numbers around 0, and the learning rate is 5. We count a start as a success if all four outputs are on the right side of 0.5.

Only 78 of our 100 starts got there within 5,000 steps. We did not study why the other 22 failed. The 1986 paper reports trouble of this kind in networks with "just enough connections to perform the task". A few more connections helped.

## 1989: what a network can be, and what it can read

In 1989 two groups proved how much a hidden layer can do: [George Cybenko](https://doi.org/10.1007/bf02551274), and [Kurt Hornik, Maxwell Stinchcombe and Halbert White](https://doi.org/10.1016/0893-6080(89)90020-8). This is the **universal approximation theorem**. Take any continuous function on a limited range that includes its ends, such as the numbers from 0 to 1. Take a network with one hidden layer of sigmoid neurons and a plain sum at the output.

With enough neurons, its largest error can be as small as you like. The theorem says that such a network exists. It does not say how many neurons you need, or how to find the weights.

> [!DEFINITION] Overfitting
> A model overfits when it learns the accidents of its examples and not the real pattern. It does well on the examples that it saw, and badly on new ones. A network that can fit anything can also fit noise.

### LeNet reads handwritten digits

In the same year Yann LeCun and his colleagues at Bell Labs trained a network with backpropagation. It learned to [read single handwritten digits](https://doi.org/10.1162/neco.1989.1.4.541), cut out of zip codes on real mail. It slid small detectors across the picture, and did not look at everything at once. That design is a **convolutional network**. A later version, LeNet-5, was described in 1998.

> [!PAPER] LeCun, Bottou, Bengio and Haffner (1998), Gradient-Based Learning Applied to Document Recognition · Fig. 2 · page 7
> [![Figure 2 of the LeNet-5 paper: a 32 by 32 input image of the letter A, then convolution and subsampling layers C1, S2, C3 and S4, then full connections C5, F6 and a 10-unit output](/img/writings/history/h-lenet.png)](/img/writings/history/h-lenet.png)
>
> **What it says:** each plane is a feature map, "a set of units whose weights are constrained to be identical".
>
> **What it means:**
>
> "Identical" means that one detector is used again at every place in the picture. Layers C1 and C3 find small patterns, and S2 and S4 shrink the maps. The last layers give ten outputs, one for each digit. [The story of the CNN](history-the-story-of-the-cnn.md) follows this design from a cat's brain to today.

## What came of it, and what may come next

In 2024 the two stories of the 1980s met in Stockholm. Hopfield and Hinton shared the Nobel Prize in Physics "for foundational discoveries and inventions that enable machine learning with artificial neural networks". Some researchers objected that earlier work, such as Amari's, was not honoured.

<figure><img src="/img/writings/history/h1-nobel.jpg" alt="John Hopfield and Geoffrey Hinton standing side by side on a stage" loading="lazy" /><figcaption>Geoffrey Hinton (left) and John Hopfield (right) at a press conference of the Nobel week in Stockholm, December 2024. Photo: Arthur Petron, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

Backpropagation trains almost every large model of today. The networks have grown from nine numbers to more than a trillion, but each step is still the same: forward, loss, backward, a small change.

One question from 1986 is still open. The authors wrote that their method, in that form, is not a plausible model of learning in brains. They hoped for a more natural one. Researchers still look for it, and for ways to train that need less memory and energy.

> [!NOTE] A thought
> Hinton still calls the Boltzmann machine "a much more interesting idea, even though it doesn't work as well". He tried backpropagation again to compare the two, and his favourite lost. I like that he tells this himself. It is a good habit to give your second favourite idea a fair test.

> [!TAKEAWAYS]
> - A loss says how wrong a model is. Gradient descent changes the weights in small steps to make it smaller.
> - Backpropagation multiplies the links on each way from the loss back to a weight, and adds the ways. It was found several times. The 1986 paper showed that hidden layers learn useful features.
> - A network with one hidden layer of sigmoid neurons can come close to any continuous function on a limited range. The proof does not find the weights.

## Check yourself

<details><summary>In the worked example, let x = 2 and keep w₁ = 2, w₂ = 3 and t = 5. What is the derivative for w₁?</summary>

h = 4 and y = 12. So 2(12 − 5) × 3 × 2 = 84.
</details>

<details><summary>The weight is 3, its derivative is −2 and the learning rate is 0.1. What is the new weight?</summary>

3 − 0.1 × (−2) = 3.2. A negative slope says that a slightly larger weight makes the loss smaller. A step that is too large can jump over the valley.
</details>

<details><summary>Why does backpropagation not work with the hard switch?</summary>

The switch is flat almost everywhere, so its slope is zero and gives no hint. A curve with a slope tells how much each small change helps.
</details>

These networks see one picture at a time and then forget it. A sentence needs a memory: [Teaching a Network to Remember](history-teaching-a-network-to-remember.md).


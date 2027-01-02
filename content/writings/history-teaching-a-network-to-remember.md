---
title: "Teaching a Network to Remember"
description: "1990 to 1997: a network that guesses the next letter and finds words, a student who finds out why networks forget, and the LSTM, a memory with gates."
date: 2027-01-01
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 5
motif: timeline
accent: "#e0a96d"
---

manyyearsagoaboyandgirl. You can read that, although nobody put in the spaces. How do you know where a word ends? In about 1990 Jeffrey Elman, a language scientist in San Diego, [gave lines like this one](https://langev.com/pdf/elman90findingStructure.pdf) to a small neural network. It had one job: guess the next letter.

> "Time is clearly important in cognition."
>
> Jeffrey Elman, [Finding Structure in Time](https://langev.com/pdf/elman90findingStructure.pdf), 1990

[Backpropagation had just made hidden layers useful](history-neural-networks-learn-again.md). But the examples there were one fixed input at a time. Speech and text arrive piece by piece. The authors of 1986 had already drawn a network with a loop, and now people began to use the idea. This page is about memory: how networks got it, why they lost it again, and how a gate saved it.

> [!TIP] The whole page in one minute
> A recurrent network carries a summary from step to step. To learn, the gradient must travel back through the steps, and it often shrinks on the way. After a few dozen steps, almost nothing may be left. The LSTM of 1997 adds a track where memory and gradient can travel almost unchanged. Gates decide what goes on it.

## 1990: a network that reads

Elman's first choice was not obvious. You could show a network the whole sentence at once, with one place for each word. But then a sentence that is one word longer does not fit, and the same word at another place looks like something new. Elman built on an idea of Michael Jordan from 1986. Give the network its own last state as an extra input.

> [!DEFINITION] Recurrent neural network (RNN)
> A network that reads a sequence one step at a time. At each step it mixes the new input with its own **hidden state** from the step before. The result is the new hidden state.

It is like reading a book with one small index card for your notes. After each word, you write a new card from the old card and the new word.

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="A recurrent network reads three words. At each step it takes the old card and the new word, and writes a new card. The same weights are used each time."><path class="sk-f4" d="M38 262L124 262Q136 262 136 274L136 298Q136 310 124 310L38 310Q26 310 26 298L26 274Q26 262 38 262Z"/><path class="sk-l4" d="M35.8 260.6 C57.1 262.8, 72.5 262.5, 122.3 260.6 M37.4 261.8 C67 262.8, 98.8 262.8, 123.9 261.2 M124 262 C131.1 260.6, 135.7 265.7, 136.5 275.7 M124.7 262.6 C134.4 261.5, 136.5 265.7, 136.7 276.2 M136 275.9 C136.5 283.3, 137.2 289, 135.6 300 M135.3 274.1 C135.1 280.9, 136.4 286.1, 136.4 298.9 M136 298 C134.6 305.7, 131.1 309.9, 122.7 312.2 M137.3 298.6 C134.9 304.7, 129.5 311, 121.7 307.7 M124.2 309.5 C93.6 311.4, 59.7 309.7, 40.2 311.3 M123 311 C103.6 309.6, 82 310, 39 309.8 M38 310 C31.6 311.8, 28 305.5, 24.3 296.6 M39.5 308.3 C30.5 312.1, 25 307.1, 28.3 299.2 M25.6 299.7 C28.1 288.3, 27.7 284, 26.4 275.3 M25.5 296.9 C25.5 288.4, 25.9 280.5, 26.3 274.6 M26 274 C26.7 267.7, 30.5 260.4, 39.3 260 M26.8 275.6 C27.5 265.3, 30.8 262.8, 39.6 263.7 M38 262 C38 262, 38 262, 38 262 M38 262 C38 262, 38 262, 38 262"/><text class="sk-t" x="81" y="292.8" font-size="20" text-anchor="middle">the</text><path class="sk-l4 sk-thick" d="M81.9 259.9 C80.1 246.8, 82.4 237.4, 80.6 207.3 M80.8 257 C82.1 238.2, 81.2 220.5, 81.4 204.9"/><path class="sk-l4" d="M80.9 206.3 C82.8 207.6, 83.3 210.6, 88 217 M81.1 206.1 C83.6 210.1, 86.6 214.8, 88 217.4"/><path class="sk-l4" d="M80.4 205.9 C79.2 208.8, 78.5 210.7, 73.5 217.9 M81.2 205.9 C79.4 208, 78.1 210.5, 74 217.3"/><path class="sk-f1" d="M30 112L132 112Q144 112 144 124L144 188Q144 200 132 200L30 200Q18 200 18 188L18 124Q18 112 30 112Z"/><path class="sk-l1" d="M31.6 110.5 C50.9 112.6, 72.8 112.8, 131.2 112.3 M31 113 C54.9 112, 79 111.7, 131.6 112.3 M132 112 C141.1 113, 144.8 116.1, 146 126 M133.7 111.7 C138 113.3, 142.6 114.7, 146.5 123.1 M145.2 123.8 C144 139.6, 143.1 154.7, 145.9 189.9 M145 124.8 C144.6 142, 144.5 160.1, 143.3 187.2 M144 188 C141.9 198, 141.7 199.8, 131.2 200.9 M144.7 189 C142.3 196.1, 141.1 202.4, 133.4 200 M130.4 198.6 C103.4 203, 80.4 202.2, 32.2 198.8 M132.9 201 C92.3 201, 54.1 200.1, 29.3 200.3 M30 200 C21.4 198.5, 19.9 197.7, 16 188.9 M31.7 198.6 C24.2 198.9, 15.7 196.3, 15.8 189.8 M17.9 190 C17.1 163.5, 17.1 140, 20 122.9 M18.2 187.2 C17.7 175.3, 17.9 160.9, 18.8 123.7 M18 124 C16 115.5, 22.2 113.2, 29.5 113.2 M16.1 122.8 C18.9 115.6, 21.1 113.3, 30.3 109.7 M30 112 C30 112, 30 112, 30 112 M30 112 C30 112, 30 112, 30 112"/><text class="sk-t sk-b" x="81" y="150.2" font-size="19.5" text-anchor="middle">card 1</text><text class="sk-t" x="81" y="175.1" font-size="19.5" text-anchor="middle">after the</text><path class="sk-l2 sk-thick" d="M148.3 157.7 C156.4 156.3, 168 157.8, 200.5 154.6 M147.1 156.2 C161.6 156.7, 174.7 155.8, 200 156"/><path class="sk-l2" d="M199.7 156.2 C197.7 157, 195.8 159.3, 189.5 163.1 M199.8 155.8 C196.7 158.1, 193.4 159.4, 189 162.6"/><path class="sk-l2" d="M199.2 155.8 C198.4 154, 194.9 154, 188.4 149.1 M200 156.3 C196.3 154.1, 193.4 152.1, 189.2 149.1"/><path class="sk-f4" d="M224 262L310 262Q322 262 322 274L322 298Q322 310 310 310L224 310Q212 310 212 298L212 274Q212 262 224 262Z"/><path class="sk-l4" d="M224.9 260.3 C240.3 264.7, 258 260.9, 310.1 264.1 M224.3 262 C252.2 261.7, 278.3 261.1, 309.2 261.2 M310 262 C316.7 261, 323.9 266.5, 321.2 272 M308.3 260.7 C316.7 260.1, 323.8 263.8, 321.2 275.1 M320 276.2 C322.9 282.5, 320.4 289.2, 321.8 299.8 M322.6 273.3 C322.6 280.7, 323.2 287.2, 322.5 297.7 M322 298 C323.5 305.9, 317.9 309.7, 309.7 309.7 M322.2 299.4 C319.6 307.5, 317.7 308.6, 310.1 312.2 M311 312.1 C278.6 307.6, 249 307.7, 226.1 310.8 M310.7 310.9 C282.6 310.2, 254.9 310.1, 223.9 310.8 M224 310 C217.5 309.5, 213.8 305.6, 214.1 296.9 M226 308.9 C214.9 310.8, 213.4 305.5, 210.4 300.5 M212.3 296 C212.3 293.9, 212.7 286.3, 211.1 274.9 M212.8 297.5 C212.9 291.9, 212.6 285.3, 211.1 274.9 M212 274 C211.6 267.7, 215.9 261.7, 226.1 262 M211.8 274.3 C212.4 266, 218.5 263.8, 223 260.7 M224 262 C224 262, 224 262, 224 262 M224 262 C224 262, 224 262, 224 262"/><text class="sk-t" x="267" y="292.8" font-size="20" text-anchor="middle">river</text><path class="sk-l4 sk-thick" d="M266.7 259.6 C268.2 248.3, 268.3 235.3, 268.4 206.3 M267.7 257.2 C267.5 240.3, 267.9 223.5, 266.7 204.9"/><path class="sk-l4" d="M266.4 206.2 C267.8 208.2, 269.1 209.9, 273.1 216.6 M267.4 206.2 C269.2 210, 271.7 214.2, 273.8 217.5"/><path class="sk-l4" d="M267.6 205.7 C265.8 207.8, 264.3 210, 260.2 217.6 M266.7 205.9 C264.9 210.2, 262.1 214.4, 260.5 217.4"/><path class="sk-f1" d="M216 112L318 112Q330 112 330 124L330 188Q330 200 318 200L216 200Q204 200 204 188L204 124Q204 112 216 112Z"/><path class="sk-l1" d="M216.3 110.1 C238.5 110.1, 258.3 111.2, 319 111.4 M215.6 110.9 C237.4 111.1, 257.6 112.4, 319.1 112.3 M318 112 C326.7 113.3, 328.6 117, 330.7 122.3 M317.3 109.8 C325.3 112, 330 118, 331 122 M329.2 124.1 C331.8 140.4, 332.2 157.9, 332.1 189.8 M330.2 124 C328.9 142.6, 330.2 162.9, 329.4 188.2 M330 188 C330.7 193.8, 324.1 199.7, 318.2 198.4 M329.6 189.7 C332.1 193.9, 324.3 199.9, 316.7 199.5 M317.2 201.2 C293 198.9, 265.7 199.9, 218.1 198.4 M318.4 200.8 C292.6 201.8, 265.4 200.3, 216.5 199.1 M216 200 C207.3 200.6, 205.7 197.8, 205.7 189.2 M218.2 199.1 C208.6 197.7, 204.1 194.7, 203 186.1 M204.7 186.3 C206 169, 206.7 155.2, 204.6 122.5 M203.3 187.9 C203.8 168.6, 203.3 151.9, 203.6 124 M204 124 C205.3 115.6, 207.6 110.1, 216.4 110.9 M205.6 125.9 C203.8 116.3, 208.7 114.3, 213.7 111.7 M216 112 C216 112, 216 112, 216 112 M216 112 C216 112, 216 112, 216 112"/><text class="sk-t sk-b" x="267" y="150.2" font-size="19.5" text-anchor="middle">card 2</text><text class="sk-t" x="267" y="175.1" font-size="19.5" text-anchor="middle">after river</text><path class="sk-l2 sk-thick" d="M333.1 157.4 C344 158, 353.5 156, 383.9 158 M334 156.3 C345.6 155.5, 358.4 156.1, 385.3 156.1"/><path class="sk-l2" d="M385.2 156.1 C384.3 157.5, 381.7 158.6, 374.6 162.8 M386.1 155.8 C382.9 157.2, 380.4 158.9, 374.8 162.6"/><path class="sk-l2" d="M386.3 155.7 C383.3 154.5, 382.2 153.2, 375.1 148.8 M386.3 156.3 C383.3 154.6, 380.3 152.6, 375 149.1"/><path class="sk-f4" d="M410 262L496 262Q508 262 508 274L508 298Q508 310 496 310L410 310Q398 310 398 298L398 274Q398 262 410 262Z"/><path class="sk-l4" d="M409.7 260 C427.9 259.9, 443.4 261.5, 497.9 263.1 M409 262.1 C435.2 262.9, 460.1 261.7, 496.7 261.2 M496 262 C502.3 261.3, 507.7 267.4, 505.9 272.6 M496.3 263.3 C504 263.8, 506.1 267, 505.8 274 M508.5 272 C509.3 281.8, 508.1 293.8, 508 299.7 M507.8 274.7 C507.3 280.5, 507.2 288.3, 508.6 298.7 M508 298 C508 306.1, 504.7 309.6, 496.7 311.5 M507.1 300.1 C509.4 305.3, 505.9 311.3, 498.4 311.8 M497.8 310.3 C468 310.4, 438.3 307.9, 412.1 310.3 M496.2 310.8 C461.5 308.5, 427.9 310.1, 411 309.7 M410 310 C403.4 311.6, 399.6 305.6, 399.4 297.2 M408 309.4 C404.3 309.6, 396.8 303.8, 397.6 296.8 M399.1 296.6 C396.5 290.3, 397.6 283.4, 400.1 274.5 M397.9 298.2 C398.1 290.7, 397.2 282.7, 398.1 273.1 M398 274 C396.5 267.8, 401.3 262.9, 408.6 264.1 M396.9 273 C397.2 266.6, 401 259.7, 411.5 262.6 M410 262 C410 262, 410 262, 410 262 M410 262 C410 262, 410 262, 410 262"/><text class="sk-t" x="453" y="292.8" font-size="20" text-anchor="middle">bank</text><path class="sk-l4 sk-thick" d="M451.4 259.2 C451.8 249.7, 454.2 237.7, 451.8 205.4 M452.4 257.3 C452.8 242.3, 452.3 226.4, 452 205"/><path class="sk-l4" d="M453.6 206 C454.3 208.7, 456.4 210.8, 459.8 217.8 M452.9 206.2 C455.6 209.8, 457.6 213.4, 459.5 217.5"/><path class="sk-l4" d="M453.1 205.6 C452.3 208.3, 450.1 210.9, 446.8 217.2 M453.1 206 C450.7 210, 447.9 213.7, 446.3 217.4"/><path class="sk-f3" d="M402 112L504 112Q516 112 516 124L516 188Q516 200 504 200L402 200Q390 200 390 188L390 124Q390 112 402 112Z"/><path class="sk-l3" d="M401.1 109.8 C421.7 112.1, 443.8 114.1, 502.4 110.5 M402.5 111.1 C440.3 112.4, 479.2 113.1, 504.4 112.4 M504 112 C512.3 113.6, 516.8 117.8, 515.4 123 M505.3 112.4 C512.7 110.7, 517.3 116.1, 515.6 126 M517.7 124.4 C518 145.6, 515.3 161.2, 513.9 189.6 M515.3 123.2 C515.3 145.4, 515.9 165.7, 515.6 187 M516 188 C515.2 194.1, 510.9 199.5, 505.2 200.3 M514.6 186.1 C516.8 196.7, 512.5 197.5, 505.1 199 M504 199.4 C478.1 201.9, 455.4 200.3, 404.1 197.9 M503.9 200.7 C470.3 199.8, 435.9 200.1, 401.4 200.2 M402 200 C393.2 198.3, 391.5 197.9, 391.1 189.5 M400.2 199.7 C393 201.5, 387.5 198.1, 390.2 187.5 M391.4 187 C388.7 166, 390.3 140.3, 389.2 122.1 M390.6 188.5 C389.4 164.2, 390.3 140.7, 390.6 124.4 M390 124 C390.2 115.6, 393 111.4, 403.2 112.9 M390.6 124.6 C388.6 116.9, 396.4 110.2, 402.2 113.6 M402 112 C402 112, 402 112, 402 112 M402 112 C402 112, 402 112, 402 112"/><text class="sk-t sk-b" x="453" y="150.2" font-size="19.5" text-anchor="middle">card 3</text><text class="sk-t" x="453" y="175.1" font-size="19.5" text-anchor="middle">after bank</text><text class="sk-t sk-b" x="300" y="42" font-size="23" text-anchor="middle">old card + new word = new card</text><text class="sk-t" x="300" y="76" font-size="20" text-anchor="middle">the same weights at every step</text><text class="sk-t" x="300" y="340" font-size="20" text-anchor="middle">time goes this way</text></svg><figcaption>The card is the only thing that goes from step to step. Everything that the network wants to remember must fit on it. In a real network the card holds numbers, and no words.</figcaption></figure>

$$
h_t = \tanh\big( W_h \, h_{t-1} + W_x \, x_t + b \big)
$$

$$x_t$$ is the input at step $$t$$, and $$h_{t-1}$$ is the old card. $$W_h$$ and $$W_x$$ are tables of weights that the network learns, and $$b$$ is a bias. The function $$\tanh$$ squeezes every number into the range from $$-1$$ to $$1$$. The result $$h_t$$ is the new card. The same weights are used at every step, so the sentence can have any length.

Take a card with one number, and let $$W_h = 0.5$$, $$W_x = 1$$ and $$b = 0$$. The old card says $$0.8$$ and the new input is $$0.6$$. Then $$h_t = \tanh(0.5 \times 0.8 + 1 \times 0.6) = \tanh(1.0) \approx 0.76$$.

This is the form that people use now. Elman's network had a sigmoid in place of $$\tanh$$. A second table of weights turned the card into a guess for the next letter. Each letter was written as five numbers, each 0 or 1. The loss was the squared difference between the guessed numbers and the real ones.

### It finds the words

Elman's text used only 15 different words. It had 1,270 words in all, which he cut into 4,963 letters without any spaces. His network had only 20 hidden units. It never became good at guessing. But look at where it was wrong.

At the first letter of a word, the error was usually high. Many letters could come next. Further inside the word, it tended to fall: after "yea", an "r" is likely. So the error gave a good hint where words begin, although nobody had told the network that words exist. It was only a hint. After "the", the network could not know if a "y" would follow.

In another test he gave it whole words from simple sentences. Inside the network, nouns gathered with nouns and verbs with verbs. To guess the next thing, it had found a piece of grammar.

Remember this experiment. Guess the next piece, and learn the structure of language on the way. The large language models of today also learn by guessing the next piece. They use a different loss, which asks how much chance they gave to the right piece. Elman himself warned that his test was not a model of how children learn words.

## 1991: why networks forget

### The long way back

Now take a harder case. "The river was wide, and after a long walk in the heat we sat down on the bank." To know which bank is meant, you need "river", many words earlier.

To learn that link, the error at "bank" must send its gradient back to "river", one step at a time. This is **backpropagation through time**. At each step the gradient is multiplied by a number. This is the chain rule again, the row of gears from the last page. But now the row has one gear for each word.

> [!DEFINITION] Vanishing gradient
> The gradient is the signal that tells each weight how to change. It vanishes when it becomes smaller at each step on its way back, so that the early steps learn almost nothing. The network can still read the early words. It only gets no advice on how to keep them.

For one path back through $$k$$ steps, with the same factor $$a$$ at each step, the signal is multiplied by:

$$
\underbrace{a \times a \times \cdots \times a}_{k \text{ times}} = a^{k}
$$

Let $$a = 0.5$$. After 10 steps, $$0.5^{10}$$ is about 0.001. After 20 steps it is about 0.000001, one part in a million. With $$a = 1.1$$ the opposite happens: after 100 steps the signal is about 13,781 times larger. It **explodes**.

Only a factor very near 1 survives a long trip. What counts is its size without the sign: $$-2$$ explodes too.

Send a correction back through our sentence and try four factors.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h1_signal"></div><figcaption>A correction travels from "bank" back to "river", 16 words earlier. Its width is its strength. With a factor of 0.5 it is gone after a few words. Try 1.1, where it grows, and 1, where it arrives unchanged.</figcaption></figure>

<details><summary>The same step in a real network</summary>

A real card holds many numbers, so the factor is a table of weights. Let $$g_t$$ be the gradient for the card at step $$t$$. One step back, for the error that comes from later steps:

$$
g_{t-1} = W_h^{\top} \big[ (1 - h_t^2) \odot g_t \big]
$$

The sign $$\top$$ turns the table on its side, and $$\odot$$ multiplies place by place. The part $$1 - h_t^2$$ is the slope of $$\tanh$$. In our example with one number, the factor is $$0.5 \times (1 - 0.76^2) \approx 0.21$$. The factor changes at each step, and what counts is the whole product. The same weights are used at each step, so their gradients from all steps are added.
</details>

Where does the factor come from? It is the slope of the squeezing curve times a weight. For the sigmoid curve, the slope is never more than 0.25. So with one path and a weight between $$-4$$ and 4, the factor is always smaller than 1, and the signal must fade. For $$\tanh$$ the slope is at most 1, so there the limit for the weight is 1.

### A student's thesis

Sepp Hochreiter worked this out in 1991, in his [diploma thesis](https://people.idsia.ch/~juergen/SeppHochreiter1991ThesisAdvisorSchmidhuber.pdf) at the Technical University of Munich. His adviser was Jürgen Schmidhuber. The thesis was in German, and it did not become widely known at first. In 1994 Yoshua Bengio, Patrice Simard and Paolo Frasconi published [their own analysis](https://doi.org/10.1109/72.279181) in English. Its title says it all: "Learning long-term dependencies with gradient descent is difficult".

<figure class="narrow"><img src="/img/writings/history/h1-hochreiter.jpg" alt="Sepp Hochreiter in front of a book shelf" loading="lazy" /><figcaption>Sepp Hochreiter at his institute. Photo: Eulenreich, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

I did not find a first-hand account of the moment when Hochreiter had the idea. But the papers show the path. First he found the exact reason for the failure. That leads to a clear question: can one path carry the signal back without making it smaller?

## 1997: a factor of exactly 1

If every factor below 1 fades and every factor above 1 explodes, then use 1. This is the heart of the **Long Short-Term Memory**, or LSTM, which Hochreiter and Schmidhuber published in 1997. They gave the network a cell that hands its value to itself with weight 1.0. They named this loop the "constant error carousel".

> [!PAPER] Hochreiter and Schmidhuber (1997), Long Short-Term Memory · Figure 1 · page 7 of the authors' copy
> [![Figure 1 of the LSTM paper: a memory cell with an input gate and an output gate around a central unit with a self-connection of weight 1.0](/img/writings/history/h-lstm.png)](/img/writings/history/h-lstm.png)
>
> **What it says:** the loop with weight 1.0 "builds the basis of the 'constant error carrousel' CEC". The gate units "open and close access to CEC".
>
> **What it means:**
>
> The loop marked 1.0 is the heart of it. What is inside stays, and the gradient that travels back through it keeps its size. But a memory that never changes is useless, and one that changes at every word is no memory. So the authors put a gate before it and a gate after it. The network learns when to open them.

### The belt and its gates

Think of a conveyor belt that runs through time. Things lie on it and travel along. Workers at the side may put something on, take something off, or look.

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="The memory of an LSTM as a conveyor belt. The forget gate takes things off the belt, the input gate puts new things on, the output gate decides what is shown."><path class="sk-l1 sk-thick" d="M19.1 119.4 C132.8 121.8, 244.1 121.7, 579.3 119.4 M19.8 119.9 C215.3 122.8, 411.7 122.8, 580 119.7"/><path class="sk-l1 sk-thick" d="M20.4 166.8 C131.8 163.9, 244.7 164.2, 579.8 166.5 M19.9 165.6 C227.9 164.4, 435.2 165.1, 580.2 165.6"/><path class="sk-l1" d="M585.9 143.3 C584.2 143.7, 581.2 145.8, 575.2 149.5 M586.1 143.1 C581.6 145.4, 577.6 148.3, 575.2 150"/><path class="sk-l1" d="M585.4 142.9 C583.3 142.2, 581.7 140.5, 574.1 137 M586.2 142.9 C583.4 141.2, 581.2 139.9, 574.5 136.5"/><path class="sk-f3" d="M44 124L82 124Q86 124 86 128L86 158Q86 162 82 162L44 162Q40 162 40 158L40 128Q40 124 44 124Z"/><path class="sk-l3" d="M45.6 122.5 C52.1 124.8, 61.2 125, 81.2 124.3 M45 125 C53.8 124.7, 62.9 124.4, 81.6 124.3 M82 124 C85.8 125, 86.8 125.4, 88 130 M83.7 123.7 C82.7 125.3, 84.6 124.1, 88.5 127.1 M87.2 127.8 C86.3 135.9, 85.4 143.2, 87.9 159.9 M87 128.8 C86.3 136.5, 86.1 145.1, 85.3 157.2 M86 158 C83.9 162.7, 86.3 161.8, 81.2 162.9 M86.7 159 C84.3 160.8, 85.8 164.4, 83.4 162 M80.4 160.6 C70 164.2, 63.6 163.4, 46.2 160.8 M82.9 163 C66.7 162.9, 52.8 162, 43.3 162.3 M44 162 C40.7 160.5, 41.9 162.4, 38 158.9 M45.7 160.6 C43.6 160.9, 37.7 161, 37.8 159.8 M39.9 160 C39 146.4, 39 135.8, 42 126.9 M40.2 157.2 C39.4 152.4, 39.6 145.2, 40.8 127.7 M40 128 C38 124.8, 41.6 125.2, 43.5 125.2 M38.1 126.8 C40.9 125, 40.4 125.3, 44.3 121.7 M44 124 C44 124, 44 124, 44 124 M44 124 C44 124, 44 124, 44 124"/><path class="sk-f3" d="M236 124L274 124Q278 124 278 128L278 158Q278 162 274 162L236 162Q232 162 232 158L232 128Q232 124 236 124Z"/><path class="sk-l3" d="M236.3 125.7 C241.6 124.2, 250.4 125.6, 274.5 122.6 M235.1 124.2 C246 124.8, 255.5 123.8, 274 124 M274 124 C276.1 124.5, 279.1 124.4, 276 126.8 M274.8 123.4 C276.1 122, 280 125.1, 275.9 126.3 M279.5 128.4 C276.3 138.5, 276.1 151.4, 278.3 159.9 M277.8 129 C278.5 135, 278.5 142, 278.2 158.4 M278 158 C277.9 161, 277.9 164, 273.3 160.4 M278.6 156.9 C278.6 162.4, 274.9 163.4, 272.5 161.3 M275.2 161.5 C264.7 162.9, 254.5 161.2, 238.2 161.3 M274.3 162.9 C265.2 161.6, 256.8 162, 236.6 162.4 M236 162 C233.2 162.9, 233.9 160.8, 233.2 158.4 M234.5 160.6 C230.9 160.1, 230.6 160.8, 231.2 157.5 M230.9 156.8 C233.3 145.8, 230.1 135.5, 229.9 127.4 M232.9 157.9 C231.2 149.5, 232.3 138.5, 232.4 128.5 M232 128 C230.4 125.4, 234.6 125.9, 237.3 122.7 M230.6 126 C232.8 123.8, 235.8 122.9, 234.7 124.4 M236 124 C236 124, 236 124, 236 124 M236 124 C236 124, 236 124, 236 124"/><path class="sk-f3" d="M424 124L462 124Q466 124 466 128L466 158Q466 162 462 162L424 162Q420 162 420 158L420 128Q420 124 424 124Z"/><path class="sk-l3" d="M423.1 124.6 C431.4 122.7, 440 125.3, 463.9 125.2 M423.5 123.4 C434.2 124.8, 444.1 123.3, 462.5 123.8 M462 124 C466.8 124, 467.4 123.4, 464.4 128 M462 123.2 C465.6 123.7, 466.2 126.1, 464.3 125.6 M467.8 129 C466.6 135, 467.1 143.1, 464.7 159.9 M466.8 127 C465.4 139.5, 465.6 150.9, 467 157.4 M466 158 C467.9 159.4, 465.4 161.8, 461.4 162.3 M466.5 159.2 C463.9 158.9, 465.1 162.5, 462.7 160.6 M461.7 162.4 C451 161.6, 437.1 163.4, 426.1 161.8 M461.7 162.9 C452.1 162.4, 443.9 161.9, 423.6 162.6 M424 162 C421.8 161, 421.8 159.1, 420 157.9 M423.6 160.7 C419.4 164.4, 419.5 160.5, 420.7 160.2 M417.9 158 C419.3 149.5, 421.7 139.7, 418.3 127.9 M419.4 158.5 C419.7 150.3, 419.7 143.8, 419.9 127.2 M420 128 C418.8 126, 419.2 122.2, 422.6 124.6 M419 129.7 C420.7 127.7, 422.1 125.6, 426.2 122.2 M424 124 C424 124, 424 124, 424 124 M424 124 C424 124, 424 124, 424 124"/><text class="sk-t sk-c1 sk-b" x="300" y="44" font-size="24" text-anchor="middle">the memory belt</text><text class="sk-t" x="300" y="76" font-size="20" text-anchor="middle">kept with a factor near 1 at each step</text><path class="sk-lbad sk-thick" d="M101.8 175.4 C105.2 186.9, 101.5 203.6, 102.8 239.4 M103.9 176.8 C102.9 195.6, 104.1 214.7, 105 239.5"/><path class="sk-lbad" d="M104.3 239.4 C102.4 238.3, 101.2 234.7, 97.3 229.6 M104.1 240 C102 236.5, 99.4 232.8, 97 228.6"/><path class="sk-lbad" d="M103.9 240.6 C105.7 238, 107.1 234.9, 111.2 229 M104.2 239.7 C106.4 236.2, 108.8 232.7, 110.6 228.5"/><path class="sk-fbad" d="M28 246L180 246Q192 246 192 258L192 318Q192 330 180 330L28 330Q16 330 16 318L16 258Q16 246 28 246Z"/><path class="sk-lbad" d="M26.4 246.4 C56.8 246.9, 87.1 245.6, 178.4 244.5 M29.1 246.5 C82.6 247.1, 137.8 247.5, 180.1 246.9 M180 246 C187.7 243.9, 190.1 248.5, 191.9 258.3 M181 244.3 C189.5 247.6, 190.4 249.9, 192.1 257.5 M190.6 256.9 C193.3 272.4, 192.3 282, 193 319.8 M192.4 257.7 C191.9 281.3, 192.8 306.4, 192 317.9 M192 318 C193.1 327.1, 187 329.7, 179.9 329 M191.9 319.6 C194.4 325.7, 187 331.8, 179.4 330.9 M177.9 329.4 C151.3 330.1, 120.2 328.4, 30.1 331.8 M179.4 330.9 C121.4 330.4, 62.9 330.7, 28.2 331.1 M28 330 C18.2 330, 17.7 326.7, 15.7 315.9 M27.9 329 C19.7 329.3, 14.2 325.1, 17.2 315.8 M14.3 318.3 C16.4 299.1, 14.8 274.5, 15.8 259.9 M16 318.8 C16.1 302.5, 15.7 284.7, 16.4 258.5 M16 258 C16.5 248.5, 22 247.1, 29.3 245.4 M16.7 256.9 C16.1 247.6, 19.1 248, 28.9 245.2 M28 246 C28 246, 28 246, 28 246 M28 246 C28 246, 28 246, 28 246"/><text class="sk-t sk-b" x="104" y="282" font-size="20" text-anchor="middle">forget gate</text><text class="sk-t" x="104" y="307.6" font-size="20" text-anchor="middle">keep or erase</text><path class="sk-l2 sk-thick" d="M301.6 239.3 C300.2 226, 299.9 213.1, 299.7 177.2 M299.3 239.7 C300.2 215, 299.9 190.1, 300.6 176.6"/><path class="sk-l2" d="M300.1 175.3 C302.1 177.5, 303.2 180.1, 307.1 186.9 M299.9 175.6 C301.5 178.1, 302.6 180.8, 307.1 187.3"/><path class="sk-l2" d="M299.7 176.5 C298.5 178.7, 296.9 180.2, 292.6 187.9 M300 176.1 C298.4 178.2, 297.3 181, 293.1 187.2"/><path class="sk-f2" d="M224 246L376 246Q388 246 388 258L388 318Q388 330 376 330L224 330Q212 330 212 318L212 258Q212 246 224 246Z"/><path class="sk-l2" d="M221.8 246.3 C255.8 246, 285.1 245.1, 375.3 246.3 M224.4 245.5 C260.9 246.9, 299.3 246.9, 375.8 245.8 M376 246 C385.7 246.3, 387.2 249, 389.5 258.7 M378 247.8 C386.2 244.4, 389.5 249, 390 259.5 M387.9 259.3 C388.6 278.7, 386.1 297.7, 386.9 319.7 M388 258.4 C388.1 269.5, 387.5 282.6, 386.9 318.4 M388 318 C388.3 325, 385.6 329.6, 376.4 332.2 M387.4 319.9 C389.7 327.1, 381.6 328.1, 374.1 328.1 M376.5 328.5 C329.8 331.8, 286 331, 226.1 329.4 M375.2 330.8 C325.5 328.1, 277.8 327.1, 224.7 329.4 M224 330 C216.4 331.1, 213.6 324.5, 211.4 318.2 M224.1 329.3 C217.5 331.2, 214 324.3, 213.8 316.5 M210.7 318.7 C213.8 293.4, 212.6 271.8, 213.3 257.5 M212.7 316.9 C211 299.3, 212.5 281.6, 212.9 257.5 M212 258 C214.1 250.7, 217.6 245.5, 223.5 244.3 M210 258.4 C211.5 247.9, 218.4 243.5, 223.6 246.1 M224 246 C224 246, 224 246, 224 246 M224 246 C224 246, 224 246, 224 246"/><text class="sk-t sk-b" x="300" y="282" font-size="20" text-anchor="middle">input gate</text><text class="sk-t" x="300" y="307.6" font-size="20" text-anchor="middle">write or not</text><path class="sk-l4 sk-thick" d="M496.9 175.1 C495.5 188.4, 498.5 201.5, 496.6 238.5 M496.8 176.9 C496.7 194.3, 497 210.9, 496.3 239.5"/><path class="sk-l4" d="M495.9 239.3 C494.8 237.3, 492.9 235.7, 490 229.3 M495.6 240 C494 237, 492 233.4, 489.6 228.6"/><path class="sk-l4" d="M495.4 240.4 C496.8 238.5, 499 235.7, 502.3 228.6 M495.8 239.7 C498 236.8, 499.9 233.4, 502.3 228.5"/><path class="sk-f4" d="M420 246L572 246Q584 246 584 258L584 318Q584 330 572 330L420 330Q408 330 408 318L408 258Q408 246 420 246Z"/><path class="sk-l4" d="M421.6 246.1 C450.4 249.1, 483 248.7, 572.2 248 M419.8 246.7 C471.8 244.8, 521.7 244.5, 571.4 246.9 M572 246 C579.3 244.3, 584.3 249.4, 582.6 259 M570.6 246.8 C577.8 246.3, 583.7 248, 582.7 256.4 M585.1 257.2 C585.5 273, 585.8 289.3, 585.2 319.6 M583.5 259.1 C584.3 272, 584.5 285, 584.1 318.9 M584 318 C583.6 327.3, 579.8 329.6, 572.9 330.9 M582.8 315.9 C585.1 328.5, 581.2 329.4, 573.8 330.4 M570.7 332 C512.7 329.1, 451.8 329.3, 422.1 331.3 M570.9 330.8 C531.7 329.8, 490.4 329.7, 419.1 329.9 M420 330 C410.1 332.1, 409.5 326.7, 407.1 316.1 M420.3 329.6 C410.1 328, 408.7 328.5, 410.4 317.1 M407.1 319 C406.8 304.1, 406 288.8, 406.4 259.5 M407.1 317.2 C408.2 296.2, 407.1 276.3, 407.2 258.8 M408 258 C407.4 248.5, 413.3 244, 422.1 247.5 M407.7 260 C406.9 248.2, 412.7 244, 418.3 247.1 M420 246 C420 246, 420 246, 420 246 M420 246 C420 246, 420 246, 420 246"/><text class="sk-t sk-b" x="496" y="282" font-size="20" text-anchor="middle">output gate</text><text class="sk-t" x="496" y="307.6" font-size="20" text-anchor="middle">copy it or hide</text><text class="sk-t" x="300" y="374" font-size="20" text-anchor="middle">Each gate is a number from 0 (shut) to 1 (open).</text></svg><figcaption>The LSTM as it is used today. The cell of 1997 had the input gate and the output gate. The forget gate came in 1999.</figcaption></figure>

With only two gates, the belt could fill up and never be cleared. In 1999 Felix Gers, Schmidhuber and Fred Cummins added the third one, the forget gate. [Their full paper](https://doi.org/10.1162/089976600300015015) came out in 2000.

> [!DEFINITION] Gate
> A number between 0 (shut) and 1 (open) for each place in the memory. The network computes it from the new input and its last output, with weights that it learns. Something is multiplied by the gate: with 0 nothing passes, with 1 all of it passes. A real gate is usually somewhere in between.

$$
c_t = f_t \odot c_{t-1} + i_t \odot \tilde{c}_t, \qquad h_t = o_t \odot \tanh(c_t)
$$

$$c_t$$ is the memory, the belt, at step $$t$$. $$f_t$$, $$i_t$$ and $$o_t$$ are the forget gate, the input gate and the output gate. $$\tilde{c}_t$$ is the new content that wants to get on. The sign $$\odot$$ says: multiply place by place. So the new memory is the old memory, partly kept, plus the new content, partly written. The output $$h_t$$ is what the network shows of it.

<details><summary>How the gates and the new content are computed</summary>

Each gate looks at the new input $$x_t$$ and the last output $$h_{t-1}$$:

$$
f_t = \sigma(W_f x_t + U_f h_{t-1} + b_f), \qquad \tilde{c}_t = \tanh(W_c x_t + U_c h_{t-1} + b_c)
$$

The gates $$i_t$$ and $$o_t$$ have the same form as $$f_t$$, each with its own weights $$W$$ and $$U$$ and its own bias $$b$$. The sigmoid $$\sigma$$ gives a number between 0 and 1, which is right for a gate. The $$\tanh$$ gives new content between $$-1$$ and 1. For example, if the sum inside is 2, then $$f_t = \sigma(2) \approx 0.88$$, so 88% is kept.
</details>

Take one place that holds $$0.8$$. With $$f_t = 1$$ and $$i_t = 0$$, the new value is $$1 \times 0.8 + 0 \times \tilde{c}_t = 0.8$$. The memory passes unchanged, and so does the gradient on this path. Now let $$f_t = 0.5$$, $$i_t = 1$$ and $$\tilde{c}_t = 0.3$$. The new value is $$0.5 \times 0.8 + 1 \times 0.3 = 0.7$$. Half of the old is gone, and the new is written in.

Look at the plus sign. A plain RNN rewrites the whole card at every step. The LSTM adds to what is there. On the direct path along the belt, the factor for the gradient is just $$f_t$$. So the signal can still fade: with a gate of 0.99, only 37% is left after 100 steps.

### How far does it reach?

The paper tested this with a hard game. The network sees one important symbol, then a long row of random ones. At the end it must say what the important symbol was.

> [!PAPER] Hochreiter and Schmidhuber (1997), Long Short-Term Memory · Table 3 · page 1756
> [![Table 3 of the LSTM paper: time lags from 50 to 1000 and the number of training sequences until success, from 30,000 to 203,000, with the first line for a lag of 1000 marked](/img/writings/history/h1-lstm-table.png)](/img/writings/history/h1-lstm-table.png)
>
> **What it says:** with 1,000 random symbols in between, LSTM succeeds after 49,000 training sequences. The other methods "have no chance of solving this task".
>
> **What it means:**
>
> The distance grew 20 times, from 50 to 1,000. The number of examples grew only from 30,000 to 49,000. But each example is longer, and the network also grew, from 364 weights to 6,064. With the small network, 1,000 steps needed 203,000 examples. The lower lines are harder, because fewer different random symbols come up again and again. These are games made for the test, and not real language.

<figure class="fig"><svg viewBox="0 0 720 228" role="img" aria-label="Sequences needed: lag 50: 30,000, lag 100: 31,000, lag 200: 33,000, lag 500: 38,000, lag 1000: 49,000"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="16.0" y="26.0" text-anchor="start">Training sequences until success, LSTM paper, Table 3</text><text class="t-note" x="118.0" y="64.0" text-anchor="end">50 between</text><g class="mark"><title>50 between: 30,000</title><path class="s1" d="M130,48H366.0Q370.0,48 370.0,52V66Q370.0,70 366.0,70H130Z"/></g><text class="t-note" x="380.0" y="64.0" text-anchor="start">30,000</text><text class="t-note" x="118.0" y="98.0" text-anchor="end">100 between</text><g class="mark"><title>100 between: 31,000</title><path class="s1" d="M130,82H374.0Q378.0,82 378.0,86V100Q378.0,104 374.0,104H130Z"/></g><text class="t-note" x="388.0" y="98.0" text-anchor="start">31,000</text><text class="t-note" x="118.0" y="132.0" text-anchor="end">200 between</text><g class="mark"><title>200 between: 33,000</title><path class="s1" d="M130,116H390.0Q394.0,116 394.0,120V134Q394.0,138 390.0,138H130Z"/></g><text class="t-note" x="404.0" y="132.0" text-anchor="start">33,000</text><text class="t-note" x="118.0" y="166.0" text-anchor="end">500 between</text><g class="mark"><title>500 between: 38,000</title><path class="s1" d="M130,150H430.0Q434.0,150 434.0,154V168Q434.0,172 430.0,172H130Z"/></g><text class="t-note" x="444.0" y="166.0" text-anchor="start">38,000</text><text class="t-note" x="118.0" y="200.0" text-anchor="end">1,000 between</text><g class="mark"><title>1,000 between: 49,000</title><path class="s1" d="M130,184H518.0Q522.0,184 522.0,188V202Q522.0,206 518.0,206H130Z"/></g><text class="t-note" x="532.0" y="200.0" text-anchor="start">49,000</text></svg><figcaption>The first five lines of the same table. Each bar is a mean of 20 trials. In these runs, the number of different random symbols grew with the distance.</figcaption></figure>

### Run it: the signal and the game

We built both networks with 16 hidden units. We measured the score in a simpler form of the game, and the signal that reaches the early steps.

[![Terminal: scores of a plain network and an LSTM at four distances, and the size of the error signal](/img/writings/history/h1_vanish-run.png)](/img/writings/history/h1_vanish-run.png)

Start with the lower half, the signal before any training. After 50 steps back, less than one part in ten trillion is left in the plain network. In the memory of the LSTM, about 9% is left. We measured the length of the gradient for the card, or for the belt, and compared it with its length one step from the end.

The game is less tidy. At 50 steps the plain network learned in most runs and scored 90% on average, and the LSTM scored 100%. At 100 steps both had trouble. The plain network reached 66% on average: two runs were perfect, and one gave the wrong answer every time. Our LSTM got 50%, no better than a coin.

So a better path for the signal helps, but it is no promise of success. We did not find out why our LSTM failed at 100 steps. The authors of 1997 reached 1,000 steps with another design, another recipe and a somewhat different game.

<figure class="fig"><svg viewBox="0 0 720 350" role="img" aria-label="Error signal against steps back in time. In the plain network it falls to 9e-14 of its size after 50 steps, in the LSTM to 9e-02."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="39.3" x2="550" y2="39.3"/><text class="t-tick" x="56.0" y="43.3" text-anchor="end">1</text><line class="grid" x1="64" y1="132.4" x2="550" y2="132.4"/><text class="t-tick" x="56.0" y="136.4" text-anchor="end">10^-5</text><line class="grid" x1="64" y1="225.5" x2="550" y2="225.5"/><text class="t-tick" x="56.0" y="229.5" text-anchor="end">10^-10</text><text class="t-tick" x="64.0" y="320.0" text-anchor="middle">1</text><text class="t-tick" x="153.3" y="320.0" text-anchor="middle">10</text><text class="t-tick" x="252.4" y="320.0" text-anchor="middle">20</text><text class="t-tick" x="351.6" y="320.0" text-anchor="middle">30</text><text class="t-tick" x="450.8" y="320.0" text-anchor="middle">40</text><text class="t-tick" x="550.0" y="320.0" text-anchor="middle">50</text><line class="axis" x1="64" y1="300" x2="550" y2="300"/><polyline class="l1" points="64.0,39.3 103.7,42.6 153.3,45.6 202.9,48.0 252.4,50.3 302.0,52.4 351.6,54.3 401.2,56.0 450.8,57.5 500.4,58.6 550.0,59.2"/><g class="mark"><title>LSTM, 1: 1</title><circle class="s1 ring" cx="64.0" cy="39.3" r="5"/></g><g class="mark"><title>LSTM, 5: 0.67</title><circle class="s1 ring" cx="103.7" cy="42.6" r="5"/></g><g class="mark"><title>LSTM, 10: 0.46</title><circle class="s1 ring" cx="153.3" cy="45.6" r="5"/></g><g class="mark"><title>LSTM, 15: 0.34</title><circle class="s1 ring" cx="202.9" cy="48.0" r="5"/></g><g class="mark"><title>LSTM, 20: 0.26</title><circle class="s1 ring" cx="252.4" cy="50.3" r="5"/></g><g class="mark"><title>LSTM, 25: 0.2</title><circle class="s1 ring" cx="302.0" cy="52.4" r="5"/></g><g class="mark"><title>LSTM, 30: 0.16</title><circle class="s1 ring" cx="351.6" cy="54.3" r="5"/></g><g class="mark"><title>LSTM, 35: 0.13</title><circle class="s1 ring" cx="401.2" cy="56.0" r="5"/></g><g class="mark"><title>LSTM, 40: 0.11</title><circle class="s1 ring" cx="450.8" cy="57.5" r="5"/></g><g class="mark"><title>LSTM, 45: 0.092</title><circle class="s1 ring" cx="500.4" cy="58.6" r="5"/></g><g class="mark"><title>LSTM, 50: 0.086</title><circle class="s1 ring" cx="550.0" cy="59.2" r="5"/></g><polyline class="l2" points="64.0,39.3 103.7,62.1 153.3,88.3 202.9,112.4 252.4,136.9 302.0,161.4 351.6,185.5 401.2,209.2 450.8,233.9 500.4,257.8 550.0,281.9"/><g class="mark"><title>plain, 1: 1</title><circle class="s2 ring" cx="64.0" cy="39.3" r="5"/></g><g class="mark"><title>plain, 5: 0.06</title><circle class="s2 ring" cx="103.7" cy="62.1" r="5"/></g><g class="mark"><title>plain, 10: 0.0024</title><circle class="s2 ring" cx="153.3" cy="88.3" r="5"/></g><g class="mark"><title>plain, 15: 0.00012</title><circle class="s2 ring" cx="202.9" cy="112.4" r="5"/></g><g class="mark"><title>plain, 20: 5.8e-06</title><circle class="s2 ring" cx="252.4" cy="136.9" r="5"/></g><g class="mark"><title>plain, 25: 2.8e-07</title><circle class="s2 ring" cx="302.0" cy="161.4" r="5"/></g><g class="mark"><title>plain, 30: 1.4e-08</title><circle class="s2 ring" cx="351.6" cy="185.5" r="5"/></g><g class="mark"><title>plain, 35: 7.5e-10</title><circle class="s2 ring" cx="401.2" cy="209.2" r="5"/></g><g class="mark"><title>plain, 40: 3.6e-11</title><circle class="s2 ring" cx="450.8" cy="233.9" r="5"/></g><g class="mark"><title>plain, 45: 1.8e-12</title><circle class="s2 ring" cx="500.4" cy="257.8" r="5"/></g><g class="mark"><title>plain, 50: 9.4e-14</title><circle class="s2 ring" cx="550.0" cy="281.9" r="5"/></g><line class="grid" x1="556.0" y1="59.2" x2="566.0" y2="59.2"/><rect class="s1" x="570.0" y="54.2" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="63.2" text-anchor="start">LSTM: 0.086</text><line class="grid" x1="556.0" y1="281.9" x2="566.0" y2="281.9"/><rect class="s2" x="570.0" y="276.9" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="285.9" text-anchor="start">plain: 9.4e-14</text><text class="t-tick" x="307.0" y="340.0" text-anchor="middle">steps back from the end</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">signal left (10^-5 is one part in 100,000)</text></svg><figcaption>The signal in our two untrained networks, on a scale where each line is a fixed number of times smaller than the one above. The plain network loses it. The LSTM keeps much more. Each value is compared with the signal one step back. Geometric mean of 20 networks.</figcaption></figure>

This is a small test with a modern recipe, and not a copy of the 1997 experiment. It has a forget gate, which starts mostly open. That is a later habit. A longer training or another recipe would move these numbers.

## What came of it, and what may come next

Here is the whole road from 1943 to 1997. Each answer opened the next question.

| Idea | What it made possible | What was still missing |
|---|---|---|
| Artificial neuron, 1943 | compute a rule | a person sets it |
| Perceptron, 1958 | learn from mistakes | one line cannot solve XOR |
| Backpropagation, 1986 | train hidden layers | the signal fades in long sequences |
| LSTM, 1997 | keep a memory for a long time | one step after another |

The LSTM was ahead of its time. It needed more data and faster computers than most people had in 1997. Both came. In 2016 [Google's new translation system](https://arxiv.org/abs/1609.08144) used a deep LSTM network, with 8 layers to read and 8 to write.

One limit stayed. The card for word 100 needs the card for word 99, and that one needs the card for word 98. So you cannot read all the words at the same time, even with a thousand processors. In 2017 a new design gave up the card and let words look at each other directly. (A network that writes may use only the words up to the present place.) [The page on the Transformer](history-the-transformer.md) tells that story.

But the old idea is not dead. In a Transformer of the usual kind, each new word costs more work as the text gets longer. A network with a card does the same work for each new word. So people look for a mixture.

In 2024 a group around Hochreiter presented [xLSTM](https://arxiv.org/abs/2405.04517), which changes the gates and the memory so that parts of it can be trained in parallel. Nobody knows yet which form of memory will win for very long texts. Perhaps both will stay.

> [!NOTE] A thought
> The best part of this story for me is the order. Hochreiter did not try twenty tricks. He first asked why the thing fails, and found one number that must be 1. If you are stuck, it may be cheaper to understand the failure than to try the next fix.

> [!TAKEAWAYS]
> - A recurrent network carries a hidden state from step to step, with the same weights each time.
> - Elman (1990) let one guess the next letter, and its errors gave a hint where words begin.
> - The gradient that travels back is multiplied at each step. With factors below 1 in size it vanishes, above 1 it can explode.
> - The LSTM (1997) gives the memory a loop with weight 1 and adds gates. The forget gate came in 1999.
> - It still reads one step after another, and that limit opened the door for the Transformer.

## Check yourself

<details><summary>The factor per step is 0.9. Is the signal still useful after 100 steps?</summary>

0.9 to the power 100 is about 0.00003. Almost nothing is left, although 0.9 looks close to 1.
</details>

<details><summary>A memory place holds 2. The forget gate is 0.25, the input gate is 0.5 and the new content is 0.4. What is the new value?</summary>

0.25 × 2 + 0.5 × 0.4 = 0.5 + 0.2 = 0.7.
</details>

<details><summary>The memory holds 0.8. The forget gate is 1, the input gate is 0 and the output gate is 0. Is the memory lost?</summary>

No. The memory still holds 0.8, and only the output is 0. A closed output gate hides the memory and does not erase it.
</details>

<details><summary>Why did Elman's network make larger errors at the start of a word?</summary>

After a complete word, many different letters can follow. Inside a word, the letters so far often leave few choices.
</details>

<details><summary>What can a thousand processors not speed up in an LSTM?</summary>

The walk through the sequence. Each step needs the result of the step before.
</details>

The ideas were ready by 1997. The data and the machines were not. What happened in between is the story of [the quiet years and deep learning](history-the-quiet-years-and-deep-learning.md).

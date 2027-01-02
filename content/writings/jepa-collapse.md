---
title: "Representation Collapse: Perfect Loss, Nothing Learned"
description: "Why a model that predicts its own embeddings can cheat with a constant, how this looks in a real run, and five measures that show it or miss it."
date: 2027-01-02
tags: [jepa, self-supervised-learning, maths]
series: "JEPA, From the Ground Up"
motif: waves
accent: "#4fd1a1"
series_part: 7
---

We trained a small network to give the same embedding to two looks at the same ball. The loss fell from 0.36 to less than 0.00001. You would be proud of this curve.

Then we asked a linear probe what the embeddings know about the ball. A network with **random** weights had scored 0.19 out of 1. Ours scored **0.00**. After two thousand training steps with an almost perfect loss, the probe found less than in a network that had learned nothing.

The network had found a cheap trick. It says nearly the same thing to every input. Two looks at the same ball agree, because everything agrees with everything.

> [!TIP] The whole idea in one minute
> - A model that makes both the guess **and** the target, and only has to make them agree, gets a perfect loss with a constant. This is **collapse**.
> - There are two kinds. **Total** collapse: all embeddings are one point. **Dimensional** collapse: they fill only a few of the $$d$$ directions.
> - The loss cannot warn you. Zero can mean "solved" or "dead".
> - So we measure the cloud of embeddings. The spread finds the point, a rank finds the line. Each of them misses something.
> - Use at least two measures and a probe.

## The cheat

A model that predicts pixels cannot cheat like this. The pixels are given, and nobody can change them. A [JEPA](jepa-predict-the-meaning.md) compares two things that it makes itself: the guess $$\hat s_y = g_\phi(f_\theta(x))$$ and the target embedding $$s_y$$. Suppose the encoder is a constant, $$f(x) = c$$ for every input, and the predictor passes it on. Then

$$
D(\hat s_y, s_y) = \lVert c - c \rVert^2 = 0
$$

for every pair in the world. No other solution has a lower loss. This is not a local trap next to the goal. As long as agreement is all that the loss asks for, it **is** a global minimum.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A ball on a table, a cat and a tree go through the same encoder. All three come out as the same embedding, zero and zero. All distances are zero, so the loss is perfect."><path class="sk-f1" d="M32 35L128 35Q140 35 140 47L140 77Q140 89 128 89L32 89Q20 89 20 77L20 47Q20 35 32 35Z"/><path class="sk-l1" d="M29.8 33.6 C53.1 35.9, 70.5 35.6, 126.3 33.6 M31.4 34.8 C64.5 35.9, 99.8 35.9, 127.9 34.2 M128 35 C135.1 33.6, 139.7 38.7, 140.5 48.7 M128.7 35.6 C138.4 34.5, 140.5 38.7, 140.7 49.2 M140 48.9 C140.6 58.1, 141.2 65.7, 139.6 79 M139.3 47.1 C139.1 55.5, 140.4 62.4, 140.4 77.9 M140 77 C138.6 84.7, 135.1 88.9, 126.7 91.2 M141.3 77.6 C138.9 83.7, 133.5 90, 125.7 86.7 M128.2 88.5 C94 90.5, 56.4 88.8, 34.2 90.3 M127 90 C105.2 88.6, 81.1 89, 33 88.8 M32 89 C25.6 90.8, 22 84.5, 18.3 75.6 M33.5 87.3 C24.5 91.1, 19 86.1, 22.3 78.2 M19.6 78.7 C22.1 65.3, 21.7 59, 20.4 48.3 M19.5 75.9 C19.4 65.1, 19.9 55.1, 20.3 47.6 M20 47 C20.7 40.7, 24.5 33.4, 33.3 33 M20.8 48.6 C21.5 38.3, 24.8 35.8, 33.6 36.7 M32 35 C32 35, 32 35, 32 35 M32 35 C32 35, 32 35, 32 35"/><text class="sk-t" x="80" y="68.8" font-size="20" text-anchor="middle">a ball</text><path class="sk-l1" d="M144.9 63.9 C157.2 69.9, 173.1 80.1, 211.6 109.5 M143.8 61 C169.3 78.2, 193.6 96.9, 212.4 107.1"/><path class="sk-l1" d="M211.9 108.5 C209.8 107.4, 206.4 108.1, 199.4 107.3 M212.1 108.3 C206.9 107.6, 202.1 107.7, 199.3 107.8"/><path class="sk-l1" d="M211.4 108.1 C210.4 106.4, 209.9 103.7, 205.8 97.1 M212.2 108.1 C210.5 105.3, 209.6 102.9, 206.2 96.6"/><path class="sk-f1" d="M32 119L128 119Q140 119 140 131L140 161Q140 173 128 173L32 173Q20 173 20 161L20 131Q20 119 32 119Z"/><path class="sk-l1" d="M33.6 117.5 C51.7 119.6, 72.4 119.8, 127.2 119.3 M33 120 C55.5 119.1, 78.1 118.8, 127.6 119.3 M128 119 C137.1 120, 140.8 123.1, 142 133 M129.7 118.7 C134 120.3, 138.6 121.7, 142.5 130.1 M141.2 130.8 C140.3 138.9, 139.4 146.2, 141.9 162.9 M141 131.8 C140.3 139.5, 140.1 148.1, 139.3 160.2 M140 161 C137.9 171, 137.7 172.8, 127.2 173.9 M140.7 162 C138.3 169.1, 137.1 175.4, 129.4 173 M126.4 171.6 C100.9 175.9, 79.5 175.1, 34.2 171.8 M128.9 174 C90.6 174, 54.6 173.1, 31.3 173.3 M32 173 C23.4 171.5, 21.9 170.7, 18 161.9 M33.7 171.6 C26.2 171.9, 17.7 169.3, 17.8 162.8 M19.9 163 C19 149.4, 19 138.8, 22 129.9 M20.2 160.2 C19.4 155.4, 19.6 148.2, 20.8 130.7 M20 131 C18 122.5, 24.2 120.2, 31.5 120.2 M18.1 129.8 C20.9 122.6, 23.1 120.3, 32.3 116.7 M32 119 C32 119, 32 119, 32 119 M32 119 C32 119, 32 119, 32 119"/><text class="sk-t" x="80" y="152.8" font-size="20" text-anchor="middle">a cat</text><path class="sk-l1" d="M144.3 147.7 C155.6 146.5, 170.4 147.9, 212.5 144.6 M143.1 146.2 C161.7 146.7, 178.9 145.8, 212 146"/><path class="sk-l1" d="M211.7 146.2 C209.7 147, 207.8 149.3, 201.5 153.1 M211.8 145.8 C208.7 148.1, 205.4 149.4, 201 152.6"/><path class="sk-l1" d="M211.2 145.8 C210.4 144, 206.9 144, 200.4 139.1 M212 146.3 C208.3 144.1, 205.4 142.1, 201.2 139.1"/><path class="sk-f1" d="M32 203L128 203Q140 203 140 215L140 245Q140 257 128 257L32 257Q20 257 20 245L20 215Q20 203 32 203Z"/><path class="sk-l1" d="M32.9 201.3 C50.3 205.8, 70 202.1, 128.1 205.1 M32.3 203 C63.4 202.6, 92.7 202, 127.2 202.2 M128 203 C134.7 202, 141.9 207.5, 139.2 213 M126.3 201.7 C134.7 201.1, 141.8 204.8, 139.2 216.1 M138 217.2 C140.9 225.6, 138.4 234.4, 139.8 246.8 M140.6 214.3 C140.7 223.4, 141.2 231.7, 140.5 244.7 M140 245 C141.5 252.9, 135.9 256.7, 127.7 256.7 M140.2 246.4 C137.6 254.5, 135.7 255.6, 128.1 259.2 M129 259.1 C93.1 254.5, 59.9 254.6, 34.1 257.8 M128.7 257.9 C97.4 257.3, 66.6 257.2, 31.9 257.8 M32 257 C25.5 256.5, 21.8 252.6, 22.1 243.9 M34 255.9 C22.9 257.8, 21.4 252.5, 18.4 247.5 M20.3 243 C20.3 239.5, 20.7 230.6, 19.1 215.9 M20.8 244.5 C20.9 237.4, 20.7 229.3, 19.1 215.9 M20 215 C19.6 208.7, 23.9 202.7, 34.1 203 M19.8 215.3 C20.4 207, 26.5 204.8, 31 201.7 M32 203 C32 203, 32 203, 32 203 M32 203 C32 203, 32 203, 32 203"/><text class="sk-t" x="80" y="236.8" font-size="20" text-anchor="middle">a tree</text><path class="sk-l1" d="M143.7 231.6 C158.7 221.2, 172.5 209.4, 213.4 184.1 M144.7 229.2 C167.7 214.3, 191.3 199.5, 211.7 182.7"/><path class="sk-l1" d="M211.4 184 C210.3 186.1, 209.2 188, 206 195.1 M212.4 184 C209.8 188, 207.8 192.4, 206.6 195.9"/><path class="sk-l1" d="M212.6 183.5 C209.5 183.6, 206.8 183.7, 198.9 184.9 M211.7 183.7 C207.4 184, 202.2 184.2, 199.2 184.7"/><path class="sk-f2" d="M230 86L336 86Q348 86 348 98L348 194Q348 206 336 206L230 206Q218 206 218 194L218 98Q218 86 230 86Z"/><path class="sk-l2" d="M230.3 84.1 C253.3 84.1, 273.9 85.2, 337 85.4 M229.6 84.9 C252.2 85.1, 273.2 86.4, 337.1 86.3 M336 86 C344.7 87.3, 346.6 91, 348.7 96.3 M335.3 83.8 C343.3 86, 348 92, 349 96 M347.2 98.1 C350.2 122.9, 350.6 148.9, 350.1 195.8 M348.2 98 C346.9 126.2, 348.1 156.1, 347.4 194.2 M348 194 C348.7 199.8, 342.1 205.7, 336.2 204.4 M347.6 195.7 C350.1 199.9, 342.3 205.9, 334.7 205.5 M335.2 207.2 C310 204.9, 281.7 205.9, 232.1 204.4 M336.4 206.8 C309.6 207.8, 281.3 206.4, 230.5 205.1 M230 206 C221.3 206.6, 219.7 203.8, 219.7 195.2 M232.2 205.1 C222.6 203.7, 218.1 200.7, 217 192.1 M218.7 192.3 C220.3 166.2, 221 143.7, 218.6 96.5 M217.3 193.9 C217.6 165.4, 217 139.4, 217.6 98 M218 98 C219.3 89.6, 221.6 84.1, 230.4 84.9 M219.6 99.9 C217.8 90.3, 222.7 88.3, 227.7 85.7 M230 86 C230 86, 230 86, 230 86 M230 86 C230 86, 230 86, 230 86"/><text class="sk-t sk-b" x="283" y="127.2" font-size="20" text-anchor="middle">encoder</text><text class="sk-t sk-cq" x="283" y="152.8" font-size="19.5" text-anchor="middle">says the</text><text class="sk-t sk-cq" x="283" y="178.4" font-size="19.5" text-anchor="middle">same thing</text><path class="sk-lbad" d="M351.1 109.6 C364.5 101.2, 376.8 89.9, 415.9 64 M352 108.5 C366.5 97.2, 382.5 87.4, 417.3 62.1"/><path class="sk-lbad" d="M417.2 62.1 C417.5 64.6, 416 66.6, 412.5 74 M418.1 61.8 C416.3 64.6, 415.2 67.5, 412.6 73.8"/><path class="sk-lbad" d="M418.3 61.7 C415 62, 413.5 62.3, 405.2 62.4 M418.3 62.3 C414.8 62.6, 411.4 62.7, 405.1 62.7"/><path class="sk-fbad" d="M436 35L542 35Q554 35 554 47L554 77Q554 89 542 89L436 89Q424 89 424 77L424 47Q424 35 436 35Z"/><path class="sk-lbad" d="M435.7 33 C457.9 32.7, 477.5 34.3, 543.9 36.1 M435 35.1 C467 35.9, 497.7 34.7, 542.7 34.2 M542 35 C548.3 34.3, 553.7 40.4, 551.9 45.6 M542.3 36.3 C550 36.8, 552.1 40, 551.8 47 M554.5 45 C555.2 57.1, 554.1 71.4, 554 78.7 M553.8 47.7 C553.3 55.4, 553.1 65, 554.6 77.7 M554 77 C554 85.1, 550.7 88.6, 542.7 90.5 M553.1 79.1 C555.4 84.3, 551.9 90.3, 544.4 90.8 M543.8 89.3 C507.2 89.4, 470.6 86.9, 438.1 89.3 M542.2 89.8 C499.6 87.3, 458.1 88.9, 437 88.7 M436 89 C429.4 90.6, 425.6 84.6, 425.4 76.2 M434 88.4 C430.3 88.6, 422.8 82.8, 423.6 75.8 M425.1 75.6 C422.6 67.4, 423.7 58.5, 426.1 47.5 M423.9 77.2 C424.1 67.7, 423.2 57.8, 424.1 46.1 M424 47 C422.5 40.8, 427.3 35.9, 434.6 37.1 M422.9 46 C423.2 39.6, 427 32.7, 437.5 35.6 M436 35 C436 35, 436 35, 436 35 M436 35 C436 35, 436 35, 436 35"/><text class="sk-t" x="489" y="68.8" font-size="20" text-anchor="middle">(0, 0)</text><path class="sk-lbad" d="M350.4 147.2 C363.4 148.2, 379 146.6, 416.8 145.4 M351.4 145.3 C372.1 147.1, 392.2 147.5, 417 145"/><path class="sk-lbad" d="M418.6 146 C415.7 147.7, 414.3 148.9, 406.9 153.4 M417.9 146.2 C414.7 148.4, 410.6 150.6, 406.7 153"/><path class="sk-lbad" d="M418.1 145.6 C416.5 144.8, 413.3 143.7, 407.4 139.4 M418.1 146 C414.3 143.7, 409.8 141, 406.8 139.5"/><path class="sk-fbad" d="M436 119L542 119Q554 119 554 131L554 161Q554 173 542 173L436 173Q424 173 424 161L424 131Q424 119 436 119Z"/><path class="sk-lbad" d="M435.1 116.8 C456.5 119.1, 479.4 121.2, 540.4 117.5 M436.5 118.1 C475.8 119.4, 516.2 120.1, 542.4 119.4 M542 119 C550.3 120.6, 554.8 124.8, 553.4 130 M543.3 119.4 C550.7 117.7, 555.3 123.1, 553.6 133 M555.7 131.4 C555.8 142.3, 553.1 147.5, 551.9 162.6 M553.3 130.2 C553.7 141.5, 554.3 150.8, 553.6 160 M554 161 C553.2 167.1, 548.9 172.5, 543.2 173.3 M552.6 159.1 C554.8 169.7, 550.5 170.5, 543.1 172 M542 172.4 C515.2 174.9, 491.5 173.3, 438.1 170.9 M541.9 173.7 C507 172.8, 471.2 173.1, 435.4 173.2 M436 173 C427.2 171.3, 425.5 170.9, 425.1 162.5 M434.2 172.7 C427 174.5, 421.5 171.1, 424.2 160.5 M425.4 160 C423.1 151.5, 424.6 138.3, 423.2 129.1 M424.6 161.5 C423.3 149.8, 424.3 138.9, 424.6 131.4 M424 131 C424.2 122.6, 427 118.4, 437.2 119.9 M424.6 131.6 C422.6 123.9, 430.4 117.2, 436.2 120.6 M436 119 C436 119, 436 119, 436 119 M436 119 C436 119, 436 119, 436 119"/><text class="sk-t" x="489" y="152.8" font-size="20" text-anchor="middle">(0, 0)</text><path class="sk-lbad" d="M349.8 184.9 C366.2 190.9, 376.4 203.4, 417.8 231.1 M352.9 184.2 C377.9 202.7, 404.2 221.2, 418.8 230.1"/><path class="sk-lbad" d="M418.3 230 C414.9 230.5, 412.7 230.3, 405.4 228.9 M417.7 229.9 C415.5 229.7, 412.5 229.3, 404.7 229"/><path class="sk-lbad" d="M417.9 229.6 C417.1 227.9, 416.3 224.5, 412 218.8 M417.8 230.4 C416.8 226.9, 415.3 224.4, 412.6 218"/><path class="sk-fbad" d="M436 203L542 203Q554 203 554 215L554 245Q554 257 542 257L436 257Q424 257 424 245L424 215Q424 203 436 203Z"/><path class="sk-lbad" d="M434.4 205.1 C455.1 202.7, 476.9 200.8, 541.3 203.2 M435.9 203.2 C463.3 203, 492.3 203.4, 542 202.3 M542 203 C548 202.6, 555.9 204.9, 554.9 214.3 M540 202.5 C551.3 203.5, 553.4 206.2, 555.4 213.9 M552.5 213.3 C555.6 223, 555.7 228.1, 554.2 246.5 M552.9 214.9 C554.9 225.5, 554 234.4, 554.7 244.5 M554 245 C552.4 253.4, 551.5 256.5, 543.7 256 M552 243.5 C554.1 255.1, 549.1 255.8, 541.8 258.3 M540.2 255.5 C506.4 256.1, 470 259.8, 438.1 256.9 M541.6 257.7 C512.2 256.1, 484.4 257.2, 435.9 257.7 M436 257 C429.4 256.3, 425.4 252.7, 424.8 244.5 M434.5 257 C428.7 255.4, 425.2 254.3, 424.8 245.2 M425.8 244.3 C424.4 237.2, 421.9 230.1, 424.7 215.1 M423 245.8 C424.8 237.8, 423.2 232, 425 214.4 M424 215 C425.9 208.8, 426.7 200.8, 435.4 202.8 M421.9 217.1 C422.1 208.3, 428.7 201.7, 434.9 200.6 M436 203 C436 203, 436 203, 436 203 M436 203 C436 203, 436 203, 436 203"/><text class="sk-t" x="489" y="236.8" font-size="20" text-anchor="middle">(0, 0)</text><text class="sk-t sk-b" x="300" y="312" font-size="21" text-anchor="middle">every distance is 0, so the loss is perfect</text></svg><figcaption>One answer for everything. The loss only asks whether two embeddings agree.</figcaption></figure>

> [!DEFINITION] Collapse
> The encoder gives the same embedding, or nearly the same, to all inputs. In the language of [energy](jepa-energy.md): the landscape is flat, and every answer fits every question.

> [!DEFINITION] Dimensional collapse
> The embeddings differ, but they use only some of their $$d$$ directions. Example: 128 numbers of which 127 always repeat the first one.

The second kind is the sneaky one. A quick look at a few numbers finds nothing wrong.

> [!PAPER] Jing et al. (2022), Understanding Dimensional Collapse in Contrastive Self-supervised Learning · §3 · page 3
> [![A sphere on which all arrows end in one point, and a sphere on which they fill a thin disc](/img/jepa/papers/g2-two-collapses.png)](/img/jepa/papers/g2-two-collapses.png)
>
> **What it says:** in complete collapse all vectors shrink to one point. In dimensional collapse they "only span a lower dimensional space".
>
> **What it means:** the authors trained SimCLR, a method that pushes different images apart. For such a loss the point is an expensive answer. Yet they found that several of the 128 directions of the embedding had dropped to zero. So a method that works against the first kind can still suffer from the second.
>
> In this paper $$z$$ is an embedding. On our pages $$z$$ is only the latent variable, and embeddings are $$s$$.

## It looks fine first

The 2006 tutorial has a lovely small experiment. Two little networks must learn the curve $$y = x^2$$. The energy is the distance between their outputs, $$E(x, y) = \lVert G_1(x) - G_2(y) \rVert_1$$. Training only lowers the energy of the true pairs. Within 9 epochs, the authors report, the surface goes flat.

We rebuilt it: two networks with 10 hidden units, 200 points and five seeds. Then we asked a fair question at each stage. For a given $$x$$, which $$y$$ has the lowest energy, and how far is it from $$x^2$$? The mean distance is our **curve error**.

| Epoch | Energy of the true pairs | Energy of all pairs | Curve error |
|---|---|---|---|
| 0 | 4.58 | 4.51 | 0.865 |
| 5 | 0.069 | 0.329 | 0.045 |
| 300 | 0.025 | 0.141 | 0.033 |
| 700 | 0.024 | 0.077 | 0.084 |
| 1,500 | 0.014 | 0.024 | **0.258** |

In the last row, the curve error of the five seeds lies between 0.09 and 0.40.

Read the last column slowly. After 5 epochs the model knew the curve. But the loss went on falling, and somewhere after epoch 300 the answers turned bad. The third column tells why: the energy of **all** pairs, right and wrong, sinks as well. At the end the whole surface lies near 0.02, and small bumps decide where its lowest point is.

<figure class="fig"><svg viewBox="0 0 720 350" role="img" aria-label="Distance between the lowest point of the energy and the true curve, against epochs, mean of five seeds. With the energy loss alone it stays near 0.05 until about epoch 500 and then climbs to 0.29. With a loss that also pushes wrong answers up it falls to 0.002."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="300.0" x2="530" y2="300.0"/><text class="t-tick" x="56.0" y="304.0" text-anchor="end">0</text><line class="grid" x1="64" y1="210.0" x2="530" y2="210.0"/><text class="t-tick" x="56.0" y="214.0" text-anchor="end">0.1</text><line class="grid" x1="64" y1="120.0" x2="530" y2="120.0"/><text class="t-tick" x="56.0" y="124.0" text-anchor="end">0.2</text><line class="grid" x1="64" y1="30.0" x2="530" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">0.3</text><text class="t-tick" x="64.0" y="320.0" text-anchor="middle">5</text><text class="t-tick" x="177.3" y="320.0" text-anchor="middle">20</text><text class="t-tick" x="267.0" y="320.0" text-anchor="middle">60</text><text class="t-tick" x="341.9" y="320.0" text-anchor="middle">150</text><text class="t-tick" x="440.2" y="320.0" text-anchor="middle">500</text><text class="t-tick" x="530.0" y="320.0" text-anchor="middle">1,500</text><line class="axis" x1="64" y1="300" x2="530" y2="300"/><polyline class="l2" points="64.0,259.5 177.3,255.9 267.0,270.3 341.9,247.8 398.5,270.3 440.2,249.6 467.7,224.4 496.9,41.7 530.0,67.8"/><g class="mark"><title>attract only, 5: 0.045</title><circle class="s2 ring" cx="64.0" cy="259.5" r="5"/></g><g class="mark"><title>attract only, 20: 0.049</title><circle class="s2 ring" cx="177.3" cy="255.9" r="5"/></g><g class="mark"><title>attract only, 60: 0.033</title><circle class="s2 ring" cx="267.0" cy="270.3" r="5"/></g><g class="mark"><title>attract only, 150: 0.058</title><circle class="s2 ring" cx="341.9" cy="247.8" r="5"/></g><g class="mark"><title>attract only, 300: 0.033</title><circle class="s2 ring" cx="398.5" cy="270.3" r="5"/></g><g class="mark"><title>attract only, 500: 0.056</title><circle class="s2 ring" cx="440.2" cy="249.6" r="5"/></g><g class="mark"><title>attract only, 700: 0.084</title><circle class="s2 ring" cx="467.7" cy="224.4" r="5"/></g><g class="mark"><title>attract only, 1,000: 0.287</title><circle class="s2 ring" cx="496.9" cy="41.7" r="5"/></g><g class="mark"><title>attract only, 1,500: 0.258</title><circle class="s2 ring" cx="530.0" cy="67.8" r="5"/></g><polyline class="l3" points="64.0,198.3 177.3,267.6 267.0,275.7 341.9,293.7 398.5,296.4 440.2,297.3 467.7,296.4 496.9,295.5 530.0,298.2"/><g class="mark"><title>attract and push, 5: 0.113</title><circle class="s3 ring" cx="64.0" cy="198.3" r="5"/></g><g class="mark"><title>attract and push, 20: 0.036</title><circle class="s3 ring" cx="177.3" cy="267.6" r="5"/></g><g class="mark"><title>attract and push, 60: 0.027</title><circle class="s3 ring" cx="267.0" cy="275.7" r="5"/></g><g class="mark"><title>attract and push, 150: 0.007</title><circle class="s3 ring" cx="341.9" cy="293.7" r="5"/></g><g class="mark"><title>attract and push, 300: 0.004</title><circle class="s3 ring" cx="398.5" cy="296.4" r="5"/></g><g class="mark"><title>attract and push, 500: 0.003</title><circle class="s3 ring" cx="440.2" cy="297.3" r="5"/></g><g class="mark"><title>attract and push, 700: 0.004</title><circle class="s3 ring" cx="467.7" cy="296.4" r="5"/></g><g class="mark"><title>attract and push, 1,000: 0.005</title><circle class="s3 ring" cx="496.9" cy="295.5" r="5"/></g><g class="mark"><title>attract and push, 1,500: 0.002</title><circle class="s3 ring" cx="530.0" cy="298.2" r="5"/></g><line class="grid" x1="536.0" y1="67.8" x2="546.0" y2="67.8"/><rect class="s2" x="550.0" y="62.8" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="71.8" text-anchor="start">attract only: 0.258</text><line class="grid" x1="536.0" y1="298.2" x2="546.0" y2="298.2"/><rect class="s3" x="550.0" y="293.2" width="10" height="10" rx="2"/><text class="t-note" x="566.0" y="302.2" text-anchor="start">attract and push: 0.002</text><text class="t-tick" x="297.0" y="340.0" text-anchor="middle">epochs</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">curve error</text></svg><figcaption>Our run, mean of five seeds. The red line only lowers the energy of true pairs. The green one also pushes the strongest wrong answer up.</figcaption></figure>

The second line in the chart uses a loss from the same tutorial. For each $$x$$ take the wrong answer $$\bar y$$ with the lowest energy, and push it up until it reaches the margin $$m = 1$$. "Wrong" must mean clearly wrong: we search among 20 values that are at least 0.3 away from the true one.

$$
L = E(x, y)^2 + \max\bigl(0,\; m - E(x, \bar y)\bigr)^2
$$

By hand: a true pair with the energy 0.2 and a wrong one with 0.4 give $$0.04 + 0.36 = 0.40$$. Almost the whole loss now comes from the wrong answer. With this loss the curve error ends at 0.002 for every seed. That is as good as our grid of possible answers allows.

> [!PAPER] LeCun et al. (2006), A Tutorial on Energy-Based Learning · §5.1 · page 25
> [![Four energy surfaces during training: the surface gets flatter and flatter](/img/jepa/papers/g2-flat-2006.png)](/img/jepa/papers/g2-flat-2006.png)
>
> **What it says:** the surface at the start and after 3, 6 and 9 epochs. "Clearly the energy is collapsing to a flat surface." Nothing stops the two networks from ignoring their inputs and giving identical outputs.
>
> **What it means:** this is the danger of every JEPA, drawn in 2006, in a toy with one number in and one number out. Our version took longer to go flat. The start, the step size and the optimiser differ, so only the direction counts.

## Our toy for the next pages

To see both kinds of collapse we use a slightly larger toy, and we keep it for the next three pages. A ball has **4 hidden numbers**, for its place and its speed. 32 sensors look at it. Each look also picks up 16 other numbers that are new every time: light, dust, shadows. They are twice as strong as the ball. Two looks at the same ball are a pair.

The encoder is a small network that turns 32 sensor values into an embedding of 8 numbers. Here is the core of the run:

```python
for step in range(2000):
    ball = torch.randn(256, 4)             # the hidden truth: never shown to the network
    a, b = net(look(ball)), net(look(ball))  # two looks, different dust
    loss = (a - b).square().sum(1).mean()    # "agree!", and nothing else
    opt.zero_grad(); loss.backward(); opt.step()
```

At the end a linear probe tries to read the 4 hidden numbers from the embedding of new balls. Its score is $$R^2$$: 1 is perfect, and 0 is no better than always guessing the average. The probe first stretches every direction of the cloud to the same size. So a cloud is not punished for being small, only for being empty.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g2_cloud"></div><figcaption>Real snapshots of this toy, with embeddings of 3 numbers so that you can see them. Blue and green are two looks at one ball. Compare the three losses.</figcaption></figure>

In the first run the cloud shrinks to a point. In the second we ask each number to keep its spread. The network obeys, and makes the three numbers nearly copies of each other, some with the sign turned: almost a line. Only the third loss, which also forbids copies, keeps a cloud with a volume. This is [VICReg](jepa-vicreg.md), and its page explains the terms.

## Five ways to look at the cloud

The loss is blind, so we need gauges. Collect the embeddings of many inputs as rows of a matrix $$S$$ with $$N$$ rows and $$d$$ columns, and subtract the mean of each column. Use these batches of four points in two dimensions for the hand work:

- **square:** (1, 1), (1, −1), (−1, 1), (−1, −1)
- **line:** (1, 1), (1, 1), (−1, −1), (−1, −1)
- **speck:** the square, one thousand times smaller

### 1. The spread

The standard deviation of each of the $$d$$ numbers, and then the average over them:

$$
\text{std}_j = \sqrt{\frac{1}{N-1} \sum_{i=1}^{N} (s_{ij} - \bar s_j)^2}
$$

For the square, each column holds 1, 1, −1, −1. The sum of squares is 4, so std = $$\sqrt{4/3}$$ = 1.15. For the line it is the same 1.15. For the speck it is 0.00115.

The spread catches the total collapse. It does not see that the line is a line.

### 2. The effective rank

The singular values $$\sigma_1 \ge \sigma_2 \ge \dots$$ of $$S$$ are the sizes of the cloud along its own main directions. Divide them by their sum to get shares $$p_k$$. Then ask: to how many **equal** directions does this correspond? The entropy answers it:

$$
\text{RankMe} = \exp\Bigl(-\sum_{k} p_k \ln p_k\Bigr), \qquad p_k = \frac{\sigma_k}{\sum_j \sigma_j} + \epsilon
$$

> [!DEFINITION] Effective rank
> A smooth count of the directions that a cloud really uses. It is 1 for a line and $$d$$ for a cloud with the same size in all $$d$$ directions. There are several formulas for it. **RankMe** is the one above.

$$\epsilon$$ is a tiny number that protects the logarithm. By hand:

| Batch | Singular values | Shares | RankMe |
|---|---|---|---|
| square | 2, 2 | ½, ½ | $$e^{\ln 2}$$ = 2 |
| line | 2.83, 0 | 1, 0 | $$e^0$$ = 1 |
| speck | 0.002, 0.002 | ½, ½ | **2** |
| square, stretched to (±1.5, ±0.5) | 3, 1 | ¾, ¼ | 1.75 |

The rank finds the line. But it gives the speck full marks. The shares do not know the size: a cloud that shrinks keeps its shape. (At a spread of exactly zero there are no shares at all. So look at the spread first.)

<figure class="fig sketch"><svg viewBox="0 0 600 376" role="img" aria-label="Three batches of four points. Square: spread 1.15, rank 2. Line: spread 1.15, rank 1. Speck: spread 0.001, rank 2. Spread cannot tell the square from the line, and rank cannot tell the square from the speck."><text class="sk-t sk-b" x="128" y="32" font-size="23" text-anchor="middle">square</text><path class="sk-l0" d="M51.8 130.6 C85.5 133.3, 113.3 133, 200.3 130.6 M53.4 131.8 C104.7 133.6, 158.1 133.6, 201.9 131.2"/><path class="sk-l0" d="M128.9 59.9 C128.1 86.8, 130.4 117.4, 127.6 207.3 M127.8 57 C127 112.3, 126 168.8, 128.4 204.9"/><circle class="sk-f1" cx="174" cy="86" r="8.5"/><path class="sk-l1" d="M174.9 77.6 C176.5 78, 179.3 78.8, 180.7 80.2 C182 81.6, 183.2 84.1, 183 86 C182.9 88, 181.2 90.5, 180 91.9 C178.7 93.3, 177.5 94.2, 175.7 94.6 C173.9 95, 170.7 95.2, 169.2 94.4 C167.6 93.6, 166.9 91.6, 166.6 89.8 C166.3 87.9, 166.8 85.4, 167.3 83.5 C167.9 81.7, 168.2 79.4, 169.9 78.4 C171.6 77.5, 176.1 78, 177.6 77.8 C179 77.7, 178.8 77.6, 178.6 77.8 M176.5 78.5 C178.3 79.1, 180.1 80.2, 181.1 81.5 C182.1 82.8, 182.6 84.4, 182.3 86.1 C182 87.9, 180.5 90.6, 179.3 91.8 C178.1 93, 176.5 92.8, 175.1 93.2 C173.7 93.6, 172.1 94.7, 170.9 94.3 C169.7 93.8, 169.1 92.1, 168 90.5 C167 88.8, 164.7 86.2, 164.8 84.3 C164.8 82.5, 166.4 80.4, 168.3 79.3 C170.2 78.2, 175.1 77.8, 176.3 77.8 C177.4 77.7, 175.7 79.1, 175.4 78.9"/><circle class="sk-f1" cx="174" cy="178" r="8.5"/><path class="sk-l1" d="M173.4 169.6 C175 169.3, 176.2 170.6, 177.5 171.8 C178.7 172.9, 180.3 174.7, 180.8 176.4 C181.3 178.1, 181.2 180.7, 180.6 182.2 C180 183.7, 178.7 184.6, 177.1 185.3 C175.5 186, 172.8 186.9, 171.1 186.4 C169.4 185.9, 167.6 183.6, 166.9 182.3 C166.1 180.9, 166.3 180, 166.6 178.2 C166.9 176.3, 167.4 172.5, 168.7 171 C170 169.6, 173.4 169.9, 174.4 169.5 C175.4 169, 174.8 168.2, 174.7 168.4 M174 167.7 C175.5 167.3, 177.8 167.9, 179 169.5 C180.1 171, 180.7 175, 180.9 176.9 C181.2 178.8, 181.4 179.3, 180.5 181 C179.6 182.7, 176.8 186.3, 175.4 187.1 C174.1 187.9, 173.5 186.4, 172.4 185.7 C171.3 185.1, 169.7 184.5, 168.6 183 C167.5 181.6, 165.9 178.7, 165.9 176.9 C166 175.2, 167.6 173.6, 168.7 172.3 C169.9 171.1, 171.6 169.8, 172.7 169.5 C173.8 169.1, 175.1 170.2, 175.4 170.3"/><circle class="sk-f1" cx="82" cy="86" r="8.5"/><path class="sk-l1" d="M80 78.3 C81.4 77.4, 82.7 77.3, 84.1 77.7 C85.4 78.1, 87 79, 88.1 80.7 C89.2 82.5, 90.7 86.1, 90.8 88.2 C90.8 90.3, 89.6 92.2, 88.4 93.5 C87.1 94.8, 85.1 96.1, 83.3 95.9 C81.6 95.8, 79.3 93.8, 77.8 92.6 C76.3 91.4, 74.8 90.6, 74.5 88.9 C74.1 87.2, 74.7 84.3, 75.9 82.4 C77.1 80.5, 80.4 78.2, 81.7 77.6 C83 76.9, 83.6 78, 83.5 78.3 M79.6 76.4 C81.2 75.6, 82.8 75.7, 84.7 76.9 C86.5 78.1, 89.8 81.6, 90.6 83.7 C91.4 85.8, 90.1 87.8, 89.5 89.4 C88.9 91, 88.2 92.3, 86.9 93.4 C85.7 94.6, 83.5 96.6, 82 96.2 C80.4 95.9, 78.5 93.3, 77.4 91.5 C76.3 89.7, 75.3 87.3, 75.3 85.6 C75.3 84, 76.5 83, 77.3 81.6 C78.1 80.3, 79.9 78, 80.4 77.4 C80.8 76.8, 80.3 78.1, 80.1 78"/><circle class="sk-f1" cx="82" cy="178" r="8.5"/><path class="sk-l1" d="M85 171.4 C86.7 171.8, 88.8 172.4, 89.5 173.8 C90.2 175.3, 89.7 178.7, 89.3 180.3 C88.8 182, 88.1 182.7, 86.8 183.7 C85.6 184.7, 83.1 186.3, 81.5 186.3 C79.9 186.3, 78.5 185, 77.2 183.8 C75.9 182.5, 74.2 180.7, 73.9 178.8 C73.6 176.9, 74.5 173.9, 75.4 172.4 C76.3 171, 77.4 170.1, 79.3 169.9 C81.1 169.8, 85.4 171.4, 86.6 171.8 C87.9 172.2, 86.9 172.6, 86.7 172.5 M80.4 170.3 C82.2 169.7, 84.2 168.6, 85.6 169.4 C87 170.2, 88 173.5, 88.7 175 C89.5 176.5, 90.5 176.9, 90.2 178.2 C90 179.5, 88.2 181.5, 87 182.8 C85.9 184.2, 85 186.2, 83.6 186.3 C82.1 186.3, 80 184.5, 78.3 183.1 C76.7 181.7, 74.2 179.4, 73.6 178.1 C73 176.9, 73.7 176.8, 74.7 175.5 C75.8 174.3, 79.2 171.3, 80.1 170.5 C81 169.7, 80.2 170.6, 80.2 170.8"/><text class="sk-t sk-c3 sk-b" x="128" y="246" font-size="20" text-anchor="middle">spread 1.15</text><text class="sk-t sk-c3 sk-b" x="128" y="276" font-size="20" text-anchor="middle">rank 2</text><text class="sk-t sk-b" x="318" y="32" font-size="23" text-anchor="middle">line</text><path class="sk-l0" d="M243.1 132.6 C273.4 129.8, 304 132.4, 393.9 133.2 M243.5 131.4 C284.8 133.4, 325.2 131.8, 392.5 131.8"/><path class="sk-l0" d="M315.8 57.4 C318.5 85.7, 314.8 119.2, 316.8 205.4 M317.9 58.8 C316.7 102.7, 317.8 146.9, 319 205.5"/><circle class="sk-f1" cx="364" cy="86" r="8.5"/><path class="sk-l1" d="M360.5 77.4 C362 76.6, 364.5 78.3, 366.2 79.1 C368 79.8, 369.8 80.6, 370.9 82 C371.9 83.3, 372.7 85.4, 372.5 87.1 C372.3 88.9, 370.9 91.5, 369.6 92.6 C368.3 93.6, 366.6 93.6, 364.8 93.5 C363.1 93.4, 360.5 92.9, 358.9 92 C357.4 91, 356 89.3, 355.4 87.6 C354.9 85.9, 354.8 83.2, 355.7 81.8 C356.7 80.3, 360 79.8, 361.2 79 C362.4 78.2, 363 77.2, 363.1 77.1 M367.1 76.5 C369 77, 370.5 79.7, 371.2 81.1 C371.9 82.5, 371.4 83.1, 371.4 85 C371.4 86.9, 372.5 91, 371.4 92.4 C370.4 93.7, 367.2 93, 365.1 93.1 C362.9 93.1, 359.7 93.6, 358.5 92.8 C357.3 92, 357.9 89.9, 357.7 88.2 C357.5 86.4, 356.7 84, 357.3 82.2 C357.9 80.5, 359.8 78.3, 361.3 77.5 C362.9 76.8, 365.6 77.6, 366.7 77.6 C367.7 77.5, 367.5 77, 367.4 77.1"/><text class="sk-t sk-c1 sk-b" x="348" y="92" font-size="20" text-anchor="end">2×</text><circle class="sk-f1" cx="272" cy="178" r="8.5"/><path class="sk-l1" d="M275.6 169.3 C277.2 169.9, 279.1 172.7, 279.8 174.3 C280.6 175.9, 280.8 177.2, 280.3 179.1 C279.8 180.9, 278.4 184.1, 276.8 185.3 C275.2 186.5, 272.5 186.5, 270.8 186.4 C269.1 186.3, 267.6 185.9, 266.6 184.6 C265.6 183.3, 265.4 180.7, 265 178.8 C264.6 176.9, 263.5 174.6, 264.2 173.3 C264.9 172, 267.3 171.3, 269.1 170.7 C271 170.2, 274.1 169.5, 275.4 169.8 C276.7 170.1, 277 172.5, 276.9 172.7 M272.6 168.9 C274.2 169, 275.7 171.2, 277.2 172.3 C278.7 173.5, 281.4 174.3, 281.4 175.9 C281.5 177.4, 278.8 179.9, 277.4 181.7 C276.1 183.6, 275 186.7, 273.4 187.1 C271.8 187.5, 269.1 185.4, 267.9 184.3 C266.7 183.2, 267 182.3, 266.2 180.7 C265.3 179.1, 263 176.4, 263 174.7 C263.1 173, 265 171.4, 266.4 170.5 C267.7 169.5, 270.1 169.5, 271.1 169.1 C272 168.8, 272.1 168, 272.2 168.4"/><text class="sk-t sk-c1 sk-b" x="288" y="184" font-size="20" text-anchor="start">2×</text><text class="sk-t sk-c3 sk-b" x="318" y="246" font-size="20" text-anchor="middle">spread 1.15</text><text class="sk-t sk-cbad sk-b" x="318" y="276" font-size="20" text-anchor="middle">rank 1</text><text class="sk-t sk-b" x="508" y="32" font-size="23" text-anchor="middle">speck</text><path class="sk-l0" d="M432.4 132.4 C462 132.8, 491.5 131.5, 580.4 130.5 M435.1 132.5 C487.1 133.1, 540.9 133.5, 582.1 132.9"/><path class="sk-l0" d="M509.6 57.3 C508.4 86.4, 508 116, 507.7 207.2 M507.3 57.7 C510.7 114.5, 510.4 171.1, 508.6 206.6"/><circle class="sk-f1" cx="510.3" cy="129.7" r="3.5"/><path class="sk-l1" d="M509.6 126 C510.1 125.8, 511.2 125.8, 511.6 126 C512 126.1, 511.5 126.6, 511.9 127.2 C512.3 127.8, 513.9 128.7, 513.8 129.6 C513.8 130.4, 512.3 132, 511.6 132.5 C511 133.1, 510.5 132.6, 510.1 132.8 C509.7 133, 509.6 134, 509.2 133.7 C508.7 133.4, 507.9 131.9, 507.5 131.1 C507 130.2, 506 129.6, 506.4 128.7 C506.8 127.7, 509.3 126.1, 510 125.6 C510.7 125.2, 510.7 125.7, 510.4 125.9 M508.9 127.8 C509.4 127.6, 509.7 127.7, 510.6 127.6 C511.4 127.5, 513.5 126.6, 514 127.1 C514.5 127.6, 514 129.8, 513.7 130.9 C513.4 131.9, 512.7 132.7, 512.2 133.4 C511.7 134, 511 134.9, 510.5 134.8 C510.1 134.7, 510.3 133.4, 509.7 132.6 C509.1 131.8, 507.4 131, 507.1 130.3 C506.7 129.5, 507.5 129, 507.6 128.2 C507.6 127.4, 507 125.7, 507.3 125.6 C507.5 125.4, 509.1 127, 509.2 127.2"/><circle class="sk-f1" cx="510.3" cy="134.3" r="3.5"/><path class="sk-l1" d="M510.8 130.6 C511.3 130.9, 511.8 132.7, 512.1 133.5 C512.5 134.3, 512.8 134.8, 512.8 135.4 C512.7 136, 512.4 136.7, 512 137.1 C511.7 137.4, 511.4 137.5, 510.6 137.6 C509.8 137.8, 508 138.4, 507.4 137.8 C506.8 137.3, 506.9 135, 506.9 134.2 C506.9 133.4, 507.2 133.7, 507.5 133.1 C507.8 132.4, 508.2 130.9, 508.9 130.5 C509.7 130, 511.6 130.5, 512.1 130.5 C512.6 130.5, 511.8 130.2, 511.9 130.5 M510.7 129.8 C511.5 129.7, 514.5 130.5, 515 131.4 C515.4 132.2, 513.6 134.2, 513.2 135.1 C512.8 136, 513.3 136.1, 512.5 136.6 C511.7 137.1, 509.1 137.8, 508.4 137.9 C507.6 138, 508.1 137.8, 508 137 C508 136.3, 508.1 134.6, 508.3 133.6 C508.5 132.6, 509.2 131.3, 509.1 130.9 C509.1 130.5, 507.8 131.2, 508.1 131.1 C508.5 130.9, 510.4 130, 511.3 130.1 C512.2 130.2, 513.3 131.5, 513.4 131.5"/><circle class="sk-f1" cx="505.7" cy="129.7" r="3.5"/><path class="sk-l1" d="M506.1 125.9 C506.5 125.9, 507.2 126.8, 507.6 127.2 C508 127.6, 508.5 127.6, 508.4 128.4 C508.4 129.3, 507.8 131.5, 507.4 132.1 C507 132.8, 506.8 132.2, 506.1 132.3 C505.5 132.4, 504.1 133, 503.4 132.8 C502.6 132.6, 501.9 131.6, 501.8 131.1 C501.6 130.6, 501.9 130.2, 502.3 129.6 C502.7 129, 503.4 128.3, 504.1 127.7 C504.7 127, 505.9 125.8, 506.2 125.7 C506.5 125.6, 505.5 126.9, 505.7 127.2 M507.8 125.6 C508.3 125.8, 509 125.8, 508.9 126.5 C508.9 127.3, 507.5 129, 507.5 130.2 C507.4 131.3, 509 133, 508.8 133.4 C508.7 133.7, 507.4 132.6, 506.7 132.3 C505.9 132, 504.6 132.2, 504.1 131.7 C503.6 131.1, 504 129.2, 503.7 128.8 C503.4 128.4, 502.3 129.6, 502.4 129.3 C502.5 129, 503.7 127.6, 504.5 126.9 C505.3 126.2, 506.9 125.2, 507.2 125.1 C507.5 125, 506.7 125.9, 506.4 126.3"/><circle class="sk-f1" cx="505.7" cy="134.3" r="3.5"/><path class="sk-l1" d="M505.9 130.7 C506.7 130.4, 507.1 130, 507.5 130.3 C507.9 130.7, 508.1 131.9, 508.4 132.9 C508.7 133.9, 509.4 135.3, 509.4 136.2 C509.4 137.1, 508.9 137.7, 508.4 138.1 C507.9 138.6, 507 139.1, 506.3 138.9 C505.5 138.7, 504.4 137.6, 503.7 137 C502.9 136.4, 501.9 136.2, 501.9 135.4 C502 134.6, 503.4 132.9, 504 132.1 C504.6 131.3, 505.3 130.5, 505.4 130.4 C505.6 130.3, 505 131.1, 505.1 131.3 M506.1 130.7 C506.8 130.6, 506.9 130.3, 507.5 131 C508 131.6, 509.2 133.6, 509.5 134.4 C509.9 135.2, 510.2 135.2, 509.6 136 C509.1 136.7, 507 138.7, 506.2 139.1 C505.4 139.6, 505.2 139.1, 504.8 138.7 C504.4 138.3, 504.1 137.4, 503.9 136.5 C503.7 135.7, 503.4 134.4, 503.7 133.6 C503.9 132.9, 504.8 132.7, 505.5 132 C506.1 131.2, 507.4 129.7, 507.7 129.4 C508 129.1, 507.5 130.1, 507.2 130.3"/><text class="sk-t sk-cbad sk-b" x="508" y="246" font-size="20" text-anchor="middle">spread 0.001</text><text class="sk-t sk-c3 sk-b" x="508" y="276" font-size="20" text-anchor="middle">rank 2</text><text class="sk-t sk-b" x="300" y="328" font-size="21" text-anchor="middle">spread misses the line, rank misses the speck</text><text class="sk-t" x="300" y="358" font-size="21" text-anchor="middle">read both</text></svg><figcaption>The three batches and two measures. Each one has its blind spot.</figcaption></figure>

The authors of RankMe warn about a second limit: compare only runs of the **same method** with it, not one method with another.

### 3. Participation ratio

The same idea without a logarithm. With $$\lambda_k = \sigma_k^2 / N$$, the variances along the main directions:

$$
\text{PR} = \frac{\bigl(\sum_k \lambda_k\bigr)^2}{\sum_k \lambda_k^2}
$$

The stretched square has $$\lambda \propto 9, 1$$, so $$\text{PR} = 100/82 = 1.22$$. RankMe said 1.75. Both are "the effective rank" in some paper, so look up the formula before you compare two numbers.

### 4. LiDAR

A direction can be wide because of the dust. LiDAR asks for directions that separate **different** inputs and stay quiet for two looks at the **same** input. It needs two covariance matrices. $$\Sigma_b$$ measures between the averages of the inputs. $$\Sigma_w$$ measures within the looks at one input, plus a tiny number on its diagonal.

$$
\Sigma_{\text{lidar}} = \Sigma_w^{-1/2}\, \Sigma_b\, \Sigma_w^{-1/2}
$$

Then apply the formula of RankMe to the eigenvalues of this matrix. By hand, with two directions that do not mix: both have the variance 1 between inputs. The first has 0.01 within, and the second has 1, so it is half dust. The ratios are 100 and 1, the shares 0.990 and 0.010, and LiDAR gives **1.06**. RankMe works with the sizes $$\sqrt{1.01}$$ and $$\sqrt{2}$$ of the whole cloud, and gives 1.97. LiDAR says "one useful direction", RankMe says "two".

### 5. The slope of the spectrum

Sort the eigenvalues of the covariance matrix and ask how fast they fall. Often they follow a power law, $$\lambda_j \propto j^{-\alpha}$$. The values 1, ½, ⅓, ¼ have $$\alpha = 1$$. Equal values have $$\alpha = 0$$, and a collapse to few directions gives a large $$\alpha$$. Work by Agrawal and co-authors, known as α-ReQ, connects good features to an $$\alpha$$ near 1. A warning comes from the authors of RankMe: on collapsed embeddings the spectrum does not follow a power law, so the slope means little there.

## All gauges on the same runs

Now the test. One untrained network and five ways to train it, with five seeds each and 2,000 steps. The gauges are means over the seeds, on 4,000 new balls. The probe learns on one half of them and is scored on the other. The rows in the middle use tricks from the next pages.

| Run | Loss | Spread | RankMe | PR | LiDAR | α | Probe $$R^2$$ |
|---|---|---|---|---|---|---|---|
| untrained | 0.36 | 0.16 | 7.41 | 4.87 | 7.17 | 1.1 | 0.19 |
| agree only | **0.00** | 0.0003 | 7.22 | 4.67 | **7.94** | 1.3 | **0.00** |
| agree, keep the spread | 0.95 | 1.14 | 1.16 | 1.00 | 1.70 | 6.0 | 0.58 |
| all terms of VICReg | 4.02 | 1.05 | 5.15 | 4.54 | 5.19 | 4.5 | 0.62 |
| VICReg, but pairs need not agree | 0.12 | 1.17 | **7.99** | **7.90** | 5.38 | 0.2 | 0.35 |
| predictor and slow copy | 0.59 | 3.23 | 5.82 | 3.01 | 6.26 | 3.0 | **0.94** |

Each gauge alone would have fooled us:

- **Loss** picks the dead network. (The losses of different rows are different formulas, so you may not compare them at all.)
- **Spread** is happy with the third row, where eight numbers are almost copies of one.
- **RankMe** and **PR** give their best mark to the fifth row. Its cloud has full rank, but 81% of the variance is dust: it differs between two looks at the same ball.
- **LiDAR** gives its best mark to the dead network. Its rank counts how **even** the ratios are, and not how large. In the dead network all eight are equally poor: the largest is 0.4. In the VICReg row it is 770.
- **α** is closest to 1 for the untrained and the dead network.

A low rank is no proof that the information is gone. In the third row, more than 99.9% of the variance lies in one direction, and this direction alone gives the probe only 0.25. But the seven tiny ones still hold information, and with them the probe reaches 0.58. Our probe stretches them and can read them. Plain distances would not show them.

Together the gauges work. Spread says that somebody is alive. Rank says that more than one direction is used. The probe says whether any of it is about the ball. Only the probe needs the hidden truth, and that is why people want the others.

Do not read the table as a race between methods. It is one toy, and we tuned nothing.

## A falling loss does not tell you

One more look at the last row, over time. Between step 400 and step 2,000 its loss went **up**, from 0.14 to 0.59. The probe did not mind: 0.93, then 0.94. The embeddings grew, and larger embeddings have larger distances.

So for these models the curve of the loss can be read in no direction:

| Loss | Embeddings | Seen in our toy |
|---|---|---|
| falls to 0 | dead | agree only |
| falls | get worse | the curve $$y = x^2$$, after epoch 300 |
| rises | stay good | predictor and slow copy |

Somebody who trains a large JEPA for weeks wants to know on day three whether it goes well. Can the gauges help there?

The first question: can a gauge **rank trained models**? The authors of LiDAR tested it on I-JEPA, on ImageNet, with many settings. They report Kendall's τ between the ranking by gauge and the ranking by a linear probe, where 1 means the same order. For the student network and a grid of settings, RankMe reached 0.58, RankMe on augmented images 0.75, and LiDAR 0.82. With randomly drawn settings the picture changed: RankMe on augmented images reached 0.90 and LiDAR 0.84. So these are useful gauges, and none of them wins always.

The second question: can a gauge **raise an alarm during one run**? Here the news is worse. The same authors saw that the rank of I-JEPA "inflates early on in training, only to rapidly diminish", and the best features come far from its highest point.

A preprint of November 2026 trained LeJEPA models on synthetic images. In nine of ten seeds the networks suddenly lost part of what they knew. The loss kept falling, and most of the eleven label-free signals kept improving.

## What to watch in practice

1. **The spread of each number.** It costs nothing, so log it from the first step. Scale the embeddings to length 1 as well: then a healthy spread is near $$1/\sqrt d$$, and far below it is total collapse.
2. **One effective rank.** Watch its course within one run, and not its value across methods.
3. **A small probe**, every now and then, on labels that you have. Nothing replaces it.
4. **An untrained copy as a baseline.** If your probe is below it, the training made this knowledge harder to read.

## Summary

- A model that makes its own targets, and only has to agree with them, can get a perfect loss with a constant. In our toy the loss fell below 0.00001 and the probe fell from 0.19 to 0.00.
- Total collapse is one point. Dimensional collapse is a cloud that uses only a few directions.
- It can look good first. Our energy model knew the curve after 5 epochs and had lost it after 1,500, with a lower loss.
- The spread finds the point and misses the line. RankMe finds the line and misses the speck. LiDAR also uses two looks at one input, and it misses the speck too.
- There are several formulas called "effective rank". For the same cloud they gave 1.75 and 1.22.
- The loss of a healthy run may rise. Read spread, rank and a probe together.

We know the disease and how to measure it. [The next page](jepa-push-apart-or-balance.md) looks at the first cures: push the others away, or balance the answers.

## References

- Y. LeCun, S. Chopra, R. Hadsell, M. Ranzato, F. J. Huang, [A Tutorial on Energy-Based Learning](https://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf), 2006. Section 5.1.
- L. Jing, P. Vincent, Y. LeCun, Y. Tian, [Understanding Dimensional Collapse in Contrastive Self-supervised Learning](https://arxiv.org/abs/2110.09348), 2022.
- Q. Garrido, R. Balestriero, L. Najman, Y. LeCun, [RankMe: Assessing the Downstream Performance of Pretrained Self-Supervised Representations by Their Rank](https://arxiv.org/abs/2210.02885), 2023.
- V. Thilak et al., [LiDAR: Sensing Linear Probing Performance in Joint Embedding SSL Architectures](https://arxiv.org/abs/2312.04000), 2023.
- N. Kakati, [Improving Signals, Declining Encoder: A Known-Answer Test of Label-Free Monitoring in Self-Supervised Learning](https://arxiv.org/abs/2610.35766), November 2026.
- Our scripts: `code/jepa/g2_energy.py` and `code/jepa/g2_toy.py`.

---
title: "Energy-Based Models: One Question, Several Right Answers"
description: "An energy is a score for how badly two things fit. Why one score can hold several right answers, how you find them, and why no probability is needed."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
motif: graph
accent: "#4fd1a1"
series_part: 5
---

A ball rolls into a box on a table. Under the box there is a peg. The ball bounces off it to the left or to the right, and nobody can say which. You only see where it comes out: at −1 or at +1.

A network that must name **one** exit, with the usual squared error, answers 0. That is [the average](jepa-why-not-pixels.md), and it is the place of the peg. No ball ever came out there.

Now turn the task around. Do not ask for the exit. Hold up an exit and ask: "does this fit?" At −1 the answer is yes, at +1 it is yes, and at 0 it is no. Three honest answers, and no average in sight.

That is the whole trick of an energy-based model. It does not answer, it **judges**.

> [!TIP] The whole idea in one minute
> - Do not ask the model for the answer. Give it the question **and** a possible answer, and ask how badly they fit. This score is the **energy**. Low means a good fit.
> - One question can have many answers with a low energy. Nothing forces them into an average.
> - To find an answer, look for a low point of the energy. This search is called inference.
> - You need to compare energies only. So you need no sum over all possible answers, which a probability would ask for.
> - The price: the score has no fixed unit, and somebody must shape the landscape. A flat one fits everything and says nothing.

<figure class="fig sketch"><svg viewBox="0 0 600 322" role="img" aria-label="Seen from above: a ball rolls behind a box. Under the box stands a peg. The ball comes out on the left side or on the right side. The average of the two answers is the place of the peg."><circle class="sk-f1" cx="50" cy="150" r="20"/><path class="sk-l1" d="M43.7 130.9 C46.9 129.2, 51.8 128.8, 55.7 130.4 C59.6 131.9, 65 136.6, 67 140.4 C68.9 144.2, 68.4 149, 67.5 153 C66.7 157, 64.9 161.5, 61.9 164.5 C58.9 167.5, 53.7 170.7, 49.6 170.9 C45.5 171, 40.6 168.2, 37.5 165.4 C34.3 162.5, 31.1 158, 30.6 153.7 C30.1 149.3, 32.3 143.2, 34.5 139.4 C36.7 135.5, 41.9 132, 43.6 130.6 C45.4 129.2, 44.7 130.8, 44.9 131.2 M59 131.8 C62.3 133.6, 66.2 138.8, 67.6 142.9 C69 146.9, 68.5 151.9, 67.5 156 C66.5 160.1, 64.7 164.9, 61.6 167.3 C58.5 169.8, 53.2 171.5, 49 170.8 C44.8 170.2, 39 166.8, 36.3 163.4 C33.5 160, 33.1 154.8, 32.6 150.4 C32.2 146, 31.7 140.4, 33.7 137.1 C35.8 133.8, 40.7 131.2, 44.7 130.5 C48.7 129.7, 55.3 132.6, 57.7 132.8 C60.2 132.9, 59.4 130.9, 59.5 131.3"/><path class="sk-l1 sk-thick" d="M78.9 151.9 C101 148.3, 126.9 149.2, 195.6 151.3 M77.8 149 C122.3 148.8, 165.2 150.3, 196.4 148.9"/><path class="sk-l1" d="M195.9 150.3 C194.2 150.7, 191.2 152.8, 185.2 156.5 M196.1 150.1 C191.6 152.4, 187.6 155.3, 185.2 157"/><path class="sk-l1" d="M195.4 149.9 C193.3 149.2, 191.7 147.5, 184.1 144 M196.2 149.9 C193.4 148.2, 191.2 146.9, 184.5 143.5"/><text class="sk-t sk-c1 sk-b" x="110" y="120" font-size="20" text-anchor="middle">speed x</text><path class="sk-f0" d="M218 44L350 44Q362 44 362 56L362 244Q362 256 350 256L218 256Q206 256 206 244L206 56Q206 44 218 44Z"/><path class="sk-l0 sk-dash" d="M219.6 42.5 C244.9 44.5, 272.8 44.7, 349.2 44.3 M219 45 C249.9 43.7, 281.1 43.4, 349.6 44.3 M350 44 C359.1 45, 362.8 48.1, 364 58 M351.7 43.7 C356 45.3, 360.6 46.7, 364.5 55.1 M363.2 55.8 C360.7 99.8, 359.8 143.1, 363.9 245.9 M363 56.8 C364 108.6, 363.8 161.3, 361.3 243.2 M362 244 C359.9 254, 359.7 255.8, 349.2 256.9 M362.7 245 C360.3 252.1, 359.1 258.4, 351.4 256 M348.4 254.6 C313.6 259.4, 282.8 258.6, 220.2 254.8 M350.9 257 C298.9 257.1, 249.2 256.1, 217.3 256.3 M218 256 C209.4 254.5, 207.9 253.7, 204 244.9 M219.7 254.6 C212.2 254.9, 203.7 252.3, 203.8 245.8 M205.9 246 C205.4 172.5, 205.4 102, 208 54.9 M206.2 243.2 C206.9 205.2, 207 164.8, 206.8 55.7 M206 56 C204 47.5, 210.2 45.2, 217.5 45.2 M204.1 54.8 C206.9 47.6, 209.1 45.3, 218.3 41.7 M218 44 C218 44, 218 44, 218 44 M218 44 C218 44, 218 44, 218 44"/><text class="sk-t sk-b" x="284" y="32" font-size="20" text-anchor="middle">the box</text><circle class="sk-f4" cx="296" cy="150" r="17"/><path class="sk-l4" d="M302.3 136 C305.6 137.1, 309.3 139.4, 310.8 142.4 C312.2 145.5, 311.9 151.1, 311.1 154.4 C310.2 157.7, 308.2 160.3, 305.5 162.3 C302.8 164.3, 298.2 166.5, 294.9 166.4 C291.6 166.2, 288 164, 285.5 161.5 C283.1 159, 280.4 155.1, 279.9 151.5 C279.5 147.9, 281 142.7, 282.8 139.8 C284.7 137, 287.5 134.6, 291.2 134.2 C294.9 133.7, 302.5 136.3, 305 137 C307.4 137.8, 306.2 138.6, 305.9 138.6 M291.6 134.8 C294.8 133.5, 299.2 132.5, 302.3 133.8 C305.3 135.2, 308 140, 309.7 142.9 C311.3 145.8, 312.7 148.5, 312.2 151.5 C311.6 154.5, 308.7 158.5, 306.3 160.9 C303.9 163.4, 300.8 166.3, 297.6 166.3 C294.5 166.4, 290.2 163.8, 287.3 161.3 C284.3 158.9, 280.7 154.6, 279.8 151.6 C278.8 148.7, 279.8 146.4, 281.7 143.6 C283.7 140.8, 289.7 136.3, 291.3 135 C292.9 133.6, 291.4 135.1, 291.4 135.4"/><text class="sk-t sk-c4 sk-b" x="296" y="198" font-size="20" text-anchor="middle">peg</text><path class="sk-l3" d="M272.6 137.6 C285.1 129.6, 319.9 101.7, 346 89.1 C372.2 76.6, 415.5 66.7, 429.6 62.3 M271.8 136.6 C284.2 128.8, 319.3 102.9, 345.4 90.3 C371.6 77.6, 414.5 65.5, 428.8 60.7"/><path class="sk-l3" d="M429.2 61.8 C428.4 62.8, 425 65.6, 418.9 69.2 M430 62.3 C426.5 64.3, 423.7 66.5, 419.6 69.2"/><path class="sk-l3" d="M430.3 61.4 C427.4 61.3, 425.2 58.8, 418.5 56.7 M430.1 62 C426.5 60.2, 422.3 58.1, 418.2 55.7"/><path class="sk-l3" d="M272.2 161.9 C284.8 170.1, 320.1 198.5, 346.5 211.2 C372.8 224, 416.5 233.9, 430.3 238.5 M271.2 161 C283.8 169, 319.6 197.1, 346.1 209.8 C372.5 222.5, 416 232.4, 429.8 236.9"/><path class="sk-l3" d="M429.4 238.2 C427.1 239.1, 424.8 239.8, 417.9 243.5 M430.4 238.2 C425.6 240.1, 421.4 242.4, 418.5 244.3"/><path class="sk-l3" d="M430.6 237.7 C428 236.2, 425.7 234.7, 419.2 231 M429.7 237.9 C426.2 235.1, 421.9 232.1, 419.5 230.8"/><circle class="sk-f3" cx="458" cy="56" r="20"/><path class="sk-l3" d="M450.3 37.4 C453.5 35.5, 459.3 35, 462.9 36 C466.5 37, 469.8 40.1, 472.1 43.6 C474.5 47, 477.3 52.4, 477.1 56.9 C476.8 61.3, 473.6 67.2, 470.7 70.3 C467.7 73.5, 463.3 75.1, 459.6 75.7 C455.8 76.3, 451.5 76.2, 448.3 74 C445.1 71.7, 441.6 66.4, 440.2 62.1 C438.8 57.9, 437.6 52.7, 439.8 48.3 C442 43.9, 450.5 38, 453.3 35.9 C456 33.8, 456.6 35.4, 456.4 35.9 M450 38.9 C453.4 37.2, 458.3 37, 462.4 37.8 C466.4 38.6, 472.1 40.4, 474.5 43.9 C476.9 47.3, 477.5 54.1, 476.9 58.7 C476.3 63.3, 473.8 68.3, 470.9 71.5 C468 74.7, 463.3 77.6, 459.6 77.8 C455.8 77.9, 451.8 75.4, 448.4 72.6 C445.1 69.8, 440.9 65, 439.7 60.9 C438.5 56.7, 439.7 51.4, 441.2 47.4 C442.6 43.4, 446.8 38.2, 448.4 36.7 C450 35.3, 450.2 38.2, 450.5 38.7"/><circle class="sk-f3" cx="458" cy="244" r="20"/><path class="sk-l3" d="M463.8 224.5 C467.4 225.7, 471.4 230.9, 473.4 234.8 C475.4 238.8, 476.4 243.9, 475.8 248.1 C475.2 252.2, 472.6 257, 469.7 259.7 C466.8 262.4, 462.4 264.1, 458.3 264.2 C454.2 264.3, 448.2 263.3, 445 260.4 C441.8 257.5, 439.8 251.2, 439.2 246.8 C438.7 242.5, 439.7 238, 441.7 234.3 C443.7 230.5, 447.2 225.9, 451.3 224.3 C455.4 222.7, 463.7 224.6, 466.3 224.9 C468.9 225.1, 467 225.2, 467 225.7 M465.9 224.7 C469.5 226, 475.5 230.6, 477.2 234.9 C478.8 239.1, 477.1 245.9, 475.7 250.2 C474.2 254.5, 472 258.3, 468.4 260.7 C464.7 263, 457.8 264.8, 453.8 264.3 C449.7 263.8, 446.3 261.3, 444.1 257.9 C441.8 254.5, 440.3 248.4, 440.4 243.7 C440.5 239.1, 442.6 233.4, 444.6 230.1 C446.7 226.9, 449.1 225.1, 452.7 224.2 C456.3 223.4, 463.8 224.6, 466.4 225 C469 225.4, 468.4 226.4, 468.4 226.7"/><text class="sk-t sk-c3 sk-b" x="486" y="62" font-size="20" text-anchor="start">y = +1</text><text class="sk-t sk-c3 sk-b" x="486" y="250" font-size="20" text-anchor="start">y = −1</text><path class="sk-lbad sk-dash" d="M315.8 150.3 C341.8 150.1, 363.1 149.3, 429.3 150.3 M318.4 149.5 C345 150.4, 373.4 150.4, 429.8 149.8"/><path class="sk-lbad sk-thick" d="M438.9 137.1 C441.9 142.5, 449.7 147.7, 462.6 160.5 M438.8 138.9 C445.2 145.3, 451.9 151.2, 462.3 161.5"/><path class="sk-lbad sk-thick" d="M461.7 136 C458.2 141.6, 451.7 148, 439.9 163.1 M461 138.1 C455.4 145.8, 448.3 151.5, 438.7 161.2"/><text class="sk-t sk-cbad sk-b" x="474" y="146" font-size="20" text-anchor="start">average:</text><text class="sk-t sk-cbad sk-b" x="474" y="170" font-size="20" text-anchor="start">y = 0</text><text class="sk-t sk-b" x="300" y="306" font-size="21" text-anchor="middle">two right answers, and a wrong one in the middle</text></svg><figcaption>The puzzle. Both exits are right. Their average is the peg.</figcaption></figure>

## A score in place of an answer

A function gives one output for one input. So more data or a bigger network does not help: the form of the question is wrong. We change it to "the ball had this speed, and it came out there: does this fit?"

> [!DEFINITION] Energy
> A function $$E(x, y)$$ that takes a question $$x$$ and a possible answer $$y$$ and gives **one number**. The number is low if the two fit together and high if they do not.

Yann LeCun and four co-authors made this the base of a whole tutorial in 2006. Their abstract needs one sentence: such models capture dependencies "by associating a scalar energy to each configuration of the variables". *Scalar* means a single number. *Configuration* means one complete choice of $$x$$ and $$y$$.

For our ball, let $$x$$ be the speed and $$y$$ the place where it comes out. A faster ball is thrown further to the side. We invent a rule for this table: $$y^2 = x$$. So a ball with the speed 1 comes out at ±1, and a ball with the speed 4 at ±2. Here is an energy that knows the rule:

$$
E(x, y) = (y^2 - x)^2
$$

It is 0 when the rule holds and grows when it is broken. Nobody trained it, we wrote it down to have something to play with.

### By hand: fifteen numbers

Put five possible answers into it, for three speeds.

| | $$y=-2$$ | $$y=-1$$ | $$y=0$$ | $$y=1$$ | $$y=2$$ | Lowest at |
|---|---|---|---|---|---|---|
| $$x = 0$$ | 16 | 1 | **0** | 1 | 16 | 0 |
| $$x = 1$$ | 9 | **0** | 1 | **0** | 9 | −1 and +1 |
| fast, $$x = 4$$ | **0** | 9 | 16 | 9 | **0** | −2 and +2 |

Check one entry yourself: for $$x = 1$$ and $$y = 2$$ we get $$(4 - 1)^2 = 9$$.

Read the middle row. Both true exits cost 0. The average answer, $$y = 0$$, costs 1. The energy does not only allow two answers, it also **rejects the average**. For the fast ball the average is the worst entry of the row, with 16.

<figure class="fig sketch"><svg viewBox="0 0 600 372" role="img" aria-label="The energy for speed 1 as a curve over y. It has two valleys at minus 1 and plus 1 with the energy 0. Between them is a hill with the energy 1, exactly at the average answer."><path class="sk-l0" d="M39.1 289.4 C144.8 291.7, 248.1 291.5, 559.3 289.4 M39.8 289.9 C221.3 292.6, 403.7 292.6, 560 289.7"/><path class="sk-l1 sk-thick" d="M73.4 66.5 C75.6 77.4, 81.3 112.1, 85 131.8 C88.6 151.5, 91.5 169.4, 95.2 184.7 C98.9 199.9, 103 212, 107 223.4 C110.9 234.8, 115.1 245, 118.8 253.2 C122.4 261.4, 125.2 267.6, 128.8 272.6 C132.5 277.6, 136.8 280.5, 140.8 283.2 C144.8 285.9, 149 287.8, 152.8 288.9 C156.6 290.1, 159.6 291.1, 163.4 290.3 C167.2 289.6, 171.5 286.6, 175.4 284.4 C179.3 282.3, 182.9 280.2, 186.8 277.4 C190.6 274.7, 194.8 271.2, 198.5 267.9 C202.3 264.5, 205.5 260.9, 209.1 257.4 C212.8 253.9, 216.6 250.4, 220.4 246.8 C224.3 243.2, 228.5 239.6, 232.2 236 C236 232.5, 239.1 228.8, 242.8 225.5 C246.4 222.2, 250.3 218.9, 254.1 216.1 C257.9 213.4, 261.3 211.1, 265.3 208.9 C269.4 206.6, 274.4 204.5, 278.1 202.8 C281.9 201, 284.1 199.3, 287.8 198.4 C291.5 197.6, 296.3 197.9, 300.2 197.8 C304.2 197.8, 307.7 197.6, 311.6 198.3 C315.5 199, 319.8 200.4, 323.6 201.9 C327.3 203.4, 330.5 205.1, 334.2 207.5 C337.9 209.8, 341.9 213.1, 345.7 216.1 C349.4 219.1, 353.2 222.3, 356.8 225.4 C360.5 228.5, 364 231.1, 367.6 234.6 C371.2 238.2, 374.9 242.7, 378.7 246.6 C382.5 250.4, 386.4 254.2, 390.4 257.8 C394.3 261.3, 398.7 264.3, 402.5 267.8 C406.3 271.4, 409.2 276.1, 413 278.9 C416.8 281.8, 421.6 282.8, 425.4 284.7 C429.3 286.6, 432.5 289.4, 436.3 290.2 C440.1 291, 444.4 290.5, 448.1 289.5 C451.9 288.5, 455.1 287.1, 458.9 284.1 C462.8 281.1, 467.5 276.7, 471.2 271.4 C475 266, 477.8 259.9, 481.5 251.9 C485.2 244, 489.5 235.1, 493.3 223.7 C497.1 212.3, 500.5 198.7, 504.4 183.6 C508.3 168.5, 512.6 152.6, 516.5 132.9 C520.5 113.3, 526 77.1, 527.9 65.9 M72.6 65.9 C74.8 76.9, 81 113.3, 84.6 132.8 C88.3 152.4, 90.7 168, 94.4 183.2 C98.2 198.5, 103.3 212.4, 107.2 224.2 C111.1 236, 114.2 245.8, 117.9 253.8 C121.6 261.8, 125.6 266.9, 129.5 272 C133.4 277.2, 137.4 281.8, 141.2 284.6 C145 287.3, 148.3 287.6, 152.3 288.4 C156.2 289.3, 160.8 290, 164.8 289.7 C168.8 289.4, 172.4 288.4, 176.1 286.4 C179.9 284.4, 183.6 280.6, 187.2 277.9 C190.8 275.1, 194.2 273.1, 197.8 270 C201.5 266.9, 205.6 263.1, 209.3 259.3 C213 255.4, 215.9 250.6, 219.8 246.7 C223.7 242.8, 228.8 239.7, 232.7 235.9 C236.6 232.1, 239.5 227.1, 243.3 223.9 C247.2 220.7, 251.8 219.2, 255.7 216.8 C259.7 214.4, 263.2 211.7, 266.9 209.4 C270.5 207.1, 274 204.7, 277.5 203 C281 201.4, 284.1 200.6, 287.8 199.5 C291.4 198.5, 295.5 196.8, 299.5 196.8 C303.5 196.9, 307.9 198.5, 311.9 199.7 C316 200.8, 320.5 202.1, 324 203.7 C327.5 205.3, 329.4 207.1, 332.7 209.2 C336.1 211.3, 340 213.8, 344.2 216.5 C348.4 219.2, 353.7 222.1, 357.8 225.5 C361.8 228.8, 364.8 233.4, 368.4 236.7 C372 240, 375.7 241.6, 379.3 245.3 C383 249, 386.6 254.9, 390.2 258.9 C393.8 262.9, 397.4 266, 401.1 269.2 C404.8 272.4, 408.3 275.2, 412.4 278 C416.5 280.8, 421.4 283.8, 425.6 285.8 C429.8 287.9, 433.9 289.4, 437.5 290.2 C441 291, 443.1 291.6, 446.9 290.5 C450.7 289.4, 456.4 286.7, 460.1 283.6 C463.8 280.5, 465.4 277, 469.2 272 C473 267, 478.8 261.6, 482.9 253.4 C487 245.3, 490.4 234.8, 493.9 223.2 C497.4 211.6, 500.2 198.9, 503.8 183.9 C507.5 168.9, 512.1 153, 515.8 133.4 C519.5 113.8, 524 77.5, 525.8 66.3"/><circle class="sk-f3" cx="158" cy="276" r="12"/><path class="sk-l3" d="M159.5 264.1 C161.8 264.5, 165.4 265.9, 167.2 267.9 C169 269.9, 170.5 273.4, 170.4 276.1 C170.2 278.8, 168.2 282.2, 166.5 284.2 C164.8 286.2, 162.8 287.6, 160.3 288.1 C157.8 288.7, 153.6 288.7, 151.5 287.5 C149.4 286.3, 148.1 283.5, 147.5 280.9 C147 278.4, 147.4 274.9, 148.2 272.3 C149 269.7, 149.9 266.6, 152.3 265.3 C154.7 264, 160.7 264.5, 162.6 264.4 C164.6 264.3, 164.2 264.4, 164 264.7 M161 264.9 C163.4 265.6, 166.1 267.2, 167.6 269.1 C169 270.9, 169.9 273.5, 169.6 276 C169.4 278.5, 167.6 282.2, 165.9 284 C164.3 285.8, 161.9 286.1, 159.8 286.7 C157.7 287.3, 155.1 288.3, 153.3 287.5 C151.5 286.7, 150.3 284.2, 149 281.8 C147.7 279.4, 145.4 275.8, 145.6 273.2 C145.9 270.6, 148.1 267.7, 150.6 266.2 C153.1 264.7, 159.2 264.3, 160.7 264.2 C162.3 264.1, 160.1 265.5, 159.9 265.4"/><text class="sk-t sk-c3 sk-b" x="158" y="322" font-size="20" text-anchor="middle">y = −1, energy 0</text><circle class="sk-f3" cx="442" cy="276" r="12"/><path class="sk-l3" d="M441.1 264 C443.3 263.6, 445.5 265.2, 447.3 266.8 C449.1 268.3, 451.3 270.9, 452 273.4 C452.7 275.9, 452.5 279.5, 451.6 281.7 C450.7 283.9, 448.7 285.5, 446.5 286.6 C444.3 287.6, 440.6 288.6, 438.2 287.9 C435.9 287.2, 433.3 284.4, 432.2 282.4 C431 280.4, 430.9 278.5, 431.3 275.9 C431.6 273.2, 432.5 268.5, 434.3 266.5 C436.1 264.5, 440.9 264.4, 442.3 263.8 C443.7 263.2, 442.8 262.5, 442.7 262.9 M441.9 262 C444.1 261.6, 447.3 262.6, 449 264.6 C450.7 266.6, 451.8 271.5, 452.2 274.2 C452.6 276.9, 452.7 278.4, 451.4 280.7 C450.1 283.1, 446.6 287.4, 444.6 288.5 C442.6 289.5, 441.1 288.1, 439.3 287.2 C437.5 286.3, 435.2 285.1, 433.8 282.9 C432.4 280.8, 430.5 277, 430.7 274.4 C430.8 271.9, 432.9 269.4, 434.5 267.6 C436.2 265.9, 439.1 264.3, 440.6 263.8 C442 263.4, 443 264.6, 443.3 264.8"/><text class="sk-t sk-c3 sk-b" x="442" y="322" font-size="20" text-anchor="middle">y = +1, energy 0</text><circle class="sk-fbad" cx="300" cy="184" r="12"/><path class="sk-lbad" d="M296.8 172.9 C298.7 171.7, 301.1 171.6, 303.1 172.2 C305.1 172.9, 307.4 174.4, 308.9 176.8 C310.4 179.2, 312.1 183.8, 312.1 186.7 C312 189.6, 310.4 192.4, 308.6 194.3 C306.8 196.1, 303.9 197.7, 301.4 197.6 C299 197.5, 295.8 195.2, 293.8 193.5 C291.7 191.8, 289.7 190.1, 289.2 187.6 C288.8 185.2, 289.3 181.3, 291 178.7 C292.7 176, 297.5 172.9, 299.4 171.9 C301.2 170.9, 302.2 172.4, 302.1 172.7 M296.9 170.8 C299.2 169.8, 301.8 170.1, 304.3 171.7 C306.7 173.3, 310.6 177.5, 311.7 180.4 C312.7 183.2, 311.4 186.2, 310.6 188.6 C309.8 190.9, 308.5 193, 306.6 194.6 C304.8 196.1, 301.7 198.3, 299.4 197.9 C297.1 197.4, 294.5 194.3, 292.9 191.9 C291.3 189.6, 290.1 186.1, 290 183.7 C290 181.3, 291.4 179.3, 292.7 177.3 C294 175.3, 296.9 172.6, 297.7 171.8 C298.5 171, 297.6 172.5, 297.5 172.5"/><text class="sk-t sk-cbad sk-b" x="300" y="322" font-size="20" text-anchor="middle">y = 0</text><text class="sk-t sk-cbad sk-b" x="300" y="142" font-size="20" text-anchor="middle">the average answer</text><text class="sk-t sk-cbad" x="300" y="166" font-size="20" text-anchor="middle">energy 1</text><text class="sk-t sk-b" x="300" y="360" font-size="21" text-anchor="middle">E(1, y): two valleys, a hill between them</text></svg><figcaption>The middle row as a curve. Two valleys, and the average sits on the hill between them.</figcaption></figure>

Each row has as many low points as the question has answers: one for $$x = 0$$, two for the others. The form of the model did not change for this. A network that names one exit per question cannot do it.

## Inference is a walk downhill

The energy does not give you an answer. It judges the one that you bring. To get an answer, you search for the $$y$$ with the lowest energy, and you keep $$x$$ fixed:

$$
\check y = \arg\min_{y} \; E(x, y)
$$

Read $$\arg\min_y$$ as "a $$y$$ that makes this smallest". There can be several, and the search returns one of them. The little hook on $$\check y$$ marks the result of a search, and not the output of a function.

With five candidates you read it from the table. With a smooth energy you can walk. The slope of our energy in the direction of $$y$$ is

$$
\frac{\partial E}{\partial y} = 2\,(y^2 - x) \cdot 2y = 4y\,(y^2 - x)
$$

and each step goes a little against the slope: $$y \leftarrow y - 0.1 \cdot \partial E / \partial y$$.

Start at $$y = 0.4$$ with the speed $$x = 1$$. The slope is $$4 \times 0.4 \times (0.16 - 1) = -1.344$$. So $$y$$ moves **up** by 0.134, to 0.534. Here is the same walk in code:

```python
x, y = 1, 0.4
for step in range(8):
    y -= 0.1 * 4 * y * (y * y - x)
    print(f'{y:.3f}', end=' ')
```

```text
0.534 0.687 0.832 0.935 0.982 0.996 0.999 1.000
```

After eight steps we are within 0.0002 of +1, one of the two right answers. Start at −0.4 and you get the same numbers with a minus sign: the other right answer. **The start decides which valley you find.**

The step size matters too. At $$x = 4$$ the valleys are steeper, and with the same 0.1 the walk jumps out of them. Near a valley of this energy the step must stay below $$1/(4x)$$.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g2_landscape"></div><figcaption>The whole landscape of our energy, with three other speeds. The blue line is the slice that belongs to your speed. Four balls start at four different answers and roll down.</figcaption></figure>

Play with the three speeds. The valleys move apart when the ball gets faster, exactly as $$y = \pm\sqrt{x}$$ says. A single picture holds the answers to all questions, and each question cuts one slice out of it.

One start is special. At $$y = 0$$ the slope is $$4 \times 0 \times (0 - 1) = 0$$. A ball that starts exactly on the hill never moves. Energy models need some luck or some search, and we come back to this under the limits.

> [!PAPER] Dawid and LeCun (2023), Introduction to Latent Variable Energy-Based Models · §3 · page 9
> [![A feed-forward network gives one prediction, an energy model scores pairs, and a surface shows low energy along the curve y = x squared](/img/jepa/papers/g2-energy-surface.png)](/img/jepa/papers/g2-energy-surface.png)
>
> **What it says:** the notes replace a network that outputs a prediction with a function $$F(x, y)$$ that checks "a set of constraints". Panel (b) shows such a function for data on the curve $$y = x^2$$. They add that the energy function is not unique: the same data fit many landscapes.
>
> **What it means:** these are notes of LeCun's own course at a summer school in 2022, so this is the line of thought that leads to JEPA. On the left the answer **leaves** the network. On the right the answer **enters** it, next to the question. That is the whole step.
>
> The notes write $$F$$ where we write $$E$$. They keep $$E$$ for energies with one more input, which comes on [the next page](jepa-energy-and-probability.md). Look also at the sentence about uniqueness. The data tell you where the energy must be low. They do not tell you how high it must be elsewhere, and that is where the trouble of the next pages begins.
>
> Their curve $$y = x^2$$ has one $$y$$ for each $$x$$. Our rule $$y^2 = x$$ is the same curve turned on its side, and that is why it has two.

## The energy is not the loss

Both are single numbers, both want to be low, and gradient descent works on both. So people mix them up. They do different jobs.

<figure class="fig sketch"><svg viewBox="0 0 600 356" role="img" aria-label="Two jobs. Inference: the weights and x are fixed, and y moves down the energy. Training: the examples x and y are fixed, and the weights change so that the landscape gets its shape."><text class="sk-t sk-b" x="150" y="32" font-size="23" text-anchor="middle">inference</text><text class="sk-t sk-b" x="450" y="32" font-size="23" text-anchor="middle">training</text><path class="sk-l0 sk-dash" d="M298.3 15 C302 72.9, 300.6 129.5, 298.7 299 M299.5 15.9 C300.4 115, 301.7 214.3, 299.9 299.4"/><path class="sk-l0 sk-thick" d="M40.6 146.4 C42.7 147.6, 48.3 148.7, 51.8 153.4 C55.3 158, 58.1 166.9, 61.7 174.3 C65.2 181.8, 69.3 190.8, 73.1 198.2 C76.9 205.6, 81 214.3, 84.5 219 C88.1 223.7, 90.7 226.7, 94.2 226.4 C97.8 226.2, 102 222.3, 105.8 217.5 C109.7 212.8, 113.8 205.1, 117.5 197.9 C121.1 190.7, 124.1 182.1, 127.7 174.5 C131.4 167, 135.6 157.6, 139.3 152.7 C143.1 147.9, 146.6 145.3, 150.4 145.4 C154.1 145.4, 158.2 148.2, 161.8 152.8 C165.4 157.5, 168.5 165.5, 172 173.1 C175.5 180.7, 179.2 190.9, 182.9 198.5 C186.7 206.1, 190.8 214.2, 194.4 218.9 C198 223.5, 201 226.5, 204.6 226.4 C208.1 226.4, 211.9 223.2, 215.6 218.6 C219.2 214, 222.5 206.4, 226.4 198.9 C230.3 191.4, 235.2 181.4, 238.9 173.7 C242.5 166.1, 244.6 157.6, 248.2 152.9 C251.7 148.3, 258.2 147.1, 260.2 145.8 M39.8 145.8 C41.9 147.1, 47.9 149.9, 51.5 154.4 C55 158.9, 57.3 165.5, 60.9 172.9 C64.6 180.3, 69.5 191.2, 73.3 199 C77.1 206.8, 80.1 215.2, 83.7 219.7 C87.3 224.1, 91.2 226, 94.9 225.8 C98.7 225.7, 102.6 223.6, 106.2 218.9 C109.9 214.2, 113.1 204.9, 116.9 197.4 C120.7 189.9, 125.2 181, 129.1 173.9 C133 166.8, 136.5 159.4, 140.1 154.7 C143.7 150, 147.3 145.7, 150.8 145.8 C154.3 145.8, 157.5 150.1, 161.1 154.9 C164.6 159.8, 168.6 167.7, 172.2 175 C175.7 182.2, 178.6 191.1, 182.3 198.4 C186.1 205.7, 191.1 214.3, 194.9 218.7 C198.7 223.1, 201.4 224.7, 205.1 224.8 C208.8 224.9, 213.4 223.5, 217.2 219.3 C221 215.1, 224.4 207.1, 228 199.5 C231.5 191.9, 234.9 181.6, 238.3 174 C241.6 166.4, 244.6 158.8, 248.1 154 C251.7 149.1, 257.4 146.1, 259.5 144.8"/><circle class="sk-f2" cx="73" cy="160" r="12"/><path class="sk-l2" d="M74.5 148.1 C76.8 148.5, 80.4 149.9, 82.2 151.9 C84 153.9, 85.5 157.4, 85.4 160.1 C85.2 162.8, 83.2 166.2, 81.5 168.2 C79.8 170.2, 77.8 171.6, 75.3 172.1 C72.8 172.7, 68.6 172.7, 66.5 171.5 C64.4 170.3, 63.1 167.5, 62.5 164.9 C62 162.4, 62.4 158.9, 63.2 156.3 C64 153.7, 64.9 150.6, 67.3 149.3 C69.7 148, 75.7 148.5, 77.6 148.4 C79.6 148.3, 79.2 148.4, 79 148.7 M76 148.9 C78.4 149.6, 81.1 151.2, 82.6 153.1 C84 154.9, 84.9 157.5, 84.6 160 C84.4 162.5, 82.6 166.2, 80.9 168 C79.3 169.8, 76.9 170.1, 74.8 170.7 C72.7 171.3, 70.1 172.3, 68.3 171.5 C66.5 170.7, 65.3 168.2, 64 165.8 C62.7 163.4, 60.4 159.8, 60.6 157.2 C60.9 154.6, 63.1 151.7, 65.6 150.2 C68.1 148.7, 74.2 148.3, 75.7 148.2 C77.3 148.1, 75.1 149.5, 74.9 149.4"/><path class="sk-l2" d="M81.1 175.3 C81.5 178.3, 81.4 188.5, 83.5 194.6 C85.6 200.8, 92.1 209.4, 93.8 212.2 M82.3 177 C82.7 180.1, 80.8 189.5, 82.7 195.5 C84.6 201.6, 91.7 210.6, 93.6 213.3"/><path class="sk-l2" d="M93.6 211.5 C90.7 211.6, 88.7 211, 80.2 208.6 M93.3 212.4 C90.4 211.6, 87.5 210.7, 80.3 208.6"/><path class="sk-l2" d="M93.1 212.6 C91.8 209.4, 91.7 207.4, 90.4 198.8 M92.7 212.1 C92.4 209, 91.6 205.5, 90.2 199.3"/><text class="sk-t sk-cq" x="150" y="250" font-size="20" text-anchor="middle">the landscape stays</text><text class="sk-t sk-c2 sk-b" x="150" y="278" font-size="20" text-anchor="middle">y moves</text><path class="sk-l0 sk-dash" d="M340.6 175.6 C342.6 176, 347.7 176.6, 351.2 177.8 C354.7 179.1, 357.9 181.2, 361.6 183.2 C365.3 185.2, 369.9 188.1, 373.7 189.9 C377.5 191.6, 381.1 192.9, 384.5 193.9 C387.9 194.8, 390.6 195.7, 394.1 195.6 C397.6 195.6, 401.8 194.6, 405.6 193.6 C409.4 192.6, 413.1 191.5, 416.7 189.6 C420.3 187.7, 423.4 184.1, 427.2 182.1 C431 180.2, 435.7 178.7, 439.4 177.7 C443.1 176.7, 445.6 176, 449.3 176 C453.1 176, 458 176.9, 461.9 177.9 C465.8 178.9, 469.1 180.3, 472.6 182.1 C476.1 183.9, 479.5 186.9, 483 188.8 C486.5 190.6, 489.7 192, 493.4 193.2 C497.1 194.4, 501.5 195.7, 505.3 195.9 C509.1 196.1, 512.5 195.6, 516.1 194.4 C519.7 193.2, 523.4 190.5, 526.9 188.7 C530.4 186.9, 533.5 185.4, 537.2 183.7 C541 181.9, 545.7 179.4, 549.4 178.2 C553.1 177.1, 557.7 177, 559.3 176.5 M339.8 174.6 C341.8 175.2, 347.1 177.8, 350.6 179 C354.1 180.2, 356.9 180.1, 360.8 181.6 C364.7 183.2, 370.4 186.2, 374.3 188.3 C378.1 190.4, 380.2 193, 383.6 194.1 C387.1 195.1, 391 194.5, 394.7 194.7 C398.4 194.8, 402.4 195.9, 405.9 195.1 C409.4 194.2, 412.1 191.6, 415.8 189.6 C419.5 187.7, 424.2 185.6, 428.3 183.5 C432.4 181.4, 436.7 178.4, 440.2 177.3 C443.7 176.1, 445.7 176.7, 449.2 176.8 C452.7 176.8, 457.3 176.4, 461.3 177.6 C465.2 178.8, 469.5 182.1, 473.1 183.9 C476.6 185.7, 479.1 186.6, 482.5 188.4 C485.8 190.3, 489.3 193.7, 493.3 195.1 C497.3 196.5, 502.6 196.8, 506.3 196.8 C509.9 196.8, 511.9 196.4, 515.2 195.1 C518.4 193.8, 521.9 190.6, 525.8 188.8 C529.7 187, 534.5 186.2, 538.5 184.3 C542.6 182.3, 546.3 178.4, 550 177 C553.8 175.6, 559.5 175.9, 561 175.9"/><path class="sk-l0 sk-thick" d="M339.8 145.1 C341.8 146.6, 347.2 149.7, 350.8 154.3 C354.3 159, 357.4 165.5, 361.2 172.8 C365 180, 370.1 190.3, 373.8 197.8 C377.6 205.4, 380.3 213.8, 383.8 218.4 C387.3 222.9, 391.1 225, 394.8 225.1 C398.5 225.2, 402.4 223.4, 405.9 219 C409.5 214.6, 412.5 206.2, 416.2 198.7 C419.9 191.2, 424.3 181.6, 428.2 174 C432.1 166.4, 436.3 157.8, 439.8 153.2 C443.4 148.6, 445.9 146.5, 449.5 146.5 C453.1 146.5, 457.3 148.8, 461.2 153.4 C465 158, 469.1 166.9, 472.7 174.3 C476.3 181.7, 479.2 190.5, 482.6 197.9 C486.1 205.4, 489.7 214.3, 493.5 219 C497.4 223.8, 502.2 226.5, 505.8 226.5 C509.5 226.5, 512.1 223.8, 515.4 219 C518.8 214.3, 522.4 205.6, 526.2 198.2 C530 190.8, 534.5 182, 538.4 174.5 C542.3 167, 546 157.8, 549.7 153.1 C553.4 148.3, 559 147, 560.6 145.9 M338.6 146.6 C340.5 147.9, 345.8 148.6, 349.9 153.1 C354 157.5, 359.4 165.8, 363 173.4 C366.6 180.9, 367.9 190.9, 371.6 198.4 C375.3 206, 381.3 213.9, 385.3 218.6 C389.4 223.4, 392.3 226.7, 395.8 226.7 C399.3 226.6, 402.7 223, 406.4 218.3 C410.1 213.6, 414.4 206.2, 417.8 198.7 C421.3 191.1, 423.6 180.8, 427 173.2 C430.4 165.5, 434.3 157.4, 438 152.6 C441.7 147.9, 445.8 144.6, 449.5 144.7 C453.2 144.7, 456.2 148.1, 460.2 153 C464.1 157.9, 469.6 166.5, 473.2 174 C476.9 181.4, 478.5 190.1, 481.9 197.6 C485.3 205.1, 489.8 214.4, 493.6 219 C497.3 223.5, 500.4 225.3, 504.3 225 C508.2 224.7, 513.1 221.6, 517 217.1 C520.9 212.7, 524.2 205.8, 527.7 198.4 C531.1 190.9, 533.7 179.7, 537.5 172.4 C541.3 165, 546.6 158.8, 550.4 154.2 C554.2 149.7, 558.7 146.4, 560.1 145"/><circle class="sk-f3" cx="395" cy="176" r="12"/><path class="sk-l3" d="M390.1 164.3 C392.2 163.2, 395.7 164.8, 398.1 165.8 C400.5 166.7, 403.1 168.1, 404.6 170 C406 172, 407.1 175, 406.8 177.5 C406.5 180, 404.7 183.5, 402.9 185 C401.1 186.6, 398.6 186.9, 396.1 186.9 C393.6 186.8, 390.1 186.1, 388 184.7 C385.9 183.3, 383.9 180.9, 383.2 178.5 C382.5 176.1, 382.4 172.4, 383.8 170.3 C385.1 168.2, 389.6 166.8, 391.2 165.7 C392.9 164.7, 393.5 163.8, 393.6 163.8 M398.8 163.2 C401.4 163.8, 403.7 167.1, 404.9 169.1 C406 171.1, 405.7 172.6, 405.7 175.2 C405.7 177.8, 406.4 182.9, 404.8 184.7 C403.3 186.6, 399.3 186.3, 396.4 186.4 C393.6 186.6, 389.5 186.8, 387.7 185.6 C385.8 184.4, 385.9 181.6, 385.5 179.1 C385.1 176.7, 384.4 173.3, 385.3 170.9 C386.2 168.4, 388.7 165.6, 390.9 164.5 C393.1 163.4, 397 164.4, 398.4 164.2 C399.8 164.1, 399.3 163.7, 399.2 163.8"/><circle class="sk-f3" cx="505" cy="176" r="12"/><path class="sk-l3" d="M509.9 164.2 C512.1 164.9, 514.7 168.4, 515.8 170.7 C516.9 173, 517.2 175.3, 516.5 177.8 C515.9 180.4, 514 184.4, 511.8 186 C509.7 187.7, 506.1 188, 503.7 187.8 C501.3 187.7, 498.9 186.9, 497.4 185.1 C495.9 183.4, 495.3 179.9, 494.8 177.2 C494.3 174.6, 493.3 171.4, 494.4 169.4 C495.4 167.5, 498.5 166.2, 501.1 165.5 C503.8 164.7, 508.4 164.4, 510.2 164.9 C512 165.3, 512.2 167.9, 512.1 168.2 M505.8 163.5 C508.1 163.5, 510.5 166.2, 512.5 167.8 C514.5 169.5, 517.6 171.2, 517.7 173.5 C517.8 175.8, 514.9 179.2, 513.2 181.7 C511.4 184.1, 509.6 187.8, 507.3 188.4 C505.1 189, 501.4 186.8, 499.6 185.4 C497.7 184.1, 497.3 182.5, 496.2 180.2 C495.1 178, 492.6 174.3, 492.8 171.9 C493 169.5, 495.5 167, 497.4 165.7 C499.3 164.3, 503 164.1, 504.3 163.7 C505.6 163.3, 505.4 162.5, 505.4 163"/><path class="sk-l2 sk-thick" d="M393.4 196.4 C393.4 201.4, 393.3 205.7, 393.4 222.5 M396.1 196.5 C394.5 206, 394.5 216.5, 395.1 224.9"/><path class="sk-l2" d="M395.6 223.7 C393.7 221.4, 392.3 219.1, 388.2 213.3 M394.7 223.9 C392.7 219.6, 390 215.2, 388.5 213.1"/><path class="sk-l2" d="M395.1 223.3 C397.1 221, 398.2 219.2, 402.1 212.6 M394.9 223.6 C396.5 221.5, 397.6 219.7, 402.1 213"/><path class="sk-l2 sk-thick" d="M504.1 197.4 C504.7 203, 503.8 206.5, 502.9 226 M505 196.3 C504.9 201.6, 506 208.6, 504.3 224.1"/><path class="sk-l2" d="M504.2 224.1 C504.1 221.9, 502.4 219.4, 498 213 M505.1 223.8 C503.1 220.8, 501.7 218.1, 498.2 212.8"/><path class="sk-l2" d="M505.3 223.7 C505.9 221.6, 508.3 219.5, 511.9 212.3 M505.3 224.3 C507.1 221.3, 509 218.1, 511.8 212.7"/><text class="sk-t sk-cq" x="450" y="250" font-size="20" text-anchor="middle">the examples stay</text><text class="sk-t sk-c2 sk-b" x="450" y="278" font-size="20" text-anchor="middle">the landscape moves</text><text class="sk-t sk-b" x="300" y="340" font-size="21" text-anchor="middle">energy finds answers, a loss makes the energy</text></svg><figcaption>Two kinds of movement. During inference the answer moves. During training the landscape moves.</figcaption></figure>

| | Inference | Training |
|---|---|---|
| Fixed | the weights and $$x$$ | the examples $$(x, y)$$ |
| Moves | the answer $$y$$ | the weights |
| Goes down | the energy $$E(x, y)$$ | the loss |
| Result | an answer | a landscape |

> [!PAPER] Dawid and LeCun (2023) · §3 · page 9
> [![The warning box: the energy is used only for inference](/img/jepa/papers/g2-not-the-loss.png)](/img/jepa/papers/g2-not-the-loss.png)
>
> **What it says:** the energy function is "not the objective function to minimize within the learning". It is used for inference. Training needs a loss function of its own, and its goal is a landscape in which observed pairs lie lower than pairs that were not observed.
>
> **What it means:** suppose you ignore the warning and train by making the energy of your examples small. Nothing else. Then there is a lazy solution: make the energy small **everywhere**. If the networks are flexible enough, they can do it. A landscape without hills gives 0 for every example, and it accepts the ball that went through the peg.
>
> So something must keep the energy high at the wrong answers. (Wrong, and not just unseen: a right exit can be missing in the data.) This second half is the hard one. Our experiment on [the page about collapse](jepa-collapse.md) shows what happens without it.

Do not read the warning too strictly. Some losses are nothing but the average energy of the examples. Plain regression is one, with the energy $$(y - h(x))^2$$ and a network $$h$$. Its walls rise by themselves, so nothing can go flat. The price: one valley, one answer.

[I-JEPA](jepa-i-jepa.md) is another one. It also trains on the average distance of true pairs, and there nothing in the loss stops the flat landscape. The help comes from [the way it is trained](jepa-the-slow-teacher.md).

## Why no probability is needed

The classical way to handle two answers is a probability distribution: 50% left, 50% right. The probabilities must sum to 1. So a model that scores whole answers must add up the scores of all possible answers.

For the next word this works. A language model has a list of some ten thousand tokens or more, and a softmax adds them up. For the next *image* it does not. A small grey picture of 8 × 8 pixels with 256 levels has $$256^{64}$$ versions, which is about $$10^{154}$$. Nobody can add them up, and this is only a stamp.

There are ways around the sum. PixelRNN, for example, paints a picture pixel by pixel. Each step is a small choice among 256 levels, and the product of all steps is a correct probability. But the model must then be built in this way. An energy may have any form.

Now look at what the search needs. To find the best answer you must know which one is **better**, and nothing more. In symbols, the lowest points are the same for

$$
E(x, y) \quad\text{and}\quad 10\,E(x, y) + 5,
$$

because multiplying by a positive number and adding a constant move no valley. In our middle row, 9, 0, 1, 0, 9 becomes 95, 5, 15, 5, 95. The lowest entries are still at −1 and +1. All these landscapes give the same answers, so there is nothing to normalise. (Only the walk must take steps that are ten times smaller.)

The notes give chess as an example. A player picks the move with the best score. The score of a position is not a probability, and there is no need that all scores of all positions add up to anything.

The freedom has a second side. Any function that gives a number can be an energy. You may use a distance, a network with any output, or a sum of three other energies. With probabilities, each of these would need its own normalisation.

## You know many energies already

The word sounds like physics, but the thing is familiar.

| Model | Energy $$E(x, y)$$ | How the lowest point is found |
|---|---|---|
| regression | $$(y - h(x))^2$$ | directly: $$y = h(x)$$ |
| classifier | minus the score of class $$y$$ | try all classes |
| nearest neighbour | the distance from $$x$$ to the example $$y$$ | look at all examples |
| planning with a [world model](jepa-world-models.md) | the distance between the predicted end and the goal | search over actions |
| **JEPA** | $$D(g_\phi(f_\theta(x)),\ f_{\bar\theta}(y))$$ | see below |

The last row is the reason for this page. In a [JEPA](jepa-predict-the-meaning.md), the encoder $$f_\theta$$ turns the context $$x$$ into an embedding. The predictor $$g_\phi$$ guesses the embedding of the target $$y$$. The distance $$D$$ between the guess and the true embedding **is** the energy. Low energy: this $$y$$ could well follow from this $$x$$.

By hand: the predictor says (6, 1) for the place and the speed of a ball. A frame with the embedding (6, 1) has the energy 0. A frame with (4, 0) has the energy $$2^2 + 1^2 = 5$$. The model never drew a frame. It only judged two of them.

Does this help with the two exits? Not yet. The guess of the predictor is **one** point, so the landscape has one valley. If the embedding keeps the exit as −1 or +1, the best guess under squared error is 0 again. Our handmade energy had two valleys because we built them in. An energy **can** hold many answers, but this one does not.

The encoder has one way out. Suppose two frames differ only in a scratch on the ball, and the encoder drops the scratch. Then both frames have the same embedding and the same energy. What the encoder forgets, the energy forgives.

That is useful for a scratch. For the exit side it would be a disaster, because we want to know that there are two. The next page adds a knob for this case, the latent variable $$z$$.

## What you give up

Energies are not free. Four limits matter later.

1. **No unit.** An energy of 3 means nothing by itself. It is only more than 2 and less than 4, and only inside the same model. Two models that were trained apart can have different scales. The notes call energies "uncalibrated" for this reason, and they say that it is not straightforward to combine two such models.
2. **No direct measure of doubt.** A distribution tells you 50 to 50. Two valleys with the energy 0 tell you that both are possible, but not how often each happens. If a rare exit is very expensive, you need to know that.
3. **The search costs time.** A plain network answers in one pass. Our walk took eight steps in one dimension. It can also stop in a valley that is not the lowest one, or stay on a hill as at $$y = 0$$.
4. **The landscape can be empty.** If every $$y$$ has the same energy, each answer is as good as the next one. This is the energy view of [collapse](jepa-collapse.md), and the largest danger for a JEPA.

The third limit is the smallest for JEPA. During training, nobody searches for $$y$$: the target is there, and the model only calculates the distance. After training, many uses need the encoder alone. The search comes back when a robot [plans](jepa-planning.md), and then it runs over actions.

## Summary

- A network that names one answer gives the average of the right ones, which can be wrong every time.
- An energy $$E(x, y)$$ takes the question and a possible answer, and gives one number: low for a good fit.
- With $$E = (y^2 - x)^2$$ and $$x = 1$$, both exits −1 and +1 cost 0, and the average costs 1.
- Inference is a search for a low point in $$y$$. The start decides which valley you find.
- The energy finds answers. The loss shapes the energy. If you only lower the energy of the examples, a flexible model can go flat.
- To find the best answer only the order of energies matters, so nothing has to add up to 1. The price is a score without a unit.
- In a JEPA the energy is the distance between the predicted and the true embedding. With one guess it has one valley.

Sometimes you do want a probability, or a knob for what you cannot know. [The next page](jepa-energy-and-probability.md) builds the bridge, and finds out what the bridge costs.

## References

- Y. LeCun, S. Chopra, R. Hadsell, M. Ranzato, F. J. Huang, [A Tutorial on Energy-Based Learning](https://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf), 2006.
- A. Dawid, Y. LeCun, [Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence](https://arxiv.org/abs/2306.02572), 2023. Notes of a course at Les Houches in 2022.
- A. van den Oord, N. Kalchbrenner, K. Kavukcuoglu, [Pixel Recurrent Neural Networks](https://arxiv.org/abs/1601.06759), 2016.

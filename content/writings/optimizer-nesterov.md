---
title: "Nesterov: Look Before You Step"
description: "Momentum rolls past its goal. Nesterov's change is tiny: measure the slope at the place where you are about to land. Why that acts as a brake, and how PyTorch hides it."
date: 2027-01-02
tags: [optimizers, gradient-descent, learning-rate, training]
series: "Optimizers from the Ground Up"
series_part: 4
motif: waves
accent: "#7c9cff"
---

You ride a bicycle down a hill, fast. There is a wall at the bottom. Do you look at the road under your front wheel? No. You look at the place where you will be in a moment, and you brake early.

[Momentum](optimizer-momentum.md) looks under the wheel. It measures the slope where it stands, and then its speed carries it somewhere else. Nesterov's change is to look ahead first.

<figure class="fig sketch"><svg viewBox="0 0 600 340" role="img" aria-label="A bicycle on a slope toward a wall. Momentum looks at the ground under the wheel. Nesterov looks at the place where the bicycle will be in a moment."><path class="sk-l0 sk-thick" d="M18.7 109.2 C91.4 142.1, 160.3 172.3, 369 261.2 M19.6 109.9 C142.2 165.6, 265.5 218.7, 370 261.5"/><path class="sk-l0 sk-thick" d="M370.8 263.6 C413.5 259.8, 459.5 260.6, 589.7 263.1 M369.8 261.2 C452.1 260.4, 532.9 261.8, 590.3 261.1"/><path class="sk-fbad" d="M533 148L567 148Q570 148 570 151L570 257Q570 260 567 260L533 260Q530 260 530 257L530 151Q530 148 533 148Z"/><path class="sk-lbad sk-hatch" d="M533.2 150.8 C533.2 150.8, 533.2 150.8, 533.2 150.8 M533.2 150.8 C533.2 150.8, 533.2 150.8, 533.2 150.8 M531.8 165.3 C538.8 160.7, 540.5 155.9, 545.2 152.5 M532.7 165.8 C537.5 158.9, 542.4 154.1, 546.1 151.4 M534.7 178.6 C537.3 174.2, 545.1 167.8, 558.8 152.2 M532.3 179.3 C538.5 171.4, 545.9 163.7, 557 150.2 M533.3 192.3 C543 181.9, 550.6 173, 566.8 151 M533.7 190.8 C540.3 182.8, 549.3 173, 567.4 150.8 M531.4 207 C546.5 190.1, 560.5 175, 569.2 163.9 M533.1 205.2 C543.3 196.3, 551.9 183.2, 567.3 164.9 M534 220.8 C542.1 210.9, 547 203.9, 569 180 M532.3 218.8 C544.7 206.5, 558.1 192.8, 568.1 179.5 M534.9 233.1 C545.1 221.4, 555.6 211.9, 565.9 195 M532.6 233.2 C541.1 223.2, 550.1 212.1, 569 193.9 M534.7 247 C539.6 237.3, 546.4 227.7, 568.4 205.4 M532 247.3 C541.6 237, 549 228.7, 568.8 206.7 M535.4 259.5 C547.1 244.1, 557.3 229.1, 566.8 220.6 M535.9 259.4 C546.4 246.8, 556.8 231.8, 567.5 221.5 M547.8 257.6 C557.3 248.6, 563.8 242, 566.6 233.3 M548 257.7 C554.2 250.6, 561.3 241.6, 568.5 233.8 M557.1 259.8 C562.9 255.9, 566.7 249.2, 569 246.4 M557.8 258.4 C562.2 255.3, 565.5 251.4, 567.7 247.6"/><path class="sk-lbad" d="M531.4 147.6 C538.5 150.2, 547 149.2, 564.9 150.1 M533.6 147.6 C539.6 147.4, 547.4 147.7, 566.1 148.6 M567 148 C567.4 149.5, 570.6 150.1, 571.7 151.8 M565.1 147.9 C570.7 147.6, 570.4 146.7, 572 150.9 M570.9 150.2 C567 180.5, 569.8 215.4, 569.1 259 M570 151.6 C569.2 185.8, 571 220.8, 570.7 257.2 M570 257 C570.3 258.2, 571.1 262, 566 259 M570.9 255.7 C570.9 257.5, 568 258.2, 566.2 260.7 M566.9 262.1 C557.6 258.1, 551.6 258.2, 535.2 258.3 M566.3 261 C556.3 260.1, 543.7 260.1, 533.3 260.2 M533 260 C529.8 260.4, 531.9 258, 529.2 258.5 M533.6 258.5 C532.8 259.7, 531.8 259.5, 531.5 256.2 M530.9 257.8 C531.7 235.6, 530.5 209.6, 531.6 149.4 M529.4 257.8 C531.4 225.5, 530.6 193.3, 529 152 M530 151 C532 148, 530.2 148.5, 535.2 147.3 M532.1 150.5 C531.1 149.8, 531.8 146.7, 534.9 147.9 M533 148 C533 148, 533 148, 533 148 M533 148 C533 148, 533 148, 533 148"/><circle class="sk-f1" cx="96" cy="116" r="23"/><path class="sk-l1" d="M88.9 94.2 C92.7 92, 98.2 91.8, 102.3 93.2 C106.5 94.7, 111 98.2, 113.7 102.7 C116.4 107.2, 118.7 114.9, 118.3 120.3 C118 125.7, 115 131.4, 111.6 134.8 C108.1 138.3, 102.5 141.2, 97.8 141.1 C93.1 141.1, 87.2 137.8, 83.4 134.6 C79.6 131.4, 76 126.9, 75 122 C74.1 117.1, 74.6 110.2, 77.8 105.3 C81 100.3, 90.6 94.4, 94.3 92.4 C98 90.5, 100 93.1, 99.9 93.6 M90.9 91.5 C95.2 89.9, 100.9 90.8, 105.3 93.6 C109.7 96.4, 115.5 103.1, 117.4 108.2 C119.2 113.3, 118 119.6, 116.4 124.3 C114.9 129, 111.8 133.6, 108 136.4 C104.2 139.3, 98.3 142.1, 93.8 141.3 C89.3 140.4, 84.1 135.7, 81.1 131.5 C78 127.3, 75.7 120.8, 75.6 115.9 C75.6 111, 78 106, 80.6 102.1 C83.3 98.2, 89.9 94, 91.7 92.5 C93.6 91.1, 91.6 93.2, 91.5 93.4"/><circle class="sk-f1" cx="168" cy="148" r="23"/><path class="sk-l1" d="M176.7 128.9 C181 130.4, 185.9 133.8, 187.9 138 C189.9 142.1, 189.7 149.3, 188.5 153.8 C187.4 158.3, 184.5 162.2, 180.8 164.9 C177.1 167.6, 171 170.2, 166.4 170 C161.9 169.8, 156.9 166.9, 153.6 163.5 C150.2 160.2, 146.8 154.9, 146.3 150.1 C145.7 145.2, 147.6 138.5, 150.2 134.6 C152.7 130.7, 156.7 127.4, 161.7 126.7 C166.6 126, 176.7 129.3, 180.1 130.3 C183.4 131.2, 181.9 132.3, 181.6 132.4 M161.6 127.5 C165.9 125.7, 172 124.7, 176.1 126.5 C180.3 128.2, 184.3 134, 186.5 138 C188.8 142, 190.5 146.2, 189.8 150.4 C189 154.6, 185.3 160, 182 163.2 C178.6 166.5, 174.1 169.9, 169.7 170 C165.3 170.1, 159.6 166.9, 155.7 163.7 C151.7 160.5, 147.3 154.8, 146.2 150.7 C145 146.5, 146.3 142.7, 148.8 138.8 C151.3 135, 159.2 129.4, 161.3 127.7 C163.4 125.9, 161.4 127.8, 161.4 128.2"/><path class="sk-l1 sk-thick" d="M95.1 116.6 C102.1 109.2, 109.1 106.2, 127.9 89.2 M95.5 115.4 C104.4 109, 112 99.7, 126.5 87.8"/><path class="sk-l1 sk-thick" d="M123.8 87.4 C135.6 98.2, 140.3 114.1, 166.8 147.4 M125.9 88.8 C137.5 106.9, 151.2 124.9, 169 147.5"/><path class="sk-l1 sk-thick" d="M96.9 114.3 C104.3 118.2, 114 114.4, 142.1 118.1 M96.3 116 C111.4 115.9, 124.7 115.3, 141.2 115.2"/><circle class="sk-f1" cx="134" cy="54" r="13"/><path class="sk-l1" d="M139.3 41.2 C141.7 42.1, 144.4 45.8, 145.6 48.2 C146.8 50.7, 147.2 53.3, 146.5 56 C145.8 58.8, 143.7 63, 141.4 64.8 C139.1 66.6, 135.3 67, 132.6 66.8 C130 66.7, 127.4 65.8, 125.7 63.9 C124.1 62, 123.3 58.2, 122.8 55.4 C122.3 52.6, 121.4 49.1, 122.6 46.9 C123.8 44.8, 127 43.3, 129.9 42.5 C132.7 41.7, 137.7 41.5, 139.7 42 C141.6 42.5, 141.8 45.1, 141.7 45.5 M134.9 40.5 C137.3 40.6, 140 43.3, 142.1 45.1 C144.3 46.9, 147.5 48.9, 147.7 51.4 C147.8 53.9, 144.8 57.6, 143 60.2 C141.1 62.9, 139.1 66.7, 136.6 67.3 C134.1 68, 130.3 65.8, 128.2 64.3 C126.2 62.9, 125.5 61.1, 124.3 58.7 C123.1 56.2, 120.7 52.3, 120.9 49.7 C121.2 47, 123.8 44.4, 125.9 42.9 C127.9 41.4, 131.9 41.2, 133.4 40.7 C134.8 40.3, 134.4 39.5, 134.4 40.1"/><path class="sk-l1 sk-thick" d="M130.4 68.4 C126.4 73.6, 122.3 78.3, 110.4 96.5 M133.1 68.5 C124.2 78.5, 116.9 89.8, 112.1 98.9"/><path class="sk-l1 sk-thick" d="M131.6 75.3 C135.5 77.8, 140.3 80.9, 155.7 93.2 M129.3 75.7 C141.2 81.5, 150.8 87.4, 156.6 92.6"/><text class="sk-t sk-c2" x="70" y="236" font-size="20" text-anchor="start">momentum looks</text><text class="sk-t sk-c2" x="70" y="262" font-size="20" text-anchor="start">here</text><path class="sk-l2 sk-thick" d="M150.3 216.1 C156.4 209.2, 160.2 203.5, 173 183.4 M149.6 216.9 C155.1 210.4, 158.8 204.7, 173.1 184.3"/><path class="sk-l2" d="M171.7 184.5 C171.8 187.1, 171.4 189, 170.8 197.7 M172 184.1 C171.9 186.7, 172.1 189.9, 171.3 197"/><path class="sk-l2" d="M171.2 184.1 C170.2 185.3, 167.4 186.2, 160.1 189.8 M172.1 183.8 C168.8 185, 166.1 186.4, 160.2 189.6"/><path class="sk-l4 sk-dash sk-thick" d="M159.5 62.4 C186.5 71.6, 275.9 86.4, 320.9 117.8 C366 149.2, 411.6 228.7, 429.8 250.8 M160.9 61.8 C187.8 71, 275.3 87.4, 320 118.7 C364.7 150, 410.8 227.3, 429.1 249.4"/><path class="sk-l4" d="M429.9 249.3 C428 248.1, 425.3 247.2, 419.9 243.2 M429.6 250 C426.9 248.2, 423.7 245.6, 419.4 242.5"/><path class="sk-l4" d="M429.4 250.4 C429.7 248.2, 430.8 245, 430.9 236.8 M429.8 249.7 C430.3 246.2, 430.5 242.3, 431 236.7"/><text class="sk-t sk-c4" x="376" y="74" font-size="20" text-anchor="start">Nesterov looks</text><text class="sk-t sk-c4" x="376" y="100" font-size="20" text-anchor="start">where it will be</text><text class="sk-t sk-cbad" x="550" y="130" font-size="20" text-anchor="middle">wall</text><text class="sk-t" x="300" y="318" font-size="21" text-anchor="middle">Look ahead, and you brake in time.</text></svg><figcaption>Momentum reads the slope under the wheel. Nesterov reads it at the place where the speed will take you, so the brake comes one moment earlier.</figcaption></figure>

## The failure: too heavy to stop

Take the narrow valley with a rate of 0.04 and a strong momentum, $$\beta = 0.9$$. The ball starts at $$x = 10$$, and the floor is at 0. It gains speed, rolls through 0, and comes to a stop only at $$x = -4.36$$. Then it must come all the way back. In the steep direction $$y$$ it swings from wall to wall.

It needs 82 steps to settle. Plain gradient descent at its best needed 44. All that speed was no help.

What went wrong in one single step? After step 1 the ball is at $$(9.6, 0.2)$$ with the momentum $$(10, 20)$$. The floor for $$y$$ is very close, at 0. Momentum measures the slope right there: it is $$20 \times 0.2 = 4$$, which still says "go on down". But the old momentum alone will carry $$y$$ by $$0.04 \times 0.9 \times 20 = 0.72$$, far beyond the floor. The slope is honest about the wrong place.

## The rule: measure where you will land

We already know most of the next move before we measure anything. The old momentum will move us by $$-\eta\beta\, m_{t-1}$$. So go there in your mind, measure the slope **there**, and then make the real step:

$$
g_t = \nabla L\big(w_t - \eta\beta\, m_{t-1}\big)
$$

$$
m_t = \beta\, m_{t-1} + g_t, \qquad w_{t+1} = w_t - \eta\, m_t
$$

The second line is the momentum of the last page, with no change. Only the place of the measurement is new. The sign $$\nabla L(\cdot)$$ means "the slope of the loss at this place". The place $$w_t - \eta\beta m_{t-1}$$ is called the **look-ahead point**.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="Two number lines for the steep weight y, with the floor at 0. Momentum measures the slope at 0.2, gets plus 4 and lands at minus 0.68. Nesterov measures at minus 0.52, gets minus 10.4 and lands at minus 0.104."><text class="sk-t sk-c1 sk-b" x="24" y="36" font-size="23" text-anchor="start">momentum</text><path class="sk-l0" d="M39.1 127.4 C150.8 129.8, 260.1 129.6, 589.3 127.4 M39.8 127.9 C231.8 130.7, 424.7 130.7, 590 127.7"/><path class="sk-l3 sk-dash" d="M440.9 79.9 C439.7 89.6, 442 103, 439.6 141.3 M439.8 77 C439.9 100.5, 439 125, 440.4 138.9"/><text class="sk-t sk-c3" x="440" y="68" font-size="20" text-anchor="middle">floor, 0</text><circle class="sk-f0" cx="536" cy="128" r="9"/><path class="sk-l0" d="M537 119.1 C538.7 119.5, 541.6 120.4, 543 121.9 C544.5 123.4, 545.6 126, 545.5 128 C545.4 130.1, 543.6 132.7, 542.3 134.2 C541 135.7, 539.7 136.7, 537.8 137.1 C535.9 137.5, 532.5 137.7, 530.9 136.8 C529.3 136, 528.5 133.8, 528.2 131.9 C527.9 130, 528.3 127.4, 528.9 125.4 C529.5 123.4, 529.9 121, 531.7 120 C533.5 119, 538.2 119.5, 539.7 119.4 C541.2 119.3, 541 119.1, 540.8 119.4 M538.6 120 C540.5 120.6, 542.4 121.8, 543.5 123.1 C544.5 124.5, 545.1 126.3, 544.8 128.1 C544.5 130, 543 132.9, 541.7 134.1 C540.4 135.4, 538.7 135.3, 537.2 135.7 C535.7 136.1, 533.9 137.3, 532.7 136.7 C531.4 136.2, 530.7 134.4, 529.6 132.7 C528.5 130.9, 526.3 128.1, 526.3 126.2 C526.4 124.2, 528.1 122, 530.1 120.8 C532.1 119.7, 537.1 119.3, 538.3 119.3 C539.6 119.2, 537.7 120.6, 537.5 120.4"/><text class="sk-t" x="532" y="164" font-size="20" text-anchor="middle">now, 0.2</text><circle class="sk-f1" cx="113.59999999999997" cy="128" r="10"/><path class="sk-l1" d="M112.9 118 C114.7 117.7, 116.4 119.2, 117.9 120.5 C119.3 121.8, 121.1 123.9, 121.7 126 C122.3 128, 122.2 131.1, 121.5 132.8 C120.7 134.6, 119.2 135.8, 117.3 136.7 C115.4 137.5, 112.3 138.5, 110.3 137.9 C108.3 137.3, 106.2 134.8, 105.3 133.2 C104.4 131.5, 104.4 130.2, 104.8 128 C105.1 125.8, 105.7 121.6, 107.3 120 C108.8 118.3, 112.8 118.4, 114 117.9 C115.1 117.4, 114.4 116.6, 114.3 116.9 M113.6 116.1 C115.3 115.7, 118.1 116.5, 119.4 118.2 C120.8 120, 121.6 124.3, 121.9 126.6 C122.2 128.8, 122.4 129.8, 121.3 131.8 C120.3 133.7, 117.2 137.6, 115.5 138.5 C113.9 139.4, 113 138, 111.5 137.2 C110.1 136.4, 108.2 135.6, 107 133.9 C105.8 132.1, 104.1 128.8, 104.1 126.7 C104.2 124.6, 106 122.6, 107.4 121.2 C108.7 119.7, 111 118.3, 112.2 117.9 C113.5 117.5, 114.6 118.6, 115 118.8"/><text class="sk-t sk-c2" x="526" y="98" font-size="20" text-anchor="middle"></text><text class="sk-t sk-c1" x="133.59999999999997" y="164" font-size="20" text-anchor="middle">lands at −0.68</text><text class="sk-t sk-c2" x="300" y="100" font-size="20" text-anchor="middle">slope now: +4, so go on</text><path class="sk-l1 sk-dash" d="M524.2 136.7 C491.2 132.9, 391.2 114.2, 325.2 114.2 C259.1 114.3, 160.8 133.3, 128 136.9 M523.2 136.2 C490.6 132.5, 392.8 112.8, 326.9 112.7 C261 112.6, 160.6 131.6, 127.6 135.5"/><path class="sk-l1" d="M127.7 136.6 C128.6 134, 130.6 132.4, 135.8 125.3 M127.3 136.1 C129.8 133.7, 131.7 130.7, 135.7 125.8"/><path class="sk-l1" d="M127.3 136.2 C130.1 136.1, 133 137.5, 141 138.8 M127.4 135.8 C131 136.9, 134.3 137, 140.6 138.3"/><path class="sk-l0 sk-dash" d="M19.1 195.8 C132.7 195.7, 243.3 197.3, 579.5 195.8 M20 196.3 C187 199, 354.9 199, 580.4 195.8"/><text class="sk-t sk-c4 sk-b" x="24" y="230" font-size="23" text-anchor="start">Nesterov</text><path class="sk-l0" d="M40.4 321.3 C149.7 325.4, 259.9 323.9, 590 322.8 M40.1 322 C216.4 320.7, 392 320.5, 589.7 321.7"/><path class="sk-l3 sk-dash" d="M439.7 273.6 C440.7 285.1, 440.9 295, 441.4 334.3 M440.7 271.2 C439.5 293.2, 439.9 315.4, 439.7 332.9"/><text class="sk-t sk-c3" x="440" y="262" font-size="20" text-anchor="middle">floor, 0</text><circle class="sk-f0" cx="536" cy="322" r="9"/><path class="sk-l0" d="M536.1 312.3 C537.8 312.3, 539.8 313.5, 541.3 315.1 C542.8 316.6, 545 319.3, 545.2 321.5 C545.3 323.7, 543.2 326.9, 542.1 328.3 C541 329.8, 540.3 329.9, 538.6 330.1 C536.9 330.3, 533.8 330.2, 532.1 329.5 C530.4 328.7, 529 327.4, 528.4 325.8 C527.8 324.1, 528.2 321.4, 528.7 319.5 C529.2 317.6, 530.1 315.7, 531.4 314.4 C532.7 313.2, 535.5 312.3, 536.4 312.2 C537.4 312.2, 537.2 313.7, 537.2 314 M534.1 313 C535.4 312.7, 537.5 314.4, 539.2 315.3 C541 316.2, 543.8 316.7, 544.4 318.6 C545 320.4, 543.5 324.5, 542.9 326.4 C542.4 328.4, 542.8 329.2, 541.2 330 C539.6 330.9, 535.1 331.6, 533.3 331.4 C531.5 331.2, 531.4 330.3, 530.4 328.8 C529.5 327.3, 527.8 324.8, 527.8 322.6 C527.8 320.3, 529.4 316.9, 530.5 315.2 C531.7 313.6, 533.8 312.5, 534.7 312.5 C535.7 312.4, 536 314.5, 536.1 314.8"/><text class="sk-t" x="532" y="358" font-size="20" text-anchor="middle">now, 0.2</text><path class="sk-f2" d="M182.39999999999998 312L198.39999999999998 312Q200.39999999999998 312 200.39999999999998 314L200.39999999999998 330Q200.39999999999998 332 198.39999999999998 332L182.39999999999998 332Q180.39999999999998 332 180.39999999999998 330L180.39999999999998 314Q180.39999999999998 312 182.39999999999998 312Z"/><path class="sk-l2" d="M183.7 311.4 C185.8 310.9, 188.7 310.9, 198.1 312.9 M181.8 311.8 C189.4 311.5, 195.2 311.3, 198.9 312.5 M198.4 312 C197.8 313.8, 198.8 314.6, 200.7 315.5 M198.6 310.1 C197.6 310.3, 202.1 313.6, 201 312.8 M199.6 313.6 C199.6 319.9, 199.4 324.4, 199.9 331.4 M199.8 313.9 C200.5 319.1, 199.6 325.7, 201 329.2 M200.4 330 C199.1 330.8, 198.3 333.9, 198.4 332.9 M200.2 329.5 C200.1 332.6, 200.9 332.9, 200 332.2 M199 332.3 C195.6 332.3, 192.8 333.8, 184.1 330.3 M199.2 332.7 C195.4 332, 191.6 331.6, 181.8 331.2 M182.4 332 C179.8 330.1, 182.1 330.4, 178.9 331.7 M183.4 331.1 C181.2 330.5, 179.6 330.2, 178 330.5 M181.8 331.2 C179.3 325.2, 179 320.3, 180.6 312.4 M181 329.4 C180.1 324.7, 180.6 317, 180.4 313.3 M180.4 314 C181.3 311.7, 179.6 313.8, 181 313.4 M181.5 312.2 C180.3 314.1, 183.5 311.6, 181.7 313.9 M182.4 312 C182.4 312, 182.4 312, 182.4 312 M182.4 312 C182.4 312, 182.4 312, 182.4 312"/><circle class="sk-f4" cx="390.08" cy="322" r="10"/><path class="sk-l4" d="M386.6 312.5 C388.2 311.5, 391.1 311.3, 392.8 311.8 C394.5 312.4, 395.5 313.9, 396.6 315.6 C397.8 317.3, 399.9 320, 399.7 322.2 C399.6 324.5, 397.4 327.8, 395.9 329.3 C394.3 330.9, 392.3 331.3, 390.6 331.7 C388.9 332, 387.1 332.6, 385.6 331.5 C384 330.5, 382.2 327.4, 381.4 325.2 C380.5 323, 379.4 320.6, 380.6 318.3 C381.7 316.1, 386.6 312.7, 388 311.6 C389.5 310.5, 389.8 311.4, 389.5 311.8 M386.1 314.1 C387.7 313.3, 389.9 313.3, 392 313.6 C394.1 313.8, 397.6 313.9, 398.8 315.6 C400.1 317.3, 400 321.3, 399.6 323.8 C399.1 326.2, 397.8 328.7, 396.3 330.3 C394.9 332, 392.6 333.7, 390.8 333.7 C389.1 333.7, 387.6 331.9, 386 330.3 C384.3 328.7, 381.6 326.3, 380.9 324.3 C380.2 322.2, 381.2 319.8, 381.8 317.7 C382.4 315.7, 383.7 312.6, 384.5 311.9 C385.2 311.2, 386.3 313.3, 386.5 313.7"/><text class="sk-t sk-c2" x="190.39999999999998" y="298" font-size="20" text-anchor="middle">measures at −0.52: −10.4</text><text class="sk-t sk-c4" x="336.08" y="358" font-size="20" text-anchor="middle">lands at −0.104</text><path class="sk-l2 sk-thick" d="M205.5 331.4 C239.9 333.5, 273 331.5, 374 332 M206.4 330.3 C244.7 330, 284.2 330.7, 375.4 330.1"/><path class="sk-l2" d="M375.3 330.1 C374.4 331.5, 371.7 332.6, 364.7 336.8 M376.2 329.8 C373 331.2, 370.4 332.9, 364.9 336.6"/><path class="sk-l2" d="M376.4 329.7 C373.4 328.5, 372.2 327.2, 365.2 322.8 M376.4 330.3 C373.3 328.6, 370.4 326.6, 365 323.1"/><text class="sk-t" x="300" y="412" font-size="21" text-anchor="middle">The slope there pushes it back to the floor.</text></svg><figcaption>The second step of the steep weight y, with real numbers. Both start at 0.2. Momentum measures there and lands far beyond the floor. Nesterov measures at −0.52, and the slope there pushes it back.</figcaption></figure>

If the look-ahead point is still on the way down, the slope there agrees, and nothing is lost. If it lies beyond the floor, the slope there has already changed its sign. It pushes back, one step earlier than momentum would.

## Three steps by hand

Rate 0.04 and $$\beta = 0.9$$. The factor $$\eta\beta$$ is 0.036.

| Step | Look-ahead point | Slope there | Momentum | New weights |
|---|---|---|---|---|
| 1 | (10, 1) | (10, 20) | (10, 20) | (9.6, 0.2) |
| 2 | (9.24, −0.52) | (9.24, −10.4) | (18.24, 7.6) | (8.8704, −0.104) |
| 3 | (8.2138, −0.3776) | (8.2138, −7.552) | (24.6298, −0.712) | (7.8852, −0.0755) |

Step 1 has no momentum yet, so nothing is different. In step 2 the look-ahead point for $$y$$ is $$0.2 - 0.036 \times 20 = -0.52$$. That is beyond the floor, and the slope there is −10.4. It cancels most of the old push of 18. So $$y$$ lands at −0.104.

Ordinary momentum would have used the slope +4 at this moment. Its momentum would be $$18 + 4 = 22$$, and $$y$$ would land at $$0.2 - 0.88 = -0.68$$. That is more than 6 times farther out.

## Why it acts as a brake

Let us put the slope of a valley with curvature $$c$$ into the rule. There the slope at a place $$w$$ is $$c\,w$$. So the slope at the look-ahead point is

$$
g_t = c\,(w_t - \eta\beta\, m_{t-1}) = c\,w_t - \eta c\,\beta\, m_{t-1}
$$

Put it into the line for the momentum, and collect the two parts with $$m_{t-1}$$:

$$
m_t = \beta\, m_{t-1} + c\,w_t - \eta c\,\beta\, m_{t-1} = \underbrace{\beta\,(1 - \eta c)}_{\text{the } \beta \text{ that is felt}} m_{t-1} + c\,w_t
$$

Compare this with ordinary momentum, $$m_t = \beta m_{t-1} + c\,w_t$$. It is the same rule, but with a smaller $$\beta$$ where the ground is steep. In our valley with $$\eta = 0.04$$:

- The flat direction has $$c = 1$$. It feels $$0.9 \times 0.96 = 0.864$$, so it keeps almost all of its speed.
- The steep direction has $$c = 20$$. It feels $$0.9 \times 0.2 = 0.18$$, so it is braked hard.

Nobody told the rule which direction is steep. It found out by looking ahead. Sutskever and his co-authors proved this in their Theorem 2.1.

<figure class="fig"><svg viewBox="0 0 720 320" role="img" aria-label="The steep weight y over 30 steps. With ordinary momentum it swings between about plus and minus 0.9. With Nesterov it is almost 0 after a few steps."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="570" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">-1</text><line class="grid" x1="64" y1="210.0" x2="570" y2="210.0"/><text class="t-tick" x="56.0" y="214.0" text-anchor="end">-0.5</text><line class="grid" x1="64" y1="150.0" x2="570" y2="150.0"/><text class="t-tick" x="56.0" y="154.0" text-anchor="end">0</text><line class="grid" x1="64" y1="90.0" x2="570" y2="90.0"/><text class="t-tick" x="56.0" y="94.0" text-anchor="end">0.5</text><line class="grid" x1="64" y1="30.0" x2="570" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">1</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">0</text><text class="t-tick" x="148.3" y="290.0" text-anchor="middle">5</text><text class="t-tick" x="232.7" y="290.0" text-anchor="middle">10</text><text class="t-tick" x="317.0" y="290.0" text-anchor="middle">15</text><text class="t-tick" x="401.3" y="290.0" text-anchor="middle">20</text><text class="t-tick" x="485.7" y="290.0" text-anchor="middle">25</text><text class="t-tick" x="570.0" y="290.0" text-anchor="middle">30</text><line class="axis" x1="64" y1="270" x2="570" y2="270"/><polyline class="l1" points="64.0,30.0 80.9,126.0 97.7,231.6 114.6,261.4 131.5,199.1 148.3,103.7 165.2,55.0 182.1,87.1 198.9,166.3 215.8,224.6 232.7,217.3 249.5,156.9 266.4,97.0 283.3,85.5 300.1,126.7 317.0,182.4 333.9,206.6 350.7,183.1 367.6,135.4 384.5,104.2 401.3,112.7 418.2,150.2 435.1,183.8 451.9,187.0 468.8,160.3 485.7,128.0 502.5,116.6 519.4,133.0 536.3,161.4 553.1,177.8 570.0,170.4"/><g class="mark"><title>momentum, 0: 1</title><circle class="s1 ring" cx="64.0" cy="30.0" r="5"/></g><g class="mark"><title>momentum, 1: 0.2</title><circle class="s1 ring" cx="80.9" cy="126.0" r="5"/></g><g class="mark"><title>momentum, 2: -0.68</title><circle class="s1 ring" cx="97.7" cy="231.6" r="5"/></g><g class="mark"><title>momentum, 3: -0.93</title><circle class="s1 ring" cx="114.6" cy="261.4" r="5"/></g><g class="mark"><title>momentum, 4: -0.41</title><circle class="s1 ring" cx="131.5" cy="199.1" r="5"/></g><g class="mark"><title>momentum, 5: 0.39</title><circle class="s1 ring" cx="148.3" cy="103.7" r="5"/></g><g class="mark"><title>momentum, 6: 0.79</title><circle class="s1 ring" cx="165.2" cy="55.0" r="5"/></g><g class="mark"><title>momentum, 7: 0.52</title><circle class="s1 ring" cx="182.1" cy="87.1" r="5"/></g><g class="mark"><title>momentum, 8: -0.14</title><circle class="s1 ring" cx="198.9" cy="166.3" r="5"/></g><g class="mark"><title>momentum, 9: -0.62</title><circle class="s1 ring" cx="215.8" cy="224.6" r="5"/></g><g class="mark"><title>momentum, 10: -0.56</title><circle class="s1 ring" cx="232.7" cy="217.3" r="5"/></g><g class="mark"><title>momentum, 11: -0.058</title><circle class="s1 ring" cx="249.5" cy="156.9" r="5"/></g><g class="mark"><title>momentum, 12: 0.44</title><circle class="s1 ring" cx="266.4" cy="97.0" r="5"/></g><g class="mark"><title>momentum, 13: 0.54</title><circle class="s1 ring" cx="283.3" cy="85.5" r="5"/></g><g class="mark"><title>momentum, 14: 0.19</title><circle class="s1 ring" cx="300.1" cy="126.7" r="5"/></g><g class="mark"><title>momentum, 15: -0.27</title><circle class="s1 ring" cx="317.0" cy="182.4" r="5"/></g><g class="mark"><title>momentum, 16: -0.47</title><circle class="s1 ring" cx="333.9" cy="206.6" r="5"/></g><g class="mark"><title>momentum, 17: -0.28</title><circle class="s1 ring" cx="350.7" cy="183.1" r="5"/></g><g class="mark"><title>momentum, 18: 0.12</title><circle class="s1 ring" cx="367.6" cy="135.4" r="5"/></g><g class="mark"><title>momentum, 19: 0.38</title><circle class="s1 ring" cx="384.5" cy="104.2" r="5"/></g><g class="mark"><title>momentum, 20: 0.31</title><circle class="s1 ring" cx="401.3" cy="112.7" r="5"/></g><g class="mark"><title>momentum, 21: 0</title><circle class="s1 ring" cx="418.2" cy="150.2" r="5"/></g><g class="mark"><title>momentum, 22: -0.28</title><circle class="s1 ring" cx="435.1" cy="183.8" r="5"/></g><g class="mark"><title>momentum, 23: -0.31</title><circle class="s1 ring" cx="451.9" cy="187.0" r="5"/></g><g class="mark"><title>momentum, 24: -0.086</title><circle class="s1 ring" cx="468.8" cy="160.3" r="5"/></g><g class="mark"><title>momentum, 25: 0.18</title><circle class="s1 ring" cx="485.7" cy="128.0" r="5"/></g><g class="mark"><title>momentum, 26: 0.28</title><circle class="s1 ring" cx="502.5" cy="116.6" r="5"/></g><g class="mark"><title>momentum, 27: 0.14</title><circle class="s1 ring" cx="519.4" cy="133.0" r="5"/></g><g class="mark"><title>momentum, 28: -0.095</title><circle class="s1 ring" cx="536.3" cy="161.4" r="5"/></g><g class="mark"><title>momentum, 29: -0.23</title><circle class="s1 ring" cx="553.1" cy="177.8" r="5"/></g><g class="mark"><title>momentum, 30: -0.17</title><circle class="s1 ring" cx="570.0" cy="170.4" r="5"/></g><polyline class="l4" points="64.0,30.0 80.9,126.0 97.7,162.5 114.6,159.1 131.5,151.2 148.3,148.8 165.2,149.3 182.1,150.0 198.9,150.1 215.8,150.0 232.7,150.0 249.5,150.0 266.4,150.0 283.3,150.0 300.1,150.0 317.0,150.0 333.9,150.0 350.7,150.0 367.6,150.0 384.5,150.0 401.3,150.0 418.2,150.0 435.1,150.0 451.9,150.0 468.8,150.0 485.7,150.0 502.5,150.0 519.4,150.0 536.3,150.0 553.1,150.0 570.0,150.0"/><g class="mark"><title>Nesterov, 0: 1</title><circle class="s4 ring" cx="64.0" cy="30.0" r="5"/></g><g class="mark"><title>Nesterov, 1: 0.2</title><circle class="s4 ring" cx="80.9" cy="126.0" r="5"/></g><g class="mark"><title>Nesterov, 2: -0.1</title><circle class="s4 ring" cx="97.7" cy="162.5" r="5"/></g><g class="mark"><title>Nesterov, 3: -0.076</title><circle class="s4 ring" cx="114.6" cy="159.1" r="5"/></g><g class="mark"><title>Nesterov, 4: -0.01</title><circle class="s4 ring" cx="131.5" cy="151.2" r="5"/></g><g class="mark"><title>Nesterov, 5: 0.0098</title><circle class="s4 ring" cx="148.3" cy="148.8" r="5"/></g><g class="mark"><title>Nesterov, 6: 0.0055</title><circle class="s4 ring" cx="165.2" cy="149.3" r="5"/></g><g class="mark"><title>Nesterov, 7: 0</title><circle class="s4 ring" cx="182.1" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 8: 0</title><circle class="s4 ring" cx="198.9" cy="150.1" r="5"/></g><g class="mark"><title>Nesterov, 9: 0</title><circle class="s4 ring" cx="215.8" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 10: 0</title><circle class="s4 ring" cx="232.7" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 11: 0</title><circle class="s4 ring" cx="249.5" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 12: 0</title><circle class="s4 ring" cx="266.4" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 13: 0</title><circle class="s4 ring" cx="283.3" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 14: 0</title><circle class="s4 ring" cx="300.1" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 15: 0</title><circle class="s4 ring" cx="317.0" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 16: 0</title><circle class="s4 ring" cx="333.9" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 17: 0</title><circle class="s4 ring" cx="350.7" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 18: 0</title><circle class="s4 ring" cx="367.6" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 19: 0</title><circle class="s4 ring" cx="384.5" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 20: 0</title><circle class="s4 ring" cx="401.3" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 21: 0</title><circle class="s4 ring" cx="418.2" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 22: 0</title><circle class="s4 ring" cx="435.1" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 23: 0</title><circle class="s4 ring" cx="451.9" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 24: 0</title><circle class="s4 ring" cx="468.8" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 25: 0</title><circle class="s4 ring" cx="485.7" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 26: 0</title><circle class="s4 ring" cx="502.5" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 27: 0</title><circle class="s4 ring" cx="519.4" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 28: 0</title><circle class="s4 ring" cx="536.3" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 29: 0</title><circle class="s4 ring" cx="553.1" cy="150.0" r="5"/></g><g class="mark"><title>Nesterov, 30: 0</title><circle class="s4 ring" cx="570.0" cy="150.0" r="5"/></g><line class="grid" x1="576.0" y1="150.0" x2="586.0" y2="150.0"/><rect class="s4" x="590.0" y="145.0" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="154.0" text-anchor="start">Nesterov: 0</text><line class="grid" x1="576.0" y1="170.4" x2="586.0" y2="170.4"/><rect class="s1" x="590.0" y="165.4" width="10" height="10" rx="2"/><text class="t-note" x="606.0" y="174.4" text-anchor="start">momentum: -0.17</text><text class="t-tick" x="317.0" y="310.0" text-anchor="middle">step</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">steep weight y</text></svg><figcaption>The steep weight y over the first 30 steps, with the same rate and the same beta. Ordinary momentum swings for a long time. Nesterov is calm after a few steps.</figcaption></figure>

| Same settings, $$\eta = 0.04$$, $$\beta = 0.9$$ | Momentum | Nesterov |
|---|---|---|
| Steps until the loss stays below 0.01 | 82 | **54** |
| How far $$x$$ rolls past the floor | 4.36 | 3.08 |
| Shrink factor per step in the long run, steep | 0.949 | 0.424 |
| Shrink factor per step in the long run, flat | 0.949 | 0.930 |

A shrink factor of 0.424 means that the swings lose more than half of their size for each step, on average over many steps. A single step can still go outward.

Nesterov is better in both directions, but it is not perfect. The ball still rolls 3.08 past the floor in the flat direction, because the brake is weak there. And 54 steps is still far more than the 17 of momentum with $$\beta = 0.5$$. Looking ahead makes a large $$\beta$$ less dangerous. It does not choose $$\beta$$ for you.

> [!PAPER] Sutskever, Martens, Dahl and Hinton (2013), On the importance of initialization and momentum in deep learning · §2.1 · page 3
> [![The passage that compares where classical momentum and Nesterov's method compute the gradient](/img/writings/optimizers/o1-nag.png)](/img/writings/optimizers/o1-nag.png)
>
> **What it says:** the look-ahead "seems to allow NAG to change v in a quicker and more responsive way".
>
> **What it means:**
>
> NAG stands for Nesterov's accelerated gradient, after Yurii Nesterov's paper of 1983. He wrote it in another form, for smooth bowl-shaped losses and exact slopes. [These authors](http://proceedings.mlr.press/v28/sutskever13.html) showed that it is momentum with a look ahead.
>
> He let $$\beta$$ grow by a fixed plan, with a small enough rate. Then the loss above the minimum falls at least like $$1/T^2$$ after $$T$$ steps. For plain descent the promise is $$1/T$$. A fixed $$\beta = 0.9$$, as here, does not have this promise.

## The price: a smaller safe range

The brake has a cost. If $$\eta c$$ is larger than 1, then $$1 - \eta c$$ is negative, and the felt $$\beta$$ turns against you. So Nesterov becomes unstable earlier than momentum.

The limit is a little lower than before:

$$
\eta c < \frac{2 + 2\beta}{1 + 2\beta}
$$

For $$\beta = 0.9$$ and $$c = 20$$ the rate must stay below 0.06786, so 0.067 is safe. For ordinary momentum the limit was 0.19. We measured both limits, and they agree with the formulas. If you turn on Nesterov and the loss explodes, lower the learning rate.

<details><summary>Where this limit comes from</summary>

Write the step rule as $$\eta\, m_{t-1} = w_{t-1} - w_t$$. Then the look-ahead point is $$a_t = w_t + \beta(w_t - w_{t-1})$$, and the new weight is $$w_{t+1} = a_t - \eta\, c\, a_t = (1 - \eta c)\, a_t$$. Put $$a_t$$ in, and you have a rule for two old values: $$w_{t+1} = (1+\beta)(1 - \eta c)\,w_t - \beta(1-\eta c)\,w_{t-1}$$.

At the limit the walk jumps between $$+1$$ and $$-1$$ for ever. With $$w_t = (-1)^t$$ and $$k = 1 - \eta c$$ the rule says $$1 + (1+\beta)k + \beta k = 0$$, so $$k = -1/(1 + 2\beta)$$.

</details>

## How PyTorch does it without moving

There is a practical problem. A training program measures the slope at the weights that it has. To look ahead, it would have to move all weights, measure, and move them back.

There is a neat way around it: **store the look-ahead point itself**. The slope is then measured where the weights really are, and no extra move is needed. [PyTorch's SGD](https://docs.pytorch.org/docs/2.16/generated/torch.optim.SGD.html) does this.

<details><summary>The rule for the look-ahead point</summary>

Call it $$a_t = w_t - \eta\beta\, m_{t-1}$$. The next one is $$a_{t+1} = w_{t+1} - \eta\beta\, m_t$$. Put in $$w_{t+1} = w_t - \eta m_t$$:

$$
a_{t+1} = w_t - \eta\, m_t - \eta\beta\, m_t
$$

We want only $$a$$ on the right side. So replace $$w_t$$ by $$a_t + \eta\beta\, m_{t-1}$$, and use $$m_t - \beta m_{t-1} = g_t$$:

$$
a_{t+1} = a_t - \eta\,\big(m_t - \beta m_{t-1}\big) - \eta\beta\, m_t = a_t - \eta\,\big(g_t + \beta\, m_t\big)
$$

This is the line in PyTorch, where $$m$$ is called the buffer $$b$$. The two forms agree as long as the learning rate and $$\beta$$ stay the same.

</details>

> [!WARNING] Compare the right columns
> The weights that you see in PyTorch are the look-ahead points, and not the last column of our table. After one step PyTorch shows (9.24, −0.52). That is the look-ahead point of our row 2.

```python
x, y, mx, my = 10.0, 1.0, 0.0, 0.0
lr, beta = 0.04, 0.9
for step in range(3):
    gx, gy = x - lr * beta * mx, 20 * (y - lr * beta * my)   # slopes at the look-ahead point
    mx, my = beta * mx + gx, beta * my + gy
    x, y = x - lr * mx, y - lr * my
print(round(x, 4), round(y, 4))                                    # 7.8852 -0.0755
ahead = (x - lr * beta * mx, y - lr * beta * my)
print(round(ahead[0], 4), round(ahead[1], 4))                      # 6.9985 -0.0499
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.04, momentum=0.9, nesterov=True)
for step in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad(); loss.backward(); opt.step()
print(w.data)    # the look-ahead point: 6.9985, -0.0499
```

## On the digits

[![Terminal: three steps with the look-ahead point, the comparison in the valley, the safe range, and the digits](/img/writings/optimizers/o1_nesterov-run.png)](/img/writings/optimizers/o1_nesterov-run.png)

| One pass over the digits, the rate with the lowest loss of 7 | Loss | Wrong on new digits |
|---|---|---|
| momentum 0.9 | 0.133 | 4.7% |
| Nesterov 0.9 | 0.129 | 4.8% |
| momentum 0.99 | 0.166 | 5.7% |
| Nesterov 0.99 | **0.153** | 5.5% |

With $$\beta = 0.9$$ there is no real difference. With 0.99 Nesterov has the lower loss. A look ahead should matter more when the ball is heavy, so this fits. But it is no proof: 3 runs are few, the gap is small, and the best rate for 0.99 is 10 times smaller.

> [!PAPER] Goyal and others (2017), Accurate, Large Minibatch SGD · §5.1 · page 6
> [![The authors use Nesterov momentum but note that standard momentum is equally effective](/img/writings/optimizers/o1-goyal-nag.png)](/img/writings/optimizers/o1-goyal-nag.png)
>
> **What it says:** "We use Nesterov momentum [...] but note that standard momentum [...] is equally effective."
>
> **What it means:**
>
> [The team](https://arxiv.org/abs/1706.02677) that trained an image network in an hour saw the same as we did. With noisy slopes and $$\beta = 0.9$$, the look ahead is often a small matter. Theory about exact slopes does not carry over by itself.

> [!TIP] Try it yourself
> Run the first program for 2 steps. Then replace the line with the slopes by `gx, gy = x, 20 * y`, which is ordinary momentum. Which one is closer to 0 in $$y$$?

<details><summary>The answer</summary>

Nesterov gives $$y = -0.104$$, and ordinary momentum gives $$y = -0.68$$. Now try 100 steps with `beta = 0.99`.

</details>

## Nesterov on one card

| | SGD with Nesterov momentum |
|---|---|
| Stores per weight | 1 number, $$m$$ |
| Extra cost | almost none in the PyTorch form |
| Settings | $$\beta = 0.9$$. Search $$\eta$$ again: a rate that was near the limit for momentum is too large here |
| Good at | a large $$\beta$$: it brakes in steep directions by itself |
| Weak at | small gain with noisy slopes; a smaller safe range for $$\eta$$ |
| Used by | the one-hour ImageNet training of Goyal and others; the idea lives on in [NAdam and Adan](optimizer-adam-repairs.md) |

## The path so far

| Rule | The question | What it changes |
|---|---|---|
| gradient descent | Which way is down? | a step against the slope |
| SGD | Must I see every example first? | the slope comes from a small batch |
| momentum | Can old slopes help? | a shrinking sum of slopes |
| Nesterov | Can I brake earlier? | the slope comes from the look-ahead point |

> [!TAKEAWAYS]
> - Nesterov measures the slope at the place where the old momentum is about to land.
> - In a steep direction this works like a smaller $$\beta$$: $$\beta(1 - \eta c)$$ in place of $$\beta$$.
> - It makes large values of $$\beta$$ calmer, and it lowers the largest safe learning rate.
> - PyTorch stores the look-ahead point as the weight, so it needs no second slope.

## Check yourself

<details><summary>What is the only difference between momentum and Nesterov?</summary>

The place where the slope is measured. Momentum uses the current weights. Nesterov uses the point where the old momentum alone would take them.

</details>

<details><summary>Beta is 0.9, the rate is 0.05 and the curvature is 10. Which beta does this direction feel?</summary>

It feels $$0.9 \times (1 - 0.5) = 0.45$$.

</details>

<details><summary>Why are the two rules the same in the first step?</summary>

The momentum starts at 0. So the look-ahead point is the starting point itself.

</details>

**The next problem.** All rules so far share one learning rate among all weights. But in plain gradient descent on our valley, the flat weight could use a rate near 1, and the steep one must stay below 0.1. Why not give each weight its own? Go on to [AdaGrad](optimizer-adagrad.md).

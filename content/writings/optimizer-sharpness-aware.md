---
title: "Sharpness-Aware Minimization: Look Uphill First"
description: "Two models can have the same training loss and do very differently on new data. SAM looks for places where the whole neighbourhood is low. Its derivation, steps by hand, a run with wrong labels, and the open question of why it works."
date: 2027-01-02
tags: [optimizers, deep-learning, large-batch, training]
series: "Optimizers from the Ground Up"
series_part: 14
motif: waves
accent: "#7c9cff"
---

Every optimizer so far had one goal: a low training loss. But you do not want a low training loss. You want a model that works on data it has never seen.

A large network can learn its training set by heart, even when some of the labels are wrong. Then the training loss is near zero, and the answers on new data are poor. Many settings of the weights reach zero. Which one should the optimizer choose?

> [!TIP] The whole idea in one minute
> Choose a place where the loss is low **and stays low all around**. **SAM**, sharpness-aware minimization, first takes a small step up to the worst point nearby. It measures the slope there, goes back, and steps down with that slope. It costs two gradients for each step.

## The idea: where to put your tent

You look for a place for your tent. One spot is at the bottom of a narrow hole, another in a wide and flat field. Both are low. If you put the tent one metre beside the plan, the hole is a disaster, and the field is fine.

New data moves the loss surface a little. A narrow minimum has no room for this.

<figure class="fig sketch"><svg viewBox="0 0 600 370" role="img" aria-label="A narrow and a wide valley. The solid curve is the loss on the training data. The dashed curve is the loss on new data, moved a little to the side. At the bottom of the narrow valley the new loss is high, at the bottom of the wide valley it is still low."><path class="sk-l1 sk-thick" d="M29.5 89.1 C38.5 92.5, 68.3 95.7, 83.4 110.8 C98.5 126, 110.6 153.3, 120.1 180 C129.5 206.8, 134.1 255.9, 139.9 271.3 C145.8 286.7, 149.3 287.8, 155.4 272.5 C161.5 257.1, 166.7 207.2, 176.4 179.1 C186.1 151, 199.4 118.4, 213.5 103.9 C227.6 89.3, 245 87.4, 261.1 91.7 C277.3 96, 294.1 110.8, 310.6 129.7 C327 148.7, 343 184.2, 359.9 205.3 C376.9 226.5, 395.6 248.4, 412.2 256.7 C428.8 265.1, 443.3 263.9, 459.6 255.4 C475.9 246.9, 493.8 228.4, 509.9 205.9 C526 183.3, 548.6 134.4, 556.3 120.2 M30.9 90.6 C40.3 93.8, 70.4 94.5, 85.2 109.6 C100 124.7, 110.4 154, 119.5 181.1 C128.7 208.1, 133.9 256.4, 140.1 271.8 C146.3 287.1, 151 288.2, 156.8 273 C162.6 257.8, 165.3 209, 174.8 180.6 C184.3 152.3, 199.1 117.6, 213.7 102.8 C228.4 87.9, 246.8 86.5, 262.7 91.3 C278.7 96.1, 293.3 112.5, 309.6 131.3 C325.9 150.2, 343.3 184, 360.5 204.6 C377.7 225.2, 395.8 246.7, 412.6 255 C429.3 263.4, 444.9 263.1, 461.2 254.8 C477.4 246.5, 494.2 227.6, 510 205.1 C525.8 182.7, 548.1 134.3, 555.9 120.2"/><path class="sk-l2 sk-dash" d="M52.6 90.4 C61.9 93.6, 91.9 94.7, 106.8 109.7 C121.6 124.8, 132.5 153.7, 141.7 180.7 C150.9 207.7, 155.9 256.5, 162.1 271.8 C168.2 287.2, 172.7 287.9, 178.5 272.7 C184.4 257.4, 187.7 208.7, 197.2 180.4 C206.8 152.2, 221.3 118, 235.8 103.2 C250.4 88.4, 268.5 86.9, 284.5 91.5 C300.5 96.2, 315.4 112, 331.7 130.9 C348 149.8, 365.2 184.3, 382.3 205.1 C399.4 225.8, 417.6 247, 434.4 255.4 C451.1 263.7, 466.5 263.5, 482.8 255.2 C499 246.9, 516.1 227.9, 532 205.4 C547.9 182.9, 570.2 134.3, 577.9 120.2 M51.8 89.8 C61.1 93.1, 91.6 95.9, 106.5 110.8 C121.3 125.7, 131.6 152.3, 140.9 179.3 C150.2 206.2, 156.2 256.9, 162.3 272.6 C168.4 288.3, 171.7 288.8, 177.7 273.3 C183.6 257.8, 188.2 208, 197.9 179.8 C207.7 151.7, 221.9 119.3, 236.2 104.5 C250.6 89.7, 267.8 86.8, 283.9 91 C300.1 95.3, 316.6 110.9, 333.1 130.3 C349.6 149.6, 366.1 186.2, 383.1 207.1 C400 228, 418.3 247.4, 434.8 255.8 C451.3 264.1, 465.8 265.4, 482.1 257.3 C498.3 249.2, 516.3 230.2, 532.2 207.3 C548.1 184.5, 569.6 134.6, 577.3 120.1"/><circle class="sk-f3" cx="148" cy="274" r="9"/><path class="sk-l3" d="M149 265.1 C150.7 265.5, 153.6 266.4, 155 267.9 C156.5 269.4, 157.6 272, 157.5 274 C157.4 276.1, 155.6 278.7, 154.3 280.2 C153 281.7, 151.7 282.7, 149.8 283.1 C147.9 283.5, 144.5 283.7, 142.9 282.8 C141.3 282, 140.5 279.8, 140.2 277.9 C139.9 276, 140.3 273.4, 140.9 271.4 C141.5 269.4, 141.9 267, 143.7 266 C145.5 265, 150.2 265.5, 151.7 265.4 C153.2 265.3, 153 265.1, 152.8 265.4 M150.6 266 C152.5 266.6, 154.4 267.8, 155.5 269.1 C156.5 270.5, 157.1 272.3, 156.8 274.1 C156.5 276, 155 278.9, 153.7 280.1 C152.4 281.4, 150.7 281.3, 149.2 281.7 C147.7 282.1, 145.9 283.3, 144.7 282.7 C143.4 282.2, 142.7 280.4, 141.6 278.7 C140.5 276.9, 138.3 274.1, 138.3 272.2 C138.4 270.2, 140.1 268, 142.1 266.8 C144.1 265.7, 149.1 265.3, 150.3 265.3 C151.6 265.2, 149.7 266.6, 149.5 266.4"/><circle class="sk-f3" cx="436" cy="260" r="9"/><path class="sk-l3" d="M435.4 251.1 C437 250.8, 438.4 252.1, 439.7 253.3 C441 254.5, 442.7 256.4, 443.2 258.3 C443.8 260.1, 443.7 262.8, 443 264.4 C442.3 266, 441 267, 439.3 267.8 C437.6 268.5, 434.8 269.4, 432.9 268.9 C431.1 268.4, 429.3 266, 428.5 264.6 C427.7 263.1, 427.8 262.1, 428.1 260.1 C428.4 258.1, 429 254.2, 430.3 252.7 C431.7 251.1, 435.3 251.4, 436.4 250.9 C437.5 250.5, 436.8 249.7, 436.7 249.9 M436 249.2 C437.6 248.8, 440 249.4, 441.3 251 C442.5 252.7, 443.1 256.8, 443.4 258.8 C443.7 260.8, 443.9 261.5, 442.9 263.3 C441.9 265.1, 439 268.7, 437.6 269.6 C436.1 270.4, 435.5 268.9, 434.2 268.2 C433 267.5, 431.3 266.9, 430.2 265.3 C429.1 263.8, 427.4 260.8, 427.5 258.9 C427.5 257, 429.2 255.3, 430.4 254 C431.6 252.6, 433.5 251.3, 434.7 251 C435.8 250.6, 437 251.7, 437.4 251.8"/><path class="sk-lbad sk-thick" d="M149.6 262.5 C148 256.5, 149.5 248.3, 147.2 222.3 M149 265 C149.2 255.2, 149.3 245, 147.6 222.3"/><text class="sk-t sk-b" x="20" y="322" font-size="20" text-anchor="start">narrow: a small shift</text><text class="sk-t sk-cbad sk-b" x="20" y="350" font-size="20" text-anchor="start">costs a lot</text><text class="sk-t sk-b" x="340" y="322" font-size="20" text-anchor="start">wide: a small shift</text><text class="sk-t sk-c3 sk-b" x="340" y="350" font-size="20" text-anchor="start">costs almost nothing</text><text class="sk-t sk-c1 sk-b" x="250" y="32" font-size="20" text-anchor="middle">training loss</text><text class="sk-t sk-c2 sk-b" x="440" y="32" font-size="20" text-anchor="middle">loss on new data</text></svg><figcaption>The training loss and the loss on new data are never quite the same. In a wide valley the difference costs less.</figcaption></figure>

> [!DEFINITION] Sharpness
> How much the training loss can rise when the weights move by at most a small distance $$\rho$$. A narrow valley is sharp, a wide one is flat.

## The equation, and where it comes from

SAM changes the goal. In place of the loss at $$w$$, it lowers the **worst loss nearby**:

$$
\min_w\ \max_{\lVert e \rVert \le \rho}\ L(w + e)
$$

- $$e$$ is a small move of the weights. The paper writes $$\epsilon$$ for it.
- $$\rho$$ is the radius: how far around we look. The usual start is 0.05.
- $$\lVert e \rVert$$ is the length of the move, over all weights of the model together.

To find the exact worst point, we would need a search at every step. Two approximations make it cheap.

### First: where is the worst point?

For a small move, the loss changes by about the slope times the move:

$$
L(w + e) \approx L(w) + g \cdot e
$$

We want the $$e$$ of length $$\rho$$ that makes $$g \cdot e$$ largest. A product of two arrows is largest when they point the same way. So $$e$$ points along $$g$$, and has length $$\rho$$:

$$
\hat e = \rho\, \frac{g}{\lVert g \rVert}
$$

It is one step **uphill**.

### Second: which way is down?

Now we lower $$L(w + \hat e)$$. But $$\hat e$$ depends on $$w$$ too. By the chain rule, the exact gradient has two parts. One is the slope at the new point. The other comes from the change of $$\hat e$$ and needs second derivatives. SAM drops it:

$$
w_{t+1} = w_t - \eta\ \nabla L\big(w_t + \hat e_t\big)
$$

So the recipe is four moves. Note that the step starts from the old place, not from the point up the hill.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="One step of SAM as four small pictures: measure the slope here, climb a short way up, measure the slope there, go back and step with the second slope."><path class="sk-f0" d="M22 10L282 10Q294 10 294 22L294 182Q294 194 282 194L22 194Q10 194 10 182L10 22Q10 10 22 10Z"/><path class="sk-l0" d="M20.2 8.9 C75.6 11.7, 126.1 11.5, 280.6 8.9 M21.5 9.9 C112 12.4, 204.3 12.4, 281.9 9.4 M282 10 C289.1 8.6, 293.7 13.7, 294.5 23.7 M282.7 10.6 C292.4 9.5, 294.5 13.7, 294.7 24.2 M294 23.9 C295.3 73.2, 295.9 120.9, 293.6 184 M293.3 22.1 C291.8 65.4, 293.1 107.2, 294.4 182.9 M294 182 C292.6 189.7, 289.1 193.9, 280.7 196.2 M295.3 182.6 C292.9 188.7, 287.5 195, 279.7 191.7 M282.1 193.6 C187.9 196.3, 90.9 194.9, 23.7 195 M281.2 194.8 C219.4 193.1, 155.7 193.5, 22.8 193.8 M22 194 C15.6 195.8, 12 189.5, 8.3 180.6 M23.5 192.3 C14.5 196.1, 9 191.1, 12.3 183.2 M9.6 183.7 C12 127.1, 11.6 77.6, 10.4 23.3 M9.5 180.9 C8.3 122, 8.8 63.9, 10.3 22.6 M10 22 C10.7 15.7, 14.5 8.4, 23.3 8 M10.8 23.6 C11.5 13.3, 14.8 10.8, 23.6 11.7 M22 10 C22 10, 22 10, 22 10 M22 10 C22 10, 22 10, 22 10"/><text class="sk-t sk-c1 sk-b" x="26" y="42" font-size="21" text-anchor="start">1  slope here</text><path class="sk-l0" d="M32.6 78.4 C38.9 86.1, 56.9 111.7, 68.8 124.7 C80.6 137.6, 89.8 148.5, 103.7 156 C117.6 163.5, 135.9 169.8, 152.1 169.8 C168.2 169.8, 186.7 163.4, 200.5 155.9 C214.4 148.5, 223.4 138.5, 235.2 125.3 C247.1 112.2, 265.6 85.1, 271.8 77.2 M31.8 77.8 C38.1 85.6, 56.6 112.9, 68.5 125.7 C80.3 138.5, 88.9 147.1, 102.9 154.5 C116.9 162, 136.2 170.3, 152.3 170.6 C168.4 170.9, 185.7 164.2, 199.7 156.6 C213.6 148.9, 223.8 137.8, 235.9 124.8 C248 111.8, 266.2 86.5, 272.2 78.5"/><circle class="sk-f1" cx="212" cy="138" r="9"/><path class="sk-l1" d="M213 129.1 C214.7 129.5, 217.6 130.4, 219 131.9 C220.5 133.4, 221.6 136, 221.5 138 C221.4 140.1, 219.6 142.7, 218.3 144.2 C217 145.7, 215.7 146.7, 213.8 147.1 C211.9 147.5, 208.5 147.7, 206.9 146.8 C205.3 146, 204.5 143.8, 204.2 141.9 C203.9 140, 204.3 137.4, 204.9 135.4 C205.5 133.4, 205.9 131, 207.7 130 C209.5 129, 214.2 129.5, 215.7 129.4 C217.2 129.3, 217 129.1, 216.8 129.4 M214.6 130 C216.5 130.6, 218.4 131.8, 219.5 133.1 C220.5 134.5, 221.1 136.3, 220.8 138.1 C220.5 140, 219 142.9, 217.7 144.1 C216.4 145.4, 214.7 145.3, 213.2 145.7 C211.7 146.1, 209.9 147.3, 208.7 146.7 C207.4 146.2, 206.7 144.4, 205.6 142.7 C204.5 140.9, 202.3 138.1, 202.3 136.2 C202.4 134.2, 204.1 132, 206.1 130.8 C208.1 129.7, 213.1 129.3, 214.3 129.3 C215.6 129.2, 213.7 130.6, 213.5 130.4"/><path class="sk-l1 sk-thick" d="M172.4 166.6 C188.1 158.2, 205.9 145.6, 251.9 111.1 M174.6 166.6 C189.9 154.4, 207.5 142.3, 253.1 109.6"/><path class="sk-f0" d="M318 10L578 10Q590 10 590 22L590 182Q590 194 578 194L318 194Q306 194 306 182L306 22Q306 10 318 10Z"/><path class="sk-l0" d="M319.3 8.8 C370.4 10.1, 423.6 10.2, 577.4 10.3 M318.8 10.8 C379.8 8.8, 441 8.5, 577.7 10.2 M578 10 C587.1 11, 590.8 14.1, 592 24 M579.7 9.7 C584 11.3, 588.6 12.7, 592.5 21.1 M591.2 21.8 C589 59.4, 588.1 96.4, 591.9 183.9 M591 22.8 C591.7 66.8, 591.5 111.7, 589.3 181.2 M590 182 C587.9 192, 587.7 193.8, 577.2 194.9 M590.7 183 C588.3 190.1, 587.1 196.4, 579.4 194 M576.7 192.9 C508.8 198.1, 444.2 197.4, 319.7 193.1 M578.7 194.8 C478.3 195, 379.8 194.2, 317.5 194.3 M318 194 C309.4 192.5, 307.9 191.7, 304 182.9 M319.7 192.6 C312.2 192.9, 303.7 190.3, 303.8 183.8 M305.9 184 C305.4 121.1, 305.3 61.2, 308 20.9 M306.2 181.2 C306.6 149.1, 306.8 114.6, 306.8 21.7 M306 22 C304 13.5, 310.2 11.2, 317.5 11.2 M304.1 20.8 C306.9 13.6, 309.1 11.3, 318.3 7.7 M318 10 C318 10, 318 10, 318 10 M318 10 C318 10, 318 10, 318 10"/><text class="sk-t sk-c2 sk-b" x="322" y="42" font-size="21" text-anchor="start">2  climb by ρ</text><path class="sk-l0" d="M327.5 78.1 C333.7 86, 352.6 111.3, 364.7 124.1 C376.8 136.9, 386 147.3, 400 154.9 C414 162.6, 432.7 170.2, 448.6 170.2 C464.5 170.2, 481.5 162.4, 495.4 154.9 C509.3 147.4, 520.3 137.9, 532.2 125.1 C544.2 112.3, 561.3 85.9, 567.3 78.2 M328.9 77.4 C335.2 85.4, 352.6 111.7, 364.4 124.8 C376.1 137.9, 385.3 148.1, 399.4 155.8 C413.5 163.5, 432.8 171.3, 449.1 171.2 C465.3 171.1, 483.2 162.8, 496.8 155 C510.4 147.2, 518.9 137.3, 530.6 124.4 C542.4 111.4, 561.2 84.8, 567.4 77.2"/><circle class="sk-f1" cx="508" cy="138" r="9"/><path class="sk-l1" d="M509.6 130.3 C511.5 130.6, 514.2 131.8, 515.3 132.9 C516.4 133.9, 516.4 135, 516.3 136.7 C516.1 138.4, 515.4 141.3, 514.2 142.9 C513.1 144.4, 510.7 145.8, 509.1 146.1 C507.5 146.4, 506.2 145.4, 504.6 144.6 C502.9 143.9, 500 143.4, 499.2 141.7 C498.4 140, 499 136.1, 499.7 134.5 C500.4 132.8, 501.8 132.4, 503.5 131.7 C505.3 131.1, 509.2 130.7, 510.3 130.4 C511.5 130.2, 510.5 130.4, 510.4 130.3 M503.9 131.1 C505.2 130, 507.7 128.4, 509.2 128.9 C510.8 129.3, 511.7 132.2, 513.1 133.8 C514.4 135.4, 517.2 136.8, 517.3 138.5 C517.3 140.3, 514.9 143.3, 513.4 144.5 C511.8 145.6, 509.3 145.1, 507.9 145.5 C506.6 145.9, 506.4 147.4, 505.2 146.9 C504.1 146.3, 501.7 144.4, 501 142.1 C500.4 139.9, 501 135.5, 501.2 133.5 C501.5 131.6, 502.2 131, 502.4 130.5 C502.7 130, 502.2 130.5, 502.8 130.5"/><circle class="sk-f2" cx="546.4" cy="99.1392" r="9"/><path class="sk-l2" d="M544.2 91.5 C545.7 91.3, 548.6 90.7, 550.3 91.5 C552 92.3, 554 94.4, 554.5 96.2 C555 98, 553.8 100.7, 553.2 102.3 C552.7 103.9, 552.5 105, 551.2 105.9 C549.8 106.8, 546.9 107.9, 545.1 107.9 C543.2 107.8, 541.4 107.1, 540.2 105.4 C538.9 103.8, 537.3 100.2, 537.4 98.2 C537.5 96.2, 539.4 94.7, 540.7 93.5 C542 92.4, 544.3 91.9, 545.3 91.3 C546.3 90.8, 546.7 90.3, 546.6 90.2 M548.8 92.3 C549.9 92.7, 551.5 93.2, 552.6 94.9 C553.7 96.6, 555.3 101, 555.3 102.7 C555.3 104.4, 554.1 104.2, 552.7 105.1 C551.3 105.9, 549.3 107.5, 547.1 107.7 C544.8 108, 540.5 107.7, 539.3 106.6 C538 105.4, 539.5 102.8, 539.4 100.8 C539.2 98.8, 537.8 96.6, 538.5 94.7 C539.1 92.9, 541.5 90.2, 543.4 89.5 C545.2 88.9, 548.4 90.7, 549.5 90.9 C550.6 91.1, 550.1 90.4, 550 90.7"/><path class="sk-l2" d="M510.9 121.3 C514.2 118.7, 519.5 108.8, 534.5 94.2 M510.3 123 C518.2 113.2, 524.6 102.7, 533.6 91.4"/><path class="sk-l2" d="M534.3 92.7 C534.4 95, 534.1 96.6, 533.3 105.1 M534.6 91.8 C533.8 96.6, 533.4 101.3, 532.6 104.7"/><path class="sk-l2" d="M533.8 92.3 C531.4 92.9, 528.9 93.4, 521.7 96.2 M534.8 92.3 C529.8 93.7, 525.4 95.5, 522.3 97"/><path class="sk-f0" d="M22 204L282 204Q294 204 294 216L294 376Q294 388 282 388L22 388Q10 388 10 376L10 216Q10 204 22 204Z"/><path class="sk-l0" d="M23.3 203.4 C74.2 201.3, 126 201.2, 281.7 204.9 M21.4 203.8 C122.7 201.6, 222.3 201.3, 282.5 204.5 M282 204 C288 205.8, 292.4 210, 294.3 217.5 M282.2 202.1 C287.9 202.3, 295.7 208.9, 294.6 214.8 M292.9 215.5 C294.2 270.4, 293.8 323.1, 293.3 377.8 M293.2 215.8 C292.5 271.1, 291.4 327.9, 294.8 375 M294 376 C292.7 383.4, 288.5 389.9, 282 388.9 M293.8 375.5 C293.7 385.3, 291.2 388.9, 283.6 388.2 M282.6 388.3 C224.5 389.8, 166.9 391.3, 23.7 386.3 M282.8 388.7 C224.6 390, 166.4 389.6, 21.4 387.2 M22 388 C12.7 386.1, 11.7 383, 8.5 377.7 M23 387.1 C14.2 386.5, 9.2 382.9, 7.6 376.5 M11.7 377.5 C7.1 326.5, 6.6 276.6, 10.2 214 M10.7 375.2 C7.9 316.2, 8.5 253.4, 10 215.1 M10 216 C10.9 207, 12.6 205.8, 20.6 205.4 M11.1 214.2 C9.9 209.5, 16.4 203.6, 21.3 205.9 M22 204 C22 204, 22 204, 22 204 M22 204 C22 204, 22 204, 22 204"/><text class="sk-t sk-c2 sk-b" x="26" y="236" font-size="21" text-anchor="start">3  slope up there</text><path class="sk-l0" d="M31.9 272.1 C37.9 280.1, 55.3 306.9, 67.2 319.8 C79.1 332.8, 89.1 342.5, 103.1 349.9 C117.2 357.3, 135.5 364.7, 151.6 364.4 C167.7 364.2, 185.7 356, 199.7 348.4 C213.8 340.9, 223.7 332, 235.7 319.1 C247.7 306.2, 265.6 279, 271.7 271.1 M30.7 271.4 C37 279.1, 56.5 305.8, 68.9 318.6 C81.3 331.5, 91.1 341.1, 104.9 348.4 C118.7 355.8, 135.5 362.7, 151.6 362.7 C167.6 362.6, 187.1 355.6, 201.3 348.3 C215.5 340.9, 224.8 331, 236.6 318.4 C248.4 305.8, 266.2 280.3, 272 272.4"/><circle class="sk-f1" cx="212" cy="332" r="9"/><path class="sk-l1" d="M214.3 323 C215.8 323.6, 217.5 326.6, 218.3 328.4 C219.2 330.3, 219.8 332.3, 219.6 334.1 C219.4 335.9, 218.3 337.9, 217 339.1 C215.8 340.2, 214.2 340.8, 212.3 341 C210.4 341.1, 207.2 341.2, 205.7 339.8 C204.3 338.5, 203.7 334.9, 203.5 332.9 C203.3 330.9, 203.8 329.6, 204.7 327.9 C205.6 326.3, 207 323.7, 208.9 322.9 C210.7 322.1, 214.7 323, 215.9 323.1 C217.1 323.2, 216 323, 216 323.4 M214.9 322.6 C216.7 322.9, 220.7 325, 221.5 327 C222.3 329, 220.6 332.6, 219.8 334.6 C219 336.6, 218.7 338, 217 339.1 C215.2 340.2, 211.2 341.3, 209.3 341.2 C207.5 341.1, 206.6 340.1, 205.8 338.5 C205.1 336.8, 204.6 333.7, 204.8 331.5 C204.9 329.2, 206.1 326.5, 206.8 325.1 C207.4 323.8, 207.3 323.6, 208.8 323.3 C210.2 322.9, 214 322.7, 215.5 322.9 C216.9 323.1, 217.5 324.3, 217.6 324.4"/><circle class="sk-f2" cx="250.39999999999998" cy="293.1392" r="9"/><path class="sk-l2" d="M251.1 283.7 C252.7 283.7, 254.7 285.3, 255.9 286.6 C257.1 287.8, 258.2 289.2, 258.3 291.3 C258.4 293.3, 257.4 297.1, 256.4 298.7 C255.4 300.4, 254 300.8, 252.3 301.2 C250.5 301.7, 247.7 302.1, 246 301.4 C244.2 300.7, 242.5 298.7, 241.8 297 C241.1 295.4, 241.3 293.4, 241.9 291.7 C242.6 289.9, 244.1 287.9, 245.7 286.5 C247.3 285.2, 250.5 283.7, 251.4 283.5 C252.3 283.3, 251 284.8, 251.1 285.1 M254.2 283.7 C255.7 284.1, 257.6 285.3, 258.1 287.1 C258.6 288.9, 257.5 292.1, 257.3 294.5 C257.1 296.8, 257.9 299.9, 256.9 301.1 C256 302.2, 253.4 301.7, 251.5 301.4 C249.6 301.2, 246.9 300.9, 245.5 299.5 C244.2 298.2, 243.8 294.9, 243.3 293.4 C242.8 291.8, 241.9 291.4, 242.6 290 C243.2 288.6, 245.5 286.1, 247.3 285 C249.1 283.9, 252.7 283.3, 253.6 283.2 C254.5 283.1, 253.1 284, 252.7 284.4"/><path class="sk-l2 sk-thick" d="M227.3 327.3 C235.4 314.5, 249.2 301.2, 281 258.6 M227.2 329 C241.7 310.4, 256.5 291.5, 280.7 259.7"/><path class="sk-f0" d="M318 204L578 204Q590 204 590 216L590 376Q590 388 578 388L318 388Q306 388 306 376L306 216Q306 204 318 204Z"/><path class="sk-l0" d="M317.8 202.4 C370.6 201.1, 421.3 202.4, 579.5 204.9 M317.2 204.1 C393.8 204.8, 469.4 203.9, 578.6 203.4 M578 204 C584.3 203.3, 589.7 209.4, 587.9 214.6 M578.3 205.3 C586 205.8, 588.1 209, 587.8 216 M590.5 214 C590.6 276.1, 589.4 340.4, 590 377.7 M589.8 216.7 C588.5 264.7, 588.3 314.8, 590.6 376.7 M590 376 C590 384.1, 586.7 387.6, 578.7 389.5 M589.1 378.1 C591.4 383.3, 587.9 389.3, 580.4 389.8 M579.4 388.2 C490.2 388.5, 400.9 386.5, 319.7 388.3 M578.1 388.6 C474.7 385.5, 372.1 386.8, 318.8 387.7 M318 388 C311.4 389.6, 307.6 383.6, 307.4 375.2 M316 387.4 C312.3 387.6, 304.8 381.8, 305.6 374.8 M307.1 374.6 C306.2 324.8, 307.4 274.3, 308.1 216.5 M305.9 376.2 C307.4 323.8, 306.5 271, 306.1 215.1 M306 216 C304.5 209.8, 309.3 204.9, 316.6 206.1 M304.9 215 C305.2 208.6, 309 201.7, 319.5 204.6 M318 204 C318 204, 318 204, 318 204 M318 204 C318 204, 318 204, 318 204"/><text class="sk-t sk-c3 sk-b" x="322" y="236" font-size="21" text-anchor="start">4  go back, then step</text><path class="sk-l0" d="M327.9 271.3 C334.1 279.2, 352.4 305.1, 364.5 318.1 C376.7 331.2, 386.9 342, 400.9 349.5 C414.8 357.1, 432.4 363.5, 448.2 363.5 C464 363.5, 481.8 356.9, 495.7 349.4 C509.6 341.9, 519.6 331.3, 531.6 318.3 C543.5 305.3, 561.5 279, 567.5 271.4 M326.7 273 C332.9 281, 351.7 306, 364.1 318.9 C376.4 331.9, 386.7 343.2, 400.8 350.7 C414.8 358.2, 432.4 364.3, 448.5 364.1 C464.6 364, 483.3 357.1, 497.3 349.8 C511.3 342.4, 520.7 332.9, 532.4 320 C544.1 307.2, 561.5 280.8, 567.7 272.9"/><circle class="sk-f1" cx="508" cy="332" r="9"/><path class="sk-l1" d="M509.3 323.8 C511.1 323.8, 512.5 325.3, 513.7 326.5 C515 327.7, 516.4 329.4, 516.8 331.1 C517.2 332.7, 517 334.6, 516.1 336.3 C515.2 338, 513.2 340.6, 511.4 341.3 C509.6 341.9, 507 341.2, 505.3 340.2 C503.5 339.3, 501.4 337.3, 500.6 335.6 C499.9 333.8, 500.1 331.4, 500.6 329.6 C501 327.8, 501.9 325.9, 503.2 324.9 C504.6 323.9, 507.5 323.9, 508.7 323.7 C509.9 323.4, 510.3 323.3, 510.5 323.3 M504.9 322.6 C506.6 321.9, 508.3 323, 510.1 323.9 C511.8 324.9, 514.5 326.8, 515.5 328.6 C516.4 330.4, 516.1 332.8, 515.8 334.7 C515.5 336.6, 514.7 338.9, 513.7 340 C512.6 341.1, 511.1 342, 509.4 341.5 C507.8 341, 505.5 338.3, 503.7 337.2 C501.9 336.1, 499.1 336.2, 498.5 334.9 C497.9 333.5, 498.7 330.8, 500 329.2 C501.3 327.6, 505.3 326, 506.5 325.4 C507.6 324.8, 506.9 325.5, 506.8 325.6"/><circle class="sk-f3" cx="443.2" cy="354.8528" r="9"/><path class="sk-l3" d="M440.7 347 C442.3 346.4, 445.8 346.5, 447.6 347.1 C449.4 347.6, 450.8 348.5, 451.5 350.2 C452.2 351.9, 452.3 355.2, 451.7 357.3 C451.1 359.3, 449.4 361.6, 447.9 362.5 C446.4 363.4, 444.5 363, 442.6 362.7 C440.7 362.4, 437.7 362.2, 436.4 360.9 C435.2 359.6, 435.2 356.8, 435.4 355.1 C435.5 353.4, 435.9 352.3, 437.3 350.9 C438.8 349.4, 442.8 347, 443.8 346.4 C444.9 345.9, 443.8 347.5, 443.7 347.5 M437.7 346.6 C439.5 345.5, 444.2 346, 446 346.7 C447.9 347.3, 447.7 349.1, 448.6 350.4 C449.6 351.7, 451.5 352.8, 451.5 354.5 C451.6 356.2, 450.4 359.4, 448.9 360.8 C447.5 362.3, 444.5 362.7, 443 363.1 C441.5 363.5, 441.3 364.3, 440 363.5 C438.8 362.7, 436.2 360.6, 435.5 358.4 C434.9 356.2, 435.6 351.9, 436.1 350.3 C436.5 348.7, 437.7 349, 438.1 348.7 C438.6 348.4, 438.3 348.7, 438.7 348.6"/><path class="sk-l3 sk-thick" d="M495.1 330.8 C487.5 335, 481.4 340.1, 455.6 346.3 M496.5 332.1 C481.2 338.4, 467.1 344.7, 457.6 348.2"/><path class="sk-l3" d="M456.4 348.2 C459.2 345.2, 459.8 344.3, 465.1 338 M457.5 348 C460.1 343.7, 463.3 339.7, 465.5 337.6"/><path class="sk-l3" d="M457.5 347.8 C459.3 349, 462.2 349.5, 470.4 349.9 M456.9 347.7 C460.3 348.1, 463 348.4, 469.7 350.1"/></svg><figcaption>One step of SAM. Only the slope from up the hill is used for the step.</figcaption></figure>

### What it really lowers

Put $$\hat e$$ into the first approximation:

$$
L(w + \hat e) \approx L(w) + \rho\, \frac{g \cdot g}{\lVert g \rVert} = L(w) + \rho\, \lVert g \rVert
$$

So, for small $$\rho$$, SAM lowers the loss **plus ρ times the length of the gradient**. It likes places that are low and where the ground is level all around.

## Three steps by hand

Our valley from $$(10, 1)$$, with $$\eta = 0.05$$ and $$\rho = 0.5$$. In step 1 the gradient is $$(10, 20)$$ with length 22.36. So $$\hat e = 0.5 \times (10, 20) / 22.36 = (0.224, 0.447)$$.

| Step | Slope here | Look at | Slope there | New place | Loss |
|---|---|---|---|---|---|
| 1 | (10, 20) | (10.224, 1.447) | (10.224, 28.944) | (9.489, −0.447) | 47.02 |
| 2 | (9.489, −8.944) | (9.853, −0.790) | (9.853, −15.803) | (8.996, 0.343) | 41.64 |
| 3 | (8.996, 6.859) | (9.394, 0.646) | (9.394, 12.922) | (8.526, −0.303) | 37.27 |

Here SAM is no help. Plain gradient descent with the same rate would reach $$y = 0$$ in one step. SAM sees a steeper slope up the wall and goes too far. This valley has only one lowest point, so there is nothing to choose.

### A valley where there is a choice

Take $$L = (1 + y^2)\,x^2/2$$. Every place with $$x = 0$$ has loss 0. But the walls are steep where $$y$$ is large: the curvature across the floor is $$1 + y^2$$.

Start at $$(1, 2)$$ with $$\eta = 0.1$$. A plain step goes down to the floor and stops at $$y = 1.73$$, with curvature 4.00. There the slope is zero.

SAM with $$\rho = 0.5$$ also reaches the floor. But it looks up the wall, and on the wall the slope points a little toward the wide end. After 50 steps it is at $$y = 0.33$$, after 200 steps at 0.00, where the curvature is 1.00. **The loss is the same, but the place is four times flatter.**

<figure class="scene3d"><div class="scene3d-box" data-scene="opt_o3_floor"></div><figcaption>A valley with a level floor, narrow at one end and wide at the other. The plain step stops where it first touches the floor. SAM slides to the wide end.</figcaption></figure>

## In code

```python
def sam_step(w, loss_fn, lr, rho=0.05):
    g = grad(loss_fn, w)                      # slope here
    e = rho * g / (g.norm() + 1e-12)          # a short way up
    g_up = grad(loss_fn, w + e)               # slope there
    return w - lr * g_up                      # step from the old place
```

Use one length for the whole model, not one for each layer. In place of the last line you can give `g_up` to any optimizer, such as momentum or AdamW. SAM is a **wrapper**, not a full optimizer. PyTorch has none built in. Our base step is the same as `torch.optim.SGD` with momentum to 16 digits, and with $$\rho = 0$$ our SAM is exactly that.

## A real run: digits with wrong labels

We took only 4,000 digits for training and trained a network with three layers. In a second round we gave 40% of them a wrong label. The test digits are always correct. SAM needs two gradients for each step, so it got **half of the passes**: 50 against 100.

Then we asked a harder question. Everyone may choose the best length of training, and SAM its radius, on digits kept apart. This "stopping early" is the simplest protection against learning by heart.

| Test accuracy, five random starts | Correct labels | 40% wrong labels |
|---|---|---|
| Plain momentum, 100 passes | 94.2% | 67.3% |
| SAM, 50 passes | 94.9% | 72.7% |
| Plain momentum, best length | 94.2% | 90.0% |
| SAM, best length | 94.9% | 91.2% |

<figure class="fig"><svg viewBox="0 0 720 334" role="img" aria-label="Test accuracy on digits. correct labels: plain, full length 94.2%, SAM, full length 94.9%, plain, best length 94.2%, SAM, best length 94.9%. 40% of the labels are wrong: plain, full length 67.3%, SAM, full length 72.7%, plain, best length 90.0%, SAM, best length 91.2%."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="190.0" y1="20" x2="190.0" y2="300"/><text class="t-tick" x="190.0" y="316.0" text-anchor="middle">65</text><line class="grid" x1="252.9" y1="20" x2="252.9" y2="300"/><text class="t-tick" x="252.9" y="316.0" text-anchor="middle">70</text><line class="grid" x1="315.7" y1="20" x2="315.7" y2="300"/><text class="t-tick" x="315.7" y="316.0" text-anchor="middle">75</text><line class="grid" x1="378.6" y1="20" x2="378.6" y2="300"/><text class="t-tick" x="378.6" y="316.0" text-anchor="middle">80</text><line class="grid" x1="441.4" y1="20" x2="441.4" y2="300"/><text class="t-tick" x="441.4" y="316.0" text-anchor="middle">85</text><line class="grid" x1="504.3" y1="20" x2="504.3" y2="300"/><text class="t-tick" x="504.3" y="316.0" text-anchor="middle">90</text><line class="grid" x1="567.1" y1="20" x2="567.1" y2="300"/><text class="t-tick" x="567.1" y="316.0" text-anchor="middle">95</text><line class="grid" x1="630.0" y1="20" x2="630.0" y2="300"/><text class="t-tick" x="630.0" y="316.0" text-anchor="middle">100</text><text class="t-title" x="12.0" y="34.0" text-anchor="start">correct labels</text><text class="t-note" x="178.0" y="62.0" text-anchor="end">plain, full length</text><line class="l2" x1="554.2" y1="58" x2="557.8" y2="58"/><g class="mark"><title>plain, full length: 94.2, from 94.0 to 94.3</title><circle class="s2 ring" cx="557.0" cy="58" r="6"/></g><text class="t-note" x="644.0" y="62.0" text-anchor="start">94.2</text><text class="t-note" x="178.0" y="89.0" text-anchor="end">SAM, full length</text><line class="l3" x1="564.0" y1="85" x2="567.5" y2="85"/><g class="mark"><title>SAM, full length: 94.9, from 94.7 to 95.0</title><circle class="s3 ring" cx="565.6" cy="85" r="6"/></g><text class="t-note" x="644.0" y="89.0" text-anchor="start">94.9</text><text class="t-note" x="178.0" y="116.0" text-anchor="end">plain, best length</text><line class="l1" x1="554.2" y1="112" x2="557.8" y2="112"/><g class="mark"><title>plain, best length: 94.2, from 94.0 to 94.3</title><circle class="s1 ring" cx="557.0" cy="112" r="6"/></g><text class="t-note" x="644.0" y="116.0" text-anchor="start">94.2</text><text class="t-note" x="178.0" y="143.0" text-anchor="end">SAM, best length</text><line class="l4" x1="564.0" y1="139" x2="567.5" y2="139"/><g class="mark"><title>SAM, best length: 94.9, from 94.7 to 95.0</title><circle class="s4 ring" cx="565.6" cy="139" r="6"/></g><text class="t-note" x="644.0" y="143.0" text-anchor="start">94.9</text><text class="t-title" x="12.0" y="176.0" text-anchor="start">40% of the labels are wrong</text><text class="t-note" x="178.0" y="204.0" text-anchor="end">plain, full length</text><line class="l2" x1="213.5" y1="200" x2="225.1" y2="200"/><g class="mark"><title>plain, full length: 67.3, from 66.9 to 67.8</title><circle class="s2 ring" cx="219.5" cy="200" r="6"/></g><text class="t-note" x="644.0" y="204.0" text-anchor="start">67.3</text><text class="t-note" x="178.0" y="231.0" text-anchor="end">SAM, full length</text><line class="l3" x1="284.8" y1="227" x2="290.9" y2="227"/><g class="mark"><title>SAM, full length: 72.7, from 72.5 to 73.0</title><circle class="s3 ring" cx="287.4" cy="227" r="6"/></g><text class="t-note" x="644.0" y="231.0" text-anchor="start">72.7</text><text class="t-note" x="178.0" y="258.0" text-anchor="end">plain, best length</text><line class="l1" x1="499.3" y1="254" x2="507.4" y2="254"/><g class="mark"><title>plain, best length: 90.0, from 89.6 to 90.2</title><circle class="s1 ring" cx="503.8" cy="254" r="6"/></g><text class="t-note" x="644.0" y="258.0" text-anchor="start">90.0</text><text class="t-note" x="178.0" y="285.0" text-anchor="end">SAM, best length</text><line class="l4" x1="517.1" y1="281" x2="521.1" y2="281"/><g class="mark"><title>SAM, best length: 91.2, from 91.0 to 91.3</title><circle class="s4 ring" cx="519.0" cy="281" r="6"/></g><text class="t-note" x="644.0" y="285.0" text-anchor="start">91.2</text><text class="t-tick" x="410.0" y="332.0" text-anchor="middle">test accuracy in %, five seeds</text></svg><figcaption>With wrong labels, SAM helps a little, and stopping early helps far more. Both together are best.</figcaption></figure>

With correct labels, SAM gains 0.7 points. With wrong labels and full length, the plain network repeats every wrong label, and SAM repeats 97.5% of the training labels. So SAM also learns them by heart, only more slowly.

Stopping early is the big win: after 4 passes, plain momentum gets 90.0%. SAM with its best length adds 1.2 points more.

![A terminal window with the steps on two valleys and the accuracy of each method on digits](/img/writings/optimizers/o3_sharp-run.png)

*The output of our script `o3_sharp.py`.*

We also measured how much the training loss rises after one uphill step of length 0.1. With wrong labels, the plain network at full length rises the **least**, 0.0002 against 0.0083 for SAM. Yet it is the worst on new data. It has made its answers so sure that the loss is near zero all around. So this simple measure of sharpness does not predict the result here.

**What this does not show.** This is a small network on easy pictures, with one pattern of wrong labels. We tuned only the radius and the length.

## What the paper claims

![Error reduction by SAM on several data sets, next to a sharp minimum of SGD and a wide minimum of SAM](/img/writings/optimizers/o3-sam-figure.png)

*From [Sharpness-Aware Minimization for Efficiently Improving Generalization](https://arxiv.org/abs/2010.01412), Foret, Kleiner, Mobahi and Neyshabur.*

These are the numbers of the authors. They gave the plain method twice as many passes over the data, which is fair.

- A wide ResNet on CIFAR-100: the error fell from 18.8% to 16.5%.
- CIFAR-10 with 40% wrong labels: accuracy rose from 68.8% to 93.4%.

Vision transformers gain as well. [Chen, Hsieh and Gong](https://arxiv.org/abs/2106.01548) report 79.9% in place of 74.6% for a ViT-B/16 on ImageNet, without extra data.

## Does a wide valley really explain it?

The picture with the tent is helpful, but it is not proven. There are two problems.

**You can change the sharpness and keep the model.** Take a network with two layers and ReLU between them. Multiply the first layer by 10 and divide the second by 10. Every output stays the same, so new data gets the same answers.

But the loss is now much sharper along some weights. [Dinh and others](https://arxiv.org/abs/1703.04933) showed this in 2017. A version named [ASAM](https://arxiv.org/abs/2102.11600) measures the radius in proportion to each weight to avoid the problem.

**Flat is not always good.**

![The abstract of a paper that finds cases where flatness does not explain good results on new data](/img/writings/optimizers/o3-sam-doubt.png)

*From [Sharpness Minimization Algorithms Do Not Only Minimize Sharpness To Achieve Better Generalization](https://arxiv.org/abs/2307.11007), Wen, Li and Ma, 2023.*

For small networks they found very flat solutions that do badly on new data. In some of these cases SAM still did well. So SAM can help, but "because it is flat" is not the full reason.

## SAM at a glance

| | |
|---|---|
| Stores per weight | that of the base optimizer, and a copy of the move $$\hat e$$ during the step |
| Extra cost | a second gradient at each step, so about twice the time |
| Settings | $$\rho$$ = 0.05 to start; try 0.01 to 0.5; the other settings stay |
| Good at | small data, wrong labels, vision transformers trained from the start |
| Weak at | training with one pass over huge data, where there is little to learn by heart; double cost |
| Used by | research on vision models, such as the ViT study above |

Use it when the training score is much better than the score on new data, and when you can pay double. First compare it with simpler help, such as stopping early.

> [!TAKEAWAYS]
> - The same training loss can hide very different results on new data.
> - SAM lowers the worst loss within a distance $$\rho$$, not the loss at one point.
> - One step: slope here, a short way up, slope there, go back, step down.
> - For small $$\rho$$ it lowers the loss plus $$\rho$$ times the length of the gradient.
> - It often helps, but flatness alone does not explain why.

## Check yourself

<details>
<summary>The gradient is (3, 4) and ρ is 0.1. Where does SAM measure its second slope?</summary>

The length is 5, so $$\hat e = 0.1 \times (3, 4)/5 = (0.06, 0.08)$$. It measures at $$w + (0.06, 0.08)$$.

</details>

<details>
<summary>Why must a fair test give the plain method twice as many steps?</summary>

SAM uses two gradients for each step. With equal steps it would get twice the computing time.

</details>

<details>
<summary>Why does a plain step stop at the narrow end of the level floor?</summary>

The loss on the floor is 0, and the slope is zero there. The plain step sees only the point where it stands.

</details>

<details>
<summary>Name one reason to doubt that flatness is the full answer.</summary>

You can rescale two layers so that the loss gets sharper and every output stays the same.

</details>

## The whole path

This is the last page of the section. Every optimizer on the path repaired one failure of an earlier one:

1. [Gradient descent](optimizer-what-it-does.md) takes one step down the slope. In a narrow valley it zigzags.
2. [Momentum](optimizer-momentum.md) averages the slopes, so the zigzag cancels. But all weights still share one rate.
3. [Adam](optimizer-adam.md) gives every weight its own step, and [AdamW](optimizer-adamw.md) repairs its weight decay.
4. [LARS and LAMB](optimizer-lars-and-lamb.md) fit the step to each layer, for very large batches.
5. [Adafactor and 8-bit Adam](optimizer-adafactor-and-8-bit-adam.md) store less.
6. [Lion](optimizer-lion.md) keeps only the sign, and [Sophia](optimizer-sophia.md) adds a cheap look at the curvature.
7. SAM asks a new question: not how to get down, but where to end.

All of these treat a layer as a list of separate weights. [Muon](/papers/deepseek-v4/part-7-the-muon-optimizer) treats it as a matrix, and that page explains how. To see a race between AdamW and other ideas on one machine, with every failed try, read [Racing AdamW on a laptop](racing-adamw-on-a-laptop.md).

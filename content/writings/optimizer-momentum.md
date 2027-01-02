---
title: "Momentum: Steps That Remember"
description: "SGD jumps from wall to wall in a narrow valley. Momentum adds up the last slopes, so jumps cancel and steady progress grows. Derived from a ball with friction."
date: 2027-01-02
tags: [optimizers, gradient-descent, learning-rate, training]
series: "Optimizers from the Ground Up"
series_part: 3
motif: waves
accent: "#7c9cff"
---

Push a full shopping trolley. Each push is small. But you push the same way again and again, and the small pushes add up to a good speed. If you push forward, then backward, then forward, the trolley hardly moves.

Plain SGD never uses this. It takes each step as if it were the first one. **Momentum** is the idea to let the pushes add up.

<figure class="fig sketch"><svg viewBox="0 0 600 360" role="img" aria-label="Left: pushes that all point right, and the sum is one long arrow. Right: pushes that point right and left in turn, and the sum is a short arrow."><path class="sk-l0 sk-dash" d="M298.3 18.9 C302 76.1, 300.6 131.9, 298.7 298.9 M299.5 19.9 C300.4 117.6, 301.6 215.5, 299.9 299.4"/><text class="sk-t sk-c3 sk-b" x="150" y="40" font-size="23" text-anchor="middle">same direction</text><text class="sk-t sk-cbad sk-b" x="450" y="40" font-size="23" text-anchor="middle">back and forth</text><path class="sk-l2 sk-thick" d="M110.9 81.9 C124.6 78.6, 142.1 79.6, 185.6 81.3 M109.8 79 C138.7 79, 166 80.6, 186.4 78.9"/><path class="sk-l2" d="M185.9 80.3 C184.2 80.7, 181.2 82.8, 175.2 86.5 M186.1 80.1 C181.6 82.4, 177.6 85.3, 175.2 87"/><path class="sk-l2" d="M185.4 79.9 C183.3 79.2, 181.7 77.5, 174.1 74 M186.2 79.9 C183.4 78.2, 181.2 76.9, 174.5 73.5"/><path class="sk-l2 sk-thick" d="M413.6 78.5 C427.7 80.6, 444.4 80.8, 487.2 80.3 M413 81 C430.8 80.3, 448.7 80, 487.6 80.3"/><path class="sk-l2" d="M488.1 80.6 C485 81.3, 483.2 83.1, 477 86.2 M487.7 80.1 C485.3 82, 482.3 83.4, 476.9 86.7"/><path class="sk-l2" d="M487.7 80.2 C485.7 78.4, 483.9 78, 477.5 73.7 M487.8 79.8 C484.8 78.3, 481.5 75.9, 477 73.2"/><path class="sk-l2 sk-thick" d="M107.8 111.4 C126.9 110.3, 138.4 114.1, 184.8 111.4 M109.9 112.8 C131.8 113.4, 155.7 113.4, 187 111.5"/><path class="sk-l2" d="M186.3 111.4 C183.4 113.8, 181.4 113.8, 174.9 119.4 M186.1 112 C182.7 114.3, 178.6 116.2, 174.6 118.4"/><path class="sk-l2" d="M185.9 112.6 C184.1 110.9, 182 108.7, 175.4 105.4 M186.2 111.7 C182.2 109.7, 178.6 107.8, 174.7 104.9"/><path class="sk-l2 sk-thick" d="M486.4 112.4 C471.2 111.2, 455.9 109.9, 410.4 110.5 M489.1 112.5 C459.8 111.2, 432.2 111.5, 412.1 112.9"/><path class="sk-l2" d="M412.6 111.7 C414.3 110.2, 416.4 108.8, 423 105.7 M411.7 111.9 C416.6 109.2, 420.7 106.5, 423.4 105.5"/><path class="sk-l2" d="M412.1 111.3 C415 112.6, 417 114.4, 423.5 118.5 M411.9 111.6 C414.4 113.2, 416.4 115, 423.5 118.8"/><path class="sk-l2 sk-thick" d="M109.1 145.4 C124.8 146.3, 139.1 144.3, 183.9 146 M110 144.3 C127 143.6, 145.3 144.2, 185.3 144.1"/><path class="sk-l2" d="M185.2 144.1 C184.3 145.5, 181.7 146.6, 174.6 150.8 M186.1 143.8 C182.9 145.2, 180.4 146.9, 174.8 150.6"/><path class="sk-l2" d="M186.3 143.7 C183.3 142.5, 182.2 141.2, 175.1 136.8 M186.3 144.3 C183.3 142.6, 180.3 140.6, 175 137.1"/><path class="sk-l2 sk-thick" d="M411.7 142 C427.9 142, 441.4 143.6, 489.9 145.1 M411 144.1 C434.2 144.9, 456.2 143.6, 488.7 143.2"/><path class="sk-l2" d="M487.4 144.4 C485.1 146.1, 483.7 146.9, 476.5 150.5 M487.8 143.7 C484.3 146.2, 480.7 148.5, 476.5 150.3"/><path class="sk-l2" d="M488.6 144 C485.8 143, 484.4 141.5, 476.9 138 M487.9 144.2 C484.7 142, 480.6 139.6, 476.7 137.6"/><path class="sk-l2 sk-thick" d="M110.3 175 C127.1 176, 139.8 176.8, 187.5 176.2 M110.1 175.9 C137.5 175.9, 163.2 175.1, 185.9 176.6"/><path class="sk-l2" d="M185.7 175.2 C183.5 177.1, 181.9 179.1, 174.3 182.2 M186.2 175.7 C181.7 178.5, 177.7 181.2, 175 182.8"/><path class="sk-l2" d="M185.2 176.4 C184.2 174.2, 180.9 174, 174.8 169.7 M186.3 176.2 C181.3 173.2, 176.9 170.5, 175.2 169.3"/><path class="sk-l2 sk-thick" d="M488.9 175.9 C471.4 177.8, 457.3 177.9, 413.1 175.3 M487.1 175.6 C472.2 176.1, 455.2 175.5, 411.1 175.8"/><path class="sk-l2" d="M411.9 175.6 C414.4 175.1, 416.9 172.6, 422.4 170 M411.8 176.4 C414.7 174.2, 417.2 172.9, 423 169.1"/><path class="sk-l2" d="M411.4 176.7 C413.5 177.3, 415.9 178, 422.9 182.8 M412 176.1 C414.8 177.5, 418.1 179.4, 423.1 182.4"/><text class="sk-t" x="150" y="222" font-size="20" text-anchor="middle">they add up</text><text class="sk-t" x="450" y="222" font-size="20" text-anchor="middle">they cancel</text><path class="sk-l1 sk-thick" d="M31.3 266.8 C78.2 266.7, 126.9 266.1, 272.6 264.7 M30.2 265.5 C97.7 263, 166.9 264.6, 272.4 265.2"/><path class="sk-l1" d="M272.1 265.9 C270.4 266.8, 268.2 268.3, 261.6 273.1 M272.2 266.3 C268.8 268.4, 265.6 270.1, 261.2 273"/><path class="sk-l1" d="M271.7 265.5 C269.4 265.3, 267.1 263, 260.5 259 M272.4 266 C268.4 264, 264.8 261.3, 260.6 259.5"/><path class="sk-l1 sk-thick" d="M427.8 267.9 C438.9 267.3, 446.4 265.9, 470.2 267.9 M429.2 265.2 C443.2 267, 456.7 267.1, 469.7 266.4"/><path class="sk-l1" d="M470.3 266.3 C467.1 267.3, 466.2 268.6, 459.4 272.7 M469.9 266.2 C466.3 268.6, 461.9 270.9, 458.9 272.7"/><path class="sk-l1" d="M469.9 265.9 C467.9 264.2, 465.3 263.3, 458.3 258.7 M470 265.9 C465.8 263.4, 461 260.4, 459.1 259.2"/><text class="sk-t" x="300" y="334" font-size="21" text-anchor="middle">orange: the slopes, blue: the momentum</text></svg><figcaption>Pushes in the same direction add up. Pushes that change direction cancel. Momentum does this for the slope of each weight.</figcaption></figure>

## The failure: 44 steps for a short walk

Here is [the narrow valley](optimizer-what-it-does.md) again: $$L(x, y) = (x^2 + 20y^2)/2$$, with the start at $$(10, 1)$$. Look at the slopes of plain gradient descent with a rate of 0.09:

| Step | Slope of $$x$$ | Slope of $$y$$ |
|---|---|---|
| 1 | 10 | 20 |
| 2 | 9.1 | −16 |
| 3 | 8.28 | 12.8 |
| 4 | 7.54 | −10.24 |

The slope of $$x$$ says the same thing every time: go left. It is right, and it is small. The slope of $$y$$ changes its mind at every step: down, up, down, up. It is large, and most of it is wasted.

A person who saw these two columns would know what to do. Trust the steady one, and go faster. Do not trust the one that flips. But gradient descent sees only one row at a time.

## The rule: keep a running sum

Give each weight a second number, $$m$$, its **momentum**. At each step, shrink the old momentum a little and add the new slope. Then move against the momentum, and not only against the slope:

$$
m_t = \beta\, m_{t-1} + g_t
$$

$$
w_{t+1} = w_t - \eta\, m_t
$$

- $$m_t$$ is the momentum at step $$t$$. It starts at 0.
- $$\beta$$ ("beta") says how much of the old momentum stays. It lies between 0 and 1. A common value is 0.9.
- $$g_t$$ is the slope now, and $$\eta$$ is the learning rate.

With $$\beta = 0$$ nothing is remembered, and we are back at plain SGD.

### What happens to a steady slope

Say that the slope is 1 at every step, and $$\beta = 0.9$$. Then $$m$$ is 1, then $$0.9 + 1 = 1.9$$, then $$0.9 \times 1.9 + 1 = 2.71$$. It grows, but not for ever. It stops when the part that is lost equals the part that is added. Call that value $$m^*$$:

$$
m^* = \beta\, m^* + 1 \quad\Rightarrow\quad m^*(1 - \beta) = 1 \quad\Rightarrow\quad m^* = \frac{1}{1-\beta}
$$

With $$\beta = 0.9$$ this is $$1/0.1 = 10$$. **A steady slope gets a step that is 10 times longer.** With 0.99 it is 100 times longer.

### What happens to a slope that flips

Now let the slope flip at every step: −1, +1, −1, +1. Once it has settled, $$m$$ flips too, with a fixed size $$a$$. Before a step it is $$-a$$, and after it $$+a$$:

$$
a = -\beta\, a + 1 \quad\Rightarrow\quad a = \frac{1}{1+\beta}
$$

With $$\beta = 0.9$$ this is $$1/1.9 \approx 0.53$$. So a slope that flips gets a step that is about half as long. Steady directions become 10 times faster, and flipping ones about 2 times slower. That is just what the person above wanted.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Two piles of old slopes, each older one shorter: 1, 0.9, 0.81, 0.73. With equal signs they add up to 3.4 and grow toward 10. With changing signs they add up to 0.18."><path class="sk-l0 sk-dash" d="M298.5 19.1 C301.9 88.1, 300.6 155.9, 298.9 359.1 M299.6 19.9 C300.5 138.6, 301.6 257.4, 300 359.5"/><text class="sk-t sk-c3 sk-b" x="150" y="40" font-size="22" text-anchor="middle">steady: + + + +</text><text class="sk-t sk-cbad sk-b" x="450" y="40" font-size="22" text-anchor="middle">flips: − + − +</text><path class="sk-f3" d="M108 68L280 68Q284 68 284 72L284 102Q284 106 280 106L108 106Q104 106 104 102L104 72Q104 68 108 68Z"/><path class="sk-l3" d="M108.9 69.9 C141.8 65.8, 178.5 66.8, 279.6 69.3 M107.8 67 C172.3 66.4, 235.2 68, 280.4 66.9 M280 68 C284.5 66.1, 284 68, 284.9 70.5 M279.8 68.4 C281.5 69.2, 282.8 70, 285.1 73.4 M284.3 70.1 C282.5 79.7, 283.8 86.8, 282 104 M284.3 72.3 C284.1 79, 283.4 84.2, 283 101.9 M284 102 C284.7 102.7, 281.3 108.1, 278.8 105.7 M285.1 100.5 C285.3 105, 282.3 106.1, 279.9 108 M278.6 106.4 C213.4 105.2, 145.5 107, 110.2 107.7 M280.6 107 C233 106.3, 183.9 105.8, 108 105.9 M108 106 C107.5 105.9, 106 102.5, 105.5 100.1 M106.3 104.4 C106.3 107.3, 103.9 105.6, 102.6 100.8 M102.6 100.5 C104 94, 104.8 83.8, 104.8 73.8 M104.2 101.5 C104 93.2, 103.3 85.3, 103.9 71.2 M104 72 C105.1 67.2, 106.9 67.1, 106.6 67.9 M105.2 72.9 C105.4 67.5, 104.4 66.4, 108 67.5 M108 68 C108 68, 108 68, 108 68 M108 68 C108 68, 108 68, 108 68"/><text class="sk-t" x="194" y="93.8" font-size="20" text-anchor="middle">1</text><path class="sk-f3" d="M408 68L580 68Q584 68 584 72L584 102Q584 106 580 106L408 106Q404 106 404 102L404 72Q404 68 408 68Z"/><path class="sk-l3" d="M407.7 68.7 C443.6 66.7, 475.7 68.9, 580.9 67.5 M408.2 68.4 C475.4 67.5, 543.8 68.5, 580.9 68.9 M580 68 C582.8 70, 584.3 71.4, 585.3 71.7 M579 68.1 C582.9 65.9, 586.1 71.1, 585.6 72.7 M584.6 70.7 C584.9 82.3, 582.5 95, 584.8 104 M583 72.5 C584.4 83.5, 583.8 95.3, 583.9 100.9 M584 102 C582.3 105.5, 580.8 105.8, 578.9 107.6 M585 102.8 C582.6 106.6, 584.5 105.2, 582.1 107.3 M581.5 107.3 C542.9 106.8, 506.9 107.8, 410.2 103.8 M580 107 C527.3 105.1, 473.6 105.9, 407.1 106.1 M408 106 C403.6 104, 406 105.3, 404.4 104 M407.4 104.4 C406.7 106.5, 404.8 105.4, 404.1 103.5 M405.9 101.7 C402 93.4, 403.9 87.9, 405.2 69.9 M404.9 102.2 C404.5 90.3, 404.8 78.6, 403.5 72.1 M404 72 C405.5 67.7, 403.5 67.8, 408.4 69.8 M405.7 72.2 C405.2 71.3, 407.8 69.1, 406.4 70.2 M408 68 C408 68, 408 68, 408 68 M408 68 C408 68, 408 68, 408 68"/><text class="sk-t" x="494" y="93.8" font-size="20" text-anchor="middle">+1</text><path class="sk-f3" d="M108 116L262 116Q266 116 266 120L266 150Q266 154 262 154L108 154Q104 154 104 150L104 120Q104 116 108 116Z"/><path class="sk-l3" d="M106.4 115.6 C137.5 119.8, 170.1 118.7, 259.9 118.1 M108.6 115.6 C140.2 116.4, 173.6 116.8, 261.1 116.6 M262 116 C263.1 117.5, 266.6 118.4, 267.7 120.8 M260.1 115.9 C266.3 115.6, 266.4 115, 268 119.9 M266.9 119.2 C264 126.9, 266.8 139.1, 265.1 152 M266 120.6 C265.2 130, 267.1 140.2, 266.7 150.2 M266 150 C266.3 151.9, 266.8 156, 261 153 M266.9 148.7 C266.9 151.1, 263.6 152.2, 261.2 154.7 M261.9 156.1 C224.3 151.9, 190 152, 110.2 152.3 M261.3 155 C209.8 154.1, 155.7 154.1, 108.3 154.2 M108 154 C104.1 154.4, 105.9 151.6, 103.2 151.5 M108.6 152.5 C107.1 153.7, 105.8 153.2, 105.5 149.2 M104.9 150.8 C105.1 145.1, 103.9 135.6, 105.6 118.4 M103.4 150.8 C105.1 141.3, 104.2 131.9, 103 121 M104 120 C106 116.3, 104.5 116.5, 110.2 115.3 M106.1 119.5 C105.1 118.1, 106.1 114.7, 109.9 115.9 M108 116 C108 116, 108 116, 108 116 M108 116 C108 116, 108 116, 108 116"/><text class="sk-t" x="185" y="141.8" font-size="20" text-anchor="middle">0.9</text><path class="sk-fbad" d="M408 116L562 116Q566 116 566 120L566 150Q566 154 562 154L408 154Q404 154 404 150L404 120Q404 116 408 116Z"/><path class="sk-lbad" d="M409.6 114.5 C439.3 116.4, 471.6 116.6, 561.2 116.3 M409 117 C445.1 115.5, 481.4 115.2, 561.6 116.3 M562 116 C565.8 117, 566.8 117.4, 568 122 M563.7 115.7 C562.7 117.3, 564.6 116.1, 568.5 119.1 M567.2 119.8 C566.3 127.9, 565.4 135.2, 567.9 151.9 M567 120.8 C566.3 128.5, 566.1 137.1, 565.3 149.2 M566 150 C563.9 154.7, 566.3 153.8, 561.2 154.9 M566.7 151 C564.3 152.8, 565.8 156.4, 563.4 154 M560.4 152.6 C519.9 157.7, 483.4 156.9, 410.2 152.8 M562.9 155 C502.5 155.1, 444.5 154.1, 407.3 154.3 M408 154 C404.7 152.5, 405.9 154.4, 402 150.9 M409.7 152.6 C407.6 152.9, 401.7 153, 401.8 151.8 M403.9 152 C403 138.4, 403 127.8, 406 118.9 M404.2 149.2 C403.4 144.4, 403.6 137.2, 404.8 119.7 M404 120 C402 116.8, 405.6 117.2, 407.5 117.2 M402.1 118.8 C404.9 117, 404.4 117.3, 408.3 113.7 M408 116 C408 116, 408 116, 408 116 M408 116 C408 116, 408 116, 408 116"/><text class="sk-t" x="485" y="141.8" font-size="20" text-anchor="middle">−0.9</text><path class="sk-f3" d="M108 164L245.8 164Q249.8 164 249.8 168L249.8 198Q249.8 202 245.8 202L108 202Q104 202 104 198L104 168Q104 164 108 164Z"/><path class="sk-l3" d="M108.3 165.7 C133.5 165, 162.3 166.4, 246.3 162.6 M107.1 164.2 C143.6 164.5, 178.7 163.6, 245.8 164 M245.8 164 C247.9 164.5, 250.9 164.4, 247.8 166.8 M246.6 163.4 C247.9 162, 251.8 165.1, 247.7 166.3 M251.3 168.4 C248.1 178.5, 247.9 191.4, 250.1 199.9 M249.6 169 C250.3 175, 250.3 182, 250 198.4 M249.8 198 C249.7 201, 249.7 204, 245.1 200.4 M250.4 196.9 C250.4 202.4, 246.7 203.4, 244.3 201.3 M247 201.5 C208.2 203, 169.9 201.3, 110.2 201.3 M246.1 202.9 C215.5 201.8, 185.7 202.2, 108.6 202.4 M108 202 C105.2 202.9, 105.9 200.8, 105.2 198.4 M106.5 200.6 C102.9 200.1, 102.6 200.8, 103.2 197.5 M102.9 196.8 C105.3 185.8, 102.1 175.5, 101.9 167.4 M104.9 197.9 C103.2 189.5, 104.3 178.5, 104.4 168.5 M104 168 C102.4 165.4, 106.6 165.9, 109.3 162.7 M102.6 166 C104.8 163.8, 107.8 162.9, 106.7 164.4 M108 164 C108 164, 108 164, 108 164 M108 164 C108 164, 108 164, 108 164"/><text class="sk-t" x="176.9" y="189.8" font-size="20" text-anchor="middle">0.81</text><path class="sk-f3" d="M408 164L545.8 164Q549.8 164 549.8 168L549.8 198Q549.8 202 545.8 202L408 202Q404 202 404 198L404 168Q404 164 408 164Z"/><path class="sk-l3" d="M407.1 164.6 C435.4 161.9, 463.9 164.5, 547.7 165.2 M407.5 163.4 C445.9 165.3, 483.5 163.8, 546.3 163.8 M545.8 164 C550.6 164, 551.2 163.4, 548.2 168 M545.8 163.2 C549.4 163.7, 550 166.1, 548.1 165.6 M551.6 169 C550.4 175, 550.9 183.1, 548.5 199.9 M550.6 167 C549.2 179.5, 549.4 190.9, 550.8 197.4 M549.8 198 C551.7 199.4, 549.2 201.8, 545.2 202.3 M550.3 199.2 C547.7 198.9, 548.9 202.5, 546.5 200.6 M545.5 202.4 C504.2 200.5, 459.7 202.3, 410.1 201.8 M545.5 202.9 C510.9 202.8, 477.8 202.3, 407.6 202.6 M408 202 C405.8 201, 405.8 199.1, 404 197.9 M407.6 200.7 C403.4 204.4, 403.5 200.5, 404.7 200.2 M401.9 198 C403.3 189.5, 405.7 179.7, 402.3 167.9 M403.4 198.5 C403.7 190.3, 403.7 183.8, 403.9 167.2 M404 168 C402.8 166, 403.2 162.2, 406.6 164.6 M403 169.7 C404.7 167.7, 406.1 165.6, 410.2 162.2 M408 164 C408 164, 408 164, 408 164 M408 164 C408 164, 408 164, 408 164"/><text class="sk-t" x="476.9" y="189.8" font-size="20" text-anchor="middle">+0.81</text><path class="sk-f3" d="M108 212L231.4 212Q235.4 212 235.4 216L235.4 246Q235.4 250 231.4 250L108 250Q104 250 104 246L104 216Q104 212 108 212Z"/><path class="sk-l3" d="M105.8 211.4 C134.4 210.4, 155.3 214.2, 230.2 211.4 M107.9 212.8 C144 214, 182 214, 232.4 211.5 M231.4 212 C234.5 211.5, 237.1 214.9, 234.2 217.2 M230.5 211 C236.4 213.5, 233.9 215.2, 234.2 217.9 M237.5 217.6 C234 224, 235.2 227.2, 236.8 247.9 M235 215.1 C235 225.9, 235.4 235.8, 235 246.7 M235.4 246 C234.9 250.2, 234.4 252, 230.9 252.2 M235.7 245.1 C235.7 248.6, 231.6 249.6, 229.3 247.9 M229.5 251.2 C190.5 249.6, 149 250.5, 110.1 250.3 M230.5 250.9 C196.1 251.7, 161.5 250.3, 108.9 250.7 M108 250 C106.3 251.5, 105.8 249.9, 102.9 245.4 M108.8 248.8 C103.8 251.6, 104.5 248.3, 106.1 245.8 M105.3 247.2 C106.4 236.8, 105.6 231.8, 102.7 216.4 M104.1 244.9 C104.3 235.4, 103.1 225, 103.5 216.1 M104 216 C103.2 214.5, 104.2 211, 108.4 210.1 M103.4 217 C104.5 214.5, 104.4 211.2, 108.6 212.9 M108 212 C108 212, 108 212, 108 212 M108 212 C108 212, 108 212, 108 212"/><text class="sk-t" x="169.7" y="237.8" font-size="20" text-anchor="middle">0.73</text><path class="sk-fbad" d="M408 212L531.4 212Q535.4 212 535.4 216L535.4 246Q535.4 250 531.4 250L408 250Q404 250 404 246L404 216Q404 212 408 212Z"/><path class="sk-lbad" d="M408.9 210.3 C431.8 215.2, 456.9 211.4, 531.5 214.1 M408.3 212 C448.2 211.5, 486.3 210.9, 530.6 211.2 M531.4 212 C532.8 211, 537.3 213.9, 534.6 214 M529.7 210.7 C532.8 210.1, 537.2 211.1, 534.6 217.1 M533.4 218.2 C536.3 226.6, 533.8 235.4, 535.2 247.8 M536 215.3 C536.1 224.4, 536.6 232.7, 535.9 245.7 M535.4 246 C536.9 248.6, 533.9 249.7, 531.1 249.7 M535.6 247.4 C533 250.2, 533.8 248.6, 531.5 252.2 M532.4 252.1 C486.8 247.2, 443.9 247.3, 410.1 250.8 M532.1 250.9 C492 250.4, 452.5 250.3, 407.9 250.8 M408 250 C406.8 249.5, 405.8 248.2, 406.1 244.9 M410 248.9 C404.2 250.8, 405.4 248.1, 402.4 248.5 M404.3 244 C404.3 240.5, 404.7 231.6, 403.1 216.9 M404.8 245.5 C404.9 238.4, 404.7 230.3, 403.1 216.9 M404 216 C403.6 215.1, 405.2 211.7, 410.1 212 M403.8 216.3 C404.4 213.3, 407.8 213.8, 407 210.7 M408 212 C408 212, 408 212, 408 212 M408 212 C408 212, 408 212, 408 212"/><text class="sk-t" x="469.7" y="237.8" font-size="20" text-anchor="middle">−0.73</text><text class="sk-t" x="94" y="94" font-size="20" text-anchor="end">now</text><text class="sk-t" x="394" y="94" font-size="20" text-anchor="end">now</text><text class="sk-t" x="94" y="142" font-size="20" text-anchor="end">1 ago</text><text class="sk-t" x="394" y="142" font-size="20" text-anchor="end">1 ago</text><text class="sk-t" x="94" y="190" font-size="20" text-anchor="end">2 ago</text><text class="sk-t" x="394" y="190" font-size="20" text-anchor="end">2 ago</text><text class="sk-t" x="94" y="238" font-size="20" text-anchor="end">3 ago</text><text class="sk-t" x="394" y="238" font-size="20" text-anchor="end">3 ago</text><text class="sk-t sk-b" x="150" y="302" font-size="24" text-anchor="middle">sum 3.44</text><text class="sk-t sk-b" x="450" y="302" font-size="24" text-anchor="middle">sum 0.18</text><text class="sk-t" x="150" y="342" font-size="20" text-anchor="middle">still growing, up to 10</text><text class="sk-t" x="450" y="342" font-size="20" text-anchor="middle">it stays small</text></svg><figcaption>The momentum after four slopes. Each old slope shrinks to 90% at every step. Same signs make a high pile. Changing signs eat each other. After many steps the piles are 10 and about 0.53.</figcaption></figure>

## Three steps by hand

A rate of 0.04 and $$\beta = 0.5$$ keep the numbers short. Each pair is ($$x$$, $$y$$).

| Step | Slope $$g$$ | Momentum $$m$$ | New weights |
|---|---|---|---|
| 1 | (10, 20) | (10, 20) | (9.6, 0.2) |
| 2 | (9.6, 4) | (14.6, 14) | (9.016, −0.36) |
| 3 | (9.016, −7.2) | (16.316, −0.2) | (8.3634, −0.352) |

Check step 2. Half of the old momentum (10, 20) is (5, 10). Add the slope (9.6, 4), and you get (14.6, 14). Times 0.04 that is a move of (0.584, 0.56).

Look at the third row. The momentum of $$x$$ has grown to 16.3, while its slope is only 9. For $$y$$, half of the old momentum 14 is 7. Add the new slope −7.2, and you get −0.2. So $$y$$ moves by only $$0.04 \times 0.2 = 0.008$$.

But look at step 2 as well. There $$y$$ had a slope of only 4, and it moved past the floor, from 0.2 to −0.36. Momentum also carries you too far.

## Where it comes from: a ball with friction

There is a second way to see the rule. Imagine a heavy ball that rolls in the valley. Physics says that its speed changes for two reasons. The slope pushes it downhill, and friction takes away a part of its speed.

In this picture, $$\beta$$ is the share of the speed that friction leaves. With $$\beta = 0.9$$ the ball loses 10% of its speed in each tick. With $$\beta = 1$$ there is no friction, and the ball would roll up and down for ever. The Russian mathematician Boris Polyak published the method [in 1964](https://www.mathnet.ru/eng/zvmmf7713). It is often called the **heavy ball** method.

<details><summary>From the ball to the rule, line by line</summary>

Let $$u$$ be how far the ball moves in one tick of a clock. In one tick, friction removes the share $$r$$ of the speed. The slope adds a push of size $$\eta g$$ downhill:

$$
u_{t+1} = u_t - r\,u_t - \eta\, g_t = (1 - r)\, u_t - \eta\, g_t
$$

Then the ball moves: $$w_{t+1} = w_t + u_{t+1}$$. Now write $$\beta = 1 - r$$ and $$u_{t+1} = -\eta\, m_t$$. Put this in and divide by $$-\eta$$. You get $$m_t = \beta m_{t-1} + g_t$$, which is our rule.

</details>

> [!NOTE] Two ways to write it
> Many papers use an average: $$m_t = \beta m_{t-1} + (1 - \beta) g_t$$. Then $$m$$ is 10 times smaller for $$\beta = 0.9$$. With a learning rate that is 10 times larger, the walk is exactly the same. PyTorch uses the sum, as we do here. Adam uses the average. Check which one you have before you copy a learning rate.

## How much faster?

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="Sixteen steps of plain gradient descent and seventeen of momentum in the narrow valley. Momentum has come very close to the lowest point, and the plain path is still on its way."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><clipPath id="vm80731"><rect x="52" y="44" width="652" height="212"/></clipPath><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="61.5" ry="24.8" clip-path="url(#vm80731)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="137.5" ry="55.5" clip-path="url(#vm80731)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="238.1" ry="96.2" clip-path="url(#vm80731)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="336.7" ry="136.0" clip-path="url(#vm80731)"/><ellipse class="edge-dim" cx="225.9" cy="150.0" rx="476.2" ry="192.3" clip-path="url(#vm80731)"/><line class="axis" x1="52" y1="256" x2="704" y2="256"/><line class="axis" x1="52" y1="44" x2="52" y2="256"/><text class="t-tick" x="225.9" y="273.0" text-anchor="middle">0</text><text class="t-tick" x="443.2" y="273.0" text-anchor="middle">5</text><text class="t-tick" x="660.5" y="273.0" text-anchor="middle">10</text><text class="t-tick" x="44.0" y="232.5" text-anchor="end">-1</text><text class="t-tick" x="44.0" y="154.0" text-anchor="end">0</text><text class="t-tick" x="44.0" y="75.5" text-anchor="end">1</text><text class="t-tick" x="378.0" y="292.0" text-anchor="middle">x, the flat direction</text><text class="t-tick" x="8.0" y="34.0" text-anchor="start">y, steep</text><polyline class="l2" clip-path="url(#vm80731)" points="660.5,71.5 619.1,221.0 581.7,85.7 547.8,208.2 517.1,97.4 489.4,197.6 464.3,106.9 441.6,189.0 421.0,114.7 402.5,181.9 385.6,121.1 370.4,176.1 356.7,126.4 344.2,171.4 332.9,130.7 322.7,167.5 313.5,134.2"/><g class="mark"><title>plain, rate 0.0952, step 0: (10, 1), loss 60</title><circle class="s2" cx="660.5" cy="71.5" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 1: (9.05, -0.905), loss 49.1</title><circle class="s2" cx="619.1" cy="221.0" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 2: (8.19, 0.819), loss 40.2</title><circle class="s2" cx="581.7" cy="85.7" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 3: (7.41, -0.741), loss 32.9</title><circle class="s2" cx="547.8" cy="208.2" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 4: (6.7, 0.67), loss 26.9</title><circle class="s2" cx="517.1" cy="97.4" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 5: (6.06, -0.606), loss 22.1</title><circle class="s2" cx="489.4" cy="197.6" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 6: (5.49, 0.549), loss 18.1</title><circle class="s2" cx="464.3" cy="106.9" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 7: (4.96, -0.496), loss 14.8</title><circle class="s2" cx="441.6" cy="189.0" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 8: (4.49, 0.449), loss 12.1</title><circle class="s2" cx="421.0" cy="114.7" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 9: (4.06, -0.406), loss 9.9</title><circle class="s2" cx="402.5" cy="181.9" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 10: (3.68, 0.368), loss 8.11</title><circle class="s2" cx="385.6" cy="121.1" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 11: (3.33, -0.333), loss 6.64</title><circle class="s2" cx="370.4" cy="176.1" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 12: (3.01, 0.301), loss 5.43</title><circle class="s2" cx="356.7" cy="126.4" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 13: (2.72, -0.272), loss 4.45</title><circle class="s2" cx="344.2" cy="171.4" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 14: (2.46, 0.246), loss 3.64</title><circle class="s2" cx="332.9" cy="130.7" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 15: (2.23, -0.223), loss 2.98</title><circle class="s2" cx="322.7" cy="167.5" r="3.4"/></g><g class="mark"><title>plain, rate 0.0952, step 16: (2.02, 0.202), loss 2.44</title><circle class="s2" cx="313.5" cy="134.2" r="3.4"/></g><rect class="s2" x="142" y="12" width="12" height="12" rx="2"/><text class="t-note" x="160.0" y="23.0" text-anchor="start">plain, rate 0.0952</text><polyline class="l1" clip-path="url(#vm80731)" points="660.5,71.5 621.4,212.8 566.3,170.4 508.0,112.5 453.5,151.1 405.8,168.5 365.7,143.9 333.1,142.6 307.1,155.3 286.9,152.1 271.2,146.7 259.3,149.9 250.4,151.7 243.7,149.5 238.7,149.3 235.1,150.4 232.5,150.2 230.5,149.7"/><g class="mark"><title>momentum 0.5, rate 0.09, step 0: (10, 1), loss 60</title><circle class="s1" cx="660.5" cy="71.5" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 1: (9.1, -0.8), loss 47.8</title><circle class="s1" cx="621.4" cy="212.8" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 2: (7.83, -0.26), loss 31.3</title><circle class="s1" cx="566.3" cy="170.4" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 3: (6.49, 0.478), loss 23.4</title><circle class="s1" cx="508.0" cy="112.5" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 4: (5.24, -0.0134), loss 13.7</title><circle class="s1" cx="453.5" cy="151.1" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 5: (4.14, -0.235), loss 9.12</title><circle class="s1" cx="405.8" cy="168.5" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 6: (3.22, 0.0772), loss 5.24</title><circle class="s1" cx="365.7" cy="143.9" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 7: (2.47, 0.0943), loss 3.13</title><circle class="s1" cx="333.1" cy="142.6" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 8: (1.87, -0.0669), loss 1.79</title><circle class="s1" cx="307.1" cy="155.3" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 9: (1.4, -0.0271), loss 0.992</title><circle class="s1" cx="286.9" cy="152.1" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 10: (1.04, 0.0416), loss 0.562</title><circle class="s1" cx="271.2" cy="146.7" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 11: (0.77, 0.00108), loss 0.296</title><circle class="s1" cx="259.3" cy="149.9" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 12: (0.563, -0.0211), loss 0.163</title><circle class="s1" cx="250.4" cy="151.7" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 13: (0.41, 0.0058), loss 0.0842</title><circle class="s1" cx="243.7" cy="149.5" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 14: (0.296, 0.00882), loss 0.0445</title><circle class="s1" cx="238.7" cy="149.3" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 15: (0.212, -0.00554), loss 0.0229</title><circle class="s1" cx="235.1" cy="150.4" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 16: (0.151, -0.00275), loss 0.0116</title><circle class="s1" cx="232.5" cy="150.2" r="3.4"/></g><g class="mark"><title>momentum 0.5, rate 0.09, step 17: (0.107, 0.0036), loss 0.0059</title><circle class="s1" cx="230.5" cy="149.7" r="3.4"/></g><rect class="s1" x="322.79999999999995" y="12" width="12" height="12" rx="2"/><text class="t-note" x="340.8" y="23.0" text-anchor="start">momentum 0.5, rate 0.09</text><circle class="s3 ring" cx="225.9" cy="150.0" r="6"/><text class="t-note" x="660.5" y="59.5" text-anchor="middle">start</text><text class="t-note" x="225.9" y="176.0" text-anchor="middle">lowest loss</text></svg><figcaption>Plain gradient descent at its best rate after 16 steps, and momentum 0.5 after 17. Both start at the right, and the big dot is the lowest point. Momentum loses its jumps early and covers the long way in a few large steps.</figcaption></figure>

| Rule | Steps until the loss stays below 0.01 |
|---|---|
| plain, its best rate 0.0952 | 44 |
| momentum 0.5, rate 0.09 | 17 |
| momentum 0.4026, rate 0.13358 (from a formula, see below) | 16 |
| momentum 0.46, rate 0.138 (the best of 3,678 pairs that we tried) | **10** |
| momentum 0.9, rate 0.09 | 83 |

Good momentum needs between a quarter and two fifths of the steps. But the last row is a warning. With $$\beta = 0.9$$ the ball is too heavy for this small valley. It rolls past the floor, turns, rolls past it again, and needs 83 steps. More memory is not always better.

<figure class="scene3d"><div class="scene3d-box" data-scene="opt_o1_momentum"></div><figcaption>A light and a heavy ball in the same valley. Without memory the ball jumps between the walls. With a beta of 0.5 it runs along the valley. With 0.9 it is too heavy: it shoots past the floor and swings back.</figcaption></figure>

> [!PAPER] Sutskever, Martens, Dahl and Hinton (2013), On the importance of initialization and momentum in deep learning · §2 · page 2
> [![The definition of classical momentum: the velocity accumulates in directions of persistent reduction](/img/writings/optimizers/o1-momentum.png)](/img/writings/optimizers/o1-momentum.png)
>
> **What it says:** momentum "accumulates a velocity vector in directions of persistent reduction in the objective".
>
> **What it means:**
>
> "Persistent" is our steady slope. The paper writes $$\mu$$ for our $$\beta$$, $$\varepsilon$$ for our $$\eta$$ and $$\theta$$ for our $$w$$. Its $$v$$ is our $$-\eta m$$. [The authors](http://proceedings.mlr.press/v28/sutskever13.html) report that well-tuned momentum and a good start trained deep networks much better than plain SGD did.

<details><summary>Where the best settings come from, and the promise of a square root</summary>

Momentum has a memory of one step, so each weight follows a rule with two old values. Subtract the step rule at time $$t-1$$, times $$\beta$$, from the one at time $$t$$. With the slope $$c\,w$$ for curvature $$c$$ you get:

$$
w_{t+1} = (1 + \beta - \eta c)\, w_t - \beta\, w_{t-1}
$$

Try $$w_t = r^t$$. Then $$r^2 - (1 + \beta - \eta c)\, r + \beta = 0$$. The two answers multiply to $$\beta$$. If the equation has no real answer, both have the size $$\sqrt{\beta}$$. The weight swings, and in the long run the swings shrink by $$\sqrt\beta$$ per step, **whatever the curvature is**. That is the gain: the flat and the steep direction now run at the same speed.

There is no real answer when $$(1 + \beta - \eta c)^2 < 4\beta$$, which is the same as $$(1 - \sqrt\beta)^2 < \eta c < (1 + \sqrt\beta)^2$$. We want this for the smallest and the largest curvature. The smallest $$\beta$$ that can reach both ends puts them exactly on the two limits. There the two answers are equal, and the shrinking is still $$\sqrt\beta$$ per step in the long run. With $$R$$ for largest over smallest curvature, this gives

$$
\beta = \left(\frac{\sqrt R - 1}{\sqrt R + 1}\right)^2, \qquad \eta = \left(\frac{2}{\sqrt{c_{\max}} + \sqrt{c_{\min}}}\right)^2
$$

Here $$R = 20$$, so $$\beta \approx 0.4026$$ and $$\eta \approx 0.13358$$. In the long run the distance then shrinks by about 0.635 per step. Plain descent at its best keeps $$19/21 \approx 0.905$$. It takes about 4.5 plain steps to do the same as one of these, and $$\sqrt{20} \approx 4.5$$. Our count was 44 against 16, which is less, because momentum needs some steps to get going. The formula is best for the long run and for every curvature in between. For this one start and this one goal, our search found a better pair.

The same equation shows that the safe range grows. At the limit $$r = -1$$, which gives $$\eta c < 2(1 + \beta)$$. For plain descent it was $$\eta c < 2$$. For $$c = 20$$ the rate must stay below 0.1 without momentum, and below 0.19 with $$\beta = 0.9$$. We measured the same limits.

</details>

> [!PAPER] The same paper · §2 · page 2
> [![Polyak showed that momentum needs the square root of R times fewer iterations than steepest descent](/img/writings/optimizers/o1-polyak.png)](/img/writings/optimizers/o1-polyak.png)
>
> **What it says:** Polyak showed that momentum can need "√R-times fewer iterations than steepest descent".
>
> **What it means:**
>
> $$R$$ compares the steepest with the flattest direction. In our valley it is 20, and the gain is about 4.5 in the long run. In a valley with $$R = 10{,}000$$ it would be 100. The narrower the valley, the more momentum helps. This is proved near a lowest point and for exact slopes, not for noisy ones.

The paper prints $$\mu$$ without the square that we have on $$\beta$$. We checked the squared form with our own calculation.

## On the digits

[![Terminal: the growth of the momentum, three steps, the valley, the safe range, and the digits](/img/writings/optimizers/o1_momentum-run.png)](/img/writings/optimizers/o1_momentum-run.png)

We trained our digit network again, for one pass, with six or more learning rates for each $$\beta$$.

| $$\beta$$ | Best rate | Loss at the best rate | Loss at the fixed rate 0.01 |
|---|---|---|---|
| 0 (plain) | 0.3 | 0.140 | 0.868 |
| 0.5 | 0.3 | **0.119** | 0.447 |
| 0.9 | 0.1 | 0.133 | 0.223 |
| 0.99 | 0.01 | 0.166 | 0.166 |

At the same small rate, momentum looks like magic: 0.223 against 0.868. But a part of that is only a longer step, because $$\beta = 0.9$$ makes steady steps 10 times longer. Plain SGD with a rate of 0.1 reaches 0.220. When each rule gets its own best rate, the gap is small. Best means the lowest loss on 10,000 of the training pictures.

> [!WARNING] What this test does not show
> These digits are an easy valley with noisy slopes, and the run is short. Momentum helps most in narrow valleys and with large batches, where the slopes are less noisy. But take the lesson with you: **compare two optimizers only after you have tuned both.**

## In Python

```python
x, y, mx, my = 10.0, 1.0, 0.0, 0.0
for step in range(3):
    gx, gy = x, 20 * y
    mx, my = 0.5 * mx + gx, 0.5 * my + gy      # shrink the old, add the new
    x, y = x - 0.04 * mx, y - 0.04 * my
print(round(x, 4), round(y, 4))    # 8.3634 -0.352
```

```python
import torch
w = torch.tensor([10.0, 1.0], requires_grad=True)
opt = torch.optim.SGD([w], lr=0.04, momentum=0.5)   # the default is momentum=0
for step in range(3):
    loss = (w[0]**2 + 20 * w[1]**2) / 2
    opt.zero_grad(); loss.backward(); opt.step()
```

Both end at the same point. PyTorch also has a setting `dampening`. From the second step on, it multiplies the new slope by 1 minus its value. Leave it at 0.

## Momentum on one card

| | SGD with momentum |
|---|---|
| Stores per weight | 1 number, $$m$$ |
| Extra cost | one more multiplication and addition for each weight |
| Settings | $$\beta = 0.9$$ is the usual start. Then tune $$\eta$$; try about 10 times less than for plain SGD |
| Good at | long narrow valleys; it calms slopes that flip |
| Weak at | it rolls past the goal; one learning rate for all weights |
| Used by | [ResNet](https://arxiv.org/abs/1512.03385), the image network, with $$\beta = 0.9$$ |

> [!TAKEAWAYS]
> - Momentum keeps a shrinking sum of old slopes and moves against that sum. For a few steps the loss can even rise.
> - A steady slope gets a step $$1/(1-\beta)$$ times longer. A slope that flips gets a shorter one.
> - It is a ball with friction: $$\beta$$ is the share of the speed that stays.
> - Too much momentum rolls past the goal. In our valley 0.5 was far better than 0.9.

## Check yourself

<details><summary>The slope is always 2 and beta is 0.8. Which value does the momentum reach?</summary>

It reaches $$2/(1 - 0.8) = 10$$.

</details>

<details><summary>You change beta from 0.9 to 0.99 and keep the learning rate. What is likely to happen?</summary>

Steady steps become 10 times longer, so the training may become unstable. Lower the learning rate about 10 times as a first try.

</details>

<details><summary>Why does momentum help the flat direction more than the steep one?</summary>

In the flat direction the slope keeps its sign, so the slopes add up. In the steep direction the walk crosses the floor again and again, the slope changes its sign, and the sum stays small.

</details>

**The next problem.** A heavy ball cannot stop in time. It learns that it has gone too far only after it has gone too far. Could it look first? Go on to [Nesterov: Look Before You Step](optimizer-nesterov.md).


---
title: "The Small Network and the Big Table"
description: "Two thirds of the weights of an encoder layer sit in a small network that looks at one word at a time. One big table turns words into vectors and back. By hand and in code."
part: 2.3
covers: "§3.3, §3.4"
date: 2026-10-18
tags: [transformer, attention, architecture, positional-encoding, nlp]
---

Ask where the weights of a Transformer are, and most people say: in the attention. They are not. In each encoder layer, attention holds one third of them. A plain two-step network holds the rest. And the largest single piece of the model is a table of words.

This page is about these two parts. The first is the **feed-forward network**, which works on each word alone, after [attention](part-3-attention.md) has let the words exchange information. The second is the **embedding** table, which turns a word into 512 numbers at the start, and 512 numbers into a word at the end.

## The feed-forward network {§3.3}

> [!PAPER] · §3.3
> [![Section 3.3, Position-wise Feed-Forward Networks, with applied to each position separately and identically, two linear transformations with a ReLU activation, different parameters, two convolutions with kernel size 1 and d_ff = 2048 highlighted, and Equation 2](/img/papers/transformer/p2-ffn.png)](/img/papers/transformer/p2-ffn.png)
>
> **What it says:** each layer has a feed-forward network, "applied to each position separately and identically". It is "two linear transformations with a ReLU activation" in between: $$\text{FFN}(x) = \max(0, xW_1 + b_1)W_2 + b_2$$. Each layer has "different parameters". The inner size is "dff = 2048".
>
> **What it means:**
>
> Attention is a meeting of all the words. After it, each token thinks alone. The same small network runs on each of the 12 vectors, one at a time. "Identically" means that all positions use the same weights, so the word in position 1 and the word in position 9 get the same treatment.
>
> The network makes each vector wider and then narrow again: 512 numbers go to 2048, and then back to 512. The wide middle gives the model room to compute many features of each token. The ReLU in the middle sets the negative numbers to zero, so the network is not one big linear function.
>
> "Two convolutions with kernel size 1" is the same idea in the words of image models. A convolution of size 1 looks at one position at a time. It is a second name for "the same small network at each position".

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="The feed-forward network runs on each word alone. It makes 512 numbers into 2048, sets the negative ones to zero, and goes back to 512."><path class="sk-f1" d="M26 52L78 52Q90 52 90 64L90 92Q90 104 78 104L26 104Q14 104 14 92L14 64Q14 52 26 52Z"/><path class="sk-l1" d="M23.8 50.6 C38.3 52.6, 46.9 52.3, 76.3 50.6 M25.4 51.8 C43.2 52.3, 63 52.4, 77.9 51.2 M78 52 C85.1 50.6, 89.7 55.7, 90.5 65.7 M78.7 52.6 C88.4 51.5, 90.5 55.7, 90.7 66.2 M90 65.9 C90.6 74.5, 91.2 81.5, 89.6 94 M89.3 64.1 C89.1 72, 90.4 78.3, 90.4 92.9 M90 92 C88.6 99.7, 85.1 103.9, 76.7 106.2 M91.3 92.6 C88.9 98.7, 83.5 105, 75.7 101.7 M78.2 103.5 C60 105.1, 38.5 103.4, 28.2 105.3 M77 105 C65.8 103.8, 52.4 104.2, 27 103.8 M26 104 C19.6 105.8, 16 99.5, 12.3 90.6 M27.5 102.3 C18.5 106.1, 13 101.1, 16.3 93.2 M13.6 93.7 C16.1 81, 15.7 75.3, 14.4 65.3 M13.5 90.9 C13.4 80.9, 13.9 71.5, 14.3 64.6 M14 64 C14.7 57.7, 18.5 50.4, 27.3 50 M14.8 65.6 C15.5 55.3, 18.8 52.8, 27.6 53.7 M26 52 C26 52, 26 52, 26 52 M26 52 C26 52, 26 52, 26 52"/><text class="sk-t sk-b" x="52" y="84.8" font-size="20" text-anchor="middle">cat</text><path class="sk-l1" d="M94.9 79.9 C99 77, 106.9 77.9, 121.6 79.3 M93.8 77 C105 77.3, 114.4 78.9, 122.4 76.9"/><path class="sk-l1" d="M121.9 78.3 C120.2 78.7, 117.2 80.8, 111.2 84.5 M122.1 78.1 C117.6 80.4, 113.6 83.3, 111.2 85"/><path class="sk-l1" d="M121.4 77.9 C119.3 77.2, 117.7 75.5, 110.1 72 M122.2 77.9 C119.4 76.2, 117.2 74.9, 110.5 71.5"/><path class="sk-f1" d="M128 64L290 40L290 116L128 92Z"/><path class="sk-l1" d="M129.6 62.5 C160.7 59.6, 194.6 55, 289.2 40.3 M129 65 C167.1 57.8, 205.3 51.9, 289.6 40.3 M291 40.8 C291 71.5, 290.6 101.8, 289.2 114.3 M289.2 39.1 C290.2 67.4, 289.4 93.9, 290.5 115.9 M289.5 117.8 C228.7 111, 170.7 99.9, 128.2 91.5 M289.6 116.5 C234.9 107.4, 182.5 98.2, 128.4 92.5 M128.1 93 C130.1 81.2, 126.7 74.3, 126.4 62.6 M128.4 93.1 C127.1 87.2, 126.7 80.8, 128.9 65"/><path class="sk-f1" d="M302 40L464 64L464 92L302 116Z"/><path class="sk-l1" d="M302.3 41.7 C332.1 46, 365.7 52.2, 464.5 62.6 M301.1 40.2 C343.9 46.6, 385.1 51.8, 464 64 M464.5 65.1 C462.9 70.7, 463.2 73.9, 462.6 91.5 M464.6 63.3 C464.2 70.9, 464.5 75.6, 463.9 91.1 M462.5 91.4 C399.4 102.8, 340.3 113.8, 302 117.3 M463.6 91.2 C413.6 100.4, 363.9 108.7, 302.3 115.5 M303.5 114.5 C303.5 97.3, 302.7 79.4, 303.2 39.5 M301.6 117.1 C301.3 87.3, 301.4 60.7, 302.3 40.9"/><path class="sk-l1" d="M469.1 78.6 C475.4 76.8, 482 79.4, 499.9 79.2 M469.5 77.4 C477.5 78.8, 484.6 77.2, 498.5 77.8"/><path class="sk-l1" d="M497.2 77.8 C496.3 78.7, 492.8 81.4, 486.4 84.5 M498 78.3 C494.3 80.1, 491.4 82.1, 487.2 84.5"/><path class="sk-l1" d="M498.3 77.4 C495.5 77.1, 493.4 74.5, 486.9 72 M498.1 78 C494.6 76, 490.6 73.6, 486.6 71"/><path class="sk-f1" d="M516 52L574 52Q586 52 586 64L586 92Q586 104 574 104L516 104Q504 104 504 92L504 64Q504 52 516 52Z"/><path class="sk-l1" d="M515.7 53.6 C528.6 52.5, 540.4 50, 575.4 52.3 M516.7 51.2 C535.8 52.1, 556 53.1, 573.7 50.9 M574 52 C583.4 50.4, 583.8 55.5, 585.6 63.1 M575.9 50.5 C582.1 51.9, 586.1 54.9, 585.7 64.3 M584.3 62.3 C584.8 70.7, 587.5 78.4, 584.2 93.8 M585.4 63.5 C584.8 70.4, 585.5 76.6, 585.1 92.9 M586 92 C585.1 98.3, 581.4 105.9, 573.8 105.5 M586.1 91.3 C586 98.1, 583.9 101.7, 576.3 105.5 M573.4 102.6 C550.4 106.2, 530.8 105.4, 518.1 105.3 M574.1 104.9 C553.7 104.9, 532.3 103.9, 514.9 105 M516 104 C510.1 106, 505.8 97.9, 504.9 90.4 M514.7 102.9 C507.3 104.1, 506.3 99.3, 503.8 92.2 M503.3 91.2 C502.3 80.7, 503.8 71.3, 503.4 65.4 M503.3 92.2 C503.2 82.2, 504 71, 504.9 63.6 M504 64 C504 53.9, 508.9 52.4, 515.5 53.9 M504.3 63.6 C504.2 54.8, 508.8 51.4, 518.5 53.4 M516 52 C516 52, 516 52, 516 52 M516 52 C516 52, 516 52, 516 52"/><text class="sk-t sk-b" x="545" y="84.8" font-size="20" text-anchor="middle">cat</text><path class="sk-f3" d="M26 144L78 144Q90 144 90 156L90 184Q90 196 78 196L26 196Q14 196 14 184L14 156Q14 144 26 144Z"/><path class="sk-l3" d="M24.4 144.4 C34.8 144.1, 45.1 142.8, 76.4 142.5 M27.1 144.5 C44.3 144.3, 63.2 144.6, 78.1 144.9 M78 144 C85.7 141.9, 88.1 146.5, 89.9 156.3 M79 142.3 C87.5 145.6, 88.4 147.9, 90.1 155.5 M88.6 154.9 C91.2 163.8, 90.1 166.8, 91 185.8 M90.4 155.7 C89.8 166.6, 90.7 179.1, 90 183.9 M90 184 C91.1 193.1, 85 195.7, 77.9 195 M89.9 185.6 C92.4 191.7, 85 197.8, 77.4 196.9 M75.9 195.4 C69.4 196.7, 58.4 195, 28.1 197.8 M77.4 196.9 C58.2 195.5, 38.6 195.8, 26.2 197.1 M26 196 C16.2 196, 15.7 192.7, 13.7 181.9 M25.9 195 C17.7 195.3, 12.2 191.1, 15.2 181.8 M12.3 184.3 C14.6 176.3, 13 162.9, 13.8 157.9 M14 184.8 C13.8 177.1, 13.4 168, 14.4 156.5 M14 156 C14.5 146.5, 20 145.1, 27.3 143.4 M14.7 154.9 C14.1 145.6, 17.1 146, 26.9 143.2 M26 144 C26 144, 26 144, 26 144 M26 144 C26 144, 26 144, 26 144"/><text class="sk-t sk-b" x="52" y="176.8" font-size="20" text-anchor="middle">sat</text><path class="sk-l3" d="M95.6 169.3 C99.9 168.6, 105.1 168.5, 121.7 171.2 M93.3 169.7 C105.8 169.3, 116.1 169, 122.6 170.6"/><path class="sk-l3" d="M122.1 169.3 C120.5 170.6, 118.1 172.3, 111.2 176.5 M121.9 169.6 C119.8 171.2, 117.3 173, 111.2 176.8"/><path class="sk-l3" d="M121.7 170.5 C119.6 169.1, 117.1 167, 110.1 164 M122 170.1 C119.4 168.2, 117.2 166.9, 110.6 163.3"/><path class="sk-f3" d="M128 156L290 132L290 208L128 184Z"/><path class="sk-l3" d="M125.8 156.3 C161.6 151.1, 192.9 145.5, 289.3 132.3 M128.4 155.5 C167.6 151, 208.5 145.1, 289.8 131.8 M290.3 131.2 C289.3 162, 292.1 189.6, 291.3 209.9 M290.3 131.1 C289.6 149.9, 291.2 168.6, 290.6 207.3 M287.9 207.5 C238.6 201.7, 184.2 194.4, 126.4 183.5 M290.2 209.1 C242.8 201.3, 195.8 194.6, 127.7 185 M129 181.9 C126.6 177.7, 126.2 171.3, 128.5 154.5 M128.6 185.1 C127.3 177.6, 128 169.6, 127.2 156.8"/><path class="sk-f3" d="M302 132L464 156L464 184L302 208Z"/><path class="sk-l3" d="M302.9 131.1 C333.5 137.5, 368.9 142.7, 464.6 154.5 M302.8 132.9 C346.4 138.4, 390.4 144.3, 464.3 155.5 M463.8 155.5 C462.3 168, 465.8 179.7, 464.7 182.8 M463.5 155.4 C464.3 164.6, 464.9 172.6, 463.9 184.8 M465.3 185.4 C409.1 195.8, 353.6 204.2, 300.2 209.2 M464.3 183.8 C419.2 190.3, 377 196.8, 301.6 207.9 M300 207.8 C302.9 184.9, 300.6 163.1, 300.9 131.4 M301.8 209.1 C301.4 193.3, 300.4 176.3, 302.8 132.8"/><path class="sk-l3" d="M469.7 168 C476.3 168.4, 480.2 170, 499.9 171.1 M469 170.1 C478.3 170.8, 486.3 169.6, 498.7 169.2"/><path class="sk-l3" d="M497.4 170.4 C495.1 172.1, 493.7 172.9, 486.5 176.5 M497.8 169.7 C494.3 172.2, 490.7 174.5, 486.5 176.3"/><path class="sk-l3" d="M498.6 170 C495.8 169, 494.4 167.5, 486.9 164 M497.9 170.2 C494.7 168, 490.6 165.6, 486.7 163.6"/><path class="sk-f3" d="M516 144L574 144Q586 144 586 156L586 184Q586 196 574 196L516 196Q504 196 504 184L504 156Q504 144 516 144Z"/><path class="sk-l3" d="M516.3 143 C529.5 144.1, 538.6 144.9, 575.5 144.2 M516.1 143.9 C537.1 144, 556.4 143.1, 573.9 144.6 M574 144 C584 146.1, 586.6 146.4, 585 158.2 M576.2 144.6 C581.2 146, 583.9 147.1, 585.2 153.7 M587.4 155.8 C585.4 165.5, 586.4 174.9, 585.5 185.6 M586.5 155 C585.5 167.3, 585.8 177.5, 586.9 184 M586 184 C587.6 191.7, 581.3 197.8, 575 194.4 M584.7 184.2 C584.4 191.1, 580.3 194.5, 572.9 195.7 M575.5 194.5 C560.7 197.7, 548.2 197, 518.1 197.8 M574.5 196.8 C556.8 195.1, 539.9 196.3, 516.3 196 M516 196 C506.7 196.2, 505.5 191.1, 501.9 186 M517.5 195.6 C506.6 198.3, 505.6 194.3, 502.8 185.8 M502.1 181.8 C505.2 177.2, 505.5 174.4, 502.8 158 M503.9 183.9 C505 176.3, 504.9 169.7, 505 155.5 M504 156 C503.8 147.1, 505.9 142.7, 515.5 143 M504.2 157.3 C502.8 150.1, 507 144.6, 517.8 142.9 M516 144 C516 144, 516 144, 516 144 M516 144 C516 144, 516 144, 516 144"/><text class="sk-t sk-b" x="545" y="176.8" font-size="20" text-anchor="middle">sat</text><path class="sk-f4" d="M26 236L78 236Q90 236 90 248L90 276Q90 288 78 288L26 288Q14 288 14 276L14 248Q14 236 26 236Z"/><path class="sk-l4" d="M25.1 233.8 C35.7 235.7, 47.8 237.8, 76.4 234.5 M26.5 235.1 C45.4 236.2, 65.5 236.9, 78.4 236.4 M78 236 C86.3 237.6, 90.8 241.8, 89.4 247 M79.3 236.4 C86.7 234.7, 91.3 240.1, 89.6 250 M91.7 248.4 C91.8 258.7, 89.1 263.3, 87.9 277.6 M89.3 247.2 C89.7 257.9, 90.3 266.5, 89.6 275 M90 276 C89.2 282.1, 84.9 287.5, 79.2 288.3 M88.6 274.1 C90.8 284.7, 86.5 285.5, 79.1 287 M78 287.4 C64 289.6, 53 288, 28.1 285.9 M77.9 288.7 C61 288, 43.4 288.3, 25.4 288.2 M26 288 C17.2 286.3, 15.5 285.9, 15.1 277.5 M24.2 287.7 C17 289.5, 11.5 286.1, 14.2 275.5 M15.4 275 C13.1 267.2, 14.7 254.8, 13.2 246.1 M14.6 276.5 C13.3 265.5, 14.3 255.4, 14.6 248.4 M14 248 C14.2 239.6, 17 235.4, 27.2 236.9 M14.6 248.6 C12.6 240.9, 20.4 234.2, 26.2 237.6 M26 236 C26 236, 26 236, 26 236 M26 236 C26 236, 26 236, 26 236"/><text class="sk-t sk-b" x="52" y="268.8" font-size="20" text-anchor="middle">mat</text><path class="sk-l4" d="M91.8 263.1 C100.8 260.2, 103.4 263.5, 121.8 263.1 M94.9 262.4 C104.4 262.1, 115.6 262.2, 122.8 262.1"/><path class="sk-l4" d="M122.3 262 C119.3 264, 117.4 265.4, 111.2 268.5 M121.7 261.9 C119.8 263.4, 117.3 264.6, 110.5 268.6"/><path class="sk-l4" d="M121.9 261.6 C119.9 260.9, 118 258.5, 110.2 256 M121.8 262.4 C119.4 260.2, 116.5 258.9, 110.7 255.1"/><path class="sk-f4" d="M128 248L290 224L290 300L128 276Z"/><path class="sk-l4" d="M126.4 250.1 C158.2 242.7, 191.3 236, 289.3 224.2 M127.9 248.2 C169.7 242.2, 213.3 236.3, 290 223.3 M289.6 225.9 C287.6 248, 289.1 277.3, 289 301.2 M289.2 223.1 C289.2 247.6, 288.9 273.6, 290.7 301 M290.7 301.5 C243.6 292.4, 197.1 289, 129 275.4 M290.8 299.5 C248 293.2, 208.5 286.6, 127 275.2 M129.8 275.2 C126.8 268.5, 129.3 261.4, 126.2 246.5 M128.8 277 C128.3 268, 127.9 260.6, 127.6 248.7"/><path class="sk-f4" d="M302 224L464 248L464 276L302 300Z"/><path class="sk-l4" d="M303.6 224.9 C334.3 229, 367.1 233.2, 464.7 246.4 M302.3 223.4 C346.8 228, 393.4 236.7, 464.5 247 M463.1 245.8 C465.4 259.6, 463.3 269.8, 462.3 274 M464.6 247.4 C464.5 258.3, 463.1 269.6, 464 276.3 M463.7 275.1 C413.8 284.4, 366.2 290.1, 302.8 301.2 M464.9 276.4 C426.9 282.3, 390.1 289.2, 301 300.4 M300.8 301.1 C300 272.5, 300.6 242.3, 303 223.3 M302 301 C301.5 281.8, 301.7 263.6, 301 224.7"/><path class="sk-l4" d="M470.3 261.8 C477.2 260, 482.9 260.5, 500 263 M470.7 262.8 C479.1 262.8, 488 262, 498.9 262.9"/><path class="sk-l4" d="M497.7 261.5 C495.5 263.9, 493.2 264.4, 486.5 268.4 M498.4 262 C494.3 264.4, 490.7 266.1, 486.6 268.9"/><path class="sk-l4" d="M497.2 262.7 C496 260.9, 493.6 259, 486.9 256 M497.7 261.7 C493.9 259.8, 489.9 257.5, 486.7 255.4"/><path class="sk-f4" d="M516 236L574 236Q586 236 586 248L586 276Q586 288 574 288L516 288Q504 288 504 276L504 248Q504 236 516 236Z"/><path class="sk-l4" d="M516.9 236.8 C525.9 235.6, 541.2 235.5, 575.6 236.1 M515.6 236.6 C538.3 235.9, 558.9 235.3, 574.1 236.1 M574 236 C580.3 237.5, 584.9 241.7, 584.5 248.8 M572.1 234.3 C580.4 235, 586.8 239.3, 584.6 248.1 M586.1 249.2 C586 254.8, 585.4 264.6, 586.9 277.3 M585.5 248.8 C585.4 256.3, 585.4 264.9, 586.5 275 M586 276 C585.6 285.1, 581.2 289.6, 571.9 287.6 M587.8 277.1 C587.9 284.1, 581.8 287.2, 574.6 285.8 M573.2 286.4 C559.5 286.3, 546.9 290, 518.1 286 M575 288.6 C560 289.1, 545.3 288, 515.5 287.1 M516 288 C507.7 286.4, 505.2 284.3, 503.3 277.3 M515.9 288.3 C505.8 287.5, 504.9 284.3, 501.7 274.5 M505.2 276.8 C503.6 268.1, 502.8 261.9, 502.2 246.2 M504.4 275.6 C504.6 266.9, 503.7 254.9, 502.9 247.4 M504 248 C503.5 240.2, 507.4 237.4, 515.4 236.5 M504.1 246.5 C506.4 240.4, 510.3 237.8, 517.1 237.3 M516 236 C516 236, 516 236, 516 236 M516 236 C516 236, 516 236, 516 236"/><text class="sk-t sk-b" x="545" y="268.8" font-size="20" text-anchor="middle">mat</text><text class="sk-t sk-b" x="128" y="26" font-size="20" text-anchor="middle">512</text><text class="sk-t sk-b" x="296" y="26" font-size="20" text-anchor="middle">2048</text><text class="sk-t sk-b" x="464" y="26" font-size="20" text-anchor="middle">512</text><text class="sk-t" x="300" y="336" font-size="20" text-anchor="middle">The same small network for every word.</text></svg><figcaption>In short: each word goes from 512 numbers to 2048 and back to 512, alone. In the wide middle, the ReLU sets negative numbers to 0.</figcaption></figure>

> [!DEFINITION] Linear transformation
> A multiplication by a matrix of learned weights, plus a learned vector called the **bias**: $$xW + b$$. It turns a vector of one size into a vector of another size. Each number of the output is a weighted sum of all the numbers of the input.

> [!DEFINITION] ReLU
> The function $$\max(0, x)$$: it keeps a positive number and changes a negative number to 0. Without a function like this between two linear transformations, the two would collapse into one: $$(xW_1 + b_1)W_2 + b_2 = x(W_1W_2) + (b_1W_2 + b_2)$$.

Equation 2 reads from the inside out. Multiply the vector $$x$$ by $$W_1$$ (512 × 2048) and add $$b_1$$: now there are 2048 numbers. Apply the ReLU: each negative number becomes 0. Multiply by $$W_2$$ (2048 × 512) and add $$b_2$$: we are back to 512 numbers.

$$
\text{FFN}(x) = \max(0,\ xW_1 + b_1)\,W_2 + b_2
$$

A tiny example with 2 numbers in and 3 in the middle. Let $$x = (1, 2)$$ and

$$
W_1 = \begin{pmatrix} 1 & 0 & -1 \\ 0 & 1 & 1 \end{pmatrix},\quad b_1 = (0, -3, 0),\quad
W_2 = \begin{pmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{pmatrix},\quad b_2 = (0, 0)
$$

Then $$xW_1 = (1, 2, 1)$$, and with $$b_1$$ we get $$(1, -1, 1)$$. The ReLU changes the $$-1$$ to $$0$$: $$(1, 0, 1)$$. Multiply by $$W_2$$: $$1 \times (1, 0) + 0 \times (0, 1) + 1 \times (1, 1) = (2, 1)$$. The middle unit with a negative value had no effect on the output. This on and off switching is what makes the network more than a linear map.

Our script checks the shapes and the "separately" claim in the released model:

```text
  W1 (512, 2048)  b1 (2048,)  W2 (2048, 512)  b2 (512,)
  one token: 512 -> 2048 -> 512
  max |each token alone - whole sentence at once| = 5.72e-05
  hidden units near zero (|h| < 0.001) for this sentence: 0.2% (Marian uses swish, the paper uses ReLU)
```

We ran the network on each token alone and on all 12 tokens at once. The results agree to about 0.00006, the size of rounding differences in 32-bit numbers. So the feed-forward network never mixes tokens: only attention does that.

The last line shows one difference from the paper. MarianMT uses the **swish** function, also called SiLU, in place of ReLU. It is $$x \cdot \text{sigmoid}(x)$$, where $$\text{sigmoid}(x) = 1/(1 + e^{-x})$$ lies between 0 and 1. For $$x = -2$$ the sigmoid is 0.119, so swish gives −0.238. Swish is close to 0 for negative inputs but not exactly 0. So only 0.2% of the hidden numbers are near zero here; with ReLU, many would be exactly zero.

The feed-forward network is small in idea but large in weights. Our script counts them:

```text
  encoder layer: attention 1,050,624  feed-forward 2,099,712  layer norms 2,048  total 3,152,384
  feed-forward share of an encoder layer: 66.6%
```

Check the feed-forward count by hand: $$512 \times 2048 + 2048 + 2048 \times 512 + 512 = 2{,}099{,}712$$. Attention has four matrices of 512 × 512 plus their biases: $$4 \times 262{,}656 = 1{,}050{,}624$$. So two thirds of each encoder layer is the feed-forward network, not attention.

### The feed-forward network in code

Equation 2 becomes two lines of code. We pass the activation function as an argument, so that we can try both swish and ReLU:

```python
def swish(z):
    return z * torch.sigmoid(z)                              # Marian's activation; the paper uses max(0, z)


def ffn(x, W1, b1, W2, b2, act):
    """Method 1: FFN(x) = act(x W1 + b1) W2 + b2, applied to every token with the same weights."""
    hidden = act(x @ W1 + b1)                                # (1, n, 512) @ (512, 2048) -> (1, n, 2048)
    return hidden @ W2 + b2                                  # (1, n, 2048) @ (2048, 512) -> (1, n, 512)
```

Now we take the weights from the model. Here is the detail that confuses almost everyone the first time. `nn.Linear` stores its weight with the shape (out, in), so `fc1.weight` is (2048, 512). The paper writes $$x W_1$$ with $$W_1$$ of the shape (512, 2048). So the paper's $$W_1$$ is the transpose, `.T`:

```python
W1, b1 = L0.fc1.weight.T, L0.fc1.bias                        # nn.Linear stores (out, in); the paper's W1 is (in, out)
W2, b2 = L0.fc2.weight.T, L0.fc2.bias
with torch.no_grad():
    s = L0.self_attn_layer_norm(x0 + L0.self_attn(x0)[0])    # the FFN input in layer 1: (1, 12, 512)
    f_ours = ffn(s, W1, b1, W2, b2, swish)
    f_lib = L0.fc2(L0.activation_fn(L0.fc1(s)))              # Method 2: two nn.Linear layers and SiLU
    f_relu = ffn(s, W1, b1, W2, b2, torch.relu)
    hid_relu = torch.relu(s @ W1 + b1)
```

The input `s` is the real input of the feed-forward network in layer 1: the 12 token vectors after attention and the first Add & Norm. **Method 2** is the library's path: `fc1`, the activation and `fc2`.

```text
== 4. position-wise feed-forward network
  W1 (512, 2048)  b1 (2048,)  W2 (2048, 512)  b2 (512,)
  x (1, 12, 512) -> x W1 + b1 (1, 12, 2048) -> act -> times W2 + b2 (1, 12, 512)
  max |ours (swish) - library fc1, SiLU, fc2| = 7.63e-06
  swish(z) = z * sigmoid(z): swish(-2) = -0.238, swish(0) = 0, swish(2) = 1.762
  with ReLU in place of swish: 93.2% of the 2048 hidden numbers are exactly 0; output changes by up to 1.59
```

Follow the shapes of the second line. The 12 vectors of 512 numbers become 12 vectors of 2048 numbers, and then 12 vectors of 512 again. The 12 never changes, because the network never mixes tokens. Our code and the library agree to about $$8 \times 10^{-6}$$, which is rounding in a sum of 2048 products.

The last two lines show how swish differs from ReLU. Swish lets a small negative value through: $$\text{swish}(-2) = -0.238$$, where ReLU gives 0. For large inputs, the two are close: $$\text{swish}(2) = 1.762$$, against 2.

If we put ReLU into this layer, 93.2% of the hidden numbers of the 12 tokens become exactly 0. So on average, few of the 2048 units are "on" for a token. The output of the layer then changes by up to 1.59. That is a different computation, so released weights should run with the activation that they were trained with. With ReLU in this one layer, our test sentence still got the same translation. One sentence does not show how much quality is lost.

## Embeddings and the shared matrix {§3.4}

> [!PAPER] · §3.4
> [![Section 3.4, Embeddings and Softmax, with learned embeddings, predicted next-token probabilities, share the same weight matrix between the two embedding layers and the pre-softmax linear transformation, and multiply those weights by the square root of d_model highlighted](/img/papers/transformer/p2-embeddings.png)](/img/papers/transformer/p2-embeddings.png)
>
> **What it says:** the model uses "learned embeddings" to turn tokens into vectors of $$d_{\text{model}}$$ numbers, and a linear layer and softmax to give "predicted next-token probabilities". It shares "the same weight matrix between the two embedding layers and the pre-softmax linear transformation". In the embeddings, it multiplies "those weights by √dmodel".
>
> **What it means:**
>
> An embedding is a table with one row for each token of the vocabulary. Each row is a vector of 512 learned numbers. To read the token with id 12064 ("cat"), the model takes row 12064. Training moves the rows so that tokens with similar uses get similar vectors.
>
> At the top of the decoder, the model must do the reverse. It has a vector of 512 numbers and must give a score to each token of the vocabulary. The paper uses the same table for this. The score of a token is the dot product of the decoder vector with that token's row. So a vector that points the way of the "Katze" row gives a high score to "Katze". (The length of a row counts too.)
>
> One table does three jobs: the encoder input, the decoder input and the output scores. This needs a vocabulary that both languages share, which [the paper builds in Section 5](part-5-training.md). The saving is large, as our numbers show.

> [!DEFINITION] Embedding
> A learned table that maps each token id to a vector. The table has one row per token in the vocabulary and $$d_{\text{model}}$$ columns.

> [!DEFINITION] Softmax
> A function that turns a list of scores into probabilities. It takes $$e$$ to the power of each score and divides each result by their sum. The outputs are positive and add up to 1, and the largest score gets the largest probability.

Our model shares the table in the same way:

```text
  shared embedding matrix   58,101 x 512 = 29,747,712
  encoder embedding is the shared matrix: True; decoder embedding: True; output layer: True
  without sharing: 3 x 29,747,712 = 89,243,136 numbers; with sharing: 29,747,712
```

The script checked that the three layers point to the same memory, not to three equal copies. Sharing saves about 59.5 million numbers. The script counts 74,410,496 numbers in the whole model, so the shared table alone is 40% of it. Of these, $$2 \times 512 \times 512 = 524{,}288$$ are two fixed tables of positions. The trained weights are 73,886,208: the table and the twelve layers.

For comparison, Table 3 of the paper gives 65 million weights for its base model. Its vocabulary of about 37,000 tokens is smaller than Marian's 58,101.

### Why multiply by $$\sqrt{d_{\text{model}}}$$?

The paper gives no reason for the scale, so here is our reading. The embedding and the position vector are added. If one of them is much larger than the other, the sum is mostly that one.

In our model, the rows of the table are small, and the position vectors are not:

```text
  embedding row norm: median 1.08  (min 0.00, max 2.21)
  times sqrt(512) = 22.63: median 24.5
  position vector norm: 16.00 at pos 0, 16.00 at pos 10, sqrt(256) = 16
```

A row has a typical length of 1.08. A position vector always has the length 16, because it holds 256 pairs of $$\sin$$ and $$\cos$$, and each pair gives $$\sin^2 + \cos^2 = 1$$. Without the scale, the word would be a whisper next to its position. With $$\sqrt{512} = 22.63$$, the word has a typical length of 24.5 and the position 16. The word now leads, and the position is still clearly present. The row with length 0.00 belongs to the token `<pad>`.

Marian also starts its decoder with this token. So the first input of the decoder is a word vector of zeros plus the vector of position 0.

The shared table explains why the rows are small. The same rows also make the output scores, and large rows would give extreme scores. So the table stays small, and the scale is applied only where the table is used as an embedding.

### The embedding and the output layer in code

The embedding is a table lookup. In PyTorch, `E[ids]` picks one row of `E` for each id. With ids of the shape (1, 12), it gives the shape (1, 12, 512). Then we multiply by $$\sqrt{512}$$:

```python
def embed(ids, E):
    """Method 1: pick one row of the table E for each token id, then scale by sqrt(d_model)."""
    rows = E[ids]                                   # (1, n) ids -> (1, n, d_model) vectors
    return rows * math.sqrt(d_model)                # sqrt(512) = 22.627


E = model.model.shared.weight                       # (58101, 512): one row per vocabulary token
with torch.no_grad():
    x_ours = embed(ids, E)
    x_lib = enc.embed_tokens(ids) * enc.embed_scale  # Method 2: nn.Embedding, then Marian's scale
```

```text
== 1. embedding: row lookup times sqrt(d_model)
  table E (58101, 512), ids (1, 12) -> vectors (1, 12, 512)
  row 12064 ("▁cat") first 4 numbers: [0.0251, 0.0315, -0.0259, 0.0201]
  after the scale x 22.627:          [0.5674, 0.7125, -0.5864, 0.4555]
  max |ours - library| = 0.00e+00
```

The row of "cat" starts with 0.0251, 0.0315, and so on: small numbers, as the median length of 1.08 suggests. The scale makes them 0.5674, 0.7125. Our lookup equals the library's `nn.Embedding` exactly, because `nn.Embedding` is this lookup and nothing more.

Now the other end of the model. The decoder's last layer gives one vector of 512 numbers for each German position. The output layer must turn each one into 58,101 scores. With the shared table, this is a product with the transposed table, $$h E^\top$$, plus a bias:

```python
de_ids = tok(text_target=['Die Katze saß auf der Matte, weil sie müde war.'], return_tensors='pt')['input_ids']
with torch.no_grad():
    out = model(input_ids=ids, labels=de_ids, output_hidden_states=True)
    top = out.decoder_hidden_states[-1]                       # (1, m, 512): the last decoder layer
    logits_ours = top @ E.T + model.final_logits_bias         # (1, m, 512) @ (512, 58101) -> (1, m, 58101)
```

```text
== 8. the output layer reuses the embedding table
  decoder vectors (1, 14, 512) @ E^T (512, 58101) -> logits (1, 14, 58101)
  max |ours - model logits| = 0.00e+00
  position 0 (after the start token), top 3: ▁Die 0.768, ▁Der 0.033, ▁Sie 0.015
  position 1: the row of ▁Katze gets score rank 1 of 58,101
```

Follow the shapes. The decoder gives 14 vectors, one for each German token. Each vector times $$E^\top$$ (512 × 58,101) gives 58,101 scores. The result has the shape (1, 14, 58101), and it equals the model's own logits exactly. MarianMT adds one small extra: `final_logits_bias`, a bias of one number per token. The paper does not mention one.

The score of a token is the dot product of the decoder vector with that token's row of $$E$$, plus the token's bias. At position 0, after the start token, "Die" gets the highest score: the softmax gives it 0.768. Without the bias it would get only 0.414, so this small extra matters. At position 1, the row of "Katze" gets the highest score of all 58,101 rows. 

"cat" and "Katze" are different tokens, so they have different rows of the one table. What is shared is each token's own row. The row that says "Katze" when the decoder reads the word is also the row that scores "Katze" when the decoder writes. This is the meaning of tied weights.

> [!TIP] Try it yourself
> Use the small network of this page with $$x = (3, 1)$$. What comes out?
>
> <details><summary>Show the answer</summary>
>
> $$xW_1 = (3, 1, -2)$$. Add $$b_1 = (0, -3, 0)$$: $$(3, -2, -2)$$. The ReLU gives $$(3, 0, 0)$$. Times $$W_2$$, the output is $$(3, 0)$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **The feed-forward network works on each token alone:** 512 numbers to 2048, a ReLU, and back to 512.
> - **It holds two thirds of the weights** of an encoder layer, 2,099,712 of 3,152,384.
> - **One table, three jobs.** The same matrix is the encoder embedding, the decoder embedding and the output layer. In our model this saves about 59.5 million numbers.
> - **The scale $$\sqrt{512} = 22.63$$** lifts the small rows of the table (typical length 1.08) above the position vectors (length 16).

## Check yourself

<details><summary>Why does the network need the ReLU?</summary>

Without it, the two steps would act like one matrix and one bias. The second step would add nothing new.

</details>

<details><summary>What does "position-wise" mean?</summary>

The same network, with the same weights, runs on each token alone. Only attention mixes tokens.

</details>

<details><summary>How can one table both read and write words?</summary>

To read, the model takes the row of a token. To write, it compares its vector with every row, and the best match gets the highest score.

</details>

**Next:** the model still cannot tell the order of the words, and [waves repair that](tr-word-order-from-sines.md).

## The paper and the code

`tx_part2.py` counts the weights. `tx_part2_scratch.py` holds `ffn` and `embed`. `tx_part2_checks.py` makes the tests with ReLU and without the bias.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §3.3 and §3.4 · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


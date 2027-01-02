---
title: "From Scores to Sentences: Averaging and Beam Search"
description: "The best next word is not always the start of the best sentence. Checkpoint averaging, greedy decoding and beam search, in code and equal to the library."
part: 6.2
covers: "§6.1 (checkpoint averaging, beam search, length penalty)"
date: 2026-10-18
tags: [transformer, attention, machine-translation, bleu, nlp]
---

You walk through a city and always take the street that looks best at the corner. You may end at a wall. A friend keeps four routes in mind and drops a route only when four others look better.

A trained **Transformer** gives a probability for each possible next word, and nothing more. Somebody must turn these numbers into a sentence. This page shows the two habits of the paper. It averages the last saved copies of the network. And it writes with a **beam**, the four routes of your friend.

## Averaged checkpoints and beam search

> [!PAPER] · §6.1
> [![The paragraph on checkpoint averaging and decoding, with averaging the last 5 checkpoints, beam size of 4, length penalty alpha = 0.6 and input length + 50 highlighted](/img/papers/transformer/p6-averaging.png)](/img/papers/transformer/p6-averaging.png)
>
> **What it says:** "For the base models, we used a single model obtained by averaging the last 5 checkpoints, which were written at 10-minute intervals." The translations use "beam search with a beam size of 4 and length penalty α = 0.6", and the output may be at most "input length + 50" tokens long.
>
> **What it means:**
>
> A **checkpoint** is a copy of all the weights, saved during training. Near the end of training, the weights still move a little from step to step. They are like the needle of a scale that shakes around the true weight. Average five readings of the needle and you get closer to the true value. Here the "readings" are five copies of the network, saved 10 minutes apart, and the average is taken weight by weight.
>
> A tiny example: one weight has the values 0.50, 0.54, 0.46, 0.52 and 0.48 in the five checkpoints. The averaged model uses 0.50. This costs nothing at test time: the result is still one network of the same size. The big models average the last 20 checkpoints.
>
> The second half of the paragraph is about how the trained model writes a sentence. The next definition explains beam search, and the length penalty comes after it.

> [!DEFINITION] Beam search
> A way to pick the output sentence one token at a time. **Greedy** decoding keeps only the single best word at each step. Beam search with a beam size of 4 keeps the 4 best partial sentences at each step. It extends each of them and again keeps the best 4. At the end it returns the best complete sentence.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="Greedy decoding keeps one sentence and cannot go back. Beam search keeps several open sentences, so a better ending can still win."><text class="sk-t sk-c2 sk-b" x="16" y="30" font-size="22" text-anchor="start">greedy: keep 1</text><path class="sk-f0" d="M26 48L212 48Q224 48 224 60L224 92Q224 104 212 104L26 104Q14 104 14 92L14 60Q14 48 26 48Z"/><path class="sk-l0" d="M23.8 46.6 C65.1 49.6, 100.5 49.3, 210.3 46.6 M25.4 47.8 C90 50.1, 156.7 50.1, 211.9 47.2 M212 48 C219.1 46.6, 223.7 51.7, 224.5 61.7 M212.7 48.6 C222.4 47.5, 224.5 51.7, 224.7 62.2 M224 61.9 C224.6 71.7, 225.2 79.9, 223.6 94 M223.3 60.1 C223 69.1, 224.3 76.4, 224.4 92.9 M224 92 C222.6 99.7, 219.1 103.9, 210.7 106.2 M225.3 92.6 C222.9 98.7, 217.5 105, 209.7 101.7 M212.2 103.5 C145.1 106.2, 74.6 104.5, 28.2 105.3 M211 105 C167.4 103.2, 121.5 103.6, 27 103.8 M26 104 C19.6 105.8, 16 99.5, 12.3 90.6 M27.5 102.3 C18.5 106.1, 13 101.1, 16.3 93.2 M13.6 93.7 C16.1 79.6, 15.7 72.7, 14.4 61.3 M13.5 90.9 C13.4 79.4, 13.9 68.6, 14.3 60.6 M14 60 C14.7 53.7, 18.5 46.4, 27.3 46 M14.8 61.6 C15.5 51.3, 18.8 48.8, 27.6 49.7 M26 48 C26 48, 26 48, 26 48 M26 48 C26 48, 26 48, 26 48"/><text class="sk-t" x="119" y="82.8" font-size="20" text-anchor="middle">... die Ensembles</text><path class="sk-l2" d="M230.9 77.9 C242.6 74.7, 258.1 75.6, 295.6 77.3 M229.8 75 C255 75.1, 278.6 76.7, 296.4 74.9"/><path class="sk-l2" d="M295.9 76.3 C294.2 76.7, 291.2 78.8, 285.2 82.5 M296.1 76.1 C291.6 78.4, 287.6 81.3, 285.2 83"/><path class="sk-l2" d="M295.4 75.9 C293.3 75.2, 291.7 73.5, 284.1 70 M296.2 75.9 C293.4 74.2, 291.2 72.9, 284.5 69.5"/><path class="sk-f2" d="M314 48L410 48Q422 48 422 60L422 92Q422 104 410 104L314 104Q302 104 302 92L302 60Q302 48 314 48Z"/><path class="sk-l2" d="M315.6 46.5 C333.7 48.6, 354.4 48.8, 409.2 48.3 M315 49 C337.5 48.1, 360.1 47.8, 409.6 48.3 M410 48 C419.1 49, 422.8 52.1, 424 62 M411.7 47.7 C416 49.3, 420.6 50.7, 424.5 59.1 M423.2 59.8 C422.3 68.3, 421.4 76.1, 423.9 93.9 M423 60.8 C422.3 69, 422.1 78.2, 421.3 91.2 M422 92 C419.9 102, 419.7 103.8, 409.2 104.9 M422.7 93 C420.3 100.1, 419.1 106.4, 411.4 104 M408.4 102.6 C382.9 106.9, 361.5 106.1, 316.2 102.8 M410.9 105 C372.6 105, 336.6 104.1, 313.3 104.3 M314 104 C305.4 102.5, 303.9 101.7, 300 92.9 M315.7 102.6 C308.2 102.9, 299.7 100.3, 299.8 93.8 M301.9 94 C301 79.7, 301 68.3, 304 58.9 M302.2 91.2 C301.4 86, 301.6 78.4, 302.8 59.7 M302 60 C300 51.5, 306.2 49.2, 313.5 49.2 M300.1 58.8 C302.9 51.6, 305.1 49.3, 314.3 45.7 M314 48 C314 48, 314 48, 314 48 M314 48 C314 48, 314 48, 314 48"/><text class="sk-t sk-b" x="362" y="82.8" font-size="20" text-anchor="middle">noch</text><text class="sk-t" x="440" y="83" font-size="20" text-anchor="start">no way back</text><path class="sk-l0 sk-dash" d="M16.1 136.7 C128.8 137.7, 242.9 138.2, 584.2 135.4 M15.7 136.1 C161.7 135.8, 307.1 135.4, 584 136"/><text class="sk-t sk-c3 sk-b" x="16" y="176" font-size="22" text-anchor="start">beam search: keep the best few</text><path class="sk-f0" d="M26 252L212 252Q224 252 224 264L224 296Q224 308 212 308L26 308Q14 308 14 296L14 264Q14 252 26 252Z"/><path class="sk-l0" d="M25.1 252.6 C63 249.5, 101.2 252.1, 213.9 253.2 M25.5 251.4 C77.3 253.6, 128.3 252, 212.5 251.8 M212 252 C222.1 252, 225.4 254.1, 222.4 264 M212 251.2 C220.9 251.7, 224.2 256.8, 222.3 261.6 M225.8 265 C224.6 271.6, 225.1 280.2, 222.7 297.9 M224.8 263 C223.4 276.2, 223.6 288.5, 225 295.4 M224 296 C225.9 302.7, 220.8 307.8, 211.4 308.3 M224.5 297.2 C221.9 302.3, 220.4 308.5, 212.7 306.6 M211.7 308.4 C155.6 306, 96.3 307.8, 28.1 307.8 M211.7 308.9 C165.1 309, 119.9 308.5, 25.6 308.6 M26 308 C18.4 307, 15.8 302.5, 14 295.9 M25.6 306.7 C16 310.4, 13.5 303.9, 14.7 298.2 M11.9 296 C13.3 286.9, 15.6 276.5, 12.3 263.9 M13.4 296.5 C13.7 287.9, 13.7 280.8, 13.9 263.2 M14 264 C12.8 256.6, 15.9 250.2, 24.6 252.6 M13 265.7 C14.7 258.3, 18.8 253.6, 28.2 250.2 M26 252 C26 252, 26 252, 26 252 M26 252 C26 252, 26 252, 26 252"/><text class="sk-t" x="119" y="286.8" font-size="20" text-anchor="middle">... die Ensembles</text><path class="sk-l3" d="M227.8 267.4 C245.2 257.9, 254.7 253.3, 294.8 225.4 M229.9 268.8 C248.9 256.7, 269.8 244.2, 297 225.5"/><path class="sk-l3" d="M296.3 225.4 C294.5 228.9, 293.5 229.9, 290.2 238.4 M296.1 226 C294.4 229.8, 292.1 233.3, 289.9 237.4"/><path class="sk-l3" d="M295.9 226.6 C293.7 226.3, 291.2 225.5, 283.5 226.4 M296.2 225.7 C291.6 226.1, 287.3 226.6, 282.9 226"/><path class="sk-l3" d="M228.4 280.4 C241.6 280.2, 254.7 278.9, 294.4 278.5 M231.1 280.5 C253.4 280.4, 277.3 280.7, 296.1 280.9"/><path class="sk-l3" d="M296.6 279.7 C293.9 281, 291.5 282.3, 284.7 287.1 M295.7 279.9 C292.1 282.5, 287.7 285, 285.1 286.9"/><path class="sk-l3" d="M296.1 279.3 C294.5 277.9, 292.1 277, 285.2 273.1 M295.9 279.6 C293.9 278.4, 291.3 277.5, 285.2 273.4"/><path class="sk-l0 sk-dash" d="M229.1 293.4 C243 303.8, 255.3 311.4, 293.9 342 M230 292.3 C245 302.4, 261 314, 295.3 340.1"/><path class="sk-l0" d="M295.2 340.1 C293.9 340, 290.9 339.4, 282.8 339 M296.1 339.8 C292.5 339.3, 289.5 339, 283 338.8"/><path class="sk-l0" d="M296.3 339.7 C294.5 337.4, 294.6 335.2, 291.1 327.5 M296.3 340.3 C294.9 337.1, 293.6 333.7, 291 327.9"/><path class="sk-f3" d="M314 196L410 196Q422 196 422 208L422 236Q422 248 410 248L314 248Q302 248 302 236L302 208Q302 196 314 196Z"/><path class="sk-l3" d="M313.7 194 C333.9 193.8, 351.4 195.4, 411.9 197.1 M313 196.1 C342.1 196.9, 369.9 195.7, 410.7 195.2 M410 196 C416.3 195.3, 421.7 201.4, 419.9 206.6 M410.3 197.3 C418 197.8, 420.1 201, 419.8 208 M422.5 206 C423.2 217.4, 422.1 230.9, 422 237.7 M421.8 208.7 C421.3 215.7, 421.1 224.8, 422.6 236.7 M422 236 C422 244.1, 418.7 247.6, 410.7 249.5 M421.1 238.1 C423.4 243.3, 419.9 249.3, 412.4 249.8 M411.8 248.3 C378.6 248.4, 345.4 245.9, 316.1 248.3 M410.2 248.8 C371.5 246.4, 334 248, 315 247.7 M314 248 C307.4 249.6, 303.6 243.6, 303.4 235.2 M312 247.4 C308.3 247.6, 300.8 241.8, 301.6 234.8 M303.1 234.6 C300.5 227, 301.7 218.8, 304.1 208.5 M301.9 236.2 C302.1 227.4, 301.2 218.1, 302.1 207.1 M302 208 C300.5 201.8, 305.3 196.9, 312.6 198.1 M300.9 207 C301.2 200.6, 305 193.7, 315.5 196.6 M314 196 C314 196, 314 196, 314 196 M314 196 C314 196, 314 196, 314 196"/><text class="sk-t" x="362" y="228.8" font-size="20" text-anchor="middle">noch</text><path class="sk-f3" d="M314 256L410 256Q422 256 422 268L422 296Q422 308 410 308L314 308Q302 308 302 296L302 268Q302 256 314 256Z"/><path class="sk-l3" d="M312.4 257.2 C331.4 258.3, 353 256.7, 408.8 255.4 M313.4 255.3 C343.5 257.4, 373 257.8, 409 255 M410 256 C419 254.8, 422 260.4, 420.2 267.8 M409.5 257.1 C419.4 254.5, 423.4 262.1, 420.3 267.2 M422.8 266.6 C421.2 278.5, 420.7 287.3, 420.4 297.6 M422.8 268.9 C422.3 274.3, 422.3 281.9, 421.2 295.7 M422 296 C424 302.5, 418.2 309.8, 410.8 307 M421 296 C420.7 304.9, 417 308.3, 409.6 309.1 M410.2 309.2 C375.5 306.4, 341.6 307.4, 316.1 308.8 M409.5 308.8 C387.6 307.3, 365.2 308, 314 307.8 M314 308 C308 307.7, 303.5 302, 302.2 294.7 M313.2 307.5 C303.7 306.8, 301.7 301.6, 303 297.5 M302.1 295.8 C302.9 286.3, 300.8 278.4, 300.1 269 M302.6 296.8 C301.9 290.3, 302 283, 301.6 267.9 M302 268 C301 257.9, 306.3 257.7, 314.3 255.6 M301.3 266.3 C301.1 259.4, 308.4 256.4, 313.9 254.4 M314 256 C314 256, 314 256, 314 256 M314 256 C314 256, 314 256, 314 256"/><text class="sk-t" x="362" y="288.8" font-size="20" text-anchor="middle">immer</text><path class="sk-f0" d="M314 318L410 318Q422 318 422 330L422 352Q422 364 410 364L314 364Q302 364 302 352L302 330Q302 318 314 318Z"/><path class="sk-l0 sk-dash" d="M315.6 318.1 C333.2 320.4, 354.6 320, 410.2 320 M313.8 318.7 C347.1 317.4, 378.3 317.1, 409.4 318.9 M410 318 C417.3 316.3, 422.3 321.4, 420.6 331 M408.6 318.8 C415.8 318.3, 421.7 320, 420.7 328.4 M423.1 329.2 C423.5 335.8, 423.8 342.8, 423.2 353.6 M421.5 331.1 C422.7 335.8, 422.9 340.6, 422.1 352.9 M422 352 C421.6 361.3, 417.8 363.6, 410.9 364.9 M420.8 349.9 C423.1 362.5, 419.2 363.4, 411.8 364.4 M408.7 366 C372.5 363, 333.4 363.1, 316.1 365.3 M408.9 364.8 C384.5 364.2, 358.1 364.1, 313.1 363.9 M314 364 C304.1 366.1, 303.5 360.7, 301.1 350.1 M314.3 363.6 C304.1 362, 302.7 362.5, 304.4 351.1 M301.1 353 C300.8 347.4, 300 341.3, 300.4 331.5 M301.1 351.2 C302.5 343.5, 301.4 336.9, 301.2 330.8 M302 330 C301.4 320.5, 307.3 316, 316.1 319.5 M301.7 332 C300.9 320.2, 306.7 316, 312.3 319.1 M314 318 C314 318, 314 318, 314 318 M314 318 C314 318, 314 318, 314 318"/><text class="sk-t sk-cq" x="362" y="347.8" font-size="19.5" text-anchor="middle">others</text><path class="sk-l3 sk-thick" d="M428.3 281 C437.1 282.1, 441.8 283, 465.5 282.2 M428.1 281.9 C441.3 282.1, 452.7 281.2, 463.9 282.6"/><path class="sk-l3" d="M463.7 281.2 C461.5 283.1, 459.9 285.1, 452.3 288.2 M464.2 281.7 C459.7 284.5, 455.7 287.2, 453 288.8"/><path class="sk-l3" d="M463.2 282.4 C462.2 280.2, 458.9 280, 452.8 275.7 M464.3 282.2 C459.3 279.2, 454.9 276.5, 453.2 275.3"/><path class="sk-f3" d="M482 252L574 252Q586 252 586 264L586 300Q586 312 574 312L482 312Q470 312 470 300L470 264Q470 252 482 252Z"/><path class="sk-l3 sk-hatch" d="M473.1 254.9 C473.1 254.9, 473.1 254.9, 473.1 254.9 M473.1 254.9 C473.1 254.9, 473.1 254.9, 473.1 254.9 M471.4 267.9 C475.2 264.6, 478.9 262.7, 483.6 253.9 M473.9 269.2 C476.6 264.2, 479.9 260.8, 485.3 255.2 M474.3 281.7 C482.6 275, 487.5 262.6, 496.3 253.3 M473.2 283.1 C477.8 276.2, 483.5 269.4, 496.6 254.9 M475.3 294 C483.4 284.8, 496.3 269.3, 509.6 253.3 M473.6 295.4 C480.9 287.1, 490 276.5, 508.3 255.6 M471.7 309.8 C491.3 288.3, 506 268.3, 520.7 256.2 M473.6 308.9 C489.5 292.8, 504.8 273.8, 521.4 254.6 M484 311.5 C497.2 297.9, 504.2 284.1, 530.5 253 M484.3 308.7 C495.3 297, 508 286.1, 533.5 254.1 M499.4 310 C507.1 294.8, 520.8 281.9, 545.8 255.3 M497.1 309.5 C515.4 288.7, 532.7 268.8, 544.7 254.8 M507.7 307.9 C519.9 293.6, 533.4 281.2, 558.7 252.6 M508.9 308.1 C523.4 292.4, 537.2 277, 556.3 254.7 M521.2 310.1 C535.9 292.8, 548.6 278.7, 568.2 256.2 M520.2 309.9 C532 298.2, 542.6 287.3, 568.1 254.5 M533.4 311.3 C544.2 296.4, 552.7 283.9, 580.3 253.4 M533.7 310.3 C549.3 290.9, 563.7 271.7, 581.1 255.8 M543.8 310.2 C553.6 298.7, 565.4 290.6, 586.8 259.6 M545.5 309.2 C561.5 289.2, 578.7 271.7, 587.8 258.8 M556.1 310.1 C568.7 295, 582.9 279.9, 587.4 272 M557.2 310.1 C569.7 295.1, 581.7 279.9, 589.1 273.9 M570.3 307.5 C575.8 299.1, 585.7 291.1, 587 287.7 M568.2 308.8 C574.2 304.4, 578.1 298.3, 587.8 287 M579.9 308.8 C582.4 307.1, 585.7 303.5, 588.8 301.5 M580.7 308.7 C583.6 306.4, 586.1 303.1, 588.7 300.6"/><path class="sk-l3" d="M481.7 250.8 C500.9 254.1, 520.1 251, 572 253.9 M481.5 253 C504.3 251.4, 525.8 252.4, 573.5 251.5 M574 252 C581.7 252.1, 587.7 254.9, 586.6 262.1 M572.8 251.7 C581.9 250.8, 587.1 254.2, 587 263.6 M584.2 266.1 C585.1 272.8, 584.6 284.4, 587.8 301.5 M586.1 263.7 C585.9 278.3, 586.9 291.1, 585.9 300.5 M586 300 C586.8 310, 583.9 313.7, 575.5 313.5 M584.2 300.6 C583.8 308.5, 584 311.8, 571.6 314 M573.7 314 C546 310.4, 519.2 310.6, 484.1 311.4 M574.2 312.7 C553.2 312.3, 530.9 312.2, 482.9 312.6 M482 312 C474.8 313.2, 471.4 309.3, 471.9 300 M483.7 311.9 C474.3 311.1, 470.3 309.5, 469.4 302.5 M468.4 298.1 C468 291.4, 468.8 282.3, 470.3 263.6 M470.5 300.2 C470.1 290.2, 469.7 278.1, 469.3 264.8 M470 264 C471.5 257.3, 476 253.5, 484.1 249.9 M471.9 262.4 C468.2 258.4, 476.4 253.1, 482.5 251.8 M482 252 C482 252, 482 252, 482 252 M482 252 C482 252, 482 252, 482 252"/><text class="sk-t sk-b" x="528" y="276" font-size="20" text-anchor="middle">immer</text><text class="sk-t sk-b" x="528" y="301.6" font-size="20" text-anchor="middle">noch</text><path class="sk-l3 sk-thick" d="M517.1 227.1 C518.4 227.6, 520.2 228.2, 525.1 234.1 M517.9 226.1 C519.8 227.7, 522.4 230, 525.5 233.6"/><path class="sk-l3 sk-thick" d="M527.1 234.9 C528 229.6, 531.3 225.4, 540.7 214.4 M525.8 233.4 C528.6 227.7, 533.5 224.5, 540.5 215"/><path class="sk-lbad sk-thick" d="M437.3 330.8 C442.3 332.7, 446 336.8, 457 350 M437.7 331.8 C443.1 337.4, 449 342, 455.9 349.9"/><path class="sk-lbad sk-thick" d="M454.1 329.6 C450.6 336.3, 446.8 337.3, 435.9 348.3 M456 331 C448.9 337.5, 443 341.9, 436.2 349.7"/><text class="sk-t" x="300" y="402" font-size="20" text-anchor="middle">The best whole sentence wins, not the best next word.</text></svg><figcaption>In short: greedy decoding keeps one sentence, and beam search keeps the best few. The example comes from our own run on this page.</figcaption></figure>

Beam search compares sentences by their log probability: the sum of the logs of the probability of each word. Logs are easier to handle than products of many small numbers, and the order stays the same.

Why keep more than one? Say the first word can be A with probability 0.6 or B with 0.4. After A, the best next word has 0.5, and after B it has 0.9. Greedy takes A and gets $$0.6 \times 0.5 = 0.30$$. A beam of two also keeps B and finds $$0.4 \times 0.9 = 0.36$$.

There is one trap. Each new word adds a negative number (or zero), so the score of a sentence falls as it grows. Without a fix, beam search tends to prefer short translations. The length penalty from the GNMT paper divides the score by a factor that grows with the length $$|Y|$$:

$$
\text{score}(Y) = \frac{\log P(Y \mid X)}{\text{lp}(Y)}, \qquad \text{lp}(Y) = \frac{(5 + |Y|)^{\alpha}}{(5 + 1)^{\alpha}}
$$

Here $$X$$ is the source sentence, $$Y$$ a candidate translation, and $$\alpha$$ sets the strength of the penalty. With $$\alpha = 0$$ there is no correction. A tiny example with $$\alpha = 0.6$$: a short candidate of 4 tokens has $$\log P = -2.0$$, and a long one of 8 tokens has $$\log P = -2.4$$. The factors are $$(9/6)^{0.6} = 1.275$$ and $$(13/6)^{0.6} = 1.590$$. The scores become $$-2.0 / 1.275 = -1.568$$ and $$-2.4 / 1.590 = -1.509$$. The long candidate now wins, although its raw log probability was lower.

We ran a released translator with 4 beams and $$\alpha = 0.6$$. (The library's length formula is a little different. The code section shows both.)

Helsinki-NLP/opus-mt-en-de is a Marian model with the paper's base shapes: 6 + 6 layers, $$d_{\text{model}} = 512$$, 8 heads, $$d_{ff} = 2048$$ and sinusoidal positions. It was trained on other data with another vocabulary, so it is not the paper's model.

```text
layers 6+6, d_model 512, heads 8, d_ff 2048, vocabulary 58101, parameters 74.4 M
source (15 tokens): The law will never be perfect, but its application should be just.
greedy          : Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.
beam 4, alpha .6: Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.
output limit = input length + 50 = 65 tokens; used 15
```

For this sentence, greedy decoding and beam search give the same correct German. That is common for short, clear sentences. Beam search helps on hard sentences, where the best first word is not the best start for the whole sentence. We do not measure BLEU on the model here: we have no WMT test set, so any score from us would be a guess.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_beam"></div><figcaption>A sentence grows from left to right, and a higher dot has a better total score. Greedy search follows the best next word only. Beam search keeps four sentences open, and here the winner does not start with the best first word. The scores in this picture are made up.</figcaption></figure>

### Checkpoint averaging in code

Checkpoint averaging is the shortest algorithm on this page. A checkpoint is a dictionary from weight names to tensors, so the average is one dictionary of means.

**Method 1: from scratch.**

```python
def average_by_hand(state_dicts):
    """Weight by weight: the mean of the same tensor over all checkpoints."""
    return {k: sum(sd[k] for sd in state_dicts) / len(state_dicts) for k in state_dicts[0]}
```

To see it work, we need weights that still move at the end of training. We trained a tiny network (8 inputs, 32 hidden units, 1 output) on a noisy curve, with plain gradient descent and a large step. We saved a checkpoint every 100 steps, our stand-in for the paper's "10-minute intervals", and averaged the last 5.

**Method 2: with the library.** PyTorch has `torch.optim.swa_utils.AveragedModel`, which keeps a running mean of the weights it is given. "SWA" means stochastic weight averaging, a later method built on the same idea.

```python
last5 = checkpoints[-5:]
avg = average_by_hand(last5)
swa = AveragedModel(net)                  # Method 2: the library keeps a running mean
for sd in last5:
    net.load_state_dict(sd)
    swa.update_parameters(net)
```

```text
one weight in the last 5 checkpoints: -0.4073, -0.3782, -0.4102, -0.4517, -0.4189  -> mean -0.4133
validation loss of the last 5 checkpoints: 0.8701, 0.9201, 0.9074, 0.8006, 0.8326
validation loss of their average: 0.7449
average by hand vs AveragedModel: max abs difference 1.2e-07
```

The first line is the needle of the scale. One weight jumps between −0.45 and −0.38, and the average sits in the middle. The validation loss is measured on new data that the network never trained on. Every single checkpoint scores between 0.80 and 0.92, and their average scores 0.7449, better than all five. The noise of the last steps pushes each checkpoint a little off in a random direction, and the average cancels much of it. The library's running mean agrees with ours to 0.00000012, which is rounding.

One condition hides in this trick. The five checkpoints must be close to each other, in the same valley of the loss. Averaging two networks trained from different random starts usually gives a poor network, because their hidden units can be in a different order. The paper averages checkpoints that are only 10 minutes apart, from one run, so they are probably close.

### Greedy decoding in code

`model.generate` hides the decoding loop. Here we write it ourselves around the released Marian model. The excerpts on this page use names from the top of [`tx_part6_code.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/transformer/tx_part6_code.py), which holds the imports and loads the model. `START` begins a translation, `EOS` ends it, and `PAD` fills empty places. We use the model only for one thing: given the source and the tokens so far, give the log probability of every possible next token.

```python
@torch.no_grad()
def encode(text):
    x = tok([text], return_tensors='pt')
    memory = model.get_encoder()(**x).last_hidden_state     # (1, n, 512), computed once
    return x, memory


@torch.no_grad()
def next_log_probs(x, memory, prefixes):
    """log P(next token | source, prefix) for each prefix. prefixes: (beams, t) -> (beams, V)."""
    b = prefixes.shape[0]
    out = model(encoder_outputs=BaseModelOutput(last_hidden_state=memory.expand(b, -1, -1)),
                attention_mask=x['attention_mask'].expand(b, -1), decoder_input_ids=prefixes)
    logits = out.logits[:, -1]                    # scores for the token after the prefix
    logits[:, PAD] = -float('inf')                # the padding token is never a word
    return torch.log_softmax(logits, dim=-1)
```

The encoder runs once per sentence; its output is the "memory" that every decoder step reads. The decoder runs again at each step on the whole prefix. A faster program would keep the keys and values of earlier steps in a cache, but the result is the same. Marian's settings forbid the padding token as an output, so we set its score to minus infinity, as the library does.

**Method 1: from scratch.** Greedy decoding takes the best token, appends it, and repeats until the end token or the paper's limit of input length + 50.

```python
def greedy_decode(text, extra=50):
    x, memory = encode(text)
    ys = [START]
    for _ in range(x['input_ids'].shape[1] + extra):           # the paper's limit: input length + 50
        lp = next_log_probs(x, memory, torch.tensor([ys]))[0]
        best = int(lp.argmax())                                # the single best next token
        ys.append(best)
        if best == EOS:
            break
    return ys
```

**Method 2: with the library.** `model.generate(**x, num_beams=1, do_sample=False, max_new_tokens=n + 50)` is greedy decoding. We compared the token ids, not only the text, on two sentences:

```text
The law will never be perfect, but its application should be just.
  ours   : Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.
  library: same token ids: True
We trained the model on eight GPUs for twelve hours, and it still beat the ensembles.
  ours   : Wir trainierten das Modell zwölf Stunden lang an acht GPUs, und es schlug die Ensembles noch.
  library: same token ids: True
```

Our loop and the library choose the same tokens. Look at the end of the second translation: "schlug die Ensembles noch". A German reader expects "immer noch" (still) here; "noch" alone is less clear. Greedy decoding made one locally good choice and could not go back. Beam search can.

### Beam search in code

**Method 1: from scratch.** Beam search keeps $$k$$ open sentences, here 4. At each step it extends every open sentence by every token, adds the log probabilities, and keeps the best. A sentence that ends with the end token moves to a list of finished sentences. There, its score is divided by the length penalty.

```python
def lp_hf(n, alpha):
    return n ** alpha                             # the library: length to the power alpha


def lp_gnmt(n, alpha):
    return ((5 + n) / 6) ** alpha                 # the paper (from GNMT): ((5 + |Y|) / 6) ^ alpha


def beam_search(text, k=4, alpha=0.6, lp=lp_hf, extra=50):
    x, memory = encode(text)
    max_new = x['input_ids'].shape[1] + extra
    running = [([START], 0.0)]                    # (tokens, sum of log probabilities)
    finished = []                                 # (tokens, score after the length penalty)
    for t in range(1, max_new + 1):
        lp_next = next_log_probs(x, memory, torch.tensor([ys for ys, _ in running]))   # (beams, V)
        total = torch.tensor([s for _, s in running])[:, None] + lp_next               # score of every extension
        top_scores, top_idx = total.flatten().topk(2 * k)     # keep 2k, in case some of them end here
        V = lp_next.shape[1]
        new_running = []
        for rank, (score, idx) in enumerate(zip(top_scores.tolist(), top_idx.tolist())):
            beam, token = divmod(idx, V)
            ys = running[beam][0] + [token]
            if token == EOS:
                if rank < k:                      # only a top-k candidate may finish
                    finished.append((ys, score / lp(t, alpha)))
            elif len(new_running) < k:
                new_running.append((ys, score))
        finished = sorted(finished, key=lambda f: -f[1])[:k]
        running = new_running
        # stop when k sentences are finished and the best open one cannot beat the worst finished one
        if len(finished) == k and running[0][1] / lp(t, alpha) <= finished[-1][1]:
            break
    return finished[0]
```

Walk through one step. `total` is a table with one row per open sentence and one column per token: 4 × 58,101 scores. `flatten().topk(2 * k)` takes the best 8 of all of them at once, so two candidates may come from the same sentence. `divmod(idx, V)` turns a position in the flat list back into (sentence, token). We take 8 and not 4 because some of the best may be end tokens. Those leave the beam, and we still want 4 open sentences for the next step.

The stop rule needs care. A finished sentence can still lose to an open one that ends later with a better score. So the search stops only when 4 sentences are finished, and the best open sentence cannot beat the worst finished one. The open sentence is scored as if it ended now.

That is a shortcut, not a guarantee: a longer sentence is divided by a larger number, so its score could still rise. This is the library's default rule, and we copied it to get the same output. Our short version also expects that at least one sentence ends before the limit.

There are two length penalties in the code. The paper uses GNMT's $$((5 + n)/6)^{\alpha}$$, our formula with the length $$|Y| = n$$. Hugging Face's `length_penalty=0.6` uses $$n^{\alpha}$$ instead, where $$n$$ counts the new tokens including the end token. Both grow with the length, so both work against short outputs, but they give different numbers.

**Method 2: with the library.** `model.generate(**x, num_beams=4, length_penalty=0.6, max_new_tokens=n + 50)`. We compared the tokens and the final score, then ran our search again with the paper's penalty:

```text
The law will never be perfect, but its application should be just.
  ours   : Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.  (score -0.7540)
  library: same token ids: True, score -0.7540
  with the paper's penalty ((5 + n) / 6)^0.6: Das Gesetz wird nie perfekt sein, aber seine Anwendung sollte gerecht sein.  (score -1.8590)
We trained the model on eight GPUs for twelve hours, and it still beat the ensembles.
  ours   : Wir trainierten das Modell zwölf Stunden lang an acht GPUs, und es schlug die Ensembles immer noch.  (score -1.6315)
  library: same token ids: True, score -1.6315
  with the paper's penalty ((5 + n) / 6)^0.6: Wir trainierten das Modell zwölf Stunden lang an acht GPUs, und es schlug die Ensembles immer noch.  (score -4.2675)
length 4, log P -2.0: GNMT factor 1.275 -> -1.568;  library factor 2.297 -> -0.871
length 8, log P -2.4: GNMT factor 1.590 -> -1.509;  library factor 3.482 -> -0.689
```

Our beam search gives the library's tokens and the library's score to four decimals. On the second sentence, it finds "immer noch", the better German that greedy decoding missed. The paper's penalty picks the same translations here, with other score values. The last two lines redo the worked example with both penalties. Both prefer the longer candidate, and the library's factor grows faster.

> [!TIP] Try it yourself
> Two finished sentences: A has 3 tokens and $$\log P = -1.5$$, and B has 7 tokens and $$\log P = -1.9$$. Which one wins with the paper's penalty and $$\alpha = 0.6$$?
>
> <details><summary>Show the answer</summary>
>
> A: $$(8/6)^{0.6} = 1.188$$, so the score is $$-1.262$$. B: $$(12/6)^{0.6} = 1.516$$, so the score is $$-1.254$$. B wins by a little.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Average the last checkpoints.** In our small test, the mean of five was better than each of the five.
> - **Greedy decoding never goes back.** It wrote "noch" where a German reader expects "immer noch".
> - **Beam search keeps the 4 best partial sentences.** It found the better sentence, and our code gives the tokens of the library.
> - **A length penalty helps long sentences,** because each word makes the log probability lower.

## Check yourself

<details><summary>Why does the average of five networks work at all?</summary>

The five copies come from the same run, a few steps apart. They are close to each other, so much of the noise cancels and the knowledge stays.

</details>

<details><summary>Why does our code keep the best 8 extensions and not 4?</summary>

Some of them may end with the end token and leave the beam. We still want 4 open sentences.

</details>

<details><summary>With a beam of 1, what is beam search?</summary>

Greedy decoding.

</details>

**Next:** which of the many settings mattered? The authors [changed them one by one](tr-what-matters-in-the-design.md).

## The paper and the code

`tx_part6_code.py` holds all four functions.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §6.1 · [GNMT, for the length penalty](https://arxiv.org/abs/1609.08144) · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


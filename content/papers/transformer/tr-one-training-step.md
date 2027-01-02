---
title: "One Training Step, from Batch to Update"
description: "Seven moves in a fixed order, thousands of times. We run the whole recipe of the paper on a tiny Transformer that learns to write a list of digits backwards."
part: 5.4
covers: "§5 (all rules together)"
date: 2026-10-18
tags: [transformer, attention, training, adam, learning-rate, label-smoothing, dropout]
---

Cooking needs more than good ingredients. Salt the pasta water after you pour it away, and it does not help.

Training is the same. The paper lists its ingredients one by one: [batches with padding](part-5-training.md), [Adam and the learning rate](tr-adam-and-warm-up.md), [dropout and label smoothing](tr-dropout-and-label-smoothing.md). This page puts them in order. A tiny **Transformer**, small enough for a laptop, learns to read up to eight digits and write them backwards, and you can follow every move.

## One training step, written out {§5}

Section 5 lists its rules one by one. A training program uses them all at once, in a fixed order, many thousands of times. Here is that order on a tiny Transformer that we trained on the CPU. Its task: read a list of 3 to 8 digits and write it backwards. Lists of different lengths need padding, so every rule of Section 5 takes part.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="One training step in seven moves: forward, loss, clear the gradients, backward, clip, Adam, schedule. Then the next batch."><path class="sk-f1" d="M26 60L182 60Q194 60 194 72L194 134Q194 146 182 146L26 146Q14 146 14 134L14 72Q14 60 26 60Z"/><path class="sk-l1" d="M23.8 58.6 C59.1 61.4, 88.5 61.1, 180.3 58.6 M25.4 59.8 C79.5 61.7, 135.7 61.7, 181.9 59.2 M182 60 C189.1 58.6, 193.7 63.7, 194.5 73.7 M182.7 60.6 C192.4 59.5, 194.5 63.7, 194.7 74.2 M194 73.9 C194.8 93, 195.4 110.5, 193.6 136 M193.3 72.1 C192.8 89.1, 194 104.5, 194.4 134.9 M194 134 C192.6 141.7, 189.1 145.9, 180.7 148.2 M195.3 134.6 C192.9 140.7, 187.5 147, 179.7 143.7 M182.2 145.5 C126.1 148, 66.5 146.3, 28.2 147.3 M181 147 C144.6 145.3, 106 145.7, 27 145.8 M26 146 C19.6 147.8, 16 141.5, 12.3 132.6 M27.5 144.3 C18.5 148.1, 13 143.1, 16.3 135.2 M13.6 135.7 C16.1 111.7, 15.7 94.7, 14.4 73.3 M13.5 132.9 C13.1 110.3, 13.6 88.4, 14.3 72.6 M14 72 C14.7 65.7, 18.5 58.4, 27.3 58 M14.8 73.6 C15.5 63.3, 18.8 60.8, 27.6 61.7 M26 60 C26 60, 26 60, 26 60 M26 60 C26 60, 26 60, 26 60"/><text class="sk-t sk-b" x="104" y="97" font-size="20" text-anchor="middle">1 forward</text><text class="sk-t sk-cq" x="104" y="122.6" font-size="19.5" text-anchor="middle">predict</text><path class="sk-f2" d="M222 60L378 60Q390 60 390 72L390 134Q390 146 378 146L222 146Q210 146 210 134L210 72Q210 60 222 60Z"/><path class="sk-l2" d="M222.9 61.9 C252.6 58, 286.1 58.9, 377.6 61.3 M221.8 59 C280.4 58.5, 337.4 60.1, 378.4 58.9 M378 60 C387.8 58.1, 390 62.7, 390.9 70.5 M377.8 60.4 C384.8 61.2, 388.8 64.7, 391.1 73.4 M390.3 70.1 C388.8 87.3, 390.1 102.1, 388 136 M390.3 72.3 C390.2 86.1, 389.4 98.4, 389 133.9 M390 134 C390.7 140, 384.6 148.1, 376.8 145.7 M391.1 132.5 C391.3 142.3, 385.7 146.1, 377.9 148 M376.6 146.4 C317.6 145.3, 255.9 147.1, 224.2 147.7 M378.6 147 C335.5 146.3, 290.7 145.8, 222 145.9 M222 146 C216.1 145.9, 212 139.9, 211.5 132.1 M220.3 144.4 C214.9 147.3, 209.9 142.9, 208.6 132.8 M208.6 132.5 C209.8 116.6, 210.6 96.9, 210.8 73.8 M210.2 133.5 C209.8 116.2, 209.1 99.4, 209.9 71.2 M210 72 C211.1 61.8, 215.6 59.1, 220.6 59.9 M211.2 72.9 C211.4 62.1, 213.1 58.4, 222 59.5 M222 60 C222 60, 222 60, 222 60 M222 60 C222 60, 222 60, 222 60"/><text class="sk-t sk-b" x="300" y="97" font-size="20" text-anchor="middle">2 loss</text><text class="sk-t sk-cq" x="300" y="122.6" font-size="19.5" text-anchor="middle">how wrong?</text><path class="sk-f0" d="M418 60L574 60Q586 60 586 72L586 134Q586 146 574 146L418 146Q406 146 406 134L406 72Q406 60 418 60Z"/><path class="sk-l0" d="M417.7 60.7 C450.4 58.7, 479.3 60.8, 574.9 59.5 M418.2 60.4 C479.1 59.5, 541.2 60.5, 574.9 60.9 M574 60 C582.1 62, 586.3 66.1, 587.3 71.7 M573 60.1 C582.2 57.9, 588.1 65.7, 587.6 72.7 M586.6 70.7 C587.2 94.1, 584.8 118.5, 586.8 136 M585 72.5 C586 95.5, 585.4 119.3, 585.9 132.9 M586 134 C584.3 142.8, 580.2 145.8, 572.9 147.6 M587 134.8 C584.6 143.9, 583.9 145.2, 576.1 147.3 M575.5 147.3 C540.3 146.6, 507.7 147.6, 420.2 143.8 M574 147 C526.3 145.1, 477.6 145.9, 417.1 146.1 M418 146 C408.3 144, 408 142.6, 406.4 136 M417.4 144.4 C411.4 146.5, 406.8 142.7, 406.1 135.5 M407.9 133.7 C403.6 117.2, 405.6 103.5, 407.2 69.9 M406.9 134.2 C406.5 109.8, 406.8 85.7, 405.5 72.1 M406 72 C407.5 62.4, 408.2 59.8, 418.4 61.8 M407.7 72.2 C407.2 66, 412.5 61.1, 416.4 62.2 M418 60 C418 60, 418 60, 418 60 M418 60 C418 60, 418 60, 418 60"/><text class="sk-t sk-b" x="496" y="97" font-size="20" text-anchor="middle">3 clear</text><text class="sk-t sk-cq" x="496" y="122.6" font-size="19.5" text-anchor="middle">old gradients</text><path class="sk-f2" d="M418 190L574 190Q586 190 586 202L586 264Q586 276 574 276L418 276Q406 276 406 264L406 202Q406 190 418 190Z"/><path class="sk-l2" d="M416.4 189.6 C447.9 193.8, 480.9 192.8, 571.9 192.1 M418.6 189.6 C450.6 190.5, 484.5 190.8, 573.1 190.6 M574 190 C580.4 191.5, 586.6 195.1, 587.7 202.8 M572.1 189.9 C583.7 189.6, 586.4 191.7, 588 201.9 M586.9 201.2 C583.6 218.4, 586.3 240.2, 585.1 266 M586 202.6 C585.2 222.4, 587 243.1, 586.7 264.2 M586 264 C586.3 271.2, 584.1 278, 573 275 M586.9 262.7 C586.9 270.5, 581 274.2, 573.2 276.7 M573.9 278.1 C535.8 273.9, 501 274, 420.2 274.3 M573.3 277 C521.1 276.1, 466.3 276.1, 418.3 276.2 M418 276 C408.8 276.4, 407.9 271, 405.2 265.5 M418.6 274.5 C411.8 275.7, 407.8 272.5, 407.5 263.2 M406.9 264.8 C407.4 252.1, 406.1 235.7, 407.6 200.4 M405.4 264.8 C407.2 245.7, 406.4 226.7, 405 203 M406 202 C408 193, 409.2 190.5, 420.2 189.3 M408.1 201.5 C407.1 194.8, 410.8 188.7, 419.9 189.9 M418 190 C418 190, 418 190, 418 190 M418 190 C418 190, 418 190, 418 190"/><text class="sk-t sk-b" x="496" y="227" font-size="20" text-anchor="middle">4 backward</text><text class="sk-t sk-cq" x="496" y="252.6" font-size="19.5" text-anchor="middle">who is to blame?</text><path class="sk-f0" d="M418 320L574 320Q586 320 586 332L586 394Q586 406 574 406L418 406Q406 406 406 394L406 332Q406 320 418 320Z"/><path class="sk-l0" d="M419.6 318.5 C449.7 320.4, 482.4 320.6, 573.2 320.3 M419 321 C455.6 319.5, 492.3 319.2, 573.6 320.3 M574 320 C583.1 321, 586.8 324.1, 588 334 M575.7 319.7 C580 321.3, 584.6 322.7, 588.5 331.1 M587.2 331.8 C586 347.1, 585.1 361.8, 587.9 395.9 M587 332.8 C586.6 349.4, 586.4 367, 585.3 393.2 M586 394 C583.9 404, 583.7 405.8, 573.2 406.9 M586.7 395 C584.3 402.1, 583.1 408.4, 575.4 406 M572.4 404.6 C531.4 409.7, 494.4 408.9, 420.2 404.8 M574.9 407 C513.7 407.1, 455 406.2, 417.3 406.3 M418 406 C409.4 404.5, 407.9 403.7, 404 394.9 M419.7 404.6 C412.2 404.9, 403.7 402.3, 403.8 395.8 M405.9 396 C405.1 370.3, 405.1 347.5, 408 330.9 M406.2 393.2 C405.7 381.7, 405.9 367.8, 406.8 331.7 M406 332 C404 323.5, 410.2 321.2, 417.5 321.2 M404.1 330.8 C406.9 323.6, 409.1 321.3, 418.3 317.7 M418 320 C418 320, 418 320, 418 320 M418 320 C418 320, 418 320, 418 320"/><text class="sk-t sk-b" x="496" y="357" font-size="20" text-anchor="middle">5 clip</text><text class="sk-t sk-cq" x="496" y="382.6" font-size="19.5" text-anchor="middle">no huge jump</text><path class="sk-f3" d="M222 320L378 320Q390 320 390 332L390 394Q390 406 378 406L222 406Q210 406 210 394L210 332Q210 320 222 320Z"/><path class="sk-l3 sk-hatch" d="M213 323 C213 323, 213 323, 213 323 M213 323 C213 323, 213 323, 213 323 M211.4 334.8 C214.5 331, 218.8 329.9, 227 323.2 M214.2 337.1 C217.5 331.7, 222.7 326.8, 224.5 322.1 M211.4 348.7 C218.8 342.3, 228 332.1, 239.2 321.8 M212.3 350.7 C220.7 340.7, 231.5 330.2, 238 322.4 M213.9 363.9 C224.5 353, 232.6 342, 247.6 321.4 M213.3 363.7 C220.9 355.2, 230.7 343.2, 248 322.2 M213.6 379.4 C225 364.3, 235.8 348.6, 259.6 323.4 M212.6 376.7 C225 366.4, 235.2 352.5, 259.6 322.9 M211.9 392.7 C234.8 368.8, 258.5 343.6, 271.9 322.9 M213.7 391.1 C229.7 374.4, 244.1 356.2, 271.8 324.1 M215.9 404.6 C232.5 384.5, 247.8 363.9, 282.6 323.4 M213.9 404.4 C232.1 381.9, 251.3 360.4, 284.8 323 M228.2 402.5 C243.2 386.1, 257.5 368.7, 294.7 323.5 M226.4 404 C247.8 377.2, 270.9 352.6, 296.3 322 M239.8 402.6 C260.4 380.7, 281.8 356.5, 308 321.9 M237.8 403.6 C261.6 377.3, 285.5 350.6, 308.6 321.9 M250.8 401.7 C274.5 379.3, 295.4 353.8, 318.8 321.4 M250.7 404.3 C271.8 377.8, 294.8 352.7, 321.1 323.2 M260.8 402.5 C288.3 371.2, 316 344.4, 331.1 321.9 M261.8 402.7 C279.1 385.1, 294.8 366.1, 332.1 322.9 M273.1 404.8 C303.4 374.9, 328.3 340.6, 344.6 324 M275.6 402 C296.5 377, 319.8 351.5, 344.7 323.7 M285.5 405.6 C309.3 376.5, 331.8 346.7, 357.2 322.1 M285.1 404.1 C300.7 387.9, 315 372.4, 357.1 322.4 M298 404.8 C324.7 377.9, 345.6 348, 369.6 321.6 M297 404.5 C326.4 371, 353.3 338.3, 367.2 321.7 M308.6 405 C339.2 373.5, 366.7 342.3, 379.9 322.6 M309.8 403.4 C325.9 385.3, 340.3 368.6, 379.8 324.3 M321.2 403.7 C346.2 375.4, 369.9 345.9, 387.3 329.3 M322.9 403.2 C344.2 377.1, 367.4 349.9, 388.2 328.4 M335.7 402.8 C346.7 390.8, 362.1 371.5, 387.3 341.9 M333.3 402.5 C347.5 388, 362.3 372.3, 388.4 341.2 M344.7 403.8 C354.5 391.2, 365.6 381.8, 389 354.6 M347.2 402.8 C354.8 392.6, 364 382.9, 387.2 355.8 M358.8 403.9 C364.8 393.1, 375.9 382, 386.6 369.6 M358.5 403.2 C365.4 394.1, 375.4 383.6, 387 369.6 M370.2 401.5 C373.4 395.7, 379.8 393.2, 387.2 381.3 M369.7 403.6 C375.2 395.7, 381.5 389.3, 386.3 382.5 M381 404 C384.4 400.3, 385.6 397.2, 387.2 396.1 M382.2 403.1 C383.6 400.8, 386.7 397.9, 387.8 396.6"/><path class="sk-l3" d="M221.1 320.6 C253 317.7, 285.2 320.4, 379.9 321.2 M221.5 319.4 C265 321.4, 307.6 319.9, 378.5 319.8 M378 320 C388.1 320, 391.4 322.1, 388.4 332 M378 319.2 C386.9 319.7, 390.2 324.8, 388.3 329.6 M391.8 333 C390.5 348.2, 391 365.5, 388.7 395.9 M390.8 331 C389.6 355.8, 389.8 379.5, 391 393.4 M390 394 C391.9 400.7, 386.8 405.8, 377.4 406.3 M390.5 395.2 C387.9 400.3, 386.4 406.5, 378.7 404.6 M377.7 406.4 C330.8 404.3, 280.7 406.1, 224.1 405.8 M377.7 406.9 C338.6 406.9, 300.9 406.4, 221.6 406.6 M222 406 C214.4 405, 211.8 400.5, 210 393.9 M221.6 404.7 C212 408.4, 209.5 401.9, 210.7 396.2 M207.9 394 C209 375.8, 211.4 356.3, 208.3 331.9 M209.4 394.5 C209.5 379, 209.4 365, 209.9 331.2 M210 332 C208.8 324.6, 211.9 318.2, 220.6 320.6 M209 333.7 C210.7 326.3, 214.8 321.6, 224.2 318.2 M222 320 C222 320, 222 320, 222 320 M222 320 C222 320, 222 320, 222 320"/><text class="sk-t sk-b" x="300" y="357" font-size="20" text-anchor="middle">6 Adam</text><text class="sk-t sk-cq" x="300" y="382.6" font-size="19.5" text-anchor="middle">move the weights</text><path class="sk-f4" d="M26 320L182 320Q194 320 194 332L194 394Q194 406 182 406L26 406Q14 406 14 394L14 332Q14 320 26 320Z"/><path class="sk-l4" d="M23.8 319.4 C58.9 318.4, 86.4 322.3, 180.8 319.4 M25.9 320.8 C71.7 322.4, 119.5 322.4, 183 319.5 M182 320 C190.4 319.5, 195.7 325.5, 192.8 333.2 M181.1 319 C192.3 321.5, 192.5 325.8, 192.8 333.9 M196.1 333.6 C192.5 347, 193.7 357.1, 195.4 395.9 M193.6 331.1 C193.4 352.7, 193.8 373.4, 193.6 394.7 M194 394 C193.5 403.5, 190.3 408, 181.5 408.2 M194.3 393.1 C194.3 401.9, 187.5 405.6, 179.9 403.9 M180.1 407.2 C130.3 405.7, 78.1 406.6, 28.1 406.3 M181.1 406.9 C137.4 407.9, 93.6 406.5, 26.9 406.7 M26 406 C19 407.5, 15.8 403.2, 12.9 393.4 M26.8 404.8 C16.5 407.6, 14.5 401.7, 16.1 393.8 M15.3 395.2 C16.8 376.4, 16 362.9, 12.7 332.4 M14.1 392.9 C14.2 372.5, 13 351.3, 13.5 332.1 M14 332 C13.2 325.2, 16.9 319, 26.4 318.1 M13.4 333 C14.5 325.1, 17.1 319.2, 26.6 320.9 M26 320 C26 320, 26 320, 26 320 M26 320 C26 320, 26 320, 26 320"/><text class="sk-t sk-b" x="104" y="357" font-size="20" text-anchor="middle">7 schedule</text><text class="sk-t sk-cq" x="104" y="382.6" font-size="19.5" text-anchor="middle">next step size</text><path class="sk-l0" d="M197.5 102.2 C198.6 103.9, 200.8 102.1, 207.1 104 M197.1 103 C200.5 103.1, 203 102.8, 206.6 102.6"/><path class="sk-l0" d="M206.9 103.6 C205.1 104.6, 202.9 105, 196.4 109.8 M207.2 102.7 C203.2 105.3, 199.5 107.9, 195.7 109.3"/><path class="sk-l0" d="M206.4 103.2 C204.2 101.5, 202 99.7, 195.3 95.8 M207.4 103.2 C202.7 100.4, 198.7 98.1, 195.9 96.6"/><path class="sk-l0" d="M393.8 102.6 C395.1 102.3, 397 102.3, 402.8 103.6 M392.6 102.9 C397.3 102.7, 401 102.6, 403.3 103.3"/><path class="sk-l0" d="M403.1 102.3 C401.5 103.6, 399.1 105.3, 392.2 109.5 M402.9 102.6 C400.8 104.2, 398.3 106, 392.2 109.8"/><path class="sk-l0" d="M402.7 103.5 C400.6 102.1, 398.1 100, 391.1 97 M403 103.1 C400.4 101.2, 398.2 99.9, 391.6 96.3"/><path class="sk-l0" d="M493.8 150.3 C497.7 157.7, 496.5 164, 495.3 186.3 M496.4 149.5 C494.8 157.9, 495.4 166.9, 495.8 185.8"/><path class="sk-l0" d="M496.3 185.7 C494.2 183.6, 493.9 181.5, 489.5 174.3 M496.3 186.3 C494.5 183.4, 492.7 180.2, 489.4 174.7"/><path class="sk-l0" d="M495.9 185.3 C497.5 183.3, 498.3 181.6, 503.4 175.3 M495.6 186 C497.9 183, 499.8 179.4, 503 174.6"/><path class="sk-l0" d="M494.4 281.2 C493.7 289.3, 496.2 294.9, 494.8 315.4 M495.4 279.3 C495.3 291.8, 494.8 303.4, 495 315"/><path class="sk-l0" d="M496.6 316 C494.7 314.1, 494.2 311.8, 489.4 305.6 M495.9 316.2 C494.1 312.5, 491.6 308.6, 489.1 305.2"/><path class="sk-l0" d="M496.1 315.6 C498 313.9, 498.5 311.9, 503.2 304.9 M496.1 316 C498.6 312.1, 500.5 307.8, 502.7 305.1"/><path class="sk-l0" d="M402.5 361.9 C400.7 362.6, 399.5 363.6, 392.2 362.2 M403.3 362.5 C399.2 362.9, 395.7 363.3, 393.2 363.2"/><path class="sk-l0" d="M392.2 363.4 C395.6 361, 396.8 360.9, 404.1 356.7 M393.3 363.2 C397.1 360.3, 401.6 357.7, 404.4 356.3"/><path class="sk-l0" d="M393.3 363 C394.7 365, 397.4 366.4, 404.5 369.5 M392.7 362.9 C395.7 364.3, 398.1 365.5, 403.8 369.6"/><path class="sk-l0" d="M206.8 362.4 C205.2 363.4, 203.7 361.8, 196 364 M206.7 363.5 C204.7 362.7, 202 363.2, 196.8 362.8"/><path class="sk-l0" d="M196.4 363.7 C198.5 361.7, 200.9 359.7, 207.9 356.4 M197 363.1 C199.7 361, 203.1 359.4, 208.1 356"/><path class="sk-l0" d="M197.6 363.3 C199.2 364.1, 201.5 365.2, 208.4 369.1 M197.1 362.8 C199.8 364.5, 203.2 367, 208.3 369.3"/><path class="sk-l1 sk-thick" d="M104.3 313.8 C104.3 280.2, 104.4 248.7, 106 155 M104.7 314.8 C103.6 266.2, 104 216.6, 104.9 154.9"/><path class="sk-l1" d="M103.7 153.5 C105.1 156.8, 106.3 158.1, 110.3 164.9 M104.4 154 C106.1 157.9, 108.3 161, 110.4 165.4"/><path class="sk-l1" d="M103.2 154.7 C103.1 156.5, 101.5 158.2, 97.4 165.8 M103.7 153.7 C101.4 158, 99 161.9, 97.2 165.3"/><text class="sk-t sk-c1 sk-b" x="124" y="226" font-size="20" text-anchor="start">the next batch</text><text class="sk-t sk-cq" x="124" y="252" font-size="19.5" text-anchor="start">and again</text><text class="sk-t sk-b" x="300" y="32" font-size="22" text-anchor="middle">one training step</text><text class="sk-t" x="300" y="448" font-size="20" text-anchor="middle">Our tiny Transformer learned with this loop.</text></svg><figcaption>In short: the seven moves of one training step, in the order of our code.</figcaption></figure>

The model is PyTorch's own `nn.Transformer`, which has the paper's post-norm layers, with our embeddings and sine-wave positions around it. ([Part 7](tr-layers-and-the-whole-model.md) builds the whole network from scratch; here the subject is the training loop.)

Each token is a vector of `D_MODEL = 64` numbers. There are `HEADS = 4` heads, `LAYERS = 2` layers on each side, and a feed-forward size of `D_FF = 128`. The vocabulary has `V = 13` tokens: ten digits, and the three signs for padding (0), start (1) and end (2).

```python
class TinyTransformer(nn.Module):
    """Embeddings + sinusoidal positions + nn.Transformer (post-norm, as in the paper) + an output layer."""
    def __init__(self, small_init=True):
        super().__init__()
        self.emb = nn.Embedding(V, D_MODEL, padding_idx=PAD_ID)
        if small_init:                        # small start, so x sqrt(d_model) gives about 1
            nn.init.normal_(self.emb.weight, std=D_MODEL ** -0.5)
        pos = torch.arange(32)[:, None]
        i = torch.arange(0, D_MODEL, 2)
        pe = torch.zeros(32, D_MODEL)
        pe[:, 0::2] = torch.sin(pos / 10000 ** (i / D_MODEL))
        pe[:, 1::2] = torch.cos(pos / 10000 ** (i / D_MODEL))
        self.register_buffer('pe', pe)
        self.drop = nn.Dropout(0.1)
        self.core = nn.Transformer(D_MODEL, HEADS, LAYERS, LAYERS, D_FF, dropout=0.1, batch_first=True)
        self.out = nn.Linear(D_MODEL, V)

    def embed(self, ids):                     # token embedding * sqrt(d_model) + position, then dropout
        return self.drop(self.emb(ids) * D_MODEL ** 0.5 + self.pe[:ids.shape[1]])

    def forward(self, src, tgt_in):
        m = tgt_in.shape[1]
        causal = torch.triu(torch.ones(m, m, dtype=torch.bool), diagonal=1)   # True = may not look (future)
        h = self.core(self.embed(src), self.embed(tgt_in), tgt_mask=causal, tgt_is_causal=True,
                      src_key_padding_mask=src == PAD_ID, tgt_key_padding_mask=tgt_in == PAD_ID,
                      memory_key_padding_mask=src == PAD_ID)
        return self.out(h)                    # (batch, m, V) scores for the next token
```

Three masks go into `self.core`. The causal mask stops the decoder from looking at [future tokens](tr-three-uses-of-attention.md#the-mask-no-looking-ahead). The padding masks stop all attention from looking at padding. In PyTorch's masks, `True` means "ignore this place", the opposite of the 1 in the Marian mask. Dropout acts on the embedding sums here, and `nn.Transformer` applies it to each sub-layer output, as §5.4 asks.

The `small_init` switch in `__init__` taught us a lesson; the result is at the end of this section.

> [!DEFINITION] Gradient clipping
> A guard against one very large update. Compute the length (norm) of all gradients together, as one long vector. If it is larger than a limit, scale all gradients down by the same factor, so the length equals the limit. The direction of the gradient stays the same. Adam then turns it into the update.

The paper does not mention gradient clipping. We add it because most training programs today use it, and it shows where such a guard goes. First we checked our own version against PyTorch's `clip_grad_norm_`:

```python
def clip_by_hand(params, max_norm):
    """What clip_grad_norm_ does: one norm over all gradients, then one scale factor for all."""
    grads = [p.grad for p in params if p.grad is not None]
    total = torch.sqrt(sum((g ** 2).sum() for g in grads))
    scale = min(1.0, max_norm / (total.item() + 1e-6))
    return total, [g * scale for g in grads]
```

```text
tiny model: d_model 64, 4 heads, d_ff 128, 2+2 layers, 169,357 weights
gradient norm by hand 1.6337, clip_grad_norm_ 1.6337; clipped gradients max abs difference 0.0e+00
```

Now the step itself. Each numbered comment is one stage, and the order matters.

```python
def train_step(model, batch, opt, sched, loss_fn, max_norm=1.0):
    src, tgt_in, tgt_out = batch
    model.train()                                              # dropout on
    logits = model(src, tgt_in)                                # 1. forward pass      (batch, m, V)
    loss = loss_fn(logits.reshape(-1, V), tgt_out.reshape(-1)) # 2. loss, smoothed, padding ignored
    opt.zero_grad()                                            # 3. forget the old gradients
    loss.backward()                                            # 4. backward pass: new gradients
    norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm)  # 5. clip the gradient norm
    opt.step()                                                 # 6. Adam changes every weight
    sched.step()                                               # 7. next learning rate of Eq. 3
    return loss.item(), norm.item()
```

Read it as a story. The model makes its guesses (1), and the loss grades them against the smoothed targets (2). PyTorch adds new gradients to old ones, so we clear the old ones first (3). The backward pass computes the new gradients (4), and clipping limits their total length (5). Adam moves every weight (6), and the schedule sets the rate for the next step (7).

If you swap 5 and 6, the clip comes too late. If you forget 3, each new gradient is added to what is left from the steps before.

The batch gives the decoder the target shifted right by one. The decoder reads the start token and the first $$k$$ digits, and it must predict digit $$k + 1$$. A digit $$d$$ has the number $$d + 3$$. So for the list [2, 5, 7], the encoder reads [5, 8, 10, 2]. The decoder reads [1, 10, 8, 5] and must predict [10, 8, 5, 2], where the last 2 is the end sign. This is [teacher forcing](tr-teacher-forcing-and-writing.md): during training, the decoder always sees the correct past, not its own guesses.

```python
def make_batch(n_rows, gen):
    """Random digit lists of length 3 to 8; the target is the list reversed. Padded, with BOS and EOS."""
    lens = torch.randint(3, 9, (n_rows,), generator=gen)
    rows = [torch.randint(3, 13, (int(L),), generator=gen) for L in lens]
    src, _ = pad_and_mask([r.tolist() + [EOS] for r in rows], PAD_ID)
    tgt, _ = pad_and_mask([[BOS] + r.flip(0).tolist() + [EOS] for r in rows], PAD_ID)
    return src, tgt[:, :-1], tgt[:, 1:]      # decoder input is the target shifted right by one
```

Everything else comes from the other pages on training. We use [the paper's Adam, and Eq. 3](tr-adam-and-warm-up.md) through `LambdaLR` with 200 warm-up steps, and [label smoothing](tr-dropout-and-label-smoothing.md) that ignores padding.

```python
opt = torch.optim.Adam(model_t.parameters(), lr=1.0, betas=(0.9, 0.98), eps=1e-9)
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: lrate(k + 1, D_MODEL, WARMUP))
loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1, ignore_index=PAD_ID)
```

We ran 1,000 steps of 64 lists each:

```text
step    1: lr 0.00004   loss 2.640   gradient norm before clipping 1.44
step   50: lr 0.00221   loss 1.778   gradient norm before clipping 0.89
step  100: lr 0.00442   loss 1.232   gradient norm before clipping 1.46
step  200: lr 0.00884   loss 0.937   gradient norm before clipping 1.44
step  400: lr 0.00625   loss 0.726   gradient norm before clipping 1.52
step  600: lr 0.00510   loss 0.708   gradient norm before clipping 1.91
step 1000: lr 0.00395   loss 0.598   gradient norm before clipping 2.24
lowest possible smoothed loss with V = 13: 0.537
1000 steps in 26 s on the CPU
example: [5, 4, 9, 5, 6, 1] -> [1, 6, 5, 9, 4, 5]
exact reversals on 500 new lists: 491 / 500
```

The learning rate climbs to its peak at step 200 and then falls, as Eq. 3 says. The loss falls from 2.640 toward 0.598. It can never reach 0, because of label smoothing: with 13 tokens, the floor is 0.537. On 500 random test lists, it wrote 491 exactly backwards.

The script calls these lists "new", but short lists repeat easily. We counted: 154 of the 500 had also come up in training. Of the 346 that had not, the model got 338 right, or 97.7%. So it learned the rule and not only the examples.

Our tiny model has $$d_{\text{model}} = 64$$, so its peak rate, 0.00884, is much higher than the base model's 0.000699. Two things make it higher: the smaller width, and the 200 warm-up steps in place of 4,000. Together they give $$\sqrt{(512 \times 4000) / (64 \times 200)} = \sqrt{160} = 12.65$$ times the rate.

Now the lesson of `small_init`. The paper multiplies each embedding by $$\sqrt{d_{\text{model}}}$$, here 8, before it adds the position code. PyTorch starts an embedding with a spread of 1. After the factor 8, the token vectors are about 8 times larger than the position codes. We trained the same model again on the same batches, but with that default start:

```text
same run, embeddings started with spread 1 (PyTorch default): loss 1.160, exact reversals 144 / 500
```

Only 144 of 500 lists came out right, against 491. But that run also had other random start weights, so it is not a clean comparison. We made a clean one. It has the same start weights, the same batches and the same dropout, and only the embeddings are 8 times larger at the start. This model got just 50 of 500 right.

A likely reason: the large word vectors drown the positions, and reversal is a task about positions. With a starting spread of $$d_{\text{model}}^{-0.5}$$, the product is about 1, the same size as the sines and cosines. The paper names [the factor $$\sqrt{d_{\text{model}}}$$](tr-feed-forward-and-embeddings.md) in §3.4 but not the starting spread. In our test, the two only worked as a pair.

## What these choices bought {§5}

None of these rules is new on its own. Adam, dropout, label smoothing and length-sorted batches all existed before 2017. The new parts are the warm-up schedule tied to $$d_{\text{model}}$$, and a recipe that worked for a network with no recurrence. [The results](part-6-results-and-impact.md) show what it bought. After 12 hours, the base model scored 27.3 on English-German, above every earlier system in Table 2. Table 3 tests other values of dropout and label smoothing.

What our tests cannot show: we did not train a full-size Transformer here. Our tiny model learns a toy task in 26 seconds; WMT needs the paper's 12 hours on 8 GPUs. The batching test uses the paper's own text, not WMT data. The Adam test uses one weight with a made-up gradient. The Marian model has the base shapes, but its data, vocabulary and training settings are not the paper's.

<figure><img src="/img/papers/transformer/part5-run.png" alt="Terminal output of tx_part5.py: the batching test, the schedule arithmetic, Adam worked by hand, the learning rate of Eq. 3 at chosen steps, the dropout test, and label smoothing on five words and on the Marian model" loading="lazy" /><figcaption>The output of tx_part5.py, as it ran for this article.</figcaption></figure>

> [!TIP] Try it yourself
> The gradients have the norm 2.24 and the limit is 1.0. By which factor are they scaled? What happens to the direction?
>
> <details><summary>Show the answer</summary>
>
> By $$1.0 / 2.24 = 0.446$$. The direction stays the same, because every number gets the same factor.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Seven moves, always in this order:** forward, loss, clear the gradients, backward, clip, Adam, next learning rate.
> - **The recipe works at a tiny scale.** After 1,000 steps and 26 seconds, 491 of 500 test lists were right. Of the lists that it never saw in training, it got 97.7%.
> - **The loss does not reach 0.** With label smoothing and 13 tokens, its floor is 0.537.
> - **One detail can break it.** With a standard start of the embeddings, only 144 of 500 lists were right. With nothing else changed, it was 50.

## Check yourself

<details><summary>What happens if you forget to clear the gradients?</summary>

PyTorch adds the new gradients to the old ones. So each step would also use what is left of the gradients from the steps before.

</details>

<details><summary>Why does our tiny model have a higher peak learning rate than the base model?</summary>

The factor is $$d_{\text{model}}^{-0.5}$$, and the warm-up is 200 steps in place of 4,000. Both make the peak higher.

</details>

<details><summary>Which move is ours and not the paper's?</summary>

Clipping the gradients. The paper does not mention it.

</details>

**Next:** did it work? [The scores](part-6-results-and-impact.md).

## The paper and the code

`python tx_part5_code.py` runs the whole page on a laptop CPU in under a minute. Its output is in `results/part5_code_stdout.txt`. `tx_part5_checks.py` counts the repeated lists and makes the clean comparison.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762), §5 · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)

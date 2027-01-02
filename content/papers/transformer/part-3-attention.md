---
title: "Attention: The Equation, Step by Step"
description: "A query, a set of keys and a set of values: the one equation at the heart of the Transformer, worked out by hand for three tiny words and then run in code."
part: 3.1
covers: "§3.2, §3.2.1, Equation 1, Figure 2"
date: 2026-10-18
tags: [transformer, attention, multi-head-attention, nlp, deep-learning]
---

Walk into a library with a question. You do not read every book. You compare your question with the label on each spine. Then you read a lot from the best match and a little from the others.

**Attention** is this visit, done with numbers. It is the only step in the Transformer where a word gets information from other words, so this page matters more than any other. We read the equation of the paper, work it out by hand for three tiny words, and run it in code.

## What an attention function is {§3.2}

> [!PAPER] · §3.2
> [![The first lines of Section 3.2, with mapping a query and a set of key-value pairs to an output and weighted sum highlighted](/img/papers/transformer/p3-attention-def.png)](/img/papers/transformer/p3-attention-def.png)
> [![The next line on page 4, with compatibility function of the query with the corresponding key highlighted](/img/papers/transformer/p3-weights.png)](/img/papers/transformer/p3-weights.png)
>
> **What it says:** attention is "mapping a query and a set of key-value pairs to an output". The output is "a weighted sum of the values", and each weight comes from "a compatibility function of the query with the corresponding key".
>
> **What it means:**
>
> Think of a library. You walk in with a question: that is the **query**. Each book has a label on its spine: that is its **key**. Each book also has content inside: that is its **value**. You compare your question with every label, and you read the best matches most carefully.
>
> The paper says the same thing with numbers. Each query, key and value is a vector, a list of numbers. The "compatibility function" gives one score for each key: how well that key matches the query. The scores become weights that are positive and add up to 1. The output is the values mixed with those weights.
>
> The important word is "sum". Attention does not pick one book. It takes a little from every book, and a lot from the books that match. Because the mix is smooth, the network can learn the weights with gradient descent.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="Attention as a library. The query is compared with the key on each book. A close match takes a lot of that value, and the output is the mix."><text class="sk-t sk-b" x="300" y="26" font-size="20" text-anchor="middle">compare the question with every label</text><path class="sk-f2" d="M26 150L124 150Q136 150 136 162L136 234Q136 246 124 246L26 246Q14 246 14 234L14 162Q14 150 26 150Z"/><path class="sk-l2" d="M23.8 148.6 C47.5 150.9, 65.3 150.6, 122.3 148.6 M25.4 149.8 C59.2 150.9, 95.2 150.9, 123.9 149.2 M124 150 C131.1 148.6, 135.7 153.7, 136.5 163.7 M124.7 150.6 C134.4 149.5, 136.5 153.7, 136.7 164.2 M136 163.9 C136.8 186.1, 137.4 206.6, 135.6 236 M135.3 162.1 C134.7 181.8, 135.9 199.9, 136.4 234.9 M136 234 C134.6 241.7, 131.1 245.9, 122.7 248.2 M137.3 234.6 C134.9 240.7, 129.5 247, 121.7 243.7 M124.2 245.5 C89.2 247.5, 50.9 245.8, 28.2 247.3 M123 247 C100.7 245.6, 76.1 246, 27 245.8 M26 246 C19.6 247.8, 16 241.5, 12.3 232.6 M27.5 244.3 C18.5 248.1, 13 243.1, 16.3 235.2 M13.6 235.7 C16.1 208.4, 15.7 188.1, 14.4 163.3 M13.5 232.9 C13 206.6, 13.5 181, 14.3 162.6 M14 162 C14.7 155.7, 18.5 148.4, 27.3 148 M14.8 163.6 C15.5 153.3, 18.8 150.8, 27.6 151.7 M26 150 C26 150, 26 150, 26 150 M26 150 C26 150, 26 150, 26 150"/><text class="sk-t sk-b" x="75" y="179.2" font-size="20" text-anchor="middle">query</text><text class="sk-t sk-cq" x="75" y="204.8" font-size="19.5" text-anchor="middle">what do I</text><text class="sk-t sk-cq" x="75" y="230.4" font-size="19.5" text-anchor="middle">look for?</text><path class="sk-l2" d="M140.9 199.9 C147.7 174.9, 158.8 153.8, 183.6 89.3 M139.8 197 C158.1 156.4, 173.5 117.2, 184.4 86.9"/><path class="sk-l2" d="M183.9 88.3 C184.9 90, 184.5 93.3, 186.4 100.6 M184.1 88.1 C184.8 92.8, 185.9 98.1, 186.4 101.1"/><path class="sk-l2" d="M183.4 87.9 C181.5 90.1, 180.1 91.3, 172.9 96.6 M184.2 87.9 C181.6 89.3, 179.6 91.1, 173.3 96.1"/><path class="sk-f1" d="M202 50L272 50Q284 50 284 62L284 114Q284 126 272 126L202 126Q190 126 190 114L190 62Q190 50 202 50Z"/><path class="sk-l1" d="M203.6 48.5 C216.5 50.7, 232 50.9, 271.2 50.3 M203 51 C219.4 50.4, 235.9 50.1, 271.6 50.3 M272 50 C281.1 51, 284.8 54.1, 286 64 M273.7 49.7 C278 51.3, 282.6 52.7, 286.5 61.1 M285.2 61.8 C284.1 74.9, 283.2 87.2, 285.9 115.9 M285 62.8 C284.5 76.6, 284.3 91.4, 283.3 113.2 M284 114 C281.9 124, 281.7 125.8, 271.2 126.9 M284.7 115 C282.3 122.1, 281.1 128.4, 273.4 126 M270.4 124.6 C251.7 128.6, 237 127.8, 204.2 124.8 M272.9 127 C244.5 127, 218.4 126, 201.3 126.3 M202 126 C193.4 124.5, 191.9 123.7, 188 114.9 M203.7 124.6 C196.2 124.9, 187.7 122.3, 187.8 115.8 M189.9 116 C189.1 94.1, 189.1 75.1, 192 60.9 M190.2 113.2 C189.6 103.8, 189.8 92, 190.8 61.7 M190 62 C188 53.5, 194.2 51.2, 201.5 51.2 M188.1 60.8 C190.9 53.6, 193.1 51.3, 202.3 47.7 M202 50 C202 50, 202 50, 202 50 M202 50 C202 50, 202 50, 202 50"/><text class="sk-t sk-b" x="237" y="82" font-size="20" text-anchor="middle">key</text><text class="sk-t sk-cq" x="237" y="107.6" font-size="19.5" text-anchor="middle">label 1</text><path class="sk-f4" d="M304 50L374 50Q386 50 386 62L386 114Q386 126 374 126L304 126Q292 126 292 114L292 62Q292 50 304 50Z"/><path class="sk-l4" d="M304.3 51.7 C316 50.5, 331.2 51.9, 374.5 48.6 M303.1 50.2 C322.2 50.7, 339.9 49.8, 374 50 M374 50 C381.4 50.5, 387.1 53.1, 384 60.8 M374.8 49.4 C381.5 48, 388 53.8, 383.9 60.3 M387.5 62.4 C384.1 80.3, 383.9 101.1, 386.3 115.9 M385.8 63 C386.4 74.1, 386.4 86.2, 386.2 114.4 M386 114 C385.9 122.4, 383.2 128, 373.3 124.4 M386.6 112.9 C386.6 123.7, 380.3 127.4, 372.5 125.3 M375.2 125.5 C355.6 126.9, 336.4 125.2, 306.2 125.3 M374.3 126.9 C358.3 125.7, 343.1 126, 304.6 126.4 M304 126 C295.9 126.9, 293.9 122.1, 293.2 114.4 M302.5 124.6 C293.6 124.1, 290.6 122.1, 291.2 113.5 M290.9 112.8 C293.3 94.3, 290.1 76.5, 289.9 61.4 M292.9 113.9 C290.9 98.4, 292.1 80.4, 292.4 62.5 M292 62 C290.4 54.1, 297.3 51.9, 305.3 48.7 M290.6 60 C292.8 52.4, 298.5 48.9, 302.7 50.4 M304 50 C304 50, 304 50, 304 50 M304 50 C304 50, 304 50, 304 50"/><text class="sk-t sk-b" x="339" y="82" font-size="20" text-anchor="middle">value</text><text class="sk-t sk-cq" x="339" y="107.6" font-size="19.5" text-anchor="middle">content</text><path class="sk-l3 sk-thick" d="M390.1 88.6 C408.5 103.9, 428.1 124.1, 485.9 177.2 M390.5 87.4 C415.4 113.5, 440.5 136.4, 484.5 175.8"/><path class="sk-l3" d="M483.2 175.8 C482.1 174.8, 478.2 175.6, 470.9 173 M484 176.3 C479.9 175.2, 476.5 174.4, 471.6 173"/><path class="sk-l3" d="M484.3 175.4 C483 174, 482.5 170.2, 480.6 164.2 M484.1 176 C483.1 172.1, 481.4 167.9, 480.2 163.2"/><text class="sk-t sk-c3 sk-b" x="452" y="92" font-size="19.5" text-anchor="middle">a lot</text><path class="sk-l2" d="M139.7 199.6 C149.7 200.1, 158.7 199.2, 185.4 206.3 M140.7 197.2 C155 200.8, 170.4 204.5, 183.7 204.9"/><path class="sk-l2" d="M183.4 206.2 C181 206.8, 178.5 207.2, 171.3 210.1 M184.4 206.2 C179.4 207.5, 175 209.3, 171.9 210.9"/><path class="sk-l2" d="M184.6 205.7 C182.1 203.9, 180.1 202.2, 174.1 197.8 M183.7 205.9 C180.5 202.6, 176.7 199.2, 174.5 197.6"/><path class="sk-f1" d="M202 168L272 168Q284 168 284 180L284 232Q284 244 272 244L202 244Q190 244 190 232L190 180Q190 168 202 168Z"/><path class="sk-l1" d="M202.3 166.1 C218.1 166, 231.5 167.2, 273 167.4 M201.6 166.9 C216.8 167.2, 230.4 168.5, 273.1 168.3 M272 168 C280.7 169.3, 282.6 173, 284.7 178.3 M271.3 165.8 C279.3 168, 284 174, 285 178 M283.2 180.1 C285.7 193.2, 286.1 207.6, 286.1 233.8 M284.2 180 C282.9 195, 284.2 211.7, 283.4 232.2 M284 232 C284.7 237.8, 278.1 243.7, 272.2 242.4 M283.6 233.7 C286.1 237.9, 278.3 243.9, 270.7 243.5 M271.2 245.2 C254.9 243, 235.6 244, 204.1 242.4 M272.4 244.8 C254.9 245.4, 235.9 243.9, 202.5 243.1 M202 244 C193.3 244.6, 191.7 241.8, 191.7 233.2 M204.2 243.1 C194.6 241.7, 190.1 238.7, 189 230.1 M190.7 230.3 C191.8 216.3, 192.6 205.7, 190.6 178.5 M189.3 231.9 C189.9 216.1, 189.4 202.9, 189.6 180 M190 180 C191.3 171.6, 193.6 166.1, 202.4 166.9 M191.6 181.9 C189.8 172.3, 194.7 170.3, 199.7 167.7 M202 168 C202 168, 202 168, 202 168 M202 168 C202 168, 202 168, 202 168"/><text class="sk-t sk-b" x="237" y="200" font-size="20" text-anchor="middle">key</text><text class="sk-t sk-cq" x="237" y="225.6" font-size="19.5" text-anchor="middle">label 2</text><path class="sk-f4" d="M304 168L374 168Q386 168 386 180L386 232Q386 244 374 244L304 244Q292 244 292 232L292 180Q292 168 304 168Z"/><path class="sk-l4" d="M303.1 169.4 C317.6 170.3, 330.7 168.2, 371.9 170 M304 168.3 C319.7 167.5, 336.6 168.2, 373.3 168.1 M374 168 C381 168.8, 384.9 172, 387.1 179.5 M372.5 170 C382.8 169.7, 384.2 169.9, 387.5 182.3 M385.6 180.7 C384.3 198.7, 385.4 221.4, 386.5 233.7 M385 180.2 C386.2 192.4, 387.7 206.5, 386.3 231.2 M386 232 C384.3 240.6, 384 245.9, 374.3 244.3 M385.5 231.6 C385.4 239.5, 382.5 243, 374.9 242.8 M376 246.1 C354.4 243.2, 335 243.3, 306.1 242.9 M373.8 244.8 C354.6 244.1, 332.5 243.9, 303.5 243.3 M304 244 C295.8 242.6, 293.7 240.2, 292.6 232.7 M302.9 243.2 C297 246, 293 238.5, 292.4 232.8 M291.7 231.5 C291.6 220.8, 293.6 207.2, 293 179 M292 232.5 C292.6 210.8, 290.8 191.3, 291.1 180.9 M292 180 C293.7 172.1, 296.6 166.8, 306.1 168.8 M294 181.1 C291.7 171.1, 295.1 167.9, 305.2 170.4 M304 168 C304 168, 304 168, 304 168 M304 168 C304 168, 304 168, 304 168"/><text class="sk-t sk-b" x="339" y="200" font-size="20" text-anchor="middle">value</text><text class="sk-t sk-cq" x="339" y="225.6" font-size="19.5" text-anchor="middle">content</text><path class="sk-l0" d="M388.8 206.3 C411 204.6, 428.4 202.1, 483.3 198.3 M391.4 205.5 C413.3 204.2, 437.1 202.2, 483.8 197.8"/><path class="sk-l0" d="M484.3 197.7 C481.5 199.3, 480.5 201, 473.7 205.1 M484.3 198.3 C481.4 200.4, 478.7 202.3, 473.6 205.5"/><path class="sk-l0" d="M483.9 197.3 C481.9 196.4, 478.9 195.8, 473 192.7 M483.6 198 C480.6 196.6, 477.2 194.5, 472.6 192"/><text class="sk-t sk-cq" x="434" y="198" font-size="19.5" text-anchor="middle">a little</text><path class="sk-l2" d="M138.4 199.2 C145.4 225.4, 156.7 249, 182.8 323.4 M139.4 197.3 C152.5 238.3, 165.7 278, 183 323"/><path class="sk-l2" d="M184.6 324 C182 322.7, 180.8 320.9, 174.1 316.4 M183.9 324.2 C181 321.4, 177.4 318.6, 173.8 316"/><path class="sk-l2" d="M184.1 323.6 C185.2 321.5, 184.9 319.3, 187.2 311.4 M184.1 324 C185.2 319.5, 185.7 314.7, 186.6 311.5"/><path class="sk-f1" d="M202 286L272 286Q284 286 284 298L284 350Q284 362 272 362L202 362Q190 362 190 350L190 298Q190 286 202 286Z"/><path class="sk-l1" d="M201.1 283.8 C215.3 285.8, 231 287.9, 270.4 284.5 M202.5 285.1 C228.2 286.3, 255.1 287, 272.4 286.4 M272 286 C280.3 287.6, 284.8 291.8, 283.4 297 M273.3 286.4 C280.7 284.7, 285.3 290.1, 283.6 300 M285.7 298.4 C285.9 316, 283.2 327.9, 281.9 351.6 M283.3 297.2 C283.5 315.6, 284 332, 283.6 349 M284 350 C283.2 356.1, 278.9 361.5, 273.2 362.3 M282.6 348.1 C284.8 358.7, 280.5 359.5, 273.1 361 M272 361.4 C253.7 363.7, 238.5 362.1, 204.1 359.9 M271.9 362.7 C249 361.9, 225.3 362.2, 201.4 362.2 M202 362 C193.2 360.3, 191.5 359.9, 191.1 351.5 M200.2 361.7 C193 363.5, 187.5 360.1, 190.2 349.5 M191.4 349 C188.8 332.4, 190.4 311.1, 189.2 296.1 M190.6 350.5 C189.4 330.7, 190.3 311.6, 190.6 298.4 M190 298 C190.2 289.6, 193 285.4, 203.2 286.9 M190.6 298.6 C188.6 290.9, 196.4 284.2, 202.2 287.6 M202 286 C202 286, 202 286, 202 286 M202 286 C202 286, 202 286, 202 286"/><text class="sk-t sk-b" x="237" y="318" font-size="20" text-anchor="middle">key</text><text class="sk-t sk-cq" x="237" y="343.6" font-size="19.5" text-anchor="middle">label 3</text><path class="sk-f4" d="M304 286L374 286Q386 286 386 298L386 350Q386 362 374 362L304 362Q292 362 292 350L292 298Q292 286 304 286Z"/><path class="sk-l4" d="M301.8 287.1 C319.2 283.8, 330.2 287.1, 373.8 287.1 M304.9 286.4 C331.1 286.6, 359.1 286.7, 374.8 286.1 M374 286 C380.7 287.1, 387.1 290.8, 385.8 298.2 M374.5 286.1 C384.1 286.4, 385.5 291.2, 386.1 299.2 M388 299 C385.9 311, 388.3 320.9, 386.7 351.5 M386.3 297.4 C386.8 313, 385.3 326.8, 386.4 350.2 M386 350 C387.2 358.9, 380.4 363.7, 375.3 364.1 M384.4 350.4 C384.1 360.3, 379.6 363.6, 372.2 360.3 M372.4 362.3 C357.7 362.1, 337.9 359.6, 306.1 360.4 M373.3 362.7 C348.8 362.8, 321.9 362.2, 304.6 362.3 M304 362 C295.7 362.7, 293.4 358.2, 291.9 351 M303.4 361.8 C295.4 362.7, 290.4 359.9, 293.6 352.2 M292.4 350.2 C294.4 332.6, 292.8 317, 291.6 296.6 M291.1 348.9 C292 335.7, 291.8 320.9, 292.1 297 M292 298 C292.6 290.2, 296 286.1, 302.6 284.4 M293 297.8 C290.5 289.7, 296.7 286.8, 302.6 285.4 M304 286 C304 286, 304 286, 304 286 M304 286 C304 286, 304 286, 304 286"/><text class="sk-t sk-b" x="339" y="318" font-size="20" text-anchor="middle">value</text><text class="sk-t sk-cq" x="339" y="343.6" font-size="19.5" text-anchor="middle">content</text><path class="sk-l3" d="M391.9 323.9 C408.3 305.2, 428 284.5, 485.1 219.3 M390.1 323.6 C413.1 300.1, 433.2 276.8, 483.1 219.8"/><path class="sk-l3" d="M483.9 219.6 C483.7 222.9, 483.5 224.4, 480.9 233.5 M483.8 220.4 C483.5 222.8, 482.7 226.3, 481.4 232.6"/><path class="sk-l3" d="M483.4 220.7 C480.8 220.8, 478.5 220.9, 471.3 223.9 M484 220.1 C480.6 220.6, 477.8 221.8, 471.6 223.6"/><text class="sk-t sk-c3" x="452" y="322" font-size="19.5" text-anchor="middle">some</text><path class="sk-f3" d="M502 150L576 150Q588 150 588 162L588 234Q588 246 576 246L502 246Q490 246 490 234L490 162Q490 150 502 150Z"/><path class="sk-l3 sk-hatch" d="M493 153 C493 153, 493 153, 493 153 M493 153 C493 153, 493 153, 493 153 M494.4 168.1 C497 162.9, 501.7 157.7, 505.5 154.5 M492.8 167.2 C496.2 163.3, 500.2 159.6, 505.8 151.9 M491.2 182 C500 175.3, 501.2 169.2, 516.2 153.9 M493.2 180.4 C499.9 171.6, 508.8 162.2, 517 153.7 M491.6 195.9 C504.9 181.9, 518 164.6, 529.8 154.8 M493.3 194.3 C501.4 184.7, 511.2 174.2, 528.4 153.7 M493.4 208.9 C505.7 194.6, 517 179.4, 538.7 151.5 M492.6 207 C507.3 193.1, 521 177.2, 541.3 152.8 M493.9 223.6 C514.8 199.1, 537.8 174.6, 553 154.9 M493.4 221.2 C514 197.8, 534 175.1, 552.4 153.3 M494.9 236.8 C506.3 219.8, 524.8 201, 565.7 151.9 M492.9 235.9 C521.1 203.1, 548.5 172.8, 563.9 152.1 M496.1 241.4 C518.7 218.3, 535.7 197.8, 576.5 152.5 M498.2 242.8 C528.3 208.8, 557.4 175.2, 577.5 151.7 M510.5 242.6 C526.5 224.4, 539.5 208.6, 585.9 156.6 M509.3 243.4 C525.4 227.8, 540.6 210.5, 585.7 156.2 M521.3 244.7 C546.2 217.2, 567.7 191.7, 586 171.5 M521.3 244.1 C542.9 221.6, 562.4 196.2, 585 170.7 M532.4 242.7 C542.3 232.8, 552.8 220.5, 586.2 184.3 M534 243.7 C548.4 226.7, 563.4 208.7, 585.6 185.2 M543.6 243.2 C555.2 234.8, 564.9 220.9, 587.3 199.5 M546.2 242.8 C556.2 229.6, 567 218.3, 586.5 198.3 M556.9 245.1 C568.4 231.5, 576.8 219.3, 587.6 209.6 M558.4 242.9 C566.6 232.3, 577.2 220.6, 584.9 210.9 M570.1 241.7 C575.3 238.4, 580.8 229.8, 583.7 225.8 M569.4 243.3 C575.2 238.2, 579.7 231.4, 584.3 225 M581.3 244.7 C582.1 241.9, 584.5 240.1, 586 238.7 M581.1 244.3 C583 241.9, 584.7 239.7, 585.8 238.4"/><path class="sk-l3" d="M502.3 149.8 C518.4 147.6, 533.3 148.1, 578 151 M502.7 150.8 C525.1 150.7, 548 149.8, 576.9 150.9 M576 150 C583 148.6, 586.1 154.3, 589.7 163.7 M576.7 149 C583.1 148.9, 589 155.3, 590.3 164.4 M587.2 161.5 C589.6 181.1, 586.8 203, 589.4 235.4 M588.9 162.2 C588.3 179.4, 587.7 195.1, 588.2 233.8 M588 234 C586 243.6, 584.6 245.4, 577.9 244.4 M590.2 232.6 C587.8 242.3, 582.4 248, 575.1 245.9 M575.5 246.2 C545.9 247.6, 519.6 245.2, 504.1 246.9 M576.6 246.7 C550.2 246.8, 524.6 246.1, 502.2 246.9 M502 246 C492.1 245.8, 491.3 242.8, 488.4 232.4 M502.8 246.1 C495.6 247.8, 488 242.9, 488.5 234.5 M489.8 235.7 C491.8 209.1, 491.7 187, 491.5 163.1 M490.5 233.9 C489.7 217.3, 490.2 200.3, 490.2 161 M490 162 C488.3 152.5, 494.7 149.3, 500.5 149.2 M488.8 162.7 C487.8 152.9, 496.4 148.9, 502.8 148.1 M502 150 C502 150, 502 150, 502 150 M502 150 C502 150, 502 150, 502 150"/><text class="sk-t sk-b" x="539" y="192" font-size="20" text-anchor="middle">output</text><text class="sk-t sk-cq" x="539" y="217.6" font-size="19.5" text-anchor="middle">the mix</text><text class="sk-t" x="300" y="406" font-size="20" text-anchor="middle">A little from every book, a lot from the best match.</text></svg><figcaption>In short: a query is a question, a key is the label on a book, and a value is the content of the book.</figcaption></figure>

> [!DEFINITION] Query, key and value
> Three vectors that the network makes from each token with three learned matrices. The **query** asks "what am I looking for?". The **key** says "this is what I contain". The **value** is "this is what I give if you pick me". A token can have a key that is quite different from its value.

> [!DEFINITION] Token
> One piece of the text that the model reads as a unit: a word or a part of a word. Our translation model cuts "The cat sat on the mat because it was tired." into 12 tokens, including the full stop and an end marker.

## Figure 2: the two pictures of attention {§Figure 2}

> [!PAPER] · Figure 2
> [![Figure 2 of the paper. Left: Scaled Dot-Product Attention, a stack of boxes MatMul, Scale, Mask (opt.), SoftMax, MatMul, with Q and K entering the first MatMul and V entering the last. Right: Multi-Head Attention, with V, K and Q each passing through a Linear box, then h copies of Scaled Dot-Product Attention, then Concat and a final Linear box](/img/papers/transformer/p3-figure2.png)](/img/papers/transformer/p3-figure2.png)
>
> **What it says:** "(left) Scaled Dot-Product Attention. (right) Multi-Head Attention consists of several attention layers running in parallel."
>
> **What it means:**
>
> Read the left picture from the bottom up. $$Q$$ and $$K$$ meet in the first "MatMul": every query is multiplied with every key, which gives a table of scores. "Scale" divides the scores by a fixed number. "Mask (opt.)" hides some scores. The decoder needs it to hide later words, and code also uses it to hide padding. "SoftMax" turns each row of scores into weights. 
>
> The last "MatMul" mixes the values $$V$$ with those weights.
>
> The right picture wraps the left one. The three "Linear" boxes make new queries, keys and values from the inputs. The stacked shadows behind each box, and the letter $$h$$, say that this happens $$h$$ times with different matrices. "Concat" glues the $$h$$ results together, and a last "Linear" box mixes them.
>
> This page explains the left picture. Other pages take [the reason for "Scale"](tr-why-divide-by-the-square-root.md), [the right picture](tr-multi-head-attention.md) and [the "Mask"](tr-three-uses-of-attention.md).

## Scaled dot-product attention {§3.2.1}

> [!PAPER] · §3.2.1
> [![The first two paragraphs of Section 3.2.1, with queries and keys of dimension dk, values of dimension dv, dot products of the query with all keys, and apply a softmax function highlighted](/img/papers/transformer/p3-sdpa.png)](/img/papers/transformer/p3-sdpa.png)
>
> **What it says:** the queries and keys have "dimension $$d_k$$" and the values have "dimension $$d_v$$". The model computes "the dot products of the query with all keys", divides each by $$\sqrt{d_k}$$, and applies a softmax to get the weights on the values. In practice, all the queries are "packed together into a matrix $$Q$$".
>
> **What it means:**
>
> The "compatibility function" is now concrete: it is the **dot product**. Multiply the two vectors number by number, then add up the results. For vectors of a given length, it is largest when they point in the same direction. Longer vectors give larger numbers too. Two vectors at right angles give zero.
>
> The second paragraph is about speed. One query at a time would be a slow loop. So the paper stacks all queries as rows of one matrix $$Q$$, and all keys and values as rows of $$K$$ and $$V$$. A graphics card then computes every score at once with one matrix product.

> [!DEFINITION] Dot product
> For two vectors of the same length, $$q \cdot k = q_1 k_1 + q_2 k_2 + \dots + q_d k_d$$. For example, $$(1, 2) \cdot (3, 4) = 1 \times 3 + 2 \times 4 = 11$$. The result grows when the vectors point in a similar direction, and also when they are longer.

> [!DEFINITION] Softmax
> A function that turns a list of numbers into weights that are positive and add up to 1: $$\text{softmax}(s)_i = e^{s_i} / \sum_j e^{s_j}$$. The largest number gets the largest weight. For the scores (2, 1, 0), the weights are 0.665, 0.245 and 0.090.

> [!PAPER] · Equation 1
> [![Equation 1 of the paper, highlighted: Attention(Q, K, V) equals softmax of Q K transpose divided by the square root of d k, times V](/img/papers/transformer/p3-eq1.png)](/img/papers/transformer/p3-eq1.png)
>
> **What it says:** "We compute the matrix of outputs as" $$\text{Attention}(Q, K, V) = \text{softmax}(QK^T / \sqrt{d_k})V$$.
>
> **What it means:**
>
> This one line is the left half of Figure 2, without the optional mask. Each piece of the line is one box of the figure. The next section reads it symbol by symbol and runs it on three tiny tokens.

### Equation 1, step by step

The equation does four things in order: score every pair, shrink the scores, turn them into weights, mix the values.

$$
\text{Attention}(Q, K, V) = \text{softmax}\!\left( \frac{Q K^\top}{\sqrt{d_k}} \right) V
$$

Read it from left to right:

- $$Q$$ is a table with one row for each query token. Each row has $$d_k$$ numbers.
- $$K$$ is a table with one row for each key token, also $$d_k$$ numbers per row. $$K^\top$$ is the same table turned on its side.
- $$Q K^\top$$ is the table of all dot products. Row $$i$$, column $$j$$ is the score of query $$i$$ against key $$j$$.
- $$\sqrt{d_k}$$ divides every score by the same number. [The next page](tr-why-divide-by-the-square-root.md) explains why.
- $$\text{softmax}$$ works on each row on its own. Each row becomes weights that add up to 1.
- $$V$$ is the table of values. The weights multiply $$V$$, so each output row is a weighted average of the value rows.

A tiny example with three tokens and $$d_k = 2$$. The three queries are $$(1, 0)$$, $$(0, 1)$$ and $$(1, 1)$$. The three keys are $$(2, 0)$$, $$(0, 2)$$ and $$(1, 1)$$. The three values are $$(10, 0)$$, $$(0, 10)$$ and $$(5, 5)$$.

Take the first query, $$(1, 0)$$. Its dot products with the three keys are 2, 0 and 1. Divide by $$\sqrt{2} = 1.414$$, and the scores are 1.414, 0 and 0.707. The softmax gives:

$$
\frac{e^{1.414}}{e^{1.414} + e^{0} + e^{0.707}} = \frac{4.113}{7.141} = 0.576, \qquad \frac{1}{7.141} = 0.140, \qquad \frac{2.028}{7.141} = 0.284
$$

The output is $$0.576 \times (10, 0) + 0.140 \times (0, 10) + 0.284 \times (5, 5) = (7.18, 2.82)$$. The query points along the first axis, like the first key, so the output is mostly the first value. Our script gives the same numbers:

```text
== 1. Eq. 1 on three tokens, d_k = 2
scores QK^T/sqrt(2): [[1.414, 0.0, 0.707], [0.0, 1.414, 0.707], [1.414, 1.414, 1.414]]
weights (softmax, row 1): [0.576, 0.14, 0.284]
output row 1: [7.18, 2.82]
```

Look at the third row of scores: 1.414 three times. The query $$(1, 1)$$ matches all three keys equally, so it gets one third of each value. Attention can share its focus when nothing stands out.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_tf_query"></div><figcaption>The example with three tokens as a map. The pink arrow is the query, and the towers are the weights of the three keys. The green ball is the output: the average of the values, pulled to the high towers. Choose each of the three queries.</figcaption></figure>

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="Equation 1 in four steps for the first query: scores 2, 0 and 1; divided by the square root of 2; weights 0.58, 0.14 and 0.28; output 7.18 and 2.82."><path class="sk-f1" d="M26 14L320 14Q332 14 332 26L332 86Q332 98 320 98L26 98Q14 98 14 86L14 26Q14 14 26 14Z"/><path class="sk-l1" d="M24.4 13 C86.2 15.8, 143.7 15.6, 318.7 13 M25.6 13.9 C128 16.6, 232 16.6, 319.9 13.4 M320 14 C327.1 12.6, 331.7 17.7, 332.5 27.7 M320.7 14.6 C330.4 13.5, 332.5 17.7, 332.7 28.2 M332 27.9 C332.7 46.4, 333.3 63.2, 331.6 88 M331.3 26.1 C330.8 42.6, 332.1 57.5, 332.4 86.9 M332 86 C330.6 93.7, 327.1 97.9, 318.7 100.2 M333.3 86.6 C330.9 92.7, 325.5 99, 317.7 95.7 M320.1 97.6 C213.4 100.3, 104.2 99, 27.6 98.9 M319.3 98.7 C249.1 97.1, 177.3 97.4, 26.7 97.9 M26 98 C19.6 99.8, 16 93.5, 12.3 84.6 M27.5 96.3 C18.5 100.1, 13 95.1, 16.3 87.2 M13.6 87.7 C16.1 64.3, 15.7 48.1, 14.4 27.3 M13.5 84.9 C13.1 63, 13.6 41.9, 14.3 26.6 M14 26 C14.7 19.7, 18.5 12.4, 27.3 12 M14.8 27.6 C15.5 17.3, 18.8 14.8, 27.6 15.7 M26 14 C26 14, 26 14, 26 14 M26 14 C26 14, 26 14, 26 14"/><text class="sk-t sk-b" x="173" y="49.7" font-size="21" text-anchor="middle">1  score</text><text class="sk-t" x="173" y="76.6" font-size="21" text-anchor="middle">query · each key</text><path class="sk-l1" d="M338.9 57.9 C344.2 55, 353.3 55.9, 371.6 57.3 M337.8 55 C351.2 55.3, 362.9 56.8, 372.4 54.9"/><path class="sk-l1" d="M371.9 56.3 C370.2 56.7, 367.2 58.8, 361.2 62.5 M372.1 56.1 C367.6 58.4, 363.6 61.3, 361.2 63"/><path class="sk-l1" d="M371.4 55.9 C369.3 55.2, 367.7 53.5, 360.1 50 M372.2 55.9 C369.4 54.2, 367.2 52.9, 360.5 49.5"/><path class="sk-f0" d="M390 22L574 22Q586 22 586 34L586 78Q586 90 574 90L390 90Q378 90 378 78L378 34Q378 22 390 22Z"/><path class="sk-l0 sk-dash" d="M391.6 20.5 C427.3 22.3, 465.6 22.5, 573.2 22.3 M391 23 C434.1 21.2, 477.5 20.9, 573.6 22.3 M574 22 C583.1 23, 586.8 26.1, 588 36 M575.7 21.7 C580 23.3, 584.6 24.7, 588.5 33.1 M587.2 33.8 C586.2 45.1, 585.3 55.6, 587.9 79.9 M587 34.8 C586.4 46.4, 586.2 58.9, 585.3 77.2 M586 78 C583.9 88, 583.7 89.8, 573.2 90.9 M586.7 79 C584.3 86.1, 583.1 92.4, 575.4 90 M572.4 88.6 C524.1 94.1, 479.9 93.3, 392.2 88.8 M574.9 91 C503.1 91.1, 433.6 90.2, 389.3 90.3 M390 90 C381.4 88.5, 379.9 87.7, 376 78.9 M391.7 88.6 C384.2 88.9, 375.7 86.3, 375.8 79.8 M377.9 80 C377 61.1, 377 45.2, 380 32.9 M378.2 77.2 C377.6 69.5, 377.7 59.3, 378.8 33.7 M378 34 C376 25.5, 382.2 23.2, 389.5 23.2 M376.1 32.8 C378.9 25.6, 381.1 23.3, 390.3 19.7 M390 22 C390 22, 390 22, 390 22 M390 22 C390 22, 390 22, 390 22"/><text class="sk-t sk-b" x="482" y="62.8" font-size="20" text-anchor="middle">2,  0,  1</text><path class="sk-l0" d="M173.3 103.7 C170.7 106.4, 171.9 112.2, 173.5 122.6 M172.1 102.2 C173.4 108.5, 173.1 113.2, 173 124"/><path class="sk-l0" d="M172.7 124.2 C171.7 121.5, 170.7 120.2, 167 113.3 M172.8 123.8 C171.1 121.1, 169 117.5, 166.5 112.8"/><path class="sk-l0" d="M172.2 123.8 C175 121.1, 175 120.2, 179.3 112.7 M173 124.3 C174.7 120.9, 177.1 117.5, 180 112.7"/><path class="sk-f2" d="M26 128L320 128Q332 128 332 140L332 200Q332 212 320 212L26 212Q14 212 14 200L14 140Q14 128 26 128Z"/><path class="sk-l2" d="M26.7 126.7 C84.2 132, 143.3 129.2, 320.1 129.5 M26.2 128 C120.6 126.8, 213.7 126.4, 319.4 127.4 M320 128 C326.7 127, 333.9 132.5, 331.2 138 M318.3 126.7 C326.7 126.1, 333.8 129.8, 331.2 141.1 M330 142.2 C332.9 161, 330.4 180.2, 331.8 201.8 M332.6 139.3 C332.8 157.1, 333.4 174.1, 332.5 199.7 M332 200 C333.5 207.9, 327.9 211.7, 319.7 211.7 M332.2 201.4 C329.6 209.5, 327.7 210.6, 320.1 214.2 M320.7 213.6 C215.3 208.9, 111.9 208.9, 27.6 212.6 M320.5 212.7 C226.2 213.1, 132.2 213.1, 25.9 212.6 M26 212 C19.5 211.5, 15.8 207.6, 16.1 198.9 M28 210.9 C16.9 212.8, 15.4 207.5, 12.4 202.5 M14.3 198 C14.5 187.8, 14.9 172, 13.1 140.9 M14.8 199.5 C14.9 184.9, 14.7 169.3, 13.1 140.9 M14 140 C13.6 133.7, 17.9 127.7, 28.1 128 M13.8 140.3 C14.4 132, 20.5 129.8, 25 126.7 M26 128 C26 128, 26 128, 26 128 M26 128 C26 128, 26 128, 26 128"/><text class="sk-t sk-b" x="173" y="163.7" font-size="21" text-anchor="middle">2  shrink</text><text class="sk-t" x="173" y="190.6" font-size="21" text-anchor="middle">divide by √2</text><path class="sk-l2" d="M337.7 171.6 C345.8 170.6, 352.7 168, 373.4 170.3 M338.7 169.2 C349.6 170.1, 361.7 171, 371.7 168.9"/><path class="sk-l2" d="M371.4 170.2 C369.2 171.2, 366.9 172.1, 360.3 176.2 M372.4 170.2 C367.8 172.3, 363.7 174.9, 360.9 177"/><path class="sk-l2" d="M372.6 169.7 C369.9 168.3, 367.5 166.9, 360.7 163.7 M371.7 169.9 C368 167.3, 363.6 164.7, 361.1 163.5"/><path class="sk-f0" d="M390 136L574 136Q586 136 586 148L586 192Q586 204 574 204L390 204Q378 204 378 192L378 148Q378 136 390 136Z"/><path class="sk-l0 sk-dash" d="M390.3 134.1 C428.9 134.3, 465.1 135.4, 575 135.4 M389.6 134.9 C428.2 134.9, 465.3 136.2, 575.1 136.3 M574 136 C582.7 137.3, 584.6 141, 586.7 146.3 M573.3 133.8 C581.3 136, 586 142, 587 146 M585.2 148.1 C587.6 159.1, 588 171.3, 588.1 193.8 M586.2 148 C584.9 160.6, 586.2 174.9, 585.4 192.2 M586 192 C586.7 197.8, 580.1 203.7, 574.2 202.4 M585.6 193.7 C588.1 197.9, 580.3 203.9, 572.7 203.5 M573.2 205.2 C528.6 202.6, 481 203.6, 392.1 202.4 M574.4 204.8 C527.5 206.7, 479.2 205.3, 390.5 203.1 M390 204 C381.3 204.6, 379.7 201.8, 379.7 193.2 M392.2 203.1 C382.6 201.7, 378.1 198.7, 377 190.1 M378.7 190.3 C379.8 178.4, 380.5 170.1, 378.6 146.5 M377.3 191.9 C378 178.4, 377.4 167.5, 377.6 148 M378 148 C379.3 139.6, 381.6 134.1, 390.4 134.9 M379.6 149.9 C377.8 140.3, 382.7 138.3, 387.7 135.7 M390 136 C390 136, 390 136, 390 136 M390 136 C390 136, 390 136, 390 136"/><text class="sk-t sk-b" x="482" y="176.8" font-size="20" text-anchor="middle">1.41,  0,  0.71</text><path class="sk-l0" d="M172.1 217.4 C172.7 221.8, 171.8 224.1, 170.9 240 M173 216.3 C172.9 220.2, 173.9 225.9, 172.3 238.1"/><path class="sk-l0" d="M172.2 238.1 C172.1 235.9, 170.4 233.4, 166 227 M173.1 237.8 C171.1 234.8, 169.7 232.1, 166.2 226.8"/><path class="sk-l0" d="M173.3 237.7 C173.9 235.6, 176.3 233.5, 179.9 226.3 M173.3 238.3 C175.1 235.3, 177 232.1, 179.8 226.7"/><path class="sk-f4" d="M26 242L320 242Q332 242 332 254L332 314Q332 326 320 326L26 326Q14 326 14 314L14 254Q14 242 26 242Z"/><path class="sk-l4" d="M25.8 240.5 C85.4 239.1, 142.9 240.3, 321.4 242.8 M25.2 242.1 C111.7 242.8, 197.2 241.9, 320.5 241.4 M320 242 C326.3 241.3, 331.7 247.4, 329.9 252.6 M320.3 243.3 C328 243.8, 330.1 247, 329.8 254 M332.5 252 C333.1 275.7, 331.9 301.5, 332 315.7 M331.8 254.7 C331.1 271.7, 330.9 290.7, 332.6 314.7 M332 314 C332 322.1, 328.7 325.6, 320.7 327.5 M331.1 316.1 C333.4 321.3, 329.9 327.3, 322.4 327.8 M321.3 326.2 C220.4 326.4, 119.6 324.6, 27.6 326.3 M320.1 326.6 C203.3 323.4, 87.2 324.6, 26.8 325.7 M26 326 C19.4 327.6, 15.6 321.6, 15.4 313.2 M24 325.4 C20.3 325.6, 12.8 319.8, 13.6 312.8 M15.1 312.6 C12.9 294.8, 14.1 276.3, 16.1 254.5 M13.9 314.2 C14.4 294.8, 13.5 275, 14.1 253.1 M14 254 C12.5 247.8, 17.3 242.9, 24.6 244.1 M12.9 253 C13.2 246.6, 17 239.7, 27.5 242.6 M26 242 C26 242, 26 242, 26 242 M26 242 C26 242, 26 242, 26 242"/><text class="sk-t sk-b" x="173" y="277.7" font-size="21" text-anchor="middle">3  weigh</text><text class="sk-t" x="173" y="304.6" font-size="21" text-anchor="middle">softmax: adds up to 1</text><path class="sk-l4" d="M336.4 285.2 C343 286.2, 352.2 284.6, 370.8 283.4 M337.4 283.3 C348.1 284.9, 358.2 285.2, 371 283"/><path class="sk-l4" d="M372.6 284 C369.7 285.7, 368.3 286.9, 360.9 291.4 M371.9 284.2 C368.7 286.4, 364.6 288.6, 360.7 291"/><path class="sk-l4" d="M372.1 283.6 C370.5 282.8, 367.3 281.7, 361.4 277.4 M372.1 284 C368.3 281.7, 363.8 279, 360.8 277.5"/><path class="sk-f0" d="M390 250L574 250Q586 250 586 262L586 306Q586 318 574 318L390 318Q378 318 378 306L378 262Q378 250 390 250Z"/><path class="sk-l0 sk-dash" d="M389.1 247.8 C426.1 250.6, 464.6 252.7, 572.4 248.5 M390.5 249.1 C459.1 250.8, 528.9 251.5, 574.4 250.4 M574 250 C582.3 251.6, 586.8 255.8, 585.4 261 M575.3 250.4 C582.7 248.7, 587.3 254.1, 585.6 264 M587.7 262.4 C587.9 277.5, 585.2 287, 583.9 307.6 M585.3 261.2 C585.6 277, 586.1 290.8, 585.6 305 M586 306 C585.2 312.1, 580.9 317.5, 575.2 318.3 M584.6 304.1 C586.8 314.7, 582.5 315.5, 575.1 317 M574 317.4 C528.7 320.4, 486.6 318.8, 392.1 315.9 M573.9 318.7 C512.9 317.5, 451.1 317.7, 389.4 318.2 M390 318 C381.2 316.3, 379.5 315.9, 379.1 307.5 M388.2 317.7 C381 319.5, 375.5 316.1, 378.2 305.5 M379.4 305 C376.9 291.4, 378.5 273, 377.2 260.1 M378.6 306.5 C377.4 289.6, 378.3 273.5, 378.6 262.4 M378 262 C378.2 253.6, 381 249.4, 391.2 250.9 M378.6 262.6 C376.6 254.9, 384.4 248.2, 390.2 251.6 M390 250 C390 250, 390 250, 390 250 M390 250 C390 250, 390 250, 390 250"/><text class="sk-t sk-b" x="482" y="290.8" font-size="20" text-anchor="middle">0.58,  0.14,  0.28</text><path class="sk-l0" d="M170.8 331.1 C174.1 332.8, 171.1 340.5, 172.8 353.1 M173.9 330.4 C172.4 338.5, 172.5 347.3, 173.8 352.1"/><path class="sk-l0" d="M173.3 352 C171.2 350.4, 170.2 348.2, 166.7 340.6 M172.7 351.9 C171.9 349.4, 170.3 346.8, 166 340.8"/><path class="sk-l0" d="M172.9 351.6 C174.5 350.2, 176.1 346.8, 179 341.6 M172.8 352.4 C174.7 349.1, 176.1 346.8, 179.5 340.7"/><path class="sk-f3" d="M26 356L320 356Q332 356 332 368L332 428Q332 440 320 440L26 440Q14 440 14 428L14 368Q14 356 26 356Z"/><path class="sk-l3 sk-hatch" d="M16.9 359.2 C16.9 359.2, 16.9 359.2, 16.9 359.2 M16.9 359.2 C16.9 359.2, 16.9 359.2, 16.9 359.2 M15.9 370.9 C19.8 368, 26.3 360.4, 30 359.8 M16.3 372.1 C19.1 370.5, 21.4 366.5, 28.8 359.9 M15.2 388.2 C25.7 373.8, 34 366.6, 41.5 357.7 M17.7 386.8 C22.1 380.7, 27.5 374.2, 40.7 358.2 M16.7 399.3 C26.4 390.9, 34.3 379.6, 54.2 357.6 M16.5 400.2 C31.1 383.9, 43.5 369.8, 52.1 358.4 M18.1 411.8 C33.8 396.5, 49.6 374.3, 66.8 360.8 M16.8 413.2 C28.6 401.9, 40.6 388.5, 65.1 358.9 M15.5 428.4 C38 403.9, 62 377.4, 77.5 358.4 M16.7 428.8 C30.5 412.2, 43.5 394.6, 77.3 359.9 M19.2 438.9 C35.7 419, 49.4 405.2, 88.1 358.6 M19.2 437.4 C46 407.4, 71 378.6, 88 358.6 M31.9 435.8 C49.5 416.3, 68.2 397, 99.6 358.1 M31.5 437.5 C49.9 414.8, 69.5 392.4, 100.2 358.3 M43.7 439.5 C62.5 419.8, 74.8 402, 111.4 360.7 M44.8 437 C59.2 419.5, 74 404.6, 113.4 359.2 M55 438.3 C78.4 414.2, 99.5 390.1, 124.8 357.7 M57.3 436.1 C73.4 418.3, 92.1 396.5, 125.2 358.7 M66.7 436 C87.2 418.4, 106.6 397.7, 134.7 359.5 M66.9 437 C93.4 406.3, 120.8 377.4, 135.4 359.8 M79.7 439.2 C103.7 409.3, 128.5 383.7, 148.9 358.7 M78.9 437.5 C97.5 418.9, 115 397.7, 148.9 358.5 M90.4 438.1 C114.1 414.4, 134.8 386.9, 159.5 361.2 M91.4 437.1 C117.2 408.1, 141.7 379.5, 159.4 358.2 M103.5 437.7 C117.8 419.6, 133.5 401.3, 171.3 358.4 M102.8 437.2 C118.3 420.3, 134.3 403, 171.7 359.4 M117.4 438.7 C142 404.8, 167.1 378.5, 184.6 358.4 M115.5 437 C137.7 411.5, 158.8 386.1, 184 359.3 M129.4 437.7 C142.6 422.4, 155.2 406.2, 194.5 357.2 M127.6 436.9 C143.1 419.3, 159.6 402.5, 197.2 357.7 M137.3 439.7 C153.9 422.5, 165.8 405.2, 209.7 360.8 M139.4 437.7 C167.4 407.5, 193.5 376.2, 207.8 358.7 M150.5 439.6 C177.6 407.4, 201.8 381.3, 218.5 358 M150.6 436.7 C169.8 418.4, 187.4 398.8, 220 358.5 M165.5 439.2 C187.7 408.6, 212.8 379, 231 359.6 M162.7 437.8 C181.6 419.6, 196.5 399.8, 230.7 359.2 M175 438.7 C190.9 422.5, 202.7 403.9, 245.3 357.7 M174.9 437.3 C202.5 407, 228.1 377.2, 244 359.2 M189.4 438.2 C209.1 410.1, 233.8 386.6, 257.2 356.7 M188.2 437.1 C211.2 411.3, 233.7 385.8, 255.1 358.7 M198.5 438.6 C218.2 410.8, 239.9 390.1, 268.4 358 M199.3 437 C224.4 408.4, 249.2 379.6, 268.6 359.4 M211.8 435.7 C225.8 422.5, 238.2 405.7, 278.3 359.9 M211.8 437.8 C225 419.3, 241.9 401.4, 278.4 359.8 M222.2 437.9 C246.8 407.1, 275.6 379.3, 290.2 361.3 M221.9 438.5 C244.8 413, 266.4 387.8, 292.1 359.9 M233 438.2 C251.8 418.5, 266.7 396.5, 304.8 361 M234.5 438.6 C255.9 413.1, 276.6 390.5, 304.3 358.3 M246.5 436.9 C260.6 421.1, 278.1 401.6, 317.3 357.1 M247.7 437.8 C272.8 407.5, 298.4 377.7, 316.2 359.2 M258 439.1 C279.6 415.7, 298.4 390, 327 360.1 M259.5 438.1 C273.1 419.2, 287.5 403, 327.3 359.2 M270.6 437.3 C282 423.6, 298 407.9, 331.2 371.2 M269.9 438 C284.8 420.2, 299.9 403.6, 329.7 370.6 M283.1 437 C297.7 420.1, 309.1 404.7, 327.4 386 M281.6 438.6 C293.9 424.2, 304.4 412.1, 329.4 383.1 M292.4 438.3 C305.2 429.6, 312.4 417.6, 330.5 398.7 M294.7 437.2 C304.9 427.2, 313.7 413.5, 329.3 398.2 M308.6 435.3 C314 429.5, 319.9 418.6, 331 410.4 M306.6 437.6 C314.9 428.7, 321.7 421.2, 330.4 410.2 M319.8 438.1 C323.5 433.5, 324.7 431.1, 328.5 426.3 M319.2 438.1 C321.1 434.3, 322.4 432.3, 329.1 425.5"/><path class="sk-l3" d="M27.2 356.7 C84.7 356.8, 143.7 356.4, 320.5 354.8 M26.2 355.6 C108.5 352.9, 192.4 354.3, 320.3 355.3 M320 356 C328.7 355.1, 329.8 361.3, 333.3 368.5 M321.5 355.2 C325.7 358.2, 329.7 360.2, 333.9 366.1 M330.8 366.9 C331.3 389.2, 332.1 410.3, 330.6 429.4 M331.9 368.1 C330.8 385.5, 332.3 401.4, 331.4 428.7 M332 428 C332.4 434.8, 329 441.7, 321.8 440.9 M329.9 428.7 C334.5 434.7, 329.3 437.9, 322 440.6 M320.8 439.5 C214.8 440.8, 110.7 439.6, 27.5 440.3 M319.3 440.5 C229.1 440.3, 139 440.5, 25.2 440.6 M26 440 C19.9 441.8, 15.3 434.1, 13.6 426.9 M25.6 440.1 C19.2 437.6, 16.2 437.1, 16.2 425.8 M14.8 428.5 C11.9 406.7, 15.1 382.7, 15.1 368.6 M13.7 427.2 C13 408.3, 14.6 389.1, 14.6 368.3 M14 368 C11.9 358, 17.7 354.5, 27.2 357.7 M12.3 369.4 C11.9 360.1, 17 357.3, 28.4 356.3 M26 356 C26 356, 26 356, 26 356 M26 356 C26 356, 26 356, 26 356"/><text class="sk-t sk-b" x="173" y="391.7" font-size="21" text-anchor="middle">4  mix</text><text class="sk-t" x="173" y="418.6" font-size="21" text-anchor="middle">weights × values</text><path class="sk-l3" d="M338.3 397.8 C346.4 395.9, 353.3 396.5, 374 399 M338.7 398.8 C348.9 398.8, 359.6 397.9, 372.9 398.9"/><path class="sk-l3" d="M371.7 397.5 C369.5 399.9, 367.2 400.4, 360.5 404.4 M372.4 398 C368.3 400.4, 364.7 402.1, 360.6 404.9"/><path class="sk-l3" d="M371.2 398.7 C370 396.9, 367.6 395, 360.9 392 M371.7 397.7 C367.9 395.8, 363.9 393.5, 360.7 391.4"/><path class="sk-f0" d="M390 364L574 364Q586 364 586 376L586 420Q586 432 574 432L390 432Q378 432 378 420L378 376Q378 364 390 364Z"/><path class="sk-l0" d="M390.9 364.8 C425.2 363.1, 465.7 363, 575.6 364.1 M389.6 364.6 C458.7 363, 525.8 362.4, 574.1 364.1 M574 364 C580.3 365.5, 584.9 369.7, 584.5 376.8 M572.1 362.3 C580.4 363, 586.8 367.3, 584.6 376.1 M586.1 377.2 C586.1 387.2, 585.4 401.3, 586.9 421.3 M585.5 376.8 C585.2 389, 585.2 402.3, 586.5 419 M586 420 C585.6 429.1, 581.2 433.6, 571.9 431.6 M587.8 421.1 C587.9 428.1, 581.8 431.2, 574.6 429.8 M573.2 430.4 C528.1 430.7, 484.1 434.4, 392.1 430 M575 432.6 C529 434.1, 483.3 433, 389.5 431.1 M390 432 C381.7 430.4, 379.2 428.3, 377.3 421.3 M389.9 432.3 C379.8 431.5, 378.9 428.3, 375.7 418.5 M379.2 420.8 C377.5 408.6, 376.7 398.8, 376.2 374.2 M378.4 419.6 C378.4 405.1, 377.5 387.3, 376.9 375.4 M378 376 C377.5 368.2, 381.4 365.4, 389.4 364.5 M378.1 374.5 C380.4 368.4, 384.3 365.8, 391.1 365.3 M390 364 C390 364, 390 364, 390 364 M390 364 C390 364, 390 364, 390 364"/><text class="sk-t sk-b" x="482" y="404.8" font-size="20" text-anchor="middle">(7.18, 2.82)</text></svg><figcaption>In short: Equation 1 as four small steps. On the right are the numbers of the first query of the example.</figcaption></figure>

### Method 1: Equation 1 from scratch, every matrix printed

Here is the same computation as code, so you can follow each table. The code needs `import math`, `import numpy as np`, `import torch` and `import torch.nn.functional as F`. NumPy is a Python library for tables of numbers. In NumPy, `@` is the matrix product and `.T` turns a table on its side.

```python
Q = np.array([[1., 0.], [0., 1.], [1., 1.]])     # 3 queries, one row per token
K = np.array([[2., 0.], [0., 2.], [1., 1.]])     # 3 keys
V = np.array([[10., 0.], [0., 10.], [5., 5.]])   # 3 values
d_k = Q.shape[1]                                  # 2 numbers per query and key

scores = Q @ K.T                                  # (3, 3): row i, column j = query i . key j
scaled = scores / np.sqrt(d_k)                    # divide every score by sqrt(2) = 1.414
e = np.exp(scaled - scaled.max(axis=1, keepdims=True))  # subtract the row maximum first: same softmax, no overflow
weights = e / e.sum(axis=1, keepdims=True)        # each row now adds up to 1
out = weights @ V                                 # (3, 2): each output row is a weighted average of the value rows
```

The script prints every table on the way:

```text
Q K^T  shape (3, 3)
     2.000   0.000   1.000
     0.000   2.000   1.000
     2.000   2.000   2.000
Q K^T / sqrt(d_k)  shape (3, 3)
     1.414   0.000   0.707
     0.000   1.414   0.707
     1.414   1.414   1.414
weights = softmax(rows)  shape (3, 3)
     0.576   0.140   0.284
     0.140   0.576   0.284
     0.333   0.333   0.333
row sums: [1.0, 1.0, 1.0]
output = weights V  shape (3, 2)
      7.18    2.82
      2.82    7.18
      5.00    5.00
```

Read the tables in order. `Q K^T` holds the raw dot products: row 1 is 2, 0 and 1, as we computed by hand. The second table is the same divided by 1.414. The softmax turns each row into weights, and the row sums show that each row adds up to 1. The last table is the output, and its row 1 is (7.18, 2.82), as by hand.

One line needs a word. Before the exponential, the code subtracts the largest score of each row. This does not change the softmax, because the same factor $$e^{-m}$$ then appears in the top and the bottom of the fraction, and it cancels. It only keeps $$e^{s}$$ from growing too large for the computer when a score is big.

> [!DEFINITION] Tensor and shape
> A **tensor** is a table of numbers with any number of axes: a vector has one axis, a matrix has two. Its **shape** lists the size of each axis. A shape of (2, 8, 10, 64) means 2 sentences, 8 heads, 10 tokens and 64 numbers per token.

### Method 2: the library function

PyTorch is the library that most Transformer code uses today. Below is Equation 1 as a PyTorch function, which the other pages on attention use again. It also takes an optional [mask](tr-three-uses-of-attention.md#the-mask-no-looking-ahead). The lines of the body follow the boxes of Figure 2: MatMul and Scale, then Mask, SoftMax and the last MatMul.

```python
def attention(Q, K, V, mask=None):
    """Equation 1: softmax(Q K^T / sqrt(d_k)) V.
    Q: (..., n_q, d_k)   K: (..., n_k, d_k)   V: (..., n_k, d_v)
    mask: True where a query may look at a key, False where it may not (None = no mask)."""
    d_k = Q.shape[-1]
    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)       # (..., n_q, n_k): every query against every key
    if mask is not None:
        scores = scores.masked_fill(~mask, float('-inf'))    # forbidden pairs get minus infinity, BEFORE the softmax
    weights = torch.softmax(scores, dim=-1)                  # (..., n_q, n_k): each row adds up to 1
    return weights @ V, weights                              # (..., n_q, d_v), (..., n_q, n_k)
```

PyTorch also has its own version, `torch.nn.functional.scaled_dot_product_attention`. We call both on the three tokens, and then on random tensors with the shape of a real attention step:

```python
Qt, Kt, Vt = (torch.tensor(a, dtype=torch.float32) for a in (Q, K, V))
ours, _ = attention(Qt, Kt, Vt)                       # Method 1: our function
lib = F.scaled_dot_product_attention(Qt, Kt, Vt)       # Method 2: the library
d1 = (ours - lib).abs().max().item()                   # the largest difference over all outputs
q, k, v = torch.randn(2, 8, 10, 64), torch.randn(2, 8, 10, 64), torch.randn(2, 8, 10, 64)   # (batch, heads, n, d_k)
ours, _ = attention(q, k, v)
lib = F.scaled_dot_product_attention(q, k, v)
d2 = (ours - lib).abs().max().item()
```

```text
three tokens, ours   : [[7.1797, 2.8203], [2.8203, 7.1797], [5.0, 5.0]]
three tokens, library: [[7.1797, 2.8203], [2.8203, 7.1797], [5.0, 5.0]]
max abs difference: 4.8e-07
random (batch 2, heads 8, n 10, d_k 64): output (2, 8, 10, 64), max abs difference 6.0e-07
```

The two methods agree to within $$6 \times 10^{-7}$$. That is not an error in either one. A computer stores each number of this kind with about 7 correct digits, and the library can add the products in a different order. The second test has 2 sentences, 8 heads, 10 tokens and 64 numbers per head. The `@` product works on the last two axes and repeats for every sentence and head, so one function handles both cases.

> [!TIP] Try it yourself
> Use the keys and values of this page with the query $$(0, 2)$$. Compute the scores, the scaled scores, the weights and the output.
>
> <details><summary>Show the answer</summary>
>
> The scores are 0, 4 and 2. Divided by 1.414 they are 0, 2.828 and 1.414. The exponentials are 1, 16.92 and 4.11, with the sum 22.03 (from unrounded scores). The weights are 0.045, 0.768 and 0.187. The output is $$(1.39, 8.61)$$.
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Attention is a weighted sum.** A query is compared with every key, and the values are mixed by how well the keys match.
> - **Equation 1,** $$\text{softmax}(QK^\top / \sqrt{d_k})V$$, does it in four steps: score, shrink, weigh, mix.
> - **All scores come from one matrix product,** so a graphics card computes them together.
> - **Our few lines of code** give the library's result to within $$6 \times 10^{-7}$$.

## Check yourself

<details><summary>What is the difference between a key and a value?</summary>

The key is compared with the query. The value is what goes into the mix. A word can have a key that is quite different from its value.

</details>

<details><summary>The query (1, 1) matches all three keys equally. What comes out?</summary>

The plain average of the three values, because each gets one third of the weight.

</details>

<details><summary>In which direction does the softmax work, along the rows or the columns?</summary>

Along the rows. Each query gets its own weights, and they add up to 1.

</details>

**Next:** one sign in the equation still has no reason: [why the square root](tr-why-divide-by-the-square-root.md)?

## The paper and the code

`tx_part3.py` computes the example. `tx_part3b.py` prints every matrix and compares with PyTorch.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) (NeurIPS 2017), §3.2 and §3.2.1 · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


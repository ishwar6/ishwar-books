---
title: "Train on All Words at Once, Write Word by Word"
description: "In training, a Transformer scores all the words of a known translation in one call. When it writes, it needs one call for each word. We do both by hand with a released model and get the same scores."
part: 1.3
covers: "§1 (parallel training); §3 (the decoder writes one symbol at a time)"
date: 2026-10-18
tags: [transformer, attention, machine-translation, recurrent-networks, nlp]
---

A pupil can learn from a finished translation by covering the page with a card. Slide the card down: read the words so far, guess the next one, look at the right answer, go on. Now give the page to fourteen pupils, and let each one guess a different word. They all work at the same time.

That is how a Transformer learns to translate. Writing a new translation is another matter, because there is no finished page. This page asks what runs in parallel and what does not. We do every step ourselves on a released English-to-German model. Its **encoder** reads the English sentence, and its **decoder** writes the German one.

## Training is parallel, writing is not

There is a subtle point that the abstract does not say. The Transformer's decoder still writes a translation one token at a time, because each new word depends on the words before it. The parallel speed-up is in **training**. During training, the correct German sentence is known in advance, so the model can predict every position at the same time. Giving the decoder the correct earlier words is called **teacher forcing**. Recurrent decoders used it too, but they still had to run their loop.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="In training, the correct sentence is known, so one call predicts every word. In writing, each word needs its own call."><text class="sk-t sk-c3 sk-b" x="16" y="30" font-size="23" text-anchor="start">training: one call</text><text class="sk-t sk-cq" x="584" y="30" font-size="19.5" text-anchor="end">the answer is known</text><path class="sk-f3" d="M28 104L572 104Q584 104 584 116L584 140Q584 152 572 152L28 152Q16 152 16 140L16 116Q16 104 28 104Z"/><path class="sk-l3 sk-hatch" d="M19.2 106.8 C19.2 106.8, 19.2 106.8, 19.2 106.8 M19.2 106.8 C19.2 106.8, 19.2 106.8, 19.2 106.8 M17.1 122.6 C24 117.2, 26.8 114.3, 32.6 106.7 M18 121.1 C22.4 117.7, 25.8 114.4, 30.3 107 M19.8 136.1 C29.2 125.9, 38 113.6, 43.3 108 M18.2 135.1 C24.5 126.6, 32 118.8, 42.7 107.2 M17.3 147.3 C30.2 136.6, 43.1 122.9, 53.2 105.5 M18.4 148.5 C29.5 135.4, 40.6 124.9, 54.7 106.8 M30.3 148 C38.2 138.4, 44.3 129, 66 108.8 M30.9 148.3 C43.8 135.1, 57.4 119.2, 66.4 107.9 M42.7 147.7 C51.2 138.1, 62 127.5, 76.7 106.2 M42.4 149.1 C54.4 134.2, 66.9 120.6, 78.9 107.6 M54.4 148.6 C63.7 135, 74.5 120.9, 90.1 105.3 M54 149.7 C63.1 139.2, 70.7 129.5, 90 106 M65.9 150 C70.9 140.1, 82.5 130.9, 100.8 109.4 M64.8 148.7 C75 138.5, 82.8 127.9, 102.6 108.3 M78.8 148.8 C85 138.6, 94.1 128.9, 114.4 106.2 M77.2 148.8 C91.1 134.3, 102.8 119.2, 115.2 106.9 M87.6 149.3 C102.5 138.8, 109.8 124, 124.6 105.4 M90.2 148.4 C98.6 139.3, 106.2 129.9, 127.1 107.3 M99.6 148.7 C113 135.1, 126.8 120.2, 139 105.3 M102.1 149.3 C114.2 135.2, 125.8 121.6, 137.7 108 M112.1 147 C127.9 132.9, 142.3 116.9, 150.4 108.7 M113 148.6 C126.7 132, 142.8 116.6, 150.2 107 M125.2 149.9 C133.8 139.7, 144.5 131.5, 164.2 106 M124.8 149.7 C138.2 133.5, 152.7 119.2, 162.1 106.7 M136.8 151.6 C149.3 136.2, 163.7 121.6, 174.7 109 M138 149.7 C144.2 140.2, 153.7 131.6, 173.2 107.7 M149.1 147.6 C164.6 133.4, 177.7 115.7, 185.8 108.4 M149.2 149.2 C160.2 137.6, 169.4 126, 185.3 108 M160.7 148.3 C171.1 139.7, 180.9 126.9, 197 107 M162.2 148.4 C173.1 135.6, 185.7 122.1, 197.8 107.1 M172.4 147.3 C183.3 137.6, 196.7 123.2, 211.9 108.5 M172.7 148.2 C183.2 138.4, 192.9 125.9, 210.2 107.9 M183 149.3 C199.8 132.2, 211 119.3, 222.2 107.2 M184.7 148.3 C194.5 139.4, 202.3 129.3, 222.9 107.6 M196.3 150.8 C207.8 134.4, 221.4 119.6, 235.7 105.8 M196.3 150.6 C207.3 136.7, 217.8 125.1, 234.5 107.7 M206.9 150.4 C217.2 140.5, 229.6 126.1, 247.3 105.3 M208 149.3 C218.7 137.9, 228 127.4, 245.6 106.6 M221.4 147.5 C235.3 134.3, 246.8 118.7, 256.3 106.8 M221.4 150.3 C232.8 134.6, 246.5 121.3, 257.8 106.6 M230.9 147.7 C241.7 141.1, 248.8 129.4, 269.7 105.2 M231.7 149 C242 139.4, 250.6 129.5, 268.5 106.3 M244.7 148.8 C251.9 139.9, 262.4 126.4, 279.3 108 M244.8 150.1 C257.1 132.4, 271.4 119.2, 280.4 106.9 M255.5 149.5 C264.9 143.1, 270.1 133.9, 294.8 108.4 M256.7 148.2 C267.9 136.4, 280 122.5, 292.9 105.9 M268.6 148.2 C277.9 141.7, 285.4 131.1, 305 107.4 M268.1 150.1 C279.5 136.2, 290.4 122.2, 304.3 106.9 M278.8 149.2 C290.1 140.6, 297.5 129.1, 317.8 105.1 M279.4 149.9 C293.5 134.7, 306.5 119.1, 317.1 107.4 M291.7 147.5 C301.2 137.7, 314.1 125.3, 327.3 105.1 M291.8 148.6 C303.7 136.5, 315.6 121.9, 328.5 107.7 M305.2 147.8 C314 140.8, 321 130.3, 341 105.1 M303.6 149.1 C314.4 137, 325.8 124.7, 341.8 107.7 M316 150.5 C324.1 136.7, 335.3 126.8, 353.5 106.7 M317.1 149.8 C327.6 135.4, 339.7 123.6, 354 107.8 M330 147 C336.2 139.6, 346.6 127.6, 363.4 104.5 M328.5 149.5 C336.8 139.6, 346.4 129.5, 364.8 106.3 M337.6 149.7 C353.7 135.5, 369.9 117.9, 377.2 109.4 M340.3 149.6 C354.7 132.1, 368.4 116.6, 376.6 106.9 M353 149.2 C366.2 135.2, 376.9 122.1, 389.4 108.1 M352.2 149.4 C363.2 133.4, 378 118.4, 389 106.4 M364.4 148.2 C375.4 138.4, 385.3 123.6, 400.5 107.2 M364 149.8 C374.9 137.4, 385.8 123.2, 400.1 106.5 M377.6 149 C383.5 135.6, 396 128.1, 410.6 106.8 M376.9 148.9 C386.9 138.3, 395.7 126.5, 411.8 107.3 M387.5 148.8 C402.3 132.9, 413.3 116.2, 423.2 105.5 M388.7 148.2 C398.8 138, 408 124.5, 425.4 107.1 M400.2 148.9 C412.2 135.1, 429.6 119.8, 435.4 107.1 M398.6 150 C407 141.6, 414.4 130.6, 435.6 107.6 M412.4 149.9 C424.3 138.5, 434.8 122, 447.1 108.6 M410.4 148.6 C421.1 137.8, 431.5 127.4, 448.5 106.9 M421.6 147.3 C435 136.4, 448.1 119, 461.9 108.3 M422.5 149.3 C434.8 137, 445.7 125, 460.1 106.4 M436.1 149 C446.3 135.6, 462.3 122.4, 471.2 106 M435.4 148.6 C445.5 136.3, 456.4 125.6, 473.1 107.2 M449.2 149.7 C458.5 138.1, 467.2 124.5, 482 107.2 M448.1 148.9 C455.8 138.9, 463.7 130, 484.8 106.3 M459.3 150.5 C466.3 141.2, 476.4 131.6, 494.8 105.7 M459.7 149.3 C467.5 138.9, 475.9 129.1, 496.1 106.8 M470.6 151.6 C479.6 136.1, 492.1 128.6, 506.1 105.4 M470.6 148.6 C486.1 133.5, 498.9 117, 508.5 106.9 M481 151.5 C493.7 138, 503.2 128.1, 521 107.7 M482.7 150.5 C494.6 135.8, 505.7 122.5, 519.7 108.1 M496.8 151.5 C507.8 135.7, 519.9 122.9, 530.1 105.8 M494.7 149 C509.1 132.7, 522.1 117.3, 532.7 106.3 M507.5 151.1 C519 137.1, 529.8 119.3, 543.9 108.2 M506.6 148.8 C514.5 139.8, 524.1 129.7, 543.9 106.4 M516.9 148.5 C531.6 133.5, 545.9 121.1, 555.6 106.5 M518.4 148.6 C527.1 137.2, 536.7 127.1, 556.3 107.4 M533.1 148 C545.4 130.1, 561.3 117.6, 568.5 106.6 M530.4 149.9 C543.5 134.2, 557.1 119.5, 567.2 106.9 M542 151.6 C557.1 133.9, 569.5 117.5, 580.6 105.3 M543.1 148.9 C552.8 138.1, 562.3 126.4, 578.7 108.1 M552.9 149.7 C562.9 139.8, 572.9 127.7, 582.9 116.6 M554 148.3 C562.9 139.1, 571.3 130.6, 580.7 119.6 M564.7 148.3 C572.7 141.8, 577.4 137.7, 581.9 133.4 M567.5 149.2 C570.7 146.6, 571.9 142.2, 581.1 131.7 M579 149.4 C579.1 147.7, 581 147.4, 582.2 144.9 M578.5 149.3 C579.4 148, 580.6 146.6, 581.8 145.6"/><path class="sk-l3" d="M28.4 104.8 C136.6 101.9, 246.3 102.3, 571.8 104.5 M27.9 103.6 C230 102.5, 431.3 103.1, 572.2 103.6 M572 104 C581.8 102.1, 584 106.7, 584.9 114.5 M571.8 104.4 C578.8 105.2, 582.8 108.7, 585.1 117.4 M584.3 114.1 C582.5 122.3, 583.8 128, 582 142 M584.3 116.3 C584.1 121.7, 583.4 125.6, 583 139.9 M584 140 C584.7 146, 578.6 154.1, 570.8 151.7 M585.1 138.5 C585.3 148.3, 579.7 152.1, 571.9 154 M571.4 152.2 C360.7 151.1, 148.8 151.9, 28.9 152.7 M572.2 152.4 C421.7 151.7, 270.4 151.5, 28 152 M28 152 C22.1 151.9, 18 145.9, 17.5 138.1 M26.3 150.4 C20.9 153.3, 15.9 148.9, 14.6 138.8 M14.6 138.5 C16.1 133.8, 16.9 125.3, 16.8 117.8 M16.2 139.5 C16 132.9, 15.3 126.7, 15.9 115.2 M16 116 C17.1 105.8, 21.6 103.1, 26.6 103.9 M17.2 116.9 C17.4 106.1, 19.1 102.4, 28 103.5 M28 104 C28 104, 28 104, 28 104 M28 104 C28 104, 28 104, 28 104"/><text class="sk-t sk-b" x="300" y="134.8" font-size="20" text-anchor="middle">decoder</text><path class="sk-f0" d="M52 184L168 184Q180 184 180 196L180 212Q180 224 168 224L52 224Q40 224 40 212L40 196Q40 184 52 184Z"/><path class="sk-l0" d="M51.7 184.7 C76.4 182.6, 97.3 184.7, 168.9 183.5 M52.2 184.4 C97.4 183.4, 143.8 184.4, 168.9 184.9 M168 184 C176.1 186, 180.3 190.1, 181.3 195.7 M167 184.1 C176.2 181.9, 182.1 189.7, 181.6 196.7 M180.5 194.9 C180.6 201.3, 178.7 208.5, 180.6 213.6 M179.2 196.4 C180.4 202.2, 180 208.7, 179.9 211.1 M180 212 C178.3 220.8, 174.2 223.8, 166.9 225.6 M181 212.8 C178.6 221.9, 177.9 223.2, 170.1 225.3 M169.5 225.3 C142.8 224.2, 118.6 225.2, 54.2 221.8 M168 225 C132.7 223.2, 96.5 224, 51.1 224.1 M52 224 C42.3 222, 42 220.6, 40.4 214 M51.4 222.4 C45.4 224.5, 40.8 220.7, 40.1 213.5 M41.6 211.7 C38.5 207.1, 40.1 204.8, 41 194.3 M40.7 212.1 C40.4 205.7, 40.7 199.5, 39.6 196.1 M40 196 C41.5 186.4, 42.2 183.8, 52.4 185.8 M41.7 196.2 C41.2 190, 46.5 185.1, 50.4 186.2 M52 184 C52 184, 52 184, 52 184 M52 184 C52 184, 52 184, 52 184"/><text class="sk-t" x="110" y="210.8" font-size="20" text-anchor="middle">start</text><path class="sk-l0" d="M108.4 179.6 C108.5 177.2, 110.2 171.6, 107.9 159.1 M110.6 179.6 C109.1 174.1, 109.6 169.6, 109.1 157.6"/><path class="sk-l0" d="M110.6 156.5 C111.6 159.5, 113.5 161.8, 116.4 168.3 M110.3 157.4 C111.9 160, 113.5 162.5, 116.6 168.2"/><path class="sk-l0" d="M110.1 157.6 C107.9 159.2, 107 161.9, 103.5 167.6 M109.7 157.1 C108.4 160.2, 106.6 162.7, 103.3 168.2"/><path class="sk-f0" d="M242 184L358 184Q370 184 370 196L370 212Q370 224 358 224L242 224Q230 224 230 212L230 196Q230 184 242 184Z"/><path class="sk-l0" d="M241.1 184.6 C265 182.1, 289.2 184.7, 359.9 185.2 M241.5 183.4 C273.9 185.2, 305.4 183.7, 358.5 183.8 M358 184 C368.1 184, 371.4 186.1, 368.4 196 M358 183.2 C366.9 183.7, 370.2 188.8, 368.3 193.6 M371.4 196.8 C370.5 199.3, 370.9 203.5, 368.9 213.5 M370.7 195.2 C369.4 202.1, 369.6 208.2, 370.8 211.5 M370 212 C371.9 218.7, 366.8 223.8, 357.4 224.3 M370.5 213.2 C367.9 218.3, 366.4 224.5, 358.7 222.6 M357.7 224.4 C323.1 222.7, 285.2 224.6, 244.1 223.8 M357.7 224.9 C328.6 224.7, 300.9 224.2, 241.6 224.6 M242 224 C234.4 223, 231.8 218.5, 230 211.9 M241.6 222.7 C232 226.4, 229.5 219.9, 230.7 214.2 M228.3 212 C229.5 207.6, 231.4 202.2, 228.6 195.9 M229.5 212.4 C229.9 207.7, 229.8 204.3, 230 195.4 M230 196 C228.8 188.6, 231.9 182.2, 240.6 184.6 M229 197.7 C230.7 190.3, 234.8 185.6, 244.2 182.2 M242 184 C242 184, 242 184, 242 184 M242 184 C242 184, 242 184, 242 184"/><text class="sk-t" x="300" y="210.8" font-size="20" text-anchor="middle">Die</text><path class="sk-l0" d="M297.8 179.4 C301.9 173.5, 298.2 172.8, 298.8 156.4 M299.9 180.8 C299.1 173.6, 300.3 166.7, 301 156.5"/><path class="sk-l0" d="M300.3 156.4 C301 159.8, 302.5 160.7, 306.7 168.9 M300.1 157 C302.4 160.6, 304.1 164, 306.4 167.9"/><path class="sk-l0" d="M299.9 157.6 C299 159.5, 297.7 160.8, 293.8 168.2 M300.2 156.7 C297.7 160.8, 295.5 165, 293.2 167.8"/><path class="sk-f0" d="M432 184L548 184Q560 184 560 196L560 212Q560 224 548 224L432 224Q420 224 420 212L420 196Q420 184 432 184Z"/><path class="sk-l0" d="M430.4 184.4 C453.6 184.6, 476.7 183.3, 546.4 182.5 M433.1 184.5 C473.5 184.8, 515.6 185.2, 548.1 184.9 M548 184 C555.7 181.9, 558.1 186.5, 559.9 196.3 M549 182.3 C557.5 185.6, 558.4 187.9, 560.1 195.5 M558.9 195.1 C560.9 200.9, 560.1 202, 560.8 213.4 M560.3 195.7 C559.8 202, 560.5 209.4, 560 212 M560 212 C561.1 221.1, 555 223.7, 547.9 223 M559.9 213.6 C562.4 219.7, 555 225.8, 547.4 224.9 M545.9 223.4 C526.5 224.3, 502.6 222.6, 434.1 225.8 M547.4 224.9 C503.4 224.1, 458.9 224.4, 432.2 225.1 M432 224 C422.2 224, 421.7 220.7, 419.7 209.9 M431.9 223 C423.7 223.3, 418.2 219.1, 421.2 209.8 M418.6 212.3 C420.5 208.1, 419.2 199.6, 419.9 197.5 M420 212.6 C419.7 208.2, 419.4 202.6, 420.3 196.4 M420 196 C420.5 186.5, 426 185.1, 433.3 183.4 M420.7 194.9 C420.1 185.6, 423.1 186, 432.9 183.2 M432 184 C432 184, 432 184, 432 184 M432 184 C432 184, 432 184, 432 184"/><text class="sk-t" x="490" y="210.8" font-size="20" text-anchor="middle">Katze</text><path class="sk-l0" d="M491.6 179.3 C490.3 174.2, 489.9 169.5, 489.7 158.2 M489.3 179.7 C490.7 170.8, 490.3 161.7, 490.6 157.6"/><path class="sk-l0" d="M490.1 156.3 C492.1 158.5, 493.2 161.1, 497.1 167.9 M489.9 156.6 C491.5 159.1, 492.6 161.8, 497.1 168.3"/><path class="sk-l0" d="M489.7 157.5 C488.5 159.7, 486.9 161.2, 482.6 168.9 M490 157.1 C488.4 159.2, 487.3 162, 483.1 168.2"/><path class="sk-l3" d="M107.8 100.3 C111.2 96.1, 110.1 90.8, 109.3 78.3 M110.4 99.5 C109.4 93.5, 110 88.1, 109.8 77.8"/><path class="sk-l3" d="M110.3 77.7 C111 80.1, 113.4 82.5, 116.9 88.6 M110.3 78.3 C112.1 81.3, 114 84.1, 116.8 89"/><path class="sk-l3" d="M109.9 77.3 C109 79.8, 107 82.6, 104 89.5 M109.6 78 C108.2 81.5, 106.2 84.3, 103.6 88.9"/><text class="sk-t sk-b" x="110" y="70" font-size="20" text-anchor="middle">Die</text><path class="sk-l3" d="M298.4 101.2 C298.4 97.7, 300.9 91.7, 298.8 77.4 M299.4 99.3 C299.6 93.7, 299.1 87.2, 299 77"/><path class="sk-l3" d="M300.6 78 C301.3 80.7, 303.4 82.8, 306.8 89.8 M299.9 78.2 C302.6 81.8, 304.6 85.4, 306.5 89.5"/><path class="sk-l3" d="M300.1 77.6 C299.3 80.3, 297.1 82.9, 293.8 89.2 M300.1 78 C297.7 82, 294.9 85.7, 293.3 89.4"/><text class="sk-t sk-b" x="300" y="70" font-size="20" text-anchor="middle">Katze</text><path class="sk-l3" d="M489.1 97.8 C489.4 94.9, 491.1 92.6, 488.4 76.5 M490.5 99.1 C489.9 91.7, 490.4 84.1, 490.4 78.4"/><path class="sk-l3" d="M489.2 78.4 C491.7 79.6, 492 83, 496.6 89.5 M490.3 78.2 C492.4 82.4, 495.2 86.8, 497 89.2"/><path class="sk-l3" d="M490.3 78 C488.2 80.9, 487.2 83.2, 483.7 88.9 M489.7 77.9 C488.8 80.3, 487.2 82.5, 483 89.1"/><text class="sk-t sk-b" x="490" y="70" font-size="20" text-anchor="middle">saß</text><path class="sk-l0 sk-dash" d="M15.9 251.5 C129.9 255.2, 243.9 253.9, 583.2 252.8 M15.8 252.4 C152.7 251.9, 289.1 252.3, 583.8 251.8"/><text class="sk-t sk-c2 sk-b" x="16" y="292" font-size="23" text-anchor="start">writing: one call per word</text><path class="sk-f2" d="M52 316L168 316Q180 316 180 328L180 356Q180 368 168 368L52 368Q40 368 40 356L40 328Q40 316 52 316Z"/><path class="sk-l2" d="M50.4 318.1 C73.1 315.6, 96.9 313.8, 167.3 316.2 M51.9 316.2 C82 316.1, 113.5 316.5, 168 315.3 M168 316 C174 315.6, 181.9 317.9, 180.9 327.3 M166 315.5 C177.3 316.5, 179.4 319.2, 181.4 326.9 M178.5 326.3 C181.6 335.6, 181.7 340.2, 180.2 357.5 M178.9 327.9 C180.9 337.8, 180 346.1, 180.7 355.5 M180 356 C178.4 364.4, 177.5 367.5, 169.7 367 M178 354.5 C180.1 366.1, 175.1 366.8, 167.8 369.3 M166.2 366.5 C129.1 367.2, 89.3 370.9, 54.1 367.9 M167.6 368.7 C135.5 367.1, 104.9 368.2, 51.9 368.7 M52 368 C45.4 367.3, 41.4 363.7, 40.8 355.5 M50.5 368 C44.7 366.4, 41.2 365.3, 40.8 356.2 M41.8 355.3 C40.4 348.7, 38 341.9, 40.7 328.1 M39 356.8 C40.8 349.3, 39.2 343.9, 41 327.4 M40 328 C41.9 321.8, 42.7 313.8, 51.4 315.8 M37.9 330.1 C38.1 321.3, 44.7 314.7, 50.9 313.6 M52 316 C52 316, 52 316, 52 316 M52 316 C52 316, 52 316, 52 316"/><text class="sk-t sk-b" x="110" y="348.8" font-size="20" text-anchor="middle">call 1</text><path class="sk-l2" d="M111.6 372.9 C109.9 375.9, 110.2 380.1, 110.7 394.4 M110.3 371.4 C108.9 377.7, 109.6 386.5, 110.5 395"/><path class="sk-l2" d="M110.1 395.9 C109.2 393.2, 107.9 391.1, 104 385.2 M110.2 396.3 C108.1 393, 106.2 389.2, 103.6 385.2"/><path class="sk-l2" d="M109.7 395.5 C110.9 394.4, 112.2 391.2, 116.3 384.6 M110.4 396 C112.2 392.6, 114.4 388.5, 116.4 385.1"/><text class="sk-t sk-b" x="110" y="420" font-size="20" text-anchor="middle">Die</text><path class="sk-l2" d="M143.8 413.9 C162.1 401.7, 177.7 388.3, 226.2 353.9 M145.2 411.2 C173.1 392.6, 200.5 371.9, 225.7 352.4"/><path class="sk-l2" d="M226.3 352.3 C224.4 354.4, 224.7 356.7, 221.7 364.1 M225.9 352.2 C224.6 356.6, 222.5 360.8, 221.2 364.1"/><path class="sk-l2" d="M225.9 351.9 C223.5 351.8, 220.5 352.5, 212.5 352.7 M226 351.9 C221.1 352.6, 215.6 352.7, 213.3 353.3"/><path class="sk-f2" d="M242 316L358 316Q370 316 370 328L370 356Q370 368 358 368L242 368Q230 368 230 356L230 328Q230 316 242 316Z"/><path class="sk-l2" d="M240.4 314.5 C267.3 312.9, 289.2 315.2, 357.8 317 M242.4 315 C266.2 316.8, 291.3 317.2, 359 315.6 M358 316 C365.3 316.4, 369.5 319.7, 369.2 326.8 M358.8 313.8 C367.2 318.5, 372.4 321.4, 369.6 326.5 M370.7 326 C370.3 338.3, 371.1 348.6, 372 357.3 M369.3 326.9 C369.3 333.5, 369.6 339, 370 355.3 M370 356 C369.3 361.9, 364.3 369.6, 356.1 367 M371.5 357.3 C371.6 362.3, 365.1 370.4, 358 369.5 M358.5 368.2 C322 369.5, 288.1 367.1, 244.1 366.9 M357.7 368.6 C322.1 369.2, 285.9 368.5, 241.8 367.4 M242 368 C234.8 366.9, 231.2 365.4, 231.3 356.3 M244.2 368.5 C232.7 365.9, 227.7 363.8, 230.5 354.8 M229.2 354.8 C230.7 345.4, 232.2 338.7, 229 327.2 M229.6 356.8 C229.5 344.8, 230.6 335.7, 230.3 326.9 M230 328 C230.4 321.3, 235.4 314.4, 240.5 315.9 M230.9 329.5 C232.1 318, 233 318.1, 240 317.8 M242 316 C242 316, 242 316, 242 316 M242 316 C242 316, 242 316, 242 316"/><text class="sk-t sk-b" x="300" y="348.8" font-size="20" text-anchor="middle">call 2</text><path class="sk-l2" d="M301.6 373.8 C299.4 378.3, 297.9 382.2, 301.2 395.2 M300.8 372.4 C298.8 377.3, 299 382.6, 299.3 395.3"/><path class="sk-l2" d="M300.1 396.2 C299.1 393.9, 297.2 391.8, 292.6 385.5 M299.6 395.8 C298.5 393, 296.8 390.6, 293.2 384.5"/><path class="sk-l2" d="M299.7 395.8 C300.9 393.6, 303.1 391.9, 306.5 384.9 M299.8 396.3 C301.8 392.7, 303.5 389.9, 306.8 385.2"/><text class="sk-t sk-b" x="300" y="420" font-size="20" text-anchor="middle">Katze</text><path class="sk-l2" d="M333.8 410.3 C352.5 399.2, 366.2 390, 416.7 350.3 M335.7 412.1 C359.6 394.2, 384.6 376.5, 416.7 352.7"/><path class="sk-l2" d="M416.3 352.6 C414.4 353.7, 414 357.5, 411.8 364.4 M416 351.8 C414.8 356.2, 412.8 359.9, 410.7 364.2"/><path class="sk-l2" d="M415.9 352.2 C413.4 352.7, 411.4 353.3, 402.7 353 M416.2 352.3 C411.7 352.8, 407.5 352.8, 402.9 353.4"/><path class="sk-f2" d="M432 316L548 316Q560 316 560 328L560 356Q560 368 548 368L432 368Q420 368 420 356L420 328Q420 316 432 316Z"/><path class="sk-l2" d="M430.4 315.3 C457 317.7, 477.1 315.3, 548.3 317.8 M432.9 315.9 C473.6 317.6, 515.6 318, 547.9 315.9 M548 316 C556.6 317.3, 561.4 321.6, 561.9 326.3 M547.3 316.6 C557.1 315.4, 560.4 318.5, 557.7 326.2 M558.4 330.1 C558.3 335.4, 559.7 341.5, 559.5 357.1 M559.6 328.1 C559.1 334.8, 560.7 343.2, 559.3 355.1 M560 356 C560.1 363.7, 555.6 367.2, 547 367 M560.6 355.7 C557.9 363.5, 555.2 368.9, 548.2 369.7 M546.5 369.9 C519.2 367.4, 486.8 367.7, 434 366 M547.8 368.5 C506.5 368.3, 464.6 368, 431.7 368.3 M432 368 C424.1 366.6, 421 362.7, 421.8 357.1 M433.5 369 C425.7 370.5, 419.2 362.4, 420.3 358.5 M420.9 354.3 C420.2 347.8, 421.3 342.2, 421.6 326.3 M420.2 356.8 C420.4 346, 419.8 336.6, 419.5 328.6 M420 328 C418.9 320.8, 423.7 315, 434 316.1 M419.5 328.9 C421.1 319.9, 426.3 316.4, 434 317 M432 316 C432 316, 432 316, 432 316 M432 316 C432 316, 432 316, 432 316"/><text class="sk-t sk-b" x="490" y="348.8" font-size="20" text-anchor="middle">call 3</text><path class="sk-l2" d="M491.6 370.2 C489.5 376.3, 490.5 379.9, 491.6 396.1 M489.1 371.1 C489.3 381.6, 491.2 390.6, 490.3 395.6"/><path class="sk-l2" d="M490.1 396.5 C489 393.2, 487.9 391, 482.8 384.3 M489.8 396.2 C488.9 393.8, 487.4 391.3, 483.6 384.6"/><path class="sk-l2" d="M489.7 396.1 C490.9 394.4, 492.4 391.1, 496.7 385.2 M489.9 395.9 C491.5 393.5, 492.7 391.3, 496.4 384.5"/><text class="sk-t sk-b" x="490" y="420" font-size="20" text-anchor="middle">saß</text><text class="sk-t" x="300" y="458" font-size="20" text-anchor="middle">Each new word goes back in as input.</text></svg><figcaption>In short: training knows the full answer, so all words are predicted together. Writing must go word by word.</figcaption></figure>

```text
== 4. Marian: score a known German sentence in one call, or write it one token per call
German tokens m = 14
teacher forcing: 1 decoder call gives logits of shape (1, 14, 58101) (one row per position), 67 ms
  the 14 predicted tokens equal the generated ones: True; mean loss 0.203
generation: 14 decoder calls, one per token, 146 ms
```

With the known German sentence of 14 tokens, one call of the decoder gives 14 rows of scores, one row for each position. (These raw scores are the **logits**.) Each row has 58,101 scores, one for each token in the vocabulary. The best token in each row is exactly the token that the model generated. Writing the same sentence from nothing needed 14 calls, one after the other. A recurrent decoder needs the loop in both cases; the Transformer needs it only when it writes.

> [!DEFINITION] Teacher forcing
> A way to train a decoder. At each position, the decoder gets the correct earlier words, not its own guesses, and it predicts the next word. Because all the inputs are known, a Transformer can compute the predictions for all positions in one pass. A mask stops each position from looking at later words ([the page on the mask](tr-three-uses-of-attention.md#the-mask-no-looking-ahead) shows it).

## Teacher forcing in code

The result with 1 decoder call came from one line, `model(**enc, labels=labels)`, and the library hid the work. Here we do each step ourselves with the same released model, so that nothing is hidden. The German sentence is the model's own translation of our English sentence: 14 tokens, the last one `</s>`.

**Step 1: shift the sentence.** At position $$t$$, the decoder must predict token $$t$$ of the German sentence. So its input at position $$t$$ must be the token *before* it. We build the input by putting a start token in front and dropping the last token:

```python
start = torch.tensor([[cfg.decoder_start_token_id]])          # Marian uses <pad> (id 58100) as the start token
dec_in = torch.cat([start, labels[:, :-1]], dim=1)            # (1, m): drop the last token, put start in front
dec_lib = shift_tokens_right(labels, cfg.pad_token_id, cfg.decoder_start_token_id)
```

`labels[:, :-1]` takes every token except the last one. The library has a function for this step, `shift_tokens_right`, and we compare with it.

**Step 2: one call for all positions.** We give the model the English ids and the whole shifted German input at once:

```python
with torch.no_grad():
    out = model(**src, decoder_input_ids=dec_in)
logits = out.logits                                           # (1, m, 58101): one row of scores per position
```

**Step 3: the loss by hand.** The softmax turns the scores into probabilities. The loss of one position is $$-\log p$$ of the right token. A probability of 1 gives a loss of 0, and a probability of 0.565 gives 0.571. The loss of the sentence is the mean over the positions:

$$
\text{loss} = -\frac{1}{m} \sum_{t=0}^{m-1} \log p\left(y_t \mid y_{<t},\ \text{English}\right)
$$

Here $$m = 14$$ is the number of German tokens, $$y_t$$ is the right token at position $$t$$, and $$y_{<t}$$ are the tokens before it. In code, `log_softmax` turns each row of scores into log-probabilities. Then we pick, in each row, the entry of the right token:

```python
logp = torch.log_softmax(logits, dim=-1)                      # (1, m, 58101)
logp_right = logp[0, torch.arange(m), labels[0]]              # (m,): log p of the right token at each position
loss_ours = -logp_right.mean()
with torch.no_grad():
    loss_lib = model(**src, labels=labels).loss               # Method 2: the library shifts and averages for us
```

The line with `torch.arange(m)` is the one that needs a second look. It picks one number from each row: row 0 at column `labels[0, 0]`, row 1 at column `labels[0, 1]`, and so on. The result is 14 log-probabilities, one per position. Here is the output, with a table of what the decoder reads and what it must predict at each position:

```text
== 2. Teacher forcing with Helsinki-NLP/opus-mt-en-de
  English ids (1, 12); German labels (1, 14): ['▁Der', '▁Hund', '▁saß', '▁auf', '▁der', '▁Matt', 'e', ',', '▁weil', '▁er', '▁müde', '▁war', '.', '</s>']
  decoder input (1, 14): ['<pad>', '▁Der', '▁Hund', '▁saß', '▁auf', '▁der', '▁Matt', 'e', ',', '▁weil', '▁er', '▁müde', '▁war', '.']
  same as the library shift_tokens_right: True
  one call: logits (1, 14, 58101)
  loss by hand 0.2030; library loss 0.2030; difference 1.5e-08
  pos   decoder reads   must predict  p(right)   top guess
    0           <pad>           ▁Der     0.796        ▁Der
    1            ▁Der          ▁Hund     0.946       ▁Hund
    2           ▁Hund           ▁saß     0.723        ▁saß
    3            ▁saß           ▁auf     0.782        ▁auf
    4            ▁auf           ▁der     0.767        ▁der
    5            ▁der          ▁Matt     0.915       ▁Matt
    6           ▁Matt              e     0.914           e
    7               e              ,     0.771           ,
    8               ,          ▁weil     0.837       ▁weil
    9           ▁weil            ▁er     0.565         ▁er
   10             ▁er          ▁müde     0.830       ▁müde
   11           ▁müde           ▁war     0.881        ▁war
   12            ▁war              .     0.900           .
   13               .           </s>     0.889        </s>
  top guess equals the label at 14 of 14 positions
```

Read the table diagonally. The token that position 1 must predict, `▁Hund`, is the token that position 2 reads. Each row may use only the tokens that the decoder read so far, in its own row and the rows over it. Our loss, 0.2030, equals the library's loss and the 0.203 of the one-line run.

The lowest probability is 0.565, for "er" at position 9. That is the word whose gender depends on "dog", six words back. The model is right, but less sure than anywhere else in the sentence. Links between distant words are often the hard part of a translation.

Why does this need a mask? Position 3 reads `▁saß`, and it must predict `▁auf`. But `▁auf` is also in the input, at position 4.

Without a mask, position 3 could look one place to the right and copy the answer. In training, the model could use this shortcut. The loss would look good, and the model would not learn to translate. The decoder's mask hides the later positions, so each row must really predict.

> [!DEFINITION] Logits
> The raw scores that a model gives to each token of the vocabulary, before the softmax. A higher logit means a more likely token. The softmax turns one row of 58,101 logits into 58,101 probabilities that add up to 1.

## Writing: one decoder call per token

When the model translates a new sentence, it does not have the German sentence. It must write it. Here is the generation loop written out, our **Method 1**:

```python
def greedy(model, src, max_new=40):
    """Method 1: our own generation loop. The encoder runs once; the decoder runs once per new token."""
    enc_out = model.get_encoder()(**src)                      # (1, 12, 512), reused at every step
    ys = torch.tensor([[cfg.decoder_start_token_id]])         # (1, 1): only the start token
    step_logits = []
    for _ in range(max_new):
        logits = model(encoder_outputs=enc_out, attention_mask=src.attention_mask, decoder_input_ids=ys).logits
        last = logits[:, -1].clone()                          # (1, 58101): scores for the next token only
        last[:, cfg.pad_token_id] = -float('inf')             # never write the start/pad token (generate does the same)
        nxt = last.argmax(-1, keepdim=True)                   # (1, 1): the most likely token
        step_logits.append(logits[0, -1])
        ys = torch.cat([ys, nxt], dim=1)                      # feed it back in: the input grows by one
        if nxt.item() == cfg.eos_token_id:
            break
    return ys, torch.stack(step_logits)
```

The encoder runs once, and its 12 vectors are kept. The decoder runs inside the loop. At each step, it reads all the tokens so far, and we keep only the scores of the last position. We pick the best token and append it, so `ys` grows from shape (1, 1) to (1, 2), (1, 3) and so on. The loop is the same chain as in a recurrent network: step 5 needs the token of step 4.

**Method 2** is the library's `model.generate` with one beam and no sampling, which is greedy decoding. We compare the two outputs, and we also compare the scores of our loop with the teacher-forced scores of Step 2:

```text
== 3. Writing the translation: our greedy loop against model.generate
  ours    : Der Hund saß auf der Matte, weil er müde war.  (14 decoder calls)
  generate: Der Hund saß auf der Matte, weil er müde war.
  same tokens: True
  max |teacher-forced logits - loop logits at the same position| = 1.0e-05
```

Our loop and the library write the same 14 tokens. The last line is the important one. The scores that the loop computed one step at a time equal the scores of the single teacher-forced call, to 0.00001. So for the same earlier words, the one parallel call computes what 14 separate calls compute. (The German sentence here is the model's own. With another translation, the earlier words differ, and so do the scores.)

The Transformer can train on all positions at once and use the same calculation when it writes.

One difference stays. In training, the earlier words are always correct. When it writes, they are its own words, and a mistake stays in the input.

Our loop is slow on purpose: at every step, it runs the decoder again over all the earlier tokens. Real code keeps the keys and values of earlier positions in a cache, so each step only computes the new position. That makes each step cheaper, but the steps still run in order.

<figure><img src="/img/papers/transformer/part1-run.png" alt="Terminal output of tx_part1.py: the shapes of the released model and its translation, the recurrence worked by hand, the GRU and attention timing table, teacher forcing against generation, and the path-length table" loading="lazy" /><figcaption>The full output of tx_part1.py, as it ran for this article. Section 4 is the comparison of this page.</figcaption></figure>

> [!TIP] Try it yourself
> The German target is "Der Hund schläft `</s>`". Write down the decoder input for teacher forcing. What must position 2 predict? (Count from 0.)
>
> <details><summary>Show the answer</summary>
>
> The input is the start token, then "Der", "Hund", "schläft". Position 2 reads "Hund" and must predict "schläft".
>
> </details>

> [!TAKEAWAYS] Key takeaways
> - **Training is parallel.** With the correct German sentence as input, our model scored all 14 tokens in 1 decoder call.
> - **Writing is not.** The same sentence took 14 calls, one for each token.
> - **The input is shifted by one place,** and a mask hides the later words. Without the mask, the model could copy the answer.
> - **With the same earlier words, both ways give the same scores,** to 0.00001.

## Check yourself

<details><summary>The loss at one position is −log <i>p</i>. What is it for the word "er", with <i>p</i> = 0.565?</summary>

$$-\log 0.565 = 0.571$$, much more than the mean of 0.203. The model was least sure there.

</details>

<details><summary>Why is the encoder outside the loop?</summary>

The English sentence does not change, so its vectors are computed once and used at every step.

</details>

<details><summary>What does a cache of keys and values save?</summary>

The repeated work on the earlier tokens. The steps still run one after the other.

</details>

**Next:** other teams had already removed the loop, so [what was still missing](tr-the-models-that-came-closest.md)?

## The paper and the code

`tx_part1.py` makes the first comparison. `tx_part1_scratch.py` holds the steps by hand.

[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [official code (tensor2tensor)](https://github.com/tensorflow/tensor2tensor) · [the released model](https://huggingface.co/Helsinki-NLP/opus-mt-en-de) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/transformer)


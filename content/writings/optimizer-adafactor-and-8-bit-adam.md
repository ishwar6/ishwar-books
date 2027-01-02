---
title: "Adafactor and 8-bit Adam: The Same Step from Less Memory"
description: "Adam stores two extra numbers for every weight. Adafactor replaces a whole table by its row and column sums. 8-bit Adam keeps the table and stores each number in one byte. Both derived, worked by hand and tested on a small language model."
date: 2027-01-02
tags: [optimizers, deep-learning, large-batch, training]
series: "Optimizers from the Ground Up"
series_part: 11
motif: waves
accent: "#7c9cff"
---

Adam keeps two averages for every weight: $$m$$, the average gradient, and $$v$$, the average squared gradient. Each is a 32-bit number, which takes 4 bytes. That makes **8 bytes for each weight**, only for the optimizer.

Take a model with 7 billion weights. The averages need $$7 \times 8 = 56$$ GB. The weights themselves, in 16-bit numbers, need 14 GB. So the notes of the optimizer are four times as large as the model. Often they decide whether a model fits on your GPU at all.

> [!TIP] The whole idea in one minute
> There are two ways to make the notes smaller. **Adafactor** stores fewer numbers: for a table of squared gradients it keeps only the sum of each row and each column, and rebuilds the rest. **8-bit Adam** stores all the numbers, but each in one byte in place of four.

<figure class="fig sketch"><svg viewBox="0 0 600 390" role="img" aria-label="Bytes that each optimizer keeps for one weight, drawn as rows of small boxes. AdamW keeps eight: four for m and four for v. 8-bit Adam keeps two. Adafactor keeps almost nothing in a large matrix."><text class="sk-t sk-b" x="20" y="34" font-size="21" text-anchor="start">kept for one weight, one box is one byte</text><text class="sk-t sk-b" x="20" y="90" font-size="20" text-anchor="start">AdamW</text><path class="sk-f1" d="M185 60L211 60Q216 60 216 65L216 99Q216 104 211 104L185 104Q180 104 180 99L180 65Q180 60 185 60Z"/><path class="sk-l1" d="M182.8 58.6 C192.1 60.4, 195.5 60.1, 209.3 58.6 M184.4 59.8 C193.1 60, 203.8 60, 210.9 59.2 M211 60 C213.4 58.6, 215.7 61.3, 216.5 66.7 M211.7 60.6 C216.8 59.5, 216.5 61.3, 216.7 67.2 M216 66.9 C216.6 77.4, 217.2 86.2, 215.6 101 M215.3 65.1 C215 74.6, 216.3 82.5, 216.4 99.9 M216 99 C214.6 102, 213.4 103.9, 209.7 106.2 M217.3 99.6 C214.9 101, 211.8 105, 208.7 101.7 M211.2 103.5 C202.5 104.9, 190.5 103.2, 187.2 105.3 M210 105 C205.1 103.9, 198 104.3, 186 103.8 M185 104 C183.3 105.8, 182 101.8, 178.3 97.6 M186.5 102.3 C182.2 106.1, 179 103.4, 182.3 100.2 M179.6 100.7 C182.1 86, 181.7 78.4, 180.4 66.3 M179.5 97.9 C179.4 85.7, 179.9 74.1, 180.3 65.6 M180 65 C180.7 63.4, 182.2 58.4, 186.3 58 M180.8 66.6 C181.5 61, 182.5 60.8, 186.6 61.7 M185 60 C185 60, 185 60, 185 60 M185 60 C185 60, 185 60, 185 60"/><text class="sk-t sk-b" x="198" y="88.8" font-size="20" text-anchor="middle">m</text><path class="sk-f1" d="M227 60L253 60Q258 60 258 65L258 99Q258 104 253 104L227 104Q222 104 222 99L222 65Q222 60 227 60Z"/><path class="sk-l1" d="M227.9 61.9 C231.6 59, 239.1 60, 252.6 61.3 M226.8 59 C237.2 59.3, 245.9 60.9, 253.4 58.9 M253 60 C258.1 58.1, 258 60.3, 258.9 63.5 M252.8 60.4 C255.1 61.2, 256.8 62.4, 259.1 66.4 M258.3 63.1 C256.6 73.7, 257.9 81.8, 256 101 M258.3 65.3 C258.1 72.9, 257.4 79, 257 98.9 M258 99 C258.7 100.4, 254.9 106.1, 251.8 103.7 M259.1 97.5 C259.3 102.6, 256 104.1, 252.9 106 M251.6 104.4 C243.1 103.7, 232 105.5, 229.2 105.7 M253.6 105 C246.5 104.7, 237.7 104.2, 227 103.9 M227 104 C225.8 103.9, 224 100.2, 223.5 97.1 M225.3 102.4 C224.6 105.3, 221.9 103.2, 220.6 97.8 M220.6 97.5 C222 89.9, 222.8 78.4, 222.8 66.8 M222.2 98.5 C221.9 89.1, 221.2 80.1, 221.9 64.2 M222 65 C223.1 59.5, 225.2 59.1, 225.6 59.9 M223.2 65.9 C223.4 59.8, 222.8 58.4, 227 59.5 M227 60 C227 60, 227 60, 227 60 M227 60 C227 60, 227 60, 227 60"/><text class="sk-t sk-b" x="240" y="88.8" font-size="20" text-anchor="middle">m</text><path class="sk-f1" d="M269 60L295 60Q300 60 300 65L300 99Q300 104 295 104L269 104Q264 104 264 99L264 65Q264 60 269 60Z"/><path class="sk-l1" d="M268.7 60.7 C275.4 58.4, 278.3 60.5, 295.9 59.5 M269.2 60.4 C279.1 59.3, 290.2 60.3, 295.9 60.9 M295 60 C298.4 62, 300.3 63.7, 301.3 64.7 M294 60.1 C298.6 57.9, 302.1 63.4, 301.6 65.7 M300.6 63.7 C300.9 76.8, 298.5 90.9, 300.8 101 M299 65.5 C300.3 78, 299.8 91.3, 299.9 97.9 M300 99 C298.3 103.2, 296.5 103.8, 293.9 105.6 M301 99.8 C298.6 104.2, 300.2 103.2, 297.1 105.3 M296.5 105.3 C288.9 103.3, 283.8 104.2, 271.2 101.8 M295 105 C287.8 103.3, 279.6 104.1, 268.1 104.1 M269 104 C263.9 102, 266 103, 264.4 101 M268.4 102.4 C267 104.5, 264.8 103, 264.1 100.5 M265.9 98.7 C261.9 89.3, 263.9 82.9, 265.2 62.9 M264.9 99.2 C264.5 85.7, 264.8 72.5, 263.5 65.1 M264 65 C265.5 60.1, 263.9 59.8, 269.4 61.8 M265.7 65.2 C265.2 63.7, 268.1 61.1, 267.4 62.2 M269 60 C269 60, 269 60, 269 60 M269 60 C269 60, 269 60, 269 60"/><text class="sk-t sk-b" x="282" y="88.8" font-size="20" text-anchor="middle">m</text><path class="sk-f1" d="M311 60L337 60Q342 60 342 65L342 99Q342 104 337 104L311 104Q306 104 306 99L306 65Q306 60 311 60Z"/><path class="sk-l1" d="M309.4 59.6 C314.9 62.1, 321.8 61.1, 334.9 62.1 M311.6 59.6 C315.9 59.3, 322 59.6, 336.1 60.6 M337 60 C338.8 61.5, 342.6 62.8, 343.7 65.8 M335.1 59.9 C342 59.6, 342.4 59.4, 344 64.9 M342.9 64.2 C340 73.1, 342.7 86.5, 341.1 101 M342 65.6 C341.2 76.3, 343.1 87.8, 342.7 99.2 M342 99 C342.3 101.5, 342.4 106, 336 103 M342.9 97.7 C342.9 100.8, 339.3 102.2, 336.2 104.7 M336.9 106.1 C329.5 102.1, 325.3 102.2, 313.2 102.3 M336.3 105 C329.1 104.1, 319.3 104.1, 311.3 104.2 M311 104 C306.5 104.4, 307.9 101.3, 305.2 100.5 M311.6 102.5 C309.5 103.7, 307.8 102.8, 307.5 98.2 M306.9 99.8 C307.1 93.2, 305.9 82.9, 307.6 63.4 M305.4 99.8 C307.1 89.1, 306.2 78.5, 305 66 M306 65 C308 60.6, 306.9 60.5, 313.2 59.3 M308.1 64.5 C307.1 62.5, 308.5 58.7, 312.9 59.9 M311 60 C311 60, 311 60, 311 60 M311 60 C311 60, 311 60, 311 60"/><text class="sk-t sk-b" x="324" y="88.8" font-size="20" text-anchor="middle">m</text><path class="sk-f2" d="M353 60L379 60Q384 60 384 65L384 99Q384 104 379 104L353 104Q348 104 348 99L348 65Q348 60 353 60Z"/><path class="sk-l2" d="M354.6 58.5 C358.7 60.8, 365.4 61, 378.2 60.3 M354 61 C360 60.8, 366.3 60.5, 378.6 60.3 M379 60 C383.5 61, 384.8 61.8, 386 67 M380.7 59.7 C380.4 61.3, 382.6 60.4, 386.5 64.1 M385.2 64.8 C384.3 73.8, 383.4 82.1, 385.9 100.9 M385 65.8 C384.3 74.6, 384.1 84.4, 383.3 98.2 M384 99 C381.9 104.3, 384 103.8, 378.2 104.9 M384.7 100 C382.3 102.4, 383.5 106.4, 380.4 104 M377.4 102.6 C370.1 106, 366.8 105.2, 355.2 102.8 M379.9 105 C368.2 104.9, 358.9 104, 352.3 104.3 M353 104 C349 102.5, 349.9 104.1, 346 99.9 M354.7 102.6 C351.9 102.9, 345.7 102.6, 345.8 100.8 M347.9 101 C347 85.9, 347 73.8, 350 63.9 M348.2 98.2 C347.5 92.6, 347.6 84.5, 348.8 64.7 M348 65 C346 61.2, 349.9 61.2, 352.5 61.2 M346.1 63.8 C348.9 61.3, 348.8 61.3, 353.3 57.7 M353 60 C353 60, 353 60, 353 60 M353 60 C353 60, 353 60, 353 60"/><text class="sk-t sk-b" x="366" y="88.8" font-size="20" text-anchor="middle">v</text><path class="sk-f2" d="M395 60L421 60Q426 60 426 65L426 99Q426 104 421 104L395 104Q390 104 390 99L390 65Q390 60 395 60Z"/><path class="sk-l2" d="M395.3 61.7 C398.2 60.1, 404.6 61.6, 421.5 58.6 M394.1 60.2 C402 60.8, 408.4 59.9, 421 60 M421 60 C423.8 60.5, 427.1 60.8, 424 63.8 M421.8 59.4 C423.8 58, 428 61.4, 423.9 63.3 M427.5 65.4 C424.3 76.9, 424 91.2, 426.3 100.9 M425.8 66 C426.5 72.9, 426.5 80.9, 426.2 99.4 M426 99 C425.9 102.7, 425.5 106, 420.3 102.4 M426.6 97.9 C426.6 104, 422.6 105.4, 419.5 103.3 M422.2 103.5 C415.1 104.9, 408.3 103.2, 397.2 103.3 M421.3 104.9 C414.7 103.5, 409 103.9, 395.6 104.4 M395 104 C391.6 104.9, 391.9 102.4, 391.2 99.4 M393.5 102.6 C389.3 102.1, 388.6 102.4, 389.2 98.5 M388.9 97.8 C391.3 85.4, 388.1 73.8, 387.9 64.4 M390.9 98.9 C389.1 89.2, 390.3 76.9, 390.4 65.5 M390 65 C388.4 61.7, 392.9 61.9, 396.3 58.7 M388.6 63 C390.8 60.1, 394.1 58.9, 393.7 60.4 M395 60 C395 60, 395 60, 395 60 M395 60 C395 60, 395 60, 395 60"/><text class="sk-t sk-b" x="408" y="88.8" font-size="20" text-anchor="middle">v</text><path class="sk-f2" d="M437 60L463 60Q468 60 468 65L468 99Q468 104 463 104L437 104Q432 104 432 99L432 65Q432 60 437 60Z"/><path class="sk-l2" d="M436.1 60.6 C442 58.8, 448.2 61.4, 464.9 61.2 M436.5 59.4 C443.9 60.8, 450.5 59.2, 463.5 59.8 M463 60 C468.5 60, 469.4 59.8, 466.4 65 M463 59.2 C467.2 59.7, 468.2 62.5, 466.3 62.6 M469.8 66 C468.6 73.2, 469.1 82.4, 466.7 100.9 M468.8 64 C467.4 78, 467.6 91, 469 98.4 M468 99 C469.9 101.1, 467.1 103.8, 462.4 104.3 M468.5 100.2 C465.9 100.6, 466.8 104.5, 463.7 102.6 M462.7 104.4 C455.7 103.7, 445.4 105.5, 439.1 103.8 M462.7 104.9 C456.1 104.4, 450.9 103.8, 436.6 104.6 M437 104 C434.1 103, 433.8 100.8, 432 98.9 M436.6 102.7 C431.7 106.4, 431.5 102.2, 432.7 101.2 M429.9 99 C431.2 89.3, 433.6 78.3, 430.3 64.9 M431.4 99.5 C431.7 90.4, 431.7 82.9, 431.9 64.2 M432 65 C430.8 62.3, 431.5 58.2, 435.6 60.6 M431 66.7 C432.7 64, 434.4 61.6, 439.2 58.2 M437 60 C437 60, 437 60, 437 60 M437 60 C437 60, 437 60, 437 60"/><text class="sk-t sk-b" x="450" y="88.8" font-size="20" text-anchor="middle">v</text><path class="sk-f2" d="M479 60L505 60Q510 60 510 65L510 99Q510 104 505 104L479 104Q474 104 474 99L474 65Q474 60 479 60Z"/><path class="sk-l2" d="M476.8 59.4 C485.9 58.2, 487.4 62, 503.8 59.4 M478.9 60.8 C485.8 60.8, 494.8 60.8, 506 59.5 M505 60 C508.8 59.5, 511.7 63.2, 508.8 66.2 M504.1 59 C510.6 61.5, 508.5 63.5, 508.8 66.9 M512.1 66.6 C508.6 73.9, 509.8 78, 511.4 100.9 M509.6 64.1 C509.6 76.3, 510 87.5, 509.6 99.7 M510 99 C509.5 103.9, 508.6 106, 504.5 106.2 M510.3 98.1 C510.3 102.2, 505.9 103.6, 502.9 101.9 M503.1 105.2 C496.3 103.2, 486.9 104.2, 481.1 104.3 M504.1 104.9 C497.4 105.2, 490.6 103.8, 479.9 104.7 M479 104 C476.6 105.5, 475.8 103.5, 472.9 98.4 M479.8 102.8 C474.1 105.6, 474.5 102, 476.1 98.8 M475.3 100.2 C476.4 88.8, 475.6 82.7, 472.7 65.4 M474.1 97.9 C474.3 87, 473.1 75.3, 473.5 65.1 M474 65 C473.2 62.9, 474.6 59, 479.4 58.1 M473.4 66 C474.5 62.8, 474.7 59.2, 479.6 60.9 M479 60 C479 60, 479 60, 479 60 M479 60 C479 60, 479 60, 479 60"/><text class="sk-t sk-b" x="492" y="88.8" font-size="20" text-anchor="middle">v</text><text class="sk-t" x="524" y="90" font-size="20" text-anchor="start">8 bytes</text><text class="sk-t sk-b" x="20" y="164" font-size="20" text-anchor="start">8-bit Adam</text><path class="sk-f1" d="M185 134L211 134Q216 134 216 139L216 173Q216 178 211 178L185 178Q180 178 180 173L180 139Q180 134 185 134Z"/><path class="sk-l1" d="M185.9 132.3 C189.3 135.9, 195 132.2, 211.1 136.1 M185.3 134 C194 134.1, 200.9 133.5, 210.2 133.2 M211 134 C213.1 133, 217.9 136.2, 215.2 137 M209.3 132.7 C213 132.1, 217.8 133.5, 215.2 140.1 M214 141.2 C216.9 151, 214.4 161.1, 215.8 174.8 M216.6 138.3 C216.7 148.6, 217.3 158, 216.5 172.7 M216 173 C217.5 176.2, 214.2 177.7, 210.7 177.7 M216.2 174.4 C213.6 177.8, 214.1 176.6, 211.1 180.2 M212 180.1 C200.8 176.1, 192.4 176.2, 187.1 178.8 M211.7 178.9 C202.7 177.8, 194.2 177.7, 184.9 178.8 M185 178 C183.2 177.5, 181.8 175.9, 182.1 171.9 M187 176.9 C180.6 178.8, 181.4 175.8, 178.4 175.5 M180.3 171 C180.3 166.6, 180.7 156.8, 179.1 139.9 M180.8 172.5 C180.9 164.4, 180.7 155.3, 179.1 139.9 M180 139 C179.6 137.4, 181.6 133.7, 187.1 134 M179.8 139.3 C180.4 135.6, 184.1 135.8, 184 132.7 M185 134 C185 134, 185 134, 185 134 M185 134 C185 134, 185 134, 185 134"/><text class="sk-t sk-b" x="198" y="162.8" font-size="20" text-anchor="middle">m</text><path class="sk-f2" d="M227 134L253 134Q258 134 258 139L258 173Q258 178 253 178L227 178Q222 178 222 173L222 139Q222 134 227 134Z"/><path class="sk-l2" d="M226.7 135.6 C233.2 134.6, 238.5 132.1, 254.4 134.3 M227.7 133.2 C235.9 134.1, 245.2 135, 252.7 132.9 M253 134 C257.8 132.4, 255.8 135.2, 257.6 138.1 M254.9 132.5 C256.4 133.9, 258.1 134.5, 257.7 139.3 M256.3 137.3 C256.9 147.3, 259.5 156.7, 256.2 174.8 M257.4 138.5 C256.7 146.9, 257.4 154.5, 257.1 173.9 M258 173 C257.1 174.6, 255.7 179.9, 252.8 179.5 M258.1 172.3 C258 174.4, 258.2 175.7, 255.3 179.5 M252.4 176.6 C241.4 180, 233.9 179.2, 229.1 179.3 M253.1 178.9 C244 178.6, 233.9 177.6, 225.9 179 M227 178 C225.7 180, 223.8 174.3, 222.9 171.4 M225.7 176.9 C223 178.1, 224.3 175.6, 221.8 173.2 M221.3 172.2 C220.3 159.3, 221.8 147.6, 221.4 140.4 M221.3 173.2 C221.2 161.1, 222 147.7, 222.9 138.6 M222 139 C222 133.6, 224.6 134.4, 226.5 135.9 M222.3 138.6 C222.2 134.4, 224.4 133.4, 229.5 135.4 M227 134 C227 134, 227 134, 227 134 M227 134 C227 134, 227 134, 227 134"/><text class="sk-t sk-b" x="240" y="162.8" font-size="20" text-anchor="middle">v</text><text class="sk-t" x="276" y="164" font-size="20" text-anchor="start">2 bytes (+ a scale a block)</text><text class="sk-t sk-b" x="20" y="238" font-size="20" text-anchor="start">Adafactor</text><path class="sk-f2" d="M181 224L185 224Q186 224 186 225L186 243Q186 244 185 244L181 244Q180 244 180 243L180 225Q180 224 181 224Z"/><path class="sk-l2" d="M180.7 224.1 C181.5 224, 182.3 223.7, 184.7 223.7 M181.2 224.1 C182.3 224, 183.8 224.1, 185 224.2 M185 224 C185.4 221.9, 184.1 222.9, 185.9 225.3 M186 222.3 C187.2 225.6, 184.4 224.2, 186.1 224.5 M184.8 224 C187 230.5, 186.1 231.8, 186.9 244.6 M186.4 224.7 C185.8 231.7, 186.6 240.1, 186 242.9 M186 243 C187.1 244.7, 184.6 243.7, 184.9 243 M185.9 244.6 C188.4 243.4, 184.7 245.8, 184.4 244.9 M184.6 243.9 C184.6 244.2, 183.6 243.8, 181.4 244.4 M184.9 244.2 C183.5 243.8, 182.1 243.9, 181 244.2 M181 244 C178.5 244, 181.7 244.3, 179.7 240.9 M180.9 243 C180.1 243.3, 178.2 242.7, 181.2 240.8 M178.5 243.3 C180.6 238.6, 179.1 229, 179.8 226.7 M180 243.7 C179.7 238.7, 179.4 232.5, 180.4 225.4 M180 225 C180.5 222.8, 182.3 225.1, 182.3 223.4 M180.7 223.9 C180.1 221.9, 179.4 226, 181.9 223.2 M181 224 C181 224, 181 224, 181 224 M181 224 C181 224, 181 224, 181 224"/><text class="sk-t" x="202" y="238" font-size="20" text-anchor="start">one for each row and column</text><path class="sk-l0 sk-dash" d="M20.6 273.7 C132.2 271.6, 244.1 271.6, 579.9 274.5 M19.7 273.9 C235.6 271.6, 450.7 271.5, 580.2 274.2"/><text class="sk-t" x="300" y="314" font-size="21" text-anchor="middle">a model of 7 billion weights:</text><text class="sk-t sk-c3 sk-b" x="300" y="352" font-size="24" text-anchor="middle">56 GB,  14 GB,  or far below 1 GB</text></svg><figcaption>The same model with three optimizers. Adafactor here runs without momentum, as in its paper.</figcaption></figure>

## Adafactor: the seats in a theatre

A theatre sold tickets, and you lost the seating plan. You only know how many people sat in each row and in each column. If row 3 was very full and column 5 was very full, then seat (3, 5) was most likely taken. You guess each seat from two totals.

Adafactor does this with $$v$$. A layer is a table of weights with $$n$$ rows and $$m$$ columns. Adam keeps $$n \times m$$ squared gradients. Adafactor keeps $$n$$ row sums and $$m$$ column sums. For a table of 4,096 by 4,096 this is 8,192 numbers and not 16,777,216.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A table of four squared gradients, 4 and 8 in the first row, 1 and 3 in the second. The row sums are 12 and 4, the column sums 5 and 11, the total 16. Row times column divided by the total gives back 3.75, 8.25, 1.25 and 2.75."><text class="sk-t sk-b" x="130" y="34" font-size="22" text-anchor="middle">the truth</text><text class="sk-t sk-c3 sk-b" x="446" y="34" font-size="22" text-anchor="middle">rebuilt from the sums</text><path class="sk-f1" d="M36 56L92 56Q98 56 98 62L98 118Q98 124 92 124L36 124Q30 124 30 118L30 62Q30 56 36 56Z"/><path class="sk-l1" d="M33.8 54.6 C49.1 56.6, 58.5 56.3, 90.3 54.6 M35.4 55.8 C54.6 56.4, 75.8 56.4, 91.9 55.2 M92 56 C95.1 54.6, 97.7 57.7, 98.5 63.7 M92.7 56.6 C98.4 55.5, 98.5 57.7, 98.7 64.2 M98 63.9 C98.7 81.1, 99.3 96.8, 97.6 120 M97.3 62.1 C96.8 77.5, 98.1 91.3, 98.4 118.9 M98 118 C96.6 121.7, 95.1 123.9, 90.7 126.2 M99.3 118.6 C96.9 120.7, 93.5 125, 89.7 121.7 M92.2 123.5 C72.6 125.1, 49.6 123.4, 38.2 125.3 M91 125 C78.9 123.7, 64.5 124.1, 37 123.8 M36 124 C33.6 125.8, 32 121.5, 28.3 116.6 M37.5 122.3 C32.5 126.1, 29 123.1, 32.3 119.2 M29.6 119.7 C32.1 97.7, 31.7 82.7, 30.4 63.3 M29.5 116.9 C29.2 96.5, 29.7 76.8, 30.3 62.6 M30 62 C30.7 59.7, 32.5 54.4, 37.3 54 M30.8 63.6 C31.5 57.3, 32.8 56.8, 37.6 57.7 M36 56 C36 56, 36 56, 36 56 M36 56 C36 56, 36 56, 36 56"/><text class="sk-t sk-b" x="64" y="98.2" font-size="24" text-anchor="middle">4</text><path class="sk-f3" d="M376 56L448 56Q454 56 454 62L454 118Q454 124 448 124L376 124Q370 124 370 118L370 62Q370 56 376 56Z"/><path class="sk-l3" d="M376.9 57.9 C389.8 54.6, 406.5 55.6, 447.6 57.3 M375.8 55 C403.3 55, 429.1 56.6, 448.4 54.9 M448 56 C453.8 54.1, 454 56.7, 454.9 60.5 M447.8 56.4 C450.8 57.2, 452.8 58.7, 455.1 63.4 M454.3 60.1 C452.7 75.9, 454 89.2, 452 120 M454.3 62.3 C454.2 74.8, 453.4 85.7, 453 117.9 M454 118 C454.7 120, 450.6 126.1, 446.8 123.7 M455.1 116.5 C455.3 122.3, 451.7 124.1, 447.9 126 M446.6 124.4 C420.2 123.6, 391.2 125.4, 378.2 125.7 M448.6 125 C428.7 124.6, 407.2 124.1, 376 123.9 M376 124 C374.1 123.9, 372 119.9, 371.5 116.1 M374.3 122.4 C372.9 125.3, 369.9 122.9, 368.6 116.8 M368.6 116.5 C369.9 102.4, 370.7 84.5, 370.8 63.8 M370.2 117.5 C369.9 101.9, 369.2 86.8, 369.9 61.2 M370 62 C371.1 55.8, 373.6 55.1, 374.6 55.9 M371.2 62.9 C371.4 56.1, 371.1 54.4, 376 55.5 M376 56 C376 56, 376 56, 376 56 M376 56 C376 56, 376 56, 376 56"/><text class="sk-t sk-b" x="412" y="97.5" font-size="22" text-anchor="middle">3.75</text><path class="sk-f1" d="M112 56L168 56Q174 56 174 62L174 118Q174 124 168 124L112 124Q106 124 106 118L106 62Q106 56 112 56Z"/><path class="sk-l1" d="M111.7 56.7 C124.4 54.4, 133.3 56.6, 168.9 55.5 M112.2 56.4 C133.9 55.3, 156.8 56.3, 168.9 56.9 M168 56 C172.1 58, 174.3 60.1, 175.3 61.7 M167 56.1 C172.2 53.9, 176.1 59.7, 175.6 62.7 M174.6 60.7 C175.1 81.9, 172.8 104.1, 174.8 120 M173 62.5 C174 83.2, 173.5 104.8, 173.9 116.9 M174 118 C172.3 122.8, 170.2 123.8, 166.9 125.6 M175 118.8 C172.6 123.9, 173.9 123.2, 170.1 125.3 M169.5 125.3 C155.5 123.6, 144.1 124.5, 114.2 121.8 M168 125 C151.4 123.3, 133.9 124.1, 111.1 124.1 M112 124 C106.3 122, 108 122.6, 106.4 120 M111.4 122.4 C109.4 124.5, 106.8 122.7, 106.1 119.5 M107.9 117.7 C103.6 102.7, 105.6 90.6, 107.2 59.9 M106.9 118.2 C106.5 96.1, 106.8 74.4, 105.5 62.1 M106 62 C107.5 56.4, 106.2 55.8, 112.4 57.8 M107.7 62.2 C107.2 60, 110.5 57.1, 110.4 58.2 M112 56 C112 56, 112 56, 112 56 M112 56 C112 56, 112 56, 112 56"/><text class="sk-t sk-b" x="140" y="98.2" font-size="24" text-anchor="middle">8</text><path class="sk-f3" d="M468 56L540 56Q546 56 546 62L546 118Q546 124 540 124L468 124Q462 124 462 118L462 62Q462 56 468 56Z"/><path class="sk-l3" d="M466.4 55.6 C481.1 58.7, 497.2 57.7, 537.9 58.1 M468.6 55.6 C482.7 55.7, 498.6 56, 539.1 56.6 M540 56 C542.4 57.5, 546.6 59.1, 547.7 62.8 M538.1 55.9 C545.7 55.6, 546.4 55.7, 548 61.9 M546.9 61.2 C543.7 76.6, 546.4 96.6, 545.1 120 M546 62.6 C545.2 80.5, 547 99.2, 546.7 118.2 M546 118 C546.3 121.2, 546.1 126, 539 123 M546.9 116.7 C546.9 120.5, 543 122.2, 539.2 124.7 M539.9 126.1 C521.7 122, 506.6 122.1, 470.2 122.3 M539.3 125 C516.2 124.1, 490.4 124.1, 468.3 124.2 M468 124 C462.8 124.4, 463.9 121, 461.2 119.5 M468.6 122.5 C465.8 123.7, 463.8 122.5, 463.5 117.2 M462.9 118.8 C463.3 107.4, 462.1 92.3, 463.6 60.4 M461.4 118.8 C463.2 101.5, 462.3 84.3, 461 63 M462 62 C464 57, 463.2 56.5, 470.2 55.3 M464.1 61.5 C463.1 58.8, 464.8 54.7, 469.9 55.9 M468 56 C468 56, 468 56, 468 56 M468 56 C468 56, 468 56, 468 56"/><text class="sk-t sk-b" x="504" y="97.5" font-size="22" text-anchor="middle">8.25</text><path class="sk-f1" d="M36 132L92 132Q98 132 98 138L98 194Q98 200 92 200L36 200Q30 200 30 194L30 138Q30 132 36 132Z"/><path class="sk-l1" d="M37.6 130.5 C47.7 132.7, 60.4 132.9, 91.2 132.3 M37 133 C50.1 132.5, 63.4 132.2, 91.6 132.3 M92 132 C97.1 133, 98.8 134.1, 100 140 M93.7 131.7 C94 133.3, 96.6 132.7, 100.5 137.1 M99.2 137.8 C98.1 151.8, 97.1 165.1, 99.9 195.9 M99 138.8 C98.6 153.7, 98.4 169.6, 97.3 193.2 M98 194 C95.9 200, 97.7 199.8, 91.2 200.9 M98.7 195 C96.3 198.1, 97.1 202.4, 93.4 200 M90.4 198.6 C75.3 202.4, 64.3 201.6, 38.2 198.8 M92.9 201 C69.8 201, 49.1 200, 35.3 200.3 M36 200 C31.4 198.5, 31.9 199.7, 28 194.9 M37.7 198.6 C34.2 198.9, 27.7 198.3, 27.8 195.8 M29.9 196 C29.1 172.6, 29.1 152.1, 32 136.9 M30.2 193.2 C29.7 182.9, 29.8 170.3, 30.8 137.7 M30 138 C28 133.5, 32.2 133.2, 35.5 133.2 M28.1 136.8 C30.9 133.6, 31.1 133.3, 36.3 129.7 M36 132 C36 132, 36 132, 36 132 M36 132 C36 132, 36 132, 36 132"/><text class="sk-t sk-b" x="64" y="174.2" font-size="24" text-anchor="middle">1</text><path class="sk-f3" d="M376 132L448 132Q454 132 454 138L454 194Q454 200 448 200L376 200Q370 200 370 194L370 138Q370 132 376 132Z"/><path class="sk-l3" d="M376.3 133.7 C388.4 132.5, 404 133.9, 448.5 130.6 M375.1 132.2 C394.7 132.7, 412.9 131.7, 448 132 M448 132 C451.4 132.5, 455.1 133.1, 452 136.8 M448.8 131.4 C451.5 130, 456 133.8, 451.9 136.3 M455.5 138.4 C452.1 157.7, 451.9 179.9, 454.3 195.9 M453.8 139 C454.4 151, 454.4 164.1, 454.2 194.4 M454 194 C453.9 198.4, 453.2 202, 447.3 198.4 M454.6 192.9 C454.6 199.7, 450.3 201.4, 446.5 199.3 M449.2 199.5 C429.1 200.9, 409.3 199.2, 378.2 199.3 M448.3 200.9 C431.8 199.7, 416.2 200, 376.6 200.4 M376 200 C371.9 200.9, 371.9 198.1, 371.2 194.4 M374.5 198.6 C369.6 198.1, 368.6 198.1, 369.2 193.5 M368.9 192.8 C371.3 172.9, 368 153.8, 367.9 137.4 M370.9 193.9 C368.9 177.1, 370 157.8, 370.4 138.5 M370 138 C368.4 134.1, 373.3 133.9, 377.3 130.7 M368.6 136 C370.8 132.4, 374.5 130.9, 374.7 132.4 M376 132 C376 132, 376 132, 376 132 M376 132 C376 132, 376 132, 376 132"/><text class="sk-t sk-b" x="412" y="173.5" font-size="22" text-anchor="middle">1.25</text><path class="sk-f1" d="M112 132L168 132Q174 132 174 138L174 194Q174 200 168 200L112 200Q106 200 106 194L106 138Q106 132 112 132Z"/><path class="sk-l1" d="M111.1 132.6 C123 130.6, 135.2 133.2, 169.9 133.2 M111.5 131.4 C127.2 132.9, 142.1 131.4, 168.5 131.8 M168 132 C174.1 132, 175.4 132.1, 172.4 138 M168 131.2 C172.9 131.7, 174.2 134.8, 172.3 135.6 M175.8 139 C174.5 152.5, 175 168, 172.7 195.9 M174.8 137 C173.6 159.5, 173.8 180.9, 175 193.4 M174 194 C175.9 196.7, 172.8 199.8, 167.4 200.3 M174.5 195.2 C171.9 196.3, 172.4 200.5, 168.7 198.6 M167.7 200.4 C151.5 199.4, 132 201.2, 114.1 199.8 M167.7 200.9 C153.6 200.5, 140.9 200, 111.6 200.6 M112 200 C108.4 199, 107.8 196.5, 106 193.9 M111.6 198.7 C106 202.4, 105.5 197.9, 106.7 196.2 M103.9 194 C105 177.6, 107.4 159.9, 104.3 137.9 M105.4 194.5 C105.5 180.3, 105.5 167.8, 105.9 137.2 M106 138 C104.8 134.6, 105.9 130.2, 110.6 132.6 M105 139.7 C106.7 136.3, 108.8 133.6, 114.2 130.2 M112 132 C112 132, 112 132, 112 132 M112 132 C112 132, 112 132, 112 132"/><text class="sk-t sk-b" x="140" y="174.2" font-size="24" text-anchor="middle">3</text><path class="sk-f3" d="M468 132L540 132Q546 132 546 138L546 194Q546 200 540 200L468 200Q462 200 462 194L462 138Q462 132 468 132Z"/><path class="sk-l3" d="M465.8 131.4 C484.1 130.3, 494.8 134.1, 538.8 131.4 M467.9 132.8 C488.6 133.3, 511.3 133.4, 541 131.5 M540 132 C544.4 131.5, 547.7 135.5, 544.8 139.2 M539.1 131 C546.3 133.5, 544.5 135.8, 544.8 139.9 M548.1 139.6 C544.5 151.7, 545.7 160.5, 547.4 195.9 M545.6 137.1 C545.5 156.7, 545.8 175.3, 545.6 194.7 M546 194 C545.5 199.5, 544.3 202, 539.5 202.2 M546.3 193.1 C546.3 197.9, 541.5 199.6, 537.9 197.9 M538.1 201.2 C516.1 199.4, 491.5 200.4, 470.1 200.3 M539.1 200.9 C519.3 201.4, 499.4 200, 468.9 200.7 M468 200 C465 201.5, 463.8 199.2, 460.9 193.4 M468.8 198.8 C462.5 201.6, 462.5 197.7, 464.1 193.8 M463.3 195.2 C464.7 177.9, 463.9 166.1, 460.7 138.4 M462.1 192.9 C462.2 174.5, 461 155.4, 461.5 138.1 M462 138 C461.2 135.2, 462.9 131, 468.4 130.1 M461.4 139 C462.5 135.1, 463.1 131.2, 468.6 132.9 M468 132 C468 132, 468 132, 468 132 M468 132 C468 132, 468 132, 468 132"/><text class="sk-t sk-b" x="504" y="173.5" font-size="22" text-anchor="middle">2.75</text><circle class="sk-f2" cx="222" cy="90" r="27"/><path class="sk-l2" d="M211.3 64.9 C216 62.5, 223.6 63.9, 229 65.7 C234.3 67.5, 240.1 71.3, 243.3 75.8 C246.5 80.3, 248.5 87.3, 247.9 92.9 C247.3 98.5, 243.7 105.7, 239.8 109.5 C235.8 113.3, 229.6 115.3, 224.1 115.5 C218.6 115.7, 211.3 113.8, 206.7 110.6 C202.1 107.4, 198 101.5, 196.5 96.1 C195 90.6, 195 83, 198 77.9 C200.9 72.9, 210.8 68.1, 214.2 65.7 C217.6 63.3, 218.3 63.4, 218.4 63.6 M229.2 63 C234.6 64.1, 240.3 69.8, 243.3 74.4 C246.2 78.9, 247.1 84.4, 246.9 90.1 C246.7 95.9, 245.8 104.7, 242.1 108.8 C238.5 113, 230.9 114.5, 225 115 C219.2 115.5, 211.2 114.8, 206.8 111.8 C202.5 108.9, 200.2 102.8, 198.9 97.3 C197.7 91.8, 197.2 84.4, 199.3 79 C201.4 73.7, 206.6 67.9, 211.5 65.4 C216.4 62.9, 225.8 64.3, 228.8 64 C231.7 63.8, 229.6 63.5, 229.5 63.9"/><text class="sk-t sk-b" x="222" y="97.48" font-size="22" text-anchor="middle">12</text><circle class="sk-f2" cx="222" cy="166" r="27"/><path class="sk-l2" d="M232.3 140.5 C237.3 142.2, 242.8 148.8, 245.3 153.8 C247.8 158.9, 248.7 165.3, 247.4 171 C246.1 176.6, 242 184.1, 237.5 187.7 C232.9 191.3, 225.5 192.9, 220.1 192.6 C214.6 192.3, 208.5 190, 204.8 186.1 C201.1 182.2, 198.6 175, 197.7 169.2 C196.8 163.4, 196.7 156.2, 199.4 151.5 C202.1 146.9, 208 142.9, 213.9 141.4 C219.7 139.8, 230.6 141.3, 234.6 142.3 C238.7 143.3, 238.4 146.7, 238.2 147.3 M223.8 138.7 C228.9 138.8, 235.1 143.3, 239.3 147.2 C243.5 151.1, 248.4 156.5, 248.8 161.9 C249.2 167.4, 245.4 174.8, 241.9 179.9 C238.5 185, 233.4 191.1, 228.3 192.6 C223.1 194.1, 215.5 191.6, 210.8 188.9 C206.2 186.3, 202.9 181.8, 200.4 176.7 C198 171.6, 195.1 163.9, 196.1 158.4 C197 152.9, 201.7 147, 206.1 143.7 C210.4 140.5, 219.4 139.8, 222.3 139 C225.1 138.1, 223.3 137.8, 223.3 138.6"/><text class="sk-t sk-b" x="222" y="173.48" font-size="22" text-anchor="middle">4</text><circle class="sk-f2" cx="64" cy="246" r="27"/><path class="sk-l2" d="M65.9 218.5 C71.1 218.7, 77.5 222.4, 81.6 226.7 C85.6 230.9, 89.8 238.3, 90.1 244.3 C90.5 250.3, 87.1 258.3, 83.9 262.9 C80.7 267.4, 75.9 270.4, 70.7 271.5 C65.5 272.6, 57.6 271.9, 52.6 269.5 C47.6 267.1, 42.9 262.2, 40.8 257 C38.8 251.9, 38.8 244.1, 40.4 238.5 C41.9 233, 45.4 226.9, 49.9 223.6 C54.4 220.3, 64.1 219, 67.3 218.6 C70.5 218.2, 69.2 220.3, 69.1 220.9 M60.4 219.2 C65.1 218.3, 72.1 221.4, 76.8 224.5 C81.6 227.6, 87.2 232.2, 88.8 237.7 C90.4 243.3, 88.5 252.4, 86.5 257.8 C84.4 263.2, 81.5 267.7, 76.6 270.2 C71.7 272.7, 62.5 273.9, 57.1 272.7 C51.8 271.6, 47.7 267.8, 44.6 263.2 C41.6 258.6, 38.6 251.3, 38.9 245.2 C39.1 239.2, 42.6 231.2, 46.3 226.7 C50 222.3, 58.4 219.6, 61 218.6 C63.7 217.7, 62.4 220.8, 62.5 221.3"/><text class="sk-t sk-b" x="64" y="253.48" font-size="22" text-anchor="middle">5</text><circle class="sk-f2" cx="140" cy="246" r="27"/><path class="sk-l2" d="M135.4 218.7 C140.4 217.6, 147.6 219.9, 152.5 223.1 C157.4 226.2, 162.8 232.4, 164.9 237.6 C166.9 242.8, 166.9 248.9, 164.9 254.4 C162.8 259.9, 157.5 267.3, 152.6 270.4 C147.7 273.6, 140.7 274.4, 135.3 273.3 C129.8 272.3, 123.2 268.6, 119.9 264.1 C116.5 259.6, 114.9 252.4, 115.1 246.3 C115.3 240.2, 116.2 232.3, 121.1 227.7 C126.1 223, 139.5 219.3, 144.7 218.4 C150 217.5, 152.9 221.9, 152.5 222.5 M134.4 220.5 C139.6 219, 146.7 220.2, 151.3 222.4 C155.9 224.6, 159.8 228.7, 162 233.6 C164.2 238.6, 165.4 246.5, 164.3 252 C163.2 257.6, 159.7 263.6, 155.3 267 C150.8 270.4, 142.9 272.7, 137.6 272.5 C132.3 272.3, 127.5 270, 123.4 266 C119.3 262.1, 114 254.9, 113.1 248.9 C112.1 243, 114.3 235.3, 117.8 230.3 C121.3 225.3, 131.5 220.6, 133.9 219.1 C136.3 217.6, 132.2 221.2, 132.4 221.5"/><text class="sk-t sk-b" x="140" y="253.48" font-size="22" text-anchor="middle">11</text><text class="sk-t sk-b" x="222" y="253" font-size="22" text-anchor="middle">16</text><path class="sk-l3 sk-thick" d="M264.3 126.1 C283.7 126.1, 300.7 127.2, 353 127.4 M263.6 126.9 C282.5 127.2, 299.8 128.5, 353.1 128.3"/><path class="sk-l3" d="M351.7 128.5 C349.6 129.8, 347.1 130.4, 340.1 135.4 M352 128.1 C349.4 129.2, 347.2 131, 340.6 134.7"/><path class="sk-l3" d="M351.2 128.1 C350.2 126.8, 347.6 125.2, 340.6 121.4 M352.1 127.8 C349 125.9, 346.4 124.3, 340.8 121.2"/><text class="sk-t sk-c2 sk-b" x="300" y="322" font-size="24" text-anchor="middle">12 × 5 ÷ 16 = 3.75</text><text class="sk-t" x="300" y="364" font-size="21" text-anchor="middle">keep only the orange numbers, never the blue ones</text></svg><figcaption>Four numbers rebuilt from their sums. In a table of 2 by 2 this saves nothing. In a large one it saves almost everything.</figcaption></figure>

### Where the formula comes from

Suppose each squared gradient is a row part times a column part: $$v_{ij} = a_i b_j$$. This is a guess about the table, and we will test it. Now add up a row, a column and the whole table.

Row $$i$$ has the same $$a_i$$ everywhere, so it comes out of the sum:

$$
r_i = \sum_j a_i b_j = a_i \sum_j b_j, \qquad c_j = \sum_i a_i b_j = b_j \sum_i a_i
$$

The total is $$s = \sum_i \sum_j a_i b_j = \big(\sum_i a_i\big)\big(\sum_j b_j\big)$$. Multiply a row sum by a column sum:

$$
r_i\, c_j = a_i b_j \Big(\sum_j b_j\Big)\Big(\sum_i a_i\Big) = a_i b_j\, s
$$

Divide by $$s$$, and the value is back:

$$
\hat v_{ij} = \frac{r_i\, c_j}{s}
$$

- $$r_i$$ is the sum of row $$i$$, and $$c_j$$ is the sum of column $$j$$.
- $$s$$ is the sum of all entries. It is also the sum of all $$r_i$$, so you need not store it.

If the guess is right, the formula is exact. If not, it is an estimate. In the sketch, the true value 4 came back as $$12 \times 5 / 16 = 3.75$$. The row and column sums of the rebuilt table are always right.

> [!DEFINITION] Rank-1 table
> A table in which every entry is a row number times a column number. All its rows are multiples of each other. You can store it as one column and one row.

## The other parts of Adafactor

Three small changes come with it.

**A memory that grows.** Adam uses a fixed $$\beta_2$$ and must correct the start. Adafactor lets the share of the new gradient shrink with time:

$$
\hat\beta_{2,t} = 1 - t^{-0.8}
$$

At step 1 this is 0, so the average is simply the first squared gradient. There is nothing to correct. At step 2 the new gradient counts for 57%, and at step 3 for 42%.

**Clip the update.** A long memory is slow. If gradients suddenly grow, the old average is too small, and the step is too large. So Adafactor measures the typical size of the whole update, $$\text{RMS}(U)$$, the root of the mean square. If it is above 1, the update is divided by it:

$$
U_t = \frac{G_t}{\sqrt{\hat V_t}}, \qquad \bar U_t = \frac{U_t}{\max(1,\ \text{RMS}(U_t))}
$$

**A relative step.** The step is a share of the typical size of the weights, close to the idea of [LAMB](optimizer-lars-and-lamb.md):

$$
W_{t+1} = W_t - \rho_t\, \max(\epsilon_2,\ \text{RMS}(W_t))\, \bar U_t
$$

$$\rho_t$$ is the learning rate as a share. The small number $$\epsilon_2 = 0.001$$ lets a table of zeros start to move.

There is no $$m$$. The paper leaves momentum out to save its memory. You can add it, and then you pay 4 bytes for each weight again.

### Three steps by hand

Take one lone weight, $$w = 5$$, and a share of $$\rho = 0.1$$. Its gradients are 2, 2 and then suddenly 10. A lone weight has no row or column, so $$v$$ is kept as it is. Its RMS is its own size.

| Step | $$g$$ | Share of new | $$v$$ | $$u = g/\sqrt{v}$$ | After the clip | Step $$0.1\,w\,\bar u$$ | New $$w$$ |
|---|---|---|---|---|---|---|---|
| 1 | 2 | 1 | 4 | 1 | 1 | 0.5 | 4.5 |
| 2 | 2 | 0.574 | 4 | 1 | 1 | 0.45 | 4.05 |
| 3 | 10 | 0.415 | 43.9 | 1.51 | 1 | 0.405 | 3.645 |

In step 3 the gradient is five times larger. Without the clip, the step would be 51% too long.

## 8-bit Adam: one byte for each number

The second way keeps both averages and writes each number in one byte. A byte has only 256 different values. How can it hold an average that may be 0.9 or 0.0000001?

> [!DEFINITION] Quantization
> Storing a number as the index of the nearest value in a short list. The list is the same for all numbers, so you store only the index.

The simple way is to find the largest number in the whole table and to cut the range up to it into equal parts. Then one large value spoils everything. Take the block $$(0.9,\ -0.3,\ 0.02,\ 0.001)$$ with 127 equal parts on each side. One part is $$0.9 / 127 = 0.0071$$. The last number is only a seventh of a part, so it becomes 0. Adam then thinks that this weight has no gradient at all.

The [paper of Dettmers and others](https://arxiv.org/abs/2110.02861) has two main repairs:

1. **Blocks.** Cut the table into blocks of 2,048 numbers. Each block has its own largest value, so one outlier harms only its own block. The cost is one 4-byte number for each block.
2. **Levels that are dense near zero.** Most averages are small. So put many of the 256 values near zero, and few near 1.

The step itself is still done in 32 bits. Each block is unpacked, used, and packed again. There is a third repair for the table of word vectors: it gets its own normalization and keeps 32-bit averages.

## In code

The memory of Adafactor for one table, and its step:

```python
new = t ** -0.8                                   # share of the new gradient
row = (1 - new) * row + new * (g * g).mean(1, keepdim=True)
col = (1 - new) * col + new * (g * g).mean(0, keepdim=True)
v   = row @ col / row.mean()                      # rebuilt, never stored
u   = g / v.sqrt()
u   = u / max(1.0, rms(u))                        # clip the update
w   = w - lr * max(1e-3, rms(w)) * u
```

It uses means in place of sums. The division by the mean of the rows makes the result the same. PyTorch has it built in:

```python
opt = torch.optim.Adafactor(model.parameters(), lr=0.01)   # beta2_decay=-0.8, d=1.0
```

Here `lr` is the largest share; after many steps it falls as $$1/\sqrt{t}$$. Our rule and this one agree to 16 digits after 25 steps. For 8-bit Adam, the authors' library has `bitsandbytes.optim.AdamW8bit`. We wrote our own small version, because we wanted to see inside.

## A real run: the same model, a quarter of the notes or less

**First: is the guess about rows and columns any good?** We trained a small letter model with Adam for 200 steps and looked at its $$v$$. Then we rebuilt each table from its sums.

What counts is the size of the step, so we compared $$\sqrt{v}$$. In the two largest tables, 91% and 95% of the values came within a factor of two. In the attention table only 77% did. So it is a rough estimate, not a copy.

**Second: what does one byte lose?** We packed the average gradients of the same model in four ways. "Typical error" is the middle one of all relative errors.

| Levels | Scale | Typical error | Became exactly zero |
|---|---|---|---|
| Equal parts | one for everything | 100% | 77% |
| Equal parts | one for each block | 2.5% | 3.9% |
| Dense near zero | one for everything | 5.1% | 0.0% |
| Dense near zero | one for each block | 1.6% | 0.0% |

**Third: does the model still learn?** It has 409,600 weights and reads 27 signs: the letters and the space.

We gave every optimizer five learning rates and two random starts to choose the best one. Then it ran for 400 steps with three new starts. A lower loss is better.

| Optimizer | Loss on new text | Bytes for each weight |
|---|---|---|
| AdamW | 1.932 | 8.00 |
| Adafactor | 1.895 | 0.06 |
| 8-bit AdamW, blocks, dense levels | 1.916 | 2.12 |
| 8-bit AdamW, equal parts, one scale | 2.865 | 2.12 |

<figure class="fig"><svg viewBox="0 0 720 192" role="img" aria-label="Held-out loss of a letter model. AdamW 1.932, Adafactor 1.895, 8-bit Adam 1.916, 8-bit, naive 2.865."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="190.0" y1="20" x2="190.0" y2="158"/><text class="t-tick" x="190.0" y="174.0" text-anchor="middle">1.8</text><line class="grid" x1="263.3" y1="20" x2="263.3" y2="158"/><text class="t-tick" x="263.3" y="174.0" text-anchor="middle">2.0</text><line class="grid" x1="336.7" y1="20" x2="336.7" y2="158"/><text class="t-tick" x="336.7" y="174.0" text-anchor="middle">2.2</text><line class="grid" x1="410.0" y1="20" x2="410.0" y2="158"/><text class="t-tick" x="410.0" y="174.0" text-anchor="middle">2.4</text><line class="grid" x1="483.3" y1="20" x2="483.3" y2="158"/><text class="t-tick" x="483.3" y="174.0" text-anchor="middle">2.6</text><line class="grid" x1="556.7" y1="20" x2="556.7" y2="158"/><text class="t-tick" x="556.7" y="174.0" text-anchor="middle">2.8</text><line class="grid" x1="630.0" y1="20" x2="630.0" y2="158"/><text class="t-tick" x="630.0" y="174.0" text-anchor="middle">3.0</text><text class="t-title" x="12.0" y="34.0" text-anchor="start">held-out loss, lower is better</text><text class="t-note" x="178.0" y="62.0" text-anchor="end">AdamW</text><line class="l3" x1="229.6" y1="58" x2="245.9" y2="58"/><g class="mark"><title>AdamW: 1.932, from 1.908 to 1.952</title><circle class="s3 ring" cx="238.5" cy="58" r="6"/></g><text class="t-note" x="644.0" y="62.0" text-anchor="start">1.932</text><text class="t-note" x="178.0" y="89.0" text-anchor="end">Adafactor</text><line class="l2" x1="220.9" y1="85" x2="229.0" y2="85"/><g class="mark"><title>Adafactor: 1.895, from 1.884 to 1.906</title><circle class="s2 ring" cx="224.7" cy="85" r="6"/></g><text class="t-note" x="644.0" y="89.0" text-anchor="start">1.895</text><text class="t-note" x="178.0" y="116.0" text-anchor="end">8-bit Adam</text><line class="l1" x1="223.6" y1="112" x2="239.4" y2="112"/><g class="mark"><title>8-bit Adam: 1.916, from 1.892 to 1.935</title><circle class="s1 ring" cx="232.6" cy="112" r="6"/></g><text class="t-note" x="644.0" y="116.0" text-anchor="start">1.916</text><text class="t-note" x="178.0" y="143.0" text-anchor="end">8-bit, naive</text><line class="l4" x1="580.3" y1="139" x2="580.7" y2="139"/><g class="mark"><title>8-bit, naive: 2.865, from 2.865 to 2.865</title><circle class="s4 ring" cx="580.5" cy="139" r="6"/></g><text class="t-note" x="644.0" y="143.0" text-anchor="start">2.865</text><text class="t-tick" x="410.0" y="190.0" text-anchor="middle">held-out loss, three seeds</text></svg><figcaption>The same small model with four ways to remember. Three reach about the same loss. The simple 8-bit version does not learn.</figcaption></figure>

8-bit AdamW is as good as AdamW with about a quarter of the memory. Adafactor is even a little better here, with less than 1% of it. The simple version never gets below a loss of 2.86. Most of its averages were rounded to zero, and the steps became useless.

One warning: Adafactor's best share was 0.16, and the smallest one that we tried, 0.02, gave a clearly worse loss of 2.23. The PyTorch default is smaller still, 0.01. Do not judge Adafactor by its default.

![A terminal window with the rebuilt table, the errors of one byte and the loss of each optimizer](/img/writings/optimizers/o3_memory-run.png)

*The output of our script `o3_memory.py`.*

**What this does not show.** The run is very short and the model is tiny. Our 8-bit levels follow the idea of the paper but are not its exact list. And we measured only memory and loss, not speed.

## What the papers claim

<figure class="narrow"><img src="/img/writings/optimizers/o3-adafactor.png" alt="The abstract of the Adafactor paper with the row and column sums highlighted" loading="lazy" /><figcaption>From <a href="https://arxiv.org/abs/1804.04235">Adafactor: Adaptive Learning Rates with Sublinear Memory Cost</a>, Shazeer and Stern, 2018.</figcaption></figure>

On English to German translation, the Adafactor authors report a score close to Adam's: 25.4 against 25.6, when only the table of squares is replaced. When they kept only one average for each column, training failed, with a score of 0.3.

![A table from the 8-bit optimizer paper that compares 32-bit Adam, Adafactor and 8-bit Adam on many tasks](/img/writings/optimizers/o3-8bit.png)

*From [8-bit Optimizers via Block-wise Quantization](https://arxiv.org/abs/2110.02861), Dettmers, Lewis, Shleifer and Zettlemoyer. The Adafactor in this table uses momentum, so it saves less.*

The 8-bit authors report the same quality as 32-bit on every task. For a language model of 1.5 billion weights they saved 8.5 GB. A [benchmark of 2026](https://arxiv.org/abs/2607.04033) by another group trained a model of 1 billion weights with both. 8-bit Adam reached a perplexity of 14.53 against 14.48 for AdamW, where lower is better. Adafactor reached 14.92.

## Adafactor and 8-bit Adam at a glance

| | |
|---|---|
| Stores per weight | Adafactor: almost nothing in a large table. 8-bit Adam: 2 bytes. Adam: 8 bytes |
| Extra cost | Adafactor: a product of two lists. 8-bit Adam: packing and unpacking |
| Settings | Adafactor: $$\eta$$ as a share, 0.01 in PyTorch, with warm-up. 8-bit Adam: the settings of AdamW |
| Good at | large models on small memory |
| Weak at | Adafactor: needs its own tuning, has no momentum. 8-bit Adam: needs a library that fits your hardware |
| Used by | [T5](https://arxiv.org/abs/1910.10683) (Adafactor). [PaLM](https://arxiv.org/abs/2204.02311) used Adafactor too, but without the row and column trick |

If you already use AdamW and memory is short, try 8-bit AdamW first: you need no new settings. Use Adafactor when even 2 bytes are too much.

> [!TAKEAWAYS]
> - Adam's two averages take 8 bytes for each weight, more than the model itself.
> - Adafactor rebuilds the squared gradients from row sums and column sums: $$\hat v_{ij} = r_i c_j / s$$.
> - The formula is exact when every entry is a row part times a column part.
> - 8-bit Adam keeps every number in one byte, with a scale for each block of 2,048.
> - Levels that are dense near zero matter, because most averages are small.

## Check yourself

<details>
<summary>A table has row sums 6 and 2 and column sums 4 and 4. What does Adafactor rebuild in the first row, first column?</summary>

The total is 8. So $$6 \times 4 / 8 = 3$$.

</details>

<details>
<summary>Why does Adafactor need no bias correction?</summary>

Its decay starts at 0. The first average is the first squared gradient itself and not a mix with zero.

</details>

<details>
<summary>Why is one scale for the whole table bad in 8-bit Adam?</summary>

One very large number stretches the scale. Many small averages then become exactly zero.

</details>

<details>
<summary>A model has 1 billion weights. How much do the averages take in Adam and in 8-bit Adam?</summary>

8 GB and about 2 GB.

</details>

## The next problem

Both methods compress what Adam remembers. But does the step need all those numbers at all? The next optimizer throws away every size and keeps only plus or minus: [Lion](optimizer-lion.md).


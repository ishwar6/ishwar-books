---
title: "DeepSeek's Vision Models: VL2, Janus and DeepSeek-OCR"
description: "How DeepSeek turns an image into tokens: VL2 tiles, the two encoders of Janus, optical compression in DeepSeek-OCR, and what the main models took."
date: 2026-11-10
tags: [deepseek, llm, code, math, theorem-proving, vision, ocr]
series: "DeepSeek, From the Ground Up"
series_part: 29
motif: blocks
accent: "#c98500"
---

[The page before this one](deepseek-proofs-and-provers.md#proofs-a-checker-as-the-reward) showed how DeepSeek trains models to write proofs. Those models, like the ones for code and maths, are side models: each tested one idea that the main line could use. This page covers the side models that read images and documents. It ends with the full list of what moved into the main models.

One number shows why this line matters. DeepSeek-OCR can read a page of 900 to 1,000 text tokens back from only 100 vision tokens. On 14 test pages of that length, its average precision was 96.8%.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A zoom-in. A 1920 by 1080 screenshot is cut into a grid of 4 by 2 tiles. One tile is enlarged: it is 384 by 384 pixels with 27 by 27 patches. These are padded to 28 by 28 and squeezed 2 by 2 into 14 by 14, that is 196 tokens."><text class="sk-t sk-b" x="150" y="28" font-size="21" text-anchor="middle">1920 x 1080 screenshot</text><path class="sk-f0" d="M20 48L70 48Q76 48 76 54L76 104Q76 110 70 110L20 110Q14 110 14 104L14 54Q14 48 20 48Z"/><path class="sk-l0" d="M17.8 46.6 C31.9 48.5, 40.1 48.3, 68.3 46.6 M19.4 47.8 C36.5 48.3, 55.6 48.3, 69.9 47.2 M70 48 C73.1 46.6, 75.7 49.7, 76.5 55.7 M70.7 48.6 C76.4 47.5, 76.5 49.7, 76.7 56.2 M76 55.9 C76.7 71.3, 77.3 85.1, 75.6 106 M75.3 54.1 C74.9 67.9, 76.2 80.1, 76.4 104.9 M76 104 C74.6 107.7, 73.1 109.9, 68.7 112.2 M77.3 104.6 C74.9 106.7, 71.5 111, 67.7 107.7 M70.2 109.5 C52.8 111.1, 31.9 109.4, 22.2 111.3 M69 111 C58.3 109.8, 45.4 110.2, 21 109.8 M20 110 C17.6 111.8, 16 107.5, 12.3 102.6 M21.5 108.3 C16.5 112.1, 13 109.1, 16.3 105.2 M13.6 105.7 C16.1 85.7, 15.7 72.7, 14.4 55.3 M13.5 102.9 C13.2 84.7, 13.7 67.3, 14.3 54.6 M14 54 C14.7 51.7, 16.5 46.4, 21.3 46 M14.8 55.6 C15.5 49.3, 16.8 48.8, 21.6 49.7 M20 48 C20 48, 20 48, 20 48 M20 48 C20 48, 20 48, 20 48"/><path class="sk-f0" d="M88 48L138 48Q144 48 144 54L144 104Q144 110 138 110L88 110Q82 110 82 104L82 54Q82 48 88 48Z"/><path class="sk-l0" d="M88.9 49.9 C97.4 46.8, 109.7 47.8, 137.6 49.3 M87.8 47 C107.1 47.2, 124.7 48.7, 138.4 46.9 M138 48 C143.8 46.1, 144 48.7, 144.9 52.5 M137.8 48.4 C140.8 49.2, 142.8 50.7, 145.1 55.4 M144.3 52.1 C142.7 66.5, 144 78.4, 142 106 M144.3 54.3 C144.2 65.4, 143.4 75.1, 143 103.9 M144 104 C144.7 106, 140.6 112.1, 136.8 109.7 M145.1 102.5 C145.3 108.3, 141.7 110.1, 137.9 112 M136.6 110.4 C118.8 109.6, 98.3 111.5, 90.2 111.7 M138.6 111 C124.8 110.6, 109.4 110.1, 88 109.9 M88 110 C86.1 109.9, 84 105.9, 83.5 102.1 M86.3 108.4 C84.9 111.3, 81.9 108.9, 80.6 102.8 M80.6 102.5 C81.9 90.2, 82.7 74, 82.8 55.8 M82.2 103.5 C81.9 89.6, 81.2 76.1, 81.9 53.2 M82 54 C83.1 47.8, 85.6 47.1, 86.6 47.9 M83.2 54.9 C83.4 48.1, 83.1 46.4, 88 47.5 M88 48 C88 48, 88 48, 88 48 M88 48 C88 48, 88 48, 88 48"/><path class="sk-f0" d="M156 48L206 48Q212 48 212 54L212 104Q212 110 206 110L156 110Q150 110 150 104L150 54Q150 48 156 48Z"/><path class="sk-l0" d="M155.7 48.7 C167.2 46.4, 174.9 48.6, 206.9 47.5 M156.2 48.4 C175.6 47.3, 196.1 48.3, 206.9 48.9 M206 48 C210.1 50, 212.3 52.1, 213.3 53.7 M205 48.1 C210.2 45.9, 214.1 51.7, 213.6 54.7 M212.6 52.7 C213.1 71.7, 210.7 91.7, 212.8 106 M211 54.5 C212.1 73, 211.6 92.3, 211.9 102.9 M212 104 C210.3 108.8, 208.2 109.8, 204.9 111.6 M213 104.8 C210.6 109.9, 211.9 109.2, 208.1 111.3 M207.5 111.3 C194.8 109.5, 184.7 110.5, 158.2 107.8 M206 111 C191.3 109.3, 175.6 110.1, 155.1 110.1 M156 110 C150.3 108, 152 108.6, 150.4 106 M155.4 108.4 C153.4 110.5, 150.8 108.7, 150.1 105.5 M151.9 103.7 C147.7 90.3, 149.7 79.7, 151.2 51.9 M150.9 104.2 C150.5 84.5, 150.8 65, 149.5 54.1 M150 54 C151.5 48.4, 150.2 47.8, 156.4 49.8 M151.7 54.2 C151.2 52, 154.5 49.1, 154.4 50.2 M156 48 C156 48, 156 48, 156 48 M156 48 C156 48, 156 48, 156 48"/><path class="sk-f2" d="M224 48L274 48Q280 48 280 54L280 104Q280 110 274 110L224 110Q218 110 218 104L218 54Q218 48 224 48Z"/><path class="sk-l2" d="M222.4 47.6 C232.7 50.4, 244.4 49.4, 271.9 50.1 M224.6 47.6 C234 47.5, 245.2 47.8, 273.1 48.6 M274 48 C276.4 49.5, 280.6 51.1, 281.7 54.8 M272.1 47.9 C279.7 47.6, 280.4 47.7, 282 53.9 M280.9 53.2 C277.7 66.8, 280.5 85, 279.1 106 M280 54.6 C279.2 70.5, 281 87.3, 280.7 104.2 M280 104 C280.3 107.2, 280.1 112, 273 109 M280.9 102.7 C280.9 106.5, 277 108.2, 273.2 110.7 M273.9 112.1 C260.8 108.1, 251 108.1, 226.2 108.3 M273.3 111 C257.8 110.1, 239.6 110.1, 224.3 110.2 M224 110 C218.8 110.4, 219.9 107, 217.2 105.5 M224.6 108.5 C221.8 109.7, 219.8 108.5, 219.5 103.2 M218.9 104.8 C219.3 94.7, 218 80.9, 219.6 52.4 M217.4 104.8 C219.2 89.3, 218.3 73.9, 217 55 M218 54 C220 49, 219.2 48.5, 226.2 47.3 M220.1 53.5 C219.1 50.8, 220.8 46.7, 225.9 47.9 M224 48 C224 48, 224 48, 224 48 M224 48 C224 48, 224 48, 224 48"/><path class="sk-f0" d="M20 116L70 116Q76 116 76 122L76 172Q76 178 70 178L20 178Q14 178 14 172L14 122Q14 116 20 116Z"/><path class="sk-l0" d="M21.6 114.5 C30.5 116.7, 42 116.9, 69.2 116.3 M21 117 C32.7 116.6, 44.5 116.3, 69.6 116.3 M70 116 C75.1 117, 76.8 118.1, 78 124 M71.7 115.7 C72 117.3, 74.6 116.7, 78.5 121.1 M77.2 121.8 C76.1 134.4, 75.2 146.3, 77.9 173.9 M77 122.8 C76.5 136.1, 76.3 150.3, 75.3 171.2 M76 172 C73.9 178, 75.7 177.8, 69.2 178.9 M76.7 173 C74.3 176.1, 75.1 180.4, 71.4 178 M68.4 176.6 C54.9 180.3, 45.4 179.5, 22.2 176.8 M70.9 179 C50.1 179, 31.7 178, 19.3 178.3 M20 178 C15.4 176.5, 15.9 177.7, 12 172.9 M21.7 176.6 C18.2 176.9, 11.7 176.3, 11.8 173.8 M13.9 174 C13.1 152.8, 13.1 134.6, 16 120.9 M14.2 171.2 C13.6 162.2, 13.8 150.8, 14.8 121.7 M14 122 C12 117.5, 16.2 117.2, 19.5 117.2 M12.1 120.8 C14.9 117.6, 15.1 117.3, 20.3 113.7 M20 116 C20 116, 20 116, 20 116 M20 116 C20 116, 20 116, 20 116"/><path class="sk-f0" d="M88 116L138 116Q144 116 144 122L144 172Q144 178 138 178L88 178Q82 178 82 172L82 122Q82 116 88 116Z"/><path class="sk-l0" d="M88.3 117.7 C96 116.3, 107.2 117.7, 138.5 114.6 M87.1 116.2 C101.1 116.7, 113.7 115.8, 138 116 M138 116 C141.4 116.5, 145.1 117.1, 142 120.8 M138.8 115.4 C141.5 114, 146 117.8, 141.9 120.3 M145.5 122.4 C142.1 139.6, 141.9 159.7, 144.3 173.9 M143.8 123 C144.5 133.6, 144.5 145.3, 144.2 172.4 M144 172 C143.9 176.4, 143.2 180, 137.3 176.4 M144.6 170.9 C144.6 177.7, 140.3 179.4, 136.5 177.3 M139.2 177.5 C125.3 178.9, 111.7 177.2, 90.2 177.3 M138.3 178.9 C126.6 177.6, 115.7 178, 88.6 178.4 M88 178 C83.9 178.9, 83.9 176.1, 83.2 172.4 M86.5 176.6 C81.6 176.1, 80.6 176.1, 81.2 171.5 M80.9 170.8 C83.3 152.9, 80.1 135.9, 79.9 121.4 M82.9 171.9 C80.9 157.1, 82.1 139.7, 82.4 122.5 M82 122 C80.4 118.1, 85.3 117.9, 89.3 114.7 M80.6 120 C82.8 116.4, 86.5 114.9, 86.7 116.4 M88 116 C88 116, 88 116, 88 116 M88 116 C88 116, 88 116, 88 116"/><path class="sk-f0" d="M156 116L206 116Q212 116 212 122L212 172Q212 178 206 178L156 178Q150 178 150 172L150 122Q150 116 156 116Z"/><path class="sk-l0" d="M155.1 116.6 C165.8 114.6, 176.8 117.2, 207.9 117.2 M155.5 115.4 C169.6 116.9, 182.8 115.3, 206.5 115.8 M206 116 C212.1 116, 213.4 116.1, 210.4 122 M206 115.2 C210.9 115.7, 212.2 118.8, 210.3 119.6 M213.8 123 C212.5 134.8, 213 148.6, 210.7 173.9 M212.8 121 C211.5 141.1, 211.7 160.3, 213 171.4 M212 172 C213.9 174.7, 210.8 177.8, 205.4 178.3 M212.5 173.2 C209.9 174.3, 210.4 178.5, 206.7 176.6 M205.7 178.4 C191.3 177.4, 173.7 179.3, 158.1 177.8 M205.7 178.9 C193.1 178.5, 181.9 177.9, 155.6 178.6 M156 178 C152.4 177, 151.8 174.5, 150 171.9 M155.6 176.7 C150 180.4, 149.5 175.9, 150.7 174.2 M147.9 172 C149.1 157.4, 151.5 141.6, 148.3 121.9 M149.4 172.5 C149.6 159.7, 149.5 148.6, 149.9 121.2 M150 122 C148.8 118.6, 149.9 114.2, 154.6 116.6 M149 123.7 C150.7 120.3, 152.8 117.6, 158.2 114.2 M156 116 C156 116, 156 116, 156 116 M156 116 C156 116, 156 116, 156 116"/><path class="sk-f0" d="M224 116L274 116Q280 116 280 122L280 172Q280 178 274 178L224 178Q218 178 218 172L218 122Q218 116 224 116Z"/><path class="sk-l0" d="M221.8 115.4 C235.7 114.2, 242 118.1, 272.8 115.4 M223.9 116.8 C238 117.1, 254.1 117.1, 275 115.5 M274 116 C278.4 115.5, 281.7 119.5, 278.8 123.2 M273.1 115 C280.3 117.5, 278.5 119.8, 278.8 123.9 M282.1 123.6 C278.5 134.4, 279.7 141.9, 281.4 173.9 M279.6 121.1 C279.5 138.7, 279.9 155.3, 279.6 172.7 M280 172 C279.5 177.5, 278.3 180, 273.5 180.2 M280.3 171.1 C280.3 175.9, 275.5 177.6, 271.9 175.9 M272.1 179.2 C257.3 177.3, 240.1 178.3, 226.1 178.3 M273.1 178.9 C259.6 179.3, 245.9 177.9, 224.9 178.7 M224 178 C221 179.5, 219.8 177.2, 216.9 171.4 M224.8 176.8 C218.5 179.6, 218.5 175.7, 220.1 171.8 M219.3 173.2 C220.6 157.5, 219.8 147.2, 216.7 122.4 M218.1 170.9 C218.2 154.6, 217 137.4, 217.5 122.1 M218 122 C217.2 119.2, 218.9 115, 224.4 114.1 M217.4 123 C218.5 119.1, 219.1 115.2, 224.6 116.9 M224 116 C224 116, 224 116, 224 116 M224 116 C224 116, 224 116, 224 116"/><text class="sk-t" x="150" y="216" font-size="21" text-anchor="middle">4 x 2 tiles</text><text class="sk-t sk-cq" x="150" y="244" font-size="19.5" text-anchor="middle">of 384 pixels</text><path class="sk-l2 sk-dash" d="M280.9 46.3 C294.4 49, 310 43.6, 356.1 42.1 M280.3 48 C304.9 45.2, 327.8 42, 355.2 39.2"/><path class="sk-l2 sk-dash" d="M279.7 111.6 C295.7 135.6, 311.1 158.3, 357.4 236.3 M280.7 109.2 C304.9 153.2, 331.3 197.2, 355.7 234.9"/><path class="sk-f2" d="M372 40L578 40Q590 40 590 52L590 224Q590 236 578 236L372 236Q360 236 360 224L360 52Q360 40 372 40Z"/><path class="sk-l2" d="M370.6 40.4 C411.8 41.1, 452.9 40, 576.5 38.7 M373 40.5 C446.3 41.4, 521 41.7, 578.1 40.8 M578 40 C585.7 37.9, 588.1 42.5, 589.9 52.3 M579 38.3 C587.5 41.6, 588.4 43.9, 590.1 51.5 M588.6 50.9 C592 89.5, 590.9 122.1, 591 225.8 M590.4 51.7 C590.1 119.5, 591 188.8, 590 223.9 M590 224 C591.1 233.1, 585 235.7, 577.9 235 M589.9 225.6 C592.4 231.7, 585 237.8, 577.4 236.9 M576.1 235.5 C538.3 235.8, 496.4 234.3, 373.9 237.6 M577.5 236.8 C498.4 236.8, 418.9 237.1, 372.2 237 M372 236 C362.2 236, 361.7 232.7, 359.7 221.9 M371.9 235 C363.7 235.3, 358.2 231.1, 361.2 221.8 M358.3 224.3 C359.8 166, 358.2 102.2, 359.8 53.9 M360 224.8 C361.1 178.2, 360.7 130.2, 360.4 52.5 M360 52 C360.5 42.5, 366 41.1, 373.3 39.4 M360.7 50.9 C360.1 41.6, 363.1 42, 372.9 39.2 M372 40 C372 40, 372 40, 372 40 M372 40 C372 40, 372 40, 372 40"/><text class="sk-t sk-b" x="475" y="119.2" font-size="20" text-anchor="middle">one tile</text><text class="sk-t" x="475" y="144.8" font-size="20" text-anchor="middle">384 x 384 pixels</text><text class="sk-t sk-cq" x="475" y="170.4" font-size="19.5" text-anchor="middle">27 x 27 patches</text><path class="sk-l3 sk-thick" d="M476.6 241.3 C475.3 255.6, 475 270.4, 474.7 317.2 M474.3 241.7 C476.9 270.1, 476.5 298.2, 475.6 316.6"/><path class="sk-l3" d="M475.1 315.3 C474.4 313, 472.8 311.2, 468.7 304.6 M474.9 315.6 C473.8 313.5, 472.1 311.7, 468.7 305"/><path class="sk-l3" d="M474.7 316.5 C476.2 314.3, 477.2 311.4, 481 305.6 M475 316.1 C476.4 313.2, 478.3 310.9, 481.5 304.9"/><text class="sk-t sk-cq" x="376" y="270" font-size="19.5" text-anchor="middle">pad to 28 x 28,</text><text class="sk-t sk-cq" x="376" y="296" font-size="19.5" text-anchor="middle">squeeze 2 x 2</text><path class="sk-f3" d="M342 322L578 322Q590 322 590 334L590 396Q590 408 578 408L342 408Q330 408 330 396L330 334Q330 322 342 322Z"/><path class="sk-l3 sk-hatch" d="M332.9 325.1 C332.9 325.1, 332.9 325.1, 332.9 325.1 M332.9 325.1 C332.9 325.1, 332.9 325.1, 332.9 325.1 M332.4 339.3 C337.2 336.4, 338.3 332.1, 344.8 325.2 M333 339 C338.3 334.6, 341.4 328.6, 344.1 326 M330.7 353.2 C340.1 343.8, 348 332.6, 359.1 322.7 M332.6 352.6 C338.1 345.4, 344.5 338.1, 357.2 324.6 M331.6 364.3 C345.8 351.1, 359.2 338.9, 369.1 324.1 M332.5 365.9 C342.7 355.4, 352.6 343.6, 369.1 323.7 M334.2 380.3 C345.9 365.2, 356.6 350.6, 382.6 326.3 M333.9 379 C347.3 364.3, 362.1 346.6, 379.6 325.7 M334.9 393.9 C354.1 366.7, 376.2 342, 390.7 323.4 M331.8 393.7 C356.1 367.4, 380.5 341.7, 393 325.1 M335.9 403.9 C358 376.2, 379.7 350.8, 402.5 325.3 M334.9 404.9 C357.3 379.1, 380.1 354.9, 404.4 325 M348.4 405.9 C360.3 388.1, 379.1 368.8, 416.9 326.8 M347.2 404.4 C371.3 377.2, 395.7 349, 415.6 325.5 M357.8 403.6 C376.7 383, 398.7 359.8, 429.1 326.2 M357.4 405.7 C377.8 383.7, 396.9 361.8, 429.3 323.8 M369.2 405.4 C392.7 384.1, 411 358.3, 440.1 324.2 M370.3 404.8 C388.1 385.5, 407 364.2, 440.9 325.3 M381 403.6 C406.7 374.7, 433.3 346.2, 454.1 324.7 M382 405.4 C407.9 374.9, 432.4 347.8, 452.3 326.2 M394.6 403.4 C419.1 379.5, 439.4 352.8, 464.2 326.4 M394.8 405.9 C420 374.8, 446.9 346.2, 463.5 325.6 M405.1 403.6 C429.5 381.8, 447.7 358.6, 477.3 323.1 M406.3 405.1 C426.9 379.9, 448.8 357.1, 475.2 325.1 M417.3 407.4 C435.3 385.8, 452.9 366.2, 486.6 325.7 M418.6 406 C434.9 386.4, 452.5 366, 488.7 323.9 M430.1 404.5 C455.6 373.1, 483.1 343.2, 500 324 M430.3 404.7 C445.7 386.7, 463.4 368.1, 500.8 325.1 M440.8 406.7 C465.8 378.9, 492.5 348, 514.2 324.5 M443 405 C468.5 376.8, 494.3 345.6, 512.2 324.9 M456.2 404.1 C479.5 377.5, 505.5 345.3, 525.3 325.7 M455 404.4 C467.9 388.7, 483.9 373.2, 524.6 325.9 M463.9 406 C485.7 383.1, 503 363.8, 536.6 326.5 M466.9 405.2 C488.6 380.2, 509.9 354.9, 536.4 325.5 M477.4 403.9 C502.2 376.7, 527.8 344.5, 548.4 326.8 M477.2 405.7 C498.2 382.5, 516.1 361.2, 547.2 325.9 M488.9 403.8 C517.2 375.4, 543.7 343.1, 561.1 323.3 M489.8 405 C506.7 387.8, 522.3 370.7, 560.3 325.2 M503.7 404.1 C525.7 381.8, 545.9 352.4, 572.9 323.8 M501.5 406 C517.7 386.2, 535.2 368.5, 570.8 325.4 M512.6 405.1 C530.1 385.1, 549.6 365.9, 584 324.2 M512.7 404.5 C534.3 381.4, 555.3 357.3, 582.5 325.3 M525.4 404.3 C545.8 379.8, 571.1 355.2, 585.1 333.3 M525.8 405.9 C543.9 383.5, 560.2 365.2, 586.4 334.2 M538.1 406.6 C549.2 396.1, 556.9 382.2, 587.1 348.2 M537.4 404.9 C553.1 386.7, 569.2 367.8, 588 347.3 M550.9 405.1 C560.1 392.5, 567.8 386.2, 587.3 362 M549.4 404.1 C563.1 389.9, 576 375.2, 587.7 362.8 M561.3 404.8 C570.1 398.2, 574.6 388.3, 585.6 373.5 M561 404.6 C569.6 395.4, 576 386.3, 587.9 375.9 M571.6 404.3 C576.7 400.6, 581.8 396.7, 587 387.4 M573.9 405.3 C576.9 398.8, 583.1 393.5, 588.3 388.4 M584.9 405.4 C585.8 404.8, 586.2 403.9, 587.1 402.9 M585.2 405.2 C585.8 404.6, 586.3 404, 587.1 403"/><path class="sk-l3" d="M342.8 321.3 C388.3 323, 438 323.4, 578.5 320.7 M342.7 322.8 C406.3 321.5, 470.2 321, 578.2 321.6 M578 322 C586 321.8, 589.5 324, 591.9 335.9 M579.2 323.5 C584.6 322.1, 589.8 326, 592.4 334.7 M590.2 335.9 C588.6 349.7, 591.2 366.6, 591.6 397.7 M591 334.5 C591.5 355.3, 591.2 378.1, 589.8 395.5 M590 396 C587.9 405.8, 587.1 409.8, 578.5 407.6 M589.2 395.8 C589 401.7, 585.8 410.2, 578.2 410.4 M577.1 407.5 C501 411.6, 427.9 410.2, 343.8 407.9 M578.6 408.7 C492.2 406.5, 407.9 406.7, 341.8 407.6 M342 408 C334.9 407.1, 331.6 405.3, 328.2 395.7 M343.3 407.4 C335.9 408.4, 327.9 402, 328.2 397.2 M332.1 397.9 C329.6 375.6, 329.5 350.4, 331.7 334 M329.2 395.5 C329.7 382.6, 330 369.4, 330.5 334.4 M330 334 C328.1 327.2, 332.3 322.2, 343.2 322.2 M328.4 333.7 C329.4 327.8, 334.7 322.1, 340 319.9 M342 322 C342 322, 342 322, 342 322 M342 322 C342 322, 342 322, 342 322"/><text class="sk-t sk-b" x="460" y="359" font-size="20" text-anchor="middle">14 x 14</text><text class="sk-t sk-b" x="460" y="384.6" font-size="20" text-anchor="middle">= 196 tokens</text></svg><figcaption>In short: DeepSeek-VL2 cuts an image into tiles of 384 pixels, and each tile becomes 196 tokens.</figcaption></figure>

## Vision: an image is a budget of tokens

The vision models test a different idea. An image costs tokens, and the designer chooses how many. Two models show the two directions. VL2 spends more tokens on a large image, so small text stays readable. DeepSeek-OCR spends very few tokens on a whole page, and asks how much text survives.

### Images as tokens

To read an image, a vision encoder cuts it into small square patches and turns each patch into a vector. An adaptor maps those vectors into the language model's input, next to the text tokens.

> [!DEFINITION] Vision encoder, SigLIP and SAM
> A **vision encoder** turns an image into a sequence of vectors. **SigLIP** (from Google) and **CLIP** (from OpenAI) are trained to match images with their captions, so their vectors carry meaning ("a dog on grass"). **SAM** (from Meta) is trained to outline objects, so its vectors carry fine detail and edges.

DeepSeek-VL (March 2024) came in two sizes. The 1.3B model uses SigLIP alone, at 384 x 384 pixels. The 7B model uses both encoders: SigLIP at 384 x 384 for meaning, and SAM-B (the small SAM) at 1024 x 1024 for detail. The design goal of both was to keep the language model strong, so plain text stayed in the training mix. First only the adaptor was trained, with both other parts frozen. Then the language model was trained too, on images and plain text together (§3.2).

### VL2: tiles of any shape

A fixed 1024 x 1024 input is a bad fit for a long receipt or a wide screenshot. Squash a wide chart into a square and the text becomes unreadable. DeepSeek-VL2 (December 2024) cuts the image into tiles instead.

> [!PAPER] Wu et al. (2024), DeepSeek-VL2 · §2 · page 4
> [![Page 4 of the DeepSeek-VL2 paper, highlighting the choice of the resolution with least padding, the extra global thumbnail tile, and 729 visual embeddings per tile](/img/deepseek/papers/p8-vl2-tiling.png)](/img/deepseek/papers/p8-vl2-tiling.png)
>
> **What it says:** "We select the resolution" from the candidate grids "that minimizes the padding area"; the image is cut into 384 x 384 tiles "plus one global thumbnail tile"; each tile gives "729 visual embeddings of 1152 dimensions per tile."
>
> **What it means:**
>
> The candidates are every grid of 384-pixel tiles with at most 9 tiles. Pick the grid whose shape best matches the image, resize, and cut. SigLIP only ever sees the 384 x 384 squares it was trained on. The thumbnail is the whole image in one tile, so the big picture is not lost.

On the next page of the paper, each tile's 27 x 27 = 729 vectors become 14 x 14 = 196. The model merges each 2 x 2 block into one vector. But 27 is odd, so the code first adds one row and one column of zeros. That makes a 28 x 28 grid, which cuts evenly into 14 x 14 blocks. The paper also adds a "new line" token at the end of each row of tokens, so the model knows where rows end.

Count the tiles first. A grid of $$c$$ columns and $$r$$ rows gives:

$$
\text{tiles} = c \times r + 1
$$

The $$+1$$ is the thumbnail. A grid of 4 columns and 2 rows gives $$4 \times 2 + 1 = 9$$ tiles. The code sends them through SigLIP together, as one batch. With more than two images in a prompt, the released code turns the tiling off: each image then gets one tile and the thumbnail.

Then count the tokens. The total for the same grid is (page 5 of the paper, which writes $$m_i$$ for our $$r$$ and $$n_i$$ for our $$c$$):

$$
N = \underbrace{14 \times 15}_{\text{thumbnail}} + \underbrace{1}_{\text{separator}} + (r \times 14) \times (c \times 14 + 1)
$$

Here 14 x 15 is the thumbnail's 14 rows of 14 tokens plus one new-line token each. The 1 is a separator between the thumbnail and the tiles. The last term is the tile grid: $$r \times 14$$ rows of tokens, each with $$c \times 14$$ tokens and one new-line token. For one tile ($$c = r = 1$$): $$210 + 1 + 14 \times 15 = 421$$ tokens.

For the 4 x 2 grid, the tile term is $$(2 \times 14) \times (4 \times 14 + 1) = 28 \times 57 = 1{,}596$$. The total is $$210 + 1 + 1{,}596 = 1{,}807$$ tokens.

Which grid does a 1920 x 1080 screenshot get? The released code tries every grid. For each one, it scales the image to fit inside the grid and counts the pixels that are left. The count never goes above the pixels of the original. So enlarging gains nothing, and a small photo stays in one tile.

Take the 4 x 2 grid, which is 1536 x 768 pixels. The scale is the smaller of $$1536 / 1920 = 0.8$$ and $$768 / 1080 = 0.711$$. So the image becomes 1365 x 768, which is 1,048,320 pixels. A 3 x 2 grid keeps only 1152 x 648 = 746,496 pixels, so 4 x 2 wins.

Our script applies the grid choice and the token formula to a few common images (`code/deepseek/part8_vl2_tiles.py`):

```text
23 candidate grids (cols x rows with cols * rows <= 9)
image                         grid  tiles  vision tokens
small square photo         1x1          2            421
phone photo 3024 x 4032    3x3         10          2,017
screenshot 1920 x 1080     4x2          9          1,807
A4 scan at 150 dpi         3x3         10          2,017
panorama 3000 x 1000       4x2          9          1,807
tall receipt 1000 x 3000   2x4          9          1,835

Grid choice for 1920 x 1080: scale = min(grid width / 1920, grid height / 1080); kept pixels = resized width x height
3x2: grid 1152 x 768, scale 0.600, image becomes 1152 x 648 = 746,496 pixels, padding 138,240
4x2: grid 1536 x 768, scale 0.711, image becomes 1365 x 768 = 1,048,320 pixels, padding 131,328
5x1: grid 1920 x 384, scale 0.356, image becomes 682 x 384 = 261,888 pixels, padding 475,392
```

The panorama and the receipt both have 9 tiles, but 1,807 and 1,835 tokens. The receipt's grid is 4 tiles tall, so it has 56 rows of tokens; the panorama has 28. Every row ends in one new-line token, and that is the difference of 28.

The panorama holds a second surprise. Its shape is 3:1, so a 3 x 1 grid would need no padding. The released code picks 4 x 2, because its rule is "keep the most detail first, then waste the least". The paper's sentence describes only the second half of that rule. The two can differ: for the 1920 x 1080 screenshot, a 2 x 1 grid would waste less, but 4 x 2 keeps more detail.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p8_tiles"></div><figcaption>DeepSeek-VL2 cuts an image into 384-pixel tiles and adds one thumbnail of the whole image. Each tile becomes 196 tokens, and every row of tokens ends in a new-line token. A small photo costs 421 tokens, a 1920 x 1080 screenshot 1,807, a tall receipt 1,835 and a phone photo 2,017.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 780 244" role="img" aria-label="DeepSeek-VL2 cuts a 1920 by 1080 screenshot into 4 by 2 tiles of 384 pixels plus one thumbnail; each tile becomes 196 tokens, for 1,807 vision tokens in total."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">DeepSeek-VL2 dynamic tiling: a 1920 x 1080 screenshot</text><rect class="box" x="20.0" y="50.0" width="192.0" height="108.0" rx="4"/><text class="t-tick" x="116.0" y="108.0" text-anchor="middle">1920 x 1080</text><line class="path" x1="220.0" y1="104.0" x2="260.0" y2="104.0" marker-end="url(#ah-on)"/><rect class="box-1" x="270.0" y="52.0" width="48.0" height="48.0" rx="3"/><rect class="box-1" x="322.0" y="52.0" width="48.0" height="48.0" rx="3"/><rect class="box-1" x="374.0" y="52.0" width="48.0" height="48.0" rx="3"/><rect class="box-1" x="426.0" y="52.0" width="48.0" height="48.0" rx="3"/><rect class="box-1" x="270.0" y="104.0" width="48.0" height="48.0" rx="3"/><rect class="box-1" x="322.0" y="104.0" width="48.0" height="48.0" rx="3"/><rect class="box-1" x="374.0" y="104.0" width="48.0" height="48.0" rx="3"/><rect class="box-1" x="426.0" y="104.0" width="48.0" height="48.0" rx="3"/><text class="t-tick" x="374.0" y="174.0" text-anchor="middle">4 x 2 local tiles of 384 x 384</text><rect class="box-2" x="510.0" y="66.0" width="70.0" height="70.0" rx="3"/><text class="t-tick" x="545.0" y="156.0" text-anchor="middle">+ 1 thumbnail</text><line class="path" x1="590.0" y1="104.0" x2="620.0" y2="104.0" marker-end="url(#ah-on)"/><rect class="box" x="626.0" y="60.0" width="140.0" height="90.0" rx="10"/><text class="t-note" x="696.0" y="82.0" text-anchor="middle">27 x 27 per tile</text><text class="t-tick" x="696.0" y="100.0" text-anchor="middle">pad to 28 x 28</text><text class="t-tick" x="696.0" y="118.0" text-anchor="middle">2x2 squeeze: 196</text><text class="t-tick" x="696.0" y="136.0" text-anchor="middle">total 1,807</text><text class="t-note" x="20.0" y="206.0" text-anchor="start">Total vision tokens = 14 x 15 (thumbnail) + 1 + (2 x 14) x (4 x 14 + 1) = 1,807.</text><text class="t-tick" x="20.0" y="228.0" text-anchor="start">The grid is chosen from all cols x rows &lt;= 9 to keep the most detail; the language side is a DeepSeekMoE model.</text></svg><figcaption>DeepSeek-VL2 on a 1920 x 1080 screenshot. The released code chooses a 4 x 2 grid of 384-pixel tiles plus a thumbnail; each tile becomes 196 tokens after a 2 x 2 squeeze, for 1,807 vision tokens.</figcaption></figure>

The language side of VL2 is a DeepSeekMoE model, with MLA in the two larger sizes. The three sizes are Tiny (3B total, 1.0B active including the vision part), Small (16B, 2.8B) and VL2 (27B, 4.5B). The largest scored 93.3 on DocVQA and 86.0 on ChartQA (questions about documents and charts), and 811 on OCRBench.

DeepSeek also built Janus, a model family that can draw images as well as read them. It has its own section below.

### DeepSeek-OCR: a page as a picture

Every token in a long context costs memory in the KV cache and compute in attention ([the KV cache article](llm-inference-2-kv-cache.md) explains why). A page of English text is about a thousand tokens. A vision encoder can describe the same page, as an image, in a few hundred tokens or fewer.

DeepSeek-OCR (October 2025) asks: if a model can read the text back from those vision tokens, are vision tokens a compressed form of text? The paper calls it "contexts optical compression".

The ratio has a simple formula:

$$
\text{ratio} = \frac{N_{\text{text}}}{N_{\text{vision}}}
$$

where $$N_{\text{text}}$$ is how many tokens the page's text takes with the decoder's tokenizer, and $$N_{\text{vision}}$$ is how many vision tokens the encoder produces. For a 700-token page read from 64 vision tokens, the ratio is $$700 / 64 \approx 10.9$$x.

The scene below uses one real page: page 10 of the DeepSeek-OCR paper, which holds 995 text tokens. We counted them with the DeepSeek-V2-Lite tokenizer, a stand-in for the paper's own. Read from 100 vision tokens, its ratio is $$995 / 100 = 9.95$$x. This is the paper's way of counting: only the vectors that the encoder makes.

### DeepEncoder: cheap first, careful second

The encoder must take a high-resolution page, keep memory low and output few tokens. Those goals fight each other. Global attention over thousands of patches is expensive; few tokens lose detail.

> [!PAPER] Wei et al. (2025), DeepSeek-OCR · Figure 3 · page 5
> [![Figure 3 of the DeepSeek-OCR paper: SAM with local attention, a 16x convolutional down-sampler, CLIP with global attention, and the DeepSeek-3B MoE decoder](/img/deepseek/papers/p8-ocr-arch.png)](/img/deepseek/papers/p8-ocr-arch.png)
>
> **What it says:** DeepEncoder has "a SAM [17] for perception dominated by window attention, a CLIP [29] for knowledge with dense global attention, and a 16× token compressor that bridges between them."
>
> **What it means:**
>
> The order is the idea. SAM sees the full page in thousands of patches, mostly through small windows of 14 x 14 patches. In the released code, 8 of its 12 blocks use windows. The other 4 look at all the patches at once, so this part is not free. It stays affordable because SAM is small (80M parameters).
>
> The convolution then leaves one token for every 16 patches. Only after that comes CLIP, the larger network (300M). All its attention is global, but on 16 times fewer tokens.
>
> It is skimming, then reading. The decoder on the right is a 3B MoE model with 570M parameters active per token.

The token count follows from the page size alone:

$$
N_{\text{vision}} = \frac{(\text{side} / 16)^2}{16}
$$

Here side is the width of the square page image in pixels. The inner 16 is the patch size: each patch is 16 x 16 pixels. The outer 16 is the squeeze of the convolution layers.

Check it by hand. A 1024-pixel side holds $$1024 / 16 = 64$$ patches, so the page holds 64 x 64 = 4,096 patches (paper page 5). Two convolution layers each halve the width and the height. That leaves a quarter of the tokens twice, $$4 \times 4 = 16$$ times fewer, so 4,096 becomes $$4{,}096 / 16 = 256$$ tokens. The paper calls this the Base mode. Its other modes are Tiny (a 512-pixel side, 64 tokens), Small (640, 100 tokens) and Large (1280, 400 tokens).

The decoder's input is a little longer than that. The released code adds one new-line token after each row of vision tokens, and one separator at the end. For a square of $$g$$ x $$g$$ vision tokens, the number of places in the decoder's input is:

$$
N_{\text{places}} = g \times (g + 1) + 1
$$

Here $$g + 1$$ is one row with its new-line token, and the last 1 is the separator. Small mode has 100 tokens, so $$g = 10$$, and it takes $$10 \times 11 + 1 = 111$$ places. The other modes take 73 (Tiny), 273 (Base) and 421 (Large).

So on our 995-token page, Small mode really saves $$995 / 111 = 8.96$$x of the context, not 9.95x. The rest of this page uses the paper's count, because its precision table uses it.

<figure class="fig"><svg viewBox="0 0 780 218" role="img" aria-label="DeepSeek-OCR pipeline: a 1024 by 1024 page is cut into 4,096 patches, passed through SAM with mostly window attention, squeezed 16 times to 256 tokens by convolutions, passed through CLIP with global attention, and read by a 3B mixture-of-experts decoder."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">DeepSeek-OCR at Base mode: a 1024 x 1024 page becomes 256 vision tokens</text><rect class="box" x="20.0" y="56.0" width="112.0" height="64.0" rx="10"/><text class="t-note" x="76.0" y="83.0" text-anchor="middle">page image</text><text class="t-tick" x="76.0" y="101.0" text-anchor="middle">1024 x 1024</text><rect class="box" x="146.0" y="56.0" width="112.0" height="64.0" rx="10"/><text class="t-note" x="202.0" y="83.0" text-anchor="middle">16 x 16 patches</text><text class="t-tick" x="202.0" y="101.0" text-anchor="middle">4,096 tokens</text><line class="edge" x1="132.0" y1="88.0" x2="146.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-1" x="272.0" y="56.0" width="112.0" height="64.0" rx="10"/><text class="t-note" x="328.0" y="83.0" text-anchor="middle">SAM-base 80M</text><text class="t-tick" x="328.0" y="101.0" text-anchor="middle">mostly windows</text><line class="edge" x1="258.0" y1="88.0" x2="272.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-on" x="398.0" y="56.0" width="112.0" height="64.0" rx="10"/><text class="t-note" x="454.0" y="83.0" text-anchor="middle">conv squeeze</text><text class="t-tick" x="454.0" y="101.0" text-anchor="middle">16x: 256 tokens</text><line class="edge" x1="384.0" y1="88.0" x2="398.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-2" x="524.0" y="56.0" width="112.0" height="64.0" rx="10"/><text class="t-note" x="580.0" y="83.0" text-anchor="middle">CLIP-large 300M</text><text class="t-tick" x="580.0" y="101.0" text-anchor="middle">global attention</text><line class="edge" x1="510.0" y1="88.0" x2="524.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-3" x="650.0" y="56.0" width="112.0" height="64.0" rx="10"/><text class="t-note" x="706.0" y="83.0" text-anchor="middle">MoE decoder</text><text class="t-tick" x="706.0" y="101.0" text-anchor="middle">3B, 570M active</text><line class="edge" x1="636.0" y1="88.0" x2="650.0" y2="88.0" marker-end="url(#ah)"/><text class="t-note" x="20.0" y="160.0" text-anchor="start">The same page as text: 761 to 1,061 text tokens (three pages of the OCR paper, our count).</text><text class="t-tick" x="20.0" y="182.0" text-anchor="start">Compression = text tokens / vision tokens: about 3.0x to 4.1x at Base, 11.9x to 16.6x at Tiny (64 tokens).</text><text class="t-tick" x="20.0" y="202.0" text-anchor="start">SAM: 8 of 12 blocks look through small windows, 4 look at all patches. CLIP is all global, but after the squeeze.</text></svg><figcaption>DeepSeek-OCR at Base mode. A 1024 x 1024 page is split into 4,096 patches, read by SAM mostly through small windows, squeezed 16 times to 256 tokens, read globally by CLIP and passed to the MoE decoder. The same page holds 761 to 1,061 text tokens in our count.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p8_ocr"></div><figcaption>One page, counted two ways. As text, page 10 of the DeepSeek-OCR paper is 995 tokens. As a picture, it is 64, 100, 256 or 400 vision tokens: 16 patches become one token. At 100 tokens the page is 9.95 times smaller by the paper's count, or 8.96 times with the new-line and separator tokens. The paper measured 96.8% average precision on 14 pages of that length.</figcaption></figure>

How much text comes back? The paper tested this on 100 English pages of 600 to 1,300 text tokens. It reports the average precision of each group of pages. Precision is the share of the words the model wrote that are right. So it does not count words that the model left out, and the paper does not say how it matched the words.

It is also not the chance that a page comes back with no mistake: at 97%, a page of 1,000 tokens can still hold many small errors.

> [!PAPER] Wei et al. (2025), DeepSeek-OCR · Table 2 · page 10
> [![Table 2 of the DeepSeek-OCR paper: precision and compression with 64 and 100 vision tokens for Fox pages of 600 to 1300 text tokens, highlighting 96.5% at 10.5x and 59.1% at 19.7x](/img/deepseek/papers/p8-ocr-table2.png)](/img/deepseek/papers/p8-ocr-table2.png)
>
> **What it says:** text tokens are counted "using DeepSeek-OCR's tokenizer"; with 64 vision tokens, precision is 96.5% at 10.5x compression and 59.1% at 19.7x.
>
> **What it means:**
>
> Each row is a group of pages by length. Read across one row: the same pages, shown with 64 or 100 vision tokens. More tokens mean less compression and higher precision.
>
> The headline, "about 97% under 10x, about 60% at 20x", comes from this table. With 100 tokens, every row under 10x is at 96.8% or more; the last 64-token row is 59.1% at 19.7x. That row has only 4 pages, so it is a noisy number. Figure 1 of the paper prints 85.8% and 76.3% where this table says 85.9% and 76.4%; we use the table.

<figure class="fig"><svg viewBox="0 0 780 364" role="img" aria-label="Line chart of DeepSeek-OCR precision against compression ratio: with 100 vision tokens precision stays between 87.1 and 98.5 percent up to 12.6 times; with 64 tokens it falls from 96.5 percent at 10.5 times to 59.1 percent at 19.7 times."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">DeepSeek-OCR: decoding precision against compression (Fox benchmark, paper Table 2)</text><line class="grid" x1="70.0" y1="270.0" x2="630.0" y2="270.0"/><text class="t-tick" x="62.0" y="274.0" text-anchor="end">50%</text><line class="grid" x1="70.0" y1="224.0" x2="630.0" y2="224.0"/><text class="t-tick" x="62.0" y="228.0" text-anchor="end">60%</text><line class="grid" x1="70.0" y1="178.0" x2="630.0" y2="178.0"/><text class="t-tick" x="62.0" y="182.0" text-anchor="end">70%</text><line class="grid" x1="70.0" y1="132.0" x2="630.0" y2="132.0"/><text class="t-tick" x="62.0" y="136.0" text-anchor="end">80%</text><line class="grid" x1="70.0" y1="86.0" x2="630.0" y2="86.0"/><text class="t-tick" x="62.0" y="90.0" text-anchor="end">90%</text><line class="grid" x1="70.0" y1="40.0" x2="630.0" y2="40.0"/><text class="t-tick" x="62.0" y="44.0" text-anchor="end">100%</text><text class="t-tick" x="70.0" y="290.0" text-anchor="middle">5x</text><text class="t-tick" x="245.0" y="290.0" text-anchor="middle">10x</text><text class="t-tick" x="420.0" y="290.0" text-anchor="middle">15x</text><text class="t-tick" x="595.0" y="290.0" text-anchor="middle">20x</text><line class="base-line" x1="245.0" y1="40.0" x2="245.0" y2="270.0"/><text class="t-tick" x="251.0" y="262.0" text-anchor="start">10x line</text><polyline class="l2" points="129.5,46.9 157.5,52.4 192.5,54.7 234.5,54.7 266.0,79.1 290.5,86.9 336.0,99.3"/><g class="mark"><title>100 vision tokens, 600-700 text tokens: 98.5% at 6.7x</title><circle class="s2 ring" cx="129.5" cy="46.9" r="5"/></g><g class="mark"><title>100 vision tokens, 700-800 text tokens: 97.3% at 7.5x</title><circle class="s2 ring" cx="157.5" cy="52.4" r="5"/></g><g class="mark"><title>100 vision tokens, 800-900 text tokens: 96.8% at 8.5x</title><circle class="s2 ring" cx="192.5" cy="54.7" r="5"/></g><g class="mark"><title>100 vision tokens, 900-1000 text tokens: 96.8% at 9.7x</title><circle class="s2 ring" cx="234.5" cy="54.7" r="5"/></g><g class="mark"><title>100 vision tokens, 1000-1100 text tokens: 91.5% at 10.6x</title><circle class="s2 ring" cx="266.0" cy="79.1" r="5"/></g><g class="mark"><title>100 vision tokens, 1100-1200 text tokens: 89.8% at 11.3x</title><circle class="s2 ring" cx="290.5" cy="86.9" r="5"/></g><g class="mark"><title>100 vision tokens, 1200-1300 text tokens: 87.1% at 12.6x</title><circle class="s2 ring" cx="336.0" cy="99.3" r="5"/></g><circle class="s2 ring" cx="76.0" cy="330.0" r="5"/><text class="t-note" x="88.0" y="334.0" text-anchor="start">100 vision tokens: 98.5% at 6.7x, falling to 87.1% at 12.6x</text><polyline class="l1" points="262.5,56.1 308.0,68.5 357.0,114.5 423.5,104.9 472.5,135.2 514.5,148.6 584.5,228.1"/><g class="mark"><title>64 vision tokens, 600-700 text tokens: 96.5% at 10.5x</title><circle class="s1 ring" cx="262.5" cy="56.1" r="5"/></g><g class="mark"><title>64 vision tokens, 700-800 text tokens: 93.8% at 11.8x</title><circle class="s1 ring" cx="308.0" cy="68.5" r="5"/></g><g class="mark"><title>64 vision tokens, 800-900 text tokens: 83.8% at 13.2x</title><circle class="s1 ring" cx="357.0" cy="114.5" r="5"/></g><g class="mark"><title>64 vision tokens, 900-1000 text tokens: 85.9% at 15.1x</title><circle class="s1 ring" cx="423.5" cy="104.9" r="5"/></g><g class="mark"><title>64 vision tokens, 1000-1100 text tokens: 79.3% at 16.5x</title><circle class="s1 ring" cx="472.5" cy="135.2" r="5"/></g><g class="mark"><title>64 vision tokens, 1100-1200 text tokens: 76.4% at 17.7x</title><circle class="s1 ring" cx="514.5" cy="148.6" r="5"/></g><g class="mark"><title>64 vision tokens, 1200-1300 text tokens: 59.1% at 19.7x</title><circle class="s1 ring" cx="584.5" cy="228.1" r="5"/></g><circle class="s1 ring" cx="76.0" cy="350.0" r="5"/><text class="t-note" x="88.0" y="354.0" text-anchor="start">64 vision tokens: 96.5% at 10.5x, falling to 59.1% at 19.7x</text><text class="t-tick" x="350.0" y="310.0" text-anchor="middle">compression = text tokens on the page / vision tokens</text></svg><figcaption>DeepSeek-OCR precision against compression, from Table 2 of the paper. Every point below 10x is at 96.8% or more. Past 15x, precision with 64 tokens falls quickly, to 59.1% at 19.7x.</figcaption></figure>

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="A number line of how many times smaller the page gets, from 0 to 20 times. With 64 vision tokens, a page at 10.5 times comes back 96.5 percent right on average, and a page at 19.7 times comes back 59.1 percent right on average."><text class="sk-t sk-b" x="300" y="28" font-size="21" text-anchor="middle">how many times smaller is the page?</text><path class="sk-l0" d="M39.1 169.4 C144.8 171.7, 248.1 171.5, 559.3 169.4 M39.8 169.9 C221.3 172.6, 403.7 172.6, 560 169.7"/><path class="sk-l3 sk-thick" d="M40.8 171.5 C91.5 167.7, 145.4 168.4, 299.7 171 M39.8 169.2 C136.9 168.3, 232.6 169.6, 300.3 169.1"/><path class="sk-l0" d="M169.7 162.6 C171.1 163.9, 169.2 168.8, 170.8 177.6 M170.1 162.3 C169.9 167.7, 170.7 174.7, 170.7 178.7"/><text class="sk-t" x="170" y="204" font-size="20" text-anchor="middle">5x</text><path class="sk-l0" d="M298.7 161.7 C299.1 166.6, 300.5 169, 298.3 179.7 M300.5 161.7 C299.6 164.7, 300 168.3, 299.3 178.5"/><text class="sk-t" x="300" y="204" font-size="20" text-anchor="middle">10x</text><path class="sk-l0" d="M431.3 160.8 C430.6 165.9, 431.8 169.3, 429.4 178.3 M430.8 162.8 C430.6 166.6, 430.7 170.1, 429.7 178.2"/><text class="sk-t" x="430" y="204" font-size="20" text-anchor="middle">15x</text><path class="sk-l0" d="M560.3 163.4 C558.2 165.2, 559.2 169.5, 560.4 176.9 M559.3 162.2 C560.3 166.8, 560.1 170.1, 560 178"/><text class="sk-t" x="560" y="204" font-size="20" text-anchor="middle">20x</text><path class="sk-f3" d="M108 50L288 50Q300 50 300 62L300 104Q300 116 288 116L108 116Q96 116 96 104L96 62Q96 50 108 50Z"/><path class="sk-l3 sk-hatch" d="M99 53 C99 53, 99 53, 99 53 M99 53 C99 53, 99 53, 99 53 M99.8 68.1 C101.5 62.1, 104 59.5, 112.3 54.1 M98.6 66.4 C101.7 63.1, 104.2 59.2, 111.3 52.3 M97.8 82.4 C109.1 70.1, 115.7 64.5, 123.8 54.1 M98.4 79.7 C104.7 72.8, 111.9 65.1, 122 51.9 M98.7 92.3 C109.7 79.9, 123.1 67.1, 133.7 54 M100 94 C110.6 81.6, 120.8 69.1, 134.8 53 M98.7 108.3 C116.4 88.8, 132.4 68.8, 146.4 54 M98.3 106.7 C113.7 93.5, 125.8 77.1, 146.4 52.2 M107.4 111.4 C124.4 94.6, 140.3 74.3, 157.3 51.3 M105.3 113.6 C123.8 92.4, 142.5 69.7, 159 53.7 M118.1 114.4 C129 98.4, 144.1 83, 170 52.8 M118.4 112.7 C132.3 96.7, 145.6 80.6, 170.5 52.8 M130.5 111.9 C143.7 99.5, 154.2 88.3, 181.4 54.1 M131.1 113 C142.7 101.2, 153.7 88, 183.5 53.8 M140.2 113.8 C158.1 96.5, 173.6 81.8, 195.7 54.6 M142.6 113.7 C158.8 93.3, 176 74.6, 194 53.6 M155.2 111.7 C173.8 91.1, 190.5 69.4, 204.9 54 M152.7 113.8 C174.1 90.7, 195 67.9, 205.8 54 M163.9 113.7 C180.7 97.1, 197.5 76.6, 219.4 51.9 M166.4 113.9 C184.2 92.7, 200.4 74.3, 219.2 53.5 M178.8 113.3 C189.7 96.7, 205.6 80.8, 231.5 52.1 M178.1 114.1 C196.2 92.2, 214.6 70.1, 230.8 52.9 M190.1 111.9 C201.5 100.4, 213.6 88.7, 241.3 52.9 M190.1 113.7 C209.5 91.6, 228.8 68.7, 242.9 53.2 M202.6 112.5 C212.4 101.8, 226.2 87.6, 254.8 52.8 M201.7 112 C219.7 93, 235 75.4, 254.9 53.2 M211.4 111.6 C234 88.4, 253.3 66, 266.8 53.1 M213.7 112.9 C228.4 96.4, 245.3 79.5, 264.7 53 M223.2 111.7 C240.4 100.6, 250.8 83.4, 275.6 55 M225 113.2 C246.8 90, 266.3 66.9, 277.4 53 M238.4 112.6 C256.4 94.6, 272.9 72.9, 288.5 53.6 M238.1 113.8 C252.6 95.6, 268.6 77.6, 290.1 52 M249.6 115.1 C262.2 97.7, 271.9 83.6, 297.1 57.2 M248.8 114.2 C261.1 100.5, 270.9 86.1, 297.5 57.6 M262.8 113.3 C273.6 99.5, 281.6 89.1, 297.4 70.1 M262 113.5 C270.1 104.6, 278.8 94.5, 298.2 71.4 M275.3 114 C277 109.2, 283.2 101.8, 296.2 83.4 M274.4 112.3 C279.9 105.3, 285.3 98.6, 296.8 85.8 M283.6 115.7 C289.9 110.9, 290.1 106.9, 298.9 97.6 M285.4 113.8 C287.7 110.6, 290.3 106, 297.4 98.4"/><path class="sk-l3" d="M105.8 49.4 C145.7 48.5, 178 52.3, 286.8 49.4 M107.9 50.8 C160.9 52.7, 215.8 52.7, 289 49.5 M288 50 C296.4 49.5, 301.7 55.5, 298.8 63.2 M287.1 49 C298.3 51.5, 298.5 55.8, 298.8 63.9 M302.1 63.6 C298.5 72.6, 299.7 78.4, 301.4 105.9 M299.6 61.1 C299.6 76, 299.9 89.9, 299.6 104.7 M300 104 C299.5 113.5, 296.3 118, 287.5 118.2 M300.3 103.1 C300.3 111.9, 293.5 115.6, 285.9 113.9 M286.1 117.2 C228.4 115.8, 168.2 116.7, 110.1 116.3 M287.1 116.9 C236.6 118, 185.9 116.6, 108.9 116.7 M108 116 C101 117.5, 97.8 113.2, 94.9 103.4 M108.8 114.8 C98.5 117.6, 96.5 111.7, 98.1 103.8 M97.3 105.2 C98.5 91.6, 97.7 83.5, 94.7 62.4 M96.1 102.9 C96.3 89.3, 95 74.9, 95.5 62.1 M96 62 C95.2 55.2, 98.9 49, 108.4 48.1 M95.4 63 C96.5 55.1, 99.1 49.2, 108.6 50.9 M108 50 C108 50, 108 50, 108 50 M108 50 C108 50, 108 50, 108 50"/><text class="sk-t sk-b" x="198" y="77" font-size="20" text-anchor="middle">96.5% right</text><text class="sk-t sk-cq" x="198" y="102.6" font-size="19.5" text-anchor="middle">at 10.5x</text><path class="sk-l3" d="M270.9 118.3 C276.9 130.1, 285.3 134.4, 310.1 162.1 M270.3 120 C283.8 132.8, 295.2 145, 309.2 159.2"/><path class="sk-l3" d="M309.9 160.6 C307.8 159.6, 305.4 158.1, 297.9 157 M310.2 159.7 C305.7 158.9, 301.5 158.2, 297.3 156.5"/><path class="sk-l3" d="M309.4 160.2 C308.8 157.4, 308.2 154.4, 306.3 146.9 M310.4 160.2 C308.6 155.3, 307.5 150.9, 306.9 147.7"/><path class="sk-fbad" d="M398 50L578 50Q590 50 590 62L590 104Q590 116 578 116L398 116Q386 116 386 104L386 62Q386 50 398 50Z"/><path class="sk-lbad" d="M399.6 49.3 C434.3 47.3, 469.9 47.2, 577.7 51.2 M397.3 49.7 C468.2 47.8, 537 47.5, 578.6 50.6 M578 50 C584 51.8, 588.4 56, 590.3 63.5 M578.2 48.1 C583.9 48.3, 591.7 54.9, 590.6 60.8 M588.9 61.5 C589.2 76.8, 588.9 89.8, 589.3 105.8 M589.2 61.8 C589.9 76.1, 588.8 91.9, 590.8 103 M590 104 C588.7 111.4, 584.5 117.9, 578 116.9 M589.8 103.5 C589.7 113.3, 587.2 116.9, 579.6 116.2 M578.7 116.3 C538.6 117.6, 499.2 119.5, 400.1 113.9 M579 116.9 C538.5 117.7, 498.2 117.1, 397.2 115 M398 116 C388.7 114.1, 387.7 111, 384.5 105.7 M399 115.1 C390.2 114.5, 385.2 110.9, 383.6 104.5 M387.7 105.5 C384.4 91.2, 384 78.1, 386.2 60 M386.7 103.2 C385.4 89.1, 386 71, 386 61.1 M386 62 C386.9 53, 388.6 51.8, 396.6 51.4 M387.1 60.2 C385.9 55.5, 392.4 49.6, 397.3 51.9 M398 50 C398 50, 398 50, 398 50 M398 50 C398 50, 398 50, 398 50"/><text class="sk-t sk-b" x="488" y="77" font-size="20" text-anchor="middle">59.1% right</text><text class="sk-t sk-cq" x="488" y="102.6" font-size="19.5" text-anchor="middle">at 19.7x</text><path class="sk-lbad" d="M520.3 118.1 C528.7 126, 534.5 135.1, 553.2 159.4 M519.6 118.9 C526.8 127.5, 532.7 137.1, 553.3 160.3"/><path class="sk-lbad" d="M551.9 160.5 C549.6 159.5, 546.8 157.9, 539.3 156.2 M552.2 160.1 C549.3 158.7, 546.9 157.9, 539.8 155.5"/><path class="sk-lbad" d="M551.4 160.1 C552.3 157.6, 551.5 154.7, 550.2 147.2 M552.3 159.8 C551.5 156.4, 551.3 153.2, 550.4 147"/><circle class="sk-f3" cx="313" cy="170" r="8"/><path class="sk-l3" d="M312.3 161.8 C313.9 161.3, 315.6 161, 316.8 161.9 C318 162.7, 319 164.9, 319.7 166.8 C320.3 168.7, 321 171.5, 320.8 173.3 C320.5 175.1, 319.3 176.8, 318 177.8 C316.7 178.7, 314.7 179.6, 313 179.2 C311.3 178.9, 309.2 177.2, 307.8 175.9 C306.5 174.6, 304.9 173.1, 305 171.3 C305 169.5, 306.7 166.6, 307.9 165 C309.2 163.3, 311.7 161.8, 312.6 161.4 C313.4 161, 312.8 162.1, 312.9 162.5 M314.1 161.8 C315.7 161.8, 316.8 162.2, 318 163.6 C319.2 165, 320.7 168.2, 321.1 170 C321.5 171.9, 321.4 173.1, 320.2 174.6 C319.1 176.2, 316 178.8, 314.3 179.4 C312.6 180.1, 311.2 179.4, 310 178.5 C308.8 177.6, 307.7 175.7, 307.2 173.9 C306.7 172.1, 306.4 169.5, 306.9 167.8 C307.5 166.1, 309.1 164.9, 310.6 163.6 C312.1 162.4, 315 160.8, 315.7 160.5 C316.5 160.1, 315.5 161.2, 315.1 161.5"/><circle class="sk-fbad" cx="552.2" cy="170" r="8"/><path class="sk-lbad" d="M548.1 162.8 C549.5 162, 553 161.9, 554.6 162.3 C556.3 162.8, 557.1 164.4, 558 165.6 C558.8 166.7, 559.7 167.5, 559.7 169.2 C559.7 170.8, 558.9 174.1, 558 175.6 C557.1 177.2, 555.8 177.9, 554.1 178.3 C552.5 178.7, 549.5 179, 547.9 177.9 C546.2 176.8, 544.9 173.6, 544.3 171.6 C543.7 169.7, 543.6 167.8, 544.5 166.1 C545.3 164.5, 548.2 162.6, 549.5 161.9 C550.7 161.2, 551.7 162, 551.9 162 M550.9 162.3 C552.7 161.9, 557.1 161.8, 558.4 162.9 C559.8 164, 559.1 166.8, 558.9 168.9 C558.7 170.9, 558.2 173.7, 557.3 175.2 C556.4 176.7, 554.9 177.6, 553.8 178 C552.7 178.5, 551.8 178.5, 550.6 177.9 C549.5 177.3, 548 176, 546.9 174.4 C545.8 172.8, 544 170, 544 168.3 C544 166.7, 545.7 166, 546.9 164.6 C548.2 163.3, 550.7 160.8, 551.4 160.1 C552.1 159.5, 550.8 160.3, 551.1 160.9"/><text class="sk-t sk-c3 sk-b" x="170" y="250" font-size="20" text-anchor="middle">under about 10x: mostly right</text><text class="sk-t sk-cbad sk-b" x="450" y="250" font-size="20" text-anchor="middle">past 15x: fades fast</text><text class="sk-t sk-cq" x="300" y="300" font-size="19.5" text-anchor="middle">group averages, each page read from 64 vision tokens</text></svg><figcaption>In short: with 64 vision tokens, pages at 10.5x compression come back with 96.5% precision on average, and pages at 19.7x with only 59.1%. Stay under about 10x.</figcaption></figure>

The paper ends with a bolder thought. At nearly 20x, the paper notes that "precision can still approach 60%" (page 12), and the authors connect that to forgetting. Recent context could stay as text and old context as ever smaller, blurrier images: exact when fresh, faded but cheap when old. This is a research idea, not a feature of any released chat model.

In practice, DeepSeek-OCR is also a strong OCR tool. On OmniDocBench it beat GOT-OCR2.0 (256 tokens per page) with only 100 vision tokens. It beat MinerU2.0 (over 6,000 tokens per page) with fewer than 800. One A100-40G GPU can process more than 200,000 pages per day. That is how DeepSeek turns PDFs into training text. The weights and code are MIT.

> [!TIP] In production
> Pick the mode from the text density of your pages, not from the image size. Slides and short forms work in Tiny or Small mode. Books and reports work in Small or Base. Newspapers need Gundam mode, which cuts the page into tiles. The precision numbers above come from clean English pages; scanned, rotated or handwritten pages will do worse.

That is the main idea of this page, complete. An image is a budget of tokens: VL2 spends more of them to keep detail, and DeepSeek-OCR spends very few to store text. The sections below go deeper into Janus, the compression numbers and the other side work.

## Go deeper: Janus, JanusFlow and Janus-Pro

A model that can both describe an image and draw one sounds like it should share one way of seeing. Janus (October 2024) argues the opposite.

Understanding wants meaning: "two cats on a red sofa". Drawing wants exact layout: which pixel goes where, at what colour. An encoder tuned for one is poor at the other. The Janus paper argues that earlier unified models, such as Chameleon, used one image encoder for both jobs and lost understanding quality.

> [!DEFINITION] VQ tokenizer
> A "vector-quantised" image tokenizer. It cuts an image into patches and replaces each patch with the ID of the closest entry in a fixed codebook. An image becomes a short list of discrete codes, like words, that a language model can predict one at a time. A decoder turns codes back into pixels.

<figure class="fig"><svg viewBox="0 0 780 318" role="img" aria-label="Janus architecture: images for understanding enter through a SigLIP encoder and images for generation through a VQ tokenizer, both feeding one autoregressive transformer with a text head and an image head."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Janus: one transformer, two ways in for images</text><rect class="box-1" x="20.0" y="220.0" width="170.0" height="56.0" rx="10"/><text class="t-note" x="105.0" y="243.0" text-anchor="middle">Understanding</text><text class="t-tick" x="105.0" y="261.0" text-anchor="middle">SigLIP: meaning</text><rect class="box" x="210.0" y="220.0" width="150.0" height="56.0" rx="10"/><text class="t-note" x="285.0" y="243.0" text-anchor="middle">Text tokenizer</text><text class="t-tick" x="285.0" y="261.0" text-anchor="middle">the question</text><rect class="box" x="420.0" y="220.0" width="150.0" height="56.0" rx="10"/><text class="t-note" x="495.0" y="243.0" text-anchor="middle">Text tokenizer</text><text class="t-tick" x="495.0" y="261.0" text-anchor="middle">the prompt</text><rect class="box-2" x="590.0" y="220.0" width="170.0" height="56.0" rx="10"/><text class="t-note" x="675.0" y="243.0" text-anchor="middle">Generation</text><text class="t-tick" x="675.0" y="261.0" text-anchor="middle">VQ: image codes</text><rect class="box-on" x="20.0" y="120.0" width="740.0" height="50.0" rx="10"/><text class="t-note" x="390.0" y="149.0" text-anchor="middle">One autoregressive transformer (DeepSeek-LLM 1.3B to 7B)</text><line class="edge" x1="105.0" y1="220.0" x2="105.0" y2="170.0" marker-end="url(#ah)"/><line class="edge" x1="285.0" y1="220.0" x2="285.0" y2="170.0" marker-end="url(#ah)"/><line class="edge" x1="495.0" y1="220.0" x2="495.0" y2="170.0" marker-end="url(#ah)"/><line class="edge" x1="675.0" y1="220.0" x2="675.0" y2="170.0" marker-end="url(#ah)"/><rect class="box-1" x="110.0" y="46.0" width="200.0" height="48.0" rx="10"/><text class="t-note" x="210.0" y="65.0" text-anchor="middle">Text head</text><text class="t-tick" x="210.0" y="83.0" text-anchor="middle">writes the answer</text><rect class="box-2" x="470.0" y="46.0" width="200.0" height="48.0" rx="10"/><text class="t-note" x="570.0" y="65.0" text-anchor="middle">Image head</text><text class="t-tick" x="570.0" y="83.0" text-anchor="middle">next image code</text><line class="edge" x1="210.0" y1="120.0" x2="210.0" y2="94.0" marker-end="url(#ah)"/><line class="edge" x1="570.0" y1="120.0" x2="570.0" y2="94.0" marker-end="url(#ah)"/><text class="t-tick" x="20.0" y="304.0" text-anchor="start">Understanding needs "what is in the picture"; drawing needs "which pixels go where". One encoder for both made each worse.</text></svg><figcaption>Janus routes images through two separate encoders: SigLIP when the task is to understand an image, and a VQ tokenizer that turns training images into codes when the task is to draw one. Both feed one transformer, which has a text head and an image head.</figcaption></figure>

> [!PAPER] Chen et al. (2025), Janus-Pro · Figure 3 · page 3
> [![Figure 3 of the Janus-Pro paper: an understanding encoder and a generation encoder feeding one auto-regressive transformer, with a text de-tokenizer and an image decoder](/img/deepseek/papers/p8-januspro-arch.png)](/img/deepseek/papers/p8-januspro-arch.png)
>
> **What it says:** "We decouple visual encoding for multimodal understanding and visual generation."
>
> **What it means:**
>
> On the left, an image comes in through the understanding encoder and text comes out. On the right, text comes in and image codes come out. The transformer in the middle is shared: one set of weights learns both directions, and only the doors in and out are separate.

So each encoder is chosen for what the transformer must do with it. SigLIP gives rich, continuous vectors, which are good for answering questions. The VQ tokenizer gives codes from a fixed list. They hold less nuance, but a language model can predict them exactly as it predicts words. To draw, the model predicts 576 codes, one for each cell of a 24 x 24 grid, and a VQ decoder turns them into pixels. Read with the first; write with the second.

Codes are a choice, not a law. A model can also predict continuous vectors one after another, if it gets a different output layer and a different loss. Li et al. (2024) did this with a small diffusion model as the loss. Janus chose codes because they fit the usual next-token training.

The family grew in two directions.

- **JanusFlow** (November 2024, 1.3B) replaced the code-by-code image output with **rectified flow**, inside the same language model. Rectified flow is a diffusion-style method that turns noise into an image in a few smooth steps. JanusFlow scored 0.63 on GenEval (defined below).
- **Janus-Pro** (January 2025, 1B and 7B) kept the Janus design and scaled it. It has a better training schedule, a 7B language model and about 72 million synthetic "aesthetic" images. Real and synthetic data are mixed 1:1 in pre-training.

> [!DEFINITION] GenEval
> A benchmark for text-to-image models. It checks whether the image has the right objects, counts, colours and positions from the prompt, using an object detector. Scores run from 0 to 1.

Janus-Pro-7B scored 0.80 on GenEval, ahead of DALL-E 3 (0.67) and Stable Diffusion 3 Medium (0.74), as reported in its paper. On MMBench, a multiple-choice test of image understanding, it rose from 69.4 (Janus) to 79.2. The limit is resolution: images are 384 x 384, so small text and fine detail in generated images suffer.

## Go deeper: an optical compression calculator

The script below applies the token rule and checks it against the paper's Table 1 (`code/deepseek/part8_ocr_calc.py`, CPU only). Then it counts real text tokens on three pages of the OCR paper itself. We count with the DeepSeek-V2-Lite tokenizer (about 100K entries). DeepSeek-OCR's own tokenizer (about 129K entries) is not in our cache, so our counts are close but not identical.

A page is rarely square. Tiny and Small mode resize it to a square. Base and Large mode keep its shape and pad it, and the padding uses tokens that carry no text. The paper's Equation 1 counts the tokens that cover the page:

$$
N_{\text{valid}} = \left\lceil N_{\text{actual}} \times \left(1 - \frac{\max(w, h) - \min(w, h)}{\max(w, h)}\right) \right\rceil
$$

Here $$N_{\text{actual}}$$ is the token count of the mode, and $$w$$ and $$h$$ are the width and the height of the page. The fraction is the share of the square that is padding. The outer brackets round up to a whole token. The bracket in the middle is only the short side divided by the long side: $$1 - (\max - \min)/\max = \min/\max$$.

Take an A4 page, 210 x 297 mm. The padding share is $$(297 - 210) / 297$$, about 0.293, so the share that covers the page is $$210 / 297$$, about 0.707. At Base mode that is $$256 \times 210 / 297 = 181.01$$, which rounds up to 182. Keep the fraction until the end: with the rounded 0.707, the product is 180.99, and the answer would be 181.

```python
PATCH, SQUEEZE = 16, 16            # SAM patch size; the 2-layer conv compressor cuts the token count 16x

def vision_tokens(side):
    patches = (side // PATCH) ** 2
    return patches, patches // SQUEEZE

def valid_tokens(n_actual, w, h):
    """Paper Eq. 1 (p6): padding a non-square page wastes tokens; only this many carry the page."""
    return math.ceil(n_actual * (1 - (max(w, h) - min(w, h)) / max(w, h)))
```

```text
== 1. Vision tokens per mode: 16x16 patches, then a 16x squeeze ==
mode    side  patches  tokens  paper
Tiny     512     1024      64     64
Small    640     1600     100    100
Base    1024     4096     256    256
Large   1280     6400     400    400

== 2. Valid tokens for an A4-shaped page (210 x 297 mm) padded to a square (paper Eq. 1) ==
Base   256 tokens, of which 182 cover the page
Large  400 tokens, of which 283 cover the page

== 3. Text tokens on real pages (DeepSeek-V2-Lite tokenizer, a stand-in for the OCR tokenizer) ==
OCR paper, page 5 (text and a figure): 2,848 characters, 422 words, 761 text tokens
OCR paper, page 10 (text and Table 2): 2,947 characters, 472 words, 995 text tokens
OCR paper, page 12 (text and Table 4): 3,229 characters, 482 words, 1,061 text tokens

== 4. Compression ratio = text tokens / vision tokens, for each page and mode ==
page                                      Tiny 64  Small 100  Base 256  Large 400
OCR paper, page 5 (text and a figure)       11.9x       7.6x      3.0x       1.9x
OCR paper, page 10 (text and Table 2)       15.5x       9.9x      3.9x       2.5x
OCR paper, page 12 (text and Table 4)       16.6x      10.6x      4.1x       2.7x

== 5. What the paper measured near those ratios (Table 2, Fox English pages, 600-1300 text tokens) ==
OCR paper, page 5 (text and a figure): bucket 700-800 -> 93.8% with 64 tokens, 97.3% with 100 tokens (28 test pages)
OCR paper, page 10 (text and Table 2): bucket 900-1000 -> 85.9% with 64 tokens, 96.8% with 100 tokens (14 test pages)
OCR paper, page 12 (text and Table 4): bucket 1000-1100 -> 79.3% with 64 tokens, 91.5% with 100 tokens (11 test pages)

== 6. A newspaper page: the paper says 4,000 to 5,000 text tokens (p12) ==
4000 text tokens: Tiny 62.5x, Small 40.0x, Base 15.6x, Large 10.0x
5000 text tokens: Tiny 78.1x, Small 50.0x, Base 19.5x, Large 12.5x
Under 10x needs more than 400 to 500 vision tokens, which is why the paper uses Gundam modes for newspapers.

== 7. Places in the decoder's input: g rows of g tokens and 1 new-line token, then 1 separator (released code) ==
Tiny   g =  8:  64 vision tokens,  73 places, page 10 is 13.63x smaller
Small  g = 10: 100 vision tokens, 111 places, page 10 is 8.96x smaller
Base   g = 16: 256 vision tokens, 273 places, page 10 is 3.64x smaller
Large  g = 20: 400 vision tokens, 421 places, page 10 is 2.36x smaller
```

Read it top to bottom. Section 1: the simple rule reproduces all four native modes of the paper exactly. Section 2: a tall page padded into a square wastes about 29% of its tokens. Our 182 valid tokens at Base match the paper's own "256(182)" in its Table 3.

Sections 3 to 5: a page of a research paper holds 761 to 1,061 text tokens. At Small mode (100 vision tokens), that is 7.6x to 10.6x. The paper measured 91.5% to 97.3% precision in those ranges.

Section 6 shows where the idea runs out. A dense newspaper page cannot fit under 10x even at Large mode. The paper uses its "Gundam" modes for them: several 640 or 1024 pixel tiles plus a global view, which costs more tokens.

> [!PAPER] Wei et al. (2025), DeepSeek-OCR · §4.2 · page 12
> [![Page 12 of the DeepSeek-OCR paper, highlighting that slides need only 64 vision tokens and that newspapers hold 4 to 5 thousand text tokens](/img/deepseek/papers/p8-ocr-news.png)](/img/deepseek/papers/p8-ocr-news.png)
>
> **What it says:** some documents need very few tokens, "such as slides which only need 64 vision tokens," while "the text tokens in newspapers are 4-5,000, far exceeding the 10× compression of other modes."
>
> **What it means:**
>
> The ratio depends on the page, not only on the model. A slide has little text in big letters, so 64 tokens hold it. A newspaper is small print from edge to edge.
>
> This is the practical rule from the calculator. Count the text, divide by your token budget, and stay under about 10x if you need almost all of the text back.

### DeepSeek-OCR 2: learning the reading order

Most vision encoders read patches in a fixed order, left to right and top to bottom. People do not read a two-column paper that way. DeepSeek-OCR 2 (January 2026) replaces the CLIP part with a small language-model-style encoder (about 500M parameters, Qwen2 style). A set of learned "causal flow" queries reads the visual tokens and learns an order, and only these queries go to the decoder.

The budget is 256 to 1,120 vision tokens. On OmniDocBench v1.5, the overall score rose from 87.36 to 91.09, against DeepSeek-OCR with a similar budget.

Reading order is the point of the new design, so look at that column. An edit distance counts how many changes turn the model's output into the right one, so lower is better. For reading order it fell from 0.085 to 0.057. For the text itself it fell from 0.073 to 0.048 (paper Tables 1 and 2). The weights and the code are Apache 2.0 (the model card, and `LICENSE.txt` in the code repository).

## The vision line meets the main line

For two years, vision was a side line. In 2026 it moved into the main models, in two steps.

**DeepSeek-V4-Flash-Vision-Exp (August 2026).** The model card calls it "our first experimental multimodal model in the DeepSeek-V4 family". It adds vision modules to V4-Flash and continues training. There is no paper. The card says only "vision encoder and aligner", so it does not say where the encoder comes from. The weights are MIT.

**DeepSeek-V4.1-Flash (September 2026).** This is the first main-line DeepSeek model that reads images from the start. Its model card says the model "natively processes images and text". The card names the encoder: DeepSeek-ViT, "trained from scratch with 2D-RoPE and 3×3 pixel-unshuffle downsampling". A two-layer MLP projector maps its output into the language model. Images and text are processed together "from the start of language-model pre-training".

Two things follow. The idea of the side line survived: an image becomes a short row of tokens, and a squeeze step cuts the count. VL2 merges each 2 x 2 block into one token; DeepSeek-ViT merges each 3 x 3 block, so 9 patches become 1 token. The parts did not survive. The card says the encoder was trained from scratch, so V4.1 does not reuse SigLIP, SAM or DeepEncoder.

The later updates, DeepSeek-V4.1-Flash-1017 and DeepSeek-V4.1-Flash-1214, keep this design. The page on [the late-2026 releases](deepseek-late-2026-releases.md) covers them, and the page on [V4 and V4.1](deepseek-6-v4-and-v4-1.md) covers the architecture.

## Go deeper: ESFT, fine-tune only the experts a task uses

In an MoE model ([the page on the V3 architecture](deepseek-2-the-v3-architecture.md)), a router sends each token to a few experts. ESFT (July 2024) asks: why fine-tune experts a task never uses?

The method is short. Run a small sample of the task's data through the model (32 concatenated samples of 4,096 tokens). For each expert in each layer, measure how much the task uses it. ESFT-Gate uses the average gate score, the weight that the router gives the expert. ESFT-Token counts how often the router picks it:

$$
r_i = \frac{n_i}{T \times K}
$$

Here $$n_i$$ is how many tokens were sent to expert $$i$$, $$T$$ is the number of tokens, and $$K$$ is how many experts each token uses. If 30 of 100 tokens go to an expert and $$K = 6$$, its score is $$30 / (100 \times 6) = 0.05$$. This is equation 7 of the paper, for samples of equal length. Each token picks $$K$$ experts, so all the $$n_i$$ of a layer add up to $$T \times K$$. That is why the scores add up to 1.

Then, in each layer, sort the experts by score. Take them from the top until their scores add up to a threshold: 0.2 for ESFT-Token and 0.1 for ESFT-Gate in the paper. Fine-tune only these experts, and freeze everything else, including attention and the shared experts.

The backbone had the DeepSeek-V2-Lite architecture. Results are the average over eight tasks (paper Table 1) and over general benchmarks (Table 2):

| Method | Task average | General ability average |
|---|---|---|
| No fine-tuning | 33.6 | 62.4 |
| Full fine-tuning | 51.0 | 58.8 |
| LoRA (trains small added matrices only) | 44.9 | 59.1 |
| ESFT-Token | 49.4 | 61.5 |
| ESFT-Gate | 50.2 | 60.6 |

ESFT gets close to full fine-tuning on the task, and loses less general ability. The paper reports up to 90% less storage and up to 30% less training time than full fine-tuning. The training code is public, which is rare for DeepSeek, and it is MIT. The 13 released checkpoints carry no license tag on Hugging Face. The code repository has a model license file with the DeepSeek License.

## DSpark and DeepSpec, briefly

**DSpark and DeepSpec (June to July 2026).** DSpark is a speculative decoding method: a small draft model guesses several tokens, and the big model checks them in one pass ([speculative decoding explained](llm-inference-4-speculative-decoding.md)). It picks how many tokens to verify per request. In DeepSeek's live serving, at the same throughput, per-user generation was 60% to 85% faster for V4-Flash and 57% to 78% faster for V4-Pro. The baseline was MTP-1, the multi-token prediction head ([the page on the V3 architecture](deepseek-2-the-v3-architecture.md)). The DeepSpec code (MIT) includes training code for the drafters. The page on [V4 and V4.1](deepseek-6-v4-and-v4-1.md) has the details.

## What flowed back into the main models

The side models were not dead ends. The map below shows the links that DeepSeek states in a paper or model card, and the two that are our inference.

<figure class="fig"><svg viewBox="0 0 780 502" role="img" aria-label="Map of influence: Coder-v1.5 started DeepSeekMath; DeepSeekMath gave GRPO to V2, R1, V3.2 and V4 and its data loop to Coder-V2; Coder-V2 merged into V2.5; DeepSeekMath-V2 fed V3.2-Speciale and the V4 formal-maths pipeline; reward-model work, the vision line and DSpark connect to V4."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">What flowed from the side models into the main line</text><text class="t-label" x="20.0" y="46.0" text-anchor="start">Specialised work</text><text class="t-label" x="470.0" y="46.0" text-anchor="start">Main models</text><rect class="box-1" x="20.0" y="58.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="79.0" text-anchor="start">Coder-v1.5 7B</text><rect class="box-1" x="20.0" y="98.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="119.0" text-anchor="start">DeepSeekMath 7B (GRPO, data loop)</text><rect class="box-1" x="20.0" y="138.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="159.0" text-anchor="start">Coder-V2</text><rect class="box" x="20.0" y="178.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="199.0" text-anchor="start">mHC (residual research)</text><rect class="box-2" x="20.0" y="218.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="239.0" text-anchor="start">DeepSeekMath-V2 (self-verification)</text><rect class="box-3" x="20.0" y="298.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="319.0" text-anchor="start">GRM / SPCT reward models</text><rect class="box-3" x="20.0" y="338.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="359.0" text-anchor="start">VL, VL2, Janus, OCR</text><rect class="box-3" x="20.0" y="378.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="399.0" text-anchor="start">DSpark (speculative decoding)</text><rect class="box" x="20.0" y="418.0" width="300.0" height="32.0" rx="6"/><text class="t-note" x="32.0" y="439.0" text-anchor="start">Engram (conditional memory)</text><rect class="box" x="470.0" y="58.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="79.0" text-anchor="start">DeepSeekMath 7B start</text><rect class="box" x="470.0" y="98.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="119.0" text-anchor="start">V2-Chat, Coder-V2, R1, V4 (GRPO)</text><rect class="box" x="470.0" y="138.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="159.0" text-anchor="start">V2.5 (merge, Sept 2024)</text><rect class="box" x="470.0" y="178.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="199.0" text-anchor="start">V4 residual stream (mHC)</text><rect class="box" x="470.0" y="218.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="239.0" text-anchor="start">V3.2-Speciale</text><rect class="box" x="470.0" y="258.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="279.0" text-anchor="start">V4 formal-maths pipeline</text><rect class="box" x="470.0" y="298.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="319.0" text-anchor="start">V4 post-training GRM</text><rect class="box" x="470.0" y="338.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="359.0" text-anchor="start">V4-Flash-Vision-Exp</text><rect class="box" x="470.0" y="378.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="399.0" text-anchor="start">V4 serving, V4-*-DSpark</text><rect class="box" x="470.0" y="418.0" width="290.0" height="32.0" rx="6"/><text class="t-note" x="482.0" y="439.0" text-anchor="start">V4.1 (Engram memory)</text><line class="edge" x1="320" y1="74" x2="466" y2="74" marker-end="url(#ah)"/><line class="edge" x1="320" y1="114" x2="466" y2="114" marker-end="url(#ah)"/><line class="edge" x1="320" y1="154" x2="466" y2="154" marker-end="url(#ah)"/><line class="edge" x1="320" y1="194" x2="466" y2="194" marker-end="url(#ah)"/><line class="edge" x1="320" y1="234" x2="466" y2="234" marker-end="url(#ah)"/><line class="edge" x1="320" y1="234" x2="466" y2="274" marker-end="url(#ah)"/><line class="edge" x1="320" y1="314" x2="466" y2="314" stroke-dasharray="5 4" marker-end="url(#ah)"/><line class="edge" x1="320" y1="354" x2="466" y2="354" stroke-dasharray="5 4" marker-end="url(#ah)"/><line class="edge" x1="320" y1="394" x2="466" y2="394" marker-end="url(#ah)"/><line class="edge" x1="320" y1="434" x2="466" y2="434" marker-end="url(#ah)"/><text class="t-tick" x="20.0" y="472.0" text-anchor="start">Solid: stated in a DeepSeek paper or model card. Dashed: our inference, or reuse not confirmed.</text><text class="t-tick" x="20.0" y="490.0" text-anchor="start">Not drawn: the DeepSeekMath data loop also built the Coder-V2 corpus; V3 and V3.2 were the bases of Prover-V2 and Math-V2.</text></svg><figcaption>What the side models gave the main line. Solid arrows are stated in a DeepSeek paper or model card; dashed arrows are our inference or a reuse that is not confirmed.</figcaption></figure>

| Specialised work | Went into | Evidence |
|---|---|---|
| Coder-v1.5 7B | the starting weights of DeepSeekMath 7B | DeepSeekMath paper, p2 |
| DeepSeekMath data loop | the Coder-V2 code and maths corpus | Coder-V2 paper, p2 |
| GRPO | V2-Chat RL, Coder-V2, R1, V4 | V2 p4; Coder-V2 p7; R1 p2; V4 p5 |
| Coder-V2-Instruct | DeepSeek-V2.5 (merge) | V2.5 model card |
| DeepSeekMath-V2 data and reward | DeepSeek-V3.2-Speciale | V3.2 report, p6 |
| DeepSeekMath-V2 self-verification | V4 formal-maths pipeline | V4 report, p37 |
| mHC ([the page on V4](deepseek-6-v4-and-v4-1.md)) | V4 residual connections | V4 report, p1 |
| Engram | V4.1 | V4.1 report ([the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md)); not in V4 |
| DSpark | V4 serving and DSpark checkpoints | DSpark paper, p1 |
| GRM line | V4's generative reward model | V4 report, pp29 to 30 (link is our reading) |
| Vision line (the idea of image tokens) | V4-Flash-Vision-Exp, then V4.1-Flash | model cards; V4.1 trains a new encoder from scratch |

The flow also ran the other way: V3 is the base of Prover-V2-671B, and V3.2-Exp-Base is the base of DeepSeekMath-V2.

## What is open, family by family

| Family | Weights | Inference code | Training code | Training data |
|---|---|---|---|---|
| Coder, Coder-V2 | yes, all sizes | usage examples | a fine-tuning script only (Coder) | described only |
| DeepSeekMath | base, instruct, RL | usage and evaluation | no (GRPO described, not released) | described only |
| DeepSeekMath-V2 | yes (Apache 2.0) | yes | no | described only |
| Prover V1, V1.5, V2 | yes | search and evaluation code (V1.5) | no | V1 dataset and ProverBench released |
| VL, VL2 | yes | yes | no | described only |
| Janus family | yes | yes | no | described only |
| DeepSeek-OCR, OCR 2 | yes (MIT; Apache 2.0) | yes, with vLLM | no | described only |
| ESFT | 13 checkpoints | yes (MIT) | yes (MIT) | small task datasets |
| GRM | yes, linked from the paper, outside the deepseek-ai organisation | usage examples | no | no |

The pattern from [Part 1](deepseek-1-every-model-and-what-is-open.md) holds. DeepSeek opens weights and inference code, but never pre-training code or data. Its released training code is narrow: the Coder fine-tuning script, ESFT and the DeepSpec drafters.

> [!TAKEAWAYS]
> - VL2 cuts images into 384-pixel tiles plus a thumbnail; Janus reads images with one encoder and draws them with another.
> - DeepSeek-OCR reads a page back from 64 to 400 vision tokens. On clean test pages, average precision was about 97% under 10x compression and about 60% near 20x.
> - The released VL2 code picks the grid that keeps the most pixels: a 1920 x 1080 screenshot gets 4 x 2 tiles and 1,807 tokens.
> - DeepSeek-OCR's token count is (side / 16) squared, divided by 16: 64, 100, 256 or 400 tokens for one page. New-line tokens and a separator add a few more places.
> - DeepSeek-V4.1-Flash reads images natively, with a new encoder trained from scratch. The idea of the vision line moved over; its parts did not.
> - ESFT fine-tunes only the experts a task uses, and comes close to full fine-tuning with less loss of general ability.
> - GRPO, the maths data loop, Coder-V2 and Math-V2's self-verification all flowed into the main models.

**Next:** [the page on DeepInfer](deepseek-9-deepinfer.md) opens the engine DeepSeek uses to serve these models, and compares it with vLLM and SGLang. The [LLM Inference series](llm-inference-1-prefill-and-decode.md) shows how models like these are served.

<details>
<summary>Research notes: sources, versions and things we could not confirm</summary>

- Paper versions used: VL 2403.05525v2, VL2 2412.10302v1, Janus 2410.13848v1, JanusFlow 2411.07975v2, Janus-Pro 2501.17811v1, OCR 2510.18234v1, OCR 2 2601.20552v1, ESFT 2407.01906v2, DSpark 2607.05147v1. Page numbers in the boxes are 1-based PDF pages of these versions.
- Release dates are Hugging Face repository creation dates, which are not always announcement dates. The DeepSeek news page dates V4-Flash-Vision-Exp to 21 August 2026; its repository creation date is 31 August 2026.
- Licenses checked through the GitHub API on 1 January 2027. The DeepSeek-OCR-2 repository has an Apache-2.0 `LICENSE.txt` (added 27 January 2026). The ESFT repository has `LICENSE-CODE` (MIT) and `LICENSE-MODEL` (the DeepSeek License Agreement), both from its first commit. The first version of this page said these files could not be found. That was wrong.
- Model list checked on 1 January 2027 against the Hugging Face API (107 repositories in deepseek-ai) and the GitHub organisation. There is no new specialised model after DeepSeek-OCR 2, and the arXiv versions listed above are still the latest.
- The VL2 grid choice in our script follows the released code (`select_best_resolution` in `deepseek_vl2/models/processing_deepseek_vl_v2.py`), which keeps the most effective resolution first and the least waste second. The paper text describes least padding only. Every grid with at most 9 tiles is a candidate, as the paper states. The shipped `processor_config.json` of deepseek-ai/deepseek-vl2 lists the same 23 grids (read 1 January 2027).
- The OCR calculator uses the DeepSeek-V2-Lite tokenizer as a stand-in. DeepSeek-OCR's tokenizer has about 129K entries, so real text-token counts differ. We did not measure by how much.
- DeepSeek-V4.1-Flash and vision: the model card of deepseek-ai/DeepSeek-V4.1-Flash (read 1 January 2027) has the pipeline tag image-text-to-text and a paragraph "Multimodal architecture". The cards of the 1017 and 1214 updates carry the same tag. The card of V4-Flash-Vision-Exp does not name its encoder, so a link between that model and the older vision models is still not confirmed.

</details>

## References

- Lu et al., [DeepSeek-VL](https://arxiv.org/abs/2403.05525) (2024); Wu et al., [DeepSeek-VL2](https://arxiv.org/abs/2412.10302) (2024) and [code](https://github.com/deepseek-ai/DeepSeek-VL2).
- Wu et al., [Janus](https://arxiv.org/abs/2410.13848) (2024); Ma et al., [JanusFlow](https://arxiv.org/abs/2411.07975) (2024); Chen et al., [Janus-Pro](https://arxiv.org/abs/2501.17811) (2025); [code for all three](https://github.com/deepseek-ai/Janus).
- Wei, Sun and Li, [DeepSeek-OCR](https://arxiv.org/abs/2510.18234) (2025) and [code](https://github.com/deepseek-ai/DeepSeek-OCR); [DeepSeek-OCR 2](https://arxiv.org/abs/2601.20552) (2026) and [weights](https://huggingface.co/deepseek-ai/DeepSeek-OCR-2).
- Li et al., [Autoregressive Image Generation without Vector Quantization](https://arxiv.org/abs/2406.11838) (2024).
- Wang et al., [ESFT](https://arxiv.org/abs/2407.01906) (2024) and [code](https://github.com/deepseek-ai/ESFT).
- Cheng et al., [DSpark](https://arxiv.org/abs/2607.05147) (2026) and [DeepSpec](https://github.com/deepseek-ai/DeepSpec); [DeepSeek-V4-Flash-Vision-Exp model card](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-Vision-Exp).
- [DeepSeek-V4.1-Flash model card](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) (the multimodal architecture paragraph), read 1 January 2027.

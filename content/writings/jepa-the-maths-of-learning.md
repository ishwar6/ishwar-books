---
title: "The Maths of JEPA Training: 15 Formulas on One Batch"
description: "From the energy to InfoNCE, VICReg, the slow copy, SIGReg, LeJEPA and I-JEPA: each formula derived and worked by hand on the same four balls."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
motif: graph
accent: "#4fd1a1"
series_part: 37
---

Here are four balls. Somebody looks at each of them twice and writes down two numbers per look. Now ask five losses what they think of these eight points. They answer **0.25**, **0.43**, **14.27**, **0.088** and **0.046**.

Same points, five prices. Each loss wants something else from the batch, and each has a reason.

This page walks through all of them with one table of numbers. Every formula answers a question that the one before leaves open. So if you forget a link, you can rebuild it from its neighbours. Take a sheet of paper.

> [!TIP] The whole idea in one minute
> An **energy** scores how badly two things fit. Gibbs turns scores into shares, and **InfoNCE** asks for a large share of the right partner. If you do not want opponents, put a price on a bad cloud (**VICReg**), or add a predictor and block one side (**BYOL**, **I-JEPA**). **LeJEPA** names the best cloud for an unknown task, a round Gaussian, and tests each batch for it. All the time, one question decides: what does the loss charge when everything becomes one point?

<figure class="fig sketch"><svg viewBox="0 0 600 520" role="img" aria-label="Five steps of the page. Score the fit, formulas 1 to 4. Price a bad cloud, 5 to 8. Or block one side, 9 and 10. Name the best shape, 11 to 13. Put it together, 14 and 15. Beside each step stands the question that it leaves open."><text class="sk-t sk-c1 sk-b" x="92" y="53" font-size="20" text-anchor="end">1 to 4</text><path class="sk-f1" d="M118 16L338 16Q350 16 350 28L350 62Q350 74 338 74L118 74Q106 74 106 62L106 28Q106 16 118 16Z"/><path class="sk-l1" d="M116.1 14.8 C163.7 17.6, 206.1 17.4, 336.5 14.8 M117.5 15.9 C194 18.2, 272.3 18.2, 337.9 15.3 M338 16 C345.1 14.6, 349.7 19.7, 350.5 29.7 M338.7 16.6 C348.4 15.5, 350.5 19.7, 350.7 30.2 M350 29.9 C350.6 40.4, 351.2 49.2, 349.6 64 M349.3 28.1 C349 37.6, 350.3 45.5, 350.4 62.9 M350 62 C348.6 69.7, 345.1 73.9, 336.7 76.2 M351.3 62.6 C348.9 68.7, 343.5 75, 335.7 71.7 M338.1 73.6 C258.6 76.2, 176 74.7, 119.9 75.1 M337.1 74.9 C285.1 73.2, 231.1 73.6, 118.8 73.8 M118 74 C111.6 75.8, 108 69.5, 104.3 60.6 M119.5 72.3 C110.5 76.1, 105 71.1, 108.3 63.2 M105.6 63.7 C108.1 49, 107.7 41.4, 106.4 29.3 M105.5 60.9 C105.4 48.7, 105.9 37.1, 106.3 28.6 M106 28 C106.7 21.7, 110.5 14.4, 119.3 14 M106.8 29.6 C107.5 19.3, 110.8 16.8, 119.6 17.7 M118 16 C118 16, 118 16, 118 16 M118 16 C118 16, 118 16, 118 16"/><text class="sk-t sk-b" x="228" y="51.8" font-size="20" text-anchor="middle">score, share, search</text><text class="sk-t" x="372" y="53" font-size="19.5" text-anchor="start">must I have opponents?</text><path class="sk-l0" d="M228.9 79.9 C227.5 84, 229.8 91.8, 227.6 113.3 M227.8 77 C228.2 90.1, 227.3 104.3, 228.4 110.9"/><path class="sk-l0" d="M227.9 112.3 C227.1 109.2, 224.9 107.7, 221.6 100.7 M228.1 112.1 C225.4 107.4, 223.1 103.3, 221.6 101.2"/><path class="sk-l0" d="M227.4 111.9 C228.8 110.5, 230.8 107.9, 233.9 101.6 M228.2 111.9 C229.1 109.3, 230.8 107.1, 234.4 101.1"/><text class="sk-t sk-cbad sk-b" x="92" y="153" font-size="20" text-anchor="end">5 to 8</text><path class="sk-fbad" d="M118 116L338 116Q350 116 350 128L350 162Q350 174 338 174L118 174Q106 174 106 162L106 128Q106 116 118 116Z"/><path class="sk-lbad" d="M119.4 114.7 C162.5 116.2, 207.8 116.3, 337.3 116.3 M118.8 116.9 C170.5 115, 222.2 114.8, 337.6 116.3 M338 116 C347.1 117, 350.8 120.1, 352 130 M339.7 115.7 C344 117.3, 348.6 118.7, 352.5 127.1 M351.2 127.8 C350.3 136.8, 349.4 145.1, 351.9 163.9 M351 128.8 C350.3 137.6, 350.1 147.4, 349.3 161.2 M350 162 C347.9 172, 347.7 173.8, 337.2 174.9 M350.7 163 C348.3 170.1, 347.1 176.4, 339.4 174 M336.6 172.8 C279.1 178, 225 177.2, 119.9 173 M338.8 174.8 C253.5 175, 170.3 174.2, 117.4 174.3 M118 174 C109.4 172.5, 107.9 171.7, 104 162.9 M119.7 172.6 C112.2 172.9, 103.7 170.3, 103.8 163.8 M105.9 164 C105 148.9, 105 136.8, 108 126.9 M106.2 161.2 C105.5 155.6, 105.6 147.5, 106.8 127.7 M106 128 C104 119.5, 110.2 117.2, 117.5 117.2 M104.1 126.8 C106.9 119.6, 109.1 117.3, 118.3 113.7 M118 116 C118 116, 118 116, 118 116 M118 116 C118 116, 118 116, 118 116"/><text class="sk-t sk-b" x="228" y="151.8" font-size="20" text-anchor="middle">price a bad cloud</text><text class="sk-t" x="372" y="153" font-size="19.5" text-anchor="start">must I have a price?</text><path class="sk-l0" d="M228.3 179.7 C225.5 184.8, 226.8 193, 228.5 210.6 M227.1 178.2 C228.4 187.6, 228.2 195.3, 228 212"/><path class="sk-l0" d="M227.7 212.2 C226.7 209.5, 225.7 208.2, 222 201.3 M227.8 211.8 C226.1 209.1, 224 205.5, 221.5 200.8"/><path class="sk-l0" d="M227.2 211.8 C230 209.1, 230 208.2, 234.3 200.7 M228 212.3 C229.7 208.9, 232.1 205.5, 235 200.7"/><text class="sk-t sk-c2 sk-b" x="92" y="253" font-size="20" text-anchor="end">9, 10</text><path class="sk-f2" d="M118 216L338 216Q350 216 350 228L350 262Q350 274 338 274L118 274Q106 274 106 262L106 228Q106 216 118 216Z"/><path class="sk-l2" d="M118.8 214.5 C161.3 219.8, 205.6 216.6, 338.1 217.8 M118.3 216 C189 215, 258.3 214.5, 337.3 215.3 M338 216 C344.7 215, 351.9 220.5, 349.2 226 M336.3 214.7 C344.7 214.1, 351.8 217.8, 349.2 229.1 M348 230.2 C350.9 240, 348.4 250.1, 349.8 263.8 M350.6 227.3 C350.7 237.6, 351.3 247, 350.5 261.7 M350 262 C351.5 269.9, 345.9 273.7, 337.7 273.7 M350.2 263.4 C347.6 271.5, 345.7 272.6, 338.1 276.2 M338.8 275.8 C259.4 270.9, 182.2 271, 119.9 274.7 M338.6 274.8 C267.8 274.9, 197.4 274.8, 117.9 274.7 M118 274 C111.5 273.5, 107.8 269.6, 108.1 260.9 M120 272.9 C108.9 274.8, 107.4 269.5, 104.4 264.5 M106.3 260 C106.3 255.6, 106.7 245.8, 105.1 228.9 M106.8 261.5 C106.9 253.4, 106.7 244.3, 105.1 228.9 M106 228 C105.6 221.7, 109.9 215.7, 120.1 216 M105.8 228.3 C106.4 220, 112.5 217.8, 117 214.7 M118 216 C118 216, 118 216, 118 216 M118 216 C118 216, 118 216, 118 216"/><text class="sk-t sk-b" x="228" y="251.8" font-size="20" text-anchor="middle">block one side</text><text class="sk-t" x="372" y="253" font-size="19.5" text-anchor="start">is there no guarantee?</text><path class="sk-l0" d="M227.7 279.6 C228.8 285.5, 229 289.8, 229.4 312.3 M228.7 277.2 C227.7 289.6, 228.1 302.2, 227.7 310.9"/><path class="sk-l0" d="M227.4 312.2 C226.1 309.7, 224.7 307, 220.7 300.3 M228.4 312.2 C225.4 307.9, 222.9 303.9, 221.4 301.2"/><path class="sk-l0" d="M228.6 311.7 C229.4 309.3, 230.6 307.1, 234.6 301.3 M227.7 311.9 C230.9 307.5, 233.3 303.2, 234.9 301.1"/><text class="sk-t sk-c3 sk-b" x="92" y="353" font-size="20" text-anchor="end">11 to 13</text><path class="sk-f3" d="M118 316L338 316Q350 316 350 328L350 362Q350 374 338 374L118 374Q106 374 106 362L106 328Q106 316 118 316Z"/><path class="sk-l3" d="M118.3 314.4 C163.9 314.6, 207.3 315.5, 338.9 315.5 M117.7 315.1 C163.6 315, 208.2 316.1, 338.9 316.3 M338 316 C346.7 317.3, 348.6 321, 350.7 326.3 M337.3 313.8 C345.3 316, 350 322, 351 326 M349.2 328.1 C351.5 336.4, 351.9 346, 352.1 363.8 M350.2 328 C348.9 337.6, 350.2 348.9, 349.4 362.2 M350 362 C350.7 367.8, 344.1 373.7, 338.2 372.4 M349.6 363.7 C352.1 367.9, 344.3 373.9, 336.7 373.5 M337.3 375 C283.7 372.7, 227.4 373.5, 119.8 372.6 M338.4 374.7 C282.1 376.7, 224.6 375.5, 118.4 373.3 M118 374 C109.3 374.6, 107.7 371.8, 107.7 363.2 M120.2 373.1 C110.6 371.7, 106.1 368.7, 105 360.1 M106.7 360.3 C107.7 351.2, 108.5 345.6, 106.6 326.5 M105.3 361.9 C106.1 351.3, 105.5 343.3, 105.6 328 M106 328 C107.3 319.6, 109.6 314.1, 118.4 314.9 M107.6 329.9 C105.8 320.3, 110.7 318.3, 115.7 315.7 M118 316 C118 316, 118 316, 118 316 M118 316 C118 316, 118 316, 118 316"/><text class="sk-t sk-b" x="228" y="351.8" font-size="20" text-anchor="middle">name the best shape</text><text class="sk-t" x="372" y="353" font-size="19.5" text-anchor="start">how do I train on it?</text><path class="sk-l0" d="M227.1 379.4 C227.7 386.2, 226.9 390.9, 225.9 414 M228 378.3 C228 384.9, 229 393.3, 227.3 412.1"/><path class="sk-l0" d="M227.2 412.1 C227.1 409.9, 225.4 407.4, 221 401 M228.1 411.8 C226.1 408.8, 224.7 406.1, 221.2 400.8"/><path class="sk-l0" d="M228.3 411.7 C228.9 409.6, 231.3 407.5, 234.9 400.3 M228.3 412.3 C230.1 409.3, 232 406.1, 234.8 400.7"/><text class="sk-t sk-c4 sk-b" x="92" y="453" font-size="20" text-anchor="end">14, 15</text><path class="sk-f4" d="M118 416L338 416Q350 416 350 428L350 462Q350 474 338 474L118 474Q106 474 106 462L106 428Q106 416 118 416Z"/><path class="sk-l4" d="M117.7 414.3 C162.6 413.1, 205.2 414.5, 339.7 417 M117.1 416.1 C182.1 416.9, 246.1 415.8, 338.6 415.3 M338 416 C344.3 415.3, 349.7 421.4, 347.9 426.6 M338.3 417.3 C346 417.8, 348.1 421, 347.8 428 M350.5 426 C351.2 439.7, 350.1 455.5, 350 463.7 M349.8 428.7 C349.3 437.6, 349.1 448.5, 350.6 462.7 M350 462 C350 470.1, 346.7 473.6, 338.7 475.5 M349.1 464.1 C351.4 469.3, 347.9 475.3, 340.4 475.8 M339.5 474.2 C264 474.5, 188.4 472.3, 119.8 474.3 M338.1 474.7 C250.5 471.6, 163.8 473, 118.9 473.7 M118 474 C111.4 475.6, 107.6 469.6, 107.4 461.2 M116 473.4 C112.3 473.6, 104.8 467.8, 105.6 460.8 M107.1 460.6 C104.6 451.1, 105.8 441, 108.1 428.5 M105.9 462.2 C106.2 451.4, 105.2 440.1, 106.1 427.1 M106 428 C104.5 421.8, 109.3 416.9, 116.6 418.1 M104.9 427 C105.2 420.6, 109 413.7, 119.5 416.6 M118 416 C118 416, 118 416, 118 416 M118 416 C118 416, 118 416, 118 416"/><text class="sk-t sk-b" x="228" y="451.8" font-size="20" text-anchor="middle">the full losses</text><text class="sk-t" x="372" y="453" font-size="19.5" text-anchor="start">and now: act</text></svg><figcaption>The whole page. Each box leaves one question open, and the next box takes it up.</figcaption></figure>

## The batch

The first look gives the guess $$\hat s_i$$ of ball $$i$$, the second the target $$s_i$$. There are $$N=4$$ balls with $$d=2$$ numbers each.

| Ball | Guess $$\hat s_i$$ | Target $$s_i$$ |
|---|---|---|
| A | (1, 1) | (1, 0.5) |
| B | (1, 0) | (1, −0.5) |
| C | (−1, 0) | (−1, 0.5) |
| D | (−1, −1) | (−1, −0.5) |

Number 1 is the same in both looks. Number 2 is always off by a half: a good part of it is dust. Remember this, because every loss below treats the two numbers differently.

<figure class="fig sketch"><svg viewBox="0 0 600 396" role="img" aria-label="The batch in the plane. Guesses in orange: A at 1, 1, B at 1, 0, C at minus 1, 0, D at minus 1, minus 1. Targets in green, each half a unit above or below its guess. The two looks agree left to right and differ up and down."><path class="sk-l0" d="M28.6 177.1 C103.6 179.8, 174.9 179.7, 390.9 177.1 M29.6 177.9 C155.9 180.7, 283.4 180.7, 392 177.5"/><path class="sk-l0" d="M210.7 23.3 C210.6 83.9, 212.3 146.9, 209.7 334.9 M209.9 21.3 C208 137.3, 207.3 254.1, 210.3 333.2"/><path class="sk-lbad sk-thick" d="M339.7 60.7 C341.6 70.1, 339.3 84.1, 340.9 118.5 M340.2 60.4 C339.9 82.4, 340.8 106.5, 340.9 119.9"/><circle class="sk-f2" cx="340" cy="60" r="11"/><path class="sk-l2" d="M339.2 49 C341.2 48.7, 343.1 50.2, 344.8 51.6 C346.4 53.1, 348.4 55.4, 349.1 57.7 C349.7 60, 349.5 63.3, 348.7 65.3 C347.9 67.3, 346.2 68.7, 344.1 69.6 C342.1 70.6, 338.7 71.6, 336.5 70.9 C334.3 70.3, 332 67.6, 330.9 65.8 C329.9 64, 329.9 62.4, 330.2 60 C330.6 57.5, 331.3 53.1, 333 51.2 C334.7 49.4, 339 49.4, 340.3 48.9 C341.6 48.3, 340.8 47.6, 340.7 47.9 M340 47.1 C341.9 46.6, 344.9 47.5, 346.4 49.4 C348 51.3, 348.9 55.9, 349.2 58.4 C349.6 60.9, 349.7 62.1, 348.6 64.3 C347.4 66.4, 344.1 70.5, 342.3 71.5 C340.4 72.5, 339.2 71, 337.6 70.2 C336 69.3, 333.9 68.3, 332.6 66.4 C331.3 64.5, 329.5 60.9, 329.6 58.6 C329.7 56.2, 331.7 54, 333.2 52.4 C334.7 50.8, 337.2 49.3, 338.6 48.9 C340 48.4, 341 49.6, 341.4 49.8"/><circle class="sk-f3" cx="340" cy="119" r="11"/><path class="sk-l3" d="M337.1 108.8 C338.9 107.8, 341 107.6, 342.8 108.2 C344.6 108.8, 346.7 110.1, 348.1 112.3 C349.5 114.6, 351.1 118.9, 351.1 121.6 C351.1 124.2, 349.6 126.8, 348 128.5 C346.3 130.2, 343.7 131.7, 341.4 131.6 C339.1 131.4, 336.2 129.2, 334.4 127.7 C332.5 126.1, 330.6 124.7, 330.1 122.4 C329.7 120.2, 330.3 116.6, 331.8 114.2 C333.4 111.7, 337.8 108.8, 339.5 107.9 C341.1 107, 342 108.4, 341.9 108.7 M337.1 106.9 C339.2 105.9, 341.5 106.1, 343.8 107.6 C346.1 109.1, 349.8 113.1, 350.8 115.7 C351.8 118.3, 350.5 121.1, 349.7 123.2 C348.9 125.4, 347.8 127.2, 346.2 128.7 C344.5 130.1, 341.7 132.2, 339.6 131.8 C337.5 131.4, 335.1 128.4, 333.6 126.2 C332.2 124, 331 120.9, 331 118.7 C330.9 116.5, 332.3 114.8, 333.5 113 C334.6 111.2, 337.2 108.6, 337.9 107.9 C338.6 107.1, 337.8 108.5, 337.7 108.5"/><text class="sk-t sk-b" x="364" y="96.5" font-size="20" text-anchor="middle">A</text><path class="sk-lbad sk-thick" d="M340.3 179.7 C337.2 189.8, 338.5 203, 340.5 235.6 M339.1 178.2 C340.5 194, 340.2 208.2, 340 237"/><circle class="sk-f2" cx="340" cy="178" r="11"/><path class="sk-l2" d="M341.9 168.4 C344.2 168.8, 347.3 170.2, 348.7 171.6 C350.1 173, 350.3 174.6, 350.1 176.6 C350 178.7, 349.2 182.2, 347.7 184.1 C346.3 185.9, 343.5 187.6, 341.5 188 C339.5 188.4, 337.7 187.2, 335.7 186.3 C333.7 185.4, 330.4 184.4, 329.4 182.4 C328.5 180.3, 329 175.9, 329.9 173.9 C330.8 171.8, 332.4 171, 334.5 170.1 C336.7 169.2, 341.4 168.8, 342.9 168.6 C344.3 168.3, 343.3 168.6, 343.2 168.6 M334.9 169.4 C336.5 168.2, 339.6 166.5, 341.5 167 C343.5 167.5, 344.9 170.6, 346.5 172.5 C348.1 174.5, 351.1 176.3, 351.1 178.5 C351.2 180.7, 348.6 184.2, 346.8 185.7 C345 187.1, 342 186.9, 340.3 187.4 C338.5 187.8, 337.8 189.3, 336.3 188.5 C334.8 187.8, 332.1 185.4, 331.3 182.8 C330.5 180.2, 331.1 175.2, 331.4 172.9 C331.8 170.6, 333.1 169.5, 333.5 168.8 C333.9 168.1, 333.3 168.9, 333.8 168.9"/><circle class="sk-f3" cx="340" cy="237" r="11"/><path class="sk-l3" d="M337.5 227.5 C339.4 227.1, 342.8 226.7, 344.9 227.7 C347 228.7, 349.3 231.3, 349.9 233.5 C350.5 235.7, 349.3 238.9, 348.6 240.9 C347.9 242.9, 347.4 244.3, 345.6 245.5 C343.9 246.6, 340.5 247.8, 338.3 247.6 C336 247.5, 333.8 246.4, 332.3 244.5 C330.7 242.6, 329 238.4, 329.1 236 C329.2 233.6, 331.3 231.6, 332.9 230.1 C334.5 228.6, 337.5 227.9, 338.7 227.3 C339.9 226.6, 340.2 226.2, 340.1 226.2 M343.1 228.4 C344.6 228.9, 346.6 229.8, 347.9 231.9 C349.2 234, 350.8 238.9, 350.8 241 C350.7 243.1, 349.1 243.4, 347.4 244.5 C345.7 245.6, 343.2 247.3, 340.6 247.5 C337.9 247.7, 333.1 247.3, 331.6 245.8 C330 244.4, 331.3 241.3, 331.1 238.9 C330.9 236.5, 329.6 233.8, 330.5 231.5 C331.4 229.3, 334.2 226.3, 336.4 225.5 C338.6 224.8, 342.5 226.8, 343.8 227 C345.1 227.2, 344.4 226.4, 344.3 226.8"/><text class="sk-t sk-b" x="364" y="214.5" font-size="20" text-anchor="middle">B</text><path class="sk-lbad sk-thick" d="M80.9 176.3 C79.5 167.8, 79.9 152.2, 80.1 121.1 M80.3 178 C80.2 159.3, 78.8 139.8, 79.2 118.2"/><circle class="sk-f2" cx="80" cy="178" r="11"/><path class="sk-l2" d="M84.5 167.1 C86.6 167.7, 88.9 171, 89.9 173.1 C90.9 175.2, 91.2 177.3, 90.6 179.6 C90 182, 88.2 185.7, 86.2 187.3 C84.3 188.8, 80.9 189, 78.7 188.9 C76.5 188.7, 74.3 188, 73 186.4 C71.7 184.8, 71.2 181.5, 70.7 179.1 C70.2 176.7, 69.2 173.8, 70.2 172 C71.1 170.2, 74 169.1, 76.4 168.4 C78.9 167.7, 83 167.3, 84.7 167.7 C86.4 168.1, 86.5 170.6, 86.4 170.9 M80.8 166.4 C82.8 166.5, 85 169, 86.8 170.5 C88.7 172.1, 91.7 173.5, 91.8 175.6 C91.9 177.7, 89 180.8, 87.4 183.1 C85.8 185.4, 84.1 188.9, 82.1 189.5 C80 190, 76.6 187.8, 75 186.5 C73.3 185.3, 73.1 183.9, 72 181.8 C71 179.7, 68.6 176.4, 68.7 174.1 C68.9 171.9, 71.2 169.7, 73 168.5 C74.7 167.2, 78 167.1, 79.2 166.7 C80.5 166.3, 80.3 165.5, 80.3 166"/><circle class="sk-f3" cx="80" cy="119" r="11"/><path class="sk-l3" d="M80.3 107.4 C82.4 107.3, 84.9 108.8, 86.7 110.7 C88.5 112.5, 90.9 115.7, 91.1 118.4 C91.2 121, 89 124.7, 87.7 126.5 C86.3 128.3, 85.1 128.7, 83 129 C81 129.3, 77.3 129.1, 75.2 128.2 C73.2 127.3, 71.4 125.6, 70.7 123.6 C69.9 121.5, 70.3 118.2, 70.9 115.9 C71.5 113.6, 72.7 111.2, 74.4 109.8 C76 108.3, 79.5 107.4, 80.7 107.3 C82 107.2, 81.7 108.7, 81.7 109.1 M77.9 108 C79.6 107.6, 82.3 109.5, 84.3 110.6 C86.4 111.8, 89.5 112.7, 90.2 115 C90.9 117.3, 89.4 122, 88.7 124.3 C88 126.6, 88 127.8, 86 128.8 C84.1 129.8, 79.1 130.6, 76.9 130.3 C74.7 130, 74.1 128.8, 72.9 126.9 C71.7 125.1, 69.9 122.1, 69.9 119.4 C70 116.7, 71.7 112.8, 73.2 110.8 C74.6 108.9, 77.4 107.6, 78.5 107.5 C79.7 107.3, 79.9 109.6, 79.9 109.8"/><text class="sk-t sk-b" x="56" y="155.5" font-size="20" text-anchor="middle">C</text><path class="sk-lbad sk-thick" d="M81.6 295.3 C80.2 283, 79.9 271.1, 79.7 238.2 M79.3 295.7 C80.3 272.9, 79.9 250, 80.6 237.6"/><circle class="sk-f2" cx="80" cy="296" r="11"/><path class="sk-l2" d="M76.1 285.6 C77.8 284.5, 81.1 284.3, 82.9 284.9 C84.8 285.4, 86 287.1, 87.3 289 C88.6 290.9, 90.7 293.8, 90.6 296.3 C90.5 298.8, 88.1 302.3, 86.5 304 C84.8 305.8, 82.5 306.3, 80.6 306.7 C78.7 307.1, 76.7 307.6, 75 306.4 C73.3 305.2, 71.3 301.9, 70.4 299.5 C69.5 297.1, 68.4 294.4, 69.6 291.9 C70.8 289.5, 76.1 285.8, 77.7 284.6 C79.3 283.5, 79.6 284.4, 79.3 284.8 M75.6 287.2 C77.4 286.3, 79.8 286.3, 82.1 286.6 C84.5 286.9, 88.1 287.2, 89.5 289.1 C90.9 290.9, 90.9 295.2, 90.4 297.8 C90 300.5, 88.5 303.2, 86.9 305 C85.3 306.8, 82.8 308.7, 80.8 308.7 C78.9 308.7, 77.2 306.8, 75.3 305.1 C73.5 303.4, 70.7 300.8, 69.9 298.5 C69.2 296.2, 70.2 293.5, 70.9 291.3 C71.5 289, 73.1 285.7, 74 285 C74.8 284.2, 75.8 286.4, 76 286.8"/><circle class="sk-f3" cx="80" cy="237" r="11"/><path class="sk-l3" d="M82.9 226.1 C84.8 226.8, 86.9 230.2, 88 232.4 C89.1 234.6, 89.7 237.2, 89.4 239.5 C89.1 241.7, 87.8 244.2, 86.3 245.7 C84.7 247.1, 82.6 247.9, 80.3 248 C78 248.1, 74.3 248, 72.5 246.4 C70.7 244.8, 69.9 240.7, 69.6 238.3 C69.4 235.8, 70 234, 71.1 231.9 C72.2 229.9, 73.9 226.9, 76.2 225.9 C78.5 225, 83.3 226.1, 84.7 226.2 C86.2 226.3, 84.9 226.2, 84.9 226.6 M83.8 225.8 C85.9 226.3, 90.3 228.8, 91.2 231.3 C92.2 233.7, 90.5 237.8, 89.6 240.2 C88.7 242.7, 88 244.5, 85.9 245.8 C83.8 247.2, 79.3 248.4, 77 248.2 C74.8 248, 73.5 246.8, 72.4 244.8 C71.4 242.9, 70.8 239.2, 70.9 236.5 C71 233.8, 72.4 230.6, 73.3 228.8 C74.2 227.1, 74.6 226.7, 76.4 226.3 C78.2 225.8, 82.7 225.8, 84.4 226.1 C86 226.3, 86.4 227.5, 86.5 227.6"/><text class="sk-t sk-b" x="56" y="273.5" font-size="20" text-anchor="middle">D</text><circle class="sk-f2" cx="440" cy="84" r="11"/><path class="sk-l2" d="M440.8 72.5 C442.8 72.5, 445.3 74.4, 446.8 75.9 C448.3 77.5, 449.6 79.4, 449.8 81.9 C449.9 84.4, 448.8 88.7, 447.6 90.7 C446.4 92.8, 444.5 93.5, 442.4 94 C440.3 94.6, 436.9 95.1, 434.8 94.2 C432.7 93.3, 430.6 90.8, 429.7 88.8 C428.9 86.8, 428.9 84.2, 429.7 82 C430.4 79.9, 432.3 77.3, 434.2 75.7 C436.1 74.1, 440.1 72.6, 441.2 72.3 C442.4 72, 440.8 73.6, 441 74 M444.4 72.6 C446.3 73.2, 448.6 74.7, 449.3 76.9 C450 79, 449 82.9, 448.8 85.7 C448.5 88.4, 449.1 92.1, 447.8 93.5 C446.5 94.9, 443.4 94.6, 441.1 94.3 C438.8 94.1, 435.6 93.6, 433.9 92 C432.3 90.4, 431.6 86.6, 431.1 84.6 C430.5 82.6, 429.6 81.6, 430.5 79.9 C431.4 78.1, 434 75.2, 436.2 73.9 C438.4 72.6, 442.7 72.2, 443.8 72.1 C444.9 72, 443.3 72.9, 442.9 73.4"/><text class="sk-t sk-c2 sk-b" x="462" y="91" font-size="20" text-anchor="start">guess</text><circle class="sk-f3" cx="440" cy="130" r="11"/><path class="sk-l3" d="M438.7 118.8 C440.9 118.1, 443.3 118, 445.1 119.1 C446.9 120.2, 448.4 123.1, 449.3 125.6 C450.2 128.1, 450.9 131.8, 450.5 134.2 C450 136.7, 448.3 139, 446.5 140.4 C444.7 141.7, 441.9 142.7, 439.6 142.3 C437.3 141.9, 434.5 139.8, 432.7 138 C431 136.2, 429.1 133.9, 429.1 131.4 C429.1 128.9, 431 125.2, 432.7 123.1 C434.4 120.9, 438.2 118.9, 439.4 118.3 C440.7 117.7, 440.1 119, 440.3 119.5 M441.6 118.7 C443.7 118.8, 445.6 119.7, 447.1 121.6 C448.7 123.5, 450.5 127.5, 450.9 130 C451.3 132.5, 450.9 134.5, 449.4 136.6 C447.9 138.7, 444.1 141.7, 441.8 142.5 C439.5 143.3, 437.4 142.5, 435.6 141.2 C433.9 140, 432.3 137.4, 431.5 135 C430.8 132.6, 430.5 129.1, 431.3 126.8 C432 124.4, 434.2 122.5, 436.1 120.9 C438.1 119.4, 442.1 117.8, 443.2 117.4 C444.2 117, 442.9 118.2, 442.6 118.4"/><text class="sk-t sk-c3 sk-b" x="462" y="137" font-size="20" text-anchor="start">target</text><path class="sk-lbad sk-thick" d="M427.7 174 C433.5 174.4, 436.6 176, 453.9 177.1 M427 176.1 C435.1 176.8, 442 175.6, 452.7 175.2"/><text class="sk-t sk-cbad sk-b" x="462" y="183" font-size="20" text-anchor="start">dust</text><text class="sk-t" x="210" y="364" font-size="20" text-anchor="middle">number 1: both looks agree</text><text class="sk-t" x="226" y="42" font-size="20" text-anchor="start">number 2</text><text class="sk-t" x="210" y="390" font-size="20" text-anchor="middle">number 2: always off by a half</text></svg><figcaption>The eight points. Each line joins the two looks at one ball.</figcaption></figure>

## From a distance to a probability

**1. Energy.** [How badly](jepa-energy.md) does target $$k$$ fit guess $$i$$?

$$
E_{ik}=\lVert\hat s_i-s_k\rVert^2
$$

Ball A against the four targets gives 0.25, 2.25, 4.25 and 6.25. Ball B gives 0.25, 0.25, 4.25 and 4.25. So B cannot tell its own target from the one of A.

**Without it** there is nothing to compare.

**2. Gibbs.** How does a score become a share? An energy has no natural zero, so only differences may count. The exponential does this: a shift of all energies becomes a common factor, and the division removes it.

$$
P_{ik}=\frac{e^{-\beta E_{ik}}}{\sum_j e^{-\beta E_{ij}}}
$$

$$\beta$$ says how strictly energies count. We take $$\beta=1$$. For A, subtract 0.25 from all four. The terms are $$e^0$$, $$e^{-2}$$, $$e^{-4}$$, $$e^{-6}$$, or 1, 0.135, 0.018 and 0.002. Their sum is 1.156, so A's own target gets **0.865**. For B it is only 0.491, because two targets fit equally well.

**Without the sum** the numbers do not add up to 1, and nobody can say what a share of 0.3 means.

**3. Free energy.** What is the one energy of a whole set of options?

$$
F_i=-\frac1\beta\ln\sum_k e^{-\beta E_{ik}}
$$

It is a soft minimum. With $$K$$ options it lies between the smallest energy minus $$\ln K/\beta$$ and the smallest energy. For A: $$0.25-\ln 1.156=0.105$$.

The options can also be the values of a [latent variable](jepa-energy-and-probability.md) $$z$$. Let $$z$$ be −½ or +½, added to number 2 of the guess, and keep the smaller energy. Then B has the energies 0, 0, 4, 4. Both near targets now fit perfectly, and the far ones still do not. So $$z$$ has named what the guess left open.

**Without a limit on** $$z$$ this gets lost. If $$z$$ may be any pair of numbers, added to both, it closes every gap. All four energies are 0, and the energy knows nothing.

**4. InfoNCE.** Can B find its partner among four? Take minus the logarithm of the right share:

$$
L_i=-\frac1\beta\ln P_{ii}=E_{ii}-F_i
$$

Own energy minus free energy. A pays $$0.25-0.105=0.145$$, B pays 0.711. C and D mirror them, so the mean is **0.428**.

[SimCLR](jepa-push-apart-or-balance.md) uses cosines, and this changes little. For vectors of length 1, $$\lVert a-b\rVert^2=2-2\cos$$. So $$e^{-\beta E}=e^{-2\beta}e^{2\beta\cos}$$, and the constant factor cancels. The temperature is $$\tau=1/(2\beta)$$. But SimCLR has more candidates: it also counts the other balls of the same look.

The slope tells who is pushed. Differentiate $$E_{ii}+\frac1\beta\ln\sum_k e^{-\beta E_{ik}}$$:

$$
\frac{\partial L_i}{\partial E_{ii}}=1-P_{ii},\qquad\frac{\partial L_i}{\partial E_{ik}}=-P_{ik}
$$

For A: +0.135 on its own target, and −0.117, −0.016, −0.002 on the others. The sum is 0. If all points fall together, every share is ¼ and the loss is $$\ln4=1.386$$. With the candidates of SimCLR it would be $$\ln(2N-1)=\ln7=1.946$$.

**Without the others in the sum** only the pull is left, and that is formula 5.

## Three prices for a bad cloud

What if we want no other balls as opponents?

**5. Invariance.** Keep only the pull, the mean of the own energies:

$$
\text{inv}=\frac1N\sum_i\lVert\hat s_i-s_i\rVert^2
$$

Every ball pays $$0.5^2$$, so the value is **0.25**. A constant encoder pays 0. This is [collapse](jepa-collapse.md), and the next terms put a price on it.

**6. Variance.** Does each number still change from ball to ball?

$$
\text{var}=\frac1d\sum_j\max\Big(0,\,1-\sqrt{\text{Var}_j+\epsilon}\Big)
$$

$$\text{Var}_j$$ is the variance of number $$j$$ over the batch, with the divisor $$N-1$$. The tiny $$\epsilon=0.0001$$ protects the root. In look one the spreads are $$\sqrt{4/3}=1.155$$ and $$\sqrt{2/3}=0.816$$. The first is above 1 and free, the second pays 0.184. The average is 0.092. In look two, number 2 has the spread 0.577, and the average is 0.211.

Why [the root](jepa-vicreg.md)? For two points at $$\pm\delta$$ the variance is $$2\delta^2$$, and its slope $$4\delta$$ dies near the collapse. The root has the slope $$\sqrt2$$ down to very small spreads.

**Without this term** the point is free.

**7. Covariance.** Do two numbers tell the same story?

$$
C=\frac1{N-1}\sum_i(s_i-\bar s)(s_i-\bar s)^\top,\qquad\text{cov}=\frac1d\sum_{j\ne k}C_{jk}^2
$$

$$\bar s$$ is the mean, here 0. In look one, $$C_{12}=(1+0+0+1)/3=0.667$$. The entry appears twice, so the price is $$\frac12\cdot2\cdot0.444=0.444$$. In look two the products cancel: 0.

This term completes the one before. If $$C$$ is zero off the diagonal, its diagonal holds the spread along the main directions. Then "spread 1 in each number" means spread in **every** direction.

**Without it** number 2 may copy number 1, and nobody complains.

Together they are VICReg, with the weights 25, 25 and 1 (the paper's letters are $$\lambda,\mu,\nu$$):

$$
L=25\,\text{inv}+25\,(\text{var}+\text{var}')+(\text{cov}+\text{cov}')
$$

The dash marks the other look. By hand: $$6.25+7.58+0.44=$$ **14.27**.

**8. Barlow Twins.** Can one matrix ask for all three? Correlate number $$j$$ of look one with number $$k$$ of look two, for centred columns:

$$
\mathcal C_{jk}=\frac{\sum_i\hat s_{ij}s_{ik}}{\sqrt{\sum_i\hat s_{ij}^2}\sqrt{\sum_i s_{ik}^2}},\qquad L=\sum_j(1-\mathcal C_{jj})^2+0.005\sum_{j\ne k}\mathcal C_{jk}^2
$$

Number 1 agrees with itself: 1. Number 2 gives $$1/(\sqrt2\cdot1)=0.707$$. Off the diagonal stand 0 and 0.707. So $$L=0.293^2+0.005\cdot0.5=$$ **0.088**.

**Without the second sum** copies are free. And one thing is always free here: a correlation does not see the size of the cloud. Shrink all points a thousand times, and the price stays 0.088.

## A loss that would love to collapse

[BYOL](jepa-the-slow-teacher.md) and I-JEPA use the invariance alone, and they live. How?

**9. Stop-gradient and slow copy.** Who may move?

$$
L=\lVert\hat s-\text{sg}(s)\rVert^2,\qquad\bar\theta\leftarrow m\bar\theta+(1-m)\theta
$$

$$\text{sg}$$ keeps the value and blocks the gradient. $$\theta$$ are the trained weights, $$\bar\theta$$ those of the copy that makes the targets, and $$m$$ is just below 1. For ball A, the guess gets the slope $$2\cdot(0,\,0.5)=(0,1)$$, the target gets 0.

**Without the block** the target gets $$(0,-1)$$, and both walk towards each other.

How far behind is the copy? Let the student walk by $$v$$ in each step, and call the distance $$\ell$$. After a step, the distance is $$\ell+v$$, and the copy leaves the share $$m$$ of it. At rest:

$$
\ell=m(\ell+v)\quad\Rightarrow\quad\ell=\frac{m}{1-m}\,v
$$

With $$m=0.996$$ the copy walks **249 steps** behind. So the target of today is made by the student of some time ago, and it moves smoothly.

**10. The model that you can solve.** Does a blocked gradient keep a number alive? We leave the slow copy out, so the target comes from the student's own weights.

Put one more layer behind our batch. It multiplies a number by $$w$$, and a predictor multiplies the result by $$p$$. For each number, only two averages matter: $$a$$, the mean of $$\hat s^2$$, and $$b$$, the mean of $$\hat s\cdot s$$.

| | $$a$$ | $$b$$ |
|---|---|---|
| number 1 | 1 | 1 |
| number 2 | 0.5 | 0.25 |

The loss is half the mean of $$(pw\hat s-\text{sg}(ws))^2$$. Its slopes are $$w^2(ap-b)$$ for $$p$$ and $$pw(ap-b)$$ for $$w$$. Add weight decay $$\eta$$ and go downhill. If $$w$$ and $$p$$ start equal, they stay equal, and one equation is left. The dot means speed:

$$
\dot p=p^2(b-ap)-\eta p
$$

Set it to zero. One rest is $$p=0$$, the collapse. The others solve $$ap^2-bp+\eta=0$$:

$$
p_\pm=\frac{b\pm\sqrt{b^2-4a\eta}}{2a},\qquad\text{alive only if }\eta\le\frac{b^2}{4a}
$$

$$p_+$$ is the healthy rest, and a start below $$p_-$$ dies. The limit for the weight decay is 0.25 for number 1 and only 0.031 for number 2. With $$\eta=0.02$$, number 2 rests at 0.4, if it starts above 0.1. With $$\eta=0.1$$, number 1 rests at 0.887 and number 2 dies from **every** start.

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Speed of p against p, for weight decay 0.1. Number 1 is above zero between 0.11 and 0.89, so it has a healthy rest at 0.89. Number 2 is below zero for every p above 0, so it always shrinks."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="290.0" x2="550" y2="290.0"/><text class="t-tick" x="56.0" y="294.0" text-anchor="end">−0.3</text><line class="grid" x1="64" y1="225.0" x2="550" y2="225.0"/><text class="t-tick" x="56.0" y="229.0" text-anchor="end">−0.2</text><line class="grid" x1="64" y1="160.0" x2="550" y2="160.0"/><text class="t-tick" x="56.0" y="164.0" text-anchor="end">−0.1</text><line class="grid" x1="64" y1="95.0" x2="550" y2="95.0"/><text class="t-tick" x="56.0" y="99.0" text-anchor="end">0</text><line class="grid" x1="64" y1="30.0" x2="550" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">0.1</text><text class="t-tick" x="64.0" y="310.0" text-anchor="middle">0</text><text class="t-tick" x="166.3" y="310.0" text-anchor="middle">0.2</text><text class="t-tick" x="268.6" y="310.0" text-anchor="middle">0.4</text><text class="t-tick" x="370.9" y="310.0" text-anchor="middle">0.6</text><text class="t-tick" x="473.3" y="310.0" text-anchor="middle">0.8</text><line class="axis" x1="64" y1="290" x2="550" y2="290"/><polyline class="l3" points="64.0,95.0 89.6,96.7 115.2,95.7 140.7,92.3 166.3,87.2 191.9,80.8 217.5,73.6 243.1,66.0 268.6,58.6 294.2,51.8 319.8,46.2 345.4,42.3 370.9,40.4 396.5,41.1 422.1,44.9 447.7,52.4 473.3,63.8 498.8,79.8 524.4,100.9 550.0,127.4"/><g class="mark"><title>number 1, 0.0: 0</title><circle class="s3 ring" cx="64.0" cy="95.0" r="5"/></g><g class="mark"><title>number 1, 0.05: −0</title><circle class="s3 ring" cx="89.6" cy="96.7" r="5"/></g><g class="mark"><title>number 1, 0.1: −0</title><circle class="s3 ring" cx="115.2" cy="95.7" r="5"/></g><g class="mark"><title>number 1, 0.15: 0</title><circle class="s3 ring" cx="140.7" cy="92.3" r="5"/></g><g class="mark"><title>number 1, 0.2: 0.01</title><circle class="s3 ring" cx="166.3" cy="87.2" r="5"/></g><g class="mark"><title>number 1, 0.25: 0.02</title><circle class="s3 ring" cx="191.9" cy="80.8" r="5"/></g><g class="mark"><title>number 1, 0.3: 0.03</title><circle class="s3 ring" cx="217.5" cy="73.6" r="5"/></g><g class="mark"><title>number 1, 0.35: 0.04</title><circle class="s3 ring" cx="243.1" cy="66.0" r="5"/></g><g class="mark"><title>number 1, 0.4: 0.06</title><circle class="s3 ring" cx="268.6" cy="58.6" r="5"/></g><g class="mark"><title>number 1, 0.45: 0.07</title><circle class="s3 ring" cx="294.2" cy="51.8" r="5"/></g><g class="mark"><title>number 1, 0.5: 0.07</title><circle class="s3 ring" cx="319.8" cy="46.2" r="5"/></g><g class="mark"><title>number 1, 0.55: 0.08</title><circle class="s3 ring" cx="345.4" cy="42.3" r="5"/></g><g class="mark"><title>number 1, 0.6: 0.08</title><circle class="s3 ring" cx="370.9" cy="40.4" r="5"/></g><g class="mark"><title>number 1, 0.65: 0.08</title><circle class="s3 ring" cx="396.5" cy="41.1" r="5"/></g><g class="mark"><title>number 1, 0.7: 0.08</title><circle class="s3 ring" cx="422.1" cy="44.9" r="5"/></g><g class="mark"><title>number 1, 0.75: 0.07</title><circle class="s3 ring" cx="447.7" cy="52.4" r="5"/></g><g class="mark"><title>number 1, 0.8: 0.05</title><circle class="s3 ring" cx="473.3" cy="63.8" r="5"/></g><g class="mark"><title>number 1, 0.85: 0.02</title><circle class="s3 ring" cx="498.8" cy="79.8" r="5"/></g><g class="mark"><title>number 1, 0.9: −0.01</title><circle class="s3 ring" cx="524.4" cy="100.9" r="5"/></g><g class="mark"><title>number 1, 0.95: −0.05</title><circle class="s3 ring" cx="550.0" cy="127.4" r="5"/></g><polyline class="l2" points="64.0,95.0 89.6,97.9 115.2,100.2 140.7,102.2 166.3,104.1 191.9,106.2 217.5,108.7 243.1,111.8 268.6,115.8 294.2,120.9 319.8,127.5 345.4,135.7 370.9,145.7 396.5,157.9 422.1,172.4 447.7,189.4 473.3,209.4 498.8,232.4 524.4,258.8 550.0,288.8"/><g class="mark"><title>number 2, 0.0: 0</title><circle class="s2 ring" cx="64.0" cy="95.0" r="5"/></g><g class="mark"><title>number 2, 0.05: −0</title><circle class="s2 ring" cx="89.6" cy="97.9" r="5"/></g><g class="mark"><title>number 2, 0.1: −0.01</title><circle class="s2 ring" cx="115.2" cy="100.2" r="5"/></g><g class="mark"><title>number 2, 0.15: −0.01</title><circle class="s2 ring" cx="140.7" cy="102.2" r="5"/></g><g class="mark"><title>number 2, 0.2: −0.01</title><circle class="s2 ring" cx="166.3" cy="104.1" r="5"/></g><g class="mark"><title>number 2, 0.25: −0.02</title><circle class="s2 ring" cx="191.9" cy="106.2" r="5"/></g><g class="mark"><title>number 2, 0.3: −0.02</title><circle class="s2 ring" cx="217.5" cy="108.7" r="5"/></g><g class="mark"><title>number 2, 0.35: −0.03</title><circle class="s2 ring" cx="243.1" cy="111.8" r="5"/></g><g class="mark"><title>number 2, 0.4: −0.03</title><circle class="s2 ring" cx="268.6" cy="115.8" r="5"/></g><g class="mark"><title>number 2, 0.45: −0.04</title><circle class="s2 ring" cx="294.2" cy="120.9" r="5"/></g><g class="mark"><title>number 2, 0.5: −0.05</title><circle class="s2 ring" cx="319.8" cy="127.5" r="5"/></g><g class="mark"><title>number 2, 0.55: −0.06</title><circle class="s2 ring" cx="345.4" cy="135.7" r="5"/></g><g class="mark"><title>number 2, 0.6: −0.08</title><circle class="s2 ring" cx="370.9" cy="145.7" r="5"/></g><g class="mark"><title>number 2, 0.65: −0.1</title><circle class="s2 ring" cx="396.5" cy="157.9" r="5"/></g><g class="mark"><title>number 2, 0.7: −0.12</title><circle class="s2 ring" cx="422.1" cy="172.4" r="5"/></g><g class="mark"><title>number 2, 0.75: −0.15</title><circle class="s2 ring" cx="447.7" cy="189.4" r="5"/></g><g class="mark"><title>number 2, 0.8: −0.18</title><circle class="s2 ring" cx="473.3" cy="209.4" r="5"/></g><g class="mark"><title>number 2, 0.85: −0.21</title><circle class="s2 ring" cx="498.8" cy="232.4" r="5"/></g><g class="mark"><title>number 2, 0.9: −0.25</title><circle class="s2 ring" cx="524.4" cy="258.8" r="5"/></g><g class="mark"><title>number 2, 0.95: −0.3</title><circle class="s2 ring" cx="550.0" cy="288.8" r="5"/></g><line class="grid" x1="556.0" y1="127.4" x2="566.0" y2="127.4"/><rect class="s3" x="570.0" y="122.4" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="131.4" text-anchor="start">number 1: −0.05</text><line class="grid" x1="556.0" y1="288.8" x2="566.0" y2="288.8"/><rect class="s2" x="570.0" y="283.8" width="10" height="10" rx="2"/><text class="t-note" x="586.0" y="292.8" text-anchor="start">number 2: −0.3</text><text class="t-tick" x="307.0" y="330.0" text-anchor="middle">p, the size of the predictor (and of the layer)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">speed of p</text></svg><figcaption>The speed of p for both numbers, with weight decay 0.1. Above the zero line a number grows, below it shrinks. Number 2 never gets above it.</figcaption></figure>

That is dimensional collapse, calculated: the clean number stays, the dusty one goes. [Page 10](jepa-the-slow-teacher.md) has the same model with $$b=1$$ and $$a=1+\sigma^2$$.

**Without the predictor** we have $$p=1$$. Then, with no weight decay, the speed of $$w$$ is $$(b-a)w$$. Dust makes $$b$$ smaller than $$a$$, so a dusty number shrinks for ever.

The model is linear. That it also explains I-JEPA is a hypothesis.

## Which cloud should it be?

**11. Round, for an unknown task.** A linear probe with weight decay $$\gamma$$ learns only a part of a true weight. Without weight decay, noisy labels shake its weights:

$$
\text{learned}=\frac{\mu_j}{\mu_j+\gamma},\qquad\text{shaking}\propto\sum_j\frac1{\mu_j}
$$

$$\mu_j$$ is the sum of the squares along main direction $$j$$ of the cloud. For look one the table of sums is $$\begin{pmatrix}4&2\\2&2\end{pmatrix}$$, with the eigenvalues $$3\pm\sqrt5$$, or 5.24 and 0.76. With $$\gamma=1$$ the probe learns 84% of a task along the long direction and **43%** along the thin one. A round cloud with the same total, 3 and 3, gives 75% for both. The shaking is 1.5 against 0.67.

Probes that average neighbours add one more sum. For straight tasks and tiny neighbourhoods, their squared bias grows with $$J=\int p\,\lVert\nabla\log p\rVert^2$$, where $$p$$ is now the density of the cloud, and not the predictor. With the covariance matrix $$\Sigma$$:

$$
J\;\ge\;\text{tr}(\Sigma^{-1})\;\ge\;\frac{d^2}{\text{tr}\,\Sigma}
$$

Here tr adds up the diagonal. The first sign is "equal" only for a Gaussian, the second only for a round cloud. For our covariance (the table divided by 4) the two bounds are 6 and 2.67. It is the shaking again, times $$N$$.

Read the claim with [its limits](jepa-why-a-gaussian.md). Round is the safe bet for the **worst** task that nobody has told you. It is not best for each task, and it says nothing about what the cloud contains.

**12. The average arrow.** How do you test a shape without a histogram? Look at the [shadow](jepa-sigreg.md) of the cloud on one direction. Each shadow $$x_n$$ becomes an arrow, turned by the angle $$tx_n$$. Average them:

$$
\varphi(t)=\frac1N\sum_n e^{itx_n},\qquad\text{bell curve: }e^{-t^2/2}
$$

The shadow on axis 1 is 1, 1, −1, −1. Up and down cancel, so $$\varphi(t)=\cos t$$: 0.540 at $$t=1$$ and −0.416 at $$t=2$$. The bell has 0.607 and 0.135. On axis 2 the shadow is 1, 0, 0, −1, with $$\varphi=(1+\cos t)/2$$: 0.770 and 0.292.

**Without many directions** a cloud can hide. All shadows together fix its shape, two of them do not.

**13. SIGReg.** Square the gap, weigh it, add it up over $$t$$, and average over random directions:

$$
T=N\int\big|\varphi(t)-e^{-t^2/2}\big|^2e^{-t^2/2}\,dt
$$

Axis 1, with $$t=0,1,2,3$$:

| $$t$$ | $$\varphi$$ | bell | gap² × window |
|---|---|---|---|
| 0 | 1 | 1 | 0 |
| 1 | 0.540 | 0.607 | 0.0027 |
| 2 | −0.416 | 0.135 | 0.0412 |
| 3 | −0.990 | 0.011 | 0.0111 |

Count the last row half: 0.0494. Negative $$t$$ doubles it, and $$N=4$$ gives **0.40**. Axis 2 gives 0.16, and the collapsed batch 1.60. Over all directions, with 17 values of $$t$$, our two looks score 0.38 and 0.26. 

Fair samples of a Gaussian score 1.06 on average, but with four points they scatter widely: one shadow in five scores above 1.6. So even the collapse would not stand out. Four points are too few to accuse anybody.

At the collapse every arrow is 1, and the integral can be solved:

$$
T=N\int(1-e^{-t^2/2})^2e^{-t^2/2}\,dt=N\sqrt{2\pi}\Big(1-\frac2{\sqrt2}+\frac1{\sqrt3}\Big)=0.409\,N
$$

Our 17 values of $$t$$ stop at 3 and give $$0.402\,N$$. The losses below use this version. Close to the collapse, for half of the points at $$+\delta$$ and half at $$-\delta$$, $$\cos t\delta\approx1-t^2\delta^2/2$$ gives

$$
T\approx N\,(0.409-1.62\,\delta^2)
$$

The height is there, but the slope $$3.24\,N\delta$$ fades with $$\delta$$. This is the weak push near the collapse, which the hinge of formula 6 does not have.

## The full losses

**14. LeJEPA.** Agreement and shape, with one weight $$\lambda$$:

$$
\mathcal L=(1-\lambda)\frac1{Vd}\sum_v\lVert\mu-s_v\rVert^2+\lambda\,\frac1V\sum_v\text{SIGReg}(S_v)
$$

Here $$\mu$$ is the centre of the $$V$$ views of one ball, $$s_v$$ one view, $$S_v$$ the whole batch of it. With two looks, each view is half the gap away: $$0.25/4=0.0625$$, divided by $$d$$ gives 0.031. With $$\lambda=0.05$$: $$0.95\cdot0.031+0.05\cdot0.321=$$ **0.046**. The collapse costs 0.080. With 256 balls it would cost 5.15, because the test grows with $$N$$ and the agreement does not.

**Without the second term** we are back at formula 5. **With a small batch** the term is weak. In the scene below, four balls do not defend the dusty number, and 256 do.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g9_losses"></div><figcaption>Give each number of the batch a knob that makes it larger or smaller. Every loss is then a landscape over two knobs. Watch which number each loss switches off.</figcaption></figure>

**15. I-JEPA.** Let the four balls be four hidden patches of one block. The [paper](jepa-i-jepa.md) adds up the squared distances in a block $$B_i$$ and averages over $$M$$ blocks:

$$
\mathcal L=\frac1M\sum_{i=1}^M\sum_{j\in B_i}\lVert\hat s_j-s_j\rVert^2
$$

With one block: $$4\cdot0.25=$$ **1**. The released code first scales each target to mean 0 and spread 1, so that the size of the targets does not matter. Then it takes the smooth L1 cost, $$e^2/2$$ below an error of 1 and $$|e|-\frac12$$ above. The targets of A and B become $$(1,-1)$$, those of C and D $$(-1,1)$$. The errors in number 2 are 2, 1, 1, 2 and cost 1.5, 0.5, 0.5, 1.5. Over all eight numbers the mean is **0.5**.

**What is left out here** is a price for the collapse. What protects I-JEPA is the way it is trained: a predictor and formula 9. Formula 10 is a simple model of why this can work.

## Who notices the collapse?

Put all points on zero, and read the prices again.

| Loss | Our batch | Collapsed | What holds the cloud open |
|---|---|---|---|
| agreement | 0.25 | **0** | nothing |
| InfoNCE | 0.428 | 1.386 | the other balls |
| VICReg | 14.27 | 49.5 | spread and covariance |
| Barlow Twins | 0.088 | 2 | a constant has no correlation |
| LeJEPA | 0.046 | 0.080 | the shape test |
| I-JEPA (paper) | 1 | **0** | only the way it is trained |

Compare along a row, never down a column. (For Barlow Twins we count a constant as correlation 0, as the released code does.)

## Try it

Cover the answers.

1. Move the guess of B to $$(1,-0.5)$$. What does InfoNCE charge B now?
2. How far behind is a copy with $$m=0.99$$?
3. A number has $$a=b=0.1$$: no dust, but small. How much weight decay does it survive?

<details><summary>Answers</summary>

1. The energies are 1, 0, 5, 4. The right share is $$1/(1+e^{-1}+e^{-5}+e^{-4})=0.718$$, so B pays 0.331 and not 0.711.
2. $$0.99/0.01=99$$ steps.
3. $$b^2/(4a)=0.025$$. So a small number dies like a dusty one. This is one reason to normalise the embeddings.

</details>

## Summary

- Energy, share, free energy, InfoNCE: one chain. InfoNCE is the own energy minus the free energy of all candidates.
- Agreement alone costs 0 at the collapse. Variance forbids the point, covariance forbids the copies.
- With a predictor and a stop-gradient, a number can live only if $$\eta\le b^2/(4a)$$, and only from a start above $$p_-$$. In our batch the dusty number dies first.
- A round cloud is the safe bet for an unknown linear task. The Gaussian needs the neighbour probe and its assumptions.
- SIGReg costs $$0.409\,N$$ at the collapse, and its push fades there.
- LeJEPA has the protection in its loss. I-JEPA has it in its training.

Now the model gets hands: [the maths of acting](jepa-the-maths-of-acting.md) uses one cart on a rail.

## References

- A. Dawid, Y. LeCun (2023), [Introduction to Latent Variable Energy-Based Models](https://arxiv.org/abs/2306.02572): formulas 1 to 3.
- T. Chen et al. (2020), [SimCLR](https://arxiv.org/abs/2002.05709): formula 4.
- A. Bardes, J. Ponce, Y. LeCun (2021), [VICReg](https://arxiv.org/abs/2105.04906): 5 to 7.
- J. Zbontar et al. (2021), [Barlow Twins](https://arxiv.org/abs/2103.03230): 8.
- Y. Tian, X. Chen, S. Ganguli (2021), [Self-Supervised Learning Dynamics without Contrastive Pairs](https://arxiv.org/abs/2102.06810): 10.
- R. Balestriero, Y. LeCun (2025), [LeJEPA](https://arxiv.org/abs/2511.08544): 11 to 14.
- M. Assran et al. (2023), [I-JEPA](https://arxiv.org/abs/2301.08243): 15.
- Our script: `code/jepa/g9_learning.py`.

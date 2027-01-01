---
title: "Every Equation of Attention, 1: One Look Back, Position and Storage"
description: "The main equations of the first three stages in reading order: what each one is for, and the page that works it out by hand."
date: 2027-01-01
updated: 2027-01-01
tags: [attention, maths, reference]
series: "Attention, From the Ground Up"
series_part: 34
motif: grid
accent: "#f2c14e"
---

The section has 124 main equations, and they stand on two pages in the order of the parts. This page goes from the first dot product to the smaller caches. If a symbol is new, follow the link in the name: that page explains every symbol and works the equation out with small numbers.

<figure class="fig sketch mm"><svg viewBox="0 0 600 976" role="group" aria-label="Mind map: From a score to a cache"><path class="sk-f0" d="M264 435.5L336 435.5Q352 435.5 352 451.5L352 524.5Q352 540.5 336 540.5L264 540.5Q248 540.5 248 524.5L248 451.5Q248 435.5 264 435.5Z"/><path class="sk-l0" d="M264.3 433.6 C280.5 433.6, 294.3 434.7, 337 434.9 M263.6 434.4 C279.2 434.7, 293.2 436, 337.1 435.8 M336 435.5 C347.4 436.8, 350.6 441.8, 352.7 449.8 M335.3 433.3 C346 435.5, 352 442.8, 353 449.5 M351.2 451.6 C353.9 470.3, 354.3 490.2, 354.1 526.3 M352.2 451.5 C350.9 472.8, 352.2 495.8, 351.4 524.7 M352 524.5 C352.7 533, 344.7 540.2, 336.2 538.9 M351.6 526.2 C354.1 533, 345 540.4, 334.7 540 M335.2 541.7 C318.4 539.5, 298.6 540.5, 266.1 538.9 M336.4 541.3 C318.3 541.9, 298.8 540.5, 264.5 539.6 M264 540.5 C252.6 541.1, 249.7 537, 249.7 525.7 M266.2 539.6 C253.9 538.2, 248.1 533.8, 247 522.6 M248.7 522.8 C250 503, 250.8 486.8, 248.6 450 M247.3 524.4 C247.7 502.5, 247.2 483.2, 247.6 451.5 M248 451.5 C249.3 440.4, 252.9 433.6, 264.4 434.4 M249.6 453.4 C247.8 441.1, 254.1 437.8, 261.7 435.2 M264 435.5 C264 435.5, 264 435.5, 264 435.5 M264 435.5 C264 435.5, 264 435.5, 264 435.5"/><text class="sk-t sk-b" x="300" y="469.7" font-size="19.5" text-anchor="middle">From a</text><text class="sk-t sk-b" x="300" y="494.6" font-size="19.5" text-anchor="middle">score to</text><text class="sk-t sk-b" x="300" y="519.6" font-size="19.5" text-anchor="middle">a cache</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="314.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 468.0C242 468.0 242 41.0 236 41.0"/><path class="sk-l2" d="M248 469.6C242 469.6 242 42.6 236 42.6"/><path class="sk-f2" d="M11 8L223 8Q233 8 233 18L233 64Q233 74 223 74L11 74Q1 74 1 64L1 18Q1 8 11 8Z"/><path class="sk-l2" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.7 34.1, 234.3 46.6, 232.6 66 M232.3 18.1 C231.9 30.8, 233.2 41.9, 233.4 64.9 M233 64 C231.6 70.3, 228.7 73.9, 221.7 76.2 M234.3 64.6 C231.9 69.3, 227.2 75, 220.7 71.7 M223.1 73.6 C146.5 76.1, 66.8 74.6, 12.9 75.1 M222.1 74.9 C172 73.2, 120 73.6, 11.9 73.8 M11 74 C5.9 75.8, 3 70.2, -0.7 62.6 M12.5 72.3 C4.8 76.1, 0 71.8, 3.3 65.2 M0.6 65.7 C3.1 47, 2.7 35.4, 1.4 19.3 M0.5 62.9 C0.3 46.2, 0.8 30.2, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">What is one look</text><text class="sk-t sk-b" x="117" y="60.1" font-size="19.5" text-anchor="middle">back?</text><g class="mm-n"><path class="sk-l2" d="M7.8 79.6 C7.4 123.4, 9.4 170.2, 6.7 309.1 M6.8 77.2 C5.3 162.8, 4.6 249.5, 7.3 307.1"/><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">score: q · k ÷ √d</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">share: softmax, adds</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">up to 1</text><text class="sk-t" x="20" y="196" font-size="19.5" text-anchor="start">mix: add the values,</text><text class="sk-t" x="20" y="221" font-size="19.5" text-anchor="start">each times its share</text><text class="sk-t" x="20" y="255" font-size="19.5" text-anchor="start">mask: a score of</text><text class="sk-t" x="20" y="280" font-size="19.5" text-anchor="start">minus infinity gives</text><text class="sk-t" x="20" y="305" font-size="19.5" text-anchor="start">share 0</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="348.0" width="234" height="314.0" rx="10"/><path class="sk-l4 sk-thick" d="M248 488.0C242 488.0 242 368.5 236 368.5"/><path class="sk-l4" d="M248 489.6C242 489.6 242 370.1 236 370.1"/><path class="sk-f4" d="M11 348L223 348Q233 348 233 358L233 379Q233 389 223 389L11 389Q1 389 1 379L1 358Q1 348 11 348Z"/><path class="sk-l4" d="M10.7 348.7 C54.5 347, 94.8 348.8, 223.8 347.5 M11.2 348.4 C94.1 347.6, 178 348.5, 223.8 348.8 M223 348 C229.8 350, 233.3 353.4, 234.3 357.7 M222 348.1 C229.9 345.9, 235.1 353.1, 234.6 358.7 M233.6 356.7 C233.8 365, 231.4 374.4, 233.8 381 M232 358.5 C233.5 366.1, 232.9 374.6, 232.9 377.9 M233 379 C231.3 386.5, 227.8 388.8, 221.9 390.6 M234 379.8 C231.6 387.6, 231.5 388.2, 225.1 390.3 M224.3 390.1 C177.5 390.1, 132.9 390.9, 12.9 387.1 M223 389.9 C157.7 388.2, 91.6 388.9, 10.2 389.1 M11 389 C2.6 387, 3 386.3, 1.4 381 M10.4 387.4 C5.7 389.5, 1.8 386.4, 1.1 380.5 M2.9 378.7 C-0.9 372.7, 1.1 369.5, 2.2 355.9 M1.9 379.2 C1.5 370.8, 1.8 362.7, 0.5 358.1 M1 358 C2.5 349.7, 2.5 347.8, 11.4 349.8 M2.7 358.2 C2.2 353.3, 6.8 349.1, 9.4 350.2 M11 348 C11 348, 11 348, 11 348 M11 348 C11 348, 11 348, 11 348"/><text class="sk-t sk-b" x="117" y="375.1" font-size="19.5" text-anchor="middle">Why many heads?</text><g class="mm-n"><path class="sk-l4" d="M5.7 392.7 C7.8 445.5, 9.3 495.6, 5.3 649.7 M7.5 392.7 C8.4 446.7, 8.8 501.4, 6.3 648.5"/><text class="sk-t" x="20" y="418" font-size="19.5" text-anchor="start">each head has its own</text><text class="sk-t" x="20" y="443" font-size="19.5" text-anchor="start">three matrices</text><text class="sk-t" x="20" y="477" font-size="19.5" text-anchor="start">the output matrix</text><text class="sk-t" x="20" y="502" font-size="19.5" text-anchor="start">adds up their pieces</text><text class="sk-t" x="20" y="536" font-size="19.5" text-anchor="start">each can look for</text><text class="sk-t" x="20" y="561" font-size="19.5" text-anchor="start">something else</text><text class="sk-t" x="20" y="595" font-size="19.5" text-anchor="start">4 × width² weights</text><text class="sk-t" x="20" y="620" font-size="19.5" text-anchor="start">when the heads split</text><text class="sk-t" x="20" y="645" font-size="19.5" text-anchor="start">the width</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="688.0" width="234" height="280.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 508.0C242 508.0 242 708.5 236 708.5"/><path class="sk-lbad" d="M248 509.6C242 509.6 242 710.1 236 710.1"/><path class="sk-fbad" d="M11 688L223 688Q233 688 233 698L233 719Q233 729 223 729L11 729Q1 729 1 719L1 698Q1 688 11 688Z"/><path class="sk-lbad" d="M12.4 686.6 C53.9 688.2, 97.6 688.4, 222.3 688.3 M11.8 688.9 C61.6 687.1, 111.5 686.8, 222.6 688.3 M223 688 C230.8 689, 233.8 691.4, 235 700 M224.7 687.7 C227.7 689.3, 231.6 690.1, 235.5 697.1 M234.2 697.8 C233.4 703.8, 232.5 709.1, 234.9 720.9 M234 698.8 C233.2 704, 233 710.1, 232.3 718.2 M233 719 C230.9 727.7, 231.3 728.8, 222.2 729.9 M233.7 720 C231.3 725.8, 230.8 731.4, 224.4 729 M221.6 727.8 C166.1 732.9, 114.2 732.2, 12.9 728 M223.8 729.8 C141.5 730, 61.4 729.2, 10.4 729.3 M11 729 C3.7 727.5, 2.9 727.4, -1 719.9 M12.7 727.6 C6.6 727.9, -1.3 726, -1.2 720.8 M0.9 721 C0 710.8, 0 703.6, 3 696.9 M1.2 718.2 C0.3 715.3, 0.5 710, 1.8 697.7 M1 698 C-1 690.8, 4.6 689.2, 10.5 689.2 M-0.9 696.8 C1.9 691, 3.4 689.3, 11.3 685.7 M11 688 C11 688, 11 688, 11 688 M11 688 C11 688, 11 688, 11 688"/><text class="sk-t sk-b" x="117" y="715.1" font-size="19.5" text-anchor="middle">What does it cost?</text><g class="mm-n"><path class="sk-lbad" d="M7.3 734.5 C2.8 777.2, 3.9 822.6, 7.5 952.8 M6.3 733.2 C7.9 790.4, 7.7 846.2, 7 954"/><text class="sk-t" x="20" y="758" font-size="19.5" text-anchor="start">work on the full grid:</text><text class="sk-t" x="20" y="783" font-size="19.5" text-anchor="start">2n² × width + 4n ×</text><text class="sk-t" x="20" y="808" font-size="19.5" text-anchor="start">width²</text><text class="sk-t" x="20" y="842" font-size="19.5" text-anchor="start">store: 2 × L × h ×</text><text class="sk-t" x="20" y="867" font-size="19.5" text-anchor="start">head size × b for each</text><text class="sk-t" x="20" y="892" font-size="19.5" text-anchor="start">token</text><text class="sk-t" x="20" y="926" font-size="19.5" text-anchor="start">softmax in blocks</text><text class="sk-t" x="20" y="951" font-size="19.5" text-anchor="start">never keeps the grid</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="27.0" width="234" height="280.0" rx="10"/><path class="sk-l1 sk-thick" d="M352 468.0C358 468.0 358 60.0 364 60.0"/><path class="sk-l1" d="M352 469.6C358 469.6 358 61.6 364 61.6"/><path class="sk-f1" d="M377 27L589 27Q599 27 599 37L599 83Q599 93 589 93L377 93Q367 93 367 83L367 37Q367 27 377 27Z"/><path class="sk-l1" d="M376.2 27.5 C419.3 24.6, 462.5 26.9, 590.6 28.1 M376.6 26.5 C435.6 28.5, 493.8 27.2, 589.4 26.8 M589 27 C597.8 27, 600.4 28.4, 597.4 37 M589 26.2 C596.6 26.7, 599.2 31.1, 597.3 34.6 M600.8 38 C599.5 48.6, 600 61.3, 597.7 84.9 M599.8 36 C598.5 54.6, 598.7 72.2, 600 82.4 M599 83 C600.9 88.4, 596.4 92.8, 588.4 93.3 M599.5 84.2 C596.9 87.9, 596.1 93.5, 589.7 91.6 M588.7 93.3 C524.6 91, 457.6 92.6, 378.9 92.8 M588.7 93.8 C535.6 94, 483.8 93.5, 376.7 93.5 M377 93 C370.8 92, 368.8 88.1, 367 82.9 M376.6 91.7 C368.4 95.4, 366.5 89.5, 367.7 85.2 M364.9 83 C366.1 69.6, 368.5 55, 365.3 36.9 M366.4 83.5 C366.6 71.6, 366.6 61.4, 366.9 36.2 M367 37 C365.8 31, 368.2 25.2, 375.6 27.6 M366 38.7 C367.7 32.7, 371.1 28.6, 379.2 25.2 M377 27 C377 27, 377 27, 377 27 M377 27 C377 27, 377 27, 377 27"/><text class="sk-t sk-b" x="483" y="54.1" font-size="19.5" text-anchor="middle">How does order</text><text class="sk-t sk-b" x="483" y="79.1" font-size="19.5" text-anchor="middle">come in?</text><g class="mm-n"><path class="sk-l1" d="M370.8 96.4 C373.1 134.3, 369.4 177.4, 371.8 292.4 M372.9 97.8 C371.6 156, 372.7 214.6, 374 292.5"/><text class="sk-t" x="386" y="122" font-size="19.5" text-anchor="start">waves: add a pattern</text><text class="sk-t" x="386" y="147" font-size="19.5" text-anchor="start">for each place</text><text class="sk-t" x="386" y="181" font-size="19.5" text-anchor="start">ALiBi: subtract a bit</text><text class="sk-t" x="386" y="206" font-size="19.5" text-anchor="start">for each step back</text><text class="sk-t" x="386" y="240" font-size="19.5" text-anchor="start">RoPE: turn q and k,</text><text class="sk-t" x="386" y="265" font-size="19.5" text-anchor="start">only the distance</text><text class="sk-t" x="386" y="290" font-size="19.5" text-anchor="start">counts</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="373.0" width="234" height="255.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 488.0C358 488.0 358 406.0 364 406.0"/><path class="sk-l0" d="M352 489.6C358 489.6 358 407.6 364 407.6"/><path class="sk-f0" d="M377 373L589 373Q599 373 599 383L599 429Q599 439 589 439L377 439Q367 439 367 429L367 383Q367 373 377 373Z"/><path class="sk-l0" d="M377.8 371.5 C418.6 376.8, 461.4 373.5, 589.1 374.8 M377.3 373 C445.5 372, 512.1 371.5, 588.3 372.3 M589 373 C594.4 372, 600.9 376.9, 598.2 381 M587.3 371.7 C594.4 371.1, 600.8 374.1, 598.2 384.1 M597 385.2 C599.9 399.2, 597.4 413.5, 598.8 430.8 M599.6 382.3 C599.8 396.1, 600.3 409, 599.5 428.7 M599 429 C600.5 435.6, 595.5 438.7, 588.7 438.7 M599.2 430.4 C596.6 437.2, 595.4 437.6, 589.1 441.2 M589.8 440.8 C513.2 435.9, 438.9 436, 378.9 439.7 M589.6 439.8 C521.4 439.9, 453.6 439.8, 376.9 439.7 M377 439 C371.8 438.5, 368.8 435.2, 369.1 427.9 M379 437.9 C369.2 439.8, 368.4 435.1, 365.4 431.5 M367.3 427 C367.4 419.9, 367.8 407.3, 366.1 383.9 M367.8 428.5 C367.9 417.4, 367.7 405.3, 366.1 383.9 M367 383 C366.6 378.1, 370.2 372.7, 379.1 373 M366.8 383.3 C367.4 376.3, 372.8 374.8, 376 371.7 M377 373 C377 373, 377 373, 377 373 M377 373 C377 373, 377 373, 377 373"/><text class="sk-t sk-b" x="483" y="400.1" font-size="19.5" text-anchor="middle">How to read longer</text><text class="sk-t sk-b" x="483" y="425.1" font-size="19.5" text-anchor="middle">texts?</text><g class="mm-n"><path class="sk-l0" d="M372.7 444.6 C373.3 477.9, 373.5 509.6, 374.4 614.3 M373.7 442.2 C371.6 501.4, 371.9 560.8, 372.7 612.9"/><text class="sk-t" x="386" y="468" font-size="19.5" text-anchor="start">interpolation: slow</text><text class="sk-t" x="386" y="493" font-size="19.5" text-anchor="start">every pair by s</text><text class="sk-t" x="386" y="527" font-size="19.5" text-anchor="start">NTK: slow the slowest</text><text class="sk-t" x="386" y="552" font-size="19.5" text-anchor="start">pairs most</text><text class="sk-t" x="386" y="586" font-size="19.5" text-anchor="start">YaRN: decide by the</text><text class="sk-t" x="386" y="611" font-size="19.5" text-anchor="start">turns seen in training</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="694.0" width="234" height="255.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 508.0C358 508.0 358 714.5 364 714.5"/><path class="sk-l3" d="M352 509.6C358 509.6 358 716.1 364 716.1"/><path class="sk-f3" d="M377 694L589 694Q599 694 599 704L599 725Q599 735 589 735L377 735Q367 735 367 725L367 704Q367 694 377 694Z"/><path class="sk-l3" d="M375.6 694.4 C418 695.1, 460.4 694, 587.6 692.7 M377.9 694.5 C453.4 695.5, 530.4 695.8, 589.1 694.8 M589 694 C595.4 691.9, 597.1 695.9, 598.9 704.3 M590 692.3 C597.2 695.6, 597.4 697.2, 599.1 703.5 M597.6 702.9 C600.1 710.3, 599.1 711.9, 600 726.8 M599.4 703.7 C598.8 711.9, 599.7 721.6, 599 724.9 M599 725 C600.1 732.7, 594.6 734.7, 588.9 734 M598.9 726.6 C601.4 731.4, 594.7 736.8, 588.4 735.9 M587.1 734.5 C548 734.7, 504.9 733.3, 378.9 736.6 M588.5 735.8 C507.1 735.8, 425.2 736.1, 377.2 736 M377 735 C368.5 735, 368.7 732.3, 366.7 722.9 M376.9 734 C370.1 734.3, 365.2 730.7, 368.2 722.8 M365.3 725.3 C367.6 719.8, 366 708.7, 366.8 705.9 M367 725.8 C366.7 720, 366.3 712.7, 367.4 704.5 M367 704 C367.5 695.8, 372.3 695.1, 378.3 693.4 M367.7 702.9 C367.1 694.9, 369.4 696, 377.9 693.2 M377 694 C377 694, 377 694, 377 694 M377 694 C377 694, 377 694, 377 694"/><text class="sk-t sk-b" x="483" y="721.1" font-size="19.5" text-anchor="middle">How to store less?</text><g class="mm-n"><path class="sk-l3" d="M374.6 738.3 C373.4 777, 373.1 816.2, 372.7 936.2 M372.3 738.7 C376.3 813.9, 375.9 889, 373.6 935.6"/><text class="sk-t" x="386" y="764" font-size="19.5" text-anchor="start">MQA: one pair, GQA:</text><text class="sk-t" x="386" y="789" font-size="19.5" text-anchor="start">one for each group</text><text class="sk-t" x="386" y="823" font-size="19.5" text-anchor="start">MLA: a note and a</text><text class="sk-t" x="386" y="848" font-size="19.5" text-anchor="start">position key</text><text class="sk-t" x="386" y="882" font-size="19.5" text-anchor="start">fewer layers, bits or</text><text class="sk-t" x="386" y="907" font-size="19.5" text-anchor="start">tokens: savings</text><text class="sk-t" x="386" y="932" font-size="19.5" text-anchor="start">multiply</text></g></g></svg><figcaption>One look back is score, share and mix; the rest of this page adds the order of the words and makes the store smaller.</figcaption></figure>

## The idea

**[Query, key and value](attention-1-self-attention.md#one-word-asks-the-others-answer).** Turns the vector of one word into a question, a label and a content.

$$
q = x\,W_q \qquad k = x\,W_k \qquad v = x\,W_v
$$

**[Dot product](attention-1-self-attention.md#score-multiply-and-add).** Scores how well a question matches a label.

$$
q \cdot k = q_1 k_1 + q_2 k_2 + \dots + q_d k_d
$$

**[Scaled score](attention-1-self-attention.md#shrink-divide-by-d).** Keeps the typical size of a score the same for short and long vectors.

$$
s_j = \frac{q \cdot k_j}{\sqrt{d}}
$$

**[Softmax](attention-1-self-attention.md#share-softmax).** Turns any scores into shares that are positive and add up to 1.

$$
a_j = \frac{e^{s_j}}{e^{s_1} + e^{s_2} + \dots + e^{s_n}}
$$

**[The answer of one word](attention-1-self-attention.md#mix-add-up-the-values).** Adds up the contents of all words, each by its share.

$$
z = \sum_{j=1}^{n} a_j\, v_j
$$

**[Softmax with a mask](attention-all-words-at-once.md#hiding-a-word-with-minus-infinity).** Gives a hidden word a share of exactly zero, and the others still add up to 1.

$$
a_j = \frac{e^{s_j + m_j}}{\sum_{k=1}^{n} e^{s_k + m_k}}, \qquad m_j \in \{0, -\infty\}
$$

**[Scaled dot-product attention](attention-all-words-at-once.md#the-equation-for-the-whole-text).** One step of attention for all words of a text together, with a mask.

$$
\text{Attention}(Q, K, V) = \operatorname{softmax}\!\left(\frac{QK^\top}{\sqrt{d}} + M\right) V
$$

**[Next-word loss](attention-all-words-at-once.md#one-pass-many-lessons).** Trains a model on every place of a text in one pass.

$$
\mathcal{L} = -\frac{1}{n-1} \sum_{t=1}^{n-1} \log p(w_{t+1} \mid w_1, \dots, w_t)
$$

**[Shuffled words, shuffled answers](attention-all-words-at-once.md#what-attention-cannot-see-the-order).** Shows that attention without a mask and without positions cannot see the order of the words.

$$
\text{Attention}(PX) = P \;\text{Attention}(X)
$$

**[One head](attention-many-heads.md#many-heads-instead-of-one).** The same attention step with the head's own three matrices.

$$
\text{head}_i = \text{Attention}(X W_q^{(i)},\; X W_k^{(i)},\; X W_v^{(i)})
$$

**[Multi-head attention](attention-many-heads.md#many-heads-instead-of-one).** Puts the answers of all heads side by side and mixes them with one matrix.

$$
\text{MultiHead}(X) = \text{Concat}(\text{head}_1, ..., \text{head}_h) W_o
$$

**[Multi-head attention as a sum](attention-many-heads.md#what-the-output-matrix-does).** Shows that every head adds its own separate piece to the word.

$$
\text{MultiHead}(X) = \sum_{i=1}^{h} \text{head}_i \, W_o^{(i)}
$$

**[Weights of an attention layer](attention-many-heads.md#many-narrow-heads-cost-the-same-as-one-wide-head).** Counts the learned numbers. The number of heads drops out when the heads split the width between them.

$$
\underbrace{3 \times h \times d_{\text{model}}\, d_{\text{head}}}_{W_q,\, W_k,\, W_v} + \underbrace{h\, d_{\text{head}} \times d_{\text{model}}}_{W_o} = 4\, d_{\text{model}}^2
$$

**[Why the square root of d](attention-many-heads.md#where-d-comes-from).** Brings the spread of a score back to 1, whatever the length of the vectors.

$$
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d}}\right) = \frac{d}{d} = 1
$$

**[Attention with QK normalisation](attention-many-heads.md#a-newer-fix-bring-queries-and-keys-to-one-length).** Keeps the scores in range even when the weights grow during training.

$$
\operatorname{softmax}\!\left(\frac{\operatorname{Norm}(Q)\,\operatorname{Norm}(K)^\top}{\sqrt{d}} + M\right) V
$$

**[Induction score](attention-what-real-heads-learn.md#finding-them-in-our-model).** Finds the heads that attend to what came after the last copy of a token.

$$
\text{score} = \frac{1}{T} \sum_{i=T+1}^{2T} a_{i,\; i-T+1}
$$

**[Two maps, one answer](attention-what-real-heads-learn.md#is-attention-an-explanation).** Shows why a pattern of attention does not have to be the only explanation of an output.

$$
\begin{gathered}
\sum_{j} a_j v_j = \sum_{j} a'_j v_j \\
\text{whenever} \quad \sum_{j} (a_j - a'_j)\, v_j = 0
\end{gathered}
$$

**[Differential attention](attention-what-real-heads-learn.md#cancelling-the-noise-differential-attention).** Subtracts a second attention map, so that shares on useless words cancel.

$$
\begin{aligned}
A_i &= \operatorname{softmax}\!\left(\frac{Q_i K_i^\top}{\sqrt{d}}\right), \quad i = 1, 2 \\
\text{DiffAttn}(X) &= (A_1 - \lambda A_2)\, V
\end{aligned}
$$

**[Multiplications for the scores](attention-the-cost-and-flashattention.md#the-cost-that-every-other-page-tries-to-cut).** Shows that the work grows with the square of the text.

$$
\begin{aligned}
\text{multiplications} &= n^2 \times h \times d_{\text{head}} \\
&= n^2 \times d_{\text{model}}
\end{aligned}
$$

**[Work of a whole attention layer](attention-the-cost-and-flashattention.md#the-cost-that-every-other-page-tries-to-cut).** Adds the scores, the mixing and the four matrices.

$$
\text{attention layer} \approx 2\, n^2\, d_{\text{model}} + 4\, n\, d_{\text{model}}^2
$$

**[KV cache per token](attention-the-cost-and-flashattention.md#the-cost-that-every-other-page-tries-to-cut).** Counts the bytes that every word leaves behind while a model writes.

$$
\text{bytes per token} = 2 \times L \times h \times d_{\text{head}} \times b
$$

**[Softmax in blocks](attention-the-cost-and-flashattention.md#softmax-in-blocks-by-hand).** Joins two parts of a row, so that attention never needs the whole table.

$$
\begin{aligned}
m &= \max(m_1, m_2) \\
\ell &= e^{m_1 - m}\,\ell_1 + e^{m_2 - m}\,\ell_2 \\
o &= e^{m_1 - m}\,o_1 + e^{m_2 - m}\,o_2 \\
z &= o / \ell
\end{aligned}
$$

**[Memory traffic of FlashAttention](attention-the-cost-and-flashattention.md#why-this-needs-fewer-trips-to-memory).** Compares how many numbers travel between slow and fast memory.

$$
\begin{aligned}
\text{whole table:} &\quad \Theta(Nd + N^2) \\
\text{in blocks:} &\quad \frac{Nd}{M} \times Nd = \Theta\!\left(\frac{N^2 d^2}{M}\right)
\end{aligned}
$$

**[Additive attention of 2014](attention-where-it-came-from.md#where-the-idea-came-from).** Scores a match with a small network, then shares and mixes as today.

$$
\begin{aligned}
e_{ij} &= v_a^\top \tanh(W_a s_{i-1} + U_a h_j) \\[4pt]
\alpha_{ij} &= \frac{\exp(e_{ij})}{\sum_{k=1}^{T_x} \exp(e_{ik})} \\[4pt]
c_i &= \sum_{j=1}^{T_x} \alpha_{ij}\, h_j
\end{aligned}
$$

**[Three ways to score a match](attention-where-it-came-from.md#2015-simpler-scores-and-a-window).** Compares the dot product, one learned matrix, and a small network.

$$
\operatorname{score}(h_t, \bar{h}_s) =
\begin{cases}
h_t^\top \bar{h}_s & \text{dot} \\
h_t^\top W_a \bar{h}_s & \text{general} \\
v_a^\top \tanh(W_a [h_t; \bar{h}_s]) & \text{concat}
\end{cases}
$$

**[Local attention of 2015](attention-where-it-came-from.md#global-and-local-attention).** Predicts where to look, and gives words near that place more weight.

$$
\begin{aligned}
p_t &= S \cdot \operatorname{sigmoid}\!\left(v_p^\top \tanh(W_p h_t)\right) \\
\alpha_t(s) &= \operatorname{align}(h_t, \bar{h}_s)\; \exp\!\left(-\frac{(s - p_t)^2}{2\sigma^2}\right) \\
\sigma &= \frac{D}{2}
\end{aligned}
$$

**[Cross-attention](attention-where-it-came-from.md#cross-attention-one-text-asks-another).** Lets the words of one text collect information from another text.

$$
\begin{gathered}
Q = Y W_q, \quad K = X W_k, \quad V = X W_v \\
\underbrace{\operatorname{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right)}_{m \times n} \; \underbrace{V}_{n \times d_v}
\end{gathered}
$$

## Which word came first

**[Sine and cosine positions](attention-position-before-rope.md#waves-an-address-made-of-sines).** Gives every place in the text its own pattern of numbers, which is added to the word vector.

$$
\begin{gathered}
p_{t,\,2i} = \sin(\omega_i t) \qquad p_{t,\,2i+1} = \cos(\omega_i t) \\[4pt]
\omega_i = 10000^{-2i/d}
\end{gathered}
$$

**[A shift is a rotation](attention-position-before-rope.md#a-step-along-the-text-is-a-turn).** Shows that moving k places turns each pair of the position vector by a fixed angle, whatever the place.

$$
\begin{pmatrix} \sin \omega (t+k) \\ \cos \omega (t+k) \end{pmatrix}
=
\begin{pmatrix} \cos \omega k & \sin \omega k \\ -\sin \omega k & \cos \omega k \end{pmatrix}
\begin{pmatrix} \sin \omega t \\ \cos \omega t \end{pmatrix}
$$

**[Score with relative positions](attention-position-before-rope.md#distances-instead-of-places).** Lets a head prefer certain distances, with one learned vector for each distance.

$$
\begin{gathered}
s_{ij} = \frac{q_i \cdot \left(k_j + a_{\,\operatorname{clip}(j-i)}\right)}{\sqrt{d}} \\[4pt]
\operatorname{clip}(r) = \max(-K, \min(K, r))
\end{gathered}
$$

**[ALiBi](attention-position-before-rope.md#alibi-a-fixed-penalty-for-each-step).** Lowers a score by a fixed amount for each step back, so near words win when the match is equal.

$$
s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}} - m_h\,(i - j), \qquad m_h = 2^{-8h/H}
$$

**[The turn of one pair](attention-rope.md#turn-one-pair-of-numbers).** Writes the place of a word into a pair of numbers, by turning the pair.

$$
\begin{pmatrix} x_1' \\ x_2' \end{pmatrix} =
\underbrace{\begin{pmatrix} \cos m\theta & -\sin m\theta \\ \sin m\theta & \cos m\theta \end{pmatrix}}_{R_m}
\begin{pmatrix} x_1 \\ x_2 \end{pmatrix}
$$

**[The RoPE score](attention-rope.md#why-only-the-distance-remains).** Shows that the score of two turned vectors depends only on the distance between their places.

$$
(R_m q) \cdot (R_n k) = q^\top R_m^\top R_n\, k = q^\top R_{n-m}\, k
$$

**[The speeds of the pairs](attention-rope.md#many-pairs-many-speeds).** Gives every pair its own speed, so that some pairs read short distances and others read long ones.

$$
\theta_i = b^{-2(i-1)/d}, \qquad i = 1, \dots, d/2, \qquad \lambda_i = \frac{2\pi}{\theta_i}
$$

**[The fast form of RoPE](attention-rope.md#the-fast-form).** Turns all pairs with two multiplications for each number. Here c is cos mθ and s is sin mθ of each pair.

$$
R_m x =
\begin{pmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \end{pmatrix} \odot
\begin{pmatrix} c_1 \\ c_1 \\ c_2 \\ c_2 \end{pmatrix}
+
\begin{pmatrix} -x_2 \\ x_1 \\ -x_4 \\ x_3 \end{pmatrix} \odot
\begin{pmatrix} s_1 \\ s_1 \\ s_2 \\ s_2 \end{pmatrix}
$$

**[M-RoPE](attention-rope.md#pictures-and-video-three-places-at-once).** Turns three groups of pairs by time, row and column, so a score can depend on the distance in each direction.

$$
\begin{gathered}
R_{(t,h,w)} =
\begin{pmatrix}
R_t^{(1)} & & \\ & R_h^{(2)} & \\ & & R_w^{(3)}
\end{pmatrix} \\[6pt]
\text{score} = \sum_{g} q^{(g)} \cdot R^{(g)}_{\Delta_g}\, k^{(g)}
\end{gathered}
$$

**[Position interpolation](attention-longer-than-trained.md#position-interpolation-squeeze-the-places).** Squeezes a long text into the places that the model knows, by slowing every pair by the same factor.

$$
\begin{gathered}
m \;\to\; \frac{m}{s} \quad \text{or, the same thing,} \quad \theta_i' = \frac{\theta_i}{s} \\[4pt]
s = \frac{L'}{L}
\end{gathered}
$$

**[NTK-aware scaling](attention-longer-than-trained.md#ntk-aware-scaling-slow-the-slow-ones-more).** Slows the slowest pair by the full factor and leaves the fastest pair alone, with one change of the base.

$$
b' = b \cdot s^{\,d/(d-2)}
$$

**[YaRN, the speeds](attention-longer-than-trained.md#yarn-count-the-turns-then-decide).** Keeps the fast pairs, slows the slow pairs, and mixes in between, by the number of turns in the training.

$$
\begin{gathered}
\gamma_i = \operatorname{clip}\!\left(\frac{\text{turns}_i - \alpha}{\beta - \alpha},\, 0,\, 1\right) \\[4pt]
\theta_i' = (1 - \gamma_i)\,\frac{\theta_i}{s} + \gamma_i\,\theta_i
\end{gathered}
$$

**[YaRN, the temperature](attention-longer-than-trained.md#the-temperature-on-the-scores).** Makes the softmax a little sharper in longer texts, where more words compete.

$$
a_j = \operatorname{softmax}_j\!\left( t_s^{\,2}\;\frac{q \cdot k_j}{\sqrt{d_k}} \right), \qquad t_s = 0.1 \ln s + 1
$$

## Store less for each word

**[Bytes of the KV cache](attention-2-mqa-gqa-mla.md#how-big-is-it).** How much memory one token adds to the store of a chat.

$$
\text{bytes per token} = 2 \times L \times H \times d_h \times b
$$

**[Time of one step](attention-2-mqa-gqa-mla.md#why-reading-the-cache-is-the-real-cost).** The least time to write one token, when reading memory is the limit.

$$
\begin{aligned}
&t_{\text{step}} \;\geq \\[2pt]
&\frac{\text{bytes of weights} + \text{bytes of KV cache}}{\text{memory bandwidth}}
\end{aligned}
$$

**[Multi-query attention](attention-2-mqa-gqa-mla.md#multi-query-attention-mqa-one-keyvalue-head-for-everyone).** The bytes per token when all heads share one key and one value.

$$
\begin{aligned}
&\text{MQA bytes per token} \\
&\quad = 2 \times L \times 1 \times d_h \times b
\end{aligned}
$$

**[Grouped-query attention](attention-gqa.md#grouped-query-attention-gqa-a-dial-between-two-extremes).** The bytes per token when each group of query heads shares one pair.

$$
\begin{aligned}
&\text{GQA bytes per token} \\
&\quad = 2 \times L \times H_{kv} \times d_h \times b
\end{aligned}
$$

**[One head of grouped-query attention](attention-gqa.md#grouped-query-attention-gqa-a-dial-between-two-extremes).** The answer of a query head that borrows the key and the value of its group.

$$
\text{head}_h = \operatorname{softmax}\!\left(\frac{Q_h K_r^\top}{\sqrt{d_h}} + M\right) V_r
$$

**[From many heads to groups](attention-gqa.md#change-a-finished-model).** The first key and value matrix of a group, made from the heads of a finished model.

$$
\begin{aligned}
W_k^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_k^{(i)} \\
W_v^{\text{group}} &= \frac{1}{g} \sum_{i \in \text{group}} W_v^{(i)}
\end{aligned}
$$

**[The note of latent attention](attention-mla.md#the-mla-equations).** The two small things that MLA stores for one word.

$$
c = x\,W_{dkv} \qquad k^{R} = \operatorname{RoPE}(x\,W_{kr})
$$

**[Opening the note](attention-mla.md#the-mla-equations).** How each head gets its own key and value from the one stored note.

$$
k_h = c\,W_{uk}^{(h)} \qquad v_h = c\,W_{uv}^{(h)}
$$

**[Multi-head latent attention](attention-mla.md#the-mla-equations).** The bytes per token when a layer stores one note and one position key.

$$
\text{MLA bytes per token} = L \times (d_c + d_r) \times b
$$

**[Absorption](attention-mla.md#never-rebuild-the-keys).** Why the query can be changed once, so that no key is ever rebuilt.

$$
q_h \cdot k_h \;=\; q_h \cdot \big(c\,W_{uk}^{(h)}\big) \;=\; \big(q_h\,W_{uk}^{(h)\top}\big) \cdot c
$$

**[A turn in the middle](attention-mla-position-key.md#the-clash-with-absorption).** Why a turned key blocks the shortcut of latent attention.

$$
s_{m,j} = \underbrace{q_m\, R_m^\top R_j\, W^\top}_{\text{new for every } j}\; c_j^\top
$$

**[The score of latent attention](attention-mla-position-key.md#the-clash-with-absorption).** What it means and where it stands, added in one score.

$$
\text{score}_{h,j} = \frac{\big(q_h W_{uk}^{(h)\top}\big)\cdot c_j \;+\; q^R_h \cdot k^R_j}{\sqrt{d_n + d_r}}
$$

**[Four factors of a cache](attention-smaller-caches.md#four-factors).** The bytes of a whole chat as a product, so that savings on different factors multiply.

$$
\begin{aligned}
&\text{bytes of a chat} \\
&\quad = \underbrace{L_{\text{own}}}_{\text{layers}} \times \underbrace{2\, H_{kv}\, d_h}_{\text{numbers}} \\
&\qquad \times \underbrace{\frac{B}{8}}_{\text{bytes each}} \times \underbrace{T_{\text{keep}}}_{\text{tokens}}
\end{aligned}
$$

**[Rounding a group of numbers](attention-smaller-caches.md#fewer-bits-for-each-number).** Store each number as a small whole number, with one step and one lowest value for the group.

$$
\begin{aligned}
s &= \frac{\max x - \min x}{2^B - 1} \\
q &= \operatorname{round}\!\left(\frac{x - z}{s}\right) \\
x' &= q\,s + z
\end{aligned}
$$

**[Which token may go](attention-smaller-caches.md#forget-tokens-that-nobody-reads).** The attention that a stored token received, from all later tokens (H2O) or only from the last ones (SnapKV).

$$
s_j^{\text{H2O}} = \sum_{t \ge j} a_{t,j}, \qquad s_j^{\text{SnapKV}} = \sum_{t > T - w} a_{t,j}
$$

**Next:** [the second half of the list](attention-every-equation-2.md).

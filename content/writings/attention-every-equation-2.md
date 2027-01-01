---
title: "Every Equation of Attention, 2: Fewer Words, Fixed Memory and the Proofs"
description: "The main equations of sparse and linear attention, and the ones behind the proofs, each with a link to the page that works it out."
date: 2027-01-01
tags: [attention, maths, reference]
series: "Attention, From the Ground Up"
series_part: 35
motif: grid
accent: "#f2c14e"
---

This is the second half of the list that starts with [one look back](attention-every-equation.md). If a symbol is new, follow the link in the name: that page explains every symbol and works the equation out with small numbers.

<figure class="fig sketch mm"><svg viewBox="0 0 600 1042" role="group" aria-label="Mind map: Fewer words, one matrix"><path class="sk-f0" d="M264 456L336 456Q352 456 352 472L352 570Q352 586 336 586L264 586Q248 586 248 570L248 472Q248 456 264 456Z"/><path class="sk-l0" d="M264.3 454.1 C280.5 454.1, 294.3 455.2, 337 455.4 M263.6 454.9 C279.2 455.2, 293.2 456.5, 337.1 456.3 M336 456 C347.4 457.3, 350.6 462.3, 352.7 470.3 M335.3 453.8 C346 456, 352 463.3, 353 470 M351.2 472.1 C354.2 497.4, 354.6 524, 354.1 571.8 M352.2 472 C350.9 500.8, 352.1 531.3, 351.4 570.2 M352 570 C352.7 578.5, 344.7 585.7, 336.2 584.4 M351.6 571.7 C354.1 578.5, 345 585.9, 334.7 585.5 M335.2 587.2 C318.4 585, 298.6 586, 266.1 584.4 M336.4 586.8 C318.3 587.4, 298.8 586, 264.5 585.1 M264 586 C252.6 586.6, 249.7 582.5, 249.7 571.2 M266.2 585.1 C253.9 583.7, 248.1 579.3, 247 568.1 M248.7 568.3 C250.3 541.7, 251.1 518.6, 248.6 470.5 M247.3 569.9 C247.5 540.8, 247 514.2, 247.6 472 M248 472 C249.3 460.9, 252.9 454.1, 264.4 454.9 M249.6 473.9 C247.8 461.6, 254.1 458.3, 261.7 455.7 M264 456 C264 456, 264 456, 264 456 M264 456 C264 456, 264 456, 264 456"/><text class="sk-t sk-b" x="300" y="490.2" font-size="19.5" text-anchor="middle">Fewer</text><text class="sk-t sk-b" x="300" y="515.1" font-size="19.5" text-anchor="middle">words,</text><text class="sk-t sk-b" x="300" y="540.1" font-size="19.5" text-anchor="middle">one</text><text class="sk-t sk-b" x="300" y="565.1" font-size="19.5" text-anchor="middle">matrix</text><g class="mm-b"><rect class="mm-hit" x="0" y="47.5" width="234" height="255.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 501.0C242 501.0 242 80.5 236 80.5"/><path class="sk-l1" d="M248 502.6C242 502.6 242 82.1 236 82.1"/><path class="sk-f1" d="M11 47.5L223 47.5Q233 47.5 233 57.5L233 103.5Q233 113.5 223 113.5L11 113.5Q1 113.5 1 103.5L1 57.5Q1 47.5 11 47.5Z"/><path class="sk-l1" d="M9.1 46.3 C55.1 49.1, 95.9 48.8, 221.5 46.3 M10.5 47.4 C84.2 49.6, 159.8 49.6, 222.9 46.8 M223 47.5 C228.8 46.1, 232.7 50.5, 233.5 59.2 M223.7 48.1 C232.1 47, 233.5 50.5, 233.7 59.7 M233 59.4 C233.7 73.6, 234.3 86.1, 232.6 105.5 M232.3 57.6 C231.9 70.3, 233.2 81.4, 233.4 104.4 M233 103.5 C231.6 109.8, 228.7 113.4, 221.7 115.7 M234.3 104.1 C231.9 108.8, 227.2 114.5, 220.7 111.2 M223.1 113.1 C146.5 115.6, 66.8 114.1, 12.9 114.6 M222.1 114.4 C172 112.7, 120 113.1, 11.9 113.3 M11 113.5 C5.9 115.3, 3 109.7, -0.7 102.1 M12.5 111.8 C4.8 115.6, 0 111.3, 3.3 104.7 M0.6 105.2 C3.1 86.5, 2.7 74.9, 1.4 58.8 M0.5 102.4 C0.3 85.7, 0.8 69.7, 1.3 58.1 M1 57.5 C1.7 52.5, 4.9 45.9, 12.3 45.5 M1.8 59.1 C2.5 50.1, 5.1 48.3, 12.6 49.2 M11 47.5 C11 47.5, 11 47.5, 11 47.5 M11 47.5 C11 47.5, 11 47.5, 11 47.5"/><text class="sk-t sk-b" x="117" y="74.6" font-size="19.5" text-anchor="middle">What does a window</text><text class="sk-t sk-b" x="117" y="99.6" font-size="19.5" text-anchor="middle">change?</text><g class="mm-n"><path class="sk-l1" d="M7.9 119.4 C7.2 150.9, 9.5 186.1, 6.6 289.8 M6.8 116.5 C5.7 180.4, 4.8 245.4, 7.4 287.4"/><text class="sk-t" x="20" y="142.5" font-size="19.5" text-anchor="start">T ≥ W: W(W + 1) ÷ 2</text><text class="sk-t" x="20" y="167.5" font-size="19.5" text-anchor="start">+ (T − W)W pairs</text><text class="sk-t" x="20" y="201.5" font-size="19.5" text-anchor="start">cache stops growing</text><text class="sk-t" x="20" y="226.5" font-size="19.5" text-anchor="start">at W tokens</text><text class="sk-t" x="20" y="260.5" font-size="19.5" text-anchor="start">reach: L × (W − 1) +</text><text class="sk-t" x="20" y="285.5" font-size="19.5" text-anchor="start">1</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="368.5" width="234" height="305.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 521.0C242 521.0 242 401.5 236 401.5"/><path class="sk-l2" d="M248 522.6C242 522.6 242 403.1 236 403.1"/><path class="sk-f2" d="M11 368.5L223 368.5Q233 368.5 233 378.5L233 424.5Q233 434.5 223 434.5L11 434.5Q1 434.5 1 424.5L1 378.5Q1 368.5 11 368.5Z"/><path class="sk-l2" d="M10.7 369.2 C54.5 367.5, 94.8 369.3, 223.8 368 M11.2 368.9 C94.1 368.1, 178 369, 223.8 369.3 M223 368.5 C229.8 370.5, 233.3 373.9, 234.3 378.2 M222 368.6 C229.9 366.4, 235.1 373.6, 234.6 379.2 M233.6 377.2 C234 394.7, 231.7 413.3, 233.8 426.5 M232 379 C233.2 396, 232.6 413.8, 232.9 423.4 M233 424.5 C231.3 432, 227.8 434.3, 221.9 436.1 M234 425.3 C231.6 433.1, 231.5 433.7, 225.1 435.8 M224.3 435.6 C177.5 435.6, 132.9 436.4, 12.9 432.6 M223 435.4 C157.7 433.7, 91.6 434.4, 10.2 434.6 M11 434.5 C2.6 432.5, 3 431.8, 1.4 426.5 M10.4 432.9 C5.7 435, 1.8 431.9, 1.1 426 M2.9 424.2 C-1.2 411.8, 0.8 402.2, 2.2 376.4 M1.9 424.7 C1.5 406.5, 1.8 388.7, 0.5 378.6 M1 378.5 C2.5 370.2, 2.5 368.3, 11.4 370.3 M2.7 378.7 C2.2 373.8, 6.8 369.6, 9.4 370.7 M11 368.5 C11 368.5, 11 368.5, 11 368.5 M11 368.5 C11 368.5, 11 368.5, 11 368.5"/><text class="sk-t sk-b" x="117" y="395.6" font-size="19.5" text-anchor="middle">How are words</text><text class="sk-t sk-b" x="117" y="420.6" font-size="19.5" text-anchor="middle">chosen?</text><g class="mm-n"><path class="sk-l2" d="M5.6 438.2 C7.6 484.3, 9.1 527.6, 5.2 661.3 M7.5 438.2 C8.2 484.9, 8.7 532.3, 6.2 660"/><text class="sk-t" x="20" y="463.5" font-size="19.5" text-anchor="start">a cheap score for</text><text class="sk-t" x="20" y="488.5" font-size="19.5" text-anchor="start">every token, then the</text><text class="sk-t" x="20" y="513.5" font-size="19.5" text-anchor="start">best k</text><text class="sk-t" x="20" y="547.5" font-size="19.5" text-anchor="start">loss: match the</text><text class="sk-t" x="20" y="572.5" font-size="19.5" text-anchor="start">shares of the real</text><text class="sk-t" x="20" y="597.5" font-size="19.5" text-anchor="start">heads</text><text class="sk-t" x="20" y="631.5" font-size="19.5" text-anchor="start">one new token: pays</text><text class="sk-t" x="20" y="656.5" font-size="19.5" text-anchor="start">above 2,304 tokens</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="739.5" width="234" height="255.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 541.0C242 541.0 242 772.5 236 772.5"/><path class="sk-l3" d="M248 542.6C242 542.6 242 774.1 236 774.1"/><path class="sk-f3" d="M11 739.5L223 739.5Q233 739.5 233 749.5L233 795.5Q233 805.5 223 805.5L11 805.5Q1 805.5 1 795.5L1 749.5Q1 739.5 11 739.5Z"/><path class="sk-l3" d="M12.4 738.1 C53.9 739.7, 97.6 739.9, 222.3 739.8 M11.8 740.4 C61.6 738.6, 111.5 738.3, 222.6 739.8 M223 739.5 C230.8 740.5, 233.8 742.9, 235 751.5 M224.7 739.2 C227.7 740.8, 231.6 741.6, 235.5 748.6 M234.2 749.3 C233.2 761, 232.2 772, 234.9 797.4 M234 750.3 C233.4 762.4, 233.3 775.6, 232.3 794.7 M233 795.5 C230.9 804.2, 231.3 805.3, 222.2 806.4 M233.7 796.5 C231.3 802.3, 230.8 807.9, 224.4 805.5 M221.6 804.3 C166.1 809.4, 114.2 808.7, 12.9 804.5 M223.8 806.3 C141.5 806.5, 61.4 805.7, 10.4 805.8 M11 805.5 C3.7 804, 2.9 803.9, -1 796.4 M12.7 804.1 C6.6 804.4, -1.3 802.5, -1.2 797.3 M0.9 797.5 C0.1 777.9, 0 761.2, 3 748.4 M1.2 794.7 C0.6 786.5, 0.7 776, 1.8 749.2 M1 749.5 C-1 742.3, 4.6 740.7, 10.5 740.7 M-0.9 748.3 C1.9 742.5, 3.4 740.8, 11.3 737.2 M11 739.5 C11 739.5, 11 739.5, 11 739.5 M11 739.5 C11 739.5, 11 739.5, 11 739.5"/><text class="sk-t sk-b" x="117" y="766.6" font-size="19.5" text-anchor="middle">How does a memory</text><text class="sk-t sk-b" x="117" y="791.6" font-size="19.5" text-anchor="middle">work?</text><g class="mm-n"><path class="sk-l3" d="M7.3 811.2 C2.8 843.7, 4 879.3, 7.5 979.1 M6.1 809.7 C7.9 854.2, 7.6 897, 7 980.5"/><text class="sk-t" x="20" y="834.5" font-size="19.5" text-anchor="start">(Q K turned) V = Q (K</text><text class="sk-t" x="20" y="859.5" font-size="19.5" text-anchor="start">turned V)</text><text class="sk-t" x="20" y="893.5" font-size="19.5" text-anchor="start">each token adds value</text><text class="sk-t" x="20" y="918.5" font-size="19.5" text-anchor="start">× key to S</text><text class="sk-t" x="20" y="952.5" font-size="19.5" text-anchor="start">reading leaks: error</text><text class="sk-t" x="20" y="977.5" font-size="19.5" text-anchor="start">√((n − 1) ÷ d)</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="280.0" rx="10"/><path class="sk-lbad sk-thick" d="M352 501.0C358 501.0 358 41.0 364 41.0"/><path class="sk-lbad" d="M352 502.6C358 502.6 358 42.6 364 42.6"/><path class="sk-fbad" d="M377 8L589 8Q599 8 599 18L599 64Q599 74 589 74L377 74Q367 74 367 64L367 18Q367 8 377 8Z"/><path class="sk-lbad" d="M376.2 8.5 C419.3 5.6, 462.5 7.9, 590.6 9.1 M376.6 7.5 C435.6 9.5, 493.8 8.2, 589.4 7.8 M589 8 C597.8 8, 600.4 9.4, 597.4 18 M589 7.2 C596.6 7.7, 599.2 12.1, 597.3 15.6 M600.8 19 C599.5 29.6, 600 42.3, 597.7 65.9 M599.8 17 C598.5 35.6, 598.7 53.2, 600 63.4 M599 64 C600.9 69.4, 596.4 73.8, 588.4 74.3 M599.5 65.2 C596.9 68.9, 596.1 74.5, 589.7 72.6 M588.7 74.3 C524.6 72, 457.6 73.6, 378.9 73.8 M588.7 74.8 C535.6 75, 483.8 74.5, 376.7 74.5 M377 74 C370.8 73, 368.8 69.1, 367 63.9 M376.6 72.7 C368.4 76.4, 366.5 70.5, 367.7 66.2 M364.9 64 C366.1 50.6, 368.5 36, 365.3 17.9 M366.4 64.5 C366.6 52.6, 366.6 42.4, 366.9 17.2 M367 18 C365.8 12, 368.2 6.2, 375.6 8.6 M366 19.7 C367.7 13.7, 371.1 9.6, 379.2 6.2 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">How to keep it</text><text class="sk-t sk-b" x="483" y="60.1" font-size="19.5" text-anchor="middle">clean?</text><g class="mm-n"><path class="sk-lbad" d="M370.8 77.4 C373.1 115.3, 369.4 158.4, 371.8 273.4 M372.9 78.8 C371.6 137, 372.7 195.6, 374 273.5"/><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">delta rule: write only</text><text class="sk-t" x="386" y="128" font-size="19.5" text-anchor="start">a part of the gap</text><text class="sk-t" x="386" y="162" font-size="19.5" text-anchor="start">forget gate: fade S</text><text class="sk-t" x="386" y="187" font-size="19.5" text-anchor="start">before each write</text><text class="sk-t" x="386" y="221" font-size="19.5" text-anchor="start">Gated DeltaNet: both,</text><text class="sk-t" x="386" y="246" font-size="19.5" text-anchor="start">KDA: a gate for each</text><text class="sk-t" x="386" y="271" font-size="19.5" text-anchor="start">channel</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="314.0" width="234" height="305.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 521.0C358 521.0 358 359.5 364 359.5"/><path class="sk-l4" d="M352 522.6C358 522.6 358 361.1 364 361.1"/><path class="sk-f4" d="M377 314L589 314Q599 314 599 324L599 395Q599 405 589 405L377 405Q367 405 367 395L367 324Q367 314 377 314Z"/><path class="sk-l4" d="M377.8 312.5 C418.6 317.8, 461.4 314.5, 589.1 315.8 M377.3 314 C445.5 313, 512.1 312.5, 588.3 313.3 M589 314 C594.4 313, 600.9 317.9, 598.2 322 M587.3 312.7 C594.4 312.1, 600.8 315.1, 598.2 325.1 M597 326.2 C599.9 348.8, 597.4 371.8, 598.8 396.8 M599.6 323.3 C599.9 344.3, 600.4 364.4, 599.5 394.7 M599 395 C600.5 401.6, 595.5 404.7, 588.7 404.7 M599.2 396.4 C596.6 403.2, 595.4 403.6, 589.1 407.2 M589.8 406.8 C513.2 401.9, 438.9 402, 378.9 405.7 M589.6 405.8 C521.4 405.9, 453.6 405.8, 376.9 405.7 M377 405 C371.8 404.5, 368.8 401.2, 369.1 393.9 M379 403.9 C369.2 405.8, 368.4 401.1, 365.4 397.5 M367.3 393 C367.6 380.3, 368 362, 366.1 324.9 M367.8 394.5 C367.9 377.2, 367.7 358.8, 366.1 324.9 M367 324 C366.6 319.1, 370.2 313.7, 379.1 314 M366.8 324.3 C367.4 317.3, 372.8 315.8, 376 312.7 M377 314 C377 314, 377 314, 377 314 M377 314 C377 314, 377 314, 377 314"/><text class="sk-t sk-b" x="483" y="341.2" font-size="19.5" text-anchor="middle">Where do</text><text class="sk-t sk-b" x="483" y="366.1" font-size="19.5" text-anchor="middle">state-space models</text><text class="sk-t sk-b" x="483" y="391.1" font-size="19.5" text-anchor="middle">fit?</text><g class="mm-n"><path class="sk-l4" d="M372.7 410.6 C373.3 448.9, 373.4 485.6, 374.4 605.3 M373.7 408.2 C371.3 476, 371.7 543.9, 372.7 603.9"/><text class="sk-t" x="386" y="434" font-size="19.5" text-anchor="start">a state that decays by</text><text class="sk-t" x="386" y="459" font-size="19.5" text-anchor="start">e to the (step × A)</text><text class="sk-t" x="386" y="493" font-size="19.5" text-anchor="start">Mamba: the token</text><text class="sk-t" x="386" y="518" font-size="19.5" text-anchor="start">sets the step</text><text class="sk-t" x="386" y="552" font-size="19.5" text-anchor="start">Mamba-2: linear</text><text class="sk-t" x="386" y="577" font-size="19.5" text-anchor="start">attention with a</text><text class="sk-t" x="386" y="602" font-size="19.5" text-anchor="start">decay</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="645.0" width="234" height="389.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 541.0C358 541.0 358 678.0 364 678.0"/><path class="sk-l0" d="M352 542.6C358 542.6 358 679.6 364 679.6"/><path class="sk-f0" d="M377 645L589 645Q599 645 599 655L599 701Q599 711 589 711L377 711Q367 711 367 701L367 655Q367 645 377 645Z"/><path class="sk-l0" d="M375.6 645.4 C418 646.1, 460.4 645, 587.6 643.7 M377.9 645.5 C453.4 646.5, 530.4 646.8, 589.1 645.8 M589 645 C595.4 642.9, 597.1 646.9, 598.9 655.3 M590 643.3 C597.2 646.6, 597.4 648.2, 599.1 654.5 M597.6 653.9 C600.3 666.5, 599.2 673.2, 600 702.8 M599.4 654.7 C598.8 672.7, 599.7 692.3, 599 700.9 M599 701 C600.1 708.7, 594.6 710.7, 588.9 710 M598.9 702.6 C601.4 707.4, 594.7 712.8, 588.4 711.9 M587.1 710.5 C548 710.7, 504.9 709.3, 378.9 712.6 M588.5 711.8 C507.1 711.8, 425.2 712.1, 377.2 712 M377 711 C368.5 711, 368.7 708.3, 366.7 698.9 M376.9 710 C370.1 710.3, 365.2 706.7, 368.2 698.8 M365.3 701.3 C367.5 687, 365.9 667.3, 366.8 656.9 M367 701.8 C366.9 689.2, 366.5 675.2, 367.4 655.5 M367 655 C367.5 646.8, 372.3 646.1, 378.3 644.4 M367.7 653.9 C367.1 645.9, 369.4 647, 377.9 644.2 M377 645 C377 645, 377 645, 377 645 M377 645 C377 645, 377 645, 377 645"/><text class="sk-t sk-b" x="483" y="672.1" font-size="19.5" text-anchor="middle">What is behind the</text><text class="sk-t sk-b" x="483" y="697.1" font-size="19.5" text-anchor="middle">proofs?</text><g class="mm-n"><path class="sk-l0" d="M374.1 714.5 C373.4 775.2, 373.1 836.1, 372.8 1020.8 M372.5 714.8 C376.3 831.9, 376 949, 373.4 1020.4"/><text class="sk-t" x="386" y="740" font-size="19.5" text-anchor="start">random q · k has the</text><text class="sk-t" x="386" y="765" font-size="19.5" text-anchor="start">spread √d, so divide</text><text class="sk-t" x="386" y="790" font-size="19.5" text-anchor="start">by it</text><text class="sk-t" x="386" y="824" font-size="19.5" text-anchor="start">slope of softmax: a(1</text><text class="sk-t" x="386" y="849" font-size="19.5" text-anchor="start">− a) for its own</text><text class="sk-t" x="386" y="874" font-size="19.5" text-anchor="start">score</text><text class="sk-t" x="386" y="908" font-size="19.5" text-anchor="start">SVD sorts directions</text><text class="sk-t" x="386" y="933" font-size="19.5" text-anchor="start">by size</text><text class="sk-t" x="386" y="967" font-size="19.5" text-anchor="start">every design: a</text><text class="sk-t" x="386" y="992" font-size="19.5" text-anchor="start">weighted sum of</text><text class="sk-t" x="386" y="1017" font-size="19.5" text-anchor="start">values</text></g></g></svg><figcaption>To look back more cheaply, a model reads fewer words or folds them all into one matrix, and a few proofs explain why it works.</figcaption></figure>

## Look at fewer words

**[The cost of looking at everything](attention-3-sliding-window-sparse.md#the-problem-everyone-looks-at-everyone).** How many pairs of tokens one head compares when it reads a text of T tokens.

$$
1 + 2 + 3 + \dots + T = \frac{T\,(T+1)}{2}
$$

**[The cost of a window](attention-3-sliding-window-sparse.md#the-problem-everyone-looks-at-everyone).** How many pairs are left when each token looks at no more than the last W tokens, in a text of at least W tokens.

$$
\frac{W\,(W+1)}{2} + (T - W)\,W
$$

**[The mask of a sliding window](attention-3-sliding-window-sparse.md#sliding-window-attention-swa).** It hides the future and every token that is W or more steps back.

$$
M_{ij} = \begin{cases} 0 & \text{if } 0 \le i - j < W \\ -\infty & \text{otherwise} \end{cases}
$$

**[The mask with first tokens](attention-3-sliding-window-sparse.md#attention-sinks-strike-again-a-real-experiment).** A window that also keeps the first S tokens of the text visible.

$$
M_{ij} = \begin{cases} 0 & \text{if } 0 \le i - j < W \\ 0 & \text{if } j \le S \text{ and } j \le i \\ -\infty & \text{otherwise} \end{cases}
$$

**[How much of a sink a token is](attention-3-sliding-window-sparse.md#measure-it).** The average attention that token k gets from itself and from every later token.

$$
\alpha_k = \frac{1}{T - k + 1} \sum_{i=k}^{T} A_{i,k}
$$

**[Softmax with a place to rest](attention-3-sliding-window-sparse.md#give-the-model-its-own-place-to-rest).** One extra score takes the attention that a head does not need, and hands over nothing.

$$
o_i = \sum_{j \le i} \frac{e^{z_{ij}}}{e^{z_{i*}} + \sum_{r \le i} e^{z_{ir}}}\; v_j
$$

**[The reach of stacked windows](attention-what-a-window-reaches.md#but-then-the-model-forgets-everything-older-than-w).** How many tokens can have an effect on the last token after L layers.

$$
\text{reach} = L \times (W - 1) + 1
$$

**[The reach of a window with gaps](attention-what-a-window-reaches.md#leave-gaps-the-dilated-window).** Each layer adds W − 1 times the step between two looks.

$$
\text{reach} = 1 + (W - 1) \sum_{l=1}^{L} s_l
$$

**[The cost of windows in a picture](attention-what-a-window-reaches.md#move-the-borders-the-shifted-windows-of-swin).** With windows, the cost grows with the size of the picture and not with its square.

$$
\begin{aligned}
\Omega_{\text{all}} &= 4\,hw\,C^2 + 2\,(hw)^2\, C \\
\Omega_{\text{window}} &= 4\,hw\,C^2 + 2\,M^2\,hw\, C
\end{aligned}
$$

**[The place in the ring](attention-what-a-window-reaches.md#the-rolling-buffer-cache-memory-that-never-grows).** Where the cache of a window stores token i.

$$
\text{slot} = i \bmod W
$$

**[The cache of a window](attention-what-a-window-reaches.md#the-rolling-buffer-cache-memory-that-never-grows).** The memory stops growing when the text is longer than the window.

$$
\text{KV cache} = 2 L\, H_{kv}\, d_h\, b \times \min(n, W)
$$

**[The cache of local and global layers](attention-local-and-global-layers.md#the-memory-math).** Global layers keep every token, and local layers keep at most one window.

$$
\begin{aligned}
\text{KV cache} = {} & 2\, H_{kv}\, d_h\, b \\
& \times \big( L_{\text{global}}\, n \\
& \quad + L_{\text{local}} \min(n, W) \big)
\end{aligned}
$$

**[The comparisons of mixed layers](attention-local-and-global-layers.md#the-memory-math).** The work of a model in which some layers see everything and others see a window.

$$
L_{\text{global}}\, C_{\text{full}} + L_{\text{local}}\, C_{\text{window}}
$$

**[The cache of a layer with shared keys and values](attention-local-and-global-layers.md#gemma-4-make-the-global-layers-smaller-too).** One list serves as key and value, and only its turned part is stored again.

$$
\begin{aligned}
\text{shared:} &\quad H_{kv}\, d_h\, b \times (1 + p) \\
\text{normal:} &\quad H_{kv}\, d_h\, b \times 2
\end{aligned}
$$

**[The period of the slowest pair](attention-local-and-global-layers.md#why-the-two-kinds-of-layers-count-positions-differently).** After how many tokens the slowest turning pair of RoPE starts again.

$$
\text{period} = \frac{2\pi}{\theta_{d/2}} = 2\pi \cdot \text{base}^{(d-2)/d}
$$

**[The score of the lightning indexer](attention-sparse-attention-dsa.md#piece-1-the-lightning-indexer).** A cheap score that says how much token t may want to read token s.

$$
I_{t,s} = \sum_{j=1}^{H^I} w^I_{t,j} \cdot \operatorname{ReLU}\!\left(q^I_{t,j} \cdot k^I_s\right)
$$

**[Attention over the chosen tokens](attention-sparse-attention-dsa.md#piece-2-top-k-token-selection).** The normal softmax and mix, over the chosen set only.

$$
u_t = \sum_{s \in S_t} \frac{e^{z_s}}{\sum_{r \in S_t} e^{z_r}}\; v_s
$$

**[The cost of one new token with DSA](attention-sparse-attention-dsa.md#what-the-scout-costs-and-what-it-saves).** A cheap score for all n tokens, and a full read of at most k of them.

$$
\begin{aligned}
C_{\text{dense}} &= 73{,}728\, n \\
C_{\text{DSA}} &= 8{,}192\, n + 73{,}728\, \min(n, k)
\end{aligned}
$$

**[The target of the indexer](attention-sparse-attention-dsa.md#how-the-indexer-learns-two-training-stages).** Where the real model looks, summed over its heads and scaled to add up to 1.

$$
p_{t,s} = \frac{\sum_{h} A^{(h)}_{t,s}}{\sum_{s'} \sum_{h} A^{(h)}_{t,s'}}
$$

**[The loss of the indexer](attention-sparse-attention-dsa.md#how-the-indexer-learns-two-training-stages).** How far the shares of the scout are from the shares of the real attention.

$$
\mathcal{L}^I = \sum_t D_{\mathrm{KL}}\Big(p_{t,:} \,\Big\|\, \operatorname{softmax}(I_{t,:})\Big)
$$

**[The loss that trains a scout](attention-train-a-lightning-indexer.md#how-it-learns).** The scout is pushed to give large shares where the real attention gives large shares.

$$
\begin{aligned}
p_{t,s} &= \frac{1}{H} \sum_{h=1}^{H} A^{(h)}_{t,s} \\
q_{t,s} &= \frac{e^{I_{t,s}}}{\sum_{u \le t} e^{I_{t,u}}} \\
\mathcal{L}_t &= -\sum_{s \le t} p_{t,s} \ln q_{t,s}
\end{aligned}
$$

**[The loss of a flat guess](attention-train-a-lightning-indexer.md#a-real-problem-dead-indexers).** The loss when a scout gives every visible token the same score.

$$
-\sum_{s=1}^{t} p_s \ln \frac{1}{t} = \ln t
$$

**[The caught attention](attention-train-a-lightning-indexer.md#result-1-does-it-pick-the-tokens-the-model-really-attends-to).** The part of the real attention that lands on the chosen tokens.

$$
\text{caught}_t = \sum_{s \in S_t} p_{t,s}
$$

**[The best stride of a sparse pattern](attention-the-sparse-family.md#2019-a-fixed-rule).** Why a word needs to read only about 2 times the square root of n others to stay linked to all n.

$$
\begin{aligned}
\frac{d}{dl}\left( l + \frac{n}{l} \right) &= 1 - \frac{n}{l^2} = 0 \\
l = \sqrt{n} \;&\Rightarrow\; \text{reads} = 2\sqrt{n}
\end{aligned}
$$

**[A hash for similar vectors](attention-the-sparse-family.md#2020-put-similar-words-together).** It gives a vector the number of a bucket, and vectors with similar directions often get the same number.

$$
h(x) = \operatorname{arg\,max}\big( [\, xR \,;\, -xR \,] \big)
$$

**[The score of a block in MoBA](attention-the-sparse-family.md#2025-the-model-chooses-blocks).** The query is compared with the mean key of a block, and only the best blocks are read.

$$
\begin{aligned}
s_i &= q \cdot \operatorname{mean}\big(K[I_i]\big) \\
g_i &= \begin{cases} 1 & s_i \text{ in the best } k \\ 0 & \text{otherwise} \end{cases}
\end{aligned}
$$

## A memory that never grows

**[Moving the brackets](attention-4-linear-hybrid.md#linear-attention-remove-softmax-get-a-fixed-size-memory).** Without softmax, keys times values can be computed first, and the grid of all pairs is never built.

$$
(QK^\top)\,V = Q\,(K^\top V)
$$

**[Linear attention](attention-4-linear-hybrid.md#scores-that-are-always-positive).** The output of one token with positive scores phi(q) times phi(k) in place of softmax.

$$
o_t = \frac{\sum_{i \le t} \big(\phi(q_t) \cdot \phi(k_i)\big)\, v_i}{\sum_{i \le t} \phi(q_t) \cdot \phi(k_i)}
$$

**[The linear attention memory](attention-4-linear-hybrid.md#one-update-per-token).** Each token adds one outer product to a matrix of fixed size, and one key to the total for the division. Later equations store the transpose of this matrix, value times key, which holds the same numbers.

$$
\begin{aligned}
S_t &= S_{t-1} + \phi(k_t)\, v_t^\top \\
z_t &= z_{t-1} + \phi(k_t)
\end{aligned}
$$

**[The cost of the two forms](attention-4-linear-hybrid.md#one-update-per-token).** Softmax attention grows with the square of the length, linear attention with the length times the size of the memory.

$$
\begin{aligned}
\text{softmax attention:} &\quad O\big(N^2 \max(D, M)\big) \\
\text{linear attention:} &\quad O\big(N\,D\,M\big)
\end{aligned}
$$

**[Linformer](attention-4-linear-hybrid.md#linformer-keep-fewer-keys).** Two learned matrices mix the n keys and values into k rows, so each query compares with k rows and not n.

$$
\text{head} = \operatorname{softmax}\!\left(\frac{Q\,(E K)^\top}{\sqrt{d_k}}\right) (F V)
$$

**[Performer random features](attention-4-linear-hybrid.md#performer-softmax-from-random-directions).** Exp(q dot k) equals an average over random directions, so positive features phi(q) dot phi(k) estimate softmax scores.

$$
e^{\,q \cdot k} = \mathbb{E}_{\omega \sim \mathcal{N}(0, I)}\Big[\, e^{\,\omega \cdot q - \lVert q \rVert^2/2}\; e^{\,\omega \cdot k - \lVert k \rVert^2/2} \Big]
$$

**[Reading a mixed memory](attention-the-delta-rule.md#the-catch-a-fixed-size-memory-gets-confused).** Asking the memory with one key returns the wanted fact plus a part of every fact whose key overlaps.

$$
S\,k_i = \underbrace{v_i\,(k_i \cdot k_i)}_{\text{the fact you want}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{a bit of every other fact}}
$$

**[The capacity of a fixed memory](attention-the-delta-rule.md#the-catch-a-fixed-size-memory-gets-confused).** The typical error of a read grows with the square root of the number of facts divided by the key length.

$$
\text{relative error} \approx \sqrt{\frac{n - 1}{d}}
$$

**[The delta rule](attention-the-delta-rule.md#the-delta-rule-write-by-correcting).** Before writing, read what the memory says for the key, and write only a part of the gap to the new value.

$$
S_t = S_{t-1} + \beta_t \big(v_t - S_{t-1} k_t\big)\, k_t^\top
$$

**[A forget gate](attention-the-delta-rule.md#forget-gates-clearing-out-old-memories).** The whole memory is multiplied by a number between 0 and 1 before each write, so old facts fade.

$$
S_t = \alpha_t\, S_{t-1} + v_t k_t^\top, \qquad o_t = S_t\, q_t
$$

**[The delta rule as a gradient step](attention-the-delta-rule.md#every-rule-as-learning-while-reading).** One step of gradient descent on the squared error of the memory for the new key gives the delta rule.

$$
S_t = S_{t-1} - \beta_t\, (S_{t-1} k_t - v_t)\,k_t^\top
$$

**[The gated delta rule](attention-gated-deltanet-and-kda.md#gated-deltanet-correct-and-forget).** Fade the memory by alpha, then correct the value for the key by a part beta of the gap, then read with the query.

$$
\begin{aligned}
S_t &= \alpha_t\, S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

**[The two gates of Gated DeltaNet](attention-gated-deltanet-and-kda.md#where-α-and-β-come-from).** The writing strength is a sigmoid, and the forget gate is exp of a negative number, so both lie between 0 and 1.

$$
\begin{aligned}
\beta_t &= \sigma(b_t) \\
\alpha_t &= \exp\!\big(-e^{A}\, \operatorname{softplus}(a_t + c)\big)
\end{aligned}
$$

**[The delta rule as a sum](attention-gated-deltanet-and-kda.md#training-on-a-whole-text-at-once).** The memory after t tokens is a sum of corrected values times keys, and each corrected value depends only on earlier ones.

$$
\begin{aligned}
S_t &= \sum_{i \le t} u_i\, k_i^\top \\
u_t &= \beta_t \Big(v_t - \sum_{i < t} (k_i \cdot k_t)\, u_i\Big)
\end{aligned}
$$

**[Kimi Delta Attention](attention-gated-deltanet-and-kda.md#kimi-delta-attention-a-forget-rate-for-every-channel).** The same correction as Gated DeltaNet, but the forget gate is a vector, one speed for every channel of the key.

$$
\begin{aligned}
\tilde{S}_t &= S_{t-1}\, \operatorname{Diag}(\alpha_t) \\
S_t &= \tilde{S}_t + \beta_t\, \big(v_t - \tilde{S}_t\, k_t\big)\, k_t^\top \\
o_t &= S_t\, q_t
\end{aligned}
$$

**[The memory of a hybrid](attention-hybrid-models.md#how-much-memory-does-the-hybrid-save).** The attention layers grow with the number of tokens; the memory layers add a fixed amount.

$$
\begin{aligned}
\text{memory} = {} & \underbrace{L_{\text{attn}} \times 2 \times H_{kv} \times d_h}_{\text{attention}} \\
& \times \underbrace{n \times b_{\text{list}}}_{\text{grows}} \\
& + \underbrace{L_{\text{mem}} \times H \times d_k \times d_v}_{\text{memory layers}} \\
& \times \underbrace{b_{\text{mem}}}_{\text{fixed}}
\end{aligned}
$$

**[The break-even length](attention-hybrid-models.md#how-much-memory-does-the-hybrid-save).** The number of tokens at which one attention layer stores as much as one memory layer.

$$
n^{*} = \frac{H \times d_k \times d_v \times b_{\text{mem}}}{2 \times H_{kv} \times d_h \times b_{\text{list}}}
$$

**[A state-space model](attention-state-space-models.md#from-a-rule-in-time-to-a-rule-per-token).** A hidden state changes with its own decay A and the input through B; the output reads it through C.

$$
\begin{aligned}
x'(t) &= A\,x(t) + B\,u(t) \\
y(t) &= C\,x(t)
\end{aligned}
$$

**[Discretization with a held input](attention-state-space-models.md#from-a-rule-in-time-to-a-rule-per-token).** After a step of size Delta, the old state is multiplied by exp(Delta A) and the input by the matching factor.

$$
\begin{aligned}
x_t &= \bar{A}\, x_{t-1} + \bar{B}\, u_t \\
\bar{A} &= e^{\Delta A} \\
\bar{B} &= (\Delta A)^{-1}\big(e^{\Delta A} - I\big)\,\Delta B
\end{aligned}
$$

**[The S4 convolution](attention-state-space-models.md#s4-a-fixed-step-makes-a-convolution).** With fixed matrices, the output is the input convolved with one kernel K, which can be computed with an FFT.

$$
\begin{aligned}
y_t &= C\bar{B}\,u_t + C\bar{A}\bar{B}\,u_{t-1} \\
&\quad + C\bar{A}^2\bar{B}\,u_{t-2} + \cdots \\
K &= \big(C\bar{B},\; C\bar{A}\bar{B},\; C\bar{A}^2\bar{B}, \dots\big)
\end{aligned}
$$

**[Mamba with one number](attention-state-space-models.md#mamba-the-step-comes-from-the-token).** A token with a large step replaces the state with its input; a small step keeps the state.

$$
h_t = (1 - g_t)\, h_{t-1} + g_t\, x_t, \qquad g_t = \sigma(z_t)
$$

**[Mamba-2 as attention with decay](attention-state-space-models.md#mamba-2-a-state-space-model-is-linear-attention-with-a-decay).** The state update is linear attention with a forget gate, and its outputs are a masked grid of scores times a decay.

$$
\begin{aligned}
S_t &= a_t\, S_{t-1} + v_t k_t^\top \\
y_t &= S_t\, q_t = \sum_{i \le t} \big(a_{i+1} \cdots a_t\big)\, (q_t \cdot k_i)\, v_i
\end{aligned}
$$

**[The Titans memory](attention-state-space-models.md#test-time-training-a-larger-memory-that-learns).** Surprise with momentum updates the memory, and a forget rate lets old content decay.

$$
\begin{aligned}
M_t &= (1 - \alpha_t)\, M_{t-1} + S_t \\
S_t &= \eta_t\, S_{t-1} - \theta_t\, \nabla \ell(M_{t-1};\, x_t)
\end{aligned}
$$

**[Gated attention](attention-three-small-models.md#gated-attention-a-small-fix-for-softmax-attention).** A sigmoid gate computed from the token multiplies each number of a head's output, so a head can close itself.

$$
Y' = Y \odot \sigma(X W_\theta)
$$

**[Bits per byte](attention-three-small-models.md#result-1-predicting-text).** The average number of bits a model needs for each byte of a text it did not see; lower is better.

$$
\text{bits per byte} = -\frac{1}{N} \sum_{t=1}^{N} \log_2 p_t
$$

**[Bytes per token of a model](attention-what-models-use-now.md#how-to-read-the-table).** Only layers that keep every token count; each stores keys and values per head, or one latent with a position key.

$$
\begin{aligned}
\text{GQA layer} &= H_{kv} \times (d_k + d_v) \times 2 \\
\text{MLA layer} &= (d_c + d_r) \times 2
\end{aligned}
$$

**[Attention Residuals](attention-what-models-use-now.md#new-ideas-with-their-sources).** Each layer's input is a softmax mix of earlier layers' outputs, scored by one learned query per layer.

$$
\begin{aligned}
h_l &= \sum_{i=0}^{l-1} \alpha_{i \to l}\, v_i \\
\alpha_{i \to l} &= \frac{\exp\big(w_l^\top \operatorname{RMSNorm}(v_i)\big)}{\sum_{j=0}^{l-1} \exp\big(w_l^\top \operatorname{RMSNorm}(v_j)\big)}
\end{aligned}
$$

## Behind the proofs

**[Grid of scores](attention-maths-scores-and-softmax.md#matrices-many-dot-products-at-once).** Compares every query with every key in one matrix product.

$$
G = \frac{QK^\top}{\sqrt{d}}, \qquad s_{ij} = \frac{q_i \cdot k_j}{\sqrt{d}}
$$

**[Entropy](attention-maths-scores-and-softmax.md#entropy-how-spread-the-shares-are).** Measures how widely a list of shares is spread.

$$
\mathcal{H}(a) = -\sum_{j} a_j \ln a_j
$$

**[KL divergence](attention-maths-scores-and-softmax.md#entropy-how-spread-the-shares-are).** Measures how badly one list of shares fits another.

$$
D_{\mathrm{KL}}(p \,\|\, a) = \sum_j p_j \ln \frac{p_j}{a_j}
$$

**[Smooth maximum](attention-maths-scores-and-softmax.md#softmax-is-the-slope-of-a-smooth-maximum).** The log of the softmax total: a maximum without a corner.

$$
\operatorname{lse}(s) = \ln \sum_{l=1}^{n} e^{s_l}
$$

**[Slope of softmax](attention-maths-scores-and-softmax.md#the-slope-of-softmax).** How much share i moves when score j moves.

$$
\begin{gathered}
J_{ij} = \frac{\partial a_i}{\partial s_j} = a_i(\delta_{ij} - a_j), \\[6pt]
J = \operatorname{diag}(a) - a\,a^\top
\end{gathered}
$$

**[Variance of a score](attention-maths-scaling-and-gradients.md#how-far-a-random-sum-spreads).** Why the spread of a dot product grows with the root of its length, for independent numbers with mean 0 and variance 1.

$$
\begin{gathered}
\operatorname{Var}(q \cdot k) = d, \\[6pt]
\text{spread} = \sqrt{d}, \\[6pt]
\operatorname{Var}\!\left(\frac{q \cdot k}{\sqrt{d}}\right) = \frac{d}{(\sqrt{d})^2} = 1
\end{gathered}
$$

**[Backward through a product](attention-maths-scaling-and-gradients.md#what-the-training-signal-is).** Sends the training signal back through C = AB.

$$
\begin{gathered}
C = AB \quad\Longrightarrow\quad \\[6pt]
\bar{A} = \bar{C} B^\top, \qquad \bar{B} = A^\top \bar{C}
\end{gathered}
$$

**[Backward through softmax](attention-maths-scaling-and-gradients.md#the-full-backward-pass).** The signal of a score: its share times how far its word is from the average.

$$
\bar{G}_{ij} = a_{ij}\Big(\bar{A}_{ij} - \sum_l a_{il}\, \bar{A}_{il}\Big)
$$

**[Backward to the input](attention-maths-scaling-and-gradients.md#the-full-backward-pass).** Collects the signal that the layer passes on to the layer below.

$$
\bar{X} = \bar{Q} W_Q^\top + \bar{K} W_K^\top + \bar{V} W_V^\top
$$

**[Wavelength](attention-maths-position.md#many-hands-many-speeds).** After how many words one rotating pair repeats.

$$
\lambda_r = \frac{2\pi}{\theta_r} = 2\pi \cdot \text{base}^{2(r-1)/d}
$$

**[Singular value decomposition](attention-maths-memory-and-compute.md#the-best-note-by-hand).** Sorts a matrix into directions, from the most important to the least.

$$
B = \sum_{r} \sigma_r\, u_r v_r^\top, \qquad \sigma_1 \ge \sigma_2 \ge \dots \ge 0
$$

**[Where sparse attention pays](attention-maths-work-and-sparse.md#from-which-length-does-it-pay).** The text length above which the scout saves work.

$$
n > k \cdot \frac{c_L}{c_L - c_S} = 2048 \cdot \frac{9}{8} = 2304
$$

**[Kernel](attention-maths-linear-memory.md#scores-that-split-in-two).** A score that splits into one part from the query and one from the key.

$$
\operatorname{sim}(q, k) = \phi(q) \cdot \phi(k)
$$

**[Crosstalk](attention-maths-linear-memory.md#how-much-fits-in).** What a memory returns: the fact you want, and a part of every other fact.

$$
\begin{gathered}
S k_i = \sum_j v_j\,(k_j \cdot k_i) \\[6pt]
= \underbrace{v_i \lVert k_i \rVert^2}_{\text{the fact}} + \underbrace{\sum_{j \ne i} v_j\,(k_j \cdot k_i)}_{\text{crosstalk } \varepsilon}
\end{gathered}
$$

**[Delta rule as a projection](attention-maths-linear-memory.md#the-same-step-as-a-projection).** Clears one direction of the memory, then writes the new value there.

$$
S_t = S_{t-1}\big(I - \beta_t\, k_t k_t^\top\big) + \beta_t\, v_t k_t^\top
$$

**[The general form](attention-maths-linear-memory.md#one-equation-and-everything-that-follows-from-it).** Every attention design is a choice of weights and of what is stored.

$$
o_t = \sum_{j \le t} w_{tj}\; v_j
$$

This is the end of the section. [The attention page](/attention) shows the whole path again.

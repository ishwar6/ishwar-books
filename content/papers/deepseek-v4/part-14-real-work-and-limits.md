---
title: "Real Work, Real Limits"
description: "The last part: how DeepSeek-V4 was judged in writing, search, office work and code, which results luck could easily produce, and what the authors say is still missing."
part: 14
covers: "§5.4 with Tables 8 to 14 and Figures 11 to 15, §6, Appendices A and B"
date: 2027-01-01
tags: [deepseek, evaluation, agents, search, limits, llm]
---

Two cups of coffee stand in front of you, without names. You taste both. Which one is better? Or are they the same?

You need no list of right answers for this test. That makes it good for work where no single answer is right: a letter, a report, a plan. DeepSeek compared V4 with other models in such pairs. For office work, the paper says that human judges saw the answers without names. For writing and search, it does not say who judged, or whether the names were hidden.

<figure class="fig sketch"><svg viewBox="0 0 600 270" role="img" aria-label="A blind test. Two answers without names, A and B, go to a judge. The judge says A wins, a tie, or B wins."><path class="sk-f1" d="M52 60L158 60Q170 60 170 72L170 124Q170 136 158 136L52 136Q40 136 40 124L40 72Q40 60 52 60Z"/><path class="sk-l1" d="M49.8 58.6 C75.1 61, 94.5 60.7, 156.3 58.6 M51.4 59.8 C88 61, 126.8 61, 157.9 59.2 M158 60 C165.1 58.6, 169.7 63.7, 170.5 73.7 M158.7 60.6 C168.4 59.5, 170.5 63.7, 170.7 74.2 M170 73.9 C170.7 89.9, 171.3 104.3, 169.6 126 M169.3 72.1 C168.9 86.4, 170.1 99.2, 170.4 124.9 M170 124 C168.6 131.7, 165.1 135.9, 156.7 138.2 M171.3 124.6 C168.9 130.7, 163.5 137, 155.7 133.7 M158.2 135.5 C120.3 137.6, 79 135.8, 54.2 137.3 M157 137 C132.8 135.5, 106.3 135.9, 53 135.8 M52 136 C45.6 137.8, 42 131.5, 38.3 122.6 M53.5 134.3 C44.5 138.1, 39 133.1, 42.3 125.2 M39.6 125.7 C42.1 105, 41.7 91.4, 40.4 73.3 M39.5 122.9 C39.2 104, 39.7 85.8, 40.3 72.6 M40 72 C40.7 65.7, 44.5 58.4, 53.3 58 M40.8 73.6 C41.5 63.3, 44.8 60.8, 53.6 61.7 M52 60 C52 60, 52 60, 52 60 M52 60 C52 60, 52 60, 52 60"/><text class="sk-t" x="105" y="105.1" font-size="21" text-anchor="middle">answer A</text><path class="sk-f2" d="M52 166L158 166Q170 166 170 178L170 230Q170 242 158 242L52 242Q40 242 40 230L40 178Q40 166 52 166Z"/><path class="sk-l2" d="M52.9 167.9 C72.6 164.4, 96.1 165.3, 157.6 167.3 M51.8 165 C91.9 164.8, 130.3 166.4, 158.4 164.9 M158 166 C167.8 164.1, 170 168.7, 170.9 176.5 M157.8 166.4 C164.8 167.2, 168.8 170.7, 171.1 179.4 M170.3 176.1 C168.7 190.9, 170 203.3, 168 232 M170.3 178.3 C170.2 189.9, 169.4 200, 169 229.9 M170 230 C170.7 236, 164.6 244.1, 156.8 241.7 M171.1 228.5 C171.3 238.3, 165.7 242.1, 157.9 244 M156.6 242.4 C117 241.4, 74.8 243.2, 54.2 243.7 M158.6 243 C129.3 242.5, 98.4 242, 52 241.9 M52 242 C46.1 241.9, 42 235.9, 41.5 228.1 M50.3 240.4 C44.9 243.3, 39.9 238.9, 38.6 228.8 M38.6 228.5 C39.9 215.6, 40.7 198.8, 40.8 179.8 M40.2 229.5 C39.9 215, 39.2 201, 39.9 177.2 M40 178 C41.1 167.8, 45.6 165.1, 50.6 165.9 M41.2 178.9 C41.4 168.1, 43.1 164.4, 52 165.5 M52 166 C52 166, 52 166, 52 166 M52 166 C52 166, 52 166, 52 166"/><text class="sk-t" x="105" y="211.1" font-size="21" text-anchor="middle">answer B</text><text class="sk-t sk-b" x="105" y="34" font-size="21" text-anchor="middle">no names!</text><circle class="sk-f0" cx="300" cy="150" r="48"/><path class="sk-l0" d="M307.8 101.7 C315 102.5, 324 106.9, 330 112.3 C336 117.6, 341.4 125.7, 343.8 133.6 C346.2 141.4, 346 151.2, 344.5 159.3 C343 167.4, 339.9 175.8, 334.8 182.1 C329.8 188.5, 321.5 194.6, 314.3 197.5 C307.1 200.3, 299 201, 291.8 199.4 C284.7 197.8, 277.1 193.6, 271.3 188.1 C265.5 182.6, 259.5 174.3, 257 166.4 C254.6 158.6, 254.8 149.2, 256.4 141 C258 132.8, 261.9 123.5, 266.6 117.3 C271.4 111.2, 277.2 106.5, 285 104.1 C292.8 101.6, 308.1 102.4, 313.3 102.8 C318.4 103.1, 316.3 105.3, 316.2 106.2 M318.5 105.8 C325.1 108.2, 332.2 113.8, 336.8 120.6 C341.4 127.4, 344.9 138, 345.9 146.6 C346.8 155.3, 346.1 164.9, 342.5 172.4 C338.8 179.9, 330.9 187.1, 324.2 191.7 C317.5 196.3, 309.3 199.4, 302.2 199.9 C295.1 200.5, 288.2 198.5, 281.7 195.1 C275.1 191.6, 267.5 186.5, 263 179.4 C258.4 172.3, 255.4 160.6, 254.6 152.3 C253.8 144.1, 255.2 137, 258.2 130 C261.3 122.9, 266.8 114.8, 272.9 109.9 C279.1 105.1, 287.1 101.3, 295 100.6 C302.9 100, 316 104.9, 320.2 106 C324.4 107.1, 321 106.3, 320.4 107.2"/><text class="sk-t" x="300" y="157" font-size="21" text-anchor="middle">judge</text><path class="sk-l1" d="M174.4 97.6 C189.8 107.9, 206.4 114.1, 247.9 136.1 M176.6 97.6 C191.5 105.4, 207.8 113.4, 249.1 134.6"/><path class="sk-l1" d="M250.6 133.5 C247.6 134.6, 245.5 134.9, 236.8 135.3 M250.3 134.4 C247.3 134.7, 244.3 134.9, 236.9 135.3"/><path class="sk-l1" d="M250.1 134.6 C247.9 131.8, 247 130.1, 243.1 122.6 M249.7 134.1 C248.3 131.5, 246.4 128.4, 242.9 123.1"/><path class="sk-l2" d="M175.1 204.6 C191 195.2, 206.8 190.6, 251.9 169.2 M175.5 203.4 C196.7 195, 216.6 183.5, 250.5 167.8"/><path class="sk-l2" d="M249.2 167.8 C249.1 169.5, 246.4 173, 242.5 178.7 M250 168.3 C247.5 171.4, 245.8 174.6, 243.3 178.7"/><path class="sk-l2" d="M250.3 167.4 C247.1 168.2, 244.7 166.7, 237.1 167.6 M250.1 168 C246.1 167.8, 241.4 167.2, 236.8 166.6"/><path class="sk-f1" d="M452 50L558 50Q570 50 570 62L570 88Q570 100 558 100L452 100Q440 100 440 88L440 62Q440 50 452 50Z"/><path class="sk-l1" d="M451.7 51.6 C474.2 50.3, 495.6 47.8, 559.4 50.3 M452.7 49.2 C488.2 50.2, 524.8 51.1, 557.7 48.9 M558 50 C567.4 48.4, 567.8 53.5, 569.6 61.1 M559.9 48.5 C566.1 49.9, 570.1 52.9, 569.7 62.3 M568.3 60.3 C568.8 68.1, 571.5 75.3, 568.2 89.8 M569.4 61.5 C568.8 68, 569.5 73.7, 569.1 88.9 M570 88 C569.1 94.3, 565.4 101.9, 557.8 101.5 M570.1 87.3 C570 94.1, 567.9 97.7, 560.3 101.5 M557.4 98.6 C516.3 102.5, 478.5 101.7, 454.1 101.3 M558.1 100.9 C520.7 101.2, 482.3 100.3, 450.9 101 M452 100 C446.1 102, 441.8 93.9, 440.9 86.4 M450.7 98.9 C443.3 100.1, 442.3 95.3, 439.8 88.2 M439.3 87.2 C438.3 77.4, 439.8 68.8, 439.4 63.4 M439.3 88.2 C439.2 78.9, 440 68.5, 440.9 61.6 M440 62 C440 51.9, 444.9 50.4, 451.5 51.9 M440.3 61.6 C440.2 52.8, 444.8 49.4, 454.5 51.4 M452 50 C452 50, 452 50, 452 50 M452 50 C452 50, 452 50, 452 50"/><text class="sk-t" x="505" y="82.1" font-size="21" text-anchor="middle">A wins</text><path class="sk-l1" d="M350.4 150.4 C366.9 135.3, 383.2 119, 432.4 73.5 M353.1 150.5 C381.1 123.3, 410.8 96.4, 434.1 75.9"/><path class="sk-l1" d="M434.6 74.7 C433.4 77.1, 432.5 79.6, 430.2 87.9 M433.7 74.9 C433 79.7, 431.5 84.4, 430.5 87.7"/><path class="sk-l1" d="M434.1 74.3 C432.2 74.8, 429.4 75.7, 421.6 77.4 M433.9 74.6 C431.5 75.3, 428.6 76.3, 421.6 77.7"/><path class="sk-f0" d="M452 120L558 120Q570 120 570 132L570 158Q570 170 558 170L452 170Q440 170 440 158L440 132Q440 120 452 120Z"/><path class="sk-l0" d="M451.1 121.4 C472.8 122.7, 493.1 120.7, 555.9 122 M452 120.3 C475.8 119.7, 500.9 120.4, 557.3 120.1 M558 120 C565 120.8, 568.9 124, 571.1 131.5 M556.5 122 C566.8 121.7, 568.2 121.9, 571.5 134.3 M569.6 132.7 C568.7 140.4, 569.8 152.9, 570.5 159.7 M569 132.2 C569.9 137.9, 571.4 145.3, 570.3 157.2 M570 158 C568.3 166.6, 568 171.9, 558.3 170.3 M569.5 157.6 C569.4 165.5, 566.5 169, 558.9 168.8 M560 172.1 C528.7 169.6, 499.4 169.7, 454.1 168.9 M557.8 170.8 C528.1 170.5, 495.5 170.4, 451.5 169.3 M452 170 C443.8 168.6, 441.7 166.2, 440.6 158.7 M450.9 169.2 C445 172, 441 164.5, 440.4 158.8 M439.7 157.5 C439.6 152.9, 441.5 145.4, 441 131 M440 158.5 C440.7 147.2, 438.9 138.1, 439.1 132.9 M440 132 C441.7 124.1, 444.6 118.8, 454.1 120.8 M442 133.1 C439.7 123.1, 443.1 119.9, 453.2 122.4 M452 120 C452 120, 452 120, 452 120 M452 120 C452 120, 452 120, 452 120"/><text class="sk-t" x="505" y="152.1" font-size="21" text-anchor="middle">a tie</text><path class="sk-l0" d="M349.8 150.3 C369.8 149.2, 385 147.4, 433.3 145.3 M352.4 149.5 C371.6 148.8, 392.6 147.6, 433.8 144.8"/><path class="sk-l0" d="M434.3 144.7 C431.5 146.3, 430.4 147.9, 423.5 151.8 M434.3 145.3 C431.4 147.4, 428.6 149.2, 423.4 152.2"/><path class="sk-l0" d="M433.9 144.3 C431.9 143.4, 429 142.7, 423.2 139.4 M433.6 145 C430.7 143.5, 427.3 141.3, 422.7 138.7"/><path class="sk-f2" d="M452 190L558 190Q570 190 570 202L570 228Q570 240 558 240L452 240Q440 240 440 228L440 202Q440 190 452 190Z"/><path class="sk-l2" d="M450.4 191.2 C471.4 192.3, 495 190.7, 556.8 189.4 M451.4 189.3 C484.6 191.5, 517.2 191.8, 557 189 M558 190 C567 188.8, 570 194.4, 568.2 201.8 M557.5 191.1 C567.4 188.5, 571.4 196.1, 568.3 201.2 M570.8 200.6 C569.2 211.9, 568.7 220, 568.4 229.6 M570.8 202.9 C570.3 207.8, 570.3 214.8, 569.2 227.7 M570 228 C572 234.5, 566.2 241.8, 558.8 239 M569 228 C568.7 236.9, 565 240.3, 557.6 241.1 M558.2 241.2 C519.9 238.3, 482.3 239.3, 454.1 240.8 M557.5 240.8 C533.3 239.2, 508.6 239.9, 452 239.8 M452 240 C446 239.7, 441.5 234, 440.2 226.7 M451.2 239.5 C441.7 238.8, 439.7 233.6, 441 229.5 M440.1 227.8 C440.9 218.8, 438.8 211.5, 438.1 203 M440.6 228.8 C439.9 222.8, 440 216, 439.6 201.9 M440 202 C439 191.9, 444.3 191.7, 452.3 189.6 M439.3 200.3 C439.1 193.4, 446.4 190.4, 451.9 188.4 M452 190 C452 190, 452 190, 452 190 M452 190 C452 190, 452 190, 452 190"/><text class="sk-t" x="505" y="222.1" font-size="21" text-anchor="middle">B wins</text><path class="sk-l2" d="M353.6 150.1 C367.8 165.2, 386.4 177.8, 434.2 217 M351.8 150.7 C380.7 171.2, 407.2 192.6, 433.4 215.9"/><path class="sk-l2" d="M434.1 214.6 C432.1 214.8, 428.6 214.8, 421.6 213.4 M434.1 215 C429.6 214.5, 424.6 213.6, 421.1 213.6"/><path class="sk-l2" d="M433.7 214.2 C432.9 212.3, 432.5 210.6, 428.9 202.3 M434.2 214.7 C432.2 210.4, 430.7 206.1, 429.6 203"/></svg><figcaption>The blind test of the office tasks. The judge does not know which model wrote which answer.</figcaption></figure>

Each comparison has three possible ends: won, lost or tied. Here are the main results on one page:

<figure class="fig"><svg viewBox="0 0 720 328" role="img" aria-label="Six bars. Daily writing 63 won and 34 lost. Creative writing, following the wishes: 60 and 39. Creative writing, quality: 77 and 22. Hard writing 46 and 52. Search 28 won, 62 tied, 10 lost. Office work, both models in Max mode: 53 won, 10 tied, 37 lost."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">V4-Pro: won, tied, lost (percent)</text><text class="t-strong" x="20.0" y="66.0" text-anchor="start">daily writing</text><rect class="box-1" x="190.0" y="46.0" width="273.7" height="30.0" rx="4"/><text class="t-node" x="327.8" y="61.0" text-anchor="middle">63</text><rect class="box" x="465.7" y="46.0" width="12.3" height="30.0" rx="4"/><rect class="box-2" x="480.0" y="46.0" width="148.0" height="30.0" rx="4"/><text class="t-node" x="555.0" y="61.0" text-anchor="middle">34</text><text class="t-strong" x="20.0" y="108.0" text-anchor="start">creative: wishes</text><rect class="box-1" x="190.0" y="88.0" width="262.1" height="30.0" rx="4"/><text class="t-node" x="322.1" y="103.0" text-anchor="middle">60</text><rect class="box" x="454.1" y="88.0" width="2.0" height="30.0" rx="4"/><rect class="box-2" x="456.5" y="88.0" width="171.5" height="30.0" rx="4"/><text class="t-node" x="543.2" y="103.0" text-anchor="middle">39</text><text class="t-strong" x="20.0" y="150.0" text-anchor="start">creative: quality</text><rect class="box-1" x="190.0" y="130.0" width="338.9" height="30.0" rx="4"/><text class="t-node" x="360.4" y="145.0" text-anchor="middle">77</text><rect class="box" x="530.9" y="130.0" width="2.0" height="30.0" rx="4"/><rect class="box-2" x="531.7" y="130.0" width="96.3" height="30.0" rx="4"/><text class="t-node" x="580.8" y="145.0" text-anchor="middle">22</text><text class="t-strong" x="20.0" y="192.0" text-anchor="start">hard writing</text><rect class="box-1" x="190.0" y="172.0" width="200.0" height="30.0" rx="4"/><text class="t-node" x="291.0" y="187.0" text-anchor="middle">46</text><rect class="box" x="392.0" y="172.0" width="7.0" height="30.0" rx="4"/><rect class="box-2" x="401.0" y="172.0" width="227.0" height="30.0" rx="4"/><text class="t-node" x="515.5" y="187.0" text-anchor="middle">52</text><text class="t-strong" x="20.0" y="234.0" text-anchor="start">search</text><rect class="box-1" x="190.0" y="214.0" width="121.8" height="30.0" rx="4"/><text class="t-node" x="251.9" y="229.0" text-anchor="middle">28</text><rect class="box" x="313.8" y="214.0" width="268.6" height="30.0" rx="4"/><text class="t-node" x="449.1" y="229.0" text-anchor="middle">62</text><rect class="box-2" x="584.4" y="214.0" width="43.6" height="30.0" rx="4"/><text class="t-node" x="607.2" y="229.0" text-anchor="middle">10</text><text class="t-strong" x="20.0" y="276.0" text-anchor="start">office, Max</text><rect class="box-1" x="190.0" y="256.0" width="231.2" height="30.0" rx="4"/><text class="t-node" x="306.6" y="271.0" text-anchor="middle">53</text><rect class="box" x="423.2" y="256.0" width="42.0" height="30.0" rx="4"/><text class="t-node" x="445.2" y="271.0" text-anchor="middle">10</text><rect class="box-2" x="467.2" y="256.0" width="160.8" height="30.0" rx="4"/><text class="t-node" x="548.6" y="271.0" text-anchor="middle">37</text><text class="t-note" x="190.0" y="314.0" text-anchor="start">blue: won   grey: tied   orange: lost</text></svg><figcaption>Five tests against four rivals: Gemini 3.1 Pro in daily and creative writing, Opus 4.5 in hard writing, V3.2 in search, Opus 4.6 in office work. Creative writing was judged twice, so it has two bars.</figcaption></figure>

All these tests were made by DeepSeek itself. A test of code comes later. It has no pairs: it gives the share of solved tasks.

## Writing in Chinese {§5.4.1}

> [!PAPER] · §5.4.1 · page 41
> [![Daily writing](/img/papers/deepseek-v4/p14-writing.png)](/img/papers/deepseek-v4/p14-writing.png)
>
> **What it says:** V4-Pro beats Gemini 3.1 Pro "with an overall win rate of 62.7% versus 34.1%".
>
> **What it means:**
>
> The tasks are everyday ones: reports, e-mails, notices, speeches. The authors give a reason. Gemini sometimes follows its own style more than the wish of the user. (The counts in the next box give 62.6498...%. Rounded once, that is 62.6%. Table 12 prints 62.65%.)

> [!PAPER] · Table 12 · page 57
> [![All kinds of daily writing](/img/papers/deepseek-v4/p14-table12.png)](/img/papers/deepseek-v4/p14-table12.png)
>
> **What it says:** the "Comparative Analysis of DeepSeek-V4-Pro and Gemini-3.1-Pro in Chinese Functional Writing", with 3,170 comparisons.
>
> **What it means:**
>
> Read the column with the number sign first. Reports have 527 comparisons, so their 66% rests on many cases. Some rows have only 1 or 3. The "100%" for spoken congratulations is one single win.

> [!PAPER] · Table 13 · page 58
> [![Creative writing](/img/papers/deepseek-v4/p14-table13.png)](/img/papers/deepseek-v4/p14-table13.png)
>
> **What it says:** two questions for each text, "Instruction Following" and "Writing Quality".
>
> **What it means:**
>
> V4-Pro wins 60.0% in the first and 77.5% in the second. Song lyrics go the other way: there it followed the wishes better in only 8 of 30 cases. It also lost this question in two other small rows, 11 to 12 and 2 to 4.

> [!NOTE]
> We added up each row of these tables. In Table 13, three rows do not fit. They print 836, 662 and 410 comparisons, but the counts give 832, 661 and 406. The percentages and the total follow the counts. So this is a small slip and changes nothing.

Now the harder tasks, with many wishes at once or several rounds:

> [!PAPER] · Table 14 · page 58
> [![Hard writing tasks](/img/papers/deepseek-v4/p14-table14.png)](/img/papers/deepseek-v4/p14-table14.png)
>
> **What it says:** the rival is now Opus 4.5, in "Complex Instruction Following and Multi-Turn Writing".
>
> **What it means:**
>
> V4-Pro won 90 times and lost 102 times. The paper says openly that Opus 4.5 keeps an advantage here.

## Could a coin do this?

Before we go on, we need a tool. A gap of 90 to 102 is small. Is it a real difference, or luck?

First leave out the ties. They favour nobody. Daily writing then has $$1{,}986 + 1{,}081 = 3{,}067$$ decisions, and V4-Pro won 65% of them.

Now imagine that each decision is the toss of a fair coin. One toss does not know about the others, and each model wins with chance one half. With $$n$$ decisions, the chance for exactly $$k$$ wins is

$$
P(k) = \binom{n}{k} \left(\frac{1}{2}\right)^n
$$

The first factor counts the ways to place $$k$$ wins among $$n$$ decisions. The second is the chance of each single way. Add up all results that are at least as far from half as the real one. If the sum is large, a coin does this often.

**By hand**, with a small case. Ten decisions, 8 wins. As far or farther from 5 are 8, 9 and 10, and also 0, 1 and 2. Eight wins leave two losses, and two losses can stand in $$10 \times 9 / 2 = 45$$ places. One loss can stand in 10 places.

Ten wins have only one way. The other side is the same. Each way has the chance $$1 / 2^{10} = 1 / 1{,}024$$. So we get:

$$
\frac{(45 + 10 + 1) + (1 + 10 + 45)}{1{,}024} = \frac{112}{1{,}024} \approx 11\%
$$

You can also let all 1,024 ways fall through a board of pegs:

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v4_coin"></div><figcaption>Ten tosses are ten rows of pegs, and each ball is one of the 1,024 ways. Pink balls are as far from five wins as the real result, or farther. Try 7, 8 and 9 wins.</figcaption></figure>

So even 8 of 10 is weak evidence. Now the real numbers:

[![Terminal: the sums of the tables, and the chance of a coin](/img/papers/deepseek-v4/v4_part14_wins-run.png)](/img/papers/deepseek-v4/v4_part14_wins-run.png)

<figure class="fig sketch"><svg viewBox="0 0 600 240" role="img" aria-label="Left, 27 tosses of a coin can easily give 16 to 11. Right, 3,067 tosses almost never give 1,986 to 1,081."><text class="sk-t sk-b" x="150" y="36" font-size="22" text-anchor="middle">27 decisions</text><text class="sk-t sk-b" x="450" y="36" font-size="22" text-anchor="middle">3,067 decisions</text><path class="sk-f1" d="M62 60L157 60Q169 60 169 72L169 100Q169 112 157 112L62 112Q50 112 50 100L50 72Q50 60 62 60Z"/><path class="sk-l1" d="M59.8 58.6 C82.9 60.9, 100.1 60.6, 155.3 58.6 M61.4 59.8 C94.2 60.9, 129.1 60.9, 156.9 59.2 M157 60 C164.1 58.6, 168.7 63.7, 169.5 73.7 M157.7 60.6 C167.4 59.5, 169.5 63.7, 169.7 74.2 M169 73.9 C169.6 82.5, 170.2 89.5, 168.6 102 M168.3 72.1 C168.1 80, 169.4 86.3, 169.4 100.9 M169 100 C167.6 107.7, 164.1 111.9, 155.7 114.2 M170.3 100.6 C167.9 106.7, 162.5 113, 154.7 109.7 M157.2 111.5 C123.3 113.5, 86.1 111.7, 64.2 113.3 M156 113 C134.4 111.6, 110.6 112, 63 111.8 M62 112 C55.6 113.8, 52 107.5, 48.3 98.6 M63.5 110.3 C54.5 114.1, 49 109.1, 52.3 101.2 M49.6 101.7 C52.1 89, 51.7 83.3, 50.4 73.3 M49.5 98.9 C49.4 88.9, 49.9 79.5, 50.3 72.6 M50 72 C50.7 65.7, 54.5 58.4, 63.3 58 M50.8 73.6 C51.5 63.3, 54.8 60.8, 63.6 61.7 M62 60 C62 60, 62 60, 62 60 M62 60 C62 60, 62 60, 62 60"/><text class="sk-t" x="109.5" y="92.8" font-size="20" text-anchor="middle">16</text><path class="sk-f2" d="M181 60L238 60Q250 60 250 72L250 100Q250 112 238 112L181 112Q169 112 169 100L169 72Q169 60 181 60Z"/><path class="sk-l2" d="M181.9 61.9 C191.8 58.8, 205.5 59.7, 237.6 61.3 M180.8 59 C202.7 59.1, 222.9 60.7, 238.4 58.9 M238 60 C247.8 58.1, 250 62.7, 250.9 70.5 M237.8 60.4 C244.8 61.2, 248.8 64.7, 251.1 73.4 M250.3 70.1 C248.5 79.2, 249.8 85.9, 248 102 M250.3 72.3 C250.1 78.6, 249.4 83.4, 249 99.9 M250 100 C250.7 106, 244.6 114.1, 236.8 111.7 M251.1 98.5 C251.3 108.3, 245.7 112.1, 237.9 114 M236.6 112.4 C216.1 111.6, 192.9 113.4, 183.2 113.7 M238.6 113 C222.9 112.6, 205.5 112.1, 181 111.9 M181 112 C175.1 111.9, 171 105.9, 170.5 98.1 M179.3 110.4 C173.9 113.3, 168.9 108.9, 167.6 98.8 M167.6 98.5 C169 92.6, 169.8 82.9, 169.8 73.8 M169.2 99.5 C169 91.8, 168.3 84.5, 168.9 71.2 M169 72 C170.1 61.8, 174.6 59.1, 179.6 59.9 M170.2 72.9 C170.4 62.1, 172.1 58.4, 181 59.5 M181 60 C181 60, 181 60, 181 60 M181 60 C181 60, 181 60, 181 60"/><text class="sk-t" x="209.5" y="92.8" font-size="20" text-anchor="middle">11</text><path class="sk-f1" d="M362 60L468 60Q480 60 480 72L480 100Q480 112 468 112L362 112Q350 112 350 100L350 72Q350 60 362 60Z"/><path class="sk-l1" d="M361.7 60.7 C384.4 58.6, 403.3 60.7, 468.9 59.5 M362.2 60.4 C403.5 59.4, 446 60.4, 468.9 60.9 M468 60 C476.1 62, 480.3 66.1, 481.3 71.7 M467 60.1 C476.2 57.9, 482.1 65.7, 481.6 72.7 M480.6 70.7 C480.8 81.6, 478.5 93.5, 480.8 102 M479 72.5 C480.4 82.8, 479.8 93.8, 479.9 98.9 M480 100 C478.3 108.8, 474.2 111.8, 466.9 113.6 M481 100.8 C478.6 109.9, 477.9 111.2, 470.1 113.3 M469.5 113.3 C444.9 112.1, 422.9 113, 364.2 109.8 M468 113 C435.9 111.2, 402.7 112, 361.1 112.1 M362 112 C352.3 110, 352 108.6, 350.4 102 M361.4 110.4 C355.4 112.5, 350.8 108.7, 350.1 101.5 M351.9 99.7 C348 91.9, 350 86.9, 351.2 69.9 M350.9 100.2 C350.5 89, 350.8 78.2, 349.5 72.1 M350 72 C351.5 62.4, 352.2 59.8, 362.4 61.8 M351.7 72.2 C351.2 66, 356.5 61.1, 360.4 62.2 M362 60 C362 60, 362 60, 362 60 M362 60 C362 60, 362 60, 362 60"/><text class="sk-t" x="415" y="92.8" font-size="20" text-anchor="middle">1,986</text><path class="sk-f2" d="M492 60L538 60Q550 60 550 72L550 100Q550 112 538 112L492 112Q480 112 480 100L480 72Q480 60 492 60Z"/><path class="sk-l2" d="M490.4 59.6 C499.9 62.4, 510.8 61.4, 535.9 62.1 M492.6 59.6 C501.2 59.5, 511.5 59.8, 537.1 60.6 M538 60 C544.4 61.5, 550.6 65.1, 551.7 72.8 M536.1 59.9 C547.7 59.6, 550.4 61.7, 552 71.9 M550.9 71.2 C548 78.3, 550.8 89.9, 549.1 102 M550 72.6 C549.2 81.3, 551.1 90.9, 550.7 100.2 M550 100 C550.3 107.2, 548.1 114, 537 111 M550.9 98.7 C550.9 106.5, 545 110.2, 537.2 112.7 M537.9 114.1 C525.8 110.1, 516.9 110.1, 494.2 110.3 M537.3 113 C523.2 112.1, 506.4 112.1, 492.3 112.2 M492 112 C482.8 112.4, 481.9 107, 479.2 101.5 M492.6 110.5 C485.8 111.7, 481.8 108.5, 481.5 99.2 M480.9 100.8 C481.1 95.5, 479.9 86.5, 481.6 70.4 M479.4 100.8 C481.1 91.9, 480.2 83.1, 479 73 M480 72 C482 63, 483.2 60.5, 494.2 59.3 M482.1 71.5 C481.1 64.8, 484.8 58.7, 493.9 59.9 M492 60 C492 60, 492 60, 492 60 M492 60 C492 60, 492 60, 492 60"/><text class="sk-t" x="515" y="92.8" font-size="20" text-anchor="middle">1,081</text><text class="sk-t sk-cbad" x="150" y="156" font-size="21" text-anchor="middle">a coin does this often</text><text class="sk-t sk-c3" x="450" y="156" font-size="21" text-anchor="middle">a coin: almost never</text><text class="sk-t" x="300" y="212" font-size="20" text-anchor="middle">the shares look alike, the evidence does not</text></svg><figcaption>Left, an invented example with 59% wins. Right, daily writing with 65%. The shares look alike, but only the right one is strong evidence against luck.</figcaption></figure>

In the last column, 9e-61 means $$9 \times 10^{-61}$$: a zero, a point, 60 more zeros, and then a 9. This is the chance for daily writing. That is extremely strong evidence against a fair coin. For 90 to 102, a coin gives this gap or a larger one in 43% of cases. So this table does not settle who is better.

> [!WARNING] What this test does not show
> It treats each decision as independent and fair. But one judge may decide many cases, and DeepSeek chose the tasks. The sum says only how easily luck could make such a gap. It cannot find a bias.

## Search {§5.4.2}

> [!PAPER] · §5.4.2 · page 42
> [![Search against V3.2](/img/papers/deepseek-v4/p14-search.png)](/img/papers/deepseek-v4/p14-search.png)
>
> **What it says:** V4-Pro "outperforms DeepSeek-V3.2 by a substantial margin". But V3.2 "remains relatively competitive" in some tasks.
>
> **What it means:**
>
> In this test, both models answer questions with pages from the web.

> [!PAPER] · Table 11 · page 55
> [![The search test in detail](/img/papers/deepseek-v4/p14-table11.png)](/img/papers/deepseek-v4/p14-table11.png)
>
> **What it says:** the "Comparative Evaluation of DeepSeek-V4-Pro and DeepSeek-V3.2 on Search Q&A Tasks".
>
> **What it means:**
>
> Look at the ties: 588 of 956, or 61.5%. In most cases neither answer was judged better. In the others, V4 won 269 to 99. Both facts belong together.

Table 11 is about plain retrieval, the way that DeepSeek's app searches without thinking. With thinking, V4 searches in another way. It sends a question, reads, and asks again, like a person. This is agentic search.

> [!PAPER] · Table 9 · page 55
> [![An agent against plain retrieval](/img/papers/deepseek-v4/p14-table9.png)](/img/papers/deepseek-v4/p14-table9.png)
>
> **What it says:** "Agentic Search vs. Retrieval Augmented Search for DeepSeek-V4-Pro".
>
> **What it means:**
>
> In plain retrieval (RAG), the model answers from pages that were found for it. The agent can search and open pages again and again. It wins 61.7% and loses 18.3%. On hard questions without one right answer, it even wins 68.5%.

> [!PAPER] · Table 10 · page 55
> [![What the two ways cost](/img/papers/deepseek-v4/p14-table10.png)](/img/papers/deepseek-v4/p14-table10.png)
>
> **What it says:** the agent makes 16.2 tool calls on average, and most of them run at the same time.
>
> **What it means:**
>
> The text calls it "only marginally more expensive". Do the sum: $$13{,}649 / 10{,}453 \approx 1.31$$ and $$1{,}526 / 1{,}308 \approx 1.17$$. So the agent reads 31% more tokens, and it writes 17% more.

## Office work {§5.4.3}

> [!PAPER] · §5.4.3 · page 42
> [![Thirty tasks for office workers](/img/papers/deepseek-v4/p14-office.png)](/img/papers/deepseek-v4/p14-office.png)
>
> **What it says:** the test has "30 advanced Chinese professional tasks", and "human evaluations" decide.
>
> **What it means:**
>
> The tasks come from 13 fields, such as finance, law and teaching. The model works with a few tools and hands in a finished document. The rival is Opus 4.6. Both models ran at their highest effort, called Max.

> [!PAPER] · Figures 11 and 12 · page 43
> [![Wins and points in office work](/img/papers/deepseek-v4/p14-figure11.png)](/img/papers/deepseek-v4/p14-figure11.png)
>
> **What it says:** left is the "Win-rate comparison", right are the "Detailed dimension scores".
>
> **What it means:**
>
> V4-Pro-Max won 53%, tied 10% and lost 37%. The paper adds wins and ties and speaks of 63% without a loss. On the right, be careful: the axis starts at 70, so small gaps look large.

Can we use our tool? Not directly, because the paper does not print how many judgments there were, or how it combined them. One decision for each of the 30 tasks does not fit. Even in whole percent, the 55%, 8% and 37% for analysis need at least 38 decisions, if each counts the same.

So take an invented example. With 30 decisions, 16 wins, 3 ties and 11 losses would give the same 53%, 10% and 37% in whole percent. A coin gives 16 to 11, or a larger gap, in 44% of cases. With the same shares and more independent decisions, the evidence would usually be stronger. The result is good news for V4, but we cannot say how sure it is.

The paper also names weak points. V4 sometimes misses a wish about the format. It is less good at short summaries, and its slides could look better. You can judge with your own eyes:

> [!PAPER] · Figure 13 · page 43
> [![A plan for a tea brand and a metro](/img/papers/deepseek-v4/p14-figure13.png)](/img/papers/deepseek-v4/p14-figure13.png)
>
> **What it says:** a task "which requires drafting a joint marketing proposal".
>
> **What it means:**
>
> The model made a set of slides, with a calendar and a budget.

> [!PAPER] · Figure 14 · page 56
> [![A comparison of two ways to invest](/img/papers/deepseek-v4/p14-figure14.png)](/img/papers/deepseek-v4/p14-figure14.png)
>
> **What it says:** a task "that requires comparing two regular investment strategies".
>
> **What it means:**
>
> The report has tables and charts. Only some of its pages are shown.

> [!PAPER] · Figure 15 · page 56
> [![A report about Nobel Prizes](/img/papers/deepseek-v4/p14-figure15.png)](/img/papers/deepseek-v4/p14-figure15.png)
>
> **What it says:** a task "which requires researching 2020-2025 Nobel Science Prizes".
>
> **What it means:**
>
> Here the model had to search first, then count, then write. All three examples were chosen by the authors.

## Code {§5.4.4}

> [!PAPER] · Table 8 · page 44
> [![Coding tasks from DeepSeek's own work](/img/papers/deepseek-v4/p14-table8.png)](/img/papers/deepseek-v4/p14-table8.png)
>
> **What it says:** from about 200 tasks of its own engineers, "30 tasks are retained as the evaluation set". V4-Pro-Max solves 67%.
>
> **What it means:**
>
> The tasks are real ones: new features, bugs, clean-ups. Opus 4.5 has 70%, and 73% with thinking. Opus 4.6 with thinking has 80%.

<figure class="fig"><svg viewBox="0 0 720 262" role="img" aria-label="Bars, worked out from the percentages: Haiku 4.5 solved 4, Sonnet 4.5 14, V4-Pro-Max 20, Opus 4.5 21, Opus 4.5 with thinking 22, Opus 4.6 with thinking 24."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Solved coding tasks of 30, worked out from the percentages</text><text class="t-strong" x="20.0" y="63.0" text-anchor="start">Haiku 4.5</text><path class="s4" d="M210,46H278Q282,46 282,50V66Q282,70 278,70H210Z"/><text class="t-strong" x="294.0" y="63.0" text-anchor="start">4</text><text class="t-strong" x="20.0" y="97.0" text-anchor="start">Sonnet 4.5</text><path class="s4" d="M210,80H458Q462,80 462,84V100Q462,104 458,104H210Z"/><text class="t-strong" x="474.0" y="97.0" text-anchor="start">14</text><text class="t-strong" x="20.0" y="131.0" text-anchor="start">V4-Pro-Max</text><path class="s1" d="M210,114H566Q570,114 570,118V134Q570,138 566,138H210Z"/><text class="t-strong" x="582.0" y="131.0" text-anchor="start">20</text><text class="t-strong" x="20.0" y="165.0" text-anchor="start">Opus 4.5</text><path class="s4" d="M210,148H584Q588,148 588,152V168Q588,172 584,172H210Z"/><text class="t-strong" x="600.0" y="165.0" text-anchor="start">21</text><text class="t-strong" x="20.0" y="199.0" text-anchor="start">Opus 4.5, thinking</text><path class="s4" d="M210,182H602Q606,182 606,186V202Q606,206 602,206H210Z"/><text class="t-strong" x="618.0" y="199.0" text-anchor="start">22</text><text class="t-strong" x="20.0" y="233.0" text-anchor="start">Opus 4.6, thinking</text><path class="s4" d="M210,216H638Q642,216 642,220V236Q642,240 638,240H210Z"/><text class="t-strong" x="654.0" y="233.0" text-anchor="start">24</text></svg><figcaption>The same table in tasks. The paper prints only percentages, so these counts are ours. They hold if each of the 30 tasks counts once, as solved or not. V4-Pro-Max and Opus 4.5 are then one task apart.</figcaption></figure>

DeepSeek also asked 85 of its own developers and researchers, who all used V4-Pro for code in their daily work. Is it ready to be their main model for code? 52% said yes, 39% leaned toward yes, and fewer than 9% said no.

These numbers do not quite fit 85 people. 52% and 39% are 44 and 33 people, and the other 8 would be 9.4%. The paper does not explain this.

The people asked also saw simple mistakes, and sometimes too much thinking. Remember who was asked: the makers of the model.

## What is still open {§6}

> [!PAPER] · §6 · page 44
> [![What the authors are not happy with](/img/papers/deepseek-v4/p14-limits.png)](/img/papers/deepseek-v4/p14-limits.png)
>
> **What it says:** many kept parts "made the architecture relatively complex". And the principles behind two training tricks "remain insufficiently understood".
>
> **What it means:**
>
> This is honest. V4 has many parts, and not all may be needed. The authors want to make the next version simpler.
>
> The two tricks fight a danger in training: the error can suddenly jump. Anticipatory Routing picks the experts with slightly older weights. SwiGLU Clamping cuts off extreme values inside the experts. Both helped in practice, but the authors do not yet fully understand why.

> [!PAPER] · §6 · page 45
> [![What comes next](/img/papers/deepseek-v4/p14-next.png)](/img/papers/deepseek-v4/p14-next.png)
>
> **What it says:** the plans include "more sparse embedding modules", "low-latency architectures" and "multimodal capabilities".
>
> **What it means:**
>
> In plain words: look up more and compute less, answer faster, and understand pictures too. The V4 of this paper reads only text.

Appendix A has the list of authors and a word of thanks. Appendix B holds Tables 9 to 14 and Figures 14 and 15, which you have just seen.

> [!TIP] Try it yourself
> A new model wins 5 of 5 comparisons. How often does a fair coin give a result that is this far from half?

<details><summary>The answer</summary>

All five heads or all five tails: $$2 \times (1/2)^5 = 1/16 \approx 6\%$$. Impressive, but still weak evidence.

</details>

> [!TAKEAWAYS]
> - In daily Chinese writing, V4-Pro clearly beats Gemini 3.1 Pro. In hard tasks it won 90 times and lost 102 times to Opus 4.5, too close to settle who is better.
> - In search, V4 beats V3.2 by 269 to 99, but 588 comparisons were ties.
> - In office work V4-Pro-Max won 53% and lost 37% against Opus 4.6 Max. The paper gives no number of judgments, so we cannot work out how easily luck could give this gap.
> - In code V4-Pro-Max solved 67% of 30 tasks. Opus 4.5 solved 70%, and Opus 4.6 with thinking 80%.
> - The authors say that the design is complex, and that two of its tricks are not yet fully understood.

## Check yourself

<details><summary>Why is 59% of 27 decisions weaker evidence than 65% of 3,067?</summary>

With few decisions, luck moves the share a lot. A coin gives 16 to 11, or a larger gap, in 44% of cases. For 1,986 to 1,081, the chance is far below one in a billion.

</details>

<details><summary>What does "63% without a loss" hide?</summary>

It adds 10% ties to 53% wins. Both numbers should be given.

</details>

<details><summary>V4 beats V3.2 in search by 269 to 99. Which number is missing in this sentence?</summary>

The 588 ties. In 61.5% of all cases neither answer was judged better.

</details>

That was the last part. You now know how V4 reads a million tokens. It makes short cards of the whole text, and keeps the newest pages in full beside them. It has many helpers, and only a few work at a time. Go back to [the front page](index.md) and look at the map again. It should look like a story now.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 606" role="group" aria-label="Mind map: Real work"><path class="sk-f0" d="M264 263L336 263Q352 263 352 279L352 327Q352 343 336 343L264 343Q248 343 248 327L248 279Q248 263 264 263Z"/><path class="sk-l0" d="M264.3 261.1 C280.5 261.1, 294.3 262.2, 337 262.4 M263.6 261.9 C279.2 262.2, 293.2 263.5, 337.1 263.3 M336 263 C347.4 264.3, 350.6 269.3, 352.7 277.3 M335.3 260.8 C346 263, 352 270.3, 353 277 M351.2 279.1 C353.7 291.2, 354 304.4, 354.1 328.8 M352.2 279 C350.9 292.8, 352.2 308.3, 351.4 327.2 M352 327 C352.7 335.5, 344.7 342.7, 336.2 341.4 M351.6 328.7 C354.1 335.5, 345 342.9, 334.7 342.5 M335.2 344.2 C318.4 342, 298.6 343, 266.1 341.4 M336.4 343.8 C318.3 344.4, 298.8 343, 264.5 342.1 M264 343 C252.6 343.6, 249.7 339.5, 249.7 328.2 M266.2 342.1 C253.9 340.7, 248.1 336.3, 247 325.1 M248.7 325.3 C249.8 312.4, 250.6 302.9, 248.6 277.5 M247.3 326.9 C247.9 312.3, 247.4 300.2, 247.6 279 M248 279 C249.3 267.9, 252.9 261.1, 264.4 261.9 M249.6 280.9 C247.8 268.6, 254.1 265.3, 261.7 262.7 M264 263 C264 263, 264 263, 264 263 M264 263 C264 263, 264 263, 264 263"/><text class="sk-t sk-b" x="300" y="297.1" font-size="19.5" text-anchor="middle">Real</text><text class="sk-t sk-b" x="300" y="322.1" font-size="19.5" text-anchor="middle">work</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="196.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 283.0C242 283.0 242 28.5 236 28.5"/><path class="sk-l3" d="M248 284.6C242 284.6 242 30.1 236 30.1"/><path class="sk-f3" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l3" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">Chinese writing</text><g class="mm-n"><path class="sk-l3" d="M7.9 54.9 C7 79.6, 9.3 108, 6.6 191.3 M6.8 52 C6.1 103.3, 5.2 155.7, 7.4 188.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">daily writing: 63%</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">won against Gemini</text><text class="sk-t" x="20" y="128" font-size="19.5" text-anchor="start">3.1 Pro</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">hard writing: 90 won,</text><text class="sk-t" x="20" y="187" font-size="19.5" text-anchor="start">102 lost to Opus 4.5</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="230.0" width="234" height="171.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 303.0C242 303.0 242 250.5 236 250.5"/><path class="sk-l1" d="M248 304.6C242 304.6 242 252.1 236 252.1"/><path class="sk-f1" d="M11 230L223 230Q233 230 233 240L233 261Q233 271 223 271L11 271Q1 271 1 261L1 240Q1 230 11 230Z"/><path class="sk-l1" d="M10.7 230.7 C54.5 229, 94.8 230.8, 223.8 229.5 M11.2 230.4 C94.1 229.6, 178 230.5, 223.8 230.8 M223 230 C229.8 232, 233.3 235.4, 234.3 239.7 M222 230.1 C229.9 227.9, 235.1 235.1, 234.6 240.7 M233.6 238.7 C233.8 247, 231.4 256.4, 233.8 263 M232 240.5 C233.5 248.1, 232.9 256.6, 232.9 259.9 M233 261 C231.3 268.5, 227.8 270.8, 221.9 272.6 M234 261.8 C231.6 269.6, 231.5 270.2, 225.1 272.3 M224.3 272.1 C177.5 272.1, 132.9 272.9, 12.9 269.1 M223 271.9 C157.7 270.2, 91.6 270.9, 10.2 271.1 M11 271 C2.6 269, 3 268.3, 1.4 263 M10.4 269.4 C5.7 271.5, 1.8 268.4, 1.1 262.5 M2.9 260.7 C-0.9 254.7, 1.1 251.5, 2.2 237.9 M1.9 261.2 C1.5 252.8, 1.8 244.7, 0.5 240.1 M1 240 C2.5 231.7, 2.5 229.8, 11.4 231.8 M2.7 240.2 C2.2 235.3, 6.8 231.1, 9.4 232.2 M11 230 C11 230, 11 230, 11 230 M11 230 C11 230, 11 230, 11 230"/><text class="sk-t sk-b" x="117" y="257.1" font-size="19.5" text-anchor="middle">Search</text><g class="mm-n"><path class="sk-l1" d="M5.4 274.6 C6.7 299.2, 8.5 320.6, 4.9 389.1 M7.6 274.6 C7.4 298, 7.9 322.2, 6.1 387.6"/><text class="sk-t" x="20" y="300" font-size="19.5" text-anchor="start">better than V3.2, but</text><text class="sk-t" x="20" y="325" font-size="19.5" text-anchor="start">62% ties</text><text class="sk-t" x="20" y="359" font-size="19.5" text-anchor="start">an agent beats plain</text><text class="sk-t" x="20" y="384" font-size="19.5" text-anchor="start">retrieval</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="427.0" width="234" height="171.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 323.0C242 323.0 242 447.5 236 447.5"/><path class="sk-l2" d="M248 324.6C242 324.6 242 449.1 236 449.1"/><path class="sk-f2" d="M11 427L223 427Q233 427 233 437L233 458Q233 468 223 468L11 468Q1 468 1 458L1 437Q1 427 11 427Z"/><path class="sk-l2" d="M12.4 425.6 C53.9 427.2, 97.6 427.4, 222.3 427.3 M11.8 427.9 C61.6 426.1, 111.5 425.8, 222.6 427.3 M223 427 C230.8 428, 233.8 430.4, 235 439 M224.7 426.7 C227.7 428.3, 231.6 429.1, 235.5 436.1 M234.2 436.8 C233.4 442.8, 232.5 448.1, 234.9 459.9 M234 437.8 C233.2 443, 233 449.1, 232.3 457.2 M233 458 C230.9 466.7, 231.3 467.8, 222.2 468.9 M233.7 459 C231.3 464.8, 230.8 470.4, 224.4 468 M221.6 466.8 C166.1 471.9, 114.2 471.2, 12.9 467 M223.8 468.8 C141.5 469, 61.4 468.2, 10.4 468.3 M11 468 C3.7 466.5, 2.9 466.4, -1 458.9 M12.7 466.6 C6.6 466.9, -1.3 465, -1.2 459.8 M0.9 460 C0 449.8, 0 442.6, 3 435.9 M1.2 457.2 C0.3 454.3, 0.5 449, 1.8 436.7 M1 437 C-1 429.8, 4.6 428.2, 10.5 428.2 M-0.9 435.8 C1.9 430, 3.4 428.3, 11.3 424.7 M11 427 C11 427, 11 427, 11 427 M11 427 C11 427, 11 427, 11 427"/><text class="sk-t sk-b" x="117" y="454.1" font-size="19.5" text-anchor="middle">Office work</text><g class="mm-n"><path class="sk-l2" d="M7.3 473.7 C3.6 494.4, 4.8 518.2, 7.5 582.6 M6.1 472.2 C7.7 501.5, 7.4 529.3, 7 584"/><text class="sk-t" x="20" y="497" font-size="19.5" text-anchor="start">Pro-Max against Opus</text><text class="sk-t" x="20" y="522" font-size="19.5" text-anchor="start">4.6 Max</text><text class="sk-t" x="20" y="556" font-size="19.5" text-anchor="start">53% won, 10% tied,</text><text class="sk-t" x="20" y="581" font-size="19.5" text-anchor="start">37% lost</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="35.0" width="234" height="146.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 283.0C358 283.0 358 55.5 364 55.5"/><path class="sk-l4" d="M352 284.6C358 284.6 358 57.1 364 57.1"/><path class="sk-f4" d="M377 35L589 35Q599 35 599 45L599 66Q599 76 589 76L377 76Q367 76 367 66L367 45Q367 35 377 35Z"/><path class="sk-l4" d="M376.2 35.5 C419.3 32.6, 462.5 34.9, 590.6 36.1 M376.6 34.5 C435.6 36.5, 493.8 35.2, 589.4 34.8 M589 35 C597.8 35, 600.4 36.4, 597.4 45 M589 34.2 C596.6 34.7, 599.2 39.1, 597.3 42.6 M600.8 46 C599.7 49.5, 600.2 54.9, 597.7 67.9 M599.8 44 C598.3 53, 598.5 61, 600 65.4 M599 66 C600.9 71.4, 596.4 75.8, 588.4 76.3 M599.5 67.2 C596.9 70.9, 596.1 76.5, 589.7 74.6 M588.7 76.3 C524.6 74, 457.6 75.6, 378.9 75.8 M588.7 76.8 C535.6 77, 483.8 76.5, 376.7 76.5 M377 76 C370.8 75, 368.8 71.1, 367 65.9 M376.6 74.7 C368.4 78.4, 366.5 72.5, 367.7 68.2 M364.9 66 C366.4 60.2, 368.7 53.1, 365.3 44.9 M366.4 66.5 C366.8 60.4, 366.8 55.9, 366.9 44.2 M367 45 C365.8 39, 368.2 33.2, 375.6 35.6 M366 46.7 C367.7 40.7, 371.1 36.6, 379.2 33.2 M377 35 C377 35, 377 35, 377 35 M377 35 C377 35, 377 35, 377 35"/><text class="sk-t sk-b" x="483" y="62.1" font-size="19.5" text-anchor="middle">Code</text><g class="mm-n"><path class="sk-l4" d="M370.8 79.4 C374 95.5, 370.3 116.8, 371.8 166.4 M372.9 80.8 C371.8 106.4, 373 132.5, 374 166.5"/><text class="sk-t" x="386" y="105" font-size="19.5" text-anchor="start">V4-Pro-Max solved</text><text class="sk-t" x="386" y="130" font-size="19.5" text-anchor="start">67%</text><text class="sk-t" x="386" y="164" font-size="19.5" text-anchor="start">Opus 4.5 solved 70%</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="247.0" width="234" height="112.0" rx="10"/><path class="sk-lbad sk-thick" d="M352 303.0C358 303.0 358 267.5 364 267.5"/><path class="sk-lbad" d="M352 304.6C358 304.6 358 269.1 364 269.1"/><path class="sk-fbad" d="M377 247L589 247Q599 247 599 257L599 278Q599 288 589 288L377 288Q367 288 367 278L367 257Q367 247 377 247Z"/><path class="sk-lbad" d="M377.8 245.5 C418.6 250.8, 461.4 247.5, 589.1 248.8 M377.3 247 C445.5 246, 512.1 245.5, 588.3 246.3 M589 247 C594.4 246, 600.9 250.9, 598.2 255 M587.3 245.7 C594.4 245.1, 600.8 248.1, 598.2 258.1 M597 259.2 C599.9 264.5, 597.4 270.1, 598.8 279.8 M599.6 256.3 C599.6 262.8, 600.2 268.5, 599.5 277.7 M599 278 C600.5 284.6, 595.5 287.7, 588.7 287.7 M599.2 279.4 C596.6 286.2, 595.4 286.6, 589.1 290.2 M589.8 289.8 C513.2 284.9, 438.9 285, 378.9 288.7 M589.6 288.8 C521.4 288.9, 453.6 288.8, 376.9 288.7 M377 288 C371.8 287.5, 368.8 284.2, 369.1 276.9 M379 286.9 C369.2 288.8, 368.4 284.1, 365.4 280.5 M367.3 276 C367.3 274.6, 367.7 267.6, 366.1 257.9 M367.8 277.5 C367.9 272.7, 367.6 266.8, 366.1 257.9 M367 257 C366.6 252.1, 370.2 246.7, 379.1 247 M366.8 257.3 C367.4 250.3, 372.8 248.8, 376 245.7 M377 247 C377 247, 377 247, 377 247 M377 247 C377 247, 377 247, 377 247"/><text class="sk-t sk-b" x="483" y="274.1" font-size="19.5" text-anchor="middle">How sure?</text><g class="mm-n"><path class="sk-lbad" d="M372.7 293.6 C373.8 303.3, 373.9 311.4, 374.4 345.3 M373.7 291.2 C372.6 310.1, 373 329.2, 372.7 343.9"/><text class="sk-t" x="386" y="317" font-size="19.5" text-anchor="start">with few cases, luck</text><text class="sk-t" x="386" y="342" font-size="19.5" text-anchor="start">may be enough</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="425.0" width="234" height="146.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 323.0C358 323.0 358 445.5 364 445.5"/><path class="sk-l0" d="M352 324.6C358 324.6 358 447.1 364 447.1"/><path class="sk-f0" d="M377 425L589 425Q599 425 599 435L599 456Q599 466 589 466L377 466Q367 466 367 456L367 435Q367 425 377 425Z"/><path class="sk-l0" d="M375.6 425.4 C418 426.1, 460.4 425, 587.6 423.7 M377.9 425.5 C453.4 426.5, 530.4 426.8, 589.1 425.8 M589 425 C595.4 422.9, 597.1 426.9, 598.9 435.3 M590 423.3 C597.2 426.6, 597.4 428.2, 599.1 434.5 M597.6 433.9 C600.1 441.3, 599.1 442.9, 600 457.8 M599.4 434.7 C598.8 442.9, 599.7 452.6, 599 455.9 M599 456 C600.1 463.7, 594.6 465.7, 588.9 465 M598.9 457.6 C601.4 462.4, 594.7 467.8, 588.4 466.9 M587.1 465.5 C548 465.7, 504.9 464.3, 378.9 467.6 M588.5 466.8 C507.1 466.8, 425.2 467.1, 377.2 467 M377 466 C368.5 466, 368.7 463.3, 366.7 453.9 M376.9 465 C370.1 465.3, 365.2 461.7, 368.2 453.8 M365.3 456.3 C367.6 450.8, 366 439.7, 366.8 436.9 M367 456.8 C366.7 451, 366.3 443.7, 367.4 435.5 M367 435 C367.5 426.8, 372.3 426.1, 378.3 424.4 M367.7 433.9 C367.1 425.9, 369.4 427, 377.9 424.2 M377 425 C377 425, 377 425, 377 425 M377 425 C377 425, 377 425, 377 425"/><text class="sk-t sk-b" x="483" y="452.1" font-size="19.5" text-anchor="middle">What is open</text><g class="mm-n"><path class="sk-l0" d="M374.6 469.3 C373.3 486.2, 373 503.6, 372.7 558.2 M372.3 469.7 C375 503, 374.6 536.2, 373.6 557.6"/><text class="sk-t" x="386" y="495" font-size="19.5" text-anchor="start">the design is complex</text><text class="sk-t" x="386" y="529" font-size="19.5" text-anchor="start">two tricks not fully</text><text class="sk-t" x="386" y="554" font-size="19.5" text-anchor="start">understood</text></g></g></svg><figcaption>The whole page: how V4 was judged at work, and what its makers still want to fix.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [the open weights](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)

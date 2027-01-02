---
title: "Teams of Models, and What Could Still Go Wrong"
description: "Several copies of V4.1 work on one job. We find the chain that decides the time, see why ten helpers can be worse than five, and read what the authors worry about."
part: 15
covers: "§5.3.5, §6, Figure 10"
date: 2027-01-02
tags: [deepseek, multi-agent, critical-path, limitations, llm]
---

One evening, the archive gets an order that is too large for one person. A whole catalogue, by tomorrow.

Mira calls three colleagues. You write the part that reads the old cards, she says to the first. (Programmers call this a **parser**.) You write the reports. You write the tests. And I will look at everything at the end.

By midnight they are done. But not four times as fast, and Mira wonders why. Two of them had coffee for an hour.

## A lead and its helpers {§5.3.5}

> [!PAPER] · §5.3.5 · page 35
> [![How a team of agents works](/img/papers/deepseek-v41/p15-team.png)](/img/papers/deepseek-v41/p15-team.png)
>
> **What it says:** "a lead agent" can create helpers. Each starts in "fresh mode without lead history", or with a copy of what the lead has seen. All share one folder, so changes are "immediately visible to one another". Tasks stand on "a shared task board".
>
> **What it means:**
>
> Every member of the team is the same model, V4.1-Flash. What differs is the task and the history. They send letters to each other, and a letter is read at the next step of work.
>
> A fresh helper has its task and the shared files, but must be told everything else. A helper with a copy knows the story up to this moment, and carries it along.

<figure class="fig sketch"><svg viewBox="0 0 600 340" role="img" aria-label="A lead and three helpers. All see the same files and the same task board, and they send each other letters."><path class="sk-f2" d="M222 20L378 20Q390 20 390 32L390 64Q390 76 378 76L222 76Q210 76 210 64L210 32Q210 20 222 20Z"/><path class="sk-l2" d="M219.8 18.6 C255.1 21.4, 284.5 21.1, 376.3 18.6 M221.4 19.8 C275.5 21.7, 331.7 21.7, 377.9 19.2 M378 20 C385.1 18.6, 389.7 23.7, 390.5 33.7 M378.7 20.6 C388.4 19.5, 390.5 23.7, 390.7 34.2 M390 33.9 C390.6 43.7, 391.2 51.9, 389.6 66 M389.3 32.1 C389 41.1, 390.3 48.4, 390.4 64.9 M390 64 C388.6 71.7, 385.1 75.9, 376.7 78.2 M391.3 64.6 C388.9 70.7, 383.5 77, 375.7 73.7 M378.2 75.5 C322.1 78, 262.5 76.3, 224.2 77.3 M377 77 C340.6 75.3, 302 75.7, 223 75.8 M222 76 C215.6 77.8, 212 71.5, 208.3 62.6 M223.5 74.3 C214.5 78.1, 209 73.1, 212.3 65.2 M209.6 65.7 C212.1 51.6, 211.7 44.7, 210.4 33.3 M209.5 62.9 C209.4 51.4, 209.9 40.6, 210.3 32.6 M210 32 C210.7 25.7, 214.5 18.4, 223.3 18 M210.8 33.6 C211.5 23.3, 214.8 20.8, 223.6 21.7 M222 20 C222 20, 222 20, 222 20 M222 20 C222 20, 222 20, 222 20"/><text class="sk-t sk-b" x="300" y="54.8" font-size="20" text-anchor="middle">lead</text><path class="sk-l0" d="M250.9 81.9 C223.6 88.3, 199.9 97.2, 119.6 121.3 M249.8 79 C201.9 95.1, 152.8 111.5, 120.4 118.9"/><path class="sk-l0" d="M119.9 120.3 C122.1 117.5, 123 116.3, 129 110.1 M120.1 120.1 C123.4 115.9, 127.1 112.5, 129 110.6"/><path class="sk-l0" d="M119.4 119.9 C122.1 121.4, 125.2 121.6, 131.9 123.9 M120.2 119.9 C122.5 120.4, 125.4 121.2, 132.3 123.3"/><path class="sk-l0" d="M301.6 78.5 C301 88.9, 302.5 97.1, 299.2 120.3 M301 81 C300.6 90.4, 300.8 99.5, 299.6 120.3"/><path class="sk-l0" d="M300.1 120.6 C298 117.7, 297.1 116, 293.5 108.4 M299.7 120.1 C298.4 117.5, 296.6 114.3, 293.3 108.9"/><path class="sk-l0" d="M299.7 120.2 C301.3 117.4, 303 116.1, 307.4 109.3 M299.8 119.8 C301.8 117.2, 303.5 113.5, 306.9 108.8"/><path class="sk-l0" d="M347.8 79.4 C377.4 86.4, 399.7 98.2, 478.8 119.4 M349.9 80.8 C387.8 94, 427.8 106, 481 119.5"/><path class="sk-l0" d="M480.3 119.4 C477.2 121.1, 474.8 120.4, 467.4 123.9 M480.1 120 C476.2 121.1, 471.7 121.9, 467.1 122.9"/><path class="sk-l0" d="M479.9 120.6 C478.6 118.3, 477 115.5, 471.8 110.4 M480.2 119.7 C477.1 116.7, 474.3 113.7, 471.2 109.9"/><path class="sk-f1" d="M42 126L178 126Q190 126 190 138L190 170Q190 182 178 182L42 182Q30 182 30 170L30 138Q30 126 42 126Z"/><path class="sk-l1" d="M40.4 126.4 C67.6 126.7, 94.7 125.4, 176.4 124.5 M43.1 126.5 C90.8 127, 140.1 127.3, 178.1 126.9 M178 126 C185.7 123.9, 188.1 128.5, 189.9 138.3 M179 124.3 C187.5 127.6, 188.4 129.9, 190.1 137.5 M188.6 136.9 C191.2 146.6, 190.1 150.4, 191 171.8 M190.4 137.7 C189.8 150.2, 190.7 164.3, 190 169.9 M190 170 C191.1 179.1, 185 181.7, 177.9 181 M189.9 171.6 C192.4 177.7, 185 183.8, 177.4 182.9 M175.9 181.4 C152.5 182.2, 124.6 180.5, 44.1 183.8 M177.4 182.9 C125.6 182.2, 73.4 182.6, 42.2 183.1 M42 182 C32.2 182, 31.7 178.7, 29.7 167.9 M41.9 181 C33.7 181.3, 28.2 177.1, 31.2 167.8 M28.3 170.3 C30.6 160.9, 29 146.1, 29.8 139.9 M30 170.8 C29.8 162, 29.4 151.8, 30.4 138.5 M30 138 C30.5 128.5, 36 127.1, 43.3 125.4 M30.7 136.9 C30.1 127.6, 33.1 128, 42.9 125.2 M42 126 C42 126, 42 126, 42 126 M42 126 C42 126, 42 126, 42 126"/><text class="sk-t" x="110" y="160.8" font-size="20" text-anchor="middle">parser</text><path class="sk-f1" d="M232 126L368 126Q380 126 380 138L380 170Q380 182 368 182L232 182Q220 182 220 170L220 138Q220 126 232 126Z"/><path class="sk-l1" d="M233.6 125.3 C259.5 123.7, 286.3 123.6, 367.7 127.2 M231.3 125.7 C285.3 124.2, 337.1 123.9, 368.6 126.6 M368 126 C374 127.8, 378.4 132, 380.3 139.5 M368.2 124.1 C373.9 124.3, 381.7 130.9, 380.6 136.8 M378.9 137.5 C379.1 149.5, 378.8 159.1, 379.3 171.8 M379.2 137.8 C380 148.6, 378.9 161, 380.8 169 M380 170 C378.7 177.4, 374.5 183.9, 368 182.9 M379.8 169.5 C379.7 179.3, 377.2 182.9, 369.6 182.2 M368.7 182.3 C338.5 183.3, 308.9 185.1, 234.1 179.9 M369 182.9 C338.3 183.2, 307.8 182.6, 231.2 181 M232 182 C222.7 180.1, 221.7 177, 218.5 171.7 M233 181.1 C224.2 180.5, 219.2 176.9, 217.6 170.5 M221.7 171.5 C218.5 160.3, 218.1 150.4, 220.2 136 M220.7 169.2 C219.5 158.9, 220.1 144.6, 220 137.1 M220 138 C220.9 129, 222.6 127.8, 230.6 127.4 M221.1 136.2 C219.9 131.5, 226.4 125.6, 231.3 127.9 M232 126 C232 126, 232 126, 232 126 M232 126 C232 126, 232 126, 232 126"/><text class="sk-t" x="300" y="160.8" font-size="20" text-anchor="middle">reports</text><path class="sk-f1" d="M422 126L558 126Q570 126 570 138L570 170Q570 182 558 182L422 182Q410 182 410 170L410 138Q410 126 422 126Z"/><path class="sk-l1" d="M422.3 124.1 C451.3 124.2, 477.9 125.3, 559 125.4 M421.6 124.9 C450.4 125, 477.6 126.3, 559.1 126.3 M558 126 C566.7 127.3, 568.6 131, 570.7 136.3 M557.3 123.8 C565.3 126, 570 132, 571 136 M569.2 138.1 C571.5 145.9, 571.9 154.9, 572.1 171.8 M570.2 138 C568.9 147, 570.2 157.7, 569.4 170.2 M570 170 C570.7 175.8, 564.1 181.7, 558.2 180.4 M569.6 171.7 C572.1 175.9, 564.3 181.9, 556.7 181.5 M557.2 183.2 C524.5 180.8, 488.8 181.8, 424.1 180.4 M558.4 182.8 C523.9 184.2, 487.9 182.7, 422.5 181.1 M422 182 C413.3 182.6, 411.7 179.8, 411.7 171.2 M424.2 181.1 C414.6 179.7, 410.1 176.7, 409 168.1 M410.7 168.3 C411.7 159.7, 412.4 154.6, 410.6 136.5 M409.3 169.9 C410.1 159.9, 409.5 152.5, 409.6 138 M410 138 C411.3 129.6, 413.6 124.1, 422.4 124.9 M411.6 139.9 C409.8 130.3, 414.7 128.3, 419.7 125.7 M422 126 C422 126, 422 126, 422 126 M422 126 C422 126, 422 126, 422 126"/><text class="sk-t" x="490" y="160.8" font-size="20" text-anchor="middle">tests</text><path class="sk-f3" d="M72 226L268 226Q280 226 280 238L280 270Q280 282 268 282L72 282Q60 282 60 270L60 238Q60 226 72 226Z"/><path class="sk-l3" d="M71.1 227.4 C110.8 229.8, 149.1 227.8, 265.9 228 M72 226.3 C116.3 226.1, 161.8 226.8, 267.3 226.1 M268 226 C275 226.8, 278.9 230, 281.1 237.5 M266.5 228 C276.8 227.7, 278.2 227.9, 281.5 240.3 M279.6 238.7 C278.6 248.8, 279.7 263.6, 280.5 271.7 M279 238.2 C280 245.4, 281.4 254.4, 280.3 269.2 M280 270 C278.3 278.6, 278 283.9, 268.3 282.3 M279.5 269.6 C279.4 277.5, 276.5 281, 268.9 280.8 M270 284.1 C214.2 282.5, 160.5 282.7, 74.1 280.9 M267.8 282.8 C211.8 283.7, 152.9 283.6, 71.5 281.3 M72 282 C63.8 280.6, 61.7 278.2, 60.6 270.7 M70.9 281.2 C65 284, 61 276.5, 60.4 270.8 M59.7 269.5 C59.6 263.5, 61.6 254.5, 61 237 M60 270.5 C60.6 256.8, 58.9 245.3, 59.1 238.9 M60 238 C61.7 230.1, 64.6 224.8, 74.1 226.8 M62 239.1 C59.7 229.1, 63.1 225.9, 73.2 228.4 M72 226 C72 226, 72 226, 72 226 M72 226 C72 226, 72 226, 72 226"/><text class="sk-t" x="170" y="260.8" font-size="20" text-anchor="middle">one shared folder</text><path class="sk-f4" d="M332 226L528 226Q540 226 540 238L540 270Q540 282 528 282L332 282Q320 282 320 270L320 238Q320 226 332 226Z"/><path class="sk-l4" d="M329.8 226.3 C372.6 225.8, 410.7 225, 527.3 226.3 M332.4 225.5 C379.8 227.4, 429.2 227.5, 527.8 225.8 M528 226 C537.7 226.3, 539.2 229, 541.5 238.7 M530 227.8 C538.2 224.4, 541.5 229, 542 239.5 M539.9 239.3 C540.9 249.6, 538.3 259.4, 538.9 271.7 M540 238.4 C540.2 243.8, 539.6 251.1, 538.9 270.4 M540 270 C540.3 277, 537.6 281.6, 528.4 284.2 M539.4 271.9 C541.7 279.1, 533.6 280.1, 526.1 280.1 M528.5 280.5 C468.8 283.7, 412 283, 334.1 281.4 M527.2 282.8 C463.1 279.6, 401 278.6, 332.7 281.4 M332 282 C324.4 283.1, 321.6 276.5, 319.4 270.2 M332.1 281.3 C325.5 283.2, 322 276.3, 321.8 268.5 M318.7 270.7 C321.9 256.5, 320.7 246, 321.3 237.5 M320.7 268.9 C319 260, 320.5 251, 320.9 237.5 M320 238 C322.1 230.7, 325.6 225.5, 331.5 224.3 M318 238.4 C319.5 227.9, 326.4 223.5, 331.6 226.1 M332 226 C332 226, 332 226, 332 226 M332 226 C332 226, 332 226, 332 226"/><text class="sk-t" x="430" y="260.8" font-size="20" text-anchor="middle">one task board</text><text class="sk-t" x="300" y="322" font-size="21" text-anchor="middle">the lead checks everything at the end</text></svg><figcaption>All helpers see the same files. Only the lead may interrupt somebody.</figcaption></figure>

## The chain that decides {§5.3.5}

When is teamwork good? Not when everybody is busy. It is good when the job is done well and sooner. So how do you measure the time?

> [!PAPER] · §5.3.5 · page 36
> [![The reward for teams](/img/papers/deepseek-v41/p15-reward.png)](/img/papers/deepseek-v41/p15-reward.png)
>
> **What it says:** the reward has three parts: the result, "a collaboration bonus", and "a derived-latency penalty". The derived time comes from a graph of events, by "taking the length of the critical path".
>
> **What it means:**
>
> Why not simply look at the clock? Because the clock also measures how full the servers are today. That is not the fault of the team. So the time is **calculated**: from the tokens that were read and written, at fixed speeds, and from the time of the tools.

Each event has a cost:

$$
\text{cost} = \frac{\text{tokens read}}{\text{reading speed}} + \frac{\text{tokens written}}{\text{writing speed}} + \text{time of the tools}
$$

The paper says this in words. It does not give the speeds. We take 10,000 tokens in a second for reading and 50 for writing. For the event "reports", with 30,000 tokens read, 42,000 written, and 237 seconds of tools:

$$
\frac{30{,}000}{10{,}000} + \frac{42{,}000}{50} + 237 = 3 + 840 + 237 = 1{,}080 \text{ seconds} = 18 \text{ minutes}
$$

Now the waiting. An event can start when everything that it needs is ready. If it needs nothing, it starts at 0. So it ends at:

$$
\text{end} = \text{cost} + \max(\text{ends of all events it waits for})
$$

This "max" is the whole secret. In our job, the plan ends at 100 seconds. Then the three helpers start. They end at 700, 1,180 and 400 seconds. The review needs all three, so it starts at the largest number, 1,180. With its own 360 seconds it ends at 1,540.

<figure class="fig"><svg viewBox="0 0 700 276" role="img" aria-label="The plan takes 1.7 minutes. Then parser 10, reports 18 and tests 5 minutes run side by side. The review of 6 minutes starts when the reports are ready. The longest way is plan, reports, review: 25.7 minutes."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Our example job for a team. The marked boxes are the longest way</text><text class="t-tick" x="20.0" y="62.0" text-anchor="start">plan</text><g class="mark"><title>plan: 1.7 minutes</title><rect class="s2" x="110.0" y="44" width="32.2" height="26" rx="3"/></g><text class="t-tick" x="149.2" y="62.0" text-anchor="start">1.7</text><text class="t-tick" x="20.0" y="98.0" text-anchor="start">parser</text><g class="mark"><title>parser: 10.0 minutes</title><rect class="s1" x="144.2" y="80" width="203.0" height="26" rx="3"/></g><text class="t-tick" x="354.2" y="98.0" text-anchor="start">10</text><text class="t-tick" x="20.0" y="134.0" text-anchor="start">reports</text><g class="mark"><title>reports: 18.0 minutes</title><rect class="s2" x="144.2" y="116" width="367.0" height="26" rx="3"/></g><text class="t-tick" x="518.2" y="134.0" text-anchor="start">18</text><text class="t-tick" x="20.0" y="170.0" text-anchor="start">tests</text><g class="mark"><title>tests: 5.0 minutes</title><rect class="s1" x="144.2" y="152" width="100.5" height="26" rx="3"/></g><text class="t-tick" x="251.7" y="170.0" text-anchor="start">5</text><text class="t-tick" x="20.0" y="206.0" text-anchor="start">review</text><g class="mark"><title>review: 6.0 minutes</title><rect class="s2" x="513.2" y="188" width="121.0" height="26" rx="3"/></g><text class="t-tick" x="641.2" y="206.0" text-anchor="start">6</text><text class="t-tick" x="110.0" y="246.0" text-anchor="middle">0</text><text class="t-tick" x="212.5" y="246.0" text-anchor="middle">5</text><text class="t-tick" x="315.0" y="246.0" text-anchor="middle">10</text><text class="t-tick" x="417.5" y="246.0" text-anchor="middle">15</text><text class="t-tick" x="520.0" y="246.0" text-anchor="middle">20</text><text class="t-tick" x="622.5" y="246.0" text-anchor="middle">25</text><text class="t-note" x="376.5" y="266.0" text-anchor="middle">minutes</text></svg><figcaption>The reports take the longest. Parser and tests finish early, and that changes nothing.</figcaption></figure>

[![Terminal: five events, the longest way, and the number of helpers](/img/papers/deepseek-v41/v41_part15_teams-run.png)](/img/papers/deepseek-v41/v41_part15_teams-run.png)

One agent would need the sum of all events: 41 minutes. The team needs the longest way from start to end: plan, reports, review. That is 26 minutes. This way is called the **critical path**.

You can see what the penalty teaches. To make the parser faster brings nothing. (The "collaboration bonus" in the box works the other way: it pays for handing out work and for messages.) To split the reports would help. And to ask each other ten questions in a row makes the path longer.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v41_teams"></div><figcaption>The five events as blocks in time. Make one of them shorter, and see whether the end moves.</figcaption></figure>

## Why not fifty helpers?

If three are good, are fifty better? Each helper must be told what to do, and somebody must check the result. Say a job has 20 minutes that only one can do and 120 that can be shared. The lead briefs one helper after the other, 4 minutes each. Then the $$k$$ helpers share the 120 minutes equally. With at least one helper, the time is:

$$
T(k) = 20 + 4k + \frac{120}{k}
$$

| Helpers | 2 | 4 | 5 | 6 | 8 | 16 | 24 |
|---|---|---|---|---|---|---|---|
| Minutes | 88 | 66 | 64 | 64 | 67 | 92 | 121 |

<figure class="fig"><svg viewBox="0 0 660 268" role="img" aria-label="From 140 minutes with one agent down to 64 with five or six helpers, and up again to 121 with 24."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Minutes for the job, with more and more helpers (our example)</text><line class="grid" x1="60" x2="620" y1="220" y2="220"/><text class="t-tick" x="54.0" y="224.0" text-anchor="end">0</text><line class="grid" x1="60" x2="620" y1="163" y2="163"/><text class="t-tick" x="54.0" y="167.3" text-anchor="end">50</text><line class="grid" x1="60" x2="620" y1="107" y2="107"/><text class="t-tick" x="54.0" y="110.7" text-anchor="end">100</text><line class="grid" x1="60" x2="620" y1="50" y2="50"/><text class="t-tick" x="54.0" y="54.0" text-anchor="end">150</text><text class="t-tick" x="60.0" y="238.0" text-anchor="middle">0</text><text class="t-tick" x="153.3" y="238.0" text-anchor="middle">4</text><text class="t-tick" x="246.7" y="238.0" text-anchor="middle">8</text><text class="t-tick" x="340.0" y="238.0" text-anchor="middle">12</text><text class="t-tick" x="433.3" y="238.0" text-anchor="middle">16</text><text class="t-tick" x="620.0" y="238.0" text-anchor="middle">24</text><text class="t-note" x="340.0" y="258.0" text-anchor="middle">helpers</text><polyline class="l1" points="60.0,61.3 83.3,56.8 106.7,120.3 130.0,138.4 153.3,145.2 176.7,147.5 200.0,147.5 246.7,144.1 340.0,131.6 433.3,116.3 620.0,82.9"/><circle class="s1 ring" cx="60.0" cy="61.3" r="5"><title>0: 140 minutes</title></circle><circle class="s1 ring" cx="83.3" cy="56.8" r="5"><title>1: 144 minutes</title></circle><circle class="s1 ring" cx="106.7" cy="120.3" r="5"><title>2: 88 minutes</title></circle><circle class="s1 ring" cx="130.0" cy="138.4" r="5"><title>3: 72 minutes</title></circle><circle class="s1 ring" cx="153.3" cy="145.2" r="5"><title>4: 66 minutes</title></circle><circle class="s1 ring" cx="176.7" cy="147.5" r="5"><title>5: 64 minutes</title></circle><circle class="s1 ring" cx="200.0" cy="147.5" r="5"><title>6: 64 minutes</title></circle><circle class="s1 ring" cx="246.7" cy="144.1" r="5"><title>8: 67 minutes</title></circle><circle class="s1 ring" cx="340.0" cy="131.6" r="5"><title>12: 78 minutes</title></circle><circle class="s1 ring" cx="433.3" cy="116.3" r="5"><title>16: 92 minutes</title></circle><circle class="s1 ring" cx="620.0" cy="82.9" r="5"><title>24: 121 minutes</title></circle><text class="t-strong" x="188.3" y="171.5" text-anchor="middle">best: 5 or 6</text></svg><figcaption>First the sharing wins. Then the briefings eat up what was gained.</figcaption></figure>

Alone, without briefings, it takes $$20 + 120 = 140$$ minutes. The best team has 5 or 6 helpers. With 24, it takes nearly as long as alone. This formula is ours and not the paper's. But it shows why a model must learn when to call for help, and when not.

## Does it work? {§5.3.5}

> [!PAPER] · Figure 10 · page 36
> [![Figure 10: teams against single agents, for different time limits](/img/papers/deepseek-v41/p15-figure10.png)](/img/papers/deepseek-v41/p15-figure10.png)
>
> **What it says:** the results of "single-agent and multi-agent configurations" for time limits from 1 to 20 hours.
>
> **What it means:**
>
> Each step to the right gives more time, here in real hours. The solid line is the team, the dashed line one agent. In ProgramBench (left), an agent gets a finished program without its source, and writes the program again. A try counts if it reaches a score of at least 95%.
>
> The authors kept only the 172 tasks whose own solution passes at least 95% of the hidden tests. So do not compare these numbers with other results for ProgramBench. With 8 hours, the team reaches 30.04% and the single agent 20.39%.
>
> The right box has long software tasks that need no GPU, and shows the average score of five tries. In both boxes the team is ahead at each time limit.

There is a small thing to notice. On ProgramBench, both lines go down a little from 8 to 12 hours. You might expect that more time never hurts. But only the last state of the work counts, and it can also be changed for the worse. Or it is chance. The paper does not explain it.

Is the lead itself chance? The paper plans 3 tries for each of 172 tasks, so 516 for each side. The published percentages fit 155 successes in 516 tries, and 105 in 515. By the formula from [Part 14](part-14-results.md), the two errors are 2.02 and 1.78 points. If all tries were independent, the error of the difference would be $$\sqrt{2.02^2 + 1.78^2} \approx 2.69$$. Then the lead of 9.7 points would be 3.6 times its error.

But there are up to three tries for each task, and those are alike. If they always agreed, only a third of the tries would count, and the error would grow by $$\sqrt 3$$. Then the lead would be about 2.1 times its error.

Another fact works the other way: both sides solve the same tasks, and this can make the difference more certain. To know, one would need the result of each task, and the paper does not print them. The next box gives one more reason for care.

> [!PAPER] · §5.3.5 · page 36
> [![The results are preliminary](/img/papers/deepseek-v41/p15-perf.png)](/img/papers/deepseek-v41/p15-perf.png)
>
> **What it says:** the results "are preliminary". The authors compare "the strongest observed multi-agent configurations with the strongest available single-agent baselines".
>
> **What it means:**
>
> Of several team settings, the best one is shown. If you try ten and show the best, a little luck is always included. And a team can use more tokens than one agent in the same time. The figure shows hours and not tokens, so we do not know what the lead costs.

## What the authors worry about {§6}

Good papers say where they may be wrong. This one does it on the last page of its main text.

> [!PAPER] · §6 · page 37
> [![Robustness boundaries that are not fully known](/img/papers/deepseek-v41/p15-limits.png)](/img/papers/deepseek-v41/p15-limits.png)
>
> **What it says:** the new design creates "robustness boundaries that have yet to be fully characterized". "No finite test suite can cover" everything. Two things may still cause harm: "potential selection errors in CSA2" and "approximate state reconstruction".
>
> **What it means:**
>
> You know both of them. The first is from [Part 4](part-4-one-memory-for-many-layers.md): several layers share one choice of cards. If it misses the important card, all of them miss it. The second is from [Part 5](part-5-only-the-last-128.md): windows are made again from the last 128 tokens. The lower half does this when they are lost, and the upper half at every reading.
>
> The first of these tokens cannot see the older ones through their window, only through the far memory. So the result is not quite the same.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="What was tested is inside the circle. Outside are rare cases that nobody has tried yet."><path class="sk-f3" d="M72 50L328 50Q340 50 340 62L340 218Q340 230 328 230L72 230Q60 230 60 218L60 62Q60 50 72 50Z"/><path class="sk-l3" d="M70.2 48.9 C124.8 51.7, 174.5 51.5, 326.6 48.9 M71.5 49.9 C160.6 52.4, 251.5 52.4, 327.9 49.4 M328 50 C335.1 48.6, 339.7 53.7, 340.5 63.7 M328.7 50.6 C338.4 49.5, 340.5 53.7, 340.7 64.2 M340 63.9 C341.3 112, 341.9 158.4, 339.6 220 M339.3 62.1 C337.8 104.4, 339.1 145, 340.4 218.9 M340 218 C338.6 225.7, 335.1 229.9, 326.7 232.2 M341.3 218.6 C338.9 224.7, 333.5 231, 325.7 227.7 M328.1 229.6 C235.4 232.3, 139.8 230.9, 73.8 231 M327.2 230.8 C266.3 229.2, 203.7 229.5, 72.8 229.8 M72 230 C65.6 231.8, 62 225.5, 58.3 216.6 M73.5 228.3 C64.5 232.1, 59 227.1, 62.3 219.2 M59.6 219.7 C62 164.5, 61.6 116.3, 60.4 63.3 M59.5 216.9 C58.3 159.5, 58.8 102.8, 60.3 62.6 M60 62 C60.7 55.7, 64.5 48.4, 73.3 48 M60.8 63.6 C61.5 53.3, 64.8 50.8, 73.6 51.7 M72 50 C72 50, 72 50, 72 50 M72 50 C72 50, 72 50, 72 50"/><text class="sk-t sk-b" x="200" y="121.2" font-size="20" text-anchor="middle">tested</text><text class="sk-t" x="200" y="146.8" font-size="20" text-anchor="middle">no systematic</text><text class="sk-t" x="200" y="172.4" font-size="20" text-anchor="middle">harm was seen</text><text class="sk-t sk-c2" x="470" y="90" font-size="21" text-anchor="middle">a rare choice?</text><text class="sk-t sk-c2" x="470" y="140" font-size="21" text-anchor="middle">a strange restart?</text><text class="sk-t sk-c2" x="470" y="190" font-size="21" text-anchor="middle">a new kind of text?</text><text class="sk-t" x="300" y="272" font-size="21" text-anchor="middle">no list of tests covers everything</text></svg><figcaption>In the tests, no systematic harm was seen. That is not a promise for each case.</figcaption></figure>

> [!PAPER] · §6 · page 37
> [![A gap remains on the hardest tasks](/img/papers/deepseek-v41/p15-gap.png)](/img/papers/deepseek-v41/p15-gap.png)
>
> **What it says:** "a performance gap remains on the most challenging tasks". Near equality in scores "does not imply that the model matches the frontier capabilities".
>
> **What it means:**
>
> This fits what we counted in [Part 14](part-14-results.md). If a test is nearly solved by all, it hardly shows who is stronger. You need harder tests for that, and in some of them the lead of others is large.

> [!PAPER] · §6 · page 37
> [![What comes next](/img/papers/deepseek-v41/p15-next.png)](/img/papers/deepseek-v41/p15-next.png)
>
> **What it says:** further progress needs "data, model capacity, and RL" together. And the authors want "model–harness co-design".
>
> **What it means:**
>
> In [Part 14](part-14-results.md), the same model got between 65.5% and 74.2% on DeepSWE, with different programs around it. So it makes sense to build both together.

## The whole series in one view

Fifteen pages ago, a memory was too large. This is what each idea did:

| Idea | What changes | Where |
|---|---|---|
| The upper half borrows from the lower half | reading a long text needs half of the work | [Part 3](part-3-read-with-half-the-model.md) |
| Layers share their lists | fewer things to keep | [Part 4](part-4-one-memory-for-many-layers.md) |
| Windows are made again | nothing of them on the disk | [Part 5](part-5-only-the-last-128.md) |
| Four bits for each number of an entry | an entry takes half the room | [Part 6](part-6-four-bits-for-the-memory.md) |
| One walk through the stream | less traffic | [Part 7](part-7-read-the-stream-once.md) |
| Tables and guesses | cheap facts, several words at once | [Part 8](part-8-look-up-and-guess-ahead.md) |
| Balanced steps | large tables learn with less storage | [Part 9](part-9-balanced-steps-for-big-tables.md) |

The common thread is three questions for each thing that you store. Will somebody need it? Does somebody else have it already? Can it be made again?

> [!WARNING] What our examples do not show
> The job, the speeds and the minutes for a briefing are ours. Real helpers do not finish their parts without errors, and their changes can collide in the shared folder. Our error calculation uses counts that fit the published percentages. The paper does not print the counts themselves.

> [!TIP] Try it yourself
> In our job, the reports are split between two helpers, 9 minutes each. What is the new critical path, and how long is it?

<details><summary>The answer</summary>

Now the parser is the slowest, with 10 minutes. The path is plan, parser, review: $$100 + 600 + 360 = 1{,}060$$ seconds, so about 18 minutes. To split the reports further would bring nothing.

</details>

> [!TAKEAWAYS]
> - A team is a lead with helpers that share files, a task board and letters.
> - The longest chain of waiting decides the time. To speed up work beside it does not help.
> - Each helper needs a briefing, so there is a best size for a team.
> - In the first results, teams are ahead at each time limit. The best settings were chosen, and the tokens are not shown.
> - The authors name two open risks: a wrong shared choice, and windows that are only nearly the same.

## Check yourself

<details><summary>Why does the training not use real minutes?</summary>

Real minutes depend on how busy the servers are. The same work would get a different reward on a quiet and on a busy day.

</details>

<details><summary>A helper becomes twice as fast, and the job is not done sooner. Why?</summary>

Another chain is still just as long, and everybody waits for it. Usually this means that the helper was not on the critical path.

</details>

<details><summary>Why is "we saw no harm" weaker than "there is no harm"?</summary>

Tests cover only cases that somebody thought of. A rare kind of text can hit exactly the weak point that no test contains.

</details>

This was the last part. If you want to see where it all began, go back to [Part 1](part-1-the-big-idea.md). The numbers there will now look like old friends.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 531" role="group" aria-label="Mind map: Teams and limits"><path class="sk-f0" d="M264 213L336 213Q352 213 352 229L352 302Q352 318 336 318L264 318Q248 318 248 302L248 229Q248 213 264 213Z"/><path class="sk-l0" d="M262.4 213.4 C276.8 213.3, 291.1 212, 334.4 211.5 M265.1 213.5 C289.6 213.4, 315.7 213.8, 336.1 213.9 M336 213 C346.4 210.9, 350.1 216.9, 351.9 229.3 M337 211.3 C348.2 214.6, 350.4 218.2, 352.1 228.5 M350.6 227.9 C353.4 246.1, 352.4 258.3, 353 303.8 M352.4 228.7 C351.9 257.4, 352.8 287.6, 352 301.9 M352 302 C353.1 313.7, 345.6 317.7, 335.9 317 M351.9 303.6 C354.4 312.4, 345.7 319.8, 335.4 318.9 M333.9 317.4 C323.4 318.6, 308.3 316.9, 266.1 319.8 M335.4 318.9 C308.5 317.6, 281.1 318, 264.2 319.1 M264 318 C251.5 318, 249.7 313.3, 247.7 299.9 M263.9 317 C253.1 317.3, 246.2 311.7, 249.2 299.8 M246.3 302.3 C248.3 278.6, 246.7 249.4, 247.8 230.9 M248 302.8 C248.2 283, 247.8 261.7, 248.4 229.5 M248 229 C248.5 216.8, 255.3 214.1, 265.3 212.4 M248.7 227.9 C248.1 215.9, 252.4 215, 264.9 212.2 M264 213 C264 213, 264 213, 264 213 M264 213 C264 213, 264 213, 264 213"/><text class="sk-t sk-b" x="300" y="247.2" font-size="19.5" text-anchor="middle">Teams</text><text class="sk-t sk-b" x="300" y="272.1" font-size="19.5" text-anchor="middle">and</text><text class="sk-t sk-b" x="300" y="297.1" font-size="19.5" text-anchor="middle">limits</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="171.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 245.5C242 245.5 242 41.0 236 41.0"/><path class="sk-l2" d="M248 247.1C242 247.1 242 42.6 236 42.6"/><path class="sk-f2" d="M11 8L223 8Q233 8 233 18L233 64Q233 74 223 74L11 74Q1 74 1 64L1 18Q1 8 11 8Z"/><path class="sk-l2" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.7 34.1, 234.3 46.6, 232.6 66 M232.3 18.1 C231.9 30.8, 233.2 41.9, 233.4 64.9 M233 64 C231.6 70.3, 228.7 73.9, 221.7 76.2 M234.3 64.6 C231.9 69.3, 227.2 75, 220.7 71.7 M223.1 73.6 C146.5 76.1, 66.8 74.6, 12.9 75.1 M222.1 74.9 C172 73.2, 120 73.6, 11.9 73.8 M11 74 C5.9 75.8, 3 70.2, -0.7 62.6 M12.5 72.3 C4.8 76.1, 0 71.8, 3.3 65.2 M0.6 65.7 C3.1 47, 2.7 35.4, 1.4 19.3 M0.5 62.9 C0.3 46.2, 0.8 30.2, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">One lead, many</text><text class="sk-t sk-b" x="117" y="60.1" font-size="19.5" text-anchor="middle">helpers</text><g class="mm-n"><path class="sk-l2" d="M7.9 79.9 C6.8 94.6, 9.1 113, 6.6 166.3 M6.8 77 C6.6 109.7, 5.7 143.6, 7.4 163.9"/><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">shared folder, task</text><text class="sk-t" x="20" y="128" font-size="19.5" text-anchor="start">board</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">letters between them</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="205.0" width="234" height="146.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 265.5C242 265.5 242 225.5 236 225.5"/><path class="sk-l1" d="M248 267.1C242 267.1 242 227.1 236 227.1"/><path class="sk-f1" d="M11 205L223 205Q233 205 233 215L233 236Q233 246 223 246L11 246Q1 246 1 236L1 215Q1 205 11 205Z"/><path class="sk-l1" d="M10.7 205.7 C54.5 204, 94.8 205.8, 223.8 204.5 M11.2 205.4 C94.1 204.6, 178 205.5, 223.8 205.8 M223 205 C229.8 207, 233.3 210.4, 234.3 214.7 M222 205.1 C229.9 202.9, 235.1 210.1, 234.6 215.7 M233.6 213.7 C233.8 222, 231.4 231.4, 233.8 238 M232 215.5 C233.5 223.1, 232.9 231.6, 232.9 234.9 M233 236 C231.3 243.5, 227.8 245.8, 221.9 247.6 M234 236.8 C231.6 244.6, 231.5 245.2, 225.1 247.3 M224.3 247.1 C177.5 247.1, 132.9 247.9, 12.9 244.1 M223 246.9 C157.7 245.2, 91.6 245.9, 10.2 246.1 M11 246 C2.6 244, 3 243.3, 1.4 238 M10.4 244.4 C5.7 246.5, 1.8 243.4, 1.1 237.5 M2.9 235.7 C-0.9 229.7, 1.1 226.5, 2.2 212.9 M1.9 236.2 C1.5 227.8, 1.8 219.7, 0.5 215.1 M1 215 C2.5 206.7, 2.5 204.8, 11.4 206.8 M2.7 215.2 C2.2 210.3, 6.8 206.1, 9.4 207.2 M11 205 C11 205, 11 205, 11 205 M11 205 C11 205, 11 205, 11 205"/><text class="sk-t sk-b" x="117" y="232.1" font-size="19.5" text-anchor="middle">The longest way</text><g class="mm-n"><path class="sk-l1" d="M5.4 249.6 C6.5 269.2, 8.2 285.6, 4.9 339.1 M7.6 249.6 C7.2 267.6, 7.7 286.5, 6.1 337.6"/><text class="sk-t" x="20" y="275" font-size="19.5" text-anchor="start">41 minutes of work</text><text class="sk-t" x="20" y="309" font-size="19.5" text-anchor="start">26 minutes for a</text><text class="sk-t" x="20" y="334" font-size="19.5" text-anchor="start">team</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="377.0" width="234" height="146.0" rx="10"/><path class="sk-l4 sk-thick" d="M248 285.5C242 285.5 242 397.5 236 397.5"/><path class="sk-l4" d="M248 287.1C242 287.1 242 399.1 236 399.1"/><path class="sk-f4" d="M11 377L223 377Q233 377 233 387L233 408Q233 418 223 418L11 418Q1 418 1 408L1 387Q1 377 11 377Z"/><path class="sk-l4" d="M12.4 375.6 C53.9 377.2, 97.6 377.4, 222.3 377.3 M11.8 377.9 C61.6 376.1, 111.5 375.8, 222.6 377.3 M223 377 C230.8 378, 233.8 380.4, 235 389 M224.7 376.7 C227.7 378.3, 231.6 379.1, 235.5 386.1 M234.2 386.8 C233.4 392.8, 232.5 398.1, 234.9 409.9 M234 387.8 C233.2 393, 233 399.1, 232.3 407.2 M233 408 C230.9 416.7, 231.3 417.8, 222.2 418.9 M233.7 409 C231.3 414.8, 230.8 420.4, 224.4 418 M221.6 416.8 C166.1 421.9, 114.2 421.2, 12.9 417 M223.8 418.8 C141.5 419, 61.4 418.2, 10.4 418.3 M11 418 C3.7 416.5, 2.9 416.4, -1 408.9 M12.7 416.6 C6.6 416.9, -1.3 415, -1.2 409.8 M0.9 410 C0 399.8, 0 392.6, 3 385.9 M1.2 407.2 C0.3 404.3, 0.5 399, 1.8 386.7 M1 387 C-1 379.8, 4.6 378.2, 10.5 378.2 M-0.9 385.8 C1.9 380, 3.4 378.3, 11.3 374.7 M11 377 C11 377, 11 377, 11 377 M11 377 C11 377, 11 377, 11 377"/><text class="sk-t sk-b" x="117" y="404.1" font-size="19.5" text-anchor="middle">Not too many</text><g class="mm-n"><path class="sk-l4" d="M7.3 423.7 C3.9 439.4, 5.1 458.2, 7.5 507.6 M6.1 422.2 C7.6 445.1, 7.3 466.5, 7 509"/><text class="sk-t" x="20" y="447" font-size="19.5" text-anchor="start">each helper needs a</text><text class="sk-t" x="20" y="472" font-size="19.5" text-anchor="start">briefing</text><text class="sk-t" x="20" y="506" font-size="19.5" text-anchor="start">best with 5 or 6 here</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="86.5" width="234" height="146.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 255.5C358 255.5 358 107.0 364 107.0"/><path class="sk-l3" d="M352 257.1C358 257.1 358 108.6 364 108.6"/><path class="sk-f3" d="M377 86.5L589 86.5Q599 86.5 599 96.5L599 117.5Q599 127.5 589 127.5L377 127.5Q367 127.5 367 117.5L367 96.5Q367 86.5 377 86.5Z"/><path class="sk-l3" d="M376.2 87 C419.3 84.1, 462.5 86.4, 590.6 87.6 M376.6 86 C435.6 88, 493.8 86.7, 589.4 86.3 M589 86.5 C597.8 86.5, 600.4 87.9, 597.4 96.5 M589 85.7 C596.6 86.2, 599.2 90.6, 597.3 94.1 M600.8 97.5 C599.7 101, 600.2 106.4, 597.7 119.4 M599.8 95.5 C598.3 104.5, 598.5 112.5, 600 116.9 M599 117.5 C600.9 122.9, 596.4 127.3, 588.4 127.8 M599.5 118.7 C596.9 122.4, 596.1 128, 589.7 126.1 M588.7 127.8 C524.6 125.5, 457.6 127.1, 378.9 127.3 M588.7 128.3 C535.6 128.5, 483.8 128, 376.7 128 M377 127.5 C370.8 126.5, 368.8 122.6, 367 117.4 M376.6 126.2 C368.4 129.9, 366.5 124, 367.7 119.7 M364.9 117.5 C366.4 111.7, 368.7 104.6, 365.3 96.4 M366.4 118 C366.8 111.9, 366.8 107.4, 366.9 95.7 M367 96.5 C365.8 90.5, 368.2 84.7, 375.6 87.1 M366 98.2 C367.7 92.2, 371.1 88.1, 379.2 84.7 M377 86.5 C377 86.5, 377 86.5, 377 86.5 M377 86.5 C377 86.5, 377 86.5, 377 86.5"/><text class="sk-t sk-b" x="483" y="113.6" font-size="19.5" text-anchor="middle">Measured</text><g class="mm-n"><path class="sk-l3" d="M370.8 130.9 C374 147, 370.3 168.3, 371.8 217.9 M372.9 132.3 C371.8 157.9, 373 184, 374 218"/><text class="sk-t" x="386" y="156.5" font-size="19.5" text-anchor="start">30% against 20%</text><text class="sk-t" x="386" y="190.5" font-size="19.5" text-anchor="start">best team, first</text><text class="sk-t" x="386" y="215.5" font-size="19.5" text-anchor="start">results</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="298.5" width="234" height="146.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 275.5C358 275.5 358 319.0 364 319.0"/><path class="sk-l0" d="M352 277.1C358 277.1 358 320.6 364 320.6"/><path class="sk-f0" d="M377 298.5L589 298.5Q599 298.5 599 308.5L599 329.5Q599 339.5 589 339.5L377 339.5Q367 339.5 367 329.5L367 308.5Q367 298.5 377 298.5Z"/><path class="sk-l0" d="M377.8 297 C418.6 302.3, 461.4 299, 589.1 300.3 M377.3 298.5 C445.5 297.5, 512.1 297, 588.3 297.8 M589 298.5 C594.4 297.5, 600.9 302.4, 598.2 306.5 M587.3 297.2 C594.4 296.6, 600.8 299.6, 598.2 309.6 M597 310.7 C599.9 316, 597.4 321.6, 598.8 331.3 M599.6 307.8 C599.6 314.3, 600.2 320, 599.5 329.2 M599 329.5 C600.5 336.1, 595.5 339.2, 588.7 339.2 M599.2 330.9 C596.6 337.7, 595.4 338.1, 589.1 341.7 M589.8 341.3 C513.2 336.4, 438.9 336.5, 378.9 340.2 M589.6 340.3 C521.4 340.4, 453.6 340.3, 376.9 340.2 M377 339.5 C371.8 339, 368.8 335.7, 369.1 328.4 M379 338.4 C369.2 340.3, 368.4 335.6, 365.4 332 M367.3 327.5 C367.3 326.1, 367.7 319.1, 366.1 309.4 M367.8 329 C367.9 324.2, 367.6 318.3, 366.1 309.4 M367 308.5 C366.6 303.6, 370.2 298.2, 379.1 298.5 M366.8 308.8 C367.4 301.8, 372.8 300.3, 376 297.2 M377 298.5 C377 298.5, 377 298.5, 377 298.5 M377 298.5 C377 298.5, 377 298.5, 377 298.5"/><text class="sk-t sk-b" x="483" y="325.6" font-size="19.5" text-anchor="middle">Open worries</text><g class="mm-n"><path class="sk-l0" d="M372.7 345.1 C373.7 361.6, 373.8 376.5, 374.4 430.8 M373.7 342.7 C372.3 373.2, 372.7 403.9, 372.7 429.4"/><text class="sk-t" x="386" y="368.5" font-size="19.5" text-anchor="start">wrong choices, rough</text><text class="sk-t" x="386" y="393.5" font-size="19.5" text-anchor="start">windows</text><text class="sk-t" x="386" y="427.5" font-size="19.5" text-anchor="start">a gap on hard tasks</text></g></g></svg><figcaption>The whole page: copies of the model can work as a team, the longest chain of waiting sets the time, and the authors name what they have not tested.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)

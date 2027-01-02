---
title: "What Breaks in LLM Serving, and How to See It"
description: "Retry storms, preemption, long prompts and noisy neighbours, each reproduced in a simulator, with the metric and the alert that show it."
date: 2026-10-11
tags: [inference, serving, production, llm]
series: "LLM Inference from the Ground Up"
series_part: 24
motif: graph
accent: "#e8846b"
---

A server answers 13 requests per second without any trouble. Then it freezes for ten seconds. Its clients give up and send the same question again, while the server still works on the old copies. The freeze ends, the server runs at full speed again, and it never recovers. Over the whole run only **18.7% of its users got an answer** before they gave up. To cancel the abandoned copies sounds like the cure, but alone it brings only 21.1%. A server that also refuses new work when its queue is long answers **99.6%**.

Why does a short problem not end by itself, and how do you notice it in time? You need one idea from [the page on capacity](inference-capacity-of-one-server.md). Above a certain traffic, requests arrive faster than they leave, and the queue grows without end. Most failures here cross that line by accident. The others stop the streams or make one user wait for another.

A few words again. **TTFT** is the wait for the first token, **ITL** one gap between tokens and **TPOT** the average gap. The **p99** is the value that 99% of requests beat, and the **SLO** is the promise about these numbers. The **KV cache** is the engine's notes on each running request.

## What breaks in production

Some failures of LLM serving have nothing to do with the answers of the model. They are about queues, memory and clients, and they follow a few patterns. I reproduced four of them in the simulator, so you can recognise them. The simulated server runs Qwen2.5-0.5B in BF16, with step times [fitted to an Apple M5 Pro](inference-capacity-of-one-server.md#a-batching-engine-fills-its-seats-first) (median error 9%, worst 46%). Unless I say otherwise, a step has room for 2,048 tokens and a batch for 256 requests.

## Retry storms: a short hiccup that never ends

In the run from the opening, clients give up after 10 seconds and send the request again, up to 3 times. The server handles 13 requests per second of short answers with ease. At 60 seconds it freezes for 10 seconds.

<figure class="fig"><svg viewBox="0 0 760 300" role="img" aria-label="Simulated share of users answered within the timeout, by arrival time, after a 10-second freeze. Without retries the server recovers about 10 seconds after the freeze; with immediate retries and no cancellation it never recovers; when it cancels old copies and refuses new work at a long queue, it recovers soon."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="80.0" y1="240.0" x2="690.0" y2="240.0"/><text class="t-tick" x="72.0" y="244.0" text-anchor="end">0%</text><line class="grid" x1="80.0" y1="197.5" x2="690.0" y2="197.5"/><text class="t-tick" x="72.0" y="201.5" text-anchor="end">25%</text><line class="grid" x1="80.0" y1="155.0" x2="690.0" y2="155.0"/><text class="t-tick" x="72.0" y="159.0" text-anchor="end">50%</text><line class="grid" x1="80.0" y1="112.5" x2="690.0" y2="112.5"/><text class="t-tick" x="72.0" y="116.5" text-anchor="end">75%</text><line class="grid" x1="80.0" y1="70.0" x2="690.0" y2="70.0"/><text class="t-tick" x="72.0" y="74.0" text-anchor="end">100%</text><text class="t-tick" x="80.0" y="258.0" text-anchor="middle">0 s</text><text class="t-tick" x="202.0" y="258.0" text-anchor="middle">60 s</text><text class="t-tick" x="324.0" y="258.0" text-anchor="middle">120 s</text><text class="t-tick" x="446.0" y="258.0" text-anchor="middle">180 s</text><text class="t-tick" x="568.0" y="258.0" text-anchor="middle">240 s</text><text class="t-tick" x="690.0" y="258.0" text-anchor="middle">300 s</text><line class="axis" x1="80.0" y1="240.0" x2="690.0" y2="240.0"/><text class="t-tick" x="385.0" y="280.0" text-anchor="middle">arrival time (the engine freezes for 10 s at 60 s)</text><text class="t-tick" x="72.0" y="58.0" text-anchor="start">users who got an answer (simulated)</text><polyline class="l3" points="90.2,70.0 110.5,70.0 130.8,70.0 151.2,70.0 171.5,70.0 191.8,94.7 212.2,229.0 232.5,114.4 252.8,70.0 273.2,70.0 293.5,70.0 313.8,70.0 334.2,70.0 354.5,70.0 374.8,70.0 395.2,70.0 415.5,70.0 435.8,70.0 456.2,70.0 476.5,70.0 496.8,70.0 517.2,70.0 537.5,70.0 557.8,70.0 578.2,70.0 598.5,70.0 618.8,70.0 639.2,70.0 659.5,70.0 679.8,70.0"/><polyline class="l2" points="90.2,70.0 110.5,70.0 130.8,70.0 151.2,70.0 171.5,70.0 191.8,94.7 212.2,231.8 232.5,240.0 252.8,240.0 273.2,240.0 293.5,240.0 313.8,240.0 334.2,240.0 354.5,240.0 374.8,240.0 395.2,240.0 415.5,240.0 435.8,240.0 456.2,240.0 476.5,240.0 496.8,240.0 517.2,240.0 537.5,240.0 557.8,240.0 578.2,240.0 598.5,240.0 618.8,240.0 639.2,240.0 659.5,240.0 679.8,240.0"/><polyline class="l1" points="90.2,70.0 110.5,70.0 130.8,70.0 151.2,70.0 171.5,70.0 191.8,72.9 212.2,81.0 232.5,70.0 252.8,76.6 273.2,70.0 293.5,70.0 313.8,70.0 334.2,70.0 354.5,70.0 374.8,70.0 395.2,70.0 415.5,70.0 435.8,70.0 456.2,70.0 476.5,70.0 496.8,70.0 517.2,70.0 537.5,70.0 557.8,70.0 578.2,70.0 598.5,70.0 618.8,70.0 639.2,70.0 659.5,70.0 679.8,70.0"/><line class="l3" x1="80.0" y1="20.0" x2="102.0" y2="20.0"/><text class="t-tick" x="108.0" y="24.0" text-anchor="start">no retries</text><line class="l2" x1="192.0" y1="20.0" x2="214.0" y2="20.0"/><text class="t-tick" x="220.0" y="24.0" text-anchor="start">retry at once, server keeps working</text><line class="l1" x1="479.0" y1="20.0" x2="501.0" y2="20.0"/><text class="t-tick" x="507.0" y="24.0" text-anchor="start">retry, server cancels and refuses</text></svg><figcaption>Simulated: the share of users who got an answer on one of their attempts, by arrival time, after a 10-second freeze at 60 s. Immediate retries against a server that keeps working on abandoned requests never recover. A server that cancels them and also refuses new work at 64 waiting requests loses only a few users (corrected, see below).</figcaption></figure>

| Clients | Server | Users who got an answer | Attempts for 3,900 requests |
|---|---|---:|---:|
| do not retry | finishes abandoned requests | 95.8% | 3,900 |
| retry at once | finishes abandoned requests | **18.7%** | 13,413 |
| retry at once | cancels abandoned requests | 21.1% | 13,354 |
| wait, then retry | cancels abandoned requests | 21.7% | 13,308 |
| retry at once | cancels, and refuses at 64 waiting | **99.6%** | 4,225 |

Each attempt has its own limit of 10 seconds. A refused client also tries again after 10 seconds.

> [!WARNING] A correction
> An earlier version of this page said 100% with cancelling. That came from an error in my simulator: its clock went backwards when every request was cancelled during the freeze. So the freeze partly disappeared. I repaired the clock and ran everything again.

Why does cancelling not help more? The server takes the oldest request first, and the oldest has already used most of its 10 seconds. Many run out of time before their answer is complete, and that work is lost.

The limit on the queue helps because an accepted attempt has a better chance to finish in time. Still, 201 accepted attempts failed. The 99.6% counts an answer on any attempt: 94.9% had one within 10 seconds of their first try, and the longest wait for an answer was 40 seconds.

With two other random samples this server answered 98.8% and 97.9%. The limit must fit: at 128 waiting requests, only 38% got an answer.

In the second row, each request that times out comes back as a new one, while the server still works on the old one. The extra load keeps the queue long, so more requests time out, so more retries arrive. In this run it generated 425,460 tokens for attempts that finished too late.

The arithmetic of the loop is short. Suppose each attempt times out with the same chance $$p$$, and each client tries again up to $$r$$ times. Then the server receives

$$
\lambda' = \lambda \left(1 + p + p^2 + \dots + p^r\right)
$$

$$\lambda$$ is the traffic from real users, and each further term is the share that failed once more. When all is well, $$p = 0$$ and nothing changes. When everything times out, $$p = 1$$ and with $$r = 3$$ the server gets **4 times** its normal traffic: 52 requests per second instead of 13. In the simulation the average was 13,413 ÷ 3,900 = 3.4 attempts per request, over the healthy minute at the start as well. The real chance differs from attempt to attempt, so the formula is a simple picture. A server sized for 13 requests per second cannot climb out of that, even though the freeze is long over.

<figure class="scene3d"><div class="scene3d-box" data-scene="retry"></div><figcaption>Requests go over the top to the server, and the ones that time out come back below. Each round of retries puts one more layer of load on the server. Compare half with all: 24 or 52 requests per second instead of 13.</figcaption></figure>

Such a failure, which outlives its cause, is called a **metastable failure** (Bronson et al., 2021). The trigger is gone, and the overload feeds itself.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="A retry storm as a loop. A 10-second freeze makes a long queue. Requests time out, clients send them again, and the server works on both copies, so the queue grows. Refusing new work when the queue is long cuts the loop."><path class="sk-fbad" d="M26 14L252 14Q264 14 264 26L264 50Q264 62 252 62L26 62Q14 62 14 50L14 26Q14 14 26 14Z"/><path class="sk-lbad" d="M24.1 12.8 C72.9 15.6, 116.5 15.4, 250.5 12.8 M25.5 13.9 C104.1 16.2, 184.5 16.2, 251.9 13.3 M252 14 C259.1 12.6, 263.7 17.7, 264.5 27.7 M252.7 14.6 C262.4 13.5, 264.5 17.7, 264.7 28.2 M264 27.9 C264.5 35.3, 265.2 41, 263.6 52 M263.3 26.1 C263.1 32.9, 264.4 38.1, 264.4 50.9 M264 50 C262.6 57.7, 259.1 61.9, 250.7 64.2 M265.3 50.6 C262.9 56.7, 257.5 63, 249.7 59.7 M252.1 61.6 C170.4 64.2, 85.7 62.7, 27.9 63.1 M251.1 62.9 C197.6 61.2, 142.2 61.5, 26.8 61.8 M26 62 C19.6 63.8, 16 57.5, 12.3 48.6 M27.5 60.3 C18.5 64.1, 13 59.1, 16.3 51.2 M13.6 51.7 C16.1 40.3, 15.7 36, 14.4 27.3 M13.5 48.9 C13.5 40.4, 13.9 32.5, 14.3 26.6 M14 26 C14.7 19.7, 18.5 12.4, 27.3 12 M14.8 27.6 C15.5 17.3, 18.8 14.8, 27.6 15.7 M26 14 C26 14, 26 14, 26 14 M26 14 C26 14, 26 14, 26 14"/><text class="sk-t sk-b" x="139" y="44.8" font-size="20" text-anchor="middle">a 10-second freeze</text><path class="sk-lbad sk-dash" d="M139.9 67.9 C138.5 71.6, 140.8 79, 138.6 99.3 M138.8 65 C139.2 77.3, 138.3 90.8, 139.4 96.9"/><path class="sk-lbad" d="M138.9 98.3 C138.1 95.2, 135.9 93.7, 132.6 86.7 M139.1 98.1 C136.4 93.4, 134.1 89.3, 132.6 87.2"/><path class="sk-lbad" d="M138.4 97.9 C139.8 96.5, 141.8 93.9, 144.9 87.6 M139.2 97.9 C140.1 95.3, 141.8 93.1, 145.4 87.1"/><text class="sk-t sk-cq" x="282" y="45" font-size="19.5" text-anchor="start">gone soon, but the loop goes on</text><path class="sk-f2" d="M26 104L252 104Q264 104 264 116L264 168Q264 180 252 180L26 180Q14 180 14 168L14 116Q14 104 26 104Z"/><path class="sk-l2" d="M27.3 102.7 C71.7 104.2, 118.2 104.3, 251.3 104.3 M26.8 104.9 C79.9 103, 133.1 102.7, 251.6 104.3 M252 104 C261.1 105, 264.8 108.1, 266 118 M253.7 103.7 C258 105.3, 262.6 106.7, 266.5 115.1 M265.2 115.8 C264.1 128.9, 263.2 141.2, 265.9 169.9 M265 116.8 C264.5 130.6, 264.3 145.4, 263.3 167.2 M264 168 C261.9 178, 261.7 179.8, 251.2 180.9 M264.7 169 C262.3 176.1, 261.1 182.4, 253.4 180 M250.6 178.8 C191.5 184, 135.9 183.3, 27.8 179 M252.8 180.8 C165.2 181, 79.7 180.2, 25.4 180.3 M26 180 C17.4 178.5, 15.9 177.7, 12 168.9 M27.7 178.6 C20.2 178.9, 11.7 176.3, 11.8 169.8 M13.9 170 C13.1 148.1, 13.1 129.1, 16 114.9 M14.2 167.2 C13.6 157.8, 13.8 146, 14.8 115.7 M14 116 C12 107.5, 18.2 105.2, 25.5 105.2 M12.1 114.8 C14.9 107.6, 17.1 105.3, 26.3 101.7 M26 104 C26 104, 26 104, 26 104 M26 104 C26 104, 26 104, 26 104"/><text class="sk-t sk-b" x="139" y="136" font-size="20" text-anchor="middle">long queue</text><text class="sk-t sk-cq" x="139" y="161.6" font-size="19.5" text-anchor="middle">everybody waits</text><path class="sk-f2" d="M348 104L574 104Q586 104 586 116L586 168Q586 180 574 180L348 180Q336 180 336 168L336 116Q336 104 348 104Z"/><path class="sk-l2" d="M348.3 105.5 C391.5 105.4, 437.7 106.6, 574.4 102.8 M347.3 104.2 C406.2 104.3, 463.8 103.5, 574 104 M574 104 C581.4 104.5, 587.1 107.1, 584 114.8 M574.8 103.4 C581.5 102, 588 107.8, 583.9 114.3 M587.5 116.4 C584.1 134.3, 583.9 155.1, 586.3 169.9 M585.8 117 C586.4 128.1, 586.4 140.2, 586.2 168.4 M586 168 C585.9 176.4, 583.2 182, 573.3 178.4 M586.6 166.9 C586.6 177.7, 580.3 181.4, 572.5 179.3 M575 179.6 C511.3 180.9, 447.8 179.5, 349.8 179.4 M574.3 180.8 C524.8 180.1, 476 180.4, 348.5 180.4 M348 180 C339.9 180.9, 337.9 176.1, 337.2 168.4 M346.5 178.6 C337.6 178.1, 334.6 176.1, 335.2 167.5 M334.9 166.8 C337.3 148.3, 334.1 130.5, 333.9 115.4 M336.9 167.9 C334.9 152.4, 336.1 134.4, 336.4 116.5 M336 116 C334.4 108.1, 341.3 105.9, 349.3 102.7 M334.6 114 C336.8 106.4, 342.5 102.9, 346.7 104.4 M348 104 C348 104, 348 104, 348 104 M348 104 C348 104, 348 104, 348 104"/><text class="sk-t sk-b" x="461" y="136" font-size="20" text-anchor="middle">requests time out</text><text class="sk-t sk-cq" x="461" y="161.6" font-size="19.5" text-anchor="middle">after 10 seconds</text><path class="sk-f2" d="M348 252L574 252Q586 252 586 264L586 316Q586 328 574 328L348 328Q336 328 336 316L336 264Q336 252 348 252Z"/><path class="sk-l2" d="M347.2 252.5 C393.1 249.6, 439.1 251.8, 575.6 253 M347.6 251.5 C410.5 253.5, 472.6 252.2, 574.4 251.8 M574 252 C584.1 252, 587.4 254.1, 584.4 264 M574 251.2 C582.9 251.7, 586.2 256.8, 584.3 261.6 M587.8 265 C586.5 277.4, 587 291.7, 584.7 317.9 M586.8 263 C585.6 283.9, 585.7 303.8, 587 315.4 M586 316 C587.9 322.7, 582.8 327.8, 573.4 328.3 M586.5 317.2 C583.9 322.3, 582.4 328.5, 574.7 326.6 M573.7 328.3 C505.3 325.9, 434 327.4, 349.8 327.8 M573.7 328.8 C517.1 329, 461.8 328.5, 347.7 328.5 M348 328 C340.4 327, 337.8 322.5, 336 315.9 M347.6 326.7 C338 330.4, 335.5 323.9, 336.7 318.2 M333.9 316 C335.1 300.8, 337.5 284.4, 334.3 263.9 M335.4 316.5 C335.6 303.3, 335.5 291.6, 335.9 263.2 M336 264 C334.8 256.6, 337.9 250.2, 346.6 252.6 M335 265.7 C336.7 258.3, 340.8 253.6, 350.2 250.2 M348 252 C348 252, 348 252, 348 252 M348 252 C348 252, 348 252, 348 252"/><text class="sk-t sk-b" x="461" y="284" font-size="20" text-anchor="middle">clients retry</text><text class="sk-t sk-cq" x="461" y="309.6" font-size="19.5" text-anchor="middle">the same question again</text><path class="sk-f2" d="M26 252L252 252Q264 252 264 264L264 316Q264 328 252 328L26 328Q14 328 14 316L14 264Q14 252 26 252Z"/><path class="sk-l2" d="M24.1 251.5 C72.6 250.8, 114.7 254.1, 251 251.5 M25.9 252.7 C92.8 254.8, 161.3 254.8, 252.8 251.6 M252 252 C260.4 251.5, 265.7 257.5, 262.8 265.2 M251.1 251 C262.3 253.5, 262.5 257.8, 262.8 265.9 M266.1 265.6 C262.5 276.8, 263.7 284.8, 265.4 317.9 M263.6 263.1 C263.5 281.4, 263.9 298.6, 263.6 316.7 M264 316 C263.5 325.5, 260.3 330, 251.5 330.2 M264.3 315.1 C264.3 323.9, 257.5 327.6, 249.9 325.9 M250.4 329.1 C177.3 327.9, 102 328.8, 27.8 328.3 M251.2 328.8 C187.5 329.9, 123.7 328.7, 26.7 328.6 M26 328 C19 329.5, 15.8 325.2, 12.9 315.4 M26.8 326.8 C16.5 329.6, 14.5 323.7, 16.1 315.8 M15.3 317.2 C16.7 301, 15.8 290.2, 12.7 264.4 M14.1 314.9 C14.2 297.9, 13 280.1, 13.5 264.1 M14 264 C13.2 257.2, 16.9 251, 26.4 250.1 M13.4 265 C14.5 257.1, 17.1 251.2, 26.6 252.9 M26 252 C26 252, 26 252, 26 252 M26 252 C26 252, 26 252, 26 252"/><text class="sk-t sk-b" x="139" y="284" font-size="20" text-anchor="middle">double work</text><text class="sk-t sk-cq" x="139" y="309.6" font-size="19.5" text-anchor="middle">old copy and new copy</text><path class="sk-l2 sk-thick" d="M270.9 140.3 C280.9 144.3, 293.2 140.6, 329.1 144.1 M270.3 142 C289.5 141.9, 307 141.3, 328.2 141.2"/><path class="sk-l2" d="M328.9 142.6 C327.1 143.6, 324.9 144, 318.4 148.8 M329.2 141.7 C325.2 144.3, 321.5 146.9, 317.7 148.3"/><path class="sk-l2" d="M328.4 142.2 C326.2 140.5, 324 138.7, 317.3 134.8 M329.4 142.2 C324.7 139.4, 320.7 137.1, 317.9 135.6"/><path class="sk-l2 sk-thick" d="M462.6 185.3 C461.3 196.6, 461 208.4, 460.7 246.2 M460.3 185.7 C462.7 208.3, 462.3 230.7, 461.6 245.6"/><path class="sk-l2" d="M461.1 244.3 C460.4 242, 458.8 240.2, 454.7 233.6 M460.9 244.6 C459.8 242.5, 458.1 240.7, 454.7 234"/><path class="sk-l2" d="M460.7 245.5 C462.2 243.3, 463.2 240.4, 467 234.6 M461 245.1 C462.4 242.2, 464.3 239.9, 467.5 233.9"/><path class="sk-l2 sk-thick" d="M326.8 290.3 C318.6 290.7, 305.7 289.8, 269.3 290.3 M329.4 289.5 C313.5 288.3, 299.5 288.3, 269.8 289.8"/><path class="sk-l2" d="M270.3 289.7 C271.8 288.5, 275.1 287.3, 281.4 282.8 M270.3 290.3 C273.3 288.5, 276.4 286.5, 281.2 283.1"/><path class="sk-l2" d="M269.9 289.3 C272.5 290.8, 274.2 292.7, 281.8 297.1 M269.6 290 C273.3 292.2, 276.5 293.8, 281.4 296.4"/><path class="sk-l2 sk-thick" d="M137.4 247.2 C137.9 236.3, 140.3 222.9, 137.8 186.4 M138.4 245.3 C138.9 228.1, 138.4 210.1, 138 186"/><path class="sk-l2" d="M139.6 187 C140.3 189.7, 142.4 191.8, 145.8 198.8 M138.9 187.2 C141.6 190.8, 143.6 194.4, 145.5 198.5"/><path class="sk-l2" d="M139.1 186.6 C138.3 189.3, 136.1 191.9, 132.8 198.2 M139.1 187 C136.7 191, 133.9 194.7, 132.3 198.4"/><path class="sk-lbad sk-thick" d="M126.1 203.8 C131 210.3, 137.4 217.2, 149.4 228.5 M127.5 205.1 C135.8 215.1, 145.4 224.8, 151.4 230.4"/><path class="sk-lbad sk-thick" d="M148.8 207.1 C147.3 209.4, 139.5 217.5, 126.8 231.1 M151.9 206.4 C140.9 215, 131.5 224.6, 127.8 230.1"/><text class="sk-t sk-c3 sk-b" x="166" y="212" font-size="20" text-anchor="start">cut it here: refuse</text><text class="sk-t sk-c3 sk-b" x="166" y="236" font-size="20" text-anchor="start">when the queue is long</text><text class="sk-t sk-b" x="300" y="366" font-size="20" text-anchor="middle">users who got an answer</text><path class="sk-fbad" d="M26 382L280 382Q292 382 292 394L292 444Q292 456 280 456L26 456Q14 456 14 444L14 394Q14 382 26 382Z"/><path class="sk-lbad" d="M26.8 382 C75.7 383.9, 127.4 384, 280.9 381.4 M25.3 381.7 C82.3 380.2, 137.8 379.8, 279.3 381.9 M280 382 C289.4 382.6, 293.4 385.9, 292.2 395.3 M279.6 381.9 C286.5 384.1, 289.8 388.2, 292.5 394.4 M289.9 395.5 C294.3 411.7, 293 429.3, 291.1 445.5 M291.1 393.5 C291.8 406, 292.8 416.7, 291 443.3 M292 444 C290.8 451.2, 286 455.5, 281.4 455.6 M290.3 442.3 C292.5 450.9, 287.8 456.7, 280.4 453.6 M281 456.9 C208.8 457.4, 136.7 458.2, 27.7 455.1 M280.7 456.6 C229 455.3, 175.8 455.9, 25.7 456.4 M26 456 C18.3 454.8, 15.4 450.6, 12.7 444.5 M26.6 455.8 C17.9 455.9, 13.4 453.7, 12 443.8 M13.4 445.4 C14.2 427.4, 13.8 413.6, 14 393.1 M13.8 443.6 C14.7 425.1, 15.4 404.9, 13.7 393.9 M14 394 C15 386.7, 19 382.8, 26.3 382.4 M15.4 393.1 C12.4 384.6, 17 380.4, 28.1 384.1 M26 382 C26 382, 26 382, 26 382 M26 382 C26 382, 26 382, 26 382"/><text class="sk-t sk-b" x="153" y="411.8" font-size="24" text-anchor="middle">18.7%</text><text class="sk-t sk-cq" x="153" y="442.5" font-size="19.5" text-anchor="middle">retries, no cancelling</text><path class="sk-f3" d="M320 382L574 382Q586 382 586 394L586 444Q586 456 574 456L320 456Q308 456 308 444L308 394Q308 382 320 382Z"/><path class="sk-l3 sk-hatch" d="M310.7 385.4 C310.7 385.4, 310.7 385.4, 310.7 385.4 M310.7 385.4 C310.7 385.4, 310.7 385.4, 310.7 385.4 M311.3 397.8 C314.2 396.1, 316.1 392.7, 324.5 385.2 M311.8 399 C314.7 393.4, 319.8 390.2, 321.8 385.9 M313 410.7 C319.7 402.2, 326.2 394.7, 336.8 386 M311.5 411.8 C318.7 402.7, 327.6 393.4, 334.4 384.9 M311.7 427.2 C324.9 411.9, 339 394.2, 347.9 385.6 M309.7 426.2 C322.4 413.8, 334.3 400.2, 347.4 383.9 M312.8 439.2 C320.6 423.9, 335.6 410.4, 359.8 386.4 M310.9 439.4 C329.3 420.1, 349 398.2, 358.2 385.8 M312.1 452.5 C333.7 428, 358.7 399.4, 372.6 385.5 M310.6 453.5 C331.4 429.8, 351.6 408.2, 370.7 385.7 M323.7 454.3 C337.1 437.7, 349.1 421.6, 380.4 385.3 M323.7 452.2 C344.5 427.4, 367.2 402.5, 382.1 385 M336.4 451.7 C349.4 435.2, 365.8 421.2, 392.6 383.7 M335.7 453.7 C358.4 426.1, 382.6 401, 395 384.8 M349.4 454.3 C363.6 436.5, 379 417.7, 408.1 384.2 M348.3 452.9 C358.6 438, 372.8 423.6, 405.7 385.9 M360.5 455 C376.3 434, 389 415.6, 418.6 385.7 M358.5 453.4 C382.2 425.9, 406.8 397.4, 418.1 384.1 M369.7 455.1 C392.6 428, 410.4 406.1, 431.3 384.8 M370.6 454.1 C388.3 433.9, 405 413.7, 431 384.6 M384.5 452.3 C398.6 437.3, 416.1 417.1, 442.4 386 M382.5 453.6 C395.8 437.2, 410.2 421.7, 443.2 384.7 M396.9 452.7 C408.7 438.4, 424.5 420.1, 455.3 386.5 M395.3 452.7 C407 438.7, 420.5 424.6, 453.4 385.8 M405.6 455.2 C429.4 429.3, 449.2 403.9, 466 383.4 M407.1 452.7 C425.3 432.8, 442.2 412.3, 466 384.1 M420.8 453.6 C441.1 427.5, 464.1 399.8, 477.5 384.1 M420 453.4 C433.7 434.8, 449.5 417.8, 479 384.6 M429 455.7 C448.6 430, 468.6 408.2, 490.1 383.1 M429.4 452.8 C453.6 426.7, 476.4 402.3, 489.6 384.7 M440.7 451.5 C459.6 434.2, 479.7 408.7, 501 385.7 M443 452.3 C462.8 428.6, 483.9 404, 503.1 384.5 M456.1 454.2 C473.4 429.8, 492.1 411.3, 513.9 384.4 M455.1 453.5 C466.5 437.7, 480 422.2, 513.2 385.7 M468.2 455 C479.1 437.4, 490.4 425.9, 523.6 383.7 M465.9 452.8 C482.4 433.5, 499 415, 525.3 384.2 M476.6 451.3 C496.6 431, 511.2 414.4, 536 383.8 M479.1 453.8 C495.1 432.8, 512.2 414.2, 537.6 384.1 M492 453.1 C506.3 435.8, 519.6 416.3, 548.4 383.9 M491.6 452.2 C507.3 433.8, 523.8 413.7, 549.4 386 M501.4 454.1 C523.9 427.2, 546.2 405.8, 563.1 384.1 M502.6 454.4 C516.8 436.7, 529 422.3, 560.6 384 M515.2 452.4 C526.8 439.3, 538 425.5, 575.3 383 M515 452.9 C527.4 436.9, 542.1 422.2, 572.8 385.4 M524.5 451.9 C543.8 431.2, 565.9 412.8, 584.8 384.5 M527 453.1 C537.4 437.9, 550.6 425.4, 584.5 386.5 M539.5 452.4 C548.3 437.8, 561 428, 586.5 398.7 M538.7 453.3 C550.9 437.1, 564.1 422.9, 584.9 400.3 M550 451.6 C559.3 443.8, 565.1 433, 584.5 412 M549.1 452 C556.2 443.7, 564 436.1, 584 414.6 M560.8 451.6 C568.3 445.7, 576.1 436.8, 582.7 429.2 M561.4 453.5 C566.3 447.3, 572 442, 583.4 426.4 M572.7 453.5 C577.1 447.8, 582.7 446.6, 583.7 441.1 M572.7 454.3 C577.3 449.6, 579.7 446.6, 584.1 441.5"/><path class="sk-l3" d="M318.7 383.7 C369.1 381.3, 420.5 379.8, 573.5 382.1 M319.9 382.2 C386.2 383, 453.7 383.3, 574 381.4 M574 382 C580 381.6, 587.9 383.9, 586.9 393.3 M572 381.5 C583.3 382.5, 585.4 385.2, 587.4 392.9 M584.5 392.3 C587.3 406.5, 587.5 416, 586.2 445.5 M584.9 393.9 C587.1 411.1, 586.2 426.7, 586.7 443.5 M586 444 C584.4 452.4, 583.5 455.5, 575.7 455 M584 442.5 C586.1 454.1, 581.1 454.8, 573.8 457.3 M572.5 454.8 C489.5 456.5, 404.3 459.5, 321.7 455.9 M573.7 456.6 C504 455.4, 435.6 456.3, 319.9 456.6 M320 456 C313.4 455.3, 309.4 451.7, 308.8 443.5 M318.5 456 C312.7 454.4, 309.2 453.3, 308.8 444.2 M309.8 443.3 C308.2 431.9, 305.8 420.5, 308.7 394.1 M307 444.8 C308.6 432.7, 307 422.6, 309 393.4 M308 394 C309.9 387.8, 310.7 379.8, 319.4 381.8 M305.9 396.1 C306.1 387.3, 312.7 380.7, 318.9 379.6 M320 382 C320 382, 320 382, 320 382 M320 382 C320 382, 320 382, 320 382"/><text class="sk-t sk-b" x="447" y="411.8" font-size="24" text-anchor="middle">99.6%</text><text class="sk-t sk-cq" x="447" y="442.5" font-size="19.5" text-anchor="middle">cancel and refuse early</text></svg><figcaption>In short: a retry storm feeds itself. The freeze is over, but each retry makes the queue longer, and the long queue causes the next retry. A server that refuses work at a long queue, and cancels old copies, cuts the loop.</figcaption></figure>

Three defences:

1. **Cancel abandoned work.** When the client disconnects, abort the request and free its KV cache. Both engines do this: vLLM with `with_cancellation` around its API handlers, SGLang with `abort_request`. It helps only if every proxy on the way passes the disconnect on. In this run it was not enough alone.
2. **Wait before a retry, and limit retries.** Wait longer after each failure, and add a random part so that clients do not come back together. In this run a random wait of up to 2, 4 and 8 seconds did not help. The server had too little room to recover. Be careful once an answer has started: a second try can repeat text, or an action that the model took with a tool. Retry by itself only what is safe to repeat.
3. **Refuse early.** This made the difference here. A request that is rejected at once costs the GPU nothing. One that is accepted and then abandoned can cost its prefill and part of its decode. My limit counts only waiting requests. vLLM's `--max-num-queued-reqs` counts waiting and running ones together, over all data-parallel copies, and answers HTTP 503 at the limit. Such a total does not fix the length of the queue. In a freeze only a few requests may be running, and then many more can wait. So test the number with a failure like this one, or limit the waiting requests in your gateway.

## Preemption storms: when the KV cache is too small

Sometimes the running requests need more KV cache than there is. Then vLLM normally evicts the newest one and computes it again later ([when memory runs out](inference-running-vllm.md#when-memory-runs-out-anyway)). SGLang calls this retraction and chooses its victims by another rule. A little is harmless. A lot of it is work done twice, and long pauses in the streams of the victims.

I gave the simulated engine a small KV cache on purpose, 100,000 tokens, and longer answers (median 256 tokens).

<figure class="fig"><svg viewBox="0 0 760 280" role="img" aria-label="Simulated with a deliberately small KV cache: no preemptions up to 3 requests per second, then about a thousand, and the longest pause inside a streamed answer jumps from 0.2 seconds to several seconds."><defs><marker id="ah6" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="80.0" y1="220.0" x2="350.0" y2="220.0"/><text class="t-tick" x="72.0" y="224.0" text-anchor="end">0</text><line class="grid" x1="80.0" y1="154.4" x2="350.0" y2="154.4"/><text class="t-tick" x="72.0" y="158.4" text-anchor="end">500</text><line class="grid" x1="80.0" y1="88.7" x2="350.0" y2="88.7"/><text class="t-tick" x="72.0" y="92.7" text-anchor="end">1,000</text><text class="t-tick" x="80.0" y="238.0" text-anchor="middle">2</text><text class="t-tick" x="147.5" y="238.0" text-anchor="middle">3</text><text class="t-tick" x="215.0" y="238.0" text-anchor="middle">4</text><text class="t-tick" x="282.5" y="238.0" text-anchor="middle">5</text><text class="t-tick" x="350.0" y="238.0" text-anchor="middle">6</text><line class="axis" x1="80.0" y1="220.0" x2="350.0" y2="220.0"/><text class="t-tick" x="215.0" y="260.0" text-anchor="middle">requests per second</text><text class="t-tick" x="72.0" y="38.0" text-anchor="start">preemptions (simulated)</text><polyline class="l2" points="80.0,220.0 147.5,220.0 215.0,95.9 282.5,76.9 350.0,72.2"/><circle class="s2" cx="80.0" cy="220.0" r="3.5"/><circle class="s2" cx="147.5" cy="220.0" r="3.5"/><circle class="s2" cx="215.0" cy="95.9" r="3.5"/><circle class="s2" cx="282.5" cy="76.9" r="3.5"/><circle class="s2" cx="350.0" cy="72.2" r="3.5"/><line class="grid" x1="450.0" y1="220.0" x2="720.0" y2="220.0"/><text class="t-tick" x="442.0" y="224.0" text-anchor="end">0 ms</text><line class="grid" x1="450.0" y1="185.0" x2="720.0" y2="185.0"/><text class="t-tick" x="442.0" y="189.0" text-anchor="end">1.00 s</text><line class="grid" x1="450.0" y1="149.9" x2="720.0" y2="149.9"/><text class="t-tick" x="442.0" y="153.9" text-anchor="end">2.00 s</text><line class="grid" x1="450.0" y1="114.9" x2="720.0" y2="114.9"/><text class="t-tick" x="442.0" y="118.9" text-anchor="end">3.00 s</text><line class="grid" x1="450.0" y1="79.8" x2="720.0" y2="79.8"/><text class="t-tick" x="442.0" y="83.8" text-anchor="end">4.00 s</text><text class="t-tick" x="450.0" y="238.0" text-anchor="middle">2</text><text class="t-tick" x="517.5" y="238.0" text-anchor="middle">3</text><text class="t-tick" x="585.0" y="238.0" text-anchor="middle">4</text><text class="t-tick" x="652.5" y="238.0" text-anchor="middle">5</text><text class="t-tick" x="720.0" y="238.0" text-anchor="middle">6</text><line class="axis" x1="450.0" y1="220.0" x2="720.0" y2="220.0"/><text class="t-tick" x="585.0" y="260.0" text-anchor="middle">requests per second</text><text class="t-tick" x="442.0" y="38.0" text-anchor="start">longest pause in a stream (ITL max)</text><polyline class="l1" points="450.0,213.8 517.5,213.6 585.0,65.5 652.5,90.9 720.0,120.3"/><circle class="s1" cx="450.0" cy="213.8" r="3.5"/><circle class="s1" cx="517.5" cy="213.6" r="3.5"/><circle class="s1" cx="585.0" cy="65.5" r="3.5"/><circle class="s1" cx="652.5" cy="90.9" r="3.5"/><circle class="s1" cx="720.0" cy="120.3" r="3.5"/></svg><figcaption>Simulated with a small KV cache: preemptions and the longest pause inside a streamed answer, against the request rate. Nothing up to 3 requests per second, then about a thousand preemptions.</figcaption></figure>

Up to 3 requests per second there was no preemption, and no stream paused for more than 184 ms. At 4 there were 945, and they caused about 880,000 extra prefill tokens. One stream stopped for 4.4 seconds. Like the queue, this is a cliff.

Watch the **rate** of `vllm:num_preemptions_total` or `sglang:num_retracted_requests_total`. Then give the cache more room: an FP8 KV cache, a lower `--max-num-seqs`, or more replicas. Keep `--max-model-len` no longer than you need.

## Long prompts stop everybody else

One user pastes a 16,000-token document while others are chatting. If the engine reads that prompt in one step, every other stream stops while it does. [Chunked prefill](inference-continuous-batching.md#chunked-prefill) cuts it into pieces that share each step with everyone's decode.

In the simulation the other streams stopped for **1.9 seconds** without chunks. With a budget of 2,048 tokens per step, the longest pause was **341 ms**. The long prompt itself waited a little longer for its first token, 2.1 s against 1.9 s. That is the price of fairness. The longest prompt I measured had 4,096 tokens, so the times for 16,000 are an extrapolation.

> [!PAPER] Agrawal et al. (2024), Sarathi-Serve · Figure 7 · page 6
> [![Figure 7 of Sarathi-Serve: timelines of four schedulers as requests C and D enter while A and B are decoding. vLLM runs the prefills of C and D first, stalling the decodes of A and B; Orca mixes them into one long iteration, also stalling them; FasterTransformer finishes A and B's decodes before starting C and D, stalling the prefills; Sarathi-Serve splits the prefills into chunks that share iterations with decodes, with no stalls](/img/serving/paper-sarathi-stall.png)](/img/serving/paper-sarathi-stall.png)
>
> **What it says:** requests C and D arrive while A and B are writing. The vLLM of early 2024 and Orca stall A and B. FasterTransformer makes C and D wait. Sarathi-Serve cuts the prefills into chunks, and nobody stalls.
>
> **What it means:**
>
> The gap in the rows of A and B is our 1.9-second pause. The paper calls it a generation stall: someone else's prefill sits between two of your words.
>
> Chunked prefill is now on by default in vLLM. Its token budget, `--max-num-batched-tokens`, sets the trade. A smaller budget gives shorter pauses for the streams and a slower first word for long prompts.

## Noisy neighbours

Tenant A sends ordinary chats at 4 requests per second. Then tenant B sends 40 prompts of 6,000 tokens within 10 seconds. The order is first come, first served.

For the next 30 seconds, A's median TTFT was **6.8 seconds** instead of 65 ms, and its p99 was 16.8 seconds instead of 302 ms. Nothing was wrong with A's requests. They stood in line behind B's.

The defences are rate limits per tenant, and queues or priorities per tenant. vLLM has `--scheduling-policy priority`, where a lower number goes first. SGLang has `--enable-priority-scheduling`, where a higher number goes first by default. Your gateway must set the number, or every tenant will claim the best one. Very large tenants can get their own replicas.

## The dashboard and the alerts

Each of these patterns leaves a trace in the metrics. The names come from the source code of each engine. SGLang exports them only with `--enable-metrics`. "Same name" means with `sglang:` in front.

| Watch | Alert when | vLLM | SGLang |
| --- | --- | --- | --- |
| First-token latency | p99 above the SLO for several minutes | `vllm:time_to_first_token_seconds` | same name |
| Speed of each answer | p99 above the TPOT SLO | `vllm:request_time_per_output_token_seconds` | same name |
| Single long pauses | p99 above its own, higher limit, or the count of gaps above a stall limit | `vllm:inter_token_latency_seconds` | same name |
| Whole request | p99 drifting up | `vllm:e2e_request_latency_seconds` | same name |
| Queue | above zero and growing (scale out) | `vllm:num_requests_waiting` | `sglang:num_queue_reqs` |
| Batch | near `--max-num-seqs` (SGLang: `--max-running-requests`) | `vllm:num_requests_running` | `sglang:num_running_reqs` |
| KV memory | above about 90% for long periods | `vllm:kv_cache_usage_perc` | `sglang:token_usage` |
| Preemption | rate rising | `vllm:num_preemptions_total` | `sglang:num_retracted_requests_total` |
| Prefix cache | hit rate dropping after a deploy | `vllm:prefix_cache_hits_total` / `vllm:prefix_cache_queries_total` | `sglang:cache_hit_rate` |
| Time in queue | grows while running stays flat | `vllm:request_queue_time_seconds` | `sglang:queue_time_seconds` |

Names that end in `_total` are counters: they only grow, and start again at zero when the server restarts. Look at their growth in the last minutes, or an old good week hides a bad day. `rate` does this and handles restarts. Here is the share of prompt tokens found in the prefix cache:

```promql
sum(rate(vllm:prefix_cache_hits_total[5m])) / sum(rate(vllm:prefix_cache_queries_total[5m]))
```

ITL and TPOT need different limits. In [the load sweep](inference-capacity-of-one-server.md#a-batching-engine-fills-its-seats-first) the SLO was TTFT ≤ 1 s and TPOT ≤ 50 ms. At 4 requests per second, 99.9% of requests kept it, and the TPOT p99 was 42 ms. But the p99 of the single gaps was 118 ms. An alert at 50 ms on ITL would ring all day.

The latency metrics are histograms. Add the buckets of all servers first, then ask for the percentile:

```promql
histogram_quantile(0.99, sum by (le) (rate(vllm:inter_token_latency_seconds_bucket[5m])))
```

Long answers have more gaps and weigh more, and a few terrible gaps can hide. In the run with the 1.9-second pause, the p99 of all gaps was 116 ms. With chunks it was 135 ms, although nobody stopped for long. So also count the gaps above a limit such as 1 second.

My simulator records every token. When a real engine produces several tokens at once, vLLM records one gap, and SGLang divides it among them. The server can also collect tokens before it sends them. So measure the gaps at the client too.

Two good p99 values also do not prove that 99% of requests met both limits. Count the requests that met both.

Add the view from outside: errors and timeouts at the gateway, TTFT at the client, and retries per request. Alert on what users feel, and use the rest to explain it.

<details>
<summary>Research notes: the output of the failure runs</summary>

This is the output of sections 1 and 2 of `failures.py`, after the repair. In section 2, an earlier version also counted some tokens twice after a preemption. It showed 962 preemptions at 4 requests per second.

```text
1. RETRY STORM: 13 requests/s of short answers (~32 tokens), client timeout 10 s, up to 3 retries.
   The engine freezes for 10 s at t = 60 s. Success = the user got an answer within the timeout on some attempt.
   no retries                : attempts   3900 for 3900 requests, success  95.8%, refused     0,
                               first 10 s of arrivals with >= 95% success after the freeze began: t = 80.0 s, tokens on attempts that finished too late: 5,707
   retry at once, no cancel  : attempts  13413 for 3900 requests, success  18.7%, refused     0,
                               first 10 s of arrivals with >= 95% success after the freeze began: t = None s, tokens on attempts that finished too late: 425,460
   retry at once, cancel     : attempts  13354 for 3900 requests, success  21.1%, refused     0,
                               first 10 s of arrivals with >= 95% success after the freeze began: t = None s, tokens on attempts that finished too late: 183
   backoff + jitter, cancel  : attempts  13308 for 3900 requests, success  21.7%, refused     0,
                               first 10 s of arrivals with >= 95% success after the freeze began: t = None s, tokens on attempts that finished too late: 124
   cancel, refuse at 64      : attempts   4225 for 3900 requests, success  99.6%, refused   139,
                               first 10 s of arrivals with >= 95% success after the freeze began: t = 70.0 s, tokens on attempts that finished too late: 599
   cancel, refuse at 128     : attempts  12042 for 3900 requests, success  38.0%, refused  6017,
                               first 10 s of arrivals with >= 95% success after the freeze began: t = None s, tokens on attempts that finished too late: 4,149
   cancel, refuse at 64: 94.9% had their answer within 10 s of the first try; the longest wait was 39.9 s; 201 accepted attempts failed
   The same with other random requests, success with seeds 31, 32, 33:
   no retries                :  95.8%   94.6%   93.2%
   retry at once, no cancel  :  18.7%   19.4%   19.4%
   retry at once, cancel     :  21.1%   20.9%   21.0%
   backoff + jitter, cancel  :  21.7%   21.4%   21.7%
   cancel, refuse at 64      :  99.6%   98.8%   97.9%
   cancel, refuse at 128     :  38.0%   40.7%   34.7%

2. PREEMPTION: KV cache limited to 100,000 tokens (all memory, on purpose); outputs median 256 tokens
 rate  preemptions   extra prefill  TPOT p99  ITL p99  ITL max  E2E p99
    2            0               0      36ms     93ms    176ms   47.7s
    3            0               0      50ms    134ms    184ms   67.1s
    4          945         879,713      91ms    167ms   4410ms  136.9s
    5         1090       1,085,585      93ms    167ms   3684ms  219.5s
    6         1126       1,094,610      92ms    167ms   2844ms  285.7s
```

[![Terminal output of failures.py sections 3 and 4. With chunked prefill the longest pause in other streams is 341 ms, against 1,865 ms without. The worst TTFT of chats that arrive near the long prompt is 1,628 ms with chunks and 1,890 ms without. While tenant B bursts, tenant A's TTFT p50 rises from 65 to 6,803 ms. Its p99 rises from 302 to 16,845 ms.](/img/serving/failures_b-run.png)](/img/serving/failures_b-run.png)

Metric names were read in `vllm/v1/metrics/loggers.py` and `python/sglang/srt/observability/metrics_collector.py`. The cancellation code is in vLLM's API handlers and in SGLang's `tokenizer_manager.py`, which checks `request.is_disconnected()`.

</details>

> [!TAKEAWAYS]
> - Retries can keep a server down after the cause is gone: 18.7% of users got an answer. Cancelling alone gave 21.1%, and cancelling plus refusing early 99.6%.
> - A KV cache that is too small makes the engine do work twice. Watch the rate of preemptions, not the total.
> - Cut long prompts into chunks: the longest pause for the others fell from 1.9 s to 341 ms.
> - With one common queue, one tenant can delay all others. Use limits or priorities per tenant.
> - Alert on what users feel (TTFT, TPOT, errors). Use queue, batch and KV memory to explain it.

## Check yourself

<details><summary>Every attempt has the same 50% chance to time out, and each client retries up to 2 times. How much traffic does the server get?</summary>

1 + 0.5 + 0.25 = 1.75 times the normal traffic. If that is more than it can finish, the share of timeouts rises, and the traffic with it.

</details>

<details><summary>The preemption counter shows 10,000. Is that bad?</summary>

You cannot tell. A counter only grows until the server restarts, so this may be the sum of many months. Look at its growth in the last minutes.

</details>

<details><summary>Why does chunked prefill make the long prompt itself a little slower?</summary>

Its chunks share each step with the decodes of everybody else. In the simulation its first token came after 2.1 s instead of 1.9 s.

</details>

**Next:** [Quantization: Fewer Bits, and What They Cost in Quality](inference-quantization.md). Smaller numbers give the KV cache more room and can make every step shorter, and that page measures the price.

## References

1. A. Agrawal et al. [*Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve*](https://arxiv.org/abs/2403.02310). OSDI 2024.
2. N. Bronson et al. [*Metastable Failures in Distributed Systems*](https://sigops.org/s/conferences/hotos/2021/papers/hotos21-s11-bronson.pdf). HotOS 2021.
3. vLLM. [Metrics](https://docs.vllm.ai/en/latest/usage/metrics/), and the [metric definitions](https://github.com/vllm-project/vllm/blob/187a0eb98aa42341d703f83421d693fa7585581b/vllm/v1/metrics/loggers.py) in the source.
4. SGLang. [Production metrics](https://docs.sglang.io/docs/references/production_metrics), and the [metrics collector](https://github.com/sgl-project/sglang/blob/f9cee8d2b2d96a626db1968ba81e4d72bb31794a/python/sglang/srt/observability/metrics_collector.py) in the source.


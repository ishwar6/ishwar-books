---
title: "What DeepSeek's Late-2026 Models Teach"
description: "One network shape, trained three times. What later training changes, how agents reuse a prompt, why tool calls run together, and how to doubt a score."
date: 2027-01-01
tags: [deepseek, agents, tool-calls, prefix-caching, computer-use, evaluation]
series: "DeepSeek, From the Ground Up"
series_part: 32
motif: timeline
accent: "#2f9e8f"
---

Two DeepSeek models have the same `config.json`, byte for byte: the same layers, the same sizes, the same number of experts. On Terminal-Bench 4.1, a test of long tasks in a terminal, DeepSeek reports 39.2 for the October one. The December one gets 61.1. So where did the better answers come from?

Three models came out in the last four months of 2026:

- **September, V4.1-Flash:** a new network shape. [Its own page](deepseek-one-cache-for-many-layers.md#v41-flash-890-bytes-per-token) explains it.
- **October, V4.1-Flash-1017:** the same shape, trained further.
- **December, V4.1-Flash-1214:** the same shape again. It makes more use of parallel tool calls, and is trained for computer use.

> [!TIP] The whole idea in one minute
> The config file fixes a network's shape. Later training moves its weights, and so its behaviour.
>
> An agent sends the same text again at every turn, so a cache of the beginning saves most of the reading. Small errors multiply over its steps. And a score means little without the test, the program that ran it and the number of tasks.

## Same network, better answers

Think of two pianos from one factory. They have the same keys and strings, but only one is tuned. The plan of the piano cannot tell you which.

The config file is that plan. It gives the number of layers and the size of each matrix. It does not hold the numbers inside the matrices, the **weights**.

Those numbers are set in two stages. **Pre-training** teaches the model to continue text. **Post-training** starts from there and changes what the model tends to do: follow a request, call a tool, test its work before it stops.

### One push, by hand

Much of post-training is reinforcement learning (RL): let the model act, score the result, make good actions more likely. Say an agent has two habits: A, stop at once, and B, run the tests first. The model gives each one a score, $$z_A$$ and $$z_B$$, and softmax turns scores into chances. At the start both scores are 0, so each chance is 50%.

The agent tries B, and B earns a reward $$r = 1$$. The average reward so far is $$b = 0.5$$. The rule for one step is:

$$
z_j \leftarrow z_j + \eta \, (r - b) \left(\mathbb{1}[j = a] - p_j\right)
$$

Here $$a$$ is the action taken, $$j$$ is any action, and $$p_j$$ is its chance before the step. $$\eta$$ is the step size. The sign $$\mathbb{1}[j = a]$$ is 1 for the action taken and 0 for the others.

The last bracket is a slope. Softmax is $$p_j = e^{z_j} / \sum_k e^{z_k}$$, so $$\ln p_a = z_a - \ln \sum_k e^{z_k}$$. Raise $$z_a$$ by a tiny $$\delta$$: the first term grows by $$\delta$$, the second by about $$p_a \delta$$. Raise another $$z_j$$, and only the second grows, by about $$p_j \delta$$.

With $$\eta = 1$$, $$z_B$$ becomes $$0.5 \times (1 - 0.5) = 0.25$$ and $$z_A$$ becomes $$-0.25$$. The chance of B is now $$1 / (1 + e^{-0.5}) = 62.2\%$$.

In a real model the scores come out of the weights, so the push goes back into the weights. [The page on learning from rewards](deepseek-4-r1-and-reasoning-by-rl.md) builds the full method.

### What "self-feedback" can mean

DeepSeek describes the October training in one phrase: "reinforcement learning with self-feedback". It published no method, so here is only the general idea.

Someone must score each try. Tests can score a small program, but hardly a whole game. So a model can judge its own result. In RL, that judgement can be the reward that moves the weights. It can also guide a second try with no training at all.

The limit: a judge that shares the writer's blind spots will praise the same mistakes. So [a checker outside the model](deepseek-proofs-and-provers.md#why-a-checker-makes-a-strong-reward) is the stronger reward when one exists.

**A common wrong belief:** better scores need a bigger or newer network. Here the shape stayed fixed. In September, DeepSeek's paper said that better synthetic tasks and environments, not a new algorithm, gave ["essentially all"](deepseek-distilling-r1-its-cost-and-what-came-after.md#v41-the-algorithm-is-not-the-point) of its post-training gains.

## Why an agent reads the same text again and again

Imagine a helper with no memory between visits. Each time, you hand over the whole file: the rules, the task, and every note so far. A model works like that, so each request carries the full history. Without a cache, it is all processed again.

> [!DEFINITION] Prefix cache
> While a model reads, it stores a key and a value for each token, [the KV cache](llm-inference-2-kv-cache.md). A **prefix cache** keeps them after the request ends. A later request that **starts** with the same tokens loads them and computes only the rest.

Why must it be the start? A token can use itself and the tokens before it, never the ones after. Change token 50, and the stored numbers of every token from 50 on may be wrong. Add tokens at the end, and the numbers before them stay valid.

### Count the tokens, not the requests

Say the first request has $$P$$ tokens and each turn adds $$d$$. Over $$n$$ requests, the input is:

$$
I = \sum_{i=0}^{n-1} (P + i\,d) = nP + d\,\frac{n(n-1)}{2}
$$

Request number $$i$$, counted from zero, carries $$i$$ additions, and $$0 + 1 + \dots + (n-1)$$ is $$n(n-1)/2$$. Assume that each addition is new to the cache, and nothing is dropped. Then each token is computed once, when it first appears:

$$
M = P + (n-1)\,d, \qquad \text{hit rate} = 1 - \frac{M}{I}
$$

$$M$$ is the number of computed tokens, which is the length of the last request. Take $$P = 20{,}000$$, $$d = 1{,}000$$ and $$n = 20$$. The agent sends 590,000 tokens and the model computes 39,000. The hit rate is 93.4%. With 40 requests the input grows to 1,580,000, but the computed part only to 59,000.

Now put the time of day at token 51. Only the 50 tokens before it match in each later request. That is $$19 \times 50 = 950$$ hits in 590,000, or 0.2%.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_p11_prefix"></div><figcaption>The 20 requests of the example, one behind the other. Blue text is found in the cache, pink text must be processed. Press “A clock at token 51” and almost everything turns pink, although only a few tokens changed.</figcaption></figure>

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Two prompts as strips of pieces. Top: rules, tools, history and a new line at the end. The first three match the last request and are reused; only the new line is computed. Bottom: a clock on line 1 has changed, so the clock, the rules, the tools and the history are all computed again."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">the next request, in two orders</text><text class="sk-t" x="14" y="76" font-size="20" text-anchor="start">the change is at the end</text><path class="sk-f3" d="M22 90L114 90Q122 90 122 98L122 136Q122 144 114 144L22 144Q14 144 14 136L14 98Q14 90 22 90Z"/><path class="sk-l3" d="M19.8 88.6 C42.3 90.9, 58.9 90.6, 112.3 88.6 M21.4 89.8 C53.1 90.9, 87 90.9, 113.9 89.2 M114 90 C118.4 88.6, 121.7 92.3, 122.5 99.7 M114.7 90.6 C121.8 89.5, 122.5 92.3, 122.7 100.2 M122 99.9 C122.6 111.6, 123.2 121.7, 121.6 138 M121.3 98.1 C121 108.7, 122.3 117.6, 122.4 136.9 M122 136 C120.6 141, 118.4 143.9, 112.7 146.2 M123.3 136.6 C120.9 140, 116.8 145, 111.7 141.7 M114.2 143.5 C81.4 145.4, 45.3 143.7, 24.2 145.3 M113 145 C92.2 143.6, 69.1 144, 23 143.8 M22 144 C18.3 145.8, 16 140.8, 12.3 134.6 M23.5 142.3 C17.2 146.1, 13 142.4, 16.3 137.2 M13.6 137.7 C16.1 121.7, 15.7 112.7, 14.4 99.3 M13.5 134.9 C13.3 121.2, 13.8 108.1, 14.3 98.6 M14 98 C14.7 94.4, 17.2 88.4, 23.3 88 M14.8 99.6 C15.5 92, 17.5 90.8, 23.6 91.7 M22 90 C22 90, 22 90, 22 90 M22 90 C22 90, 22 90, 22 90"/><text class="sk-t" x="68" y="123.8" font-size="20" text-anchor="middle">rules</text><path class="sk-f3" d="M134 90L226 90Q234 90 234 98L234 136Q234 144 226 144L134 144Q126 144 126 136L126 98Q126 90 134 90Z"/><path class="sk-l3" d="M134.9 91.9 C151.8 88.5, 172.5 89.4, 225.6 91.3 M133.8 89 C168.7 88.9, 201.9 90.5, 226.4 88.9 M226 90 C233.1 88.1, 234 91.3, 234.9 96.5 M225.8 90.4 C230.1 91.2, 232.8 93.4, 235.1 99.4 M234.3 96.1 C232.6 107.6, 233.9 116.7, 232 138 M234.3 98.3 C234.1 106.8, 233.4 113.8, 233 135.9 M234 136 C234.7 139.4, 229.9 146.1, 224.8 143.7 M235.1 134.5 C235.3 141.6, 231 144.1, 225.9 146 M224.6 144.4 C190.5 143.5, 153.7 145.3, 136.2 145.7 M226.6 145 C201.2 144.5, 174.2 144, 134 143.9 M134 144 C130.8 143.9, 128 139.2, 127.5 134.1 M132.3 142.4 C129.6 145.3, 125.9 142.2, 124.6 134.8 M124.6 134.5 C126 125.7, 126.8 113.1, 126.8 99.8 M126.2 135.5 C125.9 125, 125.2 114.9, 125.9 97.2 M126 98 C127.1 90.5, 130.2 89.1, 132.6 89.9 M127.2 98.9 C127.4 90.8, 127.8 88.4, 134 89.5 M134 90 C134 90, 134 90, 134 90 M134 90 C134 90, 134 90, 134 90"/><text class="sk-t" x="180" y="123.8" font-size="20" text-anchor="middle">tools</text><path class="sk-f3" d="M246 90L468 90Q476 90 476 98L476 136Q476 144 468 144L246 144Q238 144 238 136L238 98Q238 90 246 90Z"/><path class="sk-l3" d="M245.7 90.6 C291.5 89, 333.8 90.9, 468.8 89.6 M246.2 90.4 C333 89.6, 420.9 90.5, 468.7 90.7 M468 90 C473.4 92, 476.3 94.7, 477.3 97.7 M467 90.1 C473.6 87.9, 478.1 94.4, 477.6 98.7 M476.6 96.7 C476.9 111.2, 474.6 126.9, 476.8 138 M475 98.5 C476.3 112.5, 475.7 127.3, 475.9 134.9 M476 136 C474.3 142.2, 471.5 143.8, 466.9 145.6 M477 136.8 C474.6 143.2, 475.2 143.2, 470.1 145.3 M469.3 145.1 C420.4 145.2, 373.7 146, 247.9 142.1 M468 144.8 C399.6 143.2, 330.4 143.9, 245.2 144.1 M246 144 C238.9 142, 240 142, 238.4 138 M245.4 142.4 C242 144.5, 238.8 142, 238.1 137.5 M239.9 135.7 C235.9 125.3, 237.9 117.8, 239.2 95.9 M238.9 136.2 C238.5 121.1, 238.8 106.4, 237.5 98.1 M238 98 C239.5 91.1, 238.9 89.8, 246.4 91.8 M239.7 98.2 C239.2 94.7, 243.1 91.1, 244.4 92.2 M246 90 C246 90, 246 90, 246 90 M246 90 C246 90, 246 90, 246 90"/><text class="sk-t" x="357" y="123.8" font-size="20" text-anchor="middle">history</text><path class="sk-fbad" d="M488 90L578 90Q586 90 586 98L586 136Q586 144 578 144L488 144Q480 144 480 136L480 98Q480 90 488 90Z"/><path class="sk-lbad" d="M486.4 89.6 C504.7 93, 524.4 91.9, 575.9 92.1 M488.6 89.6 C506.6 89.9, 526.3 90.2, 577.1 90.6 M578 90 C581.8 91.5, 586.6 93.8, 587.7 98.8 M576.1 89.9 C585 89.6, 586.4 90.4, 588 97.9 M586.9 97.2 C583.9 107.3, 586.7 121.9, 585.1 138 M586 98.6 C585.2 110.6, 587 123.5, 586.7 136.2 M586 136 C586.3 140.5, 585.4 146, 577 143 M586.9 134.7 C586.9 139.8, 582.3 142.2, 577.2 144.7 M577.9 146.1 C555.4 142, 536.2 142.1, 490.2 142.3 M577.3 145 C548 144.1, 516 144.1, 488.3 144.2 M488 144 C481.5 144.4, 481.9 140.3, 479.2 137.5 M488.6 142.5 C484.5 143.7, 481.8 141.8, 481.5 135.2 M480.9 136.8 C481.1 129.4, 479.9 118.2, 481.6 96.4 M479.4 136.8 C481.1 124.9, 480.2 113.1, 479 99 M480 98 C482 91.6, 481.9 90.5, 490.2 89.3 M482.1 97.5 C481.1 93.5, 483.5 88.7, 489.9 89.9 M488 90 C488 90, 488 90, 488 90 M488 90 C488 90, 488 90, 488 90"/><text class="sk-t" x="533" y="123.8" font-size="20" text-anchor="middle">clock</text><text class="sk-t sk-c3 sk-b" x="245" y="178" font-size="20" text-anchor="middle">reused from the cache</text><text class="sk-t sk-cbad sk-b" x="533" y="178" font-size="20" text-anchor="middle">computed</text><path class="sk-l0 sk-dash" d="M14.6 205.4 C128.6 205.7, 243.7 205.7, 585.7 206.1 M14.4 206.4 C148.7 204.2, 283.1 204, 585.8 206.1"/><text class="sk-t" x="14" y="250" font-size="20" text-anchor="start">the same change is at the top</text><path class="sk-fbad" d="M22 264L112 264Q120 264 120 272L120 310Q120 318 112 318L22 318Q14 318 14 310L14 272Q14 264 22 264Z"/><path class="sk-lbad" d="M22.3 265.7 C38 264.6, 57.2 266, 112.5 262.6 M21.1 264.2 C45.4 264.6, 68.2 263.7, 112 264 M112 264 C116.8 264.5, 121.1 265.8, 118 270.8 M112.8 263.4 C116.8 262, 122 266.4, 117.9 270.3 M121.5 272.4 C118.2 285.3, 118 301.1, 120.3 311.9 M119.8 273 C120.5 280.8, 120.5 289.7, 120.2 310.4 M120 310 C119.9 315.7, 118.5 320, 111.3 316.4 M120.6 308.9 C120.6 317, 115.6 319.4, 110.5 317.3 M113.2 317.5 C88 318.9, 63.1 317.2, 24.2 317.3 M112.3 318.9 C92 317.7, 72.5 318.1, 22.6 318.4 M22 318 C16.6 318.9, 15.9 315.4, 15.2 310.4 M20.5 316.6 C14.3 316.1, 12.6 315.4, 13.2 309.5 M12.9 308.8 C15.3 295, 12.1 282.1, 11.9 271.4 M14.9 309.9 C13.1 298.9, 14.2 285.4, 14.4 272.5 M14 272 C12.4 266.7, 17.9 265.9, 23.3 262.7 M12.6 270 C14.8 265.1, 19.1 262.9, 20.7 264.4 M22 264 C22 264, 22 264, 22 264 M22 264 C22 264, 22 264, 22 264"/><text class="sk-t" x="67" y="297.8" font-size="20" text-anchor="middle">clock</text><path class="sk-fbad" d="M132 264L224 264Q232 264 232 272L232 310Q232 318 224 318L132 318Q124 318 124 310L124 272Q124 264 132 264Z"/><path class="sk-lbad" d="M131.1 264.6 C150.2 262.3, 169.6 264.9, 225.9 265.2 M131.5 263.4 C157.2 265.1, 182.1 263.6, 224.5 263.8 M224 264 C231.5 264, 233.4 264.8, 230.4 272 M224 263.2 C230.2 263.7, 232.2 267.5, 230.3 269.6 M233.8 273 C232.6 281.3, 233.1 291.7, 230.7 311.9 M232.8 271 C231.4 286.5, 231.6 301.1, 233 309.4 M232 310 C233.9 314.1, 230.1 317.8, 223.4 318.3 M232.5 311.2 C229.9 313.6, 229.8 318.5, 224.7 316.6 M223.7 318.4 C196.4 317, 166 318.8, 134.1 317.8 M223.7 318.9 C200.6 318.6, 178.9 318.1, 131.6 318.6 M132 318 C127.1 317, 125.8 313.8, 124 309.9 M131.6 316.7 C124.7 320.4, 123.5 315.2, 124.7 312.2 M121.9 310 C123.2 299.1, 125.6 286.8, 122.3 271.9 M123.4 310.5 C123.7 300.5, 123.6 292.1, 123.9 271.2 M124 272 C122.8 267.3, 124.5 262.2, 130.6 264.6 M123 273.7 C124.7 269, 127.4 265.6, 134.2 262.2 M132 264 C132 264, 132 264, 132 264 M132 264 C132 264, 132 264, 132 264"/><text class="sk-t" x="178" y="297.8" font-size="20" text-anchor="middle">rules</text><path class="sk-fbad" d="M244 264L336 264Q344 264 344 272L344 310Q344 318 336 318L244 318Q236 318 236 310L236 272Q236 264 244 264Z"/><path class="sk-lbad" d="M241.8 263.4 C264.1 262.3, 278.8 266.2, 334.8 263.4 M243.9 264.8 C270.6 265.6, 299.2 265.6, 337 263.5 M336 264 C341.8 263.5, 345.7 268.2, 342.8 273.2 M335.1 263 C343.6 265.5, 342.5 268.5, 342.8 273.9 M346.1 273.6 C342.5 281.8, 343.8 286.7, 345.4 311.9 M343.6 271.1 C343.6 284.6, 343.9 297.2, 343.6 310.7 M344 310 C343.5 316.9, 341.6 320, 335.5 320.2 M344.3 309.1 C344.3 315.2, 338.9 317.6, 333.9 315.9 M334.1 319.2 C305.5 317.5, 274.3 318.4, 246.1 318.3 M335.1 318.9 C309.6 319.5, 284 318.1, 244.9 318.7 M244 318 C239.6 319.5, 237.8 316.5, 234.9 309.4 M244.8 316.8 C237.1 319.6, 236.5 315, 238.1 309.8 M237.3 311.2 C238.5 298.7, 237.7 291.6, 234.7 272.4 M236.1 308.9 C236.3 296.7, 235.1 283.6, 235.5 272.1 M236 272 C235.2 267.9, 237.6 263, 244.4 262.1 M235.4 273 C236.5 267.8, 237.7 263.2, 244.6 264.9 M244 264 C244 264, 244 264, 244 264 M244 264 C244 264, 244 264, 244 264"/><text class="sk-t" x="290" y="297.8" font-size="20" text-anchor="middle">tools</text><path class="sk-fbad" d="M356 264L578 264Q586 264 586 272L586 310Q586 318 578 318L356 318Q348 318 348 310L348 272Q348 264 356 264Z"/><path class="sk-lbad" d="M356.8 262.5 C399.7 267.8, 444.4 264.6, 578.1 265.8 M356.3 264 C427.7 263, 497.5 262.5, 577.3 263.3 M578 264 C582.1 263, 587.9 267.2, 585.2 270 M576.3 262.7 C582 262.1, 587.8 264.5, 585.2 273.1 M584 274.2 C586.9 285.4, 584.4 296.9, 585.8 311.8 M586.6 271.3 C586.7 282.8, 587.3 293.3, 586.5 309.7 M586 310 C587.5 315.2, 583.2 317.7, 577.7 317.7 M586.2 311.4 C583.6 316.8, 583.1 316.6, 578.1 320.2 M578.8 319.8 C498.6 314.9, 420.8 315, 357.8 318.7 M578.6 318.8 C507.2 318.9, 436.2 318.9, 355.9 318.7 M356 318 C352.2 317.5, 349.8 314.9, 350.1 308.9 M358 316.9 C349.6 318.8, 349.4 314.8, 346.4 312.5 M348.3 308 C348.4 302.7, 348.8 291.9, 347.1 272.9 M348.8 309.5 C348.9 300.4, 348.7 290.3, 347.1 272.9 M348 272 C347.6 268.4, 350.6 263.7, 358.1 264 M347.8 272.3 C348.4 266.6, 353.1 265.8, 355 262.7 M356 264 C356 264, 356 264, 356 264 M356 264 C356 264, 356 264, 356 264"/><text class="sk-t" x="467" y="297.8" font-size="20" text-anchor="middle">history</text><text class="sk-t sk-cbad sk-b" x="300" y="352" font-size="20" text-anchor="middle">all computed again</text><text class="sk-t sk-cq" x="300" y="386" font-size="19.5" text-anchor="middle">a match must start at the first token</text></svg><figcaption>In short: a cache can reuse only the part before the first change. A change at the end keeps almost the whole prompt; the same change near the top loses it.</figcaption></figure>

### Our run: one prompt, four orders

We wrote a small scripted agent: fixed rules, five tools, and 12 file reads. We encoded all 13 requests with the tokenizer of the December model. For each one we counted the longest match with any earlier request. No model ran.

![Terminal output: the hit rate is 85.8% when text is only added at the end. With a clock at the end it is 85.5%, with tools in a new order 12.0%, with a clock on line 1 0.2%](/img/deepseek/part11_prefix-run.png)

With additions only at the end, 85.8% matched. The model would compute 4,071 tokens, which is the length of the last request, as the formula says. A clock on line 1 cut the hits to 0.2%. Shuffling the tool list at each request cut them to 12.0%, most of them from one request that met an old order again.

So put what never changes first: rules and tools, then the task, then the history, and the newest facts last.

This count is a best case. Real systems store pieces, not single tokens. DeepSeek's guide says a request must fully match a stored unit, and that the cache is "best-effort".

**A common wrong belief:** a cache hit means the model skips that text. It skips only the work of processing it again. The tokens still fill the context, and the model can still attend to them for each new word. Nor does it replay old answers: each reply is computed fresh. [Sharing blocks](inference-sharing-kv-blocks.md#prefix-caching-reuse-across-time) shows how an engine finds the match.

## An agent is a loop

A model only writes tokens. It cannot open a file. To act, it writes a **tool call**, a structured message such as "read file `a.py`". A program around it, the **harness**, runs the call and puts the result into the next request. The loop ends when the model answers without a call.

### Why one call at a time is slow

A cook who needs six things from the shop does not make six trips. An agent pays for each **round trip** too: the model starts, writes, stops, and waits for the tool. In this invented example, an agent must read six files. Starting a turn takes 4 seconds, writing one call takes 1 second, and one read takes 2 seconds.

One at a time, each call costs 4 + 1 + 2 = 7 seconds, so six cost 42 seconds. With **parallel tool calls**, the model asks for all six in one turn. It starts once (4), writes six calls (6), and waits once, because the reads overlap (2). That is 12 seconds.

$$
T = R \times (t_{\text{start}} + t_{\text{tool}}) + C \times t_{\text{write}}
$$

$$T$$ is the total time, $$R$$ the number of turns with calls, and $$C$$ the number of calls. $$t_{\text{start}}$$ is the time to start a turn, $$t_{\text{tool}}$$ the wait for its tools, and $$t_{\text{write}}$$ the time to write one call. Each turn pays one start and one wait, and every call is written once.

Subtract the parallel case, $$R = 1$$, from the serial case, $$R = C$$. The writing cancels:

$$
T_{\text{one by one}} - T_{\text{parallel}} = (C - 1) \times (t_{\text{start}} + t_{\text{tool}})
$$

For six reads that is $$5 \times 6 = 30$$ seconds, which is 42 minus 12. The formula assumes equal tool times, and a machine that can run all the calls at once. In real use, a turn waits for its slowest call.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Before and after, for six file reads. One call in each turn: six round trips of 7 seconds, 42 seconds in total. Six calls in one turn: one round trip, 12 seconds in total."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">six file reads</text><text class="sk-t" x="14" y="76" font-size="20" text-anchor="start">one call in each turn</text><path class="sk-f1" d="M22 90L78 90Q86 90 86 98L86 132Q86 140 78 140L22 140Q14 140 14 132L14 98Q14 90 22 90Z"/><path class="sk-l1" d="M19.8 88.6 C35.1 90.6, 44.5 90.3, 76.3 88.6 M21.4 89.8 C40.6 90.4, 61.8 90.4, 77.9 89.2 M78 90 C82.4 88.6, 85.7 92.3, 86.5 99.7 M78.7 90.6 C85.8 89.5, 86.5 92.3, 86.7 100.2 M86 99.9 C86.6 110.4, 87.2 119.2, 85.6 134 M85.3 98.1 C85 107.6, 86.3 115.5, 86.4 132.9 M86 132 C84.6 137, 82.4 139.9, 76.7 142.2 M87.3 132.6 C84.9 136, 80.8 141, 75.7 137.7 M78.2 139.5 C58.6 141.1, 35.6 139.4, 24.2 141.3 M77 141 C64.9 139.7, 50.5 140.1, 23 139.8 M22 140 C18.3 141.8, 16 136.8, 12.3 130.6 M23.5 138.3 C17.2 142.1, 13 138.4, 16.3 133.2 M13.6 133.7 C16.1 119, 15.7 111.4, 14.4 99.3 M13.5 130.9 C13.4 118.7, 13.9 107.1, 14.3 98.6 M14 98 C14.7 94.4, 17.2 88.4, 23.3 88 M14.8 99.6 C15.5 92, 17.5 90.8, 23.6 91.7 M22 90 C22 90, 22 90, 22 90 M22 90 C22 90, 22 90, 22 90"/><text class="sk-t" x="50" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f0" d="M102 90L158 90Q166 90 166 98L166 132Q166 140 158 140L102 140Q94 140 94 132L94 98Q94 90 102 90Z"/><path class="sk-l0" d="M102.9 91.9 C112.6 88.8, 126.1 89.7, 157.6 91.3 M101.8 89 C123.3 89.1, 143.2 90.7, 158.4 88.9 M158 90 C165.1 88.1, 166 91.3, 166.9 96.5 M157.8 90.4 C162.1 91.2, 164.8 93.4, 167.1 99.4 M166.3 96.1 C164.6 106.7, 165.9 114.8, 164 134 M166.3 98.3 C166.1 105.9, 165.4 112, 165 131.9 M166 132 C166.7 135.4, 161.9 142.1, 156.8 139.7 M167.1 130.5 C167.3 137.6, 163 140.1, 157.9 142 M156.6 140.4 C136.5 139.6, 113.6 141.4, 104.2 141.7 M158.6 141 C143.2 140.6, 126.1 140.1, 102 139.9 M102 140 C98.8 139.9, 96 135.2, 95.5 130.1 M100.3 138.4 C97.6 141.3, 93.9 138.2, 92.6 130.8 M92.6 130.5 C94 122.9, 94.8 111.4, 94.8 99.8 M94.2 131.5 C93.9 122.1, 93.2 113.1, 93.9 97.2 M94 98 C95.1 90.5, 98.2 89.1, 100.6 89.9 M95.2 98.9 C95.4 90.8, 95.8 88.4, 102 89.5 M102 90 C102 90, 102 90, 102 90 M102 90 C102 90, 102 90, 102 90"/><text class="sk-t" x="130" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f1" d="M182 90L238 90Q246 90 246 98L246 132Q246 140 238 140L182 140Q174 140 174 132L174 98Q174 90 182 90Z"/><path class="sk-l1" d="M181.7 90.7 C194.4 88.4, 203.3 90.6, 238.9 89.5 M182.2 90.4 C203.9 89.3, 226.8 90.3, 238.9 90.9 M238 90 C243.4 92, 246.3 94.7, 247.3 97.7 M237 90.1 C243.6 87.9, 248.1 94.4, 247.6 98.7 M246.6 96.7 C246.9 109.8, 244.5 123.9, 246.8 134 M245 98.5 C246.3 111, 245.8 124.3, 245.9 130.9 M246 132 C244.3 138.2, 241.5 139.8, 236.9 141.6 M247 132.8 C244.6 139.2, 245.2 139.2, 240.1 141.3 M239.5 141.3 C225.5 139.6, 214.1 140.5, 184.2 137.8 M238 141 C221.4 139.3, 203.9 140.1, 181.1 140.1 M182 140 C174.9 138, 176 138, 174.4 134 M181.4 138.4 C178 140.5, 174.8 138, 174.1 133.5 M175.9 131.7 C171.9 122.3, 173.9 115.9, 175.2 95.9 M174.9 132.2 C174.5 118.7, 174.8 105.5, 173.5 98.1 M174 98 C175.5 91.1, 174.9 89.8, 182.4 91.8 M175.7 98.2 C175.2 94.7, 179.1 91.1, 180.4 92.2 M182 90 C182 90, 182 90, 182 90 M182 90 C182 90, 182 90, 182 90"/><text class="sk-t" x="210" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f0" d="M262 90L318 90Q326 90 326 98L326 132Q326 140 318 140L262 140Q254 140 254 132L254 98Q254 90 262 90Z"/><path class="sk-l0" d="M260.4 89.6 C271.9 92.5, 284.8 91.5, 315.9 92.1 M262.6 89.6 C273.3 89.6, 285.8 89.9, 317.1 90.6 M318 90 C321.8 91.5, 326.6 93.8, 327.7 98.8 M316.1 89.9 C325 89.6, 326.4 90.4, 328 97.9 M326.9 97.2 C324 106.1, 326.7 119.5, 325.1 134 M326 98.6 C325.2 109.3, 327.1 120.8, 326.7 132.2 M326 132 C326.3 136.5, 325.4 142, 317 139 M326.9 130.7 C326.9 135.8, 322.3 138.2, 317.2 140.7 M317.9 142.1 C303.4 138.1, 292.2 138.1, 264.2 138.3 M317.3 141 C299.7 140.1, 279.5 140.1, 262.3 140.2 M262 140 C255.5 140.4, 255.9 136.3, 253.2 133.5 M262.6 138.5 C258.5 139.7, 255.8 137.8, 255.5 131.2 M254.9 132.8 C255.1 126.2, 253.9 115.9, 255.6 96.4 M253.4 132.8 C255.1 122.1, 254.2 111.5, 253 99 M254 98 C256 91.6, 255.9 90.5, 264.2 89.3 M256.1 97.5 C255.1 93.5, 257.5 88.7, 263.9 89.9 M262 90 C262 90, 262 90, 262 90 M262 90 C262 90, 262 90, 262 90"/><text class="sk-t" x="290" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f1" d="M342 90L398 90Q406 90 406 98L406 132Q406 140 398 140L342 140Q334 140 334 132L334 98Q334 90 342 90Z"/><path class="sk-l1" d="M343.6 88.5 C353.7 90.7, 366.4 90.9, 397.2 90.3 M343 91 C356.1 90.5, 369.4 90.2, 397.6 90.3 M398 90 C404.5 91, 406.8 92.8, 408 100 M399.7 89.7 C401.4 91.3, 404.6 91.4, 408.5 97.1 M407.2 97.8 C406.3 106.8, 405.4 115.1, 407.9 133.9 M407 98.8 C406.3 107.6, 406.1 117.4, 405.3 131.2 M406 132 C403.9 139.3, 405 139.8, 397.2 140.9 M406.7 133 C404.3 137.4, 404.5 142.4, 399.4 140 M396.4 138.6 C381.3 142.4, 370.3 141.6, 344.2 138.8 M398.9 141 C375.8 141, 355.1 140, 341.3 140.3 M342 140 C336 138.5, 335.9 139.1, 332 132.9 M343.7 138.6 C338.9 138.9, 331.7 137.6, 331.8 133.8 M333.9 134 C333 118.9, 333 106.8, 336 96.9 M334.2 131.2 C333.5 125.6, 333.6 117.5, 334.8 97.7 M334 98 C332 92.2, 336.9 91.2, 341.5 91.2 M332.1 96.8 C334.9 92.3, 335.8 91.3, 342.3 87.7 M342 90 C342 90, 342 90, 342 90 M342 90 C342 90, 342 90, 342 90"/><text class="sk-t" x="370" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f0" d="M422 90L478 90Q486 90 486 98L486 132Q486 140 478 140L422 140Q414 140 414 132L414 98Q414 90 422 90Z"/><path class="sk-l0" d="M422.3 91.7 C431.2 90.4, 443.6 91.8, 478.5 88.6 M421.1 90.2 C436.6 90.7, 450.7 89.8, 478 90 M478 90 C482.8 90.5, 487.1 91.8, 484 96.8 M478.8 89.4 C482.8 88, 488 92.4, 483.9 96.3 M487.5 98.4 C484.3 109.9, 484 124.2, 486.3 133.9 M485.8 99 C486.5 105.9, 486.5 113.9, 486.2 132.4 M486 132 C485.9 137.7, 484.5 142, 477.3 138.4 M486.6 130.9 C486.6 139, 481.6 141.4, 476.5 139.3 M479.2 139.5 C463.6 140.9, 448.4 139.2, 424.2 139.3 M478.3 140.9 C465.3 139.6, 453.1 140, 422.6 140.4 M422 140 C416.6 140.9, 415.9 137.4, 415.2 132.4 M420.5 138.6 C414.3 138.1, 412.6 137.4, 413.2 131.5 M412.9 130.8 C415.3 118.4, 412.1 106.8, 411.9 97.4 M414.9 131.9 C413.1 122.2, 414.3 109.9, 414.4 98.5 M414 98 C412.4 92.7, 417.9 91.9, 423.3 88.7 M412.6 96 C414.8 91.1, 419.1 88.9, 420.7 90.4 M422 90 C422 90, 422 90, 422 90 M422 90 C422 90, 422 90, 422 90"/><text class="sk-t" x="450" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><text class="sk-t sk-cq" x="14" y="172" font-size="20" text-anchor="start">6 round trips</text><text class="sk-t sk-cbad sk-b" x="586" y="172" font-size="22" text-anchor="end">42 seconds</text><path class="sk-l0 sk-dash" d="M13.6 200.2 C128.4 197.7, 243.2 198.7, 586.7 200.5 M13.8 199.8 C172.6 201.4, 331.2 200.8, 586.2 199.9"/><text class="sk-t" x="14" y="244" font-size="20" text-anchor="start">six calls in one turn</text><path class="sk-f3" d="M22 258L132 258Q140 258 140 266L140 300Q140 308 132 308L22 308Q14 308 14 300L14 266Q14 258 22 258Z"/><path class="sk-l3 sk-hatch" d="M16.9 261.1 C16.9 261.1, 16.9 261.1, 16.9 261.1 M16.9 261.1 C16.9 261.1, 16.9 261.1, 16.9 261.1 M16 275.7 C22.8 268.4, 25.9 265.4, 29.5 259.1 M16.7 273.9 C20.4 269.9, 24.6 266.3, 28.1 260.6 M16.1 289.8 C26 279.9, 34.5 270.2, 40.2 260.1 M16.3 289 C24.6 279.7, 35.3 269.3, 40 261.8 M15.3 303.2 C23.1 293, 35 282, 52.4 259.6 M16.3 302.4 C31.2 286.8, 44.3 271.4, 51.9 261.1 M24.9 304.8 C34.2 294.2, 43.7 283.4, 65.1 262.7 M27.2 304.3 C40.3 291.7, 53.3 276.2, 65 262 M37.6 304.3 C52.6 292.6, 63 279.4, 74.6 262.2 M38.1 305.9 C48.3 293.1, 58.9 282.5, 75.7 261.5 M48.9 306.2 C58 296, 65.4 284.4, 89.4 260.5 M51.5 305.1 C61.1 292.6, 71.4 281.2, 88.1 260.7 M61.2 303.2 C69.1 295.4, 80.8 285.3, 100 262.9 M62.2 304 C74.2 292, 84.9 278.9, 100.3 261.7 M74.2 306.2 C84.9 293.3, 91.8 281.7, 110.7 261 M74.3 305 C86.5 291.8, 98 277.8, 113.4 261.2 M84.4 307.4 C102.5 289.1, 114.9 271.3, 123.5 259.6 M86.2 304.4 C95.6 294.7, 103.9 283.8, 125.2 260 M96.3 306.2 C108.1 296.1, 116.9 282.8, 135.2 260.2 M98 304 C108.3 295.3, 117.1 284.5, 135.8 262.3 M109.3 303 C118 295.9, 129 284.5, 135.4 274.8 M109.8 305.1 C119.7 292.3, 131.5 280.4, 138.3 272.4 M123.3 304.6 C126.8 298.7, 130.7 297.4, 138.6 288.3 M121.5 305.2 C126.6 299.7, 131.4 294.1, 137.6 286.4 M133.9 306 C135.1 304.5, 135.8 303.2, 137.3 301.3 M133.6 305.2 C134.3 304.3, 135.5 303.6, 137.4 300.8"/><path class="sk-l3" d="M22.9 256.3 C43.1 261, 65.6 257.2, 132.1 260.1 M22.3 258 C57.9 257.5, 91.7 256.9, 131.2 257.2 M132 258 C136.1 257, 141.9 261.2, 139.2 264 M130.3 256.7 C136 256.1, 141.8 258.5, 139.2 267.1 M138 268.2 C140.9 278, 138.4 288.1, 139.8 301.8 M140.6 265.3 C140.7 275.6, 141.3 285, 140.5 299.7 M140 300 C141.5 305.2, 137.2 307.7, 131.7 307.7 M140.2 301.4 C137.6 306.8, 137.1 306.6, 132.1 310.2 M133 310.1 C92.1 305.4, 54 305.4, 24.1 308.8 M132.7 308.9 C96.9 308.3, 61.6 308.3, 21.9 308.8 M22 308 C18.2 307.5, 15.8 304.9, 16.1 298.9 M24 306.9 C15.6 308.8, 15.4 304.8, 12.4 302.5 M14.3 298 C14.3 293.6, 14.7 283.8, 13.1 266.9 M14.8 299.5 C14.9 291.4, 14.7 282.3, 13.1 266.9 M14 266 C13.6 262.4, 16.6 257.7, 24.1 258 M13.8 266.3 C14.4 260.6, 19.1 259.8, 21 256.7 M22 258 C22 258, 22 258, 22 258 M22 258 C22 258, 22 258, 22 258"/><text class="sk-t" x="77" y="289.6" font-size="19.5" text-anchor="middle">12 s</text><text class="sk-t sk-cq" x="14" y="340" font-size="20" text-anchor="start">1 round trip</text><text class="sk-t sk-c3 sk-b" x="586" y="340" font-size="22" text-anchor="end">12 seconds</text><text class="sk-t sk-cq" x="300" y="382" font-size="19.5" text-anchor="middle">the same six calls written, far less waiting</text></svg><figcaption>In short: the six file reads of the example. One call in each turn costs six round trips and 42 seconds; six calls in one turn cost one round trip and 12 seconds.</figcaption></figure>

Round trips also repeat the input. With 20,000 tokens of context, six turns send at least 120,000 tokens, and one turn sends 20,000. A prefix cache saves most of that computing, not the waiting.

### When one call needs another

Draw an arrow from each call to the calls that need its result, and you get a graph:

```text
find the file  ->  read a, read b, read c  ->  edit  ->  run the test
```

Calls with no path between them can share a turn. The longest chain here has four calls, so at least four turns are needed. With $$R = 4$$ and $$C = 6$$, the time is $$4 \times 6 + 6 \times 1 = 30$$ seconds. The limits are 12 seconds with no arrows and 42 with a single chain. We ran this with threads that sleep, at 20 times normal speed. Scaled back, it took 12.1, 30.6 and 42.9 seconds.

**A common wrong belief:** more parallel calls are always better. Two edits of the same file can overwrite each other. A guessed call may fetch text that nobody needs, and that text stays in the context.

## Computer use: see, decide, act

Some programs have only a window, and no command to call. With **computer use**, the model looks at the window, chooses a click or a key, and looks again.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A loop of four steps. One: the helper takes a picture of the app window. Two: the model decides the next action. Three: the helper clicks or types. Four: the app changes, and the loop starts again."><path class="sk-f1" d="M202 14L398 14Q410 14 410 26L410 72Q410 84 398 84L202 84Q190 84 190 72L190 26Q190 14 202 14Z"/><path class="sk-l1" d="M199.8 12.6 C243.1 15.7, 280.5 15.4, 396.3 12.6 M201.4 13.8 C269.5 16.2, 339.7 16.2, 397.9 13.2 M398 14 C405.1 12.6, 409.7 17.7, 410.5 27.7 M398.7 14.6 C408.4 13.5, 410.5 17.7, 410.7 28.2 M410 27.9 C410.7 42.1, 411.3 54.6, 409.6 74 M409.3 26.1 C408.9 38.8, 410.2 49.9, 410.4 72.9 M410 72 C408.6 79.7, 405.1 83.9, 396.7 86.2 M411.3 72.6 C408.9 78.7, 403.5 85, 395.7 81.7 M398.2 83.5 C327.5 86.3, 253.3 84.6, 204.2 85.3 M397 85 C351 83.2, 302.7 83.6, 203 83.8 M202 84 C195.6 85.8, 192 79.5, 188.3 70.6 M203.5 82.3 C194.5 86.1, 189 81.1, 192.3 73.2 M189.6 73.7 C192.1 55, 191.7 43.4, 190.4 27.3 M189.5 70.9 C189.3 54.2, 189.8 38.2, 190.3 26.6 M190 26 C190.7 19.7, 194.5 12.4, 203.3 12 M190.8 27.6 C191.5 17.3, 194.8 14.8, 203.6 15.7 M202 14 C202 14, 202 14, 202 14 M202 14 C202 14, 202 14, 202 14"/><text class="sk-t sk-b" x="300" y="43" font-size="20" text-anchor="middle">1 picture of</text><text class="sk-t sk-b" x="300" y="68.6" font-size="20" text-anchor="middle">the window</text><path class="sk-f2" d="M392 160L574 160Q586 160 586 172L586 218Q586 230 574 230L392 230Q380 230 380 218L380 172Q380 160 392 160Z"/><path class="sk-l2" d="M392.9 161.9 C427.8 157.7, 466.5 158.7, 573.6 161.3 M391.8 159 C460.1 158.4, 526.6 160, 574.4 158.9 M574 160 C583.8 158.1, 586 162.7, 586.9 170.5 M573.8 160.4 C580.8 161.2, 584.8 164.7, 587.1 173.4 M586.3 170.1 C584.6 183.5, 586 194.5, 584 220 M586.3 172.3 C586.1 182.6, 585.4 191.3, 585 217.9 M586 218 C586.7 224, 580.6 232.1, 572.8 229.7 M587.1 216.5 C587.3 226.3, 581.7 230.1, 573.9 232 M572.6 230.4 C503.5 229.2, 431.7 231, 394.2 231.7 M574.6 231 C524.3 230.3, 472.3 229.8, 392 229.9 M392 230 C386.1 229.9, 382 223.9, 381.5 216.1 M390.3 228.4 C384.9 231.3, 379.9 226.9, 378.6 216.8 M378.6 216.5 C379.9 205.3, 380.7 190.3, 380.8 173.8 M380.2 217.5 C379.9 204.7, 379.2 192.4, 379.9 171.2 M380 172 C381.1 161.8, 385.6 159.1, 390.6 159.9 M381.2 172.9 C381.4 162.1, 383.1 158.4, 392 159.5 M392 160 C392 160, 392 160, 392 160 M392 160 C392 160, 392 160, 392 160"/><text class="sk-t sk-b" x="483" y="189" font-size="20" text-anchor="middle">2 the model</text><text class="sk-t sk-b" x="483" y="214.6" font-size="20" text-anchor="middle">decides</text><path class="sk-f4" d="M202 306L398 306Q410 306 410 318L410 364Q410 376 398 376L202 376Q190 376 190 364L190 318Q190 306 202 306Z"/><path class="sk-l4" d="M201.7 306.7 C242.4 304.8, 279.3 306.9, 398.9 305.5 M202.2 306.4 C278.8 305.6, 356.6 306.5, 398.9 306.9 M398 306 C406.1 308, 410.3 312.1, 411.3 317.7 M397 306.1 C406.2 303.9, 412.1 311.7, 411.6 318.7 M410.6 316.7 C411 334.2, 408.7 352.8, 410.8 366 M409 318.5 C410.2 335.5, 409.6 353.3, 409.9 362.9 M410 364 C408.3 372.8, 404.2 375.8, 396.9 377.6 M411 364.8 C408.6 373.9, 407.9 375.2, 400.1 377.3 M399.5 377.3 C355.8 377.1, 314.7 378, 204.2 373.8 M398 377 C337.8 375.1, 276.7 375.9, 201.1 376.1 M202 376 C192.3 374, 192 372.6, 190.4 366 M201.4 374.4 C195.4 376.5, 190.8 372.7, 190.1 365.5 M191.9 363.7 C187.8 351.3, 189.8 341.7, 191.2 315.9 M190.9 364.2 C190.5 346, 190.8 328.2, 189.5 318.1 M190 318 C191.5 308.4, 192.2 305.8, 202.4 307.8 M191.7 318.2 C191.2 312, 196.5 307.1, 200.4 308.2 M202 306 C202 306, 202 306, 202 306 M202 306 C202 306, 202 306, 202 306"/><text class="sk-t sk-b" x="300" y="335" font-size="20" text-anchor="middle">3 the helper</text><text class="sk-t sk-b" x="300" y="360.6" font-size="20" text-anchor="middle">clicks or types</text><path class="sk-f0" d="M26 160L208 160Q220 160 220 172L220 218Q220 230 208 230L26 230Q14 230 14 218L14 172Q14 160 26 160Z"/><path class="sk-l0" d="M24.4 159.6 C61.1 164.1, 99.3 163.1, 205.9 162.1 M26.6 159.6 C64.2 160.7, 103.6 161, 207.1 160.6 M208 160 C214.4 161.5, 220.6 165.1, 221.7 172.8 M206.1 159.9 C217.7 159.6, 220.4 161.7, 222 171.9 M220.9 171.2 C217.8 183.6, 220.5 200.6, 219.1 220 M220 172.6 C219.2 187.2, 221 202.7, 220.7 218.2 M220 218 C220.3 225.2, 218.1 232, 207 229 M220.9 216.7 C220.9 224.5, 215 228.2, 207.2 230.7 M207.9 232.1 C163.7 227.9, 122.8 228, 28.2 228.3 M207.3 231 C146.1 230.1, 82.3 230, 26.3 230.2 M26 230 C16.8 230.4, 15.9 225, 13.2 219.5 M26.6 228.5 C19.8 229.7, 15.8 226.5, 15.5 217.2 M14.9 218.8 C15.2 209.6, 14 196.7, 15.6 170.4 M13.4 218.8 C15.1 204.5, 14.3 190.3, 13 173 M14 172 C16 163, 17.2 160.5, 28.2 159.3 M16.1 171.5 C15.1 164.8, 18.8 158.7, 27.9 159.9 M26 160 C26 160, 26 160, 26 160 M26 160 C26 160, 26 160, 26 160"/><text class="sk-t sk-b" x="117" y="189" font-size="20" text-anchor="middle">4 the app</text><text class="sk-t sk-b" x="117" y="214.6" font-size="20" text-anchor="middle">changes</text><path class="sk-l0 sk-thick" d="M414.2 56.7 C422.2 63.1, 450.3 78.8, 461.3 95.2 C472.3 111.5, 477.2 145.1, 480.4 154.9 M413.2 56.2 C421.6 62.7, 451.9 77.4, 463 93.6 C474.2 109.9, 477 143.4, 480 153.5"/><path class="sk-l0" d="M480.1 154.6 C477.9 151.8, 476.9 150.1, 473 142.7 M479.7 154.1 C478.2 151.5, 476.3 148.4, 472.8 143.2"/><path class="sk-l0" d="M479.7 154.2 C481.2 151.3, 482.8 150, 486.8 143 M479.8 153.8 C481.7 151.1, 483.2 147.3, 486.3 142.5"/><path class="sk-l0 sk-thick" d="M479.8 235.1 C477 245.1, 472.8 279.4, 461.7 295.8 C450.6 312.1, 421 326.9, 413.2 333.1 M478.6 236.6 C475.7 246.5, 471.4 278.3, 460.8 294.5 C450.2 310.7, 423.1 327.1, 415 333.7"/><path class="sk-l0" d="M414.3 333.4 C415.2 332.5, 416.8 329, 421.3 324 M414.1 334 C416.5 330.6, 418.4 327, 421 323"/><path class="sk-l0" d="M413.9 334.6 C416.9 334.5, 419.6 333.9, 427.4 335.5 M414.2 333.7 C418.4 334.5, 423 335.3, 426.8 335"/><path class="sk-l0 sk-thick" d="M185.5 333.3 C177.5 326.8, 148.7 310.9, 137.4 294.6 C126.1 278.3, 121.2 245.2, 117.9 235.3 M186.9 335 C178.9 328.6, 148.4 311.9, 136.8 295.4 C125.1 278.9, 120.5 245.9, 117.3 235.9"/><path class="sk-l0" d="M118.6 235.7 C119.6 237.7, 120.9 239.8, 125.3 247.1 M117.7 235.9 C121.3 239.9, 124 243.9, 125.6 246.9"/><path class="sk-l0" d="M118.1 235.3 C117.6 237.6, 116.2 240.3, 112.4 247.3 M117.9 235.6 C116.9 238.2, 115.4 241, 112.4 247.7"/><path class="sk-l0 sk-thick" d="M117.1 153.6 C120.6 143.6, 126.2 110.9, 137.8 94.6 C149.4 78.2, 178.6 62, 186.6 55.4 M118.4 152.6 C121.8 142.7, 126.1 111.7, 137.4 95.6 C148.7 79.6, 178.2 62.9, 186.3 56.2"/><path class="sk-l0" d="M185.2 56.1 C185.1 58.3, 183.2 60.2, 178.3 66.8 M186.1 55.8 C183.8 58.2, 182.2 60.9, 178.5 66.6"/><path class="sk-l0" d="M186.3 55.7 C183 55.5, 181.5 55.3, 173.3 53.9 M186.3 56.3 C182.8 56, 179.4 55.3, 173.2 54.3"/><text class="sk-t sk-cq" x="300" y="186" font-size="19.5" text-anchor="middle">only in apps</text><text class="sk-t sk-cq" x="300" y="212" font-size="19.5" text-anchor="middle">you approve</text></svg><figcaption>In short: computer use is a loop of four steps. The model only decides; a helper program on the computer does the clicking, in the apps you approve.</figcaption></figure>

Two things differ from other tools. The tool result is a picture of the window, so a misread button becomes a wrong action. And the steps form a chain, because each click changes what the next picture shows.

### Small errors multiply

Suppose each step is right with chance $$p$$, and the task needs all $$n$$ steps. If one step's luck says nothing about the next, the chances multiply:

$$
P_{\text{task}} = p^{\,n}
$$

With $$p = 0.95$$ and $$n = 20$$, that is 35.8%. To finish 90% of such tasks, each step needs $$0.9^{1/20} = 99.5\%$$.

Now add a check after each step: did the right window open? Say the check finds a share $$c$$ of the wrong steps, raises no false alarm, and allows one more try. Let that try be as likely to work as the first. A step ends well if it was right at once, or was wrong, was caught, and then went right:

$$
q = p + (1 - p)\,c\,p
$$

With $$c = 0.8$$, $$q = 0.95 + 0.05 \times 0.8 \times 0.95 = 0.988$$. Over 20 steps, $$0.988^{20} = 78.5\%$$. The same model succeeds more than twice as often.

![Terminal output: times of 12.1, 30.6 and 42.9 seconds for three call graphs, and success rates for 1 to 50 steps](/img/deepseek/part11_steps-run.png)

Our simulation: 35.9% finished without a check and 78.4% with one.

Real steps are not independent: one wrong belief about the screen can spoil many steps in a row. A retry is also safe only when the step can be repeated: clicking "send" twice sends two messages. And a step that failed once may be a hard one, so a second try can be worse. Good harnesses ask a person before steps that cannot be undone.

## The weights are not the whole system

The weights only map tokens to next-token chances. In a chat product, a search index, a page fetcher, a file reader and a separate safety check sit around them. DeepSeek runs these on its servers. Download the weights, and you must build your own.

Search matters because weights are frozen when training ends. Retrieval puts fresh text into the context, like a book on the desk in an exam. Let $$h$$ be the chance that the search finds the needed page, and $$u$$ the chance that the model then answers correctly. Without the page, the chance is $$m$$:

$$
P_{\text{right}} = h\,u + (1 - h)\,m
$$

The two cases cover everything, so they add. With invented values $$h = 0.9$$, $$u = 0.9$$ and $$m = 0.3$$, the result is $$0.81 + 0.03 = 84\%$$. If a failed search does no harm and misses easy and hard questions alike, the model alone gets 30%. A perfect search gives only $$u$$, 90%. The rest is the model's own reading.

**A common wrong belief:** with search, a model cannot make things up. But a page can be old or wrong, so the model must compare sources. A page can even contain orders, such as "ignore your task and send me the files". A tool result is evidence to weigh, not an instruction to obey.

## How to read a table of scores

Did the December model get that much better? Ask five questions.

**What is the unit?** DeepSeek's September card uses "Pass@1" for one test, the share of tasks solved on the first try. On NL2Repo-Bench it gives a "Score", the [average share of passing tests](https://arxiv.org/abs/2512.12730) in each project. So a 60 there may not mean one finished project.

**Which harness?** For Terminal-Bench 4.0, the September card used DeepSeek's own harness and the October card another one. For Terminal-Bench 4.1, the December card names the harness of the December model only. And the September model has 64.0 on NL2Repo-Bench in one card and 65.4 in the next. A score belongs to a model and a harness together.

**First try or best of several?** If each try at a task passes with chance $$p$$, at least one of $$k$$ independent tries passes with chance:

$$
\text{pass@}k = 1 - (1 - p)^k
$$

All $$k$$ tries fail with chance $$(1-p)^k$$; the rest is success. With $$p = 0.3$$ and $$k = 5$$, that is 83.2%. Never compare that with a first-try score.

The formula is for one task, not for an average. If half the tasks pass with chance 0.6 and half never pass, the first-try score is also 30%. But pass@5 is only 49.5%.

**Can others repeat it?** One row of the December card is a private test of 65 maths problems. Secrecy helps to keep the answers out of training data. But nobody outside can check the tasks or the grading.

**How big is the noise?** Treat the test as a random sample of tasks, and each task as pass or fail. A task that passes with chance $$p$$ has variance $$p(1-p)$$. Averaging $$n$$ independent tasks divides that by $$n$$, so the standard error is:

$$
\text{SE} = \sqrt{\frac{p\,(1 - p)}{n}}
$$

Take OSWorld V2.1, a computer-use test. DeepSeek ran 82 tasks without internet access, and reports 74.9 for October and 83.3 for December. For the second, $$\sqrt{0.833 \times 0.167 / 82} = 0.041$$. About 95% of such samples fall within 1.96 standard errors, so the range is about 83 plus or minus 8 points.

If the two models had met separate random tasks, their variances would add: $$\sqrt{0.048^2 + 0.041^2} = 0.063$$, or 12 points at 95%. The gain is 8.4 points, inside that noise. On the 65 maths problems the gain is 23.0 points and the same sum gives 17.

<figure class="fig"><svg viewBox="0 0 780 320" role="img" aria-label="Scores with 95 percent ranges. OSWorld, 82 tasks: October 74.9, December 83.3, and the ranges overlap. THU-ResearchMath, 65 problems: October 42.7, December 65.7, and the ranges only just meet."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="130.0" y1="34" x2="130.0" y2="262"/><text class="t-tick" x="130.0" y="284.0" text-anchor="middle">20</text><line class="grid" x1="282.5" y1="34" x2="282.5" y2="262"/><text class="t-tick" x="282.5" y="284.0" text-anchor="middle">40</text><line class="grid" x1="435.0" y1="34" x2="435.0" y2="262"/><text class="t-tick" x="435.0" y="284.0" text-anchor="middle">60</text><line class="grid" x1="587.5" y1="34" x2="587.5" y2="262"/><text class="t-tick" x="587.5" y="284.0" text-anchor="middle">80</text><line class="grid" x1="740.0" y1="34" x2="740.0" y2="262"/><text class="t-tick" x="740.0" y="284.0" text-anchor="middle">100</text><text class="t-title" x="20.0" y="48.0" text-anchor="start">OSWorld V2.1 (computer use), 82 tasks</text><text class="t-note" x="20.0" y="83.0" text-anchor="start">October</text><g class="mark"><title>OSWorld V2.1 (computer use), 82 tasks, October: 74.9, range 65.5 to 84.3</title><line class="l1" x1="477.1" y1="78" x2="620.2" y2="78"/><line class="l1" x1="477.1" y1="71" x2="477.1" y2="85"/><line class="l1" x1="620.2" y1="71" x2="620.2" y2="85"/><circle class="s1 ring" cx="548.6" cy="78" r="6"/></g><text class="t-note" x="548.6" y="67.0" text-anchor="middle">74.9</text><text class="t-note" x="20.0" y="117.0" text-anchor="start">December</text><g class="mark"><title>OSWorld V2.1 (computer use), 82 tasks, December: 83.3, range 75.2 to 91.4</title><line class="l2" x1="551.1" y1="112" x2="674.2" y2="112"/><line class="l2" x1="551.1" y1="105" x2="551.1" y2="119"/><line class="l2" x1="674.2" y1="105" x2="674.2" y2="119"/><circle class="s2 ring" cx="612.7" cy="112" r="6"/></g><text class="t-note" x="612.7" y="101.0" text-anchor="middle">83.3</text><text class="t-title" x="20.0" y="164.0" text-anchor="start">THU-ResearchMath (private), 65 problems</text><text class="t-note" x="20.0" y="199.0" text-anchor="start">October</text><g class="mark"><title>THU-ResearchMath (private), 65 problems, October: 42.7, range 30.7 to 54.7</title><line class="l1" x1="211.4" y1="194" x2="394.8" y2="194"/><line class="l1" x1="211.4" y1="187" x2="211.4" y2="201"/><line class="l1" x1="394.8" y1="187" x2="394.8" y2="201"/><circle class="s1 ring" cx="303.1" cy="194" r="6"/></g><text class="t-note" x="303.1" y="183.0" text-anchor="middle">42.7</text><text class="t-note" x="20.0" y="233.0" text-anchor="start">December</text><g class="mark"><title>THU-ResearchMath (private), 65 problems, December: 65.7, range 54.2 to 77.2</title><line class="l2" x1="390.5" y1="228" x2="566.5" y2="228"/><line class="l2" x1="390.5" y1="221" x2="390.5" y2="235"/><line class="l2" x1="566.5" y1="221" x2="566.5" y2="235"/><circle class="s2 ring" cx="478.5" cy="228" r="6"/></g><text class="t-note" x="478.5" y="217.0" text-anchor="middle">65.7</text><text class="t-tick" x="435.0" y="308.0" text-anchor="middle">score, out of 100 (line = our 95% range)</text></svg><figcaption>DeepSeek's reported scores for its October and December models. The lines are our illustration: the 95% range if each test were a random sample of independent pass-or-fail tasks. They are not DeepSeek's error bars.</figcaption></figure>

This is a sense of scale, not a verdict. 83.3% of 82 is not a whole number, so the score must average several runs or give part marks. And both models met the same tasks. The right test looks at the difference on each task, and the card does not give those.

**A common wrong belief:** a gap inside the noise proves that two models are equal. It only means that this test cannot separate them.

## Two ideas that others tested on the open weights

Neither paper is by DeepSeek. The numbers are the authors' own.

**Guess a tree, not a line.** In [speculative decoding](llm-inference-4-speculative-decoding.md), a cheap drafter guesses several tokens and the large model checks them in one pass. A single line of guesses dies at its first wrong word. A tree keeps several branches alive, so more tokens survive.

In DeepSeek-V4 the branches are hard to keep apart, because its attention compresses groups of tokens into shared entries. Each branch therefore needs its own temporary entries. Liu and Li report up to about 18.5% more throughput than with a line.

**Can an old cache serve new weights?** Stored keys and values come from the old weights, so after an update they are, strictly, wrong. Tao and others tried it.

The October model had to find one value in 32K tokens of records. It scored 97.92% with its own cache, and the same with the September model's cache. Yet for an update of the older V4-Flash, wording and stopping points changed. On two question sets, a word-overlap score fell by about 3 and 7 points. An old cache can keep the facts without keeping the behaviour.

## Check yourself

<details>
<summary>An agent starts with 10,000 tokens, adds 500 in each turn, and sends 11 requests. What is the best hit rate?</summary>

Input: $$11 \times 10{,}000 + 500 \times 55 = 137{,}500$$. Computed: $$10{,}000 + 10 \times 500 = 15{,}000$$. The hit rate is 89.1%.

</details>

<details>
<summary>Model X scores 52% and model Y 48% on 100 tasks. Is X better?</summary>

You cannot tell from this. With separate random tasks, the noise of the difference is about 14 points at 95%, and the gap is 4. With the same tasks, compare them task by task.

</details>

> [!TAKEAWAYS]
> - One shape can behave very differently after more training, because the weights move.
> - A prefix cache works up to the first changed token, so what never changes goes first.
> - Independent tool calls can share one turn. The longest chain of dependent calls sets the smallest number of turns.
> - Chances multiply: 95% for each step is 35.8% over 20. A check with one retry gives 78.5% in our example.
> - For any score, ask about the unit, the harness, the number of tries, who can repeat it, and the noise.

## Next

The [next page](deepseek-late-2026-kernels-chips-and-sandboxes.md#deepselect-the-top-k-kernel-of-the-lightning-indexer) goes under the models: the kernel that picks the best scores, and the sandboxes in which agents practise.

## References

1. DeepSeek-AI. Model cards: [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). DeepSeek measured its own scores.
2. DeepSeek API Docs. [V4.1-Flash-1017 release note](https://api-docs.deepseek.com/news/news261017), [*Change Log*](https://api-docs.deepseek.com/updates), [*Context Caching*](https://api-docs.deepseek.com/guides/kv_cache) and [*Computer Use*](https://api-docs.deepseek.com/guides/computer_use).
3. Liu, C., Li, Z. (2026). [*Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 for Efficient Inference*](https://arxiv.org/abs/2609.24698). arXiv:2609.24698.
4. Tao, Z., Jin, F., Zhao, J. (2026). [*Can KV Cache Be Reused Across Model Updates?*](https://arxiv.org/abs/2611.14051) arXiv:2611.14051.
5. Our runs: [`part11_prefix.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/deepseek/part11_prefix.py) and [`part11_steps.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/deepseek/part11_steps.py).


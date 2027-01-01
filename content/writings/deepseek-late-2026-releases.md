---
title: "DeepSeek in Late 2026: Every Release from September to December"
description: "A dated list of what DeepSeek shipped in the last four months of 2026: three V4.1-Flash models, new APIs, price changes, and what is open."
date: 2027-01-01
tags: [deepseek, releases, agents, tool-calls, computer-use, api, pricing]
series: "DeepSeek, From the Ground Up"
series_part: 32
motif: timeline
accent: "#2f9e8f"
---

On 14 December 2026 DeepSeek replaced the model behind its API for the third time in four months. The new model, DeepSeek-V4.1-Flash-1214, has the same shape as the one from September. Its `config.json` file is the same, byte for byte. Still, DeepSeek reports that its score on Terminal-Bench 4.1, a test of long tasks in a terminal, went from 39.2 to 61.1 in two months. Those are DeepSeek's own measurements.

The one new architecture of these months came in September. After that, DeepSeek trained the same model again, gave it tools, and ported the software under it to a second kind of chip. This page lists every release of those four months with its date and its source. The [page on DeepInfer](deepseek-9-deepinfer.md) covers the serving engine, which also came out in this period.

> [!TIP] The whole idea in one minute
> From September to December 2026 DeepSeek released one new model generation, V4.1-Flash (10 September), and two retrained updates of it (17 October and 14 December). All three have open weights under the MIT license.
>
> The API got cheaper in September. Then it grew sideways: a search engine, file reading, speech, and in December a guide for letting the model use a desktop. The December model calls several tools at once, so an agent waits for fewer round trips.
>
> Under the models, DeepSeek released kernels and libraries for Huawei Ascend chips, and said V4.1-Flash "was jointly trained on NVIDIA and Ascend 950DT GPUs". There was no V4.1-Pro, no new reasoning model and no new dataset.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A timeline of late 2026. 10 September: V4.1-Flash and lower prices. 17 October: V4.1-Flash-1017 and the Search API. 13 November: the application APIs. 14 December: V4.1-Flash-1214 with parallel tool calls and computer use."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">September to December 2026</text><path class="sk-l0 sk-thick" d="M19.1 199.4 C133.6 201.8, 245.7 201.7, 583.3 199.4 M19.8 199.9 C216.7 202.8, 414.5 202.8, 584 199.7"/><path class="sk-l0" d="M584.3 200.7 C581.6 201.1, 580.2 202.8, 572.7 207.1 M583.9 199.7 C580 202.3, 575.6 205.4, 573 206.3"/><path class="sk-l0" d="M583.9 200.3 C582.2 198, 579.1 197.5, 573.2 193.1 M584.1 200.1 C579.6 197.1, 575.6 194.8, 573.2 193.6"/><circle class="sk-f3" cx="84" cy="200" r="12"/><path class="sk-l3" d="M83.1 188 C85.3 187.6, 87.5 189.2, 89.3 190.8 C91.1 192.3, 93.3 194.9, 94 197.4 C94.7 199.9, 94.5 203.5, 93.6 205.7 C92.7 207.9, 90.7 209.5, 88.5 210.6 C86.3 211.6, 82.6 212.6, 80.2 211.9 C77.9 211.2, 75.3 208.4, 74.2 206.4 C73 204.4, 72.9 202.5, 73.3 199.9 C73.6 197.2, 74.5 192.5, 76.3 190.5 C78.1 188.5, 82.9 188.4, 84.3 187.8 C85.7 187.2, 84.8 186.5, 84.7 186.9 M83.9 186 C86.1 185.6, 89.3 186.6, 91 188.6 C92.7 190.6, 93.8 195.5, 94.2 198.2 C94.6 200.9, 94.7 202.4, 93.4 204.7 C92.1 207.1, 88.6 211.4, 86.6 212.5 C84.6 213.5, 83.1 212.1, 81.3 211.2 C79.5 210.3, 77.2 209.1, 75.8 206.9 C74.4 204.8, 72.5 201, 72.7 198.4 C72.8 195.9, 74.9 193.4, 76.5 191.6 C78.2 189.9, 81.1 188.3, 82.6 187.8 C84 187.4, 85 188.6, 85.3 188.8"/><text class="sk-t sk-b" x="84" y="96" font-size="21" text-anchor="middle">10 Sep</text><text class="sk-t" x="84" y="126" font-size="20" text-anchor="middle">V4.1-Flash</text><text class="sk-t" x="84" y="154" font-size="20" text-anchor="middle">lower prices</text><circle class="sk-f1" cx="232" cy="200" r="12"/><path class="sk-l1" d="M228.8 188.9 C230.7 187.7, 233.1 187.6, 235.1 188.2 C237.1 188.9, 239.4 190.4, 240.9 192.8 C242.4 195.2, 244.1 199.8, 244.1 202.7 C244 205.6, 242.4 208.4, 240.6 210.3 C238.8 212.1, 235.9 213.7, 233.4 213.6 C231 213.5, 227.8 211.2, 225.8 209.5 C223.7 207.8, 221.7 206.1, 221.2 203.6 C220.8 201.2, 221.3 197.3, 223 194.7 C224.7 192, 229.5 188.9, 231.4 187.9 C233.2 186.9, 234.2 188.4, 234.1 188.7 M228.9 186.8 C231.2 185.8, 233.8 186.1, 236.3 187.7 C238.7 189.3, 242.6 193.5, 243.7 196.4 C244.7 199.2, 243.4 202.2, 242.6 204.6 C241.8 206.9, 240.5 209, 238.6 210.6 C236.8 212.1, 233.7 214.3, 231.4 213.9 C229.1 213.4, 226.5 210.3, 224.9 207.9 C223.3 205.6, 222.1 202.1, 222 199.7 C222 197.3, 223.4 195.3, 224.7 193.3 C226 191.3, 228.9 188.6, 229.7 187.8 C230.5 187, 229.6 188.5, 229.5 188.5"/><text class="sk-t sk-b" x="232" y="250" font-size="21" text-anchor="middle">17 Oct</text><text class="sk-t" x="232" y="280" font-size="20" text-anchor="middle">Flash-1017</text><text class="sk-t" x="232" y="308" font-size="20" text-anchor="middle">Search API</text><circle class="sk-f4" cx="380" cy="200" r="12"/><path class="sk-l4" d="M384.3 190.4 C386.7 191.1, 389.5 192.3, 390.5 194.4 C391.5 196.6, 391.1 200.8, 390.5 203.2 C389.9 205.5, 388.6 207, 386.8 208.4 C384.9 209.8, 381.6 211.7, 379.3 211.6 C377 211.6, 374.6 209.9, 372.9 208.1 C371.1 206.4, 369 203.7, 368.6 201.1 C368.3 198.5, 369.4 194.6, 370.7 192.5 C372 190.5, 373.8 189, 376.4 188.7 C379 188.5, 384.7 190.5, 386.4 191 C388.2 191.6, 387.1 192.1, 386.9 192 M377.3 189.2 C379.6 188.3, 382.6 187.3, 384.7 188.3 C386.7 189.3, 388.5 193.2, 389.6 195.3 C390.7 197.4, 391.9 198.7, 391.5 200.7 C391.1 202.7, 388.9 205.5, 387.2 207.3 C385.5 209.2, 383.7 211.5, 381.6 211.6 C379.4 211.6, 376.5 209.5, 374.3 207.7 C372.1 205.9, 369.1 202.7, 368.4 200.8 C367.7 198.8, 368.4 197.8, 369.8 195.9 C371.3 194, 375.8 190.4, 377 189.4 C378.1 188.4, 377.1 189.5, 377 189.8"/><text class="sk-t sk-b" x="380" y="96" font-size="21" text-anchor="middle">13 Nov</text><text class="sk-t" x="380" y="126" font-size="20" text-anchor="middle">app features</text><text class="sk-t" x="380" y="154" font-size="20" text-anchor="middle">as APIs</text><circle class="sk-f3" cx="516" cy="200" r="12"/><path class="sk-l3" d="M518 189.5 C520.5 189.8, 523.9 191.5, 525.4 193 C526.9 194.5, 527.2 196.3, 527.1 198.6 C526.9 200.9, 526 204.6, 524.5 206.6 C522.9 208.7, 519.9 210.5, 517.7 210.9 C515.5 211.3, 513.4 210.2, 511.2 209.1 C509.1 208.1, 505.6 207, 504.5 204.7 C503.5 202.5, 504.1 197.8, 505 195.6 C505.9 193.3, 507.7 192.3, 510 191.3 C512.4 190.3, 517.5 189.9, 519.1 189.7 C520.7 189.4, 519.7 189.8, 519.5 189.7 M510.4 190.6 C512.2 189.2, 515.6 187.5, 517.7 188 C519.8 188.6, 521.5 191.8, 523.2 193.9 C525 196, 528 198.1, 528.1 200.5 C528.1 202.9, 525.5 206.7, 523.6 208.3 C521.6 209.9, 518.4 209.8, 516.4 210.3 C514.5 210.8, 513.5 212.2, 511.8 211.4 C510.1 210.5, 507.2 207.9, 506.4 205.1 C505.5 202.3, 506.1 197.1, 506.6 194.6 C507 192, 508.5 190.7, 509 190 C509.4 189.2, 508.8 190, 509.4 190.1"/><text class="sk-t sk-b" x="516" y="250" font-size="21" text-anchor="middle">14 Dec</text><text class="sk-t" x="516" y="280" font-size="20" text-anchor="middle">Flash-1214</text><text class="sk-t" x="516" y="308" font-size="20" text-anchor="middle">tools in parallel</text><text class="sk-t sk-cq" x="300" y="372" font-size="19.5" text-anchor="middle">one new generation, then the same network trained again</text></svg><figcaption>In short: four months, four dated steps. The model generation came in September; the two later models are the same network, trained again.</figcaption></figure>

## Every release, by date

We read four places on 1 January 2027. They are the repositories of the `deepseek-ai` account on GitHub, its models on Hugging Face, the DeepSeek API change log, and arXiv. The table holds what they date from 1 September to 31 December 2026. For a repository with no dated release note, the date is the day it was created.

| Date (2026) | Release | Kind | License |
|---|---|---|---|
| 8 Sep | DeepJIT | library that compiles kernels at run time | MIT |
| 10 Sep | **DeepSeek-V4.1-Flash**, with its technical report | model | MIT |
| 10 Sep | API price cut; new model name `deepseek-flash` | API | |
| 10 Sep | DeepSelect 1.0.0; V4.1 kernels in FlashMLA and DeepGEMM | kernels for sparse attention and experts | MIT |
| 10 Sep | deepseek-recipe | prompt and response library, Rust and Python | MIT |
| 17 Sep | V4.1-Flash paper on arXiv (2609.19969) | paper | |
| 19 Sep | DSec paper on arXiv (2609.22978) | paper | |
| 30 Sep | DeepGEMM-Ascend, DeepEP-Ascend, Ascend kernels in FlashMLA, DeepSelect and TileKernels | libraries for Huawei chips | MIT, except DeepEP-Ascend (no license file) |
| 30 Sep | dsh-libreoffice-kit and dsh-node-addon-require-builtin | helper packages for Node.js (first release of the kit: 1 December) | MPL 2.0 and MIT |
| 16 Oct | DeepInfer | serving engine | Apache 2.0 |
| 17 Oct | **DeepSeek-V4.1-Flash-1017** | model update | MIT |
| 17 Oct | Search API and Fetch API | API | |
| 20 Oct | deepseek-recipe 0.2.0, which changes the API of every package | library update | MIT |
| 31 Oct | dsh-superagent-prototype | research prototype of a coding agent | MIT |
| 13 Nov | Application APIs: web search, file input, link reading, safety check, OCR, speech | API | |
| 13 Nov | chat-demo | demo chat client | MIT |
| 18 Nov | Server-side search calls are no longer billed one by one | price change | |
| 26 Nov | DeepSelect 1.1.0; updates of DeepGEMM, DeepGEMM-Ascend and FlashMLA | kernels | MIT |
| 28 Nov | DeepInfer performance update for Ascend 950DT and NVIDIA SM100 | serving engine | Apache 2.0 |
| 14 Dec | **DeepSeek-V4.1-Flash-1214**, and the Computer Use guide | model update | MIT |
| 25 Dec | Image search in the Search API | API | |

One more project moved through the whole period. DeepSeek Harness, the open agent program from August, published 50 versions between 1 September and 29 December. GitHub marks every one of them as a pre-release.

Just as useful is what the lists do **not** hold. On 1 January 2027 there was no V4.1-Pro and no model named V5. There was no new R-series reasoning model, and no new OCR, vision, coder, math or prover model. Hugging Face showed two DeepSeek datasets, from 2024 and 2025, and nothing newer.

## September: V4.1-Flash and a cheaper API

V4.1-Flash is the one new generation of the period. The series already explains it: the [page on V4.1-Flash](deepseek-one-cache-for-many-layers.md#v41-flash-890-bytes-per-token) covers its global cache of 890 bytes for each token. Here we keep to what the release changed for a user.

DeepSeek's release note gives three facts about the model. It is a "552B-parameter MoE". The model card calls these the backbone parameters, and lists 196B more in Engram, its lookup memory. It uses "just 8B active parameters for input, 16B for output". And against the generation before it, its key-value cache needs "1/4 the HBM" and "1/8 the SSD storage".

The cache is why the price fell. An agent sends the same long context again at every step, so most of its input tokens can be cache hits. The note says so directly: "Cache-hit charges often account for a large share of agent costs."

### The new prices

The prices below took effect at 04:00 UTC on 10 September 2026. They were still on the pricing page on 1 January 2027. All are for one million tokens of `deepseek-flash`.

| | Input, cache hit | Input, cache miss | Output |
|---|---|---|---|
| Off-peak | $0.003 | $0.15 | $0.60 |
| Peak hours | $0.006 | $0.30 | $1.20 |

Peak hours are 01:00 to 04:00 and 06:00 to 10:00 UTC on weekdays, except Chinese public holidays. All other hours are off-peak, at half the price.

A small example shows what the cache-hit price means. Take an agent that works for 100 steps on a context of 200,000 tokens. It sends that context 100 times, which is 20 million input tokens. The bill is tokens times price ([the full formula](deepseek-open-code-data-and-api.md#how-a-bill-is-counted)). If every token were a cache miss at peak price, the input would cost 20 times $0.30, which is $6.00. If every token is a cache hit, it costs 20 times $0.006, which is $0.12.

Both are limits. Assume the cache holds nothing of this context when the task starts. Then the first request is a miss. With one miss and 99 hits, the input costs 0.2 × $0.30 + 19.8 × $0.006 = $0.1788, before any new tokens.

The hit price is one fiftieth of the miss price. But a hit is not guaranteed. The API documents say that the start of the request must match a stored piece exactly, and that the cache works on a "best-effort" basis. Change an early line of the prompt, and the text after it is a miss.

For the prices before September, see [the price history](deepseek-open-code-data-and-api.md#prices-over-time).

### A reversal about V4-Pro

The September note also said something that did not happen. It said "We're phasing out V4-Pro", and that from 14 September all `deepseek-v4-pro` requests would go to V4.1-Flash, "until V4.1-Pro launches".

The change log entry dated 10 September says the opposite: "In response to user demand, we have decided to continue providing API services for DeepSeek V4 Pro after September 14, 2026". On 1 January 2027 the pricing page still listed `deepseek-v4-pro` as DeepSeek-V4-Pro-0813. That sentence in the note is also the only place where DeepSeek names a V4.1-Pro. It gives no date.

## October: the same model, trained again

DeepSeek-V4.1-Flash-1017 came out on 17 October. Its model card calls it "a minor update". The release note names the method in one phrase: the model "uses reinforcement learning with self-feedback to improve end-to-end project development". DeepSeek did not publish how that works, and there is no paper for it. The [page on reasoning by reinforcement learning](deepseek-4-r1-and-reasoning-by-rl.md) explains the published methods that came before.

What DeepSeek did publish is a table of scores. All of them are its own measurements.

| Benchmark | V4.1-Flash (September) | V4.1-Flash-1017 |
|---|---|---|
| HLE, without tools | 36.8 | 42.6 |
| Terminal-Bench 4.0 | 31.2 | 42.3 |
| DeepSWE v1.1 | 74.2 | 77.0 |
| ProgramBench (September: Almost@1) | 20.3 | 29.1 |
| NL2Repo-Bench | 65.4 | 68.2 |
| Agents' Last Exam | 31.8 | 35.4 |

Compare down a column with care, because the rows use different units. Terminal-Bench counts tasks solved on the first try. DeepSWE counts resolved issues, and NL2Repo-Bench has its own score.

For ProgramBench, September's card names the metric Almost@1, which also counts nearly complete solutions; October's card names none. The harness, the program that runs the model through the test, can differ too. September's card names DeepSeek's own harness for Terminal-Bench 4.0, and October's card names a third-party one. September's card also gives 64.0 for NL2Repo-Bench, not the 65.4 of the later table.

The card adds that the update "reduces task execution time and output length". A shorter output lowers that part of the bill.

### The Search and Fetch APIs

On the same day DeepSeek opened the search engine behind its own chat product. The change log says it "indexes hundreds of billions of web pages", and the note says it serves "hundreds of millions of requests daily worldwide". Both numbers are DeepSeek's own.

> [!DEFINITION] Search API and Fetch API
> A **Search API** takes a query and returns a list of web results. A **Fetch API** takes one address and returns the text of that page. Search finds pages, and can also return their text. Fetch reads one page whose address you already have. Each works alone.

Each of the two costs $0.75 for 1,000 successful requests. So one search costs $0.00075, and a task that searches 40 times costs 3 cents for the searches.

## November: the app's features become an API

DeepSeek's chat app does more than run a model. It searches the web, reads files and links, and checks content. Since October, server-side search also worked inside some coding tools. A developer who wanted the same in their own program had to build that loop. The code calls the model, runs the search, puts the results into the context, and calls the model again.

The release of 13 November puts that loop on DeepSeek's servers for every API user. A request turns a feature on with a parameter, and the service does the rest. The change log lists five features for `deepseek-flash`:

1. **Web search.** With thinking off and the tool `deepseek_web_search` on, the model searches and answers with citations.
2. **Deep thinking search.** With thinking on, the model searches and reads links over many reasoning steps.
3. **File input.** PDFs, Office files and images go into the context after text extraction or layout parsing.
4. **Link reading.** With the tool `deepseek_read_url` on, the service fetches the links in the user's message.
5. **Safety check.** The service reviews input and output. It blocks the request with an error, or ends the answer with a refusal marker, sometimes after part of the text was already streamed. The [safety guide](https://api-docs.deepseek.com/guides/safety/) explains its levels.

Five services are also separate APIs with their own prices.

| API | Unit | Price on 1 January 2027 |
|---|---|---|
| Search (text and images) | 1,000 successful requests | $0.75 |
| Fetch | 1,000 successful requests | $0.75 |
| File parsing and OCR | 1,000 pages | $0.225 |
| Text to speech | 10,000 characters | $0.45 (for a limited time, $0.225) |
| Speech to text | one hour of audio | $0.116 (for a limited time, $0.058) |

Five days later the billing of search changed. From 18 November (12:00 Beijing time), a search or a page fetch that the model itself starts on the server has no separate charge. The pricing page says the results are added to the context and "billed as model token usage". A direct call to the Search API still costs $0.75 for 1,000 requests.

DeepSeek also published **chat-demo**, a chat client that runs fully in the browser, under the MIT license. It is a worked example of these APIs, not a product.

> [!WARNING] The server-side tools are not in the open weights
> The weights you download are the model only. Web search, file parsing, speech and the safety check run on DeepSeek's servers. If you serve V4.1-Flash yourself, you get none of them, and you must supply your own search and your own tools.

## December: tools in parallel

The December model, V4.1-Flash-1214, is the main event of the period for anyone who runs agents. To see why, we need one idea.

> [!DEFINITION] Tool call
> A **tool call** is a structured message in which the model asks the program around it to do something. Examples are reading a file, running a command and searching the web. The program runs it and sends the result back as new input. The model cannot continue until that result arrives.

> [!DEFINITION] Agent harness
> An **agent harness** is that program around the model. It holds the loop: send the context to the model, run the tool calls it asks for, add the results, and send again. DeepSeek Harness is one such program; several others exist.

### Why one call at a time is slow

Each tool call that waits for its result costs a **round trip**: the model writes, stops, the tool runs, and the model starts again. A task with many small steps is mostly waiting.

Here is a small example with invented numbers, only to show the arithmetic. An agent must read six files before it can fix a bug. To start a turn, the model needs 4 seconds. To write one call takes 1 second. One file read takes 2 seconds.

With one call in each turn, the agent needs six round trips. Each one costs 4 + 1 + 2 = 7 seconds, so the total is 42 seconds. With **parallel tool calls**, the model asks for all six files in one turn. It starts once (4 seconds), writes six calls (6 seconds), and waits once, because the six reads run at the same time (2 seconds). The total is 12 seconds.

The same arithmetic as a formula:

$$
T = R \times (t_{\text{start}} + t_{\text{tool}}) + C \times t_{\text{write}}
$$

Here $$T$$ is the wall-clock time of the six reads. $$R$$ is the number of round trips. $$t_{\text{start}}$$ is the time to start one turn, and $$t_{\text{tool}}$$ is the wait for its tools. $$C$$ is the number of calls, and $$t_{\text{write}}$$ is the time to write one. One at a time, $$R = 6$$ and $$T = 6 \times (4 + 2) + 6 \times 1 = 42$$ seconds. In parallel, $$R = 1$$ and $$T = 1 \times (4 + 2) + 6 \times 1 = 12$$ seconds.

It comes from adding up the turns. A turn that writes $$c$$ calls lasts $$t_{\text{start}} + c \times t_{\text{write}} + t_{\text{tool}}$$. Over $$R$$ turns, the start and the wait are paid $$R$$ times. The writing is paid once for each call, and all the turns together write $$C$$ calls.

Now take the parallel time, with $$R = 1$$, from the time with one call in each turn, with $$R = C$$. The writing cancels:

$$
T_{\text{one by one}} - T_{\text{parallel}} = (C - 1) \times (t_{\text{start}} + t_{\text{tool}})
$$

For six reads that is $$5 \times 6 = 30$$ seconds, which is 42 minus 12. So the saving grows with the number of calls and with the wait of each turn. Faster writing does not change it.

The formula assumes that every turn and every read takes the same time, which is never exactly true. It also assumes that the machine can run all the reads at once. It is our own simplification, not DeepSeek's.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Before and after, for six file reads. One call in each turn: six round trips of 7 seconds, 42 seconds in total. Six calls in one turn: one round trip, 12 seconds in total."><text class="sk-t sk-b" x="14" y="30" font-size="22" text-anchor="start">six file reads</text><text class="sk-t" x="14" y="76" font-size="20" text-anchor="start">one call in each turn</text><path class="sk-f1" d="M22 90L78 90Q86 90 86 98L86 132Q86 140 78 140L22 140Q14 140 14 132L14 98Q14 90 22 90Z"/><path class="sk-l1" d="M19.8 88.6 C35.1 90.6, 44.5 90.3, 76.3 88.6 M21.4 89.8 C40.6 90.4, 61.8 90.4, 77.9 89.2 M78 90 C82.4 88.6, 85.7 92.3, 86.5 99.7 M78.7 90.6 C85.8 89.5, 86.5 92.3, 86.7 100.2 M86 99.9 C86.6 110.4, 87.2 119.2, 85.6 134 M85.3 98.1 C85 107.6, 86.3 115.5, 86.4 132.9 M86 132 C84.6 137, 82.4 139.9, 76.7 142.2 M87.3 132.6 C84.9 136, 80.8 141, 75.7 137.7 M78.2 139.5 C58.6 141.1, 35.6 139.4, 24.2 141.3 M77 141 C64.9 139.7, 50.5 140.1, 23 139.8 M22 140 C18.3 141.8, 16 136.8, 12.3 130.6 M23.5 138.3 C17.2 142.1, 13 138.4, 16.3 133.2 M13.6 133.7 C16.1 119, 15.7 111.4, 14.4 99.3 M13.5 130.9 C13.4 118.7, 13.9 107.1, 14.3 98.6 M14 98 C14.7 94.4, 17.2 88.4, 23.3 88 M14.8 99.6 C15.5 92, 17.5 90.8, 23.6 91.7 M22 90 C22 90, 22 90, 22 90 M22 90 C22 90, 22 90, 22 90"/><text class="sk-t" x="50" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f0" d="M102 90L158 90Q166 90 166 98L166 132Q166 140 158 140L102 140Q94 140 94 132L94 98Q94 90 102 90Z"/><path class="sk-l0" d="M102.9 91.9 C112.6 88.8, 126.1 89.7, 157.6 91.3 M101.8 89 C123.3 89.1, 143.2 90.7, 158.4 88.9 M158 90 C165.1 88.1, 166 91.3, 166.9 96.5 M157.8 90.4 C162.1 91.2, 164.8 93.4, 167.1 99.4 M166.3 96.1 C164.6 106.7, 165.9 114.8, 164 134 M166.3 98.3 C166.1 105.9, 165.4 112, 165 131.9 M166 132 C166.7 135.4, 161.9 142.1, 156.8 139.7 M167.1 130.5 C167.3 137.6, 163 140.1, 157.9 142 M156.6 140.4 C136.5 139.6, 113.6 141.4, 104.2 141.7 M158.6 141 C143.2 140.6, 126.1 140.1, 102 139.9 M102 140 C98.8 139.9, 96 135.2, 95.5 130.1 M100.3 138.4 C97.6 141.3, 93.9 138.2, 92.6 130.8 M92.6 130.5 C94 122.9, 94.8 111.4, 94.8 99.8 M94.2 131.5 C93.9 122.1, 93.2 113.1, 93.9 97.2 M94 98 C95.1 90.5, 98.2 89.1, 100.6 89.9 M95.2 98.9 C95.4 90.8, 95.8 88.4, 102 89.5 M102 90 C102 90, 102 90, 102 90 M102 90 C102 90, 102 90, 102 90"/><text class="sk-t" x="130" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f1" d="M182 90L238 90Q246 90 246 98L246 132Q246 140 238 140L182 140Q174 140 174 132L174 98Q174 90 182 90Z"/><path class="sk-l1" d="M181.7 90.7 C194.4 88.4, 203.3 90.6, 238.9 89.5 M182.2 90.4 C203.9 89.3, 226.8 90.3, 238.9 90.9 M238 90 C243.4 92, 246.3 94.7, 247.3 97.7 M237 90.1 C243.6 87.9, 248.1 94.4, 247.6 98.7 M246.6 96.7 C246.9 109.8, 244.5 123.9, 246.8 134 M245 98.5 C246.3 111, 245.8 124.3, 245.9 130.9 M246 132 C244.3 138.2, 241.5 139.8, 236.9 141.6 M247 132.8 C244.6 139.2, 245.2 139.2, 240.1 141.3 M239.5 141.3 C225.5 139.6, 214.1 140.5, 184.2 137.8 M238 141 C221.4 139.3, 203.9 140.1, 181.1 140.1 M182 140 C174.9 138, 176 138, 174.4 134 M181.4 138.4 C178 140.5, 174.8 138, 174.1 133.5 M175.9 131.7 C171.9 122.3, 173.9 115.9, 175.2 95.9 M174.9 132.2 C174.5 118.7, 174.8 105.5, 173.5 98.1 M174 98 C175.5 91.1, 174.9 89.8, 182.4 91.8 M175.7 98.2 C175.2 94.7, 179.1 91.1, 180.4 92.2 M182 90 C182 90, 182 90, 182 90 M182 90 C182 90, 182 90, 182 90"/><text class="sk-t" x="210" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f0" d="M262 90L318 90Q326 90 326 98L326 132Q326 140 318 140L262 140Q254 140 254 132L254 98Q254 90 262 90Z"/><path class="sk-l0" d="M260.4 89.6 C271.9 92.5, 284.8 91.5, 315.9 92.1 M262.6 89.6 C273.3 89.6, 285.8 89.9, 317.1 90.6 M318 90 C321.8 91.5, 326.6 93.8, 327.7 98.8 M316.1 89.9 C325 89.6, 326.4 90.4, 328 97.9 M326.9 97.2 C324 106.1, 326.7 119.5, 325.1 134 M326 98.6 C325.2 109.3, 327.1 120.8, 326.7 132.2 M326 132 C326.3 136.5, 325.4 142, 317 139 M326.9 130.7 C326.9 135.8, 322.3 138.2, 317.2 140.7 M317.9 142.1 C303.4 138.1, 292.2 138.1, 264.2 138.3 M317.3 141 C299.7 140.1, 279.5 140.1, 262.3 140.2 M262 140 C255.5 140.4, 255.9 136.3, 253.2 133.5 M262.6 138.5 C258.5 139.7, 255.8 137.8, 255.5 131.2 M254.9 132.8 C255.1 126.2, 253.9 115.9, 255.6 96.4 M253.4 132.8 C255.1 122.1, 254.2 111.5, 253 99 M254 98 C256 91.6, 255.9 90.5, 264.2 89.3 M256.1 97.5 C255.1 93.5, 257.5 88.7, 263.9 89.9 M262 90 C262 90, 262 90, 262 90 M262 90 C262 90, 262 90, 262 90"/><text class="sk-t" x="290" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f1" d="M342 90L398 90Q406 90 406 98L406 132Q406 140 398 140L342 140Q334 140 334 132L334 98Q334 90 342 90Z"/><path class="sk-l1" d="M343.6 88.5 C353.7 90.7, 366.4 90.9, 397.2 90.3 M343 91 C356.1 90.5, 369.4 90.2, 397.6 90.3 M398 90 C404.5 91, 406.8 92.8, 408 100 M399.7 89.7 C401.4 91.3, 404.6 91.4, 408.5 97.1 M407.2 97.8 C406.3 106.8, 405.4 115.1, 407.9 133.9 M407 98.8 C406.3 107.6, 406.1 117.4, 405.3 131.2 M406 132 C403.9 139.3, 405 139.8, 397.2 140.9 M406.7 133 C404.3 137.4, 404.5 142.4, 399.4 140 M396.4 138.6 C381.3 142.4, 370.3 141.6, 344.2 138.8 M398.9 141 C375.8 141, 355.1 140, 341.3 140.3 M342 140 C336 138.5, 335.9 139.1, 332 132.9 M343.7 138.6 C338.9 138.9, 331.7 137.6, 331.8 133.8 M333.9 134 C333 118.9, 333 106.8, 336 96.9 M334.2 131.2 C333.5 125.6, 333.6 117.5, 334.8 97.7 M334 98 C332 92.2, 336.9 91.2, 341.5 91.2 M332.1 96.8 C334.9 92.3, 335.8 91.3, 342.3 87.7 M342 90 C342 90, 342 90, 342 90 M342 90 C342 90, 342 90, 342 90"/><text class="sk-t" x="370" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><path class="sk-f0" d="M422 90L478 90Q486 90 486 98L486 132Q486 140 478 140L422 140Q414 140 414 132L414 98Q414 90 422 90Z"/><path class="sk-l0" d="M422.3 91.7 C431.2 90.4, 443.6 91.8, 478.5 88.6 M421.1 90.2 C436.6 90.7, 450.7 89.8, 478 90 M478 90 C482.8 90.5, 487.1 91.8, 484 96.8 M478.8 89.4 C482.8 88, 488 92.4, 483.9 96.3 M487.5 98.4 C484.3 109.9, 484 124.2, 486.3 133.9 M485.8 99 C486.5 105.9, 486.5 113.9, 486.2 132.4 M486 132 C485.9 137.7, 484.5 142, 477.3 138.4 M486.6 130.9 C486.6 139, 481.6 141.4, 476.5 139.3 M479.2 139.5 C463.6 140.9, 448.4 139.2, 424.2 139.3 M478.3 140.9 C465.3 139.6, 453.1 140, 422.6 140.4 M422 140 C416.6 140.9, 415.9 137.4, 415.2 132.4 M420.5 138.6 C414.3 138.1, 412.6 137.4, 413.2 131.5 M412.9 130.8 C415.3 118.4, 412.1 106.8, 411.9 97.4 M414.9 131.9 C413.1 122.2, 414.3 109.9, 414.4 98.5 M414 98 C412.4 92.7, 417.9 91.9, 423.3 88.7 M412.6 96 C414.8 91.1, 419.1 88.9, 420.7 90.4 M422 90 C422 90, 422 90, 422 90 M422 90 C422 90, 422 90, 422 90"/><text class="sk-t" x="450" y="121.6" font-size="19.5" text-anchor="middle">7 s</text><text class="sk-t sk-cq" x="14" y="172" font-size="20" text-anchor="start">6 round trips</text><text class="sk-t sk-cbad sk-b" x="586" y="172" font-size="22" text-anchor="end">42 seconds</text><path class="sk-l0 sk-dash" d="M13.6 200.2 C128.4 197.7, 243.2 198.7, 586.7 200.5 M13.8 199.8 C172.6 201.4, 331.2 200.8, 586.2 199.9"/><text class="sk-t" x="14" y="244" font-size="20" text-anchor="start">six calls in one turn</text><path class="sk-f3" d="M22 258L132 258Q140 258 140 266L140 300Q140 308 132 308L22 308Q14 308 14 300L14 266Q14 258 22 258Z"/><path class="sk-l3 sk-hatch" d="M16.9 261.1 C16.9 261.1, 16.9 261.1, 16.9 261.1 M16.9 261.1 C16.9 261.1, 16.9 261.1, 16.9 261.1 M16 275.7 C22.8 268.4, 25.9 265.4, 29.5 259.1 M16.7 273.9 C20.4 269.9, 24.6 266.3, 28.1 260.6 M16.1 289.8 C26 279.9, 34.5 270.2, 40.2 260.1 M16.3 289 C24.6 279.7, 35.3 269.3, 40 261.8 M15.3 303.2 C23.1 293, 35 282, 52.4 259.6 M16.3 302.4 C31.2 286.8, 44.3 271.4, 51.9 261.1 M24.9 304.8 C34.2 294.2, 43.7 283.4, 65.1 262.7 M27.2 304.3 C40.3 291.7, 53.3 276.2, 65 262 M37.6 304.3 C52.6 292.6, 63 279.4, 74.6 262.2 M38.1 305.9 C48.3 293.1, 58.9 282.5, 75.7 261.5 M48.9 306.2 C58 296, 65.4 284.4, 89.4 260.5 M51.5 305.1 C61.1 292.6, 71.4 281.2, 88.1 260.7 M61.2 303.2 C69.1 295.4, 80.8 285.3, 100 262.9 M62.2 304 C74.2 292, 84.9 278.9, 100.3 261.7 M74.2 306.2 C84.9 293.3, 91.8 281.7, 110.7 261 M74.3 305 C86.5 291.8, 98 277.8, 113.4 261.2 M84.4 307.4 C102.5 289.1, 114.9 271.3, 123.5 259.6 M86.2 304.4 C95.6 294.7, 103.9 283.8, 125.2 260 M96.3 306.2 C108.1 296.1, 116.9 282.8, 135.2 260.2 M98 304 C108.3 295.3, 117.1 284.5, 135.8 262.3 M109.3 303 C118 295.9, 129 284.5, 135.4 274.8 M109.8 305.1 C119.7 292.3, 131.5 280.4, 138.3 272.4 M123.3 304.6 C126.8 298.7, 130.7 297.4, 138.6 288.3 M121.5 305.2 C126.6 299.7, 131.4 294.1, 137.6 286.4 M133.9 306 C135.1 304.5, 135.8 303.2, 137.3 301.3 M133.6 305.2 C134.3 304.3, 135.5 303.6, 137.4 300.8"/><path class="sk-l3" d="M22.9 256.3 C43.1 261, 65.6 257.2, 132.1 260.1 M22.3 258 C57.9 257.5, 91.7 256.9, 131.2 257.2 M132 258 C136.1 257, 141.9 261.2, 139.2 264 M130.3 256.7 C136 256.1, 141.8 258.5, 139.2 267.1 M138 268.2 C140.9 278, 138.4 288.1, 139.8 301.8 M140.6 265.3 C140.7 275.6, 141.3 285, 140.5 299.7 M140 300 C141.5 305.2, 137.2 307.7, 131.7 307.7 M140.2 301.4 C137.6 306.8, 137.1 306.6, 132.1 310.2 M133 310.1 C92.1 305.4, 54 305.4, 24.1 308.8 M132.7 308.9 C96.9 308.3, 61.6 308.3, 21.9 308.8 M22 308 C18.2 307.5, 15.8 304.9, 16.1 298.9 M24 306.9 C15.6 308.8, 15.4 304.8, 12.4 302.5 M14.3 298 C14.3 293.6, 14.7 283.8, 13.1 266.9 M14.8 299.5 C14.9 291.4, 14.7 282.3, 13.1 266.9 M14 266 C13.6 262.4, 16.6 257.7, 24.1 258 M13.8 266.3 C14.4 260.6, 19.1 259.8, 21 256.7 M22 258 C22 258, 22 258, 22 258 M22 258 C22 258, 22 258, 22 258"/><text class="sk-t" x="77" y="289.6" font-size="19.5" text-anchor="middle">12 s</text><text class="sk-t sk-cq" x="14" y="340" font-size="20" text-anchor="start">1 round trip</text><text class="sk-t sk-c3 sk-b" x="586" y="340" font-size="22" text-anchor="end">12 seconds</text><text class="sk-t sk-cq" x="300" y="382" font-size="19.5" text-anchor="middle">the same six calls written, far less waiting</text></svg><figcaption>In short: the six file reads of the example. One call in each turn costs six round trips and 42 seconds; six calls in one turn cost one round trip and 12 seconds.</figcaption></figure>

Notice what did **not** change: in our example the model writes six calls in both cases. The model card makes a related claim about length. The new model "keeps total output length comparable while using parallel tool calling to substantially reduce tool-call round trips and wait time". So the clock time falls while the output stays about the same. The bill is a separate question: it also depends on the input, which each round trip sends again.

Parallel calls only help when the calls do not depend on each other. Six file reads are independent. "Read the file, then edit the line you found" is not, because the second call needs the result of the first.

### What DeepSeek measured

The card compares the December model with the October one. DeepSeek ran the coding tests of the December model in a third-party coding harness.

| Benchmark | V4.1-Flash-1017 | V4.1-Flash-1214 | Best other model in the card's table |
|---|---|---|---|
| Terminal-Bench 4.1 | 39.2 | 61.1 | 68.2 (Kimi K3.1 Pro) |
| Terminal-Bench Science 0.1 | 11.3 | 46.5 | 67.1 (GPT 6.2 Sol) |
| SWE-sweep | 4.9 | 13.1 | 11.6 (GPT 6.2 Sol) |
| OSWorld V2.1 (offline subset) | 74.9 | 83.3 | 87.2 (Opus 5.5) |
| THU-ResearchMath | 42.7 | 65.7 | 86.2 (GPT 6.2 Sol) |

Two notes from the card belong with this table. The three OSWorld scores above are on "the official offline subset (82 tasks without internet access)". Two other models in that row have scores from their own reports, so that row is not one clean test. And THU-ResearchMath is "a private benchmark from Tsinghua University comprising 65 research-level mathematics problems", so nobody outside can repeat it.

DeepSeek states the limit itself. The card says the model is "on par with open-source models several times its size, though it still trails leading proprietary models". The table agrees: the December model leads one row of five.

### Computer use

The second new ability is in the name of a new guide in the API documents.

> [!DEFINITION] Computer use
> **Computer use** means the model works in desktop programs the way a person does. It gets a picture of the window and decides where to click or what to type. A helper program on the computer carries out that action. Then it gets a new picture.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A loop of four steps. One: the helper takes a picture of the app window. Two: the model decides the next action. Three: the helper clicks or types. Four: the app changes, and the loop starts again."><path class="sk-f1" d="M202 14L398 14Q410 14 410 26L410 72Q410 84 398 84L202 84Q190 84 190 72L190 26Q190 14 202 14Z"/><path class="sk-l1" d="M199.8 12.6 C243.1 15.7, 280.5 15.4, 396.3 12.6 M201.4 13.8 C269.5 16.2, 339.7 16.2, 397.9 13.2 M398 14 C405.1 12.6, 409.7 17.7, 410.5 27.7 M398.7 14.6 C408.4 13.5, 410.5 17.7, 410.7 28.2 M410 27.9 C410.7 42.1, 411.3 54.6, 409.6 74 M409.3 26.1 C408.9 38.8, 410.2 49.9, 410.4 72.9 M410 72 C408.6 79.7, 405.1 83.9, 396.7 86.2 M411.3 72.6 C408.9 78.7, 403.5 85, 395.7 81.7 M398.2 83.5 C327.5 86.3, 253.3 84.6, 204.2 85.3 M397 85 C351 83.2, 302.7 83.6, 203 83.8 M202 84 C195.6 85.8, 192 79.5, 188.3 70.6 M203.5 82.3 C194.5 86.1, 189 81.1, 192.3 73.2 M189.6 73.7 C192.1 55, 191.7 43.4, 190.4 27.3 M189.5 70.9 C189.3 54.2, 189.8 38.2, 190.3 26.6 M190 26 C190.7 19.7, 194.5 12.4, 203.3 12 M190.8 27.6 C191.5 17.3, 194.8 14.8, 203.6 15.7 M202 14 C202 14, 202 14, 202 14 M202 14 C202 14, 202 14, 202 14"/><text class="sk-t sk-b" x="300" y="43" font-size="20" text-anchor="middle">1 picture of</text><text class="sk-t sk-b" x="300" y="68.6" font-size="20" text-anchor="middle">the window</text><path class="sk-f2" d="M392 160L574 160Q586 160 586 172L586 218Q586 230 574 230L392 230Q380 230 380 218L380 172Q380 160 392 160Z"/><path class="sk-l2" d="M392.9 161.9 C427.8 157.7, 466.5 158.7, 573.6 161.3 M391.8 159 C460.1 158.4, 526.6 160, 574.4 158.9 M574 160 C583.8 158.1, 586 162.7, 586.9 170.5 M573.8 160.4 C580.8 161.2, 584.8 164.7, 587.1 173.4 M586.3 170.1 C584.6 183.5, 586 194.5, 584 220 M586.3 172.3 C586.1 182.6, 585.4 191.3, 585 217.9 M586 218 C586.7 224, 580.6 232.1, 572.8 229.7 M587.1 216.5 C587.3 226.3, 581.7 230.1, 573.9 232 M572.6 230.4 C503.5 229.2, 431.7 231, 394.2 231.7 M574.6 231 C524.3 230.3, 472.3 229.8, 392 229.9 M392 230 C386.1 229.9, 382 223.9, 381.5 216.1 M390.3 228.4 C384.9 231.3, 379.9 226.9, 378.6 216.8 M378.6 216.5 C379.9 205.3, 380.7 190.3, 380.8 173.8 M380.2 217.5 C379.9 204.7, 379.2 192.4, 379.9 171.2 M380 172 C381.1 161.8, 385.6 159.1, 390.6 159.9 M381.2 172.9 C381.4 162.1, 383.1 158.4, 392 159.5 M392 160 C392 160, 392 160, 392 160 M392 160 C392 160, 392 160, 392 160"/><text class="sk-t sk-b" x="483" y="189" font-size="20" text-anchor="middle">2 the model</text><text class="sk-t sk-b" x="483" y="214.6" font-size="20" text-anchor="middle">decides</text><path class="sk-f4" d="M202 306L398 306Q410 306 410 318L410 364Q410 376 398 376L202 376Q190 376 190 364L190 318Q190 306 202 306Z"/><path class="sk-l4" d="M201.7 306.7 C242.4 304.8, 279.3 306.9, 398.9 305.5 M202.2 306.4 C278.8 305.6, 356.6 306.5, 398.9 306.9 M398 306 C406.1 308, 410.3 312.1, 411.3 317.7 M397 306.1 C406.2 303.9, 412.1 311.7, 411.6 318.7 M410.6 316.7 C411 334.2, 408.7 352.8, 410.8 366 M409 318.5 C410.2 335.5, 409.6 353.3, 409.9 362.9 M410 364 C408.3 372.8, 404.2 375.8, 396.9 377.6 M411 364.8 C408.6 373.9, 407.9 375.2, 400.1 377.3 M399.5 377.3 C355.8 377.1, 314.7 378, 204.2 373.8 M398 377 C337.8 375.1, 276.7 375.9, 201.1 376.1 M202 376 C192.3 374, 192 372.6, 190.4 366 M201.4 374.4 C195.4 376.5, 190.8 372.7, 190.1 365.5 M191.9 363.7 C187.8 351.3, 189.8 341.7, 191.2 315.9 M190.9 364.2 C190.5 346, 190.8 328.2, 189.5 318.1 M190 318 C191.5 308.4, 192.2 305.8, 202.4 307.8 M191.7 318.2 C191.2 312, 196.5 307.1, 200.4 308.2 M202 306 C202 306, 202 306, 202 306 M202 306 C202 306, 202 306, 202 306"/><text class="sk-t sk-b" x="300" y="335" font-size="20" text-anchor="middle">3 the helper</text><text class="sk-t sk-b" x="300" y="360.6" font-size="20" text-anchor="middle">clicks or types</text><path class="sk-f0" d="M26 160L208 160Q220 160 220 172L220 218Q220 230 208 230L26 230Q14 230 14 218L14 172Q14 160 26 160Z"/><path class="sk-l0" d="M24.4 159.6 C61.1 164.1, 99.3 163.1, 205.9 162.1 M26.6 159.6 C64.2 160.7, 103.6 161, 207.1 160.6 M208 160 C214.4 161.5, 220.6 165.1, 221.7 172.8 M206.1 159.9 C217.7 159.6, 220.4 161.7, 222 171.9 M220.9 171.2 C217.8 183.6, 220.5 200.6, 219.1 220 M220 172.6 C219.2 187.2, 221 202.7, 220.7 218.2 M220 218 C220.3 225.2, 218.1 232, 207 229 M220.9 216.7 C220.9 224.5, 215 228.2, 207.2 230.7 M207.9 232.1 C163.7 227.9, 122.8 228, 28.2 228.3 M207.3 231 C146.1 230.1, 82.3 230, 26.3 230.2 M26 230 C16.8 230.4, 15.9 225, 13.2 219.5 M26.6 228.5 C19.8 229.7, 15.8 226.5, 15.5 217.2 M14.9 218.8 C15.2 209.6, 14 196.7, 15.6 170.4 M13.4 218.8 C15.1 204.5, 14.3 190.3, 13 173 M14 172 C16 163, 17.2 160.5, 28.2 159.3 M16.1 171.5 C15.1 164.8, 18.8 158.7, 27.9 159.9 M26 160 C26 160, 26 160, 26 160 M26 160 C26 160, 26 160, 26 160"/><text class="sk-t sk-b" x="117" y="189" font-size="20" text-anchor="middle">4 the app</text><text class="sk-t sk-b" x="117" y="214.6" font-size="20" text-anchor="middle">changes</text><path class="sk-l0 sk-thick" d="M414.2 56.7 C422.2 63.1, 450.3 78.8, 461.3 95.2 C472.3 111.5, 477.2 145.1, 480.4 154.9 M413.2 56.2 C421.6 62.7, 451.9 77.4, 463 93.6 C474.2 109.9, 477 143.4, 480 153.5"/><path class="sk-l0" d="M480.1 154.6 C477.9 151.8, 476.9 150.1, 473 142.7 M479.7 154.1 C478.2 151.5, 476.3 148.4, 472.8 143.2"/><path class="sk-l0" d="M479.7 154.2 C481.2 151.3, 482.8 150, 486.8 143 M479.8 153.8 C481.7 151.1, 483.2 147.3, 486.3 142.5"/><path class="sk-l0 sk-thick" d="M479.8 235.1 C477 245.1, 472.8 279.4, 461.7 295.8 C450.6 312.1, 421 326.9, 413.2 333.1 M478.6 236.6 C475.7 246.5, 471.4 278.3, 460.8 294.5 C450.2 310.7, 423.1 327.1, 415 333.7"/><path class="sk-l0" d="M414.3 333.4 C415.2 332.5, 416.8 329, 421.3 324 M414.1 334 C416.5 330.6, 418.4 327, 421 323"/><path class="sk-l0" d="M413.9 334.6 C416.9 334.5, 419.6 333.9, 427.4 335.5 M414.2 333.7 C418.4 334.5, 423 335.3, 426.8 335"/><path class="sk-l0 sk-thick" d="M185.5 333.3 C177.5 326.8, 148.7 310.9, 137.4 294.6 C126.1 278.3, 121.2 245.2, 117.9 235.3 M186.9 335 C178.9 328.6, 148.4 311.9, 136.8 295.4 C125.1 278.9, 120.5 245.9, 117.3 235.9"/><path class="sk-l0" d="M118.6 235.7 C119.6 237.7, 120.9 239.8, 125.3 247.1 M117.7 235.9 C121.3 239.9, 124 243.9, 125.6 246.9"/><path class="sk-l0" d="M118.1 235.3 C117.6 237.6, 116.2 240.3, 112.4 247.3 M117.9 235.6 C116.9 238.2, 115.4 241, 112.4 247.7"/><path class="sk-l0 sk-thick" d="M117.1 153.6 C120.6 143.6, 126.2 110.9, 137.8 94.6 C149.4 78.2, 178.6 62, 186.6 55.4 M118.4 152.6 C121.8 142.7, 126.1 111.7, 137.4 95.6 C148.7 79.6, 178.2 62.9, 186.3 56.2"/><path class="sk-l0" d="M185.2 56.1 C185.1 58.3, 183.2 60.2, 178.3 66.8 M186.1 55.8 C183.8 58.2, 182.2 60.9, 178.5 66.6"/><path class="sk-l0" d="M186.3 55.7 C183 55.5, 181.5 55.3, 173.3 53.9 M186.3 56.3 C182.8 56, 179.4 55.3, 173.2 54.3"/><text class="sk-t sk-cq" x="300" y="186" font-size="19.5" text-anchor="middle">only in apps</text><text class="sk-t sk-cq" x="300" y="212" font-size="19.5" text-anchor="middle">you approve</text></svg><figcaption>In short: computer use is a loop of four steps. The model only decides; a program on your computer does the clicking, and by default only in the apps you approve.</figcaption></figure>

The guide is exact about which model this needs: "DeepSeek-V4.1-Flash-1214 and later models support Computer Use." It says the older models "were not specifically trained for computer use tasks and are not recommended".

It is also exact about the limits of DeepSeek's own client. That client needs macOS 14 or later, or Windows 11 on x64; the Windows Subsystem for Linux is not supported. By default, the agent can only control the apps that the user approves. A setting for unattended runs can approve all of them. On Windows, a locked screen or an administrator prompt can stop it.

Other clients have their own rules. The guide tells users to check first that an app's terms allow automation.

### Two kinds of chip

The change log entry for 14 December opens with one sentence about hardware: "DeepSeek V4.1 Flash was jointly trained on NVIDIA and Ascend 950DT GPUs". The Ascend 950DT is an accelerator chip from Huawei.

That sentence is all DeepSeek says. It names V4.1 Flash in general, and does not say which of the three versions it means. It gives no split between the two kinds of chip, no chip count, and no word on which stage of training ran where. News sites repeated the sentence the next day; we found none that added a source of its own. The [next page](deepseek-late-2026-kernels-chips-and-sandboxes.md#the-ports-to-huawei-ascend) shows the part that can be checked: the Ascend code that DeepSeek released.

### Two internal benchmarks about its own training

The release note ends with an unusual section, "Building towards recursive self-improvement". It says the model got better at "key capabilities needed for its own training, including kernel development and framework design". DeepSeek built two private tests to measure this. The numbers below are first-attempt pass rates, read from the chart in the note.

| Internal benchmark | V4-Pro | V4.1-Flash-1017 | V4.1-Flash-1214 |
|---|---|---|---|
| Internal-RSI-Infra-Bench | 28.8% | 41.5% | 48.1% |
| Internal-Ascend-Kernel-Bench | 6.7% | 50.0% | 65.3% |

For the kernel test the chart also shows how fast the written kernels run. Against the October model's kernels, those of the December model are 3.57 times faster as a geometric mean. Those of V4-Pro are slower, at 0.73 times.

Read this with care. Both tests are private: there is no task list, no grader and no way to repeat them. They show that DeepSeek uses its own model to write code for Huawei chips, and that it measures this. They do not show a model that improves itself without people.

That is the main story, complete: one new generation, two retrained updates, and a cheaper and wider API. The newest model calls tools in parallel and operates a desktop. The rest of this page is reference.

## Go deeper: DeepSeek Harness and the super-agent prototype

DeepSeek Harness (`dsh`) is DeepSeek's own agent harness, open under the MIT license since August 2026. Its README says it is "in developer preview" and warns, in capital letters, that there will be breaking changes. The 50 pre-releases of the period carry it from version 0.1.2-alpha.4 to 0.4.1-alpha.1.

Three of those versions matter for the models above. Version 0.1.6-alpha.1, on 15 September, added experimental computer use, three months before a model was trained for it. The October note asks users to "upgrade to DeepSeek Harness v0.2.1-rc.1 or later" for the October model. And the Computer Use guide says "Starting with DSH 0.3.0-rc.3, Computer Use is on by default." Since 0.4.1-alpha.1, on 29 December, the Minimal mode leaves it out by default.

On 31 October DeepSeek added a second repository, **dsh-superagent-prototype**. Its first line sets the terms: "Research prototype for reference only, not an official DeepSeek product." It is a coding agent for one GitHub repository. It listens to GitHub, and to the chat tool Feishu if you want. When an allowed person asks it for work, it works in its own session. It answers where it was asked, for example with a pull request.

The most interesting part is a design rule, written in the repository's first document: "Take as little human attention as possible, and give as much value as possible." From it follow concrete habits. The agent acts only when asked, or when a rule the team wrote allows it. It stays quiet while it works. It asks one question at a time.

The README cites an article, "Exploring Super-agent Design: Towards a More Autonomous Agent System". It also says the code "is not identical to our internal version" or to the design in that article. News sites reported timings from the article. We could not find the article's own address, so this page does not repeat those numbers.

## Go deeper: what is open, and what is not

| Item | Weights or code | License | What is missing |
|---|---|---|---|
| V4.1-Flash, -1017, -1214 | weights, a small inference program, the prompt encoder | MIT | training code and data; no Base model |
| deepseek-recipe | Rust and Python source | MIT | the caller supplies inference, tools and the HTTP server |
| DeepInfer | engine source | Apache 2.0 | four service parts; see [its page](deepseek-9-deepinfer.md) |
| DeepSeek Harness | source | MIT | a stable release |
| dsh-superagent-prototype | source | MIT | the internal version |
| chat-demo | source | MIT | needs DeepSeek's API |
| Search, Fetch, OCR, speech, safety | none | | service only |
| The method of the October and December updates | none | | no paper, one phrase in a release note |

The pattern of the whole series holds here too. Weights, kernels and papers are open. The training recipe of the newest models is not. [The page on what is open](deepseek-1-every-model-and-what-is-open.md#what-open-can-mean) explains the four levels of "open".

For someone who serves the model, one file matters. The October card says "This release does not include a Jinja-format chat template." The December release includes one, but "for reference only". In both cases the Python encoder in the `encoding` folder, or deepseek-recipe, decides how a conversation becomes tokens.

## What others published about DeepSeek's models

The period also brought independent papers that study the open weights. We list them by title and date from arXiv. We did not check their results, and none is by DeepSeek.

| Date (2026) | Paper | Topic |
|---|---|---|
| 21 Sep | Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 (arXiv:2609.24698) | guessing several next-token branches at once |
| 26 Oct | Evaluating DeepSeek V4.1 Flash-1017 for loss of control and harmful manipulation risks (arXiv:2610.35671) | an independent safety evaluation |
| 2 Nov | Multi-layer Indexer (arXiv:2611.03768) | letting a layer reuse the selection of the layer before |
| 10 Nov | Can KV Cache Be Reused Across Model Updates? (arXiv:2611.14051) | using an old cache with retrained weights |
| 23 Dec | Linear Indexer (arXiv:2612.38694) | folding 64 scoring heads into one; the next page explains it |
| 29 Dec | REDKNOT-MLA (arXiv:2612.46785) | sharing cached state between several agents |

Four of the six are about the cache or the indexer. That is a direct effect of open weights: other groups can measure where the time goes inside DeepSeek's models and try to remove it.

> [!WARNING] What we could not confirm
> A report from the last days of December says a new DeepSeek model is near, because the Harness published several release candidates in one week. That is a guess by a commentator. DeepSeek has announced nothing. We also could not confirm any date for V4.1-Pro, or how the training of the December model was divided between the two kinds of chip.

> [!TAKEAWAYS]
> - From September to December 2026 DeepSeek released one new generation, V4.1-Flash (10 September), and two retrained updates, -1017 (17 October) and -1214 (14 December). All are MIT.
> - The three models share one `config.json`. So the higher scores do not come from a new shape.
> - Since 10 September `deepseek-flash` costs $0.30 for a million input tokens and $1.20 for a million output tokens at peak. A cache hit costs $0.006. Off-peak is half.
> - DeepSeek announced the end of V4-Pro in the API for 14 September and then kept it, in the change log entry dated 10 September. V4.1-Pro is named once, with no date.
> - The API gained search and fetch (17 October), server-side search, files, links and speech (13 November), and image search (25 December).
> - V4.1-Flash-1214 calls tools in parallel. By DeepSeek's card, the output length stays about the same and the round trips fall.
> - DeepSeek reports Terminal-Bench 4.1 at 61.1 for -1214 against 39.2 for -1017, and says the model "still trails leading proprietary models".
> - The December model is the first that DeepSeek recommends for computer use. DeepSeek's own client for it needs macOS 14 or later, or Windows 11.
> - DeepSeek says V4.1 Flash "was jointly trained on NVIDIA and Ascend 950DT GPUs", with no further detail.
> - The lightning indexer, the small scorer inside DeepSeek Sparse Attention, got a kernel library on 10 September: DeepSelect.

## Next

The [next page](deepseek-late-2026-kernels-chips-and-sandboxes.md#deepselect-the-top-k-kernel-of-the-lightning-indexer) goes under the models. It works through the top-k kernel of the lightning indexer and its bound, and a third-party trick that folds 64 scoring heads into one. Then it covers the ports to Huawei chips and the sandbox system that DeepSeek trains agents in.

## References

1. DeepSeek API Docs. [*Change Log*](https://api-docs.deepseek.com/updates), entries of 10 September, 17 October, 13 November, 14 December and 25 December 2026. Read on 1 January 2027.
2. DeepSeek API Docs. Release notes: [V4.1-Flash](https://api-docs.deepseek.com/news/news260910), [V4.1-Flash-1017](https://api-docs.deepseek.com/news/news261017), [the application APIs](https://api-docs.deepseek.com/news/news261113), [V4.1-Flash-1214](https://api-docs.deepseek.com/news/news261214).
3. DeepSeek API Docs. [*Models & Pricing*](https://api-docs.deepseek.com/quick_start/pricing) and [*Computer Use*](https://api-docs.deepseek.com/guides/computer_use). Read on 1 January 2027.
4. Model cards on Hugging Face: [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
5. DeepSeek-AI (2026). [*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*](https://arxiv.org/abs/2609.19969). arXiv:2609.19969.
6. Repositories: [deepseek-harness](https://github.com/deepseek-ai/deepseek-harness), [dsh-superagent-prototype](https://github.com/deepseek-ai/dsh-superagent-prototype), [chat-demo](https://github.com/deepseek-ai/chat-demo), [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe), [DeepInfer](https://github.com/deepseek-ai/DeepInfer).
7. The lists we read: [deepseek-ai on GitHub](https://github.com/deepseek-ai) and [deepseek-ai on Hugging Face](https://huggingface.co/deepseek-ai).
8. Third-party papers listed above, on arXiv: [2612.38694](https://arxiv.org/abs/2612.38694), [2609.24698](https://arxiv.org/abs/2609.24698), [2610.35671](https://arxiv.org/abs/2610.35671), [2611.03768](https://arxiv.org/abs/2611.03768), [2611.14051](https://arxiv.org/abs/2611.14051), [2612.46785](https://arxiv.org/abs/2612.46785).


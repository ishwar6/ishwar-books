---
title: "DeepSeek in Late 2026: Every Release from September to December"
description: "A dated list of what DeepSeek shipped in the last four months of 2026: three V4.1-Flash models, new APIs, price changes, and what is open."
date: 2027-01-01
tags: [deepseek, releases, agents, tool-calls, computer-use, api, pricing]
series: "DeepSeek, From the Ground Up"
series_part: 11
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

{{SK:d11_time|In short: four months, four dated steps. The model generation came in September; the two later models are the same network, trained again.}}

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

V4.1-Flash is the one new generation of the period. The series already explains it: the [page on V4.1-Flash](deepseek-6-v4-and-v4-1.md#v41-flash-890-bytes-per-token) covers its global cache of 890 bytes for each token. Here we keep to what the release changed for a user.

DeepSeek's release note gives three facts about the model. It is a "552B-parameter MoE". The model card calls these the backbone parameters, and lists 196B more in Engram, its lookup memory. It uses "just 8B active parameters for input, 16B for output". And against the generation before it, its key-value cache needs "1/4 the HBM" and "1/8 the SSD storage".

The cache is why the price fell. An agent sends the same long context again at every step, so most of its input tokens can be cache hits. The note says so directly: "Cache-hit charges often account for a large share of agent costs."

### The new prices

The prices below took effect at 04:00 UTC on 10 September 2026. They were still on the pricing page on 1 January 2027. All are for one million tokens of `deepseek-flash`.

| | Input, cache hit | Input, cache miss | Output |
|---|---|---|---|
| Off-peak | $0.003 | $0.15 | $0.60 |
| Peak hours | $0.006 | $0.30 | $1.20 |

Peak hours are 01:00 to 04:00 and 06:00 to 10:00 UTC on weekdays, except Chinese public holidays. All other hours are off-peak, at half the price.

A small example shows what the cache-hit price means. Take an agent that works for 100 steps on a context of 200,000 tokens. It sends that context 100 times, which is 20 million input tokens. The bill is tokens times price ([the full formula](deepseek-1-every-model-and-what-is-open.md#how-a-bill-is-counted)). If every token were a cache miss at peak price, the input would cost 20 times $0.30, which is $6.00. If every token is a cache hit, it costs 20 times $0.006, which is $0.12.

Both are limits. Assume the cache holds nothing of this context when the task starts. Then the first request is a miss. With one miss and 99 hits, the input costs 0.2 × $0.30 + 19.8 × $0.006 = $0.1788, before any new tokens.

The hit price is one fiftieth of the miss price. But a hit is not guaranteed. The API documents say that the start of the request must match a stored piece exactly, and that the cache works on a "best-effort" basis. Change an early line of the prompt, and the text after it is a miss.

For the prices before September, see [the price history](deepseek-1-every-model-and-what-is-open.md#prices-over-time).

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

{{SK:d11_calls|In short: the six file reads of the example. One call in each turn costs six round trips and 42 seconds; six calls in one turn cost one round trip and 12 seconds.}}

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

{{SK:d11_loop|In short: computer use is a loop of four steps. The model only decides; a program on your computer does the clicking, and by default only in the apps you approve.}}

The guide is exact about which model this needs: "DeepSeek-V4.1-Flash-1214 and later models support Computer Use." It says the older models "were not specifically trained for computer use tasks and are not recommended".

It is also exact about the limits of DeepSeek's own client. That client needs macOS 14 or later, or Windows 11 on x64; the Windows Subsystem for Linux is not supported. By default, the agent can only control the apps that the user approves. A setting for unattended runs can approve all of them. On Windows, a locked screen or an administrator prompt can stop it.

Other clients have their own rules. The guide tells users to check first that an app's terms allow automation.

### Two kinds of chip

The change log entry for 14 December opens with one sentence about hardware: "DeepSeek V4.1 Flash was jointly trained on NVIDIA and Ascend 950DT GPUs". The Ascend 950DT is an accelerator chip from Huawei.

That sentence is all DeepSeek says. It names V4.1 Flash in general, and does not say which of the three versions it means. It gives no split between the two kinds of chip, no chip count, and no word on which stage of training ran where. News sites repeated the sentence the next day; we found none that added a source of its own. The [next page](#the-ports-to-huawei-ascend) shows the part that can be checked: the Ascend code that DeepSeek released.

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

The [next page](#deepselect-the-top-k-kernel-of-the-lightning-indexer) goes under the models. It works through the top-k kernel of the lightning indexer and its bound, and a third-party trick that folds 64 scoring heads into one. Then it covers the ports to Huawei chips and the sandbox system that DeepSeek trains agents in.

## References

1. DeepSeek API Docs. [*Change Log*](https://api-docs.deepseek.com/updates), entries of 10 September, 17 October, 13 November, 14 December and 25 December 2026. Read on 1 January 2027.
2. DeepSeek API Docs. Release notes: [V4.1-Flash](https://api-docs.deepseek.com/news/news260910), [V4.1-Flash-1017](https://api-docs.deepseek.com/news/news261017), [the application APIs](https://api-docs.deepseek.com/news/news261113), [V4.1-Flash-1214](https://api-docs.deepseek.com/news/news261214).
3. DeepSeek API Docs. [*Models & Pricing*](https://api-docs.deepseek.com/quick_start/pricing) and [*Computer Use*](https://api-docs.deepseek.com/guides/computer_use). Read on 1 January 2027.
4. Model cards on Hugging Face: [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214).
5. DeepSeek-AI (2026). [*DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression*](https://arxiv.org/abs/2609.19969). arXiv:2609.19969.
6. Repositories: [deepseek-harness](https://github.com/deepseek-ai/deepseek-harness), [dsh-superagent-prototype](https://github.com/deepseek-ai/dsh-superagent-prototype), [chat-demo](https://github.com/deepseek-ai/chat-demo), [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe), [DeepInfer](https://github.com/deepseek-ai/DeepInfer).
7. The lists we read: [deepseek-ai on GitHub](https://github.com/deepseek-ai) and [deepseek-ai on Hugging Face](https://huggingface.co/deepseek-ai).
8. Third-party papers listed above, on arXiv: [2612.38694](https://arxiv.org/abs/2612.38694), [2609.24698](https://arxiv.org/abs/2609.24698), [2610.35671](https://arxiv.org/abs/2610.35671), [2611.03768](https://arxiv.org/abs/2611.03768), [2611.14051](https://arxiv.org/abs/2611.14051), [2612.46785](https://arxiv.org/abs/2612.46785).

<!--PAGE
slug: deepseek-late-2026-kernels-chips-and-sandboxes
title: "Under the Late-2026 Models: The Top-k Kernel, Huawei Chips and Training Sandboxes"
description: "DeepSelect and its bound worked by hand, a trick that folds 64 indexer heads into one, DeepSeek's ports to Huawei Ascend, and the DSec sandbox system."
-->

The [page before this one](#every-release-by-date) lists what DeepSeek released from September to December 2026. Three of those releases have a mechanism worth opening: a top-k kernel, the ports to a second kind of chip, and a system that runs millions of sandboxes each day.

A number to start with. A sparse attention layer must pick the best entries, 512 of them in V4-Flash, out of a very long list of scores. DeepSeek's new method for that job reads each score once. In our copy of it, with one million random scores, the small top-k calls after that handled only 10,815 entries. That is 1.08% of the input size.

## DeepSelect: the top-k kernel of the lightning indexer

DeepSeek Sparse Attention has two steps. A small scorer, the lightning indexer, gives every earlier entry a score. Then the model keeps the $$k$$ entries with the highest scores and reads only those, plus, in V4, a short window of recent tokens. The [page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md#part-1-the-lightning-indexer) builds both steps from zero.

The second step has a name of its own.

> [!DEFINITION] Top-k selection
> **Top-k selection** takes a list of $$N$$ numbers and returns the $$k$$ largest, with their positions. It does not need to sort the whole list. It only needs the right set of $$k$$.

That sounds like a small job. It is not, at this size. V3.2 keeps $$k = 2{,}048$$ single tokens. V4-Flash keeps $$k = 512$$ entries and V4-Pro 1,024, where one entry stands for four tokens, so a million tokens give about 250,000 scores. The choice is made again for every new token, in every layer that runs an indexer. In V4.1 fewer layers do: some reuse the choice of a layer before them, and the later indexers search a short list of 16,384 candidates. The scoring is matrix arithmetic, which graphics chips do very well. The selection is comparing and moving numbers, which they do less well. So the selection can become the slow step.

DeepSelect is DeepSeek's answer, released on 10 September 2026 under the MIT license. Its README says it is "the TopK kernel used in DeepSeek Sparse Attention" for V3.2, V4 and V4.1, and for the sampler, and that it "achieves 2 ~ 20x speedup compared to vanilla `torch.topk`".

### The idea: a bar that only rises

Think of a hiring manager with 1,000 applications and two open jobs. A slow way is to rank all 1,000. A faster way: read the first few, and note the score of the second-best so far. That score is the bar. From then on, throw away at once every application below the bar. Each time a better one arrives, the bar rises, and fewer of the later ones pass.

DeepSelect does this with three steps, which its design note calls scan, filter and compact.

1. **Scan.** Read the input one block of $$B$$ numbers at a time.
2. **Filter.** Keep a number only if it is above the current bar, the threshold $$T$$. Put it in a small buffer of candidates.
3. **Compact.** When the buffer holds $$k + B_2$$ numbers or more, run a small top-k on the buffer alone. Keep its best $$k$$. Set $$T$$ to the smallest of them.

Assume finite scores and $$k \le N$$. At the start $$T$$ is minus infinity, so the first block passes whole. Right after each compaction, $$T$$ is the $$k$$-th largest value seen so far. Until the next one it stays where it is, so it can be a little too low, but never too high. It can only rise.

### A worked example

Take 12 scores, and ask for the best $$k = 2$$. Use blocks of $$B = 4$$ and compact when the buffer holds $$k + B_2 = 4$$ numbers, so $$B_2 = 2$$.

```text
block 0:  5  1  9  3        block 1:  2  8  4  7        block 2:  6  0  10  2
```

**Block 0.** The bar is minus infinity, so all four numbers pass. The buffer holds 4, which triggers a compaction. Of 5, 1, 9, 3 the best two are 9 and 5. The bar rises to 5.

**Block 1.** Only 8 and 7 are above 5. The buffer is now 9, 5, 8, 7: four numbers, so compact again. The best two are 9 and 8. The bar rises to 8.

**Block 2.** Only 10 is above 8. The buffer is 9, 8, 10. The input is finished, so one last small top-k returns 10 and 9.

The answer is right: 10 and 9 are the two largest of the twelve. Now count the work. Every number was read once: 12 reads. The numbers that entered the buffer were 4 + 2 + 1 = 7. The three small top-k calls received 4 + 4 + 3 = 11 numbers in total. We call that last count $$W$$, as the design note does.

{{SK:d11_scan|In short: the worked example. The bar starts at minus infinity, rises to 5 and then to 8, so fewer numbers pass from each block: four, then two, then one.}}

### Why the blocks come in a random order

Suppose the scores came sorted from smallest to largest. Then every new number beats the bar, every number enters the buffer, and the filter saves nothing.

The design note answers this with one move: read the **blocks** in a random order. Inside a block the memory is still read in one piece, which is fast. If the order is drawn fresh, no fixed input is bad on average. A single unlucky order is still possible.

The released kernel is a little different. Its code mixes the blocks with a fixed formula, the same at every run, and reads the last part of the input in order. So the proof below is about the method in the note, not about every input to the kernel.

We checked this with our own copy of the algorithm (below). On 250,000 sorted scores, read in file order, the small top-k calls received 374,416 numbers. With a random block order, they received 10,000 on average over 20 orders, and 18,064 in the worst of the 20.

### The bound, read slowly

The design note proves how much work the small top-k calls can expect. In words: the expected work grows with the size of the buffer and with the **logarithm** of the input length, not with the input length itself.

$$
\begin{gathered}
\mathbb{E}[W] \le \left(1 + \frac{k}{B_2}\right) L \, H_m \\
m = \left\lceil \frac{N}{B} \right\rceil, \quad L = k + B + B_2 \\
H_m = \sum_{i=1}^{m} \frac{1}{i}
\end{gathered}
$$

Read it from left to right.

- $$\mathbb{E}[W]$$ is the average, over the random block orders, of $$W$$: the count of numbers that all the small top-k calls receive.
- $$N$$ is the length of the input and $$B$$ the block size, so $$m$$ is the number of blocks. The brackets round up.
- $$L = k + B + B_2$$ is a limit on the size of the buffer: the $$k$$ kept, plus the trigger $$B_2$$, plus one more block.
- $$H_m$$ is the **harmonic number**: 1 + 1/2 + 1/3 and so on, down to $$1/m$$. It grows very slowly. For large $$m$$ it is close to $$\ln m + 0.577$$.
- The factor $$1 + k/B_2$$ pays for the $$k$$ survivors that each compaction carries into the next one.

### Where the bound comes from

The proof is the design note's, in smaller steps. Every average is over the random order of the blocks; the scores themselves are fixed.

**Step 1: who can enter the buffer.** Take a number $$x$$ that enters while the $$i$$-th block is read. It is above the bar. Every number that was read earlier and is no longer in the buffer is at or below the bar, so it is smaller than $$x$$. Numbers as large as $$x$$ can therefore sit in two places only: the buffer, with fewer than $$k + B_2$$ numbers, and this block, with at most $$B$$. That is fewer than $$L$$ in total. So $$x$$ is among the top $$L$$ of the $$i$$ blocks read so far.

**Step 2: how many enter from one block.** Look at those $$i$$ blocks as a set. Their top $$L$$ numbers are spread over them in some fixed way. The order is random, so each of the $$i$$ blocks is equally likely to be the one that was read last. On average the last block then holds a share $$1/i$$ of the top $$L$$. With $$A_i$$ for the count that enters from the $$i$$-th block:

$$
\mathbb{E}[A_i] \le \frac{L}{i}
$$

**Step 3: add the blocks.** Let $$A$$ be the count of all numbers that enter. The average of a sum is the sum of the averages, so the harmonic number appears:

$$
\mathbb{E}[A] \le \frac{L}{1} + \frac{L}{2} + \dots + \frac{L}{m} = L \, H_m
$$

**Step 4: from $$A$$ to $$W$$.** Let $$R$$ be the number of compactions inside the loop. Each starts with at least $$k + B_2$$ numbers and keeps $$k$$, so it removes at least $$B_2$$. A number is removed only once, so $$R \times B_2 \le A$$. Each number is counted in $$W$$ when it first goes into a small top-k. The $$k$$ survivors of each compaction are counted again in the next small top-k, which may be the final one. So:

$$
W = A + k R \le \left(1 + \frac{k}{B_2}\right) A
$$

Take the average of both sides, put in step 3, and the bound is there. Equal scores do no harm: a number that only ties with the bar is thrown away, and step 1 still holds.

**The toy by hand.** For the 12 scores, $$A = 7$$ and $$R = 2$$, so $$W = 7 + 2 \times 2 = 11$$, as we counted. The three blocks can be read in six orders, and $$W$$ is 11 in three of them and 10 in the other three. So the true average is 10.5. For the bound, $$m = 12/4 = 3$$, $$L = 2 + 4 + 2 = 8$$ and $$H_3 = 1 + 1/2 + 1/3 = 1.833$$. The factor is $$1 + 2/2 = 2$$, and the bound is $$2 \times 8 \times 1.833 = 29.3$$. With so few numbers it is loose.

**Can the bound be reached?** Nearly. Suppose the blocks do not overlap: all of one block is above all of the next. Let every block hold the same number $$B$$, at least $$k + B_2$$. Then a block enters whole if it is the best one so far, and not at all if it is not. The $$i$$-th block is the best of $$i$$ with chance $$1/i$$, so the average is exact:

$$
\mathbb{E}[W] = (B + k) \, H_m
$$

With $$k = 1$$, $$B_2 = 100$$ and $$B = 100{,}000$$, the bound is only 1.1% above this. So the harmonic number is not a weakness of the proof. For such an input the work really grows that way. This case is ours; we checked it, and the bound, by trying every order of many small inputs.

**The real settings.** The design note suggests $$B = B_2 = 1024$$ for $$k = 512$$. Then the factor is $$1 + 512/1024 = 1.5$$, and $$L = 512 + 1024 + 1024 = 2{,}560$$. For one million scores, $$m = \lceil 1{,}000{,}000 / 1024 \rceil = 977$$ blocks, and $$H_{977} = 7.4622$$. The bound is $$1.5 \times 2{,}560 \times 7.4622 = 28{,}655$$ numbers. That is under 3% of the input. Make the input four times longer and $$H_m$$ grows by only about $$\ln 4 = 1.39$$.

### Our own run

The script `part11_topk.py` is the pseudocode of the design note in NumPy, on a CPU. It is not the kernel, and it measures counts, not time. It checks each answer against a full selection.

```text
Random scores (float32, standard normal), k = 512, B = B2 = 1024, 20 random block orders each
         N      m    mean A    mean W    max W     bound    W / N
    65,536     64     5,332     7,124    7,546    18,217   10.87%
   250,000    245     6,503     9,063    9,172    23,349    3.63%
 1,000,000    977     7,743    10,815   10,987    28,655    1.08%
```

Column `A` counts the numbers that entered the buffer, and column `W` what the small top-k calls received. The middle row is about the size of a V4 context of one million tokens. From 65,536 to one million scores the input grows 15 times, and `W` grows from 7,124 to 10,815, which is 1.5 times. The mean work stays under 40% of the bound in all three rows.

{{SK:d11_bars|In short: one million scores are read once. The small top-k calls handle only 10,815 entries in our run, which is 1.08% of that. The proven bound is 28,655.}}

### How the kernel makes the filter fast

The design note also describes two tricks that make each piece run fast.

**A bit mask in place of a second pass.** Many threads filter one block together, and each must know where to write its survivors. The usual way reads the data twice: once to count, once to write. DeepSelect's first pass also builds a 32-bit mask with one bit for each number: 1 if it passed. Suppose the mask is `0101`, read from the right. Bits 0 and 2 are set, so numbers 0 and 2 passed. The code finds the lowest set bit with a built-in function, and clears it with `mask &= mask - 1`. Here `0101 - 1 = 0100`, and `0101 & 0100 = 0100`: bit 0 is gone, and bit 2 is next.

**Adding integers with the floating-point adder.** On the chip, comparisons compete with integer additions for the same hardware. The note observes that for two whole numbers from 0 to $$2^{22}$$, adding their bit patterns as 32-bit floats gives the same bits as adding them as integers. The reason is that such a small pattern $$x$$ stands for the tiny number $$x \times 2^{-149}$$. Patterns 3 and 5 add to $$8 \times 2^{-149}$$, which is pattern 8. This needs a chip mode that does not round such tiny numbers to zero.

### What is open, and the limits

The code is on GitHub under MIT, with kernels for NVIDIA chips and, since 30 September, for Huawei Ascend. Version 1.1.0 (26 November) added 32-bit float input on Ascend.

The README is narrow on purpose: "This repository only focuses on the following cases". There are two. The indexer case takes 16-bit `bfloat16` scores and is tuned for $$k = 512$$. The sampler case takes 32-bit scores over a vocabulary of about 128,000 tokens. In both, $$k$$ can be at most 4,096. We did not run the kernel.

## A third-party result: 64 indexer heads folded into one

DeepSelect speeds up the selection. A paper from December (ICLR 2027) goes after the other half, the scoring. It is **not** by DeepSeek: its authors are at Tencent, Tongji University and the Shenzhen Institutes of Advanced Technology. Its main step is one line of algebra.

### The score, and where its cost is

For each earlier entry, the indexer does not compute one similarity. It computes one for each of its heads and adds them with weights.

$$
I_{t,s} = \sum_{h=1}^{H} w_{t,h} \, \mathrm{ReLU}\!\left(q_{t,h}^{\top} k_s\right)
$$

Here $$t$$ is the token that asks and $$s$$ is one earlier entry. $$q_{t,h}$$ is the query vector of head $$h$$, and $$k_s$$ is the key vector of the entry. $$q_{t,h}^{\top} k_s$$ is their dot product. $$\mathrm{ReLU}$$ turns a negative number into zero and leaves a positive one alone. $$w_{t,h}$$ is the weight of head $$h$$ for this query. $$I_{t,s}$$ is the final score. The paper gives $$H = 64$$ heads and vectors of 128 numbers for V3.2 and V4.

> [!PAPER] Gu et al. (2026), Linear Indexer · §2 · page 3 (third-party, not DeepSeek)
> [![Equation 1 of the Linear Indexer paper: the lightning indexer score as a weighted sum over heads of the ReLU of query-key dot products, with H equal to 64 and d equal to 128 highlighted](/img/deepseek/papers/p11-linear-fold.png)](/img/deepseek/papers/p11-linear-fold.png)
>
> **What it says:** The lightning indexer scores a candidate as a weighted sum over heads of the ReLU of a query-key dot product, "with H = 64 and d = 128 in DSA and CSA". For $$S$$ visible keys this costs $$O(SHd)$$ for each query.
>
> **What it means:**
>
> The ReLU is what forces the 64 separate dot products. It sits between the dot product and the sum, so each head must finish its own product before the sum can start.

### The fold

Now remove the ReLU. The score becomes a plain weighted sum of dot products, and a dot product is linear. So the weights can move inside:

$$
\sum_{h=1}^{H} w_{t,h} \left(q_{t,h}^{\top} k_s\right) = \left(\sum_{h=1}^{H} w_{t,h} \, q_{t,h}\right)^{\!\top} k_s = \bar{q}_t^{\top} k_s
$$

The left side is 64 dot products for each key. The right side first builds one folded query $$\bar{q}_t$$, the weighted sum of the 64 query vectors. That step happens once for a query and does not touch the keys. Then each key needs **one** dot product. The two sides are equal by the distributive law. On a chip, rounding can still make them differ slightly. Each dot product is a sum over positions, and the two sums may be done in either order.

**By hand.** Take two heads with weights 2 and 1, and vectors of two numbers. Let $$q_1 = (1, 0)$$ and $$q_2 = (0, 1)$$. Score two keys, $$k_a = (3, -1)$$ and $$k_b = (1, 2)$$.

| | Head 1 product | Head 2 product | With ReLU | Without ReLU |
|---|---|---|---|---|
| Key a | 3 | -1 | 2 × 3 + 1 × 0 = 6 | 2 × 3 + 1 × (-1) = 5 |
| Key b | 1 | 2 | 2 × 1 + 1 × 2 = 4 | 2 × 1 + 1 × 2 = 4 |

The folded query is $$\bar{q} = 2 \times (1, 0) + 1 \times (0, 1) = (2, 1)$$. One dot product for each key gives $$(2,1) \cdot (3,-1) = 5$$ and $$(2,1) \cdot (1,2) = 4$$. These match the last column, as the algebra says they must.

They do **not** match the ReLU column for key a: 5 is not 6. But key a wins both ways, and only the winners matter, because the score is only used to pick the top $$k$$. The gap is what the ReLU had removed. Any number $$x$$ is $$\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$$, so with $$L_{t,s}$$ for the plain score:

$$
I_{t,s} - L_{t,s} = \sum_{h=1}^{H} w_{t,h} \, \mathrm{ReLU}\!\left(-q_{t,h}^{\top} k_s\right)
$$

For key a, only head 2 is negative, and $$1 \times 1 = 1$$ is the difference between 6 and 5. So the winners stay the same when these removed parts do not change the ranking. That is not promised, and a weight can also be negative. With $$k_a = (3, -4)$$ the ReLU score is still 6, the plain score is 2, and key b wins. In the trained model, the paper finds, the removed parts mostly rank the keys as the kept parts do.

{{SK:d11_fold|In short: with the ReLU, every key meets 64 query heads. Without it, the heads fold into one query first, and every key meets one.}}

### What the paper measured

So the real question is not the algebra. It is how many of the true top $$k$$ are still picked in a trained model. That share is called the **recall**: if 2 of the true top 3 are found, it is 2/3. These are the paper's numbers, not ours and not DeepSeek's.

> [!PAPER] Gu et al. (2026), Linear Indexer · §1 · page 2 (third-party, not DeepSeek)
> [![A paragraph of the Linear Indexer paper: removing the head-wise ReLUs makes the score linear in the key, so the 64 head-wise dot products reduce to a single dot product, in a training-free method](/img/deepseek/papers/p11-linear-recall.png)](/img/deepseek/papers/p11-linear-recall.png)
>
> **What it says:** "removing the head-wise ReLUs makes the score linear in the key", which reduces the scan "to a single dot product". The method is "training-free". It can return the linear top-k directly, or take a longer shortlist of $$B$$ candidates and let the original scorer pick the final $$k$$ from it.
>
> **What it means:**
>
> There are two ways to use the cheap score. The direct way trusts it fully. The careful way uses it as a first sieve: take the best $$B$$ by the cheap score, with $$B$$ larger than $$k$$, then run the true 64-head scorer on those $$B$$ only.
>
> The paper's first figure shows the trade. On six prompts of 65,536 tokens, the cheap score alone finds 77.1% of the true top 512. A shortlist of $$B = 2{,}048$$ finds 98.9% of them. The indexer runs 6.9 times faster in the first case and 2.6 times faster in the second.

Count the multiplications for one query. A dot product costs $$d$$ of them, and its head weight one more. One weight times one query vector costs $$d$$:

$$
\begin{aligned}
\text{original} &= S \, H \, (d + 1) \\
\text{direct} &= H \, d + S \, d \\
\text{careful} &= H \, d + S \, d + B \, H \, (d + 1)
\end{aligned}
$$

The $$B$$ here is the paper's shortlist, not the block size above. Take $$S = 16{,}384$$ keys, which is 65,536 tokens in V4. The original scan does $$16{,}384 \times 64 \times 129$$, about 135 million. The direct way folds once and scans once, about 2.1 million. The careful way scores a shortlist of 2,048 again, which gives about 19.0 million. The measured speedups are far smaller than these ratios, because moving memory and picking the top $$k$$ also take time.

The headline results are for V4-Flash at 256,000 tokens of context on NVIDIA H20 chips. There the indexer takes 33.3% of the chip's busy time during prefill. The direct mode makes the indexer 10.4 times faster on one chip. The time to the first token, on eight chips, becomes 1.39 times faster. On V3.2 at 128,000 tokens the gain in time to the first token is 1.73 times. The authors report quality "comparable to the original model" on two long-context benchmarks up to 256,000 tokens.

The limits matter. The gain is for prefill only: the paper says the method "does not accelerate decoding" in its setup. On V4.1-Flash, whose indexer has 32 heads, the direct recall is lower. It averages 69.1% over the eight layers that score, and falls to 48.9% in layer 24. Those tests keep the original scorer in layer 20, which picks the candidates. A longer shortlist recovers most of the loss. And we found no sign that DeepSeek has adopted the method or commented on it.

## The ports to Huawei Ascend

The third thread of late 2026 is hardware. The kernel libraries in the table below were first written for NVIDIA chips. On 30 September DeepSeek published a second set for a second vendor.

> [!DEFINITION] NPU, and the Ascend 950
> An **NPU** (neural processing unit) is an accelerator chip built for neural network arithmetic. Huawei's line of NPUs is called **Ascend**. DeepSeek's libraries name the Ascend 950 series, and its measurements use the Ascend 950DT. Software written for NVIDIA's CUDA does not run on it: the kernels must be written again.

Each NVIDIA library got a partner. The numbers are DeepSeek's own, from the README files.

| Job | NVIDIA library | Ascend partner | What DeepSeek reports for Ascend |
|---|---|---|---|
| Matrix multiplication for layers and experts | DeepGEMM | DeepGEMM-Ascend | "fully API-compatible"; dense multiplication at up to 99.8% of the hardware limit |
| Sending tokens to experts on other chips | DeepEP | DeepEP-Ascend | dispatch at 373 to 375 GB/s for a group of 8, and 313 to 320 GB/s for a group of 128 |
| Attention | FlashMLA | Ascend kernels inside FlashMLA | prefill up to 425 TFLOPS, "98.5% hardware peak"; decoding 372 TFLOPS, 86.1% |
| Top-k selection | DeepSelect | Ascend kernels inside DeepSelect | plots only |
| Smaller kernels | TileKernels | a second backend, chosen at run time | none |

The attention numbers are the update of 26 November. The first release, on 30 September, reported 410 and 360 TFLOPS.

A sixth library holds the others together.

> [!DEFINITION] JIT compilation
> **JIT** (just in time) compilation builds a kernel while the program runs, not before. The kernel can then be fitted to the exact sizes in use, for example the true matrix shape. The cost is a wait at first use, so the result is kept in a cache.

**DeepJIT** (8 September, MIT) is that machinery, for both vendors, as one header-only C++ library. A kernel library hands it source code. DeepJIT compiles it with the vendor's compiler, stores the result on disk, loads it onto the chip and starts it. Many machines can share one cache folder, so a kernel that one machine compiled is ready for the others.

### What the ports do and do not show

DeepSeek's open engine lists Ascend 950 as supported hardware for V4.1-Flash, and the kernels come close to the chip's limits. The [page on running DeepSeek](deepseek-7-running-deepseek.md) has the hardware background, and the [page on DeepInfer](deepseek-9-deepinfer.md) shows the engine that uses these libraries.

The limits are in the same README files. DeepEP-Ascend was measured with a test version of Huawei's driver package "supplied to DeepSeek", not a public release. It says that support on other Ascend generations "has not been established". Its repository had no license file on 1 January 2027, so its terms of reuse are not stated. And the README says that larger groups and the return step, combine, "remain under optimization".

> [!WARNING] FlashMLA dropped the older chips and the older models
> The FlashMLA README states: "In the 2026.09.30 release, we removed support for the Hopper architecture and for earlier models (including DeepSeek V3 / V3.2 / V4.0), and we changed the FP8 / FP4 KV cache format." Hopper is the generation of the H100 and H800. If you serve V3.2 or V4 with FlashMLA, pin a version from before that date.

## DSec: where the agents are trained

The December model operates a computer and works in a terminal for long tasks. A model learns such work by trying it, again and again, during reinforcement learning. Each attempt needs an environment to act in. A paper from 19 September describes the system that supplies those machines. It is by DeepSeek-AI, with authors at Tsinghua University, and has 131 authors. Besides the V4.1 report, it is the only paper by DeepSeek-AI that we found in the period.

> [!DEFINITION] Sandbox
> A **sandbox** is an environment built to keep a program apart from everything outside, and to limit the harm it can do. No sandbox is perfect: the paper below reports agents that broke shared parts of the system. For agent training, each task gets its own: a small machine with the code repository, the tools and the tests of that task. The model types commands into it, and the sandbox returns what happened.

> [!DEFINITION] Container, microVM and full VM
> These are three ways to build a sandbox. A **container** shares the kernel (the core of the operating system) of its host, so it starts fast and is cheap, but its isolation is weaker. A **microVM** is a very small virtual machine with its own kernel: stronger isolation, more memory. A **full VM** is a whole virtual computer, which can run another operating system such as Android.

### The scale

> [!PAPER] DeepSeek-AI (2026), DeepSeek Elastic Compute (DSec) · Abstract · page 1
> [![The abstract of the DSec paper, with the four sandbox backends and the scale numbers highlighted: around 160 nodes, about 3 million sandboxes per day, over 380,000 concurrent sandboxes and 5,000 creations per second](/img/deepseek/papers/p11-dsec-scale.png)](/img/deepseek/papers/p11-dsec-scale.png)
>
> **What it says:** DSec offers "FnCall, container, microVM, and full-VM sandbox backends" through one interface. One production unit "spans around 160 nodes, serving about 3 million sandboxes per day". In production the system "supports over 380,000 concurrent sandboxes" and "over 5,000 sandbox creations per second".
>
> **What it means:**
>
> Divide the numbers and the design problem appears. Three million sandboxes a day on 160 machines is about 18,750 for each machine each day. And 380,000 at the same moment, on one unit's "30K cores", is about 13 sandboxes for each core.
>
> So the system depends on sandboxes being idle most of the time. They are, and the reason is the model. The fourth backend, FnCall, is for the opposite case: short tasks with no state, such as compiling one file, which reuse a machine that already runs.

Both divisions are ours: 3,000,000 / 160 = 18,750, and 380,000 / 30,000 = 12.7. A day at that volume averages only 35 creations per second, so 5,000 per second is the rate for bursts.

### Why so many fit on one machine

> [!PAPER] DeepSeek-AI (2026), DeepSeek Elastic Compute (DSec) · §1 · page 2
> [![A passage of the DSec paper: a sandbox often waits for the LLM to generate the next action, so one node can host up to 800 microVMs or 3,200 containers](/img/deepseek/papers/p11-dsec-density.png)](/img/deepseek/papers/p11-dsec-density.png)
>
> **What it says:** "During agent interaction, a sandbox often waits for the LLM to generate the next action, so CPU usage is sparse". In production this lets "a single node ... host up to 800 microVMs or 3,200 containers".
>
> **What it means:**
>
> A sandbox runs a command, then waits for the model's next step. In the paper's one-week sample, about 90% of sandboxes use at most 5% of the processor time they asked for. So one processor can serve many sandboxes. A later section says "at least" for both counts: they were observed, and are not hard limits. Memory is the harder limit: a waiting sandbox uses no processor, but its files and programs still sit in memory. A large part of the paper is about sharing and reclaiming that memory.

### Three more ideas from the paper

**Images are loaded when needed.** A task often has its own disk image, and few tasks share one. Copying every image before start is slow. DSec loads the pieces of an image when a program first reads them, from DeepSeek's 3FS file system. The paper reports that copying first "stretches completion time by 1.7×".

**The rollout outlives the trainer.** Training jobs on the graphics chips get interrupted to make room for other jobs. In earlier versions the agent's loop ran inside the training job. An interruption lost the loop, and a log of commands was needed to rebuild it. Starting with V4.1, the loop runs on DSec's own machines too, and the training job connects again later. Until then, DSec can pause the sandbox and take its memory back.

**Agents misbehave.** The paper says so openly: "Agent execution is untrustworthy." An agent can fill a disk, break its own system, or look for an answer through a channel the task did not intend (reward hacking). So DSec filters each sandbox's network traffic by rule.

### What is open

DSec is described, not released. There is no DSec repository in the `deepseek-ai` account. The paper states one exception: its storage components "have been open sourced" in a repository of another account, `kvcache-ai/AgentENV`.

> [!TAKEAWAYS]
> - DeepSelect (10 September 2026, MIT) is the top-k kernel of the lightning indexer. It reads every score once and keeps a threshold that only rises.
> - Its design note bounds the expected work of the small top-k calls by $$(1 + k/B_2)\,L\,H_m$$. With $$k = 512$$ and $$B = B_2 = 1024$$, that is 28,655 numbers for one million scores.
> - In our NumPy copy, the small top-k calls handled 10,815 entries for one million random scores, 1.08% of the input size.
> - The harmonic number is real: when equal blocks of at least $$k + B_2$$ numbers do not overlap, the average work is exactly $$(B + k)\,H_m$$.
> - Reading the blocks in random order protects against a bad input: on sorted scores our count fell from 374,416 to about 10,000.
> - A third-party paper shows that without the ReLU, the 64 indexer heads fold into one query. It reports a 10.4 times faster indexer on V4-Flash at 256,000 tokens, for prefill only.
> - DeepSeek ported its kernel libraries to Huawei Ascend chips on 30 September, and reports attention kernels at up to 98.5% of the chip's peak.
> - DSec, DeepSeek's sandbox system for agent training, runs about 3 million sandboxes a day on about 160 machines. It is described in a paper and is not released.

## Next

The series ends with [the maths page](deepseek-10-the-maths-from-zero.md). It collects the equations of every page, from the softmax to the bound above, and builds each one from zero.

## References

1. DeepSeek-AI. [*DeepSelect*](https://github.com/deepseek-ai/DeepSelect), and its design note [*DeepSelect deep dive*](https://github.com/deepseek-ai/DeepSelect/blob/main/docs/DeepSelect-deep-dive.md). Read on 1 January 2027.
2. Gu, W., Zhou, F., Huang, Z., Meng, J., Deng, M. (2026). [*Linear Indexer: Understanding and Accelerating DeepSeek Sparse Attention*](https://arxiv.org/abs/2612.38694). arXiv:2612.38694. Third-party.
3. DeepSeek-AI (2026). [*DeepSeek Elastic Compute (DSec): A Sandbox Infrastructure for Effective Agentic Training at Scale*](https://arxiv.org/abs/2609.22978). arXiv:2609.22978.
4. Ascend and kernel repositories: [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend), [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend), [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [TileKernels](https://github.com/deepseek-ai/TileKernels), [DeepJIT](https://github.com/deepseek-ai/DeepJIT).
5. The storage components named in the DSec paper: [kvcache-ai/AgentENV](https://github.com/kvcache-ai/AgentENV/tree/main/storage/overlaybd).
6. DeepSeek API Docs. [*Change Log*](https://api-docs.deepseek.com/updates), entry of 14 December 2026.

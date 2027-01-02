---
title: "What DeepSeek's Late-2026 Models Teach"
description: "One network shape, trained three times. What later training changes, how agents reuse a prompt, why tool calls run together, and how to doubt a score."
date: 2027-01-01
tags: [deepseek, agents, tool-calls, prefix-caching, computer-use, evaluation]
series: "DeepSeek, From the Ground Up"
series_part: 11
motif: timeline
accent: "#2f9e8f"
---

Two DeepSeek models have the same `config.json`, byte for byte: the same layers, the same sizes, the same number of experts. On Terminal-Bench 4.1, a test of long tasks in a terminal, DeepSeek reports 39.2 for the October one. The December one gets 61.1. So where did the better answers come from?

Three models came out in the last four months of 2026:

- **September, V4.1-Flash:** a new network shape. [Its own page](deepseek-6-v4-and-v4-1.md#v41-flash-890-bytes-per-token) explains it.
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

The limit: a judge that shares the writer's blind spots will praise the same mistakes. So [a checker outside the model](deepseek-8-the-specialised-models.md#why-a-checker-makes-a-strong-reward) is the stronger reward when one exists.

**A common wrong belief:** better scores need a bigger or newer network. Here the shape stayed fixed. In September, DeepSeek's paper said that better synthetic tasks and environments, not a new algorithm, gave ["essentially all"](deepseek-4-r1-and-reasoning-by-rl.md#v41-the-algorithm-is-not-the-point) of its post-training gains.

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

{{SCENE:ds_p11_prefix|The 20 requests of the example, one behind the other. Blue text is found in the cache, pink text must be processed. Press “A clock at token 51” and almost everything turns pink, although only a few tokens changed.}}

{{SK:d11_prefix|In short: a cache can reuse only the part before the first change. A change at the end keeps almost the whole prompt; the same change near the top loses it.}}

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

{{SK:d11_calls|In short: the six file reads of the example. One call in each turn costs six round trips and 42 seconds; six calls in one turn cost one round trip and 12 seconds.}}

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

{{SK:d11_loop|In short: computer use is a loop of four steps. The model only decides; a helper program on the computer does the clicking, in the apps you approve.}}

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

{{FIG:noise|DeepSeek's reported scores for its October and December models. The lines are our illustration: the 95% range if each test were a random sample of independent pass-or-fail tasks. They are not DeepSeek's error bars.}}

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

The [next page](#deepselect-the-top-k-kernel-of-the-lightning-indexer) goes under the models: the kernel that picks the best scores, and the sandboxes in which agents practise.

## References

1. DeepSeek-AI. Model cards: [V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash), [V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017), [V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214). DeepSeek measured its own scores.
2. DeepSeek API Docs. [V4.1-Flash-1017 release note](https://api-docs.deepseek.com/news/news261017), [*Change Log*](https://api-docs.deepseek.com/updates), [*Context Caching*](https://api-docs.deepseek.com/guides/kv_cache) and [*Computer Use*](https://api-docs.deepseek.com/guides/computer_use).
3. Liu, C., Li, Z. (2026). [*Adapting Tree-Structured Speculative Decoding to DeepSeek-V4 for Efficient Inference*](https://arxiv.org/abs/2609.24698). arXiv:2609.24698.
4. Tao, Z., Jin, F., Zhao, J. (2026). [*Can KV Cache Be Reused Across Model Updates?*](https://arxiv.org/abs/2611.14051) arXiv:2611.14051.
5. Our runs: [`part11_prefix.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/deepseek/part11_prefix.py) and [`part11_steps.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/deepseek/part11_steps.py).

<!--PAGE
slug: deepseek-late-2026-kernels-chips-and-sandboxes
title: "Under the Late-2026 Models: The Top-k Kernel, Huawei Chips and Training Sandboxes"
tags: [deepseek, sparse-attention, kernels, top-k, agents, sandboxes]
description: "DeepSelect and its bound worked by hand, a trick that folds 64 indexer heads into one, DeepSeek's ports to Huawei Ascend, and the DSec sandbox system."
-->

The [page before this one](deepseek-late-2026-releases.md) covers the ideas in DeepSeek's models of September to December 2026. Three other releases of those months have a mechanism worth opening: a top-k kernel, the ports to a second kind of chip, and a system that runs millions of sandboxes each day.

A number to start with. A sparse attention layer must pick the best entries, 512 of them in V4-Flash, out of a very long list of scores. DeepSeek's new method for that job reads each score once. In our copy of it, with one million random scores, the small top-k calls after that handled only 10,815 entries. That is 1.08% of the input size.

## DeepSelect: the top-k kernel of the lightning indexer

DeepSeek Sparse Attention has two steps. A small scorer, the lightning indexer, gives every earlier entry a score. Then the model keeps the $$k$$ entries with the highest scores and reads only those, plus, in V4, a short window of recent tokens. The [page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md#part-1-the-lightning-indexer) builds both steps from zero.

The second step has a name of its own.

> [!DEFINITION] Top-k selection
> **Top-k selection** takes a list of $$N$$ numbers and returns the $$k$$ largest, with their positions. It does not need to sort the whole list. It only needs the right set of $$k$$.

That sounds like a small job. It is not, at this size. V3.2 keeps $$k = 2{,}048$$ single tokens. V4-Flash keeps $$k = 512$$ entries and V4-Pro 1,024, where one entry stands for four tokens, so a million tokens give about 250,000 scores. The choice is made again for every new token, in every layer that runs an indexer. In V4.1 fewer layers do: some reuse the choice of a layer before them, and the later indexers search a short list of 16,384 candidates. The scoring is matrix arithmetic, which graphics chips do very well. The selection is comparing and moving numbers, which they do less well. So the selection can become the slow step.

DeepSelect is DeepSeek's answer, released on 10 September 2026. Its README says it is "the TopK kernel used in DeepSeek Sparse Attention" for V3.2, V4 and V4.1, and for the sampler, and that it "achieves 2 ~ 20x speedup compared to vanilla `torch.topk`".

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

{{SCENE:ds_p11_bar|The worked example in motion. Columns above the glass bar enter the buffer, and a small top-k then lifts the bar. Change the order of the three blocks: the answer stays 10 and 9, and the work changes only a little.}}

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

The code is on GitHub, with kernels for NVIDIA chips and, since 30 September, for Huawei Ascend. Version 1.1.0 (26 November) added 32-bit float input on Ascend.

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

**DeepJIT** (8 September) is that machinery, for both vendors, as one header-only C++ library. A kernel library hands it source code. DeepJIT compiles it with the vendor's compiler, stores the result on disk, loads it onto the chip and starts it. Many machines can share one cache folder, so a kernel that one machine compiled is ready for the others.

### What the ports do and do not show

DeepSeek's open engine lists Ascend 950 as supported hardware for V4.1-Flash, and the kernels come close to the chip's limits. The [page on running DeepSeek](deepseek-7-running-deepseek.md) has the hardware background, and the [page on DeepInfer](deepseek-9-deepinfer.md) shows the engine that uses these libraries.

The limits are in the same README files. DeepEP-Ascend was measured with a test version of Huawei's driver package "supplied to DeepSeek", not a public release. It says that support on other Ascend generations "has not been established". And the README says that larger groups and the return step, combine, "remain under optimization".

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
> - DeepSelect (10 September 2026) is the top-k kernel of the lightning indexer. It reads every score once and keeps a threshold that only rises.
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

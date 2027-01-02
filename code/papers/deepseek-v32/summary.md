---
title: "The Whole Paper on One Page: Read Less, Practise More"
label: Summary
order: -1
description: "All of DeepSeek-V3.2 in one sitting: a cheap scorer that saves reading, practice that stays on track, work with tools, and what the scores do and do not prove."
covers: "The whole paper, in short"
date: 2027-01-02
tags: [deepseek, sparse-attention, reinforcement-learning, agents, llm]
---

A student sits an open-book exam. Before writing each word, the student rereads every note from page one. This student also did few practice exams, and gets lost in a real workshop.

DeepSeek says that open language models had these same three faults in 2025. This page tells how DeepSeek-V3.2 tries to repair them, from the first idea to the last limit. It stands on its own, with one gap that it names.

## The paper in five sentences

1. A language model with full attention looks back at all earlier text for each new piece, so long texts cost a lot.
2. V3.2 first gives every earlier piece a cheap score, and then reads only a limited number of them in full.
3. It then practises much more than before, by trying tasks and getting marks, with four repairs that keep this practice on track.
4. It also practises with tools, such as a search engine or a terminal, on about 85,000 tasks.
5. It comes close to GPT-5 on reasoning tests and leads most open rivals with tools, but it still trails the best closed models.

A model is **open** if anyone can download its weights, the numbers that it learned. It is **closed** if its maker keeps them private.

## The problem: looking back gets expensive

A model reads text in small pieces called **tokens**. A token can be a word, a part of a word, or a sign such as a comma. To choose the next token, the model looks back at the tokens so far and decides how much each one matters. This looking back is called **attention**.

Count the looks. Token 1 looks at itself. Token 2 looks at two tokens, token 3 at three. For 8 tokens that makes $$1 + 2 + \dots + 8 = 36$$ looks. For $$L$$ tokens it is:

$$
\text{looks}(L) = \frac{L\,(L+1)}{2}
$$

Twice the text means about four times the looks. Now let each token read at most 2 tokens. The first reads 1, the other seven read 2 each, and the total falls from 36 to 15.

{{FIG:rk1_double|Each square is one look. A text twice as long makes a staircase twice as wide and twice as tall.}}

This cost makes the other two faults worse. Practice means writing huge numbers of answers, and long answers are slow to write. An **agent**, a model that works in steps with tools, collects a long text as it goes. So cheap reading comes first.

## Idea 1: score everything, read a little

**The problem.** If a token may read only a few others, which ones? Is there even a small group that is enough?

We tested that on a small open model, Qwen2.5-0.5B, with eight pieces of Wikipedia. Each token could keep only the 64 tokens that full attention used most, out of 1,536 on average at the places that we scored. We measured the **loss**, the model's surprise at the true next token. Lower is better.

{{SCENE:ds_v32_field|Each tile is a token, and only the 64 raised tiles may be read. The column beside the field is the loss. Pick a rule and compare: with the best 64 tokens the loss is 2.413, close to the 2.350 of reading everything. With 64 random tokens it is 8.145. The places of the tiles are only an example.}}

So in this test a few tokens are enough, **if they are the right ones**. But our test cheated: it found the best tokens by reading everything first.

**The idea.** Use a small, cheap scorer. The paper calls it the **lightning indexer**. It is like running your eye along the spines in a library before you open a book. The whole method is called DeepSeek Sparse Attention, or DSA.

The scorer has several judges, called **heads**. Each judge asks its own question about an earlier token. This is Equation 1:

$$
I_{t,s} = \sum_{j} w_{t,j} \cdot \mathrm{ReLU}\big(q_{t,j} \cdot k_s\big)
$$

- $$I_{t,s}$$ is the score that the current token $$t$$ gives to the earlier token $$s$$.
- $$q_{t,j}$$ is the question of judge $$j$$, and $$k_s$$ is what the earlier token says about itself. Both are lists of numbers.
- The dot between them means: multiply the matching numbers and add. A large result is a good match.
- $$\mathrm{ReLU}$$ turns a negative match into 0, and $$w_{t,j}$$ is the trust in that judge.

**By hand.** A story says that Mira hid a silver key in the blue teapot. Later the model must finish "she looked inside the blue ...". Judge 1 asks "can it hold things?" and has trust 2. Judge 2 asks "does it describe the key?" and has trust 1.

These questions are invented. A real judge learns lists of numbers, and its trust can be negative.

- For "teapot" the matches are 3 and -1. The score is $$2 \times 3 + 1 \times 0 = 6$$.
- For "silver" they are -2 and 2. The score is $$2 \times 0 + 1 \times 2 = 2$$.

{{FIG:rk2_votes|Each judge gives points for its own question. The points are multiplied by the trust and added up.}}

**What it changed.** V3.2 has 64 judges, and reads at most 2,048 tokens in full for each new token. The scorer still looks at every earlier token. But by our count, one score needs about 17 times fewer multiplications than one full look.

Take the last token of a text of 131,072 tokens. Count one score as 1 and one full look as 17. Full attention costs $$17 \times 131{,}072$$. V3.2 costs $$131{,}072 + 17 \times 2{,}048$$, which is 13.4 times less.

The paper's own cost figure also counts the rest of the service. At that place, writing a token became 8.6 times cheaper, and reading a prompt token 3.6 times. On short texts nothing is saved: writing becomes cheaper only after about 4,900 tokens.

Did the answers get worse? DeepSeek compared V3.2-Exp, an experimental version with the same design, with the older V3.1-Terminus. The paper does "not observe substantial performance degradation". The card of that version lists 13 test percentages: six rose, six fell and one stayed. That shows no clear loss. It does not prove that the two models are equal.

This page does not cover how the model picks its tokens from the scores, or how the scorer is trained. See [our page on sparse attention and V3.2](/writings/deepseek-5-sparse-attention-and-v3-2).

**Read more:** [the big idea](part-1-the-big-idea.md), [the lightning indexer](part-2-the-lightning-indexer.md), and [quality and cost](part-5-quality-and-cost.md).

## Idea 2: learn from a group of tries

**The problem.** A model first reads a huge amount of text. This is **pre-training**. After that it can talk, but it has hardly practised. The paper says that open models spend too little on the second step, **post-training**. V3.2 spends more than 10% of its pre-training cost there.

**The idea.** Post-training has two classes. First, DeepSeek trains specialists in six fields, such as mathematics, programming and search, and for writing and general questions. They write worked examples, and one model learns from all of them. This copying is called **distillation**.

Then this one model practises with marks, called **reinforcement learning** or RL. The model answers, gets a mark, and its good answers become more likely. Reasoning, tool tasks and general questions are mixed in one stage. If you train one skill after another, a new one can overwrite an old one.

But is a mark of 1 good? That depends on the other tries. So the model answers each question several times, and each mark is compared with the group. This method is **GRPO**, Group Relative Policy Optimization:

$$
\hat{A}_i = R_i - \mathrm{mean}(\mathbf{R})
$$

$$R_i$$ is the mark of answer $$i$$, and $$\mathbf{R}$$ is the list of all marks in the group. The result $$\hat{A}_i$$ is called the **advantage**.

**By hand.** Four tries get the marks 1, 0, 0 and 0. The mean is 0.25. The right answer has the advantage $$1 - 0.25 = 0.75$$, and each wrong one has $$0 - 0.25 = -0.25$$. Every token of an answer gets the advantage of its answer. Training makes the tokens of the first more likely, and those of the others less.

{{FIG:rk6_group|The right answer stands 0.75 above the group mean. Each wrong answer stands 0.25 below it.}}

Who gives the marks? For reasoning and tool tasks, a program with fixed rules. It also takes marks away for long answers and for mixing languages. For general questions, and for some search questions, another model gives marks with a checklist.

**What it changed.** The paper links the gains in its results to this larger practice budget. It shows no table of scores with less practice, so we cannot see how much it adds.

**Read more:** [GRPO](part-6-grpo-and-the-kl-fix.md).

## Idea 3: four repairs for long practice

**The problem.** Writing answers is slow. So the model writes a large pile, and then takes several learning steps on it. After the first step the model has changed, but the answers still come from its older self. Two things can then go wrong: a leash can pull too hard, and an old lesson can mislead.

**Repair 1: the leash.** In practice a model can drift into strange writing. So training adds a fee for moving away from a saved copy, the **reference**. The fee is called the KL term.

It measures how differently two models share out their chances among the next words. We estimate it from single words. The usual estimate is right on average only for words that the new model wrote. Here the old model wrote them. Equation 7 puts one ratio in front:

$$
\mathbb{D}_{KL} \approx \frac{\pi_\theta}{\pi_{old}}\left(\frac{\pi_{ref}}{\pi_\theta} - \log\frac{\pi_{ref}}{\pi_\theta} - 1\right)
$$

Each $$\pi$$ is the chance that one model gives to the written word. $$\pi_\theta$$ is the new model, $$\pi_{old}$$ the one that wrote, and $$\pi_{ref}$$ the reference.

**By hand.** The word "box" has chance 0.05 now, 0.10 in the old model and 0.25 in the reference. The bracket is $$5 - \log 5 - 1 = 2.39$$, and the ratio is $$0.05/0.10 = 0.5$$. So this word counts half, and its part is $$0.5 \times 2.39 = 1.20$$. The reason: the old model wrote it twice as often as the new one would.

The ratio also repairs the pull. The pull is the slope of the fee: how fast it changes when the logarithm of the new chance moves a little. Without the ratio, the pull on "box" has the weight $$1 - 0.25/0.05 = -4$$, and it grows without a limit as the new chance falls. 

The ratio changes too when the chance moves, so the two effects add up. With it, the weight is $$0.5 \times \log(0.05/0.25) = -0.80$$. For fixed old and reference chances, it goes to zero as the new chance does.

**Repair 2: ignore an old mistake.** Your teacher returns an essay from three years ago and says "never write like this". But you no longer do. Such a lesson is noise.

So V3.2 measures how far the model has moved from each answer: the average of $$\log(\pi_{old}/\pi_\theta)$$ over its tokens. Equation 9 switches off the marks of an answer if two things are true. It was worse than its group, and the new model finds it far less likely than the old one did.

Say the old model gave each word twice the chance that the new one gives. Then the distance is $$\log 2 = 0.69$$. The paper does not print its limit. The leash still pulls on such an answer.

{{FIG:decide|Only an answer that is both worse than its group and far away is ignored.}}

**Repairs 3 and 4: practise under the same rules.** V3.2 is a **mixture of experts**: for each token, a router picks a few small networks out of many. The program that writes and the program that trains round numbers differently. A tiny difference can then pick another expert, and the lesson goes to the wrong one. **Keep Routing** saves the choice made while writing, and training uses it again.

The same holds for words. While writing, very unlikely words are cut off. **Keep Sampling Mask** saves the list of allowed words, and training uses that list.

**What it changed.** The paper calls Keep Routing "crucial" for stable training, and says that ignoring old mistakes helps "in certain training scenarios". It shows no test that removes one repair at a time.

**Read more:** [the KL fix](v32-the-kl-fix.md), [keeping RL stable](part-7-keeping-rl-stable.md), and [Keep Routing and the sampling mask](v32-keep-routing-and-mask.md).

## Idea 4: keep your notes between tool calls

**The problem.** A model cannot open a diary or run a program. It writes a request, a normal program does the work, and the result is added to the text. This is a **tool call**. Between two calls the model may think, and these thoughts are its notes.

An earlier model, DeepSeek-R1, threw its old thoughts away at each new message. That is fine in a chat. DeepSeek first tried the same rule with tools. There, the new message is only a result, in the middle of a plan. The plan is gone, so the model must think it all through again.

**The idea.** Throw the thoughts away only when the **user** writes something new. (A tool result that arrives marked as a user message clears them too.) This rule never removes tool calls or their results.

{{FIG:rk8_desk|The same question under two rules. On the left the plan is written twice. On the right the second thought is short.}}

**By hand.** Here is our own count, with invented sizes. A plan takes $$P = 600$$ tokens and each step $$S = 100$$. With $$n$$ tool calls there are $$n + 1$$ rounds of thinking. With the notes kept, the model writes one plan and one step in each round:

$$
W_{\text{keep}} = P + (n+1)\,S
$$

For 3 calls that is $$600 + 4 \times 100 = 1{,}000$$ tokens. Without the notes, each of the 4 rounds repeats the plan and all steps so far. That is 4 plans and $$1 + 2 + 3 + 4 = 10$$ steps, so $$4 \times 600 + 10 \times 100 = 3{,}400$$.

One problem was left. DeepSeek had examples with thinking, and examples with tools, but for this step it names none with both. So it wrote instructions that ask for both. The model followed them only "occasionally". That is enough to begin.

If every try fails, all advantages are 0. One good try stands above the mean, and the practice then makes it more likely. This is the **cold start**.

**What it changed.** V3.2 can think while it uses tools. Without thinking it scores 26.5 on MCP-Mark, a test with real tools. With thinking it scores 38.0. On SWE Verified, where a model repairs real code, the gain is only 1 point. The paper does not measure the new rule about notes alone.

**Read more:** [thinking with tools](part-8-thinking-with-tools.md) and [the cold start](v32-cold-start.md).

## Idea 5: build the practice worlds by machine

**The problem.** Practice needs tasks, and each task needs an examiner that works without a human. Where do you find tens of thousands of them?

**The idea.** Collect some, and let models build the rest. There are 85,267 tasks in four piles:

- **Search, 50,275 tasks.** One agent writes a hard question about a little-known thing. Others try it. It stays only if its own answer is right and every try is wrong. Some helpful questions from older data come on top.
- **Code, 24,667 tasks.** A real bug report, with its real repair. The task stays only if the repair makes at least one failing test pass and breaks none.
- **Code interpreter, 5,908 tasks.** Problems in mathematics, logic and data that need a short program.
- **General, 4,417 tasks.** An agent builds 1,827 small worlds, with data, tools, a task and a checker. One example is a three-day trip with many rules. It is hard to plan and easy to check.

A task that is broken teaches nothing. So a general task stays only if at least one of 100 tries passes. Say each try passes with the same chance $$p$$, and no try depends on another. Then for $$k$$ tries:

$$
\text{pass@}k = 1 - (1-p)^k
$$

**By hand.** Take $$p = 1\%$$ and $$k = 100$$. All tries fail with chance $$0.99^{100} = 0.366$$. So at least one passes with chance 0.634. A hard but good task is lost in about 37 of 100 cases.

{{FIG:rk9_lock|A good practice task is like a lock. Finding the key takes many tries, and testing one key is quick. The counts are from our own small copy of the trip task.}}

**What it changed.** DeepSeek took a model and let it practise only in the invented worlds, without thinking. Its scores rose on three outside tests with other tools. On one of them, $$\tau^2$$-bench, we read a rise from about 0.55 to 0.83 in the chart. An earlier model, whose tool practice was only search and code, showed no steady gain over the same start.

**Read more:** [practice tasks](part-9-practice-tasks-for-agents.md), [the trip-planning task](v32-trip-planning-task.md), and [do the tasks work?](v32-do-the-tasks-work.md)

## Two ways to spend more effort

**Think longer.** DeepSeek also trained a sister model, **Speciale**, on reasoning only. Long answers cost it fewer marks. On AIME 2025, a mathematics contest, it scores 96.0 where V3.2 scores 93.1. It writes about 23,000 tokens for an answer, where V3.2 writes 16,000.

Between these two models, that is $$7{,}000 / 2.9 \approx 2{,}414$$ more tokens for each extra point. Speciale was also trained differently, so length alone may not explain the gain.

Speciale also reached gold-medal scores in four contests, outside the contests themselves. It did not write one answer and win. For each IOI problem, a programming contest, it wrote 500 programs and a filter sent in 50. It cannot use tools.

**Search longer.** A long web search fills the **context window**, the text that the model can see at once. For V3.2 that is 128K tokens. So in one test DeepSeek tried rules that clean up when 80% is full. One rule keeps a summary. Another throws away all earlier tool calls and results, and starts again from the question.

The fresh start beat the summary. On BrowseComp, a test of hard web searches, the score is 51.4 without cleaning, 60.2 with summaries and 67.6 with the fresh start. The paper does not explain why. Our guess is that a summary can keep a wrong idea alive.

Several searches side by side reached slightly more, about 68.5, but with 874 steps against 411.

**Read more:** [Speciale](part-11-speciale-long-searches-and-limits.md) and [long searches](v32-long-searches-and-limits.md).

## How it all fits together

{{FIG:rks_system|From top to bottom: the old model learns to read less, learns from specialists, and then practises with marks. The two lists show what it practises and what keeps the practice steady. The last row is about the finished model in use.}}

Follow the cost through the drawing. Cheap reading makes long answers cheaper, so more practice fits the same budget. Practice with tools makes even longer texts, and those need cheap reading most. The sparse reading is also used during practice, in the same way as before.

## The results, read with care

{{FIG:scores|Seven tests from Table 2. V3.2 lies near GPT-5 High on the contests and behind Gemini 3.0 Pro on all seven. Each test counts success in its own way, so compare dots only inside one row.}}

| What was measured | To compare with | V3.2 | Read it like this |
|---|---|---|---|
| Cost of writing, at token 131,072 | 1, the older model | 8.6 times less | only at the far end; the first 4,900 tokens save nothing |
| AIME 2025 | GPT-5 High 94.6 | 93.1 | 30 questions; a gap of 1.5 may be luck |
| HLE, a very hard general exam, without search | Gemini 3.0 Pro 37.7 | 25.1 | a clear gap; with the official prompt V3.2 gets 23.9 |
| SWE Verified, repairs to real code | Kimi K2 Thinking 71.3 | 73.1 | best of the open models here; Sonnet 4.5 has 77.2 |
| Terminal Bench 2.0, work in a terminal | GPT-5 High 35.2 | 46.4 | the helper program matters; without thinking, 37.1 with the same one and 39.3 with the usual one |
| BrowseComp, with cleaning | Kimi K2 Thinking 60.2 | 67.6 | the methods differ; without cleaning, 51.4 |

Three habits help with any such table.

1. **Count the questions.** On 30 questions, one question is worth 3.3 points. By our rough formula, luck alone can move a score of 93 by about 9 points in one run. The paper does not say enough to work out the real size.
2. **Ask what surrounds the model.** The prompt, the helper program and the cleaning rule all change the score.
3. **Ask for the cost.** The same model got 51.4 or 67.6, and the second score took many more steps.

The paper prints no error bars, and for most tests it does not say who ran the other models.

**Read more:** [the results](part-10-results.md).

## Limits

The authors name three:

- **Knowledge.** V3.2 knows less about the world than the best closed models. They blame "fewer total training FLOPs", which means less computing in training.
- **Token efficiency.** It often needs more tokens than Gemini 3.0 Pro for the same quality.
- **The hardest tasks.** There it is still behind.

And some things the paper does not show:

- It changes several things at once, so you cannot tell how much each repair adds.
- It gives no values for some important settings, such as the size of the length penalty or the limit of Equation 9.
- It gives only its word that the model almost matches its specialists.

We leave out the details of the contest rules, the exact prompts of the appendix, and most of the smaller tests.

## What to remember

> [!TAKEAWAYS]
> - Full attention looks at everything, so twice the text costs about four times the looks.
> - A cheap scorer looks at everything first. Then only up to 2,048 tokens are read in full.
> - A mark means something only next to the other marks of its group.
> - An answer from an older self can mislead. V3.2 ignores it if it is bad **and** far from the model of today.
> - Practice must copy the conditions of writing: the same experts and the same allowed words.
> - Keep your notes until the user asks something new.
> - A score without its cost and its conditions tells half of the story.

## Check yourself

Say each answer aloud before you open it.

<details><summary>The scorer looks at every earlier token. So why is it cheaper?</summary>

Each look is small. By our count, a score needs about 17 times fewer multiplications than a full look. The full looks are limited to 2,048 tokens.

</details>

<details><summary>Four tries get the marks 1, 1, 0 and 0. What are the advantages?</summary>

The mean is 0.5. So they are 0.5, 0.5, -0.5 and -0.5.

</details>

<details><summary>An old answer is better than its group, but the model has moved far from it. Is it ignored?</summary>

No. Equation 9 needs both conditions: worse than its group, and far away. Careful: a right answer can be worse than its group too, if it is very long and loses marks.

</details>

<details><summary>Why is a search question kept only if every try fails, but a general task only if one try passes?</summary>

The first filter removes easy questions, and the answer is checked separately. The second removes tasks that look impossible or have a broken checker.

</details>

<details><summary>V3.2 has 93.1 on AIME and GPT-5 High has 94.6. Which one is better at mathematics?</summary>

You cannot tell from this. The test has only 30 questions, and the gap of 1.5 points is less than one of them. The paper does not say how many runs are behind each score.

</details>

## Where to go next

| Your question | Go to |
|---|---|
| How did DeepSeek get here, and what came after? | [The road to V3.2](background-the-road-to-v32.md) |
| How does a cheap score find the right words? | [Part 2](part-2-the-lightning-indexer.md) |
| Is it really as good, and how much cheaper? | [Part 5](part-5-quality-and-cost.md) |
| How does learning from marks work, step by step? | [Part 6](part-6-grpo-and-the-kl-fix.md), then [Part 7](part-7-keeping-rl-stable.md) |
| How do I build an agent that keeps its thoughts? | [Part 8](part-8-thinking-with-tools.md) |
| How do I make tasks that a machine can check? | [Part 9](part-9-practice-tasks-for-agents.md) |
| When should I believe a table of scores? | [Part 10](part-10-results.md) |
| What does longer thinking buy? | [Part 11](part-11-speciale-long-searches-and-limits.md) |

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

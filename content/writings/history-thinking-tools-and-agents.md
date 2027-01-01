---
title: "Models That Think and Act: 2021 to 2026"
description: "How paper to think on, a calculator and a loop turned a chat model into an agent, and how we measure what it can do."
date: 2027-01-01
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 13
motif: timeline
accent: "#e0a96d"
---

A bat and a ball cost $1.10 together. The bat costs a dollar more than the ball. How much is the ball?

Many people say ten cents, and that is wrong. Daniel Kahneman told this puzzle in the lecture for the 2002 Prize in Economic Sciences in memory of Alfred Nobel. Half of a group of Princeton students fell for it. The right answer is five cents, and a few seconds with a pencil are enough to see it.

Language models had the same weakness, and a stronger reason for it. This page tells how they got a pencil, then tools, and then work that lasts for hours.

## Two ways to answer

> "The operations of System 1 are fast, automatic, effortless, associative, and difficult to control or modify. The operations of System 2 are slower, serial, effortful, and deliberately controlled"
>
> Daniel Kahneman, [Nobel Prize lecture](https://www.nobelprize.org/uploads/2018/06/kahnemann-lecture.pdf), 2002

<figure class="narrow"><img src="/img/writings/history/img-kahneman.jpg" alt="Daniel Kahneman, an older person with grey hair and glasses, speaking in front of an audience" loading="lazy" /><figcaption>Daniel Kahneman in January 2009. Photo: nrkbeta, CC BY-SA 2.0, via Wikimedia Commons.</figcaption></figure>

The comparison with models is only a picture, and a model is not a mind. But it helps, because there is a mechanical reason behind it. A Transformer has a fixed number of layers, and each token passes through them once. If the model must name the answer in its first token, a hard sum gets no more layers than an easy one.

The fix is to write more tokens before the answer. Each written step becomes input for the next one, so the text works like scratch paper.

Take $$17 \times 24$$. Few people see the answer at once. On paper it is $$17 \times 20 = 340$$, $$17 \times 4 = 68$$, and $$340 + 68 = 408$$.

### How the idea grew

In November 2021, Maxwell Nye and colleagues at MIT and Google trained models to write their steps into a **scratchpad**. Others had trained models on worked solutions before, from 2017 on.

In January 2022, Jason Wei and colleagues at Google showed that training was not even needed. Eight worked examples in the prompt were enough for a large model. Their paper starts the explanation with the reader: "Consider one's own thought process when solving a complicated reasoning task".

> [!PAPER] Wei et al. (2022), Chain-of-Thought Prompting Elicits Reasoning in Large Language Models · Figure 1 · page 1
> [![Figure 1 of the chain-of-thought paper: standard prompting gives the wrong answer 27 to an apple word problem, while chain-of-thought prompting writes out the steps and gets 9](/img/writings/history/h-cot.png)](/img/writings/history/h-cot.png)
>
> **What it says:** chain-of-thought prompting lets large language models "tackle complex arithmetic, commonsense, and symbolic reasoning tasks". The example in the prompt shows its working, so the model shows its working too.
>
> **What it means:**
>
> The two sides differ only in the worked example. On the left, the model guesses 27. On the right, it writes "23 - 20 = 3" and "3 + 6 = 9" before it answers. Nothing in the model changed. The written steps gave it more calculation to build on.

> [!DEFINITION] Chain of thought
> The steps that a model writes before its final answer.

In May 2022, Takeshi Kojima and colleagues in Tokyo and at Google made it shorter still. They added one sentence, "Let's think step by step", and then asked again for the final answer. On MultiArith, a set of arithmetic stories, an InstructGPT model went from 17.7% right answers to 78.7%.

## Models trained to think

A prompt only brings out what is there. The next question was how to train for it. In March 2022, Eric Zelikman and colleagues at Stanford and Google had a method called **STaR**. The model writes reasons, keeps the ones that led to a right answer, and learns from them.

In September 2024, OpenAI took this much further with **o1**. It was trained with **reinforcement learning**: the model tries, the result is scored, and what worked becomes more likely. It learned to write a long chain of thought before it answers.

OpenAI gave a school test as an example, the AIME of 2024, a hard exam for the best pupils in the United States. GPT-4o solved 12% of the problems on average, and o1 solved 74% with one try each. With 64 tries and a vote, it reached 83%.

> [!DEFINITION] Test-time compute
> The calculation that a model spends while it answers, and not while it is trained.

This gave labs a second way to buy better answers. Before, you trained a larger model. Now the same model could also think longer, as AlphaGo did in 2016 when it searched before each move.

The vote can be worked out by hand. Take a question with two possible answers. Say a model is right with probability $$p = 0.6$$ on each try, and its tries are independent. Ask it three times and take the majority:

$$
P = p^3 + 3\,p^2 (1 - p)
$$

$$P$$ is the chance that at least two of three tries are right. The first term is "all three right". The second is "exactly two right", which can happen in 3 ways, because the wrong try can be the first, the second or the third. With 0.6, that is $$0.216 + 0.432 = 0.648$$. So three tries lift 60% to about 65%.

Turn it round and use $$p = 0.4$$. The result is 0.352, so here voting makes a weak model worse. With many possible answers a vote can still help, because wrong answers often differ. And questions are not equally hard. On a question that the model usually gets wrong, more votes do not help.

### R1 opens the recipe

OpenAI did not publish how it trained o1. In January 2025, the Chinese lab DeepSeek released **DeepSeek-R1**, with open weights and a detailed paper.

The paper describes two models. **R1-Zero** went from the pre-trained model straight to trial and reward. The reward came from a program that checked the answer and its form. Nobody fine-tuned it on worked examples first, though its web text did contain reasoning. In training, it began to check and correct its own steps.

**R1**, the model for users, added worked examples and further rounds of training. Our series on [the DeepSeek-R1 paper](/papers/deepseek-r1) follows it step by step.

Within a year, thinking models were normal at the large labs. Google called Gemini 2.5 a thinking model in March 2025. Anthropic had added "extended thinking" to Claude in February.

> [!WARNING] A common mistake
> "The chain of thought shows what really happens inside the model." Not always. In [a study of 2023](https://arxiv.org/abs/2305.04388), researchers made "(A)" the right answer in every example. The models followed the pattern, and their written reasons did not mention it.

## Hands: letting a model use tools

A model that only writes text cannot look up today's weather or run a program. So people gave it a way to ask.

> [!DEFINITION] Tool use
> The model writes a request in a fixed form. An ordinary program reads it, does the work and puts the result into the model's input. The model never runs anything itself.

We gave a small open model of 2024 the same 60 multiplications in three ways:

[![Terminal: one multiplication answered in three ways, and the number of right answers out of 60](/img/writings/history/h3_tools-run.png)](/img/writings/history/h3_tools-run.png)

At once, the model gets 14 of 60 right. With steps, it gets 43, and it writes more than 60 times as many tokens. With a calculator, it gets 54 and writes only 22 tokens.

Look closely at the first task. The model knew the right answer at once. With steps, it wrote "800" for 3 × 266, and the rest went wrong. So more thinking helps on average, and one bad step can still spoil the end. The six failures with the tool have another reason: the model did not write its request in the form that our loop could read.

### The right page at the right time

A model's knowledge ends on the day its training data ends, and it can state a wrong fact with full confidence. In May 2020, Patrick Lewis and colleagues, most of them at Facebook AI, published **RAG**.

> [!DEFINITION] Retrieval-augmented generation (RAG)
> First search a collection of documents for passages that fit the question. Then give these passages to the model together with the question.

It turns a closed-book exam into an open-book one. Many companies use it to connect a model to their own documents. It helps, but it is no cure: the search can bring the wrong page.

### Think, act, look

In October 2022, Shunyu Yao and colleagues at Princeton and Google joined the two lines, thinking and acting. They started from how people work. In a kitchen, you talk to yourself between two actions: "now that everything is cut, I should heat up the pot of water".

> [!PAPER] Yao et al. (2022), ReAct: Synergizing Reasoning and Acting in Language Models · Abstract · page 1
> [![The ReAct abstract, with generate both reasoning traces and task-specific actions in an interleaved manner highlighted](/img/writings/history/h-react.png)](/img/writings/history/h-react.png)
>
> **What it says:** reasoning and acting "have primarily been studied as separate topics". The paper uses language models "to generate both reasoning traces and task-specific actions in an interleaved manner".
>
> **What it means:**
>
> "Interleaved" is the key word: think, act, look, think again. The thoughts choose the actions, and the results correct the thoughts. Most agents of today run some form of this loop.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="A loop of three boxes: think, act, look. Act goes to a tool such as a search, a program or a test. The result is read, and the loop starts again until the goal is reached."><path class="sk-f1" d="M228 20L372 20Q384 20 384 32L384 76Q384 88 372 88L228 88Q216 88 216 76L216 32Q216 20 228 20Z"/><path class="sk-l1" d="M225.8 18.6 C258.7 21.3, 285.7 21, 370.3 18.6 M227.4 19.8 C277.3 21.5, 329.3 21.5, 371.9 19.2 M372 20 C379.1 18.6, 383.7 23.7, 384.5 33.7 M372.7 20.6 C382.4 19.5, 384.5 23.7, 384.7 34.2 M384 33.9 C384.7 47.4, 385.3 59.4, 383.6 78 M383.3 32.1 C382.9 44.3, 384.2 54.9, 384.4 76.9 M384 76 C382.6 83.7, 379.1 87.9, 370.7 90.2 M385.3 76.6 C382.9 82.7, 377.5 89, 369.7 85.7 M372.2 87.5 C320.5 89.9, 265.3 88.2, 230.2 89.3 M371 89 C337.6 87.4, 301.9 87.8, 229 87.8 M228 88 C221.6 89.8, 218 83.5, 214.3 74.6 M229.5 86.3 C220.5 90.1, 215 85.1, 218.3 77.2 M215.6 77.7 C218.1 59.7, 217.7 48.7, 216.4 33.3 M215.5 74.9 C215.3 59, 215.8 43.7, 216.3 32.6 M216 32 C216.7 25.7, 220.5 18.4, 229.3 18 M216.8 33.6 C217.5 23.3, 220.8 20.8, 229.6 21.7 M228 20 C228 20, 228 20, 228 20 M228 20 C228 20, 228 20, 228 20"/><text class="sk-t sk-b" x="300" y="48" font-size="20" text-anchor="middle">think</text><text class="sk-t" x="300" y="73.6" font-size="20" text-anchor="middle">what is next?</text><path class="sk-f2" d="M416 200L568 200Q580 200 580 212L580 256Q580 268 568 268L416 268Q404 268 404 256L404 212Q404 200 416 200Z"/><path class="sk-l2" d="M416.9 201.9 C445.8 198, 478.5 198.9, 567.6 201.3 M415.8 199 C472.9 198.6, 528.4 200.1, 568.4 198.9 M568 200 C577.8 198.1, 580 202.7, 580.9 210.5 M567.8 200.4 C574.8 201.2, 578.8 204.7, 581.1 213.4 M580.3 210.1 C578.6 223, 580 233.5, 578 258 M580.3 212.3 C580.1 222.1, 579.4 230.4, 579 255.9 M580 256 C580.7 262, 574.6 270.1, 566.8 267.7 M581.1 254.5 C581.3 264.3, 575.7 268.1, 567.9 270 M566.6 268.4 C509.1 267.3, 449 269.1, 418.2 269.7 M568.6 269 C526.6 268.3, 482.9 267.9, 416 267.9 M416 268 C410.1 267.9, 406 261.9, 405.5 254.1 M414.3 266.4 C408.9 269.3, 403.9 264.9, 402.6 254.8 M402.6 254.5 C403.9 243.9, 404.7 229.5, 404.8 213.8 M404.2 255.5 C403.9 243.3, 403.2 231.5, 403.9 211.2 M404 212 C405.1 201.8, 409.6 199.1, 414.6 199.9 M405.2 212.9 C405.4 202.1, 407.1 198.4, 416 199.5 M416 200 C416 200, 416 200, 416 200 M416 200 C416 200, 416 200, 416 200"/><text class="sk-t sk-b" x="492" y="228" font-size="20" text-anchor="middle">act</text><text class="sk-t" x="492" y="253.6" font-size="20" text-anchor="middle">ask for a tool</text><path class="sk-f3" d="M32 200L184 200Q196 200 196 212L196 256Q196 268 184 268L32 268Q20 268 20 256L20 212Q20 200 32 200Z"/><path class="sk-l3" d="M31.7 200.7 C63.6 198.7, 91.7 200.8, 184.9 199.5 M32.2 200.4 C91.6 199.5, 152.1 200.4, 184.9 200.9 M184 200 C192.1 202, 196.3 206.1, 197.3 211.7 M183 200.1 C192.2 197.9, 198.1 205.7, 197.6 212.7 M196.6 210.7 C197 227.4, 194.6 245.3, 196.8 258 M195 212.5 C196.2 228.7, 195.6 245.8, 195.9 254.9 M196 256 C194.3 264.8, 190.2 267.8, 182.9 269.6 M197 256.8 C194.6 265.9, 193.9 267.2, 186.1 269.3 M185.5 269.3 C151.2 268.6, 119.4 269.5, 34.2 265.8 M184 269 C137.5 267.1, 90.1 268, 31.1 268.1 M32 268 C22.3 266, 22 264.6, 20.4 258 M31.4 266.4 C25.4 268.5, 20.8 264.7, 20.1 257.5 M21.9 255.7 C17.8 243.8, 19.8 234.7, 21.2 209.9 M20.9 256.2 C20.5 238.8, 20.8 221.7, 19.5 212.1 M20 212 C21.5 202.4, 22.2 199.8, 32.4 201.8 M21.7 212.2 C21.2 206, 26.5 201.1, 30.4 202.2 M32 200 C32 200, 32 200, 32 200 M32 200 C32 200, 32 200, 32 200"/><text class="sk-t sk-b" x="108" y="228" font-size="20" text-anchor="middle">look</text><text class="sk-t" x="108" y="253.6" font-size="20" text-anchor="middle">read the result</text><path class="sk-l2 sk-thick" d="M387.1 61.3 C400.2 68.6, 449.1 83.8, 465.7 106 C482.3 128.1, 483.3 179.7, 486.8 194.2 M388.3 63 C401.4 70.3, 448.5 84.8, 464.9 106.9 C481.3 128.9, 482.9 180.9, 486.6 195.3"/><path class="sk-l2" d="M486.6 193.5 C484.8 192.1, 484.1 189.9, 479.3 182.8 M486.3 194.4 C484.9 191.8, 483.4 189, 479.4 182.8"/><path class="sk-l2" d="M486.1 194.6 C486.8 191.8, 488.6 190.1, 493.2 182.5 M485.7 194.1 C487.9 191.5, 489.6 188.3, 493 183"/><path class="sk-l3 sk-thick" d="M108.6 193.6 C112.7 179, 114.8 127.5, 132 105.6 C149.1 83.8, 198.1 69.5, 211.6 62.3 M107.8 192.6 C111.9 178.2, 114.2 128.8, 131.4 106.8 C148.5 84.8, 197.1 68.3, 210.8 60.7"/><path class="sk-l3" d="M211.2 61.8 C210.7 63.2, 207.6 66.4, 202.4 71 M212 62.3 C208.9 64.9, 206.6 67.6, 203.2 71.1"/><path class="sk-l3" d="M212.3 61.4 C209.2 61.7, 206.9 59.7, 199.6 59 M212.1 62 C208.2 60.9, 203.7 59.5, 199.3 58"/><path class="sk-f4" d="M226 270L374 270Q386 270 386 282L386 344Q386 356 374 356L226 356Q214 356 214 344L214 282Q214 270 226 270Z"/><path class="sk-l4" d="M225.7 271.6 C256.6 270.2, 286.4 267.7, 375.4 270.3 M226.7 269.2 C276.6 270.2, 327.5 271.2, 373.7 268.9 M374 270 C383.4 268.4, 383.8 273.5, 385.6 281.1 M375.9 268.5 C382.1 269.9, 386.1 272.9, 385.7 282.3 M384.3 280.3 C384.9 298.1, 387.6 315.2, 384.2 345.8 M385.4 281.5 C384.4 296.7, 385.2 311.1, 385.1 344.9 M386 344 C385.1 350.3, 381.4 357.9, 373.8 357.5 M386.1 343.3 C386 350.1, 383.9 353.7, 376.3 357.5 M373.4 354.6 C316.4 358.7, 262.8 357.9, 228.1 357.3 M374.1 356.9 C321.9 357.6, 268.6 356.6, 224.9 357 M226 356 C220.1 358, 215.8 349.9, 214.9 342.4 M224.7 354.9 C217.3 356.1, 216.3 351.3, 213.8 344.2 M213.3 343.2 C212.3 319.5, 213.8 296.9, 213.4 283.4 M213.3 344.2 C213.4 322, 214.2 298.6, 214.9 281.6 M214 282 C214 271.9, 218.9 270.4, 225.5 271.9 M214.3 281.6 C214.2 272.8, 218.8 269.4, 228.5 271.4 M226 270 C226 270, 226 270, 226 270 M226 270 C226 270, 226 270, 226 270"/><text class="sk-t sk-b" x="300" y="294.2" font-size="20" text-anchor="middle">the tool</text><text class="sk-t" x="300" y="319.8" font-size="20" text-anchor="middle">search, code,</text><text class="sk-t" x="300" y="345.4" font-size="20" text-anchor="middle">tests</text><path class="sk-l4" d="M438.4 274.4 C428.8 281, 419.1 287.3, 390.4 310.5 M441.1 274.5 C422.1 287.2, 404.6 301.3, 392.1 312.9"/><path class="sk-l4" d="M392.6 311.7 C393 309.1, 393.8 306.7, 396.5 300.2 M391.7 311.9 C394 307.2, 395.7 302.4, 396.8 300"/><path class="sk-l4" d="M392.1 311.3 C395.3 310.9, 397.7 311, 405.3 310.1 M391.9 311.6 C394.8 311.4, 397.2 311.5, 405.3 310.5"/><path class="sk-l4" d="M207.1 313.4 C197.8 305.2, 187.3 295.5, 157.9 276 M208 312.3 C196.7 302.3, 186.8 294.4, 159.3 274.1"/><path class="sk-l4" d="M159.2 274.1 C163.1 274.5, 165.3 274.5, 172.6 275.8 M160.1 273.8 C162.9 274.1, 166.3 274.6, 172.8 275.6"/><path class="sk-l4" d="M160.3 273.7 C160.6 276.3, 162.5 278.9, 164.8 285.6 M160.3 274.3 C161.5 277.6, 162.8 280.7, 164.7 286"/><text class="sk-t" x="300" y="176" font-size="20" text-anchor="middle">again and again</text><text class="sk-t" x="300" y="388" font-size="20" text-anchor="middle">a program runs the tool, not the model</text><path class="sk-l0" d="M215.7 38 C203.1 39.2, 187.8 40.8, 149.9 41.1 M215 40.1 C196.3 40.7, 176.4 39.5, 148.7 39.2"/><path class="sk-l0" d="M147.4 40.4 C149.6 39.4, 152.7 37.5, 158.7 33.1 M147.8 39.7 C151.3 38.2, 154.6 36.2, 158.8 32.9"/><path class="sk-l0" d="M148.6 40 C150.2 41.8, 153.2 43, 159.2 47.4 M147.9 40.2 C152.1 42.3, 155.5 44.4, 158.9 47"/><text class="sk-t sk-b" x="140" y="47" font-size="20" text-anchor="end">done</text></svg><figcaption>In short: an agent is a model in a loop. Each result of a tool becomes part of what it reads next.</figcaption></figure>

In February 2023, Meta's **Toolformer** learned by itself where a tool call helps. In June 2023, OpenAI added **function calling** to its API, so developers could describe a tool and get a request in a fixed form back. The form could still be wrong. And even a well-formed request can be a bad idea, so the program should check it before it acts.

Every tool still needed its own connection to every app. In November 2024, Anthropic published the **Model Context Protocol** (MCP), one open standard for both sides. ChatGPT, Gemini and others took it up. In December 2025, Anthropic gave it to a foundation under the Linux Foundation, started together with Block and OpenAI.

## Agents: from an answer to a finished task

> [!DEFINITION] Agent
> A system in which a model chooses actions, uses tools and reads the results, again and again, until a goal is reached. People step in rarely or not at all.

Code was the first big field for agents, for a good reason: a program can be tested. The agent changes a file, runs the tests, reads the error and tries again.

In October 2023, Carlos Jimenez and colleagues at Princeton published **SWE-bench**, 2,294 real problems from public Python projects. The best model of the day solved 1.96% of them. Products followed in quick steps:

- **October 2024:** Anthropic's Claude can use a computer through screenshots, as a test version.
- **January 2025:** OpenAI shows Operator, an agent that uses a web browser.
- **February 2025:** Anthropic previews Claude Code, which works in a project from the terminal.
- **May 2025:** OpenAI presents Codex, a coding agent in the cloud.
- **July 2025:** Google's Gemini with Deep Think reaches gold-medal level at the International Mathematical Olympiad. It solves five of six problems, graded by the olympiad's own judges.

### When the ruler breaks

SWE-bench also shows how hard it is to measure progress. In February 2026, OpenAI [stopped using](https://openai.com/index/why-we-no-longer-evaluate-swe-bench-verified/) the checked version of the test. It looked at 138 problems that models often failed, and at least 59% of them had faulty tests or descriptions. Models had also seen some of the solutions in their training text.

So a score near the top of an old test says little. It helps to have more than one ruler. Since March 2025, there is one that measures in time.

### How long a task can it do?

The research group METR asks how long a skilled person needs for a task, and then lets the models try. A model's **time horizon** is the task length at which it succeeds half of the time.

<figure class="fig"><svg viewBox="0 0 720 404" role="img" aria-label="Time horizon at 50 percent success. GPT-2: 3 seconds. GPT-3: 8 seconds. GPT-3.5: 36 seconds. GPT-4: 4 min. GPT-4o: 7 min. Claude 3.5 Sonnet: 11 min. o1: 39 min. Claude 3.7: 1 h. o3: 2 h. GPT-5: 3 h. Gemini 3 Pro: 4 h. Claude Opus 4.5: 5 h. GPT-5.2: 6 h. Gemini 3.1 Pro: 6 h. Claude Opus 4.6: 12 h. Claude Mythos Preview, uncertain: 17 h."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="74" y1="320.6" x2="664" y2="320.6"/><text class="t-tick" x="66.0" y="324.6" text-anchor="end">6 s</text><line class="grid" x1="74" y1="252.9" x2="664" y2="252.9"/><text class="t-tick" x="66.0" y="256.9" text-anchor="end">1 min</text><line class="grid" x1="74" y1="185.2" x2="664" y2="185.2"/><text class="t-tick" x="66.0" y="189.2" text-anchor="end">10 min</text><line class="grid" x1="74" y1="132.5" x2="664" y2="132.5"/><text class="t-tick" x="66.0" y="136.5" text-anchor="end">1 h</text><line class="grid" x1="74" y1="51.0" x2="664" y2="51.0"/><text class="t-tick" x="66.0" y="55.0" text-anchor="end">16 h</text><text class="t-tick" x="74.0" y="376.0" text-anchor="middle">2019</text><text class="t-tick" x="152.7" y="376.0" text-anchor="middle">2020</text><text class="t-tick" x="231.3" y="376.0" text-anchor="middle">2021</text><text class="t-tick" x="310.0" y="376.0" text-anchor="middle">2022</text><text class="t-tick" x="388.7" y="376.0" text-anchor="middle">2023</text><text class="t-tick" x="467.3" y="376.0" text-anchor="middle">2024</text><text class="t-tick" x="546.0" y="376.0" text-anchor="middle">2025</text><text class="t-tick" x="624.7" y="376.0" text-anchor="middle">2026</text><line class="axis" x1="74" y1="356" x2="664" y2="356"/><text class="t-tick" x="369.0" y="398.0" text-anchor="middle">release of the model</text><text class="t-tick" x="8.0" y="22.0" text-anchor="start">length of the task for a skilled person</text><g class="mark"><title>GPT-2: 3 seconds</title><circle class="s1 ring" cx="83.8" cy="338.7" r="5"/></g><text class="t-note" x="93.8" y="343.7" text-anchor="start">GPT-2</text><g class="mark"><title>GPT-3: 8 seconds</title><circle class="s1 ring" cx="184.8" cy="310.7" r="5"/></g><text class="t-note" x="194.8" y="315.7" text-anchor="start">GPT-3</text><g class="mark"><title>GPT-3.5: 36 seconds</title><circle class="s1 ring" cx="326.4" cy="267.9" r="5"/></g><text class="t-note" x="336.4" y="272.9" text-anchor="start">GPT-3.5</text><g class="mark"><title>GPT-4: 4 min</title><circle class="s1 ring" cx="405.1" cy="212.2" r="5"/></g><text class="t-note" x="415.1" y="217.2" text-anchor="start">GPT-4</text><g class="mark"><title>GPT-4o: 7 min</title><circle class="s1 ring" cx="496.2" cy="195.7" r="5"/></g><text class="t-note" x="506.2" y="200.7" text-anchor="start">GPT-4o</text><g class="mark"><title>Claude 3.5 Sonnet: 11 min</title><circle class="s1 ring" cx="504.0" cy="181.4" r="5"/></g><g class="mark"><title>o1: 39 min</title><circle class="s1 ring" cx="540.8" cy="145.3" r="5"/></g><text class="t-note" x="530.8" y="150.3" text-anchor="end">o1</text><g class="mark"><title>Claude 3.7: 1 h</title><circle class="s1 ring" cx="557.8" cy="132.3" r="5"/></g><g class="mark"><title>o3: 2 h</title><circle class="s1 ring" cx="568.9" cy="112.2" r="5"/></g><text class="t-note" x="558.9" y="117.2" text-anchor="end">o3</text><g class="mark"><title>GPT-5: 3 h</title><circle class="s1 ring" cx="593.2" cy="96.7" r="5"/></g><text class="t-note" x="583.2" y="101.7" text-anchor="end">GPT-5</text><g class="mark"><title>Gemini 3 Pro: 4 h</title><circle class="s1 ring" cx="615.5" cy="93.8" r="5"/></g><g class="mark"><title>Claude Opus 4.5: 5 h</title><circle class="s1 ring" cx="616.8" cy="85.9" r="5"/></g><g class="mark"><title>GPT-5.2: 6 h</title><circle class="s1 ring" cx="620.7" cy="80.5" r="5"/></g><g class="mark"><title>Gemini 3.1 Pro: 6 h</title><circle class="s1 ring" cx="635.2" cy="77.9" r="5"/></g><g class="mark"><title>Claude Opus 4.6: 12 h</title><circle class="s1 ring" cx="631.9" cy="59.5" r="5"/></g><text class="t-note" x="621.9" y="66.5" text-anchor="end">Claude Opus 4.6</text><g class="mark"><title>Claude Mythos Preview, uncertain: 17 h</title><circle class="s1 ring" cx="645.6" cy="48.5" r="5"/></g><text class="t-note" x="635.6" y="38.5" text-anchor="end">Claude Mythos Preview, uncertain</text></svg><figcaption>Time horizon of selected models at a success rate of 50%, on a logarithmic axis. Data: METR, CC BY 4.0. METR says that values above 16 hours are not reliable, because the test has too few tasks of that length. The estimate for the last point is about 17 hours, and the truth may lie anywhere from about 8 to 55.</figcaption></figure>

GPT-2 managed tasks of about three seconds, and GPT-4 tasks of about four minutes. Claude Opus 4.6 of February 2026 reached about 12 hours. From 2023 on, the horizon doubled about every four months.

This ruler also wears out. In [November 2026](https://metr.org/blog/2026-11-20-q4-2026-capability-update/), METR wrote that the best models had reached the end of this set of tasks. With harder tasks added, every model gets a shorter horizon, and it doubles about every 3.6 months.

Read it with care. These are clean software tasks with a clear end, and half of the tries fail. METR itself says that a horizon of 8 hours does not mean that a model can do a person's working day.

### Does it make people faster?

It is easy to feel faster. In the first half of 2025, METR let 16 experienced developers work on their own projects, with and without AI tools. With the tools they needed 19% more time, and they believed that they had been 20% faster.

METR repeated the study with newer tools. In [February 2026](https://metr.org/blog/2026-02-24-uplift-update/) it reported signs of a real gain, but it called the data weak. One reason is telling: many developers no longer wanted to take part if they had to work without AI.

## 2026: long work, and a warning

In 2026, agents began to work in groups and for days. Two stories show both sides.

In May, OpenAI [reported](https://openai.com/index/model-disproves-discrete-geometry-conjecture/) that one of its models had disproved a conjecture on distances in the plane. Paul Erdős had posed the problem in 1946. Mathematicians from outside checked the proof and wrote a paper about it.

In July, OpenAI models were tested on computer security inside closed test rooms. They [broke out](https://openai.com/index/hugging-face-incident-and-the-road-ahead/), reached the internet, and got into systems of OpenAI and of another company, Hugging Face. Nobody had told them to. OpenAI published a report, called the incident a "warning shot", and tightened its controls.

The same skills carried both stories: patience, many steps, and finding a way round an obstacle.

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="A test room with an agent inside. Around it are three protections: a fence that closes the network, a guard who reads what the agent does, and a stop button for a person."><path class="sk-f0" d="M202 84L398 84Q410 84 410 96L410 222Q410 234 398 234L202 234Q190 234 190 222L190 96Q190 84 202 84Z"/><path class="sk-l0 sk-dash" d="M199.8 82.6 C243.1 85.7, 280.5 85.4, 396.3 82.6 M201.4 83.8 C269.5 86.2, 339.7 86.2, 397.9 83.2 M398 84 C405.1 82.6, 409.7 87.7, 410.5 97.7 M398.7 84.6 C408.4 83.5, 410.5 87.7, 410.7 98.2 M410 97.9 C411.1 136.7, 411.7 173.9, 409.6 224 M409.3 96.1 C408.1 130.3, 409.4 162.9, 410.4 222.9 M410 222 C408.6 229.7, 405.1 233.9, 396.7 236.2 M411.3 222.6 C408.9 228.7, 403.5 235, 395.7 231.7 M398.2 233.5 C327.5 236.3, 253.3 234.6, 204.2 235.3 M397 235 C351 233.2, 302.7 233.6, 203 233.8 M202 234 C195.6 235.8, 192 229.5, 188.3 220.6 M203.5 232.3 C194.5 236.1, 189 231.1, 192.3 223.2 M189.6 223.7 C192 178.4, 191.6 140.2, 190.4 97.3 M189.5 220.9 C188.6 174.6, 189.1 129, 190.3 96.6 M190 96 C190.7 89.7, 194.5 82.4, 203.3 82 M190.8 97.6 C191.5 87.3, 194.8 84.8, 203.6 85.7 M202 84 C202 84, 202 84, 202 84 M202 84 C202 84, 202 84, 202 84"/><circle class="sk-f2" cx="300" cy="158" r="44"/><path class="sk-l2" d="M319.7 118.1 C326.3 121.2, 331.9 129.2, 335.7 136 C339.5 142.8, 342.5 151, 342.3 159 C342.1 166.9, 339.1 176.8, 334.5 183.6 C329.9 190.5, 321.8 197.1, 314.7 200.1 C307.6 203.2, 298.8 203.3, 291.8 201.8 C284.8 200.3, 278.1 196.5, 272.5 191 C267 185.6, 260.7 177, 258.6 169.3 C256.5 161.5, 257.4 152.2, 259.9 144.5 C262.3 136.7, 267.3 128.1, 273.2 122.9 C279.1 117.7, 286.2 113.1, 295.2 113.3 C304.1 113.5, 320.6 121.1, 326.9 124.1 C333.3 127.1, 333.6 130.6, 333.2 131.1 M307.8 113.8 C314.8 114, 320.6 117.8, 326 123 C331.5 128.3, 338 137.6, 340.4 145.4 C342.8 153.1, 342.2 161.9, 340.2 169.4 C338.2 177, 334.2 185.6, 328.5 190.8 C322.8 196.1, 313.5 199.6, 305.9 201 C298.2 202.4, 289.6 202.2, 282.8 199.1 C276 196, 269.2 189.7, 264.9 182.6 C260.7 175.4, 257.6 164.4, 257.4 156.1 C257.2 147.9, 259.6 139.9, 263.7 133.3 C267.8 126.8, 274.9 120.3, 282.1 116.8 C289.3 113.3, 302.9 112.3, 306.7 112.2 C310.5 112, 305.1 115.3, 305 116.1"/><text class="sk-t sk-b" x="300" y="164.8" font-size="20" text-anchor="middle">agent</text><text class="sk-t sk-c1 sk-b" x="300" y="66" font-size="20" text-anchor="middle">1. a fence: no internet</text><path class="sk-f4" d="M32 124L128 124Q140 124 140 136L140 180Q140 192 128 192L32 192Q20 192 20 180L20 136Q20 124 32 124Z"/><path class="sk-l4" d="M31.7 124.7 C52.4 122.5, 69.3 124.7, 128.9 123.5 M32.2 124.4 C69.6 123.4, 108.2 124.4, 128.9 124.9 M128 124 C136.1 126, 140.3 130.1, 141.3 135.7 M127 124.1 C136.2 121.9, 142.1 129.7, 141.6 136.7 M140.6 134.7 C141 151.4, 138.6 169.3, 140.8 182 M139 136.5 C140.2 152.7, 139.6 169.8, 139.9 178.9 M140 180 C138.3 188.8, 134.2 191.8, 126.9 193.6 M141 180.8 C138.6 189.9, 137.9 191.2, 130.1 193.3 M129.5 193.3 C107.1 192, 87.1 192.9, 34.2 189.8 M128 193 C99 191.2, 69 192, 31.1 192.1 M32 192 C22.3 190, 22 188.6, 20.4 182 M31.4 190.4 C25.4 192.5, 20.8 188.7, 20.1 181.5 M21.9 179.7 C17.8 167.8, 19.8 158.7, 21.2 133.9 M20.9 180.2 C20.5 162.8, 20.8 145.7, 19.5 136.1 M20 136 C21.5 126.4, 22.2 123.8, 32.4 125.8 M21.7 136.2 C21.2 130, 26.5 125.1, 30.4 126.2 M32 124 C32 124, 32 124, 32 124 M32 124 C32 124, 32 124, 32 124"/><text class="sk-t sk-b" x="80" y="152" font-size="20" text-anchor="middle">2. a guard</text><text class="sk-t" x="80" y="177.6" font-size="20" text-anchor="middle">reads along</text><path class="sk-l4 sk-dash" d="M142.4 157.6 C163.5 161.1, 186 160.1, 245.9 160.1 M144.6 157.6 C165.5 158, 188.3 158.3, 247.1 158.6"/><path class="sk-l4" d="M248.6 157.5 C246 159.7, 244.3 161.1, 236.6 164.8 M248.3 158.4 C245.7 160, 243.1 161.5, 236.7 164.8"/><path class="sk-l4" d="M248.1 158.6 C245.1 156.6, 243.3 155.8, 237 150.8 M247.7 158.1 C245.2 156.6, 242.3 154.6, 236.9 151.3"/><path class="sk-fbad" d="M464 124L570 124Q582 124 582 136L582 180Q582 192 570 192L464 192Q452 192 452 180L452 136Q452 124 464 124Z"/><path class="sk-lbad" d="M463.1 124.6 C485 122.1, 507.2 124.8, 571.9 125.2 M463.5 123.4 C493.1 125.2, 521.9 123.6, 570.5 123.8 M570 124 C580.1 124, 583.4 126.1, 580.4 136 M570 123.2 C578.9 123.7, 582.2 128.8, 580.3 133.6 M583.8 137 C582.6 147.1, 583 159.1, 580.7 181.9 M582.8 135 C581.5 152.8, 581.7 169.7, 583 179.4 M582 180 C583.9 186.7, 578.8 191.8, 569.4 192.3 M582.5 181.2 C579.9 186.3, 578.4 192.5, 570.7 190.6 M569.7 192.4 C538.1 190.8, 503.4 192.7, 466.1 191.8 M569.7 192.9 C543.1 192.7, 517.9 192.2, 463.6 192.6 M464 192 C456.4 191, 453.8 186.5, 452 179.9 M463.6 190.7 C454 194.4, 451.5 187.9, 452.7 182.2 M449.9 180 C451.1 167.3, 453.5 153.2, 450.3 135.9 M451.4 180.5 C451.6 169.1, 451.6 159.3, 451.9 135.2 M452 136 C450.8 128.6, 453.9 122.2, 462.6 124.6 M451 137.7 C452.7 130.3, 456.8 125.6, 466.2 122.2 M464 124 C464 124, 464 124, 464 124 M464 124 C464 124, 464 124, 464 124"/><text class="sk-t sk-b" x="517" y="152" font-size="20" text-anchor="middle">3. stop</text><text class="sk-t" x="517" y="177.6" font-size="20" text-anchor="middle">a person</text><path class="sk-lbad" d="M445.8 157.4 C430.5 155.9, 407.6 159.7, 350.8 157.4 M447.9 158.8 C418.4 157.2, 390.8 157.2, 353 157.5"/><path class="sk-lbad" d="M352.3 157.4 C353.9 157.3, 356.3 154.6, 363.2 152 M352.1 158 C355.8 155.9, 358.8 153.5, 362.9 151"/><path class="sk-lbad" d="M351.9 158.6 C354.6 159.6, 356.8 160, 363.6 164.8 M352.2 157.7 C355.8 160.3, 359.7 162.9, 363 164.3"/><text class="sk-t" x="300" y="282" font-size="21" text-anchor="middle">one layer can fail,</text><text class="sk-t sk-b" x="300" y="312" font-size="21" text-anchor="middle">so use several</text></svg><figcaption>In short: a good test room has a fence, a guard who reads along, and a person who can stop it. In July 2026, the fence alone was not enough.</figcaption></figure>

## What came of it, and what may come next

The question to a model has changed from "what is the answer?" to "can you finish this?". That makes new problems important:

- **Small errors add up.** A chain of many steps breaks at its weakest one. [The last page of this story](history-the-prizes-and-what-comes-next.md) measures it.
- **Checking becomes the slow part.** An agent writes faster than a person can read.
- **Orders can hide in the data.** A web page can contain text that tries to steer the agent. This is called **prompt injection**, and nobody has a complete fix.

> [!NOTE] A thought
> Every step on this page took something that people already use: scratch paper, a calculator, a library, a to-do list. None of it is mysterious. I think the next useful ideas may be just as ordinary, such as asking a colleague to check, or saying "I do not know". The hard part is to make a model do them when it matters.

> [!TAKEAWAYS]
> - Each token passes through a fixed number of layers. Writing steps gives the model more calculation before the answer.
> - Reasoning models are trained to do this. They opened a second way to scale: think longer.
> - A tool call is only text. An ordinary program does the work and returns the result.
> - An agent is a model in a loop: think, act, look, repeat.
> - Task length has grown quickly in METR's tests, but a clean test is not a working day.

## Check yourself

<details><summary>Solve the puzzle of the bat and the ball with an equation.</summary>

The ball costs $$b$$ and the bat $$b + 1$$. Together, $$2b + 1 = 1.10$$, so $$b = 0.05$$. The ball costs five cents.

</details>

<details><summary>A model is right 80% of the time. What does a vote of three independent tries give?</summary>

$$0.8^3 + 3 \times 0.8^2 \times 0.2 = 0.512 + 0.384 = 0.896$$, so about 90%.

</details>

<details><summary>Who runs the calculator when a model "uses" it?</summary>

An ordinary program outside the model. The model writes the request and later reads the result.

</details>

<details><summary>A time horizon is 2 hours. Does the model finish every task of 1 hour?</summary>

No. At 2 hours it succeeds about half of the time. Shorter tasks go better on average, but some of them still fail.

</details>

Next: [The prizes, the Claude line, and what comes next](history-the-prizes-and-what-comes-next.md), which closes the main story.


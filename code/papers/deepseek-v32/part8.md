---
title: "Thinking with Tools: When to Keep the Notes"
description: "A model that calls tools must decide what to do with its old thoughts. The rule of V3.2, drawn step by step and run with DeepSeek's own code."
part: 8
covers: "§3.2, §3.2.1, Figure 4"
date: 2027-01-01
tags: [deepseek, agents, tool-calling, reasoning, llm]
---

A model gets a question and makes a plan with two tool calls. The first result arrives. But the plan is no longer in the text that the model reads next. So it must think the whole problem through again.

Early reasoning models worked like this when they used tools. DeepSeek-V3.2 changes one rule about these old thoughts. Think of them as the model's notes. This page shows the rule, what it can save, and the place where it still fails.

## What is a tool call?

A language model can only write text. It cannot open a diary or look into a teapot. But it can write a **request**, and a normal program can do the work.

In [Part 1](part-1-the-big-idea.md), Mira hid her silver key in the blue teapot. Now she asks a model: "I hid my silver key on Monday. Where did I put it, and is it still there?" The model has two tools. `read_diary(day)` reads one day of her diary. `look_in(place)` opens one place in the house. The diary can tell where the key went. Only a look can tell if it is still there.

{{FIG:rk8_call|The model never touches the diary. It writes a request, a program runs it, and the answer is added to the text.}}

In our notes we write such a request as `read_diary("Monday")`.

<details><summary>The real form of this request in V3.2, made by DeepSeek's own code</summary>

```
<｜DSML｜function_calls>
<｜DSML｜invoke name="read_diary">
<｜DSML｜parameter name="day" string="true">Monday</｜DSML｜parameter>
</｜DSML｜invoke>
</｜DSML｜function_calls><｜end▁of▁sentence｜>
```

You do not have to learn this form. The server writes and reads it for you.

</details>

Between two calls the model may also think. So one question becomes a chain: think, call, result, think, call, result, think, answer. Keep three words apart:

| Word | Who sends it | Example |
|---|---|---|
| **user message** | Mira | "Where did I put it?" |
| **tool call** | the model | `read_diary("Monday")` |
| **model request** | the program | the whole talk so far, sent to the model for its next reply |

One fact explains the rest of this page. **The model has no memory between model requests.** One reply can hold several tool calls. When all their results are back, the program sends the whole text again. What is not in that text does not exist for the model.

> [!PAPER] · §3.2.1 · page 9
> [![The aim: thinking inside tool calls](/img/papers/deepseek-v32/p8-aim.png)](/img/papers/deepseek-v32/p8-aim.png)
>
> **What it says:** Thinking helps a model "solve complex problems", so "we aim to integrate thinking capabilities into tool-calling scenarios".
>
> **What it means:**
>
> In V3.1, the [model card](https://huggingface.co/deepseek-ai/DeepSeek-V3.1) allowed normal tool calls only with thinking turned off. One special format for a search agent was the exception. V3.2 makes the mix a general feature. The [launch note](https://api-docs.deepseek.com/news/news251201) calls V3.2 "our first model to integrate thinking directly into tool-use".

## The old rule throws the notes away {§3.2.1}

What should happen to old thoughts? DeepSeek-R1 had a rule for that, made for chats. DeepSeek first tried the same rule in a model that calls tools.

> [!PAPER] · §3.2.1 · page 9
> [![The R1 strategy wastes tokens with tools](/img/papers/deepseek-v32/p8-r1-rule.png)](/img/papers/deepseek-v32/p8-r1-rule.png)
>
> **What it says:** R1's strategy is "discarding reasoning content upon the arrival of the second round of messages". It "forces the model to redundantly re-reason through the entire problem for each subsequent tool call".
>
> **What it means:**
>
> For a chat, R1's rule is sensible. You ask, it thinks, it answers, and you ask something else. The old thoughts are long, and the answer already holds what matters.
>
> With tools, the "second round" is often no new question. It is only the result of a tool. The model is still in the middle of its plan, and the plan is gone.

{{FIG:rk8_desk|The same question under two rules. On the left the plan is written twice. On the right the second thought is short.}}

## The new rule {§3.2.1}

> [!PAPER] · §3.2.1 · page 9
> [![The two rules of context management](/img/papers/deepseek-v32/p8-two-rules.png)](/img/papers/deepseek-v32/p8-two-rules.png)
>
> **What it says:** Reasoning "is discarded only when a new user message is introduced". And when it is removed, "the history of tool calls and their results remains preserved".
>
> **What it means:**
>
> When a tool replies, keep the earlier thoughts. When the user writes again, remove those thoughts. The tool calls and their results stay in both cases.
>
> Why keep the results? A tool call can be slow or cost money. With the result in the text, nobody has to make the same call twice.

Now follow Mira's question through four requests. We number them as the paper does: 1.3 means question 1, third request.

{{FIG:turns|Every column is the text that the model reads at one request. Under the V3.2 rule, the thoughts stay until question 2 arrives. Calls and results stay under both rules.}}

> [!PAPER] · Figure 4 · page 9
> [![Figure 4: what the model reads and writes in turns 1.1, 1.2, 1.3 and 2.1](/img/papers/deepseek-v32/p8-figure4.png)](/img/papers/deepseek-v32/p8-figure4.png)
>
> **What it says:** "Thinking retention mechanism in tool-calling scenarios."
>
> **What it means:**
>
> Each column is one request. The upper box is what goes in, and the lower box is what the model writes. Dark blue is thinking.
>
> Read turn 1.3. Its input holds "Thinking 1.1" and "Thinking 1.2". Now jump over the dotted line to turn 2.1. All dark blocks have gone from the input, but "Tool call 1.1", "Tool result 1.1" and "Answer 1" are still there. The dotted line is the life of one question.

## Run it with DeepSeek's own code

We can check the rule. DeepSeek published the code that turns a conversation into the model's text, in the [encoding folder](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/main/encoding) of V3.2. It needs no model and no GPU.

The rule is one comparison. `index` is the position of the message that the code looks at. `last_user_idx` is the position of the last message from the user. (In the code, a message with the role `developer` counts as well. But the released code stops with an error if a user message comes after it. Our talk has none.)

```python
        if thinking_mode == "thinking" and index > last_user_idx:
            assert reasoning_content or tool_calls, f"ThinkingMode: {thinking_mode}, ..."
            thinking_part = thinking_template.format(reasoning_content=reasoning_content or "") + thinking_end_token
```

A thought that comes **after** the last user message is printed. An older one is not. (We shortened the error text.)

We gave it Mira's talk. No model wrote the thoughts in it. We typed them, each with a mark such as THOUGHT-1, so we can search for it in the result:

[![Terminal: thoughts kept and dropped at each request, for three ways to encode the talk](/img/papers/deepseek-v32/v32_part8_encode-run.png)](/img/papers/deepseek-v32/v32_part8_encode-run.png)

Read the first block. At request 1.3 the model sees thoughts 1 and 2. At request 2.1 all three are gone, and both tool calls are still seen. The text even gets shorter, from 572 to 542 tokens. This is Figure 4, made by the real code.

## Where the rule fails

> [!PAPER] · §3.2.1 · page 9
> [![Some agent frameworks send tool results as user messages](/img/papers/deepseek-v32/p8-frameworks.png)](/img/papers/deepseek-v32/p8-frameworks.png)
>
> **What it says:** Frameworks "such as Roo Code or Terminus, simulate tool interactions via user messages". They "may not fully benefit", so "we recommend utilizing non-thinking models" there.
>
> **What it means:**
>
> Some programs do not use the official place for a tool result. They paste it into the chat, as if the user had typed it. The rule looks only at **who** speaks, so it believes that a new question has begun. The notes are gone after every call.

The second block of the picture shows it. We sent the same results as user messages. The calls became plain text too. At request 1.2 thought 1 is gone. At request 1.3 thoughts 1 and 2 are gone. We are back at the R1 rule, and the code gave no warning.

DeepSeek said the same on launch day. Its [Chinese release note](https://api-docs.deepseek.com/zh-cn/news/news251201) says that thinking mode is not fully adapted to tools with non-standard tool calls, and names Cline and RooCode. That was December 2025, and such programs change quickly.

> [!WARNING] A common mistake
> In DeepSeek's chat API, do not send a tool's answer as a plain `user` message. Use the role `tool`, with the matching `tool_call_id`. The V3.2 code looks at the role to decide if the earlier thoughts stay.

```python
{"role": "user", "content": "Hid the key in the blue teapot."}      # looks like a new question
{"role": "tool", "content": "Hid the key in the blue teapot.", "tool_call_id": "..."}      # a result
```

The `tool_call_id` says which call this result answers. Send the model's own message back complete too, with its `reasoning_content`. DeepSeek's API checks that each call has its result, and can refuse a broken pair. Other formats have other rules. DeepSeek's [Anthropic-style API](https://api-docs.deepseek.com/guides/anthropic_api) puts a marked `tool_result` block inside a user message.

In our test, call and result were **both** plain text, and the encoding code gave no warning. We did not send this to the API, and we did not measure the quality or the cost of the answers.

## What does the rule save?

Let us count thinking tokens. We need some sizes, so we **assume** them:

| Symbol | What it is | Our assumed size |
|---|---|---|
| $$P$$ | the plan for the whole problem | 600 tokens |
| $$S$$ | one new thought for each step | 100 tokens |
| $$n$$ | the number of tool calls, one after the other | 3 in the example |

With three calls there are four requests, because the last one writes the answer. We take the paper at its word: a model without its notes thinks "through the entire problem" again. So it writes the plan and all steps so far, each time:

| Request | Notes dropped | Notes kept |
|---|---|---|
| for call 1 | $$P + S$$ | $$P + S$$ |
| for call 2 | $$P + 2S$$ | $$S$$ |
| for call 3 | $$P + 3S$$ | $$S$$ |
| for the answer | $$P + 4S$$ | $$S$$ |
| **together** | $$4P + 10S$$ | $$P + 4S$$ |

Now put in the sizes. Dropping costs $$4 \times 600 + 10 \times 100 = 3{,}400$$ tokens. Keeping costs $$600 + 4 \times 100 = 1{,}000$$. So dropping the notes takes 3.4 times as many thinking tokens. The count is ours. The paper gives no numbers here.

For any number of calls: without the notes, request $$i$$ writes $$P + iS$$. With the notes, the first request writes $$P + S$$, and each later one writes only $$S$$:

$$
W_{\text{drop}}(n) = \sum_{i=1}^{n+1} (P + iS) = (n+1)\,P + \frac{(n+1)(n+2)}{2}\,S
$$

$$
W_{\text{keep}}(n) = P + (n+1)\,S
$$

The sum $$1 + 2 + \dots + (n+1)$$ gives the fraction, as in [Part 1](part-1-the-big-idea.md).

{{FIG:written|Our count with the assumed sizes. With 10 tool calls, the model that keeps its notes writes 1,700 thinking tokens. The one that loses them writes 13,200.}}

**There is a price.** Kept thoughts must be read again at each request. In our count, every thinking token that is not written again is read one more time instead.

That can still be a good trade. At V3.2's launch, one million output tokens cost 0.42 dollars. One million input tokens cost 0.28 dollars, or 0.028 if they were **cached**. Cached means that the server has read this beginning of the text before, and can reuse its work.

So reading a cached token was 15 times cheaper than writing one. Without a cache hit it was only 1.5 times cheaper, and the server does not promise a hit. ([DeepSeek's price page](https://web.archive.org/web/20251004112357/https://api-docs.deepseek.com/quick_start/pricing) of 4 October 2025 has these prices. By [our table](/writings/deepseek-open-code-data-and-api), V3.2 kept them.)

### Does a real model think again?

The formula **assumes** that the model repeats all its earlier thoughts. A real model may write less, or more. So we tested a small one, Qwen3-0.6B. We needed a question where the model **must** ask again after the first result. So Mira buys three things, and only a tool knows the prices.

The model thinks and asks for prices. In all 21 runs that we used, it asked for all three at once. We kept only its first call and answered only that one. Then it went on twice from this same point: once with its first thoughts, once without them.

[![Terminal: thinking at turn 2 with the old thoughts kept and dropped](/img/papers/deepseek-v32/v32_part8_rethink-run.png)](/img/papers/deepseek-v32/v32_part8_rethink-run.png)

{{FIG:rethink|A line joins the two runs of one try. Most lines lean to the right. But many replies with the old thoughts never closed their thinking, so the two rows are hard to compare.}}

By our count, the median was 158 tokens with the old thoughts and 300 without. The thinking was longer without them in 17 of 21 pairs. That looks like a clear win for the rule. It is not, for three reasons:

- **The replies broke in different ways.** With the old thoughts, 16 of the 21 replies never closed their thinking. Without them, only 2 stayed open. For an open reply we counted everything except the call, and five of them then count as 0.
- **Only 5 pairs are left to compare.** In only 5 pairs did both replies close their thinking. There the medians are 225 and 226 tokens, and 3 of the 5 replies were longer without the old thoughts. That is too few to show an effect.
- **The calls were messy too.** The picture checks the first call of each reply, even one inside the thinking. It is right in 5 of 21 with the thoughts, 7 of 21 without. Ask for one clean call after closed thinking, and nothing else. Then it is 0 of 21 and 6 of 21.

So this small model cannot tell us how much the rule saves. The saving above is a calculation from assumed sizes, and the paper gives no number.

## Using DeepSeek's API today

If you call DeepSeek's API today, read its [thinking-mode guide](https://api-docs.deepseek.com/guides/thinking_mode) first. We read it on 1 January 2027, and it serves newer models. It no longer says what the paper says:

| | After a new question from the user |
|---|---|
| The paper, and the V3.2 launch note | old thoughts are removed |
| The guide today, if the request has tools | "the `reasoning_content` of all previous turns should be passed back to the API and will be concatenated into the context" |

If you leave it out, the guide says, "the API will return a 400 error". Without tools, old thoughts are ignored, as in the days of R1.

The reason sits in the [encoding folder of V4](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/encoding). With tools, "All turns retain their reasoning", because such talks "require full context". The third block of our terminal picture, with the title "V4 encoder", shows it: request 2.1 still holds all three thoughts.

So the rule changed twice:

| Rule | When are old thoughts removed? |
|---|---|
| R1 | at the next message |
| V3.2 | at the next **user** message (the released code also counts a `developer` message) |
| V4 with tools | never |

Play the three rules on Mira's talk:

{{SCENE:ds_v32_notes|The pile is the text that the model reads at each of the four requests. Blue blocks are thoughts. Under the R1 rule, each thought leaves as soon as the next message comes. Under the V3.2 rule, they leave together at question 2. With tools, V4 keeps them all. Calls and results never leave. The blocks are not drawn to scale.}}

Check the rule of the model that you use.

## Try it yourself

Put `v32_part8_encode.py` and `common.py` from the scripts below in one folder, and install one library with `pip install tokenizers`. The first run needs the Internet, because it loads DeepSeek's files. Add these lines at the end, and run it. Mira now says "Please hurry!" right after the first tool result.

```python
hurry = talk[:4] + [{'role': 'user', 'content': 'Please hurry!'}]
report('hurry', hurry, v32)
```

Before you run it, guess: is thought 1 kept or dropped? And is the tool call still seen?

<details><summary>What happens</summary>

Thought 1 is dropped. To the code, "Please hurry!" is a new user message, so the plan is thrown away in the middle of the work. The call and its result are still there.

</details>

## Check yourself

<details><summary>Why must old thoughts be sent again at all? Did the model not write them itself?</summary>

It has no memory between requests. It knows only the text that it gets with each request.

</details>

<details><summary>In Figure 4, what is missing from the input of turn 2.1, and what is still there?</summary>

All thinking is missing. The questions, the tool calls, their results and the answer are still there.

</details>

<details><summary>With two calls, a plan of 600 and steps of 100, how much thinking is written under each rule?</summary>

Dropping: 3 × 600 + 6 × 100 = 2,400 tokens. Keeping: 600 + 3 × 100 = 900 tokens.

</details>

<details><summary>Why did the framework with user messages lose the thoughts?</summary>

The code removes the **thoughts** before the last user message. Each tool result looked like a user message. The text of the calls and results stayed.

</details>

> [!TAKEAWAYS]
> - A tool call is text: the model writes a request, a program runs it, and the result is added to the text.
> - R1's rule threw old thoughts away at every new message, so the model had to plan again after each tool result.
> - V3.2 keeps its thoughts until a new user message. The released code also counts a `developer` message. This rule never removes calls and results. (When a long search fills the text, [other methods](v32-long-searches-and-limits.md) can remove them.)
> - DeepSeek's own code shows it: thoughts 1 and 2 at request 1.3, and none at request 2.1.
> - In our test, tool results sent as plain user text removed the earlier thoughts without any warning. Follow the message format of your API.
> - The rule is not universal. V4 with tools keeps all thoughts.

## The page on one map

{{MAP:part-8-thinking-with-tools}}

Now the model is allowed to think between calls. But for the start of this training, DeepSeek names one kind of data with thinking and another with tools. The next page shows how it joined them.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [DeepSeek's encoding code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/main/encoding) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

<!--PAGE
slug: v32-cold-start
title: "The Cold Start: How a Rare Good Try Becomes a Habit"
description: "DeepSeek had data for thinking and data for tools. Instructions joined the two, and now and then a good try came out. That was enough to start."
covers: "§3.2.2, Appendix B, Tables 6 to 8"
-->

Say that a model gets one point if it uses a tool while it thinks, and no point if it does not. What happens if every try gets zero? The tries are all equal, so this score teaches nothing.

Practice with such a score can make good tries more likely, but it needs a first good try. [The last page](part-8-thinking-with-tools.md) allowed the model to think between tool calls. This page shows where its first good tries come from.

## Two piles of examples, and a gap {§3.2.2}

> [!PAPER] · §3.2.2 · page 9
> [![The cold start uses prompts to join two kinds of data](/img/papers/deepseek-v32/p8-cold-start.png)](/img/papers/deepseek-v32/p8-cold-start.png)
>
> **What it says:** There is "reasoning data (non-agentic) and non-reasoning agentic data". The plan to join them is "carefully designed prompting".
>
> **What it means:**
>
> DeepSeek had two piles of examples. In one pile the model thinks for a long time and uses no tools. In the other it calls tools and does not think aloud. For this step the paper names no pile that does both. It does not list all its earlier training data.
>
> So they gave the model new instructions that ask for both, a different one for each kind of task. They trust that the model follows instructions well enough to mix two habits that it already has.

> [!DEFINITION] Cold start
> The first stage of training for a new skill. It must give the model a start that is good enough for later practice. [DeepSeek-R1](/papers/deepseek-r1) used thousands of worked examples for it. Here, prompts do this job.

{{FIG:rk8_mix|Each pile teaches one habit. A new instruction asks for both at once.}}

## The same exercise, three sets of instructions {§Appendix B}

The paper says that different tasks have different instructions. Its appendix shows one example, a programming exercise, three times: "Given a linked list, swap every two adjacent nodes". A linked list is a row of items, each pointing to the next. From A, B, C you should get B, A, C. A model with Python could run its code on this small list and see if C stays in place.

The exercise never changes. Only the instructions above it do. Such instructions are called a **system prompt**.

Look at the differences first. The three originals follow:

| | Table 6 | Table 7 | Table 8 |
|---|---|---|---|
| Asks for written thinking in `<think>` tags | yes | no | yes |
| Gives a tool | no | Python | Python |
| Where the calls are | none | before the answer | inside `<think>` |
| Limit on calls | none | none stated | 20 |
| Job in training | habit 1 | habit 2 | both together |

> [!PAPER] · Table 6 · page 21
> [![Table 6: the system prompt of the reasoning data](/img/papers/deepseek-v32/p8-table6.png)](/img/papers/deepseek-v32/p8-table6.png)
>
> **What it says:** "Please first reason before giving the final answer." The reasoning goes between `<think>` and `</think>`.
>
> **What it means:**
>
> This is pile one. There is no word about tools. The model thinks inside the two tags, and everything after the second tag is the answer.

> [!PAPER] · Table 7 · page 21
> [![Table 7: the system prompt of the agent data without marked thinking](/img/papers/deepseek-v32/p8-table7.png)](/img/papers/deepseek-v32/p8-table7.png)
>
> **What it says:** "Use Python interpreter tool to execute Python code." And "ALWAYS adhere to this exact format for tool use".
>
> **What it means:**
>
> This is pile two. The model gets a Python tool and a strict form for calling it. The response is "MULTI-TURN TOOLCALL", then the answer. There are no thinking tags.
>
> But this prompt also says that Python serves the internal reasoning. So the model may reason. It just does not write a marked chain of thoughts.
>
> The words in curly brackets are gaps. The real tool list and the real call format are filled in there.

> [!PAPER] · Table 8 · page 21
> [![Table 8: the system prompt that asks for tool calls inside the thinking](/img/papers/deepseek-v32/p8-table8.png)](/img/papers/deepseek-v32/p8-table8.png)
>
> **What it says:** "You may use the Python tool multiple times during your reasoning", "with a maximum of 20 code executions".
>
> **What it means:**
>
> This is the new one. Look at the response: the tool calls now sit **between** the two thinking tags.
>
> The other lines guide the model. "Call the Python tool early" asks it not to think for pages first. "Keep your reasoning succinct; let the code do the heavy lifting" says who does what. And the final answer must contain no calls.

> [!NOTE] The released model writes it a little differently
> Table 8 shows one pair of tags around everything. In the released code, the model closes its thinking **before** the calls of a reply. After the last result, a new one opens: `<think>` thought `</think>` calls, results, `<think>` next thought `</think>`. If you write a program, follow the [released code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/main/encoding).

## "Occasionally" is enough {§3.2.2}

> [!PAPER] · §3.2.2 · page 10
> [![The model is occasionally able to produce the wanted behaviour](/img/papers/deepseek-v32/p8-occasionally.png)](/img/papers/deepseek-v32/p8-occasionally.png)
>
> **What it says:** The reasoning in tool use "may lack robustness", but the model "is occasionally able to generate the desired trajectories". That gives "a basis for subsequent reinforcement learning stages".
>
> **What it means:**
>
> A "trajectory" is one whole try, from the question to the answer, with every thought and call. The mix does not work each time. But now and then, a try has the form that DeepSeek wants.
>
> The paper does not say how often. It says that "occasionally" was enough. Let us see why that can be true.

### A group needs one good try

First we must say what "good" means. In our experiment we reward one thing only: did the model use a tool during its thinking? It gets 1 if yes and 0 if no. This does not say that its answer was right. V3.2's real rewards have more parts, such as a penalty for length. So two failed tries can still get different marks there.

The model practises in groups. With our score of 1 or 0, a group teaches only if it holds both a good and a bad try. In GRPO, the method of [DeepSeek-R1](/papers/deepseek-r1/part-2-grpo), it tries the same task $$G$$ times and compares the tries with each other:

| The group | What the comparison teaches |
|---|---|
| all tries fail | nothing, all rewards are equal |
| some are good, some fail | the good ones become more likely |
| all tries are good | nothing, all rewards are equal again |

At the start, good tries are rare, so the first row is the danger. How often does a group hold at least one good try?

Let $$p$$ be the chance that one try is good. Then:

1. One try fails with chance $$1 - p$$.
2. All $$G$$ tries fail with chance $$(1-p)^G$$, if they do not influence each other.
3. In every other case, at least one is good.

$$
P(\text{at least one good try}) = 1 - (1-p)^{G}
$$

With $$p = 0.01$$ and $$G = 16$$: $$0.99^{16} = 0.851$$, so the answer is $$0.149$$. So about one group in seven has a good try, although 99 of 100 tries fail. (All 16 good at once almost never happens here, so nearly all these groups are mixed.) With $$p = 0$$ the answer is always 0. Remember this formula, because it comes back twice in [Part 9](part-9-practice-tasks-for-agents.md).

Here are 100 such groups at once:

{{SCENE:ds_v32_start|Each square is one group of 16 tries. A good try lights up, and its group rises, because now there is something to compare. At a chance of 0 the floor stays flat. At 1% only a few tries are good, but about one group in seven rises. Change the chance and count. We picked one draw that lies close to the formula.}}

### Then the snowball rolls

A mixed group makes the good try a little more likely. Then the next good try comes sooner, and makes the one after it more likely too. We can watch this on a laptop. Our toy model has one habit: it uses a tool inside its thinking, or it does not. One good try in 16 moves a chance of 1% to 1.06%. That is a tiny step, but the steps add up.

<details><summary>How the toy works: the equations and the code</summary>

The whole model is one number $$x$$. A curve turns it into a chance between 0 and 1:

$$
p = \frac{1}{1 + e^{-x}}
$$

We want choices that scored above the average to become more likely. So we need to know how $$x$$ changes the chance of what was done. For a good try this is the slope of $$\ln p$$, and for a bad try the slope of $$\ln(1-p)$$. Multiply each slope by the advantage of its try, and take the average over the group. Then move $$x$$ once:

$$
\Delta x = \frac{\eta}{G} \sum_{i=1}^{G} (r_i - \bar r)\,(r_i - p)
$$

| Symbol | Meaning |
|---|---|
| $$r_i$$ | the reward of try $$i$$: 1 or 0 |
| $$\bar r$$ | the average reward of the group |
| $$r_i - \bar r$$ | the **advantage**: how much better than the group |
| $$r_i - p$$ | the slope: how $$x$$ changes the log-chance of what was done |
| $$\eta$$ | the step size, 1 here |

The slopes come from calculus. The curve has the slope $$p(1-p)$$. So $$\ln p$$ has the slope $$p(1-p)/p = 1-p$$, and $$\ln(1-p)$$ has the slope $$-p(1-p)/(1-p) = -p$$. Both are $$r_i - p$$.

This is the GRPO idea without its safety parts, which [Part 6](part-6-grpo-and-the-kl-fix.md) explains. As in V3.2, the advantage is not divided by the spread of the group. R1 did divide it.

The sum becomes very short. The advantages add up to 0, so the part with $$p$$ disappears. And $$r_i^2 = r_i$$, because $$r_i$$ is 0 or 1. What stays is:

$$
\Delta x = \eta\,\bar r\,(1 - \bar r)
$$

One good try in 16 gives $$\bar r = 0.0625$$ and $$\Delta x = 0.0625 \times 0.9375 = 0.0586$$. Now go back to a chance. At $$p = 1\%$$, $$x = \ln(0.01 / 0.99) = -4.5951$$. The new value is $$-4.5951 + 0.0586 = -4.5365$$, and the curve turns it into 1.06%.

The curve never gives exactly 0. For a start at 0%, our code simply keeps the chance at 0.

```python
        tries = [rng.random() < p for _ in range(GROUP)]
        mean = sum(tries) / GROUP
        x += LR * sum((r - mean) * (r - p) for r in tries) / GROUP      # advantage x slope of log-probability, averaged
```

</details>

> [!WARNING] These are not DeepSeek's numbers
> A real model has billions of weights, and a real task has many ways to fail. One step here is one group of 16 tries and one update of the toy. It shows only the shape: zero stays zero, and a little can grow.

[![Terminal: median steps until the chance of the habit is 90%, for six starting chances](/img/papers/deepseek-v32/v32_part8_cold-run.png)](/img/papers/deepseek-v32/v32_part8_cold-run.png)

{{FIG:cold|Our toy: each curve is the average of 200 runs. A start at 1% learns fast, a start at 0.1% needs patience, and a start at zero stays at zero.}}

In half of the runs, a start at 1% reaches a chance of 90% within about 134 steps. At 0.1% it takes about 1,123. At exactly 0 it never moves. And at 0.01%, none of our 200 runs got there in 3,000 steps.

So the cold start has one job: **to lift the chance far enough above zero**. How far depends on how long you can practise. From 0.1% to 1%, the wait becomes about 8 times shorter. That is the worth of a better prompt in this toy.

> [!NOTE] A mistake to avoid
> "The model fails 99 times in 100, so the training data is useless." No. One success in 100 can be enough to start. But a check must be able to see it, and successes must not be so rare that practice ends before they come.

## Try it yourself

The habit has a chance of 0.1%. Guess first: how much does a group of 16 help against a group of 4? Then run this. In Python, `**` means "to the power of".

```python
p = 0.001
for group in (4, 16):
    print(group, f'{1 - (1 - p) ** group:.1%}')
```

<details><summary>What happens</summary>

A group of 4 has a good try in 0.4% of cases, and a group of 16 in 1.6%. So with groups of 4, you wait about 250 groups for the first good try.

For more, change `GROUP` to 4 in `v32_part8_cold.py`. From a start at 0.1%, the median goes from 1,123 to 1,446.5 steps (the script prints it rounded, as 1,446). But a step with 16 tries costs more. Count the tries: 1,123 × 16 = 17,968 against 1,446.5 × 4 = 5,786. In this toy, large groups save steps, and small groups save tries.

</details>

## Check yourself

<details><summary>What did DeepSeek have, and what was missing?</summary>

It had data with thinking and no tools, and data with tools and no marked thinking. For this step, the paper names none with both.

</details>

<details><summary>What is the one big difference between the responses of Table 7 and Table 8?</summary>

In Table 8 the tool calls happen inside the thinking tags, between thoughts.

</details>

<details><summary>All 16 tries of a group are good. What does the toy learn from this group?</summary>

Nothing. Every try has the same reward, so no try is better than another. It is the same as with 16 failed tries.

</details>

<details><summary>A try is good with chance 2%. How often does a group of 16 have a good one?</summary>

1 - 0.98^16 = 0.276, so in about 28 of 100 groups.

</details>

> [!TAKEAWAYS]
> - DeepSeek had data for thinking and data for tools, and wanted both together.
> - It joined the two with instructions, one for each kind of task.
> - Table 8 is one example, for programming. It allows up to 20 code runs inside the thinking tags.
> - The model followed it only "occasionally". The paper says that this was a basis for practice with a score.
> - A group of 16 tries has a good one in 14.9% of cases, even if 99 of 100 tries fail.
> - In our toy, a start at 1% learned the habit in about 134 steps. A start at 0.01% was too slow for 3,000 steps.

## The page on one map

{{MAP:v32-cold-start}}

The model can now start to practise. It needs something to practise **on**: tens of thousands of tasks, each with a check that is hard to fool. Part 9 builds them.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

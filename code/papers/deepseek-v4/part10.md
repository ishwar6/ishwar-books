---
title: "Habits: How Long to Think, What to Remember"
description: "How DeepSeek-V4 behaves: three thinking modes, its form for tool calls, when old thoughts are kept, and side questions that use the memory again. We run DeepSeek's own code."
part: 10
covers: "§5.1.1, Tables 2 to 5, Figure 7"
date: 2027-01-01
tags: [deepseek, reasoning, tool-calls, agents, llm]
---

"What is the capital of Italy?" A language model can answer that at once. "Plan five days in Italy for a family of four." Here it helps if the model first writes some notes for itself.

With DeepSeek-V4, the person or program that sends the question picks a mode of thinking. In the thinking modes, the model can still write more or fewer notes, depending on the question. This page is about such habits: how long V4 thinks, what it keeps on its desk, and how it asks for a tool.

Where do the habits come from? DeepSeek first trains separate models, the **specialists**: for maths, for code, for following instructions, and so on. Each one learns from examples, and then from rewards (reinforcement learning). Different amounts of thinking also get their own specialists. Later, one model learns from all of them.

## Three ways to think {§5.1.1}

> [!PAPER] · Table 2 · page 29
> [![Three thinking modes](/img/papers/deepseek-v4/p10-table2.png)](/img/papers/deepseek-v4/p10-table2.png)
>
> **What it says:** there are three modes, "Non-think", "Think High" and "Think Max". The last one will "Push reasoning to its fullest extent".
>
> **What it means:**
>
> The model writes its thoughts between two marks, `<think>` and `</think>`. In the first mode, the prompt already ends with the closing mark. The thinking is over before it begins, and the answer comes at once.

> [!NOTE]
> These are the modes of the preview in the paper. On 13 August 2026, DeepSeek [announced](https://api-docs.deepseek.com/news/news260813) one more level of effort, low. So its API now offers no thinking, low, high and max.

For the largest mode, a text is put at the very beginning:

> [!PAPER] · Table 3 · page 29
> [![The instruction for Think Max](/img/papers/deepseek-v4/p10-table3.png)](/img/papers/deepseek-v4/p10-table3.png)
>
> **What it says:** "Reasoning Effort: Absolute maximum with no shortcuts permitted."
>
> **What it means:**
>
> We found the same text in the code that DeepSeek publishes with the model. For Think Max, this code puts it at the start of the prompt. Think High uses the same two marks, but not this text.

> [!PAPER] · §5.1.1 · page 29
> [![Where the modes come from](/img/papers/deepseek-v4/p10-effort.png)](/img/papers/deepseek-v4/p10-effort.png)
>
> **What it says:** for each mode, training used "distinct length penalties and context windows".
>
> **What it means:**
>
> A length penalty makes long thoughts cost something. With a high price, the model learns to be brief. With a low price, it may take its time. The paper does not give the prices.

## A judge that reasons {§5.1.1}

Some answers are easy to check: a sum, or a program with tests. Others are not. Is this letter polite? Is this summary fair?

> [!PAPER] · §5.1.1 · page 30
> [![The Generative Reward Model](/img/papers/deepseek-v4/p10-judge.png)](/img/papers/deepseek-v4/p10-judge.png)
>
> **What it says:** V4 uses a "Generative Reward Model", and "the actor network natively functions as the GRM".
>
> **What it means:**
>
> This is about training, not about your chat. The usual judge is a second model that learned from many human ratings and gives one bare number. Here one network learns both jobs: to write answers, and to judge them by a list of criteria. Reinforcement learning improves both.

The paper says that this needs only few labels from people, and that the scores are robust. It prints no numbers for either claim.

## How to ask for a tool {§5.1.1}

A model cannot look up a train by itself. It writes a request in a fixed form, a program reads it, and the result comes back. This is a **tool call**.

> [!PAPER] · Table 4 · page 30
> [![The form of a tool call](/img/papers/deepseek-v4/p10-table4.png)](/img/papers/deepseek-v4/p10-table4.png)
>
> **What it says:** this is the "Tool-call schema for DeepSeek-V4 series".
>
> **What it means:**
>
> Each call has a name and a list of parameters, and each parameter stands between an opening and a closing mark. The special token `｜DSML｜` stands in each of these marks. Its bars are wide characters, not the normal `|`. The paper prints them as normal bars.

The form is not all new. [V3.2 already had this token](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/encoding/encoding_dsv32.py) and wrote plain text directly. V4 changes details, such as the name of the outer block. But why not simply use JSON, the common format for such data? Look at one little word: escaping.

> [!DEFINITION] Escaping
> In JSON, a text stands between quotation marks. If the text itself contains a quotation mark, you must put a backslash before it. This is called escaping. A backslash gets one too, and a line break becomes `\n`. Forget one, and the program may not be able to read the call.

> [!PAPER] · §5.1.1 · page 30
> [![Fewer errors with the new form](/img/papers/deepseek-v4/p10-xml.png)](/img/papers/deepseek-v4/p10-xml.png)
>
> **What it says:** the new form "effectively mitigates escaping failures and reduces tool-call errors".
>
> **What it means:**
>
> A parameter that is a text goes in directly, without escaping. Lists and objects are still written as JSON, with its rules. So there are fewer places for this error, but errors stay possible. The paper does not say how many this saves.

We gave DeepSeek's code a tool call with two lines of Python in it. The lower half of the picture shows its parameters in both forms. Our picture draws the wide bars as normal ones, but all counts use the real text with wide bars. To run it yourself, install `tokenizers`. Then put DeepSeek's files [encoding_dsv4.py](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/encoding/encoding_dsv4.py) and [tokenizer.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/tokenizer.json) into `~/.cache/deepseek-v4-tables/`:

[![Terminal: the length of the prompt with and without tools, and one tool call in two forms](/img/papers/deepseek-v4/v4_part10_talk-run.png)](/img/papers/deepseek-v4/v4_part10_talk-run.png)

The code itself has 4 backslashes. In JSON it needs 14: 8 for the backslashes, 4 for the quotation marks and 2 for the line breaks. In the V4 form there are 4 again, because the text is not touched.

So ten backslashes fewer. But the V4 form is not shorter: it takes 46 tokens, and the JSON form 34. We did not measure how often the model makes mistakes. And one text still fails: if it contains the closing mark itself, DeepSeek's program stops with an error.

## Keep the notes, or throw them away? {§5.1.1}

The model thinks, answers, and you ask again. Should it still see its old thoughts?

{{FIG:rk10_notes|In a chat, old thoughts go to the bin. In work with tools, they stay on the desk.}}

> [!PAPER] · Figure 7 · page 31
> [![Which thoughts are kept](/img/papers/deepseek-v4/p10-figure7.png)](/img/papers/deepseek-v4/p10-figure7.png)
>
> **What it says:** "Thinking management of DeepSeek-V4 series", with tools above and without tools below.
>
> **What it means:**
>
> Look for the dark blue boxes, the thoughts. Above, each new input contains all of them. Below, the input has only questions and answers.

> [!PAPER] · §5.1.1 · page 31
> [![The two rules](/img/papers/deepseek-v4/p10-keep.png)](/img/papers/deepseek-v4/p10-keep.png)
>
> **What it says:** with tools, "all reasoning content is fully preserved throughout the entire conversation". Without tools, "the original strategy is preserved".
>
> **What it means:**
>
> V3.2 kept its thoughts while results came back from tools, but only until your next message. In a long job, it then had to work out again what it already knew. V4 has room for about a million tokens, so it can keep them.

What does it cost? Let one round have a question and an answer with $$a$$ tokens together, and a thought with $$t$$ tokens. Before question $$n$$, there are $$n - 1$$ finished rounds. We count only their content, without the marks around it and the fixed text at the start:

$$
\text{kept: } (n - 1)(a + t) \qquad \text{dropped: } (n - 1) \, a
$$

**By hand.** Take $$a = 500$$ and $$t = 2{,}000$$. After 100 finished rounds, the kept version is $$100 \times 2{,}500 = 250{,}000$$ tokens long. The other one has only $$100 \times 500 = 50{,}000$$. So kept thoughts fill the desk five times as fast.

Our run used the real code and the real tokenizer, so the marks are counted too. Each thought has 349 tokens. Keeping it adds 350, because its closing mark is one more token:

{{FIG:grow|The same five questions. With tools, every old thought is still there. The line starts higher because the tool is described too.}}

There is a second effect, and it is a pleasant one. Say that nothing is thrown away, and the mode, the instructions and the tools stay the same. Then the new text begins with the old one, word for word. So the memory from [Part 6](part-6-the-memory-bill.md) can be used again. A change from High to Max breaks this, because its extra text stands at the very beginning.

We compared each prompt with the text before it. With tools, 8 to 10 tokens came after the shared beginning. Without tools it was 19 to 21. There the old thought is gone, so the last answer stands in another place and must be read again.

Put the two texts one above the other, and the reason is easy to see:

{{SCENE:pp_v4_prefix|The text so far, and the next prompt below it. Green is the shared beginning, pink is the rest. Switch off the tools: the old thought disappears, and the last answer moves.}}

A perfect cache would read only these tokens. V4's disk cache may have to read earlier ones again too, as Part 6 shows. That can be more than the new ones.

> [!WARNING] What this test does not show
> We wrote the thoughts and answers ourselves, and they are short. The run shows what the rules do to the text. We compared texts and ran no cache. It also does not show that the model works better with its old thoughts.

> [!NOTE]
> V4 does not remember old thoughts between two requests. With tools, [the program must send them back](https://api-docs.deepseek.com/guides/thinking_mode/) each time, together with the chat.
>
> The switch is simple. In the thinking modes, the published code keeps old thoughts when the tools are declared in a system or developer message. In DeepSeek's API, the tools go into the field `tools` of the request instead, and there is no developer role. Some programs imitate tools with normal user messages. They may miss this rule, and the paper advises them to use the mode without thinking.

## Side questions from the same memory {§5.1.1}

Before a chat program answers, it may have small questions of its own. Must we search the web? What should we search for? What is the topic? And after the first answer: what is a good title for this chat?

> [!PAPER] · §5.1.1 · page 32
> [![Quick Instruction](/img/papers/deepseek-v4/p10-quick.png)](/img/papers/deepseek-v4/p10-quick.png)
>
> **What it says:** usually "a separate small model" does this. With Quick Instruction, V4 "completely avoids redundant prefilling".
>
> **What it means:**
>
> A second model cannot use V4's memory, so it must read its input for itself. Without a matching memory of its own, that can mean the whole chat. But V4 reads the chat anyway, for its own answer. So the program adds a special token at the end that names the task, and V4 uses its memory again. The side answer can still take several tokens.

{{FIG:rk10_side|The chat is read once. The side questions all use the same memory, and some can run at the same time.}}

> [!PAPER] · Table 5 · page 32
> [![The special tokens](/img/papers/deepseek-v4/p10-table5.png)](/img/papers/deepseek-v4/p10-table5.png)
>
> **What it says:** these are the "Quick Instruction special tokens for auxiliary tasks".
>
> **What it means:**
>
> Each task has its own token. For example, the program puts `<｜title｜>` after the mark that ends the first answer, `<｜end▁of▁sentence｜>`. Here too the real bars are wide, and the real lines between the words are `▁`, not `_`. Then the model writes a title for the chat. One task needs more: to judge a web address, the program sends the address between two special tokens.

How much work is it to read everything again? We timed two steps of one small model, Qwen2.5-0.5B, on a Mac. The input is 4,000 random tokens, because only the time matters here:

[![Terminal: reading again against one more token](/img/papers/deepseek-v4/v4_part10_quick-run.png)](/img/papers/deepseek-v4/v4_part10_quick-run.png)

{{FIG:wait|One step that reads 4,000 tokens, and one step that reads a single token with those 4,000 in the memory.}}

Reading everything took about 202 milliseconds, one more token only 12. These are the middle values of 30 runs. So at this length, reading everything took about 17 times as long. We did not test other lengths.

> [!WARNING] What this test does not show
> Both bars are the same small model. In practice, the second model would be much smaller than V4, so the gap would be different. Our model does not know the special tokens and wrote no side answer. So this is not the waiting time of a real user.

> [!TIP] Try it yourself
> A job has 20 rounds. Each round has 300 tokens of question and answer, and 1,500 tokens of thought. How long is the text with kept thoughts, and how long without?

<details><summary>The answer</summary>

Kept: $$20 \times 1{,}800 = 36{,}000$$ tokens. Dropped: $$20 \times 300 = 6{,}000$$ tokens.

</details>

> [!TAKEAWAYS]
> - V4 can answer at once, think, or think as hard as it can. A mark in the prompt turns thinking on or off. Think Max also gets an extra instruction.
> - In training, the same network learns to answer and to judge answers that are hard to check.
> - In a tool call, a plain text goes in directly, without extra backslashes. Lists and objects are still JSON.
> - With tools, the program sends all old thoughts back, and V4 keeps them in the prompt. In a plain chat, old thoughts are dropped.
> - For a side question, a special token names the task, and the memory of the chat is used again.

## Check yourself

<details><summary>How does the program tell the model not to think?</summary>

It ends the prompt with the closing mark, `</think>`. For the model, the thinking is then already over.

</details>

<details><summary>In a job with tools, you send another message. What happens to the old thoughts in V3.2, and what in V4?</summary>

V3.2 threw them away at that moment. V4 keeps them in the prompt, if the program sends them back. It has room for about a million tokens. In a plain chat without tools, V4 drops them too.

</details>

<details><summary>Why is a kept text easier for the cache?</summary>

If the mode, the instructions and the tools stay the same, the new text begins exactly like the old one. So the stored memory of that beginning still fits. A perfect cache reads only the new end. V4's disk cache may also have to read earlier tokens again, sometimes more than the new ones.

</details>

Next, [Part 11](part-11-one-student-many-teachers.md) shows how the specialists become one model.

## The page on one map

{{MAP:part-10-specialists-and-habits}}

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's code for the prompt](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/encoding) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)

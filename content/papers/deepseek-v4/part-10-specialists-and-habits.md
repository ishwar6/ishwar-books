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

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="Two desks. On the chat desk the rough notes go to the bin and only the answers stay. On the work desk all notes stay in the pile."><text class="sk-t sk-c1 sk-b" x="150" y="34" font-size="22" text-anchor="middle">a chat</text><text class="sk-t sk-c3 sk-b" x="450" y="34" font-size="22" text-anchor="middle">work with tools</text><path class="sk-f1" d="M72 60L228 60Q240 60 240 72L240 90Q240 102 228 102L72 102Q60 102 60 90L60 72Q60 60 72 60Z"/><path class="sk-l1" d="M69.8 58.6 C105.1 61.4, 134.5 61.1, 226.3 58.6 M71.4 59.8 C125.5 61.7, 181.7 61.7, 227.9 59.2 M228 60 C235.1 58.6, 239.7 63.7, 240.5 73.7 M228.7 60.6 C238.4 59.5, 240.5 63.7, 240.7 74.2 M240 73.7 C240.5 79.2, 241 83.3, 239.7 91.8 M239.3 72.1 C239.3 77.3, 240.4 81, 240.3 90.8 M240 90 C238.6 97.7, 235.1 101.9, 226.7 104.2 M241.3 90.6 C238.9 96.7, 233.5 103, 225.7 99.7 M228.2 101.5 C172.1 104, 112.5 102.3, 74.2 103.3 M227 103 C190.6 101.3, 152 101.7, 73 101.8 M72 102 C65.6 103.8, 62 97.5, 58.3 88.6 M73.5 100.3 C64.5 104.1, 59 99.1, 62.3 91.2 M59.6 91.5 C61.9 82.5, 61.5 79.8, 60.4 73.2 M59.5 89 C59.5 82.7, 60 76.9, 60.3 72.5 M60 72 C60.7 65.7, 64.5 58.4, 73.3 58 M60.8 73.6 C61.5 63.3, 64.8 60.8, 73.6 61.7 M72 60 C72 60, 72 60, 72 60 M72 60 C72 60, 72 60, 72 60"/><text class="sk-t" x="150" y="87.8" font-size="20" text-anchor="middle">answer 1</text><path class="sk-f1" d="M72 110L228 110Q240 110 240 122L240 140Q240 152 228 152L72 152Q60 152 60 140L60 122Q60 110 72 110Z"/><path class="sk-l1" d="M72.9 111.9 C102.6 108, 136.1 108.9, 227.6 111.3 M71.8 109 C130.4 108.5, 187.4 110.1, 228.4 108.9 M228 110 C237.8 108.1, 240 112.7, 240.9 120.5 M227.8 110.4 C234.8 111.2, 238.8 114.7, 241.1 123.4 M240.2 120.3 C238.6 126.8, 239.8 131.1, 238.2 141.8 M240.2 122.3 C240.1 126.3, 239.4 129, 239.1 139.9 M240 140 C240.7 146, 234.6 154.1, 226.8 151.7 M241.1 138.5 C241.3 148.3, 235.7 152.1, 227.9 154 M226.6 152.4 C167.6 151.3, 105.9 153.1, 74.2 153.7 M228.6 153 C185.5 152.3, 140.7 151.8, 72 151.9 M72 152 C66.1 151.9, 62 145.9, 61.5 138.1 M70.3 150.4 C64.9 153.3, 59.9 148.9, 58.6 138.8 M58.7 138.6 C60.1 135.5, 60.8 128.9, 60.7 123.6 M60.2 139.6 C60 134.6, 59.4 130.1, 59.9 121.3 M60 122 C61.1 111.8, 65.6 109.1, 70.6 109.9 M61.2 122.9 C61.4 112.1, 63.1 108.4, 72 109.5 M72 110 C72 110, 72 110, 72 110 M72 110 C72 110, 72 110, 72 110"/><text class="sk-t" x="150" y="137.8" font-size="20" text-anchor="middle">answer 2</text><path class="sk-fbad" d="M72 210L228 210Q240 210 240 222L240 248Q240 260 228 260L72 260Q60 260 60 248L60 222Q60 210 72 210Z"/><path class="sk-lbad" d="M71.7 210.7 C104.4 208.7, 133.3 210.8, 228.9 209.5 M72.2 210.4 C133.1 209.5, 195.2 210.5, 228.9 210.9 M228 210 C236.1 212, 240.3 216.1, 241.3 221.7 M227 210.1 C236.2 207.9, 242.1 215.7, 241.6 222.7 M240.6 220.7 C240.8 230.8, 238.5 242, 240.8 250 M239 222.5 C240.4 232, 239.9 242.4, 239.9 246.9 M240 248 C238.3 256.8, 234.2 259.8, 226.9 261.6 M241 248.8 C238.6 257.9, 237.9 259.2, 230.1 261.3 M229.5 261.3 C194.3 260.6, 161.7 261.6, 74.2 257.8 M228 261 C180.3 259.1, 131.6 259.9, 71.1 260.1 M72 260 C62.3 258, 62 256.6, 60.4 250 M71.4 258.4 C65.4 260.5, 60.8 256.7, 60.1 249.5 M61.9 247.7 C58 240.4, 60 235.9, 61.2 219.9 M60.9 248.2 C60.5 237.8, 60.8 227.8, 59.5 222.1 M60 222 C61.5 212.4, 62.2 209.8, 72.4 211.8 M61.7 222.2 C61.2 216, 66.5 211.1, 70.4 212.2 M72 210 C72 210, 72 210, 72 210 M72 210 C72 210, 72 210, 72 210"/><text class="sk-t" x="150" y="241.8" font-size="20" text-anchor="middle">rough notes</text><text class="sk-t sk-cbad" x="150" y="292" font-size="20" text-anchor="middle">thrown away</text><path class="sk-f3" d="M372 60L528 60Q540 60 540 72L540 84Q540 96 528 96L372 96Q360 96 360 84L360 72Q360 60 372 60Z"/><path class="sk-l3" d="M370.4 59.6 C401.9 63.8, 434.9 62.8, 525.9 62.1 M372.6 59.6 C404.6 60.5, 438.5 60.8, 527.1 60.6 M528 60 C534.4 61.5, 540.6 65.1, 541.7 72.8 M526.1 59.9 C537.7 59.6, 540.4 61.7, 542 71.9 M540.5 71.5 C538.9 74.3, 540.5 79.9, 539.5 85.2 M540 72.4 C539.5 76, 540.6 80.2, 540.4 84.1 M540 84 C540.3 91.2, 538.1 98, 527 95 M540.9 82.7 C540.9 90.5, 535 94.2, 527.2 96.7 M527.9 98.1 C489.8 93.9, 455 94, 374.2 94.3 M527.3 97 C475.1 96.1, 420.3 96.1, 372.3 96.2 M372 96 C362.8 96.4, 361.9 91, 359.2 85.5 M372.6 94.5 C365.8 95.7, 361.8 92.5, 361.5 83.2 M360.6 84.5 C360.6 82.4, 359.9 78, 360.9 71 M359.7 84.5 C360.6 80.6, 360.1 76.7, 359.4 72.6 M360 72 C362 63, 363.2 60.5, 374.2 59.3 M362.1 71.5 C361.1 64.8, 364.8 58.7, 373.9 59.9 M372 60 C372 60, 372 60, 372 60 M372 60 C372 60, 372 60, 372 60"/><text class="sk-t" x="450" y="84.8" font-size="20" text-anchor="middle">notes 1</text><path class="sk-f3" d="M372 102L528 102Q540 102 540 114L540 126Q540 138 528 138L372 138Q360 138 360 126L360 114Q360 102 372 102Z"/><path class="sk-l3" d="M373.6 100.5 C403.7 102.4, 436.4 102.6, 527.2 102.3 M373 103 C409.6 101.5, 446.3 101.2, 527.6 102.3 M528 102 C537.1 103, 540.8 106.1, 542 116 M529.7 101.7 C534 103.3, 538.6 104.7, 542.5 113.1 M540.7 113.9 C540.3 117.4, 539.7 120.4, 541.2 127.2 M540.6 114.5 C540.1 117.4, 540 120.9, 539.6 125.5 M540 126 C537.9 136, 537.7 137.8, 527.2 138.9 M540.7 127 C538.3 134.1, 537.1 140.4, 529.4 138 M526.4 136.6 C485.4 141.7, 448.4 140.9, 374.2 136.8 M528.9 139 C467.7 139.1, 409 138.2, 371.3 138.3 M372 138 C363.4 136.5, 361.9 135.7, 358 126.9 M373.7 136.6 C366.2 136.9, 357.7 134.3, 357.8 127.8 M360 127.2 C359.4 121.3, 359.4 117.2, 361.2 113.3 M360.1 125.5 C359.6 123.9, 359.7 120.8, 360.5 113.8 M360 114 C358 105.5, 364.2 103.2, 371.5 103.2 M358.1 112.8 C360.9 105.6, 363.1 103.3, 372.3 99.7 M372 102 C372 102, 372 102, 372 102 M372 102 C372 102, 372 102, 372 102"/><text class="sk-t" x="450" y="126.8" font-size="20" text-anchor="middle">result 1</text><path class="sk-f3" d="M372 144L528 144Q540 144 540 156L540 168Q540 180 528 180L372 180Q360 180 360 168L360 156Q360 144 372 144Z"/><path class="sk-l3" d="M372.3 145.7 C401.2 145.1, 433.6 146.5, 528.5 142.6 M371.1 144.2 C412.3 144.5, 452 143.5, 528 144 M528 144 C535.4 144.5, 541.1 147.1, 538 154.8 M528.8 143.4 C535.5 142, 542 147.8, 537.9 154.3 M540.9 156.2 C539 160.1, 538.9 165.7, 540.2 169.1 M539.9 156.6 C540.3 158.8, 540.3 161.6, 540.1 168.2 M540 168 C539.9 176.4, 537.2 182, 527.3 178.4 M540.6 166.9 C540.6 177.7, 534.3 181.4, 526.5 179.3 M529.2 179.5 C485.3 181, 441.8 179.3, 374.2 179.3 M528.3 180.9 C493.8 179.9, 460 180.3, 372.6 180.4 M372 180 C363.9 180.9, 361.9 176.1, 361.2 168.4 M370.5 178.6 C361.6 178.1, 358.6 176.1, 359.2 167.5 M359.4 167.3 C360.8 162.7, 358.9 158.6, 358.8 155.6 M360.5 167.9 C359.6 164.8, 360.3 160.1, 360.2 156.3 M360 156 C358.4 148.1, 365.3 145.9, 373.3 142.7 M358.6 154 C360.8 146.4, 366.5 142.9, 370.7 144.4 M372 144 C372 144, 372 144, 372 144 M372 144 C372 144, 372 144, 372 144"/><text class="sk-t" x="450" y="168.8" font-size="20" text-anchor="middle">notes 2</text><path class="sk-f3" d="M372 186L528 186Q540 186 540 198L540 210Q540 222 528 222L372 222Q360 222 360 210L360 198Q360 186 372 186Z"/><path class="sk-l3" d="M371.1 186.6 C403 183.7, 435.2 186.4, 529.9 187.2 M371.5 185.4 C415 187.4, 457.6 185.9, 528.5 185.8 M528 186 C538.1 186, 541.4 188.1, 538.4 198 M528 185.2 C536.9 185.7, 540.2 190.8, 538.3 195.6 M541.1 198.6 C540.4 200.5, 540.7 203.6, 539.2 211.1 M540.5 197.4 C539.6 202.6, 539.7 207.1, 540.6 209.7 M540 210 C541.9 216.7, 536.8 221.8, 527.4 222.3 M540.5 211.2 C537.9 216.3, 536.4 222.5, 528.7 220.6 M527.7 222.4 C480.8 220.3, 430.7 222.1, 374.1 221.8 M527.7 222.9 C488.6 222.9, 450.9 222.4, 371.6 222.6 M372 222 C364.4 221, 361.8 216.5, 360 209.9 M371.6 220.7 C362 224.4, 359.5 217.9, 360.7 212.2 M358.8 210 C359.6 206.7, 361 202.6, 359 197.9 M359.6 210.3 C359.9 206.8, 359.9 204.2, 360 197.5 M360 198 C358.8 190.6, 361.9 184.2, 370.6 186.6 M359 199.7 C360.7 192.3, 364.8 187.6, 374.2 184.2 M372 186 C372 186, 372 186, 372 186 M372 186 C372 186, 372 186, 372 186"/><text class="sk-t" x="450" y="210.8" font-size="20" text-anchor="middle">result 2</text><path class="sk-f3" d="M372 228L528 228Q540 228 540 240L540 252Q540 264 528 264L372 264Q360 264 360 252L360 240Q360 228 372 228Z"/><path class="sk-l3" d="M369.8 227.4 C404.9 226.4, 432.4 230.3, 526.8 227.4 M371.9 228.8 C417.7 230.4, 465.5 230.4, 529 227.5 M528 228 C536.4 227.5, 541.7 233.5, 538.8 241.2 M527.1 227 C538.3 229.5, 538.5 233.8, 538.8 241.9 M541.3 240.9 C539.2 243.5, 539.9 244.1, 540.9 253.1 M539.8 239.5 C539.8 243.9, 540 247.8, 539.8 252.4 M540 252 C539.5 261.5, 536.3 266, 527.5 266.2 M540.3 251.1 C540.3 259.9, 533.5 263.6, 525.9 261.9 M526.1 265.2 C476.3 263.7, 424.1 264.6, 374.1 264.3 M527.1 264.9 C483.4 265.9, 439.6 264.5, 372.9 264.7 M372 264 C365 265.5, 361.8 261.2, 358.9 251.4 M372.8 262.8 C362.5 265.6, 360.5 259.7, 362.1 251.8 M360.8 252.7 C361.4 248.1, 360.9 246.7, 359.2 240.2 M360.1 251.3 C360.2 247.7, 359.5 243.5, 359.7 240 M360 240 C359.2 233.2, 362.9 227, 372.4 226.1 M359.4 241 C360.5 233.1, 363.1 227.2, 372.6 228.9 M372 228 C372 228, 372 228, 372 228 M372 228 C372 228, 372 228, 372 228"/><text class="sk-t" x="450" y="252.8" font-size="20" text-anchor="middle">answer</text><text class="sk-t sk-c3" x="450" y="292" font-size="20" text-anchor="middle">everything stays</text></svg><figcaption>In a chat, old thoughts go to the bin. In work with tools, they stay on the desk.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 310" role="img" aria-label="Length of the prompt for five questions. Without tools it stays below 100 tokens. With tools it grows to 1,754."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="260.0" x2="560" y2="260.0"/><text class="t-tick" x="56.0" y="264.0" text-anchor="end">0</text><line class="grid" x1="64" y1="202.5" x2="560" y2="202.5"/><text class="t-tick" x="56.0" y="206.5" text-anchor="end">500</text><line class="grid" x1="64" y1="145.0" x2="560" y2="145.0"/><text class="t-tick" x="56.0" y="149.0" text-anchor="end">1,000</text><line class="grid" x1="64" y1="87.5" x2="560" y2="87.5"/><text class="t-tick" x="56.0" y="91.5" text-anchor="end">1,500</text><line class="grid" x1="64" y1="30.0" x2="560" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">2,000</text><text class="t-tick" x="64.0" y="280.0" text-anchor="middle">1</text><text class="t-tick" x="188.0" y="280.0" text-anchor="middle">2</text><text class="t-tick" x="312.0" y="280.0" text-anchor="middle">3</text><text class="t-tick" x="436.0" y="280.0" text-anchor="middle">4</text><text class="t-tick" x="560.0" y="280.0" text-anchor="middle">5</text><line class="axis" x1="64" y1="260" x2="560" y2="260"/><polyline class="l1" points="64.0,228.0 188.0,185.6 312.0,143.2 436.0,100.8 560.0,58.3"/><g class="mark"><title>with tools, 1: 278</title><circle class="s1 ring" cx="64.0" cy="228.0" r="5"/></g><g class="mark"><title>with tools, 2: 647</title><circle class="s1 ring" cx="188.0" cy="185.6" r="5"/></g><g class="mark"><title>with tools, 3: 1,016</title><circle class="s1 ring" cx="312.0" cy="143.2" r="5"/></g><g class="mark"><title>with tools, 4: 1,384</title><circle class="s1 ring" cx="436.0" cy="100.8" r="5"/></g><g class="mark"><title>with tools, 5: 1,754</title><circle class="s1 ring" cx="560.0" cy="58.3" r="5"/></g><polyline class="l2" points="64.0,257.7 188.0,255.5 312.0,253.3 436.0,251.3 560.0,249.0"/><g class="mark"><title>without, 1: 20</title><circle class="s2 ring" cx="64.0" cy="257.7" r="5"/></g><g class="mark"><title>without, 2: 39</title><circle class="s2 ring" cx="188.0" cy="255.5" r="5"/></g><g class="mark"><title>without, 3: 58</title><circle class="s2 ring" cx="312.0" cy="253.3" r="5"/></g><g class="mark"><title>without, 4: 76</title><circle class="s2 ring" cx="436.0" cy="251.3" r="5"/></g><g class="mark"><title>without, 5: 96</title><circle class="s2 ring" cx="560.0" cy="249.0" r="5"/></g><line class="grid" x1="566.0" y1="58.3" x2="576.0" y2="58.3"/><rect class="s1" x="580.0" y="53.3" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="62.3" text-anchor="start">with tools: 1,754</text><line class="grid" x1="566.0" y1="249.0" x2="576.0" y2="249.0"/><rect class="s2" x="580.0" y="244.0" width="10" height="10" rx="2"/><text class="t-note" x="596.0" y="253.0" text-anchor="start">without: 96</text><text class="t-tick" x="312.0" y="300.0" text-anchor="middle">question</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">tokens in the prompt</text></svg><figcaption>The same five questions. With tools, every old thought is still there. The line starts higher because the tool is described too.</figcaption></figure>

There is a second effect, and it is a pleasant one. Say that nothing is thrown away, and the mode, the instructions and the tools stay the same. Then the new text begins with the old one, word for word. So the memory from [Part 6](part-6-the-memory-bill.md) can be used again. A change from High to Max breaks this, because its extra text stands at the very beginning.

We compared each prompt with the text before it. With tools, 8 to 10 tokens came after the shared beginning. Without tools it was 19 to 21. There the old thought is gone, so the last answer stands in another place and must be read again.

Put the two texts one above the other, and the reason is easy to see:

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v4_prefix"></div><figcaption>The text so far, and the next prompt below it. Green is the shared beginning, pink is the rest. Switch off the tools: the old thought disappears, and the last answer moves.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 250" role="img" aria-label="One long chat in the memory. Three small questions hang on its end: search the web, which topic, what to search for."><path class="sk-f1" d="M32 90L308 90Q320 90 320 102L320 140Q320 152 308 152L32 152Q20 152 20 140L20 102Q20 90 32 90Z"/><path class="sk-l1" d="M30.3 88.9 C88.7 91.8, 142.5 91.5, 306.7 88.9 M31.5 89.9 C127.7 92.5, 225.4 92.5, 307.9 89.4 M308 90 C315.1 88.6, 319.7 93.7, 320.5 103.7 M308.7 90.6 C318.4 89.5, 320.5 93.7, 320.7 104.2 M320 103.9 C320.6 115.6, 321.2 125.7, 319.6 142 M319.3 102.1 C319 112.7, 320.3 121.6, 320.4 140.9 M320 140 C318.6 147.7, 315.1 151.9, 306.7 154.2 M321.3 140.6 C318.9 146.7, 313.5 153, 305.7 149.7 M308.1 151.6 C208 154.3, 105.3 153, 33.7 153 M307.2 152.8 C241.5 151.1, 174 151.4, 32.8 151.8 M32 152 C25.6 153.8, 22 147.5, 18.3 138.6 M33.5 150.3 C24.5 154.1, 19 149.1, 22.3 141.2 M19.6 141.7 C22.1 125.7, 21.7 116.7, 20.4 103.3 M19.5 138.9 C19.3 125.2, 19.8 112.1, 20.3 102.6 M20 102 C20.7 95.7, 24.5 88.4, 33.3 88 M20.8 103.6 C21.5 93.3, 24.8 90.8, 33.6 91.7 M32 90 C32 90, 32 90, 32 90 M32 90 C32 90, 32 90, 32 90"/><text class="sk-t" x="170" y="127.8" font-size="20" text-anchor="middle">the chat, already read</text><path class="sk-l2" d="M324.9 122.9 C331.5 106.5, 342.2 94, 365.6 55.3 M323.8 120 C340.9 95.4, 355.5 72.1, 366.4 52.9"/><path class="sk-l2" d="M365.9 54.3 C366.4 56, 365.5 59.4, 366.1 66.8 M366.1 54.1 C365.9 58.8, 366.1 64.3, 366.1 67.3"/><path class="sk-l2" d="M365.4 53.9 C363.2 55.7, 361.5 56.5, 353.7 60.6 M366.2 53.9 C363.3 54.9, 361 56.2, 354.1 60.1"/><path class="sk-f2" d="M382 30L568 30Q580 30 580 42L580 66Q580 78 568 78L382 78Q370 78 370 66L370 42Q370 30 382 30Z"/><path class="sk-l2" d="M383.6 28.5 C419.7 30.3, 458.4 30.5, 567.2 30.3 M383 31 C426.6 29.2, 470.4 28.9, 567.6 30.3 M568 30 C577.1 31, 580.8 34.1, 582 44 M569.7 29.7 C574 31.3, 578.6 32.7, 582.5 41.1 M581.2 41.8 C580.4 48.5, 579.5 54.5, 581.9 67.9 M581 42.8 C580.2 48.8, 580 55.8, 579.3 65.2 M580 66 C577.9 76, 577.7 77.8, 567.2 78.9 M580.7 67 C578.3 74.1, 577.1 80.4, 569.4 78 M566.4 76.6 C517.6 82.1, 472.8 81.3, 384.2 76.8 M568.9 79 C496.3 79.1, 426.1 78.2, 381.3 78.3 M382 78 C373.4 76.5, 371.9 75.7, 368 66.9 M383.7 76.6 C376.2 76.9, 367.7 74.3, 367.8 67.8 M369.9 68 C369 56.7, 369 48.3, 372 40.9 M370.2 65.2 C369.4 61.7, 369.5 55.7, 370.8 41.7 M370 42 C368 33.5, 374.2 31.2, 381.5 31.2 M368.1 40.8 C370.9 33.6, 373.1 31.3, 382.3 27.7 M382 30 C382 30, 382 30, 382 30 M382 30 C382 30, 382 30, 382 30"/><text class="sk-t" x="475" y="60.8" font-size="20" text-anchor="middle">search the web?</text><path class="sk-l3" d="M324.3 122.7 C330.4 121.5, 340 123.1, 366.5 120.6 M323.1 121.2 C335.1 122, 345.6 121.3, 366 122"/><path class="sk-l3" d="M365.7 122.2 C363.6 123, 361.7 125.2, 355.4 128.9 M365.8 121.8 C362.7 124, 359.3 125.2, 354.9 128.4"/><path class="sk-l3" d="M365.2 121.8 C364.4 119.9, 360.9 119.9, 354.6 114.8 M366 122.3 C362.4 120, 359.5 117.9, 355.4 114.9"/><path class="sk-f3" d="M382 98L568 98Q580 98 580 110L580 134Q580 146 568 146L382 146Q370 146 370 134L370 110Q370 98 382 98Z"/><path class="sk-l3" d="M382.9 96.3 C418.3 101.9, 456 98.2, 568.1 100.1 M382.3 98 C442.2 97.1, 500.4 96.5, 567.2 97.2 M568 98 C574.7 97, 581.9 102.5, 579.2 108 M566.3 96.7 C574.7 96.1, 581.8 99.8, 579.2 111.1 M578 112.2 C580.9 118.5, 578.4 125.2, 579.8 135.8 M580.6 109.3 C580.6 116.7, 581.2 123.2, 580.5 133.7 M580 134 C581.5 141.9, 575.9 145.7, 567.7 145.7 M580.2 135.4 C577.6 143.5, 575.7 144.6, 568.1 148.2 M569 148.1 C501.3 142.7, 436.2 142.8, 384.1 146.8 M568.7 146.9 C508.6 146.8, 449.1 146.8, 381.9 146.8 M382 146 C375.5 145.5, 371.8 141.6, 372.1 132.9 M384 144.9 C372.9 146.8, 371.4 141.5, 368.4 136.5 M370.3 132 C370.3 129.9, 370.7 122.3, 369.1 110.9 M370.8 133.5 C370.9 127.9, 370.6 121.3, 369.1 110.9 M370 110 C369.6 103.7, 373.9 97.7, 384.1 98 M369.8 110.3 C370.4 102, 376.5 99.8, 381 96.7 M382 98 C382 98, 382 98, 382 98 M382 98 C382 98, 382 98, 382 98"/><text class="sk-t" x="475" y="128.8" font-size="20" text-anchor="middle">which topic?</text><path class="sk-l4" d="M323.7 122.6 C333.1 135.3, 341.7 146.6, 367.4 190.3 M324.7 120.2 C337.8 144.6, 352.5 169.2, 365.7 188.9"/><path class="sk-l4" d="M365.4 190.2 C363.1 188.7, 360.8 187, 353.9 183.5 M366.4 190.2 C361.6 187.7, 357.4 185.6, 354.5 184.3"/><path class="sk-l4" d="M366.6 189.7 C366.1 187, 365.9 184.4, 365.8 177.4 M365.7 189.9 C366.2 184.9, 366.1 179.8, 366.1 177.2"/><path class="sk-f4" d="M382 166L568 166Q580 166 580 178L580 202Q580 214 568 214L382 214Q370 214 370 202L370 178Q370 166 382 166Z"/><path class="sk-l4" d="M382.3 164.1 C421.3 164.3, 457.9 165.4, 569 165.4 M381.6 164.9 C420.6 164.9, 458.1 166.2, 569.1 166.3 M568 166 C576.7 167.3, 578.6 171, 580.7 176.3 M567.3 163.8 C575.3 166, 580 172, 581 176 M579.2 178.1 C581.4 183.8, 581.8 190.7, 582.1 203.8 M580.2 178 C578.9 184.6, 580.2 192.9, 579.4 202.2 M580 202 C580.7 207.8, 574.1 213.7, 568.2 212.4 M579.6 203.7 C582.1 207.9, 574.3 213.9, 566.7 213.5 M567.2 215.2 C522.1 212.6, 474 213.6, 384.1 212.4 M568.4 214.8 C521 216.7, 472.1 215.3, 382.5 213.1 M382 214 C373.3 214.6, 371.7 211.8, 371.7 203.2 M384.2 213.1 C374.6 211.7, 370.1 208.7, 369 200.1 M370.7 200.3 C371.6 193.9, 372.4 191, 370.6 176.5 M369.3 201.9 C370.1 194.2, 369.6 189.1, 369.6 178 M370 178 C371.3 169.6, 373.6 164.1, 382.4 164.9 M371.6 179.9 C369.8 170.3, 374.7 168.3, 379.7 165.7 M382 166 C382 166, 382 166, 382 166 M382 166 C382 166, 382 166, 382 166"/><text class="sk-t" x="475" y="196.8" font-size="20" text-anchor="middle">what to search for?</text><text class="sk-t sk-c1" x="170" y="190" font-size="21" text-anchor="middle">read once</text></svg><figcaption>The chat is read once. The side questions all use the same memory, and some can run at the same time.</figcaption></figure>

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

<figure class="fig"><svg viewBox="0 0 720 144" role="img" aria-label="Two bars. Reading 4,000 tokens without a cache takes 202 milliseconds. Reading 1 token with those 4,000 in the cache takes 12."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Time for one step of Qwen2.5-0.5B, in milliseconds</text><text class="t-strong" x="20.0" y="68.0" text-anchor="start">4,000 tokens, no cache</text><path class="s2" d="M214,48H573.5136000055354Q577.5136000055354,48 577.5136000055354,52V72Q577.5136000055354,76 573.5136000055354,76H214Z"/><text class="t-strong" x="589.5" y="68.0" text-anchor="start">202</text><text class="t-strong" x="20.0" y="110.0" text-anchor="start">1 token, with a cache</text><path class="s1" d="M214,90H230.99114999145968Q234.99114999145968,90 234.99114999145968,94V114Q234.99114999145968,118 230.99114999145968,118H214Z"/><text class="t-strong" x="247.0" y="110.0" text-anchor="start">12</text></svg><figcaption>One step that reads 4,000 tokens, and one step that reads a single token with those 4,000 in the memory.</figcaption></figure>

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

<figure class="fig sketch mm"><svg viewBox="0 0 600 640" role="group" aria-label="Mind map: Habits"><path class="sk-f0" d="M264 292.5L336 292.5Q352 292.5 352 308.5L352 331.5Q352 347.5 336 347.5L264 347.5Q248 347.5 248 331.5L248 308.5Q248 292.5 264 292.5Z"/><path class="sk-l0" d="M262.4 292.9 C276.8 292.8, 291.1 291.5, 334.4 291 M265.1 293 C289.6 292.9, 315.7 293.3, 336.1 293.4 M336 292.5 C346.4 290.4, 350.1 296.4, 351.9 308.8 M337 290.8 C348.2 294.1, 350.4 297.7, 352.1 308 M350.6 307.4 C353.1 315.3, 352.1 317.2, 353 333.3 M352.4 308.2 C351.8 317.2, 352.7 327.7, 352 331.4 M352 331.5 C353.1 343.2, 345.6 347.2, 335.9 346.5 M351.9 333.1 C354.4 341.9, 345.7 349.3, 335.4 348.4 M333.9 346.9 C323.4 348.1, 308.3 346.4, 266.1 349.3 M335.4 348.4 C308.5 347.1, 281.1 347.5, 264.2 348.6 M264 347.5 C251.5 347.5, 249.7 342.8, 247.7 329.4 M263.9 346.5 C253.1 346.8, 246.2 341.2, 249.2 329.3 M246.3 331.8 C248.6 325.6, 247 313.8, 247.8 310.4 M248 332.3 C247.7 326, 247.3 318.2, 248.4 309 M248 308.5 C248.5 296.3, 255.3 293.6, 265.3 291.9 M248.7 307.4 C248.1 295.4, 252.4 294.5, 264.9 291.7 M264 292.5 C264 292.5, 264 292.5, 264 292.5 M264 292.5 C264 292.5, 264 292.5, 264 292.5"/><text class="sk-t sk-b" x="300" y="326.6" font-size="19.5" text-anchor="middle">Habits</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="230.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 306.3C242 306.3 242 28.5 236 28.5"/><path class="sk-l1" d="M248 307.9C242 307.9 242 30.1 236 30.1"/><path class="sk-f1" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l1" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">Three ways to think</text><g class="mm-n"><path class="sk-l1" d="M7.9 54.9 C7.2 86.4, 9.5 121.6, 6.6 225.3 M6.8 52 C5.7 115.9, 4.8 180.9, 7.4 222.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">no thinking, for quick</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">tasks</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">Think High, for hard</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">ones</text><text class="sk-t" x="20" y="196" font-size="19.5" text-anchor="start">Think Max, with an</text><text class="sk-t" x="20" y="221" font-size="19.5" text-anchor="start">extra instruction</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="264.0" width="234" height="171.0" rx="10"/><path class="sk-l4 sk-thick" d="M248 320.0C242 320.0 242 284.5 236 284.5"/><path class="sk-l4" d="M248 321.6C242 321.6 242 286.1 236 286.1"/><path class="sk-f4" d="M11 264L223 264Q233 264 233 274L233 295Q233 305 223 305L11 305Q1 305 1 295L1 274Q1 264 11 264Z"/><path class="sk-l4" d="M10.7 264.7 C54.5 263, 94.8 264.8, 223.8 263.5 M11.2 264.4 C94.1 263.6, 178 264.5, 223.8 264.8 M223 264 C229.8 266, 233.3 269.4, 234.3 273.7 M222 264.1 C229.9 261.9, 235.1 269.1, 234.6 274.7 M233.6 272.7 C233.8 281, 231.4 290.4, 233.8 297 M232 274.5 C233.5 282.1, 232.9 290.6, 232.9 293.9 M233 295 C231.3 302.5, 227.8 304.8, 221.9 306.6 M234 295.8 C231.6 303.6, 231.5 304.2, 225.1 306.3 M224.3 306.1 C177.5 306.1, 132.9 306.9, 12.9 303.1 M223 305.9 C157.7 304.2, 91.6 304.9, 10.2 305.1 M11 305 C2.6 303, 3 302.3, 1.4 297 M10.4 303.4 C5.7 305.5, 1.8 302.4, 1.1 296.5 M2.9 294.7 C-0.9 288.7, 1.1 285.5, 2.2 271.9 M1.9 295.2 C1.5 286.8, 1.8 278.7, 0.5 274.1 M1 274 C2.5 265.7, 2.5 263.8, 11.4 265.8 M2.7 274.2 C2.2 269.3, 6.8 265.1, 9.4 266.2 M11 264 C11 264, 11 264, 11 264 M11 264 C11 264, 11 264, 11 264"/><text class="sk-t sk-b" x="117" y="291.1" font-size="19.5" text-anchor="middle">A judge that reasons</text><g class="mm-n"><path class="sk-l4" d="M5.4 308.6 C6.7 333.2, 8.5 354.6, 4.9 423.1 M7.6 308.6 C7.4 332, 7.9 356.2, 6.1 421.6"/><text class="sk-t" x="20" y="334" font-size="19.5" text-anchor="start">used in training, with</text><text class="sk-t" x="20" y="359" font-size="19.5" text-anchor="start">a list of criteria</text><text class="sk-t" x="20" y="393" font-size="19.5" text-anchor="start">one network answers</text><text class="sk-t" x="20" y="418" font-size="19.5" text-anchor="start">and judges</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="461.0" width="234" height="171.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 333.8C242 333.8 242 481.5 236 481.5"/><path class="sk-l2" d="M248 335.4C242 335.4 242 483.1 236 483.1"/><path class="sk-f2" d="M11 461L223 461Q233 461 233 471L233 492Q233 502 223 502L11 502Q1 502 1 492L1 471Q1 461 11 461Z"/><path class="sk-l2" d="M12.4 459.6 C53.9 461.2, 97.6 461.4, 222.3 461.3 M11.8 461.9 C61.6 460.1, 111.5 459.8, 222.6 461.3 M223 461 C230.8 462, 233.8 464.4, 235 473 M224.7 460.7 C227.7 462.3, 231.6 463.1, 235.5 470.1 M234.2 470.8 C233.4 476.8, 232.5 482.1, 234.9 493.9 M234 471.8 C233.2 477, 233 483.1, 232.3 491.2 M233 492 C230.9 500.7, 231.3 501.8, 222.2 502.9 M233.7 493 C231.3 498.8, 230.8 504.4, 224.4 502 M221.6 500.8 C166.1 505.9, 114.2 505.2, 12.9 501 M223.8 502.8 C141.5 503, 61.4 502.2, 10.4 502.3 M11 502 C3.7 500.5, 2.9 500.4, -1 492.9 M12.7 500.6 C6.6 500.9, -1.3 499, -1.2 493.8 M0.9 494 C0 483.8, 0 476.6, 3 469.9 M1.2 491.2 C0.3 488.3, 0.5 483, 1.8 470.7 M1 471 C-1 463.8, 4.6 462.2, 10.5 462.2 M-0.9 469.8 C1.9 464, 3.4 462.3, 11.3 458.7 M11 461 C11 461, 11 461, 11 461 M11 461 C11 461, 11 461, 11 461"/><text class="sk-t sk-b" x="117" y="488.1" font-size="19.5" text-anchor="middle">Calling a tool</text><g class="mm-n"><path class="sk-l2" d="M7.3 507.7 C3.6 528.4, 4.8 552.2, 7.5 616.6 M6.1 506.2 C7.7 535.5, 7.4 563.3, 7 618"/><text class="sk-t" x="20" y="531" font-size="19.5" text-anchor="start">a special token stands</text><text class="sk-t" x="20" y="556" font-size="19.5" text-anchor="start">in each mark</text><text class="sk-t" x="20" y="590" font-size="19.5" text-anchor="start">plain text goes in</text><text class="sk-t" x="20" y="615" font-size="19.5" text-anchor="start">directly</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="116.0" width="234" height="171.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 313.1C358 313.1 358 136.5 364 136.5"/><path class="sk-l3" d="M352 314.7C358 314.7 358 138.1 364 138.1"/><path class="sk-f3" d="M377 116L589 116Q599 116 599 126L599 147Q599 157 589 157L377 157Q367 157 367 147L367 126Q367 116 377 116Z"/><path class="sk-l3" d="M376.2 116.5 C419.3 113.6, 462.5 115.9, 590.6 117.1 M376.6 115.5 C435.6 117.5, 493.8 116.2, 589.4 115.8 M589 116 C597.8 116, 600.4 117.4, 597.4 126 M589 115.2 C596.6 115.7, 599.2 120.1, 597.3 123.6 M600.8 127 C599.7 130.5, 600.2 135.9, 597.7 148.9 M599.8 125 C598.3 134, 598.5 142, 600 146.4 M599 147 C600.9 152.4, 596.4 156.8, 588.4 157.3 M599.5 148.2 C596.9 151.9, 596.1 157.5, 589.7 155.6 M588.7 157.3 C524.6 155, 457.6 156.6, 378.9 156.8 M588.7 157.8 C535.6 158, 483.8 157.5, 376.7 157.5 M377 157 C370.8 156, 368.8 152.1, 367 146.9 M376.6 155.7 C368.4 159.4, 366.5 153.5, 367.7 149.2 M364.9 147 C366.4 141.2, 368.7 134.1, 365.3 125.9 M366.4 147.5 C366.8 141.4, 366.8 136.9, 366.9 125.2 M367 126 C365.8 120, 368.2 114.2, 375.6 116.6 M366 127.7 C367.7 121.7, 371.1 117.6, 379.2 114.2 M377 116 C377 116, 377 116, 377 116 M377 116 C377 116, 377 116, 377 116"/><text class="sk-t sk-b" x="483" y="143.1" font-size="19.5" text-anchor="middle">Keep the notes?</text><g class="mm-n"><path class="sk-l3" d="M370.8 160.4 C373.8 181.5, 370.1 207.8, 371.8 272.4 M372.9 161.8 C371.8 194.9, 372.9 228.4, 374 272.5"/><text class="sk-t" x="386" y="186" font-size="19.5" text-anchor="start">with tools: send back</text><text class="sk-t" x="386" y="211" font-size="19.5" text-anchor="start">and keep old thinking</text><text class="sk-t" x="386" y="245" font-size="19.5" text-anchor="start">in a chat: drop the old</text><text class="sk-t" x="386" y="270" font-size="19.5" text-anchor="start">thinking</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="353.0" width="234" height="171.0" rx="10"/><path class="sk-l0 sk-thick" d="M352 326.9C358 326.9 358 373.5 364 373.5"/><path class="sk-l0" d="M352 328.5C358 328.5 358 375.1 364 375.1"/><path class="sk-f0" d="M377 353L589 353Q599 353 599 363L599 384Q599 394 589 394L377 394Q367 394 367 384L367 363Q367 353 377 353Z"/><path class="sk-l0" d="M377.8 351.5 C418.6 356.8, 461.4 353.5, 589.1 354.8 M377.3 353 C445.5 352, 512.1 351.5, 588.3 352.3 M589 353 C594.4 352, 600.9 356.9, 598.2 361 M587.3 351.7 C594.4 351.1, 600.8 354.1, 598.2 364.1 M597 365.2 C599.9 370.5, 597.4 376.1, 598.8 385.8 M599.6 362.3 C599.6 368.8, 600.2 374.5, 599.5 383.7 M599 384 C600.5 390.6, 595.5 393.7, 588.7 393.7 M599.2 385.4 C596.6 392.2, 595.4 392.6, 589.1 396.2 M589.8 395.8 C513.2 390.9, 438.9 391, 378.9 394.7 M589.6 394.8 C521.4 394.9, 453.6 394.8, 376.9 394.7 M377 394 C371.8 393.5, 368.8 390.2, 369.1 382.9 M379 392.9 C369.2 394.8, 368.4 390.1, 365.4 386.5 M367.3 382 C367.3 380.6, 367.7 373.6, 366.1 363.9 M367.8 383.5 C367.9 378.7, 367.6 372.8, 366.1 363.9 M367 363 C366.6 358.1, 370.2 352.7, 379.1 353 M366.8 363.3 C367.4 356.3, 372.8 354.8, 376 351.7 M377 353 C377 353, 377 353, 377 353 M377 353 C377 353, 377 353, 377 353"/><text class="sk-t sk-b" x="483" y="380.1" font-size="19.5" text-anchor="middle">Side questions</text><g class="mm-n"><path class="sk-l0" d="M372.7 399.6 C373.6 421.1, 373.7 441, 374.4 510.3 M373.7 397.2 C372.1 436.3, 372.5 475.5, 372.7 508.9"/><text class="sk-t" x="386" y="423" font-size="19.5" text-anchor="start">a special token names</text><text class="sk-t" x="386" y="448" font-size="19.5" text-anchor="start">the task</text><text class="sk-t" x="386" y="482" font-size="19.5" text-anchor="start">the memory is used</text><text class="sk-t" x="386" y="507" font-size="19.5" text-anchor="start">again</text></g></g></svg><figcaption>The whole page: how long V4 thinks, what it keeps in mind, and how it calls a tool.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [DeepSeek's code for the prompt](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/tree/main/encoding) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)

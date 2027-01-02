---
title: "What Goes Into the Window?"
description: "How much of a long story a model should see at once: put the near things in, leave a pointer to the rest, and walk from ID to ID when more is needed."
part: 4
covers: "§3.3 and Figure 8"
date: 2027-01-02
tags: [agents, context-window, context-engineering, retrieval, llm]
---

Your desk has room for five sheets of paper. The archive in the cellar has a million. You work on the blank page today. Which five do you bring up?

If you bring too many, you find nothing on the desk. If you bring too few, you run to the cellar all day. A model with a limited window has the same problem, for every single message.

## Too much, too little {§3.3}

> [!PAPER] · §3.3
>
> **What it says:** "Inject too much, and the window fills up, diluting the model's attention. Inject too little, and the model has to call tools again and again to read context, which adds execution steps. Wasting the context window is wasting the model's intelligence."
>
> **What it means:**
>
> Both mistakes have a price. A full window hides the important line between a thousand others, and each later call reads it all again. An empty window means trips: each trip to fetch something is one more tool call and one more model call.

> [!PAPER] · §3.3
>
> **What it says:** "We can therefore treat the limited context window as a cache."
>
> **What it means:**
>
> A cache is a small, quick store in front of a large, slow one. A processor keeps the numbers that it will soon need close to it, and the rest in main memory. Here the window is the small store, and the database with all messages is the large one.

{{FIG:rk4_desk|The window is the desk. What lies near the current message goes onto it. For the rest, a slip of paper says where to look.}}

Two moves are enough for everything that follows:

> [!DEFINITION] Inline
> Put a piece of information directly into the window, because it will probably be needed soon. It saves a trip.

> [!DEFINITION] Spill
> Keep the full text outside, and leave only a short summary or a pointer in the window. It saves space.

And how do we guess what will be needed soon? By nearness. What is close in time or place to the current message is likely to matter. Computer people call this **locality**.

## Packing in three steps {§3.3}

The essay gives a recipe. Take message 42, where Alice calls the agent about the blank page.

1. **Start very small.** Only the ID of the message and a short summary.
2. **Add the neighbours.** The IDs of things that belong to it, here the Thread and the Worker. The first 50 characters of the content. The messages around it, and the one it answers.
3. **Cap the rest.** Each long text gets a small limit. Above it, cut, and leave a pointer to where the text goes on.

What do such limits look like in real code? The open prototype works in two rounds. First, its main session gets a small card: the first 600 characters of the message, and a line of what it answers. Alice's message is a clear request, so this is enough to begin.

But take a complaint that asks for nothing: "The page is blank again." Should the agent act on its own? To judge that, the main session can ask for a larger view. This view has plain numbers too:

{{FIG:card|The larger view that the prototype's main session can ask for. Near messages show more of their text. The first five are an exception: they show how the talk began.}}

The message itself may now have 4,000 characters. The two messages before it and the two after it get 1,200 each. Of the rest, the first five messages of the Thread, and those within five places, get 400 each. Every other message that was loaded becomes a stub with 50 characters.

### How large can the view become?

We can work out the worst case for the text of the Thread. Besides the Trigger itself, at most 15 messages lie in the window: the first five, five before and five after. Four of them are the near ones. Let $$n$$ be the number of messages that were loaded, with the Trigger. For $$n \ge 16$$:

$$
\text{text} \le 4{,}000 + 4 \times 1{,}200 + 11 \times 400 + 50 \, (n - 16)
$$

**By hand.** The first three terms give $$4{,}000 + 4{,}800 + 4{,}400 = 13{,}200$$ characters. For $$n = 100$$ messages, the stubs add $$50 \times 84 = 4{,}200$$. Together at most 17,400 characters, however long each message is. Names, IDs, related tasks and other waiting messages come on top.

The last term shows something that is easy to miss: the view still grows. In a long Thread, each further message that is loaded adds a stub of up to 50 characters. The prototype stops loading after ten pages of messages, unless you change the setting.

We let Threads of different lengths run through these rules, with 600 characters in each message. Our script always loads the whole Thread. Its second half belongs to the next section.

[![Terminal: the size of a card, and a walk through linked objects](/img/papers/deepseek-superagent/sa_part4_recall-run.png)](/img/papers/deepseek-superagent/sa_part4_recall-run.png)

{{FIG:grow|Our own copy of these limits, in Python. The whole Thread grows by about 610 characters for each message, and the view of a long Thread by about 60, with the names and IDs.}}

With 200 messages, the whole Thread has 122,289 characters, and the view has 16,955. That is 14% of it.

## Following the thread back {§3.3, Figure 8}

Now it is evening. In another channel, somebody asks the Router: "What happened with that blank page?"

The Router no longer has the story in its window. The details went to a Worker by pass-through, [as Part 3 showed](part-3-which-messages-matter.md), and old tasks had to make room. Is the story lost?

Say that the Router has found one piece of it: message 42. (How it finds the first piece, the essay does not say.)

> [!PAPER] · §3.3 · Figure 8
> [![From a Trigger to a Thread, to a Worker, to a second Thread](/img/papers/deepseek-superagent/fig08-chain-of-recall.png)](/img/papers/deepseek-superagent/fig08-chain-of-recall.png)
>
> **What it says:** "Chain of Recall: each recalled object inlines the IDs of next-hop objects, letting context expand hop by hop along references"
>
> **What it means:**
>
> Begin on the left. Trigger 42 carries two IDs: Thread 08 and Worker 03. The model opens the Thread and sees the talk. Then it opens Worker 03. The answer is short, and it names Thread 15. The model opens that one, and there is the pull request with the failed test.
>
> Nobody loaded the whole archive. Every answer was small, and every answer held the next door handle.

{{FIG:rk4_hops|Each card names the next cards. The model walks only as far as it needs.}}

It works because every object in the system has an ID, and because each card shows the IDs of its relatives. Together they form a net. The essay calls it a reference graph. You have used such a net yourself: it is how you read an encyclopedia on the web, from link to link.

### We walk it

We built a toy store with the essay's own IDs, and filled the long parts with made-up text. One read tool returns up to 400 characters of text, a note if it was cut, and the IDs. We hand the script message 42 to start. After that, it may only open an ID that an earlier answer has shown. We chose the way. The store is small, so some IDs on the cards lead to nothing.

The walk is table B in the terminal picture of the last section. We counted tokens with the tokenizer of Qwen2.5. Four small reads bring 461 new tokens into the window. Everything in the store at once would bring 9,657 tokens, 21 times as much.

{{SCENE:pp_sa_recall|The walk from message 42 to the pull request, as cards in space. Then load everything, or remove one link.}}

{{FIG:walk|Our toy store. Four short reads, one after another, against loading everything once.}}

But count the other side too. If the model reads one card after another, four reads are four more calls. Each call has its waiting time, and each reads the earlier cards again. So the walk pays off when the archive is large and only a few cards matter. For a story with three short messages, just put all of it in.

> [!WARNING] What this test does not show
> No model took part. We knew the way, so there were no wrong turns. A real model may open the wrong card or stop too early. And a chain holds only as long as its links. We removed the link from Worker 03 to Thread 15, and the walk stopped there. The essay reports no test of how often recall succeeds.

The essay is careful about the same point. The chain "reduces how much earlier information the Router layer loses". It does not say that nothing is lost. Memory over many months is [still open](part-9-open-problems-and-the-agents-you-know.md).

> [!TIP] Try it yourself
> Use the prototype's limits. A Thread has 46 messages, and every one is extremely long. The Trigger is in the middle. How many characters of Thread text can the larger view have at most?

<details><summary>The answer</summary>

$$13{,}200 + 50 \times (46 - 16) = 13{,}200 + 1{,}500 = 14{,}700$$ characters.

</details>

> [!WARNING] A common mistake
> "With a window of a million tokens, we can stop choosing." A larger desk holds more paper. But each step reads all of it again, and the important line is still one line among many.

> [!TAKEAWAYS]
> - The window is a cache: small, quick, and worth a good choice.
> - Inline puts the near things in. Spill leaves a pointer to the rest.
> - The prototype's larger view shows 4,000 characters of the message itself, then 1,200, 400 and 50 for the others.
> - Every object has an ID, and every card shows the IDs of its relatives. So the model can walk back to an old story.
> - Our walk brought in 461 tokens in place of 9,657, and paid with extra steps.

## Check yourself

<details><summary>What do you save with Inline, and what with Spill?</summary>

Inline saves trips to fetch text. Spill saves space in the window.

</details>

<details><summary>Why can the Router not simply remember every task?</summary>

It can see events and gets short reports. But over weeks, the details of all tasks together would not fit into its window.

</details>

<details><summary>In the walk, what happens if the card of Worker 03 does not name Thread 15?</summary>

The walk stops at Worker 03. To find the pull request, the model needs another link, or a separate tool for searching.

</details>

The agent has understood that something is broken. Must it now wait until somebody asks for a fix? [Part 5](part-5-act-early-and-keep-talking.md) starts before that.

## The page on one map

{{MAP:part-4-what-goes-into-the-window}}

## The essay and the code

[The essay, §3.3](https://x.com/DeepSeekHarness/status/2116857257245987236) · [the prototype's card limits](https://github.com/deepseek-ai/dsh-superagent-prototype/blob/main/src/app/assessment.ts) · [sa_part4_recall.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part4_recall.py)

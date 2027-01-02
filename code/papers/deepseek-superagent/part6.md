---
title: "Never Offline"
description: "How an agent survives a closed laptop, a killed process and a loop that goes nowhere: three things kept apart, and one guard outside. With a real process that we kill."
part: 6
covers: "§5, §5.1, §5.2, §6 and Figure 11"
date: 2027-01-02
tags: [agents, reliability, stateless, watchdog, llm]
---

At six, Alice closes her laptop and takes the train. The agent was in the middle of a fix. Is it now asleep in her bag?

With a normal local agent, yes. This page takes the agent apart, until a sleeping laptop no longer stops it. Then it sets a guard next to it, for the trouble that is not a crash.

## Three things tied to one machine {§5}

> [!PAPER] · §5
>
> **What it says:** "By default, local agents tie three things to one device: the compute that runs the Agent Loop, the session state that must persist, and the execution environment, such as code repositories and local toolchains."
>
> **What it means:**
>
> Think of a cook, a recipe book with notes, and a kitchen. The cook is the **loop** that thinks. The notes are the **session**: everything that happened so far. The kitchen is the **environment**: the code, the tools, the private keys.
>
> On a laptop, all three go to sleep together. But they are very different things. So the essay cuts twice.

{{FIG:parts|The three things, and what happens when its machine stops. Files that exist only on one machine still need their own backup.}}

## First cut: keep the notes outside {§5.1}

> [!PAPER] · §5.1
>
> **What it says:** "The compute that runs the Agent Loop can be stateless, and only the session state has to persist."
>
> **What it means:**
>
> Stateless means: the cook may think while cooking, but everything that another cook needs is written into the book. If this cook falls ill, another one opens the book and goes on.
>
> We know from the [background page](background-from-a-chat-window-to-an-always-on-agent.md) why this is easy for a language model. The model has no memory of its own between two calls. Somebody must hand it the history anyway.

So the loop runs in the cloud, in a container that can be replaced at any time. The sessions lie in a database.

### We pull the plug

Is it really that simple? We wrote a small worker that does ten steps, and then we killed it after step 6. This is not a polite stop. The signal is SIGKILL, and the program gets no chance to save anything. Then we started a new one.

[![Terminal: a worker is killed after step 6, with and without a database](/img/papers/deepseek-superagent/sa_part6_crash-run.png)](/img/papers/deepseek-superagent/sa_part6_crash-run.png)

{{FIG:crash|Our run. With notes in memory, the second worker begins again at step 1. With notes in a database, it begins at step 7.}}

Three lines make the difference. On start, count the steps in the database. After each step, write it down. Then confirm the write.

{{SCENE:pp_sa_crash|Ten steps as ten stairs. The worker is killed on the sixth. Choose where its notes are kept, and see where the next worker starts.}}

```python
if mode == 'database':                      # wake up and read the log
    done = db.execute('select count(*) from session').fetchone()[0]
...
if mode == 'database':                      # after each step
    db.execute('insert into session values (?)', (k,)); db.commit()
```

> [!WARNING] What this test does not show
> We killed the worker **between** two steps: it waited there until we did. What if it dies after it has sent a message, but before it has written this down? Then the next worker sends it again. Each step that touches the outside world needs its own care, for example a check whether the message is already there.

## Second cut: leave the kitchen where it is {§5.2}

The cook is now in the cloud. But the kitchen is Alice's laptop, with code that she has not saved to the server yet. How do the two meet?

> [!PAPER] · §5.2
>
> **What it says:** "But real working environments often include uncommitted local changes, private credentials, dependencies on intranet services, and specific hardware or toolchains. Syncing all of that is expensive, and it is easy to miss something."
>
> **What it means:**
>
> You could copy the kitchen into the cloud. But a real kitchen is full of small things that nobody has written down. There is the key in the drawer, and the oven that needs a trick. You will forget one. Or you could ask Alice to cook in the cloud from now on. She will not want that.

So the third way: leave it. Put one small helper program on the laptop, a **daemon**. It runs commands and sends back what they print. It keeps no history.

> [!PAPER] · §5.2 · Figure 11
> [![The loop and the database in the cloud, three environments below](/img/papers/deepseek-superagent/fig11-separation.png)](/img/papers/deepseek-superagent/fig11-separation.png)
>
> **What it says:** "Compute-storage separation and decoupled execution environments: in the cloud, the Agent Loop is separate from persistent state and reaches different execution environments on demand through endpoint daemons"
>
> **What it means:**
>
> Above the dashed line is the cloud, with the loop and the database. Below it are the places where the work happens: a developer's machine, a machine in the cloud, and a device that is not always online. Each has its small daemon.

{{FIG:rk6_house|The thinking is in the cloud, the hands are where the work is. When the laptop sleeps, only its own jobs wait.}}

What happens at six o'clock now? The loop still runs. It can answer in the chat, and it can use other machines. Only the steps that need **this** laptop wait. When the laptop is online again, they start by themselves.

The essay calls this BYOM, bring your own machine. It names [a post by Anthropic](https://www.anthropic.com/research/managed-agents) with the same idea, called "Decoupling the brain from the hands". That post is mainly about closed-off machines that are started when they are needed. Anthropic reports that the median time to the first token of an answer fell by about 60% after the split. The brain no longer had to wait for the hands to start. That number is Anthropic's, for its own service, and the essay does not claim it.

None of this second cut is in the open prototype. It runs on one machine.

## The guard outside {§6}

Everything is now online. Is everything fine?

> [!PAPER] · §6
>
> **What it says:** "Many anomalies are not crashes: the process is still running, but the model is stuck in an unproductive loop or has drifted from its goal."
>
> **What it means:**
>
> A normal guard asks: "Are you alive?"
>
> Now take a Worker that tries the same wrong repair for the fortieth time. Its answer is: "Yes, and very busy!"
>
> So this guard must ask a second question: "What is **new** since I last came by?"

> [!DEFINITION] Watchdog
> A separate agent session outside the main system. A timer wakes it. It looks for errors, and it lets a model judge whether each Worker makes real progress. It also repairs what it can, and looks again until the trouble is gone.

{{FIG:rk6_guard|The first guard checks the heartbeat. The second one also looks at what was done.}}

Why outside? If the building burns, a fire alarm inside the same cable also burns. The guard must not depend on what it guards. And since it is an agent with tools, a person can simply ask it: "Why did the font task stop?"

### How long does trouble stay hidden?

Say that the guard comes every $$V$$ minutes. A crash can happen at any moment between two visits. If every moment is equally likely, it stays hidden for half of the interval on average:

$$
\text{crash: } \frac{V}{2} \qquad\qquad \text{loop: } \frac{V}{2} + V = \frac{3V}{2}
$$

A loop takes longer, if one look is not enough. In our model, the guard sees the state at the first visit. Only at the second visit can it say that nothing has changed.

**By hand.** With a visit every 20 minutes, a crash costs 10 minutes and a loop costs 30. With as many crashes as loops, the mean is $$(10 + 30) / 2 = 20$$ minutes.

To check this, we simulated 600 workers. Of these, 100 crash and 100 fall into a loop, at a random moment in the first hour. Each run ends after two hours, so there is always time for two visits. Trouble that nobody has found counts until the end. The lost time is the mean over the 200 bad cases:

[![Terminal: lost time with a heartbeat check, and with a progress check](/img/papers/deepseek-superagent/sa_part6_watchdog-run.png)](/img/papers/deepseek-superagent/sa_part6_watchdog-run.png)

{{FIG:watch|Our simulation. Asking only "are you alive?" never finds a loop, however often you ask. Asking for progress finds all of them, here with a perfect sense of progress.}}

See how flat the upper line is. Coming more often finds the crashes sooner. But all 100 loops stay hidden, because the guard asks the wrong question.

> [!WARNING] What this simulation does not show
> Our guard sees progress perfectly. A real one is a model that reads notes and must decide if "I try another way" is a new idea or the same one again. It can be wrong in both directions. We also measure only the time until trouble is found, not the repair.
>
> The essay gives no interval, no rate of false alarms and no test for the Watchdog.

The prototype has something smaller. Its guide shows the operator how to set up a health check every hour, from outside. That check tries to restart the agent after an unexpected failure, and reports problems that need a person. An agent that was stopped on purpose stays stopped. The check does not judge whether a Worker makes progress.

> [!TIP] Try it yourself
> Your guard comes every 10 minutes. Three crashes and one loop happen in a night. How many minutes are lost in total, on average?

<details><summary>The answer</summary>

Each crash 5 minutes, the loop 15: $$3 \times 5 + 15 = 30$$ minutes.

</details>

> [!WARNING] A common mistake
> "The agent runs in the cloud, so my code is in the cloud too." Not as a whole: the files stay on your machine. But what the agent reads from them, and what the commands print, can go up to the model. That is why [Part 9](part-9-open-problems-and-the-agents-you-know.md) talks about keys.

> [!TAKEAWAYS]
> - Cut one: the loop keeps nothing that would be missed, and a database keeps every session. Any new container can go on.
> - Cut two: the loop thinks in the cloud, and small daemons run the commands where the code lives.
> - In our test, a killed worker with a database went on at step 7. Without one, it began again at step 1.
> - The Watchdog sits outside and asks for progress, not only for a heartbeat.
> - In our model, a crash stays hidden for V / 2 on average, and a loop for 3V / 2.

## Check yourself

<details><summary>Why may the cook be replaced, but not the book?</summary>

A new loop can read the session and go on. A lost session cannot be made again.

</details>

<details><summary>Alice's laptop is asleep. What can the agent still do?</summary>

Answer people, think, and work on other machines. Only commands for this laptop wait.

</details>

<details><summary>Why does a heartbeat never find a loop?</summary>

A Worker in a loop is alive and busy. The answer to "are you alive?" is yes, each time.

</details>

The building is complete. Does it work better than one agent with helpers? [Part 7](part-7-the-team-chat-test.md) looks at DeepSeek's test.

## The page on one map

{{MAP:part-6-never-offline}}

## The essay and the code

[The essay, §5 and §6](https://x.com/DeepSeekHarness/status/2116857257245987236) · [Anthropic, Decoupling the brain from the hands](https://www.anthropic.com/research/managed-agents) · [sa_part6_crash.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part6_crash.py) · [sa_part6_watchdog.py](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/sa_part6_watchdog.py)

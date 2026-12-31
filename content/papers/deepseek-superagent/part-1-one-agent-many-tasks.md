---
title: "One Agent, Many Tasks"
description: "Why many agent tasks hit a human-attention ceiling, and DeepSeek's answer: a Router and Workers, Triggers, filtering, pass-through and acting ahead."
part: 1
covers: "§1 to §3, Figures 1 to 9"
date: 2026-11-19
draft: true
tags: [agents, super-agent, multi-agent, proactive-agents, harness-engineering]
---

One agent can now finish one coding task with little help. Give it ten tasks, from ten people, in a busy group chat, and it falls apart. This part reads how DeepSeek's Harness team designs an agent that a whole team can share: what breaks, what the two levels of the design are, and how the agent turns a noisy stream of messages into a few decisions.

> [!DEFINITION] Definition boxes
> A yellow box like this explains one technical word, the first time that the word occurs. If you know the word, skip the box.

## A busy morning

Start with a small team. Five people build a desktop chat app. They talk in one group chat, keep the code in one GitHub repository, and every pull request runs tests in CI. They have added one agent to the chat and to GitHub. Here is part of one morning, made from the stories in the essay's own figures:

- User B asks for separate font settings for body text, code and the terminal. A maintainer tags the agent: please add it.
- In a side group the agent does not watch, someone asks where to eat lunch.
- User A complains that clicking a session in the unfocused window starts a rename, and that it happens to them many times a day. Nobody tags the agent.
- A third person reports that the page sometimes goes blank when switching sessions. Someone else reproduces it and sees a null pointer exception, then tags the agent: please find it and fix it.
- A pull request for that fix opens. CI reports a failed unit test. A reviewer asks for a null-check test.
- Someone says the new version's UI looks quite clean.
- A discussion starts about tildes in model output that show up as strikethrough.
- On GitHub, a maintainer and a designer disagree with the agent's first layout of the font settings.

> [!DEFINITION] Pull request and CI
> A **pull request** is a proposed code change on GitHub that others review before it is merged. **CI** (continuous integration) is the set of tests that run automatically on every pull request.

That is eight kinds of message, about four pieces of real work, mixed with chatter. Now give this morning to a normal coding agent in one chat session. It reads the first request and starts work. Every new message stops it. It must remember which comment belongs to which task, and it posts its tool logs into a chat where people only wanted an answer. If you open one session per task instead, the font task in the chat and the same font task on GitHub become two agents that do not know each other.

The essay is about this morning. We follow it through both parts.

## The ceiling is attention {§1}

> [!PAPER] · §1
>
> **What it says:** "In our experience, a person can usually follow only 3 to 5 active sessions at once. With these designs, a single task is limited by model capability, but multi-tasking is limited by human attention."
>
> **What it means:**
>
> A coding agent today works in a **session**: one conversation with its own history. To run five tasks, you open five sessions, and you become the scheduler. You switch windows, you remember that session 3 knows about the bug and session 4 does not, and you answer each one's questions. The essay's claim is that this job, not the model, now sets the limit. Past 3 to 5 sessions, a person loses track.
>
> The number is the team's experience, not a measurement. The point is simple: as each task needs less help, the number of tasks a person can hold in mind becomes the limit.

> [!DEFINITION] Session
> One running conversation between a person and an agent: the messages, the model's answers and its tool calls, kept in order. The model sees the session's history in its context window on every step. Two sessions do not see each other's history.

> [!DEFINITION] Context window
> The text a model can read in one call, counted in tokens. Everything the model knows about a task at that moment must be in it. Text outside it does not exist for the model.

> [!DEFINITION] ReAct loop
> The basic loop of an agent: the model reasons, calls a tool (act), reads the result (observe), and repeats until it answers. It runs one step at a time. The [reasoning patterns chapter](/books/agentic-systems/03-reasoning-patterns/) builds one.

> [!PAPER] · §1
>
> **What it says:** adding connectors to a local single-session agent lets it receive outside messages, "but its basic limitations remain. It still runs in one synchronous session that blocks on long operations, contexts from different tasks get mixed together, and everything stops whenever the local device goes offline."
>
> **What it means:**
>
> This sentence lists the three problems that the rest of the essay solves. A session that **blocks** cannot answer anyone while a long command runs. **Mixed contexts** means the font task's details and the bug's stack trace sit in one history, and each task's work reads the other's noise. **Offline** means the agent lives on your laptop: close the lid, and the team's agent stops.
>
> The essay's answer is to stop treating the session as the agent. In its words, the agent "should be one continuous entity that keeps its context across sessions and works on several complex tasks at once, without the tasks interfering with each other." It calls this kind of agent, and the system around it, a **Super-agent**.

> [!DEFINITION] Super-agent
> DeepSeek's name for one always-on agent that people reach where they already work, such as a group chat and GitHub, and that runs many tasks at once behind one identity. "Super" means one level above the working agents, the way a subagent is one level below, not greater intelligence (a team member's explanation; see Research notes).

### Two real stories

The essay shows its internal Super-agent at work in two figures. They are the best short definition of what it wants.

> [!PAPER] · §1 · Figure 1
> [![Figure 1 of the essay: ten messages. In IM, User B asks for separately configurable fonts, a maintainer tags the Super-agent, and it reports a pull request with three font rows. User B asks for separate sizes, and it adds them to the same pull request. On GitHub, a maintainer asks for a collapsible section, the agent adds one, a designer asks to expand from the font size row instead, and the agent changes it. Back in IM, the agent says the pull request is merged.](/img/papers/deepseek-superagent/fig01-cross-channel.png)](/img/papers/deepseek-superagent/fig01-cross-channel.png)
>
> **What it says:** "if a user asks for Plan A in IM and later switches to Plan B in a GitHub Pull Request comment, the agent understands the change and adjusts what it is doing."
>
> **What it means:**
>
> Read the channel tags on the left. The request starts in the group chat (IM, instant messaging). The design review happens on GitHub, where a maintainer and then a designer change the plan twice. The agent's last message goes back to the chat where the request began.
>
> Nobody had to tell the agent that the GitHub comments and the chat request were the same task. That is the first property the essay wants: people should never wonder whether "session X has information Y".

> [!PAPER] · §1 · Figure 2
> [![Figure 2 of the essay: a public product group chat with many daily messages. User A says that clicking a session while the window is unfocused is treated as a double-click and starts a rename. Nobody mentions or assigns the Super-agent; it reproduces and investigates in the background, then reports a pull request with before and after screenshots, and the root cause: Electron swallows the click that activates the window, so the next click carries detail=2 and counts as a double-click.](/img/papers/deepseek-superagent/fig02-proactive-fix.png)](/img/papers/deepseek-superagent/fig02-proactive-fix.png)
>
> **What it says:** the agent "monitors feedback in public group chats and, even when no one @-mentions it, finds root causes on its own and opens Pull Requests to fix them".
>
> **What it means:**
>
> This is User A from our busy morning. Nobody asked the agent for anything. It heard a concrete bug, reproduced it quietly, found the cause in the Electron framework the app is built on, and came back only with a finished fix. Two ideas later in this part make this possible: the agent listens to events, and it can start work before anyone asks.

## Four characteristics {§1}

The essay names four things a Super-agent must be. They are the goals; the design is how to reach them.

> [!PAPER] · §1
>
> **What it says:** "Continuous" (it "always feels like one agent"), "Productive" ("It can take the next instruction before the previous command or task has finished"), "Proactive" ("acts on anything worth handling, and stays quiet otherwise") and "Persistent" ("always online" and "recovers automatically from anomalies"). "No single ReAct loop can provide all four characteristics at once, so they have to come from the system architecture around it."
>
> **What it means:**
>
> We use DeepSeek's own words for the four characteristics: **Continuous**, **Productive**, **Proactive** and **Persistent**. Productive here means fast answers and many tasks in parallel.
>
> The last sentence is the thesis. A better model does not fix this. One ReAct loop runs one step at a time, sees one context and stops when its machine stops. The four properties must come from the system around the loop, the same way a database's reliability comes from logs and replicas, not from a faster disk.

The essay then maps each property to modules, numbered by its sections:

| Characteristic | What it means on our busy morning | Module that gives it |
|---|---|---|
| Continuous | the font task is one task in the chat and on GitHub | two-level architecture (§2), full-duplex multi-channel interaction (§4) |
| Productive | the font task and the bug fix run at the same time; the agent answers a new question mid-task | two-level architecture (§2), full-duplex (§4) |
| Proactive | the double-click bug gets fixed with nobody asking; the lunch question gets silence | event-driven Triggers (§3) |
| Persistent | the agent keeps working when a laptop sleeps, and recovers from errors | separating compute, state and environments (§5), Watchdog (§6) |

> [!PAPER] · §1 · Figure 3
> [![Figure 3 of the essay: the overall architecture. Event Triggers (chat, pull request, CI) go to a Two-Stage Filter (fast and slow path), then to the Router Layer (shared context, routing and interaction), which talks to Interaction Channels (IM, GitHub, email) and fans out to Worker Sessions with isolated context. A dashed Subscription Pass-through arrow goes from the filter straight to Worker Session 1. Worker Session N reaches Environments through lightweight daemons. Router and Workers store state in a Session Database, and a Watchdog watches from outside.](/img/papers/deepseek-superagent/fig03-architecture.png)](/img/papers/deepseek-superagent/fig03-architecture.png)
>
> **What it says:** "The modules labeled [2] through [6] are covered in Sections 2 through 6".
>
> **What it means:**
>
> This is the map for both parts. Follow one event from the top left. A message arrives as a **Trigger** [3]. A **two-stage filter** [3] drops most of them. What is left goes to the **Router** [2], which answers people on their channels [4] and starts **Worker Sessions** [2]. The blue dashed arrow is the shortcut of §3.2: once a Worker owns a conversation, later messages in it skip the Router. Workers reach real machines through small **daemons** [5]. Every session's state lives in a **database** [5], and a **Watchdog** [6] watches the whole system from outside.
>
> Part 1 covers [2] and [3]. Part 2 covers [4], [5] and [6], and the experiments.

## One session for all, or one per event? {§2}

Before the solution, the essay states the trade-off that forces it.

> [!PAPER] · §2
>
> **What it says:** routing every event to one session "gives the most continuous context", but "a ReAct loop runs one step at a time", so "throughput stays low", and "The intermediate details of different tasks also end up interleaved in one context, which degrades the results." Giving every event its own session "maximizes concurrent throughput", but "the lack of a shared global context leaves their results disconnected. Several sessions replying to the user separately also make the interaction confusing."
>
> **What it means:**
>
> This is the central trade-off of the essay: **continuity against throughput**. One session for everything knows everything, but does one thing at a time. One session per event does everything at once, but nobody knows the whole picture, and the team hears from many voices.
>
> On our morning, one session would fix the blank-screen bug while the font request waits, and would read every chat message in the middle of a stack trace. A session per event would put the reviewer's GitHub comment about the fonts in a fresh session that never saw the chat request.

<figure class="fig"><svg viewBox="0 0 740 236" role="img" aria-label="Three ways to organise sessions. One session for everything shares context but works one step at a time. A new session per event is fast but shares no context and replies with many voices. Two levels put the shared context in a Router and run Workers in parallel."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick t-strong" x="120.0" y="26.0" text-anchor="middle">One session for everything</text><rect class="box" x="28.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="56.0" y="56.0" text-anchor="middle">event 1</text><rect class="box" x="96.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="124.0" y="56.0" text-anchor="middle">event 2</text><rect class="box" x="164.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="192.0" y="56.0" text-anchor="middle">event 3</text><rect class="box-1" x="20.0" y="118.0" width="200.0" height="46.0" rx="8"/><text class="t-tick t-strong" x="120.0" y="138.0" text-anchor="middle">one Session</text><text class="t-tick" x="120.0" y="155.0" text-anchor="middle">reads and does everything</text><line class="edge" x1="56.0" y1="64.0" x2="94.4" y2="114.0" marker-end="url(#ah)"/><line class="edge" x1="124.0" y1="64.0" x2="121.6" y2="114.0" marker-end="url(#ah)"/><line class="edge" x1="192.0" y1="64.0" x2="148.8" y2="114.0" marker-end="url(#ah)"/><text class="t-tick" x="120.0" y="196.0" text-anchor="middle">shared context: yes</text><text class="t-tick" x="120.0" y="214.0" text-anchor="middle">speed: one step at a time</text><text class="t-tick t-strong" x="360.0" y="26.0" text-anchor="middle">A new session per event</text><rect class="box" x="268.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="296.0" y="56.0" text-anchor="middle">event 1</text><rect class="box" x="336.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="364.0" y="56.0" text-anchor="middle">event 2</text><rect class="box" x="404.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="432.0" y="56.0" text-anchor="middle">event 3</text><rect class="box-2" x="268.0" y="118.0" width="56.0" height="46.0" rx="8"/><text class="t-tick t-strong" x="296.0" y="145.0" text-anchor="middle">S1</text><line class="edge" x1="296.0" y1="64.0" x2="296.0" y2="114.0" marker-end="url(#ah)"/><rect class="box-2" x="336.0" y="118.0" width="56.0" height="46.0" rx="8"/><text class="t-tick t-strong" x="364.0" y="145.0" text-anchor="middle">S2</text><line class="edge" x1="364.0" y1="64.0" x2="364.0" y2="114.0" marker-end="url(#ah)"/><rect class="box-2" x="404.0" y="118.0" width="56.0" height="46.0" rx="8"/><text class="t-tick t-strong" x="432.0" y="145.0" text-anchor="middle">S3</text><line class="edge" x1="432.0" y1="64.0" x2="432.0" y2="114.0" marker-end="url(#ah)"/><text class="t-tick" x="360.0" y="196.0" text-anchor="middle">shared context: no</text><text class="t-tick" x="360.0" y="214.0" text-anchor="middle">speed: high, but many voices</text><text class="t-tick t-strong" x="600.0" y="26.0" text-anchor="middle">Two levels: Router + Workers</text><rect class="box" x="508.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="536.0" y="56.0" text-anchor="middle">event 1</text><rect class="box" x="576.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="604.0" y="56.0" text-anchor="middle">event 2</text><rect class="box" x="644.0" y="40.0" width="56.0" height="24.0" rx="6"/><text class="t-tick" x="672.0" y="56.0" text-anchor="middle">event 3</text><rect class="box-on" x="500.0" y="86.0" width="200.0" height="30.0" rx="8"/><text class="t-tick t-strong" x="600.0" y="106.0" text-anchor="middle">Router</text><line class="edge" x1="536.0" y1="64.0" x2="536.0" y2="82.0" marker-end="url(#ah)"/><line class="edge" x1="604.0" y1="64.0" x2="604.0" y2="82.0" marker-end="url(#ah)"/><line class="edge" x1="672.0" y1="64.0" x2="672.0" y2="82.0" marker-end="url(#ah)"/><rect class="box-1" x="508.0" y="144.0" width="56.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="536.0" y="163.0" text-anchor="middle">W1</text><line class="path" x1="536.0" y1="116.0" x2="536.0" y2="140.0" marker-end="url(#ah-on)"/><rect class="box-1" x="576.0" y="144.0" width="56.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="604.0" y="163.0" text-anchor="middle">W2</text><line class="path" x1="604.0" y1="116.0" x2="604.0" y2="140.0" marker-end="url(#ah-on)"/><rect class="box-1" x="644.0" y="144.0" width="56.0" height="28.0" rx="6"/><text class="t-tick t-strong" x="672.0" y="163.0" text-anchor="middle">W3</text><line class="path" x1="672.0" y1="116.0" x2="672.0" y2="140.0" marker-end="url(#ah-on)"/><text class="t-tick" x="600.0" y="196.0" text-anchor="middle">shared context: in the Router</text><text class="t-tick" x="600.0" y="214.0" text-anchor="middle">speed: Workers in parallel</text></svg><figcaption>Three ways to organise sessions. One session for everything keeps one shared context but works one step at a time. A new session per event is fast, but its sessions share nothing and each one replies. Two levels keep the shared context in a Router and let Workers run in parallel.</figcaption></figure>

> [!DEFINITION] Throughput
> How much work a system finishes per unit of time. Here: how many tasks the agent completes per hour, when many arrive at once.

### Our simulation: the busy morning, in a loop

To see the mechanism, we wrote a small simulation. **It is our simulation, not the paper's experiment.** Its sizes are not comparable to DeepSeek's results (a different workload, a single session with no prompt choice, and simplified costs); only the direction and the mechanism carry over. No model is called. A model call is a timer, and coding work is a timer too, as in DeepSeek's own test (Part 2 reads that test).

The morning has 300 messages in 60 minutes: 20 work requests, each followed by 2 to 4 follow-up messages and 1 to 3 CI messages on its thread, and the rest chatter. Each task needs 2 to 4 minutes of work. The time of a model call comes from a straight line through two numbers in the essay (§7.2): 2.5 seconds for one message, 3.9 seconds for 2.8 messages read together. We run each design five times with fixed seeds, as DeepSeek ran each design five times.

The single session is one loop. It works in blocking chunks of up to 60 seconds, and between chunks it must read everything that arrived:

```python
while i < len(msgs) or inbox or tasks:
    while i < len(msgs) and msgs[i]['t'] <= now:
        inbox.append(msgs[i]); i += 1
    if inbox:                                         # new messages stop the work
        batch, inbox = inbox[:CAP], inbox[CAP:]
        if tasks and tasks[0]['left'] < tasks[0]['work']:
            interrupted += 1                          # a task was half done
        now += call_time(len(batch)); calls += 1; read_turns += 1
        tasks += [dict(thread=m['thread'], t=m['t'], work=m['work'], left=m['work']) for m in batch if m['kind'] == 'request']
        continue
    if tasks:
        task = tasks[0]
        step = min(CHUNK, task['left'])
        now += step; task['left'] -= step; calls += 1    # one call starts the blocking run()
```

The two-level designs run one Router and one Worker per task at the same time, as an event simulation. Here is what the script printed:

```text
== A. One busy morning: 300 messages to one agent
run 0: 300 messages in 60 min: 20 request, 55 followup, 44 ci, 181 chatter
the first eight work-related messages of run 0, and who reads each one in the three designs:
    time  kind     thread  single    no pass-through    pass-through
    1.6m  request  T05     session   Router             Router
    3.6m  request  T19     session   Router             Router
    3.6m  ci       T05     session   Router -> Worker   Worker directly
    4.1m  request  T17     session   Router             Router
    4.6m  ci       T05     session   Router -> Worker   Worker directly
    4.6m  ci       T19     session   Router -> Worker   Worker directly
    4.9m  followup T05     session   Router -> Worker   Worker directly
    5.1m  followup T19     session   Router -> Worker   Worker directly
  (13 chatter messages arrived in the same minutes; every design reads them too, in the session or the Router)

== B. Task completion time (request to result message), 100 tasks = 20 tasks x 5 runs
  design                               p50 min  p95 min  max min  model calls/run
  single session                          18.5     33.7     37.3              186
  Router + Workers, no pass-through        3.4      4.1      4.3              469
  Router + Workers, pass-through           3.4      4.1      4.3              369
  single session: a half-done task was stopped for new messages 59 times per run;
  its last result came at minute 74 on average (the last request arrives before minute 45)
```

<figure class="fig"><svg viewBox="0 0 740 252" role="img" aria-label="Bar chart of our simulation. One session doing everything: p50 18.5 min, p95 33.7 min. Router and Workers, with or without pass-through: p50 3.4 min, p95 4.1 min."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Our simulation: minutes from work request to result (100 tasks per design)</text><text class="t-tick" x="240.0" y="74.0" text-anchor="end">One session does everything</text><g class="mark"><title>One session does everything, p50: 18.5 min</title><rect class="s1" x="250" y="52.0" width="184.9" height="15" rx="3"/></g><text class="t-val" x="440.9" y="64.0" text-anchor="start">p50 18.5</text><g class="mark"><title>One session does everything, p95: 33.7 min</title><rect class="s2" x="250" y="70.0" width="336.6" height="15" rx="3"/></g><text class="t-val" x="592.6" y="82.0" text-anchor="start">p95 33.7</text><text class="t-tick" x="240.0" y="126.0" text-anchor="end">Router + Workers, no pass-through</text><g class="mark"><title>Router + Workers, no pass-through, p50: 3.4 min</title><rect class="s1" x="250" y="104.0" width="33.8" height="15" rx="3"/></g><text class="t-val" x="289.8" y="116.0" text-anchor="start">p50 3.4</text><g class="mark"><title>Router + Workers, no pass-through, p95: 4.1 min</title><rect class="s2" x="250" y="122.0" width="41.5" height="15" rx="3"/></g><text class="t-val" x="297.5" y="134.0" text-anchor="start">p95 4.1</text><text class="t-tick" x="240.0" y="178.0" text-anchor="end">Router + Workers, pass-through</text><g class="mark"><title>Router + Workers, pass-through, p50: 3.4 min</title><rect class="s1" x="250" y="156.0" width="33.8" height="15" rx="3"/></g><text class="t-val" x="289.8" y="168.0" text-anchor="start">p50 3.4</text><g class="mark"><title>Router + Workers, pass-through, p95: 4.1 min</title><rect class="s2" x="250" y="174.0" width="41.5" height="15" rx="3"/></g><text class="t-val" x="297.5" y="186.0" text-anchor="start">p95 4.1</text><line class="grid" x1="250.0" y1="44" x2="250.0" y2="202"/><text class="t-tick" x="250.0" y="218.0" text-anchor="middle">0 min</text><line class="grid" x1="350.0" y1="44" x2="350.0" y2="202"/><text class="t-tick" x="350.0" y="218.0" text-anchor="middle">10 min</text><line class="grid" x1="450.0" y1="44" x2="450.0" y2="202"/><text class="t-tick" x="450.0" y="218.0" text-anchor="middle">20 min</text><line class="grid" x1="550.0" y1="44" x2="550.0" y2="202"/><text class="t-tick" x="550.0" y="218.0" text-anchor="middle">30 min</text><line class="grid" x1="650.0" y1="44" x2="650.0" y2="202"/><text class="t-tick" x="650.0" y="218.0" text-anchor="middle">40 min</text><text class="t-note" x="20.0" y="242.0" text-anchor="start">Same 300-message morning, 5 seeds. Timers stand in for model calls and coding work.</text></svg><figcaption>Our simulation, not the paper's experiment: minutes from a work request to its result, over 100 tasks per design. One session doing everything has a median of 18.5 minutes and a p95 of 33.7. With a Router and Workers the median is 3.4 and the p95 is 4.1, close to the 2 to 4 minutes of work itself. The sizes are not comparable to DeepSeek's results; only the direction carries over.</figcaption></figure>

> [!DEFINITION] p50 and p95
> Two percentiles of a list of times. **p50** (the median) is the time that half of the tasks beat. **p95** is the time that 95% of the tasks beat, so it describes the slow tail. A system can have a good p50 and a bad p95 when a few tasks wait far too long.

Read the table from the top. One session finished a task in a median of 18.5 minutes, and 5% of tasks took more than 33.7, for work that needs 2 to 4 minutes. Two things cost it. First, tasks wait in a line: the session finishes one before it starts the next. Second, the line moves slowly, because the session stopped a half-done task 59 times per run to read new messages. The last request arrives before minute 45, and the last result comes at minute 74.

With a Router and Workers, the median is 3.4 minutes and the p95 is 4.1. That is almost exactly the work itself. Each task gets its own Worker the moment the Router reads its request, so no task waits for another.

Do not read these sizes as a check of DeepSeek's numbers. DeepSeek's gap is much smaller (12.4 against 20.4 or 13.8 minutes at the median, Part 2), because its single session could delegate and often did, its tasks were longer, and its costs were real model calls. Our single session never delegates, and our costs are timers. What carries over is the direction and the mechanism: work that waits in one line and stops for every message finishes late.

Look at the last column too. The two-level design made about twice as many model calls per run (369 against 186), because a Router and 20 Workers each make their own calls. That is the price of speed. DeepSeek's real experiment shows a price in the same direction, in tokens (Part 2), but our call counts say nothing about its size. Our simulation cannot show the other cost of one session, the interleaving of tasks in one context, which the essay says "degrades the results", because a timer has no quality. We return to that limit in Part 2.

## The Router {§2.1}

The two-level architecture splits the work. The top level is the **Router layer**.

> [!PAPER] · §2.1
>
> **What it says:** "The Router layer is a long-lived global routing layer that receives human interaction from every entry point." It is "the system's global sequence point, coordination point, and memory." To avoid becoming a bottleneck, "the Router layer is designed not to execute tasks itself. It only interacts with humans and dispatches tasks, and it can run without a Bash tool at all."
>
> **What it means:**
>
> The Router is the one agent that people talk to. Every message from every channel reaches it, so it is the one place that knows all tasks and how they relate. "Sequence point" is a term from computer systems: a place where all events get one order. Here it means the Router decides what happened first and which message belongs to which task.
>
> Its rule is strict: it does not do the work. It answers people, starts tasks, passes messages along and reports results. It does not even need a shell. A Router that never runs a 10-minute build is never blocked for 10 minutes, so it can always answer the next message.

> [!DEFINITION] Router (Router layer)
> The long-lived top level of a Super-agent. It handles all talk with people on every channel, keeps the global memory of tasks, and dispatches work. It does not execute tasks. It can be one long session, which is DeepSeek's choice, or several.

> [!PAPER] · §2.1
>
> **What it says:** "An Agent Team usually breaks one complex task into steps and coordinates the roles that work on them." In a Super-agent, "the Router layer only dispatches tasks and tracks how they relate to each other at a high level. It does not break down individual tasks." And: "In our experience, the Router layer's work is often simpler than expected, and a lighter model can usually provide both speed and quality."
>
> **What it means:**
>
> A picture with one lead and many workers looks like the familiar **agent team**, where a lead plans a big task, splits it, and keeps the parts in step. That lead does heavy reasoning. The Router does not. It never splits the font task into "change the settings page" and "add tests". It hands the whole task to one Worker and remembers that it exists.
>
> Because its job is light, the Router can run on a smaller, faster model, while Workers use the strongest one.

> [!DEFINITION] Agent team
> A multi-agent setup where a lead agent splits one complex task into subtasks, assigns roles, and coordinates the members closely. It is different from a Router, which assigns whole, separate tasks.

### Batching, almost for free

One long Router session sounds like a bottleneck: every message in the company goes through one loop. The essay gives a reason it is not, and it comes from how model calls work.

> [!PAPER] · §2.1
>
> **What it says:** events (the Triggers of §3) "that arrive during one inference turn queue up and are processed together in the next turn." Because the Router's steps have "a long input and a short output", "Triggers merged into one LLM API call are computed in parallel during Prefill, so the time per request grows much more slowly than the batch size."
>
> **What it means:**
>
> When five messages arrive while the Router is thinking, it reads all five in its next call. Reading is cheap for a model: the input tokens are processed together, in parallel, in the **prefill** step. Writing is slow, because the model writes one token after another. The Router reads a lot and writes little ("start a Worker for this", "ignore that"), so a call with several messages costs far less than the same messages read one by one.
>
> So the busier the Router gets, the more messages share each call, and the less time each decision costs. Part 2 reads DeepSeek's measurement of this, and runs our own.

> [!DEFINITION] Prefill
> The first phase of a model call: the model reads the whole input at once, in parallel, and builds its cache. Then **decode** writes the output one token at a time. Long input with short output is cheap per token. [Prefill and Decode](/writings/llm-inference-1-prefill-and-decode/) explains both.

## The Workers {§2.2}

> [!PAPER] · §2 · Figure 4
> [![Figure 4 of the essay: IM, GitHub and Email or Calendar on the left connect both ways to the Router Layer in the middle (shared context, routing and interaction), which connects both ways to Worker Sessions 1, 2 and 3 on the right, each with an isolated context.](/img/papers/deepseek-superagent/fig04-two-level.png)](/img/papers/deepseek-superagent/fig04-two-level.png)
>
> **What it says:** "Each Worker has an isolated context and a full set of execution tools, and is dedicated to a single task." "Workers never interact with humans directly." "Instead, each Worker reports its status to the Router layer, which handles all replies to the user."
>
> **What it means:**
>
> Every arrow from a channel goes to the Router, never to a Worker. On our morning, one Worker gets the font task and another gets the blank-screen bug. Each has its own context, so the bug's stack trace never appears in the font task's history, and each has the full toolset: shell, editor, tests. Workers do the real work, so they get the strongest model.
>
> Workers report to the Router, and the Router talks to people. The team hears one voice, in short messages, even when ten Workers are busy.

> [!DEFINITION] Worker (Worker Session)
> A session that executes one task, with an isolated context and a full set of tools. It never talks to people directly; it reports to the Router. A Worker can itself use subagents, or be an agent team, and the Router does not need to know.

> [!DEFINITION] Two-level architecture
> DeepSeek's split of a Super-agent into a Router layer, which keeps continuity, and a Worker layer, which gives throughput. The levels are a division of jobs. Neither level has to be a single session.

What if two Workers touch the same pull request? The essay's answer is not a chat between Workers. Both subscribe to the pull request's **Thread** (defined below), so both see every new event on it and can notice the conflict. The Router steps in only for the rare cases that need coordination across tasks.

The essay also points out the same split fits a personal assistant with one chat page. You see one conversation. Behind it, each topic you raise can get its own Worker.

## Events, not prompts {§3}

A normal agent waits for a person to type. A Super-agent listens.

> [!PAPER] · §3
>
> **What it says:** "The agent's main input is no longer prompts that a human types into a session one at a time, but semi-structured events from the environment." These events, "such as group chat messages, emails, calendar reminders, code review comments, and CI results, are called Triggers."
>
> **What it means:**
>
> Every line of our busy morning is a Trigger: the font request, the lunch question, the CI failure, the reviewer's comment. "Semi-structured" means each one has fixed fields (where it came from, who sent it, which pull request) plus free text. The agent no longer runs because someone typed to it. It runs because something happened.
>
> Most of what happens needs nothing from the agent. The essay follows one event through four steps: filter it, route it, decide how much context to load, and maybe act early.

> [!DEFINITION] Trigger
> One event from the environment that the agent may act on: a chat message, an email, a calendar reminder, a review comment, a CI result. It has structured fields and free text.

### Step 1: two-stage filtering {§3.1}

> [!PAPER] · §3.1
>
> **What it says:** the stream is "noisy" with "a low trigger rate: the vast majority of everyday messages need no action from the agent." Borrowing from computer systems, "we treat large-model reasoning as a flexible but expensive Slow Path. Frequent, well-defined, stable judgments can instead become deterministic code, which serves as a low-latency, low-cost Fast Path."
>
> **What it means:**
>
> If the model judged every message, an always-on agent would spend most of its compute deciding to do nothing. So the design asks code first. Code is fast and free, and it can answer easy questions exactly: Is this group one we listen to? Is the sender on the allowed list? Is it from a bot? Only messages that pass go to the model, which answers the hard question: does this need action?
>
> **Fast path and slow path** are old words in computer systems: common cases take a quick, simple path, and rare ones a slow, general path.

> [!PAPER] · §3.1 · Figure 5
> [![Figure 5 of the essay: three example Triggers. Trigger 1, from an unmonitored group, is off-topic chat: Where to eat lunch? Trigger 2, routine user group chat: The new UI looks clean. Trigger 3, a user group bug report: Sometimes blank on session switch. The Programmatic Policy Fast Path (deterministic rules: group scope, allowlist) drops Trigger 1 with no LLM call and passes Triggers 2 and 3 as candidates. The Semantic Policy Slow Path (LLM prompt-based judgment) stays silent on Trigger 2 and acts on Trigger 3, which is routed.](/img/papers/deepseek-superagent/fig05-filtering.png)](/img/papers/deepseek-superagent/fig05-filtering.png)
>
> **What it says:** each source can be set to "respond only to explicit requests", "treat as candidate events", or "ignore". The semantic stage "also serves as a natural-language extension point, so humans can turn policies on or off, or add new ones, through prompts at any time".
>
> **What it means:**
>
> These are three messages from our morning. The lunch question comes from a group the agent does not watch, so code drops it before any model sees it. The message about the clean UI passes the code check, because the user group is watched, but the model reads it and decides to stay silent. Only the blank-screen report starts work.
>
> The second stage is written in plain language, so a team adds a policy by adding a sentence to a prompt.

> [!DEFINITION] Fast Path and Slow Path
> **Fast Path:** deterministic code that handles frequent, clear cases quickly and cheaply (source, group, allowlists). **Slow Path:** the language model, flexible but slow and costly, for cases that need meaning. A two-stage filter runs the Fast Path first.

### Step 2: Threads, subscriptions and pass-through {§3.2}

The Router sees all new work. Should it also see every follow-up message on work it already gave away? The essay says no, and this is the idea it tests most directly.

> [!PAPER] · §3.2 · Figure 6
> [![Figure 6 of the essay: two Threads. Thread 08 is an IM group topic: Trigger 39, the initial message, Alice: Sometimes blank on session switch; Trigger 40, a topic reply, Bob: Reproduced. Console shows null pointer; Trigger 42, a topic reply, Alice: @Agent please locate and fix this. Thread 15 is GitHub Pull Request 128: Trigger 51, pull request opened: fix: null pointer on session switch; Trigger 54, CI status change: unit-test failed; Trigger 58, review comment: Add a null-check test case here.](/img/papers/deepseek-superagent/fig06-threads.png)](/img/papers/deepseek-superagent/fig06-threads.png)
>
> **What it says:** "consecutive events on the same GitHub Pull Request, IM topic, or email chain form an event stream, which we call a Thread".
>
> **What it means:**
>
> This is the blank-screen story of our morning, in two Threads. Thread 08 is the chat topic where the bug was reported and the agent was asked to fix it. Thread 15 is the pull request with the fix, where CI fails and a reviewer asks for a test. The IDs (#08, #42, #15) matter: §3.3 uses them to link context.

> [!DEFINITION] Thread
> The stream of consecutive Triggers on one GitHub pull request, one chat topic or one email chain. A Thread has an ID, and its Triggers have IDs.

> [!PAPER] · §3.2 · Figure 7
> [![Figure 7 of the essay: events of the same Thread, such as the same pull request or chat topic. The initial event goes by a grey dashed Slow Path to the Router Layer, which creates a Worker and sets up the subscription. Subsequent events go by a thick blue Fast Path arrow directly to the subscribed Worker Session.](/img/papers/deepseek-superagent/fig07-pass-through.png)](/img/papers/deepseek-superagent/fig07-pass-through.png)
>
> **What it says:** "When the Router layer creates a Worker Session for the first event in a Thread, that Worker subscribes to the Thread directly." Then "Code passes follow-up events in the Thread straight through to the subscribed Worker". The Router "can still see every event", but "it only evaluates and dispatches new events that have no subscriber yet." The Router "handles only cold starts of new tasks and cross-task coordination".
>
> **What it means:**
>
> When Alice's request (Trigger 42) starts the bug fix, the Router creates a Worker, and that Worker **subscribes** to Thread 08, and later to the pull request's Thread 15. From then on, the CI failure and the reviewer's comment go to that Worker by code, with no Router decision. The Router only decides about events that no Worker owns: a new request, or chatter. This is the Fast and Slow Path idea again, applied to routing.
>
> If a follow-up turns out to be about something else, the Worker can unsubscribe or hand the event back to the Router. Subscriptions are many-to-many: one Worker can follow several Threads, and several Workers can follow one Thread, which is how two Workers on one pull request see each other's changes.

> [!DEFINITION] Subscription and pass-through
> A **subscription** links a Worker to a Thread. **Pass-through** is the rule that code sends every later event on a subscribed Thread straight to its Workers, so the Router does not spend a decision on it. (Some English translations of the essay call this "direct delivery"; DeepSeek's own English and chart say pass-through.)

Our simulation shows what pass-through removes. In the message table above, every CI message and follow-up on T05 and T19 costs the Router a decision without pass-through, and costs it nothing with it. Over a whole morning:

```text
== C. What pass-through changes: the Router's load per run (mean of 5 runs)
  design                                Router decisions  Router calls  mean batch  context re-read
  Router + Workers, no pass-through                  320           311        1.03           98,244
  Router + Workers, pass-through                     214           212        1.01           45,113
  without pass-through the Router makes 50% more decisions and re-reads 118% more context;
  p50 changes by +0.0 min. With pass-through, 106 messages per run skip the Router.
```

<figure class="fig"><svg viewBox="0 0 740 212" role="img" aria-label="Bar chart of our simulation. Without pass-through the Router makes 320 decisions per run and re-reads 98,244 units of context; with pass-through it makes 214 decisions and re-reads 45,113 units."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Our simulation: the Router's load, without and with pass-through</text><text class="t-tick t-strong" x="20.0" y="50.0" text-anchor="start">Router decisions per run</text><text class="t-tick" x="240.0" y="73.0" text-anchor="end">no pass-through</text><g class="mark"><title>Router decisions per run, no pass-through: 320</title><rect class="s2" x="250" y="60.0" width="360.0" height="18" rx="3"/></g><text class="t-val" x="616.0" y="73.0" text-anchor="start">320</text><text class="t-tick" x="240.0" y="97.0" text-anchor="end">pass-through</text><g class="mark"><title>Router decisions per run, pass-through: 214</title><rect class="s1" x="250" y="84.0" width="240.7" height="18" rx="3"/></g><text class="t-val" x="496.8" y="97.0" text-anchor="start">214</text><text class="t-tick t-strong" x="20.0" y="134.0" text-anchor="start">Context the Router re-reads per run (units)</text><text class="t-tick" x="240.0" y="157.0" text-anchor="end">no pass-through</text><g class="mark"><title>Context the Router re-reads per run (units), no pass-through: 98,244</title><rect class="s2" x="250" y="144.0" width="360.0" height="18" rx="3"/></g><text class="t-val" x="616.0" y="157.0" text-anchor="start">98,244</text><text class="t-tick" x="240.0" y="181.0" text-anchor="end">pass-through</text><g class="mark"><title>Context the Router re-reads per run (units), pass-through: 45,113</title><rect class="s1" x="250" y="168.0" width="165.3" height="18" rx="3"/></g><text class="t-val" x="421.3" y="181.0" text-anchor="start">45,113</text></svg><figcaption>Our simulation, not the paper's experiment: the Router's load per run. Without pass-through it makes 320 decisions and re-reads 98,244 units of context; with pass-through, 214 decisions and 45,113 units. Completion times are the same in both. The sizes are not comparable to DeepSeek's results; only the direction carries over.</figcaption></figure>

Without pass-through, the Router reads all 300 messages plus 20 Worker reports: 320 decisions. With it, 106 messages per run go straight to their Workers, and the Router makes 214. Tasks finish at the same time, because forwarding a message adds only a few seconds.

The bigger saving is in what the Router re-reads. A long session reads its whole history again on every call. Our "context re-read" counts one unit per message or answer in the Router's history, summed over all its calls. A message the Router never sees is one it never re-reads, so this saving (118% more without pass-through) grows faster than the count of decisions (50% more). These percentages are not comparable to DeepSeek's real ones (about 30% and 37%, Part 2): our message mix, our cost count and our model are all simplified. Only the direction, and the reason for it, carry over.

## What goes into the context window {§3.3}

Once an event reaches the right session, how much should the session load with it? A whole Thread? Every related pull request? The essay's answer is a pair of words from compilers.

> [!PAPER] · §3.3
>
> **What it says:** "Inject too much, and the window fills up, diluting the model's attention. Inject too little, and the model has to call tools again and again to read context, which adds execution steps. Wasting the context window is wasting the model's intelligence." So "We can therefore treat the limited context window as a cache."
>
> **What it means:**
>
> Think of the context window as a small, fast memory, like a CPU cache, and everything else (chat history, GitHub, earlier tasks) as slow memory. **Inline** puts likely-needed information straight into the window, so the model does not spend a tool call to fetch it. **Spill** keeps large or rarely used information outside and leaves a short reference, as a compiler spills a value from a register to memory when registers run out.

> [!DEFINITION] Inline and Spill
> **Inline:** put information the model will likely need soon directly into its context. **Spill:** keep information that is too long or rarely needed outside the context, and leave only a reference or summary that the model can follow with a tool.

> [!PAPER] · §3.3
>
> **What it says:** start with "only the current object's ID and a summary of its content"; then inline related information "via locality", for example "the first 50 characters of the content, the IM messages around a message and the one it replies to"; then "Set a small length cap for long content that cannot be inlined in full, and Spill the excess outside the window."
>
> **What it means:**
>
> **Locality** is the old observation that a program which touches one memory address will soon touch the ones near it. For a chat, "near" means near in the thread and near in time: the message it replies to, the messages just before and after.
>
> The open prototype that DeepSeek published makes this concrete. When its Router looks at a candidate Trigger, the limits in its source code are:
>
> ```ts
> const TRIGGER_CHARS = 4000, NEAR_CHARS = 1200, WINDOW_CHARS = 400, STUB_CHARS = 50
> ```
>
> The Trigger itself gets up to 4,000 characters. Its window is the first five messages of the Thread and the five on either side of the Trigger: up to 1,200 characters for the two closest on each side, 400 for the others. Every other message becomes a 50-character stub with an ID. When text is cut, the card says how long it really was, so the model can read the rest by ID. These are the prototype's values, not numbers from the essay.

> [!DEFINITION] Locality
> The tendency of a program, or a conversation, to need next what is near what it needs now: nearby in space (the next message, the replied-to message) or in time (the latest events). Caches rely on it.

### Chain of Recall

The Router has its own problem. Many follow-ups now skip it, and over weeks it handles hundreds of tasks. It cannot keep all of them in its window. Yet when someone writes in the chat "what happened with that blank-screen fix?", it must find the answer.

> [!PAPER] · §3.3 · Figure 8
> [![Figure 8 of the essay: Trigger 42 is inlined with its first 50 characters and neighbours (overflow spilled), thread_id 08 and worker_id 03. read_trigger(42) fetches its remaining text. read_thread(08) opens Thread 08 with a recent-events summary (earlier history spilled), trigger_ids 39 and 40 and worker_ids 02 and 03. read_trigger(40) fetches Trigger 40's details. read_worker(03) shows Worker 03's status with thread_id 15, and read_thread(15) opens Thread 15, the related pull request.](/img/papers/deepseek-superagent/fig08-chain-of-recall.png)](/img/papers/deepseek-superagent/fig08-chain-of-recall.png)
>
> **What it says:** objects "such as Triggers, Threads, and Worker Sessions" get unique IDs, and the system "inlines the IDs of closely related objects when it injects one. These IDs link the objects into a reference graph." "Starting from the current event, the model can then follow these references and recall context hop by hop, as far as it needs." The essay calls this **Chain of Recall**.
>
> **What it means:**
>
> Follow the figure from the left, on our morning. The Router gets Trigger 42, Alice's request to locate and fix the bug. It is inlined: its first characters, its neighbours, and two IDs, thread #08 and worker #03. The Router needs more, so it calls `read_thread(#08)`. The Thread arrives with a summary and more IDs. It calls `read_worker(#03)` and learns that Worker 03 is working on it and is linked to thread #15. One more hop, `read_thread(#15)`, and it has the pull request with the failing CI.
>
> Each answer follows Inline & Spill too: a summary plus the IDs of the next hop. The model pays only for the hops it takes. The essay names the tools only in this figure; the open prototype has one read tool that takes a path such as `thread/<key>` or `ticket/<id>/transcript`.

> [!DEFINITION] Chain of Recall
> On-demand, multi-hop retrieval: every object the model sees carries the IDs of related objects, and every object it reads by ID carries the next IDs. The model walks the reference graph as far as it needs, instead of loading everything up front.

## Acting ahead {§3.4}

The last step of the event pipeline is the one that makes the double-click fix of Figure 2 possible.

> [!PAPER] · §3.4
>
> **What it says:** "Based on environmental signals, the agent starts work in the background before it knows whether the result will be used. It uses extra background compute so that people wait less and need to step in less often. Results that turn out to be useful are delivered, and the rest are discarded."
>
> **What it means:**
>
> **Speculative execution** is how a modern CPU stays fast: it guesses which way a branch will go and runs ahead. If the guess is right, the work is already done. If not, it throws the work away. The agent does the same with compute. When a meeting invite arrives, it can check the calendar and draft a reply before you open it. When a bug is reported, it can try to reproduce it before anyone asks.
>
> The trade is explicit: spend background compute to save human waiting.

> [!PAPER] · §3.4 · Figure 9
> [![Figure 9 of the essay: a user group discusses tildes in model output rendered as strikethrough. While the group is still debating a fix in training, escaping or rendering rules, the Super-agent has already opened a pull request so that only double tildes render as strikethrough and a single tilde, as in 10~20, is left alone. Asked why, it explains that Pandoc and markdown-it support only double tildes, GFM also accepts a single one, and a single tilde in model output usually marks a range.](/img/papers/deepseek-superagent/fig09-acting-ahead.png)](/img/papers/deepseek-superagent/fig09-acting-ahead.png)
>
> **What it says:** "we configured a "silently reproduce and fix" policy. When someone reports an issue or discusses a proposed change, the agent first tries to reproduce the issue and find a fix in the background. It delivers a result only after it has confirmed the issue and found a simple fix. Otherwise, it stays quiet the whole time."
>
> **What it means:**
>
> This is the tilde discussion from our morning. While people debated three ways to fix it, the agent tried one in the background and came back with a pull request and a reason. The rule that keeps this useful is the last sentence: if the agent fails, nobody hears about it. Speculation costs compute, never attention.

> [!DEFINITION] Speculative execution (acting ahead)
> Starting work before it is known whether the result will be needed, and keeping only the results that turn out useful. In the essay: reproducing a reported bug, or drafting a reply, in the background.

> [!WARNING] The open prototype does not ship this
> The "silently reproduce and fix" policy is DeepSeek's internal setup. The published prototype starts proactive work in a record-only mode: it writes down what it would have done and does nothing, and its only built-in rules are for copy fixes and visual fixes. Its own guide says to start narrow and widen only after the recorded decisions look right. An agent that acts on overheard messages for a whole team can also waste a whole team's attention.

## What Part 1 leaves open

We now have the shape of the design. One Router talks to people and remembers; Workers do the work in parallel; events arrive as Triggers, code filters most of them, and Threads carry follow-ups straight to their Workers; the context window is a cache, filled by Inline & Spill and extended by Chain of Recall; and the agent can act before it is asked.

Three questions remain. How does the agent answer you while a ten-minute build runs, and keep running when your laptop sleeps? Does any of this work in a real test, and what does it cost? And how does it compare with the always-on agents that OpenAI, Meta and Instinct already ship? Part 2 answers them.

## Exercises

1. Your team adds an agent to a chat with 2,000 messages a day, of which 30 are requests. Which checks would you put in the Fast Path, and which in the Slow Path prompt? What is the risk of putting "is this a bug report?" in code?
2. A reviewer comments on a pull request that two Workers subscribe to. Both Workers want to answer. Using only what §2.2 and §3.2 give you, how should they avoid a double reply?
3. In our simulation, pass-through cut the Router's decisions by a third but its re-read context by more than half. Explain why with the idea that a long session re-reads its history on every call.
4. Write two Slow Path policies in plain English for a "silently reproduce and fix" rule: one that would make the agent too noisy, and one that keeps it quiet unless it has a confirmed fix.
5. When would a single session with subagents be enough, so that a Router is not worth it? Think about how many requests arrive per hour and how long each task takes.

> [!TAKEAWAYS] Key takeaways
> - **The bottleneck has moved.** DeepSeek's team says a person can follow only 3 to 5 active sessions; for many tasks, human attention is the limit, not the model.
> - **A Super-agent** is one always-on agent for a team, reached in its chat and on GitHub, running many tasks behind one identity. "Super" means one level above the working agents.
> - **Four characteristics:** Continuous, Productive, Proactive and Persistent. No single ReAct loop gives all four.
> - **The trade-off** is continuity against throughput: one session knows everything but works serially; one session per event is fast but disconnected.
> - **Two levels:** a Router that talks, remembers and dispatches but never executes, and Workers that each own one task with an isolated context and full tools. The Router can use a lighter model.
> - **Batching comes free:** Triggers that queue during a Router call are read together in the next call, and reading is cheap in prefill.
> - **Triggers, filtered twice:** code drops most events (Fast Path), and the model judges the rest (Slow Path).
> - **Pass-through:** follow-ups on a subscribed Thread go straight to their Worker. In our simulation (sizes not comparable to DeepSeek's), it cut the Router's decisions from 320 to 214 per run and its re-read context from 98,244 to 45,113 units, with the same completion time.
> - **Context as a cache:** Inline what is near, Spill what is long, and follow IDs hop by hop (Chain of Recall).
> - **Acting ahead** spends background compute to save people's time, and stays silent when it fails. The open prototype ships it switched to record-only.

<details>
<summary>Research notes: words that differ between the Chinese original and the English versions</summary>

The essay was written in Chinese and published on WeChat. DeepSeek posted its own English version as an X Article about a day later and says at the top that it is a machine translation. We quote that English. A few terms differ between versions:

| Concept | Chinese original | DeepSeek's English | A third-party English translation |
|---|---|---|---|
| The architecture | 双层架构 | two-level architecture (the §8.1 heading still says "Two-Layer") | two-layer architecture |
| Second characteristic | 高效 (efficient) | Productive | Efficiency |
| Follow-ups straight to the Worker | 直通 (as in 订阅与直通) | pass-through | direct delivery |
| The Router's lifetime | 常驻 | long-lived | persistent |
| Approving a result | 验收 | sign-off | acceptance |
| §3.4 title | 提前行动 | Acting Ahead | Acting in Advance |

None of these changes a fact. We use DeepSeek's English terms throughout. The third-party translation's body text is faithful, but its figures were re-drawn and several invent content, so we use only DeepSeek's own figures.

</details>

<details>
<summary>Research notes: the Router and the filter in the open prototype</summary>

DeepSeek published a small prototype with the essay. Its README calls it a research prototype for reference only, not an official DeepSeek product, and says it was adapted for publication and differs from the internal version. It is a proactive coding agent for one GitHub repository, with Feishu (a workplace chat app) as an optional source. What it does with the ideas of this part:

- **Router.** The prototype calls it the main Session (`orchestrator` in code). There is one, with a fixed ID per state directory. It routes and makes no technical decisions, and its routing tool takes 1 to 20 decisions in one call. Unlike the essay's option, it **does have a shell**: its docs say that not reading code is a rule in its prompt, not a missing tool. It also has no lighter-model default: both roles use the profile's default model unless a setting names another.
- **Workers.** Called Executor Sessions (`worker`), one per Ticket (a unit of authorized work), each in its own directory, usually a git worktree. At most 3 run at once by default. Workers post their own acknowledgement and act directly on GitHub threads, so "Workers never interact with humans" is relaxed for GitHub.
- **Fast Path.** An admission table per receiving scope decides whether a message is an explicit request, an inferred candidate, or nothing, by whether the sender is on the allowed list and whether the message addresses the agent. By default, an allowed sender who does not address the agent produces a candidate, and everyone else who is not on the list is ignored. Bots can produce candidates, never requests.
- **Slow Path.** The main Session judges candidates against written rules, and code checks its structured answer.
- **Pass-through.** Every message on a subscribed Thread reaches the Thread's Tickets without passing the admission check again. The Router gets a notice but, while a Worker owns the message, may only stop work on a person's request.
- **Batching.** A Thread's queued Triggers merge into one assessment, and messages that arrive during a turn are delivered together at the next step. The prototype has no code that measures batch size.

</details>

<details>
<summary>Research notes: what "super" means, and what the team does not claim</summary>

After publication, a member of DeepSeek's product team who is listed in the essay's acknowledgements explained the name in a public post, relayed in English by another account. In that relay: "super" is not a claim of superior intelligence but a layer above the working agent, as a subagent is a layer below; similar architectures had been explored by other teams months earlier, and the team claims no new theory; DeepSeek Harness had no built-in long-term memory across sessions at the time; and the system had been validated only in a small, trusted environment inside the company.

The essay's own conclusion agrees: it says it applies classic ideas from computer systems to agent systems rather than proposing new theory. Read it as a careful design write-up with a small test, not as a benchmark paper.

</details>

<details>
<summary>Research notes: our simulation in detail</summary>

Every constant is in one block at the top of `superagent_sim.py`:

- **Messages.** 300 per run, over 60 minutes. 20 work requests at random times between minute 1 and minute 45. Each request's Thread gets 2 to 4 human follow-ups within 5 minutes and 1 to 3 CI messages between minute 1 and minute 5 after it. The rest is chatter, spread over the hour. Seeds 0 to 4.
- **Work.** 2 to 4 minutes per task, as a timer, run in blocking chunks of at most 60 seconds.
- **Model calls.** A call that reads b messages takes 2.5 + 0.778 × (b − 1) seconds, a straight line through the essay's two §7.2 points (2.5 s at batch 1.0, 3.9 s at batch 2.8). At most 20 messages per call, the prototype's limit for one routing call.
- **Single session.** Between work chunks, it reads every queued message in one call, then works on the oldest task. A finished task costs one more call to write the result.
- **Two levels.** One Router and one Worker per task, all running at once, in an event simulation. A Worker reads its own queued messages in one call between work chunks. A result counts as delivered when the Router's call that relays it ends. There is no limit on Workers; the prototype's default is 3.
- **What it leaves out.** Answer quality, mixed contexts, the fixed prompt every call re-reads, real token counts, the Fast Path filter, cancellations, and Workers that conflict. It shows scheduling, and nothing else.

</details>

<details>
<summary>Run it yourself</summary>

The script is [`code/papers/deepseek-superagent/superagent_sim.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/superagent_sim.py). It needs only Python 3, runs in well under a second, calls no model and needs no key. It writes `results/superagent_sim.json` and `results/superagent_sim_stdout.txt`. Every run gives the same numbers.

```bash
python superagent_sim.py
```

<figure><img src="/img/papers/deepseek-superagent/superagent_sim-run.png" alt="Terminal output of superagent_sim.py: the busy-morning message table, completion times for the three designs, the Router's load with and without pass-through, and the batching sweep of a Router alone" loading="lazy" /><figcaption>The full output of superagent_sim.py, as it ran for this article. Our simulation, not the paper's experiment.</figcaption></figure>

</details>

## References

**Papers**

1. DeepSeek Harness team (Yujia Qiao). [*Exploring Super-agent Design: Towards a More Autonomous Agent System*](https://x.com/DeepSeekHarness/status/2116857257245987236). X Article (official English, machine-translated by DeepSeek), 2026.
2. DeepSeek Harness team. [*Super-agent 设计探索：迈向更自主的 Agent 系统*](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg) (Chinese original). WeChat, 2026.

**Code**

3. DeepSeek. [*dsh-superagent-prototype*](https://github.com/deepseek-ai/dsh-superagent-prototype). GitHub, 2026. Research prototype, MIT licence.
4. Our simulation. [*code/papers/deepseek-superagent*](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-superagent).

**Next, in Part 2:** [Always On, Tested, and the Agents You Know](part-2-always-on-tested-and-the-agents-you-know.md). The full-duplex loop that lets the agent talk while it works, the split of compute, state and environment, the Watchdog, DeepSeek's two experiments read closely, our batching simulation, the open problems, and how OpenAI's dots, Meta's Muse and Instinct compare.

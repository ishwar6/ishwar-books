---
title: "Always On, Tested, and the Agents You Know"
description: "How a Super-agent talks while it works and survives a sleeping laptop, what DeepSeek's two small experiments show, and how dots, Muse and Instinct compare."
part: 2
covers: "§4 to §9, Figures 10 to 14, and three products"
date: 2026-11-19
draft: true
tags: [agents, super-agent, multi-agent, proactive-agents, harness-engineering]
---

[Part 1](part-1-one-agent-many-tasks.md) built the shape of a Super-agent: a Router that talks and remembers, Workers that do the work, and a pipeline that turns a noisy stream of messages into a few decisions. Back on the busy morning, three things still go wrong. The bug-fix Worker starts a ten-minute test run, and Alice adds a comment to the pull request, which pass-through sends straight to that Worker. At noon, Bob closes his laptop, which holds the uncommitted change the font task needs. At two, one Worker is still editing the same file in circles. This part reads how DeepSeek handles each, what its experiments show, and how the design compares with the always-on agents people already use.

## Talking while it works: full-duplex {§4.1}

> [!PAPER] · §4.1
>
> **What it says:** "In a classic ReAct loop, when the model makes a synchronous run() tool call, the loop blocks until the tool finishes and returns its final result. Until then, the session cannot respond to anything new from the user." To remove this blocking, "the conversation has to move from a turn-based, half-duplex mode to a full-duplex one".
>
> **What it means:**
>
> **Half-duplex** is a walkie-talkie: one side talks, then the other. A normal agent loop is half-duplex. When the bug-fix Worker calls `run("npm test")`, the loop waits ten minutes for the result, and Alice's new comment waits with it. **Full-duplex** is a phone call: both sides can talk at any time.

> [!PAPER] · §4.1 · Figure 10
> [![Figure 10 of the essay: two lanes. In the classic ReAct loop, user message 1 leads to an LLM call that calls run(); the foreground is blocked while the slow tool runs; the result returns and the LLM replies. In the asynchronous ReAct loop, the LLM call calls start(), which returns a Started notice at once; user message 2 arrives and gets an instant reply; when the slow tool finishes in the background, its result arrives as a new message and the LLM delivers it.](/img/papers/deepseek-superagent/fig10-async-react.png)](/img/papers/deepseek-superagent/fig10-async-react.png)
>
> **What it says:** "we replace time-consuming command and tool calls with asynchronous start() and stop() calls, turning the loop into an asynchronous ReAct loop. A call to start() returns "Started" immediately, and the loop does not wait for the tool. When the tool finishes in the background, the system delivers its final result to the session as a new event message." Also: "DeepSeek Harness already implements this asynchronous task mechanism, but it is not yet enabled by default."
>
> **What it means:**
>
> Compare the two lanes. On top, everything after `run()` is a wait. Below, `start()` comes back at once with "Started", so the next step can answer user message 2. When the tests finish, their result arrives like any other message. If a command runs too long, the model calls `stop()`. The trick is to treat a tool's result as just another event, which fits the event-driven design of Part 1.

> [!DEFINITION] Half-duplex and full-duplex
> **Half-duplex:** only one side can send at a time, as with a walkie-talkie or a turn-based chat. **Full-duplex:** both sides can send at any time, as on a phone call. A full-duplex agent can take a new message while its own tools are still running.

> [!DEFINITION] Asynchronous ReAct loop
> A ReAct loop whose slow tools are started with `start()`, which returns "Started" at once, and stopped with `stop()`. The tool's result comes back later as a new event. The loop never waits for a tool.

The open prototype does the same thing in a different way. It has no `start()` tool for the model to call. Instead, DeepSeek Harness moves any shell command that runs longer than 5 seconds into a background job, and the job's end wakes the Worker with its result. Background work gets at most 30 minutes after each turn. The Router side is stricter still: its guard refuses `sleep`, shell timeouts over 30 seconds and waits on jobs over 5 seconds, because a blocked Router step delays every new request.

## Where and how it answers: multi-channel {§4.2}

> [!PAPER] · §4.2
>
> **What it says:** for IM, "Keep communication light and interrupt people as little as possible." "One simple, effective hard rule we have verified is a cap of 100 words per reply." For GitHub, email and documents, "Deliver structured, information-dense output", for example "the full problem background, the change description, and the verification results" in a pull request.
>
> **What it means:**
>
> People read a group chat in a few seconds and a pull request with care. So the same result should take two forms: a sentence in the chat ("Fixed: PR #128, the null check was missing"), and a full write-up on GitHub. The two-level design already keeps Workers' tool logs out of the chat, since only the Router talks. The 100-word cap is the hard rule on top.

The prototype turns that rule into code. Its outbox refuses any chat reply over the limit and tells the model to rewrite it:

```ts
export const IM_WORDS = 100
// the refusal text the model gets back:
`IM message has ${count} words; maximum is ${IM_WORDS}. Rewrite as a short high-level update. Do not split it into multiple messages.`
```

Note the last sentence: without it, a model told "too long" might send the same report as three messages. The prototype also counts Chinese words by word segmentation and caps the Router's routing notes at 30 words.

## Off your laptop: compute, state and environment {§5}

> [!PAPER] · §5
>
> **What it says:** "By default, local agents tie three things to one device: the compute that runs the Agent Loop, the session state that must persist, and the execution environment, such as code repositories and local toolchains. The agent stops whenever the device sleeps or goes offline, and it cannot reach environments on other devices."
>
> **What it means:**
>
> A coding agent on your laptop is three things in one box: the loop that calls the model (**compute**), the memory of what it has done (**state**), and the files, tools and credentials it works on (**environment**). Close the lid and all three stop. The essay pulls them apart in two steps, using an old idea from databases called **compute-storage separation**.

> [!DEFINITION] Compute-storage separation
> A design where the machines that compute keep no lasting data, and all lasting data lives in a separate store. Compute can then restart, move or scale without losing anything. Cloud databases are built this way.

**Step 1: compute from state (§5.1).** The Agent Loop "can be stateless", so it runs in "stateless, elastic cloud containers", and sessions live in a database. A container can crash or be replaced, and the next one picks up the session from the database. The agent no longer depends on anyone's laptop being awake.

**Step 2: compute from the environment (§5.2).** Now the loop is in the cloud. How does it reach Bob's repository, with its uncommitted change? The essay rejects two common answers: copy the environment into a cloud sandbox (hard, because real environments hold "uncommitted local changes, private credentials, dependencies on intranet services, and specific hardware or toolchains"), or ask users to move their work to the cloud (too costly).

> [!PAPER] · §5.2 · Figure 11
> [![Figure 11 of the essay: in the cloud, the Agent Loop runs in a stateless elastic cloud container and talks to a Session Database for persistent state. Below a dashed line are three environments, each with an endpoint daemon: a personal development machine, a cloud-hosted or on-demand environment, and an intermittently online personal device.](/img/papers/deepseek-superagent/fig11-separation.png)](/img/papers/deepseek-superagent/fig11-separation.png)
>
> **What it says:** "Each endpoint needs only a lightweight daemon, which keeps no session state and does nothing but execute commands and return results." The design "supports BYOM (Bring Your Own Machine), which connects a user's own development machine or personal computer to the cloud agent." And "when a user's personal device reconnects, the cloud agent automatically starts and completes the tasks that need to run on that device."
>
> **What it means:**
>
> Leave the environment where it is, and send the commands to it. Each machine runs a small **daemon**, a background program, that receives a command, runs it, and returns the output. The daemon holds no memory of the task; that stays in the cloud. So Bob's laptop is just "hands" the agent can use when the laptop is online. When Bob opens his laptop after lunch, the font task that needs his uncommitted change continues.

> [!DEFINITION] Daemon and BYOM
> A **daemon** is a small program that runs in the background on a machine. Here it only executes commands from the cloud agent and returns results. **BYOM** (Bring Your Own Machine) means connecting your own computer to the cloud agent this way, instead of moving your work to a cloud sandbox.

> [!PAPER] · §5.2
>
> **What it says:** "Anthropic's "Decoupling the brain from the hands" takes the same approach: the harness stays stateless, session logs are stored outside it, and execution environments are connected on demand through a unified interface." The difference is the target: Anthropic's post "describes a managed service and mainly discusses sandboxes created on demand and resources inside customer VPCs. We first need to connect the personal machines people use every day".
>
> **What it means:**
>
> Anthropic's engineering post (reference 3) splits an agent into the **session**, an append-only log of everything that happened; the **harness**, the loop that calls the model; and the **sandbox**, where code runs. The harness keeps nothing, so when it crashes a new one reads the session log and continues. DeepSeek's twist is what the "hands" are: not sandboxes created on demand, but people's own machines, full of local state and online only some of the time.

The open prototype does not do this part. It runs as one process on the operator's machine, with its state in one SQLite file and a lock that stops a second copy. What it does have is the durable half of §5.1: its state and its sessions survive a restart, and running work restarts with a note telling the Worker to check its directory and git history before repeating any outside action.

## The Watchdog {§6}

> [!PAPER] · §6
>
> **What it says:** "Many anomalies are not crashes: the process is still running, but the model is stuck in an unproductive loop or has drifted from its goal." The fix is "an independent Watchdog Session that runs outside the main system and is driven by scheduled messages". It handles infrastructure failures, and "uses the model to judge whether each Worker is making substantive progress or drifting from the overall goal."
>
> **What it means:**
>
> A normal health check asks "is the process alive?". For an agent, alive is not enough. The Worker that edits the same file in circles at two o'clock is alive, uses tokens, and gets nowhere. Only something that reads what the Worker is doing can tell. So the Watchdog is itself an agent session, outside the main system, woken on a schedule, that reads each Worker's progress and fixes what it can.
>
> Because it is an agent with tools, people can also ask it why something failed, and have it change prompts or trigger rules while the system runs.

> [!DEFINITION] Watchdog (control loop)
> An independent agent session outside the main system, woken by scheduled messages, that checks both infrastructure (API errors, failed recovery) and progress (is each Worker getting somewhere, or stuck or drifting?), and repairs what it can.

The prototype's version is lighter: its deployment guide asks the operator to schedule an hourly check from a different agent profile, so the check keeps running when the agent service is down. That check reads the service's status and logs and fixes what it can. It does not judge whether Workers are making progress.

## The experiments {§7}

Now the evidence. The essay is careful about it, and we should be too.

> [!PAPER] · §7
>
> **What it says:** "The experiments use synthetic workloads and simplified environments, and parts of the setup could be more rigorous, so the results below are indicative only."
>
> **What it means:**
>
> There are two experiments. The first (§7.1) compares whole designs on a simulated team chat. The second (§7.2) stresses the Router alone. Neither measures whether the agent writes good code. Keep that in mind for every number below.

### The setup {§7.1}

> [!PAPER] · §7.1
>
> **What it says:** "Each run had about 300 messages, of which about 20 were work requests. The rest were casual chat, follow-ups, cancellations, and CI messages. Coding work was simulated by a tool that simply consumes time, so the experiment measures the system's scheduling and coordination, not its ability to execute individual tasks. Each design was run 5 times."
>
> **What it means:**
>
> It is our busy morning, made into a test. Four designs got the same kind of message stream. Two are the Super-agent, with and without pass-through. Two are a single session with a subagent tool: the session may hand work to a subagent, or do it itself. The two single-session versions differ only in their prompt:
>
> - **Neutral:** "Use a subagent for a piece of work when appropriate..."
> - **Delegation-first:** "Every message of the chat reaches you, so work you run yourself keeps stopping for new messages. Prefer handing each piece of work to a subagent of its own, and do only small things yourself..."
>
> The figure's caption in DeepSeek's English adds the conditions: "(mean of 5 runs; message intervals and work durations scaled by 1/4; model call times not scaled)".

> [!PAPER] · §7.1 · Figure 12
> [![Figure 12 of the essay: cumulative work requests and completions over about 50 minutes, mean per run. The black arrivals curve rises to about 21 tasks by minute 21. The blue Super-agent and green dashed Super-agent without pass-through curves almost overlap and reach the top near minute 30. The red neutral-prompt single session lags all the way and finishes in big steps near minute 33 to 35. The purple delegation-first single session starts fastest, falls behind after minute 17, and has a long flat tail to minute 50.](/img/papers/deepseek-superagent/fig12-completions.png)](/img/papers/deepseek-superagent/fig12-completions.png)
>
> **What it says:** "Super-agent completes tasks in 12.4 minutes at p50 and 15.7 minutes at p95, markedly faster than Single Session with Subagent tool." "With the neutral prompt, the model did not call a subagent in any of the 5 runs. All work ran in the main session, new messages kept interrupting it, and p95 reached 29.5 minutes. With the delegation-first prompt, the model delegated in 4 of the 5 runs." "In the remaining run, the model judged the work "small" and did it itself, which produced the purple long tail in the figure."
>
> **What it means:**
>
> Read the gaps between the black curve (requests arriving) and each other curve. The blue and green Super-agent curves follow the arrivals at a steady distance. The red neutral session falls further and further behind, then finishes in large jumps: it was doing tasks one by one, the way our simulated single session did. The purple curve is the most interesting. The purple mean curve is ahead of the Super-agent early on, then falls behind; one run in five did the work itself, and those tasks finished last.
>
> That is the essay's main argument, and it is about reliability, not peak speed: "A single session has to rely on prompt engineering and the model's on-the-spot judgment to decide whether to delegate." The two-level design makes delegation a rule of the system: the Router cannot do the work, so it never decides to.

### The results table {§7.1}

> [!PAPER] · §7.1 · Results table (Chinese original)
> [![The results table of the essay, in Chinese: design; task completion time P50 / P95 in minutes; cache-read tokens per run over all sessions. Super-Agent 12.4 / 15.7 and 2323 wan; Super-Agent without pass-through 12.6 / 15.5 and 3177 wan; single session plus subagent tool, neutral prompt, 20.4 / 29.5 and 605 wan; single session plus subagent tool, delegation-first prompt, 13.8 / 29.0 and 1082 wan.](/img/papers/deepseek-superagent/fig13-table-zh.png)](/img/papers/deepseek-superagent/fig13-table-zh.png)
>
> **What it says:** DeepSeek's English article gives this table as text, with the columns "Task completion time p50 / p95 (min)" and "Cache-read tokens per run (all sessions)", and the values 23.2M, 31.8M, 6.1M and 10.8M. The image is the Chinese original, where 万 means ten thousand, so 2323 万 is 23.23 million.
>
> **What it means:**
>
> | Design | p50 / p95 (min) | Cache-read tokens per run, all sessions |
> |---|---|---|
> | Super-agent | 12.4 / 15.7 | 23.2M |
> | Super-agent without pass-through | 12.6 / 15.5 | 31.8M |
> | Single session + subagent tool, neutral prompt | 20.4 / 29.5 | 6.1M |
> | Single session + subagent tool, delegation-first prompt | 13.8 / 29.0 | 10.8M |
>
> The completion times are measured "from a work request to its result message", over five runs of about 20 tasks each; the essay does not say whether the percentiles pool the runs. Three readings stand out. The Super-agent's p95 (15.7) is about half of either single session's (29.5 and 29.0). The delegation-first session's median (13.8) is close to the Super-agent's (12.4): when it delegates, it is fine, and the tail is the problem. And pass-through changes the times by almost nothing (12.6 / 15.5 against 12.4 / 15.7).

> [!DEFINITION] Cache-read tokens
> Input tokens that a model provider serves from its cache because the same prefix was sent before, such as a session's long history on its next call. They are cheaper and faster than fresh input tokens, but they still cost something. A session that re-reads its history on every call reads many of them. [The KV Cache](/writings/llm-inference-2-kv-cache/) explains what is cached.

### What pass-through buys, and what the speed costs {§7.1}

> [!PAPER] · §7.1
>
> **What it says:** "Super-agent without Pass-through finishes tasks in about the same time as Super-agent, but its Router makes about 30% more decisions per run, and total cache-read tokens rise from 23.2M to 31.8M, about 37% more." And: "Because Super-agent maintains several independent sessions, it uses more cache-read tokens per run than the single-session designs, trading tokens for shorter and more stable completion times."
>
> **What it means:**
>
> Pass-through is not about speed. It is about the Router's load: fewer decisions, and much less history re-read. The essay's own conclusion is that it "substantially cuts the Router Session's token use and inference overhead".
>
> The second sentence states the price of the whole design. Our arithmetic from the table: the Super-agent read about **3.8 times** the cache-read tokens of the neutral single session (23.2M against 6.1M) and about **2.1 times** those of the delegation-first one (23.2M against 10.8M). The essay does not print these ratios; we do, because they are the honest cost of the speed. Many sessions each re-read their own context.

Our simulation from Part 1 is not a check of these numbers. Its sizes are not comparable to DeepSeek's (a different workload, a single session with no prompt choice, and simplified costs). The table only shows which directions agree:

| Question | DeepSeek's experiment (§7.1) | Our simulation (not the paper's experiment) |
|---|---|---|
| Two levels faster than one session doing the work? | yes: p95 15.7 vs 29.5 min | yes: p95 4.1 vs 33.7 min |
| Does pass-through change completion time? | no: 12.4 / 15.7 vs 12.6 / 15.5 | no: 3.4 / 4.1 in both |
| Router decisions without pass-through | about 30% more | 50% more (320 vs 214) |
| What the extra Router work costs | 37% more cache-read tokens, all sessions | 118% more context re-read, Router only |
| Does speed cost more model work? | yes: about 3.8 times the tokens of the neutral session (our arithmetic) | yes: 369 vs 186 model calls per run |

The directions match; the sizes do not, and cannot be compared. Our median gap (3.4 against 18.5 minutes) is far larger than DeepSeek's (12.4 against 20.4 or 13.8), because our single session never delegates, while theirs could and often did. Our stream has more follow-ups per task than we know theirs had. Our context count covers the Router alone and has no fixed system prompt, while DeepSeek's tokens cover every session. Our times are timers, not real model calls, and are not scaled like theirs. Only the direction and the mechanism carry over; our numbers confirm nothing about DeepSeek's.

### Router batching {§7.2}

The second experiment asks whether one Router session can keep up with a busy team.

> [!PAPER] · §7.2
>
> **What it says:** "The Router called a real model, while the Workers used mock models. Step by step, we raised the arrival rate of Triggers that need a decision from about 1 to about 40 per minute." "A decision can span several LLM requests, because the Router may reason over several steps or recall context through tool calls before it dispatches, so the time per decision can exceed the time per request."
>
> **What it means:**
>
> Only the Router is real here; Workers are fakes that answer at once. The test raises the load and watches three numbers: how many Triggers share one model call (the batch size), how long one call takes, and how much model time one decision costs on average.

> [!PAPER] · §7.2 · Figure 14
> [![Figure 14 of the essay: two panels against the arrival rate of Triggers that need a decision, per minute. Left: batch size B rises from 1.0 at about 1 per minute to about 2.8 at about 40 per minute, while time per request T rises only from about 2.5 to about 3.9 seconds. Right: router inference time per decision falls from about 6.4 seconds to about 1.5 seconds.](/img/papers/deepseek-superagent/fig14-batching.png)](/img/papers/deepseek-superagent/fig14-batching.png)
>
> **What it says:** "when the arrival rate of Triggers that need a decision rises from about 1 to about 40 per minute, the average batch size increases from 1.0 to 2.8. The time per request grows only from 2.5 s to 3.9 s, more slowly than the batch size, so the amortized inference time per decision falls from 6.4 s to 1.6 s."
>
> **What it means:**
>
> At a quiet time, every Trigger gets its own call, and a decision costs 6.4 seconds of model time (several calls, as the note above says). At 40 per minute, almost three Triggers share each call, a call takes only 1.4 seconds longer, and a decision costs 1.6 seconds. The Router gets cheaper per decision as it gets busier. The chart's last point reads closer to 1.5 than 1.6, a small mismatch inside the source; "about 1.5" is a fair reading of both.
>
> The essay draws a practical conclusion: "So at our current team size, there is no need to shard the Router layer prematurely at the cost of global context continuity." Splitting the Router into several would buy throughput that one Router already has, and would cost the shared memory that makes it useful.

> [!DEFINITION] Amortized time per decision
> The Router's total model time divided by the number of decisions it made. When several Triggers share one call, each pays only part of that call's time.

#### The batching rule, in two equations

Here is the mechanism as arithmetic. The idea: a call that reads $$b$$ Triggers takes a fixed time plus a small extra per Trigger, so the time per Trigger falls as $$b$$ grows.

$$
T(b) = a + c\,(b - 1), \qquad \text{time per Trigger} = \frac{T(b)}{b}
$$

- $$T(b)$$: seconds for one Router call that reads $$b$$ merged Triggers.
- $$a$$: the time of a call with one Trigger. From the essay's chart, $$a = 2.5$$ s.
- $$c$$: the extra time for each additional Trigger. A straight line through the essay's two points, 2.5 s at $$b = 1.0$$ and 3.9 s at $$b = 2.8$$, gives $$c = 1.4 / 1.8 = 0.778$$ s.
- $$b$$: the batch size.

Worked numbers: at $$b = 1$$, one call takes 2.5 s per Trigger. At $$b = 2.8$$, one call takes 3.9 s, which is $$3.9 / 2.8 = 1.39$$ s per Trigger. The essay's 1.6 s per decision is a little higher because one decision can take more than one call.

Assumptions: the call time grows in a straight line (true only over this small range: prefill is parallel, but a long enough input costs more), each Trigger needs one call, and the model judges merged Triggers as well as single ones. The essay names the limit of the last one: batching helps "Up to a point", set by "the context length and on how many Triggers the model can handle accurately in one turn."

The second equation predicts the batch size. When the Router is always busy, the next batch is whatever arrived during the current call. With $$\lambda$$ Triggers per second arriving, that gives $$b = \lambda\,T(b)$$, and solving for $$b$$:

$$
b = \frac{\lambda\,(a - c)}{1 - \lambda\,c}
$$

- $$\lambda$$: Triggers per second (40 per minute is $$\lambda = 0.667$$).
- It holds when the Router is always busy, $$\lambda a \ge 1$$ (above 24 per minute), and when $$\lambda c < 1$$.

Worked numbers: at 40 per minute, $$b = 0.667 \times 1.722 / (1 - 0.667 \times 0.778) = 2.38$$. The essay measured 2.8 at about 40 per minute; our simulation below gives 2.44, with its own simplified costs, so the two are not a match to compare. As $$\lambda c$$ approaches 1, the batch grows without limit, which is where the cap of the context window takes over.

#### Our batching simulation

We fed one simulated Router random Triggers at 1 to 40 per minute, for 20 minutes per rate and five seeds, once with batching and once with one Trigger per call. **Our simulation, not the paper's experiment**: the call time is the straight line above, and each decision is one call. Its sizes are not comparable to DeepSeek's measurement; only the direction and the mechanism carry over.

```text
== D. One Router alone: Triggers per minute vs batching (20 min per rate, 5 runs)
  rate/min mean batch s/request s/decision mean wait s    no batching: wait s
         1       1.00      2.50       2.50         2.5                    2.5
         5       1.03      2.52       2.46         2.8                    2.9
        10       1.09      2.57       2.36         3.1                    3.4
        20       1.29      2.73       2.11         3.9                    6.9
        30       1.71      3.05       1.79         4.9                  134.7
        40       2.44      3.62       1.48         6.2                  374.9
  one Trigger per call can serve at most 24 per minute; above that the queue only grows
  steady-state rule B = rate x T(B), solved: B = rate x (2.5 - 0.778) / (1 - rate x 0.778), rate in Triggers per second:
  30/min: rule 1.41, simulation 1.71, 40/min: rule 2.38, simulation 2.44
```

<figure class="fig"><svg viewBox="0 0 740 300" role="img" aria-label="Line chart of our simulated Router with batching. As Triggers arrive faster, from 1 to 40 per minute, the mean batch grows from 1.00 to 2.44, the time per call from 2.50 to 3.62 s, and the time per decision falls from 2.50 to 1.48 s."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Our simulation: one Router, Triggers merged into each call</text><line class="grid" x1="60" y1="252.0" x2="510" y2="252.0"/><text class="t-tick" x="52.0" y="256.0" text-anchor="end">0</text><line class="grid" x1="60" y1="202.0" x2="510" y2="202.0"/><text class="t-tick" x="52.0" y="206.0" text-anchor="end">1</text><line class="grid" x1="60" y1="152.0" x2="510" y2="152.0"/><text class="t-tick" x="52.0" y="156.0" text-anchor="end">2</text><line class="grid" x1="60" y1="102.0" x2="510" y2="102.0"/><text class="t-tick" x="52.0" y="106.0" text-anchor="end">3</text><line class="grid" x1="60" y1="52.0" x2="510" y2="52.0"/><text class="t-tick" x="52.0" y="56.0" text-anchor="end">4</text><text class="t-tick" x="60.0" y="270.0" text-anchor="middle">1</text><text class="t-tick" x="106.2" y="270.0" text-anchor="middle">5</text><text class="t-tick" x="163.8" y="270.0" text-anchor="middle">10</text><text class="t-tick" x="279.2" y="270.0" text-anchor="middle">20</text><text class="t-tick" x="394.6" y="270.0" text-anchor="middle">30</text><text class="t-tick" x="510.0" y="270.0" text-anchor="middle">40</text><line class="axis" x1="60" y1="252" x2="510" y2="252"/><polyline class="l3" points="60.0,202.0 106.2,200.7 163.8,197.5 279.2,187.4 394.6,166.6 510.0,129.9"/><g class="mark"><title>Triggers per call, 1 per minute: 1</title><circle class="s3 ring" cx="60.0" cy="202.0" r="5"/></g><g class="mark"><title>Triggers per call, 5 per minute: 1.03</title><circle class="s3 ring" cx="106.2" cy="200.7" r="5"/></g><g class="mark"><title>Triggers per call, 10 per minute: 1.09</title><circle class="s3 ring" cx="163.8" cy="197.5" r="5"/></g><g class="mark"><title>Triggers per call, 20 per minute: 1.29</title><circle class="s3 ring" cx="279.2" cy="187.4" r="5"/></g><g class="mark"><title>Triggers per call, 30 per minute: 1.71</title><circle class="s3 ring" cx="394.6" cy="166.6" r="5"/></g><g class="mark"><title>Triggers per call, 40 per minute: 2.44</title><circle class="s3 ring" cx="510.0" cy="129.9" r="5"/></g><polyline class="l2" points="60.0,127.0 106.2,126.0 163.8,123.5 279.2,115.6 394.6,99.5 510.0,70.9"/><g class="mark"><title>seconds per call, 1 per minute: 2.50</title><circle class="s2 ring" cx="60.0" cy="127.0" r="5"/></g><g class="mark"><title>seconds per call, 5 per minute: 2.52</title><circle class="s2 ring" cx="106.2" cy="126.0" r="5"/></g><g class="mark"><title>seconds per call, 10 per minute: 2.57</title><circle class="s2 ring" cx="163.8" cy="123.5" r="5"/></g><g class="mark"><title>seconds per call, 20 per minute: 2.73</title><circle class="s2 ring" cx="279.2" cy="115.6" r="5"/></g><g class="mark"><title>seconds per call, 30 per minute: 3.05</title><circle class="s2 ring" cx="394.6" cy="99.5" r="5"/></g><g class="mark"><title>seconds per call, 40 per minute: 3.62</title><circle class="s2 ring" cx="510.0" cy="70.9" r="5"/></g><polyline class="l1" points="60.0,127.0 106.2,129.2 163.8,134.0 279.2,146.5 394.6,162.7 510.0,177.9"/><g class="mark"><title>seconds per decision, 1 per minute: 2.50</title><circle class="s1 ring" cx="60.0" cy="127.0" r="5"/></g><g class="mark"><title>seconds per decision, 5 per minute: 2.46</title><circle class="s1 ring" cx="106.2" cy="129.2" r="5"/></g><g class="mark"><title>seconds per decision, 10 per minute: 2.36</title><circle class="s1 ring" cx="163.8" cy="134.0" r="5"/></g><g class="mark"><title>seconds per decision, 20 per minute: 2.11</title><circle class="s1 ring" cx="279.2" cy="146.5" r="5"/></g><g class="mark"><title>seconds per decision, 30 per minute: 1.79</title><circle class="s1 ring" cx="394.6" cy="162.7" r="5"/></g><g class="mark"><title>seconds per decision, 40 per minute: 1.48</title><circle class="s1 ring" cx="510.0" cy="177.9" r="5"/></g><line class="grid" x1="516.0" y1="70.9" x2="526.0" y2="70.9"/><rect class="s2" x="530.0" y="65.9" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="74.9" text-anchor="start">seconds per call: 3.62</text><line class="grid" x1="516.0" y1="129.9" x2="526.0" y2="129.9"/><rect class="s3" x="530.0" y="124.9" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="133.9" text-anchor="start">Triggers per call: 2.44</text><line class="grid" x1="516.0" y1="177.9" x2="526.0" y2="177.9"/><rect class="s1" x="530.0" y="172.9" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="181.9" text-anchor="start">seconds per decision: 1.48</text><text class="t-tick" x="285.0" y="292.0" text-anchor="middle">Triggers that need a decision, per minute</text><text class="t-tick" x="16.0" y="34.0" text-anchor="start"></text></svg><figcaption>Our simulation, not the paper's experiment: one Router that merges queued Triggers into each call. From 1 to 40 Triggers per minute, the mean batch grows from 1.00 to 2.44 and the time per call from 2.50 to 3.62 seconds, so the time per decision falls from 2.50 to 1.48 seconds. The sizes are not comparable to DeepSeek's measurement.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 740 280" role="img" aria-label="Line chart of our simulated Router. Mean wait from arrival to decision: with batching it stays between 2.5 and 6.2 s; with one Trigger per call it reaches 135 s at 30 per minute and 375 s at 40 per minute."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Our simulation: mean wait for a decision, with and without batching</text><line class="grid" x1="60" y1="232.0" x2="510" y2="232.0"/><text class="t-tick" x="52.0" y="236.0" text-anchor="end">0</text><line class="grid" x1="60" y1="187.0" x2="510" y2="187.0"/><text class="t-tick" x="52.0" y="191.0" text-anchor="end">100</text><line class="grid" x1="60" y1="142.0" x2="510" y2="142.0"/><text class="t-tick" x="52.0" y="146.0" text-anchor="end">200</text><line class="grid" x1="60" y1="97.0" x2="510" y2="97.0"/><text class="t-tick" x="52.0" y="101.0" text-anchor="end">300</text><line class="grid" x1="60" y1="52.0" x2="510" y2="52.0"/><text class="t-tick" x="52.0" y="56.0" text-anchor="end">400</text><text class="t-tick" x="60.0" y="250.0" text-anchor="middle">1</text><text class="t-tick" x="106.2" y="250.0" text-anchor="middle">5</text><text class="t-tick" x="163.8" y="250.0" text-anchor="middle">10</text><text class="t-tick" x="279.2" y="250.0" text-anchor="middle">20</text><text class="t-tick" x="394.6" y="250.0" text-anchor="middle">30</text><text class="t-tick" x="510.0" y="250.0" text-anchor="middle">40</text><line class="axis" x1="60" y1="232" x2="510" y2="232"/><polyline class="l2" points="60.0,230.9 106.2,230.7 163.8,230.5 279.2,228.9 394.6,171.4 510.0,63.3"/><g class="mark"><title>one Trigger per call, 1 per minute: 2.5</title><circle class="s2 ring" cx="60.0" cy="230.9" r="5"/></g><g class="mark"><title>one Trigger per call, 5 per minute: 2.9</title><circle class="s2 ring" cx="106.2" cy="230.7" r="5"/></g><g class="mark"><title>one Trigger per call, 10 per minute: 3.4</title><circle class="s2 ring" cx="163.8" cy="230.5" r="5"/></g><g class="mark"><title>one Trigger per call, 20 per minute: 6.9</title><circle class="s2 ring" cx="279.2" cy="228.9" r="5"/></g><g class="mark"><title>one Trigger per call, 30 per minute: 135</title><circle class="s2 ring" cx="394.6" cy="171.4" r="5"/></g><g class="mark"><title>one Trigger per call, 40 per minute: 375</title><circle class="s2 ring" cx="510.0" cy="63.3" r="5"/></g><polyline class="l1" points="60.0,230.9 106.2,230.7 163.8,230.6 279.2,230.2 394.6,229.8 510.0,229.2"/><g class="mark"><title>batching, 1 per minute: 2.5</title><circle class="s1 ring" cx="60.0" cy="230.9" r="5"/></g><g class="mark"><title>batching, 5 per minute: 2.8</title><circle class="s1 ring" cx="106.2" cy="230.7" r="5"/></g><g class="mark"><title>batching, 10 per minute: 3.1</title><circle class="s1 ring" cx="163.8" cy="230.6" r="5"/></g><g class="mark"><title>batching, 20 per minute: 3.9</title><circle class="s1 ring" cx="279.2" cy="230.2" r="5"/></g><g class="mark"><title>batching, 30 per minute: 4.9</title><circle class="s1 ring" cx="394.6" cy="229.8" r="5"/></g><g class="mark"><title>batching, 40 per minute: 6.2</title><circle class="s1 ring" cx="510.0" cy="229.2" r="5"/></g><line class="grid" x1="516.0" y1="63.3" x2="526.0" y2="63.3"/><rect class="s2" x="530.0" y="58.3" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="67.3" text-anchor="start">one Trigger per call: 375</text><line class="grid" x1="516.0" y1="229.2" x2="526.0" y2="229.2"/><rect class="s1" x="530.0" y="224.2" width="10" height="10" rx="2"/><text class="t-note" x="546.0" y="233.2" text-anchor="start">batching: 6.2</text><text class="t-tick" x="285.0" y="272.0" text-anchor="middle">Triggers that need a decision, per minute</text><text class="t-tick" x="16.0" y="34.0" text-anchor="start">seconds</text></svg><figcaption>Our simulation, not the paper's experiment: the mean wait from a Trigger's arrival to its decision. With batching it stays between 2.5 and 6.2 seconds. With one Trigger per call it is fine up to 20 per minute, then reaches 135 seconds at 30 per minute and 375 seconds at 40. DeepSeek did not test a Router without batching; this shows only the mechanism.</figcaption></figure>

The first chart moves in the same direction as DeepSeek's: the batch grows, the call time grows more slowly, and the time per decision falls. That only shows the mechanism works as described, not that DeepSeek's sizes are right; our call-time line was taken from their two points, and our decisions take one call each, which is why ours starts at 2.5 s, not 6.4 s.

The second chart shows why batching matters more than the first chart suggests. Without it, a Router that spends 2.5 seconds per Trigger can serve at most 24 Triggers per minute. Below that, it is fine. Above it, the queue grows without end: at 40 per minute, a Trigger waits more than six minutes on average, and the wait would keep growing with a longer test. With batching, the wait stays near six seconds, because a longer queue makes the next call carry more. Batching turns overload into a slightly larger batch.

The rule of the last section is close at 40 per minute (2.38 against 2.44 in the simulation) and further off at 30 (1.41 against 1.71): random bursts make some batches much larger than the average, which the simple rule ignores.

### What the experiments cannot show

> [!WARNING] Read the numbers with their conditions
> - **Synthetic workload.** About 300 messages per run, written for the test, with coding replaced by a timer. Real chats have longer and messier tasks.
> - **Quality is not measured.** The essay says interleaved contexts in one session "degrades the results", but no number tests it. A design could finish faster and write worse code, and these tables would not show it.
> - **Small samples.** Each p95 comes from five runs of about 20 tasks; DeepSeek does not say how the runs were pooled. One slow run moves it, as the purple tail shows.
> - **Not "one task".** Some press summaries described 15.7 against 29.5 minutes as the time for one task. Both are p95 times over many tasks, and the 29.5 is the neutral-prompt baseline only; the delegation-first p95 is 29.0 and its median 13.8.
> - **One team's setup.** The Router's prompts, the model, the subagent tool and the scaling of time all belong to DeepSeek's setup. The prototype contains no experiment code, so the test cannot be rerun from what was published.
> - **Batching was tested alone.** Workers were mocks, and the load went to about 40 Triggers per minute. The essay does not say what happens beyond that.

## Open problems {§8}

The essay ends with what it has not solved, in four areas.

> [!PAPER] · §8
>
> **What it says:** problems remain in "scaling the two-level architecture (Section 8.1), working with an agent without sessions (Section 8.2), context boundaries and agent-to-agent (A2A) communication (Section 8.3), and security and privacy (Section 8.4)."
>
> **What it means:**
>
> **Scaling (§8.1).** A larger organisation may need several Routers, which brings back the continuity-throughput trade-off inside the Router layer. Over months, long-term memory becomes "the main bottleneck".
>
> **Interfaces beyond sessions (§8.2).** If sessions are hidden, how should tasks appear to people, and how do they step in mid-task? The essay thinks the chat window is partly a habit.
>
> **Context boundaries and A2A (§8.3).** Parts of an organisation that must not share context need separate instances, which must then talk across a permission boundary.
>
> **Security (§8.4)** is the sharpest one.

> [!PAPER] · §8.4
>
> **What it says:** the cloud loop "keeps taking in external events, while endpoint devices hold private code, sensitive data, and local credentials." "If a server-side intrusion or a prompt injection compromises the Agent Loop, every endpoint device connected to it could be taken over." And: "As long as credentials on an endpoint can enter the model's context, normal execution can expose them. The agent therefore needs a way to use credentials without ever seeing them."
>
> **What it means:**
>
> Anyone who can post in the chat can put text in front of the agent. **Prompt injection** is text that tries to give it orders. In a local agent the damage stays on one machine; here, one compromised cloud loop has a daemon on every connected laptop. And even with no attacker, a token in a file the agent reads ends up in the model's context. The essay wants an agent that uses a credential without ever seeing it, and does not have one yet.

> [!DEFINITION] Prompt injection
> Text inside the agent's input, such as a chat message, an email or a web page, written to make the agent follow the attacker's instructions instead of its own.

> [!DEFINITION] A2A (agent-to-agent communication)
> Agents that represent different people or permission boundaries talking to each other to get work done. The essay uses the term in general, not for a specific protocol.

The open prototype handles part of this in code: allowed lists decide who may start work, message text can never change those permissions, and environment variables whose names contain KEY, PASSWORD, SECRET or TOKEN are removed. Its guide admits that a Worker can still read the operator's home directory, and suggests a dedicated OS account.

## The agents you already know

The essay calls personal agents just one use of this always-on, event-driven way of working, and expects personal agents and agents for software teams to end up with similar designs. Three products make a good test of that prediction: OpenAI's dots, Meta's Muse, and Instinct. (OpenAI writes the name in lowercase.)

A rule for this section: **we never infer how a product is built.** Each fact carries a label. **Company-stated** means the company's own docs, posts or terms say it. **Press-reported** means a news outlet said it and the company has not confirmed it. **Not disclosed** means we looked and found nothing. "Similar" below means similar in purpose, not that a company uses DeepSeek's mechanism.

**OpenAI's dots** (company-stated): an always-on agent inside OpenAI's app, a named character that is the same on every channel: the app, voice calls, Slack and text messages. It works between conversations and comes back with results or decisions that need you.

**Meta's Muse** (company-stated): a personal agent you message in its own app or in WhatsApp. It keeps working after you close the app and comes back when something changes or needs approval. Each user gets a dedicated, isolated virtual machine in the cloud. Meta has published the most about how it is built, including a long security essay.

**Instinct** (company-stated): an assistant you text or call, with, in its own words, no new interface; it uses a phone and a computer the way you do. Its terms say it may send you messages on its own. Almost nothing technical is public: no blog posts, no architecture, no model name.

### The map

| The essay's module | OpenAI's dots | Meta's Muse | Instinct |
|---|---|---|---|
| Router and Workers (§2) | Similar: it divides work among background agents that run in parallel and report back, and you can keep talking meanwhile (company-stated). Whether the dot itself stays a pure router: not disclosed. | Similar: it launches many subagents, with a separate browser subagent per browser task (company-stated). How it splits coordinating from working: not disclosed. | Not disclosed |
| Triggers (§3) | Its own wake-ups, schedules, and supported events, such as new bug reports in a Slack channel (company-stated) | Works on schedules and in response to relevant events (company-stated) | Not disclosed |
| Two-stage filter, code then model (§3.1) | Not disclosed. Watching starts only for channels and events you name (company-stated). | Not disclosed | Not disclosed |
| Threads and pass-through (§3.2) | Not disclosed | Not disclosed | Not disclosed |
| Inline & Spill, Chain of Recall (§3.3) | Not disclosed. Memory has three layers: the conversation, the app's memory, and the dot's own notes (company-stated). | Not disclosed. Memory lives in files you can read and edit (company-stated). | Not disclosed |
| Acting ahead (§3.4) | Similar: read-only proactive research in the background, reported to the dot (company-stated) | Similar: background work, then a check of whether the result is worth telling you (company-stated) | Not disclosed |
| Full-duplex (§4.1) | Behaviour: you can keep talking while it works (company-stated). Tool interface: not disclosed. | Behaviour: you can interrupt or send several tasks at once (company-stated). Tool interface: not disclosed. | Not disclosed |
| Stateless compute, state in a database (§5.1) | Not disclosed | Different: a persistent VM per user, with durable state in a database kept apart from the runtime (company-stated) | Not disclosed |
| Device daemon, BYOM (§5.2) | Similar: connect your own computers; the cloud coordinates and commands run on the laptop (company-stated). Implementation: not disclosed. | A Mac app can reach what you allow on your Mac (company-stated); press reports it works with local files, Mail, Messages and Calendar (press-reported). How it links to the cloud VM: not disclosed | Not disclosed |
| Watchdog for progress (§6) | Not disclosed (it has a safety reviewer, see below) | Not disclosed (it has a safety gatekeeper, see below) | Not disclosed |

### Five links that hold

**1. Credentials the agent never sees: Muse already ships an answer to §8.4.** Meta's security essay (company-stated) describes Sentinel, a separate host-side agent outside the cell where Muse runs. Muse proposes actions; only Sentinel can grant them. Code in the agent's cell sees only a stand-in (surrogate) token, and Sentinel swaps in the real token, from a separate key store, at the network boundary. That is the essay's wish, built. Meta also says (company-stated) that prompt injection remains an open problem. OpenAI's dots sends website passwords through a sign-in form straight to its cloud browser, outside the model's view, and OpenAI's docs warn that code on the dot's computer can still read an exposed token or cookie (both company-stated).

**2. Connecting your own computer is BYOM.** A dot can use computers you connect from its profile; the cloud coordinates the work, and a command that reads a file on your laptop runs on your laptop, under your local security policy (company-stated). The computer must be online with OpenAI's desktop app open (company-stated). That is §5.2's endpoint daemon in product form. What the connection is made of: not disclosed.

**3. Read-only proactive research is acting ahead, made safe.** The dot's background research reads your connected apps and keeps private notes, and its tools cannot send messages, change app content, or control your browser or computer (company-stated). Compare §3.4: prepare in the background, let a person or a stricter check decide. It is safer by construction than "silently reproduce and fix", because the speculative part cannot act at all.

**4. Parallel background work while you keep talking.** Both dots and Muse describe what the two-level design and the full-duplex loop produce: many tasks running behind one conversation that stays responsive (company-stated, for both). Neither says how its coordinator is built, so we cannot say whether it is a Router in the essay's sense.

**5. Stay quiet unless it matters.** Muse checks each background result for whether it is worth surfacing, and Meta's design essay says the bar for an unprompted message has to be high (company-stated). The dot lets you say which changes deserve an update and where each kind should go, for example routine progress in the app and decisions in Slack (company-stated). This is the essay's Proactive characteristic ("stays quiet otherwise") and the prototype's principle of spending as little attention as possible.

### One link that does not hold: two kinds of overseer

dots and Muse both have something that looks like the Watchdog: a second system outside the agent's own loop. OpenAI's dots have Auto-review, which checks actions that could affect accounts or share information, and can let them proceed, ask you, or hand the step to you (company-stated). Muse has Sentinel (company-stated). Instinct has not published how it checks its agent's actions.

These watch for something different. The essay's Watchdog watches **progress**: is a Worker stuck, looping or drifting? The products' overseers watch **permission**: is this one action allowed? Both sit outside the main loop, but they are cousins, not the same thing. No product here says it has a progress monitor, and the essay's Watchdog does not check single actions for safety.

### What the essay adds, and what Instinct shows

The essay publishes the parts that make an always-on agent affordable and orderly, which none of the three products describe: the cost of listening and the code-first filter that controls it, follow-ups that skip the coordinator, context loaded by locality and recalled by ID, an asynchronous tool interface, a Watchdog for progress, and two experiments with their limits. The products, in turn, publish more on what the essay leaves open: permissions, credentials, approvals and prompt injection.

Instinct is the opposite case. From its own pages we know how you reach it and that it may message you first. Its model, its triggers, whether it runs tasks in parallel, and where it runs are all not disclosed. When a company publishes this little, the right entry in a comparison table is "not disclosed", not a guess.

## The essay against its open prototype

The prototype is the only part of this design anyone outside DeepSeek can run. Its README says it differs from the internal version and that some designs in the essay are future directions. Here is what it has.

| The essay | The open prototype |
|---|---|
| Router: one long-lived session, no shell needed, lighter model | One main Session; it has a shell (a prompt rule keeps it from reading code); both roles default to the same model |
| Workers: isolated context, full tools, strongest model | One Executor Session per Ticket, in its own directory; at most 3 at once by default |
| Two-stage filter | An admission table in code, then the model judges candidates against written rules |
| Threads, subscription, pass-through | Implemented; stricter: a Worker cannot drop its origin Thread or its pull request |
| Router batching | Queued Triggers merge into the next step; one routing call takes 1 to 20 decisions; no measurement code |
| Inline & Spill | Implemented with fixed limits: 4,000 / 1,200 / 400 / 50 characters |
| Chain of Recall | One read tool with resource paths instead of several `read_*` tools |
| Acting ahead, "silently reproduce and fix" | Not shipped; proactive work starts record-only, with copy and visual rules |
| Full-duplex, `start()` / `stop()` | Automatic: shell commands go to the background after 5 seconds |
| 100-word IM replies | Enforced in code |
| Cloud compute, state database, device daemons | Not implemented: one local process with one SQLite file |
| Watchdog judging progress | An hourly health check the operator schedules; no progress judging |
| Experiments | Not included |

## Exercises

1. Your agent's Router uses 2.5 seconds per call and your team sends 30 Triggers per minute at peak. Without batching, what happens to the queue? With batching, use the second equation to estimate the batch size, and say which assumption you trust least.
2. Design a Watchdog check, in plain English, for a Worker that is "making progress" by number of edits but is drifting from its task. What would it read, and what would it do?
3. The essay wants an agent that uses credentials without seeing them. Sketch how Muse's surrogate-token idea would work for a Super-agent's device daemon running `git push`.
4. DeepSeek's Super-agent read about 3.8 times the cache-read tokens of the neutral single session. Name two changes from Part 1 that reduce this cost, and one that would increase it.
5. Pick one product feature from the map (for example the dot's read-only proactive research). Write the one sentence a company would have to publish for you to move a "not disclosed" cell to "similar".

> [!TAKEAWAYS] Key takeaways
> - **Full-duplex:** `start()` returns "Started" at once and the result comes back later as an event, so the agent can answer while its tools run. The prototype does this by moving commands to the background after 5 seconds.
> - **Channel-aware output:** short chat replies (a 100-word cap, enforced in the prototype's code) and full write-ups on GitHub.
> - **Compute, state and environment apart:** a stateless loop in the cloud, sessions in a database, and a small daemon on each machine (BYOM). The essay points to Anthropic's "Decoupling the brain from the hands" as the same split.
> - **The Watchdog** is an agent outside the system that checks progress and drift, not only whether processes are alive.
> - **§7.1:** Super-agent p50 / p95 was 12.4 / 15.7 minutes against 20.4 / 29.5 for a single session that never delegated, over about 20 tasks per run and 5 runs, with coding simulated by a timer.
> - **The prompt problem:** with a neutral prompt the single session never delegated; with a delegation-first prompt it delegated in 4 of 5 runs. The two-level design makes delegation a rule, not a judgment.
> - **Pass-through** left completion times unchanged and cut cache-read tokens from 31.8M to 23.2M per run (37% more without it).
> - **The price:** the Super-agent read about 3.8 times the cache-read tokens of the neutral single session (our arithmetic).
> - **Batching:** from about 1 to about 40 Triggers per minute, batch 1.0 to 2.8, call time 2.5 to 3.9 s, time per decision 6.4 to 1.6 s (the chart reads about 1.5). In our simulation (a mechanism, not a size comparable to DeepSeek's), batching kept the wait near 6 s where one Trigger per call waited over 6 minutes.
> - **Products:** dots and Muse ship parallel background work, quiet-by-default updates and (dots) BYOM; Muse's Sentinel answers the essay's credential question. Their overseers watch permission, the Watchdog watches progress. Instinct discloses almost nothing.

<details>
<summary>Research notes: reading Figures 12 and 14 closely</summary>

We read both charts from DeepSeek's images by pixel position, to about ±0.1 minute and ±0.05 tasks on Figure 12, and about ±0.02 on Figure 14. These are our readings, not numbers the essay prints.

**Figure 12.** About 21.6 work requests arrive per run on average (the text says "about 20"), all in the first 20.75 scaled minutes. The Super-agent curves reach 10 tasks at about 18.6 minutes and 20 tasks at about 26.6, and end near 30.5. The neutral session reaches 10 tasks at 27.0 minutes and finishes at about 34.5, in two big jumps. The delegation-first session is ahead of the Super-agent until about minute 17, sits near 19 tasks from minute 31, and takes its last step at about 49.7. That last step is 0.58 of a task in a five-run mean, which suggests about three tasks finished late in the one run that did not delegate. That last point is our inference.

**Figure 14.** Seven load levels: about 1.3, 3.3, 6.0, 13.7, 21.0, 26.0 and 40.5 Triggers per minute. Batch size 1.00, 1.00, 1.05, 1.26, 1.53, 1.84, 2.83. Time per request 2.54, 2.46, 2.67, 2.92, 2.74, 3.24, 3.93 s (not monotonic). Time per decision 6.35, 5.94, 5.32, 3.65, 2.75, 2.28, 1.54 s. The last value is why we write "about 1.5" where the text says 1.6. If each decision's time is its share of its calls, then decision time × batch / request time gives the calls per decision: about 2.5 at the lowest load and about 1.1 at the highest. A busy Router seems to need fewer steps per decision, perhaps because more of the context it needs is already in its recent history. That is our inference; the essay does not say.

**A wording detail.** The Chinese for "Four end-to-end designs ran at the same time" is 同时驱动四种端到端方案, which can also be read as the chat and CI streams driving the four designs together. We do not claim the four ran on one shared stream.

</details>

<details>
<summary>Research notes: more on the three products</summary>

All company-stated unless marked.

- **dots.** Docs describe three kinds of trigger: its own wake-ups (it decides when to pause and wake), saved schedules, and event monitoring where a connected service supports it. Adding it to a Slack channel does not by itself start monitoring; you name what to watch. A new delegated task gets instructions and context for that work, not every conversation, which is a context boundary between coordinator and workers. Pause, stopping delegated tasks and cancelling schedules are separate controls. Auto-review's outcomes are proceed, ask or hand off, and the dot cannot turn off a required check; the enterprise docs say that its coverage of browser, desktop and delegated actions is still under review, and that dashed task boundaries in their diagram do not establish isolation. A separate OpenAI developer post about securing a different persistent agent describes a credential broker; it is not about dots, so we do not attribute it.
- **Muse.** The agent harness runs in a restricted container cell on the user's VM. Outside the cell: separate safety classifiers, workers that run connector code with scoped credentials, a credential store that mints surrogate tokens, Sentinel, the database and proxies. The browser subagent sees only the accessibility tree. The email connector strips one-time codes and password-reset links. Meta's model card for its agent model describes mapping incoming prompts to the right task inside one messy, single-threaded conversation, the closest any company comes to describing a Router's job. Meta also describes a protocol for Muse to talk to businesses' own agents, an example of §8.3's agent-to-agent problem across an organisation boundary.
- **Instinct.** We use only its homepage and terms: you text or call it; it may message you proactively; material in its "Vault" is not used for training. Nothing else about how it works is published.

</details>

<details>
<summary>Run it yourself</summary>

The script is [`code/papers/deepseek-superagent/superagent_sim.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-superagent/superagent_sim.py). Part D of its output is the batching sweep above. It needs only Python 3, calls no model and needs no key, and every run prints the same numbers. The figures come from `figs.py`, which reads `results/superagent_sim.json`.

```bash
python superagent_sim.py && python figs.py
```

<figure><img src="/img/papers/deepseek-superagent/superagent_sim-run.png" alt="Terminal output of superagent_sim.py: the busy-morning message table, completion times for the three designs, the Router's load with and without pass-through, and the batching sweep of a Router alone with the steady-state rule" loading="lazy" /><figcaption>The full output of superagent_sim.py, as it ran for this article. Our simulation, not the paper's experiment.</figcaption></figure>

</details>

## References

**Papers**

1. DeepSeek Harness team (Yujia Qiao). [*Exploring Super-agent Design: Towards a More Autonomous Agent System*](https://x.com/DeepSeekHarness/status/2116857257245987236). X Article (official English, machine-translated by DeepSeek), 2026.
2. DeepSeek Harness team. [*Super-agent 设计探索：迈向更自主的 Agent 系统*](https://mp.weixin.qq.com/s/zoS7GlReWPhfCjENGxXCdg) (Chinese original). WeChat, 2026.

**Engineering blogs and docs**

3. Anthropic (Lance Martin, Gabe Cemaj, Michael Cohen). [*Scaling Managed Agents: Decoupling the brain from the hands*](https://www.anthropic.com/research/managed-agents). Anthropic Engineering.
4. OpenAI. [*dots: tasks and memory*](https://developers.openai.com/codex/dots/tasks-and-memory), [*computers and apps*](https://developers.openai.com/codex/dots/computers-and-apps), [*controls*](https://developers.openai.com/codex/dots/controls) and [*dots security*](https://developers.openai.com/codex/enterprise/dots-security). OpenAI developer docs.
5. Meta (Tarek Sheasha). [*How We Built Safety Into Muse*](https://muse.ai/blog/security-and-safety-for-ai-agents-our-approach-with-muse). Muse blog.
6. Muse (Mona Sarantakos, Christine Awad). [*How we designed Muse*](https://muse.ai/blog/how-we-designed-muse). Muse blog.
7. Muse. [*Muse Keeps Your Data Safe: Security & Privacy By Design*](https://muse.ai/security-and-privacy).
8. Instinct. [*Home page*](https://instinct.com/) and [*Terms*](https://instinct.com/terms).

**Code**

9. DeepSeek. [*dsh-superagent-prototype*](https://github.com/deepseek-ai/dsh-superagent-prototype). GitHub, 2026. Research prototype, MIT licence.
10. Our simulation. [*code/papers/deepseek-superagent*](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-superagent).

**Next:** that is the whole essay. For the models behind DeepSeek Harness, from V3 to the reasoning models and how to run them, read the series [DeepSeek, From the Ground Up](/writings/deepseek-1-every-model-and-what-is-open/). For the inference side of batching, prefill and cached tokens, read [How an LLM Writes: Prefill and Decode](/writings/llm-inference-1-prefill-and-decode/).

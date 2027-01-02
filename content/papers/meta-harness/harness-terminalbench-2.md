---
title: "TerminalBench-2: One Look Before the First Step"
description: "After six failed edits, the proposer stopped changing the agent and only told it what is installed. We run that shell command, replay the completion check, and read what the score does not show."
part: 4.4
covers: "§4.3, Table 7, Figure 9, Appendices A.2 and B.3"
date: 2026-10-18
tags: [meta-harness, retrieval, bm25, agents, terminal-bench]
---

An agent is dropped into an unknown computer with one written task. It types `pwd`, then `ls`, then `which python3`. Three turns are gone, and the work has not started.

Meta-Harness searched for a better **harness**, the code that runs such an agent, on 89 hard terminal tasks. The change that won is small: take one look around before the first turn. This page asks how the search found it, what it is worth, and how far we can trust the score.

## TerminalBench-2: a harness for an agent {§4.3}

Here the model does not answer one question. It works as an **agent**. It types commands into a terminal, reads what comes back, and decides what to do next. It repeats this for many steps, until it thinks the task is done.

> [!DEFINITION] Agent and terminal
> A **terminal** is the text window where a person types commands to a computer (`ls` lists files, `python3 run.py` runs a program). An **agent** here is a language model in a loop: it reads the screen, writes the next command, and repeats. The code that runs this loop is the agent's harness.

> [!PAPER] · §4.3
> [![The first paragraph of Section 4.3, with 89 challenging tasks, fully autonomous execution, Terminus 2 and Terminus-KIRA, search and final evaluation on the same 89-task benchmark, discovery problem, and regex-based audits for task-specific string leakage highlighted](/img/papers/meta-harness/p4-tb2-setup.png)](/img/papers/meta-harness/p4-tb2-setup.png)
>
> **What it says:** TerminalBench-2 has "89 challenging tasks" that need "fully autonomous execution". The search starts from two open harnesses, "Terminus 2 [33] and Terminus-KIRA [25]". The authors do "search and final evaluation on the same 89-task benchmark", and treat it as a "discovery problem". They check for overfitting with manual inspection and "regex-based audits for task-specific string leakage".
>
> **What it means:**
>
> Each task drops the agent into a fresh sandbox with one written instruction. Task names in the paper include `configure-git-webserver`, `protein-assembly` and `path-tracing`. No human answers questions. At the end, an automatic test checks the result, and the task passes or fails.
>
> The second half of the paragraph breaks a rule that the paper's [math experiment](part-4-math-and-terminalbench.md#the-search-and-the-test) follows, and the authors say so. There is no separate test set: the search and the final score use the same 89 tasks. They call this a discovery problem: the goal is to find the best harness for this benchmark, the way a team climbs a public leaderboard. Their reason is cost and size. Each evaluation is expensive, and splitting 89 tasks would leave too few to steer the search.
>
> The price is that the score may overfit. A harness could, in principle, contain hints for specific tasks. So the authors search the evolved code for strings from the tasks, and read it by hand. Keep this in mind when you read Table 7: it is a search score, not a held-out score.

**Terminus 2** and **Terminus-KIRA** are public agent harnesses written by people; KIRA improves on Terminus 2. **Opus 4.6** is a large model, and **Haiku 4.5** is a smaller one from the same family. A **leaderboard** is a public list of scores.

> [!DEFINITION] Sandbox
> A closed, throw-away computer (usually a container) where an agent can run any command without harming anything else. Each TerminalBench-2 task starts in its own fresh sandbox.

> [!DEFINITION] TerminalBench-2 and pass rate
> TerminalBench-2 is a public benchmark of 89 terminal tasks with automatic tests. The **pass rate** is the share of task attempts whose tests pass. The released harness reports each task over 5 attempts.

> [!PAPER] · §4.3, Table 7
> [![The Results paragraph of Section 4.3 beside Table 7, with 76.4% pass rate, Terminus-KIRA 74.7%, unable to reproduce, 37.6% and Goose 35.5% highlighted. The table lists pass rates for Opus 4.6 harnesses from 58.0 to 81.8 and Meta-Harness 76.4, and for Haiku 4.5 harnesses from 13.9 to 35.5 and Meta-Harness 37.6](/img/papers/meta-harness/p4-tb2-results.png)](/img/papers/meta-harness/p4-tb2-results.png)
>
> **What it says:** with Opus 4.6, the discovered harness reaches a "76.4% pass rate", above "Terminus-KIRA (74.7%)", and second on the leaderboard. Only ForgeCode (81.8%) is higher, but the authors were "unable to reproduce" it from its public code. With Haiku 4.5 the discovered harness reaches "37.6%", above the best reported agent ("Goose, 35.5%").
>
> **What it means:**
>
> Table 7 compares harnesses around the same model. Every row in the top half uses Opus 4.6, a strong model. Every row in the bottom half uses Haiku 4.5, a smaller one. The column "Auto" marks the one harness that was written by a search, not by people.
>
> On Opus 4.6, the gain over the starting harness is small: 76.4% against 74.7%, which is 1.7 points. On Haiku 4.5 the gain over Terminus-KIRA is larger: 37.6% against 33.7%, which is 3.9 points. A likely reason: a weaker model wastes more steps, so a harness that saves steps helps it more.
>
> The ForgeCode sentence is worth noticing. A leaderboard score is only as good as the code behind it. The authors could not reach 81.8% with the public ForgeCode code, so that number may depend on parts that are not public. Meta-Harness, by contrast, released its full harness, and this page reads it.

<figure class="fig"><svg viewBox="0 0 680 270" role="img" aria-label="Bar chart of the Haiku 4.5 rows of Table 7: the hand-written harnesses score 13.9 to 35.5 percent, Meta-Harness 37.6 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="30.0" text-anchor="start">Table 7: TerminalBench-2 pass rate with Haiku 4.5</text><text class="t-tick" x="162.0" y="59.0" text-anchor="end">OpenHands</text><g class="mark"><title>OpenHands: 13.9%</title><rect class="s1" x="170.0" y="43.0" width="129.7" height="22.0" rx="3"/></g><text class="t-val" x="305.7" y="59.0" text-anchor="start">13.9%</text><text class="t-tick" x="162.0" y="89.0" text-anchor="end">Anthropic's agent</text><g class="mark"><title>Anthropic's agent: 27.5%</title><rect class="s1" x="170.0" y="73.0" width="256.7" height="22.0" rx="3"/></g><text class="t-val" x="432.7" y="89.0" text-anchor="start">27.5%</text><text class="t-tick" x="162.0" y="119.0" text-anchor="end">Terminus 2</text><g class="mark"><title>Terminus 2: 28.3%</title><rect class="s1" x="170.0" y="103.0" width="264.1" height="22.0" rx="3"/></g><text class="t-val" x="440.1" y="119.0" text-anchor="start">28.3%</text><text class="t-tick" x="162.0" y="149.0" text-anchor="end">Mini-SWE-Agent</text><g class="mark"><title>Mini-SWE-Agent: 29.8%</title><rect class="s1" x="170.0" y="133.0" width="278.1" height="22.0" rx="3"/></g><text class="t-val" x="454.1" y="149.0" text-anchor="start">29.8%</text><text class="t-tick" x="162.0" y="179.0" text-anchor="end">Terminus-KIRA</text><g class="mark"><title>Terminus-KIRA: 33.7%</title><rect class="s1" x="170.0" y="163.0" width="314.5" height="22.0" rx="3"/></g><text class="t-val" x="490.5" y="179.0" text-anchor="start">33.7%</text><text class="t-tick" x="162.0" y="209.0" text-anchor="end">Goose</text><g class="mark"><title>Goose: 35.5%</title><rect class="s1" x="170.0" y="193.0" width="331.3" height="22.0" rx="3"/></g><text class="t-val" x="507.3" y="209.0" text-anchor="start">35.5%</text><text class="t-tick t-strong" x="162.0" y="239.0" text-anchor="end">Meta-Harness</text><g class="mark"><title>Meta-Harness: 37.6%</title><rect class="s1" x="170.0" y="223.0" width="350.9" height="22.0" rx="3"/></g><text class="t-val" x="526.9" y="239.0" text-anchor="start">37.6%</text></svg><figcaption>The Haiku 4.5 rows of Table 7, from the paper. Hand-written harnesses around the same model range from 13.9% to 35.5%. The harness that Meta-Harness found reaches 37.6%. The row "Anthropic's agent" is Anthropic's own coding agent, the same tool the paper uses as its proposer.</figcaption></figure>

> [!PAPER] · §4.3
> [![The paragraph on the qualitative behavior of the proposer, with both candidates regressed, confounded by the shared prompt intervention and safer additive modification highlighted](/img/papers/meta-harness/p4-tb2-proposer.png)](/img/papers/meta-harness/p4-tb2-proposer.png)
>
> **What it says:** in early iterations, the proposer combined structural fixes with prompt edits, and "both candidates regressed". It then guessed that the regressions were "confounded by the shared prompt intervention", tested the fixes without the prompt change, and turned to a "safer additive modification" that became the best candidate.
>
> **What it means:**
>
> This is a story about reasoning, not luck. Two changes made the harness worse. Both changes had something in common: a rewrite of the prompt. So the proposer asked: was it the fix, or was it the shared prompt rewrite? It tested the fixes alone and saw a much smaller drop. That pointed at the prompt.
>
> After more failed attempts to repair the loop itself, the proposer changed its plan. It stopped editing what the agent does, and only added information at the start. [Inside a Search Run](harness-inside-a-search-run.md) walks through the whole trajectory, iteration by iteration. Here we look at the change that won.

> [!PAPER] · Appendix A.2
> [![The iteration 7 passage of Appendix A.2, with purely additive, environment snapshot via a single shell command before the first LLM call, and without risking regression on already-passing tasks highlighted](/img/papers/meta-harness/p4-a2-iter7.png)](/img/papers/meta-harness/p4-a2-iter7.png)
>
> **What it says:** after six regressions from the 64.4% baseline, the proposer wrote that its new candidate is "purely additive". It gathers an "environment snapshot via a single shell command before the first LLM call" and adds it to the first prompt. It should save wasted turns "without risking regression on already-passing tasks".
>
> **What it means:**
>
> The quoted text is the proposer's own note, saved in the search log. Its logic is the logic of a careful engineer. Every earlier change touched code that passing tasks also depend on, so every change could break something that worked. A new block of text in the first prompt leaves the loop as it was. It can still distract the model, so the risk is lower, not zero.
>
> Note the number 64.4%. That is the score of Terminus-KIRA inside this search run, not the 74.7% of the leaderboard. The paper does not explain the gap. It does show that scores inside a search can differ from final scores. That is one more reason the proposer needed several tries to see a pattern.

## The discovered agent harness {§Appendix B.3, Figure 9}

> [!PAPER] · Appendix B.3
> [![The first paragraph of Appendix B.3 and the proposer's recorded hypothesis, with native tool calling, 30KB output cap, multi-perspective completion checklist, environment bootstrapping, and reduce wasted exploration episodes by 3 to 5 turns highlighted](/img/papers/meta-harness/p4-b3.png)](/img/papers/meta-harness/p4-b3.png)
>
> **What it says:** the harness builds on Terminus-KIRA and keeps its "native tool calling", its "30KB output cap" and its "multi-perspective completion checklist". The new part is "environment bootstrapping": before the loop starts, one compound shell command takes a snapshot of the sandbox, and the snapshot goes into the first prompt. The proposer expected it to "reduce wasted exploration episodes by 3--5 turns".
>
> **What it means:**
>
> Picture a plumber called to a house they have never seen. A good one does not start by guessing. They first look: where is the main valve, what kind of pipes, which tools are in the van. Agents without the snapshot do the same, but they do it one command per turn: `pwd`, then `ls`, then `which python3`. Each turn costs a full model call.
>
> The bootstrap does all that looking in one shot, before the model's first turn, and hands it over as text. The model starts its first turn already knowing what is installed.
>
> The three inherited parts are worth a sentence each. Native tool calling means the model returns structured commands through the API's tool feature, not free text that must be parsed. The output cap cuts any terminal output to 30 KB, so one noisy command cannot flood the context. The checklist makes the agent confirm twice before it ends the task; we replay it in code.

> [!DEFINITION] Tool calling
> A feature of model APIs: the program lists tools (with names and typed arguments), and the model answers with a structured request to call one. The released harness has three tools: `execute_commands`, `task_complete` and `image_read`.

> [!PAPER] · Appendix B.3
> [![The paragraph on what the snapshot includes, with guarded by a 15-second timeout and fails silently, and roughly 80 lines on top of Terminus-KIRA highlighted](/img/papers/meta-harness/p4-b3-snapshot.png)](/img/papers/meta-harness/p4-b3-snapshot.png)
>
> **What it says:** the snapshot has the working directory, a listing of `/app` (at most 20 entries), the versions of Python, GCC, G++, Node, Java, Rust and Go, the package managers, and the memory. The command is "guarded by a 15-second timeout and fails silently". The whole change is "roughly 80 lines on top of Terminus-KIRA".
>
> **What it means:**
>
> "Fails silently" is a design choice. If anything goes wrong, the harness adds nothing and the agent runs as before. So a failed snapshot does not stop the agent. The added text could still mislead the model, but the loop itself stays the same. That is the "purely additive" promise of the proposer, written into the code.
>
> Eighty lines is a small change for a gain of 1.7 points on a hard public benchmark. The search did not invent a new agent. It found one missing piece of an existing one.

> [!PAPER] · Figure 9
> [![Figure 9 of the paper: a vertical flow from Task instruction to Env bootstrap (pwd, files, languages, package managers, memory, drawn in red) to Initial prompt (task plus snapshot) to Agent loop (native tool calling, 30KB output cap) to Multi-perspective completion checklist, which goes back to the loop on fail and to Task complete on pass](/img/papers/meta-harness/p4-figure9.png)](/img/papers/meta-harness/p4-figure9.png)
>
> **What it says:** the harness "inherits Terminus-KIRA's native tool calling, output cap, and completion checklist (green)". The "environment bootstrap (red)" is the part Meta-Harness found; it gathers a snapshot before the loop, "eliminating early exploratory turns".
>
> **What it means:**
>
> Compare this with the [math harness](harness-the-discovered-retriever.md), a branching program that runs once per problem. The agent harness is a loop that may run for dozens of turns, with a check at the end that can send it back. The red box sits before the loop, so it runs once, and it never changes the loop itself.

### The bootstrap in code

The released harness is public: one file, `agent.py`, of 1,321 lines. It needs the Harbor framework and an API key to run, so we cannot run the agent. But the bootstrap is a shell command, and we can run that on a laptop. We copied the command from `agent.py` and changed only the folder name, so we can point it at a test folder.

```python
# The command of AgentHarness._gather_env_snapshot, copied from agent.py. Only the folder name is a parameter.
BOOTSTRAP = (
    "echo '@@PWD@@' && pwd && "
    "echo '@@LS@@' && ls -la {app}/ 2>/dev/null && "
    "echo '@@LANG@@' && "
    "(python3 --version 2>&1 || echo 'python3: not found') && "
    "(gcc --version 2>&1 | head -1 || echo 'gcc: not found') && "
    "(g++ --version 2>&1 | head -1 || echo 'g++: not found') && "
    "(node --version 2>&1 || echo 'node: not found') && "
    "(java -version 2>&1 | head -1 || echo 'java: not found') && "
    "(rustc --version 2>&1 || echo 'rustc: not found') && "
    "(go version 2>&1 || echo 'go: not found') && "
    "echo '@@PKG@@' && "
    "(pip3 --version 2>&1 || echo 'pip3: not found') && "
    "(pip --version 2>&1 || echo 'pip: not found') && "
    "(apt-get --version 2>&1 | head -1 || echo 'apt-get: not found') && "
    "echo '@@MEM@@' && free -h 2>/dev/null | head -2 || true"
)
```

The `@@PWD@@`, `@@LS@@` lines are markers. They split one long output into named sections. Method 1 is the parser of `agent.py`, rewritten in a few lines. A marker line opens a new section, and every other line goes into the open one. Method 2 does the same with one regular expression. The script checks that both give the same sections.

```python
def parse_sections(stdout):
    """Method 1: the parser of agent.py. A line @@NAME@@ starts a new section; other lines go to the open one."""
    sections, key, lines = {}, None, []
    for line in stdout.split('\n'):
        if line.startswith('@@') and line.endswith('@@'):
            if key:
                sections[key] = '\n'.join(lines)
            key, lines = line.strip('@'), []
        else:
            lines.append(line)
    if key:
        sections[key] = '\n'.join(lines)
    return sections


def parse_sections_re(stdout):
    """Method 2: one regular-expression split on the marker lines gives [before, NAME, body, NAME, body, ...]."""
    parts = re.split(r'^@@(\w+)@@$', stdout, flags=re.M)
    return {k: v.strip('\n') for k, v in zip(parts[1::2], parts[2::2])}
```

We run it twice. The first run uses a folder that holds three files, as a task folder would. The second uses a folder that does not exist.

```text
== 1. The environment bootstrap, run on this laptop
sections found: ['PWD', 'LS', 'LANG', 'PKG', 'MEM']
Method 1 and Method 2 give the same sections: True
[Environment Snapshot]
Working directory: /tmp/demo
/app contents (6 lines):
total 24
drwxr-xr-x@ 5 admin  staff  160 18 Oct 10:27 .
drwx------@ 3 admin  staff   96 18 Oct 10:27 ..
-rw-r--r--@ 1 admin  staff    2 18 Oct 10:27 data.csv
-rw-r--r--@ 1 admin  staff    2 18 Oct 10:27 main.py
-rw-r--r--@ 1 admin  staff    2 18 Oct 10:27 README.md
Available languages/tools: Python 3.14.6; Apple clang version 21.0.0 (clang-2100.1.1.101); Apple clang version 21.0.0 (clang-2100.1.1.101); v24.21.0; The operation couldn’t be completed. Unable to locate a Java Runtime.; rustc 1.96.1 (31fca3adb 2026-06-26); /bin/sh: go: command not found; go: not found
Package managers: pip 26.1.2 from /opt/homebrew/lib/python3.14/site-packages/pip (python 3.14); /bin/sh: pip: command not found; pip: not found; /bin/sh: apt-get: command not found
snapshot length: 827 characters

-- the same command when the folder does not exist
sections found: ['PWD', 'LS']
[Environment Snapshot]
Working directory: /tmp/demo
/app contents: (none)
```

The first run is what the model would read before its first turn: where it is, which files are there, and what it can use. The memory line is missing here, because macOS has no `free` command. On this laptop, Python, Node and Rust are present; Go and Java are not. An agent that reads this will not waste a turn trying `go build`.

The second run shows something we did not expect. The parts of the command are joined with `&&`, which means "run the next part only if this one succeeded". When `ls` fails because the folder is missing, every later part is skipped: no languages, no package managers, no memory. The `|| true` at the very end only keeps the whole command from failing. The command assumes that the task files are in `/app`, as in TerminalBench-2, so this does not happen there. But it is a good example of a harness tuned to its benchmark: the same code in another setting would quietly report much less.

### The completion check, replayed

The checklist of Figure 9 has a small state machine. When the agent calls `task_complete` for the first time, the harness does not end the task. It shows a checklist and sets a flag. The checklist asks whether the solution was checked from "all perspectives of a test engineer, a QA engineer, and the user who requested this task". Only a second `task_complete` right after ends the task. Any command in between clears the flag.

Appendix A.2 tells us that in iteration 4, the proposer wanted to delete the two lines that clear the flag. It saw agents that had solved a task but then ran a check command and lost the flag. They saw the checklist again and went round in circles for 30 to 60 steps. We replay both rules on the same sequence of actions:

```python
def replay(actions, reset_on_command=True):
    """actions: 'cmd' (run commands) or 'done' (call task_complete). Returns the log and the step it ended on.
    agent.py: the first 'done' shows a checklist and sets pending; a second 'done' right after ends the task;
    any command in between sets pending back to False (the line that iteration 4 wanted to remove)."""
    pending, log = False, []
    for step, a in enumerate(actions, 1):
        if a == 'done':
            if pending:
                log.append(f'{step}:done -> END')
                return log, step
            pending = True
            log.append(f'{step}:done -> checklist')
        else:
            if reset_on_command:
                pending = False
            log.append(f'{step}:cmd')
    return log, None
```

```text
== 2. The completion check: task_complete must be called twice in a row
agent.py (reset on command): 1:cmd 2:cmd 3:done -> checklist 4:cmd 5:done -> checklist 6:cmd 7:done -> checklist 8:done -> END
   checklists shown: 3, task ends at step 8
iteration 4 idea (no reset): 1:cmd 2:cmd 3:done -> checklist 4:cmd 5:done -> END
   checklists shown: 1, task ends at step 5
```

With the rule of `agent.py`, our agent sees the checklist three times and ends at step 8. It runs a command after the first two checklists, but not after the third. If it ran one after every checklist, it would never end. Without the reset, it ends at step 5, which looks like a clear win for the iteration 4 idea. But the search said otherwise: that candidate scored lower than the baseline.

Our reading is that the reset has a purpose. It makes the agent confirm right after its last change, not after some earlier state. Our replay shows the cost of the rule, and only the benchmark could show its value. The released harness keeps the reset.

[![Terminal output of mh_part4_tb2.py: the snapshot on a laptop and the replay of the completion check](/img/papers/meta-harness/part4_tb2-run.png)](/img/papers/meta-harness/part4_tb2-run.png)

> [!PAPER] · Appendix B.3
> [![The per-task analysis, with gains on 7 of 89 tasks and domain-specific tooling whose availability cannot be assumed in advance highlighted](/img/papers/meta-harness/p4-pertask-1.png)](/img/papers/meta-harness/p4-pertask-1.png)
> [![The end of the per-task analysis on the next page, with those wasted turns can be the difference between pass and fail highlighted](/img/papers/meta-harness/p4-pertask-2.png)](/img/papers/meta-harness/p4-pertask-2.png)
>
> **What it says:** compared with Terminus-KIRA, the harness "gains on 7 of 89 tasks", most on `protein-assembly` and `path-tracing`. These tasks need "domain-specific tooling whose availability cannot be assumed in advance": bioinformatics libraries, rendering tools, chess engines. On tasks with tight turn budgets, "those wasted turns can be the difference between pass and fail".
>
> **What it means:**
>
> The gain is not spread evenly. The harness gains on 7 of the 89 tasks. The paper does not say how many got worse, and it gives no error bars. The net gain of 1.7 points equals about one and a half tasks.
>
> The largest gains are on tasks where the first question is "what is even installed here?". There, a wrong guess sends the agent down a long dead end.
>
> This may also explain why the gain over Terminus-KIRA is larger with Haiku 4.5 than with Opus 4.6. A strong model recovers from a wrong first guess within a turn or two. A weaker model is more likely to keep going down the wrong path until it runs out of turns.

## What we did not run

For TerminalBench-2 we ran no agent at all. Each run needs calls to Opus 4.6 or Haiku 4.5, and each task takes minutes in its own container. What we could do is read the released code and run its two key pieces as plain Python. The snapshot command and the completion rule are copied from the released harness; the model and the sandbox are missing.

> [!TAKEAWAYS] Key takeaways
> - **The score:** 76.4% with Opus 4.6 (Terminus-KIRA: 74.7%) and 37.6% with Haiku 4.5, first among the Haiku 4.5 agents.
> - **There is no held-out set here.** Search and score use the same 89 tasks, so the numbers can be too high.
> - **The winning change is about 80 lines.** One shell command looks at the sandbox before the first turn, and the result goes into the first prompt.
> - **It is purely additive.** It leaves the loop that already solves tasks as it was. The proposer chose it after six regressions.
> - **A harness can be tuned to its benchmark.** The same command reports much less when the folder `/app` is missing.

## Check yourself

<details><summary>Why is an additive change safer than an edit of the loop?</summary>

Passing tasks depend on the loop. An edit can break them. A new block of text in the first prompt leaves the loop as it was. It can still distract the model, so the risk is lower, not zero.

</details>

<details><summary>Our replay ends at step 5 without the reset and at step 8 with it. Why did the released harness keep the reset?</summary>

The candidate without the reset scored lower than the baseline. The replay shows the cost of the rule, not its value. The rule makes the agent confirm right after its last change.

</details>

**Try it yourself.** Change one `&&` after the `ls` part of the command into `;`, and predict what a missing folder would then report. (Answer: the later parts would still run, so the languages and the package managers would be listed.)

Next: [Part 5](part-5-limits-and-what-came-after.md) asks whether such a search overfits.

## The paper and the code

[Paper (arXiv 2603.28052)](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)

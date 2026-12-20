---
title: "Week 1: First Runs, First Failures"
description: "Google's PLE agent-harness hackathon: my first real runs scored about 0.1, why one safety check wiped out most of the score, and what I am building next."
date: 2026-11-18
order: 1
tags: [agents, evals, harness, kaggle]
motif: graph
accent: "#7fb0ff"
---

PLE gives an AI agent 85 real engineering jobs, each a folder of project files with a deliverable at the end: a calculation package, a drawing, a design memo. I do not train a model. I build the **harness**, the program that drives a model through the job: what it reads, which tools it calls, when its work gets checked and when it may stop.

My first real runs scored about **0.1 out of 1**. Google's own sample scores about **0.49**. This part explains the gap.

## The first scores

I started from Google's reference harness, unchanged, on a small paid model (`gpt-5.4-mini`), and ran four of the 29 public dev tasks. Costs are my estimates from list prices.

| Task | Score | Time | Cost |
|---|---|---|---|
| wind-diaphragm-shear | 0.090 | 20 min | $1.86 |
| seismic-diaphragm-shear | 0.198 | 11 min | $1.04 |
| roof-deck-design | 0.100 | 20 min | $1.54 |
| lv-cable-sizing | 0.042 | 44 min | $4.04 |
| **Mean** | **0.108** | | **$8.48** |

## Why they are low

Constraint-graded tasks score each item as:

$$
s = 0.4\,p + 0.6\,G\,O'
$$

**p** is the share of checks passed. **G** is 1 only if every hard safety check passes. **O′** rewards a cheap design. On the wind task the design was cheap, about 95% as good as the best certified design, but it failed a safety check in all seven wind scenarios. So G = 0 and the larger share paid nothing.

<figure class="fig"><svg viewBox="0 0 760 190" role="img" aria-label="Wind task: 0.090 earned, 0.310 lost on failed constraints, 0.600 lost because a hard safety check failed."><text class="t-title" x="20" y="24">Where the wind task's points went (1.0 possible per item)</text><rect class="box-1" x="20.0" y="48" width="64.8" height="46" rx="3"/><rect class="box" x="84.8" y="48" width="223.2" height="46" rx="3"/><rect class="waste" x="308.0" y="48" width="432.0" height="46" rx="3"/><text class="t-note" x="524.0" y="76" text-anchor="middle">0.600 lost: a hard safety check failed, so G = 0</text><text class="t-note" x="196.4" y="76" text-anchor="middle">0.310 lost: failed checks</text><line class="axis" x1="20.0" y1="96" x2="20.0" y2="103"/><text class="t-tick" x="20.0" y="118" text-anchor="start">0.0</text><line class="axis" x1="308.0" y1="96" x2="308.0" y2="103"/><text class="t-tick" x="308.0" y="118" text-anchor="middle">0.4</text><line class="axis" x1="740.0" y1="96" x2="740.0" y2="103"/><text class="t-tick" x="740.0" y="118" text-anchor="end">1.0</text><text class="t-tick" x="20" y="150">Earned 0.090 = 0.4 × 0.226 (share of checks passed). The design was cheap: 95% cost efficiency, but none of it was paid.</text><text class="t-tick" x="20" y="170">The 0.4 share rewards passing checks. The 0.6 share pays for a cheap design only when every hard check passes.</text></svg><figcaption>The scoring rule applied to my first run of the wind task. One failed safety check removed the larger share of the score in all seven wind scenarios.</figcaption></figure>

The agent also quit after 20 minutes of a 6-hour budget, and the same force had different values in different files. Its answers looked complete. The engineering was wrong.

## My first fix did not work

I added a review step: when the model says it is done, send it back with a checklist. On three tasks it changed nothing (0.090 to 0.090, 0.198 to 0.200, 0.100 to 0.079) and cost about 50% more. A model checking its own work, in the same conversation, mostly agrees with itself.

<figure class="fig"><svg viewBox="0 0 760 304" role="img" aria-label="Scores on four dev tasks, before and with the review gate, against the 0.138 qualifying line and Google's 0.491 sample mean."><text class="t-title" x="20" y="24">Score out of 1, four dev tasks on gpt-5.4-mini</text><line class="grid" x1="200.0" y1="42" x2="200.0" y2="234"/><text class="t-tick" x="200.0" y="252" text-anchor="middle">0.0</text><line class="grid" x1="286.7" y1="42" x2="286.7" y2="234"/><text class="t-tick" x="286.7" y="252" text-anchor="middle">0.1</text><line class="grid" x1="373.3" y1="42" x2="373.3" y2="234"/><text class="t-tick" x="373.3" y="252" text-anchor="middle">0.2</text><line class="grid" x1="460.0" y1="42" x2="460.0" y2="234"/><text class="t-tick" x="460.0" y="252" text-anchor="middle">0.3</text><line class="grid" x1="546.7" y1="42" x2="546.7" y2="234"/><text class="t-tick" x="546.7" y="252" text-anchor="middle">0.4</text><line class="grid" x1="633.3" y1="42" x2="633.3" y2="234"/><text class="t-tick" x="633.3" y="252" text-anchor="middle">0.5</text><line class="grid" x1="720.0" y1="42" x2="720.0" y2="234"/><text class="t-tick" x="720.0" y="252" text-anchor="middle">0.6</text><text class="t-tick" x="190" y="68" text-anchor="end">wind-diaphragm-shear</text><g class="mark"><title>baseline: 0.090</title><rect class="s1" x="200" y="54" width="78.0" height="14" rx="2"/></g><text class="t-tick" x="325.6" y="65">0.090</text><g class="mark"><title>with review gate: 0.090</title><rect class="s2" x="200" y="71" width="78.0" height="14" rx="2"/></g><text class="t-tick" x="325.6" y="82">0.090</text><text class="t-tick" x="190" y="114" text-anchor="end">seismic-diaphragm-shear</text><g class="mark"><title>baseline: 0.198</title><rect class="s1" x="200" y="100" width="171.6" height="14" rx="2"/></g><text class="t-tick" x="377.6" y="111">0.198</text><g class="mark"><title>with review gate: 0.200</title><rect class="s2" x="200" y="117" width="173.3" height="14" rx="2"/></g><text class="t-tick" x="379.3" y="128">0.200</text><text class="t-tick" x="190" y="160" text-anchor="end">roof-deck-design</text><g class="mark"><title>baseline: 0.100</title><rect class="s1" x="200" y="146" width="86.7" height="14" rx="2"/></g><text class="t-tick" x="325.6" y="157">0.100</text><g class="mark"><title>with review gate: 0.079</title><rect class="s2" x="200" y="163" width="68.5" height="14" rx="2"/></g><text class="t-tick" x="274.5" y="174">0.079</text><text class="t-tick" x="190" y="206" text-anchor="end">lv-cable-sizing</text><g class="mark"><title>baseline: 0.042</title><rect class="s1" x="200" y="192" width="36.4" height="14" rx="2"/></g><text class="t-tick" x="242.4" y="203">0.042</text><text class="t-tick" x="206" y="221">no result (API credit ran out)</text><line class="long" x1="319.6" y1="40" x2="319.6" y2="234"/><text class="t-note" x="325.6" y="36">qualifying line 0.138</text><line class="long" x1="625.5" y1="40" x2="625.5" y2="234"/><text class="t-note" x="631.5" y="36">Google's sample, 0.491 mean</text><rect class="s1" x="200" y="268" width="14" height="10" rx="2"/><text class="t-tick" x="220" y="278">baseline harness</text><rect class="s2" x="370" y="268" width="14" height="10" rx="2"/><text class="t-tick" x="390" y="278">with the review gate</text></svg><figcaption>Scores on the four dev tasks I ran first. The review gate made no real difference. Both reference lines are means over many tasks, so they are a guide, not a per-task target.</figcaption></figure>

## What I am building next

Reading about 30 other public entries and the best coding agents pointed the same way: check the stopping point with code, not with the model.

1. **File checks.** Refuse to finish while a deliverable is missing, broken, or an unchanged copy of a template.
2. **A constraint ledger.** The agent writes each hard limit with a small script that recomputes it from the files. The harness runs those checks before it accepts "done", and undoes any fix that makes them worse.
3. **A fresh reviewer** that sees only the task and the files, not the worker's reasoning.

To keep costs at zero, I now build on `gpt-oss-20b`, an open model that runs on my laptop. Its larger sibling is one of Google's eight allowed models. Next part: what each of these changes is worth.

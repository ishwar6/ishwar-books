---
title: "Inside a Search Run: Cost, Noise and One Strong Proposer"
description: "Six failed candidates, one good idea and a crash: the log of a TerminalBench-2 search, read with the noise in mind. Also what a run costs, and why everything rests on one strong agent."
part: 5.2
covers: "§3, §5, footnote 1, Appendices A.2 and D"
date: 2026-10-18
tags: [agents, harness-engineering, overfitting, evaluation, self-improvement]
---

An agent changes a program, and the score falls from 64.4% to 58.9%. It changes something else, and the score is 57.8%. What should it do next?

In Meta-Harness an agent, the **proposer**, writes new versions of the code around a model. Appendix A of the paper shows how it thinks at this point. This page reads that log and asks what we may conclude from it. It also asks what such a run costs and how much depends on the agent.

Two numbers help with every score here. The benchmark has 89 tasks, so one task is 1.12 points. And the difference between two single runs near 64% has a [standard error](part-5-limits-and-what-came-after.md#one-task-is-112-points-code) of about 7 points, if the runs are independent.

## What a search costs {§3, §1, Appendix D}

> [!PAPER] · §3
> [![A line of Section 3, with a typical run evaluates roughly 60 harnesses over 20 iterations highlighted](/img/papers/meta-harness/p5-cost-run.png)](/img/papers/meta-harness/p5-cost-run.png)
> [![A line of Section 1, with a single evaluation can produce up to 10,000,000 tokens of diagnostic information highlighted](/img/papers/meta-harness/p5-cost-tokens.png)](/img/papers/meta-harness/p5-cost-tokens.png)
>
> **What it says:** "a typical run evaluates roughly 60 harnesses over 20 iterations". And "a single evaluation can produce up to 10,000,000 tokens of diagnostic information".
>
> **What it means:**
>
> A run has two costs. The first is the **evaluations**: every candidate harness runs the task model on the whole search set. For example, 60 harnesses on 50 to 100 examples are 3,000 to 6,000 harness runs. On TerminalBench-2, each run is a long agent session in a sandbox. The second is the **proposer**. At every iteration, a frontier coding agent reads from a store that grows by up to 10 million tokens per evaluation.
>
> Section 5 says that a run takes "a few hours of wall-clock time". A reader who wants to copy the method must plan for both costs. The proposer reads a lot: [a median of 82 files per iteration](harness-algorithm-1-in-python.md#how-the-proposer-uses-the-filesystem).

> [!PAPER] · Appendix D
> [![The bullet Write a good skill of Appendix D, with iterating on the skill text had a larger effect on search quality than changing iteration count or population size, and a few short evolution runs of 3 to 5 iterations each highlighted](/img/papers/meta-harness/p5-appd-skill.png)](/img/papers/meta-harness/p5-appd-skill.png)
>
> **What it says:** "iterating on the skill text had a larger effect on search quality than changing iteration count or population size". Expect to run "a few short evolution runs (3–5 iterations each)" to debug the skill "before committing to a full run".
>
> **What it means:**
>
> The skill is the instruction file that tells the proposer its job, where files live and what it may not touch. The authors say this file matters more than the size of the search. That is a hidden cost. Before the automatic search starts, a person writes and rewrites the skill, and each rewrite needs a few short runs to test it.
>
> So the human work moves; it does not disappear. Writing harnesses by hand becomes writing a good skill, a hard search set and a clean evaluator. The authors present these tips honestly as "engineering lessons", not as scientific claims.

## One strong proposer {§5, footnote 1}

> [!PAPER] · §5
> [![The last lines of Section 5, with one particularly strong coding-agent proposer and how the effect varies across proposer agents remains for future work highlighted](/img/papers/meta-harness/p5-one-proposer.png)](/img/papers/meta-harness/p5-one-proposer.png)
> [![Footnote 1 on page 4, with only became practical recently and around early 2026 highlighted](/img/papers/meta-harness/p5-footnote.png)](/img/papers/meta-harness/p5-footnote.png)
>
> **What it says:** the experiments show that harness search "can work with one particularly strong coding-agent proposer", which is Anthropic's coding agent with Opus 4.6. How the effect "varies across proposer agents remains for future work". Footnote 1 adds that the workflow "only became practical recently", after coding agents improved "around early 2026".
>
> **What it means:**
>
> Every result in the paper comes from one proposer. So we do not know which part of the gain comes from the loop. Another part may come from that agent's skill with logs and code. A weaker proposer might wander, break the interface, or miss the hidden cause that the log shows.
>
> The footnote looks at the same point from the other side. From earlier exploration, the authors think that the workflow became practical only with better coding agents. So the method may get better as agents improve. But the paper tests no weaker proposer, so we do not know how much strength it needs. [Some later papers](harness-what-came-after.md) work on exactly this point.

## Inside a search run {§Appendix A.2}

Appendix A follows one TerminalBench-2 search with Opus 4.6 for 10 iterations. We read the log with the noise in mind.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="Scores of a search run. Baseline 64.4. Iteration 1: 58.9. Iteration 2: 57.8. Iteration 3: 63.3. Iteration 7: best result, score not given. A grey band shows one standard error, 5.08 points."><path class="sk-f0" d="M78 52.319999999999936L576 52.319999999999936Q580 52.319999999999936 580 56.319999999999936L580 210.88Q580 214.88 576 214.88L78 214.88Q74 214.88 74 210.88L74 56.319999999999936Q74 52.319999999999936 78 52.319999999999936Z"/><path class="sk-l0" d="M77.1 51.8 C178.4 53.9, 277.3 53.8, 575.3 51.8 M77.8 52.3 C251.6 54.8, 426.3 54.8, 576 52 M576 52.3 C577.8 51, 579.7 53.3, 580.5 58 M576.7 52.9 C581.1 51.8, 580.5 53.3, 580.7 58.5 M580 58.2 C581.2 105.8, 581.9 151.9, 579.6 212.9 M579.3 56.4 C577.8 98.3, 579.1 138.6, 580.4 211.8 M580 210.9 C578.6 213.2, 577.7 214.8, 574.7 217.1 M581.3 211.5 C578.9 212.2, 576.2 215.9, 573.7 212.6 M576.1 214.7 C394.6 216.8, 211.8 216.1, 78.9 215.4 M575.6 215.3 C455.5 214.1, 334.6 214.2, 78.4 214.8 M78 214.9 C76.9 216.7, 76 213.1, 72.3 209.5 M79.5 213.2 C75.8 217, 73 214.7, 76.3 212.1 M73.6 212.6 C76 157.8, 75.6 110.1, 74.4 57.6 M73.5 209.8 C72.3 152.9, 72.8 96.8, 74.3 56.9 M74 56.3 C74.7 55.3, 75.9 50.7, 79.3 50.3 M74.8 57.9 C75.5 53, 76.1 53.2, 79.6 54.1 M78 52.3 C78 52.3, 78 52.3, 78 52.3 M78 52.3 C78 52.3, 78 52.3, 78 52.3"/><path class="sk-l1 sk-thick" d="M74.4 134.4 C175 131.6, 277.1 132, 579.8 134.1 M73.9 133.2 C261.9 132.2, 449.1 132.8, 580.2 133.2"/><text class="sk-t sk-c1 sk-b" x="66" y="140.5999999999999" font-size="20" text-anchor="end">64.4</text><circle class="sk-f2" cx="150" cy="221.60000000000002" r="13"/><path class="sk-l2" d="M151.7 208.7 C154.2 209.1, 158 210.7, 160 212.9 C161.9 215, 163.4 218.7, 163.3 221.7 C163.2 224.6, 161 228.3, 159.2 230.5 C157.4 232.7, 155.1 234.2, 152.4 234.8 C149.7 235.3, 145.3 235.3, 143 234 C140.7 232.7, 139.2 229.6, 138.6 226.9 C138 224.1, 138.5 220.3, 139.4 217.5 C140.2 214.7, 141.2 211.4, 143.8 210 C146.4 208.6, 152.8 209.2, 154.9 209.1 C157 209, 156.6 209.1, 156.4 209.4 M153.1 209.5 C155.8 210.1, 158.7 212, 160.3 214 C161.8 216, 162.8 218.9, 162.6 221.6 C162.3 224.3, 160.4 228.3, 158.7 230.3 C156.9 232.2, 154.3 232.7, 152 233.3 C149.7 233.9, 146.9 234.9, 144.9 234 C142.9 233.1, 141.4 230.4, 140.1 227.8 C138.7 225.2, 136.4 221.3, 136.7 218.5 C137.1 215.7, 139.4 212.6, 142.1 210.9 C144.8 209.3, 151.2 208.9, 152.9 208.8 C154.5 208.6, 152.3 210.1, 152 210"/><text class="sk-t sk-b" x="150" y="259.6" font-size="20" text-anchor="middle">58.9</text><text class="sk-t" x="150" y="352" font-size="20" text-anchor="middle">1</text><circle class="sk-f2" cx="246" cy="239.20000000000005" r="13"/><path class="sk-l2" d="M245 226.1 C247.4 225.7, 249.9 227.4, 251.9 229.1 C253.8 230.8, 256.1 233.6, 256.9 236.3 C257.6 239, 257.4 242.9, 256.4 245.3 C255.5 247.7, 253.3 249.6, 250.9 250.7 C248.5 251.8, 244.6 252.9, 242 252.1 C239.4 251.4, 236.7 248.4, 235.4 246.2 C234.1 244, 234 241.9, 234.3 239 C234.7 236.1, 235.6 231.1, 237.6 229 C239.6 226.8, 244.7 226.6, 246.2 226 C247.8 225.3, 246.9 224.7, 246.7 225 M245.9 224.2 C248.2 223.7, 251.8 224.8, 253.6 227 C255.5 229.2, 256.6 234.3, 257.1 237.2 C257.5 240.1, 257.6 241.9, 256.2 244.4 C254.9 247, 251.2 251.5, 249 252.6 C246.8 253.8, 245 252.4, 243 251.4 C241 250.4, 238.5 249, 237 246.7 C235.4 244.4, 233.6 240.2, 233.7 237.5 C233.9 234.7, 236.1 232, 237.9 230 C239.7 228.1, 243 226.5, 244.6 226 C246.1 225.5, 246.9 226.7, 247.3 226.9"/><text class="sk-t sk-b" x="246" y="277.20000000000005" font-size="20" text-anchor="middle">57.8</text><text class="sk-t" x="246" y="352" font-size="20" text-anchor="middle">2</text><circle class="sk-f3" cx="342" cy="151.20000000000005" r="13"/><path class="sk-l3" d="M338.4 139.1 C340.6 137.9, 343.2 137.7, 345.4 138.4 C347.6 139.1, 350.1 140.8, 351.7 143.4 C353.3 146, 355.1 150.9, 355 154 C354.9 157.2, 353.1 160.3, 351.2 162.2 C349.3 164.2, 346.2 166, 343.5 165.9 C340.8 165.7, 337.4 163.3, 335.2 161.5 C333 159.7, 330.8 157.7, 330.3 155.1 C329.8 152.4, 330.3 148.2, 332.2 145.4 C334 142.5, 339.3 139.1, 341.3 138.1 C343.3 137, 344.3 138.6, 344.2 138.9 M338.7 137 C341.2 135.9, 344.1 136.3, 346.7 138 C349.4 139.7, 353.4 144.2, 354.6 147.2 C355.7 150.2, 354.4 153.5, 353.5 156.1 C352.6 158.7, 351.2 161, 349.1 162.7 C347.1 164.3, 343.8 166.6, 341.3 166.1 C338.8 165.6, 335.9 162.3, 334.2 159.8 C332.5 157.3, 331.1 153.6, 331.1 150.9 C331 148.3, 332.6 146, 334 143.9 C335.4 141.7, 338.7 138.9, 339.6 138 C340.4 137.1, 339.4 138.7, 339.3 138.7"/><text class="sk-t sk-b" x="342" y="189.20000000000005" font-size="20" text-anchor="middle">63.3</text><text class="sk-t" x="342" y="352" font-size="20" text-anchor="middle">3</text><circle class="sk-f4" cx="500" cy="92" r="15"/><path class="sk-l4" d="M505.5 79.8 C508.4 80.7, 511.8 82.5, 513.1 85.2 C514.4 87.9, 514 93, 513.2 95.9 C512.5 98.8, 510.8 101, 508.4 102.7 C506 104.5, 502 106.6, 499 106.5 C496.1 106.4, 493.1 104.3, 490.9 102.1 C488.7 100, 486.2 96.6, 485.8 93.4 C485.4 90.2, 486.7 85.5, 488.4 82.9 C490 80.4, 492.4 78.4, 495.7 78 C498.9 77.6, 505.8 80, 508 80.6 C510.1 81.3, 508.9 82, 508.7 81.9 M496.3 78.6 C499.1 77.4, 503 76.4, 505.6 77.6 C508.3 78.8, 510.6 83.3, 512 85.9 C513.5 88.5, 514.8 90.6, 514.3 93.2 C513.8 95.8, 511.2 99.3, 509 101.5 C506.9 103.7, 504.4 106.4, 501.6 106.4 C498.9 106.5, 495.1 104.1, 492.5 101.9 C489.8 99.7, 486.5 95.8, 485.6 93.3 C484.8 90.7, 485.7 89, 487.4 86.5 C489.1 84.1, 494.5 80, 495.9 78.7 C497.4 77.5, 496.1 78.8, 496 79.2"/><text class="sk-t sk-b" x="500" y="98.8" font-size="20" text-anchor="middle">?</text><text class="sk-t" x="464" y="99" font-size="20" text-anchor="end">best result</text><text class="sk-t" x="500" y="352" font-size="20" text-anchor="middle">7</text><text class="sk-t" x="300" y="376" font-size="20" text-anchor="middle">iteration</text><text class="sk-t sk-cq" x="330" y="42.319999999999936" font-size="19.5" text-anchor="middle">band: one standard error, 5.08 points</text></svg><figcaption>The scores that the paper gives for the first candidates, against the baseline of 64.4%. The grey band is one standard error, 5.08 points, for one run on 89 tasks. Iteration 7 is the best result of the run, but the paper does not print its score.</figcaption></figure>

> [!PAPER] · Appendix A.2
> [![The start of Iterations 1 to 2 in Appendix A.2, with both regress sharply from the 64.4% Terminus-KIRA baseline highlighted](/img/papers/meta-harness/p5-a2-start.png)](/img/papers/meta-harness/p5-a2-start.png)
> [![The Iteration 3 paragraph and log box, with Root cause of regressions, the structural bugfixes were confounded with harmful prompt changes, and 63.3%, -1.1pp highlighted](/img/papers/meta-harness/p5-a2-iter3.png)](/img/papers/meta-harness/p5-a2-iter3.png)
>
> **What it says:** the first two candidates "both regress sharply from the 64.4% Terminus-KIRA baseline" (58.9 and 57.8 percent). Both bundled a code fix with a new prompt. At iteration 3 the proposer writes: "The structural bugfixes were confounded with harmful prompt changes." It keeps the fixes, restores the old prompt, and gets 63.3 percent, "-1.1pp".
>
> **What it means:**
>
> The agent sometimes left pieces of terminal commands in the text that the model reads. Iteration 1 removed these pieces and added a stop for endless loops. Iteration 2 also removed the pieces, and it changed how a task is declared finished. Both used the same new prompt, which told the agent to clean up. Both got worse.
>
> The proposer suspected the prompt: it made the agent delete files that the task still needed. So iteration 3 went back to the old prompt. It kept the removal of the pieces and the loop stop. That is how a careful engineer debugs.
>
> Now apply the noise numbers. The 63.3 percent is about one task below the baseline, well inside the error of a difference. So iteration 3 fits the story about the prompt. It cannot show whether the two fixes help or hurt. For a stronger answer we would compare the two harnesses task by task.

> [!DEFINITION] Confound
> A second change that moves together with the change you study, so you cannot tell which one caused the effect. Here the new prompt arrived together with the code fix. The cure is to change one thing at a time.

> [!DEFINITION] Regression
> In software, a change that makes something that used to work stop working. In this log, a candidate "regresses" when its pass rate falls below the baseline.

> [!PAPER] · Appendix A.2
> [![The Iteration 7 paragraph and log box, with purely additive, without risking regression on already-passing tasks, and this candidate is the best result so far highlighted](/img/papers/meta-harness/p5-a2-iter7.png)](/img/papers/meta-harness/p5-a2-iter7.png)
>
> **What it says:** after six regressions, the proposer stops editing the control loop and tries a change that is "purely additive". It runs one shell command before the first model call and adds an environment snapshot to the prompt, "without risking regression on already-passing tasks". "This candidate is the best result so far."
>
> **What it means:**
>
> The proposer drew a good rule for any engineer. When edits to a working system keep breaking it, add information instead of changing behaviour. Telling the agent which tools are installed leaves the loop as it was. It can save the turns that the agent would spend finding out.
>
> This is also the change that became the released harness (Figure 9, see [the TerminalBench-2 page](harness-terminalbench-2.md)). Note what the log does not give: the exact score of iteration 7 inside the search. The final 76.4 percent comes from the evaluation in Table 7, on the same 89 tasks.

> [!PAPER] · Appendix A.2
> [![The Iteration 10 paragraph and log box, with worth +18pp and crashed before evaluation highlighted](/img/papers/meta-harness/p5-a2-iter10.png)](/img/papers/meta-harness/p5-a2-iter10.png)
>
> **What it says:** at iteration 10 the proposer quotes a separate, earlier search run: "don't cleanup service artifacts" was "worth +18pp". Iteration 9 tried the same idea "but crashed before evaluation".
>
> **What it means:**
>
> Two facts hide here. First, the filesystem can hold more than one run, and the proposer uses lessons from an earlier run. That is useful. But it also means a run's history is wider than its 10 iterations, and so is the chance to fit the same 89 tasks.
>
> Second, candidates crash. Algorithm 1 checks each new harness with an interface test, but a harness can pass that test and still fail later. Iteration 9 gave no score. The log does not say whether it passed the check, how much work was lost, or how often this happened.

## Co-evolving the harness and the weights {§5}

> [!PAPER] · §5
> [![Lines of Section 5, with stronger general-purpose agents can outperform hand-engineered and co-evolve the harness and the model weights highlighted](/img/papers/meta-harness/p5-coevolve.png)](/img/papers/meta-harness/p5-coevolve.png)
>
> **What it says:** "once a search space becomes accessible, stronger general-purpose agents can outperform hand-engineered solutions". A next step is "to co-evolve the harness and the model weights, letting the strategy shape what the model learns and vice versa".
>
> **What it means:**
>
> The first sentence cites "The Bitter Lesson": in machine learning, general methods that use more computation tend to beat methods built on human knowledge. The authors place harness design in that story. A hand-written harness encodes what one engineer knows; a search with a strong agent can explore far more designs.
>
> The second sentence points ahead. A harness changes the traces the model produces, and traces can become training data. So a better harness could teach the next model, and a better model could need a different harness. [Harness-Zero](harness-what-came-after.md#harness-zero-september-2026) takes the first of these two steps.

> [!TAKEAWAYS] Key takeaways
> - **A run has two costs:** about 60 harness evaluations, and a proposer that reads a store of up to 10 million tokens per evaluation.
> - **The human work moves.** People write the skill, the hard search set and the evaluator.
> - **The proposer found a confound.** Two failed candidates shared a new prompt, so it tested two code fixes with the old prompt.
> - **The log cannot prove the story.** A change of 1.1 points is one task, far inside the noise.
> - **All results use one strong proposer.** The paper leaves other proposers for future work.

## Check yourself

<details><summary>What was the confound in iterations 1 and 2?</summary>

Each candidate changed the code and the prompt at once, and the new prompt was the same. So the falling scores could come from the prompt and not from the code.

</details>

<details><summary>Iteration 3 scores 63.3%, against a baseline of 64.4%. What does it show, and what not?</summary>

It fits the idea that the new prompt did the damage. It cannot show whether the two fixes help or hurt, because 1.1 points is one task.

</details>

**Try it yourself.** You may run each candidate 4 times on all 89 tasks. What is the standard error of the average near 64%, if all runs are independent? (Answer: $$5.08 / \sqrt{4} = 2.54$$ points. This treats every run as a new, independent task.)

Next: [what five later papers changed](harness-what-came-after.md).


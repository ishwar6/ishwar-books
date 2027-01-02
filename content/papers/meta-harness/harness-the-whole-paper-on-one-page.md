---
title: "The Whole Paper on One Page: an Agent That Writes the Code Around a Model"
label: Summary
order: -1
description: "Meta-Harness in one sitting: what a harness is, how a coding agent searches for a better one, what the three tests show, and where the results are weak. With small examples and no knowledge needed."
covers: "The whole paper, §1 to §5 and the main appendices"
date: 2027-01-02
tags: [meta-harness, harness-engineering, agents, llm, optimization, summary]
---

You give the same question to the same language model twice. The first time it fails. The second time, a small program first looks up five similar solved cases and puts them in front of the question. Now it is right. The model did not change. The program around it did.

That program is called a **harness**. This page tells the story of a paper that lets an agent write it: "Meta-Harness: End-to-End Optimization of Model Harnesses" by Lee and others (2026).

## The paper in five points

1. The code around a language model, its harness, has a large effect on what the model can do.
2. People write this code by hand, and earlier automatic methods see too little of what went wrong.
3. Meta-Harness gives a coding agent a folder with the code, the scores and the full records of all earlier harnesses. A coding agent is a model that can read and write files.
4. The agent reads what it wants and writes a new harness; a fixed program tests it and adds the result to the folder.
5. The harnesses it found had the best average on text classification and on olympiad mathematics. On terminal tasks they came first with one model and second with another.

## The problem: the same model, very different scores

> [!DEFINITION] Language model, prompt and token
> A **language model** reads text and writes the next words. The text that it reads is the **prompt**. It is counted in **tokens**, short pieces of text that are often a word or a part of a word. The model knows only what it learned in training and what stands in the prompt.

A harness decides what goes into the prompt, what is kept for later, and how the answer is read. The paper defines it as "a stateful program that wraps a language model and determines what context the model sees at each step". **Stateful** means that it remembers things between calls.

How much can it change? We tried it with a small open model. It has 1.5 billion **parameters**, or weights: the numbers that a model learns in training. The model had to choose one of 22 diseases for each of 60 descriptions of symptoms.

| Our harness | Right answers of 60 | Accuracy |
|---|---|---|
| asks the bare question | 0 | 0% |
| also shows the list of diseases and asks for exactly one | 26 | 43.3% |
| also accepts a name inside a longer answer | 31 | 51.7% |
| also shows 5 similar solved cases | 46 | 76.7% |

The 0% has a simple reason. This harness accepts only the exact name of a disease, and the model answered in free text. The model was frozen in all four: its weights never changed. (One of the 60 cases had an exact copy among the solved cases; without it the last row is 45 of 59. [How we measured this](harness-same-model-different-score.md).)

The paper opens with a similar case from another study. One model solved 12% of 50 tasks inside one coding agent and 2% inside another. That is a factor of six, but it is also only 6 tasks against 1.

<figure class="fig"><svg viewBox="0 0 720 300" role="img" aria-label="A cycle of five boxes. Store, retrieve and present are code that builds the prompt. The prompt goes into box 4, the model with frozen weights. Its text goes to the read step, which turns it into an answer, and the answer can be stored for later cases."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="10.0" y="10.0" width="700.0" height="280.0" rx="14"/><text class="t-title" x="30.0" y="38.0" text-anchor="start">The harness: the code around the model</text><rect class="box-1" x="40.0" y="62.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="130.0" y="86.0" text-anchor="middle">1. Store</text><text class="t-tick" x="130.0" y="106.0" text-anchor="middle">keep past cases</text><rect class="box-1" x="270.0" y="62.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="360.0" y="86.0" text-anchor="middle">2. Retrieve</text><text class="t-tick" x="360.0" y="106.0" text-anchor="middle">find related ones</text><rect class="box-1" x="500.0" y="62.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="590.0" y="86.0" text-anchor="middle">3. Present</text><text class="t-tick" x="590.0" y="106.0" text-anchor="middle">build the prompt</text><rect class="box-on" x="500.0" y="178.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="590.0" y="202.0" text-anchor="middle">4. The model</text><text class="t-tick" x="590.0" y="222.0" text-anchor="middle">frozen weights</text><rect class="box-1" x="270.0" y="178.0" width="180.0" height="58.0" rx="8"/><text class="t-tick t-strong" x="360.0" y="202.0" text-anchor="middle">5. Read</text><text class="t-tick" x="360.0" y="222.0" text-anchor="middle">text to an answer</text><line class="edge" x1="220.0" y1="91.0" x2="266.0" y2="91.0" marker-end="url(#ah)"/><line class="edge" x1="450.0" y1="91.0" x2="496.0" y2="91.0" marker-end="url(#ah)"/><line class="path" x1="590.0" y1="120.0" x2="590.0" y2="174.0" marker-end="url(#ah-on)"/><line class="path" x1="500.0" y1="207.0" x2="454.0" y2="207.0" marker-end="url(#ah-on)"/><line class="edge" x1="270.0" y1="207.0" x2="132.0" y2="207.0" marker-end="url(#ah)"/><line class="edge" x1="130.0" y1="207.0" x2="130.0" y2="124.0" marker-end="url(#ah)"/><text class="t-tick" x="40.0" y="268.0" text-anchor="start">Only box 4 is the model. Boxes 1, 2, 3 and 5 are code: change them, and the score changes.</text></svg><figcaption>A harness as five steps. Four of them are code that you can change. Only step 4 is the model, and the paper keeps it frozen.</figcaption></figure>

So good harnesses are worth a lot. But finding one is slow work. A person reads failures, guesses the cause, changes the code and runs it again. Can a machine do that?

## Idea 1: write the goal as one average

**The problem.** A harness can be lucky on one task. We need one number that says which harness is better.

**The idea.** Run each harness on many tasks and take the average reward. The paper writes it like this:

$$
H^{*} = \arg\max_{H} \; \mathbb{E}_{x \sim \mathcal{X},\; \tau \sim p_M(H, x)} \; r(\tau, x)
$$

Read it from the right.

- $$r(\tau, x)$$ is the **reward**: for example 1 for a right answer and 0 for a wrong one.
- $$\tau$$ is everything that happened in one run, and $$x$$ is the task.
- $$\mathcal{X}$$ is the collection of tasks. $$p_M(H, x)$$ stands for all runs that the model $$M$$ can produce inside $$H$$, because it may answer differently each time.
- $$\mathbb{E}$$ means the average over tasks and over runs. The sign $$\sim$$ means "drawn from".
- $$\arg\max_H$$ means "the harness $$H$$ with the largest average". That best harness is $$H^{*}$$.
- The model $$M$$ is not under the $$\arg\max$$, because it may not change.

**A tiny example.** Two kinds of task come equally often. Harness A is right in 90% and 50% of them: $$0.5 \times 0.9 + 0.5 \times 0.5 = 0.70$$. Harness B is right in 70% and 80%: $$0.5 \times 0.7 + 0.5 \times 0.8 = 0.75$$. B wins, although A is the star on the first kind.

**What it changes.** The search has a clear target, and the model stays out of it.

Often there are two goals, such as a high accuracy and a short prompt. A harness goes out if another one is at least as good on both goals and better on one. So 33% with 3,000 tokens loses to 35% with 2,000. What is left is called the **Pareto frontier**. More is in [The Goal as One Formula](part-2-the-method.md).

## Idea 2: keep the full record, not a grade

**The problem.** Earlier optimizers also let a language model improve a prompt or a program. But they often show it very little: one score, the last try, or a short summary. The paper says that they "compress feedback too aggressively".

Why is that bad for a harness? Suppose that a harness stores a wrong label at case 12. Nothing happens. At case 80 it looks that case up, shows it to the model, and the answer is wrong. The score falls, but it cannot say why. Only the full record links case 80 to case 12.

> [!DEFINITION] Execution trace
> The full record of one run: every prompt, every answer, every tool call and every change of the memory.

**The idea.** Keep everything. Each harness that was tried gets a folder with its code, its scores and its traces.

**How much is that?** One test of a harness can write up to 10,000,000 tokens. The largest earlier method in the paper's Table 1 writes about 26,000. The ratio is

$$
\frac{10{,}000{,}000}{26{,}000} \approx 385
$$

In our own small run, the traces of one harness were 1,173 times longer than its score. They also held the repair: 5 answers were right, but the code rejected them because of a short form in brackets.

**What it changes.** The cause of a failure can be found, because nothing was thrown away. But ten million tokens are far more than the agent of the paper can read in one prompt. That leads to the next idea. ([Why the Optimizer Needs the Whole Record](harness-feedback-as-files.md))

## Idea 3: let an agent search the folder

**The problem.** The record is far larger than what a model can read at once.

**The idea.** Do not paste it into a prompt. Give the job to a **coding agent**: a language model in a loop that can list files, search them, read them and write code. The paper calls it the **proposer**. It uses ordinary tools such as `grep`, which finds lines with a pattern, and `cat`, which prints a file.

The loop around it, Algorithm 1 in the paper, is short:

1. Test a few known harnesses and store them.
2. The proposer reads what it wants in the folder.
3. It writes new harnesses, each one a Python file.
4. A quick check throws out files that do not run.
5. The others are tested on the **search set**, the tasks that guide the search.
6. Code, scores and traces go into a new folder. Go back to step 2, until the planned number of rounds is over.
7. Return the best harnesses. If there are separate test tasks, score them there, once.

<figure class="fig sketch"><svg viewBox="0 0 600 560" role="img" aria-label="The whole system. A folder holds code, scores and traces of every earlier harness. A coding agent reads it and writes a new harness. A quick check drops broken files. The harness wraps a frozen model and runs on the search tasks. All logs go back to the folder. The test tasks are used once at the end."><path class="sk-f3" d="M28 20L236 20Q248 20 248 32L248 184Q248 196 236 196L28 196Q16 196 16 184L16 32Q16 20 28 20Z"/><path class="sk-l3" d="M26.1 18.8 C71.3 21.6, 111.3 21.3, 234.5 18.8 M27.5 19.9 C99.8 22.1, 174 22.1, 235.9 19.3 M236 20 C243.1 18.6, 247.7 23.7, 248.5 33.7 M236.7 20.6 C246.4 19.5, 248.5 23.7, 248.7 34.2 M248 33.9 C249.2 80.7, 249.8 126, 247.6 186 M247.3 32.1 C245.9 73.3, 247.1 112.9, 248.4 184.9 M248 184 C246.6 191.7, 243.1 195.9, 234.7 198.2 M249.3 184.6 C246.9 190.7, 241.5 197, 233.7 193.7 M236.1 195.6 C161 198.1, 82.8 196.6, 29.9 197.1 M235.1 196.9 C186 195.2, 134.9 195.6, 28.9 195.8 M28 196 C21.6 197.8, 18 191.5, 14.3 182.6 M29.5 194.3 C20.5 198.1, 15 193.1, 18.3 185.2 M15.6 185.7 C18 131.8, 17.6 85, 16.4 33.3 M15.5 182.9 C14.4 127, 14.9 71.8, 16.3 32.6 M16 32 C16.7 25.7, 20.5 18.4, 29.3 18 M16.8 33.6 C17.5 23.3, 20.8 20.8, 29.6 21.7 M28 20 C28 20, 28 20, 28 20 M28 20 C28 20, 28 20, 28 20"/><text class="sk-t sk-b" x="132" y="50" font-size="23" text-anchor="middle">the folder</text><path class="sk-f0" d="M41 64L223 64Q228 64 228 69L228 95Q228 100 223 100L41 100Q36 100 36 95L36 69Q36 64 41 64Z"/><path class="sk-l0" d="M41.9 65.9 C76.8 61.7, 115.5 62.7, 222.6 65.3 M40.8 63 C109.1 62.4, 175.6 64, 223.4 62.9 M223 64 C228.1 62.1, 228 64.3, 228.9 67.5 M222.8 64.4 C225.1 65.2, 226.8 66.4, 229.1 70.4 M228.3 67.1 C226.5 75.8, 227.8 81.9, 226 97 M228.3 69.3 C228.1 75.1, 227.4 79.5, 227 94.9 M228 95 C228.7 96.4, 224.9 102.1, 221.8 99.7 M229.1 93.5 C229.3 98.6, 226 100.1, 222.9 102 M221.6 100.4 C152.5 99.2, 80.7 101, 43.2 101.7 M223.6 101 C173.3 100.3, 121.3 99.8, 41 99.9 M41 100 C39.8 99.9, 38 96.2, 37.5 93.1 M39.3 98.4 C38.6 101.3, 35.9 99.2, 34.6 93.8 M34.6 93.5 C36.1 88.2, 36.8 79.1, 36.8 70.8 M36.2 94.5 C36 87.3, 35.3 80.6, 35.9 68.2 M36 69 C37.1 63.5, 39.2 63.1, 39.6 63.9 M37.2 69.9 C37.4 63.8, 36.8 62.4, 41 63.5 M41 64 C41 64, 41 64, 41 64 M41 64 C41 64, 41 64, 41 64"/><text class="sk-t" x="132" y="88.8" font-size="20" text-anchor="middle">code</text><path class="sk-f0" d="M41 106L223 106Q228 106 228 111L228 137Q228 142 223 142L41 142Q36 142 36 137L36 111Q36 106 41 106Z"/><path class="sk-l0" d="M40.7 106.7 C78.6 104.7, 112.7 106.9, 223.9 105.5 M41.2 106.4 C112.3 105.5, 184.6 106.5, 223.9 106.9 M223 106 C226.4 108, 228.3 109.7, 229.3 110.7 M222 106.1 C226.6 103.9, 230.1 109.4, 229.6 111.7 M228.6 109.7 C228.8 119.8, 226.5 131, 228.8 139 M227 111.5 C228.4 121, 227.9 131.4, 227.9 135.9 M228 137 C226.3 141.2, 224.5 141.8, 221.9 143.6 M229 137.8 C226.6 142.2, 228.2 141.2, 225.1 143.3 M224.5 143.3 C183.8 142.9, 145.6 143.9, 43.2 139.8 M223 143 C167.2 141.1, 110.4 141.9, 40.1 142.1 M41 142 C35.9 140, 38 141, 36.4 139 M40.4 140.4 C39 142.5, 36.8 141, 36.1 138.5 M37.9 136.7 C34 129.4, 36 124.9, 37.2 108.9 M36.9 137.2 C36.5 126.8, 36.8 116.8, 35.5 111.1 M36 111 C37.5 106.1, 35.9 105.8, 41.4 107.8 M37.7 111.2 C37.2 109.7, 40.1 107.1, 39.4 108.2 M41 106 C41 106, 41 106, 41 106 M41 106 C41 106, 41 106, 41 106"/><text class="sk-t" x="132" y="130.8" font-size="20" text-anchor="middle">scores</text><path class="sk-f0" d="M41 148L223 148Q228 148 228 153L228 179Q228 184 223 184L41 184Q36 184 36 179L36 153Q36 148 41 148Z"/><path class="sk-l0" d="M39.4 147.6 C76.1 152.1, 114.3 151.1, 220.9 150.1 M41.6 147.6 C79.2 148.7, 118.6 149, 222.1 148.6 M223 148 C224.8 149.5, 228.6 150.8, 229.7 153.8 M221.1 147.9 C228 147.6, 228.4 147.4, 230 152.9 M228.9 152.2 C226.1 158.7, 228.8 169.7, 227.1 181 M228 153.6 C227.2 161.7, 229.1 170.6, 228.7 179.2 M228 179 C228.3 181.5, 228.4 186, 222 183 M228.9 177.7 C228.9 180.8, 225.3 182.2, 222.2 184.7 M222.9 186.1 C178.7 181.9, 137.8 182, 43.2 182.3 M222.3 185 C161.1 184.1, 97.3 184, 41.3 184.2 M41 184 C36.5 184.4, 37.9 181.3, 35.2 180.5 M41.6 182.5 C39.5 183.7, 37.8 182.8, 37.5 178.2 M36.9 179.8 C37 175, 35.8 166.4, 37.6 151.4 M35.4 179.8 C37.1 171.5, 36.2 163.3, 35 154 M36 153 C38 148.6, 36.9 148.5, 43.2 147.3 M38.1 152.5 C37.1 150.5, 38.5 146.7, 42.9 147.9 M41 148 C41 148, 41 148, 41 148 M41 148 C41 148, 41 148, 41 148"/><text class="sk-t" x="132" y="172.8" font-size="20" text-anchor="middle">full traces</text><path class="sk-f4" d="M364 20L572 20Q584 20 584 32L584 184Q584 196 572 196L364 196Q352 196 352 184L352 32Q352 20 364 20Z"/><path class="sk-l4" d="M365.4 18.6 C406.1 20.2, 449 20.4, 571.3 20.3 M364.8 20.9 C413.7 19.1, 462.6 18.8, 571.6 20.3 M572 20 C581.1 21, 584.8 24.1, 586 34 M573.7 19.7 C578 21.3, 582.6 22.7, 586.5 31.1 M585.2 31.8 C583.1 67.6, 582.1 102.7, 585.9 185.9 M585 32.8 C585.6 74.5, 585.4 117.2, 583.3 183.2 M584 184 C581.9 194, 581.7 195.8, 571.2 196.9 M584.7 185 C582.3 192.1, 581.1 198.4, 573.4 196 M570.5 194.8 C516.1 199.9, 465.3 199.2, 365.9 195 M572.8 196.8 C492 197, 413.4 196.2, 363.4 196.3 M364 196 C355.4 194.5, 353.9 193.7, 350 184.9 M365.7 194.6 C358.2 194.9, 349.7 192.3, 349.8 185.8 M351.9 186 C351.3 126.2, 351.3 69.3, 354 30.9 M352.2 183.2 C352.5 152.8, 352.7 120, 352.8 31.7 M352 32 C350 23.5, 356.2 21.2, 363.5 21.2 M350.1 30.8 C352.9 23.6, 355.1 21.3, 364.3 17.7 M364 20 C364 20, 364 20, 364 20 M364 20 C364 20, 364 20, 364 20"/><text class="sk-t sk-b" x="468" y="76.4" font-size="20" text-anchor="middle">the agent</text><text class="sk-t" x="468" y="102" font-size="20" text-anchor="middle">(proposer)</text><text class="sk-t" x="468" y="127.6" font-size="20" text-anchor="middle">reads what it wants,</text><text class="sk-t" x="468" y="153.2" font-size="20" text-anchor="middle">writes new code</text><path class="sk-l4 sk-thick" d="M252.3 85.7 C268.8 84.7, 288.8 86.1, 346.5 82.6 M251.1 84.2 C276.4 84.6, 300.2 83.7, 346 84"/><path class="sk-l4" d="M345.7 84.2 C343.7 85, 341.8 87.3, 335.5 91.1 M345.8 83.8 C342.7 86.1, 339.4 87.4, 335 90.6"/><path class="sk-l4" d="M345.2 83.8 C344.4 82, 340.9 82, 334.4 77.1 M346 84.3 C342.3 82.1, 339.4 80.1, 335.2 77.1"/><text class="sk-t sk-c4 sk-b" x="299" y="70" font-size="20" text-anchor="middle">reads</text><path class="sk-l4 sk-thick" d="M468.9 198.3 C466.8 211.6, 467.3 217.9, 468.1 252.1 M468.3 200 C469 216.2, 467.6 231.7, 467.2 249.2"/><path class="sk-l4" d="M467.9 250.6 C467 248, 465.7 244.9, 461.8 239 M468.2 249.7 C465.8 246.2, 463.6 242.7, 461.2 238.5"/><path class="sk-l4" d="M467.4 250.2 C468.8 247.7, 470.1 245, 474.1 238.3 M468.4 250.2 C470.2 245.9, 472.6 242, 474.8 239.2"/><path class="sk-f2" d="M364 254L572 254Q584 254 584 266L584 298Q584 310 572 310L364 310Q352 310 352 298L352 266Q352 254 364 254Z"/><path class="sk-l2" d="M365.4 253.4 C405.9 251.4, 447.2 251.3, 571.7 255 M363.3 253.8 C444.8 251.8, 524.4 251.5, 572.5 254.5 M572 254 C578 255.8, 582.4 260, 584.3 267.5 M572.2 252.1 C577.9 252.3, 585.7 258.9, 584.6 264.8 M582.9 265.5 C583.1 277.5, 582.8 287.1, 583.3 299.8 M583.2 265.8 C584 276.6, 582.9 289, 584.8 297 M584 298 C582.7 305.4, 578.5 311.9, 572 310.9 M583.8 297.5 C583.7 307.3, 581.2 310.9, 573.6 310.2 M572.6 310.3 C526.2 311.7, 480.4 313.3, 365.9 308.1 M572.9 310.8 C526.2 311.7, 479.7 311.2, 363.3 309.1 M364 310 C354.7 308.1, 353.7 305, 350.5 299.7 M365 309.1 C356.2 308.5, 351.2 304.9, 349.6 298.5 M353.7 299.5 C350.5 288.3, 350.1 278.4, 352.2 264 M352.7 297.2 C351.5 286.9, 352.1 272.6, 352 265.1 M352 266 C352.9 257, 354.6 255.8, 362.6 255.4 M353.1 264.2 C351.9 259.5, 358.4 253.6, 363.3 255.9 M364 254 C364 254, 364 254, 364 254 M364 254 C364 254, 364 254, 364 254"/><text class="sk-t sk-b" x="468" y="288.8" font-size="20" text-anchor="middle">quick check</text><path class="sk-l2 sk-thick" d="M468.3 312.1 C470.2 320.3, 469.6 329.8, 469 355.4 M467.6 312.9 C468.2 322, 467.4 332, 469.1 356.3"/><path class="sk-l2" d="M467.7 356.5 C466.5 354.2, 464.8 351.3, 460.6 345.6 M468 356.1 C466.4 353.2, 465.2 350.9, 461.1 344.9"/><path class="sk-l2" d="M467.2 356.1 C469.8 353.9, 470.7 351.4, 474.4 345 M468.1 355.8 C469.4 352.9, 471.3 350.2, 474.6 344.8"/><path class="sk-f1" d="M312 360L572 360Q584 360 584 372L584 460Q584 472 572 472L312 472Q300 472 300 460L300 372Q300 360 312 360Z"/><path class="sk-l1" d="M312.8 359.3 C363.1 361.1, 417.5 361.4, 572.5 358.8 M312.6 360.7 C382.7 359.4, 453.1 359, 572.2 359.6 M572 360 C580 359.8, 583.5 362, 585.9 373.9 M573.2 361.5 C578.6 360.1, 583.8 364, 586.4 372.7 M584.2 373.9 C582.4 394.3, 585 417.8, 585.6 461.7 M585 372.5 C585.7 402.6, 585.4 434.7, 583.8 459.5 M584 460 C581.9 469.8, 581.1 473.8, 572.5 471.6 M583.2 459.8 C583 465.7, 579.8 474.2, 572.2 474.4 M571.1 471.5 C487.4 475.6, 406.6 474.3, 313.7 471.9 M572.6 472.6 C477.5 470.3, 384.5 470.6, 311.8 471.6 M312 472 C304.9 471.1, 301.6 469.3, 298.2 459.7 M313.3 471.4 C305.9 472.4, 297.9 466, 298.2 461.2 M302.1 461.9 C299.4 430.3, 299.3 395.8, 301.7 372 M299.2 459.5 C299.9 440.9, 300.1 422, 300.5 372.4 M300 372 C298.1 365.2, 302.3 360.2, 313.2 360.2 M298.4 371.7 C299.4 365.8, 304.7 360.1, 310 357.9 M312 360 C312 360, 312 360, 312 360 M312 360 C312 360, 312 360, 312 360"/><text class="sk-t sk-b" x="442" y="388" font-size="20" text-anchor="middle">the new harness</text><path class="sk-f0" d="M364 402L520 402Q532 402 532 414L532 444Q532 456 520 456L364 456Q352 456 352 444L352 414Q352 402 364 402Z"/><path class="sk-l0" d="M363.7 400 C395.9 399.3, 425.5 400.9, 521.9 403.1 M363 402.1 C409.5 402.9, 454.8 401.7, 520.7 401.2 M520 402 C526.3 401.3, 531.7 407.4, 529.9 412.6 M520.3 403.3 C528 403.8, 530.1 407, 529.8 414 M532.5 412 C533.2 424.1, 532.1 438.4, 532 445.7 M531.8 414.7 C531.3 422.4, 531.1 432, 532.6 444.7 M532 444 C532 452.1, 528.7 455.6, 520.7 457.5 M531.1 446.1 C533.4 451.3, 529.9 457.3, 522.4 457.8 M521.8 456.3 C468.1 456.5, 414.4 454, 366.1 456.3 M520.2 456.8 C457.8 453.8, 396.5 455.4, 365 455.7 M364 456 C357.4 457.6, 353.6 451.6, 353.4 443.2 M362 455.4 C358.3 455.6, 350.8 449.8, 351.6 442.8 M353.1 442.6 C350.6 434.4, 351.7 425.5, 354.1 414.5 M351.9 444.2 C352.1 434.7, 351.2 424.8, 352.1 413.1 M352 414 C350.5 407.8, 355.3 402.9, 362.6 404.1 M350.9 413 C351.2 406.6, 355 399.7, 365.5 402.6 M364 402 C364 402, 364 402, 364 402 M364 402 C364 402, 364 402, 364 402"/><text class="sk-t" x="442" y="435.8" font-size="20" text-anchor="middle">frozen model</text><path class="sk-f2" d="M28 372L180 372Q192 372 192 384L192 448Q192 460 180 460L28 460Q16 460 16 448L16 384Q16 372 28 372Z"/><path class="sk-l2" d="M26.4 373.2 C56.6 374.4, 89.4 372.8, 178.8 371.4 M27.4 371.3 C75 373.9, 122 374.2, 179 371 M180 372 C189 370.8, 192 376.4, 190.2 383.8 M179.5 373.1 C189.4 370.5, 193.4 378.1, 190.3 383.2 M192.8 382.6 C191.1 405.8, 190.6 425.9, 190.4 449.6 M192.8 384.9 C192.5 399.8, 192.5 416.9, 191.2 447.7 M192 448 C194 454.5, 188.2 461.8, 180.8 459 M191 448 C190.7 456.9, 187 460.3, 179.6 461.1 M180.2 461.2 C125 457.8, 70.6 458.8, 30.1 460.8 M179.5 460.8 C144.7 458.8, 109.4 459.6, 28 459.8 M28 460 C22 459.7, 17.5 454, 16.2 446.7 M27.2 459.5 C17.7 458.8, 15.7 453.6, 17 449.5 M16.1 447.8 C17.1 428.1, 15.1 410.1, 14.1 385 M16.6 448.8 C15.5 433.7, 15.6 417.7, 15.6 383.9 M16 384 C15 373.9, 20.3 373.7, 28.3 371.6 M15.3 382.3 C15.1 375.4, 22.4 372.4, 27.9 370.4 M28 372 C28 372, 28 372, 28 372 M28 372 C28 372, 28 372, 28 372"/><text class="sk-t sk-b" x="104" y="410" font-size="20" text-anchor="middle">search tasks</text><text class="sk-t" x="104" y="435.6" font-size="20" text-anchor="middle">give the score</text><path class="sk-l2 sk-thick" d="M197.6 416.1 C215.6 418.4, 237.4 418, 294.2 418 M195.8 416.7 C229.8 415.4, 261.6 415.1, 293.4 416.9"/><path class="sk-l2" d="M294.1 415.6 C292.4 417.5, 289.3 419.1, 283.4 422.8 M294.1 416 C290.2 418.5, 285.7 420.5, 282.8 422.9"/><path class="sk-l2" d="M293.7 415.2 C291.5 414.4, 289.9 413.8, 282.3 408.7 M294.2 415.7 C289.8 413.4, 285.7 411.2, 283 409.4"/><path class="sk-l3 sk-thick" d="M104.6 367.1 C101.5 355.9, 83.7 327.8, 84.5 300.5 C85.2 273.2, 105 219.3, 109.3 203.2 M103.8 368.6 C100.7 357.1, 82.7 326.6, 84 299.1 C85.2 271.6, 106.7 219.6, 111.2 203.8"/><path class="sk-l3" d="M110.3 204 C110.3 207.1, 111.5 209.7, 114.5 216.1 M109.7 203.9 C111.1 206.5, 111.9 209, 113.8 216.3"/><path class="sk-l3" d="M109.9 203.6 C108.4 206.2, 106.9 207, 100.3 214.1 M109.8 204.4 C107.9 206, 105.5 208.6, 100.9 213.2"/><text class="sk-t sk-c3" x="196" y="284" font-size="20" text-anchor="middle">store</text><text class="sk-t sk-c3" x="196" y="309.6" font-size="20" text-anchor="middle">everything</text><path class="sk-f0" d="M28 492L572 492Q584 492 584 504L584 536Q584 548 572 548L28 548Q16 548 16 536L16 504Q16 492 28 492Z"/><path class="sk-l0 sk-dash" d="M27.4 492.8 C136 491.2, 245.2 490.5, 571.7 492.1 M28 492.1 C170.3 493.4, 313.3 493.6, 572 491.7 M572 492 C578 491.6, 585.9 493.9, 584.9 503.3 M570 491.5 C581.3 492.5, 583.4 495.2, 585.4 502.9 M582.5 502.3 C585.5 512.5, 585.7 517.9, 584.2 537.5 M582.9 503.9 C584.9 515.1, 584 524.7, 584.7 535.5 M584 536 C582.4 544.4, 581.5 547.5, 573.7 547 M582 534.5 C584.1 546.1, 579.1 546.8, 571.8 549.3 M571.3 547.4 C391.7 549.5, 211.1 550.9, 28.8 548 M571.9 548.3 C423.2 547.8, 275.3 548.3, 28 548.3 M28 548 C21.4 547.3, 17.4 543.7, 16.8 535.5 M26.5 548 C20.7 546.4, 17.2 545.3, 16.8 536.2 M17.8 535.3 C16.4 527.8, 13.9 520.2, 16.7 504.1 M15 536.8 C16.8 528.4, 15.2 522.2, 17 503.4 M16 504 C17.9 497.8, 18.7 489.8, 27.4 491.8 M13.9 506.1 C14.1 497.3, 20.7 490.7, 26.9 489.6 M28 492 C28 492, 28 492, 28 492 M28 492 C28 492, 28 492, 28 492"/><text class="sk-t" x="300" y="526.8" font-size="20" text-anchor="middle">text and math: new test tasks, used once at the end</text></svg><figcaption>The whole system. The proposer reads the folder and writes a harness. The harness wraps the frozen model and is tested on the search tasks. Everything goes back into the folder. In the text and math experiments, the test tasks stay outside until the end.</figcaption></figure>

The loop itself makes no clever choice. It has no rule for which harness to change next. In the terminal experiment, the agent read a median of 82 files in each round: 41% code and 40% traces. A typical search tests about 60 harnesses in 20 rounds.

**What it changes.** The agent can compare many old tries, form a theory and test it. In one search, two tries both got worse: 58.9% and 57.8%, against a start of 64.4%. Each had changed the code, and both had the same new prompt. The agent suspected the prompt and tested two of the repairs without it. The score was almost back, at 63.3%.

More is in [the running loop in Python](harness-algorithm-1-in-python.md) and in [the log of that search](harness-inside-a-search-run.md).

## Idea 4: search in code, not only in words

**The problem.** A prompt can ask the model to think again. But it cannot open a store of old cases and search it a second time, with the first guess in hand. That needs code.

**The idea.** Let the agent change the whole program: what to store, what to look up, how often to call the model. Three harnesses that the search found show what this gives.

**Draft Verification** sorts texts into classes. It looks up 5 similar solved cases and asks for a first guess. Then it searches again: 5 cases that have the guessed label and 5 close cases that have another one. The model may keep or change its guess. The second search depends on the first answer, so this is a new program, not a new prompt.

It had the shortest prompts of the eight best trade-offs, with 40.1%. That is slightly below ACE, a strong hand-made harness, at 40.9%.

**Label-Primed Query** was the most accurate one, with 48.6%. It makes one long call. The model sees all labels, one close example for each label, and pairs of similar texts with different labels.

**The math retriever** looks up solved problems before the model tries a new one. A few keywords send each problem to one of four recipes: combinatorics, geometry, number theory or the rest. All recipes use **BM25**, a formula that scores a text by the words it shares with the question. Its heart is the weight of a word:

$$
\text{idf}(q) = \ln \frac{N - n(q) + 0.5}{n(q) + 0.5}
$$

$$N$$ is the number of texts, $$n(q)$$ is how many contain the word $$q$$, and $$\ln$$ is the natural logarithm. The two 0.5s avoid a zero. In 5 texts, a word that occurs in one of them gets $$\ln(4.5 / 1.5) = 1.10$$. A word in two of them gets $$\ln(3.5 / 2.5) = 0.34$$. So the rare word has about three times the weight. The full score also depends on how often the word occurs and how long the text is.

**What it changes.** A search over programs finds strategies with several steps. And a person can read the result, line by line. ([Two Harnesses That the Search Found](harness-two-found-harnesses.md), [BM25](harness-bm25.md), [the math retriever](harness-the-discovered-retriever.md))

## How the ideas fit together

Each idea needs the next one. The average reward says which harness is better. The traces suggest why one failed, and the agent can test its guess. The traces are too large for a prompt, so an agent must search them. And because the agent can write code, it may repair any part of the program that the traces point at.

The model that does the tasks stays frozen all the time. Only the code around it gets better.

The third experiment shows all of this at work. An agent gets 89 hard tasks in a computer terminal. The search started from two strong hand-written harnesses. Six tries to change one of them failed. Then the proposer changed its plan: leave the loop alone and only add information.

One command looks around before the first step. It lists the folder, the programming languages and the memory of the computer. The agent no longer spends its first turns on this. The change has about 80 lines, and it became the best harness. ([TerminalBench-2](harness-terminalbench-2.md))

## The results in one table

All numbers here are from the paper. A **point** is the difference between two percentages. On 200 problems, one point is two problems, so the small gains on mathematics are only a few problems per model. Goose is an agent written by people; it had the best earlier score with Haiku 4.5.

| Test | Compared with | Harness found | Gain |
|---|---|---|---|
| Text classification, average of 3 datasets | 40.9% (ACE) | 48.6% | +7.7 |
| The same harness on 9 new datasets | 70.2% (ACE) | 73.1% | +2.9 |
| 200 olympiad-level problems, average of 5 models | 34.1% (no look-up) | 38.8% | +4.7 |
| The same problems | 37.5% (plain BM25) | 38.8% | +1.3 |
| The same problems | 38.1% (search by meaning, 5 examples) | 38.8% | +0.7 |
| Terminal tasks with the model Opus 4.6 | 74.7% (Terminus-KIRA, its starting point) | 76.4% | +1.7 |
| Terminal tasks with the model Haiku 4.5 | 35.5% (Goose) | 37.6% | +2.1 |

<figure class="fig"><svg viewBox="0 0 520 356" role="img" aria-label="Pairs of bars. Text classification: ACE 40.9, found 48.6 percent. Olympiad math: no look-up 34.1, found 38.8 percent. Terminal, Opus 4.6: Terminus-KIRA 74.7, found 76.4 percent. Terminal, Haiku 4.5: Goose 35.5, found 37.6 percent."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="16.0" y="32.0" text-anchor="start">Text classification</text><text class="t-note" x="122.0" y="56.0" text-anchor="end">ACE</text><path class="s1" d="M130,42H248.7Q252.7,42 252.7,46V56Q252.7,60 248.7,60H130Z"/><text class="t-note" x="258.7" y="56.0" text-anchor="start">40.9%</text><text class="t-note" x="122.0" y="80.0" text-anchor="end">found</text><path class="s3" d="M130,66H271.79999999999995Q275.79999999999995,66 275.79999999999995,70V80Q275.79999999999995,84 271.79999999999995,84H130Z"/><text class="t-note" x="281.8" y="80.0" text-anchor="start">48.6%  (+7.7)</text><text class="t-title" x="16.0" y="116.0" text-anchor="start">Olympiad math</text><text class="t-note" x="122.0" y="140.0" text-anchor="end">no look-up</text><path class="s1" d="M130,126H228.3Q232.3,126 232.3,130V140Q232.3,144 228.3,144H130Z"/><text class="t-note" x="238.3" y="140.0" text-anchor="start">34.1%</text><text class="t-note" x="122.0" y="164.0" text-anchor="end">found</text><path class="s3" d="M130,150H242.39999999999998Q246.39999999999998,150 246.39999999999998,154V164Q246.39999999999998,168 242.39999999999998,168H130Z"/><text class="t-note" x="252.4" y="164.0" text-anchor="start">38.8%  (+4.7)</text><text class="t-title" x="16.0" y="200.0" text-anchor="start">Terminal, Opus 4.6</text><text class="t-note" x="122.0" y="224.0" text-anchor="end">Terminus-KIRA</text><path class="s1" d="M130,210H350.1Q354.1,210 354.1,214V224Q354.1,228 350.1,228H130Z"/><text class="t-note" x="360.1" y="224.0" text-anchor="start">74.7%</text><text class="t-note" x="122.0" y="248.0" text-anchor="end">found</text><path class="s3" d="M130,234H355.20000000000005Q359.20000000000005,234 359.20000000000005,238V248Q359.20000000000005,252 355.20000000000005,252H130Z"/><text class="t-note" x="365.2" y="248.0" text-anchor="start">76.4%  (+1.7)</text><text class="t-title" x="16.0" y="284.0" text-anchor="start">Terminal, Haiku 4.5</text><text class="t-note" x="122.0" y="308.0" text-anchor="end">Goose</text><path class="s1" d="M130,294H232.5Q236.5,294 236.5,298V308Q236.5,312 232.5,312H130Z"/><text class="t-note" x="242.5" y="308.0" text-anchor="start">35.5%</text><text class="t-note" x="122.0" y="332.0" text-anchor="end">found</text><path class="s3" d="M130,318H238.8Q242.8,318 242.8,322V332Q242.8,336 238.8,336H130Z"/><text class="t-note" x="248.8" y="332.0" text-anchor="start">37.6%  (+2.1)</text></svg><figcaption>The main results of the paper as pairs of bars. Blue is the rival named beside the bar, green is the harness that the search found. The gain is largest on text classification and small on the terminal tasks.</figcaption></figure>

**ACE** is a strong harness made by people; it collects written lessons as it sees examples. The found harness is more accurate and also shorter: 11.4 thousand extra tokens against 50.8 thousand.

**Is it really the traces?** The paper took them away to find out. With scores and code only, the best harness reached 41.3% on the search tasks. With summaries added, it was 38.7%. With full traces it was 56.7%, and even the middle one of all tries had 50.0%.

This is the strongest evidence for the main idea. ([Against Other Optimizers](harness-against-other-optimizers.md))

**How to read the table with care.**

- On text and math, the final tasks were new. On the terminal tasks they were not: the search and the final score used the same 89 tasks. With Opus 4.6 it is second: ForgeCode has 81.8%, a score that the authors could not reproduce.
- On 89 tasks, one task is $$100 / 89 = 1.12$$ points. So gains of 1.7 and 2.1 points are as large as one or two tasks.
- The found harness does not win everywhere. On nine new datasets it is first on six, and one of these is a tie.

## The limits

**The best of many tries looks too good.** Imagine 40 harnesses that are all equally good: each is right in 40% of all cases. Test each on 100 examples and keep the best score. If they make their mistakes independently, the best score is 50.7% on average. So 10.7 points are luck.

Real harnesses often fail on the same questions, and then the luck is smaller. A new set of tasks removes it.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_mh_luck"></div><figcaption>All candidates are equally good: 40%, the amber level. Their scores on 100 questions still differ by luck. Go from 1 to 40 candidates and watch the highest tower. It looks 10.7 points too good.</figcaption></figure>

We saw the same in [our own small search](harness-the-scripted-search.md). The winner had 58% on the search tasks and 50% on new ones. Three others had 56% on the search tasks, and 55%, 55% and 53% on new ones.

**Everything rests on one strong agent.** The proposer was always the same coding agent with the model Opus 4.6. The paper says that other proposers are future work. When we put a 1.5B model in its place, half of its ten proposals crashed or were copies. That does not test the paper's claim; it shows how much the loop needs a good proposer. ([A Small Model Writes the Harness](harness-a-small-model-as-proposer.md))

**A search is heavy.** Each of about 60 harnesses must run on the whole search set. The paper says that a run takes a few hours. People still write the instructions for the agent and choose the search tasks.

**Later work is more careful.** One study tested another harness search on 34 terminal tasks that the search had not seen. The average was 63.2% before and after. **Self-Harness** throws an edit away if either of two groups of tasks gets worse. **Harness-Zero** trains the gains into the model, so the special harness is no longer needed. ([What Came After](harness-what-came-after.md))

This page leaves out the full list of baselines, the details of the datasets, and the code of our experiments.

> [!TAKEAWAYS] Seven points to remember
> - **A harness** is the code that decides what a model sees and how its answer is used.
> - **With a frozen model,** our four harnesses went from 0% to 76.7% on the same 60 cases.
> - **Meta-Harness** is a loop: read the folder, write a harness, check it, test it, store everything.
> - **Full traces matter most.** Without them the best result on the search tasks falls from 56.7% to 41.3%.
> - **An agent searches the record,** because one test can write up to 10,000,000 tokens.
> - **The gains:** +7.7 points on text, +4.7 on math, +1.7 and +2.1 on terminal tasks.
> - **Trust scores on new tasks.** The best of many tries on old tasks looks too good on average.

## Check yourself

<details><summary>A friend says: "They trained a better model." What do you answer?</summary>

No. The weights of the model never changed. The search changed only the code around it: what is stored, looked up and shown.

</details>

<details><summary>Why can a single score not repair a harness that stored a wrong label?</summary>

The mistake happens at one case and the failure at a much later one. The score only falls. The trace holds both moments.

</details>

<details><summary>Why does the paper use an agent as the proposer, and not one call to a model?</summary>

The record can be far larger than a prompt. An agent can search it in steps and decide after each step what to read next.

</details>

<details><summary>Which of the three tests gives the weakest evidence, and why?</summary>

The terminal tasks. The search and the final score used the same 89 tasks, and the gains are as large as one or two tasks.

</details>

<details><summary>In 5 texts, a word occurs in one. Another occurs in two. Which one counts more in BM25, and by how much?</summary>

The first: its weight is 1.10 against 0.34, about three times as much. A rare word says more about a text.

</details>

## Where to go next

- To see a harness in code, start with [What a Harness Is](background-what-a-harness-is.md).
- To read the paper line by line, start with [Part 1](part-1-the-big-idea.md).
- To build the loop yourself, go to [Part 6](part-6-build-it-from-scratch.md).

## The paper and the code

[Paper (arXiv 2603.28052)](https://arxiv.org/abs/2603.28052) · [Project page](https://yoonholee.com/meta-harness/) · [Our scripts](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/meta-harness)

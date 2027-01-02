---
title: "Part 1: On the Board, and a Circuit of My Own"
description: "Google's quantum circuit contest: what it asks, how I got a first score of 33.64, and how my own circuit went from 1,008,852 to 161,558 in two days."
date: 2026-12-20
order: 1
tags: [quantum-computing, circuits, kaggle]
motif: grid
accent: "#5cc4cf"
---

A quantum computer is expensive in two ways. It needs qubits, and each one is hard to build. It also needs certain gates that take far longer to run than the rest. Google Quantum AI turned that into a contest: here are three quantum programs, now write versions that need less of both.

I joined on 19 December 2026. This part covers what the contest asks, my first score, and two days of work on a circuit of my own.

> [!TIP] The whole story in one minute
> I checked the best public circuits on my own machine, submitted them, and scored **33.64372**. Then I wrote my own program for one of the three tasks. Its circuit passes Google's checker, and its cost fell from 1,008,852 to 161,558. The best public circuit costs 60,076, so mine is still 2.7 times too expensive. Three other ideas failed, and I list them too.

## What the contest asks

There are three tasks. Each one comes with a reference circuit from Google and a checker.

| Task | What the circuit does |
|---|---|
| `invsqrt` | Marks each number x with a phase that depends on 1/√x |
| `dqi` | Corrects up to 35 errors in a Reed-Solomon code word |
| `dfthcsos` | Loads the data for an energy calculation of the molecule FeMoCo |

> [!DEFINITION] Qubit
> The unit of memory in a quantum computer. A circuit that holds 36 qubits at its busiest moment needs a machine with at least 36 of them, so fewer is cheaper.

> [!DEFINITION] Toffoli gate
> A gate that flips one qubit only when two other qubits are both 1. On an error-corrected quantum computer it is the slow, expensive gate. Most other gates in these circuits are counted as free.

The checker first tests that a circuit is correct. One wrong answer on any test input means no score. After that it measures the cost. For `invsqrt` the cost is the number of qubits times the number of Toffoli gates, where a fine rotation counts as several Toffolis.

## How the score works

The score says how many times cheaper your three circuits are than Google's, on average.

$$
S = \left( \frac{C_1^{\text{ref}}}{C_1} \cdot \frac{C_2^{\text{ref}}}{C_2} \cdot \frac{C_3^{\text{ref}}}{C_3} \right)^{1/3}
$$

Read it from the inside. Each fraction is one task: the cost of Google's reference circuit, divided by the cost of yours. A fraction of 10 means your circuit is ten times cheaper. The three fractions are multiplied, and the cube root turns the product back into a typical single value. This kind of average is called a geometric mean.

A small example: if your circuits are 2, 4 and 8 times cheaper, the product is 64 and the cube root is 4. One strong task cannot carry two weak ones, because the tasks multiply.

Two facts follow. Google's own circuits score exactly 1. And a 3% cut in the cost of one task lifts the score by about 1%.

## Step one: get on the board

Many teams share their circuits in public. Before trusting any of them, I ran Google's checker on my own machine. All three passed.

| Task | Google's reference cost | Best public circuit | Times cheaper |
|---|---|---|---|
| `invsqrt` | 2,076,774 | 60,076 | 34.6 |
| `dqi` | 24,439,463,583,673 | 304,972,132,672 | 80.1 |
| `dfthcsos` | 3,355,599,588 | 244,110,083 | 13.7 |

Put those three ratios into the formula and you get 33.64. The leaderboard agreed: **33.64372**. The leading team was at 36.65 when I joined, about 9% higher.

That score is not mine in any real sense. The rules say the same thing in a sharper way. A public gate file is fine for a rank. A cash prize needs the program that writes the circuit, released under an open licence. So the real work is to write that program.

## The task I picked: a phase from an inverse square root

The input is a number x between 1 and 3,133,452, held in 22 qubits. The circuit must turn the state by an angle of 1/√x of a full turn:

$$
|x\rangle \;\rightarrow\; e^{2\pi i/\sqrt{x}}\,|x\rangle
$$

The symbol on the left is the state that holds x. The arrow is the circuit. On the right, the same state comes back, multiplied by a phase. A phase is a turn, like the hand of a clock: for x = 4 the hand moves half a turn, and for x = 100 it moves a tenth.

The angle must be right to within 2⁻²⁴/√x of a turn. That is about seven correct decimal digits, for every one of the 3,133,452 inputs. The checker tests each input 64 times, which makes 200,540,928 shots.

The circuit must also clean up. At the end, x is unchanged and every helper qubit is back at zero.

## How such a circuit works

A quantum circuit cannot look up a square root. It has to compute one with additions, and every addition costs Toffoli gates. The best public circuit does it in seven stages, and mine follows the same plan.

<figure class="fig"><svg viewBox="0 0 760 146" role="img" aria-label="Seven stages: normalise, square root, a first division, a second division, a short series, a third division by a short number, and 33 rotations. Then all stages run in reverse."><text class="t-title" x="20" y="24">The seven stages of the circuit, left to right</text><rect class="box" x="20" y="44" width="96" height="62" rx="5"/><text class="t-note" x="68.0" y="70" text-anchor="middle">Normalise</text><text class="t-tick" x="68.0" y="90" text-anchor="middle">fix the range</text><rect class="box" x="125" y="44" width="96" height="62" rx="5"/><text class="t-note" x="173.0" y="70" text-anchor="middle">Square root</text><text class="t-tick" x="173.0" y="90" text-anchor="middle">r and rest m</text><rect class="box-1" x="230" y="44" width="96" height="62" rx="5"/><text class="t-note" x="278.0" y="70" text-anchor="middle">Divide</text><text class="t-tick" x="278.0" y="90" text-anchor="middle">a = m / 2r</text><rect class="box-1" x="335" y="44" width="96" height="62" rx="5"/><text class="t-note" x="383.0" y="70" text-anchor="middle">Divide</text><text class="t-tick" x="383.0" y="90" text-anchor="middle">u = rest / d</text><rect class="box" x="440" y="44" width="96" height="62" rx="5"/><text class="t-note" x="488.0" y="70" text-anchor="middle">Series</text><text class="t-tick" x="488.0" y="90" text-anchor="middle">1 - u + u² - u³</text><rect class="box-1" x="545" y="44" width="96" height="62" rx="5"/><text class="t-note" x="593.0" y="70" text-anchor="middle">Divide</text><text class="t-tick" x="593.0" y="90" text-anchor="middle">by short d</text><rect class="box" x="650" y="44" width="96" height="62" rx="5"/><text class="t-note" x="698.0" y="70" text-anchor="middle">Rotate</text><text class="t-tick" x="698.0" y="90" text-anchor="middle">33 turns</text><text class="t-tick" x="20" y="132">After the rotations, every stage runs again in reverse. That returns x and every helper wire to its starting value.</text></svg><figcaption>The circuit never computes 1/√x in one step. It takes an integer square root, then repairs it with three divisions and a short series. The three divisions are highlighted.</figcaption></figure>

The first stage shifts x so that its top bits are never empty, and remembers the shift. The second stage finds the whole part of the square root, called r, and the leftover m. The exact root is a little larger than r, so three divisions and a short series repair the answer. The last stage reads the answer bit by bit. Each bit that is 1 turns the phase by a fixed small angle.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_wr_phase"></div><figcaption>The last stage as a clock hand. Each bit that is 1 turns the hand, and each next bit is worth half as much. Try x = 4, x = 9 and x = 100.</figcaption></figure>

Then everything runs backwards. That is how the helper qubits return to zero.

## A circuit of my own

I wrote the program from nothing: a wire allocator, an adder, a divider, a squarer, and a simulator that runs all 3,133,452 inputs at once. Every version below passed that simulator first, and then Google's checker.

<figure class="fig"><svg viewBox="0 0 760 320" role="img" aria-label="Circuit cost: Google reference 2,076,774; Own generator v0 1,008,852; Own generator v1 466,083; Own generator v2 412,492; Own generator v3 292,061; Own generator v4 189,846; Own generator v5 170,609; Own generator v6 161,558; Best public circuit 60,076"><text class="t-title" x="20" y="24">Cost of the inverse square root circuit (lower is better)</text><text class="t-tick" x="180" y="59" text-anchor="end">Google reference</text><rect class="waste" x="190" y="44" width="380.0" height="20" rx="3"/><text class="t-note" x="578.0" y="59">2,076,774  (260 qubits)</text><text class="t-tick" x="180" y="89" text-anchor="end">Own generator v0</text><rect class="box-1" x="190" y="74" width="184.6" height="20" rx="3"/><text class="t-note" x="382.6" y="89">1,008,852  (148 qubits)</text><text class="t-tick" x="180" y="119" text-anchor="end">Own generator v1</text><rect class="box-1" x="190" y="104" width="85.3" height="20" rx="3"/><text class="t-note" x="283.3" y="119">466,083  (121 qubits)</text><text class="t-tick" x="180" y="149" text-anchor="end">Own generator v2</text><rect class="box-1" x="190" y="134" width="75.5" height="20" rx="3"/><text class="t-note" x="273.5" y="149">412,492  (110 qubits)</text><text class="t-tick" x="180" y="179" text-anchor="end">Own generator v3</text><rect class="box-1" x="190" y="164" width="53.4" height="20" rx="3"/><text class="t-note" x="251.4" y="179">292,061  (98 qubits)</text><text class="t-tick" x="180" y="209" text-anchor="end">Own generator v4</text><rect class="box-1" x="190" y="194" width="34.7" height="20" rx="3"/><text class="t-note" x="232.7" y="209">189,846  (72 qubits)</text><text class="t-tick" x="180" y="239" text-anchor="end">Own generator v5</text><rect class="box-1" x="190" y="224" width="31.2" height="20" rx="3"/><text class="t-note" x="229.2" y="239">170,609  (65 qubits)</text><text class="t-tick" x="180" y="269" text-anchor="end">Own generator v6</text><rect class="box-1" x="190" y="254" width="29.6" height="20" rx="3"/><text class="t-note" x="227.6" y="269">161,558  (64 qubits)</text><text class="t-tick" x="180" y="299" text-anchor="end">Best public circuit</text><rect class="box-2" x="190" y="284" width="11.0" height="20" rx="3"/><text class="t-note" x="209.0" y="299">60,076  (36 qubits)</text></svg><figcaption>Each bar is the cost that the organisers' checker printed for one circuit, after it tested all 200,540,928 shots. My generator went from 1,008,852 to 161,558 in two days. The best public circuit is at 60,076.</figcaption></figure>

The first version was wasteful by design. It kept every temporary value and used the plainest adder. It still cost half of Google's reference. Six rounds of cuts followed.

| Version | What changed | Qubits | Toffolis | Cost |
|---|---|---|---|---|
| v0 | First circuit that passes | 148 | 6,562 | 1,008,852 |
| v1 | Adders that measure their carries away; no leftover from the root correction | 121 | 3,614 | 466,083 |
| v2 | Last rows of each division use only the top bits of the divisor | 110 | 3,512 | 412,492 |
| v3 | Series terms are added and then removed again; the root correction moves inside the first division | 98 | 2,744 | 292,061 |
| v4 | No padding for the final shift; a wider divisor that makes the series tiny | 72 | 2,402 | 189,846 |
| v5 | Division leftovers returned to zero; constant bits need no qubit | 65 | 2,390 | 170,609 |
| v6 | Rotation angles fitted to the real values; cheaper shift | 64 | 2,272 | 161,558 |

Two of these cuts are worth a closer look.

**Measured carries.** An adder needs carry bits, and the usual way to remove a carry costs a second Toffoli. There is a cheaper way: measure the carry qubit, and repair the phase with a free gate if the result is 1. That one change took the count from 6,562 to 3,494 Toffolis.

**Leftovers that are not really leftovers.** A division leaves a remainder, and a remainder looks like garbage that must be kept until the end. But below the lowest bit of the number being divided, the remainder is fixed by the quotient digits. Adding the same pieces back, low bits only, returns those qubits to zero. That freed five qubits for 68 Toffolis.

Here is the checker's own output for the current version.

![Terminal output of Google's checker for my circuit: status PASS, score 161558.43, 2272 Toffolis, 33 rotations, 64 qubits, 200,540,928 verified shots, worst error 0.992 of the tolerance](/img/quantum-circuits/verify_own_v6-run.png)

The last line that matters is `worst_error_over_tolerance: 0.992`. The circuit passes, with less than 1% to spare. That is on purpose. Every bit of extra accuracy costs qubits and gates, so a good circuit is exactly as accurate as it must be.

## Three ideas that failed

I also tested ideas for the other two tasks, and one more for this one. None of them paid.

| Idea | Hoped for | What I measured |
|---|---|---|
| Chemistry: a smaller data table | 8 to 17% lower cost | The table's error was 35 to 41, against a limit of 20 |
| Decoder: cheaper field multiplications | 4% or more | The circuit already uses the smallest number of multiplications |
| Decoder: one shared denominator | About 5% | The saving is cancelled by the 24 extra qubits it needs |

> [!WARNING] A fitting run that stops early proves less than it seems
> The chemistry fits ran for 28 minutes each and had not finished. Their errors are upper limits. They are still two to three times too high, so I dropped the idea, but it is not a proof.

The chemistry test taught me one useful fact. The public table reaches an error of 13.9 before its numbers are rounded to 7 bits, and 20.0 after. So the real target for any new table is about 13 to 14, not 20.

## Where the gap is

My circuit costs 161,558 and the best public one costs 60,076. I counted the Toffoli gates of the forward half, stage by stage, in both. The stage borders in the public file are my own reading of it.

| Stage | Mine | Best public |
|---|---|---|
| Normalise | 84 | 46 |
| Square root | 119 | 82 |
| First division, with the root correction | 253 | 100 |
| Second division | 190 | 125 |
| Series | 146 | 70 |
| Third division | 233 | 182 |
| Rotations and routing | 97 | 124 |

The other half of the gap is qubits: 64 against 36. About 12 of mine are carry bits at the busiest moment, and about 10 are leftovers. The rest comes from one cause. The public design runs every stage a few bits narrower than mine, and it passes at 0.9988 of the tolerance.

> [!NOTE] What I do not understand yet
> The public circuit's first division gets by with about 12 bits where mine needs 17. Its normaliser moves 22 wires with about 28 Toffolis where mine needs 58. I have read both sections and cannot yet say how they work.

## What comes next

Tuning numbers is nearly finished. Of the last 64 settings I tried, 3 passed. The next gains have to come from structure: the two sections above that I cannot yet explain, and the carry bits at the peak.

The leaders are 9% ahead of every public circuit, and nobody has said how. My honest view is that a rank near the public best is realistic and a prize is not, unless one of these stages gives way.

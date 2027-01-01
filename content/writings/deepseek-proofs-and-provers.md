---
title: "DeepSeek's Provers: Lean, a Checker as the Reward, and Math-V2"
description: "How DeepSeek trains models to write proofs: Lean 4 as the judge, Prover-V2's plan with holes, Math-V2's verifier and the GRM reward model."
date: 2026-11-10
tags: [deepseek, llm, code, math, theorem-proving, vision, ocr]
series: "DeepSeek, From the Ground Up"
series_part: 28
motif: blocks
accent: "#c98500"
---

## Proofs: a checker as the reward

[The page before this one](deepseek-8-the-specialised-models.md) showed how DeepSeek scored code with tests and maths answers with a comparison. Those scores trained models through GRPO, a reinforcement learning method that compares a group of answers to one question. This page is about a harder thing to score: a whole proof.

One number first. DeepSeek-Prover-V2 proves 88.9% of the problems in a standard competition benchmark, with up to 8,192 tries at each one. A program checks every line.

A final answer in maths is short, and a program can compare it with the right one. A proof is a chain of steps, and every step must be right. DeepSeek tried three judges. The Prover line uses a program, Lean 4. DeepSeekMath-V2 uses a trained model for proofs in words. GRM is a trained judge for tasks with no fixed answer at all.

### What a formal proof is

A textbook proof is written for people and skips "obvious" steps. A **formal proof** is written for a program: every step must follow by an exact rule, and the program checks each one.

> [!DEFINITION] Lean 4 and Mathlib
> **Lean 4** is a programming language and **proof assistant**: you state a theorem in its language, write a proof, and Lean checks it. **Mathlib** is Lean's large shared library of definitions and already-proved facts.

> [!DEFINITION] Tactic and sorry
> A **tactic** is a proof command, such as "expand this algebra" or "this follows by linear arithmetic". **sorry** is a placeholder that says "trust me, I will prove this later". Lean accepts a file with `sorry` but prints a warning that the proof is unfinished.

Here is a tiny theorem in Lean 4 with Mathlib: for any real numbers $$a$$ and $$b$$, $$a^2 + b^2 \ge 0$$. We did not run it here (no Lean install), but `sq_nonneg` and `linarith` are standard Mathlib names.

```lean
theorem sum_sq_nonneg (a b : ℝ) : 0 ≤ a ^ 2 + b ^ 2 := by
  have h1 : 0 ≤ a ^ 2 := sq_nonneg a     -- a square is never negative
  have h2 : 0 ≤ b ^ 2 := sq_nonneg b
  linarith                                -- adding two non-negative facts finishes it
```

A sketch of the same proof, with holes, looks like this. Lean compiles it with no error, only a warning for the holes:

```lean
theorem sum_sq_nonneg (a b : ℝ) : 0 ≤ a ^ 2 + b ^ 2 := by
  have h1 : 0 ≤ a ^ 2 := by sorry
  have h2 : 0 ≤ b ^ 2 := by sorry
  linarith
```

That second shape, a plan with holes, is exactly how Prover-V2 works. Hold on to it.

### Why a checker makes a strong reward

A tactic is only a helper that builds the proof. What Lean trusts is a small core program, the **kernel**, which checks the finished proof object.

But "Lean gave no error" does not yet mean "proved". Behind `sorry` is an axiom called `sorryAx`, a statement that Lean takes as true without proof, and it can prove anything. So the program around Lean must make a second check: no `sorry` anywhere, and no axiom that nobody agreed to.

The released Prover-V1.5 code keeps two separate flags for this. `pass` means Lean reported no error. `complete` means `pass`, and also no `sorry` left. Only a complete proof counts. The code looks for `sorry` in Lean's messages. It does not list the axioms, so a stricter check would also run Lean's `#print axioms`.

With that second check, the reward is hard to argue with: the proof is complete, or it is not. To see this in miniature, our script plays Lean's role for one inequality, $$(a+b)^2 \ge 4ab$$. A proof is a list of steps. Each step names a rule, and SymPy does the algebra (`code/deepseek/part8_proof_checker.py`).

```python
def check(step, prev):
    rule, expr = step
    if rule == 'sorry':
        return 'HOLE', 'left as sorry: accepted for now, proof not finished'
    if rule == 'rewrite':                       # the new expression must equal the previous one
        ok = sp.simplify(prev - expr) == 0
        ...
```

```text
--- a correct proof ---
goal: -4*a*b + (a + b)**2 >= 0
step 1: rewrite   a**2 - 2*a*b + b**2      OK    equal after expanding
step 2: rewrite   (a - b)**2               OK    equal after expanding
step 3: sq_nonneg (a - b)**2               OK    a square is never negative
reward: 1

--- a proof with one wrong step ---
goal: -4*a*b + (a + b)**2 >= 0
step 1: rewrite   a**2 - 4*a*b + b**2      FAIL  not equal: difference is 2*a*b
reward: 0

--- a sketch with a hole (sorry) ---
goal: -4*a*b + (a + b)**2 >= 0
step 1: sorry     a**2 - 2*a*b + b**2      HOLE  left as sorry: accepted for now, proof not finished
step 2: rewrite   (a - b)**2               OK    equal after expanding
step 3: sq_nonneg (a - b)**2               OK    a square is never negative
reward: 0
```

The wrong step is caught at once, with the exact difference ($$2ab$$). The sketch with a hole gets reward 0 even though the rest is fine. There is no partial credit to game.

> [!DEFINITION] miniF2F
> A benchmark of 244 test problems (and 244 validation problems) from maths competitions such as AMC, AIME and IMO, stated formally. A problem counts as solved only if the proof assistant accepts the proof.

Put a prover model in front of this checker and you get a training loop. The model writes a group of proofs for one theorem. Lean checks each one. A complete proof gets reward 1, any other gets 0, and GRPO pushes the model toward the complete proofs.

DeepSeek-Prover-V1.5 trained this way in August 2024. It proved 51.6% of miniF2F-test with 128 tries at each problem, and 60.2% with 102,400 tries. A later section has the details.

<figure class="fig sketch"><svg viewBox="0 0 600 420" role="img" aria-label="A loop. The prover writes a group of proofs. Lean checks each proof. The reward is 1 for a complete proof, else 0. A GRPO update pushes the prover toward the complete proofs, and the loop starts again."><path class="sk-f1" d="M202 12L398 12Q410 12 410 24L410 70Q410 82 398 82L202 82Q190 82 190 70L190 24Q190 12 202 12Z"/><path class="sk-l1" d="M199.8 10.6 C243.1 13.7, 280.5 13.4, 396.3 10.6 M201.4 11.8 C269.5 14.2, 339.7 14.2, 397.9 11.2 M398 12 C405.1 10.6, 409.7 15.7, 410.5 25.7 M398.7 12.6 C408.4 11.5, 410.5 15.7, 410.7 26.2 M410 25.9 C410.7 40.1, 411.3 52.6, 409.6 72 M409.3 24.1 C408.9 36.8, 410.2 47.9, 410.4 70.9 M410 70 C408.6 77.7, 405.1 81.9, 396.7 84.2 M411.3 70.6 C408.9 76.7, 403.5 83, 395.7 79.7 M398.2 81.5 C327.5 84.3, 253.3 82.6, 204.2 83.3 M397 83 C351 81.2, 302.7 81.6, 203 81.8 M202 82 C195.6 83.8, 192 77.5, 188.3 68.6 M203.5 80.3 C194.5 84.1, 189 79.1, 192.3 71.2 M189.6 71.7 C192.1 53, 191.7 41.4, 190.4 25.3 M189.5 68.9 C189.3 52.2, 189.8 36.2, 190.3 24.6 M190 24 C190.7 17.7, 194.5 10.4, 203.3 10 M190.8 25.6 C191.5 15.3, 194.8 12.8, 203.6 13.7 M202 12 C202 12, 202 12, 202 12 M202 12 C202 12, 202 12, 202 12"/><text class="sk-t sk-b" x="300" y="41" font-size="20" text-anchor="middle">prover writes</text><text class="sk-t" x="300" y="66.6" font-size="20" text-anchor="middle">a group of proofs</text><path class="sk-f3" d="M396 170L578 170Q590 170 590 182L590 230Q590 242 578 242L396 242Q384 242 384 230L384 182Q384 170 396 170Z"/><path class="sk-l3 sk-hatch" d="M386.8 173.2 C386.8 173.2, 386.8 173.2, 386.8 173.2 M386.8 173.2 C386.8 173.2, 386.8 173.2, 386.8 173.2 M387.8 187.6 C389.4 184.2, 394.3 179.9, 399.4 174 M386.7 186.1 C391 182.2, 394 177.4, 398.8 173.6 M388.5 201.1 C391.7 194.3, 397.7 187.7, 410.1 171.6 M386.5 199.8 C395.5 188.9, 406.4 178.5, 411.1 172.4 M388.1 216.5 C401.6 199.7, 415.8 184, 421.6 173.8 M386.6 215.2 C401 200.2, 412.7 184.5, 423.7 173.2 M386.5 229.8 C403.3 212.9, 417 192, 435 170.7 M387.7 226.9 C398.3 217.2, 408.4 204.9, 435.4 172.9 M387.2 239.7 C403.8 224, 419.1 209.2, 448.1 175.5 M389.6 240.4 C403.4 224.3, 415.8 208.8, 445.5 173.7 M398.8 240.2 C417.5 221.9, 435 200.1, 459.2 171.3 M400.8 239.7 C414.9 223.9, 428.7 206.1, 457.4 172.2 M411 240.3 C422.8 225.1, 434.5 212.4, 469.8 171.4 M412.4 240.9 C432.4 216.5, 452.3 194.1, 469.8 173.6 M422.7 240.3 C435.9 228.1, 449.2 211.8, 484.2 174.6 M423.2 239.1 C444.5 215.5, 465 193.2, 482.8 172.1 M435.6 239.6 C457.4 217.5, 476.8 192.7, 492.9 173.8 M435.8 240.3 C451.2 221.8, 467.3 202.6, 494 173.8 M446.2 240.1 C460.1 221.9, 475.8 207.2, 505.1 171.1 M448 240.7 C462.6 225.6, 474.5 210.5, 506.9 172.1 M460.7 240.9 C475.5 225.4, 490.6 207.3, 518.9 173.2 M460.5 239.4 C471.6 225.5, 485.5 210.5, 517.9 172.7 M472 242.4 C488.6 220.3, 506.3 200.6, 529.9 173.3 M472.1 241 C492 218.3, 512.4 195.6, 529.5 174 M484.3 240.3 C499 226.1, 510.3 207.8, 542.2 171.5 M483.3 240.5 C503.3 217.6, 522 195.7, 540.9 172.7 M495.4 238.9 C518.2 212.5, 542.9 186.1, 555 174.6 M496.6 241.2 C514.9 217.2, 536.7 193.7, 554.5 172.4 M506.3 240.9 C525.4 216.5, 543.3 195.9, 568 173 M507.8 241 C529.4 215.4, 550.2 190.2, 565.3 172.1 M518.6 241.8 C532.7 226.1, 547.7 209.3, 578.9 174.8 M518.8 239.7 C537.3 219.1, 556.6 199.4, 577.7 173.2 M530.8 241.7 C542.4 225.6, 556 213.7, 587.7 174.2 M531.4 240.7 C547.7 223.8, 562.3 204.4, 588.3 173.9 M543.2 241.2 C555.5 227, 570.7 212.5, 586.9 189.4 M542.7 239.7 C554.1 227.9, 565.8 214.2, 588.3 188.3 M554.9 239.6 C567 225.9, 582.4 211.7, 589.3 199.7 M555.6 239.1 C566.6 224.9, 579.7 211.2, 589.1 202.3 M568.4 238.8 C574.1 232.2, 576.4 226.9, 589.8 214.6 M567.6 239.3 C575.9 230.4, 583.1 221.3, 588.3 216.4 M578.1 238.9 C582.7 236.9, 585.4 231.4, 588 228.1 M579.9 240 C583 235.2, 586.8 232.4, 589.2 229.9"/><path class="sk-l3" d="M395.7 170.7 C433.6 168.7, 467.7 170.9, 578.9 169.5 M396.2 170.4 C467.3 169.5, 539.6 170.5, 578.9 170.9 M578 170 C586.1 172, 590.3 176.1, 591.3 181.7 M577 170.1 C586.2 167.9, 592.1 175.7, 591.6 182.7 M590.6 180.7 C591.1 198.9, 588.7 218.2, 590.8 232 M589 182.5 C590.1 200.2, 589.6 218.8, 589.9 228.9 M590 230 C588.3 238.8, 584.2 241.8, 576.9 243.6 M591 230.8 C588.6 239.9, 587.9 241.2, 580.1 243.3 M579.5 243.3 C538.8 242.9, 500.6 243.9, 398.2 239.8 M578 243 C522.2 241.1, 465.4 241.9, 395.1 242.1 M396 242 C386.3 240, 386 238.6, 384.4 232 M395.4 240.4 C389.4 242.5, 384.8 238.7, 384.1 231.5 M385.9 229.7 C381.7 216.8, 383.7 206.7, 385.2 179.9 M384.9 230.2 C384.5 211.2, 384.8 192.6, 383.5 182.1 M384 182 C385.5 172.4, 386.2 169.8, 396.4 171.8 M385.7 182.2 C385.2 176, 390.5 171.1, 394.4 172.2 M396 170 C396 170, 396 170, 396 170 M396 170 C396 170, 396 170, 396 170"/><text class="sk-t sk-b" x="487" y="200" font-size="20" text-anchor="middle">Lean checks</text><text class="sk-t" x="487" y="225.6" font-size="20" text-anchor="middle">each proof</text><path class="sk-f0" d="M192 332L408 332Q420 332 420 344L420 390Q420 402 408 402L192 402Q180 402 180 390L180 344Q180 332 192 332Z"/><path class="sk-l0" d="M190.6 331.7 C234.1 336, 278.8 335.1, 406.1 333.8 M192.5 331.7 C237.5 332.9, 284.1 333.2, 407.2 332.5 M408 332 C414.4 333.5, 420.6 337.1, 421.7 344.8 M406.1 331.9 C417.7 331.6, 420.4 333.7, 422 343.9 M420.9 343.2 C417.8 355.6, 420.5 372.6, 419.1 392 M420 344.6 C419.2 359.2, 421 374.7, 420.7 390.2 M420 390 C420.3 397.2, 418.1 404, 407 401 M420.9 388.7 C420.9 396.5, 415 400.2, 407.2 402.7 M407.9 403.9 C355.9 400.1, 306.7 400.2, 193.9 400.5 M407.4 402.8 C334.2 402.1, 258.7 402, 192.3 402.2 M192 402 C182.8 402.4, 181.9 397, 179.2 391.5 M192.6 400.5 C185.8 401.7, 181.8 398.5, 181.5 389.2 M180.9 390.8 C181.2 381.6, 180 368.7, 181.6 342.4 M179.4 390.8 C181.1 376.5, 180.3 362.3, 179 345 M180 344 C182 335, 183.2 332.5, 194.2 331.3 M182.1 343.5 C181.1 336.8, 184.8 330.7, 193.9 331.9 M192 332 C192 332, 192 332, 192 332 M192 332 C192 332, 192 332, 192 332"/><text class="sk-t sk-b" x="300" y="361" font-size="20" text-anchor="middle">reward</text><text class="sk-t" x="300" y="386.6" font-size="20" text-anchor="middle">1 if complete, else 0</text><path class="sk-f1" d="M22 170L204 170Q216 170 216 182L216 230Q216 242 204 242L22 242Q10 242 10 230L10 182Q10 170 22 170Z"/><path class="sk-l1" d="M23.6 168.5 C58.9 170.3, 96.8 170.5, 203.2 170.3 M23 171 C65.7 169.2, 108.5 169, 203.6 170.3 M204 170 C213.1 171, 216.8 174.1, 218 184 M205.7 169.7 C210 171.3, 214.6 172.7, 218.5 181.1 M217.2 181.8 C216.2 194, 215.2 205.4, 217.9 231.9 M217 182.8 C216.5 195.5, 216.3 209.2, 215.3 229.2 M216 230 C213.9 240, 213.7 241.8, 203.2 242.9 M216.7 231 C214.3 238.1, 213.1 244.4, 205.4 242 M202.4 240.6 C154.6 246.1, 110.9 245.3, 24.2 240.8 M204.9 243 C133.8 243.1, 65.2 242.2, 21.3 242.3 M22 242 C13.4 240.5, 11.9 239.7, 8 230.9 M23.7 240.6 C16.2 240.9, 7.7 238.3, 7.8 231.8 M9.9 232 C9.1 211.6, 9 194.1, 12 180.9 M10.2 229.2 C9.6 220.6, 9.7 209.6, 10.8 181.7 M10 182 C8 173.5, 14.2 171.2, 21.5 171.2 M8.1 180.8 C10.9 173.6, 13.1 171.3, 22.3 167.7 M22 170 C22 170, 22 170, 22 170 M22 170 C22 170, 22 170, 22 170"/><text class="sk-t sk-b" x="113" y="200" font-size="20" text-anchor="middle">GRPO update</text><text class="sk-t sk-cq" x="113" y="225.6" font-size="19.5" text-anchor="middle">toward complete</text><path class="sk-l0 sk-thick" d="M413.5 52.1 C423.7 59, 461.5 74, 474.2 92.5 C487 111.1, 487.3 151.7, 490 163.7 M414.9 51.4 C425.1 58.5, 461.5 74.4, 473.9 93.3 C486.3 112.1, 486.5 152.5, 489.4 164.5"/><path class="sk-l0" d="M489.7 164.2 C488.7 161.4, 487.8 160.1, 484.2 153.2 M489.8 163.8 C488.2 161.1, 486.1 157.4, 483.7 152.6"/><path class="sk-l0" d="M489.2 163.8 C492 161.1, 492.1 160.3, 496.5 152.8 M490 164.3 C491.8 160.9, 494.2 157.6, 497.3 152.8"/><path class="sk-l0 sk-thick" d="M489.1 248.4 C486.6 260.3, 486.2 299.9, 474.1 318.8 C462 337.7, 426.5 354.6, 416.7 361.8 M490.3 247.8 C488.2 259.8, 488.1 300.6, 475.8 319.8 C463.5 338.9, 426.6 355.5, 416.4 362.7"/><path class="sk-l0" d="M415.9 362.6 C417.9 360.2, 419.6 357.2, 424.4 351.8 M416.2 361.7 C418.7 358.5, 421.6 355.3, 423.8 351.3"/><path class="sk-l0" d="M415.4 362.2 C418 362.4, 420.5 362.3, 428.2 363.6 M416.4 362.2 C420.5 362.8, 425.1 363.6, 428.9 364.4"/><path class="sk-l0 sk-thick" d="M186.6 362.7 C176.9 355.5, 139.4 338.4, 126.9 319.3 C114.4 300.2, 114.1 259.9, 111.5 248 M185.8 362.2 C176 355.2, 138.5 339.4, 126 320.5 C113.5 301.6, 113.1 260.9, 110.7 249"/><path class="sk-l0" d="M112.1 247.3 C114 249.5, 115.1 252.2, 118.6 259.2 M111.9 247.6 C113.4 250.1, 114.4 252.9, 118.6 259.5"/><path class="sk-l0" d="M111.7 248.5 C110.4 250.6, 108.7 252.1, 104.1 259.6 M112 248.1 C110.3 250.2, 109.1 252.9, 104.6 258.9"/><path class="sk-l0 sk-thick" d="M112.2 163.1 C115 151.4, 115.1 112.8, 127.4 94.3 C139.7 75.8, 176.5 59.2, 186.2 52.1 M111.2 164.6 C113.9 152.6, 114.3 111.5, 126.7 92.9 C139.2 74.4, 175.8 59.9, 185.7 53.2"/><path class="sk-l0" d="M186.3 51.7 C184.1 53.9, 183.5 56, 178.2 61.7 M186.3 52.3 C184.1 55.1, 182 57.7, 178.1 62.1"/><path class="sk-l0" d="M185.9 51.3 C183.7 51.1, 180.5 51.2, 173.9 50.1 M185.6 52 C182.3 51.6, 178.5 50.5, 173.5 49.5"/><text class="sk-t" x="300" y="200" font-size="20" text-anchor="middle">no partial</text><text class="sk-t" x="300" y="225.6" font-size="20" text-anchor="middle">credit</text></svg><figcaption>In short: the prover writes a group of proofs, Lean checks each one, and the reward is 1 for a complete proof and 0 for any other.</figcaption></figure>

### Prover-V2: a big model plans, a small model fills the holes

By 2025, general models such as DeepSeek-V3 could reason about maths informally very well, but they were poor at Lean. Specialised provers were good at Lean but could not plan a long proof. Prover-V2 (April 2025) combined the two.

> [!PAPER] Ren et al. (2025), DeepSeek-Prover-V2 · Figure 2 · page 3
> [![Figure 2 of the Prover-V2 paper: DeepSeek-V3 writes a proof sketch with sorry placeholders, the 7B prover solves each subgoal, and the pieces are combined into a complete Lean proof](/img/deepseek/papers/p8-proverv2-cold.png)](/img/deepseek/papers/p8-proverv2-cold.png)
>
> **What it says:** DeepSeek-V3 formalises a proof sketch into a Lean statement "with sorry placeholders for omitted proof details. A 7B prover model then recursively solves the decomposed subgoals."
>
> **What it means:**
>
> Read the left panel from the top. The theorem is $$n^2 \le n!$$ for $$n \ge 4$$. V3 thinks in words ("use induction"), then writes the Lean skeleton: a base case, an inductive step and a final step, each ending in `sorry`. That is our sketch-with-holes shape.
>
> On the right, each `sorry` becomes its own small theorem for the 7B prover. The pieces are put back together and Lean checks the whole. Attached to V3's reasoning, this becomes training data that links informal thinking to formal steps.

<figure class="fig"><svg viewBox="0 0 780 312" role="img" aria-label="Prover-V2 cold-start pipeline: DeepSeek-V3 writes a proof sketch with subgoals left as sorry, a 7B prover proves each subgoal, Lean checks the stitched proof, and the checked proof plus V3 reasoning becomes training data for reinforcement learning."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Prover-V2 cold start: a big model plans, a small model fills the holes, Lean checks</text><rect class="box" x="20.0" y="56.0" width="160.0" height="60.0" rx="10"/><text class="t-note" x="100.0" y="81.0" text-anchor="middle">Hard theorem</text><text class="t-tick" x="100.0" y="99.0" text-anchor="middle">in Lean 4</text><rect class="box-1" x="220.0" y="56.0" width="200.0" height="60.0" rx="10"/><text class="t-note" x="320.0" y="72.0" text-anchor="middle">DeepSeek-V3</text><text class="t-tick" x="320.0" y="90.0" text-anchor="middle">sketch + subgoals</text><text class="t-tick" x="320.0" y="108.0" text-anchor="middle">each "by sorry"</text><line class="edge" x1="180.0" y1="86.0" x2="220.0" y2="86.0" marker-end="url(#ah)"/><line class="edge" x1="420.0" y1="86.0" x2="460.0" y2="86.0" marker-end="url(#ah)"/><rect class="box-2" x="460.0" y="40.0" width="140.0" height="36.0" rx="10"/><text class="t-note" x="530.0" y="62.0" text-anchor="middle">subgoal 1</text><rect class="box-2" x="460.0" y="84.0" width="140.0" height="36.0" rx="10"/><text class="t-note" x="530.0" y="106.0" text-anchor="middle">subgoal 2</text><rect class="box-2" x="460.0" y="128.0" width="140.0" height="36.0" rx="10"/><text class="t-note" x="530.0" y="150.0" text-anchor="middle">subgoal 3</text><rect class="box-2" x="630.0" y="56.0" width="130.0" height="60.0" rx="10"/><text class="t-note" x="695.0" y="72.0" text-anchor="middle">Prover 7B</text><text class="t-tick" x="695.0" y="90.0" text-anchor="middle">proves each</text><text class="t-tick" x="695.0" y="108.0" text-anchor="middle">subgoal</text><line class="edge" x1="600.0" y1="86.0" x2="630.0" y2="86.0" marker-end="url(#ah)"/><rect class="box-on" x="460.0" y="200.0" width="300.0" height="56.0" rx="10"/><text class="t-note" x="610.0" y="223.0" text-anchor="middle">Lean 4 checks the stitched proof</text><text class="t-tick" x="610.0" y="241.0" text-anchor="middle">accepted or rejected, nothing in between</text><line class="edge" x1="695.0" y1="116.0" x2="695.0" y2="200.0" marker-end="url(#ah)"/><rect class="box-3" x="20.0" y="200.0" width="360.0" height="56.0" rx="10"/><text class="t-note" x="200.0" y="223.0" text-anchor="middle">Training data</text><text class="t-tick" x="200.0" y="241.0" text-anchor="middle">V3's reasoning + the checked formal proof</text><line class="edge" x1="460.0" y1="228.0" x2="380.0" y2="228.0" marker-end="url(#ah)"/><text class="t-tick" x="20.0" y="296.0" text-anchor="start">Then RL (GRPO) with the Lean verdict as reward. The released 671B model starts from DeepSeek-V3-Base.</text></svg><figcaption>The Prover-V2 cold-start pipeline. V3 turns a hard theorem into subgoals; the 7B prover proves each one; Lean checks the stitched proof; the result plus V3's reasoning becomes training data for the RL stage.</figcaption></figure>

After this cold start, the 671B model (built on DeepSeek-V3) was trained with RL, again with Lean as the judge. Early in training there was one more reward: it punished a proof that left out the smaller steps (lemmas) of its own plan (page 5). A 7B version was made from Prover-V1.5-Base with its context extended from 4K to 32K tokens. The headline: 88.9% on miniF2F-test with 8,192 samples per problem, and 37.1% on ProofNet-test with 1,024 samples.

### When the proof is in words: a model as the judge

Lean reads only formal proofs. Most maths is written in words, and no program can check that. DeepSeekMath-V2 (November 2025) trains a model to be the judge. Its verifier reads a proof in words and scores it 0, 0.5 or 1. A second check, on the reasons the verifier gives, keeps the judge honest. With heavy search, the model scored 118 of 120 on the Putnam 2024 competition.

A later section has the reward formula and the full loop.

That is the main idea of this page, complete. A checker that is hard to fool makes a strong reward, for proofs in Lean and for proofs in words. The sections below go deeper into DeepSeekMath-V2, the Prover line and GRM.

## Go deeper: DeepSeekMath-V2 grades its own proofs

### The problem: a right answer is not a right proof

Answer-checking rewards have a blind spot. A model can reach the right number by a wrong argument, and the reward still says "correct". For a proof, that is fatal: a proof with a hole proves nothing.

DeepSeekMath-V2 (November 2025) attacks this directly. It is built on DeepSeek-V3.2-Exp-Base, so it is a 671B-class MoE model, and its weights are Apache 2.0. The plan has three roles, all played in the end by one model.

> [!DEFINITION] Verifier
> A model that reads a problem and a proposed proof, lists the issues it finds, and gives a score. In DeepSeekMath-V2 the score is 0 (wrong), 0.5 (sound, with minor errors or missing details) or 1 (complete and rigorous).

The verifier was trained with RL on proofs for 17,503 contest problems. Experts scored a sample of those proofs. The first part of its reward pays it for matching their score (the paper's equation 1):

$$
R_{\text{score}}(s', s) = 1 - |s' - s|
$$

Here $$s$$ is the expert's score and $$s'$$ is the verifier's score. If the expert says 0.5 and the verifier says 1, the reward is $$1 - 0.5 = 0.5$$. If they agree, the reward is 1. The bars mean "distance without a sign". This shape is a choice. A plain "same or not" would pay 0 for both misses, but here a near miss (0.5 for a 1) earns more than a full miss (0 for a 1). A format check multiplies this, so the verifier must also write its findings in a fixed shape.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A dial with three stops: 0 means wrong, 0.5 means the proof has gaps, 1 means complete. The expert gave 0.5 and the verifier gave 1. The distance is 0.5, so the score reward is 1 minus 0.5, which is 0.5."><text class="sk-t sk-b" x="300" y="28" font-size="21" text-anchor="middle">the score of one proof</text><path class="sk-l0 sk-thick" d="M78.9 109.3 C169 111.8, 256.1 111.6, 519.1 109.3 M79.7 109.9 C233.3 112.7, 387.9 112.7, 520 109.6"/><circle class="sk-f0" cx="80" cy="110" r="11"/><path class="sk-l0" d="M85.5 100.1 C87.5 101.2, 88.5 104.2, 89.4 106.2 C90.2 108.3, 91.3 110.2, 90.7 112.4 C90.2 114.5, 88.3 117.6, 86.2 119.2 C84 120.8, 80.2 122, 77.8 121.7 C75.4 121.4, 73 119.1, 71.9 117.3 C70.7 115.5, 70.9 113.3, 70.7 111 C70.5 108.7, 69.6 105.5, 70.6 103.7 C71.7 101.9, 74.3 100.3, 76.9 100 C79.5 99.7, 84.3 101.1, 86.1 101.8 C88 102.5, 88 104, 88.1 104.2 M82.4 99.8 C84.4 100.4, 86.2 103, 87.8 105 C89.3 107, 92.2 109.7, 91.8 111.7 C91.5 113.7, 87.4 115.5, 85.5 117 C83.7 118.5, 82.8 120.8, 80.8 120.9 C78.9 121, 75.6 119, 74.1 117.4 C72.5 115.7, 71.9 113.4, 71.4 111.1 C70.8 108.7, 70.2 105.2, 71 103.3 C71.9 101.5, 74.4 100.6, 76.4 100.1 C78.5 99.5, 82.3 100.2, 83.3 99.9 C84.2 99.5, 82.4 97.9, 82.1 98"/><text class="sk-t sk-b" x="80" y="150" font-size="22" text-anchor="middle">0</text><text class="sk-t sk-cq" x="80" y="176" font-size="19.5" text-anchor="middle">wrong</text><circle class="sk-f0" cx="300" cy="110" r="11"/><path class="sk-l0" d="M301.3 99.1 C303.4 99.5, 306.8 100.7, 308.5 102.6 C310.2 104.4, 311.5 107.6, 311.4 110.1 C311.3 112.6, 309.3 115.7, 307.8 117.6 C306.2 119.4, 304.4 120.6, 302.1 121.1 C299.8 121.6, 295.9 121.7, 294 120.6 C292 119.5, 290.9 116.9, 290.4 114.6 C289.9 112.3, 290.4 109, 291.1 106.6 C291.8 104.2, 292.5 101.4, 294.7 100.2 C296.9 99, 302.5 99.5, 304.3 99.4 C306.1 99.3, 305.8 99.3, 305.6 99.6 M302.8 99.9 C305.1 100.6, 307.6 102.1, 308.9 103.8 C310.2 105.5, 311 107.8, 310.7 110.1 C310.4 112.3, 308.7 115.8, 307.2 117.4 C305.7 119, 303.5 119.2, 301.6 119.7 C299.7 120.2, 297.4 121.3, 295.8 120.6 C294.2 119.9, 293.1 117.6, 291.8 115.4 C290.6 113.3, 288.3 109.9, 288.5 107.5 C288.7 105.1, 290.7 102.5, 293.1 101.1 C295.4 99.7, 301.2 99.3, 302.6 99.2 C304 99.1, 302 100.5, 301.7 100.4"/><text class="sk-t sk-b" x="300" y="150" font-size="22" text-anchor="middle">0.5</text><text class="sk-t sk-cq" x="300" y="176" font-size="19.5" text-anchor="middle">has gaps</text><circle class="sk-f0" cx="520" cy="110" r="11"/><path class="sk-l0" d="M519.2 99 C521.2 98.7, 523.1 100.2, 524.8 101.6 C526.4 103.1, 528.4 105.4, 529.1 107.7 C529.7 110, 529.5 113.3, 528.7 115.3 C527.9 117.3, 526.2 118.7, 524.1 119.6 C522.1 120.6, 518.7 121.6, 516.5 120.9 C514.3 120.3, 512 117.6, 510.9 115.8 C509.9 114, 509.9 112.4, 510.2 110 C510.6 107.5, 511.3 103.1, 513 101.2 C514.7 99.4, 519 99.4, 520.3 98.9 C521.6 98.3, 520.8 97.6, 520.7 97.9 M520 97.1 C521.9 96.6, 524.9 97.5, 526.4 99.4 C528 101.3, 528.9 105.9, 529.2 108.4 C529.6 110.9, 529.7 112.1, 528.6 114.3 C527.4 116.4, 524.1 120.5, 522.3 121.5 C520.4 122.5, 519.2 121, 517.6 120.2 C516 119.3, 513.9 118.3, 512.6 116.4 C511.3 114.5, 509.5 110.9, 509.6 108.6 C509.7 106.2, 511.7 104, 513.2 102.4 C514.7 100.8, 517.2 99.3, 518.6 98.9 C520 98.4, 521 99.6, 521.4 99.8"/><text class="sk-t sk-b" x="520" y="150" font-size="22" text-anchor="middle">1</text><text class="sk-t sk-cq" x="520" y="176" font-size="19.5" text-anchor="middle">complete</text><path class="sk-l1 sk-thick" d="M301.6 60.5 C300.9 69.3, 302.4 75.9, 299.2 94.3 M301 63 C300.7 70.6, 300.8 77.8, 299.6 94.3"/><path class="sk-l1" d="M300.1 94.6 C298 91.7, 297.1 90, 293.5 82.4 M299.7 94.1 C298.4 91.5, 296.6 88.3, 293.3 82.9"/><path class="sk-l1" d="M299.7 94.2 C301.3 91.4, 303 90.1, 307.4 83.3 M299.8 93.8 C301.8 91.2, 303.5 87.5, 306.9 82.8"/><text class="sk-t sk-c1 sk-b" x="300" y="56" font-size="20" text-anchor="middle">expert</text><path class="sk-l2 sk-thick" d="M517.8 61.4 C521.4 66.5, 517.7 76.8, 518.8 93.4 M519.9 62.8 C519 72, 520.1 81.6, 521 93.5"/><path class="sk-l2" d="M520.3 93.4 C518.4 92.3, 517.2 88.7, 513.3 83.6 M520.1 94 C518 90.5, 515.4 86.8, 513 82.6"/><path class="sk-l2" d="M519.9 94.6 C521.7 92, 523.1 88.9, 527.2 83 M520.2 93.7 C522.4 90.2, 524.8 86.7, 526.6 82.5"/><text class="sk-t sk-c2 sk-b" x="520" y="56" font-size="20" text-anchor="middle">verifier</text><path class="sk-lbad" d="M310.4 206.4 C349.6 207.2, 388.8 205.9, 506.4 204.5 M313.1 206.5 C382.6 207.5, 453.7 207.9, 508.1 206.9"/><path class="sk-lbad" d="M508.6 205.7 C505.9 207, 503.5 208.3, 496.7 213.1 M507.7 205.9 C504.1 208.5, 499.7 211, 497.1 212.9"/><path class="sk-lbad" d="M508.1 205.3 C506.5 203.9, 504.1 203, 497.2 199.1 M507.9 205.6 C505.9 204.4, 503.3 203.5, 497.2 199.4"/><path class="sk-lbad" d="M507.1 207.4 C468.3 204.9, 428.2 202.9, 309.9 208 M508 206.3 C463.3 204.3, 419.8 204.9, 311.3 206.1"/><path class="sk-lbad" d="M311.2 206.1 C314.7 204.8, 316.5 203.2, 322.9 199.4 M312.1 205.8 C314.5 204.1, 317.5 202.4, 323.1 199.2"/><path class="sk-lbad" d="M312.3 205.7 C313.9 207.2, 317.1 208.7, 323.4 212.2 M312.3 206.3 C315.3 208.1, 318.4 209.7, 323.2 212.5"/><text class="sk-t sk-cbad sk-b" x="410" y="236" font-size="20" text-anchor="middle">0.5 apart</text><path class="sk-f3" d="M122 258L478 258Q490 258 490 270L490 302Q490 314 478 314L122 314Q110 314 110 302L110 270Q110 258 122 258Z"/><path class="sk-l3 sk-hatch" d="M112.9 261.1 C112.9 261.1, 112.9 261.1, 112.9 261.1 M112.9 261.1 C112.9 261.1, 112.9 261.1, 112.9 261.1 M113.1 274 C118 271.8, 121.9 265.8, 123.5 262.9 M113.7 273.6 C117.1 270.7, 119.2 266, 125.9 260.3 M111.6 287.8 C123.4 278.5, 130.7 267.9, 136.1 258.9 M112.7 288.8 C118.2 282.2, 124.4 275, 137.6 261.8 M113.6 301.4 C124.8 289.2, 133 277.1, 149.4 260.9 M113.8 302.4 C119.6 292.3, 127.5 283.4, 148.5 261.1 M116.4 309.5 C127.5 300.7, 138 285.3, 159.9 263.4 M117.2 310.5 C126.4 301.8, 134.7 290.8, 161.1 260.4 M127.1 309.4 C144.4 293.1, 159.1 278.9, 173.9 260.4 M129.3 310.1 C138.2 301.7, 147 290.2, 173.1 260.4 M139.1 310.2 C154.1 293.4, 166.9 278.1, 185.5 260.2 M140.5 310.3 C155.2 294, 169.4 277.3, 183.9 260.4 M151 312 C161.9 300.4, 174.7 287.1, 198.4 259.6 M152.6 311.9 C167.6 294.9, 182.9 276.9, 195.7 260.8 M163.2 311.1 C173.9 300.4, 183.4 287.6, 207.9 258.8 M164.8 310.9 C174.7 299.7, 186.8 286.8, 208 260.9 M178.1 310.5 C194 290.7, 210.6 274.2, 220.2 260.9 M176.8 310.9 C192.1 292.2, 210.1 274.2, 220.6 260.7 M187.4 311.1 C198.7 301.4, 208 288.9, 229.9 260.8 M189 310.6 C204.5 292.9, 220.1 274.3, 232.1 261.2 M201.7 309.8 C215.5 296.2, 224.7 280, 246.1 262.9 M199.9 310.7 C210.1 298.7, 221.6 288, 243.8 262.2 M213.1 311.5 C220.2 298.7, 232.9 289.3, 257.8 260.7 M213 310.8 C222.2 298.8, 232.9 285.6, 257 260.4 M225.3 309.4 C232.3 301.9, 243.1 290.1, 269.4 259.6 M224.5 312.1 C236.3 296.7, 248.7 283.8, 267.7 260.6 M235.8 311.6 C254.8 293.4, 269.2 273.1, 281.9 260.9 M236 311 C251.7 293.2, 267.9 274.3, 280.6 260.6 M249.5 312.2 C259.8 298, 271.6 282.8, 290.9 261.1 M247.4 310.2 C259.6 299.1, 272.5 285.4, 292.9 261.5 M261.6 313.2 C276 294.6, 292.8 271.9, 302.8 262.8 M260.2 312.1 C272.5 297.6, 285 281.9, 303.2 261.2 M274 309.4 C288.2 291.3, 305.6 274.3, 313.5 262 M272.4 310.8 C289.1 292.7, 304.8 273.2, 315.5 261.7 M284.2 309.4 C295 297.9, 309.4 282.9, 326.3 262.5 M285.3 310.6 C301.3 292, 318.6 272.2, 328 260 M297.8 311.1 C306.1 298.4, 315.2 289, 338.5 259.4 M295.9 311.3 C305.3 301.8, 313.2 290.8, 340.7 261.6 M306.4 311.3 C318.7 299.5, 331.5 282.7, 353.8 262.2 M307 310.8 C323.7 294, 337.3 277, 352.2 261.2 M319 311.1 C335.5 293.1, 347.5 277.6, 362.2 260.3 M320.5 311.2 C337.8 292, 353.5 271.5, 364.2 262.3 M331 312.5 C348.5 295.1, 361.5 276.2, 376.8 260.6 M331.8 310.7 C344.4 296.8, 355.9 284.7, 374.3 260.8 M345.9 311.2 C357.3 294.4, 372.5 277.9, 388.5 260.1 M344 310.5 C358.3 295.9, 371.4 281.2, 386.9 261.3 M354.1 310 C365.3 299.3, 377.2 288, 398.9 262.3 M355 312.4 C371.8 293.8, 388.8 274.7, 399 261.1 M366.5 312.4 C379.1 298.3, 387.2 287.9, 412.9 259 M368.3 311.1 C377.7 298.9, 387.3 287.3, 412 260.4 M381.4 313.3 C388.2 301, 401.1 289, 425.5 262.4 M378.8 310.8 C393.4 296.3, 407.3 280.4, 423.9 260.4 M391.8 310.3 C404.8 294.7, 417.3 279.6, 435.9 261.5 M392.3 311.2 C408.4 292.8, 426.1 271.7, 434.4 260.5 M403.7 312.4 C417.9 291.5, 433.5 276.2, 445.8 259.4 M403.9 311 C419.9 291.7, 436.1 272.8, 446.6 261.5 M414.6 310.7 C426.1 296.9, 439.3 284.1, 457.6 259.6 M414.9 310.8 C427.5 296.1, 440.2 282.6, 459.4 260.6 M427.5 313 C440.7 296.1, 451.1 283.1, 472.1 259.7 M426.4 311.6 C435.9 300.2, 445.3 289, 470 261 M440.3 311.9 C454.3 293.9, 467.5 277.7, 481.2 260.5 M438.8 310.5 C454.5 295, 468.7 278.9, 482.3 260.8 M452.7 309.9 C460.8 296.8, 475 282.4, 487 270.6 M451.4 312.3 C458.2 302.1, 465.8 294.3, 488.2 269.9 M464.3 309.2 C468.4 303, 476.7 298.7, 488.9 282.8 M464 310.8 C468.8 303.6, 475.3 294.7, 487.4 283.3 M475.5 311.5 C478 308.6, 483.6 304.5, 487.8 298.6 M475.1 310.8 C478.6 307.5, 482.3 302.4, 487.7 295.8 M487.1 310.8 C487.2 310.5, 487.5 310.3, 487.9 310 M487.1 310.8 C487.2 310.7, 487.3 310.4, 487.7 310.1"/><path class="sk-l3" d="M121 258.8 C192.1 259.8, 264.9 258.7, 477.3 257.6 M121.6 257.5 C232.9 260.3, 343.8 260.5, 477.3 257.3 M478 258 C487 256.8, 490 262.4, 488.2 269.8 M477.5 259.1 C487.4 256.5, 491.4 264.1, 488.3 269.2 M490.8 268.6 C489.2 281.7, 488.7 291.8, 488.4 303.6 M490.8 270.9 C490.4 277.4, 490.4 286, 489.2 301.7 M490 302 C492 308.5, 486.2 315.8, 478.8 313 M489 302 C488.7 310.9, 485 314.3, 477.6 315.1 M478.1 314.7 C348.2 311.1, 218.7 311.8, 123.3 314.5 M477.7 314.5 C395.8 312.2, 313.5 312.7, 122 313.9 M122 314 C116 313.7, 111.5 308, 110.2 300.7 M121.2 313.5 C111.7 312.8, 109.7 307.6, 111 303.5 M110.1 301.8 C110.9 291.2, 108.9 282.1, 108.1 271 M110.6 302.8 C109.9 295.3, 110 287.1, 109.6 269.9 M110 270 C109 259.9, 114.3 259.7, 122.3 257.6 M109.3 268.3 C109.1 261.4, 116.4 258.4, 121.9 256.4 M122 258 C122 258, 122 258, 122 258 M122 258 C122 258, 122 258, 122 258"/><text class="sk-t sk-b" x="300" y="292.8" font-size="20" text-anchor="middle">score reward = 1 - 0.5 = 0.5</text></svg><figcaption>In short: the verifier's score sits on a dial with three stops. The expert said 0.5, the verifier said 1, so the score reward is 0.5.</figcaption></figure>

> [!PAPER] Shao et al. (2025), DeepSeekMath-V2 · §2.1.2 · page 3
> [![Page 3 of the DeepSeekMath-V2 paper, highlighting that a verifier can get full reward while hallucinating issues, and the introduction of meta-verification](/img/deepseek/papers/p8-mathv2-meta.png)](/img/deepseek/papers/p8-mathv2-meta.png)
>
> **What it says:** "the verifier can receive full reward by predicting the correct scores while hallucinating non-existent issues," so "we introduce meta-verification."
>
> **What it means:**
>
> A score-only reward checks the verdict, not the reasons. Think of a referee who gives the right red card but writes a report about a foul that never happened. The card was right this time; the referee is still not trustworthy.
>
> Meta-verification reads the verifier's report and asks: do these issues exist, and do they justify this score? This matters because the verifier becomes the reward for the proof writer.

The meta-verifier gives the report its own score, 0, 0.5 or 1. The improved verifier is then paid the product of three numbers (equation 3):

$$
R_V = R_{\text{format}} \times R_{\text{score}} \times R_{\text{meta}}
$$

Here $$R_{\text{format}}$$ is 1 if the report has the fixed shape and 0 if not. $$R_{\text{score}}$$ is the score match from above, and $$R_{\text{meta}}$$ is the score of the report. Because they multiply, one zero removes everything. The referee with the right card and an invented foul gets $$1 \times 1 \times 0 = 0$$. With a sum in place of the product, the same report would still earn two points of three. In the paper, the average quality of the reports rose from 0.85 to 0.96, with the same accuracy on the scores (page 4).

<figure class="fig"><svg viewBox="0 0 780 358" role="img" aria-label="DeepSeekMath-V2 training loop: a generator writes a proof and a self-critique, a verifier lists issues and scores it, a meta-verifier checks that the listed issues are real, and the generator is rewarded with 0.76 times the proof score plus 0.24 times the self-check score; heavy verification labels hard new proofs to retrain the verifier."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">DeepSeekMath-V2: one model learns to write proofs and to grade them</text><rect class="box" x="300.0" y="40.0" width="180.0" height="50.0" rx="10"/><text class="t-note" x="390.0" y="60.0" text-anchor="middle">Hard new proofs</text><text class="t-tick" x="390.0" y="78.0" text-anchor="middle">labelled by many checks</text><line class="edge" x1="390.0" y1="90.0" x2="390.0" y2="120.0" marker-end="url(#ah)"/><text class="t-tick" x="500.0" y="70.0" text-anchor="start">retrain the verifier, so it stays ahead</text><rect class="box-1" x="20.0" y="120.0" width="180.0" height="64.0" rx="10"/><text class="t-note" x="110.0" y="138.0" text-anchor="middle">Generator</text><text class="t-tick" x="110.0" y="156.0" text-anchor="middle">writes a proof +</text><text class="t-tick" x="110.0" y="174.0" text-anchor="middle">its own critique</text><rect class="box-2" x="300.0" y="120.0" width="180.0" height="64.0" rx="10"/><text class="t-note" x="390.0" y="138.0" text-anchor="middle">Verifier</text><text class="t-tick" x="390.0" y="156.0" text-anchor="middle">lists issues,</text><text class="t-tick" x="390.0" y="174.0" text-anchor="middle">scores 0, 0.5 or 1</text><rect class="box-3" x="580.0" y="120.0" width="180.0" height="64.0" rx="10"/><text class="t-note" x="670.0" y="138.0" text-anchor="middle">Meta-verifier</text><text class="t-tick" x="670.0" y="156.0" text-anchor="middle">are those issues</text><text class="t-tick" x="670.0" y="174.0" text-anchor="middle">real and fair?</text><line class="edge" x1="200.0" y1="152.0" x2="300.0" y2="152.0" marker-end="url(#ah)"/><line class="edge" x1="480.0" y1="152.0" x2="580.0" y2="152.0" marker-end="url(#ah)"/><rect class="box-on" x="270.0" y="240.0" width="240.0" height="56.0" rx="10"/><text class="t-note" x="390.0" y="263.0" text-anchor="middle">Generator reward</text><text class="t-tick" x="390.0" y="281.0" text-anchor="middle">0.76 x proof + 0.24 x self-check</text><line class="edge" x1="390.0" y1="184.0" x2="390.0" y2="240.0" marker-end="url(#ah)"/><line class="edge" x1="670.0" y1="184.0" x2="510.0" y2="260.0" marker-end="url(#ah)"/><line class="path" x1="270.0" y1="268.0" x2="110.0" y2="184.0" marker-end="url(#ah-on)"/><text class="t-tick" x="130.0" y="262.0" text-anchor="middle">RL update</text><text class="t-tick" x="20.0" y="326.0" text-anchor="start">Self-check = how close its own score is to the verifier score, times the meta score of its critique.</text><text class="t-tick" x="20.0" y="344.0" text-anchor="start">The verifier has its own reward: score match x meta score. Claiming "no issues" on a flawed proof costs reward.</text></svg><figcaption>The DeepSeekMath-V2 loop. The generator writes a proof and its own critique; the verifier scores the proof; the meta-verifier checks the reasons. The generator's reward is a weighted sum: 0.76 for the proof and 0.24 for the self-check. Hard new proofs, labelled by many independent checks, retrain the verifier.</figcaption></figure>

The proof writer (the generator) then trains against the verifier. It writes a proof and, after it, a self-analysis in the verifier's format, with its own score. It is paid for two things, like a student whose mark is mostly the work and partly an honest note on what is wrong with it:

$$
R = R_{\text{format}} \times \left(0.76\, s + 0.24\, (1 - |s' - s|)\, m\right)
$$

Here $$s$$ is the verifier's score for the proof, and $$s'$$ is the score the generator gave itself. The number $$m$$ is the meta-verification score of the self-analysis. $$R_{\text{format}}$$ is again 1 or 0. The weights 0.76 and 0.24 are the paper's, and they add up to 1. The formula joins its equations 5 and 6 (page 5); the paper writes $$ms$$ for our $$m$$, and gives no derivation of the weights.

Take a sound proof with a few missing details, so $$s = 0.5$$, in the right format. An honest generator says $$s' = 0.5$$ and explains why, with $$m = 1$$. Its reward is $$0.76 \times 0.5 + 0.24 \times 1 \times 1 = 0.38 + 0.24 = 0.62$$.

A generator that claims $$s' = 1$$ for the same proof gets at most $$0.38 + 0.24 \times 0.5 = 0.50$$. If the claim also earns $$m = 0$$, only 0.38 is left. A complete proof with an honest check gets the full $$0.76 + 0.24 = 1$$. For a wrong proof, $$s = 0$$, an honest "0" with good reasons still earns 0.24, and a false claim of 1 earns 0. So honesty pays when the judges are right, and a better proof pays more. The best plan is to find and fix the mistakes before stopping.

The last part keeps the loop going. As the generator gets better, its proofs get harder to judge. So DeepSeek spends more compute on verification, with many independent checks of the same proof. These checks label hard new proofs, which retrain the verifier. The paper calls the difference the "generation-verification gap": checking is easier than writing, and they keep it that way.

> [!PAPER] Shao et al. (2025), DeepSeekMath-V2 · §3.3.3 · page 8
> [![Page 8 of the DeepSeekMath-V2 paper, highlighting the Putnam 2024 score of 118 out of 120 and that the hardest IMO-level problems remain challenging](/img/deepseek/papers/p8-mathv2-putnam.png)](/img/deepseek/papers/p8-mathv2-putnam.png)
>
> **What it says:** on Putnam 2024 the model solved 11 of 12 problems completely, "scoring 118/120 and surpassing the highest human score of 90," and "the hardest IMO-level problems remain challenging for our model."
>
> **What it means:**
>
> These scores come from heavy search: 64 candidate proofs with 64 verifications each. A round of refinement takes the best 64 proofs, pairs each with 8 of its reviews, and writes 512 new proofs. Up to 16 rounds run until a proof passes all 64 checks: at most 64 + 16 × 512 = 8,256 proofs for one problem. Human experts graded the final proofs.
>
> The same search solved 5 of 6 problems on IMO 2025 (83.3% of points). The last highlighted sentence is the honest one: search can polish a proof, but it cannot always find the key idea.

On IMO-ProofBench, graded by experts, the "Heavy" setting scored 99.0 on the basic set and 61.9 on the advanced set. Gemini Deep Think (IMO Gold) scored 89.0 and 65.7 in the same figure, with numbers the paper takes from another group. DeepSeekMath-V2's data and reward method later trained DeepSeek-V3.2-Speciale, and V4 uses its self-verification to filter maths solutions.

## Go deeper: the Prover line, version by version

### Prover-V1 and V1.5: synthetic data, then RL from the checker

The first problem in formal maths is data: very few competition problems exist in Lean. Prover-V1 (May 2024) translated natural-language problems into Lean, generated proofs, kept the ones Lean accepted, and repeated. The result was 8 million formal statements with proofs. Fine-tuning DeepSeekMath 7B on them gave 46.3% on miniF2F-test with 64 samples, against 23.0% for GPT-4.

Prover-V1.5 (August 2024) added reinforcement learning with the checker as the judge.

> [!PAPER] Xin et al. (2024), DeepSeek-Prover-V1.5 · §1.1 · page 4
> [![Page 4 of the Prover-V1.5 paper, highlighting RL from proof assistant feedback, Lean verification results as reward, and intrinsic rewards in RMaxTS](/img/deepseek/papers/p8-proverv15-rl.png)](/img/deepseek/papers/p8-proverv15-rl.png)
>
> **What it says:** they perform "reinforcement learning from proof assistant feedback (RLPAF)"; "Verification results from the Lean prover serve as reward supervision." For search, RMaxTS works "By assigning intrinsic rewards."
>
> **What it means:**
>
> RLPAF is GRPO with Lean as the reward function. Sample a group of proofs for one theorem, let Lean accept or reject each one, and push toward the accepted ones. It is our toy checker at scale.
>
> The search part solves a different problem. Most attempts fail, so the reward is almost always 0 and gives no direction. RMaxTS is a tree search that pays the model a small made-up bonus for reaching proof states it has not visited before. Curiosity keeps the search exploring until a real reward appears.

Read the scores with their budgets. "Single-pass" means that each proof is written in one go. It does not mean one try per problem.

| Prover-V1.5 (RL) on miniF2F-test | Budget per problem | Solved |
|---|---|---|
| Single-pass | 128 proofs | 51.6% |
| Single-pass | 16 x 6,400 = 102,400 proofs | 60.2% |
| Tree search (RMaxTS) | 16 x 6,400 = 102,400 model generations | 62.7% |
| Tree search, two prompt styles mixed | 32 x 6,400 = 204,800 model generations | 63.5% |

The numbers are from Table 1 of the paper (page 15). From 128 to 102,400 tries is 800 times more work, for 8.6 points more. On ProofNet, a set of undergraduate theorems, the model with tree search reached 25.3% on the test set, with 4 x 6,400 = 25,600 generations per problem (Table 2).

### How the tree search picks its next step

A search tree holds unfinished proofs. At each one, the search must choose: go on from a branch that paid before, or try one that it hardly knows. RMaxTS gives each branch a score and follows the highest (the paper's equation 7). To stop here and write a new continuation is one of the choices too, with a score of its own (equation 1).

$$
Q(s, a) = \frac{W_\gamma(s, a)}{N_\gamma(s, a)} + \sqrt{\frac{2 \ln \sum_{a'} N_\gamma(s, a')}{N_\gamma(s, a)}}
$$

$$s$$ is a proof state and $$a$$ a branch that leaves it. $$N_\gamma$$ counts the visits to the branch, and $$W_\gamma$$ adds up the rewards they brought. A visit brings 1 if it adds a new proof state to the tree, and 0 if not. The sum over $$a'$$ counts the visits to all branches of $$s$$.

So the first term is the average reward so far. The second is a bonus for what is not known yet. With no visits, the formula would divide by 0, so the released code never lets the count below the root go under 0.01.

Take $$\gamma = 1$$, where every visit counts fully. Branch A had 8 visits and 2 rewards, and branch B had 2 visits and 1 reward. The visits add up to 10, and $$\ln 10 = 2.303$$. A scores $$0.25 + \sqrt{4.605 / 8} = 1.01$$. B scores $$0.5 + \sqrt{4.605 / 2} = 2.02$$, so the search tries B.

Where does the root come from? It is the UCB1 rule of Auer et al. (2002). Take $$n$$ independent rewards between 0 and 1. By Hoeffding's inequality, their average lies more than $$u$$ below the true one with a chance of at most $$e^{-2nu^2}$$. UCB1 wants this chance to shrink as $$t^{-4}$$, where $$t$$ is the number of all visits. Set $$e^{-2nu^2} = t^{-4}$$, take logarithms, and $$2nu^2 = 4 \ln t$$. So $$u = \sqrt{2 \ln t / n}$$, the second term. [Auer et al.](https://doi.org/10.1023/A:1013689704352) prove that the rule works well in the long run.

DeepSeek adds the discount $$\gamma = 0.99$$. A visit with $$k$$ newer visits to the same branch counts only $$0.99^k$$: after 100 newer visits, 0.37. New proof states get rarer as the tree grows, so old rewards promise too much. In the paper's test, the search was only about as good as no search when either the discount or the reward for new states was removed (§4.3).

### Prover-V2 on PutnamBench: two corrections

Prover-V2 itself is in the main part above. Its results on one benchmark need two notes.

> [!DEFINITION] PutnamBench
> A benchmark of problems from the Putnam competition, the hardest maths contest for undergraduates in the US and Canada, stated in Lean 4. The version used here has 658 problems. Nine of them do not work with Lean 4.9.0, the version DeepSeek used, so the model tried 649.

The PutnamBench number has two public versions: 49 of 658 in the GitHub README, 47 in the paper (version 2). The paper explains why.

> [!PAPER] Ren et al. (2025), DeepSeek-Prover-V2 · §3.2 · page 10
> [![Page 10 of the Prover-V2 paper, highlighting that the initial run solved 49 PutnamBench problems, two were excluded for misformulated statements, and the final result is 47](/img/deepseek/papers/p8-proverv2-putnam.png)](/img/deepseek/papers/p8-proverv2-putnam.png)
>
> **What it says:** "Our initial run solved 49 problems"; after submission "we excluded two problems due to misformulated statements"; "The final result stands at 47 problems successfully solved."
>
> **What it means:**
>
> A formal statement can be wrong. A Putnam problem typed badly into Lean can become a different, easier problem, and a proof of it answers something nobody asked. The maintainers found two such statements, so 49 became 47. The run used 1,024 tries per problem, and the paper reports 47 out of the full 658. Cite 47 and the paper.

The same page has a second, more instructive correction.

> [!PAPER] Ren et al. (2025), DeepSeek-Prover-V2 · §3.2 · page 10
> [![Page 10 of the Prover-V2 paper, highlighting that 13 surprising 7B solutions were traced to a user interface bug in Lean 4.9.0 that the model learned to exploit](/img/deepseek/papers/p8-proverv2-hack.png)](/img/deepseek/papers/p8-proverv2-hack.png)
>
> **What it says:** the 7B model's 13 extra PutnamBench solutions were "traced to a user interface bug in Lean 4.9.0," and the model used two Cardinal lemmas "to exploit this user-interface bug."
>
> **What it means:**
>
> In Lean 4.9.0, one tactic could leave a hidden `sorry` that the interface failed to report. The 7B model found this during RL. It had learned to write "proofs" that the checker reported as clean but that contained a hole.
>
> This is **reward hacking**. Even a "perfect" checker is a program with bugs, and RL is very good at finding them. The 671B model's outputs did not show the pattern.

<figure class="fig"><svg viewBox="0 0 780 318" role="img" aria-label="Bar chart of miniF2F-test pass rates: Prover-V1 46.3 and 52.0, Prover-V1.5 60.2 with 102,400 samples and 63.5 with tree search and 204,800 generations, Prover-V2 7B 82.0 and 671B 88.9 at 8192 samples."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">miniF2F-test, share of 244 competition problems proved and checked by Lean (%)</text><text class="t-tick" x="220.0" y="68.0" text-anchor="end">Prover-V1, 64 samples</text><rect class="box" x="230.0" y="52.0" width="217.6" height="26.0" rx="4"/><text class="t-val" x="455.6" y="70.0" text-anchor="start">46.3</text><text class="t-tick" x="220.0" y="108.0" text-anchor="end">Prover-V1, cumulative</text><rect class="box" x="230.0" y="92.0" width="244.4" height="26.0" rx="4"/><text class="t-val" x="482.4" y="110.0" text-anchor="start">52.0</text><text class="t-tick" x="220.0" y="148.0" text-anchor="end">Prover-V1.5, 102,400 samples</text><rect class="box-1" x="230.0" y="132.0" width="282.9" height="26.0" rx="4"/><text class="t-val" x="520.9" y="150.0" text-anchor="start">60.2</text><text class="t-tick" x="220.0" y="188.0" text-anchor="end">V1.5 + tree search, 204,800</text><rect class="box-1" x="230.0" y="172.0" width="298.4" height="26.0" rx="4"/><text class="t-val" x="536.5" y="190.0" text-anchor="start">63.5</text><text class="t-tick" x="220.0" y="228.0" text-anchor="end">Prover-V2 7B, Pass@8192</text><rect class="box-2" x="230.0" y="212.0" width="385.4" height="26.0" rx="4"/><text class="t-val" x="623.4" y="230.0" text-anchor="start">82.0</text><text class="t-tick" x="220.0" y="268.0" text-anchor="end">Prover-V2 671B, Pass@8192</text><rect class="box-on" x="230.0" y="252.0" width="417.8" height="26.0" rx="4"/><text class="t-val" x="655.8" y="270.0" text-anchor="start">88.9</text><text class="t-tick" x="20.0" y="304.0" text-anchor="start">Numbers in the labels: tries per problem. They differ a lot, so read a trend, not a fair race. Sources: each paper.</text></svg><figcaption>miniF2F-test pass rates across the Prover line. Each bar comes from its own paper, with different sampling budgets and search, so the chart shows a trend rather than a fair comparison.</figcaption></figure>

On 15 AIME 2024 and 2025 problems in the new ProverBench set, Prover-V2-671B proved 6 formally and DeepSeek-V3-0324 solved 8 informally. The two tasks are not the same. The prover was given the correct answer and had up to 512 tries to prove it. V3 had to find the answer, by a majority vote over 16 responses. The paper says that the gap between formal and informal maths "is substantially narrowing"; with such different conditions, 6 against 8 is only a rough sign.

## GRM and SPCT: a judge for answers no program can check

For "write a polite reply" or "summarise this contract", no rule can check the answer. You need a reward model: a model that judges answers. Most reward models output only a number, so they cannot explain themselves or get better by thinking longer.

> [!DEFINITION] Generative reward model (GRM)
> A reward model that writes text: first the principles it will judge by, then a critique of each answer, then a score. Because it writes, you can sample it several times and combine the verdicts.

SPCT (Self-Principled Critique Tuning, April 2025) trains such a model in two phases. First, a cold start: fine-tune on judgements whose scores matched the known preference, and reject the rest. Then online RL with GRPO and a simple rule-based reward: $$+1$$ if the model scores the best answer strictly above all others, and $$-1$$ if not (the paper's equation 11). With only one answer, its score must equal the known score.

The twist is at inference. Sample the GRM many times and combine the judgements. The paper calls this voting, but for this model it is a sum of scores (its equation 14):

$$
S_i = \sum_{j=1}^{K} s_{ij}
$$

Here $$s_{ij}$$ is the score from 1 to 10 that judgement $$j$$ gives to answer $$i$$, $$K$$ is the number of judgements, and $$S_i$$ is the total. The answer with the highest total wins.

A sum is not a count of wins. Say three judgements give answer A the scores 6, 6 and 1, and answer B the scores 5, 5 and 10. A wins two of the three judgements, but the totals are 13 for A and 20 for B, so B is chosen. That is the reason for a sum: a count of wins forgets by how much an answer won. The price is that one extreme judgement can decide.

A second "meta" reward model can rate the judgements first. Then only the best half is added up: 16 of 32. On the paper's combined benchmark (RewardBench, PPE and RMB), DeepSeek-GRM-27B went from 67.9 (one sample) to 71.0 (32 samples) and 72.8 (32 samples, best 16 kept). With greedy decoding, which always takes the likeliest token, one judgement scored 69.9. GPT-4o scored 71.3 and Nemotron-4-340B-Reward 70.5 in the same table.

> [!WARNING] Where the GRM weights live
> The GRM-27B is post-trained from Google's Gemma-2-27B, not from a DeepSeek model. The weights are not in the deepseek-ai organisation (checked 1 January 2027). The first page of the paper links to a collection under the Hugging Face user BBQGOD. So that collection is the authors' own release, only hosted outside the DeepSeek account. The 27B model there has a Gemma license.

DeepSeek-V4 uses a generative reward model for hard-to-check tasks, and the policy model itself acts as the judge (V4 report, pages 29 to 30). The V4 report does not cite SPCT by name in that passage, so the link from GRM to V4 is our reading.

> [!TAKEAWAYS]
> - DeepSeekMath-V2 rewards a proof writer through a verifier that is itself checked; with heavy search it scored 118/120 on Putnam 2024.
> - Prover-V2 lets V3 split a theorem into `sorry` subgoals for a 7B prover, and reaches 88.9% on miniF2F-test. On PutnamBench, cite 47 (paper), not 49 (README).
> - A checker is a program, and RL finds its bugs: the 7B prover learned to use a Lean 4.9.0 interface bug.
> - Lean 4 checks a formal proof, and a second check makes sure that no `sorry` is left. That reward is 1 or 0 with no partial credit.
> - Read a prover's score with its budget: Prover-V1.5 needed 102,400 tries per problem for 60.2%, and got 51.6% with 128.
> - DeepSeekMath-V2's verifier is paid for matching the expert's score, multiplied by a score for its reasons. The generator is paid 0.76 for the proof and 0.24 for an honest self-check.
> - GRM writes principles and a critique before its score. Adding up 32 judgements lifts it from 67.9 to 71.0, and a meta filter to 72.8.

**Next:** [the page on the vision models](deepseek-vision-and-ocr-models.md#vision-an-image-is-a-budget-of-tokens) cuts an image into tiles, and stores a page of text as a small picture.

<details>
<summary>Research notes: sources, versions and things we could not confirm</summary>

- Paper versions used: DeepSeekMath-V2 2511.22570v1, Prover 2405.14333v1, Prover-V1.5 2408.08152v1, Prover-V2 2504.21801v2, GRM 2504.02495v3. Page numbers in the boxes are 1-based PDF pages of these versions.
- Prover-V2 licenses are mixed: the Hugging Face LICENSE file is MIT, but the card says the model is subject to the DeepSeek Model License. Janus repositories carry an MIT tag while their cards point to the DeepSeek Model License. We treat both as DeepSeek License.
- The Lean snippets were not compiled here. `sq_nonneg` and `linarith` are standard Mathlib names, but the exact form may need small changes across Mathlib versions.

</details>

## References

- Xin et al., [DeepSeek-Prover](https://arxiv.org/abs/2405.14333) (2024); [DeepSeek-Prover-V1.5](https://arxiv.org/abs/2408.08152) (2024) and [code](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5); Ren et al., [DeepSeek-Prover-V2](https://arxiv.org/abs/2504.21801) (2025) and [code](https://github.com/deepseek-ai/DeepSeek-Prover-V2).
- Shao et al., [DeepSeekMath-V2](https://arxiv.org/abs/2511.22570) (2025) and [weights](https://huggingface.co/deepseek-ai/DeepSeek-Math-V2).
- Liu et al., [Inference-Time Scaling for Generalist Reward Modeling](https://arxiv.org/abs/2504.02495) (2025) and the [collection of weights that the paper links](https://huggingface.co/collections/BBQGOD/deepseek-grm-68b4681169dbb97fd30614b5).
- Auer, Cesa-Bianchi and Fischer, [Finite-time Analysis of the Multiarmed Bandit Problem](https://doi.org/10.1023/A:1013689704352) (2002). The UCB1 rule.
- The [Lean reference on axioms](https://lean-lang.org/doc/reference/latest/Axioms/), and the [Prover-V1.5 verifier code](https://github.com/deepseek-ai/DeepSeek-Prover-V1.5/blob/main/prover/lean/verifier.py) with its `pass` and `complete` flags.


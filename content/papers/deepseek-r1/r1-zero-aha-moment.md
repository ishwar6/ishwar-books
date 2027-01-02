---
title: "The Aha Moment, Solved by Hand"
description: "R1-Zero wrote Wait in the middle of its algebra. We solve the same problem step by step, find the trap, and ask if the aha moment was new."
part: 4.3
covers: "§2.2.4, Table 3"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, grpo, aha-moment]
---

R1-Zero learned from two simple rewards: a right answer and the right format. Still, [its answers grew long and full of second thoughts](r1-zero-longer-answers.md#reflection-and-new-approaches). This page looks at the most famous of these second thoughts. It also reads the two problems that pure RL left behind, the reason DeepSeek went on to build R1.

## The aha moment {§2.2.4, Table 3}

> [!PAPER] · §2.2.4 · page 8
> [![The Aha Moment paragraph, with intermediate version of the model and allocate more thinking time to a problem by reevaluating its initial approach highlighted](/img/papers/deepseek-r1/p4-aha.png)](/img/papers/deepseek-r1/p4-aha.png)
>
> **What it says:** an "aha moment" occurs in "an intermediate version of the model". In this phase, R1-Zero "learns to allocate more thinking time to a problem by reevaluating its initial approach".
>
> **What it means:**
>
> "Intermediate version" means a checkpoint from the middle of training, not the final model. The authors read its answers and found one where the model stops, says it has found a problem, and starts again.
>
> The key words are "reevaluating its initial approach". Many answers check a number. This one doubts its whole plan. Here is the answer itself.

> [!PAPER] · Table 3 · page 9
> [![Table 3: the question If a > 1, then the sum of the real solutions of sqrt(a - sqrt(a + x)) = x is equal to, and the response that squares both sides, reaches a quartic, then writes Wait, wait. Wait. That's an aha moment I can flag here, and restarts step by step. The aha sentence and reevaluate this step-by-step are highlighted](/img/papers/deepseek-r1/p4-table3.png)](/img/papers/deepseek-r1/p4-table3.png)
>
> **What it says:** the question is "If $$a > 1$$, then the sum of the real solutions of $$\sqrt{a - \sqrt{a + x}} = x$$ is equal to". The model squares twice and reaches $$x^4 - 2ax^2 - x + (a^2 - a) = 0$$. Then: "Wait, wait. Wait. That's an aha moment I can flag here. Let's reevaluate this step-by-step to identify if the correct sum can be ..."
>
> **What it means:**
>
> Read the response as a story. The model starts with the standard move: square both sides to remove a square root. It moves the inner root to one side and squares again. Now it has a polynomial of degree four, a quartic. The dots hide some lines. Then it stops, and the tone changes: "Wait, wait. Wait." It even names what is happening, in words a person would use.
>
> The caption calls this "an anthropomorphic tone": the model talks like a person. Nobody wrote "Wait" into a training example for R1-Zero; it had no supervised reasoning fine-tuning before RL. Its pretraining text surely held some written-out maths, but no one fine-tuned it on reasoning traces. The natural reading is that such tokens led to right answers often enough, and the reward made them more likely. The paper does not test this for the word itself.
>
> The table cuts the answer with "..." at the most interesting moment. It never shows the final answer. So, what was the model working on, and what is the right answer? We can solve it ourselves.

### Solve it yourself

The model's first path hides a trap, and it helps to see it. Here are the steps, with the reason for each.

<figure class="fig"><svg viewBox="0 0 780 290" role="img" aria-label="Six steps to solve the square root equation: square, square again, get a quartic whose four roots sum to zero, factor it into two quadratics, check the four candidates in the first equation, and keep the one root x equals square root of 4a minus 3, minus 1, over 2."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box" x="20.0" y="40.0" width="230.0" height="90.0" rx="10"/><text class="t-title" x="34.0" y="64.0" text-anchor="start">1. square</text><text class="t-mono" x="34.0" y="90.0" text-anchor="start">a - √(a+x) = x²</text><text class="t-note" x="34.0" y="114.0" text-anchor="start">needs x ≥ 0</text><line class="edge" x1="252.0" y1="85.0" x2="268.0" y2="85.0" marker-end="url(#ah)"/><rect class="box" x="270.0" y="40.0" width="230.0" height="90.0" rx="10"/><text class="t-title" x="284.0" y="64.0" text-anchor="start">2. square again</text><text class="t-mono" x="284.0" y="90.0" text-anchor="start">a + x = (a - x²)²</text><text class="t-note" x="284.0" y="114.0" text-anchor="start">needs a - x² ≥ 0</text><line class="edge" x1="502.0" y1="85.0" x2="518.0" y2="85.0" marker-end="url(#ah)"/><rect class="box-2" x="520.0" y="40.0" width="230.0" height="90.0" rx="10"/><text class="t-title" x="534.0" y="64.0" text-anchor="start">3. a quartic</text><text class="t-mono" x="534.0" y="90.0" text-anchor="start">x⁴-2ax²-x+a²-a = 0</text><text class="t-note" x="534.0" y="114.0" text-anchor="start">no x³ term: 4 roots sum to 0</text><rect class="box" x="20.0" y="160.0" width="230.0" height="90.0" rx="10"/><text class="t-title" x="34.0" y="184.0" text-anchor="start">4. factor</text><text class="t-mono" x="34.0" y="210.0" text-anchor="start">(x²+x+1-a)(x²-x-a) = 0</text><text class="t-note" x="34.0" y="234.0" text-anchor="start">four candidates</text><line class="edge" x1="252.0" y1="205.0" x2="268.0" y2="205.0" marker-end="url(#ah)"/><rect class="box" x="270.0" y="160.0" width="230.0" height="90.0" rx="10"/><text class="t-title" x="284.0" y="184.0" text-anchor="start">5. check each</text><text class="t-mono" x="284.0" y="210.0" text-anchor="start">in the first equation</text><text class="t-note" x="284.0" y="234.0" text-anchor="start">only one survives</text><line class="edge" x1="502.0" y1="205.0" x2="518.0" y2="205.0" marker-end="url(#ah)"/><rect class="box-on" x="520.0" y="160.0" width="230.0" height="90.0" rx="10"/><text class="t-title" x="534.0" y="184.0" text-anchor="start">6. answer</text><text class="t-mono" x="534.0" y="210.0" text-anchor="start">x = (√(4a-3) - 1)/2</text><text class="t-note" x="534.0" y="234.0" text-anchor="start">the sum is this one root</text><line class="edge" x1="635.0" y1="132.0" x2="135.0" y2="158.0" marker-end="url(#ah)"/></svg><figcaption>The six steps: square, square again, get a quartic with no x-cubed term, factor it into two quadratics, test the four candidates in the first equation, and keep the one that works: x = (sqrt(4a - 3) - 1) / 2.</figcaption></figure>

**Step 1: square once.** A square root is never negative, so the right side $$x$$ must be at least 0. Squaring gives

$$
a - \sqrt{a + x} = x^2 \quad\Longrightarrow\quad \sqrt{a + x} = a - x^2 .
$$

The left side is again a square root, so we also need $$a - x^2 \ge 0$$.

**Step 2: square again.**

$$
a + x = (a - x^2)^2 = a^2 - 2a x^2 + x^4 \quad\Longrightarrow\quad x^4 - 2a x^2 - x + (a^2 - a) = 0 .
$$

This is the quartic of Table 3. The model got this far.

**Step 3: the trap.** The quartic has no $$x^3$$ term. By Vieta's rule, the four roots of $$x^4 + c_3 x^3 + \dots = 0$$ add up to $$-c_3$$.

The rule comes from multiplying out. A quartic with the roots $$r_1, r_2, r_3, r_4$$ is a product of four brackets. To get an $$x^3$$, take $$x$$ from three brackets and $$-r$$ from the fourth, and do this once for each root:

$$
(x - r_1)(x - r_2)(x - r_3)(x - r_4) = x^4 - (r_1 + r_2 + r_3 + r_4)\,x^3 + \dots
$$

Here $$c_3 = 0$$, so the four roots add up to 0. A hurried solver writes "the sum is 0" and stops. That answer is wrong, because squaring adds false roots.

> [!DEFINITION] Extraneous root
> A value that solves an equation you got by squaring, but not the equation you started with. Squaring forgets signs: $$x = -2$$ does not solve $$x = 2$$, but it solves $$x^2 = 4$$. Every root found after squaring must be checked in the first equation.

**Step 4: factor.** The unknown $$x$$ appears with the powers 4, 2 and 1, which is hard. The letter $$a$$ appears only with the powers 2 and 1, which is easy. So read the quartic as a quadratic in $$a$$, and collect its terms:

$$
a^2 - (2x^2 + 1)\,a + (x^4 - x) = 0 .
$$

The quadratic formula needs the discriminant, the part under its square root. It is $$(2x^2 + 1)^2 - 4(x^4 - x) = 4x^4 + 4x^2 + 1 - 4x^4 + 4x = (2x + 1)^2$$, a perfect square. So the root disappears:

$$
a = \frac{(2x^2 + 1) \pm (2x + 1)}{2} \quad\Longrightarrow\quad a = x^2 + x + 1 \ \text{ or } \ a = x^2 - x .
$$

Move everything to one side in each case, and the quartic splits into two quadratics in $$x$$:

$$
(x^2 + x + 1 - a)\,(x^2 - x - a) = 0 .
$$

**Step 5: check the four candidates.** The second factor gives $$x^2 = x + a$$, so $$a - x^2 = -x$$. Step 1 needs $$a - x^2 \ge 0$$, so $$x \le 0$$, and also $$x \ge 0$$. Only $$x = 0$$ is left, and then $$a = 0$$, which breaks $$a > 1$$. Both roots of the second factor are false.

The first factor gives $$x = \frac{-1 \pm \sqrt{4a - 3}}{2}$$. The minus sign gives a negative $$x$$, which is false. The plus sign gives a positive $$x$$, because $$4a - 3 > 1$$ when $$a > 1$$. It also passes the second condition of Step 1: here $$x^2 = a - x - 1$$, so $$a - x^2 = x + 1$$, which is positive.

**Step 6: the answer.** There is exactly one real solution, so the "sum" is that one root:

$$
x = \frac{\sqrt{4a - 3} - 1}{2} .
$$

Check it with $$a = 3$$: $$x = (\sqrt{9} - 1)/2 = 1$$, and $$\sqrt{3 - \sqrt{3 + 1}} = \sqrt{3 - 2} = 1$$. It works.

Now put all four candidates for $$a = 3$$ into the left side of the first equation. This shows what squaring did to each one:

| candidate $$x$$ | $$\sqrt{3 + x}$$ | left side $$\sqrt{3 - \sqrt{3 + x}}$$ | equal to $$x$$? |
|---|---|---|---|
| 1 | 2 | 1 | yes |
| -2 | 1 | 1.4142 | no |
| 2.3028 | 2.3028 | 0.8350 | no |
| -1.3028 | 1.3028 | 1.3028 | no, only the sign is wrong |

The last row is the clearest one. The left side is 1.3028 and $$x$$ is -1.3028. Their squares are equal, so squaring made a false statement true.

The scene shows the same four candidates before and after each squaring:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r4_roots"></div><figcaption>The two sides of the equation for a = 3, as a pair of posts for each candidate. Green pairs are equal. In the first equation only x = 1 works. Squaring once also makes the pair of -1.3028 equal, because the sign is lost. Squaring twice makes all four pairs equal, so the quartic has three false roots.</figcaption></figure>

**A second way to see that there is one solution.** Look at the two sides as curves. When $$x$$ grows, the right side $$x$$ goes up. The left side goes down, because a larger $$x$$ makes the inner root larger, and we subtract it. A falling curve and a rising line can meet at most once.

They do meet. At $$x = 0$$ the left side is $$\sqrt{a - \sqrt{a}}$$, which is above 0 when $$a > 1$$. At $$x = a^2 - a$$ the inner root is $$a$$, so the left side is 0, and the right side is above it. So there is exactly one crossing. This is also why the question says $$a > 1$$.

**Method 1: by hand in Python.** Build the four candidates from the two quadratics, then keep only those that pass the first equation:

```python
def candidates(a):
    """The quartic is a quadratic in a:  a^2 - (2x^2 + 1) a + (x^4 - x) = 0.
    Its discriminant is (2x^2 + 1)^2 - 4(x^4 - x) = 4x^2 + 4x + 1 = (2x + 1)^2, a perfect square, so
    a = x^2 + x + 1  or  a = x^2 - x.  Each one is a quadratic in x with two roots: four candidates in all."""
    out = []
    d1 = 4 * a - 3                                   # x^2 + x + (1 - a) = 0
    if d1 >= 0:
        out += [(-1 + math.sqrt(d1)) / 2, (-1 - math.sqrt(d1)) / 2]
    d2 = 4 * a + 1                                   # x^2 - x - a = 0
    if d2 >= 0:
        out += [(1 + math.sqrt(d2)) / 2, (1 - math.sqrt(d2)) / 2]
    return out


def satisfies_original(a, x):
    """x is a root of the quartic. It solves sqrt(a - sqrt(a + x)) = x if both squarings can be undone:
    x >= 0 undoes the first one, and a - x^2 >= 0 undoes the second."""
    return x >= 0 and a - x * x >= 0
```

Every candidate already solves the quartic, so only the signs are left to check. Each condition undoes one squaring. We do not put $$x$$ into the first equation with rounded numbers. For $$a$$ just above 1, such as 1.00000001, rounding would throw the true root away.

**Method 2: with SymPy and NumPy.** SymPy expands and factors the quartic for any $$a$$, and solves the first equation for $$a = 3$$. `numpy.roots` finds the four roots of the quartic numerically. Then SymPy checks the answer for every $$a > 1$$ by substitution. We write $$a$$ through $$u = \sqrt{4a - 3} - 1 > 0$$, so that every square root becomes a plain expression.

```text
equation: sqrt(a - sqrt(a + x)) = x, with a > 1
after squaring twice (sympy): Eq(a**2 - 2*a*x**2 - a + x**4 - x, 0)
factored (sympy):             Eq((-a + x**2 - x)*(-a + x**2 + x + 1), 0)
sum of the 4 quartic roots (Vieta, minus the x^3 coefficient): 0  <- the tempting wrong answer
a = 3: Method 1 candidates [1.0, -2.0, 2.3028, -1.3028], kept [1.0]
        numpy.roots [2.3028, 1.0, -1.3028, -2.0], sum +0.0000; formula (sqrt(4a-3)-1)/2 = 1.0000
a = 7: Method 1 candidates [2.0, -3.0, 3.1926, -2.1926], kept [2.0]
        numpy.roots [3.1926, 2.0, -2.1926, -3.0], sum -0.0000; formula (sqrt(4a-3)-1)/2 = 2.0000
a = 13: Method 1 candidates [3.0, -4.0, 4.1401, -3.1401], kept [3.0]
        numpy.roots [4.1401, 3.0, -3.1401, -4.0], sum +0.0000; formula (sqrt(4a-3)-1)/2 = 3.0000
a = 2.5: Method 1 candidates [0.8229, -1.8229, 2.1583, -1.1583], kept [0.8229]
        numpy.roots [2.1583, 0.8229, -1.1583, -1.8229], sum -0.0000; formula (sqrt(4a-3)-1)/2 = 0.8229
sympy solve for a = 3: [1]
sympy: a + X = (u + 2)**2/4  so sqrt(a + X) = u/2 + 1 ; a - sqrt(a + X) = u**2/4  so the left side = u/2  and X = u/2
sympy check: left side - X = 0  for every a > 1
answer: the only real solution is x = (sqrt(4a - 3) - 1)/2, so the sum is (sqrt(4a - 3) - 1)/2
```

![Terminal output of r1_part4_aha_math.py: the quartic, its factors, the candidates and the one kept root](/img/papers/deepseek-r1/r1_part4_aha_math-run.png)

Read the lines for $$a = 3$$. The quartic has four real roots: 2.3028, 1, -1.3028 and -2. NumPy says they add up to 0, exactly as Vieta says. Only 1 passes the first equation. The same happens for $$a = 7$$ (kept: 2) and $$a = 13$$ (kept: 3), as the formula says.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="For a equal to 3 the quartic has four roots: 2.3028, 1, minus 1.3028 and minus 2. Only 1 passes the test in the first equation. The four roots sum to 0, but the sum of the real solutions is 1."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">a = 3: four roots of the quartic</text><path class="sk-fbad" d="M30 44L126 44Q138 44 138 56L138 84Q138 96 126 96L30 96Q18 96 18 84L18 56Q18 44 30 44Z"/><path class="sk-lbad" d="M27.8 42.6 C51.1 44.9, 68.5 44.6, 124.3 42.6 M29.4 43.8 C62.5 44.9, 97.8 44.9, 125.9 43.2 M126 44 C133.1 42.6, 137.7 47.7, 138.5 57.7 M126.7 44.6 C136.4 43.5, 138.5 47.7, 138.7 58.2 M138 57.9 C138.6 66.5, 139.2 73.5, 137.6 86 M137.3 56.1 C137.1 64, 138.4 70.3, 138.4 84.9 M138 84 C136.6 91.7, 133.1 95.9, 124.7 98.2 M139.3 84.6 C136.9 90.7, 131.5 97, 123.7 93.7 M126.2 95.5 C92 97.5, 54.4 95.8, 32.2 97.3 M125 97 C103.2 95.6, 79.1 96, 31 95.8 M30 96 C23.6 97.8, 20 91.5, 16.3 82.6 M31.5 94.3 C22.5 98.1, 17 93.1, 20.3 85.2 M17.6 85.7 C20.1 73, 19.7 67.3, 18.4 57.3 M17.5 82.9 C17.4 72.9, 17.9 63.5, 18.3 56.6 M18 56 C18.7 49.7, 22.5 42.4, 31.3 42 M18.8 57.6 C19.5 47.3, 22.8 44.8, 31.6 45.7 M30 44 C30 44, 30 44, 30 44 M30 44 C30 44, 30 44, 30 44"/><text class="sk-t" x="78" y="77.1" font-size="21" text-anchor="middle">2.3028</text><path class="sk-l0" d="M78.9 101.9 C97.9 104, 120.6 110.5, 179.6 129.3 M77.8 99 C116.1 109.2, 153 121.2, 180.4 126.9"/><path class="sk-l0" d="M179.9 128.3 C177.9 128.1, 174.6 129.6, 167.8 131.3 M180.1 128.1 C175.1 129.1, 170.5 130.8, 167.8 131.8"/><path class="sk-l0" d="M179.4 127.9 C177.7 126.7, 176.5 124.4, 170.3 119.3 M180.2 127.9 C177.8 125.6, 176.1 123.7, 170.7 118.8"/><path class="sk-f3" d="M178 44L274 44Q286 44 286 56L286 84Q286 96 274 96L178 96Q166 96 166 84L166 56Q166 44 178 44Z"/><path class="sk-l3" d="M179.6 42.5 C197.7 44.6, 218.4 44.8, 273.2 44.3 M179 45 C201.5 44.1, 224.1 43.8, 273.6 44.3 M274 44 C283.1 45, 286.8 48.1, 288 58 M275.7 43.7 C280 45.3, 284.6 46.7, 288.5 55.1 M287.2 55.8 C286.4 63.4, 285.4 70.3, 287.9 85.9 M287 56.8 C286.2 63.9, 286.1 72, 285.3 83.2 M286 84 C283.9 94, 283.7 95.8, 273.2 96.9 M286.7 85 C284.3 92.1, 283.1 98.4, 275.4 96 M272.4 94.6 C246.9 98.9, 225.5 98.1, 180.2 94.8 M274.9 97 C236.6 97, 200.6 96.1, 177.3 96.3 M178 96 C169.4 94.5, 167.9 93.7, 164 84.9 M179.7 94.6 C172.2 94.9, 163.7 92.3, 163.8 85.8 M165.9 86 C165 73.2, 165 63.3, 168 54.9 M166.2 83.2 C165.4 78.8, 165.6 72, 166.8 55.7 M166 56 C164 47.5, 170.2 45.2, 177.5 45.2 M164.1 54.8 C166.9 47.6, 169.1 45.3, 178.3 41.7 M178 44 C178 44, 178 44, 178 44 M178 44 C178 44, 178 44, 178 44"/><text class="sk-t sk-b" x="226" y="77.1" font-size="21" text-anchor="middle">1</text><path class="sk-l0" d="M226.3 101.7 C230.4 105.8, 238.5 112.8, 260.5 126.6 M225.1 100.2 C235.1 107.9, 243.6 114.2, 260 128"/><path class="sk-l0" d="M259.7 128.2 C257.4 127.3, 255.1 127.9, 247.8 126.5 M259.8 127.8 C256.3 127.7, 252.5 126.6, 247.3 126"/><path class="sk-l0" d="M259.2 127.8 C259.8 124.9, 257.6 123.8, 255.2 115.5 M260 128.3 C258.4 124.5, 257.5 120.8, 256 115.6"/><path class="sk-fbad" d="M326 44L422 44Q434 44 434 56L434 84Q434 96 422 96L326 96Q314 96 314 84L314 56Q314 44 326 44Z"/><path class="sk-lbad" d="M326.9 42.3 C344.3 46.8, 364 43.1, 422.1 46.1 M326.3 44 C357.4 43.6, 386.7 43, 421.2 43.2 M422 44 C428.7 43, 435.9 48.5, 433.2 54 M420.3 42.7 C428.7 42.1, 435.8 45.8, 433.2 57.1 M432 58.2 C434.9 65.9, 432.4 74, 433.8 85.8 M434.6 55.3 C434.7 63.9, 435.2 71.5, 434.5 83.7 M434 84 C435.5 91.9, 429.9 95.7, 421.7 95.7 M434.2 85.4 C431.6 93.5, 429.7 94.6, 422.1 98.2 M423 98.1 C387.1 93.5, 353.9 93.6, 328.1 96.8 M422.7 96.9 C391.4 96.3, 360.6 96.2, 325.9 96.8 M326 96 C319.5 95.5, 315.8 91.6, 316.1 82.9 M328 94.9 C316.9 96.8, 315.4 91.5, 312.4 86.5 M314.3 82 C314.3 79, 314.7 70.5, 313.1 56.9 M314.8 83.5 C314.9 76.9, 314.7 69.3, 313.1 56.9 M314 56 C313.6 49.7, 317.9 43.7, 328.1 44 M313.8 56.3 C314.4 48, 320.5 45.8, 325 42.7 M326 44 C326 44, 326 44, 326 44 M326 44 C326 44, 326 44, 326 44"/><text class="sk-t" x="374" y="77.1" font-size="21" text-anchor="middle">-1.3028</text><path class="sk-l0" d="M373.7 101.6 C368.1 106.4, 361.4 109.5, 341.4 128.3 M374.7 99.2 C362.2 109.5, 350.9 120.1, 339.7 126.9"/><path class="sk-l0" d="M339.4 128.2 C340.3 125.5, 341.2 122.6, 343.8 115.2 M340.4 128.2 C341.4 123.5, 342.9 119.2, 344.4 116.1"/><path class="sk-l0" d="M340.6 127.7 C342.7 127.1, 345.1 126.7, 352.7 126.5 M339.7 127.9 C345.3 127.1, 350.1 126.2, 353.1 126.3"/><path class="sk-fbad" d="M474 44L570 44Q582 44 582 56L582 84Q582 96 570 96L474 96Q462 96 462 84L462 56Q462 44 474 44Z"/><path class="sk-lbad" d="M474.3 42.1 C495.3 42.1, 513.9 43.2, 571 43.4 M473.6 42.9 C494.1 43.1, 513.1 44.4, 571.1 44.3 M570 44 C578.7 45.3, 580.6 49, 582.7 54.3 M569.3 41.8 C577.3 44, 582 50, 583 54 M581.2 56.1 C583.4 62.8, 583.8 70.8, 584.1 85.8 M582.2 56 C580.9 63.8, 582.2 73.3, 581.4 84.2 M582 84 C582.7 89.8, 576.1 95.7, 570.2 94.4 M581.6 85.7 C584.1 89.9, 576.3 95.9, 568.7 95.5 M569.2 97.2 C546.4 94.9, 520.7 95.9, 476.1 94.4 M570.4 96.8 C546.2 97.7, 520.5 96.3, 474.5 95.1 M474 96 C465.3 96.6, 463.7 93.8, 463.7 85.2 M476.2 95.1 C466.6 93.7, 462.1 90.7, 461 82.1 M462.7 82.3 C463.6 74.8, 464.4 70.8, 462.6 54.5 M461.3 83.9 C462.1 75.1, 461.6 68.8, 461.6 56 M462 56 C463.3 47.6, 465.6 42.1, 474.4 42.9 M463.6 57.9 C461.8 48.3, 466.7 46.3, 471.7 43.7 M474 44 C474 44, 474 44, 474 44 M474 44 C474 44, 474 44, 474 44"/><text class="sk-t" x="522" y="77.1" font-size="21" text-anchor="middle">-2</text><path class="sk-l0" d="M521.1 101.4 C501.3 105.7, 480 109.3, 417.9 130 M522 100.3 C498.8 105.1, 476.6 112.1, 419.3 128.1"/><path class="sk-l0" d="M419.2 128.1 C422.3 126.3, 423.6 124.1, 428.7 118.7 M420.1 127.8 C422 125.4, 424.4 123, 428.9 118.5"/><path class="sk-l0" d="M420.3 127.7 C422.1 128.6, 425.7 129.4, 432.7 131 M420.3 128.3 C423.6 129.3, 427.1 130, 432.6 131.3"/><path class="sk-f0" d="M50 134L550 134L372 232L228 232Z"/><path class="sk-l0" d="M49.9 133.2 C150.3 131.7, 249.7 132.3, 550.8 134.5 M49.6 134 C195.6 134.5, 341.1 134, 550.3 133.7 M549.4 133.8 C514.5 152.6, 478.3 170.4, 372 232 M550.8 133.6 C482.3 171.6, 415.4 208.6, 371.4 232.1 M372.2 231 C319.8 232.9, 269.6 232.4, 226.1 230.6 M372.3 232.8 C336.6 233.3, 301.5 233, 227.6 233.1 M227.4 233.5 C157.6 195.1, 87.1 155.6, 51.6 134.3 M227 232.9 C162.7 198.1, 97.1 160.6, 50.1 134.7"/><text class="sk-t" x="300" y="168" font-size="20" text-anchor="middle">test each one in</text><text class="sk-t" x="300" y="196" font-size="20" text-anchor="middle">the first equation</text><path class="sk-l3 sk-thick" d="M298.4 237.2 C297.8 244.5, 300.2 249.3, 298.8 267.4 M299.4 235.3 C299.3 246.6, 298.8 256.9, 299 267"/><path class="sk-l3" d="M300.6 268 C298.7 266.1, 298.2 263.8, 293.4 257.6 M299.9 268.2 C298.1 264.5, 295.6 260.6, 293.1 257.2"/><path class="sk-l3" d="M300.1 267.6 C302 265.9, 302.5 263.9, 307.2 256.9 M300.1 268 C302.6 264.1, 304.5 259.8, 306.7 257.1"/><path class="sk-f3" d="M226 274L374 274Q386 274 386 286L386 320Q386 332 374 332L226 332Q214 332 214 320L214 286Q214 274 226 274Z"/><path class="sk-l3 sk-hatch" d="M216.8 277.2 C216.8 277.2, 216.8 277.2, 216.8 277.2 M216.8 277.2 C216.8 277.2, 216.8 277.2, 216.8 277.2 M218.4 291.5 C220.8 285, 224.1 282.2, 228.7 278.4 M216.9 290.9 C221.2 286.5, 225.6 281.8, 229.3 277.2 M217.8 304.7 C224.3 298, 229.6 289.7, 243 275.4 M217.4 304.5 C221.9 297.2, 227.7 290.4, 240 276 M217.1 319.7 C228.4 300.3, 242.2 288.9, 253.7 278.5 M216 317.3 C227.9 305.2, 239.1 293.7, 253.3 275.7 M219.2 327.8 C239.3 310.4, 257 288.6, 263.4 276.6 M220 328.9 C229.5 318.9, 238.5 305.5, 264.2 277.5 M229.4 328.8 C242.5 316.3, 254.9 303.8, 275.4 278.7 M231.1 329.4 C241.7 318.6, 252.3 306.9, 277.1 277.2 M243.8 329.6 C255.2 314.4, 268.5 302.2, 286.5 278.7 M243.4 330 C258.7 310.2, 275.5 293.2, 289 277.7 M255.8 329.3 C267.4 318.8, 276.2 303.3, 300.9 278.1 M254.1 330.1 C270 313, 283.5 298.2, 299.9 277.7 M267.7 328.5 C281.7 312.9, 294.8 292.9, 313.8 276.8 M266.9 330.5 C277.5 318.6, 287.8 304.8, 311.5 277.1 M276.5 327.6 C295.9 314.2, 311.7 295.3, 324.5 278.6 M279.1 330 C287.8 317.6, 297.9 308.1, 323.7 275.7 M289.4 328.6 C304.9 312.1, 321.2 293.4, 334.9 276.5 M290.4 329.9 C308.4 310.3, 326 289.8, 336.3 276.8 M300.9 329.5 C311.6 318, 324.7 306.6, 349.4 275.7 M301.8 329.1 C317.2 312.1, 333.6 294, 348.3 277.5 M314.2 329.8 C326 316, 339.3 301.4, 358.4 275.9 M315.7 328.9 C329.2 313, 342.8 296.8, 360.1 277.5 M326.5 329 C340.1 314.2, 355.6 296.7, 370.1 276.1 M325.7 328.9 C341.8 311.1, 357.4 293.2, 371.6 276 M336.5 328.4 C353.3 309.3, 371.1 288.6, 384.5 279.7 M339 330.5 C349.9 317, 360.6 302.9, 383.6 276.7 M351.9 330 C361.2 315.6, 371.6 304.2, 384.4 292.8 M349.9 329.7 C359.3 321.4, 367.4 311.3, 383.4 291 M361.8 329.2 C372.7 321.6, 377.9 309.7, 382.3 303.8 M362.3 329.9 C368.2 322.7, 373.2 316.8, 384.9 305.3 M374.6 327.9 C377.8 324.3, 379.8 320.4, 383.9 318.6 M374.8 328.9 C376.6 325.3, 380 322.7, 383.5 319.5"/><path class="sk-l3" d="M223.8 275.1 C256.8 271.1, 283.4 274.4, 373.8 275.1 M226.9 274.4 C284.1 275.5, 343.1 275.6, 374.8 274.1 M374 274 C380.7 275.1, 387.1 278.8, 385.8 286.2 M374.5 274.1 C384.1 274.4, 385.5 279.2, 386.1 287.2 M388 287 C385.8 294.8, 388.2 300.5, 386.7 321.5 M386.3 285.4 C386.8 296.1, 385.3 304.9, 386.4 320.2 M386 320 C387.2 328.9, 380.4 333.7, 375.3 334.1 M384.4 320.4 C384.1 330.3, 379.6 333.6, 372.2 330.3 M372.4 332.3 C337.4 331.6, 297.3 329.1, 228.1 330.4 M373.3 332.7 C320 332.6, 264.4 332, 226.6 332.3 M226 332 C217.7 332.7, 215.4 328.2, 213.9 321 M225.4 331.8 C217.4 332.7, 212.4 329.9, 215.6 322.2 M214.4 320.2 C216.2 308.5, 214.6 298.8, 213.6 284.6 M213.1 318.9 C213.9 310.7, 213.7 300.9, 214.1 285 M214 286 C214.6 278.2, 218 274.1, 224.6 272.4 M215 285.8 C212.5 277.7, 218.7 274.8, 224.6 273.4 M226 274 C226 274, 226 274, 226 274 M226 274 C226 274, 226 274, 226 274"/><text class="sk-t sk-b" x="300" y="310.8" font-size="23" text-anchor="middle">x = 1</text><text class="sk-t sk-cbad" x="108" y="300" font-size="20" text-anchor="middle">three are</text><text class="sk-t sk-cbad" x="108" y="326" font-size="20" text-anchor="middle">false</text><text class="sk-t sk-c3" x="492" y="300" font-size="20" text-anchor="middle">only one</text><text class="sk-t sk-c3" x="492" y="326" font-size="20" text-anchor="middle">passes</text><text class="sk-t" x="300" y="380" font-size="20" text-anchor="middle">Sum of all four roots: 0 (the trap).</text><text class="sk-t sk-b" x="300" y="410" font-size="20" text-anchor="middle">Sum of the real solutions: 1.</text></svg><figcaption>In short: for a = 3 the quartic has four roots, 2.3028, 1, -1.3028 and -2. They sum to 0. Only 1 passes the test in the first equation, so the sum of the real solutions is 1.</figcaption></figure>

The last SymPy line shows that the left side minus our answer is 0 for every $$a > 1$$. So the right answer is $$\frac{\sqrt{4a - 3} - 1}{2}$$, and "0" was the trap.

Was this trap the reason for the "Wait"? The paper does not say so. After the quartic come dots, and then the "Wait". The model starts again from the first equation, squares once and isolates the inner root. The excerpt ends as it thinks about squaring again.

It does not show the model using Vieta, writing a sum of 0, or finding the false roots. All we can say is this: squaring leads to a tidy quartic with an easy wrong sum. Some lines after it, the model chose to go back to the start.

We do not know how the answer ended, because the table cuts it. Doubt at that point was a good idea.

### A real "Wait" from our run

Here is one real "Wait" from the distill on our MATH-500 problems, copied from its output:

```text
== a real "Wait" (distill, problem 20: 'Evaluate $(1+2i)6-3i$.', sample 2, 1579 tokens, final answer '6 + 9i', correct True)
Another thought: if I were to write this out in terms of real and imaginary parts, the expression is (1*6 - 2i*6) - 3i, which is (6 - 12i) - 3i. Wait, hold on, that's a different approach. Is that correct?

Wait, no, that's not right. Because when you have (1 + 2i)*6, it's 6*(1) + 6*(2i) = 6 + 12i. Then subtracting 3i, so 6 + 12i - 3i. So, that's 6 + (12i - 3i) = 6 + 9i. But if I distribute the multiplication first, maybe I can see another way. Let's think about it: 1*6 is 6, 2i*6 is 12i, so that's 6 + 12i. Then subtract 3i, so 6 + 12i - 3i is 6 + 9i.
```

The problem is one line: evaluate $$(1+2i)6 - 3i$$. The model already had the right answer, $$6 + 9i$$, a few paragraphs earlier. Here it tries "another thought" and makes a sign error: it writes $$(1 \cdot 6 - 2i \cdot 6)$$ where a plus belongs. The next sentence doubts the step. The one after rejects it ("that's not right") and redoes the product.

That is reflection in miniature: an error, a doubt, a repair. It also shows the cost. This answer used 1,579 tokens for a sum a person does in one line. Here the habit also ran on an easy problem.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A loop of four boxes: the step with a wrong sign, the doubt, the rejection and the repaired product. The repair leads out to the answer 6 plus 9i."><text class="sk-t sk-b" x="300" y="30" font-size="22" text-anchor="middle">write, doubt, reject, repair</text><path class="sk-fbad" d="M36 56L248 56Q260 56 260 68L260 130Q260 142 248 142L36 142Q24 142 24 130L24 68Q24 56 36 56Z"/><path class="sk-lbad" d="M34.1 54.8 C80.1 57.6, 120.9 57.3, 246.5 54.8 M35.5 55.9 C109.2 58.1, 184.8 58.1, 247.9 55.3 M248 56 C255.1 54.6, 259.7 59.7, 260.5 69.7 M248.7 56.6 C258.4 55.5, 260.5 59.7, 260.7 70.2 M260 69.9 C260.8 89, 261.4 106.5, 259.6 132 M259.3 68.1 C258.8 85.1, 260 100.5, 260.4 130.9 M260 130 C258.6 137.7, 255.1 141.9, 246.7 144.2 M261.3 130.6 C258.9 136.7, 253.5 143, 245.7 139.7 M248.1 141.6 C171.5 144.1, 91.8 142.6, 37.9 143.1 M247.1 142.9 C197 141.2, 145 141.6, 36.9 141.8 M36 142 C29.6 143.8, 26 137.5, 22.3 128.6 M37.5 140.3 C28.5 144.1, 23 139.1, 26.3 131.2 M23.6 131.7 C26.1 107.7, 25.7 90.7, 24.4 69.3 M23.5 128.9 C23.1 106.3, 23.6 84.4, 24.3 68.6 M24 68 C24.7 61.7, 28.5 54.4, 37.3 54 M24.8 69.6 C25.5 59.3, 28.8 56.8, 37.6 57.7 M36 56 C36 56, 36 56, 36 56 M36 56 C36 56, 36 56, 36 56"/><text class="sk-t sk-b" x="142" y="93" font-size="20" text-anchor="middle">(6 - 12i) - 3i</text><text class="sk-t sk-cq" x="142" y="118.6" font-size="19.5" text-anchor="middle">the sign is wrong</text><path class="sk-f2" d="M352 56L564 56Q576 56 576 68L576 130Q576 142 564 142L352 142Q340 142 340 130L340 68Q340 56 352 56Z"/><path class="sk-l2" d="M352.8 57.7 C393.9 53.8, 438.3 54.6, 563.7 57.1 M351.8 55.1 C431.1 54.4, 508.9 55.8, 564.3 55.1 M564 56 C573.8 54.1, 576 58.7, 576.9 66.5 M563.8 56.4 C570.8 57.2, 574.8 60.7, 577.1 69.4 M576.3 66.1 C574.8 83.3, 576.1 98.1, 574 132 M576.3 68.3 C576.2 82.1, 575.4 94.4, 575 129.9 M576 130 C576.7 136, 570.6 144.1, 562.8 141.7 M577.1 128.5 C577.3 138.3, 571.7 142.1, 563.9 144 M562.8 142.3 C481.8 141.2, 398.5 142.8, 353.9 143.5 M564.5 142.9 C505.9 142.2, 445.8 141.7, 352 141.9 M352 142 C346.1 141.9, 342 135.9, 341.5 128.1 M350.3 140.4 C344.9 143.3, 339.9 138.9, 338.6 128.8 M338.6 128.5 C339.8 112.6, 340.6 92.9, 340.8 69.8 M340.2 129.5 C339.8 112.2, 339.1 95.4, 339.9 67.2 M340 68 C341.1 57.8, 345.6 55.1, 350.6 55.9 M341.2 68.9 C341.4 58.1, 343.1 54.4, 352 55.5 M352 56 C352 56, 352 56, 352 56 M352 56 C352 56, 352 56, 352 56"/><text class="sk-t sk-b" x="458" y="93" font-size="20" text-anchor="middle">"Wait, hold on"</text><text class="sk-t sk-cq" x="458" y="118.6" font-size="19.5" text-anchor="middle">a doubt</text><path class="sk-f2" d="M352 214L564 214Q576 214 576 226L576 288Q576 300 564 300L352 300Q340 300 340 288L340 226Q340 214 352 214Z"/><path class="sk-l2" d="M351.7 214.7 C395.5 213, 435.8 214.8, 564.8 213.5 M352.2 214.4 C435.1 213.6, 519 214.5, 564.8 214.8 M564 214 C572.1 216, 576.3 220.1, 577.3 225.7 M563 214.1 C572.2 211.9, 578.1 219.7, 577.6 226.7 M576.6 224.7 C577.2 248.1, 574.8 272.5, 576.8 290 M575 226.5 C576 249.5, 575.4 273.3, 575.9 286.9 M576 288 C574.3 296.8, 570.2 299.8, 562.9 301.6 M577 288.8 C574.6 297.9, 573.9 299.2, 566.1 301.3 M565.3 301.1 C518.5 301.1, 473.9 301.9, 353.9 298.1 M564 300.9 C498.7 299.2, 432.6 299.9, 351.2 300.1 M352 300 C342.3 298, 342 296.6, 340.4 290 M351.4 298.4 C345.4 300.5, 340.8 296.7, 340.1 289.5 M341.9 287.7 C337.6 271.2, 339.6 257.5, 341.2 223.9 M340.9 288.2 C340.5 263.8, 340.8 239.7, 339.5 226.1 M340 226 C341.5 216.4, 342.2 213.8, 352.4 215.8 M341.7 226.2 C341.2 220, 346.5 215.1, 350.4 216.2 M352 214 C352 214, 352 214, 352 214 M352 214 C352 214, 352 214, 352 214"/><text class="sk-t sk-b" x="458" y="251" font-size="20" text-anchor="middle">"that's not right"</text><text class="sk-t sk-cq" x="458" y="276.6" font-size="19.5" text-anchor="middle">the step is rejected</text><path class="sk-f3" d="M36 214L248 214Q260 214 260 226L260 288Q260 300 248 300L36 300Q24 300 24 288L24 226Q24 214 36 214Z"/><path class="sk-l3 sk-hatch" d="M27 217 C27 217, 27 217, 27 217 M27 217 C27 217, 27 217, 27 217 M28.7 230.1 C30.1 227.1, 33.9 221, 38.4 215.5 M27.6 230.5 C30 226, 33.9 224.5, 38.8 217.7 M28.9 244.1 C34.7 237.4, 40.2 231.1, 51.8 215.5 M26.2 244.5 C35.4 233.9, 46.4 223.3, 51.7 217.3 M25.9 256.8 C40.6 244.9, 49.4 229.4, 61.4 219 M26 257.2 C38 246.1, 49.7 233.5, 62.7 216.9 M29.4 271.3 C41.9 255.4, 56.3 241.5, 76.3 216.3 M27.3 270.6 C41.6 255.3, 57.5 235.8, 74.3 218.2 M25.7 284 C49.5 258.4, 75.2 229.1, 87.1 215.8 M26.7 285.8 C41 268.7, 55.7 251.6, 85.8 216.6 M28.6 298 C45.8 276.8, 66.2 251.4, 98 218.4 M28.6 296.6 C46.3 276.8, 63.1 255.5, 99.3 217.5 M40.2 297.8 C54.9 280.4, 69.4 263.7, 111.6 216.3 M40 297.8 C64 270.6, 87.7 243.5, 110.2 216.7 M54 300.1 C77.2 268.9, 100.8 241.2, 123.3 214.9 M52.2 298.9 C76 271.2, 100.5 243, 121.8 216.9 M66 297 C81.5 278.2, 94.6 263.1, 132.7 219 M63.8 298.7 C91.9 266.4, 120.2 233, 133.3 217.7 M74.1 299.9 C96.3 273.3, 117.4 248.5, 144.9 215.7 M76.6 298.1 C92.9 278.1, 108.1 259.4, 146.3 217.8 M90 298.9 C105 281.5, 119.7 261.4, 156.7 217.5 M87.9 297.9 C106.4 274.7, 127.5 251.8, 158.4 217 M102.2 297.4 C114.9 282.3, 131.9 261.5, 170.7 218.8 M100.9 298.2 C119.6 274.5, 138.9 254.2, 169.3 217 M109.5 299 C140 268.4, 166.9 236.6, 180.8 217.6 M110.7 298.8 C137.6 267.1, 162.6 237.2, 182.3 217.1 M122.6 298.3 C149.5 267.9, 180.2 234.1, 192 215.6 M123.8 297.5 C142 274.1, 162.2 252.7, 194 216.5 M136.5 298.7 C152.1 279.5, 170.8 257.1, 204.2 218.1 M135.9 298.5 C153.2 277.4, 172.3 256.9, 205.5 217.2 M145.5 298.7 C163.7 280.9, 182.3 258.9, 215.9 215.9 M147.7 297.5 C174.3 265.2, 201.3 234.8, 218.1 217 M158.7 296.6 C181.9 271.5, 203.4 247.8, 229.9 216.7 M159.1 297.8 C183.9 268.7, 206.4 241.7, 230.4 217.1 M171.6 298.9 C184.7 282.1, 198.8 263.6, 242.7 217.8 M170.1 298.9 C195.5 268, 221.1 238.9, 242.5 217.2 M180.9 299.1 C198.2 279.3, 216.6 260.1, 251.9 214.8 M183.2 297.7 C207.8 268.5, 235 238.5, 254.6 215.6 M197 298.1 C207.7 279.9, 221.7 265.3, 260.1 222.2 M194.7 298.6 C214.1 275.5, 233 251.8, 261.2 221.4 M205.5 296.7 C219 282.5, 236 264.8, 263.5 233.6 M207.3 299 C223.8 279, 237.6 262.9, 261.9 235 M218.1 298.9 C230.8 284.3, 240.4 271.3, 260.8 248.2 M218.7 298.4 C233.6 280, 248.5 263.5, 260.8 248.2 M232.1 298.7 C242.3 283.9, 254.9 270.2, 263.6 261.7 M231.5 297.6 C236.2 289.4, 244.1 282.7, 261.3 262.3 M241.6 296.6 C247.7 294.2, 250.8 287.6, 260.7 276.1 M243.5 299.1 C248.5 289.6, 255.4 282.8, 260.9 275.9 M255.4 297.1 C256.4 294.6, 259.3 291.4, 262.7 288.7 M254.4 298.4 C256.4 295.8, 258.1 293.3, 261.4 290.4"/><path class="sk-l3" d="M37.4 212.6 C78.9 214.2, 122.6 214.4, 247.3 214.3 M36.8 214.9 C86.6 213.1, 136.5 212.8, 247.6 214.3 M248 214 C257.1 215, 260.8 218.1, 262 228 M249.7 213.7 C254 215.3, 258.6 216.7, 262.5 225.1 M261.2 225.8 C260 241.1, 259.1 255.8, 261.9 289.9 M261 226.8 C260.6 243.4, 260.4 261, 259.3 287.2 M260 288 C257.9 298, 257.7 299.8, 247.2 300.9 M260.7 289 C258.3 296.1, 257.1 302.4, 249.4 300 M246.6 298.8 C191.1 303.9, 139.2 303.2, 37.9 299 M248.8 300.8 C166.5 301, 86.4 300.2, 35.4 300.3 M36 300 C27.4 298.5, 25.9 297.7, 22 288.9 M37.7 298.6 C30.2 298.9, 21.7 296.3, 21.8 289.8 M23.9 290 C23.1 264.3, 23.1 241.5, 26 224.9 M24.2 287.2 C23.7 275.7, 23.9 261.8, 24.8 225.7 M24 226 C22 217.5, 28.2 215.2, 35.5 215.2 M22.1 224.8 C24.9 217.6, 27.1 215.3, 36.3 211.7 M36 214 C36 214, 36 214, 36 214 M36 214 C36 214, 36 214, 36 214"/><text class="sk-t sk-b" x="142" y="251" font-size="20" text-anchor="middle">6 + 12i - 3i</text><text class="sk-t sk-cq" x="142" y="276.6" font-size="19.5" text-anchor="middle">the product again</text><path class="sk-l0 sk-thick" d="M266.3 100.7 C277.6 99.5, 292.4 100.9, 334.5 97.6 M265.1 99.2 C283.7 99.7, 300.9 98.8, 334 99"/><path class="sk-l0" d="M333.7 99.2 C331.7 100, 329.8 102.3, 323.5 106.1 M333.8 98.8 C330.7 101.1, 327.4 102.4, 323 105.6"/><path class="sk-l0" d="M333.2 98.8 C332.4 97, 328.9 97, 322.4 92.1 M334 99.3 C330.3 97.1, 327.4 95.1, 323.2 92.1"/><path class="sk-l0 sk-thick" d="M458.9 146.3 C456.8 161.6, 457.2 169.9, 458.1 210.1 M458.3 148 C459.1 167.4, 457.7 186.1, 457.2 207.2"/><path class="sk-l0" d="M457.9 208.6 C457 206, 455.7 202.9, 451.8 197 M458.2 207.7 C455.8 204.2, 453.6 200.7, 451.2 196.5"/><path class="sk-l0" d="M457.4 208.2 C458.8 205.7, 460.1 203, 464.1 196.3 M458.4 208.2 C460.2 203.9, 462.6 200, 464.8 197.2"/><path class="sk-l0 sk-thick" d="M335.6 256.3 C320.7 256.4, 306.7 256.3, 265.7 258.2 M333.3 256.7 C308.9 257.3, 282.3 257, 266.6 257.6"/><path class="sk-l0" d="M266.1 256.3 C269 254.9, 271 254, 277.5 250.1 M265.9 256.6 C268.4 255.4, 270.5 254.5, 277.5 250.4"/><path class="sk-l0" d="M265.7 257.5 C268.1 258.9, 270 259.5, 276.4 264.4 M266 257.1 C268.5 258.3, 271.4 260, 276.9 263.7"/><path class="sk-l3 sk-thick" d="M139.8 306.3 C143.7 314.1, 142.5 320.8, 141.3 344.3 M142.4 305.5 C140.8 314.4, 141.4 323.9, 141.8 343.8"/><path class="sk-l3" d="M142.3 343.7 C140.2 341.6, 139.9 339.5, 135.5 332.3 M142.3 344.3 C140.5 341.4, 138.7 338.2, 135.4 332.7"/><path class="sk-l3" d="M141.9 343.3 C143.5 341.3, 144.3 339.6, 149.4 333.3 M141.6 344 C143.9 341, 145.8 337.4, 149 332.6"/><path class="sk-f3" d="M36 350L248 350Q260 350 260 362L260 396Q260 408 248 408L36 408Q24 408 24 396L24 362Q24 350 36 350Z"/><path class="sk-l3" d="M34.6 351.1 C76.8 352.2, 121.4 350.8, 247 349.4 M35.5 349.4 C101.8 352.1, 167.6 352.4, 247.1 349.1 M248 350 C257 348.8, 260 354.4, 258.2 361.8 M247.5 351.1 C257.4 348.5, 261.4 356.1, 258.3 361.2 M260.8 360.6 C259.2 374.4, 258.7 385.1, 258.4 397.6 M260.8 362.9 C260.4 369.9, 260.4 379, 259.2 395.7 M260 396 C262 402.5, 256.2 409.8, 248.8 407 M259 396 C258.7 404.9, 255 408.3, 247.6 409.1 M248.2 409 C171 405.5, 94.5 406.4, 37.9 408.7 M247.6 408.7 C198.9 406.6, 149.8 407.2, 36 407.8 M36 408 C30 407.7, 25.5 402, 24.2 394.7 M35.2 407.5 C25.7 406.8, 23.7 401.6, 25 397.5 M24.1 395.8 C24.9 384.6, 22.9 375, 22.1 363 M24.6 396.8 C23.8 388.8, 23.9 380.1, 23.6 361.9 M24 362 C23 351.9, 28.3 351.7, 36.3 349.6 M23.3 360.3 C23.1 353.4, 30.4 350.4, 35.9 348.4 M36 350 C36 350, 36 350, 36 350 M36 350 C36 350, 36 350, 36 350"/><text class="sk-t sk-b" x="142" y="387.2" font-size="24" text-anchor="middle">6 + 9i</text><text class="sk-t" x="458" y="374" font-size="20" text-anchor="middle">1,579 tokens for</text><text class="sk-t" x="458" y="400" font-size="20" text-anchor="middle">a one-line sum</text></svg><figcaption>In short: reflection as a loop, with the real lines of our run. The model writes a step with a wrong sign, doubts it, rejects it, and does the product again. The answer 6 + 9i comes out right, after 1,579 tokens.</figcaption></figure>

> [!PAPER] · §2.2.4 · page 8
> [![The second Aha Moment paragraph, with we simply provide it with the right incentives highlighted](/img/papers/deepseek-r1/p4-aha-incentives.png)](/img/papers/deepseek-r1/p4-aha-incentives.png)
>
> **What it says:** "rather than explicitly teaching the model on how to solve a problem, we simply provide it with the right incentives, and it autonomously develops advanced problem-solving strategies."
>
> **What it means:**
>
> This is the lesson the authors draw. Supervised learning tells the model what to write. R1-Zero gets rewards for a right answer and for the format. Neither reward says how to solve the problem. If a habit helps, the habit can grow.
>
> The sentence is strong, and the next section asks how strong. "Develops" can mean two things. It can mean the model invented the habit. Or it can mean the habit was already there, rarely used, and the reward made it common. The evidence after the paper points more to the second.

### Was the aha moment new?

In the months after the paper, several groups studied R1-Zero-style training in the open. The most direct test came from Sea AI Lab.

> [!PAPER] Liu et al. (2025), Understanding R1-Zero-Like Training · §2.3 · page 4
> [![Section 2.3 of Liu et al., Aha Moment Already Appears in Base Models Including DeepSeek-V3-Base, with already exhibit self-reflection keywords, DeepSeek-V3-Base also generates a decent amount of self-reflections and not positively correlated with higher accuracy highlighted](/img/papers/deepseek-r1/p4-liu-aha.png)](/img/papers/deepseek-r1/p4-liu-aha.png)
>
> **What it says:** earlier studies suggested "there may not be Aha moment" in open replications, because the base models "already exhibit self-reflection keywords". Liu et al. ran DeepSeek-V3-Base itself on the 500 MATH questions with the R1 template: "DeepSeek-V3-Base also generates a decent amount of self-reflections". In R1-Zero, self-reflection is more frequent, but "not positively correlated with higher accuracy".
>
> **What it means:**
>
> This is the base model of R1-Zero, before any RL. It already writes "wait" and even "aha" sometimes. So RL did not invent reflection. It found it in the base model and made it more common.
>
> Liu et al. count with strict phrases such as "double-check" and a language-model check. They leave out "wait", because it gives many false hits. So their counts and DeepSeek's 5- to 7-fold rise do not measure the same thing.
>
> The second finding is more surprising. In R1-Zero's answers, reflection did not reliably mean more right answers. Is that only because hard problems cause more reflection? No: Liu et al. sampled 100 answers to each chosen question. Then they compared answers with and without reflection to the same question (their Appendix F).
>
> In nearly half of the comparisons, reflection did not go with higher accuracy. This still shows no cause. A try that is going badly may be the one that starts to doubt itself.
>
> So the fair statement is this. Pure RL with rewards for the answer and the format made reflection and long thinking common, and the scores rose with them. Whether RL created the ability, or only brought out an ability the base model had, is not settled by the paper. The evidence so far points to the second.

Our small run adds one data point. With the R1-Zero template, temperature 0.6 and 2,048 tokens, the base model Qwen2.5-Math-1.5B wrote "wait" in none of 160 answers. The distill wrote it in 159. Liu et al. report some self-reflection for Qwen2.5-Math-1.5B too, counted over 500 questions and several temperatures, with keywords and a language-model check.

And our base model did check its work at times without these words. On problem 244, one answer writes "Verify the solution" and works out the missing angle. So these counts show who uses the word "wait", not how often a model really reflects.

## Drawback of DeepSeek-R1-Zero {§2.2.4}

> [!PAPER] · §2.2.4 · page 9
> [![The Drawback of DeepSeek-R1-Zero paragraph, with poor readability and language mixing highlighted](/img/papers/deepseek-r1/p4-drawback.png)](/img/papers/deepseek-r1/p4-drawback.png)
>
> **What it says:** R1-Zero "struggles with challenges like poor readability, and language mixing". To make the reasoning readable, the authors build DeepSeek-R1, which uses "RL with human-friendly cold-start data".
>
> **What it means:**
>
> The reward checks two things: the final answer and the tags. It does not read the thinking in between. So the thinking can be messy and still earn full reward. Nothing pushes it to be clear, short or in one language.
>
> Think of scratch paper in an exam. Nobody grades it, so you write half sentences, arrows and crossed-out sums. R1-Zero's thinking is scratch paper written by a model that saw Chinese and English in pre-training. If a Chinese word is the likely next token in the middle of an English sentence, nothing stops it.

> [!DEFINITION] Language mixing
> Switching between languages inside one answer, for example an English question and a chain of thought that moves between English and Chinese. The final answer can still be right. The problem is for the person who reads the thinking.

> [!PAPER] · §2.3.1 · page 10
> [![The Readability bullet of section 2.3.1, with often not suitable, mix multiple languages and lack markdown formatting highlighted](/img/papers/deepseek-r1/p4-readability.png)](/img/papers/deepseek-r1/p4-readability.png)
>
> **What it says:** "A key limitation of DeepSeek-R1-Zero is that its content is often not suitable for reading. Responses may mix multiple languages or lack markdown formatting to highlight answers for users."
>
> **What it means:**
>
> Readability is the reason DeepSeek-R1 exists. A model that thinks well but cannot be read is a research result, not a product. Users want to follow the reasoning, check it and trust it.
>
> The fix comes in two parts, both in [Part 5](part-5-the-r1-pipeline.md). First, a few thousand readable long answers are used to fine-tune the base model before RL (the "cold start"). Second, a language consistency reward is added during RL: the share of words in the target language.

We looked for language mixing in our run: 0 of 160 answers from either model contain a Chinese, Japanese or Korean character. This check would miss a mix of two languages with the same alphabet. The result is no surprise. The distill learned from the 800k examples, and for those the authors "filtered out chain-of-thought with mixed languages" (page 10). The base model had no RL, and it was given English questions.

Why did R1-Zero mix? Two causes are likely: its base model learned several languages, and no reward checked the language of the thinking. In a later test on a 7B model, DeepSeek added such a reward, and the language stayed consistent ([Part 5](r1-reasoning-rl-and-rejection-sampling.md)). Our run cannot reproduce the mixing.

> [!TAKEAWAYS]
> - The "aha moment" is one answer from a checkpoint in the middle of training. The model reaches a quartic, writes "Wait, wait. Wait.", and starts again. The table cuts the answer before its end.
> - The question holds a real trap, though the excerpt does not show the model falling into it. The quartic's four roots sum to 0, but only one root, $$(\sqrt{4a - 3} - 1)/2$$, solves the first equation.
> - Squaring forgets signs. Every root found after squaring must be checked in the first equation.
> - In our run, one "Wait" repaired a sign error, at a cost of 1,579 tokens for a one-line sum.
> - The base model already reflected sometimes, before any RL (Liu et al.). RL made the habit common; the paper does not show that RL created it.
> - R1-Zero's thinking can be hard to read and can mix languages. Its base model knows several languages, and no reward checked the language or the style of the thinking.

**Next:** [Part 5, the R1 pipeline](part-5-the-r1-pipeline.md). Four stages aim to keep the skill of R1-Zero and to make its thinking more readable.

## The paper and the code

[Paper, v1 of January 2025](https://arxiv.org/abs/2501.12948v1) · [Long version, v2](https://arxiv.org/abs/2501.12948v2) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our scripts for this part](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)

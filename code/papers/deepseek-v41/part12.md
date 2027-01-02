---
title: "A Dial for Thinking"
description: "One model that thinks briefly or for a long time, set by a number from 1 to 100. We build the price for each token, derive why it works, and read the curves with care."
part: 12
covers: "§5.1.4, §5.3.3, Table 2, Figures 9, 11 and 12, Appendices B.2, B.3 and C"
date: 2027-01-02
tags: [deepseek, reinforcement-learning, reasoning, test-time-compute, llm]
---

"How long should I think about it?" asks Mira's new assistant.

It is a fair question. If you ask for the way to the kitchen, the answer should not take an hour. If you ask for a mistake in a contract, please take the hour.

Many models that reason write their thoughts down, token by token, and each token costs work. Until now you often had to choose between a quick model and a careful one. This page is about one model with a dial.

## Just tell it {§5.1.4}

> [!PAPER] · §5.1.4 · page 29
> [![The effort is a number in the instruction](/img/papers/deepseek-v41/p12-effort.png)](/img/papers/deepseek-v41/p12-effort.png)
>
> **What it says:** the authors use "a scalar effort level" as "an explicit conditioning signal". They put one line before the instructions of the model: the effort, in a range from 1 to 100, where "higher values request more thorough reasoning".
>
> **What it means:**
>
> **Scalar** means a single number. The whole dial is a line of text. There is no second model and no switch inside.

But why should a model think less because it reads the number 25? It must learn in training that 25 means "tokens are dear today". So the authors let the number change the reward.

## The price of a token {§5.1.4}

> [!PAPER] · §5.1.4 · page 29
> [![Equations 9 and 10: the price falls with the effort](/img/papers/deepseek-v41/p12-penalty.png)](/img/papers/deepseek-v41/p12-penalty.png)
>
> **What it says:** each answer gets a deduction for its length. The price "decreases exponentially with the requested effort". The first setting, $$k_0$$, controls "the overall pressure toward shorter reasoning".
>
> **What it means:**
>
> Each answer gets a reward in training, and from it we subtract a fee for its length. The price $$k(b)$$ is for $$L_{norm}$$ tokens, not for one. With a small effort it is high, and with a large effort nearly zero. The fee never grows beyond $$C_{max}$$.

The fee for one answer:

$$
r^{\text{len}} = -\min\left\{C_{max},\; k(b)\, \frac{\ell}{L_{norm}}\right\}
$$

And its price, which depends on the effort:

$$
k(b) = k_0 \exp\left(-\frac{b - b_{min}}{\tau}\right), \qquad \tau = \lambda\, \overline{\Delta b}
$$

| Sign | Meaning | Our example |
|---|---|---|
| $$b$$ | the effort | 25, 50, 75, 100 |
| $$\ell$$ | number of tokens of thinking | 10,000 |
| $$L_{norm}$$ | a reference length | 10,000 |
| $$C_{max}$$ | the largest possible fee | 0.5 |
| $$k_0$$ | the price at the lowest effort | 0.3 |
| $$b_{min}$$ | the lowest effort in training | 25 |
| $$\tau$$ | how fast the price falls | 30 |
| $$\lambda, \overline{\Delta b}$$ | a factor, and the average step between the trained efforts | $$1.2 \times 25 = 30$$ |

The paper does not publish its values. Ours are only for calculating. For an answer with 10,000 tokens:

- At effort 25: $$k = 0.3 \times e^{0} = 0.3$$. The fee is 0.3.
- At effort 50: $$k = 0.3 \times e^{-25/30} = 0.13$$. The fee is 0.13.
- At effort 100: $$k = 0.3 \times e^{-75/30} = 0.025$$. The fee is 0.025.

Why is there a largest fee? Without it, a very long but correct answer could end up with less reward than a short wrong one. Say a right answer earns 1 and a wrong one 0. With a limit of 0.5, being right then always pays more than being brief.

## Compare like with like {§5.1.4}

> [!PAPER] · §5.1.4 · page 29
> [![Equation 8: answers form groups with the same effort](/img/papers/deepseek-v41/p12-groups.png)](/img/papers/deepseek-v41/p12-groups.png)
>
> **What it says:** for each question, several answers are written at each effort. Answers with the same question and effort "form a subgroup". So answers from different levels "are not directly compared".
>
> **What it means:**
>
> Equation 8 says only this: take question $$x$$ and effort $$b$$, and let the model write $$M_b$$ answers. In this kind of training, an answer is good if it is better than the average of its group.

{{FIG:rk12_groups|An answer is compared only with others at the same effort. The example below shows why.}}

Here are two answers at effort 25. Both are right, with reward 1. One has 5,000 tokens, the other 10,000. Their fees are 0.15 and 0.3, so they get 0.85 and 0.7.

The average is 0.775. The short answer is 0.075 above it and is strengthened. The long one is 0.075 below.

At effort 100, the same two answers get 0.988 and 0.975. They are almost equal. There, being brief counts for very little.

Now put all four into one group. The average is 0.878, and both answers at effort 25 lie below it. So the good short answer would be weakened too. Two groups prevent this.

## Why cut the price by a fixed factor? {§C}

We want each turn of the dial to add the same number of tokens. Suppose that the help of a further token halves every 4,000 tokens. To move the stopping point by 4,000, the price must then halve too: 8, 4, 2, 1. The cuts are 4, 2 and 1, but the factor is always the same.

The appendix shows this with a formula. It starts from a question you know: when do you stop thinking?

{{FIG:rk12_stop|Each further token helps less than the one before. Stop when it helps less than it costs.}}

> [!PAPER] · Appendix C · page 49
> [![Equations 11 and 12: the fee again](/img/papers/deepseek-v41/p12-appc1.png)](/img/papers/deepseek-v41/p12-appc1.png)
>
> **What it says:** the appendix repeats "the length deduction" and its price. Then it takes one problem, with a chance $$p_x(\ell)$$ "of being solved after" $$\ell$$ tokens.
>
> **What it means:**
>
> Equations 11 and 12 are Equations 9 and 10 with simpler signs. New is the chance $$p_x(\ell)$$. It goes up with more thinking, but more and more slowly.

Let a right answer earn 1 and a wrong one 0. Then the average reward is the chance to be right, less the fee. We leave out the limit of the fee for now. The best length $$\ell^*$$ is where this is largest, and $$\arg\max$$ means just that:

$$
\ell^*(b) = \arg\max_{\ell \ge 0}\left[p(\ell) - k(b)\,\frac{\ell}{L_{norm}}\right]
$$

**Step 1.** At the top of a hill, the slope is zero. So what one more token adds must be equal to what it costs:

$$
p'(\ell^*) = \frac{k(b)}{L_{norm}}
$$

**Step 2.** Assume that the help of a further token fades by a fixed factor: $$p'(\ell) = a\, e^{-\ell/s}$$. Here $$a$$ is the help at the very beginning, and $$s$$ tells how slowly the help fades.

**Step 3.** Put both together. On the left is an exponential in $$\ell$$, on the right is one in $$b$$:

$$
a\, e^{-\ell^*/s} = \frac{k_0}{L_{norm}}\, e^{-(b - b_{min})/\tau}
$$

**Step 4.** Take the logarithm of both sides. It undoes an exponential, and turns a product into a sum:

$$
\log a - \frac{\ell^*}{s} = \log k_0 - \log L_{norm} - \frac{b - b_{min}}{\tau}
$$

Now bring $$\ell^*$$ to one side and multiply by $$s$$. This holds as long as the top lies above zero and the fee is below its limit:

$$
\ell^*(b) = s \log(a L_{norm}) - s \log k_0 + \frac{s}{\tau}(b - b_{min})
$$

Look at what is left of $$b$$: a straight line. Turn the dial by the same amount, and the length grows by the same amount:

$$
\ell^*(b_2) - \ell^*(b_1) = \frac{s}{\tau}(b_2 - b_1)
$$

> [!PAPER] · Appendix C · page 50
> [![Equations 13 to 17: from the best length to a straight line](/img/papers/deepseek-v41/p12-appc2.png)](/img/papers/deepseek-v41/p12-appc2.png)
>
> **What it says:** if the benefit "decays approximately exponentially", the result is "a simple first-order affine trend". This is "a local reward-level approximation, not a claim that measured average lengths must be linear".
>
> **What it means:**
>
> **Affine** is a straight line that need not start at zero. The authors are careful here, and that is good: a real model is not obliged to follow the line.

Let us test it. Our example problem is solved with chance $$0.9\,(1 - e^{-\ell/6000})$$. So $$s = 6{,}000$$ and $$a = 0.9 / 6{,}000 = 0.00015$$. We tried every length up to 60,000 tokens and took the best:

[![Terminal: the best length for four efforts, and how straight the measured lines are](/img/papers/deepseek-v41/v41_part12_dial-run.png)](/img/papers/deepseek-v41/v41_part12_dial-run.png)

{{FIG:hill|With a lower price, the top of the hill moves to the right. The limit of the fee is left out here, as in the appendix.}}

The tried-out length and Equation 16 agree to the token: 9,657 at effort 25, and 5,000 more for each 25 steps.

By hand: at effort 25 the last term is zero, and the rest is $$6{,}000 \log(0.00015 \times 10{,}000 / 0.3) = 6{,}000 \log 5 \approx 9{,}657$$. Each 25 steps add $$6{,}000 / 30 \times 25 = 5{,}000$$.

## Does the real model follow? {§5.3.3}

> [!PAPER] · Figure 9 · page 35
> [![Figure 9: score and length for ten settings of the dial](/img/papers/deepseek-v41/p12-figure9.png)](/img/papers/deepseek-v41/p12-figure9.png)
>
> **What it says:** the solid line is the share of solved tasks (left scale), the dashed line the number of written tokens (right scale). Both are drawn for efforts "from 25 to 100".
>
> **What it means:**
>
> The dashed lines climb overall, as the dial promises. The first box is an average of eight tests. There, the dashed line is nearly straight. We laid the best straight line through its dots, and it explains 96% of the ups and downs. In the two boxes with agents, the last step to 100 jumps far above the line.

We read the dots from the drawing in the PDF and plotted them in another way: what do you get for your tokens?

{{FIG:measured|More tokens mostly go with better scores, but not at every dot. On the two agent tests, the last step is the most costly one.}}

> [!PAPER] · §5.3.3 · page 34
> [![The claim about the curves](/img/papers/deepseek-v41/p12-claim.png)](/img/papers/deepseek-v41/p12-claim.png)
>
> **What it says:** "accuracy improves monotonically" on reasoning and software tasks, with the largest gains in "the low-to-mid budget range".
>
> **What it means:**
>
> **Monotonically** means: never down. The dots say something a little different. On DeepSWE, the score falls from 68.5% at effort 40 to 66.2% at effort 60. Each curve ends higher than it starts, but there are dips.

Two more sentences of the paper are rounder than its figure. It says that the largest effort needs "roughly 2.5×" the tokens of the smallest. We read 2.7 times for reasoning, 2.4 for DeepSWE and 5.0 for Terminal-Bench. It also says that efforts of 60 to 80 need "less than half" of the largest budget. We read 63% to 85% for reasoning, 50% to 61% for DeepSWE, and 36% to 62% for Terminal-Bench.

## Every box on its own {§B.2, B.3}

> [!PAPER] · Figure 11 · page 49
> [![Figure 11: the dial with three frameworks](/img/papers/deepseek-v41/p12-figure11.png)](/img/papers/deepseek-v41/p12-figure11.png)
>
> **What it says:** the effort "drives trajectory length consistently but correlates only weakly with accuracy". The appendix adds that the response "is not monotone, with plateaus and dips".
>
> **What it means:**
>
> Three programs around the model, two tests. In the first box, the score moves between 65% and 70% with hardly any direction until the last dot. So with some frameworks, more thinking brought little.

> [!PAPER] · Figure 12 · page 50
> [![Figure 12: eight reasoning tests one by one](/img/papers/deepseek-v41/p12-figure12.png)](/img/papers/deepseek-v41/p12-figure12.png)
>
> **What it says:** the same dial on "eight reasoning-intensive benchmarks". The length grows by "a uniform 2.0–3.1× increase".
>
> **What it means:**
>
> Look at two extremes. MathArena Apex has very hard problems: the score goes from about 25% to 66%. SimpleQA-Verified asks for facts: between 42% and 44% at every setting. In these two tests, longer thinking helped much to solve and little to remember.

The text of the appendix says that no test ever gets worse with more effort. In the figure, each of the eight lines has at least one small step down. All end higher than they start. One small riddle stays. For the questions of HLE with text only, the last dot lies near 40.1%. Table 3 of the paper says 39.1%, and does not explain the difference.

## Three positions on the dial {§5.1.4}

> [!PAPER] · Table 2 · page 30
> [![Table 2: three names for three efforts](/img/papers/deepseek-v41/p12-table2.png)](/img/papers/deepseek-v41/p12-table2.png)
>
> **What it says:** users choose between three names, which stand for the efforts 100, 75 and 50.
>
> **What it means:**
>
> A dial with 100 positions is hard to use. Three names are enough for most people. The weights are the same for all three.

And what about 60 or 90, if the model was trained with only a few levels?

> [!PAPER] · §5.1.4 · page 30
> [![Values between the trained ones also work](/img/papers/deepseek-v41/p12-tiers.png)](/img/papers/deepseek-v41/p12-tiers.png)
>
> **What it says:** "a single model checkpoint can move between different operating regimes", and "intermediate values can be used at deployment".
>
> **What it means:**
>
> At effort 60, the average length lies between those of 50 and 75, as you would hope. The score need not: in two of the three boxes it is lower than at 50. Figure 9 has ten settings. The paper does not say which of them were used in training.

{{SCENE:pp_v41_dial|The reward for each length and each effort, without the limit of the fee. Turn the dial and watch the top move. Then look from above: the tops lie on a straight line.}}

> [!WARNING] What these tests do not show
> Our check of Appendix C uses a made-up problem for which the assumption holds exactly. It shows that the algebra is right, not that real problems behave so. The scores are read from a drawing, and can be off by about 0.2 points. And the paper does not say how much of a dip is chance.

> [!TIP] Try it yourself
> With our settings, at which effort would the best length be 12,657 tokens?

<details><summary>The answer</summary>

That is 3,000 more than at effort 25. Each step of the dial adds $$6{,}000 / 30 = 200$$ tokens. So you need 15 steps: effort 40.

</details>

> [!TAKEAWAYS]
> - The effort is one number in the instruction. Training gives it a meaning.
> - Each token has a price, and the price falls by a fixed factor as the effort grows.
> - Answers are compared only with answers of the same effort.
> - If the help of more thinking fades exponentially, an exponential price makes the length a straight line.
> - In the figures, the length follows the dial well. The score rises overall, but not at each step.
> - Longer thinking helped much on hard problems and hardly on a test of facts.

## Check yourself

<details><summary>What would happen if all efforts had the same price?</summary>

The number in the instruction would change nothing in the reward. This training would give the model no reason to read it.

</details>

<details><summary>What does a smaller τ do?</summary>

The price falls faster with the effort. By Equation 17 the lengths then lie further apart, so the dial becomes more sensitive.

</details>

<details><summary>Where does the formula for the best length stop being true?</summary>

At two ends. If already the first token costs more than it helps, the formula gives a negative length, and zero is better than any short answer. And it stops where the fee has reached its limit $$C_{max}$$. From there, more tokens cost nothing extra, so the condition "help equals price" no longer holds. Then a long answer beyond the limit can even be the best one, so both must be compared. The paper, too, treats this region apart.

</details>

Short answers and long ones are now trained together. That creates a new problem: the short ones are ready first. [Part 13](part-13-training-without-waiting.md) shows what to do with them.

## The page on one map

{{MAP:part-12-a-dial-for-thinking}}

## The paper and the code

[The paper](https://arxiv.org/abs/2609.19969) · [the published model](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v41)

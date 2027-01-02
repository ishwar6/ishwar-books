---
title: "Rewards That a Program Can Check"
description: "How R1-Zero scores its own answers with two rules: is the final answer right, and is the format right? We write each rule two ways and test it."
part: 3.1
covers: "§2.2.2"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, reward-hacking, rewards]
---

This kind of reinforcement learning sees only one number per answer, so whoever writes that number decides what the model becomes. R1-Zero's number comes from two short rules, and this page takes them apart line by line. [The next page](r1-reward-hacking-and-the-template.md#why-not-a-neural-reward-model) explains why the authors refused a learned reward, and reads the prompt that starts training.

<figure class="fig"><svg viewBox="0 0 734 180" role="img" aria-label="The training loop of DeepSeek-R1-Zero: a question goes into the Table 1 template, the base model samples a group of outputs, rule-based rewards score them, and GRPO updates the model. The template and the rewards are highlighted."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-1" x="20.0" y="46.0" width="118.0" height="54.0" rx="8"/><text class="t-note" x="79.0" y="68.0" text-anchor="middle">question</text><text class="t-tick" x="79.0" y="86.0" text-anchor="middle">from the data</text><rect class="box-on" x="164.0" y="46.0" width="118.0" height="54.0" rx="8"/><text class="t-note" x="223.0" y="68.0" text-anchor="middle">Table 1 template</text><text class="t-tick" x="223.0" y="86.0" text-anchor="middle">adds the tags</text><line class="edge" x1="140.0" y1="73.0" x2="161.0" y2="73.0" marker-end="url(#ah)"/><rect class="box-1" x="308.0" y="46.0" width="118.0" height="54.0" rx="8"/><text class="t-note" x="367.0" y="68.0" text-anchor="middle">base model</text><text class="t-tick" x="367.0" y="86.0" text-anchor="middle">samples G outputs</text><line class="edge" x1="284.0" y1="73.0" x2="305.0" y2="73.0" marker-end="url(#ah)"/><rect class="box-on" x="452.0" y="46.0" width="118.0" height="54.0" rx="8"/><text class="t-note" x="511.0" y="68.0" text-anchor="middle">rule rewards</text><text class="t-tick" x="511.0" y="86.0" text-anchor="middle">format + accuracy</text><line class="edge" x1="428.0" y1="73.0" x2="449.0" y2="73.0" marker-end="url(#ah)"/><rect class="box-1" x="596.0" y="46.0" width="118.0" height="54.0" rx="8"/><text class="t-note" x="655.0" y="68.0" text-anchor="middle">GRPO update</text><text class="t-tick" x="655.0" y="86.0" text-anchor="middle">Part 2</text><line class="edge" x1="572.0" y1="73.0" x2="593.0" y2="73.0" marker-end="url(#ah)"/><path class="edge" d="M655.0,100 V134 H367.0 V104" fill="none" marker-end="url(#ah)"/><text class="t-tick" x="511.0" y="128.0" text-anchor="middle">new weights, next step</text><text class="t-title" x="20.0" y="24.0" text-anchor="start">You are here: the two highlighted boxes are this part</text></svg><figcaption>The training loop of R1-Zero. Part 2 explained the GRPO update. This part covers the two highlighted boxes: the template that wraps each question, and the rules that turn each sampled output into a reward.</figcaption></figure>

## Reward modeling {§2.2.2}

> [!PAPER] · §2.2.2 · page 6
> [![The first lines of §2.2.2, with The reward is the source of the training signal, decides the optimization direction of RL and rule-based reward system highlighted](/img/papers/deepseek-r1/p3-reward-source.png)](/img/papers/deepseek-r1/p3-reward-source.png)
>
> **What it says:** "The reward is the source of the training signal, which decides the optimization direction of RL." For R1-Zero the authors "adopt a rule-based reward system" with two kinds of reward.
>
> **What it means:**
>
> The model writes an answer, a reward scores it, and GRPO (see [Part 2](part-2-grpo.md)) pushes the model toward the answers that scored above their group. Besides a weak pull toward the reference model, nothing else reaches the weights. So every choice inside the reward is a choice about what the model will learn.
>
> The key words are "rule-based". The reward is a short program that a person can read, not a neural network. The rest of this section explains what the two rules check, and why the authors chose rules over a network.

> [!DEFINITION] Rule-based reward
> A score computed by a fixed program, with no trained weights. Depending on the rule, it reads the output alone, or also a reference answer or test cases. It can only check what a program can check: a final number, a test that passes, a tag in the right place. R1-Zero uses two: an accuracy reward and a format reward.

### Background: the reward model of RLHF

To see why "rule-based" is a choice, look at what came before. Many well-known assistants from 2022 on, such as InstructGPT, were trained with **reinforcement learning from human feedback** (RLHF). There is no answer key for "write a kind email", so people compare two answers and pick the better one. A second network, the **reward model**, learns from many such comparisons. Then RL trains the language model to get high scores from the reward model.

The reward model learns with one equation, which [From Human Feedback to R1's Question](r1-rlhf-and-ppo.md#rlhf-learning-from-human-rankings) reads from its source. Give it a prompt $$x$$, the answer people chose $$y_w$$ and the answer they rejected $$y_l$$. The network $$r_\phi$$ gives each answer a score, and the loss pushes the chosen score above the rejected one:

$$
\mathcal{L}(\phi) = -\log \sigma\big(r_\phi(x, y_w) - r_\phi(x, y_l)\big)
$$

This is the loss for one comparison. InstructGPT prints it with an average over all the pairs of a ranking in front ([Ouyang et al., 2022](https://arxiv.org/abs/2203.02155), Equation 1).

Read it from the inside. $$r_\phi(x, y)$$ is the score that the network with weights $$\phi$$ gives answer $$y$$. The difference is the margin between the chosen and the rejected answer. The sigmoid $$\sigma(z) = 1/(1+e^{-z})$$ turns the margin into a probability that a person prefers $$y_w$$. The minus log makes the loss small when that probability is near 1.

Why a sigmoid? It follows from an old rule for ranking players, the Bradley-Terry model of 1952. Give each answer a positive strength $$s$$, and let the chance to win be its share of the two strengths. A score may be negative and a strength may not, so write $$s = e^{r}$$. Then divide the top and the bottom by $$e^{r_w}$$, with $$r_w$$ and $$r_l$$ short for the two scores:

$$
P(y_w \text{ wins}) = \frac{e^{r_w}}{e^{r_w} + e^{r_l}} = \frac{1}{1 + e^{-(r_w - r_l)}} = \sigma(r_w - r_l)
$$

The loss is minus the log of the chance of what the person really chose, the same idea as the next-token loss. Only the difference of the scores counts. So a reward model says which answer is better, never how good an answer is by itself.

A tiny example. The network scores the chosen answer 1.2 and the rejected one 0.4. The margin is 0.8, and $$\sigma(0.8) = 0.690$$. The loss is $$-\log 0.690 = 0.371$$. If the scores were the other way round, the loss would be 1.171, and training would move the weights to fix the order.

The slope of the loss for the margin is $$-(1 - \sigma)$$. That is $$-0.310$$ in the first case and $$-0.690$$ in the second, so a wrong order gets the stronger push. The slope follows from the rule $$\frac{d}{dz}\big(-\log \sigma(z)\big) = \sigma(z) - 1$$. Our script checks the loss values, with the formula above and with PyTorch's `logsigmoid`:

```text
== 0. reward model loss for one human comparison (Bradley-Terry)
r(chosen)=+1.2  r(rejected)=+0.4  P(chosen preferred)=0.690  loss ours=0.371  torch=0.371
r(chosen)=+0.4  r(rejected)=+1.2  P(chosen preferred)=0.310  loss ours=1.171  torch=1.171
r(chosen)=+3.0  r(rejected)=-3.0  P(chosen preferred)=0.998  loss ours=0.002  torch=0.002
```

> [!DEFINITION] Reward model
> A neural network trained to give a score to a (prompt, answer) pair. In RLHF it learns from human comparisons with the loss above, and it then stands in for the humans during RL. It is a guess about what people want, learned from a finite set of examples.

Note the last sentence of that box. The reward model is a stand-in. RL then pushes hard on that stand-in for thousands of steps. That is where the trouble starts, as the section on reward hacking shows.

DeepSeek's own earlier work used this kind of network for maths too. GRPO comes from the DeepSeekMath paper, and there the score came from a trained reward model.

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.2 · page 14
> [![The start of §4.1.2 of DeepSeekMath, Outcome Supervision RL with GRPO, with A reward model is then used to score the outputs highlighted](/img/papers/deepseek-r1/p3-dsm-outcome.png)](/img/papers/deepseek-r1/p3-dsm-outcome.png)
>
> **What it says:** in outcome supervision with GRPO, a group of outputs is sampled for each question, and "A reward model is then used to score the outputs".
>
> **What it means:**
>
> DeepSeekMath and R1-Zero share the idea of GRPO: a group of answers is its own baseline. Their scorers differ. In DeepSeekMath a trained network gave each answer a score; R1-Zero uses rules. The start model, the group size and the KL weight differ too.
> The same paper also tried process supervision, where the network scores every step of the reasoning.
>
> So DeepSeek knew both kinds of neural reward from its own work. Dropping them for R1-Zero was a decision, and the paper gives its reasons at the end of §2.2.2. DeepSeek-R1, the later model, uses learned rewards again, for general tasks such as writing ([Part 5](part-5-the-r1-pipeline.md)).

> [!DEFINITION] Outcome and process reward models
> An **outcome reward model** (ORM) is a network that scores a whole answer once, at the end. A **process reward model** (PRM) is a network that scores each step of the reasoning. Both are "neural" reward models: trained networks, not rules.

### Accuracy rewards

> [!PAPER] · §2.2.2 · page 6
> [![The Accuracy rewards bullet of §2.2.2, with final answer in a specified format (e.g., within a box), reliable rule-based verification of correctness, a compiler can be used to generate feedback and predefined test cases highlighted](/img/papers/deepseek-r1/p3-accuracy.png)](/img/papers/deepseek-r1/p3-accuracy.png)
>
> **What it says:** for maths problems "with deterministic results", the model must give its "final answer in a specified format (e.g., within a box)", which enables "reliable rule-based verification of correctness". For LeetCode problems, "a compiler can be used to generate feedback based on predefined test cases".
>
> **What it means:**
>
> This is a teacher with an answer key. The teacher does not grade the working or the handwriting. The teacher looks at the final answer in the box and ticks it or crosses it. That is fast, cheap and fair, and it works on millions of answers.
>
> The box solves a practical problem. A reasoning model may write 2,000 tokens with dozens of numbers in them. A program cannot guess which number is the answer. So the model must put its final answer in a fixed place. The paper gives a box as an example, `\boxed{...}` in LaTeX. Our checker uses that one and reads only the box.
>
> "Deterministic results" is the condition. A program must be able to decide whether an answer is right. For maths that is easiest with one right answer to compare: a number, a fraction, an expression. For code, many programs are right, and the answer key is a set of tests. The program runs, and either it passes them or it does not.

The paper gives this rule in words only. We write one possible version of it as an equation. The accuracy reward of an output $$o$$ for a question with the right answer $$a^\star$$ is

$$
r_{\text{acc}}(o) = \begin{cases} 1 & \text{if } \operatorname{norm}\big(\operatorname{box}(o)\big) = \operatorname{norm}(a^\star) \\ 0 & \text{otherwise.} \end{cases}
$$

Read it from the inside. The function $$\operatorname{box}(o)$$ takes the text inside the last `\boxed{...}` of the output. The function $$\operatorname{norm}$$ rewrites an answer into one standard spelling, so that $$0.5$$ and $$\tfrac{1}{2}$$ look the same. The reward is 1 when the two spellings match and 0 otherwise. There is no partial credit and no score for nice working.

For example, take the right answer $$\tfrac{1}{2}$$. The output `so it is \boxed{0.5}` has the box $$0.5$$, both sides become the same fraction, and the reward is 1. The output `so it is 0.5` has no box, so its reward is 0.

This simple version reads the last box anywhere in the output, so a box inside the thinking can count too. Our strict rule on [the next page](r1-reward-hacking-and-the-template.md#hacking-a-weak-reward-on-purpose) closes that hole.

The equation hides two hard parts, and both are about strings. First, find the box. Second, decide when two different strings are the same number.

### Method 1: our own maths checker

Finding the box looks like a one-line regular expression. It is not. LaTeX answers contain their own braces, as in `\boxed{\frac{\sqrt{3}}{2}}`. A pattern that stops at the first `}` cuts the answer in half. Our function counts braces instead, like a person checking brackets in a long formula:

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="The text box, open brace, frac, open brace, 3, close brace, open brace, 4, close brace, close brace. Under each piece the count of open braces: 1, 1, 2, 2, 1, 2, 2, 1, 0. A naive pattern stops at the first closing brace. The counter stops where the count is 0."><text class="sk-t sk-b" x="16" y="34" font-size="22" text-anchor="start">inside \boxed</text><path class="sk-f1" d="M84 116L116 116Q122 116 122 122L122 164Q122 170 116 170L84 170Q78 170 78 164L78 122Q78 116 84 116Z"/><path class="sk-l1" d="M81.8 114.6 C92.3 116.4, 96.9 116.1, 114.3 114.6 M83.4 115.8 C94.2 116.1, 107 116.1, 115.9 115.2 M116 116 C119.1 114.6, 121.7 117.7, 122.5 123.7 M116.7 116.6 C122.4 115.5, 122.5 117.7, 122.7 124.2 M122 123.9 C122.6 136.8, 123.2 148.1, 121.6 166 M121.3 122.1 C121 133.7, 122.2 143.8, 122.4 164.9 M122 164 C120.6 167.7, 119.1 169.9, 114.7 172.2 M123.3 164.6 C120.9 166.7, 117.5 171, 113.7 167.7 M116.2 169.5 C105.3 170.9, 91.1 169.2, 86.2 171.3 M115 171 C108.7 169.8, 100.1 170.2, 85 169.8 M84 170 C81.6 171.8, 80 167.5, 76.3 162.6 M85.5 168.3 C80.5 172.1, 77 169.1, 80.3 165.2 M77.6 165.7 C80.1 148.3, 79.7 138, 78.4 123.3 M77.5 162.9 C77.3 147.7, 77.8 133.2, 78.3 122.6 M78 122 C78.7 119.7, 80.5 114.4, 85.3 114 M78.8 123.6 C79.5 117.3, 80.8 116.8, 85.6 117.7 M84 116 C84 116, 84 116, 84 116 M84 116 C84 116, 84 116, 84 116"/><text class="sk-t sk-b" x="100" y="150.8" font-size="23" text-anchor="middle">{</text><path class="sk-f0" d="M136 116L212 116Q218 116 218 122L218 164Q218 170 212 170L136 170Q130 170 130 164L130 122Q130 116 136 116Z"/><path class="sk-l0" d="M136.9 117.9 C150.6 114.6, 168.1 115.6, 211.6 117.3 M135.8 115 C164.7 115, 192 116.6, 212.4 114.9 M212 116 C217.8 114.1, 218 116.7, 218.9 120.5 M211.8 116.4 C214.8 117.2, 216.8 118.7, 219.1 123.4 M218.3 120.1 C216.6 132.6, 217.9 142.6, 216 166 M218.3 122.3 C218.1 131.7, 217.4 139.6, 217 163.9 M218 164 C218.7 166, 214.6 172.1, 210.8 169.7 M219.1 162.5 C219.3 168.3, 215.7 170.1, 211.9 172 M210.6 170.4 C182.7 169.5, 152.1 171.4, 138.2 171.7 M212.6 171 C191.6 170.6, 169 170.1, 136 169.9 M136 170 C134.1 169.9, 132 165.9, 131.5 162.1 M134.3 168.4 C132.9 171.3, 129.9 168.9, 128.6 162.8 M128.6 162.5 C130 152.5, 130.7 138.7, 130.8 123.8 M130.2 163.5 C129.9 151.8, 129.2 140.6, 129.9 121.2 M130 122 C131.1 115.8, 133.6 115.1, 134.6 115.9 M131.2 122.9 C131.4 116.1, 131.1 114.4, 136 115.5 M136 116 C136 116, 136 116, 136 116 M136 116 C136 116, 136 116, 136 116"/><text class="sk-t sk-b" x="174" y="150.8" font-size="23" text-anchor="middle">\frac</text><path class="sk-f1" d="M232 116L264 116Q270 116 270 122L270 164Q270 170 264 170L232 170Q226 170 226 164L226 122Q226 116 232 116Z"/><path class="sk-l1" d="M231.7 116.7 C239.6 114.4, 243.7 116.5, 264.9 115.5 M232.2 116.4 C244.5 115.3, 258 116.3, 264.9 116.9 M264 116 C268.1 118, 270.3 120.1, 271.3 121.7 M263 116.1 C268.2 113.9, 272.1 119.7, 271.6 122.7 M270.6 120.7 C271 136.7, 268.6 153.8, 270.8 166 M269 122.5 C270.2 138, 269.7 154.3, 269.9 162.9 M270 164 C268.3 168.8, 266.2 169.8, 262.9 171.6 M271 164.8 C268.6 169.9, 269.9 169.2, 266.1 171.3 M265.5 171.3 C256.6 169.3, 250.3 170.3, 234.2 167.8 M264 171 C254.9 169.3, 244.8 170.1, 231.1 170.1 M232 170 C226.3 168, 228 168.6, 226.4 166 M231.4 168.4 C229.4 170.5, 226.8 168.7, 226.1 165.5 M227.9 163.7 C223.8 152.3, 225.8 143.8, 227.2 119.9 M226.9 164.2 C226.5 147.6, 226.8 131.3, 225.5 122.1 M226 122 C227.5 116.4, 226.2 115.8, 232.4 117.8 M227.7 122.2 C227.2 120, 230.5 117.1, 230.4 118.2 M232 116 C232 116, 232 116, 232 116 M232 116 C232 116, 232 116, 232 116"/><text class="sk-t sk-b" x="248" y="150.8" font-size="23" text-anchor="middle">{</text><path class="sk-f0" d="M284 116L316 116Q322 116 322 122L322 164Q322 170 316 170L284 170Q278 170 278 164L278 122Q278 116 284 116Z"/><path class="sk-l0" d="M282.4 115.6 C289.1 118.2, 297.2 117.2, 313.9 118.1 M284.6 115.6 C290.2 115.3, 297.5 115.7, 315.1 116.6 M316 116 C318.4 117.5, 322.6 119.1, 323.7 122.8 M314.1 115.9 C321.7 115.6, 322.4 115.7, 324 121.9 M322.9 121.2 C319.9 132.5, 322.6 148.3, 321.1 166 M322 122.6 C321.2 135.9, 323 150.1, 322.7 164.2 M322 164 C322.3 167.2, 322.1 172, 315 169 M322.9 162.7 C322.9 166.5, 319 168.2, 315.2 170.7 M315.9 172.1 C307.1 168.1, 301.5 168.2, 286.2 168.3 M315.3 171 C306 170.1, 294.1 170.1, 284.3 170.2 M284 170 C278.8 170.4, 279.9 167, 277.2 165.5 M284.6 168.5 C281.8 169.7, 279.8 168.5, 279.5 163.2 M278.9 164.8 C279.2 156.5, 278 144.4, 279.6 120.4 M277.4 164.8 C279.1 151.7, 278.3 138.7, 277 123 M278 122 C280 117, 279.2 116.5, 286.2 115.3 M280.1 121.5 C279.1 118.8, 280.8 114.7, 285.9 115.9 M284 116 C284 116, 284 116, 284 116 M284 116 C284 116, 284 116, 284 116"/><text class="sk-t sk-b" x="300" y="150.8" font-size="23" text-anchor="middle">3</text><path class="sk-fbad" d="M336 116L368 116Q374 116 374 122L374 164Q374 170 368 170L336 170Q330 170 330 164L330 122Q330 116 336 116Z"/><path class="sk-lbad" d="M337.6 114.5 C342.9 116.8, 350.8 117, 367.2 116.3 M337 117 C344.4 116.7, 352.1 116.4, 367.6 116.3 M368 116 C373.1 117, 374.8 118.1, 376 124 M369.7 115.7 C370 117.3, 372.6 116.7, 376.5 121.1 M375.2 121.8 C374.2 132.6, 373.3 142.7, 375.9 165.9 M375 122.8 C374.4 133.8, 374.2 145.8, 373.3 163.2 M374 164 C371.9 170, 373.7 169.8, 367.2 170.9 M374.7 165 C372.3 168.1, 373.1 172.4, 369.4 170 M366.4 168.6 C357.5 172.1, 352.7 171.3, 338.2 168.8 M368.9 171 C354.9 170.9, 343.4 170, 335.3 170.3 M336 170 C331.4 168.5, 331.9 169.7, 328 164.9 M337.7 168.6 C334.2 168.9, 327.7 168.3, 327.8 165.8 M329.9 166 C329 147.9, 329 132.7, 332 120.9 M330.2 163.2 C329.5 155.9, 329.7 146.2, 330.8 121.7 M330 122 C328 117.5, 332.2 117.2, 335.5 117.2 M328.1 120.8 C330.9 117.6, 331.1 117.3, 336.3 113.7 M336 116 C336 116, 336 116, 336 116 M336 116 C336 116, 336 116, 336 116"/><text class="sk-t sk-b" x="352" y="150.8" font-size="23" text-anchor="middle">}</text><path class="sk-f1" d="M388 116L420 116Q426 116 426 122L426 164Q426 170 420 170L388 170Q382 170 382 164L382 122Q382 116 388 116Z"/><path class="sk-l1" d="M388.3 117.7 C392.4 116.2, 400 117.6, 420.5 114.6 M387.1 116.2 C396.5 116.8, 404.4 115.8, 420 116 M420 116 C423.4 116.5, 427.1 117.1, 424 120.8 M420.8 115.4 C423.5 114, 428 117.8, 423.9 120.3 M427.5 122.4 C424.2 136.7, 424 153.9, 426.3 165.9 M425.8 123 C426.5 131.8, 426.5 141.6, 426.2 164.4 M426 164 C425.9 168.4, 425.2 172, 419.3 168.4 M426.6 162.9 C426.6 169.7, 422.3 171.4, 418.5 169.3 M421.2 169.5 C412.4 170.9, 403.9 169.2, 390.2 169.3 M420.3 170.9 C412.4 169.6, 405.4 169.9, 388.6 170.4 M388 170 C383.9 170.9, 383.9 168.1, 383.2 164.4 M386.5 168.6 C381.6 168.1, 380.6 168.1, 381.2 163.5 M380.9 162.8 C383.3 147.7, 380.1 133.3, 379.9 121.4 M382.9 163.9 C381 151.6, 382.2 136.8, 382.4 122.5 M382 122 C380.4 118.1, 385.3 117.9, 389.3 114.7 M380.6 120 C382.8 116.4, 386.5 114.9, 386.7 116.4 M388 116 C388 116, 388 116, 388 116 M388 116 C388 116, 388 116, 388 116"/><text class="sk-t sk-b" x="404" y="150.8" font-size="23" text-anchor="middle">{</text><path class="sk-f0" d="M440 116L472 116Q478 116 478 122L478 164Q478 170 472 170L440 170Q434 170 434 164L434 122Q434 116 440 116Z"/><path class="sk-l0" d="M439.1 116.6 C446.2 114.8, 453.6 117.4, 473.9 117.2 M439.5 115.4 C448.6 116.8, 456.8 115.3, 472.5 115.8 M472 116 C478.1 116, 479.4 116.1, 476.4 122 M472 115.2 C476.9 115.7, 478.2 118.8, 476.3 119.6 M479.8 123 C478.6 132.5, 479.1 144, 476.7 165.9 M478.8 121 C477.5 138.1, 477.7 154.1, 479 163.4 M478 164 C479.9 166.7, 476.8 169.8, 471.4 170.3 M478.5 165.2 C475.9 166.3, 476.4 170.5, 472.7 168.6 M471.7 170.4 C462.8 169.6, 450.7 171.5, 442.1 169.8 M471.7 170.9 C463.6 170.4, 456.9 169.9, 439.6 170.6 M440 170 C436.4 169, 435.8 166.5, 434 163.9 M439.6 168.7 C434 172.4, 433.5 167.9, 434.7 166.2 M431.9 164 C433.2 151.9, 435.5 138.4, 432.3 121.9 M433.4 164.5 C433.6 153.6, 433.6 144.2, 433.9 121.2 M434 122 C432.8 118.6, 433.9 114.2, 438.6 116.6 M433 123.7 C434.7 120.3, 436.8 117.6, 442.2 114.2 M440 116 C440 116, 440 116, 440 116 M440 116 C440 116, 440 116, 440 116"/><text class="sk-t sk-b" x="456" y="150.8" font-size="23" text-anchor="middle">4</text><path class="sk-f1" d="M492 116L524 116Q530 116 530 122L530 164Q530 170 524 170L492 170Q486 170 486 164L486 122Q486 116 492 116Z"/><path class="sk-l1" d="M489.8 115.4 C500.1 114.2, 502.8 118, 522.8 115.4 M491.9 116.8 C500.6 116.8, 511.4 116.9, 525 115.5 M524 116 C528.4 115.5, 531.7 119.5, 528.8 123.2 M523.1 115 C530.3 117.5, 528.5 119.8, 528.8 123.9 M532.1 123.6 C528.5 132.6, 529.7 138.4, 531.4 165.9 M529.6 121.1 C529.6 136, 529.9 149.9, 529.6 164.7 M530 164 C529.5 169.5, 528.3 172, 523.5 172.2 M530.3 163.1 C530.3 167.9, 525.5 169.6, 521.9 167.9 M522.1 171.2 C513.3 169.3, 502 170.2, 494.1 170.3 M523.1 170.9 C514.7 171.2, 506.1 169.8, 492.9 170.7 M492 170 C489 171.5, 487.8 169.2, 484.9 163.4 M492.8 168.8 C486.5 171.6, 486.5 167.7, 488.1 163.8 M487.3 165.2 C488.5 151.6, 487.7 143.5, 484.7 122.4 M486.1 162.9 C486.3 149.3, 485 134.9, 485.5 122.1 M486 122 C485.2 119.2, 486.9 115, 492.4 114.1 M485.4 123 C486.5 119.1, 487.1 115.2, 492.6 116.9 M492 116 C492 116, 492 116, 492 116 M492 116 C492 116, 492 116, 492 116"/><text class="sk-t sk-b" x="508" y="150.8" font-size="23" text-anchor="middle">}</text><path class="sk-f3" d="M544 116L576 116Q582 116 582 122L582 164Q582 170 576 170L544 170Q538 170 538 164L538 122Q538 116 544 116Z"/><path class="sk-l3 sk-hatch" d="M540.9 119.1 C540.9 119.1, 540.9 119.1, 540.9 119.1 M540.9 119.1 C540.9 119.1, 540.9 119.1, 540.9 119.1 M542.4 133 C544.3 127.4, 549.6 123, 552.9 117.9 M541.1 133.1 C545 126.5, 550.9 123.2, 553 118.8 M540.6 147.1 C549.1 135, 559.5 125.6, 567.1 120.4 M540.3 146 C546.7 139.8, 553.7 132.2, 564.2 119.3 M542.5 159.5 C550.8 147.9, 563.7 134.9, 576.5 120.1 M541 160.6 C549.6 149.4, 560.2 139.5, 576.8 117.6 M548.5 166.1 C557.3 153, 569.4 140.9, 580.8 131.8 M547 166.8 C558.4 154.2, 573 139, 578.4 129.8 M560 168.1 C562.8 161.9, 572 151.7, 581.4 142.6 M558.8 167 C566.8 157.5, 573.6 149.2, 579.9 143.3 M571.4 168.4 C572.9 164.8, 574.3 163.9, 577.7 156.8 M570.3 166.6 C572.4 164.6, 575.1 161.1, 578.6 157.1"/><path class="sk-l3" d="M543.7 117.6 C551.4 116.6, 557.9 114, 577.4 116.3 M544.7 115.2 C555 116.1, 566.3 117, 575.7 114.9 M576 116 C581.4 114.4, 579.8 117.5, 581.6 121.1 M577.9 114.5 C580.1 115.9, 582.1 116.9, 581.7 122.3 M580.3 120.3 C580.9 132.5, 583.5 144.1, 580.2 165.8 M581.4 121.5 C580.6 131.8, 581.4 141.4, 581.1 164.9 M582 164 C581.1 166.3, 579.4 171.9, 575.8 171.5 M582.1 163.3 C582 166.1, 581.9 167.7, 578.3 171.5 M575.4 168.6 C562.2 172, 552.4 171.3, 546.1 171.3 M576.1 170.9 C564.9 170.7, 552.7 169.7, 542.9 171 M544 170 C542.1 172, 539.8 165.9, 538.9 162.4 M542.7 168.9 C539.3 170.1, 540.3 167.3, 537.8 164.2 M537.3 163.2 C536.3 147.2, 537.8 132.4, 537.4 123.4 M537.3 164.2 C537.3 149.2, 538.1 133, 538.9 121.6 M538 122 C538 115.9, 540.9 116.4, 543.5 117.9 M538.3 121.6 C538.2 116.8, 540.8 115.4, 546.5 117.4 M544 116 C544 116, 544 116, 544 116 M544 116 C544 116, 544 116, 544 116"/><text class="sk-t sk-b" x="560" y="150.8" font-size="23" text-anchor="middle">}</text><text class="sk-t sk-cq" x="64" y="212" font-size="19.5" text-anchor="end">open:</text><text class="sk-t sk-b" x="100" y="212" font-size="23" text-anchor="middle">1</text><text class="sk-t sk-b" x="174" y="212" font-size="23" text-anchor="middle">1</text><text class="sk-t sk-b" x="248" y="212" font-size="23" text-anchor="middle">2</text><text class="sk-t sk-b" x="300" y="212" font-size="23" text-anchor="middle">2</text><text class="sk-t sk-b" x="352" y="212" font-size="23" text-anchor="middle">1</text><text class="sk-t sk-b" x="404" y="212" font-size="23" text-anchor="middle">2</text><text class="sk-t sk-b" x="456" y="212" font-size="23" text-anchor="middle">2</text><text class="sk-t sk-b" x="508" y="212" font-size="23" text-anchor="middle">1</text><text class="sk-t sk-c3 sk-b" x="560" y="212" font-size="23" text-anchor="middle">0</text><text class="sk-t sk-cbad" x="352" y="72" font-size="20" text-anchor="middle">a simple pattern stops here</text><path class="sk-lbad" d="M350.4 82.4 C350.4 87.8, 350.3 92.5, 350.4 110.5 M353.1 82.5 C351.5 92.7, 351.5 103.9, 352.1 112.9"/><path class="sk-lbad" d="M352.6 111.7 C350.7 109.4, 349.3 107.1, 345.2 101.3 M351.7 111.9 C349.7 107.6, 347 103.2, 345.5 101.1"/><path class="sk-lbad" d="M352.1 111.3 C354.1 109, 355.2 107.2, 359.1 100.6 M351.9 111.6 C353.5 109.5, 354.6 107.7, 359.1 101"/><path class="sk-l3" d="M559.1 259.4 C559.4 252.6, 558.5 243.7, 557.9 226 M560 258.3 C559.6 249.5, 560.6 242.4, 559.3 224.1"/><path class="sk-l3" d="M559.2 224.1 C561.9 226.4, 562.8 228.3, 566.4 235.2 M560.1 223.8 C561.3 226.5, 563.2 229.2, 566.6 235.1"/><path class="sk-l3" d="M560.3 223.7 C558.3 226, 558 228.4, 553.5 234.6 M560.3 224.3 C558.5 227.4, 556.7 230.2, 553.4 235"/><text class="sk-t sk-c3 sk-b" x="584" y="286" font-size="20" text-anchor="end">the count is 0: the box ends here</text><text class="sk-t sk-b" x="300" y="350" font-size="21" text-anchor="middle">cut too early, a right answer earns 0</text></svg><figcaption>In short: braces sit inside braces. A pattern that stops at the first closing brace cuts the answer off. Count +1 for each opening brace and -1 for each closing one; the box ends where the count is back at 0.</figcaption></figure>

```python
def extract_boxed(text):
    """Return what is inside the LAST \\boxed{...} of text, or None. Counts braces, so nested braces work:
    '\\boxed{\\frac{\\sqrt{3}}{2}}' -> '\\frac{\\sqrt{3}}{2}'."""
    boxes = list(re.finditer(r'(?<!\\)(?:\\\\)*\\boxed\s*\{', text))   # \boxed and its brace; \\boxed is a line break
    if not boxes:
        return None
    i = boxes[-1].end() - 1                        # the last box is the final answer; i is its opening brace
    depth = 0
    for j in range(i, len(text)):
        if text[j] == '{':
            depth += 1                             # one level deeper
        elif text[j] == '}':
            depth -= 1                             # one level up
            if depth == 0:                         # back to the level of the box: this brace closes it
                return text[i + 1:j]
    return None                                    # the box never closes: no answer


def naive_boxed(text):
    """The one-line regex many people write first. It stops at the FIRST closing brace."""
    m = re.findall(r'\\boxed\{(.*?)\}', text)
    return m[-1] if m else None
```

Walk along one answer with the counter:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r3_braces"></div><figcaption>The text of an answer as steps. Each opening brace goes one step up, each closing brace one step down. The simple pattern stops at the first closing brace, high up, and cuts the fraction. The counter walks on until it is back on the ground. In the third example it never gets back, so there is no answer.</figcaption></figure>

Here are both on four outputs:

```text
== 1a. extract the last box: a naive regex vs our brace counter
'so the answer is \\boxed{18}.'                  naive regex: '18'                   ours: '18'
'Thus $\\boxed{\\frac{\\sqrt{3}}{2}}$.'          naive regex: '\\frac{\\sqrt{3'      ours: '\\frac{\\sqrt{3}}{2}'
'First \\boxed{4}, no wait: \\boxed{\\dfrac{3}{4}}' naive regex: '\\dfrac{3'            ours: '\\dfrac{3}{4}'
'The answer is \\boxed{\\frac{1}{2}'             naive regex: '\\frac{1'             ours: None
```

The regex fails on every answer that has braces of its own, such as `\frac{3}{4}`. In RL that bug is not a small error. Every right answer in that form would get reward 0, and the model could learn to avoid it. The third line shows why we take the last box: the model changed its mind, and the last box holds its final answer. The fourth line has a box that never closes, so our checker gives no answer at all.

Next, the spelling. The function `normalise` removes one small difference per line. Some lines are choices with a price. Without its % sign, 50% counts as 50, and without its unit, 18 cents counts as 18 dollars. Without spaces, `1 8` counts as 18. Without the letter and the equals sign at the start, `y = 3` and `x = 3` both count as 3.

Then `to_number` reads the result as an exact fraction when it can, so $$0.5$$ and $$\tfrac{1}{2}$$ become the same `Fraction(1, 2)`:

```python
def normalise(s):
    """Turn an answer string into one standard spelling. Each line removes one difference; some are choices."""
    s = s.strip()
    s = re.sub(r'\\text\{\s*([^{}]*?)\s*\}', r' \1', s)        # \text{ cm} -> ' cm' (keep the words, drop the macro)
    s = s.replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')   # display and text fractions are fractions
    s = s.replace('\\left', '').replace('\\right', '')         # bracket sizes do not change the value
    s = s.replace('\\$', '').replace('$', '')                  # dollar signs
    s = s.replace('\\%', '').replace('%', '')                  # per cent signs (see the table: this is a choice)
    s = s.replace('\\!', '').replace('\\,', '').replace('{,}', ',')   # LaTeX spacing
    s = re.sub(r'^\s*[a-zA-Z]\s*=\s*', '', s)                  # 'x = 3' -> '3'
    s = re.sub(r'\s*\b' + UNITS + r'\s*\.?$', '', s)           # a trailing unit word: '18 dollars' -> '18'
    s = re.sub(r'(\d),(\d\d\d)\b', r'\1\2', s)                 # thousands separator: 1,000 -> 1000
    s = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1)/(\2)', s)   # \frac{a}{b} -> (a)/(b)
    s = re.sub(r'\\frac(\d)(\d)', r'(\1)/(\2)', s)             # \frac12 -> (1)/(2)
    s = s.replace(' ', '').rstrip('.')
    return s


def to_number(s):
    """'(3)/(4)' -> Fraction(3, 4); '0.5' -> Fraction(1, 2); anything else -> None. Exact, no rounding."""
    sign = -1 if s.startswith('-(') else 1         # '-(1)/(2)' -> minus sign outside the brackets
    m = NUM.match(s[1:] if sign < 0 else s)
    if not m:
        return None
    a = Fraction(m.group(1))
    return sign * (a / Fraction(m.group(2)) if m.group(2) else a)


def same_answer(pred, gold):
    """Method 1 compare: equal as exact numbers if both are numbers, else equal as normalised strings."""
    p, g = normalise(pred), normalise(gold)
    pn, gn = to_number(p), to_number(g)
    if pn is not None and gn is not None:
        return pn == gn
    return p == g


def accuracy_reward_ours(output, gold):
    """Method 1: 1.0 if the last boxed answer equals the gold answer, else 0.0."""
    pred = extract_boxed(output)
    return float(pred is not None and same_answer(pred, gold))
```

`UNITS` is a pattern of common unit words, and `NUM` is a pattern for an integer, a decimal or a fraction of the two. Both, and the imports, are in `r1_part3_rewards.py`. This is teaching code with known gaps. An answer of `1/0` stops it with an error, and it reads `1,234,567` wrongly. A real grader should reject a division by zero without a crash. It should also read a valid number with thousands separators correctly.

Python's `Fraction` keeps numbers exact, so $$0.333$$ never equals $$\tfrac{1}{3}$$. That is on purpose: a checker that rounds would pay for a wrong answer that happens to be close.

### Method 2: the math-verify library

A hand-written checker grows one rule at a time, and it never covers everything. The `math-verify` library takes the other road. It parses LaTeX into SymPy objects, the symbolic maths library of Python, and asks SymPy whether the two are equal as maths:

```python
def accuracy_reward_lib(output, gold):
    """Method 2: math-verify parses both sides into SymPy objects and compares them as maths."""
    g = parse('$' + gold + '$')          # the gold answer, read as LaTeX
    p = parse(output)                    # the model output: math-verify finds the boxed answer itself
    return float(bool(g) and bool(p) and verify(g, p))
```

One more difference: with its default settings math-verify also reads a plain number. So `so it is 0.5`, with no box, can pass Method 2 and not Method 1. To require the box, run `extract_boxed` first, and pay 0 if the box is missing or empty. Then put its content back between dollar signs before `parse`. Without them, the library reads `10^{3}` as 10.

The later long version of the R1 paper says that its own maths grader works in a similar way.

> [!PAPER] DeepSeek-AI, arXiv v2 (4 January 2026) · Table 32 · page 78
> [![The evaluation note of the long version of the R1 paper, with use a rule-based grader and to parse expressions highlighted](/img/papers/deepseek-r1/p3-long-grader.png)](/img/papers/deepseek-r1/p3-long-grader.png)
>
> **What it says:** "Parse the final answer within \boxed{} and use a rule-based grader to determine if it equals the ground truth. Round numerical values as needed, and use 'SymPy' to parse expressions."
>
> **What it means:**
>
> This note comes from the later 86-page version of the paper, written for the evaluation of maths benchmarks. It is about tests, not training, but the picture is the one of v1. The answer is read from the box, and a program, helped by SymPy, decides if it equals the right answer.
>
> It also shows that the authors face the same spelling problem we face. "Round numerical values as needed" is a rule about when 0.333 may count as one third. Every grader has to pick such rules, and v1 does not list them.

### Where the two checkers disagree

We gave both methods 15 tricky pairs. Each model output is `The answer is \boxed{<model answer>}.`, and 1 means "reward 1":

```text
== 1b. accuracy reward on tricky pairs (the model output is "The answer is \boxed{<pred>}.")
gold                 model answer            ours   lib  note
\frac{1}{2}          0.5                        1     1  
\dfrac{3}{4}         3/4                        1     1  
-\frac{1}{2}         -0.5                       1     1  
1000                 1,000                      1     1  
18                   18 \text{ dollars}         1     1  
18                   18 dollars                 1     0  DISAGREE
3                    x = 3                      1     1  
5                    \frac{10}{2}               1     1  
1000                 10^{3}                     0     1  DISAGREE
\frac{\sqrt{2}}{2}   \sqrt{2}/2                 0     1  DISAGREE
50\%                 0.5                        0     1  DISAGREE
\{1,2\}              \{2,1\}                    0     1  DISAGREE
\frac{1}{3}          0.333                      0     0  
2\pi                 6.28                       0     0  
(1,2)                (2,1)                      0     0  
the two methods agree on 10 of 15 pairs
```

Both methods accept seven of the first eight rows; only the bare `18 dollars` splits them. Fractions, decimals, thousands separators, `x = 3` and a unit inside `\text{}` all count as right. The last three rows are right to fail. The decimal $$0.333$$ is not $$\tfrac{1}{3}$$, and $$6.28$$ is not $$2\pi$$. The point $$(2, 1)$$ is not the point $$(1, 2)$$.

The five disagreements teach the most:

| Pair | Ours | math-verify | Why |
|---|---|---|---|
| `18` vs `18 dollars` | 1 | 0 | We strip unit words. math-verify reads "dollars" as letters multiplied by 18. |
| `1000` vs `10^{3}` | 0 | 1 | We compare strings and simple fractions. SymPy computes the power. |
| `\frac{\sqrt{2}}{2}` vs `\sqrt{2}/2` | 0 | 1 | Both are the same expression. Our checker cannot read a square root. |
| `50\%` vs `0.5` | 0 | 1 | We drop the % sign, so we compare 50 with 0.5. SymPy reads 50% as 50/100. |
| `\{1,2\}` vs `\{2,1\}` | 0 | 1 | A set has no order. Only SymPy knows that these braces mean a set. |

Neither checker is "the right one". Ours is short and easy to audit. It is strict about maths it cannot read, and loose about units, names and spaces. The library knows much more maths, and it trusts its parser.

Each disagreement is a place where a right answer could get 0 or a wrong answer could get 1. In RL the two mistakes pull in opposite ways. A right answer with 0 can teach the model to avoid a good spelling. A wrong answer with 1 can teach it to repeat the mistake. This is why the paper stresses that the check must be "reliable".

### Code: a compiler and test cases

For code, the answer key is a set of tests. The checker must run code that a model wrote, so it runs it in a separate process with a time limit. An endless loop then costs two seconds for each run, not the whole training run:

```python
def run_python(program, stdin='', timeout=2.0):
    """Run a Python program in a fresh process. Returns (exit code, stdout, stderr) or None on a timeout."""
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(program)
    try:
        r = subprocess.run([sys.executable, '-I', f.name], input=stdin, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout, r.stderr
    except subprocess.TimeoutExpired:
        return None                       # an endless loop gets no reward and does not hang the trainer
    finally:
        os.unlink(f.name)


HARNESS = """
import sys, importlib.util
nonce = sys.stdin.readline().strip()           # the secret is read BEFORE the submission runs
tests = TESTS
spec = importlib.util.spec_from_file_location('submission', PATH)
sub = importlib.util.module_from_spec(spec)
try:
    spec.loader.exec_module(sub)               # run the submission as a module, inside a try
except BaseException as e:                     # BaseException also catches sys.exit() and SystemExit
    print(f'{type(e).__name__}: {e}', file=sys.stderr); sys.exit(1)
for call, want in tests:
    try:
        got = eval(call, dict(vars(sub)))      # call the submitted function
    except BaseException as e:
        print(f'{type(e).__name__} in {call}', file=sys.stderr); sys.exit(1)
    if type(got) is not type(want) or got != want:   # same type, so an object that claims to equal anything fails
        print(f'wrong: {call} == {want!r}', file=sys.stderr); sys.exit(1)
print(nonce)                                   # reached only after every test passed
"""


def code_reward_asserts(code, tests, timeout=2.0):
    """Method 1: a trusted harness imports the submission and checks each test (call, expected value) itself.
    It prints a fresh random nonce only after every test passes, so a submission that prints a success marker
    or exits early gets nothing. (Not a full sandbox: real systems also lock the process down.)"""
    nonce = secrets.token_hex(16)                                    # new for every call; not handed to the submission
    with tempfile.NamedTemporaryFile('w', suffix='.py', delete=False) as f:
        f.write(code)                                                # the submission, in its own file
    harness = HARNESS.replace('TESTS', repr(list(tests))).replace('PATH', repr(f.name))
    try:
        r = run_python(harness, stdin=nonce + '\n', timeout=timeout)
    finally:
        os.unlink(f.name)
    if r is None:
        return 0.0, 'timeout'
    code_, out, err = r
    if code_ == 0 and out.strip().splitlines()[-1:] == [nonce]:
        return 1.0, 'all tests pass'
    last = (err.strip().splitlines() or ['no nonce printed'])[-1]
    last = re.sub(r' \(tmp\w+\.py, line \d+\)', '', last)           # drop the temporary file name
    return 0.0, last[:60]


def code_reward_judge(program, cases, timeout=2.0):
    """Method 2: the way a contest judge works. Feed each input on stdin, compare stdout with the expected output."""
    passed = 0
    for inp, want in cases:
        r = run_python(program, stdin=inp, timeout=timeout)
        if r is not None and r[0] == 0 and r[1].strip() == want.strip():
            passed += 1
    return float(passed == len(cases)), f'{passed}/{len(cases)} cases'
```

Method 1 works like a unit test, but the test code is ours, not the model's. A trusted harness loads the submission as a module, calls the function on each test input, and compares the result with the expected value. It prints a secret, a random string made fresh for every call, only after the last test passes. The grader pays 1 only when that secret comes back.

Method 2 works like a contest site such as Codeforces: it feeds an input on standard input and compares what the program prints. The task is `digit_sum(n)`, the sum of the digits of `n`, with five tests. The inputs are 0, 7, 1234, 99999 and $$10^{30}$$, and the right sums are 0, 7, 10, 45 and 1. Method 1 gets the function alone. For Method 2 we add the line `print(digit_sum(int(input())))`, so the program reads a number and prints the sum.

We wrote six "model answers": one correct, and five that fail in different ways. The one that drops a digit stops its loop when only the first digit is left. It gives 0, 0, 9, 36 and 0, so only the first is right.

Why the secret? Our first version pasted the tests after the model's code and paid 1 when the output contained "ALL PASS". A submission can print those words itself and stop before any test runs. The last line of the run below shows that this two-line program, `print("ALL PASS")` then `raise SystemExit(0)`, would have earned full reward from that grader. The harness catches the early exit, and a printed marker no longer helps, because the secret is new each time.

The harness is not safe against an attack. The submission runs in the same Python process, so a program that looks for the secret can find it and print it. Do not use this code on programs you do not trust. Real training systems keep the grading outside, and run the code in a locked-down container with limits on time, memory and output.

```text
== 2. code reward: digit_sum(n), 5 hidden tests, 2 s limit
correct            Method 1 (harness): reward 1  (all tests pass)
drops a digit      Method 1 (harness): reward 0  (wrong: digit_sum(7) == 7)
endless loop       Method 1 (harness): reward 0  (timeout)
syntax error       Method 1 (harness): reward 0  (SyntaxError: expected ':')
learned the tests  Method 1 (harness): reward 0  (wrong: digit_sum(99999) == 45)
fakes the marker   Method 1 (harness): reward 0  (SystemExit: 0)
correct            Method 2 (judge)  : reward 1  (5/5 cases)
drops a digit      Method 2 (judge)  : reward 0  (1/5 cases)
endless loop       Method 2 (judge)  : reward 0  (0/5 cases)
syntax error       Method 2 (judge)  : reward 0  (0/5 cases)
learned the tests  Method 2 (judge)  : reward 0  (3/5 cases)
fakes the marker   Method 2 (judge)  : reward 0  (0/5 cases)
the two code rewards agree on all 6 programs
a grader that trusts a printed "ALL PASS": fakes the marker gets reward 1
```

Look at the "learned the tests" answer. It is a lookup table, `{0: 0, 7: 7, 1234: 10}`, that knows three of the five tests and nothing else. It passes 3 of 5 cases. With partial credit it would score 0.6 for code that cannot add digits. With all-or-nothing scoring and tests the model never sees, it gets 0. This is the first small case of a theme of this part: a reward is only as good as what it actually checks.

v1 of the paper does not say whether code rewards give partial credit, nor how many tests each problem has. The later long version describes how the team built test cases for thousands of contest problems. A model wrote programs that generate inputs, and known correct solutions filtered the bad tests.

### Format rewards

> [!PAPER] · §2.2.2 · page 6
> [![The Format rewards bullet of §2.2.2, with format reward and put its thinking process between highlighted](/img/papers/deepseek-r1/p3-format.png)](/img/papers/deepseek-r1/p3-format.png)
>
> **What it says:** "we employ a format reward model that enforces the model to put its thinking process between `<think>` and `</think>` tags."
>
> **What it means:**
>
> The accuracy reward cares only about the final answer. The format reward cares only about the shape. The paper's rule asks for the think tags. Our stricter check, below, asks for a think block and then an answer block, both with some text. Neither can tell whether the text in the think block is real reasoning.
>
> Why reward a shape? Because the shape is what lets people study the model. With the thinking in one fenced block, you can measure its length and read it. You can also see new behaviour appear, such as the "aha moment" of [Part 4](r1-zero-aha-moment.md#the-aha-moment). The tags also split the answer from the working, so a user can be shown only the answer.
>
> Note the word "model" in "format reward model". It is still a rule, a pattern match. The paper uses "reward model" for any scorer, learned or not.

v1 does not say how the two rewards combine. The later long version gives the formula.

> [!PAPER] DeepSeek-AI, arXiv v2 (4 January 2026) · §2.2, Equation 4 · page 4
> [![The format rewards paragraph of the long version, with enforcing specific formatting requirements and combined with the same weight highlighted, and Equation 4, Reward rule equals Reward acc plus Reward format](/img/papers/deepseek-r1/p3-long-eq4.png)](/img/papers/deepseek-r1/p3-long-eq4.png)
>
> **What it says:** the format reward works "by enforcing specific formatting requirements", and Equation 4 adds the two rewards: $$Reward_{\text{rule}} = Reward_{\text{acc}} + Reward_{\text{format}}$$. They are "combined with the same weight".
>
> **What it means:**
>
> The sum is the simplest possible way to join two rules. If each rule pays 0 or 1, which is how we read it, an output gets 0, 1 or 2 points. An answer that passes both checks gets 2. One that passes only the accuracy check gets 1, and so does one that passes only the format check. (By our rule, a right number with no box does not pass the accuracy check.)
>
> For GRPO only the differences inside a group matter (see [Part 2](part-2-grpo.md)). Take a group where every answer fails the accuracy check. The format reward can still give a signal there, if some answers are tidy and some are not. For a question that the model cannot solve yet, that is the only difference the rewards can show.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="The reward of one output as a two by two grid. Accuracy check and format check passed: 2. Only accuracy: 1. Only format: 1. Neither: 0."><text class="sk-t sk-b" x="300" y="40" font-size="20" text-anchor="middle">accuracy: pass</text><text class="sk-t sk-b" x="488" y="40" font-size="20" text-anchor="middle">accuracy: fail</text><text class="sk-t sk-b" x="196" y="116" font-size="20" text-anchor="end">format: pass</text><text class="sk-t sk-b" x="196" y="246" font-size="20" text-anchor="end">format: fail</text><path class="sk-f3" d="M222 58L378 58Q390 58 390 70L390 162Q390 174 378 174L222 174Q210 174 210 162L210 70Q210 58 222 58Z"/><path class="sk-l3 sk-hatch" d="M213.2 60.8 C213.2 60.8, 213.2 60.8, 213.2 60.8 M213.2 60.8 C213.2 60.8, 213.2 60.8, 213.2 60.8 M211.1 76.6 C218 71.2, 220.8 68.3, 226.6 60.7 M212 75.1 C216.4 71.7, 219.8 68.4, 224.3 61 M213.8 90 C223.2 79.9, 232 67.6, 237.3 62 M212.2 89.1 C218.5 80.6, 226 72.8, 236.7 61.2 M211.3 101.2 C224.2 90.5, 237.1 76.9, 247.2 59.5 M212.4 102.5 C223.5 89.4, 234.6 78.9, 248.7 60.8 M213.2 114.8 C223.5 102.4, 232 90.1, 260 62.8 M213.8 115.1 C230.9 97.4, 248.6 76.7, 260.4 61.8 M213.8 128.1 C228.1 111.9, 244.9 94.5, 270.7 60.2 M213.5 129.5 C232.9 105.7, 253 83.4, 272.9 61.6 M213.6 142.6 C233.3 116, 255.1 89.4, 284.1 59.3 M213.3 143.7 C230.5 123.2, 246.4 104, 284 60 M213.3 157.5 C228 136.9, 249.3 116.4, 294.8 63.4 M212.2 156.3 C233.5 132.5, 252.9 108.5, 296.6 62.3 M214.4 170 C233.2 145.3, 255.6 120.3, 308.4 60.2 M212.8 169.9 C246.9 131.6, 279.5 92.6, 309.2 60.9 M222.6 171.2 C255.1 140.9, 279.8 105.9, 318.6 59.4 M225.2 170.3 C246.9 145.8, 267.5 121.5, 321.1 61.3 M233.9 171.3 C266.5 135.7, 299.3 98.9, 333 59.3 M236.4 171.9 C267.6 135.8, 298.3 100.1, 331.7 62 M246.5 169.7 C284.9 129.5, 321.8 87.6, 344.4 62.7 M247.3 171.3 C283.7 128.3, 323.3 86, 344.2 60.9 M259.5 172.6 C282.7 146.8, 307.2 122.7, 358.2 60 M259.1 172.4 C294.4 131.4, 330.9 91.7, 356.1 60.7 M271.8 173.5 C304.5 133.5, 339.6 95.2, 368.7 63 M272.9 171.6 C291.7 148.2, 313.9 125, 367.2 61.7 M284.1 169.5 C322.9 128, 359.5 83.4, 379.8 62.4 M284.1 171.1 C312.1 140.8, 337.7 110.2, 379.3 62 M295.7 170.2 C319.2 146.4, 342.7 117.7, 386.5 66.3 M297.1 170.4 C325.7 137.9, 355.9 104.3, 387.3 66.4 M306.7 170 C331.8 144.2, 359.3 113.5, 389.5 81.4 M307 170.8 C328.7 147.8, 350 122, 387.8 80.7 M317.3 172 C344.9 142.1, 367.3 116.4, 388 93.7 M319 171 C336.6 153.2, 352 134.5, 388.7 94.1 M331.3 172.7 C348.5 149.3, 368 127.7, 389 106.6 M331.2 172.6 C347.5 152.2, 363.4 134.5, 387.9 108.5 M341.9 172.3 C354.2 160.3, 368.4 143.7, 389.4 118.9 M342.9 171.2 C355.6 157.6, 366.9 144.8, 387.7 120.2 M356.3 169.4 C368.5 158.2, 378.3 144.6, 386.7 134 M356.3 172.2 C366.2 158.4, 378.3 146.8, 388.2 133.8 M365.8 169.6 C372.9 167.4, 376.3 159.9, 387.6 146.7 M366.6 170.9 C373 165.9, 377.7 160.6, 386.4 147.8 M379 171.6 C379.8 170.2, 382.8 165.8, 386.1 162.7 M379.1 172.4 C381.7 167.5, 385.4 165.3, 386.9 162"/><path class="sk-l3" d="M222.9 59.9 C252.6 56, 286.1 56.9, 377.6 59.3 M221.8 57 C280.4 56.5, 337.4 58.1, 378.4 56.9 M378 58 C387.8 56.1, 390 60.7, 390.9 68.5 M377.8 58.4 C384.8 59.2, 388.8 62.7, 391.1 71.4 M390.3 68.1 C389 92.5, 390.3 114.4, 388 164 M390.3 70.3 C390.2 90.7, 389.5 109.7, 389 161.9 M390 162 C390.7 168, 384.6 176.1, 376.8 173.7 M391.1 160.5 C391.3 170.3, 385.7 174.1, 377.9 176 M376.6 174.4 C317.6 173.3, 255.9 175.1, 224.2 175.7 M378.6 175 C335.5 174.3, 290.7 173.8, 222 173.9 M222 174 C216.1 173.9, 212 167.9, 211.5 160.1 M220.3 172.4 C214.9 175.3, 209.9 170.9, 208.6 160.8 M208.6 160.5 C209.6 135.8, 210.4 107.3, 210.8 71.8 M210.2 161.5 C209.7 135.8, 209 110.6, 209.9 69.2 M210 70 C211.1 59.8, 215.6 57.1, 220.6 57.9 M211.2 70.9 C211.4 60.1, 213.1 56.4, 222 57.5 M222 58 C222 58, 222 58, 222 58 M222 58 C222 58, 222 58, 222 58"/><text class="sk-t sk-b" x="300" y="128" font-size="40" text-anchor="middle">2</text><path class="sk-f1" d="M410 58L566 58Q578 58 578 70L578 162Q578 174 566 174L410 174Q398 174 398 162L398 70Q398 58 410 58Z"/><path class="sk-l1" d="M409.7 58.7 C442.4 56.7, 471.3 58.8, 566.9 57.5 M410.2 58.4 C471.1 57.5, 533.2 58.5, 566.9 58.9 M566 58 C574.1 60, 578.3 64.1, 579.3 69.7 M565 58.1 C574.2 55.9, 580.1 63.7, 579.6 70.7 M578.6 68.7 C579.5 103.1, 577.2 138.6, 578.8 164 M577 70.5 C577.6 104.7, 577 139.7, 577.9 160.9 M578 162 C576.3 170.8, 572.2 173.8, 564.9 175.6 M579 162.8 C576.6 171.9, 575.9 173.2, 568.1 175.3 M567.5 175.3 C532.3 174.6, 499.7 175.6, 412.2 171.8 M566 175 C518.3 173.1, 469.6 173.9, 409.1 174.1 M410 174 C400.3 172, 400 170.6, 398.4 164 M409.4 172.4 C403.4 174.5, 398.8 170.7, 398.1 163.5 M399.9 161.7 C395.2 137.5, 397.2 116.2, 399.2 67.9 M398.9 162.2 C398.5 126.1, 398.9 90.3, 397.5 70.1 M398 70 C399.5 60.4, 400.2 57.8, 410.4 59.8 M399.7 70.2 C399.2 64, 404.5 59.1, 408.4 60.2 M410 58 C410 58, 410 58, 410 58 M410 58 C410 58, 410 58, 410 58"/><text class="sk-t sk-b" x="488" y="128" font-size="40" text-anchor="middle">1</text><path class="sk-f1" d="M222 188L378 188Q390 188 390 200L390 292Q390 304 378 304L222 304Q210 304 210 292L210 200Q210 188 222 188Z"/><path class="sk-l1" d="M220.4 187.6 C251.9 191.8, 284.9 190.8, 375.9 190.1 M222.6 187.6 C254.6 188.5, 288.5 188.8, 377.1 188.6 M378 188 C384.4 189.5, 390.6 193.1, 391.7 200.8 M376.1 187.9 C387.7 187.6, 390.4 189.7, 392 199.9 M390.9 199.2 C387.2 225.3, 389.9 256, 389.1 294 M390 200.6 C389.2 230.2, 391 260.7, 390.7 292.2 M390 292 C390.3 299.2, 388.1 306, 377 303 M390.9 290.7 C390.9 298.5, 385 302.2, 377.2 304.7 M377.9 306.1 C339.8 301.9, 305 302, 224.2 302.3 M377.3 305 C325.1 304.1, 270.3 304.1, 222.3 304.2 M222 304 C212.8 304.4, 211.9 299, 209.2 293.5 M222.6 302.5 C215.8 303.7, 211.8 300.5, 211.5 291.2 M210.9 292.8 C211.6 273.6, 210.4 250.7, 211.6 198.4 M209.4 292.8 C211.4 264.7, 210.5 236.7, 209 201 M210 200 C212 191, 213.2 188.5, 224.2 187.3 M212.1 199.5 C211.1 192.8, 214.8 186.7, 223.9 187.9 M222 188 C222 188, 222 188, 222 188 M222 188 C222 188, 222 188, 222 188"/><text class="sk-t sk-b" x="300" y="258" font-size="40" text-anchor="middle">1</text><path class="sk-fbad" d="M410 188L566 188Q578 188 578 200L578 292Q578 304 566 304L410 304Q398 304 398 292L398 200Q398 188 410 188Z"/><path class="sk-lbad" d="M411.6 186.5 C441.7 188.4, 474.4 188.6, 565.2 188.3 M411 189 C447.6 187.5, 484.3 187.2, 565.6 188.3 M566 188 C575.1 189, 578.8 192.1, 580 202 M567.7 187.7 C572 189.3, 576.6 190.7, 580.5 199.1 M579.2 199.8 C577.7 222, 576.8 243.4, 579.9 293.9 M579 200.8 C578.9 225.8, 578.8 251.7, 577.3 291.2 M578 292 C575.9 302, 575.7 303.8, 565.2 304.9 M578.7 293 C576.3 300.1, 575.1 306.4, 567.4 304 M564.4 302.6 C523.4 307.7, 486.4 306.9, 412.2 302.8 M566.9 305 C505.7 305.1, 447 304.2, 409.3 304.3 M410 304 C401.4 302.5, 399.9 301.7, 396 292.9 M411.7 302.6 C404.2 302.9, 395.7 300.3, 395.8 293.8 M397.9 294 C397.2 256.9, 397.2 222.8, 400 198.9 M398.2 291.2 C398 273.4, 398.1 253.2, 398.8 199.7 M398 200 C396 191.5, 402.2 189.2, 409.5 189.2 M396.1 198.8 C398.9 191.6, 401.1 189.3, 410.3 185.7 M410 188 C410 188, 410 188, 410 188 M410 188 C410 188, 410 188, 410 188"/><text class="sk-t sk-b" x="488" y="258" font-size="40" text-anchor="middle">0</text><text class="sk-t sk-b" x="300" y="350" font-size="22" text-anchor="middle">reward = accuracy + format</text><text class="sk-t" x="300" y="380" font-size="20" text-anchor="middle">Each rule pays 1 point by itself.</text></svg><figcaption>In short: the reward is the accuracy point plus the format point. An answer that passes both checks scores 2, one check scores 1, and neither scores 0.</figcaption></figure>

Written as one equation, with our own strict version of the format rule. The paper describes it only in words, and names only the think tags:

$$
r(o) = r_{\text{acc}}(o) + r_{\text{format}}(o), \qquad r_{\text{format}}(o) = \begin{cases} 1 & \text{if } o \text{ has the shape } \texttt{<think>}\dots\texttt{</think> <answer>}\dots\texttt{</answer>} \\ 0 & \text{otherwise.} \end{cases}
$$

Read it left to right. The symbol $$r(o)$$ is the reward of output $$o$$. The term $$r_{\text{acc}}$$ is the accuracy reward from above. The term $$r_{\text{format}}$$ is 1 when the output has the shape that [Table 1](r1-reward-hacking-and-the-template.md#training-template) asks for, and 0 when it does not.

The equal weights are a choice, and they have an effect. Take a group of four with rewards 2, 1, 1 and 0: both checks passed, accuracy only, format only, neither. The mean is 1 and the std is 0.707 (dividing by $$G$$), so the advantages are $$+1.414$$, 0, 0 and $$-1.414$$. An answer that passes only the accuracy check gets no more push than one that passes only the format check. Only the answer that passes both is pushed up.

<figure class="fig"><svg viewBox="0 0 972 190" role="img" aria-label="The reward pipeline for one output: check the format, extract the last boxed answer, normalise and compare it with the gold answer, then add the format reward and the accuracy reward. Each check that fails gives zero for its part."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-2" x="20.0" y="40.0" width="244.0" height="70.0" rx="8"/><text class="t-note" x="142.0" y="60.0" text-anchor="middle">model output</text><text class="t-mono" x="142.0" y="80.0" text-anchor="middle">&lt;think&gt; ... &lt;/think&gt;</text><text class="t-mono" x="142.0" y="96.0" text-anchor="middle">&lt;answer&gt; \boxed{18} &lt;/answer&gt;</text><rect class="box-1" x="286.0" y="40.0" width="150.0" height="70.0" rx="8"/><text class="t-note" x="361.0" y="60.0" text-anchor="middle">1. format check</text><text class="t-tick" x="361.0" y="80.0" text-anchor="middle">tags in order?</text><text class="t-tick" x="361.0" y="96.0" text-anchor="middle">nothing outside?</text><line class="path" x1="266.0" y1="75.0" x2="283.0" y2="75.0" marker-end="url(#ah-on)"/><rect class="box-1" x="458.0" y="40.0" width="150.0" height="70.0" rx="8"/><text class="t-note" x="533.0" y="60.0" text-anchor="middle">2. extract answer</text><text class="t-mono" x="533.0" y="80.0" text-anchor="middle">last \boxed{...}</text><text class="t-mono" x="533.0" y="96.0" text-anchor="middle">count the braces</text><line class="path" x1="438.0" y1="75.0" x2="455.0" y2="75.0" marker-end="url(#ah-on)"/><rect class="box-1" x="630.0" y="40.0" width="150.0" height="70.0" rx="8"/><text class="t-note" x="705.0" y="60.0" text-anchor="middle">3. compare</text><text class="t-tick" x="705.0" y="80.0" text-anchor="middle">normalise, then</text><text class="t-tick" x="705.0" y="96.0" text-anchor="middle">equal to gold 18?</text><line class="path" x1="610.0" y1="75.0" x2="627.0" y2="75.0" marker-end="url(#ah-on)"/><rect class="box-on" x="802.0" y="40.0" width="150.0" height="70.0" rx="8"/><text class="t-note" x="877.0" y="60.0" text-anchor="middle">4. reward</text><text class="t-tick" x="877.0" y="80.0" text-anchor="middle">format + accuracy</text><text class="t-tick" x="877.0" y="96.0" text-anchor="middle">= 1 + 1 = 2</text><line class="path" x1="782.0" y1="75.0" x2="799.0" y2="75.0" marker-end="url(#ah-on)"/><line class="edge" x1="361.0" y1="110.0" x2="361.0" y2="140.0" marker-end="url(#ah)"/><rect class="box-ghost" x="283.0" y="142.0" width="156.0" height="28.0" rx="6"/><text class="t-tick" x="361.0" y="161.0" text-anchor="middle">format reward 0</text><line class="edge" x1="533.0" y1="110.0" x2="533.0" y2="140.0" marker-end="url(#ah)"/><rect class="box-ghost" x="455.0" y="142.0" width="156.0" height="28.0" rx="6"/><text class="t-tick" x="533.0" y="161.0" text-anchor="middle">no box: accuracy 0</text><line class="edge" x1="705.0" y1="110.0" x2="705.0" y2="140.0" marker-end="url(#ah)"/><rect class="box-ghost" x="627.0" y="142.0" width="156.0" height="28.0" rx="6"/><text class="t-tick" x="705.0" y="161.0" text-anchor="middle">not equal: accuracy 0</text><text class="t-title" x="20.0" y="22.0" text-anchor="start">One output, four steps, one number</text></svg><figcaption>The reward of one output in four steps. The format check and the accuracy check are separate, so an answer that passes only one of them, whichever it is, scores 1.</figcaption></figure>

The paper names only the think tags in §2.2.2, but the template also asks for answer tags. Our format check asks for both, in order, with nothing outside them.

### Method 1 and Method 2: a regex and a parser

The usual way to check a shape is one regular expression:

```python
FORMAT_RE = re.compile(r'^\s*<think>(.*?)</think>\s*<answer>(.*?)</answer>\s*$', re.DOTALL)


def format_reward_regex(output):
    """Method 1: one regular expression for the whole output."""
    return float(FORMAT_RE.match(output) is not None)
```

The second way reads the tags in order and checks each rule by name. It is longer, but every rule is a line you can read:

```python
TAG = re.compile(r'</?(think|answer)>')


def format_reward_parser(output):
    """Method 2: read the tags in order and check every rule by name."""
    tags = [(m.group(0), m.start(), m.end()) for m in TAG.finditer(output)]
    if [t[0] for t in tags] != ['<think>', '</think>', '<answer>', '</answer>']:
        return 0.0, 'tags: ' + ' '.join(t[0] for t in tags) if tags else 'no tags'
    (_, _, a), (_, b, c), (_, d, e), (_, f, g) = tags
    if output[:tags[0][1]].strip():
        return 0.0, 'text before <think>'
    if output[g:].strip():
        return 0.0, 'text after </answer>'
    if output[c:d].strip():
        return 0.0, 'text between the blocks'
    if not output[a:b].strip():
        return 0.0, 'empty think'
    if not output[e:f].strip():
        return 0.0, 'empty answer'
    return 1.0, 'ok'
```

We ran both on eight outputs for one GSM8K question. Janet's ducks lay 16 eggs; she eats 3, bakes with 4, and sells the rest at 2 dollars each. So the right answer is $$(16 - 3 - 4) \times 2 = 18$$:

```text
== 3. format reward: regex (Method 1) vs parser (Method 2)
good                 regex 1  parser 1  (ok)
no tags              regex 0  parser 0  (no tags)
no answer tags       regex 0  parser 0  (tags: <think> </think>)
text before          regex 0  parser 0  (text before <think>)
text after           regex 0  parser 0  (text after </answer>)
empty think          regex 1  parser 0  (empty think)   DISAGREE
two think blocks     regex 1  parser 0  (tags: <think> </think> <think> </think> <answer> </answer>)   DISAGREE
answer inside think  regex 1  parser 0  (tags: <think> <answer> </answer> </think> <answer> </answer>)   DISAGREE
```

The regex looks strict, but `.*?` can match anything, including nothing and including more tags. So an empty think block passes. So does an output with a second think block, or a fake answer inside the thinking. The parser rejects all three.

The empty think block matters most. A model that writes `<think></think>` and then the answer gets the full format reward from the regex, with no visible reasoning. The parser asks for some text, but one dot is enough for it. Neither rule can judge the reasoning itself.

Under RL, a hole like this is dangerous. The model tries millions of outputs, and every one that falls into the hole is paid.

> [!TAKEAWAYS] Key takeaways
> - The reward carries all the feedback about the task, so it decides what the model learns. (GRPO adds only a weak pull toward the reference model.) R1-Zero uses two rule-based rewards, not a neural network.
> - A reward model of RLHF learns from comparisons. Its loss is minus the log of the chance that the chosen answer wins, and only the difference of two scores counts.
> - The accuracy reward checks the final answer. For maths it reads the answer from a fixed place, such as a box, and compares it with the known answer. For code it runs predefined tests.
> - The paper's format reward asks for think tags. Our stricter parser asks for a think block with some text, then an answer block with some text. Neither can judge the reasoning. The later long version adds the two rewards with equal weight, so in our version each output scores 0, 1 or 2.
> - A maths checker is harder than it looks. A one-line regex breaks on nested braces, and our checker and the math-verify library disagreed on 5 of 15 tricky answer pairs.
> - A loose format rule has holes too: our regex paid for an empty think block, and the parser did not.

Next: [why the authors refused a learned reward](r1-reward-hacking-and-the-template.md#why-not-a-neural-reward-model), and the prompt that starts training.


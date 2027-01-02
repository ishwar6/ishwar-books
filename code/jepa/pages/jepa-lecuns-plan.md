---
title: "LeCun's Plan: Six Modules and a World Model in the Middle"
description: "The machine that Yann LeCun proposed in 2022: what its six parts do, how planning means making one cost small, and what has been built so far."
date: 2027-01-02
tags: [jepa, world-models, history]
series: "JEPA, From the Ground Up"
group: 1
motif: blocks
accent: "#4fd1a1"
---

A teenager who has never driven a car can learn it in about **20 hours**. The best self-driving systems need millions or billions of labelled examples, and millions of trials in a simulator. With this comparison Meta opened [its post of 23 February 2022](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/) about the ideas of Yann LeCun. It is an illustration, not a measurement.

What does the teenager have that the car does not? LeCun's answer: an idea of how the world works, learned in the years before, mostly by watching. The teenager may never have driven on snow, says the post, but knows that it is slippery. So they can imagine a crash, and they do not have to cause one to learn from it.

Such an inner picture is a **world model**. LeCun drew a whole machine around it, and JEPA is his way to train the part in the middle. This page shows the machine, calculates a small plan with it, and says which parts exist today.

> [!TIP] The whole idea in one minute
> The machine has six parts. **Perception** says how the world is now, and the **actor** proposes actions. The **world model** imagines what they would lead to. The **cost** says how bad that would be. **Memory** keeps the states and their costs. The **configurator** sets up the others for the task.
>
> To decide means to search for the actions with the smallest imagined cost. Take the first one, look again, and plan again.

> [!NOTE] Our sources
> The plan was published as a position paper in June 2022, [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf). We could not download that paper, so this page does not quote it. It uses three open sources. They are Meta's post of February 2022, the [lecture notes](https://arxiv.org/abs/2306.02572) of Anna Dawid and LeCun, and [LeCun's slides](https://www.ece.uw.edu/wp-content/uploads/2024/01/lecun-20240124-uw-lyttle.pdf) of January 2024. Each fact below names its source.

## The six parts

{{SK:modules|In short: the world model stands in the middle. The actor asks "what if?", the world model answers, and the cost says how bad that is. The world itself is only touched at the end.}}

| Module | Its job | Does it learn? |
|---|---|---|
| Perception | estimates the state of the world now | yes |
| World model | fills in what perception misses, and predicts future states for imagined actions | yes |
| Cost: intrinsic | measures discomfort now: damage, a broken rule, wasted energy | no, it is fixed |
| Cost: critic | predicts the discomfort that will come later | yes |
| Actor | proposes sequences of actions and finds the cheapest | yes |
| Short-term memory | keeps states, imagined states and their costs | a store |
| Configurator | sets up the other modules for the task | yes |

The jobs are from Meta's post. That makes seven rows for six modules, because the cost has two halves.

> [!PAPER] Dawid and LeCun (2023), Introduction to Latent Variable Energy-Based Models · Figure 1 · page 6
> [![A drawing of a brain with labels for configurator, perception, world model, actor, short-term memory and the two halves of the cost. An arrow called action goes to the Earth, and an arrow called percept comes back](/img/jepa/papers/g1-six-modules.png)](/img/jepa/papers/g1-six-modules.png)
>
> **What it says:** An autonomous AI has separate parts. The intrinsic cost is "not trainable, hard-wired". The critic is trainable and predicts the future intrinsic cost.
>
> **What it means:**
>
> The brain is decoration, so do not look for real brain areas. The important thing is the split of the cost.
>
> Why must one half stay fixed? A machine that may change its own goals can make itself happy by lowering the bar. So the basic needs are built in and no training touches them.
>
> The critic is different. It is like the experience that tells you, long before the pain, that this path ends badly. That must be learned. The notes add that culture, norms and other people act on the critic.

LeCun's later slides split the cost in another way: a **task objective** (how far is the goal?) and **guardrail objectives** (what must never happen?). The guardrails are fixed too. This is the basis of a large claim on those slides, that such a machine could be safe and controllable "by design, not by fine-tuning". No experiment on the slides tests this claim.

We add two remarks of our own. A guardrail can only protect against what the world model predicts correctly. And a cost is not a wall: if breaking the rule saves more than it costs, the cheapest plan breaks it. To be safe, a rule must be a hard limit or cost more than any goal is worth.

## To plan is to make a cost small

The actor does not know the best action. It searches for it. In our notation:

$$
\begin{aligned}
a^*_{0:H-1} &= \arg\min_{a_0, \dots, a_{H-1}} J, \qquad J = \sum_{t=0}^{H-1} c(s_t, a_t) + C(s_H) \\
s_{t+1} &= g_\phi(s_t, a_t), \qquad s_0 = f_\theta(x)
\end{aligned}
$$

- $$s_0$$ is the embedding of what the machine sees now. The encoder $$f_\theta$$ is the perception module.
- $$g_\phi$$ is the predictor. It takes a state and an action $$a_t$$ and gives the next state. It is the world model.
- $$c$$ is the cost of one step, $$C$$ the cost of the place where the plan ends, and $$J$$ the cost of the whole plan.
- $$H$$ is the **horizon**: how many steps we look ahead.
- $$\arg\min$$ means: the actions that make the sum smallest.

The actions are no output of a network here. They are the **answer of a search**. During the search the weights stay as they are.

One thing is missing in these lines. Nobody knows the wind in advance. In the full plan the predictor gets a latent $$z_t$$ for it. Then one plan has many futures, and the machine needs a rule, for example the smallest **average** cost. We leave $$z_t$$ out here.

### By hand

A cart stands at 0 on a straight rail. The goal is at 3. It has two steps, and each action adds to its place: $$s_{t+1} = s_t + a_t$$. Being far from the goal costs, and so does energy. To keep it short we count the distance only at the end:

$$
J = (s_2 - 3)^2 + \tfrac12\,(a_0^2 + a_1^2), \qquad s_2 = a_0 + a_1
$$

LeCun wants every module to be differentiable, so that the search can follow the slope. The slope for each action is

$$
\frac{\partial J}{\partial a_0} = 2\,(a_0 + a_1 - 3) + a_0
$$

and the same with $$a_1$$ at the end. Start with "do nothing" and go down the slope, both actions at once, with a step size of 0.1:

| Round | Both actions | Ends at | Cost | Slope |
|---|---|---|---|---|
| 0 | 0 | 0 | 9 | −6 |
| 1 | 0.6 | 1.2 | 3.24 + 0.36 = 3.60 | −3 |
| 2 | 0.9 | 1.8 | 1.44 + 0.81 = 2.25 | −1.5 |
| 3 | 1.05 | 2.1 | 0.81 + 1.10 = 1.91 | −0.75 |
| ... | 1.2 | 2.4 | 0.36 + 1.44 = **1.80** | 0 |

Each round halves the distance to 1.2, because $$a - 0.1\,(5a - 6) = 0.5\,a + 0.6$$. This cost is a bowl with one lowest point, so the slope must lead there. With a learned world model the landscape has many valleys, and the search can get stuck in a bad one.

The best plan stops at 2.4 and not at 3. That is no mistake. The last part of the way costs more energy than it saves. **The cost decides what the machine wants.** Write a careless cost, and it will look for a careless plan with great care.

Notice what did not happen. The cart never moved while it planned. A learner that can only try things out in the real world must pay there for each bad idea.

### Then look again

Now the cart does its first action, 1.2, and a wind that nobody predicted pushes it back by 0.6. It stands at 0.6. The old plan says: go 1.2 again. That would end at 1.8, and from here it costs 1.44 + 0.72 = 2.16.

Now let it plan again from where it really is. One step is left, so $$J = (0.6 + a - 3)^2 + \tfrac12 a^2$$, with the slope $$3a - 4.8$$. The best last action is 1.6. It ends at 2.2 and costs 0.64 + 1.28 = **1.92**.

To plan many steps, do only the first one, look, and plan again is an old method of engineers, called model-predictive control, MPC. The notes, the post and the slides all make this comparison. Learned models were used in this way before, for example by [Nagabandi and others in 2017](https://arxiv.org/abs/1708.02596). LeCun's proposal is to learn the model **in embeddings**, mostly by watching, and on several levels. [The page on planning](jepa-planning.md) does it with a real search.

{{SCENE:jp_g1_plan|A cart on a floor with a hole. Orange: the thirteen plans it imagines. The thick one is the cheapest of them: short, and away from the hole. Blue: where it really went. A side wind, which its world model does not know, pushes it at every step. "Plan once" follows the first plan with closed eyes. "Look again" plans after every step.}}

### Two ways to act

You do not plan every step when you walk. The lecture notes compare this with two kinds of thinking that the psychologist Daniel Kahneman described. "System 1" is fast and without thought, like one pass through a network. "System 2" is slow and weighs the results, like the search above.

Articles about the 2022 paper usually call the two **Mode-1** and **Mode-2**. In Mode-1 a trained reaction goes directly from perception to action. Mode-2 plans with the world model. They also say that plans from Mode-2 can teach Mode-1, as slow practice becomes a habit. We have not read this part in the paper itself, so take the names from here and not the details.

## A plan for the trip, a plan for the steps

How do you travel from an office in New York to Paris? You do not plan the movement of each muscle. LeCun's slides use this example. At the top the plan is: get to the airport, take a plane. "Be at the airport" then becomes the **goal** of the level below: go down to the street, take a taxi. That becomes the goal of the next level, and so on.

{{SK:floors|In short: the upper floor plans few, large steps with few details. Each step it predicts is the goal for the floor below.}}

The slides give the rule in one line: the predicted state at level $$k$$ sets the task for level $$k-1$$. As a cost, in our notation:

$$
C^{(k-1)} = D\big(f^{(k)}(s^{(k-1)}_{\text{end}}),\ \hat s^{(k)}_{1}\big)
$$

$$\hat s^{(k)}_1$$ is the first state that the upper level predicts, and $$s^{(k-1)}_{\text{end}}$$ is where the plan of the lower level ends. The two levels use different numbers. So the encoder $$f^{(k)}$$ of the upper level first translates the lower state, and then $$D$$ compares.

Small numbers show why this helps. Take 60 steps with 2 choices each. A search over all of them has $$2^{60}$$ plans, a number with 19 digits. Now let the upper level choose between 2 ways for each block of ten steps. That makes $$2^6 = 64$$ plans on top. Then each of the six blocks needs $$2^{10} = 1024$$ plans, so 6,208 in all.

This has a price. If the upper level chose badly, the lower one cannot repair it, and the best plan may never be seen.

It also helps the predictions. Meta's post has a nice example. "A cook is making crêpes" lets you predict the next ten minutes: flour, milk, eggs, a hot pan. The path of the cook's hand can be predicted for a moment only. **Less detail, longer view.**

> [!PAPER] Dawid and LeCun (2023), Introduction to Latent Variable Energy-Based Models · Figure 11 · page 22
> [![Two JEPAs on top of each other. The lower one predicts the embedding of the next input. The upper one takes the embeddings of the lower one and predicts the embedding of a later input](/img/jepa/papers/g1-hjepa.png)](/img/jepa/papers/g1-hjepa.png)
>
> **What it says:** The lower JEPA-1 makes "short-time predictions based on many details". The higher JEPA-2 makes predictions for the longer term with fewer details.
>
> **What it means:**
>
> Follow the blue arrows up. The second encoder does not read the picture. It reads the embedding of the first one, and it may drop more. So each floor has its own predictor, its own comparison and its own idea of what matters.
>
> This is a drawing of 2022, not a result. The slides of January 2024 still list it under work on "toy planning problems". Trained versions came in 2026. In October came one that is close to this drawing, with its own embeddings on each floor, and [it has its own page](jepa-hierarchy.md).

## What LeCun tells others to give up

One slide of January 2024 makes the plan into four pieces of advice. They are short and sharp, so they are often quoted. Here they are with a remark of ours on each.

| Give up | Use in its place | Our remark |
|---|---|---|
| generative models | joint embedding | the reason is the wasted detail. [The blur alone](jepa-why-not-pixels.md) is no longer a good reason |
| probabilistic models | energy-based models | the score alone does not say how probable an answer is. [Two pages](jepa-energy.md) weigh this |
| contrastive methods | regularised methods | not all JEPAs follow: VL-JEPA is trained with a contrastive loss |
| reinforcement learning | model-predictive control | the slide itself allows an exception |

The exception is often left out. The slide says to use reinforcement learning when a plan does not give the predicted result, to adjust the world model or the critic. In an [interview of March 2024](https://lexfridman.com/yann-lecun-3-transcript/) LeCun also said that it should not be abandoned completely. But its use should be small, because it needs so many samples.

## What exists, and what is still a drawing

The post ends with honest words: many parts "are still to be defined", and the effort comes with "no guarantees of success". Five years later the plan looks like this, as far as this section covers it:

| Part | State at the start of 2027 |
|---|---|
| Perception | built: [I-JEPA](jepa-i-jepa.md), [V-JEPA](jepa-v-jepa.md) and their followers |
| World model with actions | built for robot arms and small simulated worlds: [V-JEPA 2-AC](jepa-robots.md), [LeWorldModel](jepa-leworldmodel.md) |
| Planning by search | works for short tasks. Long ones are [the weak point](jepa-good-prediction-bad-plan.md) |
| Hierarchy | trained in 2026. [One system](https://arxiv.org/abs/2604.03208) plans on two levels with one embedding space, also on a real robot arm. [H-JEPA](jepa-hierarchy.md) of October learns a space for each level, so far in simulation and on recorded robot videos |
| Cost | usually just the distance to a goal picture. We found no built-in needs and rarely a learned critic |
| Latent $$z$$ | missing in most models. [S-JEPA](https://arxiv.org/abs/2611.09302) of November 2026 trains one, for photos |
| Memory, configurator | we found no JEPA paper that trains them as the plan describes |

So JEPA, the learning part, has grown a lot. The machine around it is still mostly a drawing. Do not confuse the two when somebody says that "JEPA plans" or "JEPA reasons".

LeCun's own list of open problems, on slide 75 of January 2024, agrees with much of this. It names a JEPA with a latent $$z$$ that may hold only a little information, and learning the cost. It also names planning when the future is uncertain or the world model is partly wrong.

## Summary

- The plan has six modules: perception, world model, cost, actor, short-term memory and configurator.
- The cost has a fixed half (basic needs, rules) and a learned half, the critic.
- To plan is to search for actions that make the imagined cost small. The weights do not change during the search.
- In the cart example, the slope leads from cost 9 to 1.80. After a surprise, the rest of the way cost 1.92 with a new plan and 2.16 with the old one.
- This is model-predictive control with a learned model: take the first step, look, plan again.
- H-JEPA puts such models on top of each other. What the upper level predicts is the goal of the level below.
- Perception and small world models exist. The configurator and the memory are still mostly on paper, and a real $$z$$ is rare.

**Next:** [Where JEPA came from](jepa-where-it-came-from.md). Thirty years before the name, two papers had the same idea and the same problem.

## References

1. Meta AI. [*Yann LeCun on a vision to make AI systems learn and reason like animals and humans*](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/). 23 February 2022.
2. A. Dawid, Y. LeCun. [*Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence*](https://arxiv.org/abs/2306.02572). 2023.
3. Y. LeCun. [*Objective-Driven AI*](https://www.ece.uw.edu/wp-content/uploads/2024/01/lecun-20240124-uw-lyttle.pdf), slides of a lecture at the University of Washington. 24 January 2024. Modules: slide 31. MPC: 33. Hierarchy: 35 to 37. Advice: 50. Open problems: 75.
4. Y. LeCun. [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf), version 0.9.2. 27 June 2022. Not read for this page.
5. L. Fridman. [*Yann LeCun: Meta AI, Open Source, Limits of LLMs, AGI and the Future of AI*](https://lexfridman.com/yann-lecun-3-transcript/), transcript. March 2024.
6. W. Zhang et al. [*Hierarchical Planning with Latent World Models*](https://arxiv.org/abs/2604.03208). Preprint, April 2026.

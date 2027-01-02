---
title: "What Is a World Model? From Craik to Dreamer, Genie and JEPA"
description: "A world model predicts what happens next if you act. Four families, from Dreamer and MuZero to Genie and JEPA, and which question each one can answer."
date: 2027-01-02
tags: [jepa, world-models, history, robotics]
series: "JEPA, From the Ground Up"
group: 6
motif: timeline
accent: "#4fd1a1"
---

You see one photo of a ball on a table. It lies exactly in the middle. Where will it be one second from now?

You cannot say. Perhaps it rolls to the right, perhaps to the left, perhaps it does not roll at all. All three films contain this same photo.

Now somebody hands you the photo from one second earlier, with the ball further to the left. If nothing pushes the ball, the answer is easy at once.

In 2018, two researchers built a machine that carries such an answer in its head. It looked at a racing game, learned what comes next, and then drove. The part that held the steering wheel had only **867** numbers to learn. All the rest, 4.8 million numbers, was a model of the world.

> [!TIP] The whole idea in one minute
> A **world model** is a network that answers one question: what happens next **if I do this**? It takes the state of the world and an action, and gives the next state. With it, a machine can try actions in its head first. People have built four kinds: some draw the next picture, some also predict a reward, some predict only the reward and what follows from it. A JEPA world model looks at pictures too, but it predicts only the **embedding** of the next one. It needs no redrawn pixels and no reward.

## A small copy of the world in the head

The idea is older than machine learning. In 1943 the psychologist Kenneth Craik published *The Nature of Explanation*. [A later summary of the book](https://fs.blog/the-nature-of-explanation/) quotes him on an organism that carries a "small-scale model" of external reality "and of its own possible actions" in its head. We have this wording only from that summary, not from the book itself.

Look at the second half of the quote. The model holds the world **and the actions**. That is the difference between a film and a world model. A film shows what happened. A world model shows what would happen if you pushed the ball.

> [!DEFINITION] World model
> A network that predicts the next state of the world from the current state and an action. Used again and again on its own guesses, it can imagine a whole future for a list of actions.

{{SK:wm_step|In short: a policy gives an answer, a world model gives consequences. The same world model can serve many goals, because the goal is given later.}}

We write $$s_t$$ for the state at time $$t$$ and $$a_t$$ for the action. The model is the predictor $$g_\phi$$, and the hat marks its guess:

$$
\hat s_{t+1} = g_\phi(s_t, a_t)
$$

A small example: the agent stands at $$s_t = (2, 2)$$ and the action is one step to the right, $$a_t = (1, 0)$$. In an empty room a good model answers $$\hat s_{t+1} = (3, 2)$$. In another room, with a wall just right of that place, a model of that room must answer $$(2, 2)$$. Nobody wrote the wall into it. It saw in its films that this step does not work.

The word **state** hides a difficulty, and the photo of the ball has shown it already.

## State and picture are not the same

{{SK:wm_same|In short: two films share the picture in the middle. Everything after it is different. So this picture is not yet the state of the world.}}

Let the table be a line. The ball is at 5 now. In film 1 it moves by +1 per picture, in film 2 by −1, and nothing pushes it. So the next places are 6 and 4, and both films are equally frequent.

Take a model that sees only the picture "ball at 5" and gives one answer. With a squared error, its loss for the answer $$m$$ is

$$
\tfrac12 (m-6)^2 + \tfrac12 (m-4)^2
$$

Try some answers. For $$m = 6$$ the loss is $$0 + \tfrac12 \cdot 4 = 2$$. For $$m = 5$$ it is $$\tfrac12 + \tfrac12 = 1$$. That is the minimum: the average of the two futures. So the best model says that the ball stays where it is, and that is the one thing it never does.

Now give it two pictures, "4, then 5". The last move was +1, so the answer is $$5 + (5 - 4) = 6$$. For "6, then 5" it is $$5 + (5 - 6) = 4$$. The loss is 0.

{{SCENE:jp_g6_state|Two films with the same picture "now". With one picture, the guess lies between the two futures. With two pictures, and nothing that pushes the ball, it meets both. The numbers are the ones from the text.}}

So we separate two words. The **observation** $$o_t$$ is what the camera gives: one picture. The **state** $$s_t$$ is everything from the past that matters for the future: here, place and velocity (speed with its direction). In practice it is built from a window of the last $$k$$ pictures and the actions between them:

$$
s_t = f_\theta(o_{t-k+1}, \dots, o_t,\; a_{t-k+1}, \dots, a_{t-1})
$$

A window is only an approximation: what happened before it is lost. Engineers call a world with this difficulty *partially observable*. Almost every world with a camera is one.

> [!PAPER] Hafner et al. (2019), PlaNet · §2 · page 2
> [![A sentence of the PlaNet paper on images and states](/img/jepa/papers/g6-planet-state.png)](/img/jepa/papers/g6-planet-state.png)
>
> **What it says:** single pictures "generally do not reveal the full state of the environment".
>
> **What it means:** one frame hides the speed, and also everything behind a box or outside the picture. A world model needs a memory. PlaNet uses a recurrent network for it. Later models simply look at the last two, three or five pictures. A study from 2025 found that the step from one picture to two [brings the largest gain in planning](jepa-dino-wm-and-pldm.md). Our example offers the likely reason: two pictures show motion.

## 2018: eye, memory, hand

David Ha and Jürgen Schmidhuber gave the modern field its name with the paper "World Models". They say openly that they distil ideas from a series of papers between 1990 and 2015. So 2018 is not the birth of the idea. It is the year when it got its name and drove a racing game.

> [!PAPER] Ha and Schmidhuber (2018), World Models · §2 · page 2
> [![The three parts V, M and C over three time steps](/img/jepa/papers/g6-world-models-vmc.png)](/img/jepa/papers/g6-world-models-vmc.png)
>
> **What it says:** the agent consists of three parts that work together: "Vision (V), Memory (M), and Controller (C)". The letter z in the figure is the embedding of a picture, which we call $$s$$.
>
> **What it means:** V turns a picture into 32 numbers. M is a recurrent network with 256 numbers of memory, called h. It predicts the next 32 numbers from the current ones, the action and its memory. It gives no single answer but a mixture of bell curves, so it can say "left or right". C is the hand: it reads both lists and gives the three controls, steering, gas and brake.

The hand is one linear layer:

$$
a_t = W_c\,[s_t\; h_t] + b_c
$$

Here $$[s_t\; h_t]$$ is the two lists one after the other, $$W_c$$ is a table of weights and $$b_c$$ three offsets. (The program then squeezes the three results into the allowed range.) Count the numbers: $$(32 + 256) \times 3 + 3 = 867$$. V has 4,348,547 numbers and M has 422,368. The eye and the memory learned from pictures of random driving, without any score. Only the small hand knew what a good drive is.

The authors report 906 ± 21 points over 100 drives. In a second game, eye and memory learned from 10,000 recorded games. Then the hand trained only **inside the dream**: M invented the game, and the real game was the exam. In a dream that was too predictable, the hand learned to cheat. It survived 2,086 steps there, and 193 in the real game. With more chance in the dream, it survived 1,092 real steps.

One weakness stayed, and it leads to everything else in this section. V learned to redraw pictures. So it spends its 32 numbers on what fills many pixels, even if it does not matter. A tiny thing that decides the game can be lost.

## Four answers to one question: what must be right?

{{SK:wm_kinds|In short: every kind is honest about what it was trained for. It is good at that, and it owes you nothing else.}}

### Draw and score: PlaNet and Dreamer

PlaNet (2018) keeps a state, and learns to redraw the picture and to predict the **reward** from it. The reward is the number that a game or an engineer gives for good behaviour. To act, PlaNet searches. It imagines 1,000 lists of 12 actions, ten times over, and adds up the predicted rewards. Each time it keeps the best 100, and at the end it does the first action of their average. It never draws a picture while it plans.

Dreamer (2019) keeps this model but does not search when it acts. Two more networks learn **inside the imagination**: the actor proposes actions, and the critic says how good a state is. DreamerV3 does this with one setting on more than 150 tasks. Its authors report the first diamonds in Minecraft from scratch, without films of human players.

The loss of DreamerV3 has three parts, here in short form:

$$
\mathcal L = 1 \cdot \mathcal L_{\text{pred}} + 1 \cdot \mathcal L_{\text{dyn}} + 0.1 \cdot \mathcal L_{\text{rep}}
$$

$$\mathcal L_{\text{pred}}$$ asks that picture, reward and the end of the game can be read from the state.

The other two compare two states: a guess made before the picture is seen, and the state that the encoder finds with the picture. $$\mathcal L_{\text{dyn}}$$ moves only the guess, towards the encoder's state. $$\mathcal L_{\text{rep}}$$ moves only the encoder's state, a little, towards the guess. These two alone would be content with a [collapse](jepa-collapse.md): a state that is always the same is easy to guess. The first part works against it, because an empty state redraws the picture badly.

### Score only: MuZero

MuZero (2019) plays Go, chess, shogi and Atari games. Its search has no simulator of the rules. It is told only which moves are legal in the real position. It imagines too, but it never draws.

> [!PAPER] Schrittwieser et al. (2020), MuZero · §1 · page 2
> [![The paragraph on the hidden state of MuZero](/img/jepa/papers/g6-muzero-state.png)](/img/jepa/papers/g6-muzero-state.png)
>
> **What it says:** there is "no direct constraint or requirement" that the hidden state holds what is needed to redraw the observation. It is free to hold whatever helps to predict values and moves.
>
> **What it means:** MuZero dropped pixels years before the word JEPA existed. So "no decoder" is not the new part of JEPA. The difference is the teacher. MuZero learns from the **reward of one game**. Its state keeps what matters for winning this game, and may drop the rest.

In training, it imagines $$K$$ steps along the moves that were really played. At each step it compares three guesses with three targets: the reward, the value and the move.

$$
\mathcal L_t = \sum_{k=0}^{K} \ell^r(u_{t+k}, r_t^k) + \ell^v(G_{t+k}, v_t^k) + \ell^p(\pi_{t+k}, p_t^k)
$$

The first letter in each bracket is the target, the second the guess.

- **Reward**, $$u$$ and $$r$$: what the game paid at this step. In board games this term is left out.
- **Value**, $$G$$ and $$v$$: in board games the final result. In Atari, the rewards of the next ten steps plus the model's own estimate of the rest.
- **Move**, $$\pi$$ and $$p$$: not the move that was played, but how often the search visited each move.

(The paper writes z for the value target, and adds a small term that keeps the weights small.) No picture appears anywhere.

TD-MPC2 (2023) stands between the families. It predicts the next embedding, and the paper itself calls this term "joint-embedding prediction". It also predicts reward and value. One network with 317 million numbers learned 80 control tasks in simulation. It uses the reward as an anchor: that is what gives its embeddings a meaning.

### Draw the future: Sora, Genie, Cosmos

The third kind makes video. Genie (2024) learned from about 30,000 hours of platform games, and nobody told it which buttons were pressed. It had to invent its own small set of actions. Google DeepMind's page for Genie 3 (August 2025) reports worlds in 720p and 24 pictures per second that you can walk through in real time. The model card of Genie 4 (October 2026) still names complex physics as an open problem.

OpenAI called its video model Sora a step towards "simulators" of the world in February 2024. [The same page](https://openai.com/index/video-generation-models-as-world-simulators/) says that it does not model glass shattering correctly. It takes text, pictures and video, but no actions, so by our definition it is not a world model. OpenAI [ended the Sora app in April 2026 and its API in September 2026](https://help.openai.com/en/articles/20001152-what-to-know-about-the-sora-discontinuation).

NVIDIA's Cosmos (2025) has open weights. The report names 20 million hours of raw video, and a cluster of 10,000 H100 processors for three months. To plan with such a model is possible but slow. In a test by the V-JEPA 2 team, a Cosmos model took [four minutes for one action](jepa-robots.md) of a robot, against 16 seconds for theirs.

### Predict the meaning: the JEPA kind

The fourth kind takes the embedding of the next picture as its target. No decoder, no reward:

$$
\mathcal L = D\big(g_\phi(s_t, a_t),\; s_{t+1}\big) + \lambda \cdot \text{(anti-collapse term)}
$$

$$D$$ is a distance, for example the squared difference, and $$\lambda$$ is the weight of the second term. This term is needed because nothing else holds the embeddings apart. You can also leave it out and take an encoder that is already trained and frozen. Both ways come [two pages from here](jepa-dino-wm-and-pldm.md).

And the goal? It is a picture too. "Make the world look like this." The encoder turns the goal picture into $$s_g$$, and the machine searches for actions that bring $$\hat s$$ close to $$s_g$$.

## The table

Read the columns as questions that you would ask before you use one of them. All numbers are the authors' own.

| Model | Predicts | Reward? | Plans how | What it cost or costs |
|---|---|---|---|---|
| World Models (2018) | next embedding | only for the hand | does not search | 4.8 million parameters |
| PlaNet (2018) | state, picture, reward | yes | search at every step | 120,000 imagined steps for one action |
| DreamerV3 (2023) | state, picture, reward | yes | actor trained in imagination | no search while acting |
| MuZero (2019) | reward, value, move | yes | tree search | 800 looks ahead per move in Go and chess |
| TD-MPC2 (2023) | embedding, reward, value | yes | search plus value | 1 to 317 million parameters |
| Genie (2024) | next picture | no | not shown as a planner | 11 billion parameters |
| Cosmos (2025) | video | no | after training with actions | 10,000 H100 for three months, all models of the report |
| DINO-WM (2024) | embedding, frozen eye | no | search for a goal picture | predictor of about 19 million |
| V-JEPA 2-AC (2025) | embedding, frozen eye | no | search for a goal picture | 16 seconds for one action, looking one step ahead |
| PLDM (2025) | embedding, own eye | no | search for a goal picture | 2.2 million parameters in its two rooms |

The 120,000 of PlaNet is our multiplication: 1,000 lists, 10 rounds, 12 steps.

Do not compare two rows by their success. The tasks, the robots and the budgets are different in every paper.

Code for Dreamer, TD-MPC2, DINO-WM, PLDM and V-JEPA 2 is public, and Cosmos has public weights. Genie is closed.

## Which one answers your question?

- **"I have a score, and I want the best play for it."** Dreamer, MuZero, TD-MPC2. The reward tells them what matters, and they can beat people at one game. TD-MPC2 can even switch between the 80 tasks it has learned. For a goal outside its training, the part that knows the score must learn again.
- **"I want to see the future, or a place to walk in."** Genie, Cosmos. People and other machines can look at the result. They pay for every pixel, also for the leaves in the background.
- **"I have films with actions, no score, and a new goal every day."** The JEPA kind. The goal is given as a picture when you need it. No video has to be made while it plans. That alone does not make it fast: DINO-WM reports 53 seconds for one plan.

The third answer has its price, and the next pages show it. Without a picture, you cannot look at what the model imagines. Without a reward, closeness in the embedding space is the main guide, and it can point at a wall. And nothing in the loss says which details must be kept. A reward at least says what matters for one game.

The families also mix. A JEPA predictor can get a reward head, and NVIDIA adds actions to video models. The question to ask is always the same: what was it trained to get right?

## Summary

- A world model predicts the next state from a state and an action. A policy gives the action itself.
- One picture is not the state. In our example the best guess from one picture has an error of 1, from two pictures 0.
- Ha and Schmidhuber (2018) trained an eye and a memory of 4.8 million numbers without a score. The hand on top had 867.
- PlaNet and Dreamer redraw the picture and predict a reward. MuZero predicts only reward, value and move.
- Genie, Sora and Cosmos draw the future. That is good to look at, and expensive for choosing actions.
- A JEPA world model predicts the next embedding. It needs no reward and no decoder, but it needs something against collapse.
- MuZero had no decoder either. The JEPA difference is the teacher: the future itself, and not the score of one game.

A model that says "what happens if" is only half of an agent. The other half must find the right "if". Dreamer trains an actor for it. The other way is a search, and [the next page does one by hand](jepa-planning.md).

## References

- Ha and Schmidhuber (2018), [World Models](https://arxiv.org/abs/1803.10122), with an [interactive version](https://worldmodels.github.io).
- Hafner et al. (2018), [Learning Latent Dynamics for Planning from Pixels](https://arxiv.org/abs/1811.04551) (PlaNet).
- Hafner et al. (2019), [Dream to Control](https://arxiv.org/abs/1912.01603) (Dreamer), and (2023), [Mastering Diverse Domains through World Models](https://arxiv.org/abs/2301.04104) (DreamerV3).
- Schrittwieser et al. (2019), [Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model](https://arxiv.org/abs/1911.08265) (MuZero).
- Hansen, Su and Wang (2023), [TD-MPC2](https://arxiv.org/abs/2310.16828).
- Bruce et al. (2024), [Genie](https://arxiv.org/abs/2402.15391). Google DeepMind, [Genie 3](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/) (August 2025) and the [model card of Genie 4](https://deepmind.google/models/model-cards/genie-4/) (October 2026).
- OpenAI (2024), [Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/).
- NVIDIA (2025), [Cosmos World Foundation Model Platform](https://arxiv.org/abs/2501.03575).
- Zhou et al. (2024), [DINO-WM](https://arxiv.org/abs/2411.04983). Sobal et al. (2025), [PLDM](https://arxiv.org/abs/2502.14819). Assran et al. (2025), [V-JEPA 2](https://arxiv.org/abs/2506.09985).
- Farnam Street, [The Nature of Explanation](https://fs.blog/the-nature-of-explanation/), our source for the words of Kenneth Craik.

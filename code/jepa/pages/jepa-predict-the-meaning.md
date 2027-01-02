---
title: "What Is JEPA? Predict the Meaning, Not the Pixels"
description: "JEPA hides part of the world and predicts what it means, not how it looks. The whole architecture with one ball, one box and three small networks."
date: 2027-01-02
tags: [jepa, self-supervised-learning, computer-vision]
series: "JEPA, From the Ground Up"
group: 1
motif: graph
accent: "#4fd1a1"
---

A ball rolls across a table and passes behind a box. For a moment you cannot see it. Still, you know where it is, when it will come out, and on which side.

Now try something else. The ball has a fine scratch. Which way up will it be when the ball comes out? You could not follow it while it rolled, and you never tried to guess. You did not miss anything either. For catching the ball, the scratch does not matter.

A machine can learn by this game: hide a part of the world, guess it, look, and correct yourself. The question is **what** it should guess. Every pixel of the hidden part? Or only what you guessed: a ball, here, at this speed?

The authors of I-JEPA tested both on photos, with the same kind of network. Then they put a simple classifier on top and trained it with 1% of the labels. After learning to predict pixels, it was right on **40.7%** of the test photos. After learning to predict what another network says about the hidden part, **66.9%**.

> [!TIP] The whole idea in one minute
> **JEPA** is short for joint-embedding predictive architecture. One network reads the part you can see and turns it into a list of numbers. The hidden part becomes a list of numbers too, often with the help of a slow copy of that network. A predictor guesses the second list from the first. The error is measured between the two **lists**, and nothing has to draw the hidden part.
>
> So the networks may forget what cannot be guessed, such as the scratch. The danger is that they forget everything.

{{SK:ball|In short: you can guess some facts about the hidden ball well, and others not at all. A JEPA is allowed to leave the second group out of its answer.}}

## Three networks and one comparison

Yann LeCun, then chief AI scientist at Meta, [presented the architecture in public](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/) in February 2022. It has few parts, and the whole section uses these names for them.

> [!DEFINITION] Context and target
> The **context** $$x$$ is what the model may see. The **target** $$y$$ is what it must predict: a hidden part, or what comes later.

> [!DEFINITION] Encoder and embedding
> An **encoder** is a network that turns an input into a list of $$d$$ numbers, its **embedding**. We write $$s_x$$ for the embedding of the context and $$s_y$$ for the embedding of the target.

> [!DEFINITION] Predictor
> A network, often a smaller one, that takes $$s_x$$ and guesses $$s_y$$. We write the guess with a hat: $$\hat s_y$$.

In formulas, with $$f$$ for the encoders and $$g_\phi$$ for the predictor:

$$
\begin{aligned}
s_x &= f_\theta(x), & s_y &= f_{\bar\theta}(y) \\[2pt]
\hat s_y &= g_\phi(s_x), & E(x, y) &= D(\hat s_y, s_y)
\end{aligned}
$$

Read it line by line. The encoder $$f_\theta$$ reads the context. A second encoder $$f_{\bar\theta}$$ reads the target. The predictor makes its guess.

Then $$D$$ measures the distance between the guess and the truth. That distance is the **energy** $$E$$. It is low when $$x$$ and $$y$$ fit together and high when they do not. ([Energy](jepa-energy.md) has its own page.)

The small letters $$\theta$$, $$\bar\theta$$ and $$\phi$$ stand for the weights. The bar says that the second encoder may be a slow copy of the first. We come back to it. Not every JEPA has all the parts. LeJEPA uses one encoder for both sides and recommends training without a separate predictor.

{{SK:arch|In short: two encoders, one predictor, one comparison. Blue is what the model sees, orange is its guess, green is the truth. No arrow leads back to a picture. The violet z is optional and comes further down.}}

### By hand: the ball

Let the embedding hold two numbers, the position and the speed, in hand widths and seconds. Just before the box, the ball is at 2 and moves at 1. So $$s_x = (2, 1)$$.

Where is it after 4 seconds? A good predictor adds the speed four times and keeps the speed: $$\hat s_y = (2 + 4 \times 1,\ 1) = (6, 1)$$. Now we look at the real ball. Let $$D$$ be the sum of the squared differences.

| What happened behind the box | $$s_y$$ | $$D(\hat s_y, s_y)$$ |
|---|---|---|
| nothing, it rolled on | (6, 1) | 0 |
| a cloth halved its speed at position 4 | (5, 0.5) | 1² + 0.5² = 1.25 |
| it hit something and stopped at 4 | (4, 0) | 2² + 1² = 5 |

One number now says how well the past and the future fit. The scratch appears nowhere in it. In the scene, the guess floats above the box while the ball is hidden. Then the box is lifted.

{{SCENE:jp_g1_ball|The same numbers as in the table. Blue: the ball as the camera sees it. Orange: the guess, made from the last clear look. Green: the real ball when the box is lifted. The red bar is the distance D. Its lower part is the squared error of the place, its upper part the squared error of the speed.}}

One thing is different in a real JEPA. Nobody tells it that position and speed are the useful numbers. The encoders begin with random weights and have to find useful numbers by themselves. In I-JEPA's ViT-H model, each small patch of a photo gets 1,280 of them, and no number has a name.

And this ball is our example, not a result. [A preprint of October 2026](https://arxiv.org/abs/2610.07355) hid moving objects from the video model V-JEPA 2. Its predictor lost them after 0.3 to 1.1 seconds, depending on the test.

## Three ways to learn from hidden parts

JEPA makes most sense beside its two older relatives. The I-JEPA paper puts all three in one drawing.

> [!PAPER] Assran et al. (2023), I-JEPA · Figure 2 · page 2
> [![Three small diagrams side by side: a joint-embedding architecture with two encoders, a generative architecture with an encoder and a decoder, and a joint-embedding predictive architecture with two encoders and a predictor](/img/jepa/papers/g1-three-architectures.png)](/img/jepa/papers/g1-three-architectures.png)
>
> **What it says:** Left: two encoders should give similar embeddings. Middle: a decoder builds $$y$$ itself. Right: a predictor learns "to predict the embeddings of a signal y from a compatible signal x".
>
> **What it means:**
>
> Look only at the red box in each drawing, because that is where the error is measured. In the middle it compares two pictures. On the left and on the right it compares two embeddings.
>
> Now find the difference between left and right. On the left, the two embeddings should be **similar**. On the right, one should be **predictable** from the other, with a network in between. That is a weaker demand. If the embedding tells where the ball is, it must change while the ball moves.

| Family | It learns to | Examples | Strong point | Weak point |
|---|---|---|---|---|
| joint embedding | give two views of one photo similar embeddings | SimCLR, DINO | embeddings that separate classes well | a person must choose the views |
| generative | fill in the missing pixels or words | MAE, GPT | the target stands still, and you can look at the result | pays for every detail |
| JEPA | predict the embedding of the hidden part | I-JEPA, V-JEPA | may drop what cannot be predicted | can collapse, and its guess is hard to look at |

"A person must choose the views" needs an example. If you teach a network that a photo and its grey version belong together, you push it to ignore colour. That is good for recognising cars and bad for choosing ripe tomatoes. I-JEPA compares no such changed views. But a person still chooses which parts to hide, and that matters too. In one test of its authors, two ways of hiding gave 54.2% and 15.5%.

## Does it matter what you predict?

The two numbers at the top of this page come from a small table in the same paper. It keeps the method and changes the target.

> [!PAPER] Assran et al. (2023), I-JEPA · Table 7 · page 8
> [![Table 7 of the I-JEPA paper: with the output of the target encoder as target the score is 66.9, with pixels as target it is 40.7](/img/jepa/papers/g1-pixels-or-embeddings.png)](/img/jepa/papers/g1-pixels-or-embeddings.png)
>
> **What it says:** With embeddings as the target, the score is 66.9 after 500 epochs. With pixels it is 40.7 after 800 epochs. The quality "degrades significantly when the loss is applied in pixel space".
>
> **What it means:**
>
> The score is a test of the encoder, not of the predictor. The authors freeze the encoder and train one linear layer on top, with 1% of the ImageNet labels. If one layer is enough to name the object, the embedding already held the answer.
>
> Read it with care. This is one method in two versions, tested by the people who made it. It does not say that every pixel method is bad. [A later page](jepa-i-jepa-results.md) compares I-JEPA with strong rivals, and there it does not always win.

Why would pixels be worse? A photo of 224 × 224 points has 150,528 colour values. In many photos a large part of them describes grass, sky and noise. A network that is paid for every value can spend much of its effort there. The authors call their own explanation a conjecture: with embeddings as the target, the encoder can leave such details out. [The next page](jepa-why-not-pixels.md) proves one part of this argument, tests it, and shows which part is out of date.

## The trap

Suppose that both encoders answer with the same list of zeros for every input. The predictor then guesses zeros, the distance is always 0, and the loss is perfect, but nothing was learned. This is **collapse**, and every JEPA needs something that prevents it.

Pixel methods do not have this problem. Their target is the photo, and the photo does not change to please the network. In a JEPA the target comes out of a network that also learns. So the same freedom that lets it forget the scratch lets it forget the ball.

Much of this section is about that one sentence. [Perfect loss, nothing learned](jepa-collapse.md) measures collapse. I-JEPA relies on its predictor and on [a slow copy of the encoder](jepa-the-slow-teacher.md), which is the bar in $$f_{\bar\theta}$$. The error never changes this copy directly (**stop-gradient**). After each step, the copy only moves a little towards the encoder (a moving average, EMA).

Newer models use [an extra term in the loss](jepa-sigreg.md).

{{SK:trap|In short: a fast and a slow ball, seen before the box. In both models guess and truth agree, so the distance is 0. Only the left model can tell the two balls apart. The loss alone cannot tell you which model you have.}}

## What the hidden part can be

"Predictive" sounds like the future, but the target can be any part that fits the context.

| Model | Context | Target | Page |
|---|---|---|---|
| I-JEPA | a photo with holes | the contents of the holes | [Hide and predict](jepa-i-jepa.md) |
| V-JEPA | a video with tunnels cut through time | the contents of the tunnels | [Video](jepa-v-jepa.md) |
| V-JEPA 2-AC | the embedding of a robot's camera image, the state of its arm, and an action | the embedding of the next image | [A robot arm](jepa-robots.md) |
| VL-JEPA | an image or a video, and a question | the meaning of the answer | [Vision and language](jepa-vision-and-language.md) |

One detail of the first row surprises many readers. I-JEPA's second encoder reads the **whole** photo, and only then are the embeddings of the holes cut out. So each of them knows its surroundings. When the authors cut the photo first, the score fell from 67.3% to 56.1%.

The third row is the one that LeCun had in mind for an agent. If you can predict what your action will do, you can try actions in your head before you move. A model that does this is called a [world model](jepa-world-models.md).

### And the letter z?

Sometimes the past does not decide the future. The ball can hit a small stone and go left or right. For this, the plan gives the predictor a second input, the **latent variable** $$z$$:

$$
\hat s_y = g_\phi(s_x, z)
$$

It carries what $$x$$ cannot tell, for example "left". Try several values of $$z$$ and you get several futures. But $$z$$ may hold only a little. If it could hold the whole answer, the predictor would copy it and ignore $$x$$.

That is the plan. In the best-known models there is no such $$z$$. I-JEPA's drawing has a $$z$$, but it only tells the predictor **where** the hole is. [S-JEPA](https://arxiv.org/abs/2611.09302), a preprint of November 2026, trains a real one. It says that earlier JEPAs carried it as "a fixed deterministic token", and names a few exceptions.

So remember this difference between the plan and the models. [The page on energy and probability](jepa-energy-and-probability.md) explains how a real $$z$$ works.

## What JEPA is not

- **Not one model.** It is a recipe. I-JEPA, V-JEPA, LeJEPA and LeWorldModel are different networks with different losses.
- **Not always about the future.** I-JEPA has no time in it at all.
- **Not a chatbot.** I-JEPA and V-JEPA write no text. Some models add a part that does.
- **Not a picture generator.** It needs no decoder to learn. When the I-JEPA authors wanted to see what the predictor knows, they had to train a separate generator to draw it.
- **Not free of tricks.** Every version needs a guard against collapse.
- **Not proven as the road to human-like machines.** That is LeCun's hope. The results so far are good embeddings, and robots and agents that plan simple tasks.

It is also not as new as its name. Two papers of 1992 already let one network predict the output of another and fought against collapse. [Where JEPA came from](jepa-where-it-came-from.md) tells that story, and the quarrel about it.

## What you can do after this section

The section has six more stages after this one, and a last one for revision. In the order of the questions you probably have now:

1. **How does it not collapse?** Energy, then several ways out of the trap, with all the maths.
2. **Is there one clean way?** LeJEPA, which asks for one shape of the cloud of embeddings.
3. **How do I build one?** I-JEPA piece by piece, then a small one that [you train on a laptop](jepa-train-your-own.md).
4. **What does video add?** V-JEPA, V-JEPA 2 and 2.1, and a test of physical common sense.
5. **How does it act?** Planning with a world model, robots, and [a tiny world](jepa-train-a-world-model.md) that you train yourself.
6. **Is it any good?** [The case for](jepa-why-it-is-good.md), [the case against](jepa-why-it-is-bad.md), and [what is missing](jepa-what-is-missing.md).

At the end you can read a new JEPA paper and name its target, its predictor and its guard against collapse. And you can say what its table does not show.

> [!NOTE] Before you go on
> You train a JEPA on videos of a street. Here are three things: the position of a car, the leaves that move in the wind, the colour of the traffic light. Which would you expect it to keep in its embedding, and which to drop? One of them is hard to decide.

<details><summary>One answer</summary>

It should keep the car, because its position now says much about its position later. It can drop the exact movement of the leaves, because nobody can guess it.

The traffic light is the hard one. Its next change is difficult to predict, and it covers only a few pixels. So a rule that keeps "what can be predicted" would lose it. But its colour **now** helps to predict something else: whether the cars will stop. That is a reason to keep it.

[A preprint of October 2026](https://arxiv.org/abs/2610.27364) tested this with small collages of pictures. The more the light told about the rest, the better the embedding kept it. Whether this also saves the light in real street videos is open.
</details>

## Summary

- A JEPA hides a part of its input and predicts the **embedding** of that part, not the part itself.
- It has an encoder for the context, an encoder for the target and a predictor. The loss is a distance between two embeddings.
- Joint embedding asks for two similar embeddings. A generative model rebuilds the input. JEPA asks that one embedding can be predicted from the other.
- In the I-JEPA paper, embeddings as the target gave 66.9% and pixels 40.7%, in the same kind of network with 1% of the labels.
- The advantage and the danger are the same thing. The target comes from a network, so it may drop details, and it may drop everything (collapse).
- The target can be a hole in a photo, a tunnel in a video, a robot's next camera image or the meaning of an answer.
- The original plan has a latent $$z$$ for what nobody can know. Most published JEPAs do not have one.

**Next:** [Why not predict pixels?](jepa-why-not-pixels.md) A ball that can go left or right, a proof in six lines, and a fair answer from the other side.

## References

1. M. Assran et al. [*Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture*](https://arxiv.org/abs/2301.08243). 2023.
2. Meta AI. [*Yann LeCun on a vision to make AI systems learn and reason like animals and humans*](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/). 23 February 2022.
3. A. Dawid, Y. LeCun. [*Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence*](https://arxiv.org/abs/2306.02572). 2023.
4. N. Giakoumoglou et al. [*A Stochastic Latent Variable Generalization of Joint-Embedding Predictive Architectures*](https://arxiv.org/abs/2611.09302). Preprint, November 2026.
5. M. Levy, A. Lidayan, Y. Goldberg. [*Predictive Closure: A Set-Level Characterization of JEPA's Feature Selection*](https://arxiv.org/abs/2610.27364). Preprint, October 2026.
6. P. Xie, A. Alanwar. [*Tracking Is Not Permanence: What Video World Models Keep of a Hidden Object*](https://arxiv.org/abs/2610.07355). Preprint, October 2026.

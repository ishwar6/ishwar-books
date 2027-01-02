---
title: "Energy-Based Models: One Question, Several Right Answers"
description: "An energy is a score for how badly two things fit. Why one score can hold several right answers, how you find them, and why no probability is needed."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 2
motif: graph
accent: "#4fd1a1"
---

A ball rolls into a box on a table. Under the box there is a peg. The ball bounces off it to the left or to the right, and nobody can say which. You only see where it comes out: at −1 or at +1.

A network that must name **one** exit, with the usual squared error, answers 0. That is [the average](jepa-why-not-pixels.md), and it is the place of the peg. No ball ever came out there.

Now turn the task around. Do not ask for the exit. Hold up an exit and ask: "does this fit?" At −1 the answer is yes, at +1 it is yes, and at 0 it is no. Three honest answers, and no average in sight.

That is the whole trick of an energy-based model. It does not answer, it **judges**.

> [!TIP] The whole idea in one minute
> - Do not ask the model for the answer. Give it the question **and** a possible answer, and ask how badly they fit. This score is the **energy**. Low means a good fit.
> - One question can have many answers with a low energy. Nothing forces them into an average.
> - To find an answer, look for a low point of the energy. This search is called inference.
> - You need to compare energies only. So you need no sum over all possible answers, which a probability would ask for.
> - The price: the score has no fixed unit, and somebody must shape the landscape. A flat one fits everything and says nothing.

{{SK:g2_peg|The puzzle. Both exits are right. Their average is the peg.}}

## A score in place of an answer

A function gives one output for one input. So more data or a bigger network does not help: the form of the question is wrong. We change it to "the ball had this speed, and it came out there: does this fit?"

> [!DEFINITION] Energy
> A function $$E(x, y)$$ that takes a question $$x$$ and a possible answer $$y$$ and gives **one number**. The number is low if the two fit together and high if they do not.

Yann LeCun and four co-authors made this the base of a whole tutorial in 2006. Their abstract needs one sentence: such models capture dependencies "by associating a scalar energy to each configuration of the variables". *Scalar* means a single number. *Configuration* means one complete choice of $$x$$ and $$y$$.

For our ball, let $$x$$ be the speed and $$y$$ the place where it comes out. A faster ball is thrown further to the side. We invent a rule for this table: $$y^2 = x$$. So a ball with the speed 1 comes out at ±1, and a ball with the speed 4 at ±2. Here is an energy that knows the rule:

$$
E(x, y) = (y^2 - x)^2
$$

It is 0 when the rule holds and grows when it is broken. Nobody trained it, we wrote it down to have something to play with.

### By hand: fifteen numbers

Put five possible answers into it, for three speeds.

| | $$y=-2$$ | $$y=-1$$ | $$y=0$$ | $$y=1$$ | $$y=2$$ | Lowest at |
|---|---|---|---|---|---|---|
| $$x = 0$$ | 16 | 1 | **0** | 1 | 16 | 0 |
| $$x = 1$$ | 9 | **0** | 1 | **0** | 9 | −1 and +1 |
| fast, $$x = 4$$ | **0** | 9 | 16 | 9 | **0** | −2 and +2 |

Check one entry yourself: for $$x = 1$$ and $$y = 2$$ we get $$(4 - 1)^2 = 9$$.

Read the middle row. Both true exits cost 0. The average answer, $$y = 0$$, costs 1. The energy does not only allow two answers, it also **rejects the average**. For the fast ball the average is the worst entry of the row, with 16.

{{SK:g2_valleys|The middle row as a curve. Two valleys, and the average sits on the hill between them.}}

Each row has as many low points as the question has answers: one for $$x = 0$$, two for the others. The form of the model did not change for this. A network that names one exit per question cannot do it.

## Inference is a walk downhill

The energy does not give you an answer. It judges the one that you bring. To get an answer, you search for the $$y$$ with the lowest energy, and you keep $$x$$ fixed:

$$
\check y = \arg\min_{y} \; E(x, y)
$$

Read $$\arg\min_y$$ as "a $$y$$ that makes this smallest". There can be several, and the search returns one of them. The little hook on $$\check y$$ marks the result of a search, and not the output of a function.

With five candidates you read it from the table. With a smooth energy you can walk. The slope of our energy in the direction of $$y$$ is

$$
\frac{\partial E}{\partial y} = 2\,(y^2 - x) \cdot 2y = 4y\,(y^2 - x)
$$

and each step goes a little against the slope: $$y \leftarrow y - 0.1 \cdot \partial E / \partial y$$.

Start at $$y = 0.4$$ with the speed $$x = 1$$. The slope is $$4 \times 0.4 \times (0.16 - 1) = -1.344$$. So $$y$$ moves **up** by 0.134, to 0.534. Here is the same walk in code:

```python
x, y = 1, 0.4
for step in range(8):
    y -= 0.1 * 4 * y * (y * y - x)
    print(f'{y:.3f}', end=' ')
```

```text
0.534 0.687 0.832 0.935 0.982 0.996 0.999 1.000
```

After eight steps we are within 0.0002 of +1, one of the two right answers. Start at −0.4 and you get the same numbers with a minus sign: the other right answer. **The start decides which valley you find.**

The step size matters too. At $$x = 4$$ the valleys are steeper, and with the same 0.1 the walk jumps out of them. Near a valley of this energy the step must stay below $$1/(4x)$$.

{{SCENE:jp_g2_landscape|The whole landscape of our energy, with three other speeds. The blue line is the slice that belongs to your speed. Four balls start at four different answers and roll down.}}

Play with the three speeds. The valleys move apart when the ball gets faster, exactly as $$y = \pm\sqrt{x}$$ says. A single picture holds the answers to all questions, and each question cuts one slice out of it.

One start is special. At $$y = 0$$ the slope is $$4 \times 0 \times (0 - 1) = 0$$. A ball that starts exactly on the hill never moves. Energy models need some luck or some search, and we come back to this under the limits.

> [!PAPER] Dawid and LeCun (2023), Introduction to Latent Variable Energy-Based Models · §3 · page 9
> [![A feed-forward network gives one prediction, an energy model scores pairs, and a surface shows low energy along the curve y = x squared](/img/jepa/papers/g2-energy-surface.png)](/img/jepa/papers/g2-energy-surface.png)
>
> **What it says:** the notes replace a network that outputs a prediction with a function $$F(x, y)$$ that checks "a set of constraints". Panel (b) shows such a function for data on the curve $$y = x^2$$. They add that the energy function is not unique: the same data fit many landscapes.
>
> **What it means:** these are notes of LeCun's own course at a summer school in 2022, so this is the line of thought that leads to JEPA. On the left the answer **leaves** the network. On the right the answer **enters** it, next to the question. That is the whole step.
>
> The notes write $$F$$ where we write $$E$$. They keep $$E$$ for energies with one more input, which comes on [the next page](jepa-energy-and-probability.md). Look also at the sentence about uniqueness. The data tell you where the energy must be low. They do not tell you how high it must be elsewhere, and that is where the trouble of the next pages begins.
>
> Their curve $$y = x^2$$ has one $$y$$ for each $$x$$. Our rule $$y^2 = x$$ is the same curve turned on its side, and that is why it has two.

## The energy is not the loss

Both are single numbers, both want to be low, and gradient descent works on both. So people mix them up. They do different jobs.

{{SK:g2_roles|Two kinds of movement. During inference the answer moves. During training the landscape moves.}}

| | Inference | Training |
|---|---|---|
| Fixed | the weights and $$x$$ | the examples $$(x, y)$$ |
| Moves | the answer $$y$$ | the weights |
| Goes down | the energy $$E(x, y)$$ | the loss |
| Result | an answer | a landscape |

> [!PAPER] Dawid and LeCun (2023) · §3 · page 9
> [![The warning box: the energy is used only for inference](/img/jepa/papers/g2-not-the-loss.png)](/img/jepa/papers/g2-not-the-loss.png)
>
> **What it says:** the energy function is "not the objective function to minimize within the learning". It is used for inference. Training needs a loss function of its own, and its goal is a landscape in which observed pairs lie lower than pairs that were not observed.
>
> **What it means:** suppose you ignore the warning and train by making the energy of your examples small. Nothing else. Then there is a lazy solution: make the energy small **everywhere**. If the networks are flexible enough, they can do it. A landscape without hills gives 0 for every example, and it accepts the ball that went through the peg.
>
> So something must keep the energy high at the wrong answers. (Wrong, and not just unseen: a right exit can be missing in the data.) This second half is the hard one. Our experiment on [the page about collapse](jepa-collapse.md) shows what happens without it.

Do not read the warning too strictly. Some losses are nothing but the average energy of the examples. Plain regression is one, with the energy $$(y - h(x))^2$$ and a network $$h$$. Its walls rise by themselves, so nothing can go flat. The price: one valley, one answer.

[I-JEPA](jepa-i-jepa.md) is another one. It also trains on the average distance of true pairs, and there nothing in the loss stops the flat landscape. The help comes from [the way it is trained](jepa-the-slow-teacher.md).

## Why no probability is needed

The classical way to handle two answers is a probability distribution: 50% left, 50% right. The probabilities must sum to 1. So a model that scores whole answers must add up the scores of all possible answers.

For the next word this works. A language model has a list of some ten thousand tokens or more, and a softmax adds them up. For the next *image* it does not. A small grey picture of 8 × 8 pixels with 256 levels has $$256^{64}$$ versions, which is about $$10^{154}$$. Nobody can add them up, and this is only a stamp.

There are ways around the sum. PixelRNN, for example, paints a picture pixel by pixel. Each step is a small choice among 256 levels, and the product of all steps is a correct probability. But the model must then be built in this way. An energy may have any form.

Now look at what the search needs. To find the best answer you must know which one is **better**, and nothing more. In symbols, the lowest points are the same for

$$
E(x, y) \quad\text{and}\quad 10\,E(x, y) + 5,
$$

because multiplying by a positive number and adding a constant move no valley. In our middle row, 9, 0, 1, 0, 9 becomes 95, 5, 15, 5, 95. The lowest entries are still at −1 and +1. All these landscapes give the same answers, so there is nothing to normalise. (Only the walk must take steps that are ten times smaller.)

The notes give chess as an example. A player picks the move with the best score. The score of a position is not a probability, and there is no need that all scores of all positions add up to anything.

The freedom has a second side. Any function that gives a number can be an energy. You may use a distance, a network with any output, or a sum of three other energies. With probabilities, each of these would need its own normalisation.

## You know many energies already

The word sounds like physics, but the thing is familiar.

| Model | Energy $$E(x, y)$$ | How the lowest point is found |
|---|---|---|
| regression | $$(y - h(x))^2$$ | directly: $$y = h(x)$$ |
| classifier | minus the score of class $$y$$ | try all classes |
| nearest neighbour | the distance from $$x$$ to the example $$y$$ | look at all examples |
| planning with a [world model](jepa-world-models.md) | the distance between the predicted end and the goal | search over actions |
| **JEPA** | $$D(g_\phi(f_\theta(x)),\ f_{\bar\theta}(y))$$ | see below |

The last row is the reason for this page. In a [JEPA](jepa-predict-the-meaning.md), the encoder $$f_\theta$$ turns the context $$x$$ into an embedding. The predictor $$g_\phi$$ guesses the embedding of the target $$y$$. The distance $$D$$ between the guess and the true embedding **is** the energy. Low energy: this $$y$$ could well follow from this $$x$$.

By hand: the predictor says (6, 1) for the place and the speed of a ball. A frame with the embedding (6, 1) has the energy 0. A frame with (4, 0) has the energy $$2^2 + 1^2 = 5$$. The model never drew a frame. It only judged two of them.

Does this help with the two exits? Not yet. The guess of the predictor is **one** point, so the landscape has one valley. If the embedding keeps the exit as −1 or +1, the best guess under squared error is 0 again. Our handmade energy had two valleys because we built them in. An energy **can** hold many answers, but this one does not.

The encoder has one way out. Suppose two frames differ only in a scratch on the ball, and the encoder drops the scratch. Then both frames have the same embedding and the same energy. What the encoder forgets, the energy forgives.

That is useful for a scratch. For the exit side it would be a disaster, because we want to know that there are two. The next page adds a knob for this case, the latent variable $$z$$.

## What you give up

Energies are not free. Four limits matter later.

1. **No unit.** An energy of 3 means nothing by itself. It is only more than 2 and less than 4, and only inside the same model. Two models that were trained apart can have different scales. The notes call energies "uncalibrated" for this reason, and they say that it is not straightforward to combine two such models.
2. **No direct measure of doubt.** A distribution tells you 50 to 50. Two valleys with the energy 0 tell you that both are possible, but not how often each happens. If a rare exit is very expensive, you need to know that.
3. **The search costs time.** A plain network answers in one pass. Our walk took eight steps in one dimension. It can also stop in a valley that is not the lowest one, or stay on a hill as at $$y = 0$$.
4. **The landscape can be empty.** If every $$y$$ has the same energy, each answer is as good as the next one. This is the energy view of [collapse](jepa-collapse.md), and the largest danger for a JEPA.

The third limit is the smallest for JEPA. During training, nobody searches for $$y$$: the target is there, and the model only calculates the distance. After training, many uses need the encoder alone. The search comes back when a robot [plans](jepa-planning.md), and then it runs over actions.

## Summary

- A network that names one answer gives the average of the right ones, which can be wrong every time.
- An energy $$E(x, y)$$ takes the question and a possible answer, and gives one number: low for a good fit.
- With $$E = (y^2 - x)^2$$ and $$x = 1$$, both exits −1 and +1 cost 0, and the average costs 1.
- Inference is a search for a low point in $$y$$. The start decides which valley you find.
- The energy finds answers. The loss shapes the energy. If you only lower the energy of the examples, a flexible model can go flat.
- To find the best answer only the order of energies matters, so nothing has to add up to 1. The price is a score without a unit.
- In a JEPA the energy is the distance between the predicted and the true embedding. With one guess it has one valley.

Sometimes you do want a probability, or a knob for what you cannot know. [The next page](jepa-energy-and-probability.md) builds the bridge, and finds out what the bridge costs.

## References

- Y. LeCun, S. Chopra, R. Hadsell, M. Ranzato, F. J. Huang, [A Tutorial on Energy-Based Learning](https://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf), 2006.
- A. Dawid, Y. LeCun, [Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence](https://arxiv.org/abs/2306.02572), 2023. Notes of a course at Les Houches in 2022.
- A. van den Oord, N. Kalchbrenner, K. Kavukcuoglu, [Pixel Recurrent Neural Networks](https://arxiv.org/abs/1601.06759), 2016.

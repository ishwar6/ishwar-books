---
title: "Energy and Probability: Free Energy, Latent Variables, NLL"
description: "How an energy becomes a probability, why the sum below it is so expensive, what a latent variable does, and why maximum likelihood pushes and pulls."
date: 2027-01-02
tags: [jepa, maths, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 2
motif: graph
accent: "#4fd1a1"
---

Take a picture of 8 × 8 pixels. It is smaller than your fingernail. Each pixel has three colours with 256 levels. How many different pictures of this size exist? About $$10^{462}$$: a one with 462 zeros.

Now take a network that gives a score to a whole picture, and ask it for a **probability**. A probability is a part of a whole, so you need the whole. You must add up a term for each of the $$10^{462}$$ pictures, and after that you may divide. For a stamp.

[The last page](jepa-energy.md) avoided this sum: an energy only compares answers. But sometimes you do want a chance and not only a winner. And maximum likelihood, the most used recipe of machine learning, is written in probabilities. So let us build the bridge. On the way we meet the free energy, the latent variable $$z$$ and the two families of training. All three return in many JEPA papers.

> [!TIP] The whole idea in one minute
> - **Gibbs formula:** probability = $$e^{-\text{energy}}$$, divided by the sum over all answers. The sum is the expensive part.
> - A **latent variable** $$z$$ carries what the question cannot tell. Searching over $$z$$ gives the **free energy**, which is an energy without $$z$$ again.
> - If $$z$$ may be anything at no cost, it can explain every answer. Then the energy is flat.
> - **Maximum likelihood** pushes the true answer down and pulls all others up, each by its probability. So it is a contrastive method.
> - The other way is to limit how much room low energy may take. JEPA research prefers this way.

## From energy to probability

We have energies, and we want numbers between 0 and 1 that sum to 1. Low energy must become high probability. The Gibbs distribution does it in two moves:

$$
P(y \mid x) = \frac{e^{-\beta E(x, y)}}{Z(x)}, \qquad Z(x) = \sum_{y'} e^{-\beta E(x, y')}
$$

The first move is the exponential with a minus sign. It makes every number positive, and it turns low into high. The second move divides by the sum $$Z(x)$$ over all possible answers $$y'$$, so that the total is 1. For continuous answers the sum is an integral, and $$P$$ is a density. The integral must be finite: a flat energy over an endless line has no Gibbs distribution.

$$Z$$ is called the **partition function**. The number $$\beta > 0$$ says how strictly the energies count. It is one divided by the temperature that you know from the softmax. In fact the whole formula **is** a softmax, with minus the energy as the score.

### By hand: the ball and the peg

Our ball with the speed $$x = 1$$ had the energies 9, 0, 1, 0, 9 for the five exits. Take $$\beta = 1$$.

| $$y$$ | −2 | −1 | 0 | 1 | 2 | sum |
|---|---|---|---|---|---|---|
| energy | 9 | 0 | 1 | 0 | 9 | |
| $$e^{-E}$$ | 0.0001 | 1 | 0.3679 | 1 | 0.0001 | $$Z = 2.368$$ |
| $$P$$ | 0.0001 | 0.422 | 0.155 | 0.422 | 0.0001 | 1 |

Two exits with 42% each. But the impossible exit, straight through the peg, gets 15.5%. Is this wrong? It is what the energies say: 1 is not much more than 0. With $$\beta = 5$$ the same energies give 49.8%, 0.3%, 49.8%. With $$\beta = 0.1$$ they give 27%, 24%, 27%, and even the far exits get 11% each.

So an energy landscape does not contain **one** distribution. It contains a whole family, one for each $$\beta$$. The energies alone do not say which one is meant.

{{SK:g2_gibbs|The bridge in one picture: energies above, probabilities below, for β = 1.}}

### Where the cost sits

For five exits, $$Z$$ is five terms. For a language model with a vocabulary of 50,000 tokens it is 50,000 terms, and a GPU does it for each token. For the colour stamp it is $$10^{462}$$ terms.

The energy of **one** picture may take a microsecond. The problem is their number. So the notes that we follow call probabilistic models in continuous, high-dimensional spaces "intractable". That is too strong for models with a special form, such as the [pixel by pixel](jepa-energy.md) ones. It holds for a free energy function on whole pictures.

So LeCun likes to drop $$Z$$. This has a price, and we pay it below: the sum did useful work during training.

## The latent variable: what the question cannot tell

The energy $$(y^2 - x)^2$$ was handmade. What we usually have is a network that predicts one thing. How do we give it several answers?

We add an input that nobody gives us.

> [!DEFINITION] Latent variable
> An extra input $$z$$ that stands for what $$x$$ does not tell about $$y$$. Usually it is not in the data. The model must find it, or try several values.

For the ball, $$z$$ is the side: −1 for left, +1 for right. The predictor is now $$\hat y = z \sqrt{x}$$, and the energy is an ordinary squared distance:

$$
E(x, y, z) = (y - z\sqrt{x})^2
$$

The same network gives two answers now: one for each side. To predict, you run through the values of $$z$$ and get a list of possible exits. (How **often** each one happens is another question. For that you need a probability for $$z$$.) The notes give more examples. For a face, $$z$$ can be the angle of the head. For a self-driving car it can be what the other drivers will do.

### Getting rid of z again

Somebody hands you a question and an answer: speed 1, exit at $$y = 1$$. Does it fit? You do not know $$z$$, so take the $$z$$ that explains this answer best.

$$
F(x, y) = \min_z E(x, y, z)
$$

> [!DEFINITION] Free energy
> The energy $$F(x, y)$$ that is left after the latent variable has been removed: by a minimum, or by a soft version of it. It depends on $$x$$ and $$y$$ only.

By hand, for $$x = 1$$:

| $$y$$ | $$z = -1$$ | $$z = +1$$ | $$F$$ = the smaller one |
|---|---|---|---|
| −1 | 0 | 4 | **0** |
| 0 | 1 | 1 | **1** |
| 1 | 4 | 0 | **0** |
| 2 | 9 | 1 | **1** |

Each value of $$z$$ has one valley. The free energy is the lower edge of all valleys together, so it has two. We got our two valleys back, this time from a plain predictor and a switch. (Only the walls differ. At $$y = 2$$ the old energy was 9, and here it is 1.)

{{SK:g2_envelope|The dashed curves belong to single values of z. Above, three values give three answers. Below, z can be anything, and the lower edge is flat.}}

> [!PAPER] Dawid and LeCun (2023), Introduction to Latent Variable Energy-Based Models · §3.2 · page 12
> [![A latent variable z goes into the energy and is removed by minimisation. On the right, z is the angle on an ellipse](/img/jepa/papers/g2-ellipse.png)](/img/jepa/papers/g2-ellipse.png)
>
> **What it says:** inference with a latent variable adds a "minimization (or marginalization)" over $$z$$. In the example the data lie on an ellipse. $$z$$ is the angle, and the free energy is the squared distance from a point to the nearest point of the ellipse.
>
> **What it means:** let the ellipse have the half axes 2 and 1. Is the point (3, 0) a good answer? Walk around the ring and look for the nearest place. It is (2, 0), so $$F = 1^2 = 1$$. The point (2, 0) itself gets 0, and the centre gets 1, because the ring comes as close as 1 at the top and the bottom.
>
> One number $$z$$ describes a whole curve of right answers. That is the strength of the idea. The notes write the formula with "argmin", but they mean the smallest **value**, as in our formula.

### The soft version

Taking the best $$z$$ is a bit optimistic. If ten values of $$z$$ explain an answer equally well, it should count as more likely than an answer with only one. Probability theory handles this by summing over $$z$$. Watch what comes out. Start from the Gibbs formula for the pair $$(y, z)$$ and add up all $$z$$:

$$
P(y \mid x) = \sum_z P(y, z \mid x) = \frac{\sum_z e^{-\beta E(x,y,z)}}{\sum_{y'} \sum_{z} e^{-\beta E(x,y',z)}}
$$

Now give the sum over $$z$$ a name, by the definition $$e^{-\beta F(x,y)} = \sum_z e^{-\beta E(x,y,z)}$$. Solve it for $$F$$:

$$
F_\beta(x, y) = -\frac{1}{\beta} \ln \sum_z e^{-\beta E(x, y, z)}
$$

and the formula above becomes

$$
P(y \mid x) = \frac{e^{-\beta F_\beta(x, y)}}{\sum_{y'} e^{-\beta F_\beta(x, y')}} .
$$

This is the Gibbs formula again, with the soft $$F_\beta$$ in the place of $$E$$. So a latent variable changes nothing in the theory. It disappears into the free energy.

What does the soft version do? Two values of $$z$$ with the energies 1 and 2 give:

| $$\beta$$ | energies 1 and 2 | energies 1 and 1 |
|---|---|---|
| 1 | 0.687 | 0.307 |
| 3 | 0.984 | 0.769 |
| 10 | 0.999995 | 0.931 |
| very large | 1 | 1 |

Check the first entry: $$-\ln(e^{-1} + e^{-2}) = -\ln(0.368 + 0.135) = 0.687$$. It lies **below** the smaller energy, because a second explanation helps a little. Two equally good explanations help more: $$1 - \ln 2 = 0.307$$.

For a large $$\beta$$ both columns go to the minimum. Here is the reason in two lines. Let $$m$$ be the smallest of $$K$$ energies. The sum has at least one term $$e^{-\beta m}$$ and at most $$K$$ of them, so

$$
m - \frac{\ln K}{\beta} \;\le\; F_\beta \;\le\; m .
$$

So the gap is at most $$\ln K / \beta$$, and it goes to zero. The hard minimum is the soft version at zero temperature.

## A z that knows too much

Why only two values for $$z$$? Let us be more generous and allow every real number. Somebody claims that the ball with the speed 1 came out at $$y = 7.3$$. Nonsense. But now $$z$$ may be 7.3, the predictor gives $$7.3 \times \sqrt 1 = 7.3$$, and the energy is 0.

As long as the ball moves, it works for every $$y$$: choose $$z = y / \sqrt{x}$$. The free energy is 0 **everywhere**. The model explains all answers, so it knows nothing.

{{SCENE:jp_g2_latent|The ellipse of the paper box. Give z more and more freedom, and watch the valley spread. In the middle setting, z may also leave the ring by 0.4.}}

The notes say it in one sentence: "the information capacity of the latent variable must be minimized". If $$z$$ can carry the whole answer at no cost, the training can put the whole answer into it and ignore the question $$x$$.

There are several ways to keep $$z$$ small. Let it take only a few values, or keep most of its numbers at zero. Give it few dimensions, add noise to it, or charge a price for large values. They share one aim. $$z$$ may carry "left". It may not carry the exit to three decimals.

Our ball needs exactly one bit. With less, this predictor is back at one guess, and squared error sends it to the peg. With much more, it explains everything. The art is to sit between these two mistakes. For real video nobody knows the right amount, and most published JEPAs [leave such a z out](jepa-predict-the-meaning.md).

## Why maximum likelihood pushes and pulls

Now the training. The classical recipe: choose the weights $$w$$ so that the observed answer gets a high probability. This means a low negative log-likelihood, or NLL. Put the Gibbs formula into it and divide by $$\beta$$:

$$
L = -\frac{1}{\beta} \ln P(y \mid x) = E(x, y) + \frac{1}{\beta} \ln \sum_{y'} e^{-\beta E(x, y')}
$$

The logarithm of a fraction became two terms. The first is the energy of the true answer. The second is minus the free energy of **all** answers together. (With a latent variable, write $$F_\beta$$ for $$E$$. Every step below stays the same.)

What does a training step do? We need the slope of $$L$$. The first term is easy. For the second term, use the chain rule for the logarithm, then for the exponential:

$$
\frac{\partial}{\partial w} \frac{1}{\beta} \ln \sum_{y'} e^{-\beta E(x,y')}
= \frac{1}{\beta} \cdot \frac{\sum_{y'} e^{-\beta E(x,y')} \cdot \left(-\beta \frac{\partial E(x,y')}{\partial w}\right)}{\sum_{y'} e^{-\beta E(x,y')}}
= -\sum_{y'} P(y' \mid x)\, \frac{\partial E(x, y')}{\partial w}
$$

The $$\beta$$ cancels, and the fraction that is left is exactly the Gibbs probability. Together:

$$
\frac{\partial L}{\partial w} = \frac{\partial E(x, y)}{\partial w} \;-\; \sum_{y'} P(y' \mid x)\, \frac{\partial E(x, y')}{\partial w}
$$

A descent step goes against this. So it pushes the energy of the true answer **down**. It pulls the energy of **every** answer **up**, each in proportion to its present probability. An answer that the model wrongly finds likely gets the strongest pull.

### By hand: three answers

Three answers have the energies 1, 2 and 3, and the first one is true. Take $$\beta = 1$$ and treat the three energies themselves as the weights.

| Answer | Energy | $$P$$ | Slope of $$L$$ | After a step of size 0.5 | New $$P$$ |
|---|---|---|---|---|---|
| true | 1 | 0.665 | 1 − 0.665 = +0.335 | 0.833 | 0.722 |
| wrong, close | 2 | 0.245 | −0.245 | 2.122 | 0.199 |
| wrong, far | 3 | 0.090 | −0.090 | 3.045 | 0.079 |

The loss fell from $$-\ln 0.665 = 0.408$$ to $$0.326$$. And look at the three slopes: 0.335 − 0.245 − 0.090 = 0. They always cancel. So this loss does not care how high the whole landscape lies. It only cares about the **differences** between the answers. (In a real network the energies share their weights, so they can all rise or fall together.)

{{SK:g2_push|The three slopes. The pull on a wrong answer is its probability.}}

This is what "contrastive" means: the loss needs the wrong answers, to have something to pull. The notes say it in a box of its own:

> [!PAPER] Dawid and LeCun (2023) · §4.1.2 · page 15
> [![The gradient of the second term is an average over the model's own distribution, so the negative log-likelihood is a contrastive method](/img/jepa/papers/g2-nll.png)](/img/jepa/papers/g2-nll.png)
>
> **What it says:** Eq. 5 is the slope of our second term, with an integral in the place of the sum. You can estimate it with random samples from the model. Then the box: the "likelihood is then a contrastive method".
>
> **What it means:** for the training step you do not need $$Z$$ itself. Draw some answers from the model's own distribution and pull those up. But drawing fair samples among $$10^{462}$$ pictures is a hard problem of its own.
>
> The notes add a second complaint. If the right answers lie on a thin surface, maximum likelihood wants the gap between "on the surface" and "just beside it" to be infinite. They call the result an "infinitely deep and infinitely narrow canyon". Nothing in the loss says stop.

You can see the depth of this canyon in the smallest example. Take two answers, the true one $$\Delta$$ lower than the other. The loss is $$\ln(1 + e^{-\Delta})$$: 0.313 for a gap of 1, then 0.0067 for 5, then 0.00005 for 10. It falls for ever and never reaches zero. In practice something else must stop it, such as weight decay.

In fairness: this holds when one answer is always the true one. The data at our peg are split 50 to 50. Then the best likelihood gives both exits the same energy, and the model learns honest odds. (The three impossible exits still want a wall without end.) Honest odds are something the bare energy cannot give.

## Two ways to shape a landscape

Lowering the energy of the data is easy. The question is always how the rest stays high. The notes sort all methods into two families.

> [!PAPER] Dawid and LeCun (2023) · §4 · page 14
> [![Three landscapes: a bad fit, a contrastive method that pulls up green samples, and a regularised method that squeezes the low region from all sides](/img/jepa/papers/g2-two-families.png)](/img/jepa/papers/g2-two-families.png)
>
> **What it says:** (b) contrastive methods lower the energy of the training samples and raise it at other samples. (c) Regularised methods "limit the volume of space" that low energy can take.
>
> **What it means:** in (b) you need green points everywhere around the data, and "around" gets huge in many dimensions. In (c) you never ask where the wrong answers are. You say: there is only so much valley to give away. If the data take it, little is left for the rest. This is the aim, and not a guarantee.

| | Contrastive | Regularised |
|---|---|---|
| What should be high | the chosen wrong answers | everything that got no share of the valley |
| Needs | many good wrong answers | a term or a design that keeps the valley small |
| Breaks when | the space is large and a gap is left open | the limit misses something |
| Examples | maximum likelihood, [InfoNCE](jepa-push-apart-or-balance.md) | a small $$z$$, [VICReg](jepa-vicreg.md), [SIGReg](jepa-sigreg.md) |

The authors prefer the second family for large problems, because of the many dimensions. This is a bet, and not a theorem. Image encoders trained with negatives work well too.

How does this concern a JEPA? Its energy is the distance between a predicted and a true embedding. Both come out of networks that learn. So they have an easy way to make all energies low at once: let all embeddings be the same. Here the "volume of the valley" is a question about the cloud of embeddings. Is it spread out, or a single point?

## Summary

- The Gibbs formula turns energies into probabilities: $$e^{-\beta E}$$ divided by a sum over all answers. For a colour picture of 8 × 8 pixels this sum has about $$10^{462}$$ terms.
- A latent variable $$z$$ carries what $$x$$ cannot tell. With $$z = \pm 1$$, one predictor gives both exits of the ball.
- The free energy removes $$z$$: $$F = \min_z E$$, or the soft version $$-\frac{1}{\beta} \ln \sum_z e^{-\beta E}$$, which goes to the minimum when $$\beta$$ grows.
- If $$z$$ can be anything at no cost, every answer can get the energy 0, and the model knows nothing. So $$z$$ must be limited.
- The slope of the NLL pushes the true answer down and pulls every answer up by its probability. Maximum likelihood is a contrastive method.
- Contrastive methods raise chosen wrong answers. Regularised methods limit the room for low energy.

What does it look like when a landscape goes flat in a real training, and would you notice? [The next page](jepa-collapse.md) lets it happen.

## References

- A. Dawid, Y. LeCun, [Introduction to Latent Variable Energy-Based Models: A Path Towards Autonomous Machine Intelligence](https://arxiv.org/abs/2306.02572), 2023.
- Y. LeCun, S. Chopra, R. Hadsell, M. Ranzato, F. J. Huang, [A Tutorial on Energy-Based Learning](https://yann.lecun.com/exdb/publis/pdf/lecun-06.pdf), 2006. Sections 2 to 4.

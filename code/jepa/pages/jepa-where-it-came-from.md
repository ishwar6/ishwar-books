---
title: "Where JEPA Came From: From 1992 to AMI Labs"
description: "The idea behind JEPA is thirty years older than its name. The papers of 1992, signatures on a credit card, V-JEPA, a new company and a loud quarrel."
date: 2027-01-02
tags: [jepa, history, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 1
motif: timeline
accent: "#4fd1a1"
---

In January 1992 two researchers in Toronto described a network with two halves. Each half looked at its own small piece of a picture. Nobody gave them labels. They only had to **agree** with each other.

Then came the warning. If you train them to make their outputs similar, the paper says, this "usually causes each module to produce the same constant output that is unaffected by the input".

That is collapse, the problem that fills half of this section, in a paper that is **30 years older** than the name JEPA. This page tells how the idea was found, left alone, found again and made large. At the end comes the question over which people still quarrel: what is new in it?

> [!TIP] The whole story in one minute
> In 1992 two papers let one network agree with, or predict, the output of another. Both saw that constant outputs are a trap, and both had a way out. In 1993 a pair of equal networks compared signatures. Then the idea lived on in a few papers. Between 2018 and 2021, large computers made it work without labels on real photos, and new guards against collapse appeared.
>
> In 2022 Yann LeCun gave the family a name and a place in a larger plan. Since then it has grown from photos to video to robots, and since 2026 there is a company around it.

{{FIG:timeline|The road to JEPA. Blue: networks that should agree. Orange: networks that predict an output of another network. Green: models with the name JEPA. Red: the company. The steps are not to scale.}}

## 1992: two halves that must agree

Suzanna Becker and Geoffrey Hinton used pictures made of random dots, one for the left eye and one for the right. Each picture alone is pure noise. Only when you compare the two do you see a surface with a depth.

One half of the network saw a small patch of the surface through **both** eyes. The other half saw the patch beside it, also through both eyes. What could the two agree on? Not on the dots, because these are random. Only on the **depth**, because a surface is smooth.

> [!PAPER] Becker and Hinton (1992), Self-organizing neural network that discovers surfaces in random-dot stereograms · Nature 355 · page 161
> [![A paragraph of the paper about constant outputs, and its figure with two modules that look at neighbouring patches and maximise the mutual information between their outputs](/img/jepa/papers/g1-becker-hinton.png)](/img/jepa/papers/g1-becker-hinton.png)
>
> **What it says:** To make the outputs agree is not enough, because both modules may give "the same constant output". The outputs should agree **and** carry information about the input.
>
> **What it means:**
>
> Read this as a description of collapse, long before the word was used for it. Two people who always say "yes" agree perfectly, and you learn nothing from them.
>
> Then look at the drawing. Two inputs, two networks, one comparison on top: a joint-embedding architecture. What is missing, compared with JEPA, is a predictor between the two sides. But it is near. In a later figure of the same paper, extra units predict the output of one module from its **neighbours**.

Their way out was a score to make large. Let $$a$$ and $$b$$ be the outputs of the two halves and $$V$$ the variance over many cases:

$$
I = \tfrac12 \log \frac{V(a+b)}{V(a-b)}
$$

The bottom is small when the two agree. The top is large when they **vary** together. Suppose that both outputs are the same bell-curve signal plus independent bell-curve noise. Then $$I$$ is the information that their average carries about the signal.

**By hand.** Four cases, with $$a = (1, -1, 1, -1)$$ and $$b = (1, -1, 1, 1)$$. They agree three times out of four.

- $$a + b = (2, -2, 2, 0)$$, with mean 0.5 and variance $$3 - 0.25 = 2.75$$
- $$a - b = (0, 0, 0, -2)$$, with mean −0.5 and variance $$1 - 0.25 = 0.75$$
- $$I = \tfrac12 \ln(2.75 / 0.75) = 0.65$$

Now shrink all outputs to half. Both variances fall to a quarter, and $$I$$ stays at 0.65. So shrinking no longer pays. (The score is not a complete guard. It does not notice when $$b$$ is always 100 larger than $$a$$. For constant outputs it is 0 divided by 0.) You can watch both rules here.

{{SCENE:jp_g1_agree|Eight cases, two halves. Blue and green balls are the two outputs for the same case, and a red rod joins them. With "only agree" everything moves to one height. With the score I, the mean squared gap becomes four times smaller and the cases stay apart.}}

In 2021 the [VICReg](jepa-vicreg.md) loss asked for the same two things in separate terms: be close, and keep a variance. The idea had waited for nearly thirty years.

## 1992 again: one network predicts another

In November of the same year, Jürgen Schmidhuber and Daniel Prelinger wrote a report with the title *Discovering Predictable Classifications*. It begins with the same thought as this section. You cannot predict the next word after "Henrietta eats", but you can predict that it will be some kind of food. So predict the **class** and not the word.

> [!PAPER] Schmidhuber and Prelinger (1992), Discovering Predictable Classifications · University of Colorado, CU-CS-626-92 · page 2
> [![A paragraph and the first equation of the report: the first network should predict the output of the second network, and the error between the two outputs is made small](/img/jepa/papers/g1-pmax.png)](/img/jepa/papers/g1-pmax.png)
>
> **What it says:** The task of the first network "is not to predict T2's raw environmental input but to predict T2's output instead". Equation 1 is the squared distance between the two outputs.
>
> **What it means:**
>
> This is the sentence that matters. The input is not predicted. The **output of another network** is. With our names: the target is an embedding.
>
> The report also sees the trap and adds a second term, $$D_2$$. It makes the outputs of the second network tell different inputs apart. With $$M$$ for the error between the two outputs, the first network makes $$M$$ small. The second one makes $$\varepsilon M + (1 - \varepsilon) D_2$$ small. Be predictable, and do not collapse.
>
> Some JEPAs of today, such as LeJEPA, have a loss of this form. I-JEPA has no second term and uses a slow copy.

{{SK:pmax|In short: in both, a network guesses the output of another network and not its input. Most JEPAs put a separate predictor between the two sides. The authors of PMAX thought of this too and left it out.}}

The authors called it predictability maximisation, and it is often written PMAX. The tests were small, as they had to be in 1992.

## 1993 to 2006: signatures and the word "collapsed"

In 1993 a group at Bell Labs, with LeCun among the authors, had a practical problem. Is this signature real? For the training they took two copies of the same network, gave each one signature, and compared the two outputs. Because the two networks are equal, like twins, they called it a **Siamese** network. Later one copy was enough. Its output was compared with a small model of the person's last six signatures.

The output had to be tiny. The signature had to fit on the magnetic strip of a credit card, in 80 bytes. One of the networks needed only 38. Perhaps this was the first embedding with a strict budget. Training took a few days. The data came from 219 people, and the paper remarks that some of them had signed as "Mickey Mouse".

They avoided collapse with labels. The data had real pairs and forged pairs, so the network knew what should be close and what should be far.

In 2006, Raia Hadsell, Sumit Chopra and LeCun wrote down a general rule for this, known as DrLIM. Pull similar pairs together, and push the others apart until they have a certain distance. They also say what happens with similar pairs alone: it "will usually lead to a collapsed solution". Here the word appears in the sense that we use.

The price of pushing is visible in the same paper. For 30,000 similar pairs they used about 18 million pairs that were not similar. [Push apart or balance](jepa-push-apart-or-balance.md) explains why pushing gets so expensive.

## 2018 to 2021: it begins to work

After 2012 most researchers trained on labels, but not all. In 2015, [Carl Vondrick and others](https://arxiv.org/abs/1504.08023) took 600 hours of video from the web. They predicted the embedding of a picture 1 to 5 seconds ahead. They even used a hidden variable for several possible futures. The encoder of the target was not learned, but came from an older network.

Then the labels became the limit, and the old idea came back with much more computing power. At the NIPS conference in December 2016, LeCun used a picture that many still know. If intelligence is a cake, learning without labels is the cake itself, and labels are only the icing.

Five papers of this time each hold one piece of JEPA.

| Year | Paper | The piece it holds |
|---|---|---|
| 2018 | CPC | predicts the future **in embedding space**, with many wrong examples to push against |
| 2020 | SPR | predicts its own future embeddings, **given the actions**, for playing Atari games |
| 2020 | BYOL | no wrong examples. A predictor **and** a slow copy are enough |
| 2021 | VICReg | no slow copy. One term keeps every number varying, one keeps the numbers from saying the same |
| February 2022 | data2vec | hides parts of an input and predicts the embeddings of the **whole** input, for photos, speech and text |

**CPC** from DeepMind says in its abstract that it learns by "predicting the future in latent space". It is the same reason as ours: a model that rebuilds every detail wastes its capacity.

**SPR** is the one that is often forgotten. It has an encoder, a predictor that takes an action, a copy of the encoder for the target, and a loss between embeddings. Today one would call it an action-conditioned JEPA, used beside normal reinforcement learning.

After only 100,000 steps per game, its best version beat human players in 7 of 26 games. That version also changed the pictures at random, and its copy was not slow but always up to date.

**BYOL** surprised everybody. Its loss has a collapsed answer with a perfect score, and still the training did not go there. It learned without any negative examples. A linear classifier on its frozen embeddings then reached 74.3% on ImageNet. Both parts are needed: without the predictor, or without the copy, a shorter test fell to 0.3% or less.

Why it does not collapse kept theorists busy for years. [The slow teacher](jepa-the-slow-teacher.md) has the best answer so far.

**data2vec** came four months before LeCun's paper and is the nearest relative of I-JEPA.

So in early 2022 all pieces were on the table: prediction between embeddings, actions, a slow copy, and terms against collapse.

## 2022: a name and a plan

On 27 June 2022, LeCun put a position paper on the OpenReview site, *A Path Towards Autonomous Machine Intelligence*. Meta had already described its main ideas in February. It contains no experiment that made it famous. Its effect was of another kind:

- It gave the family **one name** and one drawing. Before, each method had its own story.
- It gave the predictor an optional latent $$z$$ for what $$x$$ cannot tell.
- It gave the model a **job**: to be the world model in a machine that plans. [LeCun's plan](jepa-lecuns-plan.md) is about this.
- It put JEPAs on top of each other, for long plans.

(We could not read the paper itself. This list comes from Meta's post and from the lecture notes of Anna Dawid and LeCun.)

## 2023 to 2026: from a photo to a robot

Then the name became models. All of the following numbers are from their authors.

| When | Model | What was new |
|---|---|---|
| January 2023 | I-JEPA | holes in photos. A ViT-H model was trained on ImageNet with 16 graphics cards in less than 72 hours |
| February 2024 | V-JEPA | 2 million videos, and only a loss between embeddings |
| June 2025 | V-JEPA 2 | over 1 million hours of video. For V-JEPA 2-AC, a new predictor then learned from less than 62 hours of recorded robot videos |
| November 2025 | LeJEPA | no slow copy, no stopped gradient, one extra term |
| March 2026 | LeWorldModel | a small world model trained from pixels with two terms, on one graphics card |
| March 2026 | V-JEPA 2.1 | better embeddings for each place in the picture |
| October 2026 | H-JEPA | several JEPAs on top of each other, for long plans |

Two lines run through this table. The first goes up in size: photos, videos, a robot arm. The second goes down in tricks: the slow copy disappears, and then most of the knobs. The later pages follow both.

## Leaving Meta

In November 2025 LeCun announced that he would leave Meta at the end of the year. He had been there for twelve years, five as the founding director of its research lab FAIR and seven as chief AI scientist.

What is confirmed about the new company, AMI Labs (Advanced Machine Intelligence)?

- In December 2025 the press reported its chief executive, Alexandre LeBrun, who had led the medical company Nabla. LeCun is executive chairman and stays a professor at New York University.
- On 10 March 2026 the company announced **1.03 billion dollars** of first money, about 890 million euros, from a group with five leading investors. Press reports give a value of 3.5 billion dollars before this money.
- It has offices in Paris, New York, Montreal and Singapore.
- In March 2026 it had no product, and said that the first year would be for research.

We found no product announcement up to the start of 2027. So nobody outside can say yet whether the plan works as a business. Money shows that investors believe in an idea. It is not a measurement.

## The quarrel: who was first?

On 31 March 2026 Schmidhuber published a note with a clear claim: JEPA "is essentially identical" to his PMAX of 1992. He updated it twice, the last time on 28 December 2026. The argument ran on social media through the whole year. We quote LeCun's replies as the note reproduces them, because we could not open the original posts.

**LeCun's side.** "No one is claiming it's new. You didn't invent it either." He says that ideas are cheap, and that the credit belongs to those who make them work. He also says that PMAX has no predictor of the JEPA kind, and that its errors are made large and not small.

**Schmidhuber's side.** He says that this last point confuses PMAX with his other method, PMIN, where the networks try **not** to be predictable. He points to equations 1 to 3 of the report.

Both have a reason. In PMAX as a whole, the error between the two networks is made small. But one of the ways to fill $$D_2$$ uses PMIN inside. There, small helper networks guess each number of an embedding from its other numbers, and the embedding learns to make **their** errors large.

We read the report. Here is what the pages support:

| Question | What the 1992 report shows |
|---|---|
| Is the target the output of a network? | Yes, in so many words |
| Is the error between the outputs made small? | Yes. Equation 1 is a distance to be minimised |
| Is there a term against collapse? | Yes, $$D_2$$ |
| Is there a separate predictor between two encoders? | Not in the tests. The report says that one "could introduce" such networks and calls them "unnecessary additional complexity" |
| A latent $$z$$, planning, a stack of levels? | No |
| Tests on real photos or videos? | No, small artificial tasks |

So on the direction of the error the report agrees with Schmidhuber. On the parts that were added later it agrees with LeCun. "Essentially identical" goes further than we would go. And "no predictor" hides that the authors had thought of one and decided against it. And there is a nice detail. In the same note Schmidhuber says that he does not think PMAX was so important, and that he would keep predicting pixels.

Becker and Hinton had published ten months before. The 1992 report compares itself with an even earlier report of theirs, from 1989. The Siamese paper, too, credits an earlier network for fingerprints, by Pierre Baldi and Yves Chauvin. Ideas rarely have one father.

## So what is new?

Our own judgement, after reading these papers side by side:

- **Not new:** to let networks agree, to predict an output and not an input, to see collapse, and to fight it with a second term.
- **New around 2020:** guards that work on real photos at a large scale. The surprise was that a predictor with a slow copy can be enough.
- **New in 2022:** the whole as a plan. One recipe for images, video and action, with a world model that is used for planning.
- **New since 2023:** proof that it runs. Two million videos, a robot arm that moves things after training on 62 hours of robot videos, and losses with fewer tricks.

To have an idea and to make it work are two different things, and both deserve a name in the history.

## Summary

- Becker and Hinton described collapse in January 1992 and prevented it with a score for agreement and variation.
- Schmidhuber and Prelinger predicted the output of a network, not its input, in November 1992, with a term against collapse.
- The Siamese network of 1993 stored a signature in less than 80 bytes. In 2006, DrLIM used the word "collapsed".
- CPC, SPR, BYOL, VICReg and data2vec (2018 to early 2022) brought all the pieces, now at scale.
- In 2022 LeCun gave the family a name, an optional latent $$z$$ and a place in a planning machine.
- The models grew from photos to over a million hours of video, and lost tricks on the way.
- AMI Labs was founded at the end of 2025. In March 2026 it announced 1.03 billion dollars. We found no product so far.

**Next:** [Energy](jepa-energy.md). One number that says how well two things fit, and the first step into the mathematics.

## References

1. S. Becker, G. E. Hinton. [*Self-organizing neural network that discovers surfaces in random-dot stereograms*](https://www.cs.toronto.edu/~hinton/absps/naturebecker.pdf). Nature 355, 9 January 1992.
2. J. Schmidhuber, D. Prelinger. [*Discovering Predictable Classifications*](https://people.idsia.ch/~juergen/predmax1992.pdf). CU-CS-626-92, November 1992.
3. J. Bromley et al. [*Signature Verification using a "Siamese" Time Delay Neural Network*](https://proceedings.neurips.cc/paper/1993/file/288cc0ff022877bd3df94bc9360b9c5d-Paper.pdf). 1993.
4. R. Hadsell, S. Chopra, Y. LeCun. [*Dimensionality Reduction by Learning an Invariant Mapping*](https://cs.nyu.edu/~sumit/publications/assets/cvpr06.pdf). 2006.
5. A. van den Oord et al. [*CPC*](https://arxiv.org/abs/1807.03748), 2018. M. Schwarzer et al. [*SPR*](https://arxiv.org/abs/2007.05929), 2020. J.-B. Grill et al. [*BYOL*](https://arxiv.org/abs/2006.07733), 2020. A. Bardes et al. [*VICReg*](https://arxiv.org/abs/2105.04906), 2021. A. Baevski et al. [*data2vec*](https://arxiv.org/abs/2202.03555), 2022. C. Vondrick et al. [*Anticipating Visual Representations from Unlabeled Video*](https://arxiv.org/abs/1504.08023), 2015.
6. Y. LeCun. [*A Path Towards Autonomous Machine Intelligence*](https://openreview.net/forum?id=BZ5a1r-kVsf). June 2022. Not read for this page. The open sources are [Meta's post](https://ai.meta.com/blog/yann-lecun-advances-in-ai-research/) and the [lecture notes](https://arxiv.org/abs/2306.02572).
7. [*I-JEPA*](https://arxiv.org/abs/2301.08243), [*V-JEPA*](https://arxiv.org/abs/2404.08471), [*V-JEPA 2*](https://arxiv.org/abs/2506.09985), [*LeJEPA*](https://arxiv.org/abs/2511.08544), [*LeWorldModel*](https://arxiv.org/abs/2603.19312), [*V-JEPA 2.1*](https://arxiv.org/abs/2603.14482), [*H-JEPA*](https://arxiv.org/abs/2610.06805).
8. On the company: The Decoder, [20 November 2025](https://the-decoder.com/yann-lecun-leaves-meta-to-launch-new-ai-startup/). heise online, [22 December 2025](https://heise.de/-11122545). AMI Labs, [10 March 2026](https://amilabs.xyz/updates). The Next Web, [10 March 2026](https://thenextweb.com/news/yann-lecun-ami-labs-world-models-billion).
9. J. Schmidhuber. [*Who invented JEPA?*](https://people.idsia.ch/~juergen/who-invented-jepa.html) Technical note IDSIA-3-22, version 3, 28 December 2026.
10. N. Lao. [*Notes of the conference NIPS 2016*](https://noon99jaki.github.io/publication/2016-nips.pdf). The cake is on page 7.

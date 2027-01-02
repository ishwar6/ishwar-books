---
title: "The Debate: Is LeCun Right About Language Models?"
description: "Errors that grow with length, a child who sees more bytes than a model reads, and the best replies. Which arguments really speak for JEPA?"
date: 2027-01-02
tags: [jepa, world-models, nlp]
series: "JEPA, From the Ground Up"
group: 1
motif: waves
accent: "#4fd1a1"
---

Suppose that a language model goes wrong with a chance of only 1% at each token. Is that good? After 69 tokens, it has gone wrong in half of its answers. After 1,000 tokens, the chance of a clean answer is **0.00004**.

With this calculation Yann LeCun told audiences that today's kind of language model is a dead end. "It's not fixable (without a major redesign)", says [his slide of January 2024](https://www.ece.uw.edu/wp-content/uploads/2024/01/lecun-20240124-uw-lyttle.pdf).

But you can read a long answer of a good model today, and it is often fine to the last line. So either the sum is wrong, or something in it does not fit the real world. This page finds out which. Then it does the same with his second famous argument, the child who sees more than any model has read. And it asks a question that gets lost in most discussions: what does all this have to do with JEPA?

> [!TIP] The whole idea in one minute
> The formula for growing errors is correct, but it assumes that every error is final. Add a small chance of repair, and the share of right answers settles at a fixed level, however long they get.
>
> The child argument shows that much can be learned from seeing. It does not show **how**, and LeCun has made its numbers smaller over the years. Both are arguments against language models as the road to human-like machines. Neither is evidence that JEPA works. That evidence is in the tables of the earlier pages.

## Argument 1: errors grow with length

A language model writes one **token** after another, and each new token depends on all before it. LeCun draws all possible answers as a tree. The correct answers are a small part of this tree. At each token there is a chance $$e$$ to step out of the correct part, if the answer is still inside. If you cannot return, the chance to be still inside after $$n$$ tokens is

$$
P(\text{correct after } n) = \underbrace{(1-e)\,(1-e)\cdots(1-e)}_{n \text{ times}} = (1-e)^n
$$

**By hand**, with $$e = 0.01$$:

- after 1 token: 0.99
- after 2 tokens: 0.99 × 0.99 = 0.9801
- after 69 tokens: 0.50
- after 100 tokens: 0.37
- after 1,000 tokens: 0.00004

Ten times fewer errors only make the rope ten times longer. With $$e = 0.001$$, one half is reached after 693 tokens. To see where the curve falls, use $$(1-e)^n \approx e^{-en}$$, where the $$e$$ at the bottom is the number 2.718. What counts is the product of error rate and length.

{{SK:tree|In short: in LeCun's picture one wrong step leaves the green part for ever. The dashed arrow is the way back that his formula does not have.}}

### The assumption that breaks it

The algebra is fine. But it assumes two things. The chance $$e$$ is the same at each token, whatever came before. And there is no way back. LeCun knows that the first is strong. In an [interview of March 2024](https://lexfridman.com/yann-lecun-3-transcript/) he calls it "a very strong assumption" that the errors are independent.

Let us change only the last one. Let an answer that is off the track return with chance $$r$$ at each token. A model can go back and correct a line. It can also check a sum, run a program, or look something up. Write $$p_n$$ for the chance to be on the track after $$n$$ tokens:

$$
p_{n+1} = \underbrace{p_n\,(1-e)}_{\text{stays right}} + \underbrace{(1-p_n)\,r}_{\text{comes back}}
$$

After many tokens nothing changes any more, so $$p_{n+1} = p_n = p$$. Then $$p\,e = (1-p)\,r$$, which gives

$$
\begin{aligned}
p_\infty &= \frac{r}{r+e} \\[2pt]
p_n &= p_\infty + (1 - p_\infty)\,(1-e-r)^n
\end{aligned}
$$

For the second line, subtract $$p_\infty$$ on both sides of the rule for $$p_{n+1}$$. The distance to $$p_\infty$$ then shrinks by the factor $$1-e-r$$ with each token, and it starts from $$p_0 = 1$$.

With $$e = 0.01$$ and $$r = 0.2$$: $$p_\infty = 0.2 / 0.21 = 0.952$$. This is the answer for 1,000 tokens, and also for a million. We let a computer play 60,000 answers for each setting, and the counts agree. This checks our algebra and not a real language model:

| $$e$$ | $$r$$ | after 100 | after 1,000 | Formula for 1,000 |
|---|---|---|---|---|
| 1% | 0 | 0.364 | 0.00002 | 0.00004 |
| 0.1% | 0 | 0.905 | 0.368 | 0.368 |
| 1% | 1% | 0.565 | 0.499 | 0.500 |
| 1% | 20% | 0.952 | 0.953 | 0.952 |

(The 0.00002 is a single answer of 60,000, so it is a rough count.)

One word of care. The two models do not measure the same thing. Without repair, $$p_n$$ is the chance that **nothing** ever went wrong. With repair, it is the chance to be right **at this moment**. Both are true of the same answers. With 1% and 20%, after 1,000 tokens, 95% are right and only 0.004% never had an error.

An answer with a mistake that was corrected counts. For a proof or a program that is what you want. For a surgeon it is not.

{{FIG:errors|Chance to be right after n tokens, with 1% errors. Without a way back the curve falls to zero. With a repair chance of 1% it settles at one half, and with 20% at 0.95. The points are counted in our simulation.}}

{{SCENE:jp_g1_errors|Choose the error rate, the repair rate and the length. Set the repair to zero to get LeCun's formula. Then give it a little.}}

### What the researchers reply

**Repair must be learned.** In 2024, [a team at Google DeepMind](https://arxiv.org/abs/2409.12917) asked a model to look at its answers to 500 maths problems once more. Nobody told it which ones were wrong. The normal model got worse, from 52.6% to 41.4%.

A version trained to correct itself got better, from 60.0% to 64.4%. So $$r$$ has a price, but it can grow.

**Not all tokens are equal.** A [preprint of 2025](https://arxiv.org/abs/2505.24187) (second version, May 2026) says that only about 5% to 10% of the tokens depend on things far back. It assumes that the others get safer as the text grows. Say that an answer of 1,000 tokens has 90 hard ones, and that only these have the 1% error. Then the chance is $$0.99^{90} = 0.40$$ and not 0.00004. If the other 910 have an error of only 0.1%, it is 0.16.

**The fault may lie deeper.** Gregor Bachmann and Vaishnavh Nagarajan point to another hidden assumption.

> [!PAPER] Bachmann and Nagarajan (2024), The Pitfalls of Next-Token Prediction · abstract · page 1
> [![Part of the abstract: the criticism that errors compound assumes that training has learned an accurate next-token predictor, and in some tasks it fails to learn one at all](/img/jepa/papers/g1-assumes.png)](/img/jepa/papers/g1-assumes.png)
>
> **What it says:** The popular criticism "crucially assumes" that training gave an accurate next-token predictor. In some tasks, training "can simply fail to learn" one in the first place.
>
> **What it means:**
>
> The formula speaks about small errors that add up while writing. This paper says: look earlier. Take a simple task: find the way through a small graph, where you must look ahead to pick the first step. In training, the model always sees the correct steps so far. So it learns to copy the next neighbour, and in these tests it only guessed the first step.
>
> So this is not a defence of language models. It is a better criticism of how they are trained. The authors also show, in early results, that it can help to predict several tokens at once.

**Long exact work was hard.** In 2023 the paper [*Faith and Fate*](https://arxiv.org/abs/2305.18654) gave GPT-4 products of two numbers with three digits. It was right in 59% of the cases. LeCun's slide points to this paper. But it does not show that errors grow with each token. And this was a model of 2023 that answered directly, without tools.

**And a similar problem hits JEPA.** This is the reply that we find most useful. A world model that predicts ten steps ahead feeds its own guess back into itself ten times. It is autoregressive too, only in embeddings. The [H-JEPA paper](https://arxiv.org/abs/2610.06805) of October 2026, with LeCun among its authors, says that over many fine steps "prediction error compounds".

The formula is another one, because these errors are distances and not "right" or "wrong". They may stay small or grow with each step.

The cure is similar too. A robot that [looks again after a few actions](jepa-planning.md) starts its next plan from a new picture and not from its old guess. That removes much of the error, but not all. A wrong world model stays wrong, and a broken glass stays broken. So the question is not only "words or embeddings". It is also: **how do you notice and correct an error?**

{{SCENE:jp_g1_paths|Forty answers start together, each with 1% errors per token. Blue: never wrong so far. Green: wrong once, but right again. Red: off the track. Repair brings answers back, but it does not make more of them blue.}}

### The part that remains

LeCun's second point in the same interview is about effort. A language model of this kind uses the same amount of computing for each token, he says, whether the question is easy or hard. A person thinks longer about a hard question. He wants a machine that **searches** for its answer, like the planner on [the page about his plan](jepa-lecuns-plan.md).

This was a good point, and the field moved. Models that write a long chain of thoughts first do spend more on hard questions. But they do it in words, one after the other, and not by making a cost small in a world model. Which way goes further is open.

## Argument 2: the child who has seen more

A child of four has read nothing. Still it knows that things fall, that a hidden ball goes on existing, and how to pour milk. LeCun counts the bytes.

**As he counted in January 2024:**

- A child of four has been awake for about 16,000 hours. That is 16,000 × 3,600 = 57.6 million seconds.
- The two optic nerves have about 2 million fibres, with about 10 bytes per second each. That is 20 million bytes per second.
- Together: $$5.76 \times 10^7 \times 2 \times 10^7 = 1.15 \times 10^{15}$$ bytes.
- A large language model had read $$10^{13}$$ tokens of 2 bytes: $$2 \times 10^{13}$$ bytes. A person would need 170,000 years to read that.

So the child saw about 50 times more.

**As he counts now.** The number changed. In [an interview of April 2025](https://www.newsweek.com/nw-ai/ai-impact-interview-yann-lecun-artificial-intelligence-2054237) he said about 1 million bytes per second for the nerve, and $$10^{14}$$ bytes for the text. In [a clip that went round in November 2026](https://technews.tw/2026/12/02/computer-scientist-yann-lecun-says-were-never-going-to-get-to-human-level-ai-by-just-training-on-text-as-he-compares-the-biggest-llms-to-a-4-year-old/), it is 2 million bytes per second. So the two are now about equal, and not 50 times apart.

{{SK:child|In short: the child's number became ten times smaller, and the text grew about five times. The argument went from 50 times more to about equal.}}

Who is right about the nerve? In 2006, Kristin Koch and colleagues measured cells in the retina of guinea pigs. About 100,000 of these cells send 875,000 bits per second. That is $$875{,}000 / 100{,}000 / 8 = 1.1$$ bytes per second for each cell. A human eye has about a million, so two eyes send about 2.2 million bytes per second.

This is our own rough calculation from their abstract. It assumes that human cells work like those of a guinea pig, and that no two cells say the same. It fits the new number and not the one of 2024.

### What the argument shows, and what not

It shows something true. Much knowledge about the world is not written in any book, and a child gets a lot of it without labels. But counting bytes does not measure who learns better from them.

Three replies are worth your time:

1. **Bytes are not knowledge.** As raw video, one second of a white wall has as many bytes as one second of a football match. Jieyu Zheng and Markus Meister [estimate](https://arxiv.org/abs/2408.10234) that our senses take in about a billion bits per second. In tasks such as typing or games, our behaviour uses about 10. So most of the input never shows in what we do. (We, not they, read this as support for JEPA: drop first, then predict.)
2. **A child does not only look.** It grabs, drops and tastes. It gets answers to its own questions. A model that watches videos does not.
3. **It does not name a method.** "Learn from video" is just as good an argument for a video generator. The bytes do not say that you must predict embeddings.

## Who says what

Some famous names are often put on one side or the other. We checked what each of them said, and about **what**.

| Who | Said | It is about |
|---|---|---|
| Richard Sutton, September 2025 | "To mimic what people say is not really to build a model of the world at all." | language models. The way out is learning from your own experience. Does not name JEPA |
| Gary Marcus, January 2026 | LeCun has "the right name for a thing we need", which is "world model", but "an inadequate implementation" | both. Agrees on language models, doubts JEPA, and wants explicit knowledge |
| Demis Hassabis, December 2025 | "Yann is just plain incorrect here" (as reported in the press) | general intelligence. LeCun had said that there is no such thing. Not about JEPA |
| Jürgen Schmidhuber, 2026 | JEPA "is essentially identical" to a method of 1992 | [who was first](jepa-where-it-came-from.md), and not if it works |
| Sergey Levine, June 2025 | next-frame video prediction did not work out as its researchers had expected | learning from video in general. Does not name JEPA |

Geoffrey Hinton and LeCun also disagree in public, mostly about how much language models understand and how dangerous they can become. That is a debate about language models. We found no solid source in which Hinton judges JEPA, so this page does not put words into anybody's mouth.

So of these five, only Marcus and Schmidhuber speak about JEPA itself. Sutton agrees with LeCun about language models. He also wants a learned model of the world, made from "you did things, you saw what happened". A list "for or against LeCun" mixes three questions that have different answers.

### A rival that looks closely

The most detailed technical criticism of JEPA that we found comes from a group around Eric Xing.

> [!PAPER] Xing, Deng and Hou, Critique of World Model · page 18 (version of June 2026)
> [![A paragraph that calls the emphasis of JEPA on abstract, predictable structure well-founded and then argues that a generative objective is a natural safeguard](/img/jepa/papers/g1-well-founded.png)](/img/jepa/papers/g1-well-founded.png)
>
> **What it says:** To learn abstract, predictable structure, as in JEPA, "is well-founded". But a generative loss gives "a natural safeguard" against losing information that the task needs.
>
> **What it means:**
>
> They agree with the aim and disagree about the risk. If you throw details away before you know the task, you may throw away the wrong ones. If the model must rebuild the observation, it has a reason to keep them. (For a very small detail, this reason is small too.)
>
> This is the traffic light of [our first page](jepa-predict-the-meaning.md) again: small, sudden and important. Remember that the authors propose their own, competing design. And their reply has a price, because rebuilding every detail costs effort. The two sides put the same risk in different places.

## Three questions, kept apart

{{SK:three|In short: three questions that are often mixed. A yes to one is not a yes to the next, and only the third can be answered with tables.}}

**1. Are language models enough for human-like machines?** LeCun says no. So do Sutton and Marcus, for other reasons. His formula does not prove it, because it forbids repair. The question is open.

**2. Do we need world models?** Many agree, also people who build with pixels, such as the teams behind Genie and Cosmos. Here LeCun is not alone at all.

**3. Is JEPA the best way to learn one?** Only here does JEPA itself stand before the judge. No slide about words or children can answer it. You need comparisons with the same data and the same task. [Why it is good](jepa-why-it-is-good.md) and [why it is bad](jepa-why-it-is-bad.md) collect them.

LeCun himself is careful when he speaks about details. To reach his goal one needs "major conceptual breakthroughs", he told [MIT Technology Review](https://www.technologyreview.com/2026/01/22/1131661/yann-lecuns-new-venture-ami-labs/) in January 2026. Somebody who says that is not claiming that the work is done.

> [!NOTE] A test for the next headline
> When you read "LeCun is right" or "LeCun is wrong", ask: which of the three questions is meant? What was measured? Would a video generator pass the same test?

Our own view, and it is only that: the arguments against language models are good warnings and weak proofs. The case for JEPA should stand on its experiments. They are interesting enough, and they also show where it fails.

## Summary

- $$(1-e)^n$$ is correct if the chance of an error is always the same and no error can be repaired. With 1% errors, half of the answers are off after 69 tokens.
- With a repair chance $$r$$, the share of right answers settles at $$r/(r+e)$$ as the text grows. With 1% and 20% that is 0.952.
- World models that roll forward also collect errors. Looking again removes many of them, but not all.
- The child argument went from 50 times more bytes (2024) to about as many (2025 and 2026).
- Bytes from the eye show that there is much to learn from seeing. They do not choose between JEPA and a video generator.
- Sutton, Hassabis and Hinton are often quoted in this debate, but what we found from them is not about JEPA.
- "Are language models enough?", "do we need world models?" and "is JEPA the best way?" are three questions.

**Next:** [Start here](jepa-start-here.md). Enough of opinions. What can you download today, and how do you get your own answer?

<details>
<summary>Run it yourself</summary>

The counts come from [`code/jepa/g1_errors.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/jepa/g1_errors.py). It needs only numpy and runs in seconds.

</details>

## References

1. Y. LeCun. [*Objective-Driven AI*](https://www.ece.uw.edu/wp-content/uploads/2024/01/lecun-20240124-uw-lyttle.pdf), slides 21 and 27. 24 January 2024.
2. L. Fridman. [Interview with Yann LeCun](https://lexfridman.com/yann-lecun-3-transcript/), transcript. March 2024.
3. M. Arbuzov et al. [*Beyond Exponential Decay*](https://arxiv.org/abs/2505.24187). Preprint, version 2, May 2026.
4. G. Bachmann, V. Nagarajan. [*The Pitfalls of Next-Token Prediction*](https://arxiv.org/abs/2403.06963). 2024.
5. N. Dziri et al. [*Faith and Fate*](https://arxiv.org/abs/2305.18654). 2023.
6. W. Zhang et al. [*H-JEPA*](https://arxiv.org/abs/2610.06805). October 2026.
7. Newsweek. [Interview with Yann LeCun](https://www.newsweek.com/nw-ai/ai-impact-interview-yann-lecun-artificial-intelligence-2054237). 2 April 2025.
8. K. Koch et al. [*How Much the Eye Tells the Brain*](https://doi.org/10.1016/j.cub.2006.05.056). Current Biology, 2006. We read the abstract.
9. J. Zheng, M. Meister. [*The Unbearable Slowness of Being*](https://arxiv.org/abs/2408.10234). 2024.
10. A. Kumar et al. [*Training Language Models to Self-Correct via Reinforcement Learning*](https://arxiv.org/abs/2409.12917). 2024.
11. Dwarkesh Patel. [Interview with Richard Sutton](https://www.dwarkesh.com/p/richard-sutton). 26 September 2025.
12. G. Marcus. [*Marcus weighs in (mostly) for LeCun*](https://garymarcus.substack.com/p/breaking-marcus-weighs-in-mostly). 6 January 2026.
13. S. Levine. [*Language Models in Plato's Cave*](https://sergeylevine.substack.com/p/language-models-in-platos-cave). 8 June 2025.
14. E. Xing, M. Deng, J. Hou. [*Critique of World Model*](https://arxiv.org/abs/2507.05169). Version of June 2026.

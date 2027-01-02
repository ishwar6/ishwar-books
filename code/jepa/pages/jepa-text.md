---
title: "JEPA for Text: Why It Is Hard"
description: "A hidden word is often a real choice, so its average meaning is no word. Four attempts at JEPA for text, and a small lesson on gains that were only luck."
date: 2027-01-02
tags: [jepa, nlp, maths]
series: "JEPA, From the Ground Up"
group: 8
motif: waves
accent: "#4fd1a1"
---
"The soup is ___." Is it hot or cold? You cannot know, and there is no word in the middle that is half right.

In 2026 two researchers trained the same kind of JEPA on pictures and on sentences. On pictures its embeddings stayed rich. On sentences they shrank until nothing could be read from them: 50.02% on film reviews, where the only answers are good and bad. BERT, trained on the same sentences to name the hidden word, reached 81.91%.

> [!TIP] The whole idea in one minute
> A JEPA that is trained with a squared error learns the **average** of all possible targets. For a hidden patch of a photo, the possible targets are alike, and their average is a good patch. For a hidden word they can be opposites, and their average means nothing. So the JEPAs for text that work add something. It is the usual loss on the next word, two views of one meaning, or a strict rule against [collapse](jepa-collapse.md). Some reported gains rest on few random seeds, and when 22 ideas are tried, the best one often looks good by luck alone.

## The average of two words is no word

Give each target one number. A hidden patch of fur is a little darker or a little lighter: 0.9 or 1.1, equally likely. A hidden word is *hot* or *cold*: +1 or −1, equally likely. Which single guess has the smallest mean squared error?

- **The patch.** The best guess is 1.0. The error is $$0.1^2=0.01$$. The guess is a normal patch of fur.
- **The word.** The best guess is 0. The error is $$1^2=1$$. The guess is a place where no word lives.

{{SK:tx_average|The same rule, two results. The best guess under a squared error is the average. Between two patches of fur there is fur. Between hot and cold there is no word.}}

We chose these numbers to show the idea. How far apart the targets really are depends on the encoder, and the next section looks at a measurement.

The averaging itself follows from the loss, and a larger network cannot escape it. Let $$s_x$$ be the embedding of what the model sees and $$s_y$$ the embedding of what is hidden. The predictor $$g_\phi$$ gives the guess $$\hat s_y=g_\phi(s_x)$$. For a fixed encoder, the average loss splits into two parts:

$$
\mathbb E\,\lVert g_\phi(s_x)-s_y\rVert^2=\underbrace{\mathbb E\,\lVert g_\phi(s_x)-\mathbb E[s_y\mid s_x]\rVert^2}_{\text{can be learned away}}+\underbrace{\mathbb E\,\operatorname{Var}(s_y\mid s_x)}_{\text{stays}}
$$

$$\mathbb E[s_y\mid s_x]$$ is the average target for this context. The first part is the squared distance from the guess to that average. The best predictor makes it zero. The second part is how widely the targets spread around it. For the patch the second part is 0.01, and for the word it is 1. The proof is the one in [why not pixels](jepa-why-not-pixels.md), with embeddings in place of pixels.

Here comes the danger. In a JEPA the target embedding is learned too. The second part can also shrink in another way: the encoder moves *hot* and *cold* to the same point. Then the loss is small, and the model can no longer tell them apart. So **the wider the possible targets are spread, the more the loss can gain by forgetting the difference.**

That does not prove that training goes there, but the pull exists. In text, the difference is often the whole message.

A normal language model does not have this problem. It gives a probability to each word: 50% hot, 50% cold. That answer is exact, and it keeps the two apart. This is the strongest argument for tokens, and it is a fair one.

## The same test on pictures and on sentences

Dinh and Vo named it "the JEPA paradox in language" in July 2026 and measured it. They trained an I-JEPA on 100,000 images and a text version, T-JEPA, on 100,000 sentences. Both had encoders of similar size and 15 passes over the data.

> [!PAPER] Dinh and Vo (July 2026, preprint) · Figure 1 · page 2
> [![Figure 1 of the paper: a cat photo with a hidden patch and four similar fillings, beside the sentence The cat blank on the mat with many different possible words](/img/jepa/papers/g8-text-paradox.png)](/img/jepa/papers/g8-text-paradox.png)
>
> **What it says:** masked patches have "a low-variance conditional distribution". Masked text leaves many valid words in different directions, and a squared error pulls the guess to their centre.
>
> **What it means:** the four fillings of the cat are all fur. The fillings of the sentence are *sat*, *lay*, *was*, *slept*. Their centre is a word that nobody wrote.

Their numbers fit the story. Halfway through the training, the estimated spread of the targets was 0.0149 for text and 0.0062 for images. The two estimates are made in different ways, so read them as a hint. The **effective rank**, the number of directions that the embeddings really use, fell from 4.66 to 1.57 for text. For images it rose and settled near 4.7 to 4.85. Five more text runs failed in the same way.

For a second test they trained on 3 million sentences and froze the models:

| Test | BERT, names the word | T-JEPA | Pure guessing |
|---|---|---|---|
| IMDB, film reviews | 81.91 | 50.02 | 50 |
| SNLI, does B follow from A? | 59.72 | 33.34 | 33.3 |

Two limits. It is one recipe and one size, and the collapse guard was only the [slow copy](jepa-the-slow-teacher.md). A stronger anti-collapse term might have saved the rank. An older result points the other way. **data2vec** (Meta, 2022) hid words and predicted the slow copy's embeddings, with no loss on words. Its target was the average of several layers, each one normalised. On the GLUE tests it had 82.7, and its BERT-type rival had 82.5.

So the recipe matters. What the 2026 paper shows is that the recipe for images cannot be copied to text as it is.

## First way out: two views of one meaning

If one hidden word is a free choice, hide something that is not. A request in words and the code that answers it have nearly one meaning: "lines that start with a digit" and `^[0-9].*`. Given the first, much of the second is known.

**LLM-JEPA** (Huang, LeCun and Balestriero, September 2025) uses such pairs to fine-tune a language model:

$$
\mathcal L=\mathcal L_{\text{next word}}+\lambda\; D\big(\hat s_y,\;s_y\big),\qquad D=1-\cos
$$

Here $$s_x$$ is the embedding of the request, taken from the last layer at its last token. $$s_y$$ is the embedding of the code, made by the same model. The predictor is not a new network: a few special tokens, [PRED], are added after the request, and the model itself turns them into $$\hat s_y$$. A mask stops the code from reading the request. With zero tokens the guess is simply $$s_x$$, and some of the best cells use that. $$\lambda$$ is the weight of the second term, and the authors try 0.5, 1, 2 and 4.

{{SK:tx_views|LLM-JEPA. The same language model embeds the request and the code. The extra term asks that one foretells the other.}}

The authors report large gains in some cells and almost none in others:

| Model and task, exact answers in % | Next-word loss | With the JEPA term |
|---|---|---|
| Llama-3.2-1B, NL-RX-SYNTH | 57.29 ± 5.32 | **71.46 ± 1.34** |
| OLMo-2-1B, NL-RX-SYNTH | 87.09 | 87.52 |
| Llama-3.2-1B, NL-RX-TURK | 22.49 ± 1.91 | **30.94 ± 1.13** |
| Llama-3.2-1B, GSM8K | 32.36 | 36.36 |

These are means of five seeds. Training needs a second pass through the model, and use costs nothing extra. For each cell the authors show the best of several settings of $$\lambda$$ and of the number of tokens.

One line in the appendix says more than the large table. With the JEPA term **alone**, accuracy is 0.00%, and the model writes nothing. The model needs the next-word loss to write at all. This is a JEPA that helps a language model, and it is not a replacement for one.

## Did the gain hold for others?

In May 2026 Biswa Sengupta (JPMorgan) tested 22 extra training losses on the same family of tasks, with Llama-3.2-1B. Some of them borrow from JEPA. The best gained 2.5 points (p = 0.003). The paper reports that no gain survives a correction for many tries. For 22 tries the limit at the 5% level is 0.05/22 = 0.0023, and 0.003 just misses it.

This is often told as "LLM-JEPA failed to repeat". **The paper does not claim that.**

It did not run the recipe with two views and [PRED] tokens, and it says that the full recipe was not tested. Most of its cells have three seeds. Its starting points differ too: its plain model reaches about 89% on SYNTH where the LLM-JEPA paper has 57%. It trains small added matrices (LoRA) and tests on 500 examples, so the two numbers are not one experiment.

The other side has support as well. In October 2026 another group, with its own method to promote, ran LLM-JEPA again with the same five seeds. Its chart shows about 57% to 71% on SYNTH and 22% to 31% on TURK, as in the first paper. So the gain can be repeated in that setting. What we do not know is how much is left above a strong starting point.

> [!PAPER] Sengupta (May 2026, preprint) · page 10
> [![Paragraph of the paper: one loss stands at plus 2.73 points on seed 0 and falls to plus 0.40 as the mean of three seeds](/img/jepa/papers/g8-seed-zero.png)](/img/jepa/papers/g8-seed-zero.png)
>
> **What it says:** one loss gained 2.73 points with the first seed. The mean of three seeds was +0.40. The author calls the first value a "single-sample artefact".
>
> **What it means:** a paper that had stopped after one seed would have printed a table with a clear winner. Two more seeds took most of the gain away.

## How often does luck look like progress?

We can compute this. In that paper the three scores of the plain model on TURK spread by 1.68 points. Suppose that all 22 extra losses do **nothing**. Draw a test score for each of them from a bell curve with this spread, each draw independent. Subtract the score of the plain model. Repeat for 20,000 invented papers:

```python
def study(rng, n):
    """One paper that tries 22 useless losses, n seeds each. The plain model and every loss have the same true score, 0."""
    plain = rng.normal(0, SPREAD, (STUDIES, 1, n))
    extra = rng.normal(0, SPREAD, (STUDIES, LOSSES, n))
    d = extra - plain                       # gain of every loss, seed by seed
    mean = d.mean(2)
```

```
seeds | one loss gains 2.5+ | best of 22 gains 2.5+ | typical best gain | some p < 0.05 | some p < 0.05/22
    1 |               14.5% |                 64.2% |             +3.19 |             - |                -
    3 |                3.4% |                 27.3% |             +1.84 |         44.2% |             4.7%
    5 |                0.9% |                 10.5% |             +1.43 |         40.2% |             4.3%
   10 |                0.0% |                  0.7% |             +1.01 |         37.2% |             3.8%
```

{{FIG:tx_seeds|The chance that a useless loss shows +2.5 points. Trying many things and showing the best is the main danger. More seeds help, and ten are almost safe here.}}

With one seed, two of three such papers would report a gain of 2.5 points or more from a useless idea. With three seeds it is still one of four. Read the last two columns as well. The p-value asks how often luck alone gives such a gain (a one-sided t-test here). With 22 tries, "p < 0.05" appears somewhere in about 40% of the papers, and more seeds hardly change that. Dividing the limit by 22 does.

By hand, for one loss and one seed: the difference of two scores spreads by $$1.68\sqrt2=2.38$$. A gain of 2.5 is then $$2.5/2.38=1.05$$ spreads above zero, and a bell curve exceeds that in 14.7% of draws. The simulation gives 14.5%. If a method and the plain model share their seeds, good and bad luck partly cancel, and the real risk is smaller than here.

{{SCENE:jp_g8_seeds|Each pillar is the mean gain of one loss. Add seeds and watch the false winner sink. In the second mode one loss truly helps, and with ten seeds only that pillar is above +2.5.}}

## Second way out: smooth paths

**Semantic tube prediction** (February 2026) needs no pairs. It looks at the embeddings $$h_s$$, $$h_r$$ and $$h_t$$ of three words in one text, in this order. It asks that the path between them does not bend:

$$
\mathcal L=\mathcal L_{\text{next word}}+\lambda\big[1-\cos(h_t-h_r,\;h_r-h_s)\big],\qquad s<r<t
$$

The bracket is 0 when the step from $$s$$ to $$r$$ and the step from $$r$$ to $$t$$ have the same direction. It is 1 when they stand at a right angle. The weight $$\lambda$$ is small, 0.02 in the best runs.

The authors report that 1/16 of the examples, each used 16 times as often, then match ordinary training on all of them, about 57%. They show this on SYNTH, with five seeds. It helps the usual loss, again, and does not replace it. Sengupta's study names a full test of this method as open.

## Third way out: predict steps, not words

**Language-Reasoning JEPA** (December 2026, accepted for ICLR 2027) changes what is predicted. In a puzzle, the state after a step is fixed by the state before it and the step. There is no hot or cold. The model is trained from nothing with a prediction loss plus [SIGReg](jepa-sigreg.md), and no loss on words at all. A second part, trained with it, learns how many steps are left.

The authors test it on puzzles that need more steps than any puzzle in training. It solves all of them when it may use 1.25 times the shortest number of steps. Language models with 20 to 90 million parameters reach 0 to 12%.

The fine print belongs to the result. The puzzles are synthetic, each step has one sure result, the list of allowed steps is given, and a perfect program carries them out. A frozen language model with the same extra part also reaches 100% in one of the settings. Without SIGReg the encoder collapses to nearly one point. On word problems from a second synthetic set it is well below the language models. So this supports one claim: **JEPA can plan over text when the state and the chosen step fix the next state.**

Proteins are a neighbour of text. ProteinJEPA (May 2026) keeps the loss on masked letters and adds a latent one. When it continues the training of finished protein models with equal compute, it wins 78 of 114 comparisons, by a small margin. From random weights the gain is not reliable. With the latent loss alone it loses on 17 of 19 tasks. It is the same pattern.

## What we take from this

| Idea | What makes it work | Evidence |
|---|---|---|
| Hide words, predict the embedding | averaged, normalised targets (data2vec) | worked in 2022, the image recipe failed in 2026 |
| Two views + next-word loss | the views share their meaning | authors and one other group, same five seeds |
| Smooth path + next-word loss | no free choice involved | authors, five seeds |
| Steps of a puzzle + SIGReg | the next state is fixed | authors, synthetic puzzles |

Our reading: text has no law against JEPA. It has many places where the future is open, and one guess under a squared error cannot clearly say "either of these". The hidden variable $$z$$ of [energy and probability](jepa-energy-and-probability.md) was made for this, and we found no text model that uses it well.

## Summary

- Under a squared error the best guess is the average of the possible targets. For opposite words it is no word.
- The spread of the targets cannot be learned away. In a JEPA the encoder can *hide* it, by moving different words to one point.
- In one careful study, the image recipe worked on pictures and fell to guessing on sentences. data2vec, with other targets, did work on text.
- LLM-JEPA predicts code from a request and keeps the next-word loss. With the JEPA term alone it writes nothing.
- Another group saw the same gain with the same seeds. A test of 22 other losses, from a stronger start, found no sure gain.
- With 22 useless ideas and one seed, the best one shows +2.5 points in 64% of our simulated papers.
- JEPA fits better where the state and the step fix what comes next, as in puzzles.

Sound, graphs, heartbeats and tables lie between pictures and words, and the results differ just as much.

## References

1. Dinh and Vo (2026). [The JEPA Paradox in Language: The Geometry of Linguistic Alternatives](https://arxiv.org/abs/2607.23531). Preprint.
2. Huang, LeCun and Balestriero (2025). [LLM-JEPA: Large Language Models Meet Joint Embedding Predictive Architectures](https://arxiv.org/abs/2509.14252). Version 2.
3. Sengupta (2026). [Representation Without Reward: A JEPA Audit for LLM Fine-Tuning](https://arxiv.org/abs/2605.15394). Preprint.
4. Huang, LeCun and Balestriero (2026). [Semantic Tube Prediction: Beating LLM Data Efficiency with JEPA](https://arxiv.org/abs/2602.22617). Preprint.
5. Laitenberger, Haller and Akbik (2026). [Language-Reasoning JEPA: A Latent World Model for Planning over Language](https://arxiv.org/abs/2612.35332). ICLR 2027.
6. Baevski et al. (2022). [data2vec: A General Framework for Self-supervised Learning in Speech, Vision and Language](https://arxiv.org/abs/2202.03555).
7. Nguyen et al. (2026). [ControlJEPA: Principled Trajectory Regularization via Lyapunov Tube Loss](https://arxiv.org/abs/2610.24951). Preprint, October 2026.
8. Ofer, Linial and Shahaf (2026). [ProteinJEPA: Latent Prediction Improves Protein Language Model Pretraining](https://arxiv.org/abs/2605.07554).

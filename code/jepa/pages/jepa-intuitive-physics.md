---
title: "Does V-JEPA Understand Physics? A Claim and a Shortcut"
description: "V-JEPA scored 98% on a physics test made for infants. Then a detector without any physics scored 99.8% on such films. What is left of the claim, step by step."
date: 2027-01-02
tags: [jepa, world-models, self-supervised-learning]
series: "JEPA, From the Ground Up"
group: 5
motif: timeline
accent: "#4fd1a1"
---

Show a baby a ball that rolls behind a box. Lift the box, and the ball is gone. The baby stares. It cannot tell you about physics, but its eyes say: *that should not happen*.

In February 2025 this game was played with V-JEPA. It had seen only videos, no rules and no labels. On a well-known test it noticed the impossible film in **98%** of the cases. The abstract said that predicting missing parts in a learned space is "sufficient to acquire an understanding of intuitive physics".

In November 2026 a detector was tried on the films of the same test. It knows nothing of objects or of motion. It solved **99.8%**.

Something in the films gave them away. This page follows the case in order: the test, the claim, the clue, and what is left.

> [!TIP] The whole idea in one minute
> Show a model two films that differ in one event, one possible and one impossible. If the impossible one **surprises** it more, it gets a point. Surprise means: how far is the prediction from what comes? V-JEPA scored 98% on one such test, IntPhys, and 62% to 66% on two others. Later it came out that the impossible films of IntPhys carry a faint trace of how they were made. Without the trace, newer JEPA models reach only 58% to 71%, so the proof is much weaker than it looked.

## The test: measure the surprise

Research with infants uses a method called **violation of expectation**. Show two scenes that are equal but for one event. If the infant looks longer at the impossible one, it had expected something else.

A network has no gaze, but a [JEPA](jepa-predict-the-meaning.md) has something better. It makes a prediction for what comes next, and we can measure the error.

{{SK:g5_voe|The same start, two different ends. The prediction is the same, and the distance to the film is the surprise.}}

The model sees $$C$$ frames of a clip and predicts the embeddings of the next $$M$$. Then it encodes the real frames and compares. For a window that starts at frame $$t$$, the surprise is:

$$
S_t = \big\lVert\, g_\phi\big(f_\theta(V_{t:t+C})\big) - f_{\bar\theta}\big(V_{t:t+C+M}\big) \big\rVert_1
$$

$$V_{t:t+C}$$ are the frames from $$t$$ to $$t+C$$. $$f_\theta$$ is the encoder, $$g_\phi$$ the predictor and $$f_{\bar\theta}$$ the slow copy, all frozen. The bars with the small 1 add up the absolute differences. The comparison uses only the embeddings of the $$M$$ new frames. Then the window moves on, and the values are averaged, or the largest one is taken.

**By hand.** Let the prediction be $$(1, 2, 0)$$. In the possible film the ball comes out, and the real embedding is $$(1, 1, 0)$$. The surprise is $$0 + 1 + 0 = 1$$. In the other film the ball is missing, with $$(0, 0, 3)$$. The surprise is $$1 + 2 + 3 = 6$$, which is more than one: a point for the model.

Guessing gives 50%. No probe is trained and no label is used. That makes the test so attractive: it asks what the model expects, and nothing else.

## The claim of 2025

> [!PAPER] Garrido et al. (2025), intuitive physics · Figure 1 · page 2
> [![Figure 1 of the paper. Left: bars for three tests, V-JEPA near 98 percent on IntPhys, 66 on GRASP and 62 on InfLevel, other models near 50. Right: the surprise over time rises at the impossible event](/img/jepa/papers/g5-physics-figure1.png)](/img/jepa/papers/g5-physics-figure1.png)
>
> **What it says:** V-JEPA is much more surprised by impossible videos than untrained networks, a pixel model and two language models that can see.
>
> **What it means:** look first at the three dark red bars, and not only at the tallest. The tests are different. IntPhys has simple rendered scenes with a screen. GRASP is rendered too and asks for ten rules. InfLevel-lab has filmed scenes, like those shown to infants.
>
> Then look at the curve at the bottom right. The surprise has its peak when a pyramid turns into a cube. It starts to rise a few frames earlier, because those windows already reach into the event. This is what one would hope to see. Remember the curve. In the next act, the *time* of the surprise becomes the clue.

The numbers, with the range that the authors give for chance effects:

| Test | V-JEPA, ViT-H | 95% range |
|---|---|---|
| IntPhys | **98%** | 95 to 99 |
| GRASP | 66% | 64 to 68 |
| InfLevel-lab | 62% | 60 to 63 |

The paper looked closer, with a smaller model trained five times. "Things do not vanish" went well on all three tests. "Things do not pass through each other" and "things bounce when they collide" were near chance. The authors say so themselves: rules inside one object, yes; rules between two objects, no.

They also tried less data. With only 128 hours of *different* video, the accuracy on IntPhys was still above 70% for each rule. But these hours were shown again and again, until the model had read about 30 years of film. So little variety was enough, and not little training.

### Two lines of small print

> [!PAPER] Garrido et al. (2025), intuitive physics · §2 · page 4
> [![A passage of the paper: for each property and model, the context size is chosen as the one that maximises performance](/img/jepa/papers/g5-physics-context.png)](/img/jepa/papers/g5-physics-context.png)
>
> **What it says:** for each rule and each model, the number of frames shown first is "the one maximizing performance".
>
> **What it means:** this is the best case and not an average one. All models got the same favour, so the comparison is fair. But it holds for GRASP and InfLevel. For IntPhys, the appendix describes a rule without this choice: take the smallest surprise over all context lengths. The two passages do not fit together perfectly. And with two frames for every rule, V-JEPA lost only little, the authors say.

The second line is in the appendix, on page 15. There the authors praise the clean data of IntPhys. The pairs are aligned "at the pixel level", and each frame is stored alone, "avoiding compression artifacts". This means that nothing blurs the films. If there is a difference between two films, even a tiny one, it is still there.

Nobody saw a problem in this at the time. We read it today as the first clue.

## A harder test: June 2025

Four months later a group at Meta published **IntPhys 2**. Three of its authors had also signed the 98% paper. The scenes are richer, the camera moves, and the films come in sets of four. The same event is possible in one pair and impossible in the other, because an obstacle is there or not. So the set is built to leave fewer shortcuts.

- People: 96% right, and they judged single films. The video models got pairs, which is easier.
- The best V-JEPA model: 57.5%, and that is the best of about a dozen settings. In 2026 another team chose the settings on separate films and got 53.8%.
- The V-JEPA with the 98%: 53.8% as well.
- The best language model that can see: 55.6%. That was June 2025. The 2026 paper quotes 77.4% for the best one, from a public leaderboard with a harder form of the test.

The older test had suggested that the problem was nearly solved. The new one said: hardly begun. There were two ways to read this. Perhaps the model knows physics, but only in simple scenes. Or the old test had measured something else.

## The clue: November 2026

Again it was a group at Meta. They had trained a new JEPA with pictures and sound, and it did very well on the old IntPhys. One of their models reached 99.4%. But they also looked at *when* it was surprised.

An object stands behind a screen. In the impossible film it vanishes there. You can only know this when the screen falls. But the surprise rose about **three seconds earlier**, when nothing could be seen.

> [!PAPER] Villar-Corrales et al. (2026), JEP-AV · Figure S5 · page 31
> [![Figure S5 of the paper: frames of possible and impossible films. In the occluded case, both the splice detector and the prediction error of the model jump at the cut at about 3 seconds, long before the screen falls at about 6 seconds](/img/jepa/papers/g5-splice-figure.png)](/img/jepa/papers/g5-splice-figure.png)
>
> **What it says:** the measure of a simple detector and the error of their own model "both jump at the cuts between two renders", and not at the physical event.
>
> **What it means:** take the lower half, (b). The three frames of the impossible film look perfect. At 3.1 seconds the small curve jumps anyway. The grey band near 6 seconds is when the screen is down and the missing object can be seen. A model that is surprised by *physics* should react there.

How is an impossible film made? Render one film with the object and one without it. Take the beginning of the first and the end of the second. Cut while the screen hides the object, so that nobody sees the joint.

But every render has its own faint noise, 1 to 2 of 255 grey levels. No person can see it. At the cut, the noise of the whole picture changes. Possible films have no cut. So "the noise changed" means "impossible", without any physics.

{{SK:g5_clue|The film is changed behind the screen. The noise betrays it at once, the physics only later.}}

The authors wrote a detector for this one thing. It "has no notion of objects, motion or physics". It solved all but 12 of 6,480 pairs, which is 99.8%. In those 12, the two films are the same as far as any model reads. So on these pairs nobody can do better.

{{SCENE:jp_g5_splice|A ball, a box and a wall with faint noise. The red bar in front shows how much the wall changes from frame to frame. In the repaired film the bar is gone, and only the missing ball is left.}}

### After the repair

The repair is simple. Where two films differ by no more than 3 grey levels, copy the pixels of the possible film over. Then the noise does not change at the cut. They call the result IntPhys v1.1, and they tested the models again:

{{FIG:g5_repair|Right answers on pairs, before and after the repair. The bars start at 50%, which is chance. Numbers of the JEP-AV paper, Table S11.}}

Most models lose a lot. V-JEPA 2.1 falls from 92.4% to 64.6%. Their own best model falls from 99.4% to 70.8%. One model, V-JEPA 2 in size g, seems not to use the trace: 64.3% before, 64.7% after. All settings were chosen on repaired films, so the values before the repair could be higher with others.

The authors draw the conclusion against themselves. Scores on the old release "largely measure sensitivity to the splice", and this would explain the near-perfect numbers, "including our own". One of them, Emmanuel Dupoux, had helped to make IntPhys, had signed the 98% paper, and is an author of IntPhys 2. This is how it should work.

### What this does not say

- **The 98% comes from another set of films.** It is the small public part of IntPhys, with 120 films for each rule. On the large hidden part the same model got 99.7% or more, with another way to score.
- **The 98% model was not tested again.** The paper repeats its published score but has no value for it on v1.1. So nobody can say "its true score is 65%".
- **The scores after the repair are above chance.** With 6,480 pairs, guessing gives 50% plus or minus 1.2. Values of 58% to 71% are small, but they are not luck.
- **The other two tests are not touched.** GRASP and InfLevel are made in other ways, and nobody has reported this trace there. But GRASP has weak spots of its own. The 2025 authors saw that even untrained networks could use false clues in it.
- **One paper found it,** and it is a preprint of 27 November 2026. We know of no independent repeat yet.

## We plant a shortcut ourselves

You need not take this on trust. The trick is easy to build, so we built it. Our world is a strip of 32 by 8 pixels with a ball and a screen.

Half of the films have a ball and half have none. All training films are possible. A tiny V-JEPA with three blocks learns to fill tubes and to predict the future. Then it sees 1,000 pairs of a possible and an impossible film. In one half of them the ball vanishes behind the screen. In the other half a ball comes out of nothing.

The impossible films are spliced, and each render has its own noise of up to 2 grey levels. The detector needs few lines:

```python
def switch_detector(possible, impossible):
    """No objects, no motion, no physics: at the first frame where the
    two clips differ, whose background changes more? `paired` counts the pairs
    where the impossible clip has the higher number. A tie counts half."""
    differ = (possible - impossible).abs().flatten(2).amax(2) > 1e-6
    k = differ.float().argmax(1).clamp(min=1)
    i = torch.arange(len(k))
    def change(v):
        d = (v[i, k] - v[i, k - 1]).abs() * 255
        quiet = d < 4.5              # leave out the pixels of a moving ball
        return (d * quiet).sum((1, 2)) / quiet.sum((1, 2))
    return paired(change(possible), change(impossible))
```

Then we repaired the films: all clips of a scene share one noise. Here is the result, over five training runs:

| | Spliced films | Repaired films | Repaired: ball vanishes | Repaired: ball appears |
|---|---|---|---|---|
| Detector without physics | **100%** | 50% | 0% | 100% |
| Tiny V-JEPA, mean of five runs | 94.1% | 94.2% | 88.4% | 100% |
| lowest and highest run | 89.6% to 99.7% | 89.7% to 99.7% | 79.4% to 99.4% | 100% |
| The same network, not trained | 52.7% | 52.6% | 32.9% | 72.2% |

Four lessons are in this table.

**A perfect score can mean nothing.** The detector wins the first column and knows nothing. After one small repair it is useless.

**A model need not use the shortcut.** Our small network gets the same score with the trace and without it. So a shortcut in a test does not prove that a model used it. You have to repair the test and measure again.

**An average can hide a pattern.** A ball that moves in the open tends to raise the error, even in most untrained networks. So films in which a ball *appears* are the easy half. Only the other half tests the rule "what goes in comes out". There our network has 88%, and not 94%.

**Chance is wider than it looks.** The untrained networks average 53%, but single ones scored between about 42% and 75%. A random network can prefer one kind of film for no good reason. This is why the 2025 paper compared its models with twenty untrained ones, and not with one.

Our world is a toy. The network trained on the same kind of films that it was tested on. The big models learned from web videos and met the test scenes for the first time. So our numbers say nothing about them.

## Global or local? A second warning

The surprise is one number for a whole film. In it, the error of the ball and the error of a flickering wall are added up. A short preprint, also of November 2026, asked what happens if you look only at the place and the time of the violation.

It took 150 pairs of films and a small V-JEPA trained on videos from the view of children. This table is from an early point, step 10,000 of 83,250:

| | Local: right | Local: wrong |
|---|---|---|
| **Global: right** | 47 | 19 |
| **Global: wrong** | 24 | 60 |

In 43 of 150 pairs, or 29%, the two ways disagree. And they disagree in both directions. In 24 pairs the model *was* surprised at the right spot, but the rest of the picture drowned it. In 19 pairs it got the point although the right spot did not surprise it. Something else did.

Do not read the 29% as a typical value. At this point the model is no better than guessing, with 44% on the whole film and 47% on the spot. At the end of the training the two ways agree in about 89% of the pairs. The accuracy stays near 50%.

Still, a right answer on the whole film does not prove that the model saw the trick. And a wrong one does not prove that it missed it. The advice is good: always ask *where* and *when* a model is surprised.

## So, does it understand physics?

Here is the balance, as fair as we can make it.

**What stands.** Guessing in embedding space does carry information about some rules, above all "things move on a path and do not jump". On the repaired films, every JEPA model is best at this rule. In the filmed scenes of InfLevel, V-JEPA 2.1 gets 80.6% on it, though V-JEPA 2 in size g gets 45.4%. In the 2025 paper, untrained networks were near chance on average. A model got this from watching alone, and that is interesting.

**What fell.** The strongest claims rested on one tall bar. It now seems that such bars measured, at least in part, how the films were glued.

**What was never there.** Solid walls, collisions and richer scenes. On IntPhys 2, every video model in the 2026 table lies between 47% and 54%. With its 506 pairs, guessing gives 50% plus or minus 4.3. Solid walls and gravity in InfLevel stay at chance too.

So here is the sentence that we would sign: *surprise in embedding space carries some information about some physical rules*. "V-JEPA understands physics" says more than anyone has shown.

Five questions help with the next claim of this kind:

1. Could a detector without the skill solve this test?
2. Is the model surprised at the right *time* and at the right *place*?
3. How do *several* untrained networks score?
4. Who chose the settings, and on which films?
5. Does the result survive on a second test, made by other means?

## Summary

- Violation of expectation shows two films and compares the surprise, which is the error of the predicted embeddings.
- In 2025 V-JEPA reached 98% on IntPhys, 66% on GRASP and 62% on InfLevel-lab.
- In 2026 a faint change of noise was found in the impossible films of IntPhys. A detector for it alone solves 99.8%.
- After the repair, V-JEPA 2.1 falls from 92.4% to 64.6%. That is above chance and far from solved. The model with the 98% was not tested again.
- In our toy world a detector without physics fell from 100% to 50% after the repair, and a tiny V-JEPA stayed at 94%. On the harder half, where the ball vanishes, it has 88%.
- Look at where and when a model is surprised. The whole film and the right spot can give different answers.

All the models on this page only watch. What changes when a model may also *act*? That is a [world model](jepa-world-models.md).

## References

- Q. Garrido et al., [Intuitive physics understanding emerges from self-supervised pretraining on natural videos](https://arxiv.org/abs/2502.11831), February 2025.
- R. Riochet et al., [IntPhys: A Framework and Benchmark for Visual Intuitive Physics Reasoning](https://arxiv.org/abs/1803.07616), 2018.
- S. Jassim et al., [GRASP](https://arxiv.org/abs/2311.09048), 2023.
- F. Bordes et al., [IntPhys 2](https://arxiv.org/abs/2506.09849), June 2025. Table 2.
- A. Villar-Corrales et al., [Predicting Sight and Sound for Audio-Visual Perception, World Modeling and Intuitive Physics](https://arxiv.org/abs/2611.37579), preprint, November 2026. Appendix H.4, Figure S5 and Table S11.
- Xu and Cai, [Probing Where Surprise Happens](https://arxiv.org/abs/2611.18979), workshop paper, November 2026. Figure 3.

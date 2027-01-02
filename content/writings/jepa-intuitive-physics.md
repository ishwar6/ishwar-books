---
title: "Does V-JEPA Understand Physics? A Claim and a Shortcut"
description: "V-JEPA scored 98% on a physics test made for infants. Then a detector without any physics scored 99.8% on such films. What is left of the claim, step by step."
date: 2027-01-02
tags: [jepa, world-models, self-supervised-learning]
series: "JEPA, From the Ground Up"
motif: timeline
accent: "#4fd1a1"
series_part: 20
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

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Two clips. In the first, a ball rolls behind a box and comes out. In the second it does not come out. The model guesses what comes next. The distance between guess and film is the surprise: 1 for the possible clip, 6 for the impossible one."><text class="sk-t sk-b" x="150" y="30" font-size="20" text-anchor="middle">what the film shows</text><text class="sk-t sk-b" x="490" y="30" font-size="20" text-anchor="middle">surprise</text><path class="sk-l0 sk-thick" d="M18.5 131 C85.4 133.8, 148.1 133.6, 338.8 131 M19.6 131.9 C131.1 134.7, 244.1 134.7, 340 131.4"/><path class="sk-f0" d="M152 56L212 56Q224 56 224 68L224 118Q224 130 212 130L152 130Q140 130 140 118L140 68Q140 56 152 56Z"/><path class="sk-l0" d="M152.9 57.9 C163.4 54.7, 177.7 55.7, 211.6 57.3 M151.8 55 C174.8 55.1, 196.2 56.7, 212.4 54.9 M212 56 C221.8 54.1, 224 58.7, 224.9 66.5 M211.8 56.4 C218.8 57.2, 222.8 60.7, 225.1 69.4 M224.3 66.1 C222.7 80.5, 224 92.4, 222 120 M224.3 68.3 C224.2 79.4, 223.4 89.1, 223 117.9 M224 118 C224.7 124, 218.6 132.1, 210.8 129.7 M225.1 116.5 C225.3 126.3, 219.7 130.1, 211.9 132 M210.6 130.4 C188.9 129.6, 164.5 131.4, 154.2 131.7 M212.6 131 C196 130.6, 177.9 130.1, 152 129.9 M152 130 C146.1 129.9, 142 123.9, 141.5 116.1 M150.3 128.4 C144.9 131.3, 139.9 126.9, 138.6 116.8 M138.6 116.5 C139.9 104.2, 140.7 88, 140.8 69.8 M140.2 117.5 C139.9 103.6, 139.2 90.1, 139.9 67.2 M140 68 C141.1 57.8, 145.6 55.1, 150.6 55.9 M141.2 68.9 C141.4 58.1, 143.1 54.4, 152 55.5 M152 56 C152 56, 152 56, 152 56 M152 56 C152 56, 152 56, 152 56"/><text class="sk-t" x="182" y="99.8" font-size="20" text-anchor="middle">box</text><circle class="sk-f1" cx="62" cy="110" r="19"/><path class="sk-l1" d="M64.7 91 C68.4 91.6, 73.6 94.1, 76.4 97.3 C79.1 100.5, 81.1 105.9, 81 110.2 C80.8 114.4, 78.1 119.7, 75.5 122.9 C72.9 126.1, 69.2 128.4, 65.3 129.2 C61.4 130, 55.5 129.7, 52.1 127.7 C48.8 125.7, 46.3 121.3, 45.3 117.3 C44.3 113.3, 44.8 107.8, 46 103.7 C47.3 99.7, 49.2 95, 53 93 C56.8 91, 65.8 91.7, 68.7 91.6 C71.7 91.5, 71.2 92, 70.9 92.4 M65.9 91.8 C69.7 92.5, 74.1 95.3, 76.5 98.3 C78.9 101.3, 80.5 105.8, 80.2 109.8 C80 113.8, 77.6 119.5, 75.1 122.5 C72.6 125.5, 68.6 126.9, 65.1 127.8 C61.7 128.7, 57.3 129.4, 54.2 127.8 C51.2 126.3, 48.6 122.3, 46.8 118.5 C45 114.7, 42.6 109, 43.3 105 C44.1 100.9, 47.4 96.4, 51.1 94.1 C54.8 91.8, 63.4 91.4, 65.7 91.1 C67.9 90.8, 65.1 92.4, 64.8 92.4"/><path class="sk-l1" d="M86.4 109.6 C95.1 112.3, 105.2 111.3, 127.9 112.1 M88.6 109.6 C96.3 109.4, 105.8 109.8, 129.1 110.6"/><path class="sk-l1" d="M130.6 109.5 C128 111.7, 126.3 113.1, 118.6 116.8 M130.3 110.4 C127.7 112, 125.1 113.5, 118.7 116.8"/><path class="sk-l1" d="M130.1 110.6 C127.1 108.6, 125.3 107.8, 119 102.8 M129.7 110.1 C127.2 108.6, 124.3 106.6, 118.9 103.3"/><circle class="sk-f3" cx="292" cy="110" r="19"/><path class="sk-l3" d="M295 92.8 C298.8 93.3, 303.9 95.9, 306.3 98.5 C308.8 101.1, 309.8 104.7, 309.7 108.4 C309.6 112.1, 308.1 117.6, 305.7 120.8 C303.2 124, 298.6 126.8, 295 127.5 C291.4 128.2, 287.5 126.7, 284.1 125 C280.7 123.3, 276 120.8, 274.4 117.2 C272.8 113.6, 273.4 107.1, 274.7 103.5 C276.1 99.9, 278.9 97.3, 282.6 95.6 C286.3 93.9, 294.4 93.5, 297 93.2 C299.6 92.9, 298.3 93.6, 298.2 93.7 M283.1 94.8 C286 92.7, 291.3 90.6, 294.8 91.4 C298.3 92.2, 301.6 96.4, 304.3 99.6 C306.9 102.8, 310.6 106.7, 310.7 110.5 C310.8 114.3, 307.5 119.8, 304.6 122.6 C301.8 125.3, 297 126.1, 293.6 126.9 C290.3 127.7, 287.4 128.7, 284.5 127.2 C281.6 125.6, 277.5 121.6, 276.2 117.5 C274.8 113.3, 275.4 106.2, 276.3 102.3 C277.2 98.4, 280.7 95.5, 281.6 94.2 C282.6 92.9, 281.5 94.3, 282.1 94.4"/><path class="sk-l0 sk-thick" d="M347.8 97.4 C358.5 96.2, 361.6 100, 382.8 97.4 M349.9 98.8 C359.2 98.9, 370.6 98.9, 385 97.5"/><path class="sk-l0" d="M384.3 97.4 C381.4 99.8, 379.4 99.8, 372.9 105.4 M384.1 98 C380.7 100.3, 376.6 102.2, 372.6 104.4"/><path class="sk-l0" d="M383.9 98.6 C382.1 96.9, 380 94.7, 373.4 91.4 M384.2 97.7 C380.2 95.7, 376.6 93.8, 372.7 90.9"/><path class="sk-l0 sk-thick" d="M18.9 294.3 C82.9 295.5, 146.9 294.6, 338.9 293 M20.7 294.4 C135.7 295.8, 251.9 296.1, 340.1 294.6"/><path class="sk-f0" d="M152 218L212 218Q224 218 224 230L224 280Q224 292 212 292L152 292Q140 292 140 280L140 230Q140 218 152 218Z"/><path class="sk-l0" d="M153.6 217.3 C164.3 216.3, 175.9 216.2, 211.7 219.2 M151.3 217.7 C176.1 217, 198.7 216.7, 212.6 218.6 M212 218 C218 219.8, 222.4 224, 224.3 231.5 M212.2 216.1 C217.9 216.3, 225.7 222.9, 224.6 228.8 M222.9 229.5 C223.3 247.5, 223 263.2, 223.3 281.8 M223.2 229.8 C223.8 246.9, 222.7 265.5, 224.8 279 M224 280 C222.7 287.4, 218.5 293.9, 212 292.9 M223.8 279.5 C223.7 289.3, 221.2 292.9, 213.6 292.2 M212.7 292.3 C199.6 292.7, 187 294.5, 154.1 289.9 M213 292.9 C199.3 292.4, 185.7 291.9, 151.2 291 M152 292 C142.7 290.1, 141.7 287, 138.5 281.7 M153 291.1 C144.2 290.5, 139.2 286.9, 137.6 280.5 M141.7 281.5 C138.3 264.7, 137.9 249.1, 140.2 228 M140.7 279.2 C139.3 262, 139.9 241, 140 229.1 M140 230 C140.9 221, 142.6 219.8, 150.6 219.4 M141.1 228.2 C139.9 223.5, 146.4 217.6, 151.3 219.9 M152 218 C152 218, 152 218, 152 218 M152 218 C152 218, 152 218, 152 218"/><text class="sk-t" x="182" y="261.8" font-size="20" text-anchor="middle">box</text><circle class="sk-f1" cx="62" cy="272" r="19"/><path class="sk-l1" d="M54.7 254.3 C57.8 252.5, 63.2 252, 66.7 253 C70.1 254, 73.1 256.9, 75.4 260.2 C77.6 263.5, 80.4 268.6, 80.1 272.8 C79.9 277, 76.8 282.6, 74 285.6 C71.2 288.6, 67 290.1, 63.5 290.7 C59.9 291.3, 55.9 291.3, 52.8 289.1 C49.8 287, 46.5 281.9, 45.1 277.8 C43.8 273.8, 42.6 268.9, 44.7 264.7 C46.7 260.6, 54.9 254.8, 57.5 252.9 C60.2 250.9, 60.7 252.4, 60.5 252.9 M54.4 255.8 C57.6 254.2, 62.2 254, 66.1 254.8 C70 255.5, 75.4 257.1, 77.7 260.4 C80 263.7, 80.5 270.2, 80 274.6 C79.4 279, 77 283.7, 74.2 286.8 C71.5 289.8, 67 292.6, 63.5 292.8 C60 292.9, 56.1 290.4, 53 287.7 C49.8 285, 45.8 280.6, 44.6 276.6 C43.4 272.6, 44.6 267.7, 46 263.8 C47.4 260, 51.3 255, 52.8 253.6 C54.3 252.3, 54.6 255.1, 54.9 255.6"/><path class="sk-l1" d="M87.1 273.4 C96 273.9, 103.5 271.9, 127.9 274 M88 272.3 C97.3 271.4, 107.9 272.1, 129.3 272.1"/><path class="sk-l1" d="M129.2 272.1 C128.3 273.5, 125.7 274.6, 118.6 278.8 M130.1 271.8 C126.9 273.2, 124.4 274.9, 118.8 278.6"/><path class="sk-l1" d="M130.3 271.7 C127.3 270.5, 126.2 269.2, 119.1 264.8 M130.3 272.3 C127.3 270.6, 124.3 268.6, 119 265.1"/><text class="sk-t sk-cbad sk-b" x="292" y="282" font-size="34" text-anchor="middle">?</text><path class="sk-l0 sk-thick" d="M349.7 258 C357.5 258.3, 362.6 259.9, 385.9 261.1 M349 260.1 C360 260.8, 369.8 259.6, 384.7 259.2"/><path class="sk-l0" d="M383.4 260.4 C381.1 262.1, 379.7 262.9, 372.5 266.5 M383.8 259.7 C380.3 262.2, 376.7 264.5, 372.5 266.3"/><path class="sk-l0" d="M384.6 260 C381.8 259, 380.4 257.5, 372.9 254 M383.9 260.2 C380.7 258, 376.6 255.6, 372.7 253.6"/><path class="sk-f3" d="M404 66L576 66Q588 66 588 78L588 128Q588 140 576 140L404 140Q392 140 392 128L392 78Q392 66 404 66Z"/><path class="sk-l3" d="M404.3 65 C440.3 65.7, 472.2 66.5, 577.5 66.2 M404.1 65.9 C465.6 65.7, 525.3 64.8, 575.9 66.6 M576 66 C586 68.1, 588.6 68.4, 587 80.2 M578.2 66.6 C583.2 68, 585.9 69.1, 587.2 75.7 M589.4 77.8 C587.5 95.8, 588.5 113.4, 587.5 129.6 M588.5 77 C587.5 97.4, 587.9 115.7, 588.9 128 M588 128 C589.6 135.7, 583.3 141.8, 577 138.4 M586.7 128.2 C586.4 135.1, 582.3 138.5, 574.9 139.7 M577.5 138.5 C538.4 140.7, 501.6 140, 406.1 141.8 M576.5 140.8 C524.7 138.5, 473.5 139.7, 404.3 140 M404 140 C394.7 140.2, 393.5 135.1, 389.9 130 M405.5 139.6 C394.6 142.3, 393.6 138.3, 390.8 129.8 M390.1 125.8 C393.1 116.7, 393.4 109.3, 390.8 80 M391.9 127.9 C392.9 114.5, 392.9 102.2, 393 77.5 M392 78 C391.8 69.1, 393.9 64.7, 403.5 65 M392.2 79.3 C390.8 72.1, 395 66.6, 405.8 64.9 M404 66 C404 66, 404 66, 404 66 M404 66 C404 66, 404 66, 404 66"/><text class="sk-t" x="490" y="97" font-size="20" text-anchor="middle">0 + 1 + 0</text><text class="sk-t sk-b" x="490" y="122.6" font-size="20" text-anchor="middle">= 1</text><path class="sk-fbad" d="M404 228L576 228Q588 228 588 240L588 290Q588 302 576 302L404 302Q392 302 392 290L392 240Q392 228 404 228Z"/><path class="sk-lbad" d="M403.1 225.8 C437.7 228.5, 473.8 230.6, 574.4 226.5 M404.5 227.1 C468.6 228.7, 533.9 229.4, 576.4 228.4 M576 228 C584.3 229.6, 588.8 233.8, 587.4 239 M577.3 228.4 C584.7 226.7, 589.3 232.1, 587.6 242 M589.7 240.4 C589.9 257.4, 587.2 268.7, 585.9 291.6 M587.3 239.2 C587.5 256.9, 588 272.7, 587.6 289 M588 290 C587.2 296.1, 582.9 301.5, 577.2 302.3 M586.6 288.1 C588.8 298.7, 584.5 299.5, 577.1 301 M576 301.4 C533.6 304.3, 494.2 302.7, 406.1 299.9 M575.9 302.7 C518.9 301.5, 461.1 301.8, 403.4 302.2 M404 302 C395.2 300.3, 393.5 299.9, 393.1 291.5 M402.2 301.7 C395 303.5, 389.5 300.1, 392.2 289.5 M393.4 289 C390.9 273.2, 392.4 252.6, 391.2 238.1 M392.6 290.5 C391.4 271.4, 392.3 253.1, 392.6 240.4 M392 240 C392.2 231.6, 395 227.4, 405.2 228.9 M392.6 240.6 C390.6 232.9, 398.4 226.2, 404.2 229.6 M404 228 C404 228, 404 228, 404 228 M404 228 C404 228, 404 228, 404 228"/><text class="sk-t" x="490" y="259" font-size="20" text-anchor="middle">1 + 2 + 3</text><text class="sk-t sk-b" x="490" y="284.6" font-size="20" text-anchor="middle">= 6</text><text class="sk-t sk-c2 sk-b" x="300" y="352" font-size="20" text-anchor="middle">the guess is (1, 2, 0) in both cases</text><text class="sk-t" x="300" y="384" font-size="20" text-anchor="middle">point for the model if the second number is larger</text></svg><figcaption>The same start, two different ends. The prediction is the same, and the distance to the film is the surprise.</figcaption></figure>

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

<figure class="fig sketch"><svg viewBox="0 0 600 340" role="img" aria-label="A time line of a spliced clip. The screen stands up and the object is hidden. At 3.1 seconds the film is changed and the noise of the wall switches. At about 6 seconds the screen falls and the missing object can be seen. The detector fires at the switch, long before the physics is visible."><path class="sk-l0 sk-thick" d="M39.1 149.4 C148 151.7, 254.5 151.6, 575.3 149.4 M39.8 149.9 C226.9 152.6, 414.9 152.6, 576 149.7"/><path class="sk-f1" d="M52 70L274 70Q286 70 286 82L286 120Q286 132 274 132L52 132Q40 132 40 120L40 82Q40 70 52 70Z"/><path class="sk-l1" d="M52.8 71.6 C95.9 67.8, 142.3 68.6, 273.7 71.1 M51.8 69.2 C134.8 68.4, 216.3 69.8, 274.3 69.1 M274 70 C283.8 68.1, 286 72.7, 286.9 80.5 M273.8 70.4 C280.8 71.2, 284.8 74.7, 287.1 83.4 M286.3 80.1 C284.6 91.6, 285.9 100.7, 284 122 M286.3 82.3 C286.1 90.8, 285.4 97.8, 285 119.9 M286 120 C286.7 126, 280.6 134.1, 272.8 131.7 M287.1 118.5 C287.3 128.3, 281.7 132.1, 273.9 134 M272.8 132.3 C187.9 131.1, 100.7 132.7, 53.9 133.5 M274.5 132.9 C213.1 132.1, 150.3 131.7, 52 131.9 M52 132 C46.1 131.9, 42 125.9, 41.5 118.1 M50.3 130.4 C44.9 133.3, 39.9 128.9, 38.6 118.8 M38.6 118.5 C40 109.7, 40.8 97.1, 40.8 83.8 M40.2 119.5 C39.9 109, 39.2 98.9, 39.9 81.2 M40 82 C41.1 71.8, 45.6 69.1, 50.6 69.9 M41.2 82.9 C41.4 72.1, 43.1 68.4, 52 69.5 M52 70 C52 70, 52 70, 52 70 M52 70 C52 70, 52 70, 52 70"/><text class="sk-t" x="163" y="107.8" font-size="20" text-anchor="middle">first film</text><path class="sk-f2" d="M302 70L564 70Q576 70 576 82L576 120Q576 132 564 132L302 132Q290 132 290 120L290 82Q290 70 302 70Z"/><path class="sk-l2" d="M301.8 70.6 C355.4 69.1, 405.9 70.9, 564.8 69.6 M302.1 70.3 C404.7 69.7, 508.2 70.5, 564.7 70.7 M564 70 C572.1 72, 576.3 76.1, 577.3 81.7 M563 70.1 C572.2 67.9, 578.1 75.7, 577.6 82.7 M576.6 80.7 C576.9 95.2, 574.6 110.9, 576.8 122 M575 82.5 C576.3 96.5, 575.7 111.3, 575.9 118.9 M576 120 C574.3 128.8, 570.2 131.8, 562.9 133.6 M577 120.8 C574.6 129.9, 573.9 131.2, 566.1 133.3 M565.2 133 C507.9 133.4, 452.7 134.2, 303.7 130.3 M564 132.8 C483.1 131.2, 401.4 131.8, 301.2 132 M302 132 C292.3 130, 292 128.6, 290.4 122 M301.4 130.4 C295.4 132.5, 290.8 128.7, 290.1 121.5 M291.9 119.7 C287.9 109.3, 289.9 101.8, 291.2 79.9 M290.9 120.2 C290.5 105.1, 290.8 90.4, 289.5 82.1 M290 82 C291.5 72.4, 292.2 69.8, 302.4 71.8 M291.7 82.2 C291.2 76, 296.5 71.1, 300.4 72.2 M302 70 C302 70, 302 70, 302 70 M302 70 C302 70, 302 70, 302 70"/><text class="sk-t" x="433" y="107.8" font-size="20" text-anchor="middle">second film</text><path class="sk-lbad sk-thick" d="M286.4 43.6 C288.3 79.8, 290 112.8, 285.9 216.1 M288.6 43.6 C288.9 79.3, 289.5 116, 287.1 214.6"/><text class="sk-t sk-cbad sk-b" x="288" y="34" font-size="20" text-anchor="middle">the cut</text><text class="sk-t sk-cbad sk-b" x="288" y="240" font-size="20" text-anchor="middle">noise changes</text><text class="sk-t sk-cbad" x="288" y="268" font-size="20" text-anchor="middle">the detector knows</text><path class="sk-l3 sk-thick" d="M521.6 148.5 C521.3 163.7, 522.8 176.7, 519.2 214.3 M521 151 C520.5 166.1, 520.6 180.8, 519.6 214.3"/><text class="sk-t sk-c3 sk-b" x="510" y="240" font-size="20" text-anchor="middle">screen falls</text><text class="sk-t sk-c3" x="510" y="268" font-size="20" text-anchor="middle">physics shows</text><text class="sk-t" x="40" y="180" font-size="20" text-anchor="start">0 s</text><text class="sk-t sk-b" x="300" y="320" font-size="20" text-anchor="middle">the clue comes about three seconds too early</text></svg><figcaption>The film is changed behind the screen. The noise betrays it at once, the physics only later.</figcaption></figure>

The authors wrote a detector for this one thing. It "has no notion of objects, motion or physics". It solved all but 12 of 6,480 pairs, which is 99.8%. In those 12, the two films are the same as far as any model reads. So on these pairs nobody can do better.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g5_splice"></div><figcaption>A ball, a box and a wall with faint noise. The red bar in front shows how much the wall changes from frame to frame. In the repaired film the bar is gone, and only the missing ball is left.</figcaption></figure>

### After the repair

The repair is simple. Where two films differ by no more than 3 grey levels, copy the pixels of the possible film over. Then the noise does not change at the cut. They call the result IntPhys v1.1, and they tested the models again:

<figure class="fig"><svg viewBox="0 0 700 348" role="img" aria-label="Accuracy on pairs of IntPhys before and after the repair, drawn from 50 percent, which is chance. V-JEPA 2 L: 70.3 and 58.4. V-JEPA 2 H: 87.3 and 69.4. V-JEPA 2 g: 64.3 and 64.7. V-JEPA 2.1 G: 92.4 and 64.6. JEP-AV L: 98.4 and 69.3. AVJ-WM: 99.4 and 70.8."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="s2" x="190" y="12" width="11" height="11" rx="2"/><text class="t-note" x="207.0" y="22.0" text-anchor="start">first release of IntPhys</text><rect class="s3" x="440" y="12" width="11" height="11" rx="2"/><text class="t-note" x="457.0" y="22.0" text-anchor="start">repaired release, v1.1</text><text class="t-note" x="178.0" y="65.0" text-anchor="end">V-JEPA 2, L</text><g class="mark"><title>V-JEPA 2, L, first release of IntPhys: 70.3%</title><path class="s2" d="M190,42H364.64Q368.64,42 368.64,46V53Q368.64,57 364.64,57H190Z"/></g><text class="t-val" x="376.6" y="54.0" text-anchor="start">70.3%</text><g class="mark"><title>V-JEPA 2, L, repaired release, v1.1: 58.4%</title><path class="s3" d="M190,60H259.91999999999996Q263.91999999999996,60 263.91999999999996,64V71Q263.91999999999996,75 259.91999999999996,75H190Z"/></g><text class="t-val" x="271.9" y="72.0" text-anchor="start">58.4%</text><text class="t-note" x="178.0" y="115.0" text-anchor="end">V-JEPA 2, H</text><g class="mark"><title>V-JEPA 2, H, first release of IntPhys: 87.3%</title><path class="s2" d="M190,92H514.24Q518.24,92 518.24,96V103Q518.24,107 514.24,107H190Z"/></g><text class="t-val" x="526.2" y="104.0" text-anchor="start">87.3%</text><g class="mark"><title>V-JEPA 2, H, repaired release, v1.1: 69.4%</title><path class="s3" d="M190,110H356.72Q360.72,110 360.72,114V121Q360.72,125 356.72,125H190Z"/></g><text class="t-val" x="368.7" y="122.0" text-anchor="start">69.4%</text><text class="t-note" x="178.0" y="165.0" text-anchor="end">V-JEPA 2, g</text><g class="mark"><title>V-JEPA 2, g, first release of IntPhys: 64.3%</title><path class="s2" d="M190,142H311.84Q315.84,142 315.84,146V153Q315.84,157 311.84,157H190Z"/></g><text class="t-val" x="323.8" y="154.0" text-anchor="start">64.3%</text><g class="mark"><title>V-JEPA 2, g, repaired release, v1.1: 64.7%</title><path class="s3" d="M190,160H315.36Q319.36,160 319.36,164V171Q319.36,175 315.36,175H190Z"/></g><text class="t-val" x="327.4" y="172.0" text-anchor="start">64.7%</text><text class="t-note" x="178.0" y="215.0" text-anchor="end">V-JEPA 2.1, G</text><g class="mark"><title>V-JEPA 2.1, G, first release of IntPhys: 92.4%</title><path class="s2" d="M190,192H559.1200000000001Q563.1200000000001,192 563.1200000000001,196V203Q563.1200000000001,207 559.1200000000001,207H190Z"/></g><text class="t-val" x="571.1" y="204.0" text-anchor="start">92.4%</text><g class="mark"><title>V-JEPA 2.1, G, repaired release, v1.1: 64.6%</title><path class="s3" d="M190,210H314.4799999999999Q318.4799999999999,210 318.4799999999999,214V221Q318.4799999999999,225 314.4799999999999,225H190Z"/></g><text class="t-val" x="326.5" y="222.0" text-anchor="start">64.6%</text><text class="t-note" x="178.0" y="265.0" text-anchor="end">JEP-AV, L</text><g class="mark"><title>JEP-AV, L, first release of IntPhys: 98.4%</title><path class="s2" d="M190,242H611.9200000000001Q615.9200000000001,242 615.9200000000001,246V253Q615.9200000000001,257 611.9200000000001,257H190Z"/></g><text class="t-val" x="623.9" y="254.0" text-anchor="start">98.4%</text><g class="mark"><title>JEP-AV, L, repaired release, v1.1: 69.3%</title><path class="s3" d="M190,260H355.84Q359.84,260 359.84,264V271Q359.84,275 355.84,275H190Z"/></g><text class="t-val" x="367.8" y="272.0" text-anchor="start">69.3%</text><text class="t-note" x="178.0" y="315.0" text-anchor="end">AVJ-WM</text><g class="mark"><title>AVJ-WM, first release of IntPhys: 99.4%</title><path class="s2" d="M190,292H620.72Q624.72,292 624.72,296V303Q624.72,307 620.72,307H190Z"/></g><text class="t-val" x="632.7" y="304.0" text-anchor="start">99.4%</text><g class="mark"><title>AVJ-WM, repaired release, v1.1: 70.8%</title><path class="s3" d="M190,310H369.03999999999996Q373.03999999999996,310 373.03999999999996,314V321Q373.03999999999996,325 369.03999999999996,325H190Z"/></g><text class="t-val" x="381.0" y="322.0" text-anchor="start">70.8%</text><line class="axis" x1="190" y1="36" x2="190" y2="336"/></svg><figcaption>Right answers on pairs, before and after the repair. The bars start at 50%, which is chance. Numbers of the JEP-AV paper, Table S11.</figcaption></figure>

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

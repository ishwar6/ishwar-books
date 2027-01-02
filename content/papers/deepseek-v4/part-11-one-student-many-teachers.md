---
title: "One Student, Many Teachers"
description: "How DeepSeek-V4 joins more than ten specialists in one model: on-policy distillation, equation 29 by hand, and a test that shows how noisy a single word is."
part: 11
covers: "§5.1.2 with equation 29, §5.2.2"
date: 2027-01-01
tags: [deepseek, distillation, kl-divergence, post-training, llm]
---

A pupil has a maths teacher, a coding teacher and a writing teacher. The pupil does not become three people. They write their own homework, and each teacher corrects the pages of their own subject.

That is how V4 gets its last shape. First, DeepSeek makes specialists: one is strong in maths, one in code, and so on. But you do not want to choose between more than ten models. You want one.

<figure class="fig sketch"><svg viewBox="0 0 600 290" role="img" aria-label="One student in the middle writes its own homework. A maths teacher, a coding teacher and a writing teacher each correct the pages of their own subject."><path class="sk-f1" d="M32 100L198 100Q210 100 210 112L210 162Q210 174 198 174L32 174Q20 174 20 162L20 112Q20 100 32 100Z"/><path class="sk-l1" d="M29.8 98.6 C67.1 101.4, 98.5 101.2, 196.3 98.6 M31.4 99.8 C89 101.8, 148.7 101.8, 197.9 99.2 M198 100 C205.1 98.6, 209.7 103.7, 210.5 113.7 M198.7 100.6 C208.4 99.5, 210.5 103.7, 210.7 114.2 M210 113.9 C210.7 129.3, 211.3 143.1, 209.6 164 M209.3 112.1 C208.9 125.9, 210.2 138.1, 210.4 162.9 M210 162 C208.6 169.7, 205.1 173.9, 196.7 176.2 M211.3 162.6 C208.9 168.7, 203.5 175, 195.7 171.7 M198.2 173.5 C138.4 176.1, 75.2 174.3, 34.2 175.3 M197 175 C158.2 173.3, 117.2 173.7, 33 173.8 M32 174 C25.6 175.8, 22 169.5, 18.3 160.6 M33.5 172.3 C24.5 176.1, 19 171.1, 22.3 163.2 M19.6 163.7 C22.1 143.7, 21.7 130.7, 20.4 113.3 M19.5 160.9 C19.2 142.7, 19.7 125.3, 20.3 112.6 M20 112 C20.7 105.7, 24.5 98.4, 33.3 98 M20.8 113.6 C21.5 103.3, 24.8 100.8, 33.6 101.7 M32 100 C32 100, 32 100, 32 100 M32 100 C32 100, 32 100, 32 100"/><text class="sk-t" x="115" y="130.7" font-size="21" text-anchor="middle">one student,</text><text class="sk-t" x="115" y="157.6" font-size="21" text-anchor="middle">own homework</text><path class="sk-f2" d="M392 20L568 20Q580 20 580 32L580 60Q580 72 568 72L392 72Q380 72 380 60L380 32Q380 20 392 20Z"/><path class="sk-l2" d="M392.9 21.9 C426.6 17.8, 464.1 18.7, 567.6 21.3 M391.8 19 C457.8 18.4, 522.2 20, 568.4 18.9 M568 20 C577.8 18.1, 580 22.7, 580.9 30.5 M567.8 20.4 C574.8 21.2, 578.8 24.7, 581.1 33.4 M580.3 30.1 C578.5 39.2, 579.8 45.9, 578 62 M580.3 32.3 C580.1 38.6, 579.4 43.4, 579 59.9 M580 60 C580.7 66, 574.6 74.1, 566.8 71.7 M581.1 58.5 C581.3 68.3, 575.7 72.1, 567.9 74 M566.6 72.4 C499.8 71.2, 430.4 73, 394.2 73.7 M568.6 73 C519.9 72.3, 469.6 71.8, 392 71.9 M392 72 C386.1 71.9, 382 65.9, 381.5 58.1 M390.3 70.4 C384.9 73.3, 379.9 68.9, 378.6 58.8 M378.6 58.5 C380 52.6, 380.8 42.9, 380.8 33.8 M380.2 59.5 C380 51.8, 379.3 44.5, 379.9 31.2 M380 32 C381.1 21.8, 385.6 19.1, 390.6 19.9 M381.2 32.9 C381.4 22.1, 383.1 18.4, 392 19.5 M392 20 C392 20, 392 20, 392 20 M392 20 C392 20, 392 20, 392 20"/><text class="sk-t" x="480" y="53.1" font-size="21" text-anchor="middle">maths teacher</text><path class="sk-l2" d="M375.7 46.7 C345.7 58.7, 311.4 75.7, 216.9 119.5 M376.2 46.4 C313.2 74, 251.3 104, 216.9 120.9"/><path class="sk-l2" d="M215.4 119.9 C216.9 118.5, 219 116, 222.5 110 M216.2 119.9 C217.3 117.4, 219 115.2, 223 109.4"/><path class="sk-l2" d="M216.6 119.5 C218.8 120.6, 221.9 120.9, 228.6 121.5 M216.3 120.4 C219.4 120.6, 222.4 120.9, 228.8 121.5"/><path class="sk-f3" d="M392 110L568 110Q580 110 580 122L580 150Q580 162 568 162L392 162Q380 162 380 150L380 122Q380 110 392 110Z"/><path class="sk-l3" d="M392.3 111.7 C425.2 111.3, 461.6 112.7, 568.5 108.6 M391.1 110.2 C437.4 110.4, 482.2 109.5, 568 110 M568 110 C575.4 110.5, 581.1 113.1, 578 120.8 M568.8 109.4 C575.5 108, 582 113.8, 577.9 120.3 M581.5 122.4 C578.3 131.7, 578.1 143.9, 580.3 151.9 M579.8 123 C580.5 128.5, 580.5 135.1, 580.2 150.4 M580 150 C579.9 158.4, 577.2 164, 567.3 160.4 M580.6 148.9 C580.6 159.7, 574.3 163.4, 566.5 161.3 M569.2 161.5 C519.6 163, 470.4 161.3, 394.2 161.3 M568.3 162.9 C529.4 161.9, 491.4 162.3, 392.6 162.4 M392 162 C383.9 162.9, 381.9 158.1, 381.2 150.4 M390.5 160.6 C381.6 160.1, 378.6 158.1, 379.2 149.5 M378.9 148.8 C381.3 138.4, 378.1 128.9, 377.9 121.4 M380.9 149.9 C379.2 142.1, 380.4 131.8, 380.4 122.5 M380 122 C378.4 114.1, 385.3 111.9, 393.3 108.7 M378.6 120 C380.8 112.4, 386.5 108.9, 390.7 110.4 M392 110 C392 110, 392 110, 392 110 M392 110 C392 110, 392 110, 392 110"/><text class="sk-t" x="480" y="143.1" font-size="21" text-anchor="middle">coding teacher</text><path class="sk-l3" d="M375.1 136.6 C343.8 136.2, 312.8 138.6, 217.9 136.2 M375.5 135.4 C331.3 135.5, 286.2 133.7, 216.5 134.8"/><path class="sk-l3" d="M215.2 134.8 C218.9 133, 219.8 133.1, 226.7 128.2 M216 135.3 C219 133.2, 222.8 131.3, 227.5 128.2"/><path class="sk-l3" d="M216.3 134.4 C217.9 137, 220.3 137, 227.1 142.5 M216.1 135 C219.8 137.2, 222.9 139.2, 226.8 141.5"/><path class="sk-f4" d="M392 200L568 200Q580 200 580 212L580 240Q580 252 568 252L392 252Q380 252 380 240L380 212Q380 200 392 200Z"/><path class="sk-l4" d="M391.7 201.6 C428.2 200.1, 463.6 197.6, 569.4 200.3 M392.7 199.2 C452.2 200.2, 512.7 201.2, 567.7 198.9 M568 200 C577.4 198.4, 577.8 203.5, 579.6 211.1 M569.9 198.5 C576.1 199.9, 580.1 202.9, 579.7 212.3 M578.3 210.3 C578.8 218.7, 581.5 226.4, 578.2 241.8 M579.4 211.5 C578.8 218.4, 579.5 224.6, 579.1 240.9 M580 240 C579.1 246.3, 575.4 253.9, 567.8 253.5 M580.1 239.3 C580 246.1, 577.9 249.7, 570.3 253.5 M567.4 250.6 C499.8 254.9, 435.7 254.1, 394.1 253.3 M568.1 252.9 C506 253.8, 442.8 252.8, 390.9 253 M392 252 C386.1 254, 381.8 245.9, 380.9 238.4 M390.7 250.9 C383.3 252.1, 382.3 247.3, 379.8 240.2 M379.3 239.2 C378.3 228.7, 379.8 219.3, 379.4 213.4 M379.3 240.2 C379.2 230.2, 380 219, 380.9 211.6 M380 212 C380 201.9, 384.9 200.4, 391.5 201.9 M380.3 211.6 C380.2 202.8, 384.8 199.4, 394.5 201.4 M392 200 C392 200, 392 200, 392 200 M392 200 C392 200, 392 200, 392 200"/><text class="sk-t" x="480" y="233.1" font-size="21" text-anchor="middle">writing teacher</text><path class="sk-l4" d="M374.4 226.4 C342.5 209.4, 310.4 192.9, 214.4 148.5 M377.1 226.5 C317.2 196.8, 259.1 169.6, 216.1 150.9"/><path class="sk-l4" d="M216.6 149.7 C218.7 149.3, 221.1 149, 228.8 149.1 M215.7 149.9 C221.3 149.3, 226.2 148.7, 229.2 148.9"/><path class="sk-l4" d="M216.1 149.3 C218.2 151.4, 219.4 154, 223.5 160.6 M215.9 149.6 C217.6 152, 218.8 154.7, 223.6 161"/><text class="sk-t" x="115" y="210" font-size="20" text-anchor="middle">each page goes to</text><text class="sk-t" x="115" y="236" font-size="20" text-anchor="middle">the right teacher</text></svg><figcaption>The student writes, and the right teacher corrects.</figcaption></figure>

## The idea {§5.1.2}

> [!DEFINITION] Distillation
> A model learns to behave like another model. The one that shows is the **teacher**, the one that learns is the **student**.

> [!PAPER] · §5.1.2 · page 32
> [![On-policy distillation and equation 29](/img/papers/deepseek-v4/p11-idea.png)](/img/papers/deepseek-v4/p11-idea.png)
>
> **What it says:** V4 uses "multi-teacher On-Policy Distillation" for "merging expert capabilities into the final model". The student learns "on its own generated trajectories".
>
> **What it means:**
>
> "On-policy" means: the text comes from the student itself, not from the teacher. So the teacher corrects the mistakes that this student really makes. V3.2 had a stage of mixed reinforcement learning in this place. V4 replaced it completely.

> [!PAPER] · §5.1.2 · page 33
> [![Each task has its own teacher](/img/papers/deepseek-v4/p11-context.png)](/img/papers/deepseek-v4/p11-context.png)
>
> **What it says:** the student "selectively learns from the specialized expert relevant to the current task context". There are "more than ten teacher models".
>
> **What it means:**
>
> A maths question goes to the maths teacher, and a program to the coding teacher. Older ways average the weights of several models, or run one stage of reinforcement learning over mixed subjects. The paper says that both often lose quality. It shows no comparison.

## How far is the student from the teacher? {§Eq 29}

$$
\mathcal{L}_{\text{OPD}}(\theta) = \sum_{i=1}^{N} w_i \cdot D_{\text{KL}}\left(\pi_\theta \,\|\, \pi_{E_i}\right)
$$

| Symbol | Meaning |
|---|---|
| $$\theta$$ | the weights of the student, which training changes |
| $$\mathcal{L}_{\text{OPD}}$$ | the loss: the number that training makes smaller |
| $$\pi_\theta$$ | the student: how likely it finds each next word |
| $$\pi_{E_i}$$ | teacher number $$i$$ |
| $$N$$ | the number of teachers |
| $$w_i$$ | how important this teacher is |
| $$D_{\text{KL}}$$ | the gap between two lists of chances |

Start with the sum. Each teacher counts only for the tasks of its own subject. Say there are two teachers. The gap to the maths teacher is 0.10 and the gap to the coding teacher is 0.20. With the weights 0.6 and 0.4, all of them invented, the loss is

$$
0.6 \times 0.10 + 0.4 \times 0.20 = 0.14
$$

Now the gap itself, called the **KL divergence**. For one place in the text it is:

$$
D_{\text{KL}}(\pi_\theta \| \pi_E) = \sum_{v} \pi_\theta(v) \, \log \frac{\pi_\theta(v)}{\pi_E(v)}
$$

Read it slowly. For each word $$v$$, divide the two chances and take the natural logarithm. It is above zero if the student likes the word more than the teacher does. Then take the average, with the student's own chances as weights.

We say "word" to keep it short. The model really works with tokens, which can also be parts of words or signs.

**By hand.** Let there be only three words:

<figure class="fig"><svg viewBox="0 0 720 240" role="img" aria-label="Student: cat 0.5, dog 0.3, bird 0.2. Teacher: cat 0.7, dog 0.2, bird 0.1."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">How likely is the next word?</text><text class="t-strong" x="20.0" y="76.0" text-anchor="start">cat</text><path class="s1" d="M90,50H396.0Q400.0,50 400.0,54V67Q400.0,71 396.0,71H90Z"/><text class="t-note" x="410.0" y="65.0" text-anchor="start">student 0.5</text><path class="s2" d="M90,75H520.0Q524.0,75 524.0,79V92Q524.0,96 520.0,96H90Z"/><text class="t-note" x="534.0" y="90.0" text-anchor="start">teacher 0.7</text><text class="t-strong" x="20.0" y="138.0" text-anchor="start">dog</text><path class="s1" d="M90,112H272.0Q276.0,112 276.0,116V129Q276.0,133 272.0,133H90Z"/><text class="t-note" x="286.0" y="127.0" text-anchor="start">student 0.3</text><path class="s2" d="M90,137H210.0Q214.0,137 214.0,141V154Q214.0,158 210.0,158H90Z"/><text class="t-note" x="224.0" y="152.0" text-anchor="start">teacher 0.2</text><text class="t-strong" x="20.0" y="200.0" text-anchor="start">bird</text><path class="s1" d="M90,174H210.0Q214.0,174 214.0,178V191Q214.0,195 210.0,195H90Z"/><text class="t-note" x="224.0" y="189.0" text-anchor="start">student 0.2</text><path class="s2" d="M90,199H148.0Q152.0,199 152.0,203V216Q152.0,220 148.0,220H90Z"/><text class="t-note" x="162.0" y="214.0" text-anchor="start">teacher 0.1</text></svg><figcaption>The student is less sure of "cat" than the teacher.</figcaption></figure>

| Word | Student | Teacher | Logarithm | Student × logarithm |
|---|---|---|---|---|
| cat | 0.5 | 0.7 | −0.336 | −0.168 |
| dog | 0.3 | 0.2 | 0.405 | 0.122 |
| bird | 0.2 | 0.1 | 0.693 | 0.139 |

Add the last column with all its decimals: $$-0.16824 + 0.12164 + 0.13863 = 0.09203$$. So the gap is 0.092. (The rounded numbers in the table would give 0.093.)

If both lists were equal, the logarithm would be 0 for every word with a chance above 0. A word with no chance at all adds nothing. So the gap would be 0, and it can never be below zero.

**Why this direction?** You could also swap student and teacher, in the fraction and in the weights. That is called forward KL, and here it gives 0.085. The order in the paper is called reverse KL.

Reverse KL punishes the student hard if it gives a good chance to a word that the teacher finds very unlikely. A word to which the student gives no chance adds nothing by itself. But that chance then sits on other words, and the gap can still be large. This direction also fits the plan: the average uses the student's chances, and the student writes the text.

## One word, or the whole list? {§5.1.2}

The student has written "bird". A cheap method compares the two chances of this word only: $$\log(0.2 / 0.1) = 0.693$$. It takes this number as the gap. But the true gap is 0.092. And if the student writes "cat", the same method says −0.336, although a gap is never below zero.

<figure class="fig sketch"><svg viewBox="0 0 600 290" role="img" aria-label="Two ways to correct. One teacher marks only the word that was written. The other writes a score next to every possible word."><text class="sk-t sk-cbad sk-b" x="150" y="34" font-size="22" text-anchor="middle">one word</text><text class="sk-t sk-c3 sk-b" x="450" y="34" font-size="22" text-anchor="middle">the whole list</text><path class="sk-fbad" d="M72 110L228 110Q240 110 240 122L240 150Q240 162 228 162L72 162Q60 162 60 150L60 122Q60 110 72 110Z"/><path class="sk-lbad" d="M69.8 108.6 C105.1 111.4, 134.5 111.1, 226.3 108.6 M71.4 109.8 C125.5 111.7, 181.7 111.7, 227.9 109.2 M228 110 C235.1 108.6, 239.7 113.7, 240.5 123.7 M228.7 110.6 C238.4 109.5, 240.5 113.7, 240.7 124.2 M240 123.9 C240.6 132.5, 241.2 139.5, 239.6 152 M239.3 122.1 C239.1 130, 240.4 136.3, 240.4 150.9 M240 150 C238.6 157.7, 235.1 161.9, 226.7 164.2 M241.3 150.6 C238.9 156.7, 233.5 163, 225.7 159.7 M228.2 161.5 C172.1 164, 112.5 162.3, 74.2 163.3 M227 163 C190.6 161.3, 152 161.7, 73 161.8 M72 162 C65.6 163.8, 62 157.5, 58.3 148.6 M73.5 160.3 C64.5 164.1, 59 159.1, 62.3 151.2 M59.6 151.7 C62.1 139, 61.7 133.3, 60.4 123.3 M59.5 148.9 C59.4 138.9, 59.9 129.5, 60.3 122.6 M60 122 C60.7 115.7, 64.5 108.4, 73.3 108 M60.8 123.6 C61.5 113.3, 64.8 110.8, 73.6 111.7 M72 110 C72 110, 72 110, 72 110 M72 110 C72 110, 72 110, 72 110"/><text class="sk-t" x="150" y="142.8" font-size="20" text-anchor="middle">"cat": too rare</text><text class="sk-t sk-cbad" x="150" y="200" font-size="20" text-anchor="middle">and the others?</text><path class="sk-f3" d="M357 60L543 60Q555 60 555 72L555 96Q555 108 543 108L357 108Q345 108 345 96L345 72Q345 60 357 60Z"/><path class="sk-l3" d="M357.9 61.9 C393.6 57.7, 433.1 58.6, 542.6 61.3 M356.8 59 C426.5 58.3, 494.6 59.9, 543.4 58.9 M543 60 C552.8 58.1, 555 62.7, 555.9 70.5 M542.8 60.4 C549.8 61.2, 553.8 64.7, 556.1 73.4 M555.3 70.1 C553.5 78.3, 554.8 84, 553 98 M555.3 72.3 C555.1 77.7, 554.4 81.6, 554 95.9 M555 96 C555.7 102, 549.6 110.1, 541.8 107.7 M556.1 94.5 C556.3 104.3, 550.7 108.1, 542.9 110 M541.6 108.4 C470.9 107.1, 397.6 108.9, 359.2 109.7 M543.6 109 C492.2 108.3, 439.1 107.8, 357 107.9 M357 108 C351.1 107.9, 347 101.9, 346.5 94.1 M355.3 106.4 C349.9 109.3, 344.9 104.9, 343.6 94.8 M343.6 94.5 C345.1 89.8, 345.9 81.3, 345.8 73.8 M345.2 95.5 C345 88.9, 344.3 82.7, 344.9 71.2 M345 72 C346.1 61.8, 350.6 59.1, 355.6 59.9 M346.2 72.9 C346.4 62.1, 348.1 58.4, 357 59.5 M357 60 C357 60, 357 60, 357 60 M357 60 C357 60, 357 60, 357 60"/><text class="sk-t" x="450" y="90.8" font-size="20" text-anchor="middle">"cat": too rare</text><path class="sk-f3" d="M357 122L543 122Q555 122 555 134L555 158Q555 170 543 170L357 170Q345 170 345 158L345 134Q345 122 357 122Z"/><path class="sk-l3" d="M356.7 122.7 C395.4 120.7, 430.3 122.9, 543.9 121.5 M357.2 122.4 C429.9 121.5, 503.7 122.5, 543.9 122.9 M543 122 C551.1 124, 555.3 128.1, 556.3 133.7 M542 122.1 C551.2 119.9, 557.1 127.7, 556.6 134.7 M555.6 132.7 C555.8 142.1, 553.4 152.6, 555.8 160 M554 134.5 C555.4 143.3, 554.9 152.9, 554.9 156.9 M555 158 C553.3 166.8, 549.2 169.8, 541.9 171.6 M556 158.8 C553.6 167.9, 552.9 169.2, 545.1 171.3 M544.5 171.3 C503 171, 463.9 171.9, 359.2 167.8 M543 171 C485.9 169.1, 427.9 169.9, 356.1 170.1 M357 170 C347.3 168, 347 166.6, 345.4 160 M356.4 168.4 C350.4 170.5, 345.8 166.7, 345.1 159.5 M346.9 157.7 C343 150.9, 345 147, 346.2 131.9 M345.9 158.2 C345.5 148.6, 345.8 139.3, 344.5 134.1 M345 134 C346.5 124.4, 347.2 121.8, 357.4 123.8 M346.7 134.2 C346.2 128, 351.5 123.1, 355.4 124.2 M357 122 C357 122, 357 122, 357 122 M357 122 C357 122, 357 122, 357 122"/><text class="sk-t" x="450" y="152.8" font-size="20" text-anchor="middle">"dog": too often</text><path class="sk-f3" d="M357 184L543 184Q555 184 555 196L555 220Q555 232 543 232L357 232Q345 232 345 220L345 196Q345 184 357 184Z"/><path class="sk-l3" d="M355.4 183.6 C392.9 188.2, 431.9 187.2, 540.9 186.1 M357.6 183.6 C396 184.7, 436.3 185.1, 542.1 184.6 M543 184 C549.4 185.5, 555.6 189.1, 556.7 196.8 M541.1 183.9 C552.7 183.6, 555.4 185.7, 557 195.9 M555.9 195.2 C553.1 201.1, 555.8 211.5, 554.1 222 M555 196.6 C554.2 204, 556.1 212.3, 555.7 220.2 M555 220 C555.3 227.2, 553.1 234, 542 231 M555.9 218.7 C555.9 226.5, 550 230.2, 542.2 232.7 M542.9 234.1 C497.8 229.9, 455.9 229.9, 359.2 230.3 M542.3 233 C479.7 232.1, 414.5 232, 357.3 232.2 M357 232 C347.8 232.4, 346.9 227, 344.2 221.5 M357.6 230.5 C350.8 231.7, 346.8 228.5, 346.5 219.2 M345.9 220.8 C346 216.4, 344.8 208.3, 346.6 194.4 M344.4 220.8 C346 213.1, 345.2 205.5, 344 197 M345 196 C347 187, 348.2 184.5, 359.2 183.3 M347.1 195.5 C346.1 188.8, 349.8 182.7, 358.9 183.9 M357 184 C357 184, 357 184, 357 184 M357 184 C357 184, 357 184, 357 184"/><text class="sk-t" x="450" y="214.8" font-size="20" text-anchor="middle">"bird": too often</text><text class="sk-t sk-c3" x="450" y="268" font-size="20" text-anchor="middle">every token is compared</text></svg><figcaption>Left: only the written word gets a mark. Right: all words get one.</figcaption></figure>

On average this is right. Each word appears as often as its chance says, and the average of the logarithms is the KL. But one single try can be far off.

> [!PAPER] · §5.1.2 · page 33
> [![Why the full vocabulary is used](/img/papers/deepseek-v4/p11-full.png)](/img/papers/deepseek-v4/p11-full.png)
>
> **What it says:** the estimate from one word has "high variance in gradient estimation and often causes training instability". So V4 uses "full-vocabulary logit distillation".
>
> **What it means:**
>
> Variance is the jumping of a measurement from try to try. V4 compares the whole list of more than 100,000 tokens at each place. For the text that the student wrote, the gap at that place is then exact. Chance is not gone: the student still draws its text by chance. And the whole list needs more computing and memory.
>
> The formula in the picture has the teacher on top, so its sign is the opposite of ours: −0.693 for "bird". It is a reward, not the loss itself. The loss is minus this reward times the logarithm of the student's chance for "bird". The letters sg mean: in this step, treat the reward as a fixed number.

How large is the noise? We let a small model, Qwen2.5-0.5B-Instruct, write eight answers. A larger one, Qwen2.5-1.5B-Instruct, read them as its teacher. That gave 726 places. At each place we drew 2,000 new words from the student's list:

[![Terminal: the full list against one word](/img/papers/deepseek-v4/v4_part11_kl-run.png)](/img/papers/deepseek-v4/v4_part11_kl-run.png)

Both methods agree on average: 0.319 and 0.318. But the single tries spread widely. Their standard deviation, a usual measure of spread, is 0.627 on average over all places. That is about twice the gap itself. And 45% of the tries were below zero.

Learning uses something else: the **gradient**. Before the chances, the model gives each word a score, the **logit**. The gradient says how the gap changes if a score goes up a little. For a word $$v$$ it is

$$
\pi_\theta(v) \left( \log \frac{\pi_\theta(v)}{\pi_E(v)} - D_{\text{KL}} \right)
$$

For "cat" that is $$0.5 \times (-0.336 - 0.092) = -0.214$$. For "dog" it is 0.094 and for "bird" 0.120. To make the gap smaller, go against the gradient: raise the score of "cat", and lower the other two.

The cheap method must guess this gradient from one word too. Call the written word $$y$$. Then the guess for each word $$v$$ is

$$
\log \frac{\pi_\theta(y)}{\pi_E(y)} \left( \mathbf{1}_{v = y} - \pi_\theta(v) \right)
$$

The sign $$\mathbf{1}_{v = y}$$ is 1 for the written word and 0 for all others. Say the student wrote "bird", so the logarithm is $$\log 2$$. For "cat" the guess is $$\log 2 \times (0 - 0.5) = -0.347$$. For "dog" it is −0.208, and for "bird" $$\log 2 \times (1 - 0.2) = 0.555$$.

The exact values were −0.214, 0.094 and 0.120. This guess is right on average too, but here even the direction for "dog" is wrong. How far off is a guess in a real model?

<figure class="fig"><svg viewBox="0 0 720 144" role="img" aria-label="Two bars. The exact gradient has an average length of 0.183. The root-mean-square error of a guess from one word is 0.615."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="28.0" text-anchor="start">Gradient of the scores, averaged over 726 places</text><text class="t-strong" x="20.0" y="68.0" text-anchor="start">length of the exact one</text><path class="s1" d="M240,48H331.27616400580416Q335.27616400580416,48 335.27616400580416,52V72Q335.27616400580416,76 331.27616400580416,76H240Z"/><text class="t-strong" x="347.3" y="68.0" text-anchor="start">0.183</text><text class="t-strong" x="20.0" y="110.0" text-anchor="start">RMS error, one word</text><path class="s2" d="M240,90H555.7822320714258Q559.7822320714258,90 559.7822320714258,94V114Q559.7822320714258,118 555.7822320714258,118H240Z"/><text class="t-strong" x="571.8" y="110.0" text-anchor="start">0.615</text></svg><figcaption>Both bars are averages over 726 places. The root-mean-square (RMS) error of a guess from one word is larger than the gradient itself.</figcaption></figure>

The exact gradient has an average length of 0.183. At each place we also made 20 separate guesses, each from one word. We squared the distance of each guess from the exact gradient, averaged the squares, and took the square root. This is the **root-mean-square error**. Its average over all places is 0.615, more than three times as large. So in this test, one word brings a lot of noise into the gradient.

> [!WARNING] What this test does not show
> We trained nothing, so we do not know how much this noise would hurt. In training, many places are averaged, and part of the noise cancels out. We used eight questions and one random start. And our two models are small, general models, not a student and a specialist.

## How to keep more than ten huge teachers at hand {§5.2.2}

Each teacher may have trillions of weights. They cannot all sit in the memory of the GPUs. They lie in a shared storage, and each is loaded when it is needed.

The lists are a problem too. One list has more than 100,000 numbers, for each place in each text.

> [!PAPER] · §5.2.2 · page 34
> [![Keep the hidden states](/img/papers/deepseek-v4/p11-states.png)](/img/papers/deepseek-v4/p11-states.png)
>
> **What it says:** V4 is "caching only the last-layer teacher hidden states", and uses them to "reconstruct the full logits on the fly".
>
> **What it means:**
>
> The long list is made at the very end of the model. So V4 stores a short row of numbers from the last layer, and makes the long list again when it is needed. The paper does not say exactly which row it stores.

**By hand.** Suppose the teacher is built like V4-Pro. In [its published code](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/inference/model.py), the four copies from [Part 3](part-3-safer-shortcuts.md) are first joined into one row of 7,168 numbers. After a rescaling, one multiplication turns it into 129,280 scores, one for each entry of the vocabulary.

If V4 stores the joined row, with equal precision, it saves a factor of $$129{,}280 / 7{,}168 \approx 18$$. If it stores all four copies, the factor is only $$129{,}280 / 28{,}672 \approx 4.5$$. Both ways, the same last steps can make the list again.

> [!PAPER] · §5.2.2 · page 34
> [![Sort the work by teacher](/img/papers/deepseek-v4/p11-order.png)](/img/papers/deepseek-v4/p11-order.png)
>
> **What it says:** DeepSeek will "order training samples by teacher index", so that "at most one teacher head resides in device memory".
>
> **What it means:**
>
> The head is the last part of the model, which makes the list. Training goes in small portions, called mini-batches. Inside each one, the work is sorted: first all maths pages, then all code pages. So each head is loaded only once per mini-batch.

Count how often a head must be loaded in each order:

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_v4_teachers"></div><figcaption>Twelve pages of the student, three subjects, and room for one teacher's head. Compare the mixed order with the sorted one: the pages are the same, but the heads change less often.</figcaption></figure>

> [!TIP] Try it yourself
> Student: cat 0.5, dog 0.5. Teacher: cat 0.25, dog 0.75. What is the gap?

<details><summary>The answer</summary>

$$0.5 \times \log(0.5/0.25) + 0.5 \times \log(0.5/0.75) = 0.347 - 0.203 = 0.144$$.

</details>

> [!TAKEAWAYS]
> - V4 joins more than ten specialists in one model with on-policy distillation.
> - The student writes the text itself, and the teacher of that subject corrects it.
> - The gap is the reverse KL: zero if both agree, and never below zero.
> - One word alone gives a noisy estimate. V4 compares the full list of possible tokens.
> - To make that possible, it stores short rows from the last layer and not the long lists.

## Check yourself

<details><summary>Why does the student write the text, and not the teacher?</summary>

Then the corrections meet the mistakes that the student really makes.

</details>

<details><summary>The one-word estimate is right on average. Why is it still a problem?</summary>

A single estimate can be far off. In our test, 45% of the estimates were below zero, although the gap never is. The gradient was a second measurement. There, the root-mean-square error of one guess was, on average, more than three times as large as the gradient itself.

</details>

<details><summary>What is stored for each token, and what is computed again?</summary>

A short row from the last layer of the teacher is stored. The list over all tokens is computed again with the teacher's head.

</details>

The student has now learned from its teachers, each in its own subject. [Part 12](part-12-small-numbers-and-interruptions.md) shows how the same stage of training prepares the model for smaller numbers, and what happens when somebody pulls the plug.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 590" role="group" aria-label="Mind map: One student, many teachers"><path class="sk-f0" d="M264 230L336 230Q352 230 352 246L352 344Q352 360 336 360L264 360Q248 360 248 344L248 246Q248 230 264 230Z"/><path class="sk-l0" d="M262.4 230.4 C276.8 230.3, 291.1 229, 334.4 228.5 M265.1 230.5 C289.6 230.4, 315.7 230.8, 336.1 230.9 M336 230 C346.4 227.9, 350.1 233.9, 351.9 246.3 M337 228.3 C348.2 231.6, 350.4 235.2, 352.1 245.5 M350.6 244.9 C353.6 268.2, 352.5 285.6, 353 345.8 M352.4 245.7 C352 284.3, 352.9 324.4, 352 343.9 M352 344 C353.1 355.7, 345.6 359.7, 335.9 359 M351.9 345.6 C354.4 354.4, 345.7 361.8, 335.4 360.9 M333.9 359.4 C323.4 360.6, 308.3 358.9, 266.1 361.8 M335.4 360.9 C308.5 359.6, 281.1 360, 264.2 361.1 M264 360 C251.5 360, 249.7 355.3, 247.7 341.9 M263.9 359 C253.1 359.3, 246.2 353.7, 249.2 341.8 M246.3 344.3 C248.2 311.8, 246.6 273.9, 247.8 247.9 M248 344.8 C248.4 318.2, 248 290.2, 248.4 246.5 M248 246 C248.5 233.8, 255.3 231.1, 265.3 229.4 M248.7 244.9 C248.1 232.9, 252.4 232, 264.9 229.2 M264 230 C264 230, 264 230, 264 230 M264 230 C264 230, 264 230, 264 230"/><text class="sk-t sk-b" x="300" y="264.2" font-size="19.5" text-anchor="middle">One</text><text class="sk-t sk-b" x="300" y="289.1" font-size="19.5" text-anchor="middle">student,</text><text class="sk-t sk-b" x="300" y="314.1" font-size="19.5" text-anchor="middle">many</text><text class="sk-t sk-b" x="300" y="339.1" font-size="19.5" text-anchor="middle">teachers</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="146.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 275.0C242 275.0 242 28.5 236 28.5"/><path class="sk-lbad" d="M248 276.6C242 276.6 242 30.1 236 30.1"/><path class="sk-fbad" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-lbad" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">The problem</text><g class="mm-n"><path class="sk-lbad" d="M7.9 54.9 C6.8 69.6, 9.1 88, 6.6 141.3 M6.8 52 C6.6 84.7, 5.7 118.6, 7.4 138.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">many specialists</text><text class="sk-t" x="20" y="112" font-size="19.5" text-anchor="start">but people want one</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">model</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="180.0" width="234" height="205.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 295.0C242 295.0 242 200.5 236 200.5"/><path class="sk-l3" d="M248 296.6C242 296.6 242 202.1 236 202.1"/><path class="sk-f3" d="M11 180L223 180Q233 180 233 190L233 211Q233 221 223 221L11 221Q1 221 1 211L1 190Q1 180 11 180Z"/><path class="sk-l3" d="M10.7 180.7 C54.5 179, 94.8 180.8, 223.8 179.5 M11.2 180.4 C94.1 179.6, 178 180.5, 223.8 180.8 M223 180 C229.8 182, 233.3 185.4, 234.3 189.7 M222 180.1 C229.9 177.9, 235.1 185.1, 234.6 190.7 M233.6 188.7 C233.8 197, 231.4 206.4, 233.8 213 M232 190.5 C233.5 198.1, 232.9 206.6, 232.9 209.9 M233 211 C231.3 218.5, 227.8 220.8, 221.9 222.6 M234 211.8 C231.6 219.6, 231.5 220.2, 225.1 222.3 M224.3 222.1 C177.5 222.1, 132.9 222.9, 12.9 219.1 M223 221.9 C157.7 220.2, 91.6 220.9, 10.2 221.1 M11 221 C2.6 219, 3 218.3, 1.4 213 M10.4 219.4 C5.7 221.5, 1.8 218.4, 1.1 212.5 M2.9 210.7 C-0.9 204.7, 1.1 201.5, 2.2 187.9 M1.9 211.2 C1.5 202.8, 1.8 194.7, 0.5 190.1 M1 190 C2.5 181.7, 2.5 179.8, 11.4 181.8 M2.7 190.2 C2.2 185.3, 6.8 181.1, 9.4 182.2 M11 180 C11 180, 11 180, 11 180 M11 180 C11 180, 11 180, 11 180"/><text class="sk-t sk-b" x="117" y="207.1" font-size="19.5" text-anchor="middle">The idea</text><g class="mm-n"><path class="sk-l3" d="M5.4 224.6 C7 256, 8.8 284.2, 4.9 373.1 M7.6 224.6 C7.7 255.2, 8.2 286.7, 6.1 371.6"/><text class="sk-t" x="20" y="250" font-size="19.5" text-anchor="start">the student writes</text><text class="sk-t" x="20" y="284" font-size="19.5" text-anchor="start">the right teacher</text><text class="sk-t" x="20" y="309" font-size="19.5" text-anchor="start">corrects</text><text class="sk-t" x="20" y="343" font-size="19.5" text-anchor="start">more than ten</text><text class="sk-t" x="20" y="368" font-size="19.5" text-anchor="start">teachers</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="411.0" width="234" height="171.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 315.0C242 315.0 242 431.5 236 431.5"/><path class="sk-l1" d="M248 316.6C242 316.6 242 433.1 236 433.1"/><path class="sk-f1" d="M11 411L223 411Q233 411 233 421L233 442Q233 452 223 452L11 452Q1 452 1 442L1 421Q1 411 11 411Z"/><path class="sk-l1" d="M12.4 409.6 C53.9 411.2, 97.6 411.4, 222.3 411.3 M11.8 411.9 C61.6 410.1, 111.5 409.8, 222.6 411.3 M223 411 C230.8 412, 233.8 414.4, 235 423 M224.7 410.7 C227.7 412.3, 231.6 413.1, 235.5 420.1 M234.2 420.8 C233.4 426.8, 232.5 432.1, 234.9 443.9 M234 421.8 C233.2 427, 233 433.1, 232.3 441.2 M233 442 C230.9 450.7, 231.3 451.8, 222.2 452.9 M233.7 443 C231.3 448.8, 230.8 454.4, 224.4 452 M221.6 450.8 C166.1 455.9, 114.2 455.2, 12.9 451 M223.8 452.8 C141.5 453, 61.4 452.2, 10.4 452.3 M11 452 C3.7 450.5, 2.9 450.4, -1 442.9 M12.7 450.6 C6.6 450.9, -1.3 449, -1.2 443.8 M0.9 444 C0 433.8, 0 426.6, 3 419.9 M1.2 441.2 C0.3 438.3, 0.5 433, 1.8 420.7 M1 421 C-1 413.8, 4.6 412.2, 10.5 412.2 M-0.9 419.8 C1.9 414, 3.4 412.3, 11.3 408.7 M11 411 C11 411, 11 411, 11 411 M11 411 C11 411, 11 411, 11 411"/><text class="sk-t sk-b" x="117" y="438.1" font-size="19.5" text-anchor="middle">The measure</text><g class="mm-n"><path class="sk-l1" d="M7.3 457.7 C3.6 478.4, 4.8 502.2, 7.5 566.6 M6.1 456.2 C7.7 485.5, 7.4 513.3, 7 568"/><text class="sk-t" x="20" y="481" font-size="19.5" text-anchor="start">reverse KL: how far</text><text class="sk-t" x="20" y="506" font-size="19.5" text-anchor="start">from the teacher?</text><text class="sk-t" x="20" y="540" font-size="19.5" text-anchor="start">zero means: the same</text><text class="sk-t" x="20" y="565" font-size="19.5" text-anchor="start">chances</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="91.0" width="234" height="171.0" rx="10"/><path class="sk-l2 sk-thick" d="M352 285.0C358 285.0 358 111.5 364 111.5"/><path class="sk-l2" d="M352 286.6C358 286.6 358 113.1 364 113.1"/><path class="sk-f2" d="M377 91L589 91Q599 91 599 101L599 122Q599 132 589 132L377 132Q367 132 367 122L367 101Q367 91 377 91Z"/><path class="sk-l2" d="M376.2 91.5 C419.3 88.6, 462.5 90.9, 590.6 92.1 M376.6 90.5 C435.6 92.5, 493.8 91.2, 589.4 90.8 M589 91 C597.8 91, 600.4 92.4, 597.4 101 M589 90.2 C596.6 90.7, 599.2 95.1, 597.3 98.6 M600.8 102 C599.7 105.5, 600.2 110.9, 597.7 123.9 M599.8 100 C598.3 109, 598.5 117, 600 121.4 M599 122 C600.9 127.4, 596.4 131.8, 588.4 132.3 M599.5 123.2 C596.9 126.9, 596.1 132.5, 589.7 130.6 M588.7 132.3 C524.6 130, 457.6 131.6, 378.9 131.8 M588.7 132.8 C535.6 133, 483.8 132.5, 376.7 132.5 M377 132 C370.8 131, 368.8 127.1, 367 121.9 M376.6 130.7 C368.4 134.4, 366.5 128.5, 367.7 124.2 M364.9 122 C366.4 116.2, 368.7 109.1, 365.3 100.9 M366.4 122.5 C366.8 116.4, 366.8 111.9, 366.9 100.2 M367 101 C365.8 95, 368.2 89.2, 375.6 91.6 M366 102.7 C367.7 96.7, 371.1 92.6, 379.2 89.2 M377 91 C377 91, 377 91, 377 91 M377 91 C377 91, 377 91, 377 91"/><text class="sk-t sk-b" x="483" y="118.1" font-size="19.5" text-anchor="middle">The whole list</text><g class="mm-n"><path class="sk-l2" d="M370.8 135.4 C373.8 156.5, 370.1 182.8, 371.8 247.4 M372.9 136.8 C371.8 169.9, 372.9 203.4, 374 247.5"/><text class="sk-t" x="386" y="161" font-size="19.5" text-anchor="start">one word alone is a</text><text class="sk-t" x="386" y="186" font-size="19.5" text-anchor="start">noisy guess</text><text class="sk-t" x="386" y="220" font-size="19.5" text-anchor="start">V4 compares all</text><text class="sk-t" x="386" y="245" font-size="19.5" text-anchor="start">tokens</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="328.0" width="234" height="171.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 305.0C358 305.0 358 348.5 364 348.5"/><path class="sk-l4" d="M352 306.6C358 306.6 358 350.1 364 350.1"/><path class="sk-f4" d="M377 328L589 328Q599 328 599 338L599 359Q599 369 589 369L377 369Q367 369 367 359L367 338Q367 328 377 328Z"/><path class="sk-l4" d="M377.8 326.5 C418.6 331.8, 461.4 328.5, 589.1 329.8 M377.3 328 C445.5 327, 512.1 326.5, 588.3 327.3 M589 328 C594.4 327, 600.9 331.9, 598.2 336 M587.3 326.7 C594.4 326.1, 600.8 329.1, 598.2 339.1 M597 340.2 C599.9 345.5, 597.4 351.1, 598.8 360.8 M599.6 337.3 C599.6 343.8, 600.2 349.5, 599.5 358.7 M599 359 C600.5 365.6, 595.5 368.7, 588.7 368.7 M599.2 360.4 C596.6 367.2, 595.4 367.6, 589.1 371.2 M589.8 370.8 C513.2 365.9, 438.9 366, 378.9 369.7 M589.6 369.8 C521.4 369.9, 453.6 369.8, 376.9 369.7 M377 369 C371.8 368.5, 368.8 365.2, 369.1 357.9 M379 367.9 C369.2 369.8, 368.4 365.1, 365.4 361.5 M367.3 357 C367.3 355.6, 367.7 348.6, 366.1 338.9 M367.8 358.5 C367.9 353.7, 367.6 347.8, 366.1 338.9 M367 338 C366.6 333.1, 370.2 327.7, 379.1 328 M366.8 338.3 C367.4 331.3, 372.8 329.8, 376 326.7 M377 328 C377 328, 377 328, 377 328 M377 328 C377 328, 377 328, 377 328"/><text class="sk-t sk-b" x="483" y="355.1" font-size="19.5" text-anchor="middle">Make it fit</text><g class="mm-n"><path class="sk-l4" d="M372.7 374.6 C373.6 396.1, 373.7 416, 374.4 485.3 M373.7 372.2 C372.1 411.3, 372.5 450.5, 372.7 483.9"/><text class="sk-t" x="386" y="398" font-size="19.5" text-anchor="start">keep small states, not</text><text class="sk-t" x="386" y="423" font-size="19.5" text-anchor="start">long lists</text><text class="sk-t" x="386" y="457" font-size="19.5" text-anchor="start">one teacher head at a</text><text class="sk-t" x="386" y="482" font-size="19.5" text-anchor="start">time</text></g></g></svg><figcaption>The whole page: many specialists teach one model, and they compare every possible next token.</figcaption></figure>

## The paper and the code

[The paper](https://arxiv.org/abs/2606.19348) · [MiniLLM, the work on reverse KL that V4 cites](https://arxiv.org/abs/2306.08543) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v4)

---
title: "What Is Still Missing in JEPA"
description: "Six open problems of JEPA in order of weight: what is missing, why it is hard, who works on it, and which result would convince us. With a dated list."
date: 2027-01-02
tags: [jepa, world-models, robotics]
series: "JEPA, From the Ground Up"
motif: timeline
accent: "#4fd1a1"
series_part: 34
---
A robot pushes a box to the left, and it falls off the table. A child would say at once: "If you had pushed to the right, it would still be there." The child saw one world and imagines a second. Everything stays the same except the push.

Until the end of 2026, a JEPA could not do this well. It could predict a push to the right. But whatever it could not see, such as how slippery *this* table was, went back to the average. Then one line of algebra repaired a part of it. The field moves like this now: small, clear steps, with large holes between them.

> [!TIP] The whole idea in one minute
> Six things are missing. They are a reason to keep what matters, a score for real progress, several futures with doubt, long plans, memory, and learning from fewer actions. Behind all six stand fair tests. Each has at least one good paper from 2026, and none is solved. At the end we give our own judgement, marked as ours.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Our order of the open problems: keep what matters, a score that measures progress, several futures and doubt, long plans, memory, and fair tests under all of them."><path class="sk-fbad" d="M26 14L308 14Q320 14 320 26L320 46Q320 58 308 58L26 58Q14 58 14 46L14 26Q14 14 26 14Z"/><path class="sk-lbad" d="M24.3 12.9 C83.9 15.8, 138.9 15.6, 306.7 12.9 M25.5 13.9 C123.8 16.5, 223.6 16.5, 307.9 13.4 M308 14 C315.1 12.6, 319.7 17.7, 320.5 27.7 M308.7 14.6 C318.4 13.5, 320.5 17.7, 320.7 28.2 M320 27.9 C320.5 34, 321.1 38.5, 319.6 48 M319.3 26.1 C319.2 31.8, 320.4 36, 320.4 46.9 M320 46 C318.6 53.7, 315.1 57.9, 306.7 60.2 M321.3 46.6 C318.9 52.7, 313.5 59, 305.7 55.7 M308.1 57.6 C205.8 60.3, 100.9 59, 27.7 59 M307.2 58.8 C240 57.1, 171.1 57.4, 26.7 57.8 M26 58 C19.6 59.8, 16 53.5, 12.3 44.6 M27.5 56.3 C18.5 60.1, 13 55.1, 16.3 47.2 M13.6 47.7 C16.1 37.6, 15.7 34.7, 14.4 27.3 M13.5 44.9 C13.5 37.8, 14 31.5, 14.3 26.6 M14 26 C14.7 19.7, 18.5 12.4, 27.3 12 M14.8 27.6 C15.5 17.3, 18.8 14.8, 27.6 15.7 M26 14 C26 14, 26 14, 26 14 M26 14 C26 14, 26 14, 26 14"/><text class="sk-t sk-b" x="28" y="36" font-size="20" text-anchor="start">1  keep what matters</text><text class="sk-t" x="334" y="36" font-size="20" text-anchor="start">the target may drop it</text><path class="sk-f2" d="M26 66L308 66Q320 66 320 78L320 98Q320 110 308 110L26 110Q14 110 14 98L14 78Q14 66 26 66Z"/><path class="sk-l2" d="M26.7 67.4 C81.9 63.7, 140.1 64.4, 307.7 67 M25.8 65.3 C131 64.3, 234.9 65.5, 308.3 65.2 M308 66 C317.8 64.1, 320 68.7, 320.9 76.5 M307.8 66.4 C314.8 67.2, 318.8 70.7, 321.1 79.4 M320.3 76.1 C318.4 83.3, 319.8 88.1, 318 100 M320.3 78.3 C320.1 82.8, 319.4 85.8, 319 97.9 M320 98 C320.7 104, 314.6 112.1, 306.8 109.7 M321.1 96.5 C321.3 106.3, 315.7 110.1, 307.9 112 M306.9 110.3 C198.6 109.1, 88.2 110.5, 27.7 111.3 M308.4 110.8 C230.4 110, 151.2 109.6, 26 109.9 M26 110 C20.1 109.9, 16 103.9, 15.5 96.1 M24.3 108.4 C18.9 111.3, 13.9 106.9, 12.6 96.8 M12.6 96.5 C14.1 93, 14.9 85.6, 14.8 79.8 M14.2 97.5 C14 92, 13.3 86.9, 13.9 77.2 M14 78 C15.1 67.8, 19.6 65.1, 24.6 65.9 M15.2 78.9 C15.4 68.1, 17.1 64.4, 26 65.5 M26 66 C26 66, 26 66, 26 66 M26 66 C26 66, 26 66, 26 66"/><text class="sk-t sk-b" x="28" y="88" font-size="20" text-anchor="start">2  a score for progress</text><text class="sk-t" x="334" y="88" font-size="20" text-anchor="start">near is not almost there</text><path class="sk-f4" d="M26 118L308 118Q320 118 320 130L320 150Q320 162 308 162L26 162Q14 162 14 150L14 130Q14 118 26 118Z"/><path class="sk-l4" d="M25.8 118.6 C83.4 117.2, 137.9 118.9, 308.7 117.6 M26.1 118.3 C136.6 117.8, 247.8 118.5, 308.7 118.7 M308 118 C316.1 120, 320.3 124.1, 321.3 129.7 M307 118.1 C316.2 115.9, 322.1 123.7, 321.6 130.7 M320.6 128.7 C320.8 136.6, 318.4 145.6, 320.8 152 M319 130.5 C320.5 137.8, 319.9 145.9, 319.9 148.9 M320 150 C318.3 158.8, 314.2 161.8, 306.9 163.6 M321 150.8 C318.6 159.9, 317.9 161.2, 310.1 163.3 M309.1 163 C247.7 163.5, 188.2 164.2, 27.7 160.4 M308 162.7 C220.8 161.2, 132.9 161.8, 25.3 162 M26 162 C16.3 160, 16 158.6, 14.4 152 M25.4 160.4 C19.4 162.5, 14.8 158.7, 14.1 151.5 M15.9 149.7 C12.1 143.9, 14.1 141, 15.2 127.9 M14.9 150.2 C14.5 142.2, 14.8 134.4, 13.5 130.1 M14 130 C15.5 120.4, 16.2 117.8, 26.4 119.8 M15.7 130.2 C15.2 124, 20.5 119.1, 24.4 120.2 M26 118 C26 118, 26 118, 26 118 M26 118 C26 118, 26 118, 26 118"/><text class="sk-t sk-b" x="28" y="140" font-size="20" text-anchor="start">3  several futures, and doubt</text><text class="sk-t" x="334" y="140" font-size="20" text-anchor="start">z is still missing</text><path class="sk-f2" d="M26 170L308 170Q320 170 320 182L320 202Q320 214 308 214L26 214Q14 214 14 202L14 182Q14 170 26 170Z"/><path class="sk-l2" d="M24.8 169.7 C81.4 174.1, 139.2 173.4, 306.4 171.6 M26.4 169.7 C85.7 171.2, 146.3 171.5, 307.3 170.4 M308 170 C314.4 171.5, 320.6 175.1, 321.7 182.8 M306.1 169.9 C317.7 169.6, 320.4 171.7, 322 181.9 M320.9 181.2 C318.1 185.9, 320.9 195.2, 319.1 204 M320 182.6 C319.2 188.7, 321.1 195.7, 320.7 202.2 M320 202 C320.3 209.2, 318.1 216, 307 213 M320.9 200.7 C320.9 208.5, 315 212.2, 307.2 214.7 M307.9 215.6 C240.5 212.3, 175.5 212.3, 27.6 212.7 M307.5 214.7 C211.2 214.1, 113 214, 26.2 214.1 M26 214 C16.8 214.4, 15.9 209, 13.2 203.5 M26.6 212.5 C19.8 213.7, 15.8 210.5, 15.5 201.2 M14.9 202.8 C15 199.3, 13.8 192, 15.6 180.4 M13.4 202.8 C15 196.3, 14.2 189.9, 13 183 M14 182 C16 173, 17.2 170.5, 28.2 169.3 M16.1 181.5 C15.1 174.8, 18.8 168.7, 27.9 169.9 M26 170 C26 170, 26 170, 26 170 M26 170 C26 170, 26 170, 26 170"/><text class="sk-t sk-b" x="28" y="192" font-size="20" text-anchor="start">4  long plans</text><text class="sk-t" x="334" y="192" font-size="20" text-anchor="start">levels help in some tasks</text><path class="sk-f1" d="M26 222L308 222Q320 222 320 234L320 254Q320 266 308 266L26 266Q14 266 14 254L14 234Q14 222 26 222Z"/><path class="sk-l1" d="M27.2 220.8 C82.8 222, 140.4 222.2, 307.4 222.3 M26.7 222.8 C92.9 220.7, 159.3 220.4, 307.7 222.2 M308 222 C317.1 223, 320.8 226.1, 322 236 M309.7 221.7 C314 223.3, 318.6 224.7, 322.5 233.1 M321.2 233.8 C320.5 239.6, 319.5 244.7, 321.9 255.9 M321 234.8 C320.2 239.7, 320 245.5, 319.3 253.2 M320 254 C317.9 264, 317.7 265.8, 307.2 266.9 M320.7 255 C318.3 262.1, 317.1 268.4, 309.4 266 M306.7 264.9 C233.2 270.1, 162.7 269.5, 27.6 265.1 M308.7 266.7 C200 267, 93.1 266.2, 25.5 266.2 M26 266 C17.4 264.5, 15.9 263.7, 12 254.9 M27.7 264.6 C20.2 264.9, 11.7 262.3, 11.8 255.8 M13.9 256 C13 246.2, 13 239.4, 16 232.9 M14.2 253.2 C13.3 250.5, 13.5 245.4, 14.8 233.7 M14 234 C12 225.5, 18.2 223.2, 25.5 223.2 M12.1 232.8 C14.9 225.6, 17.1 223.3, 26.3 219.7 M26 222 C26 222, 26 222, 26 222 M26 222 C26 222, 26 222, 26 222"/><text class="sk-t sk-b" x="28" y="244" font-size="20" text-anchor="start">5  memory and speed</text><text class="sk-t" x="334" y="244" font-size="20" text-anchor="start">hidden or moving things</text><path class="sk-f1" d="M26 274L308 274Q320 274 320 286L320 306Q320 318 308 318L26 318Q14 318 14 306L14 286Q14 274 26 274Z"/><path class="sk-l1" d="M26.2 275.3 C80.9 275.6, 138.2 276.7, 308.4 272.9 M25.3 274.1 C98.5 274.1, 170.5 273.4, 308 274 M308 274 C315.4 274.5, 321.1 277.1, 318 284.8 M308.8 273.4 C315.5 272, 322 277.8, 317.9 284.3 M321.5 286.4 C318.4 292.9, 318.1 302.2, 320.3 307.9 M319.8 287 C320.6 290.7, 320.6 295.4, 320.2 306.4 M320 306 C319.9 314.4, 317.2 320, 307.3 316.4 M320.6 304.9 C320.6 315.7, 314.3 319.4, 306.5 317.3 M308.9 317.6 C229.3 318.9, 150 317.6, 27.6 317.5 M308.2 318.7 C246.8 318.2, 186 318.4, 26.4 318.3 M26 318 C17.9 318.9, 15.9 314.1, 15.2 306.4 M24.5 316.6 C15.6 316.1, 12.6 314.1, 13.2 305.5 M12.9 304.8 C15.4 297.2, 12.2 290.3, 11.9 285.4 M14.9 305.9 C13.3 300.7, 14.5 292.9, 14.4 286.5 M14 286 C12.4 278.1, 19.3 275.9, 27.3 272.7 M12.6 284 C14.8 276.4, 20.5 272.9, 24.7 274.4 M26 274 C26 274, 26 274, 26 274 M26 274 C26 274, 26 274, 26 274"/><text class="sk-t sk-b" x="28" y="296" font-size="20" text-anchor="start">6  fewer action labels</text><text class="sk-t" x="334" y="296" font-size="20" text-anchor="start">video has no actions</text><path class="sk-f3" d="M26 338L574 338Q586 338 586 350L586 372Q586 384 574 384L26 384Q14 384 14 372L14 350Q14 338 26 338Z"/><path class="sk-l3" d="M25.6 338.2 C135.6 335.8, 245.6 336.8, 574.7 338.5 M25.8 337.8 C178 339.4, 329.8 338.8, 574.2 337.9 M574 338 C584.1 338, 587.4 340.1, 584.4 350 M574 337.2 C582.9 337.7, 586.2 342.8, 584.3 347.6 M587.8 351 C586.7 354.8, 587.2 360.5, 584.7 373.9 M586.8 349 C585.3 358.4, 585.5 366.8, 587 371.4 M586 372 C587.9 378.7, 582.8 383.8, 573.4 384.3 M586.5 373.2 C583.9 378.3, 582.4 384.5, 574.7 382.6 M573.9 384.1 C406.3 381.6, 237.4 382.3, 26.9 383.9 M573.9 384.4 C436.9 385, 300.5 384.7, 25.8 384.2 M26 384 C18.4 383, 15.8 378.5, 14 371.9 M25.6 382.7 C16 386.4, 13.5 379.9, 14.7 374.2 M11.9 372 C13.3 365.9, 15.7 358.5, 12.3 349.9 M13.4 372.5 C13.8 366.2, 13.8 361.4, 13.9 349.2 M14 350 C12.8 342.6, 15.9 336.2, 24.6 338.6 M13 351.7 C14.7 344.3, 18.8 339.6, 28.2 336.2 M26 338 C26 338, 26 338, 26 338 M26 338 C26 338, 26 338, 26 338"/><text class="sk-t sk-b" x="300" y="367.8" font-size="20" text-anchor="middle">fair tests carry all of them</text></svg><figcaption>Our order. The first two come first because the others build on them: a long plan is useless if the embedding has lost the goal, or if the score points the wrong way.</figcaption></figure>

## 1. Keep what matters

**What is missing.** The loss keeps what is easy to foretell. [The case against JEPA](jepa-why-it-is-bad.md) has the numbers: signs of disease fade in CT scans, and a ball fades in a closed box. In both cases the encoder still has them, and the predictor's guess has less.

**Why it is hard.** "What matters" depends on the task, and the training has no task. That is the point of learning without labels. A proof of December 2026 shows that the encoder is not safe either: in some worlds every best solution keeps the wrong part.

**Who works on it.** One way is to add a little of the task, such as an action or a second loss. Another is theory: *Drive vs. Decay* (NeurIPS 2026) ran over 800 settings to find which features grow in training and which die. The CT study and the box study measure the damage.

**What would convince us.** One model, trained without labels, that keeps small and rare things on three kinds of data. It should still ignore noise. Measured by a group that did not build it.

## 2. A score for real progress

**What is missing.** A planner picks the action whose guess is nearest to the goal. But near in the embedding is not near in steps. Behind a wall, the goal can be 3 steps away in a straight line and 20 on foot.

**Why it is hard.** The embedding was trained to predict, and nobody asked that its distances count steps.

**Who works on it.** Three ideas from 2026:

- *Straighten the paths.* Temporal straightening (ICML 2026) trains the embedding so that real paths bend less. Then the straight distance says more.
- *Learn the value.* Value-guided planning shapes the space so that distance stands for the cost of the way that is left. Far steps count a little less.
- *Use a map.* Short Hops (December 2026) links recorded states into a graph and plans from one point to the next. On Push-T with the goal 75 steps away, success rose from 15% to 63%.
- *Find the culprit.* Several papers now split each failure between the model, the score and the search.

**What would convince us.** A planner whose learned score is as good as the true number of steps left. It should work on new goals, and in more than simulated mazes.

## 3. Several futures, and doubt

**What is missing.** The ball comes to a fork. A JEPA with a squared error gives one guess in the middle, where the ball never goes. The plan of 2022 had a hidden variable $$z$$ for this ([energy and probability](jepa-energy-and-probability.md)). In the main models $$z$$ only says where to look.

<figure class="fig sketch"><svg viewBox="0 0 600 350" role="img" aria-label="A ball rolls behind a box and can come out left or right. Without a hidden variable the model gives one guess in the middle, where the ball never is. With z there is one guess for each way."><text class="sk-t sk-b" x="140" y="34" font-size="20" text-anchor="middle">today: one guess</text><path class="sk-f0" d="M106 110L174 110Q186 110 186 122L186 168Q186 180 174 180L106 180Q94 180 94 168L94 122Q94 110 106 110Z"/><path class="sk-l0" d="M103.8 108.6 C121.5 110.7, 133.3 110.4, 172.3 108.6 M105.4 109.8 C128.7 110.5, 154.2 110.6, 173.9 109.2 M174 110 C181.1 108.6, 185.7 113.7, 186.5 123.7 M174.7 110.6 C184.4 109.5, 186.5 113.7, 186.7 124.2 M186 123.9 C186.7 138.1, 187.3 150.6, 185.6 170 M185.3 122.1 C184.9 134.8, 186.2 145.9, 186.4 168.9 M186 168 C184.6 175.7, 181.1 179.9, 172.7 182.2 M187.3 168.6 C184.9 174.7, 179.5 181, 171.7 177.7 M174.2 179.5 C150.2 181.2, 122.8 179.5, 108.2 181.3 M173 181 C158 179.7, 140.7 180.1, 107 179.8 M106 180 C99.6 181.8, 96 175.5, 92.3 166.6 M107.5 178.3 C98.5 182.1, 93 177.1, 96.3 169.2 M93.6 169.7 C96.1 151, 95.7 139.4, 94.4 123.3 M93.5 166.9 C93.3 150.2, 93.8 134.2, 94.3 122.6 M94 122 C94.7 115.7, 98.5 108.4, 107.3 108 M94.8 123.6 C95.5 113.3, 98.8 110.8, 107.6 111.7 M106 110 C106 110, 106 110, 106 110 M106 110 C106 110, 106 110, 106 110"/><text class="sk-t" x="140" y="151.8" font-size="20" text-anchor="middle">box</text><circle class="sk-f1" cx="140" cy="214" r="12"/><path class="sk-l1" d="M146 203.2 C148.1 204.3, 149.3 207.6, 150.2 209.8 C151.2 212.1, 152.2 214.3, 151.6 216.7 C151 219, 149 222.4, 146.7 224.1 C144.4 225.7, 140.2 227.1, 137.7 226.7 C135.1 226.4, 132.5 224, 131.2 222 C129.9 220.1, 129.9 217.5, 129.7 215 C129.5 212.6, 128.7 209.1, 129.9 207.1 C131 205.1, 133.9 203.3, 136.7 203 C139.5 202.6, 144.8 204.3, 146.8 205 C148.8 205.8, 148.8 207.5, 148.8 207.7 M142.7 202.8 C144.9 203.4, 146.9 206.3, 148.6 208.5 C150.3 210.6, 153.2 213.6, 152.8 215.8 C152.4 218.1, 148.2 220.1, 146.2 221.8 C144.2 223.4, 143 225.9, 140.9 225.9 C138.8 226, 135.2 223.9, 133.5 222.2 C131.7 220.4, 131 217.9, 130.4 215.3 C129.9 212.7, 129.3 208.9, 130.2 206.9 C131.1 204.8, 133.9 203.8, 136.1 203.1 C138.3 202.5, 142.5 203.3, 143.5 202.9 C144.6 202.6, 142.7 201, 142.4 201"/><path class="sk-l1" d="M139.7 250.7 C141.1 244.3, 138.7 242.5, 140.9 229.5 M140.2 250.4 C140 241.4, 140.9 234.5, 140.9 230.9"/><path class="sk-l1" d="M139.4 229.9 C140.9 232.9, 142.9 234.8, 145.9 241.9 M140.2 229.9 C141.3 232.1, 142.9 234.6, 146.4 241.3"/><path class="sk-l1" d="M140.6 229.5 C138.9 232.5, 138.1 234.8, 133 241.3 M140.3 230.4 C138.7 233, 137.2 235.5, 133.1 241.2"/><text class="sk-t sk-b" x="460" y="34" font-size="20" text-anchor="middle">with z: two guesses</text><path class="sk-f0" d="M426 110L494 110Q506 110 506 122L506 168Q506 180 494 180L426 180Q414 180 414 168L414 122Q414 110 426 110Z"/><path class="sk-l0" d="M426.3 111.7 C437.6 110.5, 452.4 111.9, 494.5 108.6 M425.1 110.2 C443.7 110.7, 460.9 109.8, 494 110 M494 110 C501.4 110.5, 507.1 113.1, 504 120.8 M494.8 109.4 C501.5 108, 508 113.8, 503.9 120.3 M507.5 122.4 C504.2 138.2, 503.9 156.8, 506.3 169.9 M505.8 123 C506.5 132.7, 506.5 143.4, 506.2 168.4 M506 168 C505.9 176.4, 503.2 182, 493.3 178.4 M506.6 166.9 C506.6 177.7, 500.3 181.4, 492.5 179.3 M495.2 179.5 C476.2 180.9, 457.6 179.2, 428.2 179.3 M494.3 180.9 C478.7 179.7, 463.9 180, 426.6 180.4 M426 180 C417.9 180.9, 415.9 176.1, 415.2 168.4 M424.5 178.6 C415.6 178.1, 412.6 176.1, 413.2 167.5 M412.9 166.8 C415.3 150.3, 412.1 134.6, 411.9 121.4 M414.9 167.9 C413 154.3, 414.1 138.2, 414.4 122.5 M414 122 C412.4 114.1, 419.3 111.9, 427.3 108.7 M412.6 120 C414.8 112.4, 420.5 108.9, 424.7 110.4 M426 110 C426 110, 426 110, 426 110 M426 110 C426 110, 426 110, 426 110"/><text class="sk-t" x="460" y="151.8" font-size="20" text-anchor="middle">box</text><circle class="sk-f1" cx="460" cy="214" r="12"/><path class="sk-l1" d="M462 203.5 C464.5 203.8, 467.9 205.5, 469.4 207 C470.9 208.5, 471.2 210.3, 471.1 212.6 C470.9 214.9, 470 218.6, 468.5 220.6 C466.9 222.7, 463.9 224.5, 461.7 224.9 C459.5 225.3, 457.4 224.2, 455.2 223.1 C453.1 222.1, 449.6 221, 448.5 218.7 C447.5 216.5, 448.1 211.8, 449 209.6 C449.9 207.3, 451.7 206.3, 454 205.3 C456.4 204.3, 461.5 203.9, 463.1 203.7 C464.7 203.4, 463.7 203.8, 463.5 203.7 M454.4 204.6 C456.2 203.2, 459.6 201.5, 461.7 202 C463.8 202.6, 465.5 205.8, 467.2 207.9 C469 210, 472 212.1, 472.1 214.5 C472.1 216.9, 469.5 220.7, 467.6 222.3 C465.6 223.9, 462.4 223.8, 460.4 224.3 C458.5 224.8, 457.5 226.2, 455.8 225.4 C454.1 224.5, 451.2 221.9, 450.4 219.1 C449.5 216.3, 450.1 211.1, 450.6 208.6 C451 206, 452.5 204.7, 453 204 C453.4 203.2, 452.8 204, 453.4 204.1"/><path class="sk-l1" d="M457.8 249.4 C461.8 244.1, 458.1 244, 458.8 229.4 M459.9 250.8 C459.1 244.5, 460.3 238.5, 461 229.5"/><path class="sk-l1" d="M460.3 229.4 C461 232.8, 462.5 233.7, 466.7 241.9 M460.1 230 C462.4 233.6, 464.1 237, 466.4 240.9"/><path class="sk-l1" d="M459.9 230.6 C459 232.5, 457.7 233.8, 453.8 241.2 M460.2 229.7 C457.7 233.8, 455.5 238, 453.2 240.8"/><path class="sk-l0 sk-dash" d="M298.8 20.3 C298.5 73.8, 298.4 126.8, 298.7 288.9 M300.8 20.4 C299.9 117.9, 299.9 216.1, 300.1 290.7"/><circle class="sk-f3" cx="50" cy="84" r="12"/><path class="sk-l3" d="M47.9 71.5 C50.1 71.1, 53.2 72.6, 55.5 74.1 C57.7 75.7, 60.6 78.6, 61.6 80.8 C62.6 83, 62.5 84.9, 61.5 87.3 C60.5 89.8, 57.8 93.9, 55.5 95.4 C53.1 96.9, 50.2 97, 47.7 96.5 C45.2 96, 42.1 94.4, 40.7 92.4 C39.3 90.3, 39 87.1, 39.3 84.2 C39.5 81.4, 39.8 77.5, 42 75.3 C44.3 73.2, 50.3 71.6, 52.6 71.3 C55 71, 56.5 73.2, 56.1 73.6 M48.1 73 C50.6 72.5, 53.5 73.2, 55.3 74.1 C57.2 74.9, 58.3 76, 59.2 78.1 C60.1 80.1, 61 83.8, 60.6 86.2 C60.3 88.7, 59.1 91.2, 57.1 92.7 C55.1 94.3, 51.1 95.4, 48.8 95.5 C46.5 95.6, 45.3 95, 43.4 93.3 C41.4 91.7, 37.8 88.3, 37.2 85.6 C36.5 82.8, 37.7 79.2, 39.5 76.9 C41.2 74.6, 46.5 72.1, 47.6 71.6 C48.7 71.1, 45.9 73.6, 46 73.7"/><circle class="sk-f3" cx="230" cy="84" r="12"/><path class="sk-l3" d="M225.7 72.7 C227.6 71.5, 231.1 71.3, 233.1 71.9 C235.2 72.5, 236.7 74.3, 238.1 76.4 C239.5 78.5, 241.7 81.6, 241.5 84.4 C241.4 87.1, 239 90.9, 237.2 92.7 C235.4 94.6, 232.8 95.3, 230.7 95.7 C228.6 96.1, 226.3 96.5, 224.5 95.2 C222.6 93.9, 220.4 90.4, 219.5 87.8 C218.5 85.2, 217.4 82.2, 218.7 79.5 C220.1 76.8, 225.7 73, 227.4 71.7 C229.2 70.4, 229.5 71.4, 229.2 71.8 M225.2 74.3 C227.2 73.3, 229.9 73.2, 232.4 73.6 C234.9 74, 238.8 74.4, 240.3 76.5 C241.8 78.5, 241.8 83.1, 241.4 85.9 C240.9 88.8, 239.3 91.8, 237.6 93.8 C235.8 95.7, 233.1 97.7, 230.9 97.7 C228.8 97.7, 226.8 95.8, 224.8 93.9 C222.8 92.1, 219.8 89.3, 219 86.8 C218.2 84.3, 219.2 81.3, 220 78.9 C220.8 76.4, 222.6 72.9, 223.6 72.1 C224.5 71.2, 225.4 73.5, 225.6 73.9"/><circle class="sk-f3" cx="370" cy="84" r="12"/><path class="sk-l3" d="M373.2 72.2 C375.3 72.9, 377.6 76.5, 378.8 78.9 C380 81.3, 380.7 84.2, 380.4 86.6 C380 89.1, 378.5 91.9, 376.9 93.4 C375.2 95, 372.8 95.9, 370.3 96 C367.8 96.2, 363.8 95.9, 361.9 94.2 C360 92.4, 359 88.1, 358.7 85.4 C358.4 82.8, 359.1 80.6, 360.3 78.4 C361.5 76.2, 363.4 73, 365.9 72 C368.4 71, 373.5 72.2, 375.1 72.3 C376.7 72.4, 375.4 72.3, 375.4 72.7 M374.3 71.9 C376.5 72.5, 381.1 75.3, 382.1 77.9 C383.2 80.5, 381.4 84.9, 380.5 87.6 C379.5 90.2, 378.7 92.3, 376.4 93.7 C374.2 95.2, 369.3 96.4, 366.9 96.2 C364.4 96, 362.9 94.6, 361.7 92.5 C360.6 90.4, 359.8 86.4, 360 83.5 C360.1 80.7, 361.5 77.1, 362.6 75.2 C363.6 73.3, 364.2 72.8, 366.2 72.3 C368.3 71.7, 373 71.9, 374.8 72.2 C376.6 72.4, 376.8 73.6, 376.9 73.7"/><circle class="sk-f3" cx="550" cy="84" r="12"/><path class="sk-l3" d="M550.9 71.5 C553 71.5, 555.8 73.5, 557.5 75.2 C559.1 76.9, 560.6 79.1, 560.7 81.8 C560.9 84.5, 559.7 89.1, 558.4 91.3 C557.1 93.5, 555 94.4, 552.7 95 C550.3 95.7, 546.7 96.1, 544.4 95.1 C542.1 94.2, 539.8 91.5, 538.9 89.3 C537.9 87, 538 84.2, 538.8 81.8 C539.6 79.4, 541.5 76.6, 543.6 74.9 C545.7 73.1, 550.1 71.6, 551.3 71.3 C552.6 71, 551 72.6, 551.1 73 M554.7 71.6 C556.7 72.2, 559.3 74, 560.1 76.3 C561 78.7, 560 82.8, 559.7 85.8 C559.4 88.8, 559.8 92.7, 558.4 94.3 C557 95.9, 553.6 95.6, 551.1 95.4 C548.6 95.1, 545.2 94.5, 543.4 92.8 C541.5 91, 540.8 87.1, 540.1 84.8 C539.5 82.6, 538.7 81.3, 539.7 79.4 C540.6 77.4, 543.5 74.4, 545.9 73 C548.3 71.6, 552.9 71.2, 554.1 71.1 C555.3 71, 553.6 71.9, 553.2 72.4"/><circle class="sk-f2" cx="140" cy="84" r="12"/><path class="sk-l2" d="M138.5 71.8 C140.8 71, 143.6 70.9, 145.5 72.2 C147.5 73.4, 149.2 76.5, 150.1 79.2 C151.1 81.9, 151.9 85.9, 151.4 88.6 C150.8 91.2, 149 93.8, 147 95.3 C145 96.7, 142 97.8, 139.5 97.4 C137 96.9, 133.9 94.7, 132 92.7 C130.2 90.7, 128.2 88.2, 128.2 85.5 C128.2 82.8, 130.1 78.8, 131.9 76.4 C133.8 74, 138 71.9, 139.4 71.3 C140.8 70.6, 140.3 72, 140.4 72.4 M141.7 71.7 C144 71.8, 146.2 72.8, 147.9 74.9 C149.6 76.9, 151.5 81.3, 151.9 84 C152.3 86.7, 151.8 89, 150.2 91.3 C148.5 93.5, 144.5 96.7, 142 97.5 C139.5 98.3, 137.1 97.5, 135.2 96.1 C133.3 94.8, 131.5 92, 130.6 89.4 C129.8 86.8, 129.5 83, 130.4 80.4 C131.2 77.9, 133.5 75.7, 135.7 74.1 C137.8 72.4, 142.1 70.8, 143.3 70.4 C144.5 69.9, 143.1 71.1, 142.7 71.4"/><text class="sk-t sk-cbad sk-b" x="140" y="62" font-size="20" text-anchor="middle">?</text><path class="sk-l4 sk-thick" d="M427.7 102 C420.5 100.2, 410.9 99, 389.9 91.1 M427 104.1 C416.3 100.7, 404.6 95.4, 388.7 89.2"/><path class="sk-l4" d="M387.4 90.4 C389.9 90.2, 393.3 89.1, 400.3 87.1 M387.8 89.7 C391.8 89.4, 395.6 88.7, 400.4 87"/><path class="sk-l4" d="M388.6 90 C389.6 92.5, 392 94.4, 396.4 100.7 M387.9 90.2 C391.2 93.4, 393.6 96.7, 396.1 100.3"/><path class="sk-l4 sk-thick" d="M492.3 103 C502 101.3, 507.5 99.4, 533.5 90.2 M492.1 103.9 C506.8 99.1, 519.8 93.2, 531.9 90.6"/><path class="sk-l4" d="M531.7 89.2 C530.1 91.7, 529 94.5, 523.1 99.5 M532.2 89.7 C528.8 93.7, 525.9 97.7, 523.8 100.1"/><path class="sk-l4" d="M531.2 90.4 C529.9 89, 526.3 89.6, 519.2 87.7 M532.3 90.2 C526.7 88.8, 521.6 87.7, 519.6 87.4"/><text class="sk-t sk-c4 sk-b" x="376" y="126" font-size="20" text-anchor="middle">z = 1</text><text class="sk-t sk-c4 sk-b" x="548" y="126" font-size="20" text-anchor="middle">z = 2</text><text class="sk-t sk-cbad" x="150" y="284" font-size="20" text-anchor="middle">nothing ever comes out here</text><text class="sk-t sk-c4" x="460" y="284" font-size="20" text-anchor="middle">pick z, get one way</text><text class="sk-t sk-c3 sk-b" x="300" y="332" font-size="20" text-anchor="middle">green: where the ball really comes out</text></svg><figcaption>Without the hidden variable, a squared error leads to one guess, and it lies where the ball never comes out. With it, each value of z should give one real way.</figcaption></figure>

**Why it is hard.** In training, $$z$$ is found with a look at the answer. If it may carry anything, it carries the whole answer, and the predictor learns nothing. So the loss has to punish what $$z$$ adds, and nobody knows the right price.

**Who works on it.** Var-JEPA (ICML 2026), S-JEPA (November 2026) and GP-JEPA (December 2026) predict a distribution in place of a point. The gains on pictures are small so far. S-JEPA reports 73.5% on ImageNet with a linear probe, against 72.9% for I-JEPA at the same size, and its main results use a single run. That number also does not test whether the futures are right.

MDN-VJEPA (October 2026) did test that, in a small made-up video world with three known futures. It found all three, and their chances were off by 0.014 on average. Real video is the open step.

Doubt is a second thing. At a known fork the model should say "one of these". In front of something new it should say "I do not know".

For the second there is an encouraging result. A study from Fraunhofer HHI compared a small JEPA with DreamerV3, which also learns to paint. When something in the scene was changed, the JEPA passed the change on to its uncertainty at each stage, and DreamerV3 damped it. The estimate was added after training, in ten simulated worlds.

**What would convince us.** A video model that, at a fork, gives both ways with the right chances, and says "I do not know" when it has not seen the like.

## A repair that fits in one line: what if?

Back to the robot and the box. Let $$a$$ be the action that was really done, and $$z_{\text{obs}}$$ the embedding of what was really seen after it. Here we keep the letter of the paper: this $$z$$ is an embedding and not the hidden variable.

A predictor trained with a squared error gives the average result $$\mu(a)$$ for each action, from the state that it sees. The paper writes $$\mu(z_t,a)$$. The start is the same in both terms, so we leave it out. How would *this* world look after another action $$a'$$? Balestriero, LeCun and Varaku (November 2026) propose:

$$
\hat z(a')=z_{\text{obs}}+\mu(a')-\mu(a)
$$

In words: take what really happened, and add the difference that the model expects between the two actions.

**By hand.** A boat can steer north or east, and a current pushes it. Positions are two numbers.

- On average, north ends at $$\mu(\text{north})=(0,\,2)$$ and east at $$\mu(\text{east})=(2,\,0)$$.
- Today the boat steered north and ended at $$z_{\text{obs}}=(0.6,\,1.5)$$. So the current pushed it by $$(0.6,-0.5)$$.
- What if it had steered east? $$(0.6,1.5)+(2,0)-(0,2)=(2.6,\,-0.5)$$.

The plain predictor says $$(2,0)$$ and forgets the current of today. The repaired guess keeps it.

Why does it work? Write the seen result as average plus surprise, $$z_{\text{obs}}=\mu(a)+u$$. Then the formula gives $$\mu(a')+u$$: the new action with the old surprise. That is exact under two conditions: the surprise does not depend on the action, and the model's expected difference is right. The boat must also not choose its course *because of* a current that the model cannot see.

If the current is stronger in the east, the guess is off by the difference. With a true end at $$(2.9,-0.1)$$ the error is $$\sqrt{0.3^2+0.4^2}=0.5$$.

<figure class="scene3d"><div class="scene3d-box" data-scene="jp_g8_whatif"></div><figcaption>The boat steered north. Violet is the drift away from the average on that day. Carry it over to the other action and you have the answer to "what if?". In the last mode the current differs in the east, and the guess misses.</figcaption></figure>

> [!PAPER] Balestriero, LeCun and Varaku (November 2026, preprint) · Figure 1 · page 1
> [![Figure 1 of the paper: the what-if prediction from an observed result and two average predictions](/img/jepa/papers/g8-what-if.png)](/img/jepa/papers/g8-what-if.png)
>
> **What it says:** a trained JEPA world model already has the two averages. The answer to "what if" needs no new training, when the surprise adds to the action in the same way everywhere.
>
> **What it means:** it is a clean answer to a question that JEPA could not answer before. It is also a strong condition. A box at the edge of a table does not add up like a boat in a current: one push too many, and it falls.

## 4. Plans over minutes

**What is missing.** Today's planners imagine a few steps. With a look ahead of 5 and the goal 20 steps away, success is about 40% in simulation. The true simulator in place of the model does no better. A breakfast needs thousands of steps.

**Why it is hard.** Looking further helps, but it costs more, errors add up, and the number of possible plans explodes. People plan in layers: "make tea" before "lift the hand". [Layers](jepa-hierarchy.md) were a central part of the 2022 plan.

**Who works on it.** In April 2026, HWM put a second predictor with larger jumps on top of a frozen encoder. On a real arm with one goal photo, a cup went from 0% to 70% ([robots](jepa-robots.md) has the table). H-JEPA (October 2026) goes further and learns the levels themselves.

> [!PAPER] Zhang, Terver et al. (October 2026, preprint) · Figure 1 · page 1
> [![Figure 1 of the H-JEPA paper: levels with different time steps and their planning results](/img/jepa/papers/g8-hierarchy.png)](/img/jepa/papers/g8-hierarchy.png)
>
> **What it says:** in a simulated maze, three levels raise success from 18% to 73%, with less computing in the planner. The flat model stays near 30% even with far more computing.
>
> **What it means:** a large step in one of four simulated tasks. On Push-T the same three levels made it worse, 17% against 40% for the flat model. With real robot video the authors tested plans only on recorded films, and no robot moved.

**What would convince us.** A real robot that does a task of ten stages from one goal picture, without sub-goals chosen by people.

## 5. Memory

**What is missing.** V-JEPA 2 sees a few seconds at a time. Ask what was in the drawer ten minutes ago, and there is no place where the answer could be.

**Why it is hard.** Attention over long video is costly, and a loss that hides patches inside a short clip never asks for old facts.

**Who works on it.** Two lines. One trains for it. In the study of the hidden ball, 16,000 more steps with the usual tube masks kept moving objects for 1.1 to 1.6 seconds. That is a start, and it is far from a drawer.

The other line asks what is stored at all. A study of October 2026 finds that LeWorldModel's embeddings say *where* a thing is and not *how fast* it moves. A linear probe on three frames in a row did not find the speed either. The authors add a part that is trained to hold it.

**What would convince us.** A model that answers about objects out of sight for minutes, with the camera moving.

## 6. Learn from fewer actions

**What is missing.** Video is plenty, and video with the robot's commands is rare. Each robot has other joints.

**Why it is hard.** From a picture alone, one cannot always tell what was done and what just happened.

**Who works on it.** LaFree (December 2026) learns to guess hidden actions from video first and then trains on labels for 1% of the episodes. Its authors report 75% success over four tasks. A LeWorldModel has 64 to 66% there, whether it gets 1%, 10% or all of the labels. Most of the gain comes from one task, Push-T, and all of it is in simulation. RoboJEPA goes the other way and collects: 6,692 hours with actions, from 12 types of robot.

**What would convince us.** A new robot that learns from one hour of its own data and many hours of other people's video.

## Behind all six: fair tests

A wrong test can make each of these look solved. In 2026 the field began to clean up. *stable-worldmodel* gives one code base for many world models and tasks. [The shortcut in IntPhys](jepa-intuitive-physics.md) was found and repaired. *JEPA's Last Exam* asks for more than one number.

Four habits would help most, and they cost little:

1. a constant answer as a control,
2. an untrained network as a control,
3. several seeds, with the spread printed,
4. a second group that repeats the test.

## The newest work, by date

The month is the first month on arXiv. Most are preprints, and some have a conference by now.

| Month | Work | Why it matters |
|---|---|---|
| Mar 2026 | [V-JEPA 2.1](jepa-v-jepa-2-1.md), [LeWorldModel](jepa-leworldmodel.md) | fine detail; a small world model on one graphics card |
| Apr 2026 | HWM, CoRL 2026 | a real arm plans its own sub-goals |
| May 2026 | Alrasheed et al., NeurIPS 2026 | an outside group finds JEPA features steady under damage |
| Jul 2026 | The JEPA paradox in language | measures why [text](jepa-text.md) is hard |
| Aug 2026 | LeVJEPA | video without slow copy and predictor |
| Sep 2026 | The planning limits; time series test | a far goal defeats a short look ahead; mixed results for forecasts |
| Oct 2026 | H-JEPA; RoboJEPA | levels learned together; 8 billion weights |
| Oct 2026 | Hidden ball; CT scans | what the predictor loses |
| Nov 2026 | What if; S-JEPA, WACV 2027; JEP-AV | other actions; several futures; the IntPhys shortcut |
| Dec 2026 | Language-Reasoning JEPA, ICLR 2027 | planning over steps of a puzzle |
| Dec 2026 | A proof against JEPA and LeJEPA | every best solution can drop the task |

The list runs to the end of December 2026.

## Our judgement

This part is our opinion, built on the three pages before.

**Proven** is a strong word, and we use it for one thing. As a way to learn features from video, JEPA works: for motion, with few labels, and when the picture is bad. At least a part of this was measured from outside.

**Promising** is the small, fast world model for short plans. The speed is real. The success comes from simple games and from robot tests with 10 to 50 tries.

**Not shown** are plans over minutes on a real robot. Nor is a JEPA that replaces a language model, or DINOv3 for still pictures. Here others are ahead today.

And the deepest point: the promise of JEPA is that it ignores what cannot be foretold. The risk of JEPA is the same sentence. Problem 1 decides which of the two wins. If we could read only one paper next year, it would be the one that solves it.

What would change our mind? For the better: a real robot with a task of many stages and no help, or the repair of problem 1 shown by outsiders. For the worse: a model that paints or writes its future and beats JEPA at equal cost, on planning.

## Summary

- The order of weight: keep what matters, a score for progress, several futures and doubt, long plans, memory, fewer action labels.
- Each has a serious paper from 2026, and none is solved.
- "What if" has a one-line answer: what was seen, plus the expected difference between the two actions. It is exact only when the surprise does not depend on the action and the expected difference is right.
- Layers can help: a simulated maze went from 18% to 73%, and a real arm with one goal photo from 0% to 70%. On Push-T they hurt.
- Fair tests need constant and untrained controls, several seeds and a second group.
- Our judgement: good for video features, promising for short plans, not shown for plans over minutes and for language.

Not everyone agrees with this balance, and some of the sharpest people in the field disagree with each other.

## References

1. Chen (2026). [Why JEPA and LeJEPA Can Fail at Every Global Optimum](https://arxiv.org/abs/2612.26987). De Melo Costa et al. (2026). [Drive vs. Decay](https://arxiv.org/abs/2610.02344). NeurIPS 2026.
2. Wang et al. (2026). [Temporal Straightening for Latent Planning](https://arxiv.org/abs/2603.12231). ICML 2026. [Value-Guided Action Planning with JEPA](https://arxiv.org/abs/2601.00844) (2026). Oved and Wolf (2026). [Short Hops, Long Plans](https://arxiv.org/abs/2612.11606).
3. Gögl and Yau (2026). [Var-JEPA](https://arxiv.org/abs/2603.20111). ICML 2026. Giakoumoglou et al. (2026). [S-JEPA](https://arxiv.org/abs/2611.09302). WACV 2027. Huang (2026). [MDN-VJEPA](https://arxiv.org/abs/2610.13956). Rice and Dudley (2026). [GP-JEPA](https://arxiv.org/abs/2612.36031).
4. Baur, Samek and Ma (2026). [Not All World Models Can Doubt](https://arxiv.org/abs/2611.34830).
5. Balestriero, LeCun and Varaku (2026). [Counterfactual World Models](https://arxiv.org/abs/2611.24778).
6. Alrasheed, Azam and Akhtar (2026). [The Planning Limits of Latent World Models](https://arxiv.org/abs/2609.39235). Zhang, Terver et al. (2026). [H-JEPA](https://arxiv.org/abs/2610.06805). Zhang et al. (2026). [Hierarchical Planning with Latent World Models](https://arxiv.org/abs/2604.03208), HWM. CoRL 2026.
7. Xie and Alanwar (2026). [Tracking Is Not Permanence](https://arxiv.org/abs/2610.07355). Zhang et al. (2026). [The Velocity Blind Spot](https://arxiv.org/abs/2610.04585).
8. Cornelissen, Leroux and Simoens (2026). [LaFree World Model](https://arxiv.org/abs/2612.51122). Zholus et al. (2026). [RoboJEPA](https://arxiv.org/abs/2610.10515).
9. Maes et al. (2026). [stable-worldmodel](https://arxiv.org/abs/2605.21800). He et al. (2026). [JEPA's Last Exam](https://arxiv.org/abs/2612.45727).

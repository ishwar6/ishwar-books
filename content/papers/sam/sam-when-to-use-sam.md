---
title: "When to Use SAM, and When Not"
description: "One click can mean the tyre, the wheel or the bicycle. We read what the authors say about many clicks, slow encoders, words and special fields, and measure how far a small encoder gets."
part: 6.2
covers: "§8 (Discussion), Conclusion"
date: 2026-10-17
tags: [sam, segmentation, limitations, sam-2, computer-vision]
---

You click on the tyre of a bicycle. Do you want the tyre, the wheel or the whole bicycle? SAM, a model that cuts out what you point at, can offer all three. If that helps you depends on your job: how exact must the edge be, and how fast?

Its authors end their paper with a discussion of what such a tool is for. **When is SAM the right tool, when do you need another one, and can you call it a foundation model at all?** We also test one of their remarks: how much do you lose with the small version?

## Foundation models, once more {§8}

> [!PAPER] · §8 · page 12
> [![The Foundation models paragraph of Section 8, with the definition trained on broad data at scale and adaptable to a wide range of downstream tasks, inherently limited scope, and the vast majority of its capabilities come from large-scale supervised training highlighted](/img/papers/sam/p6-foundation.png)](/img/papers/sam/p6-foundation.png)
>
> **What it says:** a foundation model is "trained on broad data at scale and are adaptable to a wide range of downstream tasks". SAM fits, but segmentation is "an inherently limited scope". Also, "the vast majority of its capabilities come from large-scale supervised training", not from self-supervised learning.
>
> **What it means:**
>
> A foundation model is one large model, trained once on broad data, that serves many jobs. Here the authors check SAM against the definition, and they add two careful notes.
>
> The first note is modesty. A language model can write, translate and answer questions. SAM only cuts objects out of pictures. It is a foundation for one floor of the building, not for the whole building.
>
> The second note is about how SAM learned. The usual story says that foundation models learn from raw data with no labels. SAM starts that way (with MAE, a game of hidden patches), but most of its skill comes from 1.1 billion masks with a correct answer. The [data engine](part-4-data-engine-and-sa-1b.md) made those labels cheap, so labelled training became possible at scale again.

> [!DEFINITION] Supervised and self-supervised learning
> In **supervised** learning, each training example comes with the correct answer, for example a photo and its mask. In **self-supervised** learning, the data makes its own questions, for example "fill in the hidden patches" (MAE). No person labels anything.

## Composition: SAM as a part of a bigger system {§8}

> [!PAPER] · §8 · page 12
> [![The Compositionality paragraph of Section 8, with make this kind of composition straightforward, reliable interface between SAM and other components, prompted with gaze points detected by a wearable device, and without need for additional training highlighted](/img/papers/sam/p6-composition.png)](/img/papers/sam/p6-composition.png)
>
> **What it says:** the goal is to "make this kind of composition straightforward with SAM". A valid mask for any prompt creates "a reliable interface between SAM and other components". For example, SAM can be "prompted with gaze points detected by a wearable device", and such systems work "without need for additional training".
>
> **What it means:**
>
> Think of a power socket. Any lamp, phone charger or kettle works with it, because the socket keeps one promise: the same voltage, the same shape. SAM's promise is "give me a point or a box, and I give you a valid mask". Any other program that can produce a point can use SAM.
>
> The gaze example shows this well. Smart glasses track where the wearer looks. That point goes to SAM as a prompt, and out comes the object the person looks at. Nobody trained SAM for glasses. The prompt is the only connection. [One model, many jobs](sam-one-model-many-jobs.md) explains how the task makes this possible.
>
> The paper gives a second example. A system called MCC builds a 3D shape from one photo with depth values, and SAM can cut out the object for it first.

<figure class="fig sketch"><svg viewBox="0 0 600 430" role="img" aria-label="A list of five jobs with a tool for each. One click and a good mask: SAM. The name of the thing: SAM plus a partner that knows names. A perfect edge after many clicks: a special tool. Live video: SAM 2. Cells or scans: a tool of that field."><text class="sk-t sk-b" x="166" y="32" font-size="20" text-anchor="middle">the job</text><text class="sk-t sk-b" x="473" y="32" font-size="20" text-anchor="middle">the tool</text><path class="sk-f0" d="M28 48L304 48Q316 48 316 60L316 98Q316 110 304 110L28 110Q16 110 16 98L16 60Q16 48 28 48Z"/><path class="sk-l0" d="M26.3 46.9 C84.7 49.8, 138.5 49.5, 302.7 46.9 M27.5 47.9 C123.7 50.5, 221.4 50.5, 303.9 47.4 M304 48 C311.1 46.6, 315.7 51.7, 316.5 61.7 M304.7 48.6 C314.4 47.5, 316.5 51.7, 316.7 62.2 M316 61.9 C316.6 73.6, 317.2 83.7, 315.6 100 M315.3 60.1 C315 70.7, 316.3 79.6, 316.4 98.9 M316 98 C314.6 105.7, 311.1 109.9, 302.7 112.2 M317.3 98.6 C314.9 104.7, 309.5 111, 301.7 107.7 M304.1 109.6 C204 112.3, 101.3 111, 29.7 111 M303.2 110.8 C237.5 109.1, 170 109.4, 28.8 109.8 M28 110 C21.6 111.8, 18 105.5, 14.3 96.6 M29.5 108.3 C20.5 112.1, 15 107.1, 18.3 99.2 M15.6 99.7 C18.1 83.7, 17.7 74.7, 16.4 61.3 M15.5 96.9 C15.3 83.2, 15.8 70.1, 16.3 60.6 M16 60 C16.7 53.7, 20.5 46.4, 29.3 46 M16.8 61.6 C17.5 51.3, 20.8 48.8, 29.6 49.7 M28 48 C28 48, 28 48, 28 48 M28 48 C28 48, 28 48, 28 48"/><text class="sk-t" x="166" y="85.8" font-size="20" text-anchor="middle">one click, a good mask</text><path class="sk-l3" d="M322.9 80.9 C328.2 78, 337.3 78.9, 355.6 80.3 M321.8 78 C335.2 78.3, 346.9 79.8, 356.4 77.9"/><path class="sk-l3" d="M355.9 79.3 C354.2 79.7, 351.2 81.8, 345.2 85.5 M356.1 79.1 C351.6 81.4, 347.6 84.3, 345.2 86"/><path class="sk-l3" d="M355.4 78.9 C353.3 78.2, 351.7 76.5, 344.1 73 M356.2 78.9 C353.4 77.2, 351.2 75.9, 344.5 72.5"/><path class="sk-f3" d="M374 48L572 48Q584 48 584 60L584 98Q584 110 572 110L374 110Q362 110 362 98L362 60Q362 48 374 48Z"/><path class="sk-l3" d="M375.6 46.5 C414.1 48.3, 455.2 48.5, 571.2 48.3 M375 49 C421.4 47.1, 468.1 46.8, 571.6 48.3 M572 48 C581.1 49, 584.8 52.1, 586 62 M573.7 47.7 C578 49.3, 582.6 50.7, 586.5 59.1 M585.2 59.8 C584.3 69.7, 583.3 78.9, 585.9 99.9 M585 60.8 C584.4 70.7, 584.2 81.6, 583.3 97.2 M584 98 C581.9 108, 581.7 109.8, 571.2 110.9 M584.7 99 C582.3 106.1, 581.1 112.4, 573.4 110 M570.4 108.6 C518.5 114.3, 470.6 113.5, 376.2 108.8 M572.9 111 C495.7 111.1, 421 110.2, 373.3 110.3 M374 110 C365.4 108.5, 363.9 107.7, 360 98.9 M375.7 108.6 C368.2 108.9, 359.7 106.3, 359.8 99.8 M361.9 100 C361 83.4, 361 69.7, 364 58.9 M362.2 97.2 C361.5 90.7, 361.6 81.8, 362.8 59.7 M362 60 C360 51.5, 366.2 49.2, 373.5 49.2 M360.1 58.8 C362.9 51.6, 365.1 49.3, 374.3 45.7 M374 48 C374 48, 374 48, 374 48 M374 48 C374 48, 374 48, 374 48"/><text class="sk-t sk-b" x="473" y="85.8" font-size="20" text-anchor="middle">SAM</text><path class="sk-f0" d="M28 124L304 124Q316 124 316 136L316 174Q316 186 304 186L28 186Q16 186 16 174L16 136Q16 124 28 124Z"/><path class="sk-l0" d="M28.2 125.3 C81.7 125.6, 137.8 126.7, 304.4 122.9 M27.3 124.1 C99 124.1, 169.5 123.4, 304 124 M304 124 C311.4 124.5, 317.1 127.1, 314 134.8 M304.8 123.4 C311.5 122, 318 127.8, 313.9 134.3 M317.5 136.4 C314.2 149.3, 314 165.1, 316.3 175.9 M315.8 137 C316.5 144.8, 316.5 153.7, 316.2 174.4 M316 174 C315.9 182.4, 313.2 188, 303.3 184.4 M316.6 172.9 C316.6 183.7, 310.3 187.4, 302.5 185.3 M304.9 185.6 C227 186.9, 149.4 185.6, 29.7 185.5 M304.2 186.7 C244.1 186.1, 184.6 186.4, 28.4 186.3 M28 186 C19.9 186.9, 17.9 182.1, 17.2 174.4 M26.5 184.6 C17.6 184.1, 14.6 182.1, 15.2 173.5 M14.9 172.8 C17.3 159, 14.1 146.1, 13.9 135.4 M16.9 173.9 C15.1 162.9, 16.2 149.4, 16.4 136.5 M16 136 C14.4 128.1, 21.3 125.9, 29.3 122.7 M14.6 134 C16.8 126.4, 22.5 122.9, 26.7 124.4 M28 124 C28 124, 28 124, 28 124 M28 124 C28 124, 28 124, 28 124"/><text class="sk-t" x="166" y="161.8" font-size="20" text-anchor="middle">masks with names</text><path class="sk-l4" d="M321.1 155.6 C328.6 153.7, 336.4 156.4, 357.9 156.2 M321.5 154.4 C331.1 155.8, 339.9 154.3, 356.5 154.8"/><path class="sk-l4" d="M355.2 154.8 C354.3 155.7, 350.8 158.4, 344.4 161.5 M356 155.3 C352.3 157.1, 349.4 159.1, 345.2 161.5"/><path class="sk-l4" d="M356.3 154.4 C353.5 154.1, 351.4 151.5, 344.9 149 M356.1 155 C352.6 153, 348.6 150.6, 344.6 148"/><path class="sk-f4" d="M374 124L572 124Q584 124 584 136L584 174Q584 186 572 186L374 186Q362 186 362 174L362 136Q362 124 374 124Z"/><path class="sk-l4" d="M373.7 125.6 C414.6 124, 454.4 121.5, 573.4 124.3 M374.7 123.2 C441.7 124.3, 509.7 125.2, 571.7 122.9 M572 124 C581.4 122.4, 581.8 127.5, 583.6 135.1 M573.9 122.5 C580.1 123.9, 584.1 126.9, 583.7 136.3 M582.3 134.3 C582.9 145.4, 585.5 155.9, 582.2 175.8 M583.4 135.5 C582.7 144.9, 583.4 153.5, 583.1 174.9 M584 174 C583.1 180.3, 579.4 187.9, 571.8 187.5 M584.1 173.3 C584 180.1, 581.9 183.7, 574.3 187.5 M571.4 184.6 C495.5 189, 423.1 188.2, 376.1 187.3 M572.1 186.9 C502.2 188, 431.2 187, 372.9 187 M374 186 C368.1 188, 363.8 179.9, 362.9 172.4 M372.7 184.9 C365.3 186.1, 364.3 181.3, 361.8 174.2 M361.3 173.2 C360.3 158.8, 361.8 145.5, 361.4 137.4 M361.3 174.2 C361.3 160.6, 362.1 145.8, 362.9 135.6 M362 136 C362 125.9, 366.9 124.4, 373.5 125.9 M362.3 135.6 C362.2 126.8, 366.8 123.4, 376.5 125.4 M374 124 C374 124, 374 124, 374 124 M374 124 C374 124, 374 124, 374 124"/><text class="sk-t sk-b" x="473" y="161.8" font-size="20" text-anchor="middle">SAM + a partner</text><path class="sk-f0" d="M28 200L304 200Q316 200 316 212L316 250Q316 262 304 262L28 262Q16 262 16 250L16 212Q16 200 28 200Z"/><path class="sk-l0" d="M26.8 200.3 C82 201.4, 137.1 200.4, 302.7 198.9 M28.8 200.4 C127.7 201.7, 227.9 202, 304.1 200.7 M304 200 C311.7 197.9, 314.1 202.5, 315.9 212.3 M305 198.3 C313.5 201.6, 314.4 203.9, 316.1 211.5 M314.6 210.9 C317.2 221.8, 316.2 226.9, 317 251.8 M316.4 211.7 C315.8 226.6, 316.7 243, 316 249.9 M316 250 C317.1 259.1, 311 261.7, 303.9 261 M315.9 251.6 C318.4 257.7, 311 263.8, 303.4 262.9 M302.4 261.6 C250 261.5, 194.1 260.2, 29.6 263.4 M303.6 262.7 C197.2 263.2, 90.4 263.4, 28.1 262.8 M28 262 C18.2 262, 17.7 258.7, 15.7 247.9 M27.9 261 C19.7 261.3, 14.2 257.1, 17.2 247.8 M14.3 250.3 C16.5 238.8, 14.9 221.9, 15.8 213.9 M16 250.8 C15.8 240.4, 15.5 228.6, 16.4 212.5 M16 212 C16.5 202.5, 22 201.1, 29.3 199.4 M16.7 210.9 C16.1 201.6, 19.1 202, 28.9 199.2 M28 200 C28 200, 28 200, 28 200 M28 200 C28 200, 28 200, 28 200"/><text class="sk-t" x="166" y="237.8" font-size="20" text-anchor="middle">many clicks, exact edge</text><path class="sk-l2" d="M323.6 230.3 C329.1 229.5, 335.5 229.5, 355.7 232.2 M321.3 230.7 C336.1 230.3, 348.7 230, 356.6 231.6"/><path class="sk-l2" d="M356.1 230.3 C354.5 231.6, 352.1 233.3, 345.2 237.5 M355.9 230.6 C353.8 232.2, 351.3 234, 345.2 237.8"/><path class="sk-l2" d="M355.7 231.5 C353.6 230.1, 351.1 228, 344.1 225 M356 231.1 C353.4 229.2, 351.2 227.9, 344.6 224.3"/><path class="sk-f2" d="M374 200L572 200Q584 200 584 212L584 250Q584 262 572 262L374 262Q362 262 362 250L362 212Q362 200 374 200Z"/><path class="sk-l2" d="M371.8 200.3 C415 199.8, 453.5 199, 571.3 200.3 M374.4 199.5 C422.3 201.4, 472.2 201.5, 571.8 199.8 M572 200 C581.7 200.3, 583.2 203, 585.5 212.7 M574 201.8 C582.2 198.4, 585.5 203, 586 213.5 M583.9 213.3 C584.9 225.6, 582.3 237.4, 582.9 251.7 M584 212.4 C584.2 219, 583.6 227.5, 582.9 250.4 M584 250 C584.3 257, 581.6 261.6, 572.4 264.2 M583.4 251.9 C585.7 259.1, 577.6 260.1, 570.1 260.1 M572.5 260.5 C512.2 263.7, 454.8 263, 376.1 261.4 M571.2 262.8 C506.4 259.5, 443.7 258.5, 374.7 261.4 M374 262 C366.4 263.1, 363.6 256.5, 361.4 250.2 M374.1 261.3 C367.5 263.2, 364 256.3, 363.8 248.5 M360.7 250.7 C363.9 234.2, 362.7 221.3, 363.3 211.5 M362.7 248.9 C361 238.1, 362.5 227.2, 362.9 211.5 M362 212 C364.1 204.7, 367.6 199.5, 373.5 198.3 M360 212.4 C361.5 201.9, 368.4 197.5, 373.6 200.1 M374 200 C374 200, 374 200, 374 200 M374 200 C374 200, 374 200, 374 200"/><text class="sk-t sk-b" x="473" y="237.8" font-size="20" text-anchor="middle">a special tool</text><path class="sk-f0" d="M28 276L304 276Q316 276 316 288L316 326Q316 338 304 338L28 338Q16 338 16 326L16 288Q16 276 28 276Z"/><path class="sk-l0" d="M28.7 275.3 C82.3 277.2, 139.9 277.5, 304.5 274.8 M28.6 276.7 C103 275.4, 177.7 274.9, 304.2 275.6 M304 276 C312 275.8, 315.5 278, 317.9 289.9 M305.2 277.5 C310.6 276.1, 315.8 280, 318.4 288.7 M316.2 289.9 C314.8 297.6, 317.4 308.4, 317.6 327.7 M317 288.5 C317.3 300.7, 316.9 314.9, 315.8 325.5 M316 326 C313.9 335.8, 313.1 339.8, 304.5 337.6 M315.2 325.8 C315 331.7, 311.8 340.2, 304.2 340.4 M303.2 337.5 C214.4 341.7, 128.4 340.4, 29.6 337.9 M304.6 338.6 C203.8 336.3, 105 336.5, 27.8 337.6 M28 338 C20.9 337.1, 17.6 335.3, 14.2 325.7 M29.3 337.4 C21.9 338.4, 13.9 332, 14.2 327.2 M18.1 327.9 C15.8 314.2, 15.7 297.6, 17.7 288 M15.2 325.5 C15.6 317.9, 15.9 310, 16.5 288.4 M16 288 C14.1 281.2, 18.3 276.2, 29.2 276.2 M14.4 287.7 C15.4 281.8, 20.7 276.1, 26 273.9 M28 276 C28 276, 28 276, 28 276 M28 276 C28 276, 28 276, 28 276"/><text class="sk-t" x="166" y="313.8" font-size="20" text-anchor="middle">live video</text><path class="sk-l2" d="M321.7 305 C329.5 305.3, 334.6 306.9, 357.9 308.1 M321 307.1 C332 307.8, 341.8 306.6, 356.7 306.2"/><path class="sk-l2" d="M355.4 307.4 C353.1 309.1, 351.7 309.9, 344.5 313.5 M355.8 306.7 C352.3 309.2, 348.7 311.5, 344.5 313.3"/><path class="sk-l2" d="M356.6 307 C353.8 306, 352.4 304.5, 344.9 301 M355.9 307.2 C352.7 305, 348.6 302.6, 344.7 300.6"/><path class="sk-f2" d="M374 276L572 276Q584 276 584 288L584 326Q584 338 572 338L374 338Q362 338 362 326L362 288Q362 276 374 276Z"/><path class="sk-l2" d="M374.3 275 C415.5 275.6, 452.6 276.4, 573.5 276.2 M374.1 275.9 C444.8 275.6, 513.8 274.7, 571.9 276.6 M572 276 C582 278.1, 584.6 278.4, 583 290.2 M574.2 276.6 C579.2 278, 581.9 279.1, 583.2 285.7 M585.4 287.8 C583.5 301.3, 584.5 314.4, 583.5 327.6 M584.5 287 C583.5 303, 583.8 316.8, 584.9 326 M584 326 C585.6 333.7, 579.3 339.8, 573 336.4 M582.7 326.2 C582.4 333.1, 578.3 336.5, 570.9 337.7 M573.5 336.5 C528.9 338.5, 486.5 337.7, 376.1 339.8 M572.5 338.8 C512.9 336.4, 453.9 337.5, 374.3 338 M374 338 C364.7 338.2, 363.5 333.1, 359.9 328 M375.5 337.6 C364.6 340.3, 363.6 336.3, 360.8 327.8 M360.1 323.8 C363.1 317.1, 363.5 312.3, 360.8 290 M361.9 325.9 C363 315.7, 362.9 306.5, 363 287.5 M362 288 C361.8 279.1, 363.9 274.7, 373.5 275 M362.2 289.3 C360.8 282.1, 365 276.6, 375.8 274.9 M374 276 C374 276, 374 276, 374 276 M374 276 C374 276, 374 276, 374 276"/><text class="sk-t sk-b" x="473" y="313.8" font-size="20" text-anchor="middle">SAM 2</text><path class="sk-f0" d="M28 352L304 352Q316 352 316 364L316 402Q316 414 304 414L28 414Q16 414 16 402L16 364Q16 352 28 352Z"/><path class="sk-l0" d="M27.3 350.3 C82.7 353, 139.2 354.6, 302.8 350.8 M28.4 351.3 C131.8 352.9, 236.1 353.5, 304.3 352.3 M304 352 C312.3 353.6, 316.8 357.8, 315.4 363 M305.3 352.4 C312.7 350.7, 317.3 356.1, 315.6 366 M317.7 364.4 C317.8 377.7, 315.1 385.4, 313.9 403.6 M315.3 363.2 C315.6 377.1, 316.2 389, 315.6 401 M316 402 C315.2 408.1, 310.9 413.5, 305.2 414.3 M314.6 400.1 C316.8 410.7, 312.5 411.5, 305.1 413 M304 413.5 C237.3 416.3, 173.1 415, 29.6 412.4 M303.9 414.6 C212.1 413.3, 119.5 413.5, 27.5 414.1 M28 414 C19.2 412.3, 17.5 411.9, 17.1 403.5 M26.2 413.7 C19 415.5, 13.5 412.1, 16.2 401.5 M17.4 401 C15 389.6, 16.6 373.4, 15.2 362.1 M16.6 402.5 C15.4 387.8, 16.3 374, 16.6 364.4 M16 364 C16.2 355.6, 19 351.4, 29.2 352.9 M16.6 364.6 C14.6 356.9, 22.4 350.2, 28.2 353.6 M28 352 C28 352, 28 352, 28 352 M28 352 C28 352, 28 352, 28 352"/><text class="sk-t" x="166" y="389.8" font-size="20" text-anchor="middle">cells, scans</text><path class="sk-l2" d="M319.8 384.1 C330 381.1, 333.8 384.4, 355.8 384.1 M322.9 383.4 C334.8 383.2, 348.4 383.2, 356.8 383.1"/><path class="sk-l2" d="M356.3 383 C353.3 385, 351.4 386.4, 345.2 389.5 M355.7 382.9 C353.8 384.4, 351.3 385.6, 344.5 389.6"/><path class="sk-l2" d="M355.9 382.6 C353.9 381.9, 352 379.5, 344.2 377 M355.8 383.4 C353.4 381.2, 350.5 379.9, 344.7 376.1"/><path class="sk-f2" d="M374 352L572 352Q584 352 584 364L584 402Q584 414 572 414L374 414Q362 414 362 402L362 364Q362 352 374 352Z"/><path class="sk-l2" d="M372.4 354.1 C411.5 351.3, 451.8 349.5, 571.3 352.2 M373.9 352.2 C425.4 352.8, 478.5 353.1, 572 351.3 M572 352 C578 351.6, 585.9 353.9, 584.9 363.3 M570 351.5 C581.3 352.5, 583.4 355.2, 585.4 362.9 M582.5 362.3 C585.5 373.8, 585.6 380.6, 584.2 403.5 M582.9 363.9 C585 377.1, 584.1 388.7, 584.7 401.5 M584 402 C582.4 410.4, 581.5 413.5, 573.7 413 M582 400.5 C584.1 412.1, 579.1 412.8, 571.8 415.3 M570.2 412.5 C505.9 414, 439.1 417.7, 376.1 413.9 M571.6 414.7 C517.1 413.2, 464.2 414.3, 373.9 414.7 M374 414 C367.4 413.3, 363.4 409.7, 362.8 401.5 M372.5 414 C366.7 412.4, 363.2 411.3, 362.8 402.2 M363.8 401.3 C362.3 392.5, 359.9 383.6, 362.7 364.1 M361 402.8 C362.7 393.2, 361.1 385.7, 363 363.4 M362 364 C363.9 357.8, 364.7 349.8, 373.4 351.8 M359.9 366.1 C360.1 357.3, 366.7 350.7, 372.9 349.6 M374 352 C374 352, 374 352, 374 352 M374 352 C374 352, 374 352, 374 352"/><text class="sk-t sk-b" x="473" y="389.8" font-size="20" text-anchor="middle">a field tool</text></svg><figcaption>Which tool for which job? If something can point at the object and a good mask is enough, SAM fits. Each other answer needs a partner or another tool.</figcaption></figure>

## Many clicks, and the heavy encoder {§8}

> [!PAPER] · §8 · page 12
> [![The middle of the Limitations paragraph: dedicated interactive methods outperform SAM when many points are provided; SAM is designed for generality and breadth of use rather than high IoU interactive segmentation](/img/papers/sam/p6-limits-2.png)](/img/papers/sam/p6-limits-2.png)
>
> **What it says:** "we expect dedicated interactive segmentation methods to outperform SAM when many points are provided". SAM "is designed for generality and breadth of use rather than high IoU interactive segmentation".
>
> **What it means:**
>
> SAM is a pocket knife: it cuts many things well enough, the first time. A tool built for one job, such as the SimpleClick model the paper cites, is a scalpel. The authors *expect* the scalpel to win after many careful clicks.
>
> Figure 9 of the paper fits this only in part ([our version](sam-our-own-test.md)). As the points go from 1 to 9, "the gap between methods decreases", and at 9 they are about equal. [The coarse grid of the decoder](part-6-impact-and-summary.md) may be part of the reason. More clicks cannot add detail that the 256 × 256 grid does not have.

> [!PAPER] · §8 · page 12
> [![The sentence: SAM can process prompts in real-time, but nevertheless SAM's overall performance is not real-time when using a heavy image encoder](/img/papers/sam/p6-limits-3.png)](/img/papers/sam/p6-limits-3.png)
>
> **What it says:** "SAM can process prompts in real-time, but nevertheless SAM's overall performance is not real-time when using a heavy image encoder."
>
> **What it means:**
>
> The speed of SAM is [amortized](sam-slow-once-fast-per-click.md): a slow encoder once per picture, then a fast decoder per click. That works for one photo and many clicks. It fails for video, where every frame is a new picture, and for a phone, which cannot run 637 million weights quickly.

Our script counted the weights of the two released models:

```text
ViT-H: 641,090,864 weights, of which image encoder 637,026,048, prompt encoder + mask decoder 4,064,816
ViT-B: 93,735,728 weights, of which image encoder 89,670,912, prompt encoder + mask decoder 4,064,816
ViT-H has 7.1 x the encoder weights of ViT-B
```

The decoder is the same size in both. Only the encoder changes. So does the small encoder give the same masks? We compared ViT-B with ViT-H on the same 256 clicks per photo, with ViT-H's top mask as the reference:

```text
bike, ViT-B top mask: 256 prompts, mean IoU with the ViT-H top mask 0.753, median 0.915, 54% above 0.9, 18% below 0.5
bike, closest of 3 ViT-B masks: 256 prompts, mean IoU with the ViT-H top mask 0.884, median 0.944, 69% above 0.9, 5% below 0.5
cats, ViT-B top mask: 256 prompts, mean IoU with the ViT-H top mask 0.810, median 0.936, 58% above 0.9, 11% below 0.5
```

The median is high: the typical click gets nearly the same mask. The mean is lower, because 18% of the bicycle clicks get a very different mask.

Is that failure or ambiguity? We took, from ViT-B's three masks, the one that is closest to ViT-H's answer. Then only 5% stay below 0.5. So the small model often finds the same object too, but ranks another one first. This test compares two models. It does not say which of them is right.

Figure 13 of the paper shows [the same question on 23 datasets](sam-what-matters-most.md): ViT-H gains a lot over ViT-B, but little over ViT-L. Its caption adds that "smaller image encoders may be preferred in certain settings". Those settings are the phone and the video, and two later papers took them up.

## Text, semantics and special domains {§8}

> [!PAPER] · §8 · page 12
> [![The end of the Limitations paragraph: the text-to-mask task is exploratory and not entirely robust; it is unclear how to design simple prompts that implement semantic and panoptic segmentation; domain-specific tools are expected to outperform SAM in their domains](/img/papers/sam/p6-limits-4.png)](/img/papers/sam/p6-limits-4.png)
>
> **What it says:** the text-to-mask work "is exploratory and not entirely robust". "It is unclear how to design simple prompts that implement semantic and panoptic segmentation." And there are "domain-specific tools", such as a tool for microscopy, "that we expect to outperform SAM in their respective domains".
>
> **What it means:**
>
> Three more limits. The text prompt worked as [a proof of concept](sam-boxes-and-words.md), and it was not released. Semantic segmentation needs a class name for every pixel, but SAM never names anything: a prompt asks for "the thing here", not "all the sky".
>
> The last limit is the honest one for science. A tool trained for years on cell pictures knows things about cells that SA-1B never showed. SAM is a generalist, and a generalist loses to a specialist on the specialist's home ground.

> [!DEFINITION] Panoptic segmentation
> Semantic and instance segmentation together. Every pixel gets a class, and each countable object ("thing") also gets its own mask. The sky and the road get one region each; each car gets its own mask.

## The conclusion {§8}

> [!PAPER] · §8 · page 12
> [![The Conclusion paragraph: an attempt to lift image segmentation into the era of foundation models; a new task (promptable segmentation), model (SAM), and dataset (SA-1B); whether SAM achieves the status of a foundation model remains to be seen by how it is used in the community](/img/papers/sam/p6-conclusion.png)](/img/papers/sam/p6-conclusion.png)
>
> **What it says:** the project "is an attempt to lift image segmentation into the era of foundation models". Its contributions are "a new task (promptable segmentation), model (SAM), and dataset (SA-1B)". Whether SAM becomes a foundation model "remains to be seen by how it is used in the community".
>
> **What it means:**
>
> The authors do not claim victory. A foundation model is defined by what others build on it. When the paper came out, that use still lay ahead, so they leave the question open. The test is the use, not the score.
>
> So the fair test is to look at what came next. [Five papers after SAM](sam-five-papers-after-sam.md) does that.

> [!TAKEAWAYS] Key takeaways
> - **SAM has a limited scope.** It does one thing, cutting out, for many uses. The authors leave open if it will become a true foundation model.
> - **Most of its skill comes from labels:** 1.1 billion masks, not self-supervised learning.
> - **Use it** when a click, a box or another program can say which object you want. A good mask now must be worth more than a perfect one later.
> - **Use something else** for very exact masks after many clicks, for names of things, for special fields, and for live video.
> - **A small encoder often finds the same object.** ViT-B and ViT-H agree with a median IoU of 0.915 on our bicycle photo, but the mean is only 0.753.

## Check yourself

<details>
<summary>ViT-B agrees with ViT-H at a median of 0.915 but a mean of 0.753. What does the gap tell you?</summary>

Most clicks give nearly the same mask, and a few give a very different one. Those few pull the mean down. Often the small model chose another level, such as the part in place of the whole.

</details>

<details>
<summary>Why is SAM not real-time for video, although a click takes milliseconds?</summary>

Each frame is a new picture, so the slow encoder must run again for each one. The cost is never shared.

</details>

<details>
<summary>You need the area of every road in a city from the air, with the label "road". Is SAM enough?</summary>

No. SAM gives masks with no names. You need a partner that knows roads, or a tool for that field. SAM can draw the edges once somebody points.

</details>

## Try it yourself

Write down three jobs: one from your work, one from a hobby and one from the news. For each one, answer three questions. Who gives the prompt? Does the mask need a name? Is a small error at the edge a problem? If the answers are "a program or a person, no, no", SAM fits.

**Next:** [Five papers after SAM](sam-five-papers-after-sam.md) shows who took up these limits, and how.


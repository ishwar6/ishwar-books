---
title: "Practice Tasks for Agents: 85,267 Small Exams"
description: "Where did DeepSeek find 85,267 practice tasks? And how does a machine throw out easy questions and broken coding exercises?"
part: 9.1
covers: "§3.2.3, Table 1: search, code and code interpreter agents"
date: 2027-01-01
tags: [deepseek, agents, reinforcement-learning, swe-bench, llm]
---

A driving school needs two things. It needs roads to practise on, and an examiner who can say "passed" or "failed". With good roads and a careless examiner, people learn bad driving and get a licence for it.

[Part 8](part-8-thinking-with-tools.md) got the model ready to practise with tools. Now it needs roads and examiners: thousands of tasks, each with a check that runs without a human.

There are two different checks on this page. Keep them apart:

- **Before practice, we check the exercise.** Is the question fair, and can we recognise a right answer?
- **During practice, we check the model's answer.** Did it solve the exercise?

## Real tools, collected questions {§3.2.3}

> [!PAPER] · §3.2.3 · page 10
> [![Real tools, but prompts from the Internet or made by a model](/img/papers/deepseek-v32/p9-real-and-made.png)](/img/papers/deepseek-v32/p9-real-and-made.png)
>
> **What it says:** For search, code and code interpretation "we employ real-world tools". The prompts are "either extracted from Internet sources or synthetically generated, rather than obtained from actual user interactions".
>
> **What it means:**
>
> The **environment** is the place where the model works, with its tools. The **prompt** is the question. Each of the two can be real or made up. The examiner is the third thing that a task needs.
>
> The last words are an honest limit. The questions were not collected from real use of the product. They were found on the Internet or written by a model.

> [!PAPER] · Table 1 · page 10
> [![Table 1: number of tasks, environment and prompt source for four agents](/img/papers/deepseek-v32/p9-table1.png)](/img/papers/deepseek-v32/p9-table1.png)
>
> **What it says:** Code agent 24667, search agent 50275, general agent 4417, code interpreter 5908.
>
> **What it means:**
>
> Add them up: $$24{,}667 + 50{,}275 + 4{,}417 + 5{,}908 = 85{,}267$$. This is the "85,000 complex prompts" of the introduction.
>
> Only one row is made up on both sides: the general agent. It is the smallest pile, 5.2% of all tasks. It is also the one that the paper explains most, and the [next page](v32-trip-planning-task.md) builds one.

<figure class="fig"><svg viewBox="0 0 720 212" role="img" aria-label="Bars of Table 1: search 50,275, code 24,667, code interpreter 5,908, general agent 4,417."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">85,267 practice tasks</text><text class="t-note" x="140.0" y="64.0" text-anchor="end">search</text><path class="s1" d="M150,46H546.0Q550.0,46 550.0,50V68Q550.0,72 546.0,72H150Z"/><text class="t-strong" x="558.0" y="64.0" text-anchor="start">50,275  (59.0%)</text><text class="t-note" x="140.0" y="104.0" text-anchor="end">code</text><path class="s2" d="M150,86H342.25658876181Q346.25658876181,86 346.25658876181,90V108Q346.25658876181,112 342.25658876181,112H150Z"/><text class="t-strong" x="354.3" y="104.0" text-anchor="start">24,667  (28.9%)</text><text class="t-note" x="140.0" y="144.0" text-anchor="end">code interpreter</text><path class="s3" d="M150,126H193.00546991546494Q197.00546991546494,126 197.00546991546494,130V148Q197.00546991546494,152 193.00546991546494,152H150Z"/><text class="t-strong" x="205.0" y="144.0" text-anchor="start">5,908  (6.9%)</text><text class="t-note" x="140.0" y="184.0" text-anchor="end">general</text><path class="s4" d="M150,166H181.14271506713078Q185.14271506713078,166 185.14271506713078,170V188Q185.14271506713078,192 181.14271506713078,192H150Z"/><text class="t-strong" x="193.1" y="184.0" text-anchor="start">4,417  (5.2%)</text></svg><figcaption>More than half of the tasks are web search. This counts tasks. The paper does not say how often each kind was practised.</figcaption></figure>

Now take the piles one by one. In each, look for the same thing: **who is the examiner, and how are bad tasks thrown out?**

## Search: a question that everybody missed

> [!PAPER] · §3.2.3, Search Agent · page 10
> [![The pipeline that makes search questions](/img/papers/deepseek-v32/p9-search.png)](/img/papers/deepseek-v32/p9-search.png)
>
> **What it says:** They start from "long-tail entities". In the end they keep "only samples where the ground-truth is correct and all candidates are verifiably incorrect".
>
> **What it means:**
>
> A "long-tail entity" is a thing that few pages mention: a small museum, a forgotten engineer. The model probably cannot answer from memory, so it is pushed to search. "Ground truth" is the answer that the question writer wrote down.

Say that the rare thing is the teapot museum in a village called Oldbrook. (We invent this example.)

1. **Write.** One agent explores the museum with a search tool and writes: "In which year did the founder of the Oldbrook teapot museum sell his bakery?" It also writes the answer, 1931.
2. **Try.** Several other agents answer. They differ on purpose: other versions of the model, other instructions.
3. **Check.** One more agent does its own searches, several times. It checks the written answer and every try. Is 1931 right? Is every try wrong?
4. **Keep or throw away.** Only "right answer, all tries wrong" stays.

<figure class="fig sketch"><svg viewBox="0 0 600 440" role="img" aria-label="The search question pipeline. A rare thing becomes a question with an answer. Several agents try to answer. A checker keeps the question only if the written answer is right and every try is wrong."><path class="sk-f1" d="M28 20L254 20Q266 20 266 32L266 84Q266 96 254 96L28 96Q16 96 16 84L16 32Q16 20 28 20Z"/><path class="sk-l1" d="M26.1 18.8 C74.9 21.6, 118.5 21.4, 252.5 18.8 M27.5 19.9 C106.1 22.2, 186.5 22.2, 253.9 19.3 M254 20 C261.1 18.6, 265.7 23.7, 266.5 33.7 M254.7 20.6 C264.4 19.5, 266.5 23.7, 266.7 34.2 M266 33.9 C266.7 49.9, 267.3 64.3, 265.6 86 M265.3 32.1 C264.9 46.4, 266.1 59.2, 266.4 84.9 M266 84 C264.6 91.7, 261.1 95.9, 252.7 98.2 M267.3 84.6 C264.9 90.7, 259.5 97, 251.7 93.7 M254.1 95.6 C172.4 98.2, 87.7 96.7, 29.9 97.1 M253.1 96.9 C199.6 95.2, 144.2 95.5, 28.8 95.8 M28 96 C21.6 97.8, 18 91.5, 14.3 82.6 M29.5 94.3 C20.5 98.1, 15 93.1, 18.3 85.2 M15.6 85.7 C18.1 65, 17.7 51.4, 16.4 33.3 M15.5 82.9 C15.2 64, 15.7 45.8, 16.3 32.6 M16 32 C16.7 25.7, 20.5 18.4, 29.3 18 M16.8 33.6 C17.5 23.3, 20.8 20.8, 29.6 21.7 M28 20 C28 20, 28 20, 28 20 M28 20 C28 20, 28 20, 28 20"/><text class="sk-t sk-b" x="141" y="52" font-size="20" text-anchor="middle">a rare thing</text><text class="sk-t" x="141" y="77.6" font-size="20" text-anchor="middle">found on the web</text><path class="sk-l1 sk-thick" d="M272.9 59.9 C282.2 56.8, 295.3 57.7, 325.6 59.3 M271.8 57 C292.6 57.1, 311.7 58.7, 326.4 56.9"/><path class="sk-l1" d="M325.9 58.3 C324.2 58.7, 321.2 60.8, 315.2 64.5 M326.1 58.1 C321.6 60.4, 317.6 63.3, 315.2 65"/><path class="sk-l1" d="M325.4 57.9 C323.3 57.2, 321.7 55.5, 314.1 52 M326.2 57.9 C323.4 56.2, 321.2 54.9, 314.5 51.5"/><path class="sk-f1" d="M346 20L572 20Q584 20 584 32L584 84Q584 96 572 96L346 96Q334 96 334 84L334 32Q334 20 346 20Z"/><path class="sk-l1" d="M347.3 18.7 C391.7 20.2, 438.2 20.3, 571.3 20.3 M346.8 20.9 C399.9 19, 453.1 18.7, 571.6 20.3 M572 20 C581.1 21, 584.8 24.1, 586 34 M573.7 19.7 C578 21.3, 582.6 22.7, 586.5 31.1 M585.2 31.8 C584.1 44.9, 583.2 57.2, 585.9 85.9 M585 32.8 C584.5 46.6, 584.3 61.4, 583.3 83.2 M584 84 C581.9 94, 581.7 95.8, 571.2 96.9 M584.7 85 C582.3 92.1, 581.1 98.4, 573.4 96 M570.6 94.8 C511.5 100, 455.9 99.3, 347.8 95 M572.8 96.8 C485.2 97, 399.7 96.2, 345.4 96.3 M346 96 C337.4 94.5, 335.9 93.7, 332 84.9 M347.7 94.6 C340.2 94.9, 331.7 92.3, 331.8 85.8 M333.9 86 C333.1 64.1, 333.1 45.1, 336 30.9 M334.2 83.2 C333.6 73.8, 333.8 62, 334.8 31.7 M334 32 C332 23.5, 338.2 21.2, 345.5 21.2 M332.1 30.8 C334.9 23.6, 337.1 21.3, 346.3 17.7 M346 20 C346 20, 346 20, 346 20 M346 20 C346 20, 346 20, 346 20"/><text class="sk-t sk-b" x="459" y="52" font-size="20" text-anchor="middle">question + answer</text><text class="sk-t" x="459" y="77.6" font-size="20" text-anchor="middle">written by an agent</text><path class="sk-l1 sk-thick" d="M460.3 103.7 C457.5 109.6, 458.7 118.6, 460.5 138.6 M459.1 102.2 C460.4 112.6, 460.2 121.4, 460 140"/><path class="sk-l1" d="M459.7 140.2 C458.7 137.5, 457.7 136.2, 454 129.3 M459.8 139.8 C458.1 137.1, 456 133.5, 453.5 128.8"/><path class="sk-l1" d="M459.2 139.8 C462 137.1, 462 136.2, 466.3 128.7 M460 140.3 C461.7 136.9, 464.1 133.5, 467 128.7"/><path class="sk-f2" d="M28 148L134 148Q146 148 146 160L146 184Q146 196 134 196L28 196Q16 196 16 184L16 160Q16 148 28 148Z"/><path class="sk-l2" d="M28.9 146.3 C48.3 150.9, 70 147.2, 134.1 150.1 M28.3 148 C62.6 147.6, 95.1 147, 133.2 147.2 M134 148 C140.7 147, 147.9 152.5, 145.2 158 M132.3 146.7 C140.7 146.1, 147.8 149.8, 145.2 161.1 M144 162.2 C146.9 168.5, 144.4 175.2, 145.8 185.8 M146.6 159.3 C146.6 166.7, 147.2 173.2, 146.5 183.7 M146 184 C147.5 191.9, 141.9 195.7, 133.7 195.7 M146.2 185.4 C143.6 193.5, 141.7 194.6, 134.1 198.2 M135 198.1 C95.5 193.4, 58.8 193.5, 30.1 196.8 M134.7 196.9 C100.2 196.3, 66.2 196.2, 27.9 196.8 M28 196 C21.5 195.5, 17.8 191.6, 18.1 182.9 M30 194.9 C18.9 196.8, 17.4 191.5, 14.4 186.5 M16.3 182 C16.3 179.9, 16.7 172.3, 15.1 160.9 M16.8 183.5 C16.9 177.9, 16.6 171.3, 15.1 160.9 M16 160 C15.6 153.7, 19.9 147.7, 30.1 148 M15.8 160.3 C16.4 152, 22.5 149.8, 27 146.7 M28 148 C28 148, 28 148, 28 148 M28 148 C28 148, 28 148, 28 148"/><text class="sk-t" x="81" y="178.8" font-size="20" text-anchor="middle">try 1</text><path class="sk-lbad sk-thick" d="M71.7 212.6 C76.5 215.2, 80.3 216.3, 91.4 229.3 M72.7 210.2 C78 217.2, 84.6 224.3, 89.7 227.9"/><path class="sk-lbad sk-thick" d="M88.4 211.4 C84.8 214.2, 81.1 216.5, 70.4 227.5 M91.1 211.5 C82.9 217.2, 76.4 224.1, 72.1 229.9"/><path class="sk-f2" d="M173 148L279 148Q291 148 291 160L291 184Q291 196 279 196L173 196Q161 196 161 184L161 160Q161 148 173 148Z"/><path class="sk-l2" d="M174.6 147.3 C194.5 145.9, 215.3 145.8, 278.7 149.2 M172.3 147.7 C214.7 146.5, 255.1 146.3, 279.6 148.6 M279 148 C285 149.8, 289.4 154, 291.3 161.5 M279.2 146.1 C284.9 146.3, 292.7 152.9, 291.6 158.8 M289.9 159.5 C290.1 168.8, 289.7 175.7, 290.3 185.8 M290.2 159.8 C291.1 167.8, 290 177.4, 291.8 183 M291 184 C289.7 191.4, 285.5 197.9, 279 196.9 M290.8 183.5 C290.7 193.3, 288.2 196.9, 280.6 196.2 M279.7 196.3 C256.3 197, 233.4 198.9, 175.1 193.9 M280 196.9 C256 196.9, 232.2 196.3, 172.2 195 M173 196 C163.7 194.1, 162.7 191, 159.5 185.7 M174 195.1 C165.2 194.5, 160.2 190.9, 158.6 184.5 M162.7 185.5 C159.6 176.8, 159.2 169.3, 161.2 158 M161.7 183.2 C160.6 175.9, 161.2 164.7, 161 159.1 M161 160 C161.9 151, 163.6 149.8, 171.6 149.4 M162.1 158.2 C160.9 153.5, 167.4 147.6, 172.3 149.9 M173 148 C173 148, 173 148, 173 148 M173 148 C173 148, 173 148, 173 148"/><text class="sk-t" x="226" y="178.8" font-size="20" text-anchor="middle">try 2</text><path class="sk-lbad sk-thick" d="M217.3 209.1 C222.8 212.5, 225.8 217.3, 236 228.4 M216.6 209.9 C221 214.1, 223.9 219.1, 236.1 229.3"/><path class="sk-lbad sk-thick" d="M234.1 212.4 C231.1 215.8, 226.6 217.3, 214.9 231 M235 211.3 C230.8 214.2, 227.7 219, 216.3 229.1"/><path class="sk-f2" d="M318 148L424 148Q436 148 436 160L436 184Q436 196 424 196L318 196Q306 196 306 184L306 160Q306 148 318 148Z"/><path class="sk-l2" d="M315.8 148.3 C340.6 148.1, 360.7 147.3, 423.3 148.3 M318.4 147.5 C343.5 148.3, 370.5 148.3, 423.8 147.8 M424 148 C433.7 148.3, 435.2 151, 437.5 160.7 M426 149.8 C434.2 146.4, 437.5 151, 438 161.5 M435.9 161.3 C437 169, 434.4 176.2, 434.9 185.7 M436 160.4 C436.2 164.1, 435.7 169.8, 434.9 184.4 M436 184 C436.3 191, 433.6 195.6, 424.4 198.2 M435.4 185.9 C437.7 193.1, 429.6 194.1, 422.1 194.1 M424.5 194.5 C391.4 197.9, 361.1 197.1, 320.1 195.4 M423.2 196.8 C388.5 194.6, 355.8 193.6, 318.7 195.4 M318 196 C310.4 197.1, 307.6 190.5, 305.4 184.2 M318.1 195.3 C311.5 197.2, 308 190.3, 307.8 182.5 M304.7 184.7 C307.9 173.7, 306.7 166.4, 307.3 159.5 M306.7 182.9 C305 176.5, 306.5 169.9, 306.9 159.5 M306 160 C308.1 152.7, 311.6 147.5, 317.5 146.3 M304 160.4 C305.5 149.9, 312.4 145.5, 317.6 148.1 M318 148 C318 148, 318 148, 318 148 M318 148 C318 148, 318 148, 318 148"/><text class="sk-t" x="371" y="178.8" font-size="20" text-anchor="middle">try 3</text><path class="sk-lbad sk-thick" d="M362.9 210.1 C364.6 214.3, 371.2 218.3, 380.6 227.5 M362.8 211.9 C367.6 216.7, 372.7 221, 380.3 228.5"/><path class="sk-lbad sk-thick" d="M379.7 209 C377.3 213.4, 372 218.6, 363.9 230.1 M379 211.1 C375.1 217, 369.7 221, 362.7 228.2"/><path class="sk-f2" d="M463 148L569 148Q581 148 581 160L581 184Q581 196 569 196L463 196Q451 196 451 184L451 160Q451 148 463 148Z"/><path class="sk-l2" d="M461.4 149.2 C482.4 150.3, 506 148.7, 567.8 147.4 M462.4 147.3 C495.6 149.5, 528.2 149.8, 568 147 M569 148 C578 146.8, 581 152.4, 579.2 159.8 M568.5 149.1 C578.4 146.5, 582.4 154.1, 579.3 159.2 M581.8 158.6 C580.2 169.2, 579.7 176.8, 579.4 185.6 M581.8 160.9 C581.3 165.3, 581.3 171.8, 580.2 183.7 M581 184 C583 190.5, 577.2 197.8, 569.8 195 M580 184 C579.7 192.9, 576 196.3, 568.6 197.1 M569.2 197.2 C530.9 194.3, 493.3 195.3, 465.1 196.8 M568.5 196.8 C544.3 195.2, 519.6 195.9, 463 195.8 M463 196 C457 195.7, 452.5 190, 451.2 182.7 M462.2 195.5 C452.7 194.8, 450.7 189.6, 452 185.5 M451.1 183.8 C451.8 175.4, 449.8 168.6, 449.1 161 M451.6 184.8 C450.9 179.2, 451.1 172.9, 450.6 159.9 M451 160 C450 149.9, 455.3 149.7, 463.3 147.6 M450.3 158.3 C450.1 151.4, 457.4 148.4, 462.9 146.4 M463 148 C463 148, 463 148, 463 148 M463 148 C463 148, 463 148, 463 148"/><text class="sk-t" x="516" y="178.8" font-size="20" text-anchor="middle">try 4</text><path class="sk-lbad sk-thick" d="M508.6 211.1 C510.4 216, 516.2 219.2, 525.2 231 M506.8 211.7 C514.2 217.2, 519.3 222.9, 524.4 229.9"/><path class="sk-lbad sk-thick" d="M525.3 210 C523.1 214.9, 517 219.4, 508.5 229.2 M525.1 210.9 C518.9 217.6, 511.2 223.1, 506.9 229.6"/><path class="sk-f3" d="M78 250L522 250Q534 250 534 262L534 322Q534 334 522 334L78 334Q66 334 66 322L66 262Q66 250 78 250Z"/><path class="sk-l3" d="M77.5 248.9 C166.5 251.2, 256.2 252.2, 521.2 249.2 M78.3 249.5 C245.1 251, 412.5 251.3, 522.2 250.2 M522 250 C530.3 251.6, 534.8 255.8, 533.4 261 M523.3 250.4 C530.7 248.7, 535.3 254.1, 533.6 264 M535.7 262.4 C536 282.4, 533.3 296.8, 531.9 323.6 M533.3 261.2 C533.4 282.1, 533.9 301.1, 533.6 321 M534 322 C533.2 328.1, 528.9 333.5, 523.2 334.3 M532.6 320.1 C534.8 330.7, 530.5 331.5, 523.1 333 M522 333.7 C416.1 335.9, 311.7 335.1, 79 333 M521.9 334.4 C373.8 333.2, 225.1 333.3, 77.7 334.1 M78 334 C69.2 332.3, 67.5 331.9, 67.1 323.5 M76.2 333.7 C69 335.5, 63.5 332.1, 66.2 321.5 M67.4 321 C64.8 301.5, 66.3 277.3, 65.2 260.1 M66.6 322.5 C65.4 299.7, 66.3 277.7, 66.6 262.4 M66 262 C66.2 253.6, 69 249.4, 79.2 250.9 M66.6 262.6 C64.6 254.9, 72.4 248.2, 78.2 251.6 M78 250 C78 250, 78 250, 78 250 M78 250 C78 250, 78 250, 78 250"/><text class="sk-t sk-b" x="300" y="286" font-size="20" text-anchor="middle">the checker searches too</text><text class="sk-t" x="300" y="311.6" font-size="20" text-anchor="middle">answer right, all 4 example tries wrong?</text><path class="sk-l3 sk-thick" d="M187.8 341.1 C183 346.8, 172 358.1, 149.8 381.1 M190.9 340.4 C173.6 355.2, 157.9 371.2, 150.8 380.1"/><path class="sk-l3" d="M150.3 380 C150.1 378.2, 151.2 375.7, 153.5 367.1 M149.7 379.9 C151 377.1, 151.6 374.1, 152.8 367.3"/><path class="sk-l3" d="M149.9 379.6 C152.7 379.8, 155.5 378.1, 161.9 377.6 M149.8 380.4 C153.1 379, 155.9 378.6, 162.5 376.7"/><text class="sk-t sk-c3 sk-b" x="150" y="410" font-size="21" text-anchor="middle">yes: keep it</text><path class="sk-lbad sk-thick" d="M408.4 342.1 C416 347.9, 424.7 354.1, 449.3 380.2 M409.9 340.2 C420.5 349.9, 432.2 360.8, 450 379.3"/><path class="sk-lbad" d="M450.6 380.3 C447.4 379, 445 378.2, 437.6 376.3 M450.1 379.8 C446.1 378.8, 442.8 378.6, 437.6 376.5"/><path class="sk-lbad" d="M450.1 379.9 C449.9 376.9, 449.3 374.5, 447.6 367.8 M450.2 380.3 C449.2 376.5, 448.4 372.3, 447.2 367.7"/><text class="sk-t sk-cbad sk-b" x="450" y="410" font-size="21" text-anchor="middle">no: throw it away</text></svg><figcaption>The question stays only if its own answer is right and every try is wrong.</figcaption></figure>

### Why must all the tries be wrong?

It sounds upside down. Why not keep the questions that the agents can solve?

Because this is a filter for difficulty. Take a question whose written answer is right. Say that four agents try it, and each fails half of the time. (The paper does not give the number of tries.) It stays only if all four fail:

$$
0.5 \times 0.5 \times 0.5 \times 0.5 = 6.3\%
$$

In general, let one try solve it with chance $$p$$, and let there be $$m$$ tries that do not influence each other:

$$
P(\text{all fail}) = (1-p)^m
$$

If the agents are not equally good, each has its own $$p$$, and we multiply their own chances to fail. For $$m = 4$$ equal tries:

| One try solves it | The question stays |
|---|---|
| 50 of 100 times | $$0.5^4 = 6.3\%$$ |
| 10 of 100 times | $$0.9^4 = 65.6\%$$ |
| 1 of 100 times | $$0.99^4 = 96.1\%$$ |

Send 100 questions of each kind through the filter:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_v32_gates"></div><figcaption>A wall of 100 questions passes four gates. Each gate is one agent, and a question that it solves falls to the floor. If one try solves a question half of the time, 50, 25, 13 and then 6 are left. Pick harder questions and watch the wall stay whole. We assume four independent tries and right written answers.</figcaption></figure>

So easy questions almost vanish and hard ones stay. If every try gets the same total reward, no try is better than its group. Then the reward cannot show which try to copy.

But there is a trap. Say that the written answer is **wrong**, and we only compare each try with it. Then every good try is marked wrong. If no try repeats the wrong answer, the question looks very hard. That is why the rule has two halves. The checker must first confirm the answer itself, with its own searches.

> [!PAPER] · §3.2.3, Search Agent · page 10
> [![Helpful questions are scored by a model with rubrics](/img/papers/deepseek-v32/p9-rubrics.png)](/img/papers/deepseek-v32/p9-rubrics.png)
>
> **What it says:** They add "filtered instances from our existing helpful RL datasets, for which the search tool provides measurable benefits", and "employ a generative reward model to score responses" with rubrics.
>
> **What it means:**
>
> Real people also ask "help me choose a teapot", and that has no single right answer. For such questions the examiner is another model. It gets a **rubric**, a list of what a good answer must do. For a family that drinks tea together, our list could be:
>
> - Does it say how much tea the pot holds?
> - Does it think of the family's needs?
> - Does it give reasons for its choice?
>
> So the search pile has two kinds of question: facts with one right answer, and advice that a judge scores with a checklist. The rule "all tries wrong" belongs to the facts only.

## Code: the tests are the examiner

> [!PAPER] · §3.2.3, Code Agent · page 11
> [![Code tasks come from millions of issue and pull request pairs](/img/papers/deepseek-v32/p9-code.png)](/img/papers/deepseek-v32/p9-code.png)
>
> **What it says:** They mine "millions of issue-Pull Request (PR) pairs from GitHub". Each entry needs "a reasonable issue description, a correlated gold patch, and a test patch".
>
> **What it means:**
>
> On GitHub, an **issue** is a report such as "the total is below zero". A **pull request** is a proposed change that repairs it. Together they make an exercise with its solution.
>
> The change is split in two. The **gold patch** is the reference repair that belongs to the issue. The **test patch** brings the tests that check it. The paper does not say which tests the model may see while it practises.
>
> Before anyone can repair a program, someone must get it to run. An agent does this. It installs packages, solves version problems, and runs the tests.

When is such an environment good? Two counts decide.

> [!PAPER] · §3.2.3, Code Agent · page 11
> [![The rule with F2P and P2F](/img/papers/deepseek-v32/p9-f2p.png)](/img/papers/deepseek-v32/p9-f2p.png)
>
> **What it says:** The gold patch must give "a non-zero count of false-to-positive (F2P) test cases (indicating the issue is fixed) and a zero count of pass-to-fail (P2F) test cases (indicating no regressions)".
>
> **What it means:**
>
> This checks the exercise, with the reference repair. The order matters:
>
> 1. Take the old code with the bug, and add the **new tests**.
> 2. Run all tests.
> 3. Add the gold patch, and run the same tests again.
>
> At least one test must go from failing to passing, or the patch repaired nothing that we can see. No test may go from passing to failing, or the patch broke something.

> [!NOTE] A small slip in the words
> The paper writes "false-to-positive". The usual meaning of F2P is **fail-to-pass**. The [SWE-bench paper](https://arxiv.org/abs/2310.06770), which made the term common, speaks of a test whose "status changes from a fail to pass (henceforth referred to as fail-to-pass test)". Both papers use the same idea. Their full recipes are not the same.

### Watch the rule work

We made a tiny shop with a bug. It takes the coupon off the sum, so a big coupon gives a total below zero. Then we wrote two patches:

```python
    return max(0, sum(prices) - coupon)          # the gold patch
    return 0 if coupon else sum(prices)          # the bad patch
```

[![Terminal: three tests before and after two patches, the counts F2P and P2F, and the JUnit XML](/img/papers/deepseek-v32/v32_part9_junit-run.png)](/img/papers/deepseek-v32/v32_part9_junit-run.png)

| | sum 3, coupon 5 | sum 10, coupon 4 |
|---|---|---|
| the old code | 3 - 5 = **-2**, wrong | 6, right |
| the gold patch | 0, right | 6, right |
| the bad patch | 0, right | **0**, wrong |

Both patches pass the new test. But the bad one gives everything away for free as soon as there is a coupon.

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Three tests before and after two patches. Before: the new test fails, two old tests pass. The gold patch makes all three pass, so it is kept. The bad patch fixes the new test but breaks an old one, so it is rejected."><text class="sk-t sk-b" x="300" y="36" font-size="21" text-anchor="middle">before</text><text class="sk-t sk-c3 sk-b" x="410" y="36" font-size="21" text-anchor="middle">gold</text><text class="sk-t sk-cbad sk-b" x="525" y="36" font-size="21" text-anchor="middle">bad</text><path class="sk-f1" d="M28 56L204 56Q216 56 216 68L216 100Q216 112 204 112L28 112Q16 112 16 100L16 68Q16 56 28 56Z"/><path class="sk-l1" d="M25.8 54.6 C65.1 57.5, 98.5 57.2, 202.3 54.6 M27.4 55.8 C88.5 57.9, 151.7 58, 203.9 55.2 M204 56 C211.1 54.6, 215.7 59.7, 216.5 69.7 M204.7 56.6 C214.4 55.5, 216.5 59.7, 216.7 70.2 M216 69.9 C216.6 79.7, 217.2 87.9, 215.6 102 M215.3 68.1 C215 77.1, 216.3 84.4, 216.4 100.9 M216 100 C214.6 107.7, 211.1 111.9, 202.7 114.2 M217.3 100.6 C214.9 106.7, 209.5 113, 201.7 109.7 M204.2 111.5 C140.8 114.1, 73.9 112.4, 30.2 113.3 M203 113 C161.8 111.3, 118.4 111.7, 29 111.8 M28 112 C21.6 113.8, 18 107.5, 14.3 98.6 M29.5 110.3 C20.5 114.1, 15 109.1, 18.3 101.2 M15.6 101.7 C18.1 87.6, 17.7 80.7, 16.4 69.3 M15.5 98.9 C15.4 87.4, 15.9 76.6, 16.3 68.6 M16 68 C16.7 61.7, 20.5 54.4, 29.3 54 M16.8 69.6 C17.5 59.3, 20.8 56.8, 29.6 57.7 M28 56 C28 56, 28 56, 28 56 M28 56 C28 56, 28 56, 28 56"/><text class="sk-t" x="116" y="90.8" font-size="20" text-anchor="middle">the new test</text><path class="sk-lbad sk-thick" d="M288.9 73.9 C292.3 75.8, 299.4 81.6, 311.6 97.3 M287.8 71 C297.2 80.2, 305.2 90.7, 312.4 94.9"/><path class="sk-lbad sk-thick" d="M311.7 72.7 C308.6 75.1, 301.4 82, 288.9 95.5 M312.2 72.4 C302.5 80.6, 294 91, 288.9 96.9"/><path class="sk-l3 sk-thick" d="M395.9 83.7 C398.1 87.5, 401.3 88.8, 405.2 95.9 M397.4 83.7 C398.7 85.6, 401.2 88.1, 406.1 94.8"/><path class="sk-l3 sk-thick" d="M408.3 92.9 C410.8 90.5, 416 86, 424.8 71.3 M407.7 95.4 C412.3 89.8, 416.8 84, 425.2 71.3"/><path class="sk-l3 sk-thick" d="M512.2 85.2 C512.4 86.1, 515.2 89.2, 522.1 93.4 M511.4 84.1 C514.7 87.2, 517.1 89.2, 521.8 94.4"/><path class="sk-l3 sk-thick" d="M520.8 95 C525.6 88.6, 530.3 86.5, 542.5 72.2 M521.3 93.8 C527 88.6, 531.5 80.6, 541.1 70.8"/><path class="sk-f0" d="M28 132L204 132Q216 132 216 144L216 176Q216 188 204 188L28 188Q16 188 16 176L16 144Q16 132 28 132Z"/><path class="sk-l0" d="M25.8 131.4 C64.9 130.5, 96.4 134.3, 202.8 131.4 M27.9 132.8 C79.7 134.7, 133.5 134.7, 205 131.5 M204 132 C212.4 131.5, 217.7 137.5, 214.8 145.2 M203.1 131 C214.3 133.5, 214.5 137.8, 214.8 145.9 M218.1 145.6 C214.6 152.5, 215.8 156.1, 217.4 177.9 M215.6 143.1 C215.6 154.6, 216 165.2, 215.6 176.7 M216 176 C215.5 185.5, 212.3 190, 203.5 190.2 M216.3 175.1 C216.3 183.9, 209.5 187.6, 201.9 185.9 M202.1 189.2 C145.7 187.8, 86.9 188.7, 30.1 188.3 M203.1 188.9 C153.7 190, 104.2 188.6, 28.9 188.7 M28 188 C21 189.5, 17.8 185.2, 14.9 175.4 M28.8 186.8 C18.5 189.6, 16.5 183.7, 18.1 175.8 M17.3 177.2 C18.4 166.3, 17.6 160.8, 14.7 144.4 M16.1 174.9 C16.3 164.7, 15.1 153.7, 15.5 144.1 M16 144 C15.2 137.2, 18.9 131, 28.4 130.1 M15.4 145 C16.5 137.1, 19.1 131.2, 28.6 132.9 M28 132 C28 132, 28 132, 28 132 M28 132 C28 132, 28 132, 28 132"/><text class="sk-t" x="116" y="166.8" font-size="20" text-anchor="middle">plain sum</text><path class="sk-l3 sk-thick" d="M287.7 158.8 C288.3 163.3, 290.5 162.8, 296.8 171.9 M287.2 160 C290.7 163.4, 292.8 166.3, 296.2 169.8"/><path class="sk-l3 sk-thick" d="M296.4 172 C301.6 166.3, 305.5 159.1, 317 147.3 M297.4 169.6 C303.4 162.4, 310.3 155.4, 315.3 145.9"/><path class="sk-l3 sk-thick" d="M395.9 160.3 C397.8 162, 399.7 163.1, 405.6 169.4 M397.8 160.4 C400.1 163.7, 403.7 167.8, 406.9 171"/><path class="sk-l3 sk-thick" d="M408.3 169.7 C410.8 164.4, 414.2 159.6, 425.3 148.2 M406 170.1 C414.7 160.8, 421.6 151.6, 426.2 147.6"/><path class="sk-l3 sk-thick" d="M512.2 158.7 C515.5 160.6, 517 163.5, 522.5 170 M511.7 159.2 C514.2 161.7, 515.7 164.8, 522.5 170.6"/><path class="sk-l3 sk-thick" d="M520.8 171.8 C525 167.3, 527.8 160.6, 538.5 149 M521.8 170.7 C525.7 164.4, 531 159.7, 539.9 147.1"/><path class="sk-f0" d="M28 208L204 208Q216 208 216 220L216 252Q216 264 204 264L28 264Q16 264 16 252L16 220Q16 208 28 208Z"/><path class="sk-l0" d="M25.8 208.3 C64.6 207.9, 98.7 207, 203.3 208.3 M28.4 207.5 C70.9 209.2, 115.2 209.2, 203.8 207.8 M204 208 C213.7 208.3, 215.2 211, 217.5 220.7 M206 209.8 C214.2 206.4, 217.5 211, 218 221.5 M215.9 221.3 C216.9 231.6, 214.3 241.4, 214.9 253.7 M216 220.4 C216.2 225.8, 215.6 233.1, 214.9 252.4 M216 252 C216.3 259, 213.6 263.6, 204.4 266.2 M215.4 253.9 C217.7 261.1, 209.6 262.1, 202.1 262.1 M204.5 262.5 C150.7 265.8, 99.8 265, 30.1 263.4 M203.2 264.8 C145.6 261.8, 90.1 260.8, 28.7 263.4 M28 264 C20.4 265.1, 17.6 258.5, 15.4 252.2 M28.1 263.3 C21.5 265.2, 18 258.3, 17.8 250.5 M14.7 252.7 C17.9 238.5, 16.7 228, 17.3 219.5 M16.7 250.9 C15 242, 16.5 233, 16.9 219.5 M16 220 C18.1 212.7, 21.6 207.5, 27.5 206.3 M14 220.4 C15.5 209.9, 22.4 205.5, 27.6 208.1 M28 208 C28 208, 28 208, 28 208 M28 208 C28 208, 28 208, 28 208"/><text class="sk-t" x="116" y="242.8" font-size="20" text-anchor="middle">with a coupon</text><path class="sk-l3 sk-thick" d="M287.7 235.4 C288.2 237.8, 292.3 240.2, 297.2 245.3 M287.6 236.6 C290.2 239.4, 293 241.8, 296.9 246.1"/><path class="sk-l3 sk-thick" d="M296.4 244.4 C301 240.2, 303 237.1, 317.5 224.1 M295.7 246.5 C302.1 240.4, 307.5 232.4, 316.3 222.2"/><path class="sk-l3 sk-thick" d="M395.9 236.9 C397.5 239.6, 401.2 240.6, 405.9 245.9 M396.6 235.5 C399.6 239.7, 402.3 243.3, 406 245.7"/><path class="sk-l3 sk-thick" d="M408.3 246.5 C410.8 243.1, 416.7 238.1, 425.8 225 M406.5 247.1 C414 238.8, 419.4 230.7, 425 223.9"/><path class="sk-lbad sk-thick" d="M513.3 223 C519.5 229, 521.8 234.6, 538.5 248.2 M513.1 223.9 C521.7 232.6, 528.9 240.3, 536.9 248.6"/><path class="sk-lbad sk-thick" d="M536.1 221.8 C531.4 228, 528.2 234.9, 511.4 246.5 M537.5 223.1 C527.8 232.9, 519.2 242.6, 513.4 248.4"/><text class="sk-t sk-c3" x="20" y="318" font-size="20" text-anchor="start">fail → pass: this test now passes</text><text class="sk-t sk-cbad" x="20" y="346" font-size="20" text-anchor="start">pass → fail: this test is now broken</text><text class="sk-t sk-b" x="20" y="382" font-size="20" text-anchor="start">Keep: at least one of the first, none of the second.</text></svg><figcaption>Both patches turn the new test green. Only the count of broken tests shows which one is bad.</figcaption></figure>

The judge needs only three lines:

```python
    f2p = [t for t in before if before[t] == 'fail' and after[t] == 'pass']
    p2f = [t for t in before if before[t] == 'pass' and after[t] != 'pass']
    return f2p, p2f, len(f2p) > 0 and len(p2f) == 0
```

The lower half of the picture is **JUnit XML**. JUnit is an old test tool for Java, and its report format became a common language. We used Python's pytest, and it writes the same form. So one program can read the results of Python, Java, Go or PHP tests. That is why the paper names the format. A reader must also notice tests that were skipped: they have not passed.

So our judge also rejects a patch if an old test passed before and is skipped now. The paper does not say what it does with skipped tests.

Later the **model** writes its own patch for the issue. Then all the tests that the gold patch repaired should pass, and no old test may break. The paper does not spell out this second check.

> [!WARNING] A common mistake
> "All tests pass, so the bug is fixed." Not if the same tests also passed **before** the patch. Then no test shows the bug. This is why F2P must be more than zero.

The paper says that this made "tens of thousands" of environments. Table 1 lists 24,667 code tasks.

## Code interpreter: think with a calculator

> [!PAPER] · §3.2.3, Code Interpreter Agent · page 11
> [![The code interpreter tasks use a Jupyter Notebook](/img/papers/deepseek-v32/p9-jupyter.png)](/img/papers/deepseek-v32/p9-jupyter.png)
>
> **What it says:** "We utilize Jupyter Notebook as a code interpreter to address complex reasoning tasks." The problems span "mathematics, logic, and data science", "each requiring the model to leverage code execution capabilities".
>
> **What it means:**
>
> Here code is not the goal. It is a pocket calculator for thinking. A question may be: "How many positive whole numbers below one million can be divided by 7 or by 11?" You can reason for a page, or write one line:
>
> `sum(n % 7 == 0 or n % 11 == 0 for n in range(1, 1_000_000))`
>
> The answer is 220,779. A number such as 77 fits both, and is counted once.
>
> A notebook remembers its variables from one step to the next. So the model can load data once, look at it, and ask again. The paper does not say exactly how these answers are checked.

## Three examiners side by side

| Pile | Before practice: which tasks stay? | During practice: who checks the answer? |
|---|---|---|
| Search, facts | the answer is right and every try is wrong | a fixed rule, probably a comparison with the stored answer |
| Search, advice | older helpful questions where the search tool measurably helps | a model with a rubric |
| Code | F2P above 0 and P2F = 0 for the gold patch | a fixed rule, probably the tests |
| Code interpreter | not stated | a fixed rule, not described |

For reasoning and agent tasks, §3 names a "rule-based outcome reward", a length penalty and a reward for keeping to one language. It does not describe the rule for facts, code or the code interpreter. "Probably" marks our own reading.

## Try it yourself

The prices add up to 3, the coupon is 5, and the right total is 0. A programmer offers this repair:

```python
return abs(sum(prices) - coupon)          # abs takes away the minus sign
```

What does it return? Does the new test pass? The two old tests still pass. So what are F2P and P2F, and do we keep the exercise?

<details><summary>What happens</summary>

It returns 2, not 0. So the new test still fails: F2P = 0. The old tests still pass: P2F = 0. The exercise is rejected, because nothing was repaired. To see it run, change the line that starts with `GOLD =` in `v32_part9_junit.py` to this, and start the script:

```python
GOLD = BEFORE.replace('return sum(prices) - coupon', 'return abs(sum(prices) - coupon)')
```

</details>

## Check yourself

<details><summary>How many practice tasks are there, and which pile is the largest?</summary>

85,267 tasks. Search is the largest, with 50,275, or 59%.

</details>

<details><summary>Why can a wrong stored answer look like a very hard question?</summary>

If tries are only compared with the stored answer, every correct try is marked as a failure. If no try repeats the wrong answer, nobody seems to solve it. An independent check of the answer can find this.

</details>

<details><summary>A patch gives F2P = 2 and P2F = 1. Keep it?</summary>

No. Two tests were repaired, but one that passed before is now broken.

</details>

<details><summary>Why must we run the new test on the old code too?</summary>

To see it fail there. If it already passes before the patch, it does not show the bug. Perhaps it runs the faulty line but checks too little: "the total is 0 or less" is also true for -2.

</details>

> [!TAKEAWAYS]
> - A practice task is an environment, a prompt and an examiner that needs no human.
> - Table 1 adds up to 85,267 tasks: 59.0% search, 28.9% code, 6.9% code interpreter and 5.2% general.
> - A search question about facts stays only if its answer is confirmed and every test try is wrong.
> - With four independent tries, each with a 50% chance of success, a question stays in only 6.3% of cases.
> - A code task stays only if the gold patch repairs at least one test and breaks none.
> - The prompts come from the Internet or from a model. None was collected from real use of the product.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 935" role="group" aria-label="Mind map: Practice tasks"><path class="sk-f0" d="M264 427.5L336 427.5Q352 427.5 352 443.5L352 491.5Q352 507.5 336 507.5L264 507.5Q248 507.5 248 491.5L248 443.5Q248 427.5 264 427.5Z"/><path class="sk-l0" d="M262.4 427.9 C276.8 427.8, 291.1 426.5, 334.4 426 M265.1 428 C289.6 427.9, 315.7 428.3, 336.1 428.4 M336 427.5 C346.4 425.4, 350.1 431.4, 351.9 443.8 M337 425.8 C348.2 429.1, 350.4 432.7, 352.1 443 M350.6 442.4 C353.3 455.4, 352.2 462.5, 353 493.3 M352.4 443.2 C351.8 462, 352.7 482.4, 352 491.4 M352 491.5 C353.1 503.2, 345.6 507.2, 335.9 506.5 M351.9 493.1 C354.4 501.9, 345.7 509.3, 335.4 508.4 M333.9 506.9 C323.4 508.1, 308.3 506.4, 266.1 509.3 M335.4 508.4 C308.5 507.1, 281.1 507.5, 264.2 508.6 M264 507.5 C251.5 507.5, 249.7 502.8, 247.7 489.4 M263.9 506.5 C253.1 506.8, 246.2 501.2, 249.2 489.3 M246.3 491.8 C248.5 476.8, 246.9 456.4, 247.8 445.4 M248 492.3 C247.9 479.2, 247.6 464.7, 248.4 444 M248 443.5 C248.5 431.3, 255.3 428.6, 265.3 426.9 M248.7 442.4 C248.1 430.4, 252.4 429.5, 264.9 426.7 M264 427.5 C264 427.5, 264 427.5, 264 427.5 M264 427.5 C264 427.5, 264 427.5, 264 427.5"/><text class="sk-t sk-b" x="300" y="461.6" font-size="19.5" text-anchor="middle">Practice</text><text class="sk-t sk-b" x="300" y="486.6" font-size="19.5" text-anchor="middle">tasks</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="205.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 447.5C242 447.5 242 28.5 236 28.5"/><path class="sk-l1" d="M248 449.1C242 449.1 242 30.1 236 30.1"/><path class="sk-f1" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-l1" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">How many?</text><g class="mm-n"><path class="sk-l1" d="M7.9 54.9 C7.1 81.4, 9.4 111.6, 6.6 200.3 M6.8 52 C6 106.6, 5.1 162.3, 7.4 197.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">85,267 in four piles</text><text class="sk-t" x="20" y="112" font-size="19.5" text-anchor="start">search 50,275, code</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">24,667</text><text class="sk-t" x="20" y="171" font-size="19.5" text-anchor="start">code interpreter</text><text class="sk-t" x="20" y="196" font-size="19.5" text-anchor="start">5,908, general 4,417</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="239.0" width="234" height="314.0" rx="10"/><path class="sk-l2 sk-thick" d="M248 467.5C242 467.5 242 259.5 236 259.5"/><path class="sk-l2" d="M248 469.1C242 469.1 242 261.1 236 261.1"/><path class="sk-f2" d="M11 239L223 239Q233 239 233 249L233 270Q233 280 223 280L11 280Q1 280 1 270L1 249Q1 239 11 239Z"/><path class="sk-l2" d="M10.7 239.7 C54.5 238, 94.8 239.8, 223.8 238.5 M11.2 239.4 C94.1 238.6, 178 239.5, 223.8 239.8 M223 239 C229.8 241, 233.3 244.4, 234.3 248.7 M222 239.1 C229.9 236.9, 235.1 244.1, 234.6 249.7 M233.6 247.7 C233.8 256, 231.4 265.4, 233.8 272 M232 249.5 C233.5 257.1, 232.9 265.6, 232.9 268.9 M233 270 C231.3 277.5, 227.8 279.8, 221.9 281.6 M234 270.8 C231.6 278.6, 231.5 279.2, 225.1 281.3 M224.3 281.1 C177.5 281.1, 132.9 281.9, 12.9 278.1 M223 280.9 C157.7 279.2, 91.6 279.9, 10.2 280.1 M11 280 C2.6 278, 3 277.3, 1.4 272 M10.4 278.4 C5.7 280.5, 1.8 277.4, 1.1 271.5 M2.9 269.7 C-0.9 263.7, 1.1 260.5, 2.2 246.9 M1.9 270.2 C1.5 261.8, 1.8 253.7, 0.5 249.1 M1 249 C2.5 240.7, 2.5 238.8, 11.4 240.8 M2.7 249.2 C2.2 244.3, 6.8 240.1, 9.4 241.2 M11 239 C11 239, 11 239, 11 239 M11 239 C11 239, 11 239, 11 239"/><text class="sk-t sk-b" x="117" y="266.1" font-size="19.5" text-anchor="middle">Search</text><g class="mm-n"><path class="sk-l2" d="M5.7 283.7 C7.8 336.5, 9.3 386.6, 5.3 540.7 M7.5 283.7 C8.4 337.7, 8.8 392.4, 6.3 539.5"/><text class="sk-t" x="20" y="309" font-size="19.5" text-anchor="start">start from a rare</text><text class="sk-t" x="20" y="334" font-size="19.5" text-anchor="start">thing</text><text class="sk-t" x="20" y="368" font-size="19.5" text-anchor="start">keep: answer right,</text><text class="sk-t" x="20" y="393" font-size="19.5" text-anchor="start">every try wrong</text><text class="sk-t" x="20" y="427" font-size="19.5" text-anchor="start">example: 4</text><text class="sk-t" x="20" y="452" font-size="19.5" text-anchor="start">independent tries at</text><text class="sk-t" x="20" y="477" font-size="19.5" text-anchor="start">50%: 6.3% stay</text><text class="sk-t" x="20" y="511" font-size="19.5" text-anchor="start">helpful questions: a</text><text class="sk-t" x="20" y="536" font-size="19.5" text-anchor="start">judge with a rubric</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="579.0" width="234" height="348.0" rx="10"/><path class="sk-l3 sk-thick" d="M248 487.5C242 487.5 242 599.5 236 599.5"/><path class="sk-l3" d="M248 489.1C242 489.1 242 601.1 236 601.1"/><path class="sk-f3" d="M11 579L223 579Q233 579 233 589L233 610Q233 620 223 620L11 620Q1 620 1 610L1 589Q1 579 11 579Z"/><path class="sk-l3" d="M12.4 577.6 C53.9 579.2, 97.6 579.4, 222.3 579.3 M11.8 579.9 C61.6 578.1, 111.5 577.8, 222.6 579.3 M223 579 C230.8 580, 233.8 582.4, 235 591 M224.7 578.7 C227.7 580.3, 231.6 581.1, 235.5 588.1 M234.2 588.8 C233.4 594.8, 232.5 600.1, 234.9 611.9 M234 589.8 C233.2 595, 233 601.1, 232.3 609.2 M233 610 C230.9 618.7, 231.3 619.8, 222.2 620.9 M233.7 611 C231.3 616.8, 230.8 622.4, 224.4 620 M221.6 618.8 C166.1 623.9, 114.2 623.2, 12.9 619 M223.8 620.8 C141.5 621, 61.4 620.2, 10.4 620.3 M11 620 C3.7 618.5, 2.9 618.4, -1 610.9 M12.7 618.6 C6.6 618.9, -1.3 617, -1.2 611.8 M0.9 612 C0 601.8, 0 594.6, 3 587.9 M1.2 609.2 C0.3 606.3, 0.5 601, 1.8 588.7 M1 589 C-1 581.8, 4.6 580.2, 10.5 580.2 M-0.9 587.8 C1.9 582, 3.4 580.3, 11.3 576.7 M11 579 C11 579, 11 579, 11 579 M11 579 C11 579, 11 579, 11 579"/><text class="sk-t sk-b" x="117" y="606.1" font-size="19.5" text-anchor="middle">Code</text><g class="mm-n"><path class="sk-l3" d="M7.2 625.3 C2.7 681.8, 3.7 740.7, 7.4 911.9 M6.4 624.1 C8 698.7, 7.8 772, 7 913"/><text class="sk-t" x="20" y="649" font-size="19.5" text-anchor="start">issue + gold patch +</text><text class="sk-t" x="20" y="674" font-size="19.5" text-anchor="start">tests</text><text class="sk-t" x="20" y="708" font-size="19.5" text-anchor="start">F2P above 0: a failing</text><text class="sk-t" x="20" y="733" font-size="19.5" text-anchor="start">test now passes</text><text class="sk-t" x="20" y="767" font-size="19.5" text-anchor="start">P2F = 0: no passing</text><text class="sk-t" x="20" y="792" font-size="19.5" text-anchor="start">test now fails</text><text class="sk-t" x="20" y="826" font-size="19.5" text-anchor="start">checked with the gold</text><text class="sk-t" x="20" y="851" font-size="19.5" text-anchor="start">patch first</text><text class="sk-t" x="20" y="885" font-size="19.5" text-anchor="start">JUnit XML: one report</text><text class="sk-t" x="20" y="910" font-size="19.5" text-anchor="start">for all languages</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="263.5" width="234" height="171.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 457.5C358 457.5 358 284.0 364 284.0"/><path class="sk-l4" d="M352 459.1C358 459.1 358 285.6 364 285.6"/><path class="sk-f4" d="M377 263.5L589 263.5Q599 263.5 599 273.5L599 294.5Q599 304.5 589 304.5L377 304.5Q367 304.5 367 294.5L367 273.5Q367 263.5 377 263.5Z"/><path class="sk-l4" d="M376.2 264 C419.3 261.1, 462.5 263.4, 590.6 264.6 M376.6 263 C435.6 265, 493.8 263.7, 589.4 263.3 M589 263.5 C597.8 263.5, 600.4 264.9, 597.4 273.5 M589 262.7 C596.6 263.2, 599.2 267.6, 597.3 271.1 M600.8 274.5 C599.7 278, 600.2 283.4, 597.7 296.4 M599.8 272.5 C598.3 281.5, 598.5 289.5, 600 293.9 M599 294.5 C600.9 299.9, 596.4 304.3, 588.4 304.8 M599.5 295.7 C596.9 299.4, 596.1 305, 589.7 303.1 M588.7 304.8 C524.6 302.5, 457.6 304.1, 378.9 304.3 M588.7 305.3 C535.6 305.5, 483.8 305, 376.7 305 M377 304.5 C370.8 303.5, 368.8 299.6, 367 294.4 M376.6 303.2 C368.4 306.9, 366.5 301, 367.7 296.7 M364.9 294.5 C366.4 288.7, 368.7 281.6, 365.3 273.4 M366.4 295 C366.8 288.9, 366.8 284.4, 366.9 272.7 M367 273.5 C365.8 267.5, 368.2 261.7, 375.6 264.1 M366 275.2 C367.7 269.2, 371.1 265.1, 379.2 261.7 M377 263.5 C377 263.5, 377 263.5, 377 263.5 M377 263.5 C377 263.5, 377 263.5, 377 263.5"/><text class="sk-t sk-b" x="483" y="290.6" font-size="19.5" text-anchor="middle">Code interpreter</text><g class="mm-n"><path class="sk-l4" d="M370.8 307.9 C373.8 329, 370.1 355.3, 371.8 419.9 M372.9 309.3 C371.8 342.4, 372.9 375.9, 374 420"/><text class="sk-t" x="386" y="333.5" font-size="19.5" text-anchor="start">a notebook as a</text><text class="sk-t" x="386" y="358.5" font-size="19.5" text-anchor="start">calculator</text><text class="sk-t" x="386" y="392.5" font-size="19.5" text-anchor="start">maths, logic, data</text><text class="sk-t" x="386" y="417.5" font-size="19.5" text-anchor="start">science</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="500.5" width="234" height="171.0" rx="10"/><path class="sk-lbad sk-thick" d="M352 477.5C358 477.5 358 521.0 364 521.0"/><path class="sk-lbad" d="M352 479.1C358 479.1 358 522.6 364 522.6"/><path class="sk-fbad" d="M377 500.5L589 500.5Q599 500.5 599 510.5L599 531.5Q599 541.5 589 541.5L377 541.5Q367 541.5 367 531.5L367 510.5Q367 500.5 377 500.5Z"/><path class="sk-lbad" d="M377.8 499 C418.6 504.3, 461.4 501, 589.1 502.3 M377.3 500.5 C445.5 499.5, 512.1 499, 588.3 499.8 M589 500.5 C594.4 499.5, 600.9 504.4, 598.2 508.5 M587.3 499.2 C594.4 498.6, 600.8 501.6, 598.2 511.6 M597 512.7 C599.9 518, 597.4 523.6, 598.8 533.3 M599.6 509.8 C599.6 516.3, 600.2 522, 599.5 531.2 M599 531.5 C600.5 538.1, 595.5 541.2, 588.7 541.2 M599.2 532.9 C596.6 539.7, 595.4 540.1, 589.1 543.7 M589.8 543.3 C513.2 538.4, 438.9 538.5, 378.9 542.2 M589.6 542.3 C521.4 542.4, 453.6 542.3, 376.9 542.2 M377 541.5 C371.8 541, 368.8 537.7, 369.1 530.4 M379 540.4 C369.2 542.3, 368.4 537.6, 365.4 534 M367.3 529.5 C367.3 528.1, 367.7 521.1, 366.1 511.4 M367.8 531 C367.9 526.2, 367.6 520.3, 366.1 511.4 M367 510.5 C366.6 505.6, 370.2 500.2, 379.1 500.5 M366.8 510.8 C367.4 503.8, 372.8 502.3, 376 499.2 M377 500.5 C377 500.5, 377 500.5, 377 500.5 M377 500.5 C377 500.5, 377 500.5, 377 500.5"/><text class="sk-t sk-b" x="483" y="527.6" font-size="19.5" text-anchor="middle">Limits</text><g class="mm-n"><path class="sk-lbad" d="M372.7 547.1 C373.6 568.6, 373.7 588.5, 374.4 657.8 M373.7 544.7 C372.1 583.8, 372.5 623, 372.7 656.4"/><text class="sk-t" x="386" y="570.5" font-size="19.5" text-anchor="start">no prompt collected</text><text class="sk-t" x="386" y="595.5" font-size="19.5" text-anchor="start">from real use</text><text class="sk-t" x="386" y="629.5" font-size="19.5" text-anchor="start">a skipped test is not a</text><text class="sk-t" x="386" y="654.5" font-size="19.5" text-anchor="start">passed test</text></g></g></svg><figcaption>A practice task needs a place to work, a question, and an examiner that no human has to help.</figcaption></figure>

Search and code use real tools. In the last pile the tools are made up too, although the data may come from the Internet. The next page builds such a world.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)


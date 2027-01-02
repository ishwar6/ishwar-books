---
title: "The Cold Start: How a Rare Good Try Becomes a Habit"
description: "DeepSeek had data for thinking and data for tools. Instructions joined the two, and now and then a good try came out. That was enough to start."
part: 8.2
covers: "§3.2.2, Appendix B, Tables 6 to 8"
date: 2027-01-01
tags: [deepseek, agents, tool-calling, reasoning, llm]
---

Say that a model gets one point if it uses a tool while it thinks, and no point if it does not. What happens if every try gets zero? The tries are all equal, so this score teaches nothing.

Practice with such a score can make good tries more likely, but it needs a first good try. [The last page](part-8-thinking-with-tools.md) allowed the model to think between tool calls. This page shows where its first good tries come from.

## Two piles of examples, and a gap {§3.2.2}

> [!PAPER] · §3.2.2 · page 9
> [![The cold start uses prompts to join two kinds of data](/img/papers/deepseek-v32/p8-cold-start.png)](/img/papers/deepseek-v32/p8-cold-start.png)
>
> **What it says:** There is "reasoning data (non-agentic) and non-reasoning agentic data". The plan to join them is "carefully designed prompting".
>
> **What it means:**
>
> DeepSeek had two piles of examples. In one pile the model thinks for a long time and uses no tools. In the other it calls tools and does not think aloud. For this step the paper names no pile that does both. It does not list all its earlier training data.
>
> So they gave the model new instructions that ask for both, a different one for each kind of task. They trust that the model follows instructions well enough to mix two habits that it already has.

> [!DEFINITION] Cold start
> The first stage of training for a new skill. It must give the model a start that is good enough for later practice. [DeepSeek-R1](/papers/deepseek-r1) used thousands of worked examples for it. Here, prompts do this job.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="The model knows two habits from two kinds of data: think and then answer, and call tools and then answer. A new instruction asks for both at once: think, call, think, call, answer. It works only sometimes."><path class="sk-f1" d="M28 30L254 30Q266 30 266 42L266 102Q266 114 254 114L28 114Q16 114 16 102L16 42Q16 30 28 30Z"/><path class="sk-l1" d="M26.1 28.8 C74.9 31.6, 118.5 31.4, 252.5 28.8 M27.5 29.9 C106.1 32.2, 186.5 32.2, 253.9 29.3 M254 30 C261.1 28.6, 265.7 33.7, 266.5 43.7 M254.7 30.6 C264.4 29.5, 266.5 33.7, 266.7 44.2 M266 43.9 C266.7 62.4, 267.3 79.2, 265.6 104 M265.3 42.1 C264.8 58.6, 266.1 73.5, 266.4 102.9 M266 102 C264.6 109.7, 261.1 113.9, 252.7 116.2 M267.3 102.6 C264.9 108.7, 259.5 115, 251.7 111.7 M254.1 113.6 C172.4 116.2, 87.7 114.7, 29.9 115.1 M253.1 114.9 C199.6 113.2, 144.2 113.5, 28.8 113.8 M28 114 C21.6 115.8, 18 109.5, 14.3 100.6 M29.5 112.3 C20.5 116.1, 15 111.1, 18.3 103.2 M15.6 103.7 C18.1 80.3, 17.7 64.1, 16.4 43.3 M15.5 100.9 C15.1 79, 15.6 57.9, 16.3 42.6 M16 42 C16.7 35.7, 20.5 28.4, 29.3 28 M16.8 43.6 C17.5 33.3, 20.8 30.8, 29.6 31.7 M28 30 C28 30, 28 30, 28 30 M28 30 C28 30, 28 30, 28 30"/><text class="sk-t sk-b" x="141" y="66" font-size="20" text-anchor="middle">Table 6</text><text class="sk-t" x="141" y="91.6" font-size="20" text-anchor="middle">think, then answer</text><path class="sk-f2" d="M346 30L572 30Q584 30 584 42L584 102Q584 114 572 114L346 114Q334 114 334 102L334 42Q334 30 346 30Z"/><path class="sk-l2" d="M346.8 31.6 C390.7 27.8, 437.8 28.6, 571.7 31.1 M345.8 29.2 C430.3 28.4, 513.3 29.7, 572.3 29.1 M572 30 C581.8 28.1, 584 32.7, 584.9 40.5 M571.8 30.4 C578.8 31.2, 582.8 34.7, 585.1 43.4 M584.3 40.1 C582.8 56.8, 584.1 71.1, 582 104 M584.3 42.3 C584.2 55.6, 583.4 67.5, 583 101.9 M584 102 C584.7 108, 578.6 116.1, 570.8 113.7 M585.1 100.5 C585.3 110.3, 579.7 114.1, 571.9 116 M570.8 114.3 C484.4 113.1, 395.6 114.7, 347.9 115.5 M572.5 114.9 C510 114.1, 446.1 113.7, 346 113.9 M346 114 C340.1 113.9, 336 107.9, 335.5 100.1 M344.3 112.4 C338.9 115.3, 333.9 110.9, 332.6 100.8 M332.6 100.5 C333.8 85.2, 334.6 66.1, 334.8 43.8 M334.2 101.5 C333.8 84.8, 333.1 68.5, 333.9 41.2 M334 42 C335.1 31.8, 339.6 29.1, 344.6 29.9 M335.2 42.9 C335.4 32.1, 337.1 28.4, 346 29.5 M346 30 C346 30, 346 30, 346 30 M346 30 C346 30, 346 30, 346 30"/><text class="sk-t sk-b" x="459" y="66" font-size="20" text-anchor="middle">Table 7</text><text class="sk-t" x="459" y="91.6" font-size="20" text-anchor="middle">call tools, then answer</text><path class="sk-l1 sk-thick" d="M149.7 120.7 C167.6 128.1, 181.2 139.9, 230.9 167.5 M150.2 120.4 C181.3 138.2, 213.6 158, 230.9 168.9"/><path class="sk-l1" d="M229.4 167.9 C226.9 168.5, 225 168.2, 216.2 168.8 M230.2 167.9 C227 167.6, 224.4 167.7, 216.7 168.2"/><path class="sk-l1" d="M230.6 167.5 C228.9 166, 228.2 163.8, 223.6 156.6 M230.3 168.4 C228.9 165.7, 227.5 162.9, 223.7 156.6"/><path class="sk-l2 sk-thick" d="M450.3 121.7 C431.4 129, 416.6 140, 370.5 166.6 M449.1 120.2 C430 133.3, 409.2 144.7, 370 168"/><path class="sk-l2" d="M369.7 168.2 C371.2 165.3, 372.8 164, 376.8 157 M369.8 167.8 C371.7 165.1, 373.1 161.3, 376.3 156.4"/><path class="sk-l2" d="M369.2 167.8 C373.2 167.3, 374.5 168.7, 382.6 167.8 M370 168.3 C373.6 168.2, 377.9 168.3, 383.3 167.8"/><path class="sk-f3" d="M72 176L528 176Q540 176 540 188L540 256Q540 268 528 268L72 268Q60 268 60 256L60 188Q60 176 72 176Z"/><path class="sk-l3 sk-hatch" d="M62.8 179.2 C62.8 179.2, 62.8 179.2, 62.8 179.2 M62.8 179.2 C62.8 179.2, 62.8 179.2, 62.8 179.2 M64.3 193.1 C66.2 187.5, 71.5 183.1, 74.8 178 M63 193.2 C66.9 186.6, 72.8 183.3, 74.9 178.9 M63.1 206.4 C71.4 194.7, 81.6 185.5, 89.1 180.5 M62.9 205.3 C69.1 199.3, 75.9 191.9, 86.2 179.4 M64.5 219.6 C72.7 208, 85.6 195, 98.4 180.2 M62.9 220.7 C71.5 209.5, 82.1 199.6, 98.7 177.7 M65.1 232.3 C79 213.3, 96.1 195.5, 112.6 180.6 M63.6 232.9 C81 213.7, 101.5 191.7, 110.1 178.6 M64.2 248.6 C78.4 229.1, 99.1 205.7, 124.3 178.6 M63 247.5 C85.7 221.5, 106.7 196.9, 122.8 179.2 M64.3 263 C79.1 243.1, 93.6 227.4, 132.4 178 M62.6 260.3 C81.9 237.7, 102.7 213.3, 133.8 178.4 M73.4 263.2 C87.6 245.9, 107.5 228.1, 146.7 177.2 M72.4 265.9 C101.3 231.9, 131.4 198.6, 147.4 179.4 M85.2 267.4 C102.5 247.8, 117.7 225.1, 158.3 177.3 M83 265.1 C104.3 239.9, 128.3 212.2, 158.7 178.7 M94.9 267.4 C115.3 246.3, 129.1 226, 169.6 180.2 M94.4 266 C117.7 239.4, 141.7 212.8, 169.9 178.9 M105.5 267.3 C135 233.1, 161.4 202, 183.5 178.3 M106.5 265.1 C133.1 235.8, 157.4 206, 182.8 178.7 M121.1 265.9 C134.9 245.8, 153.1 224.7, 192.8 178.8 M118.5 264.9 C134.8 246.7, 151.2 227.3, 194.9 179.8 M133.4 266 C156.7 238.9, 179.4 208.1, 205.6 180.8 M132 265.5 C153.9 237.9, 176.2 212.8, 206.4 178.8 M140.9 265.7 C171.4 233.7, 199.4 198.1, 217 177 M142.2 265 C170.5 235.6, 195.4 204.1, 217.6 177.9 M156.7 264.9 C183.4 232.6, 213.1 197.7, 228.8 179.5 M154.6 265.3 C171.8 244.4, 189.3 224.9, 231.2 178.1 M167.1 267.7 C193.1 233.9, 220.8 200.4, 241.1 176.7 M166.8 264.6 C188.9 241, 210.9 215.5, 242.5 179.2 M179 263.3 C206.3 237.5, 231.5 204.8, 254.1 180.9 M178.5 265.4 C206.5 231.6, 233.6 199, 254.6 179.8 M190.5 264.6 C217.3 232.7, 244.2 205.6, 266.9 177.6 M191.7 265.9 C213.5 238.2, 236.9 210.2, 264.9 178.8 M204.8 264.9 C220 246.1, 234.8 232.1, 275.6 177.2 M203.1 264.4 C227.9 235.4, 253.4 206.4, 277 179.1 M214.4 263.8 C232.7 243.8, 252.2 224.1, 290 177.2 M215.1 265.5 C233.6 245.2, 252 223.4, 289.2 177.9 M225.9 264.6 C243.1 247.6, 259.4 224.5, 300 179.3 M226.2 264.7 C251 236.1, 276.7 206, 301.1 179.9 M237 264.6 C265.7 233.3, 297 199.7, 315.6 177.2 M239.2 266.4 C254 246.3, 270.6 227.3, 312.7 177.7 M252.1 265.9 C274.9 239.8, 294.8 211.7, 324.8 177.3 M251.4 264.5 C275 237.9, 299.1 211.3, 324.2 180.2 M262.7 265.6 C279.8 241, 303.1 220.2, 336.3 179.5 M263.4 265.7 C284.7 238.4, 309.1 211.7, 337.8 178.8 M274 265.8 C288.8 243.2, 306.1 227.9, 351.3 179.7 M274.2 265.7 C292.4 243.7, 309.4 223.4, 349.9 179.9 M284.7 263.9 C302.3 245.9, 317.8 225.9, 362.5 176.9 M284.8 264.6 C308.3 238.6, 331.5 211.4, 361.7 179.8 M298.6 263.4 C327 234.7, 352.4 200.8, 373.5 180.8 M298.4 266 C312.7 246.7, 329 229.8, 372.2 177.8 M310.5 264.3 C335.6 233.6, 364.3 201.5, 385.2 178.6 M310 265.4 C337.3 235.9, 361.5 205.7, 383.8 179.3 M321.9 264.5 C339.3 246.6, 353.6 228.4, 396.5 178.3 M321.4 264.5 C347.5 235.2, 372.6 203.9, 396 178.8 M334.3 264.1 C352.9 244.9, 368.5 225.2, 409.5 179.5 M334.8 265.4 C354.2 242.8, 372 220.8, 407.8 179.8 M344.6 266.6 C360.4 245.4, 380.2 225.1, 421.8 177.2 M346.4 265.8 C366.1 238.4, 389.7 212.5, 420.4 179.9 M358.7 265.8 C384.6 238.2, 405.5 208.5, 434.6 176.9 M356.4 265.2 C376.4 245.3, 393.1 224.6, 433.9 178.4 M370.6 264.3 C385.4 248.4, 399.9 228.5, 446.7 179.6 M368.6 266.3 C395.9 235.9, 423.5 206.1, 444.9 177.8 M380.8 264.3 C409.9 235, 436.6 205.6, 458.3 179.1 M382.5 265.1 C408.4 232.6, 436.7 200.9, 457 179.6 M391.4 265.4 C417.6 235, 444 208.5, 467.7 179.6 M393.9 264.8 C415.3 240, 437.9 214.4, 467.7 178.9 M404.3 266.7 C423 245.8, 440.5 224.7, 480.8 178.8 M404.5 266.1 C429.6 239.6, 451 211.5, 479.3 179.9 M416.6 264.5 C435.3 245.7, 454.3 222.4, 494 176.8 M417.8 266 C445.4 232.8, 472.9 200.9, 493.4 178.5 M430.1 265.4 C448.3 242, 471 215.7, 503.1 177.5 M429.2 264.7 C455.1 233.3, 483.6 200.9, 504.6 178.7 M443.2 264.9 C460 241.1, 480.4 220.2, 514.5 178.5 M441.4 266.1 C466.8 235.3, 491.5 207.6, 516.9 179 M451.8 265.2 C482.3 231.6, 510.2 201.2, 527 181.1 M453.5 264.9 C475.8 241, 495.8 217, 528.6 178.9 M466.6 263.3 C486.9 240.1, 508.6 215.6, 539.2 180.6 M464.6 264.9 C489 235.6, 513.6 206.4, 537.2 181.4 M475.8 263 C493.5 245.1, 509.5 226.4, 535.5 194.6 M476.2 265.7 C489.1 251.4, 503 236.1, 538.1 195.8 M489.4 267.4 C504.7 243, 524.2 225.7, 536.9 210.2 M488.8 264.7 C505.4 247.2, 522.8 228, 537.5 210.7 M499.4 265.7 C508.5 253.8, 520.3 246.4, 538.3 224.9 M500 265.1 C512.2 251.5, 525 237.5, 537.8 224.3 M512.4 264.9 C521.4 254.8, 527.2 248.5, 538.5 239.5 M513.6 264.7 C518.9 258, 524.9 250.2, 537.8 238.4 M523.3 263.5 C526.6 260.2, 530.2 260.6, 536.2 252.7 M524.6 265.2 C527.7 261.4, 530.3 258.6, 537.6 250.6 M536.7 265.2 C536.8 264.9, 537 264.7, 537.3 264.4 M536.6 265.1 C536.9 264.8, 537.1 264.6, 537.3 264.4"/><path class="sk-l3" d="M71.9 176.7 C163.7 175.6, 255 174.4, 528.7 176.1 M72.3 175.6 C227.8 176.3, 383.8 176.7, 527.9 175.5 M528 176 C537.4 174.4, 537.8 179.5, 539.6 187.1 M529.9 174.5 C536.1 175.9, 540.1 178.9, 539.7 188.3 M538.3 186.3 C539 205.7, 541.6 224.5, 538.2 257.8 M539.4 187.5 C538.4 204.1, 539.1 220, 539.1 256.9 M540 256 C539.1 262.3, 535.4 269.9, 527.8 269.5 M540.1 255.3 C540 262.1, 537.9 265.7, 530.3 269.5 M527.7 267.3 C355.1 270.1, 184.2 269.8, 73 268.6 M528 268.4 C366.8 269.9, 205.1 269.4, 71.5 268.5 M72 268 C66.1 270, 61.8 261.9, 60.9 254.4 M70.7 266.9 C63.3 268.1, 62.3 263.3, 59.8 256.2 M59.3 255.2 C58.3 229.1, 59.8 204.2, 59.4 189.4 M59.3 256.2 C59.4 231.8, 60.2 206.2, 60.9 187.6 M60 188 C60 177.9, 64.9 176.4, 71.5 177.9 M60.3 187.6 C60.2 178.8, 64.8 175.4, 74.5 177.4 M72 176 C72 176, 72 176, 72 176 M72 176 C72 176, 72 176, 72 176"/><text class="sk-t sk-b" x="300" y="215.8" font-size="20.5" text-anchor="middle">Table 8: one new instruction</text><text class="sk-t" x="300" y="242.1" font-size="20.5" text-anchor="middle">think, call, think, call, answer</text><path class="sk-l0 sk-thick" d="M298.4 274.4 C298.4 281.4, 298.3 287.7, 298.4 310.5 M301.1 274.5 C299.5 287.6, 299.5 301.7, 300.1 312.9"/><path class="sk-l0" d="M300.6 311.7 C298.7 309.4, 297.3 307.1, 293.2 301.3 M299.7 311.9 C297.7 307.6, 295 303.2, 293.5 301.1"/><path class="sk-l0" d="M300.1 311.3 C302.1 309, 303.2 307.2, 307.1 300.6 M299.9 311.6 C301.5 309.5, 302.6 307.7, 307.1 301"/><text class="sk-t" x="300" y="342" font-size="20" text-anchor="middle">Works now and then. Practice with a</text><text class="sk-t" x="300" y="368" font-size="20" text-anchor="middle">score makes it a habit.</text></svg><figcaption>Each pile teaches one habit. A new instruction asks for both at once.</figcaption></figure>

## The same exercise, three sets of instructions {§Appendix B}

The paper says that different tasks have different instructions. Its appendix shows one example, a programming exercise, three times: "Given a linked list, swap every two adjacent nodes". A linked list is a row of items, each pointing to the next. From A, B, C you should get B, A, C. A model with Python could run its code on this small list and see if C stays in place.

The exercise never changes. Only the instructions above it do. Such instructions are called a **system prompt**.

Look at the differences first. The three originals follow:

| | Table 6 | Table 7 | Table 8 |
|---|---|---|---|
| Asks for written thinking in `<think>` tags | yes | no | yes |
| Gives a tool | no | Python | Python |
| Where the calls are | none | before the answer | inside `<think>` |
| Limit on calls | none | none stated | 20 |
| Job in training | habit 1 | habit 2 | both together |

> [!PAPER] · Table 6 · page 21
> [![Table 6: the system prompt of the reasoning data](/img/papers/deepseek-v32/p8-table6.png)](/img/papers/deepseek-v32/p8-table6.png)
>
> **What it says:** "Please first reason before giving the final answer." The reasoning goes between `<think>` and `</think>`.
>
> **What it means:**
>
> This is pile one. There is no word about tools. The model thinks inside the two tags, and everything after the second tag is the answer.

> [!PAPER] · Table 7 · page 21
> [![Table 7: the system prompt of the agent data without marked thinking](/img/papers/deepseek-v32/p8-table7.png)](/img/papers/deepseek-v32/p8-table7.png)
>
> **What it says:** "Use Python interpreter tool to execute Python code." And "ALWAYS adhere to this exact format for tool use".
>
> **What it means:**
>
> This is pile two. The model gets a Python tool and a strict form for calling it. The response is "MULTI-TURN TOOLCALL", then the answer. There are no thinking tags.
>
> But this prompt also says that Python serves the internal reasoning. So the model may reason. It just does not write a marked chain of thoughts.
>
> The words in curly brackets are gaps. The real tool list and the real call format are filled in there.

> [!PAPER] · Table 8 · page 21
> [![Table 8: the system prompt that asks for tool calls inside the thinking](/img/papers/deepseek-v32/p8-table8.png)](/img/papers/deepseek-v32/p8-table8.png)
>
> **What it says:** "You may use the Python tool multiple times during your reasoning", "with a maximum of 20 code executions".
>
> **What it means:**
>
> This is the new one. Look at the response: the tool calls now sit **between** the two thinking tags.
>
> The other lines guide the model. "Call the Python tool early" asks it not to think for pages first. "Keep your reasoning succinct; let the code do the heavy lifting" says who does what. And the final answer must contain no calls.

> [!NOTE] The released model writes it a little differently
> Table 8 shows one pair of tags around everything. In the released code, the model closes its thinking **before** the calls of a reply. After the last result, a new one opens: `<think>` thought `</think>` calls, results, `<think>` next thought `</think>`. If you write a program, follow the [released code](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/tree/main/encoding).

## "Occasionally" is enough {§3.2.2}

> [!PAPER] · §3.2.2 · page 10
> [![The model is occasionally able to produce the wanted behaviour](/img/papers/deepseek-v32/p8-occasionally.png)](/img/papers/deepseek-v32/p8-occasionally.png)
>
> **What it says:** The reasoning in tool use "may lack robustness", but the model "is occasionally able to generate the desired trajectories". That gives "a basis for subsequent reinforcement learning stages".
>
> **What it means:**
>
> A "trajectory" is one whole try, from the question to the answer, with every thought and call. The mix does not work each time. But now and then, a try has the form that DeepSeek wants.
>
> The paper does not say how often. It says that "occasionally" was enough. Let us see why that can be true.

### A group needs one good try

First we must say what "good" means. In our experiment we reward one thing only: did the model use a tool during its thinking? It gets 1 if yes and 0 if no. This does not say that its answer was right. V3.2's real rewards have more parts, such as a penalty for length. So two failed tries can still get different marks there.

The model practises in groups. With our score of 1 or 0, a group teaches only if it holds both a good and a bad try. In GRPO, the method of [DeepSeek-R1](/papers/deepseek-r1/part-2-grpo), it tries the same task $$G$$ times and compares the tries with each other:

| The group | What the comparison teaches |
|---|---|
| all tries fail | nothing, all rewards are equal |
| some are good, some fail | the good ones become more likely |
| all tries are good | nothing, all rewards are equal again |

At the start, good tries are rare, so the first row is the danger. How often does a group hold at least one good try?

Let $$p$$ be the chance that one try is good. Then:

1. One try fails with chance $$1 - p$$.
2. All $$G$$ tries fail with chance $$(1-p)^G$$, if they do not influence each other.
3. In every other case, at least one is good.

$$
P(\text{at least one good try}) = 1 - (1-p)^{G}
$$

With $$p = 0.01$$ and $$G = 16$$: $$0.99^{16} = 0.851$$, so the answer is $$0.149$$. So about one group in seven has a good try, although 99 of 100 tries fail. (All 16 good at once almost never happens here, so nearly all these groups are mixed.) With $$p = 0$$ the answer is always 0. Remember this formula, because it comes back twice in [Part 9](part-9-practice-tasks-for-agents.md).

Here are 100 such groups at once:

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_v32_start"></div><figcaption>Each square is one group of 16 tries. A good try lights up, and its group rises, because now there is something to compare. At a chance of 0 the floor stays flat. At 1% only a few tries are good, but about one group in seven rises. Change the chance and count. We picked one draw that lies close to the formula.</figcaption></figure>

### Then the snowball rolls

A mixed group makes the good try a little more likely. Then the next good try comes sooner, and makes the one after it more likely too. We can watch this on a laptop. Our toy model has one habit: it uses a tool inside its thinking, or it does not. One good try in 16 moves a chance of 1% to 1.06%. That is a tiny step, but the steps add up.

<details><summary>How the toy works: the equations and the code</summary>

The whole model is one number $$x$$. A curve turns it into a chance between 0 and 1:

$$
p = \frac{1}{1 + e^{-x}}
$$

We want choices that scored above the average to become more likely. So we need to know how $$x$$ changes the chance of what was done. For a good try this is the slope of $$\ln p$$, and for a bad try the slope of $$\ln(1-p)$$. Multiply each slope by the advantage of its try, and take the average over the group. Then move $$x$$ once:

$$
\Delta x = \frac{\eta}{G} \sum_{i=1}^{G} (r_i - \bar r)\,(r_i - p)
$$

| Symbol | Meaning |
|---|---|
| $$r_i$$ | the reward of try $$i$$: 1 or 0 |
| $$\bar r$$ | the average reward of the group |
| $$r_i - \bar r$$ | the **advantage**: how much better than the group |
| $$r_i - p$$ | the slope: how $$x$$ changes the log-chance of what was done |
| $$\eta$$ | the step size, 1 here |

The slopes come from calculus. The curve has the slope $$p(1-p)$$. So $$\ln p$$ has the slope $$p(1-p)/p = 1-p$$, and $$\ln(1-p)$$ has the slope $$-p(1-p)/(1-p) = -p$$. Both are $$r_i - p$$.

This is the GRPO idea without its safety parts, which [Part 6](part-6-grpo-and-the-kl-fix.md) explains. As in V3.2, the advantage is not divided by the spread of the group. R1 did divide it.

The sum becomes very short. The advantages add up to 0, so the part with $$p$$ disappears. And $$r_i^2 = r_i$$, because $$r_i$$ is 0 or 1. What stays is:

$$
\Delta x = \eta\,\bar r\,(1 - \bar r)
$$

One good try in 16 gives $$\bar r = 0.0625$$ and $$\Delta x = 0.0625 \times 0.9375 = 0.0586$$. Now go back to a chance. At $$p = 1\%$$, $$x = \ln(0.01 / 0.99) = -4.5951$$. The new value is $$-4.5951 + 0.0586 = -4.5365$$, and the curve turns it into 1.06%.

The curve never gives exactly 0. For a start at 0%, our code simply keeps the chance at 0.

```python
        tries = [rng.random() < p for _ in range(GROUP)]
        mean = sum(tries) / GROUP
        x += LR * sum((r - mean) * (r - p) for r in tries) / GROUP      # advantage x slope of log-probability, averaged
```

</details>

> [!WARNING] These are not DeepSeek's numbers
> A real model has billions of weights, and a real task has many ways to fail. One step here is one group of 16 tries and one update of the toy. It shows only the shape: zero stays zero, and a little can grow.

[![Terminal: median steps until the chance of the habit is 90%, for six starting chances](/img/papers/deepseek-v32/v32_part8_cold-run.png)](/img/papers/deepseek-v32/v32_part8_cold-run.png)

<figure class="fig"><svg viewBox="0 0 720 322" role="img" aria-label="Four curves. A model that starts at 5 percent or 1 percent learns the habit in under 200 steps. One that starts at 0.1 percent has an average chance of about 48 percent after 1,100 steps, and above 90 percent after 1,400. One that starts at zero never learns it."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="22.0" text-anchor="start">Our toy: how a rare habit becomes common</text><line class="grid" x1="60" y1="270.0" x2="580" y2="270.0"/><text class="t-tick" x="52.0" y="274.0" text-anchor="end">0%</text><line class="grid" x1="60" y1="212.5" x2="580" y2="212.5"/><text class="t-tick" x="52.0" y="216.5" text-anchor="end">25%</text><line class="grid" x1="60" y1="155.0" x2="580" y2="155.0"/><text class="t-tick" x="52.0" y="159.0" text-anchor="end">50%</text><line class="grid" x1="60" y1="97.5" x2="580" y2="97.5"/><text class="t-tick" x="52.0" y="101.5" text-anchor="end">75%</text><line class="grid" x1="60" y1="40.0" x2="580" y2="40.0"/><text class="t-tick" x="52.0" y="44.0" text-anchor="end">100%</text><text class="t-tick" x="60.0" y="290.0" text-anchor="middle">0</text><text class="t-tick" x="233.3" y="290.0" text-anchor="middle">500</text><text class="t-tick" x="406.7" y="290.0" text-anchor="middle">1,000</text><text class="t-tick" x="580.0" y="290.0" text-anchor="middle">1,500</text><polyline class="l3" points="60.0,258.5 77.3,54.0 94.7,43.7 112.0,42.1 129.3,41.4 146.7,41.1 164.0,40.9 181.3,40.8 198.7,40.7 216.0,40.6 233.3,40.5 250.7,40.5 268.0,40.4 285.3,40.4 302.7,40.4 320.0,40.3 337.3,40.3 354.7,40.3 372.0,40.3 389.3,40.3 406.7,40.3 424.0,40.2 441.3,40.2 458.7,40.2 476.0,40.2 493.3,40.2 510.7,40.2 528.0,40.2 545.3,40.2 562.7,40.2 580.0,40.2"/><rect class="s3" x="594" y="47" width="10" height="10" rx="2"/><text class="t-note" x="610.0" y="56.0" text-anchor="start">start 5%</text><polyline class="l1" points="60.0,267.7 77.3,265.7 94.7,230.4 112.0,68.3 129.3,43.7 146.7,42.1 164.0,41.4 181.3,41.1 198.7,40.9 216.0,40.8 233.3,40.7 250.7,40.6 268.0,40.5 285.3,40.5 302.7,40.4 320.0,40.4 337.3,40.4 354.7,40.3 372.0,40.3 389.3,40.3 406.7,40.3 424.0,40.3 441.3,40.3 458.7,40.2 476.0,40.2 493.3,40.2 510.7,40.2 528.0,40.2 545.3,40.2 562.7,40.2 580.0,40.2"/><rect class="s1" x="594" y="69" width="10" height="10" rx="2"/><text class="t-note" x="610.0" y="78.0" text-anchor="start">start 1%</text><polyline class="l2" points="60.0,269.8 77.3,269.8 94.7,269.7 112.0,269.7 129.3,269.7 146.7,269.7 164.0,269.7 181.3,269.6 198.7,269.6 216.0,269.6 233.3,269.5 250.7,269.5 268.0,269.4 285.3,269.3 302.7,269.1 320.0,267.7 337.3,262.6 354.7,253.5 372.0,236.0 389.3,219.1 406.7,200.9 424.0,178.0 441.3,158.6 458.7,135.0 476.0,115.2 493.3,96.5 510.7,83.3 528.0,70.1 545.3,57.8 562.7,53.5 580.0,51.1"/><rect class="s2" x="594" y="113" width="10" height="10" rx="2"/><text class="t-note" x="610.0" y="122.0" text-anchor="start">start 0.1%</text><polyline class="l4" points="60.0,270.0 77.3,270.0 94.7,270.0 112.0,270.0 129.3,270.0 146.7,270.0 164.0,270.0 181.3,270.0 198.7,270.0 216.0,270.0 233.3,270.0 250.7,270.0 268.0,270.0 285.3,270.0 302.7,270.0 320.0,270.0 337.3,270.0 354.7,270.0 372.0,270.0 389.3,270.0 406.7,270.0 424.0,270.0 441.3,270.0 458.7,270.0 476.0,270.0 493.3,270.0 510.7,270.0 528.0,270.0 545.3,270.0 562.7,270.0 580.0,270.0"/><rect class="s4" x="594" y="257" width="10" height="10" rx="2"/><text class="t-note" x="610.0" y="266.0" text-anchor="start">start 0%</text><line class="axis" x1="60" y1="270" x2="580" y2="270"/><text class="t-tick" x="320.0" y="312.0" text-anchor="middle">steps of practice, 16 tries in each</text></svg><figcaption>Our toy: each curve is the average of 200 runs. A start at 1% learns fast, a start at 0.1% needs patience, and a start at zero stays at zero.</figcaption></figure>

In half of the runs, a start at 1% reaches a chance of 90% within about 134 steps. At 0.1% it takes about 1,123. At exactly 0 it never moves. And at 0.01%, none of our 200 runs got there in 3,000 steps.

So the cold start has one job: **to lift the chance far enough above zero**. How far depends on how long you can practise. From 0.1% to 1%, the wait becomes about 8 times shorter. That is the worth of a better prompt in this toy.

> [!NOTE] A mistake to avoid
> "The model fails 99 times in 100, so the training data is useless." No. One success in 100 can be enough to start. But a check must be able to see it, and successes must not be so rare that practice ends before they come.

## Try it yourself

The habit has a chance of 0.1%. Guess first: how much does a group of 16 help against a group of 4? Then run this. In Python, `**` means "to the power of".

```python
p = 0.001
for group in (4, 16):
    print(group, f'{1 - (1 - p) ** group:.1%}')
```

<details><summary>What happens</summary>

A group of 4 has a good try in 0.4% of cases, and a group of 16 in 1.6%. So with groups of 4, you wait about 250 groups for the first good try.

For more, change `GROUP` to 4 in `v32_part8_cold.py`. From a start at 0.1%, the median goes from 1,123 to 1,446.5 steps (the script prints it rounded, as 1,446). But a step with 16 tries costs more. Count the tries: 1,123 × 16 = 17,968 against 1,446.5 × 4 = 5,786. In this toy, large groups save steps, and small groups save tries.

</details>

## Check yourself

<details><summary>What did DeepSeek have, and what was missing?</summary>

It had data with thinking and no tools, and data with tools and no marked thinking. For this step, the paper names none with both.

</details>

<details><summary>What is the one big difference between the responses of Table 7 and Table 8?</summary>

In Table 8 the tool calls happen inside the thinking tags, between thoughts.

</details>

<details><summary>All 16 tries of a group are good. What does the toy learn from this group?</summary>

Nothing. Every try has the same reward, so no try is better than another. It is the same as with 16 failed tries.

</details>

<details><summary>A try is good with chance 2%. How often does a group of 16 have a good one?</summary>

1 - 0.98^16 = 0.276, so in about 28 of 100 groups.

</details>

> [!TAKEAWAYS]
> - DeepSeek had data for thinking and data for tools, and wanted both together.
> - It joined the two with instructions, one for each kind of task.
> - Table 8 is one example, for programming. It allows up to 20 code runs inside the thinking tags.
> - The model followed it only "occasionally". The paper says that this was a basis for practice with a score.
> - A group of 16 tries has a good one in 14.9% of cases, even if 99 of 100 tries fail.
> - In our toy, a start at 1% learned the habit in about 134 steps. A start at 0.01% was too slow for 3,000 steps.

## The page on one map

<figure class="fig sketch mm"><svg viewBox="0 0 600 552" role="group" aria-label="Mind map: Cold start"><path class="sk-f0" d="M264 236L336 236Q352 236 352 252L352 300Q352 316 336 316L264 316Q248 316 248 300L248 252Q248 236 264 236Z"/><path class="sk-l0" d="M264.9 234.3 C277.5 238.5, 292.4 234.8, 336.1 238.1 M264.3 236 C287.7 235.8, 309.3 235.2, 335.2 235.2 M336 236 C345.4 235, 353.9 241.9, 351.2 250 M334.3 234.7 C345.4 234.1, 353.8 239.1, 351.2 253.1 M350 254.2 C352.9 268.9, 350.4 283.8, 351.8 301.8 M352.6 251.3 C352.8 265.7, 353.3 279.1, 352.5 299.7 M352 300 C353.5 310.6, 346.5 315.7, 335.7 315.7 M352.2 301.4 C349.6 312.2, 346.4 314.6, 336.1 318.2 M337 318.1 C309.6 313.7, 284.9 313.8, 266.1 316.8 M336.7 316.9 C313 316.1, 289.9 316, 263.9 316.8 M264 316 C254.8 315.5, 249.8 310.2, 250.1 298.9 M266 314.9 C252.2 316.8, 249.4 310.1, 246.4 302.5 M248.3 298 C248.4 290.5, 248.8 277.4, 247.1 252.9 M248.8 299.5 C248.9 287.9, 248.7 275.3, 247.1 252.9 M248 252 C247.6 243.1, 253.2 235.7, 266.1 236 M247.8 252.3 C248.4 241.3, 255.8 237.8, 263 234.7 M264 236 C264 236, 264 236, 264 236 M264 236 C264 236, 264 236, 264 236"/><text class="sk-t sk-b" x="300" y="270.1" font-size="19.5" text-anchor="middle">Cold</text><text class="sk-t sk-b" x="300" y="295.1" font-size="19.5" text-anchor="middle">start</text><g class="mm-b"><rect class="mm-hit" x="0" y="8.0" width="234" height="205.0" rx="10"/><path class="sk-lbad sk-thick" d="M248 266.0C242 266.0 242 28.5 236 28.5"/><path class="sk-lbad" d="M248 267.6C242 267.6 242 30.1 236 30.1"/><path class="sk-fbad" d="M11 8L223 8Q233 8 233 18L233 39Q233 49 223 49L11 49Q1 49 1 39L1 18Q1 8 11 8Z"/><path class="sk-lbad" d="M9.1 6.8 C55.1 9.6, 95.9 9.3, 221.5 6.8 M10.5 7.9 C84.2 10.1, 159.8 10.1, 222.9 7.3 M223 8 C228.8 6.6, 232.7 11, 233.5 19.7 M223.7 8.6 C232.1 7.5, 233.5 11, 233.7 20.2 M233 19.9 C233.5 26.3, 234.1 31.2, 232.6 41 M232.3 18.1 C232.2 24.1, 233.4 28.5, 233.4 39.9 M233 39 C231.6 45.3, 228.7 48.9, 221.7 51.2 M234.3 39.6 C231.9 44.3, 227.2 50, 220.7 46.7 M223.1 48.6 C146.5 51.1, 66.8 49.6, 12.9 50.1 M222.1 49.9 C172 48.2, 120 48.6, 11.9 48.8 M11 49 C5.9 50.8, 3 45.2, -0.7 37.6 M12.5 47.3 C4.8 51.1, 0 46.8, 3.3 40.2 M0.6 40.7 C3.1 30.3, 2.7 27, 1.4 19.3 M0.5 37.9 C0.5 30.5, 1 23.7, 1.3 18.6 M1 18 C1.7 13, 4.9 6.4, 12.3 6 M1.8 19.6 C2.5 10.6, 5.1 8.8, 12.6 9.7 M11 8 C11 8, 11 8, 11 8 M11 8 C11 8, 11 8, 11 8"/><text class="sk-t sk-b" x="117" y="35.1" font-size="19.5" text-anchor="middle">What was there?</text><g class="mm-n"><path class="sk-lbad" d="M7.9 54.9 C7.1 81.4, 9.4 111.6, 6.6 200.3 M6.8 52 C6 106.6, 5.1 162.3, 7.4 197.9"/><text class="sk-t" x="20" y="78" font-size="19.5" text-anchor="start">pile 1: thinking, no</text><text class="sk-t" x="20" y="103" font-size="19.5" text-anchor="start">tools</text><text class="sk-t" x="20" y="137" font-size="19.5" text-anchor="start">pile 2: tools, no</text><text class="sk-t" x="20" y="162" font-size="19.5" text-anchor="start">marked thinking</text><text class="sk-t" x="20" y="196" font-size="19.5" text-anchor="start">wanted: both together</text></g></g><g class="mm-b"><rect class="mm-hit" x="0" y="264.0" width="234" height="280.0" rx="10"/><path class="sk-l1 sk-thick" d="M248 286.0C242 286.0 242 297.0 236 297.0"/><path class="sk-l1" d="M248 287.6C242 287.6 242 298.6 236 298.6"/><path class="sk-f1" d="M11 264L223 264Q233 264 233 274L233 320Q233 330 223 330L11 330Q1 330 1 320L1 274Q1 264 11 264Z"/><path class="sk-l1" d="M10.7 264.7 C54.5 263, 94.8 264.8, 223.8 263.5 M11.2 264.4 C94.1 263.6, 178 264.5, 223.8 264.8 M223 264 C229.8 266, 233.3 269.4, 234.3 273.7 M222 264.1 C229.9 261.9, 235.1 269.1, 234.6 274.7 M233.6 272.7 C234 290.2, 231.7 308.8, 233.8 322 M232 274.5 C233.2 291.5, 232.6 309.3, 232.9 318.9 M233 320 C231.3 327.5, 227.8 329.8, 221.9 331.6 M234 320.8 C231.6 328.6, 231.5 329.2, 225.1 331.3 M224.3 331.1 C177.5 331.1, 132.9 331.9, 12.9 328.1 M223 330.9 C157.7 329.2, 91.6 329.9, 10.2 330.1 M11 330 C2.6 328, 3 327.3, 1.4 322 M10.4 328.4 C5.7 330.5, 1.8 327.4, 1.1 321.5 M2.9 319.7 C-1.2 307.3, 0.8 297.7, 2.2 271.9 M1.9 320.2 C1.5 302, 1.8 284.2, 0.5 274.1 M1 274 C2.5 265.7, 2.5 263.8, 11.4 265.8 M2.7 274.2 C2.2 269.3, 6.8 265.1, 9.4 266.2 M11 264 C11 264, 11 264, 11 264 M11 264 C11 264, 11 264, 11 264"/><text class="sk-t sk-b" x="117" y="291.1" font-size="19.5" text-anchor="middle">Three system</text><text class="sk-t sk-b" x="117" y="316.1" font-size="19.5" text-anchor="middle">prompts</text><g class="mm-n"><path class="sk-l1" d="M5.4 333.6 C7.5 375, 9.3 413.2, 4.9 532.1 M7.6 333.6 C8.2 374.9, 8.7 417.1, 6.1 530.6"/><text class="sk-t" x="20" y="359" font-size="19.5" text-anchor="start">Table 6: reason first</text><text class="sk-t" x="20" y="393" font-size="19.5" text-anchor="start">Table 7: a Python tool,</text><text class="sk-t" x="20" y="418" font-size="19.5" text-anchor="start">strict format</text><text class="sk-t" x="20" y="452" font-size="19.5" text-anchor="start">Table 8, an example:</text><text class="sk-t" x="20" y="477" font-size="19.5" text-anchor="start">tools inside the</text><text class="sk-t" x="20" y="502" font-size="19.5" text-anchor="start">thinking, at most 20</text><text class="sk-t" x="20" y="527" font-size="19.5" text-anchor="start">runs</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="8.0" width="234" height="230.0" rx="10"/><path class="sk-l3 sk-thick" d="M352 266.0C358 266.0 358 41.0 364 41.0"/><path class="sk-l3" d="M352 267.6C358 267.6 358 42.6 364 42.6"/><path class="sk-f3" d="M377 8L589 8Q599 8 599 18L599 64Q599 74 589 74L377 74Q367 74 367 64L367 18Q367 8 377 8Z"/><path class="sk-l3" d="M378.4 6.6 C419.9 8.2, 463.6 8.4, 588.3 8.3 M377.8 8.9 C427.6 7.1, 477.5 6.8, 588.6 8.3 M589 8 C596.8 9, 599.8 11.4, 601 20 M590.7 7.7 C593.7 9.3, 597.6 10.1, 601.5 17.1 M600.2 17.8 C599.2 29.5, 598.2 40.5, 600.9 65.9 M600 18.8 C599.4 30.9, 599.3 44.1, 598.3 63.2 M599 64 C596.9 72.7, 597.3 73.8, 588.2 74.9 M599.7 65 C597.3 70.8, 596.8 76.4, 590.4 74 M587.6 72.8 C532.1 77.9, 480.2 77.2, 378.9 73 M589.8 74.8 C507.5 75, 427.4 74.2, 376.4 74.3 M377 74 C369.7 72.5, 368.9 72.4, 365 64.9 M378.7 72.6 C372.6 72.9, 364.7 71, 364.8 65.8 M366.9 66 C366.1 46.4, 366 29.7, 369 16.9 M367.2 63.2 C366.6 55, 366.7 44.5, 367.8 17.7 M367 18 C365 10.8, 370.6 9.2, 376.5 9.2 M365.1 16.8 C367.9 11, 369.4 9.3, 377.3 5.7 M377 8 C377 8, 377 8, 377 8 M377 8 C377 8, 377 8, 377 8"/><text class="sk-t sk-b" x="483" y="35.1" font-size="19.5" text-anchor="middle">A group needs a good</text><text class="sk-t sk-b" x="483" y="60.1" font-size="19.5" text-anchor="middle">try</text><g class="mm-n"><path class="sk-l3" d="M373.3 79.7 C369.1 107.2, 370.4 137.8, 373.5 222.6 M372.1 78.2 C373.8 116.2, 373.5 152.7, 373 224"/><text class="sk-t" x="386" y="103" font-size="19.5" text-anchor="start">chance: 1 - (1 - p)^G</text><text class="sk-t" x="386" y="137" font-size="19.5" text-anchor="start">p = 1%, 16 tries:</text><text class="sk-t" x="386" y="162" font-size="19.5" text-anchor="start">14.9% of groups</text><text class="sk-t" x="386" y="196" font-size="19.5" text-anchor="start">score 1 or 0: all equal</text><text class="sk-t" x="386" y="221" font-size="19.5" text-anchor="start">teaches nothing</text></g></g><g class="mm-b"><rect class="mm-hit" x="366" y="264.0" width="234" height="280.0" rx="10"/><path class="sk-l4 sk-thick" d="M352 286.0C358 286.0 358 284.5 364 284.5"/><path class="sk-l4" d="M352 287.6C358 287.6 358 286.1 364 286.1"/><path class="sk-f4" d="M377 264L589 264Q599 264 599 274L599 295Q599 305 589 305L377 305Q367 305 367 295L367 274Q367 264 377 264Z"/><path class="sk-l4" d="M376.2 264.5 C419.3 261.6, 462.5 263.9, 590.6 265.1 M376.6 263.5 C435.6 265.5, 493.8 264.2, 589.4 263.8 M589 264 C597.8 264, 600.4 265.4, 597.4 274 M589 263.2 C596.6 263.7, 599.2 268.1, 597.3 271.6 M600.8 275 C599.7 278.5, 600.2 283.9, 597.7 296.9 M599.8 273 C598.3 282, 598.5 290, 600 294.4 M599 295 C600.9 300.4, 596.4 304.8, 588.4 305.3 M599.5 296.2 C596.9 299.9, 596.1 305.5, 589.7 303.6 M588.7 305.3 C524.6 303, 457.6 304.6, 378.9 304.8 M588.7 305.8 C535.6 306, 483.8 305.5, 376.7 305.5 M377 305 C370.8 304, 368.8 300.1, 367 294.9 M376.6 303.7 C368.4 307.4, 366.5 301.5, 367.7 297.2 M364.9 295 C366.4 289.2, 368.7 282.1, 365.3 273.9 M366.4 295.5 C366.8 289.4, 366.8 284.9, 366.9 273.2 M367 274 C365.8 268, 368.2 262.2, 375.6 264.6 M366 275.7 C367.7 269.7, 371.1 265.6, 379.2 262.2 M377 264 C377 264, 377 264, 377 264 M377 264 C377 264, 377 264, 377 264"/><text class="sk-t sk-b" x="483" y="291.1" font-size="19.5" text-anchor="middle">How practice helps</text><g class="mm-n"><path class="sk-l4" d="M371.1 308.5 C372.9 351.6, 369.7 399.1, 371.9 529.5 M372.9 309.7 C371.7 375.4, 372.7 441.5, 373.8 529.6"/><text class="sk-t" x="386" y="334" font-size="19.5" text-anchor="start">a mixed group makes</text><text class="sk-t" x="386" y="359" font-size="19.5" text-anchor="start">the good try more</text><text class="sk-t" x="386" y="384" font-size="19.5" text-anchor="start">likely</text><text class="sk-t" x="386" y="418" font-size="19.5" text-anchor="start">so the next one comes</text><text class="sk-t" x="386" y="443" font-size="19.5" text-anchor="start">sooner</text><text class="sk-t" x="386" y="477" font-size="19.5" text-anchor="start">a start at 0 never</text><text class="sk-t" x="386" y="502" font-size="19.5" text-anchor="start">moves, a tiny start is</text><text class="sk-t" x="386" y="527" font-size="19.5" text-anchor="start">slow</text></g></g></svg><figcaption>Instructions make the new behaviour happen now and then, and practice with a score makes it common.</figcaption></figure>

The model can now start to practise. It needs something to practise **on**: tens of thousands of tasks, each with a check that is hard to fool. Part 9 builds them.

## The paper and the code

[The paper](https://arxiv.org/abs/2512.02556) · [the model](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-v32)

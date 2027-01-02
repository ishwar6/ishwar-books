---
title: "One Number That Says This Head Copies"
description: "A table with 2.33 billion entries, and we want one number from it. Eigenvalues give it: they tell you whether what goes into a head comes back out."
part: 4.4
covers: "Summarizing OV/QK Matrices, Detecting Copying Behavior"
date: 2026-10-17
tags: [interpretability, transformers, skip-trigrams, copying, eigenvalues, circuits]
---

A head reads " cat" and says " cat" louder. That is copying, and you can see it in one column of its table. But the table has 48,262 columns, and there are eight heads. Nobody will read them all.

So the paper looks for one number for each head that says: "this one copies". It comes from an old idea of linear algebra, the eigenvalue. Here we build it from a table of two words.

The table in question is the **OV circuit** of a head: $$M=W_{\mathrm{U}} W_{\mathrm{OV}} W_{\mathrm{E}}$$. Its column for a word tells you how much each possible next word goes up [when the head reads that word](circuits-qk-and-ov-read-as-words.md).

## Making the tables smaller {§Summarizing OV/QK Matrices}

> [!PAPER] · Summarizing OV/QK Matrices
> [![The paragraph saying the expanded OV and QK matrices are enormous, with three reasons to expect better summaries: they are extremely low-rank, individual entries hint at cluster structure such as names attended from by and places from from, and copying is widespread](/img/papers/circuits/p4-summarizing.png)](/img/papers/circuits/p4-summarizing.png)
>
> **What it says:** the expanded matrices are "enormous, with easily billions of entries". Three reasons suggest that simpler summaries exist. They are "extremely low-rank": 50,000 × 50,000 but only rank $$d_\text{head}$$. Entries hint at "cluster structure": in one head, names have top queries like " by" and places have top queries like " from". And "Copying behavior is widespread in OV matrices".
>
> **What it means:**
>
> The first reason is the strongest. Each 512 × 512 matrix of a head [has rank 64](circuits-two-matrices-are-the-whole-head.md). The 48,262 × 48,262 circuit is that matrix with the embedding and the unembedding on its two sides. So its rank is still at most 64. A huge table that is really made of 64 directions should have a short description.
>
> The second reason is about groups. If all names behave alike and all places behave alike, the table has blocks. Our head 0.3 does this: on " in" it [looks back at places](circuits-qk-and-ov-read-as-words.md), and on " see" at names of people.

> [!DEFINITION] Rank
> The rank of a matrix is the number of independent directions its outputs can take. A 48,262 × 48,262 matrix of rank 64 can only produce outputs that are mixtures of 64 fixed vectors. It can be stored as two thin matrices, 48,262 × 64 and 64 × 48,262.

## Detecting copying with eigenvalues {§Detecting Copying Behavior}

> [!PAPER] · Detecting Copying Behavior
> [![The paragraphs saying copying is about mapping the same vector to itself, so it may fit a summary statistic, but that copying is a more complex concept than it first appears, as some heads copy gender, plurality or tense](/img/papers/circuits/p4-detect.png)](/img/papers/circuits/p4-detect.png)
>
> **What it says:** copying is "mapping the same vector to itself": a token raises its own probability. So it should fit some "summary statistic". But the right definition is hard to pin down. In slightly larger models, some heads copy "some mixture of gender, plurality, and tense". "So copying is actually a more complex concept than it might first appear."
>
> **What it means:**
>
> A copying head is a mirror: what goes in comes back out. For a matrix, "comes back out" has an exact meaning in linear algebra. That is why the paper hopes for a clean test.
>
> But think of a head that reads "she" and raises "her". Nothing is copied token by token. Still, the information "female" was copied. So the paper is careful: "copying" can mean the same token, a similar token, or the same property. Any one number will capture only some of these.

The exact meaning of "comes back out" is an eigenvector.

> [!DEFINITION] Eigenvector and eigenvalue
> A vector $$v$$ is an **eigenvector** of a square matrix $$M$$ if multiplying by $$M$$ only stretches it: $$Mv=\lambda v$$. The number $$\lambda$$ is its **eigenvalue**. If $$\lambda$$ is positive, $$M$$ keeps the direction of $$v$$; if negative, it flips it. Some matrices also have **complex** eigenvalues, which mean a rotation rather than a stretch.

> [!PAPER] · Detecting Copying Behavior
> [![The paragraphs proposing eigenvalues: for an OV circuit, a positive real eigenvalue means a combination of tokens that raises the logits of those same tokens; random matrices have as many positive as negative eigenvalues and many complex ones, but copying requires positive eigenvalues](/img/papers/circuits/p4-eigen.png)](/img/papers/circuits/p4-eigen.png)
>
> **What it says:** take an OV circuit $$M=W_{\mathrm{U}} W_{\mathrm{OV}}^h W_{\mathrm{E}}$$. An eigenvector with a positive eigenvalue is a combination of tokens "which increases the linear combination of logits of those same tokens". It is like a set of tokens which "mutually increase their own probability". A random matrix has an "equal number of positive and negative eigenvalues", and many complex ones. But "copying requires positive eigenvalues".
>
> **What it means:**
>
> An OV circuit takes tokens in and gives logits out, and both sides are indexed by the same 48,262 tokens. So it is a square matrix, and "the same vector" makes sense on both sides. An eigenvector is a group of tokens. A positive eigenvalue says: read this group, and the head raises this same group.
>
> The paper's examples of groups: all plural words, all words starting with one letter, or all spellings of one word (" Ralph", "Ralph", "RALPH"). An eigenvector can also have plus and minus parts, like "male words up, female words down". Then reading a male word raises male words and lowers female ones.
>
> Random matrices have no reason to prefer positive eigenvalues. So if a head has almost only positive ones, training made it so, and copying is the natural reason.

**A tiny example.** Take a vocabulary of two tokens, " cat" and " Cat". A head reads one of them and raises it by 2, and the other one by 1. Its OV circuit is

$$
M=\begin{bmatrix}2&1\\1&2\end{bmatrix}
$$

Try the vector $$v=(1,1)$$, "both spellings together". Then $$Mv=(2+1,\;1+2)=(3,3)=3v$$. So $$v$$ is an eigenvector with eigenvalue 3. The other eigenvector is $$(1,-1)$$ with eigenvalue 1. Both eigenvalues are positive: this head copies.

Now a head that swaps: reading " cat" raises " cats", and reading " cats" raises " cat". Its matrix is $$\begin{bmatrix}0&1\\1&0\end{bmatrix}$$, with eigenvalues $$+1$$ and $$-1$$. The vector $$(1,1)$$ is kept, but $$(1,-1)$$ is flipped. This head does not copy; it moves between two tokens. A third head, $$\begin{bmatrix}0&-1\\1&0\end{bmatrix}$$, raises token 2 when it reads token 1 and lowers token 1 when it reads token 2. Its eigenvalues are $$+i$$ and $$-i$$, complex, because the matrix turns vectors instead of stretching them.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="Three small panels. Copy: the arrow (1, 1) comes out as (3, 3), same way, three times as long. Swap: the arrow (1, -1) comes out as (-1, 1), backwards. Turn: the arrow (1, 0) comes out as (0, 1), on another line."><path class="sk-f0" d="M16 10L188 10Q196 10 196 18L196 308Q196 316 188 316L16 316Q8 316 8 308L8 18Q8 10 16 10Z"/><path class="sk-l0" d="M13.8 8.6 C52.3 11.5, 84.9 11.2, 186.3 8.6 M15.4 9.8 C75.1 11.9, 136.9 11.9, 187.9 9.2 M188 10 C192.4 8.6, 195.7 12.3, 196.5 19.7 M188.7 10.6 C195.8 9.5, 196.5 12.3, 196.7 20.2 M196 19.4 C197.5 108.8, 197.9 197, 195.7 309.5 M195.4 18.1 C193.4 96.2, 194.3 173.2, 196.3 308.7 M196 308 C194.6 313, 192.4 315.9, 186.7 318.2 M197.3 308.6 C194.9 312, 190.8 317, 185.7 313.7 M188.2 315.5 C126.2 318.1, 60.9 316.4, 18.2 317.3 M187 317 C146.8 315.3, 104.3 315.7, 17 315.8 M16 316 C12.3 317.8, 10 312.8, 6.3 306.6 M17.5 314.3 C11.2 318.1, 7 314.4, 10.3 309.2 M7.7 309.3 C9.4 210.4, 9.1 116.8, 8.3 19 M7.6 307.2 C5.9 200.1, 6.3 93.6, 8.2 18.4 M8 18 C8.7 14.4, 11.2 8.4, 17.3 8 M8.8 19.6 C9.5 12, 11.5 10.8, 17.6 11.7 M16 10 C16 10, 16 10, 16 10 M16 10 C16 10, 16 10, 16 10"/><text class="sk-t sk-b" x="102" y="42" font-size="23" text-anchor="middle">copy</text><path class="sk-l0 sk-dash" d="M22.9 151.9 C53.4 147.9, 87.7 148.9, 181.6 151.3 M21.8 149 C81.9 148.5, 140.3 150.1, 182.4 148.9"/><path class="sk-l0 sk-dash" d="M101.7 62.7 C104.5 95.5, 102.1 132.9, 102.9 237.5 M102.2 62.4 C101.8 130.3, 102.7 200.3, 102.9 238.9"/><path class="sk-l3 sk-thick" d="M100.4 149.6 C113.3 139.4, 128.2 125.2, 165.9 86.1 M102.6 149.6 C114.8 135.6, 129.4 121.8, 167.1 84.6"/><path class="sk-l3" d="M168.6 83.5 C167.6 86.8, 167.5 89.4, 164.6 96.7 M168.3 84.4 C167.5 87.4, 166.9 90.2, 164.7 96.7"/><path class="sk-l3" d="M168.1 84.6 C164.7 84.6, 162.6 85.7, 155.6 86.6 M167.7 84.1 C164.9 85.1, 161.6 85.6, 155.4 87.2"/><path class="sk-l1 sk-thick" d="M101.1 150.6 C106.5 144.4, 111.8 142.7, 125.9 129.2 M101.5 149.4 C108.1 144.6, 113.5 137, 124.5 127.8"/><path class="sk-l1" d="M123.2 127.8 C123.9 129.9, 122 133.7, 120.4 140.4 M124 128.3 C122.7 131.9, 122.2 135.7, 121.2 140.4"/><path class="sk-l1" d="M124.3 127.4 C121.2 129.1, 118.8 128.4, 111.4 131.9 M124.1 128 C120.2 129.1, 115.7 129.9, 111.1 130.9"/><text class="sk-t" x="102" y="268" font-size="19.5" text-anchor="middle">(1, 1) → (3, 3)</text><text class="sk-t sk-c3 sk-b" x="102" y="300" font-size="20" text-anchor="middle">3 times v</text><path class="sk-f0" d="M214 10L386 10Q394 10 394 18L394 308Q394 316 386 316L214 316Q206 316 206 308L206 18Q206 10 214 10Z"/><path class="sk-l0" d="M213.7 11.6 C249.4 10.1, 284 7.6, 387.4 10.3 M214.7 9.2 C272.8 10.2, 331.9 11.2, 385.7 8.9 M386 10 C392.8 8.4, 391.8 12.2, 393.6 17.1 M387.9 8.5 C391.4 9.9, 394.1 11.5, 393.7 18.3 M392.7 16.8 C393.7 97.3, 395.7 177.4, 392.6 309.4 M393.6 17.6 C391.2 88, 391.8 157.8, 393.3 308.7 M394 308 C393.1 311.6, 390.7 317.9, 385.8 317.5 M394.1 307.3 C394 311.4, 393.2 313.7, 388.3 317.5 M385.4 314.6 C319.4 318.9, 256.7 318.1, 216.1 317.3 M386.1 316.9 C325.4 317.8, 263.6 316.8, 212.9 317 M214 316 C210.7 318, 207.8 311.3, 206.9 306.4 M212.7 314.9 C208 316.1, 208.3 312.6, 205.8 308.2 M205.5 307.4 C204.7 195.2, 205.9 83.8, 205.6 19.1 M205.5 308.1 C206.4 203.8, 207 98.6, 206.6 17.7 M206 18 C206 10.6, 209.6 10.4, 213.5 11.9 M206.3 17.6 C206.2 11.4, 209.4 9.4, 216.5 11.4 M214 10 C214 10, 214 10, 214 10 M214 10 C214 10, 214 10, 214 10"/><text class="sk-t sk-b" x="300" y="42" font-size="23" text-anchor="middle">swap</text><path class="sk-l0 sk-dash" d="M218.4 150.4 C250.4 150.9, 282.4 149.6, 378.4 148.5 M221.1 150.5 C277.5 151.2, 335.6 151.6, 380.1 150.9"/><path class="sk-l0 sk-dash" d="M301.6 61.3 C300.4 96, 300.1 131.2, 299.7 239.2 M299.3 61.7 C303.1 129.3, 302.7 196.6, 300.6 238.6"/><path class="sk-lbad sk-thick" d="M300.3 148.1 C291.6 137.4, 280.5 128.1, 249 97.4 M299.6 148.9 C289.9 138.8, 278.4 129.4, 249.1 98.3"/><path class="sk-lbad" d="M247.7 98.5 C250.4 99.2, 252.6 99.1, 259.9 101.9 M248 98.1 C250.8 98.5, 254 99.4, 260.4 101.2"/><path class="sk-lbad" d="M247.2 98.1 C249.2 100.7, 249.4 102.9, 250.9 110.7 M248.1 97.8 C248.4 100.8, 249.4 103.9, 251.1 110.5"/><path class="sk-l1 sk-thick" d="M300.9 149.1 C309.8 160.3, 323.2 171.1, 352.6 200.5 M300.8 150.9 C314.7 164.7, 329 178.1, 352.3 201.5"/><path class="sk-l1" d="M351.9 201.3 C349.7 200.9, 346.6 200.9, 340.1 199.3 M351.6 202 C348.4 201.4, 344.6 200, 339.6 198.6"/><path class="sk-l1" d="M351.4 202.4 C350.8 200.2, 351 197.1, 348.5 189.2 M351.8 201.7 C350.9 198.3, 349.7 194.4, 348.5 189"/><text class="sk-t" x="300" y="268" font-size="19.5" text-anchor="middle">(1, −1) → (−1, 1)</text><text class="sk-t sk-cbad sk-b" x="300" y="300" font-size="20" text-anchor="middle">−1 times v</text><path class="sk-f0" d="M412 10L584 10Q592 10 592 18L592 308Q592 316 584 316L412 316Q404 316 404 308L404 18Q404 10 412 10Z"/><path class="sk-l0" d="M413.6 10.1 C446.4 13.3, 483 12.9, 584.2 12 M411.8 10.7 C470.5 8.6, 527 8.3, 583.4 10.9 M584 10 C588.7 8.3, 592.3 12.1, 590.6 19 M582.6 10.8 C587.1 10.3, 591.7 10.7, 590.7 16.4 M592.8 17.4 C593.2 89.1, 593.4 161.1, 592.9 309.2 M591.7 18.8 C590.7 81.4, 590.9 144.1, 592.1 308.7 M592 308 C591.6 314.6, 589.1 315.6, 584.9 316.9 M590.8 305.9 C593.1 315.8, 590.6 315.4, 585.8 316.4 M582.7 318 C516.9 315.2, 448.2 315.4, 414.1 317.3 M582.9 316.8 C538.4 315.7, 491.8 315.5, 411.1 315.9 M412 316 C404.8 318.1, 405.5 314.1, 403.1 306.1 M412.3 315.6 C404.8 314, 404.7 315.8, 406.4 307.1 M403.3 308.8 C403.3 237.9, 402.7 166.8, 402.8 19.1 M403.4 307.4 C402.8 205.9, 402 105.3, 403.4 18.6 M404 18 C403.4 11.2, 408 8, 414.1 11.5 M403.7 20 C402.9 10.9, 407.4 8, 410.3 11.1 M412 10 C412 10, 412 10, 412 10 M412 10 C412 10, 412 10, 412 10"/><text class="sk-t sk-b" x="498" y="42" font-size="23" text-anchor="middle">turn</text><path class="sk-l0 sk-dash" d="M418.3 149 C451.9 149.7, 481.4 150.5, 579.5 150.2 M418.1 149.9 C475.3 149.7, 530.8 148.8, 577.9 150.6"/><path class="sk-l0 sk-dash" d="M497.1 59.8 C496.4 96.6, 498 133.9, 496.4 236.5 M498.5 61.1 C497.5 128.2, 498 195.2, 498.4 238.4"/><path class="sk-l4 sk-thick" d="M495.8 151.1 C499.3 136.4, 496.3 127.7, 497.8 91.1 M498.9 150.4 C496.8 125.9, 496.9 102.1, 498.8 90.1"/><path class="sk-l4" d="M498.3 90 C498.8 92.9, 500.6 95.2, 505.1 100.9 M497.7 89.9 C499.7 92.3, 501.1 94.5, 504.4 101.1"/><path class="sk-l4" d="M497.9 89.6 C496.8 92.5, 495.8 93.7, 490.6 101.8 M497.8 90.4 C496.5 92.4, 494.6 95.5, 491.1 101"/><path class="sk-l1 sk-thick" d="M496.4 152.1 C507.9 149.8, 520.5 148, 557.3 150.2 M497.9 150.2 C513.3 149.6, 530.2 150, 558 149.3"/><path class="sk-l1" d="M558.6 150.3 C555.7 151, 553.6 152.1, 547.1 156.1 M558.1 149.8 C554.5 151.6, 551.6 154.2, 547 156.3"/><path class="sk-l1" d="M558.1 149.9 C556.3 148.1, 554.1 146.9, 547.6 143.7 M558.2 150.3 C554.8 148.3, 551.5 146, 547.2 143.6"/><text class="sk-t" x="498" y="268" font-size="19.5" text-anchor="middle">(1, 0) → (0, 1)</text><text class="sk-t sk-c4 sk-b" x="498" y="300" font-size="20" text-anchor="middle">a new line</text></svg><figcaption>The three small heads. An eigenvector keeps its line. In the copying head, the arrow comes out longer and points the same way: eigenvalue 3. In the swapping head, this arrow comes out backwards: eigenvalue −1. The turning head sends each arrow to another line, so its eigenvalues are complex.</figcaption></figure>

> [!DEFINITION] Complex number
> A number $$x+iy$$ with two parts, where $$i$$ is a number with $$i^2=-1$$. It can be drawn as a point in a plane: $$x$$ to the right, $$y$$ up. A real number is a point on the horizontal line. The **size** $$|x+iy|$$ is the distance from the centre, $$\sqrt{x^2+y^2}$$.

### One number for each head

The paper collapses all the eigenvalues of a head into one number. Add up the eigenvalues, and divide by the sum of their sizes:

$$
\text{copy score}=\frac{\sum_i\lambda_i}{\sum_i|\lambda_i|}
$$

Read it this way. The bottom adds up the sizes of the eigenvalues. The top adds them with their signs, so positive and negative ones cancel, and complex pairs $$x\pm iy$$ lose their imaginary parts. If every eigenvalue is positive, top and bottom are equal and the score is 1. If every one is negative, the score is −1. A random mix gives about 0.

For our three small heads: the copying head has eigenvalues 3 and 1, so the score is $$(3+1)/(3+1)=1$$. The swap head has $$+1$$ and $$-1$$: $$(1-1)/(1+1)=0$$. The rotating head has $$+i$$ and $$-i$$: the top is 0, so the score is 0.

### A trick to get the eigenvalues

A real OV circuit is 48,262 × 48,262. Finding all its eigenvalues directly would take a very long time. But the circuit is a product of a tall and a wide matrix, and a fact of linear algebra makes it small:

$$
M=\underbrace{(W_{\mathrm{U}} W_{\mathrm{O}})}_{48{,}262\times64}\;\underbrace{(W_{\mathrm{V}} W_{\mathrm{E}})}_{64\times48{,}262},\qquad \text{non-zero eigenvalues of }PQ=\text{non-zero eigenvalues of }QP
$$

Here $$P=W_{\mathrm{U}} W_{\mathrm{O}}$$ and $$Q=W_{\mathrm{V}} W_{\mathrm{E}}$$. The product $$QP$$ is only 64 × 64. So the 48,262 × 48,262 circuit has 64 eigenvalues that matter, and all the others are zero.

**A tiny example.** Let $$P=(1,2,0)$$ as a column and $$Q=(1,1,1)$$ as a row. Then $$PQ$$ is a 3 × 3 matrix with rows $$(1,1,1)$$, $$(2,2,2)$$ and $$(0,0,0)$$. Its eigenvalues are 3, 0 and 0. And $$QP=1+2+0=3$$, a 1 × 1 matrix with the single eigenvalue 3. The same non-zero eigenvalue, from a much smaller matrix.

**On the real model.** Our script checks the trick on a piece of head 0.0 small enough to do both ways: 300 tokens.

```text
  check on a 300-token piece of head 0.0: 300 x 300 has 300 eigenvalues; the 64 largest match the 64 x 64 ones to 3.8e-13; the other 236 are at most 6.8e-14
```

The 64 large eigenvalues agree to 0.0000000000004, and the other 236 are zero up to rounding. So the 64 × 64 matrix gives the full answer.

> [!TAKEAWAYS]
> - The OV circuit has the same words on both sides, so we can ask: does a group of words come back out?
> - A positive eigenvalue means yes: read the group, and the same group goes up. A negative one means it goes down.
> - The **copy score** is $$\sum\lambda_i/\sum|\lambda_i|$$. It is 1 if all eigenvalues are positive, and about 0 for a random matrix.
> - The circuit is a product of a tall and a wide matrix. So a 64 × 64 matrix has all of its non-zero eigenvalues.
> - Copying has many meanings: the same word, a cousin, or a property such as plural. One number cannot show them all.

## Check yourself

<details>
<summary>What is the copy score of a head with eigenvalues 4, 1 and −5?</summary>

The top is $$4+1-5=0$$, so the score is 0.

</details>

<details>
<summary>Why do pairs like +i and −i add nothing to the top of the score?</summary>

They cancel. But their sizes count at the bottom, so turning lowers the score.

</details>

<details>
<summary>Why are at most 64 of the 48,262 eigenvalues not zero?</summary>

The whole circuit passes through the 64 numbers of the head. Its rank is at most 64.

</details>

**Try it yourself.** Take $$M=\begin{bmatrix}3&1\\1&3\end{bmatrix}$$. Multiply it by $$(1,1)$$ and by $$(1,-1)$$. What are the eigenvalues, and what is the copy score? (4 and 2, so the score is 1.)

Next: we compute the score for real heads, and find [where it can fool us](circuits-what-the-copy-score-says.md).

## The paper and the code

[The paper](https://transformer-circuits.pub/2021/framework/index.html), section "Detecting Copying Behavior" · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/circuits)


---
title: "NSA, the Parent of DSA, Our Own Indexer Test, and V3.2 Today"
description: "Native Sparse Attention and its three branches, what DSA kept from it, an indexer built from scratch on a laptop, and V3.2 and Speciale today."
date: 2026-11-10
tags: [deepseek, sparse-attention, long-context, attention, inference]
series: "DeepSeek, From the Ground Up"
series_part: 19
motif: grid
accent: "#5fb3a1"
---

The three pages before this one covered DeepSeek Sparse Attention (DSA): [the scorer](deepseek-5-sparse-attention-and-v3-2.md), [the selection and what it saves](deepseek-what-sparse-attention-saves.md#how-much-does-this-save), and [the measured cost and the training](deepseek-sparse-attention-measured-and-trained.md#what-it-costs-the-measured-curves). In short, a small **lightning indexer** scores every earlier token, and the 128 attention heads read only the best 2,048. DSA arrived in DeepSeek-V3.2-Exp on 29 September 2025.

This page goes behind that design. It starts with the research paper that came first, and then tests the idea of an indexer on a laptop. It ends with the models that shipped in December 2025 and where they are today.

<figure class="fig sketch"><svg viewBox="0 0 600 300" role="img" aria-label="A timeline. February 2025: the NSA paper. September 2025: V3.2-Exp, the first model with DSA. December 2025: V3.2 and Speciale. April 2026: V4, which still uses DSA."><path class="sk-l0 sk-thick" d="M19.1 149.4 C133.6 151.8, 245.7 151.7, 583.3 149.4 M19.8 149.9 C216.7 152.8, 414.5 152.8, 584 149.7"/><path class="sk-l0" d="M584.3 150.7 C581.6 151.1, 580.2 152.8, 572.7 157.1 M583.9 149.7 C580 152.3, 575.6 155.4, 573 156.3"/><path class="sk-l0" d="M583.9 150.3 C582.2 148, 579.1 147.5, 573.2 143.1 M584.1 150.1 C579.6 147.1, 575.6 144.8, 573.2 143.6"/><circle class="sk-f1" cx="80" cy="150" r="11"/><path class="sk-l1" d="M79.2 139 C81.2 138.7, 83.1 140.2, 84.8 141.6 C86.4 143.1, 88.4 145.4, 89.1 147.7 C89.7 150, 89.5 153.3, 88.7 155.3 C87.9 157.3, 86.2 158.7, 84.1 159.6 C82.1 160.6, 78.7 161.6, 76.5 160.9 C74.3 160.3, 72 157.6, 70.9 155.8 C69.9 154, 69.9 152.4, 70.2 150 C70.6 147.5, 71.3 143.1, 73 141.2 C74.7 139.4, 79 139.4, 80.3 138.9 C81.6 138.3, 80.8 137.6, 80.7 137.9 M80 137.1 C81.9 136.6, 84.9 137.5, 86.4 139.4 C88 141.3, 88.9 145.9, 89.2 148.4 C89.6 150.9, 89.7 152.1, 88.6 154.3 C87.4 156.4, 84.1 160.5, 82.3 161.5 C80.4 162.5, 79.2 161, 77.6 160.2 C76 159.3, 73.9 158.3, 72.6 156.4 C71.3 154.5, 69.5 150.9, 69.6 148.6 C69.7 146.2, 71.7 144, 73.2 142.4 C74.7 140.8, 77.2 139.3, 78.6 138.9 C80 138.4, 81 139.6, 81.4 139.8"/><text class="sk-t sk-b" x="80" y="196" font-size="20" text-anchor="middle">Feb 2025</text><text class="sk-t" x="80" y="224" font-size="20" text-anchor="middle">NSA paper</text><text class="sk-t" x="80" y="250" font-size="20" text-anchor="middle"></text><circle class="sk-f3" cx="230" cy="150" r="11"/><path class="sk-l3" d="M227.1 139.8 C228.9 138.8, 231 138.6, 232.8 139.2 C234.6 139.8, 236.7 141.1, 238.1 143.3 C239.5 145.6, 241.1 149.9, 241.1 152.6 C241.1 155.2, 239.6 157.8, 238 159.5 C236.3 161.2, 233.7 162.7, 231.4 162.6 C229.1 162.4, 226.2 160.2, 224.4 158.7 C222.5 157.1, 220.6 155.7, 220.1 153.4 C219.7 151.2, 220.3 147.6, 221.8 145.2 C223.4 142.7, 227.8 139.8, 229.5 138.9 C231.1 138, 232 139.4, 231.9 139.7 M227.1 137.9 C229.2 136.9, 231.5 137.1, 233.8 138.6 C236.1 140.1, 239.8 144.1, 240.8 146.7 C241.8 149.3, 240.5 152.1, 239.7 154.2 C238.9 156.4, 237.8 158.2, 236.2 159.7 C234.5 161.1, 231.7 163.2, 229.6 162.8 C227.5 162.4, 225.1 159.4, 223.6 157.2 C222.2 155, 221 151.9, 221 149.7 C220.9 147.5, 222.3 145.8, 223.5 144 C224.6 142.2, 227.2 139.6, 227.9 138.9 C228.6 138.1, 227.8 139.5, 227.7 139.5"/><text class="sk-t sk-b" x="230" y="60" font-size="20" text-anchor="middle">Sep 2025</text><text class="sk-t" x="230" y="88" font-size="20" text-anchor="middle">V3.2-Exp</text><text class="sk-t" x="230" y="114" font-size="20" text-anchor="middle">first DSA</text><circle class="sk-f3" cx="380" cy="150" r="11"/><path class="sk-l3" d="M383.9 141.2 C386.1 141.9, 388.7 142.9, 389.7 144.8 C390.6 146.8, 390.1 150.8, 389.6 152.9 C389 155.1, 387.9 156.3, 386.2 157.6 C384.5 158.9, 381.5 160.7, 379.3 160.7 C377.2 160.7, 375.2 159.1, 373.5 157.4 C371.9 155.8, 369.9 153.4, 369.6 151 C369.2 148.6, 370.3 145, 371.5 143.1 C372.7 141.2, 374.3 139.9, 376.7 139.7 C379.1 139.4, 384.3 141.3, 385.9 141.8 C387.5 142.3, 386.4 142.8, 386.3 142.7 M377.6 140.1 C379.8 139.3, 382.5 138.2, 384.4 139.2 C386.2 140.1, 387.8 143.9, 388.8 145.8 C389.8 147.7, 390.9 148.8, 390.6 150.6 C390.2 152.4, 388.1 154.9, 386.6 156.6 C385.1 158.3, 383.5 160.6, 381.6 160.6 C379.6 160.7, 376.9 158.6, 374.9 156.9 C372.8 155.3, 370 152.3, 369.3 150.6 C368.6 148.8, 369.3 148.1, 370.7 146.4 C372 144.7, 376.2 141.2, 377.3 140.3 C378.4 139.3, 377.4 140.4, 377.4 140.6"/><text class="sk-t sk-b" x="380" y="196" font-size="20" text-anchor="middle">Dec 2025</text><text class="sk-t" x="380" y="224" font-size="20" text-anchor="middle">V3.2 and</text><text class="sk-t" x="380" y="250" font-size="20" text-anchor="middle">Speciale</text><circle class="sk-f4" cx="520" cy="150" r="11"/><path class="sk-l4" d="M521.9 140.4 C524.2 140.8, 527.3 142.2, 528.7 143.6 C530.1 145, 530.3 146.6, 530.1 148.6 C530 150.7, 529.2 154.2, 527.7 156.1 C526.3 157.9, 523.5 159.6, 521.5 160 C519.5 160.4, 517.7 159.2, 515.7 158.3 C513.7 157.4, 510.4 156.4, 509.4 154.4 C508.5 152.3, 509 147.9, 509.9 145.9 C510.8 143.8, 512.4 143, 514.5 142.1 C516.7 141.2, 521.4 140.8, 522.9 140.6 C524.3 140.3, 523.3 140.6, 523.2 140.6 M514.9 141.4 C516.5 140.2, 519.6 138.5, 521.5 139 C523.5 139.5, 524.9 142.6, 526.5 144.5 C528.1 146.5, 531.1 148.3, 531.1 150.5 C531.2 152.7, 528.6 156.2, 526.8 157.7 C525 159.1, 522 158.9, 520.3 159.4 C518.5 159.8, 517.8 161.3, 516.3 160.5 C514.8 159.8, 512.1 157.4, 511.3 154.8 C510.5 152.2, 511.1 147.2, 511.4 144.9 C511.8 142.6, 513.1 141.5, 513.5 140.8 C513.9 140.1, 513.3 140.9, 513.8 140.9"/><text class="sk-t sk-b" x="520" y="60" font-size="20" text-anchor="middle">Apr 2026</text><text class="sk-t" x="520" y="88" font-size="20" text-anchor="middle">V4 keeps</text><text class="sk-t" x="520" y="114" font-size="20" text-anchor="middle">DSA</text><text class="sk-t sk-cq" x="155" y="136" font-size="19.5" text-anchor="middle">7 months</text></svg><figcaption>In short: the idea took seven months from a research paper to the production model, and the next generation kept it.</figcaption></figure>

## Native Sparse Attention, the parent of DSA

NSA is a research paper by DeepSeek-AI and Peking University, posted on 16 February 2025 and published at ACL 2025. No released DeepSeek model used NSA exactly as published. But its ideas are the direct parents of DSA, and of the compressed attention in [V4](deepseek-6-v4-and-v4-1.md).

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · Figure 2 · page 3
> [![Figure 2 of the NSA paper: keys and values split into continuous blocks feed three branches, compression, selection with top-n block selection, and a sliding window, whose outputs are combined into a gated output; on the right, the attention masks of the three branches; the phrase three parallel attention branches is highlighted](/img/deepseek/papers/p5-nsa-figure2.png)](/img/deepseek/papers/p5-nsa-figure2.png)
>
> **What it says:** NSA processes the input "through three parallel attention branches". Earlier keys and values become compressed attention "for coarse-grained patterns", selected attention "for important token blocks", and sliding attention "for local context".
>
> **What it means:**
>
> Think of how you search a long book for one fact. First you skim the chapter titles (compression). Then you open the two or three chapters that look right and read them closely (selection). All the while you remember the last page you read (sliding window). NSA gives each query these three views and lets it mix them.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="A fan-out. One query looks at the past through three branches: summaries of blocks, 16 whole blocks, and the last 512 tokens. Each branch has a gate between 0 and 1, and the gated outputs are added into one output."><path class="sk-f2" d="M26 150L112 150Q124 150 124 162L124 202Q124 214 112 214L26 214Q14 214 14 202L14 162Q14 150 26 150Z"/><path class="sk-l2" d="M23.8 148.6 C45.1 150.8, 60.5 150.5, 110.3 148.6 M25.4 149.8 C55 150.8, 86.8 150.8, 111.9 149.2 M112 150 C119.1 148.6, 123.7 153.7, 124.5 163.7 M112.7 150.6 C122.4 149.5, 124.5 153.7, 124.7 164.2 M124 163.9 C124.6 176.2, 125.2 186.9, 123.6 204 M123.3 162.1 C123 173.2, 124.3 182.7, 124.4 202.9 M124 202 C122.6 209.7, 119.1 213.9, 110.7 216.2 M125.3 202.6 C122.9 208.7, 117.5 215, 109.7 211.7 M112.2 213.5 C81.6 215.4, 47.7 213.7, 28.2 215.3 M111 215 C91.6 213.6, 70 214, 27 213.8 M26 214 C19.6 215.8, 16 209.5, 12.3 200.6 M27.5 212.3 C18.5 216.1, 13 211.1, 16.3 203.2 M13.6 203.7 C16.1 187, 15.7 177.4, 14.4 163.3 M13.5 200.9 C13.3 186.4, 13.8 172.7, 14.3 162.6 M14 162 C14.7 155.7, 18.5 148.4, 27.3 148 M14.8 163.6 C15.5 153.3, 18.8 150.8, 27.6 151.7 M26 150 C26 150, 26 150, 26 150 M26 150 C26 150, 26 150, 26 150"/><text class="sk-t sk-b" x="69" y="188.8" font-size="20" text-anchor="middle">query</text><path class="sk-l0" d="M128.9 183.9 C140.4 157.1, 156.3 134.4, 195.6 65.3 M127.8 181 C155.1 137.3, 179.4 95.1, 196.4 62.9"/><path class="sk-l0" d="M195.9 64.3 C196.5 66, 195.7 69.4, 196.6 76.8 M196.1 64.1 C196.1 68.8, 196.5 74.3, 196.5 77.3"/><path class="sk-l0" d="M195.4 63.9 C193.3 65.8, 191.6 66.7, 183.9 71.1 M196.2 63.9 C193.4 65, 191.1 66.4, 184.3 70.5"/><path class="sk-f1" d="M214 30L360 30Q372 30 372 42L372 86Q372 98 360 98L214 98Q202 98 202 86L202 42Q202 30 214 30Z"/><path class="sk-l1" d="M215.6 28.5 C243.7 30.4, 274.4 30.6, 359.2 30.3 M215 31 C249.2 29.6, 283.6 29.3, 359.6 30.3 M360 30 C369.1 31, 372.8 34.1, 374 44 M361.7 29.7 C366 31.3, 370.6 32.7, 374.5 41.1 M373.2 41.8 C372.2 53.1, 371.3 63.6, 373.9 87.9 M373 42.8 C372.4 54.4, 372.2 66.9, 371.3 85.2 M372 86 C369.9 96, 369.7 97.8, 359.2 98.9 M372.7 87 C370.3 94.1, 369.1 100.4, 361.4 98 M358.4 96.6 C320 101.6, 285.6 100.8, 216.2 96.8 M360.9 99 C303.5 99.1, 248.6 98.1, 213.3 98.3 M214 98 C205.4 96.5, 203.9 95.7, 200 86.9 M215.7 96.6 C208.2 96.9, 199.7 94.3, 199.8 87.8 M201.9 88 C201 69.1, 201 53.2, 204 40.9 M202.2 85.2 C201.6 77.5, 201.7 67.3, 202.8 41.7 M202 42 C200 33.5, 206.2 31.2, 213.5 31.2 M200.1 40.8 C202.9 33.6, 205.1 31.3, 214.3 27.7 M214 30 C214 30, 214 30, 214 30 M214 30 C214 30, 214 30, 214 30"/><text class="sk-t sk-b" x="287" y="58" font-size="20" text-anchor="middle">summaries</text><text class="sk-t sk-cq" x="287" y="83.6" font-size="19.5" text-anchor="middle">of blocks</text><path class="sk-l0" d="M376.3 65.7 C381.6 64.2, 390.4 65.6, 414.5 62.6 M375.1 64.2 C386 64.8, 395.5 63.8, 414 64"/><path class="sk-l0" d="M413.7 64.2 C411.7 65, 409.8 67.3, 403.5 71.1 M413.8 63.8 C410.7 66.1, 407.4 67.4, 403 70.6"/><path class="sk-l0" d="M413.2 63.8 C412.4 62, 408.9 62, 402.4 57.1 M414 64.3 C410.3 62.1, 407.4 60.1, 403.2 57.1"/><circle class="sk-f0" cx="440" cy="64" r="22"/><path class="sk-l0" d="M431.2 43.4 C435.1 41.4, 441.3 42.9, 445.7 44.4 C450 45.9, 454.8 48.9, 457.4 52.5 C460 56.2, 461.7 61.9, 461.2 66.4 C460.7 71, 457.7 77, 454.5 80 C451.2 83, 446.3 84.5, 441.8 84.6 C437.3 84.7, 431.3 83.3, 427.5 80.6 C423.7 78, 420.3 73.3, 419.1 68.9 C417.9 64.5, 417.8 58.1, 420.2 54.1 C422.7 50, 430.7 46.3, 433.6 44.4 C436.4 42.5, 437.1 42.2, 437.2 42.4 M446.1 41.7 C450.5 42.7, 455.1 47.6, 457.5 51.3 C459.8 54.9, 460.3 59.1, 460.1 63.8 C460 68.5, 459.6 76.1, 456.7 79.5 C453.8 82.8, 447.4 83.8, 442.5 84.1 C437.6 84.5, 431 84.1, 427.4 81.8 C423.9 79.4, 422.4 74.4, 421.4 69.9 C420.5 65.5, 419.9 59.3, 421.6 55 C423.3 50.6, 427.6 45.8, 431.6 43.8 C435.7 41.7, 443.2 43, 445.6 42.8 C448.1 42.6, 446.5 42.2, 446.4 42.5"/><text class="sk-t sk-b" x="440" y="70.8" font-size="20" text-anchor="middle">g</text><path class="sk-l0" d="M465.7 65.6 C473.4 85.4, 480.4 103.7, 501.4 168.3 M466.7 63.2 C476.8 99.6, 488.8 136.1, 499.7 166.9"/><path class="sk-l0" d="M499.4 168.2 C497.5 166.2, 495.5 164, 489.6 159 M500.4 168.2 C496.2 164.8, 492.6 161.8, 490.2 159.8"/><path class="sk-l0" d="M500.6 167.7 C500.7 165, 501.1 162.5, 502.8 155.7 M499.7 167.9 C501.4 163, 502.4 158, 503.1 155.5"/><path class="sk-l0" d="M128.3 180.1 C143.7 180, 156.7 181.2, 197 181.4 M127.6 180.9 C142.4 181.2, 155.6 182.5, 197.1 182.3"/><path class="sk-l0" d="M195.7 182.5 C193.6 183.8, 191.1 184.4, 184.1 189.4 M196 182.1 C193.4 183.2, 191.2 185, 184.6 188.7"/><path class="sk-l0" d="M195.2 182.1 C194.2 180.8, 191.6 179.2, 184.6 175.4 M196.1 181.8 C193 179.9, 190.4 178.3, 184.8 175.2"/><path class="sk-f3" d="M214 148L360 148Q372 148 372 160L372 204Q372 216 360 216L214 216Q202 216 202 204L202 160Q202 148 214 148Z"/><path class="sk-l3" d="M214.9 147.1 C242.1 148.6, 274.3 149, 360.6 146.5 M214.8 148.9 C254.1 148, 293.8 147.4, 360.3 147.5 M360 148 C368 147.8, 371.5 150, 373.9 161.9 M361.2 149.5 C366.6 148.1, 371.8 152, 374.4 160.7 M372.2 161.9 C370.8 171.1, 373.3 183.4, 373.6 205.7 M373 160.5 C373.4 174.9, 373 191.2, 371.8 203.5 M372 204 C369.9 213.8, 369.1 217.8, 360.5 215.6 M371.2 203.8 C371 209.7, 367.8 218.2, 360.2 218.4 M358.9 215.4 C311.3 219.1, 267.4 217.4, 216.1 215.9 M360.8 216.8 C306.6 215.1, 255 215.5, 213.8 215.5 M214 216 C206.9 215.1, 203.6 213.3, 200.2 203.7 M215.3 215.4 C207.9 216.4, 199.9 210, 200.2 205.2 M204.1 205.9 C201.7 190, 201.7 171.3, 203.7 160 M201.2 203.5 C201.6 194.6, 201.9 185.3, 202.5 160.4 M202 160 C200.1 153.2, 204.3 148.2, 215.2 148.2 M200.4 159.7 C201.4 153.8, 206.7 148.1, 212 145.9 M214 148 C214 148, 214 148, 214 148 M214 148 C214 148, 214 148, 214 148"/><text class="sk-t sk-b" x="287" y="176" font-size="20" text-anchor="middle">16 whole</text><text class="sk-t sk-cq" x="287" y="201.6" font-size="19.5" text-anchor="middle">blocks</text><path class="sk-l0" d="M375.7 180 C384.3 180.3, 390.2 181.9, 415.9 183.1 M375 182.1 C387.2 182.8, 398.1 181.6, 414.7 181.2"/><path class="sk-l0" d="M413.4 182.4 C411.1 184.1, 409.7 184.9, 402.5 188.5 M413.8 181.7 C410.3 184.2, 406.7 186.5, 402.5 188.3"/><path class="sk-l0" d="M414.6 182 C411.8 181, 410.4 179.5, 402.9 176 M413.9 182.2 C410.7 180, 406.6 177.6, 402.7 175.6"/><circle class="sk-f0" cx="440" cy="182" r="22"/><path class="sk-l0" d="M434.4 162 C438.4 160.6, 445.4 161.2, 449.6 162.8 C453.8 164.5, 457.7 167.9, 459.5 172 C461.3 176.2, 461.6 183.1, 460.3 187.7 C459 192.4, 455.4 197.5, 451.7 200 C448.1 202.4, 442.8 202.9, 438.3 202.4 C433.8 201.9, 427.6 200.1, 424.5 196.9 C421.5 193.7, 420 187.6, 419.9 183.3 C419.8 178.9, 420.8 174.5, 424.1 170.7 C427.4 167, 436.9 162.4, 440 161 C443 159.6, 442.4 162.2, 442.3 162.5 M428.5 162.8 C432.4 160.3, 440.8 160.3, 445.2 161.4 C449.6 162.6, 452.4 166.2, 455 169.6 C457.6 173, 460.6 177.4, 460.6 181.9 C460.6 186.3, 458.2 192.7, 455 196.2 C451.9 199.7, 445.8 201.8, 441.8 202.7 C437.7 203.6, 434 203.6, 430.5 201.4 C427 199.2, 422.2 194.4, 420.7 189.6 C419.2 184.9, 420 177.1, 421.4 172.9 C422.8 168.8, 427.6 166.2, 428.9 164.8 C430.3 163.5, 429.1 164.9, 429.7 165"/><text class="sk-t sk-b" x="440" y="188.8" font-size="20" text-anchor="middle">g</text><path class="sk-l0" d="M465.1 179.8 C472.1 181.6, 480.6 183.7, 498.4 180.5 M466.5 181.1 C478.7 182.1, 492 182.8, 500.4 182.4"/><path class="sk-l0" d="M499.2 182.4 C498.2 182.8, 494.9 185.3, 488.8 189.1 M500.3 182.2 C495.3 184.5, 490.9 187.2, 489.2 188.7"/><path class="sk-l0" d="M500.3 182 C497.3 181.3, 495.4 180, 489.2 175.1 M499.7 181.9 C497.9 180.4, 495.3 178.7, 488.5 175.2"/><path class="sk-l0" d="M127.7 180.8 C142.2 207.4, 156.7 228, 194 301.9 M127.5 183 C144.8 209.8, 160.5 239.2, 195.5 299.5"/><path class="sk-l0" d="M195.4 300.7 C193 298.8, 190.9 296.9, 184.4 293.8 M196 300.1 C192.8 298, 190.3 296.5, 184.6 293.4"/><path class="sk-l0" d="M196.6 300.3 C195.9 297.1, 196.1 294.3, 196.5 286.4 M196.1 299.8 C195.7 295.9, 196.1 293, 196.4 286.6"/><path class="sk-f4" d="M214 266L360 266Q372 266 372 278L372 322Q372 334 360 334L214 334Q202 334 202 322L202 278Q202 266 214 266Z"/><path class="sk-l4" d="M214.3 265.8 C244.8 262.9, 274.1 263.5, 362 267 M214.7 266.8 C259 266.5, 303.9 265.6, 360.9 266.9 M360 266 C367 264.6, 370.1 270.3, 373.7 279.7 M360.7 265 C367.1 264.9, 373 271.3, 374.3 280.4 M371.2 277.5 C373.8 289.2, 371 303.2, 373.4 323.4 M372.9 278.2 C372.1 288.8, 371.6 297.8, 372.2 321.8 M372 322 C370 331.6, 368.6 333.4, 361.9 332.4 M374.2 320.6 C371.8 330.3, 366.4 336, 359.1 333.9 M359.5 334.2 C302.7 336.5, 249.2 334.1, 216.1 334.9 M360.6 334.7 C309.6 335, 259.3 334.4, 214.2 334.9 M214 334 C204.1 333.8, 203.3 330.8, 200.4 320.4 M214.8 334.1 C207.6 335.8, 200 330.9, 200.5 322.5 M201.8 323.7 C203.5 306.6, 203.5 293.9, 203.5 279.1 M202.5 321.9 C201.7 311.8, 202.1 301.1, 202.2 277 M202 278 C200.3 268.5, 206.7 265.3, 212.5 265.2 M200.8 278.7 C199.8 268.9, 208.4 264.9, 214.8 264.1 M214 266 C214 266, 214 266, 214 266 M214 266 C214 266, 214 266, 214 266"/><text class="sk-t sk-b" x="287" y="294" font-size="20" text-anchor="middle">the last</text><text class="sk-t sk-cq" x="287" y="319.6" font-size="19.5" text-anchor="middle">512 tokens</text><path class="sk-l0" d="M375.1 298.6 C382.6 301.8, 390.1 299.1, 412.9 299.3 M377 300 C388.3 300.9, 400.7 299.4, 413.2 300.7"/><path class="sk-l0" d="M413.2 300.7 C412.1 301.5, 409.7 302.4, 402.9 307.4 M413.7 299.7 C409.9 302.4, 405.9 304.8, 402.7 306.8"/><path class="sk-l0" d="M414.3 300.3 C411.2 298.6, 410.3 297.2, 403.4 293.3 M413.9 300.2 C410.2 297.7, 405.8 295, 402.9 293.3"/><circle class="sk-f0" cx="440" cy="300" r="22"/><path class="sk-l0" d="M437.7 278.9 C441.7 278.2, 447.2 279.3, 451.1 281.8 C455 284.3, 459.7 289.4, 461 293.9 C462.3 298.4, 460.9 304.6, 458.9 308.8 C456.8 313.1, 452.7 317.6, 448.7 319.4 C444.7 321.2, 439.3 320.7, 434.8 319.6 C430.4 318.5, 424.6 316.4, 422 312.8 C419.3 309.2, 418.4 302.2, 419.1 297.7 C419.8 293.2, 422.6 288.8, 426.2 285.6 C429.9 282.4, 438.2 279.3, 441.1 278.5 C443.9 277.6, 443.7 280, 443.4 280.3 M436.3 279.3 C440.2 278.4, 445 280.3, 449.2 282.6 C453.4 285, 459.4 289.6, 461.3 293.5 C463.2 297.4, 462.9 302.2, 460.7 306.1 C458.6 310, 452.3 314.6, 448.4 317 C444.5 319.3, 441.2 320.9, 437.2 320.2 C433.3 319.4, 427.7 316, 424.8 312.3 C421.8 308.6, 419.2 302.1, 419.3 298 C419.4 293.8, 422.1 290.6, 425.1 287.4 C428.1 284.3, 435.4 280.4, 437.5 279.1 C439.6 277.8, 438.1 279.2, 437.8 279.7"/><text class="sk-t sk-b" x="440" y="306.8" font-size="20" text-anchor="middle">g</text><path class="sk-l0" d="M464.4 298.5 C475.6 276.9, 481.1 258.3, 499.8 197 M466.4 299 C472.4 278.2, 480.2 256.6, 501 195.6"/><path class="sk-l0" d="M500.6 196.6 C500.4 199.1, 500.4 201.3, 503.3 208.4 M500.3 196.1 C500.3 198.8, 501 201.7, 502.7 208.4"/><path class="sk-l0" d="M500.1 196.2 C498.5 197.8, 495.9 199.7, 489.5 205.2 M499.6 195.8 C497.7 198, 495.2 200.6, 490.1 204.2"/><path class="sk-f0" d="M516 150L576 150Q588 150 588 162L588 202Q588 214 576 214L516 214Q504 214 504 202L504 162Q504 150 516 150Z"/><path class="sk-l0 sk-hatch" d="M506.9 153.1 C506.9 153.1, 506.9 153.1, 506.9 153.1 M506.9 153.1 C506.9 153.1, 506.9 153.1, 506.9 153.1 M505.4 166.5 C510.1 162.3, 515.6 158, 517.4 154.4 M507.7 167.1 C510.7 162, 512.6 159.1, 519.5 153.7 M508.9 180.2 C510.9 174.1, 519.6 167.1, 530.1 152.7 M507.5 180.3 C511.3 174.3, 518.1 168.1, 530.2 153.9 M507.8 194.3 C520.2 178, 534.3 159.4, 541 151.1 M506.6 194.4 C517.3 182.9, 527.1 170.3, 543.4 153.1 M508 207.7 C516.3 193.4, 527.4 183.8, 555.8 152.4 M507.9 207.3 C523.7 189, 539.8 169.3, 555.3 153.6 M515.7 212.2 C533.9 188.5, 551.9 168.5, 565.9 153.3 M516.8 211.1 C531.2 194.8, 544.5 179.1, 565.5 152.3 M528.6 211.4 C544.2 193.1, 559.1 175.9, 579.7 151.8 M527.6 211.8 C539.3 199.3, 551.6 185.6, 577.6 152.1 M537.2 211.8 C553 197.3, 561.7 184.5, 587.5 159.8 M539.8 212.4 C548.6 201.2, 559.1 189.5, 585.6 159.2 M550.8 213.5 C563.9 198.5, 576.2 180.9, 586.5 171.1 M551.1 211 C562 199.3, 574.8 184.4, 585.9 172.7 M562 209.5 C571.9 204.5, 576.5 195, 586.2 185.2 M563.2 212.2 C570.2 205.4, 575 198.5, 586 186 M575 209.9 C580.7 207.1, 584.6 203.5, 585.1 200.7 M576.2 211.8 C577.5 208.8, 579.7 205.8, 585.8 200.1"/><path class="sk-l0" d="M513.8 148.3 C528.6 149.1, 538.3 151.9, 576.7 148.3 M515.7 150.1 C533.2 149.8, 552.3 149.9, 576.7 150.7 M576 150 C585.3 148.4, 588.6 154.2, 588.8 161.1 M577.8 151.3 C585.9 149.3, 588.6 154.5, 589.4 162.5 M589.9 162.3 C588 172.2, 587.2 181.1, 587.9 203.2 M589 161.6 C587.8 170, 588.9 179.8, 586.9 201.8 M588 202 C586.5 210.2, 584.9 215.5, 574.6 216.1 M589 203.7 C588.9 209.7, 581.7 212.7, 574.6 212.7 M574.7 213.3 C552.1 216.5, 530.8 215, 518 214.9 M575.5 214.5 C560.1 214.3, 546.6 212.3, 516.4 213.9 M516 214 C506.5 214, 505.1 209.2, 505 200.2 M514 214.8 C508.4 213.8, 505.4 209, 505.1 201.5 M503.6 201.2 C506.1 186.9, 503.6 171.2, 504.5 163.2 M504.3 200.9 C502.6 194.1, 503.3 184.9, 504.7 162.2 M504 162 C506 153.2, 509.1 151.3, 517.2 148.8 M502.2 160.7 C505.5 152.3, 510.3 147.5, 517.7 147.8 M516 150 C516 150, 516 150, 516 150 M516 150 C516 150, 516 150, 516 150"/><text class="sk-t sk-b" x="546" y="176" font-size="20" text-anchor="middle">one</text><text class="sk-t sk-b" x="546" y="201.6" font-size="20" text-anchor="middle">output</text><text class="sk-t sk-cq" x="440" y="368" font-size="19.5" text-anchor="middle">g: a gate, 0 to 1</text></svg><figcaption>In short: one query looks at the past in three ways at once, and three gates decide how much of each view goes into the output.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 680 330" role="img" aria-label="NSA splits attention into compression, selection and sliding-window branches and mixes them with learned gates"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Native Sparse Attention: one query, three views of the past</text><text class="t-muted" x="20.0" y="64.0" text-anchor="start">earlier tokens</text><rect class="box" x="120.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="137.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="154.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="171.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="188.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="205.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="222.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="239.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="256.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="273.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="290.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="307.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="324.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="341.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="358.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="375.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="392.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="409.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="426.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="443.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="460.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="477.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="494.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-2" x="511.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="528.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="545.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="562.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box" x="579.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-3" x="596.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-3" x="613.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-3" x="630.0" y="50.0" width="15.0" height="22.0" rx="3"/><rect class="box-3" x="647.0" y="50.0" width="15.0" height="22.0" rx="3"/><line class="axis" x1="121.0" y1="78.0" x2="185.0" y2="78.0"/><line class="axis" x1="189.0" y1="78.0" x2="253.0" y2="78.0"/><line class="axis" x1="257.0" y1="78.0" x2="321.0" y2="78.0"/><line class="axis" x1="325.0" y1="78.0" x2="389.0" y2="78.0"/><line class="axis" x1="393.0" y1="78.0" x2="457.0" y2="78.0"/><line class="axis" x1="461.0" y1="78.0" x2="525.0" y2="78.0"/><line class="axis" x1="529.0" y1="78.0" x2="593.0" y2="78.0"/><line class="axis" x1="597.0" y1="78.0" x2="661.0" y2="78.0"/><text class="t-muted" x="120.0" y="94.0" text-anchor="start">blocks of l = 32 tokens (drawn as 4)</text><line class="edge" x1="150.0" y1="112.0" x2="150.0" y2="138.0" marker-end="url(#ah)"/><rect class="box-1" x="60.0" y="140.0" width="180.0" height="92.0" rx="10"/><text class="t-note" x="150.0" y="162.0" text-anchor="middle">Compression</text><text class="t-tick" x="150.0" y="184.0" text-anchor="middle">each block -&gt; 1 key</text><text class="t-tick" x="150.0" y="200.0" text-anchor="middle">by a small MLP</text><text class="t-tick" x="150.0" y="216.0" text-anchor="middle">coarse view of all</text><line class="edge" x1="150.0" y1="234.0" x2="330.0" y2="268.0" marker-end="url(#ah)"/><line class="edge" x1="360.0" y1="112.0" x2="360.0" y2="138.0" marker-end="url(#ah)"/><rect class="box-2" x="270.0" y="140.0" width="180.0" height="92.0" rx="10"/><text class="t-note" x="360.0" y="162.0" text-anchor="middle">Selection</text><text class="t-tick" x="360.0" y="184.0" text-anchor="middle">top-n blocks, using</text><text class="t-tick" x="360.0" y="200.0" text-anchor="middle">the compressed scores</text><text class="t-tick" x="360.0" y="216.0" text-anchor="middle">fine view of a few</text><line class="edge" x1="360.0" y1="234.0" x2="330.0" y2="268.0" marker-end="url(#ah)"/><line class="edge" x1="570.0" y1="112.0" x2="570.0" y2="138.0" marker-end="url(#ah)"/><rect class="box-3" x="480.0" y="140.0" width="180.0" height="92.0" rx="10"/><text class="t-note" x="570.0" y="162.0" text-anchor="middle">Sliding window</text><text class="t-tick" x="570.0" y="184.0" text-anchor="middle">last w = 512</text><text class="t-tick" x="570.0" y="200.0" text-anchor="middle">tokens</text><text class="t-tick" x="570.0" y="216.0" text-anchor="middle">local view</text><line class="edge" x1="570.0" y1="234.0" x2="330.0" y2="268.0" marker-end="url(#ah)"/><rect class="box-on" x="250.0" y="270.0" width="160.0" height="44.0" rx="10"/><text class="t-note" x="330.0" y="297.0" text-anchor="middle">gated sum</text><text class="t-muted" x="430.0" y="290.0" text-anchor="start">gates g in [0, 1] come from an MLP + sigmoid</text><text class="t-muted" x="430.0" y="306.0" text-anchor="start">of the query token</text></svg><figcaption>NSA in one picture. The past is cut into blocks. Compression turns each block into one summary key. Selection reads a few whole blocks in full. A sliding window keeps the most recent tokens. Learned gates mix the three outputs.</figcaption></figure>

### The gated sum

Each branch runs its own ordinary attention over its own small set of keys and values. Then a tiny network looks at the current token and decides how much to trust each branch. This is Equation 5 of the paper, with the three branches written out:

$$
o^*_t = \sum_{c \,\in\, \{\text{cmp},\, \text{slc},\, \text{win}\}} g^c_t \cdot \mathrm{Attn}\big(q_t,\ \tilde K^c_t,\ \tilde V^c_t\big)
$$

- $$o^*_t$$ is the output of NSA for token $$t$$.
- $$c$$ names a branch: compression (cmp), selection (slc) or the sliding window (win).
- $$\tilde K^c_t$$ and $$\tilde V^c_t$$ are the keys and values that branch $$c$$ lets token $$t$$ see.
- $$\mathrm{Attn}$$ is normal attention of the query $$q_t$$ over those keys and values.
- $$g^c_t$$ is the **gate** of branch $$c$$, a number between 0 and 1. A small MLP with a sigmoid makes it from token $$t$$. The sigmoid, $$\sigma(x) = 1 / (1 + e^{-x})$$, turns any number into one between 0 and 1, and $$x = 0$$ gives 0.5. Each gate is computed on its own, so the three need not add up to 1.

**By hand.** Let each branch output one number: compression 2.0, selection 5.0, window 1.0. Let the gates be 0.1, 0.8 and 0.5. Then $$o^* = 0.1 \times 2.0 + 0.8 \times 5.0 + 0.5 \times 1.0 = 0.2 + 4.0 + 0.5 = 4.7$$. This token trusts the selected blocks most. The paper does not publish gate values of its trained model, so there are no real numbers to put in here.

The gates are numbers between 0 and 1, not a choice of one branch. So the model can blend the three views, and each branch gets a gradient through its own output. The choice of blocks is still a hard cut. But the scores behind it come from the compression branch, and that branch learns. So the whole design can be trained from the start.

### Branch 1: compression

Take a block of consecutive keys, feed them to a small network, and get one key that stands for the whole block. It works like a chapter summary. This is Equation 7 of the paper:

$$
\tilde K^{\text{cmp}}_t = \Big\{\, \varphi\big(k_{id+1\,:\,id+l}\big) \;\Big|\; 0 \le i \le \Big\lfloor \frac{t - l}{d} \Big\rfloor \Big\}
$$

- $$\varphi$$ is a small learned network (an MLP that also knows each key's place inside the block).
- $$k_{id+1\,:\,id+l}$$ is one block: the keys from number $$id+1$$ to number $$id+l$$.
- $$l$$ is the block length, and $$d$$ is the stride, the distance between the starts of two blocks.
- $$i$$ counts the blocks, and the floor brackets $$\lfloor\ \rfloor$$ round down. The last block must end inside the text, so $$id + l \le t$$. Solve that for $$i$$, and the limit $$(t - l)/d$$ comes out.

**By hand.** Take $$t = 8$$ keys, blocks of $$l = 4$$ and a stride of $$d = 2$$. The index $$i$$ runs from 0 to $$\lfloor (8 - 4) / 2 \rfloor = 2$$. The three blocks are keys 1 to 4, keys 3 to 6 and keys 5 to 8. So 8 keys become 3 compressed keys, and the blocks overlap by half.

**The real numbers.** NSA uses $$l = 32$$ and $$d = 16$$. At $$t = 65{,}536$$ that gives $$\lfloor 65{,}504 / 16 \rfloor + 1 = 4{,}095$$ summary keys. The query attends to these summaries, so it sees the whole past at low resolution.

### Branch 2: selection, in whole blocks

The compression branch does more than give a coarse view. Its attention scores already say which parts of the past matter. NSA reuses them as importance scores for **selection blocks** of 64 tokens. It then reads the top 16 blocks in full. So NSA needs no separate scorer: the scores are a by-product of the compression branch.

The two kinds of blocks do not line up. Compression blocks are 32 tokens long and start every 16 tokens. Selection blocks are 64 tokens long and lie side by side. So each selection block adds up the weights of the compression blocks that overlap it. The paper's Equation 9 does this with a double sum:

$$
b_j = \sum_{m=0}^{l'/d - 1}\ \sum_{n=0}^{l/d - 1} p_{\,(l'/d)\,j \,-\, m \,-\, n}
$$

$$p_i$$ is the attention weight that the query gave to compressed key $$i$$, and $$b_j$$ is the importance of selection block $$j$$, for one head. Both kinds of block are counted from 1. A compression block that does not exist, at either end of the text, counts as 0. $$l' = 64$$ is the length of a selection block.

To read the sum, cut the text into pieces of $$d = 16$$ tokens. A selection block has $$64 / 16 = 4$$ pieces, and $$m$$ walks over them. A compression block covers $$32 / 16 = 2$$ pieces, so each piece lies in two compression blocks, and $$n$$ walks over those. The index $$4j - m - n$$ is $$4j$$ in one case ($$m = n = 0$$) and $$4j - 4$$ in one case ($$m = 3$$, $$n = 1$$). Each number between them comes up twice:

$$
b_j = p_{4j-4} + 2\,p_{4j-3} + 2\,p_{4j-2} + 2\,p_{4j-1} + p_{4j}
$$

So the factor 2 marks a compression block that lies fully inside, and 1 marks one that lies half inside. Check it for $$j = 2$$, the tokens 65 to 128. Compression blocks 5, 6 and 7 lie inside, and blocks 4 (tokens 49 to 80) and 8 (113 to 144) lie half inside. By hand: the five weights 0.1, 0.2, 0.3, 0.2 and 0.1 give $$0.1 + 0.4 + 0.6 + 0.4 + 0.1 = 1.6$$. The paper prints no weights of its trained model.

Of the 16 blocks, three are fixed: the very first block and the two most recent ones. The other 13 go to the blocks with the largest importance.

Why whole blocks and not single tokens? The answer is the hardware.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.3.2 · page 7
> [![The blockwise selection paragraph, with significantly higher throughput for continuous block accesses compared to random index-based reads highlighted](/img/deepseek/papers/p5-nsa-blockwise.png)](/img/deepseek/papers/p5-nsa-blockwise.png)
>
> **What it says:** "Blockwise selection is crucial to achieve efficient computation on modern GPUs", because GPUs show "significantly higher throughput for continuous block accesses compared to random index-based reads". Blocks also suit the GPU's Tensor Cores.
>
> **What it means:**
>
> GPU memory works like a warehouse where a forklift carries a full pallet in one trip. Ask for 64 boxes that sit next to each other and you get them in one trip. Ask for 64 boxes scattered over the warehouse and you need many trips for the same amount of goods. Reading contiguous blocks keeps the memory bus full.
>
> This is what "hardware-aligned" in the title means. The method is designed around how the chip moves data, not only around how many multiplications it saves. DSA, a few months later, would drop the blocks and pick single tokens. It could do that only because its latent entries are large and shared by all heads.

A second hardware rule decides **who** chooses the blocks. When heads share one cache, as in GQA or MQA ([Attention, Part 2](attention-2-mqa-gqa-mla.md)), NSA adds up the importance scores of all heads in a group (Equation 10). So the whole group picks the same blocks. If 16 heads each picked their own 16 blocks, the group could load 256 blocks, and the saving would be gone. DSA takes this rule to the end: in V3.2, all 128 heads of a layer share one selection.

### Branch 3: the sliding window

The nearest words are the easiest signal in language, and a model learns them first. The paper's worry is that this easy signal takes over the learning of the other two branches. So NSA gives the last 512 tokens their own branch, with its own keys and values. The paper says this lets the other two branches learn "without being shortcutted by local patterns". The selection branch still reads the two most recent blocks, so the recent tokens are not hidden from it. The window is a training trick, not a cost trick.

### How many keys one query reads

Add the three branches. The paper defines $$N_t$$ as this total (Equation 6) and names the three parts in §5.2:

$$
N_t = \frac{t}{d} + n\,l' + w
$$

- $$N_t$$ is the number of keys that one query at position $$t$$ reads.
- $$t/d$$ counts the compressed keys, one per stride of $$d = 16$$ tokens.
- $$n\,l'$$ counts the selected keys: $$n = 16$$ blocks of $$l' = 64$$ tokens.
- $$w = 512$$ is the sliding window.

Start with the shortest length of the paper, $$t = 8{,}192$$:

$$
N_t = \frac{8{,}192}{16} + 16 \times 64 + 512 = 512 + 1{,}024 + 512 = 2{,}048
$$

Full attention reads 8,192 keys there, so NSA reads 4 times fewer. Now the longest, $$t = 65{,}536$$:

$$
N_t = \frac{65{,}536}{16} + 16 \times 64 + 512 = 4{,}096 + 1{,}024 + 512 = 5{,}632
$$

Full attention reads 65,536 keys at that position, so NSA reads 11.6 times fewer. The paper rounds the compressed keys to $$t/d$$. The exact count from the compression formula is 4,095, one fewer, and our calculator prints both. As $$t$$ grows, only $$t/d$$ keeps growing, so the saving comes close to $$d = 16$$ times and never passes it.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · Table 4 · page 14
> [![Table 4 of the NSA paper: full attention reads 8192, 16384, 32768 and 65536 tokens; NSA reads 2048, 2560, 3584 and 5632; expected speedup 4x, 6.4x, 9.1x, 11.6x; the caption phrase expected speedup is approximately linear with the volume of memory access is highlighted](/img/deepseek/papers/p5-nsa-table4.png)](/img/deepseek/papers/p5-nsa-table4.png)
>
> **What it says:** memory access per decoding step, in tokens: 2,048 to 5,632 for NSA against 8,192 to 65,536 for full attention. Because decoding is memory-bound, "the expected speedup is approximately linear with the volume of memory access".
>
> **What it means:**
>
> If decode is limited by reading, then reading 11.6 times less should make the attention step about 11.6 times faster. Note the word "expected". The 11.6 in the abstract and in Figure 1 comes from this count, not from a timed decoding kernel. It is a sound estimate, but it is an estimate.
>
> The ratio also grows with the context. At 8K the fixed part (1,024 selected plus 512 window keys) is a large share of the reads. At 64K it is small, and the compressed keys, one per 16 tokens, dominate. NSA's decode cost still grows in proportion to $$t$$, only 16 times more slowly.

<figure class="fig"><svg viewBox="0 0 680 256" role="img" aria-label="Keys read per decoding step, full attention versus NSA, from 8K to 64K tokens"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="110.0" y="28.0" text-anchor="end">8K full</text><g class="mark"><title>8K full: 8,192</title><rect class="box-1" x="120" y="14" width="58.8" height="18" rx="4"/></g><text class="t-val" x="186.8" y="28.0" text-anchor="start">8,192</text><text class="t-note" x="110.0" y="54.0" text-anchor="end">8K NSA</text><g class="mark"><title>8K NSA: 2,048</title><rect class="box-2" x="120" y="40" width="14.7" height="18" rx="4"/></g><text class="t-val" x="142.7" y="54.0" text-anchor="start">2,048</text><text class="t-note" x="110.0" y="80.0" text-anchor="end">16K full</text><g class="mark"><title>16K full: 16,384</title><rect class="box-1" x="120" y="66" width="117.5" height="18" rx="4"/></g><text class="t-val" x="245.5" y="80.0" text-anchor="start">16,384</text><text class="t-note" x="110.0" y="106.0" text-anchor="end">16K NSA</text><g class="mark"><title>16K NSA: 2,560</title><rect class="box-2" x="120" y="92" width="18.4" height="18" rx="4"/></g><text class="t-val" x="146.4" y="106.0" text-anchor="start">2,560</text><text class="t-note" x="110.0" y="132.0" text-anchor="end">32K full</text><g class="mark"><title>32K full: 32,768</title><rect class="box-1" x="120" y="118" width="235.0" height="18" rx="4"/></g><text class="t-val" x="363.0" y="132.0" text-anchor="start">32,768</text><text class="t-note" x="110.0" y="158.0" text-anchor="end">32K NSA</text><g class="mark"><title>32K NSA: 3,584</title><rect class="box-2" x="120" y="144" width="25.7" height="18" rx="4"/></g><text class="t-val" x="153.7" y="158.0" text-anchor="start">3,584</text><text class="t-note" x="110.0" y="184.0" text-anchor="end">64K full</text><g class="mark"><title>64K full: 65,536</title><rect class="box-1" x="120" y="170" width="470.0" height="18" rx="4"/></g><text class="t-val" x="598.0" y="184.0" text-anchor="start">65,536</text><text class="t-note" x="110.0" y="210.0" text-anchor="end">64K NSA</text><g class="mark"><title>64K NSA: 5,632</title><rect class="box-2" x="120" y="196" width="40.4" height="18" rx="4"/></g><text class="t-val" x="168.4" y="210.0" text-anchor="start">5,632</text><text class="t-muted" x="16.0" y="244.0" text-anchor="start">NSA: t/16 compressed + 16 x 64 selected + 512 window keys (paper settings)</text></svg><figcaption>Keys read per decoding step by full attention and by NSA, at 8K to 64K tokens (our calculator with the paper's settings; the same numbers as the paper's Table 4).</figcaption></figure>

The training kernels were timed for real, on a machine with 8 A100 GPUs. Against FlashAttention-2 written in the same language (Triton), the NSA forward pass is 2.1, 3.8, 6.3 and 9.0 times faster at 8K, 16K, 32K and 64K. The backward pass gains less: 1.1, 2.0, 3.4 and 6.0 times. The paper does not explain the gap. At 8K the backward pass is barely faster. Sparse attention pays off only at lengths where the skipped work outweighs the fixed overheads, and DSA meets the same rule.

And quality? The test model was a 27-billion-parameter mixture of experts with 3 billion active parameters, trained from scratch. NSA matched or beat the same model with full attention. It scored higher on 7 of 9 general benchmarks and got perfect retrieval in a 64K needle-in-a-haystack test. On ten subsets of the LongBench long-context suite it averaged 0.469 against 0.437 for full attention. The authors left out subsets where all models scored low.

These are the authors' own results on their own model. They show that native training works at that scale, not that NSA beats full attention in general.

<details><summary>Research notes: more passages of the NSA paper</summary>

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.2 · page 6
> [![Equation 5 of the NSA paper, the output as a sum over strategies of a gate times attention over remapped keys and values, with compression, selection, and sliding window and derived from input features via an MLP and sigmoid activation highlighted](/img/deepseek/papers/p5-nsa-framework.png)](/img/deepseek/papers/p5-nsa-framework.png)
>
> **What it says:** the output is $$o^*_t = \sum_{c \in C} g^c_t \cdot \mathrm{Attn}(q_t, \tilde K^c_t, \tilde V^c_t)$$ with $$C$$ = {cmp, slc, win}, "compression, selection, and sliding window". Each gate $$g^c_t \in [0, 1]$$ is "derived from input features via an MLP and sigmoid activation".
>
> **What it means:**
>
> The gates let each token choose its own mix. A token that continues a sentence may turn up the sliding window. A token that answers a question about page 3 may turn up selection. These two cases are our examples, not results from the paper.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.3.1 · page 6
> [![Equation 7 of the NSA paper, compressed keys as a learnable map phi applied to blocks of keys, with phi is a learnable MLP with intra-block position encoding to map keys in a block to a single compressed key highlighted](/img/deepseek/papers/p5-nsa-compression.png)](/img/deepseek/papers/p5-nsa-compression.png)
>
> **What it says:** compressed keys are $$\varphi(k_{id+1:id+l})$$ for each block, where $$l$$ is the block length, $$d$$ the stride between blocks, and "φ is a learnable MLP with intra-block position encoding to map keys in a block to a single compressed key".
>
> **What it means:**
>
> The "position encoding" tells the network where each key sits inside its block, so the order of the 32 keys is not lost. The values are compressed in the same way.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §3.3.3 · page 8
> [![The sliding window paragraph, with without being shortcutted by local patterns highlighted](/img/deepseek/papers/p5-nsa-sliding.png)](/img/deepseek/papers/p5-nsa-sliding.png)
>
> **What it says:** local patterns "adapt faster and can dominate the learning process". A dedicated window branch lets the other two branches learn "without being shortcutted by local patterns". Each branch also gets its own keys and values.
>
> **What it means:**
>
> This is the source of the training trick above. The paper tested it in models trained from scratch with the three branches.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §4.1 · page 10
> [![The NSA settings: compression block size 32, sliding stride 16, selected block size 64, selected block count 16 and sliding window size 512, with three phrases highlighted](/img/deepseek/papers/p5-nsa-hparams.png)](/img/deepseek/papers/p5-nsa-hparams.png)
>
> **What it says:** "compression block size $$l$$ = 32, sliding stride $$d$$ = 16, selected block size $$l'$$ = 64, selected block count $$n$$ = 16 (including fixed activating the 1 initial block and 2 local blocks), and sliding window size $$w$$ = 512."
>
> **What it means:**
>
> These five numbers fix how many keys one query reads. The 16 selected blocks always include the very first block and the two most recent ones.

> [!PAPER] Yuan et al. (2025), Native Sparse Attention · §5.1 · page 13
> [![The training speed paragraph, with up to 9.0x forward and 6.0x backward speedup at 64k context-length highlighted](/img/deepseek/papers/p5-nsa-speed.png)](/img/deepseek/papers/p5-nsa-speed.png)
>
> **What it says:** against Triton-based FlashAttention-2, NSA "achieves progressively greater speedups as context length increases, up to 9.0× forward and 6.0× backward speedup at 64k context-length."
>
> **What it means:**
>
> These two numbers are measured, not counted. Both kernels are written in the same language, so the comparison is about the method.

</details>

### From NSA to DSA: what DeepSeek kept and what it dropped

Seven months after the NSA paper, DSA appeared in DeepSeek-V3.2-Exp. It is not NSA with new numbers. It keeps one idea, drops two, and adds one.

| | NSA (Feb 2025) | DSA (Sep 2025) |
|---|---|---|
| What is selected | whole blocks of 64 tokens | single tokens |
| Who scores | the compression branch, for free | a separate lightning indexer |
| Branches | compression + selection + window, gated | one: attention over the top-k |
| Shared selection | per group of heads | all 128 heads of a layer |
| How trained | from scratch | continued training of an existing model |
| Tested on | 27B research model | the 671B production model |

The biggest change is the last two rows. DeepSeek did not want to train a new 671B model from scratch to try sparse attention. It wanted to add sparsity to V3.1-Terminus, a model already trained with dense MLA. That decided the design. The new parts had to fit around MLA without changing it, and they had to learn in continued training.

One row hides a turn. The NSA paper had already tried a separate scorer for blocks, trained with a KL loss (§6.1). On a 3B model it gave a worse training loss than NSA, and the authors warned that such an extra loss "often degrades model performance". DSA uses a separate scorer with a KL loss after all. The setting is different: single tokens, a model that is already trained, and a warm-up with dense attention. The V3.2 paper does not compare the two.

## Our experiment: a lightning indexer from scratch

[Attention, Part 3](attention-3-sliding-window-sparse.md) trained an indexer on a real 0.5B model. Here we do something smaller and more controlled. We build the whole DSA path from scratch on random tensors, with V3.2's shape in miniature, and measure everything. The script is `part5_indexer.py` and runs on a laptop CPU in under a minute.

The setting has 4,096 cached tokens and 16 query heads that share one 32-number latent per token (MQA mode). The indexer has 16 heads of 16 numbers. Each query keeps $$k = 64$$ tokens. That is 1.56% of the cache, the same share as 2,048 of 131,072 in V3.2. The "main model" is two fixed random matrices. The hidden states are 64 numbers drawn from a normal distribution. One fixed random vector, drawn the same way, is added to all of them, because real hidden states are not centred on zero. The scores of the main attention are multiplied by 3 before the softmax, so that a few tokens stand out. The random seed is 0.

The indexer is the formula, line for line:

```python
class Indexer(torch.nn.Module):
    """I[t,s] = sum_j w[t,j] * ReLU(q_I[t,j] . k_I[s])."""
    def __init__(self):
        super().__init__()
        self.wq = torch.nn.Linear(D, HI * DI, bias=False)          # query token -> HI small queries
        self.wk = torch.nn.Linear(D, DI, bias=False)               # earlier token -> ONE small key
        self.ww = torch.nn.Linear(D, HI, bias=False)               # query token -> one weight per head

    def forward(self, h_q, h_kv, fp8=False):
        B = h_q.shape[0]
        q = self.wq(h_q).view(B, T, HI, DI)                        # (B,T,HI,DI)
        k = self.wk(h_kv)                                          # (B,L,DI)
        if fp8:                                                    # round to 8-bit floats (the maths stays in FP32)
            q = q.to(torch.float8_e4m3fn).float()
            k = k.to(torch.float8_e4m3fn).float()
        w = self.ww(h_q)                                           # (B,T,HI)
        dots = torch.einsum('btjd,bsd->btjs', q, k)                # (B,T,HI,L)
        return torch.einsum('btj,btjs->bts', w, F.relu(dots))      # (B,T,L): the index scores
```

The sparse attention gathers the 64 selected latents and attends over them only:

```python
def sparse_attention(q, c, idx):
    """Method 1: gather the k selected latents and attend over them only. idx: (B,T,K)."""
    B = q.shape[0]
    sel = torch.gather(c.unsqueeze(1).expand(B, T, L, DC), 2, idx.unsqueeze(-1).expand(B, T, K, DC))  # (B,T,K,DC)
    s = TEMP * torch.einsum('bhtc,btkc->bhtk', q, sel) / math.sqrt(DC)
    a = torch.softmax(s, -1)
    return torch.einsum('bhtk,btkc->bthc', a, sel)                 # (B,T,H,DC)
```

Then the script runs a dense warm-up. That is the first of DeepSeek's two training stages, which [the page before](deepseek-sparse-attention-measured-and-trained.md#teaching-the-indexer-two-stages-of-continued-training) explains. The main model is frozen, and only the indexer trains, with $$D_{\mathrm{KL}}(p \,\|\, \mathrm{Softmax}(I))$$, for 400 steps on fresh random sequences. It tests on a fixed batch that it never trained on. Here is the full output:

```text
Setup: 4,096 cached tokens, 32 queries per sequence, 16 heads sharing one 32-dim latent, indexer 16 heads x 16 dims, keep k = 64 (1.56%)
Dense attention: the best 64 tokens hold 90.1% of the head-summed attention on average

warm-up step    1: KL loss 11.653 per query
warm-up step   25: KL loss 4.727 per query
warm-up step  100: KL loss 2.308 per query
warm-up step  200: KL loss 1.855 per query
warm-up step  400: KL loss 1.134 per query
warm-up took 37 s on CPU

selector                attention kept  recall of true top-k  output error
random tokens                     1.5%                  1.6%         71.9%
untrained indexer                 2.0%                  2.0%         74.1%
trained indexer                  77.1%                 56.6%         17.2%
oracle (true top-k)              90.1%                100.0%          5.0%

k =    16 ( 0.39% of tokens): attention kept, trained indexer  52.9%, oracle  73.2%, random   0.4%
k =    32 ( 0.78% of tokens): attention kept, trained indexer  65.6%, oracle  83.0%, random   0.8%
k =    64 ( 1.56% of tokens): attention kept, trained indexer  77.1%, oracle  90.1%, random   1.6%
k =   128 ( 3.12% of tokens): attention kept, trained indexer  86.2%, oracle  94.8%, random   3.1%
k =   256 ( 6.25% of tokens): attention kept, trained indexer  92.8%, oracle  97.7%, random   6.2%
k =   512 (12.50% of tokens): attention kept, trained indexer  97.0%, oracle  99.1%, random  12.5%
k =  1024 (25.00% of tokens): attention kept, trained indexer  99.0%, oracle  99.8%, random  25.0%

FP8 indexer (float8_e4m3fn q and k): 95.2% of the selected tokens are the same as in FP32
Method 1 (gather 64 latents) vs Method 2 (SDPA with a mask over all 4,096): max difference 4.8e-06

Multiply-adds per query token:
  dense attention:          16 x (32+32) x 4,096 = 4,194,304
  DSA indexer:              16 x 16 x 4,096      = 1,048,576
  DSA main (top-64):        16 x (32+32) x 64     = 65,536
  DSA total:                1,114,112  (3.8x fewer than dense)
```

"Attention kept" is the share of the true head-summed attention that falls on the selected tokens. "Recall" is the share of the true top 64 that the selector also picked. "Output error" is the length (L2 norm) of the difference between the sparse and the dense output, divided by the length of the dense output. Both lengths are taken over the whole test batch.

- **Random tokens** keep 1.5% of the attention, as expected from picking 1.56% of tokens blindly. The output is badly wrong (72% error).
- **The untrained indexer** is no better than random.
- **The trained indexer** keeps 77.1% of the attention after 37 seconds of warm-up. The output error falls to 17.2%. It finds only 56.6% of the exact top 64. But the tokens it misses have small weights, so most of the attention mass is still covered.
- **The oracle**, the true top 64, keeps 90.1% with a 5.0% error. No selector can keep more attention at this $$k$$. A different choice could still give a smaller output error, because the error also depends on the values.

<figure class="fig"><svg viewBox="0 0 680 320" role="img" aria-label="Share of the true attention kept by the selected tokens, versus k, for the trained indexer, the oracle and random choice"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="270.0" x2="465" y2="270.0"/><text class="t-tick" x="56.0" y="274.0" text-anchor="end">0.0%</text><line class="grid" x1="64" y1="222.0" x2="465" y2="222.0"/><text class="t-tick" x="56.0" y="226.0" text-anchor="end">20.0%</text><line class="grid" x1="64" y1="174.0" x2="465" y2="174.0"/><text class="t-tick" x="56.0" y="178.0" text-anchor="end">40.0%</text><line class="grid" x1="64" y1="126.0" x2="465" y2="126.0"/><text class="t-tick" x="56.0" y="130.0" text-anchor="end">60.0%</text><line class="grid" x1="64" y1="78.0" x2="465" y2="78.0"/><text class="t-tick" x="56.0" y="82.0" text-anchor="end">80.0%</text><line class="grid" x1="64" y1="30.0" x2="465" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">100.0%</text><text class="t-tick" x="64.0" y="290.0" text-anchor="middle">16</text><text class="t-tick" x="130.8" y="290.0" text-anchor="middle">32</text><text class="t-tick" x="197.7" y="290.0" text-anchor="middle">64</text><text class="t-tick" x="264.5" y="290.0" text-anchor="middle">128</text><text class="t-tick" x="331.3" y="290.0" text-anchor="middle">256</text><text class="t-tick" x="398.2" y="290.0" text-anchor="middle">512</text><text class="t-tick" x="465.0" y="290.0" text-anchor="middle">1,024</text><line class="axis" x1="64" y1="270" x2="465" y2="270"/><polyline class="l3" points="64.0,94.3 130.8,70.7 197.7,53.7 264.5,42.4 331.3,35.6 398.2,32.1 465.0,30.5"/><g class="mark"><title>Oracle (true top-k), 16: 73.2%</title><circle class="s3 ring" cx="64.0" cy="94.3" r="5"/></g><g class="mark"><title>Oracle (true top-k), 32: 83.0%</title><circle class="s3 ring" cx="130.8" cy="70.7" r="5"/></g><g class="mark"><title>Oracle (true top-k), 64: 90.1%</title><circle class="s3 ring" cx="197.7" cy="53.7" r="5"/></g><g class="mark"><title>Oracle (true top-k), 128: 94.8%</title><circle class="s3 ring" cx="264.5" cy="42.4" r="5"/></g><g class="mark"><title>Oracle (true top-k), 256: 97.7%</title><circle class="s3 ring" cx="331.3" cy="35.6" r="5"/></g><g class="mark"><title>Oracle (true top-k), 512: 99.1%</title><circle class="s3 ring" cx="398.2" cy="32.1" r="5"/></g><g class="mark"><title>Oracle (true top-k), 1,024: 99.8%</title><circle class="s3 ring" cx="465.0" cy="30.5" r="5"/></g><polyline class="l2" points="64.0,142.9 130.8,112.5 197.7,84.9 264.5,63.0 331.3,47.3 398.2,37.3 465.0,32.3"/><g class="mark"><title>Trained indexer, 16: 52.9%</title><circle class="s2 ring" cx="64.0" cy="142.9" r="5"/></g><g class="mark"><title>Trained indexer, 32: 65.6%</title><circle class="s2 ring" cx="130.8" cy="112.5" r="5"/></g><g class="mark"><title>Trained indexer, 64: 77.1%</title><circle class="s2 ring" cx="197.7" cy="84.9" r="5"/></g><g class="mark"><title>Trained indexer, 128: 86.2%</title><circle class="s2 ring" cx="264.5" cy="63.0" r="5"/></g><g class="mark"><title>Trained indexer, 256: 92.8%</title><circle class="s2 ring" cx="331.3" cy="47.3" r="5"/></g><g class="mark"><title>Trained indexer, 512: 97.0%</title><circle class="s2 ring" cx="398.2" cy="37.3" r="5"/></g><g class="mark"><title>Trained indexer, 1,024: 99.0%</title><circle class="s2 ring" cx="465.0" cy="32.3" r="5"/></g><polyline class="l1" points="64.0,269.1 130.8,268.1 197.7,266.2 264.5,262.5 331.3,255.0 398.2,240.0 465.0,210.0"/><g class="mark"><title>Random tokens, 16: 0.4%</title><circle class="s1 ring" cx="64.0" cy="269.1" r="5"/></g><g class="mark"><title>Random tokens, 32: 0.8%</title><circle class="s1 ring" cx="130.8" cy="268.1" r="5"/></g><g class="mark"><title>Random tokens, 64: 1.6%</title><circle class="s1 ring" cx="197.7" cy="266.2" r="5"/></g><g class="mark"><title>Random tokens, 128: 3.1%</title><circle class="s1 ring" cx="264.5" cy="262.5" r="5"/></g><g class="mark"><title>Random tokens, 256: 6.2%</title><circle class="s1 ring" cx="331.3" cy="255.0" r="5"/></g><g class="mark"><title>Random tokens, 512: 12.5%</title><circle class="s1 ring" cx="398.2" cy="240.0" r="5"/></g><g class="mark"><title>Random tokens, 1,024: 25.0%</title><circle class="s1 ring" cx="465.0" cy="210.0" r="5"/></g><line class="grid" x1="471.0" y1="30.5" x2="481.0" y2="30.5"/><rect class="s3" x="485.0" y="25.5" width="10" height="10" rx="2"/><text class="t-note" x="501.0" y="34.5" text-anchor="start">Oracle (true top-k): 99.8%</text><line class="grid" x1="471.0" y1="32.3" x2="481.0" y2="47.5"/><rect class="s2" x="485.0" y="42.5" width="10" height="10" rx="2"/><text class="t-note" x="501.0" y="51.5" text-anchor="start">Trained indexer: 99.0%</text><line class="grid" x1="471.0" y1="210.0" x2="481.0" y2="210.0"/><rect class="s1" x="485.0" y="205.0" width="10" height="10" rx="2"/><text class="t-note" x="501.0" y="214.0" text-anchor="start">Random tokens: 25.0%</text><text class="t-tick" x="264.5" y="310.0" text-anchor="middle">k, tokens kept out of 4,096 (log scale)</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">% of attention kept</text></svg><figcaption>Share of the true attention held by the selected tokens, against k, in our toy (4,096 cached tokens). The trained indexer closes most of the gap to the oracle as k grows. Random selection keeps only k divided by 4,096.</figcaption></figure>

Three more lines answer three more questions. FP8: rounding the indexer's queries and keys to 8 bits changes only 4.8% of the selected tokens. Our script rounds the numbers and then multiplies in 32 bits; it has no FP8 kernel. So this shows that a ranking survives coarse numbers, which is what lets DeepSeek run the indexer in FP8. It says nothing about speed. Method 2: PyTorch's own `scaled_dot_product_attention`, given a mask that allows only the selected tokens, gives the same output as our gather to within $$4.8 \times 10^{-6}$$. So the from-scratch sparse attention is correct. And the multiply-adds: 3.8 times fewer than dense here.

With the 16 weights $$w$$ for each score counted too, it would be 3.6 times.

Why only 3.8 times, against 13.4 for V3.2 at 128K by our count? Our toy indexer is large next to its main attention: a ratio of 4 per pair, against 17 in V3.2. Both keep the same share of the tokens, 1 in 64. Put both into [the ratio of the two costs](deepseek-what-sparse-attention-saves.md#one-new-token): $$1 / (1/4 + 1/64) = 3.8$$ here and $$1 / (1/17 + 1/64) = 13.4$$ for V3.2.

> [!WARNING] What the toy cannot show
> Random hidden states have no meaning, so the toy shows the mechanism, not the quality of a language model. Our "main model" never trains, so there is no Stage 2. Real attention has structure that our random matrices lack, such as recent tokens and repeated names. And our hidden states needed a shared mean direction. With pure zero-mean noise, the per-query weights $$w$$ flip sign at random, and the indexer failed to learn. Real hidden states have such shared directions, but this is a property of our toy data, not a claim about DeepSeek's.

## DeepSeek-V3.2 and V3.2-Speciale (December 2025)

On 1 December 2025 DeepSeek released **V3.2** and **V3.2-Speciale**, both under the MIT license, and the arXiv paper followed the next day. The architecture is the same as V3.2-Exp: DSA on MLA, 671B parameters, 37B active, 128K context. The difference is post-training. The paper says post-training also "employs sparse attention in the same way as the sparse continued pre-training stage".

Specialist models for maths, coding, reasoning and agent tasks generate training data. Then one mixed reinforcement-learning stage with GRPO trains reasoning, agent skills and alignment together. DeepSeek says its RL budget now "exceeds 10% of the pre-training cost". [The page on R1 and reasoning by RL](deepseek-4-r1-and-reasoning-by-rl.md) covers that training in detail.

> [!PAPER] DeepSeek-AI (2025), DeepSeek-V3.2 · §3 · page 6
> [![The paragraph on DeepSeek-V3.2 and DeepSeek-V3.2-Speciale, with trained exclusively on reasoning data with a reduced length penalty during RL highlighted](/img/deepseek/papers/p5-v32-speciale.png)](/img/deepseek/papers/p5-v32-speciale.png)
>
> **What it says:** V3.2-Speciale is "an experimental variant" built to explore extended thinking. It "was trained exclusively on reasoning data with a reduced length penalty during RL", and it also uses the dataset and reward method of DeepSeekMath-V2 for mathematical proofs.
>
> **What it means:**
>
> A length penalty tells a model in RL training that long answers cost something. Reduce it, and the model learns to think for much longer before it answers. Speciale is the same network as V3.2, trained to think for much longer.
>
> Long thinking means long decode. On the AIME 2025 maths contest, Speciale used about 23,000 output tokens per problem on average, and about 77,000 on Codeforces problems. Almost every one of those tokens needs its own decode step, at a growing position. That is the right side of the decode curve in Figure 3, where DSA cuts cost the most.

The paper reports Speciale at gold-medal level in four 2025 competitions. It scored 35 of 42 points at the IMO and 492 of 600 at the IOI. It also reached gold at the Chinese Mathematical Olympiad and solved 10 of 12 problems at the ICPC World Finals. It scored 96.0 on AIME 2025.

The competition scores came with a large budget at test time. For the IOI, the team sampled 500 solutions per problem and filtered them down to the 50 submissions that the rules allow. For the ICPC it sampled 32 per problem. For the IMO and the CMO, the model ran a loop of generate, verify and refine.

Speciale had no tool calls. It was served only through a temporary API endpoint until 15 December 2025, at the same price as V3.2.

### Where V3.2 and DSA are today

From 1 December 2025, the API names `deepseek-chat` and `deepseek-reasoner` served V3.2 without and with thinking. On 24 April 2026 DeepSeek moved both names to V4-Flash, by its own change log. In January 2027 the pricing page lists only `deepseek-flash` (V4.1-Flash) and `deepseek-v4-pro`. So DeepSeek's API no longer lists V3.2.

The weights of V3.2-Exp, V3.2 and V3.2-Speciale are still on Hugging Face under the MIT license. And DSA itself lives on. On 10 September 2026 DeepSeek released DeepSelect, a library of top-k kernels. Its README names V3.2, V4 and V4.1 as models that use DeepSeek Sparse Attention. [The page on V4](deepseek-6-v4-and-v4-1.md) shows how V4 runs the same kind of indexer over a compressed cache. [The page on DeepSelect](deepseek-late-2026-kernels-chips-and-sandboxes.md#deepselect-the-top-k-kernel-of-the-lightning-indexer) works through that kernel by hand.

> [!TIP] In production
> DeepSeek's V3.2-Exp page lists SGLang images for H200, AMD MI350 and NPUs, launched with `--tp 8 --dp 8 --enable-dp-attention`. The vLLM recipe uses 8 H200, H20 or B200 GPUs with `-dp 8 --enable-expert-parallel` and an FP8 KV cache. Each GPU runs the attention of its own requests, and the experts are spread across GPUs. [The page on running DeepSeek](deepseek-7-running-deepseek.md) explains these setups.

<details><summary>Research notes: sources, versions and loose ends</summary>

- **Which document.** V3.2-Exp came with its own technical report as a PDF in the GitHub repository (29 September 2025), "DeepSeek-V3.2-Exp: Boosting Long-Context Efficiency with DeepSeek Sparse Attention". The arXiv paper 2512.02556 (2 December 2025, one version) repeats its DSA sections and extends them. All quotes and page numbers here are from the arXiv version.
- **NSA training tokens.** The NSA paper says the 27B model was pre-trained on "260B tokens" in §1 (page 3) and on "270B tokens of 8k-length texts" in §4.1 (page 10). We do not know which is right.
- **NSA decode speed.** The 11.6x for decoding is the memory-access ratio of Table 4 ("expected speedup"), not a timed kernel. The forward (9.0x) and backward (6.0x) numbers are timed, on A100 GPUs with Triton kernels.
- **Indexer size.** From the V3.2-Exp `model.py` shapes: `wq_b` 1,536 x 8,192, `wk` 7,168 x 128, `weights_proj` 7,168 x 64, plus a LayerNorm of 128. About 14.0M weights per layer, 0.85B over 61 layers. Exactly 851,524,864 with the LayerNorm. DeepSeek still describes V3.2 as a 671B model, and the Hugging Face page counts 685B stored parameters, which includes the multi-token prediction module.
- **The 48,068 bytes.** The indexer key cache layout (128 FP8 bytes + one float32 scale per 128 numbers) comes from the `k_cache` and `k_scale_cache` buffers in `model.py`. The MLA row (512 FP8 bytes, 16 bytes of scales, 128 bytes of BF16 RoPE key) comes from FlashMLA's README at commit ba89a34. The sum matches the V4.1-Flash paper's Figure 1(b). The same README says that the dense decoding kernel reads BF16 or FP16 caches, so the 40,016-byte dense FP8 cache in our table is a what-if.
- **FlashMLA today.** The FlashMLA release of 30 September 2026 removed support for Hopper GPUs and for V3, V3.2 and V4.0. Its current README describes only the newer layouts. The V3.2 kernels and the 656-byte row are in the earlier history of the repository.
- **The demo code fix.** The V3.2-Exp model card notes on 17 November 2025 that earlier demo code applied RoPE in the indexer with an interleaved layout, where a non-interleaved layout is needed. The card says this could lower quality and is now fixed.
- **Figure 3 values.** Read from the PDF's vector paths, not by eye. The strokes of the decode panel stop 2 tokens short of the axis ends; we clamp to the drawn range.
- **Our calculator's limits.** It counts the attention core only, in multiply-adds. It ignores the indexer's projections, softmax, top-k sorting, and kernel efficiency. It treats FP8 and BF16 operations as equal unless stated. "Weights" uses 2 x 37B FLOPs per token.
- **The API cut.** Verified on DeepSeek's release note (news250929): "API prices cut by 50%+". The exact prices come from Wayback Machine captures of the pricing page on 6 September 2025 and 4 October 2025.
- **The API names.** From DeepSeek's change log (api-docs.deepseek.com/updates), read on 1 January 2027: V3.2-Exp from 29 September 2025, V3.2 from 1 December 2025, V4-Flash from 24 April 2026. The log planned to end the two old names on 24 July 2026; we could not confirm that it happened.
- **DeepSelect.** Version 1.0.0 is dated 10 September 2026 and version 1.1.0 is dated 26 November 2026 in its README. The "2 ~ 20x" speed claim is DeepSeek's own.

</details>

> [!TAKEAWAYS]
> - NSA (February 2025) mixes three gated branches: compressed block summaries, 16 selected blocks of 64 tokens, and a 512-token window.
> - At 64K, NSA reads 5,632 keys, not 65,536. Its training kernels ran up to 9.0 times faster forward on A100s. No released model used it as published.
> - DSA kept the shared selection, dropped the blocks and the branches, and added a separate indexer, so that an existing model could learn it.
> - In our toy, a trained indexer that keeps 1.56% of the tokens keeps 77.1% of the attention; the best possible choice keeps 90.1%.
> - V3.2 and V3.2-Speciale (December 2025) keep the V3.2-Exp architecture. Speciale's very long reasoning is the kind of decode that DSA makes cheap.
> - DeepSeek's API moved on to V4 on 24 April 2026, and V4 still uses DSA.

**Next:** [V4 and V4.1](deepseek-6-v4-and-v4-1.md). DSA did not make the cache itself smaller, and the indexer still reads every token. V4 compresses the cache itself with hybrid compressed and sparse attention, and reaches a million tokens of context.

## References

1. J. Yuan et al. [*Native Sparse Attention: Hardware-Aligned and Natively Trainable Sparse Attention*](https://arxiv.org/abs/2502.11089). ACL 2025.
2. DeepSeek-AI. [*DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models*](https://arxiv.org/abs/2512.02556). 2025.
3. DeepSeek-AI. [*DeepSeek-V3.2-Exp technical report (PDF)*](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/main/DeepSeek_V3_2.pdf) and [repository](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp). 2025.
4. Hugging Face: [DeepSeek-V3.2-Exp](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Exp), [DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2), [DeepSeek-V3.2-Speciale](https://huggingface.co/deepseek-ai/DeepSeek-V3.2-Speciale).
5. DeepSeek API: [V3.2 release, 1 Dec 2025](https://api-docs.deepseek.com/news/news251201), [change log](https://api-docs.deepseek.com/updates) and [pricing](https://api-docs.deepseek.com/quick_start/pricing).
6. Kernels: [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepSelect](https://github.com/deepseek-ai/DeepSelect).
7. vLLM recipe: [DeepSeek-V3.2-Exp](https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-V3_2-Exp.html).
8. Our code, in `code/deepseek/`: `part5_indexer.py` (the from-scratch indexer), `part5_cost.py` (the NSA key counts).

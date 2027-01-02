---
title: "Paging: How a Computer Hands Out Memory"
label: "Background 2"
order: 2
description: "Programs grow and shrink, and nobody knows how far. Operating systems solved this with small pages and a table. We see free memory that nobody can use, look up an address by hand, and watch pages arrive on demand."
covers: "Memory allocators, fragmentation, virtual memory, paging and copy-on-write"
date: 2026-10-19
tags: [vllm, kv-cache, attention, background]
---
Sixteen seats are free in a cinema, and a group of twelve is sent away. The free seats are in two gaps, and the group wants to sit in one row. Computer memory has the same problem: space that is free, but cut into pieces.

How can a computer hand out memory so that free space is never useless? Operating systems have a good answer, and the vLLM paper brings it into a language model. There, the growing thing is the **KV cache**: the keys and values that the model keeps for each token of a request. [The first background page](background-the-kv-cache-and-paging.md) explains them.

## How a computer hands out memory

Memory is a long row of numbered slots. When a program needs space, it asks an **allocator** for a run of slots. The allocator finds a free run, marks it as taken, and returns where it starts. When the program is done, the run goes back.

Most data in deep learning lives in **contiguous** runs: one unbroken stretch of slots per tensor. That is simple and fast, because the next element is always in the next slot. But it has a weakness. Requests of different sizes come and go, and they leave holes between them.

> [!DEFINITION] Allocator
> The part of a program or operating system that hands out memory and takes it back. It keeps track of which slots are free.

Here is the weakness in 32 slots. Four requests take 8, 6, 8 and 6 slots. Then B and D finish:

```python
class FirstFit:
    """Give each request one contiguous run of slots: the first free gap that is large enough."""
    ...
    def alloc(self, name, n):
        for s, g in self.gaps():
            if g >= n:
                self.used[name] = (s, n)
                return True
        return False
```

```text
== 4. Contiguous memory: a first-fit allocator (memory of 32 slots)
after A=8, B=6, C=8, D=6:  AAAAAAAABBBBBBCCCCCCCCDDDDDD....
after B and D finish:      AAAAAAAA......CCCCCCCC..........   free 16, largest gap 10
request E needs 12 slots in one piece: refused, although 16 slots are free
the same memory in blocks of 2 slots, any block anywhere:
  free blocks 8; E needs 6 blocks: granted
```

<figure class="fig"><svg viewBox="0 0 720 190" role="img" aria-label="Two rows of 32 slots. First, A, B, C and D fill 28 slots. Then B and D leave, which leaves a gap of 6 and a gap of 10. A request for 12 contiguous slots is refused, although 16 slots are free."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">External fragmentation in 32 slots</text><text class="t-tick t-strong" x="30.0" y="52.0" text-anchor="start">A=8, B=6, C=8, D=6</text><rect class="box-1" x="30.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="38.5" y="80.0" text-anchor="middle">A</text><rect class="box-1" x="50.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="58.5" y="80.0" text-anchor="middle">A</text><rect class="box-1" x="70.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="78.5" y="80.0" text-anchor="middle">A</text><rect class="box-1" x="90.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="98.5" y="80.0" text-anchor="middle">A</text><rect class="box-1" x="110.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="118.5" y="80.0" text-anchor="middle">A</text><rect class="box-1" x="130.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="138.5" y="80.0" text-anchor="middle">A</text><rect class="box-1" x="150.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="158.5" y="80.0" text-anchor="middle">A</text><rect class="box-1" x="170.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="178.5" y="80.0" text-anchor="middle">A</text><rect class="box-3" x="190.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="198.5" y="80.0" text-anchor="middle">B</text><rect class="box-3" x="210.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="218.5" y="80.0" text-anchor="middle">B</text><rect class="box-3" x="230.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="238.5" y="80.0" text-anchor="middle">B</text><rect class="box-3" x="250.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="258.5" y="80.0" text-anchor="middle">B</text><rect class="box-3" x="270.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="278.5" y="80.0" text-anchor="middle">B</text><rect class="box-3" x="290.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="298.5" y="80.0" text-anchor="middle">B</text><rect class="box-1" x="310.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="318.5" y="80.0" text-anchor="middle">C</text><rect class="box-1" x="330.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="338.5" y="80.0" text-anchor="middle">C</text><rect class="box-1" x="350.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="358.5" y="80.0" text-anchor="middle">C</text><rect class="box-1" x="370.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="378.5" y="80.0" text-anchor="middle">C</text><rect class="box-1" x="390.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="398.5" y="80.0" text-anchor="middle">C</text><rect class="box-1" x="410.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="418.5" y="80.0" text-anchor="middle">C</text><rect class="box-1" x="430.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="438.5" y="80.0" text-anchor="middle">C</text><rect class="box-1" x="450.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="458.5" y="80.0" text-anchor="middle">C</text><rect class="box-3" x="470.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="478.5" y="80.0" text-anchor="middle">D</text><rect class="box-3" x="490.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="498.5" y="80.0" text-anchor="middle">D</text><rect class="box-3" x="510.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="518.5" y="80.0" text-anchor="middle">D</text><rect class="box-3" x="530.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="538.5" y="80.0" text-anchor="middle">D</text><rect class="box-3" x="550.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="558.5" y="80.0" text-anchor="middle">D</text><rect class="box-3" x="570.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="578.5" y="80.0" text-anchor="middle">D</text><rect class="box-ghost" x="590.0" y="60.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="610.0" y="60.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="630.0" y="60.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="650.0" y="60.0" width="17.0" height="30.0" rx="3"/><text class="t-tick t-strong" x="30.0" y="116.0" text-anchor="start">B and D finish</text><rect class="box-1" x="30.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="38.5" y="144.0" text-anchor="middle">A</text><rect class="box-1" x="50.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="58.5" y="144.0" text-anchor="middle">A</text><rect class="box-1" x="70.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="78.5" y="144.0" text-anchor="middle">A</text><rect class="box-1" x="90.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="98.5" y="144.0" text-anchor="middle">A</text><rect class="box-1" x="110.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="118.5" y="144.0" text-anchor="middle">A</text><rect class="box-1" x="130.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="138.5" y="144.0" text-anchor="middle">A</text><rect class="box-1" x="150.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="158.5" y="144.0" text-anchor="middle">A</text><rect class="box-1" x="170.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="178.5" y="144.0" text-anchor="middle">A</text><rect class="box-ghost" x="190.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="210.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="230.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="250.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="270.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="290.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-1" x="310.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="318.5" y="144.0" text-anchor="middle">C</text><rect class="box-1" x="330.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="338.5" y="144.0" text-anchor="middle">C</text><rect class="box-1" x="350.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="358.5" y="144.0" text-anchor="middle">C</text><rect class="box-1" x="370.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="378.5" y="144.0" text-anchor="middle">C</text><rect class="box-1" x="390.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="398.5" y="144.0" text-anchor="middle">C</text><rect class="box-1" x="410.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="418.5" y="144.0" text-anchor="middle">C</text><rect class="box-1" x="430.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="438.5" y="144.0" text-anchor="middle">C</text><rect class="box-1" x="450.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="458.5" y="144.0" text-anchor="middle">C</text><rect class="box-ghost" x="470.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="490.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="510.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="530.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="550.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="570.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="590.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="610.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="630.0" y="124.0" width="17.0" height="30.0" rx="3"/><rect class="box-ghost" x="650.0" y="124.0" width="17.0" height="30.0" rx="3"/><text class="t-tick" x="30.0" y="178.0" text-anchor="start">Free: 6 + 10 = 16 slots. Request E needs 12 in one piece: refused. In blocks of 2 slots it fits.</text></svg><figcaption>Our 32-slot run. After B and D leave, 16 slots are free in two gaps of 6 and 10. A request for 12 slots in one piece is refused. If memory is handed out in small blocks that can sit anywhere, the same request fits.</figcaption></figure>

Sixteen slots are free, and a request for 12 is refused, because no single gap holds 12. This is **external fragmentation**: free memory that exists but is cut into pieces too small to use. The last line of the output shows the fix. If a request may take small blocks from anywhere, every free block is useful.

The same effect shows over a long run. We replay 5,000 requests of 20 to 400 slots in a memory of 4,096 slots, with old requests finishing at random:

```text
trace of 5000 requests in 4096 slots, sizes 20 to 400; a request that does not fit is refused:
  contiguous first fit: memory holding data 81.6% on average; 2468 refused, 2456 of them while enough slots were free in total; slots not holding data at a refusal: 746 on average
  blocks of 16:         memory holding data 91.9% on average; 2473 refused; slots not holding data at a refusal: 305 on average
```

This trace sends far more work than the memory can hold, so both designs refuse about half of the requests. The difference is in how full the memory is while they work. Contiguous runs keep 81.6% of the memory holding data; blocks keep 91.9%. That does not mean fewer refusals here: 2,473 against 2,468, because the two designs let in different requests. In the contiguous design, 2,456 of the 2,468 refusals happened while enough slots were free in total, just not in one piece. Blocks waste only the unused end of each request's last block.

> [!DEFINITION] Internal and external fragmentation
> **Internal fragmentation** is memory given to a request that the request never fills. **External fragmentation** is free memory between taken runs, split into gaps too small to use.

### Rounding up: the buddy allocator

Many allocators make bookkeeping easier by rounding every request up to a power of two: 32, 64, 128 and so on. A well-known design, the **buddy allocator**, splits memory in halves until a piece of the right power of two remains. The vLLM paper assumes that its baseline, Orca, uses one. Rounding has a price:

```text
== 4b. The buddy allocator rounds every request up to a power of two
  request    25 -> chunk    32:    7 slots never used (22% of the chunk)
  request   300 -> chunk   512:  212 slots never used (41% of the chunk)
  request   513 -> chunk  1024:  511 slots never used (50% of the chunk)
  request  1500 -> chunk  2048:  548 slots never used (27% of the chunk)
```

A request just above a power of two wastes almost half of its chunk: 513 slots get 1,024. That is internal fragmentation, created on purpose to make the allocator simple.

## Paging: the operating system's answer

Operating systems have the same problem, with programs instead of requests. Their answer is **paging**, and every laptop and phone uses it.

Memory is cut into **pages** of one fixed size. A program does not get one long run of real memory. It gets a list of pages, and each page can sit anywhere. The program still sees one unbroken row of addresses, its **virtual** memory. A table, the **page table**, records where each of its pages really is.

<figure class="fig"><svg viewBox="0 0 720 260" role="img" aria-label="Four virtual pages of one program map through a page table to frames 5, 2, 7 and 0 of physical memory. Address 10,000 is in page 2 at offset 1,808, which maps to physical address 30,480."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="26.0" text-anchor="start">Paging: the program sees one row; the pages sit anywhere</text><text class="t-tick t-strong" x="30.0" y="56.0" text-anchor="start">virtual pages (the program)</text><rect class="box-1" x="30.0" y="66.0" width="120.0" height="34.0" rx="6"/><text class="t-mono" x="90.0" y="87.5" text-anchor="middle">page 0</text><rect class="box-1" x="30.0" y="108.0" width="120.0" height="34.0" rx="6"/><text class="t-mono" x="90.0" y="129.5" text-anchor="middle">page 1</text><rect class="box-1" x="30.0" y="150.0" width="120.0" height="34.0" rx="6"/><text class="t-mono" x="90.0" y="171.5" text-anchor="middle">page 2</text><rect class="box-1" x="30.0" y="192.0" width="120.0" height="34.0" rx="6"/><text class="t-mono" x="90.0" y="213.5" text-anchor="middle">page 3</text><text class="t-tick t-strong" x="240.0" y="56.0" text-anchor="start">page table</text><rect class="box" x="240.0" y="66.0" width="110.0" height="34.0" rx="6"/><text class="t-mono" x="295.0" y="87.5" text-anchor="middle">0 -&gt; 5</text><line class="edge" x1="152.0" y1="83.0" x2="236.0" y2="83.0" marker-end="url(#ah)"/><rect class="box" x="240.0" y="108.0" width="110.0" height="34.0" rx="6"/><text class="t-mono" x="295.0" y="129.5" text-anchor="middle">1 -&gt; 2</text><line class="edge" x1="152.0" y1="125.0" x2="236.0" y2="125.0" marker-end="url(#ah)"/><rect class="box" x="240.0" y="150.0" width="110.0" height="34.0" rx="6"/><text class="t-mono" x="295.0" y="171.5" text-anchor="middle">2 -&gt; 7</text><line class="edge" x1="152.0" y1="167.0" x2="236.0" y2="167.0" marker-end="url(#ah)"/><rect class="box" x="240.0" y="192.0" width="110.0" height="34.0" rx="6"/><text class="t-mono" x="295.0" y="213.5" text-anchor="middle">3 -&gt; 0</text><line class="edge" x1="152.0" y1="209.0" x2="236.0" y2="209.0" marker-end="url(#ah)"/><text class="t-tick t-strong" x="450.0" y="56.0" text-anchor="start">physical frames (real memory)</text><rect class="box-1" x="450.0" y="66.0" width="56.0" height="34.0" rx="6"/><text class="t-mono" x="478.0" y="87.5" text-anchor="middle">p3</text><rect class="box-ghost" x="512.0" y="66.0" width="56.0" height="34.0" rx="6"/><text class="t-muted" x="540.0" y="88.0" text-anchor="middle">1</text><rect class="box-1" x="574.0" y="66.0" width="56.0" height="34.0" rx="6"/><text class="t-mono" x="602.0" y="87.5" text-anchor="middle">p1</text><rect class="box-ghost" x="636.0" y="66.0" width="56.0" height="34.0" rx="6"/><text class="t-muted" x="664.0" y="88.0" text-anchor="middle">3</text><rect class="box-ghost" x="450.0" y="116.0" width="56.0" height="34.0" rx="6"/><text class="t-muted" x="478.0" y="138.0" text-anchor="middle">4</text><rect class="box-1" x="512.0" y="116.0" width="56.0" height="34.0" rx="6"/><text class="t-mono" x="540.0" y="137.5" text-anchor="middle">p0</text><rect class="box-ghost" x="574.0" y="116.0" width="56.0" height="34.0" rx="6"/><text class="t-muted" x="602.0" y="138.0" text-anchor="middle">6</text><rect class="box-1" x="636.0" y="116.0" width="56.0" height="34.0" rx="6"/><text class="t-mono" x="664.0" y="137.5" text-anchor="middle">p2</text><text class="t-tick" x="450.0" y="190.0" text-anchor="start">frame numbers 0 to 7; empty frames</text><text class="t-tick" x="450.0" y="208.0" text-anchor="start">belong to other programs or are free</text><text class="t-mono" x="30.0" y="248.0" text-anchor="start">address 10,000: page 2, offset 1,808 -&gt; frame 7 -&gt; 7 x 4,096 + 1,808 = 30,480</text></svg><figcaption>Paging. The program sees pages 0 to 3 in a row. The page table sends them to frames 5, 2, 7 and 0 of real memory. Address 10,000 lands in page 2 and comes out at physical address 30,480.</figcaption></figure>

To find a byte, the computer splits the virtual address into a page number and an offset inside the page. With a page size $$P$$:

$$
\text{page} = \lfloor v / P \rfloor, \qquad \text{offset} = v \bmod P, \qquad \text{physical} = \text{table}[\text{page}] \times P + \text{offset}
$$

Read it in order. Divide the virtual address $$v$$ by the page size and round down: that is the page number. The remainder is the offset, the position inside the page. Look the page up in the table to get its real frame, multiply by the page size, and add the offset back.

A worked example with $$P = 4{,}096$$ bytes. The address 10,000 divided by 4,096 is 2, remainder 1,808. So it is in page 2 at offset 1,808. Our table sends page 2 to frame 7. The physical address is 7 × 4,096 + 1,808 = 30,480.

Hardware does not divide. The number 4,096 is $$2^{12}$$, so it shifts the address right by 12 bits to get the page. It keeps the low 12 bits as the offset. Our run does it both ways:

```python
def translate_div(v):
    """Method 1: page number and offset by division."""
    page, offset = v // P, v % P
    return page, offset, page_table[page] * P + offset

def translate_bits(v):
    """Method 2: what the hardware does. 4096 = 2^12, so shift by 12 bits and keep the low 12 bits."""
    page, offset = v >> 12, v & 0xFFF
    return page, offset, (page_table[page] << 12) | offset
```

```text
== 5. Paging: from a virtual address to a physical one
virtual  10000 -> page 2, offset 1808 -> frame 7 -> physical  30480; bit method agrees: True
virtual   4095 -> page 0, offset 4095 -> frame 5 -> physical  24575; bit method agrees: True
virtual   4096 -> page 1, offset    0 -> frame 2 -> physical   8192; bit method agrees: True
this laptop's page size: 16384 bytes (16 KB)
```

Look at addresses 4,095 and 4,096. They sit next to each other for the program, but they land in frames 5 and 2, far apart in real memory. The program never knows. The laptop that ran this uses pages of 16 KB; many other computers use 4 KB.

<figure class="scene3d"><div class="scene3d-box" data-scene="pp_vl_pages"></div><figcaption>An address takes the line of its page to a frame and keeps its place inside it. Send 4,095 and then 4,096: two neighbours for the program, two far places in real memory.</figcaption></figure>

> [!DEFINITION] Virtual memory and page table
> **Virtual memory** is the address space a program sees: one unbroken row, starting at 0. The **page table** maps each virtual page to a real **frame** of physical memory. The processor keeps its recent lookups in a small cache, so most of the time it need not read the table.

### Pages on demand

Paging gives a second gift. A page does not need real memory until the program uses it. The program can ask for a gigabyte, and the operating system only writes that down. Real memory is given page by page, at the moment a page is first touched. We can watch this on the laptop. We ask for 1 GB, then write one byte into each page of the first 256 MB:

```text
== 5b. Pages on demand: map 1 GB, then touch 256 MB of it
resident memory before:   1023.5 MB
after mapping 1 GB:       1023.5 MB   (+0.0 MB)
after touching 256 MB:    1279.5 MB   (+256.0 MB, 16384 pages written)
```

Asking for 1 GB took no real memory. Touching 16,384 pages of 16 KB cost exactly 256 MB. The **resident memory** is the real memory a program holds, and it grew only where pages were used. A program that books a lot but uses little costs only what it uses.

The waste of paging is small and has a clear bound. Only the last page of a piece of memory can be partly empty, so the piece wastes less than one page:

```text
== 5c. The waste of paging is the unused end of the last page
       1 bytes -> 1 pages of 4096 =   4096 bytes, 4095 unused
    4096 bytes -> 1 pages of 4096 =   4096 bytes,    0 unused
    4097 bytes -> 2 pages of 4096 =   8192 bytes, 4095 unused
   10000 bytes -> 3 pages of 4096 =  12288 bytes, 2288 unused
```

There is no external fragmentation at all, because every page has the same size and any free frame fits any page.

### Sharing and copy-on-write

Paging gives a third gift: sharing. Two page tables can point to the same frame. On Linux or macOS, a program can start a copy of itself. The copy gets a new page table that points to the same frames as the original.

Nothing is copied. Only when one of them writes to a shared page does the operating system copy that one page first. This is **copy-on-write**. Memory is copied only where the two really differ.

> [!DEFINITION] Copy-on-write
> A way to share memory safely. Several owners point to the same page. When one owner wants to change it, that owner gets a private copy of that page first, and the others keep the original.

## The two halves together

Put the halves side by side. A language model's KV cache grows one token at a time, its final size is unknown, and many requests of different sizes come and go. Serving systems before vLLM stored each cache in one contiguous run, booked for the longest possible answer. That is the old allocator with all its waste: booked space that is not used yet, rounding, and gaps between runs.

The vLLM paper's move is to treat the KV cache the way an operating system treats a program's memory:

| Operating system | vLLM |
|---|---|
| a process (a running program) | a request |
| a byte | a token's keys and values |
| a page of 4 KB or 16 KB | a block of a fixed number of tokens (16 in the paper's experiments) |
| the page table | the block table of each request |
| a page given when first touched | a block given when the last one is full |
| copy-on-write when a process forks | copy-on-write when several answers share one prompt |

An example: a block holds 16 tokens, and token 35 is wanted. 35 = 2 × 16 + 3, so it is in block 2 of its request, at place 3. If the block table sends block 2 to block 7 of the GPU, the keys are at place 3 of block 7. It is the calculation from above, with tokens for bytes.

One thing does not carry over for free. A program reads memory through the processor, which follows the page table in hardware. Attention reads keys and values in a GPU kernel, which expected them in one contiguous tensor. So the paper had to write a new attention kernel that follows the block table: **PagedAttention**. [Part 1](part-1-the-big-idea.md) starts the paper, and [Part 3](part-3-pagedattention.md) opens that kernel.

> [!TIP] Try it yourself
> Use the page table of the picture: pages 0 to 3 are in frames 5, 2, 7 and 0, with 4,096 bytes each. Where is the virtual address 13,000?

<details><summary>The answer</summary>

13,000 divided by 4,096 is 3, remainder 712. So it is in page 3 at offset 712. Page 3 is in frame 0. The physical address is 0 × 4,096 + 712 = 712.

</details>

> [!TAKEAWAYS] Key takeaways
> - **One long piece for each request leaves gaps.** In our 32 slots, 16 were free, but a request for 12 was refused.
> - **Small blocks that can sit anywhere** make every free block useful. Over a long trace, they kept 91.9% of the memory holding data, against 81.6%.
> - **Paging** cuts memory into pages of one size. A table says where each page is. One division and one look at the table find any byte.
> - **Pages come on demand,** so only the last page of a piece of memory is partly empty. Two tables can also share one page, with a copy only when somebody writes.
> - **vLLM** does this with the KV cache: blocks for pages, tokens for bytes, requests for programs.

## Check yourself

<details><summary>What is the difference between internal and external fragmentation?</summary>

Internal: memory was given to a request, and the request never fills it. External: the memory is free, but the gaps are too small to use.

</details>

<details><summary>Why does paging have no external fragmentation?</summary>

All pages have the same size. Any free frame fits any page, so no free frame is useless.

</details>

<details><summary>What happens when two programs share a page and one of them writes?</summary>

The system copies this one page first. The writer changes its copy, and the other program keeps the original.

</details>

Now both halves are ready. [The Big Idea](part-1-the-big-idea.md) opens the paper and shows why a server needs them together.

<details>
<summary>Run it yourself</summary>

The script behind both background pages is [`code/papers/vllm/vllm_partb.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/vllm/vllm_partb.py). It runs the tiny attention example, tests the cached keys of OPT-125M, rebuilds one attention layer from the cache, and replays the allocator traces. It also translates addresses and maps 1 GB of memory to watch pages arrive. The numbers are saved in `results/partb.json`, and the full output is in `results/partb_stdout.txt`. It runs on a CPU in under a minute.

```bash
pip install torch transformers psutil
python vllm_partb.py   # downloads facebook/opt-125m (about 250 MB)
```

<figure><img src="/img/papers/vllm/partb-run.png" alt="Terminal output of vllm_partb.py: the tiny attention example, the cached keys test, the layer rebuilt from the cache, the allocator runs, address translation and pages on demand" loading="lazy" /><figcaption>The full output of vllm_partb.py, as it ran for this article.</figcaption></figure>

</details>

## The paper and the code

[vLLM on arXiv](https://arxiv.org/abs/2309.06180) · [vLLM on GitHub](https://github.com/vllm-project/vllm) · [our scripts for this page](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/vllm)

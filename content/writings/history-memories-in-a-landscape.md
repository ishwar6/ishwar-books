---
title: "Memories in a Landscape"
description: "1982 to 1985: a physicist who has run out of problems stores memories as valleys, and three other researchers build a network that learns by dreaming."
date: 2027-01-01
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 3
motif: timeline
accent: "#e0a96d"
---

At the end of the 1960s John Hopfield had a problem: he had run out of problems. He was a physicist who studied solids, and he was good at it. But he could no longer find questions there that suited his talents. "I was looking for a PROBLEM, not a problem," he wrote later, [as *Quanta Magazine* quotes him](https://www.quantamagazine.org/the-strange-physics-that-gave-birth-to-ai-20250430/).

He found one that was large enough. At the end of his career it stood on a slide of his Nobel lecture:

> "How mind emerges from brain is to me the deepest question posed by our humanity."
>
> John Hopfield, Nobel Prize in Physics 2024, [Nobel lecture](https://www.nobelprize.org/uploads/2025/01/hopfield-lecture.pdf), 2024

[One neuron could not even learn XOR](history-a-limit-and-two-winters.md), and the money for such work was small. Then, in the 1980s, the field came back. This page tells how physics helped. The next one tells how the hidden layers finally learned.

<figure class="narrow"><img src="/img/writings/history/h1-hopfield-photo.jpg" alt="John Hopfield, an older man in a suit, at the Nobel lectures in Stockholm" loading="lazy" /><figcaption>John Hopfield at the Nobel lectures at Stockholm University, December 2024. Photo: Jay Dixit, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

## 1982: memories in a landscape

### How the idea came

Hopfield was invited to a meeting about neuroscience, and was fascinated. In 1980 he moved to the California Institute of Technology, where he had computers to play with. [The Nobel committee's account](https://www.nobelprize.org/uploads/2024/11/popular-physicsprize2024-3.pdf) says what he brought along: the physics of magnets.

In a magnet, each atom is a tiny magnet too, and it pulls on its neighbours. Nobody gives orders. Still, the atoms settle together into a pattern. Hopfield asked whether neurons could do the same, and whether the pattern could be a memory.

Think of the first three notes of a song you know. The rest comes by itself. You did not look it up under a number, as a computer does. A piece of the memory brought back the whole.

> [!PAPER] Hopfield (1982), Neural networks and physical systems with emergent collective computational abilities · abstract · page 1
> [![The abstract of the 1982 paper, with the words correctly yields an entire memory from any subpart of sufficient size marked](/img/writings/history/h1-hopfield.png)](/img/writings/history/h1-hopfield.png)
>
> **What it says:** the model is a memory "which correctly yields an entire memory from any subpart of sufficient size".
>
> **What it means:**
>
> "Any subpart of sufficient size" is the three notes of the song. "Collective" is the key word of the title. No single neuron holds the memory. It is spread over all the connections, so the network still works when a few of them fail.

<figure class="fig sketch"><svg viewBox="0 0 600 370" role="img" aria-label="A landscape with three valleys. Each valley holds one stored memory. A ball placed on a slope, a damaged letter, rolls down into the nearest valley, the whole letter."><path class="sk-l0 sk-thick" d="M13.5 89.1 C21.2 95.8, 43.3 102, 59.4 130.8 C75.5 159.6, 93.3 259, 110.1 262 C126.8 265.1, 144.2 174.5, 159.9 149.3 C175.7 124, 188.5 108.8, 204.4 110.5 C220.3 112.1, 239.5 130.5, 255.4 159.1 C271.2 187.7, 283.9 281.8, 299.5 281.9 C315.1 282, 333.1 189.4, 349.1 159.7 C365.2 130, 379.6 103.8, 395.6 103.7 C411.5 103.7, 428.3 134.5, 444.9 159.3 C461.5 184.2, 478.6 257.7, 495.2 252.7 C511.8 247.7, 529.5 157.6, 544.6 129.4 C559.7 101.3, 578.9 91.4, 585.9 83.9 M14.9 90.6 C23 97.1, 45.4 100.9, 61.2 129.6 C77 158.4, 93 259.7, 109.5 263.1 C126 266.4, 144.1 175.1, 160.1 149.8 C176.2 124.4, 190.2 109.2, 205.8 111 C221.4 112.8, 238.2 132.3, 253.8 160.6 C269.5 188.9, 283.6 281, 299.7 280.8 C315.9 280.5, 334.9 188.5, 350.7 159.3 C366.5 130.1, 378.8 105.5, 394.6 105.3 C410.4 105.2, 428.7 134.3, 445.5 158.6 C462.3 182.9, 478.8 256, 495.6 251 C512.3 246.1, 531.1 156.8, 546.2 128.8 C561.2 100.8, 579.4 90.6, 586 83.1"/><text class="sk-t sk-c3 sk-b" x="110" y="312" font-size="32" text-anchor="middle">O</text><text class="sk-t sk-c3 sk-b" x="300" y="332" font-size="32" text-anchor="middle">H</text><text class="sk-t sk-c3 sk-b" x="495" y="302" font-size="32" text-anchor="middle">X</text><circle class="sk-f2" cx="238" cy="116" r="17"/><path class="sk-l2" d="M246.1 100.6 C249.1 102.2, 251.3 106.6, 252.6 109.8 C253.9 113.1, 255 116.7, 254.1 120.1 C253.3 123.6, 250.4 128.1, 247.3 130.3 C244.1 132.6, 238.7 134.2, 235.1 133.8 C231.5 133.3, 227.7 130.2, 225.7 127.5 C223.7 124.7, 223.3 120.9, 223 117.3 C222.7 113.7, 222.3 108.9, 224.1 106 C225.9 103.1, 229.6 100.5, 233.6 100 C237.6 99.6, 245.1 102.1, 248 103.3 C250.9 104.5, 250.8 106.8, 250.8 107.1 M242.1 99.9 C245.2 100.8, 248.3 104.6, 250.6 107.7 C252.8 110.8, 256 115.2, 255.5 118.5 C254.9 121.8, 250.1 125.1, 247.4 127.5 C244.6 130, 242.2 132.9, 239.1 133 C235.9 133.1, 231.1 130.7, 228.6 128.2 C226 125.8, 224.6 122, 223.8 118.4 C223 114.8, 222.6 109.5, 224 106.5 C225.4 103.5, 229.1 101.5, 232.3 100.4 C235.4 99.3, 241.4 100.4, 243 100.1 C244.6 99.7, 242.1 98.1, 241.8 98.3"/><path class="sk-l2 sk-thick" d="M249.7 146.7 C258.2 161.2, 262.2 180.2, 282.9 229.5 M250.2 146.4 C262.4 178.2, 275.9 212.1, 282.9 230.9"/><path class="sk-l2" d="M281.4 229.9 C279.4 229, 278 227, 271 222.7 M282.2 229.9 C279.5 227.9, 277.5 226.3, 271.5 222.2"/><path class="sk-l2" d="M282.6 229.5 C282.6 227.7, 283.6 225.3, 284 217.3 M282.3 230.4 C282.9 227.4, 283.5 224.2, 284.1 217.3"/><text class="sk-t sk-c2 sk-b" x="200" y="50" font-size="21" text-anchor="middle">a damaged H</text><text class="sk-t" x="200" y="76" font-size="20" text-anchor="middle">starts here</text><text class="sk-t" x="478" y="50" font-size="20" text-anchor="middle">height = energy</text><text class="sk-t" x="300" y="362" font-size="21" text-anchor="middle">Each valley is one memory.</text></svg><figcaption>Every possible state of the network is a place in the landscape. The stored memories are the valleys. A damaged memory starts on a slope and rolls down.</figcaption></figure>

### The mathematics of a valley

> [!DEFINITION] Hopfield network
> A network in which every neuron connects to every other neuron, equally strongly in both directions. Each neuron is $$+1$$ (on) or $$-1$$ (off). Neurons are updated one at a time until nothing changes.

<figure class="narrow"><img src="/img/writings/history/img-hopfield.png" alt="A diagram of a Hopfield network with four neurons, each feeding its output back to the inputs of all the others" loading="lazy" /><figcaption>A Hopfield network with four neurons. Every output feeds back into every other neuron. Diagram by Deditos, CC BY-SA 3.0, via Wikimedia Commons.</figcaption></figure>

To store one pattern, make neurons that agree help each other, and neurons that disagree hold each other down. For several patterns, add the part from each one:

$$
w_{ij} = \frac{1}{N} \sum_{p} s_i^{p} \, s_j^{p} \quad (i \neq j), \qquad w_{ii} = 0
$$

Here $$w_{ij}$$ is the connection between neurons $$i$$ and $$j$$. The number $$s_i^p$$ is the value of neuron $$i$$ in pattern $$p$$, and $$N$$ is the number of neurons. This is close to Hebb's guess of 1949: cells that are active together get a stronger link.

To recall, each neuron looks at the others and follows the majority, weighted by the connections:

$$
s_i \leftarrow \begin{cases} +1 & \text{if } \sum_j w_{ij} s_j > 0 \\ -1 & \text{if } \sum_j w_{ij} s_j < 0 \end{cases}
$$

If the sum is exactly 0, the neuron stays as it is. And the height of the landscape is the **energy**:

$$
E = -\frac{1}{2} \sum_{i} \sum_{j} w_{ij} \, s_i \, s_j
$$

The sum goes over all pairs. Each pair appears twice, which is why there is a $$\frac{1}{2}$$. A positive connection wants two equal values, and a negative one wants two opposite values. Each pair that gets what it wants makes $$E$$ lower.

Hopfield's point was that each flip by the rule can only lower $$E$$. There are only so many states, so the network must come to rest in a valley.

<details><summary>Why a flip always lowers the energy</summary>

Let $$u_i = \sum_j w_{ij} s_j$$ be what neuron $$i$$ hears from the others. Flip it from $$s_i$$ to $$-s_i$$. Only the pairs with neuron $$i$$ change, and the energy changes by

$$
\Delta E = 2 \, s_i \, u_i
$$

The rule flips a neuron only when $$s_i$$ and $$u_i$$ have opposite signs. So $$\Delta E$$ is below zero. This needs equal weights in both directions and no link from a neuron to itself. In the example that comes next, it gives $$2 \times (-1) \times 2 = -4$$.
</details>

**By hand.** Take three neurons and the pattern $$(+1, +1, -1)$$. To keep the numbers whole, leave out the factor $$\frac{1}{N}$$. Then $$w_{12} = 1$$, $$w_{13} = -1$$ and $$w_{23} = -1$$.

Now damage the second neuron: $$(+1, -1, -1)$$. The three pairs give $$-1$$, $$+1$$ and $$-1$$, which add up to $$-1$$, so $$E = 1$$.

Update neuron 2. Its sum is $$1 \times 1 + (-1) \times (-1) = 2$$, so it turns to $$+1$$. All three pairs now give $$+1$$, and $$E = -3$$. The memory is whole again, and the energy went down.

### Run it: repair a letter

We stored three letters of 10 by 10 dots in one network of 100 neurons. Then we flipped 25 dots of the H, a quarter of the picture.

[![Terminal: a letter H with 25 wrong dots is repaired completely. A table shows how recall fails as more patterns are stored](/img/writings/history/h1_hopfield-run.png)](/img/writings/history/h1_hopfield-run.png)

The left picture is hard to read even for you. The network brings back every dot. It needed 25 flips, and the energy fell at each one.

The lower table is a different test. Here nothing is damaged. We start at a stored pattern and see if the network keeps it. With 15 patterns, 68% stay perfect, and 88% keep all but a few dots. So "it works" depends on what you call a success.

Now ask for too much. Hopfield found by experiment that about $$0.15\,N$$ random patterns fit before the errors become severe. For 100 neurons that is 15. It is a rough limit: some errors come earlier.

<figure class="fig"><svg viewBox="0 0 720 340" role="img" aria-label="Share of stored patterns that come back with fewer than 5 wrong dots, in a network of 100 neurons: 5 patterns 100%, 10 patterns 99%, 15 patterns 88%, 20 patterns 67%, 25 patterns 36%, 30 patterns 10%"><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="64" y1="290.0" x2="520" y2="290.0"/><text class="t-tick" x="56.0" y="294.0" text-anchor="end">0%</text><line class="grid" x1="64" y1="225.0" x2="520" y2="225.0"/><text class="t-tick" x="56.0" y="229.0" text-anchor="end">25%</text><line class="grid" x1="64" y1="160.0" x2="520" y2="160.0"/><text class="t-tick" x="56.0" y="164.0" text-anchor="end">50%</text><line class="grid" x1="64" y1="95.0" x2="520" y2="95.0"/><text class="t-tick" x="56.0" y="99.0" text-anchor="end">75%</text><line class="grid" x1="64" y1="30.0" x2="520" y2="30.0"/><text class="t-tick" x="56.0" y="34.0" text-anchor="end">100%</text><text class="t-tick" x="64.0" y="310.0" text-anchor="middle">5</text><text class="t-tick" x="155.2" y="310.0" text-anchor="middle">10</text><text class="t-tick" x="246.4" y="310.0" text-anchor="middle">15</text><text class="t-tick" x="337.6" y="310.0" text-anchor="middle">20</text><text class="t-tick" x="428.8" y="310.0" text-anchor="middle">25</text><text class="t-tick" x="520.0" y="310.0" text-anchor="middle">30</text><line class="axis" x1="64" y1="290" x2="520" y2="290"/><polyline class="l1" points="64.0,30.0 155.2,32.6 246.4,61.2 337.6,115.8 428.8,196.4 520.0,264.0"/><g class="mark"><title>fewer than 5 wrong, 5: 100%</title><circle class="s1 ring" cx="64.0" cy="30.0" r="5"/></g><g class="mark"><title>fewer than 5 wrong, 10: 99%</title><circle class="s1 ring" cx="155.2" cy="32.6" r="5"/></g><g class="mark"><title>fewer than 5 wrong, 15: 88%</title><circle class="s1 ring" cx="246.4" cy="61.2" r="5"/></g><g class="mark"><title>fewer than 5 wrong, 20: 67%</title><circle class="s1 ring" cx="337.6" cy="115.8" r="5"/></g><g class="mark"><title>fewer than 5 wrong, 25: 36%</title><circle class="s1 ring" cx="428.8" cy="196.4" r="5"/></g><g class="mark"><title>fewer than 5 wrong, 30: 10%</title><circle class="s1 ring" cx="520.0" cy="264.0" r="5"/></g><polyline class="l2" points="64.0,30.0 155.2,40.4 246.4,113.2 337.6,186.0 428.8,240.6 520.0,287.4"/><g class="mark"><title>perfect, 5: 100%</title><circle class="s2 ring" cx="64.0" cy="30.0" r="5"/></g><g class="mark"><title>perfect, 10: 96%</title><circle class="s2 ring" cx="155.2" cy="40.4" r="5"/></g><g class="mark"><title>perfect, 15: 68%</title><circle class="s2 ring" cx="246.4" cy="113.2" r="5"/></g><g class="mark"><title>perfect, 20: 40%</title><circle class="s2 ring" cx="337.6" cy="186.0" r="5"/></g><g class="mark"><title>perfect, 25: 19%</title><circle class="s2 ring" cx="428.8" cy="240.6" r="5"/></g><g class="mark"><title>perfect, 30: 1%</title><circle class="s2 ring" cx="520.0" cy="287.4" r="5"/></g><line class="grid" x1="526.0" y1="264.0" x2="536.0" y2="264.0"/><rect class="s1" x="540.0" y="259.0" width="10" height="10" rx="2"/><text class="t-note" x="556.0" y="268.0" text-anchor="start">fewer than 5 wrong: 10%</text><line class="grid" x1="526.0" y1="287.4" x2="536.0" y2="287.4"/><rect class="s2" x="540.0" y="282.4" width="10" height="10" rx="2"/><text class="t-note" x="556.0" y="291.4" text-anchor="start">perfect: 1%</text><text class="t-tick" x="292.0" y="330.0" text-anchor="middle">patterns stored in 100 neurons</text><text class="t-tick" x="14.0" y="18.0" text-anchor="start">% of patterns that come back</text></svg><figcaption>Our network of 100 neurons with random patterns. We start at a stored pattern and see if it stays. Around 15 patterns the trouble begins. At 30, only 1% of the patterns stay perfect, although most dots are still right. Hopfield's own network used 0 and 1 in place of −1 and +1, and it failed somewhat earlier.</figcaption></figure>

Repair is not guaranteed even with few patterns. The start must lie on the slope of the right valley. Turn every dot of a pattern around, and the energy is the same. So each memory has a false twin. And when many valleys crowd together, the network can rest in a mixture that nobody stored. It has no way to warn you.

Here is that landscape for two memories, calculated from the energy formula.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h1_valley"></div><figcaption>The energy of a network of 100 neurons with two stored memories. Low corners are places of rest. With 25 wrong dots the ball rolls back to memory A. Try 75 wrong dots, or the mixture, and see where it ends.</figcaption></figure>

### Who was first?

Hopfield did not start from nothing. In 1972 Shun-ichi Amari in Japan had [already published](https://doi.org/10.1109/t-c.1972.223477) a network of this kind that learns patterns. Some people say "Amari-Hopfield network" for this reason. What Hopfield added was the energy, in a form that physicists knew. It brought many of them into the field.

## 1983 to 1985: a network that dreams

Geoffrey Hinton wanted to know how the brain works. He had tried physiology, physics, philosophy and psychology, and for a while he [worked as a carpenter](https://learn.deeplearning.ai/specializations/deep-learning/lesson/yeck9/geoffrey-hinton-interview). In Britain, he recalled, neural networks were "regarded as kind of silly". In California he met people who did not think so.

With Terrence Sejnowski, a former student of Hopfield, and David Ackley, he gave Hopfield's network another job. It should not only store pictures. It should find the causes behind them. For that it needed hidden neurons, and it needed some luck. A Hopfield network only rolls downhill, so it can get stuck in a poor valley. Theirs was allowed to climb now and then, by chance.

How often? They took the answer from the physics of gases, from Ludwig Boltzmann. So they called it the **Boltzmann machine**. After a while, the chance to find the network in a state depends only on the energy of that state:

$$
P(\text{state}) = \frac{e^{-E(\text{state})/T}}{\sum_{\text{all states}} e^{-E/T}}
$$

$$E$$ is the energy and $$T$$ is the temperature, a knob for the amount of chance. The sum below makes all the chances add up to 1. Take two states with energies 0 and 1, and $$T = 1$$. Their shares are $$1$$ and $$e^{-1} \approx 0.37$$.

So the low state has the chance $$1 / 1.37 \approx 0.73$$, and the high one has $$0.27$$. One neuron at a time uses the same numbers. If switching on would cost 1 unit of energy, it still switches on 27% of the time.

Learning had two phases. Here a neuron is 1 (on) or 0 (off). Some neurons are **visible** and hold the data, and the others are hidden. In the first phase, the visible neurons are fixed to real data, and neurons that are on together get a stronger link.

In the second, the network runs freely and makes up its own data. Hinton calls this dreaming. Now neurons that are on together get a weaker link:

$$
\Delta w_{ij} = \eta \, \big( p_{ij}^{\text{data}} - p_{ij}^{\text{dream}} \big)
$$

$$\Delta w_{ij}$$ is the change of one connection, and $$\eta$$ is a small step size. The two $$p$$ say how often neurons $$i$$ and $$j$$ are on together. If that is 0.7 with data and 0.4 in dreams, and $$\eta = 0.1$$, the link grows by 0.03. When the dreams match the world, the change is zero.

<figure class="fig sketch"><svg viewBox="0 0 600 380" role="img" aria-label="The two phases of a Boltzmann machine. Awake it sees data, and links between neurons that are on together grow. Dreaming it makes its own data, and such links shrink."><path class="sk-l0 sk-dash" d="M298.3 18.9 C302 76.1, 300.6 131.9, 298.7 298.9 M299.5 19.9 C300.4 117.6, 301.6 215.5, 299.9 299.4"/><text class="sk-t sk-c1 sk-b" x="150" y="38" font-size="25" text-anchor="middle">awake</text><path class="sk-f1" d="M74 60L226 60Q238 60 238 72L238 128Q238 140 226 140L74 140Q62 140 62 128L62 72Q62 60 74 60Z"/><path class="sk-l1" d="M74.9 61.9 C103.8 58, 136.5 58.9, 225.6 61.3 M73.8 59 C130.9 58.6, 186.4 60.1, 226.4 58.9 M226 60 C235.8 58.1, 238 62.7, 238.9 70.5 M225.8 60.4 C232.8 61.2, 236.8 64.7, 239.1 73.4 M238.3 70.1 C236.7 85.9, 238 99.2, 236 130 M238.3 72.3 C238.2 84.8, 237.4 95.7, 237 127.9 M238 128 C238.7 134, 232.6 142.1, 224.8 139.7 M239.1 126.5 C239.3 136.3, 233.7 140.1, 225.9 142 M224.6 140.4 C167.1 139.3, 107 141.1, 76.2 141.7 M226.6 141 C184.6 140.3, 140.9 139.9, 74 139.9 M74 140 C68.1 139.9, 64 133.9, 63.5 126.1 M72.3 138.4 C66.9 141.3, 61.9 136.9, 60.6 126.8 M60.6 126.5 C61.9 112.4, 62.7 94.5, 62.8 73.8 M62.2 127.5 C61.9 111.9, 61.2 96.8, 61.9 71.2 M62 72 C63.1 61.8, 67.6 59.1, 72.6 59.9 M63.2 72.9 C63.4 62.1, 65.1 58.4, 74 59.5 M74 60 C74 60, 74 60, 74 60 M74 60 C74 60, 74 60, 74 60"/><text class="sk-t sk-b" x="150" y="94" font-size="20" text-anchor="middle">real data</text><text class="sk-t" x="150" y="119.6" font-size="20" text-anchor="middle">comes in</text><path class="sk-l1 sk-thick" d="M149.7 144.7 C151.5 150.7, 149.1 161.3, 150.9 185.5 M150.2 144.4 C149.9 159.7, 150.8 177.2, 150.9 186.9"/><path class="sk-l1" d="M149.4 185.9 C148.1 184.4, 147.4 181.8, 142.5 175.6 M150.2 185.9 C148.3 183.3, 147 181, 143 175.1"/><path class="sk-l1" d="M150.6 185.5 C151.5 184.1, 153.3 181.9, 156.4 175 M150.3 186.4 C151.9 183.7, 153.6 181, 156.6 175"/><circle class="sk-f1" cx="102" cy="218" r="23"/><path class="sk-l1" d="M110.7 198.9 C115 200.4, 119.9 203.8, 121.9 208 C123.9 212.1, 123.7 219.3, 122.5 223.8 C121.4 228.3, 118.5 232.2, 114.8 234.9 C111.1 237.6, 105 240.2, 100.4 240 C95.9 239.8, 90.9 236.9, 87.6 233.5 C84.2 230.2, 80.8 224.9, 80.3 220.1 C79.7 215.2, 81.6 208.5, 84.2 204.6 C86.7 200.7, 90.7 197.4, 95.7 196.7 C100.6 196, 110.7 199.3, 114.1 200.3 C117.4 201.2, 115.9 202.3, 115.6 202.4 M95.6 197.5 C99.9 195.7, 106 194.7, 110.1 196.5 C114.3 198.2, 118.3 204, 120.5 208 C122.8 212, 124.5 216.2, 123.8 220.4 C123 224.6, 119.3 230, 116 233.2 C112.6 236.5, 108.1 239.9, 103.7 240 C99.3 240.1, 93.6 236.9, 89.7 233.7 C85.7 230.5, 81.3 224.8, 80.2 220.7 C79 216.5, 80.3 212.7, 82.8 208.8 C85.3 205, 93.2 199.4, 95.3 197.7 C97.4 195.9, 95.4 197.8, 95.4 198.2"/><circle class="sk-f1" cx="198" cy="218" r="23"/><path class="sk-l1" d="M201.6 197.1 C206.1 197.6, 212.2 200.8, 215.2 204 C218.2 207.2, 219.6 211.8, 219.5 216.3 C219.4 220.8, 217.6 227.4, 214.6 231.2 C211.7 235, 206.2 238.4, 201.8 239.2 C197.4 240.1, 192.5 238.5, 188.3 236.4 C184.2 234.3, 178.7 231, 176.9 226.6 C175 222.3, 175.5 214.7, 177.1 210.3 C178.8 205.9, 182.1 202.5, 186.6 200.3 C191.1 198.2, 200.8 197.9, 204 197.6 C207.2 197.2, 205.8 198.2, 205.7 198.3 M187.2 199.5 C190.7 196.9, 197.1 194.7, 201.4 195.7 C205.8 196.6, 210 201.3, 213.2 205.1 C216.3 208.9, 220.4 213.8, 220.5 218.5 C220.5 223.1, 216.9 229.6, 213.6 233 C210.2 236.4, 204.4 237.7, 200.3 238.6 C196.1 239.6, 192.3 240.5, 188.6 238.5 C185 236.5, 180.3 231.7, 178.6 226.8 C177 221.9, 177.6 213.7, 178.8 209 C180 204.4, 184.5 200.5, 185.7 198.9 C187 197.3, 185.6 199, 186.2 199.2"/><path class="sk-l1 sk-thick" d="M125.8 217.4 C138.5 216.2, 143.6 220.1, 170.8 217.4 M127.9 218.8 C140.2 219, 154.5 219, 173 217.5"/><text class="sk-t" x="150" y="272" font-size="20" text-anchor="middle">on together: the link</text><text class="sk-t sk-c3 sk-b" x="150" y="298" font-size="21" text-anchor="middle">grows</text><text class="sk-t sk-c4 sk-b" x="450" y="38" font-size="25" text-anchor="middle">dreaming</text><path class="sk-f4" d="M374 60L526 60Q538 60 538 72L538 128Q538 140 526 140L374 140Q362 140 362 128L362 72Q362 60 374 60Z"/><path class="sk-l4" d="M374.9 58.3 C403.5 63.5, 434.4 59.8, 526.1 62.1 M374.3 60 C423.3 59.3, 470.6 58.7, 525.2 59.2 M526 60 C532.7 59, 539.9 64.5, 537.2 70 M524.3 58.7 C532.7 58.1, 539.8 61.8, 537.2 73.1 M536 74.2 C538.9 91.6, 536.4 109.4, 537.8 129.8 M538.6 71.3 C538.8 88, 539.4 103.8, 538.5 127.7 M538 128 C539.5 135.9, 533.9 139.7, 525.7 139.7 M538.2 129.4 C535.6 137.5, 533.7 138.6, 526.1 142.2 M527 142.1 C471.3 137, 418.3 137.1, 376.1 140.8 M526.7 140.9 C477.5 140.6, 428.8 140.5, 373.9 140.8 M374 140 C367.5 139.5, 363.8 135.6, 364.1 126.9 M376 138.9 C364.9 140.8, 363.4 135.5, 360.4 130.5 M362.3 126 C362.5 116.7, 362.9 101.8, 361.1 72.9 M362.8 127.5 C362.9 113.9, 362.7 99.3, 361.1 72.9 M362 72 C361.6 65.7, 365.9 59.7, 376.1 60 M361.8 72.3 C362.4 64, 368.5 61.8, 373 58.7 M374 60 C374 60, 374 60, 374 60 M374 60 C374 60, 374 60, 374 60"/><text class="sk-t sk-b" x="450" y="94" font-size="20" text-anchor="middle">its own data</text><text class="sk-t" x="450" y="119.6" font-size="20" text-anchor="middle">made freely</text><path class="sk-l4 sk-thick" d="M449.7 145.6 C450.8 153.1, 451 159, 451.4 186.3 M450.7 143.2 C449.7 158.4, 450.1 173.7, 449.7 184.9"/><path class="sk-l4" d="M449.4 186.2 C448.1 183.7, 446.7 181, 442.7 174.3 M450.4 186.2 C447.4 181.9, 444.9 177.9, 443.4 175.2"/><path class="sk-l4" d="M450.6 185.7 C451.4 183.3, 452.6 181.1, 456.6 175.3 M449.7 185.9 C452.9 181.5, 455.3 177.2, 456.9 175.1"/><circle class="sk-f4" cx="402" cy="218" r="23"/><path class="sk-l4" d="M393 196.7 C396.8 194.4, 403.3 193.9, 407.6 195 C411.8 196.2, 415.7 199.8, 418.4 203.8 C421.1 207.8, 424.2 213.9, 423.9 219 C423.6 224.1, 420.1 230.8, 416.7 234.4 C413.4 238, 408.2 240.1, 403.9 240.7 C399.6 241.4, 394.5 241.1, 390.7 238.5 C387 235.9, 383.1 229.9, 381.5 225 C379.9 220.1, 378.7 214.1, 381.2 209.1 C383.7 204.1, 393.3 197.3, 396.5 195 C399.6 192.6, 400.2 194.4, 400.1 195 M392.8 198.1 C396.7 196.1, 402.4 195.9, 407.1 196.9 C411.8 197.9, 418 200.1, 420.8 204.1 C423.6 208.1, 424.4 215.7, 423.7 220.9 C423.1 226.2, 420.2 232, 416.9 235.6 C413.6 239.3, 408.2 242.6, 403.8 242.8 C399.5 243, 394.6 240.2, 390.8 237.1 C387 233.9, 382.3 228.5, 380.9 223.6 C379.6 218.8, 380.9 212.7, 382.6 208.1 C384.3 203.5, 389.4 197.6, 391.2 196 C393 194.3, 393 197.4, 393.3 198"/><circle class="sk-f4" cx="498" cy="218" r="23"/><path class="sk-l4" d="M504.8 195.6 C508.9 197, 513.5 202.8, 515.8 207.3 C518.1 211.8, 519.3 217.8, 518.6 222.6 C517.9 227.4, 514.9 233, 511.5 236.1 C508.1 239.2, 503 241.2, 498.3 241.3 C493.5 241.4, 486.8 240.1, 483.2 236.8 C479.6 233.5, 477.1 226.4, 476.5 221.4 C475.8 216.4, 476.9 211.1, 479.3 206.7 C481.6 202.4, 485.7 197.2, 490.4 195.4 C495.1 193.6, 504.5 195.8, 507.4 196.1 C510.4 196.4, 508.4 196.5, 508.3 197.1 M507.2 196 C511.4 197.6, 517.9 202.9, 519.8 207.8 C521.7 212.6, 520 220.2, 518.3 225.1 C516.7 230.1, 514 234.6, 509.9 237.3 C505.7 240, 498 241.9, 493.4 241.3 C488.7 240.8, 484.6 237.8, 481.9 233.9 C479.3 230, 477.5 223.1, 477.6 217.8 C477.6 212.5, 480 206, 482.4 202.2 C484.9 198.4, 487.9 196.2, 492.1 195.2 C496.4 194.2, 504.8 195.8, 507.8 196.3 C510.7 196.8, 509.8 197.7, 509.8 198.1"/><path class="sk-l4 sk-thick" d="M425.8 218.3 C438.2 218.3, 445.9 217.5, 471.3 218.3 M428.4 217.5 C438.1 217.5, 449.7 217.6, 471.8 217.8"/><text class="sk-t" x="450" y="272" font-size="20" text-anchor="middle">on together: the link</text><text class="sk-t sk-cbad sk-b" x="450" y="298" font-size="21" text-anchor="middle">shrinks</text><text class="sk-t" x="300" y="350" font-size="21" text-anchor="middle">Dreams like the data? Then nothing changes.</text></svg><figcaption>The two phases. The first makes the network believe what it sees. The second makes it doubt what it dreams.</figcaption></figure>

> "We decided we were going to get the Nobel Prize in physiology or medicine. It never occurred to us that if it wasn't how the brain works, we could get the Nobel Prize in physics."
>
> Geoffrey Hinton, Nobel Prize in Physics 2024, [Nobel lecture (transcript by The Singju Post)](https://singjupost.com/transcript-of-nobel-prize-lecture-geoffrey-hinton-nobel-prize-in-physics-2024), 2024

The machine was beautiful and, in his words in the same lecture, "much too slow". For each small step of learning, the network had to run until its chances settled, and then long enough to count.

## What came of it, and what may come next

The landscape is still in use. In 2020 a group in Austria [studied a modern Hopfield network](https://arxiv.org/abs/2008.02217). Its update is the same as the attention step of a Transformer. So recall from a landscape and attention turn out to be close relatives.

The Boltzmann machine had a second life too. Around 2006, a simpler form of it helped to prepare deep networks for training, one layer at a time. Hinton compared this in his Nobel lecture to an enzyme: it starts a change, and then you do not need it any more. [The quiet years](history-the-quiet-years-and-deep-learning.md) tells that part.

The scale is the other surprise. Hopfield worked with 30 neurons, which have 435 connections. His computer was too slow to do much with 100. The Nobel committee compares that with today's language models, which can have more than a trillion.

One hope is still open. Hinton said in the same lecture that he still expects sleep to be part of the answer when we understand how the brain learns.

> [!NOTE] A thought
> Hopfield brought a good tool from another field and looked for a large enough question. I think that many fields wait for such a visitor. It also takes courage: he left the place where he was already an expert.

> [!TAKEAWAYS]
> - Hopfield (1982) stored memories as valleys of an energy. A damaged pattern can roll down to the whole one, if it starts close enough.
> - Each flip lowers the energy, so the network always comes to rest. It may rest in a false memory.
> - Near 0.15 N random patterns in N neurons, the errors become severe.
> - Amari described a learning network of this kind in 1972, ten years earlier.
> - The Boltzmann machine (1985) added hidden neurons and chance. It learns until its dreams look like the data, and it is slow.

## Check yourself

<details><summary>Why does a Hopfield network always come to rest?</summary>

Each flip by the rule lowers the energy, and there is a limited number of states. So it cannot go down for ever.
</details>

<details><summary>How many random patterns can you store in 1,000 neurons, by Hopfield's estimate?</summary>

About 0.15 × 1,000 = 150, before the errors become severe.
</details>

<details><summary>Two neurons are on together 50% of the time with data and 80% of the time in dreams. What happens to their link, with a step size of 0.1?</summary>

The change is 0.1 × (0.5 − 0.8) = −0.03. The link becomes weaker, so the network dreams of this pair less often.
</details>

<details><summary>What moves when a Hopfield network recalls a memory: the neurons or the connections?</summary>

The neurons. The connections were set when the patterns were stored, and they stay fixed during recall.
</details>

A network can now store and dream. But can it learn a task, such as the XOR table that stopped the perceptron? [Neural Networks Learn Again](history-neural-networks-learn-again.md).


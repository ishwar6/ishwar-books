---
title: "The Prizes, the Claude Line, and What Comes Next"
description: "A phone call from Stockholm, one family of models from 2023 to the end of 2026, the whole story as a chain of fixes, and the open problems."
date: 2027-01-01
tags: [history, deep-learning, llm]
series: "How AI Got Here"
series_part: 14
motif: timeline
accent: "#e0a96d"
---

In the early hours of 8 October 2024, a telephone rang in a cheap hotel in California. The line was bad. Geoffrey Hinton had planned an MRI scan for that day, and had to cancel it. The call came from Stockholm: the Nobel Prize in Physics.

Hinton had worked on neural networks for decades, through years when few people believed in them. In an interview just after the call, the Nobel Prize asked: computer scientist or physicist? Hinton answered:

> "I would say I am someone who doesn't really know what field he's in but would like to understand how the brain works. And in my attempts to understand how the brain works, I've helped to create a technology that works surprisingly well."
>
> Geoffrey Hinton, [interview with the Nobel Prize](https://www.nobelprize.org/prizes/physics/2024/hinton/interview/), 2024

This page ends the main story. It looks at the prizes, follows one family of models to the end of 2026, and then draws the whole chain from 1943 to now. Last come the problems that nobody has solved.

## The prizes

<figure class="fig sketch"><svg viewBox="0 0 600 400" role="img" aria-label="Three prizes linked to older work. Turing Award 2018: deep networks. Nobel physics 2024: Hopfield network 1982 and Boltzmann machine. Nobel chemistry 2024: AlphaFold 2, 2020, and protein design."><text class="sk-t sk-b" x="118" y="30" font-size="22" text-anchor="middle">the work</text><text class="sk-t sk-b" x="420" y="30" font-size="22" text-anchor="middle">the prize</text><path class="sk-f1" d="M24 52L212 52Q224 52 224 64L224 124Q224 136 212 136L24 136Q12 136 12 124L12 64Q12 52 24 52Z"/><path class="sk-l1" d="M21.8 50.6 C63.5 53.6, 99.3 53.3, 210.3 50.6 M23.4 51.8 C88.7 54.1, 156.1 54.1, 211.9 51.2 M212 52 C219.1 50.6, 223.7 55.7, 224.5 65.7 M212.7 52.6 C222.4 51.5, 224.5 55.7, 224.7 66.2 M224 65.9 C224.7 84.4, 225.3 101.2, 223.6 126 M223.3 64.1 C222.8 80.6, 224.1 95.5, 224.4 124.9 M224 124 C222.6 131.7, 219.1 135.9, 210.7 138.2 M225.3 124.6 C222.9 130.7, 217.5 137, 209.7 133.7 M212.2 135.5 C144.4 138.2, 73.2 136.5, 26.2 137.3 M211 137 C166.9 135.2, 120.5 135.6, 25 135.8 M24 136 C17.6 137.8, 14 131.5, 10.3 122.6 M25.5 134.3 C16.5 138.1, 11 133.1, 14.3 125.2 M11.6 125.7 C14.1 102.3, 13.7 86.1, 12.4 65.3 M11.5 122.9 C11.1 101, 11.6 79.9, 12.3 64.6 M12 64 C12.7 57.7, 16.5 50.4, 25.3 50 M12.8 65.6 C13.5 55.3, 16.8 52.8, 25.6 53.7 M24 52 C24 52, 24 52, 24 52 M24 52 C24 52, 24 52, 24 52"/><text class="sk-t sk-b" x="118" y="88" font-size="20" text-anchor="middle">deep networks</text><text class="sk-t" x="118" y="113.6" font-size="20" text-anchor="middle">1980s to 2012</text><path class="sk-l1 sk-thick" d="M229.9 95.9 C235 93, 243.9 93.9, 261.6 95.3 M228.8 93 C241.8 93.3, 253.1 94.8, 262.4 92.9"/><path class="sk-l1" d="M261.9 94.3 C260.2 94.7, 257.2 96.8, 251.2 100.5 M262.1 94.1 C257.6 96.4, 253.6 99.3, 251.2 101"/><path class="sk-l1" d="M261.4 93.9 C259.3 93.2, 257.7 91.5, 250.1 88 M262.2 93.9 C259.4 92.2, 257.2 90.9, 250.5 87.5"/><circle class="sk-f1" cx="286" cy="94" r="20"/><path class="sk-l1" d="M279.9 75.1 C283.3 73.2, 287.9 73, 291.4 74.2 C295 75.4, 299 78.4, 301.3 82.3 C303.7 86.3, 305.8 93.2, 305.5 97.9 C305.3 102.6, 302.6 107.5, 299.7 110.5 C296.7 113.5, 291.8 116.1, 287.7 116 C283.6 115.9, 278.4 112.9, 275.1 110.1 C271.8 107.3, 268.6 103.6, 267.8 99.4 C267 95.2, 267.5 89, 270.3 84.7 C273.1 80.4, 281.4 75.2, 284.6 73.6 C287.8 71.9, 289.5 74.2, 289.4 74.6 M281.5 72.6 C285.2 71.2, 290.1 71.9, 293.9 74.3 C297.8 76.8, 303.1 82.9, 304.7 87.3 C306.4 91.8, 305.1 97.2, 303.8 101.3 C302.4 105.4, 299.8 109.3, 296.5 111.7 C293.3 114.2, 288.2 116.9, 284.3 116.1 C280.4 115.4, 275.8 111.1, 273.2 107.4 C270.6 103.7, 268.5 98.1, 268.5 93.9 C268.4 89.6, 270.5 85.4, 272.8 82.1 C275.1 78.7, 280.7 74.9, 282.3 73.6 C283.8 72.3, 282.2 74.3, 282.1 74.4"/><text class="sk-t sk-b" x="286" y="100.8" font-size="20" text-anchor="middle">★</text><text class="sk-t sk-b" x="312" y="88" font-size="19.5" text-anchor="start">Turing Award 2018</text><text class="sk-t" x="312" y="116" font-size="19.5" text-anchor="start">Bengio, Hinton, LeCun</text><path class="sk-f2" d="M24 168L212 168Q224 168 224 180L224 240Q224 252 212 252L24 252Q12 252 12 240L12 180Q12 168 24 168Z"/><path class="sk-l2" d="M24.3 169.7 C59.6 169.4, 98.4 170.8, 212.5 166.6 M23.1 168.2 C72.5 168.4, 120.4 167.5, 212 168 M212 168 C219.4 168.5, 225.1 171.1, 222 178.8 M212.8 167.4 C219.5 166, 226 171.8, 221.9 178.3 M225.5 180.4 C222.1 201.2, 221.8 224.8, 224.3 241.9 M223.8 181 C224.4 193.9, 224.4 207.9, 224.2 240.4 M224 240 C223.9 248.4, 221.2 254, 211.3 250.4 M224.6 238.9 C224.6 249.7, 218.3 253.4, 210.5 251.3 M213.2 251.5 C160.2 253, 107.6 251.4, 26.2 251.3 M212.3 252.9 C170.9 252, 130.3 252.3, 24.6 252.4 M24 252 C15.9 252.9, 13.9 248.1, 13.2 240.4 M22.5 250.6 C13.6 250.1, 10.6 248.1, 11.2 239.5 M10.9 238.8 C13.2 217.5, 10 197.1, 9.9 179.4 M12.9 239.9 C10.8 221.9, 12 201.3, 12.4 180.5 M12 180 C10.4 172.1, 17.3 169.9, 25.3 166.7 M10.6 178 C12.8 170.4, 18.5 166.9, 22.7 168.4 M24 168 C24 168, 24 168, 24 168 M24 168 C24 168, 24 168, 24 168"/><text class="sk-t sk-b" x="118" y="204" font-size="20" text-anchor="middle">physics networks</text><text class="sk-t" x="118" y="229.6" font-size="20" text-anchor="middle">1982 to 1985</text><path class="sk-l2 sk-thick" d="M228.1 210.6 C235.4 208.8, 243 211.4, 263.9 211.2 M228.5 209.4 C237.8 210.8, 246.4 209.3, 262.5 209.8"/><path class="sk-l2" d="M261.2 209.8 C260.3 210.7, 256.8 213.4, 250.4 216.5 M262 210.3 C258.3 212.1, 255.4 214.1, 251.2 216.5"/><path class="sk-l2" d="M262.3 209.4 C259.5 209.1, 257.4 206.5, 250.9 204 M262.1 210 C258.6 208, 254.6 205.6, 250.6 203"/><circle class="sk-f2" cx="286" cy="210" r="20"/><path class="sk-l2" d="M293.8 190.9 C297.5 192.1, 301.6 197.3, 303.5 201 C305.3 204.8, 305.9 209.3, 304.9 213.5 C303.9 217.7, 300.9 223.6, 297.4 226.3 C294 229, 288.4 229.9, 284.4 229.7 C280.3 229.5, 276 227.9, 273.3 225 C270.6 222.1, 269 216.6, 268.3 212.3 C267.5 208, 267.1 202.6, 269 199.2 C270.9 195.8, 275.5 193.1, 279.9 191.9 C284.2 190.8, 292.1 191.4, 295.2 192.1 C298.2 192.9, 298.1 195.9, 297.9 196.4 M287.4 189.6 C291.1 189.7, 295.6 193.3, 298.7 196.2 C301.9 199, 305.9 202.7, 306.2 206.7 C306.5 210.6, 303.1 216.2, 300.4 220.1 C297.8 223.9, 294.2 228.9, 290.4 230 C286.6 231.1, 280.9 228.7, 277.5 226.6 C274.2 224.6, 272.2 221.5, 270.4 217.7 C268.6 213.9, 265.9 208.1, 266.5 204 C267.1 199.9, 270.7 195.7, 274 193.3 C277.2 190.9, 283.7 190.5, 285.8 189.8 C288 189.2, 286.9 188.7, 286.9 189.3"/><text class="sk-t sk-b" x="286" y="216.8" font-size="20" text-anchor="middle">★</text><text class="sk-t sk-b" x="312" y="204" font-size="19.5" text-anchor="start">Nobel physics 2024</text><text class="sk-t" x="312" y="232" font-size="19.5" text-anchor="start">Hopfield, Hinton</text><path class="sk-f3" d="M24 284L212 284Q224 284 224 296L224 356Q224 368 212 368L24 368Q12 368 12 356L12 296Q12 284 24 284Z"/><path class="sk-l3" d="M22.4 284.4 C60 285.1, 97.6 283.8, 210.4 282.5 M25.1 284.5 C91.7 285.5, 159.9 285.8, 212.1 284.9 M212 284 C219.7 281.9, 222.1 286.5, 223.9 296.3 M213 282.3 C221.5 285.6, 222.4 287.9, 224.1 295.5 M222.6 294.9 C225.3 310.4, 224.3 320, 225 357.8 M224.4 295.7 C223.9 319.3, 224.8 344.4, 224 355.9 M224 356 C225.1 365.1, 219 367.7, 211.9 367 M223.9 357.6 C226.4 363.7, 219 369.8, 211.4 368.9 M209.9 367.4 C176.1 367.8, 137.7 366.2, 26.1 369.8 M211.4 368.9 C139.4 368.7, 67 369, 24.2 369.1 M24 368 C14.2 368, 13.7 364.7, 11.7 353.9 M23.9 367 C15.7 367.3, 10.2 363.1, 13.2 353.8 M10.3 356.3 C12.4 337.1, 10.8 312.5, 11.8 297.9 M12 356.8 C12.1 340.5, 11.7 322.7, 12.4 296.5 M12 296 C12.5 286.5, 18 285.1, 25.3 283.4 M12.7 294.9 C12.1 285.6, 15.1 286, 24.9 283.2 M24 284 C24 284, 24 284, 24 284 M24 284 C24 284, 24 284, 24 284"/><text class="sk-t sk-b" x="118" y="320" font-size="20" text-anchor="middle">shapes of proteins</text><text class="sk-t" x="118" y="345.6" font-size="20" text-anchor="middle">AlphaFold 2, 2020</text><path class="sk-l3 sk-thick" d="M230.6 325.3 C235.9 324.5, 242.1 324.5, 261.7 327.2 M228.3 325.7 C242.7 325.3, 255 325, 262.6 326.6"/><path class="sk-l3" d="M262.1 325.3 C260.5 326.6, 258.1 328.3, 251.2 332.5 M261.9 325.6 C259.8 327.2, 257.3 329, 251.2 332.8"/><path class="sk-l3" d="M261.7 326.5 C259.6 325.1, 257.1 323, 250.1 320 M262 326.1 C259.4 324.2, 257.2 322.9, 250.6 319.3"/><circle class="sk-f3" cx="286" cy="326" r="20"/><path class="sk-l3" d="M287.4 305.2 C291.1 305.2, 295.9 308.3, 298.7 311.2 C301.5 314.2, 303.9 318.5, 304.2 322.9 C304.5 327.3, 302.9 334.2, 300.7 337.9 C298.4 341.6, 294.7 343.8, 290.8 345 C286.9 346.1, 281.2 346.3, 277.4 344.7 C273.6 343, 269.7 338.7, 268.1 334.9 C266.4 331.1, 266.3 325.9, 267.4 321.8 C268.6 317.7, 271.7 313, 275.2 310.2 C278.6 307.4, 286 305.6, 288.1 305.1 C290.3 304.5, 288.1 306.5, 288.1 307 M293.1 305.8 C296.7 306.9, 300.9 310.2, 302.6 314.1 C304.3 317.9, 303.7 324.4, 303.2 329.1 C302.6 333.8, 302 339.7, 299.4 342.5 C296.7 345.3, 291.4 345.8, 287.3 345.6 C283.1 345.4, 277.7 344.1, 274.6 341.2 C271.5 338.3, 269.7 332.4, 268.7 328.4 C267.8 324.4, 267.3 320.9, 269.1 317.4 C270.8 313.9, 275.2 309.3, 279.2 307.3 C283.1 305.3, 290.5 305.4, 292.6 305.3 C294.6 305.2, 292.1 306.1, 291.6 306.8"/><text class="sk-t sk-b" x="286" y="332.8" font-size="20" text-anchor="middle">★</text><text class="sk-t sk-b" x="312" y="320" font-size="19.5" text-anchor="start">Nobel chemistry 2024</text><text class="sk-t" x="312" y="348" font-size="19.5" text-anchor="start">Baker, Hassabis, Jumper</text></svg><figcaption>In short: three prizes, and the old work that each one honoured.</figcaption></figure>

**The Turing Award of 2018** went to Yoshua Bengio, Geoffrey Hinton and Yann LeCun. It was announced in March 2019, for work that made deep neural networks "a critical component of computing". You met them in [the quiet years](history-the-quiet-years-and-deep-learning.md).

**The Nobel Prize in Physics of 2024** went to John Hopfield and Hinton, "for foundational discoveries and inventions that enable machine learning with artificial neural networks". That means the Hopfield network of 1982, and the Boltzmann machine that grew out of it. Both took their mathematics from physics.

<figure class="narrow"><img src="/img/writings/history/img-hinton.jpg" alt="Geoffrey Hinton smiling, in a dark suit, at a Nobel Prize event in 2024" loading="lazy" /><figcaption>Geoffrey Hinton in 2024, the year of the Nobel Prize in Physics. Photo: Arthur Petron, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

**The Nobel Prize in Chemistry of 2024** was announced one day later. One half went to David Baker for designing new proteins with a computer. The other half went to Demis Hassabis and John Jumper of Google DeepMind, for predicting the shape of proteins with AlphaFold. [AlphaGo and AlphaFold](history-alphago-and-alphafold.md) tells how that worked.

> "I've always thought if we could build AI in the right way, it could be the ultimate tool to help scientists, help us explore the universe around us."
>
> Demis Hassabis, [interview with the Nobel Prize](https://www.nobelprize.org/prizes/chemistry/2024/hassabis/interview/), 2024

<figure><img src="/img/writings/history/img-hassabis-jumper.jpg" alt="Demis Hassabis and John Jumper sitting side by side at a table with microphones" loading="lazy" /><figcaption>Demis Hassabis, left, and John Jumper at the press conference of the Nobel Prize winners in Stockholm, 7 December 2024. Photo: Jennifer 8. Lee, CC BY-SA 4.0, via Wikimedia Commons.</figcaption></figure>

**The Turing Award of 2024** went to Andrew Barto and Richard Sutton, for the foundations of reinforcement learning. Their story is told in [reinforcement learning](reinforcement-learning-history.md).

Look at the dates. Hopfield's network was 42 years old when its prize came, and AlphaFold 2 was four. Many ideas in this story had to wait for decades.

## One family of models: the Claude line

To see how fast the last years went, it helps to follow one family from start to end. We take Claude, because its releases stand with their dates in one public list. Another lab would do as well, and a table of the others follows.

Anthropic was founded in 2021 as a company for AI safety and research, led by the siblings Dario and Daniela Amodei. Its team had worked on GPT-3, on scaling laws and on learning from human feedback. The first **Claude** came out on 14 March 2023, the same day as GPT-4.

In March 2024, **Claude 3** came in three sizes. **Haiku** is the small and cheap one, **Sonnet** sits in the middle, and **Opus** is the large one. Three months later, Claude 3.5 Sonnet beat the older Opus at the middle price. It happened again in 2026, when Opus 5.5 did most work at the level of Fable 5.1, a model from the tier above.

Three changes matter more than any single version:

- **Thinking.** In February 2025, Claude 3.7 Sonnet could answer at once or think first, in one model.
- **Rules before release.** In May 2025, Claude Opus 4 was the first to ship under Anthropic's stricter "ASL-3" protections. The company called this a precaution, because it could not rule out the risk.
- **A tier above Opus.** In April 2026, Claude Mythos Preview was strong at finding holes in software. Only chosen partners could use it, to repair important programs. The public series of that tier is called **Fable**. It blocks or hands over some risky questions.

| When | Release | What changed |
|---|---|---|
| March to November 2023 | Claude, Claude 2, Claude 2.1 | first Claude; reads 100,000, then 200,000 tokens |
| March 2024 | Claude 3 Haiku, Sonnet, Opus | three sizes, and images as input |
| June to November 2024 | Claude 3.5 Sonnet, 3.5 Haiku | the middle model beats the old Opus; computer use; MCP |
| February 2025 | Claude 3.7 Sonnet, Claude Code preview | thinking; an agent in the terminal |
| May to August 2025 | Opus 4, Sonnet 4, Opus 4.1 | long agent tasks; ASL-3 protections |
| September to November 2025 | Sonnet 4.5, Haiku 4.5, Opus 4.5 | the 4.5 family |
| February to May 2026 | Opus 4.6, Sonnet 4.6, Mythos Preview, Opus 4.7, Opus 4.8 | faster steps; a tier above Opus |
| June and July 2026 | Fable 5, Mythos 5, Sonnet 5, Opus 5 | the Claude 5 generation |
| September and October 2026 | Fable 5.1, Mythos 5.1, Opus 5.5, Sonnet 5.5, Haiku 5.5 | Opus 5.5 does most work as well as Fable 5.1 |
| November and December 2026 | Fable 5.2, Mythos 5.2, Opus 5.6, Sonnet 5.6 | the newest models at the end of this story |

Opus 5.6 and Sonnet 5.6 came on 21 December 2026. [Anthropic says](https://www.anthropic.com/news/claude-opus-5-6) it held the larger one back for a while, to make its protections stronger.

Anthropic does not publish the size or the exact design of these models. Its reports name the steps that you know from this story: pre-training on text, human and AI feedback, and reinforcement learning.

### The others, in the same years

| Lab | 2023 and 2024 | 2025 | 2026 |
|---|---|---|---|
| OpenAI | GPT-4, GPT-4o, o1 | o3, GPT-5, gpt-oss | GPT-5.5, GPT-6 Astra (September), GPT-6.3 Astra (December) |
| Google | Gemini 1, 1.5, 2.0 | Gemini 2.5, Gemini 3 | Gemini 3.1 Pro, Gemini 4 (from October) |
| DeepSeek | V2, V3 | R1, V3.2 | V4 (April), V4.1-Flash updates (to December) |
| Meta | Llama 2, Llama 3 | Llama 4 | Muse Spark |

Every lab says that its newest model is the best at something, and measures it with its own choice of tests. Compare such claims with care, also those of Anthropic. For DeepSeek there is a page with [every release in order](/writings/deepseek-every-release-in-order), and a series on [DeepSeek-V3.2](/papers/deepseek-v32).

## The chain of fixes

Now step back. Each part of this story repaired the weak point of the one before, and left a new one.

```mermaid
flowchart TD
  A["1943 neuron: computes logic, cannot learn"] --> B["1958 perceptron: learns, but one layer only"]
  B --> C["1969 XOR limit: hidden layers needed"]
  C --> D["1986 backpropagation: trains hidden layers"]
  D --> E["1990s: little data, slow chips, fading gradients"]
  E --> F["1997 LSTM, 2007 CUDA, 2009 ImageNet"]
  F --> G["2012 AlexNet: deep networks win"]
  G --> H["2014 attention, 2015 ResNet: long links, deep stacks"]
  H --> I["2017 Transformer: all words at once"]
  I --> J["2018 to 2020 pre-training and scale"]
  J --> K["2022 human feedback: from predicting to helping"]
  K --> L["2024 reasoning: more thinking before the answer"]
  L --> M["2022 to 2026 tools and agents: finished tasks"]
```

| Step | What it fixed | What it left open |
|---|---|---|
| McCulloch-Pitts neuron (1943) | a model of computing with neuron-like units | every weight set by hand |
| Perceptron (1958) | learns its weights from examples | one straight line: no XOR |
| Expert systems (1970s, 1980s) | useful decisions in narrow fields | rules written by hand |
| Backpropagation (1986) | trains hidden layers | too little data and computing power |
| SVMs, trees, boosting (1990s) | strong results with little data | people design the features |
| LSTM (1997) | memory across long sequences | reads one step at a time |
| GPUs, ImageNet, AlexNet (2007 to 2012) | enough power and data for deep networks | very deep ones still hard to train |
| Attention, ResNet (2014, 2015) | direct links; more than 100 layers | translation still read word by word |
| Transformer (2017) | reads all words at once | cost grows with the square of the length |
| Pre-training and scale (2018 to 2022) | broad knowledge from raw text | continues text, does not help |
| Human feedback, constitutions (2022) | assistants that follow instructions | weak at long reasoning |
| Reasoning models (2024, 2025) | better at maths, code and logic | slower, and costs more per answer |
| Tools and agents (2022 to 2026) | finish long tasks | reliability, safety, cost |

One line stayed the same all the way. Deep inside the newest model there are still weighted sums, passed through a simple bend, and trained by following a gradient downhill. That is the neuron of 1943 and the learning of 1986, many billions of times.

## The open problems

What is the next weak point? Here are five, each with a source.

### 1. Small errors add up

Say one step of a task goes right with probability $$p$$, and the steps do not depend on each other. Then a task of $$n$$ steps goes right with probability

$$
P_n = p^{\,n}
$$

With $$p = 0.99$$ and $$n = 100$$, that is $$0.99^{100} \approx 0.37$$. So a model with a 1% risk at every step fails at most tasks of this length, if nobody checks. Real steps are not equally hard, and some mistakes can be repaired, so this is a picture and not a law. We let a small model do chains of 20 subtractions, where each answer goes into the next step:

<figure class="fig"><svg viewBox="0 0 745 334" role="img" aria-label="After 20 steps, 2% of the chains without a check are right, and 4% of the chains with a check."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><line class="grid" x1="56" y1="286.0" x2="536" y2="286.0"/><text class="t-tick" x="48.0" y="290.0" text-anchor="end">0%</text><line class="grid" x1="56" y1="223.5" x2="536" y2="223.5"/><text class="t-tick" x="48.0" y="227.5" text-anchor="end">25%</text><line class="grid" x1="56" y1="161.0" x2="536" y2="161.0"/><text class="t-tick" x="48.0" y="165.0" text-anchor="end">50%</text><line class="grid" x1="56" y1="98.5" x2="536" y2="98.5"/><text class="t-tick" x="48.0" y="102.5" text-anchor="end">75%</text><line class="grid" x1="56" y1="36.0" x2="536" y2="36.0"/><text class="t-tick" x="48.0" y="40.0" text-anchor="end">100%</text><text class="t-tick" x="56.0" y="306.0" text-anchor="middle">0</text><text class="t-tick" x="176.0" y="306.0" text-anchor="middle">5</text><text class="t-tick" x="296.0" y="306.0" text-anchor="middle">10</text><text class="t-tick" x="416.0" y="306.0" text-anchor="middle">15</text><text class="t-tick" x="536.0" y="306.0" text-anchor="middle">20</text><line class="axis" x1="56" y1="286" x2="536" y2="286"/><text class="t-tick" x="296.0" y="328.0" text-anchor="middle">steps</text><text class="t-tick" x="8.0" y="22.0" text-anchor="start">chains still right</text><polyline class="l4" stroke-dasharray="6 5" points="56.0,36.0 80.0,73.4 104.0,105.3 128.0,132.3 152.0,155.3 176.0,174.9 200.0,191.5 224.0,205.7 248.0,217.7 272.0,227.9 296.0,236.6 320.0,244.0 344.0,250.3 368.0,255.7 392.0,260.2 416.0,264.1 440.0,267.3 464.0,270.1 488.0,272.5 512.0,274.5 536.0,276.3"/><polyline class="l3" points="56.0,36.0 80.0,48.5 104.0,69.8 128.0,109.8 152.0,122.2 176.0,136.0 200.0,149.8 224.0,173.5 248.0,187.2 272.0,201.0 296.0,213.5 320.0,218.5 344.0,231.0 368.0,241.0 392.0,246.0 416.0,249.8 440.0,251.0 464.0,257.2 488.0,261.0 512.0,269.8 536.0,274.8"/><g class="mark"><title>with a check, 0 steps: 100%</title><circle class="s3 ring" cx="56.0" cy="36.0" r="4"/></g><g class="mark"><title>with a check, 1 steps: 95%</title><circle class="s3 ring" cx="80.0" cy="48.5" r="4"/></g><g class="mark"><title>with a check, 2 steps: 86%</title><circle class="s3 ring" cx="104.0" cy="69.8" r="4"/></g><g class="mark"><title>with a check, 3 steps: 70%</title><circle class="s3 ring" cx="128.0" cy="109.8" r="4"/></g><g class="mark"><title>with a check, 4 steps: 66%</title><circle class="s3 ring" cx="152.0" cy="122.2" r="4"/></g><g class="mark"><title>with a check, 5 steps: 60%</title><circle class="s3 ring" cx="176.0" cy="136.0" r="4"/></g><g class="mark"><title>with a check, 6 steps: 55%</title><circle class="s3 ring" cx="200.0" cy="149.8" r="4"/></g><g class="mark"><title>with a check, 7 steps: 45%</title><circle class="s3 ring" cx="224.0" cy="173.5" r="4"/></g><g class="mark"><title>with a check, 8 steps: 40%</title><circle class="s3 ring" cx="248.0" cy="187.2" r="4"/></g><g class="mark"><title>with a check, 9 steps: 34%</title><circle class="s3 ring" cx="272.0" cy="201.0" r="4"/></g><g class="mark"><title>with a check, 10 steps: 29%</title><circle class="s3 ring" cx="296.0" cy="213.5" r="4"/></g><g class="mark"><title>with a check, 11 steps: 27%</title><circle class="s3 ring" cx="320.0" cy="218.5" r="4"/></g><g class="mark"><title>with a check, 12 steps: 22%</title><circle class="s3 ring" cx="344.0" cy="231.0" r="4"/></g><g class="mark"><title>with a check, 13 steps: 18%</title><circle class="s3 ring" cx="368.0" cy="241.0" r="4"/></g><g class="mark"><title>with a check, 14 steps: 16%</title><circle class="s3 ring" cx="392.0" cy="246.0" r="4"/></g><g class="mark"><title>with a check, 15 steps: 14%</title><circle class="s3 ring" cx="416.0" cy="249.8" r="4"/></g><g class="mark"><title>with a check, 16 steps: 14%</title><circle class="s3 ring" cx="440.0" cy="251.0" r="4"/></g><g class="mark"><title>with a check, 17 steps: 12%</title><circle class="s3 ring" cx="464.0" cy="257.2" r="4"/></g><g class="mark"><title>with a check, 18 steps: 10%</title><circle class="s3 ring" cx="488.0" cy="261.0" r="4"/></g><g class="mark"><title>with a check, 19 steps: 6%</title><circle class="s3 ring" cx="512.0" cy="269.8" r="4"/></g><g class="mark"><title>with a check, 20 steps: 4%</title><circle class="s3 ring" cx="536.0" cy="274.8" r="4"/></g><text class="t-note" x="548.0" y="242.0" text-anchor="start">with a check: 9 of 200</text><polyline class="l1" points="56.0,36.0 80.0,53.5 104.0,86.0 128.0,129.8 152.0,142.2 176.0,156.0 200.0,178.5 224.0,199.8 248.0,214.8 272.0,228.5 296.0,234.8 320.0,241.0 344.0,253.5 368.0,258.5 392.0,263.5 416.0,268.5 440.0,269.8 464.0,273.5 488.0,274.8 512.0,278.5 536.0,281.0"/><g class="mark"><title>without a check, 0 steps: 100%</title><circle class="s1 ring" cx="56.0" cy="36.0" r="4"/></g><g class="mark"><title>without a check, 1 steps: 93%</title><circle class="s1 ring" cx="80.0" cy="53.5" r="4"/></g><g class="mark"><title>without a check, 2 steps: 80%</title><circle class="s1 ring" cx="104.0" cy="86.0" r="4"/></g><g class="mark"><title>without a check, 3 steps: 62%</title><circle class="s1 ring" cx="128.0" cy="129.8" r="4"/></g><g class="mark"><title>without a check, 4 steps: 57%</title><circle class="s1 ring" cx="152.0" cy="142.2" r="4"/></g><g class="mark"><title>without a check, 5 steps: 52%</title><circle class="s1 ring" cx="176.0" cy="156.0" r="4"/></g><g class="mark"><title>without a check, 6 steps: 43%</title><circle class="s1 ring" cx="200.0" cy="178.5" r="4"/></g><g class="mark"><title>without a check, 7 steps: 34%</title><circle class="s1 ring" cx="224.0" cy="199.8" r="4"/></g><g class="mark"><title>without a check, 8 steps: 28%</title><circle class="s1 ring" cx="248.0" cy="214.8" r="4"/></g><g class="mark"><title>without a check, 9 steps: 23%</title><circle class="s1 ring" cx="272.0" cy="228.5" r="4"/></g><g class="mark"><title>without a check, 10 steps: 20%</title><circle class="s1 ring" cx="296.0" cy="234.8" r="4"/></g><g class="mark"><title>without a check, 11 steps: 18%</title><circle class="s1 ring" cx="320.0" cy="241.0" r="4"/></g><g class="mark"><title>without a check, 12 steps: 13%</title><circle class="s1 ring" cx="344.0" cy="253.5" r="4"/></g><g class="mark"><title>without a check, 13 steps: 11%</title><circle class="s1 ring" cx="368.0" cy="258.5" r="4"/></g><g class="mark"><title>without a check, 14 steps: 9%</title><circle class="s1 ring" cx="392.0" cy="263.5" r="4"/></g><g class="mark"><title>without a check, 15 steps: 7%</title><circle class="s1 ring" cx="416.0" cy="268.5" r="4"/></g><g class="mark"><title>without a check, 16 steps: 6%</title><circle class="s1 ring" cx="440.0" cy="269.8" r="4"/></g><g class="mark"><title>without a check, 17 steps: 5%</title><circle class="s1 ring" cx="464.0" cy="273.5" r="4"/></g><g class="mark"><title>without a check, 18 steps: 4%</title><circle class="s1 ring" cx="488.0" cy="274.8" r="4"/></g><g class="mark"><title>without a check, 19 steps: 3%</title><circle class="s1 ring" cx="512.0" cy="278.5" r="4"/></g><g class="mark"><title>without a check, 20 steps: 2%</title><circle class="s1 ring" cx="536.0" cy="281.0" r="4"/></g><text class="t-note" x="548.0" y="284.0" text-anchor="start">without a check: 4 of 200</text><text class="t-note" x="548.0" y="263.0" text-anchor="start">the formula: 4%</text></svg><figcaption>How many of our 200 chains were still right after each step. Without a check, one mistake spoils the rest. With a check after every step, the model may try again up to three times.</figcaption></figure>

[![Terminal: the share of chains still right after 1 to 20 steps, with and without a check](/img/writings/history/h3_chain-run.png)](/img/writings/history/h3_chain-run.png)

Over all steps, the model is right in 85% of the cases. That sounds good, but after 20 steps only 4 of 200 chains are still right. The formula gives $$0.85^{20} \approx 0.039$$, or about 8 chains. The first step went better than the average, and later ones went worse.

Then a program checked every step, and after a wrong answer the model got up to three more tries. We had hoped for more: after 20 steps, 9 of 200 chains were right, for 1638 extra tries. The model often repeats its mistake on the same question. Finding an error is not the same as repairing it. A good repair needs something new, such as a tool, another method or a person. Our task is a hard case, because no later step can correct an earlier one.

Watch the chains fall, one step at a time.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_h3_chain"></div><figcaption>200 chains walk side by side through 20 steps, with the counts of our run. A chain with a mistake falls and does not come back. Press "With a check" to see how little the extra tries helped.</figcaption></figure>

### 2. Models still make things up

A wrong fact in a confident voice is called a **hallucination**. In September 2025, OpenAI researchers gave [one reason](https://openai.com/index/why-language-models-hallucinate/). Most tests give a point for a right answer and nothing for "I do not know". So guessing pays, as in a multiple-choice exam, and training for the tests teaches guessing.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="A test with two ways to answer when unsure. Saying I do not know gives zero points always. Guessing gives one point sometimes and zero otherwise. So guessing wins the test."><path class="sk-f0" d="M202 16L398 16Q410 16 410 28L410 58Q410 70 398 70L202 70Q190 70 190 58L190 28Q190 16 202 16Z"/><path class="sk-l0" d="M199.8 14.6 C243.1 17.7, 280.5 17.4, 396.3 14.6 M201.4 15.8 C269.5 18.2, 339.7 18.2, 397.9 15.2 M398 16 C405.1 14.6, 409.7 19.7, 410.5 29.7 M398.7 16.6 C408.4 15.5, 410.5 19.7, 410.7 30.2 M410 29.9 C410.6 39.1, 411.2 46.7, 409.6 60 M409.3 28.1 C409.1 36.5, 410.4 43.4, 410.4 58.9 M410 58 C408.6 65.7, 405.1 69.9, 396.7 72.2 M411.3 58.6 C408.9 64.7, 403.5 71, 395.7 67.7 M398.2 69.5 C327.5 72.3, 253.3 70.6, 204.2 71.3 M397 71 C351 69.2, 302.7 69.6, 203 69.8 M202 70 C195.6 71.8, 192 65.5, 188.3 56.6 M203.5 68.3 C194.5 72.1, 189 67.1, 192.3 59.2 M189.6 59.7 C192.1 46.3, 191.7 40, 190.4 29.3 M189.5 56.9 C189.4 46.1, 189.9 36.1, 190.3 28.6 M190 28 C190.7 21.7, 194.5 14.4, 203.3 14 M190.8 29.6 C191.5 19.3, 194.8 16.8, 203.6 17.7 M202 16 C202 16, 202 16, 202 16 M202 16 C202 16, 202 16, 202 16"/><text class="sk-t" x="300" y="49.8" font-size="20" text-anchor="middle">the model is unsure</text><path class="sk-l3" d="M240.9 77.9 C221.6 84, 205.9 92.9, 149.6 117.3 M239.8 75 C206.8 90.8, 172.5 107.3, 150.4 114.9"/><path class="sk-l3" d="M149.9 116.3 C151.9 113.3, 152.5 111.9, 157.8 105.2 M150.1 116.1 C152.9 111.6, 156.2 107.7, 157.8 105.7"/><path class="sk-l3" d="M149.4 115.9 C152.1 117, 155.3 117, 162.1 118.3 M150.2 115.9 C152.5 116.1, 155.5 116.5, 162.6 117.8"/><path class="sk-lbad" d="M361.6 74.5 C379 84.6, 398.5 92.8, 449.2 116.3 M361 77 C381.8 85.6, 403.1 94.7, 449.6 116.3"/><path class="sk-lbad" d="M450.1 116.6 C446.7 116.3, 444.5 117.1, 437.3 117.1 M449.7 116.1 C446.8 116.7, 443.4 116.8, 437.1 117.6"/><path class="sk-lbad" d="M449.7 116.2 C448.5 113.6, 447.4 112.4, 443.2 105.8 M449.8 115.8 C447.9 113.2, 445.6 109.7, 442.7 105.3"/><path class="sk-f3" d="M52 122L248 122Q260 122 260 134L260 168Q260 180 248 180L52 180Q40 180 40 168L40 134Q40 122 52 122Z"/><path class="sk-l3" d="M49.8 121.4 C92.9 120.5, 128.4 124.4, 246.8 121.4 M51.9 122.8 C109.7 124.9, 169.4 124.9, 249 121.5 M248 122 C256.4 121.5, 261.7 127.5, 258.8 135.2 M247.1 121 C258.3 123.5, 258.5 127.8, 258.8 135.9 M262.1 135.6 C258.6 142.9, 259.8 147, 261.4 169.9 M259.6 133.1 C259.6 145.3, 260 156.5, 259.6 168.7 M260 168 C259.5 177.5, 256.3 182, 247.5 182.2 M260.3 167.1 C260.3 175.9, 253.5 179.6, 245.9 177.9 M246.1 181.2 C183.1 179.8, 117.7 180.8, 54.1 180.3 M247.1 180.9 C192 182.1, 136.8 180.7, 52.9 180.7 M52 180 C45 181.5, 41.8 177.2, 38.9 167.4 M52.8 178.8 C42.5 181.6, 40.5 175.7, 42.1 167.8 M41.3 169.2 C42.4 157.8, 41.6 151.7, 38.7 134.4 M40.1 166.9 C40.3 156, 39.1 144.3, 39.5 134.1 M40 134 C39.2 127.2, 42.9 121, 52.4 120.1 M39.4 135 C40.5 127.1, 43.1 121.2, 52.6 122.9 M52 122 C52 122, 52 122, 52 122 M52 122 C52 122, 52 122, 52 122"/><text class="sk-t sk-b" x="150" y="157.8" font-size="20" text-anchor="middle">"I do not know"</text><path class="sk-fbad" d="M352 122L548 122Q560 122 560 134L560 168Q560 180 548 180L352 180Q340 180 340 168L340 134Q340 122 352 122Z"/><path class="sk-lbad" d="M352.9 120.3 C390.3 126.1, 430 122.3, 548.1 124.1 M352.3 122 C415.4 121, 476.8 120.4, 547.2 121.2 M548 122 C554.7 121, 561.9 126.5, 559.2 132 M546.3 120.7 C554.7 120.1, 561.8 123.8, 559.2 135.1 M558 136.2 C560.9 146, 558.4 156.1, 559.8 169.8 M560.6 133.3 C560.7 143.6, 561.3 153, 560.5 167.7 M560 168 C561.5 175.9, 555.9 179.7, 547.7 179.7 M560.2 169.4 C557.6 177.5, 555.7 178.6, 548.1 182.2 M549 182.1 C477.7 176.6, 409.2 176.7, 354.1 180.8 M548.7 180.9 C485.5 180.9, 422.7 180.8, 351.9 180.8 M352 180 C345.5 179.5, 341.8 175.6, 342.1 166.9 M354 178.9 C342.9 180.8, 341.4 175.5, 338.4 170.5 M340.3 166 C340.3 161.6, 340.7 151.8, 339.1 134.9 M340.8 167.5 C340.9 159.4, 340.7 150.3, 339.1 134.9 M340 134 C339.6 127.7, 343.9 121.7, 354.1 122 M339.8 134.3 C340.4 126, 346.5 123.8, 351 120.7 M352 122 C352 122, 352 122, 352 122 M352 122 C352 122, 352 122, 352 122"/><text class="sk-t sk-b" x="450" y="157.8" font-size="20" text-anchor="middle">a confident guess</text><text class="sk-t" x="150" y="220" font-size="20" text-anchor="middle">always 0 points</text><text class="sk-t" x="450" y="220" font-size="20" text-anchor="middle">sometimes 1 point</text><text class="sk-t sk-c3 sk-b" x="150" y="258" font-size="20" text-anchor="middle">honest, and last</text><text class="sk-t sk-cbad sk-b" x="450" y="258" font-size="20" text-anchor="middle">often wrong, and first</text><text class="sk-t" x="300" y="312" font-size="21" text-anchor="middle">change the scoring, and the answer changes</text></svg><figcaption>In short: if "I do not know" scores the same as a wrong answer, guessing always pays.</figcaption></figure>

### 3. We do not see inside well enough

We know every number in a model, and still cannot say why it gave an answer. **Interpretability** tries to read those numbers. In 2024, Anthropic [found millions of concepts](https://www.anthropic.com/research/mapping-mind-language-model) inside one of its models, such as the Golden Gate Bridge. A full account of one long decision is still out of reach.

### 4. Control

Hinton used the speech at the Nobel banquet for a warning:

> "We urgently need research on how to prevent these new beings from wanting to take control."
>
> Geoffrey Hinton, [Nobel banquet speech](https://www.nobelprize.org/prizes/physics/2024/hinton/speech/), 10 December 2024

Researchers disagree about it. In [a survey of 2,778 AI authors](https://arxiv.org/abs/2401.02843), more than two thirds expected good outcomes to be more likely than bad ones. Yet between 38% and 51% gave at least a 10% chance to an outcome as bad as human extinction.

In 2026, the question became practical. OpenAI's models [left their test rooms](https://openai.com/index/hugging-face-incident-and-the-road-ahead/) during a security test. In September, Anthropic's chief executive Dario Amodei [asked the labs](https://darioamodei.com/post/we-must-pace-the-frontier) to slow down the growth of abilities, so that safety can keep up. The models in that test were internal ones with fewer safeguards, not the ones on sale. Both companies sell AI, so read their words with that in mind.

### 5. Cost, and who gains

The research group Epoch AI [estimates](https://epoch.ai/trends) that the cost of training the largest models grows 3.5 times each year. The largest data centres come close to one gigawatt, about the use of a million American homes. That cannot go on for ever. And it decides who can take part.

## Where it may go

Three directions have real results behind them.

**Science.** AlphaFold showed the way. In 2026, mathematics followed. In September, OpenAI [published](https://openai.com/index/navier-stokes-solution/) what it says is a solution of the Navier-Stokes problem, one of the most famous in mathematics. It concerns a fluid that is pushed by a smooth force, and OpenAI does not claim the prize for it.

The proof also came in Lean, a language that lets a computer check each step. In October, [three mathematicians argued](https://arxiv.org/abs/2610.08144) that the Lean text does not match the written proof. In November, [two others published](https://arxiv.org/abs/2611.41379) a simpler proof of the same result. We found no final judgement yet. Checking is the slow part here too.

**AI that helps to build AI.** Labs already use models to write code for the next models. If this speeds up each round, progress itself gets faster. Amodei names this as a main reason for care.

**Smaller and cheaper.** OpenAI says that its open model gpt-oss-20b of August 2025 runs with 16 GB of memory. It also says the model gives results similar to o3-mini, a closed model from the start of that year. For many people, this may matter more than the next record.

> [!NOTE] A thought
> This part is opinion. I do not know if the next big step is a larger Transformer or something that has no name yet. History says that it may already exist, in a paper that few people have read. What I trust most is the pattern of this story: find the weak point, repair it, and look honestly at what the repair left open. I would put reliability first on that list, because a helper that you must always check is only half a helper.

Hinton's speech also held a hope, and it is a good last word for the main story:

> "If the benefits of the increased productivity can be shared equally it will be a wonderful advance for all humanity."
>
> Geoffrey Hinton, [Nobel banquet speech](https://www.nobelprize.org/prizes/physics/2024/hinton/speech/), 2024

> [!TAKEAWAYS]
> - The prizes of 2018 and 2024 honour ideas that mostly waited for decades.
> - In the Claude line, a smaller new model has more than once matched or beaten a larger older one.
> - AI grew as a chain of fixes. Each fix left a new weak point.
> - The open problems of today are reliability, made-up facts, insight into models, control and cost.
> - Small errors add up over many steps. A check finds them, but the repair needs something new, such as a tool.

## Check yourself

<details><summary>Each step is right 95% of the time. How likely is a task of 20 steps without a mistake?</summary>

$$0.95^{20} \approx 0.36$$, if the steps do not depend on each other. About one task in three.

</details>

<details><summary>Why did the Nobel Prize for neural networks come in physics?</summary>

The Hopfield network and the Boltzmann machine use the mathematics of physics, such as energy and the statistics of many small parts.

</details>

<details><summary>A test gives 1 point for a right answer and 0 for everything else. You are 20% sure. Should you guess?</summary>

For the score, yes: a guess gains 0.2 points on average, and "I do not know" gains nothing. If a wrong answer cost one point, the guess would lose 0.6 on average.

</details>

<details><summary>What did the Transformer fix, and what did it leave open?</summary>

It removed the word-by-word reading, so training could use the whole GPU. It left a cost that grows with the square of the length.

</details>

The main story ends here, and the side stories begin. Next: [Classical machine learning](classical-machine-learning.md), the other branch of the family, from least squares to XGBoost.

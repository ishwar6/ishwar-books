---
title: "Running a Distilled R1 on a Laptop"
description: "We run the released 1.5B model next to its base model, choose a token by hand, count a real vote, and read the paper's own summary of its results."
part: 1.2
covers: "§1.1, §1.2"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, chain-of-thought, distillation, llm]
---

[The page before this one](part-1-the-big-idea.md) read the paper's title, abstract and introduction. It ended with a claim: the reasoning of R1 moves into small models with plain fine-tuning. This page tests that on a laptop. Then it reads the authors' own list of what is new, and their summary of the results.

## Running a distilled model

The smallest student, DeepSeek-R1-Distill-Qwen-1.5B, is small enough for a laptop. Its base model is Qwen2.5-Math-1.5B (§2.4). So we can do something that is hard with the 671B models. We ask the same question to the base model and to the reasoning model, on one machine, and look at every token. The script is `r1_part1.py`; both models run on an Apple laptop GPU (`mps`) in float32. Only the sampling step of our own loop runs on the CPU.

At 4 bytes for each number, the weights of the two models take 13.3 GB of memory, so a laptop with 16 GB is tight.

```text
== 1. The two models (float32 on mps)
  deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B  params 1,777,088,000  layers 28  d_model 1536  heads 12  vocab 151,936
  Qwen/Qwen2.5-Math-1.5B                     params 1,543,714,304  layers 28  d_model 1536  heads 12  vocab 151,936
  same shapes: True; mean |difference| of one weight matrix (layer 0 up_proj): 0.00406
```

The two models have the same 28 layers, the same width and the same output size. (`vocab` in the log is that output size. The tokenizer has 151,665 entries, and the other 271 rows are padding.) Every weight matrix has the same shape. The parameter counts differ only because the base model shares one matrix between its input and output layers. The distilled model has two separate ones, with different values. Each has 151,936 × 1,536 = 233,373,696 numbers, which is exactly the difference.

The SFT moved the weights: in the one matrix that we compared, the mean change is 0.004.

The prompts differ too. The student gets its chat format and an open `<think>` tag, and the base model gets plain text. So the runs below compare each model as it is used. They do not isolate the effect of the weights.

### One decoding step, by hand

A language model writes one token at a time. At each step it gives a score, a **logit**, to every row of its output: 151,936 scores here, 271 of them for padding. A decoding rule turns the scores into one chosen token. The paper's evaluation (§3, page 12) uses "a sampling temperature of 0.6 and a top-$$p$$ value of 0.95". We use these two values in all our sampling runs. The greedy test below uses no sampling.

**Temperature** divides every logit by a number $$T$$ before the softmax:

$$
p_i = \frac{\exp(z_i / T)}{\sum_{j} \exp(z_j / T)}
$$

Read it from left to right. $$z_i$$ is the logit of token $$i$$, and $$p_i$$ is its probability. The sum in the denominator runs over all tokens, so the probabilities add up to 1. With $$T = 1$$ this is the plain softmax. The R1 paper gives only the value 0.6. The formula with $$T$$ is Equation 1 of [Hinton et al. (2015)](https://arxiv.org/abs/1503.02531).

What does $$T$$ change? Divide the probabilities of two tokens. The sum is the same in both, so it cancels:

$$
\frac{p_i}{p_j} = \frac{\exp(z_i / T)}{\exp(z_j / T)} = \exp\Big(\frac{z_i - z_j}{T}\Big)
$$

Only the gap between the two logits counts, and $$T$$ divides that gap. Take logits 2 and 1. With $$T = 1$$, the first token is $$e^{1} = 2.72$$ times as likely as the second. With $$T = 0.6$$ it is $$e^{1/0.6} = 5.29$$ times as likely.

The two ends are easy to see. When $$T$$ goes toward 0, every gap becomes huge, and the top token takes everything, as in greedy decoding. (If two tokens tie for the top, they share it. Greedy decoding must pick one.) When $$T$$ gets very large, every gap goes to 0, and all tokens become equally likely. The R1 authors avoid greedy decoding because it made long answers repeat themselves more often (§3). At $$T = 0.6$$ the model still varies, but it stays near its good guesses.

**Top-$$p$$** then sorts the tokens by probability and keeps the smallest group $$V$$ at the top whose probabilities add up to at least $$p$$. It throws away the rest and rescales the kept ones so that they add up to 1 again:

$$
\sum_{i \in V} p_i \ge p, \qquad p'_i = \begin{cases} p_i \,/ \sum_{j \in V} p_j & \text{if } i \in V \\ 0 & \text{otherwise} \end{cases}
$$

Here $$p$$ alone is the limit, 0.95, and $$p_i$$ is the probability of token $$i$$. The rule comes from [Holtzman et al. (2020)](https://arxiv.org/abs/1904.09751), who call it nucleus sampling (§3.1, Equation 2). Why not keep a fixed number of tokens? Sometimes only two words make sense, and sometimes two hundred do. The size of $$V$$ follows the model's own doubt.

Dividing by the sum keeps the ratio of any two kept tokens as it was. A long tail of thousands of unlikely tokens can still hold a few percent in total. Top-$$p$$ cuts that tail, so the model does not pick a strange token by bad luck.

Here is Method 1, our own Python. Each function does one step:

```python
def softmax(z):
    """z: (V,) logits -> (V,) probabilities that add up to 1."""
    e = torch.exp(z - z.max())           # subtract the max so exp never overflows
    return e / e.sum()


def temperature_probs(logits, temperature):
    """Divide the logits by the temperature, then softmax. T < 1 makes the top token more likely."""
    return softmax(logits / temperature)                                  # (V,)


def top_p_filter(p, top_p):
    """Keep the smallest set of top tokens whose probabilities add up to at least top_p; renormalise. p: (V,)."""
    order = torch.argsort(p, descending=True)                             # (V,) token ids, most likely first
    sorted_p = p[order]
    before = torch.cumsum(sorted_p, 0) - sorted_p                         # mass of the tokens ranked above each one
    keep_sorted = before < top_p                                          # keep a token while the set is still short of top_p
    keep = torch.zeros_like(p, dtype=torch.bool)
    keep[order[keep_sorted]] = True
    q = torch.where(keep, p, torch.zeros_like(p))
    return q / q.sum(), int(keep.sum())
```

The line with `before` is the one to read twice. For each token in the sorted list, it is the total probability of the tokens ranked above it. A token stays while that total is still below 0.95. So the token that crosses 0.95 stays too, and every token after it goes.

Method 2 is the library. The `transformers` package has the same two steps as `TemperatureLogitsWarper` and `TopPLogitsWarper`, the classes that `model.generate` uses. We run both on four toy logits, and then on the real logits of the distilled model for its first token:

```text
== 2. Temperature and top-p on four toy logits
  token   logit   p (T=1)   p (T=0.6)   after top-p 0.95   library
  "18"     2.00     0.609       0.783              0.787     0.787
  "9"      1.00     0.224       0.148              0.149     0.149
  "16"     0.50     0.136       0.064              0.065     0.065
  "2"     -1.00     0.030       0.005              0.000     0.000
  top-p keeps 3 of 4 tokens; max |ours - library| = 6.0e-08

  real logits: the first token the distilled model writes after the GSM8K prompt (vocabulary 151,936)
    'Okay'         p (T=0.6) = 0.7923
    'Alright'      p (T=0.6) = 0.2069
    'First'        p (T=0.6) = 0.0006
    'Hmm'          p (T=0.6) = 0.0001
    'To'           p (T=0.6) = 0.0000
  top-p 0.95 keeps 2 tokens of 151,936; max |ours - library| = 0.0e+00
```

Check the toy row by hand.

With $$T = 1$$, the weight of "18" is $$e^{2} = 7.39$$, and the others are 2.72, 1.65 and 0.37. The four add up to 12.12, if you round only at the end. So $$p = 7.39 / 12.12 = 0.61$$, and the script prints 0.609. With $$T = 0.6$$ the four weights are 28.03, 5.29, 2.30 and 0.19. Their sum is 35.82, and $$28.03 / 35.82 = 0.783$$.

Then top-$$p$$ adds them up, and here we keep more digits. The first two give $$0.78266 + 0.14782 = 0.93048$$, still short of 0.95. The third adds 0.06424 and brings the sum to 0.995, so the fourth token goes. The three that stay are divided by 0.995, and 0.783 becomes 0.787. Our numbers and the library's agree to $$10^{-7}$$.

The real step is more extreme. Of 151,936 output scores, only two survive top-$$p$$: "Okay" and "Alright". For this prompt, the distilled model always opens its thinking with one of these two words. Its training examples are the likely source of the habit.

<figure class="fig sketch"><svg viewBox="0 0 600 330" role="img" aria-label="One long bar made of four pieces: 0.783 for the token 18, 0.148 for 9, 0.064 for 16 and 0.005 for 2. A cut at 0.95 falls inside the third piece. That piece stays and the last one goes."><text class="sk-t sk-b" x="20" y="34" font-size="21" text-anchor="start">four tokens, end to end</text><path class="sk-f1" d="M22 120L456.48 120Q458.48 120 458.48 122L458.48 192Q458.48 194 456.48 194L22 194Q20 194 20 192L20 122Q20 120 22 120Z"/><path class="sk-l1" d="M20.9 119.3 C109.9 121.8, 195.9 121.6, 455.6 119.3 M21.7 119.9 C173.3 122.7, 326 122.7, 456.4 119.6 M456.5 120 C456.9 118.6, 458.2 120.3, 459 123.7 M457.2 120.6 C460.2 119.5, 459 120.3, 459.1 124.2 M458.4 123.9 C459.3 145.5, 459.9 165.4, 458.1 194 M457.7 122.1 C457.2 141.3, 458.4 158.8, 458.9 192.9 M458.5 192 C457.1 193, 456.9 193.9, 455.2 196.2 M459.7 192.6 C457.4 192, 455.3 195, 454.1 191.7 M456.6 193.8 C298.4 196.2, 138.5 195.3, 23.1 194.6 M456 194.5 C351.5 193.1, 245.8 193.3, 22.5 193.9 M22 194 C22.3 195.8, 22 192.8, 18.3 190.6 M23.5 192.3 C21.2 196.1, 19 194.4, 22.3 193.2 M19.6 193.7 C22.1 167, 21.7 147.4, 20.4 123.3 M19.5 190.9 C19.1 165.3, 19.6 140.5, 20.3 122.6 M20 122 C20.7 122.4, 21.2 118.4, 23.3 118 M20.8 123.6 C21.5 120, 21.5 120.8, 23.6 121.7 M22 120 C22 120, 22 120, 22 120 M22 120 C22 120, 22 120, 22 120"/><text class="sk-t sk-b" x="239.24" y="163.8" font-size="20" text-anchor="middle">18</text><text class="sk-t" x="239.24" y="224" font-size="20" text-anchor="middle">0.783</text><path class="sk-f4" d="M460.48 120L539.36 120Q541.36 120 541.36 122L541.36 192Q541.36 194 539.36 194L460.48 194Q458.48 194 458.48 192L458.48 122Q458.48 120 460.48 120Z"/><path class="sk-l4" d="M461.4 121.9 C475.6 118.6, 493.7 119.5, 539 121.3 M460.3 119 C490.3 119, 518.6 120.6, 539.8 118.9 M539.4 120 C542.5 118.1, 541.4 119.3, 542.2 120.5 M539.2 120.4 C539.5 121.2, 540.1 121.4, 542.5 123.4 M541.6 120.1 C540.2 139.2, 541.5 155.9, 539.4 194 M541.6 122.3 C541.6 137.9, 540.8 151.9, 540.4 191.9 M541.4 192 C542 191.4, 539.3 196.1, 538.2 193.7 M542.5 190.5 C542.6 193.6, 540.4 194.1, 539.2 196 M538 194.4 C508.9 193.5, 477.2 195.3, 462.6 195.7 M539.9 195 C518.2 194.5, 494.8 194.1, 460.5 193.9 M460.5 194 C461.3 193.9, 460.5 191.2, 460 190.1 M458.7 192.4 C460.1 195.3, 458.4 194.2, 457.1 190.8 M457 190.5 C458.3 172.3, 459 150.2, 459.3 123.8 M458.7 191.5 C458.3 172, 457.6 153, 458.4 121.2 M458.5 122 C459.6 118.5, 460.7 119.1, 459.1 119.9 M459.7 122.9 C459.9 118.8, 458.3 118.4, 460.4 119.5 M460.5 120 C460.5 120, 460.5 120, 460.5 120 M460.5 120 C460.5 120, 460.5 120, 460.5 120"/><text class="sk-t sk-b" x="499.92" y="163.8" font-size="20" text-anchor="middle">9</text><text class="sk-t" x="499.92" y="224" font-size="20" text-anchor="middle">0.148</text><path class="sk-f3" d="M543.36 120L575.2 120Q577.2 120 577.2 122L577.2 192Q577.2 194 575.2 194L543.36 194Q541.36 194 541.36 192L541.36 122Q541.36 120 543.36 120Z"/><path class="sk-l3 sk-hatch" d="M544.2 123.2 C544.2 123.2, 544.2 123.2, 544.2 123.2 M544.2 123.2 C544.2 123.2, 544.2 123.2, 544.2 123.2 M543.5 137 C550.1 132.6, 551.7 128, 556.2 124.9 M544.4 137.4 C548.9 130.9, 553.5 126.4, 557 123.8 M546.3 150.3 C548.9 145.9, 556.7 139.5, 570.4 123.9 M543.9 151 C550.2 143.1, 557.5 135.4, 568.7 121.9 M544.3 164.8 C553.7 154.8, 560.9 146.2, 576.5 124.9 M544.7 163.3 C551 155.6, 559.7 146.2, 577.1 124.8 M543 178.7 C557.3 162.7, 570.5 148.5, 578.8 137.8 M544.7 176.9 C554.4 168.6, 562.5 156.1, 576.9 138.8 M545.6 192.5 C553.3 183.1, 557.8 176.6, 578.6 154 M543.9 190.5 C555.6 178.9, 568.4 166, 577.7 153.5 M558.4 191.2 C564.4 183.9, 570.9 179, 575.6 168.9 M556.1 191.3 C561.1 185.4, 566.6 178.3, 578.6 167.9 M570 190.8 C570 188.3, 571.3 185.6, 577.4 180.4 M568.2 191 C570.9 188.4, 572.3 186.9, 577.6 181.3"/><path class="sk-l3" d="M541.8 119.6 C548.4 122.2, 556.5 121.2, 573.1 122.1 M543.9 119.6 C549.5 119.3, 556.8 119.7, 574.3 120.6 M575.2 120 C575 121.5, 577.8 121.8, 578.9 122.8 M573.3 119.9 C578.2 119.6, 577.6 118.4, 579.2 121.9 M578.1 121.2 C574.7 140.8, 577.4 164.9, 576.3 194 M577.2 122.6 C576.4 145, 578.2 168.3, 577.9 192.2 M577.2 192 C577.5 192.5, 578.6 196, 574.2 193 M578.1 190.7 C578.1 191.8, 575.5 192.2, 574.4 194.7 M575.1 196.1 C566.3 192.1, 560.8 192.2, 545.5 192.3 M574.5 195 C565.3 194.1, 553.4 194.1, 543.7 194.2 M543.4 194 C540.8 194.4, 543.3 192.3, 540.5 193.5 M543.9 192.5 C543.8 193.7, 543.1 193.8, 542.8 191.2 M542.3 192.8 C542.8 178.4, 541.6 160.2, 542.9 120.4 M540.8 192.8 C542.6 171.3, 541.8 149.9, 540.4 123 M541.4 122 C543.3 119.6, 541.2 120.5, 545.5 119.3 M543.5 121.5 C542.5 121.5, 542.8 118.7, 545.2 119.9 M543.4 120 C543.4 120, 543.4 120, 543.4 120 M543.4 120 C543.4 120, 543.4 120, 543.4 120"/><path class="sk-fbad" d="M579.2 120L578 120Q580 120 580 122L580 192Q580 194 578 194L579.2 194Q577.2 194 577.2 192L577.2 122Q577.2 120 579.2 120Z"/><path class="sk-lbad" d="M579.3 119.9 C579 120.1, 578.8 120.1, 578 120 M579.3 120.1 C579 120.1, 578.7 120.1, 578 120 M578 120 C580.5 121, 580.8 120.8, 582 124 M579.7 119.7 C577.4 121.3, 578.6 119.4, 582.5 121.1 M581.2 121.8 C579.9 139, 579 155.4, 581.9 193.9 M581 122.8 C580.7 141.6, 580.5 161.5, 579.3 191.2 M580 192 C577.9 195.3, 581 193.8, 577.2 194.9 M580.7 193 C578.3 193.4, 580.5 196.4, 579.4 194 M577.9 193.9 C578.2 194.1, 578.7 194, 579.3 193.9 M578.1 194.1 C578.4 194.1, 578.9 194, 579.2 194 M579.2 194 C577.2 192.5, 579.1 195.1, 575.2 192.9 M580.9 192.6 C580.1 192.9, 574.9 193.6, 575 193.8 M577.1 194 C576.3 165.3, 576.3 139.5, 579.2 120.9 M577.4 191.2 C577 178, 577.1 162.4, 578 121.7 M577.2 122 C575.2 120.2, 578.1 121.2, 578.7 121.2 M575.3 120.8 C578.1 120.3, 577 121.3, 579.5 117.7 M579.2 120 C579.2 120, 579.2 120, 579.2 120 M579.2 120 C579.2 120, 579.2 120, 579.2 120"/><path class="sk-l2 sk-thick" d="M552.3 79.7 C548.4 103.6, 549.6 130.6, 552.5 204.6 M551.1 78.2 C552.7 111.6, 552.5 143.5, 552 206"/><text class="sk-t sk-c2 sk-b" x="558" y="66" font-size="21" text-anchor="end">cut at 0.95</text><path class="sk-l3" d="M499.1 262.6 C512.6 248.1, 525.6 238.3, 562.3 201.2 M499.5 261.4 C517.2 245.7, 533.4 227, 560.9 199.8"/><path class="sk-l3" d="M559.6 199.8 C560.3 201.9, 558.4 205.8, 557 212.5 M560.4 200.3 C559.2 203.9, 558.7 207.7, 557.8 212.5"/><path class="sk-l3" d="M560.7 199.4 C557.6 201.1, 555.2 200.5, 547.9 204 M560.5 200 C556.6 201.2, 552.1 202, 547.6 203"/><text class="sk-t sk-c3 sk-b" x="494" y="278" font-size="20" text-anchor="end">16 crosses the line: it stays</text><path class="sk-lbad" d="M575.7 291.6 C577.8 272.7, 578.5 252.1, 580 200.3 M576.7 289.2 C577.7 259.3, 579 229.5, 578.3 198.9"/><path class="sk-lbad" d="M578 200.2 C579.3 202.2, 580.5 204, 584.4 210.8 M579 200.2 C580.7 204.1, 583 208.3, 585 211.6"/><path class="sk-lbad" d="M579.2 199.7 C577.3 201.8, 575.8 204, 571.5 211.4 M578.3 199.9 C576.3 204.1, 573.5 208.2, 571.8 211.2"/><text class="sk-t sk-cbad sk-b" x="560" y="314" font-size="20" text-anchor="end">2 comes after it: it goes</text></svg><figcaption>In short: lay the four probabilities end to end and cut at 0.95. The token that crosses the line stays, and everything after it goes.</figcaption></figure>

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r1_temper"></div><figcaption>The four toy tokens at six temperatures. Each row is one temperature, and the height of a bar is the probability of a token. At 0.2 the first token has almost everything, 0.993. At 3 the four are close, from 0.372 to 0.137. With top-p at 0.95, the cold rows keep fewer tokens and the hot rows keep all four.</figcaption></figure>

<figure class="fig"><svg viewBox="0 0 760 250" role="img" aria-label="Four panels for four toy tokens. Logits 2.0, 1.0, 0.5 and -1.0 become probabilities with a softmax; temperature 0.6 makes the top token more likely; top-p 0.95 removes the least likely token and renormalises."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">One decoding step, on four toy tokens</text><text class="t-strong" x="20.0" y="54.0" text-anchor="start">1. logits</text><text class="t-tick" x="20.0" y="88.0" text-anchor="start">18</text><path class="s2" d="M46,74H152.0Q156.0,74 156.0,78V90Q156.0,94 152.0,94H46Z"/><text class="t-val" x="160.0" y="89.0" text-anchor="start">2.0</text><text class="t-tick" x="20.0" y="124.0" text-anchor="start">9</text><path class="s2" d="M46,110H97.0Q101.0,110 101.0,114V126Q101.0,130 97.0,130H46Z"/><text class="t-val" x="105.0" y="125.0" text-anchor="start">1.0</text><text class="t-tick" x="20.0" y="160.0" text-anchor="start">16</text><path class="s2" d="M46,146H69.5Q73.5,146 73.5,150V162Q73.5,166 69.5,166H46Z"/><text class="t-val" x="77.5" y="161.0" text-anchor="start">0.5</text><text class="t-tick" x="20.0" y="196.0" text-anchor="start">2</text><text class="t-val" x="50.0" y="197.0" text-anchor="start">-1.0</text><text class="t-strong" x="206.0" y="54.0" text-anchor="start">2. softmax, T = 1</text><text class="t-tick" x="206.0" y="88.0" text-anchor="start">18</text><path class="s1" d="M232,74H295.0406061410904Q299.0406061410904,74 299.0406061410904,78V90Q299.0406061410904,94 295.0406061410904,94H232Z"/><text class="t-val" x="303.0" y="89.0" text-anchor="start">0.609</text><text class="t-tick" x="206.0" y="124.0" text-anchor="start">9</text><path class="s1" d="M232,110H252.6628600358963Q256.6628600358963,110 256.6628600358963,114V126Q256.6628600358963,130 252.6628600358963,130H232Z"/><text class="t-val" x="260.7" y="125.0" text-anchor="start">0.224</text><text class="t-tick" x="206.0" y="160.0" text-anchor="start">16</text><path class="s1" d="M232,146H242.95878130197525Q246.95878130197525,146 246.95878130197525,150V162Q246.95878130197525,166 242.95878130197525,166H232Z"/><text class="t-val" x="251.0" y="161.0" text-anchor="start">0.136</text><text class="t-tick" x="206.0" y="196.0" text-anchor="start">2</text><path class="s1" d="M232,182H232.0Q235.33775497972965,182 235.33775497972965,185.33775497972965V198.66224502027035Q235.33775497972965,202 232.0,202H232Z"/><text class="t-val" x="239.3" y="197.0" text-anchor="start">0.030</text><text class="t-strong" x="392.0" y="54.0" text-anchor="start">3. softmax, T = 0.6</text><text class="t-tick" x="392.0" y="88.0" text-anchor="start">18</text><path class="s1" d="M418,74H500.0922861099243Q504.0922861099243,74 504.0922861099243,78V90Q504.0922861099243,94 500.0922861099243,94H418Z"/><text class="t-val" x="508.1" y="89.0" text-anchor="start">0.783</text><text class="t-tick" x="392.0" y="124.0" text-anchor="start">9</text><path class="s1" d="M418,110H430.2607339024544Q434.2607339024544,110 434.2607339024544,114V126Q434.2607339024544,130 430.2607339024544,130H418Z"/><text class="t-val" x="438.3" y="125.0" text-anchor="start">0.148</text><text class="t-tick" x="392.0" y="160.0" text-anchor="start">16</text><path class="s1" d="M418,146H421.0668853074312Q425.0668853074312,146 425.0668853074312,150V162Q425.0668853074312,166 421.0668853074312,166H418Z"/><text class="t-val" x="429.1" y="161.0" text-anchor="start">0.064</text><text class="t-tick" x="392.0" y="196.0" text-anchor="start">2</text><path class="s1" d="M418,182H418.0Q418.58008525520563,182 418.58008525520563,182.58008525520563V201.41991474479437Q418.58008525520563,202 418.0,202H418Z"/><text class="t-val" x="422.6" y="197.0" text-anchor="start">0.005</text><text class="t-strong" x="578.0" y="54.0" text-anchor="start">4. top-p 0.95</text><text class="t-tick" x="578.0" y="88.0" text-anchor="start">18</text><path class="s1" d="M604,74H686.5487045049667Q690.5487045049667,74 690.5487045049667,78V90Q690.5487045049667,94 686.5487045049667,94H604Z"/><text class="t-val" x="694.5" y="89.0" text-anchor="start">0.787</text><text class="t-tick" x="578.0" y="124.0" text-anchor="start">9</text><path class="s1" d="M604,110H616.3469405472279Q620.3469405472279,110 620.3469405472279,114V126Q620.3469405472279,130 616.3469405472279,130H604Z"/><text class="t-val" x="624.3" y="125.0" text-anchor="start">0.149</text><text class="t-tick" x="578.0" y="160.0" text-anchor="start">16</text><path class="s1" d="M604,146H607.1043508499861Q611.1043508499861,146 611.1043508499861,150V162Q611.1043508499861,166 607.1043508499861,166H604Z"/><text class="t-val" x="615.1" y="161.0" text-anchor="start">0.065</text><text class="t-tick" x="578.0" y="196.0" text-anchor="start">2</text><text class="t-val" x="608.0" y="197.0" text-anchor="start">0 (cut)</text><text class="t-muted" x="20.0" y="236.0" text-anchor="start">Lower temperature sharpens the distribution; top-p then drops the tail and samples from the rest.</text></svg><figcaption>One decoding step on four toy tokens, with the numbers printed by our script. The softmax turns logits into probabilities; temperature 0.6 sharpens them; top-p 0.95 cuts the last token and rescales the other three.</figcaption></figure>

### Greedy decoding: our loop against the library

Greedy decoding has no randomness: it always takes the token with the highest logit. So it is a clean test of our own generation loop. With the same logits, the same rule for ties and the same stopping rule, our loop and `model.generate` should write the same tokens.

```python
@torch.no_grad()
def our_generate(model, ids, max_new, eos_id, greedy=False, seed=0):
    """Method 1: our own token-by-token loop. The first call reads the whole prompt and fills the KV cache;
    every later call feeds one token and reuses the cache. ids: (1, n) prompt token ids."""
    gen = torch.Generator().manual_seed(seed)
    out = model(input_ids=ids, use_cache=True)                            # prefill: logits (1, n, V)
    past, logits = out.past_key_values, out.logits[0, -1]
    new = []
    for _ in range(max_new):
        tok = pick(logits, gen, greedy)
        new.append(tok)
        if tok == eos_id:
            break
        out = model(input_ids=torch.tensor([[tok]], device=ids.device), past_key_values=past, use_cache=True)
        past, logits = out.past_key_values, out.logits[0, -1]               # (V,) scores for the next token
    return new
```

The first call reads the whole prompt at once and keeps the keys and values of every layer. This is the KV cache, which [LLM Inference, Part 2](/writings/llm-inference-2-kv-cache/) explains. Each later call feeds only the newest token. `pick` is either `argmax` or our temperature and top-$$p$$ functions followed by one random draw.

```text
== 3. Greedy decoding, 128 new tokens: our loop (KV cache) against model.generate
  our loop 128 tokens, generate 128 tokens, equal at 128 of 128 positions: True
  first 12 tokens: ['Okay', ',', 'Ġso', 'ĠI', 'Ġneed', 'Ġto', 'Ġfigure', 'Ġout', 'Ġhow', 'Ġmuch', 'Ġmoney', 'ĠJanet']
```

All 128 tokens are the same. (The mark "Ġ" means "a space comes before this token".) With sampling, the two methods write different tokens, even with the same seed. Our loop draws its random numbers on the CPU, and the library draws them on the GPU. The same seed does not give the same numbers there. The rule is the same: on the toy logits and on this first step, both give the same distribution.

### The distilled model thinks

Now the real question, the first problem of the GSM8K test set, a set of school word problems. We add the instruction that the official repository recommends for maths, "Please reason step by step, and put your final answer within \boxed{}."

The model's chat format wraps the question in special tokens and ends the prompt with `<think>`, so the model starts inside its thinking. Our own sampling loop writes at most 2,048 new tokens. Here is the start of what it wrote (the full text is in `results/r1_part1_stdout.txt`):

```text
== 4. GSM8K test question 0, distilled model, our own sampling loop (T 0.6, top-p 0.95, seed 0, max 2,048 new tokens)
  | Okay, so Janet has ducks that lay 16 eggs every day. She eats three eggs for breakfast each morning and bakes muffins for her friends with four eggs each day. Then, she sells the remaining eggs at the farmers' market for $2 each. I need to figure out how much money she makes every day from selling these eggs.
  ...
  | So, she eats 3 eggs every morning. There are 24 hours in a day, but since she eats breakfast every morning, which is 12 times a day, right? Because a day has 24 hours, so 24 divided by 2 is 12. So, she eats 3 eggs 12 times a day. Let me calculate how many eggs she eats for breakfast in a day.
  | That would be 3 eggs/morning * 12 mornings/day = 36 eggs.
  | Wait, hold on. That can't be right because she only has 16 eggs a day. If she eats 36 eggs for breakfast, that's way more than she has. That must be a mistake in my reasoning.
  | Let me rethink that. She eats 3 eggs for breakfast every morning. Since a day has 24 hours, but she only eats breakfast once a day. So, she eats 3 eggs once a day. So, that's 3 eggs.
  ...
  ...
  | Then, she sells these 9 eggs at the farmers' market for $2 each. So, she makes 9 * $2 = $18 per day.
  | 
  | Wait, that seems like a lot. Let me confirm each step again.
```

This is a small model, and it makes a silly mistake: twelve breakfasts a day. But look at what it does next. "Wait, hold on. That can't be right because she only has 16 eggs a day." It checks the result against the problem, sees the contradiction, and starts again. This is the self-verification of §1.1, in a 1.5B model on a laptop.

Where does the habit come from? The distillation may have taught the style. But one sample cannot show that, and our prompt also asks for step-by-step work.

The sample also does not show that checks make answers better in general. [Liu et al. (2025)](https://arxiv.org/abs/2503.20783) tested this on R1-Zero. They picked questions where R1-Zero had checked itself at least once in eight tries, and took 100 answers to each. For nearly half of these questions, the answers with such checks were not more accurate, as a group, than those without (Appendix F).

Then the model keeps checking. It finds 18 dollars early, and then it checks again, and again. The end of its thinking and the start of its answer:

```text
  | **Final Answer**
  | \boxed{18}
  | </think>
  | 
  | Janet’s ducks lay 16 eggs per day. She eats 3 eggs for breakfast every morning and 4 eggs for muffins every day. The remaining eggs are sold at the farmers' market for $2 each. 
  ...
  new tokens 2048 in 134.3 s (15.2 tokens/s); thinking tokens 1907; answer tokens 140; closed </think>: True
  boxed answer None, gold '18'; correct (our checker) False; correct (math-verify) False
```

The thinking took 1,907 tokens for a problem that needs two subtractions and one product.

It ended with `\boxed{18}` inside the thinking. Then the model began a clean answer for the reader. Our limit of 2,048 tokens cut it off after 140 tokens, before its box. So the code marks it wrong. The reasoning was right; the budget was too small. The paper allows 32,768 new tokens for every benchmark (§3).

<figure class="fig"><svg viewBox="0 0 760 150" role="img" aria-label="A bar split in two: 1907 thinking tokens, then 140 answer tokens."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">One answer of the distilled 1.5B model: 2,048 new tokens, cut at the limit</text><rect class="box-1" x="20.0" y="50.0" width="670.8" height="40.0" rx="6"/><text class="t-val" x="355.4" y="75.0" text-anchor="middle">1907</text><text class="t-tick" x="355.4" y="112.0" text-anchor="middle">thinking, inside &lt;think&gt; ... &lt;/think&gt;: 1907 tokens</text><rect class="box-on" x="690.8" y="50.0" width="49.2" height="40.0" rx="6"/><text class="t-val" x="715.4" y="75.0" text-anchor="middle">140</text><text class="t-tick" x="740.0" y="112.0" text-anchor="end">answer: 140 tokens</text><text class="t-muted" x="20.0" y="138.0" text-anchor="start">GSM8K test question 0, temperature 0.6, top-p 0.95, seed 0, our own sampling loop. The tag &lt;/think&gt; is one more token.</text></svg><figcaption>The answer of our own sampling loop, split at the closing think tag: 1,907 thinking tokens, then 140 tokens of the answer before the 2,048-token limit cut it off.</figcaption></figure>

> [!DEFINITION] The think tags
> R1-Zero was trained to put its reasoning between `<think>` and `</think>`, and its answer after it. R1 and the distilled models keep this format. We split the output at `</think>` to count the thinking tokens. The text after the tag is a short, clean answer for the reader. [Part 3](r1-reward-hacking-and-the-template.md#training-template) shows the template that started the habit.

How does the code check an answer? For the student, it takes the content of the last `\boxed{...}` after `</think>`. For the base model it takes the first box, because a base model can answer and then run on to a new text. Then it compares the content with the right answer. With no box, the answer counts as wrong.

One limit: the pattern for the base model misses a box with braces inside, such as a fraction. Our two answers are whole numbers, so this changes nothing here.

Method 1 is our own checker. It removes spaces, commas, dollar signs, a final full stop and every `\text{...}` part, which often holds a unit. Then it compares the strings. A unit in plain letters stays, so "18 dollars" does not match "18". Method 2 is `math-verify`, a library that parses both answers as maths, so "0.5" and "\frac{1}{2}" count as equal. A rule that a program can check, with no human and no judge model, is exactly the kind of reward that R1-Zero trained on.

```python
def check(pred, gold):
    """Return (ours, math_verify): is the boxed answer equal to the gold answer?"""
    ours = pred is not None and norm(pred) == norm(gold)
    mv = pred is not None and bool(verify(parse('$' + gold + '$'), parse('$\\boxed{' + pred + '}$')))
    return ours, mv
```

Method 2 for generation is `model.generate` with the same settings: `do_sample=True, temperature=0.6, top_p=0.95`. We add `top_k=0`, because the library otherwise keeps only the 50 most likely tokens. Its random draws differ from ours, so it writes a different sample:

```text
== 5. The same question with model.generate (do_sample, T 0.6, top-p 0.95, seed 0, max 2,048 new tokens)
  new tokens 872; thinking tokens 732; answer tokens 139; closed </think>: True
  boxed answer '18'; correct (our checker) True; correct (math-verify) True
```

This sample thought for 732 tokens, closed the tag, and gave a boxed 18 in 139 more tokens. Both checkers agree that it is right. Two samples of the same model with the same rule can differ. One stopped after 872 tokens, and the other was still writing at the limit of 2,048. Thinking length varies a lot from sample to sample.

### The base model, same words

Now the same words go to the base model, Qwen2.5-Math-1.5B. A base model is not trained to chat. Its tokenizer does ship a chat template, but we give it the question and the instruction as plain text. We use our own sampling loop with the same settings and at most 1,024 new tokens.

```text
== 6. The same question, the same words, base model Qwen2.5-Math-1.5B (no chat format; T 0.6, top-p 0.95, seed 0, max 1,024)
  | To determine how much Janet makes every day at the farmers' market, we need to follow these steps:
  ...
  | 4. The number of eggs remaining to be sold is \(16 - 3 - 4 = 9\) eggs per day.
  | 5. Each egg is sold for $2, so the revenue per day is \(9 \times 2 = 18\) dollars.
  ...
  | The final answer is \(\boxed{18}\). Janet makes $18 every day at the farmers' market.<|endoftext|>
  new tokens 377; stopped by end-of-text: True; contains <think>: False; boxed answers found: ['18']
  first boxed answer '18'; correct (our checker) True; correct (math-verify) True
```

The base model is right in 377 tokens. It writes a short plan, does the arithmetic, then writes a Python program to check it and prints the program's "output". There is no `<think>`, no "Wait", and no second attempt.

This is worth a pause, because it is not the naive story. The base model is not a blank page. Qwen2.5-Math was pre-trained on a great deal of extra maths, and it already writes short chains of thought. What the distilled model shows on top is the long, self-checking style. On an easy problem, that style costs many tokens and buys nothing.

### Pass@1 and majority voting, by code

The last test uses a harder problem from MATH-500: "What is the least positive integer multiple of 30 that can be written with only the digits 0 and 2?" A brute-force loop over the multiples of 30 confirms the answer 2220. Each model writes 8 samples. The distilled model may use up to 6,144 new tokens, and the base model up to 1,024.

```text
  -- distilled model, max 6,144 new tokens, 701 s for the batch of 8
  sample 0:  6144 tokens, thinking     -, "Wait" x80  answer None         correct False (math-verify False)
  sample 1:  6144 tokens, thinking     -, "Wait" x41  answer None         correct False (math-verify False)
  sample 2:  5197 tokens, thinking  4759, "Wait" x33  answer '2220'       correct True (math-verify True)
  sample 3:  6144 tokens, thinking     -, "Wait" x62  answer None         correct False (math-verify False)
  sample 4:  3465 tokens, thinking  3202, "Wait" x16  answer '2220'       correct True (math-verify True)
  sample 5:  2202 tokens, thinking  1969, "Wait" x5   answer '2220'       correct True (math-verify True)
  sample 6:  6144 tokens, thinking     -, "Wait" x19  answer None         correct False (math-verify False)
  sample 7:  3624 tokens, thinking  3287, "Wait" x17  answer '2220'       correct True (math-verify True)
  pass@1 = 4/8 = 0.500; votes {'2220': 4}; majority answer '2220'; majority correct: True
  -- base model, max 1,024 new tokens, 48 s for the batch of 8
  ...
  pass@1 = 7/8 = 0.875; votes {'2220': 7, '210': 1}; majority answer '2220'; majority correct: True
```

Every finished sample of the distilled model is right: four of four. The other four were still thinking at 6,144 tokens, with up to 80 "Wait"s. For these, this script is kinder than the GSM8K one: with no `</think>`, it searches the whole unfinished text for a box. It found none, so the score is the same under both rules. The paper (§3, page 12) scores this with the formula from [the definition box](part-1-the-big-idea.md#figure-1):

$$
\text{pass@1} = \frac{1}{k} \sum_{i=1}^{k} p_i
$$

Here $$k = 8$$ is the number of samples, and $$p_i$$ is 1 if sample $$i$$ is right and 0 if not. So pass@1 is $$\frac{1}{8}(0+0+1+0+1+1+0+1) = 0.5$$.
 
The vote counts only the samples that gave an answer, and all four say 2220. So the majority answer is right, although only half of the samples were.

<figure class="fig sketch"><svg viewBox="0 0 600 470" role="img" aria-label="One question goes to the model eight times. Four samples answer 2220 and four run out of tokens with no answer. Pass at 1 is 4 of 8, and the vote of the answers that exist says 2220."><path class="sk-f0" d="M22 176L120 176Q132 176 132 188L132 244Q132 256 120 256L22 256Q10 256 10 244L10 188Q10 176 22 176Z"/><path class="sk-l0" d="M19.8 174.6 C43.5 176.9, 61.3 176.6, 118.3 174.6 M21.4 175.8 C55.2 176.9, 91.2 176.9, 119.9 175.2 M120 176 C127.1 174.6, 131.7 179.7, 132.5 189.7 M120.7 176.6 C130.4 175.5, 132.5 179.7, 132.7 190.2 M132 189.9 C132.7 207.1, 133.3 222.8, 131.6 246 M131.3 188.1 C130.8 203.5, 132.1 217.3, 132.4 244.9 M132 244 C130.6 251.7, 127.1 255.9, 118.7 258.2 M133.3 244.6 C130.9 250.7, 125.5 257, 117.7 253.7 M120.2 255.5 C85.2 257.5, 46.9 255.8, 24.2 257.3 M119 257 C96.7 255.6, 72.1 256, 23 255.8 M22 256 C15.6 257.8, 12 251.5, 8.3 242.6 M23.5 254.3 C14.5 258.1, 9 253.1, 12.3 245.2 M9.6 245.7 C12.1 223.7, 11.7 208.7, 10.4 189.3 M9.5 242.9 C9.2 222.5, 9.7 202.8, 10.3 188.6 M10 188 C10.7 181.7, 14.5 174.4, 23.3 174 M10.8 189.6 C11.5 179.3, 14.8 176.8, 23.6 177.7 M22 176 C22 176, 22 176, 22 176 M22 176 C22 176, 22 176, 22 176"/><text class="sk-t sk-b" x="71" y="210" font-size="20" text-anchor="middle">one</text><text class="sk-t sk-b" x="71" y="235.6" font-size="20" text-anchor="middle">question</text><path class="sk-l0" d="M136.9 217.9 C146.5 178.7, 160.8 143.7, 195.6 37.3 M135.8 215 C160.8 148.4, 182.1 83.2, 196.4 34.9"/><path class="sk-l0" d="M195.9 36.3 C197.1 37.9, 196.8 41.2, 199.2 48.5 M196.1 36.1 C197.1 40.7, 198.5 46, 199.1 49"/><path class="sk-l0" d="M195.4 35.9 C193.6 38.3, 192.2 39.6, 185.4 45.2 M196.2 35.9 C193.7 37.4, 191.8 39.3, 185.8 44.7"/><path class="sk-f0" d="M214 16L358 16Q370 16 370 28L370 44Q370 56 358 56L214 56Q202 56 202 44L202 28Q202 16 214 16Z"/><path class="sk-l0 sk-dash" d="M215.6 14.5 C243.3 16.4, 273.6 16.6, 357.2 16.3 M215 17 C248.7 15.6, 282.7 15.3, 357.6 16.3 M358 16 C367.1 17, 370.8 20.1, 372 30 M359.7 15.7 C364 17.3, 368.6 18.7, 372.5 27.1 M370.9 27.9 C370.4 32.5, 369.6 36.6, 371.5 45.6 M370.8 28.7 C370.1 32.6, 370 37.2, 369.5 43.3 M370 44 C367.9 54, 367.7 55.8, 357.2 56.9 M370.7 45 C368.3 52.1, 367.1 58.4, 359.4 56 M356.4 54.6 C318.5 59.6, 284.6 58.8, 216.2 54.8 M358.9 57 C302.3 57.1, 248.1 56.1, 213.3 56.3 M214 56 C205.4 54.5, 203.9 53.7, 200 44.9 M215.7 54.6 C208.2 54.9, 199.7 52.3, 199.8 45.8 M202 45.6 C201.2 37.8, 201.2 32.3, 203.6 27.1 M202.1 43.4 C201.5 41.2, 201.6 37.1, 202.6 27.7 M202 28 C200 19.5, 206.2 17.2, 213.5 17.2 M200.1 26.8 C202.9 19.6, 205.1 17.3, 214.3 13.7 M214 16 C214 16, 214 16, 214 16 M214 16 C214 16, 214 16, 214 16"/><text class="sk-t" x="286" y="42.6" font-size="19.5" text-anchor="middle">no answer</text><path class="sk-l0" d="M136.3 217.7 C147.6 190.4, 160.9 165.8, 196.5 84.6 M135.1 216.2 C151.2 183.4, 166.3 149.2, 196 86"/><path class="sk-l0" d="M195.7 86.2 C196.1 88.2, 196.8 91.8, 198.1 99.4 M195.8 85.8 C196.2 89.8, 196.4 92.9, 197.6 98.8"/><path class="sk-l0" d="M195.2 85.8 C194.4 86.8, 190.9 89.6, 184.8 93.1 M196 86.3 C192.4 88.3, 189.6 90.5, 185.6 93.1"/><path class="sk-f0" d="M214 66L358 66Q370 66 370 78L370 94Q370 106 358 106L214 106Q202 106 202 94L202 78Q202 66 214 66Z"/><path class="sk-l0 sk-dash" d="M214.9 64.3 C241.9 69.4, 271.2 65.7, 358.1 68.1 M214.3 66 C260.8 65.3, 305.5 64.7, 357.2 65.2 M358 66 C364.7 65, 371.9 70.5, 369.2 76 M356.3 64.7 C364.7 64.1, 371.8 67.8, 369.2 79.1 M368.4 79.7 C370.7 83.7, 368.7 87.9, 369.9 95.5 M370.5 77.4 C370.5 82.4, 370.9 86.7, 370.4 93.8 M370 94 C371.5 101.9, 365.9 105.7, 357.7 105.7 M370.2 95.4 C367.6 103.5, 365.7 104.6, 358.1 108.2 M359 108.1 C306.1 103.1, 255.9 103.2, 216.1 106.8 M358.7 106.9 C312 106.6, 265.9 106.5, 213.9 106.8 M214 106 C207.5 105.5, 203.8 101.6, 204.1 92.9 M216 104.9 C204.9 106.8, 203.4 101.5, 200.4 96.5 M202.3 92.4 C202.2 91.4, 202.5 86.1, 201.3 78.7 M202.6 93.6 C202.7 90, 202.5 85.5, 201.3 78.7 M202 78 C201.6 71.7, 205.9 65.7, 216.1 66 M201.8 78.3 C202.4 70, 208.5 67.8, 213 64.7 M214 66 C214 66, 214 66, 214 66 M214 66 C214 66, 214 66, 214 66"/><text class="sk-t" x="286" y="92.6" font-size="19.5" text-anchor="middle">no answer</text><path class="sk-l0" d="M135.7 217.6 C149.3 200.5, 161.4 181.9, 197.4 136.3 M136.7 215.2 C157.2 188.8, 178.1 162.4, 195.7 134.9"/><path class="sk-l0" d="M195.4 136.2 C195.2 138.5, 194.9 140.6, 194.1 148.4 M196.4 136.2 C195.3 140.6, 194.8 145.4, 194.7 149.2"/><path class="sk-l0" d="M196.6 135.7 C193.7 136.6, 191.2 137.6, 183.8 141.3 M195.7 135.9 C191.8 137.8, 187 139.6, 184.2 141.1"/><path class="sk-f3" d="M214 116L358 116Q370 116 370 128L370 144Q370 156 358 156L214 156Q202 156 202 144L202 128Q202 116 214 116Z"/><path class="sk-l3" d="M214.3 114.1 C244.9 114.2, 273.1 115.3, 359 115.4 M213.6 114.9 C244 115, 272.8 116.3, 359.1 116.3 M358 116 C366.7 117.3, 368.6 121, 370.7 126.3 M357.3 113.8 C365.3 116, 370 122, 371 126 M369.4 128.1 C371.1 131.8, 371.4 136.5, 371.7 145.4 M370.1 128 C369.1 132.3, 370.1 138, 369.6 144.2 M370 144 C370.7 149.8, 364.1 155.7, 358.2 154.4 M369.6 145.7 C372.1 149.9, 364.3 155.9, 356.7 155.5 M357.2 157.2 C322.5 154.8, 284.9 155.8, 216.1 154.4 M358.4 156.8 C321.8 158.2, 283.8 156.8, 214.5 155.1 M214 156 C205.3 156.6, 203.7 153.8, 203.7 145.2 M216.2 155.1 C206.6 153.7, 202.1 150.7, 201 142.1 M202.6 142.6 C203.2 138.4, 203.9 137, 202.5 126.8 M201.4 143.9 C202.1 138.7, 201.7 135.6, 201.7 128 M202 128 C203.3 119.6, 205.6 114.1, 214.4 114.9 M203.6 129.9 C201.8 120.3, 206.7 118.3, 211.7 115.7 M214 116 C214 116, 214 116, 214 116 M214 116 C214 116, 214 116, 214 116"/><text class="sk-t" x="286" y="142.8" font-size="20" text-anchor="middle">2220</text><path class="sk-l3" d="M373.1 137.4 C386 154.1, 397.1 168.1, 431.9 218 M374 136.3 C387.8 153.7, 402.5 172.5, 433.3 216.1"/><path class="sk-l3" d="M433.2 216.1 C432.1 215.2, 429.3 213.9, 421.7 211.2 M434.1 215.8 C430.7 214.3, 428 213.1, 421.9 211"/><path class="sk-l3" d="M434.3 215.7 C433.3 213.2, 434.1 210.8, 432.9 202.5 M434.3 216.3 C433.9 212.9, 433.6 209.2, 432.8 202.9"/><path class="sk-l0" d="M135.7 214 C148.4 208.1, 158.7 203.7, 197.9 187.1 M135 216.1 C153.3 208.1, 170.6 198.2, 196.7 185.2"/><path class="sk-l0" d="M195.4 186.4 C193.9 188.9, 193.4 190.6, 188.6 196.7 M195.8 185.7 C193.6 189.6, 191.2 193.2, 188.7 196.6"/><path class="sk-l0" d="M196.6 186 C193.4 186.1, 191.6 185.8, 183.1 185.7 M195.9 186.2 C192.1 185.9, 187.4 185.4, 182.8 185.3"/><path class="sk-f0" d="M214 166L358 166Q370 166 370 178L370 194Q370 206 358 206L214 206Q202 206 202 194L202 178Q202 166 214 166Z"/><path class="sk-l0 sk-dash" d="M214.3 165 C244.7 165.8, 271 166.6, 359.5 166.2 M214.1 165.9 C265.6 165.7, 315.5 164.9, 357.9 166.6 M358 166 C368 168.1, 370.6 168.4, 369 180.2 M360.2 166.6 C365.2 168, 367.9 169.1, 369.2 175.7 M371.1 177.8 C369.5 183.2, 370.3 188.3, 369.6 195.3 M370.4 177.2 C369.5 184.7, 369.8 190.4, 370.7 194 M370 194 C371.6 201.7, 365.3 207.8, 359 204.4 M368.7 194.2 C368.4 201.1, 364.3 204.5, 356.9 205.7 M359.5 204.5 C326.4 206.9, 295.6 206.2, 216.1 207.8 M358.5 206.8 C315.1 204.6, 272.3 205.8, 214.3 206 M214 206 C204.7 206.2, 203.5 201.1, 199.9 196 M215.5 205.6 C204.6 208.3, 203.6 204.3, 200.8 195.8 M200.4 192.2 C202.9 189.9, 203.2 188.9, 201.1 179.6 M201.9 193.9 C202.8 189.5, 202.8 185.8, 202.8 177.6 M202 178 C201.8 169.1, 203.9 164.7, 213.5 165 M202.2 179.3 C200.8 172.1, 205 166.6, 215.8 164.9 M214 166 C214 166, 214 166, 214 166 M214 166 C214 166, 214 166, 214 166"/><text class="sk-t" x="286" y="192.6" font-size="19.5" text-anchor="middle">no answer</text><path class="sk-l0" d="M135.1 213.8 C147.2 219.8, 160.9 225.8, 194.4 234.5 M136.5 215.1 C158.4 223.8, 181.5 232, 196.4 236.4"/><path class="sk-l0" d="M195.2 236.4 C193.9 236.1, 190.3 237.8, 183.2 239.2 M196.3 236.2 C190.7 237, 185.7 238.1, 183.6 238.9"/><path class="sk-l0" d="M196.3 236 C193.8 234.7, 192.5 232.7, 187.9 225.9 M195.7 235.9 C194.5 233.7, 192.5 231.3, 187.2 226.1"/><path class="sk-f3" d="M214 216L358 216Q370 216 370 228L370 244Q370 256 358 256L214 256Q202 256 202 244L202 228Q202 216 214 216Z"/><path class="sk-l3" d="M213.7 214.8 C243.3 218.7, 273 215.7, 356 217.9 M213.5 217 C248.8 215.4, 282.8 216.4, 357.5 215.5 M358 216 C365.7 216.1, 371.7 218.9, 370.6 226.1 M356.8 215.7 C365.9 214.8, 371.1 218.2, 371 227.6 M368.6 229.7 C369.5 231.3, 369 236.9, 371.5 245.2 M370.1 227.8 C369.9 234.5, 370.8 239.9, 369.9 244.4 M370 244 C370.8 254, 367.9 257.7, 359.5 257.5 M368.2 244.6 C367.8 252.5, 368 255.8, 355.6 258 M357.7 258 C314 254.2, 271.3 254.4, 216.1 255.4 M358.2 256.7 C324.8 256.3, 290.2 256.2, 214.9 256.6 M214 256 C206.8 257.2, 203.4 253.3, 203.9 244 M215.7 255.9 C206.3 255.1, 202.3 253.5, 201.4 246.5 M200.7 242.5 C200.5 240.3, 201.1 236.3, 202.3 227.7 M202.4 244.1 C202.3 240, 201.9 234.2, 201.4 228.6 M202 228 C203.5 221.3, 208 217.5, 216.1 213.9 M203.9 226.4 C200.2 222.4, 208.4 217.1, 214.5 215.8 M214 216 C214 216, 214 216, 214 216 M214 216 C214 216, 214 216, 214 216"/><text class="sk-t" x="286" y="242.8" font-size="20" text-anchor="middle">2220</text><path class="sk-l3" d="M372.4 238.1 C383.8 231.8, 396.4 226, 433.3 216.2 M373.9 236.2 C389.1 230.4, 405.9 225.5, 434 215.3"/><path class="sk-l3" d="M434.6 216.3 C432.2 217.6, 430.7 219.4, 425.8 225.3 M434.1 215.8 C431.2 218.5, 429.1 222, 425.7 225.5"/><path class="sk-l3" d="M434.1 215.9 C432 214.9, 429.5 214.5, 422 213.5 M434.2 216.3 C430.3 215.5, 426.6 214.3, 421.6 213.5"/><path class="sk-l0" d="M135.1 214.6 C147.8 231.8, 159.6 243.2, 194.9 285.3 M137 216 C154.8 239.8, 174.3 261.1, 195.2 286.7"/><path class="sk-l0" d="M195.2 286.7 C193.8 285.4, 191.2 284.1, 183.7 282.6 M195.7 285.7 C191.5 284.7, 187 283.3, 183.5 282"/><path class="sk-l0" d="M196.3 286.3 C195.1 283.4, 195.9 280.8, 194.4 273.2 M195.9 286.2 C195.5 281.4, 194.4 276.5, 193.9 273.2"/><path class="sk-f3" d="M214 266L358 266Q370 266 370 278L370 294Q370 306 358 306L214 306Q202 306 202 294L202 278Q202 266 214 266Z"/><path class="sk-l3" d="M213.7 265.6 C243 265.9, 270.9 266.9, 356.5 264.4 M214 265.8 C270.4 266.2, 325.4 265, 358.6 265.8 M358 266 C367 266.9, 369.2 270.7, 368.8 280 M359.7 264.1 C365.8 266.8, 369.1 270.3, 369.1 277.3 M370.3 279.5 C368.3 279.6, 368.4 285.9, 369.4 295.1 M370.4 278.8 C370.3 281.9, 370.5 286, 369.3 294.2 M370 294 C371.6 301.5, 364.8 305.4, 356 307.5 M371.6 293 C369.2 303.7, 368 304.3, 355.8 308.2 M360.1 305.3 C317.9 306.4, 277.6 304.9, 216.1 304.5 M358.3 306.6 C318.1 306.5, 276.5 306.8, 214.8 305.3 M214 306 C206.2 306.9, 203.2 300.6, 200.1 294.8 M215 306.4 C204.3 304.7, 203.8 302.1, 201.1 295.2 M202.2 295.6 C200.6 288.6, 200.9 281.9, 200.9 277 M201.1 294.2 C201.2 289, 201.3 284.5, 202.5 278.2 M202 278 C202 270.8, 206.4 268.1, 215.2 264 M202.5 275.8 C204.3 269.2, 206.6 265.4, 213.5 265.1 M214 266 C214 266, 214 266, 214 266 M214 266 C214 266, 214 266, 214 266"/><text class="sk-t" x="286" y="292.8" font-size="20" text-anchor="middle">2220</text><path class="sk-l3" d="M372.4 284.5 C388.5 269.5, 399.3 257.7, 433.8 217 M374.4 285 C386.1 271.6, 399.4 257.2, 435 215.6"/><path class="sk-l3" d="M434.6 216.6 C433.3 219.1, 432.4 221.3, 432.2 228.5 M434.3 216.1 C433.1 218.9, 432.7 221.8, 431.6 228.6"/><path class="sk-l3" d="M434.1 216.2 C432 216.9, 428.9 217.9, 421 220.8 M433.6 215.8 C431.1 216.9, 427.9 218.4, 421.6 219.8"/><path class="sk-l0" d="M135.1 215.5 C146.7 239.4, 161.1 265, 195.4 336.1 M135.3 216.9 C153.6 248.6, 169.6 282.3, 196.2 337"/><path class="sk-l0" d="M195.2 335.4 C194 334.1, 191 333.7, 185.3 328.4 M195.9 336 C192.6 333.5, 189.8 331.5, 185.3 329.3"/><path class="sk-l0" d="M196.3 336.6 C195.5 332.6, 196.3 331.4, 197.7 323.4 M196 335.8 C196.7 332.3, 196.5 327.9, 196.6 323.2"/><path class="sk-f0" d="M214 316L358 316Q370 316 370 328L370 344Q370 356 358 356L214 356Q202 356 202 344L202 328Q202 316 214 316Z"/><path class="sk-l0 sk-dash" d="M213.7 316.5 C242.8 317.5, 273.1 318.2, 357 315.2 M214.5 316.7 C263.3 316.9, 312.7 315.7, 357.4 316.1 M358 316 C363.9 317.8, 371.1 318.2, 371.5 329.5 M358.1 316.9 C365.7 313.7, 372.2 317.5, 372.3 327 M368.5 329.2 C370.3 334.5, 370.8 337.7, 370.9 344.9 M370.7 328 C370.8 332.5, 370.2 338.5, 370.5 344 M370 344 C368.1 353.3, 366 357.5, 356.9 357.5 M370.7 345.9 C370.6 349.8, 368 357.9, 356 358.4 M358 357 C321.7 358, 288.3 359.1, 216 357.9 M358.4 356.5 C311.3 355.1, 265.1 355.7, 214.6 356.2 M214 356 C205.6 356.5, 203 352.3, 200.6 345.6 M214.3 356.9 C207.3 354.2, 200.2 350.6, 200.9 343.8 M203.6 345.2 C200.3 340.1, 200.3 333.8, 203 326.3 M201.6 344.2 C201.9 339.7, 202.3 336.5, 201.9 327.8 M202 328 C200.5 320.3, 204.7 314.3, 214.3 314.2 M201.1 329.6 C203.3 321, 204.9 313.7, 212.6 314.3 M214 316 C214 316, 214 316, 214 316 M214 316 C214 316, 214 316, 214 316"/><text class="sk-t" x="286" y="342.6" font-size="19.5" text-anchor="middle">no answer</text><path class="sk-l0" d="M134.4 215.3 C151.2 251.1, 160.2 282.7, 196.3 387.8 M136.9 215.9 C156.8 278.5, 178.6 340.2, 195.9 385.9"/><path class="sk-l0" d="M196.6 385.4 C193.7 384.2, 192 382.1, 186.6 377.7 M195.7 385.7 C191.8 383.1, 188.7 379.8, 186.1 377.6"/><path class="sk-l0" d="M196.1 386.5 C196.8 382.9, 197.6 380.4, 198.1 372.7 M195.8 386.2 C196.9 383.5, 197.2 380.6, 198.9 373"/><path class="sk-f3" d="M214 366L358 366Q370 366 370 378L370 394Q370 406 358 406L214 406Q202 406 202 394L202 378Q202 366 214 366Z"/><path class="sk-l3" d="M213.1 366.3 C241.3 366.6, 270.7 363.5, 357.9 366.9 M213.9 365.7 C246.5 366.6, 277.8 367.3, 357.1 365 M358 366 C365.9 365.7, 367.8 368.6, 368.7 379.8 M359.2 365.9 C366.3 365.6, 370.3 371.6, 369 378.9 M369.5 377.6 C370.7 382.6, 370 386.2, 369.2 394.9 M370.3 378.5 C369.4 382.4, 369.4 388, 369.7 394.4 M370 394 C371.7 401.3, 364.2 407.4, 357.4 406.2 M370.2 391.8 C370 401.3, 366.6 404.1, 359.7 405.6 M356.2 406.1 C309.3 405.9, 264 403.5, 216 405.5 M358.2 406.5 C321.1 404.6, 282.9 406.1, 213 406.7 M214 406 C207.8 407.5, 202.9 400.2, 200.3 393.5 M214.6 407.2 C204 406.2, 204 399.8, 201.5 394.5 M200.3 395.5 C201.3 387, 201.6 381.2, 200.7 377.9 M202.1 394.4 C201.3 390.3, 201.5 384.9, 202.3 378.8 M202 378 C202.1 368.1, 204.4 367.1, 212.5 367.4 M202.8 376.8 C202.7 371.4, 208.3 364.2, 216.3 365.3 M214 366 C214 366, 214 366, 214 366 M214 366 C214 366, 214 366, 214 366"/><text class="sk-t" x="286" y="392.8" font-size="20" text-anchor="middle">2220</text><path class="sk-l3" d="M371.8 385.2 C387.9 353.1, 400.1 317.1, 435.2 215.1 M374.2 387.1 C386.4 344.7, 402 302.9, 433.5 217"/><path class="sk-l3" d="M434.3 215.3 C433.7 218.6, 435.8 220.9, 436 229.4 M434.2 216.1 C435 219.3, 435.1 222.5, 436.6 229"/><path class="sk-l3" d="M433.9 216.5 C431.9 217.4, 429.7 219.2, 423.8 224.3 M434.4 215.8 C431.3 218.2, 428.4 221, 424.1 224.4"/><path class="sk-f3" d="M452 162L578 162Q590 162 590 174L590 258Q590 270 578 270L452 270Q440 270 440 258L440 174Q440 162 452 162Z"/><path class="sk-l3 sk-hatch" d="M442.9 165.1 C442.9 165.1, 442.9 165.1, 442.9 165.1 M442.9 165.1 C442.9 165.1, 442.9 165.1, 442.9 165.1 M443.2 179.5 C447.4 175.3, 450.3 172.8, 454 163.9 M443.3 179.4 C446.8 174.1, 451.9 168.7, 455.1 165.8 M440.9 193.1 C451.6 184.2, 458.4 176.7, 467.5 163.7 M441.9 192.2 C449.7 184, 456.8 175.6, 465.9 164.9 M443.6 205.6 C449.3 196.6, 456.1 189.7, 478.2 165.1 M443.3 206.9 C452 197.1, 462 185.6, 479.3 164.3 M443.1 220.5 C450.6 207, 462.3 196.7, 492.2 166.2 M442.5 219.5 C459.6 201.8, 474.6 181.7, 490.8 164.9 M441.5 232.2 C464.7 211.5, 486.9 183.4, 504 164.6 M442.9 233.4 C456.2 217.1, 469.8 201.4, 502.9 164.6 M445.2 245.2 C467.5 217.8, 494.4 189.1, 514.4 166.9 M443.1 248 C462.3 223.9, 483.3 199.5, 515.1 165.5 M442.2 262.2 C467.5 235.2, 490.9 207.8, 528.2 163.6 M443.8 261.3 C463.1 238.1, 483 215.4, 526.4 165.8 M450.5 265.4 C474.9 237.3, 506 205.2, 540.2 165.8 M450 268.3 C473.1 239.5, 498.8 212.2, 539.1 165.1 M461.1 266.1 C496.5 226.5, 530 183.3, 552.6 165.3 M461.2 266.6 C490.8 234.9, 518.8 202.7, 550.5 164.2 M473.2 265.8 C495.3 246.9, 513.7 220, 560.7 167 M473.2 267.5 C503.8 231, 535.1 196.6, 562.8 165.5 M487.7 268.9 C508.6 241.6, 536.1 210.4, 572.9 163.6 M486.1 266.4 C505.4 244.7, 524.6 219.2, 573.4 165.9 M496.9 268.2 C516.2 246.3, 536.2 226.9, 584.6 162.9 M498 267.5 C521.2 237.7, 547.8 209.3, 585.7 165.3 M510.8 266.6 C532.7 241, 554.5 216.3, 587 175.7 M510.3 265.7 C529.2 241.7, 548.9 219.8, 586.1 178.2 M520.5 265.5 C545.2 238.6, 568.9 211.2, 585.4 192.1 M519.9 267.3 C545.9 240, 569.9 213, 586.7 190.8 M531.8 266.1 C554 246.2, 573.8 221.5, 585.7 205.1 M533.3 266.9 C555.4 243.2, 575.5 218.1, 587.4 204.9 M543 265.6 C563.8 250.6, 577.3 229.1, 588.7 218.5 M545.1 267.2 C560.6 248.3, 578.3 229.4, 587.3 217.8 M556.4 267.6 C564.6 258, 569.6 250.4, 589.3 230.2 M556.1 267.1 C567.8 253.1, 578.7 240.5, 587.4 233.1 M568.3 265.2 C576.2 259.2, 582.5 253.1, 585.4 245.9 M568.6 266.7 C575.3 259, 580.5 254.4, 587.2 245.7 M581.7 267.4 C581.7 265.3, 583.2 264.7, 587.4 259.6 M581.5 266.9 C582.5 265.3, 583.4 263.6, 587 259.7"/><path class="sk-l3" d="M453.6 161 C476.2 162.6, 500.6 161.1, 580.1 162.9 M451.6 162 C493 159.6, 536.2 161.6, 577.2 161.9 M578 162 C586.2 163.6, 589.2 164.1, 590.6 173 M579.3 160.8 C588.4 160.1, 591.7 167.7, 591.3 176.1 M590.9 172 C588.4 196.4, 591.1 219.1, 589.6 258.9 M591 173.3 C590.9 199.1, 589.6 223, 589.4 258.1 M590 258 C588.6 266, 586.4 269.1, 578 270.8 M589.5 258.5 C591.7 268.3, 587.4 268.5, 575.5 271.2 M577.3 270.1 C546.1 272.6, 515.8 270.3, 454 271.9 M577.3 270.4 C548.1 271.2, 518.7 270.4, 452.8 269.1 M452 270 C444.1 270.6, 440.7 264.8, 441.2 259.3 M453.9 271.5 C444.1 271.3, 441.6 267.9, 441.5 256.8 M441.7 257 C438.3 225, 440.3 194.4, 440.2 171.9 M439.3 257.3 C440.2 239.2, 441.1 218.6, 440.4 174.9 M440 174 C437.8 166.9, 443.1 162.3, 450.5 164.2 M438.5 173.6 C440 166.5, 442.9 163.3, 451.5 160 M452 162 C452 162, 452 162, 452 162 M452 162 C452 162, 452 162, 452 162"/><text class="sk-t sk-b" x="515" y="197.2" font-size="20" text-anchor="middle">the vote</text><text class="sk-t" x="515" y="222.8" font-size="20" text-anchor="middle">2220</text><text class="sk-t sk-cq" x="515" y="248.4" font-size="19.5" text-anchor="middle">4 votes</text><text class="sk-t sk-b" x="300" y="446" font-size="20" text-anchor="middle">pass@1 = 4/8, and the vote is still right.</text></svg><figcaption>In short: the distilled model answered one question eight times. Four samples said 2220 and four gave no answer, so pass@1 is 4/8 and the vote is still right.</figcaption></figure>

The base model is right in 7 of 8 samples, with 196 to 589 tokens each. One sample said 210, a multiple of 30 with a 1 in it. Its vote is 7 to 1 for 2220.

### How sure is a score from eight samples?

Pass@1 is an estimate of the model's true chance $$q$$ of a right answer, and eight samples are few. How far can the estimate be off by luck? One sample is 1 with probability $$q$$ and 0 with probability $$1 - q$$. Its mean is $$q$$. Its variance is the mean of the square minus the square of the mean. The square of 0 or 1 is the number itself, so this is $$q - q^2 = q(1 - q)$$.

The variances of independent samples add up, so the sum of $$k$$ samples has variance $$k\, q(1 - q)$$. Dividing by $$k$$ divides a variance by $$k^2$$. The square root of the result is the typical error, the **standard error**:

$$
\text{SE} = \sqrt{\frac{q\,(1 - q)}{k}}
$$

We do not know $$q$$, so we put in the measured score. The distilled model has $$\sqrt{0.5 \times 0.5 / 8} = 0.18$$, and the base model has $$\sqrt{0.875 \times 0.125 / 8} = 0.12$$. So 0.500 against 0.875 on one question is a hint, not a proof. Four times as many samples only halve the error. This is why the paper samples up to 64 answers on its smallest test sets.

<figure class="fig"><svg viewBox="0 0 760 486" role="img" aria-label="Two groups of eight bars, the lengths of eight sampled answers from the distilled model and from the base model on the same MATH-500 problem, each marked right or wrong."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-title" x="20.0" y="24.0" text-anchor="start">Eight samples per model on one MATH-500 problem</text><text class="t-strong" x="20.0" y="54.0" text-anchor="start">distilled 1.5B: pass@1 = 0.500, majority answer 2220</text><text class="t-tick" x="20.0" y="79.0" text-anchor="start">sample 0</text><g class="mark"><title>distilled 1.5B sample 0: 6144 tokens, answer None</title><path class="s4" d="M90,67H506.0Q510.0,67 510.0,71V79Q510.0,83 506.0,83H90Z"/></g><text class="t-tick" x="516.0" y="80.0" text-anchor="start">6,144 tokens, still thinking at the limit</text><text class="t-tick" x="20.0" y="101.0" text-anchor="start">sample 1</text><g class="mark"><title>distilled 1.5B sample 1: 6144 tokens, answer None</title><path class="s4" d="M90,89H506.0Q510.0,89 510.0,93V101Q510.0,105 506.0,105H90Z"/></g><text class="t-tick" x="516.0" y="102.0" text-anchor="start">6,144 tokens, still thinking at the limit</text><text class="t-tick" x="20.0" y="123.0" text-anchor="start">sample 2</text><g class="mark"><title>distilled 1.5B sample 2: 5197 tokens, answer 2220</title><path class="s1" d="M90,111H441.263671875Q445.263671875,111 445.263671875,115V123Q445.263671875,127 441.263671875,127H90Z"/></g><text class="t-tick" x="451.3" y="124.0" text-anchor="start">5,197 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="145.0" text-anchor="start">sample 3</text><g class="mark"><title>distilled 1.5B sample 3: 6144 tokens, answer None</title><path class="s4" d="M90,133H506.0Q510.0,133 510.0,137V145Q510.0,149 506.0,149H90Z"/></g><text class="t-tick" x="516.0" y="146.0" text-anchor="start">6,144 tokens, still thinking at the limit</text><text class="t-tick" x="20.0" y="167.0" text-anchor="start">sample 4</text><g class="mark"><title>distilled 1.5B sample 4: 3465 tokens, answer 2220</title><path class="s1" d="M90,155H322.865234375Q326.865234375,155 326.865234375,159V167Q326.865234375,171 322.865234375,171H90Z"/></g><text class="t-tick" x="332.9" y="168.0" text-anchor="start">3,465 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="189.0" text-anchor="start">sample 5</text><g class="mark"><title>distilled 1.5B sample 5: 2202 tokens, answer 2220</title><path class="s1" d="M90,177H236.52734375Q240.52734375,177 240.52734375,181V189Q240.52734375,193 236.52734375,193H90Z"/></g><text class="t-tick" x="246.5" y="190.0" text-anchor="start">2,202 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="211.0" text-anchor="start">sample 6</text><g class="mark"><title>distilled 1.5B sample 6: 6144 tokens, answer None</title><path class="s4" d="M90,199H506.0Q510.0,199 510.0,203V211Q510.0,215 506.0,215H90Z"/></g><text class="t-tick" x="516.0" y="212.0" text-anchor="start">6,144 tokens, still thinking at the limit</text><text class="t-tick" x="20.0" y="233.0" text-anchor="start">sample 7</text><g class="mark"><title>distilled 1.5B sample 7: 3624 tokens, answer 2220</title><path class="s1" d="M90,221H333.734375Q337.734375,221 337.734375,225V233Q337.734375,237 333.734375,237H90Z"/></g><text class="t-tick" x="343.7" y="234.0" text-anchor="start">3,624 tokens, answer 2220, right</text><text class="t-strong" x="20.0" y="266.0" text-anchor="start">base 1.5B: pass@1 = 0.875, majority answer 2220</text><text class="t-tick" x="20.0" y="291.0" text-anchor="start">sample 0</text><g class="mark"><title>base 1.5B sample 0: 410 tokens, answer 2220</title><path class="s1" d="M90,279H114.02734375Q118.02734375,279 118.02734375,283V291Q118.02734375,295 114.02734375,295H90Z"/></g><text class="t-tick" x="124.0" y="292.0" text-anchor="start">410 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="313.0" text-anchor="start">sample 1</text><g class="mark"><title>base 1.5B sample 1: 421 tokens, answer 2220</title><path class="s1" d="M90,301H114.779296875Q118.779296875,301 118.779296875,305V313Q118.779296875,317 114.779296875,317H90Z"/></g><text class="t-tick" x="124.8" y="314.0" text-anchor="start">421 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="335.0" text-anchor="start">sample 2</text><g class="mark"><title>base 1.5B sample 2: 501 tokens, answer 2220</title><path class="s1" d="M90,323H120.248046875Q124.248046875,323 124.248046875,327V335Q124.248046875,339 120.248046875,339H90Z"/></g><text class="t-tick" x="130.2" y="336.0" text-anchor="start">501 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="357.0" text-anchor="start">sample 3</text><g class="mark"><title>base 1.5B sample 3: 486 tokens, answer 210</title><path class="s4" d="M90,345H119.22265625Q123.22265625,345 123.22265625,349V357Q123.22265625,361 119.22265625,361H90Z"/></g><text class="t-tick" x="129.2" y="358.0" text-anchor="start">486 tokens, answer 210, wrong</text><text class="t-tick" x="20.0" y="379.0" text-anchor="start">sample 4</text><g class="mark"><title>base 1.5B sample 4: 196 tokens, answer 2220</title><path class="s1" d="M90,367H99.3984375Q103.3984375,367 103.3984375,371V379Q103.3984375,383 99.3984375,383H90Z"/></g><text class="t-tick" x="109.4" y="380.0" text-anchor="start">196 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="401.0" text-anchor="start">sample 5</text><g class="mark"><title>base 1.5B sample 5: 461 tokens, answer 2220</title><path class="s1" d="M90,389H117.513671875Q121.513671875,389 121.513671875,393V401Q121.513671875,405 117.513671875,405H90Z"/></g><text class="t-tick" x="127.5" y="402.0" text-anchor="start">461 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="423.0" text-anchor="start">sample 6</text><g class="mark"><title>base 1.5B sample 6: 371 tokens, answer 2220</title><path class="s1" d="M90,411H111.361328125Q115.361328125,411 115.361328125,415V423Q115.361328125,427 111.361328125,427H90Z"/></g><text class="t-tick" x="121.4" y="424.0" text-anchor="start">371 tokens, answer 2220, right</text><text class="t-tick" x="20.0" y="445.0" text-anchor="start">sample 7</text><g class="mark"><title>base 1.5B sample 7: 589 tokens, answer 2220</title><path class="s1" d="M90,433H126.263671875Q130.263671875,433 130.263671875,437V445Q130.263671875,449 126.263671875,449H90Z"/></g><text class="t-tick" x="136.3" y="446.0" text-anchor="start">589 tokens, answer 2220, right</text><text class="t-muted" x="20.0" y="474.0" text-anchor="start">Bar length = new tokens (the scale ends at 6,144). Right answers use the first colour.</text></svg><figcaption>The eight samples of each model on one MATH-500 problem, from our run. The distilled model's bars are long: four samples finish with the right answer and four reach the 6,144-token limit. The base model's bars are short, and seven of eight are right.</figcaption></figure>

So, on our laptop and with these limits, the base model did as well or better on both questions. This does not contradict the paper. Table 5 gives the distilled 1.5B model 83.9% on MATH-500, with up to 32,768 tokens per answer. Our 6,144 tokens cut half of its answers.

In this run, the smallest student wrote in a long, careful style like R1's, and it often checked too long. The prompts, the weights and the token limits all differ, so the run cannot say what produced the style. Test-time scaling is not free. It can buy accuracy with tokens, and a small model does not always know when to stop. [Part 6](r1-distilled-models-tested.md) reads the paper's full table of the students, and runs this student and its base model on 16 MATH-500 problems. Part 7 reads the scoring rules in detail.

## Contributions {§1.1}

> [!PAPER] · §1.1 · page 4
> [![The first contribution, with directly apply RL to the base model, explore chain-of-thought (CoT), self-verification, reflection, and generating long CoTs, and incentivized purely through RL, without the need for SFT highlighted](/img/papers/deepseek-r1/p1-contrib-zero.png)](/img/papers/deepseek-r1/p1-contrib-zero.png)
>
> **What it says:** "We directly apply RL to the base model without relying on supervised fine-tuning (SFT) as a preliminary step. This approach allows the model to explore chain-of-thought (CoT) [...]. DeepSeek-R1-Zero demonstrates capabilities such as self-verification, reflection, and generating long CoTs [...]. Notably, it is the first open research to validate that reasoning capabilities of LLMs can be incentivized purely through RL, without the need for SFT."
>
> **What it means:**
>
> "Explore" is the right verb for RL. The model writes many different chains of thought; the reward tells it which ones led somewhere. Over thousands of steps, RL pushes toward the styles that earn more reward. **Self-verification** means checking a result, for example by putting the answer back into the equation. **Reflection** means going back to an earlier step and judging it again.
>
> Read "first open research" with care. The claim is not that nobody had done this. OpenAI may have done something similar for o1, but it published no method. The claim is that this is the first open evidence that RL without SFT first can strengthen reasoning. With open weights, anyone can test how the models behave. The weights alone cannot prove how they were trained; that needs new training runs.

> [!PAPER] · §1.1 · page 4
> [![The second contribution, with two RL stages, two SFT stages and seed highlighted](/img/papers/deepseek-r1/p1-contrib-pipeline.png)](/img/papers/deepseek-r1/p1-contrib-pipeline.png)
>
> **What it says:** "The pipeline incorporates two RL stages aimed at discovering improved reasoning patterns and aligning with human preferences, as well as two SFT stages that serve as the seed for the model's reasoning and non-reasoning capabilities."
>
> **What it means:**
>
> This sentence gives each stage a job. The two SFT stages are "seeds": they plant a behaviour. The first plants a readable reasoning style; the second plants general skills such as writing and answering facts. The two RL stages make the plants grow. The first finds better reasoning; the second makes the model helpful and safe for people.
>
> A rule of thumb hides here. SFT is good at teaching a format and a style quickly, because the model sees the target directly. RL is good at improving a skill past the level of the examples, because it rewards results, not imitation. R1 alternates the two to use both strengths.

> [!PAPER] · §1.1 · page 4
> [![The first distillation contribution, with reasoning patterns of larger models can be distilled into smaller models and better performance compared to the reasoning patterns discovered through RL on small models highlighted](/img/papers/deepseek-r1/p1-contrib-distill-1.png)](/img/papers/deepseek-r1/p1-contrib-distill-1.png)
>
> **What it says:** "the reasoning patterns of larger models can be distilled into smaller models, resulting in better performance compared to the reasoning patterns discovered through RL on small models."
>
> **What it means:**
>
> This is the practical lesson for anyone without a giant model. If you want a small reasoning model, first try to fine-tune it on a strong reasoner's outputs. In the paper's test this beat large-scale RL on the small model.
>
> RL on a small model is not useless. In the later version, Qwen2-Math-7B gets 22.3% on AIME after about 10,000 RL steps. Its separately trained instruct version gets 7.9%. The paper adds that RL on top of the distilled model gives more gains (§3.2), but it leaves that step to others.

> [!PAPER] · §1.1 · page 4
> [![The second distillation contribution, with 55.5% on AIME 2024, 72.6% on AIME 2024, 94.3% on MATH-500, 57.2% on LiveCodeBench, comparable to o1-mini and the sizes 1.5B to 70B highlighted](/img/papers/deepseek-r1/p1-contrib-distill-2.png)](/img/papers/deepseek-r1/p1-contrib-distill-2.png)
>
> **What it says:** "DeepSeek-R1-Distill-Qwen-7B achieves 55.5% on AIME 2024, surpassing QwQ-32B-Preview. Additionally, DeepSeek-R1-Distill-Qwen-32B scores 72.6% on AIME 2024, 94.3% on MATH-500, and 57.2% on LiveCodeBench. [...] We open-source distilled 1.5B, 7B, 8B, 14B, 32B, and 70B checkpoints based on Qwen2.5 and Llama3 series".
>
> **What it means:**
>
> Put the 32B student next to the final R1. On AIME, DeepSeek-R1 gets 79.8% and the 32B student gets 72.6%, with about one twentieth of the parameters. The stage-2 model that wrote its reasoning examples is not the final R1. It [scored 74.0%](part-5-the-r1-pipeline.md#better-than-r1-zero) in the later paper. **LiveCodeBench** is a set of programming problems from recent contests, here from August 2024 to January 2025. So the model is less likely to have seen them in training.
>
> Our 1.5B model is the smallest of the six. Table 5 gives it 28.9% pass@1 on AIME and 83.9% on MATH-500. That is weak against R1, but higher than GPT-4o on both (9.3% and 74.6%).

## Summary of evaluation results {§1.2}

> [!PAPER] · §1.2 · page 4
> [![The reasoning results, with 79.8% Pass@1 on AIME 2024, 97.3%, 2,029 Elo rating on Codeforces, 96.3% human participants and slightly better than highlighted](/img/papers/deepseek-r1/p1-results-reasoning.png)](/img/papers/deepseek-r1/p1-results-reasoning.png)
>
> **What it says:** "DeepSeek-R1 achieves a score of 79.8% Pass@1 on AIME 2024, slightly surpassing OpenAI-o1-1217. On MATH-500, it attains an impressive score of 97.3% [...] it achieves 2,029 Elo rating on Codeforces outperforming 96.3% human participants in the competition. For engineering-related tasks, DeepSeek-R1 performs slightly better than DeepSeek-V3".
>
> **What it means:**
>
> An **Elo rating** is a skill number from chess, also used by Codeforces. A player who beats strong players gains many points, and one who loses to weak players drops many. A rating of 2,029 puts R1 above 96.3% of the human contest players. These are people who choose to do programming contests, not average programmers.
>
> What does a gap in rating mean? The Elo model turns the ratings $$R_A$$ and $$R_B$$ of two players into the chance that A does better than B: $$P = 1 / (1 + 10^{-(R_A - R_B)/400})$$. It is the sigmoid of the [reward model](r1-rlhf-and-ppo.md#from-a-ranking-to-a-loss) with other units, and the 400 is a convention. Equal ratings give one half, and a lead of 400 gives $$10/11 = 0.91$$.
>
> Table 4 has o1-1217 at 2,061, V3 at 1,134 and R1 at 2,029. By this model, R1 would do better than V3 in 99.4% of contests and better than o1 in 45.4%. That is our reading of the ratings, not a match that anybody played.
>
> The last sentence is honest. On engineering tasks, such as fixing bugs in a real code base, R1 is only "slightly better" than V3. Contest problems are short and have tests that a program can run quickly. Real software tasks are long and slow to check, so RL had little data there.

> [!PAPER] · §1.2 · page 4
> [![The knowledge results, with 90.8% on MMLU, 84.0% on MMLU-Pro, and 71.5% on GPQA Diamond, slightly below that of OpenAI-o1-1217, and SimpleQA highlighted](/img/papers/deepseek-r1/p1-results-knowledge.png)](/img/papers/deepseek-r1/p1-results-knowledge.png)
>
> **What it says:** DeepSeek-R1 scores "90.8% on MMLU, 84.0% on MMLU-Pro, and 71.5% on GPQA Diamond. While its performance is slightly below that of OpenAI-o1-1217 on these benchmarks, DeepSeek-R1 surpasses other closed-source models". On "the factual benchmark SimpleQA, DeepSeek-R1 outperforms DeepSeek-V3".
>
> **What it means:**
>
> Knowledge tests ask what the model knows, not only how well it thinks. Most knowledge comes from pre-training, so post-training should change these scores less. It still helps: R1 beats V3 on all three. The authors say that the gain comes mainly from science and maths questions (§3.1). Table 4 has only the totals, so we cannot check this. It also has no MMLU-Pro score for o1-1217.
>
> **SimpleQA** asks short factual questions, such as a date or a name. R1 gets 30.1% and V3 gets 24.9% (Table 4). Here R1 is behind o1-1217, which gets 47.0% in the paper's table. [OpenAI's own table](https://openai.com/index/o1-and-new-tools-for-developers/) for that version has 42.6%. Thinking longer does not help much if a fact was never learned.

> [!PAPER] · §1.2 · page 5
> [![The other results, with 87.6% on AlpacaEval 2.0, 92.3% on ArenaHard and long-context understanding highlighted](/img/papers/deepseek-r1/p1-results-others.png)](/img/papers/deepseek-r1/p1-results-others.png)
>
> **What it says:** "It achieves an impressive length-controlled win-rate of 87.6% on AlpacaEval 2.0 and a win-rate of 92.3% on ArenaHard [...]. Additionally, DeepSeek-R1 demonstrates outstanding performance on tasks requiring long-context understanding".
>
> **What it means:**
>
> **AlpacaEval 2.0** and **ArenaHard** mix open requests with questions that have a right answer, such as a small equation to solve. What sets them apart is the scoring: there is no answer key. A strong judge model, GPT-4-Turbo, compares the model's answer with a fixed reference answer and picks the better one. The **win rate** is, roughly, the share of comparisons that the model wins. Both tests estimate it with a statistical model and not with a plain count.
>
> "Length-controlled" corrects for a known bias: judges like long answers. It asks what the win rate would be if both answers had [the same length](https://arxiv.org/abs/2404.04475).
>
> These scores show that reasoning training did not make R1 a narrow maths machine. The last RL stage, on prompts of all kinds, kept it a good general assistant. [Part 7](r1-pass-at-k-voting-and-table-4.md#deepseek-r1-evaluation) reads all of Table 4.

> [!TAKEAWAYS] Key takeaways
> - **Our run:** the released 1.5B student caught its own mistake ("That can't be right because she only has 16 eggs a day"). It also overthought: 1,907 thinking tokens on a two-step problem, and 4 of 8 MATH-500 samples still thinking at 6,144 tokens.
> - **Pass@1 and the vote, by code:** the student's pass@1 was 4/8 = 0.500, but its majority answer, 2220, was right. The base model got 7/8 in 196 to 589 tokens each.
> - **Two methods agree:** our temperature and top-p match the transformers warpers to 6.0e-08, and our greedy loop writes the same 128 tokens as model.generate.
> - **Temperature divides every gap between two logits**, and top-p cuts the tail that is left. The paper uses 0.6 and 0.95.
> - **Eight samples give a rough score.** The typical error is 0.18 when the score is 0.5.
> - **What the authors claim as new:** the first open evidence that RL, without SFT first, can strengthen reasoning. They add a pipeline of four stages and six distilled models.
> - **The results in one line:** on maths and contest code, R1 is about level with the scores that OpenAI reports for o1-1217. On knowledge tests it is a little behind. On software engineering it is only slightly better than V3.

**Next, in [Part 2](part-2-grpo.md):** §2.1 and §2.2.1, the RL algorithm. Part 2 reads Equations 1 to 3 of GRPO term by term, writes the objective from scratch in Python, and checks it against a library.

<details>
<summary>Run it yourself</summary>

The script behind this part is [`code/papers/deepseek-r1/r1_part1.py`](https://github.com/ishwar6/ishwar-books/blob/main/code/papers/deepseek-r1/r1_part1.py). It needs `common.py` from the same folder, so clone the repository, as below. It loads both 1.5B models and runs every step above. The limits are 128 new tokens for the greedy check and 2,048 for the distilled model's GSM8K samples. The base model gets 1,024, and the distilled model's MATH-500 samples get 6,144.

It uses float32, seed 0, and the Apple laptop GPU (`mps`), or the CPU. The longest step, 8 samples of up to 6,144 tokens, took 701 s. The numbers are saved in `results/r1_part1.json`.

```bash
git clone https://github.com/ishwar6/ishwar-books
cd ishwar-books/code/papers/deepseek-r1
pip install torch transformers datasets math-verify
python r1_part1.py     # downloads DeepSeek-R1-Distill-Qwen-1.5B and Qwen2.5-Math-1.5B (about 3.5 GB and 3.1 GB)
```

<figure><img src="/img/papers/deepseek-r1/r1_part1-run.png" alt="Terminal output of r1_part1.py: the two models, the sampling table, the greedy check and the start of the distilled model's thinking" loading="lazy" /><figcaption>The first lines of the output of r1_part1.py, as it ran for this article.</figcaption></figure>

</details>

> [!TIP] Try it
> Score a group of answers with the two reward rules and work one GRPO update by hand. Then replay our training run, step by step: [the interactive demo](/papers/deepseek-r1/demo).

## The paper and the code

[DeepSeek-R1, version 1, the one we read](https://arxiv.org/abs/2501.12948v1) · [the later, longer version 2](https://arxiv.org/abs/2501.12948v2) · [official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [our scripts for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)

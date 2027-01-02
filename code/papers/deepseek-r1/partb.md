---
title: "The Road to R1"
label: Background
description: "How a language model learns, how writing its steps helps it, and how it can learn from a score alone. Each idea with its equation and a small run you can check."
covers: "Radford et al. 2018, Wei et al. 2022, Wang et al. 2022, Williams 1992, Schulman et al. 2017 (§2.1)"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, rlhf, ppo, chain-of-thought, history]
---

The R1 paper introduces the algorithm, the rewards and the training template of R1-Zero in just two pages (5 and 6). Those pages assume that you know several earlier ideas. Our two background pages teach them in class order. Each main idea comes with its equation, and most come with a small run that you can check. This page goes from the first training loss to reinforcement learning. [The second page](r1-rlhf-and-ppo.md) goes from human feedback to the question that R1 asks.

The story has one question. A language model can write fluent text. How do you make it *think* before it answers, and how do you train that skill when nobody can show it good thinking?

{{FIG:pb_timeline|From 2017 to 2025. Training methods (PPO, GPT-1, InstructGPT) give the machinery. Chain of thought, voting, process rewards and o1 show that thinking helps. DeepSeek's own pieces (GRPO, V3) come last, and R1 puts them together.}}

## How a language model learns

Every model on this page starts the same way. It reads a huge amount of text and learns one main skill: guess the next token. A **token** is a piece of text with a number: a word, a part of a word, a punctuation mark or a space. GPT-1 wrote this down in 2018, and this loss is still the core of pre-training. (DeepSeek-V3 adds a second loss, for the token after the next one.)

> [!PAPER] Radford et al. (2018), GPT-1 · §3.1 · page 3
> [![The GPT-1 pre-training objective: the sum over positions of the log probability of each token given the k tokens before it](/img/papers/deepseek-r1/pb-gpt1-loss.png)](/img/papers/deepseek-r1/pb-gpt1-loss.png)
>
> **What it says:** "we use a standard language modeling objective to maximize the following likelihood": $$L_1(\mathcal{U}) = \sum_i \log P(u_i \mid u_{i-k}, \dots, u_{i-1}; \Theta)$$, "where k is the size of the context window".
>
> **What it means:**
>
> Cover a sentence with a card and slide the card one token to the right at a time. At each stop, the model says how likely each possible next token is. Then you show the real token, and the model scores the log of the probability that it gave to that token. Training changes the weights $$\Theta$$ to raise the total score.
>
> Nobody labels anything: the text is its own answer key. The result continues text very well, but nothing in this loss asks it to follow instructions.

We usually write the same idea as a loss that goes *down*, the **cross-entropy**. For a text of $$T$$ tokens:

$$
\mathcal{L} = -\frac{1}{T-1}\sum_{t=1}^{T-1} \log p_\theta(x_{t+1} \mid x_1, \dots, x_t)
$$

Read it from the right. $$p_\theta(x_{t+1} \mid x_1, \dots, x_t)$$ is the probability that the model, with weights $$\theta$$, gives to the token that really came next. The log of a probability is never above 0, so the minus sign makes each term 0 or more, and we take the mean. A perfect guess costs $$-\log 1 = 0$$.

A tiny example by hand. Say the model gives the three right tokens the probabilities 0.5, 0.25 and 0.9. The costs are $$-\log 0.5 = 0.693$$, $$-\log 0.25 = 1.386$$ and $$-\log 0.9 = 0.105$$. The loss is their mean, 0.728. The unsure middle guess costs the most.

This is GPT-1's Equation 1 with three changes. The minus sign turns "maximize" into "minimize". The mean replaces the sum, so that texts of different lengths can be compared. And we assume that the whole text fits in the context window.

{{FIG:rkb_cards|In short: cover the text, guess the next token (here, each token is a whole word), and pay for the surprise. The bars are drawn to scale: a share of 0.9 costs 0.105, and a share of 0.25 costs 1.386.}}

### Where the logarithm comes from

The loss is not an arbitrary score. It follows from one wish: the model should give the real text a high probability. The chain rule of probability splits the probability of a text into one factor for each token, given the tokens before it. The first token $$x_1$$ has nothing before it, so we take it as given:

$$
p_\theta(x_2, \dots, x_T \mid x_1) = \prod_{t=1}^{T-1} p_\theta(x_{t+1} \mid x_1, \dots, x_t)
$$

The sign $$\prod$$ means "multiply all of these". For the three guesses above, the product is $$0.5 \times 0.25 \times 0.9 = 0.1125$$. Now make three moves.

1. **Take the log.** A log turns a product into a sum. It also grows whenever its input grows, so the weights that are best for the log are best for the product. Here $$\log 0.1125 = -2.185$$, which is $$-0.693 - 1.386 - 0.105$$, up to rounding.
2. **Change the sign.** Training code makes a number small, so we minimize $$2.185$$ in place of maximizing $$-2.185$$.
3. **Divide by the number of guesses.** $$2.185 / 3 = 0.728$$, the loss. For a given text this is a fixed number, so it does not change which weights are best.

The log also saves the arithmetic. For 1,000 guesses at 0.5 each, the product is about $$10^{-301}$$, which a 32-bit number stores as 0. The sum of the logs is only $$-693$$.

> [!DEFINITION] Base model
> A model after pre-training only. It continues any text, but it was not taught to answer questions. R1 starts from DeepSeek-V3-Base, a base model.

### The loss in code

The model gives every position a list of raw scores, one for each token of its vocabulary. These scores are the **logits**, and a **softmax** turns them into probabilities. For the scores $$z_1, \dots, z_V$$, the probability of token $$j$$ and its cost are:

$$
p_j = \frac{e^{z_j}}{\sum_{i=1}^{V} e^{z_i}}, \qquad -\log p_j = \log \sum_{i=1}^{V} e^{z_i} - z_j
$$

The exponential makes every score positive, and the division makes them add up to 1. Two tokens with the scores 0 and $$\log 2$$ get $$1/3$$ and $$2/3$$, so the second one costs 0.405. All logs here are natural logs. If you subtract the same number from every score, nothing changes. The code subtracts the largest one, so that the exponentials stay small.

Our **Method 1** writes the loss out: shift by one position, take the log-softmax by hand, and pick the probability of the right token. We compute in 32-bit numbers. **Method 2** is PyTorch's `F.cross_entropy`, and the model's own `loss`. We run both on Qwen2.5-0.5B, a small base model.

```python
def next_token_loss(logits, ids):
    """Method 1: the next-token cross-entropy written out.
    logits: (T, V) scores at each position; ids: (T,) the tokens. Position t predicts token t + 1."""
    pred = logits[:-1]                                   # (T-1, V): the guesses for tokens 1..T-1
    target = ids[1:]                                     # (T-1,):   the tokens that really came next
    m = pred.max(dim=-1, keepdim=True).values            # subtract the max so exp() cannot overflow
    log_z = m.squeeze(-1) + torch.log(torch.exp(pred - m).sum(-1))   # (T-1,): log of the softmax denominator
    log_p = pred.gather(-1, target[:, None]).squeeze(-1) - log_z     # (T-1,): log p(right token)
    return -log_p, -log_p.mean()                         # per-token losses and their mean
```

```python
    per_tok, ours = next_token_loss(logits, ids[0])
    lib = F.cross_entropy(logits[:-1], ids[0, 1:])                    # Method 2
```

```text
== 1. Next-token loss of Qwen2.5-0.5B (base model) on one sentence
  sentence: 'The capital of France is Paris, and the capital of Italy is Rome.'
  tokens T = 15, vocabulary V = 151,936, logits shape (15, 151936)
  next token        p(next)   -log p
  ' capital'         0.0001    9.317
  ' of'              0.5409    0.614
  ' France'          0.0416    3.179
  ' is'              0.7210    0.327
  ' Paris'           0.3156    1.153
  ','                0.2210    1.509
  ' and'             0.1819    1.705
  ' the'             0.2121    1.551
  ' capital'         0.1571    1.851
  ' of'              0.9671    0.033
  ' Italy'           0.0438    3.128
  ' is'              0.9876    0.013
  ' Rome'            0.9232    0.080
  '.'                0.6554    0.423
  mean loss, ours (Method 1)              : 1.7773
  mean loss, F.cross_entropy (Method 2)    : 1.7773
  mean loss, model(ids, labels=ids).loss   : 1.7773
  max |ours - library| per token: 9.5e-07
  perplexity exp(loss) = 5.91;  a uniform guess would give loss ln(V) = 11.93
```

The three numbers agree, and each token differs by less than one millionth. Look at the column of probabilities. After "The", the word "capital" is a surprise, so it costs 9.3. The script rounds the two columns separately: before rounding, this probability is about 0.00009, and minus its log is 9.317. But " Rome" gets 0.92, because by then the model has seen the pattern "the capital of X is Y" once. The last line of the log turns the loss into a count, the **perplexity**:

$$
\text{perplexity} = e^{\mathcal{L}}
$$

Why is this a count? A model that spreads its guess evenly over $$N$$ tokens gives each one the probability $$1/N$$, so its loss is $$-\log(1/N) = \log N$$. The exponential undoes the log and gives $$N$$ back. So $$e^{1.7773} = 5.91$$ says that our model has the same loss as a fair choice among about 6 tokens. Such a choice gives every real token the probability $$1/5.91 = 0.169$$.

Read it with care. Only the probabilities of the real tokens go into the loss. So perplexity does not say how widely the model spread the rest of its guesses. (The 151,936 in the log is the width of the model's output. The tokenizer itself has 151,665 tokens, and the other places are padding.)

### Supervised fine-tuning: from base model to chat model

To get a model that answers, you train it on example answers. People can write them, and so can another model. This is **supervised fine-tuning** (SFT). It was step 1 of the recipe that made the first instruction-following GPT models.

> [!PAPER] Ouyang et al. (2022), InstructGPT · §3.1 · page 6
> [![The three steps of InstructGPT: collect demonstrations and train a supervised policy, collect comparisons and train a reward model, optimize a policy against the reward model with PPO](/img/papers/deepseek-r1/pb-igpt-steps.png)](/img/papers/deepseek-r1/pb-igpt-steps.png)
>
> **What it says:** Step 1, "Collect demonstration data, and train a supervised policy." Step 2, "Collect comparison data, and train a reward model." Step 3, "Optimize a policy against the reward model using PPO."
>
> **What it means:**
>
> This is the classic recipe. Many chat models from 2022 to 2024 used it or a close variant. Step 1 is SFT: people write good answers to prompts, and the model learns to copy them. Steps 2 and 3 are reinforcement learning from human feedback (RLHF), which we reach below.
>
> Note the word **policy**. It is what reinforcement learning calls "the thing that acts", here the language model. R1 uses the same word.

SFT uses the same loss as pre-training. The data is a prompt and a response. In our example, as in many setups, the loss counts only the response tokens. The model should learn to *answer*, not to write questions. Give each token a mark $$m_t$$: 1 if it belongs to the response, 0 if it belongs to the prompt. Then:

$$
\mathcal{L}_{\text{SFT}} = -\frac{\sum_{t=1}^{T-1} m_{t+1} \log p_\theta(x_{t+1} \mid x_1, \dots, x_t)}{\sum_{t=1}^{T-1} m_{t+1}}
$$

The top adds the log-probabilities of the response tokens only. The bottom counts them. Take the three guesses from above, and say that the first one is still part of the prompt. Its mark is 0, and the loss is $$(1.386 + 0.105) / 2 = 0.746$$.

The mask is a design choice, not a law. The InstructGPT paper says only that it trains "using supervised learning" and prints no formula. Without the mask, a long prompt with a short answer would spend most of the training on writing prompts. In code, the prompt tokens get the label $$-100$$, the value that PyTorch's [`cross_entropy`](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.cross_entropy.html) skips by default. Both methods skip them:

```python
def sft_loss(logits, labels):
    """Method 1 for SFT: the same loss, but only where labels != -100 (the response tokens)."""
    per_tok, _ = next_token_loss(logits, labels.clamp(min=0))
    keep = (labels[1:] != -100).float()                  # (T-1,): 1 on response tokens, 0 on prompt tokens
    return (per_tok * keep).sum() / keep.sum()
```

```text
== 2. SFT loss: the same loss, only on the response tokens
  prompt 13 tokens (label -100), response 18 tokens
  SFT loss, ours (Method 1)                       : 0.5647
  SFT loss, F.cross_entropy(ignore_index=-100)     : 0.5647
  SFT loss, model(ids, labels=labels).loss         : 0.5647
  loss on every token (prompt too), for comparison  : 1.1737
```

All three give 0.5647. The loss on every token is twice as high, because the question itself is hard to predict. Our masked loss ignores that part.

> [!DEFINITION] Supervised fine-tuning (SFT)
> Training on example answers with the next-token loss, usually counted on the response only, as here. The result is a chat model, or instruct model. R1's pipeline has two SFT stages ([Part 5](part-5-the-r1-pipeline.md)), and its small models are made with SFT alone ([Part 6](part-6-distillation.md)).

{{FIG:pb_stages|You are here: the four stages of the classic recipe. Pre-training makes a base model, SFT makes a chat model, and a reward model plus RL with PPO make up RLHF. R1-Zero will skip SFT and the learned reward model.}}

SFT has a cost that matters for R1. It needs good answers to copy. For hard maths, thousands of long, correct, step-by-step solutions are slow and costly for people to write. The examples also shape what the model learns: it is trained to imitate them, not to find methods they do not show.

## Chain of thought: let the model write its steps

In early 2022, a Google team found that you can get much better answers with no training at all. You only show the model a few examples that write out their steps.

> [!PAPER] Wei et al. (2022), Chain-of-Thought Prompting · Abstract and Figure 1 · page 1
> [![The chain-of-thought abstract: a chain of thought is a series of intermediate reasoning steps, and the ability emerges in large models](/img/papers/deepseek-r1/pb-cot-abstract.png)](/img/papers/deepseek-r1/pb-cot-abstract.png)
> [![Figure 1 of the chain-of-thought paper: standard prompting answers 27 and is wrong; chain-of-thought prompting writes 23 - 20 = 3, 3 + 6 = 9 and is right](/img/papers/deepseek-r1/pb-cot-figure1.png)](/img/papers/deepseek-r1/pb-cot-figure1.png)
>
> **What it says:** A chain of thought is "a series of intermediate reasoning steps", and the skill appears "naturally in sufficiently large language models" when a few worked examples are in the prompt.
>
> **What it means:**
>
> Look at the figure. On the left, the model jumps from the question to a number, 27, and is wrong. On the right, the example in the prompt shows its working. So the model writes its working too: 23 minus 20 is 3, plus 6 is 9.
>
> Why does writing help? A model runs once through its layers for each token that it writes. A one-token answer gets one step of thought. A written chain gets one step per token. Each result that it writes, such as "3", stays in the text, where the next steps can read it. The text becomes the model's scratch paper.
>
> The word "naturally" matters for R1. The skill is already in a big base model; a prompt brings it out. R1 asks whether a reward can make it grow.

A second idea came two months later. If one chain of thought can go wrong, write many and take a vote.

> [!PAPER] Wang et al. (2022), Self-Consistency · Abstract · page 1
> [![The self-consistency abstract: sample a diverse set of reasoning paths, select the most consistent answer, plus 17.9 percent on GSM8K](/img/papers/deepseek-r1/pb-sc-abstract.png)](/img/papers/deepseek-r1/pb-sc-abstract.png)
>
> **What it says:** Self-consistency "samples a diverse set of reasoning paths" and "selects the most consistent answer", which improves GSM8K by "+17.9%" (points of accuracy).
>
> **What it means:**
>
> Ask five students to solve the same problem on their own. Wrong solutions are often wrong in different ways, so they spread over many answers. Right solutions all land on the same number. So the most common answer is often right when a single student is not. The vote fails when many students share one mistake.
>
> This works only when answers can be compared, like numbers, and $$k$$ samples of similar length cost about $$k$$ times the writing of one. The R1 paper reports such votes too. On AIME 2024, R1-Zero's single answers are right 71.0% of the time (pass@1). A vote over 64 answers is right 86.7% of the time (§1, page 3; Table 2).

The vote is one line of maths. Given $$k$$ sampled answers $$a_1, \dots, a_k$$:

$$
\hat{a} = \arg\max_{a} \sum_{i=1}^{k} \mathbb{1}[a_i = a]
$$

$$\mathbb{1}[a_i = a]$$ is 1 when sample $$i$$ gave the answer $$a$$, and 0 otherwise. The sum counts the votes for $$a$$, and $$\arg\max$$ picks the answer with the most votes. With five samples 18, 18, 16, 18, 20, the counts are 3, 1 and 1, so the vote says 18.

The formula is in §2 of the self-consistency paper, which writes $$m$$ for our $$k$$. The paper also explains why it counts answers and not whole solutions. Many different paths of reasoning can end in the same answer. What we want is the answer with the highest total probability, over all the paths $$z$$ that lead to it:

$$
P(a \mid x) = \sum_{z} P(z, a \mid x)
$$

Here $$x$$ is the question, and $$P(z, a \mid x)$$ is the probability that the model writes the path $$z$$ and ends with the answer $$a$$. Say one path has probability 0.4 and ends in 16. Three other paths have probability 0.2 each, and all end in 18. The single most likely path says 16. But the total for 18 is $$3 \times 0.2 = 0.6$$, so 18 is the better guess.

Nobody can list all the paths. But sampling does the sum for free: one sampled chain ends in $$a$$ with exactly the probability $$P(a \mid x)$$. Here $$P$$ belongs to the model with its sampling settings, such as the temperature. So the share of votes for $$a$$ is an estimate of that number, and more samples make it more exact.

With more and more samples, the vote thus settles on the model's own favourite answer. With few samples it can miss it, by bad or good luck. If the favourite is wrong, the chance of a right vote goes to zero as the number of samples grows.

A few more samples can still help a little. Say the right answer has probability 0.40, and two wrong ones have 0.41 and 0.19. One sample is right 40% of the time. Three samples, with our tie rule below (the answer seen first wins), are right 41.4% of the time. [Part 1](part-1-the-big-idea.md#why-a-vote-helps) works out how much a vote gains.

> [!DEFINITION] GSM8K
> Grade-school maths word problems with a number as the answer (Cobbe et al., 2021). The test set has 1,319 problems.

### Thinking and voting on a small model

We tried both ideas on Qwen2.5-0.5B-Instruct, a chat model of half a billion parameters, with the first 30 GSM8K test questions.

**Greedy** decoding always writes the token with the highest score, so it gives the same answer every time. In these runs, the model's default repetition penalty of 1.1 first lowers the scores of tokens already in the text.

**Sampling** draws the next token by chance from the model's probabilities, so each run can differ. The **temperature** sets how much chance: 0.7 stays close to the likely tokens, and higher values wander more. [Part 1](part-1-the-big-idea.md#one-decoding-step-by-hand) gives its formula with a worked example.

Method 1 reads the answer with our own patterns and counts the votes by hand. For a direct reply, it takes the number at the very start. For a chain, it searches the last 200 characters for words such as "the answer is" with a number after them. If that fails, it tries a closing sentence with "so" or "therefore". Method 2 uses the math-verify library to check answers and `collections.Counter` to count votes.

```python
def vote(answers):
    """Method 1: majority vote by hand. Count each answer; on a tie, the answer seen first wins."""
    counts = {}                                          # answer -> votes, in the order first seen
    for a in answers:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    best = None
    for a, c in counts.items():                          # strict > keeps the earlier answer on a tie
        if best is None or c > counts[best]:
            best = a
    return best


def vote_lib(answers):
    """Method 2: the same vote with collections.Counter."""
    c = Counter(a for a in answers if a is not None)
    return c.most_common(1)[0][0] if c else None
```

```text
== Chain of thought and majority vote: Qwen/Qwen2.5-0.5B-Instruct, first 30 GSM8K test questions, device mps
   direct: greedy, reply starts with 'The answer is ', max 16 new tokens; CoT: greedy, max 512; samples: 16 per question, temperature 0.7, max 512

                              our reader  math-verify   mean new tokens
  direct answer (greedy)        0/30         0/30            7.9
  step by step (greedy)        12/30        11/30          314.0
  one sample (mean of 16)         7.4/30       7.2/30        342.1
  majority vote of  1 samples    8/30
  majority vote of  2 samples    8/30
  majority vote of  4 samples   11/30
  majority vote of  8 samples   10/30
  majority vote of 16 samples   14/30
  at least one of 16 right       20/30
  vote by hand vs Counter: 0 differences over 5 values of k x 30 questions
  our reader vs math-verify: same verdict on 527 of 540 replies
  example, question 17: gold 230; greedy CoT said 115; 16 samples said [None, None, '320', None, None, '460', '230', None, None, '240', None, None, '230', '150', '230', None]; vote 230
  generation time 540 s
```

{{FIG:pb_cot|Our run on 30 GSM8K questions with Qwen2.5-0.5B-Instruct. A direct answer is never right. One greedy chain of thought is right 12 times. A vote over 16 sampled chains, where the most frequent readable answer wins, is right 14 times.}}

Read the table from the top. When the reply must start with "The answer is", the model is right on 0 of 30. When the model writes its steps first, it is right on 12. The two runs differ in more than the steps: a direct answer gets 16 new tokens, and a chain gets 512.

One sampled chain (temperature 0.7) is right on 7.4 questions on average, fewer than the greedy chain. Sampling adds variety and also adds mistakes. But the vote turns that variety into accuracy: 8 with one sample, 11 with 4, and 14 with 16. The path is not smooth: with 8 samples it is 10. Against the greedy chain, the vote of 16 wins three questions and loses one.

The word "majority" in the log needs care. Our reader found a number in 361 of the 480 sampled replies, and we threw the other 119 away. Then the most frequent number won, even with few votes. Of the 14 right votes, only 6 had more than half of the 16 samples.

Question 17 shows how the vote works. The greedy chain said 115. Our reader extracted a number from 7 of the 16 samples. Three were 230, the right number, and no other came twice.

But read those three. One adds 80 miles and 150 miles for each train, but also claims that each trip lasted only one day. One gets there from wrong distances. And one says that 230 is the distance of the second day only. None of the three is a clean solution. A right number is not proof of right reasoning, and a checker of final answers cannot see the difference.

Now look at the line "at least one of 16 right": 20 questions. On those, at least one reply had the right number, but not reliably. One way to read RL is as a method that moves the single answer toward the best sample.

These numbers are a demonstration, not a benchmark. With 30 questions, one question moves the score by 3.3 points. The model is tiny, we cut chains at 512 tokens, and our answer reader and math-verify disagree on 13 of 540 replies. Our hand-written vote and `Counter` agree on all 150 votes.

The reader matters. Our first version was too kind: it fell back on the last number of the reply. It gave the direct method one right answer, from a cut sentence that happened to end in 7. So we made the reader strict and scored the same saved replies again. The order of the three methods did not change.

The strict reader still makes mistakes. One reply to question 28 reaches the right 16 dollars, then ends with "The answer is N.", and gets no credit. In RL, a careless answer checker pays for wrong answers.

## Reinforcement learning, in the words of a language model

SFT needs an example of the right answer. **Reinforcement learning** (RL) needs only a score after the model acts. The model tries, a judge scores the try, and training pushes toward the high-scoring tries. For maths, the judge can be a rule: is the final number right?

{{FIG:skb_loop|In short: reinforcement learning is a loop of try, score and update. The model never sees a worked answer, only the score of its own try.}}

Here are the parts in the words of a language model. The **policy** $$\pi_\theta$$ is the model itself, with weights $$\theta$$. A prompt $$x$$ is the situation. Each token that the model writes is one **action**. The full response $$y$$ is one episode, and the **reward** $$r(x, y)$$ comes once, at the end. The goal is to make the average reward high:

$$
J(\theta) = \mathbb{E}_{y \sim \pi_\theta(\cdot \mid x)}\big[\, r(x, y) \,\big]
$$

Read it from the right. $$r(x, y)$$ is the reward of one response. $$y \sim \pi_\theta(\cdot \mid x)$$ means that the response is sampled from the model for the prompt $$x$$. $$\mathbb{E}$$ is the average over all such samples, each weighted by its probability. Written out, it is the sum $$\sum_y \pi_\theta(y \mid x)\, r(x, y)$$ over every possible response.

So $$J(\theta)$$ is the reward that the model with weights $$\theta$$ gets on average. This goal is a definition, a choice of what to want. Training then averages it over many prompts too.

A tiny example. The reward is 1 for a right answer and 0 for a wrong one. If the model is right in 3 of 10 tries, our estimate of $$J$$ is 0.3. The true $$J$$ is the average over endless tries. Training should raise that number.

Training needs a **gradient**: a list of slopes, one for each weight. A small enough step along it raises the quantity, unless all the slopes are zero. We cannot take the gradient of a rule like "is the number right". But in 1992, [Williams](https://doi.org/10.1007/BF00992696) showed a way around it, the **REINFORCE** estimate. Sample a response, then push its log-probability up in proportion to its reward:

$$
\nabla_\theta J = \mathbb{E}\big[\, (r(x, y) - b)\, \nabla_\theta \log \pi_\theta(y \mid x) \,\big],
\qquad
\log \pi_\theta(y \mid x) = \sum_t \log \pi_\theta(y_t \mid x, y_{<t})
$$

Read the left formula. $$\nabla_\theta \log \pi_\theta(y \mid x)$$ is the direction that makes this response more likely. $$r - b$$ says how far to go, and in which direction. $$b$$ is a **baseline**, a number that must not depend on the sampled response. The right formula says that the log-probability of a response is the sum over its tokens. So every token of the response is pushed with the same weight, $$r - b$$, whether it was a good step or a bad one.

> [!PAPER] Schulman et al. (2017), PPO · §2.1 · page 2
> [![The policy gradient estimator of the PPO paper: the expected gradient of the log policy times the advantage estimate](/img/papers/deepseek-r1/pb-ppo-pg.png)](/img/papers/deepseek-r1/pb-ppo-pg.png)
>
> **What it says:** "The most commonly used gradient estimator has the form" $$\hat{g} = \hat{\mathbb{E}}_t[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\hat{A}_t]$$, where $$\hat{A}_t$$ "is an estimator of the advantage function at timestep t".
>
> **What it means:**
>
> This is REINFORCE with the baseline built in. The hat on $$\hat{\mathbb{E}}_t$$ means a mean over the tokens of a batch of samples, not an exact average. $$\hat{A}_t$$, the **advantage**, estimates how much better this action is than the average action from the same point. In the simplest form, it is all the reward still to come, minus the baseline. A positive advantage pushes this action up, and a negative one pushes it down. The pushes of other samples can outweigh that.
>
> For a language model, the state $$s_t$$ is the prompt plus the tokens so far, and the action $$a_t$$ is the next token. GRPO in [Part 2](part-2-grpo.md) is, at its heart, a new way to compute $$\hat{A}_t$$.

### Where the formula comes from

The formula looks like a trick, so here it is in four moves. [The maths page of the DeepSeek section](/writings/deepseek-the-maths-of-learning-to-reason/) takes the same road more slowly, with another example.

**Move 1: write the average as a sum, and take the slope.** The reward of a given response does not depend on the weights. Only its probability does. So the slope passes the reward by:

$$
\nabla_\theta J = \sum_y r(x, y)\, \nabla_\theta \pi_\theta(y \mid x)
$$

This is right but useless. The sum runs over every possible response, and no probability stands in front, so we cannot estimate it from samples.

**Move 2: bring the probability back.** The slope of $$\log f$$ is the slope of $$f$$ divided by $$f$$. Multiply both sides by $$f$$, and you get $$\nabla \pi = \pi\, \nabla \log \pi$$. Put that into the sum:

$$
\nabla_\theta J = \sum_y \pi_\theta(y \mid x)\, r(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x) = \mathbb{E}\big[\, r(x, y)\, \nabla_\theta \log \pi_\theta(y \mid x) \,\big]
$$

Each term now has its probability in front, so the sum is an average over the model's own samples. You sample a few responses and take the mean. The reward is only a number that you multiply by. So it can come from any program, even one with no slope.

**Move 3: subtract a baseline for free.** What does a constant $$b$$ add to the average? Use move 2 backwards:

$$
\sum_y \pi_\theta(y \mid x)\, b\, \nabla_\theta \log \pi_\theta(y \mid x) = b \sum_y \nabla_\theta \pi_\theta(y \mid x) = b\, \nabla_\theta \sum_y \pi_\theta(y \mid x) = b\, \nabla_\theta 1 = 0
$$

The probabilities always add up to 1, and the slope of a constant is 0. So such a baseline never changes the average. The proof takes $$b$$ out of the sum, so $$b$$ must not depend on the response.

**Move 4: go from the response to its tokens.** The probability of a response is a product of token probabilities, as in the section on the loss. The log makes it a sum. That is the right half of the formula.

Williams proves this case as Theorem 2: one reward at the end of an episode of many steps. His Equation 11 is our formula in other symbols. The textbook of [Sutton and Barto](http://incompleteideas.net/book/the-book-2nd.html) has the baseline proof as the step after Equation 13.10.

### Why a baseline helps

Our tiny "model" picks one of four answers with probabilities 0.3875, 0.235, 0.1425 and 0.235. Only answer 2 is right, with reward 1. Its four parameters $$\theta_0$$ to $$\theta_3$$ are the four logits. Answers count from 0, so answer 2 is the third entry. For such a softmax policy, the slope of the log-probability has a short form:

$$
\frac{\partial \log \pi(a)}{\partial \theta_j} = \mathbb{1}[a = j] - \pi(j)
$$

To see it, write the log of the softmax: $$\log \pi(a) = \theta_a - \log \sum_k e^{\theta_k}$$. The first part has slope 1 for the logit $$\theta_a$$ and 0 for the others. The second part has the slope $$e^{\theta_j} / \sum_k e^{\theta_k}$$, which is $$\pi(j)$$ again.

So a sample of answer 2, with reward 1 and no baseline, gives the gradient estimate $$[-0.3875, -0.235, 0.8575, -0.235]$$: up for answer 2, down for the rest. A wrong sample has reward 0 and changes nothing.

With four answers we can also write down the exact gradient, with no sampling. Put the slope into the average of move 2. The part with $$\mathbb{1}[a = j]$$ leaves $$\pi(j)\, r(j)$$. The part with $$-\pi(j)$$ leaves $$-\pi(j)$$ times the mean reward $$J$$:

$$
\frac{\partial J}{\partial \theta_j} = \pi(j)\, \big(r(j) - J\big)
$$

The logit of an answer rises only if its reward is above the mean. For answer 2, this is $$0.1425 \times (1 - 0.1425) = 0.1222$$. The baseline is already hidden in the exact gradient.

Now add 5 to every reward. The true gradient does not change, because only differences matter. But a wrong answer now gets pushed *up* with weight 5, and only on average do the right answers win.

A baseline near the mean reward takes the 5 away again. The mean reward is now $$5 + 0.1425 = 5.1425$$. With that as the baseline, a wrong answer has the weight $$5 - 5.1425 = -0.1425$$, about $$-0.14$$. A right answer has $$6 - 5.1425 = +0.8575$$, about $$+0.86$$. These are the weights of the game without the shift.

{{FIG:skb_line|In short: with 5 added to every reward, each answer is pushed up unless a baseline is subtracted. A baseline at the mean reward, 5.14, leaves a small push down for a wrong answer and a push up for a right one.}}

Here is the check, with 200,000 samples:

```python
def grad_log_pi(theta, a):
    """Method 1: d log pi(a) / d theta for a softmax policy = one_hot(a) - pi.   (4,)"""
    g = -softmax(theta)
    g[a] += 1.0
    return g
```

```python
        g = (r - b)[:, None] * glp                      # (S, 4): one REINFORCE estimate per sample
        mean = g.mean(0)
        var = g.var(0).sum()                            # total variance over the 4 entries
```

```text
== 1. REINFORCE: a policy picks one of 4 answers; only answer 2 is right (reward 1, else 0)
  pi = [0.3875, 0.235, 0.1425, 0.235]   expected reward J = 0.1425
  exact gradient dJ/dtheta = pi * (r - J) = [-0.0552, -0.0335, 0.1222, -0.0335]
  grad log pi(a=2): ours [-0.3875, -0.235, 0.8575, -0.235]   autograd [-0.3875, -0.235, 0.8575, -0.235]
  exact gradient by autograd           [-0.0552, -0.0335, 0.1222, -0.0335]
  rewards +0, no baseline    : mean of 200,000 estimates [-0.0554, -0.0336, 0.1227, -0.0336]  variance 0.1221
  rewards +0, baseline b = J : mean of 200,000 estimates [-0.0554, -0.0338, 0.1226, -0.0334]  variance 0.0961
  rewards +5, no baseline    : mean of 200,000 estimates [-0.0554, -0.0272, 0.1254, -0.0428]  variance 19.5260
  rewards +5, baseline b = J : mean of 200,000 estimates [-0.0554, -0.0338, 0.1226, -0.0334]  variance 0.0961
```

Method 2, PyTorch's autograd, gives the same $$\nabla \log \pi$$ and the same exact gradient as our formulas. All four estimates have the right mean, up to sampling noise, because $$\nabla \log \pi$$ is zero on average. But the variance falls from 0.1221 to 0.0961 with 0/1 rewards, and from 19.5 to 0.0961 with shifted rewards.

With only four answers, the variance too has an exact value. It is the mean squared length of one estimate, minus the squared length of the true gradient:

$$
\text{Var} = \sum_a \pi(a)\, (r(a) - b)^2\, \lVert \nabla \log \pi(a) \rVert^2 - \lVert \nabla J \rVert^2
$$

The baseline appears only in the first part, as a square. Adding 5 lifts the squared weight of a wrong answer from 0 to 25, and of the right one from 1 to 36. The formula gives 19.52 without a baseline and 0.0959 with one, close to the sampled 19.5260 and 0.0961.

The mean reward is not always the best baseline. Only the first part contains $$b$$. Set its slope to zero, and you get the best baseline, a weighted mean of the rewards:

$$
b^* = \frac{\sum_a w_a\, r(a)}{\sum_a w_a}, \qquad w_a = \pi(a)\, \lVert \nabla \log \pi(a) \rVert^2
$$

Rewards count more when their answer moves the weights more. For the 0/1 rewards, this is $$0.14194 / 0.71911 = 0.1974$$, and the variance there is 0.0937. The gain is small, and the mean is easy.

{{SCENE:ds_rb_cloud|The four-answer game as a cloud. Each of the 200 dots is the mean of 100 REINFORCE estimates, and the arrow is the true gradient. With 5 added to every reward and no baseline, the dots fly far apart, and 50 of the 200 point away from the true direction. With the mean reward as the baseline, all 200 sit close to the tip of the arrow.}}

Variance decides whether training works. We trained the same tiny policy for 300 steps, one sample per step, with 200 random seeds. Here the baseline is not the exact $$J$$. It is a running mean of the rewards seen so far, which starts at 0. Williams describes the same scheme in his Equation 10. One step samples an answer $$a_n$$ with reward $$r_n$$, and then makes two updates:

$$
\theta_{n+1} = \theta_n + \eta\, (r_n - b_n)\, \nabla_\theta \log \pi_{\theta_n}(a_n), \qquad b_{n+1} = b_n + \alpha\, (r_n - b_n)
$$

$$\eta$$ is the learning rate and $$\alpha$$ the speed of the mean. Both are 0.1 in our run. If the first sample is answer 2 with reward 1, its probability goes from 0.1425 to 0.1573, and the baseline goes from 0 to 0.1. The result after 300 steps:

```text
  rewards +0, no baseline     : step 50 mean 0.332, step 300 mean 0.960, worst seed 0.950, seeds below 0.5 at the end 0/200
  rewards +0, baseline        : step 50 mean 0.332, step 300 mean 0.959, worst seed 0.927, seeds below 0.5 at the end 0/200
  rewards +5, no baseline     : step 50 mean 0.270, step 300 mean 0.428, worst seed 0.001, seeds below 0.5 at the end 112/200
  rewards +5, baseline        : step 50 mean 0.333, step 300 mean 0.953, worst seed 0.872, seeds below 0.5 at the end 0/200
```

{{FIG:pb_reinforce|Probability of the right answer while training, mean of 200 seeds. With 0/1 rewards, and with shifted rewards plus a baseline, the policy reaches about 0.95. With shifted rewards and no baseline, 112 of 200 seeds end below 0.5, and one seed ends at 0.001.}}

With a baseline, every run learns. A baseline is not required: REINFORCE is correct without one, as the unshifted run shows. But it can help a great deal. With shifted rewards, the running baseline raised the final mean probability from 0.428 to 0.953. (The fall in variance from 19.5 to 0.0961 is the other experiment: the policy stays fixed, and the baseline is the exact mean.)

So most RL methods for language models use one, and the question is where it comes from. PPO learns it with a critic. GRPO takes it from a group of answers.

One warning about GRPO. Its group mean contains the reward of the answer itself, so the proof of move 3 does not hold exactly. Take $$G$$ independent answers and subtract only the group mean. The average gradient then shrinks by the factor $$(G - 1)/G$$, which is $$15/16$$ for 16 answers, and keeps its direction.

But GRPO also divides by the spread of the rewards in each group. With three or more possible answers, that can also change the direction. [Part 2](r1-the-group-baseline-and-the-code.md#what-the-group-mean-does-to-the-average-push) works out how both steps change the size.

> [!TAKEAWAYS] Key takeaways
> - **Pre-training is next-token cross-entropy.** It is minus the log of the text's probability, divided by the number of guesses. On one sentence, Qwen2.5-0.5B had a loss of 1.7773, and our hand-written loss matched `F.cross_entropy` to 9.5e-07.
> - **SFT is the same loss on example answers**, often with the prompt left out of the loss, as here. The examples can come from people, from another model or from an earlier checkpoint.
> - **Chain of thought gives the model scratch paper**, and a vote over samples can repair single mistakes. On 30 GSM8K questions our 0.5B model went from 0 right (direct) to 12 (steps) to 14 (vote of 16, unreadable replies left out).
> - **As samples grow, a vote settles on the model's favourite answer**, added up over all its paths. A small vote can still help a little when that favourite is wrong.
> - **REINFORCE pushes up the log-probability of a response in proportion to reward minus a baseline.** The reward needs no slope, so a program can give it.
> - **A baseline that does not depend on the sampled answer changes the noise, not the average.** GRPO's group mean does depend on it. With all rewards shifted by 5, the exact mean as the baseline cut the variance at the start from 19.5 to 0.0961.

**Next:** [From Human Feedback to R1's Question](r1-rlhf-and-ppo.md) puts these pieces to work: a learned reward, a leash, and steps that are held back.

The code: `r1_partb_loss.py` (losses), `r1_partb_cot.py` (thinking and voting), `r1_partb_rl.py` (REINFORCE) and `r1_partb_cloud.py` (exact variance), in [our folder for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1).

<!--PAGE
slug: r1-rlhf-and-ppo
title: "From Human Feedback to R1's Question"
description: "How people's rankings became a reward, how a KL penalty and PPO hold back the updates, what a critic costs, and the question that R1 asks."
covers: "Christiano et al. 2017, Ouyang et al. 2022, Schulman et al. 2017, Lightman et al. 2023, Shao et al. 2024, DeepSeek-V3 2024, R1 §1"
-->

[The page before this one](background-the-road-to-r1.md) ended with one rule: push up the log-probability of a response in proportion to its reward minus a baseline. It left three questions open. Where does the reward come from when no rule can give it? How do you stop the model from running away? And who computes the baseline? The answers of 2022 are the recipe that R1 then cuts down.

## RLHF: learning from human rankings

For most prompts, no rule can say if an answer is good. Is this poem nice? Is this email polite? Step 2 of InstructGPT trains a model to give that score. People see several answers to one prompt and rank them, and a **reward model** learns to agree with them.

> [!PAPER] Ouyang et al. (2022), InstructGPT · §3.5 · page 8
> [![The reward model loss of InstructGPT: minus the expected log sigmoid of the reward difference between the preferred and the other completion](/img/papers/deepseek-r1/pb-igpt-rm.png)](/img/papers/deepseek-r1/pb-igpt-rm.png)
>
> **What it says:** $$\text{loss}(\theta) = -\frac{1}{\binom{K}{2}} E_{(x, y_w, y_l) \sim D}[\log(\sigma(r_\theta(x, y_w) - r_\theta(x, y_l)))]$$, where $$r_\theta(x, y)$$ "is the scalar output of the reward model" and $$y_w$$ "is the preferred completion out of the pair".
>
> **What it means:**
>
> People are bad at giving an answer a score from 1 to 10, but they are good at saying which of two answers is better. So the data is pairs: a winner $$y_w$$ and a loser $$y_l$$. The model gives each a number. The difference goes through a sigmoid, $$\sigma(z) = 1/(1 + e^{-z})$$, which turns it into a probability that the winner wins. The loss is minus the log of that probability.
>
> This is the Bradley-Terry model of 1952, a classic way to rank things from comparisons of two. A labeler who ranks $$K$$ answers gives up to $$\binom{K}{2}$$ pairs; the authors dropped ties (Appendix C.2). The printed formula takes a mean and also divides by $$\binom{K}{2}$$, so its exact averaging is not clear. In our example below, the loss of one ranking is the mean over its six pairs.
>
> The reward model is a language model with a last layer that outputs one number. §3.5 says that it starts from the SFT model. Appendix C.2 is more exact: the final one started from a 6B GPT-3, fine-tuned on public language tasks. Starting from GPT-3 or from the SFT model gave similar results.

### From a ranking to a loss

The Bradley-Terry model gives each item a strength, a positive number $$s$$. When two items meet, the chance that the first one wins is its share of the strength: $$s_w / (s_w + s_l)$$. A network's score can be negative, so write the strength as $$s = e^{r}$$, which is always positive. Then divide the top and the bottom by $$e^{r_w}$$:

$$
P(y_w \succ y_l) = \frac{e^{r_w}}{e^{r_w} + e^{r_l}} = \frac{1}{1 + e^{-(r_w - r_l)}} = \sigma(r_w - r_l)
$$

The sign $$\succ$$ means "is preferred to", and $$r_w$$ and $$r_l$$ are the scores of the winner and the loser. Only the difference is left. [Christiano et al. (2017)](https://arxiv.org/abs/1706.03741) started from this form, their Equation 1, to train a reward from human choices. There, people chose between short video clips of a robot or a game. In their runs, they also assumed that a person answers at random 10% of the time.

The loss is the rule of [the page before](background-the-road-to-r1.md#where-the-logarithm-comes-from) again: minus the log of the probability of what really happened. With $$d = r_w - r_l$$ it is $$\log(1 + e^{-d})$$, and its slope for the winner's score follows from the chain rule:

$$
\ell = -\log \sigma(r_w - r_l), \qquad \frac{\partial \ell}{\partial r_w} = -\big(1 - \sigma(r_w - r_l)\big)
$$

So the push is the share of doubt that is left. A pair that the model already ranks with confidence teaches it almost nothing.

A tiny example. The reward model gives the winner 1.2 and the loser 0.4. The difference is 0.8, $$\sigma(0.8) = 0.690$$, and the loss is $$-\log 0.690 = 0.371$$. The push on the winner is $$1 - 0.690 = 0.310$$. If the scores were the other way round, the loss would be 1.171 and the push 0.690, more than twice as strong.

Turn the next picture to see that only the gap counts.

{{SCENE:ds_rb_rank|The loss of one pair as a slope over the two scores. With 1.2 for the winner and 0.4 for the loser, the ball rests at 0.371. Add 1 to both scores and it moves along the line at the same height. Swap the scores and it climbs to 1.171. At 3 against 0 the slope is almost flat, 0.049, so such a pair teaches almost nothing.}}

{{FIG:rkb_curve|In short: the difference of two scores becomes a chance to win. A lead of 0.8 gives 0.690, a lead of 3 gives 0.953, and equal scores give one half.}}

Method 1 is the formula; Method 2 is PyTorch's `F.logsigmoid` and `F.binary_cross_entropy_with_logits`:

```text
== 2. Reward model (Bradley-Terry): loss = -log sigmoid(r(x, y_w) - r(x, y_l))
  r_w = 1.2, r_l = 0.4: P(w beats l) = 0.690, loss ours 0.3711  logsigmoid 0.3711  BCE-with-logits 0.3711
  r_w = 0.4, r_l = 1.2: P(w beats l) = 0.310, loss ours 1.1711  logsigmoid 1.1711  BCE-with-logits 1.1711
  r_w = 3.0, r_l = 0.0: P(w beats l) = 0.953, loss ours 0.0486  logsigmoid 0.0486  BCE-with-logits 0.0486
  ranking D > B > A > C -> 6 pairs: [('D', 'B'), ('D', 'A'), ('D', 'C'), ('B', 'A'), ('B', 'C'), ('A', 'C')]
  learned scores {'A': -1.35, 'B': 1.35, 'C': -4.33, 'D': 4.33}, final loss 0.029
  add 10 to every score: loss 0.029 (only differences count)
```

The last three lines learn four scores from one ranking, D > B > A > C, and they come out in that order. Adding 10 to every score leaves the loss the same. So a reward model has no natural zero, and InstructGPT shifts its scores before RL. After the shift, the answers written by people score 0 on average.

### Step 3: raise the score, but stay close

Now the policy writes answers, the reward model scores them, and RL raises the score. But the reward model is only a guess of what people like. Far from familiar text, the policy can find odd answers that score high and that people dislike.

> [!PAPER] Ouyang et al. (2022), InstructGPT · §3.5 · page 9
> [![The RL setup of InstructGPT: the reward model gives a reward at the end of the episode, a per-token KL penalty from the SFT model, and a value function initialized from the reward model](/img/papers/deepseek-r1/pb-igpt-rl.png)](/img/papers/deepseek-r1/pb-igpt-rl.png)
>
> **What it says:** The environment "produces a reward determined by the reward model and ends the episode". The authors "add a per-token KL penalty from the SFT model at each token", and "The value function is initialized from the RM."
>
> **What it means:**
>
> Three ideas sit in four lines. First, one episode is one response, and the reward comes once, at the end. Second, the policy pays a small price at every token that it makes more likely than the SFT model did. Think of a dog on a leash: it may explore, but not too far from its owner.
>
> Third, there is a value function, the **critic**. It is a separate network that reads a partial response and predicts the reward still to come, the KL penalties included. It is the baseline of [the page before this one](background-the-road-to-r1.md#why-a-baseline-helps), learned. It starts from the reward model, so it has the same size.

The reward that RL sees, from the paper's Equation 2 (we drop the term that mixes in pre-training data), is:

$$
R(x, y) = r_\theta(x, y) - \beta \log \frac{\pi^{RL}(y \mid x)}{\pi^{SFT}(y \mid x)}
$$

Careful with the letters, which follow the paper: here $$\theta$$ means the weights of the reward model, which are frozen now. The paper calls the weights of the policy $$\phi$$. So $$r_\theta(x, y)$$ is the reward model's score.

The log ratio is large when the policy makes this response much more likely than the SFT model did; this is the **KL penalty**. $$\beta$$ sets the length of the leash: InstructGPT uses $$\beta = 0.02$$ (Appendix C.4). Why is this a price for each token? Both probabilities are products over the tokens. A ratio of products is a product of ratios, and the log turns it into a sum:

$$
\log \frac{\pi^{RL}(y \mid x)}{\pi^{SFT}(y \mid x)} = \sum_t \log \frac{\pi^{RL}(y_t \mid x, y_{<t})}{\pi^{SFT}(y_t \mid x, y_{<t})}
$$

So each token adds $$-\beta \log(\pi / \pi^{SFT})$$ for its own probability. DeepSeekMath writes the penalty in this form, token by token, in its Equation 2:

```text
== 3. RLHF reward with a per-token KL penalty: r_t = -beta * log(pi(t) / pi_ref(t)), plus r_RM at the end
  beta = 0.02 (InstructGPT, App. C.4), reward model score 1.5 on the last token
  token 1: pi 0.60  pi_ref 0.30  penalty ours -0.0139  torch -0.0139
  token 2: pi 0.90  pi_ref 0.90  penalty ours -0.0000  torch -0.0000
  token 3: pi 0.30  pi_ref 0.40  penalty ours +0.0058  torch +0.0058
  total reward = 1.5 + (-0.0139 + -0.0000 + +0.0058) = 1.4919
```

Token 1 doubled its probability compared with the reference, so it pays 0.0139. Token 2 did not move, so it pays nothing. Token 3 became less likely, so it gets a small bonus. But the expected cost is never below zero when the policy itself samples the tokens: the expected log ratio is the KL divergence. The mean of a few samples can still fall below zero. The frozen SFT model that gives $$\pi^{SFT}$$ is called the **reference model**.

This reward has one new feature: it contains the policy itself, so it changes with the weights. Move 1 of [the derivation](background-the-road-to-r1.md#where-the-formula-comes-from) assumed a fixed reward. The extra term is $$-\beta$$ times the average of $$\nabla \log \pi$$, and that average is 0. So the formula still holds, and the code treats the rewards of a batch as fixed numbers.

> [!DEFINITION] KL divergence
> A measure of how different two probability distributions are. It is zero when they are equal and grows as they move apart. In RLHF and in R1, a KL term keeps the trained policy near a reference model. InstructGPT keeps that model frozen. For R1, version 1 does not say. The later paper replaces it with the latest policy every 400 steps ([the settings](r1-the-group-baseline-and-the-code.md#the-settings-v1-does-not-give)).

Take two distributions $$p$$ and $$q$$ that give every choice a probability above 0. KL is the mean of the log ratio, with the samples drawn from $$p$$:

$$
\text{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{p(y)}{q(y)} \ge 0
$$

Take two possible tokens. The policy gives them $$p = (0.6, 0.4)$$, and the reference gives $$q = (0.3, 0.7)$$. The first adds $$0.6 \log 2 = 0.416$$, the second $$0.4 \log(0.4/0.7) = -0.224$$. The sum is 0.192. One token earns a bonus, but the total is a cost.

It can never be below zero, and one fact shows why: $$\log u \le u - 1$$ for every positive $$u$$. The straight line $$u - 1$$ touches the log curve at $$u = 1$$ and lies above it everywhere else. Use it with $$u = q/p$$:

$$
-\text{KL}(p \,\|\, q) = \sum_y p(y) \log \frac{q(y)}{p(y)} \le \sum_y p(y) \Big(\frac{q(y)}{p(y)} - 1\Big) = \sum_y q(y) - \sum_y p(y) = 1 - 1 = 0
$$

The order matters. With $$p$$ and $$q$$ exchanged, the same example gives 0.184, not 0.192. RLHF puts the policy first because the samples come from the policy.

### The critic: a learned baseline

The critic $$V(s_t)$$ reads the prompt and the tokens so far, $$s_t$$, and predicts the sum of the rewards still to come. In the simplest form, the advantage of token $$t$$ is what really came, minus that prediction:

$$
\hat{A}_t = (r_t + r_{t+1} + \dots + r_T) - V(s_t)
$$

Here $$r_t$$ is the reward of token $$t$$, and $$T$$ is the last token. Use the three tokens of the log above. Their rewards are $$-0.0139$$, 0 and $$1.5 + 0.0058 = 1.5058$$.

At token 1, all the rewards are still to come: 1.4919. If the critic predicted 1.2, the advantage is $$+0.2919$$. At token 3, only 1.5058 is left. If the critic now predicts 1.6, the advantage is $$-0.0942$$.

Two choices hide in the formula. Rewards before token $$t$$ are left out, because token $$t$$ cannot change them. And $$V$$ may depend on $$s_t$$ but not on the token chosen there, so [the proof that a baseline is free](background-the-road-to-r1.md#where-the-formula-comes-from) still holds. This is Equation 10 of the PPO paper, without a discount and with nothing after the last token. InstructGPT uses a smoother mix of such estimates, called generalized advantage estimation.

The critic learns by a squared error against what really came:

$$
L^{V}_t = \big(V(s_t) - (r_t + r_{t+1} + \dots + r_T)\big)^2
$$

At token 1 this is $$(1.2 - 1.4919)^2 = 0.0852$$. It is a plain regression, but something must compute $$V$$. In RLHF this is usually a second large network, although PPO also allows one network with two outputs. If its guesses are poor, the baseline is poor and the noise comes back.

### PPO: several steps from one batch

The last piece is the update rule. Plain REINFORCE uses each batch of samples once, because a large step on old samples can wreck the policy. **Proximal Policy Optimization** (PPO, 2017) lets you reuse a batch for several steps. It also takes away the reward for a step that goes too far.

The first tool is the **ratio**. The samples came from the policy before the update, $$\pi_{\theta_{old}}$$. The policy that we now change is $$\pi_\theta$$. For the token $$a_t$$ that was written after the text $$s_t$$:

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{old}}(a_t \mid s_t)}
$$

Careful: here $$r_t(\theta)$$ is not a reward. The PPO paper uses the same letter for both. Why divide? The samples have the wrong shares for the new policy, and the ratio corrects them. In an average over the old samples, the old probability cancels:

$$
\sum_a \pi_{\theta_{old}}(a \mid s_t)\, \frac{\pi_\theta(a \mid s_t)}{\pi_{\theta_{old}}(a \mid s_t)}\, A(a) = \sum_a \pi_\theta(a \mid s_t)\, A(a)
$$

Check it with two tokens. The old shares are 0.5 and 0.5, the new ones 0.6 and 0.4, and the advantages are $$+1$$ and $$-1$$. The left side is $$0.5 \times 1.2 - 0.5 \times 0.8 = 0.2$$. The right side is $$0.6 - 0.4 = 0.2$$. This holds for one token after a given text.

Over a whole answer it is only an approximation, because the new policy would also have written other texts before that token. After large updates, it can be a poor one.

At the start, the new policy is the old one and every ratio is 1. The slope of the ratio is then $$\nabla \log \pi$$, by move 2 of [the derivation](background-the-road-to-r1.md#where-the-formula-comes-from). So the first PPO step on a batch has the same policy gradient as REINFORCE with the advantage as its weight. The trouble starts later, when the ratios move far from 1. The second tool is the **clip**, for one token:

$$
L_t = \min\big(r_t(\theta)\, \hat{A}_t,\ \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\, \hat{A}_t\big), \qquad \text{clip}(r, l, h) = \min(\max(r, l), h)
$$

The clip holds the ratio between $$1 - \epsilon$$ and $$1 + \epsilon$$. With $$\epsilon = 0.2$$ and an advantage of $$+1$$, a ratio of 1.5 counts as 1.2. This is a design choice. The PPO paper also tried a KL penalty in place of the clip, and the clip did better in its tests (§4). Without either, repeated steps on one batch often led to "destructively large policy updates" (§2.1).

Do not mix up the two controls. The clip compares the policy with the **old policy**, the one that wrote this batch, and it starts again at ratio 1 with every batch. The KL penalty in the RLHF reward compares the policy with the **reference model**, which stays far behind. The clip holds back one round of updates, and the leash holds back the whole trip. Neither is a hard limit.

> [!PAPER] Schulman et al. (2017), PPO · §3 · page 3
> [![The clipped surrogate objective of PPO: the minimum of the ratio times the advantage and the clipped ratio times the advantage, with epsilon 0.2](/img/papers/deepseek-r1/pb-ppo-clip.png)](/img/papers/deepseek-r1/pb-ppo-clip.png)
>
> **What it says:** $$L^{CLIP}(\theta) = \hat{\mathbb{E}}_t[\min(r_t(\theta)\hat{A}_t, \text{clip}(r_t(\theta), 1 - \epsilon, 1 + \epsilon)\hat{A}_t)]$$, "say, ϵ = 0.2". Clipping "removes the incentive for moving $$r_t$$ outside of the interval $$[1 - \epsilon, 1 + \epsilon]$$", and "we take the minimum of the clipped and unclipped objective".
>
> **What it means:**
>
> This is the equation above, averaged over the tokens of the batch. A ratio of 1.3 means that the update made this token 30% more likely.
>
> The clip takes away the reward for speeding; it is not a hard speed limit. For a good token (advantage above 0), the gain stops growing once the ratio passes 1.2, so this term no longer pushes the token further. For a bad token, it stops once the ratio falls below 0.8. The ratio can still go past these points, because every token shares the same weights and the updates for other tokens move it too.
>
> The minimum makes sure that the clip can only take gain away, never add it. GRPO keeps this clip, as Equation 1 of R1 shows. Part 2 covers two details. One is [whether the ratio is of a token or of a whole answer](r1-the-grpo-objective.md#the-papers-ratio-is-for-a-whole-answer-code-uses-tokens). The other is the much wider clip of R1's first RL stage, [$$\epsilon = 10$$ in the later paper](r1-the-group-baseline-and-the-code.md#the-settings-v1-does-not-give).

Our Method 1 is the formula with Python's `min` and `max`. Method 2 is `torch.min` and `torch.clamp`, and autograd tells us which terms still push:

```python
def ppo_term(ratio, A, eps=0.2):
    """Method 1: one term of L_CLIP by hand."""
    clipped = min(max(ratio, 1 - eps), 1 + eps)
    return min(ratio * A, clipped * A)
```

```python
    lib = torch.min(rt * A, torch.clamp(rt, 1 - eps, 1 + eps) * A)               # Method 2
```

```text
== 4. PPO clipped objective, epsilon = 0.2: min(ratio * A, clip(ratio, 0.8, 1.2) * A)
  A = +1, ratio 0.5: unclipped +0.50  ours +0.50  torch +0.50  gradient +1
  A = +1, ratio 0.9: unclipped +0.90  ours +0.90  torch +0.90  gradient +1
  A = +1, ratio 1.0: unclipped +1.00  ours +1.00  torch +1.00  gradient +1
  A = +1, ratio 1.1: unclipped +1.10  ours +1.10  torch +1.10  gradient +1
  A = +1, ratio 1.5: unclipped +1.50  ours +1.20  torch +1.20  gradient +0
  A = -1, ratio 0.5: unclipped -0.50  ours -0.80  torch -0.80  gradient +0
  A = -1, ratio 0.9: unclipped -0.90  ours -0.90  torch -0.90  gradient -1
  A = -1, ratio 1.0: unclipped -1.00  ours -1.00  torch -1.00  gradient -1
  A = -1, ratio 1.1: unclipped -1.10  ours -1.10  torch -1.10  gradient -1
  A = -1, ratio 1.5: unclipped -1.50  ours -1.50  torch -1.50  gradient -1
```

Read the gradient column. A good token at ratio 1.5 has already moved too far, so its gradient is 0. A bad token at ratio 0.5 has already dropped enough, so its gradient is 0 too. But a bad token at ratio 1.5, one that the update made *more* likely by mistake, keeps its full gradient. The clip stops greed, not repair.

{{FIG:pb_ppo_clip|One term of the PPO objective against the probability ratio. Left: for a good answer, the gain is flat after 1.2. Right: for a bad answer, it is flat below 0.8. The dot is the start, ratio 1. The dashed line is the plain product without the clip.}}

### The cost: four models in memory

Now count the models that RLHF with PPO keeps in memory. The policy is trained, and the reference model is a frozen copy of SFT. The reward model is frozen too, and the critic is trained. The critic is not small: InstructGPT used a 6B reward model and a 6B critic started from it (Appendix C.4).

> [!PAPER] Shao et al. (2024), DeepSeekMath · §4.1.1 · page 13
> [![DeepSeekMath on PPO: the value function is another model of comparable size to the policy, a memory and compute burden, and only the last token gets a reward](/img/papers/deepseek-r1/pb-dsm-critic.png)](/img/papers/deepseek-r1/pb-dsm-critic.png)
>
> **What it says:** The value function in PPO is "another model of comparable size as the policy model", which brings "substantial memory and computational burden", and "only the last token is assigned a reward score by the reward model".
>
> **What it means:**
>
> These are DeepSeek's own words, about a year before R1, and they name two problems. The first is memory: a second model of the policy's size, with its own gradients and optimizer state. The second is subtler. The critic must predict, at every token, a reward that arrives only at the end, and a poor critic gives a poor baseline.

How much memory is "substantial"? The [ZeRO paper](https://arxiv.org/abs/1910.02054) counts the bytes for a model trained with Adam in mixed precision. Each parameter needs 2 bytes for the weight and 2 for its gradient. The optimizer keeps three more numbers of 4 bytes: a precise copy of the weight, and the two running means of Adam. That is $$2 + 2 + 4 + 4 + 4 = 16$$ bytes. A frozen model needs only the 2 bytes of its weight.

If all four models have $$N$$ parameters:

$$
\text{memory} = \underbrace{16N}_{\text{policy}} + \underbrace{16N}_{\text{critic}} + \underbrace{2N}_{\text{reference}} + \underbrace{2N}_{\text{reward model}} = 36N \text{ bytes}
$$

For a 7-billion-parameter policy, $$N = 7 \times 10^9$$ and the sum is 252 GB. This is our estimate, not a measurement:

```text
== 5. Memory estimate for RLHF with PPO on a 7B policy (rule of thumb, not a measurement)
  policy    :   112 GB  (trained)
  critic    :   112 GB  (trained)
  reference :    14 GB  (frozen)
  reward    :    14 GB  (frozen)
  total 252 GB; without the critic 140 GB (44% less), before activations and the KV cache of generation
```

{{FIG:rkb_mem|In short: the four models drawn to scale for a 7B policy. The two trained models take 112 GB each, the two frozen ones 14 GB each. The critic alone is 44% of the bill.}}

{{FIG:pb_rlhf|RLHF with PPO and its four models. The policy writes a response. The frozen reference model gives the KL penalty, the frozen reward model gives the score, and the trained critic gives the baseline. For each token, PPO takes the smaller of ratio times advantage and clipped ratio times advantage. Two of the four models are trained.}}

Drop the critic and the bill falls by 44% in this estimate. The share depends on the sizes: InstructGPT's 6B critic was small next to its 175B policy. Hold that thought. It is exactly the model that GRPO removes, and [Part 2](part-2-grpo.md) shows how.

## Outcome rewards, process rewards, and reward hacking

For maths, there is a choice about *what* to score. You can score only the final answer, or you can score every step of the working.

> [!PAPER] Lightman et al. (2023), Let's Verify Step by Step · Abstract · page 1
> [![The abstract of Let's Verify Step by Step: outcome supervision gives feedback for a final result, process supervision for each step, and the process-supervised model solves 78 percent of a MATH subset](/img/papers/deepseek-r1/pb-prm-abstract.png)](/img/papers/deepseek-r1/pb-prm-abstract.png)
>
> **What it says:** "outcome supervision, which provides feedback for a final result, or process supervision, which provides feedback for each intermediate reasoning step". The process-supervised model "solves 78% of" a subset of the MATH test set. It does so as a judge: a generator samples many solutions to each problem, and the model picks one.
>
> **What it means:**
>
> A teacher who marks only the final answer is an **outcome reward model** (ORM). A teacher who marks every line is a **process reward model** (PRM). The PRM gives more signal: it can say *where* a solution went wrong. A lucky guess after wrong steps can also lose its credit. To compare whole solutions, the paper multiplies the scores of the steps. Steps with the scores 0.9, 0.8 and 0.5 give 0.36.
>
> But look at the cost. This paper used 800,000 step-level labels from people, the PRM800K dataset. The R1 authors tried PRMs and gave up on them for large-scale RL. [Part 7](r1-failed-ideas-and-limits.md#process-reward-models) reads their reasons in §4.2. A "step" is hard to define, step labels are hard to get, and a learned judge invites reward hacking.

**Reward hacking** is a policy that gets a high score without doing the task. A learned reward model is only an imperfect copy of the real goal, and RL is very good at finding the gaps.

> [!PAPER] Gao et al. (2022), Reward Model Overoptimization · §1 · page 1
> [![Goodhart's law: when a measure becomes a target, it ceases to be a good measure; optimizing too much against a reward model hinders the true objective](/img/papers/deepseek-r1/pb-gao-goodhart.png)](/img/papers/deepseek-r1/pb-gao-goodhart.png)
>
> **What it says:** "When a measure becomes a target, it ceases to be a good measure." "Optimizing too much against such a model eventually hinders the true objective".
>
> **What it means:**
>
> Pay students for every page of homework, and you get long homework, not good homework. A reward model that slightly prefers long, confident answers will, after enough RL, get very long, very confident answers.
>
> The KL leash may be no cure. In this paper's tests, a second, fixed "gold" reward model played the part of the people. There, the leash worked like stopping the training early: the gold score was no better at the same distance from the start (§3.6). The authors warn that this may depend on the training settings.
>
> The R1 paper takes a blunter path for maths and code. It drops the learned reward model and uses rules: compare the final number with the known answer, or run the code on tests. A rule that checks the final number is harder to fool, but not perfect: [our vote on question 17](background-the-road-to-r1.md#thinking-and-voting-on-a-small-model) passed a wrong statement. [Part 3](part-3-rewards-and-the-template.md) covers those rules.

## Thinking longer at answer time

Chain of thought and voting share one idea: you can buy better answers with more computation *at answer time*. This is called **test-time compute**. Our small run showed the cost. A chain of thought used about 314 tokens per answer, against 8 for a direct answer, and a vote of 16 costs 16 chains.

On 12 September 2024, OpenAI released o1-preview and [the smaller o1-mini](https://openai.com/index/openai-o1-mini-advancing-cost-efficient-reasoning/). These models can write a long hidden chain of thought before they answer. [OpenAI's announcement](https://openai.com/index/learning-to-reason-with-llms/) also gave results of o1 itself, which was much stronger than o1-preview on competition maths and code. The smaller o1-mini came close to o1 on both. It said that large-scale RL trained o1, and that accuracy rises with more training and with more thinking time. It did not publish the recipe.

> [!PAPER] · §1 · page 3
> [![The R1 introduction on o1: o1 first introduced inference-time scaling by increasing the length of the chain of thought; none of the prior methods reached o1's general reasoning](/img/papers/deepseek-r1/pb-r1-o1.png)](/img/papers/deepseek-r1/pb-r1-o1.png)
>
> **What it says:** OpenAI's o1 models "were the first to introduce inference-time scaling by increasing the length of the Chain-of-Thought reasoning process", but of the methods that others tried, "none of these methods has achieved general reasoning performance comparable to OpenAI's o1 series models".
>
> **What it means:**
>
> This is the situation in late 2024. The field knew that long thinking works, because o1 showed it. Nobody outside OpenAI had published a recipe that matched it. The list of attempts is the list of these two pages: process reward models, RL, and search over many paths.
>
> "Inference-time scaling" is a new axis. The usual ways to a better model are a bigger model and longer training. o1 made a third way plain: let the model think longer.

### DeepSeek's two pieces

Two earlier DeepSeek papers supply the parts that R1 is built from: an RL algorithm and a base model. The [DeepSeek section](/deepseek) follows all of the lab's models in order, before and after R1.

> [!PAPER] Shao et al. (2024), DeepSeekMath · Abstract · page 1
> [![The DeepSeekMath abstract: Group Relative Policy Optimization, a variant of PPO that optimizes the memory usage of PPO](/img/papers/deepseek-r1/pb-dsm-abstract.png)](/img/papers/deepseek-r1/pb-dsm-abstract.png)
>
> **What it says:** "we introduce Group Relative Policy Optimization (GRPO), a variant of Proximal Policy Optimization (PPO), that enhances mathematical reasoning abilities while concurrently optimizing the memory usage of PPO."
>
> **What it means:**
>
> In February 2024, DeepSeek published a 7-billion-parameter maths model. Its RL step used a new variant of PPO that keeps the clip and the KL leash but drops the critic. The memory we counted above is the reason.
>
> There, GRPO was a final polish on a model already trained with SFT on maths. R1 asks a bolder question with the same tool. [Part 2](part-2-grpo.md) explains it line by line.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 · Abstract · page 1
> [![The DeepSeek-V3 abstract: a Mixture-of-Experts model with 671B total parameters, 37B activated for each token, pre-trained on 14.8 trillion tokens](/img/papers/deepseek-r1/pb-v3-abstract.png)](/img/papers/deepseek-r1/pb-v3-abstract.png)
>
> **What it says:** DeepSeek-V3 is a Mixture-of-Experts model "with 671B total parameters with 37B activated for each token", pre-trained on "14.8 trillion" tokens, "followed by Supervised Fine-Tuning and Reinforcement Learning stages".
>
> **What it means:**
>
> V3 came out one month before R1. A Mixture-of-Experts model has many expert blocks and uses only a few of them for each token. So it holds 671 billion parameters but computes with 37 billion per token. The [DeepSeek-V3 article](/writings/deepseek-2-the-v3-architecture/) explains how.
>
> Neither R1 model starts from the V3 chat model. Both start from **DeepSeek-V3-Base**. R1-Zero goes straight to RL, with no SFT, and that is the experiment. R1 first gets a small SFT on worked solutions, and then RL.

## The question R1 answers {§1}

Put the pieces side by side. A base model already holds the pieces of reasoning, and chain of thought shows that writing steps helps. RL can raise a score that a program computes, if some of the tries already score higher than others. PPO holds back large updates, but its critic doubles the trained models. Learned reward models invite hacking. And o1 showed that long thinking at answer time pays off, without a public recipe.

> [!PAPER] · §1 · page 3
> [![The R1 introduction: the first step toward improving reasoning using pure RL, without any supervised data, with DeepSeek-V3-Base and GRPO](/img/papers/deepseek-r1/pb-r1-pure.png)](/img/papers/deepseek-r1/pb-r1-pure.png)
>
> **What it says:** "we take the first step toward improving language model reasoning capabilities using pure reinforcement learning (RL)", "without any supervised data", with "DeepSeek-V3-Base as the base model" and "GRPO (Shao et al., 2024) as the RL framework".
>
> **What it means:**
>
> Here is the question in one line, and it is about R1-Zero. Take a base model, with no SFT and no human-written chains of thought. Give it only RL with GRPO and a reward that a rule can check. Does it learn to think?
>
> If the answer is yes, then good reasoning does not have to be shown to a model in a fine-tuning stage. It can be rewarded into it. The base model has still read a great deal of maths and code in pre-training, so RL may bring out skills that are already there. [Part 1](part-1-the-big-idea.md) starts with the paper's answer.

{{FIG:skb_skip|In short: R1-Zero keeps the pre-trained model and drops three things of the classic recipe. It has no SFT, a rule in place of the reward model, and GRPO in place of PPO with a critic.}}

The paper came out on arXiv on 22 January 2025. A longer text followed in Nature (volume 645, published online on 17 September 2025). It went to arXiv as version 2 on 4 January 2026. This series reads version 1 and quotes the longer text where it adds a fact.

> [!TAKEAWAYS] Key takeaways
> - **RLHF learns a reward model from ranked pairs** with the loss $$-\log \sigma(r_w - r_l)$$. RL then adds a KL penalty to a frozen reference model ($$\beta = 0.02$$ in InstructGPT).
> - **The expected KL penalty is a cost.** One token can earn a bonus, and so can a small sample. But the expected log ratio under the policy is never below zero.
> - **The critic is a baseline that is learned.** It predicts the reward still to come at every token.
> - **PPO stops paying for a ratio outside [0.8, 1.2]** (for $$\epsilon = 0.2$$). The ratio itself can go further. A term that would gain more has a gradient of zero, and a term that went the wrong way keeps its gradient.
> - **PPO's critic is often a second big trained model.** In our 7B estimate it is 112 of 252 GB; GRPO removes it.
> - **Process rewards give more signal but cost labels and invite reward hacking.** R1-Zero uses only rule-based rewards. R1 adds learned rewards in its last stage, for helpfulness and safety ([Part 5](r1-data-mix-and-the-last-rl-stage.md#stage-4-rl-for-all-scenarios)).
> - **o1 showed that thinking longer helps, but came without a recipe.** R1-Zero asks whether pure RL on a base model is enough.

**Next:** [Part 1, The Big Idea](part-1-the-big-idea.md) opens the R1 paper at its title and abstract.

The code of this page is in one script, `r1_partb_rl.py`: the reward model, the KL penalty, PPO and the memory estimate.

## The paper and the code

[Paper, version 1](https://arxiv.org/abs/2501.12948v1) · [Later version 2](https://arxiv.org/abs/2501.12948v2) · [Official repository](https://github.com/deepseek-ai/DeepSeek-R1) · [Our code for this series](https://github.com/ishwar6/ishwar-books/tree/main/code/papers/deepseek-r1)

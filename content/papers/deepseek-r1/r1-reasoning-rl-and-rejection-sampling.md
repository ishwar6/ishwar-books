---
title: "Reasoning RL and Rejection Sampling"
description: "Stages 2 and 3 of R1: a reward for one language, what it does inside a group, and a small rejection-sampling run with the maths behind it."
part: 5.2
covers: "§2.3.2, §2.3.3"
date: 2026-11-21
tags: [deepseek, reasoning, reinforcement-learning, rejection-sampling, sft, reward-model]
---

After [the cold start](part-5-the-r1-pipeline.md#stage-1-cold-start), the model has seen clear examples, but on AIME it scores below R1-Zero. This page follows the next two steps. Stage 2 is RL with one extra reward for the language. Stage 3 lets the trained model write many answers and keeps only the good ones.

## Stage 2: Reasoning-oriented RL {§2.3.2}

<figure class="fig"><svg viewBox="0 0 840 300" role="img" aria-label="The four stages of DeepSeek-R1: cold-start SFT, reasoning RL, rejection sampling with SFT on 800k samples, and RL for all scenarios; stage 2 is highlighted."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="43.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="105.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="105.0" y1="48.0" x2="105.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-ghost" x="463.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="525.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="525.0" y1="48.0" x2="525.0" y2="88.0" marker-end="url(#ah)"/><text class="t-muted" x="595.0" y="72.0" text-anchor="start">a fresh start</text><rect class="box" x="15.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="27.0" y="116.0" text-anchor="start">1  Cold start</text><text class="t-note" x="27.0" y="140.0" text-anchor="start">SFT of V3-Base on</text><text class="t-note" x="27.0" y="158.0" text-anchor="start">thousands of long</text><text class="t-note" x="27.0" y="176.0" text-anchor="start">readable CoT examples</text><line class="grid" x1="25.0" y1="190.0" x2="185.0" y2="190.0"/><text class="t-tick" x="27.0" y="212.0" text-anchor="start">no reward (SFT)</text><line class="edge" x1="197.0" y1="158.0" x2="222.0" y2="158.0" marker-end="url(#ah)"/><rect class="box-on" x="225.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-on" x="237.0" y="116.0" text-anchor="start">2  Reasoning RL</text><text class="t-note" x="237.0" y="140.0" text-anchor="start">GRPO, as for R1-Zero</text><text class="t-note" x="237.0" y="158.0" text-anchor="start">maths, code, science,</text><text class="t-note" x="237.0" y="176.0" text-anchor="start">logic prompts</text><line class="grid" x1="235.0" y1="190.0" x2="395.0" y2="190.0"/><text class="t-tick" x="237.0" y="212.0" text-anchor="start">rules + language</text><line class="edge-dim" x1="407.0" y1="158.0" x2="432.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="435.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="447.0" y="116.0" text-anchor="start">3  Rejection sampling</text><text class="t-note" x="447.0" y="140.0" text-anchor="start">600k reasoning +</text><text class="t-note" x="447.0" y="158.0" text-anchor="start">200k non-reasoning</text><text class="t-note" x="447.0" y="176.0" text-anchor="start">= 800k; SFT of V3-Base</text><line class="grid" x1="445.0" y1="190.0" x2="605.0" y2="190.0"/><text class="t-tick" x="447.0" y="212.0" text-anchor="start">filters, 2 epochs</text><line class="edge" x1="617.0" y1="158.0" x2="642.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="645.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="657.0" y="116.0" text-anchor="start">4  RL, all scenarios</text><text class="t-note" x="657.0" y="140.0" text-anchor="start">reasoning: rules</text><text class="t-note" x="657.0" y="158.0" text-anchor="start">general: reward</text><text class="t-note" x="657.0" y="176.0" text-anchor="start">models</text><line class="grid" x1="655.0" y1="190.0" x2="815.0" y2="190.0"/><text class="t-tick" x="657.0" y="212.0" text-anchor="start">helpful + harmless</text><text class="t-muted" x="420.0" y="246.0" text-anchor="middle">its answers, not its weights</text><line class="edge" x1="735.0" y1="226.0" x2="735.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="680.0" y="260.0" width="110.0" height="32.0" rx="8"/><text class="t-s1" x="735.0" y="281.0" text-anchor="middle">DeepSeek-R1</text><text class="t-on" x="315.0" y="84.0" text-anchor="middle">you are here</text></svg><figcaption>Stage 2 runs the R1-Zero recipe on the cold-started model, with one new reward for language consistency.</figcaption></figure>

> [!PAPER] · §2.3.2 · page 10
> [![Section 2.3.2: after fine-tuning DeepSeek-V3-Base on the cold start data, we apply the same large-scale reinforcement learning training process as employed in DeepSeek-R1-Zero, focused on coding, mathematics, science, and logic reasoning, which involve well-defined problems with clear solutions](/img/papers/deepseek-r1/p5-rl-reasoning.png)](/img/papers/deepseek-r1/p5-rl-reasoning.png)
>
> **What it says:** "we apply the same large-scale reinforcement learning training process as employed in DeepSeek-R1-Zero." The focus is "coding, mathematics, science, and logic reasoning, which involve well-defined problems with clear solutions."
>
> **What it means:**
>
> Nothing new in the algorithm: GRPO from [Part 2](part-2-grpo.md), with the rule-based rewards from [Part 3](part-3-rewards-and-the-template.md). Two things changed. Instead of the raw base model, RL starts from Dev-1, which was trained on readable chains of thought. And there is one more reward, for the language, which we meet next.
>
> "Well-defined problems with clear solutions" is the condition for rule-based rewards. A maths problem has an answer to compare with a reference: a number, an expression or an equation. A program passes its tests or fails. A program can check the answer, so no neural judge is needed, and there is much less for the model to trick. A rule can still have holes ([Part 3](part-3-rewards-and-the-template.md)).
>
> An essay has no such check. Writing examples enter in stage 3, as SFT data, and stage 4 adds RL with learned judges for such tasks.

### The language consistency reward

> [!PAPER] · §2.3.2 · page 10
> [![The language problem: CoT often exhibits language mixing, particularly when RL prompts involve multiple languages; to mitigate it, a language consistency reward is introduced, calculated as the proportion of target language words in the CoT](/img/papers/deepseek-r1/p5-lang-reward.png)](/img/papers/deepseek-r1/p5-lang-reward.png)
>
> **What it says:** "CoT often exhibits language mixing, particularly when RL prompts involve multiple languages." The fix is "a language consistency reward during RL training, which is calculated as the proportion of target language words in the CoT."
>
> **What it means:**
>
> Why would a model mix languages at all? DeepSeek-V3-Base read a great deal of English and Chinese. The accuracy reward checks only the final answer. It does not care which language the thinking uses. If a Chinese phrase helps the model reach the right number, RL rewards it. Over thousands of steps the thinking drifts toward whatever mix works, and the mix is unreadable for most people.
>
> The fix is to pay for consistency directly. The "target language" is the language of the question. The reward is the share of the thinking's words that are in that language. A thinking part all in English, for an English question, gets 1. Half English and half Chinese gets 0.5.

The v1 text gives this reward in words. The [long version](https://arxiv.org/abs/2501.12948v2) writes it as Equation 7, with the name $$Reward_{language}$$. We shorten the name to $$R_{\text{language}}$$:

$$
R_{\text{language}} = \frac{\text{Num}(\text{Words}_{\text{target}})}{\text{Num}(\text{Words})}
$$

Read it left to right. $$R_{\text{language}}$$ is the language reward, a number from 0 to 1. The top, $$\text{Num}(\text{Words}_{\text{target}})$$, counts the words of the chain of thought that are in the target language. The bottom, $$\text{Num}(\text{Words})$$, counts all its words. Only the thinking part is counted, not the summary.

This is a design choice, not something that can be derived. A share is a natural choice for two reasons. It does not grow with the length of the thinking, and it lies between 0 and 1, like the accuracy reward.

The paper does not say how it counts words. English has spaces between words; Chinese has none. We made one choice and wrote it down. A run of Latin letters is one English word, and each Chinese character is one word. Digits, symbols and punctuation are not words.

This looks at the alphabet and not at the language, so French words would count as English too.

Here is a tiny example: an English question, "What is 15% of 80?", and a thinking part that drifts into Chinese.

<figure class="fig"><svg viewBox="0 0 840 166" role="img" aria-label="The thinking of case B split into words: English words in one colour, Chinese characters in another; 6 of 11 words are English."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-note" x="15.0" y="22.0" text-anchor="start">English question: "What is 15% of 80?"  The thinking, split into words:</text><rect class="box-1" x="15.0" y="40.0" width="71.0" height="30.0" rx="6"/><text class="t-tick" x="50.5" y="60.0" text-anchor="middle">First</text><rect class="box-1" x="94.0" y="40.0" width="38.0" height="30.0" rx="6"/><text class="t-tick" x="113.0" y="60.0" text-anchor="middle">of</text><rect class="box-1" x="140.0" y="40.0" width="38.0" height="30.0" rx="6"/><text class="t-tick" x="159.0" y="60.0" text-anchor="middle">is</text><rect class="box-2" x="186.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="203.0" y="60.0" text-anchor="middle">然</text><rect class="box-2" x="228.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="245.0" y="60.0" text-anchor="middle">后</text><rect class="box-2" x="270.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="287.0" y="60.0" text-anchor="middle">是</text><rect class="box-2" x="312.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="329.0" y="60.0" text-anchor="middle">所</text><rect class="box-2" x="354.0" y="40.0" width="34.0" height="30.0" rx="6"/><text class="t-tick" x="371.0" y="60.0" text-anchor="middle">以</text><rect class="box-1" x="396.0" y="40.0" width="49.0" height="30.0" rx="6"/><text class="t-tick" x="420.5" y="60.0" text-anchor="middle">Let</text><rect class="box-1" x="453.0" y="40.0" width="38.0" height="30.0" rx="6"/><text class="t-tick" x="472.0" y="60.0" text-anchor="middle">me</text><rect class="box-1" x="499.0" y="40.0" width="71.0" height="30.0" rx="6"/><text class="t-tick" x="534.5" y="60.0" text-anchor="middle">check</text><rect class="box-1" x="15.0" y="86.0" width="14.0" height="14.0" rx="3"/><text class="t-note" x="36.0" y="98.0" text-anchor="start">English (the target): 6 words</text><rect class="box-2" x="300.0" y="86.0" width="14.0" height="14.0" rx="3"/><text class="t-note" x="321.0" y="98.0" text-anchor="start">Chinese: 5 words (one per character)</text><text class="t-on" x="15.0" y="130.0" text-anchor="start">Reward_language = 6 / 11 = 0.545</text><text class="t-muted" x="15.0" y="152.0" text-anchor="start">Digits, %, +, = and . are not words, so they do not count either way.</text></svg><figcaption>Our word count on a thinking part that drifts into Chinese. Six of the eleven words are English, so the language reward is 6 / 11 = 0.545.</figcaption></figure>

**Method 1: our own word splitter.** Python's `unicodedata` module gives the official Unicode name of a character, if it has one. We use the start of the name to guess the script: "LATIN" for a Latin letter, "CJK UNIFIED IDEOGRAPH" for a Chinese character.

```python
import unicodedata


def script_of(ch):
    """'en' for a Latin letter, 'zh' for a CJK ideograph, None for digits, spaces, symbols and punctuation."""
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, '')
    if name.startswith('LATIN'):
        return 'en'
    if name.startswith('CJK UNIFIED IDEOGRAPH') or name.startswith('CJK COMPATIBILITY IDEOGRAPH'):
        return 'zh'
    return 'other'                                   # Greek, Cyrillic, ... count as words of another language


def words_scratch(text):
    """Split text into (word, language) pairs. A run of Latin letters is one English word.
    Chinese is written without spaces, so each Han character counts as one word."""
    out, cur, cur_lang = [], '', None
    for ch in text:
        s = script_of(ch)
        if s in ('en', 'other'):                     # letters that build a word
            if cur and cur_lang != s:                 # a change of script ends the current word
                out.append((cur, cur_lang)); cur = ''
            cur, cur_lang = cur + ch, s
            continue
        if cur:                                       # a space, digit, symbol or Han character ends it
            out.append((cur, cur_lang)); cur = ''
        if s == 'zh':
            out.append((ch, 'zh'))                    # one Han character = one word
    if cur:
        out.append((cur, cur_lang))
    return out


def lang_reward_scratch(cot, target):
    """Reward_language = Num(Words_target) / Num(Words). A text with no words at all gets 0."""
    ws = words_scratch(cot)
    if not ws:
        return 0.0, 0, 0
    n_target = sum(1 for _, lang in ws if lang == target)
    return n_target / len(ws), n_target, len(ws)
```

**Method 2: the `regex` library.** This is an extra package (`pip install regex`), not Python's own `re`. It understands Unicode script classes: `\p{Han}` matches a Chinese character and `\p{Latin}` a Latin letter. One pattern finds all the words at once. The two methods can differ on rare characters. The wide letter `Ａ` is Latin for Method 2, but its name starts with "FULLWIDTH", so Method 1 calls it "other".

```python
import regex

WORD = regex.compile(r'\p{Han}|\p{Latin}+|[^\P{L}\p{Latin}\p{Han}]+')   # one Han char, a Latin run, or a run of other letters


def lang_reward_regex(cot, target):
    ws = WORD.findall(cot)
    if not ws:
        return 0.0, 0, 0
    pat = {'en': r'\p{Latin}+', 'zh': r'\p{Han}'}[target]
    n_target = sum(1 for w in ws if regex.fullmatch(pat, w))
    return n_target / len(ws), n_target, len(ws)
```

We ran both on four thinking parts: English for English, English drifting into Chinese, Chinese with two English words, and English for a Chinese question. The output (`results/r1_part5_lang_stdout.txt`):

```text
tiny example: how Method 1 splits case B
  words: First/en of/en is/en 然/zh 后/zh 是/zh 所/zh 以/zh Let/en me/en check/en

A: English question, English thinking
  target=en  method 1: 13/13 = 1.000   method 2: 13/13 = 1.000   agree: True
B: English question, thinking drifts into Chinese
  target=en  method 1: 6/11 = 0.545   method 2: 6/11 = 0.545   agree: True
C: Chinese question, Chinese thinking with two English terms
  target=zh  method 1: 12/14 = 0.857   method 2: 12/14 = 0.857   agree: True
D: Chinese question, thinking all in English
  target=zh  method 1: 0/9 = 0.000   method 2: 0/9 = 0.000   agree: True

both methods agree on all 4 strings: True
```

![The terminal output of r1_part5_lang.py: both methods agree on all four strings, and the summed rewards and advantages of a group of four answers](/img/papers/deepseek-r1/p5-lang-run.png)

Case D is the interesting one. The thinking is perfect English and fully correct, but the question was in Chinese, so the reward is 0. The reward is not "prefer English". It is "answer in the language you were asked in". The paper's later limitations section notes that R1 is tuned for Chinese and English only. A question in a third language can still get English thinking.

<figure class="fig sketch"><svg viewBox="0 0 600 320" role="img" aria-label="A number line of the language reward from 0 to 1. Chinese question with English thinking: 0.000. English question that drifts into Chinese: 0.545. Chinese thinking with two English terms: 0.857. English question with English thinking: 1.000."><text class="sk-t sk-b" x="300" y="28" font-size="22" text-anchor="middle">language reward, from 0 to 1</text><path class="sk-l0 sk-thick" d="M59 129.4 C156.9 131.7, 252.1 131.5, 539.3 129.4 M59.7 129.9 C227.3 132.5, 395.8 132.5, 540 129.7"/><circle class="sk-fbad" cx="60" cy="130" r="10"/><path class="sk-lbad" d="M65.1 121 C66.9 122, 67.7 124.8, 68.5 126.6 C69.3 128.5, 70.3 130.1, 69.8 132.1 C69.3 134, 67.6 136.9, 65.7 138.3 C63.7 139.8, 60.1 141, 57.9 140.7 C55.7 140.4, 53.6 138.2, 52.6 136.6 C51.5 135, 51.8 133, 51.6 130.9 C51.4 128.9, 50.5 126, 51.4 124.3 C52.3 122.6, 54.8 121.3, 57.1 121 C59.5 120.7, 63.8 121.9, 65.5 122.5 C67.2 123.2, 67.2 124.5, 67.3 124.7 M62.1 120.7 C63.9 121.3, 65.5 123.7, 67 125.6 C68.4 127.4, 71.3 129.8, 70.9 131.6 C70.6 133.3, 66.6 134.9, 64.9 136.3 C63.2 137.6, 62.5 139.8, 60.8 139.9 C59.1 139.9, 56.1 138.1, 54.6 136.6 C53.2 135.1, 52.7 133, 52.3 130.9 C51.8 128.7, 51.1 125.5, 51.9 123.8 C52.6 122.2, 54.9 121.5, 56.8 121 C58.6 120.5, 62.1 121.2, 63 120.9 C63.8 120.5, 62.1 118.9, 61.8 119"/><circle class="sk-f2" cx="321.6" cy="130" r="10"/><path class="sk-l2" d="M322.8 120.1 C324.7 120.5, 327.8 121.6, 329.4 123.2 C330.9 124.9, 332.2 127.8, 332.1 130.1 C331.9 132.3, 330.1 135.2, 328.6 136.9 C327.2 138.6, 325.7 139.6, 323.6 140.1 C321.5 140.6, 317.8 140.7, 316 139.7 C314.3 138.7, 313.3 136.4, 312.9 134.3 C312.5 132.1, 313 129.2, 313.6 127 C314.3 124.8, 314.8 122.2, 316.8 121.1 C318.8 120, 324 120.5, 325.6 120.4 C327.3 120.3, 327 120.2, 326.8 120.5 M324.3 120.9 C326.4 121.6, 328.6 122.9, 329.8 124.5 C330.9 126, 331.6 128, 331.3 130.1 C331.1 132.1, 329.4 135.3, 328 136.8 C326.6 138.2, 324.7 138.2, 323 138.7 C321.3 139.2, 319.3 140.3, 317.8 139.7 C316.4 139, 315.5 137, 314.3 135.1 C313.2 133.1, 310.9 130, 311 127.9 C311.2 125.7, 313 123.2, 315.2 122 C317.3 120.7, 322.7 120.3, 324.1 120.2 C325.4 120.2, 323.5 121.6, 323.2 121.4"/><circle class="sk-f1" cx="471.36" cy="130" r="10"/><path class="sk-l1" d="M470.6 120 C472.5 119.7, 474.1 121.2, 475.6 122.5 C477.1 123.8, 478.9 125.9, 479.5 128 C480.1 130, 480 133.1, 479.2 134.8 C478.5 136.6, 476.9 137.8, 475.1 138.7 C473.2 139.5, 470.1 140.5, 468.1 139.9 C466.1 139.3, 464 136.8, 463.1 135.2 C462.1 133.5, 462.2 132.2, 462.5 130 C462.8 127.8, 463.5 123.6, 465 122 C466.6 120.3, 470.5 120.4, 471.7 119.9 C472.9 119.4, 472.2 118.6, 472.1 118.9 M471.4 118.1 C473.1 117.7, 475.8 118.5, 477.2 120.2 C478.6 122, 479.3 126.3, 479.7 128.6 C480 130.8, 480.2 131.8, 479.1 133.8 C478 135.7, 474.9 139.6, 473.3 140.5 C471.7 141.4, 470.7 140, 469.3 139.2 C467.9 138.4, 466 137.6, 464.8 135.9 C463.5 134.1, 461.8 130.8, 461.9 128.7 C462 126.6, 463.8 124.6, 465.2 123.2 C466.5 121.7, 468.7 120.3, 470 119.9 C471.3 119.5, 472.4 120.6, 472.7 120.8"/><circle class="sk-f3" cx="540" cy="130" r="10"/><path class="sk-l3" d="M537.5 120.8 C539.1 119.9, 540.9 119.7, 542.5 120.2 C544.2 120.7, 546 121.8, 547.3 123.9 C548.6 125.9, 550.2 129.9, 550.2 132.4 C550.2 134.9, 548.8 137.2, 547.3 138.7 C545.9 140.2, 543.4 141.7, 541.4 141.5 C539.3 141.4, 536.7 139.2, 534.9 137.8 C533.2 136.5, 531.4 135.2, 531.1 133.2 C530.7 131.2, 531.3 127.8, 532.7 125.6 C534.1 123.4, 538 120.8, 539.6 120 C541.1 119.2, 541.8 120.5, 541.7 120.7 M537.3 118.9 C539.2 118, 541.3 118.1, 543.4 119.5 C545.5 120.9, 549 124.7, 549.9 127.1 C550.8 129.5, 549.5 131.9, 548.8 133.9 C548.1 135.8, 547.2 137.4, 545.7 138.8 C544.2 140.1, 541.6 142.2, 539.7 141.8 C537.8 141.4, 535.6 138.6, 534.3 136.5 C533 134.5, 531.9 131.6, 531.9 129.7 C531.9 127.7, 533.2 126.3, 534.2 124.6 C535.2 123, 537.5 120.6, 538.1 119.9 C538.7 119.2, 538 120.6, 537.9 120.5"/><text class="sk-t sk-cq" x="321.6" y="76" font-size="19.5" text-anchor="middle">drifts into Chinese</text><text class="sk-t sk-b" x="321.6" y="106" font-size="21" text-anchor="middle">0.545</text><text class="sk-t sk-cq" x="592" y="76" font-size="19.5" text-anchor="end">all English</text><text class="sk-t sk-c3 sk-b" x="592" y="106" font-size="21" text-anchor="end">1.000</text><text class="sk-t sk-cbad sk-b" x="10" y="168" font-size="21" text-anchor="start">0.000</text><text class="sk-t sk-cq" x="10" y="196" font-size="19.5" text-anchor="start">Chinese question,</text><text class="sk-t sk-cq" x="10" y="222" font-size="19.5" text-anchor="start">English thinking</text><text class="sk-t sk-b" x="471.36" y="168" font-size="21" text-anchor="middle">0.857</text><text class="sk-t sk-cq" x="471.36" y="196" font-size="19.5" text-anchor="middle">Chinese, two</text><text class="sk-t sk-cq" x="471.36" y="222" font-size="19.5" text-anchor="middle">English terms</text><text class="sk-t" x="300" y="270" font-size="20" text-anchor="middle">The reward is not "prefer English".</text><text class="sk-t sk-b" x="300" y="300" font-size="20" text-anchor="middle">It is "use the language of the question".</text></svg><figcaption>In short: the four cases on a line from 0 to 1. English thinking for a Chinese question gets 0.000, the drift into Chinese 0.545, Chinese with two English terms 0.857, and English for an English question 1.000. The reward pays for the language of the question, not for English.</figcaption></figure>

### Summing the two rewards

> [!PAPER] · §2.3.2 · page 10
> [![The cost of the language reward: ablation experiments show a slight degradation in the model's performance, but this reward aligns with human preferences and makes the output more readable; the accuracy reward and the language consistency reward are directly summed to form the final reward, and RL runs until convergence on reasoning tasks](/img/papers/deepseek-r1/p5-lang-cost.png)](/img/papers/deepseek-r1/p5-lang-cost.png)
>
> **What it says:** "ablation experiments show that such alignment results in a slight degradation in the model's performance, this reward aligns with human preferences, making it more readable." The two rewards are combined "by directly summing them to form the final reward", and RL runs "until it achieves convergence on reasoning tasks."
>
> **What it means:**
>
> This is an honest trade: the authors accept slightly lower scores for text that people can read. They do not say why the scores drop. Maybe some ideas are easier for the model in one language, but nobody tested that here.
>
> "Directly summing" is the simplest way to join two rewards. An answer's reward becomes accuracy (0 or 1) plus language (0 to 1). No weights, no tuning. The v1 paper does not say whether the format reward of R1-Zero is still added. The phrase "the same large-scale reinforcement learning training process" suggests it is. We leave it out: if every answer in a group has the right format, it adds the same number to all and changes no advantage.

How large is the price? The v1 paper gives no numbers. The long version repeats the experiment on a small model, DeepSeek-R1-Distill-Qwen-7B, and draws it as Figure 7. We read the points from the coordinates in the PDF and averaged the last ten, steps 4,100 to 5,000:

| Figure 7, mean of the last ten points | with the language reward | without it |
|---|---|---|
| language consistency | 0.987 | 0.895 |
| LiveCodeBench pass@1 | 0.479 | 0.487 |
| AIME accuracy | 0.594 | 0.606 |

So the reward keeps the language clean. In this window both scores are about one point lower, but the choice of window matters. Over all 50 points, the coding score is 1.4 points lower with the reward, while AIME is 0.4 points higher. The authors call the maths scores comparable and the loss on code slight. There is one run for each line, so these numbers cannot show how much is chance. This is a 7B model, not R1 itself.

Here is the sum as an equation. The symbols are ours; v1 has only the words "directly summing":

$$
r_i = r_i^{\text{acc}} + R_{\text{language}}(o_i)
$$

Here $$r_i$$ is the reward of answer $$o_i$$, the $$i$$-th answer in a group. The accuracy part $$r_i^{\text{acc}}$$ is 1 if its final answer is right and 0 if not. The last term is the language reward of its thinking. So the reward now ranges from 0 to 2.

Why does a small extra number change anything? Because GRPO compares answers inside a group. We took four answers to "What is 15% of 80?": right in English, right but mixed, wrong in English, wrong and mixed. Then we computed the GRPO advantage of Part 2 twice: with the summed reward and with accuracy alone.

```text
final reward of §2.3.2 for a group of 4 answers to the English question (accuracy 1 or 0, plus language)
  right, English  accuracy=1  language=1.000  reward=2.000  advantage=+1.097
  right, mixed    accuracy=1  language=0.545  reward=1.545  advantage=+0.449
  wrong, English  accuracy=0  language=1.000  reward=1.000  advantage=-0.328
  wrong, mixed    accuracy=0  language=0.375  reward=0.375  advantage=-1.219
  accuracy alone gives advantages +0.866, +0.866, -0.866, -0.866 : the two right answers look the same
  (advantages from group_advantages() of r1_part2_grpo.py: std over G - 1, eps 1e-4)
```

The fourth answer mixes more than case B: only 0.375 of its thinking words are English. Check the first advantage by hand. The four rewards are 2, 1.545, 1 and 0.375, with mean 1.230 and standard deviation 0.702. So the first advantage is $$(2 - 1.230)/0.702 = +1.097$$.

The advantages come from the same `group_advantages()` function as in [Part 2](r1-the-group-baseline-and-the-code.md#grpo-in-code-two-ways), so the standard deviation divides by $$G - 1$$. That is why accuracy alone gives $$\pm 0.866$$ here and not $$\pm 1$$.

With accuracy alone, the clean answer and the mixed answer get the same push, +0.866. With the sum, the clean one gets +1.097 and the mixed one only +0.449. In this group both are still pushed up, because both are above the group's mean reward. That is not guaranteed, as we see next.

### One mixed answer in a clean group

Take a group where all $$G$$ answers are right, and all but one are clean. The clean ones have the reward 2. The mixed one has $$2 - d$$, where $$d$$ is the share of its words in the wrong language. What is its advantage?

1. The mean reward is $$2 - d/G$$, because one answer in $$G$$ misses $$d$$.
2. The mixed answer lies $$d - d/G = d\,(G-1)/G$$ below the mean. Each clean answer lies $$d/G$$ above it.
3. The squares of these distances add up to $$d^2 (G-1)^2/G^2 + (G-1)\,d^2/G^2 = d^2 (G-1)/G$$.
4. Our code divides that sum by $$G - 1$$ and takes the root, so the standard deviation is $$d/\sqrt{G}$$.

Now divide the distance by the standard deviation. The $$d$$ cancels:

$$
A_{\text{mixed}} = \frac{-d\,(G-1)/G}{d/\sqrt{G}} = -\frac{G-1}{\sqrt{G}}, \qquad A_{\text{clean}} = \frac{d/G}{d/\sqrt{G}} = \frac{1}{\sqrt{G}} .
$$

For four answers with the rewards 2, 2, 2 and 1.545, the mixed one gets $$-3/2 = -1.5$$ and each clean one gets $$+0.5$$. For a group of 16 it is $$-15/4 = -3.75$$ against $$+0.25$$.

This derivation is ours, and its message is a surprise. If only one answer slips, the size of the slip hardly matters. One Chinese word in a hundred is pushed down almost as hard as half a text in Chinese.

"Hardly", because code adds $$10^{-4}$$ to the standard deviation. The advantage is then $$-\frac{G-1}{\sqrt{G}} \cdot \frac{d}{d + 10^{-4}\sqrt{G}}$$. For $$G = 16$$ and $$d = 0.01$$ it is -3.61 in place of -3.75. For a tiny slip of $$d = 0.0001$$ it is only -0.75. So the size cancels when $$d$$ is much larger than $$10^{-4}\sqrt{G}$$.

GRPO divides by the spread of the group. If all answers are right and a single one is mixed, the size of its gap nearly cancels. For a group of 16, that holds when the gap is much larger than 0.0004. What is left is mostly the fact that it is lower. That is why a reward worth at most 1 point can change a style.

The answer was right, and it is still pushed down. That is one way in which readability can cost a little accuracy.

### When a right and a wrong answer tie

What does the sum do to right and wrong answers? Accuracy adds 1, and the language reward adds at most 1. So a right answer never gets a lower reward than a wrong one, but the two can tie. A right answer with language reward 0 gets a reward of 1. So does a wrong answer with language reward 1. Then GRPO cannot tell them apart.

The long version gives the settings of this stage. They are not in v1.

> [!PAPER] DeepSeek-AI, arXiv v2 (2026, long version) · §3.2.1 · page 7
> [![Training details of the first RL stage in the long version: learning rate 3e-6, KL coefficient 0.001, GRPO clip ratio 10, temperature 1, 16 outputs per question with a maximum length of 32,768, 32 unique questions per step, and the language consistency reward written as Equation 7, the number of target-language words over the number of words](/img/papers/deepseek-r1/p5-long-rl1.png)](/img/papers/deepseek-r1/p5-long-rl1.png)
>
> **What it says:** "we set the learning rate to 3e-6, the KL coefficient to 0.001", the clip ratio $$\varepsilon$$ to 10 and the temperature to 1. "For each question, we sample 16 outputs with a maximum length of 32,768." The language reward is "the proportion of target language words in the CoT", Equation 7.
>
> **What it means:**
>
> These are the numbers v1 leaves out of Part 2's GRPO equation. The group size is 16: each question gets 16 answers, and each answer is compared with the other 15. The KL coefficient $$\beta$$ is 0.001, a very light leash to the reference model. Each answer may run to 32,768 tokens, room for very long thinking.
>
> The clip ratio of 10 is unusual. The PPO paper found 0.2 best in its tests, and the GRPO trainer of the TRL library starts from 0.2. A clip of 10 almost turns the clip off, as we compute below. The text after the crop says only that the value "plays a crucial role in training": too low cuts the gradient of many tokens, too high makes training unstable.

What does a clip ratio of 10 allow? The clip of [Equation 1](r1-the-grpo-objective.md#equation-1-term-by-term) works on the ratio $$\rho$$, new probability over old probability. We read it for one token, as in DeepSeekMath and in our code. It does not hold the ratio itself. It stops paying for a change once the ratio leaves an interval:

$$
1 - \varepsilon \le \rho \le 1 + \varepsilon: \qquad \varepsilon = 0.2 \Rightarrow [0.8,\ 1.2], \qquad \varepsilon = 10 \Rightarrow [-9,\ 11] .
$$

A ratio of two probabilities is never negative. So with $$\varepsilon = 10$$ the lower limit, -9, can never act. The upper limit acts only when a probability becomes more than 11 times as large as before.

The objective takes the smaller of $$\rho A$$ and the clipped ratio times $$A$$, so each limit works for one sign. For a good answer with $$A = 1$$, a rise from 0.10 to 0.13 has the ratio 1.3. With 0.2 it is paid as 1.2, and there is no more push. With 10 it is paid in full. For a bad answer the lower limit is the one that counts, so with 10 a bad answer is never clipped at all.

R1's printed equation writes the ratio for the whole answer, which is the product of its token ratios. That changes the picture: 300 tokens with a ratio of 1.01 each give $$1.01^{300} = 19.8$$, far above 11. The paper explains its choice of 10 by the gradient of many tokens, which fits the reading for one token.

## Stage 3: Rejection sampling and SFT {§2.3.3}

<figure class="fig"><svg viewBox="0 0 840 300" role="img" aria-label="The four stages of DeepSeek-R1: cold-start SFT, reasoning RL, rejection sampling with SFT on 800k samples, and RL for all scenarios; stage 3 is highlighted."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><rect class="box-ghost" x="43.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="105.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="105.0" y1="48.0" x2="105.0" y2="88.0" marker-end="url(#ah)"/><rect class="box-ghost" x="463.0" y="14.0" width="124.0" height="34.0" rx="8"/><text class="t-tick" x="525.0" y="36.0" text-anchor="middle">DeepSeek-V3-Base</text><line class="edge" x1="525.0" y1="48.0" x2="525.0" y2="88.0" marker-end="url(#ah)"/><text class="t-muted" x="595.0" y="72.0" text-anchor="start">a fresh start</text><rect class="box" x="15.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="27.0" y="116.0" text-anchor="start">1  Cold start</text><text class="t-note" x="27.0" y="140.0" text-anchor="start">SFT of V3-Base on</text><text class="t-note" x="27.0" y="158.0" text-anchor="start">thousands of long</text><text class="t-note" x="27.0" y="176.0" text-anchor="start">readable CoT examples</text><line class="grid" x1="25.0" y1="190.0" x2="185.0" y2="190.0"/><text class="t-tick" x="27.0" y="212.0" text-anchor="start">no reward (SFT)</text><line class="edge" x1="197.0" y1="158.0" x2="222.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="225.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="237.0" y="116.0" text-anchor="start">2  Reasoning RL</text><text class="t-note" x="237.0" y="140.0" text-anchor="start">GRPO, as for R1-Zero</text><text class="t-note" x="237.0" y="158.0" text-anchor="start">maths, code, science,</text><text class="t-note" x="237.0" y="176.0" text-anchor="start">logic prompts</text><line class="grid" x1="235.0" y1="190.0" x2="395.0" y2="190.0"/><text class="t-tick" x="237.0" y="212.0" text-anchor="start">rules + language</text><line class="edge-dim" x1="407.0" y1="158.0" x2="432.0" y2="158.0" marker-end="url(#ah)"/><rect class="box-on" x="435.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-on" x="447.0" y="116.0" text-anchor="start">3  Rejection sampling</text><text class="t-note" x="447.0" y="140.0" text-anchor="start">600k reasoning +</text><text class="t-note" x="447.0" y="158.0" text-anchor="start">200k non-reasoning</text><text class="t-note" x="447.0" y="176.0" text-anchor="start">= 800k; SFT of V3-Base</text><line class="grid" x1="445.0" y1="190.0" x2="605.0" y2="190.0"/><text class="t-tick" x="447.0" y="212.0" text-anchor="start">filters, 2 epochs</text><line class="edge" x1="617.0" y1="158.0" x2="642.0" y2="158.0" marker-end="url(#ah)"/><rect class="box" x="645.0" y="92.0" width="180.0" height="132.0" rx="10"/><text class="t-title" x="657.0" y="116.0" text-anchor="start">4  RL, all scenarios</text><text class="t-note" x="657.0" y="140.0" text-anchor="start">reasoning: rules</text><text class="t-note" x="657.0" y="158.0" text-anchor="start">general: reward</text><text class="t-note" x="657.0" y="176.0" text-anchor="start">models</text><line class="grid" x1="655.0" y1="190.0" x2="815.0" y2="190.0"/><text class="t-tick" x="657.0" y="212.0" text-anchor="start">helpful + harmless</text><text class="t-muted" x="420.0" y="246.0" text-anchor="middle">its answers, not its weights</text><line class="edge" x1="735.0" y1="226.0" x2="735.0" y2="258.0" marker-end="url(#ah)"/><rect class="box-1" x="680.0" y="260.0" width="110.0" height="32.0" rx="8"/><text class="t-s1" x="735.0" y="281.0" text-anchor="middle">DeepSeek-R1</text><text class="t-on" x="525.0" y="84.0" text-anchor="middle">you are here</text></svg><figcaption>Stage 3 turns the RL checkpoint into a writer of data, then fine-tunes a fresh copy of DeepSeek-V3-Base on 800k samples.</figcaption></figure>

### What rejection sampling means

The name comes from statistics. Suppose you want random points from a strange shape, but you only know how to draw points from a simple box around it. Throw points into the box at random. Keep the points that land inside the shape, and reject the rest. What you keep is a fair sample of the shape. 

<figure class="fig sketch"><svg viewBox="0 0 600 372" role="img" aria-label="A box with ten points thrown into it. An odd shape in the box holds four of them. Those four are kept, the other six are rejected."><path class="sk-f0" d="M24 20L356 20Q360 20 360 24L360 286Q360 290 356 290L24 290Q20 290 20 286L20 24Q20 20 24 20Z"/><path class="sk-l0" d="M22.5 19.1 C91.7 21.8, 156.9 21.6, 354.8 19.1 M23.6 19.9 C139.3 22.7, 256.5 22.7, 356 19.5 M356 20 C357.8 18.6, 359.7 21, 360.5 25.7 M356.7 20.6 C361.1 19.5, 360.5 21, 360.7 26.2 M360 25.5 C361.5 106.3, 361.9 185.8, 359.7 287.6 M359.4 24.1 C357.4 94.7, 358.5 164.1, 360.3 286.7 M360 286 C358.6 288.3, 357.7 289.9, 354.7 292.2 M361.3 286.6 C358.9 287.3, 356.2 291, 353.7 287.7 M356.1 289.7 C235.5 292.3, 112.5 291.2, 25.5 290.9 M355.3 290.7 C275.9 289.1, 194.9 289.3, 24.7 289.9 M24 290 C22.9 291.8, 22 288.2, 18.3 284.6 M25.5 288.3 C21.8 292.1, 19 289.8, 22.3 287.2 M19.7 287.3 C21.5 197.6, 21.2 113.5, 20.4 25 M19.6 285.1 C17.9 188.5, 18.3 92.3, 20.2 24.5 M20 24 C20.7 23, 21.9 18.4, 25.3 18 M20.8 25.6 C21.5 20.6, 22.1 20.8, 25.6 21.7 M24 20 C24 20, 24 20, 24 20 M24 20 C24 20, 24 20, 24 20"/><path class="sk-f3" d="M112 90L206 60L292 112L268 196L196 178L128 226L80 160Z"/><path class="sk-l3" d="M112.9 91.9 C130 82.5, 151.1 77.4, 205.6 61.3 M111.8 89 C147.8 77.8, 181.7 68.2, 206.4 58.9 M204.1 60 C233.4 76.6, 264.4 95.4, 293.2 110.9 M205.3 60.7 C236.6 77.9, 264.4 94.9, 292.3 111.8 M290.3 112.3 C281.2 140.1, 276 167.1, 268.8 194.6 M291.4 111.8 C286.4 128.4, 280.4 147.8, 268.6 195.3 M268.3 195.7 C246.7 193.1, 223.5 185.3, 194.6 178.4 M268.8 197.1 C246.6 189.8, 224.3 184.2, 196.6 179 M196.5 178 C171.8 196.1, 145.6 213.9, 127.9 228 M195.4 177.5 C182.1 187.6, 167.9 197.2, 127.9 226.5 M128.2 226.9 C116 206.2, 102.2 190, 79.6 160.7 M128.1 225.6 C110.6 203.1, 94.5 179.3, 79.3 159.9 M79.1 161.2 C93 135.1, 102.9 111.8, 110.4 89.2 M80 159.3 C86.5 142.5, 93.7 127.7, 111.2 90.3"/><circle class="sk-f3" cx="140" cy="122" r="7.5"/><path class="sk-l3" d="M140.7 114.6 C142.1 114.9, 144.7 115.6, 146 116.8 C147.2 118.1, 148.2 120.3, 148.1 122 C148 123.8, 146.3 125.9, 145.3 127.2 C144.2 128.5, 143.2 129.2, 141.6 129.6 C140 129.9, 137 130.2, 135.6 129.5 C134.3 128.8, 133.8 127, 133.5 125.4 C133.3 123.8, 133.7 121.6, 134.2 119.9 C134.7 118.2, 134.8 116.2, 136.4 115.3 C137.9 114.5, 142 114.9, 143.3 114.8 C144.6 114.7, 144.3 114.5, 144.1 114.7 M142.4 115.5 C144 116.1, 145.6 117.1, 146.4 118.2 C147.2 119.3, 147.7 120.7, 147.4 122.2 C147.1 123.7, 145.6 126.2, 144.6 127.2 C143.5 128.2, 142.1 127.8, 140.9 128.2 C139.7 128.6, 138.3 129.7, 137.3 129.4 C136.3 129, 135.9 127.6, 134.9 126.1 C134 124.6, 131.7 122.3, 131.7 120.7 C131.7 119, 133.1 117.1, 134.8 116.1 C136.6 115.2, 141.1 114.8, 142.1 114.8 C143.2 114.8, 141.5 116.1, 141.3 115.9"/><circle class="sk-f3" cx="208" cy="100" r="7.5"/><path class="sk-l3" d="M207.5 92.6 C208.9 92.4, 209.9 93.6, 210.9 94.6 C212 95.6, 213.4 97.2, 213.9 98.7 C214.3 100.2, 214.2 102.5, 213.7 103.8 C213.2 105, 212.1 105.7, 210.7 106.4 C209.3 107, 206.8 107.8, 205.3 107.4 C203.8 106.9, 202.3 104.9, 201.6 103.7 C201 102.5, 201.2 101.9, 201.5 100.2 C201.8 98.6, 202.2 95.1, 203.3 93.8 C204.5 92.5, 207.6 92.9, 208.5 92.5 C209.3 92.1, 208.8 91.2, 208.7 91.4 M208.1 90.7 C209.3 90.3, 211.4 90.9, 212.4 92.3 C213.4 93.7, 213.8 97.4, 214 99.1 C214.2 100.8, 214.5 101, 213.7 102.5 C212.8 104, 210.2 107.4, 209.1 108.1 C207.9 108.8, 207.6 107.3, 206.7 106.7 C205.7 106.1, 204.4 105.8, 203.4 104.5 C202.5 103.2, 200.9 100.7, 200.9 99.1 C200.9 97.5, 202.4 96.2, 203.4 95.1 C204.3 94, 205.7 92.8, 206.7 92.5 C207.7 92.2, 209.1 93.2, 209.4 93.3"/><circle class="sk-f3" cx="240" cy="150" r="7.5"/><path class="sk-l3" d="M238.4 143.2 C239.5 142.5, 240.6 142.4, 241.8 142.7 C242.9 143, 244.3 143.7, 245.3 145.3 C246.3 146.8, 247.8 150.1, 247.8 152 C247.9 154, 246.8 155.6, 245.7 156.8 C244.7 157.9, 242.9 159.1, 241.3 158.9 C239.7 158.7, 237.7 156.8, 236.4 155.8 C235.1 154.7, 233.6 154.1, 233.4 152.7 C233.1 151.2, 233.7 148.5, 234.8 146.9 C235.8 145.2, 238.7 143.2, 239.8 142.6 C240.9 142, 241.4 143, 241.3 143.3 M237.7 141.5 C239.2 140.7, 240.6 140.7, 242.2 141.8 C243.9 142.9, 247 146.2, 247.7 148.1 C248.4 149.9, 247.1 151.6, 246.6 153 C246 154.5, 245.5 155.5, 244.4 156.5 C243.4 157.6, 241.5 159.5, 240.1 159.2 C238.7 158.9, 237.1 156.4, 236.1 154.8 C235.1 153.2, 234.3 151, 234.3 149.6 C234.3 148.2, 235.3 147.5, 236 146.3 C236.7 145.1, 238.2 143, 238.6 142.5 C238.9 141.9, 238.4 143.1, 238.3 143"/><circle class="sk-f3" cx="122" cy="186" r="7.5"/><path class="sk-l3" d="M124.6 180.2 C126.1 180.6, 128 180.9, 128.7 182.3 C129.3 183.6, 128.8 186.6, 128.4 188.1 C128 189.5, 127.4 190.1, 126.3 190.9 C125.2 191.8, 123 193.4, 121.6 193.4 C120.2 193.4, 119 192.2, 117.9 191.1 C116.7 190, 115.1 188.4, 114.9 186.7 C114.6 185, 115.4 182.3, 116.2 181 C117 179.7, 117.9 178.9, 119.5 178.9 C121.2 178.8, 125 180.2, 126.1 180.6 C127.2 181, 126.3 181.3, 126.1 181.2 M120.8 179.2 C122.3 178.7, 124.1 177.6, 125.3 178.3 C126.5 179, 127.3 182.2, 127.9 183.5 C128.6 184.8, 129.6 184.9, 129.3 186 C129.1 187.1, 127.4 188.9, 126.4 190.1 C125.5 191.3, 124.8 193.3, 123.5 193.3 C122.3 193.4, 120.4 191.6, 118.9 190.4 C117.5 189.1, 115.1 187, 114.6 186 C114 184.9, 114.6 185.1, 115.6 184 C116.5 182.9, 119.6 180.1, 120.5 179.4 C121.3 178.7, 120.6 179.5, 120.5 179.7"/><path class="sk-lbad sk-thick" d="M45.1 54.6 C48.9 56.1, 53 61.9, 63.9 71.2 M45.5 53.4 C49.9 59.2, 53.7 62.1, 62.5 69.8"/><path class="sk-lbad sk-thick" d="M59.8 53.4 C60.3 55.3, 53.4 62.3, 44.8 69.4 M61.9 54.8 C56.2 59, 52.6 63.8, 47 69.5"/><path class="sk-lbad sk-thick" d="M310.9 48.3 C312.2 55, 315.9 54.5, 326.1 68.1 M310.3 50 C315.9 55.3, 319.6 59.8, 325.2 65.2"/><path class="sk-lbad sk-thick" d="M325.7 51.6 C323.7 53.9, 320.7 54.6, 311.4 66.3 M326.7 49.2 C320.4 55.5, 315.4 61.9, 309.7 64.9"/><path class="sk-lbad sk-thick" d="M316.4 170.4 C319.6 173.1, 322.7 175, 332.4 184.5 M319.1 170.5 C323.3 175.8, 329.1 181.9, 334.1 186.9"/><path class="sk-lbad sk-thick" d="M335.6 169.3 C331.1 172.2, 327.5 175.3, 317.7 187.2 M333.3 169.7 C329 175.9, 322.5 181.8, 318.6 186.6"/><path class="sk-lbad sk-thick" d="M50.3 242.1 C55.4 245.1, 57.9 249.5, 67 259.4 M49.6 242.9 C53.6 246.7, 56.1 251.2, 67.1 260.3"/><path class="sk-lbad sk-thick" d="M65.1 245.4 C62.4 248.4, 58.4 249.5, 47.9 262 M66 244.3 C62.2 246.8, 59.6 251.1, 49.3 260.1"/><path class="sk-lbad sk-thick" d="M203.8 238.3 C210.7 241.6, 212.8 244, 221.3 254.3 M206.4 237.5 C209 241.2, 213.6 245.2, 221.8 253.8"/><path class="sk-lbad sk-thick" d="M222.9 237.1 C217.8 240.6, 217.6 244.2, 206.6 252.5 M222.8 238.9 C218.4 243.4, 214.4 247.1, 206.3 253.5"/><path class="sk-lbad sk-thick" d="M303.7 244 C308.1 247.7, 309.6 252.5, 321.9 263.1 M303 246.1 C308.9 251.5, 313.5 254.9, 320.7 261.2"/><path class="sk-lbad sk-thick" d="M318.4 247.2 C314.8 251.3, 314 252.9, 302.8 261.4 M319.4 245.3 C314.4 251.4, 308.9 256.8, 303 261"/><text class="sk-t" x="190" y="322" font-size="20" text-anchor="middle">the box: easy to sample</text><circle class="sk-f3" cx="400" cy="84" r="7.5"/><path class="sk-l3" d="M401.3 77.2 C402.7 77.2, 403.8 78.6, 404.8 79.6 C405.8 80.6, 407 81.9, 407.4 83.3 C407.7 84.6, 407.7 86.1, 406.9 87.5 C406.2 89, 404.4 91.3, 402.9 91.9 C401.4 92.5, 399.3 91.7, 397.8 90.9 C396.3 90, 394.5 88.4, 393.9 86.9 C393.2 85.4, 393.6 83.3, 394 81.9 C394.3 80.4, 395 78.8, 396.1 78 C397.2 77.2, 399.4 77.3, 400.4 77.1 C401.4 76.8, 401.8 76.7, 402 76.7 M397.4 75.9 C398.8 75.3, 400.1 76.4, 401.6 77.3 C403 78.2, 405.5 79.8, 406.3 81.3 C407.1 82.8, 406.6 84.8, 406.4 86.4 C406.1 88, 405.6 89.9, 404.8 90.9 C404 91.8, 402.8 92.5, 401.5 92.1 C400.1 91.6, 398.2 89, 396.6 88.1 C395 87.2, 392.5 87.7, 391.9 86.6 C391.3 85.6, 392 83.2, 393.2 81.9 C394.4 80.6, 397.9 79.3, 398.9 78.8 C400 78.3, 399.4 78.9, 399.3 79"/><text class="sk-t sk-c3 sk-b" x="420" y="91" font-size="21" text-anchor="start">4 inside: keep</text><path class="sk-lbad sk-thick" d="M392.3 121 C396.9 125.4, 397.7 129.5, 409.5 138.2 M392.1 121.9 C398 127.8, 402.3 132.6, 407.9 138.6"/><path class="sk-lbad sk-thick" d="M407.1 119.8 C404 124.4, 402.5 129.7, 390.4 136.5 M408.5 121.1 C401.8 127.9, 396.3 134.6, 392.4 138.4"/><text class="sk-t sk-cbad sk-b" x="420" y="137" font-size="21" text-anchor="start">6 outside: drop</text><text class="sk-t sk-b" x="392" y="196" font-size="20" text-anchor="start">For a model:</text><text class="sk-t" x="392" y="224" font-size="20" text-anchor="start">points = answers</text><text class="sk-t" x="392" y="252" font-size="20" text-anchor="start">shape = right ones</text></svg><figcaption>In short: throw ten points into a box. Four land inside the shape and are kept, and six are rejected. The kept points are a fair sample of the shape. For a language model, the box is the model and the shape is "good answers".</figcaption></figure>

Language models use the same idea with answers instead of points. The model is the box: it is easy to sample from. "Good answers" are the shape: we cannot sample them directly, but we can check them. So sample many answers, keep the ones that pass the check, and throw away the rest. Then fine-tune on what you kept, and the model learns from its own best work.

Meta used a form of this for [Llama 2](https://arxiv.org/abs/2307.09288) in 2023. It sampled several answers and kept the one with the best score from a reward model. DeepSeek's [maths paper](https://arxiv.org/abs/2402.03300) of 2024 studies the same idea under the name rejection sampling fine-tuning (RFT).

> [!DEFINITION] Rejection sampling (for language models)
> Generate several answers to each prompt and score each one with a check: a rule, a program or a judge model. Keep only those that pass, and use them as training data for SFT. It turns a model that passes the check some of the time into a data set that passed it every time. The check usually sees only the final answer, so a kept answer can still hold a wrong step.

### What the kept answers look like, in one equation

What does the model learn from data that was filtered like this? The answer is one use of Bayes' rule. Let $$\pi(o \mid q)$$ be the chance that the model writes answer $$o$$ to question $$q$$. Let $$c(o)$$ be the check: 1 if the answer passes and 0 if not.

1. The chance to write $$o$$ **and** keep it is $$\pi(o \mid q)\,c(o)$$.
2. The chance to keep anything at all is the sum of these over all answers. Call it $$p$$. It is the model's pass rate on this question.
3. Among the kept answers, the share of $$o$$ is the first number divided by the second:

$$
P(o \mid q, \text{kept}) = \frac{\pi(o \mid q)\, c(o)}{p}, \qquad p = \sum_{o'} \pi(o' \mid q)\, c(o') .
$$

This is rejection sampling in its simplest form, where the check says only yes or no and every pass is kept. Llama 2's "keep the best one" is a different rule and shifts the proportions toward high scores. A tiny example: the model writes four answers, A, B, C and D, with the chances 0.2, 0.1, 0.4 and 0.3. Only A and B are right. So $$p = 0.3$$, and the kept data has A with $$0.2/0.3 = 0.667$$ and B with $$0.1/0.3 = 0.333$$.

Two things follow. Every answer that fails the check is gone. And A is still twice as common as B, just as before. So the data teaches the model's own way of being right. It cannot teach a solution that the model never writes.

What does it cost? Each try passes with chance $$p$$, so one kept answer takes $$1/p$$ tries on average. That is 3.3 tries here. And if we try only $$n$$ times, all tries fail with chance $$(1-p)^n$$:

$$
\mathbb{E}[\text{tries for one kept answer}] = \frac{1}{p}, \qquad P(\text{at least one kept of } n) = 1 - (1 - p)^n .
$$

With $$p = 0.3$$ and 8 tries, that is $$1 - 0.7^8 = 0.942$$. With $$p = 0.01$$ it is only 0.077. So questions with a low pass rate are less likely to appear in the kept data. In our own run below, four problems drop out, but there every answer to them hit the token limit.

> [!PAPER] · §2.3.3 · page 10
> [![Section 2.3.3: when reasoning-oriented RL converges, the resulting checkpoint is used to collect SFT data for the subsequent round; unlike the cold-start data, which primarily focuses on reasoning, this stage incorporates data from other domains to enhance the model's capabilities in writing, role-playing, and other general-purpose tasks](/img/papers/deepseek-r1/p5-rs-intro.png)](/img/papers/deepseek-r1/p5-rs-intro.png)
>
> **What it says:** "When reasoning-oriented RL converges, we utilize the resulting checkpoint to collect SFT (Supervised Fine-Tuning) data for the subsequent round." This stage adds "data from other domains" for "writing, role-playing, and other general-purpose tasks."
>
> **What it means:**
>
> Stage 2 made a strong reasoner, Dev-2. But it trained only on problems with checkable answers. Its RL gave it no direct practice in writing a cover letter or a translation. Stage 3 adds examples of such tasks.
>
> Note what Dev-2 is used for: to collect data for SFT. It becomes a tool that writes examples. Its weights are not the starting point of the next step.

> [!PAPER] · §2.3.3 · page 10
> [![Reasoning data: reasoning prompts and trajectories from rejection sampling on the RL checkpoint; the previous stage only included data that could be evaluated using rule-based rewards; this stage adds data that uses a generative reward model, feeding the ground-truth and model predictions into DeepSeek-V3 for judgment](/img/papers/deepseek-r1/p5-rs-reasoning.png)](/img/papers/deepseek-r1/p5-rs-reasoning.png)
>
> **What it says:** "We curate reasoning prompts and generate reasoning trajectories by performing rejection sampling from the checkpoint". Stage 2 used only "rule-based rewards", but this stage adds data that uses "a generative reward model by feeding the ground-truth and model predictions into DeepSeek-V3 for judgment."
>
> **What it means:**
>
> Stage 2 used only problems that a program can grade. Rejection sampling can be looser, because it only has to decide keep or drop, once, offline.
>
> So a strong model can be the judge. DeepSeek-V3 reads the question, the reference answer and the model's answer, and says correct or incorrect.
>
> This is safer here than in RL, but not risk-free. In RL, the model trains against the judge for thousands of steps and can learn to fool it. That is reward hacking (Part 3). In rejection sampling, the judge filters data once, offline, so the model cannot keep adapting to the judge's weak spots. But the filter still keeps whatever the judge wrongly marks as correct, and SFT then teaches the model those answers. We put a number on that after this box.

How many wrong answers does an imperfect judge let in? Say a share $$p$$ of the sampled answers is right. The judge accepts a right answer with chance $$t$$ and a wrong one with chance $$f$$. Of all the answers, $$p\,t$$ are right and kept, and $$(1-p)\,f$$ are wrong and kept. So the share of wrong answers in the data is:

$$
P(\text{wrong} \mid \text{kept}) = \frac{(1-p)\,f}{p\,t + (1-p)\,f} .
$$

This is Bayes' rule again. Take a judge that looks good, with $$t = 0.95$$ and $$f = 0.05$$, and a question with $$p = 0.3$$. Then the share is $$0.035 / (0.285 + 0.035) = 0.109$$. The judge is wrong on 5 in 100 of the right answers and on 5 in 100 of the wrong ones. Still, 10.9% of the kept answers are wrong.

On a harder question, with $$p = 0.05$$, half of the kept answers are wrong. These rates are our example; the paper does not report how often DeepSeek-V3 misjudges.

> [!DEFINITION] Generative reward model
> A language model used as a judge. It reads a prompt, a reference and an answer, and writes a verdict in words (here, "correct" or "incorrect"). It differs from a classic reward model, which outputs one number from a special head. The long version prints the judge prompt (Listing 4): it asks DeepSeek-V3 for an analysis, then a JSON verdict.

> [!PAPER] · §2.3.3 · page 10
> [![The filters: because the model output is sometimes chaotic and difficult to read, chain-of-thought with mixed languages, long paragraphs, and code blocks is filtered out; for each prompt, multiple responses are sampled and only the correct ones are retained, for about 600k reasoning related training samples](/img/papers/deepseek-r1/p5-rs-filters.png)](/img/papers/deepseek-r1/p5-rs-filters.png)
>
> **What it says:** "we have filtered out chain-of-thought with mixed languages, long parapraphs, and code blocks. For each prompt, we sample multiple responses and retain only the correct ones. In total, we collect about 600k reasoning related training samples."
>
> **What it means:**
>
> Two sieves, one after the other. The first sieve is correctness: wrong answers go. The second sieve is readability: three kinds of messy thinking go, even when the answer is right. Mixed languages you know. A long paragraph is a wall of text with no breaks. A code block inside the thinking of a maths problem is often the model pasting a program instead of reasoning.
>
> The paper gives no thresholds. How long is "long"? How much mixing is too much? It does not say. It also does not say how many answers "multiple" means, or how many answers it sampled to keep 600k. Our experiment below has to choose these numbers itself.

### Our rejection sampling run

We ran the sampling and filtering part of stage 3 at toy size on the released DeepSeek-R1-Distill-Qwen-1.5B. It is the smallest model that R1's own 800k samples trained (Part 6), so its answers have R1's shape. We took 10 problems: 5 from the GSM8K test set and 5 from MATH-500, one of each difficulty level, picked with a fixed seed. For each problem we sampled 8 answers with the settings of the paper's own tests: temperature 0.6 and top-p 0.95.

The Transformers library also applies its default top-k of 50, which our call does not switch off. The prompt ends with the line "Please reason step by step, and put your final answer within \boxed{}." Each answer could use at most 2,048 new tokens. The run used a Mac with an Apple GPU (MPS).

```python
with torch.no_grad():
    out = model.generate(ids, do_sample=True, temperature=TEMP, top_p=TOP_P, max_new_tokens=MAX_NEW,
                         num_return_sequences=N_SAMPLES, pad_token_id=tok.eos_token_id)
```

First, keep only the correct answers. **Method 1** is our own check: find the last `\boxed{...}`, match its braces by hand, clean both answers with `norm`, and compare.

```python
import re


def norm(s):
    """Make two ways of writing one answer look the same: no spaces, no \\left/\\right, \\dfrac -> \\frac, ..."""
    s = s.strip().strip('$').rstrip('.')
    s = re.sub(r'\\text\{([^}]*)\}', r'\1', s)
    s = re.sub(r'(?<=\d),(?=\d{3}\b)', '', s)                     # 1,000 -> 1000, but the pair -2,1 keeps its comma
    for a, b in [('\\left', ''), ('\\right', ''), ('\\dfrac', '\\frac'), ('\\tfrac', '\\frac'), ('\\!', ''),
                 ('^\\circ', ''), ('^{\\circ}', ''), ('\\$', ''), (' ', '')]:
        s = s.replace(a, b)
    return s


def last_boxed(text):
    """The content of the last \\boxed{...}, with nested braces matched by hand."""
    k = text.rfind('\\boxed{')
    if k < 0:
        return None
    i, depth, start = k + len('\\boxed{'), 1, k + len('\\boxed{')
    while i < len(text) and depth:
        depth += {'{': 1, '}': -1}.get(text[i], 0)
        i += 1
    return text[start:i - 1] if depth == 0 else None


def correct_scratch(text, gold):
    pred = last_boxed(text)
    if pred is None:
        return None, False
    a, b = norm(pred), norm(gold)
    if a == b:
        return pred, True
    try:
        return pred, abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return pred, False
```

**Method 2** is the `math-verify` library, which parses both answers into maths and compares them as expressions. The funnel uses Method 2, and the script prints every answer where the two disagree.

```python
def correct_mv(text, gold):
    from math_verify import parse, verify
    try:
        return bool(verify(parse('$' + gold + '$') or parse(gold), parse(text)))
    except Exception:
        return False
```

Then the three filters, on the thinking part only. The mixed-language filter reuses the language reward from stage 2. The paper gives no thresholds, so these are ours. A language reward below 0.99 is "mixed", and a paragraph of more than 120 words is "long". Here a word is anything between two spaces, so numbers and signs count too.

```python
import re


def paragraph_words(thinking):
    return [len(p.split()) for p in re.split(r'\n\s*\n', thinking) if p.strip()]


def filters(thinking):
    lc, _, _ = lang_reward_scratch(thinking, 'en')
    longest = max(paragraph_words(thinking) or [0])
    return dict(lang=round(lc, 4), longest_para=longest, code='```' in thinking)
```

The run took 11.6 minutes for 80 answers. Here is the score of each group (`results/r1_part5_reject_stdout.txt`):

```text
per problem: correct answers out of 8 (math-verify), mean length in tokens
  gsm8k-1275             correct 8/8   finished 8/8   mean tokens 979
  gsm8k-523              correct 7/8   finished 8/8   mean tokens 1258
  gsm8k-734              correct 4/8   finished 4/8   mean tokens 1695
  gsm8k-1085             correct 8/8   finished 8/8   mean tokens 1429
  gsm8k-59               correct 7/8   finished 7/8   mean tokens 1099
  math500-L1-362         correct 7/8   finished 7/8   mean tokens 1313
  math500-L2-120         correct 0/8   finished 0/8   mean tokens 2048
  math500-L3-396         correct 0/8   finished 0/8   mean tokens 2048
  math500-L4-71          correct 0/8   finished 0/8   mean tokens 2048
  math500-L5-166         correct 0/8   finished 0/8   mean tokens 2048
groups where all 8 rewards are equal (GRPO advantage 0 for every answer): 6 of 10
```

Our limit of 2,048 tokens is the main filter here. On the four harder MATH-500 problems, not one of the 32 answers closed its thinking in time. The paper lets R1 think for up to 32,768 tokens, so our run cannot say what the model would do with more room.

The last line connects back to the cold start. It looks only at one flag, right or not, and the printed words "all 8 rewards" mean that flag. In 6 of our 10 groups, all eight flags were the same. In two groups all were right. In the other four, all 32 answers were cut off, so they got 0 without a check of their maths.

With that flag as the only reward, every advantage in these six groups is 0. Other rewards, such as the language reward, could still tell the answers apart.

If a base model rarely solves a problem, many of its groups look like this. A cold start may make them less common.

Now the funnel. Each line is the number of answers left after one more sieve.

```text
the funnel
   80  sampled   (10 problems)
   42  finished (</think> and an end token)   (6 problems)
   41  correct (math-verify)   (6 problems)
   41  no mixed language (language reward >= 0.99)   (6 problems)
   40  no long paragraph (<= 120 words)   (6 problems)
   39  no code block   (6 problems)

among the 41 correct answers: language reward min 1.000; longest paragraph max 122 words; code blocks 1
paragraphs in their thinking: 923, median 26 words, over 120 words: 1
```

<figure class="fig"><svg viewBox="0 0 840 264" role="img" aria-label="Our rejection-sampling funnel: sampled (10 problems x 8) 80, finished thinking 42, correct 41, no mixed language 41, no long paragraph 40, no code block (kept) 39."><defs><marker id="ah" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path class="arrow" d="M0,0L10,5L0,10z"/></marker><marker id="ah-on" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-on" d="M0,0L10,5L0,10z"/></marker><marker id="ah-2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path class="arrow-2" d="M0,0L10,5L0,10z"/></marker></defs><text class="t-tick" x="210.0" y="36.0" text-anchor="end">sampled (10 problems x 8)</text><g class="mark"><title>sampled (10 problems x 8): 80</title><rect class="box" x="230.0" y="18.0" width="580.0" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="37.0" text-anchor="middle">80</text><text class="t-tick" x="210.0" y="76.0" text-anchor="end">finished thinking</text><g class="mark"><title>finished thinking: 42</title><rect class="box" x="367.8" y="58.0" width="304.5" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="77.0" text-anchor="middle">42</text><text class="t-tick" x="210.0" y="116.0" text-anchor="end">correct</text><g class="mark"><title>correct: 41</title><rect class="s2" x="371.4" y="98.0" width="297.2" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="117.0" text-anchor="middle">41</text><text class="t-tick" x="210.0" y="156.0" text-anchor="end">no mixed language</text><g class="mark"><title>no mixed language: 41</title><rect class="box" x="371.4" y="138.0" width="297.2" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="157.0" text-anchor="middle">41</text><text class="t-tick" x="210.0" y="196.0" text-anchor="end">no long paragraph</text><g class="mark"><title>no long paragraph: 40</title><rect class="box" x="375.0" y="178.0" width="290.0" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="197.0" text-anchor="middle">40</text><text class="t-tick" x="210.0" y="236.0" text-anchor="end">no code block (kept)</text><g class="mark"><title>no code block (kept): 39</title><rect class="s1" x="378.6" y="218.0" width="282.8" height="30" rx="4"/></g><text class="t-strong" x="520.0" y="237.0" text-anchor="middle">39</text></svg><figcaption>Our rejection-sampling funnel on DeepSeek-R1-Distill-Qwen-1.5B: 80 answers sampled, 42 finished their thinking, 41 were correct, and 39 passed the three readability filters.</figcaption></figure>

The two answer checks did not fully agree: they agree on 35 of the 42 finished answers. All seven differences are on one problem:

```text
  methods disagree on math500-L1-362 #0: ours=False math-verify=True pred='\\dfrac{1}{4}' gold='\\frac14'
```

The model wrote `\dfrac{1}{4}` and the reference says `\frac14`. Both mean one quarter. Our string cleaner turns `\dfrac` into `\frac`, so it compares `\frac{1}{4}` with `\frac14`. It does not know that the second is short for the first.

The library math-verify parses both into the number 0.25 and sees they are equal. This is why real pipelines use a parser; the long version names sympy. For answers that rules cannot compare, the paper adds DeepSeek-V3 as a judge.

<figure class="scene3d"><div class="scene3d-box" data-scene="ds_r5_sieve"></div><figcaption>Our 80 real answers as cubes, one column for each of the 10 problems, fall through five sieves. The first sieve holds back 38 answers that did not finish inside 2,048 tokens. The check for right answers holds back 1 more. The three readability sieves hold back 0, 1 and 1. At the bottom are 39 answers, and four problems have none.</figcaption></figure>

Look at the columns and not only at the total. We started with 10 problems, and the kept answers come from 6. The four problems with a pass rate of 0 out of 8 are gone, and three of them are the hardest levels of MATH-500. All 32 of their answers hit our token limit. So we cannot separate hard maths from too little room. With more room, some of those 32 answers could have been right.

The readability filters removed only two answers. All 41 correct answers had a language reward of 1.000 by our check, which looks only at the script. These were English maths questions, so this does not tell us how often the model mixes languages elsewhere.

One answer had a paragraph of 122 words, and one had a code block. We expect the paper's filters to remove far more from a raw RL checkpoint like Dev-2, but the paper gives no counts.

The kept answers become a tiny SFT file, one JSON record per line, with the user's turn and the model's turn. One trap: do not pass these records through the chat template of stage 1. That template cuts the thinking out of every finished old answer, so it would delete the very text that we want to teach. Training code must write the full answer itself, with `<think>`, the thinking, `</think>` and the summary. Here is the shortest record (`results/r1_part5_sft.jsonl`). We cut it at the two marks `[...]` and kept the border between thinking and summary:

```text
{
 "id": "gsm8k-59-7",
 "messages": [
  {
   "role": "user",
   "content": "A raspberry bush has 6 clusters of 20 fruit each and 67 individual fruit scattered across the bush. How many raspberries are there total?\nPlease reason step by step, and put your final answer within \\boxed{}."
  },
  {
   "role": "assistant",
   "content": "<think>\nOkay, so I have this problem about a raspberry bush, and I need to figure out how many raspberries there are in total. Let me read it again: \"A raspberry bush has 6 clusters of 20 fruit each and 67 individual fruit scattered across the bush. [...] So, I'm confident it's 120 + 67 = 187.\n\n**Final Answer**\nThe total number of raspberries is \\boxed{187}.\n</think>\n\nThe raspberry bush has 6 clusters, each containing 20 fruit. [...] Adding these together gives the total number of raspberries:\n\n\\[ 120 + 67 = 187 \\]\n\nThus, the total number of raspberries is \\(\\boxed{187}\\)."
  }
 ]
}
```

Look at its shape. The thinking opens with `<think>`, which the chat template supplies. The model then reads the problem again, works in short paragraphs and writes `</think>` itself. After `</think>` comes a clean summary with the boxed answer. That is the format of stage 1.

DeepSeek ran this same loop at a scale of about 600k kept answers; we kept 39. Our file is for reading only. Its questions come from test sets, so a model trained on it could not be tested on them fairly.

![The terminal output of r1_part5_reject.py: the per-problem scores, the disagreements of the two answer checks, and the funnel](/img/papers/deepseek-r1/p5-reject-run.png)

> [!TAKEAWAYS]
> - Stage 2 adds a language consistency reward: the share of thinking words in the question's language. It is added to the accuracy reward. In a 7B test the code score fell slightly, and the maths score stayed comparable.
> - Take 16 right answers with only one mixed. Its advantage comes close to -3.75 when the language gap is much larger than 0.0004. At a gap of 1 word in 100 it is -3.61.
> - In our code the clip works on each token. With a clip ratio of 10, a token with a positive advantage gets no more push above a ratio of 11. The lower limit never acts. R1's printed equation uses the ratio of the whole answer instead.
> - Stage 3 samples many answers from the RL checkpoint and keeps the correct ones, graded by rules or by DeepSeek-V3 as a judge. Filters remove mixed languages, long paragraphs and code blocks: about 600k samples.
> - If every answer that passes a yes-or-no check is kept, the model's own right answers stay in their old proportions. One kept answer costs $$1/p$$ tries, so questions with a low pass rate are more often missing.
> - Our toy run on the 1.5B distilled model kept 39 of 80 answers, from 6 of 10 problems. Our 2,048-token limit removed most; the three filters removed only two.

**Next:** [the data mix and the last RL stage](r1-data-mix-and-the-last-rl-stage.md#the-data-mix-600k--200k--800k). DeepSeek throws the trained weights away, keeps the data, and starts again.


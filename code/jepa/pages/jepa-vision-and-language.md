---
title: "VL-JEPA: Answer With a Meaning First"
description: "How VL-JEPA answers questions about video by predicting the meaning of the answer, what that saves, where it wins, and where language models stay ahead."
date: 2027-01-02
tags: [jepa, computer-vision, nlp]
series: "JEPA, From the Ground Up"
group: 8
motif: graph
accent: "#4fd1a1"
---
You film a hand on a light switch and ask: "What will happen here if I flip this light switch down?" One person answers "the lamp is turned off". Another answers "room will go dark". Both are right, and the two answers do not share a single word.

A model that is trained to write text is also graded on the exact wording, and not only on the meaning. **VL-JEPA** (December 2025, Meta FAIR with three universities) learns something else. It predicts one point, the meaning of the answer, and both sentences should lie close to that point. In one test on long videos this let the authors write captions 2.85 times less often with the same score.

> [!TIP] The whole idea in one minute
> A normal vision and language model turns a video and a question into words. VL-JEPA turns them into the **embedding** of the answer. Words come later, from a small decoder, and only when somebody needs them. Training compares embeddings with a contrastive loss, so this JEPA does push other answers away. It is strong at finding and naming what happens in a video. It does not replace a model that reasons in text, and its authors say so.

## Two right answers, one target

Take the two answers as words. They share none, so a word by word comparison sees no link between them. The wrong answer "the lamp is turned on" looks much closer to the first one. A model that predicts tokens can learn both answers, but it has to spend capacity on the choice of words.

Now take them as embeddings from a text encoder. A good text encoder puts sentences with the same meaning near each other. The many correct answers become one small area, and one guess can sit in the middle of it.

This closeness is learned, and it is far from perfect. The paper tests whether a sentence is closer to its paraphrase than to a misleading sentence with similar words. VL-JEPA passes in 63.9% of the cases on one test and in 42.9% on another. Both are better than the rivals in the paper.

{{SK:vl_near|The example from the paper. As word sequences the two answers have nothing in common. As embeddings they are neighbours, and one guess is close to both.}}

This is the argument of [predicting meaning](jepa-predict-the-meaning.md), moved to language. Pixels have details that do not matter, such as the grain of a table. Sentences have them too: word order, style, a synonym. The paper calls the token target "ill-posed" for this reason, which means that one input has several acceptable outputs.

There is a condition. It works if the acceptable answers mean nearly the same. If they mean different things, such as "left" and "right", the middle is no answer. The page on [JEPA for text](jepa-text.md) is about that case.

## The four parts

Write $$x$$ for the video and $$y$$ for the answer. The question is a second input. The paper writes $$S_V$$, $$\hat S_Y$$ and $$S_Y$$ for the embeddings. We keep our letters: $$\hat s_y$$ is the predicted embedding of the answer, and $$s_y$$ is the true one.

| Part | What it is | Size | Trained? |
|---|---|---|---|
| X-encoder | V-JEPA 2, ViT-L, 256 × 256 pixels | 304M | frozen, except in the last phase |
| Predictor | the last 8 layers of Llama-3.2-1B | 490M | yes |
| Y-encoder | starts from EmbeddingGemma-300M | about 300M | yes, 20 times slower |
| Y-decoder | turns $$\hat s_y$$ into words | size not given | not part of the main training |

The paper gives 1.6 billion parameters for the whole model. The predictor reads the video tokens and the tokens of the question together. Its causal mask is switched off, so each token may look at all others. The outputs are averaged and mapped to a vector with 1,536 numbers. The Y-encoder maps the answer into the same space.

{{SK:vl_parts|The parts of VL-JEPA. Blue is given, orange is guessed, green is the target. The decoder is outside the training loop.}}

> [!PAPER] Chen et al. (2025), VL-JEPA · §2 · page 3
> [![Figure 2 of the VL-JEPA paper: on the left the X-encoder, predictor and Y-encoder with the loss between two embeddings, on the right three ways to use the model](/img/jepa/papers/g8-vl-jepa-architecture.png)](/img/jepa/papers/g8-vl-jepa-architecture.png)
>
> **What it says:** the model "learns to predict the target embedding" and does not rebuild the answer as text. On the right are three uses of one model: write a text, choose among given labels, and find a video for a text.
>
> **What it means:** two of the three uses need no decoder at all. To classify a video, encode each label once and take the label nearest to $$\hat s_y$$. To search, encode the query and take the nearest video. Only captions and open answers need words.

The encoder is the one from [V-JEPA 2](jepa-v-jepa-2.md). It stays frozen for most of the training. A companion paper on the data, Action100M, says that the last phase trains it too. So part of its skill with motion was learned before this paper began.

## The loss pushes as well as pulls

Most models in this section avoid [collapse](jepa-collapse.md) without negative examples. VL-JEPA does not. It uses **InfoNCE**, the contrastive loss of CLIP. The page [push apart or balance](jepa-push-apart-or-balance.md) explains it from the start. Here we need only its form for videos and answers.

A batch has $$N$$ pairs. Let $$S_{ij}$$ be the cosine similarity between the guess for video $$i$$ and the true answer $$j$$. The right pairs are on the diagonal. The loss asks two questions: which answer belongs to this video, and which video belongs to this answer?

$$
\mathcal L=-\frac{1}{2N}\sum_{i=1}^{N}\left[\log\frac{e^{S_{ii}/\tau}}{\sum_j e^{S_{ij}/\tau}}+\log\frac{e^{S_{ii}/\tau}}{\sum_j e^{S_{ji}/\tau}}\right]
$$

The first fraction is the share of the right answer among all answers in the batch. The second is the share of the right video among all videos. The temperature $$\tau$$ sets how hard the loss looks at near misses. The loss is small when the diagonal stands out in its row and in its column.

**By hand.** Two videos, two answers, $$\tau=0.5$$:

| | answer 1 | answer 2 |
|---|---|---|
| video 1 | 0.9 | 0.1 |
| video 2 | 0.2 | 0.8 |

For video 1, divide by 0.5 and take exponentials: $$e^{1.8}=6.05$$ and $$e^{0.2}=1.22$$. The right share is $$6.05/7.27=0.832$$, and $$-\log 0.832=0.184$$. Video 2 gives 0.263. 

Each column gives 0.220. The mean of all four is **0.222**. If all embeddings were the same vector, each share would be one half and the loss would be $$\log 2=0.693$$. If only the guesses were all the same, it could not be lower than that. So collapse is expensive here, and this is why the loss needs no slow copy.

The price is a wrong push now and then. Two videos in one batch can both have the answer "yes", and the loss still treats each as wrong for the other.

Does the pushing help? The authors compared four losses in short runs of 10,000 steps. The text encoder was frozen in all four, so none of them could collapse:

| Loss | Classification | Retrieval | Visual questions |
|---|---|---|---|
| InfoNCE | **23.3** | **30.3** | 44.3 |
| cosine | 16.5 | 20.2 | **46.6** |
| L1 | 14.8 | 15.5 | 41.9 |
| L2 | 13.5 | 11.7 | 43.7 |

InfoNCE is best for naming and searching, and the plain cosine loss is best for questions. The paper adds that only InfoNCE contains an anti-collapse part. With the others, the Y-encoder has to stay frozen. The authors leave [VICReg](jepa-vicreg.md) and [SIGReg](jepa-sigreg.md) "to future works".

## Training in two stages

In the first stage the model sees pairs of pictures or videos with captions, without a real question. Action100M gives the schedule:

| Phase | Batch | Steps | Samples |
|---|---|---|---|
| pictures | 24,576 | 100,000 | 2.46B |
| clips of 8 frames | 12,288 | 60,000 | 0.74B |
| clips of 32 frames, encoder trained too | 12,288 | 10,000 | 0.12B |

Together that is 3.3 billion samples. After the picture phase the model has 61.6% on ImageNet, without training on that test. The authors report four weeks on 24 machines with 8 GPUs each.

The result is called VL-JEPA BASE. In the second stage it trains on questions with answers, on captions and on class labels. This gives VL-JEPA SFT. The difference matters for a fair comparison: SFT has seen data close to some of the tests.

## Write only when the meaning changes

Think of a model that describes a long video. The simple way is to write at a fixed rhythm, say once each second. Most captions then repeat the last one, and writing is the expensive step.

VL-JEPA produces a stream of embeddings, one for each moment. They can be compared without any words. While nothing changes, the embeddings stay in one place. When the action changes, they jump. **Selective decoding** uses this. You choose the number of captions, it cuts the stream into that many pieces, and it writes one caption for the middle of each piece.

This needs the whole recording. For a live stream, such as smart glasses, the paper proposes to write when the embeddings of the last moments spread out too much. It does not test that version.

To find the pieces, start with every second as its own piece. Then join neighbours again and again. Always join the pair that adds the least spread (Ward's rule). For two neighbouring pieces with $$n$$ and $$m$$ seconds and mean embeddings $$a$$ and $$b$$, the added spread is

$$
\Delta=\frac{n\,m}{n+m}\,\lVert a-b\rVert^2
$$

It is small when the pieces mean the same, or when one piece is very short. Example: two pieces of 2 seconds at distance 1 cost $$\frac{4}{4}\cdot1=1$$. Two pieces of 20 seconds at the same distance cost $$\frac{400}{40}\cdot1=10$$. So long pieces with different meanings stay apart.

{{SCENE:jp_g8_stream|Each bead is one second of an invented video. A fixed clock gives the long scene two captions and the short scenes none. Six cuts by meaning give each of the six scenes one caption.}}

We tested the cutting on invented videos of 360 seconds with 40 scenes of very different length. No words are written. We count the scenes in which at least one chosen moment falls:

```python
def segments(z, k):
    """Join neighbours until k pieces are left. Always join the pair that adds the least variance (Ward)."""
    parts = [(i, i + 1, z[i], 1) for i in range(len(z))]
    cost = lambda a, b: a[3] * b[3] / (a[3] + b[3]) * ((a[2] - b[2]) ** 2).sum()
    while len(parts) > k:
        i = min(range(len(parts) - 1), key=lambda j: cost(parts[j], parts[j + 1]))
        a, b = parts[i], parts[i + 1]
        parts[i:i + 2] = [(a[0], b[1], (a[2] * a[3] + b[2] * b[3]) / (a[3] + b[3]), a[3] + b[3])]
    return parts
```

```
decodes | scenes that got a caption: fixed clock | pick by meaning
     20 |                                    42% |             50%
     40 |                                    65% |            100%
     60 |                                    77% |            100%
     90 |                                    90% |            100%
    126 |                                   100% |            100%
```

{{FIG:vl_clock|Our test, the mean of 20 invented videos. With 40 captions, picking by meaning finds every scene, and the clock finds 65% of them. Our scenes have sharp borders, so real videos are harder.}}

The paper tested it on 218 real videos of about 6 minutes, with about 143 notes by people for each. Each note is compared with the caption that is nearest in time. The score is CIDEr, which counts shared words and gives rare words more weight.

> [!PAPER] Chen et al. (2025), VL-JEPA · §4.6 · page 8
> [![Figure 4 of the VL-JEPA paper: captions written at chosen points of an embedding stream, and a chart in which selective decoding keeps a higher score than uniform decoding](/img/jepa/papers/g8-vl-jepa-selective.png)](/img/jepa/papers/g8-vl-jepa-selective.png)
>
> **What it says:** one caption per 2.85 seconds on average, chosen by meaning, scores the same as one caption each second on a fixed clock.
>
> **What it means:** for 6 minutes that is 126 captions and not 360. The saving is in the number of captions. The video encoder still has to look at every moment, so the whole system is not 2.85 times faster.

## Where it wins

Table 1 of the paper compares models that were not trained on the tests. Scores are in percent: the first guess is right, or the right video comes first.

| Model | Samples seen | Classification, average of 8 | Retrieval, average of 8 |
|---|---|---|---|
| CLIP ViT-L | 12.8B | 30.7 | 35.3 |
| SigLIP2 ViT-g | 40B | 39.8 | 47.5 |
| PE-Core ViT-G | 86B | 44.7 | 58.1 |
| **VL-JEPA BASE** | 3.3B | **52.5** | **63.7** |

The gain comes from motion. On Something-Something v2, where the label depends on movement, BASE has 19.3 and PE-Core 9.0. On Kinetics-400, where one frame often tells the answer, PE-Core leads with 76.4 to 64.8. So the average hides two opposite results. The authors explain the second one by the number of captions seen, which is far smaller for VL-JEPA.

The cleanest test is another one. The authors trained a text-writing model and a special VL-JEPA on the same data. Both use the same frozen encoder, here the Perception Encoder and not V-JEPA 2. This VL-JEPA trains 0.5 billion parameters, and its rival trains 1 billion.

After 15 million samples the text gives a caption score of 14.8 against 7.1. The figure on the same page shows about 19 against 9. We cannot say which is right, but both put VL-JEPA at about twice the score. When both must write text, they take about the same time.

## Where it does not

For questions about pictures, VL-JEPA ranks a list of given answers. SFT is near older text models and below some newer ones:

| Test | VL-JEPA SFT, 1.6B | A stronger rival |
|---|---|---|
| GQA, relations in a picture | 61.5 | InternVL-Chat-13B 66.6 |
| TallyQA, counting | 69.9 | PaliGemma-3B 76.8 |
| POPE, does it invent objects? | 85.7 | SmolVLM-2B 87.5 |
| POPEv2 | 86.3 | Qwen2-VL-2B 91.3 |

Specialists also beat it on their own ground: 92.1 against 84.8 on Kinetics-400. On the WorldPrediction test, which asks for the action between two pictures, SFT has 65.7. The best rival in the table, Qwen2.5-VL-72B, has 57.0. That is a choice among given answers, the kind of task this design is made for.

The limits follow from the design:

1. **Longer thinking is not tested.** The paper states its aim is "not to propose a universal alternative to VLMs". It leaves reasoning, the use of tools and acting as an agent to models that write tokens.
2. **The decoder is hardly described.** We found neither its size nor a full account of its training.
3. **All results come from the authors.** By January 2027 we found no official weights open to the public, and no repetition at full size.
4. **One meaning per answer.** An embedding of a long answer with several steps must hold all of them in 1,536 numbers. The paper does not test this.

## What is JEPA about it?

If it is contrastive and has a text encoder, is it just CLIP? The answer is in the question. CLIP has no predictor: it compares a picture with a text. VL-JEPA predicts the answer from a picture **and** a question, so the same video gives different embeddings for different questions. That middle part, $$\hat s_y=g_\phi(s_x,\text{question})$$, makes it a joint-embedding *predictive* architecture. Here $$s_x$$ is the embedding of the video alone, and $$g_\phi$$ takes the question as a second input.

It also shows a limit of the slogan "JEPA is not contrastive". Here the contrastive loss was the best choice, and the paper says it was picked for its "maturity" in this field.

## Summary

- VL-JEPA predicts the embedding of the answer and not its words. Different sentences with one meaning should lie close together, and often they do.
- It has a V-JEPA 2 encoder (304M, frozen until the last phase), a trained predictor (490M) and a text encoder. The decoder stays outside the main training.
- The loss is InfoNCE in both directions. In the worked example it is 0.222.
- Selective decoding cuts a recording where the meaning changes and writes one caption per piece. The authors report 2.85 times fewer captions for the same score.
- It leads on motion and search, and trails on counting, on picture questions and on labels that one frame gives away.
- All numbers are the authors' own. We found no official weights open to the public.

Here the answers to one question meant nearly the same. In running text the next words often do not, and then the average is no answer.

## References

1. Chen et al. (2025). [VL-JEPA: Joint Embedding Predictive Architecture for Vision-language](https://arxiv.org/abs/2512.10942). Version 2.
2. Assran et al. (2025). [V-JEPA 2](https://arxiv.org/abs/2506.09985).
3. Chen et al. (2026). [Action100M: A Large-scale Video Action Dataset](https://arxiv.org/abs/2601.10592). January 2026, the training schedule.
4. Radford et al. (2021). [Learning Transferable Visual Models From Natural Language Supervision](https://arxiv.org/abs/2103.00020). CLIP.

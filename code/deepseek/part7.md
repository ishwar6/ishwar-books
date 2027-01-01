---
title: "Can Your Machine Run DeepSeek? The Memory Sum, Worked by Hand"
description: "The memory each DeepSeek model and file needs, and the sum behind it worked by hand: parameters times bits, plus the KV cache, plus room to work."
date: 2026-11-10
tags: [deepseek, inference, hardware, gpu, quantization, moe, serving]
series: "DeepSeek, From the Ground Up"
series_part: 7
motif: grid
accent: "#4fb3a9"
---

In March 2025, a reviewer ran the full DeepSeek-R1 on one Mac Studio. The model has 671 billion parameters, and its native file is 688.6 GB. The Mac has 512 GB of memory. It still wrote about 17 to 18 tokens per second.

Two things made that possible. The reviewer used a smaller file of the same model, about 404 GB. And the model reads only a small part of that file for each token it writes.

Most readers come to this page with a shorter question: can my machine run it? Find your memory in this table. "4 bits" and "2 bits" are sizes of the stored weights, explained below.

| Your memory | The largest DeepSeek model here that fits |
|---|---|
| 16 GB laptop | R1 distill 7B or 8B at 4 bits |
| 24 GB GPU | R1 distill 14B at 4 bits |
| 32 GB GPU | R1 distill 32B at 4 bits, with little to spare |
| 128 GB Mac or box | V4-Flash at 2 bits, or the R1 distill 70B at 4 bits |
| 512 GB Mac | the full V3 or R1 at 4 bits, or the official V4-Flash |
| 8 H100 GPUs, 640 GB | the official V4.1-Flash |
| 8 H200 GPUs, 1,128 GB | the official V3, R1 or V4-Pro |

An R1 distill is a smaller Qwen or Llama model that was trained on R1's answers. It is not the 671B model. The rest of the page does the sum by hand, so you can repeat it for any model and any machine.

> [!TIP] The whole idea in one minute
> Memory needed is **parameters x bits per weight / 8**, plus the **KV cache**, plus some room for the engine. The KV cache is the notes the model keeps about the text so far. DeepSeek's big models are **mixtures of experts**: all experts must be stored, but each token reads only a few of them. So total size decides **if a model fits**, and active size decides **how fast it writes**.
>
> The 671B V3 is a 688.6 GB file in its native format, and 404.9 GB at 4 bits. A 1-bit community file is 185.5 GB. To serve it properly you need a node of 8 H200 GPUs. It also runs, slowly, on a 512 GB Mac or on a CPU server with one consumer GPU.

{{SK:d7_map|The path of this page. The first stop is the answer. The next three are the parts of the memory bill. The two pages after this one cover the speed and the serving.}}

[The page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) ended with the newest architectures and their tiny KV caches. Here those design choices meet real machines. Every size on this page is a real file size from Hugging Face, checked again on 1 January 2027. This page is about memory only. Speed comes on [the next page](deepseek-speed-and-home-tools.md).

## Can my machine run it?

This table starts from the model and shows the sum behind the short answer. "Memory" means GPU memory for a GPU, unified memory for a Mac, and RAM for a CPU server.

| Model and file | Weights | Cache, 32K tokens | Need | Memory that passes | First machine that fits |
|---|---|---|---|---|---|
| R1 distill 7B, Q4_K_M | 4.7 GB | 1.88 GB | 6.6 GB | 7.3 GB | 16 GB laptop |
| R1 distill 8B (Qwen3), 4 bits | 5.2 GB | 4.83 GB | 10.0 GB | 11.1 GB | 16 GB laptop |
| R1 distill 14B, Q4_K_M | 9.0 GB | 6.44 GB | 15.4 GB | 17.2 GB | 24 GB GPU |
| R1 distill 32B, Q4_K_M | 19.9 GB | 8.59 GB | 28.5 GB | 31.7 GB | 32 GB GPU |
| R1 distill 70B, Q4_K_M | 42.5 GB | 10.74 GB | 53.2 GB | 59.2 GB | 128 GB machine |
| V4-Flash, UD-IQ1_S | 82.5 GB | 0.12 GB | 82.6 GB | 91.8 GB | 128 GB machine |
| V4-Flash, UD-Q2_K_XL | 96.8 GB | 0.12 GB | 96.9 GB | 107.7 GB | 128 GB machine |
| V4-Flash-0731, official | 166.9 GB | 0.12 GB | 167.0 GB | 185.6 GB | 512 GB Mac |
| V3 or R1, UD-IQ1_S | 185.5 GB | 2.30 GB | 187.8 GB | 208.7 GB | 512 GB Mac |
| V3 or R1, Q4_K_M | 404.9 GB | 2.30 GB | 407.2 GB | 452.4 GB | 512 GB Mac |
| V4.1-Flash-1214, official | 510.3 GB | 0.03 GB | 510.3 GB | 567.0 GB | 8 H100 GPUs (640 GB) |
| V3 or R1, official FP8 | 688.6 GB | 2.30 GB | 690.9 GB | 767.7 GB | 8 H200 GPUs (1,128 GB) |
| V4-Pro-0813, official | 892.8 GB | 0.16 GB | 893.0 GB | 992.2 GB | 8 H200 GPUs (1,128 GB) |
| V3 or R1, 16 bits (BF16) | 1,342.3 GB | 2.30 GB | 1,344.6 GB | 1,494.0 GB | 8 MI300X GPUs (1,536 GB) |

Read one row as a sentence. The 4-bit file of R1-0528 is 404.9 GB. One conversation of 32,768 tokens adds 2.30 GB of cache. The sum is 407.2 GB. We leave 10% of the machine free, so the machine needs at least 452.4 GB. A Mac Studio with 512 GB passes.

The rows "V3 or R1" at 1 and 4 bits are the files of R1-0528, from May 2025. Choose the file with care: the first R1 files, from January 2025, need far more memory for the cache. [A warning below](#one-token-in-v32-v4-and-v41) gives that sum.

The last column names the first machine that passes in our list of nine. The list has a 16 GB laptop, GPUs of 24 and 32 GB, machines of 128 and 512 GB, and four GPU nodes. The table has three limits, and you should know them before you buy anything.

It is a memory test only. It does not say that the model is fast, or that a tool supports that model on that machine. [The next page](deepseek-speed-and-home-tools.md) covers both.

The 10% is our own rule, and it is an estimate. Engines keep buffers, and the operating system needs room. A long conversation needs more cache than 32K tokens.

A Mac has one more limit. By default, macOS lets the GPU use only a part of the memory. For the 404 GB file of R1, the reviewer had to raise that limit to 448 GB with a Terminal command. Our need of 407.2 GB is below 448 GB. The default differs between machines, so read the limit that your tool prints, and raise it only if you must.

The names in the left column are file names, and they hide the real number of bits. "Q4_K_M" is not 4.00 bits, and "IQ1_S" is not 1 bit. The next sections open these names.

{{SCENE:ds_p7_fit|One block is the memory a model needs, drawn to scale by volume beside five real machines: a 24 GB GPU, a 128 GB Mac, a 512 GB Mac, eight H100 GPUs (640 GB) and eight H200 GPUs (1,128 GB). Pick a model and a file. A machine turns green when the weights plus one 32K-token cache take at most 90% of its memory. The V3 file shrinks from 1,342.3 GB at 16 bits to 185.5 GB, and even then it does not fit the 128 GB Mac.}}

> [!DEFINITION] Quantization
> Storing each weight with fewer bits than the model was trained with. A weight trained as a 16-bit number can be rounded to one of 16 values and stored in 4 bits. The file gets smaller and the answers get a little worse. How much worse depends on the method and on how few bits are left.

## The first part of the bill: the weights

### Parameters times bits

A weight is one number. A file of weights is as large as the count of numbers times the size of one number.

$$
M_{\text{weights}} = N \times \frac{b}{8}
$$

Here $$M_{\text{weights}}$$ is the memory in bytes, $$N$$ is the number of weights, and $$b$$ is the number of bits for each weight. The division by 8 turns bits into bytes. The rule is plain counting, so it needs no proof: $$N$$ numbers of $$b$$ bits are $$N \times b$$ bits, and 8 bits make one byte.

A tiny example first. A model of 1,000 weights at 16 bits takes $$1{,}000 \times 16 / 8 = 2{,}000$$ bytes. The same model at 4 bits takes $$1{,}000 \times 4 / 8 = 500$$ bytes, a quarter of the size.

Now the real model. The script `part7_fits.py` starts with the rule and then reads the real file sizes:

```python
for fmt, bits in [('BF16', 16), ('FP8', 8), ('INT4 / FP4', 4)]:
    log(f'  671B in {fmt:10s}: 671e9 x {bits:2d} / 8 = {671e9 * bits / 8 / GB:7,.1f} GB')
...
for m, f, gb, n, src in FILES:
    bits = gb * GB * 8 / n          # effective bits per weight of the real file
```

```text
== 1. Bytes per weight: the rule ==
memory = parameters x bits per weight / 8
  671B in BF16      : 671e9 x 16 / 8 = 1,342.0 GB
  671B in FP8       : 671e9 x  8 / 8 =   671.0 GB
  671B in INT4 / FP4: 671e9 x  4 / 8 =   335.5 GB
```

BF16 is a 16-bit number format, FP8 is an 8-bit one, and INT4 and FP4 are 4-bit ones. [The page on training V3](deepseek-3-training-v3.md) explains FP8, and [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) explains FP4.

### Real files never match the rule exactly

The rule gives 671.0 GB for V3 at 8 bits. The real file is 688.6 GB. To see why, turn the rule around and ask how many bits a real file spends on each weight.

$$
b_{\text{eff}} = \frac{8 \times S}{N}
$$

$$b_{\text{eff}}$$ is the effective number of bits per weight. $$S$$ is the size of the file in bytes, and $$N$$ is again the number of weights. The 8 turns bytes back into bits. It is the first rule solved for $$b$$: write $$S$$ for the memory, multiply both sides by 8, and divide both sides by $$N$$. Without this check, a file name such as "4-bit" can hide 20% more memory than you planned for.

A tiny example: a file of 500 bytes that holds 1,000 weights spends $$8 \times 500 / 1{,}000 = 4$$ bits on each weight. For the real 4-bit file of V3: $$8 \times 404.9 \times 10^9 / (671 \times 10^9) = 4.83$$ bits. The script does this for every file:

```text
== Real files: size and effective bits per weight ==
model                    format                  GB      GiB bits/weight
V3 / R1 (671B)           BF16 GGUF          1,342.3  1,250.1       16.00
V3 / R1 (671B)           GGUF Q8_0            713.3    664.3        8.50
V3 / R1 (671B)           official FP8         688.6    641.3        8.05
V3 / R1 (671B)           GGUF Q4_K_M          404.9    377.1        4.83
V3 / R1 (671B)           UD-Q2_K_XL           251.1    233.9        2.99
V3 / R1 (671B)           UD-IQ1_S             185.5    172.8        2.21
V3.2 (671B)              official FP8         689.5    642.1        8.05
V3.2 (671B)              UD-IQ1_S             184.1    171.5        2.19
V2 (236B)                official BF16        471.5    439.1       16.00
V2-Lite (16B)            official BF16         31.4     29.2       16.00
V4-Flash (284B)          official FP4+FP8     159.6    148.6        4.39
V4-Flash (284B)          UD-Q2_K_XL            96.8     90.2        2.73
V4-Flash (284B)          UD-IQ1_S              82.5     76.8        2.32
V4-Pro (1.6T)            official FP4+FP8     864.7    805.3        4.33
V4.1-Flash (552B+196B)   official FP4+FP8     510.3    475.3        5.35
R1-Distill-Llama-70B     official BF16        141.1    131.4       16.00
R1-Distill-Llama-70B     GGUF Q4_K_M           42.5     39.6        4.82
```

The sizes are the sums of the real file listings on Hugging Face. We added them up on 10 November 2026 and checked them again on 1 January 2027. For an official checkpoint we divide by every weight in the file, with its draft modules. Three things in this table are worth a second look.

First, the official V3 file is 688.6 GB, not 671 GB. The repository holds 684.5 billion weights: the 671B main model plus a 14B module for **multi-token prediction** (a second prediction head, used to write faster). About 3.9 billion of those weights are small tensors kept in BF16, and every 128 x 128 block of FP8 weights carries a scale. That is why the official file averages 8.05 bits, not exactly 8.

Second, a "4-bit" file is not 4.00 bits. The common GGUF format Q4_K_M averages 4.83 bits on V3, because some tensors keep more bits and every block stores its scales.

Third, the V4 family already ships its experts in FP4. The official V4-Pro preview file averages 4.33 bits per weight. So the usual trick of "download a 4-bit version" barely helps for V4: the official file is already about that small.

{{FIG:ladder|The same 671B DeepSeek-V3/R1 model as six files. The three smallest files fit a 512 GB Mac; the native FP8 file needs more memory than eight H100 GPUs have.}}

> [!DEFINITION] GGUF
> A single-file model format used by llama.cpp, Ollama and similar tools that run models on ordinary computers. A GGUF file holds the weights in one of many quantized types (Q8_0, Q4_K_M, IQ1_S and so on) plus the tokenizer and settings.

Two official files changed after the first releases, and the output above keeps the first ones. The final V4-Flash-0731 is 166.9 GB, against 159.6 GB for the April preview. The final V4-Pro-0813 is 892.8 GB, against 864.7 GB for its preview, partly because it ships with a module that drafts several tokens at once. The newest V4.1-Flash-1214, from December 2026, is 510.3 GB, the same as V4.1-Flash-1017. [The page on the late-2026 releases](deepseek-late-2026-releases.md) says what changed in it.

### The GB versus GiB trap

In January 2025, the company Unsloth published a "1.58-bit" version of R1 and said it was 131 GB. The folder on Hugging Face adds up to 140.2 GB. Both numbers are right, because they use different units.

> [!DEFINITION] GB and GiB
> A **gigabyte (GB)** is $$10^9$$ bytes. A **gibibyte (GiB)** is $$2^{30}$$ bytes, which is 1,073,741,824 bytes, about 7.4% more. Disk makers and Hugging Face use GB. Many tools and operating systems print GiB but label it "GB". Memory chips come in powers of two, so a "512 GB" Mac really has 512 GiB.

The conversion is one division:

$$
S_{\text{GiB}} = \frac{S_{\text{bytes}}}{2^{30}}
$$

$$S_{\text{bytes}}$$ is the size in bytes and $$S_{\text{GiB}}$$ is the same size in gibibytes. The two units are definitions, listed by [NIST](https://physics.nist.gov/cuu/Units/binary.html). A tiny example: a file of 2,147,483,648 bytes is $$2{,}147{,}483{,}648 / 1{,}073{,}741{,}824 = 2$$ GiB, but 2.147 GB. For the real file: $$140.2 \times 10^9 / 2^{30} = 130.6$$ GiB.

```text
== 2. The GB versus GiB trap ==
R1 UD-IQ1_S ("131 GB" in the blog): 140.2 GB = 140,200,000,000 bytes = 130.6 GiB
R1 UD-Q2_K_XL ("212 GB" in the blog): 226.6 GB = 226,600,000,000 bytes = 211.0 GiB
average bits per weight of the "1.58-bit" file: 140.2e9 x 8 / 671e9 = 1.67
```

{{SK:d7_ruler|In short: the same file on two rulers. It is 140.2 on the GB ruler and 130.6 on the GiB ruler, because one GiB is about 7.4% longer than one GB.}}

So the "131 GB" file, from January 2025, is 131 GiB. On a machine where every gigabyte counts, a 7% mistake is the difference between "fits" and "does not fit". The output also shows a second trap: the "1.58-bit" label describes most expert weights, not the file. The file averages 1.67 bits, because Unsloth kept the first dense layers and other sensitive tensors at higher precision.

> [!DEFINITION] Dynamic quantization (Unsloth "UD" files)
> A quantized file where different tensors get different bit widths. The many routed-expert weights get the fewest bits; attention, the first dense layers and other sensitive parts get more. Unsloth names these files with a "UD-" prefix, such as UD-IQ1_S or UD-Q2_K_XL. The same name can hide a different mix: UD-IQ1_S averages 1.67 bits for the first R1 and 2.21 bits for R1-0528.

> [!WARNING]
> Do not reuse "131 GB" for newer models. That file also needs the big cache described below. The UD-IQ1_S files for R1-0528, V3.1 and V3.2 are 185.5, 192.3 and 184.1 GB. Always add up the real files of the exact model you want.

## The second part of the bill: the KV cache

Weights are not the whole bill. While the model reads a prompt and writes an answer, it keeps notes about every token so far. These notes are the KV cache. [LLM Inference Part 2](llm-inference-2-kv-cache.md) explains the cache from zero; here we only need its size.

The size is the cache of one token times the number of tokens:

$$
M_{\text{cache}} = B_{\text{token}} \times T
$$

$$M_{\text{cache}}$$ is the cache in bytes, $$B_{\text{token}}$$ is the bytes kept for one token, and $$T$$ is the number of tokens in the conversation. It is a plain product, because every token leaves notes of the same size. A tiny example: 36 bytes per token and 10 tokens give 360 bytes.

The hard part is $$B_{\text{token}}$$. It depends on the attention design. DeepSeek changed that design three times after V3, and the cache of one token fell each time.

### One token in V3

V2 and V3 use **Multi-head Latent Attention** (MLA). In each layer, it stores one compressed vector of 512 numbers plus a 64-number position key, shared by all 128 heads. [Attention Part 2](attention-2-mqa-gqa-mla.md) explains MLA, and [the page on the V3 architecture](deepseek-2-the-v3-architecture.md) shows it inside V3.

$$
B_{\text{token}} = (d_c + d_R) \times L \times s
$$

Read it left to right. $$B_{\text{token}}$$ is the KV cache in bytes for one token. $$d_c$$ is the size of the compressed vector (512). $$d_R$$ is the size of the shared position key (64). $$L$$ is the number of layers. $$s$$ is the bytes per stored number (2 for BF16).

The count comes from the paper that introduced MLA. [DeepSeek-V2, §2.1.3](https://arxiv.org/abs/2405.04434) says that the cache holds $$(d_c + d_h^R)\, l$$ numbers for each token. Our $$d_R$$ is its $$d_h^R$$, and our $$L$$ is its $$l$$. We add $$s$$ to turn numbers into bytes. The number of heads is not in the formula, because all heads share the one compressed vector. That is the whole saving.

Tiny example: a toy model with $$d_c = 4$$, $$d_R = 2$$, 3 layers and BF16 stores $$(4+2) \times 3 \times 2 = 36$$ bytes per token. For real V3: $$(512 + 64) \times 61 \times 2 = 70{,}272$$ bytes per token, about 69 KiB. One conversation of 32,768 tokens then needs $$70{,}272 \times 32{,}768 = 2{,}302{,}672{,}896$$ bytes, which is the 2.30 GB in the first table.

> [!PAPER] Zhao et al. (2025), Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures (ISCA 2025) · §2.1.2, Table 1 · page 4
> [![Table 1 of the ISCA 2025 paper: KV cache per token in BF16, with 70.272 KB for DeepSeek-V3, 327.680 KB for Qwen-2.5 72B and 516.096 KB for LLaMA-3.1 405B highlighted](/img/deepseek/papers/p7-isca-kv.png)](/img/deepseek/papers/p7-isca-kv.png)
>
> **What it says:** DeepSeek-V3 with MLA needs "70.272 KB" of KV cache per token in BF16. Two dense models that use grouped-query attention need "327.680 KB" (Qwen-2.5 72B) and "516.096 KB" (LLaMA-3.1 405B).
>
> **What it means:**
>
> Our formula gives exactly 70,272 bytes, so the table uses decimal kilobytes. The comparison is striking because V3 is the largest model in the table. A bigger model usually has a bigger cache, since it has more layers and wider vectors. MLA breaks that link.
>
> The practical effect is on the second machine you buy, not the first. Weights are a fixed cost. The cache grows with every user and every token. A cache five times smaller means about five times more users, or five times longer prompts, in the same memory left over after the weights.

### One token in a distill

The R1 distills are normal Qwen and Llama models. They use grouped-query attention (GQA), which stores a full key and a full value for each group of heads.

$$
B_{\text{token}} = 2 \times L \times h_{kv} \times d_h \times s
$$

The 2 counts the key and the value. $$L$$ is the number of layers and $$h_{kv}$$ is the number of key-value heads. $$d_h$$ is the size of one head, and $$s$$ is the bytes per stored number. Table 1 of the [DeepSeek-V2 paper](https://arxiv.org/abs/2405.04434) gives the same count, $$2\, n_g\, d_h\, l$$ numbers, where $$n_g$$ is our $$h_{kv}$$. Sharing one key and value between all heads is an idea [from 2019](https://arxiv.org/abs/1911.02150); [the GQA paper](https://arxiv.org/abs/2305.13245) (2023) made it one for each group.

Tiny example: 2 layers, 1 key-value head of size 4, and 2 bytes per number give $$2 \times 2 \times 1 \times 4 \times 2 = 32$$ bytes per token. For the real Llama-8B distill: $$2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$$ bytes per token. That is 1.87 times more than the 671B V3 needs.

### One token in V3.2, V4 and V4.1

V3.2 keeps MLA but stores the cache in 8-bit numbers, and it adds a small key for its sparse-attention scorer. DeepSeek's FlashMLA kernels define the row: 656 bytes for the MLA entry, plus 128 bytes and a 4-byte scale for the scorer. The 656 bytes are 512 for the compressed vector, 16 for its scales, and 128 for the position key, which stays in BF16. So one token costs $$61 \times (656 + 128 + 4) = 48{,}068$$ bytes. The saving against V3 comes from the smaller numbers, because the scorer key itself adds bytes. [The page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md) explains the scorer.

V4 stores less than one entry per token. Some layers keep one entry for every 4 tokens, and others keep one entry for every 128 tokens. Two of the 43 layers of V4-Flash keep neither.

$$
B_{\text{token}} = n_{4} \times \frac{652}{4} + n_{128} \times \frac{584}{128}
$$

$$n_{4}$$ is the number of layers that keep one entry for every 4 tokens (the CSA layers of [the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md)). Each such entry is 652 bytes: a 584-byte row plus a 68-byte scorer key. The row holds 448 numbers in FP8, 64 position numbers in BF16 (128 bytes), and 8 bytes for 7 scales and a filler. $$n_{128}$$ is the number of layers that keep one 584-byte entry for every 128 tokens (the HCA layers).

We derived this formula from the row sizes; the V4 report does not print it. One entry serves 4 tokens, so each token pays a quarter of its 652 bytes. In the other layers each token pays 1/128 of 584 bytes. Add the layers, and you have the sum.

Tiny example: a toy model with 2 layers of the first kind and 1 layer of the second kind stores $$2 \times 163 + 1 \times 4.5625 = 330.6$$ bytes per token. The formula is an average over a long text, because entries come in whole blocks. V4-Flash has 21 and 20 such layers: $$21 \times 163 + 20 \times 4.5625 = 3{,}514$$ bytes. V4-Pro has 30 and 31: $$30 \times 163 + 31 \times 4.5625 = 5{,}031$$ bytes.

V4.1-Flash goes further: most layers reuse the entries of an earlier layer. Only four layers store their own. Three of them keep one entry for every 2 tokens, and the fourth keeps one for every token. An entry is 288 bytes in FP4 plus a 68-byte scorer key:

$$
B_{\text{token}} = \left(\frac{3}{2} + 1\right) \times (288 + 68) = 890
$$

Here $$3/2$$ is the entries that three layers add per token, and 1 is the entry of the fourth layer. The 288 bytes are $$512 / 2 = 256$$ for 512 numbers, because an FP4 number takes half a byte, plus $$512 / 16 = 32$$ for scales. Every 16 numbers share one scale of 1 byte. The [FlashMLA README](https://github.com/deepseek-ai/FlashMLA) prints this layout. The 68 bytes are $$128 / 2 = 64$$ for the scorer key plus 4 for its scales.

By hand: $$2.5 \times 356 = 890$$ bytes. That equals the figure in the V4.1 report. The layer list comes from the model's `config.json`. If these formulas are new to you, [the maths page](deepseek-10-the-maths-from-zero.md) builds them in smaller steps.

```python
def mla_bf16(c):
    return (c['kv_lora_rank'] + c['qk_rope_head_dim']) * c['num_hidden_layers'] * 2

def v32(c):     # FlashMLA FP8 row 656 B (latent + scales + RoPE) + FP8 indexer key 128 B + one FP32 scale
    return c['num_hidden_layers'] * (656 + c['index_head_dim'] + 4)

def v4(c):      # V4 row 584 B per compressed entry; FP4 indexer key 64 B + four 1-byte scales on CSA layers
    r = c['compress_ratios'][:c['num_hidden_layers']]
    csa = sum(1 for x in r if x == 4)
    hca = sum(1 for x in r if x == 128)
    return csa * (584 + 68) / 4 + hca * 584 / 128, csa, hca
```

```text
== 4. KV cache per token, from each config.json ==
naive multi-head cache for V3 (for contrast): 128 heads x (128 + 64 + 128) x 61 x 2 B = 4,997,120 B per token
model                B/token       32K      128K        1M   how
V2-Lite               31,104     1.02G       n/a       n/a   MLA BF16: (512 + 64) x 27 layers x 2 B
V2                    69,120     2.26G     9.06G       n/a   MLA BF16: (512 + 64) x 60 layers x 2 B
V3 / R1 / V3.1        70,272     2.30G     9.21G       n/a   MLA BF16: (512 + 64) x 61 layers x 2 B
V3.2                  48,068     1.58G     6.30G       n/a   FP8 MLA row 656 B + indexer 132 B, x 61 layers
V4-Flash               3,514     0.12G     0.46G     3.68G   21 CSA layers x 652 B / 4 + 20 HCA layers x 584 B / 128
V4-Pro                 5,031     0.16G     0.66G     5.28G   30 CSA layers x 652 B / 4 + 31 HCA layers x 584 B / 128
V4.1-Flash               890     0.03G     0.12G     0.93G   published: 890 B per token (V4.1 report, abstract)
Distill-Qwen-1.5B     28,672     0.94G     3.76G       n/a   GQA BF16: 2 x 28 layers x 2 KV heads x 128 x 2 B
Distill-Qwen-7B       57,344     1.88G     7.52G       n/a   GQA BF16: 2 x 28 layers x 4 KV heads x 128 x 2 B
Distill-Llama-8B     131,072     4.29G    17.18G       n/a   GQA BF16: 2 x 32 layers x 8 KV heads x 128 x 2 B
Distill-Qwen3-8B     147,456     4.83G    19.33G       n/a   GQA BF16: 2 x 36 layers x 8 KV heads x 128 x 2 B
Distill-Qwen-14B     196,608     6.44G    25.77G       n/a   GQA BF16: 2 x 48 layers x 8 KV heads x 128 x 2 B
Distill-Qwen-32B     262,144     8.59G    34.36G       n/a   GQA BF16: 2 x 64 layers x 8 KV heads x 128 x 2 B
Distill-Llama-70B    327,680    10.74G    42.95G       n/a   GQA BF16: 2 x 80 layers x 8 KV heads x 128 x 2 B
checks against published numbers:
  V3 70,272 B = ISCA 2025 Table 1 "70.272 KB"
  V3.2 48,068 B, V4-Flash 3,514 B: V4.1 report Figure 1(b) gives 48,068 and 3,514
  V4-Pro / V3.2 = 10.5% (V4 report: "10% of KV cache"); V4-Flash / V3.2 = 7.3% (report: "7%")
  V3 MLA versus naive multi-head: 71x smaller; Distill-Llama-8B needs 1.87x more per token than the 671B V3
```

"n/a" means the model does not support that context length. The "1M" column is $$2^{20} = 1{,}048{,}576$$ tokens.

The checks at the bottom matter. Our numbers for V3, V3.2 and V4-Flash match the numbers DeepSeek published, byte for byte. V4-Pro has no published per-token figure, so 5,031 bytes is our estimate. It gives 10.5% of V3.2, and the V4 report says "10%". The V4 and V4.1 numbers leave out a small extra state: the last 128 tokens of every layer, plus tokens that wait to be compressed. That state has a fixed size and does not grow with the prompt.

These rows are the formats of DeepSeek's own kernels. Another engine can store the same entries with more bits. By default, llama.cpp keeps 16-bit numbers, so a long V4 or V4.1 conversation needs several times more there. For V4.1 that is $$2.5 \times (512 + 128) \times 2 = 3{,}200$$ bytes per token.

{{FIG:kvarc|KV cache bytes per token on a log scale. A naive multi-head cache for V3's shape would need about 5 MB per token; MLA brings it to 70 KB, V3.2 to 48 KB, V4 to 3.5 to 5 KB, and V4.1-Flash to 890 bytes.}}

Two lessons sit in this table. The small 8B Llama distill needs 1.87 times more cache per token than the 671B V3. And V4.1-Flash keeps a one-million-token conversation in 0.93 GB, less than V3 needs for 16K tokens.

> [!WARNING]
> **An old file gets the old, big cache.** llama.cpp added MLA in April 2025, and it needs files converted after that. The R1 files of January 2025 still load, but the engine then keeps a full cache for each head.
>
> That is $$4{,}997{,}120 \times 32{,}768 = 163.7$$ GB for 32K tokens. With the old 404.4 GB file the need is 568.1 GB, and a 512 GB Mac fails. One independent test on a Mac measured 157,380 MiB, which is 165.0 GB. A new file has the key `attention.key_length_mla` in its header. We checked: the R1-0528 files have it, and the first R1 files do not.
>
> Ollama's 4-bit files of V2 and V2-Lite are old too. Their caches for 32K tokens are 161.1 GB and 9.1 GB, not 2.26 and 1.02. So V2-Lite needs 18.0 GB and does not pass on a 16 GB laptop.

## The third part: room to work, and the whole bill

Weights and cache are the two parts you can compute. The third part is everything else: the numbers a layer produces while it works, the buffers of the engine, and the operating system. No formula gives this part, so we keep a share of the machine free. Our rule keeps 10%.

Put the three parts together and you have the test behind the first table:

$$
N \times \frac{b}{8} + B_{\text{token}} \times T \le 0.9 \times M_{\text{machine}}
$$

The left side is the weights plus the cache of one conversation. $$M_{\text{machine}}$$ is the memory of the machine, and 0.9 is the share we allow ourselves to fill. With a real file, replace the first term by the file size. This test is ours: the two terms are the two formulas above, and the 0.9 is a choice. A larger share would pass more machines on paper and fail more of them when the engine starts.

A tiny example. A file of 8 GB and a cache of 1 GB need 9 GB. A machine of 10 GB allows $$0.9 \times 10 = 9$$ GB, so it just passes. A machine of 8 GB allows 7.2 GB and fails.

Now two real cases by hand. The 4-bit V3 needs $$404.9 + 2.3 = 407.2$$ GB. A 512 GB Mac allows $$0.9 \times 512 = 460.8$$ GB, so it passes. The official FP8 V3 needs $$688.6 + 2.3 = 690.9$$ GB. Eight H100 GPUs have $$8 \times 80 = 640$$ GB and allow 576 GB, so they fail.

{{SK:d7_stack|In short: the bill for the 4-bit V3 on a 512 GB Mac, drawn to scale. The weights take 404.9 GB, the cache of one 32K-token conversation takes 2.3 GB, and the sum of 407.2 GB stays under the 460.8 GB that our rule allows.}}

More users add more cache, not more weights. For $$q$$ separate conversations, add up their tokens:

$$
M_{\text{cache}} = B_{\text{token}} \times (T_1 + T_2 + \dots + T_q)
$$

$$T_1$$ to $$T_q$$ are the tokens of each conversation, prompt and answer together. It is the cache formula used once for each conversation, with the common factor $$B_{\text{token}}$$ taken out. A tiny example: two conversations of 10 and 20 tokens at 36 bytes per token need $$36 \times 30 = 1{,}080$$ bytes. For V3, 16 conversations of 32K tokens need $$16 \times 2.303 = 36.8$$ GB. Conversations that share the same start can share that part of the cache, so a real server may need less.

The script applies the same test to every setup and nine machines:

```python
for label, w, kvm in ROWS:
    need = w + MODELS[kvm][0] * CTX / GB          # weights + KV cache of one 32K-token sequence
    row = [cap * USABLE >= need for _, cap in MACHINES]
```

```text
== 5. What fits where: weights + KV for one 32,768-token sequence <= 90% of memory ==
(capacities taken as decimal GB; RAM sold as "512 GB" is really 512 GiB, so this errs on the safe side)
(min GB = need / 0.90: the smallest memory that passes the rule)
setup                           need GB   min GB  16GB lap  24GB GPU  32GB GPU 128GB box 512GB Mac   8x H100   8x H200  2x8 H100 8x MI300X
V3/R1 BF16 GGUF                 1,344.6  1,494.0         -         -         -         -         -         -         -         -       yes
V3/R1 FP8 official                690.9    767.7         -         -         -         -         -         -       yes       yes       yes
V3/R1 Q4_K_M                      407.2    452.4         -         -         -         -       yes       yes       yes       yes       yes
R1 Jan 2025 Q4, no MLA            568.1    631.3         -         -         -         -         -       yes       yes       yes       yes
V3/R1 UD-Q2_K_XL                  253.4    281.6         -         -         -         -       yes       yes       yes       yes       yes
V3/R1 UD-IQ1_S                    187.8    208.7         -         -         -         -       yes       yes       yes       yes       yes
V3.2 FP8 official                 691.1    767.9         -         -         -         -         -         -       yes       yes       yes
V2 BF16 official                  473.8    526.4         -         -         -         -         -       yes       yes       yes       yes
V2 4-bit (Ollama), no MLA         294.0    326.6         -         -         -         -       yes       yes       yes       yes       yes
V2-Lite 4-bit (Ollama), no MLA     18.0     20.0         -       yes       yes       yes       yes       yes       yes       yes       yes
V4-Pro-0813 official              893.0    992.2         -         -         -         -         -         -       yes       yes       yes
V4-Flash-0731 official            167.0    185.6         -         -         -         -       yes       yes       yes       yes       yes
V4-Flash preview official         159.7    177.5         -         -         -         -       yes       yes       yes       yes       yes
V4-Flash UD-Q2_K_XL                96.9    107.7         -         -         -       yes       yes       yes       yes       yes       yes
V4-Flash UD-IQ1_S                  82.6     91.8         -         -         -       yes       yes       yes       yes       yes       yes
V4.1-Flash-1214 official          510.3    567.0         -         -         -         -         -       yes       yes       yes       yes
V4.1 UD-IQ1_S, no Engram          122.4    136.0         -         -         -         -       yes       yes       yes       yes       yes
Distill-Llama-70B Q4_K_M           53.2     59.2         -         -         -       yes       yes       yes       yes       yes       yes
Distill-Qwen-32B Q4_K_M            28.5     31.7         -         -       yes       yes       yes       yes       yes       yes       yes
Distill-Qwen-14B BF16              35.9     39.9         -         -         -       yes       yes       yes       yes       yes       yes
Distill-Qwen-14B Q4_K_M            15.4     17.2         -       yes       yes       yes       yes       yes       yes       yes       yes
Distill-Qwen3-8B 4-bit             10.0     11.1       yes       yes       yes       yes       yes       yes       yes       yes       yes
Distill-Qwen-7B Q4_K_M              6.6      7.3       yes       yes       yes       yes       yes       yes       yes       yes       yes
```

{{FIG:fitsgrid|Which DeepSeek setups fit which machines by memory alone. The native FP8 V3 and the official V4-Pro need at least eight H200 GPUs; low-bit V3 files need a 512 GB machine; V4-Flash at 2 bits and the 70B distill fit a 128 GB box. The row "no MLA" is the old R1 file with the big cache.}}

Four notes keep the grid honest.

The 8x H100 column is the famous gap. Eight H100 GPUs have 640 GB, and the native V3 file is 688.6 GB. That is why guides for V3 in FP8 name 8 H200s (1,128 GB) or two H100 nodes. The same column says V4.1-Flash fits 8x H100 by memory. The vLLM recipe for V4.1-Flash agrees, but it moves the large n-gram tables to the memory of the host to leave room.

The V4.1 row marked "no Engram" needs a word. V4.1-Flash stores a large "Engram" memory of n-gram tables ([the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) explains it). It reads only a few rows per token, so the tables can stay on an SSD. Unsloth's UD-IQ1_S file is 233.0 GB: 110.6 GB of Engram tables and 122.4 GB of other weights. Our row puts all 122.4 GB in memory, and by our rule that is just too much for a 128 GB box. If the box really has 128 GiB (137.4 GB), it just passes, because our grid counts in decimal GB.

Unsloth's own guide for V4.1-Flash-1214 goes further. It keeps only a cache of recently used experts in memory and says about 64 GB of RAM plus VRAM is enough for that file. That is Unsloth's claim, and the guide gives no speed for it. [The next page](deepseek-speed-and-home-tools.md#go-deeper-experts-can-live-in-different-places) explains why this can work at all.

The distills are a different kind of model. They are Qwen 2.5 and Llama 3 models, and one later Qwen3 8B, fine-tuned on R1's answers. They have no MLA and no experts. They fit laptops because they are small, not because of DeepSeek's architecture.

That is the whole memory sum. The file size, plus the cache of your longest conversation, must stay within about 90% of the machine. A model that passes this test is a good candidate, not a promise. The engine must still find room on every single GPU for its part, and some engines reserve cache for the longest context at the start. Whether the model then writes fast enough to use is a different question, with a different number behind it.

<details><summary>Research notes: what we could not verify on this page</summary>

- V4-Pro's 5,031 bytes per token is our sum. The report gives only the rounded "10%" of V3.2.
- Unsloth's January 2025 blog post with the "131 GB" figure blocks automated readers. We read it through secondary pages. The file sizes themselves come from the Hugging Face listing.
- Unsloth's "64GB of RAM + VRAM" for the 1-bit V4.1-Flash file is a memory claim with no speed beside it.
- The 157,380 MiB of cache without MLA is one independent test on one Mac. We did not repeat it.

</details>

> [!TAKEAWAYS]
> - Weight memory is parameters x bits / 8. The 671B V3 is 1,342.3 GB in BF16, 688.6 GB as the official FP8 file, 404.9 GB at Q4_K_M and 185.5 GB at UD-IQ1_S.
> - File names hide the real bits. Q4_K_M averages 4.83 bits on V3, and the "1.58-bit" file averages 1.67.
> - "131 GB" is 131 GiB: 140.2 GB divided by 2^30 bytes. Always check which unit a size uses.
> - The cache is bytes per token times tokens. V3 keeps 70,272 bytes per token, less than the 8B Llama distill at 131,072.
> - In DeepSeek's own cache format, V4-Flash needs 3,514 bytes per token and V4.1-Flash 890, so 1M tokens fit in 0.93 GB.
> - The fit test is weights plus the cache of one conversation, within 90% of the machine. The 4-bit V3 needs 407.2 GB, so a 512 GB Mac passes and a 128 GB machine does not.
> - Use a file with MLA data. The R1 files of January 2025 need 163.7 GB of cache for 32K tokens, against 2.30 GB.
> - The native V3 file does not fit eight H100 GPUs (640 GB). Eight H200 GPUs (1,128 GB) or two H100 nodes hold it.

## Next

[How fast DeepSeek writes on one machine, and the tools to run it](deepseek-speed-and-home-tools.md) takes a model that fits and asks how fast it writes. It shows why a 671B model can beat a 70B model on the same memory. It also lists the tools for a home machine, with the speeds their makers report.

## References

- Zhao et al. (2025), Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures: [arXiv:2505.09343](https://arxiv.org/abs/2505.09343)
- DeepSeek-AI (2026), DeepSeek-V4: [arXiv:2606.19348](https://arxiv.org/abs/2606.19348); DeepSeek-V4.1-Flash: [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)
- Model cards and file listings: [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731), [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813), [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214), [Unsloth R1 GGUF](https://huggingface.co/unsloth/DeepSeek-R1-GGUF), [Unsloth R1-0528 GGUF](https://huggingface.co/unsloth/DeepSeek-R1-0528-GGUF), [R1-0528-Qwen3-8B](https://huggingface.co/deepseek-ai/DeepSeek-R1-0528-Qwen3-8B), [Unsloth V4-Flash GGUF](https://huggingface.co/unsloth/DeepSeek-V4-Flash-GGUF), [Unsloth V4.1-Flash guide](https://unsloth.ai/docs/models/deepseek-v4.1-flash)
- The cache rows and MLA files: [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [llama.cpp MLA PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801)
- The GPU memory limit on a Mac: [MacRumors on the R1 review](https://www.macrumors.com/2025/03/17/apples-m3-ultra-runs-deepseek-r1-efficiently/)
- The cache without MLA, measured: [M3 Ultra prompt and write speeds](https://dev.to/someoddcodeguy/m3-ultra-mac-studio-512gb-prompt-and-write-speeds-for-deepseek-v3-0-671b-gguf-q4km-for-those-47hi)
- The recipe that names the hardware for V4.1-Flash: [vLLM V4.1-Flash-1214](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash-1214)

<!--PAGE
slug: deepseek-speed-and-home-tools
title: "How Fast DeepSeek Writes on One Machine, and the Tools to Run It"
description: "Why a 671B model can write faster than a 70B one, the speed ceiling worked by hand, and llama.cpp, KTransformers, Macs and Ollama with reported speeds."
-->

On a Mac Studio with 512 GB of memory, the 671-billion-parameter DeepSeek-R1 writes about 17 to 18 tokens per second. That is a reviewer's number from March 2025. A dense model with a tenth of the parameters has a lower speed limit on the same machine.

[The page before this one](deepseek-7-running-deepseek.md) did the memory sum: the file, plus the cache, within 90% of the machine. This page takes a model that fits and asks how fast it can write. Then it goes through the tools for a home machine.

Every speed on this page is a number that somebody else reported. We name the source each time, and we did not measure any speed ourselves. Three sizes from the page before are used again. The 4-bit file of V3 and R1 (Q4_K_M) is 404.9 GB and spends 4.83 bits on each weight on average. The 4-bit file of the 70B distill is 42.5 GB.

> [!TIP] The whole idea in one minute
> A model must **store** all its weights but it **reads** only the active ones for each token. DeepSeek-V3 stores 671 billion weights and reads 37 billion. On one machine, writing speed is at most **memory bandwidth divided by the bytes read for one token**. That is why the huge V3 has a higher ceiling than a dense 70B model, and why its experts can live in slow, cheap memory.

## Stored versus read: why a 671B model can run at all

DeepSeek-V3 is a **mixture of experts** ([the page on the V3 architecture](deepseek-2-the-v3-architecture.md) builds it from zero). Each of its 58 MoE layers holds 256 small feed-forward networks, the routed experts. A router picks 8 of them for each token. The same script counts where the weights live, straight from the model's `config.json`:

```text
== 3. DeepSeek-V3: where the 671B weights live (from config.json) ==
one expert = 3 x 7168 x 2048 = 44,040,192 parameters
routed experts: 58 layers x 256 x 44,040,192 = 653.91B (97.4%)
everything else (attention, dense layers, shared experts, routers, embedding, head) = 17.12B (2.6%)
total = 671.03B
per token: 8 of 256 routed experts in each of 58 layers = 20.43B parameters
plus everything else without the input embedding table (0.93B, one row is read) = 16.19B
read per token = 36.63B parameters
in the Q4_K_M file (404.9 GB): routed experts 394 GB, of which one token reads 12.3 GB; the rest it reads = 10.4 GB; sum 22.7 GB
```

Follow the sums. One expert has three matrices of 7,168 by 2,048 numbers, so $$3 \times 7{,}168 \times 2{,}048 = 44{,}040{,}192$$ weights. All routed experts together: $$58 \times 256 \times 44{,}040{,}192 = 653.9$$ billion. The experts one token uses: $$58 \times 8 \times 44{,}040{,}192 = 20.4$$ billion.

Of 671 billion weights, 97.4% are routed experts. A token reads only 20.4 billion of them. Of the other 17.1 billion it reads 16.2 billion. The rest is the input embedding table, where a token reads one row and not the whole table. The sum is 36.6 billion, the "37B active" of the V3 paper.

{{SK:d7_zoom|In short: the whole file holds 671B weights and must be stored. One token reads only the small piece on the right, 37B: its 8 chosen experts in each layer plus the part that every token uses.}}

{{FIG:v3weights|DeepSeek-V3 stores 653.9B weights of routed experts but one token reads only 20.4B of them, plus 16.2B weights that every token uses. Storage follows the top bar; work per token follows the bottom bar.}}

Hold on to the two bars. Memory size follows the top bar: every expert must be stored, because the next token may pick any of them. Speed follows the bottom bar: each new token reads about 37 billion weights, not 671 billion. A dense model of 671B would read all of them for every token.

## The speed ceiling: bytes read for each token

Writing one token means reading every active weight once from memory. On a single user's machine, the processor spends most of its time waiting for those bytes, not doing maths. [LLM Inference Part 1](llm-inference-1-prefill-and-decode.md) shows why.

First, the bytes that one token reads. A quantized file gives different parts different numbers of bits, so we add the parts:

$$
R_{\text{token}} = N_{\text{exp}} \times \frac{b_{\text{exp}}}{8} + N_{\text{rest}} \times \frac{b_{\text{rest}}}{8}
$$

$$R_{\text{token}}$$ is the bytes read to write one token. $$N_{\text{exp}}$$ is the expert weights that one token uses, and $$b_{\text{exp}}$$ is their average bits. $$N_{\text{rest}}$$ and $$b_{\text{rest}}$$ are the same two numbers for the weights that every token uses. This is the weight rule from the page before, used once for each group and only on the weights that are read.

A tiny example: 1,000 expert weights at 4 bits and 500 other weights at 8 bits are $$500 + 500 = 1{,}000$$ bytes. For the real file we read the list of tensors inside R1-0528 Q4_K_M. Its experts average 4.82 bits and the rest averages 5.15 bits. So $$20.43 \times 4.82 / 8 + 16.19 \times 5.15 / 8 = 12.31 + 10.42$$, which is 22.7 GB for each token.

For the dense 70B distill at Q4_K_M, every weight is active. One token reads the whole 42.5 GB file except the embedding table, which is 41.9 GB.

> [!DEFINITION] Memory bandwidth
> How many bytes per second the memory can deliver to the processor. Apple gives 819 GB/s for the M3 Ultra. One CPU socket with 8 channels of DDR5-4800 memory has about 8 x 38.4 = 307 GB/s.

Now ask how long one token takes. Moving $$R_{\text{token}}$$ bytes at $$W$$ bytes per second takes at least $$R_{\text{token}} / W$$ seconds. The tokens in one second are 1 divided by that time, which turns the fraction over. That is the ceiling for one user:

$$
\text{tokens per second} \le \frac{W}{R_{\text{token}}}
$$

$$W$$ is the memory bandwidth in bytes per second, and $$R_{\text{token}}$$ is the bytes read for one token. It is an ideal ceiling, not a forecast: real systems also read the KV cache, run attention, and never reach full bandwidth.

The idea is older than language models. It is the memory side of the [roofline model](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2008/EECS-2008-134.pdf) (Williams, Waterman and Patterson, 2008). There, speed is at most the smaller of two limits: the peak speed of the chip, and bandwidth times the work done for each byte. Here the work is counted in tokens, and one byte buys $$1 / R_{\text{token}}$$ of a token. Without this rule you might buy a faster chip and see no change, because the memory was the limit.

Tiny example: memory that delivers 100 GB/s, and a model that reads 10 GB per token, can write at most 10 tokens per second. Now the real numbers from `part7_serving.py`:

```text
== 1. Decode ceiling: tokens/s <= bandwidth / bytes read per token ==
M3 Ultra, 819 GB/s                               V3/R1 Q4_K_M, 37B active                      22.7 GB/token -> at most  36.0 tok/s
M3 Ultra, 819 GB/s                               R1-Distill-Llama-70B Q4_K_M, dense            41.9 GB/token -> at most  19.5 tok/s
M5 Ultra, 1.2 TB/s                               V3/R1 Q4_K_M, 37B active                      22.7 GB/token -> at most  52.8 tok/s
M5 Ultra, 1.2 TB/s                               R1-Distill-Llama-70B Q4_K_M, dense            41.9 GB/token -> at most  28.6 tok/s
2 sockets x 8 ch DDR5-4800 (2 x 8 x 38.4 GB/s)   V3/R1 Q4_K_M, 37B active                      22.7 GB/token -> at most  27.0 tok/s
2 sockets x 8 ch DDR5-4800 (2 x 8 x 38.4 GB/s)   R1-Distill-Llama-70B Q4_K_M, dense            41.9 GB/token -> at most  14.7 tok/s
measured (third party): R1 4-bit on M3 Ultra 512 GB about 17-18 tok/s (short prompts);
V3-0324 Q4_K_M: 10.89 tok/s after a prompt of 4,192 tokens, 6.67 tok/s after 12,384 tokens
share of the ceiling reached at 17.5 tok/s: 49%
```

The M5 Ultra is the newer Mac chip, and [the section on Macs](#apple-silicon) returns to it. Look at the first two lines. The 671B MoE model has a higher speed ceiling than the 70B dense distill, because it reads fewer bytes per token. That is the whole reason a 671B model is usable on one desk at all.

{{SK:d7_balance|In short: what each model reads for one token at 4 bits. The 671B V3 reads 22.7 GB, and the dense 70B distill reads 41.9 GB. The lighter side writes faster: at most 36.0 against 19.5 tokens per second.}}

{{SCENE:ds_p7_read|One layer of DeepSeek-V3 as a wall of 256 experts. Six tokens arrive one after another, and each lights only 8 experts. In the real model at Q4_K_M, a token reads 22.7 GB out of a 404.9 GB file, so memory that delivers 819 GB/s allows at most 36.0 tokens per second. Switch to a dense model and every block lights for every token: the 70B distill reads 41.9 GB of its 42.5 GB file, and the ceiling falls to 19.5.}}

{{FIG:ceiling|On an M3 Ultra, the bandwidth ceiling for V3/R1 at Q4_K_M is 36.0 tokens per second. Reports measure about 17-18 for short prompts and 6.67 to 10.89 after longer prompts. A dense 70B model has a lower ceiling, 19.5.}}

> [!PAPER] Zhao et al. (2025), Insights into DeepSeek-V3 (ISCA 2025) · §2.2.2 · page 4
> [![Section 2.2.2 of the ISCA paper with activates just 21B parameters, nearly 20 tokens per second (TPS), single-digit TPS, costing approximately $10,000 and still achieving nearly 20 TPS highlighted](/img/deepseek/papers/p7-isca-personal.png)](/img/deepseek/papers/p7-isca-personal.png)
>
> **What it says:** because V2 "activates just 21B parameters", PCs with AI chips reach "nearly 20 tokens per second (TPS)", while dense models of similar quality reach "single-digit TPS". KTransformers runs the full V3 on a server with a consumer GPU "costing approximately $10,000", "still achieving nearly 20 TPS".
>
> **What it means:**
>
> DeepSeek's own engineers make the same argument as the bandwidth rule. A dense model must read all its weights for every token. A sparse model reads only the chosen experts. On a machine with lots of slow memory and little fast memory, that difference decides whether the model is usable.
>
> Read the claim with care. "Nearly 20 TPS" for V3 on a $10,000 server is DeepSeek quoting a third-party engine. And the best KTransformers numbers below use 6 experts instead of 8. It is a fair picture of what is possible, not a promise for your machine.

That is the main idea, and it is complete. The file size plus the cache decides if a model fits. The active weights and the memory bandwidth decide how fast it writes. The rest of the page goes deeper: where the experts can live, and the tools for a home machine with the speeds their makers report.

## Go deeper: experts can live in different places

The bandwidth rule has a second consequence. Only 8 of 256 experts are read per token. The other 248 can sit in slower, cheaper memory, as long as the chosen ones arrive in time. This turns memory into tiers, like a kitchen. The things you use every minute sit on the counter, the weekly things in the cupboard, the rare things in the basement.

{{FIG:tiers|Experts spread over three memory tiers. Attention, the shared expert, the KV cache and the most-used experts sit in GPU memory; most routed experts sit in RAM; cold experts or Engram tables can stay on an SSD. A token reads only its chosen experts.}}

The always-used part of V3 belongs on the counter. From the script: at Q4_K_M, everything except the routed experts is about 10.4 GB, without the embedding table. Add a KV cache and buffers, and you get close to the "at least 14GB VRAM" that KTransformers asks for. The routed experts, 394 GB at Q4_K_M, go to RAM. For one token, the CPU reads about 12.3 GB of them.

The SSD tier is the newest. V4.1-Flash keeps a large memory of n-gram tables, called Engram, and these tables are made for it. The model reads only a few rows per token, so llama.cpp can map them from disk. Unsloth's guide uses `--load-mode mmap --lazy-mode on` for this. The same idea can be pushed onto experts, with a cache of recently used experts in RAM and the rest on an SSD. Unsloth's V4.1 guide does this and calls it "MoE LRU caching".

The catch is speed. An SSD delivers a few GB per second, far below RAM, so every miss costs a long wait.

> [!TIP] In production
> This repository includes a small local tool, the **MoE viewer** (`code/deepseek/moe-viewer`). It runs a real MoE model (DeepSeek-V2-Lite-Chat, 64 experts and top-6 per layer, or OLMoE) and records which experts each token picks. It then replays those real picks through a pretend machine with a GPU tier for the most-used experts, a least-recently-used RAM cache and an SSD. Sliders set the tier sizes and the SSD speed. The tiers are simulated, the expert picks are real, and the page says so.

## Go deeper: running on a home machine

Every speed in this section comes from the project or the person named beside it. None is our measurement, and the tests differ in prompt length, file and settings. Do not compare two numbers from two sources as if they were one test.

### llama.cpp and GGUF files

> [!DEFINITION] llama.cpp
> An open-source engine in C and C++ that runs GGUF models on CPUs, Apple GPUs and NVIDIA or AMD GPUs. It can keep some layers on the GPU and the rest in system RAM. Ollama and several desktop apps build on it.

llama.cpp has run DeepSeek V2 and V3 for a long time. Proper MLA support, with the small cache, arrived in pull request #12801, merged on 15 April 2025. V4 support landed in pull request #24162 on 29 June 2026.

V4.1-Flash took two tries. Unsloth first opened pull request #30817 and closed it without merging. Its author then wrote that it was "Closed as #31086 has landed support!". Pull request #31086, "model: DSV4.1 flash", was merged on 25 October 2026.

A later pull request, #31185, lets llama.cpp load the Engram table from a separate file with `--ple`. So the main llama.cpp branch now runs V4.1-Flash. Unsloth's guide adds that its own fork is still needed for one 8-bit format of the Engram table.

For the 1.58-bit R1 file, Unsloth reported (January 2025) "around 140 tokens per second for throughput and 14 tokens/s for single user inference" on two H100 80 GB GPUs. Unsloth staff wrote that one 24 GB RTX 4090 with the rest in RAM gives "at least 2-3 tokens/s". We read that second claim through a mirror, so treat it as unconfirmed.

### KTransformers: experts on the CPU, the rest on the GPU

> [!DEFINITION] KTransformers
> An open-source engine from the kvcache-ai project, built for exactly the tiers above. Attention, the shared expert and the KV cache run on one GPU. The routed experts run on the CPU with fast vector instructions (AVX-512 and Intel AMX).

Its tutorial for V3 and R1 at Q4_K_M uses two Intel Xeon Gold 6454S CPUs with 32 cores each. The memory is DDR5-4800 with 8 channels per socket, and the GPU is one RTX 4090D with 24 GB. With one socket it needs 382 GB of RAM and at least 14 GB of GPU memory. With two sockets it needs 1 TB, because it copies the weights to both sockets' memory. All numbers are from the KTransformers team, on two sockets. The prompt lengths differ, so compare only rows with the same prompt:

| Setup | Prompt | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| llama.cpp, same CPUs, 8 experts | 500 | 10.31 | 4.51 |
| KTransformers V0.2, 8 experts | 500 | 82.94 | 12.21 |
| KTransformers V0.3 preview, 6 experts | 500 | 97.32 | 13.69 |
| KTransformers V0.2.1, RTX 4090, 8 experts | 7,678 | 80 | 12.4 |
| KTransformers V0.3 preview, RTX 4090, 6 experts | 7,678 | 101 | 13.9 |
| V0.3 preview (AMX), 8 experts | 2K | 255.26 | not given |

The last row is a different test. It converts the BF16 weights to INT8 for the CPU and INT4 for the GPU, needs 644 GB of RAM, and uses one to four GPUs.

> [!WARNING]
> "6 experts" means the engine uses 6 experts per token instead of the 8 the model was trained with. That is a change to the model's computation, and it can cost quality. Its makers report no change in their own tests. Compare 8-expert numbers with 8-expert numbers.

KTransformers also runs V4-Flash-0731 on one RTX 5090 (32 GB) with an x86 CPU and at least 200 GB of RAM, and reports "20+ tok/s" decode. On a single Huawei Ascend die (61.3 GB) with 229 GB of host RAM, it reports 18.32 to 20.48 tokens per second. It notes that "Decode is host-memory-bandwidth bound". As of 1 January 2027, its README lists no support for V4.1-Flash.

### Apple Silicon

A Mac with Apple Silicon has one pool of **unified memory** shared by the CPU and GPU. A Mac Studio with an M3 Ultra can have up to 512 GB of it, at "over 800GB/s" (819 in the specifications). Apple's own launch text says it can run "LLMs with over 600 billion parameters entirely in memory".

That machine is no longer the newest. Apple's page now lists a Mac Studio with an M5 Ultra, with up to 512 GB of memory at 1.2 TB/s. The same division gives a ceiling of $$1{,}200 / 22.74 = 52.8$$ tokens per second for V3 at Q4_K_M. That is our arithmetic, not a measured speed. The reports below are all from the older M3 Ultra.

The reported speeds are good for short prompts and much worse for long ones. A reviewer measured R1 at 4 bits at "approximately 17-18 tokens per second". An independent llama.cpp-family test of V3-0324 Q4_K_M measured these numbers:

| Prompt length | Prompt reading (prefill) | Writing (decode) |
|---|---|---|
| 4,192 tokens | 64.02 tok/s, 65 s | 10.89 tok/s |
| 12,384 tokens | 58.82 tok/s, 211 s | 6.67 tok/s |

The test log gives the times: 65.46 and 210.53 seconds. They show the weak spot. A Mac has the bandwidth for decode but much less raw compute than a data-centre GPU. So a long document takes minutes before the first word appears. Short demos hide this.

The slower writing has a second cause. This tester's file kept the old, big cache, and every new token reads that cache too. At 12,384 tokens it is $$4{,}997{,}120 \times 12{,}384 = 61.9$$ GB. With the 22.7 GB of weights, a token reads 84.6 GB, and the ceiling falls from 36.0 to $$819 / 84.6 = 9.7$$ tokens per second. A file with MLA data would add only 0.87 GB.

For V4-Flash, the project DwarfStar (`ds4`, by antirez) publishes its own Metal and CUDA measurements of a 2-bit file:

| Machine | Context | Prefill tok/s | Decode tok/s |
|---|---|---|---|
| M5 Max, 128 GB | 2,048 | 790.18 | 39.35 |
| M5 Max, 128 GB | 65,536 | 398.50 | 27.64 |
| DGX Spark, 128 GB | 2,048 | 825.76 | 18.05 |
| DGX Spark, 128 GB | 65,536 | 822.98 | 13.84 |

V4-Flash has 13B active weights against V3's 37B, so a 128 GB laptop decodes it faster than a 512 GB Mac Studio decodes V3. For V4.1-Flash, the ds4 README says: "For one 128 GB machine use `ds41f-tq2` with `--ssd-streaming`."

Its test records give speeds for V4.1-Flash too, all from the ds4 project. One DGX Spark with 128 GB, with the experts streamed from the SSD, wrote about 9.3 tokens per second after a 3.2K-token prompt. An M3 Ultra with 512 GB and a 4-bit file wrote 18.69 at 4K tokens of context. Two M5 Max Macs joined by a cable wrote 52 with the 1214 version.

{{FIG:homespeeds|Reported single-user decode speeds outside the data centre, from different tests and sources. V4-Flash (13B active) runs at 18 to 39 tokens per second on 128 GB machines; the 671B V3/R1 runs at about 11 to 18 on an M3 Ultra or a CPU server with one GPU.}}

### Ollama for the distills

> [!DEFINITION] Ollama
> A desktop tool that downloads and runs GGUF models with one command, such as `ollama run deepseek-r1:7b`. It uses llama.cpp inside.

The R1 distills are the practical way to try DeepSeek-style reasoning on a laptop. Ollama's default tags are 4-bit files. The 1.5b tag is 1.1 GB, 7b is 4.7 GB and 8b is 5.2 GB. The 14b tag is 9.0 GB, 32b is 20 GB and 70b is 43 GB. The full `deepseek-r1:671b` tag is 404 GB.

> [!WARNING]
> `ollama run deepseek-r1` (the `latest` tag) and `deepseek-r1:8b` now pull DeepSeek-R1-0528-Qwen3-8B, not the original Llama-8B distill. The old one is still there as `deepseek-r1:8b-llama-distill-q4_K_M` (4.9 GB). Say which model you ran. V4-Pro exists on Ollama only as `:cloud` tags, which run on Ollama's servers. V4.1-Flash has `:cloud` tags and two local tags of 511 GB each, for the 1017 and 1214 versions.

[The first table of the page before](deepseek-7-running-deepseek.md#can-my-machine-run-it) gives a rough rule. A 16 GB laptop runs the 7B and 8B distills well, and a 24 GB GPU or a 32 GB Mac fits the 14B. The 32B at 4 bits needs about 28 GB with a 32K cache. The 70B needs 64 GB or more. We found no single trustworthy speed table for laptops, so measure your own.

## Which setup for which goal, at home

All speeds are reported numbers from the sources above, on the hardware named. None of them is our own measurement.

| Goal | Setup | Memory | Reported speed |
|---|---|---|---|
| Try current DeepSeek | API: `deepseek-flash` (V4.1-Flash-1214) | none | n/a; peak price $0.006 / $0.30 / $1.20 per 1M tokens (cache-hit input / input / output), half off-peak |
| Try the biggest model | API: `deepseek-v4-pro` (V4-Pro-0813) | none | n/a; peak $0.044 / $1.32 / $3.96 per 1M |
| Learn reasoning on a laptop | R1 distill 7B or 8B, Ollama | about 5 GB + cache | measure it yourself |
| Better laptop reasoning | R1 distill 14B or 32B, 4-bit | 9 or 20 GB + cache | measure it yourself |
| Modern DeepSeek at home | V4-Flash at 2 bits with ds4, 128 GB Mac or DGX Spark | about 87 GB file (81 GiB, ds4's own format) | 39.35 tok/s (M5 Max), 18.05 (Spark), at 2K context (ds4 project) |
| Modern DeepSeek, GPU + CPU | V4-Flash with KTransformers, 1x RTX 5090 | 32 GB GPU + 200 GB RAM | "20+ tok/s" (KTransformers team) |
| Full 671B V3/R1, cheapest | UD-IQ1_S with llama.cpp, one 24 GB GPU + RAM | 140.2 GB file of January 2025, plus its big cache | "at least 2-3 tokens/s" (Unsloth staff, unconfirmed) |
| Full 671B V3/R1, usable | KTransformers, 1 GPU + Xeon (Gold 6454S) | 382 GB RAM (1 socket) or 1 TB (2) + 14 GB GPU | 12.21 tok/s decode with 8 experts, 13.69 with 6, on two sockets (KTransformers team) |
| Full 671B V3/R1 on a Mac | M3 Ultra 512 GB, 4-bit | 404.9 GB file | 17-18 tok/s short prompts; 6.67 to 10.89 after 4K to 12K prompts (two independent tests) |
| V4.1-Flash at home | ds4 with SSD streaming on a 128 GB machine, or the Unsloth GGUF | 341 GiB of disk for ds4; 233.0 GB for UD-IQ1_S | about 9.3 tok/s on one DGX Spark (ds4 project); none from Unsloth |

> [!TIP] In production
> Pick by the job, not by the model's fame. For a product, start with the API and compare its bill with the cost of hardware at your own volume. For privacy at home, V4-Flash on a 128 GB machine is the best current balance. For learning how the full V3 works, a quantized file on a big Mac or a CPU server is enough.

<details><summary>Research notes: what we could not verify on this page</summary>

- We found no tokens-per-second result for V4.1-Flash from Unsloth as of 1 January 2027. Its "64GB of RAM + VRAM" for the 1-bit file is a memory claim with no speed beside it.
- Unsloth's January 2025 blog post and the TweakTown article (448 GB of RAM, under 200 W for R1 on an M3 Ultra) block automated readers. We quote Unsloth's speeds through secondary pages and leave out the TweakTown numbers.
- The KTransformers numbers for V3 and R1 are from its own tutorial of 2025. We found no independent test of the same setup.
- In September 2026 an announcement said `deepseek-v4-pro` calls would be routed to V4.1-Flash for a time. The pricing page of 1 January 2027 lists DeepSeek-V4-Pro-0813 for that name.

</details>

> [!TAKEAWAYS]
> - 97.4% of V3's weights are routed experts. Total size decides whether a model fits; the 37B active weights decide how fast it writes.
> - One token of V3 at Q4_K_M reads 22.7 GB. One token of the dense 70B distill reads 41.9 GB, almost its whole file.
> - Decode speed is capped by bandwidth divided by bytes read per token. An M3 Ultra's ceiling for V3 at Q4_K_M is 36.0 tok/s; reviews report 17-18.
> - A long prompt is the weak spot of a Mac: a prompt of 12,384 tokens took 211 seconds to read in one independent test.
> - MoE models suit tiered memory: attention and the shared expert on the GPU, routed experts in RAM, and Engram tables or cold experts on SSD.
> - The main llama.cpp branch has run V4.1-Flash since October 2026. KTransformers reports 12.21 tok/s for the full V3 with all 8 experts on one GPU and two Xeons.
> - V4-Flash at 2 bits fits a 128 GB machine, and the ds4 project reports 39.35 tokens per second on an M5 Max.

## Next

[Serving DeepSeek on a node of GPUs](deepseek-gpu-recipes-and-open-libraries.md) leaves the single user. It gives the launch lines for vLLM and SGLang, the GPUs each model needs, the open kernels under those engines, and the move toward Chinese chips.

## References

- Zhao et al. (2025), Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures: [arXiv:2505.09343](https://arxiv.org/abs/2505.09343)
- DeepSeek-AI (2024), DeepSeek-V3 Technical Report: [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- Model cards and guides: [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [Unsloth R1 GGUF](https://huggingface.co/unsloth/DeepSeek-R1-GGUF), [Unsloth V4.1-Flash guide](https://unsloth.ai/docs/models/deepseek-v4.1-flash)
- Consumer engines: [llama.cpp MLA PR #12801](https://github.com/ggml-org/llama.cpp/pull/12801), [V4 PR #24162](https://github.com/ggml-org/llama.cpp/pull/24162), [V4.1-Flash PR #31086](https://github.com/ggml-org/llama.cpp/pull/31086), [external table PR #31185](https://github.com/ggml-org/llama.cpp/pull/31185), [KTransformers V3/R1 tutorial](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepseekR1_V3_tutorial.md), [KTransformers V4-Flash](https://github.com/kvcache-ai/ktransformers/blob/main/doc/en/DeepSeek-V4-Flash.md), [ds4](https://github.com/antirez/ds4), [ds4 performance](https://github.com/antirez/ds4/blob/main/docs/PERFORMANCE.md), [ds4 test records](https://github.com/antirez/ds4/blob/main/QA_BEFORE_RELEASES.md), [ds4 on two machines](https://github.com/antirez/ds4/blob/main/docs/DISTRIBUTED.md), [ds4 models](https://github.com/antirez/ds4/blob/main/docs/MODELS.md), [Ollama deepseek-r1 tags](https://ollama.com/library/deepseek-r1/tags), [Ollama deepseek-v4.1-flash tags](https://ollama.com/library/deepseek-v4.1-flash/tags)
- Apple Silicon reports: [Apple Mac Studio announcement](https://www.apple.com/newsroom/2025/03/apple-unveils-new-mac-studio-the-most-powerful-mac-ever/), [Mac Studio specifications](https://www.apple.com/mac-studio/specs/), [M3 Ultra specifications](https://support.apple.com/en-gb/122211), [MacRumors on the R1 review](https://www.macrumors.com/2025/03/17/apples-m3-ultra-runs-deepseek-r1-efficiently/), [M3 Ultra prompt and write speeds](https://dev.to/someoddcodeguy/m3-ultra-mac-studio-512gb-prompt-and-write-speeds-for-deepseek-v3-0-671b-gguf-q4km-for-those-47hi)
- API: [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing), [V4.1-Flash-1214 release note](https://api-docs.deepseek.com/news/news261214)

<!--PAGE
slug: deepseek-gpu-recipes-and-open-libraries
title: "Serving DeepSeek on a Node of GPUs: Recipes, Kernels and Chinese Hardware"
description: "Which GPUs each DeepSeek model needs, the vLLM and SGLang launch lines, the open kernels under them, and DeepSeek's dated steps toward Huawei Ascend."
-->

The native file of DeepSeek-V3 is 688.6 GB. Eight H100 GPUs have 640 GB between them, so the most common GPU server of 2024 cannot hold it. Eight H200 GPUs have 1,128 GB, and they can.

[The page before this one](deepseek-speed-and-home-tools.md) ran DeepSeek for one user on one desk. This page serves it to many users from one node of data-centre GPUs. It gives the recipes of the two main open engines, then the open libraries those engines call, then the hardware from China that DeepSeek now also targets.

> [!TIP] The whole idea in one minute
> One node of 8 large GPUs holds the model. Engines copy the small attention part on every GPU and spread the experts over all of them. A second prediction head lets the model write up to 1.8 times faster for one user. Under the engines sit DeepSeek's own open kernels, and since 2026 they are written for Huawei Ascend chips as well as for NVIDIA GPUs.

Three facts from the earlier pages are used here. Of V3's 671 billion weights, 97.4% sit in small networks called routed experts, and each token uses only 8 of the 256 experts in a layer. The KV cache is the model's notes about the text so far ([LLM Inference Part 2](llm-inference-2-kv-cache.md) explains it). Prefill is reading the prompt, and decode is writing the answer, one token at a time.

## Recipes for one node of GPUs

### Splitting one model over many GPUs

When a model does not fit one GPU, engines split it. There are three basic ways, and real engines mix them. [LLM Inference Part 7](llm-inference-7-beyond-one-gpu.md) covers them in depth.

{{FIG:parallel|Three ways to spread one model over four GPUs. Tensor parallelism slices every matrix; data parallelism copies the model and splits the requests; expert parallelism gives each GPU different experts.}}

The short names are TP for tensor parallelism, DP for data parallelism and EP for expert parallelism. DeepSeek's models suit a mix. The attention part is small, so engines often copy it on every GPU with DP. The experts are 97% of the weights, so engines spread them with EP. SGLang calls the first half "DP attention" and has a separate flag for EP.

{{SK:d7_tree|In short: one model, two kinds of parts. The small attention part is copied on every GPU. The experts, 97% of the weights, are spread so that each GPU holds different ones.}}

> [!DEFINITION] NVLink and InfiniBand
> Two kinds of wire between GPUs. **NVLink** connects the 8 GPUs inside one server and is very fast. **InfiniBand** (IB) connects servers. For the H800 GPUs DeepSeek used, the DeepEP README gives about 160 GB/s over NVLink and about 50 GB/s over IB per GPU.

### Speculative decoding with MTP and DSpark

One more idea appears in every recipe. During training, V3 also learned to predict the token after the next one. That extra head is the **MTP module** (multi-token prediction). At serving time, it can propose a second token for little extra work, and the main model checks it. [LLM Inference Part 4](llm-inference-4-speculative-decoding.md) explains why checking is cheap.

How much can one extra guess help? Let $$a$$ be the chance that the guess is accepted. Then a step writes 2 tokens with chance $$a$$, and 1 token with chance $$1 - a$$. The average is $$2a + 1 \times (1 - a)$$, which is:

$$
\text{tokens per step} = 1 + a
$$

A tiny example: with $$a = 0.5$$, two steps write 3 tokens on average, so the speed is 1.5 times the plain speed at best. For V3, the paper reports $$a$$ between 0.85 and 0.90, so the best case is 1.85 to 1.90 times.

Engines often guess several tokens in a row. A guess counts only if every guess before it was accepted. Suppose each guess has the same chance $$a$$, whenever all guesses before it were accepted. Then the second guess survives with chance $$a \times a$$, the third with $$a^3$$, and so on. For $$g$$ guesses:

$$
\text{tokens per step} = 1 + a + a^2 + \dots + a^g = \frac{1 - a^{g+1}}{1 - a}
$$

To see the short form, call the sum $$X$$. Multiply it by $$a$$, and every term moves up one place. In $$X - aX$$ all terms cancel except the first and the last, so $$X(1 - a) = 1 - a^{g+1}$$. This is Equation 1 of [Leviathan et al. (2023)](https://arxiv.org/abs/2211.17192), with their $$\gamma$$ written as $$g$$, and one guess gives $$1 + a$$ again.

By hand, $$a = 0.5$$ and two guesses give $$1 + 0.5 + 0.25 = 1.75$$ tokens. A third guess adds only 0.125, so long drafts pay only when $$a$$ is high.

The extra head and the check also take time, so the real gain is smaller:

$$
S = \frac{(1 + a) \times t_{\text{plain}}}{t_{\text{spec}}}
$$

$$S$$ is how many times faster the model writes. $$t_{\text{plain}}$$ is the time of a normal step and $$t_{\text{spec}}$$ is the time of a step with a guess. The plain speed is $$1 / t_{\text{plain}}$$ and the new speed is $$(1 + a) / t_{\text{spec}}$$; $$S$$ is the second divided by the first. A made-up example: $$a = 0.9$$, 10 ms and 12 ms give $$1.9 \times 10 / 12 = 1.58$$. If the slower step costs more than the extra tokens bring, $$S$$ falls below 1 and guessing makes the model slower. The V3 paper prints none of these formulas. It reports this:

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §5.4.3 · page 35
> [![Section 5.4.3 of the V3 paper with between 85% and 90% and delivering 1.8 times TPS (Tokens Per Second) highlighted](/img/deepseek/papers/p7-v3-mtp.png)](/img/deepseek/papers/p7-v3-mtp.png)
>
> **What it says:** the acceptance rate of the second predicted token "ranges between 85% and 90%", and this gives "1.8 times TPS (Tokens Per Second)".
>
> **What it means:**
>
> Think of a student who writes one word and also pencils in a guess for the next word. If the teacher agrees with the pencil guess 85 to 90 times out of 100, most steps produce two words instead of one. The 1.8x is close to the best case of 2x.
>
> The catch is hidden in "TPS". Speculation helps most when the GPU has spare compute, which means small batches and one or few users. In a full server with large batches, the GPU is already busy, so the gain shrinks. Engine docs show exactly that pattern below.

The first V4 checkpoints, from April 2026, still use an MTP head. V4-Flash-0731 and V4-Pro-0813 carry **DSpark** instead, a drafter that proposes several tokens at once ([the page on V4 and V4.1](deepseek-6-v4-and-v4-1.md) explains it). Match the flag to the file: SGLang warns that its MTP mode starts on the 0813 file but accepts no guesses. The V4-Pro-0813 checkpoint ships with its DSpark module attached, which is one reason it is 892.8 GB, against 864.7 GB for the April preview.

### The recipes, model by model

All flags below are copied from the engine docs or DeepSeek's model cards, checked on 1 January 2027. Numbers are claims of the engine teams unless the text says otherwise.

**V3, R1, V3.1 on one node of 8x H200 or 8x MI300X.** Eight H200 GPUs have $$8 \times 141 = 1{,}128$$ GB. The native FP8 file of 688.6 GB fits, with about 440 GB left for KV cache and buffers. SGLang's launch line is short:

```bash
sglang serve --model deepseek-ai/DeepSeek-V3 --reasoning-parser deepseek-v3 --tp 8
#   add --attn-dp-size 8 --ep 8 for high-throughput, large-batch serving (DP attention + EP)
#   add --speculative-algorithm EAGLE for MTP speculation
#       (defaults: --speculative-num-steps 3 --speculative-eagle-topk 1 --speculative-num-draft-tokens 4)
```

The SGLang page warns not to add `--quantization fp8`, because the checkpoint is already FP8. It reports MTP "up to 1.8x decoding speed at batch size 1 and 1.5x at batch size 32". On 8x MI300X with SGLang 0.5.7, it publishes two runs with DP attention. With MTP on and one request at a time, it reports 34.26 output tokens per second. With MTP off and about 88 requests at once, the total is 463.80. The settings differ, so the pair does not show the effect of load alone. Still, a server with many users writes far more in total.

The split is easy to check by hand. If everything is sliced over 8 GPUs, each one holds $$688.6 / 8 = 86.1$$ GB. An H200 has 141 GB, so about 55 GB is left for the KV cache and the engine.

DP attention changes the sum, because each GPU then holds a full copy of the attention part:

$$
M_{\text{GPU}} = A + \frac{S - A}{p}
$$

$$M_{\text{GPU}}$$ is the weights on one GPU, $$S$$ is the whole file, $$A$$ is the copied part, and $$p$$ is the number of GPUs. Every GPU holds all of $$A$$, and the rest, $$S - A$$, is cut into $$p$$ equal pieces. With $$A = 0$$ it is the plain split $$S / p$$ from above. A tiny example: a 10 GB file with 2 GB copied over 4 GPUs gives $$2 + 8/4 = 4$$ GB. V3 has 11.4 billion attention weights, about 11.4 GB at 8 bits. So each GPU holds $$11.4 + (688.6 - 11.4)/8 = 96.1$$ GB, and about 45 GB is left. These sums are our own estimate, before the engine takes its share.

vLLM's recipe uses the same hardware:

```bash
vllm serve deepseek-ai/DeepSeek-R1-0528 --trust-remote-code --tensor-parallel-size 8 --enable-expert-parallel
#   or: --data-parallel-size 8 --enable-expert-parallel
#   AMD ROCm: VLLM_ROCM_USE_AITER=1 VLLM_ROCM_USE_AITER_MOE=1
```

**V3 on H100, H800, H20 or A100.** Eight H100 GPUs have $$8 \times 80 = 640$$ GB, less than the 688.6 GB file. So the SGLang hardware table lists FP8 V3 on "2×8× H100/H800/H20", that is, two nodes with tensor parallelism across both. If you upcast to BF16 (1.34 TB), you need 2x8 H200, 4x8 H100 or 4x8 A100. There is also an INT8 path on 16 A100s, 32 L40S cards, a Xeon 6980P CPU server, or 4x Huawei Ascend A3. With 4-bit weights (W4A8, AWQ, NVFP4 and similar), one node of 8x H20 or 8x H100 is enough.

> [!DEFINITION] H20 and H800
> GPUs that NVIDIA made for the Chinese market under US export rules. The **H800** is close to an H100 with a slower link between GPUs; DeepSeek trained and served V3 on it. The **H20** has a lot of memory but much less compute than an H100.

**V3.2 and V3.2-Exp.** DeepSeek's own README gives SGLang images for H200, AMD MI350 and Huawei Ascend, launched with `--tp 8 --dp 8 --enable-dp-attention`. Use those flags only with those old images. SGLang 1.0 removed `--enable-dp-attention`; the new form is `--attn-dp-size 8`. The vLLM recipe for V3.2-Exp recommends `-dp 8 --enable-expert-parallel` on 8x H200, 8x H20 or 8x B200, and says the sparse-attention kernels are "mainly optimized for TP=1 (DP=8, EP=8)". It uses an FP8 KV cache by default. Some H20 users found `VLLM_USE_DEEP_GEMM=0` faster. [The page on sparse attention](deepseek-5-sparse-attention-and-v3-2.md) explains what these kernels run.

**V4-Pro and V4-Flash.** DeepSeek's V4-Pro-0813 model card gives two launch lines. Each turns on DSpark, and the vLLM line also sets an FP8 KV cache and expert parallelism:

```bash
# vLLM, one node of 4x GB300
vllm serve deepseek-ai/DeepSeek-V4-Pro-0813 --trust-remote-code --kv-cache-dtype fp8 --block-size 256 \
  --data-parallel-size 4 --enable-expert-parallel --moe-backend deep_gemm_mega_moe \
  --attention-config '{"use_fp4_indexer_cache": true}' \
  --speculative-config '{"method":"dspark","num_speculative_tokens":7,"draft_sample_method":"greedy"}'

# SGLang
sglang serve --model-path deepseek-ai/DeepSeek-V4-Pro-0813 --tp 4 --moe-runner-backend flashinfer_mxfp4 \
  --speculative-algorithm DSPARK --mem-fraction-static 0.90 --chunked-prefill-size 4096 --swa-full-tokens-ratio 0.1
```

The vLLM recipe shows V4-Pro-0813 on 8x H200 and caps the context at 800,000 tokens to keep room for the KV cache. It publishes no tokens-per-second figures.

SGLang's cookbook puts V4-Flash on 4 B200, B300, GB200, GB300 or H200 GPUs. It also fits 2 RTX PRO 6000 cards (96 GB each) or 8 H100s. V4-Pro needs 8 B200s or B300s, 4 GB300s, or one 8x H200 node with FP4 weights. On H100 it needs two nodes. The cookbook says "V4-Pro doesn't fit on 8× 96 GB", and "None of these checkpoints fits one 128GB GB10". That last line is about the official files, not the low-bit community files.

**V4.1-Flash.** In September 2026, DeepSeek wrote that it "will work closely with the open-source community on V4.1-Flash inference support". That support now exists in vLLM. The vLLM recipe for V4.1-Flash-1214 asks for vLLM 0.31.0 or later. It says the 510.3 GB checkpoint "fits one GB200 NVL4 tray (768 GB) at TP4, or one 8-GPU H200 node (1128 GB) with room for KV cache". It lists 8 H100s as verified too. On H100 it moves the model's large n-gram tables to host memory, with `--engram-config '{"cpu_offload":true}'`.

The same recipe gives one speed table, for a DGX Station with one GB300 GPU. That GPU has 252 GB, so the n-gram tables (189 GiB) and 60 GiB of experts sit in the memory of the host. It reports 90.5 tokens per second for one stream and 416 to 423 in total for 16 streams. It adds that these numbers "were taken on the 0909 launch checkpoint" and were not run again for 1017 or 1214. DeepSeek's own engine, DeepInfer, is the other option. [The page on DeepInfer](deepseek-9-deepinfer.md) covers it.

> [!TIP] In production
> Start from the engine's own recipe page for your exact model and GPU, not from a blog post. Flags change between releases, and DeepSeek's checkpoints often need a matching kernel backend (DeepGEMM, FlashMLA, FlashInfer). Turn on DP attention and EP for throughput; turn on MTP or DSpark when one user's speed matters more.

## The open infrastructure libraries

DeepSeek released the building blocks of its serving and training stack during Open Source Week in February 2025, and kept updating them. Each solves one bottleneck of serving, and the engines above call them. All numbers below are DeepSeek's own.

| Library | What it does | Reported numbers |
|---|---|---|
| FlashMLA | Attention kernels for MLA, DSA, V4 and V4.1 caches | Feb 2025: 3,000 GB/s memory-bound, 580 TFLOPS compute-bound on H800; Apr 2025: up to 660 TFLOPS; Sep 2025 sparse kernels: 640 TFLOPS prefill, 410 decode on H800; Sep 2026 V4.1 on B200: 1,350 sparse prefill, 1,024 sparse decode; Ascend 950: 410 and 360 TFLOPS, then up to 425 for prefill in Nov 2026 |
| DeepEP | Dispatch and combine for expert parallelism over NVLink and RDMA | normal kernels 153 to 158 GB/s inside a node, 43 to 58 GB/s across nodes; low-latency dispatch 77 to 194 us from EP8 to EP256 (v1.2.1) |
| DeepGEMM | FP8 (later FP4) matrix multiplication for dense and MoE layers | "1350+ FP8 TFLOPS" at launch, "up to 1550 TFLOPS on H800" in April 2025; Mega MoE kernel (Apr 2026) |
| EPLB | Plans which experts to copy and where to put them | two policies: hierarchical for prefill, global for decode |
| 3FS | Distributed file system; holds the on-disk KV cache | 6.6 TiB/s aggregate read on 180 nodes; "40+ GiB/s peak throughput per client node for KVCache lookup" |

TFLOPS means a million million arithmetic operations per second, a measure of how hard a kernel drives the chip.

> [!DEFINITION] RDMA
> Remote direct memory access. One machine's network card writes straight into another machine's memory, without the other CPU's help. InfiniBand uses it; DeepEP depends on it for low latency.

The list grew in the autumn of 2026. DeepSeek's GitHub account added DeepSelect in September ("TopK kernels for DeepSeek Sparse Attention (DSA) and Samplers") and DeepJIT ("A lightweight library for xPU kernel JIT compilation"). It also added DeepEP-Ascend and DeepGEMM-Ascend, the versions of two libraries above for Huawei's chips. DeepInfer uses all of them. [The page on the late-2026 releases](deepseek-late-2026-releases.md) covers the other new repositories and models of those months.

FlashMLA's 2026 updates come with a warning for older models. In September 2026 the main branch "removed support for the Hopper architecture and for earlier models (including DeepSeek V3 / V3.2 / V4.0)". Hopper is the family of the H100, H800 and H200. The older kernels live on at commit `ba89a34`.

The DeepEP numbers explain a choice on [the next page](deepseek-serving-at-scale.md): DeepSeek spreads its experts over 144 GPUs when it writes answers.

{{FIG:deepep|DeepEP's low-latency kernels on H800 with 128 tokens per batch: dispatch latency grows from 77 to 194 microseconds and combine from 114 to 360 microseconds as the expert-parallel group grows from 8 to 256 GPUs.}}

The numbers are from the README of DeepEP v1.2.1. Going from 8 to 256 GPUs multiplies the group by 32. Dispatch takes 2.5 times longer and combine takes 3.2 times longer. The largest single step is the first one, from 8 to 16 GPUs, when the group leaves one server and its fast NVLink. From 128 to 256 GPUs, the latency hardly changes. So a wide spread has a real price, but in this test the price levels off, and each GPU can hold fewer experts.

V4 brought a new kernel that fuses dispatch, expert computation and combine into one.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4 · §3.1 · page 16
> [![The V4 report's paragraph on the MegaMoE kernel with both NVIDIA GPUs and HUAWEI Ascend NPUs, 1.50 to 1.73x speedup, up to 1.96x and as a component of DeepGEMM highlighted](/img/deepseek/papers/p7-v4-megamoe.png)](/img/deepseek/papers/p7-v4-megamoe.png)
>
> **What it says:** the fine-grained expert-parallel scheme was validated "on both NVIDIA GPUs and HUAWEI Ascend NPUs". Against non-fused baselines it gives a "1.50 ~ 1.73× speedup" for general inference and "up to 1.96×" for latency-sensitive cases. The CUDA version, MegaMoE, is open "as a component of DeepGEMM".
>
> **What it means:**
>
> A non-fused MoE layer runs as separate steps: send tokens, wait, compute, wait, send back. A fused kernel starts computing on the first tokens that arrive while the rest are still in flight. The waiting turns into overlap.
>
> The first highlight is the political one. This is the first DeepSeek report to say, in its own words, that a core kernel was validated on Huawei's chips.

## Chinese hardware

DeepSeek trained and served V3 on NVIDIA H800s. Its move toward Chinese accelerators can be traced through primary sources, step by step.

| When | What DeepSeek published |
|---|---|
| Dec 2024, V3 | Huawei Ascend listed as a target through Huawei's MindIE engine, in BF16 at first |
| Aug 2025, V3.1 | Weights and activations use "UE8M0 FP8 scale" format, for "compatibility with microscaling data formats" |
| Sep 2025, V3.2-Exp | Key kernels released in TileLang as well as CUDA; SGLang images for Ascend A2 and A3 on day one |
| Apr 2026, V4 | MegaMoE kernel validated on NVIDIA GPUs and Huawei Ascend NPUs |
| Sep 2026, V4.1 | FlashMLA "powering inference of the DeepSeek-V4.1 model on NVIDIA GPUs and Huawei Ascend NPUs"; Ascend versions of DeepGEMM and DeepEP |
| Oct 2026 | DeepInfer supports Huawei Ascend 950 |
| Nov 2026 | DeepInfer update with "systematic optimizations for Ascend 950DT NPUs"; FlashMLA's fused attention kernel for the Ascend 950 |

{{SK:d7_time|In short: five dated steps from DeepSeek's own pages. Ascend was one target of several in December 2024. By October 2026 the open production engine runs on it.}}

> [!DEFINITION] UE8M0 scale
> A scale factor stored as an 8-bit exponent with no sign and no fraction. Every scale is a power of two. Some new chips handle such scales natively in "microscaling" number formats.

> [!DEFINITION] TileLang
> A programming language for GPU and NPU kernels. A kernel written once in TileLang can be compiled for different chips, which makes porting easier than hand-written CUDA.

What is not confirmed matters as much. DeepSeek's WeChat post on V3.1 said UE8M0 was for "soon-to-be-released next-generation domestic chips", as reported by Reuters; we did not check the original. Press reports said V4 was trained "entirely" on Ascend; the V4 report and model card do not say that. Whether DeepSeek's public API runs on Ascend, on NVIDIA, or on both is not public.

Outside DeepSeek, Huawei's CloudMatrix384 system serves R1 in INT8 on 384 Ascend NPUs and 192 Kunpeng CPUs. For prompts of 4,096 tokens, its paper reports 5,655 prefill tokens per second per NPU. The 6,688 in its abstract assumes experts that are perfectly balanced. In decode it reports 1,943 tokens per second per NPU, at 49.4 ms per token and 96 requests on each NPU. That figure assumes that 70% of the guessed tokens are accepted. The vLLM-Ascend project fits V3.2 at 8-bit weights on one Atlas 800 A3 node with 16 NPUs.

## Which setup for which goal, in a data centre

All speeds are reported numbers from the sources above, on the hardware named. None of them is our own measurement.

| Goal | Setup | Memory | Reported speed |
|---|---|---|---|
| Serve V3/R1, one node | 8x H200 or 8x MI300X, FP8, SGLang or vLLM, DP attention + EP, MTP for few users | 688.6 GB weights | MI300X: 34.26 tok/s for one request with MTP, 463.80 in total for about 88 requests without MTP (SGLang docs) |
| Serve V3/R1 on H100 | two 8x H100 nodes, TP16, or 4-bit on one node | 688.6 GB / about 400 GB | not given |
| Serve V4-Pro | 8x H200 (FP4), 8x B200, 4x GB300, or 2 nodes of H100 | 864.7 to 892.8 GB weights | not published |
| Serve V4.1-Flash | one GB200 NVL4 tray or 8x H200 with vLLM 0.31.0 or later; 8x H100 with the n-gram tables in host memory | 510.3 GB weights | DGX Station, one GB300: 90.5 tok/s for one stream (vLLM recipe) |
| Serve at large scale | PD disaggregation + wide EP + EPLB, tens of nodes | n/a | DeepSeek: 73.7k in / 14.8k out tok/s per H800 node |
| Serve on Chinese hardware | Ascend A3 with vLLM-Ascend or SGLang images; DeepInfer on Ascend 950 | V3.2 W8A8: 16 NPUs | CloudMatrix384: 1,943 decode tok/s per NPU (Huawei) |

> [!TIP] In production
> For a real service, start with one 8-GPU node and the engine's recipe. Move to separate prefill and decode groups only when one node is full. Before that, compare with the API: `deepseek-flash` costs $0.30 for a million input tokens and $1.20 for a million output tokens at peak hours.

<details><summary>Research notes: what we could not verify on this page</summary>

- The SGLang V4 cookbook shows most throughput tables in an interactive widget that our tools could not read. The vLLM V4-Pro recipe publishes no tokens-per-second figures.
- The library numbers are DeepSeek's own, from each README. We found no independent benchmark of FlashMLA, DeepEP or DeepGEMM.

</details>

> [!TAKEAWAYS]
> - The native V3 needs 8x H200, 8x MI300X or two 8x H100 nodes. V4-Pro needs 8x H200 with FP4 or newer GPUs. V4.1-Flash fits one 8x H200 node or one GB200 NVL4 tray.
> - Engines copy the small attention part on every GPU (DP) and spread the experts over all GPUs (EP).
> - A second predicted token is accepted 85% to 90% of the time in V3, which gives 1.8 times the tokens per second for one user and less in a full server.
> - On 8x MI300X, SGLang reports 34.26 tokens per second for one request with MTP, and 463.80 in total for about 88 requests without it.
> - vLLM has had a recipe for V4.1-Flash-1214 since vLLM 0.31.0. Its only speed table is from the launch checkpoint.
> - FlashMLA, DeepEP, DeepGEMM, EPLB and 3FS are open. In 2026 DeepSelect, DeepJIT and Ascend versions joined them.
> - FlashMLA's main branch dropped the H100 family and the V3, V3.2 and V4.0 kernels in September 2026. Use commit `ba89a34` for those.
> - From December 2024 to November 2026, DeepSeek's own pages show a steady move toward Huawei Ascend. What its public API runs on is not public.

## Next

[How DeepSeek serves its own models at scale](deepseek-serving-at-scale.md) goes from one node to hundreds. It shows the split between reading machines and writing machines, the limit that the wire sets, and the 545% sum, recomputed.

## References

- DeepSeek-AI (2024), DeepSeek-V3 Technical Report: [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- DeepSeek-AI (2026), DeepSeek-V4: [arXiv:2606.19348](https://arxiv.org/abs/2606.19348)
- Huawei (2025), Serving Large Language Models on Huawei CloudMatrix384: [arXiv:2506.12708](https://arxiv.org/abs/2506.12708)
- DeepSeek libraries: [FlashMLA](https://github.com/deepseek-ai/FlashMLA), [DeepEP](https://github.com/deepseek-ai/DeepEP) and its [v1.2.1 tables](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [EPLB](https://github.com/deepseek-ai/EPLB), [3FS](https://github.com/deepseek-ai/3FS), [DeepSelect](https://github.com/deepseek-ai/DeepSelect), [DeepJIT](https://github.com/deepseek-ai/DeepJIT), [DeepEP-Ascend](https://github.com/deepseek-ai/DeepEP-Ascend), [DeepGEMM-Ascend](https://github.com/deepseek-ai/DeepGEMM-Ascend), [DeepInfer](https://github.com/deepseek-ai/DeepInfer)
- Model cards: [DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3), [DeepSeek-V4-Pro-0813](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813), [DeepSeek-V4.1-Flash-1214](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214)
- Engine recipes: [SGLang DeepSeek V3](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V3), [SGLang DeepSeek V4](https://docs.sglang.io/cookbook/autoregressive/DeepSeek/DeepSeek-V4), [vLLM DeepSeek V3](https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-V3.html), [vLLM V3.2-Exp](https://docs.vllm.ai/projects/recipes/en/latest/DeepSeek/DeepSeek-V3_2-Exp.html), [vLLM V4-Pro](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4-Pro), [vLLM V4.1-Flash-1214](https://recipes.vllm.ai/deepseek-ai/DeepSeek-V4.1-Flash-1214), [vLLM-Ascend V3.2](https://docs.vllm.ai/projects/ascend/en/v0.13.0/tutorials/DeepSeek-V3.2.html)
- API: [DeepSeek pricing](https://api-docs.deepseek.com/quick_start/pricing)

<!--PAGE
slug: deepseek-serving-at-scale
title: "How DeepSeek Serves Its Own Models at Scale"
description: "Separate machines for reading and writing, 288 expert slots on 144 GPUs, the limit set by the wire, a cache on disk, and the 545% sum recomputed."
-->

On one day in February 2025, DeepSeek served its chat models on an average of 226.75 server nodes, each with eight H800 GPUs. In that one day the fleet read 608 billion input tokens and wrote 168 billion output tokens. A user got 20 to 22 tokens per second on average.

[The page before this one](deepseek-gpu-recipes-and-open-libraries.md) served DeepSeek from one node of eight GPUs. This page shows what changes when the service has hundreds of nodes. Every number here is DeepSeek's own, from its papers and from an overview it published in February 2025, unless the text names another source.

> [!TIP] The whole idea in one minute
> One group of machines reads prompts and a different group writes answers. The experts are spread thin: 2 to a GPU on 144 GPUs when writing. The notes of each conversation wait on disk between turns, so old messages are not read again. With all of that, the wire between GPUs sets the speed limit, not the GPUs.

Four terms from the earlier pages are used here. V3 is a mixture of experts: each layer has 256 small networks called routed experts, and a token uses 8 of them plus one shared expert. Expert parallelism (EP) puts different experts on different GPUs, and data parallelism (DP) puts a full copy of a part on every GPU. The KV cache is the model's notes about the text so far. MLA is V3's attention design, which keeps those notes small.

## One model, two kinds of machine

A chat service does two different jobs. Reading a long prompt is one big parallel computation, called prefill. Writing the answer is a long series of small steps, one token at a time, for thousands of users. It is called decode. On the same GPU, the two jobs get in each other's way: a big prefill pauses everybody's decode. Engines can cut the prefill into chunks, which softens the problem but does not remove it.

> [!DEFINITION] Prefill/decode disaggregation
> Running prefill and decode on different groups of machines. The prefill group reads a prompt, builds its KV cache, and sends that cache to the decode group, which writes the answer. Each group gets the parallel layout that suits its job.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.4 · page 18
> [![The start of section 3.4 of the V3 paper with deploy DeepSeek-V3 on the H800 cluster and separates the prefilling and decoding stages highlighted](/img/deepseek/papers/p7-v3-deploy.png)](/img/deepseek/papers/p7-v3-deploy.png)
>
> **What it says:** DeepSeek runs V3 "on the H800 cluster", with NVLink inside each node and InfiniBand between nodes, and uses a strategy that "separates the prefilling and decoding stages".
>
> **What it means:**
>
> The paper gives the reason in one phrase. It wants to meet a service-level objective (a promised response speed) and get high throughput at the same time. A restaurant does the same with a prep kitchen and a line kitchen. The prep cooks chop in big batches; the line cooks plate one dish at a time without being interrupted.

The V3 paper describes one prefill unit and one decode unit. Two months later, DeepSeek published the layout it really used, and the decode unit was smaller.

<details><summary>Research notes: the two units as the V3 paper describes them</summary>

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.4.1 · page 19
> [![Section 3.4.1 of the V3 paper: 4 nodes with 32 GPUs, 32-way Expert Parallelism (EP32), redundant experts adjusted every 10 minutes, and one additional redundant expert per GPU highlighted](/img/deepseek/papers/p7-v3-prefill.png)](/img/deepseek/papers/p7-v3-prefill.png)
>
> **What it says:** the smallest prefill unit is "4 nodes with 32 GPUs". Attention uses TP4 with DP8; the experts use "32-way Expert Parallelism (EP32)". DeepSeek "duplicates high-load experts", picks them from live statistics "every 10 minutes", and each GPU "will also host one additional redundant expert".
>
> **What it means:**
>
> Experts are not equally popular. If one GPU holds a popular expert, it gets more tokens than the others, and everybody waits for it. The fix is to copy the popular experts. With 32 spare slots, 256 + 32 = 288 experts spread as 9 per GPU over 32 GPUs.
>
> "Every 10 minutes" tells you the popularity moves. Code, maths and chat use different experts, and the mix of users changes through the day. The open-source EPLB library is the planner that decides which experts to copy.

> [!PAPER] DeepSeek-AI (2024), DeepSeek-V3 Technical Report · §3.4.2 · page 19
> [![Section 3.4.2 of the V3 paper with 40 nodes with 320 GPUs, EP320, each GPU hosts only one expert and direct point-to-point transfers over IB highlighted](/img/deepseek/papers/p7-v3-decode.png)](/img/deepseek/papers/p7-v3-decode.png)
>
> **What it says:** in the paper, the smallest decode unit is "40 nodes with 320 GPUs", with "EP320". "Each GPU hosts only one expert", and 64 GPUs hold the redundant and shared experts. Dispatch and combine use "direct point-to-point transfers over IB".
>
> **What it means:**
>
> Decode is the opposite of prefill. Each step handles one token per user, so each expert sees only a few tokens. Spreading experts as widely as possible means each GPU reads only one expert's weights per step, which keeps every step short.

</details>

## The February 2025 overview

On the last day of its "Open Source Week", DeepSeek published an overview of its V3/R1 serving system in the `open-infra-index` repository. It is a GitHub page, so we quote its text instead of a screenshot:

> [!PAPER] DeepSeek-AI (2025), Day 6: DeepSeek-V3/R1 Inference System Overview · System Design Principles
> **What it says:** "Prefilling Phase [Routed Expert EP32, MLA/Shared Expert DP32]: Each deployment unit spans 4 nodes with 32 redundant routed experts, where each GPU handles 9 routed experts and 1 shared expert." And: "Decoding Phase [Routed Expert EP144, MLA/Shared Expert DP144]: Each deployment unit spans 18 nodes with 32 redundant routed experts, where each GPU manages 2 routed experts and 1 shared expert."
>
> **What it means:**
>
> Production chose 144 decode GPUs with 2 experts each, not the paper's 320 GPUs with one. A smaller unit is easier to fill with enough users and easier to replace when a node fails. The attention part runs as pure DP on every GPU, so each GPU serves its own set of conversations.
>
> The overview also explains how both stages hide communication. Each batch is split into two micro-batches. While one micro-batch computes, the other one sends or receives tokens. In decode, the attention layer is split into two steps to make a 5-stage pipeline.

The 32 redundant experts are spare copies. Experts are not equally popular, and a GPU that holds a popular expert gets more tokens than the others. So DeepSeek copies the busiest experts, which makes 256 + 32 = 288 expert slots. In prefill they sit 9 to a GPU on 32 GPUs. In decode they sit 2 to a GPU on 144 GPUs, so each GPU reads little for each small step.

```text
== 3. Where the 256 routed experts go ==
V3 paper, prefill unit (4 nodes)  : 256 + 32 redundant = 288 = 32 GPUs x 9 routed experts
Feb 2025, prefill unit (4 nodes)  : 256 + 32 redundant = 288 = 32 GPUs x 9 routed experts
Feb 2025, decode unit (18 nodes)  : 256 + 32 redundant = 288 = 144 GPUs x 2 routed experts
V3 paper, decode unit (40 nodes)  : 320 GPUs, one expert each: 256 routed + 64 for redundant and shared experts = 320
```

{{FIG:pd|DeepSeek's production split in February 2025: a 32-GPU prefill unit with 9 routed experts per GPU hands the KV cache to a 144-GPU decode unit with 2 routed experts per GPU.}}

Precision follows training: matrix multiplications and dispatch in FP8, core MLA and combine in BF16. And the fleet breathes with demand. DeepSeek runs inference on all nodes during the day and moves nodes to research and training at night.

## What the balancers watch

Splitting the work is not enough. Somebody must decide which machine gets each request, and which experts get the spare copies. The February 2025 overview names three load balancers, and each one watches a different number.

The prefill balancer evens out two loads between GPUs: the attention compute, and the tokens each GPU must send to experts. The decode balancer evens out the KV cache each GPU holds and the number of requests it serves. The expert balancer looks at the experts. In the overview's words, it tries to "minimize the maximum dispatch receive load across all GPUs".

That last phrase explains the spare copies. The slowest GPU sets the pace of a step, so the goal is not a good average. The goal is that no single GPU gets far more tokens than the others.

## How fast can expert parallelism be?

In expert parallelism, a token's vector travels to the GPUs of its experts and back in every MoE layer. The trip out is called dispatch, and the trip back is called combine. Even with GPUs that compute in no time, the wire sets a limit. The ISCA 2025 paper works it out. Start with the time of one trip out and back:

$$
t_{\text{trip}} = \frac{(s_{\text{out}} + s_{\text{back}}) \times n \times k \times d}{W}
$$

$$t_{\text{trip}}$$ is the time of one dispatch and one combine. $$s_{\text{out}}$$ is the bytes per number on the way out (1, for FP8) and $$s_{\text{back}}$$ on the way back (2, for BF16). $$n$$ is the tokens a GPU handles in one micro-batch, $$k$$ is the experts each token visits, and $$d$$ is the size of the vector. $$W$$ is the speed of the wire in bytes per second.

It is bytes divided by speed. One token's vector has $$d$$ numbers and goes to $$k$$ experts, so $$n$$ tokens send $$n \times k \times d$$ numbers. Each number costs $$s_{\text{out}}$$ bytes on the way out and $$s_{\text{back}}$$ on the way back. The paper prints this sum with its numbers filled in ([§2.3.2](https://arxiv.org/abs/2505.09343)); the letters are ours. It leaves out the delay of the network itself.

A tiny example: 1 token, 1 expert, a vector of 1,000 numbers and a wire of 3,000 bytes per second give $$(1 + 2) \times 1{,}000 / 3{,}000 = 1$$ second. The paper's numbers are 32 tokens, 9 experts (8 routed and 1 shared), a vector of about 7,000 numbers and 50 GB/s. That gives $$3 \times 32 \times 9 \times 7{,}000 / (50 \times 10^9) = 120.96$$ microseconds.

Then the time for one token, which the paper calls TPOT (time per output token):

$$
\text{TPOT} = 2 \times L \times t_{\text{trip}}
$$

$$L$$ is the number of layers. The 2 comes from the two micro-batches described above: they take turns, so each layer lasts as long as two of these exchanges. It is not the way out and the way back, which $$t_{\text{trip}}$$ already counts. A tiny example: 3 layers and an exchange of 1 second give $$2 \times 3 \times 1 = 6$$ seconds. For V3 the paper counts all 61 layers, although only 58 of them have experts: $$2 \times 61 \times 120.96 = 14{,}757$$ microseconds, or 14.76 ms. One second divided by 14.76 ms is 67.8 tokens per second.

> [!PAPER] Zhao et al. (2025), Insights into DeepSeek-V3 (ISCA 2025) · §2.3.2 · page 5
> [![The ISCA paper's speed-limit calculation: 120.96 microseconds of communication, 241.92 microseconds per layer, 14.76 ms over 61 layers, with 14.76 ms TPOT, equivalent to 67 tokens per second highlighted](/img/deepseek/papers/p7-isca-limit.png)](/img/deepseek/papers/p7-isca-limit.png)
>
> **What it says:** one dispatch-and-combine takes $$(1 + 2) \times 32 \times 9 \times 7\text{K} / 50\ \text{GB/s} = 120.96$$ microseconds on 400 Gbps InfiniBand. With two overlapped micro-batches, a layer takes twice that, and 61 layers give "14.76 ms TPOT, equivalent to 67 tokens per second".
>
> **What it means:**
>
> Even with infinitely fast GPUs, a token cannot come out faster than the wires can carry it between experts. With 50 GB/s per GPU, that limit is about 67 tokens per second for one user. Real systems are slower, because the GPUs also compute and the network never runs at full speed.
>
> The authors then redo the sum for NVIDIA's GB200 NVL72, where 72 GPUs share a 900 GB/s fabric. The limit moves to more than 1,000 tokens per second. This is DeepSeek telling hardware makers, in numbers, that the wire between GPUs is now the bottleneck.

```text
== 2. Expert-parallel communication limit (ISCA 2025, section 2.3.2) ==
CX7 400Gbps InfiniBand, 50 GB/s   : one exchange  120.96 us, x2 micro-batches x 61 layers =  14.76 ms ->    67.8 tok/s
GB200 NVL72, 900 GB/s             : one exchange    6.72 us, x2 micro-batches x 61 layers =   0.82 ms ->  1219.8 tok/s
```

The paper rounds 67.8 down to 67. In production, DeepSeek's users got an average of 20 to 22 tokens per second, about a third of this ideal. The ideal is for the paper's layout. Production kept the shared expert on every GPU, so less crossed the wire and its own limit was somewhat higher.

## One day of numbers, and the 545%

The overview ends with 24 hours of statistics, from 12:00 on 27 February 2025 to 12:00 the next day, Beijing time. V3 and R1 together peaked at 278 nodes and averaged 226.75 nodes of 8 H800s. Of the 608 billion input tokens, 342 billion (56.3%) hit DeepSeek's on-disk KV cache, so their prefill was skipped. Only the other 266 billion had to be read. Each node delivered about 73.7k input tokens per second in prefill (counting cache hits) or about 14.8k output tokens per second in decode.

### How many nodes read, and how many write

DeepSeek did not publish how the nodes were divided between the two jobs. The numbers above let us work it out. A job of $$T$$ tokens in one day, on nodes that each handle $$x$$ tokens per second, needs $$T / (86{,}400 \times x)$$ nodes, because a day has 86,400 seconds. Add the two jobs:

$$
n_{\text{nodes}} = \frac{T_{\text{in}}}{86{,}400 \times x_{\text{in}}} + \frac{T_{\text{out}}}{86{,}400 \times x_{\text{out}}}
$$

$$T_{\text{in}}$$ and $$T_{\text{out}}$$ are the input and output tokens of the day. $$x_{\text{in}}$$ and $$x_{\text{out}}$$ are the speeds of one node at each job. A tiny example: 864,000 tokens to read at 10 per second need 1 node, and 864,000 to write at 5 per second need 2, so 3 in total.

For DeepSeek's day, reading needs $$608 \times 10^9 / (86{,}400 \times 73{,}700) = 95.5$$ nodes. Writing needs $$168 \times 10^9 / (86{,}400 \times 14{,}800) = 131.4$$ nodes. The sum is 226.9, and DeepSeek reports an average of 226.75. So the published numbers agree with each other. By this sum of ours, about 58% of the fleet was writing, although it produced only 22% of the tokens.

### What the cache on disk saves

Let $$h$$ be the share of input tokens that hit the cache. The GPUs read only the rest:

$$
T_{\text{read}} = (1 - h) \times T_{\text{in}}
$$

With $$h = 342 / 608 = 0.5625$$, that is $$0.4375 \times 608 = 266$$ billion tokens. If half of 10 tokens hit, 5 are left to read. Without the cache, the same day would need $$608 / 266 = 2.3$$ times as many tokens read by GPUs. This is also why an agent that keeps the start of its prompt unchanged costs so much less to serve.

{{SK:d7_funnel|In short: of 608 billion input tokens in one day, 342 billion were already in the cache on disk. Only 266 billion had to be read by a GPU.}}

The overview gives one more figure: the average KV cache length for each output token was 4,989 tokens. So a typical token was written with about 5,000 tokens of conversation behind it. At V3's 70,272 bytes per token, that is $$4{,}989 \times 70{,}272 = 350.6$$ MB of notes for one conversation in flight.

How many conversations does one node write at once? Each user gets $$v$$ tokens per second, and the node writes $$x_{\text{out}}$$ in total, so:

$$
q = \frac{x_{\text{out}}}{v}
$$

A tiny example: a node that writes 100 tokens per second for users who each get 20 serves 5 of them. For DeepSeek, $$14{,}800 / 21 = 705$$ conversations on each node, or about 88 on each GPU. Their notes take $$88 \times 350.6 \text{ MB} = 30.9$$ GB, a large part of the 80 GB on an H800. Both sums are ours, and they use the average speed. They show why a small cache matters: with a cache five times larger, those users would not fit.

### The famous sum

The overview ends with a sum about money. If every token had been billed at R1's API prices, the day's revenue would have been $562,027 against a cost of $87,072. The overview calls this a "cost profit margin of 545%".

$$
m = \frac{R - C}{C}
$$

$$m$$ is DeepSeek's number, $$R$$ is the theoretical revenue for the day and $$C$$ is the cost. A tiny example: a lemonade stand that spends $10 and takes $30 gives $$(30 - 10)/10 = 200\%$$.

DeepSeek does not print the formula. We found it by trying: with its own inputs, only profit over cost gives 545%. The revenue is [the API bill](deepseek-1-every-model-and-what-is-open.md#how-a-bill-is-counted) of the whole day.

This compares profit with cost, which most people call a markup. The usual profit margin divides by revenue instead, and it can never pass 100%. One turns into the other:

$$
\frac{R - C}{R} = \frac{m}{1 + m}
$$

The reason: $$m = R/C - 1$$, so $$R = (1 + m)\,C$$. The profit $$R - C$$ is then $$m\,C$$. Divide the two, and $$C$$ cancels. The lemonade stand has $$m = 2$$ and a margin of $$2/3 = 66.7\%$$. DeepSeek's day has $$5.45 / 6.45 = 84.5\%$$. The real inputs, recomputed:

```text
== 4. Feb 27-28 2025, 24 hours of V3 + R1 on H800 ==
cost    = 226.75 nodes x 8 GPUs x 24 h x $2 = $87,072
revenue = 342B hit x $0.14/M + 266B miss x $0.55/M + 168B out x $2.19/M
        = $47,880 + $146,300 + $367,920 = $562,100  (reported: $562,027)
profit over cost    = (562,027 - 87,072) / 87,072 = 545%   (the 545%)
profit over revenue = (562,027 - 87,072) / 562,027 = 84.5%
cache-hit share of input: 56.25%
output share of the theoretical revenue: 65%
decode: 14.8k output tok/s per node = 1,850 per H800; at 20-22 tok/s per user, 673 to 740 streams per node
```

Our revenue is $73 higher than DeepSeek's because the token counts in the overview are rounded to billions. The 545% follows exactly from the published inputs.

{{FIG:day6|The 545% sum: a daily cost of $87,072 against a theoretical revenue of $562,027, of which $367,920 would come from output tokens at R1's price.}}

> [!WARNING]
> The 545% is a theoretical number, and DeepSeek says so. Its own caveats: V3 is priced well below R1, web and app use are free, and night-time discounts apply, so "actual revenue is substantially lower". Our own caveats: $2 per GPU-hour is an assumed rental price, not DeepSeek's real cost. And the sum leaves out training, research, staff, storage and the network. Read it as "serving at this scale is cheap per token", not as a company profit.

For anyone planning a service, the most useful number is per GPU. Decode gave about 1,850 output tokens per second per H800, while a user got 20 to 22 tokens per second on average. That is roughly 700 conversations being written at once on every 8-GPU node.

Others have rebuilt this design in the open. The SGLang team ran V3 on 96 H100 GPUs with prefill/decode disaggregation and large EP. It reported 52.3k input and 22.3k output tokens per second per node for 2,000-token inputs. The team tested the two jobs one at a time. That is up to 5 times the output throughput of plain TP16 on the same hardware. The vLLM team reported "2.2k tokens/s per H200 GPU" in multi-node wide-EP deployments in December 2025. Both are engine-team claims. The SGLang team also wrote that this serving costs $0.20 for a million output tokens on its rented cluster.

## V4 and V4.1: a smaller cache on disk

The V4 report says DeepSeek's inference framework "largely inherits" from V3's, with changes to KV cache management. The cache on disk is not new: DeepSeek's API has had it since August 2024, and the 342 billion hits above came from it. What V4 changes is what gets stored, because its cache has several parts of very different size.

{{SK:d7_loop|In short: one turn of a chat with a cache on disk. The server loads the stored notes, reads only the new message, writes the answer, and stores the longer notes for the next turn.}}

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence · §3.5.2 · page 23
> [![Section 3.5.2 of the V4 report with on-disk KV cache storage mechanism to eliminate repeated prefilling for shared-prefix requests and approximately 8 times larger highlighted](/img/deepseek/papers/p7-v4-ondisk.png)](/img/deepseek/papers/p7-v4-ondisk.png)
>
> **What it says:** V4 uses "an on-disk KV cache storage mechanism to eliminate repeated prefilling for shared-prefix requests". Compressed CSA and HCA entries go to disk whole. The sliding-window entries are "approximately 8 times larger", so they get three separate strategies.
>
> **What it means:**
>
> In a chat, each new message resends the whole conversation so far. Without a stored cache, the server would read it all again. With the cache on disk, it reads the new message and a short tail that was not compressed yet. If the sliding-window entries were not stored, it also reads some recent tokens again to rebuild them. The 56.3% cache-hit rate in February 2025 shows how much work that saves.
>
> V4's compressed cache is small enough to store cheaply. The awkward part is the uncompressed sliding window of recent tokens, which is 8 times larger than the compressed entries. Storing it all wastes SSD space; storing none of it means recomputing.

> [!PAPER] DeepSeek-AI (2026), DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression · §3.2.1 · page 19
> [![Section 3.2.1 of the V4.1 report with Encoder-Prefill-Decode (EPD) disaggregation, reduces the persistent KV cache footprint to 1/8 and remain resident for over 72 hours highlighted](/img/deepseek/papers/p7-v41-persistent.png)](/img/deepseek/papers/p7-v41-persistent.png)
>
> **What it says:** V4.1 adds "Encoder–Prefill–Decode (EPD) disaggregation", with vision encoding as its own stage. It "reduces the persistent KV cache footprint to 1/8" of V4's. DeepSeek sized the SSD cache so that cached conversations "remain resident for over 72 hours".
>
> **What it means:**
>
> Two changes multiply. The sliding-window entries leave the SSD cache, which almost halves it. They move to a short-lived pool in each machine's RAM, about 10% of host memory, kept for minutes. The global entries also shrink to a quarter, through the V4.1 architecture and FP4. Half times a quarter gives the 1/8.
>
> By this design, a user can come back to a long conversation three days later, and the server still skips almost all of the prefill. The public API promises less: its guide calls the cache "best-effort". Almost, because the window entries are gone after some minutes. The server then reads only the last 128 tokens again to rebuild them, and it accepts a close but not exact copy. The report calls this SWA Bounded Replay.

## DeepInfer: the production engine, opened

In April 2025, DeepSeek wrote that its internal engine was "an early fork of vLLM" and that it would not release it. In October 2026 it changed course and released **DeepInfer** under the Apache 2.0 license. The README calls it "the high-performance inference framework that powers DeepSeek's large-scale production services".

The open release is limited. It supports one model, V4.1-Flash, and one mode, offline inference. It runs on NVIDIA SM100 GPUs and Huawei Ascend 950 NPUs. The README lists what a complete service still needs and the release leaves out: "A KV cache system", "VE/Prefill/Decode disaggregation", and load balancing across replicas. An update of 28 November 2026 reports "substantial decode performance gains on SM100 GPUs" and adds benchmarks for the Ascend 950DT. [The page on DeepInfer](deepseek-9-deepinfer.md) reads this engine piece by piece.

<details><summary>Research notes: what we could not verify on this page</summary>

- The day of statistics is DeepSeek's own report. Nobody outside can check the node counts or the token counts.
- The $2 per GPU-hour is DeepSeek's assumption for the sum. It is not a price DeepSeek paid.
- DeepInfer's benchmark results are charts in its repository. We did not read numbers off the charts.
- The SGLang and vLLM figures for rebuilt systems come from the engine teams' own blog posts.

</details>

> [!TAKEAWAYS]
> - DeepSeek serves with separate prefill units (EP32, 32 GPUs, 9 experts on each) and decode units (EP144, 144 GPUs, 2 experts on each).
> - 32 spare copies of the busiest experts make 288 slots. The balancer's goal is that no single GPU gets far more tokens than the others.
> - The wire sets the limit of expert parallelism: 14.76 ms per token at 50 GB/s, which is 67 tokens per second. Users got 20 to 22.
> - In one day of February 2025, 56.3% of 608 billion input tokens hit the cache on disk. Their prefill was skipped.
> - One 8-GPU decode node wrote about 14,800 tokens per second, shared by about 700 conversations. That is 1,850 for each H800.
> - The 545% is profit over cost; over revenue it is 84.5%. It assumes every token was billed at R1 prices and $2 per GPU-hour. DeepSeek itself says real revenue was "substantially lower".
> - DeepSeek has kept caches on disk since August 2024. V4 stores the compressed entries. V4.1 cuts that stored cache to 1/8 and is designed to keep it for over 72 hours.
> - DeepInfer, the production engine, is open since October 2026, for one model and for offline inference only.

## Next

[The page on the specialised models](deepseek-8-the-specialised-models.md) leaves the general models and turns to the specialists. It covers Coder and Coder-V2, Math and Math-V2, the Prover models, the vision-language models, Janus, DeepSeek-OCR and the reward models. Many of them are small enough to run with [the memory sum](deepseek-7-running-deepseek.md) from the first of these four pages. [The page on DeepInfer](deepseek-9-deepinfer.md) then opens the engine behind the serving numbers above.

## References

- DeepSeek-AI (2024), DeepSeek-V3 Technical Report: [arXiv:2412.19437](https://arxiv.org/abs/2412.19437)
- Zhao et al. (2025), Insights into DeepSeek-V3: Scaling Challenges and Reflections on Hardware for AI Architectures: [arXiv:2505.09343](https://arxiv.org/abs/2505.09343)
- DeepSeek-AI (2026), DeepSeek-V4: [arXiv:2606.19348](https://arxiv.org/abs/2606.19348); DeepSeek-V4.1-Flash: [arXiv:2609.19969](https://arxiv.org/abs/2609.19969)
- DeepSeek, Day 6 inference system overview: [open-infra-index](https://github.com/deepseek-ai/open-infra-index/blob/main/202502OpenSourceWeek/day_6_one_more_thing_deepseekV3R1_inference_system_overview.md); [The Path to Open-Sourcing the DeepSeek Inference Engine](https://github.com/deepseek-ai/open-infra-index/blob/main/OpenSourcing_DeepSeek_Inference_Engine/README.md); [DeepInfer](https://github.com/deepseek-ai/DeepInfer)
- DeepSeek, [context caching on disk](https://api-docs.deepseek.com/news/news0802/), August 2024
- Large-scale reproductions: [SGLang, 96 H100s](https://lmsys.org/blog/2025-05-05-large-scale-ep/); [vLLM wide-EP](https://vllm.ai/blog/large-scale-serving)

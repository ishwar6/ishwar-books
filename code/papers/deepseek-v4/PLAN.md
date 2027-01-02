# Plan: the DeepSeek-V4 paper series

Paper: "DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence", DeepSeek-AI, arXiv 2606.19348, version 1, 26 April 2026 (date printed on page 1 and in arXiv's history), 58 pages.
The text is in `paper_v1.txt`. The model came out on 24 April 2026 (DeepSeek's release note), two days before the date on the paper.

Every piece of the paper has one owner page.

| Page | Slug | Sections | Equations | Figures, tables, other | State |
|---|---|---|---|---|---|
| b | background-the-road-to-v4 | §1 (why long context), releases and prices before and after | the bill of one agent day | settings files V3.2 and V4 | written, tests pass |
| 1 | part-1-the-big-idea | Title, Abstract, §1 with the summary of results | bytes of a growing cache | Figure 1 | written, tests pass |
| 2 | part-2-the-whole-machine | §2 intro, §2.1, §4.2.1 | Sqrt(Softplus), parameter count | Figure 2 | written, tests pass |
| 3 | part-3-safer-shortcuts | §2.2, §3.4.2 | 1 to 8 | | written, tests pass |
| 4 | part-4-compressed-sparse-attention | §2.3 intro, §2.3.1 | 9 to 19 | Figure 3, grouped output projection | written, tests pass |
| 5 | part-5-heavily-compressed-attention | §2.3.2, §2.3.3, §3.4.3 | 20 to 27 | Figure 4 | written, tests pass |
| 6 | part-6-the-memory-bill | §2.3.4, §3.5 | bytes per token, k1 and k2 | Figure 1 right, Figure 6 | written, tests pass |
| 7 | part-7-the-muon-optimizer | §2.4, §3.4.1 | 28 | Algorithm 1 | written, tests pass |
| 8 | part-8-the-engine-room | §3.1, §3.2, §3.3, §3.4.4 | C/B rule | Figure 5 | written, tests pass |
| 9 | part-9-pre-training | §4.1, §4.2.2, §4.2.3, §4.3 | learning-rate schedule, SwiGLU clamp | Table 1 | NOT WRITTEN: a safety check stopped this page, and it was not tried again |
| 10 | part-10-specialists-and-habits | §5.1 intro, §5.1.1 | | Tables 2, 3, 4, 5, Figure 7 | written, tests pass |
| 11 | part-11-one-student-many-teachers | §5.1.2, §5.2.2 | 29 and the token-level estimate | | written, tests pass |
| 12 | part-12-small-numbers-and-interruptions | §5.2.1, §5.2.3, §5.2.4, §5.2.5 | FP4 and FP8 values, length bias | | written, tests pass |
| 13 | part-13-results | §5.3 | the contest rating, by example | Tables 6, 7, Figures 8, 9, 10 | written, tests pass |
| 14 | part-14-real-work-and-limits | §5.4, §6, Appendices A and B | margin of a win rate | Tables 8 to 14, Figures 11 to 15 | written, tests pass |

Rules for this series: references are few and only AI/ML papers, official code and release notes. Drafts go to the draft folder, and only `assemble.py --publish` writes to content/.

Not written: (none so far)

## Slips and unclear points found in the paper

1. §5.3.2 says V4-Pro beats Kimi and GLM in GPQA. Table 6: V4-Pro 90.1, K2.6 90.5. (Part 13)
2. Table 13: three rows print n = 836, 662, 410, but the counts give 832, 661, 406. Percentages and total fit the counts. (Part 14)
3. §3.1 says travel takes less time than computing. The bars of Figure 5 show 51.7 to 48.3 percent. (Part 8)
4. §3.1 uses d for the inner width of an expert (3,072), the rest of the paper for the width of a token. (Part 8)
5. Table 6 gives 83.5 for "MRCR 1M", Figure 9 shows 0.59 at 1,024K. Mean of the eight bars: 82.3. Not explained. (Part 13)
6. §5.4.2 calls agentic search "only marginally more expensive". Table 10: 31% more input tokens, 17% more output. (Part 14)
7. §5.4.1 calls 60.0 against 39.4 in Table 13 "a marginal improvement". (Part 14 gives only the numbers)
8. §2.3.3: "position -i" with i as the head index; the published code uses the position of the asking token. (Part 5)
9. Equation 8 makes columns, then rows; the published code rows, then columns. (Part 3)
10. §4.1 says a vocabulary of 128K; the published settings say 129,280. (Part 11 uses 129,280)
11. §5.1.1 says V4 introduces a tool-call format with a DSML token. V3.2's published encoder already has that token; V4 renames the outer block. (Part 10)

## Not written

- Part 9, pre-training: §4.1, §4.2.2, §4.2.3, §4.3 and Table 1. A safety check stopped the page. It was not tried again.

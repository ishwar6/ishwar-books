# Plan: the DeepSeek-V4.1-Flash paper series

Paper: "DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression", DeepSeek-AI, arXiv 2609.19969, version 1, 17 September 2026, 51 pages.
The text of the paper is not in this folder. The tools read it from the PDF.

Every piece of the paper has one owner page.

| Page | Slug | Sections | Equations | Figures, tables, other |
|---|---|---|---|---|
| b | background-the-road-to-v4-1 | §1 first half: agents, three places for a memory, what V4 left open | tokens read in a session | |
| 1 | part-1-the-big-idea | Title, Abstract, §1 second half | memory of a context | Figures 1 and 2 |
| 2 | part-2-the-whole-machine | §2 intro, §2.1, §2.1.1, §4.2.1 | the count of weights | Figure 3 |
| 3 | part-3-read-with-half-the-model | §2.2 | 1, and the cost of reading | |
| 4 | part-4-one-memory-for-many-layers | §2.3 intro, §2.3.1 | bytes per token | Figure 4 |
| 5 | part-5-only-the-last-128 | §3.2.1, §3.2.2 | the replay window | |
| 6 | part-6-four-bits-for-the-memory | §2.4.4 | range and bound of a stored number | |
| 7 | part-7-read-the-stream-once | §2.4.1 | 2 to 6, and the traffic counts | |
| 8 | part-8-look-up-and-guess-ahead | §2.4.2, §2.4.3, §3.1.3 | size of the tables, chance that a draft survives | |
| 9 | part-9-balanced-steps-for-big-tables | §2.5 | 7 | Algorithm 1 |
| 10 | part-10-the-engine-room | §3.1.1, §3.2 intro | the loading rule, the overlap schedule | |
| 11 | part-11-worlds-to-practise-in | §5.1 intro, §5.1.1, §5.1.2, §5.1.3 | | Figures 7 and 8 |
| 12 | part-12-a-dial-for-thinking | §5.1.4, §5.3.3, Appendices B.2, B.3 and C | 8 to 17 | Table 2, Figures 9, 11, 12 |
| 13 | part-13-training-without-waiting | §5.2 | length bias | |
| 14 | part-14-results | §4.3, §5.3.1, §5.3.2, §5.3.4, Appendix B.1 | bits per byte, margin of a score | Tables 1, 3, 4, 5, Figure 6 |
| 15 | part-15-teams-and-limits | §5.3.5, §6 | critical path | Figure 10 |

## Not written, on purpose

- §2.3.2 and Figure 5 (how the indexer picks entries, the candidate pool). One line in Part 4, with a link to pages that exist.
- §3.1.2 (training of the shared attention and its indexers across machines). One line in Part 10.
- §4.1 and §4.2.2 (the pre-training recipe: data, schedule, settings, training of the vision encoder). One line in Parts 2 and 9.
- Appendix A (the list of authors).
The index page says this too.

Rules: few references, only AI/ML papers, official code and model files. Drafts go to the folder in V41_DRAFT. Only `assemble.py --publish` writes to content/.

## Slips and unclear points found in the paper

1. §1 says the base model is 5% to 10% better on held-out tests. Figure 6 gives 3.4%, 4.4% and 8.0% against V4-Pro, and 7.6%, 8.6% and 12.7% against V4-Flash. (Part 14)
2. §5.3.3 says accuracy "improves monotonically" with effort on software engineering. The dots of Figure 9 fall from 68.5 at effort 40 to 66.2 at 60. Appendix B.2 says "not monotone". (Part 12)
3. §5.3.2 says effort 60 to 80 needs "less than half" of the tokens of the maximum. Read from Figure 9: 63% to 85% in reasoning, 50% to 61% in DeepSWE, 36% to 62% in Terminal-Bench. (Part 12)
4. §5.3.2 says "roughly 2.5x more output tokens" from effort 25 to 100. Figure 9: 2.7, 2.4 and 5.0 times. (Part 12)
5. Appendix B.3 says no benchmark "ever" degrades when effort goes up. In Figure 12, all eight lines have at least one step down; all end higher than they start. (Part 12)
6. §1 speaks of a "four-kernel implementation" of mHC, §2.4.1 lists three kernels. The fourth is the normalization before the block. (Part 7)

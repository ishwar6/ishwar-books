# Plan: the Super-agent series

Source: "Exploring Super-agent Design: Towards a More Autonomous Agent System", DeepSeek Harness team. Chinese original 31 October 2026, official English (machine translation) 1 November 2026. We quote the English text. The prototype was read at commit 8c32a9d.

Every section, figure and table has one owner page.

| Page | Essay | Figures | Our code |
|---|---|---|---|
| Background | title, top note, first lines of §9 | | sa_partb_reread.py |
| 1 The attention ceiling | §1 | 1, 2, 3 | sa_part1_attention.py |
| 2 Router and Workers | §2, §2.1 (without batching), §2.2 | 4 | sa_part2_morning.py |
| 3 Which messages matter | §3, §3.1, §3.2 | 5, 6, 7 | sa_part3_filter.py (real model), sa_part3_load.py |
| 4 What goes into the window | §3.3 | 8 | sa_part4_recall.py (real tokenizer) |
| 5 Act early, keep talking | §3.4, §4, §4.1, §4.2 | 9, 10 | sa_part5_ahead.py, sa_part5_duplex.py (real event loop) |
| 6 Never offline | §5, §5.1, §5.2, §6 | 11 | sa_part6_crash.py (real process), sa_part6_watchdog.py |
| 7 The team chat test | §7, §7.1, results table, its limits | 12, 13 (the table) | sa_part7_tail.py |
| 8 Can one Router keep up | §2.1 (batching), §7.2 | 14 | sa_part8_batch.py (real model), sa_part8_queue.py |
| 9 Open problems | §8, §8.1 to §8.4, §9 | | sa_part9_key.py |

## Rules of this series

- Our runs are called "our simulation", "our test" or "our measurement", and each has a box that says what it does not show.
- Product facts on dots, Muse and Instinct come from the companies' own pages, read on 2 January 2027. They are company statements. What a page does not say is "not disclosed".
- The essay is a web article, so there is no side-by-side reader. Passages are quoted as text, and its figures are shown as pictures.

## Build

    export SA_DRAFT=<a folder outside the repo>
    bash build.sh 3            # one part: figures, sketches, map, page, maths, tests, quotations
    python assemble.py --strict --publish

`--publish` writes the pages and index.md to content/papers/deepseek-superagent and names old pages to delete. The essay text for check_quotes.py is not in the repo (see that file). series_map.json goes to code/maps/deepseek-superagent.json.

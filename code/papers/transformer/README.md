# Attention Is All You Need, explained (code)

Code and results for the breakdown of *Attention Is All You Need* (Vaswani et al., 2017; arXiv:1706.03762) at
https://ishwarj.com/papers/transformer/

Every number in the articles that does not come from the paper comes from one of these scripts, and the exact output is
saved in `results/`.

| File | What it does |
|---|---|
| `partb.md`, `part1.md` ... `part7.md` | the sources of the pages. Each holds several pages: a `<!--PAGE ... -->` mark starts a new one |
| `summary.md` | the source of the one-page summary |
| `assemble.py` | turns the sources into `content/papers/transformer/<slug>.md` with the figures in place. It checks the length of each page, the images and the language. Usage: `python assemble.py b 1 2 3 4 5 6 7 s --strict` |
| `tx_partN.py`, `tx_partN_*.py` | the experiments and worked examples of part N (see each file's docstring) |
| `tx_part2_checks.py`, `tx_part5_checks.py` | extra checks: the bias and ReLU on the released model; the true peaks of Adam, repeated test lists, and a clean comparison of two start sizes |
| `scratch/` | the whole Transformer in readable PyTorch, with its own README |
| `test_partb.py`, `test_part1.py` ... `test_part7.py`, `test_summary.py` | compute the worked numbers again and check that the pages show them. `testlib.py` also checks each quotation against the paper, each printed output against `results/`, and each equation that has only numbers |
| `common.py` | a log that prints and saves to `results/<name>_stdout.txt`, and JSON results |
| `paper_shots.py`, `shots_partN.py` | download the paper, highlight phrases and crop excerpts into `public/img/papers/transformer/` |
| `sketches.mjs`, `sketches_pages.mjs`, `sketches_s.mjs` | the hand-drawn figures, as SVG that follows the theme (`../sketch.mjs`) |
| `figlib.py`, `figs_partN.py` | draw the charts from the results |
| `termshot.py` | renders a saved log as a picture of a terminal |
| `reader.py` | builds the side-by-side reader (/papers/transformer/read): the annotated PDF and the map from each box to its page, in `public/papers/pdf/`. Run it after `assemble.py` |

The mind maps of the pages are in `code/maps/transformer-paper.json`.

```bash
pip install torch transformers sentencepiece pymupdf pillow
python tx_part1.py                   # and the other tx_part*.py scripts; they load Helsinki-NLP/opus-mt-en-de once (about 300 MB)
python assemble.py 1 --strict
python test_part1.py
```

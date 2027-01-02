# Vision Transformer, explained (code)

Code and results for the six-part breakdown of *An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale*
(Dosovitskiy et al.; arXiv:2010.11929) at https://ishwarj.com/papers/vit/

Every number in the articles that does not come from the paper comes from one of these scripts, and the exact output is saved in `results/`.

| File | What it does |
|---|---|
| `vit_partN*.py` | the experiments and worked examples of part N (see each file's docstring) |
| `common.py` | a log that prints and saves to `results/<name>_stdout.txt`, and JSON results |
| `paper_shots.py`, `shots_partN.py` | download the paper, highlight phrases and crop excerpts into `public/img/papers/vit/` |
| `sketches_5.mjs`, `sketches_6.mjs`, `sketches_s.mjs` | the hand-drawn figures of parts 5 and 6 and of the summary page, as theme-aware SVG (`../sketch.mjs`) |
| `tint.py`, `vit_tiny.py` | colour maps for pictures of model insides, and the small ViT of the masked patch experiment |
| `test_partN.py`, `test_summary.py` | compute the worked numbers again and check that the pages show them; compare the program output on the pages with `results/` |
| `test_vit_pages.py` | the helpers and the paper's tables for `test_part1.py` to `test_part4.py` and `test_summary.py` |
| `figlib.py`, `vitfig.py`, `alammar.py`, `figs_partN.py` | draw the SVG figures from the results (theme-aware CSS classes, no hard-coded colours) |
| `termshot.py` | renders a saved log as a terminal screenshot PNG |
| `assemble.py` | turns `partN.md` (and `summary.md`) into `content/papers/vit/<slug>.md`, inserting the figures; checks images, em dashes and banned words. Each part has several pages: a `<!--PAGE ... -->` mark in the source starts a new one. `VIT_OUT=<folder>` writes to another folder |
| `reader.py` | builds the side-by-side reader (/papers/vit/read): our annotated copy of the paper and the map from each box to its place in the PDF, in `public/papers/pdf/` |
| `check_md.mjs` | renders a page's maths with KaTeX and reports errors (run from the repo root) |
| `results/` | the JSON and text output every number in the articles comes from |

```bash
pip install torch transformers datasets pymupdf pillow
python vit_part1.py && python vit_part1_math.py      # and the other vit_part*.py scripts
python shots_part1.py                                 # paper excerpts (needs pymupdf)
python figs_part1.py && python assemble.py 1
```

## The side-by-side reader

`python reader.py` (after `assemble.py`) builds /papers/vit/read. It reads the assembled parts in
`content/papers/vit/`, takes every box of the ViT paper itself (a box title that starts with `·`; boxes that show a
different paper are skipped) in article order, and finds each screenshot's job in `shots_partN.py`.
`paper_shots.shot(dry=True)` then gives the page, the crop and the highlights without rendering a PNG. A box with
two screenshots (a passage that runs onto the next page) gets two regions. The script draws the highlights, a
numbered teal dot and a bar beside each passage into the PDF, makes the images smaller, and writes
`public/papers/pdf/vit.pdf` and `vit.json`. Run it again after every new part, then `npm run content`.

# Mind maps for the whole site

One file for each group of pages. `scripts/build-content.mjs` draws the maps (hand-drawn lines, by `code/attention/maps.mjs`) and puts them on their pages, so the articles themselves do not change. The Attention section has its own maps in `code/attention`.

```json
{
  "pages": {
    "papers/vit/part-4-results": {
      "centre": "ViT results",
      "say": "The page in one sentence: this is the caption.",
      "branches": [{ "t": "Why does it win?", "c": 3, "n": ["a note", "another note"] }]
    }
  },
  "series": {
    "papers/vit": {
      "centre": "ViT",
      "at": "before: How to read the boxes",
      "branches": [{ "t": "The idea", "c": 1, "pages": { "papers/vit/part-1-the-big-idea": "an image is cut into words" } }]
    }
  }
}
```

- `pages`: the key is the address of the page. 4 to 6 branches, 2 to 4 notes each, a note of at most 72 characters (best below 55).
- `c` is the colour: 1 blue, 2 orange, 3 green (the answer, the result), 4 violet, `"bad"` red (a problem or a limit), 0 plain.
- Reading order: the first half of the branches is the left column, top to bottom, then the right column.
- `series`: the map of a whole series on its front page (or `inference` and `deepseek` for the section pages). 4 to 6 branches, one line for each page, in reading order. A line is a link.
- Place: below "Summary", "Key takeaways" or a similar heading. If a page has none, the map gets its own heading "This page on one map" before the references. `"at": "below: <heading>"` or `"before: <heading>"` chooses another place, `"title"` another name for the new heading.

Tools: `node code/maps/read.mjs <file.md>` (the page as plain text), `node code/maps/check.mjs [group]` (shape, addresses, and every number that is not on its page), `node code/maps/view.mjs <group> <folder>` (pictures).

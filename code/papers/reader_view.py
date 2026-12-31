"""Add the printed area to the maps of the side-by-side reader, so that the page can cut off the empty margins.

Every reader.py writes public/papers/pdf/<paper>.json. Run this after it. It adds two numbers in PDF points:
  view: [x0, x1]   the part of the page width that has text, figures or our number marks (the arXiv stamp is left out)
  col:  width      the width of one text column, which a phone shows at full width
Usage: python code/papers/reader_view.py"""
import glob, json, os
import numpy as np
import pymupdf

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'public', 'papers', 'pdf')
PAD = 10

for path in sorted(glob.glob(os.path.join(OUT, '*.json'))):
    meta = json.load(open(path))
    left, right = [], []
    for page in pymupdf.open(path[:-5] + '.pdf'):
        pix = page.get_pixmap(dpi=72, colorspace=pymupdf.csGRAY)
        ink = np.frombuffer(pix.samples, np.uint8).reshape(pix.h, pix.stride)[:, :pix.w] < 200
        cols = np.where(ink.any(axis=0))[0]
        if page.number == 0:
            cols = cols[cols > 0.09 * pix.w]      # the arXiv stamp runs up the left edge of the first page
        if len(cols):
            left.append(cols[0])
            right.append(cols[-1])
    width = meta['pages'][0][0]
    meta['view'] = [max(0, int(min(left)) - PAD), min(int(width), int(max(right)) + PAD)]
    spans = [max(h[2] for h in r['hl']) - min(h[0] for h in r['hl']) for b in meta['boxes'] for r in b['regions'] if r['hl']]
    meta['col'] = round(float(np.percentile(spans, 90)) + 2 * PAD)
    json.dump(meta, open(path, 'w'), separators=(',', ':'))
    print(os.path.basename(path)[:-5].ljust(22), 'view', meta['view'], 'of', width, 'column', meta['col'])

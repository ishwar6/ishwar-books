"""Every quotation in a "From the paper" box must stand in the paper, word for word. Usage: python check_quotes.py <part> [...]
Boxes of other papers (with a name after [!PAPER]) are listed, not checked."""
import os, re, sys, unicodedata
from paper_shots import SAM, pdf
H = os.path.dirname(os.path.abspath(__file__))
norm = lambda t: re.sub(r'[^0-9a-z%]', '', unicodedata.normalize('NFKC', t).lower())
paper = norm(' '.join(p.get_text() for p in pdf(SAM)))   # the text comes from the PDF; no copy of it lives in the repo
bad = n = 0
for part in sys.argv[1:]:
    box = ''
    for i, l in enumerate(open(os.path.join(H, f'part{part}.md')), 1):
        if l.startswith('> [!PAPER]'): box = 'own' if l.startswith('> [!PAPER] ·') else 'other'
        elif not l.startswith('>'): box = ''
        if box and l.startswith('> **What it says:**'):
            for q in re.findall(r'"([^"]+)"', l):
                if box == 'other': print(f'part {part} line {i}: other paper, check by hand: {q}'); continue
                n += 1
                for piece in q.split('...'):
                    if norm(piece) not in paper: bad += 1; print(f'part {part} line {i}: NOT in the paper: {piece}')
print(f'{n} quotations, {bad} not found'); sys.exit(bool(bad))

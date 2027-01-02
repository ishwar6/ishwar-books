"""Every quotation in a "From the paper" box must stand in the essay, word for word. Usage: python check_quotes.py <part> [...]
The essay is a web article and is not copied into this repository. Save its official English text (the X Article, with the figure
captions) to the file named by SA_ESSAY; the default is ~/.cache/papers/superagent_essay_en.txt.
Boxes of other sources (with a name after [!PAPER]) are listed, not checked."""
import os, re, sys, unicodedata
H = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get('SA_ESSAY', os.path.expanduser('~/.cache/papers/superagent_essay_en.txt'))
norm = lambda t: re.sub(r'[^0-9a-z%]', '', unicodedata.normalize('NFKC', t).lower())
essay = norm(open(SRC).read())
bad = n = 0
for part in sys.argv[1:]:
    box = ''
    for i, l in enumerate(open(os.path.join(H, f'part{part}.md')), 1):
        if l.startswith('> [!PAPER]'): box = 'own' if l.startswith('> [!PAPER] ·') else 'other'
        elif not l.startswith('>'): box = ''
        if box and l.startswith('> **What it says:**'):
            for q in re.findall(r'"([^"]+)"', l):
                if box == 'other': print(f'part {part} line {i}: other source, check by hand: {q}'); continue
                n += 1
                for piece in q.split('...'):
                    if norm(piece) not in essay: bad += 1; print(f'part {part} line {i}: NOT in the essay: {piece}')
print(f'{n} quotations, {bad} not found'); sys.exit(bool(bad))

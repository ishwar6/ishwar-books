"""Write part7.md, the two-page list of the main equations, from the <!--EQ: name | what it is for--> marks in the sources.
Run it before assemble.py 7. Nothing on these pages is typed by hand, so they cannot differ from the articles."""
import json, re
from assemble import HERE, ROOT, pages_of, sources, anchor

# equations of the maths pages that an earlier page already shows in the same or nearly the same form
AGAIN = {'Dot product', 'Softmax', 'Weighted mix', 'Masked softmax', 'Many heads', 'Wave positions', 'RoPE', 'ALiBi', 'Score with a separate position key',
         'Size of a cache', 'Cache of mixed layers', 'Time of one step', 'Merging the heads of a group', 'Notes of MLA', 'Absorption', 'Pairs of a whole text',
         'Pairs with a window', 'Work of a layer', 'Score of the scout', 'Loss of the scout', 'Cost of sparse attention', 'Softmax in blocks', 'Moving the brackets',
         'Linear attention', 'Capacity of a memory', 'Delta rule', 'Forget gate', 'Gated DeltaNet', 'Kimi Delta Attention', 'State-space step', 'YaRN ramp'}
MATHS = 'All the maths, start to end'
stages = [(s['title'], [p['slug'] for p in s['parts']]) for s in json.load(open(ROOT / 'src/data/attention.json'))['stages'] if s['parts']]
pages = {slug: body for part in sources() if part != '7' for _, ps in [pages_of(part)] for slug, _, body in ps}
out, n, missed = {}, 0, set(AGAIN)
for title, slugs in stages:
    rows = []
    for slug in slugs:
        at = None
        for m in re.finditer(r'^#{2,3} ([^\n]+)$|^<!--EQ: ([^\n|]+?) *\| *([^\n]+?) *-->\n(\$\$\n.*?\n\$\$|\$\$[^\n]*\$\$)$', pages.get(slug, ''), re.M | re.S):
            if m[1]: at = anchor(m[1]); continue
            if title == MATHS and m[2] in AGAIN: missed.discard(m[2]); continue
            n += 1; rows.append(f'**[{m[2]}]({slug}.md{"#" + at if at else ""}).** {m[3][0].upper() + m[3][1:].rstrip(".")}.\n\n{m[4]}\n')
    if rows: out[title] = f'## {title if title != MATHS else "Behind the proofs"}\n\n' + '\n'.join(rows)
assert not missed, f'not found on the maths pages: {missed}'
first, second = list(out)[:3], list(out)[3:]
INTRO = 'If a symbol is new, follow the link in the name: that page explains every symbol and works the equation out with small numbers.'
(HERE / 'part7.md').write_text(f"""---
title: "Every Equation of Attention, 1: One Look Back, Position and Storage"
description: "The main equations of the first three stages in reading order: what each one is for, and the page that works it out by hand."
date: 2027-01-01
tags: [attention, maths, reference]
series: "Attention, From the Ground Up"
series_part: 99
motif: grid
accent: "#f2c14e"
---

The section has {n} main equations, and they stand on two pages in the order of the parts. This page goes from the first dot product to the smaller caches. {INTRO}

""" + '\n'.join(out[t] for t in first) + f"""
**Next:** [the second half of the list](attention-every-equation-2.md).

<!--PAGE
slug: attention-every-equation-2
title: "Every Equation of Attention, 2: Fewer Words, Fixed Memory and the Proofs"
description: "The main equations of sparse and linear attention, and the ones behind the proofs, each with a link to the page that works it out."
-->
This is the second half of the list that starts with [one look back](attention-every-equation.md). {INTRO}

""" + '\n'.join(out[t] for t in second) + """
This is the end of the section. [The attention page](/attention) shows the whole path again.
""")
print('equations:', n)

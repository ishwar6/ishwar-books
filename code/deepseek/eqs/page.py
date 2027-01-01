"""Write code/deepseek/part12.md, the one-page list of the main equations, from the records of the test bench.

Run bench.py first. Every entry marked main=True becomes one item: the equation, where it came from, why it matters, and a
link to the page that derives it. Nothing here is typed by hand, so the list cannot differ from the articles.
"""
import json, pathlib, re
HERE = pathlib.Path(__file__).resolve().parent
PARTS = HERE.parent
GROUPS = [   # heading, sources, the page that explains them (first slug of the source; the assembler finds the right page)
    ('The size of a model', ['p1'], {'p1': 'deepseek-1-every-model-and-what-is-open'}),
    ('Inside V3: experts and memory', ['p2'], {'p2': 'deepseek-2-the-v3-architecture'}),
    ('Training V3', ['p3'], {'p3': 'deepseek-3-training-v3'}),
    ('Learning to reason', ['p4'], {'p4': 'deepseek-4-r1-and-reasoning-by-rl'}),
    ('Sparse attention', ['p5', 'p11'], {'p5': 'deepseek-5-sparse-attention-and-v3-2', 'p11': 'deepseek-late-2026-releases'}),
    ('A million tokens: V4', ['p6'], {'p6': 'deepseek-6-v4-and-v4-1'}),
    ('Running and serving', ['p7', 'p9'], {'p7': 'deepseek-7-running-deepseek', 'p9': 'deepseek-9-deepinfer'}),
    ('Code, proofs and pictures', ['p8'], {'p8': 'deepseek-8-the-specialised-models'}),
]
KIND = {'paper': 'From', 'derived': 'Our own step, from', 'standard': 'A textbook result,', 'count': 'Our own count, from'}
recs = {k: json.loads(f.read_text()) for k in [s for g in GROUPS for s in g[1]] if (f := PARTS / f'results/eqs_{k}.json').exists()}
every = [json.loads(f.read_text()) for f in sorted((PARTS / 'results').glob('eqs_*.json'))]
n, shown = sum(map(len, every)), sum(len({t for e in r for t in e['tex']}) for r in every)
assert all(e['ok'] for r in every for e in r), 'a test fails: fix it first'
L = []
for head, srcs, slug in GROUPS:
    L.append(f'\n## {head}\n')
    for k in srcs:
        for e in recs.get(k, []):
            if not e['main'] or not e['tex']: continue
            src = f"[{e['source']}]({e['url']})" if e['url'] else e['source']
            L += [f"### {e['name']}\n", f"$$\n{e['tex'][0]}\n$$\n", f"**Why it matters.** {e['matters']}\n",
                  f"{KIND[e['kind']]} {src}. [See each step]({slug[k]}.md#{e['at']}).\n"]
body = '\n'.join(L)
(PARTS / 'part12.md').write_text(f'''---
title: "The Main Equations of DeepSeek, on One Page"
description: "The equations behind DeepSeek's models in one list: what each one says, where it came from, why it matters, and the page that derives it by hand."
date: 2027-01-01
series: "DeepSeek, From the Ground Up"
series_part: 99
tags: [deepseek, maths, reference]
---

This page is a list to come back to. It holds the main equations of the series, in the order of the topics. Each one has its source, the reason it matters, and a link to the page that builds it step by step. If the signs are new to you, start with [the maths from zero](deepseek-10-the-maths-from-zero.md).

**How we tested them.** Every displayed equation of this series, and of our pages on [the DeepSeek-R1 paper](/papers/deepseek-r1/), has a test in [our code](https://github.com/ishwar6/ishwar-books/tree/main/code/deepseek/eqs). There are {n} tests for {shown} displayed equations. A test works out the result from the definitions and compares it with the number on the page.

A derivation is checked on many random inputs, or with computer algebra. The tests check our maths. They do not check that a lab measured its own results correctly.
{body}
> [!TAKEAWAYS]
> - Most of these equations are not new. DeepSeek often takes a known idea and changes one part of it.
> - Each link goes to the page with the derivation, the worked example and the original paper.
> - The tests are open. You can run them yourself with one command.
''')
print(f'{n} tests, {shown} displayed equations, {body.count("### ")} on the page')

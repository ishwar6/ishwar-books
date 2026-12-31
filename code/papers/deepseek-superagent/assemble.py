"""Turn code/papers/deepseek-superagent/partN.md into a site page: replace {{FIG:key|caption}} with the SVG figures
of results/figs.json and write content/papers/deepseek-superagent/<slug>.md.

    python assemble.py        # every part

Refuses em dashes, unreplaced placeholders, missing images and words that must never appear on the site."""
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', '..')
OUT = os.path.join(ROOT, 'content', 'papers', 'deepseek-superagent')
SLUGS = {'1': 'part-1-one-agent-many-tasks', '2': 'part-2-always-on-tested-and-the-agents-you-know'}
EM_DASH = chr(0x2014)
BANNED = ['Chat' + 'GPT', 'You' + 'Tube', 'lecture', 'Cl' + 'aude', 'off' + 'loop', 'Ala' + 'mmar']


def build(n):
    src = open(os.path.join(HERE, f'part{n}.md')).read()
    figs = json.load(open(os.path.join(HERE, 'results', 'figs.json')))

    def fig(m):
        key, cap = m.group(1), m.group(2)
        return f'<figure class="fig">{figs[key]}<figcaption>{cap}</figcaption></figure>'

    md = re.sub(r'\{\{FIG:([\w-]+)\|([^}]*)\}\}', fig, src)
    problems = []
    if EM_DASH in md:
        problems.append(f'{md.count(EM_DASH)} em dashes')
    if '{{' in md:
        problems.append('unreplaced placeholder')
    for w in BANNED:
        if w.lower() in md.lower():
            problems.append(f'banned word: {w}')
    for img in re.findall(r'\]\((/img/[^)\s]+)\)', md):
        if not os.path.exists(os.path.join(ROOT, 'public', img.lstrip('/'))):
            problems.append(f'missing image {img}')
    if problems:
        sys.exit(f'part {n}: ' + '; '.join(problems))
    path = os.path.join(OUT, SLUGS[n] + '.md')
    open(path, 'w').write(md)
    body = re.sub(r'<figure.*?</figure>', '', md, flags=re.S)
    body = re.sub(r'<details>.*?</details>', '', body, flags=re.S)
    body = body.split('\n## References')[0]
    main = len(re.findall(r"[A-Za-z0-9][\w'.,%-]*", re.sub(r'^---.*?---', '', body, flags=re.S)))
    total = len(re.findall(r"[A-Za-z0-9][\w'.,%-]*", re.sub(r'<[^>]+>', ' ', md)))
    print(f'part {n}: wrote {os.path.relpath(path, ROOT)}  main path about {main} words, {total} words in all')


for n in (sys.argv[1:] or sorted(SLUGS)):
    if os.path.exists(os.path.join(HERE, f'part{n}.md')):
        build(n)

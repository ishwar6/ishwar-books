"""Assemble the article from article.md with the saved theme-aware SVG figures and the places for its 3D scenes
(drawn by src/components/OptimizerScenes.tsx; the caption is what a reader without 3D gets). Refuses em dashes, banned words,
unresolved figure placeholders and unfilled XX markers. Reports sentences over 25 words."""
from pathlib import Path
import json, re
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
s = (HERE / 'article.md').read_text()
figures = json.loads((HERE / 'results/figures.json').read_text())
s = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', lambda m: f'<figure class="fig">{figures[m[1]]}<figcaption>{m[2]}</figcaption></figure>', s)
s, scenes = re.subn(r'\{\{SCENE:(\w+)\|([^}]*)\}\}', lambda m: f'<figure class="scene3d"><div class="scene3d-box" data-scene="{m[1]}"></div><figcaption>{m[2]}</figcaption></figure>', s)
assert '{{' not in s, 'Unresolved placeholder'
assert '\u2014' not in s, 'Em dash found'
assert not re.search(r'XX[A-Z]', s), 'Unfilled XX marker'
BANNED = ('claude', 'chatgpt', 'alammar', 'plain english', 'simple words', 'simply put', 'utilize', 'in order to')
low = s.lower()
for w in BANNED:
    assert w not in low, f'Banned: {w}'
prose = re.sub(r'<figure.*?</figure>', '', s, flags=re.S)
body = re.sub(r'```.*?```', '', prose.split('---', 2)[2], flags=re.S)
body = re.sub(r'\$\$.*?\$\$', 'X', body, flags=re.S)
long_ = []
for para in body.split('\n\n'):
    if para.lstrip().startswith(('|', '#', '<', '1.', '2.', '3.', '4.', '5.', '6.', '7.', '8.', '9.')):
        continue
    for sent in re.split(r'(?<=[.!?])\s+', re.sub(r'^[>\-\s]+', '', para.replace('\n', ' '))):
        if len(sent.split()) > 25:
            long_.append(sent)
path = ROOT / 'content/writings/racing-adamw-on-a-laptop.md'
path.write_text(s)
print('Assembled', path.name, len(prose.split()), 'words;', s.count('<figure class="fig">'), 'figures;', scenes, '3D scenes;', len(long_), 'sentences over 25 words')
for x in long_:
    print('  LONG:', x[:140])

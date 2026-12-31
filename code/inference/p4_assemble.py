"""Build content/writings/llm-inference-4-speculative-decoding.md from p4_article.md, results/p4_figs.json and the sketches."""
import json, os, re, sys
from series import HERE, add, check
ROOT = os.path.join(HERE, '..', '..')
F = json.load(open(os.path.join(HERE, 'results', 'p4_figs.json')))
s = open(os.path.join(HERE, 'p4_article.md')).read()
problems = check(s, 4)
s = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', lambda m: f'<figure class="fig">{F[m[1]]}<figcaption>{m[2]}</figcaption></figure>', add(s, 4))
assert '{{' not in s, 'unreplaced placeholder'
for img in re.findall(r'\]\((/img/[^)]+)\)', s):
    assert os.path.exists(os.path.join(ROOT, 'public', img.lstrip('/'))), f'missing image {img}'
if problems and '--strict' in sys.argv:
    raise SystemExit('English problems: not written')
open(os.path.join(ROOT, 'content', 'writings', 'llm-inference-4-speculative-decoding.md'), 'w').write(s)
print('written')

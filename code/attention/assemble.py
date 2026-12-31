"""Turn code/attention/partN.md into a site page: replace {{FIG:key|caption}} with the generated SVG figures."""
import json, os, re, sys
os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, '../inference')
from series import add, check
part = sys.argv[1]
slug = {'1': 'attention-1-self-attention', '2': 'attention-2-mqa-gqa-mla', '3': 'attention-3-sliding-window-sparse', '4': 'attention-4-linear-hybrid'}[part]
F = json.load(open(f'results/figs_part{part}.json'))
s = open(f'part{part}.md').read()
check(s, part, 'attention')
s = add(s, part, '.')
s = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', lambda m: f'<figure class="fig">{F[m.group(1)]}<figcaption>{m.group(2)}</figcaption></figure>', s)
assert '{{' not in s, 'unreplaced figure'
assert '\u2014' not in s, 'em dash found'   # U+2014, written as an escape
open(f'../../content/writings/{slug}.md', 'w').write(s)
print('wrote', slug, len(s.split()), 'words')

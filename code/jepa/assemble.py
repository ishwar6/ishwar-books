"""Turn code/jepa/pages/<slug>.md into content/writings/<slug>.md.

    python code/jepa/assemble.py g3                 # every page of writer group 3
    python code/jepa/assemble.py <slug> [<slug>]    # single pages
    python code/jepa/assemble.py                    # all pages that exist
    add --strict to refuse a page with problems in its English or its length

Placeholders in a page:
    {{SK:key|caption}}     a hand-drawn sketch, from results/sketches_gN.json (written by sketches_gN.mjs)
    {{FIG:key|caption}}    a chart, from results/figs_gN.json (written by figs_gN.py)
    {{SCENE:key|caption}}  the place of a 3D scene (src/components/jepa/gN.tsx, keys start with jp_)
The order of the pages is the order in src/data/jepa.json. `group: N` in the frontmatter says whose page it is; it is not published.
"""
import importlib.util, json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT / 'content/writings'
LIMIT = 3300   # words: 15 minutes at 220 words a minute, as in scripts/build-content.mjs
BANNED = ['Alammar', 'ChatGPT wrote', 'Miro ', 'Vizuara', 'plain English', 'simple words', 'simply put', "let's dive", 'in simple terms']

spec = importlib.util.spec_from_file_location('ste', ROOT / 'code/papers/vllm/assemble.py')
ste = importlib.util.module_from_spec(spec); spec.loader.exec_module(ste)

ORDER = [p['slug'] for s in json.loads((ROOT / 'src/data/jepa.json').read_text())['stages'] for p in s['parts']]


def pictures(kind, group):
    f = HERE / f'results/{kind}_g{group}.json'
    return json.loads(f.read_text()) if f.exists() else {}


def build(slug, strict):
    src = (HERE / f'pages/{slug}.md').read_text()
    _, front, body = src.split('---\n', 2)
    group = re.search(r'^group: (\w+)$', front, re.M)
    assert group, f'{slug}: no "group: N" in the frontmatter'
    sketches, figs, used = pictures('sketches', group[1]), pictures('figs', group[1]), set()

    def pic(store, cls):
        def put(m):
            if m[1] not in store:
                sys.exit(f'{slug}: no picture with the key {m[1]}')
            used.add(m[1])
            return f'<figure class="{cls}">{store[m[1]]}<figcaption>{m[2]}</figcaption></figure>'
        return put
    body = re.sub(r'\{\{SK:(\w+)\|([^}]*)\}\}', pic(sketches, 'fig sketch'), body)
    body = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', pic(figs, 'fig'), body)
    body = re.sub(r'\{\{SCENE:(jp_\w+)\|([^}]*)\}\}', lambda m: f'<figure class="scene3d"><div class="scene3d-box" data-scene="{m[1]}"></div><figcaption>{m[2]}</figcaption></figure>', body)
    left = re.search(r'.{0,30}\{\{(?:SK|FIG|SCENE).{0,40}', body)
    assert not left, f'{slug}: unresolved placeholder near {left[0]!r}'
    assert chr(0x2014) not in front + body, f'{slug}: em dash found'
    for w in BANNED:
        assert w.lower() not in (front + body).lower(), f'{slug}: banned phrase {w!r}'
    for img in re.findall(r'[(\"](/img/[^)\s"]+)[)"]', body):
        assert (ROOT / 'public' / img.lstrip('/')).is_file(), f'{slug}: missing image {img}'
    for to in re.findall(r'\]\(([\w-]+)\.md', body):
        assert to in ORDER or (OUT / f'{to}.md').exists(), f'{slug}: link to an unknown page {to}'
    desc = re.search(r'^description: "(.*)"$', front, re.M)
    assert desc and len(desc[1]) <= 200, f'{slug}: description missing, not in quotes, or over 200 characters'
    prose = re.sub(r'<details>.*?</details>', '', re.sub(r'<figure.*?</figure>', '', body, flags=re.S), flags=re.S)
    problems = ste.ste_report(prose, slug)
    # the same steps, in the same order, as readingMinutes in scripts/build-content.mjs
    plain = re.sub(r'```[\s\S]*?```', '', body)
    plain = re.sub(r'<figure[\s\S]*?</figure>|<svg[\s\S]*?</svg>', '', plain)
    words = len(re.sub(r'</?[a-zA-Z][\w-]*(?:\s[^<>]*)?/?>', ' ', plain).split())
    if strict and (problems or words > LIMIT):
        sys.exit(f'{slug}: not written ({problems} English problems, {words} words)')
    front = re.sub(r'^group: .*\n', '', front, flags=re.M)
    front = re.sub(r'^series_part: .*\n', '', front, flags=re.M) + f'series_part: {ORDER.index(slug) + 1}\n'
    (OUT / f'{slug}.md').write_text(f'---\n{front}---\n{body}')
    print(f'Part {ORDER.index(slug) + 1}: {slug}.md, {words} words, about {round(words / 220)} min, {body.count("<figure")} figures'
          + ('   TOO LONG: over 15 minutes' if words > LIMIT else ''))
    return group[1], used


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    have = [s for s in ORDER if (HERE / f'pages/{s}.md').exists()]
    for f in (HERE / 'pages').glob('*.md'):
        if f.stem not in ORDER:
            print(f'not in src/data/jepa.json, skipped: {f.stem}')
    group = lambda s: re.search(r'^group: (\w+)$', (HERE / f'pages/{s}.md').read_text(), re.M)
    todo = [s for s in have if not args or s in args or (group(s) and f'g{group(s)[1]}' in args)]
    used = {}
    for s in todo:
        g, u = build(s, '--strict' in sys.argv)
        used.setdefault(g, set()).update(u)
    for g, u in used.items():   # a picture that no page shows is a mistake
        if {s for s in have if group(s)[1] == g} <= set(todo):
            spare = (set(pictures('sketches', g)) | set(pictures('figs', g))) - u
            if spare:
                print(f'group {g}: pictures that no page uses: {sorted(spare)}')

"""Turn code/attention/partN.md into the pages of the series.

    python assemble.py 3            # one source
    python assemble.py              # every source
    python assemble.py 3 --strict   # refuse to write with long sentences, or a page over 15 minutes

One source holds one or more pages. A new page starts at a marker:
    <!--PAGE
    slug: attention-...
    title: "..."
    description: "..."
    -->
The first page keeps the slug of SLUGS and the frontmatter of the file. Placeholders:
    {{FIG:key|caption}}    a figure from results/figs_partN.json (figs_partN.py)
    {{SK:key|caption}}     a hand-drawn sketch from results/sketches_pN.json (sketches_pN.mjs)
    {{SCENE:key|caption}}  the place of a 3D scene (src/components/attn/partN.tsx)
    {{MAP:key|caption}}    a mind map of maps_p8.json in the text; {{BIG}} is the map of the whole section
    {{N:slug}}             the number of a page in the reading order
The mind map of a page (maps_pN.json, drawn by maps.mjs) goes below its heading "## Summary", or above the first heading.
A line <!--EQ: name | what it is for--> directly above a $$ block puts that equation on the page of all equations (equations.py).
A link to a heading, [text](attention-....md#heading), goes to the page that holds the heading now.
"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE.parent / 'inference'))
from series import add, check

SLUGS = {'1': 'attention-1-self-attention', '5': 'attention-position-before-rope', '2': 'attention-2-mqa-gqa-mla', '3': 'attention-3-sliding-window-sparse',
         '4': 'attention-4-linear-hybrid', '6': 'attention-maths-scores-and-softmax', '7': 'attention-every-equation',
         '8': 'attention-revise-on-one-map'}   # reading order
LIMIT = 15
NEW = '2027-01-01'   # the long articles became short pages
MARK = re.compile(r'^<!--PAGE\n(.*?)\n-->\n', re.S | re.M)


def pages_of(part):
    _, front, rest = (HERE / f'part{part}.md').read_text().split('---\n', 2)
    bits = MARK.split(rest)
    out = [(SLUGS[part], {}, bits[0])]
    for k in range(1, len(bits), 2):
        head = dict(l.split(': ', 1) for l in bits[k].strip().splitlines())
        assert set(head) == {'slug', 'title', 'description'}, f'source {part}: a PAGE marker needs slug, title and description'
        out.append((head.pop('slug').strip(), head, bits[k + 1]))
    return front, out


MAPS = HERE / 'results/maps.json'


def with_map(slug, body):
    maps = json.loads(MAPS.read_text()) if MAPS.exists() else {}
    def inline(m):
        assert m[1] in maps, f'{slug}: no map {m[1]}'
        return f'<figure class="fig sketch mm">{maps[m[1]]["svg"]}<figcaption>{m[2]}</figcaption></figure>'
    body, n = re.subn(r'\{\{MAP:([\w-]+)\|([^}]*)\}\}', inline, body)
    if '{{BIG}}' in body: body = body.replace('{{BIG}}', json.loads((ROOT / 'src/data/attention-map.json').read_text())['html'])
    if n or slug == 'attention-revise-with-cards': return body
    if slug not in maps: print(f'   no mind map for {slug}'); return body
    m = maps[slug]
    fig = f'<figure class="fig sketch mm">{m["svg"]}<figcaption>{m["say"]}</figcaption></figure>'
    at = re.search(r'^## Summary.*\n', body, re.M)
    if at: return body[:at.end()] + f'\n{fig}\n' + body[at.end():]
    at = re.search(r'^## ', body, re.M)
    return body[:at.start()] + f'{fig}\n\n' + body[at.start():]


def sources():
    return [p for p in SLUGS if (HERE / f'part{p}.md').exists()]


def anchor(h):
    h = re.sub(r'\$\$(.*?)\$\$', r'\1', h).strip().lower()
    return re.sub(r'\s', '-', re.sub(r'[^\w\- ]', '', h))


def plan():
    """Every page in reading order: slug -> number, and (first slug of its source, heading) -> the page that holds it."""
    number, home, first, n = {}, {}, {}, 0
    for part in sources():
        for slug, _, body in pages_of(part)[1]:
            n += 1; number[slug] = n; first[slug] = SLUGS[part]
            for h in re.findall(r'^#{2,4} (.+)$', re.sub(r'```.*?```', '', body, flags=re.S), flags=re.M):
                home[(slug, anchor(h))] = slug
                home.setdefault((SLUGS[part], anchor(h)), slug)
    return number, home, first


def minutes(body):
    """The same steps, in the same order, as readingMinutes in scripts/build-content.mjs."""
    t = re.sub(r'```[\s\S]*?```', '', body)
    t = re.sub(r'<figure[\s\S]*?</figure>', '', t); t = re.sub(r'<svg[\s\S]*?</svg>', '', t)
    return len(re.sub(r'</?[a-zA-Z][\w-]*(?:\s[^<>]*)?/?>', ' ', t).split()) / 220


def build(part, strict=False):
    number, home, first = plan()
    front, pages = pages_of(part)
    path = HERE / f'results/figs_part{part}.json'
    figs = json.loads(path.read_text()) if path.exists() else {}
    whole = ''.join(f'\n@@PAGE{i}@@\n{b}' for i, (_, _, b) in enumerate(pages))
    problems = check(whole, part, 'attention')
    whole = re.sub(r'^<!--EQ: .*?-->\n', '', whole, flags=re.M)
    whole = re.sub(r'\{\{N:([\w-]+)\}\}', lambda m: str(number[m[1]]), whole)
    whole = add(whole, part, str(HERE))
    def fig(m):
        if m[1] not in figs: sys.exit(f'source {part}: figure {m[1]} is missing from {path.name}')
        return f'<figure class="fig">{figs[m[1]]}<figcaption>{m[2]}</figcaption></figure>'
    whole = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', fig, whole)
    bad = re.search(r'.{0,40}\{\{(?:FIG|SK|SCENE|N).{0,40}', whole)
    assert not bad, f'source {part}: unresolved placeholder near ' + bad[0]
    assert chr(0x2014) not in whole + front, f'source {part}: em dash found'
    for img in re.findall(r'\]\((/img/[^)\s]+)\)', whole):
        assert (ROOT / 'public' / img.lstrip('/')).is_file(), f'source {part}: missing image {img}'
    if strict and problems: sys.exit(f'source {part}: problems with the English, nothing written')
    done = []
    for (slug, head, _), body in zip(pages, re.split(r'\n@@PAGE\d+@@\n', whole)[1:]):
        def link(m):
            at, a = (m[1] or slug + '.md')[:-3], m[2]
            to = home.get((at, a)) or home.get((first.get(at, at), a))
            if not to and at in number: print(f'   no heading #{a} in {at} (linked from {slug})')
            to = to or at
            return f'](#{a})' if to == slug else f']({to}.md#{a})'
        body = re.sub(r'\]\((attention-[\w-]+\.md)?#([^)\s]+)\)', link, body)
        for at in re.findall(r'\]\((attention-[\w-]+)\.md', body):
            if at not in number: print(f'   no page {at} (linked from {slug})')
        body = with_map(slug, body)
        f = front
        for k, v in head.items(): f = re.sub(rf'^{k}: .*$', lambda _: f'{k}: {v}', f, flags=re.M)
        f = re.sub(r'^date: .*$', f'date: {NEW}' if head else rf'\g<0>\nupdated: {NEW}', f, flags=re.M)
        f = re.sub(r'^series_part: .*$', f'series_part: {number[slug]}', f, flags=re.M)
        m = minutes(body)
        if m < 0.5: f += 'draft: true\n'   # not written yet: never on the public site
        print(f'   {number[slug]:2} {slug}: {m:.1f} min, {body.count("<figure")} pictures, {len(re.findall(r"[$][$]", body)) // 2} formulas' + ('   TOO LONG' if m > LIMIT else ''))
        if strict and m > LIMIT: sys.exit('a page is too long, nothing more written')
        done.append((slug, f'---\n{f}---\n\n{body.strip()}\n'))
    for slug, text in done: (ROOT / 'content/writings' / f'{slug}.md').write_text(text)
    for slug, n in number.items():   # a new page moves the numbers of the pages after it
        out = ROOT / 'content/writings' / f'{slug}.md'
        if out.exists():
            t = out.read_text(); u = re.sub(r'^series_part: .*$', f'series_part: {n}', t, count=1, flags=re.M)
            if u != t: out.write_text(u)


if __name__ == '__main__':
    for p in [a for a in sys.argv[1:] if not a.startswith('-')] or sources(): build(p, '--strict' in sys.argv)

"""Turn code/history/partN.md into content/writings/<slug>.md.

    python assemble.py 3            # one part
    python assemble.py              # every part whose partN.md exists
    python assemble.py 3 --strict   # refuse to write if the ASD-STE100 check finds problems

Replaces {{FIG:key|caption}} with SVG from results/figs_partN.json, {{SK:key|caption}} with a hand-drawn sketch from
results/sketches_pN.json (written by sketches_pN.mjs) and {{SCENE:key|caption}} with the place of a 3D scene
(src/components/history/hN.tsx). Refuses em dashes, banned words,
unresolved placeholders and missing images, and prints the STE report (sentences over 25 words,
paragraphs over 6 sentences, unapproved words) for our own prose.
"""
import importlib.util, json, os, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SLUGS = {
    '1': 'from-neuron-to-opus',
    '2': 'history-the-quiet-years-and-deep-learning',
    '3': 'history-the-transformer',
    '4': 'classical-machine-learning',
    '5': 'reinforcement-learning-history',
    '6': 'how-models-are-trained-today',
    '7': 'inside-a-modern-language-model',
}
STAGE = Path(__import__('os').path.join(__import__('tempfile').gettempdir(), 'history_stage'))   # drafts go here; --publish writes to content/writings
BANNED = ['Alammar', 'Miro ', 'YouTube', 'Vizuara', 'plain English',   # Claude and ChatGPT are allowed: here they are history
          'simple words', 'simply put', "Let's dive"]

spec = importlib.util.spec_from_file_location('ste', ROOT / 'code/papers/vllm/assemble.py')
ste = importlib.util.module_from_spec(spec); spec.loader.exec_module(ste)
sys.path.insert(0, str(ROOT / 'code/inference'))
from series import add


ORDER = ['1', '2', '3', '4', '5', '6', '7']   # reading order of the sources
MARK = re.compile(r'^<!--PAGE\n(.*?)\n-->\n', re.S | re.M)


def pages_of(part):
    """One source file holds one or more pages. A new page starts at a marker:
        <!--PAGE
        slug: history-...
        title: "..."
        description: "..."
        -->
    The first page keeps the slug of SLUGS and the frontmatter of the file. Returns [(slug, head lines dict, body)]."""
    src = (HERE / f'part{part}.md').read_text()
    _, front, rest = src.split('---\n', 2)
    bits = MARK.split(rest)
    out = [(SLUGS[part], {}, bits[0])]
    for k in range(1, len(bits), 2):
        head = dict(l.split(': ', 1) for l in bits[k].strip().splitlines())
        assert {'slug', 'title', 'description'} <= set(head), f'part {part}: a PAGE marker needs slug, title and description'
        out.append((head.pop('slug').strip(), head, bits[k + 1]))
    return front, out


def anchor(h):
    h = re.sub(r'\s*\{§[^}]*\}\s*$', '', h).strip().lower()
    return re.sub(r'\s', '-', re.sub(r'[^\w\- ]', '', h))


def plan():
    """Every page of the series in reading order: slug -> number, and (first slug of its source, anchor) -> slug."""
    number, home, n = {}, {}, 0
    for part in ORDER:
        if not (HERE / f'part{part}.md').exists():
            continue
        for slug, _, body in pages_of(part)[1]:
            n += 1; number[slug] = n
            for h in re.findall(r'^#{2,4} (.+)$', re.sub(r'```.*?```', '', body, flags=re.S), flags=re.M):
                home.setdefault((SLUGS[part], anchor(h)), slug)
    return number, home


OUT = ROOT / 'content/writings' if '--publish' in sys.argv else STAGE


def build(part, strict=False):
    number, home = plan()
    front, pages = pages_of(part)
    figs_path = HERE / f'results/figs_part{part}.json'
    figs = json.loads(figs_path.read_text()) if figs_path.exists() else {}
    figs |= json.loads((HERE / f'results/figs_old{part}.json').read_text())   # the pictures of the first version
    def fig(m):
        if m[1] not in figs:
            sys.exit(f'part {part}: figure {m[1]} missing from {figs_path.name}')
        return f'<figure class="fig">{figs[m[1]]}<figcaption>{m[2]}</figcaption></figure>'
    whole = add(''.join(f'\n@@PAGE{i}@@\n{b}' for i, (_, _, b) in enumerate(pages)), part, str(HERE))
    whole = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', fig, whole)
    assert '{{' not in whole, f'part {part}: unresolved placeholder near ' + re.search(r'.{0,40}\{\{.{0,40}', whole)[0]
    assert chr(0x2014) not in whole + front, f'part {part}: em dash found'
    for w in BANNED:
        assert w not in whole, f'part {part}: banned phrase {w!r}'
    for img in re.findall(r'\]\((/img/[^)\s]+)\)', whole):
        assert (ROOT / 'public' / img.lstrip('/')).is_file(), f'part {part}: missing image {img}'
    prose = lambda t: re.sub(r'<details>.*?</details>', '', re.sub(r'<figure.*?</figure>', '', t, flags=re.S), flags=re.S)
    problems = ste.ste_report(prose(whole), part)
    if strict and problems:
        sys.exit(f'part {part}: STE problems, not written')
    bodies = re.split(r'\n@@PAGE\d+@@\n', whole)[1:]
    for (slug, head, _), body in zip(pages, bodies):
        def link(m):   # a link to a heading goes to the page that holds the heading now
            first, a = (m[1] or SLUGS[part] + '.md')[:-3], m[2]
            to = home.get((first, a), first)
            return f'](#{a})' if to == slug else f']({to}.md#{a})'
        body = re.sub(r'\]\(((?:%s)\.md)?#([\w-]+)\)' % '|'.join(number), link, body)
        f = front
        if slug.startswith('history-'):   # new in this section; the five older articles keep their date
            f = re.sub(r'^date: .*$', 'date: 2027-01-01', f, flags=re.M)
        for k, v in head.items():
            assert re.search(rf'^{k}: ', f, flags=re.M), f'part {part}: unknown frontmatter key {k}'
            f = re.sub(rf'^{k}: .*$', lambda _: f'{k}: {v}', f, flags=re.M)
        f = re.sub(r'^series_part: .*$', f'series_part: {number[slug]}', f, flags=re.M)
        (OUT / f'{slug}.md').write_text(f'---\n{f}---\n{body.lstrip(chr(10)) if body.startswith(chr(10) * 3) else body}')
        # the same steps, in the same order, as readingMinutes in scripts/build-content.mjs
        plain = re.sub(r'```[\s\S]*?```', '', body)
        plain = re.sub(r'<figure[\s\S]*?</figure>|<svg[\s\S]*?</svg>', '', plain)
        words = len(re.sub(r'</?[a-zA-Z][\w-]*(?:\s[^<>]*)?/?>', ' ', plain).split())
        note = '' if words <= 3300 else '   TOO LONG: over 15 minutes, split it'
        print(f'part {part}: wrote {slug}.md as Part {number[slug]}, {words} words, about {round(words / 220)} min, {body.count("<figure")} figures{note}')
    for slug, n in number.items():   # a new page moves the numbers of the pages after it
        out = OUT / f'{slug}.md'
        if out.exists():
            t = out.read_text(); u = re.sub(r'^series_part: .*$', f'series_part: {n}', t, count=1, flags=re.M)
            if u != t: out.write_text(u)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    for p in args or [p for p in ORDER if (HERE / f'part{p}.md').exists()]:
        build(p, strict='--strict' in sys.argv)

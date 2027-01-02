"""Turn code/papers/sam/partN.md into a site page: replace {{FIG:key|caption}} with the generated SVG figures
and write content/papers/sam/<slug>.md.  Usage: python assemble.py 1 [2 ...]   (no argument: every part that exists)
Also refuses em dashes, unreplaced placeholders, missing images and a few words that must never appear,
and runs an ASD-STE100 (Simplified Technical English) check on our own prose (see ste_report).
Add --strict to refuse to write a part that has STE problems."""
import glob, json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', '..')
OUT = os.environ.get('SAM_OUT') or os.path.join(ROOT, 'content', 'papers', 'sam')   # SAM_OUT: a folder for a test run
SLUGS = {
    's': 'sam-the-whole-paper-on-one-page',
    'b': 'background-the-road-to-sam',
    '1': 'part-1-the-big-idea',
    '2': 'part-2-the-task',
    '3': 'part-3-the-model',
    '4': 'part-4-data-engine-and-sa-1b',
    '5': 'part-5-zero-shot-experiments',
    '6': 'part-6-impact-and-summary',
}
SOURCES = {'s': 'summary.md'}   # every other source is part<key>.md
EM_DASH = chr(0x2014)   # never allowed in the site's text
BANNED = ['Alammar', 'ChatGPT', 'Miro ', 'lecture', 'YouTube', 'Vizuara', 'Claude']

# ASD-STE100 limits: 20 words for a procedural sentence, 25 for a descriptive one; 6 sentences in a paragraph.
MAX_WORDS, MAX_SENTENCES = 25, 6
# Common words that STE does not approve, and the approved word to use.
STE_WORDS = {
    'utilize': 'use', 'utilise': 'use', 'in order to': 'to', 'prior to': 'before', 'approximately': 'about',
    'numerous': 'many', 'commence': 'start', 'subsequently': 'then', 'facilitate': 'help',
    'sufficient': 'enough', 'obtain': 'get', 'demonstrate': 'show', 'additional': 'more',
    'whilst': 'while', 'hence': 'thus / so', 'ensure': 'make sure', 'in addition': 'also',
    'it is possible to': 'you can', 'a number of': 'some / many', 'due to': 'because of',
}


def source(part):
    return os.path.join(HERE, SOURCES.get(part, f'part{part}.md'))


def prose_blocks(md):
    """Return (line_no, paragraph) for our own prose: no code, maths, tables, HTML, headings or paper boxes.
    Each list item is its own paragraph."""
    out, buf, start = [], [], 0
    in_code = in_math = in_paper = False

    def flush():
        if buf:
            out.append((start, ' '.join(buf)))
        buf.clear()

    for i, l in enumerate(md.split('\n')):
        s = l.strip()
        if s == '## References':                              # citations are data, not prose
            break
        if s.startswith('```'):
            in_code = not in_code; flush(); continue
        if s == '$$':
            in_math = not in_math; flush(); continue
        if in_code or in_math:
            continue
        if s.startswith('> [!PAPER]'):
            in_paper = True                                    # the screenshot and the quotes are the paper's words...
        elif in_paper and not s.startswith('>'):
            in_paper = False
        elif in_paper and s.startswith('> **What it means:**'):
            in_paper = False                                   # ...but "What it means" is our own prose
            flush(); continue
        if not s or in_paper or s.startswith(('#', '|', '<', '{{', '---', '> [!')) or s in ('>',):
            flush(); continue
        text = re.sub(r'^>\s?', '', s)
        if re.match(r'^([-*]|\d+\.)\s+', text):
            flush()
            text = re.sub(r'^([-*]|\d+\.)\s+', '', text)
        if not buf:
            start = i + 1
        buf.append(text)
    flush()
    return out


def sentences(p):
    p = re.sub(r'\$\$.*?\$\$', 'X', p)                        # inline maths counts as one word
    p = re.sub(r'`[^`]*`', 'X', p)
    p = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', p)             # links: keep the text
    p = re.sub(r'"[^"]*"', 'Q', p)                             # a quotation of the paper counts as one word
    p = re.sub(r'\*\*([^*]+)\*\*', r'\1', p)
    p = re.sub(r'\b(e\.g|i\.e|et al|vs|Fig|Eq|Sec|approx)\.', r'\1', p)
    p = re.sub(r'(\d)\.(\d)', r'\1\2', p)
    return [s.strip() for s in re.split(r'(?<=[.!?;])\s+(?=[A-Z0-9(])', p) if s.strip()]


def ste_report(md, part):
    long_s, long_p, words = [], [], []
    for ln, p in prose_blocks(md):
        ss = sentences(p)
        if len(ss) > MAX_SENTENCES:
            long_p.append((ln, len(ss)))
        for s in ss:
            n = len(re.findall(r"[A-Za-z0-9][\w'’×-]*", s))
            if n > MAX_WORDS:
                long_s.append((ln, n, s[:120]))
        low = ' ' + re.sub(r'"[^"]*"', 'Q', p).lower() + ' '   # quotations of the paper keep the paper's words
        for w, use in STE_WORDS.items():
            if re.search(r'\b' + re.escape(w) + r'\b', low):
                words.append((ln, w, use))
    print(f'part {part}: STE check: {len(long_s)} sentences over {MAX_WORDS} words, '
          f'{len(long_p)} paragraphs over {MAX_SENTENCES} sentences, {len(words)} unapproved words')
    for ln, n, s in long_s:
        print(f'   line {ln}: {n} words: {s}')
    for ln, n in long_p:
        print(f'   line {ln}: paragraph of {n} sentences')
    for ln, w, use in words:
        print(f'   line {ln}: "{w}" -> {use}')
    return len(long_s) + len(long_p) + len(words)


MARK = re.compile(r'^<!--PAGE\n(.*?)\n-->\n', re.S | re.M)
HEAD = re.compile(r'^#{2,4} (.+)$', re.M)


def anchor(h):
    h = re.sub(r'\s*\{§[^}]*\}\s*$', '', h).strip().lower()
    return re.sub(r'\s', '-', re.sub(r'[^\w\- ]', '', h))


def pages_of(part, s):
    """One source holds one or more pages. A new page starts at a marker:
        <!--PAGE
        slug: sam-short-name
        title: "..."
        description: "..."
        covers: "§3, Figure 4"
        -->
    The first page keeps the old slug (a live address). Returns the frontmatter and [(slug, head, body)]."""
    _, front, rest = s.split('---\n', 2)
    bits = MARK.split(rest)
    out = [(SLUGS[part], {}, bits[0])]
    for k in range(1, len(bits), 2):
        head = dict(l.split(': ', 1) for l in bits[k].strip().splitlines())
        assert {'slug', 'title', 'description', 'covers'} <= set(head), f'part {part}: a PAGE marker needs slug, title, description and covers'
        slug = head.pop('slug').strip()
        assert slug.startswith('sam-'), f'part {part}: a new slug starts with sam-'
        out.append((slug, head, bits[k + 1]))
    return front, out


def homes():
    """(first slug of a source, anchor) -> the page that holds the heading now."""
    home = {}
    for part, first in SLUGS.items():
        src = source(part)
        if os.path.exists(src):
            for slug, _, body in pages_of(part, open(src).read())[1]:
                for h in HEAD.findall(re.sub(r'```.*?```', '', body, flags=re.S)):
                    home.setdefault((first, anchor(h)), slug)
    return home


def write_pages(part, s):
    """Write each page. Part 2 with three pages becomes Part 2.1, 2.2 and 2.3, so "Part 2" in the text stays true."""
    front, pages = pages_of(part, s)
    home, many = homes(), len(pages) > 1
    for k, (slug, head, body) in enumerate(pages, 1):
        def link(m):
            first, a = (m[1] or SLUGS[part] + '.md')[:-3], m[2]
            to = home.get((first, a), first if m[1] else slug)
            return f'](#{a})' if to == slug else f']({to}.md#{a})'
        body = re.sub(r'\]\(((?:part-|background-|sam-)[\w-]+\.md)?#([\w-]+)\)', link, body)
        f = front
        for key, v in head.items():
            if key == 'covers' and not re.search(r'^covers: ', f, flags=re.M):
                continue                                     # a Background page has no covers line
            assert re.search(rf'^{key}: ', f, flags=re.M), f'part {part}: unknown frontmatter key {key}'
            f = re.sub(rf'^{key}: .*$', lambda _: f'{key}: {v}', f, flags=re.M)
        if many and part == 'b':
            f = re.sub(r'^label: .*$', f'label: "Background {k}"\norder: {k}', f, flags=re.M)
        elif many:
            f = re.sub(r'^part: .*$', f'part: {part}.{k}', f, flags=re.M)
        open(os.path.join(OUT, slug + '.md'), 'w').write(f'---\n{f}---\n{body}')
        plain = re.sub(r'<figure[\s\S]*?</figure>|<svg[\s\S]*?</svg>', '', re.sub(r'```[\s\S]*?```', '', body))
        words = len(re.sub(r'</?[a-zA-Z][\w-]*(?:\s[^<>]*)?/?>', ' ', plain).split())   # as readingMinutes in scripts/build-content.mjs
        limit = 4000 if part == 's' else 3300
        note = '' if words <= limit else f'   TOO LONG: over {limit} words'
        print(f'part {part}: wrote {slug}.md, {words} words, about {round(words / 220)} min, {body.count("<figure")} figures{note}')


def build(part, strict=False):
    src = source(part)
    figs = os.path.join(HERE, 'results', f'figs_part{part}.json')
    F = json.load(open(figs)) if os.path.exists(figs) else {}
    more = os.path.join(HERE, 'results', f'sketches_{part}.json')   # the hand-drawn figures, one file for each source
    if os.path.exists(more):
        F.update(json.load(open(more)))
    if part == 's':                                              # the summary reuses pictures of every part
        for f in sorted(glob.glob(os.path.join(HERE, 'results', 'figs_*.json')) + glob.glob(os.path.join(HERE, 'results', 'sketches_*.json'))):
            F.update(json.load(open(f)))
    s = open(src).read()
    problems = ste_report(MARK.sub('\n', s), part)
    used = set()

    def rep(m):
        used.add(m.group(1))
        cls = 'fig sketch' if m.group(1).startswith(('sk', 'rk')) else 'fig'
        return f'<figure class="{cls}">{F[m.group(1)]}<figcaption>{m.group(2)}</figcaption></figure>'
    s = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', rep, s)
    s = re.sub(r'\{\{SCENE:(\w+)\|([^}]*)\}\}', lambda m: f'<figure class="scene3d"><div class="scene3d-box" data-scene="{m[1]}"></div><figcaption>{m[2]}</figcaption></figure>', s)
    assert '{{' not in s, 'unreplaced figure placeholder'
    assert EM_DASH not in s, 'em dash found'
    bad = re.findall(r'<summary>[^\n]*\$\$[^\n]*', s)
    assert not bad, f'maths inside <summary> is not rendered: {bad[0]}'
    for w in BANNED:
        assert w not in s, f'banned word: {w!r}'
    unused = sorted(set(F) - used)
    if unused and part != 's':
        print(f'part {part}: WARNING unused figures: {", ".join(unused)}')
    for img in re.findall(r'\]\((/img/[^)]+)\)|src="(/img/[^"]+)"', s):
        p = next(x for x in img if x)
        assert os.path.exists(os.path.join(ROOT, 'public', p.lstrip('/'))), f'missing image {p}'
    if strict and problems:
        raise SystemExit(f'part {part}: fix the STE problems first')
    os.makedirs(OUT, exist_ok=True)
    write_pages(part, s)


if __name__ == '__main__':
    args = [a for a in sys.argv[1:] if not a.startswith('-')]
    parts = args or [p for p in SLUGS if os.path.exists(source(p))]
    for p in parts:
        build(p, strict='--strict' in sys.argv)

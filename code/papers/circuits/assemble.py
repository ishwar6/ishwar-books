"""Turn code/papers/circuits/partN.md into site pages: replace {{FIG:key|caption}} with the generated SVG figures and the
hand-drawn sketches, {{SCENE:key|caption}} with a 3D scene, and write content/papers/transformer-circuits/<slug>.md.
Usage: python assemble.py 1 [2 ... s] [--strict] [--out folder]   (no number: every part that exists; s = the one-page summary)
One source holds the short pages of one part (see pages_of). Refuses em dashes, unreplaced placeholders, missing images and a
few words that must never appear. Sentences: at most 25 words, at most 6 in a paragraph. --strict refuses to write a page that
breaks this, or that needs another page to be understood."""
import json, os, re, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.join(HERE, '..', '..', '..')
OUT = sys.argv[sys.argv.index('--out') + 1] if '--out' in sys.argv else os.path.join(ROOT, 'content', 'papers', 'transformer-circuits')
SLUGS = {
    's': 'circuits-the-whole-paper-on-one-page',
    '1': 'part-1-the-residual-stream',
    '2': 'part-2-one-attention-head',
    '3': 'part-3-paths-through-the-model',
    '4': 'part-4-one-layer-models',
    '5': 'part-5-two-layer-models',
    '6': 'part-6-induction-heads',
    '7': 'part-7-after-the-paper',
}
EM_DASH = chr(0x2014)   # never allowed in the site's text
BANNED = ['Alammar', 'ChatGPT', 'Miro ', 'lecture', 'YouTube', 'Vizuara', 'Claude', 'Influur', 'Pulse', 'laptop']


def source(part):
    return os.path.join(HERE, 'summary.md' if part == 's' else f'part{part}.md')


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
            long_p.append((ln, len(ss), p[:60]))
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
    for ln, n, p in long_p:
        print(f'   line {ln}: paragraph of {n} sentences: {p}')
    for ln, w, use in words:
        print(f'   line {ln}: "{w}" -> {use}')
    return len(long_s) + len(long_p) + len(words)


NEEDS = ('> [!TAKEAWAYS]', 'Try it yourself', 'Next:')


def alone_report(s, part):
    """Each page must work without the others: a pointer to another page is a link with the name of its subject."""
    bad = []
    for slug, _, body in pages_of(part, s)[1]:
        text = re.sub(r'\[[^\]]*\]\([^)]*\)', 'LINK', re.sub(r'```.*?```', '', body, flags=re.S))
        for m in re.finditer(r'\b(Parts? \d[^.]{0,20}|this part\b.{0,20}|earlier parts?\b.{0,20}|(next|previous|last) section\b.{0,20})', text):
            bad.append(f'{slug}: "{m[0]}"')
        bad += [f'{slug}: no "{n}"' for n in NEEDS if n not in body]
        if body.count('<details') < 2:
            bad.append(f'{slug}: fewer than 2 questions')
    for b in bad:
        print('   alone: ' + b)
    return len(bad)


MARK = re.compile(r'^<!--PAGE\n(.*?)\n-->\n', re.S | re.M)
HEAD = re.compile(r'^#{2,4} (.+)$', re.M)


def anchor(h):
    h = re.sub(r'\s*\{§[^}]*\}\s*$', '', h).strip().lower()
    return re.sub(r'\s', '-', re.sub(r'[^\w\- ]', '', h))


def pages_of(part, s):
    """One source holds one or more pages. A new page starts at a marker:
        <!--PAGE
        slug: circuits-short-name
        title: "..."
        description: "..."
        covers: "Virtual Weights"
        -->
    The first page keeps the old slug (a live address). Returns the frontmatter and [(slug, head, body)]."""
    _, front, rest = s.split('---\n', 2)
    bits = MARK.split(rest)
    out = [(SLUGS[part], {}, bits[0])]
    for k in range(1, len(bits), 2):
        head = dict(l.split(': ', 1) for l in bits[k].strip().splitlines())
        assert {'slug', 'title', 'description', 'covers'} <= set(head), f'part {part}: a PAGE marker needs slug, title, description and covers'
        slug = head.pop('slug').strip()
        assert slug.startswith('circuits-'), f'part {part}: a new slug starts with circuits-'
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
    """Write each page. Part 2 with four pages becomes Part 2.1 to 2.4, so "Part 2" in the text stays true."""
    front, pages = pages_of(part, s)
    home, many = homes(), len(pages) > 1
    for k, (slug, head, body) in enumerate(pages, 1):
        def link(m):
            first, a = (m[1] or SLUGS[part] + '.md')[:-3], m[2]
            to = home.get((first, a), first if m[1] else slug)
            return f'](#{a})' if to == slug else f']({to}.md#{a})'
        body = re.sub(r'\]\(((?:part-|circuits-)[\w-]+\.md)?#([\w-]+)\)', link, body)
        f = front
        for key, v in head.items():
            assert re.search(rf'^{key}: ', f, flags=re.M), f'part {part}: unknown frontmatter key {key}'
            f = re.sub(rf'^{key}: .*$', lambda _: f'{key}: {v}', f, flags=re.M)
        if many:
            f = re.sub(r'^part: .*$', f'part: {part}.{k}', f, flags=re.M)
        open(os.path.join(OUT, slug + '.md'), 'w').write(f'---\n{f}---\n{body}')
        plain = re.sub(r'<figure[\s\S]*?</figure>|<svg[\s\S]*?</svg>', '', re.sub(r'```[\s\S]*?```', '', body))
        words = len(re.sub(r'</?[a-zA-Z][\w-]*(?:\s[^<>]*)?/?>', ' ', plain).split())   # as readingMinutes in scripts/build-content.mjs
        limit = 4000 if part == 's' else 3300
        note = '' if words <= limit else '   TOO LONG: over 15 minutes, split it'
        print(f'part {part}: wrote {slug}.md, {words} words, about {round(words / 220)} min, {body.count("<figure")} figures{note}')


def build(part, strict=False):
    src = source(part)
    figs = os.path.join(HERE, 'results', f'figs_part{part}.json')
    F = json.load(open(figs)) if os.path.exists(figs) else {}
    sk = os.path.join(HERE, 'results', f'sketches_{part}.json')   # the hand-drawn pictures, from sketches_N.mjs
    if os.path.exists(sk):
        F.update(json.load(open(sk)))
    if part == 's':                                              # the summary may reuse the pictures of every part
        for p in SLUGS:
            for kind in ('figs_part', 'sketches_'):
                f = os.path.join(HERE, 'results', f'{kind}{p}.json')
                if os.path.exists(f): F = {**json.load(open(f)), **F}
    s = open(src).read()
    problems = ste_report(MARK.sub('\n', s), part) + alone_report(s, part)
    used = set()
    def rep(m):
        used.add(m.group(1))
        cls = 'fig sketch' if m.group(1).startswith('rk') else 'fig'
        return f'<figure class="{cls}">{F[m.group(1)]}<figcaption>{m.group(2)}</figcaption></figure>'
    s = re.sub(r'\{\{FIG:(\w+)\|([^}]*)\}\}', rep, s)
    s = re.sub(r'\{\{SCENE:(\w+)\|([^}]*)\}\}', lambda m: f'<figure class="scene3d"><div class="scene3d-box" data-scene="{m[1]}"></div><figcaption>{m[2]}</figcaption></figure>', s)
    assert '{{' not in s, 'unreplaced figure placeholder'
    assert EM_DASH not in s, 'em dash found'
    for w in BANNED:
        assert w not in s, f'banned word: {w!r}'
    unused = sorted(set(F) - used)
    if unused and part != 's':
        print(f'part {part}: WARNING unused figures: {", ".join(unused)}')
    for img in re.findall(r'\]\((/img/[^)]+)\)|src="(/img/[^"]+)"', s):
        p = next(x for x in img if x)
        assert os.path.exists(os.path.join(ROOT, 'public', p.lstrip('/'))), f'missing image {p}'
    if strict and problems:
        raise SystemExit(f'part {part}: fix the sentences first')
    os.makedirs(OUT, exist_ok=True)
    write_pages(part, s)


if __name__ == '__main__':
    parts = [x for x in sys.argv[1:] if x in SLUGS] or [p for p in SLUGS if os.path.exists(source(p))]
    for p in parts:
        build(p, strict='--strict' in sys.argv)

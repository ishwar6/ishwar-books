"""Cut the Inference articles into short pages.  Usage: python split.py [1 2 ...] [--publish]

code/inference/part<n>.md is the source of one old article, pictures included. A new page starts at a marker on its own lines:
    <!--PAGE
    slug: inference-short-name
    title: "..."
    description: "..."
    -->
The first page keeps the old slug, so old addresses still work. A link to a heading is sent to the page that holds the
heading now: in a source, write llm-inference-<n>-<name>.md#heading or #heading, and the tool finds the page.
Without --publish the pages go to a draft folder. With it they go to content/writings, and links from the rest of the site
are corrected too."""
import json, pathlib, re, sys, tempfile
HERE = pathlib.Path(__file__).resolve().parent; ROOT = HERE.parent.parent
PUBLISH = '--publish' in sys.argv
OUT = ROOT / 'content/writings' if PUBLISH else pathlib.Path(tempfile.gettempdir()) / 'inference-draft'
FIRST = {1: 'llm-inference-1-prefill-and-decode', 2: 'llm-inference-2-kv-cache', 3: 'llm-inference-3-vllm', 4: 'llm-inference-4-speculative-decoding',
         5: 'llm-inference-5-sglang-vs-vllm', 6: 'llm-inference-6-serving-in-production', 7: 'llm-inference-7-beyond-one-gpu', 8: 'llm-inference-8-vllm-on-colab'}
MAX = 3300   # words: 15 minutes at 220 words a minute


def pages_of(n):
    front, body = re.match(r'---\n(.*?)\n---\n(.*)', (HERE / f'part{n}.md').read_text(), re.S).groups()
    bits = re.split(r'^<!--PAGE\n(.*?)\n-->\n', body, flags=re.S | re.M)
    out = [(FIRST[n], {}, bits[0])]
    for k in range(1, len(bits), 2):
        head = dict(l.split(': ', 1) for l in bits[k].split('\n') if l.strip())
        assert set(head) == {'slug', 'title', 'description'}, f'part {n}: a PAGE marker needs exactly slug, title, description: {head}'
        assert head['slug'].startswith('inference-'), f'part {n}: a new slug starts with inference-'
        out.append((head.pop('slug').strip(), head, bits[k + 1]))
    return front, out


def anchor(h):
    h = re.sub(r'\s*\{§[^}]*\}\s*$', '', re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', h)).strip().lower()
    return re.sub(r'\s', '-', re.sub(r'[^\w\- ]', '', h))


def plan():
    number, home, k = {}, {}, 0
    for n in FIRST:
        for slug, _, body in pages_of(n)[1]:
            assert slug not in number, f'slug used twice: {slug}'
            k += 1; number[slug] = k
            for h in re.findall(r'^#{2,4} (.+)$', re.sub(r'```.*?```', '', body, flags=re.S), flags=re.M):
                home.setdefault((FIRST[n], anchor(h)), slug)
    return number, home


def words(body):   # the same steps as readingMinutes in scripts/build-content.mjs
    t = re.sub(r'<figure[\s\S]*?</figure>|<svg[\s\S]*?</svg>', '', re.sub(r'```[\s\S]*?```', '', body))
    return len(re.sub(r'</?[a-zA-Z][\w-]*(?:\s[^<>]*)?/?>', ' ', t).split())


def build(n, number, home):
    front, pages = pages_of(n); bad = 0
    for slug, head, body in pages:
        def link(m):
            first, a = m[1] or FIRST[n], m[2]; to = home.get((first, a))
            if not to: print(f'   part {n}: DEAD LINK {first}#{a} on {slug}'); to = first
            return f'](#{a})' if to == slug else f']({to}.md#{a})'
        body = re.sub(r'\]\((?:(llm-inference-\d-[\w-]+)\.md)?#([\w-]+)\)', link, body)
        f = front
        for k, v in head.items(): f = re.sub(rf'^{k}: .*$', lambda _: f'{k}: {v}', f, flags=re.M)
        assert re.search(r'^series_part: ', f, flags=re.M), 'no series_part'
        f = re.sub(r'^series_part: .*$', f'series_part: {number[slug]}', f, flags=re.M)
        (OUT / f'{slug}.md').write_text(f'---\n{f}\n---\n{body}')
        w = words(body); bad += w > MAX
        print(f'part {n}: page {number[slug]:2} {slug}: {w} words, {w / 220:.0f} min, {body.count("<figure")} figures' + ('   TOO LONG' if w > MAX else ''))
        assert chr(0x2014) not in body, 'em dash'
    return bad


def outside(home):
    """Links from the rest of the site to a heading that moved."""
    def rep(m):
        to = home.get((m[1], m[3])); return f'{to}{m[2] or ""}#{m[3]}' if to else m[0]
    files = [p for d in ('content', 'src/data', 'src/components', 'src/pages', 'code/deepseek', 'code/attention', 'code/history') for p in (ROOT / d).rglob('*') if p.suffix in ('.md', '.json', '.tsx') and 'results' not in p.parts]
    for p in files:
        s = p.read_text(); t = re.sub(r'(llm-inference-\d-[\w-]+?)(\.md|/)?#([\w-]+)', rep, s)
        if s != t: p.write_text(t); print('links corrected in', p.relative_to(ROOT))


if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True); number, home = plan()
    todo = [int(a) for a in sys.argv[1:] if a.isdigit()] or list(FIRST)
    bad = sum(build(n, number, home) for n in todo)
    if PUBLISH: outside(home)
    print(f'{len(number)} pages in the series, {bad} too long in this run')

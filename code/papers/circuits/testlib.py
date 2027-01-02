"""Shared by the page tests of this series.
  page(slug)   reads the page out of its part source and gives says(*words): every word must be on the page;
  printed(...) checks every line of every text block against the saved output of the scripts, and then every number in the
               prose: it must stand inside something that says() has checked, or in the saved output of the same part.
An optional folder argument points the tests to another copy of the sources."""
import json, math, os, re, sys
H = os.path.dirname(os.path.abspath(__file__))
SRC = sys.argv[1] if len(sys.argv) > 1 else H
FAIL = []


def J(name): return json.load(open(os.path.join(H, 'results', f'{name}.json')))


def log(part):
    return ''.join(open(os.path.join(H, 'results', f'part{part}{x}_stdout.txt')).read() for x in ('', '_toy', '_extra') if os.path.exists(os.path.join(H, 'results', f'part{part}{x}_stdout.txt')))


def pages(part):
    """the text of every page of a part, by slug"""
    s = open(os.path.join(SRC, f'{"summary" if part == "s" else f"part{part}"}.md')).read()
    first = json.load(open(os.path.join(H, 'results', 'slugs.json')))[str(part)]
    out, slug = {}, first
    for bit in re.split(r'(<!--PAGE.*?-->)', s, flags=re.S):
        if bit.startswith('<!--PAGE'): slug = re.search(r'slug: (\S+)', bit)[1]; out[slug] = bit
        else: out[slug] = out.get(slug, '') + bit
    return out


def squash(s): return re.sub(r'\s+', ' ', s).strip()


NUM = re.compile(r'(?<![\w.,/-])[−+-]?(?:\d{1,3}(?:(?:,|\{,\})\d{3})+|\d+)(?:\.\d+)?(?![\w/]|\.\d)')


SIZES = {'12', '16', '24', '64'}      # heads in the paper's layers, heads and their width in our models


class Page:
    def __init__(self, part, slug): self.part, self.slug, self.s, self.seen = part, slug, pages(part)[slug], []

    def __call__(self, *words):
        for w in words:
            i = self.s.find(w)
            if i < 0: FAIL.append(f'{self.slug} does not say: {w}')
            while i >= 0: self.seen.append((i, i + len(w))); i = self.s.find(w, i + 1)

    def printed(self, *parts, free=()):
        """free: numbers that are only names or round words (the test says why)"""
        L = ''.join(log(p) for p in (parts or (self.part,))); flat = squash(L)
        for m in re.finditer(r'```text\n(.*?)```', self.s, re.S):
            for line in m[1].split('\n'):
                for bit in re.split(r'\s*(?:\.\.\.|…)\s*', line):
                    if squash(bit) and squash(bit) not in flat: FAIL.append(f'{self.slug}: not in the saved output: {squash(bit)[:150]}')
        # blank what is not prose, and keep the positions
        blank = lambda m: re.sub(r'[^\n]', ' ', m[0])
        t = self.s
        for pat in (r'```.*?```', r'<!--.*?-->', r'^---\n.*?\n---', r'\{\{(?:FIG|SCENE|TERM):[\w-]+', r'\]\([^)]*\)', r'<img[^>]*>', r'https?://\S+', r'^> \*\*What it says:\*\*.*$', r'^> \[?!\[.*$', r'(?:head|heads|Head|neuron|Neuron|layer|Layer|place|dimension|dimensions|token|tokens|section)s? \d+(?:\.\d)?\b', r'\b[01]\.[0-7]\b(?= (?:is|to|and|writes|reads|puts|looks|does|has)\b)', r'`[^`]*`', r'_\{?[\d,]+\}?'):
            t = re.sub(pat, blank, t, flags=re.S | re.M if pat.startswith(('```', '<!--', '^---')) else re.M)
        have = set(NUM.findall(L.replace('−', '-'))); have |= {x.lstrip('+-') for x in have}
        miss = []
        for m in NUM.finditer(t):
            v = m[0].replace('−', '-').replace('{,}', ',')
            bare = v.lstrip('+-')
            if any(a <= m.start() and m.end() <= b for a, b in self.seen) or bare in free: continue
            if '.' not in bare and len(bare.replace(',', '')) < 2: continue
            if '.' not in bare and len(bare) == 2 and bare in SIZES: continue
            if '.' in bare or len(bare) > 2:
                pass
            else:
                miss.append(f'{v} [{squash(t[max(0, m.start() - 40):m.end() + 25])}]'); continue
            if (v if v[0] == '-' and '.' in v else bare) in have or v in have: continue
            miss.append(f'{v} [{squash(t[max(0, m.start() - 40):m.end() + 25])}]')
        if miss: FAIL.append(f'{self.slug}: {len(miss)} numbers without a check:\n     ' + '\n     '.join(miss))


def close(what, a, b, tol):
    if abs(a - b) > tol: FAIL.append(f'{what}: {a} is not {b}')


def finish(part):
    print('\n'.join(FAIL) if FAIL else f'part {part}: every number checked'); sys.exit(1 if FAIL else 0)


# small arithmetic, so that the worked examples need no library
def mm(a, b): return [[sum(x * y for x, y in zip(r, c)) for c in zip(*b)] for r in a]
def dot(a, b): return sum(x * y for x, y in zip(a, b))
def softmax(v):
    e = [math.exp(x) for x in v]; return [x / sum(e) for x in e]
def T(a): return [list(c) for c in zip(*a)]
def col(v): return [[x] for x in v]
def g(x): return f'{round(x, 6):g}'
def vec(v): return '(' + ','.join(g(x) for x in v) + ')'
def mat(a): return r'\begin{bmatrix}' + r'\\'.join('&'.join(g(x) for x in r) for r in a) + r'\end{bmatrix}'
def eig2(m):
    t, d = m[0][0] + m[1][1], m[0][0] * m[1][1] - m[0][1] * m[1][0]; r = t * t / 4 - d
    return (t / 2 + math.sqrt(r), t / 2 - math.sqrt(r)) if r >= 0 else (complex(t / 2, math.sqrt(-r)), complex(t / 2, -math.sqrt(-r)))
def score(e): return (sum(e) / sum(abs(x) for x in e)).real

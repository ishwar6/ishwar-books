"""Shared by the page tests. Six checks:
  says(...)      the page prints this text (the caller has just recomputed it)
  logs()         each line of an output block on the page is in the saved output of the scripts (results/*_stdout.txt)
  sums()         each plain calculation in the maths (a x b = c, a chain of fractions, ...) is right, to the digits that it prints
  pages()        the words that a "From the paper" box quotes are on the page that the box names
  facts()        numbers that come back on many pages (23 datasets, 1.1 billion masks, ...) are the same everywhere
  numbers(...)   each number of two digits or more in the text is in the paper, in a saved result, or in the given list
The paper (and the later papers that Part 6 quotes) come from arXiv through paper_shots.pdf."""
import glob, json, os, re
from paper_shots import pdf, SAM
H = os.path.dirname(os.path.abspath(__file__))
OUT = {f: open(f).read() for f in glob.glob(os.path.join(H, 'results', '*_stdout.txt'))}
# what the series says again and again: (pattern, allowed values)
FACTS = [(r'(?:all|on|of|the|new|other|meets|from|paper\'s) (\d+) (?:new |zero-shot |other |different )?datasets', {'23', '7'}), (r'(\d+) of (?:the )?23\b', {'16', '23'}),
         (r'ahead on (?:all )?(\d+)', {'16', '23'}), (r'(\d+) × \d+ cells', {'256', '64', '7'}), (r'\d+ × (\d+) cells', {'256', '64', '7'}), (r'(\d+) rounds', {'11', '2', '8'}),
         (r'([\d.]+) billion masks', {'1.1', '1'}), (r'on (\d+) million (?:photos|pictures|images)', {'11', '1'}), (r'(\d+) numbers of the card', {'32'}),
         (r"(\d+) objects, one|our (?:test with )?(\d+) objects", {'40'})]
load = lambda name: json.load(open(os.path.join(H, 'results', f'{name}.json')))
plain = lambda s: re.sub(r'(?<=\d)(\{,\}|\\,|,)(?=\d{3}(?!\d))', '', s)
key = lambda x: format(float(x), '.10g')
nums = lambda s: [key(x) for x in re.findall(r'\d*\.\d+|\d+', plain(s))]


def value(x):
    """The value of a plain calculation in LaTeX, or None if it holds a letter or a sign that we do not know."""
    x = plain(x).replace('\\%', '').replace('\\big', '').replace('\\left', '').replace('\\right', '').replace('−', '-')
    x = re.sub(r'\\text\{ ?[^}]*\}', '', x)
    for _ in range(3): x = re.sub(r'\\d?frac\{([^{}]*)\}\{([^{}]*)\}', r'((\1)/(\2))', x); x = re.sub(r'\\sqrt\{([^{}]*)\}', r'((\1)**.5)', x)
    x = re.sub(r'\^\{?(-?[\d.]+)\}?', r'**(\1)', x.replace('\\times', '*').replace('\\cdot', '*').replace('2\\pi', '2*3.14159265').replace('\\pi', '3.14159265').replace('e**', '2.718281828**'))
    x = re.sub(r'(\d)\s*\(', r'\1*(', x)
    if not re.search(r'\d', x) or not re.fullmatch(r'[\d\s.+\-*/()]+', x): return None
    try: v = eval(x.strip()); return v if isinstance(v, (int, float)) else None
    except Exception: return None


def prose(s):
    """The page without pictures, scenes, links' addresses, code and output blocks."""
    s = re.sub(r'<!--PAGE.*?-->', lambda m: ' '.join(re.findall(r'description: (.*)', m.group(0))), s, flags=re.S)
    s = re.sub(r'```.*?```', ' ', s, flags=re.S)
    s = re.sub(r'<img[^>]*>|data-scene="[^"]*"|\{\{FIG:\w+|\{§[^}]*\}|`[^`]*`|\]\([^)]*\)|!\[', ' ', s)
    return re.sub(r'https?://\S+', ' ', s)


class Page:
    def __init__(self, part, papers=()):
        self.part, self.s = part, open(os.path.join(H, f'{part}.md')).read()
        self.know = set()
        for a in (SAM, *papers):
            self.know |= set(nums(' '.join(p.get_text() for p in pdf(a))))
        for t in OUT.values(): self.know |= set(nums(t))

    def says(self, *words):
        for w in words: assert w in self.s, f'{self.part} does not say: {w}'

    def logs(self):
        have = {re.sub(r'\s+', ' ', l).strip() for t in OUT.values() for l in t.splitlines()}; miss = []
        for b in re.findall(r'```text\n(.*?)```', self.s, re.S):
            miss += [l for l in b.splitlines() if l.strip() and l.strip() != '...' and re.sub(r'\s+', ' ', l).strip() not in have]
        return miss

    def sums(self):
        bad = []
        for m in re.findall(r'\$\$(.+?)\$\$', self.s, re.S) + re.findall(r'^\| .*$', self.s, re.M):
            if re.search(r'&(?!=)', m): continue      # a matrix
            for eq in re.split(r'\\qquad|\\\\|\||,\s(?!\d{3}\b)|;', m):
                side = [value(x) for x in re.split(r'=|\\approx|&', eq)]
                raw = re.split(r'=|\\approx|&', eq)
                for (a, x), (b, y) in zip(zip(side, raw), list(zip(side, raw))[1:]):
                    if a is None or b is None: continue
                    d = re.findall(r'\.(\d+)', y); tol = .6 * 10 ** -max(map(len, d), default=0) if '\\times' not in y and '/' not in y else .01 * abs(b) + .01
                    if 'approx' in eq or 'text' in eq: tol = max(tol, .012 * abs(b))
                    unit = [1, 100] if '%' in eq else [1, 1e-3, 1e-6, 1e-9] if 'million' in eq or '10^9' in eq else [1]
                    if not any(abs(a * u - b) <= max(tol, .012 * abs(b) if u != 1 else 0) + 1e-9 for u in unit): bad.append(('sum', eq.strip()[:120]))
        return bad

    def pages(self):
        bad, squash = [], lambda s: re.sub(r'[^a-z0-9]', '', s.lower().replace('ﬁ', 'fi').replace('ﬂ', 'fl').replace('ﬀ', 'ff').replace('ﬃ', 'ffi'))
        text = [squash(q.get_text()) for q in pdf(SAM)]
        for b in re.findall(r'^> \[!PAPER\] ·.*?(?=^[^>]|\Z)', self.s, re.S | re.M):
            head = b.split('\n')[0]; named = [int(x) for x in re.findall(r'\d+', head.split('page')[-1])] if 'page' in head else []
            q = [squash(x) for x in re.findall(r'"([^"]{25,})"', b.split('**What it means')[0])]
            q = [x for x in q if sum(x in y for y in text)]
            if named and q and not any(x in text[n - 1] for x in q for n in named if n <= len(text)): bad.append(('page', head))
        return bad

    def facts(self):
        return [('fact', m.group(0)) for r, ok in FACTS for m in re.finditer(r, self.s) if next(filter(None, m.groups())) not in ok]

    def numbers(self, *extra):
        ok = self.know | {key(x) for x in extra}
        return [(x, l.strip()[:110]) for l in prose(self.s).splitlines() for x in nums(l) if len(x.replace('.', '')) > 1 and x not in ok]

    def done(self, *extra, lines=()):
        bad = self.facts() + self.sums() + self.pages() + [l for l in self.logs() if l.strip() not in [x.strip() for x in lines]] + self.numbers(*extra)
        assert not bad, f'{self.part}: not in the paper, the results or this test:\n' + '\n'.join(map(str, bad))
        print(f'{self.part}: all equations and numbers hold')

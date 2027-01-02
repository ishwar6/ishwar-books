"""Shared by the page tests. Four checks that run on every part, and `says` for the worked numbers of one part.
quotes:  each quotation in a box of the Transformer paper is in the paper's text (needs the PDF; paper_shots.py gets it)
runs:    each line of a printed output block is in a saved output in results/
sums:    each equation made only of numbers holds, within the rounding of its last digit
numbers: each number of the text is in the paper, in a saved output, or in the list of values that the test computed"""
import functools, glob, json, math, os, re, unicodedata
H = os.path.dirname(os.path.abspath(__file__))
DIR = os.environ.get('TR_PAGES', H)                                      # another folder, to test changed copies
flat = lambda s: re.sub(r'\s+', ' ', s).strip()
strip = lambda s: s.replace('{,}', '').replace(r'\,', '')
NUM = re.compile(r'\d[\d,]*(?:\.\d+)?')
nums = lambda s: {x.replace(',', '') for x in NUM.findall(strip(s))}


@functools.cache
def saved(): return '\n'.join(open(f).read() for f in sorted(glob.glob(os.path.join(H, 'results', '*.txt')))) + open(os.path.join(H, 'scratch', 'toy_log.json')).read()


def small():
    """The tiny numbers of the saved outputs (1.91e-06), written out with one to three digits (0.000002, 0.0000019, 0.00000191)."""
    out = set()
    for m, e in re.findall(r'(\d\.\d+)e-(\d+)', saved()):
        for d in range(3): out.add(f'{float(f"{m}e-{e}"):.{int(e) + d}f}')
    return out


@functools.cache
def paper():
    """The text of arXiv 1706.03762 (v7)."""
    from paper_shots import SAM as PAPER, pdf
    return '\n'.join(p.get_text() for p in pdf(PAPER))


def letters(s):
    s = re.sub(r'-\s*\n\s*', '', unicodedata.normalize('NFKC', s))
    return re.sub(r'[^a-z0-9]', '', re.sub(r'\[\d+(, \d+)*\]', '', s).lower())


def value(t):
    """The value of a piece of LaTeX that has only numbers in it, or None."""
    t = strip(t).replace(r'\left', '').replace(r'\right', '').replace(r'\lfloor', r'\lceil').replace('−', '-')
    t = re.sub(r'\\underbrace\{(.*?)\}_\{\\text\{.*?\}\}', r'\1', t)
    for _ in range(4): t = re.sub(r'\\frac\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}', r'((\1)/(\2))', t)
    t = re.sub(r'\\sqrt\{([^{}]*)\}', r'math.sqrt(\1)', t)
    t = re.sub(r'\\(tanh|sin|cos|log_2)\b', lambda m: 'math.' + m[1].replace('_', ''), t); t = re.sub(r'\\(ln|log)\b', 'math.log', t)
    t = re.sub(r'(math\.\w+)\s+([\d.]+)', r'\1(\2)', t)
    t = t.replace(r'\times', '*').replace(r'\cdot', '*').replace(r'\lceil', 'math.ceil(').replace(r'\rceil', ')')
    t = re.sub(r'(?<![a-z])e\^', f'{math.e}^', t).replace('^', '**').replace('{', '(').replace('}', ')')
    t = re.sub(r'(?<=[\d)])\s*(?=math)', '*', t).strip().rstrip('.,;')
    if not t or re.search(r'[a-zA-Z\\&]', re.sub(r'math\.(sqrt|tanh|sin|cos|log2|log|ceil)', '', t)): return None
    try: v = eval(t, {'math': math})
    except Exception: return None
    return v if isinstance(v, (int, float)) else None


class Page:
    def __init__(self, part):
        self.part = part; self.s = open(os.path.join(DIR, f'part{part}.md')).read(); self.bad = []; self.n = 0
        self.text = re.sub(r'<svg.*?</svg>|<!--PAGE.*?-->|\A---.*?\n---|\]\([^)\s]*\)|src="[^"]*"|\balt="[^"]*"', '', self.s, flags=re.S)

    def ok(self, good, what):
        self.n += 1
        if not good: self.bad.append(what)

    def says(self, *words):
        for w in words: self.ok(w in self.s, f'does not say: {w}')

    def near(self, a, b, tol): self.ok(abs(a - b) <= tol, f'{a} is not {b}')

    def quotes(self):
        mine = False; P = letters(re.sub(r'\n\d+\s*(?=\n)', '', paper()))     # page numbers out
        for l in self.s.split('\n'):
            if l.startswith('> [!PAPER]'): mine = l.startswith('> [!PAPER] ·')
            if not (mine and l.startswith('> **What it says')): continue
            for q in re.findall(r'"([^"]{12,})"', l):
                for t in re.sub(r'\$\$.*?\$\$|\.\.\.', '@', re.sub(r'\*\*', '', q)).split('@'):
                    if len(letters(t)) > 10 and t != 'a weighted sum of the values':   # a page with Figure 2 lies between 'sum' and 'of'
                        self.ok(letters(t) in P, f'not in the paper: {t[:90]}')

    def runs(self):
        O = flat(saved())
        for b in re.findall(r'```text\n(.*?)```', self.s, re.S):
            for l in map(flat, b.split('\n')):
                if len(l) > 3: self.ok(l in O or l.strip('. ') in O, f'not in a saved output: {l[:90]}')

    def sums(self):
        for m in re.findall(r'\$\$(.*?)\$\$', self.s, re.S):
            for part in re.split(r'\\qquad|\\\\|\\quad|,\s', strip(m)):
                side = [(t, value(t)) for t in re.split(r'=|\\approx', part)]
                for (ta, a), (tb, b) in zip(side, side[1:]):
                    if a is None or b is None: continue
                    d = re.search(r'\.(\d+)', tb); ulp = 10 ** -len(d[1]) if d else 0
                    self.ok(abs(a - b) <= max(.6 * ulp, .004 * abs(a)) + 1e-12, f'does not hold: {flat(ta)} = {flat(tb)}')

    def numbers(self, *computed):
        known = nums(saved()) | small() | nums(paper()) | {str(c).replace(',', '') for c in computed} | {str(i) for i in range(10)}
        known |= {k.rstrip('0').rstrip('.') for k in known if '.' in k}
        body = re.sub(r'```.*?```', '', self.text, flags=re.S)
        for l in body.split('\n'):
            for x in nums(l) - known:
                if '.' not in x or x.rstrip('0').rstrip('.') not in known: self.ok(False, f'{x} has no source: {l[:110]}')

    def done(self, *computed):
        self.quotes(); self.runs(); self.sums(); self.numbers(*computed)
        for b in self.bad: print(f'FAIL part {self.part}: {b}')
        print(f'part {self.part}: {self.n} checks, {len(self.bad)} failed')
        if self.bad: raise SystemExit(1)


def row(*cells):
    """True if the paper has these table cells one after the other."""
    return ' '.join(cells) in flat(paper())


def soft(*x):
    e = [math.exp(v) for v in x]; return [v / sum(e) for v in e]


def rate(step, d=512, w=4000): return d ** -.5 * min(step ** -.5, step * w ** -1.5)


def load(name): return json.load(open(os.path.join(H, 'results', f'{name}.json')))

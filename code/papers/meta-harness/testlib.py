"""Shared by the page tests. A test reads a page source, recomputes the numbers, checks that they are printed,
compares each output block with the saved run, and refuses a number in the text that nothing explains."""
import glob, json, os, re
from math import comb
H = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get('MH_SRC') or H                                            # another folder: for the mutation check
MARK = re.compile(r'^<!--PAGE\n(.*?)\n-->\n', re.S | re.M)
NUM = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')
SAVED = ''.join(open(f).read() + '\n' for f in sorted(glob.glob(os.path.join(H, 'results', '*stdout.txt')))
                + glob.glob(os.path.join(H, 'scratch', 'runs', '*', 'log.txt')))
SAVED_LINES = {re.sub(r'\s+', ' ', l).strip() for l in SAVED.split('\n')}
load = lambda name: json.load(open(os.path.join(H, 'results', f'{name}.json')))


def norm(n): return n.replace(',', '').rstrip('.')


def prose(body):
    """The text a reader reads: no code, pictures, addresses, or names such as Figure 7 and §4.1."""
    t = re.sub(r'```.*?```', ' ', body, flags=re.S)
    t = re.sub(r'\[!\[.*?\]\([^)]*\)\]\([^)]*\)', ' ', t)
    t = re.sub(r'\]\([^)]*\)', ']', t)
    t = re.sub(r'data-scene="[^"]*"|https?://\S+', ' ', t)
    t = re.sub(r'(§+|Sections?|Tables?|Figures?|Parts?|Eq\w*|[Ll]ines?|Method|Appendix [A-E]\.?|[Cc]andidates?|[Ii]terations?)\s*[\d.]+(?:(?:,| and| to) \d+)*', ' ', t)
    return re.sub(r'^#+ .*$', ' ', t, flags=re.M)


class Page:
    def __init__(self, part, k=1):
        name = 'summary.md' if part == 's' else f'part{part}.md'
        self.name = f'{name} page {k}'
        raw = open(os.path.join(SRC, name)).read().split('---\n', 2)[2]
        self.s = MARK.split(raw)[2 * (k - 1)]
        self.code = ' '.join(re.findall(r'```.*?```', self.s, flags=re.S))

    def says(self, *words):
        for w in words:
            assert str(w) in self.s, f'{self.name} does not say: {w}'

    def outputs(self, *own):
        """Every line of an output block is a line of a saved run (own: lines that we shortened by hand)."""
        for block in re.findall(r'```text\n(.*?)```', self.s, flags=re.S):
            for l in block.split('\n'):
                l = re.sub(r'\s+', ' ', l).strip()
                if re.search(r'\d', l) and l not in SAVED_LINES and not any(o in l for o in own):
                    raise AssertionError(f'{self.name}: not in a saved run: {l}')

    def explained(self, facts, *values):
        """Every number above 10, and every decimal, in the prose is in an output block, in facts or in values."""
        ok = {norm(n) for n in NUM.findall(self.code)} | {norm(n) for n in NUM.findall(facts)} | {norm(str(v)) for v in values}
        t = prose(self.s)
        bad = [(m[0], t[max(0, m.start() - 50):m.end() + 40].replace('\n', ' ')) for m in NUM.finditer(t)
               if not (norm(m[0]).isdigit() and int(norm(m[0])) <= 10) and norm(m[0]) not in ok]
        assert not bad, f'{self.name}: unexplained numbers:\n' + '\n'.join(f'   {n}: {c}' for n, c in bad)

    def done(self): print(f'{self.name}: all numbers hold')


def best(N, n, p=.4):
    """How many points the best of N equal candidates looks too good on n examples."""
    F, c = [], 0.
    for k in range(n): c += comb(n, k) * p ** k * (1 - p) ** (n - k); F.append(c)
    return 100 * sum(1 - f ** N for f in F) / n - 100 * p

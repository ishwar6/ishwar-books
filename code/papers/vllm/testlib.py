"""Shared by the page tests. A Page knows its source file, the saved results and the saved terminal output.
says(...)  : the page prints these words
outputs()  : every line in a ```text box is a line of the saved terminal output
known(...) : every number in the prose is in the paper, in the saved output, or in the list that the test recomputed"""
import json, os, re
H = os.path.dirname(os.path.abspath(__file__))
NUM = re.compile(r'(?<![\w.])\d[\d,]*(?:\.\d+)?')
numbers = lambda s: {x.replace(',', '').rstrip('.') for x in NUM.findall(s.replace('{,}', ','))}
squeeze = lambda s: re.sub(r'\s+', ' ', s).strip()
PAPER = set(json.load(open(os.path.join(H, 'results', 'paper_numbers.json'))))   # every number printed in the paper


class Page:
    def __init__(self, part, file=None):
        self.part, self.s = part, open(os.path.join(H, file or f'part{part}.md')).read()
        res = lambda end: os.path.join(H, 'results', f'part{part}{end}')
        self.r = json.load(open(res('.json'))) if os.path.exists(res('.json')) else {}
        self.out = open(res('_stdout.txt')).read() if os.path.exists(res('_stdout.txt')) else ''

    def says(self, *words):
        for w in words: assert w in self.s, f'part {self.part} does not say: {w}'

    def outputs(self):
        have = {squeeze(l) for l in self.out.split('\n')}
        for box in re.findall(r'```text\n([\s\S]*?)```', self.s):
            for l in box.split('\n'): assert squeeze(l) in have, f'part {self.part}: not in the saved output: {l}'

    def known(self, *own):
        ok = PAPER | numbers(self.out) | {str(x).replace(',', '') for x in own}
        prose = re.sub(r'```[\s\S]*?```|<figure[\s\S]*?</figure>|^---[\s\S]*?\n---\n|\]\([^)]*\)|\{§[^}]*\}|§[\d.]+|^slug:.*$', '', self.s, flags=re.M)
        bad = sorted({n for n in numbers(prose) if n not in ok and len(n.replace('.', '')) > 2})
        assert not bad, f'part {self.part}: numbers that nothing explains: {bad}'

    def done(self): print(f'part {self.part}: all equations and numbers hold')


def softmax(x):
    import math
    e = [math.exp(v) for v in x]; return [v / sum(e) for v in e]


def attend(q, keys):
    """Attention of one query over keys that are also the values: weights and output."""
    d = len(q); w = softmax([sum(a * b for a, b in zip(q, k)) / d ** .5 for k in keys])
    return w, [sum(a * k[i] for a, k in zip(w, keys)) for i in range(d)]


ceil = lambda a, b: -(-a // b)
kv = lambda hidden, layers, bytes_=2: 2 * hidden * layers * bytes_      # bytes of the cache of one token
load = lambda name: json.load(open(os.path.join(H, 'results', f'{name}.json')))

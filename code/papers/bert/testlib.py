"""Shared by the page tests: read a source, check that it says something, and look for the origin of its numbers."""
import glob, json, math, os, re
H = os.path.dirname(os.path.abspath(__file__))
NUM = re.compile(r'(?<![\w.,])[-−]?\d[\d,]*(?:\.\d+)?(?![\w])')
load = lambda name: json.load(open(os.path.join(H, 'results', f'{name}.json')))


def value(s): return abs(float(s.replace(',', '').replace('−', '-')))


def words_only(s):
    """The text that a reader sees: no code, no drawings, no addresses."""
    s = re.sub(r'<svg.*?</svg>|```.*?```|<!--.*?-->|!\[.*?\]\([^)]*\)|\]\([^)]*\)|`[^`]*`|<[^>]+>', ' ', s, flags=re.S)
    return s.replace('{,}', ',').replace(r'\,', ' ')


YEARS = {'Vaswani': 2017, 'Peters': 2018, 'Radford': (2018, 2019), 'Howard': 2018, 'Dai': 2015, 'Mikolov': 2013, 'Pennington': 2014, 'Kiros': 2015, 'Jernite': 2017,
         'Logeswaran': 2018, 'Conneau': 2017, 'McCann': 2017, 'Devlin': (2018, 2019), 'Liu': 2019, 'Joshi': (2017, 2019), 'Lan': 2019, 'Sanh': 2019, 'Yang': 2019, 'Clark': (2018, 2020),
         'Reimers': 2019, 'Warner': (2024, 2025), 'Wang': (2018, 2019), 'Brown': 2020, 'Kaplan': 2020, 'Raffel': 2020, 'Sutskever': 2014, 'Bahdanau': 2014, 'Nie': 2025,
         'Marone': 2025, 'Weller': 2025, 'Breton': 2025, 'Park': 2026, 'Hill': 2016, 'Turian': 2010, 'Taylor': 1953, 'Melamud': 2016, 'Collobert': 2008, 'Rajpurkar': (2016, 2018)}


def number(s):
    """The value of a small LaTeX expression, or None if it is more than numbers and signs."""
    s = s.replace('{,}', '').replace(r'\times', '*').replace(r'\cdot', '*').replace(r'\,', ' ').replace(r'\ ', ' ').replace('−', '-').replace('^\\circ', '')
    s = re.sub(r'\\text\{[^}]*\}', '', s); s = re.sub(r'\\(left|right|big|Big)', '', s)
    for _ in range(3): s = re.sub(r'\\[dt]?frac\{([^{}]*)\}\{([^{}]*)\}', r'((\1)/(\2))', s); s = re.sub(r'\\sqrt\{([^{}]*)\}', r'((\1)**0.5)', s)
    s = re.sub(r'\^\{([^{}]*)\}', r'**(\1)', s); s = re.sub(r'\^(\d)', r'**\1', s)
    s = re.sub(r'(-?)\\(?:ln|log)\s*([\d.]+)', r'\1LOG(\2)', s); s = re.sub(r'\be\*\*', 'E**', s).replace(r'\%', '*0.01').strip(' .,;')
    s = re.sub(r'\)\s*\(', ')*(', s)
    if not s or re.search(r'[a-zA-Z\\_={}|]', s.replace('LOG', '').replace('E**', '')): return None
    try: return float(eval(s, {'LOG': math.log, 'E': math.e, '__builtins__': {}}))
    except Exception: return None


class Page:
    def __init__(self, part, file=None):
        self.part, self.s = part, open(os.path.join(H, file or f'part{part}.md')).read()
        self.known = set()

    def says(self, *words):
        """The page says these words. The numbers in them are then explained: the test next to the call computes them."""
        for w in words:
            assert w in self.s, f'part {self.part} does not say: {w}'
            self.known |= {value(n) for n in NUM.findall(w.replace('{,}', ',').replace(r'\,', ' '))}

    def origin(self, results, others=()):
        """Each number with three or more digits is in the paper, in a saved output, or in a sentence checked by says()."""
        paper = set(load('paper_numbers')); text = ''
        for r in results: text += open(os.path.join(H, 'results', r + '_stdout.txt')).read()
        out = {value(n) for n in NUM.findall(text)}
        out |= {value(n) for n in re.findall(r'\d[\d,]*\.\d+|\d+', text)}
        lost = []
        for n in NUM.findall(words_only(self.s)):
            v, d = value(n), len(n.split('.')[1]) if '.' in n else 0
            if len(re.sub(r'\D', '', n).lstrip('0')) < 3 or 1990 <= v <= 2027 and '.' not in n and ',' not in n: continue
            if v in paper or v in self.known or v in others or any(abs(round(x, d) - v) < 1e-9 for x in out): continue
            lost.append(n)
        assert not lost, f'part {self.part}: numbers without an origin: {sorted(set(lost))}'

    def sums(self):
        """Every chain such as 2 x 3 + 1 = 7 on the pages is worked out again. Returns how many were checked."""
        done = 0
        for m, unit in re.findall(r'\$\$(.*?)\$\$( million| billion|)', re.sub(r'```.*?```', '', self.s, flags=re.S), re.S):
            for row in re.split(r'\\\\|\\qquad|\\quad|, |;', m.replace('&', '').replace('\n', ' ')):
                side = re.split(r'=|\\approx', row)
                for a, b in zip(side, side[1:]):
                    x, y = number(a), number(b)
                    if x is None or y is None: continue
                    y *= {'': 1, ' million': 1e6, ' billion': 1e9}[unit if b is side[-1] else '']
                    last = re.findall(r'\d+(?:\.\d+)?', b.replace('{,}', ''))[-1]; d = len(last.split('.')[1]) if '.' in last else 0
                    near = .6 * 10 ** -d * {'': 1, ' million': 1e6, ' billion': 1e9}[unit] * (.01 if '%' in b else 1) + .004 * abs(y) * (d > 0 or 'approx' in row)
                    assert abs(x - y) <= near, f'part {self.part}: {a.strip()} is {x:.6g}, not {b.strip()}'
                    done += 1
        return done

    def years(self):
        for name, y in re.findall(r"\b([A-Z][a-zA-Z]+)(?:[, ]+(?:[A-Z][a-zA-Z]+|and|et al\.|Le|[A-Z]\.))*,? \(?((?:19|20)\d\d)\b", self.s):
            if name in YEARS: assert int(y) in (YEARS[name] if isinstance(YEARS[name], tuple) else (YEARS[name],)), f'part {self.part}: {name} {y}'

    def every(self, pattern, *values):
        """Each match of the pattern has one of these values, and there is at least one match."""
        got = re.findall(pattern, self.s); assert got, f'part {self.part}: nothing matches {pattern}'
        assert set(got) <= set(values), f'part {self.part}: {pattern} gives {set(got) - set(values)}'

    def done(self):
        n = self.sums(); self.years(); [self.every(q, '10') for q in (r'80 ?/ ?10 ?/ ?(\d+)\b(?!/)', r'80% become `\[MASK\]`, (\d+)%', r'(\d+)% a (?:\*\*)?random') if re.search(q, self.s)]
        print(f'part {self.part}: all equations and numbers hold ({n} calculations worked out again)')

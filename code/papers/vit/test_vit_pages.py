"""Helpers for test_part1.py to test_part4.py and test_summary.py. Three kinds of checks:
says()     a worked number, computed in the test, is printed on the page;
outputs()  each line of program output on the page is a line of results/*_stdout.txt;
numbers()  each number in our own words is known: it is in such an output, in a table of the paper, or listed in the test."""
import glob, os, re
from test_part5 import HERE, J, PAGES, bad, check, done, finish, macs, mm, page, softmax

LINES = {re.sub(r'\s+', ' ', l).strip() for f in glob.glob(f'{HERE}/results/*_stdout.txt') for l in open(f)}
NUM = r'(?<![\w.])\d[\d,]*(?:\.\d+)?'
clean = lambda s: s.replace('{,}', ',').replace('−', '-')
num = lambda x: float(x.replace(',', '').rstrip('.'))

# Tables of the paper, copied once: the tests compute with these numbers.
TABLE1 = {'Base': (12, 768, 3072, 12, 86), 'Large': (24, 1024, 4096, 16, 307), 'Huge': (32, 1280, 5120, 16, 632)}      # layers, D, MLP, heads, million weights
TABLE2 = {  # ViT-H/14 (JFT), ViT-L/16 (JFT), ViT-L/16 (I21k), BiT-L, Noisy Student
    'ImageNet': (88.55, 87.76, 85.30, 87.54, 88.4), 'ReaL': (90.72, 90.54, 88.62, 90.54, 90.55), 'CIFAR-10': (99.50, 99.42, 99.15, 99.37), 'CIFAR-100': (94.55, 93.90, 93.25, 93.51),
    'Pets': (97.56, 97.32, 94.67, 96.62), 'Flowers': (99.68, 99.74, 99.61, 99.63), 'VTAB': (77.63, 76.28, 72.72, 76.29), 'core-days': (2.5, 0.68, 0.23, 9.9, 12.3)}
TABLE5 = {  # ImageNet after fine-tuning: B/16, B/32, L/16, L/32, H/14
    'ImageNet': (77.91, 73.38, 76.53, 71.16), 'ImageNet-21k': (83.97, 81.28, 85.15, 80.99, 85.13), 'JFT': (84.15, 80.73, 87.12, 84.37, 88.04)}


def body(slug):
    return clean(open(f'{PAGES}/{slug}.md').read())


def outputs(slug, *shortened):
    """shortened: lines that we cut or joined by hand"""
    ok = {re.sub(r'\s+', ' ', clean(l)).strip() for l in LINES} | {re.sub(r'\s+', ' ', l).strip() for l in shortened}
    for b in re.findall(r'```text\n(.*?)\n```', body(slug), re.S):
        for l in b.split('\n'):
            done[0] += 1
            if l.strip() and re.sub(r'\s+', ' ', l).strip() not in ok: bad.append(f'{slug}: not in results/: {l.strip()}')


SCRIPTS = ''.join(open(f).read() for f in glob.glob(f'{HERE}/vit_part*.py'))
IN_CODE = {num(x) for x in re.findall(NUM, SCRIPTS)} | {769, 1e-12}


def code(slug):
    """the Python on a page is a shortened script of ours: each of its numbers must be in the scripts"""
    for b in re.findall(r'```python\n(.*?)\n```', open(f'{PAGES}/{slug}.md').read(), re.S):
        for x in re.findall(NUM, b):
            done[0] += 1
            if num(x) not in IN_CODE: bad.append(f'{slug}: {x} is not in our scripts')


def unknown(slug, known):
    t = body(slug)
    ok = {num(x) for b in re.findall(r'```.*?```', t, re.S) for x in re.findall(NUM, b)} | {abs(float(k)) for k in known}
    t = re.sub(r'^---.*?\n---\n', '', t, flags=re.S)
    t = re.sub(r'```.*?```|<svg.*?</svg>|<img[^>]*>|\[!\[.*?\]\([^)]*\)\]\([^)]*\)|\]\([^)]*\)|\{§[^}]*\}', ' ', t, flags=re.S)
    return [(m[0], t[max(0, m.start() - 45):m.end() + 25].replace('\n', ' ')) for m in re.finditer(NUM, t) if num(m[0]) not in ok]


OBLONG = {(640, 480), (480, 360), (768, 3072), (3072, 768), (768, 192), (768, 1000), (197, 768), (1, 768), (197, 64), (2048, 768), (1024, 768), (224, 3), (3, 224), (16, 3), (196, 768), (768, 10), (14, 1024)}      # sizes a x b that are not square


def numbers(slug, *known):
    done[0] += 1; code(slug)
    t = re.sub(r'<svg.*?</svg>|<img[^>]*>|\[!\[.*?\]\([^)]*\)\]\([^)]*\)', ' ', body(slug), flags=re.S)
    for a, b in re.findall(r'(?<![\d.,])([\d,]+) ?× ?(?=([\d,]*\d))', t):
        if a != b and (int(a.replace(',', '')), int(b.replace(',', ''))) not in OBLONG: bad.append(f'{slug}: an odd size {a} × {b}')
    bad.extend(f'{slug}: where does {n} come from? ...{c}...' for n, c in unknown(slug, known))

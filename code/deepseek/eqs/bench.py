"""The test bench for the equations of the DeepSeek section and of the R1 paper pages.

Each source has one file here: p2.py for code/deepseek/part2.md, r2.py for code/papers/deepseek-r1/part2.md (rb.py: partb.md).
A file calls eq(...) once for each equation or short derivation. This bench then checks three things:
  1. every displayed equation of the source ($$ on its own line) is named in the `tex` of some entry, letter for letter;
  2. every entry says where the equation comes from, why it matters, and which heading explains it;
  3. every test runs and passes. A test computes from the definitions; it never compares a number with itself.

    ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py            # every source
    ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py p2 r2       # some sources
    ~/.venvs/attn/bin/python code/deepseek/eqs/bench.py --list p2   # print the displayed equations of a source
Writes results/eqs_<source>.json for each source.
"""
import importlib.util, json, pathlib, re, sys, time, traceback

HERE = pathlib.Path(__file__).resolve().parent
CODE = HERE.parent.parent
KINDS = {'paper', 'derived', 'standard', 'count'}   # printed in a paper; derived by us; textbook; plain arithmetic
ENTRIES = []


def source(key):
    return CODE / ('papers/deepseek-r1' if key[0] == 'r' else 'deepseek') / f'part{key[1:]}.md'


def norm(t):
    return re.sub(r'\s+', '', t)


def displayed(key):
    s = re.sub(r'```.*?```', '', source(key).read_text(), flags=re.S)
    s = re.sub(r'^> ?', '', s, flags=re.M)
    return [t.strip() for t in re.findall(r'^\s*\$\$\s*$\n(.*?)\n^\s*\$\$\s*$', s, flags=re.S | re.M)]


def anchors(key):
    out = set()
    for h in re.findall(r'^#{2,4} (.+)$', re.sub(r'```.*?```', '', source(key).read_text(), flags=re.S), flags=re.M):
        h = re.sub(r'\s*\{§[^}]*\}\s*$', '', h).strip().lower()
        out.add(re.sub(r'\s', '-', re.sub(r'[^\w\- ]', '', h)))
    return out


def eq(id, name, tex, kind, source, url, matters, at, main=False):
    """Decorator for the test of one equation.
    tex: the displayed equation(s) it covers, exactly as in the article (a string or a list; [] for an inline one).
    kind: paper, derived, standard or count.  source: "DeepSeekMath, Eq. 21" style.  url: a link to it ('' only for count).
    matters: one plain sentence, what breaks or changes without it.  at: the anchor of the heading that explains it.
    main: True for the few equations that belong on the one-page list of the whole section."""
    def deco(fn):
        ENTRIES.append(dict(id=id, name=name, tex=[tex] if isinstance(tex, str) else list(tex), kind=kind, source=source,
                            url=url, matters=matters, at=at, main=main, test=fn))
        return fn
    return deco


def close(a, b, tol=5e-4):
    """The number in the article (b) equals the computed number (a), within the rounding of the article."""
    assert abs(a - b) <= tol, f'computed {a}, the article says {b}'


def run(key):
    ENTRIES.clear()
    f = HERE / f'{key}.py'
    if not f.exists():
        print(f'{key}: no test file'); return 1
    spec = importlib.util.spec_from_file_location(f'eqs_{key}', f); spec.loader.exec_module(importlib.util.module_from_spec(spec))
    bad, known, seen = [], anchors(key), set()
    shown = {norm(t): t for t in displayed(key)}
    for e in ENTRIES:
        t0 = time.time()
        if e['id'] in seen: bad.append(f"{e['id']}: used twice")
        seen.add(e['id'])
        if e['kind'] not in KINDS: bad.append(f"{e['id']}: unknown kind {e['kind']}")
        if not e['source'] or (e['kind'] in ('paper', 'standard') and not e['url'].startswith('http')): bad.append(f"{e['id']}: no source")
        if len(e['matters'].split()) < 5: bad.append(f"{e['id']}: say why it matters")
        if e['at'] not in known: bad.append(f"{e['id']}: no heading #{e['at']} in the source")
        for t in e['tex']:
            if norm(t) not in shown: bad.append(f"{e['id']}: this tex is not displayed in the source: {t[:70]}")
        try:
            e['test'](); e['ok'] = True
        except Exception as x:
            e['ok'] = False; bad.append(f"{e['id']}: TEST FAILED: {x!r} at line {traceback.extract_tb(x.__traceback__)[-1].lineno}")
        if time.time() - t0 > 20: bad.append(f"{e['id']}: test takes over 20 seconds")
    covered = {norm(t) for e in ENTRIES for t in e['tex']}
    bad += [f'NOT COVERED: {" ".join(t.split())[:110]}' for n, t in shown.items() if n not in covered]
    print(f"{key}: {len(ENTRIES)} entries, {sum(e['ok'] for e in ENTRIES)} tests pass, {len(shown)} displayed equations, {len(bad)} problems")
    for b in bad: print('   ' + b)
    out = [{k: v for k, v in e.items() if k != 'test'} for e in ENTRIES]
    (HERE.parent / f'results/eqs_{key}.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n')
    return len(bad)


if __name__ == '__main__':
    sys.modules['bench'] = sys.modules['__main__']     # `from bench import eq, close` in a test file is this module
    keys = [a for a in sys.argv[1:] if not a.startswith('-')] or [f'p{i}' for i in range(1, 12)] + ['rb'] + [f'r{i}' for i in range(1, 9)]
    if '--list' in sys.argv:
        for k in keys:
            for i, t in enumerate(displayed(k), 1): print(f'--- {k} {i}\n{t}')
        sys.exit()
    sys.exit(1 if sum(run(k) for k in keys) else 0)

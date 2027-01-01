"""Part 9: one tiny issue from start to end. Run the tests before and after a patch, write JUnit XML, and count F2P and P2F.
The code under test, the tests and the two patches are ours. pytest writes the XML; if it is missing, it is put in a cache folder."""
import os, subprocess, sys, tempfile
import xml.etree.ElementTree as ET
from common import Log, save

log = Log('v32_part9_junit')
LIB = os.path.expanduser('~/.cache/papers/pytest_lib')
if not os.path.isdir(os.path.join(LIB, 'pytest')):
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--target', LIB, 'pytest'], check=True)

BEFORE = '''def total(prices, coupon=0):
    """Add the prices and take the coupon off."""
    return sum(prices) - coupon
'''
GOLD = BEFORE.replace('return sum(prices) - coupon', 'return max(0, sum(prices) - coupon)')
BAD = BEFORE.replace('return sum(prices) - coupon', 'return 0 if coupon else sum(prices)')     # fixes the issue, breaks the coupon
TESTS = '''from shop import total

def test_never_below_zero():          # the new test, from the test patch
    assert total([3], coupon=5) == 0

def test_plain_sum():
    assert total([2, 3]) == 5

def test_coupon():
    assert total([10], coupon=4) == 6
'''


def run_tests(code):
    """Returns {test name: 'pass' or 'fail'} and the XML text."""
    with tempfile.TemporaryDirectory() as d:
        open(os.path.join(d, 'shop.py'), 'w').write(code)
        open(os.path.join(d, 'test_shop.py'), 'w').write(TESTS)
        env = dict(os.environ, PYTHONPATH=LIB, PYTHONDONTWRITEBYTECODE='1')
        subprocess.run([sys.executable, '-m', 'pytest', '-q', '--junitxml=report.xml', '-p', 'no:cacheprovider'], cwd=d, env=env, capture_output=True)
        xml = open(os.path.join(d, 'report.xml')).read()
    return read_junit(xml), xml


def read_junit(xml):
    """A skipped test is not a passed test."""
    out = {}
    for c in ET.fromstring(xml).iter('testcase'):
        bad, skip = any(c.find(k) is not None for k in ('failure', 'error')), c.find('skipped') is not None
        out[c.get('name')] = 'fail' if bad else 'skip' if skip else 'pass'
    assert len(out) == len(list(ET.fromstring(xml).iter('testcase'))), 'two tests share a name'
    return out


def judge(before, after):
    f2p = [t for t in before if before[t] == 'fail' and after[t] == 'pass']
    p2f = [t for t in before if before[t] == 'pass' and after[t] != 'pass']
    return f2p, p2f, len(f2p) > 0 and len(p2f) == 0


if __name__ == '__main__':
    log('issue: "With a big coupon, the total is below zero."')
    log()
    before, xml = run_tests(BEFORE)
    res = {}
    after = {name: run_tests(code)[0] for name, code in [('gold patch', GOLD), ('bad patch', BAD)]}
    log(f'{"test":<24}{"before":<10}{"gold patch":<13}{"bad patch"}')
    for t in before:
        log(f'{t:<24}{before[t]:<10}{after["gold patch"][t]:<13}{after["bad patch"][t]}')
    log()
    for name, a in after.items():
        f2p, p2f, ok = judge(before, a)
        res[name] = [len(f2p), len(p2f), ok]
        log(f'{name}: F2P = {len(f2p)}, P2F = {len(p2f)} -> {"keep" if ok else "reject"}')
    log()
    log('== JUnit XML of the run before the patch (times and host left out)')
    root = ET.fromstring(xml)
    s = root.find('testsuite')
    log(f'<testsuite tests="{s.get("tests")}" failures="{s.get("failures")}" errors="{s.get("errors")}">')
    for c in s.iter('testcase'):
        f = c.find('failure')
        log(f'  <testcase classname="{c.get("classname")}" name="{c.get("name")}"' + (' />' if f is None else '>'))
        if f is not None:
            log(f'    <failure message="{f.get("message").splitlines()[0]}" />'); log('  </testcase>')
    log('</testsuite>')
    save('v32_part9_junit', dict(before=before, after=after, judge=res))

"""Does a page's test really read the page? Change one printed number at a time in a copy and count how often the test fails.
Usage: python mutate.py <part> old=>new [...]   Each old text must stand in the page; every copy of it is changed."""
import os, shutil, subprocess, sys, tempfile
H = os.path.dirname(os.path.abspath(__file__)); part, pairs = sys.argv[1], [a.split('=>') for a in sys.argv[2:]]
src = open(os.path.join(H, f'part{part}.md')).read(); caught = 0
for old, new in pairs:
    assert old in src, f'not in the page: {old}'
    with tempfile.TemporaryDirectory() as t:
        d = os.path.join(t, 'code', 'papers', 'deepseek-v41'); os.makedirs(os.path.dirname(d))
        shutil.copytree(H, d, ignore=shutil.ignore_patterns('__pycache__', '*.png'))
        os.symlink(os.path.join(H, '..', '..', 'deepseek'), os.path.join(t, 'code', 'deepseek'))
        open(os.path.join(d, f'part{part}.md'), 'w').write(src.replace(old, new))
        bad = subprocess.run([sys.executable, os.path.join(d, f'test_part{part}.py')], capture_output=True).returncode != 0
    caught += bad; print(f'part {part}: {old} => {new}: {"caught" if bad else "MISSED"}')
sys.exit(caught != len(pairs))

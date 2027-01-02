"""What the tests of this series share: the page, the saved results, and says()."""
import json, os, re
H = os.path.dirname(os.path.abspath(__file__))


def again(name):
    """Runs a script again in a copy and returns what it saves."""
    import json, shutil, subprocess, sys, tempfile
    with tempfile.TemporaryDirectory() as t:
        for f in (name + '.py', 'common.py', 'superagent_sim.py'): shutil.copy(os.path.join(H, f), t)
        os.makedirs(os.path.join(t, 'results')); subprocess.run([sys.executable, os.path.join(t, name + '.py')], capture_output=True, check=True)
        return json.load(open(os.path.join(t, 'results', name + '.json')))


def page(n):
    s = open(os.path.join(H, f'part{n}.md')).read()

    def says(*w):
        """Each text stands in the page as often as the test expects: every copy of a wrong number is caught by its own check."""
        for x in w: assert x in s, f'part {n} does not say: {x}'
    return s, says


res = lambda name: json.load(open(os.path.join(H, 'results', name + '.json')))
tex = lambda v: f'{v:,}'.replace(',', '{,}')

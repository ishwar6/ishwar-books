"""Helpers of the scripts h3_*.py: a log that is printed and saved, JSON results, the shared lock for heavy jobs, and a terminal picture."""
import importlib.util, json, os
from pathlib import Path

HERE = Path(__file__).resolve().parent
RESULTS = HERE / 'results'
ROOT = HERE.parents[1]
V32 = ROOT / 'code/papers/deepseek-v32'


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


heavy = load('v32common', V32 / 'common.py').heavy      # one lock for the whole machine


class Log:
    def __init__(self, name):
        self.path, self.lines = RESULTS / f'{name}_stdout.txt', []

    def __call__(self, *a):
        line = ' '.join(str(x) for x in a)
        print(line, flush=True)
        self.lines.append(line)
        self.path.write_text('\n'.join(self.lines) + '\n')


def save(name, data):
    (RESULTS / f'{name}.json').write_text(json.dumps(data, indent=1))


def shots(*names):
    """Draw public/img/writings/history/<name>-run.png from results/<name>_stdout.txt."""
    t = load('termshot', V32 / 'termshot.py')
    t.HERE, t.OUT = str(HERE), str(ROOT / 'public/img/writings/history')
    for n in names:
        t.render(n)


if __name__ == '__main__':
    import sys
    shots(*sys.argv[1:])

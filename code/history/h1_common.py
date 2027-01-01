"""Shared by the h1_*.py scripts: the log, the saved results, the heavy-job lock and the terminal picture."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
IMG = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'history')
sys.path.append(os.path.join(HERE, '..', 'papers', 'deepseek-v32'))
import common, termshot
from common import heavy   # noqa: F401  (one lock for every series on this Mac)

common.RESULTS = RESULTS
Log = common.Log
termshot.HERE, termshot.OUT = HERE, IMG


def save(name, data):
    json.dump(data, open(os.path.join(RESULTS, f'{name}.json'), 'w'), indent=1)


def load(name):
    return json.load(open(os.path.join(RESULTS, f'{name}.json')))


if __name__ == '__main__':
    for n in sys.argv[1:]:
        termshot.render(n)

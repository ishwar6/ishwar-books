"""Shared by the scripts of source part 2: a printed log that is saved, JSON results, the shared lock for heavy jobs, MNIST."""
import gzip, json, os, sys, urllib.request
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, 'results')
sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'deepseek-v32'))
from common import heavy   # one lock for the whole Mac   # noqa: E402,F401
DATA = __import__('os').path.join(__import__('tempfile').gettempdir(), 'history_dl/h2_data')
os.makedirs(DATA, exist_ok=True)


class Log:
    def __init__(self, name):
        self.path, self.lines = os.path.join(RESULTS, f'{name}_stdout.txt'), []

    def __call__(self, *a):
        line = ' '.join(str(x) for x in a); print(line, flush=True); self.lines.append(line)
        open(self.path, 'w').write('\n'.join(self.lines) + '\n')


def save(name, data):
    json.dump(data, open(os.path.join(RESULTS, f'{name}.json'), 'w'), indent=1)


def get(url, name):
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        req = urllib.request.Request(url, headers={'User-Agent': 'history-article/1.0'})
        b = urllib.request.urlopen(req, timeout=120).read(); open(path, 'wb').write(b)
    return path


def mnist():
    """(train images, train labels, test images, test labels), pixels from 0 to 1."""
    base = 'https://ossci-datasets.s3.amazonaws.com/mnist/'
    f = lambda n, skip: np.frombuffer(gzip.open(get(base + n, n)).read(), np.uint8, offset=skip)
    x = lambda n: f(n, 16).reshape(-1, 28, 28).astype('float32') / 255
    y = lambda n: f(n, 8).astype('int64')
    return x('train-images-idx3-ubyte.gz'), y('train-labels-idx1-ubyte.gz'), x('t10k-images-idx3-ubyte.gz'), y('t10k-labels-idx1-ubyte.gz')

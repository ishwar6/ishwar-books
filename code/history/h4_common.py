"""Shared by the scripts of source parts 4 and 5: a log that is printed and saved, JSON results, the heavy-job lock, data files."""
import importlib.util, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location('dscommon', os.path.join(HERE, '../papers/deepseek-v32/common.py'))
ds = importlib.util.module_from_spec(spec); spec.loader.exec_module(ds)
heavy, timer = ds.heavy, ds.timer            # the lock is the one that all scripts of the site share
ds.RESULTS = os.path.join(HERE, 'results')   # but the results of this section stay in this section
Log, save = ds.Log, ds.save
DL = __import__('os').path.join(__import__('tempfile').gettempdir(), 'history_dl/h4')


def spambase():
    """4,601 e-mails, 57 measurements each, label 1 = spam (Hopkins and others, UCI, 1999). Returns x, y, names."""
    import io, re, zipfile
    import numpy as np
    z = zipfile.ZipFile(os.path.join(DL, 'spambase.zip'))
    d = np.loadtxt(io.BytesIO(z.read('spambase.data')), delimiter=',')
    names = re.findall(r'^((?:word|char|capital)\S+):', z.read('spambase.names').decode('latin1'), flags=re.M)
    assert d.shape == (4601, 58) and len(names) == 57
    return d[:, :57], d[:, 57].astype(int), names


def split(n, seed=0, test=920):
    import numpy as np
    p = np.random.default_rng(seed).permutation(n)
    return p[test:], p[:test]

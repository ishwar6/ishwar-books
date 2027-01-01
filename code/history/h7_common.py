"""Shared by the scripts of source 7: a log that is printed and saved, JSON results, the heavy-job lock."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'papers', 'deepseek-v32'))
import common
from common import heavy, timer
HERE = os.path.dirname(os.path.abspath(__file__))
common.RESULTS = os.path.join(HERE, 'results')
from common import Log, save

DATA = __import__('os').path.join(__import__('tempfile').gettempdir(), 'history_dl/h7/data')   # downloads only, not part of the site


def wikitext(split, chars=None):
    """Plain text of WikiText-103 (Salesforce, from Wikipedia), read from the local Hugging Face cache."""
    import glob
    import pyarrow.parquet as pq
    root = os.path.expanduser('~/.cache/huggingface/hub/datasets--Salesforce--wikitext/snapshots')
    t = []
    for f in sorted(glob.glob(f'{root}/*/wikitext-103-raw-v1/{split}-*.parquet')):
        t += pq.read_table(f)['text'].to_pylist()
        if chars and sum(map(len, t[:200])) and len(t) * 300 > 3 * chars:
            break
    return ''.join(t)[:chars]


def letters(s):
    """Shannon's alphabet of 27 signs: a to z and the space. Everything else becomes one space."""
    import re
    return re.sub(r'[^a-z]+', ' ', s.lower())

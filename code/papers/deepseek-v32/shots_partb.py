"""Highlighted excerpts for the background page. Pages are 0-based."""
import os
from PIL import Image
from paper_shots import run, OUT

JOBS = [
    dict(name='pb-widening', page=1, anchor='However, a distinct divergence has emerged', highlight=['the performance gap between closed-source and open', 'source models appears to be widening'], above=4, end='complex tasks.'),
    dict(name='pb-deficiencies', page=1, anchor='Through our analysis', highlight=['First, architecturally', 'Second, regarding resource allocation', 'Finally, in the context of AI agents'], above=4, end='real deployment.'),
    dict(name='pb-base', page=2, anchor='Starting from a base checkpoint', highlight=['Starting from a base checkpoint of DeepSeek-V3.1-Terminus', 'tended to 128K'], above=4, below=32),
    dict(name='pb-cost-claim', page=1, anchor='DeepSeek-V3.2 emerges as a', highlight=['highly cost-efficient alternative in agent scenarios'], above=54, below=32),
    dict(name='pb-indexcache', arxiv_id='2603.12201', page=0, anchor='However, the indexer itself retains', highlight=['must run independently at every layer', 'highly similar across consecutive layers'], above=24, below=70),
    dict(name='pb-v4-efficient', arxiv_id='2606.19348', page=0, anchor='highly efficient in long-context scenarios', highlight=['requires only 27% of single-token inference FLOPs and 10% of KV cache compared', 'with DeepSeek-V3.2'], above=14, end='more feasible.'),
]

if __name__ == '__main__':
    run(JOBS)
    for name, left in (('pb-indexcache', 300), ('pb-v4-efficient', 110)):     # cut arXiv's rotated stamp and the empty margin
        path = os.path.join(OUT, name + '.png')
        im = Image.open(path)
        im.crop((left, 0, 1210 if name == 'pb-indexcache' else im.width, im.height)).save(path)

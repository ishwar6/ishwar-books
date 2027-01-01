"""Highlighted excerpts for source 3 (windows and sparse attention). Same tool as paper_shots.py.  Usage: python shots_p3.py [name,name]"""
import sys
from paper_shots import shot

V4 = '2606.19348'
JOBS = [
    dict(name='p3-gu-abstract', arxiv_id='2410.10781', page=0, anchor='we find that attention sink acts more like key biases',
         highlight=['attention sink acts more like key biases, storing extra attention scores, which could be non-informative and not contribute to the value computation', 'attention sinks do not emerge in LMs up to 1B parameters'], above=12, below=62, x0_min=100),
    dict(name='p3-sun-figure1', arxiv_id='2402.17762', page=0, anchor='Activation Magnitudes (z-axis) in LLaMA2-7B',
         highlight=['activations with massive magnitudes appear in two fixed feature dimensions'], figure=True, below=0, x0_min=50),
    dict(name='p3-longformer-dilated', arxiv_id='2004.05150', anchor='the sliding window can be',
         highlight=['This is analogous to dilated CNNs', 'the window has gaps of size dilation'], above=24, below=78),
    dict(name='p3-swin-figure2', arxiv_id='2103.14030', anchor='An illustration of the shifted window approach',
         highlight=['providing connections among them'], figure=True, below=0, fig_top=98),
    dict(name='p3-glm5-table4', arxiv_id='2602.15763', anchor='RULER benchmark results for the GLM-9B baseline and two SWA variants without any',
         highlight=['without any additional training', 'SWA Interleave'], above=6, below=100),
    dict(name='p3-gemma4', arxiv_id='2607.02770', anchor='Our local to global',
         highlight=['re-using keys as values in the global attention layers'], above=8, below=128),
    dict(name='p3-gemma4-rope', arxiv_id='2607.02770', anchor='fectively reducing the global KV cache by 37.5%', highlight=['fectively reducing the global KV cache by 37.5%'], above=44, below=44),
    dict(name='p3-mimo', arxiv_id='2601.02780', anchor='The sliding window size is 128-token', highlight=['The sliding window size is 128-token and the hybrid local:global ratio is 5:1', 'learnable attention sink bias'], above=30, below=56),
    dict(name='p3-child-figure3', arxiv_id='1904.10509', anchor='Two 2d factorized attention schemes we evaluated',
         highlight=['full connectivity between elements is preserved when the two heads are computed sequentially'], figure=True, column='full', below=50, fig_top=292),
    dict(name='p3-bigbird-table1', arxiv_id='2007.14062', anchor='Table 1: Building block comparison', highlight=['R + W', 'were insufficient in capturing all the context'], column='full', above=90, below=80),
    dict(name='p3-reformer-figure2', arxiv_id='2001.04451', anchor='Simplified depiction of LSH Attention',
         highlight=['Simplified depiction of LSH Attention showing the hash-bucketing, sorting, and chunking'], figure=True, below=0),
    dict(name='p3-flash-abstract', arxiv_id='2205.14135', page=0, anchor='Approximate attention methods have attempted',
         highlight=['often do not achieve wall-clock speedup'], above=12, below=52, x0_min=70),
    dict(name='p3-xiong-abstract', arxiv_id='2112.07210', page=0, anchor='Our findings reveal pitfalls of a widely',
         highlight=['other efficient attentions fail to outperform the simple local-window attention after standard pretraining'], above=12, below=92),
    dict(name='p3-nsa-figure2', arxiv_id='2502.11089', anchor='three parallel attention branches', highlight=['three parallel attention branches'], figure=True, below=0),
    dict(name='p3-moba-gate', arxiv_id='2502.13189', anchor='the score si is computed by the inner product', highlight=['the score si is computed by the inner product between q and the mean pooling of'], above=92, below=36),
    dict(name='p3-msa-figure1', arxiv_id='2606.13392', page=0, anchor='Overview of MSA', highlight=['the local block is always included regardless of its score'], figure=True, below=0, x0_min=60),
    dict(name='p3-indexcache', arxiv_id='2603.12201', page=0, anchor='the resulting top-k selections are highly',
         highlight=['the resulting top-k selections are highly similar across consecutive layers'], above=44, below=66, x0_min=100),
]
if __name__ == '__main__':
    only = sys.argv[1].split(',') if len(sys.argv) > 1 else None
    for job in JOBS:
        if only and job['name'] not in only: continue
        try: shot(**job)
        except SystemExit as e: print('FAIL', e)

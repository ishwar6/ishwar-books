"""Highlighted passages for the three pages about position (source 5).   python shots_p5.py   -> public/img/attention/papers/p5-*.png"""
import os
from paper_shots import shot

JOBS = [
    dict(name='p5-vaswani-waves', arxiv_id='1706.03762', page=5, anchor='In this work, we use sine and cosine functions of different frequencies', above=95, below=125,
         highlight=['we must inject some information about the relative or absolute position of the tokens in the sequence', 'for any fixed offset k']),
    dict(name='p5-shaw-clip', arxiv_id='1803.02155', page=2, anchor='We hypothesized that precise rel', above=50, below=130,
         highlight=['precise relative position information is not useful beyond a certain distance', 'enables the model to generalize to sequence lengths not seen during training']),
    dict(name='p5-alibi-figure3', arxiv_id='2108.12409', anchor='adds a constant bias (right) to each attention score', figure=True, below=0,
         highlight=['adds a constant bias (right) to each attention score']),
    dict(name='p5-haviv-table', arxiv_id='2203.16634', page=2, anchor='We ob serve that NoPos LMs approach the performance of the other models', above=10, below=112,
         highlight=['NoPos LMs approach the performance of the other models']),
    dict(name='p5-roformer-relative', arxiv_id='2104.09864', page=4, anchor='is the rotary matrix with pre-defined parameters', above=150, below=38,
         highlight=['is the rotary matrix with pre-defined parameters', 'is an orthogonal matrix, which ensures stability during the process of encoding position information']),
    dict(name='p5-barbero-findings', arxiv_id='2410.06205', page=1, anchor='We find that Gemma 7B largely prefers to use the low frequencies of', above=56, below=60,
         highlight=['We find that Gemma 7B largely prefers to use the low frequencies of', 'the highest frequencies in RoPE are cleverly used by Gemma 7B']),
    dict(name='p5-pi-figure1', arxiv_id='2306.15595', page=1, anchor='An illustration of our Position Interpolation method', figure=True, below=0,
         highlight=['we downscale the position indices']),
    dict(name='p5-yarn-rule', arxiv_id='2309.00071', page=4, anchor='In other words,', above=8, below=250,
         highlight=['is much smaller than the context size L, we do not interpolate', 'dimensions in-between can have a bit of both']),
    dict(name='p5-deepseek-long', arxiv_id='2412.19437', page=22, anchor='We adopt a similar approach to DeepSeek-V2', above=25, below=136,
         highlight=['two additional training phases, each comprising 1000 steps, to progressively expand the context window from 4K to 32K and then to 128K']),
    dict(name='p5-qwen2vl-figure3', arxiv_id='2409.12191', page=4, anchor='A demonstration of M-RoPE', figure=True, below=0, fig_top=118, highlight=['A demonstration of M-RoPE']),
    dict(name='p5-lost-figure1', arxiv_id='2307.03172', page=0, anchor='Changing the location of relevant information', figure=True, below=0,
         highlight=['models are better at using relevant information that occurs at the very beginning']),
    dict(name='p5-drope-table', arxiv_id='2512.12167', anchor='DroPE outperforms RoPE-scaling methods on long context-tasks', above=10, below=130,
         highlight=['DroPE outperforms RoPE-scaling methods on long context-tasks']),
]
if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for job in JOBS:
        if not only or job['name'] in only.split(','):
            try: shot(**job)
            except SystemExit as e: print('FAILED', e)

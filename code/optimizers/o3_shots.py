"""Highlighted paper excerpts of source part 3 -> public/img/writings/optimizers/o3-*.png. Run: ~/.venvs/attn/bin/python o3_shots.py"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', 'papers', 'bert'))
import paper_shots
paper_shots.OUT = os.path.join(HERE, '..', '..', 'public', 'img', 'writings', 'optimizers')
paper_shots.run([
    dict(name='o3-lars-ratio', arxiv_id='1708.03888', page=3, anchor='When λ is large, the', highlight=['can become larger than ||w||, and this can cause the divergence', 'varies significantly between weights and biases, and between different layers'], above=18, end='after few epochs (see Figure 2).'),
    dict(name='o3-reality-check', arxiv_id='2102.06356', page=0, anchor='Recently the LARS and LAMB optimizers', highlight=['can match or exceed the results of LARS and LAMB at large batch sizes'], above=4, end='neural network training more generally.'),
    dict(name='o3-adafactor', arxiv_id='1804.04235', page=0, anchor='In several recently proposed stochastic optimiza', highlight=['we propose maintaining only the per-row and per-column sums of these moving averages', 'produces similar results to the baseline'], above=4, end='of the parameters themselves.'),
    dict(name='o3-8bit', arxiv_id='2110.02861', page=5, anchor='Table 1: Median performance', highlight=['8-bit Optimizers match or exceed replicated 32-bit performance on all tasks'], above=4, end='3.48'),
    dict(name='o3-lion-program', arxiv_id='2302.06675', page=1, anchor='Program 1: Discovered optimizer Lion', highlight=['It only tracks momentum and uses the sign operation to compute the update'], above=4, end='return update, momentum'),
    dict(name='o3-lion-limits', arxiv_id='2302.06675', page=13, anchor='There are also several tasks where Lion performs similarly', highlight=['it is likely that Lion performs no better than AdamW if the batch size is small (<64)'], above=40, end='no better than AdamW if the batch size is small (<64)'),
    dict(name='o3-sophia', arxiv_id='2305.14342', page=0, anchor='Given the massive cost of language model', highlight=['The update is the moving average of the gradients divided by the moving average of the estimated Hessian, followed by element-wise clipping', 'achieves a 2x speed-up compared to Adam'], above=4, end='condition number of the loss.'),
    dict(name='o3-sophia-check', arxiv_id='2509.02046', anchor='We also note that the evaluaton in Sophia', highlight=['the optimal peak learning rate in that code base for AdamW is significantly smaller', 'turns out that Sophia doesn’t offer significant speedup over AdamW for models under 0.5B in our setting'], above=4, end='our setting (Figure 7).'),
    dict(name='o3-sam-figure', arxiv_id='2010.01412', page=1, anchor='Figure 1: (left) Error rate reduction', highlight=['A sharp minimum to which a ResNet trained with SGD converged', 'A wide minimum to which the same ResNet trained with SAM converged'], figure=True, below=2),
    dict(name='o3-sam-doubt', arxiv_id='2307.11007', page=0, anchor='Despite extensive studies', highlight=['there exist non-generalizing flattest models, but sharpness minimization algorithms still generalize', 'do not only minimize sharpness to achieve better generalization'], hl_nth={'do not only minimize sharpness to achieve better generalization': 1}, above=4, end='over-parameterized neural networks.'),
])

# the arXiv stamp on the left margin of a first page is cut away
from PIL import Image
for n, x in (('o3-reality-check', 320), ('o3-sophia', 170), ('o3-sam-doubt', 230)):
    q = os.path.join(paper_shots.OUT, n + '.png'); im = Image.open(q); im.crop((x, 0, im.width - 20, im.height)).save(q, optimize=True)

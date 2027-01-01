"""Highlighted paper excerpts that source 3 adds: who did what (Transformer), where diffusion came from, one quotation of Kahneman's Nobel lecture."""
import shutil, sys
from h3_common import ROOT
sys.path.insert(0, str(ROOT / 'code/papers/bert'))
import paper_shots
paper_shots.OUT = str(ROOT / 'public/img/writings/history')

JOBS = [
    dict(name='h3-who', arxiv_id='1706.03762', page=0, anchor='Equal contribution. Listing order is random.', column='full', above=4,
         highlight=['Jakob proposed replacing RNNs with self-attention and started', 'the effort to evaluate this idea'], end='massively accelerating our research.'),
    dict(name='h3-diffusion', arxiv_id='1503.03585', page=0, anchor='The essential idea, inspired by non-equilibrium', above=4,
         highlight=['inspired by non-equilibrium statistical physics', 'systematically and slowly destroy structure', 'learn a reverse diffusion process that restores structure'],
         end='ﬂexible and tractable generative model of the data.'),
    dict(name='h3-chinchilla', arxiv_id='2203.15556', page=0, anchor='we find that current large language models are significantly undertrained', above=4,
         highlight=['the model size and the number of training tokens should be scaled equally'], below=60),
]
if __name__ == '__main__':
    paper_shots.run(JOBS[:2])

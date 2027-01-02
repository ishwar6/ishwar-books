"""Paper crops of writer group 7. Usage: ~/.venvs/attn/bin/python code/jepa/shots_g7.py [name ...]"""
import sys
from PIL import Image
from paper_shots import OUT, shot

JOBS = [
    dict(name='g7-lewm-plan', arxiv_id='2603.19312', page=3, figure=True, anchor='Figure 4: Latent Planning with LeWorldModel',
         highlight=['This prediction–optimization loop is repeated until convergence'], below=0, cut=76),
    dict(name='g7-lewm-noheuristics', arxiv_id='2603.19312', page=4, anchor='We do not employ stop-gradient, exponential moving', above=42, below=34,
         highlight=['We do not employ stop-gradient, exponential moving averages, or additional stabilization heuristics.', 'making λ the only effective hyperparameter']),
    dict(name='g7-lewm-results', arxiv_id='2603.19312', page=6, figure=True, anchor='Figure 6: Planning performance across environments',
         highlight=['In the simpler Two-Room environment, PLDM and DINO-WM outperform LeWM'], below=0),
    dict(name='g7-repro-protocol', arxiv_id='2608.10145', page=1, anchor='Appendix F.1 specifies a 150-step budget', above=30, below=60,
         highlight=['On the authors’ own released weights these yield 14.0% and 84.0%.']),
    dict(name='g7-hjepa-zero', arxiv_id='2610.06805', page=19, anchor='A prediction loss falling toward', above=52, below=28,
         highlight=['A prediction loss falling toward zero is the signature of collapse, since constant embeddings are trivially predictable.']),
    dict(name='g7-ngc-maps', arxiv_id='2610.25013', page=1, figure=True, anchor='Figure 1:', highlight=[], below=0),
    dict(name='g7-range', arxiv_id='2609.39235', page=5, anchor='This weakness comes from the score, not from the predictor', above=8, below=62,
         highlight=['This weakness comes from the score, not from the predictor.', 'success still falls from 92% to 41%']),
    dict(name='g7-straight-maps', arxiv_id='2603.12231', page=5, figure=True, anchor='Figure 6. Distance heatmaps', column='full', fig_top=138, below=0, cut=46, highlight=['After straightening, the latent distance accurately reflects']),
    dict(name='g7-hjepa-train', arxiv_id='2610.06805', page=2, figure=True, anchor='Figure 2: H-JEPA training across temporal scales',
         highlight=['All levels are trained end-to-end, with gradients from upper-level objectives propagating through lower-level encoders.'], below=0),
    dict(name='g7-hjepa-table1', arxiv_id='2610.06805', page=6, anchor='Table 1: Changing only the cost on AntMaze', above=130, below=40, highlight=['Changing only the cost on AntMaze']),
    dict(name='g7-lecun-hjepa', arxiv_id='2306.02572', page=21, figure=True, anchor='Figure 11: Hierarchical joint embedding predictive architecture',
         highlight=['a higher-level JEPA-2 makes predictions for the longer term based on fewer details'], below=0),
    dict(name='g7-hwm-table', arxiv_id='2604.03208', page=5, anchor='Table 1: Zero-shot robotic manipulation', above=4, below=198, x0_min=318, highlight=['evaluated end-to-end from a single goal image']),
]
if __name__ == '__main__':
    for j in JOBS:
        if len(sys.argv) < 2 or j['name'] in sys.argv[1:]:
            cut = j.pop('cut', 0); shot(**j)
            if cut:                                     # the first lines of the text below the caption
                f = f'{OUT}/{j["name"]}.png'; im = Image.open(f); im.crop((0, 0, im.width, im.height - cut)).save(f)
            if not j.get('figure'):                     # take away the slivers of the lines above and below
                f = f'{OUT}/{j["name"]}.png'; im = Image.open(f); im.crop((0, 9, im.width, im.height - 9)).save(f)

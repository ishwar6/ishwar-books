"""Paper crops of group 6 (world models, planning, DINO-WM and PLDM, robots) -> public/img/jepa/papers/g6-*.png
Run: python shots_g6.py   (or ONLY=name1,name2 python shots_g6.py). `page` counts from 0."""
import os
from paper_shots import shot

JOBS = [
    dict(name='g6-world-models-vmc', arxiv_id='1803.10122', page=1, anchor='Figure 4. Our agent consists of three components', figure=True,
         highlight=['Vision (V), Memory (M), and Controller (C)'], below=10),
    dict(name='g6-planet-state', arxiv_id='1811.04551', page=1, anchor='Since individual image observations gen-', above=4, below=27,
         highlight=['individual image observations gen-', 'erally do not reveal the full state of the environment']),
    dict(name='g6-muzero-state', arxiv_id='1911.08265', page=1, anchor='There is no direct constraint or requirement for the hidden state', above=31, below=46,
         highlight=['There is no direct constraint or requirement for the hidden state to capture all information', 'necessary to reconstruct the original observation']),
    dict(name='g6-vjepa2-planning', arxiv_id='2506.09985', page=10, anchor='Figure 7 Planning', figure=True,
         highlight=['minimizing the L1 distance between', 'optimized with respect to the actions'], below=0),
    dict(name='g6-mppi-update', arxiv_id='1509.01149', page=5, anchor='This expression is simply a reward-weighted average', above=40, below=14,
         highlight=['simply a reward-weighted average', 'of random variations in the control input']),
    dict(name='g6-dino-wm-architecture', arxiv_id='2411.04983', page=3, anchor='Figure 2. Architecture of DINO-WM', figure=True, column='full',
         highlight=['we optimize the sequence of actions'], below=18, fig_top=190),
    dict(name='g6-pldm-overview', arxiv_id='2502.14819', page=1, anchor='Figure 1: Overview of our analysis', figure=True, column='full',
         highlight=['offline reward-free trajectories'], below=0),
    dict(name='g6-eb-jepa-ablation', arxiv_id='2602.03604', page=7, anchor='Table 4', column='full', above=4, below=138, highlight=['IDM (', '1 ± 1%']),
    dict(name='g6-vjepa2ac-training', arxiv_id='2506.09985', page=9, anchor='Figure 6 V-JEPA 2-AC training', figure=True,
         highlight=['teacher forcing loss', 'rollout loss'], below=0),
    dict(name='g6-vjepa2ac-table2', arxiv_id='2506.09985', page=13, anchor='Table 2 Zero-Shot Robot Manipulation', above=4, below=170,
         highlight=['Success rates are reported out of 10 trials']),
    dict(name='g6-rollout-bug', arxiv_id='2512.24497', page=26, anchor='V-JEPA-2-AC reproduction', above=4, below=36,
         highlight=['The 2-step rollout loss is miscomputed']),
]
# half lines and the line numbers of a neighbour column, in pixels: left, top, right, bottom
TRIM = {'g6-planet-state': (0, 0, 21, 9), 'g6-muzero-state': (0, 11, 0, 10), 'g6-mppi-update': (0, 0, 0, 13),
        'g6-dino-wm-architecture': (0, 112, 0, 0), 'g6-eb-jepa-ablation': (0, 0, 0, 34)}

if __name__ == '__main__':
    only = os.environ.get('ONLY')
    for job in JOBS:
        if not only or job['name'] in only.split(','):
            try:
                shot(**job)
            except SystemExit as e:
                print('FAILED', e)
    from PIL import Image
    for name, (left, top, right, bottom) in TRIM.items():
        if not only or name in only.split(','):
            f = os.path.join(os.path.dirname(os.path.abspath(__file__)), f'../../public/img/jepa/papers/{name}.png')
            im = Image.open(f)
            im.crop((left, top, im.width - right, im.height - bottom)).save(f)

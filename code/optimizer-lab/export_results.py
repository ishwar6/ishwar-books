"""Copy the numbers the article uses out of the experiment folder into results/.
Run: python code/optimizer-lab/export_results.py /path/to/experiments
curves.json  : validation loss against tokens for one AdamW run and two combined-method runs (17.4M model, seed 33).
Every other number in the article is typed into summary.json from the experiment journal, section by section."""
import json, sys
from pathlib import Path

EXP = Path(sys.argv[1])
OUT = Path(__file__).resolve().parent / 'results'

def curve(run, decay='0.99'):
    pts = []
    for ln in (EXP / 'runs' / run / 'log.jsonl').read_text().splitlines():
        r = json.loads(ln)
        if r.get('kind') == 'eval':
            pts.append({'tokens': r['tokens'], 'seconds': round(r.get('train_seconds') or 0.0, 1),
                        'val': round(r['ema_val'][decay], 4), 'raw': round(r['val_loss'], 4)})
    return pts

curves = {name: curve(run) for name, run in (('adamw', 'r7_s33_adamw'), ('combined_12m', 'r7_s33_combo'),
                                             ('combined_30m', 'r7_s33_combo30'))}
(OUT / 'curves.json').write_text(json.dumps(curves) + '\n')
for k, v in curves.items():
    print(k, len(v), 'evals, last', v[-1])

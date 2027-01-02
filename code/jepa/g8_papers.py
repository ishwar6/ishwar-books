"""Every number of pages 29 to 34 that comes from a paper, tied to the page of the PDF where it stands.

`WANT` lists pieces of text that must be on that page. The script opens each PDF, looks for them, and saves the numbers for the charts.
Usage: python g8_papers.py   -> results/g8_papers.json"""
import re, unicodedata
from common import Log, save
from paper_shots import pdf

log = Log('g8_papers')
squash = lambda s: re.sub(r'[\s\u00ad-]+', '', unicodedata.normalize('NFKC', s).replace('\u2212', '-').replace('\u2013', '-')).lower()

WANT = [
    # VL-JEPA
    ('2512.10942', 3, ['the lamp is turned off', 'room will go dark']),
    ('2512.10942', 4, ['1,536', '61.6%', '304M', '490M']),
    ('2512.10942', 5, ['52.5', '63.7', '44.7', '58.1', '39.8', '47.5', '75.4', '21.8', '64.8', '76.4', '89.6', '97.2']),
    ('2512.10942', 6, ['61.5', '66.6', '69.9', '76.8', '85.7', '87.5', '86.3', '91.3', '65.7', '57.0', '53.3']),
    ('2512.10942', 8, ['0.35 Hz', '143', 'midpoint of each segment']),
    ('2512.10942', 9, ['23.3', '16.5', '46.6', '13.5', '11.7']),
    ('2512.10942', 10, ['universal alternative to VLMs']),
    # text
    ('2509.14252', 19, ['57.29', '71.46', '87.09', '87.52']),
    ('2509.14252', 17, ['0.00']),
    ('2605.15394', 10, ['+2.73 pp on seed 0', '51.07', '0.88', '51.27']),
    ('2607.23531', 9, ['81.91', '50.02', '59.72', '33.34']),
    ('2605.07554', 1, ['78', '114']),
    # other data
    ('2606.25225', 12, ['AJEPA [13] 85M A AS 18.0 74.4 43.9', 'AJEPA [13] 85M A AS 38.4 96.3', '40.9 96.9 65.8', '42.4 96.0 62.6']),
    ('2309.16014', 10, ['91.25', '75.68', '76.37', '73.68', '75.76']),
    ('2404.16432', 5, ['93.7']),
    ('2410.08559', 7, ['0.912', '0.882', '0.908', '0.910']),
    ('2409.19407', 7, ['0.501', '0.612']),
    ('2602.02603', 6, ['5.97', '8.15', '5.33', '4.26', '57.55', '21.63']),
    ('2610.13237', 1, ['113,611', 'from 0.388 to 0.271', 'from 0.921 to 0.873']),
    ('2611.17905', 1, ['0.33', '0.12']),
    ('2610.29528', 1, ['consistently underperform standard MLM']),
    ('2609.25541', 1, ['32:70', '8:24', '147', '1.66']),
    ('2410.05016', 6, ['0.827', '0.866', '0.873', '0.681', '0.517']),
    ('2501.04969', 1, ['1.61', '1.9', '2.7']),
    ('2501.14622', 11, ['41', '34']),
    ('2504.03169', 1, ['40-60%', '5.1%', '10.1%']),
    # why it is good
    ('2301.08243', 5, ['ViT-H/16448 300 81.1', 'ViT-H/16448 300 77.3', 'ViT-B/4 300 75.7', 'ViT-L/16 250 81.0', 'ViT-H/14 1600 71.5', 'ViT-H/14 1600 77.2']),
    ('2301.08243', 2, ['less than 1200 GPU hours', '2.5', '10']),
    ('2301.08243', 6, ['about 7% slower', '86.7', '90.5', '47.6', '57.3']),
    ('2301.08243', 8, ['66.9', '40.7']),
    ('2506.09985', 15, ['4 min', '16 sec', '60%', '50%']),
    ('2506.09985', 16, ['50.7', '55.4', '49.9', '77.3', '69.7', '85.1', '88.0']),
    ('2605.15618', 21, ['79.19 0.872 0.972', '53.96 0.810 0.902', '34.06 0.663 0.704', '0.905', '0.759', '0.649']),
    ('2605.15618', 9, ['0.983 0.967 0.350 0.317']),
    ('2605.15618', 20, ['absolute causal effect measured in isolation']),
    ('2603.19312', 3, ['0.98s', '47s']),
    ('2505.12477', 10, ['25.1%', '10.5%', '12.4%', 'low variance']),
    ('2608.27395', 7, ['61.0 40.4 44.6', '51.6 42.5 40.7', '53.4 43.6 37.4']),
    ('2612.06223', 3, ['between 0.87 and 0.99']),
    ('2511.08544', 1, ['94.52%']),
    # why it is bad
    ('2612.26987', 1, ['99% accuracy', 'only 1%']),
    ('2605.17671', 1, ['collapsed equilibria may also be stable attractors']),
    ('2610.19375', 1, ['-0.010', '93%', '-0.7 pp']),
    ('2612.35131', 1, ['0.77 and 0.76', '9.9% and 87.1%', 'from 38% to 5%']),
    ('2611.39709', 1, ['28 of 38']),
    ('2603.14482', 15, ['0.307 2.461 47.9 73.5 85.0 69.0 72.7', '0.352 2.635 54.8 79.5 85.8 71.1 74.0', '0.309 2.346 55.9 81.1 86.6 71.1 74.1', '0.642 4.650 24.4 45.9 63.9 52.5 53.7']),
    ('2603.14482', 18, ['77.7 89.2 87.7 85.5', '70.1', '88.4']),
    ('2609.39235', 1, ['81-fold', '92% to 41%', '23%', '30%', '47%', '76%', '16 to 53']),
    ('2609.39235', 2, ['0.76 0.92', '0.40 0.41']),
    ('2609.05461', 1, ['91% of episodes', 'no more likely to succeed than a random one']),
    ('2611.41001', 1, ['55% of the reported failures', '38% at 95% confidence']),
    ('2611.00427', 1, ['87% to 32%']),
    ('2610.07355', 1, ['2% of scenes', '1.00', 'from 0.05 to 1.00']),
    ('2610.04585', 1, ['at or below chance', '0.95']),
    ('2612.45727', 1, ['36 checkpoints', '48.7 points', 'Simple image-change controls beat every predictor on average cadence']),
    # what is missing
    ('2611.09302', 5, ['73.5', '78.3', 'use a single run']),
    ('2610.06805', 1, ['from 18% to 73%']),
    ('2612.48619', 1, ['from 0.54 to 0.77']),
    ('2612.49893', 1, ['AUC 0.40']),
    ('2612.51122', 1, ['1% of the episodes', '75%']),
    ('2611.34830', 1, ['ten simulated']),
    ('2605.26379', 1, ['the Gaussian is the unique latent distribution']),
    ('2610.02344', 1, ['800 Tabular-JEPA configurations']),
]

bad = 0
for paper, page, pieces in WANT:
    text = squash(pdf(paper)[page - 1].get_text())
    lost = [p for p in pieces if squash(p) not in text]
    bad += len(lost)
    if lost:
        log(f'{paper} page {page}: NOT FOUND {lost}')
log(f'{sum(len(p) for _, _, p in WANT)} pieces of text in {len({p for p, _, _ in WANT})} papers, {bad} not found')

# The forecasting study, counted cell by cell: relative change of the mean absolute error (MAE)
page = pdf('2609.31680')[3].get_text().replace('\u2212', '-')
cells = [float(x) for x in re.findall(r'(-?\d+\.\d+)%', page)]
rows = [cells[i * 10:i * 10 + 10] for i in range(5)] + [cells[50 + i * 12:62 + i * 12] for i in range(4)]
names = ['Crossformer', 'iTransformer', 'Autoformer', 'FEDformer', 'PatchTST', 'ASTGCN', 'STAEformer', 'STTN', 'STGCN']
mae = {n: r[::2] for n, r in zip(names, rows)}
flat = [x for r in mae.values() for x in r]
log(f'forecasting: {len(flat)} cells, better in {sum(x > 0 for x in flat)}, worse in {sum(x < 0 for x in flat)}, from {min(flat)}% to {max(flat)}%')
for n, r in mae.items():
    log(f'  {n:12} {r}')

save('g8_papers', {
    'forecast': mae,
    'labels': {'I-JEPA ViT-H/16, 448 px': 77.3, 'MSN ViT-B/4': 75.7, 'I-JEPA ViT-H/14': 73.3, 'data2vec ViT-L/16': 73.3, 'MAE ViT-H/14': 71.5, 'DINO ViT-B/8': 70.0, 'iBOT ViT-B/16': 69.7},
    'robust': {'V-JEPA 2.1': [0.972, 0.905], 'V-JEPA 2': [0.939, 0.843], 'VideoMAEv2': [0.902, 0.759], 'VideoPrism': [0.704, 0.649]},
    'plan': {'model': [0.76, 0.40], 'simulator': [0.92, 0.41]},
})

"""Lists every number that is printed in the BERT paper, for the page tests. Writes results/paper_numbers.json.
Usage: python paper_numbers.py   (downloads the paper on the first run)"""
import json, os, re
from paper_shots import BERT, pdf
t = '\n'.join(p.get_text() for p in pdf(BERT))
n = sorted({float(x.replace(',', '')) for x in re.findall(r'\d[\d,]*\.\d+|\d[\d,]*\d|\d', t)})
json.dump(n, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results', 'paper_numbers.json'), 'w'))
print(len(n), 'numbers')

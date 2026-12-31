"""Paper screenshots of Part 10 (the maths pages). Run: ~/.venvs/attn/bin/python shots_part10.py"""
from paper_shots import shot

MATH = '2402.03300'
JOBS = [
    dict(name='p10-grpo-eq', arxiv_id=MATH, page=12, anchor='group of outputs {',
         highlight=['by maximizing the following objective'], above=4, below=125, column='full'),
    dict(name='p10-grpo-adv', arxiv_id=MATH, page=13, anchor='And different from the KL penalty term used in',
         highlight=['normalized by subtracting the group average and dividing by the group standard deviation',
                    'sets the advantages'], above=4, below=220, column='full'),
]
if __name__ == '__main__':
    for j in JOBS:
        print(shot(**j))
